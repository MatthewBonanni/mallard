"""mallard.campaign against a mock solver (mock_mallard.py): no build needed."""
import json
import math
import os
import stat
import subprocess
import sys

import numpy as np
import pytest

from mallard.campaign import __main__ as campaign_main
from mallard.campaign import points, sobol, spec, tomlio

HERE = os.path.dirname(os.path.abspath(__file__))

BASE = """\
[run]
t_stop = 1.0

[mesh]
type = "file"
filename = "box.msh"

[physics]
mu = 0.002

[[boundaries]]
name = "wall"
type = "wall_adiabatic"

[[boundaries]]
name = "farfield"
type = "farfield"
u = [0.2, 0.0]

[[forces]]
zone = "wall"
interval = 1
"""


@pytest.fixture
def mock(tmp_path, monkeypatch):
    exe = tmp_path / "bin" / "mallard"
    exe.parent.mkdir()
    exe.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{os.path.join(HERE, "mock_mallard.py")}" "$@"\n')
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("MALLARD_EXECUTABLE", str(exe))
    return exe


def case(tmp_path, campaign, base=BASE):
    (tmp_path / "input.toml").write_text(base)
    (tmp_path / "box.msh").write_text("mesh\n")
    (tmp_path / "campaign.toml").write_text(campaign)
    return str(tmp_path / "campaign.toml")


def cli(*argv):
    return campaign_main.main([str(a) for a in argv])


SWEEP = """\
base = "input.toml"

[[axis]]
name = "Re"
values = [50, 100]
[axis.set]
"physics.mu" = "0.2 / Re"
"boundaries[farfield].u" = ["U", 0.0]
"run.label" = "Re {Re}, N {round(64 / U)}"
"numerics.riemann_solver" = "HLLC"
"mesh.filename" = "box.msh"
"run.cfl" = "2 * 0.4"

[[axis]]
name = "U"
range = [0.1, 0.4]
n = 3
spacing = "log"
set = {}
"""


def test_a_product_sets_every_key_from_the_axes(tmp_path, mock):
    c = spec.load(case(tmp_path, SWEEP))
    pts = points.materialize(c)
    assert [p.name for p in pts] == ["Re-50_U-0.1", "Re-50_U-0.2", "Re-50_U-0.4",
                                     "Re-100_U-0.1", "Re-100_U-0.2", "Re-100_U-0.4"]
    d = tomlio.load(pts[4].input_path)
    assert d["physics"]["mu"] == pytest.approx(0.002)
    assert d["boundaries"][1]["u"] == [pytest.approx(0.2), 0.0]
    assert d["boundaries"][0] == {"name": "wall", "type": "wall_adiabatic"}
    assert d["run"]["label"] == "Re 100, N 320"
    assert (d["numerics"]["riemann_solver"], d["mesh"]["filename"], d["run"]["cfl"]) == ("HLLC", "box.msh", 0.8)
    assert "U" not in d  # an empty set sets no key
    assert os.readlink(os.path.join(pts[0].directory, "box.msh")) == os.path.join("..", "..", "box.msh")
    record = json.load(open(os.path.join(pts[0].directory, "point.json")))
    assert record["values"] == {"Re": 50, "U": pytest.approx(0.1)}


def test_links_replace_the_files_mallard_lists(tmp_path, monkeypatch):
    monkeypatch.setenv("MALLARD_EXECUTABLE", str(tmp_path / "missing"))
    path = case(tmp_path, 'base = "input.toml"\nlinks = ["*.msh"]\n[[axis]]\nname = "physics.mu"\nvalues = [1.0]\n')
    (tmp_path / "other.msh").write_text("")
    pts = points.materialize(spec.load(path))
    assert sorted(f for f in os.listdir(pts[0].directory) if f.endswith(".msh")) == ["box.msh", "other.msh"]


@pytest.mark.parametrize("text, message", [
    ('base = "input.toml"\n[[axis]]\nname = "a"\nvalues = [1]\nvalue = 3\n', "unknown key axis[0].value"),
    ('base = "input.toml"\n[[axis]]\nname = "a"\nrange = [1, 2]\n', "a range needs n"),
    ('base = "input.toml"\n[[axis]]\nname = "a"\nvalues = [1, 1]\n', "has a value twice"),
    ('base = "input.toml"\n[design]\ntype = "sobol"\nn = 4\n[[axis]]\nname = "a"\nvalues = [1]\n',
     "needs an axis with a range"),
    ('[[axis]]\nname = "a"\nvalues = [1]\n', "give base"),
    ('base = "input.toml"\n[[axis]]\nname = "a"\nvalues = [1]\nset = {"physics.mu" = "a / b"}\n', "unknown name 'b'"),
    ('base = "input.toml"\n[[axis]]\nname = "a"\nvalues = [1]\nset = {"boundaries[inlet].u" = 1}\n',
     "0 entries have the name"),
])
def test_campaign_errors_name_the_key(tmp_path, mock, text, message):
    path = case(tmp_path, text)
    with pytest.raises(spec.CampaignError, match=message.replace("[", r"\[").replace("]", r"\]")):
        points.materialize(spec.load(path))


def test_sobol_points_are_joe_kuo_and_stratified():
    p = sobol.points(8, 3)
    assert p[:4].tolist() == [[0, 0, 0], [0.5, 0.5, 0.5], [0.75, 0.25, 0.25], [0.25, 0.75, 0.75]]
    p = sobol.points(64, sobol.MAX_DIM)
    for j in range(sobol.MAX_DIM):
        assert sorted(np.floor(p[:, j] * 64).astype(int)) == list(range(64))


def test_a_sampled_design_samples_ranges_and_multiplies_lists(tmp_path, mock):
    text = ('base = "input.toml"\n[design]\ntype = "latin-hypercube"\nn = 5\nseed = 7\n'
            '[[axis]]\nname = "x"\nrange = [0, 10]\n[[axis]]\nname = "k"\nvalues = ["a", "b"]\n')
    c = spec.load(case(tmp_path, text))
    rows = spec.combinations(c)
    assert len(rows) == 10
    xs = sorted({r["x"] for r in rows})
    assert sorted(int(x // 2) for x in xs) == [0, 1, 2, 3, 4]
    assert rows == spec.combinations(spec.load(c.path))  # the seed fixes the design


def test_toml_round_trips_an_input():
    data = {"a": 1, "b": 0.1, "c": "x\"y\n", "d": [1, 2.5, "s"], "e": {"inline": {"k": True}, "f": math.inf},
            "with space": {"k": -0.0}, "tabs": [{"name": "w", "u": [0.2, 0.0]}, {"name": "f", "sub": {"x": 1}}]}
    assert tomlio.tomllib.loads(tomlio.dumps(data)) == data


def test_a_changed_input_of_a_point_that_ran_is_an_error_until_forced(tmp_path, mock):
    path = case(tmp_path, 'base = "input.toml"\n[[axis]]\nname = "physics.mu"\nvalues = [0.001]\n')
    pts = points.materialize(spec.load(path))
    open(os.path.join(pts[0].directory, "mallard.jsonl"), "w").close()
    (tmp_path / "input.toml").write_text(BASE.replace("t_stop = 1.0", "t_stop = 2.0"))
    with pytest.raises(spec.CampaignError, match="already ran: mu-0.001"):
        points.materialize(spec.load(path))
    assert cli("plan", path, "--force") == 0
    assert tomlio.load(pts[0].input_path)["run"]["t_stop"] == 2.0
    assert len([d for d in os.listdir(tmp_path / "points") if d.startswith("mu-0.001.")]) == 1


def test_a_template_campaign_makes_its_base_with_mallard_new(tmp_path, mock):
    (tmp_path / "campaign.toml").write_text('template = "box"\nquick = true\nlinks = []\n'
                                            '[[axis]]\nname = "physics.mu"\nvalues = [0.001, 0.002]\n')
    pts = points.materialize(spec.load(tmp_path / "campaign.toml"))
    assert tomlio.load(pts[0].input_path)["mesh"]["Nx"] == 16


def test_plan_lists_the_points_as_json(tmp_path, mock, capsys):
    assert cli("plan", case(tmp_path, SWEEP), "--format", "json") == 0
    out = json.loads(capsys.readouterr().out)
    assert len(out["points"]) == 6 and out["points"][0]["settings"]["physics.mu"] == pytest.approx(0.004)


def test_the_module_runs_as_a_program(tmp_path, mock):
    p = subprocess.run([sys.executable, "-m", "mallard.campaign", "plan", case(tmp_path, SWEEP)],
                       capture_output=True, text=True)
    assert p.returncode == 0 and "6 points" in p.stdout
