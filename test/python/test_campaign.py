"""mallard.campaign against a mock solver (mock_mallard.py): no build needed."""
import json
import math
import os
import shutil
import stat
import subprocess
import sys

import numpy as np
import pytest

from mallard.campaign import __main__ as campaign_main
from mallard.campaign import points, qoi, sobol, spec, tomlio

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
    ('base = "input.toml"\n[[axis]]\nname = "a"\nvalues = [1]\nvalue = 3\n', "axis[0].value: unknown key"),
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


def point_dirs(tmp_path):
    root = tmp_path / "points"
    return sorted(root / d for d in os.listdir(root) if (root / d).is_dir())


def argvs(directory):
    path = os.path.join(directory, "mock_argv.json")
    return [json.loads(line) for line in open(path)] if os.path.exists(path) else []


RUNS = """\
base = "input.toml"
[run]
concurrency = 2
threads = 2
{run}
[[axis]]
name = "physics.mu"
values = [0.001, 0.002, 0.003, 0.004]
"""


def test_run_runs_every_point_at_most_concurrency_at_a_time(tmp_path, mock):
    path = case(tmp_path, RUNS.format(run=""), BASE + "[mock]\nsleep = 0.4\n")
    assert cli("run", path) == 0
    spans = []
    for d in point_dirs(tmp_path):
        assert argvs(d)[0][-3:] == ["-i", "input.toml", "--kokkos-num-threads=2"]
        spans += [json.loads(line) for line in open(d / "mock_times.json")]
    overlap = max(sum(1 for a, b in spans if a <= t < b) for t, _ in spans)
    assert len(spans) == 4 and overlap == 2


def test_a_failed_point_retries_from_its_newest_restart(tmp_path, mock):
    base = (BASE + '[[write_data]]\nformat = "restart"\nprefix = "restart"\ninterval = 20\n'
            "[mock]\nfail_attempts = 1\nfail_at_step = 50\n")
    path = case(tmp_path, RUNS.format(run="retries = 1"), base)
    assert cli("run", path, "--only", "mu-0.001") == 0
    a = argvs(tmp_path / "points" / "mu-0.001")
    assert len(a) == 2 and "--restart" not in a[0] and a[1][a[1].index("--restart") + 1] == "latest"
    assert [d.name for d in point_dirs(tmp_path) if (d / "mallard.jsonl").exists()] == ["mu-0.001"]


def test_a_point_out_of_attempts_waits_for_retry_and_done_points_never_rerun(tmp_path, mock, capsys):
    path = case(tmp_path, RUNS.format(run=""), BASE + "[mock]\nfail_attempts = 1\n")
    assert cli("run", path) == 1
    assert cli("run", path) == 1  # nothing launched: every point is done or out of attempts
    assert all(len(argvs(d)) == 1 for d in point_dirs(tmp_path))
    capsys.readouterr()
    assert cli("run", path, "--retry") == 0
    assert all(len(argvs(d)) == 2 for d in point_dirs(tmp_path))
    assert cli("run", path) == 0
    assert all(len(argvs(d)) == 2 for d in point_dirs(tmp_path))


def test_status_reads_each_points_run_log(tmp_path, mock, capsys):
    path = case(tmp_path, RUNS.format(run=""), BASE + "[mock]\ndiverge_above_mu = 0.0025\n")
    assert cli("run", path) == 1
    capsys.readouterr()
    assert cli("status", path, "--format", "json") == 0
    rows = {r["name"]: r for r in json.loads(capsys.readouterr().out)["points"]}
    assert [rows[n]["status"] for n in sorted(rows)] == ["done", "done", "failed", "failed"]
    assert rows["mu-0.003"]["outcome"] == "diverged" and rows["mu-0.001"]["t"] == pytest.approx(1.0)


def test_one_driver_at_a_time(tmp_path, mock):
    from mallard.campaign import runner
    path = case(tmp_path, RUNS.format(run=""))
    with runner.Lock(str(tmp_path / "points")):
        assert cli("run", path) == 1


QOIS = """\
base = "input.toml"
[run]
concurrency = 2
[[axis]]
name = "physics.mu"
values = [0.001, 0.004]
[[axis]]
name = "U"
values = [0.5]
set = {{}}
[[qoi]]
name = "Cd"
file = "forces_wall.csv"
value = "(Fx_pressure + Fx_viscous) / (0.5 * U**2)"
window = [{t0}, "end"]
[[qoi]]
name = "St"
file = "forces_wall.csv"
value = "Fx_pressure"
reduce = "frequency"
scale = "1 / U"
[[qoi]]
name = "amp"
file = "forces_wall.csv"
value = "Fx_pressure"
reduce = "amplitude"
"""


def test_results_reduce_each_point_to_its_qois(tmp_path, mock, capsys):
    path = case(tmp_path, QOIS.format(t0=0.0), BASE.replace("t_stop = 1.0", "t_stop = 10.0")
                + "[mock]\ndiverge_above_mu = 0.003\n")
    assert cli("run", path) == 1
    capsys.readouterr()
    assert cli("results", path, "--format", "json") == 0
    rows = {r["point"]: r for r in json.loads(capsys.readouterr().out)["rows"]}
    ok = rows["mu-0.001_U-0.5"]
    assert ok["Cd"] == pytest.approx((1 + 2 / 64 ** 2 + 0.05 + 0.25) / 0.125, rel=1e-4)
    cd = (1 + 2 / 64 ** 2 + 0.05 + 0.1 * np.sin(2 * np.pi * 0.2 * np.arange(1, 1001) * 0.01) + 0.25) / 0.125
    batches = cd.reshape(20, 50).mean(axis=1)
    assert ok["Cd_ci"] == pytest.approx(2.093 * batches.std(ddof=1) / np.sqrt(20))
    assert ok["St"] == pytest.approx(0.2 / 0.5, rel=0.01) and ok["amp"] == pytest.approx(0.1, rel=1e-3)
    assert ok["mallard_version"] == "v0.0.0-mock" and ok["t_end"] == pytest.approx(10.0)
    assert ok["input_sha256"] == points.digest(open(tmp_path / "points" / "mu-0.001_U-0.5" / "input.toml").read())
    assert rows["mu-0.004_U-0.5"]["status"] == "failed" and rows["mu-0.004_U-0.5"]["Cd"] is None
    table = open(tmp_path / "campaign.results.csv").read().splitlines()
    assert table[0].startswith("point,physics.mu,U,status,Cd,Cd_ci,St,amp,") and len(table) == 3


def test_a_window_selects_the_times_reduced(tmp_path, mock, capsys):
    path = case(tmp_path, QOIS.format(t0=7.5), BASE.replace("t_stop = 1.0", "t_stop = 10.0"))
    cli("run", path, "--only", "mu-0.001*")
    capsys.readouterr()
    cli("results", path, "--format", "json")
    cd = json.loads(capsys.readouterr().out)["rows"][0]["Cd"]
    t = np.arange(750, 1001) * 0.01  # the samples at t >= 7.5: the sine's mean over them is not zero
    assert cd == pytest.approx(np.mean(1 + 2 / 64 ** 2 + 0.05 + 0.1 * np.sin(2 * np.pi * 0.2 * t) + 0.25) / 0.125)


def test_qoi_functions_and_conditionals_apply_to_each_row():
    q = qoi.Qoi("q", "f.csv", "sqrt(x**2) + max(x, 2) + (x if x > 1 else 0) + min(U, 1)")
    v, _, _ = qoi.evaluate(q, {"t": np.array([0.0, 1.0, 2.0]), "x": np.array([1.0, -3.0, 4.0])}, {"U": 0.5})
    assert v == pytest.approx(np.mean([1 + 2 + 0, 3 + 2 + 0, 4 + 4 + 4]) + 0.5)


def test_mser5_cuts_the_initial_transient():
    rng = np.random.default_rng(3)
    t = np.arange(2000)
    y = 5 * np.exp(-t / 60) + rng.normal(0, 0.1, t.size)
    cut = qoi.mser5(y)
    assert 150 < cut < 600
    assert qoi.mser5(rng.normal(0, 0.1, 2000)) < 100


def test_a_resumed_runs_csv_keeps_the_later_rows(tmp_path):
    (tmp_path / "f.csv").write_text("step,t,a\n# units: 1,s,1\n1,0.1,1\n2,0.2,2\n3,0.3,3\n2,0.2,20\n3,0.3,30\n4,0.4,40\n")
    d = qoi.read_csv(str(tmp_path / "f.csv"))
    assert d["t"].tolist() == [0.1, 0.2, 0.3, 0.4] and d["a"].tolist() == [1, 20, 30, 40]


CARTESIAN = """\
[run]
t_stop = 1.0
cfl = 0.8

[mesh]
type = "cartesian"
Nx = 64
Ny = 32

[[forces]]
zone = "wall"
interval = 1
"""


def test_mesh_and_time_axes_scale_the_base_inputs_resolution(tmp_path, mock):
    text = ('base = "input.toml"\nlinks = []\n[[axis]]\nname = "h"\nkind = "mesh"\nvalues = [1, 0.5]\n'
            '[[axis]]\nname = "k"\nkind = "time"\nvalues = [0.5]\n')
    pts = points.materialize(spec.load(case(tmp_path, text, CARTESIAN)))
    fine = tomlio.load(pts[1].input_path)
    assert (fine["mesh"]["Nx"], fine["mesh"]["Ny"], fine["run"]["cfl"]) == (128, 64, 0.4)
    with pytest.raises(spec.CampaignError, match="has no Nx, Ny or Nz"):
        points.materialize(spec.load(case(tmp_path, text, BASE)))
    with pytest.raises(spec.CampaignError, match="sets neither dt nor cfl"):
        points.materialize(spec.load(case(tmp_path, text.replace('"h"\nkind = "mesh"', '"h"'), BASE)))


def test_a_mesh_command_makes_each_points_mesh_once(tmp_path, mock):
    text = ('base = "input.toml"\nlinks = []\n[[axis]]\nname = "h"\nkind = "mesh"\nvalues = [1, 0.5]\n'
            'command = "echo {round(10 / h)} >> box.msh"\nset = {"mesh.filename" = "box.msh"}\n')
    path = case(tmp_path, text)
    points.materialize(spec.load(path))
    pts = points.materialize(spec.load(path))
    assert [open(os.path.join(p.directory, "box.msh")).read() for p in pts] == ["10\n", "20\n"]


def test_convergence_studies_each_group_coarse_to_fine(tmp_path, mock, capsys):
    text = ('base = "input.toml"\nlinks = []\n[[axis]]\nname = "physics.mu"\nvalues = [0.001, 0.002]\n'
            '[[axis]]\nname = "h"\nkind = "mesh"\nvalues = [0.25, 1, 0.5]\n'
            '[[qoi]]\nname = "Fx"\nfile = "forces_wall.csv"\nvalue = "Fx_pressure"\nreduce = "last"\n')
    path = case(tmp_path, text, CARTESIAN.replace("t_stop = 1.0", "t_stop = 0.25"))
    assert cli("run", path, "--only", "mu-0.001_*", "--only", "mu-0.002_h-1") == 0
    capsys.readouterr()
    assert cli("convergence", path, "--format", "json") == 0
    g = {x["label"]: x for x in json.loads(capsys.readouterr().out)["groups"]}
    assert g["mu-0.002"]["status"] == "skipped"
    study = g["mu-0.001"]
    assert study["points"] == ["mu-0.001_h-1", "mu-0.001_h-0.5", "mu-0.001_h-0.25"]
    assert study["sizes"] == [1, 0.5, 0.25]
    report = json.load(open(tmp_path / "campaign.convergence" / "mu-0.001.json"))
    assert "--sizes" not in report["argv"]  # a mesh study's sizes are the runs' cell counts
    fx = [1 + 2 / (64 / h) ** 2 + 0.05 + 0.1 * math.sin(2 * math.pi * 0.2 * 0.25) for h in (1, 0.5, 0.25)]
    assert study["quantities"][0]["values"] == pytest.approx(fx)
    assert json.load(open(tmp_path / "campaign.convergence" / "mu-0.001.values.json")) == [{"Fx": v} for v in
                                                                                    study["quantities"][0]["values"]]


def test_a_time_study_gives_its_sizes(tmp_path, mock, capsys):
    text = ('base = "input.toml"\nlinks = []\n[[axis]]\nname = "k"\nkind = "time"\nvalues = [1, 0.5]\n'
            '[[qoi]]\nname = "Fx"\nfile = "forces_wall.csv"\nvalue = "Fx_pressure"\nreduce = "last"\n')
    path = case(tmp_path, text, CARTESIAN.replace("t_stop = 1.0", "t_stop = 0.1"))
    assert cli("run", path) == 0
    capsys.readouterr()
    assert cli("convergence", path) == 0
    argv = json.load(open(tmp_path / "campaign.convergence" / "all.json"))["argv"]
    assert argv[argv.index("--sizes") + 1] == "1.0,0.5"


REAL = os.environ.get("MALLARD_EXECUTABLE") or shutil.which("mallard")


WAVE = """\
[run]
t_stop = 0.05
cfl = 0.5
[mesh]
type = "cartesian"
Nx = 8
Ny = 8
Lx = 1.0
Ly = 1.0
[[periodic]]
zones = ["left", "right"]
[[periodic]]
zones = ["bottom", "top"]
[initialize]
type = "analytical"
rho = "1.0 + 0.2 * sin(2 * pi * x) * sin(2 * pi * y)"
u = ["1.0", "0.5"]
p = "1.0"
[numerics]
riemann_solver = "HLLC"
time_integrator = "SSPRK3"
[numerics.face_reconstruction]
type = "MUSCL"
limiter = "none"
[physics]
type = "euler"
gamma = 1.4
p_ref = 1.0
T_ref = 1.0
rho_ref = 1.0
[integrals]
interval = 1
"""


@pytest.mark.skipif(REAL is None, reason="needs a mallard build on PATH")
def test_a_real_mesh_study_observes_the_schemes_order(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MALLARD_EXECUTABLE", REAL)
    text = ('base = "input.toml"\nlinks = []\n[run]\nthreads = 2\nconcurrency = 2\n'
            '[[axis]]\nname = "h"\nkind = "mesh"\nvalues = [1, 0.5, 0.25]\n'
            '[[qoi]]\nname = "rho2"\nfile = "integrals.csv"\nvalue = "DENSITY_SQUARED"\nreduce = "last"\n')
    (tmp_path / "input.toml").write_text(WAVE)
    (tmp_path / "campaign.toml").write_text(text)
    assert cli("run", tmp_path / "campaign.toml") == 0
    capsys.readouterr()
    assert cli("convergence", tmp_path / "campaign.toml", "--format", "json") == 0
    q = json.loads(capsys.readouterr().out)["groups"][0]["quantities"][0]
    assert q["name"] == "rho2" and q["behavior"] == "monotonic"
    assert q["estimate"]["order"] == pytest.approx(2.0, abs=0.5)


CONTINUED = """\
base = "input.toml"
links = []
[run]
concurrency = 3
[continuation]
{weights}
[[axis]]
name = "physics.mu"
values = [0.001, 0.004, 0.002, 0.003]
{extra}
"""

RESTARTS = BASE.replace('filename = "box.msh"', 'filename = "box.msh"\nNx = 64') + \
    '[[write_data]]\nformat = "restart"\nprefix = "restart"\ninterval = 50\n'


def test_continuation_sources_are_a_nearest_neighbor_tree(tmp_path, mock):
    c = spec.load(case(tmp_path, CONTINUED.format(weights="weights = {h = 0.0}", extra='[[axis]]\nname = "k"\nvalues = ["a", "b"]\n'
                                                       '[[axis]]\nname = "h"\nkind = "mesh"\nvalues = [1, 0.5]\n'
                                                       'set = {"mesh.Nx" = "round(64 / h)"}'), RESTARTS))
    from mallard.campaign import continuation
    pts = {p.name: p for p in points.plan(c)}
    src = continuation.sources(c, list(pts.values()))
    assert [n for n, s in src.items() if s is None] == ["mu-0.001_k-a_h-1", "mu-0.001_k-b_h-1"]  # one tree per k
    for name, s in src.items():
        if s is not None:  # the nearest: same k, the next mu or the same mu on the other mesh (h weighs nothing)
            a, b = pts[name].values, pts[s].values
            assert a["k"] == b["k"] and abs(a["physics.mu"] - b["physics.mu"]) in (0.0, pytest.approx(0.001))
    assert src["mu-0.001_k-a_h-0.5"] == "mu-0.001_k-a_h-1"


def test_a_continued_point_starts_from_its_sources_restart_after_it(tmp_path, mock, capsys):
    path = case(tmp_path, CONTINUED.format(weights="", extra=""), RESTARTS + "[mock]\nsleep = 0.2\n")
    assert cli("run", path) == 0
    log = capsys.readouterr().err.splitlines()
    order = [line.split()[1] for line in log if line.startswith("started")]
    assert order == ["mu-0.001", "mu-0.002", "mu-0.003", "mu-0.004"]  # each after its source: a chain
    start = [json.loads(line) for line in open(tmp_path / "points" / "mu-0.003" / "mallard.jsonl")][0]
    assert start["initialize"] == "remap" and start["remap_file"] == "../mu-0.002/restart_000100.restart"
    d = tomlio.load(tmp_path / "points" / "mu-0.003" / "input.toml")
    assert d["initialize"]["mesh"] == {"type": "file", "filename": "../mu-0.002/box.msh", "Nx": 64}
    assert d["physics"]["mu"] == 0.003
    points.materialize(spec.load(path))  # the continued input is not a change of the campaign


def test_a_continued_point_starts_at_zero_time_whatever_its_sources_end(tmp_path, mock):
    path = case(tmp_path, CONTINUED.format(weights="", extra=""), RESTARTS)
    assert cli("run", path) == 0
    d = tomlio.load(tmp_path / "points" / "mu-0.002" / "input.toml")
    assert d["initialize"]["time"] == "zero"
    t = qoi.read_csv(str(tmp_path / "points" / "mu-0.002" / "forces_wall.csv"))["t"]
    assert t.size == 100 and t[0] == pytest.approx(0.01) and t[-1] == pytest.approx(1.0)


def test_status_shows_continued_points_waiting_for_their_sources(tmp_path, mock, capsys):
    path = case(tmp_path, CONTINUED.format(weights="", extra=""), RESTARTS)

    def status():
        capsys.readouterr()
        assert cli("status", path, "--format", "json") == 0
        return [r["status"] for r in json.loads(capsys.readouterr().out)["points"]]

    assert cli("plan", path) == 0
    assert status() == ["pending", "waiting", "waiting", "waiting"]  # mu 0.001, 0.004, 0.002, 0.003
    assert cli("run", path, "--only", "mu-0.001") == 0
    assert status() == ["done", "waiting", "pending", "waiting"]


def test_a_source_without_restarts_fails_its_continuation_alone(tmp_path, mock, capsys):
    path = case(tmp_path, CONTINUED.format(weights="", extra=""))
    assert cli("run", path) == 1
    assert "wrote no restart file" in capsys.readouterr().err
    assert (tmp_path / "points" / "mu-0.001" / "mallard.jsonl").exists()


@pytest.mark.skipif(REAL is None, reason="needs a mallard build on PATH")
def test_a_real_continuation_remaps_its_source(tmp_path, monkeypatch):
    monkeypatch.setenv("MALLARD_EXECUTABLE", REAL)
    (tmp_path / "input.toml").write_text(WAVE + '[[write_data]]\nformat = "restart"\nprefix = "restart"\n'
                                                'time_interval = 0.05\n')
    (tmp_path / "campaign.toml").write_text('base = "input.toml"\nlinks = []\n[run]\nthreads = 2\n[continuation]\n'
                                            '[[axis]]\nname = "h"\nkind = "mesh"\nvalues = [1, 0.5]\n')
    assert cli("run", tmp_path / "campaign.toml") == 0
    start = json.loads(open(tmp_path / "points" / "h-0.5" / "mallard.jsonl").readline())
    files = {f["kind"]: f["path"] for f in start["provenance"].get("files", [])}
    assert files["remap_source"].startswith("../h-1/restart_")
    end = json.loads(open(tmp_path / "points" / "h-0.5" / "mallard.jsonl").read().splitlines()[-1])
    assert end["type"] == "end" and end["steps"] == end["step"] > 0  # from step 0, not the source's last


@pytest.fixture
def scheduler(tmp_path, mock, monkeypatch):
    state = tmp_path / "scheduler"
    state.mkdir()
    for tool in ("sbatch", "squeue", "qsub", "qselect", "kubectl"):
        exe = mock.parent / tool
        exe.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{os.path.join(HERE, "fake_scheduler.py")}" {tool} "$@"\n')
        exe.chmod(0o755)
    monkeypatch.setenv("PATH", f"{mock.parent}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_SCHEDULER_STATE", str(state))
    return state


JOB = '#!/bin/bash\n"$MALLARD_EXECUTABLE" -i input.toml --restart latest\n'
SCHEDULED = """\
base = "input.toml"
[run]
launcher = "{launcher}"
script = "{script}"
concurrency = 2
poll = 0.05
{extra}
[[axis]]
name = "physics.mu"
values = [0.001, 0.002]
"""


@pytest.mark.parametrize("launcher", ["slurm", "pbs"])
def test_a_scheduler_runs_each_point_as_a_job_of_the_script(tmp_path, scheduler, launcher):
    (tmp_path / "job.sh").write_text(JOB)
    path = case(tmp_path, SCHEDULED.format(launcher=launcher, script="job.sh", extra=""))
    assert cli("run", path) == 0
    submitted = sorted(open(scheduler / "submitted").read().splitlines())
    assert [s.split()[:2] for s in submitted] == [["mallard-mu-0.001", str(tmp_path / "points" / "mu-0.001")],
                                                  ["mallard-mu-0.002", str(tmp_path / "points" / "mu-0.002")]]
    status = json.load(open(tmp_path / "points" / "mu-0.001" / "campaign.status.json"))
    assert status["job_name"] == "mallard-mu-0.001" and status["state"] == "done"
    assert open(tmp_path / "points" / "mu-0.001" / "job.sh").read() == JOB


def test_kubernetes_jobs_get_their_name_and_working_directory(tmp_path, scheduler):
    (tmp_path / "job.yaml").write_text('kind: Job\nmetadata:\n  name: {name}\nspec:\n  workingDir: {workdir}\n'
                                       '  args: ["\\"$MALLARD_EXECUTABLE\\" -i input.toml --restart latest"]\n')
    path = case(tmp_path, SCHEDULED.format(launcher="kubernetes", script="job.yaml",
                                           extra=f'container_root = "{tmp_path}"'))
    assert cli("run", path) == 0
    manifest = open(tmp_path / "points" / "mu-0.001" / "job.yaml").read()
    assert "name: mallard-mu-0-001\n" in manifest and f"workingDir: {tmp_path}/points/mu-0.001\n" in manifest


def test_run_without_waiting_submits_and_status_follows(tmp_path, scheduler, capsys):
    (tmp_path / "job.sh").write_text(JOB)
    path = case(tmp_path, SCHEDULED.format(launcher="slurm", script="job.sh", extra=""),
                BASE + "[mock]\nsleep = 1.0\n")
    assert cli("run", path, "--no-wait", "--format", "json") == 0
    rows = json.loads(capsys.readouterr().out)["points"]
    assert [r["status"] for r in rows] == ["running", "running"]
    assert cli("run", path) == 0  # follows the jobs it submitted, submits nothing new
    assert len(open(scheduler / "submitted").read().splitlines()) == 2


def test_a_continued_point_waits_for_a_source_job_outside_only(tmp_path, scheduler):
    (tmp_path / "job.sh").write_text(JOB)
    path = case(tmp_path, SCHEDULED.format(launcher="slurm", script="job.sh", extra="") + "[continuation]\n",
                RESTARTS + "[mock]\nsleep = 1.0\n")
    assert cli("run", path, "--only", "mu-0.001", "--no-wait") == 0
    assert cli("run", path, "--only", "mu-0.002", "--no-wait") == 0
    assert len(open(scheduler / "submitted").read().splitlines()) == 1  # its source's job is still running
    assert cli("run", path) == 0
    assert tomlio.load(tmp_path / "points" / "mu-0.002" / "input.toml")["initialize"]["type"] == "remap"


@pytest.mark.parametrize("extra, message", [("ranks = 2", "is for the local launcher"),
                                            ('script = "missing.sh"', "does not exist")])
def test_scheduler_configuration_errors(tmp_path, scheduler, extra, message):
    text = SCHEDULED.format(launcher="slurm", script="job.sh", extra=extra)
    if "script" in extra:
        text = text.replace('script = "job.sh"\n', "")
    (tmp_path / "job.sh").write_text(JOB)
    with pytest.raises(spec.CampaignError, match=message):
        spec.load(case(tmp_path, text))


def real_mallard(*argv, cwd):
    env = dict(os.environ, MALLARD_PYTHON=sys.executable)
    return subprocess.run([REAL, *map(str, argv)], cwd=cwd, env=env, capture_output=True, text=True)


@pytest.mark.skipif(REAL is None, reason="needs a mallard build on PATH")
@pytest.mark.parametrize("command", ["plan", "run", "status", "results", "convergence", "keys"])
def test_mallard_campaign_takes_the_drivers_options(tmp_path, command):
    help_page = real_mallard("campaign", command, "--help", cwd=tmp_path)
    assert help_page.returncode == 0, help_page.stderr
    listed = {w.split(",")[0] for line in help_page.stdout.splitlines() for w in line.split()[:1]
              if line.startswith("  -") and w.startswith("--") and w != "--help"}
    sub = campaign_main.parsers()[1][command]
    driver = {s for a in sub._actions for s in a.option_strings if s.startswith("--") and s != "--help"}
    assert listed == driver


@pytest.mark.skipif(REAL is None, reason="needs a mallard build on PATH")
def test_mallard_campaign_runs_the_driver_with_this_mallard(tmp_path):
    (tmp_path / "input.toml").write_text(WAVE)
    (tmp_path / "campaign.toml").write_text('base = "input.toml"\nlinks = []\n[run]\nthreads = 2\n'
                                            '[[axis]]\nname = "physics.gamma"\nvalues = [1.4, 1.3]\n')
    ran = real_mallard("campaign", "run", "campaign.toml", "--only", "*1.3", "--format", "json", cwd=tmp_path)
    assert ran.returncode == 0, ran.stderr
    rows = json.loads(ran.stdout)["points"]
    assert [(r["name"], r["status"]) for r in rows] == [("gamma-1.3", "done")]


@pytest.mark.parametrize("command", ["status", "results", "convergence"])
def test_a_missing_base_input_is_an_error_naming_base(tmp_path, mock, capsys, command):
    path = case(tmp_path, 'base = "input.toml"\n[[axis]]\nname = "h"\nkind = "mesh"\nvalues = [1, 0.5]\n'
                          '[[qoi]]\nname = "Fx"\nfile = "forces_wall.csv"\nvalue = "Fx_pressure"\n')
    os.remove(tmp_path / "input.toml")
    assert cli(command, path) == 1
    assert "input.toml does not exist" in capsys.readouterr().err
    assert cli(command, path, "--format", "json") == 1
    error = json.loads(capsys.readouterr().out)["errors"][0]
    assert (error["section"], error["key"], error["line"]) == ("", "base", 1)


def test_errors_as_json_name_the_file_table_key_and_line(tmp_path, mock, capsys):
    path = case(tmp_path, 'base = "input.toml"\n[[axis]]\nname = "a"\nvalues = [1]\n'
                          '[[axis]]\nname = "b"\nrange = [2, 1]\nn = 2\n')
    assert cli("plan", path, "--format", "json") == 1
    out = json.loads(capsys.readouterr().out)
    assert out["schema"] == "mallard-campaign-error" and out["command"] == "plan"
    assert out["errors"] == [{"file": path, "section": "axis[1]", "key": "range", "line": 7,
                              "message": "low must be below high"}]
    (tmp_path / "campaign.toml").write_text('base = "input.toml"\nlinks = []\nlink = 1\n[run]\nlauncher = "local"\n'
                                            'thread = 2\n[[axis]]\nname = "physics.mu"\nvalues = [1.0]\n')
    cli("plan", path, "--format", "json")
    errors = json.loads(capsys.readouterr().out)["errors"]
    assert [(e["section"], e["key"], e["line"], e["message"]) for e in errors] == [
        ("", "link", 3, "unknown key"), ("run", "thread", 6, "unknown key")]
    (tmp_path / "campaign.toml").write_text('base = "input.toml"\n[[axis]]\nname = "a"\nvalues = [1]\n'
                                            'set = {"boundaries[inlet].u" = 1}\n')
    cli("plan", path, "--format", "json")
    error = json.loads(capsys.readouterr().out)["errors"][0]
    assert (error["section"], error["key"], error["line"]) == ("axis[0].set", "boundaries[inlet].u", 5)
    (tmp_path / "campaign.toml").write_text('base = "input.toml"\n[[axis]]\nname = \n')
    cli("plan", path, "--format", "json")
    assert json.loads(capsys.readouterr().out)["errors"][0]["line"] == 3


def test_plan_dry_run_lists_values_keys_and_t_stop_writing_nothing(tmp_path, mock, capsys):
    path = case(tmp_path, SWEEP.replace('"run.cfl" = "2 * 0.4"', '"run.t_stop" = "10 / Re"'))
    assert cli("plan", path, "--dry-run", "--format", "json") == 0
    out = json.loads(capsys.readouterr().out)
    assert out["dry_run"] and not (tmp_path / "points").exists()
    p = out["points"][3]
    assert (p["name"], p["values"], p["t_stop"]) == ("Re-100_U-0.1", {"Re": 100, "U": pytest.approx(0.1)}, 0.1)
    assert p["settings"]["physics.mu"] == pytest.approx(0.002)
    (tmp_path / "template.toml").write_text('template = "box"\nlinks = []\n[[axis]]\nname = "physics.mu"\n'
                                            'values = [0.001]\n')
    assert cli("plan", tmp_path / "template.toml", "--dry-run", "--format", "json") == 0
    assert json.loads(capsys.readouterr().out)["points"][0]["t_stop"] == 1.0
    assert not (tmp_path / "points").exists()


def test_status_rows_carry_axis_values_and_t_stop_before_plan(tmp_path, mock, capsys):
    path = case(tmp_path, CONTINUED.format(weights="", extra=""), RESTARTS)
    assert cli("status", path, "--format", "json") == 0
    rows = json.loads(capsys.readouterr().out)["points"]
    assert [(r["values"], r["t_stop"], r["continue_from"]) for r in rows[:2]] == [
        ({"physics.mu": 0.001}, 1.0, None), ({"physics.mu": 0.004}, 1.0, "mu-0.003")]


def test_run_streams_its_events_as_json_lines(tmp_path, mock, capsys):
    path = case(tmp_path, RUNS.format(run=""), BASE + "[mock]\nprogress_sleep = 0.1\ndiverge_above_mu = 0.0035\n")
    assert cli("run", path, "--format", "jsonl") == 1
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert events[0]["type"] == "start" and events[0]["schema"] == "mallard-campaign-events"
    assert events[0]["points"] == ["mu-0.001", "mu-0.002", "mu-0.003", "mu-0.004"]
    by = {}
    for e in events[1:-1]:
        by.setdefault(e["point"], []).append(e)
    for name, mine in by.items():
        kinds = [e["type"] for e in mine]
        assert kinds[0] == "started" and kinds[-1] == ("failed" if name == "mu-0.004" else "finished"), kinds
    progress = [e for e in by["mu-0.001"] if e["type"] == "progress"]
    assert progress and 0 < progress[0]["t"] <= progress[0]["t_stop"] == 1.0
    assert by["mu-0.004"][-1]["outcome"] == "diverged" and by["mu-0.004"][-1]["retry"] is False
    done = events[-1]
    assert done["type"] == "done" and done["exit_status"] == 1 and len(done["points"]) == 4


def test_run_reports_an_error_as_a_json_line(tmp_path, mock, capsys):
    from mallard.campaign import runner
    path = case(tmp_path, RUNS.format(run=""))
    with runner.Lock(str(tmp_path / "points")):
        assert cli("run", path, "--format", "jsonl") == 1
    (line,) = capsys.readouterr().out.splitlines()
    error = json.loads(line)
    assert error["type"] == "error" and "another driver" in error["errors"][0]["message"]


def test_the_key_catalog_is_what_the_driver_reads(tmp_path, mock, capsys, monkeypatch):
    from mallard.campaign import keys, runner
    assert cli("keys", "--format", "json") == 0
    catalog = json.loads(capsys.readouterr().out)
    assert catalog["schema"] == "mallard-campaign-keys"
    k = catalog["keys"]
    assert k["axis"]["form"] == "array" and k["run"]["form"] == "table"
    assert k["run.launcher"]["values"] == sorted(runner.LAUNCHERS, key=keys.LAUNCHERS.index)
    assert k["run.script"]["launchers"] == ["slurm", "pbs", "kubernetes"] and k["run.ranks"]["launchers"] == ["local"]
    assert k["run.poll"]["default_by"]["defaults"]["slurm"] == "15.0" and k["qoi.name"]["required"]
    assert k["axis.n"]["applies"] == {"axis.range": True, "design.type": ["product"]}
    read = set()
    get = spec.Table.get

    def recording(self, key):
        read.add(f"{self.section}.{key}" if self.section else key)
        return get(self, key)

    monkeypatch.setattr(spec.Table, "get", recording)
    spec.load(case(tmp_path, 'base = "input.toml"\n[design]\n[run]\n[continuation]\nweights = {a = 1}\n'
                             '[[axis]]\nname = "a"\nvalues = [1]\n[[qoi]]\nname = "q"\nfile = "f.csv"\nvalue = "a"\n'))
    assert read == set(k)  # the driver reads every key the catalog lists, and only those
    c = spec.load(case(tmp_path, 'base = "input.toml"\n[run]\n[[axis]]\nname = "a"\nvalues = [1]\n[design]\n'))
    for path, attr in (("run.concurrency", c.run.concurrency), ("run.retries", c.run.retries),
                       ("run.mpirun", c.run.mpirun), ("design.seed", c.design.seed),
                       ("axis.spacing", c.axes[0].spacing), ("directory", c.directory)):
        assert k[path]["default"] == keys.toml(attr), path
    assert c.run.poll == float(k["run.poll"]["default_by"]["defaults"]["local"])


def test_the_guides_key_tables_are_the_catalogs():
    p = subprocess.run([sys.executable, os.path.join(HERE, "..", "..", "tools", "docs", "campaign_keys.py"), "--check"],
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
