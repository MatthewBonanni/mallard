"""`mallard validate` (tools/mallard/validate.py): the case registry, the comparison of metrics with their
tolerances, and a case run end to end through the front end.

The end-to-end tests need a 2D build: MALLARD_EXECUTABLE, or mallard on PATH.
"""
import json
import math
import os
import shutil
import subprocess
import textwrap

import pytest

from mallard import _lib, validate

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

CASE = """
[[case]]
name = "demo"
title = "Demo"
validates = "a demonstration"
reference = "zero"
reference_kind = "exact"
dim = 2
cpu_minutes = 0.1
run = ["input.toml"]
"""


def write_case(tmp_path, text):
    path = tmp_path / validate.FILE
    path.write_text(textwrap.dedent(text))
    return str(path)


def test_every_case_of_the_repository_names_files_it_has():
    cases = validate.cases(ROOT)
    assert cases, "no validate.toml under examples/"
    for c in cases:
        for v in filter(None, (c["full"], c["reduced"])):
            for r in v["run"]:
                assert os.path.exists(os.path.join(c["directory"], r["input"])), (c["name"], r["input"])
            for p in v["post"]:
                assert os.path.exists(os.path.join(c["directory"], p[0])), (c["name"], p[0])


@pytest.mark.parametrize("metric, value, reference, expected", [
    ({"max": 1e-10}, 2e-14, None, True),
    ({"max": 1e-10}, 2e-10, None, False),
    ({"min": 0.1, "max": 0.2}, 0.05, None, False),
    ({"reference": 0.02, "abs": 0.005}, 0.024, None, True),
    ({"reference": 0.02, "abs": 0.005}, 0.026, None, False),
    ({"rel": 0.01}, 1.005, 1.0, True),
    ({"rel": 0.01}, 1.02, 1.0, False),
    ({"rel": 0.01}, -1.0, -1.005, True),
    ({"abs": 1.0}, 0.0, None, False),
    ({"max": 1.0}, math.nan, None, False),
    ({"max": 1.0}, None, None, False),
])
def test_compare_holds_a_value_to_its_tolerance(metric, value, reference, expected):
    assert validate.compare(metric, value, reference)[0] is expected


def test_the_case_reference_wins_over_the_scripts():
    ok, ref = validate.compare({"reference": 2.0, "abs": 0.1}, 2.05, reference=1.0)
    assert ok and ref == 2.0


@pytest.mark.parametrize("metric, message", [
    ('name = "e"\nquantity = "error"\nmaxx = 1e-3', "unknown key maxx"),
    ('name = "e"\nquantity = "error"', "give its tolerance"),
    ('name = "e"\nquantity = "error"\nmax = "1e-3"', "must be a number"),
])
def test_load_refuses_a_metric_it_cannot_compare(tmp_path, metric, message):
    path = write_case(tmp_path, CASE + "[[case.metric]]\n" + metric + "\n")
    with pytest.raises(validate.CaseError, match=message):
        validate.load(path)


def test_a_gpu_case_needs_a_reduced_variant(tmp_path):
    text = CASE.replace("cpu_minutes = 0.1", "gpu_hours = 2") + '[[case.metric]]\nname = "e"\nquantity = "e"\nmax = 1\n'
    with pytest.raises(validate.CaseError, match="reduced"):
        validate.load(write_case(tmp_path, text))


def test_the_reduced_variant_replaces_runs_and_tolerances(tmp_path):
    text = CASE + textwrap.dedent("""
        [[case.metric]]
        name = "e"
        quantity = "error"
        max = 1e-6

        [case.reduced]
        cpu_minutes = 0.01
        run = [{input = "input.toml", set = ["t_stop=0.1"]}]
        metric = [{name = "e", quantity = "error", max = 1e-3}]
        """)
    (case,) = validate.load(write_case(tmp_path, text))
    assert validate.variant(case, reduced=False)["metric"][0]["max"] == 1e-6
    reduced = validate.variant(case, reduced=True)
    assert reduced["metric"][0]["max"] == 1e-3
    assert reduced["run"] == [{"input": "input.toml", "set": ["t_stop=0.1"]}]


def test_verdict_by_hand_fails_a_metric_beyond_its_tolerance(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv(validate.METRICS_ENV, raising=False)
    write_case(tmp_path, CASE + '[[case.metric]]\nname = "e"\nquantity = "error"\nmax = 1e-6\n')
    assert validate.verdict(tmp_path, {"e": 1e-7}) == 0
    assert validate.verdict(tmp_path, {"e": 1e-5}) == 1
    assert "FAIL" in capsys.readouterr().out
    with pytest.raises(validate.CaseError, match="no metric f"):
        validate.verdict(tmp_path, {"f": 0.0})


def mallard_validate(*args, data_dir=None, cwd=None):
    env = dict(os.environ)
    if data_dir:
        env["MALLARD_DATA_DIR"] = str(data_dir)
    return subprocess.run([_lib.executable(), "validate", *args], capture_output=True, text=True, env=env, cwd=cwd)


def test_list_through_the_front_end_describes_every_case():
    p = mallard_validate("--list", "--format", "json", data_dir=ROOT)
    assert p.returncode == 0, p.stderr
    listed = json.loads(p.stdout)["cases"]
    assert [c["name"] for c in listed] == [c["name"] for c in validate.cases(ROOT)]
    assert all(c["metrics"] and all(m["tolerance"] for m in c["metrics"]) for c in listed)


def test_a_case_runs_and_passes_with_its_provenance(tmp_path):
    p = mallard_validate("heated_wall", "--output", str(tmp_path), "--kokkos-num-threads=2", data_dir=ROOT)
    assert p.returncode == 0, p.stdout + p.stderr
    report = json.loads((tmp_path / "heated_wall" / validate.REPORT).read_text())
    assert report["result"] == "pass"
    assert {m["name"] for m in report["metrics"]} == {"energy_balance", "local_heat"}
    assert all(m["value"] is not None for m in report["metrics"])
    assert report["provenance"]["mallard"] and report["seconds"] > 0
    assert (tmp_path / "heated_wall" / "validate.html").exists()


def test_a_metric_beyond_its_tolerance_fails_the_case(tmp_path):
    data = tmp_path / "data"
    case = data / "examples" / "heated_wall"
    shutil.copytree(os.path.join(ROOT, "examples", "heated_wall"), case)
    os.symlink(os.path.join(ROOT, "tools"), data / "tools")
    toml = case / validate.FILE
    toml.write_text(toml.read_text().replace("max = 1e-10", "max = 0"))
    p = mallard_validate("heated_wall", "--output", str(tmp_path / "out"), "--format", "json",
                         "--kokkos-num-threads=2", data_dir=data)
    assert p.returncode == 1, p.stdout + p.stderr
    (report,) = json.loads(p.stdout)["cases"]
    verdicts = {m["name"]: m["pass"] for m in report["metrics"]}
    assert verdicts == {"energy_balance": False, "local_heat": True}


def test_an_unknown_case_is_a_usage_error():
    p = mallard_validate("no_such_case", data_dir=ROOT)
    assert p.returncode == 2 and "no case no_such_case" in p.stderr


SCRIPT = '''
import os, sys
from mallard import validate
here = os.path.dirname(os.path.abspath(__file__))
text = open(os.path.join(here, "box.toml")).read()
first = validate.run("runs/box", text)
stamp = os.path.getmtime(os.path.join(first, "log.txt"))
validate.run("runs/box", text)
with open(os.path.join(validate.figures(), "box.png"), "wb") as f:
    f.write(b"\\x89PNG\\r\\n\\x1a\\n")
reran = os.path.getmtime(os.path.join(first, "log.txt")) != stamp
sys.exit(validate.verdict(here, {"reruns": float(reran)}))
'''


def test_a_case_of_scripts_runs_mallard_once_per_input_and_reports_its_figures(tmp_path):
    data = tmp_path / "data"
    case = data / "validation" / "box"
    case.mkdir(parents=True)
    os.symlink(os.path.join(ROOT, "tools"), data / "tools")
    shutil.copy(os.path.join(ROOT, "examples", "heated_wall", "input.toml"), case / "box.toml")
    (case / "box.py").write_text(SCRIPT)
    (case / validate.FILE).write_text(CASE.replace('"demo"', '"box"').replace('run = ["input.toml"]',
                                      'post = [["box.py"]]') +
                                      '[[case.metric]]\nname = "reruns"\nquantity = "reruns"\nmax = 0\n')
    p = mallard_validate("box", "--output", str(tmp_path / "out"), "--kokkos-num-threads=2", data_dir=data)
    assert p.returncode == 0, p.stdout + p.stderr
    work = tmp_path / "out" / "box"
    report = json.loads((work / validate.REPORT).read_text())
    assert report["figures"] == ["figures/box.png"]
    assert "data:image/png;base64" in (work / "validate.html").read_text()
    assert '"threads":2,' in (work / "runs" / "box" / "mallard.jsonl").read_text()


def test_run_raises_with_the_error_of_a_failed_run(tmp_path):
    with pytest.raises(RuntimeError, match="E-INPUT"):
        validate.run(tmp_path / "bad", "[run]\nt_stop = 1.0\n[nonsense]\nkey = 1\n")
