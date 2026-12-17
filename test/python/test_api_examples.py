"""The programs of the API guides (examples/api/), run as a reader would run them.

The C++ programs are those a build compiles (build/examples/api/, found from build/src/mallard on PATH, or
MALLARD_API_EXAMPLES); the Python programs need the solver bindings. Each runs in a directory of its own, in a
process of its own (Kokkos starts once per process), on 2 threads. With MALLARD_TEST_MPI=1 (a build with MPI and
mpi4py), the tutorials also run on 2 ranks, and the programs that need MPI run. Skipped without a 2D build: the
programs' cases are 2D.
"""
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import mallard
from mallard import _solver

ROOT = Path(__file__).resolve().parents[2]
SOURCES = ROOT / "examples" / "api"
MPI = os.environ.get("MALLARD_TEST_MPI") == "1" and shutil.which("mpirun") is not None
NEEDS_MPI = {"communicator"}
MODULES = {"tube"}  # imported by the programs, not run


def built_examples():
    if "MALLARD_API_EXAMPLES" in os.environ:
        return Path(os.environ["MALLARD_API_EXAMPLES"])
    try:
        return Path(mallard._lib.executable()).resolve().parent.parent / "examples" / "api"
    except RuntimeError:
        return None


BUILT = built_examples()
HAS_2D = _solver._has_extension(2)
cpp = pytest.mark.skipif(not BUILT or not (BUILT / "tutorial").exists(),
                         reason="needs a 2D build of examples/api (build/examples/api)")
python = pytest.mark.skipif(not HAS_2D, reason="needs the 2D solver bindings (-DMallard_ENABLE_PYTHON_BINDINGS=ON)")
mpi = pytest.mark.skipif(not MPI, reason="needs MALLARD_TEST_MPI=1 and mpirun")


def sod(d):
    """examples/sod, cut to a few steps: what `mallard new sod` gives a reader, run quickly."""
    text = (ROOT / "examples" / "sod" / "input.toml").read_text()
    assert "t_stop = 0.2\n" in text
    (d / "input.toml").write_text(text.replace("t_stop = 0.2\n", "t_stop = 0.002\n"))


SETUP = {"first_run": sod}


def run(command, d, ranks=1):
    env = {**os.environ, "OMP_NUM_THREADS": "2", "KOKKOS_NUM_THREADS": "2", "MPLBACKEND": "Agg"}
    if ranks > 1:
        command = ["mpirun", "-n", str(ranks), "--oversubscribe"] + command
        env = {k: v for k, v in env.items() if not k.startswith(("OMPI_", "PMIX_", "PRTE_", "PMI_"))}
        env.update(OMP_NUM_THREADS="1", KOKKOS_NUM_THREADS="1")
    result = subprocess.run(command, cwd=d, env=env, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, f"{' '.join(command)} failed:\n{result.stdout[-4000:]}\n{result.stderr[-4000:]}"
    return result.stdout


def prepared(tmp_path, name):
    d = tmp_path / name
    d.mkdir()
    if name in SETUP:
        SETUP[name](d)
    return d


def cpp_command(name):
    return [str(BUILT / name)]


def python_command(name):
    return [sys.executable, str(SOURCES / f"{name}.py")]


@cpp
@pytest.mark.parametrize("name", sorted(p.stem for p in SOURCES.glob("*.cpp")))
def test_cpp_program(name, tmp_path):
    run(cpp_command(name), prepared(tmp_path, name))


@python
@pytest.mark.parametrize("name", sorted(p.stem for p in SOURCES.glob("*.py") if p.stem not in NEEDS_MPI | MODULES))
def test_python_program(name, tmp_path):
    run(python_command(name), prepared(tmp_path, name))


@python
def test_the_notebook_runs_cell_by_cell(tmp_path):
    """The code cells, in order, as a kernel runs them; matplotlib draws without a display."""
    pytest.importorskip("matplotlib")
    notebook = json.loads((SOURCES / "notebook.ipynb").read_text())
    cells = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
    d = prepared(tmp_path, "notebook")
    (d / "notebook.py").write_text("\n\n".join(cells) + '\nplt.savefig("notebook.png")\n')
    run([sys.executable, "notebook.py"], d)
    assert (d / "notebook.png").stat().st_size > 0


def results(out):
    """The tutorial's result lines: steps, and the change of mass."""
    steps = re.findall(r"^(\d+) steps to t = ", out, re.M)
    change = re.findall(r"^mass \S+ kg/m, changed by (\S+)$", out, re.M)
    return steps, [float(c) for c in change]


@cpp
@python
def test_both_tutorials_run_the_same_case_and_conserve_mass(tmp_path):
    a = run(cpp_command("tutorial"), prepared(tmp_path, "cpp"))
    b = run(python_command("tutorial"), prepared(tmp_path, "python"))
    (steps_a, change_a), (steps_b, change_b) = results(a), results(b)
    assert steps_a == steps_b and len(steps_a) == 1, (a, b)
    assert change_a[0] < 1e-12 and change_b[0] < 1e-12
    for d in ("cpp", "python"):
        assert (tmp_path / d / "solut" / "tube.pvd").exists()


@mpi
@cpp
@python
@pytest.mark.parametrize("language", ["cpp", "python"])
def test_a_tutorial_on_two_ranks_prints_once_and_takes_the_steps_of_one(language, tmp_path):
    command = cpp_command("tutorial") if language == "cpp" else python_command("tutorial")
    one = run(command, prepared(tmp_path, "one"))
    two = run(command, prepared(tmp_path, "two"), ranks=2)
    assert results(two)[0] == results(one)[0] and len(results(two)[0]) == 1, two
    assert "rank 0 of 2 ranks" in two, two


@mpi
@python
def test_mallard_runs_on_half_of_the_ranks(tmp_path):
    out = run(python_command("communicator"), prepared(tmp_path, "communicator"), ranks=2)
    assert out.count("steps on") == 1 and "5 steps on 1 of 2 ranks" in out, out
