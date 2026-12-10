"""Which solvers the commands of mallard-solver (tools/solver/mallard_solver) run when mallard-solver-cuda13 is
installed: the CUDA ones where the NVIDIA driver can run them, else the CPU ones, saying why."""
import os
import sys
import types

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools", "solver"))
import mallard_solver  # noqa: E402


@pytest.fixture
def launched(monkeypatch, tmp_path):
    """Runs mallard_solver.mallard() with mallard_cuda installed at tmp_path/cuda, returning the executable and
    the environment it would be started with."""
    monkeypatch.setitem(sys.modules, "mallard_cuda", types.SimpleNamespace(BIN=str(tmp_path / "cuda")))
    monkeypatch.setattr(mallard_solver, "bin_dir", lambda: str(tmp_path / "cpu"))
    monkeypatch.setattr(os.path, "exists", lambda path: True)
    monkeypatch.delenv("MALLARD_DATA_DIR", raising=False)
    started = {}

    def execv(exe, argv):
        started.update(exe=exe, argv=argv, data_dir=os.environ.get("MALLARD_DATA_DIR"))

    monkeypatch.setattr(os, "execv", execv)

    def launch(why):
        monkeypatch.setattr(mallard_solver, "_cuda_driver", lambda: why)
        mallard_solver.mallard()
        return started

    return launch


def test_a_usable_gpu_runs_the_cuda_solvers_with_this_package_share(launched, tmp_path):
    started = launched(None)
    assert started["exe"] == str(tmp_path / "cuda" / "mallard2d") and started["argv"][0] == "mallard"
    assert started["data_dir"] == mallard_solver.SHARE


def test_without_a_usable_gpu_the_cpu_solvers_run_and_say_why(launched, tmp_path, capsys):
    started = launched("no NVIDIA GPU visible")
    assert started["exe"] == str(tmp_path / "cpu" / "mallard2d") and started["data_dir"] is None
    assert "no NVIDIA GPU visible, so the CPU solvers run" in capsys.readouterr().err
