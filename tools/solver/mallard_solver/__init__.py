"""Mallard's solvers, as the wheels of mallard-solver carry them (docker/wheel.sh), and the commands mallard,
mallard2d and mallard3d that run them. Starting a solver imports nothing but os and sys: the Python package
mallard (mallard-python, a dependency) is not loaded."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
# Examples, mechanisms, templates and the key catalog, as cmake --install lays out share/mallard: the solvers
# find it at bin/../share/mallard, and installs call it MALLARD_SHARE
SHARE = os.path.join(HERE, "share", "mallard")
# /proc/cpuinfo's names of the features that x86-64-v3 adds (abm: LZCNT)
_X86_64_V3 = {"avx", "avx2", "bmi1", "bmi2", "f16c", "fma", "abm", "movbe", "xsave"}


def _x86_64_v3():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("flags"):
                    return _X86_64_V3 <= set(line.partition(":")[2].split())
    except OSError:
        pass
    return False


def bin_dir():
    """The directory of the solvers this CPU runs: the x86-64-v3 build where the CPU has its features, else the
    baseline; MALLARD_CPU=baseline picks the baseline."""
    v3 = os.path.join(HERE, "bin-x86-64-v3")
    if os.environ.get("MALLARD_CPU") != "baseline" and os.path.isdir(v3) and _x86_64_v3():
        return v3
    return os.path.join(HERE, "bin")


def _run(solver, name):
    exe = os.path.join(bin_dir(), solver)
    if not os.path.exists(exe):
        sys.exit(f"{name}: {exe} is missing: reinstall mallard-solver")
    # Run as mallard, a solver is the front end that runs the solver of the case's dimension (src/front_end.h)
    os.execv(exe, [name] + sys.argv[1:])


def mallard():
    _run("mallard2d", "mallard")


def mallard2d():
    _run("mallard2d", "mallard2d")


def mallard3d():
    _run("mallard3d", "mallard3d")


def _gui():
    try:
        import mallard_gui
    except ImportError:
        sys.exit('mallard-gui is not installed: uv tool install --reinstall "mallard-solver[gui]"')
    sys.exit(mallard_gui.main())
