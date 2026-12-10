"""The mallard, mallard2d and mallard3d commands of a mallard-python wheel (docker/wheel.sh), which runs the
solvers it carries in mallard/_solver: the x86-64-v3 build where the CPU has its features, else the baseline.
Kept apart from the mallard package so that starting the solver imports nothing but os and sys."""
import os
import sys

_SOLVER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mallard", "_solver")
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
    """The directory of the solvers this CPU runs; MALLARD_CPU=baseline picks the baseline build."""
    v3 = os.path.join(_SOLVER, "bin-x86-64-v3")
    if os.environ.get("MALLARD_CPU") != "baseline" and os.path.isdir(v3) and _x86_64_v3():
        return v3
    return os.path.join(_SOLVER, "bin")


def _run(solver, name):
    exe = os.path.join(bin_dir(), solver)
    if not os.path.exists(exe):
        sys.exit(f"{name}: this installation of mallard-python has no solver ({exe}); it is in the wheels of "
                 "PyPI, or put a mallard of a Mallard install on PATH")
    # Run as mallard, a solver is the front end that runs the solver of the case's dimension (src/front_end.h)
    os.execv(exe, [name] + sys.argv[1:])


def mallard():
    _run("mallard2d", "mallard")


def mallard2d():
    _run("mallard2d", "mallard2d")


def mallard3d():
    _run("mallard3d", "mallard3d")
