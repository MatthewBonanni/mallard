"""Mallard's solvers, as the wheels of mallard-solver carry them (docker/wheel.sh), and the commands mallard,
mallard2d and mallard3d that run them, or the CUDA solvers of mallard-solver-cuda13 where it is installed and
an NVIDIA GPU can run them. Starting a solver imports nothing but os and sys (and ctypes, to ask the NVIDIA
driver): the Python package mallard (mallard-python, a dependency) is not loaded."""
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


def _cuda_driver():
    """Why this machine cannot run the CUDA 13 solvers, or None when it can: an NVIDIA GPU and a driver of CUDA
    13 (R580) or newer."""
    import ctypes

    try:
        cuda = ctypes.CDLL("libcuda.so.1")
    except OSError:
        return "no NVIDIA driver (libcuda.so.1)"
    version, count = ctypes.c_int(0), ctypes.c_int(0)
    if cuda.cuDriverGetVersion(ctypes.byref(version)) != 0 or version.value < 13000:
        return f"the NVIDIA driver supports CUDA {version.value // 1000}.{version.value % 1000 // 10}, not 13"
    if cuda.cuInit(0) != 0 or cuda.cuDeviceGetCount(ctypes.byref(count)) != 0 or count.value == 0:
        return "no NVIDIA GPU visible"
    return None


def cuda_bin_dir():
    """The directory of the CUDA solvers of mallard-solver-cuda13 (uv pip install "mallard-solver[cuda]") when it
    is installed and this machine runs them, else None, saying on stderr why when it is installed."""
    try:
        import mallard_cuda
    except ImportError:
        return None
    why = _cuda_driver()
    if why is None:
        return mallard_cuda.BIN
    print(f"mallard: {why}, so the CPU solvers run: mallard-solver-cuda13 needs an NVIDIA GPU and its driver, "
          "R580 or newer", file=sys.stderr)
    return None


def _run(solver, name):
    cuda = cuda_bin_dir()
    if cuda:
        # The CUDA solvers have no share/mallard beside them: this package's
        os.environ.setdefault("MALLARD_DATA_DIR", SHARE)
    exe = os.path.join(cuda or bin_dir(), solver)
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
