# Installation

## Quick start

Most people need one command. **What do you want?** [The solver](#the-solver), on your machine or a cluster. [Everything](#everything): the solver, Python API, and desktop GUI. [The desktop app](#the-desktop-app) alone. [The Python API](#the-python-api) alone, to read results.

### The solver

**Your machine** (Linux or macOS), with no compiler. The [wheels on PyPI](#pypi), CPU, one node:

```sh
uv tool install mallard-solver              # NVIDIA GPUs (Linux): uv tool install "mallard-solver[cuda]"
mallard install verify
```

**A cluster, supercomputer, or workstation**, CPUs or GPUs. [Spack](#spack) builds Mallard for your compilers, MPI, and GPUs. With [Spack set up](https://spack.readthedocs.io/en/latest/getting_started.html):

```sh
spack install mallard                       # GPUs: +cuda cuda_arch=80 (A100), 90 (H100); +rocm amdgpu_target=gfx942 (MI300X)
spack load mallard && mallard install verify
```

Make it a module of your own in a minute: [Modules (HPC)](#modules-hpc).

**Linux with no root, no compiler, and no Python.** A [portable binary](#portable-binaries), CPU:

```sh
v=0.12.0 mpi=mpich   # or mpi=openmpi: match your cluster's MPI (mpirun --version)
a=mallard-$v-linux-$(uname -m)-cpu-$mpi.tar.gz
curl -fL --remote-name-all https://github.com/MatthewBonanni/mallard/releases/download/v$v/$a{,.sha256}
sha256sum -c $a.sha256 && tar -xzf $a && export PATH=$PWD/${a%.tar.gz}/bin:$PATH
mallard install verify
```

**Developing Mallard.** Build [from source](#from-source):

```sh
git clone https://github.com/MatthewBonanni/mallard.git && cd mallard
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DKokkos_ENABLE_THREADS=ON
cmake --build build -j && ./build/src/mallard install verify
```

**A container**, with Apptainer or Singularity on a cluster ([container](#container); `:cuda` and `--nv` for NVIDIA GPUs):

```sh
apptainer pull mallard.sif docker://ghcr.io/matthewbonanni/mallard
apptainer exec mallard.sif mallard install verify
```

or with Docker (Linux, macOS, WSL on Windows), running the Sod shock tube in the current directory:

```sh
docker run --rm -u "$(id -u):$(id -g)" -v "$PWD:/work" ghcr.io/matthewbonanni/mallard \
    bash -c 'cp -r $MALLARD_SHARE/examples $MALLARD_SHARE/mechanisms . && cd examples/sod && mallard -i input.toml'
```

### Everything

The solver, the Python API, and the desktop GUI in your browser, on Linux or macOS (Apple silicon), with no compiler, with [uv](https://docs.astral.sh/uv/getting-started/installation/):

```sh
uv tool install "mallard-solver[gui]"      # NVIDIA GPUs: "mallard-solver[gui,cuda]"
mallard install verify && mallard-gui
```

### The desktop app

[Download it](https://github.com/MatthewBonanni/mallard-gui#install): [macOS (Apple silicon)](https://github.com/MatthewBonanni/mallard-gui/releases/latest/download/Mallard-macos-arm64.dmg), [Linux (x86-64)](https://github.com/MatthewBonanni/mallard-gui/releases/latest/download/Mallard-linux-x86_64.AppImage), [Windows (x86-64)](https://github.com/MatthewBonanni/mallard-gui/releases/latest/download/Mallard-windows-x86_64-setup.exe), or from a terminal:

```sh
uv tool install mallard-gui
mallard-gui
```

The app drives a Mallard solver: install [the solver](#the-solver) too, here or on a remote machine (the app can install it there for you), or install [everything](#everything) in one command.

### The Python API

To read Mallard's output into numpy arrays and script post-processing in a Python project ([Python package](guide/python.md#installing)):

```sh
uv pip install mallard-python
```

The wheel carries Mallard's reader library, so it needs no Mallard install. With Mallard installed (Spack, a module, a source build), it uses that install's library, found next to the `mallard` on `PATH`.

Then run a case of your own: `mallard new cylinder && cd cylinder && mallard -i input.toml` ([tutorials](tutorials/index.md)).

## Choosing

| | Best for | Limits | Compiling |
|---|---|---|---|
| [PyPI](#pypi): `uv tool install mallard-solver` | Laptops and workstations, Linux or macOS: one command, no compiler | One node, no MPI; CPU (NVIDIA GPUs with `[cuda]`) | None |
| [Spack](#spack): `spack install mallard` | Clusters, workstations, and GPUs: the fastest build for your machine, with your compilers, MPI, and GPUs | Slow for changing Mallard: each edit rebuilds through Spack (`spack develop`) | Yes, by Spack |
| [Portable binaries](#portable-binaries) | Linux CPU runs with no compiling, with an MPICH-based MPI or Open MPI | CPU only; built for a generic CPU target | None |
| [From source](#from-source) | Development: unreleased changes, tests, fuzzing, sanitizers, and modifying Mallard | | Yes, with CMake |
| [Container](#container) (Docker, Apptainer, Kubernetes) | Docker or Apptainer users; Kubernetes, multi-node included | The image's own MPI | None |

Every way installs the same things:

- `mallard`, which runs a case (`mallard -i input.toml`) with whichever solver it needs, `mallard2d` or `mallard3d`, and sets cases up (`mallard new`, `check`, `ctl`, `input upgrade`, `reactor`, `mesh convert`; `mallard --help` lists them, see the [command line](guide/cli.md));
- the examples, mechanisms, tools, and tutorials under `share/mallard`, with tab completion for bash, zsh, and fish ([shell completion](guide/cli.md#shell-completion));
- except in the portable binaries, the [Python package](guide/python.md) `mallard`, which reads every output into numpy arrays ([Python package](#python-package)).

## PyPI

```sh
uv tool install mallard-solver
```

For laptops and workstations, Linux or macOS: Mallard in one command, with no compiler.

### Details

Two distributions on PyPI, wheels for Linux (x86-64 and arm64, glibc 2.28 and newer) and macOS 14 and newer (Apple silicon), each for every Python 3.10 or newer:

- `mallard-solver`: Mallard itself. `mallard`, `mallard2d` and `mallard3d`, the examples, mechanisms and templates, and the Python package. `uv tool install mallard-solver` puts the commands on `PATH` in an environment of their own; `uv pip install mallard-solver` (or `pip install`) adds them to the current environment, with `import mallard`. `[gui]` adds the [desktop app](https://github.com/MatthewBonanni/mallard-gui) and its command `mallard-gui`. `[cuda]` adds `mallard-solver-cuda13`, the solvers for NVIDIA GPUs (Linux, driver R580 or newer), which the commands run wherever the driver finds a GPU ([NVIDIA GPUs](guide/python.md#nvidia-gpus)).
- `mallard-python`: the [Python package](guide/python.md) alone, to read output on a machine without Mallard.

The CPU solvers run on one node: OpenMP on Linux, Kokkos' Threads on macOS, with HDF5, CGNS and zlib, and no MPI. For several nodes use [Spack](#spack), which is also the fastest build for a given machine, the [portable binaries](#portable-binaries) or the [container](#container). On x86-64 the wheel carries the solvers built twice, and runs the x86-64-v3 build (AVX2 and FMA) where the CPU has it; `MALLARD_CPU=baseline` runs the generic one. The examples are under `$(python -c 'import mallard; print(mallard.share())')`, the directory the other installs call `MALLARD_SHARE`; `mallard new` finds them by itself. `uv tool upgrade mallard-solver` upgrades. The wheels install no shell completion: `mallard completion bash` (or `zsh`, `fish`) prints it.

## Spack

```sh
spack install mallard
spack load mallard
```

For clusters, supercomputers, and workstations, CPUs or GPUs: Mallard built for your machine, with your compilers, MPI, and GPUs. With [Spack](https://spack.io) 1.0 or newer [set up](https://spack.readthedocs.io/en/latest/getting_started.html), Mallard is in its built-in packages.

### Options

The default is OpenMP (C++ threads on macOS), MPI, HDF5, CGNS and zlib, in 2D and 3D, double precision. Other builds name their variants:

```sh
spack install mallard +cuda cuda_arch=80                 # NVIDIA A100 (90: H100)
spack install mallard +cuda cuda_arch=90 +nccl           # H100, halo exchanges with NCCL
spack install mallard +rocm amdgpu_target=gfx90a         # AMD MI250X (gfx942: MI300X)
spack install mallard ~mpi dims=3 precision=single       # one workstation, 3D only, single precision
spack install mallard ^openmpi@5                         # a particular MPI
spack install mallard %gcc@15                            # a particular compiler
spack install mallard +coolprop                          # named droplet liquids (CoolProp)
```

| Variant | Default | Description |
|---|---|---|
| `dims` | `2,3` | Dimensions to build (`dims=3`: the 3D solver only) |
| `precision` | `double` | `double` or `single` |
| `openmp`, `threads`, `serial` | `+openmp` (macOS: `+threads`) | Kokkos host backend |
| `cuda` + `cuda_arch`, `rocm` + `amdgpu_target`, `sycl` | off | Kokkos GPU backend |
| `mpi`, `gpu_aware_mpi`, `nccl` | `+mpi` | MPI; device buffers to a GPU-aware MPI; halo exchanges with NCCL |
| `kaminpar` | off | With `+mpi`: the [dKaMinPar](https://github.com/KaHIP/KaMinPar) graph partitioner for `[parallel] partitioner = "graph"`, with Spack's KaMinPar |
| `coolprop` | off | [Named liquids](guide/particles.md#named-liquids) for droplets, with Spack's CoolProp 8 (`Mallard_ENABLE_COOLPROP`) |
| `hdf5`, `cgns`, `zlib` | on | HDF5 meshes and output; CGNS meshes; zlib compression |
| `python` | on | The [Python package](guide/python.md) `mallard`, its library and its solver bindings, with Python and numpy |

`spack install mallard` builds the latest release, `mallard@0.9.0` an earlier one (0.9.0 or newer), and `mallard@main` the development version. A release newer than Spack's package comes from the package in this repository, added ahead of the built-in one: `spack repo add --path spack/spack_repo/mallard https://github.com/MatthewBonanni/mallard.git`, or `spack repo add mallard/spack/spack_repo/mallard` from a local checkout. If `spack info mallard` finds nothing, update the built-in packages: `spack repo update builtin`, or with a Spack release (1.x), whose packages predate Mallard, `spack repo update --branch develop builtin`.

`spack load mallard` also puts the [Python package](guide/python.md) on `PYTHONPATH`, with Spack's Python and numpy: `python3 -c 'import mallard'` works with no other step. `spack install mallard ~python` leaves out the package, Python and numpy; the library stays, for the [C++ API](guide/cpp_api.md).

For tab completion, add `source <(mallard completion bash)` (or the [zsh or fish line](guide/cli.md#shell-completion)) to the shell's startup file, after `spack load mallard`. Spack builds its own Kokkos to match. A cluster's MPI, CUDA or compilers can be registered with `spack external find` (e.g. `spack external find openmpi cuda`). Spack needs a compiler at least as new as the [minimums](#supported-platforms); `spack compilers` lists the ones it knows ([if yours is older](#if-your-compiler-is-too-old)).

## Modules (HPC)

### Your own module

Sites rarely provide Mallard, so most users make their own module: it takes about a minute and needs no admin. Each way below gives a Tcl modulefile, which Lmod and Environment Modules both read.

**Your own Spack install.** Spack writes no modulefiles until enabled. Then it writes one for every installed package (`mallard`'s loads its dependencies'), and for later installs as they install:

```sh
spack config add 'modules:default:enable:[tcl]'
spack config add 'modules:default:arch_folder:false'
spack module tcl refresh -y
module use $(spack location -r)/share/spack/modules && module load mallard
echo "module use $(spack location -r)/share/spack/modules" >> ~/.bashrc   # at every login
```

Keep the hash in the module names (Spack's default): without it (`hash_length: 0`), two installs of one name and version stop the refresh with `Name clashes detected`, and it writes nothing.

**A portable binary** carries its modulefile, for wherever it is unpacked; across nodes, load the site's MPI module too ([portable binaries](#portable-binaries)):

```sh
m=$PWD/mallard-<version>-linux-<arch>-cpu-<mpi>/share/modulefiles
module use $m && module load mallard
echo "module use $m" >> ~/.bashrc   # at every login
```

**A source build**: `cmake --install` installs the same modulefile, so `module use <prefix>/share/modulefiles && module load mallard`. `uv tool install mallard-solver` needs no module: `uv tool update-shell` puts its commands on `PATH`.

Slurm jobs start with the environment they were submitted from (`--export=ALL`, the default), modules included; a job submitted from elsewhere loads it in its script, `module use <dir> && module load mallard`.

### If your center provides Mallard

Find it with `module avail mallard` (or `module spider mallard` with Lmod), then load it and check it in a short job on the partition the runs will use:

```sh
module load mallard
srun -n 1 -c 4 mallard install verify --kokkos-num-threads=4
```

### Site admins

Spack's [module guide](https://spack.readthedocs.io/en/latest/module_file_support.html) covers `modules.yaml`. A minimal Lmod hierarchy, then `spack module lmod refresh -y` and `module use <root>/Core` (by default `$(spack location -r)/share/spack/lmod`). `core_compilers` names the system's compiler (`spack compilers`); unset, Spack guesses it from a compiler in a system directory such as `/usr/bin`, and stops with `core_compilers must be set` when there is none:

```yaml
modules:
  default:
    enable: [lmod]
    arch_folder: false
    lmod:
      core_compilers: [gcc@11.5.0]   # the system's compiler
      hierarchy: [mpi]
      hide_implicits: true
```

## Portable binaries

```sh
v=0.12.0 mpi=mpich   # or: mpi=openmpi
a=mallard-$v-linux-$(uname -m)-cpu-$mpi.tar.gz
curl -fL --remote-name-all https://github.com/MatthewBonanni/mallard/releases/download/v$v/$a{,.sha256}
sha256sum -c $a.sha256 && tar -xzf $a
export PATH=$PWD/${a%.tar.gz}/bin:$PATH && mallard --version
```

For Linux CPUs with no root, no compiler, and no Python: download, unpack, and run.

### Details

Each release attaches portable binaries of Mallard for Linux CPUs (OpenMP and MPI, HDF5, CGNS, zlib; 2D and 3D) for x86-64 and ARM, one archive per MPI family, which unpacks anywhere and runs without installing anything, on glibc 2.28 or newer (RHEL 8, Ubuntu 20.04 and newer). They are **CPU only**: for NVIDIA GPUs, use `uv tool install "mallard-solver[cuda]"` ([NVIDIA GPUs from PyPI](guide/python.md#nvidia-gpus)), [Spack](#spack), a [source build](#from-source) or the [`:cuda` container](#container); for AMD GPUs, Spack or a source build. Pick the archive of the cluster's MPI:

| Cluster's MPI | `mpirun --version` (or `mpiexec --version`) prints | Archive |
|---|---|---|
| MPICH, Cray MPICH, Intel MPI, MVAPICH (`libmpi.so.12`) | `HYDRA build details` (MPICH, MVAPICH), `Intel(R) MPI Library`; on Cray, `module list` shows `cray-mpich` | `mallard-<version>-linux-<arch>-cpu-mpich.tar.gz` |
| Open MPI 4.x or 5.x (`libmpi.so.40`) | `mpirun (Open MPI) 4.x` or `5.x` (`ompi_info --version`: `Open MPI v4.x` or `v5.x`) | `mallard-<version>-linux-<arch>-cpu-openmpi.tar.gz` |

Each carries an MPI library of its family (MPICH; Open MPI 5, built for one node), so it runs on one node as it is, one process with OpenMP threads. Across nodes, load the site's MPI with `module load` first and start Mallard with the site's launcher (`srun`, `mpiexec`, `mpirun`): its library on `LD_LIBRARY_PATH` takes the archive's place, and brings the site's network. The Open MPI archive is built against Open MPI 4.1, so it runs with the site's Open MPI 4.x and 5.x alike. Each archive carries a modulefile ([Modules (HPC)](#modules-hpc)). `share/mallard/archive.toml` names the archive's variant, MPI family and glibc floor, and `release-manifest.json`, beside the archives on the release, lists every archive and image with its SHA-256 or digest (what the [GUI](https://github.com/MatthewBonanni/mallard/blob/main/docs/design/gui.md) installs from). The archives have no Python package: use [PyPI](#pypi), Spack or a container for it.

## From source

```sh
git clone https://github.com/MatthewBonanni/mallard.git
cd mallard
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DKokkos_ENABLE_THREADS=ON
cmake --build build -j
```

For developing Mallard: unreleased changes, tests, and every build option. It needs a C++20 compiler (GCC 15, Clang 22 or Apple Clang 21 or newer; [if yours is older](#if-your-compiler-is-too-old)), CMake 4.2 or newer, and git. CMake fetches the libraries it needs at configure time ([Dependencies](#dependencies)), so the first configure needs network access.

### Options

This builds the 2D solver, `build/src/mallard2d`, and `build/src/mallard`, which runs it. Add `-DMallard_DIM=3` (in a separate build directory) for the 3D solver, `mallard3d`; installed to the same prefix, one `mallard` runs both.

With everything (MPI with dKaMinPar, HDF5, CGNS and zlib), on Ubuntu 26.04, in 2D and 3D, installed into `~/mallard` (the CPU container is built this way):

```sh
sudo apt-get install -y build-essential cmake git libopenmpi-dev openmpi-bin libhdf5-openmpi-dev zlib1g-dev libtbb-dev
for dim in 2 3; do
    cmake -S . -B build-$dim -DCMAKE_BUILD_TYPE=Release -DKokkos_ENABLE_OPENMP=ON \
        -DMallard_ENABLE_MPI=ON -DMallard_ENABLE_KAMINPAR=ON -DMallard_ENABLE_HDF5=ON \
        -DMallard_ENABLE_CGNS=ON -DMallard_ENABLE_ZLIB=ON \
        -DMallard_DIM=$dim -DCMAKE_INSTALL_PREFIX=$HOME/mallard
    cmake --build build-$dim -j && cmake --install build-$dim
done
export PATH=$HOME/mallard/bin:$PATH MALLARD_SHARE=$HOME/mallard/share/mallard
```

For droplets of [named liquids](guide/particles.md#named-liquids), add `-DMallard_ENABLE_COOLPROP=ON`.

On macOS with Homebrew, `brew install cmake open-mpi hdf5 cgns` and the same loop with `-DKokkos_ENABLE_THREADS=ON` in place of OpenMP and without dKaMinPar. `mallard test` runs the test suites of a build or an install (`mallard-test2d` and `mallard-test3d`, `--dim 2|3` for one), e.g. `mallard test --gtest_filter='Sod*'`.

Pick the Kokkos backend at configure time, for example `-DKokkos_ENABLE_OPENMP=ON`, or `-DKokkos_ENABLE_CUDA=ON -DKokkos_ARCH_AMPERE80=ON -DCMAKE_CXX_COMPILER=g++` for NVIDIA A100 GPUs (the host compiler, through which Kokkos runs its `nvcc_wrapper` on the code that uses it; add `-DKokkos_ENABLE_OPENMP=ON` too, so host-side setup such as TENO's precomputation runs in parallel; with MPI, `-DMallard_ENABLE_NCCL=ON` for halo exchanges with NCCL). The CUDA container is built this way, for several GPUs at once (`docker/Dockerfile.cuda`).

For AMD GPUs, build with ROCm's Clang (ROCm 10.1, with the HIP development headers and hipCUB):

```sh
cmake -S . -B build-hip -DCMAKE_BUILD_TYPE=Release \
    -DKokkos_ENABLE_HIP=ON -DKokkos_ARCH_AMD_GFX950=ON -DKokkos_ENABLE_OPENMP=ON \
    -DCMAKE_CXX_COMPILER=/opt/rocm/bin/amdclang++
```

`AMD_GFX950` is the MI350X/MI355X; use `AMD_GFX942` for the MI300X/MI300A or `AMD_GFX90A` for the MI250X. Instinct GPUs run 64-wide wavefronts where NVIDIA GPUs run 32-wide warps; the chemistry gives each cell a wavefront, and a team's results do not depend on its width. With MPI and dKaMinPar, also pass `-DCMAKE_POSITION_INDEPENDENT_CODE=ON`. On a node with automatic NUMA balancing on (`/proc/sys/kernel/numa_balancing` is 1), the ROCm driver stalls a process's GPU queues for up to seconds at a time: turn it off, as AMD recommends for Instinct GPUs, or bind each rank to its GPU's NUMA node (`numactl --cpunodebind=N --membind=N`).

| CMake option | Default | Description |
|---|---|---|
| `Mallard_DIM` | `2` | Spatial dimension, `2` or `3`: the solver `mallard2d` or `mallard3d` (one per build; `mallard` runs either) |
| `Mallard_USE_DOUBLE` | `ON` | Double precision (single precision otherwise) |
| `Mallard_ENABLE_MPI` | `OFF` | Distributed memory with MPI: `mpirun -n N mallard -i input.toml` splits the mesh between ranks; no rank ever holds the whole mesh: generated meshes and HDF5 mesh files (`mallard mesh convert`) are read per rank, and mesh files of other formats by the ranks together |
| `Mallard_GPU_AWARE_MPI` | `OFF` | With MPI on GPUs: hand device buffers to a CUDA- or ROCm-aware MPI (e.g. Open MPI over UCX built with CUDA or ROCm); off, halos are staged through host memory |
| `Mallard_ENABLE_NCCL` | `OFF` | With MPI on NVIDIA GPUs: exchange halos with NCCL, stream-ordered with the kernels, so the host never waits for a halo (finds NCCL through `NCCL_HOME` or `NCCL_ROOT`); `[parallel] halo_exchange` chooses at run time |
| `Mallard_ENABLE_KAMINPAR` | `OFF` | With MPI: the [dKaMinPar](https://github.com/KaHIP/KaMinPar) graph partitioner for `[parallel] partitioner = "graph"` (an installed KaMinPar 3.7.3 or newer, built with `-DKAMINPAR_BUILD_DISTRIBUTED=ON -DKAMINPAR_64BIT_NODE_IDS=ON -DKAMINPAR_64BIT_EDGE_IDS=ON` and found through `CMAKE_PREFIX_PATH`, or else fetched at configure time; needs [oneTBB](https://github.com/uxlfoundation/oneTBB), found through `CMAKE_PREFIX_PATH`, e.g. built with `cmake -S oneTBB -B build -DTBB_TEST=OFF -DCMAKE_INSTALL_PREFIX=$HOME/tbb && cmake --build build -j && cmake --install build`). The default multi-jagged partitions need no library and cut box meshes at least as well. With CUDA and a fetched KaMinPar, configure with the host compiler (`-DCMAKE_CXX_COMPILER=g++`), not `nvcc_wrapper`: Kokkos then compiles the code that uses it through `nvcc_wrapper` itself, and dKaMinPar does not compile with nvcc |
| `Mallard_ENABLE_HDF5` | `OFF` | HDF5 mesh files, `mallard mesh convert`, and the HDF5 outputs: `[[write_data]]` `format = "vtkhdf"` (the default) and `"xdmf"`, and `[[probes]]` `"hdf5"` and `"vtkhdf"` (parallel HDF5 with MPI, when available) |
| `Mallard_ENABLE_ZLIB` | `OFF` | zlib compression of VTU and restart files (`[[write_data]] compression = "zlib"`; HDF5 output compresses with HDF5's own deflate filter and needs no option) |
| `Mallard_ENABLE_CGNS` | `OFF` | CGNS mesh files, through the [CGNS library](https://cgns.github.io/) (an installed one, found through `CMAKE_PREFIX_PATH`, or else v4.5.0 fetched and built with the HDF5 of `Mallard_ENABLE_HDF5`) |
| `Mallard_ENABLE_COOLPROP` | `OFF` | [Named liquids](guide/particles.md#named-liquids) for droplets (`[particles.liquid] fluid = "water"`, ...), whose properties [CoolProp](http://www.coolprop.org) tabulates at setup. CoolProp v8.0.0 is fetched and built at build time (about 5 minutes, needs Python 3 and network access), as its own project with the host compiler: with CUDA or HIP, nvcc and hipcc never compile it (`Mallard_COOLPROP_CXX_COMPILER` picks another compiler); kernels read only the tables. `Mallard_COOLPROP_ROOT` names an installed CoolProp, static or shared (with `CoolPropLib.h` and `libCoolProp` under it), as the Spack variant `+coolprop` does. Liquids given property by property need no CoolProp |
| `Mallard_ENABLE_LIBRARY` | `ON` | `libmallard2d` or `libmallard3d`, installed in `lib/`: the [C++ API](guide/cpp_api.md), with its header in `include/mallard/` and the CMake package `Mallard` in `lib/cmake/Mallard/`, and the output reader of the [Python package](guide/python.md); compiles the whole build position independent (`CMAKE_POSITION_INDEPENDENT_CODE`) |
| `Mallard_ENABLE_PYTHON` | `ON` | Checks that the [Python package](guide/python.md)'s version is Mallard's, for `Mallard_PYTHON_INSTALL_DIR`; needs `Mallard_ENABLE_LIBRARY` |
| `Mallard_ENABLE_PYTHON_BINDINGS` | `OFF` | The Python package's solver bindings, `mallard._core2d` or `_core3d` ([running cases from Python](guide/python.md#running-cases)): needs Python's headers (`python3-dev`) and [nanobind](https://nanobind.readthedocs.io) (in the Python's environment, `uv pip install nanobind`, or else fetched); the containers and Spack's `+python` build them |
| `Mallard_PYTHON_INSTALL_DIR` | empty | A `site-packages` directory into which `cmake --install` also copies the Python package (besides `share/mallard/tools`) |
| `Mallard_ENABLE_TESTS` | `ON` | Build the test suite, `mallard-test2d` or `mallard-test3d` (with an installed GoogleTest 1.18 or newer, or else one fetched at configure time) |
| `Mallard_INSTALL_TESTS` | `ON` | Install the test suite and its data, so that `mallard test` checks an installed build |
| `Mallard_INSTALL_COMPLETION` | `ON` | Install bash, zsh and fish completion under `share/`, printed by the built `mallard completion` (skipped, with a warning, where the build cannot run it) |
| `Mallard_WARNINGS_AS_ERRORS` | `OFF` | Treat compiler warnings in Mallard's own code as errors (on in CI) |
| `BUILD_DOCS` | `OFF` | Doxygen documentation target |

### Dependencies

CMake's [FetchContent](https://cmake.org/cmake/help/latest/module/FetchContent.html) provides each library at configure time, pinned in `cmake/dependencies.cmake` to the full commit hash of a release (a tag could be moved).

| Library | Pinned | Needed for | An installed one |
|---|---|---|---|
| [Kokkos](https://github.com/kokkos/kokkos) | 5.2.2 | always | only with `FETCHCONTENT_TRY_FIND_PACKAGE_MODE=ALWAYS` |
| [toml11](https://github.com/ToruNiina/toml11) | 4.4.0 | always | 4.x, used when found |
| [yaml-cpp](https://github.com/jbeder/yaml-cpp) | 0.9.0 | always | 0.8 or newer, used when found |
| [HDF5](https://github.com/HDFGroup/hdf5) | 2.2.0 | `Mallard_ENABLE_HDF5` | used when found (parallel with MPI, when it is) |
| [CGNS](https://github.com/CGNS/CGNS) | 4.5.0 | `Mallard_ENABLE_CGNS` | its CMake package, used when found |
| [GoogleTest](https://github.com/google/googletest) | 1.18.0 | `Mallard_ENABLE_TESTS` | 1.18 or newer, used when found |
| [KaMinPar](https://github.com/KaHIP/KaMinPar) | 3.7.3 | `Mallard_ENABLE_KAMINPAR` | 3.7.3 or newer, used when found |

An installed library is found through `CMAKE_PREFIX_PATH` or `<Name>_ROOT` (e.g. `-DHDF5_ROOT=/opt/hdf5`); if none is found, the pinned release is downloaded into the build directory and built with Mallard. Kokkos is the exception: a default build always compiles the pinned Kokkos, with the backend and architecture options given to Mallard's configure (`Kokkos_ENABLE_*`, `Kokkos_ARCH_*`), so that an unrelated Kokkos on the system never decides which backend Mallard runs on. To build against an installed Kokkos 5 (C++20), as Spack does, pass `-DFETCHCONTENT_TRY_FIND_PACKAGE_MODE=ALWAYS` (which applies to every library) and `-DKokkos_ROOT=/path/to/kokkos`; configure then stops if a backend or architecture asked for is not one that Kokkos was built with. `-DFETCHCONTENT_TRY_FIND_PACKAGE_MODE=NEVER` builds every library from its pinned release, ignoring installed ones.

Offline, on a machine without network access, either:

- install the libraries, and configure with `-DFETCHCONTENT_TRY_FIND_PACKAGE_MODE=ALWAYS -DFETCHCONTENT_FULLY_DISCONNECTED=ON` and `CMAKE_PREFIX_PATH` naming their prefixes;
- download their sources elsewhere with `cmake -DDESTINATION=external -P cmake/dependencies.cmake`, which puts each pinned release in `external/<name>`, and copy the repository with `external/` across: a configure takes each library missing from the system from `external/` (KaMinPar and CoolProp excepted). The source archive of each release (`mallard-<version>-src.tar.gz` on the [releases page](https://github.com/MatthewBonanni/mallard/releases)) holds `external/` already;
- or point CMake at a source tree of each with `-DFETCHCONTENT_SOURCE_DIR_<NAME>=/path/to/source` (`<NAME>` upper case: `KOKKOS`, `TOML11`, `YAML-CPP`, `HDF5`, `CGNS`, `GOOGLETEST`), which skips searching for an installed one.

#### Working on Kokkos

Every `Kokkos_*` option on Mallard's configure line reaches the Kokkos it builds, as on Kokkos' own (`-DKokkos_ENABLE_DEBUG_BOUNDS_CHECK=ON`, `-DKokkos_ENABLE_CUDA_CONSTEXPR=ON`, `-DKokkos_ARCH_NATIVE=ON`, ...). To build against a local Kokkos checkout, with changes of your own or a newer commit, name its source tree:

```sh
cmake -S . -B build-dev -DCMAKE_BUILD_TYPE=Release -DKokkos_ENABLE_THREADS=ON \
    -DFETCHCONTENT_SOURCE_DIR_KOKKOS=$HOME/src/kokkos
```

The build compiles that tree as it is on disk, and rebuilds what an edit to it touches. To carry a Kokkos fix in Mallard until a Kokkos release has it, change the `mallard_dependency(Kokkos ...)` line of `cmake/dependencies.cmake`: either pin the commit of a fork that has the fix (its repository and full hash), or keep the pin and add `PATCH_COMMAND git apply ${CMAKE_CURRENT_LIST_DIR}/patches/kokkos-fix.patch` with the patch under `cmake/patches/`. Mallard copies and patches `Kokkos_View.hpp` and `View/Kokkos_BasicView.hpp` itself for its View offset and size checks ([design notes](design/dependencies.md)); configure stops if a pinned Kokkos's copies do not match what those checks expect, and only warns for another Kokkos.

### Python package

Every build makes the library of the [Python package](guide/python.md); after `cmake --install`, one command adds the package (distribution `mallard-python`, imported as `mallard`) to a Python environment (3.10 or newer; it brings numpy):

```sh
uv pip install $HOME/mallard/share/mallard/tools     # or: uv pip install -e tools in the repository
```

It finds the library next to the `mallard` on `PATH` (or through `MALLARD_LIBRARY`). On a machine without Mallard, `uv pip install mallard-python` installs the package with its own library. To install it into a Python's `site-packages` with `cmake --install` itself, configure with `-DMallard_PYTHON_INSTALL_DIR=$(python3 -c 'import sysconfig; print(sysconfig.get_path("purelib"))')`. `-DMallard_ENABLE_PYTHON=OFF -DMallard_ENABLE_LIBRARY=OFF` builds without the library ([Python](guide/python.md#installing)). `-DMallard_ENABLE_PYTHON_BINDINGS=ON` adds the extension module that runs cases in Python (`mallard.Solver`), installed with the package; the extra `mallard-python[mpi]` adds mpi4py, to run them on a communicator of your own.

## Container

```sh
docker run --rm -u "$(id -u):$(id -g)" -v "$PWD:/work" ghcr.io/matthewbonanni/mallard \
    bash -c 'cp -r $MALLARD_SHARE/examples $MALLARD_SHARE/mechanisms . && cd examples/sod && mallard -i input.toml'
```

For Docker, Apptainer, and Kubernetes users: Mallard built and ready, CPUs or NVIDIA GPUs. This runs the Sod shock tube in the current directory.

### Details

Each release publishes images to the GitHub Container Registry:

| Image | For |
|---|---|
| `ghcr.io/matthewbonanni/mallard` (`:latest`, or a version: `:0.11.0`) | CPUs: OpenMP, MPI with dKaMinPar; x86-64 and ARM (also Apple Silicon) |
| `ghcr.io/matthewbonanni/mallard:cuda` (or `:0.11.0-cuda`) | NVIDIA GPUs: A100, A40 and RTX 30xx, L40S and RTX 40xx, H100 (driver R580 or newer); MPI with NCCL |

Both have HDF5, CGNS, zlib, the Python tools and the [Python package](guide/python.md) `mallard` (in the image's `python3`, with numpy), and set `MALLARD_SHARE` to the examples' directory.

With Docker, any case, e.g. on 4 MPI ranks (`-it ... bash` for a shell in the container):

```sh
docker run --rm -u "$(id -u):$(id -g)" -v "$PWD:/work" -w /work/examples/riemann_2d ghcr.io/matthewbonanni/mallard \
    mpirun -n 4 mallard -i input.toml
```

On an NVIDIA GPU (with the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)), add `--gpus all` and use the `cuda` image: `docker run --rm --gpus all ... ghcr.io/matthewbonanni/mallard:cuda ...`.

With Apptainer (or Singularity), which runs as you and mounts the current directory, on clusters too:

```sh
apptainer pull mallard.sif docker://ghcr.io/matthewbonanni/mallard
apptainer exec mallard.sif bash -c 'cp -r $MALLARD_SHARE/examples $MALLARD_SHARE/mechanisms .'
cd examples/sod && apptainer exec ../../mallard.sif mallard -i input.toml
```

For a GPU, pull `docker://ghcr.io/matthewbonanni/mallard:cuda` and add `--nv`: `apptainer exec --nv mallard-cuda.sif mallard -i input.toml`.

[`docker/mallard.def`](https://github.com/MatthewBonanni/mallard/blob/main/docker/mallard.def) builds the same image with a run script and a self-test (`apptainer test mallard.sif`), from any tag or digest: `apptainer build --build-arg image=ghcr.io/matthewbonanni/mallard:0.11.0 mallard.sif docker/mallard.def`, then `apptainer run mallard.sif -i input.toml`. `docker/Dockerfile` builds the images from a checkout, with their own toolchain (`docker build -f docker/Dockerfile -t mallard .`).

On Kubernetes, a `Job` runs a case on one GPU node with its files on a volume, and resumes from a restart file after preemption; an `MPIJob` ([Kubeflow MPI Operator](https://github.com/kubeflow/mpi-operator)) runs it across nodes, with the images' Open MPI in the launcher and the workers ([manifests and guide](guide/running.md#kubernetes)). On clusters with their own MPI and no Kubernetes, run across nodes with Spack, the [portable binaries](#portable-binaries) or a source build.

## Checking an install

`mallard install verify` checks an install where it is, whichever way it was installed: for each solver it has, the environment (as `mallard check` without an input reports it: the build, devices and MPI, with no error) and a quick run, the Sod shock tube of `mallard new sod --quick` (a slab one cell thick in 3D) to t = 0.2, which must finish and match the exact solution ahead of the shock and at its largest Mach number. It takes a few seconds per solver on a CPU. Run it where the runs will run, as a short job on their partition; `--launcher` runs each check under the job's launcher:

```sh
srun -n 1 -c 4 mallard install verify --kokkos-num-threads=4
mallard install verify --launcher "mpirun -n 2" --format json
```

`--format json` prints the verdict as one JSON object, which installers (the GUI's one-click installs) record with the install: `schema = "mallard-install-verify"`, `version = 1`, `passed`, `mallard` (the version), `prefix`, `seconds` and `checks`, each with `name` (`environment` or `run`), `dim`, `passed`, `seconds` and `detail` (why it failed); its [JSON Schema](schemas/install-verify.schema.json) has every field. The exit status is 0 when every check passes, 1 otherwise.

## Upgrading

| Installed with | Upgrade | Remove |
|---|---|---|
| PyPI | `uv tool upgrade mallard-solver` | `uv tool uninstall mallard-solver` |
| Spack | `spack repo update builtin && spack install mallard` | `spack uninstall mallard` |
| Portable binary | Download the new version's archive as in the [quick start](#quick-start) | Delete its directory |
| Source | `git pull`, then `cmake --build build -j` (and `cmake --install build`) | Delete the build directory and the install prefix |
| Container | `docker pull ghcr.io/matthewbonanni/mallard` (or `apptainer pull` again) | `docker rmi ghcr.io/matthewbonanni/mallard` |

Inputs written for an older release are updated with `mallard input upgrade input.toml` ([command line](guide/cli.md)).

## Supported platforms

Mallard supports the two newest major releases of GCC and of Clang, the current Xcode, the two newest CUDA minor releases, and the latest ROCm and oneAPI. Supported means tested in CI on every change that lands: each row below names its jobs, and [the support matrix](guide/support.md) says what each one builds and runs. Anything else may work but is not tested, and configuring with a compiler older than the minimum stops with a message that names it.

| Platform | Architecture | Compilers | CMake | GPU toolchain | CI jobs |
|---|---|---|---|---|---|
| Ubuntu 26.04 | x86-64 | GCC 15 and 16, Clang 22 and 23 | 4.2 and 4.4 | | `ci.yml/openmp`, `ci.yml/mpi`, `ci.yml/mpi-3d`, `ci.yml/float`, `ci.yml/float-3d`, `ci.yml/serial`, `ci.yml/serial-3d`, `ci.yml/gcc-16`, `ci.yml/clang-22`, `ci.yml/clang-23`, `ci.yml/tutorials`, `ci.yml/fuzz`, `fuzz.yml/fuzz`, `sanitizers.yml/asan-ubsan`, `verification.yml/verification` |
| Ubuntu 26.04 | arm64 | GCC 15 and 16, Clang 22 and 23 | 4.2 and 4.4 | | `ci.yml/gcc-15-arm64`, `ci.yml/mpi-arm64`, `ci.yml/gcc-16-arm64`, `ci.yml/clang-22-arm64`, `ci.yml/clang-23-arm64` |
| macOS 26 (Apple silicon) | arm64 | Apple Clang 21 (Xcode 26.4 or newer), Homebrew's GCC 16 | 4.4 | | `ci.yml/macos`, `ci.yml/macos-3d`, `ci.yml/macos-gcc` |
| RHEL 8 and 9 with Spack (Red Hat's UBI images), as on TOSS 4 and 5 clusters | x86-64 | GCC 15, built by Spack | Spack's | | `ci.yml/ubi8-spack`, `ci.yml/ubi9-spack` |
| NVIDIA GPUs | x86-64, arm64 (Grace) | GCC 15 (host) | 4.2 | CUDA 13.4 and 13.5 | `ci.yml/cuda-13.4`, `ci.yml/cuda-13.5`, `ci.yml/cuda-13.5-arm64` (compile); A100 runs in GPU CI |
| AMD GPUs | x86-64 | ROCm's Clang | 4.2 | ROCm 10.1 | `ci.yml/hip` (compile) |
| Intel GPUs | x86-64 | oneAPI `icpx` | 4.2 | oneAPI 2026.2 | `ci.yml/sycl` (compile) |
| Containers (`docker/`), Spack on Ubuntu | x86-64, arm64 | GCC 15 | 4.2, 4.4 | CUDA 13.5 | `release.yml/cpu`, `release.yml/cuda`, `release.yml/spack` |
| Portable binaries (built on AlmaLinux 8, run on glibc 2.28 and newer) | x86-64, arm64 | GCC 16 (gcc-toolset) | manylinux's | | `release.yml/archive` |
| Source archive, built offline on Ubuntu 26.04 | x86-64 | GCC 15 | 4.2 | | `release.yml/source` |
| Wheels of `mallard-solver` and `mallard-python` (glibc 2.28 and newer, macOS 14 and newer) | x86-64, arm64 (Linux); arm64 (macOS) | GCC 16 (gcc-toolset); Apple Clang | manylinux's; the runner's | | `release.yml/wheel` |
| Wheels of `mallard-solver-cuda13` (`uv tool install "mallard-solver[cuda]"`: glibc 2.28 and newer) | x86-64, arm64 | GCC 15 (gcc-toolset) | MPICH | CUDA 13.5 | `release.yml/wheel-cuda`, `release.yml/wheel-cuda-smoke` |

The GPU builds are compiled in CI on every change to device code; only the NVIDIA A100 also runs them ([GPU CI](guide/support.md#builds)). ROCm and oneAPI are tested on x86-64 only.

### If your compiler is too old

Building Mallard (from source or with Spack) needs a C++20 compiler at least as new as the minimums above: GCC 15, Clang 22, or Apple Clang 21 (Xcode 26.4), and CMake 4.2. If the system's is older, load a newer compiler module (`module avail gcc`, then e.g. `module load gcc/15`), or see Spack's [compiler docs](https://spack.readthedocs.io/en/latest/configuring_compilers.html). The [PyPI wheels](#pypi), [portable binaries](#portable-binaries) and [containers](#container) need no compiler at all.

- **Ubuntu 26.04**: `sudo apt-get install g++ cmake` installs GCC 15 and CMake 4.2; `sudo apt-get install clang-22` adds Clang 22 (configure with `-DCMAKE_CXX_COMPILER=clang++-22`).
- **Debian 13**: its GCC 14 is too old; use Clang 22 and, with `trixie-backports` enabled, the backported CMake: `sudo apt-get install clang-22 libomp-22-dev && sudo apt-get install -t trixie-backports cmake`.
- **Fedora 44**: `sudo dnf install gcc-c++ cmake` installs GCC 16 and CMake 4.3.
- **Older Ubuntu or Debian releases**: Clang 22 or 23 from [apt.llvm.org](https://apt.llvm.org), and CMake from `uv tool install cmake`.
- **macOS**: the current Xcode (26.4 or newer, for Apple Clang 21) from the App Store, or Homebrew's GCC: `brew install gcc cmake`, then configure with `-DCMAKE_CXX_COMPILER=g++-16`.

### MPI

Mallard calls only the standard MPI C API, found through CMake's `find_package(MPI COMPONENTS CXX)`, with no code specific to an implementation, so vendor MPIs (Cray MPICH, Intel MPI, MVAPICH, HPE MPI, IBM Spectrum MPI) are expected to work; CI tests Ubuntu's Open MPI and the Open MPI that Spack builds in the UBI jobs. Each rank finds its rank within the node from the launcher's environment: Open MPI, MVAPICH, MPICH (and Intel MPI), Slurm, PMI and PALS (HPE Cray). `-DMallard_GPU_AWARE_MPI=ON` needs an MPI built with CUDA or ROCm support, which Mallard does not check at run time; NCCL (`-DMallard_ENABLE_NCCL=ON`) exchanges halos without one.

### Not tested

- macOS on x86-64, and Linux distributions other than Ubuntu 26.04, Debian 13 (the GCC 16 jobs) and RHEL 8 and 9.
- Compilers older than the minimums above, `nvc++`, and vendor MPIs (Cray MPICH, Intel MPI, MVAPICH, HPE MPI, IBM Spectrum MPI).
- Real TOSS or HPE Cray systems; the UBI jobs stand in for RHEL-based clusters.
- GPUs other than the NVIDIA A100, and AMD or Intel GPUs at all (their builds compile only).

## Troubleshooting

- **Configure stops on the compiler**: it is older than the [minimums](#supported-platforms); see [if your compiler is too old](#if-your-compiler-is-too-old).
- **The first configure fails to download**: CMake fetches missing libraries; offline, use the [source archive or the other offline routes](#dependencies).
- **`mallard: command not found`**: put the install's `bin` on `PATH` (`uv tool update-shell`, `spack load mallard`, or `export PATH=<prefix>/bin:$PATH`).
- **A GPU build runs on the CPU, or not at all**: `mallard check` (no input) prints the backend and devices it sees; a CUDA build needs a driver new enough for its CUDA, and the container needs `--gpus all` (Docker) or `--nv` (Apptainer).
- **Every rank reports itself as rank 0** (a portable binary across nodes): the launcher and the MPI library do not match; load the site's MPI (`module load`) and launch with its `srun` or `mpiexec`, as in [portable binaries](#portable-binaries).
- Anything else: run `mallard install verify --format json` and attach its output to an [issue](https://github.com/MatthewBonanni/mallard/issues).
