![C++](https://img.shields.io/badge/C%2B%2B-20-blue)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://www.apache.org/licenses/LICENSE-2.0)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23112953.svg)](https://doi.org/10.5281/zenodo.23112953)

![logo_dark](./docs/images/mallard_dark.png#gh-dark-mode-only)
![logo_light](./docs/images/mallard_light.png#gh-light-mode-only)

Mallard is a high-order unstructured finite volume solver for compressible Euler, Navier-Stokes, and reacting flows, written in C++ with [Kokkos](https://github.com/kokkos/kokkos) to run on CPUs and NVIDIA and AMD GPUs.

![Mallard simulations](./docs/images/hero.gif)

*A 2D Riemann problem on 16.8M quadrilaterals; a cellular detonation in 2H2-O2-7Ar on 19.2M hexahedra; the Taylor-Green vortex at Re = 1600 on 256³ hexahedra; autoignition of stratified lean H2/air at 41 atm ([examples](https://matthewbonanni.github.io/mallard/docs/examples/)).*

<table><tr><td>

**What's new in 0.12.1**

- [One-command install](https://matthewbonanni.github.io/mallard/docs/installation/#quick-start): the installation guide opens with one command for the solver, everything, the desktop app, or the Python API
- [PyPI](https://matthewbonanni.github.io/mallard/docs/installation/#pypi): `uv tool install mallard-solver`, then `mallard -i input.toml`, on Linux (x86-64, aarch64) and macOS (arm64) with no compiler
- [NVIDIA GPUs from PyPI](https://matthewbonanni.github.io/mallard/docs/installation/#pypi): `uv tool install "mallard-solver[cuda]"`, CUDA runtime included, falling back to the CPU solvers without a GPU
- [Python API](https://matthewbonanni.github.io/mallard/docs/guide/python/#xarray): `pip install mallard-python`, and `File.to_xarray()` for any output file
- [Modules (HPC)](https://matthewbonanni.github.io/mallard/docs/installation/#modules-hpc): every install and portable binary carries a modulefile, so `module load mallard` works on clusters

</td></tr></table>

## Features

**[Meshes](https://matthewbonanni.github.io/mallard/docs/guide/meshes/)**

- Triangles and quadrilaterals; tetrahedra, hexahedra, prisms, pyramids, and mixed
- Gmsh, CGNS, Fluent, OpenFOAM, and HDF5; generated boxes and annuli
- Periodicity (translational, rotational), axisymmetry, and curved high-order boundaries

**[Numerics](https://matthewbonanni.github.io/mallard/docs/guide/numerics/)**

- [TENO-E](https://doi.org/10.1007/s10915-025-02918-w) reconstruction, orders 3–6, on every cell type ([what is original](https://matthewbonanni.github.io/mallard/docs/numerics/originality/))
- High order by default: equal accuracy at a fraction of second-order cost ([measured](https://matthewbonanni.github.io/mallard/docs/guide/numerics/#why-high-order))
- Rusanov, HLL, HLLC, Roe, and RHLL Riemann solvers; explicit Runge-Kutta with fixed or error-controlled steps

**[Physics](https://matthewbonanni.github.io/mallard/docs/guide/physics/)**

- Compressible Euler and Navier-Stokes; thermally perfect mixtures from [Cantera](https://cantera.org) mechanisms
- [Finite-rate chemistry](https://matthewbonanni.github.io/mallard/docs/guide/thermochemistry/#finite-rate-chemistry): stiff Rosenbrock or BDF integration in every cell, with Strang or SIMPLER splitting
- [Tabulated chemistry](https://matthewbonanni.github.io/mallard/docs/guide/flamelet/): flamelet/progress-variable (FPV) tables, with LES and thickened flames
- Detailed transport, Soret diffusion, and optically thin radiation
- [Rotating reference frames](https://matthewbonanni.github.io/mallard/docs/guide/sources/#rotating-frame): Coriolis and centrifugal forces, for rotor and swirler sectors without mesh motion
- Sources and sponges as expressions over [regions](https://matthewbonanni.github.io/mallard/docs/guide/geometry/#regions): moving, periodic, solution-defined, or from STL and OBJ solids

**[Large-eddy simulation](https://matthewbonanni.github.io/mallard/docs/guide/les/)**

- Sigma, WALE, Vreman, and Smagorinsky models; kinetic-energy-preserving hybrid flux
- Thickened flames, synthetic turbulent inflow, and wall models (Griffin-Fu-Moin, equilibrium ODE)

**[Particles](https://matthewbonanni.github.io/mallard/docs/guide/particles/)**

- Tracers on the high-order velocity; solid particles with compressible and rarefied drag, lift, and heat transfer
- Evaporating droplets (d²-law, Abramzon-Sirignano) of named CoolProp liquids
- Two-way coupling conserving momentum and energy to round-off; wall bounces and deposition
- Injectors at points, boundaries, and regions; bitwise identical on any rank count

**[Boundary conditions](https://matthewbonanni.github.io/mallard/docs/guide/boundary_conditions/)**

- Walls, inlets, outlets, far field, and symmetry, combined with NSCBC, averaging, turbulence, or wall models
- Any value a number, an expression of x, y, z, and t, or a profile from a data file

**[Performance](https://matthewbonanni.github.io/mallard/docs/guide/performance/)**

- CPUs (OpenMP, threads) and NVIDIA and AMD GPUs; single or double precision
- MPI with GPU-aware or NCCL halo exchange overlapped with computation; the whole step as one CUDA graph
- Automatic [structured fast path](https://matthewbonanni.github.io/mallard/docs/guide/performance/#structured-fast-path) on unstructured meshes; walls and irregular cells stay unstructured
- Bitwise identical on any rank count and across restarts

**[Input and output](https://matthewbonanni.github.io/mallard/docs/guide/input_files/)**

- TOML input with units (`p = "1 atm"`); errors name the key, the line, and the fix
- [Command-line tools](https://matthewbonanni.github.io/mallard/docs/guide/cli/): `check`, `ctl`, `diff`, `info`, `input resolve`, `new`, `pack`, `post` (statistics, signals, convergence, derived fields, flames), `session` (JSON-RPC for programs), and `table check`
- [Campaigns](https://matthewbonanni.github.io/mallard/docs/guide/campaigns/): parameter sweeps and sampled designs, mesh and time-step refinement studies with GCI, continuation from the nearest finished point, and one table of quantities of interest, on a workstation or through Slurm, PBS, or Kubernetes
- [Triggers](https://matthewbonanni.github.io/mallard/docs/guide/running/#triggers) on probes, forces, and reductions over regions (`max(T, "domain") > 2500`)
- A self-contained [run report](https://matthewbonanni.github.io/mallard/docs/guide/output/#run-report-reporthtml) per run and a [divergence report](https://matthewbonanni.github.io/mallard/docs/guide/running/#the-divergence-report) on failure
- VTKHDF output for ParaView; probes, statistics, spectra, PDFs, and [derived fields](https://matthewbonanni.github.io/mallard/docs/guide/output/#derived-fields)

**[Verification and validation](https://matthewbonanni.github.io/mallard/validation/)**

- 40 [examples](https://matthewbonanni.github.io/mallard/docs/examples/) against exact solutions, other codes, DNS, and experiments
- 1,600+ tests; a [verification manual](https://matthewbonanni.github.io/mallard/docs/verification/) of measured convergence orders
- CPU and GPU CI before every merge; a [performance dashboard](https://matthewbonanni.github.io/mallard/docs/dashboard/)

## Get started

**1. Install it.** One command:

| You want | Install |
|---|---|
| The solver on your machine (Linux or macOS), with no compiler | `uv tool install mallard-solver` ([PyPI](https://matthewbonanni.github.io/mallard/docs/installation/#pypi), one node) |
| Everything: solver, Python API, and the desktop GUI in your browser (Linux or macOS) | `uv tool install "mallard-solver[gui]"` (`"mallard-solver[gui,cuda]"` for NVIDIA GPUs) |
| The solver on a cluster, supercomputer, or workstation, CPUs or GPUs | `spack install mallard` with [Spack](https://matthewbonanni.github.io/mallard/docs/installation/#spack): built for your compilers, MPI, and GPUs (`+cuda cuda_arch=80` for an A100) |
| The solver on Linux with no root, compiler, or Python | A [portable binary](https://matthewbonanni.github.io/mallard/docs/installation/#portable-binaries): download, unpack, and run |
| The solver in Docker or Apptainer | The [container](https://matthewbonanni.github.io/mallard/docs/installation/#container) `ghcr.io/matthewbonanni/mallard` (`:cuda` for NVIDIA GPUs) |

Check the install with `mallard install verify`. The [installation guide](https://matthewbonanni.github.io/mallard/docs/installation/) has a picker for your machine, the desktop app and the Python API alone, building from source, and every option.

**2. Run a case.**

```sh
mallard new cylinder && cd cylinder
mallard check input.toml
mallard -i input.toml
```

Open `report.html` in the run directory to follow it. Next: the [tutorials](https://matthewbonanni.github.io/mallard/docs/tutorials/), the [examples](https://matthewbonanni.github.io/mallard/docs/examples/), and the [user guide](https://matthewbonanni.github.io/mallard/docs/guide/input_files/).

## Desktop app

Prefer a GUI? [Mallard's desktop app](https://github.com/MatthewBonanni/mallard-gui) sets up, runs, and analyzes simulations, on your machine or on a cluster over SSH, for macOS, Linux, and Windows[^windows]: [download it](https://github.com/MatthewBonanni/mallard-gui/releases).

| | |
|---|---|
| ![Case setup](https://raw.githubusercontent.com/MatthewBonanni/mallard-gui/main/docs/images/case-setup.png) | ![Results](https://raw.githubusercontent.com/MatthewBonanni/mallard-gui/main/docs/images/results.png) |

- Case setup with a property inspector, presets, and `mallard check` on every edit; the mesh, boundaries, regions, and probes with drag handles
- Cost and memory estimates before a run; live plots, health alerts, and changes to a running case
- Results where the run is: snapshots, probes, statistics, spectra, force coefficients, and run comparison
- Remote runs on Slurm, PBS, LSF, and Kubernetes, with Mallard installed there for you

[^windows]: On Windows, the app runs simulations only on a remote machine with a [supported operating system](https://matthewbonanni.github.io/mallard/docs/installation/#supported-platforms); local runs are not supported.

## Contributing

- Bug reports, questions, and pull requests welcome; see [CONTRIBUTING.md](https://matthewbonanni.github.io/mallard/docs/contributing/)
- The [Code of Conduct](CODE_OF_CONDUCT.md) applies to everyone

## Citing

- Mallard: [doi:10.5281/zenodo.23112953](https://doi.org/10.5281/zenodo.23112953) or your version's DOI ([CITATION.cff](CITATION.cff))
- The [papers behind the methods](https://matthewbonanni.github.io/mallard/docs/references/) you use

## License

- [Apache 2.0](LICENSE), with the attribution in [NOTICE](NOTICE); versions 0.1.0–0.6.0 are AGPL v3.0
- Parts derived from [Cantera](https://cantera.org) ([BSD 3-Clause](licenses/Cantera-BSD-3-Clause.txt)) and [exprtk](https://www.partow.net/programming/exprtk/) ([MIT](licenses/exprtk-MIT.txt))

---

<p align="center">
  <img src="docs/images/mallard.gif" alt="Mach 8 flow over a mallard" width="100%">
  <br>
  <em>Mach 8 flow over a mallard: 1.05M triangles, TENO5 + RHLL (<a href="examples/mallard">examples/mallard</a>).</em>
</p>
