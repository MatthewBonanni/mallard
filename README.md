![C++](https://img.shields.io/badge/C%2B%2B-20-blue)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://www.apache.org/licenses/LICENSE-2.0)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23112953.svg)](https://doi.org/10.5281/zenodo.23112953)

![logo_dark](./docs/images/mallard_dark.png#gh-dark-mode-only)
![logo_light](./docs/images/mallard_light.png#gh-light-mode-only)

Mallard is a high-order unstructured finite volume solver for compressible Euler, Navier-Stokes, and reacting flows, written in C++ with [Kokkos](https://github.com/kokkos/kokkos) to run on CPUs and NVIDIA and AMD GPUs.

![Mallard simulations](./docs/images/hero.gif)

*A 2D Riemann problem on 16.8M quadrilaterals; a cellular detonation in 2H2-O2-7Ar on 19.2M hexahedra; the Taylor-Green vortex at Re = 1600 on 256³ hexahedra; autoignition of stratified lean H2/air at 41 atm ([examples](https://matthewbonanni.github.io/mallard/docs/examples/)).*

<table><tr><td>

**What's new in 0.11.0**

- [Structured fast path](https://matthewbonanni.github.io/mallard/docs/guide/performance/#structured-fast-path): structured blocks found in any mesh; 13.7M TENO5 hexahedra on one A100-80GB instead of 2.1M
- [Multi-GPU scaling](https://matthewbonanni.github.io/mallard/docs/guide/parallel/#scaling-3d-taylor-green): 99.4–100% weak-scaling efficiency on one node, 97.9% across two (with further improvements to come)
- [Particles](https://matthewbonanni.github.io/mallard/docs/guide/particles/): evaporating droplets, two-way coupling, deposition, and CoolProp liquids
- [Tabulated chemistry](https://matthewbonanni.github.io/mallard/docs/guide/flamelet/): FPV tables from [chemtab](https://github.com/MatthewBonanni/chemtab), with LES and thickened flames
- [High-order view](https://matthewbonanni.github.io/mallard/docs/guide/output/#high-order-view): snapshots as VTK Lagrange cells of the reconstruction polynomials
- [C++](https://matthewbonanni.github.io/mallard/docs/guide/cpp_api/) and [Python](https://matthewbonanni.github.io/mallard/docs/guide/python/) APIs
- [Desktop GUI](https://github.com/MatthewBonanni/mallard-gui), in progress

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

## Installing

| | Best for | Limits |
|---|---|---|
| Container: `ghcr.io/matthewbonanni/mallard` (CPU) or `:cuda` (NVIDIA) | Trying Mallard; Docker or Apptainer users; Kubernetes, multi-node included | The image's own MPI |
| Portable Linux binaries (MPICH or Open MPI) | Linux CPU runs with no compiling: unpack and run | CPU only; built for a generic CPU target |
| [Spack](https://matthewbonanni.github.io/mallard/docs/installation/#spack): `spack repo add` this repository, then `spack install mallard` | Clusters, workstations, and GPUs: a native build with your compilers, MPI, and GPUs | Slow for changing Mallard: each edit rebuilds through Spack |
| From source with CMake | Development: unreleased changes, tests, and modifying Mallard | |

```sh
git clone --recursive https://github.com/MatthewBonanni/mallard.git && cd mallard
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DUSE_SYSTEM_KOKKOS=OFF -DKokkos_ENABLE_THREADS=ON
cmake --build build -j
```

- [Installation](https://matthewbonanni.github.io/mallard/docs/installation/): GPU and MPI builds, every CMake option, and [supported platforms](https://matthewbonanni.github.io/mallard/docs/installation/#supported-platforms)
- [Feature matrix](https://matthewbonanni.github.io/mallard/docs/guide/features/): which features combine

## Running

```sh
mallard new cylinder && cd cylinder
mallard check input.toml
mallard -i input.toml --kokkos-num-threads=8
```

- Open `report.html` first; `mallard ctl <run-dir> status|stop` steers a running case
- [Tutorials](https://matthewbonanni.github.io/mallard/docs/tutorials/), [examples](https://matthewbonanni.github.io/mallard/docs/examples/), the [user guide](https://matthewbonanni.github.io/mallard/docs/guide/input_files/), and [every input key](https://matthewbonanni.github.io/mallard/docs/input/)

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
