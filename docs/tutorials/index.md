# Tutorials

The tutorials are a learning path. Each one takes a case from start to finish and adds a few
concepts to the ones before it, from a first run on a laptop to large-eddy simulation on several GPUs.
Each covers the problem and its reference solution, the mesh, the input file, running on a CPU, a GPU or
several MPI ranks, monitoring, post-processing, and the comparison. Everything they use is in the
repository under [`tutorials/`](../../tutorials): the `.geo` scripts, the input files and the Python
scripts that draw every figure on these pages. CI runs each tutorial at reduced size on every change, so
the commands stay working.

| | Tutorial | You learn | Run time | Reference |
|---|---|---|---|---|
| 1 | [First simulation](first_simulation.md) | Building Mallard, running a case, the input file's tables, presets, schemes and Riemann solvers | seconds, laptop | Exact Riemann solution |
| 2 | [Oblique shock on a ramp](wedge.md) | Generated meshes and boundary zones, inflow, outflow and slip walls, units and the gas constant, line probes, ParaView, mesh refinement | seconds, laptop | θ-β-M relation |
| 3 | [Vortex shedding behind a cylinder](cylinder.md) | A Gmsh geometry with a structured ring and triangles, Navier-Stokes, initial conditions as expressions, wall forces, Strouhal number | 5 minutes, laptop | Reference computations |
| 4 | [Supersonic flow over a cone](cone.md) | 3D builds, tetrahedra, symmetry planes, a characteristic far field, surface output, MPI ranks and GPUs | minutes, laptop | Taylor-Maccoll solution |
| 5 | [Premixed flame](premixed_flame.md) | Gas mixtures, mechanisms, finite-rate chemistry, mixture-averaged transport, flame speed from φ = 0.6 to 1.4 | 4 minutes, laptop | Cantera's `FreeFlame` |
| 6 | [Channel LES](channel_les.md) | Periodic Gmsh hexahedra, the Sigma model, constant mass flow, running statistics, the dissipation budget | an hour, one GPU | DNS of Moser, Kim & Mansour |
| 7 | [Running on a cluster](cluster.md) | Sizing a run with `mallard check`, the job scripts for `mpirun`, Slurm, PBS and Kubernetes, GPU and core binding, `mallard ctl`, stopping and resuming from the newest restart, reading the log and the run health | minutes, laptop | Uninterrupted run, bit for bit |
| 8 | [Measuring a flow](measuring.md) | Named regions, region probes, fluxes through cut planes, wall probes, a control-volume balance, phase averages, a probe's spectrum | 10 minutes, laptop | The wall force and the conservation laws |
| 9 | [From run to figure](post_processing.md) | What a run wrote (the run report, `mallard info`), probes, fields and averages after the run (`mallard post extract`, `post derive`, `post average`), a grid convergence study (`mallard post convergence`), figures with the Python package | 16 minutes, laptop | Steady wake at Re = 40: reference computations and experiment |
| 10 | [Laminar airfoil](airfoil.md) | A structured Gmsh C-grid, steady state by time marching, wall forces, Cp and Cf, separation | 15 minutes, one GPU | High-Order CFD Workshop case C1.3 |
| 11 | [Tracers in a cylinder wake](tracers.md) | Tracers added to a developed flow from its restart file, pathlines and streaklines, quantities along each path, particle probes and crossings, and a residence time | 11 minutes, laptop | The gas velocity at the tracers, and the bubble's length and reverse flow |
| 12 | [Campaigns](campaigns.md) | A campaign file, a Reynolds sweep run two points at a time and resumed, quantities of interest with confidence intervals in one table, a mesh study with the GCI | 1.5 hours, laptop | Williamson's Strouhal curve |
| 13 | [Single-droplet evaporation](droplet_evaporation.md) | Lagrangian droplets in a gas mixture, a liquid and its saturation curve, the d² law and the wet-bulb temperature, particle probes, a time step sized by `mallard check` | seconds, laptop | d² law (Cantera) and Ranz & Marshall's experiment |
| 14 | [Sampling a design space](sampling.md) | Sobol and Latin hypercube designs over two parameters, axes that read each other, a steady-state trigger, quantities from a probe, continuation from the nearest point, the cluster launchers | 2 minutes, laptop | θ-β-M relation |

Tutorials 1 to 5, 7 to 9, and 11 to 14 run on a laptop CPU; 8, 9, 11, and 12 follow on from 3, and 14 from 2 and 12. For more cases, the
[examples](https://matthewbonanni.github.io/mallard/docs/examples/) are a catalog of ready-to-run inputs,
each with what it demonstrates and how long it takes, and the
[verification and validation](https://matthewbonanni.github.io/mallard/validation/) page shows the accuracy to expect.

The tutorials assume a build of Mallard (see the
[first simulation](first_simulation.md)), here with MPI for the
multi-rank runs, and Python 3 with the packages of
`tutorials/requirements.txt` (numpy, scipy, matplotlib, h5py, gmsh, cantera), which
also provide the `gmsh` command, and the [Python package](../guide/python.md) of `tools/`, which reads
the output through Mallard's own reader: every tutorial's scripts use it, and so can your own analysis.
The builds below make its library:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
      -DKokkos_ENABLE_OPENMP=ON -DMallard_ENABLE_MPI=ON
cmake --build build -j
cmake -S . -B build-3d -DCMAKE_BUILD_TYPE=Release \
      -DKokkos_ENABLE_OPENMP=ON -DMallard_ENABLE_MPI=ON -DMallard_DIM=3
cmake --build build-3d -j
uv venv
uv pip install -r tutorials/requirements.txt -e tools
export PATH=$PWD/.venv/bin:$PATH
```

On macOS use `-DKokkos_ENABLE_THREADS=ON` instead of OpenMP. Each tutorial
runs in a directory of your choice; the commands below use `run/<tutorial>`
inside the repository and refer to the repository as `$MALLARD`:

```bash
export MALLARD=$PWD
```

`tutorials/ci.sh` runs the same steps at reduced size, as CI does, through the
`mallard` of an install with both dimensions:

```bash
cmake --install build --prefix install && cmake --install build-3d --prefix install
tutorials/ci.sh install/bin/mallard /tmp/tutorials
```
