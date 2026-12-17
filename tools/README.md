# Tools

Mallard comes with one command, `mallard`, and a set of Python scripts that cover every step around a run: making a mesh, setting up an initial state, running, looking at the output, and comparing it with references.

![The tools by step: meshes, set-up, run, post-processing, comparison](../docs/images/tools/workflow-light.svg#gh-light-mode-only)
![The tools by step: meshes, set-up, run, post-processing, comparison](../docs/images/tools/workflow-dark.svg#gh-dark-mode-only)

| Step | General tools (in `tools/`) |
|---|---|
| [Commands](#commands): the solver, a 0D reactor, HDF5 meshes | `mallard -i`, `mallard reactor`, `mallard mesh convert` |
| [Job scripts](../docs/guide/running.md#job-scripts): Slurm (one node, several nodes), PBS, Kubernetes, plain `mpirun` | `jobs/` |
| [Meshes](#meshes): Gmsh meshes from the command line | `mesh/make_cylinder_mesh.py`, `mesh/make_annulus_mesh.py`, `mesh/plot_mesh_quality.py` |
| [Initial states](#initial-states-and-references): restart files to start runs from | `setup/isotropic_turbulence_restart.py`, `setup/channel_init.py`, `setup/profiles.py`, `setup/tile_restart.py`, `setup/interpolate_restart.py`, `setup/flame_restart.py`, `setup/znd_restart.py` |
| [References](#initial-states-and-references): exact and Cantera solutions | `setup/flame_reference.py`, `setup/detonation_reference.py`, `setup/sedov.py`, `setup/cantera_mechanisms.py` |
| [Post-processing](#post-processing): readers, plots, movies, averages | `mallard/` (the [Python package](../docs/guide/python.md)), `post/plot_vtu.py`, `post/compare_png.py`, `post/animate.py`, `post/animate_cartesian.py`, `post/animate_grid.py`, `post/animate_plane.py`, `post/insitu_statistics.py`, `post/plot_channel.py` |
| [Campaigns](../docs/guide/campaigns.md): sweeps, sampled designs, refinement studies, one table of results | `mallard/campaign/` (`python -m mallard.campaign`) |
| [Performance](#performance): benchmarks and baselines, work-precision study | `perf/perf_suite.py`, `perf/work_precision.py` |
| [Case scripts](#case-scripts): set-up and analysis of one example each | in the example's directory: `examples/<case>/plot_<case>.py`, ... |
| [Developer tools](#developer-tools): figures of these pages, CI, test reference data | `docs/`, `dev/` |

The Python scripts need numpy, scipy, matplotlib, imageio and imageio-ffmpeg; the mesh generators also need gmsh, the chemistry scripts cantera, HDF5 output h5py, and the 3D renders pyvista:

```sh
uv venv
uv pip install numpy scipy matplotlib imageio imageio-ffmpeg gmsh cantera h5py pyvista
```

The [Python package](../docs/guide/python.md) `mallard/` needs only numpy and the library every build makes (`Mallard_ENABLE_PYTHON`, on by default): `uv pip install -e tools`. The scripts in `post/` and the tutorials' scripts read the output through it, so they need that library: they find it next to the `mallard` on the `PATH`, or at `MALLARD_LIBRARY`.

A script that serves one example lives in that example's directory, next to its inputs (`examples/sod/plot_sod.py`); the others are grouped in `tools/` by step: `mesh/`, `setup/`, `post/`, `perf/`, `dev/` and `docs/`. The readers they share are the Python package `tools/mallard/`. `python tools/DIR/NAME.py --help` lists a script's options. Every figure on this page comes from running the tool it shows: [`docs/tools.py`](docs/tools.py) runs them and draws what they wrote.

## Commands

`cmake --build build` builds `build/src/mallard`; `mallard --help` lists its subcommands.

### `mallard -i`: the solver

```sh
mallard -i input.toml [--kokkos-num-threads=8]
mpirun -n 4 mallard -i input.toml
```

Runs the simulation an input file describes: see [first simulation](../docs/tutorials/first_simulation.md), [input files](../docs/guide/input_files.md) and the [input reference](../docs/input.md).

### `mallard reactor`: 0D reactors and chemistry benchmarks

Integrates one adiabatic, constant-volume reactor with the solver's chemistry (the same stiff integrator, rates and thermodynamics), writes its state over time and prints the ignition delay. Use it to check a mechanism, its tolerances and its ignition delays before a reacting run; with a `[benchmark]` table it measures the chemistry's throughput instead.

```toml
[physics]
gas = "mixture"
mechanism = "../../mechanisms/h2o2.yaml"

[reactor]
type = "constant_volume"
T = 1200.0
p = 101325.0
X = { H2 = 2.0, O2 = 1.0, N2 = 3.76 }
end_time = 2.0e-4
output_interval = 1.0e-6
output = "reactor.csv"
```

```sh
cd examples/h2_ignition
../../build/src/mallard reactor -i input.toml    # writes reactor.csv, prints the ignition delay
```

![Temperature and mass fractions of H2, O2, H2O and OH over time in the constant-volume ignition of H2/air](../docs/images/guide/ignition-light.svg#gh-light-mode-only)
![Temperature and mass fractions of H2, O2, H2O and OH over time in the constant-volume ignition of H2/air](../docs/images/guide/ignition-dark.svg#gh-dark-mode-only)

More: [Thermochemistry](../docs/guide/thermochemistry.md#0d-reactors-mallard-reactor).

### `mallard mesh convert`: meshes for large parallel runs

Writes a mesh file (Gmsh, Fluent, CGNS or OpenFOAM), or the mesh of an input file with its `[mesh.transform]`, in Mallard's HDF5 format, which every rank of a parallel run reads only its share of. Needs a build with `-DMallard_ENABLE_HDF5=ON`; HDF5 meshes need no parsing, so convert a large mesh used for many runs once.

```sh
mallard mesh convert mesh.msh mesh.h5                # from any mesh file
mpirun -n 8 mallard mesh convert input.toml mesh.h5  # the mesh of an input, written in parallel
```

The same geometry in each format, as Mallard reads it through the converter:

![The test geometry, a channel with a cylinder, read from each mesh format](../docs/images/guide/mesh_import-light.svg#gh-light-mode-only)
![The test geometry, a channel with a cylinder, read from each mesh format](../docs/images/guide/mesh_import-dark.svg#gh-dark-mode-only)

More: [Meshes](../docs/guide/meshes.md#hdf5-meshes-for-large-runs).

## Meshes

Each script writes an ASCII Gmsh 2.2 file whose physical groups become Mallard's boundary zones: name them in `[[boundaries]]` and point `[mesh] filename` at the file. For any other geometry, write a `.geo` script for Gmsh, as the [tutorials](../docs/tutorials/index.md) do.

### `make_cylinder_mesh.py`: O-grid around a cylinder

```sh
python tools/mesh/make_cylinder_mesh.py OUTPUT.msh [--n-theta 256] [--n-r 128] [--r-far 20] [--dr0 0.004] [--half] [--order 1|2|3]
```

Quadrilaterals around a cylinder of diameter 1, radial spacing growing geometrically from `--dr0` at the wall; zones `cylinder` and `farfield`. `--half` keeps the upper half with the cuts along y = 0 as `axis`, the meridian plane of a sphere for axisymmetric runs; `--order 2` or `3` writes the circles as high-order lines, so Mallard curves them. Used by [`cylinder`](../examples/cylinder) and [`sphere_axisymmetric`](../examples/sphere_axisymmetric).

![The cylinder O-grid and its boundary zones](../docs/images/guide/domain_cylinder-light.svg#gh-light-mode-only)
![The cylinder O-grid and its boundary zones](../docs/images/guide/domain_cylinder-dark.svg#gh-dark-mode-only)

### `make_annulus_mesh.py`: annulus, for curved-wall tests

```sh
python tools/mesh/make_annulus_mesh.py OUTPUT.msh [--n-r 8] [--n-theta 128] [--r-in 1] [--r-out 1.384] [--triangles] [--order 1|2|3] [--jitter 0]
```

An O-grid between two circles (zones `inner` and `outer`): quadrilaterals, triangles along alternating diagonals (`--triangles`), interior nodes moved at random by `--jitter` times the radial spacing, and curved walls with `--order 2` or `3`. The curved-boundary convergence study (`curved_convergence.py`) runs on it.

![make_annulus_mesh.py with quadrilaterals, --triangles and --jitter 0.3](../docs/images/tools/annulus_mesh-light.svg#gh-light-mode-only)
![make_annulus_mesh.py with quadrilaterals, --triangles and --jitter 0.3](../docs/images/tools/annulus_mesh-dark.svg#gh-dark-mode-only)

### `make_mallard_mesh.py`: a flying mallard

```sh
python examples/mallard/make_mallard_mesh.py OUTPUT.msh [--h-wall 0.0015] [--h-far 0.0045] [--order 1|2|3] [--preview duck.png]
```

Triangles around a duck silhouette (a periodic spline), refined linearly from `--h-wall` on the body to `--h-far`; zones `duck`, `inflow`, `outflow`, `top` and `bottom`. The mesh of the [`mallard`](../examples/mallard) example, and a template for meshing any spline outline with the gmsh Python module.

![The triangle mesh around the mallard, near field](../docs/images/tools/mallard_mesh-light.svg#gh-light-mode-only)
![The triangle mesh around the mallard, near field](../docs/images/tools/mallard_mesh-dark.svg#gh-dark-mode-only)

### `plot_mesh_quality.py`: mesh quality

The quality fields that `mallard check --mesh-fields PREFIX` writes for a 2D
mesh (non-orthogonality, skewness, aspect ratio, volume ratio), with the worst
cells circled; readable on light and dark backgrounds. Use it before a long run
to find the cells that limit the time step or the accuracy.

```bash
mallard check input.toml --mesh-fields quality
python tools/mesh/plot_mesh_quality.py quality_000000.vtkhdf quality.png --fields NON_ORTHOGONALITY SKEWNESS --worst 10
```

The figure is in [Meshes](../docs/guide/meshes.md#mesh-quality).

### Meshes of single examples

| Script | Mesh | Example |
|---|---|---|
| `make_sphere_mesh.py` | Tetrahedra of the quarter domain around a sphere (symmetry planes `symmetry_y`, `symmetry_z`), refined on the sphere and through the bow-shock layer; `--order 2`/`3` curves the sphere | [`sphere_mach3`](../examples/sphere_mach3) |
| `make_ellipsoid_mesh.py` | Tetrahedra of the quarter domain around a prolate spheroid (symmetry planes `symmetry_y`, `symmetry_z`), flat on the spheroid for `[[mesh.curved]]` to curve; `--scale` refines everything for mesh studies | [`ellipsoid`](../examples/ellipsoid) |
| `make_sphere_re300_mesh.py` | The full domain around a sphere: a prism boundary layer, tetrahedra refined through the near wake; `--scale` refines everything for mesh studies | [`sphere_re300`](../examples/sphere_re300) |
| `make_volvo_mesh.py` | Hexahedra of the Volvo bluff-body combustor: four blocks around the triangular flameholder, mesh lines normal to its faces, periodic in span | [`volvo_bluff_body`](../examples/volvo_bluff_body) |
| `make_nozzle_mesh.py` | Quadrilaterals of the upper half of a planar converging-diverging nozzle | [`nozzle`](../examples/nozzle) |

![make_volvo_mesh.py around the flameholder, and the symmetry plane of make_sphere_mesh.py](../docs/images/tools/case_meshes-light.svg#gh-light-mode-only)
![make_volvo_mesh.py around the flameholder, and the symmetry plane of make_sphere_mesh.py](../docs/images/tools/case_meshes-dark.svg#gh-dark-mode-only)

## Initial states and references

Mallard starts from a uniform state, expressions or a restart file (`[initialize] type = "restart"`). These scripts write restart files for states expressions can't describe, and compute the references runs are compared against; the file format is in [Initialization and restarts](../docs/guide/initialization.md#initial-states-from-scripts).

### `isotropic_turbulence_restart.py`: decaying isotropic turbulence

```sh
python tools/setup/isotropic_turbulence_restart.py N OUT.restart [--seed 1] [--k0 4] [--mt 0.6] [--re-lambda 100]
```

A random solenoidal velocity field on the periodic box [0, 2π]³ of N³ cells with spectrum E(k) ~ k⁴ exp(-2 (k/k0)²) and turbulent Mach number `--mt`, as exact cell averages of the same band-limited field on any N (so the meshes of a convergence study start alike). Prints the `[physics]` values (viscosity for `--re-lambda`) and the eddy turnover time to put in the input. Used by [`isotropic_turbulence`](../examples/isotropic_turbulence).

![A plane of the initial velocity and its shell spectrum against the prescribed one](../docs/images/tools/isotropic_turbulence_restart-light.svg#gh-light-mode-only)
![A plane of the initial velocity and its shell spectrum against the prescribed one](../docs/images/tools/isotropic_turbulence_restart-dark.svg#gh-dark-mode-only)

### `channel_init.py`: turbulent channel

```sh
python tools/setup/channel_init.py input.toml OUT.restart [--seed 1] [--perturbation 0.15]
```

Reads the box, cell counts, stretching and gas from an input with the generated `cartesian` mesh, walls at y = 0 and 2h and bulk velocity 1, and writes a 1/7-power mean profile plus a random, divergence-free perturbation that vanishes at the walls. Turbulence develops within about one h/u_τ, far sooner than from a laminar start. Used by [`channel_retau180`](../examples/channel_retau180) and the [channel LES tutorial](../docs/tutorials/channel_les.md).

![Mean streamwise velocity with the perturbation's spread, and the perturbation on a cross-section](../docs/images/tools/channel_init-light.svg#gh-light-mode-only)
![Mean streamwise velocity with the perturbation's spread, and the perturbation on a cross-section](../docs/images/tools/channel_init-dark.svg#gh-dark-mode-only)

### `profiles.py`: profile files for inlets

```sh
python tools/setup/profiles.py law spalding bl.csv --delta 0.02 --u-inf 30 --u-tau 1.2 --nu 1.5e-5
python tools/setup/profiles.py describe measured.csv --coordinates y --at n_m --unit y=mm --unit u=m/s --reference length=0.02 --reference velocity=30
python tools/setup/profiles.py transform bl.csv bl_50mm.csv --scale length=0.05 --scale velocity=12
python tools/setup/profiles.py show bl.csv [--plot bl.png]
```

Writes and checks the [profile files](../docs/guide/boundary_conditions.md#profile-files-metadata-and-rescaling) that `[[boundaries.data]]`, `[[initialize.data]]` and `turbulence.profile` read, with their `# mallard-profile` metadata. `law` writes an analytic profile in the wall distance `n_m` (read at the inlet's `n_m`): the power law, the developed laminar channel or pipe, or Spalding's law of the wall. `describe` adds or replaces the metadata of any CSV file (a measurement; `mallard post average --homogeneous` writes its own); `transform` rescales a described file as the input's `scale` does and records the step in its `transforms`; `show` prints the metadata and the columns' ranges, flags what the solver would reject, and plots the columns.

### `wmles_channel.py`: wall-modeled channel

```sh
python examples/channel_wmles/wmles_channel.py init input.toml OUT.restart [--seed 1] [--perturbation 0.1] [--T-center TC]
python examples/channel_wmles/wmles_channel.py analyze input.toml forces_bottom.csv forces_top.csv --t-start T \
    --reference {lm2000,lm5200,tl-m1.7,tl-m3.0} [--profile profile.csv]
```

For `examples/channel_wmles`. `init` writes `channel_init.py`'s field with a temperature profile and the matching density
for supersonic channels. `analyze` gives $Re_\tau$, $C_f$, $B_q$, the centerline temperature and $U^+$ from the force monitors (with
the heat-flux column of modeled walls) and a `mallard post average --homogeneous` profile, against Lee & Moser (downloaded on first use) or
Trettel & Larsson.

### `tile_restart.py`: repeat a periodic flow along x

```sh
python tools/setup/tile_restart.py IN.restart NX_IN COPIES OUT.restart
```

The developed flow of a periodic box (generated 3D `cartesian` mesh, NX_IN cells along x) repeated COPIES times along x, at step 0 and time 0: starts a spatially developing run (e.g. a channel with an inflow) from a periodic precursor. Run it on a mesh of COPIES × NX_IN cells along x with the same Ny, Nz and spacing. Used by [`channel_inflow_retau180`](../examples/channel_inflow_retau180).

![A periodic field of 32 cells along x, and the same field tiled three times](../docs/images/tools/tile_restart-light.svg#gh-light-mode-only)
![A periodic field of 32 cells along x, and the same field tiled three times](../docs/images/tools/tile_restart-dark.svg#gh-dark-mode-only)

### `interpolate_restart.py`: move a 3D flow to another mesh

```sh
python tools/setup/interpolate_restart.py OLD.msh OLD.restart NEW.msh NEW.restart [--neighbors 8]
```

Each cell of the new Gmsh mesh takes the inverse-distance weighted average of the nearest old cells: starts a refined run from a flow developed on a coarse mesh. Reads ASCII Gmsh 2.2 files of 3D cells; keeps the old step and time. For a conservative, high-order transfer between any two meshes (2D too), use `[initialize] type = "remap"` instead ([Remap from another mesh](../docs/guide/initialization.md#remap-from-another-mesh)).

![A coarse and a fine make_volvo_mesh.py mesh: the field on the coarse one, and interpolated onto the fine one](../docs/images/tools/interpolate_restart-light.svg#gh-light-mode-only)
![A coarse and a fine make_volvo_mesh.py mesh: the field on the coarse one, and interpolated onto the fine one](../docs/images/tools/interpolate_restart-dark.svg#gh-dark-mode-only)

### `flame_reference.py` and `flame_restart.py`: premixed flames

```sh
python tools/setup/flame_reference.py --single h2 1.0 300 full/        # Cantera FreeFlame: full/h2_phi1_T300_{mix,unity}_full.csv
python tools/setup/flame_restart.py full/h2_phi1_T300_mix_full.csv mechanisms/h2o2.yaml ohmech 8 run/
    [--ny 48 --perturb 1.5]                                       # a 2D channel with a wrinkled front
cd run && ../build/src/mallard -i input.toml && cd ..
build/src/mallard post flame run/solut/flame.vtkhdf --reference-speed 2.332    # consumption and displacement speeds
python examples/premixed_flame/plot_flame.py run/ examples/premixed_flame/reference/h2_phi1.0_mix.csv out.png
```

`flame_reference.py` computes freely propagating flames with Cantera (without `--single`, the H2/air and CH4/air sweep of [`premixed_flame`](../examples/premixed_flame)); `flame_restart.py` turns one into a Mallard run (input and restart) in the flame's frame at a given number of cells per thermal thickness, as a 1D strip or, with `--ny`, a periodic 2D channel whose front is displaced by random modes; `mallard post flame` and `plot_flame.py` compare the run with Cantera. Used by [`premixed_flame`](../examples/premixed_flame) and [`flame_2d`](../examples/flame_2d).

![The restart file's mass fractions on the cells against Cantera's profiles, and a 2D wrinkled start](../docs/images/tools/flame_restart-light.svg#gh-light-mode-only)
![The restart file's mass fractions on the cells against Cantera's profiles, and a 2D wrinkled start](../docs/images/tools/flame_restart-dark.svg#gh-dark-mode-only)

### `flame_table.py`: premixed flames against the mixture fraction

```sh
python tools/setup/flame_table.py mechanisms/h2o2.yaml ohmech h2n2_air.csv --fuel H2:0.5,N2:0.5 \
    [--oxidizer O2:1,N2:3.76] [--species H2] [--T 300] [--p 101325] [--dz 0.01] [--full full/]
```

Cantera flames of the mixtures of two streams, from the stoichiometric mixture fraction towards each side in steps of `--dz`, each from its neighbor's solution, until a flame fails or burns slower than `--min-speed` (0.02 m/s): one row per flame of `Z`, `s_L`, `delta_L` (thermal thickness), `omega_max` (the largest consumption rate of `--species`, by default the fuel's most abundant species with C or H), `phi` and `T_b`. It is the `flame_table` of `[les.combustion] sensor = "reaction"` ([thickened flames of non-premixed and partially premixed combustion](../docs/guide/les.md#non-premixed-and-partially-premixed-flames)); `--full` also writes each flame's solution for `flame_restart.py`.

### `detonation_reference.py` and `znd_restart.py`: detonations

```sh
python tools/setup/detonation_reference.py mechanisms/h2o2.yaml ohmech "H2:2, O2:1, AR:7" 298 6670 znd.csv
python tools/setup/znd_restart.py znd.csv mechanisms/h2o2.yaml ohmech 400 0.08 0.05 det.restart 2 \
    --ny 100 --ly 0.02 --pocket 0.045 0.006 0.0015 --pocket 0.044 0.014 0.0012
```

`detonation_reference.py` prints the Chapman-Jouguet speed, the von Neumann state and the induction length, and writes the ZND profile; `znd_restart.py` puts that profile behind a shock at X_SHOCK on a generated box, in 1D, 2D (`--ny`) or a 3D duct (`--nz`), with `--pocket` disks or spheres of unreacted gas behind the front to trigger cellular instability. Used by [`detonation_1d`](../examples/detonation_1d), [`detonation_2d`](../examples/detonation_2d) and [`detonation_3d`](../examples/detonation_3d).

![The ZND temperature and pressure behind the shock, and the 2D initial state with two pockets of unreacted gas](../docs/images/tools/znd_restart-light.svg#gh-light-mode-only)
![The ZND temperature and pressure behind the shock, and the 2D initial state with two pockets of unreacted gas](../docs/images/tools/znd_restart-dark.svg#gh-dark-mode-only)

### `sedov.py`: exact Sedov-Taylor blast

```sh
python tools/setup/sedov.py [--gamma 1.4]                        # xi0 of R = xi0 (E t^2 / rho0)^(1/5)
python tools/setup/sedov.py solut/ --energy E [-o sedov.png]     # a run's shock radius and density against it
```

The similarity solution behind a strong spherical shock, from its ODEs: the reference of [`sedov_3d`](../examples/sedov_3d) and [`sedov_axisymmetric`](../examples/sedov_axisymmetric).

![Density, velocity and pressure of the Sedov-Taylor similarity solution](../docs/images/tools/sedov-light.svg#gh-light-mode-only)
![Density, velocity and pressure of the Sedov-Taylor similarity solution](../docs/images/tools/sedov-dark.svg#gh-dark-mode-only)

### Other references

| Script | Reference |
|---|---|
| `examples/counterflow_diffusion/counterflow_reference.py` | Counterflow diffusion flames (Cantera): H2/N2 against air swept in strain rate up to extinction, and full solutions at given nozzle velocities (`--profile`) or local strain rates (`--match`) |
| `examples/reacting_mixing_layer/mixing_layer_reference.py` | Laminar reacting mixing layer (Cantera): the steady boundary-layer equations with detailed chemistry and mixture-averaged transport, marched in x from the splitter plate; peaks and lift-off along x, profiles across the layer and the whole field |
| `examples/autoignition_2d/autoignition_reference.py` | 0D references of the autoignition runs: homogeneous constant-volume reactor, ignition delay against temperature, multizone model of each run's initial temperatures |
| `dev/mixture_riemann.py` | Exact Riemann solution for thermally perfect mixtures of frozen composition (the multicomponent shock-tube tests) |
| `setup/cantera_mechanisms.py` | Copies the mechanisms too large for the repository (n-hexane, 1268 species) from Cantera's data into `mechanisms/external/` |

## Post-processing

Mallard writes VTKHDF files that ParaView opens (`PREFIX.vtkhdf` holds the series; with `series = false` the `.vtkhdf.series` file indexes it), VTU files in builds without HDF5 (the `.pvd` file is the series), or HDF5 files with XDMF indexes (`format = "xdmf"`); these scripts read each of them.

### `mallard`: the Python package

`tools/mallard` is the [Python package](../docs/guide/python.md) (`uv pip install -e tools`): `mallard.open` reads every file Mallard writes into numpy arrays through Mallard's own reader (a build with `-DMallard_ENABLE_PYTHON=ON`), and `mallard.post.extract`, `mallard.diff` and the other commands run as functions. Use it for your own scripts:

```python
import mallard

f = mallard.open("solut/flow.vtkhdf")
p = f.read_all("P")                           # (snapshots, cells)
g = f.geometry()                              # points, connectivity, offsets, VTK types
triangles, cell = g.triangles()               # 2D: a triangle fan of every cell, for tripcolor
for f, k in mallard.series("solut", "flow*"): # every snapshot of the series and snapshot files matching, in time order
    rho = f.read("RHO", k)
```

Its modules `vtu`, `vtkhdf`, `h5` and `tables` read the formats with numpy and h5py alone, for the example, documentation and setup scripts not yet moved onto `mallard.open`, which run without the library:

```python
import sys; sys.path.insert(0, "tools")
from mallard.vtu import read_vtu, read_vtu_cells

pts, tris, tri_cell, arrays = read_vtu("solut/riemann.vtkhdf")   # 2D: triangles of every cell (of the last snapshot)
rho = arrays["RHO"]                       # one value per cell; arrays["TIME"] is the time
pts, conn, offsets, types, arrays = read_vtu_cells("solut/flow.vtkhdf")  # 2D or 3D cells
```

`mallard.vtu` reads binary or ASCII VTU (boundary-zone output too) and takes `.vtkhdf` and `.h5` snapshots as well; `read_index(prefix)` lists the snapshots of a series (of its series file `PREFIX.vtkhdf`, or its `.vtkhdf.series` or `.pvd` index), each a path every reader here reads as that snapshot, `snapshot("solut/flow")` gives the last (`snapshot("solut/flow_000010")` a snapshot file of `series = false` or VTU output) and `series(dir)` lists the snapshots in a directory. `mallard.vtkhdf` (needs h5py) reads VTKHDF files: `read_cells(path, step)` a snapshot, `times(path)`, `snapshots(path)` the snapshots of a series file, and `read_points(path)` a probe file; `mallard.h5` (needs h5py) reads `format = "xdmf"` output (`"hdf5"` before 0.10): the mesh, the cell fields of a snapshot, and the snapshots of a series `PREFIX.xmf`. `mallard.vtu.provenance(path)` reads the provenance block of any output file, `resolved_input(path)` the [resolved input](../docs/guide/input_files.md#the-resolved-input) that made it (`None` for files of 0.9), and `mallard.vtu.units(path)` and `long_names(path)` the [units](../docs/guide/output.md#units) and descriptions of its fields; `mallard.tables.read_csv(path)` reads a probe, forces or integrals CSV file as columns and their units. `mallard.stencils` (needs h5py) reads the [stencil file](../docs/guide/output.md#mesh-and-stencil-fields) of `mallard check --mesh-fields`: `read_stencils(path).stencil(cell)` gives a cell's stencil members (global ids) with their stencil, role and boundary face, and its degree, sizes, condition number and reach.

### `plot_vtu.py`: one field of a snapshot

```sh
python tools/post/plot_vtu.py solut/riemann.vtkhdf rho.png [--var RHO] [--contours 24]
```

A quick look at a 2D snapshot without ParaView: one cell field (any array of the file) with its range and optional contours.

![Density of the 2D Riemann problem at t = 0.8 on 200 x 200 quadrilaterals, with contours](../docs/images/tools/plot_vtu-light.svg#gh-light-mode-only)
![Density of the 2D Riemann problem at t = 0.8 on 200 x 200 quadrilaterals, with contours](../docs/images/tools/plot_vtu-dark.svg#gh-dark-mode-only)

### `compare_png.py`: runs side by side

```sh
python tools/post/compare_png.py compare.png RHO fo/solut/riemann.vtkhdf teno5/solut/riemann.vtkhdf
```

The same field of several snapshots side by side, each titled with its run directory and range: compare schemes, meshes or settings at a glance.

![The same 2D Riemann problem with first-order and TENO5 reconstruction](../docs/images/tools/compare_png-light.svg#gh-light-mode-only)
![The same 2D Riemann problem with first-order and TENO5 reconstruction](../docs/images/tools/compare_png-dark.svg#gh-dark-mode-only)

### `animate.py`: movies of a 2D run

```sh
python tools/post/animate.py solut riemann [--var RHO] [--res 1000] [--fps 20] [--xlim 0 1] [--glob "flow*"]
```

An MP4 and a GIF of a 2D series (the series and snapshot files of a directory matching `--glob`, in time order, or one series file): the field (density, or `--var`, including the derived `VORTICITY` and `MACH`) with contours, beside a numerical schlieren. Frames map every pixel to the cell holding it, so any mesh works; `--frames-dir` keeps the PNG frames, and `--help` lists the layout, color and size options.

![The last frame: density and numerical schlieren](../docs/images/tools/animate-light.svg#gh-light-mode-only)
![The last frame: density and numerical schlieren](../docs/images/tools/animate-dark.svg#gh-dark-mode-only)

### `animate_cartesian.py`: very large runs on generated quad meshes

```sh
python tools/post/animate_cartesian.py extract solut grid [--delete] [--follow]   # each snapshot to grid/NAME.npy
python tools/post/animate_cartesian.py render grid movie [--width 3840 --height 2160]
python tools/post/animate_cartesian.py still grid/NAME.npy still                  # one pixel per cell
```

For millions of cells: `extract` turns each snapshot (VTKHDF, or (P)VTU) into a float32 grid, optionally deleting the snapshot and following a running case (`--follow`) so disk use stays bounded; `render` makes pixel-exact 4K frames (density shaded by the schlieren, area-averaged from the full grid so nothing aliases) and the MP4; `still` writes the density and the schlieren at one pixel per cell, like the [gallery](https://matthewbonanni.github.io/mallard/gallery/)'s 4096² still.

![still_density.png and still_schlieren.png of the 200 x 200 run](../docs/images/tools/animate_cartesian-light.svg#gh-light-mode-only)
![still_density.png and still_schlieren.png of the 200 x 200 run](../docs/images/tools/animate_cartesian-dark.svg#gh-dark-mode-only)

### `animate_grid.py`: several cases in one movie

```sh
python tools/post/animate_grid.py tools/post/hero_grid.json hero [--workers 4]
```

Several cases side by side, synchronized in normalized time t / t_end, from a JSON configuration of rows of panels: fields, wall profiles against reference data, detonation soot foils, pre-rendered frame sequences (e.g. 3D views) and time series traced over a reference curve. `hero_grid.json` makes the animation at the top of Mallard's README (its `_inputs` lists where each input comes from).

![Double Mach reflection, 2D Riemann problem, detonation, Taylor-Green vortex and sphere wake in one animation](../docs/images/hero.gif)

### `animate_plane.py`: movies of a cut plane of a 3D run

```sh
python tools/post/animate_plane.py movie/midspan midspan --field "VORTICITY_Z:RdBu_r:-8000:8000:vorticity [1/s]" \
    [--field ...] [--columns 1] [--axes x,y] [--scale 1000 --units mm] [--crop=X0,X1,Y0,Y1] [--t-scale 1000 --t-unit ms]
```

An MP4 of a `cut_plane` region series (`PREFIX_<step>.vtkhdf`, `.vtp` or `.vtu`), a panel per `--field` (name, optionally `NAME*FACTOR` to scale it, colormap, limits and label), `--columns` per row, each cut cell drawn flat in its own value: nothing is interpolated. Writes `OUTPUT_poster.png` (the last frame, or the one nearest `--poster-time`) and keeps the PNG frames in `OUTPUT_frames/`.

### `insitu_statistics.py`: spectra, correlations and phase averages

```sh
python tools/post/insitu_statistics.py plot spectra.csv --pair U_X,U_X -o spectra.png
python tools/post/insitu_statistics.py spectra input.toml restart_*.restart -o reference.csv
python tools/post/insitu_statistics.py compare spectra.csv reference.csv
python tools/post/insitu_statistics.py phase input.toml probe_wake.csv -o phase.npz
```

Reads and checks the output of `[statistics.spectra]` and `[statistics.phase]` ([statistics guide](../docs/guide/statistics.md)): `plot` draws the spectra and correlations of one pair along each direction; `spectra` recomputes a run's spectra, correlations and plane means from restart files taken at the sampling steps (numpy FFTs, the solver's time weights) in the solver's CSV format, and `compare` gives the largest difference between two such files; `phase` phase-bins a `[[probes]]` series with the solver's phase rule, to compare with the in-situ `PHASE_` fields at the probe point.

## Performance

### `perf_suite.py`: benchmarks and baselines

```sh
python tools/perf/perf_suite.py run --build-2d build --build-3d build-3d [--repeats 3] [--cases teno5_2d,h2o2] --out perf.json
python tools/perf/perf_suite.py compare perf.json [--hardware NAME] [--threshold 0.05]
python tools/perf/perf_suite.py update-baselines perf.json
```

Runs the performance set of `benchmarks/perf/` (flow solver in 2D and 3D, reacting mixtures, chemistry): a warm-up, then the best of several runs with their spread, as JSON or CSV. `compare` fails when a case is slower than the baseline for that hardware by more than both the threshold and the spread. Standard library only. See [Performance](../docs/guide/performance.md) for the measured numbers.

![Baseline throughput of each benchmark on each GPU](../docs/images/tools/perf_baselines-light.svg#gh-light-mode-only)
![Baseline throughput of each benchmark on each GPU](../docs/images/tools/perf_baselines-dark.svg#gh-dark-mode-only)

### `work_precision.py`: error against cost

```sh
python tools/perf/work_precision.py run --mallard-2d build/src/mallard --mallard-3d build-3d/src/mallard --out cpu --threads 2 [--jobs 6 --cpus 0-11]
python tools/perf/work_precision.py reference --mallard-2d build/src/mallard --out cpu
python tools/perf/work_precision.py collect cpu gpu
python tools/docs/work_precision.py --table
```

Runs the [work-precision study](../docs/design/work_precision.md): the isentropic vortex on 2D squares and irregular triangles and on 3D hexahedra and tetrahedra, and the Shu-Osher problem, each with MUSCL and TENO-E 3 to 6 on meshes from coarse to fine, until the next mesh would take longer than `--max-wall` seconds. Each run's record (its run id, steps, wall time and its parts, peak memory, build and device, all read from its `mallard.jsonl`) and error (from `mallard post convergence --exact`, or against the Shu-Osher reference) go to `results.jsonl` in the output directory; `collect` merges directories, one per platform, into `tools/docs/work_precision.json`, from which `tools/docs/work_precision.py` draws the figures and prints the cost of reaching each target error. Runs already in the output directory are read back, not repeated. On a GPU, `--defer-errors` keeps the snapshots and writes no records, so that the same `run` command on a copy of the directory, on a CPU machine, computes the errors (`post convergence` runs on one host thread) without holding the GPU.

## Case scripts

These set up or analyze one example each, and live in its directory (`examples/<case>/`) unless they also serve others (`tools/setup/`, `tools/post/`); their figures are on the [Examples](https://matthewbonanni.github.io/mallard/docs/examples/) and [Validation](https://matthewbonanni.github.io/mallard/validation/) pages, and `--help` gives each one's usage.

| Example | Set-up | Analysis against references | Animation |
|---|---|---|---|
| [`sod`](../examples/sod) | | `plot_sod.py`: density profiles against the exact solution | |
| [`viscous_shock_tube`](../examples/viscous_shock_tube) | | `plot_viscous_shock_tube.py`: wall density and lambda-shock triple point against Zhou et al. | |
| [`nozzle`](../examples/nozzle) | `make_nozzle_mesh.py` | `plot_nozzle.py`: mass flow, shock position and stagnation pressure against the quasi-one-dimensional solution; `--figure` draws the guide's figure | |
| [`heated_duct`](../examples/heated_duct) | | `plot_heated_duct.py`: the steady run against Rayleigh flow, and the closed duct's mass against `mdot t` for `inlet_mass_flow` and `inlet_state`; `--figure` draws the guide's figures | |
| [`forced_inlet`](../examples/forced_inlet) | | `plot_forced_inlet.py`: x-t diagrams of the velocity and temperature fluctuations (acoustic and entropy waves) and the inlet cell against the forcing; `--figure` draws the guide's figure | |
| [`poiseuille_pipe`](../examples/poiseuille_pipe) | | `plot_poiseuille.py`: axial velocity against the exact cell averages | |
| [`pulsed_jet`](../examples/pulsed_jet) | | `plot_pulsed_jet.py`: the vortex rings' core positions, translation speed, diameter and circulation against the slug model, and the inlet cell against `U(t)`; `--png` draws the vorticity and both histories, `--figure` the guide's figure | `animate_pulsed_jet.py` |
| [`noh_axisymmetric`](../examples/noh_axisymmetric) | | `plot_noh.py`: density and shock radius by direction against the exact solution | |
| [`sphere_axisymmetric`](../examples/sphere_axisymmetric) | `make_cylinder_mesh.py --half` | `plot_sphere_axisymmetric.py`: drag, separation angle and wake length | |
| [`sedov_3d`](../examples/sedov_3d) | | `sedov.py` | `animate_sedov.py` |
| [`sphere_mach3`](../examples/sphere_mach3) | `make_sphere_mesh.py` | `plot_sphere.py`: bow-shock standoff against Billig | `animate_sphere.py` |
| [`ellipsoid`](../examples/ellipsoid) | `make_ellipsoid_mesh.py` | `compare_ellipsoid.py`: flat against curved wall faces, drag and entropy error (exact: 0) and wall pressure against potential flow, over mesh scales | `animate_ellipsoid.py` |
| [`sphere_re300`](../examples/sphere_re300) | `make_sphere_re300_mesh.py` | `plot_sphere_re300.py`: Strouhal number, drag and lift | `animate_sphere_re300.py` |
| [`taylor_green_3d`](../examples/taylor_green_3d) | | `plot_taylor_green.py`: kinetic energy and dissipation rate against the spectral DNS | `animate_taylor_green.py` |
| [`isotropic_turbulence`](../examples/isotropic_turbulence) | `isotropic_turbulence_restart.py` | `isotropic_turbulence_stats.py`, `plot_isotropic_turbulence.py`: filtered statistics and spectra against Johnsen et al. | `animate_isotropic_turbulence.py` |
| [`channel_retau180`](../examples/channel_retau180) | `channel_init.py` | `mallard post average`, `plot_channel.py`: profiles in wall units against Moser, Kim & Mansour | `animate_channel.py` |
| [`channel_inflow_retau180`](../examples/channel_inflow_retau180) | `tile_restart.py` | `mallard post average`, `plot_channel.py` | |
| [`channel_wmles`](../examples/channel_wmles) | `wmles_channel.py init` | `mallard post average`, `wmles_channel.py analyze`: C<sub>f</sub>, Re<sub>τ</sub>, B<sub>q</sub>, T<sub>c</sub> against Lee & Moser and Trettel & Larsson | |
| [`cbc_les`](../examples/cbc_les) | `cbc_les.py` (initial field, rescaling) | `cbc_les.py`: spectra against Comte-Bellot & Corrsin, dissipation budget | |
| [`volvo_bluff_body`](../examples/volvo_bluff_body) | `make_volvo_mesh.py`, `volvo.py probes` | `volvo.py profiles`, `plot`, `budget`: against the experiment | `volvo.py slice`, `animate`, `render` |
| [`flame_turbulence`](../examples/flame_turbulence) | `flame_turbulence.py hit`, `init` | `flame_turbulence.py analyze`, `figure`; `tfles_apriori.py` | `render_flame_turbulence.py` |
| [`reactive_shock_tube`](../examples/reactive_shock_tube) | | `plot_reactive_shock_tube.py`: reaction front, peak temperature and pressure | |
| [`detonation_1d`](../examples/detonation_1d) | `detonation_reference.py`, `znd_restart.py` | `plot_detonation.py`: front speed and induction length against CJ and ZND | |
| [`detonation_2d`](../examples/detonation_2d) | `znd_restart.py --ny` | `soot_foil.py`: front speed, triple points, cell width, soot foil | `animate_detonation_2d.py` |
| [`detonation_3d`](../examples/detonation_3d) | `detonation_window.py` (moving window, `extrude` from 2D) | `soot_foil_3d.py`: the four wall foils and track spacings | `animate_detonation_3d.py` |
| [`premixed_flame`](../examples/premixed_flame) | `flame_reference.py`, `flame_restart.py`, `flame_sweep.py setup` | `mallard post flame`, `plot_flame.py`, `flame_sweep.py report`: flame speeds and profiles against Cantera | |
| [`flame_2d`](../examples/flame_2d) | `flame_restart.py --ny` | `mallard post flame` | `animate_flame_2d.py` |
| [`counterflow_diffusion`](../examples/counterflow_diffusion) | `counterflow_reference.py`, `counterflow_setup.py` (mesh, initial state and input) | `plot_counterflow.py`: peak temperature against strain rate, profiles | |
| [`reacting_mixing_layer`](../examples/reacting_mixing_layer) | `mixing_layer_reference.py`, `mixing_layer_setup.py` (mesh, initial state and input) | `plot_mixing_layer.py`: lift-off lengths, peaks along x and profiles against the boundary-layer reference | |
| [`triple_flame`](../examples/triple_flame) | `triple_flame.py` | `triple_flame_analysis.py`: propagation speed against Ruetsch et al. | `animate_triple_flame.py` |
| [`flame_vortex`](../examples/flame_vortex), [`flame_vortex_quenching`](../examples/flame_vortex_quenching) | `flame_vortex.py` | `flame_vortex_analysis.py`: regimes on the spectral diagram of Poinsot et al. | `animate_flame_vortex.py` |
| [`autoignition_2d`](../examples/autoignition_2d) | `autoignition_restart.py`, `autoignition_reference.py` | `autoignition_deflagration.py`, `autoignition_analysis.py`: heat release against the 0D references, deflagration share | `animate_autoignition.py` |
| [`shock_bubble_3d`](../examples/shock_bubble_3d) | `shock_bubble.py` (initial state) | `shock_bubble.py`: x-t diagram velocities against Haas & Sturtevant | `animate_shock_bubble.py` |
| Head-on flame-wall quenching | `dev/flame_wall.py setup` (Cantera flame, 1D strip to a cold wall) | `flame_wall.py analyze`: wall heat flux and flame position over time | |
| Curved boundaries | `mesh/make_annulus_mesh.py` | `dev/curved_convergence.py`: orders of accuracy, straight against curved walls | |

## Developer tools

| Script | Purpose |
|---|---|
| `dev/device_changes.sh [BASE]` | Whether the changes since BASE touch device code (a changed `src/` file with Kokkos device constructs, or a Kokkos bump): decides whether CI runs the CUDA builds and whether a PR needs GPU CI |
| `dev/main_covered.sh COMMIT [OWNER/REPO]` | Whether a commit pushed to `main` lands a tree that already passed the gate in a batch: its pull request's head carries `batch.yml`'s `CI` status, that status's `ci.yml` run passed, and `main` reaches the run's tree at the commit or after it (waits up to `WAIT` seconds, default 900); `ci.yml` then skips the gate on that push |
| `dev/gpu_runtime_tests.sh [--full] BUILD` | GPU runtime checks of a CUDA build, on one GPU and on 2 ranks (`MPIEXEC=none`: one GPU only): the step graph and stream ordering tests, then a representative set of tests under NVIDIA's compute-sanitizer (memcheck, racecheck, synccheck) with `MALLARD_TEST_CUDA_GRAPHS=off`, as compute-sanitizer misreports kernels in step graphs (#1076); racecheck fails on errors, not warnings; memcheck and initcheck skip the CUDA API errors NCCL and Open MPI make and handle (`dev/compute_sanitizer_suppressions.xml`), and memcheck reports explicit API errors only; `--full` adds initcheck, memcheck on the whole suite but the chemistry reactor tests, and every MPI test on the ranks `MPIEXEC` starts (several nodes for NCCL across the network). Run on demand ([CONTRIBUTING](../CONTRIBUTING.md)) |
| `dev/check_output_units.py MALLARD` | Runs a small case and checks with h5py and `tools/mallard`'s h5py readers that every snapshot and monitor format carries the same units for each field, and that `mallard info --format json` finds them too; the `openmp` job of `ci.yml` runs it |
| `dev/check_restart_tools.py MALLARD...` | Runs a small periodic box and checks that `tools/mallard/restart.py` (`read`, `write`), `setup/tile_restart.py`, `setup/interpolate_restart.py` (3D) and `post/insitu_statistics.py spectra` read the restart files it writes, compressed too where the build has zlib, so a new restart format version fails it until the reader learns it; the `openmp` (2D) and `clang-23-arm64` (3D) jobs of `ci.yml` run it |
| `dev/check_workflow_triggers.py` | Fails if a GitHub workflow runs on pull requests or on pushes to branches other than `main` (CI on branches runs only by hand; releases by dispatch on `main`); the first job of `ci.yml` runs it |
| `dev/check_support_matrix.py` | Fails if a test or build job of the GitHub workflows is missing from the [support matrix](../docs/guide/support.md) or the [supported-platforms table](../docs/installation.md#supported-platforms), or either names a job no workflow has; the first job of `ci.yml` runs it |
| `dev/check_ci_only.py ONLY` | Fails if the `only` input of a `ci.yml` dispatch names a job it doesn't know (valid: the backend names, `tutorials`, `device`, `spack`, `fuzz`), so a typo fails the run instead of skipping jobs; the first job of `ci.yml` runs it |
| `dev/test_coverage.py run\|merge` | The coverage map of the test suite: `run` runs each test of a Clang source-based coverage build in its own process and records the files it depends on (the files it executes, the headers they include directly, the data files they name) and the functions it executes; `merge` joins the 2D and 3D maps (gzip JSON); `coverage.yml` runs it nightly on `main` when it has changed; standard library only |
| `dev/apt_install.sh PACKAGE...` | `apt-get update` and `install` for the CI jobs, with a time limit per try and three tries (later ones off the Azure mirror) |
| `dev/check_subview_copies.py` | Fails on a host-device copy (`deep_copy`, `create_mirror_view_and_copy`) of a subview of a View of rank 2 or more that may not be contiguous in its layout (row ranges of default-layout Views are not on CUDA and HIP, where the copy throws); a comment `subview-copy: contiguous` marks a copy proven contiguous; `precheck.sh` runs it |
| `dev/check_spelling.py` | Fails on British spellings in tracked text files (Mallard uses American spelling everywhere), except names fixed by other formats or published titles; the first job of `ci.yml` runs it |
| `docs/make_figures.py` | The figures of the user guide (`docs/images/guide/`) and the theory manual (`docs/images/theory/`), light and dark: schematics, domains from the example inputs, and short Mallard runs (`--mallard build/src/mallard`; `--mallard3d` for the 3D region and probe figures) |
| `docs/run_report.py` | The sample run report of the user guide, `docs/images/guide/run_report_sample.html`: a short 2D shock run with integrals and forces, its report rebuilt by `mallard info DIR --html` from its run record with the host and directory replaced by placeholders (`--mallard build/src/mallard`; also run by `make_figures.py --mallard`) |
| `docs/particles.py [--mallard build/src/mallard]` | The particle figures alone: the response of a particle to the gas and the drag laws (exact), a step across a face; with `--mallard`, particles spiraling out of solid-body rotation, terminal velocities and the bouncing particles of `examples/particle_bounce`, against their exact solutions, from short runs |
| `docs/ash_plume.py [--compute --mallard build/src/mallard --runs DIR]` | The figure of [deposition](../docs/guide/particles.md#walls) from the [`ash_plume`](../examples/ash_plume) example: the plume and its ash, where the ash landed by diameter, and its impact velocity against the terminal velocity, from `tools/docs/ash_plume.json`; `--compute` runs the example (about 7 minutes on two CPU threads) and rewrites the file |
| `docs/boundary_data.py [--compute --mallard build/src/mallard]` | The figure of [profiles from data](../docs/guide/boundary_conditions.md#profiles-from-data): one table on a 30 mm and a 50 mm inlet, read at the wall distance in meters and at the normalized coordinate along the inlet, the face values of a boundary probe against the table's rows; `--compute` runs the two one-step cases into `boundary_data.json`, which `make_figures.py` draws without Mallard |
| `docs/post_flame.py [--compute --mallard build/src/mallard]` | The figures of [`mallard post flame`](../docs/guide/thermochemistry.md#flame-speed-and-thickness): the last profile of the premixed flame tutorial with T_u, T_b, x_f, the steepest gradient and delta_T, and the consumption of H2; S_c and S_d of each snapshot against time with the summary's windows; `--compute` runs the tutorial on a Cartesian strip and measures it (about 7 min on 2 threads) into `post_flame.json`, which `make_figures.py` draws without a build |
| `docs/regions.py` | The region figures alone: cell volume fractions of every primitive and boolean on coarse unstructured meshes, from one-step runs |
| `docs/axisymmetric_curved.py [--compute --mallard build/src/mallard]` | The figure of curved walls in [axisymmetric runs](../docs/design/axisymmetric.md#curved-boundaries): the wall entropy error of inviscid flow over a sphere at Mach 0.3 (`dev/axisymmetric_sphere.py`, TENO3) along the wall and against the mesh, straight against curved walls; `--compute` runs the six cases (about 30 min on 2 threads) into `axisymmetric_curved.json`, which `make_figures.py` draws without a build |
| `docs/case_view.py` | The case view figures alone: the images `mallard check --view` draws of a 2D duct and (`--mallard3d`) a 3D channel |
| `docs/structured_blocks.py [--mallard build/src/mallard]` | The [cell numbering](../docs/guide/performance.md#cell-numbering) figure: the structured blocks of a 2D mesh of quadrilaterals and triangles, periodic in x, and the order of their cells, from a NumPy port of `src/mesh/structured_blocks.cpp`; with `--mallard`, Mallard's count of blocks and their share of the cells must match the port's |
| `docs/check_resolution.py [--compute --mallard build/src/mallard]` | The figure of the [resolution report per region](../docs/guide/input_files.md#values-per-region): `DELTA_OVER_ETA`, the first-cell y+ along a wall and the checked rows of a developing channel flow in two regions; `--compute` runs the case with `[statistics]` (about 4 min on 2 threads) and checks it from its restart file into `check_resolution.json`, which `make_figures.py` draws without Mallard |
| `docs/geometry.py` | The figures of the [geometry guide](../docs/guide/geometry.md): schematics of the region primitives, booleans, transforms and signed distance, and from one-step runs the volume fractions on a Cartesian and an O-grid, the probe samples, and the convergence of cell-average and point probe values |
| `docs/high_order_cost.py --mallard build/src/mallard [--threads 2]` | The error-against-cost study of the [numerics guide](../docs/guide/numerics.md#why-high-order): the isentropic vortex on irregular triangles with FO, MUSCL, TENO-E 3 and 5 on several meshes, its L2 error, cell count and wall time saved to `high_order_cost.json`; without `--mallard`, redraws the figure (as `make_figures.py` does) and prints the orders and the cost of reaching an error |
| `docs/flamelet.py [--compute]` | The figures of [tabulated chemistry](../docs/guide/flamelet.md) and its design notes, from a sample FPV table of Cantera counterflow flamelets (H2/N2 against air, `mechanisms/h2o2.yaml`): the S-curve with its stable, unstable and extinguished branches, the table against `Lambda` at `Z_st`, its fields over `(Z, Lambda)`, the FPV map and lookup, the beta-PDF variance and the thickened flame's sensor; `--compute` solves the flamelets (Cantera, about 3 min) into `flamelet.json`, which `make_figures.py` draws without Cantera; it writes no table file |
| `docs/liquid_library.py [--compute]` | The figures of [named liquids](../docs/guide/particles.md#named-liquids) and their [design notes](../docs/design/liquid_library.md): the saturated-liquid properties of seven library fluids, and the largest error of their tables against the knots on stretched and uniform grids for water and n-dodecane; `--compute` computes them from the CoolProp Python package (seconds) into `liquid_library.json`, which `make_figures.py` draws without CoolProp |
| `docs/thickened_flames.py` | The figure of the [thickened flames of non-premixed flames](../docs/guide/les.md#non-premixed-and-partially-premixed-flames): `s_L`, `delta_L` and the largest thickening against `Z`, from the flame table of `examples/triple_flame/tfles` |
| `docs/chemistry.py [--compute --mallard build/src/mallard]` | The figures of the chemistry integrators in the [chemistry design notes](../docs/design/chemistry.md): the ignition-delay error of RODAS and BDF against their throughput at each `atol` (V1 and V2 ignitions, `benchmarks/chemistry`), and where `explicit_step` keeps, fails and skips the explicit step across 1D H2/air and CH4/air flames with the chemistry time it saves on 2D ones; `--compute` runs them (`mallard reactor`, about 3 min; the flames, about 10 min, from `flame_restart.py` runs in `--runs`) into `chemistry.json`, which `make_figures.py` draws without Mallard |
| `docs/tools.py` | The figures of this page (`docs/images/tools/`), from running each tool (`--mallard` for those from Mallard runs) |
| `docs/cli.py --mallard build/src/mallard [--check]` | The help pages of the [command line](../docs/guide/cli.md) page, from running `mallard <command> --help` for every command `mallard --help` lists; `CliTest.UserDocsShowEveryHelpPage` fails when they are out of date; standard library only |
| `docs/polyhedra.py` | The figure of [polyhedral cells](../docs/theory/finite_volume.md#polyhedral-cells): a polyhedron's face fans and tetrahedra, and the errors of first order and MUSCL on polyhedra, hexahedra and tetrahedra from `polyhedra.json` (the periodic advection study of `test/periodic3d_test.cpp`) |
| `docs/lebesgue.py [--test build-3/test/mallard-test3d ...]` | The figures of the [Lebesgue-bound design notes](../docs/design/lebesgue_stencils.md): the Lebesgue constants of the chosen TENO-E central stencils against fixed sizes, and accuracy, stability and stencil size against the bound; `--test` runs the `DISABLED_Verification/Lebesgue*` tests of test-suite builds compiled with the bounds to compare (`MAX_LEBESGUE_3D`, `MAX_LEBESGUE_2D`) into `lebesgue.json`, which `make_figures.py` draws without a build |
| `docs/verification.py` | The [verification manual](../docs/verification/index.md) (`docs/verification/`): runs the convergence tests of 2D and 3D test-suite builds (`--test build-2/test/mallard-test2d build-3/test/mallard-test3d`) and writes its order-of-accuracy tables, `results.json` and plots (`docs/images/verification/`); without `--test`, redraws them from `results.json` |
| `docs/feature_matrix.py [--check]` | The [feature matrix](../docs/guide/features.md): each pair of features marked validated, verified, implemented, rejected or untested, from the input guards in `src/`, the example cards' `validation` entries, `docs/verification/results.json`, `test/features.toml` and the support matrix; `--check` fails on a stale page or an inconsistent record (first job of `ci.yml`); standard library only |
| `docs/cpp_api.py [--check]` | The [C++ API reference](../docs/guide/cpp_api_reference.md), from the headers of `include/mallard/`: every public symbol with its declaration and comment; fails when a public symbol has no comment or the C++ guides name one the headers do not have; `--check` fails on a stale page (first job of `ci.yml`); `docs/api_reference_test.py` tests both references' checks; standard library only |
| `docs/moving_heat_source.py [--compute --mallard build/src/mallard] [--run DIR]` | The figure of the [moving heat source](../docs/guide/sources.md#moving-heat-sources) in the sources guide: a beam swept along a path ignites H2/air, the ignition times along the path against the beam's passage, and the flame's consumption speed against Cantera's; `--compute` runs `examples/moving_heat_source` (about 8 min on 2 threads), `--run` reads a finished run of it, into `moving_heat_source.json`, which `make_figures.py` draws without a build |
| `docs/python_api.py [--check]` | The [Python API](../docs/guide/python_api.md) reference, from the package's docstrings (read with `ast`, without importing it), the classes of the solver bindings (`src/api/python_module.cpp`, with the comments of the C++ members they bind) and the typed configs; fails when a name of `mallard.__all__` is undocumented or a documented one is not public, or when the guides name what the package does not have; `--check` fails on a stale page (first job of `ci.yml`); standard library only |
| `docs/api_examples.py [--check]` | The code blocks of the [C++](../docs/guide/cpp_api.md) and [Python](../docs/guide/python.md) API guides and the [API cookbook](../docs/guide/api_cookbook.md), rewritten from the programs of `examples/api/` that a build compiles and `test/python/test_api_examples.py` runs: a block follows a marker `<!-- example: examples/api/<program>#<region> -->`, a region lies between `// <docs:region>` and `// </docs:region>` (`#` in Python), and a C++ or Python block of the guides' API sections without a marker is an error; `--check` fails on a stale block (first job of `ci.yml`); standard library only |
| `docs/campaign_keys.py [--check]` | The key tables of the [campaigns guide](../docs/guide/campaigns.md), from `mallard/campaign/keys.py`, the declaration the campaign driver reads its keys by and `mallard campaign keys` lists; `--check` fails on a stale page (`dev/precheck.sh`); standard library only |
| `docs/python.py --mallard build/src/mallard` | The figure of the [Python](../docs/guide/python.md) page, drawn with the package from the Sod example (a build with HDF5; `make_figures.py` runs it) |
| `docs/triple_flame_sensor.py [--compute --mallard build/src/mallard]` | The figure of the thickened flame's reaction sensor on a triple flame in the [LES guide](../docs/guide/les.md#non-premixed-and-partially-premixed-flames): heat release, the sign of `FLAME_INDEX` with the sensor `TF_OMEGA`, and `TF_F`; `--compute` runs `examples/triple_flame/tfles` on a smaller domain for 3 flame times (about 35 min on 2 threads) into `triple_flame_sensor.json`, which `make_figures.py` draws without a build |
| `docs/used_in.py [--check]` | The "Used in" line of each feature section of the user guide, from the example inputs; `--check` fails on stale lines (first job of `ci.yml`); standard library only |
| `docs/figstyle.py`, `docs/meshes.py`, `docs/domains.py`, `docs/schematics.py`, `docs/theory.py`, `docs/teno.py`, `docs/runs.py`, `docs/remap_tgv.py` | Their shared style (light and dark palettes, SVG output), mesh readers and figure sets |
| `../tutorials/common/` | `tutfig.py` (the tutorials' figure style), `gmsh_mesh.py` (Gmsh meshes for plots), `snapshots.py` (series of VTKHDF or VTU snapshots, through the Python package) |
| `dev/make_import_meshes.py` | The mesh-import test fixtures in `test/data/meshes/`: one geometry as Gmsh, CGNS, Fluent and OpenFOAM, 2D and 3D, linear and curved |
| `dev/chemistry_reference.py`, `dev/transport_reference.py` | Cantera reference data for the chemistry and transport tests (`test/data/chemistry/`, committed so the tests need no Cantera) |
| `dev/v3_reference.py`, `dev/v3_check.py` | Constant-volume ignition with large mechanisms: Cantera references, and `mallard reactor` against them |
| `dev/check_doc_lists.py` | Lists the list blocks of the pages the website builds (`docs/`, README, CONTRIBUTING, examples and tools READMEs) that its Python-Markdown breaks where GitHub does not: nested blocks indented less than 4 spaces, and lists or items with no blank line after a paragraph or nested block; runs in `ci.yml`; standard library only |
| `dev/check_doc_links.py` | Lists the links between `docs/` pages whose page or anchor (a heading, `{#id}` or HTML `id`) does not exist, which stop the website's strict build; runs in `ci.yml`; standard library only |
| `dev/check_doc_toml.py` | Parses every ```` ```toml ```` snippet of the Markdown docs (`docs/`, README, examples, tutorials) and lists those that are not valid TOML; runs in `ci.yml`; standard library only |
| `dev/input_catalog.py` | The key catalog `docs/input-keys/` (one file per input key, with its type, default or requiredness and accepted values, as setup records them): `build` runs `mallard check --catalog` on every example and tutorial in 2D and 3D and merges them (`--check` compares with the committed files); `docs` checks `docs/input.md` against it: every documented key is in it (except the few no example sets up yet, listed in the script), the stated defaults (in a Default column, or in older tables the row's text) and the keys marked required are its, every key-table row under any heading is read, and every key has the `description` and `docs` of its row in `docs/input.md` (`--write` rewrites them). Both run in `ci.yml`; standard library only |
| `dev/check_upgrade_input.py` | Runs `mallard input upgrade` on every input file of every release tag: it must succeed, leave nothing to upgrade, and return up-to-date files byte for byte (CI, openmp job); standard library only |
| `dev/changelog.py` | Changelog fragments (`changelog/`): `check` fails when a branch changes `src/` without adding one (first job of `ci.yml`); `notes X.Y.Z` / `notes Unreleased` prints a release's section or previews the next; `release X.Y.Z` folds the fragments into `CHANGELOG.md`; standard library only |
| `post/hero_grid.json` | The configuration of the README animation (`post/animate_grid.py`) |
