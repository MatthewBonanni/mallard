# Input file reference

Mallard reads a single [TOML](https://toml.io) file: `mallard -i input.toml`.
This page lists every key; the [user guide](guide/input_files.md) explains
by topic when to use them, with examples and figures.
Kokkos options such as `--kokkos-num-threads=N` or `--kokkos-device-id=N` can be appended.
A renamed or removed key is still read, with a warning, for at least one minor
release, and `mallard input upgrade old.toml > new.toml` rewrites old inputs
([deprecation policy and changed keys](guide/input_files.md#inputs-from-older-releases)).

The spatial dimension is fixed at build time with the CMake option
`-DMallard_DIM=2` (default) or `3`, which builds `mallard2d` or `mallard3d`;
`mallard` runs the one of the case's mesh ([Meshes](guide/meshes.md)). Vectors in the input (`u`, `gravity`,
`rhou`) have that many components, and expressions are in `x`, `y`, `z`
(`z` is 0 in 2D) and, where noted, `t`, in one language for every section:
[Expressions](guide/expressions.md). Below, `[u_x, u_y]` reads
`[u_x, u_y, u_z]` in 3D.

Every key in the file must be one the run reads: a key that is misspelled,
in the wrong table, or unused with the chosen settings (for example
`[numerics.face_reconstruction] order` with `type = "MUSCL"`) is an error,
listed with its line and the closest key Mallard looked for.

## Units

Numbers are in SI units. Every dimensional key also takes a quantity with a
unit, as a string converted to SI on read: `p = "1 atm"`, `T = "25 degC"`,
`Lx = "5 mm"`, `u = ["10 m/s", 0.0]`, `strength = "20 1/s"`. A unit of the
wrong dimension is an error naming the key and its dimension. Expressions are
in SI units (a key that takes an expression also takes a single quantity).
Syntax and the unit table: [Units](guide/input_files.md#units).

| Dimension | Keys |
|---|---|
| Time (s) | `run.dt`, `t_stop`, `t_wall_stop`; `write_data.time_interval`; `precursor.start_time`, `blend_time`; `statistics.t_start`, `statistics.spectra.t_start`, `statistics.phase.t_start`, `period`, `t_reference`; `statistics.conditional.t_start`; `probes.time_interval`, `probes.spectra.t_start`, `length`, `time_interval`; `reactor.end_time`, `output_interval`; `benchmark.dt` |
| Length (m) | `mesh.Lx`, `Ly`, `Lz`; `frame.origin`; `mesh.transform.scale` (the length of one mesh-file unit), `translate`; `mesh.r_inner`, `r_outer` (annulus); `periodic.translation`, `center`; `boundaries.L`, `corners`, `origin`, `toward`; `initialize.turbulence.length_scale`, `kolmogorov_scale`, `period`; `wall_model.exchange_distance`, `edge_distance`; `turbulence.length_scale`; `precursor.translate`, `pivot`; `les.combustion.delta_L`; `probes.point`, `points`, `start`, `end`, `vertices`, `center`, `moment_center`, `radius`, `pivot`, `translate`, `size`, `inner_radius`, `length`, `base`, `base_radius`, `top_radius`, `bounds`, `spectra.strouhal.length`; `statistics.phase.probe`; `particles.points`, `lattice.lo`, `hi`, `diameter`, `minimum_diameter`, `deposition_width`; region lengths (`center`, `radius`, `size`, `vertices`, `translate`, `pivot`, `edge`, ...) |
| Angle (plain numbers in degrees) | `mesh.transform.rotate` (2D), `rotate.angle` (3D); `precursor.rotate` (2D), `rotate.angle` (3D); `probes.rotate` (2D), `rotate.angle` (3D), `angles`; region `rotate` (2D), `rotate.angle` (3D); `mesh.angle` (annulus); `periodic.angle` |
| Temperature (K) | `T` of `initialize`, `boundaries`, `sponges`, `reactor`; `boundaries.T0`; `physics.T_ref`, `T_mu_ref`; `les.combustion.T_unburnt`, `T_burnt`; `output.mixture.progress.T_unburnt`, `T_burnt`; `chemistry.T_frozen`; `radiation.T_ambient`; `particles.temperature`, `liquid.boiling_temperature`, `critical_temperature` |
| Temperature difference (K; no `degC`, `degF`) | `physics.sutherland_S` |
| Pressure (Pa) | `p` of `initialize`, `boundaries`, `sponges`, `reactor`, `probes.reference`, `output.reference`; `boundaries.p0`; `physics.p_ref`; `particles.liquid.boiling_pressure`, `critical_pressure` |
| Density (kg/m^3) | `physics.rho_ref`; `rho` of `initialize` (`analytical`), `dirichlet` boundaries, `probes.reference` and `output.reference`; `particles.density`, `liquid.density` |
| Velocity (m/s) | `u` of `initialize`, `boundaries`, `sponges`, `probes.reference`, `output.reference`; `probes.spectra.strouhal.velocity`; `initialize.turbulence.intensity`; `turbulence.convection_velocity`; `les.combustion.s_L`; `particles.velocity` |
| Velocity squared (m^2/s^2; J/kg) | `turbulence.reynolds_stress`; `particles.liquid.latent_heat` |
| Acceleration (m/s^2) | `source.gravity`; `particles.gravity` |
| Rate (1/s) | `sponges.strength`; `frame.angular_velocity` (rad/s) |
| Wavenumber (1/m) | `initialize.turbulence.k_max` |
| Dynamic viscosity (Pa s) | `physics.mu`; `particles.liquid.viscosity` |
| Specific heat (J/(kg K)) | `particles.specific_heat`, `liquid.specific_heat` |
| Thermal conductivity (W/(m K)) | `particles.liquid.conductivity` |
| Surface tension (N/m) | `particles.liquid.surface_tension` |
| Particles per parcel (plain number; per meter of depth in 2D) | `particles.weight` |
| Heat flux (W/m^2) | `boundaries.q` |
| Mass flux (kg/(m^2 s)) | `source.mass_flow`; `boundaries.mass_flux` |
| Mass flow (kg/s; per meter of depth in 2D, per radian in axisymmetric runs) | `boundaries.mdot` |
| Sources (per unit volume) | `source.rho` (kg/(m^3 s)), `rhou` (N/m^3), `rhoE` (W/m^3), and the same of `[[sources]]` with `rhoY` (kg/(m^3 s)); with `total = true` integrated rates (kg/s, N, W) |
| Concentration (plain numbers in kmol/m^3) | `chemistry.C_reg` |

Every other real-valued key (`cfl`, `gamma`, `Pr`, mole fractions, model
constants, tolerances, ...) is dimensionless. `statistics.phase.level` has the dimension of its
`variable` (`P`: pressure, `T`: temperature, `U_X`: velocity, ...), and `statistics.conditional.range` those of the variables of `on`.

## Checking an input

`mallard check input.toml` runs the whole setup of a run (mesh, partition,
boundaries, numerics, initial solution) without time stepping and without
writing any file, and reports on the run. It exits with status 1 if there is
an error. Under `mpirun -n N` it checks the run on N ranks.

Its options: [`mallard check`](guide/cli.md#mallard-check). The report, with an example: [Checking an input](guide/input_files.md#checking-an-input).

## Top-level keys

Keys outside every table, at the top of the input.

| Key | Description |
|---|---|
| `plugins` | Paths of [plugin](guide/plugins.md) libraries that add source, boundary, SGS model and output types to the input, relative to the working directory, e.g. `["build/libheat_blob.so"]`. Each is built against this install of Mallard, which checks it at load. Default: `[]` |

```toml
plugins = ["build/libheat_blob.so"]

[[sources]]
type = "heat_blob"  # a source type of the plugin; its other keys are the plugin's
rate = "2 MW/m^3"
center = [0.5, 0.5]
```

## `[check]`

What the [resolution report](guide/input_files.md#resolution) of `mallard check`
(and of the check every run records at its setup) is made of. Every key is optional.

| Key | Description |
|---|---|
| `regions` | Filled regions (names of `[regions]` or of the mesh's cell zones, or inline tables) the report also gives its values for, each on its own rows. Default: every cell zone of the mesh. Regions that move or are defined by the solution are errors |
| `statistics` | A file of an earlier run of the case on this mesh (a restart file, or a VTKHDF or XDMF snapshot of the whole mesh) whose `[statistics]` averages give the dissipation, instead of the initial state's or the forcing's: `nu <STRAIN_RATE^2>` (`2 nu <S_ij S_ij>`) from `MEAN_STRAIN_RATE` and `COV_STRAIN_RATE_STRAIN_RATE` (`fields = ["STRAIN_RATE"]`, `products = ["STRAIN_RATE*STRAIN_RATE"]`), else `nu <omega^2>` from `MEAN_ENSTROPHY`; its last snapshot. Default none |

```toml
[regions]
wake = {type = "box", center = [3, 0, 0.5], size = [4, 2, 1]}

[check]
regions = ["wake"]
statistics = "run1/restart_020000.restart"
```

## `[run]`

How long the run goes, its time step, and how the host drives it.

| Key | Description |
|---|---|
| `cfl` | CFL number in the usual unstructured convention ([Blazek](references.md#blazek-2015) eqs. 6.20-6.21; see [time step](numerics/overview.md)): on a uniform 2D grid of spacing h, `dt = cfl * h / (abs(u) + abs(v) + 2a)`. Measured stability limits for smooth flow are 1.26-1.6 with SSPRK3 and 1.39-1.8 with RK4, depending on reconstruction and cell type ([table](numerics/overview.md#time-step)): use at most 1.2 (SSPRK3) or 1.35 (RK4), and 1.0 with SSPRK3 as a robust default, shocks included (but 0.25 for the Noh problem's infinite-strength shock with `bound_preserving`); with `[chemistry]` the splitting error may call for less (detonations: about 0.35 with Strang splitting, 1.0 with `coupling = "simpler"`). Mallard 0.5 and earlier inputs give the same time step with half their `cfl`. Exactly one of `cfl` and `dt` is required, except that with a [numerics preset](guide/numerics.md#presets) (also the default `high_order`, which applies when the input sets neither `[numerics] preset` nor `[numerics.face_reconstruction]`) and neither of them the preset sets `cfl`. |
| `dt` | Fixed time step |
| `t_stop` | Stop at this simulation time (the last step is shortened to land on it). Default none: no simulated-time limit. At least one of `t_stop`, `n_steps` and `t_wall_stop` is required, and each given must be positive |
| `n_steps` | Stop after this many steps. Default none: no step limit |
| `t_wall_stop` | Stop after this many seconds of wall time. Default none: no wall-clock limit |
| `keep_last_good` | Keep a copy of the state at the start of each step (one copy of the conservatives, and partial densities, per step), so that a diverging run writes the last valid state; see [run control](guide/running.md) (default `true`) |
| `control_socket` | Serve `mallard ctl` on `mallard.sock` in the working directory (default `true`) |
| `control_file_interval` | Every this many steps, look for the files `STOP`, `CHECKPOINT` and `SET` in the working directory (default none: never; if given, positive; `--set control_file_interval=N` turns them on from the command line). A file found acts like `mallard ctl stop`, `checkpoint` or `set`: at the first step whose time-step reduction reads the request, within `step_queue` steps of the step the host had reached |
| `cuda_graphs` | CUDA builds (HIP and SYCL builds take their steps kernel by kernel): run each step (time-step reduction, halo exchanges, stages, the step's end) as one CUDA graph, so the host launches one graph per step instead of launching each kernel (default `true`). Results are the same bit for bit. Steps run kernel by kernel with halos exchanged with MPI (`[parallel] halo_exchange = "mpi"`, or builds without NCCL) or before CUDA 12.4; the run log says so. Turn it off to check kernels with `compute-sanitizer` ([details](guide/running.md#compute-sanitizer)) |
| `step_queue` | Steps the host enqueues ahead of the GPU (default 3, at most 64). Each step's time step, end and checks are decided on the device, so the host does not wait for a step before launching the next; snapshots and restarts are staged in pinned host memory and written from there; it stops the queue at the steps it acts on (outputs it writes itself, probes reading `[statistics]` confidence intervals, a moving region's probe outgrowing its staging, triggers that fire, requests, the end of the run, a divergence) and acts on that step's state. `1` waits for every step; `0` has the host take every step itself, kernel by kernel. Results and files are the same bit for bit with any value. More than one step ahead needs the CUDA graphs of CUDA 12.4 or later; CUDA runs without graphs, and HIP and SYCL builds (whose graphs have no conditional nodes), take one step at a time ([details](guide/parallel.md#threads-and-gpus)) |

At least one stop condition is required.

## `[mesh]`

The mesh: a mesh file, or one Mallard generates.

| Key | Description |
|---|---|
| `type` | `file` (the default), `cartesian` (quads), `cartesian_tri` (each quad split into two triangles along its bottom-left to top-right diagonal), `wedge` (quads over an 8 degree compression ramp starting at x = 0.5), or `annulus` (below) |
| `filename` | (`file`) Mallard HDF5 mesh (`.h5` or `.hdf5`, see below), ASCII Gmsh mesh (format 2.2 or 4.1), CGNS file (`.cgns`), ANSYS Fluent mesh or case file (`.msh`, `.cas`; ASCII or binary), or OpenFOAM polyMesh (a directory: the case, its `constant/polyMesh`, or anything between), of triangles and/or quadrilaterals (2D), or tetrahedra, pyramids, prisms and/or hexahedra (3D); see mesh files below |
| `Nx`, `Ny` | Number of quads in x and y (default 100) |
| `Lx`, `Ly` | Domain size; the domain is `[0, Lx] x [0, Ly]` (default 1) |
| `stretching` | (generated meshes) Clustering of the nodes toward both ends of each direction, `[beta_x, beta_y]` (`[beta_x, beta_y, beta_z]` in 3D), below (default uniform) |
| `curved_geometry` | `false` ignores high-order nodes and `[[mesh.curved]]`: straight-sided faces everywhere ([curved boundaries](#curved-boundaries-meshcurved)). Default `true` |
| `cell_order` | How each rank numbers its cells in memory: `auto` (default), which counts the cache lines that blocks of cells read, over the vertex layers the reconstruction reads around each cell (one; TENO of order p: (p - 1) / 2), in both orders and takes `hilbert` when it needs a tenth fewer, else `input`, then numbers the cells of structured blocks first; `hilbert` (along a Hilbert curve, owned cells and each halo layer separately) or `input` (the mesh's order). With several ranks, every order puts the owned cells within those vertex layers of another rank's cells after the other owned cells; see [cell numbering](guide/performance.md#cell-numbering). Results, restart and output files do not depend on it |

Generated meshes have boundary zones named `left`, `right`, `bottom` and `top`.

`stretching = [beta_x, beta_y]` (`[beta_x, beta_y, beta_z]` in 3D) clusters the
nodes of a generated mesh toward both ends of each direction with a nonzero
factor: node `j` of `N` lies at `L/2 (1 + tanh(beta (2j/N - 1)) / tanh(beta))`;
0 (the default) keeps the spacing uniform. For a channel between walls at
`y = 0` and `y = Ly`, `stretching = [0, 1.7, 0]` makes the cells next to the
walls about 8 times thinner than those at the center (with `Ny = 96`).

A generated mesh (except `wedge`) is made periodic by [`[[periodic]]`](#periodic)
entries pairing opposite sides, `["left", "right"]`, `["bottom", "top"]` and
`["back", "front"]` (3D), which take their translation from the mesh: the
zones are joined into interior faces and disappear as boundary zones. The
`periodic = ["x", "y"]` of `[mesh]` before 0.9.0 was removed in 0.10.0;
`mallard input upgrade` rewrites it.

`type = "annulus"` generates the annulus `r_inner <= r <= r_outer` about the
z axis, or its sector `0 <= theta <= angle`, of `Ntheta x Nr` quadrilaterals
with nodes on equispaced circles and rays (in 3D extruded over `0 <= z <= Lz`
into `Ntheta x Nr x Nz` hexahedra). Zones: `inner`, `outer`, for a sector
`start` (theta = 0) and `end` (theta = angle), and in 3D `back` and `front`.
`[[periodic]]` with `zones = ["start", "end"]` joins them through the rotation
by `angle` (rotational periodicity, below), and `["back", "front"]` (3D) by
the translation `Lz`.

| Key | Description |
|---|---|
| `r_inner`, `r_outer` | Radii (default 1 and 2) |
| `angle` | Sector angle in degrees, in (0, 360] (default 360, the full annulus) |
| `Ntheta`, `Nr` | Cells around and across (default 64 and 16) |
| `Nz`, `Lz` | (3D) Cells along and length of the axis (default 16 and 1) |

In the 3D build (`-DMallard_DIM=3`), generated meshes are boxes
`[0, Lx] x [0, Ly] x [0, Lz]` of `Nx x Ny x Nz` blocks (`Nz`, `Lz` default to
100 and 1), with the extra boundary zones `back` (z = 0) and `front` (z = Lz):

| `type` | Cells |
|---|---|
| `cartesian` | One hexahedron per block |
| `cartesian_tet` | Six tetrahedra per block (Kuhn subdivision along the block diagonal) |
| `cartesian_prism` | Two triangular prisms per block (split along the xy diagonal) |
| `cartesian_pyramid` | Six pyramids per block, with apexes at the block center |
| `cartesian_mixed` | Hexahedra, pyramids and prisms in successive thirds of x |

3D cell geometry is exact for warped (non-planar) quadrilateral faces: face
area vectors and centroids come from a triangle fan around the face's vertex
average, and cell volumes and centroids from the tetrahedra joining those
triangles to the cell's vertex average.

For Gmsh meshes, each physical curve (2D) or surface (3D) becomes a boundary
zone named after it (`physical_<tag>` if unnamed); boundary faces not in any
such group form the zone `unassigned`. Elements of other dimensions (points,
and curves in 3D) are ignored. Elements of order 2 and 3 are read by their
corners; high-order boundary elements (`line3`, `line4` in 2D; `triangle6`,
`triangle9`, `triangle10`, `quadrangle8`, `quadrangle9`, `quadrangle16` in 3D)
curve their faces (see curved boundaries below).

Every format and the transform below are illustrated in the user guide
([meshes](guide/meshes.md#other-mesh-formats)).

CGNS files (builds with `-DMallard_ENABLE_CGNS=ON`) are read from their one
base, whose cell dimension must match the build. Every zone must be
unstructured, with element sections of any of Mallard's cell types (`MIXED`
too, and higher orders by their corners); polyhedral `NGON_n`/`NFACE_n`
sections and structured zones are rejected. Several zones are joined into one
mesh where their `Abutting1to1` connectivities (vertex `PointList` and
`PointListDonor`, as Gmsh writes for partitioned meshes) identify their nodes.
Each boundary condition (`BC_t`, by element range or list, or by vertices)
becomes a boundary zone named after its family, or the family's
`FamilyName` (Gmsh writes physical names there), or else the condition
itself; boundary elements in no condition take their section's family or
name. High-order boundary elements (`BAR_3`, `BAR_4`, `TRI_6`, `TRI_9`,
`TRI_10`, `QUAD_8`, `QUAD_9`, `QUAD_16`) curve their faces like Gmsh's.

Fluent meshes (`.msh` files starting with `(`, and `.cas` files) are read in
ASCII or binary (single- or double-precision nodes). Every face zone other
than interior ones becomes a boundary zone named as its zone section (`39` or
`45`) names it (`zone_<id>` if none does); faces of such zones with cells on
both sides (internal walls, fans) are interior faces. Cells are rebuilt from
their faces and must be triangles or quadrilaterals (2D), or tetrahedra,
pyramids, prisms or hexahedra (3D); polygonal and polyhedral cells and
adapted meshes (cell and face trees) are rejected. Periodic face zones stay
boundary zones, to pair with `[[periodic]]`.

OpenFOAM meshes are read from `points`, `faces` (`faceList` or
`faceCompactList`), `owner`, `neighbour` and `boundary`, ASCII or binary
(32- or 64-bit labels and scalars); compressed (`.gz`) and decomposed
(`processor*`) meshes must be decompressed or reconstructed first. Each patch
becomes a boundary zone of its name (cyclic patches too, to pair with
`[[periodic]]`). Cells are rebuilt from their faces as for Fluent, except
that in 3D a cell of any other shape is read as a polyhedron (faces of any
number of nodes; one rank, first-order or MUSCL reconstruction and VTU output
so far: see [Polyhedral cells](guide/meshes.md#polyhedral-cells)). The 2D
build reads a mesh one cell thick in z between `empty` patches (as for 2D
OpenFOAM runs): each cell is its face at the lowest z, the other patches give
the boundary edges, and the empty patches disappear.

In a distributed run the ranks read a mesh file of any format together, each parsing its share,
so no rank holds the whole mesh, whatever the layout of ASCII files. Mallard's HDF5 mesh format (builds with `-DMallard_ENABLE_HDF5=ON`), of which each
rank reads only its share, needs no parsing, so large meshes used for many runs are best
converted to it; generated meshes are also produced per rank:

```sh
mallard mesh convert mesh.msh mesh.h5               # from Gmsh (or CGNS, Fluent, OpenFOAM)
mpirun -n 8 mallard mesh convert input.toml mesh.h5  # a generated mesh, written in parallel
```

The file holds global arrays, with global ids the row indices:
`/nodes/coordinates` (`n_nodes x dim`, float64), `/cells/offsets` and
`/cells/nodes` (CSR of node ids, uint64; the cell type follows from the node
count, Gmsh/VTK node order), `/boundary/offsets`, `/boundary/nodes` and
`/boundary/zone` (boundary faces and their zone index), the attribute
`/boundary/zone_names`, and the root attributes `format = "mallard-mesh"`,
`version = 1` and `dimension`. Meshes with cell zones also have `/cells/zone`
(uint32 per cell, `4294967295` for cells in no zone) and the attribute
`/cells/zone_names`. Meshes with high-order boundary faces also have
`/boundary/high_order/offsets` (per boundary face) and
`/boundary/high_order/coordinates` (all nodes of each high-order face, corners
first in Gmsh order; none for linear faces).

### `[mesh.transform]`

`[mesh.transform]` maps the nodes of a mesh file as it is read,
`x -> R (S x) + t`: scale first, then rotate about the origin, then translate.
Boundary zones, high-order nodes and cell types are unchanged; mirroring scales
(negative factors) are allowed. `[[periodic]]` translations, `[[mesh.curved]]`
surfaces, regions, probes and every other coordinate in the input refer to the
transformed mesh. `mallard mesh convert input.toml mesh.h5` writes the
transformed mesh.

| Key | Description |
|---|---|
| `scale` | A factor for every axis, the length of one unit of the mesh file (e.g. `0.001` or `"1 mm"` for a mesh in mm), or one per axis `[s_x, s_y]` (`[s_x, s_y, s_z]` in 3D); nonzero |
| `rotate` | 2D: angle in degrees, counterclockwise. 3D: `{axis = [a_x, a_y, a_z], angle = degrees}`, right-handed about the axis through the origin |
| `rotate.axis` | (3D) The axis of `rotate`, through the origin |
| `rotate.angle` | (3D) The angle of `rotate`, in degrees unless given a unit |
| `translate` | `[t_x, t_y]` (`[t_x, t_y, t_z]` in 3D) |

```toml
[mesh]
type = "file"
filename = "nozzle_mm.msh"

[mesh.transform]
scale = 0.001
rotate = {axis = [0, 0, 1], angle = 90}
translate = [0.0, 0.0, 0.05]
```

### Curved boundaries (`[[mesh.curved]]`)

Boundary faces follow the true curved geometry where the mesh file has
high-order boundary elements, or where `[[mesh.curved]]` projects a zone onto
the surface of a [region](#regions) (any mesh: generated, linear Gmsh, HDF5).
Curved faces get
quadrature points on the curve or surface with their own normals and
Jacobians, and the cells touching them their exact volumes, centroids and
TENO moments; in 3D the faces sharing an edge with a curved face (side faces
of prism layers, symmetry planes meeting the wall) are blended from their
edges. This brings orders 3 to 6 to their design accuracy at curved walls
(guide: [curved boundaries](guide/meshes.md#curved-boundaries)), also in
[axisymmetric runs](#axisymmetric-flows).

| Key | Description |
|---|---|
| `zone` | Boundary zone to curve |
| `type` | The surface (2D: curve) the zone lies on: a filled [region](#regions) with `filled = false` (its whole boundary), `{type = "boundary", of = ...}` of one, or in 2D a `circle` or `ellipse`. A filled region without `filled = false` is an error. Before 0.9.0: `shape` (where `"sphere"` and `"cylinder"` meant their surfaces), removed in 0.10.0; `mallard input upgrade` rewrites it |
| `center`, `radius`, ... | The region's own keys and transforms beside `zone` (no `edge`) |

```toml
[[mesh.curved]]
zone = "cylinder"
type = "circle"
center = [0.0, 0.0]
radius = 0.5
```

`circle` (and `disk` with `filled = false`) in 2D, and `sphere` and
`cylinder` with `filled = false`, without `length` or `inner_radius` (3D),
without transforms, are projected radially, in closed
form; every other surface by closest-point iterations on the region's
function. A point of a straight face is projected onto the surface, minus the
linear interpolant of its corners' own offsets, so faces still meet at the
mesh nodes; zone nodes farther than 5% of an edge length from the surface,
or where it has no gradient, are an error. Curved boundaries are not yet
supported with `physics.axisymmetric`.

## `[[periodic]]`

Pairs two boundary zones of any mesh (the sides of a generated mesh, Gmsh
physical curves or surfaces, zones of an HDF5 mesh) into a periodic seam, serially and in distributed
runs: zone B must be zone A translated, or rotated about an axis, node by node
(to 1e-6 of the zones' shortest edge), as Gmsh's `Periodic` constraint
produces. The faces of both zones become interior faces and take no
`[[boundaries]]` entry. A node with no match is reported with its coordinates.
Each zone joins at most one pair, and as for generated meshes, each periodic
direction needs at least 3 cells.

| Key | Description |
|---|---|
| `zones` | `[A, B]`: the zone names |
| `translation` | `[t_x, t_y]` (`[t_x, t_y, t_z]` in 3D) with B = A + translation. Optional for opposite sides of a generated mesh (`left`/`right`, `bottom`/`top`, `back`/`front`), which are the box length apart; checked against the mesh if set |
| `angle` | Instead of `translation`: B is A rotated by `angle` degrees (right-handed about `axis`; counterclockwise in 2D). Optional for the `start` and `end` of a generated `annulus` (its `angle`); checked if set |
| `center` | With `angle`: a point of the axis, `[x, y]` (`[x, y, z]` in 3D); default the origin |
| `axis` | With `angle`, 3D only: the axis direction (default `[0, 0, 1]`) |

Across a rotational pair, velocity, momentum, gradients and the
reconstruction's geometry turn with the rotation; densities, pressure,
temperature, species and other scalars carry over unchanged. A mesh takes at
most one distinct rotation (pairs with the same angle, center and axis share
it, e.g. a sector side split into several zones) and, in 3D, translations
along its axis only (an annular sector periodic in z); 2D rotational meshes
take no translation. The sector must not reach the axis. Rotational
periodicity is not supported with `physics.axisymmetric`; transmissive
boundary images and characteristic boundaries' transverse terms do not reach
across the rotation (they treat the seam as the boundary's edge). See
`docs/design/periodic.md`.

```toml
# A 30 degree sector of an annular combustor about the z axis
[[periodic]]
zones = ["side_a", "side_b"]
angle = 30.0
center = [0.0, 0.0, 0.0]
axis = [0.0, 0.0, 1.0]
```

```toml
[mesh]
type = "file"
filename = "box.msh"

[[periodic]]
zones = ["left", "right"]
translation = [1.0, 0.0]
```

```toml
# A generated channel, periodic in x and z: the mesh gives the translations
[mesh]
type = "cartesian"
Lx = 6.283185307179586
Ly = 2.0
Lz = 3.141592653589793

[[periodic]]
zones = ["left", "right"]

[[periodic]]
zones = ["back", "front"]
```

## `[physics]`

| Key | Description |
|---|---|
| `type` | `euler` (default) or `navier_stokes` |
| `gamma` | Ratio of specific heats |
| `p_ref`, `T_ref`, `rho_ref` | A reference state, which sets the gas constant `R = p_ref / (rho_ref T_ref)` |
| `units` | `SI` (default) or `nondimensional`: the units the case's numbers are in, which the terminal output states and labels its numbers with (nondimensional: none, `-` in a units row). A gas mixture is always `SI` ([Units](guide/input_files.md#units)) |
| `mu` | (`navier_stokes`) Dynamic viscosity, or its value at `T_mu_ref` for Sutherland's law or the power law |
| `Pr` | (`navier_stokes`) Prandtl number, default 0.72 |
| `viscosity_model` | (`navier_stokes`) `constant` (default), `sutherland` or `power_law` (`mu (T / T_mu_ref)^viscosity_exponent`) |
| `T_mu_ref`, `sutherland_S` | (`sutherland`) Reference temperature (default 273.15) and Sutherland temperature (default 110.4) |
| `T_mu_ref`, `viscosity_exponent` | (`power_law`) Reference temperature and exponent, both required |
| `gas` | `perfect` (default): a calorically perfect gas set by the keys above; `mixture`: a thermally perfect mixture of the species of a mechanism (no `gamma`, `p_ref`, `T_ref`, `rho_ref`); `flamelet`: tabulated chemistry from a flamelet table, transporting the mixture fraction `Z` and progress variable `C` ([Tabulated chemistry](guide/flamelet.md); no `gamma`, `p_ref`, `T_ref`, `rho_ref`, `mechanism`, `transport`) |
| `table` | (`flamelet`) The flamelet table, of model `fpv` (non-premixed flamelets) or `fpi` (premixed flames) in [Mallard's format](design/table_format.md) with `saghafian2015` thermodynamics (written by [chemtab](https://github.com/MatthewBonanni/chemtab)), its path relative to the directory the run starts in; needs a build with HDF5. Looked up in the table's precision (float64 or float32); a table of other than unity-Lewis `transport` (`mixture-averaged`, `multicomponent`) warns `W-TABLE-TRANSPORT`, and any other `transport` is an error |
| `variance` | (`flamelet`, with `[les]` only) Closure of the subgrid variance of `Z` in the table lookups: `algebraic` (default without `[les.combustion]`), `min(C_Z Delta^2 |grad Z|^2, Z (1 - Z))` (Pierce & Moin 1998) with the LES filter width; `transported`: `Z2 - Z^2` of the transported second moment `Z2` (output `Y_Z2`), with the sink `2 rho D |grad Z|^2 + C_chi rho (D + D_t) Zvar / Delta^2`; `none`: zero variance, the table's `SZ = 0` slice (default, and the only choice, with `[les.combustion]`: the thickened flame is resolved); see [LES of flamelets](guide/flamelet.md#les) |
| `C_Z` | (`flamelet`, `variance = "algebraic"`) The constant of the algebraic variance, non-negative, default 0.1 |
| `C_chi` | (`flamelet`, `variance = "transported"`) The constant of the subgrid dissipation rate `chi_sgs = C_chi (D + D_t) Zvar / Delta^2`, positive, default 2 |
| `mechanism` | (`mixture`) A [Cantera YAML](https://cantera.org/stable/yaml/index.html) file, e.g. `mechanisms/h2o2.yaml` (see `mechanisms/README.md`); Chemkin files convert with Cantera's `ck2yaml` |
| `phase` | (`mixture`) Phase of the file to use; default the first |
| `transport` | (`mixture`, `navier_stokes`) `mixture_averaged` (default: Wilke viscosity, Mathur conductivity, mixture-averaged diffusion coefficients), `unity_lewis` (diffusion coefficients `lambda / (rho cp)`) or `constant_lewis` (`lambda / (rho cp Le_k)`), as Cantera's models, from the species' transport data in the file |
| `lewis` | (`constant_lewis`) Lewis numbers by species, e.g. `lewis = { H2 = 0.3, H = 0.18 }`; others 1 |
| `soret` | (`mixture_averaged`) `true` adds thermal diffusion (the Soret effect) with Cantera's mixture-averaged thermal diffusion coefficients, as Cantera's `soret_enabled` (default `false`); output `DT_<species>` |
| `axisymmetric` | (2D) `true` for flows symmetric about the x axis without swirl (default `false`); see below |

Gas mixtures (`gas = "mixture"`) react when the input has a `[chemistry]`
table; every Riemann solver and face reconstruction works (`RHLL` for strong
shocks prone to the carbuncle, e.g. blunt-body detonations). With `type = "navier_stokes"` they are viscous, heat
conducting and diffusing: species diffuse along mole-fraction gradients with a
correction velocity (so the diffusive mass fluxes sum to zero) and carry their
enthalpy, and the time step includes the largest of `4/3 mu / rho`,
`lambda / (rho cv)` and the species' diffusion coefficients. Walls are no-slip
and non-catalytic: no species crosses them, so their species, Soret and
enthalpy diffusion fluxes vanish. `wall_adiabatic` conducts no heat,
`wall_heat_flux` the given `q`, and `wall_isothermal` `lambda dT/dn` from the
boundary cell to the wall temperature `T`, with the mean of the cell's
conductivity and that at `T` (and the cell's composition). Species thermodynamics are NASA-7, NASA-9 or constant-cp
polynomials from the file, evaluated in double precision in every build. Each
species is transported (`rho Y_k`) with mass-flux upwinding, so mass fractions
stay in [0, 1] and sum to one; all mass fractions share one stencil and one
limiter per cell (MUSCL), or the stencils TENO chose for the contact field
(TENO, which reconstructs the flow in primitive variables for mixtures and
also flags cells by jumps of the molar mass). The scheme is conservative: at contacts between gases of different
`cp / cv` (e.g. cold hydrogen and hot air) the pressure is perturbed at the
percent level on coarse meshes; `double_flux` (in `[numerics]`) removes that.

### Axisymmetric flows

With `axisymmetric = true` the 2D mesh is the meridian half-plane of a body
of revolution: x is the axial coordinate and y the radius, so every node needs
`y >= 0`. Boundary faces on the axis (`y = 0`) must be `symmetry`; nothing
crosses them. The solver integrates over each cell's solid of revolution:
cell values are r-weighted averages (analytical initial conditions are
averaged that way), and fluxes, sources, forces (`[[forces]]`), `[integrals]`
and conserved totals are per radian of the revolved domain (multiply forces by
`2 pi` for the force on the 3D body; only the axial component is meaningful).
`u` is `[u_x, u_r]`. Every reconstruction, Riemann solver, viscous and
mixture model, chemistry and MPI work as in planar runs, and so do
[curved boundaries](#curved-boundaries-meshcurved), revolved with the cells next to
them; meshes cannot be periodic in y. Guide:
[axisymmetric flows](guide/physics.md#axisymmetric-flows).

## `[les]`

Large-eddy simulation with an explicit subgrid-scale (SGS) model
(`navier_stokes` only, single gases, mixtures and the flamelet gas, planar
runs). The model's eddy viscosity `mu_t = rho nu_t` is added to the molecular
viscosity, with `cp mu_t / Pr_t` added to the conductivity and `mu_t / Sc_t` to
every species' diffusivity (mixtures: in the mixture-averaged form, so the
diffusive fluxes still sum to zero; the flamelet gas: `mu_t / Sc_t` to `Z` and
`C` and `mu_t / Pr_t` to the conduction of enthalpy, with the subgrid variance
of `Z` in its lookups, [guide](guide/flamelet.md#les)). Wall faces keep the molecular fluxes. The
eddy viscosity of each cell comes from its least-squares velocity gradient
`g_ij = du_i/dx_j`, with the filter width `Delta` of the cell
(`filter_width`); the time step includes it. Design, choices and validation:
the [LES guide](guide/les.md) ([design notes](design/les.md)).

| Key | Description |
|---|---|
| `model` | `sigma` (default in 3D), `wale` (default in 2D), `vreman` or `smagorinsky`; see below. Or an SGS model of a [plugin](guide/plugins.md#sgs-models) the input loads (`plugins`), whose keys are in this table too |
| `C` | Model constant; defaults 1.35 (Sigma), 0.5 (WALE), 0.07 (Vreman's `c`), 0.17 (Smagorinsky), 1 (a plugin's model) |
| `Pr_t` | Turbulent Prandtl number, default 0.9 |
| `Sc_t` | (`gas = "mixture"`, `"flamelet"`, or particles with `subgrid_dispersion`) Turbulent Schmidt number, default 0.9 |
| `filter_width` | `scotti` (default in 3D): `V^(1/3) f(a_1, a_2)`, Scotti, Meneveau & Lilly's correction for anisotropic cells, `f = cosh(sqrt(4/27 ((ln a_1)^2 - ln a_1 ln a_2 + (ln a_2)^2)))` of the ratios `a_1 = h_1 / h_3`, `a_2 = h_2 / h_3` of the cell's extents (`V` over the eigenvalues of its projected-area tensor `1/2 sum_f A_f A_f^T / |A_f|`; 1.2 for an aspect ratio of 5, 1.4 for 10; 1 on cubes and regular cells); `volume` (the 2D default): `Delta = V^(1/d)`. For the eddy viscosity and the flamelet gas's subgrid variance only (`[les.combustion]` keeps `V^(1/3)`). Channel at `Re_tau = 395` and 590: `Re_tau` within 0.7% and 1.6% of MKM with `scotti`, 2.6% and 4.1% with `volume` |
| `gradients` | The models' velocity gradients: `least_squares` (the least-squares gradients on the face neighbors, as the viscous fluxes'), or `reconstruction` (`TENO` only): in the cells TENO finds smooth (`TENO_SIGMA` below `troubled_threshold`), the gradient at the centroid of the central polynomial, which the reconstruction computes with it; troubled cells keep the least-squares gradients. Decaying isotropic turbulence with TENO5 and HLLC at $32^3$: spectral error 0.091 / 0.094 against 0.112 / 0.113 with `least_squares` at $32^3$, but 0.120 / 0.156 against 0.117 / 0.140 at $64^3$: experimental, for under-resolved meshes. With `[numerics] viscous_gradients = "reconstruction"` the models always take `reconstruction` (wall fits in wall cells, also for the dynamic procedure and the thickened flame's vorticity), and `least_squares` is an error. See the [LES guide](guide/les.md#gradients-of-the-reconstruction). Default `least_squares`, `reconstruction` with `viscous_gradients = "reconstruction"` |
| `dynamic` | `true`: the constant from the global dynamic procedure (Germano et al. 1991; Lilly 1992), once per step from the state: `C^2 = <L^d : M> / <M : M>` (Vreman's `c` without the square) summed over the domain, `L = (rho u u)^ - (rho u)^ (rho u)^ / rho^`, `M = 2 ((rho Delta^2 D(g) S^d)^ - rho^ Delta_hat^2 D(g^) S^d(g^))`, with `^` the volume-weighted average over a cell and its vertex neighbors, of width `Delta_hat^2 = Delta^2 + 12 / d tr(cov)` from the covariance of the neighbors' centroids (`3 Delta` on uniform hexahedra), and filtered gradients for the gradients of the filtered field. Clipped at zero; `C` is the value until the first step. The sums are exact (fixed point), so the constant is independent of the rank count. `integrals.csv` gets the column `LES_C`. Default `false` |

| `model` | `nu_t` | Zero for |
|---|---|---|
| `sigma` (Nicoud et al. 2011) | `(C Delta)^2 s3 (s1 - s2)(s2 - s3) / s1^2`, `s1 >= s2 >= s3` the singular values of `g` | pure shear, solid rotation, two-dimensional flows (so not allowed in 2D builds), isotropic and axisymmetric expansion; `~ y^3` at walls |
| `wale` (Nicoud & Ducros 1999) | `(C Delta)^2 (Sd:Sd)^(3/2) / ((S:S)^(5/2) + (Sd:Sd)^(5/4))`, `Sd` the traceless symmetric part of `g^2` | pure shear, isotropic expansion; `~ y^3` at walls |
| `vreman` (Vreman 2004) | `c Delta^2 sqrt(B / (g:g))`, `B` the second invariant of `g g^T` | pure shear |
| `smagorinsky` (Smagorinsky 1963) | `(C Delta)^2 sqrt(2 S:S)` | solid rotation (no wall damping: for comparisons only) |

`MU_T` (output variable) is the eddy viscosity. `[integrals] budget = true`
measures how much of the kinetic-energy dissipation comes from the model and
how much from the scheme.

### `[les.combustion]`

Turbulence-chemistry interaction of reacting LES (a viscous mixture with
`[chemistry]`, or the flamelet gas: [thickened flamelets](guide/flamelet.md#thickened-flames)) by the dynamically thickened flame model (TFLES; Colin et al.
2000, Légier et al. 2002): where a flame is, its species diffusivities and
conductivity are multiplied by `E F` and its reaction rates by `E / F`, which
keeps the laminar flame speed and thickens the flame by $F$ so that it spans
`n_res` cells; the efficiency $E$ restores the flame-surface wrinkling of the
subgrid scales at the filter width $F\delta_L$: by default $E = F^\beta$
(Charlette, Meneveau & Veynante 2002) with $\beta$ from the dynamic procedure
of Wang, Boileau & Veynante (2011), which compares the resolved flame surface
$\lvert\nabla c\rvert$ before and after a test filter (global, exact sums; written to the
integrals file as `TF_BETA`).

$$
F = 1 + \left(\max\left(1, \frac{n_\mathrm{res}\Delta}{\delta_L}\right) - 1\right)\Omega, \qquad
\Omega = \min\left(1, \frac{c(1 - c)}{0.0475}\right), \qquad
c = \frac{T - T_\mathrm{unburnt}}{T_\mathrm{burnt} - T_\mathrm{unburnt}},
$$

with the flame sensor $\Omega$ of the progress variable $c$, so $\Omega = 1$ across
the whole flame ($0.05 \le c \le 0.95$) and 0 in fresh and burnt gas, where the
molecular and SGS transport are unchanged. In the flame the SGS heat and
species fluxes are multiplied by $1 - \Omega$. The rates are scaled by
integrating each cell's Strang reactor over $E/F$ times the half step (exact
for the autonomous constant-volume reactor). $F$, $E$ and $\Omega$ are computed once per step from the state, and written as
`TF_F`, `TF_E`, `TF_OMEGA`. Guide: [thickened flames](guide/les.md#thickened-flames-lescombustion).

| Key | Description |
|---|---|
| `model` | `tfles` (required) |
| `sensor` | `progress` (the default and only sensor with `gas = "flamelet"`): the sensor $\Omega$ above of the table's normalized progress variable, $c = \Lambda$ (`C_NORM`), with `delta_L` and `s_L`; the table is looked up at zero subgrid variance ([guide](guide/flamelet.md#thickened-flames)). `temperature` (default with mixtures): the sensor $\Omega$ above, with `delta_L`, `s_L`, `T_unburnt`, `T_burnt`. `reaction`: for non-premixed and partially premixed flames, the consumption rate of `sensor_species` over the largest rate `omega_max(Z)` of the premixed flame of the cell's Bilger mixture fraction $Z$, ramped from 0 at 1% to 1 at 5% of it, zeroed where the flame is not premixed (Takeno's flame index of `sensor_species` and the oxidizer stream's most abundant species with O and without C or H is not positive), filtered by two passes of the volume average over the cell and its vertex neighbors and doubled (clipped at 1); $F$ and $E$ take `s_L(Z)` and `delta_L(Z)`; 0 (no thickening) where $Z$ is outside the table (the flammability limits). [Guide](guide/les.md#non-premixed-and-partially-premixed-flames) |
| `delta_L` | `temperature` and `progress` only: laminar thermal thickness `(T_b - T_u) / max dT/dx` of the flame (m), e.g. from Cantera; with `progress` and an `fpi` table holding `DELTA_L`, unset means its thinnest flame, else required |
| `s_L` | `temperature` and `progress` only: laminar flame speed (m/s); with `progress` and an `fpi` table holding `SL`, unset means its fastest flame, else required |
| `T_unburnt`, `T_burnt` | `temperature` only: temperatures of the fresh and burnt gas (K) |
| `flame_table` | `reaction` only, required: CSV file of premixed flames against the mixture fraction, columns `Z` (increasing), `s_L` (m/s), `delta_L` (m), `omega_max` (kg/m^3/s, the largest consumption rate of `sensor_species`); other columns are ignored. Linear in `Z`. Built by `tools/setup/flame_table.py` |
| `fuel`, `oxidizer` | `reaction` only, required: the streams of the mixture fraction, as in [`[output.mixture]`](#outputmixture): a composition or the name of a `[[boundaries]]` entry of uniform composition; those the table was built with |
| `sensor_species` | `reaction` only: the species of `omega_max` and of the flame index; default the fuel stream's most abundant species with C or H |
| `efficiency_max` | Cap of the efficiency: $E \le$ `efficiency_max` (at least 1); default none |
| `n_res` | Cells across the thickened flame, default 5 |
| `efficiency` | `dynamic` (default with `sensor = "temperature"` and `"progress"`; not available with `reaction`): `E = F^beta`, `beta` in [0, 1] from the dynamic procedure, no constant; turbulent flame speed within 8% of two DNS at `Delta = 0.4-1.6 delta_L`. `charlette` (default with `sensor = "reaction"`): Charlette's efficiency function of a subgrid velocity `u'` (the default until #294; doubles the flame speed at `Delta = 1.6 delta_L`). `none`: `E = 1`. Comparison in the [design notes](design/les.md), section 8.3 |
| `beta` | `charlette` only: exponent of the efficiency, default 0.5 |
| `subgrid_velocity` | `charlette` only: the `u'` of the efficiency: `colin` (default), `u' = 2 Delta^3 abs(lap(curl u))`; or `eddy_viscosity`, `u' = C_u nu_t / Delta` from the SGS model. Colin's operator overpredicts `u'` 5-8 times on meshes with `Delta >= 0.4 delta_L` and the flame speed by 2x at `Delta = 1.6 delta_L` |
| `C_u` | `charlette` only: constant of `subgrid_velocity = "eddy_viscosity"`, default 28 (a priori from a DNS at `Delta = 0.8 delta_L`; 22-39 over `Delta = 0.4-1.6 delta_L`) |

**Experimental: `model = "pasr"`**, the partially stirred reactor (Sabelnikov &
Fureby 2013) for non-premixed and partially premixed flames: no thickening;
each cell's rates are those of its filtered state times the reacting fraction
$\kappa = \tau_c/(\tau_c + \tau_\mathrm{mix})$, with the chemical time
$\tau_c = \rho c_p T/\lvert q\rvert$ of the cell's heat release rate $q$ and the mixing time
$\tau_\mathrm{mix} = C_\mathrm{mix}\Delta^2/(\nu + \nu_t)$ of molecular and SGS diffusion
across the cell, so $\kappa \to 1$ where the mesh resolves the mixing and the heat
release tends to $\rho c_p T/\tau_\mathrm{mix}$ where the chemistry is fast. Applied as the per-cell
chemistry time scale of TFLES (exact for the Strang reactor), once per step.
Key `C_mix` (default 1); output `PASR_KAPPA`. Against a DNS of an H2/N2-air
diffusion flame in decaying turbulence (heat release over 0.2-0.4 ms): -11%
at `Delta = 0.27 mm` (quasi-laminar +17%), but -50% and a near-extinguished
flame at 0.53 mm (quasi-laminar +41%). It corrects the right way at moderate
filter widths and overcorrects on coarse meshes; not validated beyond this case.

## `[initialize]`

| Key | Description |
|---|---|
| `type` | `constant` (default), `analytical`, `restart`, or `remap` (a restart file of another mesh). `mallard -i input.toml --restart FILE` replaces the whole table by `type = "restart"`, `file = FILE`, so one input serves both the first run and its continuations; `--restart latest` takes the newest complete restart file the run wrote, or keeps the table if there is none ([resuming](guide/initialization.md#resuming-from-the-newest-restart)) |
| `u` | `constant`: `[u_x, u_y]`; `analytical`: one expression in `x`, `y`, `z` per component |
| `rho`, `p`, `T` | `constant`: `p` and `T`; `analytical`: exactly two of the three, as expressions in `x`, `y`, `z` |
| `X` or `Y` | (mixtures) Mole or mass fractions by species, e.g. `X = { H2 = 2.0, O2 = 1.0, AR = 7.0 }`; normalized, unlisted species are zero. `analytical`: expressions (or numbers) per listed species |
| `balance` | (mixtures, `analytical`) Species taking `1 - sum` of the listed fractions; without it the listed fractions are normalized |
| `Z`, `C` | (`flamelet`) Mixture fraction in [0, 1] and progress variable within the table's range at `Z`, both default 0; numbers (`constant`) or expressions (`analytical`); `C = "burnt"` takes the table's burnt value at `Z`. No `X`, `Y` or `balance` |
| `n_subdivisions` | (`analytical`, and any state with regions or turbulence) Resolution of the cell averages. 2D: each cell's triangles are split into `n_subdivisions`² sub-triangles (default 4). 3D: each of the cell's tetrahedra is split into `n_subdivisions`³ sub-tetrahedra, each with a 14-point degree-5 rule (default 1) |
| `file` | (`restart`) Restart file to resume from. Restart files list their variables by name (format version 2, 3 when they also hold the weights of `[statistics]` averages or the snapshot counts of `time_interval` writers, 4 when they also hold the state of characteristic boundary faces, 5 when compressed, or 6 when they also hold averaged `[statistics.spectra]`) and are read by name; files of version 1 (Mallard 0.3 and earlier) are still read, and files of a newer version are rejected ([compatibility](guide/output.md#formats-and-compatibility)) |

Expressions, e.g. `"x < 0.5 ? 1.0 : 0.125"`: [Expressions](guide/expressions.md).
They read `x`, `y`, `z` and the variables of `[[initialize.data]]`, and are
integrated over each cell on the device.

### `[[initialize.regions]]`

States layered over the base state of any `type` inside regions, by
priority: see [Initialization: regions](guide/initialization.md#regions).

| Key | Description |
|---|---|
| `region` | The [region](#regions) (required), with an optional smooth `edge` |
| `u`, `rho`, `p`, `T` | Values inside: numbers, quantities with units, or expressions. At most two of `rho`, `p`, `T`; one alone keeps the pressure below (else its temperature). Unset keys keep the state below |
| `X` or `Y`, `balance` | (mixtures) The composition inside, as in `[initialize]`; unset keeps the composition below |
| `Z`, `C` | (`gas = "flamelet"`) Mixture fraction and progress variable inside, as in `[initialize]`; unset keeps those below |
| `priority` | Integer: higher priorities go on top, equal ones in the order listed (default 0) |
| `cells` | `volume_fraction` (default): cell averages, cut cells mixing by volume; `center`: cells whose centroid is inside take the region's state whole |
| `turbulence` | Synthetic turbulence added to the velocity inside, a table as [`[initialize.turbulence]`](#initializeturbulence): on the region's `u` if given, else on the velocity below |
| `name` | Name in the terminal output; without it, the entry's place, e.g. `initialize.regions[0]` |

Cut cells are subdivided and their finest pieces cut along the surface:
exact for flat surfaces, second order for curved ones. Cells no region
reaches keep a restart's or remap's values bit for bit.

### `[[initialize.data]]`

Tables and point clouds from CSV files, read by the expressions of
`[initialize]` and its regions as the variables `<name>_<column>`: see
[Initialization: tabulated data](guide/initialization.md#tabulated-data-and-point-clouds).

| Key | Description |
|---|---|
| `name` | Prefix of the variables (required) |
| `file` | CSV file: a header of column names, rows of numbers, `#` comments (required) |
| `type` | `table` (default): on a grid of 1-3 coordinates, interpolated, end values outside; `points`: scattered, by nearest points |
| `coordinates` | Names of the coordinate columns (default: the file's metadata, else the first column for tables, `x`, `y` (`z`) for points) |
| `columns` | Names of the value columns to read (default: every column but the coordinates) |
| `at` | One expression of `x`, `y`, `z` per coordinate, where a point reads the data (default: the file's metadata, else the coordinates, if named `x`, `y`, `z`) |
| `region` | Instead of `at`, one coordinate: the signed distance to this [region](#regions) |
| `interpolation` | (tables) `linear` (default) or `cubic` (4-point Lagrange per axis) |
| `neighbors` | (points) Nearest points weighted by inverse distance squared, 1 to 16 (default 1: the nearest) |
| `units` | Units of columns, e.g. `{x = "mm"}` (default: the file's metadata, else SI) |
| `scale` | Rescale the data to these scales: `length`, `velocity`, `density`, `temperature`, e.g. `{length = 0.02, velocity = 15}`; each column by its dimension (velocities by the velocity ratio, Reynolds stresses by its square, pressures as `rho U^2`), so every column needs a unit (`"1"` if dimensionless). Default none |
| `reference` | With `scale`: the scales of the data, e.g. `{length = 0.01, velocity = 30}` (default: the file's metadata) |

A file's metadata is a comment line `# mallard-profile {...}` above or under its
header, a JSON object of `coordinates`, `at`, `units` (an object of columns
and units), `reference` (an object of scales, numbers in SI or quantities
such as `"10 mm"`), `source` and `transforms` (a list of strings): defaults
of the entry's keys and a record of where the data come from;
`mallard post average --homogeneous` writes it under the header of its
profiles. See
[profile files](guide/boundary_conditions.md#profile-files-metadata-and-rescaling).

### `[initialize.turbulence]`

A divergence-free random velocity of a prescribed energy spectrum E(k),
added to the base state of any `type`; the same table, as `turbulence = {...}`
in a `[[initialize.regions]]` entry, adds it inside a region: see
[Initialization: synthetic turbulence](guide/initialization.md#synthetic-turbulence).

| Key | Description |
|---|---|
| `spectrum` | `von_karman_pao` (default), `passot_pouquet`, or `table` (a CSV `file`) |
| `intensity` | u', the rms of one velocity component: the field's kinetic energy is (d / 2) u'^2 in d dimensions (required for the models; for `table`, default 0: the table's own values) |
| `length_scale` | (models) The integral length scale L = C ∫E/k dk / ∫E dk, C = 3π/4 in 3D and 2 in 2D (required) |
| `kolmogorov_scale` | (`von_karman_pao`) η of the dissipation range exp(-2 (k η)^2) (default 0: none) |
| `file` | (`table`) CSV file of columns `k` (1/m) and `E` (m^3/s^2), k increasing; E is linear between rows and zero outside |
| `seed` | Integer seed of the modes' wavevectors, directions and phases (default 1) |
| `modes_per_shell` | Fourier modes per wavenumber shell, at most (default 32) |
| `k_max` | Largest wavenumber (default π / Δ, Δ the mean cell size: (bounding-box volume / cells)^(1/d)) |
| `period` | Size of the periodic box the modes fit, per direction (default: the mesh's bounding box) |

### `type = "remap"`

Starts from a restart file of another mesh (resolution, cell type, partition
or rank count), remapped conservatively and to high order: see
[Initialization: remap from another mesh](guide/initialization.md#remap-from-another-mesh)
and [docs/design/remap.md](design/remap.md).

| Key | Description |
|---|---|
| `file` | Restart file of the source run |
| `[initialize.mesh]` | The source run's `[mesh]` table (a generated mesh or a mesh file) |
| `[[initialize.periodic]]` | The source mesh's periodic zone pairs, as `[[periodic]]` (default: the run's `[[periodic]]`) |
| `degree` | Degree of the source cells' least-squares polynomials, 0 to 5 (default 2) |
| `limiter` | `bounds` (default): each polynomial stays within the averages of its cell and vertex neighbors (one factor for the density and the species); `none` keeps the full order, for smooth fields |

## `[[boundaries]]`

Every boundary face must be assigned exactly once (a fully periodic mesh has
none, and needs no `[[boundaries]]`). Each entry has a `name`, the boundary
zone, and a `type`, below. A zone can be split between several entries with
`where = "<expression in x, y, z>"`, which selects the zone's faces whose
centers satisfy the expression. Each type requires its keys and rejects the
keys of other types and options it does not take, with an error naming the
type that takes them; which options each type takes is the guide's
[support matrix](guide/boundary_conditions.md#support-matrix). Guide:
[boundary conditions](guide/boundary_conditions.md), one section per type.

| `type` | Description | Keys |
|---|---|---|
| `wall_adiabatic` | Wall (no-slip for `navier_stokes`, slip for `euler`) with zero heat flux | `u` (wall velocity, optional: a vector, or a speed with `direction`), `wall_model` or `transpiration` (optional, below) |
| `wall_isothermal` | Wall at temperature `T` | `T`, `u`, `wall_model` or `transpiration` (optional, as `wall_adiabatic`) |
| `wall_heat_flux` | Wall with heat flux `q` [W/m^2] into the fluid | `q`, `u`, `wall_model` or `transpiration` (optional, as `wall_adiabatic`) |
| `inlet_state` | The full inflow state: exact for supersonic inflow; for subsonic inflow it also fixes `p` and reflects acoustic waves, unless `nscbc` | `u` (a vector, or a speed along `direction`, default the inward normal), `p`, `T`; `X` or `Y` for mixtures (numbers or expressions, with an optional `balance` species as in `[initialize]`), `Z` and `C` with `gas = "flamelet"` (numbers or expressions; `C = "burnt"` for the table's burnt value at `Z`); options `nscbc` (below), `turbulence` (below) and, with `nscbc`, `precursor` or `recycling` (below; no `u`) |
| `inlet_stagnation` | Subsonic inflow at stagnation pressure `p0` and temperature `T0`, for nozzles, ducts and intakes where the mass flow is part of the solution: the outgoing Riemann invariant of the interior sets the speed, and the state lies on the isentrope through (`T0`, `p0`) with `h(T) + |u|^2 / 2 = h(T0)`, with the mixture's own `h(T)` and `s(T, p)` for thermally perfect gases. An interior above `p0` sees the stagnation state at rest; supersonic inflow keeps the interior speed. See [docs/design/inlets.md](design/inlets.md) | `p0`, `T0`, `direction` (flow direction: numbers or expressions of `x`, `y`, `z`, `t`, into the domain at every face and time; default the inward normal of each face), `X` or `Y` for mixtures, `Z` and `C` with `gas = "flamelet"` (as `inlet_state`); option `nscbc` (below) |
| `inlet_mass_flow` | Subsonic inflow at a given mass flux and temperature: the outgoing acoustic wave of the interior sets the pressure, the density follows, and the face flux is the physical flux of that state, so the mass entering is exactly the target whatever the inlet density | `T`; `mass_flux` (`rho u` into the domain [kg/(m^2 s)]: a number or expression, or a vector `m`, which flows along `m / |m|` with `m . n_in` at each face) or `mdot` (the total over the entry's faces [kg/s; per unit depth in 2D, per radian in axisymmetric runs]: a number or an expression of `t`, non-negative) with an optional `profile` (expression of `x`, `y`, `z`, `t`, non-negative, default uniform) shaping it along the inlet, rescaled to `mdot` at every stage; `direction` (numbers or expressions of `x`, `y`, `z`, `t`, into the domain at every face and time; default the inward normal of each face; not with a `mass_flux` vector); `X` or `Y` for mixtures, `Z` and `C` with `gas = "flamelet"` (as `inlet_state`); option `nscbc` (below) |
| `outlet_pressure` | Outlet: imposes `p` on subsonic faces, keeping the interior temperature and velocity; supersonic faces take the interior state | `p`; options `average` (`true`: on subsonic faces, shift the local pressure so that its area average over the boundary equals `p`, preserving the transverse profile, for mixed subsonic/supersonic outflow; with `nscbc`, relax toward `p` by the area-averaged pressure; `p` then may depend on `t` only; default `false`; not with mixtures), `nscbc` (below, with `convective`), and `backflow` (below) |
| `outlet_mass_flow` | Outlet at a given mass flux: on subsonic faces the outgoing acoustic wave of the interior sets the pressure at which the interior's entropy, composition and tangential velocity carry it, and the face flux is the physical flux of that state, so the mass leaving is exactly the target; supersonic faces take the interior state | `mass_flux` (`rho u` out of the domain [kg/(m^2 s)], a non-negative number or expression) or `mdot` (the total over the entry's faces, as `inlet_mass_flow`) with an optional `profile` (as `inlet_mass_flow`) |
| `outlet_extrapolation` | Transmissive: the exterior state is the solution translated from inside the domain | |
| `farfield` | Characteristic far field for a free stream: the outgoing Riemann invariant comes from the interior, the incoming one from the free stream, so waves leave and the boundary works for inflow, outflow and tangential flow alike; with gas mixtures each invariant is its own side's gas's, and the face's pressure and normal velocity are where they meet | `u` (a vector), `p`, `T` (free stream; `T` and `p` may vary along it); `X` or `Y` for mixtures, one composition (`Z` and `C` with `gas = "flamelet"`) |
| `symmetry` | Slip wall / symmetry plane | |
| `dirichlet` | Exterior state from expressions in `x`, `y`, `z`, `t`, evaluated at face centers at every stage (single gases) | `rho`, `u` (one expression per component), `p` |

Each type reads only its own keys; `mallard list keys input.toml` lists those
of the case's types, and the key catalog says which types take each key
(`when`).

| Key | Description |
|---|---|
| `name` | The boundary zone of the mesh the entry applies to (required) |
| `type` | The condition, one of the types above or a boundary type of a [plugin](guide/plugins.md#boundary-conditions) the input loads (`plugins`), whose keys are the plugin's (required) |
| `where` | An expression of `x`, `y`, `z`: the entry takes the faces of the zone whose centers satisfy it, so that several entries share a zone. Not of `t`, the local coordinates or the data |
| `u` | Velocity [m/s]: the inflow (`inlet_state`), free-stream (`farfield`), exterior (`dirichlet`) or wall velocity, a vector or (walls, `inlet_state`) a speed along `direction` |
| `p` | Pressure [Pa]: of the inflow (`inlet_state`), free stream (`farfield`), exterior (`dirichlet`), or imposed at an outlet (`outlet_pressure`) |
| `T` | Temperature [K]: of the inflow (`inlet_state`, `inlet_mass_flow`), free stream (`farfield`) or wall (`wall_isothermal`) |
| `rho` | (`dirichlet`) Exterior density [kg/m^3] |
| `q` | (`wall_heat_flux`) Heat flux into the fluid [W/m^2] |
| `p0`, `T0` | (`inlet_stagnation`) Stagnation pressure [Pa] and temperature [K] |
| `mass_flux` | (`inlet_mass_flow`) `rho u` into the domain [kg/(m^2 s)], or a vector that also gives the flow's direction; (`outlet_mass_flow`) `rho u` out of the domain, a number; not with `mdot` |
| `mdot` | (`inlet_mass_flow`, `outlet_mass_flow`) Total mass flow through the entry's faces, in or out [kg/s; per unit depth in 2D, per radian in axisymmetric runs], a number or an expression of `t`; not with `mass_flux` |
| `profile` | (`inlet_mass_flow`, `outlet_mass_flow`, with `mdot`) Shape of the mass flux along the boundary, an expression of `x`, `y`, `z`, `t`, non-negative, rescaled to `mdot` at every stage (default uniform) |
| `direction` | Flow direction of inlets, or direction of a wall's speed `u`: `N_DIM` numbers or expressions, normalized at each face (default the inward normal; not with a vector `u` or `mass_flux`) |
| `frame` | (walls, `inlet_state` and `farfield`, with [`[frame]`](#frame)) The frame of `u`: `relative` (default, the rotating frame) or `absolute`, the laboratory frame (a wall with no `u` is then at rest in the laboratory); not with `nscbc` |
| `X` or `Y` | (inlets, mixtures) Mole or mass fractions of the inflow by species, numbers or expressions, as in [`[initialize]`](#initialize) |
| `balance` | (inlets, mixtures) Species taking `1 - sum` of the listed fractions |
| `Z`, `C` | (inlets, `gas = "flamelet"`) Mixture fraction and progress variable of the inflow; `C = "burnt"` takes the table's burnt value at `Z` |
| `average` | (`outlet_pressure`) `true`: shift the pressure of subsonic faces so that its area average over the boundary is `p`, which may then depend on `t` only; with `nscbc`, each face's incoming wave relaxes by the area-averaged pressure's difference from `p` instead of its own (default `false`; not with mixtures) |
| `convective` | (`outlet_pressure` with `nscbc`) A table: the incoming acoustic wave is convected out at `speed` instead of taking the transverse terms ([below](#convective-outflow-convective)) |
| `backflow` | (`outlet_pressure`) A table: flow that re-enters comes in along the inward normal from a reservoir at the back pressure and the stagnation temperature `T`, with the composition `X` or `Y` (gas mixtures) ([below](#re-entering-flow-backflow)) |

Types renamed in 0.9.0 and removed in 0.10.0 (`mallard input upgrade` rewrites
them): `upt` is `inlet_state`, `p_out` `outlet_pressure`,
`p_out_average` `outlet_pressure` with `average = true`, `extrapolation`
`outlet_extrapolation`, and `nscbc_inlet` / `nscbc_outlet` `inlet_state` /
`outlet_pressure` with an `nscbc` table holding their `L`, `sigma`, `beta`,
`sigma_T` and `sigma_t`.

Not supported yet, each an error naming both, and planned in
[#565](https://github.com/MatthewBonanni/mallard/issues/565): `nscbc` on
walls; `turbulence` on `inlet_stagnation` and `inlet_mass_flow`.
`precursor` or `recycling` without `nscbc` is an error too, as is `recycling` with a gas mixture. A wall speed
without `direction` is an error too: gas crossing a wall is `transpiration`'s.

### Values

Every number of a condition may be a number, a quantity with a unit
(`"300 K"`, a quantity, not an expression) or an expression of `x`, `y`,
`z`, `t`, the [local coordinates](#local-coordinates) and the
[data](#boundariesdata) in SI units: `u`, `p`, `T` of `inlet_state` and `farfield`, `p0`
and `T0`, `mass_flux` and `T` of `inlet_mass_flow`, the wall velocity, `T`
of `wall_isothermal`, `q` of `wall_heat_flux`, `p` of `outlet_pressure`,
`mass_flux` of `outlet_mass_flow`, and for mixtures the inflow composition. They are evaluated at each face center,
so each face gets a condition of its own, and those of `t` at every
Runge-Kutta stage time, as `dirichlet`'s: pulsed or acoustically forced
inlets converge at the time integrator's order (with `nscbc` at first
order, since its boundary point advances once per step). Inputs that do not
depend on `t`, these and `dirichlet` states alike, are evaluated once and
cost nothing per stage; those that do are evaluated on the device at the
stage time, inside the step's CUDA graph.
A number of `t` that leaves its range (`p`, `T`, `p0`, `T0`, a wall `T` not
positive, `mass_flux` negative, a `mass_flux` vector or an inlet `direction` out of the domain) stops
the run at the next progress check with the face, time and value. Guide:
[values](guide/boundary_conditions.md#values-numbers-expressions-and-vectors).

A vector (`u` of `inlet_state`, walls and `farfield`; `mass_flux`) is either
`N_DIM` components (each a number or an expression), or one number or
expression, a magnitude along `direction` (normalized; default the inward
normal of each face). A vector together with `direction` is an error; a wall
speed needs its `direction`, and `farfield` takes a vector only. With
[`[frame]`](#frame), `frame = "absolute"` on a wall, `inlet_state` (without
`nscbc`) or `farfield` gives its `u` in the laboratory frame, converted at
each face to the relative `u - Omega x r`; a wall with `frame = "absolute"`
and no `u` is at rest in the laboratory. The default, `"relative"`, gives
`u` relative to the frame. `direction`
(also the flow direction of `inlet_stagnation` and `inlet_mass_flow`) is
`N_DIM` numbers or expressions of `x`, `y`, `z`, `t`, normalized at each
face; at inlets it must point into the domain at every face and time.

### Local coordinates

Expressions of an entry also read its faces' local coordinates: `u` and `v`
(3D), from 0 to 1 across the patch the entry's faces form (four-sided, a
ring or a disk; in 2D `u` along the boundary), and `n`, the distance to the
nearest wall face over its largest value on the boundary. Each has a twin in
meters measured along the boundary: `u_m`, `v_m`, `n_m`. On rings and disks
`r`, `r_m` are other names for `v`, `v_m` and `theta` is `2 * pi * u`.
They are computed once at setup from all of the entry's faces, the same on
every rank count. `where`, `mdot` and an `average` outlet `p` do not read
them. A local variable of the same name (`var u := ...`) hides a coordinate
in its expression. `walls`, `corners`, `origin` and `toward` are errors on an
entry that reads no coordinate they set. Guide:
[local coordinates](guide/boundary_conditions.md#local-coordinates).

| Key | Default | Meaning |
|---|---|---|
| `corners` | found from the patch's outline, where it turns by more than 30 degrees | 3D: the four corners of the patch [m], where `(u, v)` is (0, 0), (1, 0), (1, 1) and (0, 1), each moved to the nearest node of the outline; `[]` for a patch without corners (a disk) |
| `origin` | from the coordinate axes ([guide](guide/boundary_conditions.md#local-coordinates)) | A point [m] where `u` starts: `(u, v)` is (0, 0) at the corner of a four-sided patch nearest to it, `u` is 0 at the face of a ring or a disk nearest to it, or at the end of a 2D boundary nearest to it, at any distance; a point as near to two of them (within 1% of the patch's size) is an error. Not with four `corners` |
| `toward` | from the coordinate axes | 3D, with `origin`: a point [m] `u` grows toward: along the side to the corner next to the origin's that is nearest to it, or around a ring or a disk the way that reaches it sooner |
| `walls` | the faces of every `wall_adiabatic`, `wall_isothermal` and `wall_heat_flux` entry | Zones `n` and `n_m` measure the distance from, of any type (a non-empty list) |

### `[[boundaries.data]]`

Tables and point clouds from CSV files in the format of
[`[[initialize.data]]`](#initializedata), read once at each face of the
`[[boundaries]]` entry they follow and given to its expressions as the
variables `<name>_<column>` (at most 16 value columns per entry). They are
not read by `where`, `mdot` or an `average` outlet `p`; data no expression
reads are an error. The run log shows the range of each coordinate and
variable at the faces and the faces outside a table. Guide:
[profiles from data](guide/boundary_conditions.md#profiles-from-data).

| Key | Description |
|---|---|
| `name` | Prefix of the variables (required) |
| `file` | CSV file: a header of column names, rows of numbers, `#` comments (required) |
| `type` | `table` (default): on a grid of 1-3 coordinates, interpolated, end values outside; `points`: scattered, by nearest points |
| `coordinates` | Names of the coordinate columns (default: the file's metadata, else the first column for tables, `x`, `y` (`z`) for points) |
| `columns` | Names of the value columns to read (default: every column but the coordinates) |
| `at` | One expression of `x`, `y`, `z` and the [local coordinates](#local-coordinates) per coordinate, not of `t` (default: the file's metadata, else the coordinates, if named `x`, `y`, `z` (or `X`, `Y`, `Z`) or like a local coordinate) |
| `interpolation` | (tables) `linear` (default) or `cubic` (4-point Lagrange per axis) |
| `neighbors` | (points) Nearest points weighted by inverse distance squared, 1 to 16 (default 1: the nearest) |
| `units` | Units of columns, e.g. `{y = "mm"}` (default: the file's metadata, else SI) |
| `scale` | Rescale the data to these scales, as in [`[[initialize.data]]`](#initializedata) (default none) |
| `reference` | With `scale`: the scales of the data (default: the file's metadata) |
| `outside` | (tables) Faces beyond a coordinate column's range: `hold` (default), the column's end values; `error`, an input error saying how many |

### Characteristic boundaries (`nscbc`)

An `nscbc` table on `outlet_pressure`, `inlet_state`, `inlet_stagnation` or
`inlet_mass_flow` makes it a partially non-reflecting Navier–Stokes
characteristic boundary (Poinsot & Lele): outgoing waves leave, and each
face's incoming acoustic wave relaxes toward the target at the rate
`K = sigma c (1 - M^2) / L`: the pressure `p` (`outlet_pressure`), the
normal velocity `u` (`inlet_state`), the stagnation pressure `p0`
(`inlet_stagnation`) or the mass flux (`inlet_mass_flow`). Waves of
frequency `omega` reflect by `1 / sqrt(1 + (2 omega / K)^2)`. `inlet_state`
imposes the temperature and tangential velocity (or relaxes them with
`sigma_T`, `sigma_t`) and the composition; supersonic inflow imposes `u`,
`p`, `T`. `inlet_stagnation` and `inlet_mass_flow` impose their
`direction`, their composition and the temperature (`T`, or the one of `T0`
at the inflow speed), for subsonic inflow. With turbulence, an inlet's `u`
is of `x`, `y`, `z` only.

| Key | Description |
|---|---|
| `L` | A length of the domain (required) |
| `sigma` | Relaxation coefficient (default 0.25; 0 is perfectly non-reflecting but lets the mean drift, large values approach a fixed pressure or velocity) |
| `beta` | The weight of the transverse terms in the incoming wave, 0 to 1: default the local Mach number at outlets, as Lodato et al. (1 is Poinsot & Lele's original condition, 0 drops them), and 0 at inlets, whose velocity they would hold off its target ([design](design/nscbc.md#transverse-terms-at-inlets)). Faces next to walls and other boundaries, and faces with reversed flow, have none, which keeps eddies that reverse the flow at the outlet from driving it unstable |
| `sigma_T`, `sigma_t` | `inlet_state` only: relax the temperature and tangential velocity at these rates instead of imposing them |

```toml
[[boundaries]]
name = "right"
type = "outlet_pressure"
p = 101325.0
nscbc = { L = 0.1, sigma = 0.25 }
```

Characteristic conditions change only the exterior state of the convective
flux; viscous terms treat them like `outlet_extrapolation` (image faces, or
zero normal derivatives: the outflow conditions of Poinsot & Lele). MUSCL
boundary cells leave out their ghosts across them, so that waves leave
intact. Each face keeps its pressure and normal velocity between steps, and
restart files carry them, so a restarted run reproduces an uninterrupted one
bitwise, also on a different number of ranks (restart files older than
version 4 start them afresh from the solution). Guide:
[`nscbc`](guide/boundary_conditions.md#nscbc-characteristic-boundaries).

### Convective outflow (`convective`)

A `convective` table on an `outlet_pressure` with `nscbc` convects each
face's incoming acoustic wave `p - rho c u_n` out of the domain at `speed`
(`dw/dt + speed dw/dn = -K (p - p_target)`, the normal derivative from the
boundary cell) instead of relaxing it with the transverse terms, so that
eddies crossing the outlet at that speed leave with their pressure.
`nscbc`'s `L` and `sigma` still set `K`; `beta` does not apply.

| Key | Description |
|---|---|
| `speed` | Speed [m/s] at which structures cross the outlet, positive (required) |

```toml
[[boundaries]]
name = "right"
type = "outlet_pressure"
p = 101325.0
nscbc = { L = 0.1 }
convective = { speed = 10.0 }
```

Guide: [`convective`](guide/boundary_conditions.md#convective-convective-outflow).

### Re-entering flow (`backflow`)

A `backflow` table on `outlet_pressure` sets the flow that re-enters through
it, where the interior flows into the domain: it comes in along the inward
normal from a reservoir at rest at the back pressure `p` (with `average`, the
face's shifted pressure) and the stagnation temperature `T`, at the speed at
which its pressure meets the interior's outgoing acoustic wave; with `nscbc`,
the incoming acoustic wave sets pressure and normal velocity, and the flow
re-enters at the stagnation temperature `T` along the normal. Faces where the
flow leaves are unchanged. With gas mixtures the flow that re-enters has the
composition `X` or `Y`, and species fluxes take it where a face's mass flux
enters and the interior's where it leaves.

| Key | Description |
|---|---|
| `T` | Stagnation temperature [K] of the flow that re-enters (required) |
| `X`, `Y` | (gas mixtures) Composition of the flow that re-enters: a table of mole (`X`) or mass (`Y`) fractions by species, normalized; one of them is required with species mixtures; constants only. Flamelet gases take `Z` and `C` instead, as at inlets (default 0) |
| `balance` | Not taken here: the flow that re-enters has one composition, given in full by `X` or `Y` |

```toml
[[boundaries]]
name = "right"
type = "outlet_pressure"
p = 101325.0
backflow = { T = 300.0 }
```

Guide: [`backflow`](guide/boundary_conditions.md#backflow-re-entering-flow).

### Wall models (`wall_model`)

A wall (`navier_stokes`, single gas, not axisymmetric) with a `wall_model`
table (each wall its own, with its own model and parameters) takes its shear stress and heat flux from a wall model fed by the LES
state at an exchange point a height `h` above each wall face, along its
normal (wall-modeled LES; Kawai & Larsson's exchange point, which avoids the
log-layer mismatch of the first cell). The state there is the containing
cell's value plus its gradient times the offset, on any cell type; the rest
of the LES sees a slip wall. Results do not depend on the number of ranks
(the halo deepens until every exchange point's cell is local) and restarts
are exact. `[[forces]]` of a modeled zone report the modeled stress and add
a column `Q`, the heat flux into the fluid. See
[docs/design/wall_model.md](design/wall_model.md).

| Key | Description |
|---|---|
| `model` | `gfm` (default): Griffin, Fu & Moin's (2023) inverse velocity transformation with the generalized Reynolds analogy, for isothermal and adiabatic walls; `equilibrium`: the equilibrium ODE model (thin-layer momentum and energy with a damped mixing length), for every wall type |
| `exchange_distance` or `exchange_cells` | `h`, absolute or in heights of the wall cell (twice its centroid's distance to the face); typically `h >= 3` cells and `h <= 0.1-0.3` of the boundary-layer thickness |
| `edge_distance` | (`gfm`) Height of the boundary-layer edge, where the edge velocity and temperature of the Reynolds analogy are sampled: a channel's half-height, an estimate of `delta` |
| `kappa`, `A_plus`, `Pr_t`, `s` | Model constants: 0.41, 17, 0.9 (`equilibrium`), Reynolds analogy factor 1.14 (`gfm`) |

```toml
[[boundaries]]
name = "bottom"
type = "wall_isothermal"
T = 1.0
wall_model = { model = "gfm", exchange_distance = 0.3, edge_distance = 1.0 }
```

### Blowing and suction (`transpiration`)

A `transpiration` table on a wall lets gas cross it at a given mass flux,
positive into the domain (blowing) and negative out of it (suction), as on a
porous or perforated wall. The face flux is the physical flux of the state a
mass-flow inlet (blowing: the gas blown in, along the inward normal and moving
with the wall along it) or outlet (suction: the gas next to the wall) settles
at against the interior's outgoing acoustic wave, so the mass crossing each
face is exactly the target. The viscous terms take the wall's velocity along
the wall and the crossing gas's normal velocity; `T` or `q` of the wall type
still set the heat conducted at the wall. With gas mixtures the blown gas has
the composition `X` or `Y`, carried in by the mass flux alone (no species
diffuse through the wall), and suction draws out the interior's.

| Key | Description |
|---|---|
| `mass_flux` or `mdot` | Mass flux [kg/(m^2 s)] or its total over the entry's faces [kg/s; per unit depth in 2D], positive to blow gas in, negative to draw it out; numbers (one required) |
| `T` | Temperature [K] of the gas blown in (required when blowing; not with suction) |
| `X`, `Y` | (gas mixtures, blowing) Composition of the gas blown in, constants as `backflow`'s; flamelet gases take `Z` and `C` |
| `balance` | Not taken here: the gas blown in has one composition, given in full by `X` or `Y` |

Not with `wall_model`, whose models assume that no gas crosses the wall.

```toml
[[boundaries]]
name = "plate"
type = "wall_isothermal"
T = 300.0
transpiration = { mass_flux = 0.5, T = 300.0 }
```

Guide: [`transpiration`](guide/boundary_conditions.md#transpiration-blowing-and-suction).

### Synthetic turbulence (`[boundaries.turbulence]`)

An `inlet_state` with a `turbulence` table adds synthetic turbulence to its
velocity: the digital filter of Klein, Sadiki & Janicka (Gaussian
correlations of the given integral lengths across the inlet and, by Taylor's
hypothesis, in time), scaled to the given Reynolds stress by its Cholesky
factor (Lund, Wu & Squires). With `nscbc` it is the target velocity: the
tangential fluctuations are imposed, the normal one enters through the face's
incoming acoustic wave, which follows the target's change without reflecting
outgoing waves. Without `nscbc` each face imposes `p`, `T` (and the
composition) with the velocity of that instant, as `inlet_state` does. The field depends only on
the time, the seed and the inlet, so runs are bitwise the same on any number
of ranks and across restarts. The inlet must be planar and normal to a
coordinate axis; a periodic direction across it makes the field periodic. See
the [guide](guide/boundary_conditions.md#synthetic-turbulence-turbulence).

| Key | Description |
|---|---|
| `reynolds_stress` | `[R_xx, R_yy, R_zz, R_xy, R_xz, R_yz]` (2D: `[R_xx, R_yy, R_xy]`), numbers or expressions in `x`, `y`, `z` (not `t`, even when `u` depends on `t`), positive semidefinite |
| `profile` | Instead of `u` and `reynolds_stress`: the statistics of a precursor run, the columns `MEAN_U_X`, `MEAN_U_Y`(, `MEAN_U_Z`) and `COV_U_X_U_X`, ... (missing off-diagonal covariances are zero) of the entry's [`[[boundaries.data]]`](#boundariesdata) of this name, read at the faces in any coordinates; or a CSV file of plane averages as `mallard post average --homogeneous` writes them, read as such an entry with its defaults (the coordinates and units of its metadata, which `post average` writes; else its first column the coordinate: `x`, `y`, `z`, `X`, `Y`, `Z` or a local coordinate such as `n_m`; linear) |
| `length_scale` | Integral length scales: a number, `[L_x, L_y, L_z]` (along each direction, for all components), or one such list per velocity component (not with `solenoidal`). The one along the inlet normal sets the integral time scale `L / U_c`. With `solenoidal`, those of the potential: the longitudinal integral scale of each velocity component along its own direction |
| `convection_velocity` | `U_c` of Taylor's hypothesis (default the area-averaged mean inflow speed); with a `u` of `t`, that of `t = 0`, so set it when the mean starts at rest or varies widely |
| `seed` | Random seed, a non-negative integer (default 1); inlets also differ by their position in `[[boundaries]]` |
| `zero_net_flux` | `true` (default) removes the area mean of the normal fluctuation over the inlet at every instant, which would otherwise drive a plane acoustic wave; it also removes about `4 L_y L_z / A` of the normal Reynolds stress for an inlet of area `A` |
| `points_per_length` | Resolution of the generator's grid on the inlet: points per smallest integral length (default 6, at least 2) |
| `solenoidal` | `true`: the fluctuations are the curl of a filtered vector potential (a stream function in 2D), with the streamwise derivative from Taylor's hypothesis, so they are divergence-free and enter the flow in full instead of shedding their dilatational part as pressure next to the inlet (half the energy of isotropic turbulence in 2D, a third in 3D). Exactly divergence-free for a uniform isotropic `reynolds_stress` and one `length_scale`; otherwise Lund's rescaling leaves a divergence of the order of the anisotropy. Default `false` |

```toml
[[boundaries]]
name = "inlet"
type = "inlet_state"
u = [1.0, 0.0, 0.0]
p = 17.857
T = 1.0
nscbc = { L = 6.0 }

[boundaries.turbulence]
reynolds_stress = [0.01, 0.01, 0.01, 0.0, 0.0, 0.0]
length_scale = 0.25
```

### Precursor inflow (`[boundaries.precursor]`)

An `inlet_state` with `nscbc` and a `precursor` table takes its target velocity
from the planes a precursor run wrote with a `[[probes]]` entry of
`type = "plane"` and `format = "planes"`: loaded at setup, interpolated
bilinearly to the faces and linearly in time at every stage, and looped over
when the run outlasts them. The inlet takes no `u`. The planes are normal to
an axis and evenly spaced in time; `rotate` turns them onto an inlet that is
not. `fields` adds the temperature or density. Runs are bitwise
the same on any number of ranks and across restarts. See the
[guide](guide/boundary_conditions.md#precursor-inflow-precursor).

| Key | Description |
|---|---|
| `planes` | The directory of the plane files: the plane probe's `file` (required) |
| `start_time` | The precursor's time at the run's `t = 0`; the planes before it are not read. Default: the first plane's time |
| `blend_time` | When the run outlasts the record: the overlap over which its end fades into its start, keeping the variance of the fluctuations; 0 jumps. Default: the plane spacing (at most half the record) |
| `mean_scale` | Factor on the record's time mean at each point (default 1) |
| `fluctuation_scale` | Factor on the fluctuations about that mean (default 1) |
| `translate` | A face at `x` reads the planes at `x - translate` (default zero) |
| `rotate` | Turns the planes onto an inlet normal to no axis: the planes' point `q` lands at `R (q - pivot) + pivot + translate` and their velocity turns by `R`. 2D: an angle in degrees, counterclockwise; 3D: `{axis = [x, y, z], angle = degrees}` or `{axes = [[...], [...], [...]]}` |
| `pivot` | The center of `rotate` (default zero) |
| `fields` | What the planes set: `"U"` (the velocity, always) and `"T"` (target temperature) or `"RHO"` (target density, as the temperature `p / (R rho)` at the inlet's `p`): the record's mean plus `fluctuation_scale` times its fluctuation; single gases only. Default `["U"]` |

```toml
[[boundaries]]
name = "inlet"
type = "inlet_state"
p = 17.857
T = 1.0
nscbc = { L = 12.566 }

[boundaries.precursor]
planes = "../precursor/planes"
start_time = 40.0
```

### Recycling inflow (`[boundaries.recycling]`)

An `inlet_state` with `nscbc` and a `recycling` table takes its target velocity
from the cells `distance` into the domain along the inward normal of its faces,
at every stage, from the stage's state. With `thickness` the inlet is a
boundary layer on one wall, and the plane's mean and fluctuations are rescaled
to that thickness (Lund, Wu & Squires 1998). The inlet takes no `u`, is planar
and normal to an axis, and with `thickness` its faces form rows of equal wall
distance. Single gases only. Runs are bitwise the same on any number of ranks
and across restarts. See the
[guide](guide/boundary_conditions.md#recycling-inflow-recycling).

| Key | Description |
|---|---|
| `distance` | From the inlet to the recycling plane, along the inward normal (required) |
| `thickness` | The boundary layer's thickness (99%) at the inlet: rescales the plane's velocity to it. Default: none, the plane's velocity as it is |

## `[[sponges]]`

Optional sponge layers, each adding `-strength (U - U_ref)` to the conservative variables (and species partial densities) per unit volume, with `U_ref` the conservatives of a reference state. Several sponges add up. The explicit source caps the time step at `1 / max strength`.

| Key | Description |
|---|---|
| `strength` | Damping rate (1/s): a number or an expression in `x`, `y`, `z`, zero outside the layer, e.g. `"x > 4 ? 20 * ((x - 4) / 1)^2 : 0"` (a gradual ramp reflects less than a step) |
| `region` | Default none (everywhere `strength` is nonzero). A [region](#regions), or the name of one in [`[regions]`](#named-regions-regions): `strength` is multiplied by each cell's volume fraction of it, so its `edge` ramps the layer up smoothly. It must fill space (a volume; an area in 2D) |
| `u`, `p`, `T` | Reference state: numbers or expressions in `x`, `y`, `z` (`u` has one per component) |
| `X` or `Y`, `balance` | (mixtures) Reference composition, numbers or expressions as in `[initialize]` |

Strength and reference are evaluated once at cell centroids.

```toml
# 50 1/s beyond x = 0.95, ramped up from x = 0.9 to 1.0
[[sponges]]
strength = 50.0
region = {type = "half_space", point = [0.95, 0.0], normal = [-1.0, 0.0], edge = 0.1}
u = [10.0, 0.0]
p = 101325.0
T = 300.0
```

## `[numerics]`

The discretization: reconstruction, Riemann solver, convective flux and time integrator.

| Key | Description |
|---|---|
| `preset` | `high_order` (TENO-E 5), `second_order` (MUSCL), `first_order`, `les` (second order) or `reacting` (second order): a validated combination of `face_reconstruction` (`type` and its `order` or `limiter`), `riemann_solver`, `convective_flux`, `time_integrator` and `[run] cfl`, each used only where the input does not set that key (a reconstruction option only when the reconstruction type is the preset's; `cfl` only when `[run]` sets neither `cfl` nor `dt`). What each chooses and why: [Numerics: presets](guide/numerics.md#presets). `robust` and `accurate`, their names before 0.10, were removed in 0.11.0; `mallard input upgrade` rewrites them to `second_order` and `high_order`. Default: `high_order` when the input has no `[numerics.face_reconstruction]` table; none (the defaults below) when it has one |
| `riemann_solver` | `Rusanov`, `HLL`, `HLLC` (default), `Roe`, or `RHLL` (rotated hybrid HLL-Roe, carbuncle-free except at shocks at rest on cell faces; see [numerics](numerics/overview.md#stationary-shocks-on-cell-faces)) |
| `time_integrator` | `FE`, `SSPRK3` (default), `RK4`, `SSPRK54` (five-stage fourth-order SSP, low storage), `CK45` (Carpenter-Kennedy five-stage fourth-order, 2N storage) or `RDPK3Sp35` (five-stage third order with an embedded error estimate, for `[numerics.error_control]`). See [time integrators](numerics/overview.md#time-integrators) for their stability limits and cost |
| `positivity_limiter` | Limit the convective face fluxes so that every forward-Euler stage keeps each cell's density and pressure positive ([Hu, Adams & Shu 2013](references.md#hu-adams-shu-2013)): each face's flux is blended toward the local Lax-Friedrichs flux of the cell averages just enough, and faces that need no limiting keep their flux bit for bit. Any reconstruction, Riemann solver and `convective_flux`. Explicit `true` needs `time_integrator` = `FE`, `SSPRK3` or `SSPRK54` and `[run] cfl` at most 0.5 (an input error otherwise); planar single-gas runs only for now (mixtures: [#1672](https://github.com/MatthewBonanni/mallard/issues/1672); axisymmetric: [#1673](https://github.com/MatthewBonanni/mallard/issues/1673)). See [Numerics: positivity limiter](guide/numerics.md#positivity-limiter). Left out, it is on with TENO's `bound_preserving` in planar single-gas runs, and off otherwise |
| `check_nan` | Check every conservative and partial density for non-finite values right after each step, so a diverging step writes no output (one more reduction per step). Without it the run still stops at the next step, through the time-step reduction; see [run control](guide/running.md). Default `false` |
| `double_flux` | (gas mixtures) `true` for the double-flux scheme: each cell's energy is updated with its own `cp / cv` and energy offset frozen over the time step on both sides of its faces, and reset to the true equation of state after the step, so pressure and velocity stay exactly uniform across contacts between different gases. Energy is then not exactly conserved (about 0.2% over a multicomponent shock tube). Default `false` |
| `low_mach_cutoff` | Low-Mach correction of the convective flux: the velocity jump across each interior face is scaled by `z = min(1, max(M_L, M_R, low_mach_cutoff))` before the Riemann solver, so that upwind dissipation scales with the flow speed rather than the sound speed. Default 0.1; 1 disables it. See [`numerics/overview.md`](numerics/overview.md) |
| `convective_flux` | `riemann` (default): the Riemann solver at every face; `hybrid`: the kinetic-energy-preserving central flux of Kuya, Totani & Kawai (2018) on the same reconstructed states, blended into the Riemann solver where a shock sensor fires, `F = F_KEEP + phi (F_Riemann - F_KEEP)`. For large-eddy simulation: the central flux adds no dissipation, so the SGS model does the work (see `[integrals] budget`). `phi` is the larger of the face's two cells': 1 where the Ducros sensor restricted to compressions, `(div u)^2 / ((div u)^2 + |omega|^2 + eps)` with `div u < 0` and `eps = (dilatation_scale c / h)^2`, exceeds `sensor_threshold`, else `upwind_floor`; with TENO, `div u` and `omega` come from the central polynomials in the cells it finds smooth (least squares in troubled cells). Boundary faces other than walls and symmetry planes use the Riemann solver. With `central = "reconstructed"`, the other faces of their cells take the central part on the cells' values, since the one-sided gradients there make MUSCL's states add energy ([design](design/les.md#negative-numerical-dissipation-at-open-boundaries-278)). Species stay upwinded with the blended mass flux. Contacts and expansions are central: on Sod's problem the density error is about 1.8 times the Riemann solver's, with a 0.1% overshoot at the contact |
| `viscous_gradients` | (`navier_stokes`) Face gradients of the viscous stress and heat flux: `least_squares` (default; the mean of the two cells' least-squares gradients, second order) or `reconstruction` (`TENO` of order 4 or more, no flamelet gases or curved faces; the viscous time-step limit is 2.05 times as strict): on faces between cells TENO finds smooth, the gradients of the two cells' central polynomials at each face quadrature point, averaged, plus the jump of their values over the distance of the cell centers by 4/3 (Nishikawa 2010), so order `order - 1`; cells whose stencils mirror cells across a wall take one-sided fits with the wall's velocity and isothermal temperature instead, which also give the wall faces' gradients; symmetry faces take the cell's polynomial; gas mixtures also take the temperature and mole fraction gradients of the species diffusion fluxes from the polynomials of `W` and the mass fractions (walls of mixtures keep `least_squares`); other faces keep `least_squares`; derived fields, statistics and resolution diagnostics take the same polynomials' gradients at the cell centroids (wall fits in wall cells, species polynomials for mixtures), and so do the LES models (`les.gradients`). See [Numerics: viscous gradients](guide/numerics.md#viscous-gradients) |

### `[numerics.error_control]`

Error-based time steps ([Ranocha et al. 2022](references.md#ranocha-2022)), with `time_integrator = "RDPK3Sp35"`. The first step takes `[run] cfl` or `dt`; later steps are sized by a PID controller on the embedded error estimate, and a step whose error is too large is rejected and retried with a smaller one. The CFL number is then an output (`CFL` variable, progress `dt`), not an input. Not available with `[chemistry]` or `double_flux`.

| Key | Description |
|---|---|
| `tolerance` | Absolute and relative tolerance: a step's error is the largest over cells and conservative variables (and partial densities) of `abs(e) / (abs_tolerance + rel_tolerance max(abs(U^n), abs(U^n+1)))`, which the controller keeps near 1. Default none: then `abs_tolerance` and `rel_tolerance` set them |
| `abs_tolerance`, `rel_tolerance` | Override `tolerance` for either part; both are required without `tolerance` |
| `beta` | PID coefficients `[b1, b2, b3]`, default `[0.64, -0.31, 0.04]` (Ranocha et al.'s for RDPK3Sp35) |

### `[numerics.hybrid]`

The shock sensor and central flux of `convective_flux = "hybrid"`.

| Key | Description |
|---|---|
| `sensor_threshold` | Ducros sensor above which a cell compressing the flow is a shock, default 0.65 (1 disables the Riemann solver) |
| `upwind_floor` | Upwind fraction of the other cells, default 0; a small value (e.g. 0.05) damps grid-scale noise on very irregular meshes, at the cost of numerical dissipation the budget then reports |
| `dilatation_scale` | `kappa` in the sensor's `eps = (kappa c / h)^2`, with each cell's sound speed `c` and size `h = V^(1/d)`, default 1e-5: a compression without vorticity is a shock only above `|div u| = kappa sqrt(sensor_threshold / (1 - sensor_threshold)) c / h`, so round-off compressions of uniform flow are not. Up to about 0.01 every shock is still flagged (`|div u| h / c` of order 0.05 and more) and acoustic noise (about 3e-3) stops being; but upwinding the noise's compressions is what damps it, and Sod's problem is 25% less accurate at 0.01. 0 drops `eps`. [Design](design/les.md#43-low-dissipation-convective-flux-decision-7) |
| `central` | The central flux's states: `cell_averages`, KEEP on the two cells' values, which changes the kinetic energy by exactly the pressure work on interior faces (second order where the sensor is off; the reconstructed states still feed the Riemann part); or `reconstructed`, KEEP on the reconstructed face states, which conserves kinetic energy only to the reconstruction's accuracy and can add it. Default `cell_averages` with TENO or `two_point = "ranocha"` or `"gouasmi"` (with TENO's states the central flux adds kinetic energy), `reconstructed` with MUSCL and first order (the `les` preset's; with no viscosity or SGS model to remove energy, MUSCL's states add it too, so Euler runs set `cell_averages`). With a gas mixture, `cell_averages` takes each cell's `gamma` and `e0` (with `double_flux`, the cell's frozen ones). [Design](design/les.md#44-central-flux-for-teno-689) |
| `two_point` | The central part's two-point flux: `keep` (default), the kinetic-energy- and entropy-preserving flux of Kuya, Totani & Kawai; or `ranocha`, Ranocha's entropy-conservative flux, which with `central = "cell_averages"` (its default) changes the entropy `-rho s / (gamma - 1)` by round-off only on interior faces, keeps pressure and velocity uniform across contacts, and changes the kinetic energy only by the pressure work, like `keep`, single gas only; or `pep`, the pressure-equilibrium-preserving flux: KEEP with the internal energy flux of the face value of `rho e`, mean(p / (gamma - 1)) (KEEP-PE, Shima et al.), which keeps pressure and velocity uniform to round-off across contacts for a single gas and with `double_flux`, and for a conservative gas mixture adds sum_k mean(eps_k) F_k over the species fluxes (APEC, Terashima, Ly & Ihme), which keeps them 7-70 times closer to uniform than `keep` across contacts between different gases, conserving energy. Not with `[chemistry]` or a flamelet gas: where flame fronts expand hot gas into fresh gas, it overshoots the temperature by thousands of K. Or `gouasmi`, the entropy-conservative flux of gas mixtures (Gouasmi et al., for thermally perfect species), which on the cells' values (`central = "cell_averages"`, its default and the only choice) changes the mixture entropy `-rho s` by round-off only on interior faces and carries the species itself: log-mean partial densities in the central part, upwinded ones in the Riemann part only. A species absent from one side of a face (zero `rho Y_k`) does not cross it in the central part, so gases with no species in common meet without the central part moving them. Gas mixtures with species thermodynamics only, not with `double_flux` or a flamelet gas. [Theory](theory/fluxes.md#entropy-conservative-central-flux), [pressure equilibrium](theory/fluxes.md#pressure-equilibrium-preserving-central-flux), [mixtures](theory/fluxes.md#entropy-conservative-flux-of-gas-mixtures) |
| `dissipation` | The dissipation where the sensor fires (and with `upwind_floor`): `riemann` (default), the Riemann solver on the reconstructed states; or `entropy_stable`, matrix dissipation in the entropy variables added to the entropy-conservative flux on the cells' values, which makes every interior face dissipate entropy whatever the reconstruction. `entropy_stable` sets the defaults `two_point = "ranocha"` (`gouasmi` for a gas mixture) and `central = "cell_averages"` and needs them. For a gas mixture the dissipation is scalar, the faster cell's `abs(u_n) + a` times `dU/dv` of the mean state, on the cells' jump in the entropy variables: entropy stable, first order where the sensor fires. [Theory](theory/fluxes.md#entropy-stable-dissipation), [mixtures](theory/fluxes.md#entropy-conservative-flux-of-gas-mixtures) |

### `[numerics.face_reconstruction]`

How each cell's solution is reconstructed at its faces.

| Key | Description |
|---|---|
| `type` | `FO` (first order; the default, when this table is given without a `preset`), `MUSCL` or `TENO`. Without a `preset` or this table, the `high_order` preset applies |
| `limiter` | (`MUSCL`) `venkatakrishnan` (default), `barth_jespersen` or `none` |
| `venkatakrishnan_K` | (`MUSCL`) Venkatakrishnan threshold constant, default 5 |
| `order` | (`TENO`) Order of accuracy, 3 to 6, default 5. In 3D, faces use Dunavant (triangles) or Gauss (quadrilaterals) rules exact to this order, capped at degree 5 on triangles |
| `stencil_factor` | (`TENO`) Minimum large-stencil size as a multiple of the number of polynomial coefficients, default 2; a stencil grows past it until its reconstruction's Lebesgue constant is at most 4 in 3D (10 in 2D; see [TENO-E details](numerics/teno_e.md#central-stencil)). Smaller values (e.g. 1.5) are markedly less dissipative for fine smooth structures (Shu-Osher entropy waves: 50% more amplitude at 200 cells) but less robust at discontinuities. |
| `small_stencil_size` | (`TENO`) Cells per sector stencil, default 10 (18 in 3D) |
| `troubled_threshold` | (`TENO`) Troubled-cell threshold on the density-jump variance, default 1e-3 |
| `troubled_upper` | (`TENO`) Variance at which the adaptive cutoff reaches its largest value (most dissipative), default 1e-2 |
| `C_T` | (`TENO`) Fixed TENO cutoff, positive; adaptive (1e-10 to 1e-6) if omitted |
| `characteristic` | (`TENO`) Select stencils on characteristic variables, default true |
| `max_condition` | (`TENO`) Stencils grow until the least-squares system's condition estimate is below this, default 1e8 |
| `cache_file` | (`TENO`) Save the precomputed stencils and matrices here, and reuse them on later runs of the same mesh, boundary assignment and TENO options; anything else is detected and recomputed. Distributed runs write one file per rank, `<cache_file>.r<rank>-of-<ranks>`, for that rank count and partition, and record the halo depth the stencils need, so a cached run sets up its halo once. Partitions repeat for the same mesh and rank count. The file stores each distinct table once: cells of one stencil shape (shared tables) take little more than their stencils, e.g. 207 MB for 64³ periodic hexahedra at order 5, and cells with tables of their own up to about 2.5 / 4 / 6 / 11 KB per cell in 2D and 10 / 18 / 32 KB (hexahedra) or 9 / 13 / 29 / 63 KB (tetrahedra) in 3D for orders 3 / 4 / 5 / 6; reading it takes seconds; the 3D setup takes about 5 s per million hexahedra and 20 s per million tetrahedra on an A100 (order 5), and minutes on CPUs. The cache records whether the device or the host computed it; both give the same tables |
| `cache_single_precision` | (`TENO`) Store the pseudo-inverses and smoothness-indicator matrices (3D: the cells' moments, from which the matrices are formed) of `cache_file` in single precision: values take half the bytes (a cell with tables of its own: 17 instead of 32 KB for hexahedra at order 5). The run that writes the cache rounds them too, so it and the runs that read the cache agree with each other, but no longer with a run without it, whose results differ at single-precision round-off. Default false |
| `bound_preserving` | (`TENO`) Scale troubled-cell polynomials to keep density and pressure within the neighbors' range, and (planar single gas) turn `[numerics] positivity_limiter` on by default, default false |
| `single_precision_tables` | (`TENO`, 3D, not with gas mixtures) Keep the pseudo-inverses on the device in single precision: about 40% less device memory for 3D TENO5 (25 instead of 40 KB per hexahedron, 31 instead of 51 KB per tetrahedron on an A100, everything included), so about 1.6 times the cells per GPU, and a 3-8% faster step. Results change at single-precision round-off: below 1e-7 of each field's range for smooth flow, but up to 1e-3 (order 3: 7e-3) behind shocks, where the stencil selection of some cells goes the other way (3D blast on hexahedra, 60-80 steps; [design notes](design/performance.md)); the cache, if any, holds the tables in single precision too. Default false |
| `troubled_capacity` | (`TENO`) Fraction of the reconstructed cells that the troubled-cell passes take at a time, which sizes their scratch; more troubled cells are done in further rounds. Below 1, every round recomputes its cells' central coefficients, so results do not depend on which cells share a round. Default 0.125 in 3D (1 in 2D) |
| `curved_mirrors` | (`TENO`) Also take mirror images across curved wall and symmetry faces (across each face's plane) into the stencils, default false: stencils are one-sided at curved walls, where mirroring is only second-order consistent (curved far fields and inflows keep their mirror images) |
| `curved_wall_constraints` | (`TENO`) Impose no flow through curved symmetry faces and walls at rest in the central fits of the cells on them (boundary-constrained least squares), default true: their stencils keep the full degree, and orders 5 and 6 their order at the walls ([theory](theory/finite_volume.md#teno-e)); ignored with `curved_mirrors` |
| `curved_wall_degree` | (`TENO`) Largest degree of the central polynomials of cells whose stencils reach a curved wall or symmetry face without mirror images that `curved_wall_constraints` does not cover (moving walls, or with it off), or two such walls facing each other (a gap the stencil spans), default 3: one-sided fits of degree 4 and 5 grow in time there unconstrained, so orders 5 and 6 are fourth order at such walls and of their order elsewhere |

## `[chemistry]`

Finite-rate chemistry of gas mixtures (`gas = "mixture"` with a mechanism
that has reactions); with `gas = "flamelet"` only `enabled` applies.
By default each step is Strang split: every owned cell
that needs it is advanced as an adiabatic, constant-volume reactor over
`dt / 2`, then the flow takes its step, then the reactors take another
`dt / 2` (by default, `fuse_half_steps`, the second half step is fused with
the next step's first). With `coupling = "simpler"` (SIMPLER balanced splitting,
[Wu, Ma & Ihme 2019](https://doi.org/10.1016/j.cpc.2019.04.016)) each step
evaluates the flow's right-hand side `T(U^n)` once, advances every owned
cell over `dt` under its chemistry plus that constant source, then lets
the flow correct over the second half of the step with `T(U) - T(U^n)`:
steady states of chemistry and transport stay exactly steady at any `dt`
(see the [thermochemistry guide](guide/thermochemistry.md#finite-rate-chemistry)). The integrator
is RODAS, an adaptive Rosenbrock method with the analytical Jacobian, or a
variable-order BDF, in double precision in every build.

| Key | Description |
|---|---|
| `enabled` | `false` keeps the mixture non-reacting (default `true`); with `gas = "flamelet"`, the only key of `[chemistry]`, `false` drops the table's source of `C` ([inert flamelet runs](guide/flamelet.md#inert-runs)) |
| `integrator` | `rosenbrock` (default; RODAS) or `bdf` (variable-order BDF, orders 1-5, with the Jacobian and its factorization kept over many sub-steps; CVODE's strategy). BDF is faster where cells take one or a few sub-steps per call, as at the small time steps of detonations and compressible flames (n-dodecane and n-hexane at `dt` = 1e-8 s: 1.4-1.7 times RODAS's throughput on CPUs, up to 1.4 on an A100), and gains less at larger time steps, since every call restarts it at order 1 (1.1-1.5 times at 1e-6 s). Its error estimate is that of the solution it keeps, so at the same `rtol` and `atol` it is less accurate than RODAS where species below `atol` matter (H2/air ignition delays 2.3% early at `atol = 1e-10`, within 2e-5 at `1e-14`); see the [design notes](design/chemistry.md#bdf-integrator-issue-143) |
| `coupling` | `strang` (default) or `simpler`; `simpler` does not combine with `fuse_half_steps`, `numerics.double_flux` or `numerics.convective_flux = "hybrid"` (SIMPLER's flow integrator amplifies non-dissipative operators such as the hybrid flux's central part; see the [design notes](design/chemistry.md#simpler-balanced-splitting-option)) |
| `rtol` | Relative tolerance on the mass fractions and `T` (default `1e-6`) |
| `atol` | Absolute tolerance on the mass fractions (default `1e-10`) |
| `max_steps` | Sub-steps allowed per cell and chemistry call (default 100000); more stop the run |
| `T_frozen` | No chemistry in cells below this temperature (default 0) |
| `explicit_step` | `true` first advances each active cell whose last RODAS sub-step covered the whole call by one explicit Bogacki–Shampine 3(2) step, with no Jacobian and no factorization, and keeps it if its error estimate passes RODAS's test (`rtol`, `atol`), it leaves no negative mass fraction and it is not stiff (the stages' estimate of the Jacobian's spectral radius times the step at most 2.5); the other cells take RODAS as without it, and a cell whose step failed skips it until its RODAS sub-steps have fallen short of a call (default `false`). It pays where most active cells are not stiff over a call (a 2D H2/air flame: chemistry 1.8 times faster on an A100, 1.6 on CPUs) and costs little where they are (`flame_3d`: within 1%). Results change within the chemistry's tolerances (see the [design notes](design/chemistry.md#explicit-steps-for-non-stiff-cells-issue-298)) and stay bitwise independent of ranks, partition, balancing and step graphs. The examples where it pays set it ([measurements](design/chemistry.md#explicit-steps-in-the-examples-issue-1090)) |
| `fuse_half_steps` | Strang: `true` fuses the closing half step of a step with the next step's opening one, one chemistry call per step (default `true`). Output, checks, probes and statistics read the state with the pending half step applied, as the run without fusing has it, on a copy the run does not continue from; restart files hold the state before it and its time (attribute `CHEMISTRY_PENDING`), so results do not depend on output, and a restarted run reproduces the uninterrupted one bitwise. A run from such a file without fusing, or with SIMPLER, applies the pending half step first; one without chemistry ignores it. `false` takes the two half steps separately, twice the chemistry's cost where cells take few sub-steps; results agree within the chemistry's tolerances |
| `C_reg` | concentration [kmol/m³] below which reaction orders 0 < n < 1 follow a regularized law (default `1e-12`). Larger values (e.g. `1e-10`) make trace fuel burning out in hot gas much cheaper to integrate (`flame_3d`: chemistry 20 to 11.5 ms per step) but change results: after 100 steps of `flame_3d`, T by up to 0.54 K, Y by up to 3e-5, the integrated heat release by 0.08% |
| `load_balance` | `true` moves the integration of cells from ranks with more chemistry work than the mean (sub-steps of their cells' last calls) to ranks with less, in every call where the most loaded rank exceeds the mean by 5%; only the cells' states travel, and results stay bitwise the same (default `false`). Each pair of ranks moves at most its capacity of cells per call, which starts at 0 and follows the cells the pair asked for (growing at once, shrinking after 256 steps of less than half); the rest stay with their owner, and a balanced run moves none. With NCCL the messages carry the whole capacity, so that the step's CUDA graph keeps its sizes; a change of the capacities records it again. The summary reports the time ranks wait for the slowest rank's chemistry with or without it |
| `sparse` | `true` for the sparse LU (static pattern, with the Jacobian's dense rank-one part by Sherman-Morrison), `false` for the dense one; by default sparse from 30 species when its factors fill at most 60% of the dense matrix (GRI-3.0 and larger) |
| `lanes` | Vector lanes integrating one cell: 1 for one thread per cell (cells ordered by their last cost), a power of 2 up to 32 for a team per cell on GPUs; default 0, automatic: a warp per cell on GPUs from 16 species (8 warps, 16 from 512 species, for cells whose last call took 16 or more sub-steps), else one thread |

Cells whose mass fractions would change by less than `atol / 100` over the
half step at their current rates are skipped. Reaction types: elementary,
three-body, falloff (Lindemann, Troe, SRI), `pressure-dependent-Arrhenius`
(PLOG) and `Chebyshev`, with non-integer reactant `orders` (global
mechanisms such as Westbrook–Dryer's). Orders between 0 and 1 follow the
power law down to a concentration of `1e-12` kmol/m³ and a quadratic with a
bounded slope below it, so the Jacobian
stays finite where such a reactant runs out. Output variables: `HRR` (heat release rate,
W/m³) and `CHEM_COST` (chemistry sub-steps of the cell in the last step);
restart files also hold `CHEM_H`, each cell's last sub-step, so restarted
runs repeat the uninterrupted one exactly. The progress rows add the share of
cells advanced in the last half step and the most sub-steps of a cell in the
last step, and the summary the chemistry's share of the wall time.

## `[radiation]`

Radiative heat loss of gas mixtures in the optically thin limit (the TNF
workshop model): every cell loses
$q = 4\sigma\sum_i p_i a_i(T)\,(T^4 - T_\mathrm{ambient}^4)$ [W/m³], with $p_i$ the
partial pressures [atm] of the radiating species and $a_i(T)$ their Planck-mean
absorption coefficients (the TNF workshop's fits to RADCAL, 300-2500 K:
H2O and CO2 polynomials in 1000/T, CH4 and CO in T). Each cell emits but
absorbs only the background at `T_ambient`, so the model holds where the gas
is optically thin (small flames, lean or diluted ones). The loss is a source of
the energy equation in the flow step; it needs no `[chemistry]`.

| Key | Description |
|---|---|
| `model` | `optically_thin` (the default and only choice) |
| `T_ambient` | Background temperature [K] (default 300) |
| `species` | Radiating species, any of `H2O`, `CO2`, `CO`, `CH4`; default all four that the mechanism has (listing one it lacks is an error) |

Output variable: `QRAD`, the loss [W/m³]. Cantera's flames with
`radiation_enabled` use the same model with H2O and CO2 only and no
background term: `species = ["H2O", "CO2"]` and `T_ambient = 0` reproduce it.

## `[[forces]]`

Write the force of the fluid on a boundary zone to a CSV file
(`step, t, F_X_PRESSURE, F_Y_PRESSURE, F_X_VISCOUS, F_Y_VISCOUS`, per unit depth, or per radian for
axisymmetric flows; in
3D `step, t, F_X_PRESSURE, F_Y_PRESSURE, F_Z_PRESSURE, F_X_VISCOUS, F_Y_VISCOUS, F_Z_VISCOUS`).
Zones with a wall model report the modeled shear stress as the viscous force
and add a column `Q`, the modeled heat flux into the fluid over the zone.

| Key | Description |
|---|---|
| `zone` | Boundary zone name |
| `interval` | Every this many steps, default 1 |
| `file` | Output file, default `forces_<zone>.csv` |

## `[integrals]`

Write domain integrals to a CSV file (`step, t, KINETIC_ENERGY, ENSTROPHY,
DILATATION_SQUARED, PRESSURE_DILATATION, VELOCITY_SQUARED, VORTICITY_SQUARED,
DENSITY_SQUARED, TEMPERATURE, TEMPERATURE_SQUARED`): the integrals of
`rho |u|^2 / 2`, `rho |omega|^2 / 2`, `(div u)^2`, `p div u`, `|u|^2`,
`|omega|^2`, `rho^2`, `T` and `T^2` (divided by the volume, the last ones give
the mean squared velocity and vorticity and the density and temperature
variances). With TENO the velocity
gradients are those of the reconstruction polynomials at the cell centroids
(order-consistent: on the Taylor-Green vortex at $128^3$ they match
spectral derivatives of the same field to about 1%); otherwise they are the
second-order least-squares gradients of the viscous fluxes, which
underestimate the enstrophy of under-resolved turbulence (by about 15% in
that case). For decaying
turbulence such as the Taylor-Green vortex, the kinetic energy dissipation
rate is `-dE/dt` and its viscous part `2 mu * ENSTROPHY / rho0`.

| Key | Description |
|---|---|
| `interval` | Every this many steps, default 1 |
| `file` | Output file, default `integrals.csv` |
| `budget` | `true` adds the kinetic-energy budget (planar runs): `KE_RATE_CONVECTIVE`, `KE_RATE_VISCOUS` and `KE_RATE_SGS`, the rates of change of the resolved kinetic energy `sum V rho |u|^2 / 2` caused by the convective, molecular viscous and SGS fluxes of the current state (each `sum V (u . R_m - |u|^2 / 2 R_rho)` over that part `R` of the right-hand side), `PRESSURE_WORK`, the rate a scheme without numerical dissipation would give (the two-point pressure flux `mean(p) n` of the cell values on interior faces, so `sum over faces mean(p) (u_1 - u_0) . n A`, plus the boundary faces' own fluxes), and `EPS_NUMERICAL = PRESSURE_WORK - KE_RATE_CONVECTIVE`, the scheme's dissipation of kinetic energy on interior faces (the convective terms of the exact equations change the kinetic energy only by the pressure work and the boundary fluxes). `PRESSURE_WORK` is the discrete counterpart of `PRESSURE_DILATATION`; unlike the latter it does not carry the gradients' discretization error, which matters where `p div u` is large (flames: thermal expansion at atmospheric pressure, several orders above the dissipation). `-KE_RATE_VISCOUS` and `-KE_RATE_SGS` are the molecular and SGS dissipation. Costs one extra right-hand side per row and leaves the solution unchanged. Default `false` |

## `[statistics]`

Running time averages, kept per cell on the device. Every `interval` steps
once `t > t_start`, the sample at time `t` enters with weight `t - t_prev`
(the time since the previous sample, or since `t_start` for the first), so the
averages approximate time integrals over `(t_start, t]` also when the time
step varies. Each cell's averages are its own (no communication), so they are
bitwise the same on any number of ranks, and sampling reads the state without
changing it.

| Key | Description |
|---|---|
| `fields` | Variables to average: `RHO`, `U_X`, `U_Y`, (3D) `U_Z`, `P`, `T`, `H`, the conserved `RHOU_X`, `RHOU_Y`, (3D) `RHOU_Z`, `RHOE`, for mixtures `Y_<species>` and `RHOY_<species>`, with `[chemistry]` the heat release rate `HRR` and the mass production rates `OMEGA_<species>` (evaluated at each sample from the state), and the [derived fields](guide/output.md#derived-fields) of the derived and mixture groups of `mallard list fields` (`MACH`, `P0`, `ENSTROPHY`, `MIXTURE_FRACTION`, ...), computed at each sample as `[[write_data]]` writes them, with the `[output]` input they need |
| `products` | Pairs `"A*B"` of those variables (e.g. `"U_X*U_X"`, `"U_X*U_Y"`, `"T*T"`, `"P*MACH"`) whose covariance to keep; their means are kept too |
| `t_start` | Start time, default 0; a [trigger](#triggers) with `"start statistics"` starts them instead |
| `interval` | Every this many steps, default 1 |
| `reset` | `true` starts the averages afresh on a restart instead of continuing those of the restart file (default `false`) |
| `batch` | Confidence intervals of the averages by batch means: the duration of a batch (time), at least 10 integrated autocorrelation times; default none (no intervals) |
| `confidence` | Confidence of those intervals, default 0.95 (with `batch`) |

With `batch`, the samples also fall in consecutive batches of that duration
from the start of the averages (a sample in the batch that holds its time);
each batch keeps its own averages, and when a sample opens a batch, the last
one's averages join the mean and the sum of squared deviations of the batch
values (Welford). `CI_MEAN_<A>` and `CI_COV_<A>_<B>` are the half widths
`t s / sqrt(n)` of the intervals over the `n` closed batches (Student's t with
`n - 1` degrees of freedom; NaN before two). Memory: three more device arrays
per average (the current batch and the two batch sums), four times what the
averages take, and on the host also the half widths; restart files carry
the batch state as `BATCH_<average>`, `BATCH_AVG_<average>` and
`BATCH_M2_<average>`.

The averages are output variables for `[[write_data]]`: `MEAN_<A>` and
`COV_<A>_<B>`, the covariance `<A'B'> = <AB> - <A><B>` (kept directly, by a
weighted Welford update, rather than as `<AB>`, which loses the fluctuations
to round-off when they are small), e.g. `MEAN_U` (a vector), `COV_U_X_U_Y`, or
`MEAN_*`, `COV_*`. Restart files carry them and their weights (format version
3), so a restarted run continues the averages bitwise, also on a different
number of ranks; a restart file without them starts them afresh, and one with
only some of them is an error unless `reset = true`. With
`chemistry.fuse_half_steps`, sampling steps read the state as output does.
`mallard post average --statistics --homogeneous x,z` averages them further
over homogeneous directions (e.g. over x and z of a channel, as a function of
y), and `mallard post average` computes the same averages from saved
snapshots of a run without them
([guide](guide/statistics.md#averages-of-saved-snapshots-mallard-post-average)). `fields` and
`products` may be left out when `[statistics.spectra]`,
`[statistics.phase]` or `[[statistics.conditional]]` is given, or a probe with `average = true`; these take
`interval` and `t_start` from `[statistics]` unless they set their own, and `reset` applies to them too.
Probes may list the averages as variables (`MEAN_P`, ...), and probes with
`average = true` sample on the schedule of `interval` and `t_start`
([time averages](#probes)).

### `[statistics.spectra]`

Spectra and two-point correlations along homogeneous directions of a
generated `cartesian` mesh (quadrilaterals or hexahedra): directions that are
periodic and not stretched. At each position of the other (inhomogeneous)
directions, e.g. at each y of a channel, a sample takes the discrete Fourier
transform over the homogeneous directions H of every field,
`a_hat(k) = sum_x a(x) exp(-i k.x) / N_H`, and of every pair the cross
spectrum `a_hat conj(b_hat)` summed over the wavenumbers of all directions
of H but one, `h`: the one-dimensional spectrum along `h`. With every
direction homogeneous (a periodic box), also the shell spectrum, sums of the
real part over `|k|` in shells of width `dk = 2 pi / L_max` around `s dk`.
These and the plane means are time-averaged like the `[statistics]` means
(weight `t - t_prev`); the outputs subtract the product of the averaged plane
means, so they describe the fluctuations `a' = a - <a>`. The values are those
of the cells (cell averages, no deconvolution).

| Key | Description |
|---|---|
| `fields` | Variables whose spectra (autospectra) to keep: any of the `[statistics]` fields |
| `products` | Pairs `"A*B"` whose cross spectra (co-spectra) and cross correlations to keep |
| `directions` | Homogeneous directions, default all periodic directions of the mesh |
| `average` | `true` (default): running time averages, written to `file` with the other output (`[[write_data]]`) and at the end, and carried by restart files; `false`: each sample's spectra, written to `<file stem>_<step>.csv` (e.g. the instantaneous spectra of decaying turbulence) |
| `file` | Output file, default `spectra.csv` (`spectra/spectra.csv` with `average = false`) |
| `interval`, `t_start` | Sampling, default those of `[statistics]` |

The output CSV starts with a comment line (step, time, samples, total
weight), then the columns `quantity, a, b, direction, position, <the
inhomogeneous axes' cell-center coordinates>, index, abscissa, value`, with
`quantity`

- `mean`: the plane mean of `a`;
- `spectrum`: the one-sided spectrum `E_ab(k_n)`, `n = 0 .. N/2`, `k_n = 2 pi n / L`
  (abscissa), the real part (co-spectrum) of the two-sided one folded onto
  `n >= 0`; it sums (it is not a density) to the covariance `<a'b'>`;
- `correlation`: `R_ab(r_m) = <a'(x) b'(x + r_m e_h)>`, `r_m = m L / N`,
  `m = 0 .. N - 1` (periodic; `R(-r) = R(L - r)`), the inverse transform of
  the two-sided spectrum, so `R_ab(0) = <a'b'>`;
- `shell`: the shell spectrum (`direction` `k`), sums to `<a'b'>` too.

The results are bitwise the same on any number of ranks
([design](design/insitu_statistics.md)). Restart files (format version 6)
carry the averages as named arrays; a restart file holding spectra of other
fields or directions is an error unless `reset = true`.
`tools/post/insitu_statistics.py` recomputes the same quantities from restart
files, compares two spectra files and plots them.

### `[statistics.phase]`

Phase averages: per cell, the time-weighted means of `fields` over the
samples whose phase falls in each of `bins` equal bins, output as
`PHASE_<bin>_<field>` (bins zero-padded, `PHASE_*` selects them all). The
phase is either `(t - t_reference) / period` modulo 1, or set by a trigger:
with the upward crossings of `level` by `variable` in the cell holding
`probe` (located like a probe point), detected between consecutive samples
and interpolated linearly in time, the phase of a sample at `t` is
`(t - t_n) / (t_n - t_{n-1})` for the last two crossings `t_{n-1} < t_n`;
phases past 1 (a period longer than the last) fall in the last bin, and
samples before the second crossing are skipped. The trigger is read at every
sampling step, also before `t_start`. Restart files carry the bins, their
weights and the trigger state.

| Key | Description |
|---|---|
| `fields` | Variables to average: any of the `[statistics]` fields |
| `bins` | Number of phase bins (required) |
| `period`, `t_reference` | A fixed period, phase 0 at `t_reference` (default 0), or |
| `probe`, `variable`, `level` | The trigger point `[x, y(, z)]`, its variable and the level of its upward crossings (default 0) |
| `interval`, `t_start` | Sampling, default those of `[statistics]` |

### `[[statistics.conditional]]`

PDFs of one variable, joint PDFs of two, and the conditional means and
variances of fields on them, e.g. on the mixture fraction or the progress
variable of a flame ([guide](guide/statistics.md#conditional-statistics-and-pdfs-statisticsconditional)).
Each sample adds every owned cell, weighted by its volume (or mass) times its
fraction in `region` and the time since the previous sample, to the bin of its
values of `on`; cells outside the ranges count in the total weight only. The
per-bin sums of a sample are exact (fixed point of two 64-bit integer limbs,
reduced over the ranks with NCCL in NCCL runs, else MPI), so the results are
the same bit for bit on any number of ranks, and every rank holds them.

| Key | Description |
|---|---|
| `on` | One variable (a PDF) or an array of two (a joint PDF): any of the `[statistics]` fields, and with `particles` the particle's own `D_P`, `T_P`, `M_P`, `MDOT_P`, `V_X`, `V_Y`, `V_Z`. Required |
| `bins` | Equal bins of each range: an integer for every variable, or an array of one per variable, 1 to 65536 and at most 1048576 in all (default 50) |
| `range` | `[low, high]` of the variable (`[[low, high], [low, high]]` for two), in its units; default `[0.0, 1.0]` for `MIXTURE_FRACTION`, `PROGRESS_VARIABLE` and `C_NORM`, required for other variables. The upper end falls in the last bin |
| `fields` | Variables whose conditional mean and variance to keep: any of the `[statistics]` fields, and with `particles` the particle's own variables of `on` (default none: the PDF only) |
| `particles` | `true`: the samples are the [particles](guide/statistics.md#droplets-and-sprays), at the fields of their cells, instead of the cells (default `false`) |
| `weight` | `"volume"` (default) or `"mass"`: density-weighted (Favre) PDFs and moments; with `particles`, `"number"` (default: the particles of each parcel) or `"mass"` (their mass) |
| `region` | A region of the mesh's dimension, its name, or a region of the mesh: each cell weighted by its fraction in it (default the whole mesh) |
| `file` | Output CSV file, default `conditional_<on>.csv` (`conditional_<on>_<on>.csv` for two variables); entries need files of their own |
| `interval`, `t_start` | Sampling, default those of `[statistics]` |

The file, written with the other output (`[[write_data]]`) and at the end,
holds the run and snapshot comment lines (the averaging window and samples), a
`# conditional` comment line (the variables, bins, ranges, weighting, region
and `outside`, the fraction of the total weight outside the ranges), the
header and a units line, then a row per bin, the second variable's bins
fastest: the bin centers, `PDF` (the bin's weight over the total weight and
the bin's width: per unit of each variable), and per field `MEAN_<f>`,
`COV_<f>_<f>` (the conditional variance) and `RMS_<f>`, `nan` in bins no
cell reached. A `particles` entry whose `on` are all cell fields also bins the
cells' volumes, and writes after `PDF` the particles per volume of the bin,
`NUMBER_DENSITY` (`MASS_DENSITY` by `"mass"`). Restart files (format version 6) carry each entry's weights,
means and sums of squared deviations by its position in the list; one holding
an entry of other variables, bins or fields there is an error unless
`statistics.reset = true`. `mallard post average --conditional` computes them
from saved snapshots.

### `[statistics.convergence]`

The end of the initial transient and confidence intervals of monitored values
([guide](guide/statistics.md#convergence-statisticsconvergence)): each listed
value gets a sample each time its monitor writes it. MSER-5 on each signal
finds where its transient ends, again each time its series has grown by 5%;
the run is stationary once an end in the first half of the series has been
accepted for every signal, from the latest of the latest accepted ends
(`T_STATIONARY`, which can move later as the series grow). From then on, the samples after `T_STATIONARY` and after
the start of the `[statistics]` averages give the mean and the variance
(of `(x - mean)^2`) with confidence intervals by non-overlapping batch means
and Student's t, the integrated autocorrelation time `tau` (samples, Sokal's
window `M >= 5 tau`) and `N_EFF = samples / tau`. Converged: stationary, every
half width within `tolerance` of the mean (and `variance_tolerance` of the
variance) and every batch at least `10 tau` long. Triggers read the values as
`convergence_STATIONARY`, `convergence_T_STATIONARY`, `convergence_CONVERGED`
and `convergence_<signal>_{MEAN, CI, VARIANCE, VARIANCE_CI, TAU, N_EFF,
SAMPLES}` (NaN before the run is stationary); restart files carry the
histories (reset with `statistics.reset`). Runs on the host, on every rank,
only when a signal has a new sample.

| Key | Description |
|---|---|
| `signals` | Monitored values, named as in `[[triggers]]`: `integrals_<column>`, `forces_<zone>_<column>`, `<probe>_<REDUCTION>_<variable>`, `<probe>_<variable>`. Required |
| `confidence` | Confidence of the intervals, default 0.95 |
| `batches` | Batches of the batch means (at least 2), default 20 |
| `tolerance` | Relative half width of every mean at which the run is converged (adds `CONVERGED`), default none |
| `variance_tolerance` | Also of every variance (needs `tolerance`), default none |
| `min_samples` | Samples of a signal before MSER-5 is tried (at least 10), default 100 |
| `file` | Output CSV (`step, t` and the values, with units), default `convergence.csv` |

## `[[probes]]`

Samples of the solution on a geometry (points, curves, surfaces, exact cut planes or boundary zones;
[geometry guide](guide/geometry.md#points-and-curves)), or reductions over a
[region](#regions) (below), every `interval`
steps or `time_interval` of simulation time, written raw and/or reduced. Setup
locates the samples in the cells of each rank; a write evaluates them on the
device of the ranks that own them and gathers them on rank 0, which writes them
in a fixed order, so the files are the same bit for bit on any number of
ranks. A probe that is not due costs nothing.

| Key | Description |
|---|---|
| `name` | Probe name |
| `fields` | Any of the `[statistics]` fields, `U` and `RHOU` for all components, `Y_*` and `RHOY_*` for every species; and the averages `[statistics]` keeps (`MEAN_<A>`, `MEAN_U`, `COV_<A>_<B>`, `PHASE_<bin>_<A>`), each sample's the value of its cell in both `sampling` modes |
| `type` | `point`, `points`, `line`, `polyline`, `circle`, `arc`, `curve`, `cut_plane`, `plane`, and in 3D `surface` (below); without it, `point` or `start`/`end` select a point or a line |
| `region` | Instead of `type`: a [region](#regions), or the name of one in [`[regions]`](#named-regions-regions) or of the mesh, whose cells the probe reduces (below): weighted by `f V` for a filled region, or with `sampling = "point"` the reconstruction integrated over each cell's part inside; a surface, curve or points at its quadrature points (with `sampling`, and fluxes through surfaces, 2D curves); a 3D surface with `n_points` on a grid of samples, and a filled region with `n_points` samples at the nodes of a grid inside it too (below). Default none |
| `boundary` | Instead of a type: a boundary zone name, or a list of them; each face is a sample (below) |
| `boundary_type` | Instead of, or with, `boundary`: every zone whose `[[boundaries]]` condition has this `type`, or `wall` for all walls |
| `reference` | `{rho, u = [...], p}`: free stream of `CF` and `CP`. Default: `[output] reference` |
| `sampling` | `cell` (default): the average of the cell holding each sample. `point`: the value at the sample, from the reconstruction (see below); for a filled region, the reconstruction integrated over the region (below) |
| `continuity` | `"discontinuous"` (default): point values from the polynomial of the cell holding each sample. `"C0"`: values of the [C0 projection](guide/probes.md#continuous-values), the reconstruction averaged over the cells sharing each mesh node (with TENO, each node of the welded high-order view) and interpolated across each cell at the polynomials' degree, as the C0 snapshots show it, continuous from cell to cell; the sampling block records `"continuity": "C0"`. Implies `sampling = "point"`; `"cell"` is an error, as are fields with no value at a point (statistics, fluxes, `RHOY_*`), boundary probes, and regions that move or follow the solution. On curved cells, the nodes and samples lie on their exact shape |
| `interval` / `time_interval` | Every this many steps (default 1) / this much simulation time; with `time_interval` the time step is shortened to land on each output time, as for `[[write_data]]` |
| `format` | `csv` (default), `hdf5` (builds with `-DMallard_ENABLE_HDF5=ON`), `vtkhdf` (likewise: one VTKHDF `PolyData` file of the samples, as vertices or polylines, with their point values at every output time; ParaView opens it as a time series), `vtp`, or for a `plane`, `planes`: one file `<file>/<n>.plane` per output, which a [precursor inflow](#precursor-inflow-boundariesprecursor) reads ([format](guide/probes.md#planes-for-precursor-inflows)) |
| `file` | Output file, default `probe_<name>.csv`, `.h5`, `.vtkhdf` or `.pvd`; with `format = "planes"` a directory, default `probe_<name>.planes` |
| `samples` | `false` writes only the reductions (default `true`) |
| `average` | `true`: write the running time averages of the samples instead (columns `MEAN_<variable>`), sampled on the `[statistics]` schedule (below); default `false` |
| `spectra` | Time spectra of the samples or reductions (table below); default none |
| `reductions` | Any of `integral`, `mean`, `favre`, `min`, `max`, `rms`, and for boundary probes `moment` (below); default none, and `["integral", "mean", "min", "max"]` with `region` |
| `moment_center` | Point about which `moment` takes the moments, default the origin |
| `reductions_file` | Default `probe_<name>_reductions.csv` |
| `copies` | `"combined"` (default): a region with `repeat` is one region; `"each"`: one probe per copy, `<name>_copy<k>`, each writing its reductions to `reductions_file` with `_copy<k>` before the extension ([Arrays of copies](guide/geometry.md#arrays-of-copies)) |
| `scale`, `rotate`, `pivot`, `translate` | Transform of the geometry, as for [regions](#regions): scaled (a factor, or one per axis), then rotated (2D: `rotate = <degrees>`; 3D: `rotate = {axis = [x, y, z], angle = <degrees>}` or `{axes = [[...], [...], [...]]}`), both about `pivot` (default the origin), then translated |

Types (`[x, y(, z)]` points):

| `type` | Keys |
|---|---|
| `point` | `point` |
| `points` | `points = [[...], ...]`, or `points_file`: a text file of one point per row (numbers split by commas or blanks; `#` starts a comment, a header row is skipped) |
| `line` | `start`, `end`, `n_points` (at least 2) evenly spaced points |
| `plane` | `start`, `end`: opposite corners of a rectangle normal to a coordinate axis (they share that coordinate); `n_points = [n_1, n_2]` (2D: a number) points along the other axes in ascending order, ends included; `translate` only |
| `polyline` | `vertices` (at least 2), `n_points` per segment, ends included |
| `circle` | `center`, `radius`, `n_points` (at least 3); 3D: `normal`, and optionally `reference`, the direction of the first point (default: the axis least aligned with the normal, projected) |
| `arc` | as `circle`, with `angles = [start, end]` in degrees from the x axis (3D: from `reference`) and `n_points` from start to end, ends included |
| `curve` | `x`, `y`(, `z`): expressions of the parameter `s` over `s_range = [s0, s1]` (default `[0, 1]`), `n_points` evenly spaced in `s` |
| `cut_plane` | `point`, `normal`: the exact intersection of the plane (a line in 2D) with the mesh, one sample per cut cell; optional `bounds = [[lo...], [hi...]]` keeps the part inside that box |
| `surface` (3D) | `x`, `y`, `z`: expressions of `u` and `v` over `u_range`, `v_range` (default `[0, 1]`), `n_points = [n_u, n_v]` |

| Key | Description |
|---|---|
| `point` | (`point`, `cut_plane`, or without `type`) The point [m] |
| `start`, `end` | (`line`, or without `type`) The ends of the line [m] |
| `n_points` | Samples of a curve, `[n_u, n_v]` of a `surface`, or a grid of samples of a region (below) |

The curves (`line`, `polyline`, `circle`, `arc`, `curve`) take `n_points = "cells"` instead of a number: one sample per cell the curve crosses (below).

**Point values.** With TENO, `sampling = "point"` evaluates each cell's
central reconstruction polynomial at the sample (order-consistent: the error
falls at the scheme's order, e.g. fifth order for `order = 5`); cells that the
TENO indicator flags troubled take the polynomial the stencil selection
chooses for the whole cell ([Troubled cells](guide/output.md#troubled-cells));
schemes without such polynomials (FO, MUSCL), values with a nonpositive density
or pressure, and troubled cells whose polynomial has one at a face point
take the linear least-squares reconstruction (second order), and failing that
the cell average. `RHO`, `U_*` and `P` are reconstructed; `T` and `H` follow `p / rho`
at the cell's composition (exact for a perfect gas), and mass fractions are
cell averages. A sample on a face between cells belongs to the cell with the lowest global
id, so any number of ranks pick the same cell. A sample on a boundary face is
inside; a `point` or `points` probe with a point outside the domain is an
error, and curves and resampled surfaces drop their samples outside it with a
warning ([Samples outside the domain](guide/probes.md#samples-outside-the-domain)).

**Surfaces.** A surface region (3D) with `n_points = [n_u, n_v]`, e.g.
`region = {type = "sphere", center = [0, 0, 0], radius = 1, filled = false}`
or `region = {type = "disk", center = [0, 0, 0], normal = [1, 0, 0], radius = 0.5}`,
is resampled: a grid of points along each patch's parameters (the
[geometry guide](guide/geometry.md#surfaces-and-curves-on-a-mesh) lists them per
type; a cylinder's or cone's ends are patches too) joined into quadrilaterals,
written like a curve's samples, and integrated with 3 x 3 Gauss points per
quadrilateral; closed surfaces face out, flat ones along `normal`. The
parametric `type = "surface"` does the same on `x_u x x_v`. Without
`n_points`, a surface region writes only its reductions, at the quadrature
points of its elements. A cut plane
samples one point per cut cell, at the centroid of its cut, weighing the cut's
area, and integrates with a degree-5 rule on the triangles where the plane cuts
the cell's tetrahedra (three Gauss points per cut segment in 2D), so its
integrals are exact for the reconstruction polynomials up to degree 5 (and its
area exact); a plane through mesh faces takes each face once. Its normal is
`normal`. With `n_points = "cells"`, a curve is cut exactly by the cells it
crosses (straight pieces at the cells' faces, others at the roots of the
faces' distance along the curve; curved cells by their curved shapes): one
sample per cell and crossing, at the middle of its length in the cell and
weighing that length (the `AREA` column), written as segments with their
values as cell data, and three Gauss points on each crossing, so its
integrals are exact for the reconstruction polynomials up to degree 5 along
straight pieces. A curve along a face between two cells is sampled once, in one
of them; one along a boundary face, in its cell. In 2D, curves are the surfaces: their normal points to the right of
the direction of travel (outward for a counterclockwise `circle`). Surfaces,
cut planes and 2D curves have the flux variables of boundary probes
(`MASS_FLUX`, `MOMENTUM_FLUX`, `ENTHALPY_FLUX`, `SPECIES_FLUX_*`) along their
normal; the wall variables are for boundaries only. With
`physics.axisymmetric`, where only boundary probes integrate over the
revolved surface (per radian), cut planes and curves take no flux variables
and cut planes no `reductions`. CSV rows of cut planes are
`step, t, cell, x, y(, z), N_X, N_Y(, N_Z), AREA, <variables>`; VTP and VTKHDF files are
their polygons (segments in 2D) with cell data, and grids of resampled
surfaces with point data.

**Time averages.** A probe with `average = true` samples its variables on the
schedule of `[statistics]` (every `interval` steps once `t > t_start`; without
`[statistics]`, every step from the start) and keeps the running mean of each
sample, weighted by the time since the previous sample as the `[statistics]`
means are: rank 0 updates them in double precision in the samples' global
order, so they are the same bit for bit on any number of ranks. Every
`interval` (or `time_interval`) of the probe, it writes the means so far, as
`MEAN_<variable>` (the first row once a sample is taken), and its reductions
are those of the averaged samples (`INTEGRAL_MEAN_<variable>`, ...): the time
average of an `integral` or `mean`, while `min`, `max` and `rms` are those of
the averaged samples, not time averages of the extrema. This averages what
`[statistics]` cannot keep per cell: point values, fluxes and wall
quantities (`CF`, `Q_W`, `MASS_FLUX`, ...). Restart files carry the means
(format version 6), so a restarted run continues them bit for bit; a restart
file without them starts them afresh, as does `statistics.reset = true`, and
one holding means of other samples or variables is an error. The variables
of an averaging probe are instantaneous ones (not `MEAN_*`, `COV_*`).

```toml
# The time-averaged skin friction and heat flux along a wall, from t = 0.2
[statistics]
t_start = 0.2

[[probes]]
name = "wall_mean"
boundary = "wall"
fields = ["CF", "Q_W"]
reference = {rho = 1.0, u = [1.0, 0.0], p = 1.0}
average = true
interval = 1000
reductions = ["integral"]
```

**Time spectra.** `spectra` (a table) keeps the last `length / time_interval`
samples from `t_start` on, rank 0 in sample order, and writes their one-sided
power spectral density by Welch's method once the history is full: at the
end of the run and, with `time_interval`, at its multiples. The `segments`
segments of `M = floor(2 N / (segments + 1))` of the `N` samples overlap by
`floor(M / 2)`, the last ending at the latest sample; each has its mean
removed and is windowed, and `PSD_k = c_k |X_k|^2 / (f_s sum w^2)` is averaged
over them at `f_k = k f_s / M`, `k = 0 .. floor(M / 2)`, `f_s = 1 / time_interval`,
`c_k = 2` except at `k = 0` and the Nyquist frequency (as `scipy.signal.welch`
with `scaling = "density"`). Spectra of sample variables are written to `file`
(`step, t, point` (or `face`, `cell`), `f`, `St`, `PSD_<variable>`, one block
of rows per write, by sample then frequency), of reduction columns to
`reductions_file` (`step, t, f, St, PSD_<column>`); `PSD` has the units of the
variable squared times time. Each write logs the peak of each spectrum (of
the sample with the largest, for sample variables), its frequency refined by
a parabola through the logarithms of the three largest bins, and the run
record carries it (monitor `probe_<name>_spectra`). Restart files (format
version 6) carry the history; `statistics.reset = true` starts it afresh, and a
restart file holding the history of other samples, variables or
`time_interval` is an error. The probe needs `time_interval`, which then
cannot be changed during the run.

| `spectra` key | Description |
|---|---|
| `fields` | Fields of the probe (`U` for its components) and columns of its reductions file (`<REDUCTION>_<field>`, e.g. `MEAN_P`); required |
| `length` | Time spanned by the history, at least 4 samples per segment; required |
| `t_start` | Time of the first sample, default 0 |
| `segments` | Welch segments, overlapping by half, default 1 |
| `window` | `hann` (default; periodic, `w_n = (1 - cos(2 pi n / M)) / 2`) or `rectangular` |
| `time_interval` | Also write at its multiples once the history is full; default none (at the end of the run only) |
| `strouhal` | `{length, velocity}`: adds the column `St = f length / velocity` and the peak's Strouhal number; default none |
| `file` | Default `probe_<name>_spectra.csv` |
| `reductions_file` | Default `probe_<name>_reductions_spectra.csv` |

```toml
# The shedding frequency in a cylinder's wake: the spectrum of U_Y over the last 140 time units
[[probes]]
name = "wake"
type = "point"
point = [3.0, 0.5]
fields = ["U_Y"]
time_interval = 0.5
spectra = {fields = ["U_Y"], t_start = 60.0, length = 140.0, strouhal = {length = 1.0, velocity = 0.2}}
```

```toml
# Mass flow through a tilted section of a duct, and its pressure for ParaView
[[probes]]
name = "section"
type = "cut_plane"
point = [0.5, 0.0, 0.0]
normal = [1.0, 0.2, 0.0]
fields = ["P", "MASS_FLUX"]
sampling = "point"
format = "vtp"
reductions = ["integral", "mean"]
```

**Boundary probes.** `boundary = "wall"` samples the zone's faces of every
rank: one sample per face, at its centroid, with the face measure as its weight
(per radian in axisymmetric runs). The values are those of the state the
boundary condition sets on the face, from the interior trace (the cell average,
or with `sampling = "point"` the reconstruction at the face centroid): walls
take their velocity (no slip; slip walls and symmetry planes drop the normal
component) and isothermal walls their temperature at the trace's pressure;
`inlet_state`, `farfield` and `outlet_pressure` faces (without `nscbc`) the exterior state of their
condition; `dirichlet` faces their prescribed state; transmissive and
characteristic faces the trace. Normals point out of the fluid, so fluxes are
positive out of the domain. In 2D the faces are chained through shared nodes
into polylines, each traversed with the fluid on its left (counterclockwise
around a domain's outer boundary, clockwise around a body), with the arc
length `s` of each face center; in 3D the faces are polygons, ordered by
their cells' global ids. Besides the `[statistics]` fields, boundary probes
have:

| Variable | Meaning |
|---|---|
| `MASS_FLUX` | `rho u . n` |
| `MOMENTUM_FLUX_<X,Y,Z>` (`MOMENTUM_FLUX`) | `rho u u . n + p n` |
| `ENTHALPY_FLUX` | `rho u . n (h + |u|^2 / 2)` |
| `SPECIES_FLUX_<species>` (`SPECIES_FLUX_*`) | `rho Y_k u . n` (convective; `inlet_state` faces with their prescribed composition) |
| `TRACTION_PRESSURE_<X,Y,Z>` (`TRACTION_PRESSURE`) | `p n`, the pressure force of the fluid on the boundary per unit area |
| `TRACTION_VISCOUS_<X,Y,Z>` (`TRACTION_VISCOUS`) | `-tau . n`, its viscous part (molecular) |
| `TAU_W_<X,Y,Z>`, `TAU_W` | Wall shear stress: the tangential part of `-tau . n`, along the flow on a wall at rest; and its magnitude |
| `CF` | `TAU_W_<axes> . u_ref / |u_ref| / q_ref`, with `q_ref = rho_ref |u_ref|^2 / 2` |
| `CP` | `(p - p_ref) / q_ref` |
| `Q_W` | Heat flux into the fluid, `kappa dT/dn` (the convention of `wall_heat_flux`): zero on adiabatic walls, `q` on heat-flux walls |
| `U_TAU`, `Y_PLUS` | `sqrt(TAU_W / rho_w)` and `rho_w U_TAU d / mu_w`, `d` the distance from the face to its cell's centroid |
| `ENERGY_DIFFUSIVE_FLUX` | `-(u . tau . n + kappa dT/dn) + sum_k h_k j_k . n`, the scheme's molecular diffusive energy flux out of the domain: viscous work, conduction and, for mixtures, the enthalpy the species carry |
| `ENERGY_TOTAL_FLUX` | `ENTHALPY_FLUX + ENERGY_DIFFUSIVE_FLUX` |
| `SPECIES_DIFFUSIVE_FLUX_<species>` (`SPECIES_DIFFUSIVE_FLUX_*`) | `j_k . n`, the scheme's molecular diffusive mass flux out of the domain (mixture-averaged with the correction velocity, Soret included; see [Thermochemistry](guide/thermochemistry.md)); they sum to zero over the species |
| `SPECIES_TOTAL_FLUX_<species>` (`SPECIES_TOTAL_FLUX_*`) | `SPECIES_FLUX_<species> + SPECIES_DIFFUSIVE_FLUX_<species>` |
| `WALL_MODEL_U`, `WALL_MODEL_T`, `WALL_MODEL_H` | On walls with a [`wall_model`](#wall-models-wall_model): the tangential speed relative to the wall and the temperature at the exchange point, and its height; 0 on other faces |

The gradients are the least-squares ones of the viscous flux, with its wall
treatment (normal derivatives from the wall velocity and temperature), and
the viscosity and conductivity those of the face (mixtures: of the cell), so
that `integral` of `TRACTION_PRESSURE` and `TRACTION_VISCOUS` with
`sampling = "cell"` gives the forces of `[[forces]]`. On walls with a wall
model, `TRACTION_VISCOUS`, `TAU_W`, `CF`, `U_TAU`, `Y_PLUS` and `Q_W` are the
model's, on the current state (`integral` of `Q_W` is `[[forces]]`'s `Q`). The
diffusive fluxes are those of the viscous flux on each face, with its
boundary treatment: walls and symmetry planes carry no species flux,
transmissive faces their image face's, `inlet_state` faces the cell's
gradients, and outflow faces without an image none; they are molecular (no
SGS part with LES). In axisymmetric runs a
face's `AREA` and the `integral` reductions are per radian of the revolved
wall (`AREA` is `r` times the face length, the reductions' column `AREA`), as
`[[forces]]` is. `TAU_W`, `Q_W` and the
wall-friction quantities need `navier_stokes`. CSV rows of boundary probes are
`step, t, face, x, y(, z), s (2D), N_X, N_Y(, N_Z), AREA, <variables>`; HDF5
files add `NORMAL` and `AREA` (and in 3D `vertices` and `polygons/vertices`,
`polygons/offsets`); VTP and VTKHDF files are polylines of the face centers (2D) or the
faces as polygons with cell data (3D).

```toml
[[probes]]
name = "wall"
boundary_type = "wall"
fields = ["P", "CP", "CF", "Q_W", "Y_PLUS"]
reference = {rho = 1.2, u = [30.0, 0.0], p = 101325.0}
format = "vtp"
interval = 100

[[probes]]
name = "outlet"
boundary = "outlet"
samples = false
fields = ["MASS_FLUX", "ENTHALPY_FLUX"]
reductions = ["integral"]
```

**Output.** `csv` appends rows `step, t, point, x, y(, z), <variables>` (one per
sample and step; a restarted run appends). `hdf5` holds `coordinates`
(samples x dimension), for curves `arc_length` and `polylines/nodes` with
`polylines/offsets`, and the extensible `step`, `time` and `fields/<variable>`
(steps x samples); `vtp` writes one VTK PolyData file per output,
`<stem>_<step>.vtp` (vertices for points, polylines with `arc_length`
for curves), indexed by the `.pvd` series; `vtkhdf` writes one VTKHDF PolyData
file (the same vertices or polylines, `arc_length`, and each variable's point
values at every output, with `Steps/Values` the times). A restarted run cuts the
HDF5 rows, the VTKHDF outputs and the `.pvd` entries after the restart back and
continues them; a rewind first copies the HDF5 or VTKHDF file to
`.rewound/<run_id>/` in its directory.

**Reductions.** Rows `step, t, LENGTH` (curves, 2D boundaries), `AREA` (3D boundaries) or `COUNT` (points), then
`<REDUCTION>_<variable>` (`INTEGRAL_P`, `MEAN_P`, ...) for each reduction and variable: `integral` is
`int q ds`, `mean` `int q ds / int ds`, `favre` the density-weighted mean
`int rho q ds / int rho ds`, `rms` `sqrt(int q^2 ds / int ds)`, and `min`, `max`
the extrema over the samples and the integration points. `moment` (boundary
probes) gives, for each vector variable listed with all its components
(`TRACTION_PRESSURE`, `TRACTION_VISCOUS`, `MOMENTUM_FLUX`, `TAU_W_*`), its moment
`int (x - moment_center) x q ds` over the faces with their one-point rule, in
columns `MOMENT_<variable>_<X,Y,Z>` (2D: `_Z` only), so that the moments of
the tractions are those of the `[[forces]]` forces. Curves integrate
with three Gauss points on each element between consecutive samples (exact for
polynomials of degree 5 along straight elements), boundaries with one point
per face (the face measure), points with unit weights
(`integral` is the sum, `mean` the arithmetic mean). Rank 0 sums them in a
fixed order, so they too are the same bit for bit on any number of ranks.

**Region probes.** With `region`, the probe reduces the cell averages of the
cells the region covers, each weighted by its volume `V` times its volume
fraction `f`: `integral` is `sum f V q`, `mean` `sum f V q / sum f V`, `favre`
`sum f V rho q / sum f V rho`, `rms` `sqrt(sum f V q^2 / sum f V)`, and `min`,
`max` the extrema over the cells with `f > 0`. They go to `reductions_file`, in
rows `step, t, VOLUME` (`AREA` in planar 2D runs: `sum f V`, per unit depth; per
radian in axisymmetric runs), then `<REDUCTION>_<variable>`. Rank 0 sums them
in global cell order, so they are the same bit for bit on any number of ranks.
With `sampling = "point"` (static filled regions), each sum is over the
reconstruction instead: a cell entirely inside is one sample of its cell
value weighing `V` (the integral of its polynomial, whose mean is that value),
and a cell the region's surface cuts has quadrature points over its part
inside (a high-order quadrature on the cell, or on its simplices where it is not a convex quadrilateral or hexahedron, spectrally accurate
for smooth surfaces and exact for planes, fitted to a few points that
integrate polynomials of the reconstruction's degree alike), so `integral` is
exact for the reconstruction polynomials, curved surfaces included, and the
third column is the measure of that quadrature. With `n_points = [n_x, n_y]`
(3D: `[n_x, n_y, n_z]`, each at least 2), a filled region also writes samples
at the nodes of a grid over the box around it and the mesh, those inside both,
to `file` in `format` (`csv`, `hdf5`, `vtkhdf` or `vtp`, the nodes as
vertices), with `sampling` as for points; its reductions stay those of its
cells. Otherwise a region probe has no samples: `type`, `format`, `file` and
`samples` do not apply. Moving regions and regions defined by the solution take neither. The region must cover
part of some cell. A filled
region's own volume and surface area, and those of its part in the domain,
are recorded in the probe sampling block that heads `reductions_file` and in
`mallard.jsonl`, with a warning when more than 0.1% of it lies outside the
domain ([Measures](guide/probes.md#region-probes)).

```toml
# Fuel mass and the extreme temperatures in the combustor
[[probes]]
name = "combustor"
fields = ["RHO", "Y_CH4", "T"]
region = {type = "cylinder", center = [0.1, 0, 0], axis = [1, 0, 0], radius = 0.04, length = 0.2}
reductions = ["integral", "mean", "favre", "min", "max"]
interval = 10
```

The integral of `RHO` is the mass in the region, and `favre` of `Y_CH4` the
fuel's mass fraction there, so the fuel mass is their product.

```toml
[[probes]]
name = "wake"
fields = ["U", "P"]
sampling = "point"
type = "arc"
center = [0.0, 0.0]
radius = 2.0
angles = [-60.0, 60.0]
n_points = 121
time_interval = 1.0e-4
format = "vtp"
reductions = ["mean", "rms"]
```

## `[particles]`

Lagrangian particles: massless tracers, solid spheres or evaporating droplets
([Particles](guide/particles.md); equations in the theory manual's
[Lagrangian particles](theory/particles.md)). Restart files carry them and their
quantities: a run restarted from a file with particles continues them and does
not seed (a `remap` start relocates them onto its mesh, dropping those outside
it); a file without particles seeds them from these keys.

| Key | Description |
|---|---|
| `type` | `"tracer"`: massless particles moving with the gas velocity of the reconstruction polynomial at their position; `"solid"`: spheres that drag, gravity and the other `forces` accelerate ([Solid particles](guide/particles.md#solid-particles)), for a viscous single gas. Required |
| `diameter` | Sphere diameter (`"solid"`): of the seeded particles, and of injected ones by default; initial diameter (`"droplet"`). Required for droplets, and for solid particles with seeds or with an injector that gives none |
| `density` | Material density (`"solid"`; a droplet's is the liquid's). Required for solid particles |
| `drag` | `"stokes"`, `"schiller_naumann"` or `"singh"` (`"solid"`; [drag laws](guide/particles.md#drag-laws)), default `"schiller_naumann"` |
| `gravity` | Gravity on the particles (`"solid"`), default `[source] gravity`, else none |
| `forces` | Forces besides drag and gravity (`"solid"`): any of `"pressure_gradient"` (in place of the buoyancy), `"added_mass"`, `"saffman_lift"`, `"thermophoresis"`, default none |
| `conductivity` | Thermal conductivity of the particle material (`"solid"` with `"thermophoresis"` in `forces`). Required there |
| `velocity` | Velocity of every seeded particle (`"solid"`, `"droplet"`), default the gas velocity at its seed |
| `specific_heat` | Specific heat of the particle material (`"solid"`): the particles exchange heat with the gas (Ranz-Marshall), default none (no heat transfer) |
| `temperature` | Temperature of every seeded particle (`"solid"` with `specific_heat`, default the gas temperature at its seed; `"droplet"`, below the liquid's `critical_temperature`, required) |
| `evaporation` | Evaporation model of droplets: `"abramzon_sirignano"` or `"d2_law"`, default `"abramzon_sirignano"` |
| `minimum_diameter` | Droplets below this diameter are removed, their remains given to the gas with two-way coupling, default `diameter / 100` |
| `coupling` | `"one-way"` (the particles feel the gas) or `"two-way"` (the gas feels the mass, momentum and energy they exchange, `"solid"` and `"droplet"`) ([Two-way coupling](guide/particles.md#two-way-coupling)), default `"one-way"` |
| `weight` | Particles per parcel (`"solid"`, `"droplet"`; per meter of depth in 2D), default 1 |
| `deposition_width` | Standard deviation of the Gaussian that the coupling sources and dispersed-phase fields spread over (`"solid"`, `"droplet"`), default 0 (each particle's own cell) |
| `points` | Seed points, `[[x, y], ...]` (`[[x, y, z], ...]` in 3D), default none |
| `capacity` | Particles each rank can hold, default the number seeded (or restored from the restart file) plus those the injectors emit up to `[run] t_stop` (or `n_steps` times a fixed `dt`) |
| `seed` | Seed of the injectors' and the subgrid dispersion's random numbers, default 0 |
| `subgrid_dispersion` | `true`: the seeds (and the injectors, by default) move with a Langevin subgrid velocity of the eddy viscosity of `[les]` besides the resolved one (`"tracer"`; [Subgrid dispersion](guide/particles.md#subgrid-dispersion)), default `false` |
| `sort_interval` | Steps between sorts of each rank's particles by the cell holding them, which keeps the particles of a cell, and of the cells near it, together in memory ([Performance](guide/particles.md#performance)); 0 never sorts. Results are bitwise the same with any value. Default 10 |

### `[particles.liquid]`

The liquid of droplets (`type = "droplet"`), whose vapor is a species of the
mechanism ([Evaporating droplets](guide/particles.md#evaporating-droplets)):
a fluid of the library by name, whose properties are tables of the
temperature ([Named liquids](guide/particles.md#named-liquids)), or one
given property by property. A key given with `fluid` replaces that table
with its constant. Its enthalpy is the vapor's at the boiling point less
`latent_heat`, plus the integral of `specific_heat` from `boiling_temperature`.

| Key | Description |
|---|---|
| `species` | The vapor species of the mechanism. Required |
| `fluid` | A fluid of the liquid library: `"ammonia"`, `"ethanol"`, `"methane"`, `"methanol"`, `"n-decane"`, `"n-dodecane"`, `"n-heptane"`, `"n-hexane"`, `"n-octane"`, `"n-pentane"`, `"nitrogen"`, `"oxygen"`, `"propane"`, `"toluene"` or `"water"`; needs a build with `Mallard_ENABLE_COOLPROP`. Default none: the properties below are required |
| `tolerance` | With `fluid`: the tables' largest relative interpolation error, between 1e-10 and 1e-2, default 1e-6 |
| `density` | Liquid density, constant. Required without `fluid` |
| `specific_heat` | Liquid specific heat, constant; the Kirchhoff latent heat it gives must stay positive up to `critical_temperature`. Required without `fluid` |
| `latent_heat` | Latent heat of vaporization at the boiling point; at other temperatures Kirchhoff's law. Required without `fluid` |
| `boiling_temperature` | Boiling temperature at `boiling_pressure`. Required without `fluid` (with it, from the saturation curve) |
| `boiling_pressure` | Pressure of the boiling point, default 101325 Pa |
| `critical_temperature`, `critical_pressure` | Critical point, above the boiling point. Required without `fluid` (with it, the end of the tables, 0.999 of the critical temperature, and the saturation pressure there) |
| `antoine` | `[A, B, C]` of the saturation pressure `log10(p / Pa) = A - B / (T / K + C)`, default the fluid's table, or else Clausius-Clapeyron through the boiling point with `latent_heat` |
| `viscosity`, `conductivity`, `surface_tension` | The liquid's viscosity, thermal conductivity and surface tension, constant, for particle expressions (`MU_P`, `K_P`, `SIGMA_P`). Default the fluid's tables, else none (`nan`) |

### `[particles.lattice]`

Seeds on a lattice, after the `points` in id order (`x` varying fastest).

| Key | Description |
|---|---|
| `lo`, `hi` | Opposite corners. Required |
| `n` | Points per direction (one: the middle of `lo` and `hi`). Required |

### `[[particles.injectors]]`

Particles seeded at random, at a point, on boundary zones or in a filled
region, at once or continuously ([Injectors](guide/particles.md#injectors)), at most 8. Give exactly one
of `point` and `region`, and of `count`, `mass`, `rate` and `mass_flow`; solid particles
take at most one of `velocity` and `speed`. Keys marked *expression* take a number or an
[expression](guide/expressions.md) of `x`, `y`, `z`, `t`, evaluated for each parcel where and
when it enters ([Settings that vary](guide/particles.md#injectors)).

| Key | Description |
|---|---|
| `name` | Its name: letters, digits and `_`, unique. Required |
| `point` | Where a nozzle injects, `[x, y]` (`[x, y, z]` in 3D) |
| `region` | Boundary zones (a zone name, injecting uniformly over their faces, by area or by `weighting`), or a filled region of shapes or of the mesh that does not move (uniformly in its volume), inline or a name |
| `count` | Parcels released at once, at random, at `start` (at the run's start by default, before the first step); a restarted run does not release them again |
| `mass` | Total mass released at once at `start`, as `count` (`"solid"`; per meter of depth in 2D): `count` is `mass / (weight m)` rounded, `m` the mean particle mass of `diameter` |
| `rate` | Parcels per second; an expression of `t` |
| `mass_flow` | Mass per second (`"solid"`; per meter of depth in 2D): `rate` is `mass_flow / (weight m)`, `m` the mean particle mass of `diameter` (a number, as `weight`); an expression of `t` |
| `start`, `end` | Times it injects between, default 0 and for ever (`count` and `mass`: `start` only) |
| `velocity` | Velocity of the particles (`"solid"`; components are *expressions*), default the gas velocity where each enters |
| `speed` | Their speed (`"solid"`; *expression*), along `direction`, default the gas velocity where each enters |
| `direction` | Direction of their velocity with `speed` (components are *expressions*), default the inward normal on boundary zones (required elsewhere) |
| `cone_angle` | Half angle in degrees, in [0, 90], of the cone about the direction the velocities fill (uniformly in angle in 2D, in solid angle in 3D; *expression*), default 0 |
| `weighting` | How the faces of boundary zones share the parcels: `"area"` (uniformly over the faces), or `"mass_flux"` (in proportion to the gas's inflow `rho u . n` times the area of each, recomputed every step; none where the gas leaves, by area where none enters), default `"area"` |
| `diameter` | A diameter (*expression*), or a size distribution `{distribution, basis, ...}` (`"solid"`), default `[particles] diameter` |
| `weight` | Particles per parcel (`"solid"`; *expression*), default `[particles] weight` |
| `temperature` | Temperature of the particles (`"solid"` with `specific_heat`; *expression*), default `[particles] temperature`, else the gas temperature where each enters |
| `subgrid_dispersion` | `true`: its particles have [subgrid dispersion](guide/particles.md#subgrid-dispersion) (`"tracer"`), default `[particles] subgrid_dispersion` |

A size distribution is a table of (its parameters `size`, `spread`, `median`, `sigma`,
`exponent`, `min` and `max` are *expressions*, but not those of `"table"`):

| Key | Description |
|---|---|
| `diameter.distribution` | `"rosin_rammler"` (`size` X, `spread` q: 1 - F = exp(-(d/X)^q)), `"log_normal"` (`median`, `sigma` of ln d), `"nukiyama_tanasawa"` (`size` X, `spread` q, `exponent` p: f ~ d^p exp(-(d/X)^q)), `"uniform"` (`min`, `max`) or `"table"` (`diameters` and `pdf`, linear between them). Required |
| `diameter.basis` | `"number"` (the PDF of the particles' diameters) or `"mass"` (of their mass). Required |
| `diameter.min`, `diameter.max` | Diameters it is clipped to, default the 1e-9 and 1 - 1e-9 quantiles of the distribution in its basis (the support of `"uniform"` and `"table"`) |
| `diameter.size`, `diameter.spread` | (`rosin_rammler`, `nukiyama_tanasawa`) Size X and spread q |
| `diameter.exponent` | (`nukiyama_tanasawa`) Exponent p |
| `diameter.median`, `diameter.sigma` | (`log_normal`) Median diameter and the standard deviation of ln d |
| `diameter.diameters`, `diameter.pdf` | (`table`) Diameters, increasing, and the PDF at each |

### `[[particles.walls]]`

How solid particles interact with walls and symmetry planes, per boundary zone
([Solid particles](guide/particles.md#solid-particles)); by default they
rebound elastically.

| Key | Description |
|---|---|
| `zones` | Wall or symmetry boundary zones. Required |
| `interaction` | `"rebound"` or `"stick"` (removed, counted as deposited), default `"rebound"` |
| `restitution` | Normal restitution coefficient in [0, 1] (rebound), default 1 |
| `tangential_restitution` | Tangential restitution coefficient in [0, 1] (rebound), default 1 |

### `[[particles.quantities]]`

A value each particle follows along its path
([Per-particle quantities](guide/particles.md#per-particle-quantities)).
Expressions read `x`, `y`, `z`, `t`, the gas at the particle (`RHO`, `U_X`,
`U_Y`, `U_Z`, `P`, `T` for a single gas and droplets), the particle velocity `V_X`, `V_Y`,
`V_Z`, temperature `T_P` and diameter `D_P`, the quantities before this one, and `in(name)` of a region of
`[regions]`. Give exactly one of `integral`, `max`, `min`, `first_time`,
`winding`.

| Key | Description |
|---|---|
| `name` | Its name, an uppercase field name (`[A-Z][A-Z0-9_]*`) other than the variables in any case, e.g. `TURNS`. Required |
| `integral` | Expression whose time integral along the path it is, at the time integrator's order |
| `max`, `min` | Expression whose largest (smallest) value at the steps' starts it is |
| `first_time` | Condition: the first step start's `t` at which it holds, `nan` until then |
| `winding` | Table `point`, `axis` (3D only): the signed turns about the axis through the point |
| `while` | Condition gating the quantity: it integrates or samples only where this holds, default none |

### `[[particles.probes]]`

Statistics of particle expressions over the particles in a region
([Particle probes](guide/particles.md#particle-probes)): per row `step`, `t`,
`COUNT`, and each field's `MEAN_`, `STD_`, `MIN_` and `MAX_`.

| Key | Description |
|---|---|
| `name` | Its name. Required |
| `region` | A filled region of primitives that does not move, or its name, default every particle |
| `fields` | Expressions as in `[[particles.quantities]]`, the quantities among their variables, default none (the count only) |
| `interval` | Steps between rows, default 1 |
| `file` | Its CSV file, default `particle_probe_<name>.csv` |

### `[[particles.crossings]]`

The particles leaving through a boundary zone, once each, or crossing a
surface, at each crossing ([Particle crossings](guide/particles.md#particle-crossings)):
per row `step`, `t` (of the crossing), `id`, the crossing point `x`, `y`, (`z`),
for a surface `DIRECTION`, then the fields. At most 8 entries.

| Key | Description |
|---|---|
| `name` | Its name. Required |
| `region` | A boundary zone (by name) particles leave through, or a surface (a curve in 2D) of regions of shapes that does not move: the boundary of a filled region, clipped to at most 2 others (`intersection`, `difference`), at most 8 pieces over every entry. Required |
| `fields` | Particle variables (`RHO`, `U`, `P`, `T`, `V`, `T_P`) and names of `[[particles.quantities]]`, vectors by name, default none |
| `file` | Its CSV file, default `particle_crossings_<name>.csv` |

### `[[particles.fluxes]]`

The particles crossing a surface or leaving through a boundary zone, counted
per interval ([Particle fluxes](guide/particles.md#particle-fluxes)): per row
`step`, `t`, `t_start` (the start of the interval), `PARCELS_OUT`,
`PARCELS_IN`, `PARCELS_NET`, and for solid particles of one weight and diameter (seeded, not droplets)
`PARTICLES_OUT`, `PARTICLES_IN`, `PARTICLES_NET`, `MASS_OUT`, `MASS_IN`,
`MASS_NET`, `MASS_RATE`. At most 8 entries.

| Key | Description |
|---|---|
| `name` | Its name. Required |
| `region` | As in `[[particles.crossings]]`: a boundary zone (by name) or a surface of regions of shapes that does not move; its pieces count toward the 8 of `[[particles.crossings]]`. Required |
| `interval` | Steps between rows, default 1 |
| `file` | Its CSV file, default `particle_fluxes_<name>.csv` |

### `[[particles.trajectories]]`

A subset of the particles at the start and every `interval` or `time_interval`
([Particle trajectories](guide/particles.md#particle-trajectories)): per row
`step`, `t`, `id`, the position `x`, `y`, (`z`), then the fields, sorted by
step and id. At most 8 entries.

| Key | Description |
|---|---|
| `name` | Its name. Required |
| `interval` | Steps between outputs; give it or `time_interval` |
| `time_interval` | Simulated time between outputs; give it or `interval` |
| `fraction` | The share of the particles followed, by a hash of their ids, in (0, 1], default 1 |
| `region` | Follow the particles seeded inside this filled region of shapes (by name or inline) that does not move, default every particle |
| `fields` | Particle variables (`RHO`, `U`, `P`, `T`, `V`, `T_P`) and names of `[[particles.quantities]]`, vectors by name, default none |
| `file` | Its CSV file, default `particle_trajectories_<name>.csv` |

## `[[triggers]]`

A condition on the run and what to do once it holds, evaluated after every
step ([Triggers](guide/running.md#triggers)). Each number a condition compares
`t` with is a time a step lands on.

| Key | Description |
|---|---|
| `when` | Condition: a kexpr expression of `t`, `step`, `dt`, `wall` (seconds since the solver started) and the latest monitored values, `integrals_<column>`, `forces_<zone>_<column>`, `<probe>_<REDUCTION>_<variable>`, for probes of one point `<probe>_<variable>`, and the values of `[statistics.convergence]`, `convergence_<column>`, and reductions over a region, `<reduction>(<field>, "<region>")` (`integral`, `mean`, `favre`, `min`, `max`, `rms`), e.g. `max(T, "domain")`; true when not 0. Required |
| `do` | An action or a list of them: `"stop"` (restart and final output, exit status 0), `"checkpoint"` (a restart), `"write <prefix>"` (that `[[write_data]]` entry now), `"start statistics"` (the `[statistics]` averages start then; `t_start` must not be set), `"stop statistics"` (they keep their values from then on), `"log <message>"` (a line of the log, `{<name>}` replaced by that value), `"set <key>=<value> ..."` (as `mallard ctl set`). Required |
| `name` | Name in the log, the run record and restart files (letters, digits, `_`), default `trigger_<index>` |
| `for` | Simulated time the condition must hold before it fires, default 0 |
| `repeat` | `true` fires again each time the condition turns true after being false; default `false` (once) |

```toml
[[triggers]]
name = "hot"
when = "combustor_MAX_T > 2500"
do = ["checkpoint", "stop"]
```

## `[source]`

Optional source terms, added per unit volume.

| Key | Description |
|---|---|
| `gravity` | `[g_x, g_y]` (`[g_x, g_y, g_z]` in 3D); adds `rho g` to the momentum and `rho u . g` to the energy equation |
| `rho`, `rhou`, `rhoE` | Expressions (default none) for the mass, momentum and energy sources, as in `[[sources]]` without a region (they read the same variables) |
| `rhoY` | (mixtures) Table of species partial-density sources, as in `[[sources]]` |
| `time_dependent` | Ignored, with a warning: expressions of `t` are re-evaluated at every stage on the device, others once (Mallard 0.8 and earlier evaluated every expression once unless this was `true`) |
| `mass_flow` | `[m_x, m_y]` (`[m_x, m_y, m_z]` in 3D): hold the volume average of `rho u` along this vector at its magnitude with a uniform body force `f` per unit volume along it (constant mass flow, e.g. a periodic channel). At every Runge-Kutta stage `f` cancels the rate of change of that average from all other terms (one global sum, exact, so the same on any number of ranks) and closes any remaining gap within the time step, so a flow started at the target stays there to rounding. The energy gains the force's work `f . u`. |

The scheme is not exactly well balanced: hydrostatic states carry small spurious velocities (about 1e-4 of the sound speed on a 32x32 mesh) that vanish at second order under refinement. Wall and symmetry ghost states continue the hydrostatic pressure gradient.

## `[frame]`

Optional: solve in a frame rotating at a constant angular velocity. Velocities
everywhere in the input (initial state, walls, inflows) and in the output are
relative to the frame (boundary velocities may be given in the laboratory
frame with [`frame = "absolute"`](#values); the derived output fields
`U_ABS_X`, `U_ABS_Y`, `U_ABS_Z` and `ROTHALPY` are absolute); walls without `u` turn with it. The momentum gains the
Coriolis and centrifugal forces `-2 rho Omega x u + rho a_c`,
`a_c = -Omega x (Omega x r)`, and the energy their work `rho u . a_c`; wall and
symmetry ghost states continue the centrifugal pressure gradient. Not available
with `axisymmetric`; particles feel its Coriolis and centrifugal forces. Guide: [rotating frame](guide/sources.md#rotating-frame).

| Key | Description |
|---|---|
| `angular_velocity` | Angular velocity (rad/s): in 2D a number, about the z axis (counterclockwise for positive values); in 3D `[w_x, w_y, w_z]`, right-handed about its direction. Required |
| `origin` | A point of the rotation axis, `[x, y]` (`[x, y, z]` in 3D); default the origin |

```toml
[frame]
angular_velocity = [0.0, 0.0, 314.159]  # 3000 rpm about z
origin = [0.0, 0.0, 0.0]
```

## `[[sources]]`

Source terms per unit volume (or integrated totals over a region), any number
of them, added up with `[source]`. Each is evaluated on the device: entries of
position alone once, entries of `t`, the solution or domain averages at every
Runge-Kutta stage, in one kernel without host round trips (steps stay CUDA
graphs; domain averages add an exact global sum per stage, on the device).

| Key | Default | Description |
|---|---|---|
| `name` | `sources[i]` | Name in the terminal output |
| `type` | none | A source type of a [plugin](guide/plugins.md) the input loads (`plugins`): the entry's other keys are the plugin's, and `region`, `total` and the expressions do not apply. None: a source of the expressions below |
| `region` | everywhere | A [region](#regions), or the name of one in [`[regions]`](#named-regions-regions): the values are multiplied by each cell's volume fraction of it. It must fill space (a volume; an area in 2D) |
| `total` | `false` | `true`: the values are integrated rates over the region (kg/s, N, W; per unit depth in 2D, per radian in axisymmetric runs), spread over it in proportion to the volume fraction, so that their integral is exact on any mesh (for a moving region, at each stage); they may then depend on `t` and `copy` only |
| `rho`, `rhou`, `rhoE` | none | Mass, momentum (one per component) and energy sources: numbers, quantities with units (`rhoE = "5 MW/m^3"`, with `total`: `"50 W"`) or expressions (in SI units) |
| `rhoY` | none | Mixtures: table of species partial-density sources, e.g. `{H2 = "1e-3"}`; the mass source `rho` is their sum (and `rho` itself is not allowed) |

Expressions ([syntax](guide/expressions.md)) read the variables `x`, `y`, `z`, `t`,
`rho`, `u_x`, `u_y` (3D: `u_z`), `p`, `T`, for mixtures `Y_<species>` and
`X_<species>` (characters other than letters, digits and `_` in species names
become `_`), and the domain averages (volume-weighted over the whole mesh)
`mean_rho`, `mean_rhou_x`, `mean_rhou_y` (`mean_rhou_z`), `mean_rhoE` and
`mean_ke` (of `rho |u|^2 / 2`), and `copy`, the index of the copy of a region
with `repeat` (each copy then has its own term, and a total its own share).
Values are taken at cell centroids, from the cell averages. Domain averages and the region integrals for totals are the
same bit for bit on any number of ranks or threads.

Sources of the solution are explicit: a source that relaxes a quantity at rate
`k` (`-k (q - q_ref)`, or linear forcing with rate `A`) needs `k dt` below
about 2.5 with SSPRK3 and 2.8 with RK4 (the real-axis stability limits), and
in practice well below 1 to stay accurate; Mallard does not limit the time
step for them.

`[[write_data]]` can write the total sources per unit volume as
`SOURCE_RHO`, `SOURCE_RHOU_X`, ..., `SOURCE_RHOE` and `SOURCE_RHOY_<species>`.

```toml
# 50 W released in a sphere of radius 2 mm during the first 0.1 ms, exactly
[[sources]]
name = "igniter"
total = true
rhoE = "t < 1e-4 ? 50 : 0"
region = {type = "sphere", center = [0, 0, 0], radius = 2e-3, edge = 5e-4}

# Linear forcing of turbulence holding k = 0.125 (see examples/forced_isotropic_turbulence)
[[sources]]
rhou = ["10 * (0.125 - mean_ke / mean_rho) / (mean_ke / mean_rho) * rho * u_x", "...", "..."]
```

## Regions

Regions select parts of space in `[[sources]]`, `[[sponges]]`,
`[[initialize.regions]]`, `[[probes]]` and `[[write_data]]`, and their surfaces are the curved
walls of [`[[mesh.curved]]`](#curved-boundaries-meshcurved) (explained with figures in the
[geometry guide](guide/geometry.md#regions)). Each `region` key takes a table,
or the name of a region defined once in [`[regions]`](#named-regions-regions)
or of a [region of the mesh](#regions-of-the-mesh). A region is a primitive, a
boolean of regions, or the boundary or interior of a region, each with optional
transforms, nested to any depth. Each `type` has one dimension: filled regions
(volumes in 3D, areas in 2D), surfaces (3D), curves, or points. `sphere`,
`ellipsoid`, `cylinder`, `cone`, `torus`, `half_space`, `implicit` and `box`
(3D) are filled, as are `disk`, `annulus`, `rectangle` and `polygon` in 2D;
in 3D these four are flat surfaces, and `circle` and `ellipse` are curves in
both. Sources, sponges and region probes take filled regions; a region of
another dimension is an error naming the one needed. Filled regions of
primitives have a signed distance (negative inside) that never exceeds the
distance to their surface, which gives smooth edges their width and lets cell
volume fractions skip cells away from the surface. Volume fractions are cell
averages of the region's indicator over each cell's triangles (2D) or
tetrahedra (3D): cut exactly along flat faces (without a smooth edge, and
unless faces smaller than a cell need more cuts than a cell allows), and
elsewhere sampled, subdivided where the surface or the smooth edge crosses
them; cells entirely inside get exactly 1. In 2D, filled regions are the z = 0
slices of the 3D primitives (`z` components may be left out). Lengths take
units (`radius = "5 mm"`) and angles are in degrees unless given a unit;
`axis`, `normal`, `reference`, `axes` and `scale` are plain numbers.

| `type` | Keys | Region |
|---|---|---|
| `sphere` (2D: also `disk`) | `center`, `radius` | filled |
| `ellipsoid` | `center`, `semi_axes` | filled: semi-axes along x, y, z (orient with `rotate`); in 2D its slice is the area inside an ellipse |
| `cylinder` | `center`, `axis` (default z in 2D), `radius`, `inner_radius` (default 0: solid), `length` (default infinite) | filled: annular with `inner_radius`; centered on `center` along `axis` |
| `annulus` | `center`, `radius`, `inner_radius`; 3D: `normal` | 2D: filled ring; 3D: flat ring of normal `normal` (the solid one is a `cylinder` with `inner_radius`) |
| `cone` (`frustum`) | `base` (center of the base), `axis` (toward the top), `length`, `base_radius`, `top_radius` (default 0) | filled |
| `box` (3D) | `center`, `size` (edge lengths) | filled, axis-aligned before `rotate` |
| `rectangle` | 2D: `center`, `size`; 3D: `center`, `normal`, `size = [a, b]`, `reference` | 2D: filled; 3D: flat, `a` along `reference` and `b` along `normal x reference` |
| `disk` | `center`, `radius`; 3D: `normal` | 2D: filled (a `sphere`); 3D: flat |
| `polygon` | `vertices` = `[[x, y], ...]` (3D: `[[x, y, z], ...]` in one plane) | 2D: filled, simple; 3D: flat, its normal by the right-hand rule along the vertices |
| `circle` | `center`, `radius`; 3D: `normal`, `reference` | closed curve |
| `ellipse` | `center`, `semi_axes = [a, b]`; 3D: `normal`, `reference` | closed curve, `a` along x (3D: `reference`) |
| `torus` | `center`, `axis` (default z in 2D), `major_radius`, `minor_radius` | filled |
| `half_space` | `point` (default origin), `normal` | filled: the side `(x - point) . normal < 0` |
| `implicit` | `f`, an expression in `x`, `y`, `z` | filled: `f < 0`. Smooth edges are in units of `f` (exact when `f` is a distance, e.g. `"sqrt(x^2 + y^2) - 1"`) |
| `stl`, `obj` | `file`: an STL (binary or ASCII) or OBJ file, its path relative to the directory the run starts in (required); `units`: the unit of length of its coordinates, `"m"`, `"mm"`, `"in"`, ... (required unless the file states it: `units = mm` or `units: mm` in a binary STL header, an ASCII STL `solid` line or an OBJ file's leading comments; a `units` that disagrees with the file is an error) | filled: inside the file's closed surface, which must be watertight and manifold; cavities and separate bodies allowed, not crossing each other; in 2D its section by z = 0 ([Regions from CAD surfaces](guide/geometry.md#regions-from-cad-surfaces)). With `filled = false`, the surface itself; an open one (edges of one triangle only) is a surface (2D: curve) only, facing as its first triangle by the right-hand rule ([Open surfaces from CAD](guide/geometry.md#open-surfaces-from-cad)) |
| `where` | `condition`: comparisons (`<`, `<=`, `>`, `>=`) of expressions in `x`, `y`, `z`, `t` and the solution's `RHO`, `U_X`, `U_Y`, `U_Z` (3D), `P`, `T`, `Y_<species>`, `MACH`, `H`, `X_<species>`, `VORTICITY` (3D: `VORTICITY_X`, `_Y`, `_Z`) and `Q_CRITERION` (SI units), joined by `and`, `or`, `not` and parentheses, e.g. `"T > 1500 and Y_OH > 1e-3"` | filled: where the condition holds on the solution ([Regions defined by the solution](guide/geometry.md#regions-defined-by-the-solution)) |
| `isosurface` | `field`: one of the variables of `where`; `value`, in the field's units (`"1500 K"`) | surface (2D: curve) where `field` equals `value`, facing toward increasing `field` (`flip = true`: decreasing): the boundary of `{type = "where", condition = "<field> < <value>"}` |
| `union`, `intersection` | `regions` = `[{...}, ...]` | of regions of one dimension; an `intersection` of one surface or curve with filled regions clips it |
| `difference` | `a` and `b` (or `regions`, the first minus the others) | `a` without `b`: filled regions, or a surface or curve `a` clipped to outside filled ones |
| `boundary` | `of`: a region or its name | one dimension lower: a filled region's closed surface (2D: curve), a flat surface's edge curve, the edges of open boundary zones |
| `interior` | `of`: a closed surface (2D: a closed curve) or its name | the filled region it encloses |

The keys of a region, by `type` above:

| Key | Description |
|---|---|
| `type` | The kind of region: a primitive, a boolean, `boundary` or `interior`, or `where` or `isosurface` (table above) |
| `center` | Center [m] of a `sphere`, `ellipsoid`, `cylinder`, `annulus`, `box`, `rectangle`, `disk`, `circle`, `ellipse` or `torus` |
| `radius` | Radius [m] of a `sphere`, `cylinder`, `annulus`, `disk` or `circle` |
| `inner_radius` | Inner radius [m] of a `cylinder` (default 0: solid) or `annulus` |
| `length` | Length [m] of a `cylinder` (default infinite) or `cone` along its axis |
| `size` | Edge lengths [m] of a `box` or `rectangle` |
| `axis` | Axis of a `cylinder`, `cone` or `torus` (default z in 2D) |
| `normal` | Normal of a 3D flat surface or curve, or of a `half_space` |
| `reference` | (3D flat surfaces and curves) A vector not along `normal` giving the first in-plane axis (below) |
| `point` | A point [m] of a `half_space`'s plane (default the origin) |
| `bounds` | (`cut_plane` of `[[write_data]]`) `[[lo...], [hi...]]` [m]: keeps the part of the plane inside that box |
| `semi_axes` | Semi-axes [m] of an `ellipsoid` or `ellipse` |
| `base`, `base_radius`, `top_radius` | Center of the base [m] and the radii [m] of a `cone` (`top_radius` default 0) |
| `major_radius`, `minor_radius` | Radii [m] of a `torus` |
| `vertices` | Vertices [m] of a `polygon` |
| `f` | (`implicit`) Expression in `x`, `y`, `z` that is negative inside |
| `file`, `units` | (`stl`, `obj`) The surface file and the unit of length of its coordinates (both required) |
| `condition` | (`where`) Comparisons of expressions of the solution that hold inside |
| `field`, `value` | (`isosurface`) The variable of `where` and the value [its units] of the surface |
| `regions` | (`union`, `intersection`, `difference`) The regions combined, tables or names |
| `a`, `b` | (`difference`) The region and what is taken out of it |
| `of` | (`boundary`, `interior`) The region whose boundary or interior it is, a table or a name |
| `edge` | (outermost filled region of primitives) Width [m] of a smooth edge (default 0: sharp; below) |
| `filled` | (filled regions and flat surfaces) `false`: the region's boundary instead (default `true`; below) |
| `flip` | (surfaces and curves) `true` reverses the side they face (below) |
| `resolution` | (extracted surfaces and curves) Halvings of each cell's triangles (tetrahedra) where they cross it (below) |
| `repeat.count` | Copies of `repeat` |
| `repeat.translate` | Translation of each copy of `repeat` from the one before |
| `repeat.rotate`, `repeat.pivot` | Rotation of each copy of `repeat` from the one before, and its center (default the origin) |

`reference` (3D flat surfaces and curves) is any vector not along `normal`;
its part in the plane is the first in-plane axis (default: the axis of x, y, z
least aligned with `normal`).

The parts of a boolean (the entries of `regions`, `a` and `b`) and `of` may be
names of `[regions]` or of the mesh too.

The parts of a boolean (the entries of `regions`, `a` and `b`) may be names of
`[regions]` too.

Any region, primitive or boolean, may also have, applied in this order:

| Key | Description |
|---|---|
| `scale` | A number, or one factor per axis; about `pivot` |
| `rotate` | 3D: `{axis = [...], angle = degrees}` or `{axes = [[...], [...], [...]]}` (the region's x, y, z axes in world coordinates, orthonormal and right-handed); 2D: an angle in degrees, counterclockwise; about `pivot` |
| `pivot` | Center of `scale` and `rotate` (default the origin) |
| `translate` | A displacement |
| `repeat` | Copies of the region (after its transforms), whose union it becomes: `{count = N, translate = [...]}` (copy `j` translated `j` times) or `{count = N, rotate = ..., pivot = [...]}` (rotated `j` times, `rotate` as above but an angle about an axis; `pivot` default the origin), or a list of them, which repeats the copies of the levels before it (copy `k` numbered with the first level listed fastest). Regions of primitives only; default none. [Arrays of copies](guide/geometry.md#arrays-of-copies) |

Centers, `point`, `base`, sizes (`radius`, `inner_radius`, `length`, `size`,
`base_radius`, `top_radius`, `major_radius`, `minor_radius`), `translate`,
`rotate` angles, `scale` and an implicit `f` may be expressions of `t` (time,
s): the region moves, placed where it is at each stage
([Moving regions](guide/geometry.md#moving-regions)). Filled regions move in
`[[sources]]`, `[[sponges]]`, `[[probes]]` and `[[write_data]]`, and surfaces,
curves and points in `[[probes]]` and `[[write_data]]`, extracted where they
are at each write; elsewhere a moving region is an error. On a mesh with
`[[periodic]]` boundaries, a region that crosses one wraps into the domain
([Periodic boundaries](guide/geometry.md#periodic-boundaries)).

Regions defined by the solution, `where` and `isosurface` and the booleans and
boundaries that use them, follow the solution: in `[[sources]]` and
`[[sponges]]` at every stage, in `[[probes]]` and `[[write_data]]` at every
write, and in `mallard post extract` on the state of the output it reads. They
take no transforms, `repeat` or `edge`; probes of `n_points` on isosurfaces,
`[[initialize.regions]]` and `[[initialize.data]]` are errors.

The outermost region may also have `edge`, the width of a smooth edge: the
indicator falls from 1 to 0 as the smoothstep `s^2 (3 - 2 s)` across the band
of that width centered on the surface (default 0, sharp), which keeps the
volume of a flat surface and changes that of a curved one by the band's second
moment (e.g. `pi R edge^2 / 5` for a sphere). `edge` needs a filled region of
primitives alone: on a surface, curve, or a region using regions of the mesh it
is an error.

Filled regions and flat surfaces may also have `filled` (default `true`):
`filled = false` is the region's boundary, the same as
`{type = "boundary", of = {...}}`: `{type = "sphere", ..., filled = false}` is
the sphere's surface (2D: its circle), `{type = "rectangle", ..., filled = false}`
in 3D its four edges. An `stl` or `obj` file of an open surface needs
`filled = false`, which is that surface itself (default `true`: an error, as it
has no inside). On a curve, `filled = false` is an error; take the
boundary of a region by name with `{type = "boundary", of = "<name>"}`.

| Region | `boundary` | `interior` |
|---|---|---|
| filled (volume; 2D: area) | its closed surface (2D: curve), facing out | error: already filled |
| closed surface (2D: closed curve), e.g. a sphere's surface, a `circle` in 2D | error: closed | the filled region it encloses |
| open surface (3D), e.g. `disk`, `rectangle` | its edge curve | error: not closed |
| open surface from an `stl` or `obj` file | error: not supported yet | error: not closed |
| closed curve in 3D, e.g. `circle` | error: closed | error: needs a surface |
| boundary zones | the zones' edges (2D: end points), if they are open; error if closed | the cells inside, if the zones are closed; error if open |

Surfaces and curves may also have `flip = true`, which reverses the side they
face (the direction 3D curves run), and `resolution` (default 3 in 2D, 2 in
3D, at most 8 in 2D and 5 in 3D): how many times each cell's triangles
(tetrahedra) are halved where an extracted surface or curve crosses them.
Orientation: closed surfaces (2D: curves) face out of what they enclose,
boundary zones out of the domain, flat surfaces along `normal`, 2D curves to
the right of travel, 3D curves counterclockwise about their `normal` (edges:
about the surface's); the subtracted part of a difference's boundary faces
into the subtracted region. `intersection` and `difference` of one surface or
curve with filled regions clip it: the parts inside them (outside the
subtracted ones), keeping its dimension and orientation; the surface or curve
comes first in a `difference`.

The surfaces of primitives (and 3D flat surfaces and curves) are exact (`stl`
and `obj`: their triangles; 2D: the segments of their section): their
parameters cut into patches about half a cell wide with Gauss points; planes,
boundary zones and the faces around regions of the mesh are cut or taken
exactly from the cells; boundaries of booleans and `implicit` regions are
extracted as the zero set of the signed distance, linear on the subdivided
simplices. Clipping regions cut exact surfaces at the roots of their signed
distance along the surface's parameters (high order: the Gauss points fill the
kept intervals), and other elements linearly between vertices (exact for
planes).

`interior` and `boundary` are inverses: the interior of a region's boundary is
the region. The boundary of a boolean with regions of the mesh is assembled
from its parts' boundaries (the part of each that bounds the whole); the
interior of boundary zones is the cells of each connected part of the mesh
whose centroid the zones' faces wind around.

```toml
# A tilted pipe wall with a hole drilled through it
region.type = "difference"
region.a = {type = "cylinder", center = [0, 0, 0], axis = [1, 1, 0], radius = 0.3, inner_radius = 0.2, length = 1.0}
region.b = {type = "cylinder", center = [0, 0, 0], axis = [0, 0, 1], radius = 0.05}
region.edge = 0.01
```

```toml
# A box rotated 30 degrees about z around its own center
region = {type = "box", center = [1, 0, 0], size = [0.4, 0.2, 0.2], pivot = [1, 0, 0], rotate = {axis = [0, 0, 1], angle = 30}}
```

Expressions in regions are those of every section:
[Expressions](guide/expressions.md).

### Regions of the mesh

```toml
# The mass of the whole domain, and the heat release in the mesh's cell zone "flame"
[[probes]]
name = "total"
fields = ["RHO"]
region = "domain"

[[sources]]
rhoE = "1 MW/m^3"
region = "flame"
```

Every mesh defines, without a `[regions]` entry:

| Name | Region |
|---|---|
| `domain` | every cell: the filled region of the whole domain |
| each boundary zone's name | its faces: a surface (2D: a curve), facing out of the domain |
| each cell zone's name | its cells: a filled region. Cell zones are Gmsh physical groups of cells (physical surfaces in 2D, volumes in 3D), Fluent cell zones, CGNS families of element sections, and OpenFOAM `cellZones` |

They are used by name like any region, also inside booleans and as `of`;
the fractions of their cells are exactly 0 or 1, so a boolean of one with
primitives has the primitives' fractions where it keeps them. A name in `[regions]` that is also one of these is an
error naming both, and so is a mesh whose cell zone is named like a boundary
zone or `domain` (rename one in the mesh file). Regions of the mesh take no transforms and no
`edge`, and need no use: an unused one is no error.

### Named regions: `[regions]`

```toml
[regions]
flame_zone = {type = "sphere", center = [0, 0, 0], radius = 0.02, edge = 0.004}
duct = {type = "cylinder", center = [0, 0, 0], axis = [1, 0, 0], radius = 0.05, length = 0.4}
core = {type = "difference", regions = ["duct", "flame_zone"]}

[[sources]]
total = true
rhoE = "2 kW"
region = "flame_zone"

[[probes]]
name = "flame"
fields = ["T"]
region = "flame_zone"
```

| Key | Description |
|---|---|
| `<name>` | A region of this name, a table as any `region` key takes ([Regions](#regions)) |

Each key of `[regions]` (equivalently a table `[regions.<name>]`) names a
region, which any `region` key, and any part of a boolean, may give by its
name instead of a table. A named region is read, and its volume fractions
computed, once for all the keys that name it. A name that is not defined is an
error listing the defined ones and the regions of the mesh, a named region whose parts name it again
(directly or through others) is an error naming the cycle, and a named region
nothing uses is an unused key. `edge` belongs to the outermost region: a named
region with `edge` may not be a part of a boolean.

## `[parallel]`

Used when Mallard runs on several MPI ranks (`mpirun -n N mallard -i input.toml`).

| Key | Description |
|---|---|
| `partitioner` | `multijagged` (default: cells split into equal slabs along x, each slab along y, and in 3D along z, with the number of pieces per axis that leaves the least area between the blocks of the mesh's bounding box; a box of cuboid cells gets cuboid parts), `hilbert` (cells split along a Hilbert curve of their centroids) or `graph` (dKaMinPar on the cell connectivity, minimizing the faces between ranks; needs a build with `Mallard_ENABLE_KAMINPAR`). Results are the same bit for bit |
| `particle_weight` | The cost of a particle relative to a cell in the partition of a run that restarts from a file with particles (default `0.1`, measured on CPUs: a particle's drag, walk and migration cost a tenth of a cell's step): each particle adds this many cells' weight to its cell, up to 1/32 of the average rank's weight, so that a dense spray spreads over the ranks; `0` weighs cells alone. Results are the same bit for bit ([details](guide/parallel.md#particles)) |
| `halo_exchange` | `nccl` (NCCL operations on the GPU's stream: no host synchronization per exchange; default when built with `Mallard_ENABLE_NCCL`) or `mpi` (nonblocking MPI; the default otherwise). Results are the same bit for bit |

## `[output]`

The run's terminal output, run record, run report and output files' writing.

| Key | Description |
|---|---|
| `check_interval` | Print a progress row every this many steps (default 1) |
| `run_log` | The machine-readable run record, one JSON record per line: a start record with the run block, a progress record per progress row, an output record per file written, warnings and errors, and an end record ([format](guide/output.md#run-record-mallardjsonl)). Appended to when the run starts from a restart file. `""` writes none. Default `"mallard.jsonl"` |
| `report` | The [run report](guide/output.md#run-report-reporthtml): one self-contained HTML page of the run (outcome, identity, configuration, health, plots of the monitors, cost, output index, divergence), built from the run's records and written at the first progress row, after each restart file and at the end, also of a run that stops, diverges or fails. Works with `run_log = ""` too. `""` writes none. Default `"report.html"` |
| `divergence_report` | Prefix of the [divergence report](guide/running.md#the-divergence-report) a run that diverges writes: `PREFIX.txt`, `PREFIX.json` and the snapshot of the failure's neighborhood `PREFIX_neighborhood_<step>.vtkhdf` (`.vtu` without HDF5); the report is printed and in the run record either way. `""` writes no files. Default `"divergence_report"` |
| `health` | Run health diagnostics at each progress row: admissibility margins, numerics and chemistry activity, output timings, the audit of numerical repairs and the conservation ledger, in the run record's progress records and a summary at the end of the terminal output ([details](guide/output.md#run-health)). Default `true` |
| `heartbeat_interval` | Wall time between the run log's `heartbeat` records, which tell a hung run from a slow one; one is written after the first step at least this long after the previous ([run health events](guide/output.md#run-health-events)). `0` writes none. Default `60` (seconds, or with a unit) |
| `steady_residual` | A run to a steady state: the residual (the change of the state over a step relative to the state, [`health.residuals`](guide/output.md#run-health)) at which it is converged, a `converged` event of the run log at the first progress row where every residual is at or below it, and `W-HEALTH-STALL` when it stops falling ([run health events](guide/output.md#run-health-events)). Needs `health`; the run goes on to its stop. Default none |
| `stall_steps` | With `steady_residual`: steps within which the largest residual must halve, else `W-HEALTH-STALL`. Default `10000` |
| `hash_mesh` | Record the SHA-256 of a mesh file (or directory) in the run block; `false` skips reading it again for very large meshes. Default `true` |
| `async` | `true` (default) writes the `[[write_data]]` files on background threads while the run continues; `false` writes them before the run goes on. When a file is due, its values are copied out (on several ranks, regrouped where the file needs it) and the run goes on; a writer's next file first waits for its previous one. The files are the same as without `async`, byte for byte. VTKHDF and HDF5 output on several ranks stays synchronous: parallel HDF5 calls MPI, which only the main thread does. The run waits for every file before it ends, also when it stops on an error |
| `io_threads` | Threads that copy out each snapshot and compress its files (default 1) |
| `reference` | `{rho, u = [...], p}`: the free stream of the [derived field](guide/output.md#derived-fields) `CP`, and the default `reference` of every `[[probes]]` entry's `CF` and `CP` (a probe's own replaces it). Default none: `CP` is then an error that asks for it |
| `write_stencils` | Path of an HDF5 file of every cell's reconstruction stencils as the run builds them, written once at the setup ([layout](guide/output.md#mesh-and-stencil-fields)). Needs HDF5. Default none: no stencil file |

### `[output.mixture]`

Gas mixtures: what the [mixture fields](guide/output.md#mixture-fields) `MIXTURE_FRACTION`, `PROGRESS_VARIABLE`, `FLAME_INDEX` and `SCALAR_DISSIPATION` are relative to. Every key is optional; a field whose input is missing is an error that names the key.

| Key | Description |
|---|---|
| `fuel`, `oxidizer` | The two streams of Bilger's mixture fraction, both or neither: a composition (`{X = {CH4 = 1}}`, `{Y = {...}}`, numbers) or the name of a `[[boundaries]]` entry whose uniform `X` or `Y` they take (`"fuel_inlet"`) |
| `fuel_species`, `oxidizer_species` | The species of the flame index. Default: with the streams, the most abundant species of the fuel stream with C or H, and of the oxidizer stream with O and neither C nor H (`CH4` and `O2` of methane and air) |
| `progress` | `{species = [...], burnt = ...}`: c = the sum of the species' mass fractions divided by `burnt` (default 1: the raw sum); or `{T_unburnt = ..., T_burnt = ...}`: c = (T - T_unburnt) / (T_burnt - T_unburnt) |
| `progress.species` | The species whose mass fractions sum to the progress variable |
| `progress.T_unburnt`, `progress.T_burnt` | Temperatures of the unburnt and burnt gas, from which the progress variable is the reduced temperature |

The run's summary reports the size of the files written and the time spent writing them (in the background with `async`); `output` in its wall time is what the run waited for.

Each progress row shows the step, time `t`, time step `dt`, the fraction of the run done (by
whichever of `n_steps`, `t_stop` and `t_wall_stop` comes first), the time-stepping wall time
per step, the throughput in cell updates per second, the estimated time remaining, the minimum
density and pressure, the maximum Mach number, with TENO the percentage of troubled cells, and
the files written since the previous row; a row under the column names gives their units
([Terminal output](guide/output.md#terminal-output)). The run ends with a summary of wall
time (setup, time stepping, step graph capture, diagnostics, output), average throughput over time stepping and the files written.

Only rank 0 prints, except for errors, which go to stderr from any rank and carry the rank in
parallel runs. Output on a terminal is colored unless `NO_COLOR` is set (`CLICOLOR_FORCE=1`
forces color, e.g. under `mpirun`); logs written to files are plain ASCII.

## `[[write_data]]`

Snapshots of the solution (one entry per series of files) and restart files.

| Key | Description |
|---|---|
| `prefix` | Output path prefix; directories are created as needed |
| `format` | Which to choose: [output](guide/output.md#which-format). `vtkhdf` (default: VTK's HDF5 format, see below; ParaView 5.12+, PyVista, the [Python package](guide/python.md), h5py), `vtu` (with a `.pvd` series next to it; any VTK XML reader, e.g. Tecplot, and builds without HDF5), `xdmf` (XDMF indexes over HDF5 files, see below; VisIt, meshio, ParaView of any version) or `restart`. `hdf5`, the name of `xdmf` before 0.10.0, is an error (VTKHDF is HDF5 too); `mallard input upgrade` rewrites it to `vtkhdf`. Builds without HDF5, or without parallel HDF5 on several ranks, default to `vtu` with a warning; meshes with [polyhedral cells](guide/meshes.md#polyhedral-cells) default to `vtu` and take `vtu` or `restart` only |
| `series` | (`vtkhdf`) `true` (default): a file per snapshot, `PREFIX_NNNNNN.vtkhdf`, written once, its mesh arrays linked to `PREFIX_mesh.vtkhdf`, and the series file `PREFIX.vtkhdf` (VTKHDF temporal data: HDF5 virtual datasets over the snapshots' files), which a restarted run continues after its snapshots up to the restart time; `false`: each snapshot whole, `PREFIX_NNNNNN.vtkhdf`, indexed by `PREFIX.vtkhdf.series`, for scripts that take one snapshot file at a time or move or delete snapshots as they go |
| `interval` / `time_interval` | Write every this many steps / this much simulation time (exactly one). With `time_interval` the time step is shortened to land on each output time. |
| `fields` | (`vtkhdf`, `vtu`, `xdmf`) Any of `RHO`, `RHOU_X`, `RHOU_Y`, (3D) `RHOU_Z`, `RHOE`, `U_X`, `U_Y`, (3D) `U_Z`, `P`, `T`, `H`, `CFL`, `MACH` (with each cell's frozen gamma for mixtures), the vectors `RHOU` and `U` (written with 3 components, zero z in 2D), `VORTICITY` (3D: the vector of `VORTICITY_X`, `VORTICITY_Y`, `VORTICITY_Z`; 2D: the scalar dv/dx - du/dy), `Q_CRITERION` (the Q-criterion: half the squared norm of the rotation rate minus that of the strain rate, with the hoop strain in axisymmetric runs; called `Q` before 0.10.0, which is now an error), `LAMBDA2` (the middle eigenvalue of S² + Ω², negative in vortex cores) and `SCHLIEREN` (the density gradient magnitude, kg/m⁴), with the gradients of the `[integrals]` monitor (TENO reconstruction polynomials, else least squares; see [derived fields](guide/output.md#derived-fields)), with TENO `TENO_SIGMA` (the troubled-cell indicator; stencil selection is active where it exceeds `troubled_threshold`), and for mixtures `Y_<species>`, `X_<species>` and `RHOY_<species>` (with `navier_stokes` also `MU`, `LAMBDA` and the diffusion coefficients `D_<species>`, and with `soret` the thermal diffusion coefficients `DT_<species>` [kg/(m s)]; with `[chemistry]` also `HRR`, `CHEM_COST` and the mass production rates `OMEGA_<species>` [kg/(m³ s)]; with `[radiation]` also `QRAD` [W/m³]), with `[[sources]]` (or `[source]` expressions) `SOURCE_<conservative>` and `SOURCE_RHOY_<species>`, the sources per unit volume, and `P_MAX`, the largest pressure of each cell at the end of any step so far (a numerical soot foil of detonation cells; restart files then carry it, so it continues across restarts), the `[statistics]` averages `MEAN_<A>`, `COV_<A>_<B>` and `PHASE_<bin>_<A>`, and the [mesh and stencil fields](guide/output.md#mesh-and-stencil-fields) `NON_ORTHOGONALITY`, `SKEWNESS`, `ASPECT_RATIO`, `VOLUME_RATIO` and `STENCIL_SIZE`, `STENCIL_SECTORS`, `STENCIL_DEGREE`, `STENCIL_CONDITION`, `STENCIL_WALL`, `STENCIL_SEAM`, `STENCIL_PARTITION`, and the [structured fast path](guide/performance.md#structured-fast-path)'s `STRUCTURED_BLOCK` (-1 outside the blocks), `BLOCK_PATH` and (TENO) `TENO_TABLE_GROUP` (-1 with other reconstructions). A trailing `*` selects every field with that prefix, e.g. `Y_*`; `mallard list fields input.toml` lists those of a case |
| `region` | (`vtkhdf`, `vtu`) Default none, the whole mesh. A [region](#regions), inline or by name, whose snapshot to write instead: a filled region (an area in 2D) writes the cells it covers, with only their nodes, and `REGION_FRACTION`, each cell's volume fraction of it (a [moving](guide/geometry.md#moving-regions) one, or one [defined by the solution](guide/geometry.md#regions-defined-by-the-solution), the cells it covers at each write); a boundary zone (by name), another surface, curve or points of a region (one sample at each of its [elements](guide/geometry.md#surfaces-and-curves-on-a-mesh)) or a probe type as a region (`cut_plane`, `line`, ...) writes the point values a `[[probes]]` entry with `sampling = "point"` writes there, as one `PREFIX.vtkhdf` PolyData of every snapshot (`vtkhdf`) or `PREFIX_NNNNNN.vtp` files and `PREFIX.pvd` (`vtu`): the `[[probes]]` `fields` as point values, any other variable as the value of each sample's cell; `"domain"` is the whole mesh. Every region is written at the end of the run too. Not for `xdmf` |
| `particle_fields` | (`vtkhdf`, with `[particles]`) The [particles](guide/output.md#particle-snapshots) at each snapshot, with their positions and `ID`: variables of particle expressions (`RHO`, `U`, `P`, `T` of the gas at each particle; `V`, `T_P`, `D_P`), `M_P` of droplets, and names of `[[particles.quantities]]`; vectors by name (`U`, `V`), with 3 components. Default none. With `region`, the particles in it, a volume of primitives that does not move. An entry needs `fields` or `particle_fields`, or both |
| `particles` | (with `fields` and `particle_fields`) `combined` (default): the series file `PREFIX.vtkhdf` indexes the mesh and the particles as two blocks, a VTKHDF `PartitionedDataSetCollection` that ParaView 6.0+ reads; `separate`: the mesh's series `PREFIX.vtkhdf` and the particles' `PREFIX_particles.vtkhdf`, for ParaView 5.12+; with `series = false` always separate |
| `regions` | (`vtkhdf`, `vtu`) Instead of `region`: a list of regions, each written as `region` writes it, to `PREFIX_<name>` (a named region or zone) or `PREFIX_<index>` (inline, from 0) |
| `high_order` | (`vtkhdf`, `vtu`, the whole mesh, TENO) Also write the [high-order view](guide/output.md#high-order-view), `PREFIX_high_order...` in the same format and layout: each cell a VTK Lagrange cell (pyramids two tetrahedra) of the degree of the reconstruction polynomials (order 3: quadratic), its nodes holding the requested fields from them (in troubled cells from the polynomial the stencil selection chooses for the whole cell), on the exact shape of curved boundaries, the other fields as cell data; the solution files are unchanged; with `continuity = "C0"`, the cells' coincident nodes one point, the average of their polynomials there. `false`: the cell values alone. `true` is an error with MUSCL or first order and without a field of the state (`RHO`, `U`, `P`, `T`, `MACH`, ...), and the key is one on other formats and volume regions. On a boundary zone, cut plane, or surface or curve of `[regions]` (TENO): write each element as a [Lagrange cell](guide/output.md#surfaces-from-the-polynomials) of the polynomials' degree, its nodes holding their values and the fields of their derivatives, `false` one value per element; `true` is an error on points, lines and resampled surfaces. Default: on where it applies (a whole-mesh `vtkhdf` or `vtu` entry of a TENO run with a field of the state, and those regions of a TENO run), off elsewhere |
| `continuity` | (`vtkhdf`, `vtu`, `xdmf`; the whole mesh, a volume region, an `isosurface`, a `cut_plane`, a shape with `filled = false`, or a boundary zone) `"discontinuous"` (default): each element from its own cell's reconstruction, as written so far. `"C0"`: the [C0 projection](guide/output.md#continuous-surfaces): the reconstruction's polynomials averaged over the cells sharing each mesh node (and, with TENO, points inside the crossed edges, for the polynomials' degree), across periodic boundaries too, the surface cut from that continuous field (a shape's from its exact distance, a bounded cut plane clipped to its box), watertight with shared vertices, the fields of the reconstruction as point data there, a `NORMAL` per vertex, cell fields as cell data, and the file labeled `continuity = "C0"`. Of the whole mesh and volume regions, the fields of the reconstruction as point data at the mesh nodes ([continuous volumes](guide/output.md#continuous-volumes)), the mass fractions `Y_*` among them (from the species' reconstruction; in TENO's troubled cells its stencils chosen once per cell, an approximation where the step's faces choose differently; they can leave [0, 1] slightly), cell fields as cell data. Of a boundary zone, the average of its faces' boundary states at each node they share ([continuous boundary zones](guide/output.md#continuous-boundary-zones)), a no-slip wall's velocity zero there. With TENO, the [high-order view](guide/output.md#continuous-volumes) welded: the cells' coincident nodes one point, the average of their polynomials there. On meshes with curved cells, the nodes of curved cells lie on their exact shape, a welded point where its lowest-numbered cell places it; isosurfaces, cut planes, and shapes are cut from the curved cells' straight versions. `"C0"` is an error on other regions and in restart files. Default: `"discontinuous"` |
| `compression` | `none` (default) or `zlib`, lossless: VTU arrays are compressed as ParaView's `vtkZLibDataCompressor` reads them (needs `Mallard_ENABLE_ZLIB`); VTKHDF and XDMF's HDF5 datasets are chunked, byte-shuffled and deflated (HDF5's standard filters, which every HDF5 reader has); restart files become version 5 (6 with averaged spectra), each variable in byte-shuffled, deflated chunks (`Mallard_ENABLE_ZLIB` to write and to read them), and restart bitwise like uncompressed ones. Filled regions only: boundary zones and other regions of lower dimension are written uncompressed |
| `relative_error` | (`vtkhdf`, `vtu`, `xdmf`, with `compression = "zlib"`) Error bound of lossy compression: each cell value is rounded to the fewest mantissa bits that keep it within this relative error of itself (\|x′ − x\| ≤ `relative_error` · \|x\|; zeros, subnormals, infinities and NaNs are kept), and the zeroed trailing bits compress well. The mesh stays exact. Restart files are always lossless |
| `chunk_cells` | (`restart`, with `compression = "zlib"`) Cells per compressed chunk (default 65536); a rank reading some cells decompresses only the chunks that hold them |

`geometry`, deprecated in 0.9.0 for `region`, was removed in 0.10.0; `mallard input upgrade`
writes `region` in its place (`"all"` as `"domain"`).

`format = "vtkhdf"` (builds with `-DMallard_ENABLE_HDF5=ON`; several ranks need
parallel HDF5) writes [VTKHDF](https://docs.vtk.org/en/latest/vtk_file_formats/vtkhdf_file_format/index.html)
files, which ParaView 5.12 and later open directly. Every rank writes its part
of one file with collective I/O, each array in global order (cell i is global
cell i, the order of the mesh and restart files), so the files do not depend on
the number of ranks. The volume is an `UnstructuredGrid`: `Points`, `Connectivity`,
`Offsets` and `Types` (VTK cell types), then `CellData/<name>` (one value per
cell, or three for vectors) and `FieldData/TIME`. Cells touching a curved wall
(`[[mesh.curved]]` or high-order elements of the mesh file) are quadratic
Lagrange cells (VTK types 69 to 73, and 27 for pyramids), their extra nodes
on the curved geometry, after the mesh's nodes. A filled region's file is the
`UnstructuredGrid` of its cells, renumbered in global order, and of their nodes.
In the series file (`series = true`, the default; an index of HDF5 virtual
datasets over the snapshots' files, which hold the arrays) the mesh is stored once and
VTKHDF's `Steps` group holds every snapshot's time (`Steps/Values`) and where its cell values start
(`Steps/CellDataOffsets/<name>`); a region whose cells change between writes
stores each snapshot's mesh after the previous ones', where `Steps/PartOffsets`,
`PointOffsets`, `CellOffsets` and `ConnectivityIdOffsets` say. Nothing else is added to the VTKHDF layout:
the units and descriptions are HDF5 attributes of each dataset (`units`,
`long_name`), and the root group carries the run block (`mallard_run`) and the format
`version` as HDF5 attributes and the snapshot blocks as the dataset `mallard_snapshot`, which VTK ignores;
the field data holds `TIME` and `STEP` ([snapshot metadata](guide/output.md#snapshot-metadata)).
The [Python package](guide/python.md) reads the files (`mallard.open`).

`format = "xdmf"` (`"hdf5"` before 0.10.0; builds with `-DMallard_ENABLE_HDF5=ON`; several ranks need
parallel HDF5) scales to large runs: every rank writes its part of one file per
snapshot with collective I/O instead of a VTU piece of its own. It writes

- `PREFIX_mesh.h5`, once: `nodes/coordinates` (nodes × dimension),
  `cells/topology`, an XDMF `Mixed` topology (each cell's XDMF type, then its
  nodes in VTK order: triangle 4, quadrilateral 5, tetrahedron 6, pyramid 7,
  wedge 8, hexahedron 9) and `cells/offsets`, where each cell's record starts
  (one more entry than cells);
- `PREFIX_NNNNNN.h5` per snapshot: the attributes `step`, `time` and `mesh`
  (the mesh file's name), and `fields/<name>` for each variable (one value per cell,
  or three for vectors);
- `PREFIX_NNNNNN.xmf` per snapshot and `PREFIX.xmf`, the time series, which
  ParaView opens (XDMF reader).

With `compression = "zlib"` the datasets are stored in chunks of 65536 rows.
Row i of every cell array is global cell i, the cell order of the mesh file and
of restart files, so the files do not depend on the number of ranks.
Snapshots are about half the size of VTU pieces (the mesh is not repeated) and
two files instead of one per rank. A shared file pays off on parallel file
systems; on one node's local disk, which serializes writes to a file, VTU
pieces write faster beyond a few ranks (2.1M hexahedra, 16 ranks: 115 ms per
HDF5 snapshot against 72 ms, 1 rank: 140 ms against 1.1 s). VTU output remains
the simpler choice for small runs. The [Python package](guide/python.md) reads the files (`mallard.open`).

## `[[plugin_outputs]]`

Outputs of [plugins](guide/plugins.md#outputs) the input loads (`plugins`):
host code called on every rank when due, at the start and at the run's end.

| Key | Description |
|---|---|
| `type` | An output type of a plugin the input loads (required); the entry's other keys are the plugin's |
| `interval` / `time_interval` | Call it every this many steps / this much simulation time (exactly one). With `time_interval` the time step is shortened to land on each call's time |

## `mallard reactor`

`mallard reactor -i input.toml` integrates one adiabatic, constant-volume
reactor with the solver's chemistry kernels (the RODAS Rosenbrock integrator
with the analytical Jacobian, in double precision) and writes its history as
CSV (`t`, `T`, `p`, `Y_<species>`). It reads `[physics]` (`mechanism`,
`phase`), the optional `[chemistry]` table and:

| Key | Description |
|---|---|
| `[reactor] type` | `constant_volume` (default; the only type so far) |
| `[reactor] T`, `p` | Initial temperature and pressure |
| `[reactor] X` or `Y` | Initial composition, as in `[initialize]` |
| `[reactor] end_time` | Integration time |
| `[reactor] output_interval` | Time between CSV rows (default `end_time / 100`); each interval ends like a splitting step: negative mass fractions clipped, mass fractions renormalized, `T` from the conserved energy |
| `[reactor] output` | CSV file (default `reactor.csv`) |
| `[chemistry] rtol` | Relative tolerance on `Y` and `T` (default `1e-6`) |
| `[chemistry] atol` | Absolute tolerance on `Y` (default `1e-10`) |
| `[chemistry] max_steps` | Sub-steps allowed per output interval (default 100000) |
| `[chemistry] sparse` | The linear solver, as in the solver's `[chemistry]` |
| `[chemistry] explicit_step`, `T_frozen` | In the `[benchmark]` only, as in the solver's `[chemistry]` (defaults `false`, `0`) |
| `[benchmark]` | Instead of the run, a chemistry benchmark: states sampled along this reactor's trajectory, replicated over `cells` cells and advanced by the solver's chemistry kernels over each splitting step of `dt`, with results in `output` (default `benchmark.csv`); see `benchmarks/README.md` |

It prints the ignition delay, the time of the maximum of `dT/dt`, once
`dT/dt` has fallen below half that maximum by `end_time` (the runaway is over,
however small the temperature rise of a lean mixture), and otherwise none.
Example: `examples/h2_ignition`.

It also reads `[physics] gas` (`mixture`, the default and the only one) and
`[chemistry] integrator` and `C_reg`, as the solver does; the `[benchmark]`
mode does not read `[reactor] output_interval` or `output`. Keys it does not
read are errors, as in a run ([unknown and unused
keys](guide/input_files.md#unknown-and-unused-keys)).
