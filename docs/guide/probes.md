# Probes and monitors

Probes sample the solution where you choose: at points, along curves, on cut
planes and surfaces, over boundary zones and over regions. Monitors reduce the solution to a
few numbers per output: the force on a wall and integrals over the domain. Each
writes its own files ([What a run writes](output.md#what-a-run-writes)), with
[units](output.md#units), [run block](output.md#run-block) and [snapshot metadata](output.md#snapshot-metadata).

## Probes: `[[probes]]`

A probe samples the solution on a geometry every `interval` steps (or
`time_interval` of simulation time) and writes the samples, reductions over
them, or both; a probe of a [region](#region-probes) writes integrals, means and
extrema over it. The files are the same bit for bit on any number of ranks.

On a GPU the files have the CPU's rows, in the same order, with the same steps,
times, coordinates, normals, areas and region volumes: the geometry and the
region fractions are set up on the host, and rank 0 reduces the gathered samples
(cells, for a region) on the host in sample order. The values agree
with a CPU run to rounding, not bit for bit, since the device rounds the solution
and its point values differently (fused multiply-adds, its own math functions).
The test suite checks every backend against a CPU reference (`test/data/probes`):
indices, steps and times exactly, geometry to 1e-14 and values to 1e-10 of each
column's largest magnitude. The geometry tolerance covers other CPUs and
compilers only; on one host the geometry of every backend is the same bit for bit.


```toml
[[probes]]
name = "centerline"
fields = ["RHO", "P"]
start = [0.0, 0.01]
end = [1.0, 0.01]
n_points = 200
interval = 10
```

*Used in:*
[`heated_cylinder`](https://matthewbonanni.github.io/mallard/docs/examples/#heated-cylinder),
[`pulsed_jet`](https://matthewbonanni.github.io/mallard/docs/examples/#pulsed-jet),
[`source_regions`](https://matthewbonanni.github.io/mallard/docs/examples/#source-regions),
[`moving_heaters`](https://matthewbonanni.github.io/mallard/docs/examples/#moving-heaters),
[`cad_regions`](https://matthewbonanni.github.io/mallard/docs/examples/#cad-regions)
and [more](https://matthewbonanni.github.io/mallard/docs/examples/).

```toml
# Wake survey: high-order point values on an arc, a VTK series for ParaView,
# and the arc's mean and RMS in probe_wake_reductions.csv
[[probes]]
name = "wake"
fields = ["U", "P"]
sampling = "point"
type = "arc"
center = [0.0, 0.0]
radius = 5.0
angles = [-45.0, 45.0]
n_points = 91
time_interval = 1.0
format = "vtp"
reductions = ["mean", "rms"]
```

![Probes of every type over a triangle mesh, colored by their point values of the pressure](../images/guide/probe_shapes-light.svg#gh-light-mode-only)
![Probes of every type over a triangle mesh, colored by their point values of the pressure](../images/guide/probe_shapes-dark.svg#gh-dark-mode-only)

| Key | Default | Meaning |
|---|---|---|
| `name` | required | Names the files |
| `fields` | required | `[statistics]` fields; `U`, `RHOU`, `Y_*` and `RHOY_*` expand to all components and species |
| `type` | from the keys | `point`, `points` (`points` or `points_file`), `line`, `polyline`, `circle`, `arc`, `curve` (`x`, `y`, `z` of `s`), `cut_plane` (`point`, `normal`, optional `bounds`), `plane` (a grid between corners `start` and `end`, [below](#planes-for-precursor-inflows)); 3D `surface` (`x`, `y`, `z` of `u`, `v`) |
| `region` | none | Instead of `type`: a [region](geometry.md#regions) or its name, reduced over its cells ([below](#region-probes)) |
| `n_points` | per type | Samples on a curve; `"cells"`: one per cell it crosses ([below](#curves-on-their-cells)); `[n_u, n_v]` on a surface; on a region, a grid ([below](#grids-in-regions)) |
| `sampling` | `cell` | `cell`: the average of the cell holding each sample; `point`: the reconstruction's value at the sample (a filled region: its integral over the region, [below](#region-probes)) |
| `continuity` | `discontinuous` | `C0`: point values of the continuous field the [C0 snapshots](output.md#continuous-surfaces) show, no jump between cells ([below](#continuous-values)) |
| `interval` / `time_interval` | 1 step | Output times; `time_interval` shortens the step to land on them |
| `format` | `csv` | `csv`, `hdf5` (one extensible file), `vtkhdf` (one VTKHDF file of every output, which ParaView opens as a time series), `vtp` (one file per output and a `.pvd` series) or, for a `plane`, `planes` (one plane file per output, [below](#planes-for-precursor-inflows)) |
| `reductions` | none (`region`: `integral`, `mean`, `min`, `max`) | `integral`, `mean`, `favre`, `min`, `max`, `rms` over the geometry; boundaries also `moment` (about `moment_center`, default the origin) |
| `samples` | `true` | `false` writes only the reductions |
| `spectra` | none | Time spectra of the samples or reductions ([below](#time-spectra)) |
| `scale`, `rotate`, `pivot`, `translate` | none | Move the geometry (scale, then rotate, about `pivot`, then translate) |

### Curves on their cells

With `n_points = "cells"`, a `line`, `polyline`, `circle`, `arc` or `curve` is
cut exactly by the cells it crosses: one sample per cell and crossing, at the
middle of its length in the cell, weighing that length. The samples are
written as segments with their values as cell data, and each crossing
integrates with three Gauss points, so the `integral` of a line is exact for
the reconstruction polynomials up to degree 5, on any mesh and resolution. A
curve along a face between two cells is sampled once, in one of them; one along
a boundary face, in its cell. Curved cells cut it by their curved shapes.

```toml
[[probes]]
name = "cut"
type = "line"
start = [0.0, -1.0]
end = [0.0, 1.0]
n_points = "cells"
fields = ["U", "MASS_FLUX"]
sampling = "point"
reductions = ["integral"]
```

### Cut planes and surfaces

`type = "cut_plane"` intersects the mesh exactly with a plane: one sample per
cut cell, and integrals exact for the reconstruction polynomials. Surfaces
are regions, resampled on a grid with `n_points`:
`region = {type = "sphere", center = [0.5, 0.5, 0.5], radius = 0.3, filled = false}`
with `n_points = [24, 48]`. Both have normals, so fluxes through them are
variables: a closed sphere's `integral` of `MASS_FLUX` is the net outflow.

![An exact cut plane through a tetrahedral mesh, one polygon per cut cell, and a resampled sphere, both colored by point values of the pressure](../images/guide/probe_cut_3d-light.svg#gh-light-mode-only)
![An exact cut plane through a tetrahedral mesh, one polygon per cut cell, and a resampled sphere, both colored by point values of the pressure](../images/guide/probe_cut_3d-dark.svg#gh-dark-mode-only)

```toml
[[probes]]
name = "midplane"
type = "cut_plane"
point = [0.0, 0.0, 0.5]
normal = [0.0, 0.0, 1.0]
fields = ["U", "P", "MASS_FLUX"]
sampling = "point"
format = "vtp"
time_interval = 0.01
reductions = ["integral"]
```

### Continuous values

A point value reads the polynomial of the cell holding the sample, so a line
of samples crossing a face jumps where the cells' polynomials disagree. With
`continuity = "C0"` the probe reads the field the [C0 snapshots](output.md#continuous-surfaces)
show instead: the reconstruction averaged over the cells sharing each mesh
node (with TENO, also each node of the [high-order view](output.md#continuous-volumes)),
interpolated across each cell at the polynomials' degree. The samples then
change continuously from cell to cell, and at the snapshots' points they are
the snapshots' values. Reductions integrate the same field.

```toml
[[probes]]
name = "centerline"
fields = ["RHO", "P", "VORTICITY"]
start = [0.0, 0.01]
end = [1.0, 0.01]
n_points = 200
continuity = "C0"
```

`C0` implies `sampling = "point"` (`"cell"` is an error) and allows the
fields the snapshots project: the state, its derived fields, `VORTICITY`,
`Q_CRITERION` and the other fields of the velocity gradient, and the mass
fractions `Y_*`, from the species' reconstruction as the
[C0 snapshots](output.md#continuous-volumes) take it (exact where the step
uses one polynomial per cell, approximate in TENO's troubled cells whose
faces chose different stencils; they sum to one but can leave [0, 1]
slightly). Without `continuity`, `sampling = "point"` reads the cell's
mass fractions, as before. Fields with no value at a point (statistics,
fluxes, `RHOY_*`) are errors, as are boundary probes and regions that move
or follow the solution. The sampling block of the file records `"continuity": "C0"`.
On [curved cells](meshes.md#curved-boundaries) the nodes lie on the cells'
exact shape, so the samples near a curved wall read the snapshots' values there.

The projection runs on the device inside the step graph, its halo exchanged
over NCCL where the run uses it, so the values are the same bit for bit on
any number of ranks, threads and partitions and with or without queued steps.
On a pyramid's base, split into two tetrahedra as in the high-order view, the
values are continuous at the shared nodes but may jump slightly between them.

### Planes for precursor inflows

`type = "plane"` samples a uniform grid on a plane normal to a coordinate
axis: `start` and `end` are opposite corners, which share the coordinate
along the normal, and `n_points = [n_1, n_2]` (in 2D a number: the plane is a
line) counts the points along the other two axes in ascending order, ends
included. `translate` moves it; `scale` and `rotate` would tilt it and are
errors. With `format = "planes"` each output is one file,
`<file>/<n>.plane` (`file` is a directory, by default `probe_<name>.planes`;
`n` is the output time over `time_interval`, or the step), which a
[precursor inflow](boundary_conditions.md#precursor-inflow-precursor) reads:

```toml
[[probes]]
name = "inflow"
type = "plane"
start = [3.141592653589793, 0.0, 0.0]        # x = pi, from the wall at y = 0 and z = 0
end = [3.141592653589793, 2.0, 3.141592653589793]
n_points = [33, 49]                          # along y, then z
fields = ["U"]                               # what the inlet reads; more fields are kept too
sampling = "point"                           # point values, not cell averages
format = "planes"
file = "planes"
time_interval = 0.05                         # evenly spaced, as the inlet needs
```

*Used in:*
[`precursor_channel`](https://matthewbonanni.github.io/mallard/docs/examples/#precursor-channel).

A plane file is the line `mallard-inflow-plane 1`, a line of JSON (`dim`,
`step`, `time`, the `normal` axis and its `position`, the transverse `axes`,
`n`, `lo` and `hi` of the grid, and the `fields`), then the values as
little-endian 64-bit floats, point by point (`i_1 n_2 + i_2`), field by field
within a point. Each is written under a temporary name and renamed when
complete. The values are those of a `points` probe at the same points: the
same on any number of ranks. A directory holds one history: a fresh run
removes the plane files already there (as it starts a CSV file afresh), and a
restarted one moves those after its restart time to `.rewound/`
([rewinds](output.md#complete-files)).

### Boundary data

`boundary = "<zone>"` (a name or a list) or `boundary_type = "wall"` (every
wall) turns each face of the zones into a sample: the state the boundary
condition sets on the face, wall quantities and fluxes. In 2D the faces form
ordered polylines with their arc length `s`; in 3D, polygons for ParaView.

```toml
[[probes]]
name = "cylinder"
boundary = "cylinder"
fields = ["P", "CP", "CF", "Q_W", "Y_PLUS"]
reference = {rho = 1.0, u = [0.2, 0.0], p = 0.7142857142857143}
time_interval = 1.0

[[probes]]
name = "inflow"
boundary = ["inlet", "outlet"]
samples = false
fields = ["MASS_FLUX", "MOMENTUM_FLUX", "ENTHALPY_FLUX"]
reductions = ["integral"]
```

![Boundary probes on the curved walls of an annulus: each wall a closed polyline traversed with the fluid on its left, and the inner wall's pressure against arc length, point values against cell averages and the exact value](../images/guide/probe_walls-light.svg#gh-light-mode-only)
![Boundary probes on the curved walls of an annulus: each wall a closed polyline traversed with the fluid on its left, and the inner wall's pressure against arc length, point values against cell averages and the exact value](../images/guide/probe_walls-dark.svg#gh-dark-mode-only)

In 3D the faces are polygons; ParaView colors the `.vtp` series by any variable:

![Heat flux into an isothermal wall under a sheared warm blob, from a 3D boundary probe](../images/guide/probe_wall_3d-light.svg#gh-light-mode-only)
![Heat flux into an isothermal wall under a sheared warm blob, from a 3D boundary probe](../images/guide/probe_wall_3d-dark.svg#gh-dark-mode-only)

| Variable | Meaning |
|---|---|
| `MASS_FLUX`, `MOMENTUM_FLUX`, `ENTHALPY_FLUX`, `SPECIES_FLUX_*` | Convective fluxes through the face, positive out of the domain |
| `TRACTION_PRESSURE`, `TRACTION_VISCOUS` | Force per unit area on the boundary; their `integral` is the `[[forces]]` force (per radian in axisymmetric runs, as `AREA`) |
| `TAU_W`, `TAU_W_X`, ... | Wall shear stress (magnitude, components) |
| `CF`, `CP` | Skin friction and pressure coefficients of `reference` (the probe's, else `[output] reference`) |
| `Q_W` | Heat flux into the fluid |
| `U_TAU`, `Y_PLUS` | Friction velocity and first-cell `y+` |
| `ENERGY_DIFFUSIVE_FLUX`, `SPECIES_DIFFUSIVE_FLUX_*` | The viscous flux's diffusive energy flux (conduction, viscous work, species enthalpy) and species mass fluxes, positive out of the domain (with `viscous_gradients = "reconstruction"`, the polynomial fluxes) |
| `ENERGY_TOTAL_FLUX`, `SPECIES_TOTAL_FLUX_*` | Convective plus diffusive |
| `WALL_MODEL_U`, `WALL_MODEL_T`, `WALL_MODEL_H` | On [modeled walls](les.md#wall-models-wall_model): the exchange point's tangential speed, temperature and height |

On walls with a [wall model](les.md#wall-models-wall_model), the shear stress,
the tractions and `Q_W` are the model's, so `integral` of
`TRACTION_VISCOUS` and `Q_W` are the `[[forces]]` force and `Q`. With
`viscous_gradients = "reconstruction"`, walls with a wall fit report the
scheme's polynomial wall flux instead of least-squares gradients, in the
probes and in `[[forces]]` alike ([Numerics](numerics.md#viscous-gradients)).
The `moment` reduction gives the moment of each vector variable about
`moment_center`, from the same faces as the forces:

```toml
[[probes]]
name = "wing"
boundary = "wing"
samples = false
fields = ["TRACTION_PRESSURE", "TRACTION_VISCOUS"]
reductions = ["integral", "moment"]   # forces and moments
moment_center = [0.25, 0.0, 0.0]      # quarter chord
```

Around a cylinder at Re = 40: the wall probe's `CP`, `CF` and `Y_PLUS`, the
`mean` and `max` of `Y_PLUS`, the `integral` of the tractions (the drag) and
the `MASS_FLUX` through a closed circle and a cut, whose net outflow settles
to zero:

![Measurements around a cylinder at Re = 40: mass flux samples on a closed circle and a cut line, the wall pressure and skin-friction coefficients against angle, first-cell y+ with its mean and maximum, and the drag and the circle's net outflow over time](../images/guide/probe_measurements-light.svg#gh-light-mode-only)
![Measurements around a cylinder at Re = 40: mass flux samples on a closed circle and a cut line, the wall pressure and skin-friction coefficients against angle, first-cell y+ with its mean and maximum, and the drag and the circle's net outflow over time](../images/guide/probe_measurements-dark.svg#gh-dark-mode-only)

### In the run record and report

Each progress row of the [run record](output.md#run-record-mallardjsonl)
holds each probe's latest reductions, and a one-point probe's latest values,
with the step and time of its last write; the start record gives their units.
These are the values [triggers](running.md#triggers) read, and
[`report.html`](output.md#run-report-reporthtml) plots them, a group per
probe. The record keeps the first 64 over every probe, in the order of
`[[probes]]`; the probe's own files hold all of them at every write.

### Accuracy and pitfalls

With TENO, `sampling = "point"` reads each cell's reconstruction polynomial at
the sample, so a probe converges at the scheme's order (fifth order for
`order = 5`) instead of the first order of cell averages at points off the
centroids. The [Sod comparison](numerics.md#reconstruction) on the Numerics
page was read from a line probe. The full key list is in the [input reference](../input.md#probes);
each type, where its samples go and how to read the files, with figures:
[Geometry](geometry.md#points-and-curves). Each probe file records where every sample is read (owning
cell, centroid, distance) and how: [Probe sampling](output.md#probe-sampling).

Pitfalls:

- In cells the TENO indicator flags troubled (shocks, and coarse meshes of
  smooth fields) point values come from the polynomial the stencil selection
  chooses for the whole cell, decided on each variable rather than on the
  flux's characteristic ones
  ([Troubled cells](output.md#troubled-cells)). They fall back to the linear
  least-squares reconstruction where the polynomial gives a nonpositive
  density or energy, and to the cell average where neither gives a positive
  one. VTP and VTKHDF
  probe files record the method and each variable's kind of value
  ([Cell averages and point values](output.md#cell-averages-and-point-values)).
- Mass fractions are cell averages in both modes; `T` and `H` follow the
  reconstructed `p / rho` at the cell's composition.
- CSV is for small probes: it repeats the coordinates every output. Use `vtkhdf`, `hdf5`
  or `vtp` for thousands of samples.
- Wall shear and heat flux use the viscous flux's one-sided wall gradients:
  second-order shear on smooth meshes, first-order heat flux at isothermal
  walls. `CF` is signed along `reference.u`.
- A cut plane is exact for the mesh's straight-sided cells (curved cells are
  cut as their straight versions); `bounds` clips it to a box.
- Convective fluxes of boundary probes are those of the face states, not the
  scheme's numerical fluxes: they agree as the mesh is refined. The diffusive
  ones are the scheme's own (molecular: without the SGS part of LES); walls
  carry no species flux, outflows without an image face none at all.
- Reductions of points weigh each point 1 (`integral` is a sum); curves
  integrate with three Gauss points per element between samples, or per
  crossing of a cell with `n_points = "cells"`.

### Samples outside the domain

Every sample a probe writes lies in the mesh. A point on a boundary face, to
round-off relative to the cell size, counts as inside, so a line from wall to
wall keeps its ends.

- `point` and `points` probes: a point outside the domain is an input error
  at setup (in a run, `mallard check` and `mallard post extract` alike) that
  names the probe, how many points are outside, and for the first few the
  point's index, its coordinates and its distance to the nearest boundary
  zone.
- Curves (`line`, `polyline`, `arc`, `circle`, `curve`) and resampled
  surfaces: the samples outside the domain are dropped, and a warning names
  the probe, how many samples and what share of the length or area were
  dropped, and where (the runs of dropped samples). The warning is printed and
  written to `mallard.jsonl`, and the file records it as `clipped` in its
  [probe sampling block](output.md#probe-sampling). A curve or surface
  entirely outside the domain is an error. A line drawn past a curved wall
  ([`[[mesh.curved]]`](meshes.md#curved-boundaries)) is clipped at the curved
  wall, and at its faceted surface without one.
- Cut planes sample the cells they cut, so they are always clipped to the
  mesh; one that misses the mesh is an error.
- Region probes cover the region's part in the domain. Where part of a filled
  region lies outside the domain (more than 0.1% of its volume, or area in
  planar 2D), a warning gives that share and the volumes inside and in all,
  and the file records it as `clipped` (`volume_fraction`, or
  `area_fraction` in planar 2D). One that misses the mesh is an error.

![Volume fractions of a disk partly outside a square triangle mesh, its part outside the domain hatched, under the warning the run prints with the share outside](../images/guide/region-outside-light.svg#gh-light-mode-only)
![Volume fractions of a disk partly outside a square triangle mesh, its part outside the domain hatched, under the warning the run prints with the share outside](../images/guide/region-outside-dark.svg#gh-dark-mode-only)

### Moving probes

```toml
# A rake of points carried at 3 m/s, and a line turning about its middle
[[probes]]
name = "rake"
type = "points"
points = [[0.1, 0.2], [0.1, 0.3], [0.1, 0.4]]
translate = ["3 * t", 0]
fields = ["U", "T"]
sampling = "point"

[[probes]]
name = "blade"
start = [0.3, 0.5]
end = [0.7, 0.5]
n_points = 41
rotate = "360 * 50 * t"      # degrees: 50 turns per second
pivot = [0.5, 0.5]
fields = ["P"]
reductions = ["mean"]
```

The `translate` components and the `rotate` angle (3D: `rotate.angle`) of
`point`, `points`, `line`, `polyline`, `circle`, `arc` and `curve` probes may
be expressions of `t`, the time in seconds: the probe moves rigidly. Mallard
places it where it is at `t = 0` at setup, and at each of its writes moves its
samples where they are then and finds their cells again, searching a tree of
the cells' boxes built once at setup. Nothing happens between writes, so a
moving probe costs no more per step than a fixed one; its writes stop a step
queue (`[run] step_queue`).

- The samples file gives each sample's coordinates at the write; a sample
  keeps its index (`point`) while it moves.
- A sample outside the domain at a write, where a fixed probe would be an
  error or clipped, is `NaN` in the samples file and left out of the
  reductions: the measure column (`COUNT`, `LENGTH`) is that of the samples
  inside then. Samples come back as the probe reenters.
- `average = true`, formats other than CSV, `continuity = "C0"`, `spectra`,
  `n_points = "cells"`, moving cut planes and surfaces, and `[[write_data]]`
  snapshots of moving probe types are errors for now
  ([#747](https://github.com/MatthewBonanni/mallard/issues/747)). Surfaces
  and filled regions that move are [moving regions](geometry.md#moving-regions).

### Time averages

`[statistics]` keeps time averages per cell. A probe reads them: `MEAN_P`,
`COV_U_X_U_Y` and the other averages are probe variables, each sample the
value of its cell, so a line probe of `MEAN_P` writes the `[statistics]`
field along the line. For what has no per-cell average, such as wall
quantities, fluxes and point values, `average = true` averages the probe's own
samples in time instead:

```toml
[statistics]
t_start = 0.2            # also the start of the probe averages
interval = 5             # and their sampling

[[probes]]
name = "wall_mean"
boundary_type = "wall"
fields = ["CF", "Q_W", "Y_PLUS"]
reference = {rho = 1.0, u = [1.0, 0.0], p = 1.0}
average = true
interval = 1000          # writes the means so far every 1000 steps
reductions = ["integral", "mean"]
```

The probe samples on the `[statistics]` schedule, each sample weighted by the
time since the last, and writes `MEAN_CF`, `MEAN_Q_W`, ... every `interval`,
with reductions of the averaged samples (`INTEGRAL_MEAN_CF`). Rank 0 keeps the
means in sample order, so they are the same on any number of ranks, and
restart files carry them: a restarted run continues them bit for bit.
`statistics.reset = true` starts them afresh. An averaging probe evaluates
its samples at every sampling step, not only at its outputs.

### Time spectra

A probe with `spectra` computes, during the run, the power spectral density
of its samples in time: the shedding frequency of a wake, the tones of a
cavity, the band of a combustion instability, without post-processing the
probe file.

```toml
[[probes]]
name = "wake"
type = "point"
point = [3.0, 0.5]
fields = ["U_Y", "P"]
sampling = "point"
time_interval = 0.5      # the sampling interval of the spectra

[probes.spectra]
fields = ["U_Y"]
t_start = 60.0           # once the flow is periodic
length = 140.0           # the last 140 time units: bin width 1 / 140
strouhal = {length = 1.0, velocity = 0.2}   # St = f D / U
```

Each output of the probe from `t_start` on adds a sample to a history of the
last `length / time_interval` samples. Once the history is full, the probe
writes the one-sided PSD of every listed variable at every sample point to
`probe_<name>_spectra.csv`, with columns `step, t, point, f, St, PSD_U_Y`
(units in the second line: `PSD_U_Y` in `m2 s-1`, velocity squared per
frequency), at the end of the run and, with `time_interval`, at its
multiples. Reductions are signals too: `fields = ["INTEGRAL_TRACTION_PRESSURE_Y"]`
on a wall probe gives the spectrum of the lift, written to
`probe_<name>_reductions_spectra.csv` (`step, t, f, St, PSD_...`). At each
write the run's log reports the peak of each spectrum, and the run record
(`mallard.jsonl`) carries it as the monitor `probe_<name>_spectra`
(`F_PEAK_<variable>`, `ST_PEAK_<variable>`):

```text
   85208 2.0000e+02  spectra  probe wake: U_Y peaks at f = 0.032942 (St = 0.1647) (bin width 0.00714)
```

The spectrum is Welch's: the history is cut into `segments` (default 1)
segments overlapping by half, the last ending at the latest sample; each has
its mean removed and is windowed (`window = "hann"`, the default, or
`"rectangular"`), and their periodograms are averaged, normalized as a
density (`scipy.signal.welch` with `scaling = "density"` gives the same
values): the PSD summed over the bins times the bin width is the variance of
the windowed signal. A sine of amplitude A at a bin center puts `A^2 / 2` of
power in its bin without a window, and over three bins (`A^2 / (3 df)` at its
own, `A^2 / (12 df)` at each neighbor) with the Hann window. The peak frequency
is refined by a parabola through the logarithms of the largest bin and its
neighbors, so it is found to a fraction of the bin width.

Restart files carry the history, so a restarted run continues it bit for bit
(rank 0 keeps it in sample order, the same on any number of ranks);
`statistics.reset = true` starts it afresh.

| Key | Default | Meaning |
|---|---|---|
| `fields` | required | Fields of the probe (`U` for its components), and reduction columns (`MEAN_P`, `INTEGRAL_MASS_FLUX`) |
| `length` | required | Time spanned by the history; the bin width is `(segments + 1) / (2 length)` |
| `t_start` | `0` | First sample |
| `segments` | `1` | Welch segments, overlapping by half: more average out noise, at a coarser bin width |
| `window` | `hann` | `hann` or `rectangular` |
| `time_interval` | none | Also write at its multiples, once the history is full |
| `strouhal` | none | `{length, velocity}`: adds `St = f length / velocity` |
| `file`, `reductions_file` | `probe_<name>_spectra.csv`, `probe_<name>_reductions_spectra.csv` | Output files |

Pitfalls:

- The probe needs a `time_interval` (equally spaced samples), and its
  Nyquist frequency is `1 / (2 time_interval)`: sample at least a few times
  per period of the fastest motion of interest, or it aliases.
- The bin width is the resolution: four periods in the history put the peak
  4 bins from zero. The parabola locates a clean peak well within a bin, but
  close tones need a longer `length`.
- A spectrum is not written before the history is full: a run shorter than
  `t_start + length` writes none.
- After a run, [`mallard post signal`](output.md#spectra-and-statistics-of-a-column-mallard-post-signal)
  computes the same spectrum of any column of a probe file, with a choice of
  segment, overlap and detrending, and its autocorrelation and statistics.

### Region probes

```toml
# Mass, mean temperature and pressure range in a box, every 10 steps
[[probes]]
name = "box"
fields = ["RHO", "T", "P"]
region = {type = "rectangle", center = [0.5, 0.5], size = [0.4, 0.2]}
reductions = ["integral", "mean", "min", "max"]   # the default
interval = 10
```

*Used in:*
[`source_regions`](https://matthewbonanni.github.io/mallard/docs/examples/#source-regions),
[`moving_heaters`](https://matthewbonanni.github.io/mallard/docs/examples/#moving-heaters),
[`cad_regions`](https://matthewbonanni.github.io/mallard/docs/examples/#cad-regions),
[`hot_gas_regions`](https://matthewbonanni.github.io/mallard/docs/examples/#hot-gas-regions),
[`hydrogen_slab`](https://matthewbonanni.github.io/mallard/docs/examples/#hydrogen-slab).

A probe with `region` reduces the cell averages of the cells the region covers,
each weighted by its volume times its volume fraction `f`, so a region need not
follow the mesh: `integral` is `sum f V q` (the mass in the region for `RHO`, its momentum,
total energy and species masses for `RHOU_*`, `RHOE` and `RHOY_<species>`),
`mean` that over `sum f V`, `favre` the density-weighted mean, `rms` the root
mean square, and `min`, `max` the extremes over the cells with `f > 0`. Every
sum adds its terms exactly, in integers of 2^-1074, and rounds the total once
to the nearest double, so it is the same bit for bit on any number of ranks. The region may be one of the mesh's
own: `region = "domain"` gives the totals of the whole domain (the mass, for `RHO`), a cell zone those of its
cells ([regions of the mesh](geometry.md#regions-of-the-mesh)). A surface,
curve or set of points weighs each cell by its area, length or count in the
cell instead of `f V` ([on a mesh](geometry.md#surfaces-and-curves-on-a-mesh)):
`integral` is then the surface integral, `mean` the area-weighted mean,
evaluated at the elements' quadrature points (cell averages, or point values
with `sampling = "point"`), and the third column is `AREA`, `LENGTH` or
`COUNT`. Surfaces (2D: curves) have normals, so their fluxes (`MASS_FLUX`, ...)
are variables too: a closed surface's `integral` of `MASS_FLUX` is the net
outflow. Each output
appends a row to `reductions_file` (default `probe_<name>_reductions.csv`):

```
step,t,AREA,INTEGRAL_RHO,INTEGRAL_T,INTEGRAL_P,MEAN_RHO,...,MAX_P
```

The third column is `sum f V`: `VOLUME` in 3D and axisymmetric runs (per
radian), `AREA` in planar 2D runs (per unit depth).

**Measures.** A filled region probe records the region's own volume and
surface area (planar 2D: area and perimeter; axisymmetric: per radian, of the
solid its part at r >= 0 sweeps), independent of the mesh, and those of its
part in the domain, in the `measures` of its
[probe sampling block](output.md#probe-sampling), which heads its reductions
file and is written to `mallard.jsonl` as a `probe` record:

- Its own: in closed form for one primitive, moved, rotated and scaled
  (`tolerance` 0); otherwise, as for booleans, polygons that cross themselves,
  ellipses and ellipsoids of unequal axes, smooth edges and implicit regions,
  by subdividing a box around it, extrapolated in the subdivision's size,
  with `tolerance` the estimated relative error (larger for the surface area
  of sharp edges and corners, which converges at first order). `null` for a
  region of the mesh or one without a bounded box.
- In the domain: the volume `sum f V`, the reductions' third column, and the
  area of its surface: the region's own surface inside the domain and the
  domain's boundary inside the region, the closed surface
  `{type = "boundary", of = {type = "intersection", regions = ["domain", ...]}}`
  that a control-volume balance integrates over.

On a mesh with [curved boundaries](meshes.md#curved-boundaries), both follow
the curved walls: the fractions `f` of the cells at a curved wall are of their
curved shapes, and the surface's part on the wall is the curved faces'.

![Volume fractions of a disk across the curved outer wall of a coarse annulus mesh, the cells drawn with their curved faces, the disk's part in the domain outlined, and its recorded area and perimeter against the closed form](../images/guide/region-curved-wall-light.svg#gh-light-mode-only)
![Volume fractions of a disk across the curved outer wall of a coarse annulus mesh, the cells drawn with their curved faces, the disk's part in the domain outlined, and its recorded area and perimeter against the closed form](../images/guide/region-curved-wall-dark.svg#gh-dark-mode-only)

![A sphere across the curved wall of a coarse tetrahedral ball: the cells' volume fractions on the plane through its center, the closed surface of its part in the domain with outward normals, and its recorded volume and surface area against the closed form](../images/guide/region-curved-wall-3d-light.svg#gh-light-mode-only)
![A sphere across the curved wall of a coarse tetrahedral ball: the cells' volume fractions on the plane through its center, the closed surface of its part in the domain with outward normals, and its recorded volume and surface area against the closed form](../images/guide/region-curved-wall-3d-dark.svg#gh-dark-mode-only)

**Moving regions and copies.** A filled region that
[moves](geometry.md#moving-regions) is placed where it is at each write: its
fractions, and so the third column, are those of that time, the region's part
in the domain as it enters or leaves it. Its own measures are recorded while it
only translates and rotates (`null` once it changes shape), and its part in
the domain is the third column of each row (`in_domain` is `null`). Each
write selects the cells it covers then (`f > 0`) on the device of each rank,
and evaluates and gathers only those, so the cost of a write follows the
region, not the mesh; a `where` region does the same. With
`average = true` its reductions are those of the time averages over the cells
it sweeps, each cell weighed by its mean `f V`: the integral is the mean of
the integrals, the mean that integral over the mean measure in the domain
(the third column), and the extremes those of the cells it has covered. The
means are kept, and written to restart files, for the cells it has covered
only, so their memory follows the region's sweep, not the mesh. With
`copies = "each"`, a region with [`repeat`](geometry.md#arrays-of-copies) gives
one probe per copy, `<name>_copy<k>`, each with its own reductions file. A
surface, curve or points that moves is extracted by the host where it is at
each write (and each sample of `average = true`), and averaged per cell it
crosses, as an isosurface is below; its writes stop a step queue.

**Regions defined by the solution.** A `where` region and an `isosurface`
([Regions defined by the solution](geometry.md#regions-defined-by-the-solution))
are placed on the solution at each write: a `where` region's fractions, and an
isosurface's elements, extracted anew from the cells' levels. The reductions
file's measure column is the region's at that time, and its `measures` are
`null`. With `average = true`, an isosurface is extracted anew at each
sample, and its reductions are those of the time averages per cell it
crosses, each cell weighed by the mean area (2D: length) of the isosurface in
it: the integral is the mean of the integrals, the mean that integral over
the mean area (the third column), and the extremes those of the cells it has
crossed; like a moving region's, its means are kept for those cells only.
A cell's area and its sums over the isosurface's points in it are exact,
rounded once, so they do not depend on the order of the points.
Isosurfaces take no `n_points`: their elements have no parameters to
place a grid of samples on; a [`[[write_data]]`](output.md#snapshots-of-regions)
entry with the isosurface as its region writes the values on its elements at
each write. When steps run ahead of the host ([`[run] step_queue`](parallel.md)),
these probes do not stop the queue, except an isosurface's that reads normals
(`MASS_FLUX` and the other fluxes) or `sampling = "point"` and lies on a mesh
with curved cells, is clipped by an `implicit` shape, or has a piece not cut
from one condition alone (a surface of shapes that a condition clips, or the
edge where a shape clips an isosurface): the device cuts the others itself,
clipped, flipped or of several pieces, the host's quadrature points bit for
bit.

**Point sampling.** With `sampling = "point"`, a static filled region
integrates the reconstruction over its own shape instead of `f V` times the
cell averages: a cell entirely inside is one sample of its cell value weighing
its volume (the integral of its reconstruction polynomial), and a cell the
region's surface cuts has quadrature points over its part inside, high-order
for curved surfaces and fitted to a few points of the reconstruction's
degree. On a mesh with [curved boundaries](meshes.md#curved-boundaries), the
cells at curved walls are integrated over their curved shapes. `integral` is
then exact for the reconstruction polynomials, and the third column is the
volume of that quadrature: the region's part in the domain to round-off for a
smooth surface.

### Grids in regions

A filled region with `n_points = [n_x, n_y]` (3D: `[n_x, n_y, n_z]`, each at
least 2) also writes samples at the nodes of a grid over the box around the
region and the mesh, those inside both, in grid order: the same values as
`points` probes at those nodes, in `format` (`csv`, `hdf5`, `vtkhdf` or `vtp`,
as vertices) with `sampling` as for points. Its reductions stay those of the
region's cells.

```toml
[[probes]]
name = "plume"
region = {type = "sphere", center = [0.5, 0.5, 0.5], radius = 0.2}
n_points = [32, 32, 32]
fields = ["T"]
sampling = "point"
format = "vtkhdf"
time_interval = 0.01
```

Give the region by name to measure exactly where a source or sponge acts:

**Control-volume balances.** The conserved variables and the flux variables
of the region's boundary give a region's instantaneous balances: with a
region probe of `RHO`, `RHOU` and `RHOE` (`integral`) and a probe of its
closed boundary with `MASS_FLUX`, `MOMENTUM_FLUX` and `ENTHALPY_FLUX`
(`integral`, `sampling = "point"`), d/dt of each integral plus the net
outflow is the source inside: zero for mass, minus the force on any body
inside for momentum, its heat and work for energy. The fluxes are
convective (pressure included), so viscous stresses and heat conduction
through the boundary are left out, and the time derivative comes from
successive outputs. [Tutorial 8](../tutorials/measuring.md) closes the
balances of a box around a cylinder this way.

```toml
[regions]
heater = {type = "sphere", center = [0, 0, 0], radius = 0.01, edge = 0.002}

[[sources]]
rhoE = "1 MW/m^3"
region = "heater"

[[probes]]
name = "heater"
fields = ["T"]
region = "heater"
```

Pitfalls:

- Values are cell averages (with `sampling = "point"`, point values at the
  quadrature points and cell values inside), so `min` and `max` are those of
  the samples, not of the field between them; with cell averages they
  include cells the region only touches.
- Only a surface or a filled region with `n_points` has samples: otherwise
  `type`, `format`, `file` and `samples` do not apply to a region probe.
- A [moving](geometry.md#moving-regions) filled region and one
  [defined by the solution](geometry.md#regions-defined-by-the-solution) take
  neither `sampling = "point"` nor `n_points`; a moving surface or curve
  takes `sampling = "point"` but not `n_points`.

### Probes of existing output

A probe added after the run, or a run that wrote too few, does not need a
rerun: `mallard post extract` sets the case up again from a restart file or a
snapshot and evaluates probes on its stored state, with the run's own probe
code. The case comes from the file's [run block](output.md#run-block) (every output of Mallard 0.10
and later records its resolved input), or from `-i input.toml`, which may add
probes the run did not have:

```sh
mallard post extract solut/restart_*.restart                  # every [[probes]] of the input, at each restart
mallard post extract solut/flow.vtkhdf --probe wake -o wake
mallard post extract solut/flow.vtkhdf --latest --region domain --fields RHO,RHOE
mallard post extract solut/flow.vtkhdf --times 0.1:0.5 --fields MASS_FLUX --reductions integral \
    --region '{type = "cut_plane", point = [0.5, 0, 0], normal = [1, 0, 0]}'
```

`--region` takes what a probe's `region` takes: a name of `[regions]` or of
the mesh (`domain`, a boundary or cell zone), or an inline table, a region or
a probe type; its files are `probe_extract.csv` and
`probe_extract_reductions.csv` (`--name` renames them). A boundary zone of
the input's `[[boundaries]]` is extracted as a [boundary probe](#boundary-data)
(`boundary = "ZONE"`): one sample per face, the face values the run's
boundary probes write, with `s` along the wall in 2D, the normals, `AREA` and
the face quantities, so a wall's distribution comes from any restart file or
snapshot (`--sampling point` for the reconstruction at the face centroids):

```sh
mallard post extract solut/restart_000400.restart --region cylinder --fields CP,CF,Y_PLUS --name cylinder
``` `--steps`, `--times`,
`--every` and `--latest` choose the snapshots, and `--snapshot vtkhdf`
also writes the chosen fields (`--fields`, of `--region` if given) as
`[[write_data]]` would have. Files go to `extract/` (`-o DIR`) under the names
the input gives them, every probe at every snapshot chosen whatever its
`interval`. [Regions defined by the solution](geometry.md#regions-defined-by-the-solution)
are placed on each file's state, as the run places them on its own: `--region
'{type = "isosurface", field = "T", value = 1500}'` gives the flame's area and
the flux through it at every snapshot. The report lists what it wrote and the
reductions of the last snapshot, each with its units:

```
$ mallard post extract solut/restart_000002.restart solut/restart_000004.restart
== Extract ================================================================================
  Files              solut/restart_000002.restart (restart), solut/restart_000004.restart (restart)
  Case               the resolved input in the run block of solut/restart_000002.restart
  Snapshots          2 of 2, t = 0.002 to 0.004 s
  Output             extract

== Snapshots ================================================================== 2 extracted
  #  t [s]  step  file
  0  0.002  2     restart_000002.restart
  1  0.004  4     restart_000004.restart

== Written ======================================================================== 2 files
  file                              kind   times  first t [s]  last t [s]  fields  format
  extract/probe_line.csv            table  2      0.002        0.004       9       CSV
  extract/probe_box_reductions.csv  table  2      0.002        0.004       15      CSV

== probe_box_reductions.csv ========================================= t = 0.004 s, the last
  column        value         units
  area          0.0799609423  m2
  INTEGRAL_RHO  0.079960745   kg m-1
  MEAN_RHO      0.999997533   kg m-3
  ...
```

`--format json` prints the same as one object. Under `mpirun -n N` the probes
are evaluated on N ranks, with the same values as on one.

The tables' run block lists each snapshot read with the run id, step and time
it records, so tables extracted into a run's directory are that run's to
[`mallard post convergence`](convergence.md#what-it-reads).

Pitfalls:

- The values are those the run's probe gave at that step: bit for bit from
  restart files and snapshots of the conservative variables (`RHO`, `RHOU`,
  `RHOE`, `RHOY_*`), to rounding from snapshots of `RHO`, `U` and `P`. Mixture
  snapshots need `P`, `T`, `U` and every `Y_*`, or the conservative variables.
- The file must be of the whole mesh (restart files, VTKHDF or XDMF
  snapshots), and the case's mesh must be the file's: run the command where
  the run ran, so that a mesh file named by a relative path is found.
- VTKHDF files record no step: their snapshots are numbered by their
  position in the files given, and `--steps` does not apply to them.
- Statistics (`MEAN_*`) and `[[forces]]`, `[integrals]` are not extracted,
  nor are [time-averaged probes](#time-averages) (`average = true`, or
  `MEAN_`/`COV_` variables): their averages are over the run's steps, which
  output does not hold. Without `--probe` they are skipped with a warning.

## Wall forces: `[[forces]]`

```toml
[[forces]]
zone = "cylinder"
interval = 10        # default 1
# file = "forces_cylinder.csv"
```

*Used in:*
[`sphere_mach3`](https://matthewbonanni.github.io/mallard/docs/examples/#sphere-mach3),
[`ellipsoid`](https://matthewbonanni.github.io/mallard/docs/examples/#ellipsoid),
[`sphere_axisymmetric`](https://matthewbonanni.github.io/mallard/docs/examples/#sphere-axisymmetric),
[`cylinder`](https://matthewbonanni.github.io/mallard/docs/examples/#cylinder),
[`sphere_re300`](https://matthewbonanni.github.io/mallard/docs/examples/#sphere-re300)
and [more](https://matthewbonanni.github.io/mallard/docs/examples/).

Writes `step, t` and the pressure and viscous force components of the fluid
on the zone, per unit depth in 2D (per radian in axisymmetric runs). Divide by
the dynamic pressure and a reference length (or area) for drag and lift
coefficients. On walls with a [wall model](les.md#wall-models-wall_model)
the viscous force is the modeled stress, and a last column `Q` gives the
modeled heat flux into the fluid.

## Domain integrals: `[integrals]`

```toml
[integrals]
interval = 1
budget = true        # kinetic-energy budget (LES), default false
```

*Used in:*
[`turbulent_hot_spot_2d`](https://matthewbonanni.github.io/mallard/docs/examples/#turbulent-hot-spot-2d),
[`vortex_ring_3d`](https://matthewbonanni.github.io/mallard/docs/examples/#vortex-ring-3d),
[`taylor_green_3d`](https://matthewbonanni.github.io/mallard/docs/examples/#taylor-green-3d),
[`isotropic_turbulence`](https://matthewbonanni.github.io/mallard/docs/examples/#isotropic-turbulence),
[`channel_retau180`](https://matthewbonanni.github.io/mallard/docs/examples/#channel-retau180)
and [more](https://matthewbonanni.github.io/mallard/docs/examples/).

Writes `integrals.csv` with the volume integrals of the kinetic energy,
enstrophy, squared dilatation and pressure dilatation, and of `|u|^2`,
`|omega|^2`, `rho^2`, `T` and `T^2` (from which mean squares and variances
follow). For decaying turbulence (the Taylor–Green
vortex) the dissipation rate is `-dE/dt`. With TENO, velocity gradients come
from the reconstruction polynomials (order-consistent: within 1% of spectral
derivatives of the same field). `budget = true` adds the
[kinetic-energy budget](les.md#low-dissipation-flux-and-the-budget):
molecular, SGS and numerical dissipation.

## See also

- [Input reference: `[[probes]]`](../input.md#probes), [`[[forces]]`](../input.md#forces), [`[integrals]`](../input.md#integrals)
- [Geometry](geometry.md): probe types, sample placement, reading probe files
- [Statistics](statistics.md): time averages, spectra and phase averages
- [Grid convergence](convergence.md): the order, extrapolated value and GCI of forces, integrals and probes over runs at several resolutions
- [Output](output.md): snapshots, the run record (which repeats the latest forces and integrals at each progress row), units and file formats
