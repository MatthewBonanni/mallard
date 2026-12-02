# Precursor inflow

Status: implemented (`[[probes]]` of `type = "plane"` with `format = "planes"`,
and `[boundaries.precursor]` of `inlet_state` with `nscbc`). Issue
[#325](https://github.com/MatthewBonanni/mallard/issues/325).

A spatially developing simulation of a wall-bounded flow (a channel, a pipe, a
boundary layer before a step or a cavity) needs turbulence at its inlet that is
already in equilibrium. [Synthetic turbulence](synthetic_inflow.md) gives the
right Reynolds stresses but not the eddies that carry them: a channel fed with
it takes about 17 half-heights to recover. A precursor, a periodic simulation
of the upstream flow, has those eddies; recording a plane of it and replaying
it at the inlet brings them in with their statistics, correlations and spectra
([Wu 2017](../references.md#wu-2017)). Mallard's requirements on top of that:

- **Different meshes.** The precursor's mesh, resolution and partition differ
  from the main run's; the inlet's faces have no (i, j) indexing.
- **GPUs and step graphs.** The inflow is evaluated on the device at every
  stage, inside the step's CUDA graph.
- **MPI.** The targets are bitwise the same on any number of ranks, whatever
  the precursor ran on.
- **Restarts.** A restarted main run reproduces an uninterrupted one bitwise.

## Writing: a plane probe

The precursor writes the planes with a `[[probes]]` entry rather than a writer
of its own. A probe already locates its samples in the owned cells, evaluates
point values of the reconstruction on the device, gathers them on rank 0 in
sample order (so its output does not depend on the partition), lands the
time step on `time_interval`, is staged in step graphs, and resumes after a
restart. Two additions:

- **`type = "plane"`**: a uniform grid between two corners on a plane normal
  to a coordinate axis, ends included (`probe::Geometry::plane`). A grid of
  points rather than a cut plane: the inlet needs values at known points,
  which an exact cut gives per cell. Including both ends makes a periodic
  direction need no wrapping in the reader: its first and last points are the
  same point of the precursor.
- **`format = "planes"`**: one file per output, `<file>/<n>.plane`, `n` the
  output time over `time_interval` (`src/io/inflow_plane.cpp`). A text line
  and a line of JSON (grid, time, step, fields), then little-endian float64
  values. A file per plane is written once and never changed (the
  [write-once outputs](output_objects.md#write-once-outputs)), any subset of
  planes is a directory listing, and a reader needs no HDF5 (an optional
  dependency). A directory holds one history: a fresh precursor removes the
  plane files already there, a restarted one moves those after its restart
  time to `.rewound/`.

Rejected: an HDF5 file of all planes, chunked by plane. It needs HDF5, it
changes as it grows (no hash until the run ends), and the reader would load
it whole anyway (below).

## Reading: `[boundaries.precursor]`

`PrecursorInflow` is the second `InflowGenerator`, beside `SyntheticInflow`:
both write the per-face target velocity `BoundaryData::char_target` (and
`char_target_next` at the end of the step) of an `inlet_state` with `nscbc`,
whose injection through the incoming acoustic wave
([synthetic_inflow.md](synthetic_inflow.md#injection-through-inlet_state-with-nscbc))
they share.

1. **Setup.** Every rank lists the directory and reads every header, so all
   agree on the record: planes from `start_time` on, evenly spaced (to
   `1e-6` of the spacing), of one grid and set of fields. Each face finds its
   cell of the grid and its bilinear fractions on the host. Ranks with faces
   of the inlet load every plane's velocity onto the device, with its time
   mean at each grid point, summed in plane order.
2. **Each stage.** One kernel over the faces: the record time, the loop's
   pass and position (from the device's time), and per component the
   bilinear, linearly time-interpolated value, its fluctuation about the mean,
   the blend at the start of a pass, and the scales
   ([theory](../theory/les.md#precursor-inflow)). It reads the time from the
   device scalar, branches on nothing the host decides, and allocates
   nothing: the step graph captures it.
3. **No state.** The target is a function of the time and the files: a
   restart, a partition or a graph replays the same arithmetic.

Loading the whole record costs 8 bytes per component, point and plane on each
device with inlet faces: 100 MB for 1,000 planes of 65 × 65 points in 3D,
small next to the mesh behind such an inlet. Streaming planes from the files
during the run would need host work per step, which step graphs exclude, or
a background reader double-buffering into device memory, which a later
change can add behind the same interface if records outgrow device memory.

### Loops and blending

A main run longer than the record loops over it. Plain wrapping jumps from the
record's last plane to its first, and the jump enters the inlet's incoming
wave (`-Z du_t/dt`) as an acoustic pulse. Each pass after the first therefore
starts with the record's last `blend_time` faded into its first, the two
fluctuations (about the record's time mean) weighted by `w` and `1 - w` and
divided by `sqrt(w^2 + (1 - w)^2)`: for uncorrelated ends of equal variance the
variance holds through the blend, and at `w = 0` the target is where the pass
before ended. The default blend is one plane spacing, the shortest that never
jumps.

### Choices

- **Velocity only.** The characteristic inlet's target is a velocity; its
  pressure and temperature are the inlet's own (the incoming waves relax to
  them). A low-Mach precursor's density and temperature fluctuations are
  small; a hot or reacting precursor's would need per-face temperature
  targets, a later extension of the same files (they hold any probe fields).
- **Bilinear in space, linear in time.** Second order in both and exact for
  linear fields. The plane grid is the user's: sampled as finely as the finer
  of the two meshes, bilinear interpolation onto the inlet's face centers
  loses little; the time spacing should be a fraction of the shortest resolved
  time (a cell's crossing time).
- **Normal axes.** The plane and the inlet are normal to the same coordinate
  axis, as the synthetic inflow's inlet is. `translate` moves the plane in
  the inlet's plane; a rotated inlet would rotate the velocity too.

## Validation

### Unit tests (`test/precursor_inflow_test.cpp`)

- **Plane files.** Values, time, step and grid read back bit for bit; a file
  short of its values, or with bytes after them, is rejected.
- **Space.** A precursor holding a linear velocity field writes its plane, and
  an inlet on another mesh (2D: triangles), moved onto it with `translate`,
  gets the field at its faces, both to round-off.
- **Time and loops.** On a synthetic record linear in space and time plus a
  sine: the targets within the record, after `start_time`, on the second and
  third passes with and without a blend, and with the scales, match the
  formulas to round-off; across the loop the target is continuous.
- **Ranks.** A precursor on 1 and on 3 ranks writes the same planes bit for
  bit, landing on their times; a fresh run removes an earlier run's planes.
- **Main run.** Fed by an undistributed precursor's planes on another mesh, a
  run of 20 steps that loops over the record matches the serial run bit for
  bit on 2 to 4 ranks, with and without step graphs.
- **Restarts.** 40 steps equal 20 + 20 from a restart, bitwise, across a loop
  with a blend.
- **Errors.** No `nscbc`, a `u` given, no planes, a blend over half the
  record, faces outside the planes, an uneven record, plane corners that
  share no coordinate, and `format = "planes"` on another probe type.

### A precursor channel feeding a spatially developing one (`examples/precursor_channel`)

**Setup.**

- Wall-modeled LES at `Re_tau = 2000` (the physics of
  `examples/channel_wmles/lm2000.toml`), 8 cells per half-height, bulk Mach 0.2.
- Precursor: periodic `2 pi h x 2h x pi h`, 48 × 16 × 24 hexahedra, a plane of
  33 × 49 points at `x = pi h` every `0.05 h/U_b` over `t = 100-150`.
- Main run: `4 pi h x 2h x pi h`, periodic in z, 96 × 16 × 24 hexahedra,
  started from the precursor at `t = 100` repeated twice along x; the inlet
  replays the record from `t = 100`, the outlet relaxes to the pressure
  (`beta = 0`) behind a sponge over `x > 10.5h`. Plane probes at
  `x = 0.25h, 3h, 6h, 9h` over `t = 10-50`.

RESULTS
