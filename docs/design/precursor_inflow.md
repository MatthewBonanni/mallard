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
   of the inlet read every plane once for its time mean at each grid point,
   summed in plane order, and keep the record (or, with `resident_planes`,
   its start) on the device.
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
small next to the mesh behind such an inlet.

### Records larger than device memory

With `resident_planes = n` the device holds `n` slots, and the kernel reads
plane `m` from slot `slot_of(m)`, a table of the record's planes on the device
(-1: not resident). The values in the slots are the same numbers the whole
record holds, so the arithmetic, and the run, is bitwise the same; only where
the planes live changes.

The host moves the window (`InflowGenerator::prepare`) where it knows the time:

- **Steps by the host.** Before each stage's fill, from the step's start `t`
  to the stage's time (stages are not in time order).
- **Steps on the device.** The host does not know the device's time between
  its stops, so at each stop (`resume_device_steps`) it fills the window from
  `t` on as far as `n` slots reach (the latest end time whose stages read at
  most `n` planes, found by bisection on the analytic set of planes a time
  span reads, passes and blends included) and puts a time limit into the step
  queue's horizon: the device stops after the first step that ends past it.
  The limit lies three time steps (the last one, or the CFL number's) before
  the window's end, so the step that crosses it, which may be longer than the
  last, still reads resident planes.

Every rank computes the same limit from the same headers, `t` and `dt`, ranks
without inlet faces included, so all stop at the same step. The set of planes
a span reads carries a margin of a millionth of the spacing plus the time's
`rtype` rounding, so the device's time never selects a plane the host left out.
A plane already resident stays in its slot; only those the new window adds are
read, each file whole, on the host.

If a step outgrows the window anyway (its time step grew more than threefold
between stops), the kernel finds `slot_of(m) < 0`, sets a device flag, and the
run stops at the next progress row (the timed boundaries' check, on the device
or the host) with an error naming `resident_planes`, instead of reading other
planes. A window too small for the next steps' reach stops the run at the
refill, also naming it.

A background reader that double-buffers ahead of the device would avoid the
file reads at stops; the window's interface (`prepare` returning how far it
reaches) admits one without changing the kernel.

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

- **Velocity, and temperature or density.** The characteristic inlet's
  target is a velocity; its pressure is the inlet's own (the incoming acoustic
  wave relaxes to it). `fields = ["U", "T"]` (or `"RHO"`) loads one more
  component and a second kernel writes the face's target into
  `BoundaryData::char_thermo`, which the ghost state reads in place of the
  condition's temperature (the relaxed temperature of subsonic inflow, the
  density of supersonic inflow and of the time step's wave speed) when the
  condition carries the option bit `FACE_T` or `FACE_RHO`. Conditions without
  it take the same branches as before, so existing inputs are unchanged bit
  for bit. A density target is a temperature `T = p / (R rho)` at the inlet's
  pressure and gas constant, evaluated in the kernel from the condition, so a
  pressure that varies in time stays consistent. Only `char_thermo` at the
  stage is needed: the LODI relation's own target derivative is the normal
  velocity's. `mean_scale` stays the velocity's: a temperature's level is not
  a bulk velocity. Gas mixtures are excluded: their ghost thermodynamics
  (`bc_thermo`) are those of the condition's own temperature.
- **Bilinear in space, linear in time.** Second order in both and exact for
  linear fields. The plane grid is the user's: sampled as finely as the finer
  of the two meshes, bilinear interpolation onto the inlet's face centers
  loses little; the time spacing should be a fraction of the shortest resolved
  time (a cell's crossing time).
- **Oblique inlets.** The planes are normal to a coordinate axis (the plane
  probe's grid); the inlet need not be. `rotate` and `pivot` (with
  `translate`) are the rigid motion `x = R (q - pivot) + pivot + translate`
  carrying the planes onto the inlet, read as the probes' and regions'
  `rotate` is. Each face's center goes back to
  `q = R^T (x - translate - pivot) + pivot` at setup, where its normal must be the planes' axis, so its
  bilinear corner and fractions stay host-computed once; the kernel turns the
  interpolated velocity by `R`. Without `rotate` `R` is the identity, applied
  exactly at setup and skipped in the kernel.
- **Records larger than device memory** keep a window of `resident_planes`
  on the device ([above](#records-larger-than-device-memory)).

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
- **Oblique inlets.** On a box turned off every axis (and moved), an inlet
  with the same `rotate` and `translate` reads the planes at its faces carried
  back and gets their velocity turned, to round-off; without `rotate` it is
  rejected. A run on that box with `fields = ["U", "T"]` matches the serial
  run bit for bit on 2 to 4 ranks, with and without step graphs.
- **Temperature and density.** The targets of `fields = ["U", "T"]` and
  `["U", "RHO"]` are the record's mean plus `fluctuation_scale` times its
  fluctuation, to round-off, and `mean_scale` leaves them alone; in a run the
  planes' temperature (density) fills the cells at the inlet, which keep the
  inlet's own without `fields`.
- **Errors.** No `nscbc`, a `u` given, no planes, a blend over half the
  record, faces outside the planes, an uneven record, plane corners that
  share no coordinate, and `format = "planes"` on another probe type.

### A precursor channel feeding a spatially developing one (`examples/precursor_channel`)

**Setup.**

- Wall-modeled LES at `Re_tau = 2000` (the physics of
  `examples/channel_wmles/lm2000.toml`), 8 cells per half-height, bulk Mach 0.2.
- Precursor: periodic `2 pi h x 2h x pi h`, 48 × 16 × 24 hexahedra, a plane of
  33 × 49 points at `x = pi h` every `0.05 h/U_b`; the record is `t = 40-70`
  (601 planes, 23 MB on each device), after a spin-up from `wmles_channel.py init`.
- Main run: `4 pi h x 2h x pi h`, periodic in z, 96 × 16 × 24 hexahedra,
  started from the precursor at `t = 40` repeated twice along x
  (`tools/setup/tile_restart.py`); the inlet replays the record from `t = 40`, the outlet relaxes to the pressure
  (`beta = 0`) behind a sponge over `x > 10.5h`. Plane probes at
  `x = 0.25h, 3h, 6h, 9h` over `t = 5-25` (the run ends at 25, inside the
  record: no loop).
- Statistics from the planes (`tools/docs/precursor_inflow.py`): time and
  spanwise means, both walls folded; spectra of `u'` at `y = 0.25h`.

![Mean and RMS velocity profiles at four stations of the main run against the precursor's plane](../images/guide/precursor_inflow_profiles-light.svg#gh-light-mode-only)
![Mean and RMS velocity profiles at four stations of the main run against the precursor's plane](../images/guide/precursor_inflow_profiles-dark.svg#gh-dark-mode-only)

![Spanwise and frequency spectra of u' at y = 0.25h at four stations of the main run against the precursor's plane](../images/guide/precursor_inflow_spectra-light.svg#gh-light-mode-only)
![Spanwise and frequency spectra of u' at y = 0.25h at four stations of the main run against the precursor's plane](../images/guide/precursor_inflow_spectra-dark.svg#gh-dark-mode-only)

Against the precursor's plane:

| `x / h` | 0.25 | 3 | 6 | 9 |
|---|---|---|---|---|
| mean velocity, largest difference / `U_c` | 1.3% | 1.2% | 0.9% | 0.9% |
| peak `u_rms` | 0.82 | 0.93 | 0.97 | 1.00 |
| peak `v_rms` | 1.05 | 0.99 | 0.98 | 0.99 |
| peak `w_rms` | 0.86 | 0.92 | 0.96 | 0.98 |
| `u'` energy at `y = 0.25h` (spanwise spectrum) | 0.59 | 0.93 | 1.01 | 1.05 |
| `u'` energy at `y = 0.25h` (frequency spectrum) | 0.59 | 0.89 | 1.05 | 1.04 |

- **Mean.** The mean profile is the precursor's to 1.3% everywhere; the
  bulk velocity is 0.7% higher (1.007), within the compressible inlet's
  adjustment to its own pressure.
- **Inlet.** In the second cell the fluctuations of `u` and `w` are 14-18%
  low and `v` 5% high; the spectra show the loss at all scales but the
  largest, most at the highest wavenumbers. The first cells average the
  injected field over a cell (8 per half-height, as the plane's grid is twice
  as fine), and the characteristic inlet passes the normal velocity through
  its relaxed incoming wave.
- **Recovery.** Within 7% by `3h`, 5% by `6h` and 2% by `9h`, spectra
  included: the eddies are the precursor's, and need only to fill in what
  the inlet's cells filtered. With synthetic turbulence the same quantities
  take about `17h` ([synthetic_inflow.md](synthetic_inflow.md#spatially-developing-channel-at-re_tau-180-dns)),
  on a DNS where the cascade must also form.
- **Statistical uncertainty.** The main run averages over 20 `h/U_b`, the
  precursor over 30: the differences of 1-5% downstream are of the size of
  their sampling noise (`v_rms` near the center scatters by 3% between
  stations).
- **Cost.** The inlet's kernel and the plane probes are not visible in the
  step time (480 ms per step on 2 CPU threads for 36,864 cells under a
  shared machine's load).
