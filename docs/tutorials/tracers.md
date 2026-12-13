# Tracers in a cylinder wake

Tracers are massless particles that move with the gas. Released into the [cylinder tutorial](cylinder.md)'s
vortex street, they draw what the velocity field alone does not show: the paths fluid takes through an
unsteady flow, the smoke patterns an experiment would photograph, how long fluid stays in the
recirculation behind the cylinder, and how fast it crosses the wake. This tutorial adds tracers to the
developed wake from a restart file, follows them with every particle output Mallard has, and checks that
they move with the gas and that the residence time agrees with the size and speed of the recirculation.
It takes about 11 minutes on two CPU threads of a laptop: 3 for the flow, 8 with the tracers.

You will use: a restart file of one input as the initial state of another, tracer particles seeded at
points, on a lattice, and continuously at injectors, a named region, quantities integrated along each
path (age and time in a region), trajectories (pathlines), particle probes (statistics of the tracers
in a region), crossings of a line, time averages read by a line probe, and the particles of a restart
file in Python. Files: [`tutorials/tracers/`](../../tutorials/tracers). Setup: [Tutorials](index.md),
with the Python package installed; `mallard new tracers` sets up the same case with its scripts.

## 1. The case

The flow is the cylinder tutorial's: a cylinder of diameter D = 1 at Re = 100 and Mach 0.2, on the same
Gmsh mesh, in the same units (D = 1, density and sound speed 1, U = 0.2, so a time unit is D / a and the
flow passes the cylinder in 5). Shedding saturates by t = 60; the tracers enter there and are followed
for 120 time units, four shedding periods.

Tracers have no inertia: their Stokes number is zero, and each moves with the gas velocity at its
position, which Mallard evaluates from the reconstruction's polynomial in the tracer's cell
([tracers](../guide/particles.md#tracers-particles)). Three kinds of lines then differ in this unsteady
flow, and the tutorial draws all three:

| Line | What it is | Here |
|---|---|---|
| Streamline | Tangent to the velocity at one instant | From a snapshot of the velocity |
| Pathline | The path of one fluid particle over time | Trajectories of nine tracers released upstream |
| Streakline | Every fluid particle that passed one point, at one instant | The smoke of two ports at the cylinder's shoulders |

## 2. The flow, to a restart file

```bash
mkdir -p run/tracers && cd run/tracers
cp $MALLARD/tutorials/tracers/flow.toml $MALLARD/tutorials/tracers/input.toml .
gmsh $MALLARD/tutorials/cylinder/cylinder.geo -2 -o cylinder.msh     # 13,000 cells
$MALLARD/build/src/mallard -i flow.toml --kokkos-num-threads=2
cp "$(ls solut/flow_*.restart | tail -n 1)" flow.restart
```

[`flow.toml`](../../tutorials/tracers/flow.toml) is the cylinder tutorial's input run to t = 60, with one
writer of restart files instead of snapshots:

```toml
[[write_data]]
prefix = "./solut/flow"
format = "restart"
time_interval = 60.0
```

It writes `solut/flow_000000.restart` at the start and the developed wake, `solut/flow_<step>.restart`, at
t = 60, in 25,500 steps and under 3 minutes. The last one, copied to `flow.restart`, is where
[`input.toml`](../../tutorials/tracers/input.toml) starts:

```toml
[initialize]
type = "restart"
file = "flow.restart"
```

A restart file written without particles seeds them, so this is how tracers go into a flow that has
already developed ([restarts](../guide/particles.md#restarts)). The log says so under *Initial state*:
`restart from flow.restart (step 25531, t = 60; written by another input)`.

## 3. The tracers

```toml
[regions.bubble]
type = "difference"
a = {type = "rectangle", center = [0.95, 0.0], size = [1.9, 1.0]}
b = {type = "disk", center = [0.0, 0.0], radius = 0.5}

[particles]
type = "tracer"
points = [[-3.0, -0.6], [-3.0, -0.45], [-3.0, -0.3], [-3.0, -0.15], [-3.0, 0.0],
          [-3.0, 0.15], [-3.0, 0.3], [-3.0, 0.45], [-3.0, 0.6]]

[particles.lattice]
lo = [0.55, -0.45]
hi = [1.85, 0.45]
n = [16, 16]

[[particles.injectors]]
name = "port_top"
point = [0.0, 0.56]
rate = 50.0
```

`bubble` is the recirculation zone, named once in [`[regions]`](../guide/geometry.md#named-regions) for
the quantity, the probe and the trajectories below: the box behind the cylinder up to x = 1.9, where the
time-averaged flow on the axis stops reversing (section 7), less the cylinder. The tracers enter three
ways ([seeding](../guide/particles.md#seeding)):

- nine `points` on a line three diameters upstream, whose paths are the pathlines;
- a `lattice` of 16 × 16 filling the bubble, whose washout gives the residence time;
- two `injectors` at the cylinder's shoulders, `port_top` and `port_bottom`, each releasing 50 tracers per
  time unit at its point, a smoke port just outside the cylinder's boundary layer. They carry on for the
  whole run, so the smoke is a streakline.

Ids follow that order: 0 to 8 for the points, 9 to 264 for the lattice, then the smoke as it is released.

Each tracer carries two [quantities](../guide/particles.md#per-particle-quantities), integrated along its
path with the time integrator's accuracy:

```toml
[[particles.quantities]]
name = "AGE"
integral = "1"

[[particles.quantities]]
name = "T_BUBBLE"
integral = "in(bubble)"
```

`AGE` is the time since its release, `T_BUBBLE` the time it has spent in the bubble, every visit added up.
They are recorded by the outputs that follow the particles:

| Output | Geometry | What it writes | File |
|---|---|---|---|
| `[[particles.trajectories]]` `upstream` | the tracers seeded in a box around the nine points | their positions and the gas velocity at them, every 0.1 | `particle_trajectories_upstream.csv` |
| `[[particles.trajectories]]` `bubble` | the tracers seeded in `bubble` | their positions and `T_BUBBLE`, every 0.5 | `particle_trajectories_bubble.csv` |
| `[[particles.probes]]` `bubble` | the tracers in `bubble` | their count, and the mean, spread and range of `T_BUBBLE` and `AGE`, every 20 steps | `particle_probe_bubble.csv` |
| `[[particles.probes]]` `wake` | the tracers in 1 < x < 11, abs(y) < 3 | the same of `U_X`, `U_Y` and `AGE`, every 100 steps | `particle_probe_wake.csv` |
| `[[particles.crossings]]` `x8` | the line x = 8 | a row per crossing: where, which way, `AGE` and `T_BUBBLE` | `particle_crossings_x8.csv` |

A trajectory follows the tracers by where they were seeded, wherever they go
([trajectories](../guide/particles.md#particle-trajectories)); a probe counts the tracers that are in its
region at each sample, whichever they are ([probes](../guide/particles.md#particle-probes)). The crossings
line is the boundary of a half space, the side x < 8
([crossings](../guide/particles.md#particle-crossings)):

```toml
[[particles.crossings]]
name = "x8"
region = {type = "boundary", of = {type = "half_space", point = [8.0, 0.0], normal = [1.0, 0.0]}}
fields = ["AGE", "T_BUBBLE"]
```

The gas has its own measurements: the forces on the cylinder, a snapshot of `U_X`, `U_Y` and `VORTICITY`
every 2 time units, the time average of `U_X` from t = 60 (`[statistics]`), and a line probe of that
average along the wake axis. A restart file at the end, `solut/end_<step>.restart`, holds every tracer
and its quantities.

## 4. Run

```bash
$MALLARD/build/src/mallard -i input.toml --kokkos-num-threads=2
```

This is 51,000 steps, about 8 minutes on two threads. The startup lists the tracers and each output:

```text
  Particles              265 tracers, 12,267 slots per rank
  Particle quantity      AGE: integral of 1
  Particle quantity      T_BUBBLE: integral of in(bubble)
  Particle probe         bubble: particles in bubble, every 20 steps, T_BUBBLE, AGE -> particle_probe_bubble.csv
  Particle probe         wake: particles in rectangle, every 100 steps, U_X, U_Y, AGE -> particle_probe_wake.csv
  Particle crossings     x8: crossing boundary(half_space), AGE, T_BUBBLE -> particle_crossings_x8.csv
  Particle trajectories  upstream: every 0.1, seeded in rectangle, U -> particle_trajectories_upstream.csv
  Particle trajectories  bubble: every 0.5, seeded in bubble, T_BUBBLE -> particle_trajectories_bubble.csv
  Particle injector      port_top: 50 parcels/s at (0, 0.56)
  Particle injector      port_bottom: 50 parcels/s at (0, -0.56)
```

The slots are the room each rank keeps for tracers: the seeds and all the smoke the injectors release over
the run, 12,000 tracers. Every slot costs time each step, filled or not, which is why the tracers add
half to the flow's cost here ([performance](../guide/particles.md#performance)). The plot script reads
every file and prints the measurements of the next sections:

```bash
python3 $MALLARD/tutorials/tracers/plot_tracers.py . --out .
```

## 5. Three kinds of lines

![Streamlines of the wake at t = 180 over the vorticity, the streaklines of the two smoke ports at the same instant, and the pathlines of nine tracers released upstream](../images/tutorials/tracers_lines-light.svg#gh-light-mode-only)
![Streamlines of the wake at t = 180 over the vorticity, the streaklines of the two smoke ports at the same instant, and the pathlines of nine tracers released upstream](../images/tutorials/tracers_lines-dark.svg#gh-dark-mode-only)

**Streamlines** (top) come from the last snapshot alone. Seen from the cylinder, they close around the
vortex forming behind it and only wave further downstream, where the street's vortices move with the
stream: in the frame of the cylinder, a vortex carried downstream has no closed streamlines.

**Streaklines** (middle) are the smoke at the same instant, colored by the time since each tracer left its
port: the classic picture of the Kármán street. The boundary layers carry the smoke into the shear layers,
which roll up into the vortices, and the vortices carry it downstream, older the further it went. The
smoke is what an experiment photographs, and it is not the streamlines: it shows where fluid that passed
the ports went, so it keeps the vortices' shape after the streamlines have stopped showing them.

**Pathlines** (bottom) are the nine upstream tracers, the rows of each `id` of
`particle_trajectories_upstream.csv`. They spread around the cylinder, and those that pass close to it are
caught in the forming vortices and leave across the wake, crossing each other's paths. The tracer from
(-3, -0.15) stalls for more than a shedding period just behind the bubble's end, near x = 2.3, where the
gas almost stops, and is swept across the axis and back before it leaves; the one from the axis spends
3 time units in the bubble.

## 6. Do the tracers follow the gas?

A tracer's velocity is by definition the gas velocity at its position; what can go wrong is the
evaluation and the time integration. `particle_trajectories_upstream.csv` has both sides: the positions,
whose time derivative (second-order differences of the rows, 0.1 apart) is the tracer's velocity, and
`U_X`, `U_Y`, the gas velocity the run evaluated at it. In the refined part of the mesh, x < 12:

```text
tracer velocity from its positions against the gas velocity at it, x < 12: max 5.1e-03 U, rms 2.7e-04 U over 8305 samples; beyond, on the coarse triangles: max 6.4e-02 U
against the snapshots' cell values interpolated linearly to the tracer, x < 12: median 1.5e-03 U, 95th percentile 6.9e-03 U over 412 samples
```

The difference is the error of the finite differences, a few 10⁻⁴ U. The few larger values, and all of them
past x = 12 where the triangles grow to 2 D, are steps of the gas velocity as a tracer crosses from one
cell into the next: each cell has its own polynomial, and on cells as large as the vortices their values
at a shared face differ by several percent of U. The second line compares with something the particles did not
use, the snapshots' cell averages interpolated linearly to the tracer at the snapshot times, which the
trajectory rows hit: they agree to 0.15% of U, the error of the linear interpolation.

![The transit times of the smoke to x = 8, the mean velocity and spread of the tracers in the near wake, and the cross-stream velocity of one tracer from its path against the gas velocity at it](../images/tutorials/tracers_lagrangian-light.svg#gh-light-mode-only)
![The transit times of the smoke to x = 8, the mean velocity and spread of the tracers in the near wake, and the cross-stream velocity of one tracer from its path against the gas velocity at it](../images/tutorials/tracers_lagrangian-dark.svg#gh-dark-mode-only)

The right panel shows it for the tracer from (-3, 0.15): its cross-stream velocity from its path, the gas
velocity at it, and the snapshots' values, one curve. The tracer accelerates sideways around the cylinder
at t = 75, then swings with each vortex it meets.

## 7. Residence time in the recirculation

```text
Strouhal number 0.1653 (references 0.164-0.166), shedding period 30.3
mean bubble: reverse flow on the axis to x = 1.913, length L = 1.413 D behind the cylinder; strongest mean reverse flow 0.173 U
seeded in the bubble: 256 tracers, 6.6% still inside after 120; time in the bubble up to then: 39.5 from the fraction inside, 39.5 from T_BUBBLE; e-folding time of the tail 46.2, so a mean residence time of 42.6
against the bubble: tau U / L = 6.0, tau u_rev / L = 1.04, tau / period = 1.41
```

The shedding is the cylinder tutorial's: the lift's period gives St = 0.165, within the references. The
time-averaged axial velocity on the axis (left) is negative from the cylinder to x = 1.91: the mean
recirculation bubble is L = 1.41 D long, and its reverse flow peaks at 0.17 U.

![The time-averaged axial velocity on the wake axis with the bubble's end, the tracers in the bubble against time, and the distribution of the seeds' times in the bubble](../images/tutorials/tracers_residence-light.svg#gh-light-mode-only)
![The time-averaged axial velocity on the wake axis with the bubble's end, the tracers in the bubble against time, and the distribution of the seeds' times in the bubble](../images/tutorials/tracers_residence-dark.svg#gh-dark-mode-only)

The 256 seeds wash out of the bubble (middle) in two stages. Half leave in the first 20 time units, the
fluid that the vortex forming at the restart takes along; the rest leaves more slowly, by a factor e
every 46 time units, 1.5 shedding periods, as each vortex shed takes a share of the bubble's fluid and
the bubble also draws some back. The mean residence time is the integral of the fraction still inside:
39.5 up to the run's end, and 42.6 with the exponential tail after it. The quantity `T_BUBBLE` measures
the same from each tracer's own clock (right): its mean over the seeds, 39.5, is the same number, as it
must be, since the integral of the count inside over time is the sum of the times each tracer spent
inside. The distribution is wide: many seeds leave within a few time units, and some stay the whole run.

Is 43 reasonable? The free stream passes the bubble in L / U = 7, six times faster: the bubble's fluid is
not swept out by the stream. Moving at the bubble's own velocity scale, its reverse flow of 0.17 U, the
fluid needs L / u_rev = 41 to cross it once: the residence time is one crossing of the bubble at the
speed of the flow inside it, and about one and a half shedding periods. The bubble is renewed by the
shedding, not by the stream.

The probe `bubble` counts every tracer inside, seeds or not (middle, orange): from t = 72 the smoke fills
the bubble, five to six times as many tracers as the seeds at their start, and the count rises and falls twice a
period, once for each vortex shed. Its `MEAN_T_BUBBLE` column is the mean time in the bubble of the
tracers inside at each sample.

## 8. Lagrangian statistics

```text
smoke at x = 8: 5514 tracers, mean transit time 65.7 (8 D at U: 40, so a mean speed of 0.61 U); 71% spent over 0.5 in the bubble
tracers in the near wake (1 < x < 11, |y| < 3), second half of the run: 6390 on average, mean u 0.704 U, standard deviations of u and v 0.281 U and 0.153 U
```

`particle_crossings_x8.csv` has a row for each tracer crossing x = 8, with its age: the transit time from
its port (section 6's figure, left). A transit time T can only be seen for smoke released in the run's first
120 - T, so the script weights each crossing by the inverse of that window. The smoke takes 66 time units
on average to cover the 8 diameters, a mean speed of 0.61 U: the fluid of the shear layers starts slow in
the boundary layer, and most of it (71%) passes through the bubble before it is shed, which takes it
longest. Transit times longer than the run's 120 are not seen at all.

The probe `wake` gives statistics over the tracers in the near wake at each sample (middle): their
number, here about 6,400 once the smoke has filled the wake, and the mean and standard deviation of the
gas velocity at them. Their mean streamwise velocity, 0.70 U, is the mean over the fluid that left the
ports, which the vortices concentrate, not the mean of the flow at a point: a Lagrangian average.

## 9. Things to try

- **Heavier particles.** Change `type = "tracer"` to `type = "solid"` with a `density` and `diameter`
  ([solid particles](../guide/particles.md#solid-particles)): above a Stokes number of about 0.1 the
  particles are flung out of the vortices and the bubble empties faster; the
  [`particle_wake`](https://matthewbonanni.github.io/mallard/docs/examples/#particle-wake) example runs
  four Stokes numbers on a finer mesh.
- **Visits.** `T_BUBBLE` adds every visit. `first_time = "x > 1.9"` records when each tracer first leaves the
  bubble downstream, the residence time of a first visit.
- **A longer run.** `t_stop = 300` follows the seeds' tail to 1% and shows whether its decay stays
  exponential.
- **ParaView.** `particle_fields = ["AGE", "T_BUBBLE"]` in the `[[write_data]]` snapshot writes the tracers
  with the gas at every snapshot, to watch the smoke move
  ([particle snapshots](../guide/particles.md#particle-snapshots)).

Next: back to the [tutorials](index.md).
