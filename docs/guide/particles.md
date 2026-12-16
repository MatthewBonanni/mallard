# Particles

Mallard tracks Lagrangian particles through the flow, on the device, in 2D and
3D, serial and on many ranks. Massless tracers move with the gas velocity at
their position, for pathlines, residence times and other Lagrangian analyses;
[solid particles](#solid-particles) have inertia: drag, gravity and the forces of
the gas accelerate them, convection heats them, and walls rebound or catch
them. Each particle can carry
[quantities](#per-particle-quantities) along its path (time integrals, extrema,
first times, turns about an axis), and [probes](#particle-probes) give
statistics of the particles in a region. With
[two-way coupling](#two-way-coupling) solid particles act on the gas,
[evaporating droplets](#evaporating-droplets) give it their vapor, and
[dispersed-phase fields](#dispersed-phase-fields) put them on the mesh.
Particles enter at points, on a lattice, at random in a region or on inlets,
at the start or continuously ([Seeding](#seeding)), with size distributions.
[Snapshots](#particle-snapshots) write every particle, with the mesh or
alone, [crossings](#particle-crossings) record the particles leaving
through a boundary or crossing a surface, [fluxes](#particle-fluxes) count
them per interval, and [trajectories](#particle-trajectories)
follow a subset of them through the run. Sprays follow in later releases
([#291](https://github.com/MatthewBonanni/mallard/issues/291)).

- [Which particles?](#which-particles)
- [Tracers](#tracers-particles), [seeding](#seeding), [restarts](#restarts) and [boundaries](#boundaries)
- [Solid particles](#solid-particles): [drag](#drag-laws), [stiff particles](#stiff-particles), [walls](#walls)
- [Per-particle quantities](#per-particle-quantities) and [particle probes](#particle-probes)
- [Accuracy](#accuracy), [performance](#performance) and a [checklist](#checklist)

The [tracers tutorial](../tutorials/tracers.md) adds tracers to a developed
cylinder wake and measures pathlines, streaklines and a residence time step by
step.

The models are in the theory manual's
[Lagrangian particles](../theory/particles.md), their discretization and its
accuracy in [Numerical methods for particles](../numerics/particles.md); the
measured orders of accuracy in the
[verification manual](../verification/index.md#lagrangian-particles).

## Which particles?

The particles are *point particles*: each is much smaller than the cells and
the smallest eddies around it, sees the gas as undisturbed at its center, and
moves on its own, without collisions with other particles and, unless coupled
[two-way](#two-way-coupling), without acting on the gas (one-way coupling). That describes dilute suspensions, with a
volume fraction of particles below about 10⁻⁶ (a mass loading of 0.2% for
glass beads in air), and every tracer study.

A solid particle forgets its velocity in its **relaxation time**
$\tau = \rho_p d^2 / (18 \mu f)$, where $\rho_p$ is its material density, $d$
its diameter, $\mu$ the gas viscosity and $f \ge 1$ the drag correction (1
for creeping flow). Compared with a time scale of the flow $\tau_f$ (an eddy's
turnover time, a vortex's period, the time to cross a nozzle), it gives the
**Stokes number** $St = \tau / \tau_f$:

| $St$ | The particle | Use |
|---|---|---|
| $\ll 1$ (below 0.05) | follows the gas, plus its settling velocity $\tau g$ | `tracer` if settling does not matter; `solid` for settling smoke, fog, fine dust ([stiff particles](#stiff-particles)) |
| about 0.1 to 10 | lags the gas, is flung out of vortices, overshoots turns, hits walls | `solid` |
| $\gg 1$ (above 10) | moves almost ballistically; the gas changes its course slowly | `solid` |

Typical relaxation times in air at 300 K and 1 bar ($\mu$ = 1.8 × 10⁻⁵ Pa s),
with Schiller-Naumann drag at the terminal velocity:

| Particle | $d$ | $\tau$ | Terminal velocity | $Re_p$ at it |
|---|---|---|---|---|
| Water droplet | 1 µm | 3.1 µs | 0.030 mm/s | 2 × 10⁻⁶ |
| Water droplet | 10 µm | 0.31 ms | 3.0 mm/s | 0.002 |
| Water droplet | 100 µm | 26 ms | 0.25 m/s | 1.6 |
| Glass bead (2500 kg/m³) | 10 µm | 0.77 ms | 7.5 mm/s | 0.005 |
| Glass bead (2500 kg/m³) | 100 µm | 57 ms | 0.56 m/s | 3.6 |

$\tau$ grows as $d^2$: a factor 10 in diameter is a factor 100 in Stokes
number. In a jet of 10 m/s through a 1 cm nozzle ($\tau_f$ = 1 ms), the 10 µm
droplets have $St$ = 0.3 and the 1 µm ones $St$ = 0.003.

![Particles released at the gas velocity in solid-body rotation: tracers circle, inertial particles spiral out faster the larger their Stokes number](../images/guide/particle_stokes_spirals-light.svg#gh-light-mode-only)
![Particles released at the gas velocity in solid-body rotation: tracers circle, inertial particles spiral out faster the larger their Stokes number](../images/guide/particle_stokes_spirals-dark.svg#gh-dark-mode-only)

*Particles released at the gas velocity in gas rotating at $\Omega$ (Mallard
runs of the [`particle_centrifuge`](https://matthewbonanni.github.io/mallard/docs/examples/#particle-centrifuge)
flow, dots every quarter of a turn, against the exact spirals, lines):
tracers ($St = 0$) circle forever; inertial particles lag the rotation and
spiral out, fastest near $\Omega\tau = 1$.*

## Tracers: `[particles]`

```toml
[particles]
type = "tracer"

[particles.lattice]
lo = [0.1, 0.1]
hi = [0.9, 0.9]
n = [9, 9]

[[write_data]]
prefix = "tracers"
particle_fields = ["U"]
time_interval = 0.1
```

*Used in:*
[`cad_regions`](https://matthewbonanni.github.io/mallard/docs/examples/#cad-regions),
[`tracer_vortex`](https://matthewbonanni.github.io/mallard/docs/examples/#tracer-vortex),
[`couette_dispersion`](https://matthewbonanni.github.io/mallard/docs/examples/#couette-dispersion),
[`particle_settling`](https://matthewbonanni.github.io/mallard/docs/examples/#particle-settling),
[`particle_bounce`](https://matthewbonanni.github.io/mallard/docs/examples/#particle-bounce)
and [more](https://matthewbonanni.github.io/mallard/docs/examples/).

A tracer is a zero-Stokes particle: massless, its velocity the gas velocity
where it is, with no effect on the flow. Mallard evaluates that velocity from
the reconstruction's own polynomial in the particle's cell, not from cell
averages, and advances the positions as part of the time integrator's state,
so pathlines converge at the order of the scheme in space (fourth order with
TENO of `order = 4`, second order with MUSCL) and at the integrator's order in
time (first with `FE`, third with `SSPRK3`, fourth with `RK4`). Results are
bitwise the same on any number of ranks.

| Key | Default | Meaning |
|---|---|---|
| `type` | required | `"tracer"` |
| `points` | none | Seed points, `[[x, y], ...]` (`[[x, y, z], ...]` in 3D) ([Seeding](#seeding)) |
| `lattice` | none | A table `lo`, `hi`, `n`: a lattice of `n[d]` points per direction from `lo` to `hi` (one point along a direction: its middle) ([Seeding](#seeding)) |
| `injectors` | none | Particles at random in a region, on boundary zones or at a point, at the start or continuously ([Injectors](#injectors)) |
| `capacity` | the number of particles, and those the [injectors](#injectors) emit over the run | Particles a rank can hold |
| `seed` | 0 | Seed of the injectors' and the subgrid dispersion's random numbers |
| `subgrid_dispersion` | `false` | The seeds, and the injectors by default, move with a subgrid velocity besides the resolved one ([Subgrid dispersion](#subgrid-dispersion)) |

### Seeding

Particles enter the run in these ways, which combine freely:

| How | Keys | When |
|---|---|---|
| At given points | `points` | At the start |
| On a regular lattice | [`[particles.lattice]`](#tracers-particles) | At the start |
| At random in a region, on boundary zones or at a point | [`[[particles.injectors]]`](#injectors) with `count`, or `mass` (solid particles) | All at once, at the start (or at its `start`) |
| At random in a region, on boundary zones or at a nozzle, continuously | [`[[particles.injectors]]`](#injectors) with `rate` or `mass_flow` | Every step from `start` to `end` |
| From a restart file | [`[initialize] type = "restart"` or `"remap"`](#restarts) | The file's particles continue (relocated onto the mesh by a `remap`); a file without particles seeds them as above |

1000 tracers at random in a disk at the start:

```toml
[particles]
type = "tracer"

[[particles.injectors]]
name = "cloud"
region = {type = "disk", center = [0.5, 0.5], radius = 0.2}
count = 1000
```

2 g of 50 µm droplets at random in a disk at the start (`mass` is the total;
per meter of depth in 2D), as parcels of 1000 droplets, each at the gas
velocity where it lands:

```toml
[particles]
type = "solid"
density = 800.0
weight = 1e3

[[particles.injectors]]
name = "cloud"
region = {type = "disk", center = [0.5, 0.5], radius = 0.2}
mass = 2e-3
diameter = 50e-6
```

20000 tracers per second at random in a rectangle, until t = 0.1:

```toml
[[particles.injectors]]
name = "smoke"
region = {type = "rectangle", center = [0.2, 0.5], size = [0.1, 0.4]}
rate = 2e4
end = 0.1
```

`region` is any filled region (shapes of
[Geometry](geometry.md), `"domain"`, a cell zone) or boundary zones, and
`point` a single point; solid particles also take a velocity and a diameter
or size distribution ([Injectors](#injectors)), and start at the gas velocity
(and temperature, with heat transfer) where they enter unless given one, as
seeds do. Random places are the same on
any number of ranks and after restarts.

![Parcels released at random in an annulus, colored by diameter, and parcels released at a rate in a disk and moving out of it, colored by the time they entered](../images/guide/particle_region_release-light.svg#gh-light-mode-only)
![Parcels released at random in an annulus, colored by diameter, and parcels released at a rate in a disk and moving out of it, colored by the time they entered](../images/guide/particle_region_release-dark.svg#gh-dark-mode-only)

*Two Mallard runs of solid particles (density 1000) into air at rest on a
12 × 8 mesh (gray) of 60 × 40 mm, cropped to the parcels. Left: `mass = 1.25e-5` (12.5 mg per meter of depth) at
once in an annulus of radii 8 and 16 mm, `weight = 100`, diameters uniform by
number in [20, 60] µm: 2984 parcels, uniform in area (49.2% inside the radius
that halves the area). Their mass is 12.87 mg, 3.0% above `mass`, because the
diameters drawn have a mean d³ 3.0% above the distribution's, about twice its
standard deviation for 2984 parcels (1.4%). Right: `rate = 4e5` (parcels per second) in a disk of
radius 6 mm with `velocity = [2.0, 0.0]` and 100 µm particles: after 10 ms the
4000 parcels (rate × time) fill the disk, and those that entered first have
left it downstream.*

Ids follow the seeds: the `points` first, in order, then the lattice with `x`
varying fastest, then the injected particles in the order they entered (those
released at the start included). A seed point outside the mesh is an error,
naming the point; a seed on a face between two cells goes to the one with the
lowest global id, so every rank count seeds the same particles in the same
cells. To release particles along a line, put `n = 1` along the other
directions of the lattice (`n = [1, 50]` seeds 50 particles on the vertical
line through the middle of `lo` and `hi`).

### Restarts

Restart files carry the particles, and a restarted run continues their
trajectories exactly, on any number of ranks; the seeds of `[particles]` are
then not used, and injectors continue where they were: a `count` injector
that has released its particles does not release them again, and a rate
continues its count. A restart file written without particles (by a run without
`[particles]`) seeds them, which adds tracers to a developed flow: run the
flow to its statistically steady state, then restart from it with
`[particles]`; its `count` injectors whose `start` has passed release their
particles at the restart's time.

A [`remap` start](initialization.md#remap-from-another-mesh), from a restart
file of another mesh, carries the particles over too: each goes to the cell of
the new mesh that contains its position, with its position, velocity,
temperature, mass, diameter, weight and quantities unchanged, so a spray run
continues on a refined mesh with every droplet and all of its liquid. Where the
meshes cover different domains, particles outside the new mesh are dropped,
counted as lost and reported (`W-PARTICLES-OUTSIDE`, with the first one's id and
position). A particle on a face goes to the cell with the lowest global id, so
every rank count relocates the same particles into the same cells, and a remap
onto the source's own mesh continues the run bit for bit.

### Boundaries

- walls and symmetry planes reflect a particle that crossed them within a step;
- inlets, outlets and far-field boundaries remove it;
- periodic boundaries, translational or rotational, carry it to the other side.

Mallard counts the particles that left the domain, that were lost (a
particle that crossed more than a halo layer of a rank in one step, or that
the location walk could not place on a badly distorted mesh) and, for solid
particles, that stuck to walls; restart files carry the three counts. The ids
missing from a [snapshot](#particle-snapshots), or the count of a
[probe](#particle-probes) without a region, give the particles removed.

**Pitfalls.**

- In a troubled cell (a shock, a flame front) and with first-order or MUSCL
  reconstruction, the velocity comes from the cell's linear least-squares fit
  rather than a high-order polynomial.
- A pathline is no more accurate than the flow it moves in: with first-order
  fluxes the pathlines converge at first order, although the particles read a
  second-order fit ([accuracy](#accuracy)).
- On several ranks, particles move between ranks through the host at every
  step, so such runs are not captured in CUDA graphs yet (single-rank runs
  are).
- SIMPLER chemistry coupling is refused for now.

## Subgrid dispersion

```toml
[les]                         # an explicit subgrid model drives it

[particles]
type = "tracer"

[[particles.injectors]]
name = "fuel"
region = "fuel_inlet"
rate = 2e5
subgrid_dispersion = true

[[particles.injectors]]
name = "fuel_resolved"        # the same tracers, without the model, at a tenth of the rate
region = "fuel_inlet"
rate = 2e4
```

In an LES, tracers that move with the filtered velocity alone miss the
subgrid eddies, and a cloud of them spreads more slowly than the scalar it
follows. `subgrid_dispersion = true` adds to each tracer a random subgrid
velocity $\mathbf{u}'$ of the subgrid kinetic energy of the eddy viscosity of
`[les]`: a Langevin (Ornstein-Uhlenbeck) process of variance $2k/3$ per
component, $k = (\nu_t / (C_k \Delta))^2$, whose time scale makes a cloud
spread, over times beyond it, with the LES's own subgrid diffusivity
$\nu_t / Sc_t$ ([`[les]`](../input.md#les) `Sc_t`), as the resolved scalars
do ([theory](../theory/particles.md#subgrid-dispersion)). Where the eddy
viscosity vanishes (laminar regions, walls of the wall-adapting models) the
tracers follow the resolved flow.

The setting is per injector (default `[particles] subgrid_dispersion`, which
also sets the seeds'), so two populations released together, one with and
one without, measure the model's effect in a single run; the comparison
population needs fewer tracers. Tracers without it move bit for bit as in a
run without the model. A tracer starts with no subgrid velocity, which
reaches its equilibrium over the model's time scale (about $0.16 \Delta /
\sqrt{k}$ for $Sc_t = 0.9$). The random numbers depend only on `seed`, the
tracer's id and the step, so runs are bitwise the same on any number of ranks,
with or without CUDA graphs, and across restarts, which carry each tracer's
subgrid velocity.

![LES of Couette flow: a cloud of tracers released by the centerline, and two plumes from one nozzle, with and without subgrid dispersion; the cloud's variance across the flow against the model's exact variance](../images/guide/particle_dispersion-light.svg#gh-light-mode-only)
![LES of Couette flow: a cloud of tracers released by the centerline, and two plumes from one nozzle, with and without subgrid dispersion; the cloud's variance across the flow against the model's exact variance](../images/guide/particle_dispersion-dark.svg#gh-dark-mode-only)

*[`couette_dispersion`](https://matthewbonanni.github.io/mallard/docs/examples/#couette-dispersion): LES of
Couette flow (walls at ∓0.2, Smagorinsky), whose eddy viscosity is uniform.
Left: the tracers at t = 12. Right: the variance across the flow of the 4000
tracers of the cloud (probe `STD_y` squared) against the exact variance of
the model's process started at rest, $\sigma^2 T^2 (2t/T - 3 + 4e^{-t/T} -
e^{-2t/T})$ ($T = 1.27$): from its $t^3$ start to the diffusion $2 D t$
it tends to, within the sampling error of 4000 tracers (2.2%) throughout.*

**Pitfalls.**

- Tracers only, for now: inertial particles need the subgrid velocity seen
  along their own paths (crossing trajectories), which is not modeled yet.
- The model is homogeneous: it has no drift term for gradients of $k$, so
  over long times tracers gather slightly where the eddy viscosity is low,
  as a random walk with a varying diffusivity does.
- It needs an explicit subgrid model (`[les]`); implicit LES has no eddy
  viscosity to drive it.

## Solid particles

```toml
[physics]
type = "navier_stokes"
mu = 1.8e-5

[particles]
type = "solid"
diameter = 20e-6         # m
density = 2500.0         # kg/m^3
gravity = [0.0, -9.81]   # default: [source] gravity
points = [[0.1, 0.5], [0.2, 0.5]]

[[particles.walls]]
zones = ["floor"]
interaction = "stick"
```

*Used in:*
[`particle_settling`](https://matthewbonanni.github.io/mallard/docs/examples/#particle-settling),
[`particle_bounce`](https://matthewbonanni.github.io/mallard/docs/examples/#particle-bounce),
[`particle_centrifuge`](https://matthewbonanni.github.io/mallard/docs/examples/#particle-centrifuge),
[`ash_plume`](https://matthewbonanni.github.io/mallard/docs/examples/#ash-plume),
[`particle_cloud`](https://matthewbonanni.github.io/mallard/docs/examples/#particle-cloud)
and [more](https://matthewbonanni.github.io/mallard/docs/examples/).

A solid particle is a small rigid sphere with a velocity of its own, which
drag pulls toward the gas velocity and gravity (less the buoyancy of the gas it
displaces) accelerates:

$$\frac{d\mathbf{v}}{dt} = \frac{\mathbf{u} - \mathbf{v}}{\tau} + \mathbf{g}\left(1 - \frac{\rho}{\rho_p}\right),
\qquad \tau = \frac{\rho_p d^2}{18 \mu f}, \qquad Re_p = \frac{\rho |\mathbf{u} - \mathbf{v}| d}{\mu}.$$

The gas state at the particle (`u`, `rho`, `mu` at its temperature) comes from
the reconstruction polynomial, as for tracers, and position and velocity are
part of the time integrator's state: trajectories converge at the
integrator's order. `f` is the drag correction of the [drag law](#drag-laws)
(`drag`), `f = 1` for creeping flow. By default the particles do not act on the gas;
`coupling = "two-way"` makes them ([Two-way coupling](#two-way-coupling)).

**Forces.** Drag, gravity and buoyancy are the forces that matter for
particles much denser than the gas (droplets, dust, ash, sand, soot in air).
For bubbles, particles of a density near the gas's, or particles slipping
through shear, `forces` adds the forces of
[Maxey & Riley (1983)](../references.md#maxey-riley-1983) and lift
([theory](../theory/particles.md#solid-particles)):

| `forces` entry | Adds | Matters when | Cost |
|---|---|---|---|
| `"pressure_gradient"` | `-grad p / rho_p` in place of the buoyancy `-g rho / rho_p` (equal in a gas at rest) | the gas accelerates: `rho / rho_p` is not small and the flow has strong pressure gradients (shocks, nozzles, vortex cores) | cheap: reads the cell's pressure gradient, already computed for the gas state at the particle |
| `"added_mass"` | half the displaced gas mass, accelerated with the gas: `rho_p` becomes `rho_p + rho / 2` in `tau` and the inertia, and `(rho g - grad p) / 2` is added to the force | `rho / rho_p` is not small (bubbles, light particles in dense gas) | cheap: the same gradient, and a few operations |
| `"saffman_lift"` | the shear lift of [Saffman (1965)](../references.md#saffman-1965), `1.615 (6 / (pi d)) sqrt(rho mu / abs(w)) (u - v) x w` per volume, `w` the vorticity | particles slip through shear layers and boundary layers | cheap: the velocity gradient, a curl, a square root and a cross product |
| `"basset_history"` | the history force of [Boussinesq (1885)](../references.md#boussinesq-1885) and [Basset (1888)](../references.md#basset-1888), `(9 / d) sqrt(rho mu / pi)` times the integral of `dw(s) / sqrt(t - s)` over the path, `w = u - v` the slip | the slip changes in less than `tau`: impulsive starts, shocks, `rho / rho_p` not small; a few percent of the drag for heavy particles in gas | expensive: 29 history vectors per particle, kept and summed every stage; order 3/2 in the step |
| `"thermophoresis"` | the force of [Talbot et al. (1980)](../references.md#talbot-1980) down the temperature gradient, from the particle's thermal `conductivity` | particles below a few µm cross strong temperature gradients: soot and dust near cooled or heated walls, where it can outweigh settling | | cheap: the cell's pressure and density gradients, already computed for the gas state at the particle, and a few operations |

The gradients are those of the polynomial the particle reads its gas from, at
its position: one order below the reconstruction (order `k - 1` with TENO of
order `k`), and first order in troubled cells and with `FO` and `MUSCL`, whose
linear fit has a gradient constant over the cell.
`mallard list keys particles` shows each entry's cost, and the key catalog says why.

**The history force.** When the slip changes, the drag lags behind it while
the shed vorticity diffuses away: `"basset_history"` adds that memory, a
force set by the whole path since the particle's first step. A particle
seeded with a `velocity` other than the gas's starts impulsively, as if
thrown in at its first step, and feels the history of that jump (`w_0 /
sqrt(t)`, large at first); a particle seeded at the gas velocity starts with
none. The kernel `1 / sqrt(t - s)` is that of creeping flow ($Re_p \ll 1$),
represented to 0.07% by 29 exponentials from $10^{-6}$ to $10^{3}$ times the
particle's relaxation time, so the cost and memory per particle are bounded:
about 90 more values per particle in 3D, and the step's work on the
particles grows several times. Restart files carry the history, and particles
restarted from a file without it start theirs anew, impulsively.

```toml
[particles]
type = "solid"
diameter = 50e-6
density = 2500.0
forces = ["basset_history", "added_mass", "pressure_gradient"]
```

With the history force, trajectories converge at order 3/2 in the step
rather than the integrator's order, the order of the kernel's singularity
([numerics](../numerics/particles.md#the-basset-history-force)). For particles
about as dense as the gas, keep the step below about `tau / 10`; particles
and droplets in gas ($\rho_p / \rho \gtrsim 20$) need no smaller step.

```toml
[particles]
type = "solid"
diameter = 0.5e-6
density = 1800.0
forces = ["thermophoresis"]
conductivity = 0.2   # W/(m K), of the particle material
drag = "singh"       # slip at the surface, for particles near the mean free path
```

Thermophoresis drives particles toward colder gas, at about
`0.55 nu grad T / T` (`nu = mu / rho`) for particles much smaller than the
mean free path whatever their material. Larger particles drift at a speed
that depends on their conductivity: up to `1.2 nu grad T / T` for poor
conductors, far less for metals. Pair it with `drag = "singh"` for particles near the mean free path
(below about 1 µm in air at 1 bar): Stokes and Schiller-Naumann drag have no
slip correction there and give a thermophoretic velocity too small. It is for
solid particles; droplets refuse it.

**Heat transfer.** With `specific_heat`, each particle carries a temperature
$T_p$, which convection relaxes toward the gas temperature at the rate of the
[Ranz & Marshall (1952)](../references.md#ranz-marshall-1952) Nusselt number:

$$\frac{dT_p}{dt} = \frac{T - T_p}{\tau_T}, \qquad \tau_T = \frac{\rho_p c_p d^2}{6 k Nu},
\qquad Nu = 2 + 0.6 Re_p^{1/2} Pr^{1/3},$$

with `k` the gas conductivity. Among neighbors, `nusselt = "gunn"` takes
[Gunn (1978)](../references.md#gunn-1978)'s Nusselt number of fixed and
fluidized beds at the deposited volume fraction instead
([dense suspensions](#drag-and-heat-transfer-among-neighbors)). The particle is isothermal (its Biot number is
small) and, unless coupled two-way, does not heat the gas. Particle expressions read it as `T_P`,
[snapshots](#particle-snapshots) write it as `T_P`, and restart files carry it.

| Key | Default | Meaning |
|---|---|---|
| `type` | required | `"solid"` |
| `diameter` | required | Sphere diameter |
| `density` | required | Material density `rho_p` |
| `drag` | `"schiller_naumann"` | `"stokes"`, `"schiller_naumann"` or `"singh"`; among neighbors `"tenneti"`, `"gidaspow"` or `"khalloufi_capecelatro"` ([drag laws](#drag-laws)) |
| `gravity` | `[source] gravity`, else none | Gravity on the particles |
| `forces` | `[]` | Further forces: `"pressure_gradient"`, `"added_mass"`, `"saffman_lift"`, `"basset_history"`, `"thermophoresis"` |
| `conductivity` | required with `"thermophoresis"` | Particle thermal conductivity `k_p` |
| `specific_heat` | none (no heat transfer) | Particle specific heat `c_p`: tracks the particle temperature |
| `nusselt` | `"ranz_marshall"` | With `specific_heat`: `"ranz_marshall"` (an isolated sphere) or `"gunn"` (among neighbors, at the deposited volume fraction) |
| `velocity` | the gas velocity at each seed | Velocity of every seeded particle |
| `temperature` | the gas temperature at each seed | Temperature of every seeded particle (with `specific_heat`) |

The other keys of [`[particles]`](#tracers-particles) (seeds,
`capacity`) are the same. Particle expressions read the particle velocity as
`V_X`, `V_Y`, `V_Z`. Restart files carry the velocities, temperatures and histories;
tracers restarted as solid particles start at the gas velocity, and particles
restarted with heat transfer from a file without temperatures at the gas
temperature.

`gravity` in `[particles]` acts on the particles only. `[source] gravity`
acts on the gas too (a hydrostatic pressure gradient builds up in it) and on
the particles, unless `[particles] gravity` replaces it; for particles
settling in a small box of gas at rest, gravity on the particles alone is
simpler and the same to within the hydrostatic variation of the gas density.

### Drag laws

`drag` in `[particles]` chooses the drag correlation, `f = C_D Re_p / 24`
(the drag over Stokes drag):

```toml
[particles]
type = "solid"
drag = "singh"   # "stokes", "schiller_naumann" (default), "singh"; dense: "tenneti", "gidaspow", "khalloufi_capecelatro"
```

| `drag` | `f` | Reads |
|---|---|---|
| `"stokes"` | 1 | nothing |
| `"schiller_naumann"` (default) | `1 + 0.15 Re_p^0.687` below `Re_p = 1000`, then `0.44 Re_p / 24` (`C_D = 0.44`) | `Re_p` |
| `"singh"` | the correlation of [Singh et al. (2022)](../references.md#singh-2022), Appendix C ([theory](../theory/particles.md#drag-laws)) | `Re_p`, the slip Mach number `M = abs(u - v) / c`, the Knudsen number `Kn` and `T_p / T` |
| `"tenneti"` | [Tenneti, Garg & Subramaniam (2011)](../references.md#tenneti-garg-subramaniam-2011) among neighbors; Schiller-Naumann at `phi = 0` ([theory](../theory/particles.md#drag-among-neighbors)) | `Re_p` and the volume fraction `phi` |
| `"gidaspow"` | [Gidaspow (1994)](../references.md#gidaspow-1994): Ergun below a gas fraction `1 - phi` of 0.8, Wen and Yu above; Schiller-Naumann at `phi = 0` | `Re_p` and `phi` |
| `"khalloufi_capecelatro"` | [Khalloufi & Capecelatro (2023)](../references.md#khalloufi-capecelatro-2023): Singh et al.'s times `(1 + 2 phi) / (1 - phi)` at an effective Mach number; `"singh"` at `phi = 0` | as `"singh"`, and `phi` |

The gas's `mu` (at its temperature), `gamma` and `R` come from `[physics]`.
For `"singh"` the Knudsen number is the gas's mean free path over the
diameter, `Kn = mu / (rho c d) sqrt(gamma pi / 2) = sqrt(gamma pi / 2) M / Re_p`,
and `T_p / T` is 1 without `specific_heat`. Each stage evaluates `f` from its
own slip velocity, so `tau` changes as the particle speeds up or slows down.

**Where each law is valid.** Outside its ranges a law still runs, but its drag
is wrong by more than the error given.

| `drag` | Particle Reynolds number $Re_p$ | Slip Mach number $M$ | Knudsen number $Kn$ | Neglects | Sources |
|---|---|---|---|---|---|
| `"stokes"` | $\lesssim 0.1$: 3% low at 0.1, 5% at 0.2, 13% at 1 | $\ll 1$ | $\lesssim 0.01$ | the inertia of the gas around the sphere (its wake), compressibility, slip at the surface | [Stokes (1851)](../references.md#stokes-1851) |
| `"schiller_naumann"` | $\lesssim 800$ within 5% of the standard drag curve; `C_D = 0.44` from 1000 to the drag crisis near $2 \times 10^5$ | $\lesssim 0.3$ | $\lesssim 0.01$ | compressibility and shocks, slip at the surface and rarefaction, the drag crisis | [Schiller & Naumann (1933)](../references.md#schiller-naumann-1933), [Clift, Grace & Weber (1978)](../references.md#clift-grace-weber-1978) |
| `"singh"` | creeping flow to $\approx 10^4$ (laminar boundary layer) | 0 to 10 (fitted from 0.1); above 5 a calorically perfect gas | 0 (continuum) to free-molecular flow | real-gas effects behind strong shocks, boundary-layer turbulence and the drag crisis; least accurate in the transition regime, $0.1 \lesssim Kn \lesssim 10$ | [Singh et al. (2022)](../references.md#singh-2022): 7.6% relative L2 error against experiments and DSMC |

The first three are the drag of an isolated, smooth, rigid, non-rotating sphere in
steady, uniform flow: none accounts for neighbors, turbulence of the gas at
the particle's scale, rotation or non-spherical shapes. The last three
account for neighbors ([below](#drag-and-heat-transfer-among-neighbors)).

**Choosing.**

- `"schiller_naumann"`, the default, for particles in a gas at ordinary
  densities whose slip is subsonic: droplets, dust and sand above a few
  microns in air at 1 bar.
- `"stokes"` where $Re_p$ stays well below 1, or to compare with analytic
  solutions; it is never more accurate than Schiller-Naumann.
- `"tenneti"`, `"gidaspow"` or `"khalloufi_capecelatro"` where the particles
  fill more than a few percent of the volume ([dense suspensions](#drag-and-heat-transfer-among-neighbors)).
- `"singh"` where the particle is not much larger than the mean free path
  ($Kn > 0.01$: below about 7 µm in air at 1 bar, larger in a low-pressure
  gas) or its slip is compressible ($M > 0.3$: shocks, nozzles, high-speed
  dusty flow). In continuum, incompressible flow it is within about 6% of
  Schiller-Naumann up to $Re_p = 1000$ and costs more.

Check $Re_p$, and for `"singh"` $M$ and $Kn$, along the paths with a `max`
quantity ([per-particle quantities](#per-particle-quantities)).

![Terminal velocity of water droplets and glass beads in air against their diameter: Stokes' law and the Schiller-Naumann and Singh et al. correlations, with Mallard's settling velocities](../images/guide/particle_terminal_velocity-light.svg#gh-light-mode-only)
![Terminal velocity of water droplets and glass beads in air against their diameter: Stokes' law and the Schiller-Naumann and Singh et al. correlations, with Mallard's settling velocities](../images/guide/particle_terminal_velocity-dark.svg#gh-dark-mode-only)

*Terminal velocities in air at 300 K and 1 bar (left) and their ratio to
the Schiller-Naumann value (right): Stokes' law (dashed), the
Schiller-Naumann correlation (solid) and Singh et al.'s (dotted), with the
settling velocities of Mallard runs of the
[`particle_settling`](https://matthewbonanni.github.io/mallard/docs/examples/#particle-settling)
box (dots: Schiller-Naumann on the left, Singh et al. on the right). Above
50 µm the drag at the terminal velocity exceeds Stokes'; below a few microns
the particles slip through the gas ($Kn$ = 0.066 at 1 µm) and settle up to
12% faster with Singh et al.'s drag; between, Singh et al.'s continuum drag
is up to 6% above Schiller-Naumann's.*

### Stiff particles

The relaxation time `tau` can be far below the flow's time step (a 1 µm
droplet in air relaxes in a few microseconds), where an explicit integrator
would be unstable. A particle whose `tau` is below the step `dt` relaxes
exponentially within the step: its velocity is integrated exactly for a gas
velocity and force that vary linearly over the step, so tiny particles follow
the gas at their equilibrium velocity `u + tau g'` instead of making the run
unstable, particles with `tau` near `dt` keep their inertia, and the step
never depends on the particles. The same holds for the temperature's `tau_T`.

- Settling in gas at rest or in uniform flow is exact (the `smoke.toml` input
  of [`particle_settling`](https://matthewbonanni.github.io/mallard/docs/examples/#particle-settling)).
- Where the gas accelerates, the trajectories still converge in the step, on
  both sides of `dt = tau`
  ([verification](../verification/index.md#lagrangian-particles)).

### Walls

Walls and symmetry planes rebound solid particles elastically;
`[[particles.walls]]` sets other interactions per boundary zone. A rebound
reverses the normal velocity times the restitution coefficient `e_n` and
scales the tangential velocity by `e_t`; a sticking wall removes the particle
and counts it as deposited. The bounce is located within the step: the
particle reaches the wall at the time its motion over the step puts it there,
rebounds, and moves on for the rest of the step, so the timing of bounces
does not depend on the step.

```toml
[[particles.walls]]
zones = ["bottom"]
restitution = 0.8              # e_n
tangential_restitution = 0.9   # e_t

[[particles.walls]]
zones = ["top"]
interaction = "stick"
```

| Key | Default | Meaning |
|---|---|---|
| `zones` | required | Wall or symmetry boundary zones |
| `interaction` | `"rebound"` | `"rebound"` or `"stick"` |
| `restitution` | 1 | `e_n` in [0, 1] (rebound) |
| `tangential_restitution` | 1 | `e_t` in [0, 1] (rebound) |

`e_n` is the ratio of the normal speeds after and before the impact: 1 for an
elastic bounce, 0.9 and above for hard beads on a hard wall, less for soft,
rough or small particles, 0 for a particle that slides along the wall; each
bounce keeps $e_n^2$ of the normal kinetic energy. `e_t` below 1 models friction at the impact. A
zone that is not a wall or symmetry boundary, and `[[particles.walls]]` with
tracers, are errors.

There is no splash model, and liquid wall films are out of scope: a droplet
that reaches a wall rebounds or sticks like a solid particle, and a stuck one
is removed and counted as deposited.

![Particles thrown sideways in a closed box: Mallard's trajectories against the exact ones, bouncing off the floor with e_n = 0.8 and off the right wall elastically](../images/guide/particle_bounce-light.svg#gh-light-mode-only)
![Particles thrown sideways in a closed box: Mallard's trajectories against the exact ones, bouncing off the floor with e_n = 0.8 and off the right wall elastically](../images/guide/particle_bounce-dark.svg#gh-dark-mode-only)

*The [`particle_bounce`](https://matthewbonanni.github.io/mallard/docs/examples/#particle-bounce)
example: Mallard's particles (dots) against their exact trajectories
(lines).*

**Deposition.** A sticking wall with a [crossing](#particle-crossings) on its
zone records where and how fast each particle landed. The
[`ash_plume`](https://matthewbonanni.github.io/mallard/docs/examples/#ash-plume)
example ejects ash of a range of sizes into a buoyant plume in a crosswind,
`[source] gravity` pulling on the gas and the ash alike, and catches it on the
ground:

```toml
[[particles.walls]]
zones = ["bottom"]          # a symmetry plane (slip ground), or a wall
interaction = "stick"

[[particles.crossings]]
name = "floor"
region = "bottom"
fields = ["V", "D_P"]       # impact velocity and diameter of each parcel
```

![The ash plume at t = 150: temperature with the airborne ash colored by diameter, where the ash landed against its diameter, and the impact velocity of the ash landing downwind against its terminal velocity](../images/guide/ash_plume-light.svg#gh-light-mode-only)
![The ash plume at t = 150: temperature with the airborne ash colored by diameter, where the ash landed against its diameter, and the impact velocity of the ash landing downwind against its terminal velocity](../images/guide/ash_plume-dark.svg#gh-dark-mode-only)

*The `ash_plume` example (a Mallard run, 256 × 96 cells). Top left: the
plume rises in puffs, carrying the fine ash up and away while the coarse ash
falls back around the vent at x = 1. Bottom left: the ground sorts the ash by
size, the coarsest landing within 0.3 of the vent and the finest up to 6
downwind. Right: the ash landing more than 2 downwind, having fallen out of
the plume, hits the ground at its Schiller–Naumann terminal velocity (median
ratio 0.991). Every parcel injected is airborne, on the ground, or out of the
domain, to the fraction of a parcel the injector carries over
(`tools/docs/ash_plume.py`).*

**Pitfalls.**

- Solid particles need a viscous single gas (`type = "navier_stokes"` in
  `[physics]`); mixtures are refused for now.
- The bounce of a particle with `tau` below the step happens at the end of
  the step: such a particle follows the gas within the step.
- The located bounce takes the gas velocity and force at the start of the
  step, so it is exact for drag in a gas that is uniform over the step's
  travel and for constant acceleration; in a strongly varying gas it is still
  first order in the step.
- `temperature` without `specific_heat` is an error, as is an expression
  reading `T_P` in a mixture.
- Stokes and Schiller-Naumann drag have no slip correction for particles near
  the mean free path of the gas: in air at 1 bar, particles of 1 µm settle
  12% faster with `"singh"` than with them, of 0.1 µm several times as fast.
  Use `"singh"` above `Kn = 0.01` ([drag laws](#drag-laws)).
- Droplets above about 1 mm in air are not spheres (they flatten), and
  particles of a few cells' size are not point particles: the gas at their
  center is not the flow around them.

## Two-way coupling

```toml
[particles]
type = "solid"
coupling = "two-way"
weight = 1e4              # particles per parcel
deposition_width = 2e-3   # m
diameter = 50e-6
density = 2500.0
specific_heat = 840.0
```

*Used in:*
[`particle_cloud`](https://matthewbonanni.github.io/mallard/docs/examples/#particle-cloud).

With `coupling = "two-way"` the gas feels the particles: each stage, every
particle gives the gas the opposite of its own change of momentum and energy,
less what gravity on the particle did, times `weight`:

$$\mathbf{S}_{\rho \mathbf{u}} = -w\, m_p \left(\frac{d\mathbf{v}}{dt} - \mathbf{g}\right),
\qquad S_{\rho E} = -w\, m_p \left(\frac{d e_p}{dt} - \mathbf{g} \cdot \mathbf{v}\right),
\qquad e_p = c_p T_p + \tfrac{1}{2} |\mathbf{v}|^2,$$

summed into the cells and spread over a Gaussian of standard deviation
`deposition_width`. Drag, the pressure-gradient, added-mass and lift forces and
heat transfer all act back on the gas; gravity on the particles (`gravity` of
`[particles]`) does not, since the earth exerts it, not the gas. The sources use
the same stage rates the particles are integrated with, so the gas and the
particles together conserve momentum and energy to round-off (with heat
transfer; without it, the particles' kinetic energy is conserved to the
integrator's order), however stiff the particles are.

A parcel stands for `weight` identical particles, so that a computational
particle can represent many physical ones; in 2D a parcel stands for `weight`
particles per meter of depth. The mass loading of a cell, `w m_p / (rho V)`,
decides how strongly the particles act: near 1 and above, they drag the gas
along.

![A cloud of heavy particles falling through gas at rest: coupled one way it falls at a single particle's terminal velocity, coupled two ways it drags the gas down and falls more than twice as fast](../images/guide/particle_cloud_coupling-light.svg#gh-light-mode-only)
![A cloud of heavy particles falling through gas at rest: coupled one way it falls at a single particle's terminal velocity, coupled two ways it drags the gas down and falls more than twice as fast](../images/guide/particle_cloud_coupling-dark.svg#gh-dark-mode-only)

*The [`particle_cloud`](https://matthewbonanni.github.io/mallard/docs/examples/#particle-cloud)
example, coupled one way and two ways (Mallard runs). Left: the cloud's mean
fall velocity from its probe. Coupled one way, each particle reaches the
terminal velocity `tau g` = 0.1 of a single particle; coupled two ways, the
cloud, as heavy as the gas within it, drags that gas along and falls at up
to 0.27. Right: the gas velocity at `t` = 2 and the parcels, whose wake
sheds a vortex pair and bends the cloud into an arc.*

**Deposition.** With `deposition_width = 0` (the default) each particle's
source goes to the cell holding it. On a fine mesh that puts a point source in
one small cell, so the result depends on the mesh. A `deposition_width` in
meters spreads it over a Gaussian of that width whatever the cells, so coupled
results converge as the mesh is refined: second order in the cell size at a
fixed width (the deposit keeps each particle's position within its cell, not
only its cell, and its spread is the Gaussian's wherever in the cell the
particle sits). Choose a width of the order of the cell size of the coarsest
mesh you would trust, or of the physical size of the region a particle
disturbs. The spreading never moves sources across walls or out of the domain,
and conserves them exactly.

![One particle's volume fraction along its row of cells on meshes of 16 to 128 cells per side: with deposition_width = 0 it fills one cell, whose peak grows as 1/h squared; with deposition_width = 0.08 every mesh gives the same Gaussian](../images/guide/particle_deposition_width-light.svg#gh-light-mode-only)
![One particle's volume fraction along its row of cells on meshes of 16 to 128 cells per side: with deposition_width = 0 it fills one cell, whose peak grows as 1/h squared; with deposition_width = 0.08 every mesh gives the same Gaussian](../images/guide/particle_deposition_width-dark.svg#gh-dark-mode-only)

*One coupled particle in a periodic unit box, deposited on four meshes
(Mallard runs, `PARTICLE_VOLUME_FRACTION` along the particle's row of cells).
Left: in its own cell, the deposit is the particle's volume over one cell's,
4 times higher at each refinement (log scale). Right: over a Gaussian of
width 0.08, every mesh samples the same Gaussian (dashed); its error falls at
second order ([theory](../theory/particles.md#deposition)).*

| Key | Default | Meaning |
|---|---|---|
| `coupling` | `"one-way"` | `"one-way"`: the particles feel the gas only; `"two-way"`: the gas feels them too; `"four-way"`: and they feel one another ([Collisions](#collisions-four-way-coupling)) |
| `weight` | 1 | Particles per parcel (per meter of depth in 2D) |
| `deposition_width` | 0 | Standard deviation of the Gaussian the sources spread over; 0: each particle's own cell |

The results are bitwise the same on any number of ranks and with or without
CUDA graphs.

**Pitfalls.**

- The point-particle model assumes particles much smaller than the cells and a
  dilute suspension. `mallard check` warns where particles are larger than a
  tenth of their cell (`W-PARTICLE-SIZE`) and where the particle volume
  fraction exceeds 1% (`W-PARTICLE-VOLUME-FRACTION`): collisions are left
  out unless `coupling = "four-way"`, and so is the volume the particles take
  from the gas unless `volume_filtered = true` ([Dense suspensions](#dense-suspensions)).
- Two-way coupling needs solid particles; tracers are massless. Axisymmetric
  runs are refused.
- A wide `deposition_width` costs spreading passes per stage, about
  `4 width^2 / h^2` in 2D and `6 width^2 / h^2` in 3D for cells of size `h`,
  each with a halo exchange on several ranks.

## Dense suspensions

```toml
[particles]
type = "solid"
coupling = "two-way"
volume_filtered = true
deposition_width = 1e-3   # m, a few cells
```

Two-way coupling treats the particles as points: they exchange momentum and
energy with the gas but take none of its volume. Above a volume fraction of a
few percent that misses how they block the gas: a dense particle curtain
reflects a stronger shock and transmits a weaker one than point particles do,
and the gas accelerates through the gaps between them. With
`volume_filtered = true` the gas fills only the fraction
`alpha = 1 - PARTICLE_VOLUME_FRACTION` of each cell, the volume fraction
deposited at every stage as the coupling sources are. Its mass, momentum and
energy per unit of the cell's volume are `alpha` times those of the gas, their
fluxes `alpha` times the gas's, and where `alpha` varies the gas pushes on the
particles' volume with the force `p grad(alpha)`: a layer of particles is an
area change of `alpha` for the gas, as in a nozzle
([theory](../theory/particles.md#volume-filtered-gas)). The particles feel the
gas's pressure gradient over their volume (`"pressure_gradient"` in `forces`
is implied), and the gas exerts it on them through `alpha` rather than as a
coupling source; as they move they push the gas aside, compressing it in the
cells they enter, and do the work `p d(phi)/dt` on it.

The cell fields (`RHO`, `U`, `P`, ...) are the gas's own, not averages over
the cell: in a cell of particles at rest, `RHO` is the density between the
particles. A gas at rest stays at rest to round-off however the particles are
spread, and a shock through a fixed layer of particles gives the quasi-1D
nozzle solution of its area change, converging as the mesh is refined at a
fixed `deposition_width`.

| Key | Default | Meaning |
|---|---|---|
| `volume_filtered` | `false` | `true`: the gas takes the volume the particles leave it (`coupling = "two-way"` solid particles with a `deposition_width`) |

**Pitfalls.**

- `deposition_width` must be positive, a few cells: the gas fraction is a
  field of the mesh and must be smooth on it. The gas keeps its mass (the sum
  of `alpha rho V`) to the time integrator's accuracy as the particles move,
  enter and leave, not to round-off, so the run's conservation ledger does not
  check the gas.
- Without `coupling = "four-way"` nothing stops particles from packing
  beyond the random close packing of 64%
  ([Collisions](#collisions-four-way-coupling)). `mallard check` warns above
  1% (`W-PARTICLE-VOLUME-FRACTION`).
- The drag and heat transfer are the single-particle laws unless `drag` and
  `nusselt` choose the [laws among neighbors](#drag-and-heat-transfer-among-neighbors).
- Droplets are not volume filtered yet.

### Drag and heat transfer among neighbors

```toml
[particles]
type = "solid"
drag = "khalloufi_capecelatro"   # or "tenneti", "gidaspow"
forces = ["pressure_gradient"]   # implied by volume_filtered
specific_heat = 800.0
nusselt = "gunn"
deposition_width = 1e-3          # m, a few cells
```

In a suspension the neighbors confine the gas around each particle: at a
volume fraction of 20% the drag at the same slip is about 3 to 5 times a
single sphere's at moderate $Re_p$, and the heat transfer higher too. These
laws read the volume fraction `phi` of the particles around each one, the
`PARTICLE_VOLUME_FRACTION` deposited at every stage as the coupling sources
are ([theory](../theory/particles.md#drag-among-neighbors)); each reduces to
its isolated-sphere law at `phi = 0` bit for bit. They are the drag alone, without
the mean pressure gradient on the particles' volume: add
`"pressure_gradient"` to `forces` (`volume_filtered` implies it). They work
with or without `volume_filtered` and coupled one way or two; a positive
`deposition_width` of a few cells keeps `phi` smooth, where 0 takes each
particle's own cell. A deposit above random close packing reads as 0.64.

| Law | Volume fraction $\phi$ | $Re_p$ | Slip Mach number $M$ | Neglects | Sources |
|---|---|---|---|---|---|
| `drag = "tenneti"` | 0.1 to 0.5 (fitted) | $Re_m = (1 - \phi) Re_p$ from 0.01 to 300 | $\lesssim 0.3$ | compressibility, the particles' motion (fixed arrays), clustering; Schiller-Naumann's limits at $\phi \to 0$ | [Tenneti et al. (2011)](../references.md#tenneti-garg-subramaniam-2011): 2.5% mean deviation from particle-resolved simulations of random arrays |
| `drag = "gidaspow"` | 0 to about 0.6 | Ergun's packed beds, laminar to turbulent; Wen and Yu's as Schiller-Naumann's at $Re_m$ | $\lesssim 0.3$ | compressibility; the drag jumps at the switch, `phi = 0.2` | [Gidaspow (1994)](../references.md#gidaspow-1994), [Ergun (1952)](../references.md#ergun-1952), [Wen & Yu (1966)](../references.md#wen-yu-1966): packed-bed and fluidization measurements |
| `drag = "khalloufi_capecelatro"` | 0.02 to 0.4 (fitted) | fitted at $Re_m = 300$ only; Singh et al.'s dependence elsewhere | 0.1 to 1.2 (fitted); Singh et al.'s above | the $Re_p$ dependence of the corrections, the particles' motion, clustering | [Khalloufi & Capecelatro (2023)](../references.md#khalloufi-capecelatro-2023): particle-resolved simulations of compressible flow through random arrays |
| `nusselt = "gunn"` | 0 to 0.65 | $Re_m$ up to $10^5$ | $\lesssim 0.3$ | compressibility, the Biot number | [Gunn (1978)](../references.md#gunn-1978): fixed and fluidized beds |

**Choosing.** For shock-driven suspensions, such as a particle curtain in a
shock tube (about 20% by volume), `"khalloufi_capecelatro"` is the only one
of the three with the slip Mach number; for incompressible slip
`"tenneti"` is the best fitted at moderate `phi` and `"gidaspow"` the
classic for fluidized beds. Check `phi` with the
[`PARTICLE_VOLUME_FRACTION` field](#dispersed-phase-fields), and $Re_p$ and
$M$ with `max` [quantities](#per-particle-quantities). Droplets refuse
these laws: their volume is not deposited yet.

### Collisions (four-way coupling)

```toml
[particles]
type = "solid"
coupling = "four-way"        # two-way, and the particles act on one another
deposition_width = 1e-3      # m, a few cells (optional)
granular_pressure = 100.0    # Pa, P_s
close_packing = 0.64
```

In a dense suspension the particles collide: a bed settling onto a wall, or a
curtain compressed by a shock, does not pack beyond close packing. Four-way
coupling models the collisions as MP-PIC does
([Snider 2001](../references.md#snider-2001)): as a granular stress, a
pressure of the deposited volume fraction `phi` on the mesh,

$$
\tau = \frac{P_s\,\phi^\beta}{\max(\phi_{cp} - \phi,\ 10^{-7}(1 - \phi))},
$$

which grows without bound toward close packing $\phi_{cp}$, and each particle
feels $-\nabla\tau/\phi$ over its volume
([theory](../theory/particles.md#collisions-the-granular-stress)). The force
acts among the particles and between them and the walls, not on the gas: the
particles' total momentum changes only at walls. There is no neighbor search,
so the cost is one deposit of the volume fraction and one gradient per stage,
however dense the particles. `coupling = "four-way"` is `"two-way"` plus the
stress, and combines with `volume_filtered` and the
[laws among neighbors](#drag-and-heat-transfer-among-neighbors).

| Key | Default | Meaning |
|---|---|---|
| `granular_pressure` | 100 | $P_s$ (Pa): the stress's scale. The smaller, the closer a bed under its weight packs to `close_packing` |
| `close_packing` | 0.64 | $\phi_{cp}$, where the stress diverges |
| `granular_exponent` | 3 | $\beta$: how sharply the stress rises below close packing |

A bed of weight per area $W$ comes to rest where $\tau$ reaches $W$ at its
bottom, $\phi^\beta / (\phi_{cp} - \phi) = W / P_s$: with the default
$P_s$, a bed 1 cm deep of sand-like particles (2500 kg/m³, $W \approx$ 150 Pa)
packs to about 0.54 at its bottom, and $P_s$ = 1 Pa brings it within 0.002 of 0.64.

**Pitfalls.**

- The stress is of the cells' volume fraction, so it pushes the particles of
  a cell as a group: it keeps the suspension below close packing on the
  scale of the cells (or of `deposition_width`), not particle by particle,
  and leaves out the particles' collisional velocity fluctuations (no
  restitution between particles; `[[particles.walls]]` still sets them at walls).
- The stress is explicit. Near close packing its force is limited so that a
  step moves a particle at most a quarter of its cell; a bed packed very
  close to $\phi_{cp}$ (a tiny `granular_pressure` under a heavy load) then
  settles at a rate set by the step rather than by the stress.
- A few parcels per cell make a ragged `phi` that jumps as each one crosses a
  face: use many parcels per cell, or a `deposition_width` of a cell or two,
  which smooths `phi` (and a packed bed's peak with it).
- Droplets are refused: their volume is not deposited yet.

## Evaporating droplets

```toml
[physics]
type = "navier_stokes"
gas = "mixture"
mechanism = "mechanisms/h2o2.yaml"   # holds the vapor species
transport = "mixture_averaged"

[particles]
type = "droplet"
diameter = 50e-6
temperature = 300.0
evaporation = "abramzon_sirignano"   # or "d2_law"
coupling = "two-way"
weight = 1e4

[particles.liquid]
species = "H2O"
density = 958.0
specific_heat = 4216.0
latent_heat = 2.257e6           # J/kg, at the boiling temperature
boiling_temperature = 373.15
critical_temperature = 647.1
critical_pressure = 22.064e6
```

Droplets are solid particles of a liquid that evaporates into a gas mixture:
sprays, fuel injection, humidification, quenching. Each droplet moves as a
solid particle (drag, gravity, `forces`, walls), is heated by the gas and
evaporates into the vapor species `species` of the mechanism, so its diameter
falls until, below `minimum_diameter`, it is removed. With
`coupling = "two-way"` the gas receives the vapor, with its momentum and
energy, and gives the heat; the gas and droplets together conserve mass, every
species, momentum and energy to round-off. Droplets need a viscous mixture
(`gas = "mixture"`, `type = "navier_stokes"`).

**The model.** A droplet is a sphere of uniform temperature (infinite liquid
conductivity) of one component. Its surface is at its temperature `T_p`, up to
the boiling temperature at the gas pressure, and the vapor there is at its
saturation pressure: the surface's vapor mass fraction `Y_s` follows from
Raoult's law of a pure liquid. The gas film around the droplet is evaluated by
the 1/3 rule, `T_f = T_s + (T - T_s)/3`, `Y_f = Y_s + (Y - Y_s)/3`, with the
mechanism's thermodynamics and transport (its viscosity also sets the drag).
With the [Spalding (1953)](../references.md#spalding-1953) mass transfer number `B_M = (Y_s - Y)/(1 - Y_s)`:

- `evaporation = "d2_law"`: `mdot = pi d rho_f D_f Sh0 ln(1 + B_M)` and the
  heat from the gas `Q = pi d k_f Nu0 (T - T_s)`, [Ranz & Marshall (1952)](../references.md#ranz-marshall-1952)'s
  `Sh0 = 2 + 0.6 Re^1/2 Sc^1/3`, `Nu0 = 2 + 0.6 Re^1/2 Pr^1/3`. At rest and at
  its wet-bulb temperature, d² falls linearly:
  `d² = d0² - K t`, `K = 8 rho_f D_f ln(1 + B_M) / rho_l`.
- `evaporation = "abramzon_sirignano"` (default): the film model of
  [Abramzon & Sirignano (1989)](../references.md#abramzon-sirignano-1989), which thickens the film by the Stefan flow and transfers heat by the
  number `B_T = (1 + B_M)^phi - 1`, `phi = (c_p,v / c_p,f) (Sh*/Nu*) / Le_f`:
  `mdot = pi d rho_f D_f Sh* ln(1 + B_M)`,
  `Q = pi d k_f Nu* (T - T_s) ln(1 + B_T)/B_T`. The usual choice for sprays
  in hot gas ([Miller et al. 1998](../references.md#miller-harstad-bellan-1998)).

![A 50 µm water droplet at rest in air at 1000 K: d squared falls linearly at the rate of its film under both models, and the droplet heats from 300 K to its wet-bulb temperature in about 4 ms](../images/guide/droplet_evaporation-light.svg#gh-light-mode-only)
![A 50 µm water droplet at rest in air at 1000 K: d squared falls linearly at the rate of its film under both models, and the droplet heats from 300 K to its wet-bulb temperature in about 4 ms](../images/guide/droplet_evaporation-dark.svg#gh-dark-mode-only)

*A 50 µm water droplet at rest in air at 1000 K and 1 atm (Mallard
runs). Released at its wet-bulb temperature (markers), its d² falls on the
straight line `d0² - K t` of its film, whose properties, wet-bulb temperature
and rate `K` are computed independently with Cantera from the same mechanism;
released at 300 K (dashed), it first heats to that temperature (right), in a
4 ms, and lives a little longer. At rest the two models differ in
the heat only: Abramzon & Sirignano's blowing factor lowers the heat that
reaches the surface, so the droplet is 4 K cooler and evaporates 22% more
slowly.*

The [single-droplet evaporation tutorial](../tutorials/droplet_evaporation.md) runs a 1.05 mm water
droplet in dry air at 298 K against the d² law and Ranz & Marshall's measurements, and follows
the heat-up of a droplet released colder.

The heat into the liquid is `Q - mdot L(T_s)`, so a droplet heats or cools to
its wet-bulb temperature, where the heat from the gas just evaporates it. The
liquid has a constant density and specific heat; its enthalpy is that of the
mechanism's vapor at the boiling point less `latent_heat`, so the latent heat
at other temperatures follows Kirchhoff's law and the liquid and the gas share
one energy reference. The saturation pressure is Clausius-Clapeyron's through
the boiling point, or Antoine's with `antoine`. A droplet at or above the
boiling temperature boils: the heat it receives evaporates it and its superheat
relaxes to the boiling temperature at its heating rate, and far faster by
[flash boiling](#flash-boiling). Above the critical
pressure the boiling temperature is the critical temperature, and the
properties of a droplet driven past the critical temperature are those at it.

A droplet that would evaporate entirely within a step evaporates within that
step at its temperature, and droplets below `minimum_diameter` are removed
after the step: with two-way coupling their remains (mass, momentum, energy)
go to the gas as vapor. Restart files keep the count of evaporated droplets
with those that left the domain, were lost or stuck (`PARTICLE_REMOVED`).

| Key | Default | Meaning |
|---|---|---|
| `type` | required | `"droplet"` |
| `diameter` | required | Initial diameter of every seeded droplet |
| `temperature` | required | Initial temperature, below `critical_temperature` |
| `velocity` | gas velocity | Initial velocity |
| `evaporation` | `"abramzon_sirignano"` | `"abramzon_sirignano"` or `"d2_law"` |
| `flash_boiling` | `"adachi"` | [Flash boiling](#flash-boiling) of superheated droplets: `"adachi"` or `"none"` |
| `breakup` | none | [Secondary breakup](#secondary-breakup): a table with `model = "tab"` or `"kh_rt"` |
| `minimum_diameter` | `diameter / 100` | Droplets below it are removed (their remains go to the gas with two-way coupling) |
| `drag`, `gravity`, `forces`, `coupling`, `weight`, `deposition_width` | | As for [solid particles](#solid-particles) and [two-way coupling](#two-way-coupling) |

| `[particles.liquid]` key | Default | Meaning |
|---|---|---|
| `species` | required | The vapor species of the mechanism |
| `fluid` | none | A [named liquid](#named-liquids), whose properties are tables of the temperature; the keys below then replace its tables |
| `tolerance` | 1e-6 | With `fluid`: the tables' largest relative error |
| `density` | required without `fluid` | Liquid density (constant) |
| `specific_heat` | required without `fluid` | Liquid specific heat (constant) |
| `latent_heat` | required without `fluid` | Latent heat of vaporization at the boiling point |
| `boiling_temperature` | required without `fluid` | Boiling temperature at `boiling_pressure` |
| `boiling_pressure` | 101325 Pa | Pressure of the boiling point |
| `critical_temperature`, `critical_pressure` | required without `fluid` | Critical point; above the boiling point |
| `antoine` | the table, or Clausius-Clapeyron | `[A, B, C]` of the saturation pressure `log10(p / Pa) = A - B / (T / K + C)` |
| `viscosity`, `conductivity`, `surface_tension` | the tables, or none | For particle expressions (`MU_P`, `K_P`, `SIGMA_P`); `viscosity` and `surface_tension` for [breakup](#secondary-breakup) |

Particle expressions read the droplet's temperature `T_P`, its diameter `D_P`,
density `RHO_P`, the liquid's viscosity `MU_P`, conductivity `K_P` and surface
tension `SIGMA_P` at `T_P`, and the gas temperature `T`: a droplet's Weber
number is `RHO * ((U_X - V_X)^2 + (U_Y - V_Y)^2) * D_P / SIGMA_P`. [Snapshots](#particle-snapshots)
also write the droplet's mass `M_P`. With two-way coupling, `PARTICLE_SOURCE_RHOY_<species>`
writes the vapor source per volume and time.

![Water vapor mass fraction and vapor source around two-way coupled droplets released at rest into a sheared stream of hot air: each droplet leaves a trail of vapor downstream](../images/guide/droplet_vapor_field-light.svg#gh-light-mode-only)
![Water vapor mass fraction and vapor source around two-way coupled droplets released at rest into a sheared stream of hot air: each droplet leaves a trail of vapor downstream](../images/guide/droplet_vapor_field-dark.svg#gh-dark-mode-only)

*Two-way coupled 20 µm water droplets (`weight = 3e3`,
`deposition_width = 2e-4`) released at rest into a periodic stream of air at
1000 K, `u = 10 + 4 sin(2 pi y / L)` m/s, after 1 ms (a Mallard run). The gas
carries the vapor `Y_H2O` (left) downstream of the droplets, which lag behind
it, and the shear tilts the trails; `PARTICLE_SOURCE_RHOY_H2O` (right) is
each droplet's evaporation rate spread over the deposition width.*

### Flash boiling

```toml
[initialize]
p = 5000.0                     # a low-pressure chamber: water boils at 306 K (antoine)
T = 306.0
X = { N2 = 1.0 }

[particles]
type = "droplet"
diameter = 50e-6
temperature = 346.0            # 40 K superheated
flash_boiling = "adachi"       # the default; "none" turns it off
```

A droplet hotter than the boiling temperature at the gas pressure is
superheated, and it boils from inside: vapor bubbles nucleate in the liquid
and take its excess heat, so it cools to the boiling temperature and
evaporates the matching mass in milliseconds rather than at the pace the gas
heats it. This is flash boiling, the regime of fuel injected hot into a
low-pressure intake (GDI engines at part load), of cryogenic propellants
(liquid oxygen, liquid methane) injected into the near vacuum of upper stages
and in-space engines, and of hot water sprayed into a vacuum chamber (flash
desalination, spray cooling). It needs no real-fluid thermodynamics: the gas
stays an ideal-gas mixture, and the liquid's saturation curve and latent heat
decide where it starts.

**The model** ([Adachi et al. 1997](../references.md#adachi-1997),
[Zuo et al. 2000](../references.md#zuo-2000)). A boiling droplet, at
`T_p > T_b(p)`, evaporates at

```text
mdot = (Q + M c_l (T_p - T_b) / tau_h + pi d^2 h(T_p - T_b) (T_p - T_b)) / L(T_b)
```

the surface evaporation of the heat `Q` from the gas, the relaxation of its
superheat at its heating rate `1 / tau_h`, and the flash rate: the heat the
superheated liquid gives its bubbles across the droplet's surface, at Adachi
et al.'s coefficient

| Superheat `T_p - T_b` | `h` (W/m²/K) |
|---|---|
| below 5 K | `760 dT^0.26` |
| 5 to 25 K | `27 dT^2.33` |
| above 25 K | `13800 dT^0.39` |

joined where the branches cross (5.01 and 24.9 K), so that `h` is continuous
and the flash rate grows smoothly from zero with the superheat, with no
threshold to tune: for a 50 µm water droplet in gas at rest it is 0.7 times the
heating rate at 1 K of superheat, 5 times at 10 K and 54 times at 40 K. A droplet below its boiling temperature is
untouched, bit for bit, so flash boiling changes no result of a run whose
droplets never superheat. The gas pressure that sets `T_b(p)` is the droplet's,
reconstructed to its position like the velocity.

![A 50 µm water droplet released 10, 20, 40, and 80 K superheated into nitrogen at 5 kPa and its boiling temperature: with flash boiling its superheat halves in 0.3 to 7 ms, without it in 21 ms, and it loses the adiabatic flash fraction of its mass](../images/guide/flash_boiling-light.svg#gh-light-mode-only)
![A 50 µm water droplet released 10, 20, 40, and 80 K superheated into nitrogen at 5 kPa and its boiling temperature: with flash boiling its superheat halves in 0.3 to 7 ms, without it in 21 ms, and it loses the adiabatic flash fraction of its mass](../images/guide/flash_boiling-dark.svg#gh-dark-mode-only)

*A 50 µm water droplet at rest released 10, 20, 40, and 80 K above its
boiling temperature at 5 kPa (306.1 K, Antoine) into nitrogen at rest at that
pressure and temperature, which gives it no heat (Mallard runs, the
[`flash_boiling`](https://matthewbonanni.github.io/mallard/docs/examples/#flash-boiling) example's case). With flash boiling
(solid) the superheat halves in 6.6, 1.8, 0.49, and 0.34 ms, the faster the
hotter, where without it (dashed; the four coincide) it relaxes at the
heating rate alone and halves in 21 ms. The markers are the model's equations
integrated with SciPy (film conductivity from Cantera), within 0.4% of the
runs. Whatever the rate, the droplet's energy balance fixes its mass at every
temperature, `M / M0 = exp(-c_l (T0 - T_p) / L)`: the runs follow it within
2e-8, and end at the adiabatic flash fraction `1 - exp(-c_l dT0 / L)`
(dotted), 1.7% to 13% of the mass.*

`mallard check` reports the largest superheat of the droplets at the start
(`droplet superheat` in its Resolution section), how many are superheated
and whether they flash-boil, or, if none is, the boiling temperature at the
lowest gas pressure of the domain. The setup log names the model (`flash
boiling (Adachi et al.)`).

**Pitfalls (flash boiling).**

- Adachi et al.'s coefficient is a fit to nucleate boiling, not a property of
  the liquid: it is the same for every liquid, and it has not been validated
  against single superheated droplets (see the
  [theory](../theory/particles.md#evaporating-droplets)). The droplet keeps
  its identity and shrinks unless [flash breakup](#flash-breakup) bursts it.
- Superheat is measured from the boiling temperature at the gas pressure, so
  a saturation curve given by a constant `latent_heat` (Clausius-Clapeyron
  through one boiling point) misplaces it far from that point: at 5 kPa,
  Clausius-Clapeyron through water's normal boiling point gives 303.5 K where
  water boils at 306.0 K, and at 1 kPa 275.9 K against 280.1 K. Give
  `antoine`, or a [named liquid](#named-liquids), for wide ranges.
- Below the triple-point pressure (near vacuum), the saturation curve of a
  named liquid ends at the triple point: droplets boil down to the triple
  temperature, and do not freeze.
- The time step resolves the flash: a 50 µm water droplet 80 K superheated
  relaxes in about 1 ms, a 5 µm one in 0.1 ms. Larger steps integrate it
  exponentially, stably, but with the error of a relaxation time frozen over
  the step.

### Secondary breakup

```toml
[particles]
type = "droplet"
diameter = 200e-6
temperature = 300.0
velocity = [0.0, 0.0]          # released at rest into a fast stream

[particles.liquid]
fluid = "water"                # or give viscosity and surface_tension
species = "H2O"

[particles.breakup]
model = "kh_rt"                # or "tab"
```

A droplet that moves fast through the gas is torn into smaller ones once the
aerodynamic pressure on it beats its surface tension, measured by the Weber
number `We = rho_g U^2 r / sigma`, `U` its speed relative to the gas and `r`
its radius. This is secondary breakup, the step from the large drops of a jet's
breakup to the fine spray that evaporates and burns. `[particles.breakup]`
gives droplets one of two models:

- `"tab"`: the Taylor analogy breakup of
  [O'Rourke and Amsden (1987)](../references.md#orourke-amsden-1987). Each droplet
  carries the distortion of its surface, a damped spring driven by the gas;
  when it reaches the breakup amplitude the droplet breaks up into children of
  a Sauter mean radius set by its energy of oscillation, drawn at random from
  their size distribution. Below `We = 6` (from rest) droplets do not break up.
  Suited to low Weber numbers: drops dripping or shed into a cross flow.
- `"kh_rt"`: the Kelvin-Helmholtz/Rayleigh-Taylor wave model of
  [Reitz (1987)](../references.md#reitz-1987) and
  [Beale and Reitz (1999)](../references.md#beale-reitz-1999). The fastest
  Kelvin-Helmholtz wave on the droplet strips mass off it continuously, at a
  rate set by `B1`, into small droplets of `B0` times its wavelength: each
  time the stripped mass reaches `shed_fraction` (3%) of the parcel's mass, it
  leaves as a new child parcel of those droplets, and the parent parcel keeps
  its droplets, smaller. A Rayleigh-Taylor wave on a droplet's decelerating
  front, once shorter than the droplet and grown for `C_tau / Omega_RT`,
  breaks it at once into children of half the wave's length. The model of
  high-pressure fuel sprays.

When a parcel's droplets break up whole (TAB, Rayleigh-Taylor) they take the
size of the children, and its weight (droplets per parcel) grows so that it
keeps its mass, momentum, and energy exactly; a child parcel takes the
stripped mass at its parent's velocity and temperature, which conserves them
as exactly. Child parcels take free slots: by default `capacity` leaves room
for `1 / shed_fraction` (33) children per seeded parcel, and a run whose
children find no free slot stops, asking for more. Their ids derive from their
parent's id and its count of children, and child parcels strip in place
rather than shed children of their own. Breakup happens after each step, in the
gas the droplet saw in the step's last stage, and with the step's `dt`; it
needs the liquid's `viscosity` and `surface_tension` (a
[named liquid](#named-liquids) has them). TAB's children are drawn from
counter-based random numbers keyed by `seed`, the parcel's id, and its state,
so they are the same on any rank count, with or without step graphs, and
across restarts, which keep each droplet's distortion (TAB), and the growth
time of its Rayleigh-Taylor wave and its stripped mass (KH-RT).

| `[particles.breakup]` key | Default | Meaning |
|---|---|---|
| `model` | required, unless `flash` is given | `"tab"`, `"kh_rt"`, or `"none"` |
| `seed` | 0 | (`"tab"`) Seed of the children's sizes |
| `B0` | 0.61 | (`"kh_rt"`) Children's radius over the Kelvin-Helmholtz wavelength |
| `B1` | 40 | (`"kh_rt"`) Kelvin-Helmholtz breakup time constant: the larger, the slower the stripping |
| `C_RT` | 0.1 | (`"kh_rt"`) Rayleigh-Taylor wavelength constant: children of radius `pi C_RT / K_RT` |
| `C_tau` | 1 | (`"kh_rt"`) Rayleigh-Taylor breakup time, in units of the wave's growth time `1 / Omega_RT` |
| `shed_fraction` | 0.03 | (`"kh_rt"`) Stripped mass, as a fraction of the parcel's mass when stripping began, that leaves as a child parcel; between 0 and 1 |
| `flash` | `"none"` | `"senda"`: [flash breakup](#flash-breakup) of superheated droplets |
| `void_fraction` | 0.55 | (`flash`) Bubbles' share of the droplet's volume at which it bursts, between 0 and 1 |

![Left: the TAB breakup time of a 200 µm water droplet released into air at 65 to 300 m/s against the Weber number, Mallard runs on the closed form of the damped oscillator. Right: the droplet's diameter at 100 m/s with TAB, which breaks it up once at 55 µs, and with KH-RT, whose Kelvin-Helmholtz stripping sheds child parcels of 0.4 of its diameter from 22 µs and whose Rayleigh-Taylor breakups take it to 0.047 of its diameter by 90 µs](../images/guide/particle_breakup-light.svg#gh-light-mode-only)
![Left: the TAB breakup time of a 200 µm water droplet released into air at 65 to 300 m/s against the Weber number, Mallard runs on the closed form of the damped oscillator. Right: the droplet's diameter at 100 m/s with TAB, which breaks it up once at 55 µs, and with KH-RT, whose Kelvin-Helmholtz stripping sheds child parcels of 0.4 of its diameter from 22 µs and whose Rayleigh-Taylor breakups take it to 0.047 of its diameter by 90 µs](../images/guide/particle_breakup-dark.svg#gh-dark-mode-only)

*A 200 µm water droplet released at rest into air at 300 K and one atmosphere
streaming past it (Mallard runs, `dt = 0.1 µs`). Left: with TAB it breaks up
when its distortion first reaches the breakup amplitude, 103 µs after its
release at 65 m/s (`We = 6.9`) and 17 µs at 300 m/s (`We = 147`), 0.4% to 1.4%
later than the closed form of the damped oscillator in a stream of constant
speed (line), since the droplet picks up speed meanwhile; there is no breakup
below `We = 6`. Right: at 100 m/s TAB breaks it up once, into children of 0.23
times its diameter (this parcel's draw); with KH-RT the Kelvin-Helmholtz
stripping sheds child parcels of 0.40 times its diameter (dotted) from 22 µs,
each taking 3% of its mass (with `B1 = 10`, four times as often), until the
Rayleigh-Taylor wave on its front breaks it up, at 47 µs (45 µs with
`B1 = 10`), and again as it and its children keep decelerating, down to 0.047
times the diameter (the largest droplets, solid).*

#### Flash breakup

```toml
[particles.breakup]
flash = "senda"                # superheated droplets burst; with or without a model
model = "kh_rt"
```

A [flashing](#flash-boiling) droplet fills with vapor bubbles, and when they
take about half its volume the liquid between them tears apart: a strongly
superheated droplet bursts into droplets far smaller than the gas would make
of it, the main reason flash-boiling sprays are fine and wide. With
`flash = "senda"` the bubbles of each droplet above its boiling temperature
grow at their inertial rate `(2/3 (p_sat(T_p) - p) / rho_l)^(1/2)`, from the
pressure difference across their surface, and their number per volume of
liquid is that of [Senda et al. (1994)](../references.md#senda-1994),
`5.757e12 exp(-5.279 / (T_p - T_b))` per m³: the hotter, the more and the
smaller. When the bubbles' share of the volume reaches `void_fraction` (0.55,
[Kawano et al. 2004](../references.md#kawano-2004)) the droplet bursts into
droplets the size of the bubbles' spacing, about 76 µm at 60 K of
superheat, 100 µm at 6 K, and 0.43 mm at 1 K, as a parcel with the same mass, momentum, and energy. A
droplet already smaller does not burst, and one cooled below its boiling
temperature loses its bubbles. Flash breakup and the aerodynamic models act
together (a burst replaces them in its step); `flash` needs no surface tension
or viscosity, and keeps each droplet's bubble radius across restarts.
`mallard check` names the regime and the diameter the most superheated
droplets burst into.

![Left: the diameter a superheated droplet bursts into, the spacing of its bubbles at void fractions 0.55 and 0.7, against the superheat, Mallard runs of water on the curves. Right: the time to the burst against the superheat, Mallard runs on the inertial growth of the bubbles to the critical void fraction](../images/guide/particle_flash_breakup-light.svg#gh-light-mode-only)
![Left: the diameter a superheated droplet bursts into, the spacing of its bubbles at void fractions 0.55 and 0.7, against the superheat, Mallard runs of water on the curves. Right: the time to the burst against the superheat, Mallard runs on the inertial growth of the bubbles to the critical void fraction](../images/guide/particle_flash_breakup-dark.svg#gh-dark-mode-only)

*A 500 µm water droplet at 357 to 440 K in still gas at half an atmosphere,
where it boils at 354 K, with `flash_boiling = "none"` so that its superheat
holds (Mallard runs, `dt = 0.02 µs`). Left: it bursts into fragments of the
bubbles' spacing, 146 µm at 2.6 K of superheat down to 76 µm at 86 K (181 to
94 µm at a void fraction of 0.7), within 0.02% of the curve. Right: it bursts
when its bubbles, growing at the inertial rate, reach the critical void
fraction, 39 µs after its release at 2.6 K and 1.8 µs at 86 K, within 0.7%
of the growth time (the burst falls at the end of a step).*

**Pitfalls (secondary breakup).**

- `B1` depends on the injector: values from about 1 to 60 are used, and it is
  tuned to match a spray's measured liquid length. `B0`, `C_RT` and `C_tau`
  are rarely changed.
- A parcel stands for droplets of one size: TAB's children of one parcel share
  one drawn size, and Rayleigh-Taylor breakup gives all of a parcel's droplets
  the children's size; the distribution of sizes comes from many parcels and,
  with KH-RT, from their child parcels. Those multiply the parcels, and the
  cost, by up to `1 / shed_fraction`: a larger `shed_fraction` sheds fewer,
  larger child parcels.
- TAB's children get no velocity normal to the relative velocity (O'Rourke and
  Amsden's spray-angle term): it would change the parcel's momentum, which
  breakup here conserves exactly.
- Flash breakup's bubble count is an empirical fit, applied to every liquid,
  and its inertial growth is the fastest a bubble can grow: near the boiling
  temperature, where the heat reaching the bubble limits its growth, bursts
  come too early. Its fragment sizes are those spray models use, validated
  against sprays rather than single droplets (see the
  [theory](../theory/particles.md#flash-breakup)).
- The time step resolves breakup: TAB integrates the oscillator exactly over a
  step and finds the first time the distortion reaches the breakup amplitude
  within it, but the gas speed is frozen over the step; KH-RT's Rayleigh-Taylor
  growth time is counted in whole steps. Steps much shorter than the breakup
  time (tens of microseconds for 100 µm drops at 100 m/s) are accurate.

### Named liquids

```toml
[particles.liquid]
species = "H2O"
fluid = "water"        # density, specific heat, latent heat, saturation pressure,
                       # viscosity, conductivity and surface tension from CoolProp
```

With `fluid`, every property of the liquid is a function of the droplet's
temperature, from the triple point up to 0.999 of the critical temperature:
density, specific heat, latent heat, saturation pressure, viscosity, thermal
conductivity and surface tension of the saturated liquid. At setup,
[CoolProp](http://www.coolprop.org) ([Bell et al. 2014](../references.md#bell-2014))
fills tables of them, as fine as `tolerance` asks (the largest relative error
of each, 1e-6 by default; a table stops at 8193 knots, where CoolProp's
conductivity, whose slope jumps where its critical enhancement starts, is
within 5e-6), and the setup log lists each table's knots and error; the
droplets read only the tables, on the GPU as on the CPU. Fitting them takes
about 2 s of setup. The range ends
below the critical point where a correlation does (ethanol's surface
tension). The
boiling point is the saturation temperature at `boiling_pressure` and the
critical point the end of the tables. A key of `[particles.liquid]` replaces
its table with a constant, for instance `density = 1000.0`; `latent_heat`
then is the latent heat at the boiling point, continued by Kirchhoff's law as
for a liquid given property by property.

The latent heat at the surface is the table's, and the enthalpy of the liquid
is the integral of its specific heat, from the vapor's enthalpy at the boiling
point less the latent heat there: the gas and the liquid share one energy
reference, and gas and droplets conserve energy to round-off as before. The
diameter follows the density at the droplet's temperature (a heated droplet
swells).

Named liquids need a build with `-DMallard_ENABLE_COOLPROP=ON`
([installation](../installation.md#from-source)); in a build without it,
`fluid` is an error that says so. Liquids given property by property need no
CoolProp. The vapor `species` must be in the mechanism (`H2O` and `O2` are in
`mechanisms/h2o2.yaml`, `NH3`, `CH3OH` and `C3H8` in `gri30.yaml`), with
transport data for a Navier-Stokes gas.

![Saturated-liquid properties of seven library fluids from the triple point to the end of their tables](../images/guide/liquid_library_properties-light.svg#gh-light-mode-only)
![Saturated-liquid properties of seven library fluids from the triple point to the end of their tables](../images/guide/liquid_library_properties-dark.svg#gh-dark-mode-only)

| `fluid` | CoolProp | Range (K) | Equation of state; viscosity; conductivity; surface tension |
|---|---|---|---|
| `ammonia` | Ammonia | 195.5 to 405.2 | Gao et al. (2020); Fenghour et al. (1995); Tufeu et al. (1984); Mulero et al. (2012) |
| `ethanol` | Ethanol | 159.1 to 513.4 | Schroeder et al. (2014); Kiselev et al. (2005); Assael et al. (2013); Mulero et al. (2012) |
| `methane` | Methane | 90.7 to 190.4 | Setzmann and Wagner (1991); Quinones-Cisneros and Deiters (2006); Friend et al. (1989); Mulero et al. (2012) |
| `methanol` | Methanol | 175.6 to 512.9 | de Reuck and Craven (1993); Xiang et al. (2006); Sykioti et al. (2013); Mulero et al. (2012) |
| `n-decane` | n-Decane | 243.5 to 617.1 | Lemmon and Span (2006); Huber et al. (2004); Huber and Perkins (2005); Mulero et al. (2012) |
| `n-dodecane` | n-Dodecane | 263.6 to 657.4 | Lemmon and Huber (2004); Huber et al. (2004); Huber et al. (2004); Mulero et al. (2012) |
| `n-heptane` | n-Heptane | 182.6 to 539.6 | Span and Wagner (2003); Michailidou et al. (2014); Assael et al. (2013); Mulero et al. (2012) |
| `n-hexane` | n-Hexane | 177.8 to 507.3 | Thol et al. (2019); Michailidou et al. (2013); Assael et al. (2013); Mulero et al. (2012) |
| `n-octane` | n-Octane | 216.4 to 568.2 | Beckmueller et al. (2019); Huber et al. (2004); Huber and Perkins (2005); Mulero et al. (2012) |
| `n-pentane` | n-Pentane | 143.5 to 469.2 | Thol et al. (2019); Quinones-Cisneros and Deiters (2006); Vassiliou et al. (2015); Mulero et al. (2012) |
| `nitrogen` | Nitrogen | 63.2 to 126.1 | Span et al. (2000); Lemmon and Jacobsen (2004); Lemmon and Jacobsen (2004); Mulero et al. (2012) |
| `oxygen` | Oxygen | 54.4 to 154.4 | Schmidt and Wagner (1985); Lemmon and Jacobsen (2004); Lemmon and Jacobsen (2004); Mulero et al. (2012) |
| `propane` | Propane | 85.5 to 369.5 | Lemmon et al. (2009); Vogel et al. (1998); Marsh et al. (2002); Mulero et al. (2012) |
| `toluene` | Toluene | 178.0 to 591.2 | Lemmon and Span (2006); Avgeri et al. (2015); Assael et al. (2012); Mulero et al. (2012) |
| `water` | Water | 273.2 to 646.4 | Wagner and Pruss (2002); Huber et al. (2009); Huber et al. (2012); Mulero et al. (2012) |

**Pitfalls.**

- Named liquids are saturated liquids: their properties do not depend on the
  pressure. At 50 bar a compressed liquid is 0.2 to 0.3% denser than the
  saturated liquid for water, about 2% for n-heptane and n-dodecane at 450 K,
  and up to 10% near their critical temperature
  ([design](../design/liquid_library.md#pressure)).
- The gas composition at a droplet is the average of its cell, not
  reconstructed to its position as the velocity and pressure are.
- One-component liquids only; the liquid's temperature is uniform (no internal
  conduction), its density and specific heat constant unless it is a
  [named liquid](#named-liquids).
- Supercritical droplets are outside the model: properties stop at the
  critical temperature, and a gas above the critical pressure boils the
  droplet at the critical temperature.
- With two-way droplets, the conservation ledger of the run does not check
  the gas's totals, which the droplets change; the closed-box totals of gas and
  droplets together are conserved to round-off.
- `density` and `specific_heat` of `[particles]` are errors for droplets: they
  belong to `[particles.liquid]`. A `specific_heat` and `latent_heat` whose
  Kirchhoff latent heat vanishes below the critical temperature are refused.

## Dispersed-phase fields

```toml
[[write_data]]
prefix = "spray"
fields = ["PARTICLE_VOLUME_FRACTION", "PARTICLE_U_X", "PARTICLE_SOURCE_RHOU_X"]
```

Runs with solid particles can write the particles as mesh fields, deposited as
the coupling deposits them (over `deposition_width`):

| Field | Meaning |
|---|---|
| `PARTICLE_VOLUME_FRACTION` | Particle volume per cell volume |
| `PARTICLE_NUMBER_DENSITY` | Particles per volume (counting `weight`) |
| `PARTICLE_U_X`, `_Y`, `_Z` | Mass-weighted mean particle velocity, 0 where there are none |
| `PARTICLE_SOURCE_<A>` | What the particles give the gas per volume and time at the written state, for `<A>` each conservative variable (`RHO`, `RHOU_X`, ..., `RHOE`); with `coupling = "two-way"` |

They are written by `[[write_data]]` and listed by `mallard list fields`.

For sprays, [`[[statistics.conditional]]` with `particles = true`](statistics.md#droplets-and-sprays)
gives the droplets' PDF of the mixture fraction (or of any gas field or
their own diameter), their mean diameter, temperature, mass and evaporation
rate `MDOT_P` on it, and their number per volume of the gas in each bin:

```toml
[[statistics.conditional]]
on = "MIXTURE_FRACTION"
particles = true
fields = ["D_P", "MDOT_P"]
range = [0.0, 0.5]
```

## Injectors

```toml
[particles]
type = "solid"
density = 800.0
weight = 1e3                  # droplets per parcel

[[particles.injectors]]
name = "spray"
point = [0.0, 0.05]           # the nozzle
rate = 2e5                    # parcels per second
speed = 30.0                  # m/s
direction = [1.0, 0.0]
cone_angle = 12.0             # half angle, degrees
start = 0.0
end = 5e-3
diameter = {distribution = "rosin_rammler", size = 40e-6, spread = 3.0, basis = "mass", min = 5e-6, max = 150e-6}

[[particles.injectors]]
name = "dust"
region = "inlet"              # a boundary zone: along its inward normal
mass_flow = 1e-4              # kg/s
speed = 5.0
diameter = 10e-6
```

Each `[[particles.injectors]]` seeds particles at random places
([Seeding](#seeding) lists the other ways in). How many and when:

- `count`: that many parcels at once, at `start`. By default `start` is the
  run's start, and they are there with the seeds before the first step (and
  in the initial output); a later `start` releases them at the end of the
  first step that reaches it;
- `mass` (solid particles): the same, the count being `mass / (weight m)`
  rounded to the nearest parcel, `m` the mean mass of a particle of its size
  distribution, so that the parcels' mass is `mass` to within half a parcel
  of mean mass (for one diameter; a distribution's sampled diameters add
  their statistical spread);
- `rate` parcels per second (or `mass_flow`, from the mean mass of a
  particle of its size distribution and `weight`): after every step, for the
  part of the step between `start` and `end`, carrying fractions of a parcel
  over to the next step so that over the run the count matches the rate.

Where:

- `point`: every particle at a nozzle;
- `region` a boundary zone (or several, `{type = "zones", ...}`): uniformly
  over the zone's faces, by area, with the velocity along the inward normal
  unless `direction` is given; `weighting = "mass_flux"` weighs the faces by
  the gas's mass flux into the domain instead (below). On straight faces the
  normal is the face's; on [curved boundaries](meshes.md#curved-boundaries)
  (`[[mesh.curved]]` or high-order mesh elements) particles enter on the
  curve or surface itself, uniformly in its true area, along its normal where
  each enters, so a circle sends a uniform radial fan however coarse its faces;
- `region` a filled region of shapes (a sphere, a box, their booleans) or of
  the mesh (`"domain"`, a cell zone), inline or by name: uniformly in its
  volume.

Solid particles leave with `velocity`, or `speed` along `direction`, spread
uniformly over a cone of half angle `cone_angle` about it (in angle in 2D, in
solid angle in 3D); with neither, each takes the gas velocity where it enters,
in equilibrium with the flow (`velocity = [0.0, 0.0]` starts them at rest).
`diameter` is a diameter or a size distribution, `weight` defaults to that of
`[particles]`, and `temperature` to that of `[particles]`, else the gas
temperature where each enters. Tracers take
none of these: they move with the gas.

**Settings that vary.** Each of `rate`, `mass_flow`, `velocity` (per
component), `speed`, `direction` (per component), `cone_angle`, `temperature`,
`weight` and `diameter`, and each parameter of a size distribution (`size`,
`spread`, `median`, `sigma`, `exponent`, `min`, `max`), may be an
[expression](expressions.md) in place of a number. `rate` and `mass_flow`
read `t` only; the others read `x`, `y`, `z` and `t`, evaluated for each
parcel at the point where it enters and the time it enters (the end of its
step). `count` and `mass` stay numbers, and so do `diameter` and `weight`
with `mass` or `mass_flow`, whose mean mass they set. A pulsed rate:

```toml
[[particles.injectors]]
name = "pulses"
point = [0.0, 0.05]
# 2e5 parcels/s for the first 30% of every 1 ms, ramping up over the first 5 ms
rate = "2e5 * min(t / 5e-3, 1) * (frac(t / 1e-3) < 0.3 ? 1 : 0)"
speed = 30.0
direction = [1.0, 0.0]
```

A nozzle's exit profile, parabolic across an inlet of radius 2 mm about
`y = 0.05`:

```toml
[[particles.injectors]]
name = "nozzle"
region = "inlet"
rate = 1e5
speed = "var r := (y - 0.05) / 2e-3; 40 * (1 - r^2)"
cone_angle = "15 * abs(y - 0.05) / 2e-3"   # wider at the edge
```

A size that varies across the injector, here a Rosin–Rammler distribution
whose size grows from the axis to the edge:

```toml
[[particles.injectors]]
name = "spray"
region = "inlet"
rate = 1e5
speed = 20.0
diameter = {distribution = "rosin_rammler", basis = "mass", size = "20e-6 + 1e-2 * abs(y - 0.05)", spread = 3.0, min = 2e-6, max = 200e-6}
```

How the expressions are evaluated:

- A rate of `t` is integrated over the part of each step within `start` and
  `end` by adaptive Simpson quadrature, to 1e-7 parcels per step (or 1e-10 of
  the step's parcels), carrying fractions of a parcel over as a constant rate
  does: the count over the run is the integral of the rate to within one
  parcel. Each step starts from 9 samples a quarter of a step apart in pairs,
  so a pulse shorter than about an eighth of a step may be missed: resolve
  pulses with the time step. `mallard check` and the default `capacity`
  integrate it the same way.
- A distribution whose parameters are expressions is drawn for each parcel
  from its parameters there, by the same inversion of its cumulative
  distribution as a distribution of numbers, computed for that parcel (on
  1024 cells in ln d), which costs about 2000 evaluations of its density per
  parcel. `"table"` distributions take numbers only.
- A value that is invalid where a particle enters (a negative speed, rate or
  diameter, a weight or temperature not above 0, a `cone_angle` outside
  [0, 90], a zero direction, NaN) keeps that particle out and stops the run
  at its next check, naming the injector, the key and the point.
- Numbers, or strings with units (`"30 m/s"`), are constants and give the
  same particles, bit for bit, as without expressions.

![The mass rate a mass_flow expression of t injects in each step against the expression's curve, and the mass injected against its integral](../images/guide/particle_injection_expression-light.svg#gh-light-mode-only)
![The mass rate a mass_flow expression of t injects in each step against the expression's curve, and the mass injected against its integral](../images/guide/particle_injection_expression-dark.svg#gh-dark-mode-only)

*A point injector with `mass_flow = "1e-6 * min(t / 10e-3, 1) * (1 + 0.5 *
sin(2 * pi * t / 5e-3))"` in a Mallard run of fixed `dt = 2.5e-4` (120
steps), 20 µm particles of density 1000 and `weight = 1`, so that every parcel
has the same mass. Left: the mass of the parcels each step injected over `dt`
(read from a restart file per step) follows the expression through the ramp
and the oscillation, up to 89 parcels per step. Right: after 30 ms the run
holds 5873 parcels (24.60 µg per meter of depth) against 5873.3 for the
integral of `mass_flow` over the mass of a parcel; at every step the count is
below the integral by the fraction of a parcel carried over, less than one.*

![Where injectors put particles: along the normal of a curved boundary zone, uniformly in a filled region, and from points with and without a cone](../images/guide/particle_injection_sites-light.svg#gh-light-mode-only)
![Where injectors put particles: along the normal of a curved boundary zone, uniformly in a filled region, and from points with and without a cone](../images/guide/particle_injection_sites-dark.svg#gh-dark-mode-only)

*Each panel a Mallard run of solid particles of 100 µm into air at rest.
Left: `region = "inner"`, the inner circle of an annulus of 48 cells around,
curved (`[[mesh.curved]]` with `type = "circle"`), with `speed = 5.0` and no
`direction`: particles enter uniformly along the circle and move along its
normal where each enters (arrows), a uniform radial fan, after 6 ms. Middle: a filled region,
the union of a disk and a tilted rectangle, with `velocity = [0.0, 0.0]`:
particles fill it uniformly in area, whatever cells (gray) it cuts. Right: two
`point` injectors with `speed = 10.0` along x, after 5 ms: `cone_angle = 15`
spreads the directions uniformly within ±15° (dotted), `cone_angle = 0`
sends every particle along `direction`.*

| Key | Default | Meaning |
|---|---|---|
| `name` | required | Its name: letters, digits and `_` |
| `point`, `region` | one of them | Where it injects |
| `count`, `mass`, `rate`, `mass_flow` | one of them | Parcels released at once at `start`, their total mass (solid particles; per meter of depth in 2D), parcels per second, or mass per second (solid particles; per meter of depth in 2D); `rate` and `mass_flow` may be expressions of `t` |
| `start`, `end` | 0, never | When it injects (`count` and `mass`: `start` only) |
| `velocity`, `speed` | the gas velocity where each enters | The particles' velocity, or their speed along `direction` (solid particles; at most one) |
| `direction` | the inward normal of a zone | Direction of the velocity with `speed` |
| `cone_angle` | 0 | Half angle of the cone of velocities, degrees |
| `weighting` | `"area"` | How a boundary zone's faces share the parcels: `"area"`, or `"mass_flux"`, by the gas's inflow through each |
| `diameter` | `[particles] diameter` | A diameter or a size distribution |
| `weight` | `[particles] weight` | Particles per parcel |
| `temperature` | `[particles] temperature`, else the gas temperature where each enters | With heat transfer |
| `subgrid_dispersion` | `[particles] subgrid_dispersion` | Its tracers move with a subgrid velocity besides the resolved one ([Subgrid dispersion](#subgrid-dispersion)) |

Every key but `name`, `point`, `region`, `count`, `mass`, `start`, `end`,
`subgrid_dispersion` and `weighting` may be an expression ([Settings that vary](#injectors)).

**Seeding with the flow.** Tracers that mark a stream (the fuel, for its
residence time) enter where its mass enters: on an inlet whose velocity or
density varies across it (a boundary layer, a profile, a turbulent inflow),
`weighting = "mass_flux"` gives each face a share of the parcels in proportion
to $\rho\,\mathbf{u}\cdot\mathbf{n}_{in}\,A$ of the gas there, recomputed
at every step, so the parcels follow an inflow that changes in time:

```toml
[[particles.injectors]]
name = "fuel"
region = "fuel_inlet"
rate = 2e5
weighting = "mass_flux"
```

Faces where the gas leaves get none; where no gas enters through any of the
injector's faces, they share the parcels by area. The mass flux is that of
the cell next to each face, the cell average, so a face's share is that of
its cell's row of the profile. The parcels are still uniform within each face, and `rate`
stays the number of parcels per second: a flux-weighted average over the
inlet is the plain average over these parcels.

![Parcels injected against rate times time for 0.7 parcels per step with the fraction carried over, and the mass of a mass_flow injector against mass_flow times time](../images/guide/particle_injection_rate-light.svg#gh-light-mode-only)
![Parcels injected against rate times time for 0.7 parcels per step with the fraction carried over, and the mass of a mass_flow injector against mass_flow times time](../images/guide/particle_injection_rate-dark.svg#gh-dark-mode-only)

*Two injectors in one Mallard run of fixed `dt = 1e-3`. Left: `rate = 700`
is 0.7 parcels per step, so steps inject 0 or 1 parcel (dots), and the
fraction left over (bottom) is carried to the next step: the count is always
rate × time injecting minus that fraction, below one parcel. `start = 3.5e-3`
and `end = 26.5e-3` fall within steps, which inject for the part of the step
inside the window; after `end` the count stays at 16 of 16.1. Right:
`mass_flow` with diameters uniform in [20, 40] µm sets a rate of 20 parcels
per step from the mean mass of a particle; the mass injected follows
mass_flow × t to within the randomness of the diameters (98.6% after 30
steps).*

**Size distributions.** `diameter = {distribution = ..., basis = ...}` with:

| `distribution` | Parameters | PDF or CDF |
|---|---|---|
| `"rosin_rammler"` | `size` X, `spread` q | 1 - F(d) = exp(-(d/X)^q) |
| `"log_normal"` | `median`, `sigma` | ln d normal, of standard deviation `sigma` |
| `"nukiyama_tanasawa"` | `size` X, `spread` q, `exponent` p | f(d) ~ d^p exp(-(d/X)^q) |
| `"uniform"` | `min`, `max` | f(d) constant |
| `"table"` | `diameters`, `pdf` | f(d) linear between the points |

`basis` is required: `"number"` makes it the distribution of the particles' diameters;
`"mass"` that of their mass (Rosin–Rammler fits of sprays usually are),
whose particles are then mostly the small ones, f by number being f by mass
over d^3. `min` and `max` clip it, by default at the 1e-9 and 1 - 1e-9
quantiles in its basis; a distribution by mass whose number of small
particles diverges (Rosin–Rammler with `spread` below 3) needs a `min`. The
setup log shows each injector's mean diameter D10 and Sauter mean diameter
D32.

![The diameters drawn from each of the five size distributions against its density, by number and by mass](../images/guide/particle_size_distributions-light.svg#gh-light-mode-only)
![The diameters drawn from each of the five size distributions against its density, by number and by mass](../images/guide/particle_size_distributions-dark.svg#gh-dark-mode-only)

*20000 diameters drawn by Mallard from each distribution (histograms)
against its density (lines), by number (blue) and by mass (orange), both
normalized. The solid line is the density the input gives, in its `basis`; the
dashed one follows from it, f by mass being f by number times d³. The same
parameters by mass put most particles at small diameters (`rosin_rammler`,
`table`); by number, most of the mass is in the few large particles
(`uniform` by number is far from uniform by mass). Parameters: `rosin_rammler`
`size = 40e-6`, `spread = 3.0`, `min = 5e-6`, `max = 100e-6`; `log_normal`
`median = 20e-6`, `sigma = 0.5`; `nukiyama_tanasawa` `size = 8e-6`,
`spread = 1.0`, `exponent = 2.0`; `uniform` `min = 10e-6`, `max = 50e-6`;
`table` `diameters = [10e-6, 30e-6, 60e-6, 90e-6]`, `pdf = [0.0, 1.0, 1.0, 0.0]`.*

![A spray from a point injector with a 12° cone into air at rest, its parcels colored by diameter, and the diameters it drew against the Rosin-Rammler distribution by number and by mass](../images/guide/particle_injection-light.svg#gh-light-mode-only)
![A spray from a point injector with a 12° cone into air at rest, its parcels colored by diameter, and the diameters it drew against the Rosin-Rammler distribution by number and by mass](../images/guide/particle_injection-dark.svg#gh-dark-mode-only)

*A point injector (`rate = 1e6`, `speed = 30.0`, `cone_angle = 12.0`) of
droplets of density 800 kg/m³ into air at rest, after 4 ms (a Mallard run).
Left: the parcels within the cone, the small ones stopped by drag near the
nozzle and the large ones carried farthest. Right: the 4000 diameters drawn
from `{distribution = "rosin_rammler", size = 40e-6, spread = 3.0, basis = "mass", min = 5e-6, max = 150e-6}`
against its density by mass and by number (`f / d³`), in `ln d`: by mass the
distribution peaks near `size`, by number the particles are mostly the small
ones.*

**Reproducibility.** Each injected particle draws its place, direction and
diameter from random numbers keyed by `[particles] seed`, its injector and its
count within the injector, not from a sequence: the same particles enter on
any number of ranks, with step graphs or without, and a restarted run
continues the injection exactly (restart files carry each injector's count and
fraction of a parcel, so a `count` injector releases once). Changing the time step changes when particles enter,
not what they are.

**Capacity.** By default every rank has slots for every particle the run can
inject: the seeds and what the injectors emit up to `[run] t_stop` (or
`n_steps` steps of a fixed `dt`). Without either, an injector with no `end`
needs `capacity`. For long runs whose particles leave the domain, set
`capacity` to the most that are in it at once: a run that runs out of slots
stops, naming it. `mallard check` reports each injector (where, along what,
its rate or count, mass flow and parcels over the run) in its JSON
(`particle_injectors`).

**Pitfalls.**

- Particles of a rate enter at the end of a step, at the point or face where they are
  drawn, all together: a step's particles have the same age. At large rates
  per step, streams come in bunches a step's travel apart.
- A filled region's particles are placed in the cells it covers by their
  volume fractions, which sample its edge: in cells it cuts, the density is
  as exact as the fractions. A shape that barely touches a cell (less than about
  a thousandth of it) may put that cell's few particles at one point of it.
- Particles that take the gas velocity or temperature get it from the gas
  where they enter at the end of the step, which costs a pass over the
  particles each step: give `velocity` (or `speed`) and `temperature` where
  the values are known.

## Per-particle quantities

```toml
[[particles.quantities]]
name = "T_CAVITY"
integral = "in(cavity)"          # time spent in the region cavity of [regions]

[[particles.quantities]]
name = "T_MAX"
max = "T"

[[particles.quantities]]
name = "T_HOT"
first_time = "T > 1500"

[[particles.quantities]]
name = "TURNS"
winding = {point = [0.052, -0.063, 0.0], axis = [0.0, 0.0, 1.0]}
```

*Used in:*
[`tracer_vortex`](https://matthewbonanni.github.io/mallard/docs/examples/#tracer-vortex),
[`particle_vortex`](https://matthewbonanni.github.io/mallard/docs/examples/#particle-vortex),
[`particle_step`](https://matthewbonanni.github.io/mallard/docs/examples/#particle-step),
[`particle_wake`](https://matthewbonanni.github.io/mallard/docs/examples/#particle-wake).

Each `[[particles.quantities]]` follows one value along every particle's
path, for residence times, exposure (the time integral of a temperature or a
concentration), peak values and when something first happened. A quantity is
one of:

| Key | Meaning |
|---|---|
| `integral = "<expression>"` | The time integral of the expression along the path, from 0 at the seed |
| `max = "<expression>"`, `min = ...` | Its largest (smallest) value, `-inf` (`inf`) until the first sample |
| `first_time = "<condition>"` | The first time `t` at which the condition holds (is not 0), `nan` until then |
| `winding = {point = [...], axis = [...]}` | The turns of the particle about the axis through the point, unwrapped and signed (positive counterclockwise about the axis); 2D takes no `axis` (it is `z`) |

and each takes:

| Key | Default | Meaning |
|---|---|---|
| `name` | required | The quantity's name, a field name: uppercase letters, digits and `_`, starting with a letter (`TURNS`, `T_MAX`), and none of the variables below in any case |
| `while` | none | A condition: the quantity integrates, or samples, only where it holds |

Expressions follow the [expression syntax](expressions.md) and read, at the
particle:

- `x`, `y` (`z`) and `t`;
- the gas: `RHO`, `U_X`, `U_Y` (`U_Z`), `P` and, for a single gas and for droplets, `T`,
  evaluated as the particle's velocity is, from the reconstruction polynomial
  of its cell;
- the particle velocity `V_X`, `V_Y` (`V_Z`), for tracers the gas velocity;
- the particle temperature `T_P`, for a single gas and for droplets, the gas
  temperature for particles without heat transfer;
- the particle diameter `D_P` (solid particles and droplets; `nan` for tracers);
- the quantities listed before this one;
- `in(name)`: 1 inside the region `name` of [regions](geometry.md#named-regions)
  and 0 outside, smooth across the region's `edge`.

Some quantities worth knowing:

| Quantity | What it measures |
|---|---|
| `integral = "1"` | The particle's age |
| `integral = "in(name)"` | Total residence time in a region |
| `integral = "hypot(V_X, V_Y)"` | Path length (2D) |
| `integral = "hypot(V_X - U_X, V_Y - U_Y)"` | Time-integrated slip of a solid particle |
| `max = "hypot(U_X - V_X, U_Y - V_Y) * RHO * 20e-6 / 1.8e-5"` | Peak particle Reynolds number (here `d` = 20 µm, `mu` = 1.8 × 10⁻⁵) |
| `integral = "T"`, `while = "T > 1200"` | Thermal exposure above a threshold |
| `first_time = "x > 0.3"` | Arrival time at a plane |

Integrals and windings are part of the time integrator's state, as the
positions are: each stage evaluates them at its own position, so they converge
at the integrator's order (fourth with `RK4`). An integrand that jumps, such as
`in(name)` of a region without an `edge`, is integrated to within a step at
each crossing; give the region an `edge` of a few steps' travel to keep the
order. Extrema and first times sample the start of every step, where the
state is the accepted solution, so they are exact to the step: a peak between
two steps' starts is missed by the difference.

Quantities are written by [snapshots](#particle-snapshots) that list them, continue across restarts (a
quantity the restart file does not have starts afresh), move with their
particles between ranks, and are bitwise the same on any number of ranks.

## Particle probes

```toml
[[particles.probes]]
name = "core"
region = {type = "disk", center = [0.25, 0.25], radius = 0.12}
fields = ["TURNS", "hypot(U_X, U_Y)"]
interval = 100
```

*Used in:*
[`cad_regions`](https://matthewbonanni.github.io/mallard/docs/examples/#cad-regions),
[`tracer_vortex`](https://matthewbonanni.github.io/mallard/docs/examples/#tracer-vortex),
[`couette_dispersion`](https://matthewbonanni.github.io/mallard/docs/examples/#couette-dispersion),
[`ash_plume`](https://matthewbonanni.github.io/mallard/docs/examples/#ash-plume),
[`particle_cloud`](https://matthewbonanni.github.io/mallard/docs/examples/#particle-cloud)
and [more](https://matthewbonanni.github.io/mallard/docs/examples/).

A particle probe writes, every `interval` steps, the number of particles in
its region and the mean, standard deviation, minimum and maximum of each field
over them: one row per sample of its CSV file (`step`, `t`, `COUNT`, then
`MEAN_<field>`, `STD_<field>`, `MIN_<field>`, `MAX_<field>`).

| Key | Default | Meaning |
|---|---|---|
| `name` | required | The probe's name |
| `region` | every particle | A filled region of primitives, inline or a name of [regions](geometry.md#named-regions), that does not move |
| `fields` | none (the count only) | Expressions of the particle variables above, the quantities among them |
| `interval` | 1 | Steps between samples |
| `file` | `particle_probe_<name>.csv` | Its CSV file |

Sums are exact in fixed point, so the statistics are bitwise the same on any
number of ranks. A probe samples on the host: steps decided on the device stop
at its samples.

A probe without a region and with no fields counts the particles still in
the domain: with `[[particles.walls]]` that stick, the decrease is the
deposition history.

**Pitfalls (quantities and probes).**

- An expression reading `T` or `T_P` in a mixture is an error, except for
  droplets: particle expressions have temperatures for a single gas and for
  droplets only.
- `in(name)` and probe regions are regions of primitives that do not move
  (boolean combinations included); at most 4 regions in all particle
  expressions, 4 probes with regions, and 16 quantities.
- Probes count particles by their positions only, at the sampling step; the
  residence time of visits (per visit, total, visit counts) is a quantity:
  `integral = "in(name)"` gives the total.

## Particle snapshots

```toml
[[write_data]]
prefix = "flow"
time_interval = 0.5
fields = ["RHO", "U"]
particle_fields = ["V", "T_P", "TURNS"]
```

*Used in:*
[`tracer_vortex`](https://matthewbonanni.github.io/mallard/docs/examples/#tracer-vortex),
[`particle_cloud`](https://matthewbonanni.github.io/mallard/docs/examples/#particle-cloud),
[`particle_vortex`](https://matthewbonanni.github.io/mallard/docs/examples/#particle-vortex).

`particle_fields` in a [`[[write_data]]`](output.md#solution-snapshots-write_data)
entry writes the particles at each of its snapshots: their positions, `ID`,
and the variables listed (`RHO`, `U`, `P`, `T` of the gas at each particle,
`V`, `T_P`, and quantities by name). With `fields` too, the mesh and the
particles are two blocks of one series, which ParaView 6.0 and later open;
`particles = "separate"` writes them as two series instead, for ParaView 5.12
and later; `region` keeps the particles in a volume. Files, layout and
pitfalls: [Particle snapshots](output.md#particle-snapshots). Restart files
carry every particle and quantity whatever the snapshots write.

![Three particle snapshots of the particle_vortex example over the gas speed: heavy particles seeded in a vortex core are flung out of it and heat toward the gas temperature](../images/guide/particle_snapshots-light.svg#gh-light-mode-only)
![Three particle snapshots of the particle_vortex example over the gas speed: heavy particles seeded in a vortex core are flung out of it and heat toward the gas temperature](../images/guide/particle_snapshots-dark.svg#gh-dark-mode-only)

*Particle snapshots (`particle_fields = ["T_P", "SLIP_MAX"]`) of the
[`particle_vortex`](https://matthewbonanni.github.io/mallard/docs/examples/#particle-vortex)
example at `t` = 0, 3 and 6, over the gas speed of a mesh snapshot at the same
times (a Mallard run): the heavy particles seeded in one vortex are flung out
of it into the strain between the vortices and heat from 0.4 toward the gas's
1/1.4.*

## Particle crossings

```toml
[[particles.crossings]]        # each particle leaving through the outlet, once
name = "outlet"
region = "outlet"
fields = ["V", "RESIDENCE"]

[[particles.crossings]]        # each crossing of the plane x = 0.2, either way
name = "station"
region = {type = "boundary", of = {type = "half_space", point = [0.2, 0, 0], normal = [-1, 0, 0]}}
```

A `[[particles.crossings]]` entry writes a row to its CSV file
(`particle_crossings_<name>.csv`) for each particle that leaves through a
boundary zone, or that crosses a surface: `step`, `t`, `id`, the point where
it crossed (`x`, `y`, `z`), for a surface its `DIRECTION` (`1` out of the
region the surface bounds, `-1` into it), then the `fields`.

- **A boundary zone** (`region = "outlet"`): inlets, outlets and far-field
  boundaries remove the particles that reach them, and walls of
  [`[[particles.walls]]`](#solid-particles) that catch them; each is
  recorded once, as it is removed, where its path met the boundary.
- **A surface** (a curve in 2D): the boundary of a region of shapes,
  `{type = "boundary", of = ...}`, a closed surface or, from a `half_space`,
  a plane; an `intersection` or `difference` clips it (at most 2 regions per
  piece, 8 pieces in all), e.g. the boundary of a sphere in a half space is a
  cap and a disk. A particle is recorded at every crossing, either way.

The crossing point lies on the particle's straight path through the step and
`t` is the step's time at that fraction of the path. The `fields` take the
variables of [snapshots](#particle-snapshots): the particle's velocity,
temperature and quantities at the end of the step, and the gas at its last
stage. Rows are sorted by step, then by id, so the files are bitwise the same
on any number of ranks and with or without step graphs. A restarted run
appends to them, after the run's `# mallard-run` line.

![Crossings of the circle bounding the core probe's disk in the particle_vortex example: 20 particles leave the core, and the seeds inside less the net crossings out match the probe's count at every sample](../images/guide/particle_crossings-light.svg#gh-light-mode-only)
![Crossings of the circle bounding the core probe's disk in the particle_vortex example: 20 particles leave the core, and the seeds inside less the net crossings out match the probe's count at every sample](../images/guide/particle_crossings-dark.svg#gh-dark-mode-only)

*The [`particle_vortex`](https://matthewbonanni.github.io/mallard/docs/examples/#particle-vortex)
example with crossings of the boundary of its probe's disk,
`region = {type = "boundary", of = {type = "disk", center = [0.25, 0.25], radius = 0.1}}`
(a Mallard run). Left: the seeds and the crossing points, all out of the disk.
Right: the 21 seeds inside less the net crossings out, by `t` of the rows,
against the probe `core`'s count at its samples.*

**Pitfalls.**

- The host writes the crossings after every step, so a run with crossings
  takes one step per step graph launch (GPU runs lose some of the graphs'
  speed).
- Each particle is recorded at most once per surface piece per step: a path
  that crosses the same piece twice within a step (a grazing pass) is not.
- Surfaces are not repeated across periodic boundaries, and a particle
  crossing one in the step it wraps around a periodic boundary is found from
  its unwrapped path.
- A restart from an earlier restart file than the last appends the steps after
  it again; take the rows of the last `# mallard-run` block for those steps.
- The events of a step are held on the device: up to `capacity` per surface
  piece, plus `capacity` for the boundary zones.

## Particle fluxes

Particle mass flux through a plane, every 100 steps:

```toml
[[particles.fluxes]]
name = "station"
region = {type = "boundary", of = {type = "half_space", point = [0.2, 0, 0], normal = [1, 0, 0]}}
interval = 100
```

Deposition rate on a wall that catches the particles:

```toml
[[particles.walls]]
zones = ["plate"]
interaction = "stick"

[[particles.fluxes]]
name = "deposition"
region = "plate"
interval = 100
```

A `[[particles.fluxes]]` entry counts the particles that cross a surface or
leave through a boundary zone, as [`[[particles.crossings]]`](#particle-crossings)
finds them, and writes one row per `interval` steps to its CSV file
(`particle_fluxes_<name>.csv`) instead of a row per crossing:

| Column | Meaning |
|---|---|
| `step`, `t` | The step and time of the row |
| `t_start` | The time of the previous row (0, or the restart's time, for the first): the row counts the crossings in (`t_start`, `t`] |
| `PARCELS_OUT`, `PARCELS_IN`, `PARCELS_NET` | Parcels crossing out of the region the surface bounds, into it, and out less in; through a boundary zone, those leaving (`in` is 0) |
| `PARTICLES_OUT`, `PARTICLES_IN`, `PARTICLES_NET` | Solid particles of one weight and diameter only: parcels times `weight`, the physical particles (per unit depth in 2D) |
| `MASS_OUT`, `MASS_IN`, `MASS_NET` | Solid particles of one weight and diameter only: particles times the mass of one, `density * pi * diameter^3 / 6` |
| `MASS_RATE` | Solid particles of one weight and diameter only: `MASS_NET / (t - t_start)`, the mass flux through the surface over the interval |

A half space is the side its `normal` points away from: the plane above
bounds `x < 0.2`, so `out` counts the particles crossing it toward `+x`,
downstream, and `MASS_RATE` is the mass flux in that direction. Tracers are massless and get the parcel counts
only, and so do particles whose parcels differ in weight or diameter (from
[injectors](#injectors), or droplets), until fluxes weigh each parcel. The counts are integers summed on the device, so the rows are bitwise
the same on any number of ranks and with or without step graphs, and no
per-crossing rows are written or held: a run with millions of crossings
writes one small row per interval. Steps decided on the device stop at the
rows, as for [probes](#particle-probes).

![Fluxes through the circle bounding the core probe's disk in the particle_vortex example: parcels out and in per interval, and the seeds inside less the summed net flux, which equals the probe's count at every row](../images/guide/particle_fluxes-light.svg#gh-light-mode-only)
![Fluxes through the circle bounding the core probe's disk in the particle_vortex example: parcels out and in per interval, and the seeds inside less the summed net flux, which equals the probe's count at every row](../images/guide/particle_fluxes-dark.svg#gh-dark-mode-only)

*The [`particle_vortex`](https://matthewbonanni.github.io/mallard/docs/examples/#particle-vortex)
example with fluxes through the boundary of its probe's disk every 50 steps,
the probe's interval (a Mallard run). Left: the parcels out of and into the
disk per row (20 out, none in) and their mass. Right: the 21 seeds inside
less the summed `PARCELS_NET`, against the probe `core`'s count at the same
steps: equal at every row.*

**Pitfalls.**

- A closed surface counts every crossing either way, so a particle orbiting
  near it adds to both `out` and `in`; `net` is what changes the count inside.
- A restart starts a new interval at its time: write restarts at multiples of
  `interval` to keep the rows of a straight run.
- The last row is at the last multiple of `interval`: the crossings after it
  are not written.
- The limits and the second-order location of
  [`[[particles.crossings]]`](#particle-crossings) apply: a grazing pass
  through a surface within one step is not counted.

## Particle trajectories

```toml
[[particles.trajectories]]     # 1 % of the particles, every 10 steps
name = "sample"
interval = 10
fraction = 0.01
fields = ["V", "T_P"]

[[particles.trajectories]]     # the particles seeded near the nozzle
name = "nozzle"
time_interval = 1e-4
region = {type = "sphere", center = [0, 0, 0], radius = 0.01}
```

A `[[particles.trajectories]]` entry appends a row to its CSV file
(`particle_trajectories_<name>.csv`) for each particle it follows, at the
start and every `interval` steps or `time_interval` of simulated time: `step`,
`t`, `id`, the position `x`, `y`, (`z`), then the `fields`, the variables of
[snapshots](#particle-snapshots). Plot a pathline by selecting the rows of one
`id`.

It follows every particle unless a subset is given; both together keep the
particles in both:

- **`fraction`**: the share of the particles, chosen by a hash of their ids,
  so the same particles on any number of ranks, and those of a smaller
  fraction are among those of a larger one.
- **`region`**: the particles seeded inside a region of shapes, wherever they
  go afterwards.

Rows are sorted by step, then by id, so the files are bitwise the same on any
number of ranks and with or without step graphs. A restarted run appends to
them, after the run's `# mallard-run` line, from its first output after the
restart.

![Trajectories of 15 of the 81 particles of the particle_vortex example, colored by their temperature: they spiral out of the vortex core, heating toward the gas temperature](../images/guide/particle_trajectories-light.svg#gh-light-mode-only)
![Trajectories of 15 of the 81 particles of the particle_vortex example, colored by their temperature: they spiral out of the vortex core, heating toward the gas temperature](../images/guide/particle_trajectories-dark.svg#gh-dark-mode-only)

*Trajectories (`interval = 10`, `fraction = 0.25`, `fields = ["T_P"]`) of the
[`particle_vortex`](https://matthewbonanni.github.io/mallard/docs/examples/#particle-vortex)
example, one pathline per `id` of the CSV file, colored by `T_P` (a Mallard
run): the hash of the ids chose 15 of the 81 particles, which spiral out of
their vortex (dots: seeds) as they heat toward the gas temperature.*

**Pitfalls.**

- Each output gathers the subset's rows on rank 0: follow a fraction of a
  large cloud, and use [snapshots](#particle-snapshots) for all of it.
- The subset is chosen from the seed points of `[particles]`: a restart with
  other seeds follows the particles of the new seeds' ids and points.
- A restart from an earlier restart file than the last appends the outputs
  after it again; take the rows of the last `# mallard-run` block for those
  steps.

## Accuracy

The particles read the gas from the reconstruction's polynomial at their
positions and move with the flow's time integrator, so their error has the
flow's orders:

| | Order | Measured ([verification manual](../verification/index.md#lagrangian-particles)) |
|---|---|---|
| Gas at the particle, TENO of order `k` | `k` | 2.95 to 5.23 for TENO3 to TENO5 on quadrilaterals, triangles, hexahedra and tetrahedra |
| Gas at the particle, `FO` and `MUSCL` | 2 | 1.96 to 3.07 (the linear least-squares fit) |
| Pressure-gradient, added-mass and lift forces, TENO of order `k` | `k - 1` (their gradients) | 1.89 to 1.99 (TENO3) and 2.66 to 3.10 (TENO4), pressure gradient and lift, on quadrilaterals, triangles, hexahedra and tetrahedra; 0.63 to 1.16 with the cell's least-squares gradient of earlier versions |
| Pathlines in space | the flow's: 1 (`FO`), 2 (`MUSCL`), `k` (TENO) | 0.92 to 0.94 (`FO`), 2.28 to 3.19 (`MUSCL`), 2.94 to 5.09 (TENO3 to TENO5) |
| Trajectories in time | the integrator's: 1 (`FE`), 3 (`SSPRK3`, `RDPK3Sp35`), 4 (`RK4`, `SSPRK54`, `CK45`) | 1.02 to 1.05, 2.97 to 3.14 and 3.96 to 4.22: tracers, drag relaxation, settling and Schiller-Naumann response, also at `dt = tau / 2` |
| Stiff particles (`tau < dt`), exponential | 3, exact for a gas velocity and force linear over the step | 2.90 (position) and 2.79 (velocity), RK4 at `dt / tau` = 12.5 to 3.1 |
| A bounce | exact for drag in uniform gas and constant acceleration; else 1 in `dt` | round-off (`ABounceIsLocatedWithinTheStep`) |

![Errors of solid particles' trajectories against the number of steps, by integrator](../images/verification/particles-time-light.svg#gh-light-mode-only)
![Errors of solid particles' trajectories against the number of steps, by integrator](../images/verification/particles-time-dark.svg#gh-dark-mode-only)

In practice:

- Choose the reconstruction for the flow; the particles inherit its order.
  In the vortex study, TENO5 on 32² cells is as accurate as MUSCL on 64²,
  and the gap grows with the accuracy asked for.
- The time step of a stable flow (CFL below 1) moves particles less than a
  cell per step and resolves their relaxation, exponentially when `tau < dt`. Check a
  trajectory statistic at two values of `cfl` when it matters.
- Particle counts at a wall (deposition) and in regions are discrete:
  converge them in the number of particles as well as the mesh.

### Clustering in turbulence

Inertial particles in turbulence leave the vortices and gather in the strained,
low-vorticity regions between them (preferential concentration), most strongly
at Kolmogorov-scale Stokes numbers $St = \tau_p / \tau_\eta$ near 1. The
[`particle_clustering`](https://matthewbonanni.github.io/mallard/docs/examples/#particle-clustering)
example measures it as DNS studies do: the radial distribution function
$g(r)$ of each class of particles (pairs closer than $r$ over those of as many
uniformly random particles) follows $g \approx c_0 (\eta / r)^{c_1}$ at the
dissipative scales, and $c_1$ against $St$ is compared with Ireland, Bragg
and Collins ([2016](../references.md#ireland-2016)). Eight injectors seed
50,000 particles each at once, one diameter per injector:

```toml
[particles]
type = "solid"
density = 1000.0
drag = "stokes"

[[particles.injectors]]
name = "tau_0_4"
region = "box"          # the whole periodic box, a region of [regions]
count = 50000
diameter = 4.2208269018e-03
```

![Particles of two Stokes numbers over the vorticity in a slab of the box, their radial distribution functions, and the clustering exponent c1 against the Stokes number beside the DNS of Ireland et al.](../images/guide/particle_clustering-light.svg#gh-light-mode-only)
![Particles of two Stokes numbers over the vorticity in a slab of the box, their radial distribution functions, and the clustering exponent c1 against the Stokes number beside the DNS of Ireland et al.](../images/guide/particle_clustering-dark.svg#gh-dark-mode-only)

*The example on $64^3$ hexahedra (TENO5), decaying from $Re_\lambda = 35$
(a Mallard run). Top: the particles of $St = 0.06$ and $0.53$ in a slab one
cell thick over the vorticity magnitude at $t / \tau = 4$; the latter
avoid the vortices. Bottom left: $g(r / \eta)$ of every class. Bottom right:
$c_1$ of every class at five times, as the decaying turbulence lowers its
Stokes number, against the DNS at $Re_\lambda = 88$ (line) to $597$ (band).*

For $St < 0.5$, where the DNS finds $c_1$ independent of the Reynolds
number, the run agrees with it within 0.03 on average. The peak, 0.55 at
$St \approx 0.5$ against 0.72 at $St = 0.7$, and the clustering of heavier
particles are lower: in the DNS they grow with $Re_\lambda$, and this run's
$Re_\lambda$ of 13 to 17 has almost no inertial range ($48^3$ cells give
the same $c_1$ within 0.04, so the mesh is not the cause). Clustering at
$St \gtrsim 1$ needs the Reynolds numbers of the DNS, and so meshes that
resolve $\eta$ at them ($256^3$ at $Re_\lambda = 100$).

## Performance

- **Cost.** Each particle costs an evaluation of its cell's polynomial per
  stage and a walk of a cell or two per step, independent of the other
  particles. Kernels run over every slot, so a `capacity` far above the number
  of particles costs memory and time.
- **Linear fits.** With `FO`, `MUSCL` or troubled TENO cells, the particles
  read the stage's least-squares gradients, which viscous runs compute anyway;
  in inviscid runs the cells holding particles (only those) compute one each
  stage.
- **Sorting.** At the start and every `sort_interval` steps (default 10) each rank moves its
  particles into its first slots, ordered by the cell holding them, and so
  along the mesh's [cell numbering](performance.md#cell-numbering): neighboring
  particles then read neighboring cells' data and polynomials, and the empty
  slots gather at the end. Results are bitwise the same with any interval, 0
  (never) included. Sort more often (5 to 10) when particles cross a cell in a
  few steps, less often when they barely move:

    ```toml
    [particles]
    type = "tracer"
    sort_interval = 10
    ```

- **Several ranks.** Particles that change rank go through the host at every
  step, which takes distributed runs with particles out of CUDA graphs. On one
  GPU, steps with particles are graphed.
- **Output.** [Snapshots](#particle-snapshots) write each rank's particles
  in parallel. Restart files carry every particle on every rank: fine for
  thousands to hundreds of thousands of particles, not millions.
- **Probes** sample on the host: a probe every step of a GPU run stops the
  device at every step; sample every 10 to 100 steps.

## Checklist

1. Estimate $\tau$ and $St$ for your particles and flow ([table](#which-particles)):
   tracers for $St \ll 1$ without settling, solid particles otherwise.
2. Solid particles: `[physics] type = "navier_stokes"` with the right `mu`
   (its temperature dependence included), `diameter`, `density`, `gravity`.
3. Choose the [drag law](#drag-laws): check $Re_p$ (a `max` quantity,
   above), and the Knudsen and slip Mach numbers: `singh` above
   $Kn = 0.01$ or $M = 0.3$; above $Re_p = 800$ Schiller-Naumann is outside
   its range.
4. Walls: `restitution` from experiments on your materials, or `stick` for
   deposition.
5. Converge the statistic you report in `cfl` (time), the mesh (space) and the
   number of particles.

*Design notes:* [particles](../design/particles.md), [liquid library](../design/liquid_library.md).
