# Lagrangian particles

Design of the particle core (#766), the first layer of the Euler-Lagrange model
of #291. User docs: [Particles](../guide/particles.md); equations and their
accuracy: [theory](../theory/particles.md) and
[verification](../verification/index.md#lagrangian-particles). Later layers (#756-#765,
output in #753) build on the decisions here; what this layer leaves to them is
listed at the end.

## Goals and constraints

- Millions of live particles per GPU, seeded continuously, on mixed-element
  unstructured meshes, 2D and 3D.
- The gas fields at a particle come from the reconstruction's own polynomial in
  the particle's cell, so that trajectories keep the spatial order of the flow.
- Trajectories keep the flow's order in time.
- Bitwise identical results on any rank count, with NCCL or MPI, graphed or
  not, and across restarts.
- Everything on the step path runs inside the step's CUDA graph.
- A run without `[particles]` does exactly what it did before: no allocation,
  no kernel, no message.

## Storage

Particles live on the device as a structure of arrays over a fixed number of
*slots* per rank (`[particles] capacity`):

| Array | Per slot | |
|---|---|---|
| `x` | `width` reals | position, in the frame of the cell that holds it, the velocity of solid particles (#757), then the integrated quantities (#756) |
| `aux` | `n_aux` reals | extrema and first times of quantities (#756) |
| `id` | `uint64_t` | global id in injection order; `EMPTY` (all bits set) marks a free slot |
| `cell` | `uint32_t` | local cell holding the particle at the start of the step |

Fixed capacity is what makes the step graphable: no kernel allocates, every
launch has a size the graph recorded, and adding or removing a particle writes
a slot. Kernels run over every slot and skip the empty ones. Later layers add
per-particle arrays (velocity, temperature, diameter, mass, the quantities of
#756) as further arrays of the same length; positions stay the only one the
integrator sees until a layer needs more (#757 adds the velocity to the
integrated block).

Removing and inserting never moves a live particle: free slots are found by a
prefix sum over `id == EMPTY`, and the *k*-th incoming particle takes the
*k*-th free slot. Only the periodic [sort by cell](#sorting-by-cell-540) moves
them. Slot order never enters a result: particles do not interact in this
layer, and output sorts by id.

The default capacity is the global particle count, so that every rank can hold
every particle and migration never runs out of slots: the seeds plus, for each
injector, `ceil(rate * duration) + 1` parcels up to the end of the run (its
`count` if it releases at once).
Load balancing (#763) bounds it. Solid particles carry `props` (diameter and
weight, per slot), which injectors set per particle.

## The particle block of the State

`State` (`src/common/state.h`) gains a third block, `particles`, next to the
flow block and the species: a flat view of `width * capacity` reals, `width`
per slot (the position, then what later layers integrate). Every time
integrator updates its states only through `axpby`, `lerp`, `deep_copy` and the
low-storage stage kernels, and all of them now loop over the three blocks, so
every integrator (FE, RK4, SSPRK3, SSPRK54, CK45, RDPK3Sp35) advances the
particles at its own order, with the same stage times as the flow, and the
error controller's rejected steps restore the particles with the flow.
Without particles the block is empty and its loops are not launched, exactly as
the species block of a single gas.

The right-hand side of the block is the particle velocity: after the flow's
`calc_rhs` of a stage, `Particles::velocity` evaluates the gas velocity at each
stage position from the polynomial of the cell that held the particle at the
start of the step (below), in that cell's frame. No stage walks across faces.

Alternatives considered:

- *A separate particle integrator after the flow step*, with the gas velocity
  interpolated in time between the start and the end of the step: first or
  second order in time whatever the flow's integrator, and a second copy of
  every integrator's logic.
- *Particles as extra "cells" of the flow block*: mixes per-cell and
  per-particle sizes in every flow kernel.

## Location in unstructured cells

A particle moves less than a cell per step (CFL below 1), so it is located by
walking across faces from the cell it was in: each step of the walk leaves
through the face whose plane the point lies farthest outside of, and stops when
the point is inside every face plane of the cell (to a relative tolerance of
the cell size). On convex cells this terminates; a step limit (64) catches the
rare cycle on distorted meshes, and the particle is then counted as lost.
Faces are the mesh's planar faces (centroid and normal), the same ones the flux
uses, so location matches the finite-volume cells exactly on straight-sided
meshes; on curved meshes the planar faces approximate the curved boundary.

Periodic faces carry a shift row (`Mesh::face_shift`): crossing one maps the
position into the neighbor's frame (`PeriodicMaps::forward`/`backward`), so a
particle wraps across translational and rotational periodic boundaries. The
walk runs once per step, after it (`relocate`).

Each face has a particle action, set at setup from its boundary condition:
cross (interior faces), reflect (walls and symmetry planes: the position is
mirrored in the face plane), exit (inlets, outlets, far field: the particle is
removed and counted), or lost (partition faces of the outermost halo layer,
which a particle can only reach by moving more than a halo layer in one step).

Seeds are located once at setup by `locate_points`, the point location of the
probes and statistics (a box search on the host): the owning rank of the cell
containing a seed takes it, ties go to the lowest global cell id, so every rank
count seeds the same particles in the same cells.

## Fields at the particle

The gas velocity at a point comes from the polynomial the reconstruction
already builds:

- With TENO, `FaceReconstruction::point_values` evaluates the cell's central
  polynomial (the one the probes and the transmissive boundaries use) where the
  cell is smooth by TENO's measure and the value admissible.
- Elsewhere (troubled cells, first-order and MUSCL schemes), the cell's linear
  least-squares fit (`LSQVertexGradientFunctor`, the gradient of the viscous
  fluxes and probes), with the cell average where the linear value is not
  admissible. Viscous runs and the hybrid flux compute these gradients in
  every stage, and the particles read them; elsewhere they are computed only
  in the cells that hold particles.

Both evaluate W = [rho, u, p], so the temperature, species and derived fields
of later layers take the same path (#511).

**One cell per step.** Every stage of a step evaluates the polynomial of the
cell that held the particle at the start of the step, also where the stage
position has moved into a neighbor (by less than a cell, at CFL below 1).
Three things follow:

- Within a step the velocity is one smooth function of the position, so the
  integrator keeps its order. Switching polynomials at the faces a stage
  position crosses would make the right-hand side jump by the reconstruction's
  error within a step, and cost a Runge-Kutta scheme its order there.
- A polynomial fitted on a stencil of several cells is as accurate a little
  outside its cell as inside: the pathlines keep the scheme's order in space
  (measured by the tests: fourth order with TENO of `order = 4`, second with
  MUSCL).
- The start cell is always owned (migration runs after each step), so no
  stage reads a halo cell, which has no polynomial on this rank: trajectories
  are bitwise independent of the rank count, and no stage walks, so the
  rotation of vectors across rotational periodic pairs never enters a stage.

The cell changes at the end of a step, when the particle is relocated; the
jump between neighboring polynomials is the reconstruction's error, of the
scheme's order in space.

## Time integration within the step graph

On the step path, per stage: the offsets from the start cells (one kernel),
gradients of the marked cells where the stage computes none (one kernel over
the owned cells), the linear values, `point_values`, the velocity (one kernel
each). After the step, `Particles::relocate` walks each
particle to its new cell, applies reflections and removals, and writes the
position in the new cell's frame. All are plain kernels over fixed sizes,
captured in the step graph (`record_step`) and checked by `StepGraphGuard` in
the tests: no fence, allocation or host copy.

With splitting of the chemistry (Strang), the particles move in the transport
step only, which is the integrator's step; SIMPLER splitting is refused for now.

## MPI migration

After relocation, a particle whose cell is a halo cell belongs to the halo
cell's owner. In this layer the migration is staged through the host: the
emigrants are compacted on the device (a prefix sum), copied to the host, sent
with their id, the global id of their cell and the bits of their position to
the owners (`comm::alltoallv`), and inserted in free slots there. Positions
travel bit for bit, and cells by global id, so a particle continues exactly as
on one rank.

Because it reads counts on the host, migration cannot be captured: distributed
runs with particles take their steps outside the step graph
(`device_steps_unsupported`). The graphable design, for the next layer:

- one send and one receive buffer per neighbor rank, of a fixed capacity, with
  the count in the first word, packed on the device;
- the exchange as NCCL send/receive of the full fixed-size buffers on the step
  stream (MPI as the fallback, bit for bit), like `HaloExchange`;
- insertion into free slots on the device by the same prefix sum;
- an overflow flag in the step's device reduction, which stops the run with an
  error naming `capacity`.

## Determinism

Each particle's update reads only the flow and its own state, so its result
does not depend on the slot it occupies, on the other particles or on the
order of kernels. Its stages read the polynomial of its start cell, which is
owned, and the flow is bitwise independent of the rank count, so trajectories
are too (tested on 2 and 3 ranks). Counters of removed particles are integer
atomics.

## Sorting by cell (#540)

Particles enter the free slots wherever they are and then move through the
mesh, so after a while consecutive slots hold particles of unrelated cells:
the stage kernels gather the cell data, polynomials and TENO tables of
scattered cells, deposition groups its slots by cell from scratch, and the
empty slots are spread among the live ones. At setup, and every
`[particles] sort_interval` steps (default 10; 0 never) after relocation,
migration and injection,
`Particles::sort` moves the live particles into the first slots ordered by
local cell, and within a cell by id. Local cells follow the rank's locality
numbering (#478: Hilbert curve or structured blocks), so the particle order
inherits it, and particles of neighboring cells share cache lines of cell
data.

`particles::CellSort` is a counting sort: integer atomic counts per cell, an
exclusive scan of the counts into each cell's range of new slots, a scatter of
the slots into their cells' ranges by atomic decrements, and then a sort of
each cell's range by id (insertion below 17 slots, heapsort above). The
scatter's order within a cell depends on the schedule; the sort by id removes
that, so the permutation is a function of the cells and ids alone, and the
same on every backend and thread count. Each array a slot carries from one
step to the next (`x`, `aux`, `props`, `id`, `cell`, the injected particles'
`at_gas` flags, and the crossings' start positions and ids) is then gathered
into one scratch buffer, of the widest array's bytes per slot, and copied
back, so the Views keep their allocations and the step graph's pointers stay
valid; empty slots get `EMPTY` ids and zeros. Arrays a step rewrites before
reading (stage scratch, `step_start`, deposition values, droplet work memory)
are left alone. Every kernel has a size fixed at setup and nothing is read
back to the host, so the sort runs inside the step graph under a conditional
node set from the device step counter, and in the host's step through
`Particles::sort_due`.

Results are bitwise the same with and without sorting, on any rank count and
with step graphs or without (`ParticleSortTest`), because nothing depends on
the slot order: each particle's update reads only its own slot and the flow,
deposition and probe sums are exact, and output sorts by id (snapshot rows
come in slot order, as they come in rank order). The sort costs about two
passes over the particle arrays.

**Measured (CPU, 2 threads, 2D build, 40 steps).** Particles released at once
at random positions over the whole domain, the case that scatters slots most;
milliseconds per step of time stepping, less the same run without particles:

| Case | never | every step | every 20 steps |
|---|---|---|---|
| 1e6 tracers, 512^2 cells, TENO4, RK4 | 1,340-1,560 | 610-730 | 980-1,230 |
| 5e5 two-way solid spheres, 256^2 cells, deposition width | 908 | 781 | 857 |

Sorting every step costs nothing measurable: the particles' share of the step
falls by 2.2x for tracers, whose polynomial evaluations gather cell data, and
by 14% for solid spheres, whose drag and deposition are arithmetic. With an
interval the gain comes after the first sort (step 20 of 40 above, which halves
it); in the tracer case the particles crossed under a tenth of a cell per
step, so order barely decayed between sorts. The default of 10 sorts early
and costs little where particles move a cell per step; the step graph then
holds the sort's dozen or so small kernels once per 10 steps.

## Injection (#759)

`Injectors` (`particle_injection.h`) emits, after every step, the parcels each
injector owes for the part of the step between its `start` and `end`, carrying
the fraction of a parcel left over. Four kernels, all of fixed size, so the
step graph captures them: one thread counts each injector's parcels from the
device's step time and advances the injected counts and the next id (a step
the time step control rejects advances no time, so it injects nothing); a
prefix sum lists the parcels whose element this rank owns; another lists the
free slots; the *k*-th local parcel takes the *k*-th free slot. Overflow
counts on the device and the host checks it at check intervals and the end.

An injector with `count` owes its count less what it has injected once the
step reaches its `start`, and nothing otherwise: the same counting kernel, so
a burst is drawn from the same keys as a rate's parcels and needs no other
state. The run's start calls the injection once at its own time, after the
particles that start at the gas velocity take it, so a burst at `start = 0`
is there before the first step without its velocities being overwritten; a
rate owes nothing over that empty interval. Restart files carry the injected
count, so the burst is not repeated. Particles given neither a velocity nor (with heat transfer) a temperature
take the gas's: injection flags their slots, and right after it the
solver brings the cell states up to date (halo, not the boundary states,
which would advance the incoming waves) and samples the gas at every
particle as `start_from_gas` does, for the flagged ones; on the step path,
capturable. A `mass` sets the count at setup,
rounded to the nearest parcel of the distribution's mean mass, as `mass_flow`
sets a rate.

Each parcel draws everything (its element, the point in it, the cone, the
diameter) from a counter-based generator: SplitMix64 of (seed, injector,
the parcel's count within the injector, draw number). The count makes the step
implicit, so parcels do not depend on where steps fall, only on when they
enter; no generator state exists to save, distribute or advance. Every rank
holds the global CDF of each injector's elements (zone faces by area, cells by
volume times the region's fraction), sorted by global cell id and face
centroid so it is the same on any partition; every rank draws every parcel's
element and only the owner places it. An injector weighted by mass flux
rewrites its part of the CDF before each injection: one kernel puts each
face's $\max(0, \rho\mathbf{u}\cdot\mathbf{n}_{in}) A$ from its cell's
conservative state, on the rank owning the face and 0 on the others, an
`allreduce_device` sums them (NCCL on the step stream, MPI as the fallback;
exact, since each entry has one nonzero term), and one thread per injector
sums them in entry order, the same on every rank. All of it is capturable, so
the weights follow the flow at every step of a graphed run. Points use `locate_points`. Within an
element a parcel is uniform in a simplex (a face is a fan of triangles, a cell
of tetrahedra) chosen by volume; an analytic region rejects points outside its
signed distance. A curved face (`curved::Geometry`) is placed on the curve
itself: setup fits a Chebyshev interpolant to the face's map from its
reference box, doubling the degree from 4 until it reproduces the map to
round-off between its nodes (at most 64 in 2D, 32 in 3D), and weighs the face
by the interpolant's area; on the device a parcel draws reference
coordinates uniformly and keeps them with probability of the area element
over a bound of it (rejection, so uniform in the true area), and its
direction along the normal is the interpolant's normal there. The device
never evaluates the curve's own description (closed-form projections,
closest-point iterations, Gmsh nodes), only these coefficients. A cell's tries succeed at the rate of its fraction, so the
mean cost per particle is the cut cells' volume over the region's, bounded; a
particle whose 1024 tries all miss (cells the region barely touches) takes a
point of the cell in the region found at setup, and cells where none of many
points is drop out.

Size distributions are tabulated on 4096 cells in ln d between their clip
bounds and inverted by the cumulative trapezoid, linear in ln d within a cell;
by mass they weigh the PDF by d^-3. Their moments come from the same table, so
`mass_flow` sets the rate from the mean mass the sampler gives.

Restart files carry `PARTICLE_D`, `PARTICLE_W`, `PARTICLE_NEXT_ID` and per
injector `PARTICLE_INJECTOR_<name>` (count, carry): a restarted run continues
the injection bit for bit.

## Per-particle quantities (#756)

A quantity is a value each particle follows along its path. Two families,
stored differently:

- **Integrals and windings** are values of the particle block, after the
  position: `width = N_DIM + n_integrated`. Their right-hand side is written by
  the same kernel that writes dx/dt (`particle_rhs`), from the same stage state:
  the stage position, the gas W at it, and the stage values of the earlier
  quantities. Every integrator therefore integrates them with its own stage
  weights, at its order, and a rejected step restores them with the positions.
  A winding is the integral of d(theta)/dt = a . (r x v) / |r_perp|^2 / (2 pi)
  about the axis a through the point, so it is unwrapped by construction.
- **Extrema and first times** are outside the block (`aux`), since an
  integrator cannot combine them linearly. They are updated in the same kernel
  at the first stage of each step (c = 0 for every integrator), whose state is
  the accepted solution at the step's start. Stage states of later stages are
  not on the trajectory to the integrator's order, so sampling them would mix
  lower-order points into a maximum. A rejected step's retry samples the same
  start again, which leaves extrema and first times unchanged.

Expressions are kexpr programs over a fixed variable list: x, t, the gas
W = [rho, u, p] and T = p / (rho R) (single gas), the particle velocity, every
quantity (later ones are placeholders the compiler rejects), and `in(name)` of
the regions read, rewritten to variables before compilation. A region is a
`RegionView` of primitives (its signed distance on the device), at most 4 of
them, held by value in the functor; `in()` is the region's indicator, smooth
across its `edge`. A sharp indicator jumps within a stage, so its integral is
exact only to the crossing's step; locating the crossing within the stage
(root finding on the signed distance along the stage's path) is left for when
a case needs residence times to better than a step.

Quantities travel with their particle in migration (as raw bits, like the
position) and restart files carry each as `PARTICLE_Q_<name>`, so a restarted
run continues them bit for bit; a quantity added on restart starts afresh.
Names are uppercase field names, like the Eulerian fields; a restart file
from before that holds `PARTICLE_Q_<name>` as given, which is matched
without regard to case.

## Solid particles (#757)

Solid particles add their velocity to the block, after the position, and with
heat transfer their temperature: `width = 2 N_DIM + heated + n_integrated`.
The same `particle_rhs` kernel writes dx/dt = v and dv/dt = (u - v) / tau + a
from the stage's gas state at the particle (`particles::Solid`,
`particle_forces.h`), so drag and the forces are integrated at the
integrator's order with the flow, and each stage's drag reads that stage's gas
and velocity. tau = m d^2 / (18 mu f) with m = rho_p (+ rho / 2 with added
mass), the viscosity at the particle's temperature and the drag correlation f.
The force per volume is rho_p g, then -rho g (buoyancy) or -grad p, then
(rho g - grad p) / 2 for added mass, then Saffman lift, all divided by m.
Pressure and velocity gradients are those of the polynomial the particle reads
W from, at its position: `point_gradients` differentiates the central polynomial
it has just evaluated (no other pass, field or fit), and the linear fit gives
its gradient, the stage's LSQ gradient. The gas evaluation writes them per
particle only when a force reads them.

**History force.** The Basset force is a convolution of the slip over the
path. Its kernel 1 / sqrt(t) is a sum of 29 exponentials (trapezoidal rule on
its integral representation, two rates per decade from 1e-7 to 1e7 / t_ref,
t_ref the particle's Stokes time at its first step), so the history is 29
vectors z_k per particle, kept in `aux` after the quantities' columns with
the slip and time of the last step start and t_ref. Three choices shape it:

- *Advanced once per step, not integrated by the stages.* As stage
  components the z_k would put 29 N_DIM values into every stage buffer of
  every integrator, and their fast rates (lambda dt up to 1e7) would need the
  exponential path. Instead the slip is linear in time over a step, so the
  first stage of the next step advances every z_k exactly from the slips at
  the two step starts. That stage writes aux, like the extrema: a retried
  step starts at the same time and advances nothing (the time it last
  advanced to is kept), so rejection needs no restore.
- *The pre-step history by its mean over the step.* Each stage sees
  sum a_k phi1(lambda_k dt) z_k, a constant the integrators put into v
  exactly. The value at the stage time would sample e^{-lambda_k tau_s}, of
  order-one error for lambda_k dt >> 1, and is unbounded at an impulsive
  start's first stage.
- *The step's own slip change by the stage's slip*, sum a_k phi1(lambda_k
  tau_s) (w - w_0): no derivative of the gas velocity along the path (which
  Du/Dt ~ g - grad p / rho would get wrong in viscous flow, by a force
  growing with the memory's length), and the force stays explicit with a gain
  of (18 rho dt / (pi m tau c))^(1/2), small for particles in gas.

The cost is 58 exponentials per stage and 31 N_DIM + 2 values per particle,
only with the force. The history is a vector field carried by the particle:
migration moves it as bits with aux, restart files carry it
(`PARTICLE_HISTORY`), and across rotational periodic sides relocation walks
the N_DIM axes with the particle and turns the history by them. An injector
(#759) must clear the history of a reused slot (t_ref = 0 starts it anew).

**Drag.** Stokes and Schiller-Naumann are functions of Re_p.
Singh et al. (2022, Appendix C) also reads the slip Mach number, the Knudsen
number Kn = mu / (rho c d) sqrt(gamma pi / 2) and T_p / T. It is written in
Kn rather than M / Re so that it is finite at zero slip, and its
free-molecular term uses its Taylor series below s = 0.3, where the closed
form cancels catastrophically. Below Mach 1 there is no shock and the
post-shock state is the free stream; A_0 = 24 / delta_0^2.

**Heat transfer.** dT_p/dt = (T - T_p) / tau_T with tau_T = rho_p c_p d^2 /
(6 k Nu), Ranz-Marshall Nu and k = mu c_p / Pr of the gas. The temperature is
one more integrated component, so it shares the velocity's integration below.

**Exponential integration.** Particles of a micron in air have tau of
microseconds, far below an acoustic step. An explicit integrator is unstable
for dt / tau above about 2 to 2.8, and limiting dt by the particles would tie
the flow's step to its smallest particle. A particle with h = dt / tau > 1
(per particle and step, tau from the step's start) instead integrates its
relaxation exponentially. Its stage rates are

    dv = [(1 - e^-h)(v_eq0 - v0) + 2 (1 - phi1)(v_eq - v_eq0)] / dt
    dx = v_eq0 + phi1 (v0 - v_eq0) + (1 - 2 (1 - phi1) / h)(v_eq - v_eq0)

with phi1 = (1 - e^-h) / h, v0 and v_eq0 = u + tau a at the step's start and
v_eq = u + tau a of the stage (tau frozen at the start). For any integrator
with sum b_i = 1 and sum b_i c_i = 1/2, which every Runge-Kutta method of
order 2 and above satisfies, these integrate to the exact solution for v_eq
linear in time, so the scheme needs no stage weights from the integrators;
with the explicit rates below the threshold, the order is kept on both sides
(for FE, which has sum b_i c_i = 0, it is first order, as FE is). The
threshold 1 is where the explicit RK4 error overtakes the exponential one in
a decaying-forcing experiment (RK4 crossover near h = 0.9; SSPRK3 favors the
exponential everywhere). The old stiff limit (velocity set to v_eq) was first
order in tau / dt near the switch; at tau = 0.02, RK4 and h = 1.25 the
trajectory error drops from 9e-4 to 3e-6.

The step's start (v, u, a, tau, dt, and T_p, T, tau_T with heat transfer) is
stored per particle in `step_start` by the first stage (c = 0 for every
integrator), since later stages need it and dt itself: in a captured step the
step controller overwrites the device dt before relocation. dt is the host's
step, or inside a captured step the device scalar the step graph computes it
in (`step_dt_device`).

**Walls.** The face action table gains `STICK`, and a per-face pair of
restitution coefficients (`[[particles.walls]]` by zone). A sticking wall
removes a particle that crossed it and counts it in the third removal counter
(deposited). A rebound is located within the step: over the step the particle
is taken to move as dv/dt = (u - v) / tau + a with u, a, tau of the step's
start, for which position and velocity are closed form in phi functions of
z = b / tau. The time b before the step's end at which it reached the wall is
the root of the normal distance traveled, by a few fixed-point passes; the
particle's normal velocity is reversed times e_n and its tangential velocity
scaled by e_t at that time, and it relaxes on for b. That is exact for drag
in a uniform gas and for constant acceleration, so bounce timing is
independent of dt there. A particle with tau < dt follows the gas within the
step and is reflected at the step's end. Across rotational periodic faces u
and a rotate with the position and velocity (`Walker::cross` with three
vectors).

**Starting state.** Seeded particles start at the gas velocity (and with heat
transfer the gas temperature) at their seed unless `velocity` (`temperature`)
is given: before the first step the solver samples the gas at the particles
(`update_cell_W`, `Particles::start_from_gas`), once, on the host's step path
rather than in a captured step.

Restart files carry the velocities as `PARTICLE_V`, the temperatures as
`PARTICLE_T` and three removal counts (older files with two are read with zero
deposited).

## Two-way coupling (#758)

With `coupling = "two-way"` the gas receives, per particle and stage, the
opposite of the particle's momentum and energy change less gravity's work on
it, times `weight` (`Solid::exchange`):

    S_rhou = -w m (dv/dt - g),   S_rhoE = -w m (de/dt - g . v),   e = c_p T_p + |v|^2 / 2

from the very stage rates the integrator advances the particle with (explicit
or exponential). Every integrator updates gas and particles by the same linear
combinations of stage rates, so whatever the gas loses the particles gain, to
round-off, at every stage and step, rejected steps included.

**Energy state.** Integrating T_p and charging the gas m (c_p dT_p/dt + v .
dv/dt) would conserve energy only to the integrator's order: the particle's
kinetic energy |v|^2 / 2 is quadratic in the integrated v, and no linear
combination of stages reproduces it exactly. With heat transfer, two-way
coupled particles therefore integrate e = c_p T_p + |v|^2 / 2 in place of T_p,
with rate c_p dT_p/dt + v . dv/dt, and read T_p = (e - |v|^2 / 2) / c_p. The
truncation error of the kinetic energy then shows in T_p (of order
(dv)^2 / c_p, far below the temperature changes of heat transfer) instead of in
the total. Without heat transfer there is nowhere to put it, and the kinetic
energy is conserved to the integrator's order. One-way runs keep T_p, whose
exponential integration is exact for linear forcing. Restart files carry e as
`PARTICLE_E` beside `PARTICLE_T`, so restarts are bitwise.

**Deposition** (`particles::Deposition`) runs after the particle rates of a
stage, before the rates are divided into the gas's. Four plain kernels:

- per slot, an atomic count of the particles in its cell;
- per cell, the start of its slots (a prefix sum of the counts);
- per slot, its place among its cell's slots (an atomic increment, so in any
  order);
- per owned cell, each term summed over its slots exactly in integer limbs and
  rounded once (`exact_sums.h`).

Each cell's sum is thus the exact sum rounded to the nearest double, whatever
the slot order, which differs between rank counts and migrations: no sort, no
global reduction, nothing on the host. The start cell is always owned, so
deposits never land in a halo.

**Width.** A source in one cell is a point source of the mesh's size: refining
concentrates it, and coupled results do not converge. Following Capecelatro and
Desjardins (2013), the deposit is spread by diffusion: width^2 / 2 of unit
diffusivity is a Gaussian of standard deviation `width` in the continuum limit,
whatever the cells. It is integrated by explicit steps of the face-flux
Laplacian q_c += dtau sum_f (A_f / d_f)(s_n - s_c), s = q / V, d_f the
distance between the centroids along the face normal, with dtau at most half
the inverse of the largest sum_f A_f / (d_f V) (positive weights). A face moves
exactly the opposite amount out of each of its cells (`a - b == -(b - a)` in
floating point, and the weight is computed by the same expression on both
sides), so the sums are conserved to round-off; walls and other boundaries
have no flux. Each cell adds its faces in the order of its neighbors' global
ids, and halo values come from their owners (`HaloExchange`) before each step,
so the spread is bitwise independent of the rank count. On one rank the halo
exchange is a no-op and the steps are plain kernels, captured in the step
graph.

**First moments.** Spreading from the cell centers forgets where in its cell a
particle is: an error of half a cell in the kernel's center, first order in h.
With a width, the cells also sum each value's first moment about their
centers, m = sum q (x_p - x_c) (N_DIM more fixed-point columns per value), and
before spreading move each sum by minus the divergence of the moment density
mu = m / V, face averaged, in flux form: q_c -= sum_f (mu_c + mu_n) / 2 . n_f
A_f. That gives the deposit the particles' first moments, and the spread
converges at second order: the volume fraction of one particle against the
Gaussian (sigma = 0.08) has L1 errors 5.3e-2, 2.3e-2 and 4.3e-3 on 16, 32 and
64 cells per side (orders 1.2 and 2.4, the first at sigma / h = 1.3), where
the cell-center deposit gave 1.0e-1, 1.6e-1 and 6.6e-2, depending on where
the particle sat in its cell. Across rotational periodic faces the
neighbor's mu turns into the cell's frame as in `Walker::cross`. With width 0
neither moments nor spreading run.

**Second moments** (#1478). First moments alone leave a particle at offset d
from its cell's center with covariance -d d^T before the spread, so the spread
kernel's is sigma^2 I - d d^T: an O(h^2) error whose constant depends on the
offset (8 h^2 at a cell's center to 37 h^2 near a corner, sigma = 0.08), so a
study at a fixed position converges unevenly (#1457). The cells also sum the
second moments M = sum q (x_p - x_c)(x_p - x_c)^T (N_DIM (N_DIM + 1) / 2 more
columns per value), and add -div Pi / 2 to mu before the move above, Pi = M /
V and the divergence the same face average, so the move is q - div mu + div div
Pi / 2: the next term of the Taylor series of a point source about the cell
center, and a discrete Hessian built from the divergence the first moments
already use, so it needs no new mesh data and works on any mesh. On a uniform
Cartesian mesh the pre-spread deposit then has the particle's integral, first
and second moments exactly, and since the face-flux Laplacian adds exactly 2
per unit time per direction to the second moment there, the spread has
covariance sigma^2 I wherever the particle sits; elsewhere the correction is
consistent and the offset dependence drops to higher order. Pi turns as Q Pi
Q^T across rotational periodic faces. It costs one more cell kernel and halo
exchange per deposit; the exact sums need no buffers per column.

**Cost.** Per stage, two kernels over the slots, a prefix sum over the cells and one kernel over the owned cells, then
with a width two moment passes and about width^2 a_max steps (2 N_DIM width^2 / h^2 on a Cartesian mesh), each a kernel over
the owned cells and (distributed) a halo exchange. A width of two cells is
16 steps in 2D and 24 in 3D.

**Ledger.** The deposited sources enter the conservation ledger as sources, so
`[output] health` still closes the gas's totals.

**Dispersed-phase fields** (`Particles::fields`) deposit, at output, the
particles' volume, number and momentum (`w V_p`, `w`, `w m v`), and with
two-way coupling their sources at the written state from the rates of a step
of zero length (the explicit rates, which need no step start). Statistics of
these fields, and their place in probes and monitors, come with the field
registry work of #502.

**Validity.** `mallard check` reports particles above a tenth of their cell's
size and volume fractions above 1% at the initial state; the run-health checks
during the run are left for later.

## Volume-filtered gas (#1460)

`volume_filtered = true` takes the particles' volume from the gas: the gas
equations become those of `alpha U` with fluxes `alpha F`, a momentum source
`p grad(alpha)` and the energy source `-p d(alpha)/dt` (Shallcross, Fox &
Capecelatro 2020), `alpha = 1 - phi` from the particles' volumes deposited at
each stage's positions (`volume_filter.h`, `Particles::deposit_gas_fraction`).

**The gas's own state.** The solver keeps the intrinsic U, not alpha U, and
turns the rates of alpha U into those of U: d U/dt = (R - (U + p e_E)
d(alpha)/dt) / alpha. Every reader of the conservatives (output, boundary
conditions, initialization, restarts, probes, health) then sees the gas, and
the reconstruction and Riemann solvers are untouched: alpha enters only as a
factor on the face fluxes after they are computed, and in the cell rates.
Storing alpha U would make every one of those readers divide by an alpha that
changes with the particles. The cost is that sum alpha rho V is kept to the
integrator's accuracy, not to round-off (the ledger leaves the gas unchecked).

**Well balanced.** The source is `p_c sum_f alpha_f n_f A_f`, the faces' gas
fractions times the area vectors the fluxes use, with `alpha_f` the mean of
the face's cells. A uniform pressure's fluxes `alpha_f p n_f A_f` cancel it
to round-off, so a gas at rest stays at rest in any particle field; a
reconstructed gradient of alpha would leave a force of the order of its
truncation error. On a boundary `alpha_f` is the cell's: its pressure flux and
the source cancel there too.

**The rate of alpha** is the deposit's own: `Deposition::deposit` with the
stage's position rates differentiates the cell sums and their moments (the
volumes are constant, the first moment changes by `V_p v`, the second by
`V_p (v_a d_b + d_a v_b)`), and the moment corrections and spreading are
linear, so the result is d(alpha)/dt of the deposit exactly while particles
stay in their cells. It needs the stage rates, so it is added after
`Particles::velocity`, with the coupling sources.

**Changing cells.** A particle's deposit from its new cell's moments differs
from that from its old cell's by the deposit's truncation error, so alpha
jumps when particles relocate, and when they are injected or leave. Without a
correction the gas mass moved by 2e-4 of itself in 40 steps of the moving
particles test (12 cells per side, width 1.4 cells). `hold_gas_fraction`
before the step's relocation and `keep_gas` after its injection deposit
alpha before and after, and scale U by their ratio: alpha U is unchanged
(6e-7). Two more deposits per step, capturable. With `deposition_width = 0`
the deposit has no moments, its rate is zero and alpha is not smooth on the
mesh, which the option refuses.

**Pressure-gradient force.** The particles need `-V_p grad p` for the pair to
conserve momentum (the gas feels `-alpha grad p`), so the option turns it on,
and `Solid::exchange` leaves its reaction and work out of the coupling
sources: the gas exerts that force through alpha.

**Not yet.** Collisions (#1463), droplets (their volume changes as they
evaporate), mixtures (solid particles need a single gas) and axisymmetric
runs (two-way coupling is refused there).

## Drag and heat transfer among neighbors (#1461)

`drag = "tenneti"`, `"gidaspow"`, `"khalloufi_capecelatro"` and `nusselt =
"gunn"` read the particles' volume fraction around each one. Choices:

- **Which phi.** The gas fraction deposit of the volume-filtered gas,
  `Particles::deposit_gas_fraction`, read at the particle's cell: one
  deposit, already exchanged across ranks and graph-capturable, shared with
  `volume_filtered` when both are on (`Particles::reads_gas_fraction`). The
  laws do not need the filtered gas, so either works without the other.
- **Per particle, as the diameter.** `Solid::solid_fraction` is set on the
  kernel's copy of the `Solid`, as `diameter` is, so `response()` and
  `motion()` keep their signatures and the off path is untouched.
- **One basis.** Each correlation is converted to `f`, the drag over Stokes
  drag at the intrinsic slip, without the mean pressure gradient's force
  (the `"pressure_gradient"` force carries that): Tenneti et al.'s total
  force on a superficial basis becomes `(1 - phi)^2 F`, Khalloufi and
  Capecelatro's superficial factor `(1 + 2 phi) / (1 - phi)`, Gidaspow's
  exchange coefficient `beta d^2 / (18 mu phi)`.
- **Exact dilute limits.** Each reduces to its isolated law at phi = 0 bit for
  bit, so a particle leaving the suspension does not see its drag jump.
- **Capped phi.** Without four-way coupling nothing keeps particles apart, and
  a cell can deposit more than it holds; the laws read at most random close
  packing, 0.64, where they would otherwise grow without bound.

## Collisions: the granular stress (#1463)

`coupling = "four-way"` adds the MP-PIC granular stress (Snider 2001).
Choices:

- **A stress on the mesh, not soft-sphere DEM.** DEM resolves each contact:
  it needs a device neighbor search (cell lists rebuilt every step, with
  their own halo of particles across ranks) and a step below the contact
  time, orders of magnitude below the gas's for stiff particles, and a parcel
  of many particles has no contact geometry. The stress reuses the volume
  deposit of `volume_filtered` and the dense laws
  (`Particles::reads_gas_fraction`): per stage one Green-Gauss gradient over
  the owned cells and a read per particle, capturable and bitwise across
  ranks with no further exchange. It answers the issue's acceptance (a bed
  stops at the model's close packing) at the cells' scale; DEM stays open
  for particle-scale contact.
- **A force like gravity.** `Solid::granular` is set per particle on the
  kernel's copy, as `solid_fraction` is, and added to the forces of
  `motion()`, so the exponential integration of stiff particles and the wall
  rebound see it. `exchange()` leaves it out of the gas's source, as it
  leaves out gravity's.
- **Behind a flag.** `Solid::four_way` gates both additions: an off run
  adds no zero (whose sign could flip a `-0.0`), so it is bitwise unchanged.
- **Conservative.** The face stresses telescope, and their harmonic mean
  vanishes beside a cell without particles, so with a deposit in each
  particle's own cell the particles' momentum is kept to round-off (the
  arithmetic mean loses the edge faces' share to the empty cells).
- **Explicit, with a limiter.** Snider's stress is implicit in the particle
  volume fraction, which would need a solve across particles. Explicit, the
  stress near close packing outruns any gas step; each cell's force is capped
  so that a step moves a particle at most a quarter of its cell
  (`GRANULAR_STEP`), which in tests only acts on overshoots past close packing.

## Evaporating droplets (#760)

`particles::Droplet` (`particle_evaporation.h`) is a solid particle
(`Solid::motion`, the drag and forces at a per-droplet diameter) of a
`Liquid` in the gas `Mixture`. Three decisions shape it.

**Conserved block values.** After the position a droplet's block holds its
momentum `P = M v`, energy `E = M (c_l (T_p - T_b) + |v|^2 / 2)` and mass
`M`, not `v`, `T_p` and `d`. The gas receives the opposite of their stage
rates, so the gas and the droplets conserve mass, momentum and energy to
round-off whatever the integrator, as for solid particles; with `v` and `T_p`
in the block, the products `M v` and `M e` would be conserved only to the
integrator's order once `M` changes. Rebounds and periodic rotations act on
`P` directly (rotated as a vector; converted to `v` only for a rebound), so
relocation adds no rounding to it.

**One energy reference.** The liquid's enthalpy is
`h_l(T) = h_v(T_b) - L_b + c_l (T - T_b)` from the mechanism's vapor enthalpy
(formation included), so the latent heat at any temperature is
`h_v(T) - h_l(T)` (Kirchhoff) and the gas, whose `rho E` carries formation
enthalpies, and the liquid share one reference: the gas receives
`-(dE + dM h_l(T_b))` and its vapor `-dM`. The input refuses a liquid whose
Kirchhoff latent heat vanishes below the critical temperature.

**Stiff temperature, finite mass.** The droplet temperature relaxes to its
wet-bulb value on the heat-up time `rho_l c_l d^2 / (6 k Nu)`, far below the
gas step for small droplets. The first stage linearizes `dT/dt` by a backward
difference of the heating at `T_p` and stores the equilibrium and relaxation
time (`T_EQ`, `TAU_T`); stages integrate it exponentially above
`EXPONENTIAL_ABOVE`, as the velocity is. The evaporation rate is capped at
the step's starting mass over `dt`; a capped droplet stops heating and
evaporates within the step at its temperature, which keeps a vanishing
droplet's temperature bounded. Below `minimum_mass` (from `minimum_diameter`)
a droplet's rates are zero, and `remove_evaporated`, after the step and
before relocation (in `take_step` and in the recorded step graph), deposits
its remains through the coupling's `Deposition` and empties its slot
(`n_removed(3)`).

The gas film uses the mechanism's tables on the device: `ThermoTable` for
`R`, `c_p` and `h_v`, `TransportTable::properties` for `mu`, `k` and the
vapor's mixture-averaged diffusivity, with `n_species` doubles of work memory
per slot (`work`). The composition at a droplet is its cell's average
(`cell_scalars`), the one per-cell composition the solver keeps; reconstructing
species to the droplet's position would need their gradients at every stage.
The vapor source is the deposition's mass column, so deposition carries
`N_CONSERVATIVE` columns as before, and the ledger leaves the gas totals
unchecked for two-way droplets.

The critical point bounds the model rather than describing it: the boiling
temperature `T_b(p)` from the saturation curve stops at `T_crit`, the transfer
is evaluated at `min(T_p, T_crit)`, and seeded temperatures must be below
`T_crit`. Real-fluid surface equilibrium, multicomponent liquids, internal
conduction and evaporation of droplets touching walls are left out.

## Secondary breakup (#761)

`particles::Breakup` (`particle_breakup.h`) breaks droplets up after the step,
at the start of `remove_evaporated`. Three decisions shape it.

**Whole breakup keeps the parcel; stripping sheds child parcels.** Breakup of
a parcel's droplets into children of radius `r_c` (TAB, Rayleigh-Taylor)
scales their `M`, `P` and `E` by `f = (r_c / r)^3` and the weight by `1 / f`,
so the parcel keeps its mass, momentum and energy to round-off. Kelvin-Helmholtz
stripping, which leaves the parent drop and makes a cloud of small ones, sheds
child parcels instead (Reitz's picture): the stripped fraction accumulates in
the parcel's state, without moving mass, until it reaches `shed_fraction` of
the mass when stripping began; `shed_children()` then lists the shedding slots
and the free slots by two scans (as injection does) and copies each parent's
row into a free slot with its values scaled to the child's droplets, the
parent keeping `1 - sigma` of its own. A parent whose child finds no slot is
left as it was and counted, and `check_capacity()` stops the run, so mass is
never held outside a parcel. Ids must not depend on ranks or slot order, and
restart files store them as doubles: a child is
`CHILD_ID + (parent << 16) + k` (`CHILD_ID = 2^52`, `k` its parent's count of
children, kept in its state), and children strip in place rather than shed,
which bounds the ids. The default capacity is `1 + 1 / shed_fraction` times
the seeded parcels. Children leave at their parent's velocity (no TAB or KH
normal velocity, which would change a parcel's momentum).

**Per-droplet state in the properties.** TAB's distortion and its rate, and
KH-RT's time of Rayleigh-Taylor growth, live in columns 2 and up of `props`
(`n_props = 2 + n_state()`), relocated and migrated with the weight and written
to restart files as `PARTICLE_BREAKUP`. TAB's child radius is drawn from
counter-based random numbers keyed by the seed, the id and the droplet's mass
bits, so the draw is the same on any rank count and in the step graph.

**Accepted steps only.** The gas, deceleration and step size come from the
last stage (`W_point`) and the step's starting slots (`U`, `V`, `TAU`, `DT`).
A step that the controller rejects is retried within the recorded graph, so
`remove_evaporated` takes the controller's device flag (`accepted_device()`)
and breaks nothing up after a rejected step; the host path calls it only
after the accepted retry.

**Flash breakup (#523)** is a second, independent part of `Breakup`: its
bubble radius takes the column after the model's state, it runs first in the
same kernel (the gas pressure from `W_point`), and a burst resets the
model's state and skips the model for that step, so either works alone and
both compose without a second pass over the slots.

## Particle probes (#756)

A probe samples on the host after a step it is due at: the gas at the
particles of the current state (the same path as the stage evaluation,
`Particles::sample`, after `update_cell_W`), then one kernel writes each
field's value per slot, NaN outside the probe's region. Counts, sums and sums
of squares are `ExactSums` (exact, rounded once), so the statistics are bitwise the
same on any rank count; minima and maxima are order independent. Steps decided
on the device stop at the probes' steps (`step_horizon`), so device steps stay
on for runs with probes. Staging the reductions in the step graph, as the gas
probes do, would let the device run past them; it matters once probes sample
every few steps of a large run.

## Restart files

Restart files carry the particles as named arrays (version 6), written by rank
0 sorted by id (every rank gathers them, since each lays out the header): `PARTICLE_ID`, `PARTICLE_CELL` (the global id of the cell
holding each particle), `PARTICLE_X` (positions, exact in double precision),
`PARTICLE_V` (velocities of solid particles), `PARTICLE_T` (their temperatures, with heat transfer), `PARTICLE_M`, `PARTICLE_P`
and `PARTICLE_E` (the block values of droplets, restored exactly), `PARTICLE_Q_<name>` (quantities), `PARTICLE_HISTORY` (the Basset history, 31 N_DIM + 2 values per particle)
and `PARTICLE_REMOVED` (the counts of particles that left the domain, that
were lost, that stuck to walls, and of droplets that evaporated; files with
the first two or three counts restart too). The device copies them into pinned host mirrors with the other restart
data (`Particles::stage_output`, capturable), so a restart staged by the step
graph holds the particles of its own step. On a restart each rank takes the
particles of the cells it owns, so the file restarts on any rank count, and a
restarted run continues bit for bit. A restart file without particles (one
written by a run without `[particles]`) seeds them from `[particles]`, which
adds tracers to a developed flow; `type = "remap"` also seeds them (relocating
a file's particles onto another mesh is #541).

## Output

Particle snapshots ride `[[write_data]]` (`particle_fields`), so every reason
a snapshot is written (interval, start, end, stop, checkpoint, trigger,
divergence) writes the particles too, through the writer's own async queue,
run record and restart resumption. `Particles::stage_snapshot` (capturable, in
the step graph's staged outputs) evaluates each slot's position and variables
on the device, with the slot's id or `EMPTY` outside the region, into pinned
mirrors; the writer then takes this rank's particles in slot order
(`Particles::snapshot`).

There is no gather: each rank writes its own particles with collective
parallel HDF5 at the offset of an exclusive scan of the ranks' counts, with an
`ID` array, and nothing sorts them. The order of the rows therefore depends on
the rank count and on migration history, while the set of (id, values) pairs
does not, bitwise; readers match particles by id. Sorting by id would need a
global sort (or a gather) at every snapshot for an order that readers and
ParaView do not need. A snapshot costs one kernel over the slots and a copy of
the live particles, so it scales with the particles per rank.

Each snapshot's particles are a file of their own, a non-temporal `PolyData`,
following the write-once series of the mesh (`docs/design/output_objects.md`):
a file is written once and never reopened, and the series file indexes the
files through virtual datasets. With mesh fields too, the default series file
is a VTKHDF 2.1 `PartitionedDataSetCollection` (`VTKHDF/mesh`,
`VTKHDF/particles`, an `Assembly` of soft links), each block a temporal
dataset of its own steps, which VTK reads from 9.5 (ParaView 6.0). Mesh-only
series keep the plain `UnstructuredGrid` index (VTKHDF 2.0, ParaView 5.12),
and particle-only series a plain temporal `PolyData` index:
`particles = "separate"` produces exactly the two plain series, so ParaView
5.12 remains supported by a key. The collection index is rewritten from the
two blocks' step lists, as the plain index is (`vtkhdf_series::write_collection`).

Crossings (`[[particles.crossings]]`) are events, not states, so they are
appended on the device during the step and written by the host after it.
`relocate` records them: before the walk, a kernel compares each particle's
position at the step's start (kept per slot with its id, after relocation and
migration) with its unrelocated end, which is continuous across periodic
faces, against each surface piece's carrier (regula falsi along the straight
path, then the clips); in the walk, a particle removed at a face of a recorded
zone is recorded with the point where its path meets the face's plane. A
second kernel evaluates the fields from the slot before migration can reuse
it. The host reads the count after every step (a step graph launch per step),
gathers the events to rank 0 and sorts them by entry, id and fraction of the
step, which makes the files rank-count independent. Events are few next to the
particles, so this gather does not contradict the snapshots' design.

Trajectories (`[[particles.trajectories]]`) are snapshots of a subset, staged
by the snapshots' kernel with a membership filter: a per-seed-id bit mask
built at initialization from a hash of the id (`fraction`) and the region at
the seed point. The mask is a function of the input alone, so restarts need no
per-particle state for it and the subset is rank-count independent; injected
particles (#759) will need their membership carried with them. Each output is
gathered to rank 0, sorted by id and appended to one CSV file per entry, which
suits the subsets the key exists for; whole clouds belong in snapshots. Time
schedules use the writers' `OutputClock`, and the step graph's horizon stops at
each output.

## Not in this layer

- **Graphable migration** (above): distributed runs with particles are not
  graphed yet.
- **Parallel particle restart I/O**: restart files still gather every particle on
  every rank into header arrays sorted by id, which suits thousands of particles,
  not millions; per-rank sections of the restart file need a restart format
  version. Snapshots do not gather.
- **Remapped restarts** (#541): `type = "remap"` seeds the particles from
  `[particles]` instead of relocating the file's.
- **Of #759:** injection from data (a file of particles, or another run's
  exits), moving injection regions, rates as expressions of time, arrays of
  injectors (#501), per-injector dispersion, and the case view's glyphs.
- **Shorter kernels**: kernels run over every slot; with the live particles
  first after a sort (#540) they could run over the live count instead, which
  needs that count on the device for the launch sizes of the step graph.
  Parcel splitting and merging (#291).
- **Particle fields in the registry** (#502) and Lagrangian statistics (#764).
- **Further models** (#757 follow-ups): thermophoresis of droplets, the
  compressible unsteady force and the history force at finite Re_p (#1462),
  the history force on droplets, splashing, drag and heat transfer of solid
  particles in mixtures,
  and validation against DNS of particle-laden flow.
- **Of #758:** statistics and probes of the dispersed-phase fields, and
  run-health warnings. Four-way coupling is the MP-PIC granular stress (#1463);
  soft-sphere collisions (DEM), with a device neighbor search, are left for
  when particle-scale contact matters.
- **Of #760:** multicomponent liquids, internal conduction, real-fluid
  (supercritical) droplets, the species composition reconstructed to the
  droplet's position, wall films, and a ledger term for the droplets.
- **Of #761:** normal velocities of children (in opposite pairs, to conserve momentum), grandchildren, breakup of
  wall films, and validation against measured spray penetration (#765).
- **Of #756:** probes through surfaces (fluxes of particles), histograms, the
  residence time per visit and visit counts, crossings located within a stage,
  and probes staged in the step graph.
