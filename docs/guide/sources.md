# Sources and sponges

Source terms add to the right-hand side per unit volume: gravity, body forces
that hold a mass flow, the forces of a rotating frame, expressions of position, time and the solution
(restricted to regions of space, or given as exact totals over them), and
sponge layers that damp the solution toward a reference state.

## `[source]`

```toml
[source]
gravity = [0.0, -9.81]          # adds rho g to momentum, rho u.g to energy
```

*Used in:*
[`heated_duct`](https://matthewbonanni.github.io/mallard/docs/examples/#heated-duct),
[`poiseuille_pipe`](https://matthewbonanni.github.io/mallard/docs/examples/#poiseuille-pipe),
[`channel_retau180`](https://matthewbonanni.github.io/mallard/docs/examples/#channel-retau180),
[`precursor_channel`](https://matthewbonanni.github.io/mallard/docs/examples/#precursor-channel),
[`ash_plume`](https://matthewbonanni.github.io/mallard/docs/examples/#ash-plume)
and [more](https://matthewbonanni.github.io/mallard/docs/examples/).

| Key | Default | Meaning |
|---|---|---|
| `gravity` | none | Gravitational acceleration vector |
| `mass_flow` | none | Hold the volume average of `rho u` at this vector with a uniform body force (periodic channels and pipes) |
| `rho`, `rhou`, `rhoE` | none | Mass, momentum (one expression per component) and energy sources everywhere: a shorthand for one `[[sources]]` entry without a region |

### Constant mass flow

```toml
# examples/channel_retau180: bulk density and velocity 1 along x
[source]
mass_flow = [1.0, 0.0, 0.0]
```

*Used in:*
[`channel_retau180`](https://matthewbonanni.github.io/mallard/docs/examples/#channel-retau180),
[`precursor_channel`](https://matthewbonanni.github.io/mallard/docs/examples/#precursor-channel),
[`channel_les`](https://matthewbonanni.github.io/mallard/docs/examples/#channel-les),
[`channel_wmles`](https://matthewbonanni.github.io/mallard/docs/examples/#channel-wmles).

A periodic channel has no inlet to fix its flow rate. `mass_flow` adds the
uniform body force that keeps the volume-averaged momentum at the given value,
correcting every stage so that a flow started at the target stays there to
rounding; the energy gains the force's work.

### Gravity

```toml
[source]
gravity = [0.0, -9.81]
```

*Used in:*
[`poiseuille_pipe`](https://matthewbonanni.github.io/mallard/docs/examples/#poiseuille-pipe),
[`ash_plume`](https://matthewbonanni.github.io/mallard/docs/examples/#ash-plume).

Pitfall: the scheme is not exactly well balanced. A hydrostatic atmosphere
carries spurious velocities of about 1e-4 of the sound speed on a 32 x 32
mesh, which vanish at second order under refinement; wall and symmetry ghost
states continue the hydrostatic pressure gradient. The `poiseuille_pipe`
example drives a pipe flow with `gravity` as a body force.

## Rotating frame

```toml
[frame]
angular_velocity = 100.0        # rad/s; 2D: about z, counterclockwise. 3D: a vector, [0.0, 0.0, 100.0]
origin = [0.0, 0.0]             # a point of the axis
```

*Used in:*
[`taylor_couette_rotating`](https://matthewbonanni.github.io/mallard/docs/examples/#taylor-couette-rotating).

Solves the flow in a frame that rotates at a constant angular velocity, as
seen by a rotor, an impeller or a swirler sector: the mesh is at rest in the
frame, and the velocity, momentum and total energy are relative to it. The
equations gain the Coriolis force `-2 rho Omega x u` and the centrifugal
force `rho a_c`, `a_c = -Omega x (Omega x r)`, whose work `rho u . a_c`
enters the energy ([theory](../theory/governing_equations.md#rotating-frame)).
Pressure, density, temperature and composition are the same in every frame.
With rotational periodicity about the frame's axis
([meshes](meshes.md#periodic-boundaries)), a sector of a rotor or swirler
runs without mesh motion.

| Key | Default | Meaning |
|---|---|---|
| `angular_velocity` | required | Angular velocity in rad/s: in 2D a number, the rotation about the z axis (counterclockwise for positive values); in 3D the vector `[wx, wy, wz]`, right-handed about its direction |
| `origin` | the origin | A point of the axis (2D: the center of rotation) |

Everything the input says about velocities is relative to the frame:

- **Initial state:** `[initialize]` gives the relative velocity. Gas at rest
  in the laboratory turns backward in the frame, `u = -Omega x r`.
- **Walls:** a wall without `u` is at rest in the frame (it turns with it).
  A wall at rest in the laboratory, such as a casing around a rotor, takes
  `frame = "absolute"` and no `u`: it moves at `u = -Omega x r` relative to
  the frame, which Mallard computes at each face.
  Walls and symmetry planes continue the centrifugal pressure gradient in
  their ghost states, as they do the hydrostatic one under gravity.
- **Laboratory velocities:** `frame = "absolute"` on a wall, an
  `inlet_state` (without `nscbc`) or a `farfield` gives its `u` in the
  laboratory frame, numbers or expressions alike; each face takes
  `u - Omega x r`. An axial inflow into a rotor, `u = [0, 0, 20]` in the
  laboratory, enters the frame with the swirl `-Omega x r`:

    ```toml
    [[boundaries]]
    name = "casing"
    type = "wall_adiabatic"
    frame = "absolute"            # at rest in the laboratory

    [[boundaries]]
    name = "inflow"
    type = "inlet_state"
    u = [0.0, 0.0, 20.0]          # laboratory velocity
    p = 101325.0
    T = 300.0
    frame = "absolute"
    ```

- **Inflow and outflow:** without `frame`, the velocity of `inlet_state`,
  `farfield` and `dirichlet` conditions is relative, and the stagnation state of
  `inlet_stagnation` is the relative one, `p0 = p + rho |u|^2 / 2` at low
  Mach numbers. The pressure of `outlet_pressure` is static and the same in
  every frame; an outlet spanning several radii sees the centrifugal pressure
  rise across it, so give its pressure as an expression of position (for a
  uniform density, `p = "p0 + 0.5 * rho0 * Omega^2 * (x^2 + y^2)"`).
- **Particles:** positions and velocities are relative to the frame too
  (`velocity` of `[particles]` and of injectors). Solid particles and
  droplets feel the Coriolis acceleration `-2 Omega x v` (with their added
  mass) and the centrifugal one, which acts on them as gravity does,
  buoyancy and added mass included; with two-way coupling the gas receives
  neither, as it does not receive gravity. Tracers follow the relative gas
  velocity.
- **Output:** `U`, `MACH`, `P0` and the other velocity fields are relative.
  The derived fields `U_ABS_X`, `U_ABS_Y` (and `U_ABS_Z` in 3D) are the
  absolute velocity `U + Omega x r`, and `ROTHALPY` the rothalpy below
  ([derived fields](output.md#derived-fields); `mallard post derive` writes
  them afterwards too).

In steady inviscid adiabatic flow the rothalpy
`h + |u|^2 / 2 - |Omega x r|^2 / 2` (output field `ROTHALPY`) is constant
along the relative streamlines, the quantity a rotor conserves in place of
the total enthalpy.

The circular Couette flow of the `taylor_couette_rotating` example, solved in
the frame of the inner cylinder and in the laboratory frame, reaches the
exact profile `u_theta = A r + B / r` in both:

![Circular Couette flow between a turning inner and a resting outer cylinder: the azimuthal velocity in the laboratory frame from a run in the frame of the inner cylinder and from one in the laboratory frame against the exact profile, and both errors](../images/guide/rotating_frame_couette-light.svg#gh-light-mode-only)
![Circular Couette flow between a turning inner and a resting outer cylinder: the azimuthal velocity in the laboratory frame from a run in the frame of the inner cylinder and from one in the laboratory frame against the exact profile, and both errors](../images/guide/rotating_frame_couette-dark.svg#gh-dark-mode-only)

Pitfalls:

- The sources are explicit. The Coriolis force rotates the velocity by
  `2 |Omega| dt` per step; Mallard does not limit the time step for it, so
  check that `2 |Omega| dt` stays well below 1 (it does whenever the
  frame's speed `|Omega x r|` is below the sound speed and the acoustic CFL
  limits the step).
- Gas of uniform density at rest in the frame stays at rest to round-off with
  TENO on quadrilaterals and hexahedra between walls and symmetry planes; on
  other cells and with MUSCL the equilibrium holds to the truncation error.
  Where the density varies over a cell, TENO integrates the centrifugal force
  and its work over the cell's polynomial, to the reconstruction's order;
  MUSCL, gas mixtures and cells TENO finds troubled take the centroid's
  value, which is second order
  ([theory](../theory/boundaries_sources.md#rotating-frame)).
- Not available in axisymmetric runs. With rotational
  periodicity, the periodic rotation must be about the frame's axis: the
  setup checks that every rotational `[[periodic]]` pair turns about it
  (parallel axes, and the frame's origin on the pair's axis).

## `[[sources]]`

Any number of sources, each with its own expressions, optional region and
time dependence; they add up. Expressions are compiled once and evaluated on
the GPU: those of position alone once, those of `t` or of the solution at
every Runge–Kutta stage, at little cost (the step remains one CUDA graph).

```toml
[[sources]]
name = "heater"
rhoE = "1e6 * exp(-((t - 1e-3) / 2e-4)^2)"     # W/m^3
region = {type = "cylinder", center = [0, 0, 0], axis = [0, 0, 1], radius = 0.01, length = 0.05}
```

| Key | Default | Meaning |
|---|---|---|
| `name` | `sources[i]` | Name in the terminal output |
| `region` | everywhere | Where the source acts (below), or the name of a region in `[regions]`; values are multiplied by each cell's volume fraction |
| `total` | `false` | Values are integrated rates over the region (kg/s, N, W) instead of densities; they may depend on `t` and `copy` only |
| `rho`, `rhou`, `rhoE` | none | Mass, momentum (one per component) and energy sources: numbers, quantities with units (`"5 MW/m^3"`; with `total`, `"50 W"`) or expressions in SI units |
| `rhoY` | none | Mixtures: species sources by name, `{H2 = "1e-3"}`; they also add to the mass |

Expressions read `x`, `y`, `z`, `t`, the local state `rho`, `u_x`, `u_y`,
`u_z`, `p`, `T` (and `Y_<species>`, `X_<species>` in mixtures), and domain
averages `mean_rho`, `mean_rhou_x` (`_y`, `_z`), `mean_rhoE`, `mean_ke`, and
`copy`, the index of a copy of a region with
[`repeat`](geometry.md#arrays-of-copies). Regions may
[move](geometry.md#moving-regions), with centers, sizes and transforms of `t`,
or follow the solution, such as `{type = "where", condition = "T > 1500"}`
([Regions defined by the solution](geometry.md#regions-defined-by-the-solution)).
Region lengths take units too (`radius = "5 mm"`). Write
`SOURCE_RHOE` (and `SOURCE_RHO`, `SOURCE_RHOU_X`, ...) to see where sources
act.

### Regions

A region is a primitive — sphere, cylinder (solid or annular), cone, box (2D:
rectangle), torus, half-space, polygon (2D), any implicit `f(x, y, z) < 0` — or a union, intersection
or difference of regions, each scaled, rotated and translated. Regions need not
follow the mesh: each cell gets its volume fraction, so a coarse mesh sees the
right amount of the region instead of a staircase of whole cells. `edge` (on the
outermost region) smooths the boundary over a band of that width, so that a
source switches on gradually and excites fewer grid-scale waves.

```toml
# A disk with a rotated slot cut out of it
region.type = "difference"
region.a = {type = "disk", center = [0.5, 0.5], radius = 0.38}
region.b = {type = "rectangle", center = [0.5, 0.5], size = [0.5, 0.16], rotate = 45, pivot = [0.5, 0.5]}
```

![Volume fractions of a difference, a union, an intersection and a smooth-edged disk](../images/guide/region-booleans-light.svg#gh-light-mode-only)
![Volume fractions of a difference, a union, an intersection and a smooth-edged disk](../images/guide/region-booleans-dark.svg#gh-dark-mode-only)

Every primitive, boolean and transform, with figures: [Geometry](geometry.md#regions).

A region used by several features (a source, the probe that measures it, a
sponge) can be defined once in `[regions]` and given by its name:

```toml
[regions]
igniter = {type = "sphere", center = [0, 0, 0], radius = 2e-3, edge = 5e-4}

[[sources]]
total = true
rhoE = "50 W"
region = "igniter"
```

See [named regions](geometry.md#named-regions). The mesh's own regions need
no definition: `region = "domain"` is every cell, and a cell zone of the mesh
file (a Gmsh physical group of cells, a Fluent cell zone, ...) is a region by
its name, e.g. `region = "flame_holder"`
([regions of the mesh](geometry.md#regions-of-the-mesh)).

### Exact totals

With `total = true` the value is the integral over the region, distributed by
the volume fractions and normalized by their integral over the mesh, so the
mesh receives exactly that rate (to rounding), however coarse or unstructured
it is — e.g. a 50 W igniter stays a 50 W igniter under refinement:

```toml
[[sources]]
name = "igniter"
total = true
rhoE = "t < 1e-4 ? 50 : 0"     # W
region = {type = "sphere", center = [0, 0, 0], radius = 2e-3, edge = 5e-4}
```

In 2D totals are per unit depth, in axisymmetric runs per radian.

### Moving heat sources

A laser, a spark carried by the flow, or a torch sweeping a surface is a
source whose position moves with time. Write it as an expression of `x`, `y`,
`z`, and `t`: the expression is evaluated on the device at every stage, so the
source follows any path, and a captured step (CUDA graphs) follows it too. A
Gaussian beam of power `P` per unit depth (2D) moving at speed `v` along `y`:

```toml
# examples/moving_heat_source: 6 kW/m in a Gaussian of radius 0.15 mm, centered
# at x = 0.8 mm and moving up at 25 m/s
[[sources]]
name = "laser"
rhoE = """\
    var r := 1.5e-4; var yc := -4e-4 + 25 * t; \
    6e3 / (pi * r^2) * exp(-((x - 8e-4)^2 + (y - yc)^2) / r^2)"""
```

Any path works the same way: an arc (`xc := x0 + R cos(w t)`,
`yc := y0 + R sin(w t)`), a raster scan (`floor` and `%` of `t`), or a helix
in 3D with `z`. The beam above integrates to `P` wherever its center is at
least `2 r` from the boundaries. A moving region with `total = true`
([moving regions](geometry.md#moving-regions)) gives instead a sharp-edged
spot whose integral is exact on any mesh.

![A Gaussian beam sweeping up through H2/air at 25 m/s: the temperature and the flame front at four times, the time each point of the path ignites against the beam's passage, and the consumption speed of the flame it leaves against Cantera's laminar flame speed](../images/guide/moving_heat_source-light.svg#gh-light-mode-only)
![A Gaussian beam sweeping up through H2/air at 25 m/s: the temperature and the flame front at four times, the time each point of the path ignites against the beam's passage, and the consumption speed of the flame it leaves against Cantera's laminar flame speed](../images/guide/moving_heat_source-dark.svg#gh-dark-mode-only)

In `examples/moving_heat_source` the beam ignites stoichiometric H2/air at
1 atm along its path: every point burns within 11 us of the beam's center
passing it, and the flame it leaves runs on alone at a consumption speed 1.3%
above Cantera's 2.331 m/s, on 2,257 cells in 8 minutes on 2 CPU threads
(`check_ignition.py` checks the run).

Pitfalls:

- Resolve the beam: a radius of at least 3 cells. A narrower Gaussian falls
  between the cell centroids, where the expression is sampled, and the energy
  deposited depends on where its center is.
- The energy goes into the gas at whatever density it has, so gas that expands
  as it heats takes more energy per unit mass. In the example 6 kW/m ignites
  the mixture at about 2,400 K, 8 kW/m overheats it to 3,300 K under the beam
  (and the time step falls by a third), and 4 kW/m heats it to 1,270 K without
  igniting it.
- The pressure waves of the heating need a way out: a characteristic
  (`nscbc`) outlet lets them leave instead of ringing in a closed domain.

### Sources of the solution

Sources may read the local state, e.g. a relaxation `-k (rho - rho_ref)`, a
heat source that switches on with temperature (`T > 1500 ? q : 0`), or linear
forcing of turbulence, `A rho u` with the work `A rho |u|^2` in the energy.
Domain averages close the loop: `examples/forced_isotropic_turbulence` holds
the kinetic energy at its target with
`A = 10 (0.125 - k) / k`, `k = mean_ke / mean_rho`.

Pitfalls:

- These sources are explicit. A relaxation at rate `k` needs `k dt` below about
  2.5 (SSPRK3; 2.8 with RK4), and well below 1 to be accurate; the time step is
  not limited for you.
- A momentum source changes the kinetic energy: add its work `f . u` to `rhoE`
  if the energy should follow.
- Mixtures take mass through `rhoY` only; give the enthalpy of injected mass in
  `rhoE` yourself.
- Domain averages cost a global sum per stage (exact, so the same on any number
  of ranks; on the GPU's stream with NCCL, inside the step's CUDA graph).

Example: `examples/source_regions` heats a ring with an exact Gaussian pulse
and pushes the gas with a tilted fan; a probe of the same named region records
the mass and temperature in the ring.

### Sources from plugins

A `[[sources]]` entry with a `type` is a source of a [plugin](plugins.md): C++
code you compile against Mallard, for what expressions cannot express (data
tables, iterations, libraries). Its keys are the plugin's.

## Sponge layers

```toml
[[sponges]]
strength = "x > 4 ? 20 * ((x - 4) / 1)^2 : 0"   # 1/s; a gradual ramp reflects less than a step
u = [1.0, 0.0]
p = 1.0
T = 1.0
```

*Used in:*
[`pulsed_jet`](https://matthewbonanni.github.io/mallard/docs/examples/#pulsed-jet),
[`channel_inflow_retau180`](https://matthewbonanni.github.io/mallard/docs/examples/#channel-inflow-retau180),
[`precursor_channel`](https://matthewbonanni.github.io/mallard/docs/examples/#precursor-channel),
[`particle_step`](https://matthewbonanni.github.io/mallard/docs/examples/#particle-step).

`[[sponges]]` add `-strength (U - U_ref)` to the conservative variables (and
species), damping the solution toward a reference state where the strength is
nonzero. They absorb eddies and waves before an outlet, where characteristic
conditions alone may reflect them or let reversed flow in.

![Sponge strength rising quadratically over the last part of the domain](../images/guide/sponge-light.svg#gh-light-mode-only)
![Sponge strength rising quadratically over the last part of the domain](../images/guide/sponge-dark.svg#gh-dark-mode-only)

| Key | Default | Meaning |
|---|---|---|
| `strength` | required | Damping rate [1/s], a number or an expression of x, y, z; zero outside the layer |
| `region` | none | A [region](geometry.md#regions) (or its name in `[regions]`): `strength` is multiplied by each cell's volume fraction of it |
| `u`, `p`, `T` | required | Reference state, numbers or expressions of x, y, z |
| `X` or `Y`, `balance` | — | Mixtures: reference composition |

With `region`, the layer is where the region is, and the region's smooth
`edge` ramps it up; `strength` gives the peak rate, or a profile inside the
region:

```toml
# 50 1/s beyond x = 4.5, ramped up smoothly between x = 4 and 5
[[sponges]]
strength = 50.0
region = {type = "half_space", point = [4.5, 0.0], normal = [-1.0, 0.0], edge = 1.0}
u = [1.0, 0.0]
p = 1.0
T = 1.0
```

Both forms remain: an expression alone gives any profile, a region gives any
[region](geometry.md#regions) its volume fractions (not a staircase of cell
centroids) and shares a named region with sources and probes. Several sponges
add up. Strength and reference are evaluated once, at cell
centroids. The source is explicit and caps the time step at
`1 / max(strength)`. Example: `channel_inflow_retau180`, a sponge over the last
fifth of the channel in front of its `outlet_pressure` with `nscbc`.

## See also

- [Geometry](geometry.md): regions, their transforms and volume fractions
- [Plugins](plugins.md): source types in C++
- [Input reference: `[source]`](../input.md#source), [`[frame]`](../input.md#frame), [`[[sources]]`](../input.md#sources), [regions](../input.md#regions), [`[[sponges]]`](../input.md#sponges)
- [Boundary conditions](boundary_conditions.md#nscbc-characteristic-boundaries)
- Design notes: [characteristic boundaries and sponges](../design/nscbc.md)
