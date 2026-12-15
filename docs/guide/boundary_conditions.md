# Boundary conditions

Every boundary face gets its condition from a `[[boundaries]]` entry naming its
zone (see [Meshes](meshes.md) for where zones come from). Conditions are
imposed weakly: each one supplies an exterior state, and the Riemann solver
computes the face flux from it and the reconstructed interior state.

![A boundary face between the boundary cell's reconstructed state and the exterior state of its condition](../images/guide/boundary_state-light.svg#gh-light-mode-only)
![A boundary face between the boundary cell's reconstructed state and the exterior state of its condition](../images/guide/boundary_state-dark.svg#gh-dark-mode-only)

```toml
[[boundaries]]
name = "left"           # the zone
type = "inlet_state"    # the condition: its kind, then what it prescribes
u = [1.0, 0.0]
p = 1.0
T = 1.0

[[boundaries]]
name = "right"
type = "outlet_pressure"
p = 1.0
nscbc = { L = 1.0 }     # an option: non-reflecting
```

*Used in:*
[`sod`](https://matthewbonanni.github.io/mallard/docs/examples/#sod),
[`shu_osher`](https://matthewbonanni.github.io/mallard/docs/examples/#shu-osher),
[`riemann_2d`](https://matthewbonanni.github.io/mallard/docs/examples/#riemann-2d),
[`riemann_2d_quads`](https://matthewbonanni.github.io/mallard/docs/examples/#riemann-2d-quads),
[`double_mach`](https://matthewbonanni.github.io/mallard/docs/examples/#double-mach)
and [more](https://matthewbonanni.github.io/mallard/docs/examples/).

The `type` names the condition: its kind first (`wall_`, `inlet_`,
`outlet_`), then what it prescribes. It is always explicit, never inferred
from the keys present. Each type requires its keys and rejects keys that
don't apply to it, with an error naming the type that takes them:

```text
line 14: boundaries[name = "wall"].q: `q` doesn't apply to `wall_isothermal`. Use `wall_heat_flux`, or remove q.
See docs/guide/boundary_conditions.md#wall_isothermal.
```

*Options* are keys that add a treatment to a type (`nscbc`, `average`,
`turbulence`, `precursor`, `recycling`, `wall_model`, `transpiration`); each type takes the options of its row in the
[support matrix](#support-matrix).

Rules:

- Each boundary face must be assigned exactly once. A zone the mesh does not
  have is an error that lists the mesh's zones, and so are a face assigned
  twice and an entry that selects no faces.
- Periodic zones are interior faces and take no entry; a fully periodic mesh
  needs no `[[boundaries]]` ([Periodic](#periodic)).
- `where = "<expression in x, y, z>"` splits a zone between entries: each takes
  the faces whose centers satisfy its expression.

![The double Mach reflection: the bottom zone split at x = 1/6 between an inflow and a symmetry condition](../images/guide/domain_double_mach-light.svg#gh-light-mode-only)
![The double Mach reflection: the bottom zone split at x = 1/6 between an inflow and a symmetry condition](../images/guide/domain_double_mach-dark.svg#gh-dark-mode-only)

*`examples/double_mach`: the `bottom` zone is post-shock inflow for x < 1/6
and a reflecting wall beyond (`where`), and `top` follows the exact moving
shock (`dirichlet` with expressions of `t`).*

```toml
[[boundaries]]
name = "bottom"
type = "dirichlet"
where = "x < 1/6"
rho = "8.0"
u = ["7.1447096811216", "-4.125"]
p = "116.5"

[[boundaries]]
name = "bottom"
type = "symmetry"
where = "x >= 1/6"
```

## Available boundary conditions

| `type` | Kind | Requires | Options | Use |
|---|---|---|---|---|
| [`wall_adiabatic`](#wall_adiabatic) | wall | — | `wall_model`, `transpiration` | No-slip (`navier_stokes`) or slip (`euler`) wall without heat flux; `u` moves the wall |
| [`wall_isothermal`](#wall_isothermal) | wall | `T` | `wall_model`, `transpiration` | Wall at temperature `T` |
| [`wall_heat_flux`](#wall_heat_flux) | wall | `q` | `wall_model`, `transpiration` | Wall with heat flux `q` into the fluid |
| [`inlet_state`](#inlet_state) | inlet | `u`, `p`, `T` | `nscbc`, `turbulence`, `precursor` and `recycling` (with `nscbc`), composition | The full inflow state: exact for supersonic inflow, over-specified for subsonic inflow unless `nscbc` |
| [`inlet_stagnation`](#inlet_stagnation) | inlet | `p0`, `T0` | `nscbc`, composition | Subsonic inflow from a plenum: the mass flow follows from the flow |
| [`inlet_mass_flow`](#inlet_mass_flow) | inlet | `mass_flux` or `mdot`, `T` | `nscbc`, composition | Subsonic inflow at a fixed mass flow, whatever the inlet density |
| [`outlet_pressure`](#outlet_pressure) | outlet | `p` | `average`, `nscbc` (and `convective`), `backflow` | Subsonic outlet at pressure `p` |
| [`outlet_mass_flow`](#outlet_mass_flow) | outlet | `mass_flux` or `mdot` | — | Subsonic outlet at a fixed mass flow (bleeds, duct splits): the pressure follows from the flow |
| [`outlet_extrapolation`](#outlet_extrapolation) | outlet | — | — | Transmissive: supersonic outflow, or waves leaving a box |
| [`farfield`](#farfield) | far field | `u`, `p`, `T` | composition | Free stream around a body: inflow, outflow and tangential flow |
| [`symmetry`](#symmetry) | symmetry | — | — | Slip wall, symmetry plane, axis of axisymmetric runs |
| [`dirichlet`](#dirichlet) | prescribed | `rho`, `u`, `p` | — | Prescribed exterior state, e.g. an exact solution |
| [Periodic](#periodic) | periodic | set with `[[periodic]]`, not `[[boundaries]]` | — | Two zones joined into interior faces |

*Composition* is `X` or `Y` (and `balance`) for gas mixtures. Mixtures run
every type except `farfield`, `dirichlet` and `outlet_pressure` with
`average`; their walls are non-catalytic (no species crosses them). Further
keys of a type (`u` and `direction` of walls, `direction` of inlets,
`profile`) are in its section.

### Support matrix

Which options each type takes, as the parser checks them (a test compares
this table with the parser's, and the notes match its errors). *u field*: `u`
may be an expression of x, y, z, t, as a vector or a speed along `direction`
([values](#values-numbers-expressions-and-vectors)).

| `type` | `nscbc` | `average` | `convective` | `backflow` | `turbulence` | `precursor` | `recycling` | `wall_model` | `transpiration` | composition | u field | Not supported (yet) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `wall_adiabatic` | — | — | — | — | — | — | — | ✓ | ✓ | — | ✓ | `nscbc` on walls: [#565](https://github.com/MatthewBonanni/mallard/issues/565); `wall_model` with `transpiration` |
| `wall_isothermal` | — | — | — | — | — | — | — | ✓ | ✓ | — | ✓ | as `wall_adiabatic` |
| `wall_heat_flux` | — | — | — | — | — | — | — | ✓ | ✓ | — | ✓ | as `wall_adiabatic` |
| `inlet_state` | ✓ | — | — | — | ✓ | ✓ | ✓ | — | — | ✓ | ✓ | `precursor` or `recycling` without `nscbc`; `recycling` with gas mixtures |
| `inlet_stagnation` | ✓ | — | — | — | — | — | — | — | — | ✓ | — | `turbulence`: [#565](https://github.com/MatthewBonanni/mallard/issues/565) |
| `inlet_mass_flow` | ✓ | — | — | — | — | — | — | — | — | ✓ | — | `turbulence`: [#565](https://github.com/MatthewBonanni/mallard/issues/565) |
| `outlet_pressure` | ✓ | ✓ | ✓ | ✓ | — | — | — | — | — | — | — | |
| `outlet_mass_flow` | — | — | — | — | — | — | — | — | — | — | — | `nscbc`, `backflow` |
| `outlet_extrapolation` | — | — | — | — | — | — | — | — | — | — | — | |
| `farfield` | — | — | — | — | — | — | — | — | — | ✓ | ✓ | a composition that varies along it |
| `symmetry` | — | — | — | — | — | — | — | — | — | — | — | |
| `dirichlet` | — | — | — | — | — | — | — | — | — | — | ✓ | |

Choosing:

- **External aerodynamics:** `farfield` on the outer boundary, a `wall_*` on
  the body (`examples/cylinder`, `sphere_re300`).
- **Ducts and combustors:** `inlet_state` and `outlet_pressure` with `nscbc`
  keep acoustic waves from reflecting into the domain (`flame_outflow`,
  `volvo_bluff_body`); without `nscbc` they are simpler but reflect them (97–99%
  of a pulse at `outlet_pressure`, about 1% with `nscbc`). `inlet_mass_flow`
  and `inlet_stagnation` take `nscbc` too, for a combustor fed at a given mass
  flow or from a plenum.
- **Nozzles, ducts and intakes fed from a reservoir:** `inlet_stagnation`, so
  that the mass flow (and choking) is part of the solution; `inlet_mass_flow`
  where the mass flow is given (combustors, jets).
- **Recirculation reaching an outlet** (wakes, jets into a box, flames
  near the exit): `outlet_pressure` with `backflow`, so that the flow that
  re-enters comes in from a reservoir at a set temperature.
- **Bleeds, duct splits, a fixed flow drawn off:** `outlet_mass_flow`.
- **Supersonic inflow:** `inlet_state`. **Supersonic outflow:**
  `outlet_extrapolation`, or `outlet_pressure` with `average = true` if part
  of the outlet is subsonic.
- **Exact or manufactured solutions, moving shocks:** `dirichlet`.

![The wedge example: inflow, a pressure outlet and symmetry planes over the ramp](../images/guide/domain_wedge-light.svg#gh-light-mode-only)
![The wedge example: inflow, a pressure outlet and symmetry planes over the ramp](../images/guide/domain_wedge-dark.svg#gh-dark-mode-only)

![The viscous shock tube: a closed box of adiabatic walls with a symmetry plane on top](../images/guide/domain_viscous_shock_tube-light.svg#gh-light-mode-only)
![The viscous shock tube: a closed box of adiabatic walls with a symmetry plane on top](../images/guide/domain_viscous_shock_tube-dark.svg#gh-dark-mode-only)

*`examples/wedge` (Mach 1.76 over an 8° ramp) and
`examples/viscous_shock_tube` (shock / boundary-layer interaction in a closed
box), drawn on their generated meshes.*

## Values: numbers, expressions and vectors

Every prescribed number may be a number (SI units), a quantity with a unit
(`"300 K"`, `"1 bar"`) or an expression of `x`, `y`, `z` and `t` (`"300 + 50 *
y"`, in SI units): wall temperatures and heat fluxes, outlet pressures, inflow
and stagnation states, mass fluxes, wall velocities, far-field states and
compositions. Expressions also read the boundary's
[local coordinates](#local-coordinates): `u` and `v` from 0 to 1 across the
boundary whatever its shape, and the wall distance `n`; and the columns of
[profiles from data](#profiles-from-data).

Vectors (`u` of `inlet_state`, `farfield` and walls; `mass_flux` of
`inlet_mass_flow`) take either form:

```toml
u = [10.0, "2 * sin(2 * pi * 50 * t)"]   # a vector: each component a number or an expression
```

```toml
u = 10.0                 # a magnitude (a number or an expression)...
direction = [1.0, 0.2]   # ...along a direction (normalized); default: each face's inward normal
```

A vector together with `direction` is an error. A wall speed needs its
`direction` (the inward-normal default would push gas through the wall,
which is [`transpiration`](#transpiration-blowing-and-suction)'s), and `farfield`
takes a vector only. A `mass_flux` vector `m` flows along `m / |m|` with the
flux `m . n_in` at each face; `mdot` stays a scalar total.

`direction` (of a speed `u`, and the flow direction of `inlet_stagnation`
and `inlet_mass_flow`) may have expressions of `x`, `y`, `z`, `t` among its
components. It is normalized at each face, and at inlets it must point into
the domain at every face and time: at setup the run stops with the first
face where it does not, and a direction of `t` that turns outward or to zero
later stops the run at the next progress check with the face, time and
value. A swirling inflow about the axis of a circular inlet in the x = 0
plane, with a swirl angle of 30°:

```toml
[[boundaries]]
name = "inlet"
type = "inlet_mass_flow"
mass_flux = 50.0
T = 300.0
direction = [1.0, "-0.577 * z / sqrt(y * y + z * z + 1e-12)", "0.577 * y / sqrt(y * y + z * z + 1e-12)"]
```

### Time-dependent conditions

Expressions of `x`, `y`, `z` are evaluated once at each face center, so each
face gets a condition of its own (`dirichlet` states too); those of `t` on
the device at every Runge-Kutta stage, inside the step's CUDA graph, so a pulsed or acoustically forced inlet converges at the
time integrator's order (third with SSPRK3; evaluating them once per step
would give first order). Inputs that do not depend on `t` cost nothing per
stage. A number of `t` that leaves its range (`p`, `T`, `p0`, `T0` or a wall
`T` not positive, `mass_flux` negative, a `mass_flux` vector out of the
domain) stops the run at the next progress check with the face, time and
value.

```toml
[[boundaries]]
name = "inlet"
type = "inlet_state"
u = ["50 * (1 + 0.1 * sin(2 * pi * 1000 * t))", "0"]   # 10% at 1 kHz
T = "300 * (1 + 0.05 * sin(2 * pi * 250 * t))"
p = 1.0e5
nscbc = { L = 1.0, sigma = 100.0 }   # follow the forcing closely
```

![A forced characteristic inlet: velocity forcing leaves as acoustic waves, temperature forcing as entropy waves](../images/guide/forced_inlet-light.svg#gh-light-mode-only)
![A forced characteristic inlet: velocity forcing leaves as acoustic waves, temperature forcing as entropy waves](../images/guide/forced_inlet-dark.svg#gh-dark-mode-only)

*`examples/forced_inlet`: velocity forcing at 1 kHz leaves the inlet as
acoustic waves at `u + c`, temperature forcing at 250 Hz as entropy waves at
`u`; the inlet cell follows both targets (`examples/forced_inlet/plot_forced_inlet.py`).*

An expression of `t` pulses a jet: `where` splits the wall into a nozzle,
an `inlet_mass_flow` whose mass flux is a smoothed square wave in time, and an
adiabatic wall around it. The inlet holds the mass flux, so each pulse ejects
exactly the stroke the expression integrates to.

```toml
[[boundaries]]
name = "left"                 # the wall, with a nozzle of diameter 1 in it
type = "inlet_mass_flow"
where = "y < 0.5"
# rho0 U(t): U0 = 0.2 from rest, period 30 (stroke L / D = 3)
mass_flux = "0.2 * (1 - tanh(4 * cos(2 * pi * t / 30))) / 2"
T = 0.7142857142857143

[[boundaries]]
name = "left"
type = "wall_adiabatic"
where = "y >= 0.5"
```

![A pulsed jet launching vortex rings: vorticity, ring core positions and the inlet velocity against its target](../images/guide/pulsed_jet-light.svg#gh-light-mode-only)
![A pulsed jet launching vortex rings: vorticity, ring core positions and the inlet velocity against its target](../images/guide/pulsed_jet-dark.svg#gh-dark-mode-only)

*`examples/pulsed_jet` (axisymmetric, D / 96, Re_D = 2000, six pulses to
t U0 / D = 36): each pulse rolls up into a vortex ring. The inlet cell delivers
strokes of 2.995 to 3.000 D against 3. The first ring travels at 0.40 U0 with
1.06 times the circulation of the slug model; the rings behind it, in its wake,
at 0.454 to 0.463 U0 with 1.02 to 1.12 times (`examples/pulsed_jet/plot_pulsed_jet.py`).*

Pitfalls:

- With `nscbc`, an inlet relaxes its velocity toward the target at the rate
  `K = sigma c (1 - M^2) / L`. Forcing faster than `K` reaches the domain
  attenuated (to 56% at 1 kHz with the default `sigma = 0.25` here); raise
  `sigma` to follow it, at the price of reflecting outgoing waves of lower
  frequency. `inlet_state` without `nscbc` imposes the forcing exactly but
  reflects everything.
- With `nscbc`, the boundary point advances once per step, so its forcing
  converges at first order in `dt`; the other inlets at the integrator's
  order.
- With `average = true`, `p` is one target for the whole outlet: it may
  depend on `t`, not on `x`, `y`, `z`.

## Local coordinates

Expressions of a `[[boundaries]]` entry also read coordinates that belong to
the boundary itself: `u` and `v` run from 0 to 1 across the entry's faces,
whatever their shape, size and place, and `n` from 0 on the walls to 1 at the
point farthest from them. A profile written in them needs no dimensions and
no axes, and fits the same inlet on any mesh:

| For | Write |
|---|---|
| A rectangular duct of any size, anywhere: zero on its four sides, `U` at the middle | `u = "U * 16 * u * (1 - u) * v * (1 - v)"` |
| A pipe of any radius: Poiseuille flow of bulk velocity 10 m/s (`r` is 0 at the center, 1 at the wall) | `u = "20 * (1 - r^2)"` |
| A turbulent profile on any duct or pipe: a 1/7 power law in the wall distance | `u = "30 * n^(1/7)"` |
| The same with a boundary layer 0.01 m thick, in meters from the wall | `u = "30 * min(n_m / 0.01, 1)^(1/7)"` |
| Eight hot streaks around an annular inlet | `T = "300 + 50 * sin(8 * theta)"` |
| 2D ([`channel_inlet`](https://matthewbonanni.github.io/mallard/docs/examples/#channel-inlet)): plane Poiseuille flow along an inlet of any height | `profile = "u * (1 - u)"` |

(`u = "..."` on the left is the entry's velocity key, a speed along the
inward normal; the `u` inside the expression is the coordinate. Replace `U`
by a number.)

Each coordinate comes as a fraction and as a length. The fraction has the
bare name; its twin in meters, measured along the boundary, ends in `_m`:

| Fraction | In meters | Runs | Meaning |
|---|---|---|---|
| `u` | `u_m` | 2D, 3D | Along the boundary: from one end of a 2D boundary to the other, or from one side of a four-sided patch to the opposite one; around a ring or a disk |
| `v` | `v_m` | 3D | Across the patch, from the side `v = 0` to the opposite one; from one rim of a ring to the other; from the center of a disk to its edge |
| `n` | `n_m` | 2D, 3D | Distance to the nearest wall face; `n` is `n_m` over its largest value on the boundary |
| `r` | `r_m` | 3D, rings and disks | Another name for `v`, `v_m`: the radius of a disk, 0 at its center and 1 at its edge |
| `theta` | | 3D, rings and disks | The angle around: `2 * pi * u`, in [0, 2 pi) |

![The inlet of a rectangular duct in its 3D mesh, colored by u with lines of constant u and v, and one face's u, v and wall distance n](../images/guide/boundary_patch-light.svg#gh-light-mode-only)
![The inlet of a rectangular duct in its 3D mesh, colored by u with lines of constant u and v, and one face's u, v and wall distance n](../images/guide/boundary_patch-dark.svg#gh-dark-mode-only)

*The inlet of a duct in its mesh: `u` and `v` across the inlet's faces, and
the wall distance `n` of one face (`tools/docs/boundary_coordinates.py`).*

**The patch.** The faces of an entry (after `where`) are its patch, and its
outline decides what `u` and `v` are. The run log names the patch and shows
the range of every coordinate the entry reads, as `local coordinates:
four-sided patch, (u, v) = (0, 0) at (0, 0, 0), (1, 0) at (0, 0.2, 0), ...; u
0.03125 to 0.96875`, so a coordinate that runs the wrong way is visible
before the run starts.

| Patch | Outline | `u` | `v` |
|---|---|---|---|
| Four-sided | One loop with four corners (where it turns by more than 30 degrees): a rectangle, a parallelogram, a sector, a curved or warped panel | 0 on one side, 1 on the opposite one | 0 on a third side, 1 on the fourth |
| Ring | Two loops: an annulus, the side of a pipe, of a cone or of a nozzle | Around the ring, in [0, 1) | 0 on one rim, 1 on the other |
| Disk | One loop without corners: a circle, an ellipse, a rounded slot | Around the center, in [0, 1) | 0 at the center, 1 on the edge |
| Curve (2D) | A 2D boundary: one open curve | Arc length over the boundary's length | |

![u and v over a rectangle, a parallelogram, a warped four-sided patch, a circle, an annulus, the side of a cone and the side of a pipe, as face colors and contour lines](../images/guide/boundary_coordinates-light.svg#gh-light-mode-only)
![u and v over a rectangle, a parallelogram, a warped four-sided patch, a circle, an annulus, the side of a cone and the side of a pipe, as face colors and contour lines](../images/guide/boundary_coordinates-dark.svg#gh-dark-mode-only)

*`u` (top) and `v` (bottom) over seven patches: each face in the color of
its value, the lines those of the coordinate between the faces
(`tools/docs/boundary_coordinates.py`, which checks the ranges against
Mallard's own on the same meshes).*

`u` and `v` are smooth everywhere on the patch and follow its sides: on a
rectangle or a parallelogram they are the fractions of the way across, on a
circle the radius over the circle's and the angle, and on any other shape the
coordinates that Laplace's equation on the patch's own surface gives
([design note](../design/patch_coordinates.md)). They are computed once at
setup from all of the entry's faces, the same on any number of ranks.

**Where `u` starts and which way it grows.** Two optional points say it,
the same way on every patch: `origin`, where `u` (and `v`) is 0, and
`toward`, where `u` grows to. Neither has to lie exactly on the patch.

```toml
# Four-sided: (u, v) = (0, 0) at the corner nearest to origin; u runs along the
# side to the next corner nearest to toward, v along the other side
[[boundaries]]
name = "panel"
type = "wall_isothermal"
T = "300 + 200 * u"
origin = [0.0, 0.0, 0.0]
toward = [0.0, 0.3, 0.0]

# Ring or disk: u (and theta) is 0 at the face nearest to origin, and grows
# around the way that reaches toward sooner
[[boundaries]]
name = "annular_inlet"
type = "inlet_state"
u = 30.0
p = 1.0e5
T = "300 + 50 * cos(8 * theta)"   # eight streaks, the first at the origin
origin = [0.0, 0.0, 0.12]
toward = [0.0, 0.12, 0.0]
```

In 2D `origin = [x, y]` picks the end of the boundary `u` starts from.
`toward` is optional: without it a four-sided patch keeps the side `u` runs
along by default, starting at the origin's corner, and a ring or a disk its
default direction.

The points only have to say which: the nearest corner, face or end is taken
however far the point is, so `origin = [0, -1, 0]` is a fine way to say "the
corner on the -y side". The run log shows what was picked, as `(u, v) = (0,
0) at (0, 0, 0), (1, 0) at (0, 0.3, 0)` or `u = 0 at (0.07, 0, 0.11), growing
toward (0, 0.12, 0.05)`. A point that does not decide is an error listing
the candidates: one as near to two corners (or ends) as each other, on the
axis of a ring or at the center of a disk, or a `toward` at the origin or
half way around from it. "As near" is within 1% of the patch's size (the
square root of its area; the length of a 2D boundary).

Without either:

- **Four-sided.** `u` grows along the coordinate axis after the one the patch
  faces, and `v` along the next (x to y to z to x): on an inlet across x, `u`
  runs along +y and `v` along +z; across y, `u` along +z and `v` along +x;
  across z, `u` along +x and `v` along +y. A patch across no coordinate axis
  counts as across the one its mean normal is nearest to (of two as near,
  the first), and `u` runs between the pair of opposite sides most nearly
  along the next axis as seen across the normal.
- **Ring.** `v` is 0 on the shorter rim (the inner circle of an annulus, the
  narrow end of a cone) and, between rims as long as each other (a pipe), on
  the lower one along the ring's axis. `u` is 0 on the side of the coordinate
  axis after the one the ring is around, and grows toward the next (x to y
  to z to x): around z, `theta` is the angle from +x toward +y; around x,
  from +y toward +z. A ring around no coordinate axis counts as around the
  one its own axis is nearest to (of two as near, the first), and `u` is 0
  toward the next axis as seen across the ring's own.
- **Disk.** `v` is 0 at the center of the faces' area; `u` as on a ring.
- **Curve (2D).** `u` is 0 at the end with the lower coordinate along the axis
  the boundary mostly runs along (the lower y on an inlet across x).

`1 - u` in an expression also turns a coordinate around.

**Corners.** A four-sided patch is found by the four corners of its outline.
For an outline with no clear corners or more than four, `corners` lists the
four to use, in the order `(u, v)` = (0, 0), (1, 0), (1, 1), (0, 1) (each is
moved to the nearest node of the outline; `origin` and `toward` are then not
needed). `corners = []` treats a patch with corners as a disk.

```toml
[[boundaries]]
name = "curved_panel"
type = "wall_isothermal"
T = "300 + 200 * u"   # from the side through the first and last corner to the opposite one
corners = [[0, 0, 0], [0.4, 0, 0.1], [0.4, 0.3, 0.1], [0, 0.3, 0]]
```

**Lengths.** `v_m` is the distance along the patch's surface from where `v`
is 0 (a side, a rim or the center), in meters, and `u_m` that from the side
`u = 0` of a four-sided patch; around a ring or a disk `u_m` is the arc
length from where `u` is 0, on the circle through the face. On a rectangle
they are the distances from two of its sides, on a pipe's wall the height and
the arc length, on a disk `r_m` is the radius. In 2D `u_m` is the arc length
along the boundary.

**The wall distance** `n_m` is the exact distance from the face center to the
nearest wall face: to segments in 2D and to the faces' triangles in 3D, so
it holds on curved and slanted walls, in corners (a rectangular duct's
inlet gets the distance to its nearest side) and on inlets that do not touch
a wall. By default the walls are the faces of every `wall_adiabatic`,
`wall_isothermal` and `wall_heat_flux` entry; `walls = ["bottom"]` names the
zones instead, of any type (a symmetry plane too). A curved wall counts by
its straight faces. `n` divides it by its largest value over the boundary's
faces and nodes (the half height of a channel, the radius of a pipe).

![A 2D inlet on the outer arc of half a ring: u along the arc from 0 to 1, and n to the nearer straight wall](../images/guide/boundary_arc_length-light.svg#gh-light-mode-only)
![A 2D inlet on the outer arc of half a ring: u along the arc from 0 to 1, and n to the nearer straight wall](../images/guide/boundary_arc_length-dark.svg#gh-dark-mode-only)

*A curved 2D inlet: `u` follows the arc from one end to the other, `n` is 1
where the walls are farthest (`tools/docs/boundary_coordinates.py`).*

The coordinates are available in every value of the entry (`u`,
`direction`, `p`, `T`, `p0`, `T0`, `mass_flux`, `profile`, `q`, `X` and `Y`,
`dirichlet` states and the `turbulence` table's `reynolds_stress`), alone or
with `x`, `y`, `z` and `t`: `"30 * n^(1/7) * (1 + 0.05 * sin(2 * pi * 100 *
t))"` pulses the profile. `where` selects faces by `x`, `y`, `z` only (the
patch is made of the faces it selects), and `mdot` and an `average` outlet
pressure, totals over the boundary, read neither.

A boundary layer of thickness 0.01 m on every wall an inlet touches, a fully
developed pipe flow of bulk velocity 10 m/s on a circular inlet (3D),
wherever the pipe is and however it is turned, and a mass-flow inlet shaped
like a boundary layer:

```toml
[[boundaries]]
name = "inlet"
type = "inlet_state"
u = ["30 * min(n_m / 0.01, 1)^(1/7)", "0"]
p = 1.0e5
T = 300.0

[[boundaries]]
name = "pipe_inlet"
type = "inlet_state"
u = "20 * (1 - r^2)"  # a speed along the inward normal
p = 1.0e5
T = 300.0

[[boundaries]]
name = "slot"
type = "inlet_mass_flow"
mdot = 0.05
profile = "min(n_m / 0.002, 1)^(1/7)"  # rescaled so that the faces carry mdot
T = 300.0
walls = ["slot_wall"]
```

| Key | Default | Meaning |
|---|---|---|
| `corners` | found from the patch's outline | 3D: the four corners of the patch [m], where `(u, v)` is (0, 0), (1, 0), (1, 1), (0, 1); `[]` for a disk |
| `origin` | from the axes, as above | A point [m]: `u` (and `v`) is 0 at the corner (four-sided), the face (ring, disk) or the end (2D) nearest to it |
| `toward` | from the axes, as above | 3D, with `origin`: a point [m] that `u` grows toward: the next corner nearest to it, or the way around that reaches it sooner |
| `walls` | every wall entry's faces | Zones `n` and `n_m` measure the distance from |

Pitfalls:

- The coordinates are computed once at setup, at the face centers, from the
  mesh the run starts with; a profile is sampled at the face centers, so a
  boundary layer needs faces finer than its thickness to be resolved.
- `u` and `v` belong to one patch: an entry whose faces form separate pieces,
  a closed surface, or a patch with more than one hole is an error naming
  the entry. Split it with `where`, one entry per patch.
- An outline with corners other than four (an L, a triangle, a half disk, a
  staircase cut by `where`) is an error listing the corners found: give the
  four to use in `corners`, or `corners = []`.
- A circle of fewer than about 12 faces around turns by more than 30 degrees
  at every node, so its nodes count as corners: give `corners = []`.
- `r`, `r_m` and `theta` exist on rings and disks; on a four-sided patch they
  are an error (use `u`, `v` or `n`). On a ring `r` is 0 on the rim `v = 0`,
  not on the axis, and `v` varies as the logarithm of the radius across a
  flat annulus (`r_m` is the distance from the inner rim in meters).
- The center of a disk, where `v` is 0, is the center of the faces' area to
  within a face, and the lengths `u_m`, `v_m` are accurate to first order in
  the face size (`u`, `v` to second).
- `n` reaches 1 only if a face center or node lies at the point farthest
  from the walls; otherwise it is `n_m` over the largest distance the mesh
  holds.
- A local variable named like a coordinate (`var r := sqrt(x^2 + y^2)`)
  hides it inside that expression.
- On a wall entry that reads `n`, the default walls include the entry
  itself, so `n_m` is 0 on every face, which is an error: name the other walls
  in `walls`. `walls`, `corners`, `origin` and `toward` are errors on an entry
  whose expressions don't read the coordinates they set.
- Around a ring or a disk `u` jumps from 1 back to 0 where it starts: write
  profiles around it in `sin` and `cos` of `theta`, which do not.
- 2D runs have `u`, `n` and their lengths only: the error says so.

## Profiles from data

A `[[boundaries.data]]` table after a `[[boundaries]]` entry reads a profile
from a CSV file, in the format and with the keys of
[`[[initialize.data]]`](initialization.md#tabulated-data-and-point-clouds),
and gives every column other than the coordinates to the entry's expressions
as a variable `<name>_<column>`. Its `at` expressions read `x`, `y`, `z` and
the [local coordinates](#local-coordinates), so one measured or precomputed
boundary-layer profile fits every wall-bounded inlet, wherever it is and
however it is turned:

```toml
[[boundaries]]
name = "inlet"
type = "inlet_state"
u = "bl_u * (1 + 0.05 * sin(2 * pi * 100 * t))"  # a speed along the inward normal
p = 1.0e5
T = "bl_T"

[[boundaries.data]]
name = "bl"
file = "boundary_layer.csv"  # y,u,T: wall distance in mm
at = ["n_m"]                 # the distance to the nearest wall, in meters
units = { y = "mm" }
interpolation = "cubic"
```

A coordinate in meters (`n_m`, `u_m`, `v_m`) keeps the table's own lengths,
whatever the inlet's size; a normalized one (`n`, `u`, `v`, from 0 to 1)
stretches the table over the boundary, so `at = ["u"]` with a table from 0 to
1 fits a profile across an inlet of any width.

![One table on a 30 mm and a 50 mm inlet: read at n_m, both take the same 10 mm boundary layers on their walls; read at u, the profile stretches across each](../images/guide/boundary_data-light.svg#gh-light-mode-only)
![One table on a 30 mm and a 50 mm inlet: read at n_m, both take the same 10 mm boundary layers on their walls; read at u, the profile stretches across each](../images/guide/boundary_data-dark.svg#gh-dark-mode-only)

*Two inlets of one `inlet_state` entry each, split by `where` (30 mm and 50
mm, walls between and around them), with `u = "10 * prof_u"`, from a
boundary probe on that side after one step. Left: a Pohlhausen boundary layer
tabulated every 1 mm up to 10 mm, `at = ["n_m"]`, `units = { d = "mm" }`:
each inlet takes the same 10 mm layer at both its walls and the table's end
value, 10 m/s, in between. Right: a channel profile tabulated from 0 to 1,
`at = ["u"]`: stretched across each inlet. Both cubic
(`tools/docs/boundary_data.py`).*

**Names.** A column's name belongs to its table: expressions see a value
column only as `<name>_<column>`, and a coordinate column is filled only by
`at`, from the boundary's quantities. So any column may be named like a
coordinate (a coordinate column `n_m` reads the boundary's `n_m` unless `at`
says otherwise, and a value column `u` is the variable `bl_u`); only the
variables `<name>_<column>` must be new names (`name = "u"` with a column `m`
would make `u_m`, the boundary's coordinate, and is an error).

The data are read once at setup, at each face center, and stored with the
face like its coordinates: an expression of the data and `t` is evaluated on
the device at the stage times like any other, with no work on the host and
the same bits on every rank count. A table holds its end values beyond its
range (a boundary-layer table up to its edge gives the free stream above
it). The run log shows, per entry, which boundary quantity fills each
coordinate column and its range at the faces, how many faces fall beyond the
column, and each value variable's range, e.g. `data "bl" (boundary_layer.csv,
table 41, cubic): column y <- boundary n_m, 0.000625 to 0.05 m, 24 faces
beyond the column's 0 to 0.02 m take its end values; values bl_u 0 to 30,
bl_T 300 to 340`, and the run block records the file's hash.

| Key | Default | Meaning |
|---|---|---|
| `name` | required | Prefix of the variables: `<name>_<column>` |
| `file` | required | CSV file, relative to where Mallard runs |
| `type` | `"table"` | `table` (on a grid of 1-3 coordinates, interpolated) or `points` (scattered, by nearest points) |
| `coordinates` | the metadata's; first column (`table`); `x`, `y` (`z`) (`points`) | Names of the coordinate columns |
| `columns` | every other column | Names of the value columns to read |
| `at` | the metadata's; the coordinates, if named `x`, `y`, `z` or like a local coordinate | One expression of `x`, `y`, `z` and the local coordinates per coordinate (not of `t`) |
| `interpolation` | `"linear"` | Tables: `linear` or `cubic` |
| `neighbors` | 1 | Points: how many nearest points to weight (1-16) |
| `units` | the metadata's; SI | Units of columns, e.g. `{y = "mm", T = "degC"}` |
| `scale` | none | [Rescale](#profile-files-metadata-and-rescaling) to these `length`, `velocity`, `density`, `temperature` |
| `reference` | the metadata's | With `scale`: the scales of the data |
| `outside` | `"hold"` | Tables: faces beyond a coordinate column's range take its end values (`hold`) or are an input error (`error`) |

Pitfalls:

- An entry's data have at most 16 value columns in all (`columns` picks the
  ones to read); data that none of the entry's expressions read are an error.
- `at` may not read `t`: read the data at a fixed place and combine them with
  `t` in the entry's expressions.
- `where`, `mdot` and an `average` outlet pressure do not read the data.

### Profile files: metadata and rescaling

A profile file may describe itself, so that it is read correctly without
repeating its description in every input: a comment line `# mallard-profile`
above or under its header holds a JSON object whose keys are the defaults of the
entry's keys, and a record of where the data come from.

```
# mallard-profile {"coordinates": ["d"], "at": ["n_m"], "units": {"d": "mm", "u": "m/s", "uu": "m^2/s^2"}, "reference": {"length": "20 mm", "velocity": 30}, "source": "DNS of Schlatter & Orlu (2010), Re_theta = 1410", "transforms": []}
d,u,uu
0,0,0
...
```

| Metadata key | Meaning |
|---|---|
| `coordinates` | The coordinate columns (the entry's `coordinates` overrides them) |
| `at` | Where they are read, e.g. `["n_m"]` for a wall distance in meters or `["r"]` for a radius normalized on a disk (the entry's `at` overrides it) |
| `units` | The unit of each column (the entry's `units` overrides them column by column) |
| `reference` | The data's own scales: `length` (e.g. the boundary-layer thickness), `velocity` (e.g. the free stream), `density`, `temperature`; numbers in SI or quantities such as `"20 mm"` |
| `source`, `transforms` | Where the data come from and what made the file: shown nowhere, kept with the file (the run block records its hash) |

With it, the entry needs only its name and file, and `turbulence = {profile
= "bl.csv", ...}` reads a described precursor profile at the wall distance of
any inlet. `mallard post average --homogeneous` describes the profiles it
writes, under their header (where CSV readers that take the first line as the
header skip it): their coordinates, the SI unit of each column and the
snapshots they average, so that a precursor's statistics rescale with `scale`
as they are ([Statistics](statistics.md#averages-of-saved-snapshots-mallard-post-average)).
[`tools/setup/profiles.py`](../../tools/README.md#profilespy-profile-files-for-inlets)
writes described files from analytic laws (power law, laminar channel or
pipe, Spalding's law of the wall), adds the metadata to a measured table,
rescales a file and checks one.

**Rescaling.** `scale` gives new scales, and every column is multiplied by
the ratio of each scale to the data's `reference` (the entry's, else the
metadata's), to the power of the column's dimension in it: lengths by the
length ratio, velocities by the velocity ratio, Reynolds stresses by its
square, times as length over velocity, pressures as `rho U^2`, and
temperatures by the temperature ratio. So one boundary-layer profile serves
inlets of another thickness and free stream, its turbulence statistics
consistent with its mean:

```toml
[[boundaries.data]]
name = "bl"
file = "bl.csv"                          # described as above: delta = 20 mm, U = 30 m/s
scale = {length = 0.05, velocity = 12}   # a 50 mm boundary layer under 12 m/s: n x2.5, u x0.4, uu x0.16
```

`scale = {length = 1, velocity = 1}` nondimensionalizes the data by their
reference. Every column read needs a unit (`"1"` if dimensionless), so that
its dimension is known; the run log gives the factors (`table 41, cubic,
scaled: length x2.5, velocity x0.4`).

**Other transforms are expressions.** Translating, rotating, mirroring or
stretching the coordinates is an `at` expression (`at = ["abs(u_m - 0.1)"]`
mirrors a profile about the middle of a 0.2 m wide inlet), and a value is
transformed in the boundary's expressions (`u = "bl_u * 1.1"`). Above a
table's range a column holds its end value, which is the free stream for a
boundary-layer table up to its edge; `outside = "error"` makes faces beyond
it an error instead, and a blend to another value is an expression such as
`T = "n_m < 0.02 ? bl_T : 300"`.

## Walls

Walls are no-slip under `navier_stokes` and slip under `euler`. Every wall
may move, may take its own wall model, and is non-catalytic for gas mixtures;
the three types differ in what they impose on the energy equation.

| Key | Default | Meaning |
|---|---|---|
| `u` | at rest | Wall velocity [m/s]: a vector, or a speed along `direction`; numbers or expressions of x, y, z, t (a rotating wall: `u = ["-omega * y", "omega * x"]`) |
| `direction` | — | With a speed `u`: the direction the wall moves in (numbers or expressions of x, y, z, t) |
| `frame` | `"relative"` | With [`[frame]`](sources.md#rotating-frame): `"absolute"` gives `u` in the laboratory frame (without `u`: a wall at rest in the laboratory) |
| `wall_model` | none | A [wall model](#wall-models-wall_model) for this wall, with its own model and parameters |
| `transpiration` | none | Gas [blown in or drawn out](#transpiration-blowing-and-suction) through the wall at a given mass flux |

### `wall_adiabatic`

```toml
[[boundaries]]
name = "wall"           # a boundary zone of the mesh
type = "wall_adiabatic"
```

*Used in:*
[`sphere_mach3`](https://matthewbonanni.github.io/mallard/docs/examples/#sphere-mach3),
[`ellipsoid`](https://matthewbonanni.github.io/mallard/docs/examples/#ellipsoid),
[`mallard`](https://matthewbonanni.github.io/mallard/docs/examples/#mallard),
[`heated_duct`](https://matthewbonanni.github.io/mallard/docs/examples/#heated-duct),
[`heated_wall`](https://matthewbonanni.github.io/mallard/docs/examples/#heated-wall)
and [more](https://matthewbonanni.github.io/mallard/docs/examples/).

**Imposes** zero heat flux and, in viscous runs, the wall velocity (through a
mirrored ghost velocity, `2 u_w - u`); density and pressure come from the
interior. Inviscid runs make it a slip wall, as `symmetry`.

**Use** for walls whose heat loss does not matter or is unknown. A moving
lid:

```toml
[[boundaries]]
name = "top"
type = "wall_adiabatic"
u = [1.0, 0.0]
```

**Pitfall:** under `euler` a wall's `u` has no effect (slip).

### `wall_isothermal`

```toml
[[boundaries]]
name = "wall"
type = "wall_isothermal"
T = 300.0                   # [K]; or an expression: "300 + 200 * x"
```

*Used in:*
[`channel_inlet`](https://matthewbonanni.github.io/mallard/docs/examples/#channel-inlet),
[`channel_inlet_data`](https://matthewbonanni.github.io/mallard/docs/examples/#channel-inlet-data),
[`poiseuille_pipe`](https://matthewbonanni.github.io/mallard/docs/examples/#poiseuille-pipe),
[`taylor_couette_rotating`](https://matthewbonanni.github.io/mallard/docs/examples/#taylor-couette-rotating),
[`channel_retau180`](https://matthewbonanni.github.io/mallard/docs/examples/#channel-retau180)
and [more](https://matthewbonanni.github.io/mallard/docs/examples/).

**Imposes** the wall temperature `T` (required) and the wall velocity as
`wall_adiabatic`: a single gas through the ghost density and the viscous
flux, a gas mixture through the diffusive fluxes alone. The pressure comes
from the interior.

**Use** for cooled or heated walls, and a cold wall that quenches a flame
(mixtures too).

**Pitfall:** the wall heat flux is conducted across the half cell next to the
wall, so it is only as good as the resolution there; a flame quenching
against a wall needs cells of a fraction of its quenching distance.

### `wall_heat_flux`

```toml
[[boundaries]]
name = "wall"
type = "wall_heat_flux"
q = 2.0e4                   # [W/m^2] into the fluid; negative cools it
```

*Used in:*
[`heated_wall`](https://matthewbonanni.github.io/mallard/docs/examples/#heated-wall).

**Imposes** the heat flux `q` into the fluid (required) in the energy
equation and the temperature gradient, and the wall velocity as
`wall_adiabatic`.

**Use** where the heat input is known (an electrically heated wall, a
radiative load).

*`examples/heated_wall`: a closed box heated through its floor with
`q = 2e4 (1 + 0.5 cos(2 pi x / 0.1))` W/m^2; the energy in the box grows by
the heat that entered, `q A t`, within 2e-14, and after 1 ms each stretch of
the floor has taken up its own share, the integral of `q` over it, within
0.3% (`check_heated_wall.py`).*

**Pitfall:** a large `q` on a coarse wall cell overshoots the wall
temperature; check the near-wall temperature against `q dy / lambda`.

### Wall models (`wall_model`)

A `wall_model` table on a wall gives that wall its shear stress and heat flux
from a model fed by the LES state at an exchange point a height `h` above each
wall face (wall-modeled LES, [LES guide](les.md#wall-models-wall_model)). Each
wall has its own: different walls of one run may use different models and
parameters.

```toml
[[boundaries]]
name = "bottom"
type = "wall_isothermal"
T = 1.0
wall_model = { model = "gfm", exchange_distance = 0.3, edge_distance = 1.0 }

[[boundaries]]
name = "top"
type = "wall_adiabatic"
wall_model = { model = "equilibrium", exchange_cells = 3 }
```

*Used in:*
[`precursor_channel`](https://matthewbonanni.github.io/mallard/docs/examples/#precursor-channel),
[`channel_wmles`](https://matthewbonanni.github.io/mallard/docs/examples/#channel-wmles).

| Key | Default | Meaning |
|---|---|---|
| `model` | `gfm` | `gfm`: Griffin, Fu & Moin (2023), for isothermal and adiabatic walls; `equilibrium`: the equilibrium ODE model, for every wall type |
| `exchange_distance` / `exchange_cells` | one required | `h`, absolute or in wall-cell heights |
| `edge_distance` | required by `gfm` | Where the edge velocity and temperature are sampled |
| `kappa`, `A_plus`, `Pr_t`, `s` | 0.41, 17, 0.9, 1.14 | Model constants |

**Not supported:** gas mixtures, axisymmetric runs. Pitfalls:
[LES guide](les.md#wall-models-wall_model); design:
[wall models](../design/wall_model.md).

### `transpiration`: blowing and suction

A `transpiration` table lets gas cross a wall at a given mass flux: film
cooling, effusion and porous walls (blowing), boundary-layer control
(suction). The wall type still sets the heat conducted at the wall.

```toml
[[boundaries]]
name = "plate"
type = "wall_isothermal"
T = 300.0
transpiration = { mass_flux = 0.5, T = 300.0 }  # blowing [kg/(m^2 s)], at the gas's temperature
# transpiration = { mdot = 0.01, T = 300.0 }    # or the wall's total [kg/s; per unit depth in 2D]
# transpiration = { mass_flux = -0.5 }          # suction: negative, no T
# transpiration = { mass_flux = 0.5, T = 300.0, X = { CO2 = 1.0 } }  # mixtures: the gas blown in
```

*Used in:* no example yet.

| Key | Default | Meaning |
|---|---|---|
| `mass_flux` or `mdot` | one required | Mass flux [kg/(m^2 s)] or its total over the wall [kg/s], positive into the domain; numbers |
| `T` | required when blowing | Temperature of the gas blown in; not with suction |
| `X` or `Y` | required when blowing a species mixture | Composition of the gas blown in, constants; flamelet gases take `Z` and `C` |

- The mass crossing each face is exactly the target, as at
  [`inlet_mass_flow`](#inlet_mass_flow) and
  [`outlet_mass_flow`](#outlet_mass_flow): blown gas enters along the inward
  normal, moving with the wall along it, at the pressure the interior's
  outgoing acoustic wave sets; suction draws out the gas next to the wall.
- Under `navier_stokes` the wall is no-slip along it, and the gas crosses it
  at its own normal velocity.
- With gas mixtures the blown gas brings its composition by the mass flux
  alone: no species diffuse through the wall.

**Not supported:** `wall_model` (its models assume that no gas crosses the
wall), expressions for the mass flux or `T`.

## Inlets

Every inlet takes the composition of the gas it admits for mixtures: `X` or
`Y` by species (numbers or expressions), with an optional `balance` species,
as in [`[initialize]`](initialization.md).

### `inlet_state`

```toml
[[boundaries]]
name = "inlet"
type = "inlet_state"
u = [500.0, 0.0]            # or a speed along direction (default: the inward normal)
p = 1.0e5
T = 300.0
# X = { O2 = 0.21, N2 = 0.79 } # mixtures
```

*Used in:*
[`wedge`](https://matthewbonanni.github.io/mallard/docs/examples/#wedge),
[`sphere_mach3`](https://matthewbonanni.github.io/mallard/docs/examples/#sphere-mach3),
[`mallard`](https://matthewbonanni.github.io/mallard/docs/examples/#mallard),
[`heated_duct`](https://matthewbonanni.github.io/mallard/docs/examples/#heated-duct),
[`average_outlet`](https://matthewbonanni.github.io/mallard/docs/examples/#average-outlet)
and [more](https://matthewbonanni.github.io/mallard/docs/examples/).

**Imposes** the full exterior state: velocity, pressure, temperature and
composition, nothing from the interior. For **supersonic inflow** this is
exactly right: all waves enter, and the upwind flux is that of the prescribed
state. For **subsonic inflow** it is over-specified: it also fixes the
pressure, which an outgoing acoustic wave should set, so it reflects acoustic
waves back into the domain. **Reversed flow** (flow leaving through it) still
sees the Riemann flux against the prescribed state; it is not an outlet.

| Key | Default | Meaning |
|---|---|---|
| `u` | required (not with `precursor`) | Velocity [m/s]: a vector, or a speed along `direction` |
| `direction` | inward normal | With a speed `u`: numbers or expressions of x, y, z, t, into the domain at every face and time |
| `frame` | `"relative"` | With [`[frame]`](sources.md#rotating-frame): `"absolute"` gives `u` in the laboratory frame; not with `nscbc` |
| `p`, `T` | required | Pressure and temperature |
| `X` / `Y`, `balance` | required for mixtures | Composition |
| `nscbc` | none | [Non-reflecting treatment](#nscbc-characteristic-boundaries) |
| `turbulence` | none | [Synthetic turbulence](#synthetic-turbulence-turbulence) |
| `precursor` | none | [A precursor's planes](#precursor-inflow-precursor) as the velocity, with `nscbc` |

**Use** for supersonic inflow, and subsonic inflow where reflections do not
matter (short runs, inflow far from the region of interest). Otherwise add
`nscbc` (a partially non-reflecting inlet that relaxes toward this state), or
use `inlet_stagnation` (reservoir-fed) or `inlet_mass_flow` (given mass flow).

**Pitfall:** the mass flow follows the velocity, not the density: when heat
release raises the pressure, the inlet keeps its velocity and lets mass
through at the prescribed density. `inlet_mass_flow` holds the mass flow
([figure below](#inlet_mass_flow)).

Design notes: [inlets](../design/inlets.md); theory:
[weak imposition](../theory/boundaries_sources.md#weak-imposition).

### `inlet_stagnation`

```toml
[[boundaries]]
name = "inlet"
type = "inlet_stagnation"
p0 = 2.0e5
T0 = 600.0
# direction = [1.0, 0.2]       # default: the inward normal of each face
# X = { O2 = 0.21, N2 = 0.79 } # mixtures
```

*Used in:*
[`nozzle`](https://matthewbonanni.github.io/mallard/docs/examples/#nozzle).

**Imposes** the stagnation pressure `p0` and temperature `T0`, the flow
direction and the composition: the domain is fed from a reservoir. The one
outgoing acoustic wave of subsonic inflow comes from the interior and sets
the speed, and the inflow state lies on the isentrope through (`T0`, `p0`).
Mixtures use their own `h(T)` and `s(T, p)`, not a constant `gamma`.

![The stagnation inlet: what it imposes and what it takes from the interior](../images/guide/inlet_stagnation-light.svg#gh-light-mode-only)
![The stagnation inlet: what it imposes and what it takes from the interior](../images/guide/inlet_stagnation-dark.svg#gh-dark-mode-only)

| Key | Default | Meaning |
|---|---|---|
| `p0`, `T0` | required | Stagnation pressure and temperature |
| `direction` | inward normal | Flow direction (numbers or expressions of x, y, z, t); must point into the domain at every face and time |
| `X` / `Y`, `balance` | required for mixtures | Composition |
| `nscbc` | none | [Non-reflecting treatment](#nscbc-characteristic-boundaries): the stagnation pressure relaxes toward `p0` ([below](#stagnation-and-mass-flow-inlets-with-nscbc)) |

![Nozzle: Mach number, pressure and stagnation pressure against the quasi-one-dimensional solution](../images/guide/nozzle_validation-light.svg#gh-light-mode-only)
![Nozzle: Mach number, pressure and stagnation pressure against the quasi-one-dimensional solution](../images/guide/nozzle_validation-dark.svg#gh-dark-mode-only)

*`examples/nozzle`: a converging-diverging nozzle fed at `p0`, `T0` with a
normal shock in the diverging part, against the quasi-one-dimensional
solution: choked mass flow within 0.2%, the shock within two cells.*

**Use** for nozzles, ducts and intakes fed from a plenum, where the mass flow
(and choking) is part of the solution.

Pitfalls:

- The inlet is for subsonic inflow. Supersonic inflow keeps the interior
  speed: start such runs from a field that is subsonic at the inlet, or use
  `inlet_state`.
- **Reversed flow:** where the interior pressure exceeds `p0` (a start-up
  transient, a back pressure above `p0`), the inlet sees the reservoir at rest
  and lets the flow out against `p0`; it does not hold a mass flow.
- It reflects acoustic waves: a fixed `p0` sends back `(1 - M) / (1 + M)` of
  a wave (82% at M = 0.1). Add `nscbc` where reflections matter.

**Not supported (yet):** `turbulence`, planned in
[#565](https://github.com/MatthewBonanni/mallard/issues/565).

Design notes: [inlets](../design/inlets.md).

### `inlet_mass_flow`

```toml
[[boundaries]]
name = "inlet"
type = "inlet_mass_flow"
mdot = 0.02                 # kg/s through the whole entry (2D: per unit depth)
T = 300.0
# profile = "1 - (y / 0.05)^2"  # shape of the mass flux along the inlet
# mass_flux = 20.0             # or the flux itself [kg/(m^2 s)]: a number, an expression or a vector
# direction = [1.0, 0.0]       # default: the inward normal of each face
# X = { O2 = 0.21, N2 = 0.79 } # mixtures
```

*Used in:*
[`heated_duct`](https://matthewbonanni.github.io/mallard/docs/examples/#heated-duct),
[`channel_inlet`](https://matthewbonanni.github.io/mallard/docs/examples/#channel-inlet),
[`channel_inlet_data`](https://matthewbonanni.github.io/mallard/docs/examples/#channel-inlet-data),
[`pulsed_jet`](https://matthewbonanni.github.io/mallard/docs/examples/#pulsed-jet).

**Imposes** the mass flux, the temperature, the flow direction and the
composition, whatever the density at the inlet does: the usual inflow of
combustors and jets, where heat release or compression downstream changes the
density there. The acoustic wave leaving through the inlet sets the
pressure, and the density follows. The face flux is the physical flux of that
boundary state, so the mass entering is exactly the target (`inlet_state`
fixes the velocity instead, and its mass flow drifts with the inlet density).

![The mass-flow inlet: what it imposes and what it takes from the interior](../images/guide/inlet_mass_flow-light.svg#gh-light-mode-only)
![The mass-flow inlet: what it imposes and what it takes from the interior](../images/guide/inlet_mass_flow-dark.svg#gh-dark-mode-only)

| Key | Default | Meaning |
|---|---|---|
| `mass_flux` or `mdot` | one required | Mass flux `rho u . n_in` [kg/(m^2 s)] (a number or expression of x, y, z, t, or a vector, which gives the direction too), or the total mass flow through the entry's faces [kg/s; per unit depth in 2D, per radian in axisymmetric runs] (a number or expression of t, non-negative) |
| `profile` | uniform | With `mdot`: the shape of the mass flux along the inlet (an expression of x, y, z, t, non-negative), scaled to `mdot` at every stage |
| `T` | required | Inflow temperature |
| `direction` | inward normal | Flow direction (numbers or expressions of x, y, z, t); must point into the domain at every face and time; not with a `mass_flux` vector |
| `X` / `Y`, `balance` | required for mixtures | Composition |
| `nscbc` | none | [Non-reflecting treatment](#nscbc-characteristic-boundaries): the mass flux relaxes toward its target ([below](#stagnation-and-mass-flow-inlets-with-nscbc)) |

![A closed duct fed through a mass-flow inlet and heated: the mass in the duct grows by exactly mdot t, while inlet_state's drifts](../images/guide/mass_flow_held-light.svg#gh-light-mode-only)
![A closed duct fed through a mass-flow inlet and heated: the mass in the duct grows by exactly mdot t, while inlet_state's drifts](../images/guide/mass_flow_held-dark.svg#gh-dark-mode-only)

*`examples/heated_duct` (`closed.toml`): a duct closed at the far end and
heated in its middle. The pressure rises and the inlet density with it (by
45%); the mass in the duct grows by `mdot t` to 1e-14, while `inlet_state` at
the same initial mass flux (`closed_upt.toml`) holds its pressure and lets the
gas back out.*

![Steady heated duct: pressure, velocity and temperature against Rayleigh flow](../images/guide/heated_duct-light.svg#gh-light-mode-only)
![Steady heated duct: pressure, velocity and temperature against Rayleigh flow](../images/guide/heated_duct-dark.svg#gh-dark-mode-only)

*`examples/heated_duct` (`input.toml`): the same duct open to a 1 bar outlet,
fed at 100 kg/(m^2 s) and heated between x = 0.4 and 0.6 m, against Rayleigh
flow: the inlet pressure the flow needs within 1e-5, the exit temperature
within 1e-6.*

**Use** for combustors, jets and any inflow whose mass flow is given.

**A mass flow or profile that depends on `t`.** `mdot` may be an expression
of `t` (not of `x`, `y`, `z`: it is a total; its shape across the inlet is the
`profile`), and so may the `profile`. Either is evaluated on the device at
every Runge-Kutta stage, and the faces carry exactly `mdot(t)`, the same on
any number of ranks. A jet pulsating at 200 Hz whose peak also sweeps across
the inlet:

```toml
[[boundaries]]
name = "inlet"
type = "inlet_mass_flow"
mdot = "0.02 * (1 + 0.3 * sin(2 * pi * 200 * t))"       # kg/s: 30% pulsation
profile = "1 + 0.8 * sin(2 * pi * 100 * t) * y / 0.05"  # tilts back and forth at 100 Hz
T = 300.0
```

`mdot` and the profile must stay non-negative at every face and time: a run
where either turns negative stops at the next progress check, with the time
and value (and the face, for the profile).

Pitfalls:

- The inlet is for subsonic inflow: it takes the pressure from the
  interior. For supersonic inflow use `inlet_state`.
- `mdot` is divided among the entry's faces by their areas (times `profile`);
  in 2D it is per unit depth.
- A `profile` of `t` moves the flow across the inlet, not its total: the
  total is `mdot`, renormalized at every stage. For a total that changes in
  time, make `mdot` an expression of `t`.
- It reflects acoustic waves: a fixed mass flux sends back
  `(1 - gamma M) / (1 + gamma M)` of a wave (75% at M = 0.1). Add `nscbc`
  where reflections matter; the mass entering then follows the waves and
  equals `mdot t` only on average.

**Not supported (yet):** `turbulence`, planned in
[#565](https://github.com/MatthewBonanni/mallard/issues/565).

### Stagnation and mass-flow inlets with `nscbc`

```toml
[[boundaries]]
name = "inlet"
type = "inlet_mass_flow"     # or inlet_stagnation with p0, T0
mdot = 0.02
T = 300.0
nscbc = { L = 0.2 }          # a length of the domain [m]; sigma = 0.25 by default
```

An [`nscbc`](#nscbc-characteristic-boundaries) table makes either inlet
partially non-reflecting, as it does `inlet_state`: an acoustic wave reaching
the inlet leaves the domain through it, and the inlet holds its target on
average, at the rate `K = sigma c (1 - M^2) / L`. Use it for combustor LES
fed at a given mass flow or from a plenum, where acoustic waves of the flame
or of the outlet must not bounce back from the inlet.

- **`inlet_mass_flow`**: the incoming wave relaxes the normal velocity toward
  the one that carries the target mass flux at the face's density. The face
  takes the temperature `T`, the `direction` and the composition.
- **`inlet_stagnation`**: the incoming wave relaxes the face's pressure
  toward the pressure of the isentrope through (`T0`, `p0`) at its speed, so
  that the stagnation pressure relaxes toward `p0`. The face takes the
  `direction`, the composition, and the temperature of `T0` at its speed, so
  its total enthalpy is exactly that of `T0`.

The keys are those of [`nscbc`](#nscbc-characteristic-boundaries) but
`sigma_T` and `sigma_t` (temperature and direction are imposed). In a duct
started at a third of its inflow, either inlet reaches its target to 1e-6
or better. A pulse leaving through the inlet at M = 0.1 reflects 0.2% with
`sigma = 0`, against 74 to 80% without `nscbc`
([validation](../design/nscbc.md#stagnation-and-mass-flow-inlets)).

Pitfalls:

- **The mass flow is held on average.** Waves leaving through the inlet move
  its mass flux, as they move an `nscbc` outlet's pressure; over times long
  against `1 / K` the mass flux is the target. A closed duct no longer gains
  exactly `mdot t`.
- **The stagnation inlet corrects its speed slowly.** A velocity error `du`
  moves the stagnation pressure by only `rho u du`, so the inlet's speed
  settles at about `K M`, not `K`: at low Mach numbers, raise `sigma` or
  shorten `L` if the mass flow must settle quickly.
- **Subsonic inflow only.** Neither inlet imposes a supersonic state; use
  `inlet_state` for supersonic inflow.
- **`sigma`.** As for outlets, `sigma = 0` lets the mean drift; large values
  approach the inlet without `nscbc`, and reflect.

## Outlets

### `outlet_pressure`

```toml
[[boundaries]]
name = "outlet"
type = "outlet_pressure"
p = 101325.0
```

*Used in:*
[`wedge`](https://matthewbonanni.github.io/mallard/docs/examples/#wedge),
[`nozzle`](https://matthewbonanni.github.io/mallard/docs/examples/#nozzle),
[`heated_duct`](https://matthewbonanni.github.io/mallard/docs/examples/#heated-duct),
[`average_outlet`](https://matthewbonanni.github.io/mallard/docs/examples/#average-outlet),
[`forced_inlet`](https://matthewbonanni.github.io/mallard/docs/examples/#forced-inlet)
and [more](https://matthewbonanni.github.io/mallard/docs/examples/).

**Imposes** the pressure `p` on subsonic faces (the incoming acoustic wave),
with the velocity and temperature of the interior (the other waves leave);
supersonic faces take the interior state (all waves leave). **Reversed flow**
(subsonic backflow) re-enters at the interior's temperature and velocity at
the pressure `p`, unless [`backflow`](#backflow-re-entering-flow) gives it a
temperature of its own.

| Key | Default | Meaning |
|---|---|---|
| `p` | required | Back pressure (a number or an expression; with `average`, of `t` only) |
| `average` | `false` | [Area-averaged pressure](#average-area-averaged-pressure) instead of a local one |
| `nscbc` | none | [Non-reflecting treatment](#nscbc-characteristic-boundaries) |
| `convective` | none | With `nscbc`: [convective outflow](#convective-convective-outflow) of the incoming wave at `speed` |
| `backflow` | none | [Re-entering flow](#backflow-re-entering-flow) at the stagnation temperature `T` |

**Use** for subsonic outflow; add `nscbc` where acoustic reflections matter
(long runs of low-Mach flows, combustors), `average` where part of the outlet
is supersonic.

Pitfalls:

- Without `nscbc` it reflects acoustic waves (97–99% of a pulse).
- A uniform `p` across a profile that should carry a pressure gradient (a
  swirling or curved outflow) distorts the flow upstream: use `average`.
- Without `backflow`, flow that re-enters keeps the velocity and temperature
  it had inside: nothing about what lies beyond the outlet enters with it.


#### `average`: area-averaged pressure

```toml
[[boundaries]]
name = "outlet"
type = "outlet_pressure"
p = 1.0e5
average = true
```

*Used in:*
[`average_outlet`](https://matthewbonanni.github.io/mallard/docs/examples/#average-outlet).

On subsonic faces, the local pressure is shifted by one number, updated every
stage, so that its area average over the outlet's faces is `p`; the transverse
profile is kept (with `p >= 1e-3` of the local pressure). Supersonic faces
take the interior state. Use it where an outlet mixes subsonic and supersonic
faces or carries a pressure profile.

With `nscbc`, each face of the characteristic outlet relaxes its incoming
wave by the outlet's area-averaged pressure error, `-K (p_average - p)`,
instead of its own: the outlet holds its mean pressure without forcing the
transverse profile toward `p`.

*`examples/average_outlet`: a Mach 1.7 core between Mach 0.4 streams; the
outlet's area-averaged pressure stays within 0.05% of `p` while the pressure
varies by 6% across it, where a local outlet (`local.toml`) ends 2% above `p`
(`check_average_outlet.py`).*

The average is an exact sum over all
ranks (in fixed point), so results do not depend on the rank count. Not with gas
mixtures (planned in [#565](https://github.com/MatthewBonanni/mallard/issues/565)).

#### `convective`: convective outflow

```toml
[[boundaries]]
name = "outlet"
type = "outlet_pressure"
p = 101325.0
nscbc = { L = 1.0 }
convective = { speed = 10.0 }  # speed at which structures leave [m/s]
```

*Used in:* no example yet.

With `nscbc`, the incoming acoustic wave `w- = p - rho c u_n` of each face
is carried out of the domain at `speed`, `dw-/dt + speed dw-/dn = -K (p -
p_target)`, instead of being held at the target with the transverse terms
weighed by `beta`: the face's `w-` follows the boundary cell's, a cell's
distance behind, so a vortex or a hot spot that crosses the outlet at
`speed` takes its pressure and velocity with it rather than meeting a fixed
pressure. The relaxation `K` of `nscbc` (`L`, `sigma`) still holds the mean
pressure at `p`.

| Key | Default | Meaning |
|---|---|---|
| `speed` | required | Speed at which structures cross the outlet (a positive number): the mean outflow velocity |

**Use** for LES wakes and jets whose eddies reach the outlet. Pitfalls:

- `convective` replaces the transverse terms: `beta` is an error with it.
- A `speed` far from the actual crossing speed lags or leads the eddies and
  reflects part of them.

#### `backflow`: re-entering flow

```toml
[[boundaries]]
name = "outlet"
type = "outlet_pressure"
p = 101325.0
backflow = { T = 300.0 }  # stagnation temperature of the flow that re-enters [K]
```

*Used in:* no example yet.

On faces where the flow re-enters (the interior's normal velocity points
into the domain), the outlet becomes an inlet from a reservoir at rest at
the back pressure (with `average`, each face's shifted pressure) and the
stagnation temperature `T`, flowing in along the inward normal: the
entering gas has that stagnation pressure and temperature and no tangential
velocity, and its speed is the one at which its pressure meets the
interior's outgoing acoustic wave (`p + rho c u_n`, continuous across the
contact with the interior), so it slows to rest where the interior's
pressure reaches the back pressure. Faces where the flow leaves are the
outlet's without `backflow`, bit for bit. With `nscbc`, the incoming
acoustic wave still sets the pressure and normal velocity, and the
re-entering gas takes the stagnation temperature `T` and no tangential
velocity (instead of the exterior's).

With gas mixtures, the re-entering gas has the backflow's composition, on
the isentrope of that mixture (its `h(T)` and entropy at each temperature),
and each species flux through a face takes the backflow's mass fractions
where the face's mass flux enters and the interior's where it leaves.

```toml
backflow = { T = 300.0, X = { O2 = 0.21, N2 = 0.79 } }  # ambient air re-enters
```

| Key | Default | Meaning |
|---|---|---|
| `T` | required | Stagnation temperature of the flow that re-enters (a number) |
| `X` or `Y` | required with species mixtures | Composition of the flow that re-enters: mole or mass fractions by species, constants (flamelet gases: `Z` and `C`, as at inlets) |

**Use** where a recirculation or a vortex can reach the outlet: wakes, jets
and plumes into a box, flames near the exit. The re-entering flow has to be
pushed in against the back pressure, which loses its dynamic head, instead of
coming in as it was inside, and it comes in at the temperature of what lies
beyond the outlet (ambient air behind a hot exhaust) rather than its own.

Pitfalls:

- `backflow` sets what re-enters; it does not stop the flow from
  re-entering. Move the outlet downstream, or add a sponge, if the
  recirculation should not reach it at all.
- With gas mixtures the composition is one composition for the whole
  outlet: no expressions of `x`, `y`, `z` or `t`, and no `balance`.

### `outlet_mass_flow`

```toml
[[boundaries]]
name = "bleed"
type = "outlet_mass_flow"
mdot = 0.05                     # total mass flow out [kg/s]; or mass_flux [kg/(m^2 s)]
# profile = "1 - (y / 0.05)^2"  # shape of the mass flux along the outlet
```

*Used in:* no example yet.

**Imposes** the mass flux out of the domain, `rho u . n`, on subsonic faces
(the incoming acoustic wave), with the entropy, composition and tangential
velocity of the interior (the other waves leave): the pressure is the one at
which the interior's outgoing acoustic wave (`p + rho c u_n`) carries that
mass flux, so it rises or falls with the flow arriving. The face's flux is
the physical flux of that state, so exactly the target leaves through every
subsonic face, whatever the density there. Supersonic faces take the
interior state (nothing can be imposed). A flux beyond the largest the
interior's wave can carry takes the pressure of that largest flux, still at
the target.

| Key | Default | Meaning |
|---|---|---|
| `mass_flux` | `mass_flux` or `mdot` required | Mass flux out of the domain [kg/(m^2 s)], non-negative: a number or an expression of x, y, z, t |
| `mdot` | | Total mass flow out through the entry's faces [kg/s; per unit depth in 2D, per radian in axisymmetric runs]: a number or an expression of `t` |
| `profile` | uniform | With `mdot`: the shape of the mass flux along the outlet, rescaled to `mdot` at every stage |

`mdot` is divided among the faces as at [`inlet_mass_flow`](#inlet_mass_flow).

**Use** where the flow leaving a boundary is set by what lies beyond it: a
bleed or a suction slot that draws a known flow, the branch of a duct split,
a pump. Where the pressure beyond is known instead, use `outlet_pressure`.

Pitfalls:

- Something else has to set the pressure level: with mass-flow boundaries
  only (an `inlet_mass_flow` and an `outlet_mass_flow` of the same flow),
  the mass in the domain is fixed but nothing fixes the pressure, which
  drifts with any imbalance.
- Drawing more than the flow can supply (more than enters, for a long time)
  empties the domain: the pressure drops until the outlet chokes.

**Not supported (yet):** `nscbc` and `backflow`
([#565](https://github.com/MatthewBonanni/mallard/issues/565)).

Theory: [mass-flow outlets](../theory/boundaries_sources.md#stagnation-and-mass-flow-inlets).

### `outlet_extrapolation`

```toml
[[boundaries]]
name = "outlet"
type = "outlet_extrapolation"
```

*Used in:*
[`shu_osher`](https://matthewbonanni.github.io/mallard/docs/examples/#shu-osher),
[`riemann_2d`](https://matthewbonanni.github.io/mallard/docs/examples/#riemann-2d),
[`riemann_2d_quads`](https://matthewbonanni.github.io/mallard/docs/examples/#riemann-2d-quads),
[`double_mach`](https://matthewbonanni.github.io/mallard/docs/examples/#double-mach),
[`explosion_3d`](https://matthewbonanni.github.io/mallard/docs/examples/#explosion-3d)
and [more](https://matthewbonanni.github.io/mallard/docs/examples/).

**Imposes** nothing: the exterior state is the solution translated from
inside the domain (the reconstructed state on the image face one cell
inward), so every wave leaves without a reference state. Exact for supersonic
outflow.

**Use** for supersonic outflow, and to let waves leave a box in short runs
(shock tubes, blasts).

Pitfalls:

- Subsonic outflow has nothing to fix its pressure, which drifts in long runs:
  use `outlet_pressure` (with `nscbc`).
- **Reversed flow** takes the interior state in as well, unconstrained.

Theory: [transmissive boundaries](../theory/boundaries_sources.md#transmissive-boundaries).

## Other

### `farfield`

```toml
[[boundaries]]
name = "farfield"
type = "farfield"
u = [0.5, 0.0]               # free stream, a vector
p = 1.0
T = 1.0
# X = { O2 = 0.21, N2 = 0.79 }  # gas mixtures: the free stream's composition
```

*Used in:*
[`sphere_mach3`](https://matthewbonanni.github.io/mallard/docs/examples/#sphere-mach3),
[`ellipsoid`](https://matthewbonanni.github.io/mallard/docs/examples/#ellipsoid),
[`sphere_axisymmetric`](https://matthewbonanni.github.io/mallard/docs/examples/#sphere-axisymmetric),
[`pulsed_jet`](https://matthewbonanni.github.io/mallard/docs/examples/#pulsed-jet),
[`cylinder`](https://matthewbonanni.github.io/mallard/docs/examples/#cylinder)
and [more](https://matthewbonanni.github.io/mallard/docs/examples/).

**Imposes** a characteristic free stream: the outgoing Riemann invariant
comes from the interior and the incoming one from the free stream, entropy and
tangential velocity from the upwind side; supersonic faces take the free
stream (inflow) or the interior (outflow). It works for inflow, outflow and
tangential flow alike and lets waves leave.

With gas mixtures the free stream has its own composition (`X` or `Y`, one
for the whole boundary) and its own ratio of specific heats. Each Riemann
invariant then belongs to its side's gas, and the pressure and normal velocity
at the face are those where the two meet across the contact between the
gases: a free stream at the interior's pressure and velocity enters (or the
interior leaves) without a pressure wave, whatever the two temperatures and
compositions. Inflow carries the free stream's composition.

**Use** on the outer boundary of external flows (airfoils, cylinders,
spheres), well away from the body.

**Pitfall:** it assumes a uniform free stream; a wake or a lifting body's
circulation reaching the boundary reflects. Place it far enough away.

Theory: [far field](../theory/boundaries_sources.md#far-field).

### `symmetry`

```toml
[[boundaries]]
name = "bottom"
type = "symmetry"
```

*Used in:*
[`sod`](https://matthewbonanni.github.io/mallard/docs/examples/#sod),
[`shu_osher`](https://matthewbonanni.github.io/mallard/docs/examples/#shu-osher),
[`double_mach`](https://matthewbonanni.github.io/mallard/docs/examples/#double-mach),
[`wedge`](https://matthewbonanni.github.io/mallard/docs/examples/#wedge),
[`explosion_3d`](https://matthewbonanni.github.io/mallard/docs/examples/#explosion-3d)
and [more](https://matthewbonanni.github.io/mallard/docs/examples/).

**Imposes** zero normal velocity and zero normal gradients (the ghost mirrors
the interior); under gravity it continues the hydrostatic pressure.

**Use** for symmetry planes, slip walls, and the axis (y = 0) of axisymmetric
runs, where it is required.

### `dirichlet`

```toml
[[boundaries]]
name = "top"
type = "dirichlet"
rho = "8.0"                       # expressions of x, y, z, t
u = ["7.1447096811216", "-4.125"]
p = "116.5"
```

*Used in:*
[`shu_osher`](https://matthewbonanni.github.io/mallard/docs/examples/#shu-osher),
[`double_mach`](https://matthewbonanni.github.io/mallard/docs/examples/#double-mach),
[`noh_axisymmetric`](https://matthewbonanni.github.io/mallard/docs/examples/#noh-axisymmetric).

**Imposes** the exterior state, evaluated at each face center at every stage;
nothing comes from the interior.

**Use** for exact and manufactured solutions, and moving shocks along a
boundary.

**Pitfall:** like `inlet_state`, it is over-specified wherever the flow is
subsonic.

### Periodic

Periodic zones are not a `[[boundaries]]` type: a `[[periodic]]` entry joins
two zones, and their faces become interior faces. Every scheme sees the seam
as the inside of the domain; the zones take no `[[boundaries]]` entry, and a
fully periodic mesh needs no `[[boundaries]]` at all.

```toml
# Translational: zone B is zone A moved by translation
[[periodic]]
zones = ["left", "right"]
translation = [1.0, 0.0]
```

```toml
# Rotational: a 30 degree sector about the z axis
[[periodic]]
zones = ["side_a", "side_b"]
angle = 30.0
axis = [0.0, 0.0, 1.0]
```

*Used in:*
[`rotational_sector`](https://matthewbonanni.github.io/mallard/docs/examples/#rotational-sector),
[`turbulent_hot_spot_2d`](https://matthewbonanni.github.io/mallard/docs/examples/#turbulent-hot-spot-2d),
[`poiseuille_pipe`](https://matthewbonanni.github.io/mallard/docs/examples/#poiseuille-pipe),
[`moving_heaters`](https://matthewbonanni.github.io/mallard/docs/examples/#moving-heaters),
[`vortex_ring_3d`](https://matthewbonanni.github.io/mallard/docs/examples/#vortex-ring-3d)
and [more](https://matthewbonanni.github.io/mallard/docs/examples/).

Rules: zone B must match zone A node for node (to 1e-6 of the zones' shortest
edge) after the translation or rotation, and a node without a partner is
reported with its coordinates; each periodic direction needs at least 3
cells; each zone joins one pair at most; a mesh takes at most one distinct
rotation. Details and rotational periodicity:
[Meshes](meshes.md#periodic-boundaries); keys:
[`[[periodic]]`](../input.md#periodic).

## Options

### `nscbc`: characteristic boundaries

```toml
[[boundaries]]
name = "outlet"
type = "outlet_pressure"
p = 101325.0
nscbc = { L = 0.1 }        # a length of the domain [m]; sigma = 0.25 by default
```

*Used in:*
[`forced_inlet`](https://matthewbonanni.github.io/mallard/docs/examples/#forced-inlet),
[`pulsed_jet`](https://matthewbonanni.github.io/mallard/docs/examples/#pulsed-jet),
[`channel_inflow_retau180`](https://matthewbonanni.github.io/mallard/docs/examples/#channel-inflow-retau180),
[`turbulent_inflow_duct`](https://matthewbonanni.github.io/mallard/docs/examples/#turbulent-inflow-duct),
[`precursor_channel`](https://matthewbonanni.github.io/mallard/docs/examples/#precursor-channel)
and [more](https://matthewbonanni.github.io/mallard/docs/examples/).

`nscbc` makes `outlet_pressure` and the inlets Navier–Stokes characteristic
boundary conditions, partially non-reflecting (Poinsot & Lele 1992, with the
transverse terms of Lodato et al. 2008): outgoing waves leave, and the
incoming acoustic wave relaxes toward the type's target: the pressure `p` at
an outlet, the normal velocity `u` of `inlet_state`, the stagnation pressure
`p0` of `inlet_stagnation` and the mass flux of `inlet_mass_flow`
([above](#stagnation-and-mass-flow-inlets-with-nscbc)). `inlet_state`
imposes temperature and tangential velocity (or relaxes them with
`sigma_T`, `sigma_t`); supersonic inflow there imposes the target state.
Supersonic outflow takes the interior's.

![Waves at a characteristic outlet and inlet: outgoing waves leave, incoming ones relax toward the targets](../images/guide/characteristic-light.svg#gh-light-mode-only)
![Waves at a characteristic outlet and inlet: outgoing waves leave, incoming ones relax toward the targets](../images/guide/characteristic-dark.svg#gh-dark-mode-only)

*`u` carries entropy, vorticity and species; `u ± c` are the acoustic waves.*

| Key | Default | Meaning |
|---|---|---|
| `L` | required | A length of the domain, setting the relaxation rate `K = sigma c (1 - M^2) / L` |
| `sigma` | 0.25 | Relaxation coefficient; 0 lets the mean drift, large values approach a fixed pressure (velocity) |
| `beta` | local Mach (outlet); 0 (inlets) | Weight of the transverse terms, 0 to 1 |
| `sigma_T`, `sigma_t` | imposed | `inlet_state` only: relax temperature and tangential velocity instead of imposing them |

The table may also be a sub-table:

```toml
[[boundaries]]
name = "inlet"
type = "inlet_state"
u = [50.0, 0.0]
p = 101325.0
T = 300.0

[boundaries.nscbc]
L = 2.4e-3
sigma = 0.25
```

A wave of frequency `omega` is reflected by `1 / sqrt(1 + (2 omega / K)^2)`.
Restart files carry each face's state, so restarted runs continue bitwise.

Pitfalls:

- **Reversed flow at outlets.** Eddies leaving through the outlet may reverse
  the flow in its last cells; such faces drop their transverse terms and take
  the entropy of the exterior state, and `beta = 0` is more robust (the
  `channel_inflow_retau180` example).
- **`beta` on inlets.** The transverse terms hold an inlet's normal velocity
  off its target by `beta T- / (K rho c)`, so inlets leave them out by
  default. A nonzero `beta` there fails where the target varies along the
  inlet: at a step in velocity, as between two streams, `T-` grows as the
  inverse of the cell size, and the step smears into spurious velocities.
- **Viscous terms** treat characteristic faces like `outlet_extrapolation`
  (zero normal gradients).

**Not supported (yet):** `nscbc` on walls, planned in
[#565](https://github.com/MatthewBonanni/mallard/issues/565).

Design notes: [characteristic boundaries and sponges](../design/nscbc.md);
theory: [characteristic boundaries](../theory/boundaries_sources.md#characteristic-boundaries).

### Synthetic turbulence (`turbulence`)

```toml
[[boundaries]]
name = "left"
type = "inlet_state"
u = [1.0, 0.0, 0.0]
p = 17.857
T = 1.0
nscbc = { L = 6.0 }

[boundaries.turbulence]
reynolds_stress = [0.01, 0.01, 0.01, 0.0, 0.0, 0.0]   # R_xx, R_yy, R_zz, R_xy, R_xz, R_yz
length_scale = 0.25
```

*Used in:*
[`channel_inflow_retau180`](https://matthewbonanni.github.io/mallard/docs/examples/#channel-inflow-retau180),
[`turbulent_inflow_duct`](https://matthewbonanni.github.io/mallard/docs/examples/#turbulent-inflow-duct),
[`volvo_bluff_body`](https://matthewbonanni.github.io/mallard/docs/examples/#volvo-bluff-body).

An `inlet_state` with a `[boundaries.turbulence]` table adds turbulence to
its velocity: the digital filter of Klein, Sadiki & Janicka (2003), with given
Reynolds stresses and integral length scales, bitwise the same on any number
of ranks and across restarts. With `nscbc` the turbulence is the target the
characteristic inlet relaxes toward, and acoustic waves leave through it;
without, each face imposes its own state (`p`, `T` and the velocity at that
instant), exact for supersonic inflow and reflecting for subsonic inflow, as
`inlet_state` always is. Gas mixtures take the inlet's composition either way.

![A duct with a turbulent characteristic inlet, a characteristic outlet, periodic in y and z](../images/guide/domain_turbulent_inflow_duct-light.svg#gh-light-mode-only)
![A duct with a turbulent characteristic inlet, a characteristic outlet, periodic in y and z](../images/guide/domain_turbulent_inflow_duct-dark.svg#gh-dark-mode-only)

| Key | Default | Meaning |
|---|---|---|
| `reynolds_stress` | required (or `profile`) | `[R_xx, R_yy, R_zz, R_xy, R_xz, R_yz]` (2D: `[R_xx, R_yy, R_xy]`), numbers or expressions |
| `profile` | — | Instead of `u` and `reynolds_stress`: the statistics of a precursor run, the name of a `[[boundaries.data]]` entry with the columns `MEAN_U_*` and `COV_U_*_U_*`, or a CSV of plane averages (`mallard post average --homogeneous`, which describes its coordinates and units) |
| `length_scale` | required | Integral length: one number, one per direction, or one list per component |
| `convection_velocity` | mean inflow speed (at `t = 0`) | `U_c` of Taylor's hypothesis |
| `seed` | 1 | Random seed |
| `zero_net_flux` | `true` | Remove the area mean of the normal fluctuation (no plane acoustic wave) |
| `points_per_length` | 6 | Generator grid points per smallest integral length |
| `solenoidal` | `false` | Divergence-free fluctuations: the curl of a filtered vector potential |

**Divergence-free fluctuations.** The digital filter draws each velocity
component independently, so its field is not solenoidal. A low-Mach flow
keeps only the solenoidal part: of isotropic turbulence, half the energy in
2D (u′ × 0.71) and a third less in 3D (× 0.82) arrive, and the rest leaves
as pressure fluctuations next to the inlet. With `solenoidal = true` the
fluctuations are the curl of a filtered vector potential (a stream function
in 2D), with the streamwise derivative from Taylor's hypothesis, so the
`reynolds_stress` you give is the one that enters, with no over-specification:

```toml
[boundaries.turbulence]
reynolds_stress = [0.01, 0.01, 0.01, 0.0, 0.0, 0.0]
length_scale = 0.25
solenoidal = true
```

`length_scale` is then one number or one per direction (the components of a
curl cannot have their own): each velocity component's longitudinal integral
scale along its own direction. The transverse scales follow from continuity,
half the longitudinal one in isotropic 3D turbulence. The field is exactly
divergence-free for a uniform isotropic `reynolds_stress` and one length;
anisotropic stresses and lengths are imposed by rescaling the components,
which leaves a divergence of the order of the anisotropy. Its cost is
negligible against the flow solver's, as the default's is. Everything else (statistics from a `profile`, a mean of `t`,
determinism across ranks and restarts) is as without it.

**A mean that depends on `t`.** `u` may be an expression of `t`: the
fluctuations are added on the device, at every stage, to the mean evaluated
there, like any other inlet of `t`. The Reynolds stresses and length scales
are those of the fluctuations alone, set at setup in `x`, `y`, `z`; they do
not follow the mean. The convection velocity of Taylor's hypothesis sets the
time between the generator's planes, so it stays fixed: by default the mean
inflow speed at `t = 0`. Set `convection_velocity` when the mean starts at
rest or changes widely. A ramped inlet with turbulence:

```toml
[[boundaries]]
name = "left"
type = "inlet_state"
u = ["10 * min(t / 0.01, 1)", 0.0, 0.0]   # from rest to 10 m/s over 10 ms
p = 1.0e5
T = 300.0
nscbc = { L = 1.0 }

[boundaries.turbulence]
reynolds_stress = [1.0, 0.5, 0.5, 0.0, 0.0, 0.0]   # (1 m/s)^2 streamwise from the start
length_scale = 0.01
convection_velocity = 10.0   # the mean at t = 0 is 0, so give it
```

**Statistics from a precursor.** `profile` takes the mean velocity and the
Reynolds stresses from the plane averages of a precursor run, the columns
`MEAN_U_X`, `MEAN_U_Y` (`MEAN_U_Z`) and `COV_U_X_U_X`, ... (an off-diagonal
covariance in either order, zero if missing) that `mallard post average
--statistics --homogeneous` writes. It names a [`[[boundaries.data]]`](#profiles-from-data)
entry of the inlet, read like any other: in the wall distance of a turned
inlet, in millimeters, rescaled to another thickness and velocity. Or it names
the file itself, read as such an entry with its defaults (the coordinates of
its metadata, else its first column, named `x`, `y`, `z` (`X`, `Y`, `Z`) or
like a local coordinate, with linear interpolation). `post average` records
each column's unit, so the entry may rescale a precursor's statistics with
`scale` and the precursor's own scales as `reference`, e.g. `reference =
{length = 1.0, velocity = 1.0}` for a channel of half height 1 m and bulk
velocity 1 m/s:

```toml
[boundaries.turbulence]
profile = "channel"              # the [[boundaries.data]] below
length_scale = 0.1

[[boundaries.data]]
name = "channel"
file = "inflow_profile.csv"      # a periodic channel's statistics in Y, from its wall at Y = 0
coordinates = ["Y"]
at = ["n_m"]                     # read at the inlet's wall distance: a channel at any position and angle
```

The inlet must be planar and normal to a coordinate axis. Examples:
`turbulent_inflow_duct`, `channel_inflow_retau180` (statistics from the
periodic channel via `profile`), `volvo_bluff_body`
([benchmark](https://matthewbonanni.github.io/mallard/validation/#synthetic-inflow)).

A precursor's own turbulence enters through
[`precursor`](#precursor-inflow-precursor), and a boundary layer's own
downstream turbulence through [`recycling`](#recycling-inflow-recycling).

### Precursor inflow (`precursor`)

```toml
# The precursor (a periodic channel): its velocity across the plane x = pi, every 0.05
[[probes]]
name = "inflow"
type = "plane"
start = [3.141592653589793, 0.0, 0.0]
end = [3.141592653589793, 2.0, 3.141592653589793]
n_points = [33, 49]
fields = ["U"]
sampling = "point"
format = "planes"
file = "planes"
time_interval = 0.05
```

```toml
# The main run: its inlet replays them
[[boundaries]]
name = "left"
type = "inlet_state"
p = 17.857
T = 1.0
nscbc = { L = 12.566 }

[boundaries.precursor]
planes = "../precursor/planes"
start_time = 40.0       # skip the precursor's spin-up
```

*Used in:*
[`precursor_channel`](https://matthewbonanni.github.io/mallard/docs/examples/#precursor-channel).

An `inlet_state` with `nscbc` and a `[boundaries.precursor]` table takes its
velocity (and, if asked, its temperature or density) from planes a precursor run wrote: a periodic channel, pipe or
boundary layer whose turbulence is in equilibrium. The turbulence enters with
the precursor's statistics, correlations and spectra, solenoidal, where
[synthetic turbulence](#synthetic-turbulence-turbulence) has only the
statistics it is given and sheds a third of its energy in the first eddy
turnovers. The precursor writes the planes with a
[plane probe](probes.md#planes-for-precursor-inflows) in `format = "planes"`;
the inlet loads them all at setup and, at every stage, interpolates them
bilinearly to its faces and linearly in time
([theory](../theory/les.md#precursor-inflow)).

![A precursor channel feeding a spatially developing one: mean and RMS velocity profiles at the inlet against the precursor's](../images/guide/precursor_inflow_profiles-light.svg#gh-light-mode-only)
![A precursor channel feeding a spatially developing one: mean and RMS velocity profiles at the inlet against the precursor's](../images/guide/precursor_inflow_profiles-dark.svg#gh-dark-mode-only)

| Key | Default | Meaning |
|---|---|---|
| `planes` | required | The directory of the plane files (a plane probe's `file`) |
| `start_time` | the first plane's time | The precursor's time at the run's `t = 0`: earlier planes are not read |
| `blend_time` | one plane spacing | Overlap when the run outlasts the record and loops over it (at most half the record; 0 jumps) |
| `mean_scale` | 1 | Factor on the record's time mean at each point |
| `fluctuation_scale` | 1 | Factor on the fluctuations about it |
| `translate` | `[0, 0, 0]` | Where the planes' points land on the inlet: a face at `x` reads the planes at `x - translate` |
| `rotate` | none | Turns the planes onto an inlet normal to no axis (or another axis): 2D an angle in degrees, counterclockwise; 3D `{axis = [x, y, z], angle = degrees}` or `{axes = [[...], [...], [...]]}`; the velocity turns with them |
| `pivot` | `[0, 0, 0]` | The center of `rotate` |
| `fields` | `["U"]` | What the planes set: the velocity `"U"`, and the temperature `"T"` or the density `"RHO"` |

- **Geometry.** The planes are normal to a coordinate axis, and so is the
  inlet unless `rotate` turns the planes onto it; the inlet may lie anywhere
  along its normal. The planes' point `q` lands at
  `x = R (q - pivot) + pivot + translate`, `R` the rotation: each face reads
  the planes at its center carried back, within half a spacing of their
  edges, and the planes' velocity turned by `R` is its target. The plane's grid may differ from both meshes: sample it at
  least as finely as the coarser of them. A plane across a periodic direction
  includes both ends of the period.
- **Time.** The planes must be evenly spaced: write them with
  `time_interval`, which lands on every output time. Keep the spacing small
  against the shortest time the main run resolves (a plane per cell's
  crossing time or finer); linear interpolation between planes too far apart
  filters the turbulence.
- **Loops.** A run longer than the record goes over it again, fading the
  record's end into its start over `blend_time` with weights that keep the
  variance of the fluctuations. A loop repeats the turbulence: for
  statistics, record longer than the main run's averaging window.
- **Velocity, and temperature or density.** The planes set the target
  velocity of the [characteristic inlet](#nscbc-characteristic-boundaries),
  and `u` is not given. `mean_scale` sets another bulk velocity,
  `fluctuation_scale` another turbulence intensity. With
  `fields = ["U", "T"]` (or `"RHO"`) the planes also set the target
  temperature (or density) of each face: the record's mean plus
  `fluctuation_scale` times its fluctuation, which carries a heated
  precursor's temperature fluctuations in. The inlet's `p` stays its own, and
  its `T` sets its gas constant; a density target is a temperature target
  `T = p / (R rho)` at the inlet's `p`. The precursor's plane probe must record
  the field (`fields = ["U", "T"]`). Single gases only: a mixture's inlet keeps
  its own `T`.
- **Memory.** Every plane is held on each device with inlet faces: 8 bytes ×
  components (one more with `T` or `RHO`) × points × planes (100 MB for 1,000 planes of 65 × 65 points in
  3D). Thin the record (`time_interval`) or the grid if that is too much.
- **Ranks, restarts and step graphs.** Every rank reads the same files and
  evaluates its own faces from the device's time: the run is bitwise the same
  on any number of ranks, the precursor's and the main run's partitions need
  not match, a restart continues bitwise, and the step graph captures it.
- **Before the precursor has run,** `mallard check` of the main run reports
  the inlet's planes as not yet written instead of failing.

Example: `precursor_channel`; design and validation in
[precursor_inflow.md](../design/precursor_inflow.md).

### Recycling inflow (`recycling`)

```toml
# A turbulent boundary layer on the wall "bottom": the velocity 8 thicknesses
# downstream, rescaled to the inlet's thickness, is the inlet's target
[[boundaries]]
name = "left"
type = "inlet_state"
p = 1.0
T = 1.0
nscbc = { L = 10.0 }

[boundaries.recycling]
distance = 8.0          # from the inlet to the recycling plane
thickness = 1.0         # the boundary layer's thickness (99%) at the inlet
```

An `inlet_state` with `nscbc` and a `[boundaries.recycling]` table takes its
target velocity from the flow inside the domain: each face reads the cell
containing its center moved `distance` into the domain along the inward
normal, at every stage, from the stage's own state. The inlet takes no `u`;
its `p` and `T` stay its own. The turbulence that reaches the plane comes
back in, so the inflow has the downstream flow's own structures, statistics
and spectra without a precursor run.

- **Rescaling.** Without `thickness` the plane's velocity is the target as
  it is: a fully developed flow (a duct or a channel) whose statistics do not
  change along it. With `thickness` the inlet is a boundary layer on one wall
  (`walls` names the zones, else every wall), and the plane's velocity is
  rescaled to that thickness, as in
  [Lund, Wu & Squires (1998)](../references.md#lund-1998): the plane's
  thickness `delta_r` is where the mean streamwise velocity of its rows (faces
  of equal wall distance, averaged across) first reaches 0.99 of the
  outermost row's; the friction velocities' ratio is
  `gamma = (delta_r / thickness)^(1/8)`; the mean and the fluctuations about
  it are read at the same `y+` (`gamma y`) near the wall and at the same
  `y / delta` (`y delta_r / thickness`) away from it, scaled by `gamma` (the
  streamwise mean as a velocity defect in the outer layer), and blended by
  Lund's weight. Keep the free stream above the layer at both planes.
- **Geometry.** The inlet is planar and normal to a coordinate axis, and the
  plane lies inside the domain. With `thickness` the inlet's faces form rows
  of equal wall distance, each with the same faces across (a structured inlet
  on one wall); a wall in 2D.
- **Distance.** Put the plane far enough downstream for the recycled
  turbulence to decorrelate from the inlet's, 8 to 10 thicknesses for a
  boundary layer, and well inside the domain.
- **Ranks, restarts and step graphs.** The targets depend only on the state:
  the run is bitwise the same on any number of ranks and across restarts. On
  several ranks the plane's velocities are summed over the ranks through the
  host, so the step graph is off.
- **Single gases only**; a gas mixture's inlet is an error.

## Inputs from older releases

Types renamed in 0.9.0 were removed in 0.10.0: a run with one stops, naming
the replacement. `mallard input upgrade old.toml > new.toml` rewrites them, keeping comments and layout
([inputs from older releases](input_files.md#inputs-from-older-releases)).

| Old | New |
|---|---|
| `upt` | `inlet_state` |
| `nscbc_inlet` | `inlet_state` with `nscbc` (its `L`, `sigma`, `beta`, `sigma_T`, `sigma_t` move into the table) |
| `p_out` | `outlet_pressure` |
| `p_out_average` | `outlet_pressure` with `average = true` |
| `nscbc_outlet` | `outlet_pressure` with `nscbc` (its `L`, `sigma`, `beta` move into the table) |
| `extrapolation` | `outlet_extrapolation` |

## Pitfalls

- **Reflections.** `outlet_pressure` and `inlet_state` without `nscbc`
  reflect acoustic waves; in long runs of low-Mach flows these can dominate.
  Use `nscbc`, and a [sponge layer](sources.md#sponge-layers) in front of the
  outlet where eddies leave.
- **Over-specified inflow.** A subsonic inlet that fixes the pressure as well
  as the velocity (`inlet_state`, `dirichlet`) cannot let an acoustic wave
  out.
- **Viscous terms** treat characteristic and transmissive faces like
  `outlet_extrapolation` (zero normal gradients).

## Related

- [Periodic and rotational-periodic boundaries](meshes.md#periodic-boundaries) (meshes)
- [Wall models](les.md#wall-models-wall_model) (LES)
- [Sponge layers](sources.md#sponge-layers) (sources)
- [Turbulent inflow](#synthetic-turbulence-turbulence) and its [design](../design/synthetic_inflow.md)
- [Precursor inflow](#precursor-inflow-precursor) and its [design](../design/precursor_inflow.md)

## See also

- [Input reference: `[[boundaries]]`](../input.md#boundaries), [`[boundaries.turbulence]`](../input.md#synthetic-turbulence-boundariesturbulence), [`[boundaries.precursor]`](../input.md#precursor-inflow-boundariesprecursor)
- [Theory: boundary conditions and sources](../theory/boundaries_sources.md)
- Design notes: [characteristic boundaries and sponges](../design/nscbc.md), [inlets](../design/inlets.md), [synthetic inflow](../design/synthetic_inflow.md)
