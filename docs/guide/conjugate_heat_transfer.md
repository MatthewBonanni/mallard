# Conjugate heat transfer

Solid parts of the domain conduct heat, and the flow exchanges heat with them
through the faces where the two meet. The solids are cell zones of the mesh
file: list them in `[[solids]]`, give each a material, and give the solids'
outer faces their conditions in `[[solid_boundaries]]`.

```toml
# A gas over a steel plate heated from below
[mesh]
type = "file"
filename = "plate.msh"          # cell zones "gas" and "plate"

[[materials]]
name = "steel"
density = 7850.0                # kg/m^3
specific_heat = 470.0           # J/(kg K)
conductivity = 45.0             # W/(m K)

[[solids]]
zone = "plate"
material = "steel"
initial_temperature = 300.0

[[solid_boundaries]]
name = "bottom"                 # the plate's faces of the mesh's bottom zone
type = "heat_flux"
heat_flux = 5.0e4               # W/m^2 into the plate

[[solid_boundaries]]
name = "sides"
type = "adiabatic"
```

*Used in:*
[`conjugate_wall`](https://matthewbonanni.github.io/mallard/docs/examples/#conjugate-wall),
[`heated_cylinder`](https://matthewbonanni.github.io/mallard/docs/examples/#heated-cylinder),
[`cooled_channel`](https://matthewbonanni.github.io/mallard/docs/examples/#cooled-channel).

Every key: [input reference](../input.md#solids).

## The interface

The faces between flow cells and solid cells form the boundary zone
`solid_interface`, which the mesh file does not need to name. To the flow it
is an isothermal no-slip wall whose temperature, face by face, is the one at
which the flow's heat flux into the wall equals the solid's conduction away
from it:

```
T_w = (k_f / d_f T_f + k_s / d_s T_s) / (k_f / d_f + k_s / d_s)
```

with `T_f` the flow cell's temperature, `k_f` the gas's conductivity at the
wall, `d_f` the cell's distance to the face, and `T_s`, `k_s / d_s` the
solid's temperature at the face and its conductance. The flow updates `T_w`
every stage; the solid's side is that of the last solid step.

The heat the flow's fluxes carry into the interface over a step, weighted by
the time integrator's stages exactly as they enter the flow's own update, is
the solid's heat input for its next step, so the energy that leaves the flow
is the energy the solids receive. With `time_order = 1` the solids' heat
content changes by exactly that heat (and the heat of their other boundaries);
BDF2 conserves it to the accuracy of the scheme.

A `[[boundaries]]` entry for `solid_interface` is optional; when given it must
have `type = "wall_isothermal"`, and its `T` serves only until the first stage.

### Curved interfaces

A curved interface, such as the surface of a heated cylinder, is curved to
both the flow and the solids, as any [curved boundary](meshes.md#curved-boundaries):
give the interface's faces high-order nodes in the mesh file, as a boundary
zone named `solid_interface` of second- or third-order lines (Gmsh `line3`,
`line4`; in 3D the high-order surface elements), or name that zone with
linear elements and project it with `[[mesh.curved]]`:

```toml
[[mesh.curved]]
zone = "solid_interface"        # a zone of the mesh file, between core and flow
type = "circle"
center = [0.0, 0.0]
radius = 8.0e-6
```

The cells on either side then get the curved face's geometry, so the flow and
the solids meet on the same curve. The solids' own outer zones can be curved
the same way. Without a `solid_interface` zone in the file, the interface is
the polygon of its straight faces.

![Meshes of two conjugate cases: a heated fiber of quadrilaterals inside quadrilaterals of helium, with the circle between them drawn as the curved interface and a zoom showing its faces bowing out of the straight chords between their nodes; and a cooled channel of triangles in the air and quadrilaterals in the wall, meeting node for node at a straight interface](../images/guide/conjugate-walls-mesh-light.svg#gh-light-mode-only)
![Meshes of two conjugate cases: a heated fiber of quadrilaterals inside quadrilaterals of helium, with the circle between them drawn as the curved interface and a zoom showing its faces bowing out of the straight chords between their nodes; and a cooled channel of triangles in the air and quadrilaterals in the wall, meeting node for node at a straight interface](../images/guide/conjugate-walls-mesh-dark.svg#gh-dark-mode-only)

The meshes of [`heated_cylinder`](https://matthewbonanni.github.io/mallard/docs/examples/#heated-cylinder)
(above), whose mesh writes the interface as second-order lines, and of
[`cooled_channel`](https://matthewbonanni.github.io/mallard/docs/examples/#cooled-channel)
(below), triangles in the air and quadrilaterals in the wall. Flow and solid
cells need not be of one kind, but they share the interface's nodes.

Zones of the mesh file that bound both flow and solid cells, like the `bottom`
of a domain whose lower part is solid, take both a `[[boundaries]]` entry (for
the flow's faces) and a `[[solid_boundaries]]` entry (for the solids').

## Examples

![Steady temperature of the two cases: around the heated fiber, hatched, its warm wake, the temperature continuous from helium to fiber and back along a line through it, and its surface temperature, lowest at the front stagnation point and highest in the wake; in the cooled channel, the air cooling along the channel through the wall, and the profile across air and wall at one station on the exact mode](../images/guide/conjugate-walls-temperature-light.svg#gh-light-mode-only)
![Steady temperature of the two cases: around the heated fiber, hatched, its warm wake, the temperature continuous from helium to fiber and back along a line through it, and its surface temperature, lowest at the front stagnation point and highest in the wake; in the cooled channel, the air cooling along the channel through the wall, and the profile across air and wall at one station on the exact mode](../images/guide/conjugate-walls-temperature-dark.svg#gh-dark-mode-only)

In `heated_cylinder` a PMMA fiber 16 um across, heated inside by absorbed
light, gives its heat to helium at Re = 20. Helium conducts about as well as
PMMA, so the Biot number is about 1 and the fiber is far from isothermal: its
surface is coolest at the front stagnation point and hottest in the wake, a
range of 42% of its mean excess over the free stream. Whatever the flow does to
the surface, the source makes the fiber's mean temperature exceed its surface's
by exactly `S R^2 / (8 k)`, which the run matches within 0.15%; its Nusselt
number is within 1.1% of three correlations. A first run brings the fiber to
the flow's adiabatic temperature, and the second, restarted from it, heats it.
In `cooled_channel` air at 350 K flows through a microchannel whose PDMS
walls are cooled by water on their outer faces. Downstream the temperature
decays in the exact mode of the conjugate Graetz problem, and the wall's
resistance holds the interface at half the air's excess temperature: the
decay rate is within 0.6% of the exact one, the Nusselt number within 1.3%,
and the interface's share 0.503 against 0.502. In both cases the temperature
is continuous across the interface.

## Time stepping

The solids take one implicit step for each flow step, at the flow's time step,
which conduction in a solid never limits: backward Euler for the first step and
BDF2 afterwards (`[solid] time_order = 1` keeps backward Euler). Each step
solves its linear system by conjugate gradients to `[solid] tolerance`. With
`[solid] iterations = N` each step runs exactly `N` iterations instead, which
reads nothing back on the host, so device steps and CUDA graphs can capture
the solid's step in undistributed runs; choose `N` large enough to reach the
tolerance.

The coupling lags by one step: the flow sees the solid's temperature of the
step's start. That error is first order in the time step and, at the flow's
explicit time steps, smaller than the spatial error: in a gas beside a solid
wall halfway to steady state on 8 cells across, the heat that went into the
solid changes by 0.05% with a time step four times smaller, and by 0.4% with a
mesh twice as fine.

## Materials and sources

A material's conductivity is a constant (`conductivity`) or a table of
temperatures and conductivities (`conductivity_table`), interpolated linearly
and held constant beyond its ends:

```toml
[[materials]]
name = "stainless"
density = 8000.0
specific_heat = 500.0
conductivity_table = [[300.0, 15.0], [900.0, 25.0]]   # [T (K), k (W/(m K))]
```

Each step evaluates `k` at the temperature extrapolated to the step's end, so
the step stays one linear solve, second order in space and time.

A `[[solids]]` entry's `heat_source` releases heat per unit volume in its zone
(W/m^3), such as the Joule heating of a resistor or the decay heat of a fuel
element.

To reach a steady state sooner, `[solid] heat_capacity_scale` multiplies every
solid's `density * specific_heat`: a value of 0.01 lets the solids settle in a
hundredth of the flow steps, leaving the steady state unchanged. The transient
is then not physical.

## Output

Every `[[write_data]]` snapshot of the whole mesh writes, beside the flow's
file, the solids' temperature `T` on their own mesh as `<prefix>_solid`, in the
same format and at the same steps; open both in ParaView to see the flow and
the solids together. Restart files hold the solids' state, so a restarted run
continues the uninterrupted one bit for bit.

## Parallel runs

The solids are partitioned on their own, so that their cells are spread over
every rank whatever the share of the domain they fill; the interface values
cross between the two partitions once per step (the solids' values) and once
per step back (the heat flows). Distributed runs give the serial run's results
bit for bit.

## Limitations

Conjugate heat transfer needs a viscous single gas (`type = "navier_stokes"`)
in planar 2D or 3D. Gas mixtures, axisymmetric runs, `[[periodic]]` zones and
`[numerics.error_control]` are not available with solids yet. Snapshots of
regions, surfaces and probes cover the flow only.
