# Conjugate heat transfer

Solid cell zones of the mesh conduct heat, and the flow exchanges heat with
them through the faces between the two. Usage:
[Conjugate heat transfer](../guide/conjugate_heat_transfer.md); design
decisions and the alternatives considered:
[design note](../design/conjugate_heat_transfer.md).

## Conduction

In each solid (`src/solid/solid_conduction.cpp`),

$$
\rho c \frac{\partial T}{\partial t} = \nabla \cdot (k \nabla T) + \dot q''' \tag{1}
$$

with density $\rho$, specific heat $c$, conductivity $k$ (constant, or a
piecewise-linear function of $T$) and volumetric source $\dot q'''$, per
material and zone. The solids have their own mesh, split from the case's mesh
before partitioning (`split_block`, `src/mesh/zone_split.cpp`), and their own
partition.

### Space

Integrated over cell $i$, the heat flow through an interior face $f$ between
cells $i$ and $j$ is the two-point flux with a deferred non-orthogonal part:

$$
Q_f = a_f (T_j - T_i) + k_f A_f \left(\mathbf{n}_f - \frac{\mathbf{d}}{d_n}\right) \cdot \overline{\nabla T}_f,
\qquad a_f = \frac{k_f A_f}{d_n} \tag{2}
$$

where $\mathbf{d} = \mathbf{x}_j - \mathbf{x}_i$, $d_n = \mathbf{d} \cdot \mathbf{n}_f$,
$\overline{\nabla T}_f$ the mean of the two cells' gradients, and $k_f$ the
distance-weighted harmonic mean
$k_f = [t/k_i + (1 - t)/k_j]^{-1}$ with $t$ the share of $d_n$ on cell $i$'s
side (clamped to $[0.05, 0.95]$), which keeps the flux continuous across a
material interface. Boundary faces take the same form with the distance to
the face: a fixed temperature $T_b$ gives $a_f = k A_f / d_n$, a convective
condition $a_f = A_f / (1/h + d_n/k)$ toward $T_\infty$, a heat flux its
value, and an adiabatic face nothing. The second term of (2) is explicit: it
is evaluated with the gradient of the temperature extrapolated to the step's
end, so each step solves only the symmetric positive-definite system of the
first term, and the scheme is exact for linear fields on any mesh.

On curved boundaries and interfaces (high-order elements of the mesh file or
`[[mesh.curved]]`; [curved boundaries](../design/curved_boundaries.md)) the
solids take the flow's geometry: the cells touching a curved face get their
exact volumes $V$ and centroids $\mathbf{x}_i$ from the curved rules, and in
3D the curved faces their exact area vectors $A_f \mathbf{n}_f$. A curved
interface is then the same curve to both sides, so flow and solids tile the
domain with neither gap nor overlap, and both sides' faces have the same
measure. The fluxes (2) stay two-point fluxes between centroids through the
area vector, second order on curved faces as on straight ones.

The cell gradients are least squares over the face neighbors. Across a face
between two materials the temperature is not smooth, so the gradient takes,
instead of the neighbor's temperature, the face's temperature from continuity
of the two one-sided fluxes,
$T_f = (w_i T_i' + w_j T_j') / (w_i + w_j)$ with $w = k / d$ and $T'$ each
cell's temperature moved along the face to the foot of the normal.

### Time

Variable-step BDF2 (backward Euler for the first step, or throughout with
`[solid] time_order = 1`). With $\omega = \Delta t^n / \Delta t^{n-1}$,

$$
\rho c V \frac{a_0 T^{n+1} + a_1 T^n + a_2 T^{n-1}}{\Delta t^n} = \sum_f Q_f(T^{n+1}) + \dot q''' V,
\quad a_0 = \frac{1 + 2\omega}{1 + \omega},\ a_1 = -(1 + \omega),\ a_2 = \frac{\omega^2}{1 + \omega} \tag{3}
$$

The linear system is solved by conjugate gradients preconditioned by its
diagonal, from the extrapolated temperature
$T^* = T^n + \omega (T^n - T^{n-1})$, to a relative residual of
`[solid] tolerance`, or for exactly `[solid] iterations` iterations, which
reads nothing on the host. Its dot products are exact sums, so the solution
does not depend on the number of ranks.

A temperature-dependent conductivity is evaluated at $T^*$ in each cell, so
the step stays one linear solve and second order in time. `[solid] heat_capacity_scale` $s$ replaces $\rho c$ by
$s \rho c$, which leaves steady states unchanged.

## Coupling with the flow

The faces between flow and solid cells form the boundary zone
`solid_interface` on both meshes, paired face by face by their nodes
(`src/solid/conjugate.cpp`).

### The wall temperature

To the flow each interface face is an isothermal no-slip wall. Its temperature
makes the flow's two-point heat flux into the wall equal the solid's
conduction away from it:

$$
T_w = \frac{(k_g/d_g)\, T_g + (k_s/d_s)\, T_s}{k_g/d_g + k_s/d_s} \tag{4}
$$

with $T_g$ the flow cell's temperature, $d_g$ its distance to the face, $k_g$
the gas conductivity at $T_w$ (three fixed-point passes), and $T_s$,
$k_s/d_s$ the solid's temperature at the face (moved along it by the
gradient) and conductance. The flow sets $T_w$ at every Runge-Kutta stage,
before its reconstruction, from its own state of that stage and the solid's
values of the last solid step.

### The heat flow

The energy component of the flow's face fluxes at the interface, weighted by
the stage weights $b_s$ of the Runge-Kutta method exactly as they enter the
flow's update, is the heat that leaves the flow through face $f$ over the
step:

$$
Q_f^{n} = -\Delta t^n \sum_s b_s\, F^{E}_{f,s} \tag{5}
$$

It is the solid face's heat flow in (3), one implicit solid step per flow
step, after which the solid's new values go back to the flow for (4). With
backward Euler the solids gain exactly the energy the flow loses; BDF2
conserves it to its order.

### The lag

The flow sees the solid of the step's start, so the coupling is first order
in time. At the explicit flow's time steps this lag is far below the spatial
error: for a gas (conductivity 0.25) beside a solid (0.5) between walls at
temperatures 1.5 and 1, half way to steady state, the interface heat changes
by 3e-5 when the time step is divided by four and by 2.5e-4 when the mesh is
refined twice (`ConjugateTest.LagIsBelowTheSpatialError`).

![The composite wall's temperature on its way to the exact steady state](../images/theory/cht_composite_wall-light.svg#gh-light-mode-only)
![The composite wall's temperature on its way to the exact steady state](../images/theory/cht_composite_wall-dark.svg#gh-dark-mode-only)

*The composite wall on 16 quadrilaterals across: the gas (left) and the solid
(right) from $T = 1$ to the piecewise-linear steady state, which both
discretizations hold exactly (error 4e-15 on 8 cells,
`ConjugateTest.CompositeWallReachesTheExactSteadyState`).*

![Interface heat under mesh and time-step refinement](../images/theory/cht_lag-light.svg#gh-light-mode-only)
![Interface heat under mesh and time-step refinement](../images/theory/cht_lag-dark.svg#gh-dark-mode-only)

*Change of the interface heat at $t = 2$ from one refinement to the next:
refining the mesh (with its CFL-limited time step) converges at second order;
refining the time step alone on 8 cells, which measures the coupling lag,
converges at first order from a value twelve times smaller.*

Figures: `tools/docs/conjugate.py`.
