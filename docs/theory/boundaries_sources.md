# Boundary conditions and sources

This chapter gives the exterior states through which every boundary
condition acts, the characteristic (NSCBC) boundaries, and the source terms
$\mathbf{S}$ of eq. (3) of [Governing equations](governing_equations.md#conservation-laws). Usage:
[Boundary conditions](../guide/boundary_conditions.md) and
[Sources and sponges](../guide/sources.md); design:
[characteristic boundaries](../design/nscbc.md),
[periodic boundaries](../design/periodic.md).

## Weak imposition

Every boundary condition is imposed weakly: a boundary face's convective
flux is the Riemann solver applied to the interior face state
$\mathbf{W}^L$ and an exterior state $\mathbf{W}^b$
(`BoundaryData::exterior_W`, `src/boundary/boundary.h`), with the unit
normal $\mathbf{n}$ pointing out of the domain. Ghost states also feed the
least-squares gradients ([Finite-volume discretization and reconstruction](finite_volume.md#muscl)) and the
mirror images of TENO-E stencils. The viscous fluxes of each boundary type
are in [Numerical fluxes](fluxes.md#face-values-and-gradients). With
$u_n = \mathbf{u}^L\cdot\mathbf{n}$, the exterior states $\mathbf{W}^b = [\rho, \mathbf{u}, p]^b$ are:

- `symmetry`, inviscid walls: $[\rho^L,\ \mathbf{u}^L - 2u_n\mathbf{n},\ p^L]$;
- `wall_adiabatic`, `wall_heat_flux` (viscous): $[\rho^L,\ 2\mathbf{u}_w - \mathbf{u}^L,\ p^L]$;
- `wall_isothermal` (viscous): as above, for single gases with $\rho^b = p^L/(R\,T^b)$, $T^b = \max(2T_w - T^L,\ 0.1\,T_w)$;
- `inlet_state`, `dirichlet`: the prescribed state (`dirichlet`: per face, from expressions);
- `farfield`: eq. $\eqref{eq:far-field}$;
- `outlet_pressure`: subsonic ($u_n < a^L$): $[\rho^L p_b/p^L,\ \mathbf{u}^L,\ p_b]$, keeping $T$; supersonic: $\mathbf{W}^L$;
- `outlet_pressure` with `average`: as `outlet_pressure` with $p^L + \Delta p$, $\Delta p$ the target minus the area average of the adjacent cells' pressure, updated at every stage (and $p \ge 10^{-3}p^L$);
- `outlet_extrapolation`: the image-face state, below;
- `outlet_pressure`, `inlet_state`, `inlet_stagnation` and `inlet_mass_flow` with `nscbc`: eq. $\eqref{eq:characteristic-boundaries-3}$.

$\mathbf{u}_w$ is the wall velocity and $T_w$ the wall temperature. Under
gravity or in a [rotating frame](#rotating-frame), walls and symmetry planes
continue the pressure that balances the body force in their ghosts: the
ghost of a point $\mathbf{x}$ at distance $\delta$ beyond the face has
$p^b = p^L + \rho^L\,\big(\mathbf{g} + \mathbf{a}_c(\mathbf{x}_f)\big)\cdot\mathbf{n}\,\delta$,
with the centrifugal acceleration $\mathbf{a}_c$ at the foot
$\mathbf{x}_f = \mathbf{x} + \tfrac12\delta\,\mathbf{n}$ of $\mathbf{x}$ on the face plane. For gas mixtures
the exterior state also carries the mass fractions and $(\gamma, e_0)$: the
prescribed ones at `inlet_state` faces, the image's at transmissive faces, the
interior's elsewhere. Walls are non-catalytic for mixtures, and an isothermal
wall keeps the interior density in its exterior state: its temperature enters
through the viscous fluxes only.

### Far field

The characteristic far field ([Blazek 2015](../references.md#blazek-2015))
takes the outgoing Riemann invariant from the interior and the incoming one
from the free stream $\mathbf{W}_\infty$:

$$
\begin{equation}
\begin{aligned}
R^{+} &= u_n + \frac{2a^L}{\gamma - 1}, \qquad R^{-} = u_{n,\infty} - \frac{2a_\infty}{\gamma - 1}, \qquad
u_n^b = \tfrac12\left(R^+ + R^-\right), \qquad a^b = \tfrac{\gamma - 1}{4}\left(R^+ - R^-\right), \\
s &= p/\rho^\gamma \text{ and } \mathbf{u} - u_n\mathbf{n} \text{ from the upwind side}\ (\infty \text{ if } u_n^b < 0), \qquad
\rho^b = \left(\frac{(a^b)^2}{\gamma s}\right)^{1/(\gamma - 1)}, \qquad p^b = \rho^b (a^b)^2/\gamma.
\end{aligned}
\label{eq:far-field}
\end{equation}
$$

Supersonic faces take $\mathbf{W}_\infty$ at inflow and $\mathbf{W}^L$ at
outflow.

### Transmissive boundaries

`outlet_extrapolation` faces, and characteristic faces before their
characteristic treatment, take the state of an *image face*: the interior
face reached by translating the boundary face inward by the depth of the
boundary cell (or, where no face lies there, as for pyramids, whose apex is
halfway, by the smallest distance at which a neighboring cell has one), with
its reconstructed state on the far side at the
matching quadrature point. Without one (as on most faces of unstructured
triangles and tetrahedra), each quadrature point is translated the same way
into the image cell and takes the value of that cell's reconstruction
polynomial there (TENO-E's central polynomial; the image cell's average with
MUSCL and first order, at troubled cells and where the value is not
admissible). This is exactly what an interior face sees for a solution that
does not vary normal to the boundary, at any order. The image cell's
average instead is first order against the high-order interior state: with
TENO-E it amplified round-off at subsonic inflows on unstructured triangles
to vacuum states within a few flow-through times. A
zero-gradient copy of the boundary cell would feed the cell back to itself
at inflow boundaries, and on triangles, whose centroids are offset from the
face, create an O(1) mass imbalance at moving shocks. The gradient stencils
of `outlet_extrapolation` boundaries continue across them the same way, through the
image cells ([Finite-volume discretization and reconstruction](finite_volume.md#gradients-for-the-viscous-terms)).

### Periodic boundaries

Periodic zone pairs are joined into interior faces whose second cell is
moved next to the first (`src/mesh/periodic.cpp`), so every scheme
treats the seam as interior. A pair moves by a translation $\mathbf{t}$ or
by a rotation $Q$ about an axis: a neighbor's point $\mathbf{x}$ is seen at
$Q\mathbf{x} + \mathbf{t}$, and across a rotation its velocity (momentum) as
$Q\mathbf{u}$, its gradients as $Q\,\nabla\phi$ and $Q\,\nabla\mathbf{u}\,Q^T$,
while scalars carry over unchanged (`src/mesh/periodic_maps.h`).

### Walls

The ghost states above, together with the viscous wall fluxes of
[Numerical fluxes](fluxes.md#face-values-and-gradients), give no-slip walls with
one-sided wall gradients. In LES the wall faces carry the molecular fluxes
only, with no SGS stress, heat or species flux. Walls with a wall model
take a slip wall's exterior state and the model's stress and heat flux
([Wall models](wall_models.md#coupling-to-the-les)).

## Characteristic boundaries

`outlet_pressure`, `inlet_state`, `inlet_stagnation` and `inlet_mass_flow` with `nscbc` are the non-reflecting boundaries of
[Poinsot & Lele 1992](../references.md#poinsot-lele-1992) in a weak,
finite-volume form (`src/numerics/characteristic.h`;
[design notes](../design/nscbc.md)). Each face keeps its own pressure and
normal velocity $(p_f, u_{n,f})$, which define the incoming acoustic wave
$w^- = p_f - Z u_{n,f}$, $Z = \rho c$. Once per step, $w^-$ is advanced by
one forward-Euler step of the LODI relation with relaxation toward a target
and the transverse terms of [Lodato, Domingo & Vervisch 2008](../references.md#lodato-2008)
([Yoo & Im 2007](../references.md#yoo-im-2007)); the outgoing wave
$w^+ = p + Z u_n$ comes from the reconstructed interior state averaged
over the face:

$$
\begin{equation}
\frac{\mathrm{d}w^-}{\mathrm{d}t} =
\begin{cases}
-K\,(p_f - p_t) - \beta\,\mathcal{T}^- & \text{outlets}, \\
K\,Z\,(u_{n,f} - u_{n,t}) - Z\,\dfrac{\mathrm{d}u_{n,t}}{\mathrm{d}t} - \beta\,\mathcal{T}^- & \text{\texttt{inlet\_state}}, \\
K\,Z\,(u_{n,f} + G R T / p_f) - \beta\,\mathcal{T}^- & \text{\texttt{inlet\_mass\_flow}}, \\
-K\,(p_f - p_s(u_{n,f})) - \beta\,\mathcal{T}^- & \text{\texttt{inlet\_stagnation}},
\end{cases} \qquad
K = \min\left(\frac{\sigma}{L}\,c\,(1 - M^2),\ \frac{1}{\Delta t}\right),
\label{eq:characteristic-boundaries-1}
\end{equation}
$$

with $p_t$, $u_{n,t}$ the targets, $G$ the target mass flux at temperature
$T$, $p_s(u_{n,f})$ the pressure on the isentrope of ($T_0$, $p_0$) at the
face's speed along the inlet's direction, $L$ = `L` the domain length,
$\sigma$ = `sigma` (default 0.25), $M = \lvert\mathbf{u}\rvert/c$, and then
$p_f = \tfrac12(w^+ + w^-)$, $u_{n,f} = (w^+ - w^-)/(2Z)$. A target that
varies in time (synthetic turbulence) carries its own incoming wave,
$-Z\,\Delta u_{n,t}$ over the step, which enters without reflecting
outgoing waves ([Guézennec & Poinsot 2009](../references.md#guezennec-poinsot-2009)).
The transverse terms are

$$
\begin{equation}
\mathcal{T}^- = \mathbf{u}_t\cdot\nabla_t p + c^2\rho\,\nabla_t\cdot\mathbf{u}_t - c\,\rho\,\mathbf{u}_t\cdot\nabla_t u_n,
\label{eq:characteristic-boundaries-2}
\end{equation}
$$

with tangential derivatives from a least-squares fit, in the plane of the
face, of the boundary cells of the neighboring characteristic faces (cell
gradients would pick up the normal variation of waves crossing the
boundary). $\beta$ = `beta` defaults to the local Mach number (capped at
1), to 0 at turbulent inlets (whose target already carries its transverse
terms) and on outlet faces with backflow; faces at the edge of the boundary
(sharing a node with a wall) get none.

The exterior state for the Riemann solver (`characteristic_W`) combines
the outgoing wave of the interior face state with the face's incoming
wave:

$$
\begin{equation}
p^b = \max\left(\tfrac12(w^+ + w^-),\ 10^{-3}p^L\right), \qquad
u_n^b = \frac{w^+ - w^-}{2Z},
\label{eq:characteristic-boundaries-3}
\end{equation}
$$

with the remaining variables from the upwind side: for outflow
($u_n \ge 0$) the interior entropy, $\rho^b = \rho^L(p^b/p^L)^{1/\gamma}$,
and tangential velocity; for backflow at outlets the transmissive state's;
for inflow at inlets the target, with temperature and tangential velocity
relaxed from the transmissive state $\mathbf{W}^e$ toward it,

$$
\begin{equation}
T^b = T^e + a_T\,(T_t - T^e), \qquad \mathbf{u}_t^b = \mathbf{u}_t^e + a_t\,(\mathbf{u}_{t,t} - \mathbf{u}_t^e), \qquad
a_{T,t} = \min\left(1,\ \frac{\sigma_{T,t}}{L}\,\frac{2d\,c}{-u_n}\right),
\label{eq:characteristic-boundaries-4}
\end{equation}
$$

with $2d$ twice the distance from the boundary cell's centroid to the face,
$\sigma_T$ = `sigma_T` and $\sigma_t$ = `sigma_t` (imposed exactly,
$a = 1$, by default), and $\rho^b = p^b/(R_t T^b)$ at the target's gas
constant. `inlet_stagnation` and `inlet_mass_flow` instead flow along their
direction $\mathbf{d}$ at $V = u_n^b / (\mathbf{d}\cdot\mathbf{n})$, at the
temperature $T$ (mass flow) or that of $h(T) = h(T_0) - V^2/2$
(stagnation). Supersonic outflow takes $\mathbf{W}^L$, supersonic inflow at
`inlet_state` the target. The low-Mach correction applies at characteristic faces, and
MUSCL boundary cells there reconstruct without the zero-gradient ghosts
([Finite-volume discretization and reconstruction](finite_volume.md#muscl)). An inlet's target velocity is per
face and may carry synthetic turbulence ([Large-eddy simulation](les.md#synthetic-inflow-turbulence))
or a precursor's planes ([Precursor inflow](les.md#precursor-inflow)).

![Waves at characteristic boundaries](../images/theory/characteristics-light.svg#gh-light-mode-only)
![Waves at characteristic boundaries](../images/theory/characteristics-dark.svg#gh-dark-mode-only)

## Sources

The sources are integrated over each cell before the division by its
volume (`src/solver/solver_rhs.cpp`), except the sponges, which act on the
rates afterwards.

### Gravity

`[source] gravity` adds
$\mathbf{s}_u = \rho\,\mathbf{g}$, $s_E = \rho\,\mathbf{u}\cdot\mathbf{g}$.

### Rotating frame

`[frame]` adds the Coriolis and centrifugal sources of
[Governing equations](governing_equations.md#rotating-frame), integrated over
each cell as

$$
\begin{equation}
\int_{\Omega_i}\mathbf{s}_u\,\mathrm{d}V \approx \big(-2\,\boldsymbol{\Omega}\times\overline{\rho\mathbf{u}}_i + \bar\rho_i\,\mathbf{a}_c(\mathbf{x}_i)\big)\,\lvert\Omega_i\rvert, \qquad
\int_{\Omega_i}s_E\,\mathrm{d}V \approx \overline{\rho\mathbf{u}}_i\cdot\mathbf{a}_c(\mathbf{x}_i)\,\lvert\Omega_i\rvert,
\label{eq:rotating-frame-sources}
\end{equation}
$$

with the cell averages and the centroid $\mathbf{x}_i$. The Coriolis term
is exact, being linear in the conserved momentum. $\mathbf{a}_c$ is linear
in $\mathbf{x}$, $\mathbf{a}_c(\mathbf{x}) = \mathbf{a}_c(\mathbf{x}_i) + \mathsf{K}\,(\mathbf{x} - \mathbf{x}_i)$
with the constant symmetric $\mathsf{K} = \lvert\boldsymbol{\Omega}\rvert^2\mathsf{I} - \boldsymbol{\Omega}\boldsymbol{\Omega}^{\mathsf{T}}$,
so the centrifugal terms of $\eqref{eq:rotating-frame-sources}$ miss exactly

$$
\begin{equation}
\mathsf{K}\,\mathbf{M}_{\rho,i}\,\lvert\Omega_i\rvert, \qquad
\mathsf{K} : \mathsf{M}_{\rho\mathbf{u},i}\,\lvert\Omega_i\rvert, \qquad
\mathbf{M}_{\rho,i} = \frac{1}{\lvert\Omega_i\rvert}\int_{\Omega_i}(\rho - \bar\rho_i)(\mathbf{x} - \mathbf{x}_i)\,\mathrm{d}V,
\label{eq:rotating-frame-moments}
\end{equation}
$$

the first moments of the density and (as a tensor) of the momentum, which
vanish where these are uniform over the cell and are $O(h^2)$ otherwise.
With TENO the momentum and energy sources add $\eqref{eq:rotating-frame-moments}$
for the cell's central polynomial $\bar U_i + \sum_l c_l\,\big((\mathbf{x} - \mathbf{x}_i)^{\alpha_l} - \overline{(\mathbf{x} - \mathbf{x}_i)^{\alpha_l}}\big)$
of the conservative variables: $\mathbf{M}_i = \sum_l c_l\,\big(\overline{(\mathbf{x} - \mathbf{x}_i)^{\alpha_l}(\mathbf{x} - \mathbf{x}_i)} - \overline{(\mathbf{x} - \mathbf{x}_i)^{\alpha_l}}\;\overline{\mathbf{x} - \mathbf{x}_i}\big)$,
with the cells' geometric moments (overbars, means over the cell) computed
once at setup from the cell quadrature of curved cells, exact for the
polynomials' degree plus one on straight and curved cells alike. A
polynomial of order $p$ is within $O(h^p)$ of the field, and
$\mathbf{x} - \mathbf{x}_i = O(h)$, so the sources are $O(h^{p+1})$, above
the scheme's own order, where the centroid rule is second order. Troubled
cells, MUSCL and gas mixtures (whose TENO reconstructs the primitive
variables) keep $\eqref{eq:rotating-frame-sources}$.

![The frame's momentum and energy sources of a smooth state of varying density and momentum against their exact cell averages: the centroid rule of MUSCL at second order, TENO's polynomial moments at order p + 1, on quadrilaterals and triangles (2D) and hexahedra and tetrahedra (3D)](../images/verification/rotating_frame-light.svg#gh-light-mode-only)
![The frame's momentum and energy sources of a smooth state of varying density and momentum against their exact cell averages: the centroid rule of MUSCL at second order, TENO's polynomial moments at order p + 1, on quadrilaterals and triangles (2D) and hexahedra and tetrahedra (3D)](../images/verification/rotating_frame-dark.svg#gh-dark-mode-only)

The figure is from the verification manual's
[rotating frame](../verification/index.md#rotating-frame) studies. Gas of uniform density at rest in the frame, with the pressure
$p_0 + \rho\,\phi$ ([Governing equations](governing_equations.md#rotating-frame)), is
then a discrete steady state of TENO of order 3 and above to round-off on
meshes of hexahedra and quadrilaterals between walls and symmetry planes:
the reconstruction is exact for the quadratic pressure, the wall ghosts
continue it exactly, and the face fluxes sum to the exact integral of
$\nabla p$.

![Gas at rest in a rotating frame: the largest velocity after 30 steps against the mesh, TENO5 at round-off and MUSCL converging, 2D and 3D](../images/guide/rotating_frame_rest-light.svg#gh-light-mode-only)
![Gas at rest in a rotating frame: the largest velocity after 30 steps against the mesh, TENO5 at round-off and MUSCL converging, 2D and 3D](../images/guide/rotating_frame_rest-dark.svg#gh-dark-mode-only)

### Expression sources

`[source] rho`, `rhou` and `rhoE` are per-volume sources
given as expressions of $\mathbf{x}$ and $t$, evaluated at the cell
centroids once, or at every stage with `time_dependent = true`.

### Constant mass flow

With `[source] mass_flow` $= \dot m\,\mathbf{e}$, a
uniform body force along the unit vector $\mathbf{e}$ holds the volume
average of $\rho\mathbf{u}\cdot\mathbf{e}$ at $\dot m$. At every stage,

$$
\begin{equation}
f = -\frac{1}{V}\sum_i \mathbf{R}_{\rho\mathbf{u},i}\cdot\mathbf{e} + \frac{1}{\Delta t}\left(\dot m - \frac{1}{V}\sum_i\lvert\Omega_i\rvert\,(\rho\mathbf{u})_i\cdot\mathbf{e}\right), \qquad
\mathbf{s}_u = f\,\mathbf{e}, \qquad s_E = f\,\mathbf{e}\cdot\mathbf{u},
\label{eq:constant-mass-flow}
\end{equation}
$$

with $V$ the domain volume and $\mathbf{R}_{\rho\mathbf{u},i}$ the cell's
integrated momentum rate from all other terms: the first part cancels
their effect on the average, the second closes any remaining gap within
the step.

### Sponge layers

Sponge layers (`[[sponges]]`) relax the solution toward a target
state $\mathbf{U}_t$ (from `u`, `p`, `T` and, for mixtures, the
composition, all possibly expressions) with a strength $\sigma(\mathbf{x})
\ge 0$ (`strength`, 1/s):

$$
\begin{equation}
\frac{\mathrm{d}\overline{\mathbf{U}}_i}{\mathrm{d}t} \mathrel{+}= \sigma_i\left(\mathbf{U}_{t,i} - \overline{\mathbf{U}}_i\right),
\label{eq:sponge-layers}
\end{equation}
$$

for every conservative variable including the partial densities.
Overlapping sponges add their strengths and average their targets weighted
by strength. The time step is limited to $\Delta t \le 1/\max_i\sigma_i$.

### Radiation

`[radiation]` adds the optically thin loss of
[Chemistry and radiation](chemistry_radiation.md#optically-thin-radiation), at every stage.

### Axisymmetric source

Axisymmetric runs add the radial momentum source of
[Governing equations](governing_equations.md#axisymmetric-flows), integrated as in
[Finite-volume discretization and reconstruction](finite_volume.md#axisymmetric-cells).
