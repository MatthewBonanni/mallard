# Boundary conditions and sources

This chapter gives the exterior states through which every boundary
condition acts, the characteristic (NSCBC) boundaries, synthetic inflow
turbulence, the exchange point and coupling of wall models, and the source terms
$\mathbf{S}$ of eq. (3) of [Governing equations](governing_equations.md#conservation-laws). Usage:
[Boundary conditions](../guide/boundary_conditions.md) and
[Sources and sponges](../guide/sources.md); design:
[characteristic boundaries](../design/nscbc.md),
[inlets](../design/inlets.md),
[periodic boundaries](../design/periodic.md),
[synthetic inflow](../design/synthetic_inflow.md),
[wall models](../design/wall_model.md).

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
- `inlet_stagnation`: eq. $\eqref{eq:inlet-stagnation}$;
- `inlet_mass_flow`: eq. $\eqref{eq:inlet-mass-flow}$, whose physical flux is the face's;
- `outlet_pressure`: subsonic ($u_n < a^L$): $[\rho^L p_b/p^L,\ \mathbf{u}^L,\ p_b]$, keeping $T$; supersonic: $\mathbf{W}^L$;
- `outlet_pressure` with `average`: as `outlet_pressure` with $p^L + \Delta p$, $\Delta p$ the target minus the area average of the adjacent cells' pressure, updated at every stage (and $p \ge 10^{-3}p^L$);
- `outlet_pressure` with `backflow`, where $u_n < 0$: eq. $\eqref{eq:outlet-backflow}$ with $p_0$ the back pressure $p_b$ (with `average`, $p^L + \Delta p$);
- `outlet_mass_flow`: eq. $\eqref{eq:outlet-mass-flow}$, whose physical flux is the face's;
- walls with `transpiration`: [below](#transpiration), whose physical flux is the face's;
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
prescribed ones at `inlet_state` faces, the prescribed mass fractions and the
$(\gamma, e_0)$ of the exterior temperature at `inlet_stagnation` and
`inlet_mass_flow` faces, the image's at transmissive faces, the interior's
elsewhere. Walls are non-catalytic for mixtures, and an isothermal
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

With gas mixtures the free stream is its own gas ($\gamma_\infty$, from its
composition and temperature) and the interior another ($\gamma^L$). One
sound speed $a^b$ at the face, as above, would make a contact between the
two gases at equal $p$ and $u_n$ a pressure jump wherever
$a_\infty \ne a^L$. Instead each invariant follows its own side's isentrope
to the face, and $p$ and $u_n$ are continuous across the contact there
(the two-rarefaction approximation of the Riemann problem,
[Toro 2009](../references.md#toro-2009), §9.4.1, with a $\gamma$ for each
side):

$$
\begin{equation}
\frac{2a^L}{\gamma^L - 1}\left(\frac{p^b}{p^L}\right)^{z^L} + \frac{2a_\infty}{\gamma_\infty - 1}\left(\frac{p^b}{p_\infty}\right)^{z_\infty} = R^+ - R^-, \qquad
z = \frac{\gamma - 1}{2\gamma}, \qquad
u_n^b = R^+ - \frac{2a^L}{\gamma^L - 1}\left(\frac{p^b}{p^L}\right)^{z^L},
\label{eq:far-field-mixture}
\end{equation}
$$

with $R^\pm$ of eq. $\eqref{eq:far-field}$, each with its own side's
$\gamma$. The left side increases with $p^b$, so Newton's method from the
acoustic estimate (exact at a contact) converges in a few iterations. The
density is the upwind side's on its isentrope, $\rho^b = \rho_{up}
(p^b/p_{up})^{1/\gamma_{up}}$, with that side's tangential velocity and
$[\gamma, e_0]$, and inflow carries the free stream's composition. For one
gas of uniform entropy this is eq. $\eqref{eq:far-field}$; single gases keep
that form.

### Stagnation and mass-flow inlets

`inlet_stagnation` and `inlet_mass_flow` impose what the flow upstream sets
and take the outgoing acoustic wave from the interior face state
$\mathbf{W}^L$ (`src/boundary/inflow.h`; [design notes](../design/inlets.md)).
Both flow along the unit vector $\mathbf{d}$ (`direction`, by default
$-\mathbf{n}$), with the inlet's composition for mixtures, and $\gamma_c$ is
the gas's $\gamma$, for mixtures the frozen ratio of the inlet's composition
at `T0` or `T`.

`inlet_stagnation` imposes the stagnation temperature $T_0$ and pressure
$p_0$ (`T0`, `p0`). The outgoing Riemann invariant of $\mathbf{W}^L$ fixes
the speed $V$ of the exterior state, which lies on the isentrope through
$(T_0, p_0)$ (`inflow::stagnation_state`; for a single gas
`inflow::perfect_stagnation_state`):

$$
\begin{equation}
\begin{aligned}
u_n^L + \frac{2a^L}{\gamma_c - 1} &= \min(\mathbf{d}\cdot\mathbf{n},\ 0)\,V + \frac{2a^b}{\gamma_c - 1}, \qquad a^2 = \frac{\gamma_c\,p}{\rho}\ \text{on both sides}, \\
h(T^b) + \tfrac12 V^2 &= h(T_0), \qquad
\ln\frac{p^b}{p_0} = \frac{s^\circ(T^b) - s^\circ(T_0)}{R}, \qquad
\mathbf{u}^b = V\mathbf{d}, \qquad \rho^b = \frac{p^b}{R\,T^b},
\end{aligned}
\label{eq:inlet-stagnation}
\end{equation}
$$

with $h$ and $s^\circ$ the mass-weighted sums of the species' $h_k$ and
$s_k^\circ$ of eq. (1) of [Thermodynamics and transport of mixtures](thermodynamics_transport.md#species-thermodynamics) at the
inlet's composition (the entropy of mixing cancels at fixed composition).
Only the invariant uses the constant $\gamma_c$; it is the same function of
both sides, so an interior state on the isentrope is a fixed point for any
$\gamma(T)$. For a single gas, $h = c_p T$ and
$p^b/p_0 = (T^b/T_0)^{\gamma/(\gamma - 1)}$, and the invariant is a quadratic
in $V$, of which the larger root is taken (at least 0). For mixtures, the
right side of the invariant rises with $T^b$, and a Newton iteration
safeguarded by bisection finds $T^b$ in $[10^{-3}T_0,\ T_0]$ to
$10^{-13}T_0$. An interior whose invariant is at least that of the
stagnation state, $2a_0/(\gamma_c - 1)$ (outflow, or a pressure above
$p_0$), sees the stagnation state at rest. Supersonic inflow
($u_n^L \le -a^L$) keeps the interior speed, $V = \lvert\mathbf{u}^L\rvert$
with $V^2 \le 2\left(h(T_0) - h(10^{-3}T_0)\right)$, at $T_0$, $p_0$ and
$\mathbf{d}$; supersonic outflow ($u_n^L \ge a^L$) takes $\mathbf{W}^L$.

`inlet_mass_flow` imposes the mass flux $G = -\rho\,\mathbf{u}\cdot\mathbf{n}$
(`mass_flux`, or `mdot` divided among the inlet's faces on all ranks in
proportion to `profile` times the face measure) and the temperature $T$
(`T`). The pressure follows from the outgoing acoustic wave of
$\mathbf{W}^L$, linearized about it (`inflow::mass_flow_state`):

$$
\begin{equation}
\begin{gathered}
p^b + Z u_n^b = p^L + Z u_n^L, \qquad Z = \sqrt{\gamma_c\,p^L\rho^L}, \qquad u_n^b = -\frac{G R T}{p^b}, \\
p^b = \tfrac12\left(w + \sqrt{w^2 + 4 Z G R T}\right), \quad w = p^L + Z u_n^L, \qquad
\rho^b = \frac{p^b}{R T}, \qquad \mathbf{u}^b = \frac{G}{\rho^b\,(-\mathbf{d}\cdot\mathbf{n})}\,\mathbf{d}.
\end{gathered}
\label{eq:inlet-mass-flow}
\end{equation}
$$

A Riemann flux between $\mathbf{W}^L$ and $\mathbf{W}^b$ carries $G$ only
where the two states agree, so the face's flux is the physical flux
$\mathbf{F}_n(\mathbf{W}^b)$ ([Numerical fluxes](fluxes.md)) of the exterior state alone
(`BoundaryCondition::flux_of_ghost`: the flux functors,
`src/numerics/flux_functor.h` and `mixture_flux.h`, pass $\mathbf{W}^b$ as
both sides). Its mass flux is $-G$ at every quadrature point, and species
enter at $G Y_k$.

`outlet_pressure` with `backflow` treats faces where the flow re-enters
($u_n^L < 0$) as an inlet along $-\mathbf{n}$ from a reservoir at the
stagnation temperature $T_0$ (`backflow.T`) and the back pressure $p_0$
(`inflow::backflow_state`). As at `inlet_mass_flow`, pressure and normal
velocity meet the outgoing acoustic wave of $\mathbf{W}^L$, and the state
lies on the reservoir's isentrope:

$$
\begin{equation}
p^b - Z V = p^L + Z u_n^L, \qquad
p^b = p_0 \left(1 - \frac{V^2}{2 c_p T_0}\right)^{\gamma/(\gamma - 1)}, \qquad
T^b = T_0 - \frac{V^2}{2 c_p}, \qquad \mathbf{u}^b = -V\mathbf{n}, \qquad \rho^b = \frac{p^b}{R\,T^b}.
\label{eq:outlet-backflow}
\end{equation}
$$

The left side falls with $V$ and the right is fixed, so a Newton iteration
safeguarded by bisection finds $V$ in $[0, \sqrt{2 c_p T_0})$ to
$10^{-14}\sqrt{2 c_p T_0}$; $V = 0$ (the reservoir at rest) when
$p^L + Z u_n^L \ge p_0$. The Riemann invariant of `inlet_stagnation` would
couple the interior's sound speed to the reservoir's, $2(a^b - a^L)/(\gamma - 1)$,
which for a reservoir much hotter than the interior (ambient air behind a
flame is the opposite case) drives a spurious inflow of the order of the
sound speed; the acoustic wave does not depend on the reservoir's
temperature beyond $O(V^2)$. With `nscbc`, eq.
$\eqref{eq:characteristic-boundaries-3}$ gives $p^b$ and $u_n^b$ as at
other faces, and the backflow ghost takes $T^b = T_0 - (u_n^b)^2/(2c_p)$ and
$\mathbf{u}^b = u_n^b\mathbf{n}$.

For gas mixtures the reservoir has the backflow's composition and its
thermally perfect isentrope, $h(T^b) + V^2/2 = h(T_0)$ and
$\ln(p^b/p_0) = (s^0(T^b) - s^0(T_0))/R$ (as at `inlet_stagnation`), in
place of the closed forms of eq. $\eqref{eq:outlet-backflow}$, with
$dp^b/dV = -\rho^b V$ for the Newton step; $Z$ is the interior's. The ghost's
$[\gamma, e_0]$ are the mixture's at $T^b$, and the species flux through
the face upwinds the backflow's mass fractions where its mass flux enters
and the interior's where it leaves.

`outlet_mass_flow` imposes the mass flux $G = \rho\,\mathbf{u}\cdot\mathbf{n}$
out of the domain (`mass_flux`, or `mdot` divided among the faces as at
`inlet_mass_flow`) on subsonic faces ($u_n^L < a^L$), with the interior's
entropy (at the frozen $\gamma_c$), composition and tangential velocity;
the outgoing acoustic wave of $\mathbf{W}^L$ gives the pressure
(`inflow::outflow_mass_state`):

$$
\begin{equation}
\rho^L \left(\frac{p^b}{p^L}\right)^{1/\gamma_c} \left(w - p^b\right) = Z G, \quad w = p^L + Z u_n^L, \qquad
\rho^b = \rho^L \left(\frac{p^b}{p^L}\right)^{1/\gamma_c}, \qquad
\mathbf{u}^b = \mathbf{u}^L + \left(\frac{G}{\rho^b} - u_n^L\right)\mathbf{n}.
\label{eq:outlet-mass-flow}
\end{equation}
$$

The left side rises with $p^b$ up to $p^b = w/(1 + \gamma_c)$ and falls
beyond it to zero at $w$; the root on the falling branch, where a higher
pressure lets less flow out, is the subsonic one (a uniform interior that
carries $G$ is its root $p^b = p^L$ up to Mach 1), found by a Newton
iteration safeguarded by bisection to $10^{-14}p^L$. A $G$ above the
branch's largest flux takes $p^b = w/(1 + \gamma_c)$, still with
$u_n^b = G/\rho^b$. As at `inlet_mass_flow`, the face's flux is the physical
flux $\mathbf{F}_n(\mathbf{W}^b)$ alone, whose mass flux is $G$ at every
quadrature point; supersonic outflow ($u_n^L \ge a^L$) takes
$\mathbf{W}^L$.

Both inlets' exterior states are solved for the flux only: the gradients and the
mirror cells of TENO-E stencils take the cell's own state at these faces
(`BoundaryData::ghost_W`). With `nscbc`, both are characteristic boundaries
instead ([below](#characteristic-boundaries)).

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
([below](#coupling-to-the-les)).

### Transpiration

A wall with `transpiration` lets gas cross it at the mass flux $G$ into the
domain (`mass_flux`, or `mdot` over the wall's area). Blowing ($G > 0$) takes
the exterior state of eq. $\eqref{eq:inlet-mass-flow}$ at the temperature
of the blown gas, flowing along $-\mathbf{n}$, plus the wall's tangential
velocity $\mathbf{u}_w - (\mathbf{u}_w\cdot\mathbf{n})\mathbf{n}$; suction
($G < 0$) that of eq. $\eqref{eq:outlet-mass-flow}$ with $-G$. The face flux
is the physical flux $\mathbf{F}_n(\mathbf{W}^b)$, so each face carries
exactly $G$. For gradients the ghost keeps the interior's normal velocity,
$\mathbf{u}^b = 2\mathbf{u}_w - \mathbf{u}^L + 2(u_n - \mathbf{u}_w\cdot\mathbf{n})\mathbf{n}$
(viscous) or $\mathbf{u}^L$ (inviscid), and the viscous wall flux takes
$\mathbf{u}_w + (u_n - \mathbf{u}_w\cdot\mathbf{n})\mathbf{n}$ at the face:
no slip along the wall, the crossing gas's own velocity across it. For gas
mixtures the blown gas's mass fractions and $(\gamma, e_0)$ at its
temperature are the exterior's, and species enter by the convective flux
alone; species do not diffuse through the wall.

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
-K\,(\bar p - p_t) - \beta\,\mathcal{T}^- & \text{outlets with \texttt{average}}, \\
K\,Z\,(u_{n,f} - u_{n,t}) - Z\,\dfrac{\mathrm{d}u_{n,t}}{\mathrm{d}t} - \beta\,\mathcal{T}^- & \text{\texttt{inlet\_state}}, \\
K\,Z\,(u_{n,f} + G R T / p_f) - \beta\,\mathcal{T}^- & \text{\texttt{inlet\_mass\_flow}}, \\
-K\,(p_f - p_s(u_{n,f})) - \beta\,\mathcal{T}^- & \text{\texttt{inlet\_stagnation}},
\end{cases} \qquad
K = \min\left(\frac{\sigma}{L}\,c\,(1 - M^2),\ \frac{1}{\Delta t}\right),
\label{eq:characteristic-boundaries-1}
\end{equation}
$$

with $p_t$, $u_{n,t}$ the targets, $\bar p$ the area average of the outlet's
boundary cells' pressure at the step's first stage (as `average` without `nscbc`), $G$ the target mass flux at temperature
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

An outlet with `convective` (speed $U_c$ = `convective.speed`) replaces the
transverse terms by the convection of $w^-$ out of the domain, the
Orlanski-type condition on the incoming wave:

$$
\begin{equation}
\frac{\partial w^-}{\partial t} + U_c\,\frac{\partial w^-}{\partial n} = -K\,(p_f - p_t), \qquad
w^-_f \leftarrow \frac{w^-_f - \Delta t\,K\,(p_f - p_t) + a\,w^-_c}{1 + a}, \quad a = \frac{U_c\,\Delta t}{h},
\label{eq:characteristic-convective}
\end{equation}
$$

with $w^-_c = p_c - Z\,u_{n,c}$ of the boundary cell's state and $h$ the
distance from its centroid to the face along $\mathbf{n}$; the implicit
convective term keeps the update stable for any $a$. A structure that
crosses the outlet at $U_c$ carries its own $w^-$ through the face instead
of meeting the target's.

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
face and may carry synthetic turbulence ([below](#synthetic-inflow-turbulence))
or a precursor's planes ([Precursor inflow](les.md#precursor-inflow)).

![Waves at characteristic boundaries](../images/theory/characteristics-light.svg#gh-light-mode-only)
![Waves at characteristic boundaries](../images/theory/characteristics-dark.svg#gh-dark-mode-only)

## Synthetic inflow turbulence

A characteristic inlet (`inlet_state` with `nscbc`) with a `[boundaries.turbulence]`
table imposes a target velocity
$\mathbf{u}^\mathrm{t} = \overline{\mathbf{u}} + \mathbf{u}'$ per face, whose
fluctuation comes from the digital filter of
[Klein, Sadiki & Janicka 2003](../references.md#klein-2003) with the
Reynolds stress imposed as
[Lund, Wu & Squires 1998](../references.md#lund-1998) propose
(`src/boundary/synthetic_inflow.cpp`). How the target enters the flow is in
[Characteristic boundaries](#characteristic-boundaries).

1. **Random field.** Independent unit-variance random numbers
    $r_j(\mathbf{k}, m)$ for each velocity component $j$ live on an auxiliary
    uniform grid on the inlet plane, one plane per generator time step
    $\Delta t_p$. They come from a counter-based hash of (seed, inlet,
    component, grid point, plane index), so the field at a given time does not
    depend on the number of ranks, on the time steps taken or on restarts.
2. **Filter.** Each component is filtered with Gaussian kernels along the
    two transverse directions and in time, Klein's third direction by
    Taylor's hypothesis with the convection velocity $U_c$ (`convection_velocity`,
    default the area-mean inflow speed). For an integral length of $n$ grid
    spacings (or planes) the kernel is

    $$
    \begin{equation}
    b_k = \frac{\exp\left(-\pi k^2/(2n^2)\right)}{\left(\sum_{l=-N}^{N}\exp\left(-\pi l^2/n^2\right)\right)^{1/2}}, \qquad \lvert k\rvert \le N = \lceil 2n\rceil,
    \label{eq:synthetic-inflow-turbulence-1}
    \end{equation}
    $$

    normalized to $\sum_k b_k^2 = 1$, so that the filtered field has unit
    variance and the two-point correlation $\exp(-\pi r^2/(4n^2))$, whose
    integral is $n$ spacings. The length scales $L_{j,d}$ (`length_scale`)
    set $n$ per component and direction; the grid spacing is the smallest
    transverse length divided by `points_per_length` (default 6), and
    $\Delta t_p = L_\mathrm{stream}/(n_p\,U_c)$ likewise, with $n_p$ = `points_per_length` and $L_\mathrm{stream}$ the smallest streamwise length. On periodic directions
    the grid wraps and the half width is capped at what fits in a period.

3. **Interpolation.** Face centroids interpolate the filtered planes
    bilinearly in space and linearly in time, and divide by the exact
    standard deviation of the interpolated value (from the correlation
    $\rho_1$ of neighboring grid points), so that every face's fluctuation
    $\mathbf{v}$ has unit variance.
4. **Reynolds stress.** With $\mathbf{R}$ the Reynolds stress of the inlet
    (`reynolds_stress`, or from a `profile` of plane averages) and
    $\mathbf{L}_R$ its lower Cholesky factor,

    $$
    \begin{equation}
    \mathbf{u}' = \mathbf{L}_R\,\mathbf{v}, \qquad \mathbf{L}_R\mathbf{L}_R^T = \mathbf{R}.
    \label{eq:synthetic-inflow-turbulence-2}
    \end{equation}
    $$

5. **Zero net flux.** With `zero_net_flux = true` (the default), the area
    mean of the normal fluctuation over the whole inlet is subtracted, so the
    inlet's mean mass flow is not perturbed.

### Divergence-free variant

With `solenoidal = true` the fluctuation is the curl of a vector potential,
the construction [Kempf, Klein & Janicka 2005](../references.md#kempf-2005)
use for a stream function (`SyntheticInflow::fill_solenoidal`). In the local
frame $(\xi, \eta, \zeta)$, $\xi$ along the inward normal and $\eta$, $\zeta$
the transverse axes, Taylor's hypothesis turns time into distance:
$\partial/\partial\xi = -U_c^{-1}\,\partial/\partial t$.

1. **Potential.** The filtered fields of step 2 are the components of a
    potential $\mathbf{A}$ (2D: one stream function $\psi$), all filtered with
    the same kernels, one length $L_d$ per direction.
2. **Interpolation.** Faces interpolate $\mathbf{A}$ with uniform cubic
    B-splines in both transverse directions and in time (the planes $m-1$ to
    $m+2$ around $t$), so $\mathbf{A}$ is twice continuously differentiable
    and a polynomial inside every cell of the grid in space and time. The
    B-spline smooths over a variance of $h^2/3$, so the kernel takes
    $n^2 - \pi/3$ in place of $n^2$ in
    $\eqref{eq:synthetic-inflow-turbulence-1}$: the integral length stays $n$
    spacings.
3. **Curl.** With the derivatives of the B-splines,

    $$
    \begin{equation}
    \text{2D: } v_\xi = \frac{\partial\psi}{\partial\eta},\quad v_\eta = -\frac{\partial\psi}{\partial\xi}; \qquad
    \text{3D: } \mathbf{v} = \nabla\times\mathbf{A}.
    \label{eq:divergence-free-variant-1}
    \end{equation}
    $$

    The mixed derivatives of a polynomial commute, so
    $\nabla\cdot\mathbf{v} = 0$ at every point and time, to round-off.
4. **Normalization.** Each component is divided by its standard deviation
    $\sigma_i$, computed exactly from the kernels: with $S_d$ and $D_d$ the
    variances of the interpolated field and of its derivative along $d$
    (from the autocorrelation $\sum_k b_k b_{k+m}$ of the filtered grid
    values and the B-spline weights, averaged over the position in a cell),
    $\sigma_\xi^2 = S_\xi (D_\eta S_\zeta + S_\eta D_\zeta)$ and cyclically
    (2D: $\sigma_\xi^2 = S_\xi D_\eta$, $\sigma_\eta^2 = D_\xi S_\eta$). The
    components of a Gaussian potential's curl are uncorrelated at a point, and
    $v_i$'s longitudinal correlation along $i$ is that of $\mathbf{A}$, whose
    integral is $L_i$. The transverse scales follow from continuity: half
    the longitudinal one for isotropic 3D turbulence, and an integral of zero
    in 2D.
5. **Reynolds stress.** $\eqref{eq:synthetic-inflow-turbulence-2}$ with the
    Cholesky factor of $\mathbf{R}$ in the local frame, $\xi$ first:
    $\mathbf{u}' = \mathbf{L}_R\,\mathrm{diag}(\sigma_i^{-1})\,\mathbf{v}$
    ([Lund, Wu & Squires 1998](../references.md#lund-1998)). When
    $\mathbf{L}_R\,\mathrm{diag}(\sigma_i^{-1})$ is a multiple of the identity
    (a uniform isotropic $\mathbf{R}$ and one length in every direction),
    $\mathbf{u}'$ is divergence-free; otherwise its divergence is that of the
    rescaling, of the order of the anisotropy. The divergence-free synthetic
    eddies of [Poletto, Craft & Revell 2013](../references.md#poletto-2013)
    have the same limit.
6. **Zero net flux.** The normal fluctuation $\sigma_\xi^{-1} L_{R,\xi\xi} v_\xi$
    holds no streamwise derivative, so its area mean over the inlet is a sum
    over the potential's grid values of the plane, as in step 5. On a periodic
    inlet it is the integral of a transverse derivative over a period, zero up
    to the faces' quadrature.

## Modeled walls

A wall with a `wall_model` table takes its shear stress and heat flux from a
model of the inner layer ([Wall models](wall_models.md)), fed by the LES state
at an exchange point off the wall (`src/boundary/wall_exchange.h`,
`src/boundary/wall_exchange.cpp`).

### Exchange point

For a modeled wall face $f$ with centroid $\mathbf{x}_f$, inward unit
normal $\mathbf{n} = -\mathbf{n}_f$ and wall cell $c_f$ (centroid
$\mathbf{x}_{c_f}$), the exchange point is

$$
\begin{equation}
\mathbf{x}_e = \mathbf{x}_f + h\,\mathbf{n},
\label{eq:exchange-point}
\end{equation}
$$

with $h$ = `exchange_distance`, or $h = 2 n_c\,(\mathbf{x}_{c_f} - \mathbf{x}_f)\cdot\mathbf{n}$
with $n_c$ = `exchange_cells`: $n_c$ heights of the wall cell, which follows
a near-wall spacing that varies along the wall. The Griffin-Fu-Moin
model also samples an *edge point* $\mathbf{x}_f + \delta_e\,\mathbf{n}$
with $\delta_e$ = `edge_distance` ([Wall models](wall_models.md#edge-state)).

![The exchange point of a modeled wall face, the walk that locates it and the reconstruction there](../images/theory/wall_exchange-light.svg#gh-light-mode-only)
![The exchange point of a modeled wall face, the walk that locates it and the reconstruction there](../images/theory/wall_exchange-dark.svg#gh-dark-mode-only)

**Location.** At setup, each point is located by a walk through the local
mesh: from the wall cell, the walk crosses the face of the current cell
beyond which the point lies farthest, the largest
$(\mathbf{x}_e - \mathbf{x}_{f'})\cdot\mathbf{n}_{f'}^\mathrm{out}$ over its
faces $f'$, until the point is inside the cell to a tolerance of
$10^{-10}$ (double precision; $10^{-5}$ in single) times the cell size.
Crossing a periodic seam shifts the point into the frame of the cell
entered. A walk that leaves the domain (a point beyond the opposite wall,
past a concave corner, or across a thin region) is an input error naming
the face; one that reaches the edge of the halo deepens it
([Wall models](wall_models.md#parallel-runs-and-restarts)). The containing cell $c$ and the
offset $\mathbf{x}_e - \mathbf{x}_c$ are stored per face.

**Sampling.** At every stage, the primitive state
$\mathbf{W} = [\rho, \mathbf{u}, p]$ at the point is reconstructed linearly
in the containing cell from its cell average and its gradient for the
viscous terms
([Finite-volume discretization and reconstruction](finite_volume.md#gradients-for-the-viscous-terms)):

$$
\begin{equation}
\mathbf{W}_e = \overline{\mathbf{W}}_c + \nabla\mathbf{W}_c\cdot(\mathbf{x}_e - \mathbf{x}_c), \qquad
T_e = \frac{p_e}{\rho_e R},
\label{eq:sampling}
\end{equation}
$$

exact for linear fields on every cell type; if the reconstruction gives a
non-positive density or pressure, the cell average is used instead. The
model's inputs are the speed relative to the wall in the plane of the face,

$$
\begin{equation}
\mathbf{u}_\parallel = (\mathbf{I} - \mathbf{n}\mathbf{n})(\mathbf{u}_e - \mathbf{u}_w), \qquad
U_m = \lvert\mathbf{u}_\parallel\rvert,
\label{eq:tangential-velocity}
\end{equation}
$$

with $\mathbf{u}_w$ the wall's velocity, the temperature $T_m = T_e$ and the
pressure $p = p_e$, which the models hold constant across the layer, so
that $\rho = p/(RT)$ there.

### Coupling to the LES

On a modeled wall face the model's output replaces the viscous flux. The
fluid receives the traction and heat flux

$$
\begin{equation}
\mathbf{t}_w = -\tau_w\frac{\mathbf{u}_\parallel}{U_m}, \qquad
\dot{E}_w = q_w + \mathbf{u}_w\cdot\mathbf{t}_w,
\label{eq:wall-flux}
\end{equation}
$$

per unit area of the face, opposite to the velocity relative to the wall
and including the work of a moving wall; there is no normal viscous stress
and no SGS flux on the face (`ViscousFluxFunctor::modeled_flux`,
`src/numerics/viscous_flux.h`). The exterior state of the face is that of
a slip wall ([Walls](#walls)): the normal velocity
mirrored, the tangential velocity, density and pressure of the interior. The
convective flux therefore carries the pressure force only, and the
reconstruction, the gradients and the eddy viscosity of the wall cells see
no velocity jump to the wall: with the no-slip exterior state the wall
cell's gradient would hold the jump from the wall to a first cell in the log
layer, a shear the LES does not resolve. The wall temperature of an
isothermal modeled wall enters only through the model.

The models are evaluated at every stage of the time integration, after the
gradients of the viscous terms and the eddy viscosity, by one kernel over
the modeled wall faces of the owned cells. Their inputs are instantaneous,
not time-filtered. `[[forces]]` monitors of modeled zones report the
modeled traction and add the integrated heat flux into the fluid
([Probes and monitors](../guide/probes.md#wall-forces-forces)).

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
