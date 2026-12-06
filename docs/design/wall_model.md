# Wall-modeled large-eddy simulation

Status: stages 1 and 2 implemented (#256); stage 3 (#426) in progress:
the models' cost (section 11), the non-equilibrium layer (section 12) and gas
mixtures (section 13) implemented, the separating and resolution checks
planned (section 14).
Recommendations are marked **Decision**; the alternatives considered are
listed with each.

Mallard's LES ([les.md](les.md)) resolves the near-wall cycle: the first cell
is at $y^+ \approx 1$, and the cell count of a wall-bounded flow grows like
$Re_\tau^2$ (Choi & Moin 2012). Wall-modeled LES (WMLES) resolves only the
outer layer: a model supplies the wall shear stress and heat flux from the
LES state at some height above the wall, and the mesh scales with the
boundary-layer thickness, not with the viscous length. This document adds
WMLES for compressible flows with heat transfer on Mallard's unstructured
meshes, with physics-based models only (no machine-learned models:
maintainer decision).

## Goals

- **Compressible, with heat transfer.** Isothermal walls carry a modeled heat
  flux; the models hold at supersonic bulk Mach numbers with strong wall
  cooling.
- **Unstructured, mixed meshes**: the exchange location is a point, located in
  any cell type, not "the n-th cell" of a structured wall-normal line.
- **GPUs**: the models are per-face device functions without host round
  trips, captured in the step's CUDA graph.
- **Determinism**: results bitwise independent of the rank count; a
  restarted run reproduces an uninterrupted one bitwise.
- **No cost and no change without a wall model**: runs without one give
  byte-identical results.
- Works with the explicit LES (Sigma with Scotti's width, the hybrid flux,
  the dissipation budget) and with TENO and MUSCL near walls.

## Non-goals

- Machine-learned wall models.
- RANS and hybrid RANS/LES (DES, IDDES), whose "wall model" is a RANS layer
  resolved by the mesh.
- Roughness, transpiration, chemically reacting walls.

## Summary of decisions

| # | Decision | Main alternatives | Why |
|---|---|---|---|
| 1 | Wall-stress model: the model's `tau_w` and `q_w` replace the viscous flux of the wall face; the LES sees a no-penetration (slip) wall elsewhere | Slip-velocity models (Bose & Moin 2014); keeping the no-slip ghost | The standard WMLES coupling (Larsson et al. 2016; Bose & Park 2018); one flux, no change to the convective scheme |
| 2 | Exchange point a distance `h` along each wall face's inward normal (Kawai & Larsson 2012), at least about 3 cells off the wall | The first cell's value; the n-th cell of a wall-normal line | Removes the log-layer mismatch; a point is defined on any mesh |
| 3 | State at the point by linear reconstruction in the cell containing it: the cell average plus the LSQ gradient times the offset | The containing cell's average at its own height; trilinear interpolation of vertex values | Exact for linear fields on every cell type; uses gradients the RHS already has; one cell per point |
| 4 | Containing cells found at setup by a walk through faces; the halo deepened until every point's cell (and its gradient stencil) is local | Point-to-point messages from the owner of the point to the owner of the face | Reuses the halo machinery that already makes stencils rank-independent; no new communication in the time loop |
| 5 | Stage 1: the equilibrium ODE model (coupled thin-layer momentum and energy, mixing length with damping in semi-local units) | Algebraic laws of the wall (Reichardt, Spalding) | The classical compressible baseline (Kawai & Larsson 2012), with heat flux |
| 6 | **Stage 2, default: Griffin, Fu & Moin (2023)**, the inverse of their velocity transformation plus an algebraic temperature-velocity relation | The ODE model; flux-controlled compressible law of the wall | 2-4 times smaller `tau_w` and `q_w` errors than the ODE model in their channel and boundary-layer tests, most at strong heat transfer; marching, no tridiagonal solve |
| 7 | Edge state for that relation from a second point, `edge_distance` along the normal | Boundary-layer edge detection (Griffin, Fu & Moin 2021a) | Exact for channels (the centerline) and simple; edge detection is a later addition for developing boundary layers |
| 8 | Instantaneous inputs, evaluated at every stage | Time-filtered inputs (Yang et al. 2017) | Stateless: restarts are exact without new restart fields |
| 9 | Single gases first; gas mixtures after isothermal mixture walls (#295) | | The models need `cp`, `mu(T)`, `Pr`, and the heat flux path of mixture walls |

## 1. Coupling to the LES (decision 1)

A wall face with a wall model takes its momentum and energy flux from the
model:

$$
\begin{equation}
\mathbf{F}_\mathrm{momentum} = -\tau_w \mathbf{t}, \qquad
F_\mathrm{energy} = \mathbf{u}_\mathrm{wall} \cdot \mathbf{F}_\mathrm{momentum} + q_w
\label{eq:wall-flux}
\end{equation}
$$

with $\mathbf{t}$ the unit vector of the velocity at the exchange point relative to
the wall, tangential to the face, $\tau_w \ge 0$ the modeled wall shear stress,
and $q_w$ the modeled heat flux into the fluid (zero on adiabatic walls,
$q$ on heat-flux walls with the ODE model). There is no normal viscous
stress and no SGS flux on the face. The convective flux of the wall face is
unchanged: its mirror ghost has no mass flux, and the Riemann solvers and
the hybrid flux return the pressure force.

The ghost state seen by reconstruction and by the gradients is that of a
slip wall (mirrored normal velocity, interior temperature): with the
no-slip ghost the boundary cell's gradient would hold the jump from the wall
to a first cell that is in the log layer ($u_1 / (\Delta / 2)$), which feeds
the eddy viscosity and the MUSCL and TENO slopes of the wall cells with a
shear the LES does not resolve. With the slip ghost the boundary cell's
wall-normal gradient comes from the interior side only. The wall-resolved
path is unchanged.

Alternatives: slip-velocity models (Bose & Moin 2014; Bae et al. 2019)
impose a Robin condition on the velocity instead of a flux; they need a
dynamic procedure with test filtering (les.md, section 2.5, on why that is
hard on Mallard's meshes) and are kept as the optional comparison of stage 4.

## 2. Exchange location (decisions 2-4)

Kawai & Larsson (2012) showed that the "log-layer mismatch" of WMLES (a
15% error in $C_f$ when the model is fed the first cell's value) comes from
the under-resolution of the first few cells: the LES state there is
contaminated by numerical errors and by the SGS model's inaccuracy at the
grid scale. Taking the model's input from a height $h$ of several cells
($h \ge 3 \Delta$, and $h$ within the inner layer, $h \le 0.1\text{--}0.3\,\delta$)
removes it.

- **Exchange point.** For wall face $f$ with centroid $\mathbf{x}_f$ and inward unit
  normal $\mathbf{n}$, $\mathbf{x}_e = \mathbf{x}_f + h \mathbf{n}$. $h$ is `exchange_distance` (absolute), or
  `exchange_cells` times the wall cell's height $2 (\mathbf{x}_f - \mathbf{x}_c) \cdot \mathbf{n}$, which
  adapts to meshes whose near-wall spacing varies along the wall.
- **Interpolation.** $q(\mathbf{x}_e) = q_c + \nabla q_c \cdot (\mathbf{x}_e - \mathbf{x}_c)$ in the cell
  $c$ containing $\mathbf{x}_e$, for $q = \rho, \mathbf{u}, p$ and their LSQ gradients (the
  viscous gradients of the RHS); $T = p / (\rho R)$. It is exact for linear
  fields on any cell type, continuous in $h$ within a cell, and needs no
  vertex values. The containing cell's value at its own height ($h_f = (\mathbf{x}_c - \mathbf{x}_f) \cdot \mathbf{n}$, without interpolation) is the cheaper option for meshes whose
  near-wall cells are aligned with the wall; it is equivalent to the
  interpolation at the cell's centroid and is what structured codes do.
- **Location.** At setup, a walk from the wall cell through the face across
  which $\mathbf{x}_e$ lies most outside (the face with the largest $(\mathbf{x}_e - \mathbf{x}_\mathrm{face}) \cdot \mathbf{n}_\mathrm{out}$), translated across periodic seams, until $\mathbf{x}_e$ is inside the cell
  (the same test as the transmissive boundary's image search). The walk is
  on the local mesh (owned and halo cells). A point outside the domain (a
  thin region, a concave corner) is an input error naming the face.
- **MPI.** The point's cell must be local with a complete gradient stencil:
  owned, or in a halo layer below the deepest. When it is not, the halo is
  deepened on every rank and the setup after the mesh repeats, as for TENO's
  stencils ([mpi.md](mpi.md), section 6). Then the interpolated state, and
  hence the wall flux, is bitwise the same on any number of ranks. The cost
  is a deeper halo where a partition boundary runs parallel to a wall,
  within $h$ of it; the built-in partitioners cut boxes into slabs and
  columns, which in a channel run along the wall-normal direction.
  Exchanging only the needed cells (trimmed halo) is a possible later
  optimization.

## 3. Equilibrium ODE model (stage 1, decision 5)

Thin-layer, equilibrium (no convection, no pressure gradient) momentum and
energy equations along the wall-normal coordinate $y$ from the wall to $h$
(Kawai & Larsson 2012; Larsson et al. 2016):

$$
\begin{align}
\frac{\mathrm{d}}{\mathrm{d}y} \left[ (\mu + \mu_t) \frac{\mathrm{d}u}{\mathrm{d}y} \right] &= 0 \label{eq:ode-momentum} \\
\frac{\mathrm{d}}{\mathrm{d}y} \left[ (\mu + \mu_t)\, u \frac{\mathrm{d}u}{\mathrm{d}y}
  + c_p \left( \frac{\mu}{Pr} + \frac{\mu_t}{Pr_t} \right) \frac{\mathrm{d}T}{\mathrm{d}y} \right] &= 0 \label{eq:ode-energy} \\
\mu_t &= \kappa \rho y \sqrt{\tau_w / \rho} \left[ 1 - \exp(-y^* / A^+) \right]^2,
  \qquad y^* = \frac{y \sqrt{\rho \tau_w}}{\mu} \label{eq:ode-eddy-viscosity}
\end{align}
$$

with $\kappa = 0.41$, $A^+ = 17$, $Pr_t = 0.9$, the gas's $\mu (T)$ and $Pr$, and
$p$ constant across the layer ($\rho = p / (R T)$). Boundary conditions:
$u = 0$, and $T = T_w$ (isothermal), $-k\, \mathrm{d}T/\mathrm{d}y = q$ (heat-flux, adiabatic
$q = 0$) at the wall; $u = U_e$, $T = T_e$ at $y = h$, with $U_e$ the
tangential speed relative to the wall at the exchange point.

- **Discretization.** 64 nodes, geometrically stretched (ratio 1.1, first
  spacing $2.47\times 10^{-4} h$, so $y_1^+ < 1$ for $h^+$ up to 4000). Both equations say
  a flux is constant across the layer, $(\mu + \mu_t)\, \mathrm{d}u/\mathrm{d}y = \tau_w$ and
  $k_\mathrm{eff}\, \mathrm{d}T/\mathrm{d}y + \tau_w u = -q_w$, so for given $\mu_t$ and properties $u$
  and $T$ follow by quadrature (Simpson's rule on each interval, with
  midpoint values) and the boundary values fix $\tau_w$ and $q_w$ (or $T_w$
  on heat-flux walls). $\mu_t$, the properties and $\tau_w$ are iterated to a
  fixed point, accelerated by secant steps on $\tau_w$, until $\tau_w$
  changes by less than $10^{-10}$ relatively: 4-5 iterations from $h^+ = 5$ to
  7000 at constant properties, 8-20 with strong heating (at most 200).

## 4. Inverse velocity transformation model (stage 2, decision 6)

Griffin, Fu & Moin (2021b) proposed the velocity transformation

$$
\begin{equation}
S_t^+ = \frac{S_\mathrm{eq}^+}{1 + S_\mathrm{eq}^+ - S_\mathrm{TL}^+}, \qquad
S_\mathrm{eq}^+ = \frac{1}{\mu^+} \frac{\mathrm{d}U^+}{\mathrm{d}y^*}, \qquad
S_\mathrm{TL}^+ = \mu^+ \frac{\mathrm{d}U^+}{\mathrm{d}y^+}
\label{eq:gfm-transformation}
\end{equation}
$$

($U^+ = U / u_\tau$, $y^+$ in wall units, $y^*$ in semi-local units, $\mu^+ = \mu / \mu_w$, $\rho^+ = \rho / \rho_w$) that maps compressible profiles with and
without heat transfer onto the incompressible law $\mathrm{d}U_t^+/\mathrm{d}y^* = S_t^+$.
Griffin, Fu & Moin (2023) invert it: given the incompressible law (the
constant-property version of the ODE model of section 3, $S_t^+ = 1 / (1 + \kappa y^* [1 - \exp(-y^* / A^+)]^2)$, $\kappa = 0.41$, $A^+ = 17$) and a
temperature-velocity relation, the compressible profile follows by
integrating

$$
\begin{equation}
\frac{\mathrm{d}U^+}{\mathrm{d}y^*} = \left[ \frac{1}{\mu^+ S_t^+} - \frac{1}{\mu^+}
  + \sqrt{\rho^+} \left( 1 + \frac{y^+}{2 \rho^+} \frac{\mathrm{d}\rho^+}{\mathrm{d}y^+}
  - \frac{y^+}{\mu^+} \frac{\mathrm{d}\mu^+}{\mathrm{d}y^+} \right) \right]^{-1}
\label{eq:gfm-inverse}
\end{equation}
$$

from the wall. The temperature-velocity relation is the generalized Reynolds
analogy of Zhang et al. (2014), with its quadratic coefficient set by the
exchange point so that it passes through $(U_m, T_m)$ exactly ($\eqref{eq:reynolds-analogy}$):

$$
\begin{align}
T &= T_w + s\, Pr\, (T_r - T_w) \frac{U}{U_e} \left( 1 - \frac{U}{U_m} \right)
  + \left( \frac{U}{U_m} \right)^2 (T_m - T_w) \label{eq:reynolds-analogy} \\
T_r &= T_e + \frac{r U_e^2}{2 c_p}, \qquad r = Pr^{1/3}, \qquad s = 1.14 \label{eq:recovery-temperature} \\
q_w &= \frac{s\, \tau_w c_p (T_w - T_r)}{U_e} \label{eq:gfm-heat-flux}
\end{align}
$$

($q_w$ is $-k_w\, \mathrm{d}T/\mathrm{d}y$ at the wall of this profile). Unknown: $\tau_w$.

- **Discretization.** On the grid of section 3, from node $j$ to $j + 1$
  the transformation $\eqref{eq:gfm-transformation}$ is applied in difference form, $S_\mathrm{eq}^+ = \mathrm{d}U^+ / (\mu^+ \mathrm{d}y^*)$, $S_\mathrm{TL}^+ = \mu^+ \mathrm{d}U^+ / \mathrm{d}y^+$ with $\mu^+$ the mean of the two nodes and
  $S_t^+$ averaged over the interval in $y^*$ (Simpson's rule): solving for
  the increment gives $\mathrm{d}U^+ = S_t^+ / [(1 - S_t^+) / (\mu^+ \mathrm{d}y^*) + S_t^+ \mu^+ / \mathrm{d}y^+]$. $\mathrm{d}y^*$ depends on the temperature (hence on $U$) at node $j + 1$,
  so each step predicts $U_{j+1}$ from the previous increment and corrects
  it three times. The differences of $y^*$
  carry the density and viscosity derivatives of the differential form
  exactly. With constant properties $\mathrm{d}U^+ = S_t^+ \mathrm{d}y^+$.
- **Shooting.** $U(h)$ increases with $\tau_w$; the root of $\log U(h; \tau_w) = \log U_m$, nearly linear in $\log \tau_w$, is found by secant steps
  on $\log \tau_w$ from the larger of the laminar and log-law estimates, to
  $10^{-9}$: 4-7 profile evaluations.
- **Accuracy** (unit tests): with constant properties both models agree
  with the integral of the incompressible law to $10^{-5}$ from $h^+ = 1$ to
  $10^4$; with variable properties each agrees with an RK4 solution of its
  differential equations on a fine grid to $3\times 10^{-5}$ ($\tau_w$, $q_w$).
- **Inputs.** $U_m$, $T_m$, $p$ at the exchange point; $T_w$; $U_e$, $T_e$ at
  the edge (section 5); the gas's $\mu (T)$, $c_p$, $Pr$. Adiabatic walls take
  $T_w = T_r$ ($q_w = 0$); heat-flux walls are not supported by this model
  (the ODE model is).
- **Why the default.** In Griffin et al.'s WMLES of the channels of Trettel
  & Larsson (2016) ($M_b$ = 0.7-4, $-B_q$ up to 0.19), the errors of the ODE
  model in $\tau_w$ and $q_w$ grow with the heat transfer while theirs stay
  small and independent of it; a priori, over 48 channels, pipes and
  boundary layers, they are within a few percent. It needs no tridiagonal
  solve, and its incompressible limit is the ODE model's (tested).

## 5. Edge state (decision 7)

The relation of section 4 needs the edge (or centerline) velocity and
temperature. Griffin et al. find the boundary-layer edge with their general
method (Griffin, Fu & Moin 2021a), which integrates the vorticity along the
wall normal. Mallard samples a second point, $\mathbf{x}_f + \mathtt{edge\_distance}\,\mathbf{n}$, like
the exchange point: in channels and pipes `edge_distance` is the half-height
(the centerline), in boundary layers an estimate of $\delta$. $U_e$ is
clipped from below at $U_m$. Edge detection along normals is planned with
stage 3, when developing and separating boundary layers need it.

## 6. Determinism, restarts and the time loop (decision 8)

- The wall flux of a face is a function of the state and gradients of two
  local cells (exchange, edge), computed with fixed iteration rules, so it
  is the same on any number of ranks when those cells' values are (section
  2). No reduction enters.
- Inputs are instantaneous and the models keep no state between stages, so
  restarts are exact without new restart variables. Time filtering of the
  inputs (Yang et al. 2017), helpful for very coarse meshes, would add a
  per-face restart field and is deferred.
- The models run at every RHS evaluation, after the viscous gradients, as
  one kernel over the wall faces; the force monitors evaluate them from the
  current state (after a halo exchange) and report the modeled stress.

## 7. Implementation

- Input, per `[[boundaries]]` wall entry: a `wall_model` table with `model`
  (`"gfm"`, the default, or `"equilibrium"`), `exchange_distance` or
  `exchange_cells`, `edge_distance` (GFM, isothermal and adiabatic walls),
  and optional constants $\kappa$, `A_plus`, $Pr_t$ (ODE), $s$ (GFM).
  Requires `[physics] type = "navier_stokes"` and a single gas.
- `wall_model.h`: the models as device functions on plain values (unit
  tested on the host); `WallModelFunctor` per wall face; the face index and
  modeled flux in `WallModelFlux`, read by `ViscousFluxFunctor` and the force
  monitors.
- `BoundaryCondition::modeled` switches the wall's ghost to slip and its
  viscous flux to the model's.
- Output: `TAU_W` and `Q_W` are not cell fields; the `[[forces]]` files of
  modeled zones add a column `Q`, the heat flux into the fluid integrated
  over the zone, after the viscous force.

## 8. Tests

- **Models, incompressible limit**: at constant properties both models give
  the $\tau_w$ of the integral of $(1 + \kappa y^+ D)\, \mathrm{d}U^+/\mathrm{d}y^+ = 1$ (evaluated
  independently by quadrature) within 0.5%, from $h^+ = 1$ to $10^4$.
- **Laminar limit**: Couette flow with heat transfer at $h^+ \ll 1$: the ODE
  model's $\tau_w = \mu U / h$ and $q_w = -(k (T_e - T_w) + \mu U^2 / 2) / h$.
- **GFM relation**: the profile passes through $(U_m, T_m)$; $q_w$ equals
  the Reynolds analogy; adiabatic walls give $q_w = 0$ and $T_w = T_r$.
- **Exchange points**: on hexahedra, tetrahedra, prisms, pyramids and the
  mixed box, the located cell contains the point and a linear field is
  reconstructed exactly at it; periodic seams are crossed.
- **Solver**: a channel with modeled walls and the laminar-limit model gives
  the exact wall stress of the steady laminar solution; the wall flux
  balances the mass-flow force in a statistically steady channel.
- **MPI and restarts**: 1, 2 and 3 ranks bitwise identical with both models;
  a restarted run matches the uninterrupted one bitwise.

## 9. Validation

Coarse WMLES of channels (GPU budget: four A100s), Sigma with Scotti's
width, hybrid flux, MUSCL without limiter, `exchange_distance = 0.3 delta`,
uniform hexahedra of $\delta / 12$ (the resolution of Griffin et al.), box
$2\pi \times 2 \times \pi$, mass flow held, isothermal walls. Each case runs with both
models.

1. **Incompressible-like channel**, $M_b = 0.2$, at $Re_\tau$ = 2000 and 5200
   against Lee & Moser (2015): $C_f$ and $U^+(y)$. Bulk Reynolds numbers of
   their runs ($2 \delta U_b / \nu$ = 86,957 and 250,000).
2. **Compressible isothermal channels**, $M_b = U_b / c_w$ = 1.7 and 3.0
   ($Re_\tau^*$ = 590) of Trettel & Larsson (2016), the a posteriori cases of
   Griffin et al. (2023), with $\mu \sim T^{0.75}$, $Pr = 0.7$, the body force's
   work as the only energy source: $Re_\tau$ (hence $\tau_w$), $B_q = q_w / (c_p T_w \rho_w u_\tau)$ and the centerline temperature from $Re_\tau^*$ (for
   $\mu \sim T^{0.75}$, $T_c / T_w = (Re_\tau / Re_\tau^*)^{0.8}$), against their
   table 1.

Results: section 10.

## 10. Results

`examples/channel_wmles` (`examples/channel_wmles/wmles_channel.py`): the setup of section 9
on 72 x 24 x 36 uniform hexahedra ($h / 12$), statistics over t = 200 to the
end (1200 $h/U_b$: 42-46 $h/u_\tau$ for Lee & Moser's cases; 800 $h/U_b$: 19-26
$h/u_\tau$ for Trettel & Larsson's), both walls, `exchange_distance = 0.3 h`.

Incompressible-like channels ($M_b = 0.2$), against Lee & Moser (2015):

| Case | Model | `Re_tau` | `Cf` | `U+` at y/h = 0.1 / 0.3 / 0.5 |
|---|---|---|---|---|
| `Re_tau` = 1995 | GFM | 2021.7 (+1.4%) | +2.1% | 17.51 / 20.69 / 22.45 (18.13 / 21.12 / 22.66) |
| | ODE | 2018.8 (+1.2%) | +1.8% | 17.55 / 20.72 / 22.46 |
| `Re_tau` = 5186 | GFM | 5240.9 (+1.1%) | +1.5% | 19.91 / 23.01 / 24.78 (20.57 / 23.48 / 24.95) |
| | ODE | 5233.2 (+0.9%) | +1.2% | 19.94 / 23.05 / 24.81 |

Isothermal supersonic channels ($Re_\tau^* \approx 590$), against Trettel & Larsson
(2016) as tabulated by Griffin et al. (2023); $Re_\tau^2 = \tau_w \rho_w h^2 / \mu_w^2$:

| Case | Model | `Re_tau` | `Re_tau^2` | `B_q` | `T_c / T_w` |
|---|---|---|---|---|---|
| `M_b` = 1.7 | GFM | 991.5 (+2.9%) | +5.9% | -0.0501 (+1.3%) | 1.482 (+0.2%) |
| | ODE | 977.1 (+1.4%) | +2.8% | -0.0509 (+3.0%) | 1.449 (-2.1%) |
| `M_b` = 3.0 | GFM | 1914.4 (+3.9%) | +8.0% | -0.1156 (+0.5%) | 2.506 (+0.7%) |
| | ODE | 1880.1 (+2.1%) | +4.2% | -0.1197 (+4.1%) | 2.402 (-3.4%) |

- **Incompressible limit.** Both models give $C_f$ within 2.1% of the DNS at
  both Reynolds numbers on a mesh of 12 cells per half-height, the same
  resolution in outer units at 2000 and 5200; the two models agree to 0.3%
  (they are the same law there). The mean velocity is within 4% of the DNS
  between 0.1 h and 0.8 h, below it near the exchange point, as is usual in
  coarse WMLES.
- **Heat transfer.** GFM's wall heat flux (0.5-1.3%) and centerline
  temperature (0.2-0.7%) are 3-6 times closer to the DNS than the ODE
  model's (3.0-4.1%; -2.1 to -3.4%), the improvement Griffin et al. report.
- **Wall shear.** Here GFM is not better: its $Re_\tau$ is 2.9% and 3.9% high
  against the ODE model's 1.4% and 2.1%. $Re_\tau$ includes the wall
  density, which follows the temperature profile (GFM's $\rho_w / \rho_b$ is
  2-5% higher than the ODE's, consistent with its colder near-wall layer
  relative to the centerline); the DNS's wall density is not tabulated, so
  $\tau_w$ alone cannot be separated. Griffin et al.'s WMLES used a different
  solver, mesh topology and SGS model; a resolution study (24 cells per
  half-height) is the next check.
- **Statistics.** The supersonic windows are short (19-26 $h/u_\tau$); block
  averages over four sub-windows scatter by 0.2% in $Re_\tau$.
- **Cost.** The models run per wall face and stage as single-thread
  device functions. On this mesh (62,208 cells, 5184 wall faces) a step
  took 5.4 ms on an A100 shared by two runs (12 M cells/s), against 4.5 ms
  for the 262,144 cells of the wall-resolved `channel_les` (58 M cells/s):
  the models' kernel is latency-bound at a few thousand faces. Parallelizing each face's model
  over a team, or evaluating it once per step, are the options if it
  matters on production meshes.

## 11. Cost of the models (stage 3)

`examples/channel_wmles` (`lm2000.toml`: 62,208 cells, 5184 wall faces)
spends most of its step in the wall model. On two CPU threads (Apple M-series,
Threads backend) a step takes 541 ms with GFM walls and 302 ms with ODE walls
against 98 ms with the same walls unmodeled; on an A100 the step ran at 12 M cells/s against 58 M
for the 262,144-cell wall-resolved `channel_les` (section 10). Per face and
stage, GFM marches its 64-node profile once per shooting evaluation, each
node with three corrections (a viscosity, a square root and two
exponentials): 6.5 evaluations on average before, about 1200 node updates,
60-100 us on one CPU core.

- **One team per face.** A team parallelizes work whose pieces are
  independent. The ODE model's points are (127 property evaluations per
  iteration), not its quadratures, which are sums in order. GFM has none:
  its march is a recurrence (node $j + 1$ needs node $j$'s velocity, whose
  temperature sets $y^*$), and each secant step needs the one before.
  Evaluating several $\tau_w$ candidates at once in a team halves the
  latency at several times the work, a loss on CPUs and on meshes large
  enough to fill the GPU.
- **Once per step** (the first stage's stress for all three): a third of the
  work, but the wall flux of the later stages lags their state, first order
  in time for that term. Not taken.
- **Warm start** from the previous stage's stress: about 3 evaluations
  instead of 4.3 (below), for a per-face field kept between stages and,
  for exact restarts, a cold first stage. Not worth it.
- **Decision: fewer evaluations for the same root.** The first step is a
  Newton step with the slope of the incompressible law at the exchange
  height, $\mathrm{d}\ln U/\mathrm{d}\ln\tau_w \approx (1 + y^* S_t^+/U^+)/2$, instead of a
  fixed $-2f$; the iteration stops on the secant method's own error estimate
  (the product of the last two steps below $10^{-10}$, the last below
  $10^{-4}$), accepting the next estimate without evaluating it, instead of
  evaluating once more after convergence. Over 630 inputs (Mach 0.2-4, $h^*$
  from $10^{-2}$ to $10^5$, exchange-to-wall temperature ratios 0.5-4,
  isothermal and adiabatic walls) the evaluations drop from 6.5 to 4.3 on
  the 620 cases both versions converge, and the stresses and heat fluxes
  agree within $8\times 10^{-12}$; the other 10 (hot walls at Mach 4), where the
  fixed first step overshot to NaN or stopped unconverged, now converge.
- **Damping.** Beyond $y^+/A^+ = 38$, $\exp(-y^+/A^+)$ is below half an ulp of 1,
  so $[1 - \exp(-y^+/A^+)]^2$ is exactly 1 and the exponential is skipped:
  bitwise the same, 1.6 times faster for the ODE model, whose iterations
  evaluate every point at $y^* > 646$ again.

Result, on the same two threads (medians of four interleaved runs of 40
steps on a shared host): GFM walls 541 → 377 ms per step (1.4 times; the
model's share 443 → 279 ms, 1.6 times), ODE walls 302 → 170 ms (1.8 times;
the model's share 204 → 72 ms, 2.8 times). After 20 steps from the same
restart, the ODE run is bitwise that of before and the GFM run within
$2\times 10^{-15}$ relative.

## 12. Non-equilibrium layer (stage 3)

Thin-layer momentum along the tangent $\mathbf{t}$ of the exchange velocity, with
the non-equilibrium terms of the LES at the exchange point held constant
across the layer (Hoffmann & Benocci 1995; Wang & Moin 2002, without their
dynamic $\kappa$):

$$
\begin{equation}
\frac{\mathrm{d}}{\mathrm{d}y}\left[(\mu + \mu_t)\frac{\mathrm{d}u}{\mathrm{d}y}\right] = F, \qquad
F = \mathbf{t}\cdot\left[\nabla p + \rho\,(\mathbf{u}\cdot\nabla)\mathbf{u} - \rho\,\mathbf{g} - \mathbf{f}\right]_{\mathbf{x}_e}
\label{eq:noneq-momentum}
\end{equation}
$$

($\mathbf{g}$ gravity, $\mathbf{f}$ the `[source] mass_flow` force per unit volume), so that
$(\mu + \mu_t)\,\mathrm{d}u/\mathrm{d}y = \tau_w + F y$: one more quadrature in the ODE
model, $\tau_w = (U - F \int y / c\, \mathrm{d}y) / \int 1/c\, \mathrm{d}y$, and $\tau_w$ may
change sign (reversed flow under the exchange point). The mixing length
takes its velocity scale from the local total stress,
$\mu_t = \kappa \rho y \sqrt{|\tau_w + F y| / \rho}\, D$, so that it does not
vanish at separation; $F = 0$ gives the equilibrium model bitwise. The
energy equation keeps its equilibrium form with the new velocity profile.
Inputs: the LSQ gradients at the exchange point (already reconstructed);
the cost is that of the ODE model.

Decisions:

- **Opt-in**: `model = "non_equilibrium"`; `equilibrium` ignores $F$ and
  stays bitwise what it was (over 1260 inputs of the host sweep, with the
  build's `-ffp-contract=off`), and so does `non_equilibrium` with $F = 0$.
- **Convection included** with the pressure gradient (Park & Moin 2014:
  pressure gradient alone over-predicts the non-equilibrium response, the two
  nearly cancel in the inner layer of mild pressure gradients).
- **Body forces**: $\mathbf{f}$ is gravity ($\rho\mathbf{g}$) and the
  `mass_flow` force per unit volume, which in a periodic channel stands in for
  the mean pressure gradient. The mass flow force of a stage cancels that
  stage's other terms, the wall flux among them, so the model takes the
  previous stage's; restart files carry it (`MASS_FLOW_FORCE`), and restarts
  stay bitwise exact. Not with gas mixtures (their stage computes no
  primitive gradients) or a rotating frame yet, and `[[sources]]` expressions
  are left out (#1729).
- **No dynamic $\kappa$ (consistency error kept and documented)**: in a
  channel $F = -\tau_w/\delta$. With the velocity scale of $\mu_t$ taken
  from the local stress, $\mathrm{d}u^+/\mathrm{d}y^+ \approx
  \sqrt{1 - y/\delta}/(\kappa y^+)$ in the log layer, so $U^+(h)$ drops by
  about $h/(2\kappa\delta)$ (an earlier estimate of 7% assumed the wall's
  velocity scale throughout). Measured a priori with the model itself (the $U(h)$ that gives the equilibrium model
  $u_\tau = 1$, then $F = -\tau_w/\delta$ to a fixed point):

    | Re$_\tau$ | $h/\delta$ = 0.05 | 0.1 | 0.2 | 0.3 |
    |---|---|---|---|---|
    | 550 | +1.0% | +1.5% | +2.6% | +3.8% |
    | 2000 | +0.6% | +1.2% | +2.3% | +3.4% |
    | 5200 | +0.6% | +1.1% | +2.1% | +3.0% |

    The a-posteriori channel runs (the examples at $h = 0.3$ with
    `non_equilibrium`) are queued with the resolution study. Wang & Moin's
    dynamic $\kappa$ removes the error at the price of averaged resolved
    stresses (state): #1726.

- **Deferred**: GFM under pressure gradient (Griffin et al.'s extension,
  #1727) and boundary-layer edge detection (Griffin, Fu & Moin 2021a, #1728); the separating case runs the non-equilibrium ODE model, which
  needs no edge.

Tests: laminar Couette-Poiseuille flow, whose exact wall stress
$\tau_w = \mu U/h - F h/2$ the equilibrium model misses by $F h/2$
(reversed stress included), at the model level; laminar channels driven by
`mass_flow` and by gravity between modeled walls, which hold the Poiseuille
profile (the equilibrium model lowers the stress to 0.73 of it at a held mass
flow, and lets the gravity-driven flow speed up by 37%); $F = 0$ bitwise the
equilibrium model; a restart with the mass flow force bitwise exact.

## 13. Gas mixtures (stage 3)

The models take $c_p$, $R$ and $Pr = c_p\mu/\lambda$ of the exchange point's
composition (frozen across the layer), and $\mu(T)$ as the power law through
the mixture viscosity at the wall and at the exchange temperatures (two
mixture-averaged evaluations per face and stage, exact at both ends).
Walls stay non-catalytic ($\mathbf{j}_k\cdot\mathbf{n} = 0$, #295), so the
modeled energy flux is $\mathbf{u}_w\cdot\mathbf{F} + q_w$ with no enthalpy
diffusion. Test: air (O$_2$, N$_2$) at 300 K and $h^+$ of hundreds carries
the stress and takes the momentum of the perfect gas with its $R$ and $\mu$
(within $2\times 10^{-5}$), 60 times the resolved wall's.

## 14. Separation and resolution (stage 3)

- **Backward-facing step** of Driver & Seegmiller (1985) ($Re_h$ = 37,400,
  expansion ratio 1.125, $\delta = 1.5h$ at $x = -4h$): reattachment at
  $x_r / h = 6.26 \pm 0.10$, $C_f$ and $C_p$ along the lower wall, against
  NASA's turbulence modeling resource; spanwise periodic, synthetic inflow
  (`[boundaries.turbulence]`), $\delta/12$ cells, equilibrium and
  non-equilibrium models. The step fixes the separation point, so it tests
  the recovery after reattachment more than the separation itself; the
  NASA hump (pressure-induced separation) is the next case.
- **Resolution**: the channels of section 10 at 24 cells per half-height
  (144 x 48 x 72), both models, to separate the models' error from the
  mesh's.

## 15. Stages

1. **Equilibrium ODE model** with the off-wall exchange point, the coupling
   (section 1), tests. Implemented.
2. **GFM model** (default), edge sampling, channel validation
   (`examples/channel_wmles`, section 10). Implemented.
3. **Non-equilibrium**: the pressure-gradient (and convection) terms of the
   thin-layer equations, $\mathrm{d}/\mathrm{d}y[(\mu + \mu_t)\, \mathrm{d}u/\mathrm{d}y] = \mathrm{d}p/\mathrm{d}x$ (+ the
   integrated convective terms, Park & Moin 2014 style) for adverse pressure
   gradients and separation, with the pressure-gradient extension of the
   inverse-transformation model of Griffin et al. (CTR briefs); edge
   detection along normals (Griffin, Fu & Moin 2021a). Validation: a
   separating case (NASA wall-mounted hump, Greenblatt et al. 2006, or the
   Boeing Gaussian bump), compressible boundary layers with synthetic inflow
   (`[boundaries.turbulence]`) at $M_e$ = 2-6. Optionally time-filtered
   inputs. Sections 11-14.
4. **Optional comparisons**: slip-wall models (Bose & Moin 2014; Bae et al.
   2019); the flux-controlled compressible law of the wall (arXiv:2512.04688)
   as a cross-check.
5. **Gas mixtures**: the models with the mixture's $c_p$, $\mu$ and $Pr$
   frozen at the exchange point's composition, zero species flux at the
   wall, on the isothermal mixture walls of #295.

## References

DOIs checked against Crossref.

- Bae, Lozano-Durán, Bose & Moin 2019, *J. Fluid Mech.* 859, 400. [doi:10.1017/jfm.2018.838](https://doi.org/10.1017/jfm.2018.838)
- Bose & Moin 2014, *Phys. Fluids* 26, 015104. [doi:10.1063/1.4849535](https://doi.org/10.1063/1.4849535)
- Bose & Park 2018, *Annu. Rev. Fluid Mech.* 50, 535. [doi:10.1146/annurev-fluid-122316-045241](https://doi.org/10.1146/annurev-fluid-122316-045241)
- Cabot & Moin 2000, *Flow Turbul. Combust.* 63, 269. [doi:10.1023/A:1009958917113](https://doi.org/10.1023/A:1009958917113)
- Choi & Moin 2012, *Phys. Fluids* 24, 011702. [doi:10.1063/1.3676783](https://doi.org/10.1063/1.3676783)
- Driver & Seegmiller 1985, *AIAA J.* 23, 163. [doi:10.2514/3.8890](https://doi.org/10.2514/3.8890)
- Greenblatt, Paschal, Yao, Harris, Schaeffler & Washburn 2006, *AIAA J.* 44, 2820. [doi:10.2514/1.13817](https://doi.org/10.2514/1.13817)
- Griffin, Fu & Moin 2021a, *Phys. Rev. Fluids* 6, 024608. [doi:10.1103/PhysRevFluids.6.024608](https://doi.org/10.1103/PhysRevFluids.6.024608)
- Griffin, Fu & Moin 2021b, *Proc. Natl. Acad. Sci.* 118, e2111144118. [doi:10.1073/pnas.2111144118](https://doi.org/10.1073/pnas.2111144118)
- Griffin, Fu & Moin 2023, *J. Fluid Mech.* 970, A36 (arXiv:2307.04958). [doi:10.1017/jfm.2023.627](https://doi.org/10.1017/jfm.2023.627)
- Hoffmann & Benocci 1995, in *Advances in Turbulence V*, Springer, 222. [doi:10.1007/978-94-011-0457-9_40](https://doi.org/10.1007/978-94-011-0457-9_40)
- Kawai & Larsson 2012, *Phys. Fluids* 24, 015105. [doi:10.1063/1.3678331](https://doi.org/10.1063/1.3678331)
- Larsson, Kawai, Bodart & Bermejo-Moreno 2016, *Mech. Eng. Rev.* 3, 15-00418. [doi:10.1299/mer.15-00418](https://doi.org/10.1299/mer.15-00418)
- Lee & Moser 2015, *J. Fluid Mech.* 774, 395. [doi:10.1017/jfm.2015.268](https://doi.org/10.1017/jfm.2015.268)
- Park & Moin 2014, *Phys. Fluids* 26, 015108. [doi:10.1063/1.4861069](https://doi.org/10.1063/1.4861069)
- Trettel & Larsson 2016, *Phys. Fluids* 28, 026102. [doi:10.1063/1.4942022](https://doi.org/10.1063/1.4942022)
- van Driest 1956, *J. Aeronaut. Sci.* 23, 1007. [doi:10.2514/8.3713](https://doi.org/10.2514/8.3713)
- Wang & Moin 2002, *Phys. Fluids* 14, 2043. [doi:10.1063/1.1476668](https://doi.org/10.1063/1.1476668)
- Yang, Park & Moin 2017, *Phys. Rev. Fluids* 2, 104601. [doi:10.1103/PhysRevFluids.2.104601](https://doi.org/10.1103/PhysRevFluids.2.104601)
- Zhang, Bi, Hussain & She 2014, *J. Fluid Mech.* 739, 392. [doi:10.1017/jfm.2013.620](https://doi.org/10.1017/jfm.2013.620)
