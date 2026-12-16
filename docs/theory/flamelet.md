# Tabulated chemistry: flamelet/progress variable

With `physics.gas = "flamelet"` the species of a mechanism give way to two
transported scalars, the mixture fraction $Z$ and the progress variable
$C$, and the gas's thermodynamics, transport and the source of $C$ come
from a table of precomputed flamelets: the flamelet/progress variable
model (FPV) of [Pierce & Moin 2004](../references.md#pierce-moin-2004) and
[Ihme & Pitsch 2008](../references.md#ihme-pitsch-2008) for non-premixed
flames (table model `fpv`), or premixed flames by flame prolongation of
ILDM ([Gicquel, Darabiha & Thévenin 2000](../references.md#gicquel-2000);
`fpi`), with the compressible thermodynamics of
[Saghafian, Terrapon & Pitsch 2015](../references.md#saghafian-2015)
(`src/physics/flamelet.h`, `src/chemistry/flamelet_table.h`). Both models
use the same equations and lookup; only the flamelets in the table differ.
Mallard reads tables and does not generate them: the format is
[table_format.md](../design/table_format.md). Usage:
[Tabulated chemistry (flamelets)](../guide/flamelet.md); design:
[flamelet design notes](../design/flamelet.md).

With `[les]` the quantities of this chapter are filtered, as in
[Large-eddy simulation](les.md#filtered-equations), with $\widetilde{Z''^2}$
the subgrid variance of $Z$; filter symbols are dropped below, and
$Z_v$ stands for the variance. Without `[les]`, $Z_v = 0$.

## Transported scalars

$Z$ is the mixture fraction (1 in the fuel stream, 0 in the oxidizer), and
$C = \sum_k w_k Y_k$ the progress variable, with the weights $w_k$ of the
table's `/model_data/progress_variable` (for example $C = Y_\mathrm{H_2O}$
for hydrogen). $\rho Z$ and $\rho C$ take the place of the partial densities
of eq. (2) of [Governing equations](governing_equations.md#conservation-laws)
(`Gas::Z`, `Gas::C`), and obey

$$
\begin{equation}
\begin{aligned}
\partial_t(\rho Z) + \nabla\cdot(\rho\mathbf{u}Z) &= \nabla\cdot\big((\rho D + \rho D_t)\nabla Z\big), \\
\partial_t(\rho C) + \nabla\cdot(\rho\mathbf{u}C) &= \nabla\cdot\big((\rho D + \rho D_t)\nabla C\big) + \dot\omega_C,
\end{aligned}
\label{eq:transported-scalars}
\end{equation}
$$

with $\rho D_t = \mu_t/Sc_t$ in LES and the source $\dot\omega_C$ of
[below](#source-of-the-progress-variable). The momentum and energy
equations are unchanged, with $\rho E$ including the formation energies.
Each scalar is reconstructed and limited on its own, since they are not
mass fractions that sum to one.

## The table

An FPV table holds the steady counterflow flamelets of the whole S-curve:
the stable (burning) branch from low strain to extinction, the unstable
branch back from extinction toward low strain, and the extinguished
branch of pure mixing ($C = 0$). Each flamelet is a profile in $Z$; at each
$Z$ the flamelets, ordered by $C$, span the progress variable, so that
ignition, extinction and lifted flames move through states the table
holds. The S-curve of the guide's sample table (H2/N2 against air):

![S-curve of the sample table's counterflow flamelets: peak temperature and source of C against the stoichiometric scalar dissipation rate, with the stable, unstable and extinguished branches, and the temperature of flamelets of each branch against the mixture fraction](../images/guide/flamelet_s_curve-light.svg#gh-light-mode-only)
![S-curve of the sample table's counterflow flamelets: peak temperature and source of C against the stoichiometric scalar dissipation rate, with the stable, unstable and extinguished branches, and the temperature of flamelets of each branch against the mixture fraction](../images/guide/flamelet_s_curve-dark.svg#gh-dark-mode-only)

The generator averages each flamelet quantity $\phi$ over a presumed PDF,
a beta distribution in $Z$ of mean $Z$ and variance $Z_v$, and a delta
in the flamelet parameter
([Ihme & Pitsch 2008](../references.md#ihme-pitsch-2008)). The table's axes
are

$$
\begin{equation}
Z, \qquad
S_Z = \frac{Z_v}{Z(1 - Z)}, \qquad
\Lambda = \frac{C - C_\mathrm{min}(Z, S_Z)}{C_\mathrm{max}(Z, S_Z) - C_\mathrm{min}(Z, S_Z)},
\label{eq:the-table}
\end{equation}
$$

(`Z`, `SZ` and `LAMBDA`), with $C_\mathrm{min}$ and $C_\mathrm{max}$ the
least and largest mean $C$ of the table at $(Z, S_Z)$, stored as fields on
the first two axes. Each node holds the fields the solver reads (`T0`,
`E0`, `R`, `GAMMA0`, `A_GAMMA`, `MU`, `KAPPA`, `CP`, `OMEGA_C`, `RHO0`),
and the output fields (`HRR`, `Y_<species>`).

## Lookup

A lookup maps the transported $(Z, Z_v, C)$ to a table point and
interpolates there (`FPVMap::locate`, `TableView::evaluate`):

1. $S_Z = Z_v/(Z(1 - Z))$, clamped to $[0, 1]$, and 0 where
    $Z(1 - Z) \le 10^{-12}$;
2. $C_\mathrm{min}$ and $C_\mathrm{max}$ interpolated bilinearly at
    $(Z, S_Z)$;
3. $\Lambda$ by eq. $\eqref{eq:the-table}$, clamped to $[0, 1]$, and 0
    where $C_\mathrm{max} = C_\mathrm{min}$ (at the pure streams, where
    every flamelet is the same state).

On each axis, whose nodes may be non-uniform, the coordinate is clamped to
the end nodes and its cell found by bisection; a field is then
interpolated multilinearly over the $2^3$ nodes of the cell,

$$
\begin{equation}
\phi = \sum_{\mathbf{s} \in \{0, 1\}^3}\ \prod_{a=1}^{3}\big(s_a t_a + (1 - s_a)(1 - t_a)\big)\,\phi_{\mathbf{i} + \mathbf{s}},
\label{eq:lookup}
\end{equation}
$$

with $\mathbf{i}$ the cell's lower node and $t_a$ the fraction across it
on axis $a$, summed in a fixed order in double precision (float32 tables
are stored and read in float32). Since the table's $C$ at a point is
$C_\mathrm{min} + \Lambda(C_\mathrm{max} - C_\mathrm{min})$, the table
returns the transported $C$ itself wherever it lies within the bounds; the
mapping needs no iteration. The normalized progress variable is written
as `C_NORM`.

### Heat-loss tables

A table may carry the optional axis `H_NORM` between $S_Z$ and $\Lambda$,
the levels of a heat loss, with the bounds $H_\mathrm{min}$ and
$H_\mathrm{max}$ of the specific enthalpy $H$ on $(Z, S_Z)$ and those of
$C$ on $(Z, S_Z, H_\mathrm{norm})$. Its map (`HeatLossMap::locate`) locates
the axes in order:

$$
\begin{equation}
H_\mathrm{norm} = \frac{H - H_\mathrm{min}(Z, S_Z)}{H_\mathrm{max}(Z, S_Z) - H_\mathrm{min}(Z, S_Z)}, \qquad
\Lambda = \frac{C - C_\mathrm{min}(Z, S_Z, H_\mathrm{norm})}{C_\mathrm{max}(Z, S_Z, H_\mathrm{norm}) - C_\mathrm{min}(Z, S_Z, H_\mathrm{norm})},
\label{eq:heat-loss-tables}
\end{equation}
$$

each clamped to $[0, 1]$ (0 where its bounds coincide), and interpolates
over the $2^4$ nodes of the cell. $H_\mathrm{norm} = 1$ is adiabatic.
`mallard table check` reads and checks such tables, but the flamelet gas
does not couple its enthalpy to the table yet, so runs refuse them.

## Thermodynamics

Each node holds the flamelet temperature $T_0$, the internal energy
$e_0 = e(T_0)$ (formation energies included), the gas constant $R$, and
$\gamma_0$ and $a_\gamma = \mathrm{d}\gamma/\mathrm{d}T$ at $T_0$. With

$$
\begin{equation}
\gamma(T) = \gamma_0 + a_\gamma(T - T_0), \qquad c_v = \frac{R}{\gamma - 1}, \qquad
e(T) = e_0 + \int_{T_0}^{T} c_v\,\mathrm{d}T' = e_0 + \frac{R}{a_\gamma}\ln\frac{\gamma(T) - 1}{\gamma_0 - 1},
\label{eq:thermodynamics-1}
\end{equation}
$$

the temperature of a cell follows from its internal energy, at the table
point of its $(Z, Z_v, C)$, in closed form
([Saghafian, Terrapon & Pitsch 2015](../references.md#saghafian-2015);
`Thermo::temperature`):

$$
\begin{equation}
T = T_0 + \frac{\gamma_0 - 1}{a_\gamma}\left(\exp\left(\frac{a_\gamma(e - e_0)}{R}\right) - 1\right), \qquad
p = \rho R T,
\label{eq:thermodynamics-2}
\end{equation}
$$

evaluated by its series where $\lvert a_\gamma(e - e_0)/R\rvert \le 10^{-6}$,
which tends to $T_0 + (\gamma_0 - 1)(e - e_0)/R$ as $a_\gamma \to 0$.
Compression, expansion and heat conduction thus move $T$ away from the
tabulated $T_0$ (written as `T_TABLE`) consistently with the energy
equation. The enthalpy is $h = e + RT$, and the numerical fluxes take the
surrogates of eq. (24) of [Numerical fluxes](fluxes.md#frozen-surrogates)
with $\gamma = \gamma(T)$ and $e_0 = e - c_v(T)\,T$, so every Riemann
solver applies.

## Transport

With `type = "navier_stokes"`, $\mu$, $\kappa$ and $c_p$ come from the
table, and every scalar diffuses at unity Lewis number,
$\rho D = \kappa/c_p$, as in the flamelets the table should come from
(a table computed with other transport is read with a warning). The heat
conduction and the enthalpy carried by diffusion then sum to

$$
\begin{equation}
\mathbf{q} = -\left(\frac{\kappa}{c_p} + \frac{\mu_t}{Pr_t}\right)\nabla h,
\label{eq:transport}
\end{equation}
$$

with $h$ the enthalpy at the cell's $T$ and table point, in place of the
heat flux of eq. (5) of [Governing equations](governing_equations.md#viscous-stress-and-heat-flux)
(`src/numerics/mixture_viscous_flux.h`); $\mu_t$ adds to $\mu$ as for any
gas. With $Sc_t = Pr_t$ enthalpy mixes with $Z$, as the table assumes.
The diffusivity of the time step, eq. (6) of
[Time integration](time_integration.md#time-step-diffusivity), is
$\max(\tfrac43\mu/\rho,\ \kappa/(\rho c_v),\ D)$.

## Source of the progress variable

The table's `OMEGA_C` is the mean source of $\rho C$ at the flamelet
density $\rho_0$ (`RHO0`). It is scaled to the cell's density as a
reaction rate of second order in density (binary reactions) at the
tabulated temperature and composition (`Gas::source`):

$$
\begin{equation}
\dot\omega_C = \dot\omega_{C,\mathrm{table}}\left(\frac{\rho}{\rho_0}\right)^{2}.
\label{eq:source-of-the-progress-variable}
\end{equation}
$$

It is an explicit source of the right-hand side, evaluated at every stage
([Right-hand side](time_integration.md#right-hand-side)), with no
chemistry step or splitting; `HRR` is scaled the same way. The source is
not limited: a $C$ beyond its bounds takes the source of the bounding
flamelet ($\Lambda$ clamped to 0 or 1). `[chemistry] enabled = false`
drops it, leaving $Z$ and $C$ passive. With a thickened flame
([Large-eddy simulation](les.md#thickened-flame-model)), the diffusivities
of $Z$, $C$ and $h$ are multiplied by $\mathcal{E}F$ and the source by
$\mathcal{E}/F$, and the sensor is eq. (13) of that chapter with $c = \Lambda$
in place of the reduced temperature; the table is then looked up at
$Z_v = 0$.

## Subgrid variance of the mixture fraction

In LES every lookup is at the cell's subgrid variance $Z_v$
(`physics.variance`). The algebraic closure (`"algebraic"`, the default) of
[Pierce & Moin 1998](../references.md#pierce-moin-1998) sets it from the
resolved gradient:

$$
\begin{equation}
Z_v = \min\left(C_Z\,\Delta^2\lvert\nabla Z\rvert^2,\ Z(1 - Z)\right),
\label{eq:subgrid-variance-of-the-mixture-fraction-1}
\end{equation}
$$

with $C_Z$ = `C_Z` (default 0.1), $\Delta$ the filter width of eq. (7) of
[Large-eddy simulation](les.md#filter-width), $\nabla Z$ the least-squares
gradient of the viscous terms ([Finite-volume discretization and reconstruction](finite_volume.md#gradients-for-the-viscous-terms)),
and $Z$ clipped to $[0, 1]$; $Z(1 - Z)$ is the variance of a mixture of
the pure streams.

With `"transported"`, the second moment $Z_2$, the filtered $Z^2$, is a
third transported scalar, and

$$
\begin{equation}
\begin{aligned}
\partial_t(\rho Z_2) + \nabla\cdot(\rho\mathbf{u}Z_2) &= \nabla\cdot\big((\rho D + \rho D_t)\nabla Z_2\big) - \rho\chi, \qquad
\rho\chi = 2\rho D\lvert\nabla Z\rvert^2 + C_\chi\,(\rho D + \rho D_t)\frac{Z_v}{\Delta^2}, \\
Z_v &= \min\big(\max(Z_2 - Z^2, 0),\ Z(1 - Z)\big),
\end{aligned}
\label{eq:subgrid-variance-of-the-mixture-fraction-2}
\end{equation}
$$

with $C_\chi$ = `C_chi` (default 2). Transporting $Z_2$ rather than $Z_v$
keeps the production of variance, $2\rho D_t\lvert\nabla Z\rvert^2$ from
the eddy diffusion of $Z_2$, out of the scheme's discretization
([Kaul et al. 2013](../references.md#kaul-2013)); at equilibrium with
$D_t \gg D$ it is eq. $\eqref{eq:subgrid-variance-of-the-mixture-fraction-1}$ with $C_Z = 2/C_\chi$.
Inlets and boundary states are at zero variance; with `"none"` every
lookup is.
