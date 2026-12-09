# Thermodynamics and transport of mixtures

With `[physics] gas = "mixture"`, the gas is a thermally perfect mixture of
the $N_s$ species of a Cantera YAML mechanism, with temperature-dependent
species properties, mixture-averaged (or constant-Lewis-number) molecular
transport and optional thermal diffusion. This chapter gives the equation of
state and the transport coefficients and diffusive fluxes; the frozen
surrogates through which the numerical fluxes see a mixture and the
double-flux model are in [Numerical fluxes](fluxes.md#gas-mixtures). Mallard
reads the mechanism itself and does not link Cantera; its
thermodynamics and transport reproduce Cantera's
([Cantera](../references.md#cantera);
[Kee, Coltrin & Glarborg 2003](../references.md#kee-coltrin-glarborg-2003)).
All of it is evaluated in double precision in every build
(`src/chemistry/thermo.h`, `transport.h`). Usage:
[Thermochemistry](../guide/thermochemistry.md).

## Species thermodynamics

Every species $k$ has piecewise polynomials over temperature ranges, stored
in the NASA-9 form (`src/chemistry/mechanism.h`):

$$
\begin{equation}
\begin{aligned}
\frac{c_{p,k}}{R_u/W_k} &= a_0 T^{-2} + a_1 T^{-1} + a_2 + a_3 T + a_4 T^2 + a_5 T^3 + a_6 T^4, \\
\frac{h_k}{R_u T/W_k} &= -a_0 T^{-2} + a_1 \frac{\ln T}{T} + a_2 + \frac{a_3}{2} T + \frac{a_4}{3} T^2 + \frac{a_5}{4} T^3 + \frac{a_6}{5} T^4 + \frac{a_7}{T}, \\
\frac{s_k^\circ}{R_u/W_k} &= -\frac{a_0}{2} T^{-2} - \frac{a_1}{T} + a_2\ln T + a_3 T + \frac{a_4}{2} T^2 + \frac{a_5}{3} T^3 + \frac{a_6}{4} T^4 + a_8,
\end{aligned}
\label{eq:species-thermodynamics}
\end{equation}
$$

with one coefficient set per range. NASA-7 data $(b_0,\dots,b_6)$ are stored
as $(0, 0, b_0, \dots, b_6)$, and a constant-$c_p$ species
$(T_0, h_0, s_0, c_{p0})$ as $a_2 = c_{p0}/R_u$,
$a_7 = (h_0 - c_{p0}T_0)/R_u$, $a_8 = (s_0 - c_{p0}\ln T_0)/R_u$ (molar
quantities). The outermost polynomials are extrapolated beyond the data.
$h_k$ includes the enthalpy of formation. $R_u = N_A k_B$ with the exact SI values of $N_A$ and $k_B$.

The fits on either side of a bound $T_b$ need not meet there: in the shipped
mechanisms $h_k$ jumps by up to 0.16 J/mol at 1000 K (C$_3$H$_7$ in GRI-Mech
3.0), $c_{p,k}$ by up to $0.15\,R_u$ and $s_k^\circ$ by up to 0.9 J/(mol K)
(A3- in the n-dodecane mechanism). An internal energy inside such a jump would
have no temperature, so the two polynomials are blended over the band
$T_b - \Delta < T < T_b$, $\Delta = 1$ K. With $x = 1 - (T_b - T)/\Delta$ and the
smoothstep $w = x^2(3 - 2x)$,

$$
\begin{equation}
h_k = (1 - w)\,h_k^- + w\,h_k^+, \qquad
s_k^\circ = (1 - w)\,s_k^{\circ -} + w\,s_k^{\circ +}, \qquad
c_{p,k} = \frac{\mathrm{d}h_k}{\mathrm{d}T} = (1 - w)\,c_{p,k}^- + w\,c_{p,k}^+ + \frac{\mathrm{d}w}{\mathrm{d}T}\left(h_k^+ - h_k^-\right),
\label{eq:species-thermodynamics-blend}
\end{equation}
$$

where $^-$ and $^+$ are the polynomials of the ranges below and above $T_b$. So
$h_k$, $s_k^\circ$, $g_k$ and $c_{p,k}$ are continuous in $T$ (also at the band's
edges, where $\mathrm{d}w/\mathrm{d}T = 0$), and $e(T)$ is continuous and
increasing. Outside the bands every value is Cantera's, except at a NASA-7
bound itself, which Cantera evaluates with the lower polynomial and Mallard
with the upper one: a reactor heating from a bound (1000 K is common) then
uses the polynomial Cantera's does from its first step. A mechanism whose
jump would lower $c_{p,k}$ by half in the band, or with a range narrower than
the band, is refused when it is loaded.

## Mixture properties and equation of state

With $Y_k = \rho Y_k/\rho$ from the transported partial densities,

$$
\begin{equation}
\frac{1}{\overline{W}} = \sum_k \frac{Y_k}{W_k}, \qquad
R = \frac{R_u}{\overline{W}}, \qquad
X_k = \frac{\overline{W}}{W_k} Y_k, \qquad
c_p = \sum_k Y_k c_{p,k}, \qquad
h = \sum_k Y_k h_k,
\label{eq:mixture-properties-and-equation-of-state-1}
\end{equation}
$$

$$
\begin{equation}
p = \rho R T, \qquad
e = \sum_k Y_k\left(h_k(T) - \frac{R_u T}{W_k}\right), \qquad
c_v = c_p - R.
\label{eq:mixture-properties-and-equation-of-state-2}
\end{equation}
$$

### Temperature from the internal energy

The conservative variables give $e = \rho E/\rho - \tfrac12\lvert\mathbf{u}\rvert^2$,
and $T$ solves $e(T; Y) = e$ by Newton's method from a per-cell seed (the
previous temperature of the cell), safeguarded by bisection:

$$
\begin{equation}
T^{m+1} = T^m - \frac{e(T^m) - e}{c_v(T^m)},
\label{eq:temperature-from-the-internal-energy}
\end{equation}
$$

where a Newton iterate outside the current bracket $[T_a, T_b]$, which
starts as $[\max(T_\mathrm{min}/2, 1\,\mathrm{K}),\ 2T_\mathrm{max}]$ with
$[T_\mathrm{min}, T_\mathrm{max}]$ the range covered by every species' data,
is replaced by the bracket's midpoint. Iterations stop when
$\lvert T^{m+1} - T^m\rvert \le 10^{-10} T^m$ (at most 200). Then
$p = \rho R T$.

## Transport

With `[physics] type = "navier_stokes"`, the mixture is viscous, conducts
heat and diffuses species. The transport data of the mechanism
(Lennard-Jones parameters, dipole moment, polarizability, rotational
relaxation number) give pure-species properties as Cantera's mixture-averaged
model computes them: viscosities and binary diffusion coefficients from the
collision integrals of [Monchick & Mason 1961](../references.md#monchick-mason-1961)
with Cantera's polar corrections, and conductivities with Parker's rotational
relaxation. As in Cantera, they are fitted once, at start-up, by weighted
least squares (relative error) at 50 temperatures evenly spaced over
$[T_\mathrm{min}, T_\mathrm{max}]$ (`src/chemistry/transport.cpp`), as
polynomials of degree 4 in $\ln T$:

$$
\begin{equation}
\mu_k = \sqrt{T}\left(\sum_{m=0}^{4} v_{k,m}(\ln T)^m\right)^{2}, \qquad
\lambda_k = \sqrt{T}\sum_{m=0}^{4} c_{k,m}(\ln T)^m, \qquad
\mathcal{D}_{kj} = \frac{T^{3/2}}{p}\sum_{m=0}^{4} d_{kj,m}(\ln T)^m.
\label{eq:transport}
\end{equation}
$$

In the mixing rules, negative mass fractions (round-off, or overshoots of
explicit diffusion) count as zero, and mole fractions below $10^{-20}$ as
$10^{-20}$, as in Cantera.

### Viscosity and conductivity

The viscosity follows Wilke's rule
([Wilke 1950](../references.md#wilke-1950)) and the conductivity the
combination rule of
[Mathur, Tondon & Saxena 1967](../references.md#mathur-tondon-saxena-1967):

$$
\begin{equation}
\mu = \sum_k \frac{X_k\,\mu_k}{\sum_j X_j\,\Phi_{kj}}, \qquad
\Phi_{kj} = \frac{\left(1 + \sqrt{\mu_k/\mu_j}\,(W_j/W_k)^{1/4}\right)^2}{\sqrt{8\,(1 + W_k/W_j)}},
\label{eq:viscosity-and-conductivity-1}
\end{equation}
$$

$$
\begin{equation}
\lambda = \frac12\left(\sum_k X_k\lambda_k + \frac{1}{\sum_k X_k/\lambda_k}\right).
\label{eq:viscosity-and-conductivity-2}
\end{equation}
$$

### Diffusion coefficients

The species diffusion coefficient $D_k$ depends on `[physics] transport`:

$$
\begin{equation}
D_k =
\begin{cases}
\dfrac{\sum_{j\ne k} Y_j}{\sum_{j\ne k} X_j/\mathcal{D}_{kj}} & \texttt{mixture\_averaged} \text{ (default)}, \\[10pt]
\dfrac{\lambda}{\rho c_p} & \texttt{unity\_lewis}, \\[10pt]
\dfrac{\lambda}{\rho c_p\,Le_k} & \texttt{constant\_lewis},
\end{cases}
\label{eq:diffusion-coefficients}
\end{equation}
$$

with $Le_k$ from `lewis` (default 1). The mixture-averaged numerator is
$1 - Y_k$ summed from the other species, which stays accurate where species
$k$ is nearly pure. For a single-species mechanism, $D_1 = \mathcal{D}_{11}$.

### Diffusive fluxes

Species diffuse along mole-fraction gradients with a correction velocity
([Kee, Coltrin & Glarborg 2003](../references.md#kee-coltrin-glarborg-2003)),
so that the diffusive mass fluxes sum to zero and the continuity equation
needs no diffusion term:

$$
\begin{equation}
\mathbf{j}_k = -\rho D_k\frac{W_k}{\overline{W}}\nabla X_k
+ \frac{Y_k}{\sum_j Y_j}\sum_j \rho D_j\frac{W_j}{\overline{W}}\nabla X_j
- D_k^T\,\frac{\nabla T}{T},
\label{eq:diffusive-fluxes-1}
\end{equation}
$$

where the second term is $\rho Y_k\mathbf{V}^c$ (the normalization by
$\sum_j Y_j$ removes the drift of $\sum_k Y_k$ from 1) and the last term is
present with thermal diffusion only. The energy equation carries the
enthalpy they transport (eq. (7) of [Governing equations](governing_equations.md#viscous-stress-and-heat-flux)):

$$
\begin{equation}
\mathbf{q} = -\lambda\nabla T + \sum_k h_k\,\mathbf{j}_k.
\label{eq:diffusive-fluxes-2}
\end{equation}
$$

There is no Dufour effect, as in Cantera. The face discretization of
eqs. $\eqref{eq:diffusive-fluxes-1}$-$\eqref{eq:diffusive-fluxes-2}$ is in [Numerical fluxes](fluxes.md#mixture-diffusive-fluxes).

### Thermal diffusion (Soret effect)

With `soret = true` (mixture-averaged transport only), the thermal diffusion
coefficients are Cantera's mixture-averaged ones, the model of
[Chapman & Cowling 1970](../references.md#chapman-cowling-1970) as given by
[Zirwes & Kronenburg 2025](../references.md#zirwes-kronenburg-2025):

$$
\begin{equation}
a_k = \frac{\tfrac{15}{4}\,\mu_k/W_k}{1 + 1.065\sum_{j\ne k}\Phi_{kj}X_j/X_k}
\quad (a_k = 0 \text{ where } Y_k < 10^{-20}),
\label{eq:thermal-diffusion-soret-effect-1}
\end{equation}
$$

$$
\begin{equation}
D_k^{T\prime} = W_k\,\overline{W}\,D_k\sum_{j\ne k}\frac{1.2\,C^{\ast}_{kj} - 1}{\mathcal{D}_{kj}\,(W_k + W_j)}\left(Y_k a_j - Y_j a_k\right), \qquad
D_k^T = D_k^{T\prime} - Y_k\sum_j D_j^{T\prime},
\label{eq:thermal-diffusion-soret-effect-2}
\end{equation}
$$

with $D_k$ the mixture-averaged coefficient of eq. $\eqref{eq:diffusion-coefficients}$, $\Phi_{kj}$ Wilke's
operator of eq. $\eqref{eq:viscosity-and-conductivity-1}$, and $C^{\ast}_{kj}$ the reduced collision integral of
Monchick & Mason at $T^{\ast} = k_B T/\epsilon_{kj}$, fitted as in Cantera by a
polynomial of degree 8 in $\ln T^{\ast}$ over the table rows that bracket the
mechanism's range of $T^{\ast}$ (fitted in the reduced dipole moment for polar
pairs). The $D_k^T$ sum to zero, so the correction velocity of eq. $\eqref{eq:diffusive-fluxes-1}$
remains that of the Fickian part.
