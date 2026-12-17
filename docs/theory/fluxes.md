# Numerical fluxes

This chapter gives the numerical flux $\hat{\mathbf{F}}$ of eq. (2) of [Finite-volume discretization and reconstruction](finite_volume.md#semi-discrete-equations):
the approximate Riemann solvers, the hybrid central-upwind flux of
large-eddy simulation, their extension to gas mixtures, double flux, the
species fluxes, and the discrete viscous and diffusive fluxes. Face states come from
[Finite-volume discretization and reconstruction](finite_volume.md). Usage: [Numerics](../guide/numerics.md);
the carbuncle and stationary-shock studies:
[Numerical studies](../numerics/overview.md#stationary-shocks-on-cell-faces).

All solvers take the reconstructed states as
$\mathbf{W} = [\rho, \mathbf{u}, p]$ on each side and a unit normal
$\mathbf{n}$ from left to right, and return the flux per unit area
(`src/numerics/riemann_solver.h`). With $u_n = \mathbf{u}\cdot\mathbf{n}$
and the physical flux

$$
\begin{equation}
\mathbf{F}_n(\mathbf{W}) = \left[\rho u_n,\ \rho\mathbf{u}\,u_n + p\,\mathbf{n},\ (\rho E + p)\,u_n\right]^T,
\label{eq:physical-flux}
\end{equation}
$$

a single gas has $\rho E = p/(\gamma - 1) + \tfrac12\rho\lvert\mathbf{u}\rvert^2$
and $a = \sqrt{\gamma p/\rho}$; mixtures use each side's frozen pair,
eq. $\eqref{eq:frozen-surrogates}$ ([below](#frozen-surrogates)).

## Riemann solvers

`[numerics] riemann_solver` selects one of the following.

### Rusanov

([Rusanov 1962](../references.md#rusanov-1962))

$$
\begin{equation}
\hat{\mathbf{F}} = \tfrac12\left(\mathbf{F}_n^L + \mathbf{F}_n^R\right) - \tfrac12 S_{\max}\left(\mathbf{U}^R - \mathbf{U}^L\right), \qquad
S_{\max} = \max\left(\lvert u_n^L\rvert + a^L,\ \lvert u_n^R\rvert + a^R\right).
\label{eq:rusanov}
\end{equation}
$$

### HLL

([Harten, Lax & van Leer 1983](../references.md#harten-lax-van-leer-1983))
with the wave-speed estimates of Einfeldt from Roe averages
([Einfeldt 1988](../references.md#einfeldt-1988);
[Einfeldt et al. 1991](../references.md#einfeldt-1991)):

$$
\begin{equation}
\hat{\mathbf{F}} =
\begin{cases}
\mathbf{F}_n^L & 0 \le S_L, \\
\mathbf{F}_n^R & S_R \le 0, \\
\dfrac{S_R\mathbf{F}_n^L - S_L\mathbf{F}_n^R + S_L S_R\left(\mathbf{U}^R - \mathbf{U}^L\right)}{S_R - S_L} & \text{otherwise},
\end{cases} \qquad
\begin{aligned}
S_L &= \min\left(u_n^L - a^L,\ \tilde u_n - \tilde a\right), \\
S_R &= \max\left(u_n^R + a^R,\ \tilde u_n + \tilde a\right),
\end{aligned}
\label{eq:hll-1}
\end{equation}
$$

where, with the weights $\omega_{L,R} = \sqrt{\rho^{L,R}}/(\sqrt{\rho^L} + \sqrt{\rho^R})$,

$$
\begin{equation}
\tilde{\mathbf{u}} = \omega_L\mathbf{u}^L + \omega_R\mathbf{u}^R, \qquad
\tilde H = \omega_L H^L + \omega_R H^R, \qquad
\tilde a^2 = \max\left(0,\ (\gamma - 1)\left(\tilde H - \tfrac12\lvert\tilde{\mathbf{u}}\rvert^2\right)\right).
\label{eq:hll-2}
\end{equation}
$$

### HLLC

([Toro, Spruce & Speares 1994](../references.md#toro-spruce-speares-1994);
[Toro 2009](../references.md#toro-2009), eqs. 10.37-10.39) with the same
$S_L$, $S_R$. Between them, the contact speed

$$
\begin{equation}
S_\star = \frac{p^R - p^L + \rho^L u_n^L(S_L - u_n^L) - \rho^R u_n^R(S_R - u_n^R)}{\rho^L(S_L - u_n^L) - \rho^R(S_R - u_n^R)}
\label{eq:hllc-1}
\end{equation}
$$

selects the side $K = L$ if $S_\star \ge 0$, else $K = R$, and

$$
\begin{equation}
\hat{\mathbf{F}} = \mathbf{F}_n^K + S_K\left(\mathbf{U}^{\star K} - \mathbf{U}^K\right), \qquad
\mathbf{U}^{\star K} = \rho^K\frac{S_K - u_n^K}{S_K - S_\star}
\begin{bmatrix} 1 \\ \mathbf{u}^K + (S_\star - u_n^K)\,\mathbf{n} \\ E^K + (S_\star - u_n^K)\left(S_\star + \dfrac{p^K}{\rho^K(S_K - u_n^K)}\right) \end{bmatrix}.
\label{eq:hllc-2}
\end{equation}
$$

HLLC is the default solver.

### Roe

([Roe 1981](../references.md#roe-1981)) with Harten's entropy fix on the
acoustic waves ([Harten 1983](../references.md#harten-1983)):

$$
\begin{equation}
\hat{\mathbf{F}} = \tfrac12\left(\mathbf{F}_n^L + \mathbf{F}_n^R\right) - \tfrac12\sum_k \lvert\tilde\lambda_k\rvert^{\ast}\,\alpha_k\,\tilde{\mathbf{r}}_k, \qquad
\alpha_k = \tilde{\mathbf{l}}_k\cdot\left(\mathbf{U}^R - \mathbf{U}^L\right),
\label{eq:roe-1}
\end{equation}
$$

with the eigenvalues $\tilde u_n - \tilde a$, $\tilde u_n$ (entropy and
$d - 1$ shear waves) and $\tilde u_n + \tilde a$ and the left and right
eigenvectors of the Euler flux Jacobian in direction $\mathbf{n}$ at the
Roe average eq. $\eqref{eq:hll-2}$ with $\tilde\rho = \sqrt{\rho^L\rho^R}$
($\tilde a^2$ floored at $10^{-14}$). For the two acoustic waves,

$$
\begin{equation}
\lvert\lambda\rvert^{\ast} =
\begin{cases}
\lvert\lambda\rvert & \lvert\lambda\rvert \ge \delta, \\
\dfrac{\lambda^2 + \delta^2}{2\delta} & \lvert\lambda\rvert < \delta,
\end{cases} \qquad \delta = 0.1\,\tilde a.
\label{eq:roe-2}
\end{equation}
$$

### RHLL

The rotated hybrid of
[Nishikawa & Kitamura 2008](../references.md#nishikawa-kitamura-2008)
applies HLL along the direction of the velocity jump, normal to shocks
where Roe's lack of dissipation grows carbuncles, and Roe across it, where
it keeps shear layers and contacts sharp:

$$
\begin{equation}
\mathbf{n}_1 = \pm\frac{\Delta\mathbf{u}}{\lvert\Delta\mathbf{u}\rvert}, \quad
\alpha_1 = \mathbf{n}_1\cdot\mathbf{n} \ge 0, \qquad
\mathbf{n}_2 = \frac{\mathbf{n} - \alpha_1\mathbf{n}_1}{\lvert\mathbf{n} - \alpha_1\mathbf{n}_1\rvert}, \quad
\alpha_2 = \lvert\mathbf{n} - \alpha_1\mathbf{n}_1\rvert,
\label{eq:rhll-1}
\end{equation}
$$

$$
\begin{equation}
\hat{\mathbf{F}}_\mathrm{rot} = \alpha_1\,\hat{\mathbf{F}}_\mathrm{HLL}(\mathbf{n}_1) + \alpha_2\,\hat{\mathbf{F}}_\mathrm{Roe}(\mathbf{n}_2),
\label{eq:rhll-2}
\end{equation}
$$

with $\Delta\mathbf{u} = \mathbf{u}^R - \mathbf{u}^L$, the sign of
$\mathbf{n}_1$ chosen so that $\alpha_1 \ge 0$, and
$\alpha_1^2 + \alpha_2^2 = 1$. If
$\lvert\Delta\mathbf{u}\rvert \le 10^{-12}\,a_\mathrm{ref}$, with
$a_\mathrm{ref} = \max(a^L, a^R)$, then $\mathbf{n}_1 = \mathbf{n}$ and the
flux is HLL; the Roe term is dropped where $\alpha_2$ vanishes. On
tetrahedra the rotation turns HLL toward the shock normal on every face that
crosses a shock, which grows a carbuncle on the stagnation line of blunt
bodies, so Mallard blends the rotated flux toward HLL along the face normal
by the pressure jump across the face, with the pressure weight of the
AUSMPW+ scheme ([Kim, Kim & Rho 2001](../references.md#kim-kim-rho-2001)):

$$
\begin{equation}
\hat{\mathbf{F}}_\mathrm{RHLL} = w\,\hat{\mathbf{F}}_\mathrm{rot} + (1 - w)\,\hat{\mathbf{F}}_\mathrm{HLL}(\mathbf{n}), \qquad
w = \min\left(\frac{p^L}{p^R}, \frac{p^R}{p^L}\right)^3.
\label{eq:rhll-3}
\end{equation}
$$

Contacts and shear layers carry no pressure jump ($w = 1$) and keep the
rotated flux. Only this weight comes from AUSMPW+; Mallard has no AUSM-family
flux.

![Wave fans of the HLL and HLLC solvers](../images/theory/wave_fan-light.svg#gh-light-mode-only)
![Wave fans of the HLL and HLLC solvers](../images/theory/wave_fan-dark.svg#gh-dark-mode-only)

## Hybrid central-upwind flux

`[numerics] convective_flux = "hybrid"`, meant for large-eddy simulation,
blends a non-dissipative central flux with the Riemann solver
(`src/numerics/flux_functor.h`). The central flux is the kinetic-energy-
and entropy-preserving (KEEP) flux of
[Kuya, Totani & Kawai 2018](../references.md#kuya-totani-kawai-2018) with
arithmetic means $\lbrace \phi\rbrace  = \tfrac12(\phi^L + \phi^R)$:

$$
\begin{equation}
\hat{\mathbf{F}}_\mathrm{KEEP} =
\begin{bmatrix}
C \\
C\,\lbrace \mathbf{u}\rbrace  + \lbrace p\rbrace \,\mathbf{n} \\
C\left(\lbrace e\rbrace  + \tfrac12\,\mathbf{u}^L\cdot\mathbf{u}^R\right) + \tfrac12\left(p^L u_n^R + p^R u_n^L\right)
\end{bmatrix}, \qquad C = \lbrace \rho\rbrace \,\lbrace \mathbf{u}\rbrace \cdot\mathbf{n}.
\label{eq:hybrid-central-upwind-flux-1}
\end{equation}
$$

Its momentum flux has Jameson's form, so with cell values on both sides the
convective fluxes change the kinetic energy only through the pressure work
$\lbrace p\rbrace (u_n^R - u_n^L)$ per face. The upwind fraction of each cell comes from
the Ducros sensor restricted to compressions
([Ducros et al. 1999](../references.md#ducros-1999);
[Bhagatwala & Lele 2009](../references.md#bhagatwala-lele-2009)),
evaluated at every stage from the viscous cell gradients
([Finite-volume discretization and reconstruction](finite_volume.md#gradients-for-the-viscous-terms)):

$$
\begin{equation}
\phi_i =
\begin{cases}
1 & \nabla\cdot\mathbf{u} < 0 \ \text{and}\ (\nabla\cdot\mathbf{u})^2 > \theta_D\left((\nabla\cdot\mathbf{u})^2 + \lvert\nabla\times\mathbf{u}\rvert^2 + \epsilon_i\right), \\
\phi_\mathrm{floor} & \text{otherwise},
\end{cases}
\label{eq:hybrid-central-upwind-flux-2}
\end{equation}
$$

with $\theta_D$ = `[numerics.hybrid] sensor_threshold` (default 0.65),
$\phi_\mathrm{floor}$ = `upwind_floor` (default 0) and
$\epsilon_i = (\kappa\, c_i / h_i)^2$, from the cell's sound speed $c_i$ and
size $h_i = V_i^{1/d}$, with $\kappa$ = `dilatation_scale` (default $10^{-5}$).
Without $\epsilon_i$ every compression with little vorticity would be a shock,
round-off compressions of uniform flow included; with it a compression must
reach $\lvert\nabla\cdot\mathbf{u}\rvert > \kappa \sqrt{\theta_D/(1-\theta_D)}\, c_i/h_i$.
The default stays far below the compressions of grid-scale noise, whose
upwinding damps it (a larger $\kappa$, as in
[Hendrickson et al. 2018](../references.md#hendrickson-2018), keeps acoustic
noise central but makes Sod's problem less accurate; see the
[design](../design/les.md#43-low-dissipation-convective-flux-decision-7)).

![The region of the divergence and vorticity plane where a cell's upwind fraction is 1, for three sensor thresholds](../images/theory/hybrid_sensor-light.svg#gh-light-mode-only)
![The region of the divergence and vorticity plane where a cell's upwind fraction is 1, for three sensor thresholds](../images/theory/hybrid_sensor-dark.svg#gh-dark-mode-only)

*A cell is upwind where it compresses and $\lvert\nabla\times\mathbf{u}\rvert < \lvert\nabla\cdot\mathbf{u}\rvert\sqrt{(1 - \theta_D)/\theta_D}$
(for $\lvert\nabla\cdot\mathbf{u}\rvert \gg \epsilon_i^{1/2}$):
shocks, not vortices or expansions. A larger threshold narrows the wedge.*

<a id="contact-sensor-and-smooth-blending"></a>
**Contact sensor and smooth blending.** The compression sensor leaves contacts
and thermal and flame fronts central, where the central flux's dispersive
errors make density overshoots and pressure waves. With
`[numerics.hybrid] contact_threshold` = $\psi_0$ (default 0.05), a cell is also upwind where

$$
\begin{equation}
\psi_i = h_i \lvert \mathbf{s}_i \rvert > \psi_0, \qquad
\mathbf{s}_i = \left(\frac{\nabla\rho}{\rho} - \frac{\nabla p}{\gamma p}\right)_i, \qquad
h_i = \frac{2 V_i}{\sum_f \lvert \mathbf{A}_f \cdot \mathbf{s}_i \rvert / \lvert \mathbf{s}_i \rvert},
\label{eq:hybrid-contact-sensor}
\end{equation}
$$

with the cell's $\gamma$ (each cell's own for a gas mixture) and the area vectors $\mathbf{A}_f$ of its faces.
$h_i$ is the cell's mean width along $\mathbf{s}_i$, its volume over its projected area: a box's side across
the front, so the thin width of a stretched cell whose front runs along it, where $V_i^{1/d}$ would overstate it
(3.2 times on boxes of aspect ratio 10 in 2D). On simplices the mean width is smaller than $V_i^{1/d}$: about
0.7 times on triangles and 0.55 times on tetrahedra. $\psi_i = h_i\lvert\nabla s\rvert/\gamma$ for the entropy
$s = \ln(p\rho^{-\gamma})$: the relative change of the density at constant pressure across the cell. It vanishes
in acoustic waves, which are isentropic, and in uniform flow, and a front over which the density changes by a
factor $r$ in $n$ cells has $\psi \approx \lvert\ln r\rvert / n$, so $\psi_0$ is the change per cell beyond
which a front counts as unresolved. A weak shock's entropy jump is third order in its strength: shocks are left
to the compression sensor. The indicator is off in the cells the thickened flame model thickens ($F > 1$), whose
flame spans $n_\mathrm{res}$ cells by construction: there $\psi \approx \ln(\rho_u/\rho_b)/n_\mathrm{res}$ would
upwind the whole flame and slow it.

With `blending = "smooth"` each indicator $S$ with threshold $S_0$, $\theta$ for
the compression sensor (with $\nabla\cdot\mathbf{u} < 0$; 0 otherwise) and $\psi$ for the contact sensor,
gives the logistic blending function of
[Hennemann et al. 2021](../references.md#hennemann-2021)

$$
\begin{equation}
\alpha(S) = \frac{1}{1 + \exp\left(-\sigma\left(S/S_0 - 1\right)\right)}, \qquad \sigma = \ln\frac{1 - 10^{-4}}{10^{-4}},
\label{eq:hybrid-smooth-blending}
\end{equation}
$$

set to 0 below $10^{-3}$, so that smooth regions stay exactly central, and to 1 above $1 - 10^{-3}$, and the cell's
upwind fraction is $\phi_i = \max(\phi_\mathrm{floor}, \alpha(\theta_i), \alpha(\psi_i))$. With the default
`switch`, $\alpha$ is the step at $S_0$, which is eq. $\eqref{eq:hybrid-central-upwind-flux-2}$. The fraction then
rises continuously from 0 at $S \approx S_0/4$ to 1 at $S \approx 1.75\,S_0$, instead of jumping as a cell's
indicator crosses the threshold. Because $\phi_f \in [0, 1]$ on every face, the flux below stays a convex
combination of the central and the upwind flux: if the central flux conserves entropy and the upwind flux
dissipates it, every face dissipates it, whatever $\phi_f$.

![Density, pressure deviation and upwind fraction of a density spot at uniform pressure advected once across a periodic box, with the compression sensor alone and with the contact sensor](../images/theory/hybrid_contact-light.svg#gh-light-mode-only)
![Density, pressure deviation and upwind fraction of a density spot at uniform pressure advected once across a periodic box, with the compression sensor alone and with the contact sensor](../images/theory/hybrid_contact-dark.svg#gh-dark-mode-only)

*A spot of a quarter of the ambient density at uniform pressure, $u = v = 1$, after one period on
$64^2$ quadrilaterals (TENO-E 5, HLLC, `tools/docs/hybrid_contact.py`). The compression sensor alone fires
only on the compressions of the pressure noise, in streaks, and leaves most of the contact central: the density
overshoots by 13% and pressure waves of 1% fill the box. With `contact_threshold = 0.02` and smooth blending
the contact is upwind in a ring: overshoot 1.6%, pressure uniform to $1.2\times10^{-5}$, and the density's
$L_1$ error that of the Riemann solver everywhere (0.0220 against 0.0215; 0.0312 without the contact sensor).*

![Density of Sod's problem near the contact and the shock, and the upwind fraction along the tube, with the compression sensor alone and with the contact sensor](../images/theory/hybrid_contact_sod-light.svg#gh-light-mode-only)
![Density of Sod's problem near the contact and the shock, and the upwind fraction along the tube, with the compression sensor alone and with the contact sensor](../images/theory/hybrid_contact_sod-dark.svg#gh-dark-mode-only)

*Sod's problem on 200 columns of triangles (TENO-E 5): the shock is upwind with both settings; the contact
sensor also upwinds the contact, whose error is then the Riemann solver's, and the $L_1$ density error falls
from 2.4 to 1.4 times the Riemann solver's (the rest is the central expansion's).*

A face takes the larger
fraction of its two cells, $\phi_f = \max(\phi_L, \phi_R)$; boundary faces
take 1, except walls and symmetry planes, whose mirror states make the
central flux exact and which take their cell's. At every face point,

$$
\begin{equation}
\hat{\mathbf{F}} = \hat{\mathbf{F}}_\mathrm{KEEP} + \phi_f\left(\hat{\mathbf{F}}_\mathrm{Riemann} - \hat{\mathbf{F}}_\mathrm{KEEP}\right),
\label{eq:hybrid-central-upwind-flux-3}
\end{equation}
$$

where the low-Mach correction (eq. (14) of [Finite-volume discretization and reconstruction](finite_volume.md#low-mach-correction)) applies to the Riemann flux only.
The hybrid flux is not available with SIMPLER splitting
([Time integration](time_integration.md#simpler-balanced-splitting)). Its
validation: [LES design notes](../design/les.md).

## Entropy-conservative central flux

`[numerics.hybrid] two_point = "ranocha"` replaces KEEP in
eq. $\eqref{eq:hybrid-central-upwind-flux-3}$ by the two-point flux of
[Ranocha 2020](../references.md#ranocha-2020-ec) (`riemann::Ranocha`), with
the logarithmic mean $\lbrace \phi\rbrace_\ln = (\phi^R - \phi^L)/\ln(\phi^R/\phi^L)$:

$$
\begin{equation}
\hat{\mathbf{F}}_\mathrm{EC} =
\begin{bmatrix}
C \\
C\,\lbrace \mathbf{u}\rbrace  + \lbrace p\rbrace \,\mathbf{n} \\
C\left(\dfrac{1}{(\gamma - 1)\lbrace \rho/p\rbrace_\ln} + \tfrac12\,\mathbf{u}^L\cdot\mathbf{u}^R\right) + \tfrac12\left(p^L u_n^R + p^R u_n^L\right)
\end{bmatrix}, \qquad C = \lbrace \rho\rbrace_\ln\,\lbrace \mathbf{u}\rbrace \cdot\mathbf{n}.
\label{eq:entropy-conservative-central-flux-1}
\end{equation}
$$

It differs from KEEP only in the mass flux and the internal energy, so its
momentum flux keeps Jameson's form and the kinetic energy still changes only
by the pressure work. With the entropy $U = -\rho s/(\gamma - 1)$,
$s = \ln(p\rho^{-\gamma})$, its entropy variables
$\mathbf{v} = \partial U/\partial\mathbf{U} = \left[\frac{\gamma - s}{\gamma - 1} - \frac{\rho\lvert\mathbf{u}\rvert^2}{2p},\ \frac{\rho\mathbf{u}}{p},\ -\frac{\rho}{p}\right]$
and the entropy potential $\psi = \rho u_n$, it satisfies Tadmor's condition
([Tadmor 2003](../references.md#tadmor-2003))

$$
\begin{equation}
[\![\mathbf{v}]\!]\cdot\hat{\mathbf{F}}_\mathrm{EC} = [\![\psi]\!], \qquad [\![\phi]\!] = \phi^R - \phi^L,
\label{eq:entropy-conservative-central-flux-2}
\end{equation}
$$

for any two states. Summed over the faces of the semi-discrete scheme of
eq. (2) of [Finite-volume discretization and reconstruction](finite_volume.md#semi-discrete-equations)
with the cells' values on both sides,

$$
\begin{equation}
\frac{d}{dt}\sum_i V_i\, U(\mathbf{U}_i) = \sum_f A_f\left([\![\mathbf{v}]\!]\cdot\hat{\mathbf{F}}_f - [\![\psi]\!]_f\right),
\label{eq:entropy-conservative-central-flux-3}
\end{equation}
$$

each term vanishes, and on a periodic mesh (or one closed by walls) the
entropy changes only by the Riemann part, where the sensor fires. This holds
for the cells' values only, so `ranocha` defaults to
`central = "cell_averages"`; on reconstructed states the flux is entropy
conservative only to the reconstruction's accuracy. KEEP satisfies
eq. $\eqref{eq:entropy-conservative-central-flux-2}$ only on a curve of state
pairs: elsewhere a face adds or removes entropy.

![The entropy rate of a face of KEEP over the density and pressure ratios of its two states: positive above a curve through equal states, negative below](../images/theory/entropy_production-light.svg#gh-light-mode-only)
![The entropy rate of a face of KEEP over the density and pressure ratios of its two states: positive above a curve through equal states, negative below](../images/theory/entropy_production-dark.svg#gh-dark-mode-only)

*A face of KEEP adds the entropy $U$ (antidissipative) for states above the
curve and removes it below; the entropy-conservative flux does neither, for
any pair.*

The flux also preserves pressure equilibrium: with uniform $\mathbf{u}$ and $p$,
$C/\lbrace \rho/p\rbrace_\ln = p\,u_n$ whatever the densities, so a density
wave or a contact is advected with $\mathbf{u}$ and $p$ uniform to round-off,
where KEEP's arithmetic means of $\rho$ and $e$ make pressure oscillations.

Near $\phi^L = \phi^R$ the logarithmic mean is $0/0$: Mallard evaluates it from
the series in $f^2 = \left((\phi^R - \phi^L)/(\phi^R + \phi^L)\right)^2$
([Ismail & Roe 2009](../references.md#ismail-roe-2009)) below
$f^2 = 10^{-4}$ in double precision and $10^{-2}$ in single, with the form of
[Ranocha et al. 2023](../references.md#ranocha-2023), where its truncation is
below round-off, and from the logarithm above.

![The relative error of the logarithmic mean against the ratio of its arguments, evaluated directly and as Mallard does, in double and single precision](../images/theory/log_mean-light.svg#gh-light-mode-only)
![The relative error of the logarithmic mean against the ratio of its arguments, evaluated directly and as Mallard does, in double and single precision](../images/theory/log_mean-dark.svg#gh-dark-mode-only)

*Evaluated directly, the logarithmic mean loses digits as its arguments
approach each other, all of them in single precision; with the series it stays
at round-off.*

## Entropy-stable dissipation

`[numerics.hybrid] dissipation = "entropy_stable"` keeps the
entropy-conservative flux of eq. $\eqref{eq:entropy-conservative-central-flux-1}$
on the cells' values and replaces the Riemann part of
eq. $\eqref{eq:hybrid-central-upwind-flux-3}$ on interior faces by matrix
dissipation in the entropy variables, scaled by the sensor
([Fjordholm, Mishra & Tadmor 2012](../references.md#fjordholm-mishra-tadmor-2012)):

$$
\begin{equation}
\hat{\mathbf{F}} = \hat{\mathbf{F}}_\mathrm{EC}(\mathbf{W}_L, \mathbf{W}_R) - \tfrac12\,\phi_f\,\mathbf{R}\lvert\boldsymbol{\Lambda}\rvert\mathbf{T}^{1/2}\,\mathbf{w}^{*},
\qquad \mathbf{w} = \mathbf{T}^{1/2}\mathbf{R}^\mathsf{T}[\![\mathbf{v}]\!],
\label{eq:entropy-stable-dissipation-1}
\end{equation}
$$

with $\mathbf{W}_L, \mathbf{W}_R$ the two cells' values. $\mathbf{R}$ holds the
Euler eigenvectors of the cells' mean state ($\lbrace\rho\rbrace_\ln$,
$\lbrace\mathbf{u}\rbrace$, $\lbrace p\rbrace$), $\boldsymbol{\Lambda}$ the wave
speeds $u_n - a, u_n, u_n + a$, and
$\mathbf{T} = \mathrm{diag}\left(\frac{\rho}{2\gamma}, \frac{(\gamma - 1)\rho}{\gamma}, p, \frac{\rho}{2\gamma}\right)$
(acoustic, entropy, shear and acoustic waves) the scaling of
[Barth 1999](../references.md#barth-1999), for which
$\mathbf{R}\mathbf{T}\mathbf{R}^\mathsf{T} = \partial\mathbf{U}/\partial\mathbf{v}$: with equal jumps
the dissipation is Roe's, $-\tfrac12\lvert\mathbf{A}\rvert[\![\mathbf{U}]\!]$, to second order.
$\mathbf{w}^{*}$ comes from the reconstructed states' jump $[\![\mathbf{v}]\!]^\mathrm{rec}$ at each face point:
each wave strength $w^{\mathrm{rec}}_k$ is kept where it has the sign of the cells' $w_k$ and replaced by $w_k$
elsewhere, and the shear waves' tangential vector likewise by its dot product with the cells'. Zeroing those
strengths, the least that TeCNO's sign property needs, leaves the shocks undamped where TENO's states overshoot
(Shu-Osher: a 2% density overshoot, L1 error 1.20 against 1.13).
Then each face's term of eq. $\eqref{eq:entropy-conservative-central-flux-3}$ is

$$
\begin{equation}
[\![\mathbf{v}]\!]\cdot\hat{\mathbf{F}} - [\![\psi]\!] = -\tfrac12\,\phi_f\sum_k \lvert\lambda_k\rvert\, w_k\, w^{*}_k \le 0,
\label{eq:entropy-stable-dissipation-2}
\end{equation}
$$

so the scheme is entropy stable whatever the reconstruction (MUSCL or TENO, of any order), and its
dissipation scales with the reconstructed states' jump, high order where the flow is smooth. The sensor
$\phi_f$ of eq. $\eqref{eq:hybrid-central-upwind-flux-2}$ sets where it acts: at shocks, and everywhere with
`upwind_floor` > 0. Boundary faces other than walls and symmetry planes keep the Riemann solver, as with the
default dissipation.

![Density of the Shu-Osher problem on 200 cells with TENO5: the Riemann solver, the hybrid flux with Riemann and with entropy-stable dissipation, and TENO5 on 3,200 cells](../images/theory/entropy_stable_shu_osher-light.svg#gh-light-mode-only)
![Density of the Shu-Osher problem on 200 cells with TENO5: the Riemann solver, the hybrid flux with Riemann and with entropy-stable dissipation, and TENO5 on 3,200 cells](../images/theory/entropy_stable_shu_osher-dark.svg#gh-dark-mode-only)

*The Shu-Osher problem (`examples/shu_osher/entropy_stable.toml`, 200 cells, TENO5). L1 density errors
against TENO5 on 3,200 cells: the Riemann solver 0.70, the hybrid flux with KEEP and Riemann dissipation 1.01,
with entropy-stable dissipation 1.13. The entropy-stable flux trades some of the hybrid flux's resolution
behind the shock for a dissipation that never produces entropy; Sod's shock tube shows no oscillations
(L1 error 0.0066 against 0.0045).*

## Entropy budget

`[integrals] entropy = true` writes the entropy $\int \rho s\,dV$ and the rate
at which the convective fluxes of interior faces produce it (`EntropyFunctor`,
`src/solver/solver_les.cpp`). With the mathematical entropy $U = -\rho s$, its
variables $\mathbf{v} = \partial U/\partial\mathbf{U}$ and potential
$\boldsymbol{\psi} = p\,\mathbf{u}/T$, each face's term of
eq. $\eqref{eq:entropy-conservative-central-flux-3}$ is the entropy that face
produces:

$$
\begin{equation}
\Pi = -\sum_{f\ \mathrm{interior}} A_f\left([\![\mathbf{v}]\!]\cdot\hat{\mathbf{F}}_f - [\![\boldsymbol{\psi}]\!]\cdot\mathbf{n}_f\right),
\label{eq:entropy-budget-1}
\end{equation}
$$

with $\hat{\mathbf{F}}_f$ the flux the scheme applies (any convective flux,
reconstruction and blend) and the two cells' values in $\mathbf{v}$ and
$\boldsymbol{\psi}$. $\Pi$ vanishes for the entropy-conservative fluxes with
the sensor off, is positive with dissipation and negative where the scheme is
antidissipative; since the cells are closed ($\sum_f \mathbf{n}_f A_f = 0$),
the rest of the convective rate of $\int\rho s\,dV$ is a sum over boundary
faces alone, the entropy crossing them. For a single gas
$s = c_v\ln(p\rho^{-\gamma})$ (so $\mathbf{v}$ is $R$ times that of
eq. $\eqref{eq:entropy-conservative-central-flux-2}$); for a thermally perfect
mixture $s = \sum_k Y_k\left(s^\circ_k(T) - R_k\ln(\rho_k T)\right)$, whose
variables are those of [Gouasmi et al.](#entropy-conservative-flux-of-gas-mixtures),
$v_k = g_k/T - \lvert\mathbf{u}\rvert^2/(2T)$, up to constants of each species,
whose masses the convective fluxes conserve. Species absent from a cell
($\rho_k \le 0$) add nothing. Each face's term is split between its two
cells, so partition and periodic faces count once.

## Pressure-equilibrium-preserving central flux

`[numerics.hybrid] two_point = "pep"` replaces KEEP's internal energy flux
$C\lbrace e\rbrace$ in eq. $\eqref{eq:hybrid-central-upwind-flux-3}$ by the
flux of a face value of $\rho e$ (`riemann::KEEPPE`); mass, momentum,
kinetic energy and pressure work stay KEEP's, so the kinetic energy still
changes only by the pressure work.

**One gas** (KEEP-PE, [Shima et al. 2021](../references.md#shima-2021)):

$$
\begin{equation}
\hat F_{\rho E} = C\,\tfrac12\,\mathbf{u}^L\cdot\mathbf{u}^R + \left\lbrace \frac{p}{\gamma - 1}\right\rbrace \lbrace \mathbf{u}\rbrace\cdot\mathbf{n} + \tfrac12\left(p^L u_n^R + p^R u_n^L\right).
\label{eq:pep-1}
\end{equation}
$$

With uniform $p$ and $\mathbf{u}$ every face carries the same $\hat F_{\rho E}$
whatever the densities, so a density wave or a contact moves with $p$ and
$\mathbf{u}$ uniform to round-off. KEEP's $\lbrace\rho\rbrace\lbrace e\rbrace =
\lbrace\rho\rbrace\lbrace p/\rho\rbrace/(\gamma - 1)$ differs from
$p/(\gamma - 1)$ by a term second order in the density jump across the face,
which radiates pressure waves: $\lvert p/p_0 - 1\rvert$ of 1e-3 for a density
wave $\rho = 1 + \tfrac12\sin 2\pi x$ crossing 40 cells with first-order
states, 4e-8 with MUSCL's. Ranocha's flux (above) preserves the equilibrium too;
KEEP-PE gives up entropy conservation for it, and is the one that extends to
mixtures.

**With double flux**, each side's energy flux uses that cell's frozen pair
$(\gamma, e_0)$ on both states (`MixtureDoubleFluxFunctor`), so
$\rho e = p/(\gamma - 1) + \rho e_0$ in eq. $\eqref{eq:pep-1}$: one gas per
side, and $p$ and $\mathbf{u}$ stay uniform to round-off across contacts
between different gases, where KEEP leaves errors of 5e-5 to 1e-2.

**Conservative mixtures** (APEC, [Terashima, Ly & Ihme 2025](../references.md#terashima-2025)).
At a contact the change of $\rho e$ that keeps $p$ fixed is
$\sum_k \varepsilon_k\, \delta(\rho Y_k)$, with

$$
\begin{equation}
\varepsilon_k = \left(\frac{\partial \rho e}{\partial \rho Y_k}\right)_{p,\ \rho Y_{j\ne k}} = e_k(T) - \frac{R_k T}{\gamma - 1},
\qquad \sum_k Y_k\,\varepsilon_k = e_0,
\label{eq:pep-2}
\end{equation}
$$

for a thermally perfect mixture with the cell's frozen $\gamma$
(eq. $\eqref{eq:frozen-surrogates}$). APEC's face value
$\rho e_f = \tfrac12\sum_{L,R}\left(\rho e + \sum_k \varepsilon_k(\rho Y_{k,f} - \rho Y_k)\right)$
makes the internal energy flux, written with the species fluxes
$\hat F_{\rho Y_k}$ of eq. $\eqref{eq:species-fluxes}$,

$$
\begin{equation}
\hat F_{\rho e} = \left\lbrace \frac{p}{\gamma - 1}\right\rbrace \lbrace \mathbf{u}\rbrace\cdot\mathbf{n} + \sum_k \lbrace \varepsilon_k\rbrace\, \hat F_{\rho Y_k},
\label{eq:pep-3}
\end{equation}
$$

with each cell's own $\gamma$ and $\varepsilon_k$: KEEP-PE's term in
the cells' $\gamma$, and a second kernel (`ApecEnergyFunctor`) that adds the
composition part once the species fluxes are known, weighted by the face's
central fraction $1 - \phi_f$. A cell's internal energy then changes by
$\sum_k \varepsilon_k\,\delta(\rho Y_k)$ up to a face residual second order in
the jump of $\varepsilon_k$, so the pressure errors are much smaller than
KEEP's and converge faster, but not zero: no fully conservative flux keeps a
thermally perfect mixture exactly in pressure equilibrium while keeping the
bounded species fluxes of eq. $\eqref{eq:species-fluxes}$. Total energy is
conserved to round-off.

![The largest pressure and velocity errors against time of hydrogen and helium slabs advected through air, for KEEP and the pressure-equilibrium-preserving flux, conservative and with double flux](../images/theory/pressure_equilibrium-light.svg#gh-light-mode-only)
![The largest pressure and velocity errors against time of hydrogen and helium slabs advected through air, for KEEP and the pressure-equilibrium-preserving flux, conservative and with double flux](../images/theory/pressure_equilibrium-dark.svg#gh-dark-mode-only)

*A 300 K slab of hydrogen or helium in air, $p$, $\mathbf{u}$ and $T$ uniform,
tanh edges 2 cm wide, crossing a quarter of a periodic channel of 160 cells at
1000 m/s under the central part alone (unlimited MUSCL,
`tools/docs/pressure_equilibrium.py`). APEC is 70 (hydrogen) and 9 (helium)
times closer to equilibrium than KEEP; with double flux, KEEP-PE stays at
round-off.*

The pressure errors at the edges of the slab, max $\lvert p/p_0 - 1\rvert$ at
the end of the run above, against the mesh:

| Slab | KEEP, 80 cells | KEEP, 160 | APEC, 80 | APEC, 160 |
|---|---|---|---|---|
| H2 | 1.4 | 0.059 | 0.0029 | 0.00084 |
| He | 0.10 | 0.049 | 0.016 | 0.0060 |
| CO2 | diverges | diverges | 0.0017 | 0.00042 |

With TENO5 and the shock sensor (the defaults), the hydrogen slab ends 44% off
in pressure with KEEP and 0.3% with APEC (`examples/hydrogen_slab`).
Where hot, light gas expands into dense gas across an under-resolved jump, a
cell loses mass at the central rate $\lbrace\rho\rbrace u_n$ but internal
energy at $\lbrace\rho e\rbrace u_n$, and overshoots in temperature (Ranocha's
flux does too, less; KEEP does not). Flame fronts do that all the time: on a
fresh/burnt propane-air contact with chemistry, `pep` reached 4900 K against a
1766 K burnt gas, conserving energy to round-off. So `pep` is an input error
with `[chemistry]` and with flamelet gases
([LES design notes](../design/les.md#45-pressure-equilibrium-preserving-central-flux-293)).

## Gas mixtures

### Frozen surrogates

The numerical fluxes see a cell's thermodynamics through two surrogates, the
frozen ratio of specific heats and an energy offset
(`Mixture::cell_state`, `src/physics/mixture.h`):

$$
\begin{equation}
\gamma = \frac{c_p(T)}{c_v(T)}, \qquad e_0 = e - c_v(T)\,T, \qquad
\rho E = \frac{p}{\gamma - 1} + \rho e_0 + \tfrac12\rho\lvert\mathbf{u}\rvert^2,
\label{eq:frozen-surrogates}
\end{equation}
$$

so that eq. $\eqref{eq:frozen-surrogates}$ holds exactly at the cell state; $e_0 = 0$ for a
calorically perfect gas. The sound speed of the fluxes is the frozen one,
$a = \sqrt{\gamma p/\rho}$. Reconstructed face states carry their own
$(\gamma, e_0)$ ([Finite-volume discretization and reconstruction](finite_volume.md#gas-mixtures)), and the Riemann
solvers use each side's pair ([below](#mixture-riemann-solvers)).

### Mixture Riemann solvers

For mixtures each side carries its frozen pair $(\gamma, e_0)$ of
eq. $\eqref{eq:frozen-surrogates}$, reconstructed to the face ([Finite-volume discretization and reconstruction](finite_volume.md#gas-mixtures)),
and the physical flux uses $\rho E = p/(\gamma - 1) + \rho e_0 + \tfrac12\rho\lvert\mathbf{u}\rvert^2$
on that side (`riemann::SideThermo`):

- **Wave speeds** (HLL, HLLC, RHLL) use each side's $a = \sqrt{\gamma p/\rho}$ and the Roe average of eq. $\eqref{eq:hll-2}$ with
    $\sqrt{\rho}$-weighted $\tilde\gamma$, $\tilde e_0$ and
    $\tilde a^2 = (\tilde\gamma - 1)(\tilde H - \tilde e_0 - \tfrac12\lvert\tilde{\mathbf{u}}\rvert^2)$,
    equal to the single-gas estimate when both sides share $\gamma$ and
    $e_0 = 0$. The HLLC star states $\eqref{eq:hllc-2}$ hold for any equation of state.
- **Roe** ([Glaister 1988](../references.md#glaister-1988);
    [Shuen, Liou & van Leer 1990](../references.md#shuen-liou-van-leer-1990))
    is written in jump form. The entropy, shear and composition waves all move
    at $\tilde u_n$, so together they carry whatever part of
    $\Delta\mathbf{U}$ the acoustic waves leave:

    $$
    \begin{equation}
    \hat{\mathbf{F}} = \tfrac12\left(\mathbf{F}_n^L + \mathbf{F}_n^R - \lvert\tilde u_n\rvert\,\Delta\mathbf{U}
    - \sum_\pm\left(\lvert\tilde u_n \pm \tilde a\rvert^{\ast} - \lvert\tilde u_n\rvert\right)\frac{\Delta p \pm \tilde\rho\tilde a\,\Delta u_n}{2\tilde a^2}
    \begin{bmatrix}1 \\ \tilde{\mathbf{u}} \pm \tilde a\,\mathbf{n} \\ \tilde H \pm \tilde a\,\tilde u_n\end{bmatrix}\right),
    \label{eq:gas-mixtures}
    \end{equation}
    $$

    exact at contacts between different gases for any averaged sound speed,
    and equal to the single-gas Roe solver for one gas.

- **Rusanov** and **KEEP** use each side's own $a$ and
    $e = p/((\gamma - 1)\rho) + e_0$.
- The low-Mach correction uses each side's own $\gamma$ in its Mach number.

With double flux, each face evaluates these fluxes twice, with each cell's
frozen pair on both sides, as [Double flux](#double-flux)
describes.

### Species fluxes

The partial densities are transported by mass-flux upwinding
([Larrouturou 1991](../references.md#larrouturou-1991);
`SpeciesSlotFunctor`, `src/numerics/mixture_flux.h`): with $\dot m_q$ the
mass component of $\hat{\mathbf{F}}$ at face point $q$ (positive from left
to right; the mean of the two fluxes with double flux),

$$
\begin{equation}
\hat F_{\rho Y_k, q} = \max(\dot m_q, 0)\,Y_{k,q}^L + \min(\dot m_q, 0)\,Y_{k,q}^R,
\label{eq:species-fluxes}
\end{equation}
$$

with $Y_{k,q}^{L,R}$ the reconstructed face mass fractions of each side
([Finite-volume discretization and reconstruction](finite_volume.md#gas-mixtures)). Each cell writes the mass of
every species leaving it through each of its faces, so no two threads write
the same entry. On boundary faces the inflowing mass fractions are the
prescribed ones (`inlet_state`, `inlet_stagnation` and `inlet_mass_flow`, also with `nscbc`), those of the image face or image
cell of transmissive boundaries, or the interior ones. Since the face mass
fractions lie in $[0, 1]$ and sum to one, the species fluxes sum to the
mass flux, and $\rho Y_k$ stays non-negative under the flow's CFL limit.

### Entropy-conservative flux of gas mixtures

`[numerics.hybrid] two_point = "gouasmi"` makes the central part of a gas mixture entropy conservative on the
cells' values, extending the flux of [Gouasmi et al. 2020](../references.md#gouasmi-2020) from calorically to
thermally perfect species (`GouasmiFace`, `src/numerics/mixture_entropy_flux.h`). With $\beta = 1/T$, the
mixture entropy $U = -\rho s$ has the entropy variables and potential

$$
\begin{equation}
v_k = \frac{g_k}{T} - \frac{\beta\lvert\mathbf{u}\rvert^2}{2}, \qquad
\mathbf{v}_\mathbf{m} = \beta\,\mathbf{u}, \qquad v_E = -\beta, \qquad
\psi = p\,\beta\,u_n = \sum_k R_k\,\rho_k\,u_n,
\label{eq:mixture-entropy-variables}
\end{equation}
$$

with the species' Gibbs energies $g_k/T = G_k(T) + R_k\ln\rho_k + \mathrm{const}$ and
$G_k = g_k^\circ(T)/T + R_k\ln T$, whose derivative in $\beta$ is the species' internal energy $e_k$. The flux

$$
\begin{equation}
\hat F_{\rho Y_k} = \lbrace\rho_k\rbrace_\ln\,\lbrace u_n\rbrace, \qquad
\hat{\mathbf{F}}_\mathbf{m} = \hat F_\rho\,\lbrace\mathbf{u}\rbrace + \tilde p\,\mathbf{n}, \qquad
\hat F_E = \sum_k e_k^{*}\,\hat F_{\rho Y_k} + \hat F_\rho\left(\lvert\lbrace\mathbf{u}\rbrace\rvert^2 - \tfrac12\lbrace\lvert\mathbf{u}\rvert^2\rbrace\right) + \tilde p\,\lbrace u_n\rbrace,
\label{eq:gouasmi-flux}
\end{equation}
$$

with $\hat F_\rho = \sum_k \hat F_{\rho Y_k}$, $\tilde p = \lbrace p\beta\rbrace/\lbrace\beta\rbrace$ and the
mean energies $e_k^{*} = [\![G_k]\!]/[\![\beta]\!]$, satisfies Tadmor's condition
$[\![\mathbf{v}]\!]\cdot\hat{\mathbf{F}} = [\![\psi]\!]$ exactly for any two states: the log means turn
$R_k[\![\ln\rho_k]\!]\hat F_{\rho Y_k}$ into $R_k[\![\rho_k]\!]\lbrace u_n\rbrace$, $\tilde p$ cancels the rest of
$[\![\psi]\!]$, and $e_k^{*}$ absorbs $[\![G_k]\!]$. For constant $c_{v,k}$, $e_k^{*} = c_{v,k}/\lbrace\beta\rbrace_\ln + e_{0,k}$,
Gouasmi et al.'s flux, which for one species is [Chandrashekar's](../references.md#chandrashekar-2013). With NASA polynomials $e_k^{*}$ is the mean of
$e_k$ over $\beta$ between the two states. Where $\lvert[\![\beta]\!]\rvert$ falls below $10^{-5}$ of
$\beta^L + \beta^R$ ($10^{-2}$ in single precision), $[\![G_k]\!]$ loses its digits, and the mean of the two
$e_k$ replaces it. That mean is within $O([\![\beta]\!]^2)$, and Tadmor's condition then holds to $O([\![\beta]\!]^3)$,
below round-off. The momentum flux keeps Jameson's form, so the kinetic energy changes only by the pressure work
$\tilde p\,[\![u_n]\!]$.

The species fluxes replace the upwinded ones in the central part: each face's mass flux at its points is
$(1 - \phi_f)\hat F_\rho + \phi_f\hat F^\mathrm{Riemann}_\rho$, eq. $\eqref{eq:species-fluxes}$ upwinds only the
Riemann part, and `GouasmiSpeciesFunctor` adds $(1 - \phi_f)\hat F_{\rho Y_k}$, so the species fluxes still sum to
the mass flux. The entropy variables are singular where a species is absent ($\rho_k = 0$): its log mean, and so
its central flux, vanishes when it is absent from either side. The central part therefore moves no gas across an
interface between gases with no species in common; there the dissipation carries it.

With `dissipation = "entropy_stable"` the Riemann part on interior faces becomes

$$
\begin{equation}
\hat{\mathbf{F}} = \hat{\mathbf{F}}_\mathrm{EC} - \tfrac12\,\phi_f\,\lambda\,\mathbf{H}\,[\![\mathbf{v}]\!],
\qquad \lambda = \max_{L,R}\left(\lvert u_n\rvert + a\right),
\label{eq:gouasmi-dissipation}
\end{equation}
$$

with the cells' jump $[\![\mathbf{v}]\!]$ and $\mathbf{H} = \partial\mathbf{U}/\partial\mathbf{v}$ at parameters of the mean
state. These are $\lbrace\rho_k\rbrace_\ln$ for the species' densities, $\lbrace\mathbf{u}\rbrace$,
$\lbrace\beta\rbrace$, $\lbrace e_k\rbrace$ and $\lbrace c_v\rbrace$. $\mathbf{H}[\![\mathbf{v}]\!]$ costs $O(N_s)$ without
forming $\mathbf{H}$. For any positive parameters

$$
\begin{equation}
[\![\mathbf{v}]\!]\cdot\mathbf{H}[\![\mathbf{v}]\!] = \sum_k \frac{R_k\,\delta\rho_k^2}{\lbrace\rho_k\rbrace_\ln} + \rho\,\beta\lvert\delta\mathbf{u}\rvert^2 + \frac{\rho\,c_v\,\delta\beta^2}{\beta^2} \ge 0,
\label{eq:gouasmi-dissipation-sign}
\end{equation}
$$

so every face dissipates entropy. With the log means as parameters, the species term
$\lbrace\rho_k\rbrace_\ln R_k[\![\ln\rho_k]\!]/R_k$ is $[\![\rho_k]\!]$ exactly, finite where a species is absent, and the
species part is local Lax-Friedrichs's. Unlike the single gas's, this dissipation is scalar and takes the cells'
jump, first order where the sensor fires, because the species' face values exist only inside the species flux.

## Double flux

A conservative scheme for a mixture whose $\gamma$ varies across a contact
(for example cold hydrogen against hot air) perturbs pressure and velocity
there: the conservative update of $\rho E$ mixes cells with different
$(\gamma, e_0)$, and eq. $\eqref{eq:frozen-surrogates}$ then returns a non-uniform pressure. The
double-flux model ([Abgrall & Karni 2001](../references.md#abgrall-karni-2001);
[Billet & Abgrall 2003](../references.md#billet-abgrall-2003);
[Ma, Lv & Ihme 2017](../references.md#ma-lv-ihme-2017)),
`[numerics] double_flux = true`, removes these oscillations at the cost of
exact energy conservation (`src/solver/solver_mixture.cpp`,
`src/numerics/mixture_flux.h`):

1. At the start of each time step, every cell freezes its
    $(\gamma_i^{\ast}, e_{0,i}^{\ast})$ from the true equation of state, eq. $\eqref{eq:frozen-surrogates}$.
2. Within all the stages of the step, cell pressures come from the frozen
    pair, $p_i = (\gamma_i^{\ast} - 1)\left(\rho E_i - \rho_i e_{0,i}^{\ast} - \tfrac12\rho_i\lvert\mathbf{u}_i\rvert^2\right)$,
    and each face computes two numerical fluxes from the same reconstructed
    $\mathbf{W}^L$, $\mathbf{W}^R$: $\hat{\mathbf{F}}^{(L)}$ converts both
    sides to conservative variables with the left cell's frozen pair, and
    $\hat{\mathbf{F}}^{(R)}$ with the right cell's. Mass and momentum use their mean, which keeps them
    conservative; the energy of each cell uses the flux computed with its own
    pair:

    $$
    \begin{equation}
    \hat F_{\rho} = \tfrac12\left(\hat F^{(L)}_{\rho} + \hat F^{(R)}_{\rho}\right), \qquad
    \hat{\mathbf{F}}_{\rho\mathbf{u}} = \tfrac12\left(\hat{\mathbf{F}}^{(L)}_{\rho\mathbf{u}} + \hat{\mathbf{F}}^{(R)}_{\rho\mathbf{u}}\right), \qquad
    \hat F_{\rho E}\big\vert_{\text{cell } L} = \hat F^{(L)}_{\rho E}, \quad
    \hat F_{\rho E}\big\vert_{\text{cell } R} = \hat F^{(R)}_{\rho E}.
    \label{eq:double-flux}
    \end{equation}
    $$

    Both fluxes estimate their wave speeds with each side's own frozen pair
    (`riemann::SideThermo`), so their mass fluxes agree at a contact for every
    Riemann solver. With the hybrid flux, each of the two is blended with the
    central flux computed with the same pair ([above](#hybrid-central-upwind-flux)). The
    species fluxes use the mean mass flux ([above](#species-fluxes)).

3. After the step, $\rho E$ of each cell is reset to the true equation of
    state at the pressure the frozen pair gives, keeping $\rho$, $\rho\mathbf{u}$
    and the composition: $T = p/(\rho R)$ and
    $\rho E = \rho\,e(T; Y) + \tfrac12\rho\lvert\mathbf{u}\rvert^2$.

A contact between gases at uniform pressure and velocity then stays exactly
uniform in $p$ and $\mathbf{u}$. Double flux cannot be combined with SIMPLER
splitting, whose reaction substep within the step would leave the frozen
thermodynamics stale ([Time integration](time_integration.md#simpler-balanced-splitting)).

## Viscous fluxes

By default the viscous fluxes use one point per face, at its centroid
(`ViscousFluxFunctor`, `src/numerics/viscous_flux.h`;
`MixtureViscousFluxFunctor`, `src/numerics/mixture_viscous_flux.h`), and with
[polynomial face gradients](#polynomial-face-gradients) the convective flux's
quadrature points.

### Face values and gradients

For a variable $q$ (velocity components, $T$, and for mixtures $X_k$) on an
interior face between cells $L$ and $R$, with
$\mathbf{d} = \mathbf{x}_R - \mathbf{x}_L$ (across periodic faces, $R$ at its
translated position),

$$
\begin{equation}
q_f = \tfrac12(q_L + q_R), \qquad
\nabla q_f = \overline{\nabla q} + \frac{(q_R - q_L) - \overline{\nabla q}\cdot\mathbf{d}}{\mathbf{d}\cdot\mathbf{n}}\,\mathbf{n}, \qquad
\overline{\nabla q} = \tfrac12\left(\nabla q_L + \nabla q_R\right),
\label{eq:face-values-and-gradients}
\end{equation}
$$

the average of the cell gradients of [Finite-volume discretization and reconstruction](finite_volume.md#gradients-for-the-viscous-terms)
corrected along the face normal so that its component along the line of
centroids equals the direct difference
([Diskin et al. 2010](../references.md#diskin-2010)). This suppresses
odd-even decoupling and stays consistent on non-orthogonal meshes.
Axisymmetric runs interpolate to the face center's projection on the line
of centroids, and subtract from $q_R - q_L$ the part of the jump of two
r-weighted averages due to the cells' different spreads.

Boundary faces:

- **walls**: a one-sided difference between the cell centroid and the wall
    replaces the normal component of the cell gradient,
    $\nabla q_f = \nabla q_i + \left((q_w - q_i)/d - \nabla q_i\cdot\mathbf{n}\right)\mathbf{n}$,
    with $q_w$ the wall velocity, the wall temperature of isothermal walls, and
    $d$ the normal distance from the centroid to the face. Adiabatic walls
    carry no heat flux and heat-flux walls the prescribed one;
- **symmetry planes**: only the normal stress, no work (the normal velocity
    vanishes), no heat or species flux;
- **transmissive faces** with an image face
    ([Boundary conditions and sources](boundaries_sources.md#transmissive-boundaries)): the values
    and gradients of that interior face, eq. $\eqref{eq:face-values-and-gradients}$;
- **outflow, far-field and characteristic faces** (and transmissive faces
    without an image): the cell's values with the normal derivatives removed;
- **mixture `inlet_state` faces**: the cell's values and gradients.

### Polynomial face gradients

With `viscous_gradients = "reconstruction"`
([Numerics](../guide/numerics.md#viscous-gradients)), a face between two cells
TENO finds smooth takes, at each of its quadrature points $\mathbf{x}_q$, the
values $q_L$, $q_R$ and gradients of the two cells' central polynomials there,

$$
\begin{equation}
\nabla q_q = \tfrac12\left(\nabla q_L + \nabla q_R\right) + \alpha\,\frac{q_R - q_L}{\lvert\mathbf{d}\cdot\mathbf{n}\rvert}\,\mathbf{n},
\qquad \alpha = \tfrac43,
\label{eq:polynomial-face-gradients}
\end{equation}
$$

with $\mathbf{d}$ between the cell centers
([Nishikawa 2010](../references.md#nishikawa-2010)); wall faces of fitted cells
take the jump to the wall value over $2\lvert\mathbf{d}\cdot\mathbf{n}\rvert$ to the
center. On smooth data the jump is $O(h^{p})$ for polynomials of degree $p - 1$,
so the term keeps the gradients' order $p - 1$ in general. For even degrees
(TENO5) on triangles and tetrahedra, however, the jump over the distance is the
leading error and its sign changes from face to face, so the residual's
order drops from $p - 1$ to $p - 2$ there; $\alpha = 0$ restores it on triangles.
The value of $\alpha$ was chosen by measuring both effects:

- **Accuracy.** For $0.25 \le \alpha \le 2$ the observed orders do not change on
  any cell type or degree; only the error constants do, in opposite directions
  on different meshes. $\alpha = 4/3$ is near the minimum of the residual error
  of TENO4 and TENO6 on quadrilaterals and of TENO4 on hexahedra. Smaller
  values lower the interior error of TENO5 (by 1.5 to 5.6 times at
  $\alpha = 0.75$) but raise it next to walls on triangles (1.6 times), so no
  other constant is at least as accurate everywhere.
- **Stability.** Without damping the operator has growing modes: eigenvalues
  of the linearized viscous residual with real parts up to a quarter of its
  spectral radius, on quadrilaterals, triangles, cells of aspect ratio 10 and
  stretched cells, for TENO4 to 6. They persist up to $\alpha = 0.4$ on
  stretched quadrilaterals and are gone from $\alpha = 0.5$ on every mesh
  measured, 2D and 3D. The spectral radius grows about linearly with
  $\alpha$; at $4/3$ it is up to 1.6 times the compact gradients' on periodic
  boxes, 2.0 on hexahedra of aspect ratio 10 and 2.2 at stretched walls. With
  the factor 2.05 on the viscous term of the time step
  ([Time integration](time_integration.md#time-step)), SSPRK3 stays stable to
  CFL 2.3 or more on all of them.

![Observed order and error of the viscous residual against the jump damping alpha on quadrilaterals and triangles for TENO4 to 6, and the spectral radius and largest real part of the linearized viscous operator against alpha on six 2D boxes](../images/theory/jump-damping-light.svg#gh-light-mode-only)
![Observed order and error of the viscous residual against the jump damping alpha on quadrilaterals and triangles for TENO4 to 6, and the spectral radius and largest real part of the linearized viscous operator against alpha on six 2D boxes](../images/theory/jump-damping-dark.svg#gh-dark-mode-only)

The stiffness panels are the 2D boxes (quadrilaterals and triangles: square,
aspect ratio 10, and stretched); the data and how they were measured are in
`tools/docs/jump_damping.py`.

The polynomials are those of the conservative variables; $\nabla \mathbf{u}$
and $\nabla T$ follow from them and the face values by the chain rule, and the
stress and heat flux are integrated with the convective flux's Gauss rule.
Faces next to a troubled cell or a cell whose polynomial is inadmissible at a
face point (its face values are then its mean) keep the
least-squares gradients of [Face values and gradients](#face-values-and-gradients).
The operator is stiffer than the compact one (1D symbol up to $8.2/h^2$
against $4/h^2$). Each cell's coefficients are stored once per stage (in the
unscaled frame, $N_k \times (d + 2)$ values per cell), and the halo cells next
to partition faces receive theirs from their owners.

### Single gas

With $\mu = \mu(T_f)$ from eq. (6) of [Governing equations](governing_equations.md#viscous-stress-and-heat-flux) and $\lambda = \mu c_p/Pr$ at the face
temperature (plus $\mu_t$, $\lambda_t$ averaged from the two cells in LES,
none at walls),

$$
\begin{equation}
\mathbf{F}^v_f = A_f\left[0,\ \boldsymbol{\tau}_f\cdot\mathbf{n},\ \mathbf{u}_f\cdot(\boldsymbol{\tau}_f\cdot\mathbf{n}) + \lambda\,\nabla T_f\cdot\mathbf{n}\right]^T,
\label{eq:single-gas}
\end{equation}
$$

with $\boldsymbol{\tau}_f$ from eq. (5) of [Governing equations](governing_equations.md#viscous-stress-and-heat-flux) at the face gradients (with the
hoop term $u_r/r$ in the divergence for axisymmetric runs) and
$\nabla T = (\nabla p - RT\nabla\rho)/(\rho R)$ from the gradients of
$\mathbf{W}$.

### Mixture diffusive fluxes

The transport coefficients $\mu$, $\lambda$, $\rho D_k W_k/\overline{W}$
and $D_k^T$ are computed per cell (eqs. (7)-(13) of [Thermodynamics and transport of mixtures](thermodynamics_transport.md#viscosity-and-conductivity)) and averaged to the
face. With $c_k = \overline{\rho D_k W_k/\overline{W}}$ on the face and
$Y_{k,f}$ the face average of the cell mass fractions, eq. (10) of [Thermodynamics and transport of mixtures](thermodynamics_transport.md#diffusive-fluxes) becomes

$$
\begin{equation}
j_{k,f} = -c_k\,\frac{\partial X_k}{\partial n} + \frac{Y_{k,f}}{\sum_j Y_{j,f}}\sum_j c_j\,\frac{\partial X_j}{\partial n} - D^T_{k,f}\,\frac{1}{T_f}\frac{\partial T}{\partial n},
\label{eq:mixture-diffusive-fluxes}
\end{equation}
$$

so $\sum_k j_{k,f} = 0$ to round-off, and the energy flux carries
$\sum_k h_k(T_f)\,j_{k,f}$ besides the work of the stress and the
conduction. In LES, $c_k$ gains $\mu_t W_k/(Sc_t\overline{W})$. Walls and
symmetry planes carry no heat or species flux (adiabatic, non-catalytic
walls).
