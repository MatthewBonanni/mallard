# Large-eddy simulation

With an `[les]` table (`type = "navier_stokes"`, planar runs), Mallard
solves the filtered equations with an explicit eddy-viscosity model of the
subgrid scales (SGS). This chapter gives the filtered equations, the four
SGS models, the filter width, the global dynamic procedure, the two
turbulent combustion models (thickened flame and partially stirred
reactor) and the synthetic turbulence of characteristic inlets. The
low-dissipation convective flux used with LES is in
[Numerical fluxes](fluxes.md#hybrid-central-upwind-flux). Usage:
[Large-eddy simulation](../guide/les.md); design and validation:
[LES design notes](../design/les.md).

## Filtered equations

With a spatial filter $\overline{\phi}$ of width $\Delta$ and the Favre
filter $\widetilde{\phi} = \overline{\rho\phi}/\overline{\rho}$, Mallard
solves eq. (2) of [Governing equations](governing_equations.md#conservation-laws) for $\overline{\rho}$, $\overline{\rho}\widetilde{\mathbf{u}}$,
$\overline{\rho}\widetilde{E}$ and $\overline{\rho}\widetilde{Y}_k$, with the
molecular fluxes evaluated at the filtered state and the unclosed SGS fluxes
modeled by gradient-diffusion closures:

$$
\begin{equation}
\boldsymbol{\tau}^\mathrm{sgs} = 2\mu_t\,\widetilde{\mathbf{S}}^d, \qquad
\mathbf{q}^\mathrm{sgs} = -\lambda_t\nabla\widetilde{T}, \quad \lambda_t = \frac{c_p\,\mu_t}{Pr_t}, \qquad
\mathbf{j}_k^\mathrm{sgs} = -\frac{\mu_t}{Sc_t}\frac{W_k}{\overline{W}}\nabla\widetilde{X}_k + \widetilde{Y}_k\sum_j\frac{\mu_t}{Sc_t}\frac{W_j}{\overline{W}}\nabla\widetilde{X}_j,
\label{eq:filtered-equations}
\end{equation}
$$

with $\widetilde{\mathbf{S}}^d = \tfrac12(\nabla\widetilde{\mathbf{u}} + \nabla\widetilde{\mathbf{u}}^T) - \tfrac13(\nabla\cdot\widetilde{\mathbf{u}})\mathbf{I}$
and $\mu_t = \overline{\rho}\,\nu_t$ (`src/solver/solver_les.cpp`). That is,
$\mu_t$ is added to $\mu$ in eq. (5) of [Governing equations](governing_equations.md#viscous-stress-and-heat-flux), $\lambda_t$ to $\lambda$, and for
mixtures $\overline{\rho}\,\nu_t/Sc_t$ to every $\rho D_k$ of eq. (10) of [Thermodynamics and transport of mixtures](thermodynamics_transport.md#diffusive-fluxes), so
the SGS species fluxes keep the correction velocity and sum to zero.
$Pr_t$ = `Pr_t` and $Sc_t$ = `Sc_t` (both default 0.9). The isotropic part
of the SGS stress, the SGS diffusion of kinetic energy and the
subgrid parts of the molecular fluxes are neglected, and without a
combustion model the filtered reaction rates are those of the filtered
state. Wall faces keep the molecular fluxes only
([Boundary conditions and sources](boundaries_sources.md#walls)), or take a wall model's
([Wall models](wall_models.md)). The eddy viscosity is
recomputed at every stage from the cell velocity gradients of the viscous
terms ([Finite-volume discretization and reconstruction](finite_volume.md#gradients-for-the-viscous-terms));
filter symbols are dropped in the other chapters.

## Subgrid-scale models

Each model is an eddy viscosity

$$
\begin{equation}
\nu_t = (C\Delta)^2\,\mathcal{D}(\mathbf{g}) \quad \text{(Smagorinsky, WALE, Sigma)}, \qquad
\nu_t = c\,\Delta^2\,\mathcal{D}(\mathbf{g}) \quad \text{(Vreman)},
\label{eq:subgrid-scale-models-1}
\end{equation}
$$

of the resolved velocity gradient $g_{ij} = \partial\widetilde{u}_i/\partial x_j$,
taken as that of a three-dimensional flow with $u_z = \partial_z = 0$ in 2D
builds (`src/physics/les.h`). With $\mathbf{S} = \tfrac12(\mathbf{g} + \mathbf{g}^T)$
and $\mathbf{A} : \mathbf{B} = A_{ij}B_{ij}$, the operators $\mathcal{D}$ and
the default constants (`[les] model`, `C`) are

- <a id="smagorinsky-model"></a>**Smagorinsky** ([Smagorinsky 1963](../references.md#smagorinsky-1963);
    Lilly's constant $C_s = 0.17$):

    $$
    \begin{equation}
    \mathcal{D} = \sqrt{2\,\mathbf{S}:\mathbf{S}};
    \label{eq:subgrid-scale-models-2}
    \end{equation}
    $$

- <a id="wale-model"></a>**WALE** ([Nicoud & Ducros 1999](../references.md#nicoud-ducros-1999);
    $C_w = 0.5$), with $\mathbf{S}^g$ the traceless symmetric part of $\mathbf{g}^2$:

    $$
    \begin{equation}
    \mathcal{D} = \frac{(\mathbf{S}^g:\mathbf{S}^g)^{3/2}}{(\mathbf{S}:\mathbf{S})^{5/2} + (\mathbf{S}^g:\mathbf{S}^g)^{5/4}}, \qquad
    S^g_{ij} = \tfrac12\left(g_{ik}g_{kj} + g_{jk}g_{ki}\right) - \tfrac13\delta_{ij}\,g_{kl}g_{lk};
    \label{eq:subgrid-scale-models-3}
    \end{equation}
    $$

- <a id="vreman-model"></a>**Vreman** ([Vreman 2004](../references.md#vreman-2004); $c = 0.07$),
    with $\alpha_{ij} = \partial\widetilde{u}_j/\partial x_i$ and
    $\beta_{ij} = \alpha_{mi}\alpha_{mj}$:

    $$
    \begin{equation}
    \mathcal{D} = \sqrt{\frac{B_\beta}{\alpha_{ij}\alpha_{ij}}}, \qquad
    B_\beta = \beta_{11}\beta_{22} - \beta_{12}^2 + \beta_{11}\beta_{33} - \beta_{13}^2 + \beta_{22}\beta_{33} - \beta_{23}^2;
    \label{eq:subgrid-scale-models-4}
    \end{equation}
    $$

- <a id="sigma-model"></a>**Sigma** ([Nicoud et al. 2011](../references.md#nicoud-2011);
    $C_\sigma = 1.35$; the default in 3D), with $\sigma_1 \ge \sigma_2 \ge \sigma_3 \ge 0$
    the singular values of $\mathbf{g}$:

    $$
    \begin{equation}
    \mathcal{D} = \frac{\sigma_3\,(\sigma_1 - \sigma_2)(\sigma_2 - \sigma_3)}{\sigma_1^2}.
    \label{eq:subgrid-scale-models-5}
    \end{equation}
    $$

    $\sigma_1^2$ is the largest eigenvalue of $\mathbf{G} = \mathbf{g}^T\mathbf{g}$
    from the trigonometric solution of its characteristic cubic (Nicoud et al.,
    appendix); $\sigma_2^2$ and $\sigma_3^2$ follow from
    $\sigma_2^2 + \sigma_3^2 = (I_2 - \sigma_2^2\sigma_3^2)/\sigma_1^2$ and
    $\sigma_2^2\sigma_3^2 = \det(\mathbf{g})^2/\sigma_1^2$, with $I_2$ the
    second invariant of $\mathbf{G}$, which keeps them accurate when small
    ($\sigma_3 = 0$ exactly for planar gradients). Sigma vanishes for every
    2D flow, so 2D builds reject it and default to WALE.

![The operator of each subgrid-scale model for canonical velocity gradients, and its decay toward a no-slip wall](../images/theory/sgs_models-light.svg#gh-light-mode-only)
![The operator of each subgrid-scale model for canonical velocity gradients, and its decay toward a no-slip wall](../images/theory/sgs_models-dark.svg#gh-dark-mode-only)

*Left: $\mathcal{D}$ of each model relative to $\lvert\mathbf{g}\rvert = (g_{ij}g_{ij})^{1/2}$,
for unit gradients; the last row is the mean over 2000 random traceless
gradients. Only Sigma vanishes in every case without turbulence: pure
shear, solid rotation, axisymmetric strain and any 2D gradient. Right:
$\mathcal{D}$ of a velocity field expanded from a no-slip wall in the distance
$y$; WALE and Sigma decay as $y^3$ like the subgrid stresses, Vreman as $y$
and Smagorinsky not at all
(`tools/docs/les_models.py`, from the operators in `src/physics/les.h`).*

## Filter width

The filter width is the cell size $\Delta_V = \lvert\Omega_i\rvert^{1/d}$
(`filter_width = "volume"`, the default in 2D) or, in 3D, that size
corrected for the cell's anisotropy as
[Scotti, Meneveau & Lilly 1993](../references.md#scotti-1993) propose
(`"scotti"`, the default in 3D):

$$
\begin{equation}
\Delta = \Delta_V\cosh\sqrt{\tfrac{4}{27}\left((\ln a_1)^2 - \ln a_1\ln a_2 + (\ln a_2)^2\right)}, \qquad
a_1 = \frac{h_1}{h_3},\ a_2 = \frac{h_2}{h_3}.
\label{eq:filter-width}
\end{equation}
$$

The extents $h_1 \le h_2 \le h_3$ of an arbitrary cell are
$h_m = \lvert\Omega_i\rvert/\lambda_m$, with $\lambda_m$ the eigenvalues of
its projected-area tensor $\tfrac12\sum_f A_f\,\mathbf{n}_f\mathbf{n}_f^T$
(exact for boxes, equal for regular tetrahedra).

![Scotti's correction factor of the filter width against the two aspect ratios of a cell](../images/theory/filter_width-light.svg#gh-light-mode-only)
![Scotti's correction factor of the filter width against the two aspect ratios of a cell](../images/theory/filter_width-dark.svg#gh-dark-mode-only)

*The factor $\Delta/\Delta_V$ of eq. $\eqref{eq:filter-width}$ over the aspect
ratios of a cell. Along both edges, pencils ($h_1 = h_2$) and pancakes
($h_2 = h_3$), it grows to 1.42 at an aspect ratio of 10 and 3.0 at 100: the
volume size alone underestimates the filter width of stretched wall cells.*

## Resolution of the reconstructions and the model's gradients

$\Delta_V$ does not depend on the reconstruction, but how far below the grid
cutoff $k_c = \pi/\Delta_V$ a scheme resolves the flow does, and so does how
well the model sees the resolved velocity gradient.

**Effective resolution.** For linear advection
$\partial_t u + a\,\partial_x u = 0$, a scheme turns a wave $e^{ikx}$ into
$\mathrm{d}\overline{u}/\mathrm{d}t = -\mathrm{i}a\tilde k(k)\,\overline{u}$;
the modified wavenumber $\tilde k$ equals $k$ for an exact scheme, and
$-\mathrm{Im}\,\tilde k$ measures the numerical dissipation. After the "1%
rule" of [Moura, Sherwin & Peiró 2015](../references.md#moura-2015), the
effective wavenumber $k_\mathrm{eff}$ is where the dissipation reaches 1% per
cell, and $r = \pi/(k_\mathrm{eff}\Delta_V)$ the ratio of the effective filter
width to $\Delta_V$:

$$
\begin{equation}
-\mathrm{Im}\,\tilde k(k_\mathrm{eff})\,\Delta_V = 0.01, \qquad
\Delta_\mathrm{eff} = \frac{\pi}{k_\mathrm{eff}} = r\,\Delta_V.
\label{eq:effective-width}
\end{equation}
$$

`tools/docs/effective_resolution.py` measures $\tilde k$ of Mallard's own
reconstructions with the HLLC flux, from one forward-Euler step of a density
wave at uniform velocity and pressure, projected onto the wave
([Pirozzoli 2006](../references.md#pirozzoli-2006)'s approximate dispersion
relation for the nonlinear schemes):

| Scheme | Quadrilaterals | Hexahedra | Irregular triangles |
|---|---|---|---|
| First order | 22.4 | | |
| MUSCL, no limiter | 5.84 | 5.91 | 4.34 |
| TENO3, central polynomial | 6.77 | 5.27 | 5.45 |
| TENO4, central polynomial | 3.68 | 3.69 | |
| TENO5, central polynomial | 4.32 | 3.31 | 3.83 |
| TENO6, central polynomial | 2.90 | 2.88 | |
| TENO5, every cell troubled | 4.36 | 3.34 | 3.83 |
| TENO5, sector stencils only | 6.78 | 4.63 | |

![Modified wavenumbers of the reconstructions](../images/theory/effective_resolution-light.svg#gh-light-mode-only)
![Modified wavenumbers of the reconstructions](../images/theory/effective_resolution-dark.svg#gh-dark-mode-only)

TENO5 resolves 1.35 (2D) to 1.8 (3D) times MUSCL's wavenumber. A smaller
width for TENO (Moura et al.'s argument for DG) lowers the model, and in
decaying isotropic turbulence that made TENO5 less accurate
([design notes](../design/les.md#31-order-aware-models-660)): what sets the
balance is the total spectral eddy viscosity near $k_c$, not the resolution.

**Spectral eddy viscosities.** On a developed field of the Comte-Bellot &
Corrsin case, the numerical and model parts of the spectral eddy viscosity
$\nu(k) = -T(k)/(2k^2E(k))$ follow from one right-hand side: $T$ is the
transfer of resolved energy by Mallard's operator minus that of the exact,
dealiased nonlinear term of the same band-limited field (numerics), or the
change of $T$ when the model is switched on (model)
([Domaradzki, Xiao & Smolarkiewicz 2003](../references.md#domaradzki-2003)).
In units of $\sqrt{E(k_c)/k_c}$ at $32^3$, with HLLC: the numerical part of
MUSCL rises to 0.27 at $k_c$ and that of TENO5 to 0.39 (less below
$0.6\,k_c$), while Sigma at its constant adds only 0.07 to 0.12 everywhere.
The Chollet-Lesieur target ([Chollet & Lesieur 1981](../references.md#chollet-1981))
is 0.27 on its plateau and 0.71 at $k_c$, so both schemes with the model
under-dissipate there, as the spectra show.

**The model's gradient.** The models' velocity gradient is the least-squares
gradient on the face neighbors, second order: on uniform cells its transfer
function is $\sin(k h)/(k h)$ per direction, near zero at the cutoff. On the
same fields, Sigma's mean eddy viscosity from these gradients is 0.30-0.65 of
its value from the exact gradient of the band-limited field (from 32³ to
128³; lower with the hybrid flux, which leaves more energy at the cutoff, and
higher with HLLC). The literature constants were set with such gradients
in mind: undoing the attenuation over-dissipates on resolved meshes, so
the constants are left as they are
([design notes](../design/les.md#31-order-aware-models-660)).

With `gradients = "reconstruction"` (TENO), the models take in each smooth cell
the gradient of TENO's central polynomial $u_i(\mathbf{x}) = \overline{u}_i +
\sum_l a_{il}\,\psi_l(\mathbf{x})$ (degree $p - 1$ at order $p$, exact for
polynomials of that degree) at the centroid,

$$
\begin{equation}
\frac{\partial u_i}{\partial x_j}\bigg|_{\mathbf{x}_c} = \frac{a_{ij}}{h},
\label{eq:polynomial-gradient}
\end{equation}
$$

the coefficients of the linear monomials (scaled by $h = V^{1/d}$), which
the reconstruction computes in the same pass over its stencil; velocity
gradients follow from those of the conservative variables. Troubled cells
($\sigma_i \ge \sigma_\mathrm{threshold}$), whose faces may use the sector
stencils, keep the least-squares gradient. The viscous fluxes keep the
least-squares gradients. The eddy viscosity enters PaSR's mixing time and the
thickened flame's efficiency as before, so both follow. In decaying isotropic
turbulence this helps at $32^3$ and hurts from $48^3$ on, where TENO5 plus
Sigma at its nominal strength over-dissipates above $0.4\,k_c$: a fixed
model cannot track what the scheme leaves to it
([design notes](../design/les.md#31-order-aware-models-660)).

## Global dynamic procedure

With `dynamic = true`, the model constant is computed once per time step
from the Germano identity over the whole domain
([Germano et al. 1991](../references.md#germano-1991);
[Lilly 1992](../references.md#lilly-1992); Favre-weighted as in
[Moin et al. 1991](../references.md#moin-1991);
`DynamicProcedureFunctor`). The test filter $\widehat{\phi}$ of a cell is
the volume-weighted average over the cell and its vertex neighbors, of width

$$
\begin{equation}
\widehat{\Delta}^2 = \Delta^2 + \frac{12}{d}\,\mathrm{tr}\,\mathrm{cov}(\mathbf{x}),
\label{eq:global-dynamic-procedure-1}
\end{equation}
$$

where $\mathrm{cov}(\mathbf{x})$ is the volume-weighted covariance of the
stencil's centroids ($\widehat{\Delta} = 3\Delta$ on uniform hexahedra).
Filtered gradients stand for the gradients of the filtered field. With the
model written as $\boldsymbol{\tau}^{\mathrm{sgs},d} = -2\,C^2\,\overline{\rho}\,\Delta^2\,\mathcal{D}(\mathbf{g})\,\widetilde{\mathbf{S}}^d$
(Vreman: $c$ for $C^2$),

$$
\begin{equation}
\mathbf{L} = \widehat{\overline{\rho}\widetilde{\mathbf{u}}\widetilde{\mathbf{u}}} - \frac{\widehat{\overline{\rho}\widetilde{\mathbf{u}}}\,\widehat{\overline{\rho}\widetilde{\mathbf{u}}}}{\widehat{\overline{\rho}}}, \qquad
\mathbf{M} = 2\left(\widehat{\overline{\rho}\,\Delta^2\mathcal{D}(\mathbf{g})\,\widetilde{\mathbf{S}}^d} - \widehat{\overline{\rho}}\,\widehat{\Delta}^2\,\mathcal{D}(\widehat{\mathbf{g}})\,\widehat{\mathbf{S}}^d\right),
\label{eq:global-dynamic-procedure-2}
\end{equation}
$$

$$
\begin{equation}
C^2 = \max\left(0,\ \frac{\langle\mathbf{L}^d:\mathbf{M}\rangle}{\langle\mathbf{M}:\mathbf{M}\rangle}\right),
\label{eq:global-dynamic-procedure-3}
\end{equation}
$$

with $\langle\cdot\rangle$ the volume integral over all owned cells, summed
in fixed point so that the constant is bitwise independent of the number
of ranks. A field without resolved strain ($\langle\mathbf{M}:\mathbf{M}\rangle = 0$)
keeps the previous constant.

## Thickened flame model

`[les.combustion] model = "tfles"` resolves a premixed flame thinner than
the mesh by thickening it
([Colin et al. 2000](../references.md#colin-2000);
[Légier et al. 2002](../references.md#legier-2002);
[Butler & O'Rourke 1977](../references.md#butler-orourke-1977);
`src/physics/tfles.h`). From the laminar flame's thermal thickness
$\delta_L$ and speed $s_L$ (`delta_L`, `s_L`) and its unburnt and burnt
temperatures (`T_unburnt`, `T_burnt`), each cell has a flame sensor, a
thickening factor and an efficiency:

$$
\begin{equation}
\Omega = \min\left(1,\ \frac{c\,(1 - c)}{c_0\,(1 - c_0)}\right), \quad
c = \min\left(1, \max\left(0, \frac{T - T_u}{T_b - T_u}\right)\right), \quad c_0 = 0.05,
\label{eq:thickened-flame-model-1}
\end{equation}
$$

$$
\begin{equation}
F = 1 + (F_\mathrm{max} - 1)\,\Omega, \qquad F_\mathrm{max} = \max\left(1,\ \frac{n_\mathrm{res}\,\Delta_V}{\delta_L}\right),
\label{eq:thickened-flame-model-2}
\end{equation}
$$

with $n_\mathrm{res}$ = `n_res` (default 5) cells across the thickened flame.
Within the flame, the molecular conductivity and diffusivities (thermal
diffusion included) are multiplied by $\mathcal{E}F$ and the reaction rates
by $\mathcal{E}/F$, so that the flame is $F$ times thicker and propagates at
$\mathcal{E}s_L$; the SGS heat and species fluxes are multiplied by
$1 - \Omega$, since the thickened flame is resolved. The rate multiplier is
applied by integrating each cell's chemistry over $(\mathcal{E}/F)\,\tau$
([Chemistry and radiation](chemistry_radiation.md#strang-splitting)).

The efficiency $\mathcal{E}$ restores the flame surface that thickening
removes from the subgrid wrinkling. <a id="dynamic-efficiency"></a>With `efficiency = "dynamic"` (the
default) it is the saturated power law of
[Charlette, Meneveau & Veynante 2002](../references.md#charlette-2002) at
the filter width $\Delta_e = F\delta_L$, with an exponent from the dynamic
procedure of [Wang, Boileau & Veynante 2011](../references.md#wang-2011):

$$
\begin{equation}
\mathcal{E} = F^{\beta}, \qquad
\beta = \frac{\ln\left(\sum_c \widehat{\lvert\nabla c\rvert}\,V_c \big/ \sum_c \lvert\nabla\widehat{c}\rvert\,V_c\right)}
{\sum_c \ln\gamma_c\,\lvert\nabla\widehat{c}\rvert\,V_c \big/ \sum_c \lvert\nabla\widehat{c}\rvert\,V_c},
\qquad \gamma_c^2 = 1 + \frac{n\,\widehat{\Delta}_c^2}{(F_{max}\delta_L)^2},
\label{eq:dynamic-efficiency}
\end{equation}
$$

from the identity that the total flame surface is the same seen at the
combustion filter and at the test filter,
$\langle \mathcal{E}_{\Delta_e}\lvert\nabla c\rvert\rangle =
\langle \mathcal{E}_{\gamma\Delta_e}\lvert\nabla\widehat{c}\rvert\rangle$.
$c$ is the sensor's progress variable and gradients are least squares on the
vertex-neighbor stencil. The test filter $\widehat{\cdot}$ is $n$ passes of
the volume average over the cell and its vertex neighbors, each of squared
width $\widehat{\Delta}_c^2 = (12/d)\,\mathrm{tr}(\mathrm{cov})$ of the
stencil's centroids ($8h^2$ on cubes of side $h$); $n$, fixed at setup, is
the smallest that makes $n\widehat{\Delta}^2$ reach $(F_{max}\delta_L)^2$ on
average over the thickened cells (4 on cubes at $n_{res} = 5$, $\gamma =
1.51$). The sums run over the owned cells with $F_{max} > 1$ and are exact
in fixed point, so $\beta$ does not depend on the rank count; $\beta$ is
clipped to $[0, 1]$, and is 0 when the resolved surface
$\sum_c\lvert\nabla\widehat{c}\rvert V_c$ is below $10^{-6}\sum_c V_c/\Delta_e$
(no flame). <a id="charlette-efficiency"></a>With `efficiency = "charlette"` it is their efficiency function
of a subgrid velocity at the filter width $F\delta_L$:

$$
\begin{equation}
\mathcal{E} = \left(1 + \min\left[F - 1,\ \Gamma\frac{u'_\Delta}{s_L}\right]\right)^{\beta},
\label{eq:thickened-flame-model-3}
\end{equation}
$$

with $\beta$ = `beta` (default 0.5) and

$$
\begin{equation}
\begin{aligned}
\Gamma &= \left[\left(f_u^{-a} + f_\Delta^{-a}\right)^{b/a} + f_{Re}^{-b}\right]^{-1/b}, \qquad
a = 0.6 + 0.2\,e^{-0.1\,u'_\Delta/s_L} - 0.2\,e^{-0.01F}, \quad b = 1.4, \\
f_u &= 4\sqrt{\frac{27C_k}{110}}\,\frac{18C_k}{55}\left(\frac{u'_\Delta}{s_L}\right)^2, \qquad
f_\Delta = \sqrt{\frac{27C_k\pi^{4/3}}{110}\left(F^{4/3} - 1\right)}, \qquad
f_{Re} = \sqrt{\frac{9}{55}\exp\left(-\frac{3C_k\pi^{4/3}}{2\,Re_\Delta}\right)}\,\sqrt{Re_\Delta},
\end{aligned}
\label{eq:thickened-flame-model-4}
\end{equation}
$$

$C_k = 1.5$ and $Re_\Delta = u'_\Delta F\delta_L/\nu$ ($\nu$ the molecular
kinematic viscosity). <a id="subgrid-velocity"></a>The SGS velocity is Colin et al.'s operator,
which ignores dilatation (`subgrid_velocity = "colin"`, the default), or a
multiple of the eddy viscosity (`"eddy_viscosity"`):

$$
\begin{equation}
u'_\Delta = 2\,\Delta_V^3\left\lvert\nabla^2(\nabla\times\widetilde{\mathbf{u}})\right\rvert
\qquad\text{or}\qquad u'_\Delta = C_u\,\frac{\nu_t}{\Delta_V},
\label{eq:thickened-flame-model-5}
\end{equation}
$$

with $C_u$ = `C_u` (default 28). The Laplacian of the vorticity is the
divergence of its face gradients, cell gradients averaged to interior faces
and corrected along the line of centroids as the viscous fluxes are
([Numerical fluxes](fluxes.md#viscous-fluxes)); boundary faces carry none. Without
the efficiency (`efficiency = "none"`) or where $F = 1$ or $u'_\Delta = 0$,
$\mathcal{E} = 1$. The fields $\Omega$, $F$ and $\mathcal{E}$ are evaluated
once per time step and held over its stages.

![Laminar and thickened flame with the flame sensor](../images/guide/tfles-light.svg#gh-light-mode-only)
![Laminar and thickened flame with the flame sensor](../images/guide/tfles-dark.svg#gh-dark-mode-only)

## Partially stirred reactor

`[les.combustion] model = "pasr"` scales each cell's reaction rates, those
of its filtered state, by the reacting fraction of the partially stirred
reactor ([Sabelnikov & Fureby 2013](../references.md#sabelnikov-fureby-2013);
`src/physics/pasr.h`):

$$
\begin{equation}
\kappa = \frac{\tau_c}{\tau_c + \tau_\mathrm{mix}}, \qquad
\tau_c = \frac{\rho\,c_p\,T}{\lvert\dot\omega_T\rvert}, \qquad
\tau_\mathrm{mix} = C_\mathrm{mix}\frac{\Delta_V^2}{\nu + \nu_t},
\label{eq:partially-stirred-reactor}
\end{equation}
$$

with $\dot\omega_T$ the heat release rate of eq. (2) of [Chemistry and radiation](chemistry_radiation.md#finite-rate-kinetics) at the filtered
state, $C_\mathrm{mix}$ = `C_mix` (default 1) and the cell size $\Delta_V$.
As the mesh resolves the mixing ($\Delta_V \to 0$), $\kappa \to 1$; where the
chemistry is fast, the rate tends to the mixing-limited
$\kappa\dot\omega \approx \dot\omega\,\tau_c/\tau_\mathrm{mix}$. $\kappa$ is
evaluated once per time step and applied as the rate multiplier of the
chemistry substeps.

## Synthetic inflow turbulence

A characteristic inlet (`inlet_state` with `nscbc`) with a `[boundaries.turbulence]`
table imposes a target velocity
$\mathbf{u}^\mathrm{t} = \overline{\mathbf{u}} + \mathbf{u}'$ per face, whose
fluctuation comes from the digital filter of
[Klein, Sadiki & Janicka 2003](../references.md#klein-2003) with the
Reynolds stress imposed as
[Lund, Wu & Squires 1998](../references.md#lund-1998) propose
(`src/boundary/synthetic_inflow.cpp`). How the target enters the flow is in
[Boundary conditions and sources](boundaries_sources.md#characteristic-boundaries).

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

## Synthetic initial turbulence

`[initialize.turbulence]` (and `turbulence` of an initial region) adds a
divergence-free random velocity, a sum of Fourier modes
$\mathbf{a}\cos(\mathbf{k}\cdot\mathbf{x} + \varphi)$ with
$\mathbf{a}\perp\mathbf{k}$ ([Kraichnan 1970](../references.md#kraichnan-1970);
`src/solver/synthetic_turbulence.cpp`), whose shells of wavenumber hold the
energy of a model spectrum ([user guide](../guide/initialization.md#synthetic-turbulence)).
Up to a constant set by `intensity`, `spectrum` is

$$
\begin{equation}
E(k) \propto
\begin{cases}
\dfrac{(k/k_e)^4}{\left(1 + (k/k_e)^2\right)^{17/6}}\,e^{-2(k\eta)^2} & \texttt{von\_karman\_pao} \text{ (default)}, \\[10pt]
(k/k_e)^4\,e^{-2(k/k_e)^2} & \texttt{passot\_pouquet},
\end{cases}
\label{eq:synthetic-initial-turbulence}
\end{equation}
$$

the von Kármán-Pao spectrum of [Bailly & Juvé 1999](../references.md#bailly-juve-1999)
with the dissipation range of $\eta$ = `kolmogorov_scale` (default none), and
that of [Passot & Pouquet 1987](../references.md#passot-pouquet-1987). $k_e$
follows from the integral length scale $L$ = `length_scale`,
$L = C\int_0^\infty E/k\,\mathrm{d}k \big/ \int_0^\infty E\,\mathrm{d}k$ with
$C = 3\pi/4$ in 3D and 2 in 2D ([Pope 2000](../references.md#pope-2000), §6.5).

## Precursor inflow

A characteristic inlet with a `[boundaries.precursor]` table takes its target
velocity from planes that a precursor run wrote: the velocity on a uniform grid
across a plane normal to a coordinate axis, every $\Delta t_p$, from a
`[[probes]]` entry of `type = "plane"` with `format = "planes"`
(`src/boundary/precursor_inflow.cpp`). The precursor is a flow in equilibrium,
such as a periodic channel or boundary layer, whose turbulence then enters the
inlet with its own statistics, correlations and spectra, as in the
precursor simulations reviewed by [Wu 2017](../references.md#wu-2017).

1. **Space.** The grid has $n_1 \times n_2$ points from $\mathbf{y}^\mathrm{lo}$
    to $\mathbf{y}^\mathrm{hi}$ along the transverse axes, ends included. A
    face whose centroid, less the inlet's `translate` $\mathbf{d}$, lies at
    grid coordinates
    $s_d = (y_d - d_d - y^\mathrm{lo}_d)/h_d = i_d + f_d$, with
    $h_d = (y^\mathrm{hi}_d - y^\mathrm{lo}_d)/(n_d - 1)$, $i_d$ an integer
    and $0 \le f_d \le 1$, takes the bilinear interpolation

    $$
    \begin{equation}
    \mathbf{u}_m(\mathbf{y}) = \sum_{a, b \in \{0, 1\}} w_a(f_1)\, w_b(f_2)\, \mathbf{u}_m(i_1 + a, i_2 + b),
    \qquad w_0(f) = 1 - f, \quad w_1(f) = f,
    \label{eq:precursor-inflow-1}
    \end{equation}
    $$

    of plane $m$ (linear in 2D). Linear fields are reproduced exactly; faces
    within half a spacing outside the grid take its edge.
2. **Time.** With the record's planes at $t_0 + m\,\Delta t_p$,
    $m = 0, \dots, M - 1$ (from `start_time`), the record time
    $r$ of the run time $t$ falls between planes $m$ and $m + 1$:

    $$
    \begin{equation}
    \mathbf{u}(r) = (1 - \alpha)\, \mathbf{u}_m + \alpha\, \mathbf{u}_{m+1},
    \qquad m = \min\left(\lfloor r/\Delta t_p \rfloor, M - 2\right), \quad \alpha = r/\Delta t_p - m.
    \label{eq:precursor-inflow-2}
    \end{equation}
    $$

3. **Loop.** A run longer than the record $S = (M - 1)\,\Delta t_p$ goes
    over it again with the period $P = S - B$, $B$ the blend time
    (`blend_time`, default $\Delta t_p$, at most $S/2$): pass
    $k = \lfloor t/P \rfloor$ at $s = t - kP$. On passes after the first,
    the first $B$ of each pass fades the end of the record into its start.
    With $\overline{\mathbf{u}}$ the record's time mean at each grid point
    and $w = s/B$,

    $$
    \begin{equation}
    \mathbf{u}' = \frac{w\,\left(\mathbf{u}(s) - \overline{\mathbf{u}}\right) + (1 - w)\left(\mathbf{u}(s + P) - \overline{\mathbf{u}}\right)}{\sqrt{w^2 + (1 - w)^2}}, \qquad s < B,
    \label{eq:precursor-inflow-3}
    \end{equation}
    $$

    and $\mathbf{u}' = \mathbf{u}(s) - \overline{\mathbf{u}}$ otherwise. For
    fluctuations of the two ends that are uncorrelated and of equal variance, the
    denominator keeps the variance through the blend; at $w = 0$ the target is
    where the previous pass ended, so the record joins without a jump.
4. **Scaling.** The target is
    $\mathbf{u}^\mathrm{t} = c_m\,\overline{\mathbf{u}} + c_f\,\mathbf{u}'$, with
    $c_m$ = `mean_scale` and $c_f$ = `fluctuation_scale` (both 1 by default):
    another bulk velocity, or another turbulence intensity.

The target enters through the inlet's incoming acoustic wave like any other
([Boundary conditions and sources](boundaries_sources.md#characteristic-boundaries)).
Every rank reads the same files and evaluates its own faces from the device
time, so the targets are the same on any partition, inside step graphs, and
after a restart.
