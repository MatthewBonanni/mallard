# Time integration

Mallard advances the semi-discrete equations (1) of [Finite-volume discretization and reconstruction](finite_volume.md#semi-discrete-equations),
$\mathrm{d}\overline{\mathbf{U}}/\mathrm{d}t = \mathbf{L}(\overline{\mathbf{U}}, t)$,
with explicit Runge-Kutta methods and a global time step from per-cell
spectral radii. Chemistry is split from this step
([Chemistry and radiation](chemistry_radiation.md#coupling-with-the-flow)). Usage:
[Numerics](../guide/numerics.md); measured stability and accuracy limits:
[Numerical studies](../numerics/overview.md#time-step).

## Right-hand side

$\mathbf{L}$ is evaluated at every stage (`Solver::calc_rhs`,
`src/solver/solver_rhs.cpp`, `solver_mixture.cpp`) in this order:
boundary states and the cell primitive variables (for mixtures, $T$ by
Newton, eq. (4) of [Thermodynamics and transport of mixtures](thermodynamics_transport.md#temperature-from-the-internal-energy));
the face reconstruction ([Finite-volume discretization and reconstruction](finite_volume.md#reconstruction)); the
shock sensor of the hybrid flux; the convective face fluxes and, for
mixtures, the species fluxes ([Numerical fluxes](fluxes.md)); the transport
coefficients, the eddy viscosity and the viscous face fluxes; the sum over
each cell's faces; the axisymmetric source, gravity, expression sources,
mass-flow forcing and radiation, integrated over the cell; the division by
the cell volume; and the sponge layers, as rates
([Boundary conditions and sources](boundaries_sources.md#sources)). Characteristic boundaries,
the dynamic SGS constant and the TFLES and PaSR fields are updated once per
step, at its first stage.

## Runge-Kutta methods

`[numerics] time_integrator` (`src/numerics/time_integrator.cpp`):

- **SSPRK3** (default), the three-stage, third-order strong-stability-preserving
    scheme of [Shu & Osher 1988](../references.md#shu-osher-1988)
    ([Gottlieb & Shu 1998](../references.md#gottlieb-shu-1998)):

    $$
    \begin{equation}
    \begin{aligned}
    \mathbf{U}^{(1)} &= \mathbf{U}^n + \Delta t\,\mathbf{L}(\mathbf{U}^n, t_n), \\
    \mathbf{U}^{(2)} &= \tfrac34\,\mathbf{U}^n + \tfrac14\left(\mathbf{U}^{(1)} + \Delta t\,\mathbf{L}(\mathbf{U}^{(1)}, t_n + \Delta t)\right), \\
    \mathbf{U}^{n+1} &= \mathbf{U}^n + \tfrac23\left(\mathbf{U}^{(2)} + \Delta t\,\mathbf{L}(\mathbf{U}^{(2)}, t_n + \tfrac12\Delta t) - \mathbf{U}^n\right);
    \end{aligned}
    \label{eq:runge-kutta-methods-1}
    \end{equation}
    $$

    the last stage is the convex combination
    $\tfrac13\mathbf{U}^n + \tfrac23(\cdots)$, written as an interpolation so
    that its weights sum to one exactly in floating point.

- **RK4**, the classical four-stage, fourth-order method
    ([Kutta 1901](../references.md#kutta-1901)):

    $$
    \begin{equation}
    \mathbf{U}^{n+1} = \mathbf{U}^n + \frac{\Delta t}{6}\left(\mathbf{k}_1 + 2\mathbf{k}_2 + 2\mathbf{k}_3 + \mathbf{k}_4\right), \quad
    \begin{aligned}
    \mathbf{k}_1 &= \mathbf{L}(\mathbf{U}^n, t_n), &
    \mathbf{k}_2 &= \mathbf{L}(\mathbf{U}^n + \tfrac12\Delta t\,\mathbf{k}_1, t_n + \tfrac12\Delta t), \\
    \mathbf{k}_3 &= \mathbf{L}(\mathbf{U}^n + \tfrac12\Delta t\,\mathbf{k}_2, t_n + \tfrac12\Delta t), &
    \mathbf{k}_4 &= \mathbf{L}(\mathbf{U}^n + \Delta t\,\mathbf{k}_3, t_n + \Delta t).
    \end{aligned}
    \label{eq:runge-kutta-methods-2}
    \end{equation}
    $$

- **FE**, forward Euler: $\mathbf{U}^{n+1} = \mathbf{U}^n + \Delta t\,\mathbf{L}(\mathbf{U}^n, t_n)$.
- **SSPRK54**, the five-stage, fourth-order SSP method of
    [Kraaijevanger 1991](../references.md#kraaijevanger-1991) and
    [Spiteri & Ruuth 2002](../references.md#spiteri-ruuth-2002) (SSP
    coefficient 1.508), and **RDPK3Sp35**, a five-stage, third-order method
    with an embedded second-order error estimate for error-controlled steps
    ([Ranocha et al. 2022](../references.md#ranocha-2022)), both in the
    low-storage 3S\* form of [Ketcheson 2010](../references.md#ketcheson-2010).
- **CK45**, the five-stage, fourth-order 2N-storage method of
    [Carpenter & Kennedy 1994](../references.md#carpenter-kennedy-1994).

`SSPRK54` and `RDPK3Sp35` share one implementation of Ketcheson's 3S\* form
([Ketcheson 2008](../references.md#ketcheson-2008), [2010](../references.md#ketcheson-2010)),
written for the deviations from U<sup>n</sup>:
`S += delta_i (Y_{i-1} - U^n)`, `Y_i = U^n + gamma1_i (Y_{i-1} - U^n) + gamma2_i S + beta_i dt L(Y_{i-1})`.
A steady state then stays bitwise steady (weights that round to a sum of
$1 - 2^{-54}$ change the carbuncle behavior, [Numerical studies](../numerics/overview.md#stationary-shocks-on-cell-faces)),
and one fused kernel per stage updates every register. For SSPRK54 the
coefficients come from Spiteri and Ruuth's Shu–Osher form re-solved to 50
digits (the fourth-order conditions hold to 1e-50, and their 15-digit values
agree to 1e-15); its equal ratios $\alpha/\beta = 1.508$ make $\delta_4$ and $\gamma_3$
vanish, so U<sup>n</sup>, the solution and `S = alpha_52 (Y_2 - U^n)` suffice.
`CK45` is the 2N form `D = A_i D + dt L(U)`, `U += B_i D`, with the RHS kept
apart from D. All run inside the step's
CUDA graph (dt read on the device), with SIMPLER and Strang splitting, and
take bitwise the same steps on any number of ranks.

Applied to $\mathrm{d}u/\mathrm{d}t = \lambda u$, each method advances
$u^{n+1} = R(\lambda\Delta t)\,u^n$ with a polynomial $R$; the step is
stable where $\lvert R\rvert \le 1$. The five-stage methods reach about
twice as far along the negative real axis as SSPRK3 and RK4, at five
right-hand-side evaluations per step instead of three or four:

![Stability regions of the six integrators in the complex plane of lambda dt, and the time error of the isentropic vortex against cfl for five of them](../images/theory/time_integrators-light.svg#gh-light-mode-only)
![Stability regions of the six integrators in the complex plane of lambda dt, and the time error of the isentropic vortex against cfl for five of them](../images/theory/time_integrators-dark.svg#gh-dark-mode-only)

*Left: regions computed from the coefficients in `src/numerics/time_integrator.cpp`
(`tools/docs/time_integrators.py`). Right: density error of the isentropic
vortex (40 × 40 quads, TENO5, t = 2) against RK4 at `cfl` 0.02, from
[time integrators](../numerics/overview.md#time-integrators).*

The face reconstructions fall back to first order where a face state would
have a non-positive density or pressure
([Finite-volume discretization and reconstruction](finite_volume.md#reconstruction)). Positivity of the cell
averages is enforced only by bound-preserving TENO's flux limiter (planar
single-gas runs, $\mathrm{CFL} \le 0.5$, SSP integrators), which bounds each
forward-Euler stage.

**Relaxation Runge–Kutta** ([Ranocha et al. 2020](../references.md#ranocha-2020)),
which rescales each step so that the total entropy changes as the spatial
discretization prescribes, is deferred until Mallard has entropy-stable
fluxes (#288): with the current upwind fluxes there is no entropy estimate
for it to preserve.

## Time step

With `[run] cfl`, the step is $\Delta t = \mathrm{CFL}\,\min_i\Delta t_i$
over all cells and ranks (otherwise the fixed `dt`), further limited by the
sponge layers to $\Delta t \le 1/\max_i\sigma_i$
([Boundary conditions and sources](boundaries_sources.md#sponge-layers)) and shortened to land
exactly on the end time and on output times. Each cell's step for
$\mathrm{CFL} = 1$ comes from its convective and viscous spectral radii
([Blazek 2015](../references.md#blazek-2015), eqs. 6.20-6.21 with $C = 4$;
`TimeStepFunctor`, `src/solver/solver_time_step.cpp`):

$$
\begin{equation}
\Delta t_i = \frac{2\,\lvert\Omega_i\rvert}{\displaystyle\sum_f\left(\lvert u_n\rvert + a\right)_f A_f + \frac{4\,\nu_\mathrm{eff}}{\lvert\Omega_i\rvert}\sum_f A_f^2 + \frac{\nu_\mathrm{eff}\,\lvert\Omega_i\rvert}{r_i^2}},
\label{eq:time-step-1}
\end{equation}
$$

where $(\lvert u_n\rvert + a)_f$ is the larger of the face's two cells
(with the face's unit normal), the last term is present in axisymmetric
viscous runs only ($r_i$ the radius of the revolved centroid, the decay of
$u_r$ by the hoop stress), and

$$
\begin{equation}
\nu_\mathrm{eff} =
\begin{cases}
\max\left(\tfrac43,\ \dfrac{\gamma}{Pr}\right)\dfrac{\mu}{\rho} & \text{single gas}, \\[8pt]
\max\left(\tfrac43(\mu + \mu_t),\ \gamma\left(\dfrac{\mu}{Pr} + \dfrac{\mu_t}{Pr_t}\right)\right)\dfrac{1}{\rho} & \text{single gas, LES}, \\[8pt]
\max\left(\dfrac43\dfrac{\mu}{\rho},\ \dfrac{\lambda}{\rho c_v},\ \max_k D_k\right) + \max\left(\dfrac43\nu_t,\ \dfrac{\lambda_t}{\rho c_v},\ \dfrac{\nu_t}{Sc_t}\right) & \text{mixtures},
\end{cases}
\label{eq:time-step-2}
\end{equation}
$$

with the SGS term only in LES. With `viscous_gradients = "reconstruction"` the
viscous term is multiplied by 2.05, the polynomial gradients' spectral radius
over the compact ones' ([Numerical fluxes](fluxes.md#polynomial-face-gradients)). In thickened flames the whole of $\nu_\mathrm{eff}$ is
multiplied by $\mathcal{E}F$ (a bound: the SGS fluxes themselves are scaled by $1 - \Omega$) ([Large-eddy simulation](les.md#thickened-flame-model)).
Half the sum over faces stands for the sum over coordinate directions of the
projected areas: on a uniform grid of spacing $h$, eq. $\eqref{eq:time-step-1}$ gives
$\Delta t = \mathrm{CFL}\,h/(\lvert u\rvert + \lvert v\rvert + 2a)$ in 2D
and $\mathrm{CFL}\,h/(\lvert u\rvert + \lvert v\rvert + \lvert w\rvert + 3a)$
in 3D. Mixtures use the frozen sound speed $a = \sqrt{\gamma p/\rho}$.

## Error-controlled steps

`[numerics.error_control]` with `RDPK3Sp35` sizes the steps by the embedded
error estimate, as in [Ranocha et al. 2022](../references.md#ranocha-2022)
(`src/numerics/step_control.cpp`):
with `w` the largest over owned cells and conservative variables of
`|e| / (abs_tol + rel_tol max(|U^n|, |U^{n+1}|))` and `eps = 1 / w`,
`dt_{n+1} = kappa(eps_{n+1}^{b1/k} eps_n^{b2/k} eps_{n-1}^{b3/k}) dt_n`
(`k` = 3, `beta` = (0.64, -0.31, 0.04)), with the limiter
`kappa(x) = 1 + atan(x - 1)` of [Söderlind & Wang 2006](../references.md#soderlind-wang-2006);
a step is accepted if `kappa >= 0.81` and otherwise restored to U<sup>n</sup>
and retried. The maximum norm, unlike Ranocha et al.'s weighted L2 norm, is
independent of the rank and thread counts, so steps stay bitwise
reproducible. The controller runs on the device in both the captured step and
the kernel-by-kernel path (a rejected graph is simply relaunched); restart
files carry its step proposal and error history, so restarts are exact.
Its cost and behavior: [Numerical studies](../numerics/overview.md#error-controlled-steps).

Not available with `[chemistry]` (a rejection would have to undo the
chemistry substeps) or `double_flux`.

## Splitting within a step

A time step of a reacting run is (`Solver::take_step`):

1. Strang splitting: chemistry over $\Delta t/2$ (fused with the previous
    step's second half by default, `fuse_half_steps`); SIMPLER: the transport
    tendency, then chemistry over $\Delta t$ ([Chemistry and radiation](chemistry_radiation.md#coupling-with-the-flow));
2. with double flux, freezing each cell's $(\gamma, e_0)$
    ([Thermodynamics and transport of mixtures](thermodynamics_transport.md#double-flux));
3. one Runge-Kutta step over $\Delta t$ (SIMPLER: over the second half step,
    with the frozen transport tendency subtracted);
4. with double flux, resetting $\rho E$ to the true equation of state;
5. Strang splitting: chemistry over $\Delta t/2$.
