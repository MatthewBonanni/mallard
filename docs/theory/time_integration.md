# Time integration

Mallard advances the semi-discrete equations (1) of [Finite-volume discretization and reconstruction](finite_volume.md#semi-discrete-equations),
$\mathrm{d}\overline{\mathbf{U}}/\mathrm{d}t = \mathbf{L}(\overline{\mathbf{U}}, t)$,
with explicit Runge-Kutta methods and a global time step from per-cell
spectral radii. Chemistry is split from this step and advanced by a stiff
integrator, RODAS or BDF ([Splitting within a step](#splitting-within-a-step)). Usage:
[Numerics](../guide/numerics.md); measured stability and accuracy limits:
[Numerical studies](../numerics/overview.md#time-step).

## Right-hand side

$\mathbf{L}$ is evaluated at every stage (`Solver::calc_rhs`,
`src/solver/solver_rhs.cpp`, `solver_mixture.cpp`) in this order:
boundary states and the cell primitive variables (for mixtures, $T$ by
Newton, eq. (5) of [Thermodynamics and transport of mixtures](thermodynamics_transport.md#temperature-from-the-internal-energy));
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

- <a id="ssprk3"></a>**SSPRK3** (default), the three-stage, third-order strong-stability-preserving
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

- <a id="rk4"></a>**RK4**, the classical four-stage, fourth-order method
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

- <a id="forward-euler"></a>**FE**, forward Euler: $\mathbf{U}^{n+1} = \mathbf{U}^n + \Delta t\,\mathbf{L}(\mathbf{U}^n, t_n)$.
- <a id="ssprk54"></a>**SSPRK54**, the five-stage, fourth-order SSP method of
    [Kraaijevanger 1991](../references.md#kraaijevanger-1991) and
    [Spiteri & Ruuth 2002](../references.md#spiteri-ruuth-2002) (SSP
    coefficient 1.508), and <a id="rdpk3sp35"></a>**RDPK3Sp35**, a five-stage, third-order method
    with an embedded second-order error estimate for error-controlled steps
    ([Ranocha et al. 2022](../references.md#ranocha-2022)), both in the
    low-storage 3S\* form of [Ketcheson 2010](../references.md#ketcheson-2010).
- <a id="ck45"></a>**CK45**, the five-stage, fourth-order 2N-storage method of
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
(with the face's unit normal) or, at a boundary face, of its cell and its
exterior state (below), the last term is present in axisymmetric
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

At a boundary face the exterior state's wave speed
(`BoundaryData::exterior_wave_speed`, `src/boundary/boundary.h`, in
`TimeStepFunctor` and `MixtureTimeStepFunctor`)

$$
\begin{equation}
(\lvert u_n\rvert + a)^b = \lvert\mathbf{u}^b\cdot\mathbf{n}\rvert + \sqrt{\gamma^b p^b/\rho^b}
\label{eq:time-step-exterior}
\end{equation}
$$

counts too, so that a fast inflow limits the step before it has entered the
domain. $\mathbf{W}^b$ is the exterior state
([Boundary conditions and sources](boundaries_sources.md#weak-imposition)) of the boundary cell's
average, not of the reconstructed face state: the prescribed state of
`inlet_state` and `dirichlet`, the far-field state, and the ghosts of walls
and symmetry planes. An `inlet_state` with `nscbc` uses its target: the
prescribed density and pressure with the face's target velocity, synthetic
turbulence or precursor planes included. `inlet_stagnation` and
`inlet_mass_flow` without `nscbc`, whose exterior state is solved for the flux
only, use the cell's own state. Transmissive faces (`outlet_extrapolation`
and the other characteristic boundaries) and partition faces add nothing
beyond the cell. $\gamma^b$ is the cell's, except for mixtures at
inlets, whose prescribed composition brings its own frozen
$\gamma$ ([Numerical fluxes](fluxes.md#frozen-surrogates)): at `T` of `inlet_state` and
`inlet_mass_flow`, and at `T0` of `inlet_stagnation`.

### Time-step diffusivity

For mixtures, each cell's molecular effective diffusivity for the viscous
time-step limit, the first term of the mixture case of eq. $\eqref{eq:time-step-2}$
(`MixtureTransportFunctor`, `src/numerics/mixture_viscous_flux.h`), is

$$
\begin{equation}
\nu_\mathrm{eff} = \max\left(\frac{4}{3}\frac{\mu}{\rho},\ \frac{\lambda}{\rho c_v},\ \max_k D_k\right);
\label{eq:time-step-diffusivity}
\end{equation}
$$

thermal diffusion couples the species to $T$ one way and adds no diffusive
eigenvalue.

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
    tendency, then chemistry over $\Delta t$ ([below](#strang-splitting), integrated by
    [RODAS](#stiff-integration-rodas) or [BDF](#stiff-integration-bdf));
2. with double flux, freezing each cell's $(\gamma, e_0)$
    ([Numerical fluxes](fluxes.md#double-flux));
3. one Runge-Kutta step over $\Delta t$ (SIMPLER: over the second half step,
    with the frozen transport tendency subtracted);
4. with double flux, resetting $\rho E$ to the true equation of state;
5. Strang splitting: chemistry over $\Delta t/2$.

![Strang and SIMPLER splitting over one step](../images/theory/splitting_sequence-light.svg#gh-light-mode-only)
![Strang and SIMPLER splitting over one step](../images/theory/splitting_sequence-dark.svg#gh-dark-mode-only)

### Strang splitting

By default (`[chemistry] coupling = "strang"`), each time step is the
symmetric sequence ([Strang 1968](../references.md#strang-1968);
`Solver::take_step`, `src/solver/solver_run.cpp`)

$$
\begin{equation}
\mathbf{U}^{n+1} = \mathcal{R}_{\Delta t/2}\;\mathcal{T}_{\Delta t}\;\mathcal{R}_{\Delta t/2}\;\mathbf{U}^n,
\label{eq:strang-splitting}
\end{equation}
$$

where $\mathcal{R}_\tau$ integrates eq. (9) of [Chemistry and radiation](chemistry_radiation.md#reactor-equations) in every cell over $\tau$ and
$\mathcal{T}_{\Delta t}$ is one step of the explicit time integrator on the
flow's right-hand side (fluxes, sources, sponges, radiation;
[Right-hand side](#right-hand-side)). With `fuse_half_steps = true` (the
default) the trailing half step of one time step and the leading half step of
the next are fused into one call over $(\Delta t^n + \Delta t^{n+1})/2$; the
reactor equations are autonomous, so this is the same splitting. Output at a
step boundary applies the pending half step to a copy of the state. The splitting is second
order, but its fixed point moves with $\Delta t$.

### SIMPLER balanced splitting

With `coupling = "simpler"`, Mallard uses the SIMPLER scheme of
[Wu, Ma & Ihme 2019](../references.md#wu-ma-ihme-2019) (their eqs. 3.18;
`Solver::take_simpler_step`). With $\mathcal{T}(\mathbf{U})$ the flow's
right-hand side and $\mathcal{R}(\mathbf{U})$ the chemical one,

$$
\begin{equation}
\begin{aligned}
\mathbf{c} &= -\mathcal{T}(\mathbf{U}^n), \\
\mathbf{U}^{\ast} &= \mathbf{U}(t_n + \Delta t) \;\text{ of }\; \frac{\mathrm{d}\mathbf{U}}{\mathrm{d}t} = \mathcal{R}(\mathbf{U}) - \mathbf{c}, \quad \mathbf{U}(t_n) = \mathbf{U}^n, \\
\mathbf{U}^{n+1} &= \mathbf{U}(t_n + \Delta t) \;\text{ of }\; \frac{\mathrm{d}\mathbf{U}}{\mathrm{d}t} = \mathcal{T}(\mathbf{U}) + \mathbf{c}, \quad \mathbf{U}(t_n + \Delta t/2) = \mathbf{U}^{\ast}.
\end{aligned}
\label{eq:simpler-balanced-splitting-1}
\end{equation}
$$

The reaction substep runs over the whole step with the transport tendency
as a constant source; the transport substep is one step of the explicit
integrator over the second half of the step on
$\mathcal{T}(\mathbf{U}) - \mathcal{T}(\mathbf{U}^n)$. The half length
makes the scheme second order. A steady state of the full system,
$\mathcal{R}(\mathbf{U}^n) + \mathcal{T}(\mathbf{U}^n) = 0$, is a fixed
point at every $\Delta t$.

In the reaction substep every cell's $\rho$, $\rho\mathbf{u}$ and $\rho E$
move to $\mathbf{U}^n + \Delta t\,\mathcal{T}(\mathbf{U}^n)$. A cell whose
chemistry is active (eq. (10) of [Chemistry and radiation](chemistry_radiation.md#reactor-equations)) at $\mathbf{U}^n$ or at that end state
integrates the forced reactor: with $y_k = \rho Y_k/\rho^n$,
$g_k = \mathcal{T}_{\rho Y_k}(\mathbf{U}^n)/\rho^n$ and $g_e$ the constant
rate of change of the internal energy per unit initial mass between
$\mathbf{U}^n$ and the end state,

$$
\begin{equation}
\frac{\mathrm{d}y_k}{\mathrm{d}t} = \frac{\dot\omega_k}{\rho^n} + g_k, \qquad
\frac{\mathrm{d}T}{\mathrm{d}t} = \frac{g_e - \sum_k e_k\,g_k - \sum_k e_k\,\dot\omega_k/\rho^n}{\sum_k y_k\,c_{v,k}},
\label{eq:simpler-balanced-splitting-2}
\end{equation}
$$

an autonomous system whose species rows of the Jacobian are those of
eq. (9) of [Chemistry and radiation](chemistry_radiation.md#reactor-equations). Sub-steps are rejected only below
$y_k = -\mathrm{atol} - \Delta t\max(0, -g_k)$, since a forcing that
removes a species can drive the exact solution that far below zero. The end
mass fractions are clipped and renormalized at the end density; other cells
take the forward-Euler update of their partial densities. Without chemistry
a SIMPLER step is therefore $\mathbf{U}^n + \Delta t\,\mathcal{T}(\mathbf{U}^n)$
followed by the integrator over $\Delta t/2$, which changes the
integrator's stability polynomial (with SSPRK3, $1 + z + z^2/2 + z^3/8 + z^4/48$):
stable with upwind fluxes but not on the imaginary axis, so SIMPLER rejects
the non-dissipative hybrid flux, as well as `double_flux` and
`fuse_half_steps` ([design notes](../design/chemistry.md#simpler-balanced-splitting-option)).

With TFLES or PaSR ([Large-eddy simulation](les.md)), a cell's reaction rates are
scaled by a factor $s$: its reactor is integrated over $s\,\tau$ instead
(with forcing $\mathbf{g}/s$), which is the same ODE.

## Stiff integration: RODAS

The reactor equations, eq. (9) of [Chemistry and radiation](chemistry_radiation.md#reactor-equations), are integrated by RODAS
([Hairer & Wanner 1996](../references.md#hairer-wanner-1996), §IV.7), a
stiffly accurate, L-stable Rosenbrock method of order 4 with an embedded
order-3 solution, with $\gamma = 1/4$ and the coefficients of `rodas.f`
(`src/chemistry/rosenbrock.h`). A step of size $h$ from $\mathbf{y}_0$
solves six linear systems with the one matrix
$\mathbf{A} = \mathbf{I}/(\gamma h) - \mathbf{J}$,
$\mathbf{J} = \partial\mathbf{f}/\partial\mathbf{y}(\mathbf{y}_0)$:

$$
\begin{equation}
\mathbf{A}\,\mathbf{k}_s
= \mathbf{f}\Big(\mathbf{y}_0 + \sum_{l<s} a_{sl}\mathbf{k}_l\Big) + \frac{1}{h}\sum_{l<s} c_{sl}\mathbf{k}_l,
\qquad s = 1,\dots,6,
\label{eq:stiff-integration-rodas-1}
\end{equation}
$$

except that stage 6 is evaluated at
$\mathbf{y}_0 + \sum_{l\le 4} a_{5l}\mathbf{k}_l + \mathbf{k}_5$. The
solution is $\mathbf{y}_1 = \mathbf{y}_0 + \sum_{l\le 4} a_{5l}\mathbf{k}_l + \mathbf{k}_5 + \mathbf{k}_6$
(stiffly accurate) and $\mathbf{k}_6$ is the error estimate. A step is
accepted when the new state is admissible (no mass fraction below
$-\mathrm{atol}$, positive $T$) and

$$
\begin{equation}
\mathrm{err} = \left(\frac{1}{N_s + 1}\sum_i\left(\frac{k_{6,i}}{\mathrm{atol}_i + \mathrm{rtol}\,\max(\lvert y_{0,i}\rvert, \lvert y_{1,i}\rvert)}\right)^{2}\right)^{1/2} \le 1,
\label{eq:stiff-integration-rodas-2}
\end{equation}
$$

with $\mathrm{rtol}$ = `rtol` (default $10^{-6}$),
$\mathrm{atol}_i$ = `atol` (default $10^{-10}$) for the mass fractions and
0 for $T$. The next step is

$$
\begin{equation}
h_\mathrm{new} = h\,\min\left(6,\ \max\left(0.2,\ 0.9\,\mathrm{err}^{-1/4}\right)\right),
\label{eq:stiff-integration-rodas-3}
\end{equation}
$$

capped at $h$ right after a rejection. A rejected step retries with
$h\max(0.2, 0.9\,\mathrm{err}^{-1/4})$, or with $h/4$ if $\mathbf{A}$ is
singular or the state inadmissible. Each cell keeps its last proposed $h$
for its next call (first guess $10^{-7}$ s); a call fails after `max_steps`
(default $10^5$) accepted and rejected sub-steps, or when $h$ falls below
$10^{-14}$ of the interval.

## Stiff integration: BDF

With `[chemistry] integrator = "bdf"` the reactor equations are integrated
instead by a variable-order (1 to 5) backward differentiation formula
(`integrate_bdf`, `src/chemistry/bdf.h`), with the backward-difference form
and step changes of [Shampine & Reichelt 1997](../references.md#shampine-reichelt-1997)
and the Newton iteration, Jacobian reuse and failure handling of CVODE
([Hindmarsh et al. 2005](../references.md#hindmarsh-2005)). It shares
RODAS's system, error norm, admissibility test, linear solvers, options and
first step, so a reactor runs with either.

The method keeps the backward differences $\mathbf{D}_0 = \mathbf{y}_n$,
$\mathbf{D}_k = \nabla^k\mathbf{y}_n$ ($k \le q + 2$) of the solution at
the current step $h$. A step of order $q$ predicts
$\mathbf{y}^{(0)} = \sum_{k=0}^{q}\mathbf{D}_k$ and solves the BDF for the
correction $\mathbf{d} = \mathbf{y}_{n+1} - \mathbf{y}^{(0)}$,

$$
\begin{equation}
\mathbf{d} - c\,\mathbf{f}\big(\mathbf{y}^{(0)} + \mathbf{d}\big) + \boldsymbol{\psi} = 0, \qquad
c = \frac{h}{\alpha_q}, \quad
\boldsymbol{\psi} = \frac{1}{\alpha_q}\sum_{k=1}^{q}\gamma_k\,\mathbf{D}_k, \quad
\gamma_k = \alpha_k = \sum_{j=1}^{k}\frac{1}{j},
\label{eq:stiff-integration-bdf-1}
\end{equation}
$$

by a simplified Newton iteration from $\mathbf{d} = 0$ with the matrix
factored at an earlier $c_f$:

$$
\begin{equation}
\Delta\mathbf{d} = \frac{2}{1 + c/c_f}\,\left(\mathbf{I} - c_f\,\mathbf{J}\right)^{-1}\left(c\,\mathbf{f}\big(\mathbf{y}^{(0)} + \mathbf{d}\big) - \boldsymbol{\psi} - \mathbf{d}\right),
\label{eq:stiff-integration-bdf-2}
\end{equation}
$$

the factor correcting for the drift of $c$ since the factorization. With
$\lVert\cdot\rVert$ the weighted RMS norm of eq. $\eqref{eq:stiff-integration-rodas-2}$, weights from $\mathbf{y}_n$,
the iteration converges when
$\lVert\Delta\mathbf{d}\rVert\min(1, \rho) \le 0.1\,(q + 1)$, a tenth of
the error test's budget, with the rate
$\rho = \max(0.3\,\rho_\mathrm{prev},\ \lVert\Delta\mathbf{d}_m\rVert/\lVert\Delta\mathbf{d}_{m-1}\rVert)$
carried across steps and reset to 1 at each factorization. It fails
after 3 iterations, when an increment exceeds twice the previous one, or
when it is not finite.

**Jacobian and factorization reuse.** $\mathbf{J}$ is the analytical
Jacobian of eq. (9) of [Chemistry and radiation](chemistry_radiation.md#reactor-equations), evaluated at the start of a call and
again every 50 accepted steps; $\mathbf{I}/c - \mathbf{J}$ is refactored
(dense or sparse LU, as for RODAS) only when $\lvert c/c_f - 1\rvert > 0.3$
after $\mathbf{J}$ changes or Newton fails. When Newton fails, a Jacobian older than the last
accepted state is re-evaluated there and the step retried; with a current
one, $h$ is divided by 4.

**Error test.** A converged step is accepted when the new state is
admissible and

$$
\begin{equation}
\mathrm{err}_q = \frac{\lVert\mathbf{d}\rVert}{q + 1} \le 1,
\label{eq:stiff-integration-bdf-3}
\end{equation}
$$

with the weights of eq. $\eqref{eq:stiff-integration-rodas-2}$ from $\max(\lvert\mathbf{y}_n\rvert, \lvert\mathbf{y}_{n+1}\rvert)$.
On acceptance the differences are updated
($\mathbf{D}_{q+2} = \mathbf{d} - \mathbf{D}_{q+1}$, $\mathbf{D}_{q+1} = \mathbf{d}$,
then $\mathbf{D}_k \mathrel{+}= \mathbf{D}_{k+1}$ for $k = q, \dots, 0$).

**Step and order.** A step of order $k$ whose error estimate is
$\mathrm{err}_k$ allows the step factor

$$
\begin{equation}
\eta_k = \frac{1}{(b_k\,\mathrm{err}_k)^{1/(k+1)} + 10^{-6}}, \qquad
\mathrm{err}_{q-1} = \frac{\lVert\mathbf{D}_q\rVert}{q}, \quad
\mathrm{err}_{q+1} = \frac{\lVert\mathbf{D}_{q+2}\rVert}{q + 2},
\label{eq:stiff-integration-bdf-4}
\end{equation}
$$

with biases $b = 2$ for orders $q - 1$ and $q$ and $b = 3$ for $q + 1$
(CVODE's are 6, 6 and 10; the smaller ones took less time on large
mechanisms). After each accepted step the method takes $\eta_q$; once
$q + 1$ steps have been taken at the same $h$, whichever of $q - 1$, $q$
and $q + 1$ (within 1 to 5) allows the largest step. The factor is capped
at 10, and $h$ and the order change only when it reaches 1.5
(quasi-constant steps); the differences are then rescaled to the new step,
$\mathbf{D} \leftarrow (\mathbf{R}\mathbf{U})^T\mathbf{D}$, with
$R_{ij} = \prod_{m=1}^{i}(m - 1 - \eta j)/m$ and $\mathbf{U}$ the same at
$\eta = 1$. A rejected step takes $\max(\eta_q, \eta_{q-1})$, moving to
order $q - 1$ if that is larger, within $[0.2, 0.9]$ ($1/4$ if the error
is not finite); three failed error tests in a row restart at order 1. An accurate but inadmissible step (a few mass
fractions below $-\mathrm{atol}$, which the RMS norm lets through) retries
at order 1 with $h/2$: order 1 damps the decaying species that overshoot
zero at higher orders. A call starts at order 1 with
$\mathbf{D}_1 = h\,\mathbf{f}(\mathbf{y}_0)$, shortens its last step to end
exactly at the end of the interval, and returns the step it would have
taken otherwise, which the cell keeps for its next call; it fails as RODAS
does.

The error estimate of eq. $\eqref{eq:stiff-integration-bdf-3}$ is that of the solution kept, so at the
same tolerances BDF is less accurate than RODAS where trace species matter
([Thermochemistry](../guide/thermochemistry.md#finite-rate-chemistry)).
