# Lagrangian particles

Mallard follows point particles through the flow, each with its own
position and, for solid particles, its own velocity and temperature, advanced
by the time integrator of the flow together with it. This chapter gives the
models as implemented (`src/particles/`): the equations of motion, every
force with its assumptions and range of validity, the drag laws with their
Reynolds, Mach and Knudsen number dependence, the heat transfer, and the
interaction with walls and other boundaries. How the equations are
discretized (the gas at a particle, location, integration in time, bounces,
migration across ranks, data layout) and how accurate that is:
[Numerical methods for particles](../numerics/particles.md).
Usage: [Particles](../guide/particles.md); measured orders:
[verification manual](../verification/index.md#lagrangian-particles); design
rationale: [particles](../design/particles.md).

## Assumptions

The particles are dilute point particles, one-way coupled by default:

- **Dilute and, by default, one-way coupled.** The gas moves the particles;
  they do not act on each other (no collisions, no wakes of one particle felt
  by another), nor on the gas. That holds for volume fractions below about
  $10^{-6}$, and for mass loadings small enough that the particles' momentum
  and energy are negligible against the gas's
  ([Elghobashi 1994](../references.md#elghobashi-1994),
  [Balachandar & Eaton 2010](../references.md#balachandar-eaton-2010)).
  With `coupling = "two-way"` solid particles act on the gas too, which
  extends this to volume fractions of about $10^{-3}$
  ([Two-way coupling](#two-way-coupling)).
- **Point particles.** Each particle is smaller than the cells and the
  smallest scales of the flow around it, so that the gas state at its center,
  the *undisturbed* flow interpolated from the resolved field, drives it,
  through correlations for an isolated sphere in a locally uniform (or
  linearly varying) flow.
- **Rigid spheres** of one diameter $d$ and one material density $\rho_p$
  for all particles of a run, which neither deform, break up nor rotate in a
  way that enters the forces (no Magnus lift).
- **Uniform particle temperature** (with heat transfer): conduction within
  the particle is fast against the transfer at its surface, a Biot number
  $Bi = h_c d / (6 k_p) \ll 1$ with $h_c$ the heat transfer coefficient and
  $k_p$ the particle's conductivity.
- **A single gas** ([Governing equations](governing_equations.md)): solid
  particles need its viscosity, so `[physics] type = "navier_stokes"`;
  tracers also move in mixtures.

## Equations of motion

### Tracers

A tracer is a massless particle that moves with the gas velocity
$\mathbf{u}$ at its position $\mathbf{x}_p$:

$$
\begin{equation}
\frac{\mathrm{d}\mathbf{x}_p}{\mathrm{d}t} = \mathbf{u}(\mathbf{x}_p, t).
\label{eq:tracer}
\end{equation}
$$

Its trajectory is a pathline of the flow: in a steady flow, a streamline.

### Subgrid dispersion

In an LES, $\mathbf{u}$ is the filtered velocity, and a tracer that moves with
it alone misses the subgrid eddies. With `subgrid_dispersion`, a tracer moves
with $\mathbf{u} + \mathbf{u}'$, its subgrid velocity $\mathbf{u}'$ an
Ornstein-Uhlenbeck process, the simplest Langevin model
([Pope 2000](../references.md#pope-2000), §12.3), in each component:

$$
\begin{equation}
\mathrm{d}u'_i = -\frac{u'_i}{T}\,\mathrm{d}t + \sqrt{\frac{2\sigma^2}{T}}\,\mathrm{d}W_i,
\qquad
\sigma^2 = \frac{2}{3}k,
\qquad
T = \frac{\nu_t}{Sc_t\,\sigma^2},
\label{eq:subgrid-dispersion}
\end{equation}
$$

with $W_i$ independent Wiener processes. Its variance $\sigma^2$ is that of
isotropic subgrid turbulence of kinetic energy
$k = (\nu_t / (C_k \Delta))^2$, from the eddy viscosity $\nu_t$ of the cell
and its filter width $\Delta$ (those of `[les]`) and $C_k = 0.094$, the
constant of $\nu_t = C_k \Delta \sqrt{k}$ for a Kolmogorov spectrum cut at
$\Delta$ with Lilly's Smagorinsky constant ([Pope 2000](../references.md#pope-2000), §13.4). Its time scale
$T = 3 C_k \Delta / (2 Sc_t \sqrt{k})$ makes the long-time diffusivity of a
cloud, $\sigma^2 T$ ([Taylor 1922](../references.md#taylor-1922)), the subgrid
diffusivity $\nu_t / Sc_t$ that `[les]` gives the resolved scalars, so that
tracers seeded with a scalar spread as it does. Over a time $t$ from
$\mathbf{u}' = 0$, the variance of a tracer's displacement per component is

$$
\begin{equation}
\langle x'^2 \rangle = \sigma^2 T^2 \left( \frac{2t}{T} - 3 + 4 e^{-t/T} - e^{-2t/T} \right),
\label{eq:subgrid-variance}
\end{equation}
$$

ballistic, $\frac{2}{3} \sigma^2 t^3 / T$, for $t \ll T$, and diffusive,
$2 (\nu_t / Sc_t) t$, for $t \gg T$.

Over each step $h$, Mallard samples the new $\mathbf{u}'$ and the
displacement it adds jointly from their exact Gaussian distribution given
the step's start ([Gillespie 1996](../references.md#gillespie-1996)), with
$a = e^{-h/T}$:

$$
\begin{aligned}
u'_i(t + h) &= a\,u'_i + \sigma\sqrt{1 - a^2}\;z_i, \\
\delta x_i &= T (1 - a)\,u'_i + T \tanh\frac{h}{2T}\;\sigma\sqrt{1 - a^2}\;z_i + \sigma T \sqrt{r}\;z'_i, \\
r &= \frac{2h}{T} - 3 + 4a - a^2 - \frac{(1 - a)^3}{1 + a},
\end{aligned}
$$

$z_i$, $z'_i$ independent standard normal numbers ($r$ from its series
$\tau^3/6 - \tau^5/60 + 17\tau^7/10080$, $\tau = h/T$, below $\tau = 0.05$, where
the closed form cancels). The statistics of eq. $\eqref{eq:subgrid-variance}$
therefore hold whatever $h / T$, with $\nu_t$ and $\Delta$ of the tracer's
cell at the step's start. The integrator advances
$\mathbf{u}'$ and the position with these increments as constant rates
$\delta x_i / h$ and $(u'_i(t+h) - u'_i) / h$ over its stages, which every
Runge-Kutta method integrates exactly. The normal numbers are Box-Muller
transforms of the counter-based uniforms of the injectors
([Injection](#injection)), keyed by `seed`, the tracer's id and the count of
steps taken, which restart files carry, so they do not depend on the ranks,
the thread schedule or a restart.

The model is that of homogeneous turbulence: with $k$ varying in space it
lacks the drift of [Thomson (1987)](../references.md#thomson-1987)'s
well-mixed condition, so tracers gather slowly where $\nu_t$ is low. Inertial
particles, which see the subgrid velocity along their own paths, are not
covered.

### Solid particles

A solid particle has a velocity $\mathbf{v}$ of its own, set by the forces
on it. Of the Maxey-Riley equation for a small sphere in a nonuniform flow
([Maxey & Riley 1983](../references.md#maxey-riley-1983)), Mallard keeps the
drag, gravity, and buoyancy always, and adds the pressure-gradient,
added-mass, Saffman lift, Basset history, and thermophoretic forces on request (`forces`). Per unit particle
volume $V_p = \pi d^3 / 6$,

$$
\begin{equation}
\left(\rho_p + C_A \rho\right)\frac{\mathrm{d}\mathbf{v}}{\mathrm{d}t} =
\underbrace{\frac{18\,\mu f}{d^2}(\mathbf{u} - \mathbf{v})}_{\text{drag}}
+ \underbrace{\rho_p\,\mathbf{g}}_{\text{gravity}}
+ \underbrace{\mathbf{f}_b}_{\text{buoyancy}}
+ \underbrace{C_A\left(\rho\,\mathbf{g}_s - \nabla p\right)}_{\text{added mass}}
+ \underbrace{\mathbf{f}_L}_{\text{lift}}
+ \underbrace{\mathbf{f}_H}_{\text{history}}
+ \underbrace{\mathbf{f}_T}_{\text{thermophoresis}}, \qquad
\frac{\mathrm{d}\mathbf{x}_p}{\mathrm{d}t} = \mathbf{v},
\label{eq:momentum}
\end{equation}
$$

where $\rho$, $\mathbf{u}$, $p$ and $\mu$ are the gas state at the particle
(the viscosity at the gas temperature $T = p / (\rho R)$, from the viscosity
law of `[physics]`), $f = C_D Re_p / 24$ is the drag correction of the drag
law (the drag over Stokes drag), with the particle Reynolds number

$$
\begin{equation}
Re_p = \frac{\rho \lvert\mathbf{u} - \mathbf{v}\rvert d}{\mu},
\label{eq:reynolds}
\end{equation}
$$

$\mathbf{g}$ the particles' gravity (`[particles] gravity`, by default
`[source] gravity`), $\mathbf{g}_s$ the gravity of `[source]` that
accelerates the gas, $C_A = 1/2$ with `"added_mass"` and 0 without, and the
buoyancy $\mathbf{f}_b = -\nabla p$ with `"pressure_gradient"` and
$-\rho\,\mathbf{g}$ without. Dividing by the effective density
$\rho_p + C_A\rho$ gives the relaxation form that the code integrates
(`particles::Solid::response`, `src/particles/particle_forces.h`):

$$
\begin{equation}
\frac{\mathrm{d}\mathbf{v}}{\mathrm{d}t} = \frac{\mathbf{u}(\mathbf{x}_p, t) - \mathbf{v}}{\tau} + \mathbf{a},
\qquad
\tau = \frac{(\rho_p + C_A\rho)\, d^2}{18\,\mu f(Re_p, \dots)}, \qquad
\mathbf{a} = \frac{\rho_p\,\mathbf{g} + \mathbf{f}_b + C_A(\rho\,\mathbf{g}_s - \nabla p) + \mathbf{f}_L + \mathbf{f}_H + \mathbf{f}_T}{\rho_p + C_A\rho},
\label{eq:solid}
\end{equation}
$$

with the relaxation time $\tau$, which reduces to the Stokes relaxation time
$\tau_{St} = \rho_p d^2 / (18\mu)$ for Stokes drag without added mass, and
the acceleration $\mathbf{a}$ of the forces other than drag. Without the
optional forces, $\mathbf{a}$ is the reduced gravity
$\mathbf{g}' = \mathbf{g}(1 - \rho / \rho_p)$ (for $\mathbf{g} = \mathbf{g}_s$).
Every quantity in $\tau$ and $\mathbf{a}$ is evaluated at each stage, from
that stage's gas state at the particle and its own velocity, so $\tau$
changes as the particle speeds up or slows down and as it moves through gas
of another temperature or density.

The drag, gravity and buoyancy dominate for particles much denser than the
gas, $\rho_p / \rho \gg 1$ (solid particles and droplets in gas, where
$\rho_p / \rho \sim 10^3$): the pressure-gradient and added-mass forces
scale with $\rho / \rho_p$, and the lift with $(\rho / \rho_p)^{1/2}$ at
most. The forces are described below; the
[user guide](../guide/particles.md#solid-particles) says when to add them.

### Drag laws

The drag on a sphere moving at the slip velocity $\mathbf{u} - \mathbf{v}$
relative to the gas is

$$
\begin{equation}
\mathbf{F}_D = \tfrac12\,\rho\,C_D\,\frac{\pi d^2}{4}\,\lvert\mathbf{u} - \mathbf{v}\rvert\,(\mathbf{u} - \mathbf{v})
= 3\pi\mu d\,f\,(\mathbf{u} - \mathbf{v}), \qquad f = \frac{C_D Re_p}{24},
\label{eq:drag}
\end{equation}
$$

which is the drag term of eq. $\eqref{eq:momentum}$ times $V_p$. `[particles] drag`
chooses $C_D$:

- **`stokes`**: $f = 1$, $C_D = 24 / Re_p$, the drag of a sphere in creeping
    flow ([Stokes 1851](../references.md#stokes-1851)). It neglects the
    inertia of the gas around the sphere, compressibility and slip at the
    surface: valid for $Re_p \lesssim 0.1$, $M \ll 1$ and $Kn \lesssim 0.01$
    (definitions below). Against Schiller-Naumann its drag is 3% low at
    $Re_p = 0.1$, 5% at 0.2 and 13% at 1.
- **`schiller_naumann`** (default): the correlation of
    [Schiller & Naumann 1933](../references.md#schiller-naumann-1933),

    $$
    \begin{equation}
    f(Re_p) = \begin{cases} 1 + 0.15\,Re_p^{0.687}, & Re_p < 1000, \\ 0.44\,Re_p / 24, & Re_p \ge 1000, \end{cases}
    \label{eq:schiller-naumann}
    \end{equation}
    $$

    within about 5% of the standard drag curve of a sphere up to $Re_p = 800$
    ([Clift, Grace & Weber 1978](../references.md#clift-grace-weber-1978));
    above $Re_p = 1000$ the drag coefficient takes its Newton-regime
    value $C_D = 0.44$, up to the drag crisis near $Re_p = 2 \times 10^5$,
    which neither branch represents. The two branches meet within 0.4%. A
    function of $Re_p$ alone, it has no Mach or Knudsen number correction:
    valid for $M \lesssim 0.3$ and $Kn \lesssim 0.01$.

- **`singh`**: the correlation of
    [Singh et al. 2022](../references.md#singh-2022) (their Appendix C),
    for flow from continuum to free-molecular and from subsonic to
    hypersonic slip, in full below.

The [user guide](../guide/particles.md#drag-laws) tabulates where each law is
valid.

#### Singh et al.: Mach and Knudsen number corrections

Besides $Re_p$, the correlation reads the slip Mach number, the Knudsen
number (the gas's mean free path $\lambda$ over the diameter, from the
hard-sphere relation $\lambda = (\mu / \rho c)\sqrt{\pi\gamma / 2}$) and the
temperature ratio of the particle to the gas,

$$
\begin{equation}
M = \frac{\lvert\mathbf{u} - \mathbf{v}\rvert}{c}, \qquad
Kn = \frac{\lambda}{d} = \frac{\mu}{\rho c d}\sqrt{\frac{\pi\gamma}{2}} = \sqrt{\frac{\pi\gamma}{2}}\,\frac{M}{Re_p}, \qquad
\frac{T_p}{T},
\label{eq:singh-numbers}
\end{equation}
$$

with $c = \sqrt{\gamma p / \rho}$ the sound speed and $T_p / T = 1$ without
heat transfer. $Kn$ is computed from the gas state rather than as
$M / Re_p$, so it stays finite at zero slip. With $\omega = 0.74$ the
exponent of the viscosity's temperature dependence, it composes four
pieces:

1. **A normal shock** ahead of the sphere above Mach 1: the velocity, Mach
    number and temperature behind it,

    $$
    \begin{equation}
    \frac{U_s}{U} = \frac{2 + (\gamma - 1) M^2}{(\gamma + 1) M^2}, \quad
    M_s^2 = \frac{(\gamma - 1) M^2 + 2}{2\gamma M^2 - (\gamma - 1)}, \quad
    \frac{T_s}{T} = \frac{\left((\gamma - 1) M^2 + 2\right)\left(2\gamma M^2 - (\gamma - 1)\right)}{(\gamma + 1)^2 M^2},
    \label{eq:singh-shock}
    \end{equation}
    $$

    curved by $\alpha = 1 / (\alpha_0 M + 1 - \alpha_0)$, $\alpha_0 = 0.356$;
    below Mach 1, $U_s = U$, $M_s = M$, $T_s = T$ and $\alpha = 1$.

2. **The continuum drag**, Abraham's drag of a sphere
    ([Abraham 1970](../references.md#abraham-1970)) in the post-shock gas,
    with $\delta_0 = 9.4$ and $C_0 = 24 / \delta_0^2$, plus the pressure drag
    of the shock, which takes $C_D$ to $C_{D,\infty} = 0.9$ at hypersonic
    speed:

    $$
    \begin{equation}
    \begin{gathered}
    C_{D,c} = C_1 \left(1 - \alpha\,\frac{U_s}{U}\right) + C_0\,\Theta_s \left(1 + \frac{\delta_0}{\sqrt{\widetilde{Re}_s}}\right)^2, \qquad
    \Theta_s = \left(1 + \frac{\gamma - 1}{2} M_s^2\right)^{\gamma / (\gamma - 1)}, \\
    \frac{Re_p}{\widetilde{Re}_s} = \left(\alpha^2\,\frac{T_s}{T}\right)^{\omega}\Theta_s^{-q}, \quad
    q = \frac{\gamma + 1}{2\gamma} - \frac{(\gamma - 1)\,\omega}{\gamma}, \quad
    C_1 = \frac{C_{D,\infty} - C_0 \left(1 + \frac{(\gamma - 1)^2}{4\gamma}\right)^{\gamma / (\gamma - 1)}}{1 - \frac{\gamma - 1}{(\gamma + 1)\,\alpha_0 M}},
    \end{gathered}
    \label{eq:singh-continuum}
    \end{equation}
    $$

    with $C_1 = 0$ below Mach 1. $\Theta_s$ is the stagnation over static
    pressure of the post-shock gas, and $\widetilde{Re}_s$ the Reynolds
    number at its stagnation state. At low Mach number $C_{D,c}$ reduces to
    Abraham's $C_0(1 + \delta_0 / \sqrt{Re_p})^2$, which tends to Stokes
    drag, $24 / Re_p$, as $Re_p \to 0$.

3. **A rarefaction correction** of the continuum drag: the slip correction
    of Cunningham's form with the constants of
    [Davies 1945](../references.md#davies-1945) for $Kn = \lambda / d$,
    times a second correction in the rarefaction parameter $Wr$ (Singh et
    al.'s eqs. C3 to C5),

    $$
    \begin{equation}
    f_{Kn} = \frac{1}{\left(1 + Kn\left(A_1 + A_2\,e^{-A_3 / Kn}\right)\right)\left(1 + \alpha_h\,Wr\right)}, \qquad
    Wr = Kn\,M^{2\omega - 1}\sqrt{\frac{2}{\pi\gamma}}\left(1 + \frac{T_p}{T_s}\right)^{\omega},
    \label{eq:singh-slip}
    \end{equation}
    $$

    with $A_1 = 2.514$, $A_2 = 0.8$, $A_3 = 0.55$ and $\alpha_h = 1.27$.

4. **The free-molecular drag** of a sphere with diffuse reflection at the
    temperature $T_p$, in the speed ratio $s = M\sqrt{\gamma / 2}$,

    $$
    \begin{equation}
    C_{D,fm} = \frac{(1 + 2s^2)\,e^{-s^2}}{\sqrt{\pi}\,s^3} + \frac{(4s^4 + 4s^2 - 1)\operatorname{erf}(s)}{2 s^4}
    + \frac{2\sqrt{\pi}}{3 s}\sqrt{\frac{T_p}{T}},
    \label{eq:singh-free-molecular}
    \end{equation}
    $$

    whose first two terms cancel catastrophically at small $s$; below
    $s = 0.3$ their sum is evaluated by its Taylor series to $s^8$.

The drag bridges the continuum and free-molecular limits:

$$
\begin{equation}
C_D = \frac{C_{D,c}\,f_{Kn} + C_{D,fm}\,B}{1 + B}, \qquad
B = Br^{\eta}, \qquad
Br = Kn\sqrt{\frac{2}{\pi\gamma}}\left(1 + \frac{T_p}{T_s}\right)^{\omega}\left(M^{2\omega - 1} + 1\right), \qquad \eta = 1.8.
\label{eq:singh}
\end{equation}
$$

It reduces to Stokes drag in creeping continuum flow ($Re_p, M, Kn \to 0$)
and to the free-molecular drag as $Kn \to \infty$. Fitted to experiments and
DSMC from $M = 0.1$ to 10 and creeping flow to $Re_p \approx 10^4$, its
relative L2 error against the data is 7.6%, largest in the transition regime
$0.1 \lesssim Kn \lesssim 10$. It neglects real-gas effects behind strong
shocks (above Mach 5 the gas is taken calorically perfect), boundary-layer
turbulence and the drag crisis. The code evaluates $C_D Re_p / 24$ directly
(`particles::singh_drag_factor`), so that $f$ is finite at zero slip.

![Drag coefficient of a sphere against its Reynolds number: Stokes drag, the Schiller-Naumann correlation and Singh et al.'s at slip Mach numbers 0.0001, 0.5 and 2 in air](../images/theory/particle_drag-light.svg#gh-light-mode-only)
![Drag coefficient of a sphere against its Reynolds number: Stokes drag, the Schiller-Naumann correlation and Singh et al.'s at slip Mach numbers 0.0001, 0.5 and 2 in air](../images/theory/particle_drag-dark.svg#gh-dark-mode-only)

*Singh et al.'s drag at a fixed slip Mach number in air ($\gamma = 1.4$): its
Knudsen number grows as $M / Re_p$, so at low $Re_p$ rarefaction lowers the
drag below Stokes', and above Mach 1 the shock raises it.*

#### Drag among neighbors

The laws above are those of an isolated sphere. In a suspension at the
particle volume fraction $\phi$ the neighbors confine the gas around each
sphere, and the drag at the same slip grows severalfold: about 3 to 5 times
at $\phi = 0.2$ and moderate $Re_p$. Three laws give it from $\phi$, the
deposited `PARTICLE_VOLUME_FRACTION` of the particle's cell, of the stage
([Deposition](#deposition)); a deposit above random close packing (nothing
keeps particles apart) is read as $\phi = 0.64$. Each is written as $f$ in
eq. $\eqref{eq:drag}$, the drag over Stokes drag at the slip $\mathbf{u} -
\mathbf{v}$ between the gas's own (intrinsic) velocity and the particle's,
with $Re_p$ at that slip; the correlations are published on other bases,
converted below. Each is the drag alone: the force of the mean pressure
gradient on the sphere's volume is the `"pressure_gradient"` force, which
dense suspensions should include (`volume_filtered` implies it).

- **`tenneti`**: the correlation of
    [Tenneti, Garg & Subramaniam 2011](../references.md#tenneti-garg-subramaniam-2011),
    Eq. 43, fitted to particle-resolved simulations of random fixed arrays,

    $$
    \begin{equation}
    F = \frac{F_{isol}(Re_m)}{(1 - \phi)^3} + \frac{5.81\,\phi}{(1 - \phi)^3} + \frac{0.48\,\phi^{1/3}}{(1 - \phi)^4}
    + \phi^3 Re_m\left(0.95 + \frac{0.61\,\phi^3}{(1 - \phi)^2}\right),
    \qquad Re_m = (1 - \phi)\,Re_p,
    \label{eq:tenneti}
    \end{equation}
    $$

    with $F_{isol}$ Schiller-Naumann's eq. $\eqref{eq:schiller-naumann}$. $F$
    is the mean force on a sphere, the mean pressure gradient's included,
    over Stokes drag at the superficial slip $(1 - \phi)\lvert\mathbf{u} -
    \mathbf{v}\rvert$ (their Eqs. 33 and 35). In steady flow the mean
    pressure gradient balances the drag of the spheres over the gas's
    fraction of the volume, $-\nabla p = n F_D / (1 - \phi)$, so its force on
    the sphere's volume is $\phi / (1 - \phi)$ of the drag and the drag is
    $(1 - \phi)$ of the total: $f = (1 - \phi)^2 F$. It is
    Schiller-Naumann's at $\phi = 0$. Fitted for $0.1 \le \phi \le 0.5$ and
    $0.01 \le Re_m \le 300$, with an average deviation of 2.5%.

- **`gidaspow`**: [Gidaspow 1994](../references.md#gidaspow-1994)'s
    combination of [Ergun 1952](../references.md#ergun-1952) in dense beds
    and [Wen & Yu 1966](../references.md#wen-yu-1966) above a gas fraction of
    0.8. Its interphase exchange coefficient $\beta$ multiplies the slip of
    the particles' volume fraction $\phi$, so $f = \beta d^2 / (18 \mu \phi)$:

    $$
    \begin{equation}
    f = \begin{cases}
    \dfrac{150}{18}\,\dfrac{\phi}{1 - \phi} + \dfrac{1.75}{18}\,Re_p, & 1 - \phi < 0.8, \\[1ex]
    f_{SN}\big((1 - \phi) Re_p\big)\,(1 - \phi)^{-2.65}, & 1 - \phi \ge 0.8,
    \end{cases}
    \label{eq:gidaspow}
    \end{equation}
    $$

    $f_{SN}$ eq. $\eqref{eq:schiller-naumann}$. Ergun's branch gives
    Ergun's pressure drop through a fixed bed exactly; Wen and Yu's is
    Schiller-Naumann's at $\phi = 0$. The two branches do not meet at
    $1 - \phi = 0.8$, as published: the drag jumps there.

- **`khalloufi_capecelatro`**: the compressible law of
    [Khalloufi & Capecelatro 2023](../references.md#khalloufi-capecelatro-2023),
    fitted to particle-resolved simulations of compressible flow through
    random arrays from $M = 0.1$ to 1.2 and $\phi = 0.02$ to 0.4 at
    $Re_m = 300$: Singh et al.'s drag times the factor
    $(1 + 2\phi) / (1 - \phi)^2$ of
    [Sangani, Zhang & Prosperetti 1991](../references.md#sangani-zhang-prosperetti-1991),
    on the drag over Stokes drag at the superficial slip, at the effective
    Mach number at which neighbors bring the critical Mach number down,

    $$
    \begin{equation}
    f = \frac{1 + 2\phi}{1 - \phi}\,f_{S}(Re_p, M^*, Kn, T_p / T), \qquad
    M^* = M\left(1 + 0.33\left(1 - e^{-34\phi}\right)\right),
    \label{eq:khalloufi-capecelatro}
    \end{equation}
    $$

    $f_S$ Singh et al.'s eq. $\eqref{eq:singh}$ ($C_D Re_p / 24$). They used
    its continuum part; here the rarefaction terms are kept, at the gas's
    own $Kn$, so that $\phi = 0$ is `"singh"` exactly. At $\phi = 0.4$,
    $M = 0.1$ and $Re_m = 300$ it gives 57.7 times the superficial Stokes
    drag against about 60 in their simulations. It is the law for
    shock-driven dense suspensions.

All three meet their isolated-sphere law at $\phi = 0$ bit for bit, so a
particle that leaves the suspension has the dilute drag.


### Gravity, buoyancy and the pressure-gradient force

Gravity acts on the particle's mass, $\rho_p\,\mathbf{g}$ per volume. The gas
pushes on its surface with the pressure of the undisturbed flow, a force
$-\nabla p$ per volume ([Maxey & Riley 1983](../references.md#maxey-riley-1983)),
which in gas at rest under gravity is the buoyancy $-\rho\,\mathbf{g}$:

- by default the buoyancy is $-\rho\,\mathbf{g}$, exact in hydrostatic gas
  and wherever the gas's own acceleration is small against $\mathbf{g}$;
- with `"pressure_gradient"` it is $-\nabla p$, which also carries the
  force of the gas's acceleration on the volume the particle displaces
  (the gas around it accelerates under $-\nabla p$, and pulls the particle
  along): it matters for particles not much denser than the gas, and in
  strong pressure gradients (shocks, nozzles, vortex cores), where it
  adds $(\rho/\rho_p)\,\mathrm{D}\mathbf{u}/\mathrm{D}t$ to the
  acceleration.

$\nabla p$ is the gradient at the particle of the polynomial its gas is read
from ([numerics](../numerics/particles.md#gradients-for-the-forces)).

### Added mass

A particle that accelerates relative to the gas also accelerates the gas
around it. For a sphere in inviscid flow the reaction is the added mass,
half the mass of gas it displaces, times the relative acceleration
([Maxey & Riley 1983](../references.md#maxey-riley-1983); $C_A = 1/2$ holds
in unsteady nonuniform rotational flow too,
[Auton, Hunt & Prud'homme 1988](../references.md#auton-1988)):

$$
\begin{equation}
\mathbf{f}_A = C_A\,\rho\left(\frac{\mathrm{D}\mathbf{u}}{\mathrm{D}t} - \frac{\mathrm{d}\mathbf{v}}{\mathrm{d}t}\right), \qquad
\rho\,\frac{\mathrm{D}\mathbf{u}}{\mathrm{D}t} \approx \rho\,\mathbf{g}_s - \nabla p,
\label{eq:added-mass}
\end{equation}
$$

with the gas's acceleration taken from its inviscid momentum equation (the
viscous stress and the other sources of `[source]` left out). The term in
$\mathrm{d}\mathbf{v}/\mathrm{d}t$ moves to the left of
eq. $\eqref{eq:momentum}$, which gives the effective density
$\rho_p + \rho / 2$ in $\tau$ and $\mathbf{a}$. It matters for
$\rho_p / \rho$ of order 1 (bubbles, light particles), and changes the
response of heavy particles by $\rho / (2\rho_p)$.

### Saffman lift

A sphere moving relative to a gas in shear feels a lift across the slip.
`"saffman_lift"` adds the lift of
[Saffman 1965](../references.md#saffman-1965) with the coefficient of its
corrigendum ([Saffman 1968](../references.md#saffman-1968)), in the
vector form of [Crowe et al. 2011](../references.md#crowe-2011):

$$
\begin{equation}
\mathbf{F}_L = 1.615\, d^2 \sqrt{\frac{\rho\,\mu}{\lvert\boldsymbol{\omega}\rvert}}\,(\mathbf{u} - \mathbf{v})\times\boldsymbol{\omega}, \qquad
\mathbf{f}_L = \frac{\mathbf{F}_L}{V_p}, \qquad
\boldsymbol{\omega} = \nabla\times\mathbf{u},
\label{eq:saffman}
\end{equation}
$$

with the vorticity from the velocity gradient at the particle (in 2D,
$\boldsymbol{\omega} = \omega_z\,\mathbf{e}_z$), and no lift where
$\boldsymbol{\omega} = 0$. Saffman's analysis assumes
$Re_p \ll Re_G^{1/2} \ll 1$, with the shear Reynolds number
$Re_G = \rho\,\lvert\boldsymbol{\omega}\rvert\,d^2 / \mu$: a small particle
in a strong shear, far from walls. Outside that range it overestimates the
lift, which decays as $Re_p$ grows past $Re_G^{1/2}$
([Crowe et al. 2011](../references.md#crowe-2011)). The lift
scales as $(\rho/\rho_p)^{1/2}$ relative to the drag at fixed $Re_G$, so it
matters for particles near walls in boundary layers and in strong shear
layers.

### Basset history force

When the slip $\mathbf{w} = \mathbf{u} - \mathbf{v}$ changes, the vorticity
it sheds diffuses away from the sphere over the viscous time $d^2 / \nu$,
and the drag lags behind its quasi-steady value. In creeping flow this
memory is the force of
[Boussinesq 1885](../references.md#boussinesq-1885) and
[Basset 1888](../references.md#basset-1888), the last term of the
Maxey-Riley equation
([Maxey & Riley 1983](../references.md#maxey-riley-1983)):

$$
\begin{equation}
\mathbf{f}_H = \frac{9}{d}\sqrt{\frac{\rho\,\mu}{\pi}}\;\mathbf{I}(t), \qquad
\mathbf{I}(t) = \int_{t_0^-}^{t} \frac{\mathrm{d}\mathbf{w}(s)}{\sqrt{t - s}},
\label{eq:basset}
\end{equation}
$$

per particle volume ($\tfrac{3}{2} d^2 \sqrt{\pi\rho\mu}$ times
$\mathbf{I}$ per particle), with $\mathrm{d}\mathbf{w}/\mathrm{d}s$ taken
along the particle's path, $\rho$ and $\mu$ of the gas at the particle, and
the history starting at the particle's first step $t_0$. A particle seeded
with a `velocity` other than the gas's starts impulsively: its slip jumps from
0 at $t_0$, and $\mathbf{I}$ holds $\mathbf{w}(t_0) / \sqrt{t - t_0}$.
`"basset_history"` adds it. Relative to the drag it scales as
$(\rho / \rho_p)^{1/2} (\tau / T)^{1/2}$ for a slip that changes over a time
$T$: it matters for $\rho_p / \rho$ of order 1 and in rapid accelerations
(shocks, impulsive starts), and changes the settling of heavy particles in
gas by a few percent at most
([Crowe et al. 2011](../references.md#crowe-2011)). The kernel
$1 / \sqrt{t - s}$ is that of creeping flow, $Re_p \ll 1$; at finite $Re_p$
the memory decays faster at long times
([Mei & Adrian 1992](../references.md#mei-adrian-1992)), so the force is an
upper bound there, as for the Stokes drag it accompanies.

The kernel is a sum of exponentials,
$1 / \sqrt{t} \approx \sum_k a_k e^{-\lambda_k t}$, the trapezoidal rule on
$1/\sqrt{t} = \pi^{-1/2} \int e^{s/2} \exp(-e^s t)\,\mathrm{d}s$
([Beylkin & Monzón 2010](../references.md#beylkin-monzon-2010)): 29 rates,
two per decade, within $7.3 \times 10^{-4}$ of $1/\sqrt{t}$ from
$10^{-6}\,t_{ref}$ to $10^{3}\,t_{ref}$, with $t_{ref}$ the particle's
Stokes relaxation time at its first step. Then
$\mathbf{I} = \sum_k a_k \mathbf{z}_k$ with
$\mathbf{z}_k = \int e^{-\lambda_k (t - s)}\,\mathrm{d}\mathbf{w}(s)$,
which each particle carries in place of its whole path: the cost and memory
per particle are bounded, and restarts and migration carry the history. The
memory older than $10^{3}\,t_{ref}$ fades, and the last $10^{-6}\,t_{ref}$
is missed, an error of about $10^{-3}\,\lvert\mathbf{I}\rvert$. How the
$\mathbf{z}_k$ advance in time:
[numerics](../numerics/particles.md#integration-in-time).
### Thermophoresis

Gas molecules arriving from the hotter side carry more momentum than those
from the colder side, which pushes a particle down the temperature gradient.
`"thermophoresis"` adds the force of
[Talbot et al. 1980](../references.md#talbot-1980), which spans the
continuum and free-molecular limits:

$$
\begin{equation}
\mathbf{F}_T = -6\pi d\,\mu\nu\,
\frac{C_s\,(K + C_t\,Kn)}{(1 + 3 C_m Kn)(1 + 2K + 2 C_t Kn)}\,\frac{\nabla T}{T}, \qquad
\mathbf{f}_T = \frac{\mathbf{F}_T}{V_p},
\label{eq:thermophoresis}
\end{equation}
$$

with $\nu = \mu / \rho$, the conductivity ratio $K = k / k_p$ of the gas
($k = \mu c_p / Pr$) and the particle (`conductivity`), the Knudsen number
$Kn = 2\lambda / d$ of the mean free path
$\lambda = \nu \sqrt{\pi / (2 R T)}$, $C_s = 1.17$, $C_t = 2.18$ and
$C_m = 1.14$. The gradient $\nabla T / T = \nabla p / p - \nabla\rho / \rho$
comes from the gradients of $p$ and $\rho$ at the particle, those of the polynomial
its gas is read from. Against
Stokes drag the force gives the thermophoretic velocity
$-2 C_s \nu (K + C_t Kn) / ((1 + 3 C_m Kn)(1 + 2K + 2 C_t Kn))\,\nabla T / T$;
against the free-molecular drag of `"singh"` it tends to
$-0.553\,\nu\nabla T / T$ at large $Kn$, within 3% of Waldmann's kinetic-theory
$-0.538\,\nu\nabla T / T$ for diffuse reflection. Use `"singh"` drag with it
for particles near the mean free path, where the slip of the gas at the
surface matters to both. The thermophoretic velocity depends little on the
diameter, while the settling velocity grows as $d^2$: thermophoresis
matters for small particles in strong temperature gradients, such as soot
and dust near cooled or heated walls.

### Forces left out

- The **compressible unsteady force** of a shock passing a particle, which
  dominates its first few acoustic times $d / c$, and the history force at
  finite $Re_p$ ([#1462](https://github.com/MatthewBonanni/mallard/issues/1462)).
- The **Magnus lift** of a rotating sphere: particles have no rotation.
- **Brownian motion** and electrostatic forces, which matter for sub-micron
  particles.
- **Collisions** between particles and the forces of other particles' wakes
  (dense suspensions).

### Stokes number and terminal velocity

The ratio of $\tau$ to a time scale $\tau_f$ of the flow is the **Stokes
number** $St = \tau / \tau_f$. For $St \ll 1$ the particle follows the gas
(a tracer, up to the settling velocity); for $St \gg 1$ it moves almost
ballistically, the gas changing its velocity only over many $\tau_f$; near
$St = 1$ it lags the gas by about its own relaxation and is flung out of
vortices into the strain between them (preferential concentration,
[Squires & Eaton 1991](../references.md#squires-eaton-1991)). For
$\tau \ll \tau_f$ the particle's velocity is the expansion
([Maxey 1987](../references.md#maxey-1987),
[Ferry & Balachandar 2001](../references.md#ferry-balachandar-2001))

$$
\begin{equation}
\mathbf{v} = \mathbf{u} + \tau\left(\mathbf{a} - \frac{\mathrm{D}\mathbf{u}}{\mathrm{D}t}\right) + O(\tau^2),
\label{eq:equilibrium}
\end{equation}
$$

the gas velocity plus a settling drift and a lag behind the gas's
acceleration.

In gas at rest a particle reaches the **terminal velocity**
$\mathbf{v}_t = \tau \mathbf{g}'$, where drag balances gravity; with Stokes
drag

$$
\begin{equation}
\mathbf{v}_t = \tau_{St}\,\mathbf{g}' = \frac{(\rho_p - \rho) d^2}{18 \mu}\,\mathbf{g},
\label{eq:terminal-stokes}
\end{equation}
$$

and with a drag law $f(Re_p)$ the root of
$\lvert\mathbf{v}_t\rvert f(\rho \lvert\mathbf{v}_t\rvert d / \mu) = \tau_{St} \lvert\mathbf{g}'\rvert$.
From rest, with Stokes drag, $\mathbf{v}(t) = \mathbf{v}_t (1 - e^{-t/\tau})$.

## Heat transfer

With `specific_heat` $c_p$ (the particle material's specific heat) a solid
particle carries a temperature $T_p$, uniform within it (Biot number small,
above), which exchanges heat with the gas by convection at its surface:

$$
\begin{equation}
\rho_p\,c_p\,\frac{\pi d^3}{6}\,\frac{\mathrm{d}T_p}{\mathrm{d}t} = \pi d\,k\,Nu\,(T - T_p)
\quad\Longleftrightarrow\quad
\frac{\mathrm{d}T_p}{\mathrm{d}t} = \frac{T - T_p}{\tau_T}, \qquad
\tau_T = \frac{\rho_p\,c_p\,d^2}{6\,k\,Nu},
\label{eq:heat}
\end{equation}
$$

with $T$ the gas temperature at the particle, $k = \mu c_{p,g} / Pr$ the gas
conductivity at that temperature (the gas's own $c_{p,g}$ and $Pr$ of
`[physics]`), and the Nusselt number of
[Ranz & Marshall 1952](../references.md#ranz-marshall-1952),

$$
\begin{equation}
Nu = 2 + 0.6\,Re_p^{1/2}\,Pr^{1/3},
\label{eq:ranz-marshall}
\end{equation}
$$

from the same $Re_p$ as the drag. $Nu = 2$ is conduction into gas at rest
around a sphere; the second term is the convection of the boundary layer of
a sphere in laminar flow, measured on evaporating drops for $Re_p$ up to
about 200. The ratio of the thermal to the momentum relaxation time is, for
Stokes drag without added mass, $\tau_T / \tau = 3\,(c_p / c_{p,g})\,Pr / Nu$.

Among neighbors (`nusselt = "gunn"`) the Nusselt number is that of
[Gunn 1978](../references.md#gunn-1978) for fixed and fluidized beds, at the
gas fraction $\epsilon = 1 - \phi$ deposited around the particle (as for the
drag, [Drag among neighbors](#drag-among-neighbors)),

$$
\begin{equation}
Nu = \left(7 - 10\epsilon + 5\epsilon^2\right)\left(1 + 0.7\,Re_m^{0.2}\,Pr^{1/3}\right)
+ \left(1.33 - 2.4\epsilon + 1.2\epsilon^2\right)Re_m^{0.7}\,Pr^{1/3},
\qquad Re_m = \epsilon\,Re_p,
\label{eq:gunn}
\end{equation}
$$

for $0.35 \le \epsilon \le 1$ and $Re_m \le 10^5$, $Re_m$ at the superficial
slip. At rest it gives $7 - 10\epsilon + 5\epsilon^2$, 2 for a single sphere
and 2.8 at $\phi = 0.4$; at $\phi = 0$ it is Gunn's own single sphere,
$2 + 1.4\,Re_p^{0.2} Pr^{1/3} + 0.13\,Re_p^{0.7} Pr^{1/3}$, which is not
Ranz and Marshall's: from $Re_p = 10$ to 100 it is 24% to 10% above it.

The temperature is a state of the particle only: it enters the drag through
$T_p / T$ of Singh et al.'s law, and the gas temperature at the particle drives
it, but the particle's heat returns to the gas only with two-way coupling
([Two-way coupling](#two-way-coupling)).
Left out: radiation (the particle neither emits nor absorbs, also with the
optically thin radiation of the gas,
[Chemistry and radiation](chemistry_radiation.md)), the variation of the gas
properties across the boundary layer (all at the gas temperature, not a film
temperature), Mach and Knudsen number corrections to $Nu$, and phase change.
Particles start at the gas temperature at their position unless
`temperature` gives theirs.

## The gas at a particle

The gas state $\mathbf{W} = [\rho, \mathbf{u}, p]$ at a particle comes from
the polynomial the reconstruction already builds in the particle's cell
(`Particles::evaluate_gas`, `src/particles/particles.cpp`), not from the cell
averages:

- with TENO of order $k$, the cell's central polynomial of degree $k - 1$
  ([Finite-volume discretization and reconstruction](finite_volume.md#reconstruction)),
  where TENO finds the cell smooth and the value at the particle is
  admissible ($\rho, p > 0$): an error $O(h^k)$;
- elsewhere (troubled cells, `FO` and `MUSCL`), the cell's linear
  least-squares fit $\overline{\mathbf{W}}_i + \nabla\mathbf{W}_i \cdot (\mathbf{x} - \mathbf{x}_i)$,
  with the gradient of the viscous fluxes, or the cell average where the
  linear value is not admissible: an error $O(h^2)$.

The derived values the particle reads (the temperature, the viscosity, the
sound speed, the particle expressions of the quantities) are computed from
this $\mathbf{W}$; the gradients the pressure-gradient, added-mass and lift
forces read are those of the same polynomial at the particle, an error
$O(h^{k-1})$ with TENO and $O(h)$ with the linear fit. Every stage of a step
evaluates the polynomial of the cell that held the particle at the start of
the step, so that the right-hand side is one smooth function of the position
within the step:
[numerics](../numerics/particles.md#the-gas-at-a-particle).

## Integration in time

The particles are a block of the integrator's state, next to the cell
averages and the species: per particle its position, its velocity and
temperature (solid particles) and its integrated quantities. Every
Runge-Kutta method of
[Time integration](time_integration.md#runge-kutta-methods) advances the
block with its own stages and weights, at the stage times of the flow,
evaluating eqs. $\eqref{eq:tracer}$, $\eqref{eq:solid}$ and
$\eqref{eq:heat}$ with each stage's gas, position, velocity and
temperature. The trajectories therefore converge at the integrator's order
in time and at the reconstruction's order in space, as the flow does; a
rejected step of the error-controlled integrator restores the particles with
the flow.

A relaxation faster than the step, $\Delta t / \tau > 1$ (or
$\Delta t / \tau_T > 1$), which an explicit method would integrate unstably
above $\Delta t / \tau \approx 2$ to 2.8, is integrated exponentially
instead, exactly for a gas velocity and acceleration linear in time over the
step. The flow's step never depends on the particles. The scheme, its error
and the measured orders:
[numerics](../numerics/particles.md#integration-in-time).

## Walls and other boundaries

A particle that reaches a boundary face does what the face's boundary
condition sets:

- **interior and partition faces**: the particle crosses; on several ranks it
  moves to the rank owning its new cell;
- **periodic faces**: the particle crosses into the neighbor's frame, its
  position (and velocity) translated or rotated with the periodic map;
- **inlets, outlets and far field**: the particle leaves the domain and is
  removed;
- **walls and symmetry planes**: the particle is reflected, or removed as
  deposited where `[[particles.walls]]` sets `interaction = "stick"`.

A solid particle moving into a reflecting wall of unit outward normal
$\mathbf{n}$, with normal velocity $v_n = \mathbf{v}\cdot\mathbf{n} > 0$,
leaves it with

$$
\begin{equation}
\mathbf{v}' = e_t\,(\mathbf{v} - v_n \mathbf{n}) - e_n\,v_n\,\mathbf{n},
\label{eq:reflect-velocity}
\end{equation}
$$

with the normal and tangential restitution coefficients $e_n$
(`restitution`) and $e_t$ (`tangential_restitution`) of the wall, each in
$[0, 1]$ and 1 by default (an elastic, frictionless bounce). This is the
hard-sphere bounce without rotation: $e_n$ is the ratio of the normal speeds
after and before, which for solid particles on solid walls falls from near 1
at low impact speeds as plastic deformation sets in, and $e_t < 1$ stands for
friction without modeling the particle's spin
([Crowe et al. 2011](../references.md#crowe-2011)). Symmetry planes reflect
with the coefficients of the wall entries that name them (1 otherwise), and
tracers, which follow the gas, are only mirrored in the face plane. A
particle a depth $\delta$ past a reflecting face at the end of a step is
moved back in by

$$
\begin{equation}
\mathbf{x}_p' = \mathbf{x}_p - (1 + e_n)\,\delta\,\mathbf{n},
\label{eq:reflect-position}
\end{equation}
$$

where it would be had it bounced at the wall with constant velocity. Solid
particles whose relaxation is slower than the step instead bounce at the
time within the step at which they reached the wall
([numerics](../numerics/particles.md#bounces-within-a-step)).

A sticking wall removes a particle that reaches it, counted as deposited,
which models capture by a wet, sticky or filtering surface. No splashing,
erosion or particle-wall adhesion model is implemented. A particle can bounce
off up to 8 faces in one step (corners); one that does not settle in a cell
within 64 cells of its walk, or reaches the outer edge of a rank's halo, is
counted as lost.

## Quantities along the path

A per-particle integral $I = \int_0^t \phi\,\mathrm{d}t'$ of an expression
$\phi$ of the gas and the particle is part of the integrated block, with
$\mathrm{d}I/\mathrm{d}t = \phi$ evaluated at each stage; a winding about an
axis $\mathbf{a}$ through a point $\mathbf{x}_0$ is the integral of the
particle's angular velocity about it,

$$
\begin{equation}
\frac{\mathrm{d}N}{\mathrm{d}t} = \frac{\mathbf{a}\cdot(\mathbf{r}\times\dot{\mathbf{x}}_p)}{2\pi\,\lvert\mathbf{r}_\perp\rvert^2},
\qquad \mathbf{r} = \mathbf{x}_p - \mathbf{x}_0,
\label{eq:winding}
\end{equation}
$$

with $\mathbf{r}_\perp$ the part of $\mathbf{r}$ normal to $\mathbf{a}$, so the
turns are unwrapped by construction. Both converge at the integrator's order.

**Crossings** (`[[particles.crossings]]`) are located within the step on the
particle's straight path from its position $\mathbf{x}_0$ at the step's start
to its end position $\mathbf{x}_1$ before relocation, which is continuous
across periodic faces (`Particles::detect_crossings`,
`src/particles/particle_crossings.cpp`). A surface is the zero of a region's
signed distance $\phi$; a particle with $\phi(\mathbf{x}_0)$ and
$\phi(\mathbf{x}_1)$ of opposite signs crosses it at the fraction $\alpha$ of
the step where

$$
\begin{equation}
\phi\left(\mathbf{x}_0 + \alpha\,(\mathbf{x}_1 - \mathbf{x}_0)\right) = 0,
\label{eq:crossing}
\end{equation}
$$

found by the Illinois variant of regula falsi in at most 12 iterations (to
$10^{-15}$ of the step), and is recorded at time $t_n + \alpha\,\Delta t$ if the
point lies on the surface's piece (inside or outside each clipping region),
with the direction of the sign change. A particle removed at a recorded
boundary zone is recorded where its path meets the face's plane,
$\alpha = \delta_0 / (\delta_0 - \delta_1)$ from its signed distances to the
plane at the two ends; after a periodic face or a bounce within the step, at
the point of the plane nearest its end position, $\alpha = 1$. The straight
path is the chord of the trajectory over the step: a particle accelerating at
$\mathbf{a}$ strays from it by up to $\lvert\mathbf{a}\rvert\Delta t^2 / 8$, so
the crossing point and time are second order in the step, and a path that
crosses a surface twice within a step (a grazing pass) is not recorded.

Extrema and first times sample the accepted state at the start of every step
([Per-particle quantities](../guide/particles.md#per-particle-quantities)).

## Two-way coupling

With `coupling = "two-way"` the solid particles act on the gas
(`src/particles/particle_coupling.cpp`, `Solid::exchange` in
`src/particles/particle_forces.h`). The suspension is still dilute: the
gas equations keep their form, without the volume the particles take from the
gas or collisions between particles, and gain per-volume sources
$\mathbf{S} = [0, \mathbf{S}_{\rho\mathbf{u}}, S_{\rho E}]$ in momentum and
total energy, with no mass source. This regime of two-way coupling spans
particle volume fractions from about $10^{-6}$ to $10^{-3}$
([Elghobashi 1994](../references.md#elghobashi-1994)); above it collisions
matter, which `coupling = "four-way"` adds
([Collisions](#collisions-the-granular-stress)), and so does the
volume the particles take from the gas, which `volume_filtered` adds
([Volume-filtered gas](#volume-filtered-gas)).

### Source terms

A computational particle, a *parcel*, stands for $w$ identical physical
particles (`weight`; in 2D, particles per unit depth). Each gives the gas the
opposite of its own change of momentum and energy, less the part gravity on
the particle accounts for:

$$
\begin{equation}
\mathbf{S}_{\rho\mathbf{u}} = -\frac{1}{V}\sum_{p} w\,m_p\left(\frac{\mathrm{d}\mathbf{v}_p}{\mathrm{d}t} - \mathbf{g}\right), \qquad
S_{\rho E} = -\frac{1}{V}\sum_{p} w\,m_p\left(\frac{\mathrm{d}e_p}{\mathrm{d}t} - \mathbf{g}\cdot\mathbf{v}_p\right), \qquad
e_p = c_p T_p + \tfrac12\lvert\mathbf{v}_p\rvert^2,
\label{eq:coupling-sources}
\end{equation}
$$

with $m_p = \rho_p \pi d^3 / 6$, $V$ the volume the source is deposited over
(below), $\mathbf{g}$ the particles' gravity and, without heat transfer,
$e_p = \tfrac12\lvert\mathbf{v}_p\rvert^2$. Gravity on the particles is the
earth's force, not the gas's, so it does not act back. Everything else does,
as the reaction to the forces of eq. $\eqref{eq:solid}$: the drag, which for
drag alone gives the familiar
$\mathbf{S}_{\rho\mathbf{u}} = \frac{1}{V}\sum_p w\,m_p(\mathbf{v}_p - \mathbf{u})/\tau$,
the buoyancy or pressure-gradient force, the added mass and the lift. The
energy source is the heat the particles take from the gas,
$w\,\pi d\,k\,Nu\,(T_p - T)$ per particle, plus the work of those forces on
the particle, $-w\,m_p(\mathrm{d}\mathbf{v}_p/\mathrm{d}t - \mathbf{g})\cdot\mathbf{v}_p$.

### Conservation

The sources are computed from the very stage rates the integrator advances
the particles with, explicit or exponential, and every Runge-Kutta method
updates the gas and the particles by the same linear combination of stage
rates. Whatever the gas loses, the particles therefore gain, to round-off, at
every stage and step (rejected steps included), however stiff the particles:
the total momentum and energy of gas and particles change only by gravity's
force and work on the particles.

That holds for the energy only if the particle's energy is itself an
integrated value: its kinetic energy $\tfrac12\lvert\mathbf{v}\rvert^2$ is
quadratic in the integrated velocity, and no linear combination of stages
reproduces it exactly. With heat transfer, two-way coupled particles
therefore integrate $e_p$ in place of $T_p$, with the rate
$c_p\,\mathrm{d}T_p/\mathrm{d}t + \mathbf{v}\cdot\mathrm{d}\mathbf{v}/\mathrm{d}t$,
and read $T_p = (e_p - \tfrac12\lvert\mathbf{v}\rvert^2) / c_p$: the
truncation error of the kinetic energy shows in $T_p$, where it is of order
$(\delta v)^2 / c_p$, rather than in the total. Without heat transfer the
kinetic energy is conserved to the integrator's order. Restart files carry
$e_p$ (`PARTICLE_E`) beside $T_p$, so restarts continue bit for bit.

### Deposition

The sources of the particles in a stage are summed into the cells holding
them at the step's start and, with `deposition_width` $\sigma > 0$, spread
over a Gaussian of standard deviation $\sigma$
(`particles::Deposition`):

1. **Exact sums per cell.** Each cell sums its particles' sources exactly,
    in integer limbs (`exact_sums.h`), and rounds each sum once to the
    nearest double: the result does not depend on the order of the slots,
    which differs between rank counts and migrations. The start cell is
    always owned, so no deposit lands in a halo.
2. **First and second moments** (with a width). Spreading from the cell
    centers would place every particle at its cell's center, an error of half
    a cell in the kernel's center. The cells also sum each source's first and
    second moments about their centers, $\mathbf{m}_c = \sum_p q_p(\mathbf{x}_p - \mathbf{x}_c)$
    and $\mathbf{M}_c = \sum_p q_p(\mathbf{x}_p - \mathbf{x}_c)(\mathbf{x}_p - \mathbf{x}_c)^T$,
    and correct each sum by the next two terms of the Taylor series of a point
    source about the cell center,
    $q\,\delta(\mathbf{x} - \mathbf{x}_c - \mathbf{d}) \approx q\,\delta - \nabla\cdot(q\mathbf{d}\,\delta) + \tfrac12\nabla\nabla : (q\mathbf{d}\mathbf{d}^T\delta)$,
    with the moment densities $\boldsymbol{\mu} = \mathbf{m} / V$ and
    $\boldsymbol{\Pi} = \mathbf{M} / V$ and one face-averaged divergence in
    flux form, applied once to $\boldsymbol{\Pi}$ and once to the corrected
    first moments,

    $$
    \begin{equation}
    \tilde{\boldsymbol{\mu}}_c = \boldsymbol{\mu}_c - \frac{1}{2 V_c}\sum_{f} \tfrac12\left(\boldsymbol{\Pi}_c + \boldsymbol{\Pi}_n\right)\mathbf{n}_f A_f,
    \qquad
    q_c \leftarrow q_c - \sum_{f} \tfrac12\left(\tilde{\boldsymbol{\mu}}_c + \tilde{\boldsymbol{\mu}}_n\right)\cdot\mathbf{n}_f A_f,
    \label{eq:coupling-moments}
    \end{equation}
    $$

    so that $q - \nabla\cdot\boldsymbol{\mu} + \tfrac12\nabla\cdot\nabla\cdot\boldsymbol{\Pi}$
    is discretized with a Hessian built from the same divergence, on any mesh.
    The deposit then has the particles' first and second moments: the spread
    converges at second order in the cell size rather than first, and its
    error does not depend on where the particles sit in their cells.
3. **Spreading by diffusion**, following
    [Capecelatro & Desjardins 2013](../references.md#capecelatro-desjardins-2013):
    $\sigma^2 / 2$ of diffusion with unit diffusivity, whose continuum limit
    is the convolution with a Gaussian of standard deviation $\sigma$, by
    explicit steps of the face-flux Laplacian,

    $$
    \begin{equation}
    q_c \leftarrow q_c + \Delta s \sum_{f} \frac{A_f}{\delta_f}\left(\frac{q_n}{V_n} - \frac{q_c}{V_c}\right),
    \qquad \Delta s \le \frac{1}{2}\left(\max_c \frac{1}{V_c}\sum_f \frac{A_f}{\delta_f}\right)^{-1},
    \label{eq:coupling-spread}
    \end{equation}
    $$

    with $\delta_f$ the distance between the two centroids along the face
    normal, over $\lceil \sigma^2 \max_c (\sum_f A_f / \delta_f) / V_c\rceil$
    equal steps (about $2d\,\sigma^2 / h^2$ on a Cartesian mesh of spacing
    $h$). The weights stay positive, so the spread deposit keeps the sign of
    the sources. A face moves exactly the opposite amount out of one cell and
    into the other, so the sums are conserved to round-off, and walls and
    other boundaries have no flux, so no source leaves the domain or crosses
    a wall.

The gas receives $q_c / V_c$ in each owned cell. With $\sigma = 0$ (the
default) each particle's source stays in its cell: a point source of the
mesh's size, which concentrates as the mesh is refined, so coupled results do
not converge under refinement and, with cells comparable to the particles,
the gas a particle reads carries its own disturbance, which the
point-particle drag does not expect. A width in physical units makes the
deposit independent of the mesh, so it converges as the mesh is refined at
fixed $\sigma$: the volume fraction of a single particle at $(0.4137, 0.5862)$
against the Gaussian of $\sigma = 0.08$ has L1 errors $5.2 \times 10^{-2}$,
$1.1 \times 10^{-2}$, $2.1 \times 10^{-3}$ and $5.3 \times 10^{-4}$ on 16, 32,
64 and 128 cells per side (orders 2.3, 2.4 and 2.0), where the cell-center
deposit's error did not converge. The second moments make the error
independent of where the particle sits in its cell. With the first moments
alone, a particle at offset $\mathbf{d}$ from its cell's center starts with
covariance $-\mathbf{d}\mathbf{d}^T$ rather than zero, so the spread kernel's
covariance is $\sigma^2 \mathbf{I} - \mathbf{d}\mathbf{d}^T$: still second
order, but with a constant from $8 h^2$ at a cell's center to $34 h^2$ near a
corner at $\sigma = 0.08$, so that a particle at a fixed position, which sits
at a different offset on each mesh, converged unevenly (with the same
particle, $2.1 \times 10^{-3}$ on 64 cells and $1.9 \times 10^{-3}$ on 128).
On a uniform Cartesian mesh eq. $\eqref{eq:coupling-moments}$ gives the
pre-spread deposit the particle's integral and first and second moments
exactly, and the face-flux Laplacian adds exactly $2\,\Delta s$ to the second
moment per direction and step, so the spread's covariance is $\sigma^2
\mathbf{I}$ wherever the particle sits; what remains of the offset dependence
is of higher order ($8.3 h^2$ to $8.7 h^2$ on 128 cells). On other meshes
the corrections are consistent rather than exact: the second moments still
remove the leading offset dependence, but not to round-off. Each cell adds its faces in the order
of its neighbors' global ids, and halo values come from their owners before
each step, so the deposit, like the particles, is bitwise independent of the
rank count; on one rank its kernels are captured in the step graph.

![The L1 error over h squared of one particle's deposit against its offset from the cell center along the cell's diagonal, on 32 and 64 cells per side: flat with the second moments, rising fourfold toward the corner with the first moments alone](../images/theory/particle_deposition_offset-light.svg#gh-light-mode-only)
![The L1 error over h squared of one particle's deposit against its offset from the cell center along the cell's diagonal, on 32 and 64 cells per side: flat with the second moments, rising fourfold toward the corner with the first moments alone](../images/theory/particle_deposition_offset-dark.svg#gh-dark-mode-only)

*The $L_1$ error of one particle's deposit ($\sigma = 0.08$, as below)
against where it sits in its cell, along the cell's diagonal from its
center ($d = 0$) toward a corner ($d / h = 0.5$): Mallard runs, and the
same steps with the first moments alone (dashed, NumPy).*

![Left: the volume fraction of one particle deposited over a Gaussian of width 0.08 on 16, 32, 64 and 128 cells per side, along the particle's row of cells, against the Gaussian. Right: its L1 error against the cell size, at second order](../images/theory/particle_deposition-light.svg#gh-light-mode-only)
![Left: the volume fraction of one particle deposited over a Gaussian of width 0.08 on 16, 32, 64 and 128 cells per side, along the particle's row of cells, against the Gaussian. Right: its L1 error against the cell size, at second order](../images/theory/particle_deposition-dark.svg#gh-dark-mode-only)

*The volume fraction of one particle off the cell centers, deposited with
$\sigma = 0.08$ on Cartesian meshes of a periodic unit box (Mallard runs):
along the particle's row of cells (left), and the $L_1$ error of the whole
deposit against the Gaussian about the particle, relative to the particle's
volume (right).*

### Dispersed-phase fields

At output the same deposition gives the fields of the dispersed phase: the
volume fraction $\phi = \sum_p w V_p / V$, the number density
$n = \sum_p w / V$, the particles' mean velocity
$\mathbf{U}_p = \sum_p w\,m_p\mathbf{v}_p / (\rho_p \sum_p w V_p)$
(mass weighted), and with two-way coupling the sources of
eq. $\eqref{eq:coupling-sources}$ at the written state, from the explicit
rates of the particles there (`Particles::fields`). `mallard check` warns
where a particle is larger than a tenth of its cell or the volume fraction
exceeds 1%, where the point-particle and dilute assumptions fail.

### Volume-filtered gas

With `volume_filtered = true` the gas fills the fraction
$\alpha = 1 - \phi$ of each cell that the particles leave it, $\phi$ the
particle volume fraction deposited at the stage's positions as the sources
are ([Dispersed-phase fields](#dispersed-phase-fields)). Filtering the gas
equations over a volume holding many particles
([Shallcross, Fox & Capecelatro 2020](../references.md#shallcross-fox-capecelatro-2020);
[Capecelatro & Desjardins 2013](../references.md#capecelatro-desjardins-2013))
gives, for the gas state $\mathbf{U} = [\rho, \rho\mathbf{u}, \rho E]$ and its
fluxes $\mathbf{F}$ (convective and viscous),

$$
\begin{equation}
\frac{\partial (\alpha\mathbf{U})}{\partial t} + \nabla\cdot(\alpha\mathbf{F})
= \begin{bmatrix} 0 \\ p\nabla\alpha \\ -p\,\partial\alpha/\partial t \end{bmatrix} + \mathbf{S},
\label{eq:volume-filtered}
\end{equation}
$$

with $p\nabla\alpha$ the force of the gas on the particles' surfaces, which
with $-\nabla\cdot(\alpha p\mathbf{I})$ makes $-\alpha\nabla p$, and
$-p\,\partial\alpha/\partial t$ its work as the particles displace the gas.
The particles feel the force $-V_p\nabla p$ of the same pressure, the
pressure-gradient force of eq. $\eqref{eq:solid}$, which `volume_filtered`
turns on; its reaction is in eq. $\eqref{eq:volume-filtered}$ already, so the
sources $\mathbf{S}$ of eq. $\eqref{eq:coupling-sources}$ leave it out. The
gas and particles together then feel $-\nabla p$, and with
$\partial\alpha/\partial t = \nabla\cdot(\phi\mathbf{v})$ their total energy
changes by $-\nabla\cdot(p\,(\alpha\mathbf{u} + \phi\mathbf{v}))$: both are
conserved. Without particles, $\alpha = 1$ and these are the
[governing equations](governing_equations.md). For a layer of particles at
rest, eq. $\eqref{eq:volume-filtered}$ is the quasi-1D flow through a duct of
area $\alpha$, the model of shock-curtain interaction of
[Ling et al. 2012](../references.md#ling-2012).

**Discretization** (`src/particles/volume_filter.h`). The state stays the
gas's own $\mathbf{U}$, so the reconstruction, the Riemann solvers and the
boundary conditions are those of the gas without particles. Each face's flux
is multiplied by its gas fraction $\alpha_f$, the mean of its two cells' (its
cell's on a boundary), and the momentum source of a cell $c$ is

$$
p_c\sum_{f} \alpha_f\,\mathbf{n}_f A_f,
$$

the gas fractions of its faces times their outward area vectors, those the
fluxes use. A uniform pressure's fluxes $\alpha_f p\,\mathbf{n}_f A_f$ cancel it
exactly, so a gas at rest stays at rest to round-off in any particle field:
the scheme is well balanced, where a gradient of $\alpha$ of its own would
leave a force of the order of its truncation error. The cell's rates of
$\alpha\mathbf{U}$ over $\alpha_c$, less
$(\mathbf{U} + p\,\mathbf{e}_E)\,\dot\alpha/\alpha_c$, are those of
$\mathbf{U}$; the coupling sources are per cell volume, so they too are
divided by $\alpha_c$, while gravity and the other volume sources act on the
gas itself and are not. The rate $\dot\alpha$ is the deposit's own rate of
change as the particles move at their stage velocities
$\mathrm{d}\mathbf{x}_p/\mathrm{d}t$ (the particles' first and second
moments about their cells move, their volumes do not), so
$\sum_c \alpha_c\rho_c V_c$ is kept, to the time integrator's accuracy,
while particles stay in their cells. When one changes cell at a step's end,
its deposit, now from another cell's moments, changes by the deposit's
truncation error; as particles are injected or leave, $\alpha$ jumps too. At
each step's end the gas state of every cell is therefore multiplied by the
gas fraction before these changes over that after them, which keeps
$\alpha\mathbf{U}$: the gas is compressed where particles appear and expands
where they leave. A `deposition_width` is needed, as the gas fraction must be
smooth on the mesh.

### Collisions: the granular stress

With `coupling = "four-way"` the particles also act on one another, as in the
multiphase particle-in-cell (MP-PIC) method
([Andrews & O'Rourke 1996](../references.md#andrews-orourke-1996);
[Snider 2001](../references.md#snider-2001)): rather than resolve each
collision, which needs a search for each particle's neighbors and a step
below the contact time, the particle phase carries an isotropic stress of
its volume fraction $\phi$, that of
[Harris & Crighton (1994)](../references.md#harris-crighton-1994) in Snider's form,

$$
\tau(\phi) = \frac{P_s\,\phi^\beta}{\max\left(\phi_{cp} - \phi,\ \epsilon(1 - \phi)\right)},
\qquad \epsilon = 10^{-7},
$$

with $P_s$ `granular_pressure`, $\beta$ `granular_exponent` and
$\phi_{cp}$ `close_packing`. In the particle phase's momentum equation the
stress enters as $-\nabla\tau$ per volume of the suspension, so a particle of
volume $V_p$ in a field of volume fraction $\phi$ feels

$$
\mathbf{F}_s = -\frac{V_p}{\phi}\,\nabla\tau,
$$

added to the other forces of its equation of motion (`Solid::granular`,
integrated with them, exponentially where the drag is stiff). The stress is
internal to the particle phase: the gas does not receive $\mathbf{F}_s$ or its
work (`Solid::exchange` subtracts them as it subtracts gravity's), and
$\tau$ diverges as $\phi \to \phi_{cp}$, so a bed under any load stops short
of close packing, at $\tau = $ its weight per area at the bottom. Past
$\phi_{cp}$ (an overshoot within a step) the denominator
$\epsilon(1 - \phi)$ keeps $\tau$ finite and very large, which pushes the
particles apart.

**Discretization** (`Particles::granular_field`). $\phi$ is the volume
deposited at each stage (as for the gas fraction,
[Deposition](#deposition)), $\phi = 1 - \alpha$. The gradient of $\tau$ in a
cell $c$ is Green-Gauss's, with each face's stress the harmonic mean of its
two cells', $\tau_f = 2\tau_0\tau_1/(\tau_0 + \tau_1)$, and the cell's own on a
boundary,

$$
\nabla\tau_c = \frac{1}{V_c}\sum_f \tau_f\,\mathbf{n}_f A_f,
$$

and every particle in $c$ feels $\mathbf{F}_s = -V_p\nabla\tau_c / \phi_c$.
With `deposition_width = 0` the volumes of a cell's particles sum to
$\phi_c V_c$, so the forces on all particles sum to
$-\sum_c \sum_f \tau_f \mathbf{n}_f A_f$, in which every interior face
appears twice with opposite normals. A face between a cell of particles and
one without carries no stress in the harmonic mean (the arithmetic mean
would give it half the full cell's, a force on the empty cell that no particle
receives), so the particles' total momentum is kept to round-off, and changes
only by the walls' faces, which hold a bed up with the stress of the cells
beside them. A spread deposit keeps it to the deposit's truncation error. $\phi_c$ in the divisor is floored at 0.01, where $\tau$ is
negligible ($10^{-6} P_s$), so that a particle alone beside a packed cell is
not flung out.

The stress is explicit, and as $\phi \to \phi_{cp}$ it stiffens without
bound: its waves through the particles travel at
$\sqrt{(\mathrm{d}\tau/\mathrm{d}\phi)/\rho_p}$, and a particle that a step
carries past $\phi_{cp}$ meets a stress $10^{7}$ times $P_s$. Snider solves
the stress implicitly with his particle volume fraction; here each cell's
force per volume is limited instead, to $|\mathbf{f}_s| \le
\rho_p\,\Delta x_c/(4\Delta t^2)$ ($\Delta x_c = V_c^{1/d}$): within a step it
moves a particle at most a quarter of its cell, as an implicit stress would
stop it there. The limit holds only for overshoots past close packing; at
rest and in smooth compression the stress is the model's.

The field is the cells' values, read and halo-exchanged once
per stage with the deposit; the gradient needs no further exchange, and the
results are bitwise the same on any rank count.

## Evaporating droplets

`type = "droplet"` makes the particles droplets of one liquid that evaporate
into a gas mixture whose mechanism holds the liquid's vapor
(`particles::Droplet`, `src/particles/particle_evaporation.h`). A droplet
moves as a solid particle, eq. $\eqref{eq:solid}$, with the liquid's density
and its own, shrinking diameter, and the drag and forces of `[particles]`;
the gas heats it, and it evaporates until, below `minimum_diameter`, it is
removed.

### Assumptions

- **One component**, of constant density $\rho_l$ and specific heat $c_l$.
- **Uniform temperature** $T_p$ within the droplet (infinite liquid
  conductivity): no internal conduction or circulation.
- **Quasi-steady gas film**: the gas around the droplet adjusts to the
  droplet's state faster than it changes, so the transfer to a droplet in a
  uniform stream holds at every instant. The film's properties are evaluated
  at reference values by the 1/3 rule (below).
- **Equilibrium at the surface**: the vapor at the surface is at the
  saturation pressure of the surface temperature (Raoult's law of a pure
  liquid), with no non-equilibrium (Langmuir-Knudsen) correction, which
  matters for droplets below about 50 µm in hot gas
  ([Miller et al. 1998](../references.md#miller-harstad-bellan-1998)).
- **Subcritical**: the saturation curve ends at the critical point, and
  real-fluid (supercritical) droplets are outside the model.
- **Superheated droplets** boil from inside at the rate of a nucleate-boiling
  correlation (flash boiling), without resolving their bubbles; they do not
  break up.
- The gas composition at a droplet is its cell's average.

### The liquid

The liquid's enthalpy is referred to the mechanism's vapor enthalpy $h_v$
(formation enthalpy included), through the latent heat $L_b$ at the boiling
temperature $T_b$ at the pressure $p_b$:

$$
\begin{equation}
h_l(T) = h_v(T_b) - L_b + c_l\,(T - T_b), \qquad L(T) = h_v(T) - h_l(T),
\label{eq:droplet-enthalpy}
\end{equation}
$$

so that the latent heat at any temperature follows Kirchhoff's law, and the
liquid and the gas, whose total energy carries formation enthalpies, share one
energy reference. The input refuses a liquid whose $L(T)$ vanishes below the
critical temperature. The saturation pressure is Clausius-Clapeyron's through
the boiling point, or Antoine's with `antoine`,

$$
\begin{equation}
p_{sat}(T) = p_b \exp\left[\frac{L_b}{R_v}\left(\frac{1}{T_b} - \frac{1}{T}\right)\right]
\quad\text{or}\quad
\log_{10}\frac{p_{sat}}{\mathrm{Pa}} = A - \frac{B}{T/\mathrm{K} + C},
\label{eq:droplet-saturation}
\end{equation}
$$

with $R_v$ the vapor's gas constant, and the boiling temperature $T_b(p)$ at
the gas pressure is its inverse, at most the critical temperature.

### The surface and the film

The surface is at $T_s = \min(T_p, T_b(p))$. The vapor's mole fraction there
is $X_s = \min(p_{sat}(T_s) / p, 1)$, and its mass fraction

$$
\begin{equation}
Y_s = \frac{X_s W_v}{X_s W_v + (1 - X_s)\,W_{dry}}, \qquad
W_{dry} = \frac{1 - Y_v}{\sum_{k \ne v} Y_k / W_k},
\label{eq:droplet-surface}
\end{equation}
$$

with $W_v$ the vapor's molar mass, $Y_v$ the gas's vapor mass fraction and
$W_{dry}$ the molar mass of the gas's other species. The film between the
surface and the gas is evaluated at the reference state of the 1/3 rule,
as in Abramzon & Sirignano's model,

$$
\begin{equation}
T_f = T_s + \tfrac13\,(T - T_s), \qquad Y_{v,f} = Y_s + \tfrac13\,(Y_v - Y_s),
\label{eq:droplet-film}
\end{equation}
$$

the other species in the gas's proportions, with the mechanism's density
$\rho_f$, specific heat $c_{p,f}$, viscosity $\mu_f$, conductivity $k_f$ and
the vapor's mixture-averaged diffusivity $D_f$, and

$$
\begin{equation}
Re_p = \frac{\rho\,\lvert\mathbf{u} - \mathbf{v}\rvert\,d}{\mu_f}, \quad
Pr_f = \frac{\mu_f c_{p,f}}{k_f}, \quad
Sc_f = \frac{\mu_f}{\rho_f D_f}, \quad
Le_f = \frac{k_f}{\rho_f c_{p,f} D_f}, \quad
Sh_0 = 2 + 0.6\,Re_p^{1/2} Sc_f^{1/3}, \quad
Nu_0 = 2 + 0.6\,Re_p^{1/2} Pr_f^{1/3},
\label{eq:droplet-numbers}
\end{equation}
$$

the Sherwood and Nusselt numbers of
[Ranz & Marshall 1952](../references.md#ranz-marshall-1952) at the film's
properties. The drag uses the film's viscosity too, with the gas's
$\gamma = c_p / (c_p - R)$ and $T_p$ for Singh et al.'s law.

### Evaporation rate and heat transfer

With Spalding's mass transfer number
([Spalding 1953](../references.md#spalding-1953))

$$
\begin{equation}
B_M = \frac{Y_s - Y_v}{1 - Y_s},
\label{eq:droplet-spalding}
\end{equation}
$$

`evaporation` chooses the rate $\dot m$ at which the droplet loses mass and
the heat $Q$ the gas gives it:

- **`d2_law`**: the classical quasi-steady droplet,

    $$
    \begin{equation}
    \dot m = \pi d\,\rho_f D_f\,Sh_0 \ln(1 + B_M), \qquad Q = \pi d\,k_f\,Nu_0\,(T - T_s).
    \label{eq:droplet-d2}
    \end{equation}
    $$

    At rest ($Sh_0 = 2$) and at a constant surface state, $d^2$ falls
    linearly in time, $d^2 = d_0^2 - K t$ with
    $K = 8 \rho_f D_f \ln(1 + B_M) / \rho_l$.

- **`abramzon_sirignano`** (default): the film model of
    [Abramzon & Sirignano 1989](../references.md#abramzon-sirignano-1989),
    in which the Stefan flow of the vapor thickens the film by
    $F(B) = (1 + B)^{0.7} \ln(1 + B) / B$, and heat crosses it with its own
    transfer number $B_T$:

    $$
    \begin{equation}
    \begin{gathered}
    Sh^* = 2 + \frac{Sh_0 - 2}{F(B_M)}, \qquad Nu^* = 2 + \frac{Nu_0 - 2}{F(B_T)}, \qquad
    B_T = (1 + B_M)^{\phi} - 1, \qquad \phi = \frac{c_{p,v}}{c_{p,f}}\,\frac{Sh^*}{Nu^*}\,\frac{1}{Le_f}, \\
    \dot m = \pi d\,\rho_f D_f\,Sh^* \ln(1 + B_M), \qquad
    Q = \pi d\,k_f\,Nu^*\,(T - T_s)\,\frac{\ln(1 + B_T)}{B_T},
    \end{gathered}
    \label{eq:droplet-abramzon-sirignano}
    \end{equation}
    $$

    with $c_{p,v}$ the vapor's specific heat at $T_f$; $B_T$ and $Nu^*$ are
    found by eight fixed-point passes from $B_T = B_M$. The factor
    $\ln(1 + B_T)/B_T$ is the blowing of the vapor, which reduces the heat
    that reaches the surface. It is the usual choice for sprays in hot gas
    ([Miller et al. 1998](../references.md#miller-harstad-bellan-1998)).

A vapor-rich gas ($Y_v > Y_s$, $B_M < 0$) condenses on the droplet. The heat
into the liquid is what the gas gives less the latent heat of what
evaporates,

$$
\begin{equation}
M c_l\,\frac{\mathrm{d}T_p}{\mathrm{d}t} = Q - \dot m\,L(T_s), \qquad
\frac{\mathrm{d}M}{\mathrm{d}t} = -\dot m, \qquad M = \rho_l \frac{\pi d^3}{6},
\label{eq:droplet-energy}
\end{equation}
$$

so a droplet heats or cools toward its wet-bulb temperature, where the heat
from the gas just evaporates it.

![Left: the vapor mass fraction at the surface of water and Spalding's transfer number against the surface temperature at 1 atm, by Clausius-Clapeyron and Antoine. Right: Abramzon and Sirignano's film thickening, blowing factor and corrected Sherwood number against the transfer number](../images/theory/droplet_transfer_numbers-light.svg#gh-light-mode-only)
![Left: the vapor mass fraction at the surface of water and Spalding's transfer number against the surface temperature at 1 atm, by Clausius-Clapeyron and Antoine. Right: Abramzon and Sirignano's film thickening, blowing factor and corrected Sherwood number against the transfer number](../images/theory/droplet_transfer_numbers-dark.svg#gh-dark-mode-only)

*Left: water's surface vapor mass fraction $Y_s$, eq. $\eqref{eq:droplet-surface}$, and
$B_M$, eq. $\eqref{eq:droplet-spalding}$, in dry air at 1 atm, from
Clausius-Clapeyron through the boiling point and from Antoine's coefficients
of water; $B_M$ diverges at the boiling point, where $Y_s \to 1$. The dotted
lines are the wet-bulb temperatures of a droplet at rest in air at 1000 K,
where eq. $\eqref{eq:droplet-energy}$'s heat into the liquid vanishes. Right:
the factors of eq. $\eqref{eq:droplet-abramzon-sirignano}$: the Stefan flow
thickens the film by $F(B)$, lowering $Sh^*$ and $Nu^*$ in a stream (here
$Re_p = 100$, $Sc_f = 0.7$), and blowing reduces the heat reaching the surface
by $\ln(1 + B_T)/B_T$, already by 30% at $B_T = 1$.*

**Boiling.** A droplet at or above the boiling temperature at the gas
pressure, or whose surface would be pure vapor ($Y_s \to 1$), boils: its
surface is at $T_b(p)$, the heat it receives evaporates it, and its superheat
relaxes to the boiling temperature on its heat-up time
$\tau_h = \rho_l c_l d^2 / (6 k_f Nu_0)$ and, with `flash_boiling = "adachi"`
(the default), by flash boiling:

$$
\begin{equation}
Q = \pi d\,k_f\,Nu_0\,(T - T_s), \qquad
\dot m = \frac{\max\left(Q + M c_l (T_p - T_s)/\tau_h + \pi d^2 h(\Delta T)\,\Delta T,\; 0\right)}{L(T_s)},
\qquad \Delta T = T_p - T_b(p),
\label{eq:droplet-boiling}
\end{equation}
$$

the last term absent without flash boiling or below the boiling temperature.

**Flash boiling.** A superheated liquid, $\Delta T > 0$, nucleates vapor
bubbles inside it, which grow on its excess heat: this internal boiling takes
heat from the liquid far faster than its surface can lose it to the gas.
[Adachi et al. (1997)](../references.md#adachi-1997) model it as a heat flux
$h(\Delta T)\,\Delta T$ from the liquid to the vapor across the droplet's
surface, with a coefficient of nucleate boiling that grows with the
superheat, and [Zuo et al. (2000)](../references.md#zuo-2000) add the
evaporation it drives to the surface evaporation of a boiling droplet, as eq.
$\eqref{eq:droplet-boiling}$ does. In W/m²/K, with $\Delta T$ in K,

$$
\begin{equation}
h(\Delta T) = \max\left(760\,\Delta T^{0.26},\; \min\left(27\,\Delta T^{2.33},\; 13800\,\Delta T^{0.39}\right)\right),
\label{eq:droplet-flash}
\end{equation}
$$

Adachi et al.'s three branches, for $\Delta T$ below 5 K, from 5 to 25 K and
above, each taken where it applies: they cross at 5.01 and 24.9 K, so the max
and min join them continuously there instead of switching at 5 and 25 K, where
they jump by 0.6% and 0.8%. The flash rate $\pi d^2 h\,\Delta T / L$
therefore vanishes continuously, as $\Delta T^{1.26}$, at the boiling
temperature: the switch from surface evaporation to flash boiling is smooth in
the superheat, and a droplet below the boiling temperature is computed exactly
as without it. The vapor leaves at the surface, at the boiling temperature, so
the heat into the liquid, eq. $\eqref{eq:droplet-energy}$, is
$M c_l\,\mathrm{d}T_p/\mathrm{d}t = Q - \dot m\,L(T_b)$: in gas that gives
no heat ($T = T_b(p)$) the droplet's energy balance alone fixes its mass at
every temperature,

$$
\begin{equation}
\frac{M}{M_0} = \exp\left(-\frac{c_l\,(T_{p,0} - T_p)}{L(T_b)}\right),
\label{eq:droplet-flash-fraction}
\end{equation}
$$

whatever the rate, so that a droplet that flashes to the boiling temperature
loses the adiabatic flash fraction $1 - e^{-c_l \Delta T_0 / L}$ of its mass
(about $c_l \Delta T_0 / L$: 1.7% per 10 K for water, 8% for liquid oxygen).
The flash rate relaxes the superheat on the time
$\tau_{fl} = \rho_l c_l d / (6 h)$, linear in $d$ where $\tau_h$ is
quadratic: $\tau_h / \tau_{fl} = h d / (k_f Nu_0)$, 0.7 at 1 K of superheat
for a 50 µm water droplet at rest at 5 kPa, 5.4 at 10 K and 54 at 40 K.

![Left: Adachi et al.'s flash-boiling heat transfer coefficient against the superheat, its three branches and their continuous join, with the gas-side coefficient of droplets of 5, 50, and 500 micrometers at rest. Right: the adiabatic flash fraction against the superheat for water, n-heptane, liquid methane, and liquid oxygen](../images/theory/flash_boiling_coefficient-light.svg#gh-light-mode-only)
![Left: Adachi et al.'s flash-boiling heat transfer coefficient against the superheat, its three branches and their continuous join, with the gas-side coefficient of droplets of 5, 50, and 500 micrometers at rest. Right: the adiabatic flash fraction against the superheat for water, n-heptane, liquid methane, and liquid oxygen](../images/theory/flash_boiling_coefficient-dark.svg#gh-dark-mode-only)

*Left: Adachi et al.'s coefficient, eq. $\eqref{eq:droplet-flash}$ (blue),
its three branches (gray) and the gas-side coefficient $k_f Nu_0 / d$ of
droplets at rest ($Nu_0 = 2$, $k_f = 0.027$ W/m/K, the film of a water droplet
boiling at 5 kPa): above a few kelvin of superheat the bubbles take heat
faster than the gas gives it to any droplet larger than a few micrometers.
Right: the adiabatic flash fraction, eq. $\eqref{eq:droplet-flash-fraction}$,
with $c_l$ and $L$ at the normal boiling point: a kelvin of superheat flashes
0.17% of water but 0.8% of n-heptane or liquid oxygen, whose $c_l / L$ happen
to agree, so cryogens and light fuels flash a large part of their mass.*

**What is not validated.** Adachi et al.'s coefficient comes from nucleate
boiling and is applied to every liquid; it, and the superposition of flash
and surface evaporation, are validated in the literature through sprays
(liquid length, vapor penetration), not single droplets. Mallard checks the
exact limits: eq. $\eqref{eq:droplet-flash-fraction}$ to $10^{-6}$, the flash
rate against eq. $\eqref{eq:droplet-flash}$, and the untouched subcooled
droplet (`test/particles_evaporation_test.cpp`). Breakup by the growing
bubbles, which shatters strongly superheated droplets, is
[flash breakup](#flash-breakup), below.

Above the critical pressure the boiling temperature is the critical
temperature, and a droplet driven past it is evaluated at it.

### Sources in the gas

With `coupling = "two-way"` the gas receives, besides the momentum and energy
of eq. $\eqref{eq:coupling-sources}$, the vapor: per volume, over the deposit
of each parcel,

$$
\begin{equation}
S_\rho = S_{\rho Y_v} = \frac{1}{V}\sum_p w\,\dot m_p, \qquad
\mathbf{S}_{\rho\mathbf{u}} = -\frac{1}{V}\sum_p w\left(\frac{\mathrm{d}\mathbf{P}_p}{\mathrm{d}t} - M_p\,\mathbf{g}\right), \qquad
S_{\rho E} = -\frac{1}{V}\sum_p w\left(\frac{\mathrm{d}\mathcal{E}_p}{\mathrm{d}t} - \mathbf{g}\cdot\mathbf{P}_p\right),
\label{eq:droplet-sources}
\end{equation}
$$

with the droplet's momentum $\mathbf{P} = M\mathbf{v}$ and total energy
$\mathcal{E} = M(h_l(T_p) + \tfrac12\lvert\mathbf{v}\rvert^2)$ in the gas's
reference. The vapor enters at the droplet's velocity with the enthalpy
$h_l(T_p) + L(T_s)$, which is the vapor's $h_v(T_s)$ for a droplet at its
surface temperature, while the gas loses the heat $Q$ it gives: the
energy source is $\dot m\,(h_v + \tfrac12\lvert\mathbf{v}\rvert^2) - Q$ less
the work of the forces, per droplet. The vapor source makes the gas's mass
and its vapor species grow by the same amount, so the other species' mass
fractions fall with dilution. Removed droplets give the gas what they still
carry, their mass as vapor with their momentum and energy, after the step.

### Numerics

**Conserved block values.** After its position a droplet's integrated
values are its momentum $\mathbf{P}$, its energy
$E = M(c_l(T_p - T_b) + \tfrac12\lvert\mathbf{v}\rvert^2)$ and its mass $M$,
not $\mathbf{v}$, $T_p$ and $d$; $\mathbf{v} = \mathbf{P}/M$, $T_p$ from
$E$ and $d$ from $M$ are derived. The rates are
$\mathrm{d}M/\mathrm{d}t = -\dot m$,
$\mathrm{d}\mathbf{P}/\mathrm{d}t = M\,\mathrm{d}\mathbf{v}/\mathrm{d}t - \dot m\,\mathbf{v}$
and the matching $\mathrm{d}E/\mathrm{d}t$, and the gas receives the opposite
of these stage rates (plus $\dot m\,h_l(T_b)$, the change of reference). Every
Runge-Kutta method combines both linearly in the same way, so gas and droplets
together conserve mass, every species, momentum and energy to round-off,
whatever the integrator and the stiffness; with $\mathbf{v}$ and $T_p$
integrated, the products $M\mathbf{v}$ and $ME$ would be conserved only to
the integrator's order once $M$ changes. Rebounds and periodic rotations act
on $\mathbf{P}$.

**Stiff velocity and temperature.** The velocity relaxes as a solid
particle's, explicitly for $\Delta t / \tau \le 1$ and exponentially above.
The temperature relaxes toward its wet-bulb value on the heat-up time, which
for small droplets is far below the gas step, and its rate
$f(T_p) = (Q - \dot m L) / (M c_l)$ is nonlinear in $T_p$. The first stage of
a step linearizes it, by a backward difference of $10^{-6}\,T_p$:
$J = \partial f / \partial T_p$, and where $J < 0$ the relaxation time
$\tau_T = -1/J$ and equilibrium $T_{eq} = T_p + \tau_T f$. With
$\Delta t > \tau_T$ the temperature is integrated exponentially toward
$T_{eq}$, with $\tau_T$ frozen at the step's start and $T_{eq}$ of each
stage, exactly as the velocity: exact for $T_{eq}$ linear in time over the
step, with the error of a frozen $\tau_T$ otherwise. The mass is integrated
explicitly: $d^2$ falls about linearly in time, so $\dot m$ changes slowly
until the droplet is nearly gone.

**Vanishing droplets.** The evaporation rate is at most the step's starting
mass over $\Delta t$, so no droplet's mass turns negative; a droplet capped
this way stops heating and evaporates within the step at its temperature,
which keeps the temperature of a vanishing droplet bounded. Below
`minimum_diameter` (by default 1% of `diameter`) a droplet's rates are zero
and it moves with the gas; after the step and before relocation it is
removed (`Particles::remove_evaporated`), its remains deposited into the gas
with the same deposition as the sources, and counted as evaporated.

**Gas properties.** The film properties come from the mechanism's
thermodynamic and transport tables on the device (`ThermoTable`,
`TransportTable::properties`), with $n_{species}$ values of work memory per
slot. The gas composition at the droplet is its cell's average, so it is first
order in space where the velocity and pressure the droplet reads are of the
reconstruction's order: reconstructing the species to the droplet's position
would need their gradients at every stage.

## Secondary breakup

`[particles.breakup]` breaks droplets up by the gas's aerodynamic forces, with
one of two models of the literature; both act on parcels, after each step.
The gas is that of the step's last stage at the droplet: its density
$\rho_g$, and the droplet's speed relative to it $U = \lvert\mathbf{u} -
\mathbf{v}\rvert$. The liquid's density, viscosity $\mu_l$ and surface tension
$\sigma$ are at the droplet's temperature, and $r = d/2$; the Weber number is
$We = \rho_g U^2 r / \sigma$.

**Parcels.** A parcel of weight $w$ (droplets) whose droplets break up into
children of radius $r_c < r$ becomes a parcel of the same droplets' mass
fraction $f = (r_c/r)^3$: each droplet's mass, momentum and energy are
multiplied by $f$ and the weight divided by it. Velocity and temperature are
unchanged, and so are the parcel's mass, momentum and energy, to round-off
(one product and one quotient). A child parcel that takes the fraction
$\sigma$ of a parcel's mass in droplets of radius $r_c$ gets the parent's
values times $(r_c/r)^3$ and the weight $w\sigma (r/r_c)^3$, while the
parent's values are multiplied by $1 - \sigma$: the two together keep the
parent's mass, momentum and energy to round-off, at its velocity and
temperature. The gas receives nothing, so gas and droplets together conserve
everything they did without breakup. Breakup after a rejected step
(error-controlled steps) is skipped.

**Taylor analogy breakup** ([O'Rourke and Amsden 1987](../references.md#orourke-amsden-1987)).
The droplet's distortion $y = x / (C_b r)$, $x$ the displacement of its
equator, is a forced, damped oscillator,

$$
\begin{equation}
\ddot y = \frac{C_F}{C_b}\frac{\rho_g U^2}{\rho_l r^2} - \frac{C_k \sigma}{\rho_l r^3}\,y - \frac{C_d \mu_l}{\rho_l r^2}\,\dot y,
\label{eq:tab}
\end{equation}
$$

with $C_F = 1/3$, $C_k = 8$, $C_d = 5$, $C_b = 1/2$, which breaks up when
$y$ reaches 1. Its equilibrium is $We_c = C_F We / (C_k C_b) = We / 12$; from
rest it overshoots to $2 We_c$ undamped, so droplets break up above $We = 6$.
Over a step the coefficients are frozen at the step's end and eq.
$\eqref{eq:tab}$ is solved exactly,
$y(t) = We_c + e^{-t/t_d}\left(a \cos\omega t + b \sin\omega t\right)$ with
$1/t_d = C_d \mu_l / (2\rho_l r^2)$,
$\omega^2 = C_k\sigma/(\rho_l r^3) - 1/t_d^2$, $a = y_0 - We_c$ and
$b = (\dot y_0 + a/t_d)/\omega$: stable for any step, and exact for a droplet
in a steady stream. The largest $y$ within the step is at its end or at the
first maximum; if it reaches 1, the time it does is found by bisection and
$\dot y$ taken there. Droplets with $\omega^2 \le 0$ do not oscillate and are
left at $y = 0$. The children's Sauter mean radius is set by the energy of
the oscillation,

$$
\begin{equation}
r_{32} = \frac{r}{1 + \dfrac{8K}{20} + \dfrac{\rho_l r^3 \dot y^2}{\sigma}\dfrac{6K - 5}{120}}, \quad K = \frac{10}{3},
\label{eq:tab-r32}
\end{equation}
$$

and their sizes follow a $\chi^2$ distribution of that Sauter mean radius
(by number $\propto e^{-3 r_c / r_{32}}$). Each parcel draws its children's
radius from the distribution by mass, $\propto r_c^3 e^{-3 r_c / r_{32}}$ (a
gamma distribution of shape 4, the sum of four exponential draws), so that
the parcels together carry the mass in the right sizes; draws above the
parent's radius are drawn again. The random numbers are counter-based
(SplitMix64) and keyed by `seed`, the parcel's id and the bits of its mass,
so they do not depend on the rank, the thread or the order of kernels. After
breakup $y = \dot y = 0$. O'Rourke and Amsden also give the children a
velocity normal to the relative velocity, $C_b r \dot y$, in a random
direction; Mallard leaves it out, since a parcel takes one direction for all
its children and would gain momentum.

**Kelvin-Helmholtz/Rayleigh-Taylor** ([Reitz 1987](../references.md#reitz-1987);
[Beale and Reitz 1999](../references.md#beale-reitz-1999)). Reitz's fit of
the wavelength $\Lambda$ and growth rate $\Omega$ of the fastest
Kelvin-Helmholtz wave on a liquid column in gas,

$$
\begin{equation}
\frac{\Lambda}{r} = 9.02\,\frac{(1 + 0.45\,Oh^{1/2})(1 + 0.4\,Ta^{0.7})}{(1 + 0.87\,We^{1.67})^{0.6}}, \qquad
\Omega \sqrt{\frac{\rho_l r^3}{\sigma}} = \frac{0.34 + 0.38\,We^{1.5}}{(1 + Oh)(1 + 1.4\,Ta^{0.6})},
\label{eq:kh}
\end{equation}
$$

with $Oh = \sqrt{We_l}/Re_l$, $We_l = \rho_l U^2 r/\sigma$,
$Re_l = \rho_l U r / \mu_l$ and $Ta = Oh\sqrt{We}$, strips the droplet
toward children of radius $r_c = B_0 \Lambda$:
$\mathrm{d}r/\mathrm{d}t = -(r - r_c)/\tau_{KH}$,
$\tau_{KH} = 3.726\,B_1 r / (\Lambda\Omega)$. Over a step, with $r_c$ and
$\tau_{KH}$ frozen, $r_s \leftarrow r_c + (r_s - r_c)\,e^{-\Delta t/\tau_{KH}}$,
exact and stable, where $r_s$ is the radius the droplet would have after the
stripping so far; a droplet with $r_c \ge r_s$ is not stripped. The stripped
fraction $\sigma = 1 - (r_s/r)^3$ of the droplet's mass is kept per droplet
and stays in it until $\sigma m \ge$ `shed_fraction` $\times\, m_0$, $m_0$ the
droplet's mass when it began to be stripped; it then leaves as a child parcel
of droplets of radius $r_c$ (above) and $\sigma$ restarts, as in Reitz's
model, where the stripped mass forms new parcels once it is a few percent of
the parent's (Beale and Reitz). Each parcel thus sheds at most
$1/$`shed_fraction` child parcels. A child parcel's id is
$2^{52} + 2^{16}\,\mathrm{id} + k$ for the parent's $k$-th child, unique and
exact in the double of the restart files, so it depends on neither rank nor
order; child parcels are stripped in place, $r \leftarrow r_s$ each step,
rather than shed children of their own. The droplet's
front, decelerated at $g = U/\tau$ ($\tau$ its velocity relaxation time at
the step's start), carries Rayleigh-Taylor waves of fastest wave number and
growth rate

$$
\begin{equation}
K_{RT} = \sqrt{\frac{g(\rho_l - \rho_g)}{3\sigma}}, \qquad
\Omega_{RT} = \sqrt{\frac{2}{3\sqrt3\,\sigma}\frac{\left(g(\rho_l - \rho_g)\right)^{3/2}}{\rho_l + \rho_g}}.
\label{eq:rt}
\end{equation}
$$

While their half wavelength $\pi C_{RT}/K_{RT}$ is below $r$, the time they
have grown is counted (per droplet, kept across restarts); once it exceeds
$C_\tau/\Omega_{RT}$ the droplet breaks up into children of that radius and
the count restarts, and its stripped mass with it, instead of being stripped
in that step.
$B_0 = 0.61$, $C_{RT} = 0.1$ and $C_\tau = 1$ are the usual constants; $B_1$
depends on the injector (about 1 to 60) and defaults to 40.

### Flash breakup

`flash = "senda"` bursts superheated droplets, $\Delta T = T_p - T_b(p) > 0$
at the gas pressure $p$, by the bubbles growing inside them
([Senda et al. 1994](../references.md#senda-1994);
[Kawano et al. 2004](../references.md#kawano-2004);
[Saha et al. 2023](../references.md#saha-2023)). The bubbles' number per
volume of liquid is Senda et al.'s fit,

$$
\begin{equation}
n = 5.757\times10^{12}\,\exp\left(-\frac{5.279\ \mathrm{K}}{\Delta T}\right)\ \mathrm{m^{-3}},
\label{eq:flash-n}
\end{equation}
$$

and their radius $R$, kept per droplet, grows from zero at the inertial
(Rayleigh) rate of a bubble whose vapor is at the liquid's saturation
pressure,

$$
\begin{equation}
\dot R = \sqrt{\frac{2}{3}\frac{p_{sat}(T_p) - p}{\rho_l}}.
\label{eq:flash-growth}
\end{equation}
$$

When the bubbles' volume fraction $n V_b / (1 + n V_b)$,
$V_b = \tfrac43\pi R^3$, reaches the critical void fraction $\epsilon_c$
(`void_fraction`, 0.55 after Kawano et al.), at

$$
\begin{equation}
R_c = \left(\frac{3\,\epsilon_c}{4\pi\, n\,(1 - \epsilon_c)}\right)^{1/3},
\label{eq:flash-burst}
\end{equation}
$$

the liquid between them breaks up into droplets of their spacing, of radius
$r_c = R_c$ (diameter $(6\epsilon_c / (\pi n (1 - \epsilon_c)))^{1/3}$, the
size Kawano et al. and Saha et al. give the fragments), as a parcel by the
rule above. A droplet with $r \le R_c$ does not burst; below the boiling
temperature the bubbles collapse ($R = 0$), and the children of a burst start
without bubbles and without the aerodynamic model's state (but for its count
of child parcels, which keeps their ids unique), which a burst replaces in its
step. Over a step $\dot R$ and $R_c$ are taken at the step's
end, so the burst time is resolved to a step.

Eq. $\eqref{eq:flash-growth}$ is the inertia-limited growth, the fastest
possible: at small superheat the heat conducted to the bubble limits it
(Plesset-Zwick growth, $R \propto \sqrt t$), and the burst comes later than
here. Eq. $\eqref{eq:flash-n}$ is a fit to flash-boiling sprays applied to
every liquid. The bubbles' volume is not added to the droplet's, and the
heat they take is Adachi et al.'s flash rate (above), not their growth: the
two models share the superheat but not the bubbles.

**What breakup here is not.** Child parcels leave at their parent's velocity,
without the velocity normal to the relative velocity some implementations
add, and TAB and Rayleigh-Taylor breakup create no parcels (a parcel's
droplets all take one size). The breakup is that of isolated droplets: no collisions or coalescence, no
primary atomization of a liquid core (the parcels start as droplets), and no
effect of nearby droplets on the gas the breakup sees beyond the coupling's.

![Left: the distortion of the Taylor analogy from rest, undamped, for Weber numbers 3.6 to 12; it reaches the breakup amplitude 1 only above We = 6. Right: Reitz's Kelvin-Helmholtz children's radius B0 Lambda / r and growth rate against the gas Weber number for Ohnesorge numbers 0, 0.1 and 1](../images/theory/particle_breakup_models-light.svg#gh-light-mode-only)
![Left: the distortion of the Taylor analogy from rest, undamped, for Weber numbers 3.6 to 12; it reaches the breakup amplitude 1 only above We = 6. Right: Reitz's Kelvin-Helmholtz children's radius B0 Lambda / r and growth rate against the gas Weber number for Ohnesorge numbers 0, 0.1 and 1](../images/theory/particle_breakup_models-dark.svg#gh-dark-mode-only)

*Left: eq. $\eqref{eq:tab}$ from rest without damping, $y = We_c(1 - \cos\omega t)$:
it reaches 1 (crosses) only for $We > 6$, the sooner the larger $We$. Right:
eq. $\eqref{eq:kh}$: children smaller than the droplet ($B_0\Lambda/r < 1$,
below the dotted line) from $We \approx 3$, and a growth rate that rises as
$We^{1.5}$; viscosity (the Ohnesorge number) lengthens the waves and slows
them.*

**Validation.** The tests check eq. $\eqref{eq:tab}$'s exact integration and
breakup time against its closed form, and a run's breakup time against it
(within 2%, the droplet accelerating meanwhile); the children's Sauter radius
of 2025 parcels against that of the truncated distribution (within 5%, about
1.6% statistical); the first child parcel's time against the stripping law
(within 5% and a step), its droplets' radius against $B_0\Lambda$ of eq.
$\eqref{eq:kh}$ to round-off and its mass against the parent's loss, and the
later children's 3% each; the Rayleigh-Taylor breakup time and child radius against eq.
$\eqref{eq:rt}$ (within 3%, from the deceleration over a step); and
conservation of mass, momentum and energy of a two-way coupled closed box to
round-off. For flash breakup, a run's burst time against
$R_c/\dot R$ from eqs. $\eqref{eq:flash-n}$ to $\eqref{eq:flash-burst}$
(within 1% and a step) and its fragments' diameter $2R_c$ to $10^{-6}$, at
two void fractions; no burst below the boiling temperature or of droplets
smaller than the spacing; and conservation, rank and step-graph independence
and restarts with flash breakup and KH-RT together. Spray penetration and drop sizes against experiments are
[#765](https://github.com/MatthewBonanni/mallard/issues/765)'s.

## Statistics of the particles on the gas

`[[statistics.conditional]]` with `particles = true` samples the particles
in place of the cells ([guide](../guide/statistics.md#droplets-and-sprays)).
A sample at time $t_n$ gives particle $p$ the weight $\Delta t_n\,w_p\,f_c$,
where $\Delta t_n$ is the time since the previous sample, $w_p$ the particles
of its parcel (or their mass $w_p m_p$), and $f_c$ the fraction of the
region in the particle's cell $c$; the particle falls in the bin $b$ of its
values of the conditioning variables $\eta$ (the mixture fraction $Z$ of its
cell, its diameter, ...). Over the samples, the particles' PDF of $\eta$ and
the conditional mean of a variable $\phi$ are

$$
P_p(\eta_b) = \frac{W_b}{W\,\Delta\eta},
\qquad
\langle \phi \mid \eta_b \rangle_p = \frac{1}{W_b}\sum_n \Delta t_n \sum_{p \in b} w_p f_c\,\phi_p,
\qquad
W_b = \sum_n \Delta t_n \sum_{p \in b} w_p f_c,
$$

with $W$ the total weight, outside the ranges included, and $\Delta\eta$ the
bin's width; the conditional variance is accumulated by Chan et al.'s
pairwise update as for the cells. When $\eta$ are fields of the gas, the
cells are binned in the same samples by their volume,
$V_b = \sum_n \Delta t_n \sum_{c \in b} f_c V_c$, and

$$
\langle n \mid \eta_b \rangle = \frac{W_b}{V_b}
$$

is the number of particles (or their mass) per volume of the gas in the bin:
the conditional mean of the number density, which is
$\langle n \mid \eta \rangle = N\,P_p(\eta) / (V\,P_V(\eta))$ with $N$ and $V$
the time integrals of the particles and the volume and $P_V$ the volume PDF
of the cells. For droplets $\phi$ may be the evaporation rate
$\dot m_p$ of the film models above, in the gas of the cell (without the
limit to the step's mass), and $\langle \dot m \mid Z \rangle_p \langle n
\mid Z \rangle$ by number is the vapor released per volume and time at the
mixture fraction $Z$: where the fuel enters the gas relative to the
stoichiometric mixture, the measure of spray-flame structure of
[Réveillon & Vervisch (2005)](../references.md#reveillon-vervisch-2005). The
sums of a sample are exact in fixed point, as for the cells, so the
statistics are the same bit for bit on any number of ranks and continue
bitwise across restarts.

## Injection

`[[particles.injectors]]` add particles during the run
(`particles::Injectors`, `src/particles/particle_injection.cpp`). Each
injector emits parcels, each of `weight` $w$ physical particles, at a rate,
from a site, with a velocity, a diameter and (with heat transfer) a
temperature of its own; injected solid particles carry their diameter and
weight per particle, so the forces, heat transfer and coupling of
eq. $\eqref{eq:solid}$ and after use each particle's own $d$ and $w$.
Droplets are not injected yet: they are seeded.

### Where, when and how many

- **Site.** A `point` (a nozzle smaller than the cells), the faces of
    boundary zones (`region` naming zones), or a filled region of the mesh
    or of shapes (`region` as a cell zone or a primitive). Parcels are
    distributed uniformly over the site: over a zone's faces by area, over
    a region by volume (cells by their volume times the fraction of them the
    region fills).
- **Rate.** `rate` $\dot N$ parcels per second, or `mass_flow` $\dot M$, from
    which
    $\dot N = \dot M / (w\,\rho_p\,\tfrac{\pi}{6}\langle d^3\rangle)$ with
    $\langle d^3\rangle$ the mean of $d^3$ over the injector's size
    distribution by number (in 2D, both per unit depth). An injector emits
    from `start` to `end` (for ever without it).
- **Velocity.** A vector `velocity`, or a `speed` along a `direction` (on
    boundary zones, by default each face's inward normal), spread uniformly
    over a cone of half angle `cone_angle` $\theta_c$ about it: in 3D uniform
    in solid angle, with the polar angle $\theta$ from
    $\cos\theta = 1 - \xi_1 (1 - \cos\theta_c)$ and the azimuth
    $2\pi\xi_2$; in 2D uniform in angle, $\theta = \theta_c(2\xi_1 - 1)$, with
    $\xi_1, \xi_2$ uniform in $[0, 1)$. The speed is the same for all
    particles of an injector.

### Size distributions

`diameter` is a number, every particle of that diameter, or a distribution of
the probability density $f(d)$, by number or by mass (`basis`), clipped to
`[min, max]`:

$$
\begin{equation}
\begin{aligned}
&\text{Rosin-Rammler:} && 1 - F(d) = e^{-(d/X)^q}, \quad f = \frac{q}{X}\left(\frac{d}{X}\right)^{q - 1} e^{-(d/X)^q}, \\
&\text{log-normal:} && f \propto \frac{1}{d}\exp\left[-\frac{1}{2}\left(\frac{\ln(d / d_m)}{\sigma}\right)^2\right], \\
&\text{Nukiyama-Tanasawa:} && f \propto \left(\frac{d}{X}\right)^{p} e^{-(d/X)^q}, \quad p > -1, \\
&\text{uniform:} && f \propto 1 \text{ on } [d_{min}, d_{max}], \\
&\text{table:} && f \text{ piecewise linear in } d \text{ through the given points},
\end{aligned}
\label{eq:injection-distributions}
\end{equation}
$$

with the size $X$ (`size`) and spread $q$ (`spread`), the median $d_m$
(`median`) and the standard deviation $\sigma$ of $\ln d$ (`sigma`), and the
exponent $p$ (`exponent`), the forms of sprays and powders
([Lefebvre & McDonell 2017](../references.md#lefebvre-mcdonell-2017)). A
distribution by mass is the number distribution weighted by $d^3$, so it is
sampled by number from $f(d)\,d^{-3}$. Without `min` and `max` a distribution
of unbounded support is clipped to its $10^{-9}$ and $1 - 10^{-9}$ quantiles.
`mallard check` reports each injector's mean diameter $D_{10}$ and Sauter
mean diameter $D_{32} = \langle d^3\rangle / \langle d^2\rangle$.

### Numerics

**Parcels per step.** After every accepted step, each injector emits the
parcels it owes for the part of the step within $[t_{start}, t_{end})$:
$\dot N\,\Delta t'$ plus the fraction of a parcel carried from the previous
step, whose whole part enters now and whose remainder is carried on (a
parcel due but for the rounding of the step times, within a relative
$4\epsilon$ of the time, enters now). The mean rate is therefore exact
whatever the steps, and a step the step control rejects advances no time and
injects nothing. A parcel enters at the end of the step in which it is due,
at a point drawn from the site and with its injection velocity: the entry
times are quantized to the step, so the spacing of the parcels along their
paths, not their number, carries an error of up to one step, which vanishes
as $\Delta t \to 0$.

**Uniform points.** Each injector holds the cumulative weights of its
elements (faces or cells) over every rank, ordered by global cell id and face
centroid, so it is the same on any partition. A parcel draws its element by
weight; the rank owning it places the parcel in one of the element's
simplices (a face is a fan of segments or triangles, a cell of triangles or
tetrahedra) drawn by measure, at barycentric weights from the spacings of
sorted uniform numbers, which is uniform in the simplex. In a region of
shapes, points outside the shape's signed distance are drawn again, up to
1024 times per parcel (the mean cost is the cut cells' volume over the
region's); a parcel that misses every time takes a point of the cell inside
the region found at setup, and cells the region barely touches are dropped.

**Diameters** are sampled by inverting the cumulative distribution of
$f(d)$ (by number) tabulated on 4096 intervals of $\ln d$ between the clip
bounds by the trapezoidal rule, linear in $\ln d$ within an interval. The
moments that set the rate from `mass_flow` come from the same table, so the
mean mass flow of the sampled parcels is the one given.

**Settings of expressions.** A `rate` (or `mass_flow`) that is an
expression of $t$ owes $\int_{t'_0}^{t'_1} \dot N(t)\,dt$ over the part of
the step within $[t_{start}, t_{end})$, by adaptive Simpson quadrature with
Richardson's correction: the step is split into 4 panels, and an interval is
bisected while its two halves' Simpson estimates differ from its own by more
than 15 times its share of the tolerance $\max(10^{-7},
10^{-10}\,|N_{step}|)$ parcels, at most 30 times and within 2048 evaluations
a step. The error per step is then within the tolerance for a rate with a
bounded fourth derivative over the step, and a jump is located by bisection
to within $\dot N_{jump}\,\Delta t / 2^{32}$ parcels, so over the run the
count stays within one parcel of the integral; a pulse narrower than the
initial sampling (an eighth of a step) can be missed. Every rank integrates
the same intervals in the same order, so the counts are the same on any rank
count. The other settings are evaluated for each parcel at its point and the
time of the end of its step; a size distribution whose parameters are
expressions is inverted for that parcel as the table of numbers above, by the
trapezoidal rule on $32 \times 32$ cells of $\ln d$ (first over
$[\ln X - 18, \ln X + 9]$ for the default bounds, then between the bounds),
summed by blocks so that the inversion revisits one block. An invalid value
keeps the parcel out and is reported at the next check.

**Random numbers.** Draw $n$ of parcel $i$ of injector $j$ is a counter-based
hash of (`seed`, $j$, $i$, $n$), SplitMix64's finalizer chained over the key
([Steele, Lea & Flood 2014](../references.md#steele-2014)), uniform in
$[0, 1)$ with 53 random bits. A parcel's numbers depend only on its count
within its injector: not on the rank, the thread, the order of kernels or
where the steps fall. Every rank draws every parcel's element and only its
owner places it, so the same particles enter, with ids in order of
injection, on any rank count; there is no generator state to save, and
restart files carry each injector's count and carried fraction and the next
id, so a restarted run continues the injection bit for bit. The four kernels
of a step's injection (the counts, the local parcels, the free slots, the
insertion of the $k$-th local parcel into the $k$-th free slot) have fixed
sizes and are captured in the step graph. By default the capacity holds the
seeds plus $\lceil\dot N\,(t_{end} - t_{start})\rceil + 1$ parcels per
injector up to the end of the run; parcels that find no free slot are counted
and reported.
