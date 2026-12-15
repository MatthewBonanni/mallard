# Chemistry and radiation

This chapter gives the chemical source terms $\dot\omega_k$ of eq. (2) of [Governing equations](governing_equations.md#conservation-laws), the
reactor equations they drive, and the optically thin radiation model. The
stiff integrator that advances the reactors and the operator splitting that
couples them to the flow are in [Time integration](time_integration.md#splitting-within-a-step). Chemistry needs
a gas mixture ([Thermodynamics and transport of mixtures](thermodynamics_transport.md)) and a `[chemistry]`
table. Usage: [Thermochemistry](../guide/thermochemistry.md); measured
splitting errors: [Numerical studies](../numerics/overview.md#time-step).

## Finite-rate kinetics

Mallard reads the reactions of a Cantera YAML phase and evaluates them as
Cantera does ([Kee, Coltrin & Glarborg 2003](../references.md#kee-coltrin-glarborg-2003);
`src/chemistry/kinetics.h`), in SI units with kmol, in double precision.
With concentrations $C_k = \rho Y_k/W_k$, reaction $j$ with reactant and
product stoichiometric coefficients $\nu'_{kj}$, $\nu''_{kj}$ has the rate of
progress

$$
\begin{equation}
q_j = k_{f,j}\prod_k C_k^{\,o_{kj}} \;-\; k_{r,j}\prod_k C_k^{\,\nu''_{kj}},
\label{eq:finite-rate-kinetics-1}
\end{equation}
$$

with forward orders $o_{kj} = \nu'_{kj}$ unless the mechanism gives other
(possibly non-integer) orders. The production rates and the heat release
rate are

$$
\begin{equation}
\dot\omega_k = W_k\sum_j \left(\nu''_{kj} - \nu'_{kj}\right) q_j, \qquad
\dot\omega_T = -\sum_k h_k\,\dot\omega_k.
\label{eq:finite-rate-kinetics-2}
\end{equation}
$$

### Rate constants

The basic form is the modified Arrhenius law,

$$
\begin{equation}
k(T) = A\,T^{b}\exp\left(-\frac{E_a}{R_u T}\right).
\label{eq:rate-constants-1}
\end{equation}
$$

Depending on the reaction type, $k_{f,j}$ is

- **elementary**: eq. $\eqref{eq:rate-constants-1}$;
- **three-body**: eq. $\eqref{eq:rate-constants-1}$ times $[M] = \sum_k \epsilon_{kj} C_k$, with
    efficiency 1 unless the mechanism gives another (this multiplies both
    directions);
- **falloff**: with $k_0$ and $k_\infty$ the low- and high-pressure limits
    (each eq. $\eqref{eq:rate-constants-1}$) and the reduced pressure $P_r = k_0[M]/k_\infty$,

    $$
    \begin{equation}
    k_f = k_\infty\,\frac{P_r}{1 + P_r}\,F(T, P_r),
    \label{eq:rate-constants-2}
    \end{equation}
    $$

    where $F = 1$ (Lindemann), or Troe's form
    ([Gilbert, Luther & Troe 1983](../references.md#gilbert-luther-troe-1983)),

    $$
    \begin{equation}
    \begin{aligned}
    F_\mathrm{cent} &= (1 - \alpha)\,e^{-T/T_3} + \alpha\,e^{-T/T_1} + e^{-T_2/T}, \\
    \log_{10} F &= \frac{\log_{10} F_\mathrm{cent}}{1 + \left(\dfrac{\log_{10}P_r + c}{n - 0.14\,(\log_{10}P_r + c)}\right)^2},
    \qquad c = -0.4 - 0.67\log_{10}F_\mathrm{cent}, \quad n = 0.75 - 1.27\log_{10}F_\mathrm{cent},
    \end{aligned}
    \label{eq:rate-constants-3}
    \end{equation}
    $$

    where a term is dropped when its $T_3$, $T_1$ or $T_2$ is absent, or the SRI form
    ([Stewart, Larson & Golden 1989](../references.md#stewart-larson-golden-1989)),

    $$
    \begin{equation}
    F = d\left(a\,e^{-b/T} + e^{-T/c}\right)^{X} T^{e}, \qquad X = \frac{1}{1 + (\log_{10}P_r)^2};
    \label{eq:rate-constants-4}
    \end{equation}
    $$

- **PLOG**: $\ln k$ interpolated linearly in $\ln p$ between the two
    bracketing pressures of the table (the rates given at one pressure are
    summed), and held constant beyond its ends;
- **Chebyshev**: $\log_{10}k = \sum_{t}\sum_{q}\alpha_{tq}\,\phi_t(\tilde T)\,\phi_q(\tilde p)$
    with Chebyshev polynomials $\phi$ of the reduced variables
    $\tilde T = (2T^{-1} - T_\mathrm{min}^{-1} - T_\mathrm{max}^{-1})/(T_\mathrm{max}^{-1} - T_\mathrm{min}^{-1})$
    and $\tilde p = (2\ln p - \ln p_\mathrm{min} - \ln p_\mathrm{max})/(\ln p_\mathrm{max} - \ln p_\mathrm{min})$.

PLOG and Chebyshev reactions use the pressure $p = R_u T\sum_k C_k$.

### Reverse rates

Reversible reactions take $k_{r,j} = k_{f,j}/K_{c,j}$, with the equilibrium
constant from the molar standard Gibbs energies $\hat g_k^\circ = W_k(h_k - T s_k^\circ)$ of eq. (1) of [Thermodynamics and transport of mixtures](thermodynamics_transport.md#species-thermodynamics),

$$
\begin{equation}
K_{c,j} = \exp\left(-\sum_k \Delta\nu_{kj}\frac{\hat g_k^\circ}{R_u T}\right)\left(\frac{p_\mathrm{atm}}{R_u T}\right)^{\sum_k \Delta\nu_{kj}},
\qquad \Delta\nu_{kj} = \nu''_{kj} - \nu'_{kj},
\label{eq:reverse-rates}
\end{equation}
$$

with $p_\mathrm{atm}$ = 101325 Pa, the standard state of the data.
Irreversible reactions have $k_r = 0$.

### Fractional orders

A non-integer order $0 < o < 1$ makes $C^o$ infinitely steep at $C = 0$,
which stiff integrators cannot follow. Below $C_\mathrm{reg}$
(`[chemistry] C_reg`, default $10^{-12}$ kmol/m³) the factor is replaced
by a quadratic in $x = C/C_\mathrm{reg}$ that joins $C^o$ with a continuous
slope at $C_\mathrm{reg}$ and has a bounded slope at zero:

$$
\begin{equation}
C^o \;\to\; C_\mathrm{reg}^{\,o}\,x\left((2 - o) + (o - 1)\max(x, 0)\right), \qquad C < C_\mathrm{reg}.
\label{eq:fractional-orders}
\end{equation}
$$

Other non-integer orders use $\max(C, 0)^o$.

## Reactor equations

Each cell's chemistry is an adiabatic, constant-volume reactor at its
density: over a chemistry substep $\rho$, $\rho\mathbf{u}$ and $\rho E$ are
fixed, and since $e$ includes the enthalpies of formation
([Thermodynamics and transport of mixtures](thermodynamics_transport.md#species-thermodynamics)) the
specific internal energy is constant. The state
$\mathbf{y} = (Y_1,\dots,Y_{N_s}, T)$ obeys (`ConstantVolumeReactor`,
`src/chemistry/reactor.h`)

$$
\begin{equation}
\frac{\mathrm{d}Y_k}{\mathrm{d}t} = \frac{\dot\omega_k}{\rho}, \qquad
\frac{\mathrm{d}T}{\mathrm{d}t} = -\frac{1}{\rho c_v}\sum_k e_k\,\dot\omega_k,
\label{eq:reactor-equations-1}
\end{equation}
$$

with $e_k = h_k - R_u T/W_k$ the species internal energies. The Jacobian
$\partial\mathbf{f}/\partial\mathbf{y}$ is analytical: the derivatives of
every rate of progress with respect to $T$ and to each concentration
(including those through $[M]$, $P_r$ and the pressure of PLOG and
Chebyshev reactions) are assembled by the chain rule. Mechanisms of 30
species or more whose factored Jacobian pattern fills at most 60% of the
dense matrix use a sparse LU, with the dependence on the total
concentration as a rank-one update; others a dense LU with partial
pivoting (`[chemistry] sparse` overrides the choice).

Before integrating, negative mass fractions are clipped to zero and the
composition renormalized, with $T$ recomputed at the same $e$; after it,
the mass fractions are clipped and renormalized again and $T$ follows from
the initial $e$, so energy is conserved exactly. Only the partial
densities of the cell change.

Cells are skipped where nothing would happen: a cell reacts only if
$T \ge T_\mathrm{frozen}$ (`T_frozen`, default 0) and

$$
\begin{equation}
\Delta t_\mathrm{chem}\,\max_k\left\lvert\frac{\dot\omega_k}{\rho}\right\rvert > 10^{-2}\,\mathrm{atol}
\label{eq:reactor-equations-2}
\end{equation}
$$

at its current state, with $\mathrm{atol}$ the absolute tolerance of the
mass fractions ([Time integration](time_integration.md#stiff-integration-rodas)).

## Optically thin radiation

`[radiation]` (gas mixtures) adds the optically thin radiative loss of the
TNF workshop model ([Barlow et al. 2001](../references.md#barlow-2001);
[Grosshandler 1993](../references.md#grosshandler-1993);
`src/chemistry/radiation.h`) to the energy equation, as a sink in the
flow's right-hand side evaluated at every stage:

$$
\begin{equation}
s_E = -4\,\sigma_{SB}\,\kappa_P\left(T^4 - T_\mathrm{amb}^4\right), \qquad
\kappa_P = \sum_{i} p_i\,a_{P,i}(T), \qquad p_i = \frac{\rho Y_i}{W_i}\frac{R_u T}{p_\mathrm{atm}},
\label{eq:optically-thin-radiation-1}
\end{equation}
$$

with $\sigma_{SB}$ the Stefan-Boltzmann constant, $T_\mathrm{amb}$ =
`T_ambient` (default 300 K), $p_i$ the partial pressures in atm and
$a_{P,i}$ the Planck-mean absorption coefficients (1/(m atm)) of the
radiating species present in the mechanism (H2O, CO2, CO and CH4, or those
listed in `species`), fitted to RADCAL over 300-2500 K:

$$
\begin{equation}
\begin{aligned}
a_{P,\mathrm{H_2O}} &= \textstyle\sum_{m=0}^{5} c_m z^m, \quad z = 1000\,\mathrm{K}/T, &
c &= (-0.23093,\ -1.12390,\ 9.41530,\ -2.99880,\ 0.51382,\ -1.86840\times10^{-5}), \\
a_{P,\mathrm{CO_2}} &= \textstyle\sum_{m=0}^{5} c_m z^m, &
c &= (18.741,\ -121.310,\ 273.500,\ -194.050,\ 56.310,\ -5.8169), \\
a_{P,\mathrm{CO}} &= \textstyle\sum_{m=0}^{4} c_m T^m, \quad T \le 750\,\mathrm{K}: &
c &= (4.7869,\ -0.06953,\ 2.95775\times10^{-4},\ -4.25732\times10^{-7},\ 2.02894\times10^{-10}), \\
 & \phantom{=} \quad T > 750\,\mathrm{K}: &
c &= (10.09,\ -0.01183,\ 4.7753\times10^{-6},\ -5.87209\times10^{-10},\ -2.5334\times10^{-14}), \\
a_{P,\mathrm{CH_4}} &= \textstyle\sum_{m=0}^{4} c_m T^m, &
c &= (6.6334,\ -0.0035686,\ 1.6682\times10^{-8},\ 2.5611\times10^{-10},\ -2.6558\times10^{-14}),
\end{aligned}
\label{eq:optically-thin-radiation-2}
\end{equation}
$$

with $T$ in kelvin. The gas neither absorbs radiation from elsewhere nor
scatters it: the model suits small, optically thin flames.
