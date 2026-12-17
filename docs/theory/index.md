# Theory manual

The equations Mallard solves and the methods it solves them with, as
implemented on `main`: every model and scheme of the solver, with the
formulas, constants and defaults of the source code it cites. The
[user guide](../guide/input_files.md) explains how to use them;
[Numerical studies](../numerics/overview.md) collects measured stability
limits, accuracy studies and known limitations; the
[verification manual](../verification/index.md) measures the order of
accuracy of every method, from the convergence tests; the sources are in
[References](../references.md).

## Chapters

### Part I: the continuous model

1. [Governing equations](governing_equations.md): the compressible
    Navier-Stokes equations, the single-gas constitutive laws, and the
    axisymmetric form.
2. [Thermodynamics and transport of mixtures](thermodynamics_transport.md):
    thermally perfect mixtures, mixture-averaged transport, and thermal
    diffusion.
3. [Chemistry and radiation](chemistry_radiation.md): finite-rate kinetics,
    the reactor equations, and optically thin radiation.
4. [Tabulated chemistry: flamelet/progress variable](flamelet.md): the
    transported mixture fraction and progress variable, the table and its
    lookup, the compressible thermodynamics, transport, the source of the
    progress variable, and the subgrid variance of the mixture fraction.
5. [Large-eddy simulation](les.md): the filtered equations, SGS models,
    the dynamic procedure, thickened flames, the partially stirred reactor,
    and precursor inflow.
6. [Wall models](wall_models.md): wall-modeled LES and the equilibrium
    ODE and Griffin-Fu-Moin models.
7. [Lagrangian particles](particles.md): tracers and solid particles, the
    drag laws with their Reynolds, Mach and Knudsen number dependence, the
    pressure-gradient, added-mass, and Saffman lift forces, heat transfer,
    walls and other boundaries; their discretization is in
    [Numerical methods for particles](../numerics/particles.md).

### Part II: the discretization, in the order a step assembles it

1. [Finite-volume discretization and reconstruction](finite_volume.md):
    face quadrature, curved boundaries, MUSCL, TENO-E, and the gradients of
    the viscous terms.
2. [Numerical fluxes](fluxes.md): the Riemann solvers, the hybrid
    central-upwind flux, the frozen surrogates of mixtures, double flux,
    species fluxes, and viscous fluxes.
3. [Boundary conditions and sources](boundaries_sources.md): exterior
    states, stagnation and mass-flow inlets, characteristic boundaries,
    synthetic inflow turbulence, the wall models' exchange point and
    coupling, body forces, and sponges.
4. [Time integration](time_integration.md): Runge-Kutta methods, the time
    step, the order of operations within a step, Strang and SIMPLER
    splitting, and the RODAS and BDF integrators of the chemistry.
5. [Conjugate heat transfer](conjugate_heat_transfer.md): conduction in
    solid zones, its implicit BDF2 discretization, and the flux-continuous
    coupling to the flow.

## Notation

- $\rho$, $\mathbf{u}$, $p$, $T$: density, velocity, pressure, temperature
- $e$, $E$, $h$, $H$: specific internal energy, total energy $e + \tfrac12\lvert\mathbf{u}\rvert^2$, enthalpy $e + p/\rho$, total enthalpy $E + p/\rho$
- $a$, $\gamma$, $M$: sound speed, ratio of specific heats, Mach number
- $R$, $R_u$: specific and universal gas constants
- $Y_k$, $X_k$, $C_k$, $W_k$, $\overline{W}$: mass and mole fractions, concentration $\rho Y_k/W_k$, molar mass of species $k$ and of the mixture
- $\dot\omega_k$, $\dot\omega_T$: mass production rate of species $k$, heat release rate
- $\mu$, $\lambda$, $D_k$, $D_k^T$: viscosity, thermal conductivity, mixture-averaged and thermal diffusion coefficients
- $\boldsymbol{\tau}$, $\mathbf{q}$, $\mathbf{j}_k$: viscous stress, heat flux, diffusive mass flux of species $k$
- $\mathbf{U}$, $\mathbf{W}$: conservative variables, primitive variables $[\rho, \mathbf{u}, p]$
- $\mathbf{F}$, $\mathbf{F}^v$, $\mathbf{S}$, $\hat{\mathbf{F}}$: convective and viscous fluxes, sources, numerical flux
- $\Omega_i$, $\lvert\Omega_i\rvert$, $\mathbf{x}_i$, $\overline{\mathbf{U}}_i$: cell $i$, its volume, centroid and cell average
- $f$, $A_f$, $\mathbf{n}_f$: face, its area, its unit normal from its first (left, L) cell to its second (right, R)
- $\mathbf{x}_{f,q}$, $w_{f,q}$: face quadrature points and weights
- $\Delta t$, $\mathrm{CFL}$: time step, Courant number
- $\Delta$, $\mu_t$, $\nu_t$, $Pr_t$, $Sc_t$: LES filter width, eddy viscosity (dynamic and kinematic), turbulent Prandtl and Schmidt numbers
- $\tau_w$, $q_w$, $u_\tau$, $y^+$: wall shear stress, heat flux into the fluid at the wall, friction velocity, wall units
- $F$, $\mathcal{E}$, $\Omega$: thickening factor, efficiency and flame sensor of the thickened flame model
- $\mathbf{x}_p$, $\mathbf{v}$, $d$, $\rho_p$, $\tau$, $Re_p$, $St$: particle position, velocity, diameter, material density, relaxation time, Reynolds number and Stokes number

Vectors and tensors are bold; $\delta_{ij}$ is the Kronecker delta and
$S_{ij} = \tfrac12(\partial_j u_i + \partial_i u_j)$ the strain rate.
Units are SI. The LES chapter alone distinguishes filtered quantities
($\overline{\phi}$, and Favre-filtered $\widetilde{\phi}$); elsewhere
filter symbols are dropped. Equations are numbered within each chapter.
