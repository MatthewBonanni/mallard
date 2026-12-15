# Thermochemistry

Gas mixtures carry one mass fraction per species of a mechanism, with
thermally perfect thermodynamics, mixture-averaged (or simpler) transport,
finite-rate chemistry and optically thin radiation. All of it is in double
precision in every build, on CPUs and GPUs.

## Gas models

A case chooses one of five gas models with the keys below; `mallard list models` lists them (with
`--format json`, schema `mallard-gas-models`, for front ends that offer the choice), and
`mallard list models input.toml` marks the one a case chooses.

| Model | Sets | Requires | Removes |
|---|---|---|---|
| `perfect`: perfect gas | `physics.gas = "perfect"` | | `physics.mechanism`, `physics.table`, `[chemistry]`, `[radiation]` |
| `frozen`: frozen mixture | `physics.gas = "mixture"` | `physics.mechanism` | `physics.table`, `physics.units`, `[chemistry]` |
| `finite_rate`: finite-rate chemistry | `physics.gas = "mixture"`, `chemistry.enabled = true` | `physics.mechanism` | `physics.table`, `physics.units` |
| `flamelet`: flamelet table (FPV or FPI) | `physics.gas = "flamelet"` | `physics.table` | `physics.mechanism`, `physics.units`, `[chemistry]`, `[radiation]` |
| `frozen_flamelet`: frozen flamelet table | `physics.gas = "flamelet"`, `chemistry.enabled = false` | `physics.table` | `physics.mechanism`, `physics.units`, `[chemistry]` (before setting `enabled`), `[radiation]` |

A mixture with `chemistry.enabled = false` is frozen too, and a flamelet table with it is inert: its source of `C`
is dropped ([inert flamelet runs](flamelet.md#inert-runs)). Switching a case's model this way leaves the rest of its
input as it is: keys only the old model reads (a perfect gas's `gamma`, a mixture's compositions) are then unused,
and `mallard check` lists them.

## Gas mixtures

```toml
[physics]
type = "navier_stokes"          # or "euler": no transport
gas = "mixture"
mechanism = "../../mechanisms/h2o2.yaml"
# phase = "ohmech"              # default: the file's first phase
transport = "mixture_averaged"  # navier_stokes only

[initialize]
type = "constant"
u = [0.0, 0.0]
p = 101325.0
T = 300.0
X = { H2 = 2.0, O2 = 1.0, N2 = 3.76 }   # mole fractions, normalized
```

*Used in:*
[`droplet_turbulence`](https://matthewbonanni.github.io/mallard/docs/examples/#droplet-turbulence),
[`methane_spray`](https://matthewbonanni.github.io/mallard/docs/examples/#methane-spray),
[`volvo_bluff_body`](https://matthewbonanni.github.io/mallard/docs/examples/#volvo-bluff-body),
[`flame_turbulence`](https://matthewbonanni.github.io/mallard/docs/examples/#flame-turbulence),
[`h2_ignition`](https://matthewbonanni.github.io/mallard/docs/examples/#h2-ignition)
and [more](https://matthewbonanni.github.io/mallard/docs/examples/).

| Key | Default | Meaning |
|---|---|---|
| `gas` | `"perfect"` | `mixture` for a thermally perfect mixture; then no `gamma`, `p_ref`, `T_ref`, `rho_ref` |
| `mechanism` | required | A [Cantera YAML](https://cantera.org/stable/yaml/index.html) file |
| `phase` | first phase | Phase of the file to use |
| `transport` | `"mixture_averaged"` | `mixture_averaged`, `unity_lewis` or `constant_lewis` (`navier_stokes` only) |
| `lewis` | 1 for all | `constant_lewis`: Lewis numbers by species, e.g. `{ H2 = 0.3, H = 0.18 }` |
| `soret` | `false` | `mixture_averaged`: thermal diffusion (the Soret effect) |

**Mechanisms.** `mechanisms/` holds H2/O2 (`h2o2.yaml`, 10 species), GRI-Mech
3.0 (`gri30.yaml`, 53), FFCM-2 (`ffcm2.yaml`, 96, C0-C4; `ffcm2_9999K.yaml` has
its thermo refitted to 9999 K for high temperatures), two-step propane and methane mechanisms for LES,
helium-air for shock-bubble runs, air to 20,000 K (NASA-9, thermo only) and a
100-species n-dodecane mechanism; its README lists them. FFCM-2
([Zhang et al. 2023](../references.md#ffcm2-2023)) is the recommended mechanism
for methane and the other C0-C4 fuels; GRI-Mech 3.0 is kept as the standard
reference that earlier results are pinned to. Chemkin files convert
with Cantera's `ck2yaml`. Species thermodynamics may be NASA-7, NASA-9 or
constant-cp; reactions may be elementary, three-body, falloff (Lindemann,
Troe, SRI), pressure-dependent Arrhenius (PLOG) and Chebyshev, with
non-integer reactant orders.

**Compositions.** Everywhere a state is given (`[initialize]`, `inlet_state` (also with `nscbc`), `inlet_stagnation` and
`inlet_mass_flow` boundaries, sponges, `mallard reactor`), give exactly one of `X`
(mole fractions) or `Y` (mass fractions), as a table by species; listed values
are normalized and unlisted species are zero. Analytical initial conditions
and inflows take expressions per species, and `balance = "N2"` gives one
species the rest (`1 - sum`) instead of normalizing:

```toml
[initialize]
type = "analytical"
Y = { H2 = "x < 0.5 ? 0.028 : 0.0", O2 = "x < 0.5 ? 0.226 : 0.233" }
balance = "N2"
```

**Transport.** With `navier_stokes`, species diffuse along mole-fraction
gradients with a correction velocity (the diffusive mass fluxes sum to zero)
and carry their enthalpy; viscosity and conductivity follow the mixture rules
(Wilke, Mathur), as Cantera's mixture-averaged model. The face gradients
are least-squares ones, second order; with TENO of order 4 or more,
`viscous_gradients = "reconstruction"` takes them from the TENO polynomials
instead (see [Numerics: viscous gradients](numerics.md#viscous-gradients)).

| `transport` | Diffusion coefficients | When |
|---|---|---|
| `mixture_averaged` | Mixture-averaged, from the species' transport data | Default; differential diffusion (lean hydrogen flames) |
| `unity_lewis` | `lambda / (rho cp)` for every species | Comparisons with unity-Lewis theory or DNS |
| `constant_lewis` | `lambda / (rho cp Le_k)` | Simplified chemistry with fitted Lewis numbers |

Walls are no-slip and non-catalytic: no species crosses them, so their
species, Soret and enthalpy diffusion fluxes vanish. `wall_adiabatic`,
`wall_isothermal` and `wall_heat_flux` set the heat flux (see
[boundary conditions](boundary_conditions.md)).

### Contacts between different gases

```toml
[numerics]
double_flux = true
```

*Used in:* the multicomponent shock-tube tests.

The conservative scheme perturbs pressure at the percent level at contacts
between gases of different `cp / cv` (cold hydrogen in hot air) on coarse
meshes. `[numerics] double_flux = true` removes those oscillations: pressure
and velocity stay exactly uniform across such contacts, at the price of exact
energy conservation (about 0.2% over a multicomponent shock tube). Use it for
interfaces of very different gases (the `shock_bubble_3d` example), not for
flames.

With `convective_flux = "hybrid"`, `[numerics.hybrid] two_point = "pep"`
makes the central part pressure-equilibrium preserving: conservative, it keeps
the pressure 7-70 times closer to uniform than the default at such contacts
(the `hydrogen_slab` example: 0.3% against 44%); with `double_flux` it keeps
it uniform to round-off, which the default central part does not. It is
an input error with `[chemistry]`: it overshoots the temperature at flame fronts
([theory](../theory/fluxes.md#pressure-equilibrium-preserving-central-flux)).

## Finite-rate chemistry

```toml
[chemistry]
rtol = 1.0e-6
atol = 1.0e-10
# coupling = "simpler"   # balanced splitting, for large steps
# T_frozen = 400.0       # no chemistry below 400 K
```

*Used in:*
[`droplet_turbulence`](https://matthewbonanni.github.io/mallard/docs/examples/#droplet-turbulence),
[`methane_spray`](https://matthewbonanni.github.io/mallard/docs/examples/#methane-spray),
[`volvo_bluff_body`](https://matthewbonanni.github.io/mallard/docs/examples/#volvo-bluff-body),
[`flame_turbulence`](https://matthewbonanni.github.io/mallard/docs/examples/#flame-turbulence),
[`h2_ignition`](https://matthewbonanni.github.io/mallard/docs/examples/#h2-ignition)
and [more](https://matthewbonanni.github.io/mallard/docs/examples/).

A mixture whose mechanism has reactions reacts when the input has a
`[chemistry]` table.

Each owned cell is advanced as an adiabatic, constant-volume reactor by RODAS,
an adaptive Rosenbrock method with the analytical Jacobian (or by a BDF method,
`integrator = "bdf"`); cells whose
composition would change by less than `atol / 100` over the step are skipped.
Chemistry and flow are split:

![Time line of one step with Strang and with SIMPLER splitting](../images/guide/splitting-light.svg#gh-light-mode-only)
![Time line of one step with Strang and with SIMPLER splitting](../images/guide/splitting-dark.svg#gh-dark-mode-only)

- **Strang** (default): half a step of chemistry, a step of flow, another half
  step of chemistry. Its splitting error binds before the CFL condition in
  detonations: the 1D CJ detonation keeps its induction length within 5% up to
  `cfl = 0.35`.
- **SIMPLER** (`coupling = "simpler"`, Wu, Ma & Ihme 2019): the chemistry
  integrates over the whole step with the flow's right-hand side as a constant
  source, so steady flames stay exactly steady at any step; the detonation's
  induction length stays within 5% at `cfl = 1.0`
  ([verification](https://matthewbonanni.github.io/mallard/validation/#simpler)).
  Not with `fuse_half_steps`, `double_flux` or the `hybrid` flux.

| Key | Default | Meaning |
|---|---|---|
| `enabled` | `true` | `false` keeps the mixture frozen |
| `coupling` | `"strang"` | `strang` or `simpler` |
| `rtol`, `atol` | 1e-6, 1e-10 | Integrator tolerances (relative on Y and T, absolute on Y) |
| `max_steps` | 100000 | Sub-steps allowed per cell and call; more stop the run |
| `T_frozen` | 0 | No chemistry in cells below this temperature |
| `explicit_step` | `false` | First try one explicit step (no Jacobian, no factorization) in cells whose chemistry is not stiff over the call, kept only where it passes RODAS's error test; results change within the tolerances. Faster for flames of detailed mechanisms at small time steps (H2/air: chemistry 1.8 times faster); a cell whose step failed stops trying it while it stays stiff, so cases where most cells are (`flame_3d`) run as fast as without it. The H2/air examples where it takes at least 5% off the step set it (chemistry 1.4 to 1.8 times faster on CPUs, validation unchanged); detonations and GRI-3.0 flames gain nothing ([measurements](../design/chemistry.md#explicit-steps-in-the-examples-issue-1090)) |
| `fuse_half_steps` | `true` | Strang: one chemistry call per step, the closing half step fused with the next opening one; output still shows the state at the step's end, and results do not depend on output or restarts. `false` takes the two half steps separately |
| `C_reg` | 1e-12 | Concentration [kmol/m³] below which orders between 0 and 1 are regularized; 1e-10 speeds up trace-fuel burnout at a small cost in accuracy |
| `load_balance` | `false` | MPI: move chemistry work from loaded to idle ranks, bitwise the same results ([performance](performance.md#chemistry-load-balancing)) |
| `sparse` | automatic | Sparse LU (`true`) or dense (`false`); automatic picks sparse from 30 species when it pays (GRI-3.0 and larger) |
| `lanes` | 0 (automatic) | GPU lanes per cell; automatic: a warp per cell from 16 species |
| `integrator` | `"rosenbrock"` | `rosenbrock` (RODAS) or `bdf`: variable-order BDF reusing its Jacobian over many sub-steps; 1.0-1.7 times RODAS's throughput on large mechanisms, most at small time steps. Less accurate than RODAS at the same `atol` where trace species matter: lower `atol` (e.g. `1e-14`) for ignition with it |

`explicit_step` pays where the reacting cells are not stiff over a step, as
in H2/air flames, and costs little where they are, as in CH4/air with
GRI-3.0 (2 CPU threads; [design notes](../design/chemistry.md#explicit-steps-for-non-stiff-cells-issue-298)):

![Cells that keep, fail and skip the explicit step across 1D H2/air and CH4/air flames, and the chemistry time per step of 2D wrinkled flames without and with explicit steps](../images/guide/chemistry_explicit_step-light.svg#gh-light-mode-only)
![Cells that keep, fail and skip the explicit step across 1D H2/air and CH4/air flames, and the chemistry time per step of 2D wrinkled flames without and with explicit steps](../images/guide/chemistry_explicit_step-dark.svg#gh-dark-mode-only)

`integrator = "bdf"` needs a lower `atol` than RODAS for the same ignition
delays, and gains throughput at small time steps
([design notes](../design/chemistry.md#bdf-integrator-issue-143)):

![Largest ignition-delay error and throughput of RODAS and BDF against atol, for H2/air (h2o2) and CH4/air (GRI-3.0), at dt = 1e-8 and 1e-6 s](../images/guide/chemistry_bdf-light.svg#gh-light-mode-only)
![Largest ignition-delay error and throughput of RODAS and BDF against atol, for H2/air (h2o2) and CH4/air (GRI-3.0), at dt = 1e-8 and 1e-6 s](../images/guide/chemistry_bdf-dark.svg#gh-dark-mode-only)

Output variables: `HRR` (heat release rate, W/m³), `OMEGA_<species>`
(production rates), `CHEM_COST` (sub-steps of each cell in the last step).
Restart files carry each cell's last sub-step, so restarts repeat an
uninterrupted run exactly. The progress rows show the share of cells advanced
and the most sub-steps of any cell.

Pitfalls:

- **Time step.** With Strang splitting, detonations need `cfl` of about 0.35;
  flames are insensitive (speed unchanged to 0.001% between 0.2 and 1.0).
- **Ignition from a cold start** needs no special treatment, but `T_frozen`
  saves the work of cold fresh gas in large runs.
- **Large mechanisms on GPUs** are memory-bound: see
  [Performance](performance.md#chemistry) for cells per second up to 1268
  species.

## Radiation

```toml
[radiation]
model = "optically_thin"
T_ambient = 300.0
# species = ["H2O", "CO2"]
```

*Used in:*
[`flame_vortex_quenching`](https://matthewbonanni.github.io/mallard/docs/examples/#flame-vortex-quenching).

Optically thin radiative heat loss (the TNF workshop model):
`q = 4 sigma sum_i p_i a_i(T) (T^4 - T_ambient^4)`, with Planck-mean
absorption coefficients of H2O, CO2, CO and CH4. It holds for small, lean or
diluted flames, which emit but barely absorb. It needs no `[chemistry]` and
outputs `QRAD` [W/m³].

| Key | Default | Meaning |
|---|---|---|
| `model` | `"optically_thin"` | The only model |
| `T_ambient` | 300 | Background temperature [K] |
| `species` | those of H2O, CO2, CO, CH4 in the mechanism | Radiating species |

Cantera's `radiation_enabled` flames are `species = ["H2O", "CO2"]` with
`T_ambient = 0` ([benchmark](https://matthewbonanni.github.io/mallard/validation/#radiation)).

## 0D reactors: `mallard reactor`

```toml
# examples/h2_ignition/input.toml
[physics]
gas = "mixture"
mechanism = "../../mechanisms/h2o2.yaml"

[reactor]
T = 1200.0
p = 101325.0
X = { H2 = 2.0, O2 = 1.0, N2 = 3.76 }
end_time = 2.0e-4
output_interval = 1.0e-6

[chemistry]
rtol = 1.0e-6
atol = 1.0e-10
```

*Used in:*
[`h2_ignition`](https://matthewbonanni.github.io/mallard/docs/examples/#h2-ignition),
[`autoignition_2d`](https://matthewbonanni.github.io/mallard/docs/examples/#autoignition-2d).

`mallard reactor` integrates one adiabatic, constant-volume reactor with the
solver's own chemistry, and writes `t`, `T`, `p` and the mass fractions as
CSV. Use it to check a mechanism and tolerances before a run, or to get an
ignition delay.

```sh
cd examples/h2_ignition
../../build/src/mallard reactor -i input.toml    # writes reactor.csv, prints the ignition delay
```

![Temperature and mass fractions of the constant-volume ignition of stoichiometric H2/air at 1200 K](../images/guide/ignition-light.svg#gh-light-mode-only)
![Temperature and mass fractions of the constant-volume ignition of stoichiometric H2/air at 1200 K](../images/guide/ignition-dark.svg#gh-dark-mode-only)

*`examples/h2_ignition` with `mallard reactor`: the ignition delay (maximum of
dT/dt) is 44.2 µs, as Cantera's
([benchmark](https://matthewbonanni.github.io/mallard/validation/#ignition)).*

| `[reactor]` key | Default | Meaning |
|---|---|---|
| `type` | `"constant_volume"` | The only type |
| `T`, `p` | required | Initial temperature [K] and pressure [Pa] |
| `X` or `Y` | required | Initial composition |
| `end_time` | required | Integration time [s] |
| `output_interval` | `end_time / 100` | Time between CSV rows |
| `output` | `"reactor.csv"` | CSV file |

A `[benchmark]` table turns the run into a chemistry benchmark: states sampled
along the reactor's trajectory, replicated over many cells and advanced by the
solver's chemistry kernels, which prints cells per second (see
`benchmarks/README.md`; keys `cells`, `samples`, `dt`, `repeats`,
`igniting_fraction`, `lanes`, `threads`, `shared`, `bin_by_cost`, `output`;
`[chemistry]` `explicit_step` and `T_frozen` apply as in the solver).

## Flame speed and thickness

`mallard post flame` measures a premixed flame, planar on average, in a run's
snapshots or restart files:

```sh
mallard post flame solut/flame.vtkhdf --reference-speed 2.33237
```

For each snapshot it averages the state over the directions normal to
`--direction` (default `x`; cells weighted by volume) into a profile, with the
fresh gas at its colder end, and reports:

| Column | Meaning |
|---|---|
| `X_F` | Flame position: where T is midway between the fresh temperature T_u (at the colder end) and the burnt temperature T_b: the peak temperature, or `--burnt-temperature` |
| `DELTA_T` | Thermal thickness (T_b − T_u) / max \|dT/dx\| |
| `DTDX_MAX` | max \|dT/dx\|, between neighbouring rows |
| `S_C` | Consumption speed −∫ ω_k dx / (ρ_u (Y_k,u − Y_k,b)) of the deficient reactant k: in a steady flame the flame speed, in any frame |
| `S_D` | Displacement speed: the speed of `X_F` relative to the fresh gas |

![The last profile of the premixed flame tutorial with what post flame reads from it: the fresh temperature T_u at the colder end and the peak T_b, the flame position x_f where T is midway between them, the tangent at the steepest gradient whose span from T_u to T_b is delta_T, and the consumption of H2 whose integral gives S_c](../images/guide/post_flame_profile-light.svg#gh-light-mode-only)
![The last profile of the premixed flame tutorial with what post flame reads from it: the fresh temperature T_u at the colder end and the peak T_b, the flame position x_f where T is midway between them, the tangent at the steepest gradient whose span from T_u to T_b is delta_T, and the consumption of H2 whose integral gives S_c](../images/guide/post_flame_profile-dark.svg#gh-dark-mode-only)

The production rates ω_k are the run's own: the `OMEGA_*` fields of snapshots
that hold them with `T`, `RHO`, the velocity and `Y_*` (read on the mesh
alone), else computed from each stored state by the case's `[chemistry]`
(restart files, snapshots of the state). Unless `--species` names it, k
follows from the equivalence ratio φ = (2 C + H/2) / O of the fresh gas's
atoms: the fuel when φ ≤ 1.01 (H2 of a lean or stoichiometric H2/air flame),
else the oxidizer (O2 of a rich one); of several, the one the flame depletes
most relative to its fresh mass fraction. The summary averages `S_C`,
`DELTA_T` and `DTDX_MAX` over the last third of the series and fits `X_F` over
its last half for `S_D`; choose the
snapshots of a settled flame with `--times`. The table, with a row per
snapshot, goes to `flame/flame.csv` (`-o`, `--name`); `--format json` gives the
report to scripts.

![S_c and S_d of every snapshot of the premixed flame tutorial against time: both settle on Cantera's flame speed after the start from a tanh profile; the summary averages S_c over the last third of the series and fits x_f over its last half](../images/guide/post_flame_speeds-light.svg#gh-light-mode-only)
![S_c and S_d of every snapshot of the premixed flame tutorial against time: both settle on Cantera's flame speed after the start from a tanh profile; the summary averages S_c over the last third of the series and fits x_f over its last half](../images/guide/post_flame_speeds-dark.svg#gh-dark-mode-only)

*The [premixed flame tutorial](../tutorials/premixed_flame.md) at φ = 1, 300 cells, four flame times
(`python tools/docs/post_flame.py`).*

`DELTA_T` depends on T_b. The burnt gas of a short domain is often still below
its adiabatic equilibrium temperature, so with the peak as T_b the thickness
falls short of a reference flame's while the slope agrees: in the premixed
flame tutorial the burnt gas reaches 2231 K against Cantera's 2379 K, and
`DELTA_T` is 6.7% below Cantera's thickness while max |dT/dx| is within 0.6%:
the gap is the burnt gas's, not the flame's. Compare `DTDX_MAX`, or give the
reference's T_b with `--burnt-temperature` (`2379.43` there brings `DELTA_T`
within 0.6% of Cantera's).

On a mesh whose cells do not line up in rows normal to `--direction`, each
cell is a row of its own and the profile is not a flame's: the command is for
strips and channels (the
[premixed flame tutorial](../tutorials/premixed_flame.md), `flame_2d`). Every
option: [`mallard post flame --help`](cli.md#mallard-post-flame).

## Flames in steady turbulence

Turbulence in a closed box decays: in the DNS of `examples/flame_turbulence`
(`input.toml`) the flame meets u′ = 2.1 S<sub>L</sub>, and less with every
eddy turnover, so its turbulent flame speed never settles. Fed through an
inlet, turbulence of a fixed u′ and integral length reaches the flame for as
long as the run lasts. `examples/flame_turbulence/synthetic_inflow.toml` is
that flame with the fresh gas entering through an `inlet_state` with
[synthetic turbulence](boundary_conditions.md#synthetic-turbulence-turbulence)
and the burnt gas leaving through an `outlet_pressure`, both with `nscbc`:

```toml
# examples/flame_turbulence/synthetic_inflow.toml (3D build)
[[boundaries]]
name = "left"
type = "inlet_state"
u = [5.0, 0.0, 0.0]          # fixed: see "The mean inflow" below
p = 101325.0
T = 300.0
X = { H2 = 0.29586, O2 = 0.14793, N2 = 0.55621 }
nscbc = { L = 0.008451577905790990 }

[boundaries.turbulence]
reynolds_stress = [23.7169, 23.7169, 23.7169, 0.0, 0.0, 0.0]   # u' = 4.87 m/s = 2.1 S_L
length_scale = 8.0e-4                                          # l_t = 2.4 delta_L
solenoidal = true

[[boundaries]]
name = "right"
type = "outlet_pressure"
p = 101325.0
nscbc = { L = 0.008451577905790990 }
```

The fresh gas also starts with turbulence of the same u′ and l<sub>t</sub>
(`turbulence` of an `[[initialize.regions]]` entry over the fresh gas), so the
flame is wrinkled from the first step instead of after the inflow's transit
from the inlet. The same input without the `[boundaries.turbulence]` table is
the flame in decaying turbulence.

**u′ and the length scale, independently.** `reynolds_stress` sets u′
(R<sub>ii</sub> = u′²; anisotropic or sheared turbulence by the other entries)
and `length_scale` the integral length (one number, one per direction, or one
list per component); neither changes the geometry or the other. Change the
initial region's `intensity` and `length_scale` with them. `solenoidal = true`
makes the inflow's fluctuations divergence-free, so that all of
`reynolds_stress` enters the flow: the default digital filter's are not, and
the flow keeps only their solenoidal part, half their energy in 2D and two
thirds in 3D. On this inlet without a flame (2D, 10 cells per l<sub>t</sub>,
mean over 0.5-1 ms), the v′ left 0.5-2 mm in is 0.79-0.91 of the inlet's at
u′ = 0.1 u<sub>in</sub> with `solenoidal = true` and 0.43-0.65 without; at the
example's u′ ≈ u<sub>in</sub>, 0.78-1.16 against 0.51-0.63. At u′ ≈ u<sub>in</sub>
the eddies also turn over (l<sub>t</sub> / u′ = 0.16 ms) within their transit
from the inlet, and decay on the way as any unforced turbulence does; what
arrives is steady in time. To hold a given u′ at the flame, raise
`reynolds_stress` by the measured ratio, or move the flame closer to the inlet
(at least a few l<sub>t</sub>), and keep the box a few l<sub>t</sub> wide, as
the generator's largest eddies need room.

**The mean inflow.** The flame stays put if the fresh gas enters at the
turbulent flame speed S<sub>T</sub>, which is not known beforehand and
fluctuates. An `inlet_state`'s `u` may depend on `t` but not on the solution,
so the inlet cannot follow the flame. The example fixes the inflow and sizes
the box for the drift S<sub>T</sub> − u<sub>in</sub> instead: at
u<sub>in</sub> = 5 m/s (2.1 S<sub>L</sub>), the 2.6 mm of fresh gas ahead of the
flame and the 5.8 mm of burnt gas behind it keep it inside for 1 ms for any
S<sub>T</sub> from 0 to 3.3 S<sub>L</sub> (the decaying DNS gives
1.1-1.2 S<sub>L</sub>, steady turbulence more). The burnt side is the longer
one because the drift is unstable: a flame that moves upstream meets
stronger turbulence and speeds up further. `mallard post flame` on the restart
files measures both (`X_F`, `S_C`); for a longer run, set u<sub>in</sub> near
the measured S<sub>C</sub>.

**In 2D at the example's resolution.** The same input in 2D on 256 × 128
cells of δ<sub>L</sub> / 10, the example's cells in x and y (24 per
l<sub>t</sub>), against the same run without the inflow's turbulence
(`python tools/docs/flame_synthetic_inflow.py --compute`, about 15 hours on
2 CPU threads each). These runs predate `solenoidal`: their inflow is the
default digital filter, whose v′ arrives at a little over half the inlet's:

![The transverse velocity fluctuation across the channel at 0.5, 1.5 and 2.5 mm from the inlet against time, with and without the synthetic inflow, and its mean over 0.5 to 1 ms against the distance from the inlet: with the inflow it stays near S_L at every station, without it it dies out from the inlet on](../images/guide/flame_inflow_turbulence-light.svg#gh-light-mode-only)
![The transverse velocity fluctuation across the channel at 0.5, 1.5 and 2.5 mm from the inlet against time, with and without the synthetic inflow, and its mean over 0.5 to 1 ms against the distance from the inlet: with the inflow it stays near S_L at every station, without it it dies out from the inlet on](../images/guide/flame_inflow_turbulence-dark.svg#gh-dark-mode-only)

![The flame position and consumption speed of mallard post flame against time, with and without the synthetic inflow: without it S_c falls back to 1.2 S_L and the flame recedes; with it S_c stays between 2 and 12 S_L and the flame moves upstream, to 0.9 mm from the inlet](../images/guide/flame_inflow_speed-light.svg#gh-light-mode-only)
![The flame position and consumption speed of mallard post flame against time, with and without the synthetic inflow: without it S_c falls back to 1.2 S_L and the flame recedes; with it S_c stays between 2 and 12 S_L and the flame moves upstream, to 0.9 mm from the inlet](../images/guide/flame_inflow_speed-dark.svg#gh-dark-mode-only)

*2D at the example's resolution (δ<sub>L</sub> / 10; the example is 3D).
v′: the rms of the transverse velocity along line probes across the channel;
x<sub>f</sub> and S<sub>c</sub> of `mallard post flame` on restart files every
10 µs.*

Without the inflow's turbulence the fresh gas entering is laminar: by 0.5 ms
v′ has fallen below 0.1 S<sub>L</sub> within 1 mm of the inlet, and by 1 ms
below 0.2 S<sub>L</sub> everywhere ahead of the flame, whose consumption speed
falls back to 1.2 S<sub>L</sub>. With it, v′ over 0.5-1 ms is
1.1-1.25 S<sub>L</sub> from 0.25 to 1.25 mm, steady in time, a little over
half the inlet's 2.1 S<sub>L</sub> (1.1-1.15 on a mesh 2.5 times coarser: the
loss is the projection and the eddies' evolution above, not the resolution;
the example's `solenoidal = true` removes the projection's share),
rising to 1.7 S<sub>L</sub> at 2.5 mm, where the flame's own motion adds to it; after
0.3 ms S<sub>c</sub> stays at 2 S<sub>L</sub> or above (mean 4.2 over
0.5-1 ms). 2D turbulence wrinkles a flame far more than 3D turbulence of the
same u′ (its large eddies do not break up): S<sub>c</sub> peaks at
12 S<sub>L</sub>, far above the inflow, and the flame moved upstream to
0.9 mm from the inlet before falling back. A 2D flame in this turbulence
needs a faster inflow or a longer fresh side; the 3D example's 2.6 mm hold
S<sub>T</sub> up to 3.3 S<sub>L</sub>. The jumps in x<sub>f</sub> are those of the
profile averaged across the channel, when pockets of burnt or fresh gas give
it more than one crossing of the mid temperature.

## Examples

| Example | Shows |
|---|---|
| `h2_ignition` | `mallard reactor` |
| `reactive_shock_tube` | Ignition behind a reflected shock, Strang splitting |
| `detonation_1d`, `detonation_2d`, `detonation_3d` | CJ and cellular detonations, numerical soot foils (`P_MAX`) |
| `premixed_flame` | Freely propagating H2/air and CH4/air (GRI-3.0) flames against Cantera |
| `flame_2d`, `triple_flame`, `counterflow_diffusion`, `reacting_mixing_layer` | Multidimensional laminar flames, differential diffusion, autoignition in a mixing layer |
| `flame_vortex`, `flame_vortex_quenching` | Flame-vortex interaction, with radiation |
| `flame_turbulence` (`synthetic_inflow.toml`) | A premixed flame in steady turbulence from a synthetic inflow |
| `autoignition_2d` | Stratified autoignition DNS |
| `shock_bubble_3d` | Non-reacting mixture, `double_flux` |

![The flame_2d example: a periodic channel with an inflow on the left and a pressure outlet on the right](../images/guide/domain_flame_2d-light.svg#gh-light-mode-only)
![The flame_2d example: a periodic channel with an inflow on the left and a pressure outlet on the right](../images/guide/domain_flame_2d-dark.svg#gh-dark-mode-only)

*`examples/flame_2d`: a lean H2/air flame enters through `inlet_state` (with its
composition) and leaves through `outlet_pressure`, periodic across the channel.*

## See also

- [Input reference: `[chemistry]`](../input.md#chemistry), [`[radiation]`](../input.md#radiation), [`mallard reactor`](../input.md#mallard-reactor)
- [Benchmarks: reacting flow](https://matthewbonanni.github.io/mallard/validation/#reacting-flow)
- [Large-eddy simulation](les.md): thickened flames and PaSR
- Design notes: [finite-rate chemistry](../design/chemistry.md)
