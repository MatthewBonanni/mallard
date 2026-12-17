# Large-eddy simulation

Large-eddy simulation (LES) resolves the large eddies on the mesh and models
the effect of the smaller ones with an eddy viscosity. Mallard's LES has three
parts that work together:

1. a **subgrid-scale (SGS) model** (`[les]`), whose eddy viscosity adds to the
   molecular one;
2. a **low-dissipation convective flux** (`[numerics] convective_flux =
   "hybrid"`), so that the model, not the upwind scheme, dissipates the small
   scales, and a **budget** that measures who dissipates what;
3. for reacting LES, a **turbulence-chemistry model** (`[les.combustion]`):
   the thickened flame (TFLES) or, experimentally, the partially stirred
   reactor (PaSR).

Turbulent inflow comes from [synthetic turbulence at characteristic
inlets](boundary_conditions.md#synthetic-turbulence-turbulence), and statistics from
[running averages](statistics.md) and [probes](probes.md).

## A minimal LES

```toml
[physics]
type = "navier_stokes"     # LES needs navier_stokes
# ...

[les]
model = "sigma"            # the default in 3D

[numerics]
preset = "les"             # hybrid flux: central where smooth, HLLC at
                           # shocks; unlimited MUSCL states; SSPRK54
                           # at CFL 2.0

[integrals]
budget = true              # model vs numerical dissipation in integrals.csv
```

*Used in:*
[`precursor_channel`](https://matthewbonanni.github.io/mallard/docs/examples/#precursor-channel),
[`couette_dispersion`](https://matthewbonanni.github.io/mallard/docs/examples/#couette-dispersion),
[`cbc_les`](https://matthewbonanni.github.io/mallard/docs/examples/#cbc-les),
[`channel_les`](https://matthewbonanni.github.io/mallard/docs/examples/#channel-les),
[`channel_wmles`](https://matthewbonanni.github.io/mallard/docs/examples/#channel-wmles)
and [more](https://matthewbonanni.github.io/mallard/docs/examples/).

The `les` [preset](numerics.md#presets), second order (MUSCL), is the setup of the `channel_les`
and `cbc_les` examples: the channel at
Re<sub>τ</sub> = 395 and 590 lands within 0.7% and 1.6% of the DNS
([benchmark](https://matthewbonanni.github.io/mallard/validation/#les-channel)),
decaying grid turbulence within the measured spectra
([validation](https://matthewbonanni.github.io/mallard/validation/#les-cbc)).

## Subgrid-scale models: `[les]`

```toml
[les]
model = "wale"     # sigma (default in 3D), wale, vreman or smagorinsky
```

*Used in:*
[`precursor_channel`](https://matthewbonanni.github.io/mallard/docs/examples/#precursor-channel),
[`couette_dispersion`](https://matthewbonanni.github.io/mallard/docs/examples/#couette-dispersion),
[`cbc_les`](https://matthewbonanni.github.io/mallard/docs/examples/#cbc-les),
[`channel_les`](https://matthewbonanni.github.io/mallard/docs/examples/#channel-les),
[`channel_wmles`](https://matthewbonanni.github.io/mallard/docs/examples/#channel-wmles)
and [more](https://matthewbonanni.github.io/mallard/docs/examples/).

| `model` | Eddy viscosity vanishes for | Use |
|---|---|---|
| `sigma` (Nicoud et al. 2011) | pure shear, solid rotation, 2D flows, isotropic and axisymmetric expansion; `~ y^3` at walls | Default in 3D; wall-bounded and transitional flows. Not in 2D builds |
| `wale` (Nicoud & Ducros 1999) | pure shear, isotropic expansion; `~ y^3` at walls | Default in 2D |
| `vreman` (Vreman 2004) | pure shear | An alternative with a simple invariant |
| `smagorinsky` (1963) | solid rotation | Comparisons only: no wall damping |

| Key | Default | Meaning |
|---|---|---|
| `model` | `sigma` (3D), `wale` (2D) | Above |
| `C` | 1.35 / 0.5 / 0.07 / 0.17 | Model constant (Sigma / WALE / Vreman's `c` / Smagorinsky) |
| `Pr_t`, `Sc_t` | 0.9, 0.9 | Turbulent Prandtl and Schmidt numbers |
| `filter_width` | `scotti` (3D), `volume` (2D) | `scotti` corrects `V^(1/3)` for anisotropic cells; `volume` is `V^(1/d)` |
| `dynamic` | `false` | Constant from the global dynamic procedure (Germano/Lilly), once per step; written to `integrals.csv` as `LES_C` |
| `gradients` | `least_squares` | (TENO) `reconstruction`: the models' velocity gradients from TENO's central polynomials in its smooth cells; [below](#gradients-of-the-reconstruction) |

Pitfalls:

- **Stretched cells.** Keep `filter_width = "scotti"` on anisotropic meshes:
  on the channel, `volume` costs 2–4% in Re<sub>τ</sub>.
- **2D LES** is not turbulence; the 2D build allows `wale`, `vreman` and
  `smagorinsky` for testing.
- `[les]` needs `navier_stokes`, works for single gases and mixtures, in planar
  runs (not `axisymmetric`). Wall faces keep their molecular fluxes.
- Output `MU_T` (the eddy viscosity) to see where the model acts.

### Gradients of the reconstruction

The models compute the eddy viscosity from the resolved velocity gradient. By
default that is the least-squares gradient on the face neighbors, second
order, which reads the smallest resolved scales as almost uniform: on the
coarse meshes of decaying isotropic turbulence it halves Sigma's eddy
viscosity, and the flow keeps too much energy near the cutoff. With TENO,
`gradients = "reconstruction"` takes the gradient of TENO's central polynomial
instead (exact for polynomials of degree `order - 1`), in the cells TENO finds
smooth; troubled cells and the viscous fluxes keep the least-squares one.

```toml
[numerics.face_reconstruction]
type = "TENO"
order = 5

[les]
model = "sigma"
gradients = "reconstruction"
```

With `[numerics] viscous_gradients = "reconstruction"` the models take these
gradients without the key: the viscous fluxes and the models then read one
gradient, the polynomials'. In cells whose stencils mirror cells across a wall
that is the wall fit's gradient (as the viscous fluxes'), and the global
dynamic procedure and the thickened flame's vorticity read the same gradients;
`gradients = "least_squares"` is then an error. On a channel between walls
with TENO5, the Smagorinsky eddy viscosity over `(C Delta)^2` converges at
order 3.7 to 3.8 in the wall cells and the interior, against 1.4 and 1.9 with
least squares.

The reconstruction computes the gradients in its own pass over the stencil,
for about 7% more time per step with TENO5 in 3D. The key is experimental: it
improves decaying isotropic turbulence at $32^3$ but makes it worse at $64^3$,
where the least-squares gradient's lower eddy viscosity is closer to what the
flow needs. PaSR's mixing time and the
thickened flame's efficiency take the eddy viscosity, so they follow. With
MUSCL or first order, the key is an error (their gradient is the least-squares
one already). What it does to decaying isotropic turbulence, and why:
[theory](../theory/les.md#resolution-of-the-reconstructions-and-the-models-gradients)
and [design notes](../design/les.md#31-order-aware-models-660).

## Low-dissipation flux and the budget

```toml
[numerics]
convective_flux = "hybrid"

[integrals]
budget = true      # the model's, the scheme's and molecular dissipation
```

*Used in:*
[`shu_osher`](https://matthewbonanni.github.io/mallard/docs/examples/#shu-osher),
[`channel_retau180`](https://matthewbonanni.github.io/mallard/docs/examples/#channel-retau180),
[`precursor_channel`](https://matthewbonanni.github.io/mallard/docs/examples/#precursor-channel),
[`droplet_turbulence`](https://matthewbonanni.github.io/mallard/docs/examples/#droplet-turbulence),
[`channel_les`](https://matthewbonanni.github.io/mallard/docs/examples/#channel-les)
and [more](https://matthewbonanni.github.io/mallard/docs/examples/).

Upwind Riemann solvers dissipate kinetic energy at the grid scale, the very
scales the SGS model is meant to handle. `convective_flux = "hybrid"` uses the
kinetic-energy-preserving central flux of Kuya, Totani & Kawai (2018) on the
reconstructed states (the cells' values with TENO) and blends in the Riemann solver only where a Ducros
shock sensor (restricted to compressions) fires. With TENO the sensor's dilatation and
vorticity are the central polynomials' in the cells TENO finds smooth, least squares in troubled ones:

| `[numerics.hybrid]` key | Default | Meaning |
|---|---|---|
| `sensor_threshold` | 0.65 | Sensor value above which a compressing cell is a shock (1 disables the Riemann solver) |
| `upwind_floor` | 0 | Upwind fraction everywhere else; 0.05 damps grid-scale noise on very irregular meshes |
| `dilatation_scale` | 1e-5 | `kappa` in the sensor's `eps = (kappa c / h)^2` (sound speed `c`, cell size `h`): round-off compressions of uniform flow are not shocks. 0.01 also keeps a freestream's acoustic noise central, but the noise is then no longer damped (Sod's problem: 25% larger error) ([design](../design/les.md#43-low-dissipation-convective-flux-decision-7)) |
| `central` | `cell_averages` with TENO or `two_point = "ranocha"` or `"gouasmi"`, else `reconstructed` | The central flux's states: the two cells' values (the kinetic energy changes by exactly the pressure work) or the reconstructed face states; TENO's states make the central flux add energy, and so do MUSCL's with no viscosity or model to remove it (Euler: set `cell_averages`) ([design](../design/les.md#44-central-flux-for-teno-689)) |
| `two_point` | `keep` | The central two-point flux: `keep`; `ranocha`, entropy conservative on the cells' values (Euler runs whose entropy must not drift; single gas) ([theory](../theory/fluxes.md#entropy-conservative-central-flux)); or `pep`, pressure-equilibrium preserving (KEEP-PE; APEC for gas mixtures): contacts between different gases without combustion (not with `[chemistry]` or a flamelet gas), where it keeps pressure 7-70 times closer to uniform than `keep`, and exactly uniform with `double_flux` ([theory](../theory/fluxes.md#pressure-equilibrium-preserving-central-flux)); or `gouasmi`, entropy conservative on the cells' values for gas mixtures, species included (not with `double_flux` or a flamelet gas; a species absent from a cell does not enter or leave it through the central part) ([theory](../theory/fluxes.md#entropy-conservative-flux-of-gas-mixtures)) |
| `dissipation` | `riemann` | Where the sensor fires: the Riemann solver, or `entropy_stable`, entropy-stable dissipation on top of `ranocha` (`gouasmi` for a gas mixture, where it is first order), so that every face dissipates entropy ([theory](../theory/fluxes.md#entropy-stable-dissipation)) |

`[integrals] budget = true` adds the kinetic-energy budget to
`integrals.csv`: `-KE_RATE_VISCOUS` (molecular), `-KE_RATE_SGS` (model) and
`EPS_NUMERICAL` (the scheme). With the hybrid flux the numerical share is a
few percent (3% on the channel at Re<sub>τ</sub> = 590); with HLLC alone it
can rival the model's. Check it whenever you change mesh or scheme. With `reconstructed`, the cells at inlets and outlets take the central part on their
values, where MUSCL's one-sided states would feed energy in
([design](../design/les.md#negative-numerical-dissipation-at-open-boundaries-278)).

Pitfalls: contacts are central too (on Sod's problem the density error is 1.8
times the Riemann solver's), and `hybrid` does not combine with
`[chemistry] coupling = "simpler"`.

### Entropy-conservative and entropy-stable fluxes

For runs whose entropy must not drift (Euler runs, long under-resolved LES), the central part can conserve
entropy exactly on the cells' values, and the dissipation can be made entropy stable:

```toml
[numerics]
convective_flux = "hybrid"

[numerics.hybrid]
dissipation = "entropy_stable"   # sets two_point = "ranocha" (single gas) or "gouasmi" (gas mixture)
# two_point = "gouasmi"          # entropy-conservative central part alone, Riemann dissipation
```

With a gas mixture, `two_point = "gouasmi"` carries the species in the central part itself. The entropy
variables are singular where a species is absent, so a species absent from either side of a face does not cross
it in the central part. Where two gases with no species in common meet, only the dissipation moves them: seed
such gases with traces of each other, or keep `dissipation = "riemann"` with an `upwind_floor`. The mixture's
entropy-stable dissipation acts on the cells' values, so it is first order where the sensor fires. On a hydrogen
shock tube its pressure error is 2.8 times the Riemann solver's, against 1.9 times for `gouasmi` with Riemann
dissipation.

`[integrals] entropy = true` measures it: `ENTROPY` and `ENTROPY_PRODUCTION`, the entropy the convective fluxes
of interior faces produce, zero with the entropy-conservative flux alone, positive where the scheme dissipates and
negative where it adds energy at the grid scale, whatever the flux
([theory](../theory/fluxes.md#entropy-budget)).

## Thickened flames: `[les.combustion]`

```toml
[les.combustion]          # examples/flame_turbulence/les.toml: stoichiometric H2/air
model = "tfles"
delta_L = 3.282e-4        # laminar thermal thickness [m], from Cantera
s_L = 2.3311              # laminar flame speed [m/s]
T_unburnt = 300.0
T_burnt = 2384.28
# n_res = 5               # cells across the thickened flame (default)
```

*Used in:*
[`volvo_bluff_body`](https://matthewbonanni.github.io/mallard/docs/examples/#volvo-bluff-body),
[`flame_turbulence`](https://matthewbonanni.github.io/mallard/docs/examples/#flame-turbulence),
[`triple_flame`](https://matthewbonanni.github.io/mallard/docs/examples/#triple-flame).

Premixed flames are thinner than LES cells. The dynamically thickened flame
model (TFLES; Colin et al. 2000, Légier et al. 2002) multiplies diffusivities
by `E F` and reaction rates by `E / F` inside the flame, so it spans `n_res`
cells at the right speed; the efficiency `E` restores the subgrid wrinkling:
by default `E = F^beta` (Charlette et al. 2002) with `beta` computed each step
by a dynamic procedure (Wang et al. 2011) from how much resolved flame surface
a test filter removes, so there is no model constant. A sensor `Ω` confines it to the flame.
With tabulated chemistry (`gas = "flamelet"`) the same model thickens the
equations of `Z` and `C`, its sensor on the table's progress variable and the
table read at zero subgrid variance: [thickened flamelets](flamelet.md#thickened-flames).

![Progress variable of a laminar flame and of the same flame thickened by F = 3, and the flame sensor](../images/guide/tfles-light.svg#gh-light-mode-only)
![Progress variable of a laminar flame and of the same flame thickened by F = 3, and the flame sensor](../images/guide/tfles-dark.svg#gh-dark-mode-only)

| Key | Default | Meaning |
|---|---|---|
| `model` | required | `tfles` (or the experimental `pasr`, below) |
| `delta_L`, `s_L` | required | Laminar thermal thickness [m] and speed [m/s] |
| `T_unburnt`, `T_burnt` | required | Temperatures of fresh and burnt gas [K], for the progress variable (not with `gas = "flamelet"`) |
| `n_res` | 5 | Cells across the thickened flame |
| `efficiency` | `dynamic` | `dynamic` (`E = F^beta`, `beta` from the flow), `charlette` (efficiency function of a subgrid velocity `u'`) or `none` (`E = 1`) |
| `beta` | 0.5 | `charlette` only: exponent of the efficiency |
| `subgrid_velocity` | `colin` | `charlette` only: `u'` of the efficiency, `colin` or `eddy_viscosity` (`C_u nu_t / Delta`) |
| `C_u` | 28 | `charlette` only: constant of `subgrid_velocity = "eddy_viscosity"` |

Output: `TF_F`, `TF_E`, `TF_OMEGA`, and `TF_BETA` in the integrals file. Validated on a premixed H2/air flame in
decaying turbulence against its DNS
([benchmark](https://matthewbonanni.github.io/mallard/validation/#les-flame)).
The dynamic efficiency keeps the turbulent flame speed within 8% of two DNS
at cells of 0.4–1.6 `delta_L`. Pitfalls: `beta`, `subgrid_velocity` and `C_u`
are input errors with `dynamic` (they belong to `charlette`); with
`charlette`, Colin's subgrid velocity doubles the flame speed at 1.6
`delta_L`; on a nearly flat flame at `F = 8` the dynamic `E` still adds 5–10%.

### Non-premixed and partially premixed flames

```toml
[les.combustion]
model = "tfles"
sensor = "reaction"              # the default "temperature" is the sensor above
flame_table = "h2n2_air.csv"     # s_L, delta_L, omega_max against the mixture fraction Z
fuel = "fuel_inlet"              # the streams of Z: [[boundaries]] names or compositions
oxidizer = {X = {O2 = 1, N2 = 3.76}}
# sensor_species = "H2"          # default: the fuel stream's most abundant species with C or H
efficiency = "charlette"         # the default with sensor = "reaction"
efficiency_max = 2.5
```

*Used in:*
[`triple_flame`](https://matthewbonanni.github.io/mallard/docs/examples/#triple-flame).

The temperature sensor assumes one fresh gas between `T_unburnt` and
`T_burnt`. Where fuel and oxidizer mix, or the gas is hot before it burns,
it fires in mixing layers and diffusion zones that do not react. With
`sensor = "reaction"` (Légier et al. 2002) the sensor is the consumption rate
of `sensor_species` over the largest rate in the premixed flame of the cell's
Bilger mixture fraction `Z`: 0 below 1% of it, 1 above 5%, filtered over two
passes of the vertex-neighbor average and doubled (clipped at 1) so that it
covers the reaction zone with two cells to spare. It only counts premixed
burning, where the gradients of `sensor_species` and of the oxidizer stream's
main species point the same way (Takeno's flame index,
[Yamashita, Shimada & Takeno 1996](../references.md#yamashita-shimada-takeno-1996)):
a diffusion flame has no thickness of its own to resolve (the resolved mixing
sets it), and thickening its diffusion speeds up the mixing that feeds it.
`s_L` and `delta_L` of the thickening and the efficiency are those of the
flame at `Z`. Outside the table's range of `Z` (the flammability limits)
nothing is thickened.

`tools/setup/flame_table.py` builds the table from Cantera flames of the
run's mechanism, transport and fresh-gas state, stepping from the
stoichiometric mixture fraction to each limit:

```sh
python tools/setup/flame_table.py mechanisms/h2o2.yaml ohmech h2n2_air.csv \
    --fuel H2:0.5,N2:0.5 --oxidizer O2:1,N2:3.76 --T 300 --dz 0.01
```

The table of `examples/triple_flame/tfles` (gray: outside its range, where
nothing is thickened), and the largest thickening `F = max(1, n_res Delta /
delta_L)` it gives on that example's cells of 0.128 mm with `n_res = 5`:

![Laminar flame speed, thermal thickness and largest thickening against the mixture fraction, from the flame table of examples/triple_flame/tfles](../images/guide/tfles_flame_table-light.svg#gh-light-mode-only)
![Laminar flame speed, thermal thickness and largest thickening against the mixture fraction, from the flame table of examples/triple_flame/tfles](../images/guide/tfles_flame_table-dark.svg#gh-dark-mode-only)

| Key | Default | Meaning |
|---|---|---|
| `sensor` | `temperature` | `temperature` (the progress variable of `T_unburnt`, `T_burnt`) or `reaction` |
| `flame_table` | required by `reaction` | CSV with columns `Z`, `s_L` [m/s], `delta_L` [m], `omega_max` [kg/m³/s] (others ignored), `Z` increasing |
| `fuel`, `oxidizer` | required by `reaction` | The streams of `Z`, as in [`[output.mixture]`](../input.md#outputmixture); the table's streams |
| `sensor_species` | the fuel's | The species whose consumption rate the sensor reads; the table's `omega_max` is its rate |
| `efficiency_max` | none | Cap of the efficiency `E` (any sensor) |

Validation (`efficiency = "none"`, H2:N2 = 1:1 against air, the
`examples/triple_flame` mixtures; [design note](../design/les.md#67-non-premixed-and-partially-premixed-flames-754)):

- Planar premixed flames from `Z` = 0.18 to 0.58 (equivalence ratio 0.52 to
  3.2) at one cell per `delta_L` (`F` = 5): the consumption speed is 3.7–7%
  below Cantera's (the temperature sensor: 3.2% at `Z_st`), where the flame
  without the model is up to 41% slow and unsteady. The error is the `n_res` =
  5 cells across the thickened flame: at `n_res` = 10 it is 0.1–2.1% from `Z` =
  0.18 to 0.50 and 4% at 0.58.
- Counterflow diffusion flame (strain 960 1/s): the integrated heat release
  is 1.3% and 2.4% above a resolved run's on meshes 3 and 4 times coarser, as
  without the model, and nothing is thickened. Without the flame index the
  sensor thickened the whole mixing layer and the heat release rose by 10% and
  21%.
- Triple flame (`examples/triple_flame/tfles`,
  3 cells per `delta_L`): the tip burns at the resolved speed (1.28 `s_L`
  against 1.30) and `U_F` matches the run without the model on the same mesh
  (2.10 and 2.11 `s_L`); both miss the resolved 2.45 by the coarse mesh's flow
  divergence ahead of the tip, which converges at second order (2.24 and 2.25 at 4
  cells).

The triple flame of `examples/triple_flame/tfles` (its mixtures, inflow and
cells of 0.128 mm, on a channel 40 `delta_L` wide and 24 long) 0.96 ms, about 3
flame times, after its planar start. The flame index is positive on the
premixed tip and wings and negative on the diffusion flame that trails between
them along `Z_st`; the sensor, filtered and doubled, covers the premixed
branches with a cell or two to spare and so reaches into the diffusion flame
just behind the tip, which `TF_F` thickens up to 1.88 there and not at all from
about 4 mm behind the tip on:

![Heat release, the sign of the flame index with the reaction sensor's contour, and the thickening factor of a triple flame with sensor = "reaction"](../images/guide/triple_flame_sensor-light.svg#gh-light-mode-only)
![Heat release, the sign of the flame index with the reaction sensor's contour, and the thickening factor of a triple flame with sensor = "reaction"](../images/guide/triple_flame_sensor-dark.svg#gh-dark-mode-only)

Pitfalls: `efficiency = "dynamic"` needs the temperature sensor (an input
error with `reaction`). Build the table with the streams, temperature and
pressure of the run: a hot oxidizer has another table. The sensor costs one
evaluation of the reaction rates per step and two halo exchanges.

### PaSR (experimental)

```toml
[les.combustion]
model = "pasr"
```

*Used in:* no example yet.

`model = "pasr"`: the partially stirred reactor (Sabelnikov & Fureby 2013) for
non-premixed and partially premixed flames. No thickening; each cell's rates
are scaled by its reacting fraction `kappa = tau_c / (tau_c + tau_mix)`,
`tau_mix = C_mix Delta^2 / (nu + nu_t)` (key `C_mix`, default 1; output
`PASR_KAPPA`). It corrects the right way at moderate filter widths and
overcorrects on coarse meshes; validated on one case only
([benchmark](https://matthewbonanni.github.io/mallard/validation/#les-pasr)).

## Wall models: `wall_model`

```toml
[[boundaries]]
name = "bottom"
type = "wall_isothermal"
T = 1.0
wall_model = { model = "gfm", exchange_distance = 0.3, edge_distance = 1.0 }
```

*Used in:*
[`precursor_channel`](https://matthewbonanni.github.io/mallard/docs/examples/#precursor-channel),
[`channel_wmles`](https://matthewbonanni.github.io/mallard/docs/examples/#channel-wmles).

Wall-modeled LES resolves only the outer layer: a wall gets its shear stress
and heat flux from a model fed by the LES state at an exchange point a height
`h` above each wall face, so the first cell need not be at y<sup>+</sup> ~ 1.

| Key | Default | Meaning |
|---|---|---|
| `model` | `gfm` | `gfm`: Griffin, Fu & Moin (2023), inverse velocity transformation + generalized Reynolds analogy (isothermal and adiabatic walls); `equilibrium`: equilibrium ODE model (any wall); `non_equilibrium`: the ODE model with the LES's pressure gradient, convection and body forces across the layer (any wall, single gases; read the pitfall below) |
| `exchange_distance` / `exchange_cells` | (one required) | `h`, absolute or in wall-cell heights |
| `edge_distance` | (required by `gfm`) | Where the edge velocity and temperature are sampled: a channel's half-height, the boundary-layer thickness |
| `kappa`, `A_plus`, `Pr_t`, `s` | 0.41, 17, 0.9, 1.14 | Model constants |

Pitfalls:

- **Exchange height.** Use `h` of at least about 3 cells and within the inner
  layer (0.1–0.3 of the boundary-layer thickness): the first cells' state is
  under-resolved (Kawai & Larsson's log-layer mismatch).
- **Partitions.** Exchange and edge points must be on the rank that owns the
  wall face or in its halo; the halo deepens until they are, which is costly
  when a partition boundary runs parallel to a wall within `h` (or
  `edge_distance`) of it.
- **Gradients.** With `[numerics] viscous_gradients = "reconstruction"` the
  points of single gases take the TENO polynomial of the cell holding them,
  exact to its degree, instead of the cell average plus its least-squares
  gradient, and so does the non-equilibrium model's state at the exchange
  point; its pressure and velocity gradients stay the cell's
  ([Numerics: viscous gradients](numerics.md#viscous-gradients)). Gas mixtures
  keep the transport variables' gradients.
- **Non-equilibrium model in attached flow.** `non_equilibrium` adds the
  pressure gradient, convection and body forces (gravity, the `mass_flow`
  force) at the exchange point to the layer, for boundary layers that
  separate or meet strong pressure gradients. Its mixing length is that of
  the equilibrium model, not corrected for the stress falling across the
  layer, so in attached flow it over-predicts the wall stress: in a channel
  by **1.2% at `h` = 0.1 and 3.4% at `h` = 0.3 of the half-height** (a
  priori, Re<sub>tau</sub> = 2000; see the
  [theory](../theory/wall_models.md#non-equilibrium-model)). Keep `h` low
  with it, and keep `equilibrium` or `gfm` (the default) for attached flows.
  Not with gas mixtures or a rotating `[frame]` yet; `[[sources]]`
  expressions are not part of its forcing.
- Single gases and gas mixtures (the model takes the exchange point's
  composition), not `axisymmetric`. `[[forces]]` of modeled zones report the modeled stress
  and add a column `Q`, the heat flux into the fluid.

## Examples

| Example | Shows |
|---|---|
| `cbc_les` | Decaying isotropic turbulence, Sigma + hybrid flux, 32³ to 128³ |
| `channel_les` | Wall-resolved channel at Re<sub>τ</sub> = 395 and 590 |
| `channel_wmles` | Wall-modeled channels: Re<sub>τ</sub> = 2000, 5200 and supersonic isothermal walls (M<sub>b</sub> = 1.7, 3.0) |
| `volvo_bluff_body` | Bluff-body combustor with synthetic turbulence and NSCBC outlet |
| `flame_turbulence` | Premixed flame in turbulence: DNS and TFLES |

## See also

- [Input reference: `[les]`](../input.md#les), [`[les.combustion]`](../input.md#lescombustion), [`[numerics.hybrid]`](../input.md#numericshybrid)
- [Benchmarks: large-eddy simulation](https://matthewbonanni.github.io/mallard/validation/#les)
- Design notes: [large-eddy simulation](../design/les.md), [wall models](../design/wall_model.md)
