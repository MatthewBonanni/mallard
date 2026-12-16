# LES validation

Mallard's large-eddy simulation against experiments and DNS: decaying
isotropic turbulence, turbulent channel flow, premixed flames in decaying
turbulence and partially premixed laminar flames. Each case is an example
with its reference data and analysis tool, and runs with the model on, with
the model off (same scheme, same mesh) and with the upwind flux instead of
the hybrid one, plus a grid refinement, reporting the dissipation budget;
the criteria, and the decisions these results led to, are in the
[design notes](../design/les.md#8-validation). The methods are in the
[theory manual](../theory/les.md), the usage in the
[user guide](../guide/les.md).

## Decaying isotropic turbulence

Comte-Bellot & Corrsin (1971), `examples/cbc_les`.

- Grid turbulence at `M = 5.08 cm`, `U_0 = 10 m/s`, stations
  `t U_0 / M = 42, 98, 171`. Periodic box of side `L = 11 M` (about ten
  integral scales), air viscosity; a fictitious
  sound speed sets the turbulent Mach number to 0.1 (same Reynolds number;
  compressibility effects below 1% in kinetic energy).
- Initial field: random solenoidal velocity matching the measured spectrum
  at station 1, truncated at the grid cutoff (`tools/`), uniform density and
  pressure; a short pre-run (`0.5` eddy turnover) to establish
  phase correlations is excluded from the comparison, as is common.
- Meshes `32^3` and `64^3` hexahedra (plus `64^3` tetrahedra to test the
  unstructured path), TENO5 and MUSCL, hybrid flux, Sigma (and WALE,
  Vreman, Smagorinsky at $64^3$).
- **Targets**: spectra at stations 2 and 3 within 15% of the measurements
  for `k < 2/3 k_c` (`k_c = pi N / L`); resolved kinetic energy within 5% of
  the measured energy integrated up to `k_c`; `eps_num <= 0.5 eps_sgs` over
  stations 2-3. Model-off must show the pile-up at `k_c` (central flux) or
  the over-dissipation (upwind), and miss these targets.

![LES spectra against Comte-Bellot & Corrsin](../images/cbc_les_validation.png)

Hexahedra, MUSCL without limiter, initial phases developed by two rescaled
pre-runs. Spectral error: log10 RMS of `E_LES / E_CBC` for `k <= 2/3 k_c`;
energy: resolved energy over the measured energy up to `k_c`; budget:
shares of the total dissipation of resolved energy, averaged over t = 0 to
station 3 (stations 2 / 3 for the first two columns):

| Mesh | Flux | Model | Spectral error | Energy | Numerical | SGS | Molecular |
|---|---|---|---|---|---|---|---|
| 32³ | hybrid | Sigma | 0.153 / 0.151 | 1.54 / 1.51 | -0.012 | 0.830 | 0.182 |
| 32³ | hybrid | Sigma `C = 1.8` | 0.103 / 0.082 | 1.29 / 1.20 | -0.002 | 0.891 | 0.111 |
| 64³ | hybrid | Sigma | 0.107 / 0.104 | 1.25 / 1.02 | 0.013 | 0.691 | 0.296 |
| 64³ | hybrid | Sigma `C = 1.8` | **0.058 / 0.063** | 1.08 / 0.97 | 0.013 | 0.796 | 0.191 |
| 64³ | hybrid | WALE | 0.090 / 0.086 | 1.20 / 0.98 | 0.007 | 0.730 | 0.263 |
| 64³ | hybrid | Vreman | 0.108 / 0.106 | 1.25 / 1.02 | 0.012 | 0.689 | 0.298 |
| 64³ | hybrid | Smagorinsky | 0.099 / 0.094 | 1.23 / 1.01 | 0.014 | 0.703 | 0.283 |
| 64³ | hybrid | none | 0.226 / 0.375 | 1.81 / 1.76 | -0.077 | 0 | 1.077 |
| 64³ | HLLC | Sigma `C = 1.8` | 0.154 / 0.217 | 0.95 / 0.93 | **0.463** | 0.435 | 0.103 |
| 64³ | HLLC | none (implicit LES) | 0.135 / 0.114 | 1.20 / 1.12 | **0.838** | 0 | 0.162 |
| 128³ | hybrid | Sigma | **0.063 / 0.085** | 1.03 / 0.91 | 0.020 | 0.522 | 0.459 |
| 128³ | hybrid | Sigma `C = 1.8` | 0.124 / 0.141 | 0.98 / 0.92 | 0.019 | 0.651 | 0.330 |
| 128³ | hybrid | none | 0.182 / 0.249 | 1.13 / 0.77 | 0.018 | 0 | 0.982 |

Findings:

- **With the hybrid flux the model does the work**: numerical dissipation
  is 1-2% of the total at every resolution (`eps_num / eps_sgs <= 0.04`,
  against the criterion 0.5). Model-off runs pile energy up at `k_c` (the
  spectrum rises by an order of magnitude) and miss the spectrum by 2-4
  times the model-on error.
- **With HLLC everywhere the scheme does the work**: 84% of the dissipation
  without a model and still 46% with one (`eps_num / eps_sgs = 1.06`), so
  such runs are implicit LES whatever the model; implicit LES matches the
  spectrum about as well as the explicit models at their default constants,
  which is why a budget, not the spectrum alone, is needed to tell them
  apart.
- **Model constant and resolution**: at $64^3$ (`k_c` in the inertial range)
  every model at its literature constant leaves a pile-up over the last
  third of the wavenumbers; Sigma with `C = 1.8` matches the spectrum to
  0.06 decades (15%). At $128^3$ the literature constant (1.35) is the best
  (0.06-0.09 decades) and 1.8 over-dissipates. The second-order
  discretization's own transfer function acts like a larger filter on the
  coarser mesh. Recommendation: keep `C = 1.35` (the default), use 1.5-1.8
  when `k_c` lies in the inertial range, and check with the budget and the
  spectrum. The channel ([below](#turbulent-channel-flow)) brackets the same range.
- **TENO-E with KEEP on its reconstructed states** ($32^3$) gave `eps_num = -0.22`:
  the nonlinear stencil selection feeds energy into the resolved field when
  nothing upwinds it. TENO with the hybrid flux therefore feeds KEEP the cell
  values ([section 4.4](../design/les.md#44-central-flux-for-teno-689)), which matches MUSCL without limiter at ten times the
  cost; MUSCL stays the scheme for LES of smooth turbulence.
- The targets above (15% for every `k <= 2/3 k_c`) are met in the
  mean (0.06 decades = 15%) but not point by point: the largest single-shell
  deviation is 31-47%, at the lowest shells (few modes, realization noise of
  one random field) and near `2/3 k_c`.

## Turbulent channel flow

Moser, Kim & Mansour (1999); Lee & Moser (2015), `examples/channel_les`.

- `Re_tau = 395` (and 590): box `2 pi h x 2 h x pi h`, periodic in x and z,
  isothermal no-slip walls, constant mass flow forcing at the bulk Reynolds
  number of the DNS (`Re_b = 2 h U_b / nu` about 13,700 for 395), bulk Mach 0.2.
- Mesh: `Delta x+ ~ 40-50`, `Delta z+ ~ 20`, first cell `y+ < 1`, tanh
  stretching: 64 x 64 x 64 hexahedra at 395 (96 x 96 x 96 at 590), plus a
  coarser `48^3` for refinement.
- **Targets**: friction Reynolds number within 3% of the DNS (equivalently
  `C_f` within 6%); mean velocity `U+` within 3% across `y+ = 30-300`;
  peak `u'_rms+` within 10% and at `y+` 10-20; `v'_rms+`, `w'_rms+` and
  `-<u'v'>+` within 10% of their peaks. Model-off at the same mesh must
  miss `Re_tau` and the peak `u'_rms+` by more than twice the model-on
  error. Budget reported per wall-normal band.

### `Re_tau = 395`

![LES of the channel at Re_tau = 395 against MKM](../images/channel_les_validation.png)

`Re_tau = 395`, hybrid flux, MUSCL without limiter, averaged over t =
100-300 $h/U_b$ (11-12 $h/u_\tau$), resolved fluctuations; dissipation shares of
the kinetic-energy budget over the same window:

| Mesh | Flux | Model | `Re_tau` (392.2) | `Cf` | `U+(30)` / `U+(100)` (13.49 / 16.53) | peak `v_rms+` (1.00) | numerical / SGS / molecular |
|---|---|---|---|---|---|---|---|
| 64³ | hybrid | Sigma | 402.3 (+2.6%) | +4.8% | 13.10 / 16.24 | 0.89 | 3.5 / 12.6 / 83.9% |
| 64³ | hybrid | Sigma `C = 1.8` | 389.4 (-0.7%) | -1.9% | 13.68 / 16.98 | 0.85 | 2.8 / 16.6 / 80.6% |
| 64³ | hybrid | none | 420.1 (+7.1%) | +14.2% | 12.27 / 15.16 | 0.97 | 5.0 / 0 / 95.0% |
| 64³ | HLLC | Sigma `C = 1.8` | 317.6 (-19%) | -35% | 17.86 / 22.05 | 0.78 | **13.5** / 5.4 / 81.1% |
| 48³ | hybrid | Sigma `C = 1.8` | 381.3 (-2.8%) | -5.9% | 14.09 / 17.47 | 0.80 | 3.2 / 17.9 / 78.9% |
| 48³ | hybrid | none | 405.3 (+3.3%) | +6.3% | 12.67 / 15.74 | 0.98 | 6.1 / 0 / 93.9% |

Findings:

- At $64^3$ both Sigma constants meet the `Re_tau` target (3%) and the mean
  profile target (3% for y+ = 30-300); without a model `Re_tau` is 7% high,
  more than twice the model-on errors. `v_rms+` is 11-15% low (only the
  resolved part is counted) and misses the 10% target; `u_rms`, `w_rms` and
  `-u'v'` are within 10%.
- At $48^3$ the model-off run is closer to MKM in `Re_tau` than at $64^3$ and
  than the model-on run at $48^3$ (+3.3% against -2.8%): on this mesh the
  model-off result benefits from compensating errors, so the $48^3$ pair does
  not discriminate; the $64^3$ pair does. Sigma's error decreases under
  refinement (-2.8% -> -0.7% for `C = 1.8`).
- The SGS model carries 13-18% of the dissipation of resolved energy; most
  of it is molecular at this wall-resolved resolution. The hybrid flux's
  numerical dissipation is 3-6% (`eps_num / eps_sgs` = 0.17-0.28, within the
  criterion 0.5).
- **With HLLC instead of the hybrid flux the result is wrong and the budget
  says why**: the scheme removes 2.5 times as much resolved energy as the
  model (13.5% against 5.4%), the near-wall streaks are too strong (peak
  `u_rms+` 3.77), the turbulent momentum transfer too weak, and `Re_tau`
  19% low (`Cf` -35%).
- **The DNS at `Re_tau = 180`** (`examples/channel_retau180`, 192 x 96 x
  128, no model; #209), averaged over t = 80-160 $h/U_b$: with HLLC 6.8% of
  the dissipation is numerical and `Re_tau = 173.7` (-2.5% from MKM's
  178.1, as the example's 172.6); with the hybrid flux 0.9% is numerical and
  `Re_tau = 179.8` (+0.9%). The upwind dissipation explains most of that
  DNS's deficit.

### `Re_tau = 590`

`examples/channel_les/input_590.toml`.

![LES of the channel at Re_tau = 590 against MKM](../images/channel_les_590.png)

$96^3$ hexahedra (dx+ = 38, dz+ = 19, dy+ = 0.87 at the wall), the numerics
of the 395 case, `Re_b = 21,907` (MKM's `U_b+ = 18.65`), averaged over t =
60-200 $h/U_b$ (7.6-8.1 $h/u_\tau$) after the synthetic initial field (the
figure: Sigma with Scotti's width, the default). MKM's `Re_tau = 587.2`:

| Model | `Re_tau` | `Cf` | `U+(30)` / `U+(100)` (13.53 / 16.54) | peak `u_rms+` (2.77) | peak `v_rms+` (1.04) | numerical / SGS / molecular |
|---|---|---|---|---|---|---|
| Sigma, Scotti width (default) | **596.6 (+1.6%)** | +2.9% | 13.33 / 16.43 | 2.84 | 0.95 | 3.3 / 16.2 / 80.6% |
| Sigma, `V^(1/3)` | 611.0 (+4.1%) | +7.9% | 12.90 / 15.88 | 2.83 | 0.96 | 2.3 / 13.5 / 84.2% |
| none | 632.7 (+7.8%) | +15.7% | 12.18 / 14.92 | 2.78 | 1.02 | 3.3 / 0 / 96.7% |

- With Scotti's width the targets hold at 590: `Re_tau`
  within 3% (1.6%), the mean profile within 2% for y+ = 30-100, `u_rms`,
  `w_rms` and `-u'v'` within 10%. With `V^(1/3)` the model halves the
  model-off error but misses the `Re_tau` target (+4.1%); the cells are the
  same in wall units as at 395, and the near-wall ones are the more
  anisotropic, so the width matters more. `eps_num / eps_sgs` = 0.20 and
  0.17.
- **`v_rms+`** is 8-9% low at 590 and 11-12% low at 395 on $64^3$ (dx+ = 39,
  dz+ = 19), 8% low at 395 on 96 x 64 x 96 (dx+ = 26, dz+ = 13; `Re_tau`
  396.3, +1.0%): it improves with the streamwise and spanwise resolution and
  barely depends on the model (Scotti 0.88, `V^(1/3)` 0.89, `C = 1.8` 0.85,
  the dynamic constant 0.91, no model 0.97 at 395), so it is the resolution
  of the wall-normal motions of the near-wall cycle. Only the resolved part
  is counted; an isotropic SGS share `2/3 k_sgs` from Yoshizawa's estimate
  would add about 1%.

## Premixed flame in decaying turbulence

`examples/flame_turbulence`.

![DNS and TFLES of the H2/air flame in decaying turbulence](../images/flame_turbulence_render.png)

![Flame speed, consumption speed, flame surface and temperature PDFs](../images/flame_turbulence_les.png)

DNS reference (`input.toml`): stoichiometric H2/air, `S_L = 2.332` m/s,
`delta_L = 0.330` mm, 224 x 128 x 128 cells of `delta_L / 10`, `u' = 2.1
S_L`, `l_t / delta_L = 2.4`, `Ka = 2.0`; `h / eta = 1.4`, numerical
dissipation 0.4% of the total. The turbulent flame speed `S_T` is the rate
at which the fresh-gas volume (`theta < 0.5`, smooth) decreases per unit
cross-section (the fresh gas is at rest against the closed end), fitted
over the window. LES (`les.toml`): the same initial field box-filtered to
`Delta = 4, 8, 16` DNS cells (0.40, 0.80, 1.60 `delta_L`; `F = 2, 4, 8`
at `n_res = 5`), domains extended on the burnt side so the thickened
burnt-gas profile is not truncated. Variants: TFLES with Colin's subgrid
velocity (the default until #294), TFLES with `u' = C_u nu_t / Delta` (`C_u = 28`),
TFLES with `E = 1`, quasi-laminar (Sigma model, no flame model), and no
model at all. Laminar check: the thickened laminar flames in the same
domains give `S_T / S_L` = 0.98-1.03.

`S_T / S_L` and its error against the DNS (1.132 over 0.2-0.4 ms; 1.233
over 0.3-0.4 ms, when the wrinkling has developed):

| `Delta / delta_L` | Colin (default until #294) | `C_u = 28` | `E = 1` | quasi-laminar | no model |
|---|---|---|---|---|---|
| 0.4 (`F = 2`) | 1.056 (-6.7%) / 1.114 (-9.7%) | 1.065 (-5.9%) / 1.126 (-8.7%) | 1.050 (-7.2%) | 1.088 (-3.9%) / 1.156 (-6.2%) | 1.086 (-4.0%) |
| 0.8 (`F = 4`) | 1.053 (-6.9%) / 1.136 (-7.9%) | 1.034 (-8.6%) / 1.082 (-12%) | 0.985 (-13%) | 1.166 (+3.0%) / 1.265 (+2.6%) | 1.164 (+2.8%) |
| 1.6 (`F = 8`) | **2.240 (+98%)** / 2.361 (+91%) | 1.008 (-11%) / 1.042 (-16%) | 0.947 (-16%) | 1.051 (-7.1%) / 1.221 (-1.0%) | 1.058 (-6.6%) |

(two numbers: windows 0.2-0.4 / 0.3-0.4 ms.)

- **TFLES** converges to the DNS from below as `Delta` decreases and is
  smooth in time (rms deviation of `S_T(t)` from the DNS 8-20%), with
  `|eps_num / eps_sgs| <= 0.14` (Colin r16: 0.20). The thickened flame
  loses most of the resolved wrinkling at `F = 8` (resolved surface 0.96
  of the cross-section against the DNS's 1.13), so `E` must supply it.
- **Colin's subgrid velocity overshoots at `Delta = 1.6 delta_L`**: mean
  `E = 2.10` and `S_T` +98%. The a priori test on the filtered DNS
  (`examples/flame_turbulence/tfles_apriori.py`, t = 0.125-0.2 ms, fresh gas next to the flame)
  shows why: Colin's `u' = 2 Delta^3 |lap(curl u)|` is 3.3 / 7.0 / 10 `S_L`
  at `Delta` = 0.4 / 0.8 / 1.6 `delta_L`, while the DNS's velocity
  fluctuation below `F delta_L` is 0.6 / 1.0 / 1.2 `S_L` (5-8 times less);
  the wrinkling factor of the DNS's flame surface at the scale `F
  delta_L` is 1.003 / 1.009 / 1.022, against Colin's `E` = 1.01 / 1.16 /
  1.80. On coarse meshes the operator is dominated by the largest resolved
  eddies, which the factor 2 calibration of Colin et al. (at `Delta` well
  inside the inertial range) does not cover. Lowering `beta` to 0.3 halves
  the overshoot (`S_T` 1.24 at `F = 8`) but does not fix the operator.
- **Option `subgrid_velocity = "eddy_viscosity"`**: `u' = C_u nu_t /
  Delta`. On the same filtered DNS, Mallard's Sigma `nu_t` gives `C_u` =
  22 / 28 / 39 at the three widths (a priori, `Delta`-dependent).
  Sensitivity a posteriori, `S_T` over 0.2-0.4 ms: `C_u` = 22 / 28 / 39
  gives 0.975 / 1.008 / 1.138 at `F = 8` and 1.013 / 1.034 / 1.101 at `F =
  4`. It removes the overshoot, but `C_u` is calibrated on this DNS.
- **Quasi-laminar and model-off** runs have the closest mean `S_T` on
  coarse meshes but are erratic in time (rms deviation 32-36% at `Delta >=
  0.8 delta_L`): the flame is one or two cells thick, its speed is set by
  the scheme, and the numerical dissipation is 15% (quasi-laminar, `F =
  8`; `eps_num / eps_sgs` = 0.39) and 21% (no model) of the total. They
  are not LES by the criterion of [section 4.2](../design/les.md#42-dissipation-budget-decision-6) at `Delta = 1.6 delta_L`.
- Temperature PDFs in the flame brush (DNS box-filtered to the LES
  width): L1 distance 0.32 / 0.58 / 0.64 for TFLES, 0.04 / 0.12 / 0.33
  quasi-laminar. TFLES puts the brush at intermediate temperatures, as a
  thickened flame must; the unthickened flame matches the filtered DNS's
  bimodal shape better at small `Delta`.

**Independent check (case 2)**, not used for any calibration: a second DNS
with a different turbulent field (seed 2, `u' = 1.42 S_L`, `l_t = 0.75`
mm, 176 x 96 x 96 cells of `delta_L / 10`, to 0.35 ms) and the same LES
variants. The turbulence is weaker and the flame stays nearly flat (DNS
resolved surface 0.97-1.00, `S_T / S_L` = 0.996 over 0.15-0.35 ms), so the
case tests whether a model invents wrinkling that is not there:

| `Delta / delta_L` | Colin (default until #294) | `C_u = 28` | `E = 1` | no model |
|---|---|---|---|---|
| 0.4 | 0.990 (-0.5%) | 0.991 (-0.5%) | 0.991 (-0.5%) | 0.989 (-0.6%) |
| 0.8 | 0.960 (-3.6%) | 0.974 (-2.2%) | 0.975 (-2.0%) | 0.989 (-0.7%, rms 46%) |
| 1.6 | **1.964 (+97%)**, `E = 1.78` | 0.993 (-0.2%), `E = 1.03` | 1.001 (+0.5%) | 0.930 (-6.6%, rms 47%) |

Colin's operator doubles the flame speed at `Delta = 1.6 delta_L` here too,
with almost no subgrid wrinkling to model; `C_u = 28` stays within 4% at
every width (over 0.25-0.35 ms as well). This confirms the overshoot and
that the eddy-viscosity velocity does not add spurious wrinkling, but it
cannot validate the magnitude of `C_u`: `E = 1` is as good in this case.
In the weak turbulence the SGS dissipation is small and `eps_num` is
negative (the scheme adds no dissipation of its own); `eps_num <= 0.5
eps_sgs` holds for every TFLES run of both cases.

### Dynamic efficiency

`efficiency = "dynamic"` ([section 6.3](../design/les.md#63-tfles-formulation): `E = F^beta`, `beta` from the
flame-surface identity with a test filter of `gamma = 1.51`, no subgrid
velocity, no constant), on the same LES of both cases, same initial states
(case 1: the archived ones; case 2: regenerated from its HIT pre-run, seed
2 with `u' = 3.4` m/s, whose LES initial kinetic energies match the
archived runs' to 1e-12). Colin's `F = 8` runs were repeated on the same
build and reproduce 2.240 and 1.964.

`S_T / S_L` against the DNS (case 1: 1.132 over 0.2-0.4 ms / 1.233 over
0.3-0.4 ms; case 2: 0.996 over 0.15-0.35 ms / 1.000 over 0.25-0.35 ms),
with the mean `E` in the flame:

| Case, `Delta / delta_L` | dynamic | Colin | `C_u = 28` | `E = 1` |
|---|---|---|---|---|
| 1, 0.4 (`F = 2`) | 1.082 (-4.4%) / 1.151 (-6.7%), `E` 1.03 | -6.7% / -9.7% | -5.9% / -8.7% | -7.2% |
| 1, 0.8 (`F = 4`) | 1.068 (-5.7%) / 1.119 (-9.2%), `E` 1.07 | -6.9% / -7.9% | -8.6% / -12% | -13% |
| 1, 1.6 (`F = 8`) | 1.045 (-7.7%) / 1.066 (-14%), `E` 1.09 | **+98%** / +91% | -11% / -16% | -16% |
| 2, 0.4 | 0.996 (0.0%) / 0.996 (-0.4%), `E` 1.005 | -0.5% | -0.5% | -0.5% |
| 2, 0.8 | 0.985 (-1.1%) / 0.971 (-2.9%), `E` 1.01 | -3.6% | -2.2% | -2.0% |
| 2, 1.6 | 1.055 (+5.9%) / 1.107 (+11%), `E` 1.05 | **+97%** | -0.2% | +0.5% |

- The overshoot is gone on both cases without calibration: within 8% of
  the DNS at every width over the main windows (14% and 11% over the late
  windows at `F = 8`), against Colin's factor of 2 at `F = 8`. On case 1,
  where the flame wrinkles, it is closer to the DNS than `C_u = 28` and `E
  = 1` at every width and window, and than Colin except at `F = 4` over the
  late window. On the nearly flat case 2 it adds 5-11% at `F = 8`, where
  `C_u = 28` and `E = 1` add nothing: the remaining bias.
- `beta` (integrals column `TF_BETA`) is 0.01-0.10 on case 1 and
  0.005-0.04 on case 2, rising as the flame wrinkles; `|eps_num /
  eps_sgs|` (window means) 0.03 / 0.07 / 0.12 (case 1) and 0.38 / 0.26 /
  0.46 (case 2; `E = 1` 0.37, `C_u = 28` 0.40 at `F = 8`).
- **A priori** (`examples/flame_turbulence/tfles_apriori.py` on the extracted DNS snapshots:
  the DNS top-hat filtered at `F delta_L` on the LES mesh, the model's test
  filter and global sums), against the wrinkling factor `Xi` of the DNS
  surface at the scale `F delta_L`:

    | Snapshot | `Xi` (`F` = 2 / 4 / 8) | dynamic `E` |
    |---|---|---|
    | case 1, 0.2 ms | 1.004 / 1.011 / 1.025 | 1.009 / 1.044 / 1.135 |
    | case 1, 0.4 ms | 1.082 / 1.203 / 1.404 | 1.095 / 1.332 / 1.368 |
    | case 2, 0.2 ms | 1.002 / 1.004 / 1.007 | 1.006 / 1.026 / 1.114 |
    | case 2, 0.35 ms | 1.009 / 1.023 / 1.036 | 1.015 / 1.043 / 1.157 |

    It follows the DNS's wrinkling as it grows (Colin's `E` at 0.125-0.2 ms:
    1.01 / 1.16 / 1.80) but overpredicts by up to 11% at `F = 8` when the
    flame is nearly flat: `Delta_e = 8 delta_L` exceeds the integral scale
    (`l_t` = 2.3-2.4 `delta_L`) and the test-filtered width `gamma Delta_e`
    = 12 `delta_L` is that of the box (9.6-12.8 `delta_L`), so the surface it removes is large-scale tilt of the
    front, which the power law extrapolates down to `delta_L`. The thickened
    LES flame resolves less wrinkling than the filtered DNS, so a posteriori
    `E` is lower (1.05-1.09 at `F = 8`).

- Cost (the `flame_3d` benchmark, 221,184 hexahedra, one A100, two runs
  each): 14.7 ms per step outside the chemistry against 13.6 ms with
  Colin's operator or `eddy_viscosity` (+8%); the chemistry's cost follows
  `E / F`.

## Partially premixed laminar flames

The reaction sensor ([design](../design/les.md#67-non-premixed-and-partially-premixed-flames-754)).

H2:N2 = 1:1 against air at 300 K, 1 atm, h2o2.yaml, mixture-averaged
transport, MUSCL, HLLC, SSPRK3, `efficiency = "none"`, the table of
`tools/setup/flame_table.py` (51 flames, `Z` = 0.144 to 0.644, `Z_st` =
0.304). Speeds from `mallard post flame` against the table's `s_L`.

Planar premixed flames (`tools/setup/flame_restart.py`, strips 3 cells wide,
square cells, 30 flame times), consumption speed error:

| `Z` (phi) | reaction, 1 cell per `delta_L`, `n_res` = 5 (`F` = 5) | reaction, `n_res` = 10 | no model, same mesh |
|---|---|---|---|
| 0.184 (0.52) | -5.6% | -0.2% | -0.2% |
| 0.244 (0.74) | -5.3% | +0.1% | -0.7% |
| 0.304 (1.0) | -3.7% (temperature sensor -3.2%) | -0.4% (temperature -0.5%) | -18.7%, unsteady |
| 0.404 (1.5) | -3.9% | -1.5% | -27%, unsteady |
| 0.504 (2.3) | -4.9% | -2.1% | -37%, unsteady |
| 0.584 (3.2) | -7.2% | -4.2% | -41%, unsteady |

At half a cell per `delta_L` (`F` = 10) the errors at `Z` = 0.244, 0.304 and
0.504 are -4.0%, -3.7% and -4.9%: they depend on `n_res`, not on `F`, and the
two sensors agree, so the error is the discretization of the thickened flame
over 5 cells. The flame index leaves these flames unchanged (-3.68% and
-7.18% at 0.304 and 0.584 with it, -3.68% and -7.20% without). At 3 and 4
cells per `delta_L` (`F` = 1.67, 1.25) the flame at `Z_st` burns 4.8% and
4.7% slow, against 11.6% and 7.2% without the model.

Counterflow diffusion flame: plug inlets 5 mm apart, momentum-balanced (air
at 2 m/s, fuel at 2.78 m/s, strain 960 1/s), 2.5 mm high with a symmetry
plane and a pressure outlet, steady after 3 ms (mean of 11 outputs to 4 ms):

| Cells (size) | Model | Heat release (W/m) | `T_max` on the axis |
|---|---|---|---|
| 144 x 72 (34.7 um) | none (reference) | 2652 | 1713 K |
| 48 x 24 (104 um) | none | 2688 (+1.3%) | 1728 K |
| 48 x 24 | reaction sensor | 2688 (+1.3%), `Omega = 0` everywhere | 1728 K |
| 48 x 24 | reaction sensor without the flame index | 2921 (+10.1%), `F` = 1.53 | 1709 K |
| 36 x 18 (139 um) | none | 2716 (+2.4%) | 1743 K |
| 36 x 18 | reaction sensor | 2716 (+2.4%), `Omega = 0` everywhere | 1743 K |
| 36 x 18 | reaction sensor without the flame index | 3213 (+21.2%), `F` = 2.03 | 1682 K |

`Omega` is zero wherever the heat release is below 1% of its peak in every
run (no thickening in the mixing layers away from the flame or in the burnt
gas); the rise without the flame index is [section 6.7](../design/les.md#67-non-premixed-and-partially-premixed-flames-754)'s.

Triple flame (`examples/triple_flame/tfles`: the thick mixing layer, 12
`delta_L`, of `examples/triple_flame/thick` at 3 cells per `delta_L`;
`examples/triple_flame/triple_flame_analysis.py`, fitted over 5-10 flame
times of the continuation at `u_in` = 2.5 `s_L`):

| Cells per `delta_L` | Model | `U_F / s_L` | `S_tip / s_L` | `U_F / S_tip` |
|---|---|---|---|---|
| 3 | reaction sensor | 2.10 | 1.28 | 1.64 |
| 3 | reaction sensor without the flame index | 2.09 | 1.28 | 1.64 |
| 3 | none | 2.11 | 1.29 | 1.63 |
| 4 | reaction sensor | 2.24 | 1.30 | 1.72 |
| 4 | none | 2.25 | 1.31 | 1.72 |
| 12 | none (`thick`, reference) | 2.45 | 1.30 | 1.90 |

The tip burns at the resolved speed on the coarse meshes; the deficit in
`U_F` is the streamlines' divergence ahead of the tip, the same with and
without the model, and converges at second order in the cell size (14% at 3
cells, 8% at 4). It is not the drift of a flame that is not held: at `u_in`
= 2.1 `s_L` the tip stays within 0.15 `delta_L` and `U_F / s_L` = 2.09. At
these `F` the model neither helps nor hurts the edge flame; a mesh coarse
enough for large `F` would also thicken the flame against the mixing layer
(`D_TF / F`), which lowers `U_F` (Ruetsch et al. 1995), so the triple flame
is a test of the sensor's coverage, not of the closure at large `F`.

## Non-premixed flame in decaying turbulence (PaSR)

Experimental.

DNS: an H2/N2 (25% H2) - air counterflow diffusion flame profile (`K = 160`
1/s, peak 1544 K, `Z_st = 0.556`) in the box and turbulence of the premixed
DNS, pressure outlets on both ends, to 0.4 ms (`examples/flame_turbulence/flame_turbulence.py
init --x-f`, `analyze --z-fuel --z-st`). LES at `Delta` = 0.27 and 0.53 mm
(8 and 16 DNS cells) with the Sigma model and `[les.combustion] model =
"pasr"`, against quasi-laminar chemistry. Heat release over 0.2-0.4 ms
(DNS: stoichiometric surface 1.58, `T` there 1262 K):

| `Delta` | PaSR | quasi-laminar |
|---|---|---|
| 0.27 mm | -10.7% (`kappa` 0.62 at `Z_st`) | +16.6% |
| 0.53 mm | -50% (`T_st` 892 K: near extinction; `kappa` 0.26) | +41% |

`eps_num / eps_sgs` ≤ 0.10 (PaSR) and 0.23 (quasi-laminar). PaSR moves the
heat release the right way at the finer width and overcorrects at the
coarser one, where `tau_mix = Delta^2 / (nu + nu_t)` with `C_mix = 1`
overestimates the mixing time; it ships as experimental, not as a default.

## Volvo bluff body

The non-reacting results, the negative numerical dissipation they showed at
open boundaries, and the reacting case's plan are in the
[design notes](../design/les.md#results-volvo-bluff-body-non-reacting-examplesvolvo_bluff_body).
