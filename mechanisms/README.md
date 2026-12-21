# Mechanisms

Cantera YAML mechanism files for `[physics] mechanism = "..."` and the tests.
Most are copied unchanged from the data files of [Cantera](https://cantera.org) 3.2.0
(BSD-3-Clause license, Copyright (c) 2001-2025, Cantera Developers). The exceptions:
`he_air.yaml`, `c3h8_2step.yaml` and `ch4_bfer.yaml` are assembled from them,
`heptane_decane_air.yaml` from them and JetSurF 2.0 (https://web.stanford.edu/group/haiwanglab/JetSurF/JetSurF2.0/), and the two
FFCM-2 files come from the model's official download page
(https://web.stanford.edu/group/haiwanglab/FFCM2/docs/Download), unchanged but for a
header and LF line endings. Each file's header names its source.

FFCM-2 is the recommended mechanism for C0-C4 fuels (methane, ethane, propane, butanes,
their oxygenates); GRI-Mech 3.0 stays as the standard reference that published results
are pinned to.

| File | Phases | Species | Content |
|---|---|---|---|
| `h2o2.yaml` | `ohmech` | 10 | Hydrogen-oxygen submechanism of GRI-Mech 3.0 with Ar and N2; NASA-7 thermo, mixture-averaged transport |
| `gri30.yaml` | `gri30` | 53 | GRI-Mech 3.0 (natural gas); NASA-7 thermo, mixture-averaged transport |
| `ffcm2.yaml` | `gas` | 96 | FFCM-2, Foundational Fuel Chemistry Model 2.0 (Zhang, Dong, Vandewalle, Xu, Smith & Wang 2023), C0-C4, 1054 reactions, with He, Ar and the excited OH\* and CH\*; NASA-7 thermo, mixture-averaged transport. The recommended C0-C4 mechanism |
| `ffcm2_9999K.yaml` | `gas` | 96 | FFCM-2 with its thermo refitted to 9999 K (the files still list 6000 K as the upper bound); otherwise as `ffcm2.yaml`. For temperatures beyond the standard fits (high-speed flows) |
| `he_air.yaml` | `he_air` | 3 | Helium, N2 and O2 without reactions, for shock-bubble runs: HE (ATcT thermo, transport) from Cantera's `example_data/ammonia-CO-H2-Alzueta-2023.yaml`, N2 and O2 from `h2o2.yaml` |
| `heptane_decane_air.yaml` | `heptane_decane_air` | 4 | n-Heptane and n-decane vapors in N2 and O2 without reactions, for droplets of a heptane-decane liquid: NC7H16 and NC10H22 (thermo, transport) from JetSurF 2.0 (Wang et al. 2010), N2 and O2 from `h2o2.yaml` |
| `c3h8_2step.yaml` | `c3h8_2step` | 6 | Two-step global propane-air mechanism (Westbrook & Dryer 1981 form, CO-CO2 equilibrium step), its fuel step tuned to FFCM-2's laminar flame at phi = 0.65, 288 K (s_L 0.167 m/s); species data from `gri30.yaml`. For LES of lean premixed propane flames (`examples/volvo_bluff_body`) |
| `ch4_bfer.yaml` | `gas` | 6 | Two-step lean CH4/air mechanism 2S-CH4-BFER (Franzelli et al. 2012, without the rich-side corrections), GRI-Mech 3.0 species data; for lean premixed flames |
| `airNASA9.yaml` | `airNASA9` | 11 | Air species with ions, NASA-9 thermo to 20,000 K (thermo only) |
| `nDodecane_Reitz.yaml` | `nDodecane_IG` (ideal gas), `nDodecane_RK` | 100 | Reduced n-dodecane-PAH mechanism of Wang, Ra, Jia & Reitz (2014), 432 reactions; the ~100-species chemistry benchmark (only the ideal-gas phase is supported) |

`external/` holds mechanisms too large to keep in the repository, copied from
the Cantera installation by `tools/setup/cantera_mechanisms.py`: the n-hexane
mechanism of Zhang et al. (2015, NUIG; 1268 species, 5336 reactions) for the
large-mechanism benchmark and V3.

Chemkin files can be converted with Cantera's `ck2yaml`.
