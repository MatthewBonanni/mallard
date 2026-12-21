# Output

A run writes snapshots of the solution, restart files, and the diagnostics it
is asked for: probes, wall forces, domain integrals and statistics. It reports
its progress on the terminal and in a machine-readable run record.

## What a run writes

| Output | File(s) | Turned on by | Details |
|---|---|---|---|
| Solution snapshots | `PREFIX.vtkhdf`, the series, which indexes `PREFIX_<n>.vtkhdf` (`<n>`: the step, or with `time_interval` the snapshot's index), a file per snapshot, and the mesh in `PREFIX_mesh.vtkhdf`; with `series = false` `PREFIX_<n>.vtkhdf` and `PREFIX.vtkhdf.series`; VTU: `.vtu`, `.pvtu`, `.pvd` | `[[write_data]]` | [Solution snapshots](#solution-snapshots-write_data) |
| Particle snapshots | `PREFIX_particles_<n>.vtkhdf`, a file per snapshot, indexed with the mesh's as blocks of `PREFIX.vtkhdf`; alone, or with `particles = "separate"`, by `PREFIX_particles.vtkhdf` (`series = false`: `PREFIX_particles.vtkhdf.series`) | `[[write_data]]` with `particle_fields` | [Particle snapshots](#particle-snapshots) |
| Particle crossings | `particle_crossings_<name>.csv` | `[[particles.crossings]]` | [Particle crossings](particles.md#particle-crossings) |
| Particle fluxes | `particle_fluxes_<name>.csv` | `[[particles.fluxes]]` | [Particle fluxes](particles.md#particle-fluxes) |
| Particle trajectories | `particle_trajectories_<name>.csv` | `[[particles.trajectories]]` | [Particle trajectories](particles.md#particle-trajectories) |
| Restart files | `PREFIX_<step>.restart` | `[[write_data]]` with `format = "restart"` | [Initialization and restarts](initialization.md#restarts) |
| Terminal output | standard output (errors: standard error) | always; `[output] check_interval` sets the progress rows | [Terminal output](#terminal-output) |
| Run record | `mallard.jsonl` | on by default; `[output] run_log` | [Run record](#run-record-mallardjsonl) |
| Run report | `report.html` | on by default; `[output] report` | [Run report](#run-report-reporthtml) |
| Divergence report | `divergence_report.txt`, `.json`, `divergence_report_neighborhood_<step>.vtkhdf` | a run that diverges; `[output] divergence_report` | [The divergence report](running.md#the-divergence-report) |
| Run health | the run record's `health` and the terminal output's **Health** section | on by default; `[output] health` | [Run health](#run-health) |
| Probes | `probe_<name>.csv` (or `.h5`, `.vtkhdf`, `.pvd`), `probe_<name>_reductions.csv` | `[[probes]]` | [Probes and monitors](probes.md#probes-probes) |
| Wall forces | `forces_<zone>.csv` | `[[forces]]` | [Wall forces](probes.md#wall-forces-forces) |
| Domain integrals | `integrals.csv` | `[integrals]` | [Domain integrals](probes.md#domain-integrals-integrals) |
| Time and phase averages | `MEAN_*`, `COV_*` and `PHASE_*` fields of the snapshots and restart files; probe columns `MEAN_<variable>` with `average = true` | `[statistics]`, `[statistics.phase]`, `[[probes]]` | [Statistics](statistics.md), [Probes](probes.md#time-averages) |
| Mesh and stencil fields | `PREFIX_000000.vtkhdf`, `PREFIX_stencils.h5`; in a run, fields of the snapshots and a stencil file | `mallard check --mesh-fields`; `[[write_data]]` fields, `[output] write_stencils` | [Mesh and stencil fields](#mesh-and-stencil-fields) |
| Spectra and two-point correlations | `spectra.csv` | `[statistics.spectra]` | [Spectra](statistics.md#spectra-and-two-point-correlations-statisticsspectra) |
| Time spectra of probes | `probe_<name>_spectra.csv`, `probe_<name>_reductions_spectra.csv` | `[[probes]]` with `spectra` | [Time spectra](probes.md#time-spectra) |

Every file records its [units](#units), the [run block](#run-block) of the run
that wrote it, each snapshot's [snapshot metadata](#snapshot-metadata) (step,
time, why it was written, by which run) and a
[format version](#formats-and-compatibility). File names are only names:
Mallard's readers take step, time and run from what the files record.

## Solution snapshots: `[[write_data]]`

```toml
[[write_data]]
prefix = "solut/flow"         # directories are created
time_interval = 0.01          # or interval = 100 (steps)
fields = ["RHO", "U", "P", "T", "VORTICITY"]

[[write_data]]                # several entries write independently
prefix = "solut/wall"
interval = 50
region = "cylinder"           # a boundary zone, a slice, a volume: any region (below)
fields = ["P", "T"]
```

*Used in:*
[`sod`](https://matthewbonanni.github.io/mallard/docs/examples/#sod),
[`shu_osher`](https://matthewbonanni.github.io/mallard/docs/examples/#shu-osher),
[`riemann_2d`](https://matthewbonanni.github.io/mallard/docs/examples/#riemann-2d),
[`riemann_2d_quads`](https://matthewbonanni.github.io/mallard/docs/examples/#riemann-2d-quads),
[`double_mach`](https://matthewbonanni.github.io/mallard/docs/examples/#double-mach)
and [more](https://matthewbonanni.github.io/mallard/docs/examples/).

| Key | Default | Meaning |
|---|---|---|
| `prefix` | required | Output path prefix |
| `format` | `"vtkhdf"` | `vtkhdf` (ParaView 5.12+, the series opened as `PREFIX.vtkhdf`), `vtu` (ParaView, with a `.pvd` time series), `xdmf` (XDMF indexes over HDF5 files) or `restart`; see [which format](#which-format). Builds without HDF5 write `vtu`, with a warning |
| `series` | `true` | `vtkhdf`: `true` writes `PREFIX.vtkhdf`, which opens as one file of every snapshot, over a file per snapshot, `PREFIX_<n>.vtkhdf`, and the mesh once, `PREFIX_mesh.vtkhdf`; `false` writes each snapshot whole, mesh included, `PREFIX_<n>.vtkhdf`, indexed by `PREFIX.vtkhdf.series` |
| `interval` / `time_interval` | one required | Every this many steps, or this much simulated time (the step is shortened to land on each output time) |
| `fields` | required (all but `restart`) | Fields to write, below (`mallard list fields input.toml` lists those of a case); `Y_*` selects every field with that prefix |
| `region` | none (the whole mesh) | `vtkhdf`, `vtu`: write only this [region](geometry.md#regions), inline or by name: a filled region's cells, or a boundary zone, surface, curve, points or cut plane ([below](#snapshots-of-regions)). Replaces `geometry` (removed in 0.10.0; `mallard input upgrade` rewrites it) |
| `regions` | none | Instead of `region`: a list of regions, each written as its own series, `PREFIX_<name>` (inline ones: `PREFIX_<place in the list>`) |
| `compression` | `"none"` | `"zlib"`: lossless compression of `vtkhdf`, `vtu`, `xdmf` and `restart` files (below) |
| `relative_error` | none (lossless) | `vtkhdf`, `vtu`, `xdmf` with `compression = "zlib"`: lossy, each cell value within this relative error |
| `chunk_cells` | 65536 | Compressed `restart` files: cells per chunk |

**Fields:** `mallard list fields input.toml` lists exactly those of a case, and
`mallard list fields` all of them with their units and what each needs
([Command line](cli.md#mallard-list-fields)); the table below is the latter.
Its last column says where each field can be had: written by
`[[write_data]]`, sampled by [`[[probes]]`](probes.md), averaged by
[`[statistics]`](statistics.md), or derived from restart files and snapshots
after the run by [`mallard post derive`](#derived-fields-after-the-run).
Vectors (`U`, `RHOU`, `VORTICITY` in 3D) also go by their components
`<name>_X`, `_Y`, `_Z`; `<s>` is a species of the mechanism, `<A>` and `<B>`
other fields.

<!-- BEGIN GENERATED fields -->
| Group | Field | Units | Description | Needs | Available in |
|---|---|---|---|---|---|
| conservative | `RHO` | `kg m-3` | density | every case | write_data, probes, statistics |
|  | `RHOE` | `kg m-1 s-2` | total energy density | every case | write_data, probes, statistics |
|  | `RHOU` | `kg m-2 s-1` | momentum density (vector) | every case | write_data, probes, statistics |
|  | `RHOY_<s>` | `kg m-3` | partial density of species s | a mixture | write_data, probes, statistics |
| primitive | `P` | `kg m-1 s-2` | pressure | every case | write_data, probes, statistics |
|  | `T` | `K` | temperature | every case | write_data, probes, statistics |
|  | `H` | `m2 s-2` | specific enthalpy | every case | write_data, probes, statistics |
|  | `U` | `m s-1` | velocity (vector) | every case | write_data, probes, statistics |
| derived | `MACH` | `1` | Mach number | every case | write_data, post derive |
|  | `Q_CRITERION` | `s-2` | Q-criterion | every case | write_data, post derive |
|  | `LAMBDA2` | `s-2` | lambda2 vortex criterion | every case | write_data, post derive |
|  | `SCHLIEREN` | `kg m-4` | density gradient magnitude | every case | write_data, post derive |
|  | `P0` | `kg m-1 s-2` | stagnation pressure | every case | write_data, post derive |
|  | `T0` | `K` | stagnation temperature | every case | write_data, post derive |
|  | `H0` | `m2 s-2` | stagnation (total) specific enthalpy | every case | write_data, post derive |
|  | `SOUND_SPEED` | `m s-1` | speed of sound | every case | write_data, post derive |
|  | `ENTROPY` | `m2 s-2 K-1` | specific entropy | every case | write_data, post derive |
|  | `DILATATION` | `s-1` | dilatation (velocity divergence) | every case | write_data, post derive |
|  | `HELICITY` | `m s-2` | helicity density | a 3D build (in 2D the vorticity is normal to the velocity) | write_data, post derive |
|  | `ENSTROPHY` | `s-2` | enstrophy | every case | write_data, post derive |
|  | `STRAIN_RATE` | `s-1` | strain-rate magnitude | every case | write_data, post derive |
|  | `CP` | `1` | pressure coefficient | [output] reference = {rho, u, p} | write_data, probes, post derive |
|  | `U_ABS_X` | `m s-1` | x component of the absolute velocity u + Omega x r | a rotating [frame] | write_data, post derive |
|  | `U_ABS_Y` | `m s-1` | y component of the absolute velocity u + Omega x r | a rotating [frame] | write_data, post derive |
|  | `U_ABS_Z` | `m s-1` | z component of the absolute velocity u + Omega x r | a rotating [frame] in a 3D build | write_data, post derive |
|  | `ROTHALPY` | `m2 s-2` | rothalpy h + u^2 / 2 - (Omega x r)^2 / 2 | a rotating [frame] | write_data, post derive |
|  | `CFL` | `1` | local CFL number | every case | write_data |
|  | `P_MAX` | `kg m-1 s-2` | largest pressure seen | every case | write_data |
|  | `TENO_SIGMA` | `1` | TENO troubled-cell indicator | face_reconstruction type = "TENO" | write_data |
|  | `REGION_FRACTION` | `1` | volume fraction of the region in the cell | a [[write_data]] region, which writes it | write_data |
|  | `DIVERGED` | `1` | 1 in the cells that became invalid | a run that diverges, whose divergence report snapshot writes it | - |
|  | `VORTICITY` | `s-1` | vorticity (vector) | every case | write_data, post derive |
| transport | `MU` | `kg m-1 s-1` | dynamic viscosity | a mixture with navier_stokes | write_data |
|  | `LAMBDA` | `kg m s-3 K-1` | thermal conductivity | a mixture with navier_stokes | write_data |
|  | `D_<s>` | `m2 s-1` | diffusion coefficient of species s | a mixture with navier_stokes | write_data |
|  | `DT_<s>` | `kg m-1 s-1` | thermal diffusion coefficient of species s | a mixture with navier_stokes and soret = true | write_data |
| mixture | `MIXTURE_FRACTION` | `1` | Bilger mixture fraction | a mixture with [output.mixture] fuel and oxidizer, or gas = "flamelet" (its Z) | write_data, post derive |
|  | `PROGRESS_VARIABLE` | `1` | progress variable | a mixture with [output.mixture] progress | write_data, post derive |
|  | `C_NORM` | `1` | normalized progress variable Lambda of the flamelet table | gas = "flamelet" | write_data, post derive |
|  | `FLAME_INDEX` | `1` | Takeno flame index | a mixture with [output.mixture] fuel and oxidizer, or fuel_species and oxidizer_species | write_data, post derive |
|  | `SCALAR_DISSIPATION` | `s-1` | scalar dissipation rate of the mixture fraction | a mixture with navier_stokes and [output.mixture] fuel and oxidizer | write_data, post derive |
|  | `T_SEED` | `K` | temperature guess of the thermodynamic state | a mixture | write_data |
|  | `T_TABLE` | `K` | temperature of the flamelet table at the cell's Z and C | gas = "flamelet" | write_data |
|  | `Y_<s>` | `1` | mass fraction of species s | a mixture | write_data, probes, statistics |
|  | `X_<s>` | `1` | mole fraction of species s | a mixture | write_data |
| chemistry | `HRR` | `kg m-1 s-3` | heat release rate | a mixture with [chemistry], or gas = "flamelet" with a table that has HRR | write_data |
|  | `CHEM_H` | `s` | last chemistry sub-step, negated after a failed explicit step | a mixture with [chemistry] | write_data |
|  | `CHEM_COST` | `1` | chemistry sub-steps in the last step | a mixture with [chemistry] | write_data |
|  | `QRAD` | `kg m-1 s-3` | radiative heat source | [radiation] | write_data |
|  | `OMEGA_<s>` | `kg m-3 s-1` | net production rate of species s | a mixture with [chemistry] | write_data |
| LES | `MU_T` | `kg m-1 s-1` | eddy viscosity | [les] | write_data |
|  | `MIXTURE_FRACTION_VARIANCE` | `1` | subgrid variance of the mixture fraction | gas = "flamelet" with [les] | write_data |
|  | `TF_F` | `1` | flame thickening factor | [les.combustion] (TFLES) | write_data |
|  | `TF_E` | `1` | flame wrinkling efficiency | [les.combustion] (TFLES) | write_data |
|  | `TF_OMEGA` | `1` | flame sensor | [les.combustion] (TFLES) | write_data |
|  | `PASR_KAPPA` | `1` | PaSR reacting fraction | [les.combustion] model = "pasr" | write_data |
| sources | `SOURCE_<A>` | `A's s-1` | source of A, per second | [[sources]] or [source] | write_data |
| particles | `PARTICLE_VOLUME_FRACTION` | `1` | particle volume fraction | [particles] type = "solid" or "droplet" | write_data |
|  | `PARTICLE_NUMBER_DENSITY` | `m-3` | particles per volume | [particles] type = "solid" or "droplet" | write_data |
|  | `PARTICLE_U` | `m s-1` | mass-weighted mean particle velocity (vector) | [particles] type = "solid" or "droplet" | write_data |
|  | `PARTICLE_SOURCE_<A>` | `A's s-1` | particle coupling source of A, per second | [particles] coupling = "two-way" | write_data |
| statistics | `MEAN_<A>` | `A's` | time average of A | [statistics] fields with A, or [[probes]] averaging A | write_data, probes |
|  | `COV_<A>_<B>` | `A's times B's` | covariance of A and B | [statistics] products with A*B | write_data, probes |
|  | `PHASE_<bin>_<A>` | `A's` | phase average of A in a bin | [statistics.phase] | write_data, probes |
|  | `RMS_<A>` | `A's` | root mean square fluctuation of A | mallard post average, of A with its variance | write_data, probes |
|  | `FAVRE_MEAN_<A>` | `A's` | Favre (density-weighted) time average of A | mallard post average --favre | write_data, probes |
|  | `FAVRE_COV_<A>_<B>` | `A's times B's` | Favre covariance of A and B | mallard post average --favre, of A*B | write_data, probes |
|  | `CI_<average>` | `the average's` | confidence interval half width of an average | [statistics] batch, of a MEAN_ or COV_ average | write_data, probes |
| surface probes | `MASS_FLUX` | `kg m-2 s-1` | normal mass flux | [[probes]] on a surface or boundary zone | probes |
|  | `ENTHALPY_FLUX` | `kg s-3` | normal total enthalpy flux | [[probes]] on a surface or boundary zone | probes |
|  | `TAU_W` | `kg m-1 s-2` | wall shear stress magnitude | [[probes]] on a wall zone | probes |
|  | `CF` | `1` | skin friction coefficient | [[probes]] on a wall zone | probes |
|  | `Q_W` | `kg s-3` | wall heat flux into the fluid | [[probes]] on a wall zone | probes |
|  | `U_TAU` | `m s-1` | friction velocity | [[probes]] on a wall zone | probes |
|  | `Y_PLUS` | `1` | first-cell y+ | [[probes]] on a wall zone | probes |
|  | `ENERGY_DIFFUSIVE_FLUX` | `kg s-3` | normal diffusive energy flux (conduction, viscous work, species enthalpy) | [[probes]] on a surface or boundary zone | probes |
|  | `ENERGY_TOTAL_FLUX` | `kg s-3` | normal total energy flux (convective and diffusive) | [[probes]] on a surface or boundary zone | probes |
|  | `WALL_MODEL_U` | `m s-1` | wall model exchange-point tangential speed | [[probes]] on a wall zone | probes |
|  | `WALL_MODEL_T` | `K` | wall model exchange-point temperature | [[probes]] on a wall zone | probes |
|  | `WALL_MODEL_H` | `m` | wall model exchange-point height | [[probes]] on a wall zone | probes |
|  | `MOMENTUM_FLUX` | `kg m-1 s-2` | normal momentum flux (vector) | [[probes]] on a surface or boundary zone | probes |
|  | `TRACTION_PRESSURE` | `kg m-1 s-2` | pressure traction on the boundary (vector) | [[probes]] on a wall zone | probes |
|  | `TRACTION_VISCOUS` | `kg m-1 s-2` | viscous traction on the boundary (vector) | [[probes]] on a wall zone | probes |
|  | `SPECIES_FLUX_<s>` | `kg m-2 s-1` | normal mass flux of species s | a mixture; [[probes]] on a surface or boundary zone | probes |
|  | `SPECIES_DIFFUSIVE_FLUX_<s>` | `kg m-2 s-1` | normal diffusive mass flux of species s | a mixture; [[probes]] on a surface or boundary zone | probes |
|  | `SPECIES_TOTAL_FLUX_<s>` | `kg m-2 s-1` | normal total mass flux of species s | a mixture; [[probes]] on a surface or boundary zone | probes |
| mesh quality | `NON_ORTHOGONALITY` | `degree` | largest face non-orthogonality | every case | write_data |
|  | `SKEWNESS` | `1` | largest face skewness | every case | write_data |
|  | `ASPECT_RATIO` | `1` | cell aspect ratio | every case | write_data |
|  | `VOLUME_RATIO` | `1` | largest volume ratio to a neighbor | every case | write_data |
|  | `DELTA_OVER_ETA` | `1` | cell size over the estimated Kolmogorov length | mallard check --mesh-fields (resolution estimates) | - |
|  | `CELLS_PER_DELTA_L` | `1` | cells across the laminar flame thickness | mallard check --mesh-fields (resolution estimates) with [les.combustion] (TFLES) | - |
| stencils | `STENCIL_SIZE` | `1` | cells in the central stencil | every case | write_data |
|  | `STENCIL_SECTORS` | `1` | sector stencils kept (TENO) | every case | write_data |
|  | `STENCIL_DEGREE` | `1` | degree of the central reconstruction polynomial | every case | write_data |
|  | `STENCIL_CONDITION` | `1` | condition number of the central least-squares fit | every case | write_data |
|  | `STENCIL_WALL` | `1` | 1 where a stencil reaches a wall | every case | write_data |
|  | `STENCIL_SEAM` | `1` | 1 where a stencil reaches across a periodic seam | every case | write_data |
|  | `STENCIL_PARTITION` | `1` | 1 where a stencil reaches cells of another rank | every case | write_data |
|  | `STRUCTURED_BLOCK` | `1` | structured block (its lowest global cell id), -1 outside the blocks | every case | write_data |
|  | `BLOCK_PATH` | `1` | 1 where the reconstruction reads the cell's stencil by index (block path) | every case | write_data |
|  | `TENO_TABLE_GROUP` | `1` | global id of the cell whose shared TENO table the cell reads | face_reconstruction type = "TENO" | write_data |
|  | `STENCIL_<id>` | `1` | membership in the stencils of cell id | mallard check --mesh-fields with --cells or --region | - |
<!-- END GENERATED fields -->

### Derived fields

Fields that show the flow's structure and state, computed from the state
being written (with the same cell gradients as `VORTICITY` and the
`[integrals]` monitor: the TENO reconstruction polynomials, else least
squares), so they cost nothing in steps that write none. Choosing them
before the run is not required: [`mallard post derive`](#derived-fields-after-the-run)
computes the same values from restart files and snapshots afterwards.

```toml
[output]
reference = {rho = 1.2, u = [30.0, 0.0], p = 101325.0}   # for CP only

[[write_data]]
prefix = "solut/jet"
interval = 500
fields = ["RHO", "U", "P", "MACH", "P0", "Q_CRITERION", "LAMBDA2", "SCHLIEREN", "CP"]
```

| Name | Units | Definition |
|---|---|---|
| `MACH` | `1` | Mach number \|u\| / c, with c = √(γ p / ρ) and, for mixtures, each cell's frozen γ |
| `P0` | `Pa` | Stagnation pressure p (1 + (γ − 1) M² / 2)^(γ / (γ − 1)), the isentropic relation with the cell's γ (frozen, for mixtures) |
| `T0` | `K` | Stagnation temperature T (1 + (γ − 1) M² / 2), likewise |
| `H0` | `m2 s-2` | Stagnation (total) specific enthalpy h + \|u\|² / 2, with the exact h of `H` |
| `SOUND_SPEED` | `m s-1` | Speed of sound c = √(γ p / ρ) (frozen, for mixtures) |
| `ENTROPY` | `m2 s-2 K-1` | Specific entropy. **Perfect gas:** s = c_p ln(T / T_ref) − R ln(p / p_ref), zero at the `[physics]` reference state `p_ref`, `T_ref`. **Mixtures:** the absolute (third-law) entropy Σ Y_k (s°_k(T) − R_k ln(X_k p / p°)) of the mechanism's NASA polynomials, with the entropy of mixing, p° = 1 atm. The two references differ: never compare a perfect-gas value with a mixture value |
| `Q_CRITERION` | `s-2` | Q = (‖Ω‖² − ‖S‖²) / 2 ([Hunt, Wray & Moin 1988](../references.md#hunt-wray-moin-1988)): positive where rotation dominates strain, i.e. in vortices. Before 0.10.0 it was called `Q`, which is now an error that names `Q_CRITERION` |
| `LAMBDA2` | `s-2` | λ₂, the middle eigenvalue of S² + Ω² ([Jeong & Hussain 1995](../references.md#jeong-hussain-1995)): negative in vortex cores |
| `SCHLIEREN` | `kg m-4` | \|∇ρ\|, a numerical schlieren image of shocks, contact surfaces and mixing layers |
| `DILATATION` | `s-1` | Dilatation ∇·u, the trace of the velocity gradient (with u_r / r in axisymmetric runs): negative in compressions and shocks |
| `HELICITY` | `m s-2` | Helicity density u·ω, ω = ∇×u. 3D only: in 2D ω is normal to u, and `HELICITY` is an error |
| `ENSTROPHY` | `s-2` | Enstrophy \|ω\|² / 2 |
| `STRAIN_RATE` | `s-1` | Strain-rate magnitude \|S\| = √(2 S_ij S_ij), as LES models use it |
| `CP` | `1` | Pressure coefficient (p − p_ref) / q_ref, q_ref = ρ_ref \|u_ref\|² / 2 of `[output] reference = {rho, u, p}`; the same definition and reference as the wall probes' `CP`. Without a reference it is an error that asks for one |
| `U_ABS_X`, `U_ABS_Y`, `U_ABS_Z` | `m s-1` | With a rotating [`[frame]`](sources.md#rotating-frame): the absolute velocity u + Ω × r, the velocity in the laboratory frame of each cell center (`U` is relative to the frame). `U_ABS_Z` is 3D only. Without a frame they are errors: `U` is then absolute |
| `ROTHALPY` | `m2 s-2` | With a rotating `[frame]`: the rothalpy h + \|u\|² / 2 − \|Ω × r\|² / 2 of the relative velocity u, constant along the relative streamlines of a steady, inviscid, adiabatic flow in the frame, as the total enthalpy is in a fixed one |

S and Ω are the symmetric and antisymmetric parts of the velocity
gradient ∂u_i/∂x_j. A 2D run treats its flow as a 3D one
with no third velocity component and no variation along z, so that Q and
λ₂ mean what they do in 3D; axisymmetric runs add the hoop strain
u_r / r to the gradient. In 2D, λ₂ = −Q for an incompressible flow,
so `LAMBDA2` adds little to `Q_CRITERION` there.

Pitfalls: both vortex criteria are squares of gradients, so their magnitude
scales with the flow's rate squared; pick isosurface levels relative to a
reference rate (e.g. Q = 0.1 (U/D)²) rather than absolute values. On coarse
meshes the gradients, and hence the criteria, are smoothed. `SCHLIEREN` spans
orders of magnitude between shocks and the rest of the flow; a logarithmic
color map or exp(−k \|∇ρ\| / max \|∇ρ\|) in
ParaView's calculator shows both. `P0`, `T0` and `SOUND_SPEED` of mixtures use
the frozen γ, consistent with `MACH`; they are not the stagnation state of a
reacting or equilibrium expansion. The wall quantities `Y_PLUS`, `CF`,
`TAU_W` and `Q_W` are [boundary probe](probes.md#boundary-data) variables,
which `[output] reference` also serves.

### Mixture fields

Fields of gas mixtures, relative to the streams, species and definitions of
`[output.mixture]` ([keys](../input.md#outputmixture)):

```toml
[output.mixture]
fuel = "fuel_inlet"                      # a [[boundaries]] name, or {X = {CH4 = 1.0}}
oxidizer = {X = {O2 = 1.0, N2 = 3.76}}
progress = {species = ["CO2", "CO"], burnt = 0.15}

[[write_data]]
prefix = "solut/flame"
interval = 200
fields = ["T", "HRR", "MIXTURE_FRACTION", "PROGRESS_VARIABLE", "FLAME_INDEX", "SCALAR_DISSIPATION"]
```

| Name | Units | Definition |
|---|---|---|
| `MIXTURE_FRACTION` | `1` | Bilger's mixture fraction Z = (β − β_O) / (β_F − β_O), β = 2 Z_C / W_C + Z_H / (2 W_H) − Z_O / W_O of the element mass fractions ([Bilger, Stårner & Kee 1990](../references.md#bilger-starner-kee-1990)), β_F and β_O those of the `fuel` and `oxidizer` streams: 1 in the fuel, 0 in the oxidizer, conserved by reactions |
| `PROGRESS_VARIABLE` | `1` | c of `progress`: Σ Y_k of its `species` divided by `burnt` (without `burnt`, the raw sum); or (T − T_unburnt) / (T_burnt − T_unburnt) |
| `C_NORM` | `1` | `gas = "flamelet"` only, without `[output.mixture]`: the table's normalized progress variable Λ = (C − C_min) / (C_max − C_min) at the cell's Z, FPVgen's Λ ([Tabulated chemistry](flamelet.md#output)) |
| `FLAME_INDEX` | `1` | Takeno's flame index ∇Y_F·∇Y_O / (\|∇Y_F\| \|∇Y_O\|) of `fuel_species` and `oxidizer_species` ([Yamashita, Shimada & Takeno 1996](../references.md#yamashita-shimada-takeno-1996)): +1 where the gradients align (premixed), −1 where they oppose (non-premixed), 0 where either vanishes. Euler runs too |
| `SCALAR_DISSIPATION` | `s-1` | χ = 2 D \|∇Z\|² ([Peters 2000](../references.md#peters-2000)), with D = λ / (ρ c_p) of each cell (a unity-Lewis diffusivity). Needs `navier_stokes`, which has λ |

The mass-fraction gradients of `FLAME_INDEX` and `SCALAR_DISSIPATION` are
least squares over the cell's neighbors, the stencil of the velocity
gradient's fallback: the species have no TENO polynomials. Boundary faces
take the prescribed composition of `inlet_state` conditions and the cell's
own elsewhere.

Pitfalls: Z needs streams that differ in β (a fuel with C or H, an
oxidizer with O); species in neither stream (products, diluents) count by
their elements, so Z stays conserved through the flame. Mass fractions of
roughly constant value have gradients of round-off size whose direction is
noise: `FLAME_INDEX` is ±1 there, so read it where the flame is (mask it with
`HRR` or c between 0.05 and 0.95). A progress variable of species needs
`burnt` to reach 1 in the burnt gas; give the burnt gas's sum, e.g. from
`mallard reactor` or Cantera's equilibrium.

### Derived fields after the run

`mallard post derive` sets the case of restart files or snapshots up again
and writes snapshots of the fields of the [derived](#derived-fields) and
[mixture](#mixture-fields) tables above and `VORTICITY`, from the run's own code (reconstruction, gradients and kernels), so they equal
what `[[write_data]]` would have written at those steps, bit for bit from
restart files ([Command line](cli.md#mallard-post-derive)). What only the run
itself records (`CFL`, `TENO_SIGMA`, `P_MAX`) it does not write; `mallard list
fields` names the fields it writes:

```
mallard post derive solut/flow.vtkhdf --fields MACH,P0,Q_CRITERION
mallard post derive solut/restart_*.restart --latest --fields ENTROPY,DILATATION --with-state
mallard post derive solut/flow.vtkhdf --fields CP --reference '{rho = 1.2, u = [30, 0], p = 101325}'
mallard post derive solut/flame.vtkhdf --fields MIXTURE_FRACTION,FLAME_INDEX \
    --mixture '{fuel = "fuel_inlet", oxidizer = "air_inlet"}'
```

The snapshots go to `derived/derived.vtkhdf` (`-o`, `--name`; `.vtu`
without HDF5), with only the fields asked for unless `--with-state` adds
`RHO`, `U`, `P` and `T`. The case's `[output] reference` and
`[output.mixture]` come from the run's input; `--reference` and `--mixture`
give them for runs that set none, or replace them.

**Cost.** Setting the case up costs part of what a run's setup does, mostly
the reconstruction's: with TENO, seconds in 2D and minutes per million cells
in 3D on CPUs, for the central stencils alone, the tables the gradient reads
(about 1 GB in all for 64³ hexahedra at order 5). A run with
`[numerics.face_reconstruction] cache_file` stores the
tables, and `post derive` reads them instead (the run block's relative paths,
`cache_file` among them, resolve from the run's directory), which takes seconds; each snapshot then costs one gradient pass. For a few
snapshots of a large 3D case without a cache, ParaView's `Gradient` filter is
quicker and lighter, with a lower-order gradient
([benchmark](../design/output_reader.md#cost-against-paraview)).

### Which format

| `format` | Opens in | Files |
|---|---|---|
| `vtkhdf` (default) | ParaView 5.12+ (6.0+ for a series of the mesh and its [particles](#particle-snapshots)), PyVista, the [Python package](python.md), h5py | One file per snapshot, the mesh once, and a series file that opens as one file of every snapshot; or each snapshot whole (`series = false`) |
| `xdmf` | VisIt, meshio, ParaView of any version ([open by a path with a directory](#xdmf-in-paraview)); the [Python package](python.md), h5py | The mesh once, one HDF5 file of fields per snapshot, and XDMF indexes |
| `vtu` | Anything with a VTK XML reader (e.g. Tecplot), the [Python package](python.md); builds without HDF5 | One file per rank per snapshot, with a `.pvtu` and a `.pvd` series |
| `restart` | Mallard, to continue or remap a run | One file per snapshot |

`vtkhdf` and `xdmf` need a build with HDF5 (parallel HDF5 on several ranks).
Before 0.10.0, `xdmf` was called `format = "hdf5"`, which is now an error since
VTKHDF is HDF5 too; `mallard input upgrade` rewrites it to `"vtkhdf"`.

**VTKHDF, the default.** `format = "vtkhdf"` writes VTK's HDF5 format, which
ParaView 5.12 and later open directly: open `PREFIX.vtkhdf` for the time
series. Each snapshot is a file of its own, `PREFIX_<n>.vtkhdf`, written once
and never changed; its mesh arrays are HDF5 external links to the mesh, stored
once in `PREFIX_mesh.vtkhdf` (in each snapshot instead where the cells change,
as for a region of the solution). `PREFIX.vtkhdf` holds no arrays of its own:
it is an index of HDF5 virtual datasets over the snapshots' files, rewritten
after each snapshot, that ParaView, h5py and Mallard read as one temporal VTKHDF
file. Keep the files together: the index and the links name them relative to
their directory, so the directory can move as a whole. A restarted run keeps
the snapshots up to its restart time and continues the index; a series written
in one file by Mallard 0.10 or earlier is renamed `PREFIX_legacy.vtkhdf` and
indexed as the series' first snapshots. Every rank writes its part with collective I/O (parallel HDF5 on several
ranks), each array in global cell order, so the files are the same on any
number of ranks. Cells touching a curved wall are written as quadratic Lagrange
cells, so ParaView shows the curved geometry. `series = false` writes one file
per snapshot with its mesh, `PREFIX_<n>.vtkhdf`, and the index
`PREFIX.vtkhdf.series` that ParaView opens for the time series: for scripts
that take one snapshot file at a time, or that move or delete snapshots once
they are processed. Read the files in
Python with the [Python package](python.md) (`mallard.open("PREFIX.vtkhdf")`),
or with h5py alone.

**Restarted runs continue the series.** A run resumed from a restart file
numbers its next snapshot after the snapshots up to the restart time, which the
restart file counts, and keeps those entries of the `.vtkhdf.series`, `.pvd` or
`.xmf` index; this holds for every `time_interval` writer, regions included
(`interval` writers are numbered by step). Resuming from an earlier restart file
than the last one rewinds: the entries after the restart time are dropped, and
the files the [run record](#run-record-mallardjsonl) lists for the later steps
of the run's own writers (snapshots, restart files, boundary snapshots) are
moved, before the run writes anything, to `.rewound/<run_id>/` in their
directory (`run_id`: the rewinding run's), so no file is ever written twice
under one name; the `start` record lists them. A probe's HDF5 or VTKHDF file,
which the rewind cuts back to the restart step, is copied there first. If the index is
missing, the run says so, still never overwrites an earlier snapshot, and lists
only the snapshots it writes. Restart files older than this count number from
the index, as before.

Builds without HDF5 write VTU instead (and say so): one file per snapshot, and
per rank in parallel, assembled by a `.pvtu`, with a `.pvd` series. Set
`format = "vtu"` to choose it explicitly. `format = "xdmf"` writes the mesh
once (`PREFIX_mesh.h5`), one HDF5 file of fields per snapshot and XDMF
indexes (`PREFIX.xmf` for the series), all in global cell order; read it in
Python with the [Python package](python.md) (`mallard.open("PREFIX.xmf")`).

<a id="xdmf-in-paraview"></a>**XDMF in ParaView.** The `.xmf` files name their
HDF5 files relative to themselves, as XDMF allows. ParaView's XDMF reader
(ParaView 6.0.1, Xdmf3) gets this wrong when it is given a bare file name, as in
`pvpython script.py flow.xmf` or `OpenDataFile("flow.xmf")`: it fails to open
`flow.xmfflow_mesh.h5` and aborts with a misleading error about the number of
dimensions. Give it a path with a directory in it: `./flow.xmf`,
`solut/flow.xmf` or an absolute path. The ParaView GUI passes absolute paths, so
files opened from it are not affected. VTKHDF does not have this problem.
Mallard does not write absolute paths into the `.xmf` files, because then a run
directory could no longer be moved or copied.

**Asynchronous and compressed output.** Writing large snapshots can take longer than many steps. By default (`[output] async = true`) each snapshot is copied out and written on a background thread while the run goes on, with the same files byte for byte as `async = false`; `io_threads` copies and compresses on several threads (GPU runs leave the host cores idle):

```toml
[output]
io_threads = 8              # async = true is the default

[[write_data]]
prefix = "solut/flow"
interval = 500
fields = ["RHO", "U", "P", "T"]
compression = "zlib"       # lossless; readable by any ParaView
relative_error = 1e-4       # optional: lossy, |x' - x| <= 1e-4 |x| per value
```

Compressed VTU uses VTK's own zlib compressor and compressed VTKHDF and HDF5 the standard shuffle and deflate filters, so ParaView and h5py read them unchanged. VTU and restart compression needs a build with `-DMallard_ENABLE_ZLIB=ON`. `relative_error` rounds each value to the fewest mantissa bits within the bound (the mesh stays exact), which compresses smooth fields several times further; restart files are always lossless. On 4.2M quads on an A100, a VTU snapshot of `RHO`, `U`, `P`, `T` is 474 MB, 164 MB with `zlib` and 59 MB with `relative_error = 1e-4`.

Pitfalls: the run's summary reports the time spent writing; if each file takes longer to write than the steps between files, the run waits for the previous file anyway (write less often, or compress with more `io_threads`). Errors writing a file surface at the next file or at the end of the run, which waits for every file; a run killed outright (e.g. `kill -9`) can leave the file being written incomplete, while the files before it are complete. VTKHDF and HDF5 output on several ranks stays synchronous (parallel HDF5 calls MPI only from the main thread).

**Restart files** (`format = "restart"`) are described in
[Initialization and restarts](initialization.md#restarts).

### High-order view

A TENO run knows more than its cell averages: inside each cell, the
reconstruction's central polynomial of degree `order - 1`. Every whole-mesh
`vtkhdf` or `vtu` snapshot writer of a TENO run also writes that, as the
**high-order view** `PREFIX_high_order...`, beside its own files, in the same
format and layout (`PREFIX_high_order.vtkhdf`, or `PREFIX_high_order.pvd` and
its `.vtu` files). `high_order = false` writes the cell values alone:

```toml
[[write_data]]
prefix = "solut/flow"
interval = 500
fields = ["RHO", "U", "P", "MACH"]
# high_order = false    # the cell values alone
```

The run's **Output** table lists the view and its degree with the entry, and
the resolved input of every output file's [run block](#run-block) holds the
`high_order` value the entry used.

Each cell is a VTK Lagrange cell of the polynomials' degree (order 3:
quadratic, order 5: quartic), and its nodes hold the fields
the entry writes from the polynomial: `RHO`, `RHOU`, `RHOE`, `U`, `P`, `T`,
`H`, `MACH` and their components, from the point values of the conservative
variables. Other fields (`TENO_SIGMA`, `CFL`, statistics, ...) are cell data
of the view, so one file shows them all. Open `PREFIX_high_order.vtkhdf` (or
`.pvd`) in ParaView and raise **Nonlinear Subdivision Level** (Properties,
advanced) to 2 or 3 to draw each cell's polynomial instead of its corners.

![The same TENO order 5 snapshot of a density bump on a coarse mesh of quadrilaterals and triangles: flat cell averages, and the high-order view, smooth inside each cell](../images/guide/high-order-view-light.svg#gh-light-mode-only)
![The same TENO order 5 snapshot of a density bump on a coarse mesh of quadrilaterals and triangles: flat cell averages, and the high-order view, smooth inside each cell](../images/guide/high-order-view-dark.svg#gh-dark-mode-only)

The solution files are unchanged, byte for byte, and restart files stay cell
averages: nothing reads the view back. Its nodes are not shared between
cells, so the jumps between neighbors' polynomials, the scheme's own
discontinuities, stay visible; with `continuity = "C0"` they are
([continuous volumes](#continuous-volumes)). Troubled cells take the polynomial the
stencil selection chooses for the whole cell ([below](#troubled-cells)), as
[probes](probes.md) with `sampling = "point"` do; nodes whose values leave
the admissible states, and troubled cells whose polynomial does at a face
point, hold the cell's average; the view's
[snapshot block](#snapshot-metadata) says so (`value = "point_value"`, with
the reconstruction and its fallback). Triangles, quadrilaterals,
tetrahedra, hexahedra and prisms are Lagrange cells of their shape; each
pyramid is two Lagrange tetrahedra, which VTK draws, probes and resamples
like any cell (VTK 9 has no Lagrange pyramid), its cell data repeated on
both. Cells on [curved boundaries](meshes.md#curved-boundaries) keep their
shape: nodes on a curved face lie on the exact curve or surface, the others
on the cell's quadratic geometry. On straight cells the drawn field is the
polynomial exactly; on curved cells it is exact at the nodes. Rationale, node orderings and costs: [design
note](../design/high_order_output.md).

#### Troubled cells

A troubled cell (`TENO_SIGMA` at or above `troubled_threshold`) has no single
polynomial in the flux, which selects among the central and sector stencils
face by face and per characteristic variable
([TENO-E](../theory/finite_volume.md#teno-e), "Smooth and troubled cells").
Output gives it the polynomial that selection would choose for the whole
cell, with the flux's smoothness indicators, weights and adaptive cutoff
`C_T`: per variable, the central polynomial where it passes the cutoff, else
the mean of the sector polynomials that do (at order 4 the face rule
counts if it would reject the central polynomial on any face). With
`bound_preserving = true` its deviation from the mean is scaled as the
flux's is, by the values at the output points. Just above
`troubled_threshold` the cutoff is `1e-10`, so a smooth feature flagged on a
coarse mesh almost always keeps its central polynomial: its cells curve like
their neighbors. The one approximation is that the choice is made on each
output variable (the conservative ones) rather than on the flux's
characteristic variables of each face; it is exact wherever the central
polynomial passes, and with `characteristic = false` it is the flux's own
choice (at order 4 except on faces the face rule decides).

**Use it to look, not to measure.** ParaView's filters on the view (contours,
slices, integrals, plots over lines) act on the values at the nodes and VTK's
interpolation between them, not on the cell averages the solver conserves;
take quantitative results from [probes](probes.md) (`sampling = "point"` for
the same point values), [`[integrals]`](statistics.md) and
[statistics](statistics.md), or from the solution files.

**Size.** The view holds `(p+1)^2` (2D quadrilaterals) or `(p+1)^3` (hexahedra)
nodes per cell for degree `p`, each with its coordinates: at order 5 about 25
times a 2D snapshot of the same fields, 125 times in 3D. On 32 x 32 x 32
hexahedra (TENO order 5, fields `RHO`, `U`, `P`, `T`, 2 CPU threads), each
1.7 MB snapshot comes with a 197 MB view, and the view's mesh file is 131 MB;
writing the view adds about 0.1 s of wall time per snapshot. Where that is
too much, write the view less often in an entry of its own, or set
`high_order = false`. `mallard check` prints each entry's bytes per snapshot,
with and without the view, in its **Output** section, and warns
(`W-OUTPUT-SIZE`) above 10 GB per snapshot.

For a run written without it, `mallard post derive --high-order on` writes
the view afterwards. From restart files, which hold the cell averages, it is
the view the run would have written:

```sh
mallard post derive solut/restart_000500.restart --fields MACH --with-state --high-order on -o view
```

MUSCL and first-order runs have no polynomial beyond the average, and
entries without a field of the state have nothing to put at the nodes: they
write no view, and `high_order = true` is an error there. `xdmf`, restart and
volume region writers hold cell values of their own and take no `high_order`
key. Boundary zones, cut planes and surfaces are drawn from the polynomials
too: [surfaces from the polynomials](#surfaces-from-the-polynomials).

### Snapshots of regions

Large runs need the whole field rarely and a few planes, a near field or the
walls often. `region` writes just that, at its own interval, with the same keys
as a whole-mesh snapshot:

```toml
[regions]
near_field = {type = "sphere", center = [0, 0, 0], radius = 0.05}
x1 = {type = "cut_plane", point = [0.01, 0, 0], normal = [1, 0, 0]}
x2 = {type = "cut_plane", point = [0.02, 0, 0], normal = [1, 0, 0]}
x3 = {type = "cut_plane", point = [0.04, 0, 0], normal = [1, 0, 0]}

[[write_data]]                # the cells of a volume
prefix = "solut/near"
time_interval = 1e-4
region = "near_field"
fields = ["RHO", "U", "P"]

[[write_data]]                # three slices: solut/x_x1.vtkhdf, solut/x_x2.vtkhdf, solut/x_x3.vtkhdf
prefix = "solut/x"
time_interval = 2e-5
regions = ["x1", "x2", "x3"]
fields = ["U", "P", "MASS_FLUX"]

[[write_data]]                # a boundary zone, by its name
prefix = "solut/wall"
interval = 50
region = "cylinder"
fields = ["P", "T"]
```

![A disk's cells with their REGION_FRACTION, and their pressure with three slices across the field, on a triangle mesh](../images/guide/region_snapshots-light.svg#gh-light-mode-only)
![A disk's cells with their REGION_FRACTION, and their pressure with three slices across the field, on a triangle mesh](../images/guide/region_snapshots-dark.svg#gh-dark-mode-only)

What a snapshot holds depends on the region's dimension:

| Region | Written | Values |
|---|---|---|
| A volume (an area in 2D): any region of [`[regions]`](geometry.md#regions), e.g. `sphere`, `box`, booleans | The cells it covers (cell fraction above 0), as a mesh of its own: only their nodes, curved cells as quadratic ones; a [moving](geometry.md#moving-regions) region or a `where` region [of the solution](geometry.md#regions-defined-by-the-solution), the cells it covers at each write | The cells' fields, and `REGION_FRACTION`, each cell's [volume fraction](geometry.md#regions-on-a-mesh) of the region |
| `"domain"` | The whole mesh, as without `region` | The cells' fields |
| A boundary zone, by its name | Its faces: polygons (3D), a polyline (2D); with TENO, [Lagrange cells](#surfaces-from-the-polynomials) | Point values of the wall-side cell's polynomial at the nodes of each face (with `high_order = false`, at the face centroids, as a [boundary probe](probes.md#boundary-data) with `sampling = "point"` writes them), wall quantities included; other cell fields (`P_MAX`, `HRR`) from each face's cell |
| A surface, curve or points of [`[regions]`](geometry.md#surfaces-and-curves-on-a-mesh) (`filled = false`, `boundary`, flat disks, circles, ...) | Its elements on the mesh: polygons (3D), segments (2D), points; an `isosurface` or another surface [of the solution](geometry.md#regions-defined-by-the-solution), the elements extracted at each write; with TENO, surfaces and curves as [Lagrange cells](#surfaces-from-the-polynomials) | Point values at each element's nodes (with `high_order = false`, its center, with its measure), with its normal; other cell fields from the element's cell |
| A cut plane or other [probe type as a region](geometry.md#probe-types-as-regions) | The exact cut of the mesh, or the resampled surface, curve or points; with TENO, a cut plane as [Lagrange cells](#surfaces-from-the-polynomials) | Point values of the reconstruction, as a [probe](probes.md) of it with `sampling = "point"`; fluxes (`MASS_FLUX`, ...) through surfaces and 2D curves; other cell fields from the cell of each sample |

A volume is written by every rank in global order, like the whole mesh;
`compression`, `relative_error` and `series` apply as they do there. A boundary
zone, cut plane, surface, curve or points is written as a probe writes it, by
the same code: `vtkhdf` writes one PolyData file per snapshot,
`PREFIX_<step>.vtkhdf`, its geometry in `PREFIX_mesh.vtkhdf` unless it changes,
and the series file `PREFIX.vtkhdf` over them (`series` is always on), `vtu`
one VTK PolyData file per snapshot,
`PREFIX_<step>.vtp`, and the `PREFIX.pvd` series. Written as Lagrange cells,
they are VTK UnstructuredGrid instead, in the same files (`.vtu` for the `.vtp`
ones). Its `fields` are sampled
as [`[[probes]]`](probes.md) sample them (`U` writes `U_X`, `U_Y`, `U_Z`);
any other variable of a snapshot (`HRR`, `P_MAX`, `MEAN_P`, ...) takes the value
of the cell holding each sample. Either kind is
the same on any number of ranks, takes [units](#units) and descriptions, and
continues its series on restart. Every region is also written at the end of the
run, as the whole mesh is.

Pitfalls:

- A slice is sampled where the plane cuts each cell, from the reconstruction:
  the values are those of a [probe](probes.md#cut-planes-and-surfaces) of the plane, not
  a cell average. Across a shock, use a volume region around it instead.
- On a surface, curve or points, `RHO`, the primitives and `Y_<s>` are point
  values, while cell fields such as `HRR` or `MEAN_*` are the averages of the
  cells the samples lie in: first order across the cell. So is `VORTICITY`,
  and the other fields of the velocity gradient, except on
  [Lagrange cells](#surfaces-from-the-polynomials).
- A volume region much smaller than a cell can cover no cell, which is an error.
  A region that moves or follows the solution may cover none at some write:
  that snapshot has no cells (no elements), and the series goes on.
- The cells or elements of a region that moves or follows the solution change
  from one snapshot to the next: each is a mesh of its own, and ParaView's
  filters that assume one mesh over time (Temporal Statistics, Particle
  Tracer) do not apply to it.
- A boundary zone's samples lie at the face centroids, on the wall: `P` is the
  reconstruction's wall pressure, not the first cell's average. Cell fields
  such as `P_MAX` are still the cell's.
- Regions are written as `vtkhdf` or `vtu` only, not as `xdmf`.
- `compression` on a region of lower dimension, alone in its entry, is an
  unused key: those files are small and written uncompressed.

#### Surfaces from the polynomials

In a TENO run, a boundary zone, a cut plane, and a surface or curve of
[`[regions]`](geometry.md#surfaces-and-curves-on-a-mesh) (an `isosurface`
included) are written from the reconstruction's polynomials: each element is a
VTK Lagrange cell of their degree, `order - 1`, a triangle or quadrilateral in
3D and a curve in 2D, and its nodes hold the values of the polynomial of the
element's cell, of the wall-side cell on a boundary. Other polygons (the cut of
a hexahedron can have five or six corners) are fans of triangles from their
first corner, the same on every rank. `high_order = false` writes one value
per element instead:

```toml
[[write_data]]
prefix = "solut/x"
time_interval = 2e-5
regions = ["x1", "x2", "wing"]
fields = ["U", "P", "Q_CRITERION", "TAU_W"]
# high_order = false   # one value per element
```

![The high-order view of a TENO order 5 run on a coarse mesh, and a cut line and a wall of it: one value per element, flat across each, and Lagrange curves of degree 4 that follow the field inside each element](../images/guide/surface-high-order-light.svg#gh-light-mode-only)
![The high-order view of a TENO order 5 run on a coarse mesh, and a cut line and a wall of it: one value per element, flat across each, and Lagrange curves of degree 4 that follow the field inside each element](../images/guide/surface-high-order-dark.svg#gh-dark-mode-only)

On the left, the [high-order view](#high-order-view) of the same run, each
cell's own polynomial. The mesh is deliberately coarse: it under-resolves the
bump, so 23 of its 36 cells are troubled, which a mesh that resolves the bump
avoids. Where the stencil selection rejects the central polynomial, as in the
left column's second cell, the view shows the mean of the sector polynomials
that pass, flatter than its neighbors, and the contours break at its faces.

At the nodes:

- `RHO`, `RHOU`, `RHOE`, the primitives, `T`, `H`, `MACH`, `SOUND_SPEED` and
  `Y_<s>` are the polynomial's point values. Troubled cells (`TENO_SIGMA` at
  or above `troubled_threshold`), where the flux chooses among candidate
  stencils face by face, take the polynomial that selection chooses for the
  whole cell, as in the [high-order view](#troubled-cells) and as
  [probes](probes.md) with `sampling = "point"` do; on a coarse mesh, where a
  smooth feature can be troubled (the sensor measures the spread of the
  density over the stencil), that is almost always the central polynomial,
  so those elements curve too. Nodes whose values leave the admissible
  states, and troubled cells whose polynomial does at a face point, take the
  linear least-squares values.
- `VORTICITY` (`VORTICITY_X`, `_Y`, `_Z` and `HELICITY` in 3D),
  `Q_CRITERION`, `LAMBDA2`, `SCHLIEREN`, `DILATATION`, `ENSTROPHY` and
  `STRAIN_RATE` come from the polynomial's derivatives there, in place of the
  cell's gradient.
- Wall quantities (`TAU_W`, `CF`, `Q_W`, `U_TAU`, `Y_PLUS`, the tractions)
  and the diffusive fluxes take the polynomial's derivatives along the wall
  and the difference to the wall state across it, as the viscous flux does:
  the polynomial of a wall cell fits the mirrored states of its ghost cells,
  and its own normal derivative there is less accurate than that difference.
- Fluxes through the elements (`MASS_FLUX`, ...) are point values of the
  fluxes at the nodes.

Cell fields stay the value of the element's cell at all its nodes: `MEAN_*`
and the other statistics (accumulated as cell averages, with no
reconstruction of their own), `HRR`, `P_MAX`, `CFL`, `TENO_SIGMA` and the
other fields of the cell. The element's `AREA` is not written (its nodes'
coordinates give it), and nodes on a curved wall lie on the straight face.

The nodes are not shared between elements, so the jumps between neighbors'
polynomials stay visible, as in the high-order view. In ParaView, raise
**Nonlinear Subdivision Level** to 2 or 3 to draw each element's polynomial.
The files are the same on any number of ranks, threads and partitions.

**Size.** A Lagrange element of degree `p` holds `p + 1` nodes in 2D,
`(p + 1)^2` as a quadrilateral and `(p + 1)(p + 2)/2` per triangle of a
polygon with `n` corners (`n - 2` of them) in 3D, each node with its
coordinates and normal. At order 5 the field data is 5 times that of one
value per element in 2D, 25 times on a wall of quadrilaterals and about 43
times on an oblique cut of a hexahedral mesh, whose polygons have 3 to 7
corners. Each file also holds the run's metadata, so whole files grow less:
measured on a 64 x 64 mesh, 2D cut and wall files are 0.8 times their size
with one value per element; on a 24^3 mesh, a wall's files are 2.3 times and
an oblique cut's 4.4 times. Surfaces stay small beside the whole mesh.

#### Continuous surfaces

```toml
[[write_data]]
prefix = "movie/q"
format = "vtu"
region = {type = "isosurface", field = "Q_CRITERION", value = 1.7e6}
time_interval = 1.0e-2
fields = ["U"]
continuity = "C0"   # default "discontinuous"
```

By default each element of an isosurface or cut plane comes from its own
cell: the cut of the cell's linear level, and the values of the cell's
reconstruction. Neighboring cells disagree where their elements meet, so the
surface has seams and cracks, which flat shading makes plain.
`continuity = "C0"` writes it smoothed instead, from the **C0 projection** of
the reconstruction:

- at each mesh node, every cell sharing it evaluates its reconstruction
  polynomial there (with MUSCL the linear reconstruction, not the cell
  average; in troubled TENO cells the polynomial the stencil selection
  chooses, as point probes do), and the node takes their average;
- the field is the interpolant of the projected values on each cell's
  simplices (faces of more than three nodes split about their center, cells
  about theirs), linear with MUSCL and of the polynomials' degree with TENO
  (below). It is continuous, C0, across faces but not differentiable there;
- an isosurface is cut from this field of its `field`, a cut plane from its
  plane (clipped to its `bounds`, if it has them), and the surface of a
  single shape (a `sphere`, `box`, ... with `filled = false`, not combined
  with other regions) at the zero of the shape's exact signed distance, so its vertices
  lie on the shape. The surface is watertight: neighboring triangles
  (segments in 2D) share their vertices, and a bounded cut plane is open
  only along its box. The fields of the reconstruction (the state, its
  derived fields, `VORTICITY`, `Q_CRITERION`, ...) are point data at the
  vertices, interpolated from the nodes; a `NORMAL` per vertex is the sum of
  its triangles' area vectors, normalized, along the gradient of the
  projected field. Cell fields (statistics, `HRR`, `TENO_SIGMA`, `CFL`, ...)
  stay cell data of each element's cell, as do, on these surfaces, the mass
  fractions `Y_<s>`.

The file says it is smoothed: its snapshot block has `"continuity": "C0"`,
VTK files a `CONTINUITY` string in their field data, and `vtkhdf` files a
`continuity` attribute. The isosurface of the averaged field is not the
isosurface of the cells' own reconstructions: the average lowers peaks a cell
wide, so small structures can shrink or vanish. It is a view, not a
measurement; `"discontinuous"`, the default, is unchanged.

![The same isocurve of a MUSCL run on a coarse triangle mesh, written per cell, with gaps and overlaps between cells, and smoothed by the C0 projection, a closed curve, against the exact isocurve](../images/guide/continuous-surfaces-light.svg#gh-light-mode-only)
![The same isocurve of a MUSCL run on a coarse triangle mesh, written per cell, with gaps and overlaps between cells, and smoothed by the C0 projection, a closed curve, against the exact isocurve](../images/guide/continuous-surfaces-dark.svg#gh-dark-mode-only)

The field has the degree of the reconstruction's polynomials: 1 with
MUSCL, and with TENO of order k, k - 1. At degree q > 1 every simplex edge
the surface crosses also carries q - 1 equispaced points inside it, each
averaged, like the nodes, over the cells sharing the edge. The vertex is
where the level's polynomial through the edge's q + 1 points is zero, and
the fields there come from the same polynomials, so the surface and its
values converge at the reconstruction's order rather than at second order.
The triangles between the vertices are flat.

Nodes on a periodic boundary are one point with their copies across it, so
the surface meets both ends of the period with the same values (unless the
periodicity rotates, where each side keeps its own).

The values are the same on any number of ranks, threads and partitions: each
point sums its cells in the order of their global ids, the halo's values
from their owners. For now the projection writes isosurfaces, cut planes,
surfaces of single shapes, volumes and boundary zones (below) of
`[[write_data]]` and the samples of [probes](probes.md#continuous-values).
On meshes with [curved boundaries](meshes.md#curved-boundaries) all of them
are written; isosurfaces, cut planes, and shapes are cut from the curved cells'
straight versions, so near a curved wall they end at its straight faces.
`mallard post
extract` and `mallard post derive` take `--continuity C0` to write surfaces
from saved restarts and snapshots.

#### Continuous volumes

```toml
[[write_data]]
prefix = "flow"
time_interval = 1.0e-2
fields = ["RHO", "U", "P", "T", "CFL"]
continuity = "C0"
```

A snapshot of the whole mesh, or of a volume region, holds one value per
cell by default, which ParaView paints flat. `continuity = "C0"` writes the
fields of the reconstruction (the state, its derived fields, `VORTICITY`,
`Q_CRITERION`, ...) as point data at the mesh nodes instead, each the average
over the cells sharing the node of their reconstruction there, exactly the
nodes of the continuous surfaces above. The viewer interpolates them across
each cell, so contours and colors are continuous. Cell fields (statistics,
`CFL`, `REGION_FRACTION`, ...) stay cell data. A volume region's nodes carry
the values of the whole mesh: the average includes the cells outside the region.

The mass fractions `Y_<s>` of a mixture are point data too, from the
polynomials the step gives the species at the faces:

- first order: the cell values;
- MUSCL: the step's limited linear reconstruction, its limiter run again on
  the written state;
- TENO: in smooth cells the step's polynomial; in troubled cells the step
  picks the stencils of each face separately, from the entropy field there,
  so the output picks them once for the whole cell, from the cell's own
  state, and averages the stencils kept as the step does. This is the
  step's polynomial wherever every face of a troubled cell keeps the central
  stencil, and an approximation of it where the faces chose differently.
  The step's bound-preserving factor scales both.

The step keeps each mass fraction in [0, 1] at the face points only, so at
the nodes, and between them, the values can leave [0, 1] slightly. They sum
to one at every point, to round-off. Snapshots without `continuity = "C0"`
and their high-order view keep the mass fractions as cell data.

![A MUSCL run on a coarse triangle mesh written with one value per cell, flat and stepped, and as the C0 projection, one value per node interpolated across each cell, smooth](../images/guide/continuous-volumes-light.svg#gh-light-mode-only)
![A MUSCL run on a coarse triangle mesh written with one value per cell, flat and stepped, and as the C0 projection, one value per node interpolated across each cell, smooth](../images/guide/continuous-volumes-dark.svg#gh-dark-mode-only)

`vtkhdf`, `vtu`, and `xdmf` write it, compressed and rounded as
any snapshot; the files are labeled like the surfaces', and xdmf marks the
fields `Center="Node"`. The values are the same on any number of ranks.
Restart files hold cell averages, so `"C0"` is an error there. The
projection runs on the device, inside the step graph with queued steps,
and the snapshot is staged like any other, the same bit for bit.

With TENO the node values are still linear between the nodes; the
[high-order view](#high-order-view), on by default, is written continuous
too. Its Lagrange cells share the nodes they have in common, one point each
(on a pyramid's base, split into two tetrahedra, the nodes of the
neighboring hexahedron's face), and each point holds the average of the
polynomials of the cells sharing it there; nodes inside a cell keep its own
polynomial. The view is then continuous at the reconstruction's degree, and
labeled `continuity = "C0"` like the snapshot, with the same values on any
number of ranks. On curved cells the nodes lie on the cells' exact shape, the
walls' on their surfaces; a point shared by several cells is placed where the
lowest-numbered of them puts it, the same on any number of ranks.

#### Continuous boundary zones

A snapshot of a boundary zone (`region = "wall"`) holds one value per face by
default: the boundary condition's state there. With `continuity = "C0"` each
node of the zone takes the average of the states of the zone's faces sharing
it, so a no-slip wall has zero velocity at every node and the values are
continuous along the zone. The faces share their nodes (in 2D, the zone is a
polyline through them), the fields of the reconstruction are point data with a
`NORMAL` per node, the faces' area-weighted normals summed and normalized, and
`AREA` stays cell data. Nodes on the zone's border average only the zone's
faces. The values are the same on any number of ranks.

### Particle snapshots

With [`[particles]`](particles.md), `particle_fields` adds the particles to a
`[[write_data]]` entry's snapshots: each particle's position and `ID`, and the
variables listed, at every write of the entry, whatever wrote it (its interval,
the start and end of the run, a stop or checkpoint request, a trigger, the last
valid state of a diverging run):

```toml
[[write_data]]                # the gas and the particles in one series
prefix = "solut/flow"
time_interval = 0.1
fields = ["RHO", "U", "P"]
particle_fields = ["V", "T_P", "RESIDENCE"]

[[write_data]]                # the particles in a sphere, alone
prefix = "solut/near"
interval = 20
particle_fields = ["U", "V"]
region = {type = "sphere", center = [0, 0, 0], radius = 0.05}
```

`particle_fields` takes the variables of particle expressions (`RHO`, `U`, `P`,
`T`, the gas at each particle, and `V`, `T_P` and `D_P`, its velocity, temperature
and diameter), a droplet's mass `M_P` and the names of [`[[particles.quantities]]`](particles.md#per-particle-quantities);
a vector goes by its name (`U`, `V`) and is written with 3 components, zero z
in 2D. The positions are the snapshot's points and its time is the snapshot's,
so `x`, `y`, `z` and `t` are not listed. `region`, a volume (an area in 2D),
keeps the particles inside it, as it keeps the cells; it must be analytic and
not move. A surface or curve has no particles in it: count the particles
crossing it with [`[[particles.crossings]]`](particles.md#particle-crossings),
or count them per interval with [`[[particles.fluxes]]`](particles.md#particle-fluxes).

Each snapshot's particles are a file of their own,
`PREFIX_particles_<n>.vtkhdf` (`<n>` numbered as the mesh's snapshots), and a
series file indexes them, as for the mesh:

| Entry | Series file |
|---|---|
| `fields` and `particle_fields` | `PREFIX.vtkhdf`, a VTKHDF `PartitionedDataSetCollection` of two blocks, `mesh` and `particles`, each with its own steps: ParaView 6.0 and later open it as one dataset over time (`mallard check` warns, `W-PARAVIEW-VERSION`) |
| the same with `particles = "separate"` | `PREFIX.vtkhdf`, the mesh as without `particle_fields`, and `PREFIX_particles.vtkhdf`, the particles: ParaView 5.12 and later |
| `particle_fields` alone | `PREFIX_particles.vtkhdf` |

With `series = false`, the particles are indexed by
`PREFIX_particles.vtkhdf.series` and the mesh by `PREFIX.vtkhdf.series`. An
entry with `particles = "separate"` writes exactly what two entries of the same
prefix write, one with its `fields`, one with its `particle_fields`.

A particle file is a VTKHDF `PolyData` of one vertex per particle, with
`PointData/ID` and a `PointData` array per variable, units and descriptions as
attributes, as for the mesh; its number of particles changes from one snapshot
to the next as particles leave. Each rank writes its own particles with
collective I/O, after those of the ranks before it, so the order of the
particles in a snapshot depends on the rank count and step graphs: match
particles across snapshots or runs by `ID`, which is the same on any rank
count, as every value is. A particle file's snapshot block is its root dataset
`mallard_snapshot`; a collection's are listed under
[Snapshot metadata](#snapshot-metadata).

Particles are written as `vtkhdf` only, which needs HDF5 (parallel HDF5 on
several ranks), and asynchronously as the mesh is. A restarted run continues
the particle series as it continues the mesh's. Restart files always carry
every particle, with or without `particle_fields`. In Python, h5py reads the
particle files (`f["VTKHDF/Points"]`, `f["VTKHDF/PointData/ID"]`), and
`mallard info`, `mallard diff` and the [Python package](python.md) read the
mesh block of a collection as they read a mesh series.

## Mesh and stencil fields

Where a mesh is poor, and which cells each cell's reconstruction reads, as
fields to view in ParaView and a file of every stencil. Use them when a run
diverges or loses accuracy near a cell, before a long run on a new mesh, and to
see what a wall, a periodic seam or a partition does to the stencils.

```sh
mallard check input.toml --mesh-fields mesh                    # mesh_000000.vtkhdf: quality and stencil fields
mallard check input.toml --mesh-fields mesh --cells 120,4031   # and those cells' stencils: fields and mesh_stencils.h5
mallard check input.toml --mesh-fields mesh --region '{type = "disk", center = [0.5, 0], radius = 0.05}'
mallard check input.toml --mesh-fields mesh --stencils all --weights   # every cell's stencils, with their weights
mallard info mesh.msh --mesh-fields mesh                       # the quality fields of a mesh file alone
```

`--mesh-fields PREFIX` writes `PREFIX_000000.vtkhdf` (`.vtu` in builds without
HDF5), one value per cell of each field below, the
[resolution](input_files.md#resolution) fields of the case, and with `--cells`
or `--region` a field `STENCIL_<id>` per selected cell (the first 64): 1 on the
cells of its central stencil only, 2 of a sector stencil only, 3 of both, 4 on
the cell itself. `--cells` takes global cell ids (from 0, as `mallard check`
reports cells), `--region` a [region](geometry.md#regions), inline or by name,
whose cells to select. With one of `--stencils all`, `--cells` or `--region`, it
also writes those cells' stencils to `PREFIX_stencils.h5` (builds with HDF5).
The stencils are those the case's run builds: its reconstruction, after the
partition, with the mirror images of its boundaries and the reduced degree of
`curved_wall_degree` where it applies. A run writes the same: the fields with `[[write_data]]`,
and every cell's stencils with `[output] write_stencils`:

```toml
[output]
write_stencils = "stencils.h5"   # every cell's stencils, once, at the setup

[[write_data]]
prefix = "solut/flow"
interval = 100
fields = ["RHO", "P", "NON_ORTHOGONALITY", "STENCIL_CONDITION"]
```

| Field | Units | Meaning |
|---|---|---|
| `NON_ORTHOGONALITY` | `degree` | The largest over the cell's faces ([Mesh quality](meshes.md#mesh-quality)) |
| `SKEWNESS`, `VOLUME_RATIO` | `1` | The largest over the cell's faces |
| `ASPECT_RATIO` | `1` | The cell's |
| `STENCIL_SIZE` | `1` | Members of the central stencil: the cell itself, its mirror and periodic images included |
| `STENCIL_SECTORS` | `1` | Sector stencils kept (TENO; 0 otherwise) |
| `STENCIL_DEGREE` | `1` | Degree of the central reconstruction polynomial: the scheme's, lower where `curved_wall_degree` reduces it (curved walls without wall constraints, or a gap between curved walls); 1 with MUSCL, 0 first order |
| `STENCIL_CONDITION` | `1` | 2-norm condition number of the central least-squares fit (TENO) or of the gradient fit (MUSCL): how much the fit amplifies rounding and noise in the cell values. 0 at first order, which fits nothing |
| `STENCIL_WALL`, `STENCIL_SEAM`, `STENCIL_PARTITION` | `1` | 1 where a stencil reaches a wall, a periodic image, or a cell of another rank |
| `STRUCTURED_BLOCK` | `1` | The cell's [structured block](performance.md#structured-fast-path), named by the lowest global id of its cells; -1 outside the blocks |
| `BLOCK_PATH` | `1` | 1 where the reconstruction's block kernel reads the cell's stencil by index (the [block path](performance.md#block-path)) |
| `TENO_TABLE_GROUP` | `1` | TENO: the global id of the cell whose shared central table the cell reads (its own where none is shared); -1 with other reconstructions |

![Non-orthogonality, the condition number of the central fit, and the central stencil of one triangle next to a symmetry boundary (with its five mirror images, hatched) on a mesh of quadrilaterals and triangles, from mallard check --mesh-fields](../images/guide/mesh_fields-light.svg#gh-light-mode-only)
![Non-orthogonality, the condition number of the central fit, and the central stencil of one triangle next to a symmetry boundary (with its five mirror images, hatched) on a mesh of quadrilaterals and triangles, from mallard check --mesh-fields](../images/guide/mesh_fields-dark.svg#gh-dark-mode-only)

![Non-orthogonality on the surface cells of a mesh of hexahedra and prisms, and the central stencil of one cell](../images/guide/mesh_fields_3d-light.svg#gh-light-mode-only)
![Non-orthogonality on the surface cells of a mesh of hexahedra and prisms, and the central stencil of one cell](../images/guide/mesh_fields_3d-dark.svg#gh-dark-mode-only)

**The stencil file** (HDF5) lists, for each selected cell in global order, its
stencils' members, compressed-row style: target `t`'s members are rows
`offsets[t]` to `offsets[t + 1]` of `/stencils/members`.

| Dataset | Per | Holds |
|---|---|---|
| `/stencils/cells` | target | Global id of the target cell |
| `/stencils/offsets` | target, plus one | Its first member row |
| `/stencils/degree`, `condition` | target | As the fields `STENCIL_DEGREE` and `STENCIL_CONDITION` |
| `/stencils/sizes` | target × (1 + faces) | Cells of the central stencil, then of the sector stencil of each face (0 for faces it lacks) |
| `/stencils/reach` | target | Bits: 1 a wall, 2 a periodic image |
| `/stencils/members/cell` | member | Global id of the member cell |
| `/stencils/members/stencil` | member | 0 the central stencil, 1 + k the sector stencil of face k (TENO) |
| `/stencils/members/role` | member | Bits: 1 a mirror image across a boundary face (MUSCL: the boundary's ghost or image value), 2 a periodic image |
| `/stencils/members/face_cell`, `face` | member | The boundary face of a mirror image: the global id of its cell (-1 for none) and its place among that cell's faces (255 for none) |
| `/stencils/members/weights` | member × coefficients | With `--weights`: the member's row of the central or sector fit's pseudo-inverse (TENO), its contribution to each polynomial coefficient (a sector fit's quadratic ones, then zeros), or its weight in each gradient component (MUSCL), each times the member's value minus the cell's (a mirror's: its ghost or image value). First order has none |
| `/partition/rank`, `member_rank` | target, member | The rank that owns each target and member |

Root attributes: `format` (`"mallard-stencils"`), `version` (1), `dimension`,
`scheme` (`TENO`, `MUSCL` or `first_order`), `n_cells` of the mesh,
`weights_width` (coefficients per weight row, 0 without `--weights`) and the
[run block](#run-block) (`mallard_run`). Every dataset but `/partition` is the
same whatever the number of ranks. `tools/mallard/stencils.py` reads it:

```python
import sys; sys.path.insert(0, "tools")
from mallard.stencils import MIRROR, read_stencils
s = read_stencils("mesh_stencils.h5")
st = s.stencil(120)                          # cell 120's members, by name
st["cell"][st["stencil"] == 0]               # its central stencil
st["cell"][(st["role"] & MIRROR) != 0]       # the cells mirrored across a boundary
s.sectors(120)                               # {face: its sector stencil's cells}
```

Pitfalls: a member's `cell` is the cell its value comes from, so a mirror
image or a periodic image has the id of a cell already in the stencil, or far
from it; `role` and `face_cell` say which. The file of every cell is large:
about 1.5 kB per cell in 2D at fifth order, 8 kB with `--weights`, and more in 3D; select cells
with `--cells` or `--region` on large meshes. `STENCIL_PARTITION` and `/partition`
show the partition of the check's or run's ranks: `mpirun -n 8 mallard check
input.toml --mesh-fields mesh` shows that of 8 ranks.

## Run progress

### Terminal output

```toml
[output]
check_interval = 100   # a progress row every 100 steps
```

*Used in:*
[`sod`](https://matthewbonanni.github.io/mallard/docs/examples/#sod),
[`shu_osher`](https://matthewbonanni.github.io/mallard/docs/examples/#shu-osher),
[`riemann_2d`](https://matthewbonanni.github.io/mallard/docs/examples/#riemann-2d),
[`riemann_2d_quads`](https://matthewbonanni.github.io/mallard/docs/examples/#riemann-2d-quads),
[`double_mach`](https://matthewbonanni.github.io/mallard/docs/examples/#double-mach)
and [more](https://matthewbonanni.github.io/mallard/docs/examples/).

Rank 0 prints a header (version, build, device), the setup time of each
stage, then the Mesh, Physics (with the case's units, `physics.units`),
Numerics, Boundaries and Output sections. Each section gives its settings in
words, then its quantities in a table with a units column: the cells and faces,
the extent, cell sizes and owned cells per rank as min and max, the partition's
ranks, halo layers and exchange sizes, the time step or CFL number and the
stops, and the constants of the models: the gas's (`gamma`, `R`, `cp`, `cv`),
the viscosity law's, the source terms', TENO's stencil sizes and switch, the
step controller's tolerances, LES's, TFLES's and PaSR's; the boundaries as
zone, condition, faces and details; the outputs as file, interval (in steps,
or in simulated time) and contents:

```text
== Mesh ===================================================================================
  setting     value
  Type        cartesian_tri
  Cell order  Hilbert curve (auto: 0.195 cache lines per cell, 0.348 in the input order)

  quantity        value    units  basis
  cells           460,800  cells  tri
  faces           692,400  faces
  boundary faces    2,400  faces

  quantity   min        max        units  basis
  x extent   0          4          m      nodes
  y extent   0          1          m      nodes
  cell area  8.681e-06  8.681e-06  m^2    ratio 1
...
== Output =================================================================================
  Intervals in steps, or in simulated time:
  output    file                every    units  contents
  progress  -                   200      steps  a row of the progress table
  vtkhdf    ./solut/dmr.vtkhdf    0.002  s      RHO, U_X, U_Y, P, MACH, SCHLIEREN
```

Then comes one progress row every `[output] check_interval` steps (default 1).
A note above the table says what the columns are, and under the column names a
row gives their units:

```text
       step           t        dt   done    wall/step  throughput        ETA     min rho       min p   max Ma  troubled  written
          -           s         s      %           ms     cells/s    h:mm:ss      kg/m^3          Pa        -         %  files
          0  0.0000e+00  8.78e-04    0.0            -           -          -   1.400e+00   1.000e+00    1.827      0.00  1 vtu, 1 restart
         10  8.6159e-03  8.53e-04   16.7        37.90    1.90e+05    0:00:02   1.399e+00   9.991e-01    1.881      5.72  2 vtu
         20  1.7029e-02  8.28e-04   33.3        34.20    2.10e+05    0:00:02   1.399e+00   9.990e-01    1.882      5.89  3 vtu
         30  2.4894e-02  8.08e-04   50.0        40.50    1.78e+05    0:00:02   1.399e+00   9.989e-01    1.878      6.19  2 vtu, 1 restart
```

| Column | Units | Meaning |
|---|---|---|
| `step`, `t`, `dt` | -, s, s | Step, simulated time and time step |
| `done` | % | Of the run, by whichever stop condition comes first |
| `wall/step`, `throughput`, `ETA` | ms, cells/s, h:mm:ss | Time-stepping wall time per step and cell updates per second since the previous row, wall time to the stop |
| `min rho`, `min p`, `max Ma` | kg/m^3, Pa, - | Positivity and Mach number at a glance, over the cells |
| `troubled` | % | TENO: share of cells selecting stencils (shocks) |
| `min T`, `max T`, `sum Y-1` | K, K, - | Mixtures: temperature range, and the largest \|sum of the mass fractions - 1\| |
| `reacting`, `chem/cell` | %, steps | Chemistry: share of cells advanced, most integrator steps of a cell |
| `written` | files | Files written since the previous row, by kind (`2 vtu, 1 restart`) |

Every column keeps one unit, so a column reads straight down. In a
nondimensional case (`physics.units = "nondimensional"`, [Units](input_files.md#units))
the units row shows `-` for the simulated quantities. The files themselves
are named in the [run record](#run-record-mallardjsonl) and the summary;
`mallard -i input.toml --verbose` adds a line for each between the rows.
Requests acted on during the run (a checkpoint, a stop, a setting changed,
[Run control](running.md)) and a divergence print a remark between the rows:

```text
  >> step 339, t = 0.0610224: stop: stop requested by mallard ctl
```

The run ends with a **Summary**: why and where it stopped, a table of wall
time by phase (setup, time stepping and its chemistry, step graph capture in
CUDA builds, diagnostics, output), the throughput over time stepping alone,
the bytes written and every file kind written, then the
[run health](#run-health). The same information, in machine-readable form,
goes to the run record. Errors go to stderr from any rank. Colors are off when
the output is not a terminal or `NO_COLOR` is set (`CLICOLOR_FORCE=1` forces
them, e.g. under `mpirun`).

For live monitoring and plotting, `mallard -i input.toml --log-format jsonl`
prints on stdout only the run record's `progress` records, one JSON object per
line at each progress row, exactly as `mallard.jsonl` has them, even when
`[output] run_log` is off; the text above goes to stderr:

```sh
mallard -i input.toml --log-format jsonl | jq --unbuffered '[.step, .t, .monitors.min_rho]'
```

### Run record: `mallard.jsonl`

Next to the terminal output, rank 0 writes `mallard.jsonl` (`[output] run_log`):
one JSON object per line ([JSON Lines](https://jsonlines.org)), flushed as
it is written, so scripts and dashboards can follow a running case:

```python
import json
records = [json.loads(line) for line in open("mallard.jsonl")]
progress = [r for r in records if r["type"] == "progress"]
```

A run starting from a restart file appends to the record, so a case continued
several times keeps one history, each part led by its own `start` record, which
names the restart file. Resuming from an earlier restart file than the last one
(a rewind) keeps the records after the restart step, and the `start` record says
which step the record had reached and where it moved the files of those steps.
Each record has a `type`:

| `type` | When | Fields |
|---|---|---|
| `start` | After setup | `schema` (`"mallard-run-log"`), `version` (2), `run_id` (the run's, as in its [run block](#run-block)), `restart_of` (`run_id`, `file` and `step` of the restart file the run started from, `run_id` `null` for a file of a run before 0.10; `null` for a fresh start), `provenance` (the [run block](#run-block); its key keeps its name), `placement` (one object per rank, as the [rank report](parallel.md#the-rank-report) finds it: `rank`, `host`, `threads`, `cpus` (the CPU set before Kokkos starts, e.g. `"0-15"`; `null` where unknown), `cpu_numa`, `omp_bind`, and on GPUs `gpu` (PCI address), `gpu_uuid`, `gpu_index`, `gpu_numa`; `null` where unknown or on CPUs), `setup_phases` (seconds of each setup phase: `max` and `mean` over ranks), `units` (the units of the progress records' quantities, as the CSV files' units lines write them, `"1"` for none: `t`, `dt`, `cfl`, `wall`, ..., and per object `monitors`, `margins` (of `health.margins`), `integrals`, `forces_<zone>` and by probe `probes`, a column each; bytes `B`; in a nondimensional case `"1"` for every physical quantity), `check` (the [check at setup](#the-check-at-setup)); runs started from a restart file: `restart` (`file`, `step`, `t`, and on a rewind `rewound_from`, the last step recorded before it, and `superseded`, the files of the later steps it [set aside](#which-format): `path`, as recorded, and `to`, where the file is now) |
| `progress` | Every progress row | as below |
| `output` | A snapshot completely written (also in the background): the run's output index | `step`, `t`, `kind` (`vtkhdf`, `vtu`, `xdmf`, `restart`, `particles` (a [particle file](#particle-snapshots); in a series of the mesh and its particles, the particle files are in the `vtkhdf` records); probes: `vtp`, `vtkhdf`; `spectra`), `path`, `reason` (as the [snapshot metadata](#snapshot-metadata)'s), `writer` (the `[[write_data]]` prefix, probe or output that wrote it), `run_id`, `complete` (`true`), `bytes` (of its files), `files` (every file of it, each rank's piece too: `path`, `bytes`, `sha256`; a file over one chunk (64 MiB) `sha256_tree`, `chunk_bytes` and `chunks` instead, its [chunk-tree hash](#complete-files); no hash for a [file appended to](#complete-files)) |
| `event` | A request acted on (the rows between progress rows) | `step`, `t`, `kind` (`checkpoint`, `stop`, `set` and `diverged` from [run control](running.md), `set` with also `source` (`"mallard ctl"`, `"SET file"`, `"--set"`) and `setting` (`"key=value"`); `trigger` from [triggers](running.md#triggers), with also `name`, `firing` (1 for the first) and `values`, the values its condition read; `converged` and `wall_time` from the [run health events](#run-health-events), with also `values`), `text` |
| `heartbeat` | Every `[output] heartbeat_interval` of wall time, after the step that reaches it ([run health events](#run-health-events)) | `step`, `t`, `wall` (seconds since the solver started), `steps` (taken since the previous heartbeat) |
| `divergence` | A run that diverged, before its `error` record | the [divergence report](running.md#the-divergence-report): `step`, `t`, `invalid_cells`, `failed` (cells by the quantity that failed first), `box` (their extent), `last_valid` (`step`, `t`, `file`, or `null`), `causes` (most likely first: `kind` (`time_step`, `mesh`, `boundary`, `initial_state`, `chemistry`, `numerics`), `title`, `score`, `evidence`, `fix`), `cell`, `neighbors`, `others` (`id`, `rank`, `x`, `failed`, `rho`, `speed`, `p`, `T`, `cfl`, `quality`, `repaired`, `troubled`), `time_step` (`integrator`, `limit`, `dt`, `dt_cfl1`, `cfl`, `cells_over_limit`), `zones` (`name`, `type`, `near`, and where compared `inadmissible`, `ratio`, `jump`), `history` (the last progress rows), `snapshot`, `units` (of `t`, `dt`, `x`, `rho`, `speed`, `p` and `T`, as the CSV files' units lines write them; `"1"` for each in a nondimensional case) |
| `warning`, `error` | A warning (those of the setup right after the `start` record), or the error that ended the run | `code` (stable: [Warnings and errors](running.md#warnings-and-errors)), `message`, `docs` (the page and anchor that explain the code); the run health warnings (`W-HEALTH-...`) also `step` and `t`, and the [run health events](#run-health-events) `values`, the numbers they judged |
| `probe` | After the `start` record, for each filled region probe | `probe` (its name), `sampling` (its [probe sampling block](#probe-sampling), with the region's `measures`) |
| `end` | The end of the run, also on a stop signal, divergence or an error (on rank 0): a run without one was killed (`SIGKILL`, a lost node) or is still running | `outcome` (`finished`, `stopped`, `signal`, `wall_time_limit`, `diverged`, `error`), `cause` (`finished`: `n_steps` or `t_stop`; `stopped`: `stop_file`, `mallard_ctl`, `trigger` or `caller`, a program that ended the run through the [C++ API](cpp_api.md); `signal`: `SIGTERM`, `SIGINT` or `SIGUSR2`), `trigger` (the [trigger](running.md#triggers) that stopped the run, by name), `reason` (in words; the error's message), `step`, `t`, `last_snapshot` and `last_restart` (the last of each recorded complete: `step`, `t`, `path`; none if the run wrote none), `steps` (this run's), `wall` and its parts `wall_setup`, `wall_stepping`, `wall_diagnostics`, `wall_output` (and `wall_chemistry`; `wall_capture`, the step graphs' captures, which `wall_stepping` and `cells_per_second` leave out), `rejected_steps` (with error control), `cells_per_second` |

Progress records:

| Field | Meaning |
|---|---|
| `step`, `t`, `dt` | Step, time, time step |
| `cfl` | `dt` over the stable time step at CFL 1 |
| `progress` | Fraction of the run, by the first stop condition to be reached |
| `wall` | Seconds since the solver started |
| `wall_per_step`, `cells_per_second` | Time stepping since the previous progress record; `null` before any step |
| `eta` | Seconds remaining, `null` until known |
| `cells`, `ranks` | Global cell count and rank count |
| `memory_host`, `memory_host_peak` | Resident memory of the largest rank, and its peak, in bytes |
| `memory_device`, `memory_device_total` | GPU memory in use (by all processes) on the fullest device, and its size; `null` without a GPU |
| `monitors` | The progress row's diagnostics: `min_rho`, `min_p`, `max_mach`; TENO: `troubled_cells` (fraction); mixtures: `min_T`, `max_T`, `max_sum_Y_error`; chemistry: `reacting_cells` (fraction), `max_chemistry_cost` |
| `integrals` | The latest `[integrals]` (`step`, `t` and the columns of `integrals.csv`) |
| `forces_<zone>` | The latest `[[forces]]` of each zone (`step`, `t` and the columns of its file) |
| `probes` | By probe, the latest of its [monitored values](probes.md#in-the-run-record-and-report) (`step`, `t` of its last write, and its reductions, then a one-point probe's values, as in its files): the first 64 over every probe, in the order of `[[probes]]` |
| `health` | The [run health](#run-health) at this row (`[output] health`) |

Numbers are in SI units (seconds, bytes) and read back exactly; unknown
values are `null`. Within a `version`, records only gain fields; renaming,
removing or changing the meaning of one increments it. Version 2 (0.10) added
`run_id`, `restart_of` and the `output` records, which replace version 1's
`event` records of written files; `--restart latest` and `mallard info DIR`
find a run's files through them.

#### Complete files

A file is written under the name `NAME.partial` and gets its name `NAME`
once complete, as restart files always were: snapshots (each rank's piece
too), their indexes (`.pvd`, `.vtkhdf.series`, `.xmf`, a VTKHDF series
file), XDMF and VTKHDF data and mesh files, probe snapshots and spectra. A file under its own name is therefore
never cut short by a job killed while writing it, and a `NAME.partial` left
behind is one whose write did not finish: `mallard info`, `mallard diff` and
`mallard post extract` refuse it and say so, and `--restart latest` never
picks it.

The `output` record of a snapshot is written once all its files are
complete, with each file's size and hash, so a snapshot without a record
was not completely written. A file of up to 64 MiB has its SHA-256
(`sha256`). A larger one has a chunk-tree hash: the SHA-256 of each 64 MiB
chunk (`chunks`, in order; `chunk_bytes` gives the chunk size) and
`sha256_tree`, the SHA-256 of those chunks' 32-byte digests one after the
other. Any chunk of a copy verifies on its own, so a transfer can resume,
check and parallelize by chunk; in Python:

```python
import hashlib
def sha256_tree(path, chunk_bytes):
    tree = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_bytes):
            tree.update(hashlib.sha256(chunk).digest())
    return tree.hexdigest()
```

Each rank hashes its files after their write in one background thread, on
the CPU's SHA instructions where it has them (over 1 GB/s): its VTU pieces
whole, and a share of the chunks of each file every rank writes (VTKHDF and
XDMF snapshots, restart files), so a shared file is hashed in a time that
falls with the rank count. A run that writes faster than it hashes waits for
it, and the run summary says how long.
`mallard info DIR` checks every recorded file against its record (its size;
`--verify` also its hash) and reports one that is missing or differs.

Files appended to in place cannot be renamed: a probe's HDF5 or VTKHDF file
and the CSV files of probes, forces and integrals. A job killed while appending can leave such a
file damaged (HDF5 files are not safe against it) or ending in a partial
row; the step's missing `output` record says that step was not completely
written. Their records give the size after each step and no SHA-256, which
would rehash the whole file at every step.

### Run report: `report.html`

Every run also writes `report.html`, one page to open after a run (or during
one) in any browser: the first thing to look at.
[A sample report](../images/guide/run_report_sample.html) of a short shock
run shows every section (download it and open it in a browser; GitHub shows its
source; `tools/docs/run_report.py` builds it). It shows

- the **outcome**: how and where the run ended (finished, stopped, a signal,
  the wall-time limit, diverged, an error), its last snapshot and restart file,
  or that it has no end record yet (still running, or killed);
- the **run**: its run id, the run it restarted from, the Mallard version and
  build, where and on how many ranks it ran, the input file and mesh with their
  SHA-256, and each run of a record continued by restarts;
- the **configuration**: physics, mesh, numerics, time step and stop
  conditions, the boundaries, and the whole resolved input;
- the [**check at setup**](#the-check-at-setup): mesh quality, the CFL number
  against the time integrator's limit, the resolution estimates, the memory
  after setup, and the check's warnings;
- its **health**: the lowest density, pressure and temperature and where they
  occurred, the numerics' activity, the numerical repairs, the conservation
  ledger, and the warnings and errors;
- plots of the **monitors** over the run: the time step and CFL number, the
  [residuals](#run-health-events) of the progress rows on a log axis, the
  progress row's minima and maxima, throughput and memory, the `[integrals]`,
  each `[[forces]]` zone, each probe's reductions and one-point values, and the
  conservation ledger, with a table of each
  quantity's last, least and largest value;
- the **cost**: wall time by phase, throughput, memory;
- the **output index**: what each writer wrote, from the run record;
- the [divergence report](running.md#the-divergence-report) of a run that
  diverged: its likely causes with their evidence and fix.

```toml
[output]
report = "report.html"   # the default; "" writes none
```

The page is built from the run's records alone, the ones
[`mallard.jsonl`](#run-record-mallardjsonl) holds, never from the terminal
output or by reading output files back. Rank 0 keeps them in memory as the run
writes them and writes the page at the first progress row, after each restart
file and at the end, also of a run that stops, diverges or fails; a run killed
outright keeps the page of its last restart file, the point it restarts from.
It is written as `report.html.partial` and renamed once complete. A run
started from a restart file reads its run record once, at setup, so the page
covers the whole record. `[output] run_log = ""` does not turn the page off.

`mallard info RUN_DIR` prints the page's outcome, health, check at setup, cost and warnings
as text, from the same records, each section with its status (ok, WARN,
ERROR) as `mallard check` gives them. `mallard info RUN_DIR --html` builds the same page from `RUN_DIR/mallard.jsonl`
into `RUN_DIR/report.html`, byte for byte what the run would have written: for
a run that is still going, was killed, or ran with `report = ""`
([Command line](cli.md#mallard-info)).

The page is self-contained: no network, no files beside it, so it can be
mailed or archived with the run. It follows the browser's light or dark
setting and prints. The plots are drawn in the browser by a small script
inlined in the page; without JavaScript, every table, the last values
included, still shows. Its size does not grow with the run: each plotted
quantity keeps at most 512 points, a long run's progress rows combined in
pairs as they come, each point the last value of its rows with a band between
their least and largest, so a spike is never lost. At most 48 quantities are
plotted (the others are in the table), and the warnings and events shown are
the first and last 20 (all are in `mallard.jsonl`). A page is typically a few
hundred kB, under 2 MB whatever the run's length, and costs milliseconds to
write.

#### The check at setup

At the end of setup a run measures, as [`mallard check`](input_files.md#checking-an-input)
does and with the same code, the mesh quality and the resolution of the case's
physical scales, and records them with the time step's stability limit and the
memory after setup in the `start` record's `check`:

| Member | Holds |
|---|---|
| `status`, `diagnostics` | As in [the check's JSON](input_files.md#the-report-as-json): `ok` or `warning`, and the warnings with their codes (`W-QUALITY-SKEWNESS`, `W-CFL-LIMIT`, `W-WALL-Y-PLUS`, ...) |
| `mesh_quality`, `resolution` | As in the check's JSON, with the 3 worst cells of each metric |
| `time_step` | `integrator`, `cfl_limit` (its stability limit for smooth flow), `set_by` (`CFL` or `fixed`), and `cfl` (`run.cfl`) when set by CFL |
| `memory` | Bytes of the rank that uses the most, after setup: `host`, `host_peak`, `device`, `device_total` (`null` where unknown) |

It costs one pass over the cells and faces, timed as the setup phase "mesh
quality and resolution"; the run does not repeat the check's memory and cost
estimates or its partitions for other rank counts. The report and
`mallard info RUN_DIR` show it in the check's terms and statuses, with the
largest CFL number of the progress rows against the same limit. The check's
warnings are shown there, not as warnings of the run.

## Run health

At every progress row Mallard also checks that the run is healthy, and
writes what it finds into the progress record's `health` (and a short
**Health** section at the end of the terminal output). Everything is computed at
progress rows only, from the state of that step. Between rows the ledger
adds a reduction over the boundary faces (and one over the cells where
there are volume sources) per stage, chemistry two reductions of the
element totals per call and a sub-step count per integrated cell; none of
these waits for the device. `[output] health = false` turns
it all off.

| Field | Contents |
|---|---|
| `margins` | The smallest `rho`, `p`, `T` and, for mixtures, mass fraction (`Y_<species>`) over the domain: `value`, cell centroid `x` and `step` |
| `margins_run` | The smallest of each at any progress row so far |
| `activity` | Fractions of cells, over the domain (`all`) and the least and most active rank (`rank_min`, `rank_max`): `troubled_cells` (TENO's troubled-cell indicator), `limited_cells` (MUSCL cells whose smallest limiter over the variables is below 0.9, where the limiter cuts the reconstructed gradient by more than a tenth: shocks and steep gradients; smooth limiters such as Venkatakrishnan's sit just below 1 almost everywhere in smooth flow, which this leaves out), `upwind_fraction` (the hybrid flux's mean upwind fraction) |
| `chemistry` | Since the previous row: `substeps` and `rejected_substeps` of the Rosenbrock integration, `failures`, `reacting_cells` (fraction of the last call), `wall` (seconds of the slowest rank) and `imbalance` (the slowest rank's chemistry time over the ranks' mean) |
| `timing` | Per step since the previous row, `all` (mean), `rank_min`, `rank_max` over ranks: `output_sync` (the run's own output time), `output_async` (time of the background writers) and, with probes of [regions defined by the solution](geometry.md#regions-defined-by-the-solution), `regions` (the part of `output_sync` spent placing them on the solution). The step's own wall time and throughput are the row's `wall_per_step` and `cells_per_second` |
| `repairs`, `repairs_run` | Each [numerical repair](#numerical-repairs), since the previous row and since the start: `activations`, `cells` (distinct owned cells) and `change`, the integrated change of each quantity it changes |
| `balance`, `balance_run` | The [conservation ledger](#conservation-ledger), since the previous row and since the first row |
| `element_drift` | Mixtures with chemistry: the largest change of a rank's element mass over one chemistry call, beyond the recorded repairs, relative to the rank's mass (round-off) |
| `residuals` | The change of the state over the step that ended at the row, `rho`, `momentum` and `energy`: the root mean square over the domain (weighted by cell volume) of the change of &rho;, &rho;**u** (its magnitude) and &rho;E, over that of &rho;, (\|&rho;**u**\|<sup>2</sup> + 2 &rho; &rho;E)<sup>1/2</sup> and &rho;E. Dimensionless and per step; 0 for a state that no longer changes. Absent at a row with no step before it, and with `[run] keep_last_good = false`, whose copy of the step's start it reads |

A breakdown of the step by phase is a profiling question, not a health check:
timing phases needs a fence after each one, which a CUDA-graph step does not
have; use a profiler (Nsight Systems, Kokkos Tools) for it.

Mallard warns once per kind when the density or pressure falls below
10<sup>-3</sup> of its domain mean, or a mass fraction is below
-10<sup>-6</sup> ([`W-HEALTH-MARGIN`](running.md#w-health-margin)), and when
a checked balance has an unexplained relative change above 10<sup>5</sup>
machine epsilons ([`W-HEALTH-LEDGER`](#w-health-ledger)).

### Run health events

Besides those, the run judges its own course and says so in the log, as
warnings with stable codes and events, so that a script or the GUI following
[`mallard.jsonl`](#run-record-mallardjsonl) need not infer them from the
numbers. Each comes from values the host already has: the time step and stable
time step of every step, which it takes anyway, and the progress row's values.
None adds a reduction, a copy from the device or a wait to the step.

```toml
[output]
heartbeat_interval = 60     # seconds of wall time between heartbeat records (the default; 0: none)
steady_residual = 1e-8      # a run to a steady state: converged once every residual is below this
stall_steps = 10000         # ... and stalled when its largest residual has not halved in this many steps
```

| Code or kind | When | `values` |
|---|---|---|
| <a id="w-health-cfl-limit"></a>`W-HEALTH-CFL-LIMIT` | A step's CFL number (`dt` over the stable time step at CFL 1) is above the time integrator's stability limit for smooth flow, the `cfl_limit` of the [check at setup](#the-check-at-setup): a fixed `dt` the flow has outgrown, or an error controller's step. Not with a `run.cfl` above the limit, which the check reported as `W-CFL-LIMIT`. Use `run.cfl`, or a smaller `run.dt` | `cfl`, `cfl_limit`, `dt`, `dt_cfl1` |
| <a id="w-health-cfl-spike"></a>`W-HEALTH-CFL-SPIKE` | A step's CFL number is above twice its median over the last 20 progress rows (judged from the 5th): at a fixed `dt`, the stable time step fell, a wave speed jumped. Often the step before a divergence: look at the place of the run's [margins](#run-health) | `cfl`, `median`, `dt`, `dt_cfl1` |
| <a id="w-health-dt-collapse"></a>`W-HEALTH-DT-COLLAPSE` | With `run.cfl`: a step's stable time step at CFL 1 is below a tenth of its median over the last 20 progress rows (judged from the 5th), and the time step with it: a wave speed or a viscosity that jumped, a cell in trouble. At a fixed `dt` the same shows as `W-HEALTH-CFL-SPIKE` | `dt_cfl1`, `median`, `dt` |
| <a id="w-health-rejected-steps"></a>`W-HEALTH-REJECTED-STEPS` | With [error control](numerics.md): more than a quarter of the steps tried since the previous progress row were rejected. The controller is fighting the solution: tighten nothing, look at what changed in the flow | `rejected`, `tried`, `since_step` |
| <a id="w-health-stall"></a>`W-HEALTH-STALL` | With `steady_residual`: the largest of the progress rows' `residuals` has not halved in `stall_steps` steps, and is still above `steady_residual`. The run has stopped converging: a flow that is not steady (vortex shedding, a separated shear layer), or a tolerance below the precision's round-off. Warned again once the residual halves and stalls anew | the `residuals`, `steady_residual`, `since_step`, `residual_since` |
| `converged` (event) | With `steady_residual`: every one of a progress row's `residuals` is at or below it, once per run. The run goes on to its stop: stop it with `mallard ctl stop`, or with a [trigger](running.md#triggers) on `residuals_RHO`, `residuals_MOMENTUM` and `residuals_ENERGY` | the `residuals`, `steady_residual` |
| <a id="w-health-job-time"></a>`W-HEALTH-JOB-TIME` | The scheduler ends the job before the run's own stop: its ETA is beyond the job's end, or 90% of the job's time is used. The job's end comes from `SLURM_JOB_END_TIME`, which Slurm sets in a batch job. Not when `t_wall_stop` ends the run before the job does, with its final output and restart. A job killed at its limit has no end record, and its last restart file is the last one written on schedule: set `t_wall_stop` a few minutes below the limit (`mallard ctl set t_wall_stop=...`), or have Slurm signal the run (`#SBATCH --signal=USR2@120`, [MPI launchers and Slurm](running.md#mpi-launchers-and-slurm)) | `job_left` (seconds), `eta` (`null` if unknown) |
| `wall_time` (event) | 90% of `[run] t_wall_stop` is used, once per run: the run stops soon, with its final output and restart | `wall`, `t_wall_stop` |
| <a id="w-health-ledger"></a>`W-HEALTH-LEDGER` | A checked balance of the [conservation ledger](#conservation-ledger) has an unexplained relative change above 10<sup>5</sup> machine epsilons, once per quantity: something changes the totals that neither the boundaries, the sources nor the repairs explain. Report it with the input | (`step`, `t` only) |
| <a id="w-health-nonfinite"></a>`W-HEALTH-NONFINITE` | A monitored value of a progress row is NaN or infinite, once per value: a reduction or one-point value of a probe, a column of `[integrals]` or of a `[[forces]]` zone. The solution diverged there, or the probe had no value at its write (an empty region) | `monitor`, `value` (its column), `step_written` |

The warnings of a step (CFL, dt) are written once, and again only after their
condition has stayed clear for 5 progress rows; the others once per run (per
quantity or value), as said. Each is a line on stderr and a `warning` record
(`code`, `message`, `docs`, `step`, `t`, `values`), and the events a remark
between the progress rows and an `event` record:

```json
{"type":"warning","code":"W-HEALTH-CFL-SPIKE","message":"CFL 2.31 at step 1,204 is 2.62 times its median 0.88 over the last 20 progress rows","docs":"docs/guide/output.md#w-health-cfl-spike","step":1204,"t":0.0182,"values":{"cfl":2.31,"median":0.88,"dt":2e-05,"dt_cfl1":8.66e-06}}
{"type":"event","step":52000,"t":0.418,"kind":"converged","text":"every residual is below steady_residual = 1e-08 (largest: energy, 9.7e-09)","values":{"rho":4.1e-09,"momentum":6.3e-09,"energy":9.7e-09,"steady_residual":1e-08}}
{"type":"heartbeat","step":52311,"t":0.4205,"wall":3601.2,"steps":874}
```

**Heartbeats** tell a hung run from a slow one: a run writes one at the end
of the first step at least `heartbeat_interval` after the previous one, so a
log whose last heartbeat is much older than the interval (and the step time,
the progress records' `wall_per_step`) belongs to a run that no longer steps:
stuck in a collective, a file system, or killed. A step longer than the
interval writes one heartbeat per step.

**Residuals** are those of an explicit time-marching run to a steady state:
the change of the state over one step relative to the state, which falls
toward the precision's round-off as the flow settles: keep `steady_residual`
well above it (10<sup>-6</sup> to 10<sup>-10</sup> in double precision,
10<sup>-5</sup> in single). They are part of
the run health (`[output] health`), measured at progress rows, so
`steady_residual` needs it, and the residual is judged every
`check_interval` steps. A run that is unsteady by nature never converges:
leave `steady_residual` unset there.

The run report plots them on a log axis, as here for a pressure pulse in a
uniform flow leaving a box through its outlets (`tools/docs/runs.py`): they
fall by about six decades as the box settles to the uniform flow.

![The residuals of rho, momentum and energy of a run settling to a steady state against the step, on a log axis, falling from about 1e-3 to 1e-8](../images/guide/residuals-light.svg#gh-light-mode-only)
![The residuals of rho, momentum and energy of a run settling to a steady state against the step, on a log axis, falling from about 1e-3 to 1e-8](../images/guide/residuals-dark.svg#gh-dark-mode-only)

### Conservation ledger

The ledger is an independent account of the domain totals of mass,
momentum, total energy and, for mixtures, each element's mass. It does not
read the solver's face fluxes or residual: at each progress row it
integrates the totals from the conservative variables, and compares their
change with

- `boundary`: the transfers through the boundary faces, which it evaluates
  itself at every stage from the faces' states (the interior reconstruction
  and the boundary condition's exterior state), normals and areas, with the
  convective and viscous point fluxes of the scheme (wall models included),
- `sources`: gravity, `[source]` fields, the mass flow forcing and the
  sponges, re-evaluated from each stage's state,
- `repairs`: the recorded changes of the [numerical repairs](#numerical-repairs),

each stage weighted by the time integrator's weights b<sub>i</sub> and
committed with its time step once the step is accepted. The fields of each
quantity are `total`, `change`, `boundary`, `sources`, `repairs`,
`residual` (the change none of these explain), `relative` (residual over
the larger of the totals and their absolute integral; for momentum,
sum |&rho;u| + (2 &rho; &rho;E)<sup>1/2</sup>), `checked` and, where the
ledger cannot close a quantity, a `note` saying why. A conservative setup
closes at round-off, in a periodic box as with inflow, outflow and walls;
a missing factor or a wrong sign in the update shows as a residual many
orders larger.

Not closed (`checked = false`): boundary transfers of gas mixtures (their
mass and element balances close where the boundaries are walls, symmetry
planes or periodic), the energy with double flux (not conservative) or
radiation, the radial momentum of axisymmetric runs, element masses with
sponges, and every quantity with `coupling = "simpler"`.

### Numerical repairs

Every place that changes the state outside the discretized equations is
audited:

| Site | What it does | Recorded change |
|---|---|---|
| `composition_clip` | Chemistry: negative mass fractions are clipped to zero and the composition renormalized, before and after a cell's integration (the energy stays exact) | `species_<name>` and `element_<symbol>` masses |
| `energy_reset` | Double flux: after each step, &rho;E is reset to the true equation of state at the pressure of the frozen one | `energy` |

The temperature inversion (Newton from the cell's previous temperature,
safeguarded by bisection within the thermodynamic fits' range) never
changes the state, and a failed chemistry integration ends the run with an
error, so neither is a repair.

## In every output file

### Field names

Every field, column and quantity Mallard writes or reads by name is an
uppercase identifier: `RHO`, `U_X`, `MEAN_P`, a probe's `MEAN_T`, the
`[integrals]` `KINETIC_ENERGY`, a particle quantity's `TURNS`. Names built
on a species are an uppercase prefix and the species as its mechanism writes
it: `Y_CH4`, `X_cC3H6`, `OMEGA_CH2(S)`. Coordinates and abscissae (`step`,
`t`, `x`, `y`, `z`, `id`, a probe line's `s`, a spectrum's `f`) are not
fields and stay lowercase, as do labels an input gives (probe, trigger and
zone names), which keep their case inside the names built on them
(`outlet_MEAN_T`, `forces_cylinder_F_X_PRESSURE`).

### Units

Every value Mallard writes is in SI units (the mesh-quality angle
`NON_ORTHOGONALITY` excepted, in degrees), and every output file says which,
as metadata in the way its format's tools expect; field names never change.
In a nondimensional case (`physics.units = "nondimensional"`,
[Units](input_files.md#units)) every physical quantity's units are `1`, in
every file and block below.
Restart files are the exception: they hold the conservative variables, in SI
units by definition, for Mallard to read back.

| File | Where the units are |
|---|---|
| VTKHDF, HDF5 (snapshots, their mesh file, probes) | CF-convention string attributes of each dataset: `units` ([UDUNITS](https://docs.unidata.ucar.edu/udunits/current/) syntax, `1` for dimensionless) and `long_name`; `standard_name` only where a CF standard name fits, which no field does yet (`air_pressure` and the like are for atmospheres); `cell_methods` for [cell averages and point values](#cell-averages-and-point-values) |
| XDMF (`.xmf`) | `<Information Name="units" Value="..."/>` and `<Information Name="long_name" .../>` in each `<Attribute>` |
| VTU, VTP (each piece of a PVTU) | Field data: the string arrays `MALLARD_FIELD_NAMES`, `MALLARD_FIELD_UNITS` and `MALLARD_FIELD_LONG_NAMES`, entry *i* of each for the same array (VTK has no units attribute) |
| CSV (forces, integrals, probes, `mallard reactor` and its chemistry benchmark) | A line `# units: ...` after the header, one entry per column (`1` for a dimensionless or text column, and for every column of a nondimensional case) |
| Spectra CSV (`[statistics.spectra]`) | A last column `units`: the units of each row's `value` (`1` in a nondimensional case) |

```python
import mallard                                     # the Python package: any file Mallard writes
f = mallard.open("solut/flow.vtkhdf")
f.fields["U"].units, f.fields["U"].long_name       # ('m s-1', 'velocity')
mallard.open("forces_cylinder.csv").fields["F_X_PRESSURE"].units   # 'kg s-2' (2D: per unit depth)

import h5py                                        # or the attributes themselves
f = h5py.File("solut/flow_000100.h5")
f["fields/P"].attrs["units"], f["fields/P"].attrs["long_name"]   # ('kg m-1 s-2', 'pressure')
```

These are the attributes xarray and netCDF tools look for, readable as
they are. Units are written in SI base units (`kg m-1 s-2`, not `Pa`), so that
derived fields compose: `MEAN_<A>`, `RMS_<A>`, `FAVRE_MEAN_<A>` and
`PHASE_<bin>_<A>` have the units of `A`, `COV_<A>_<B>` and `FAVRE_COV_<A>_<B>` their product (`COV_U_X_U_Y`: `m2 s-2`), `CI_<average>` those of the average, and `SOURCE_<A>`
those of `A` per second.

| Field | Units | Field | Units |
|---|---|---|---|
| `RHO`, `RHOY_<s>` | `kg m-3` | `MU`, `MU_T` | `kg m-1 s-1` |
| `RHOU` | `kg m-2 s-1` | `LAMBDA` | `kg m s-3 K-1` |
| `RHOE`, `P`, `P_MAX` | `kg m-1 s-2` | `D_<s>` | `m2 s-1` |
| `U` | `m s-1` | `DT_<s>` | `kg m-1 s-1` |
| `T`, `T_SEED` | `K` | `HRR`, `QRAD` | `kg m-1 s-3` (W/m³) |
| `H` | `m2 s-2` (J/kg) | `OMEGA_<s>` | `kg m-3 s-1` |
| `VORTICITY` | `s-1` | `CHEM_H` | `s` |
| `Q_CRITERION`, `LAMBDA2` | `s-2` | `CFL`, `MACH`, `TENO_SIGMA`, `Y_<s>`, `X_<s>`, `CHEM_COST`, `TF_F`, `TF_E`, `TF_OMEGA`, `PASR_KAPPA` | `1` |
| `NON_ORTHOGONALITY` | `degree` | `SKEWNESS`, `ASPECT_RATIO`, `VOLUME_RATIO`, `STENCIL_*`, `DELTA_OVER_ETA`, `CELLS_PER_DELTA_L` (`mallard check`) | `1` |
| `MASS_FLUX`, `SPECIES_FLUX_<s>`, `SPECIES_DIFFUSIVE_FLUX_<s>`, `SPECIES_TOTAL_FLUX_<s>` (probes) | `kg m-2 s-1` | `ENTHALPY_FLUX`, `ENERGY_DIFFUSIVE_FLUX`, `ENERGY_TOTAL_FLUX`, `Q_W` | `kg s-3` (W/m²) |
| `MOMENTUM_FLUX`, `TRACTION_PRESSURE`, `TRACTION_VISCOUS`, `TAU_W` | `kg m-1 s-2` | `U_TAU` | `m s-1` |
| `CF`, `CP`, `Y_PLUS` | `1` | `REGION_FRACTION` (regions) | `1` |
| `SCHLIEREN` | `kg m-4` | | |
| `WALL_MODEL_U` | `m s-1` | `WALL_MODEL_T`, `WALL_MODEL_H` | `K`, `m` |

CSV columns: `t` in `s`, coordinates, `s` and probe `LENGTH` in `m`, `step`,
`point`, `face`, `cell`, `COUNT` and the normal `N_X`, `N_Y`, `N_Z` `1`; the
`AREA` of a sample of a boundary, cut plane or surface, and its reductions'
`AREA`, in `m2` (in 2D, where these are curves, `m`, the reductions' column
`LENGTH`); forces in `N` (`kg m s-2`), per unit depth in 2D
(`kg s-2`), and the wall model's `Q` in `W`; domain integrals carry the
volume's `m3` (per unit depth in 2D: `m2`); probe reductions have their
variable's units, `integral` times those of the measure (`m` along a curve,
`m2` over a 3D boundary, cut plane or surface: `INTEGRAL_MASS_FLUX` in `kg s-1`; `moment` those of
`integral` times `m`; over a region its
`VOLUME`, `m3`, or `AREA`, `m2`, per unit depth in 2D). In axisymmetric runs,
forces, integrals and region probes are per radian of the revolved domain, and their units
say so: `kg m s-2 rad-1`, `kg m2 s-2 rad-1`; so are boundary probes' `AREA`
(`m2 rad-1`), region probes' `VOLUME` (`m3 rad-1`) and `integral` reductions. Spectra rows: a `mean` has its
field's units, `spectrum`, `correlation` and `shell` (sums, not densities)
the product of their pair's (`U_X*U_Y`: `m2 s-2`); the `abscissa` is a
wavenumber in `m-1` (spectra, shells) or a separation in `m` (correlations).
Files written before Mallard 0.9 have no units; the readers return them empty.

### Run block

Every output file records the run that wrote it: the run block, one JSON
object, the same in every file of that run (where [snapshot
metadata](#snapshot-metadata) is each snapshot's own). It is written into
restart files (a trailer after the data, also of compressed files), VTU,
`.pvtu`, `.pvd`, XDMF and probe `.vtp` files (an XML comment `<!-- mallard-run
{...} -->` after the XML declaration), VTKHDF and HDF5 files, probe files
included (the string attribute `mallard_run` of the root group; a continued
run's file holds the latest run's), mesh quality files and the case view, CSV
files of forces, integrals, probes, region reductions, spectra and the
reactor (a line `# mallard-run {...}` after the header and its [units
line](#units), and another where a continued run starts appending: the rows
after it are that run's), and the run record's `start` record.

| Field | Contents |
|---|---|
| `schema`, `version` | `"mallard-run"`, 3 |
| `mallard` | `version` (`git describe`), `git_sha`, `git_dirty` (uncommitted changes in the build); `null` outside a git checkout. Taken at build time |
| `dependencies` | Versions of `compiler`, `kokkos`, `mpi` (the library's own string and the standard), `hdf5`, `cgns`, `zlib`, `nccl`, `gpu_runtime` and `gpu_driver` (CUDA or HIP); `null` for those not built in |
| `build` | `dim`, `precision`, `build_type`, `compiler`, `cxx_flags`, `kokkos` (version), `backend` and `host_backend` (Kokkos execution spaces), `mpi`, `gpu_aware_mpi`, `nccl`, `hdf5`, `hdf5_parallel` (HDF5 built with MPI), `coolprop` (named liquids), `kaminpar`, `cgns`, `zlib`, `species_layout` |
| `run` | `run_id` (a random UUID, new for every run, restarts included), `start_time` (UTC, ISO 8601), `ranks`, `host`, `device` (rank 0's), `directory`, `hosts` (the number of hosts; where each rank ran is the run record's `placement`), `restart_of` (as the run record's: `run_id`, `file`, `step`; `null` for a fresh start) |
| `input` | `file`, `sha256` of its bytes, its `text`, and `resolved`: the input with every key explicit, as the run used it ([the resolved input](input_files.md#the-resolved-input), what `mallard input resolve` writes) |
| `mesh` | `type`; for mesh files `file` and the `sha256` of its bytes (of a directory: of each file's relative path and bytes, by path; skipped with `[output] hash_mesh = false`) |
| `files` | Each other file the run read, once (absent if none): `kind` (`mechanism`, `table`, `inflow_profile`, `probe_points`, `restart`, `remap_source`, `remap_mesh`, and `snapshot` for each snapshot `mallard post extract` read, once per step of a file of several), `path` as given, `resolved`, `bytes`, and `sha256` of its bytes. A restart file, remap source or snapshot is not hashed again: it records the `run_id`, `step` and `t` of the run that wrote it, and the `sha256` (or `sha256_tree` and `chunk_bytes`) from that run's [output record](#run-record-mallardjsonl) of the file (`sha256_from`). Where there is none (a copied or moved file, a run before 0.10, a changed file) and for a remap source mesh, `sha256` is `null`, with the file's `modified` time and a `note` saying why |
| `preset` | The `[numerics] preset` (`null` without one): `name`, `default` (`true` when the input names no preset and gets the default, `high_order`), and per key it covers its `key`, its `value` in the resolved input (as TOML: `"\"HLLC\""`, `0.5`) and `from_preset` (`false` where the input overrides it) |

Before 0.10 the block was named the provenance block: schema
`"mallard-provenance"`, the comment `<!-- provenance {...} -->`, the attribute
`provenance` and the CSV line `# provenance {...}`, without `run_id` and
`restart_of`. Every reader (`mallard info`, the post-processing commands,
the [Python package](python.md)) reads those names too, and says so. Version 2, which no release wrote, added
`input.resolved`; version 1 (0.9) had none, its preset values were plain text
(`"HLLC"`), and a `setup` object held the terminal output's setup summary as
`[key, value]` pairs per section.

Check that a file belongs to a given input with `sha256sum input.toml`; read
the block in Python as `mallard.open(path).run`, a dict (any file; each
snapshot's `run_id` says which run of a continued file wrote it).
`mallard info FILE` summarizes the block, and `mallard info --input FILE`
prints the input that produced the file, ready to run again
([Command line](cli.md#mallard-info)).

### Snapshot metadata

Every snapshot records which snapshot it is, in its format's own slot and in
a snapshot block, one JSON object per snapshot:

| Format | Step and time | Snapshot block |
|---|---|---|
| VTU, probe VTP | field data `TIME` (s) and `STEP` | XML comment `<!-- mallard-snapshot {...} -->` |
| PVTU | its pieces' | XML comment, as VTU |
| PVD index | `timestep` and `step` of each `DataSet` | its members' |
| VTKHDF, one snapshot per file (`series = false`) | field data `TIME` and `STEP` | dataset `mallard_snapshot` of the root group |
| VTKHDF series file (`series = true`, the default), and probe VTKHDF | `Steps/Values`, and field data `TIME` and `STEP` per step | dataset `mallard_snapshot`, one row per step; a series file also `mallard_series_files`, the file of each step |
| VTKHDF series of the mesh and its particles | each block's, as a series file's | root datasets `mallard_snapshot` and `mallard_series_files` (the mesh), `mallard_snapshot_particles` and `mallard_series_files_particles` |
| `.vtkhdf.series` index | `time` and `step` of each entry | its members' |
| XDMF | `<Time>` and `<Information Name="step">` of each grid; root attributes `time` and `step` of each `.h5` | dataset `mallard_snapshot` of each `.h5` |
| Restart | header `step` and `t` | trailer before the run block's |
| Probe HDF5 | datasets `time` and `step` | root attribute `mallard_runs`: each run's `run_id`, `restart_of`, `first_row`, `first_step` |
| CSV: forces, integrals, probes, reductions | columns `step` and `t` | each run's `# mallard-run` line precedes its rows |
| Spectra CSV | in its block | line `# mallard-snapshot {...}` |
| Reactor CSV | columns `step` and `t` | `# mallard-run` line |

The block's fields:

| Field | Contents |
|---|---|
| `schema`, `version` | `"mallard-snapshot"`, 1 |
| `run_id`, `restart_of` | The run that wrote it, as its [run block](#run-block)'s: a continued series holds the snapshots of each run that wrote to it |
| `step`, `time` | Step; simulated time in s |
| `written_at` | UTC, ISO 8601 |
| `reason` | `interval` (its `interval` or `time_interval`), `start` (the initial state), `end` (the run's end), `stop` (a stop request or signal), `checkpoint` (a [run control](running.md) request), `divergence` (the last valid state, written as the run diverged), `trigger` (a [trigger](running.md#triggers)'s `write`) |
| `format`, `format_version`, `solver_precision` | The file's format and its [version](#formats-and-compatibility); the precision the solver ran in (`double`, `single`) |
| `statistics` | Snapshots of time-averaged fields (`MEAN_`, `COV_`, `PHASE_`) and spectra: `average_start`, `average_end` (s), `samples`; absent otherwise |
| `reconstruction` | Snapshots with point values: how they were evaluated, `method` (`TENO`, `linear_least_squares`), its design `order`, and `fallback`, what replaces it in order where it cannot be used ([below](#cell-averages-and-point-values)); absent otherwise |
| `fields` | Per field: `name`, `units`, `long_name`, `stored` (`float64`, `float32`: as written, which a single-precision build or output makes `float32`), `value` (`cell_average`, `cell_state`, `point_value`: [below](#cell-averages-and-point-values)), and for time-averaged fields `average` ([below](#time-averaged-fields)) |
| `units` | The units of the block's own numbers (`time`: `s`; `1` in a nondimensional case) |

Files written before 0.10 have no snapshot block. Readers then take step and
time from the format's own slots, and say so: VTU, VTKHDF and the indexes had
no step, so their snapshots are numbered by their position in the file or
index, from 0; their run is that of the file's run block, and their reason
and stored precision are unknown. In Python, `mallard.open(path).snapshots[k].block`
is a snapshot's block as a dict (`None` for older files), and
`mallard info FILE` prints the last one under **This snapshot**.

### Cell averages and point values

A finite-volume solution is a set of cell averages: a cell's `RHO` is the
mean density over the cell, not the density at its centroid, and above
second order the two differ by the scheme's truncation error. Every snapshot
says which of three kinds of value each field holds, as `value` in its
[snapshot block](#snapshot-metadata):

| `value` | What it is | Fields |
|---|---|---|
| `cell_average` | The average of the quantity over the cell | The solver's unknowns `RHO`, `RHOU`, `RHOE`, `RHOY_<s>` (restart files hold only these), their `MEAN_` and `PHASE_` averages, `REGION_FRACTION` |
| `cell_state` | Computed pointwise from the cell's averaged state: at high order neither the cell average nor the centroid value of that quantity (the pressure of the mean state is not the mean pressure) | Every other cell field: `P`, `T`, `U`, `MACH`, gradient fields such as `VORTICITY`, `COV_`; probes and boundary samples with `sampling = "cell"` other than the unknowns; mass fractions in every mode |
| `point_value` | The reconstruction evaluated at the sample | [Probes](probes.md) with `sampling = "point"` and [snapshots of regions](#snapshots-of-regions) of lower dimension, except mass fractions and the cell fields they copy |

Point values are a snapshot's `reconstruction`: with TENO its polynomials
at the scheme's `order` (in troubled cells the one the stencil selection
chooses for the whole cell, [below](#troubled-cells)), falling back to linear
least squares where the polynomial gives a nonpositive density or energy and
to the cell average where neither gives a positive one
(`{"method": "TENO", "order": 5, "fallback": ["linear_least_squares", "cell_average"]}`);
with MUSCL or first order, linear least squares (order 2). The same
distinction is in the format's own metadata where it has a slot: the
[CF](https://cfconventions.org/) attribute `cell_methods` of each VTKHDF and
HDF5 dataset and an `<Information Name="cell_methods">` of each XDMF
attribute, `area: mean` (3D: `volume: mean`) for a cell average and
`area: point` (`volume: point`) for a point value, and none for a
`cell_state`, which no CF method describes.

Compare like with like. An error norm against an exact solution, or a
convergence study, of cell averages takes the exact solution's cell averages
(or `RHO` against `RHO`); a point value is compared with the exact value at
the point. Mixing the two hides an error of the scheme's order at high order.
`mallard diff` warns when A and B hold different kinds of values of a field
(a **Value kinds** table, `value_a` and `value_b` per field in its JSON),
`mallard info FILE` lists each field's `value` and the reconstruction under
**This snapshot**, and `value_kinds(path)` of `tools/mallard/vtu.py` returns
them. Files written before 0.10 record none.

### Time-averaged fields

A `MEAN_`, `COV_` or `PHASE_` field records what it averages, as `average`
in its field's entry of the [snapshot block](#snapshot-metadata), so a
script never infers it from the name:

| Key | Contents |
|---|---|
| `kind` | `reynolds` (a time mean, not weighted by density), `covariance` (`<a'b'>`) or `phase` (a [phase mean](statistics.md#phase-averages-statisticsphase)) |
| `of` | The variables averaged: `["U_X"]`, two for a covariance (`["P", "U_X"]`) |
| `weighting` | `time`: each sample weighs the time since the previous one (the first, since the start) |
| `start`, `end` | The window, s: where the first sample's weight starts, and the last sample |
| `samples`, `interval` | The samples taken, every `interval` steps |
| `bin`, `bins`, `bin_weight`, `period` or `trigger` | Phase means: the field's bin, of how many, the time its samples weigh (s), and the fixed period (s) or the variable whose crossings set it |

```json
{"name": "COV_P_U_X", "units": "kg s-3", "value": "cell_state",
 "average": {"kind": "covariance", "of": ["P", "U_X"], "weighting": "time",
             "start": 0.25, "end": 1.25, "samples": 64, "interval": 2}}
```

Mallard keeps Reynolds statistics only; [Favre means follow from
them](statistics.md#time-averages-statistics) with `RHO` among the fields.
The averages of a probe with `average = true` record the probe's own window,
and VTKHDF, HDF5 and XDMF datasets of time and phase means add `time: mean`
to their `cell_methods` (`area: mean time: mean` for `MEAN_RHO`). `mallard
info FILE` tabulates them under **This snapshot**, and `field_averages(path)`
of `tools/mallard/vtu.py` returns them.

### Probe sampling

A probe file says where each of its samples is read, so it stands alone
without the input or the mesh. Its probe sampling block (`schema`
`mallard-probe-sampling`, version 1) is the line `# mallard-probe-sampling
{...}` after each run's `# mallard-run` line of a CSV file (of the
reductions file, for a probe without a samples file, such as a region probe), the root
attribute `mallard_sampling` of an HDF5 or VTKHDF file, and an XML comment
of each VTP file:

| Key | Contents |
|---|---|
| `probe`, `sampling` | The probe's name and `cell` or `point` |
| `reconstruction` | For `sampling = "point"`, the method, order and fallbacks the values are read with (as in [Cell averages and point values](#cell-averages-and-point-values)); `null` for `cell` |
| `variables` | Each column's `name` and `value` kind, and with `average = true` its `average` (`kind`, `of`, `weighting`, window `start`) |
| `points` | For `point` and `points` probes, curves on `n_points` samples, resampled surfaces and grids in regions: `n` samples, `max_distance` and `mean_distance`, and per sample, in sample order, the `requested` point, the owning `cell` (global id), its `centroid` and the `distance` from the requested point to where the value is read; `null` for probes of a region's cells, a cut plane, a curve on its cells or a boundary's faces |
| `clipped` | For a curve or resampled surface partly outside the mesh: the samples `dropped`, `of` how many, and the dropped share of its length (`length_fraction`) or area (`area_fraction`); a curve on its cells, the share of its length outside (`length_fraction`); for a filled region partly outside the domain, the share of its volume outside (`volume_fraction`; planar 2D: `area_fraction`); `null` when nothing was dropped |
| `measures` | For a filled region probe ([Measures](probes.md#region-probes)): the `region`'s own `volume` and `surface_area` (planar 2D: `area` and `perimeter`; axisymmetric: per radian) with their relative `tolerance` (0: closed form), `null` for a region of the mesh or an unbounded one, and the same of its part in the domain (`in_domain`; with `sampling = "point"`, its volume is that of the quadrature); `null` for other probes |
| `units` | Units of the dimensional keys, in UDUNITS syntax (`m`, `s`, `m2`; `1` in a nondimensional case) |

The distance is zero for a point value and the distance to the centroid of
the cell for a cell sample. Every sample lies in the mesh: a point on a
boundary face counts as inside, a `point` or `points` probe with a point
outside is an input error, and the samples of a curve or resampled surface
outside the mesh are dropped with a warning
([Samples outside the domain](probes.md#samples-outside-the-domain)), absent
from `points` and counted in `clipped`, so a clipped file never looks like
the whole curve.

```json
{"schema": "mallard-probe-sampling", "version": 1, "probe": "wake",
 "sampling": "point",
 "reconstruction": {"method": "TENO", "order": 3, "fallback": ["linear_least_squares", "cell_average"]},
 "variables": [{"name": "RHO", "value": "point_value"}, {"name": "P", "value": "point_value"}],
 "points": {"n": 6, "max_distance": 0.0, "mean_distance": 0.0,
            "requested": [[0.3, 0.5], [0.3, 0.6], ...], "cell": [5, 9, ...],
            "centroid": [[0.375, 0.375], [0.375, 0.625], ...], "distance": [0.0, 0.0, ...]},
 "clipped": {"dropped": 5, "of": 11, "length_fraction": 0.5},
 "units": {"points.requested": "m", "points.centroid": "m", "points.distance": "m",
           "points.max_distance": "m", "points.mean_distance": "m"}}
```

`mallard info FILE` prints it under **Probe sampling** (with `--json`, as
`sampling`), and `probe_sampling(path)` of `tools/mallard/vtu.py` returns it
for any probe file. Files written before 0.10 record none.

### Formats and compatibility

Every file Mallard writes carries a format version. **The promise:** a release
reads the restart and mesh files of every earlier release of the same major
version. In 0.x that means every restart file since 0.1 and every HDF5 mesh since
0.3. A file from a *newer*
Mallard is rejected with a message that gives its version and the versions this
build reads. It is never misread.

| File | Version, where | Versions (written from) | Read by |
|---|---|---|---|
| Restart (`format = "restart"`) | `uint32` after `MALLARD-RESTART` | 1 (0.1), 2: named variables (0.4), 3: `[statistics]` weights (0.6), 4: characteristic boundary states (0.7), 5: `compression = "zlib"` (0.9), 6: `[statistics.spectra]` and `[statistics.phase]` state (0.9), 7: the [snapshot block](#snapshot-metadata) trailer (0.10) | Mallard: all; `tools/mallard/restart.py`: 2 on |
| HDF5 mesh (`mallard mesh convert`) | root attribute `version` | 1 (0.3) | Mallard: all |
| VTKHDF output (`format = "vtkhdf"`) | root attribute `version` (VTK's own in `/VTKHDF`'s `Version`: 2.0, 2.1 for version 2) | 1 (0.9), 2: a series file indexing the mesh and its [particles](#particle-snapshots) as two blocks (0.12; other files stay version 1) | ParaView 5.12+ (version 2: 6.0+), the [Python package](python.md) |
| Particle snapshots (`particle_fields`) | root attribute `version`, and `content` = `"particles"` | 1 (0.12) | ParaView 5.12+, h5py |
| XDMF output (`format = "xdmf"`; `"hdf5"` before 0.10) | root attribute `version` of both files | 1 (0.6) | ParaView, the [Python package](python.md) |
| VTU output | field data `MALLARD_FORMAT_VERSION` | none before 0.9, 1 (0.9) | ParaView, the [Python package](python.md) |
| Run record (`mallard.jsonl`, `[output] run_log`) | `version` of each `start` record | 1 (0.9), 2: `run_id`, `restart_of`, `output` records (0.10) | Your scripts (records only gain fields within a version) |
| [Run block](#run-block) (every output file) | its `version` | 3: `mallard-run`, `run_id`, `restart_of` (0.10); as the provenance block: 2 (no release), 1 (0.9) | `mallard info`, the [Python package](python.md) (`File.run`, every version) |
| [Snapshot block](#snapshot-metadata) (every snapshot) | its `version` | 1 (0.10) | `mallard info`, the [Python package](python.md) (`Snapshot.block`) |
| Probe output (`[[probes]]` `format = "hdf5"`, `"vtkhdf"`, `"vtp"`) | root attribute `version` (HDF5, VTKHDF), field data `MALLARD_FORMAT_VERSION` (VTP) | 1 (0.9) | Mallard (restarts append to HDF5), ParaView |
| TENO cache (`cache_file`) | magic `MALLARD-TENO-<n>` | - | Rebuilt automatically when it does not match |

- Restart files are written with version 7 since 0.10, whose snapshot block
  trailer earlier releases would take for a truncated file: they reject it
  with their newer-version message. (Until 0.9 they were written with the
  lowest version that held their contents.)
- A restart file must also match the build's dimension and precision
  (`Mallard_DIM`, `Mallard_USE_DOUBLE`); the message says which differs.
- Output files gain arrays and attributes within a version. A version changes
  only when existing content changes meaning or layout. The Python tools refuse
  versions newer than they know; update `tools/` with Mallard.
- A change to a format adds a version and keeps the reader of every older one,
  with a fixture in `test/data/formats/` that a test reads (see its
  [README](../../test/data/formats/README.md)).

## Post-processing

`mallard info` tells what any of these files holds, without an input file:
its kind, format version, mesh, times, fields with their units, ranges and
stored precision, its run block (**Run**, the same for every file of the run)
and the last snapshot's block (**This snapshot**); `mallard info solut` does so for each file a run wrote, one table
row each ([Command line](cli.md#mallard-info)). Every number comes in a table
column or a labeled line that names its units (`t [s]`, `min [m]`, a field's
units, `dimensionless`); a `-` is something the file does not record:

```
$ mallard info solut/flow.vtkhdf
== solut/flow.vtkhdf ======================================================================
  Kind               snapshot
  Format             VTKHDF, version 1
  Values             2D, double precision
  Simulated time     3 snapshots, t = 0 to 0.002 s, steps 0 to 2

== Mesh ===================================================================================
  cells  points
  12     20
...
== Snapshots ================================================================== 3 snapshots
  #  t [s]  step  file
  0  0      0     flow.vtkhdf
  1  0.001  1     flow.vtkhdf, index 1
  2  0.002  2     flow.vtkhdf, index 2

== Fields ================================================= ranges at t = 0.002 s, the last
  field  units       components  min       max      stored   description
  P      kg m-1 s-2  1           1         1        float64  pressure
  RHO    kg m-3      1           0.840846  1.15915  float64  density
  U      m s-1       3           0.3       0.3      float64  velocity
  min and max of fields with several components are of their magnitude.
```

`--format json` prints the same as one JSON object, for scripts; in Python,
`mallard.open(path)` holds it as attributes and reads the values
([Python](python.md)).

`mallard post extract` evaluates probes, region integrals and snapshots of
chosen fields on the state of restart files and snapshots after the run, as
the run would have written them, a boundary zone's faces with its wall
quantities (`--region wall --fields CP,CF,Y_PLUS`) included
([Probes of existing output](probes.md#probes-of-existing-output)),
`mallard post derive` their [derived fields](#derived-fields-after-the-run), and
`mallard post average` their means, RMS, Reynolds and Favre covariances over
the series, per cell or over homogeneous directions, as `[statistics]` keeps
them ([Averages of saved snapshots](statistics.md#averages-of-saved-snapshots-mallard-post-average)).

`mallard post convergence` compares runs of a case at several resolutions:
the observed order, the extrapolated value and the grid convergence index of
their forces, integrals and probes ([Grid convergence](convergence.md)).

`mallard post signal` analyzes one column of a probe, force or integral file
in time: its spectrum, autocorrelation and statistics with confidence intervals
([below](#spectra-and-statistics-of-a-column-mallard-post-signal)).

### Decimated surfaces

To look at results over a slow link, make small geometry next to the data and
move only that. `mallard post extract --snapshot vtu --region` writes a
surface (a boundary zone, cut plane, isosurface or other surface of
[`[regions]`](geometry.md#surfaces-and-curves-on-a-mesh)) as a
[region snapshot](#snapshots-of-regions) does; `--triangles N` decimates it to
at most N triangles, and `-o -` writes it to standard output instead of a
file, so that it streams over SSH and nothing is left on the remote:

```
$ ssh hpc mallard post extract run/solut/flow.vtkhdf --latest --snapshot vtu \
      --region wall --fields P,T,TAU_W --triangles 200000 -o - > wall.vtp
$ mallard post extract solut/flow.vtkhdf --times 0.1:0.2 --snapshot vtu --fields P \
      --region '{type = "cut_plane", point = [0, 0, 0.1], normal = [0, 0, 1]}' --name z01 --triangles 50000
```

The second writes `extract/z01_<step>.vtp` and the series `extract/z01.pvd`,
one decimated slice per snapshot; the report's **Decimated** table, and
`decimated` in its JSON, give each one's triangles before and after. `-o -`
takes one snapshot (`--latest`, `--steps` or `--times`) and prints no report.

Decimation is for viewing; the full surface, without `--triangles`, is the
one to analyze. What it keeps exact:

- **Points.** Edges collapse into one of their ends, least
  [quadric error](https://doi.org/10.1145/258734.258849) first, so every point
  written is a point of the surface with its exact values (the point values of
  a [C0](#continuous-surfaces) surface). Open edges move only along
  themselves, corners stay unless nothing else is left to collapse, no
  triangle folds over, and closed surfaces stay closed.
- **Integrals.** Each triangle stands for a set of the surface's faces: its
  `AREA` is their total `AREA`, and each other value is their `AREA`-weighted
  mean (`NORMAL` renormalized), so sums of value times `AREA` over the
  decimated surface are those over the full one, to rounding. Where the
  surface holds no `AREA`, its faces are weighted by their area.

What it loses: the shape between the points kept, and the variation of cell
values within each triangle. Faces are written as triangles, one value each
(`high_order = false` in a TENO run). The snapshot is extracted on every rank
and decimated on the first. N is a budget: a surface with fewer triangles is
written whole, and one whose collapses run out first (a surface of many small
pieces) is written with more.

### Spectra and statistics of a column: `mallard post signal`

The probes' [time spectra](probes.md#time-spectra) and
[`[statistics.convergence]`](statistics.md#convergence-statisticsconvergence)
analyze the signals a run was told about before it started. `mallard post
signal` does the same analyses of any column of a CSV file a run wrote
(`[[probes]]`, `[[forces]]`, `[integrals]`, and the tables of `mallard post
extract`), after the run and where the file is, by the same code, so the run
and a later analysis agree:

```sh
mallard post signal solut/probe_wake_point.csv --column U_Y --times 60: --strouhal 1,0.2
mallard post signal solut/probe_line.csv --column P --point 12 --tolerance 0.01 -o line_12
mallard post signal solut/forces_cylinder.csv --column CD --times 60: \
    --reference '{rho = 1, u = [0.2, 0], length = 1}' --format json
```

```text
$ mallard post signal solut/probe_wake_point.csv --column U_Y --times 60: --strouhal 1,0.2
== Signal =================================================================================
  U_Y of solut/probe_wake_point.csv, in m s-1
  1001 samples, t = 60 to 160 s, every 0.1 s

== Statistics =============================================================================
  stationary from t = 60 (MSER-5 deletes 0 samples); 1001 samples after it
  quantity  value       +- (95%)    units
  mean      0.00156926  0.0411002   m s-1
  rms       0.0902576   0.0109158   m s-1
  variance  0.00814643  0.00197046  m2 s-2
  tau       2.63932     -           s
  batch means: 20 batches of 50 samples; tau 26.39 samples (Sokal window 140), 37.93
  effective samples

== Spectrum ===============================================================================
  Welch: 1 segments of 1001 samples (100.1 s), hann window, overlap 0.5, detrend constant;
  bin width 0.00999001 s-1
  quantity        value     units
  peak frequency  0.033088  s-1
  St              0.16544   1
  peak amplitude  0.129029  m s-1
  peak PSD        0.49782   m2 s-1
```

That is the wake probe of
[`cylinder`](https://matthewbonanni.github.io/mallard/docs/examples/#cylinder)
(St = 0.165); with `--reference`, its forces give a mean `CD` of
1.364 +- 0.003.

- **Transient and statistics**, as `[statistics.convergence]` computes them:
  MSER-5 finds the end of the initial transient, and the samples after it give
  the mean, the variance (the mean of `(x - mean)^2`) and the RMS (its square
  root), with batch-means confidence intervals (`--batches`, default 20;
  `--confidence`, default 0.95). `--tolerance` reports whether the mean is
  converged by the same test: its half width at most that fraction of it, with
  batches of at least 10 autocorrelation times. A signal still drifting has no
  accepted transient; every sample is then analyzed, with a warning.
- **Autocorrelation** of the samples after the transient, with the integrated
  autocorrelation time `tau = 1 + 2 sum rho(k)` over Sokal's automatic window
  (to `--max-lag`, a time, if given): samples `tau` apart are about
  independent, and `n / tau` is the number of effective samples.
- **Spectrum** of the same samples, Welch's as the probes' time spectra
  compute it: segments of `--segment` (a time, default the whole signal)
  overlapping by `--overlap` (default 0.5), the last ending at the last sample,
  each with its mean (`--detrend constant`), line (`linear`) or nothing (`none`)
  removed and windowed (`--window hann`, or `rectangular`), as a density whose
  sum times the bin width `1 / segment` is the variance. The peak frequency is
  refined by a parabola through the logarithms of the largest bin and its
  neighbors; its amplitude, `sqrt(2 df sum P)` over the 2 bins on each side, is
  a sine's amplitude to 0.1% with the Hann window. `--strouhal L,U` adds
  `St = f L / U`. The spectrum needs equally spaced samples (a probe's
  `time_interval`); a file that has none gets the statistics and
  autocorrelation alone. `[[forces]]` writes every `interval` steps, which a
  varying time step spaces unequally: for the spectrum of a lift, give a wall
  probe the `reductions = ["integral"]` of `TRACTION_PRESSURE` and
  `TRACTION_VISCOUS` and a `time_interval`.
- **Force coefficients:** for a `[[forces]]` file, `--reference '{rho, u,
  length}'` (2D; `area` in 3D) adds the columns `CD` and `CL`, the total force
  (pressure plus viscous) along `u` and across it (`u` turned by +90 degrees in
  2D, or `lift = [x, y, z]`) over `rho |u|^2 / 2` times the length or area.
- A probe file of several samples has a row per sample at each time:
  `--point K` takes the K-th, from 0 (its `point`, `face` or `cell` column).
  `--times T1:T2` keeps a window (`60:` from t = 60 on). Rows a restarted run
  appended replace those of the same and later times, as the run's own record
  does.

Every quantity has units composed from the file's units line: the mean and
RMS the column's, the variance its square, frequencies the inverse of `t`'s,
the PSD the column's squared times `t`'s (`m2 s-1` for a velocity); a
nondimensional run's, `1`, give `1`. `-o DIR` writes `DIR/statistics.csv`,
`DIR/autocorrelation.csv` (`lag` in samples, `t_lag`, `rho`) and
`DIR/spectrum.csv` (`f`, `St`, `PSD_<column>`), each with its units line;
`--format json` prints everything (schema `mallard-signal`), the spectrum and
autocorrelation included, and `mallard.post.signal(file, column, ...)` returns
it in Python.

![The spectrum of the transverse velocity two diameters behind the cylinder of examples/cylinder at Re = 100, from its probe file by mallard post signal: the peak at St = 0.165 with its refined frequency and amplitude, and the signal itself](../images/guide/post_signal-light.svg#gh-light-mode-only)
![The spectrum of the transverse velocity two diameters behind the cylinder of examples/cylinder at Re = 100, from its probe file by mallard post signal: the peak at St = 0.165 with its refined frequency and amplitude, and the signal itself](../images/guide/post_signal-dark.svg#gh-dark-mode-only)

### Comparing two solutions: `mallard diff`

`mallard diff A B` tells whether two files hold the same solution and, if not,
how far apart and where: for a regression check in CI, two settings of a case,
a restart that should reproduce a run, or a serial run against an MPI one
([Command line](cli.md#mallard-diff)). A and B are snapshot, restart, probe or
CSV files, of any format each; it compares every field both hold (`--fields`
picks some), at the last snapshot of each, or at the one of a step (`--step N`) or
nearest a time (`--time T`) as the files record them:

```
$ mallard diff serial/solut/restart_000020.restart mpi/solut/restart_000020.restart
== Diff ================================================================================= ok
  Result: ok, identical, the same state bit for bit (exit status 0)
  A: serial/solut/restart_000020.restart (restart)
  B: mpi/solut/restart_000020.restart (restart)
  Compared: cell by cell, in the mesh's global cell order (768 cells)
  Tolerance: 0 (values must be equal); on max |B - A| / max |A| per field
...
== Fields =============================================================================== ok
  |B - A| per cell, in the field's units: L1, L2, Linf are its mean, root mean square and
  max over the cells, not weighted by volume; differing: values not bitwise equal.
  status  field   units       differing cells  L1  L2  Linf
  ok      RHO     kg m-3      0 of 768         0   0   0
  ok      RHOU_X  kg m-2 s-1  0 of 768         0   0   0
...
```

- **Per field**, the `Fields` table gives the cells whose values are not
  bitwise equal and the L1, L2 and Linf norms of B - A (mean, root mean square
  and max over the cells, not weighted by volume) in the field's units;
  `Relative differences` divides each by the same norm of A; `Largest
  differences` names the cell of the max, its coordinates and both values.
  Vectors are compared by the magnitude of the difference; a NaN in one file
  only is an infinite difference.
- **Restart files** are also compared in the rest of their state, bit for bit:
  scalar attributes, named arrays (statistics weights) and the face records of
  characteristic boundaries. The [run block](#run-block) and snapshot blocks
  are not compared: they record when and where each run ran.
- **Tolerance and exit status.** A field passes if its max |B - A| / max |A|
  is at most `--tol` (default 0: any difference in value fails), and so does t,
  relative to the larger |t|; `--tol 1e-12,P=1e-6` sets one field apart. Steps
  that differ, or fields only one file holds, are warnings. As in
  [`mallard check`](cli.md#mallard-check), the status column, each section's
  heading and the first and last lines read `ok` (identical), `WARN` (within
  tolerance) or `ERROR` (beyond it); the exit status is 0, 0 and 1, and 3 when the files cannot be
  compared, so `mallard diff a b --tol 1e-10 || exit 1` gates a CI job.
  `--format json` prints the same as one object, its statuses `ok`, `warning`
  and `error`.
- **Cells are matched by their global index**, which restart files and VTKHDF
  or XDMF snapshots of the whole mesh keep whatever the ranks that wrote them;
  a restart file against a snapshot compares the fields both hold (RHO). VTU
  pieces and region snapshots are in their own order: `mallard diff` refuses
  to match them against those files, and compares two of the same layout value
  by value.
- **Different meshes** are refused, unless `--remap`: B's cell values are
  remapped onto A's mesh by the conservative remap of
  [`[initialize] type = "remap"`](initialization.md) (degree 2, limited) and
  compared there. The meshes, and the cell coordinates of the largest
  differences, come from the input each file's run block records (a mesh file
  relative to the run's directory, checked against its SHA-256), or from
  `--mesh-a` and `--mesh-b`.

```
$ mallard diff coarse/solut/restart_000020.restart fine/solut/restart_000020.restart --remap --tol 1e-2
...
== Remap ============================================================================== WARN
  Conservative, degree 2, limited. Remapped results differ from A by the remap's own error
  too, so a remap is never identical. A cells outside B's mesh take the nearest B cell's
  value.
  B cells  A cells  integrals kept to  A cells partly covered  A cells outside B
  3,072    768      1.2e-15            0                       0
...
== Relative differences =============================================================== WARN
  A norm of B - A over the same norm of A; a field passes if its Linf is at most its
  tolerance.
  status  field   units          L1           L2           Linf         tolerance on Linf
  WARN    RHO     dimensionless  0.000213803  0.000262748  0.000440052  0.01
...
```

For your own scripts and notebooks, the [Python package](python.md) reads every
file into numpy arrays through Mallard's own reader and runs these commands as
functions (`mallard.open`, `mallard.post.extract`, `mallard.diff`). The scripts
in `tools/` (numpy, matplotlib; see
[Tools](https://matthewbonanni.github.io/mallard/docs/tools/)) plot and animate output:

| Script | Use |
|---|---|
| `mallard/` | The [Python package](python.md); its modules `vtu`, `vtkhdf`, `h5` and `tables` are the h5py and numpy readers these scripts use |
| `post/plot_vtu.py`, `post/compare_png.py` | A field of one or several snapshots |
| `post/animate.py` | MP4/GIF animation of a 2D series with numerical schlieren |
| `post/insitu_statistics.py` | Plots `[statistics.spectra]` output; recomputes it, or phase-bins a probe series, to check the in-situ values |
| `plot_<case>.py` | Each validation case against its reference |

ParaView opens `.vtkhdf` and `.vtkhdf.series` (VTKHDF), `.pvd` (VTU) and `.xmf` (HDF5) series directly, and `mallard.open` any of them.

## Sharing a run: `mallard pack`

`mallard pack RUN_DIR` packs a run into one archive that reproduces it: for a
paper's supplement, a bug report, or moving a case to another machine. What
goes in comes from the [run record](#run-record-mallardjsonl) of the run
directory's last run, never from file names:

- **The case:** the input as the run read it (its text, from the [run
  block](#run-block)), the mesh file, and every other file the run read
  (mechanisms, tables, inflow profiles, probe points, the restart file or
  remap source it started from), each checked against the SHA-256 the run
  recorded of it. A generated mesh needs no file: the input makes it again.
- **The record:** `run.json` (the run's `start` record: code, build, rank
  placement), `resolved.toml` (the [resolved input](input_files.md#the-resolved-input))
  and the run record itself.
- **Outputs**, `--with-outputs`: `small` (the default) packs the forces,
  integrals and probes (CSV files, probe snapshots, spectra), as the resolved
  input and the output records name them; `all` also the snapshots and restart
  files of the run's output records; `none` none.

```
$ mallard pack cylinder
== Packed cylinder.tar.gz ======================================================== 11 files
  Run                1b01f219-ce2d-4825-96a0-ce37641128ae
  Case               4 files: the input, mesh and files the run read
  Outputs            4 files (--with-outputs small)
  Size               105,997 bytes before compression
  Rerun              tar -xf cylinder.tar.gz && cd cylinder/case/cylinder && mallard -i input.toml --restart solut/restart_000004.restart
  Verify             mallard pack --verify cylinder.tar.gz
```

The archive is one directory, named as the archive:

| Path | Contents |
|---|---|
| `manifest.json` | `schema` (`"mallard-pack"`), `version` (1), `created`, `mallard` (the version that packed it), `run_id`, `rerun` (`directory` and `command`: how to run it again), `ranks`, `mesh`, `with_outputs`, `notes`, and `files`: each file's `path`, `role` (`input`, `mesh`, `read`, `run_record`, `resolved_input`, `run_log`, `output`), `kind` (of a file read, or an output's), `given` (the path the run gave it), `bytes` and `sha256` |
| `run.json`, `resolved.toml` | The run's start record and its resolved input |
| `case/` | The input, mesh and files read, laid out as they were around the run directory: a mesh in `../meshes/` of the run lands in `case/meshes/`, the run directory in `case/<its name>/`, so the input's relative paths hold unchanged |
| `output/` | The run record and outputs, by their paths in the run directory, apart from the case so a rerun writes beside them, not over them |

Unpack it anywhere with `tar -xf` and run the manifest's `rerun.command` in
its `rerun.directory`: the run starts again from the same files (a restart
given with `--restart` is part of the command), and on the same build and rank
count reproduces the run bit for bit, which `mallard diff` against `output/`
shows. `mallard pack --verify ARCHIVE` checks an archive: every file against
the size and SHA-256 of the manifest, none missing or added, and the input,
mesh and files read against the hashes of the run block itself; it exits 1 and
lists the files that differ. The archive is gzip-compressed (`.tar.gz`) in
builds with zlib (`Mallard_ENABLE_ZLIB`), else plain `.tar`; `-o` names it.

- **A file changed since the run read or wrote it is refused**, by its
  SHA-256: the archive would not reproduce the run. Restart files the run
  started from carry the SHA-256 of the run that wrote them, where its run
  record is still where it was; a restart file written by a script in
  `tools/setup` has none, and is packed as it is (the script itself is not
  in the run record, so it is not packed).
- **Absolute paths** in the input are packed under `absolute/`, but the rerun
  reads them at that path; give files by relative paths to pack them
  reproducibly. `pack` warns, and the manifest's `notes` say so.
- **What a rerun cannot repeat** is noted too: a [`mallard ctl set`](running.md)
  or `SET` file while the run ran, and a run record without an end record
  (still running, or killed). Settings of `--set` are repeated: the rerun
  command gives them again.
- Series indexes (`.pvd`, `.vtkhdf.series`), which the output records do not
  list, are not packed by `--with-outputs all`; `mallard info` and
  `mallard diff` read the snapshots without them.

## Copying a run: `mallard files`

`mallard files RUN_DIR` lists every file of a run directory with what
identifies it, so a copy elsewhere can be planned, resumed and verified with
nothing but `mallard` where the run lives. It reads the
[run record](#run-record-mallardjsonl) (every run in it, continuations and
rewinds too) and the directory, and hashes only what the record does not:
a manifest of a run that recorded every hash costs one pass over the record
and the directory, whatever the size of its files.

| Type | What | Identified by |
|---|---|---|
| `object` | written once: each output record (a snapshot with its per-rank pieces is one object of several files, `--pieces` lists them), each file the runs read (`role` `input`, `mesh`, `read` with its `kind`), and a file the record does not name (`role` `null`), hashed here | `sha256`, or for a file over one chunk `sha256_tree` and `chunk_bytes` ([Complete files](#complete-files)); `state`: `present`, `missing`, or `differs` (another size than recorded) |
| `stream` | only grows while a run continues: the run record, the CSV files of probes, forces and integrals | `bytes` and `prefix_sha256`, the SHA-256 of those bytes: a copy is a prefix of it, never stale, only shorter |
| `live` | changed in place: a probe's HDF5 or VTKHDF file, a running run's `mallard.run.json` and control files | `bytes` only: read where it is |
| `derived` | series indexes (`.pvd`, `.vtkhdf.series`, `.xmf`, a VTKHDF series' `PREFIX.vtkhdf`) and `report.html` | `bytes` only: readers regenerate them |
| `partial` | `NAME.partial`, a write that has not finished | `bytes` only |

Output objects also have their `kind`, `writer`, `step`, `t`, `reason` and
`run_id`, as their records give them; paths are relative to `RUN_DIR`, as
recorded. Files a rewind set aside are listed where it moved them.

```sh
mallard files runs/cylinder                                       # a table
mallard files runs/cylinder --format json                         # mallard-run-files
mallard files runs/cylinder --format jsonl --pieces               # a header line, then an entry per line
mallard files runs/cylinder --summary --steps 1000: --kinds vtu   # what copying them costs, not their list
```

`--steps`, `--times`, `--kinds`, `--writers`, `--roles` and `--types` select
entries (an entry without a step or time is left out by `--steps` and
`--times`); `--summary` gives only their count, files and bytes, in all and by
type, so a copy is priced without its list crossing the network. `--format
jsonl` streams a manifest of millions of files as a header line and one entry
per line. It exits 1 if a recorded output is missing or of another size.

`mallard files --hash FILE[:OFFSET:LENGTH]...` hashes files where they are:
a whole file as its output record gives it (`sha256`, or `sha256_tree` with
`chunk_bytes` and every chunk's SHA-256 in `chunks`; `--chunk-bytes` the
record's, 64 MiB by default), and a byte range by its SHA-256, with the
chunks it covers when it starts at a chunk boundary. So, with only `mallard`
at each end:

- **a stream** copied up to N bytes is verified by `--hash FILE:0:N` at the
  source against the copy's, and synced by appending what follows;
- **an object** copied as `NAME.partial` is checked chunk by chunk against
  its record's `chunks` with `--hash NAME.partial:0:LENGTH`, resumed after
  the last chunk that matches, and renamed once `--hash` gives the record's
  hash.

## See also

- [Input reference: `[[write_data]]`](../input.md#write_data), [`[output]`](../input.md#output)
- [Probes and monitors](probes.md): probes, wall forces, domain integrals
- [Grid convergence](convergence.md): discretization error from runs at several resolutions
- [Python](python.md): every output file as numpy arrays, and the commands as functions
- [Statistics](statistics.md): time averages, spectra and correlations, phase averages
- [Initialization and restarts](initialization.md): restart files and their format
- [Running](running.md): run control of a running case
