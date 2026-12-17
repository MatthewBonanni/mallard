# Checking an input
`mallard check input.toml` runs the whole setup of the run (mesh,
partition, boundaries, numerics, initial solution) without time stepping and
without writing any file, then reports on it; the exit status is 1 if there
is an error. Run it under `mpirun -n N` (or `srun`) to check a run on N ranks.

`mallard check` without an input checks the environment only: what a run
would run on, with what to fix. Under the launcher of a real job it checks
that job's ranks, nodes and devices before the run waits in the queue again:

```sh
mpirun -n 8 mallard check                # the environment of 8 ranks
mallard check --format json | python3 -c "import json, sys; print(json.load(sys.stdin)['environment']['build'])"
```

```text
$ mallard check input.toml --ranks 4 --memory a100-80 --mesh-fields mesh --view view
...
== Check ================================================================================ ok
  Result: ok, 0 errors and 0 warnings (exit status 0)
  Input: input.toml, set up on 1 rank
  Units: SI (m, s, kg, K) wherever a column or a value names none; bytes with decimal
  prefixes (1 GB = 10^9 B)

== Input ================================================================================ ok
  status  check                   result
  ok      setup                   completed: mesh, partition, boundaries, numerics, initial state
  ok      unknown or unused keys  none: every key is used
  ok      deprecated keys         none

== Boundaries =========================================================================== ok
  Every boundary face has a condition: 5 zones (periodic zones are paired, not listed).
  status  zone    condition             faces  details
  ok      left    dirichlet             240    -
  ok      right   outlet_extrapolation  240    -
  ok      bottom  dirichlet              40    where x < 1/6
  ok      bottom  symmetry              920    where x >= 1/6
  ok      top     dirichlet             960    -

== Regions ============================================================================== ok
  The mesh's own (the domain, its boundary and cell zones) and every region the case uses;
  cells: the cells each touches. A region of the case that touches no cell is an error.
  status  region  kind    measure  units  cells    made from
  ok      domain  filled  4        m^2    460,800  the mesh's
  ok      bottom  curve   4        m          960  the mesh's
  ok      left    curve   1        m          240  the mesh's
  ok      right   curve   1        m          240  the mesh's
  ok      top     curve   4        m          960  the mesh's
  Case view (every region and zone, for ParaView): view/case.vtm
  Case view images: view/case-light.svg, view/case-dark.svg

== Mesh quality ========================================================================= ok
  Over every cell; a cell above the limit is questionable.
  status  metric             units          max        mean       limit   cells over limit
  ok      non-orthogonality  deg            26.6       26.6         70    0
  ok      skewness           dimensionless   1.43e-13   2.85e-14     0.5  0
  ok      aspect ratio       dimensionless   1.58       1.58      1000    0
  ok      volume ratio       dimensionless   1          1           10    0

  Worst cells of the metrics at or above their notable value (non-orthogonality 10 deg,
  skewness 0.05, aspect ratio 10, volume ratio 2), worst first:
  metric             value  units  cell (global id)  x [m]   y [m]
  non-orthogonality  26.6   deg    59,999            0.5181  0.9986
  non-orthogonality  26.6   deg    67,199            0.5806  0.9986
  non-orthogonality  26.6   deg    74,399            0.6431  0.9986
  non-orthogonality  26.6   deg    81,599            0.7056  0.9986
  non-orthogonality  26.6   deg    88,799            0.7681  0.9986
  Quality fields: quality_000000.vtu

== Time step ============================================================================ ok
  At the initial state, t = 0 s.
  status  quantity                      value           units          target  basis
          time step dt                       0.0001098  s                      run.cfl times the time step at CFL 1
  ok      CFL number                         1          dimensionless  <= 1.2  SSPRK3's stability limit for smooth flow
          time step at CFL 1                 0.0001098  s                      the smallest over the cells
          CFL-limiting cell             57,397          global id              at (0.4972, 0.5778) m
          cells within 10% of its step  52,499          cells                  in (0.001389, 0.001389) m to (0.7431,
                                                                               0.9986) m

== Resolution =========================================================================== ok
  Estimates from the initial state, against the targets of the case's regime (DNS, or LES
  with [les]); value -: not estimated, for the reason its basis gives. See
  docs/guide/check.md#resolution.
  status  quantity                       value    units  basis
          cell size V^(1/2), smallest    0.00295  m      over every cell
          cell size V^(1/2), mean        0.00295  m      volume-weighted
          cell size V^(1/2), largest     0.00295  m      over every cell, at (3.803, 0.2597) m
          Kolmogorov length, wall units  -               not estimated: inviscid

== Memory =============================================================================== ok
  Kokkos allocations in host memory per rank, of the rank with the largest peak (with
  --ranks from a serial check, scaled to the largest part the partitioner makes); peak:
  during the setup.
  status  run         ranks  owned cells  halo cells  after setup  peak     peak of the device
          this check  1      460,800          0       3.96 GB      3.96 GB  -
          --ranks 4   4      115,200      7,680       1.06 GB      1.06 GB  -

  By category, of the same rank; per cell: per owned and halo cell of the rank (460,800);
  categories below 0.05% of the peak are left out.
  category               at the setup's peak  per cell   after setup  per cell   proportional to the cells
  solution and stages     95.8  MB            208    B    95.8  MB    208    B   yes
  faces and gradients    658    MB              1.43 kB  658    MB      1.43 kB  yes
  reconstruction tables    3.07 GB              6.66 kB    3.07 GB      6.66 kB  yes
  mesh and geometry      127    MB            275    B   127    MB    275    B   yes
  boundaries and models    5.62 MB             12    B     5.62 MB     12    B   yes
  setup                    3.43 MB              -          0    B       -        no
  total                    3.96 GB              -          3.96 GB      -

== GPU sizing =========================================================================== ok
  The largest rank's predicted peak (the larger of the setup's and the steady state's, plus
  the memory outside Kokkos) against the memory per GPU, for --memory or this build's GPU.
  status  quantity                            value         units                 basis
          memory per GPU                             85.1   GB                    A100-80GB
          kept free                                   5     % of the memory       fragmentation and allocations during
                                                                                  the run
          outside Kokkos per GPU                      1.60  GB                    typical: CUDA's context and kernels'
                                                                                  local memory on an A100
  ok      most cells per GPU                  9,226,381     owned and halo cells  8.59 kB per cell + 3.43 MB, at the
                                                                                  setup's peak
  ok      fewest GPUs                                 1     GPUs                  largest part 460,800 owned + 0 halo
                                                                                  cells, predicted peak 5.56 GB (from
                                                                                  the partitioner)
          most GPUs with halo < 10% of owned          4     GPUs                  doubling from the fewest
          wall time per unit simulated time          30.0   s                     on 4 GPUs, by the cost model (Cost)

== Cost ===================================================================================
  Throughput of one rank alone: 53.5M cells/s (measured: 2D TENO-E 5, Euler on
  A100-SXM4-80GB (teno5_2d, 2026-11-09; +-20% between cases of one key)).
  Step time of the largest part: s (owned cells) + 1.14 ms + 37.7 ns per halo cell owned on
  another node, s the seconds per cell of one rank alone; NVIDIA A100-SXM4-80GB, 2026-11-22,
  fitted to 22 measured step times of 5 cases (1.9% rms; 20.1% on cases left out:
  es-air_dyn-plain@9da4ab1 41.3%, ws64-main@9da4ab1 1.5%, ws128-main@a7a5432 5.6%,
  ws64-main@a7a5432 1.2%, st128-main@a7a5432 2.9%). Ranks per node: 8 GPUs per node.
  On 4 ranks, at the initial time step: efficiency 74%; wall times +-28% (one standard
  deviation of the throughput and the step-time model); GPU-hours: GPUs times wall hours.
  period                   simulated time [s]  steps   wall time  GPU-hours
  per unit simulated time  1                    9,109  30.0  s    0.0334
  per flow-through time    1.135               10,340  34.1  s    0.0379
  to run.t_stop            0.2                  1,822   6.00 s    0.00667

  By rank count, to run.t_stop: the largest part the run's partitioner makes (owned cells;
  halo over owned; parts its halo comes from) and its step time; efficiency: one rank's step
  time over ranks times this one's.
  ranks         nodes  owned cells  halo / owned  neighbors  efficiency  wall time  GPU-hours
   1            1      460,800       0.0%         0          100%        17.8  s    0.00494
   2            1      230,400       1.7%         1           90%         9.93 s    0.00551
   4 (--ranks)  1      115,200       6.7%         2           74%         6.00 s    0.00667
   8            1       57,600      13.3%         2           55%         4.04 s    0.00898
  16            2       28,800      20.7%         5           36%         3.06 s    0.0136

== Diagnostics ========================================================================== ok
  None.

  Result: ok, 0 errors and 0 warnings (exit status 0)
```

(`examples/double_mach`: 460,800 quadrilaterals with TENO5, checked on a CPU in a build without HDF5 (hence `.vtm` and `.vtu`) and sized for an A100-80GB. The setup's own sections come before the report and are left out here.)

The report opens and closes with the result, and the exit status is 1 if there is an error. Each section's heading ends with its status, the worst of its rows. Each row of a table starts with its status: `ok` (checked and fine), `WARN`, `ERROR`, or blank (information, nothing to check). The status column and the headings alone show every problem. Every number states its units: in its column's header (`x [m]`), in the `units` column of a table that has one (where every value is bare: `21.0` with `s` beside it), or else in the value itself (`3.96 GB`, `21.0 s`), never two of these. Dimensionless numbers say `dimensionless`, or `wall units` when they are relative to `nu / u_tau`. Numbers are SI, and bytes use decimal prefixes (1 GB = 10<sup>9</sup> B). Each section says what its numbers are of: which rank, which state, against which limit.

| Section | What it is |
|---|---|
| Check | The result (errors, warnings, exit status), the input, the ranks it was set up on, the units |
| Input | Whether the setup completed, and how many keys are unknown or unused (errors) or deprecated (warnings): each is a diagnostic |
| Boundaries | Every zone with its condition, its faces (over every rank) and how the condition varies or what models it. A zone without a condition stops the setup (`E-INPUT`) |
| Regions | Every region the case uses, and the mesh's own (the domain and its zones): kind (filled, surface, curve, points), measure with its units, the cells it touches, and how it is made (the mesh's, cell fractions, exact, or extracted at a resolution). A region that touches no cell is an error |
| Mesh quality | The largest and mean non-orthogonality, skewness, aspect ratio and volume ratio over every cell, against their limits ([Meshes](meshes.md#mesh-quality)). For a metric at or above its notable value, its 5 worst cells with their global ids and centers |
| Time step | At the initial state (its time `t`): the time step and what sets it (`run.cfl`, `run.dt`, or the sponges), its CFL number against the integrator's limit for smooth flow (1.2 for SSPRK3, 1.35 for RK4), the time step at CFL 1, the cell that sets it, and the box of the cells within 10% of its time step |
| Resolution | Cell sizes, and the physical scales the case sets against them. Kolmogorov and Taylor lengths, wall units, cells across the flame, and TFLES's thickening, each with its basis and its regime's target ([Resolution](#resolution)) |
| Memory | Kokkos allocations per rank (device memory on GPUs) of the rank with the largest peak: after setup, once the data only the setup reads is freed (what the time steps hold), and at the peak (the setup's, and the timed steps' with `--steps`), with that rank's owned and halo cells. With `--ranks N` in a serial check, a second row is scaled to the owned and halo cells of the largest part the run's partitioner would make. On a GPU, the peak as a share of the device's memory. Then the same rank by category, at the setup's peak and after setup (at the steps' peak with `--steps`), in total and per owned and halo cell; the setup's workspace and work memory sized by the device are not proportional to the cells. On GPUs, also the device memory outside Kokkos: CUDA's context and the local memory of kernels with large stacks, 1.5 GB (2D) to 2.1 GB (3D) on an A100 |
| GPU sizing | With `--memory SIZE` or `--memory GPU` (by default the GPU's own memory in GPU builds; `Rank sizing` in CPU builds): the memory, the 5% kept free and the memory outside Kokkos per GPU, the most owned and halo cells per GPU (the fewer of those that fit in the memory and those that fit in the most entries a Kokkos View of rank 2 or more addresses, from its most entries per cell; the basis says which limits them), the fewest GPUs the mesh fits on (from the parts the run's partitioner makes, in a serial check) with the largest part's predicted peak, up to how many GPUs the halo stays below 10% of the owned cells, and the wall time per unit simulated time there. The peak is the larger of the setup's and the steady state's; a CPU build sizing a GPU leaves out of the steady state the mesh's node lists, which GPU runs free after setup and CPU builds keep (`freed after setup on GPUs`). The memory outside Kokkos is measured on the GPU with `--steps` (the step kernels reserve their local memory at their first launch), else it is the typical 1.6 GB (2D) or 2.2 GB (3D). On an A100 the prediction is within -1.0% to +3.3% of the measured peak, extrapolating CPU checks of 4 to 16 times fewer cells ([performance](../design/performance.md#8-memory-sizing-in-mallard-check-550)) |
| Cost | Wall time, compute hours (GPU-hours; on CPUs core-hours, ranks times threads) and parallel efficiency, with their uncertainty (one standard deviation). The throughput of one rank alone is, in order: `--throughput R` (cells/s of a single-rank run), `--steps N` (timed here over N steps after an untimed one, on this check's ranks), or the throughput measured on the device class (`--memory`'s GPU when nothing is timed, else this device) for the case's dimension, reconstruction and physics, else fitted to those measurements; the step time on N ranks is that of the largest part the run's partitioner makes, from its owned and halo cells, neighbors and halo on other nodes (`--ranks-per-node`), by a model fitted to measured runs ([the cost estimate](parallel.md#the-cost-estimate)). Rows: per unit simulated time, per flow-through time (domain length along the mean initial velocity over its magnitude), to `run.t_stop` and for `run.n_steps`, on `--ranks`; then, from a serial check, a row per rank count (powers of two up to four times `--ranks`, at least 8, parts of at least 1,000 cells) with its largest part, efficiency, wall time and hours. It assumes the initial time step holds |
| Environment | What the run runs on, with or without an input: the build (dimension, precision, build type, compiler, from the same `build` block as every output file's [run block](output.md#run-block)) and the solvers installed with it; Kokkos and its execution spaces; MPI (the library, ranks, hosts, the most ranks on one host); GPU-aware MPI (built or not, whether the MPI library says it reads device memory, whether this run uses it); NCCL (built or not, whether halo exchanges use it: `[parallel] halo_exchange`, on several ranks); HDF5 (serial or parallel), CGNS, zlib and KaMinPar. Then a row per rank: host, device (GPU and memory, else the CPU), the GPU's index among those it sees, its CPUs, threads and whether OpenMP binds them. The placement checks are the run's own (`Ranks` at the start of a run on several ranks) |
| Diagnostics | Every error, then every warning: its code, what is wrong with its numbers and the fix, then the anchor below that explains it |

## Diagnostics

Each error and warning has a stable code that scripts can match. Errors (`E-`) make the exit status 1; warnings (`W-`) do not. A run reports the same codes, and those of its own warnings and errors ([Warnings and errors](running.md#warnings-and-errors)).

The check goes on past an error where the next part of the setup does not need the part that failed: `[run]`, `[physics]` and the `[mesh]` keys are read independently, and so is each `[[boundaries]]` and `[[write_data]]` entry, so a single check reports their errors together. These reads need no mesh; what needs it (a boundary's zone, a writer's region) is checked once they all succeed, again entry by entry. Warnings printed during the setup (`W-FORMAT-VTU`, `W-KEY-IGNORED`) are part of the report.

An input still being written fails on what it does not have yet: a required key or table, or its mesh file. These errors are *missing pieces* (`"missing": true` in the JSON). `--partial` makes the exit status 0 when they are the only errors, for an editor that checks the input after each change; [`mallard list keys input.toml`](#the-key-catalog) and `mallard input resolve` report the same missing pieces of the keys, without the mesh.

| Code | What it means | What to do |
|---|---|---|
| <a id="e-input"></a>`E-INPUT` | The setup stopped on an invalid input: a syntax error, a value of the wrong type or dimension, a missing key, a zone without a condition. The message names the key and its line, what it accepts, and the docs of the key | Fix the key; the report covers only what the setup got to, past the failed entries (see [Unknown and unused keys](input_files.md#unknown-and-unused-keys)) |
| <a id="e-setup"></a>`E-SETUP` | The setup stopped on another error: a file it cannot read, a mesh it cannot partition, memory it cannot allocate | The message says what failed |
| <a id="e-key-unused"></a>`E-KEY-UNUSED` | A key that no setting reads: misspelled, in the wrong table, or of an option not chosen. The message gives its line and the closest key the setup looked up. After a setup stopped by an error, only the keys Mallard does not know ([Unknown and unused keys](input_files.md#unknown-and-unused-keys)) | Fix or remove it. A run rejects the same keys |
| <a id="w-key-deprecated"></a>`W-KEY-DEPRECATED` | A key renamed or replaced in a later release, still read for now | `mallard input upgrade input.toml` rewrites it ([Inputs from older releases](input_files.md#inputs-from-older-releases)) |
| <a id="e-catalog-write"></a>`E-CATALOG-WRITE` | `--catalog FILE` cannot be written | Check the path and its permissions |
| <a id="e-ranks"></a>`E-RANKS` | `--ranks N` in a check run under `mpirun` on another number of ranks | Check serially (memory is then scaled to N ranks) or on N ranks |
| <a id="e-memory-device"></a>`E-MEMORY-DEVICE` | The estimated peak per rank exceeds the device's memory | Run on more ranks or GPUs, or on a coarser mesh; GPU sizing says how many fit |
| <a id="e-view-entries"></a>`E-VIEW-ENTRIES` | With `--ranks N`, the largest part holds more cells than fit in the most entries a Kokkos View of rank 2 or more addresses (from the check's View with the most entries per cell); the run would stop at setup | Run on as many times more ranks as the message says |
| <a id="e-region-empty"></a>`E-REGION-EMPTY` | A region the case uses overlaps the domain's bounding box but touches no cell: too thin, or in a hole of the mesh | Enlarge or move it; `--view` shows it with the mesh's zones ([Regions on a mesh](geometry.md#regions-on-a-mesh)) |
| <a id="e-region-outside"></a>`E-REGION-OUTSIDE` | A region the case uses lies outside the domain. The message gives both extents | Move it inside: often a unit or a sign ([Regions on a mesh](geometry.md#regions-on-a-mesh)) |
| <a id="w-region-partly-outside"></a>`W-REGION-PARTLY-OUTSIDE` | A region from an STL or OBJ file reaches outside the domain; its part outside is left out. The message gives both extents | Check its placement (`translate`, `rotate`), or accept the part inside ([Regions from CAD surfaces](geometry.md#regions-from-cad-surfaces)) |
| <a id="w-region-scale"></a>`W-REGION-SCALE` | A region from an STL or OBJ file is more than 10 times larger, or 1000 times smaller, than the domain: likely the wrong `units` | Set `units` to the unit the file was drawn in ([Regions from CAD surfaces](geometry.md#regions-from-cad-surfaces)) |
| <a id="w-probe-outside"></a>`W-PROBE-OUTSIDE` | Part of a probe lies outside the domain: samples of a line or surface outside the mesh, or part of a filled region, which it leaves out. The message gives how much and where | Move the probe inside the domain, or accept the part it samples ([Probes](probes.md#probes-probes)) |
| <a id="w-quality-non-orthogonality"></a>`W-QUALITY-NON-ORTHOGONALITY`, <a id="w-quality-skewness"></a>`W-QUALITY-SKEWNESS`, <a id="w-quality-aspect-ratio"></a>`W-QUALITY-ASPECT-RATIO`, <a id="w-quality-volume-ratio"></a>`W-QUALITY-VOLUME-RATIO` | Cells above the metric's limit (70 deg, 0.5, 1000, 10). Such cells limit the time step and the accuracy, and can make a run diverge | Improve the mesh where they are: `--mesh-fields PREFIX` writes the metrics as fields ([Mesh quality](meshes.md#mesh-quality)) |
| <a id="e-mesh-fields"></a>`E-MESH-FIELDS` | `--mesh-fields` could not write its files, or `--cells` or `--region` selects no cell: an id beyond the mesh's cells, a region that touches none | Check the path, the ids (global, from 0) and the region ([Mesh and stencil fields](output.md#mesh-and-stencil-fields)) |
| <a id="e-initial-write"></a>`E-INITIAL-WRITE` | `--initial PREFIX` could not write the initial state | Check the path and its permissions ([The initial state](#the-initial-state-before-a-run)) |
| <a id="w-cfl-limit"></a>`W-CFL-LIMIT` | The CFL number at the initial state is above the time integrator's stability limit for smooth flow (1.2 for SSPRK3, 1.35 for RK4) | Lower `run.cfl`, or `run.dt` |
| <a id="w-positivity-cfl"></a>`W-POSITIVITY-CFL` | TENO's `bound_preserving` turns the [positivity limiter](numerics.md#positivity-limiter) on, but the time step cannot give its guarantee: `cfl` above 0.5, a fixed `dt`, or an integrator other than `FE`, `SSPRK3` and `SSPRK54` | Set `run.cfl` to 0.5 or less with `SSPRK3` |
| <a id="w-trigger-never"></a>`W-TRIGGER-NEVER` | A `[[triggers]]` entry cannot fire before `t_stop`: its `for` is longer than the run, or its condition reads only `t`, compared with numbers, and is false at every time to `t_stop` | Check the condition's numbers and their units (seconds), or `for`; raise `run.t_stop` if the run is too short ([Triggers](running.md#triggers)) |
| <a id="e-restart-incompatible"></a>`E-RESTART-INCOMPATIBLE` | A start from a restart file whose input the case changes so that the file cannot be continued: another mesh, units, variables (species), dimension or precision, or other averages to continue ([Restarting with an edited input](#restarting-with-an-edited-input)) | Undo the change; start on another mesh with `[initialize] type = "remap"`; set `statistics.reset = true` for other averages |
| <a id="w-restart-resets"></a>`W-RESTART-RESETS` | A start from a restart file whose input the case changes so that some state the file holds starts afresh: the averages of `statistics.reset`, an averaged probe's average, particles' added properties, characteristic boundary states, a renamed trigger's firings ([Restarting with an edited input](#restarting-with-an-edited-input)) | None needed if that is intended |
| <a id="w-tfles-thickening"></a>`W-TFLES-THICKENING` | TFLES thickens the flame by more than 5 (`F = n_res Delta / delta_L`). Beyond that the flame's response to turbulence is unreliable | Refine the mesh where the flame goes, or lower `les.combustion.n_res` ([LES](les.md#thickened-flames-lescombustion)) |
| <a id="w-wall-y-plus"></a>`W-WALL-Y-PLUS` | First cells of walls without a wall model above y+ 1, which DNS and wall-resolved LES need. The message gives the first-cell distance to aim for | Refine toward the walls, or model them (`wall_model`) ([Resolution](#resolution)) |
| <a id="w-wall-spacing"></a>`W-WALL-SPACING` | Wall cells longer along the flow (x+) or wider across it (z+) than the regime needs: 15 and 8 for DNS, 150 and 40 for wall-resolved LES | Refine along the walls ([Resolution](#resolution)) |
| <a id="w-wall-model-exchange"></a>`W-WALL-MODEL-EXCHANGE` | A wall model's exchange points reach below the log layer (y+ 30) that its law assumes | Raise `exchange_distance` or `exchange_cells` |
| <a id="w-dns-eta"></a>`W-DNS-ETA` | A case without `[les]` (DNS) whose mean cell is more than 2 Kolmogorov lengths, over the domain or over a [region](#values-per-region). The dissipation is not resolved | Refine to the cell size the message gives, or model the small scales (`[les]`) ([Resolution](#resolution)) |
| <a id="w-particle-size"></a>`W-PARTICLE-SIZE` | Solid particles whose diameter is more than a tenth of their cell's size (its volume to the power 1/3, area to 1/2 in 2D). The point-particle model takes the gas at a particle to be undisturbed by it ([Particles](particles.md#two-way-coupling)) | Coarsen the mesh where the particles are, or use smaller particles |
| <a id="w-particle-volume-fraction"></a>`W-PARTICLE-VOLUME-FRACTION` | The particle volume fraction exceeds 1% in some cell at the initial state. The suspension is not dilute: collisions (four-way coupling) and the volume the particles take from the gas, which the model leaves out, matter there ([Particles](particles.md#two-way-coupling)) | Fewer or smaller particles, or a wider `deposition_width` if the concentration is a deposition artifact |
| <a id="w-paraview-version"></a>`W-PARAVIEW-VERSION` | A `[[write_data]]` writes the mesh and its particles as blocks of one VTKHDF file (`fields` and `particle_fields`), which ParaView reads from version 6.0 ([Particle snapshots](output.md#particle-snapshots)) | Use ParaView 6.0 or later, or set `particles = "separate"` for a file of the mesh and one of the particles |
| <a id="w-table-pressure"></a>`W-TABLE-PRESSURE` | `gas = "flamelet"`: the initial pressure, or a boundary's prescribed pressure, differs by more than 10% from the pressure the table was generated at. Its flamelets' chemistry and transport hold at that pressure | Generate the table at the run's pressure ([Tabulated chemistry](flamelet.md)) |
| <a id="w-table-transport"></a>`W-TABLE-TRANSPORT` | `gas = "flamelet"`: the table's flamelets were computed with other than unity-Lewis transport (its `/model_data` attribute `transport`), while the flamelet gas diffuses `Z`, `C` and enthalpy at unity Lewis number | Generate the table with `unity-lewis` transport, unless differential diffusion in the flamelets is what is studied ([Tabulated chemistry](flamelet.md#transport-of-the-flamelets)) |
| <a id="w-sizing-fixed"></a>`W-SIZING-FIXED` | With `--memory` (or a GPU's own), even the memory that does not grow with the cells does not fit in the memory per rank | Size for a larger memory |
| <a id="w-sizing-parts"></a>`W-SIZING-PARTS` | No partition into a few thousand parts fits in the memory per rank | Size for a larger memory, or coarsen the mesh |
| <a id="w-output-size"></a>`W-OUTPUT-SIZE` | A `[[write_data]]` entry writes a [high-order view](output.md#high-order-view) of more than 10 GB per snapshot. The message gives its size and that of the cell values | Write that entry less often, or set `high_order = false` to write the cell values alone (`mallard post derive --high-order on` can write the view later) |
| <a id="e-env-gpu-aware-mpi"></a>`E-ENV-GPU-AWARE-MPI` | The build passes device buffers to MPI (`-DMallard_GPU_AWARE_MPI=ON`), but the MPI library says it cannot read device memory (Open MPI's `MPIX_Query_cuda_support`, `MPIX_Query_rocm_support`): the run would crash or read garbage | Load an MPI built with CUDA or ROCm support, or rebuild with `-DMallard_GPU_AWARE_MPI=OFF` ([MPI](parallel.md#mpi)) |
| <a id="w-env-host-staging"></a>`W-ENV-HOST-STAGING` | A GPU run on several ranks whose halo exchanges copy device buffers to host memory and back: neither NCCL (`[parallel] halo_exchange = "nccl"`) nor GPU-aware MPI | Use NCCL, or rebuild with `-DMallard_ENABLE_NCCL=ON` or `-DMallard_GPU_AWARE_MPI=ON` |
| <a id="w-env-placement"></a>`W-ENV-PLACEMENT` | Ranks placed so that they waste hardware: several ranks on a GPU, more ranks than GPUs on a node, an idle GPU while others are shared, ranks on CPUs away from their GPU's NUMA node; on CPUs, more threads than cores on a node, or pinned threads of ranks that share cores | One rank per GPU, each bound to the cores next to it ([GPUs and cores](parallel.md#gpus-and-cores), [the rank report](parallel.md#the-rank-report)) |
| <a id="w-env-thread-binding"></a>`W-ENV-THREAD-BINDING` | OpenMP builds: ranks with several threads but neither `OMP_PROC_BIND` nor `OMP_PLACES` set, so their threads may migrate between cores | Set `OMP_PROC_BIND=spread` and `OMP_PLACES=threads` |

## The report as JSON

`--format json` prints the same report as one JSON object on stdout, and nothing else; the setup's sections are left out. The exit status is the same. Its `schema` is `"mallard-check"` and its `version` 1: a version gains members, and changes only when an existing member changes meaning. Numbers are SI (bytes, seconds, meters) and read back exactly; a number that is not estimated is `null`, and a section that was not reached is `null`.

| Member | Holds |
|---|---|
| `version`, `status` (`ok`, `warning`, `error`), `errors`, `warnings`, `input_file` (`null` without an input), `setup_done`, `dim` | The result |
| `diagnostics` | `[{severity, code, message, docs, key, element, line, column, missing}]`, in the order found: `key` is the key path the diagnostic is about, with the element of an array of tables by index or by name (`boundaries[1].T`, `boundaries[name = "inlet"].T`), `element` that element (`boundaries[1]`), and `line` and `column` where its value (or, for a key not set, its table) is in the input, each `null` where unknown; `missing` marks a missing piece |
| `unused_keys` | `[{key, line, suggestion}]` (`null` where unknown) |
| `boundaries` | `[{zone, condition, faces, details, turbulence}]` |
| `particle_injectors` | `[{name, site (point, zones, region), where, center, box, measure, direction (a vector, "inward_normal", or "gas" for particles at the gas velocity), speed, cone_angle (degrees), rate, count (`null` for rate and mass_flow injectors), mass (`null` unless given), mass_flow, start, end, weight, mean_diameter, sauter_diameter, parcels}]` ([Injectors](particles.md#injectors)); `parcels` over the run, `null` when it does not end; `speed`, `direction`, `cone_angle`, `rate`, `weight` and the diameters are `null` where they are expressions |
| `unassigned` | `[{zone, faces}]`: the zones whose faces have no condition, as the `E-INPUT` error names them (the setup stops; `--view` then draws the mesh alone); if the setup stopped at an entry before it assigned the zones, the zones no entry names |
| `periodic` | `[{zones, map, translation, angle, center, axis, faces, area, node_offset_max, node_offset_relative}]`, one per pair the mesh joined: `zones` (`null` for a generated mesh's sides joined without names), `map` (`translation` or `rotation`; `angle` in degrees about `axis` through `center`), the faces joined (one per face of each zone) and their `area` (2D: length), and the largest distance between a node and its partner's image, in m and over the mean face size (round-off for a periodic mesh). Given whenever the setup read the mesh, also if it stopped later |
| `regions`, `case_view`, `case_view_images`, `initial_file` | `[{name, of_mesh, dimension, measure, per_radian, cells, exact, resolution}]`; the case view's ParaView file, and its images ([The case view](#the-case-view)); the file of `--initial` ([The initial state before a run](#the-initial-state-before-a-run)) |
| `geometry_only`, `view` | Whether `--geometry-only` set up the geometry alone; with `--view`, the case view's files, every block's metadata and each boundary's frame (`mallard-case-view`, the [session](session.md)'s `case.view`), `null` without it ([Block metadata](#block-metadata)) |
| `boundary_values` | With `--boundary-values`: each entry's file and the range of each column (`mallard-boundary-values`; [Boundary values](#boundary-values)), else `null` |
| `mesh_quality`, `mesh_fields_file`, `stencil_file` | By field name (`NON_ORTHOGONALITY`, ...): `{name, min, max, mean, units, limit, above_limit, histogram: {edges, counts}, worst: [{value, cell, x}]}`, the histogram over every cell in 20 equal bins from `min` to `max` (one bin if they are equal); the files of `--mesh-fields` |
| `time_step` | `t`, `dt`, `dt_cfl1`, `cfl`, `cfl_limit`, `integrator`, `set_by` (`CFL`, `fixed`, `sponge`), `limiting_cell`, `limiting_x`, `region_cells`, `region_lo`, `region_hi` |
| `resolution` | By id (`cell_size_min`, `u_tau`, `y_plus_max`, `eta`, `delta_over_eta_mean`, `tfles_thickening_max`, ..., and `region.<name>.<id>` [per region](#values-per-region)): `{quantity, value, units, target, status, basis, x, region}` (`region`: `null` for the domain's) |
| `memory` | Bytes of the largest rank: `bytes`, `bytes_peak`, `local_cells`, `local_owned`, the `target_*` of `--ranks`, `device_capacity`, `outside_kokkos`, `view_entries_per_cell` and `view_max_local_cells` (0: no View limits the cells), and by category `at_setup_peak`, `steady` and `released_on_devices` (of `steady`, what GPU runs free after setup and this CPU build keeps) |
| `outputs` | `[{prefix, format, bytes, high_order_bytes}]`, one per `[[write_data]]`: the bytes of a snapshot before compression (the mesh counted where each snapshot repeats it), and of its [high-order view](output.md#high-order-view) (0 without one) |
| `sizing` | `name`, `gpu`, `memory`, `margin`, `outside_kokkos`, `bytes_per_cell`, `fixed_bytes`, `max_local_cells`, `limit` (`memory` or `view_entries`: what limits `max_local_cells`), `min_ranks`, `min_owned`, `min_halo`, `min_peak`, `halo_ranks`, ... |
| `environment` | `build` and `dependencies` (the run block's), `solvers` (the dimensions installed), `ranks`, `hosts`, `ranks_per_host`, `gpu_aware_mpi` (`library`: what the MPI library says, `null` if it does not; `used`), `nccl` (`used`), `placement`: `[{rank, host, device, threads, cpus, omp_bind, gpu, gpu_index, gpu_numa, gpus_visible}]` |
| `restart` | `null`, or for a start from a restart file: `{file, step, t, run_id, input_recorded, changes: [{key, restart, case, effect, detail}]}` ([Restarting with an edited input](#restarting-with-an-edited-input); JSON Schema: [`docs/schemas/check-restart.schema.json`](../schemas/check-restart.schema.json)) |
| `cost` | `cells`, `ranks`, `throughput` (cells/s of one rank alone), `wall_per_time` (wall seconds per unit simulated time on `ranks`), `flow_through_time`, `t_stop`, `n_steps`; `throughput_source` (`option`, `steps`, `model`, or empty without an estimate), `throughput_basis`, `throughput_uncertainty`, `measured_throughput` (`--steps`: cells/s per rank on this check's ranks), the workload (`device`, `hardware`, `threads`, `reconstruction`, `physics`, `species`, `particles`), `ranks_per_node`, `efficiency`, `uncertainty` (relative, of the wall times), `model` (the step-time coefficients `t0`, `beta`, `gamma`, `delta`, `particle`, `particle_mpi`, with `runs`, `cases`, `fit_error`, `held_out_error`, `held_out` and `basis`; null without one) and `scaling`: per rank count `ranks`, `nodes`, the largest part's `owned`, `halo`, `neighbors`, `remote_neighbors` and `halo_remote`, `step` (s), `efficiency`, `wall_per_time` and `hours_per_time` |

```sh
mallard check input.toml --format json | python3 -c "import json, sys; r = json.load(sys.stdin); print(r['status'], [d['code'] for d in r['diagnostics']])"
```

## Restarting with an edited input

`mallard check input.toml --restart FILE` (or an input with `[initialize] type = "restart"`) checks the run as
started from FILE, and compares the case's resolved input with the one the file was written with (its run block's).
Each key that differs is listed with both values and what a start from the file does with it:

| Effect | Means | Keys |
|---|---|---|
| `accepted` | The run continues the file's state with the new value | Most: stop conditions, CFL, output, numerics, models without state, boundary values |
| `resets` | The run starts, and some state the file holds starts afresh at its time (a `W-RESTART-RESETS` warning) | Any `[statistics]` key with `reset = true`; a probe with `average` or `spectra`; `[particles]` (added velocities, temperatures, quantities); a boundary's `type` (characteristic wave states); a trigger's `name` |
| `incompatible` | The file cannot be continued (an `E-RESTART-INCOMPATIBLE` error) | `[mesh]` (except `cell_order` and curved geometry), `physics.units`, a change of the variables (species) the file holds, other `[statistics]` fields, products, batches, spectra, phase or conditional averages without `reset = true`, another dimension or precision |

`[initialize]`, which the restart replaces, is left out. Values are compared as resolved, so a file named by
another path (relative in one input, absolute in the other) counts as a change. A setup that stops on an error
lists only the keys it got to. A file whose run block holds no resolved input (written before Mallard 0.10) lists
no keys. The JSON report's `restart` member holds the list.

## Resolution

The report compares the mesh with the scales the case sets, so that an
under-resolved DNS or wall-resolved LES shows before the run. These are
estimates: each line says what it assumes, a scale the case does not set is
reported as not estimated, and a mesh short of its target is a warning, not an
error. For `examples/channel_retau180` on 24 × 32 × 16 cells, started from a
laminar profile:

```text
== Resolution ========================================================================= WARN
  Estimates from the initial state, against the targets of the case's regime (DNS, or LES
  with [les]); value -: not estimated, for the reason its basis gives. See
  docs/guide/check.md#resolution.
  status  quantity                      value      units          target       basis
          cell size V^(1/3), smallest    0.129     m                           over every cell
          cell size V^(1/3), mean        0.218     m                           volume-weighted
          cell size V^(1/3), largest     0.249     m                           over every cell, at (8.639, 1.057, 1.44)
                                                                               m
          friction velocity u_tau        0.065     m/s                         root mean square over the walls' area,
                                                                               from Dean's channel correlation at the
                                                                               forcing's Re_b = U_b 2h / nu = 5.6e+03 (h
                                                                               = volume / wall area = 1)
  WARN    first-cell y+, largest         1.43      wall units     <= 1 (DNS)   first cell centers of the walls without a
                                                                               wall model, at (0.2618, 1.992, 0.1309) m
          first-cell y+, mean            1.43      wall units                  area-weighted over every wall
  WARN    wall-cell x+, largest         95.2       wall units     <= 15 (DNS)  wall faces' extent along the flow
  WARN    wall-cell z+, largest         47.6       wall units     <= 8 (DNS)   wall faces' extent across the flow
          dissipation epsilon, mean      0.00422   m^2/s^3                     the forcing's power, u_tau^2 U_b / h
          kinematic viscosity nu, mean   0.000357  m^2/s                       the mean mu over the mean rho
          Kolmogorov length eta          0.0102    m                           (nu^3 / epsilon)^(1/4)
  WARN    cell size / eta, mean         21.4       dimensionless  <= 2 (DNS)   the volume-weighted mean cell size over
                                                                               eta
          cell size / eta, largest      24.5       dimensionless               the largest cell size over eta, at
                                                                               (8.639, 1.057, 1.44) m
...
== Diagnostics ======================================================================== WARN
  status  code            message, then the docs that explain it
  WARN    W-WALL-Y-PLUS   first cells at y+ up to 1.43 (at (0.2618, 1.992, 0.1309) m; u_tau from Dean's channel
                          correlation): DNS needs y+ <= 1 at the first cell centers: place them at most 0.0055 m from
                          the wall, or model the walls (wall_model)
                          docs/guide/check.md#w-wall-y-plus
  WARN    W-WALL-SPACING  wall cells up to x+ 95.2 and z+ 47.6 (along the flow and across it): DNS needs x+ <= 15 and z+
                          <= 8: refine the mesh along the walls
                          docs/guide/check.md#w-wall-spacing
  WARN    W-DNS-ETA       DNS: cells of 21.4 eta on average (eta 0.0102 m from the forcing's power, u_tau^2 U_b / h):
                          resolving the dissipation needs about 2 eta or less: refine to cells of 0.0204 m, or model the
                          small scales with LES ([les])
                          docs/guide/check.md#w-dns-eta
```

| Scale | Estimated from |
|---|---|
| Cell size | `V^(1/d)` of every cell |
| Friction velocity `u_tau` (walls of viscous cases) | A restart's (or remap's) first-cell velocity, by the linear law or the log law; else, with `source.mass_flow`, Dean's channel correlation `C_f = 0.073 Re_b^(-1/4)` at the bulk velocity `U_b` and `h` = volume / wall area (the half-height of a channel); else a flat plate's mean skin friction (laminar, or turbulent above `Re_L = 5e5`) over the walls' length along the mean flow at the largest initial speed |
| y+, x+, z+ | The first cell center's distance to the wall, and the wall face's extents along the flow and across it, in wall units `nu / u_tau` |
| Wall model's exchange point | `exchange_distance`, or `exchange_cells` wall-cell heights, in wall units |
| Dissipation `epsilon` | With [`check.statistics`](../input.md#check), an earlier run's averages: `nu <STRAIN_RATE^2>` (`2 nu <S_ij S_ij>`, the incompressible dissipation, mean and fluctuations) per cell, or `nu <omega^2>` from `MEAN_ENSTROPHY` (equal over a periodic box or between walls, not locally); else with `source.mass_flow`, the forcing's power `u_tau^2 U_b / h`; else the viscous dissipation of the initial (or restart) velocity field. Mass-weighted over the domain, or the region |
| Kolmogorov length `eta` | `(nu^3 / epsilon)^(1/4)` with the domain's mean `nu` |
| Taylor microscale `lambda` | `(15 nu u'^2 / epsilon)^(1/2)`, `u'` the velocity's fluctuation about its mean (from the field, not the forcing) |
| Flame thickness | `les.combustion.delta_L` (TFLES): cells across it. Otherwise not estimated |

The targets the warnings use, by regime (LES when `[les]` sets a model, DNS
otherwise; walls with a `wall_model` are wall-modeled):

| Regime | Target |
|---|---|
| DNS | Cells of at most about 2 `eta` on average; first cells at `y+ <= 1`, wall cells at `x+ <= 15`, `z+ <= 8` (about Kim, Moin & Moser, 1987) |
| Wall-resolved LES | First cells at `y+ <= 1`, wall cells at `x+ <= 150`, `z+ <= 40` (the coarse ends of Georgiadis, Rizzetta & Fureby, 2010) |
| Wall-modeled LES | Exchange points in the log layer, `y+ >= 30` |
| TFLES | Thickening `F = n_res Delta / delta_L` at most 5 |

### Values per region

The domain's rows come first, then the same values for each region of
[`check.regions`](../input.md#check) (by default every cell zone of the mesh),
each quantity named after its region (`wake: cell size / eta, mean`) and its
id prefixed by `region.<name>.` (`region.wake.delta_over_eta_mean`, with
`"region": "wake"` in the JSON): the region's cell sizes (weighted by its volume
fraction in each cell), first-cell y+ of its wall cells, cells across `delta_L`
(TFLES), and its own dissipation, mean `nu`, `eta` and cell size over `eta`.
A region short of the DNS target is a `W-DNS-ETA` warning of its own. The
dissipation of a region is its own share of the field's (the statistics', or the
initial state's); with the forcing's power, which only balances over the whole
domain, it is the domain's.

![A developing channel flow checked in two regions: cell size over the Kolmogorov length per cell, above 2 in the wall layers and below in the core; first-cell y+ along the bottom wall, above 1 near the inlet and below downstream; the checked rows of the domain and each region against their DNS targets](../images/guide/check_resolution-light.svg#gh-light-mode-only)
![A developing channel flow checked in two regions: cell size over the Kolmogorov length per cell, above 2 in the wall layers and below in the core; first-cell y+ along the bottom wall, above 1 near the inlet and below downstream; the checked rows of the domain and each region against their DNS targets](../images/guide/check_resolution-dark.svg#gh-dark-mode-only)

Air at 20 m/s entering a 50 mm × 10 mm channel of 80 × 48 cells, checked
from the restart file of an earlier run that averaged the strain rate, with
`regions` `entrance` (the first 12.5 mm) and `downstream`. Top: the
`DELTA_OVER_ETA` of `--mesh-fields` (the line is the DNS target, 2). Bottom:
`Y_PLUS` along the bottom wall, and the rows of the report with a target, as
a ratio to it. The wall shear near the inlet makes the `entrance` region's
first cells 3.5 wall units high, while the `downstream` region's pass (0.88);
both regions miss the Kolmogorov target, the `entrance` the most, through
their wall layers.

The initial state of a turbulent case seldom has the dissipation the run will
reach. An earlier run, on a coarser mesh or for a shorter time, gives a better
one: average the strain rate in it, write a restart file, and give that file to
`check.statistics` (on this mesh):

```toml
# The earlier run
[statistics]
fields = ["STRAIN_RATE"]
products = ["STRAIN_RATE*STRAIN_RATE"]

# The checked case
[check]
statistics = "run1/restart_020000.restart"
regions = ["wake"]
```

`--mesh-fields PREFIX` also writes the estimates' fields with the mesh-quality
ones: `Y_PLUS` on wall cells, `DELTA_OVER_ETA` (cell size over the Kolmogorov
length) and `CELLS_PER_DELTA_L` (TFLES), to see in ParaView where the mesh is
short. Without `check.statistics` the mean `eta` stands for the whole domain, so
`DELTA_OVER_ETA` is pessimistic where the flow dissipates less than its mean
(far from walls, in a free stream); with it, each cell has its own `eta`.

## The key catalog

`--catalog FILE` writes every key the setup looked up for the input, as JSON: [the key catalog](../design/documentation.md#the-key-catalog).

## The case view

`--view view` draws the case before it runs, so that a misplaced region, a
boundary with the wrong condition or a mesh in millimeters read as meters shows
at a glance. It writes, without running the case:

- `view/case-light.svg` and `view/case-dark.svg`: the annotated image, drawn by
  Mallard itself (no renderer, no ParaView). Every boundary zone is colored by
  the type of its condition and labeled with its name, its condition and the
  values the input sets, in their units (`left: inlet_mass_flow, T = 300.0 K,
  mdot = 0.2 kg/s`); every region, probe, snapshot region and periodic pair
  by its name. A legend, the axes, a scale bar and the domain's extent with its
  units complete it. In 2D, the mesh's edges are drawn up to 10,000 cells. In
  3D, an isometric view sits over three orthographic ones (x-y, x-z, z-y);
  surfaces are drawn as their outlines, sharp edges and silhouettes over
  translucent faces, and only the isometric view is labeled. Boundary zones
  curved by [curved boundaries](meshes.md#curved-boundaries) are drawn on
  their curved geometry, in the ParaView file too.
- `view/case.vtkhdf` (builds without HDF5: `view/case.vtm` with its `.vtu`
  files, each named after its block with the characters Windows forbids as
  `_` and made unique, the `.vtm` keeping the block's name) for ParaView 5.12 or later: one named block each for the mesh's cells
  (`domain`), every boundary zone and cell zone, every region the case uses
  (as [Checking regions](geometry.md#checking-regions) describes), every probe
  on points, lines or surfaces of its own, and every periodic pair (each face
  with `SIDE` 0, its image on the partner zone with `SIDE` 1). Boundary zones
  carry each face's `NORMAL` and `AREA`; walls also carry `Y_PLUS`, the first
  cell's y+ of each face as the [resolution](#resolution) report estimates it,
  once it estimates one (a viscous case with a friction velocity).

A setup that stops (a boundary zone without a condition, a missing key) still
draws the mesh alone, its zones and periodic pairs, so that what it stopped on
can be seen; the JSON report's `unassigned` lists the zones without a
condition.

`--geometry-only` sets up only what the view draws: the mesh, its zones, the
boundaries' conditions, the regions, probes, snapshot regions and periodic
pairs. It skips the numerics (TENO's and MUSCL's stencils), the initial state
and the checks of the run (time step, resolution, mesh quality, memory, cost),
so a preview can follow each edit of a large case: on two CPU threads, 1.3 s
instead of 18.6 s for `examples/explosion_3d` (262,144 cells, TENO), 2.6 s
instead of 10.8 s for `examples/pulsed_jet` (442,368 cells, TENO). Its blocks
and images are the whole check's, byte for byte, but for what needs the
initial state: walls' `y_plus` and regions defined by the solution are left
out. Keys are not checked
for use, since the keys of the numerics and the initial state go unread: run
the whole check before the run.

```bash
mallard check input.toml --view view
mallard check input.toml --view view --geometry-only   # the same view, without numerics or initial state
mallard info mesh.msh --view view   # the mesh alone: its cells, zones and periodic pairs
```

### Block metadata

Each block says which part of the input it draws, so that a script or the GUI
can go from a block to the table that defines it without parsing its name
(which has `/` written as `_`). The metadata is the field data of each block
in the ParaView file, and the `view` of the JSON reports (`mallard check
--format json`, `mallard info MESH --view DIR --format json`), schema
`mallard-case-view`, version 1:

| Member | Holds |
|---|---|
| `name` | The block's name in the ParaView file |
| `kind` | `mesh` (the domain's cells), `boundary`, `cell_zone`, `region`, `probe`, `snapshot` (a `[[write_data]]` region) or `periodic` |
| `key` | The key path of the input value it draws: `boundaries[name = "inlet"]`, `regions.heater` (a named region), `sponges[0].region`, `probes[name = "s"].region`, `probes[name = "wake"]` (a probe on points or lines of its own), `write_data[prefix = "out/near_wake"].region`; `null` for the mesh, a zone without a condition and a periodic pair |
| `element` | The input table that holds it: `boundaries[name = "inlet"]`, `regions.heater`, `sponges[0]`, `probes[name = "s"]`, `write_data[prefix = "out/near_wake"]` |
| `index` | The element's index in its array of tables (`[[probes]]`: 0 for the first), `null` for a table that is in none; a zone with several conditions (`where`) gives its first |
| `zone` | Boundary and cell zones: the mesh's zone, as the mesh names it |
| `cells` | The block's cells, over every rank: cells, faces, segments or points |
| `condition` | Boundary zones: the type of their condition; `null` for other blocks |
| `label` | The block's label in the images (its name if it has none) |

The JSON's `view` also has `files` (the ParaView file, then the images),
`geometry_only` and `frames`. `mallard check --view DIR --format json`'s `view`
is the result of the [session](session.md)'s `case.view`, and its `frames` say
where each `[[boundaries]]` entry's [local coordinates](boundary_conditions.md#local-coordinates)
start: its `shape` (`curve` in 2D; `four-sided`, `ring` or `disk` in 3D),
`origin` (2D: the end where u = 0; 3D: the face center nearest to u = v = 0),
`u_direction` (the unit vector along which u grows there), `normal` (the
inward unit normal at the origin), `length` and, in 3D, `width` (the largest u_m and v_m).
An entry whose faces have no u (a closed curve, a zone of several pieces) has
`shape` `null` and says why in `error`. `mallard info`'s view has no frames. In the ParaView file, each block's field data has `kind`,
`key`, `element` and `zone` as strings (empty for `null`), `element_index`
(-1 for `null`) and `metadata_version`.

```sh
mallard check input.toml --view view --format json | python3 -c "import json, sys; [print(b['name'], b['kind'], b['element'], b['index']) for b in json.load(sys.stdin)['view']['blocks']]"
```

![The case view of a 2D duct: the inlet, outlet and walls labeled with their conditions and values, a heater region, a sponge, a line, a point and a circle probe, the mesh, the domain's extent, axes and a scale bar](../images/guide/case-view-light.svg#gh-light-mode-only)
![The case view of a 2D duct: the inlet, outlet and walls labeled with their conditions and values, a heater region, a sponge, a line, a point and a circle probe, the mesh, the domain's extent, axes and a scale bar](../images/guide/case-view-dark.svg#gh-dark-mode-only)

![The case view of a 3D channel periodic across its span: an isometric view labeled, over three orthographic views](../images/guide/case-view-3d-light.svg#gh-light-mode-only)
![The case view of a 3D channel periodic across its span: an isometric view labeled, over three orthographic views](../images/guide/case-view-3d-dark.svg#gh-dark-mode-only)

Pitfalls:

- Filled regions show their own boundary clipped to the domain: exact for
  shapes, else extracted below the cell size. The run acts on the fraction of
  each cell inside, so a region thinner than the cells still acts on the cells
  it crosses; one that crosses none is `E-REGION-EMPTY` or `E-REGION-OUTSIDE`.
- A zone split by `where` between conditions is labeled with each of them and
  colored by the first.
- Values given as expressions are shown as written, with the units they are
  in; a nondimensional case shows no units.

Figures: [`tools/docs/case_view.py`](../../tools/docs/case_view.py).

## Boundary values

`--boundary-values values` writes what each `[[boundaries]]` entry prescribes
at each of its faces, evaluated by the boundary condition itself at the
initial time, so that a profile can be checked before the run without
evaluating its expression elsewhere:

```bash
mallard check input.toml --boundary-values values --format json
```

`values/boundaries_<index>_<zone>.csv` has one row per face: `face` (a key
every partition agrees on), its center (`x`, `y`, `z`), its inward unit normal
(`n_x`, ...), the [local coordinates](boundary_conditions.md#local-coordinates)
its expressions read (`u`, `u_m`, `n`, ...), every key the entry prescribes
(`u`, `p`, `T`, `p0`, `T0`, `mass_flux`, `q`, by component as `u[0]`) and,
for `inlet_state`, `farfield` and moving walls, the velocity it prescribes
(`u_x`, ...). An `inlet_stagnation` or `inlet_mass_flow` sets its velocity
from the state inside, so for those the file has the inflow it settles at
once the initial pressure inside reaches it: `rho`, `u_x`, ..., `speed`,
`rho_u_n` (the mass flux into the domain) and `p`, the cell's pressure (a
stagnation inlet's state on its isentrope there, at rest where the pressure
inside is above `p0`; a mass-flow inlet's density at its `T`). These are
estimates: the transient of the first steps differs, and a cell flowing
supersonically through a stagnation inlet keeps the state the flux makes of it. The JSON report's `boundary_values` (schema
`mallard-boundary-values`, the result of the [session](session.md)'s
`case.boundary_values`) names each file and gives each column's `units`,
`estimated`, `min`, area-weighted `mean` and `max`.

## The initial state before a run

`--initial PREFIX` writes the initial state, as the run would start from it
(`[initialize]` with its `regions` and `data`, or the restart of `--restart`),
to `PREFIX_000000.vtkhdf` (`PREFIX_000000.vtu` in builds without HDF5): `RHO`,
`U`, `P`, `T` and, for mixtures, `Y_*`, in the units of the run's snapshots.
Open it with the case view to see that a region's override lands where it
should before the run starts.

```bash
mallard check input.toml --initial initial --view view
```
