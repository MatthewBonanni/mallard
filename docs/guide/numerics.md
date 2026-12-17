# Numerics

Mallard is an explicit, cell-centered finite volume method: each face flux is
an approximate Riemann solver applied to states reconstructed on both sides,
and Runge–Kutta schemes advance the cell averages. This page is about choosing
the options; the [theory manual](../theory/index.md) has the formulation and
[Numerical studies](../numerics/overview.md) the measurements.

## Presets

```toml
[run]
t_stop = 0.2       # no cfl needed: the preset sets it

[numerics]
preset = "high_order"   # the default: without this line, too
```

*Used in:*
[`droplet_breakup`](https://matthewbonanni.github.io/mallard/docs/examples/#droplet-breakup),
[`cbc_les`](https://matthewbonanni.github.io/mallard/docs/examples/#cbc-les),
[`detonation_1d`](https://matthewbonanni.github.io/mallard/docs/examples/#detonation-1d).

A preset picks a validated combination of every scheme choice on this page,
so most inputs need one line, or none: an input that sets neither `preset`
nor `[numerics.face_reconstruction]` runs `high_order`.

| Preset | Order | Reconstruction | Flux | Time integrator | `cfl` | For |
|---|---|---|---|---|---|---|
| `high_order` (default) | 5 (TENO-E) | TENO-E, order 5 | HLLC | SSPRK3 | 1.0 | Smooth flow, acoustics, vortices, moderate shocks: the least error for the cost ([why high order](#why-high-order)) |
| `second_order` | 2 (MUSCL) | MUSCL, Venkatakrishnan limiter | RHLL | SSPRK3 | 0.5 | Complex geometry, strong shocks and blasts |
| `first_order` | 1 | none (cell averages) | HLL | SSPRK3 | 0.5 | Debugging, start-up transients, the last fallback: low order and very dissipative |
| `les` | 2 (MUSCL) | MUSCL, no limiter | hybrid (KEEP central, HLLC at shocks) | SSPRK54 | 2.0 | Turbulence: LES and DNS |
| `reacting` | 2 (MUSCL) | MUSCL, Venkatakrishnan limiter | HLLC | SSPRK3 | 0.35 | Flames and detonations with `[chemistry]` |

Why each, and what it passes (each check runs in the test suite,
`PresetValidation.*`, with the preset alone):

- **`high_order`** is fifth order where the flow is smooth (4.9 measured on a
  convected density wave on triangles, 16² to 32² cells, at its own `cfl`)
  and ENO at discontinuities: the examples `sod`, `riemann_2d`,
  `explosion_3d`, `taylor_green_3d` and `isotropic_turbulence` use exactly
  these keys ([verification](https://matthewbonanni.github.io/mallard/validation/#accuracy)).
  It costs a stencil setup (seconds per million cells on a GPU, minutes on
  CPUs) and memory, and is not bound preserving: add
  `bound_preserving = true` and a smaller `cfl` for blasts, or use
  `second_order`.
- **`second_order`** never needs a stencil setup, works on every cell type and
  physics, and has the fewest ways to fail of the second-order schemes. RHLL does not grow carbuncles at
  strong shocks on blunt bodies or grid-aligned faces. `cfl = 0.5` is the
  first-order positivity bound of the explicit update in Mallard's CFL
  convention: the Noh implosion (`examples/noh_axisymmetric`, an
  infinite-strength shock into gas at `p = 1e-6`) keeps a positive pressure
  at 0.5 on 40², 60² and 200² cells, but not at 0.8 on 200² (`high_order` goes to
  negative pressure on it); on 60² the plateau density is within 7% of 64.
  On Sod's problem the L1 density error is 0.0029 at 200 cells.
- **`first_order`** is first order everywhere: it smears every wave over
  many cells, and its error falls only in proportion to the cell size. It
  is for debugging an input, for the first steps of a violent transient
  (restart from it with a higher order), and as the last fallback when
  nothing else stays positive. HLL, with Einfeldt's wave speeds, is the flux
  that keeps the first-order update positive ([Einfeldt et al. 1991](../references.md#einfeldt-1991)), here at
  `cfl = 0.5`, the bound above, and the most dissipative at contacts and shear
  layers, so it grows no carbuncles. On the Noh implosion at 60² cells it
  keeps a positive pressure, with a plateau density of 52 against 64: the
  price of its dissipation. It is not the scheme to judge a mesh or a result
  by.
- **`les`** (second order) leaves the dissipation to the viscosity and the SGS model: on a
  viscous 2D Taylor–Green vortex at Mach 0.1 (16² cells) the kinetic energy
  decays at the exact viscous rate to 0.02%, against 8% too fast with
  `second_order`. TENO with the hybrid flux gives the same result at ten times the cost,
  hence the unlimited MUSCL states
  ([LES design](../design/les.md#44-central-flux-for-teno-689)).
  These are the reconstruction and flux of `cbc_les` and `channel_les`, within 0.7–1.6% of the
  DNS ([benchmark](https://matthewbonanni.github.io/mallard/validation/#les)).
  SSPRK54 at `cfl = 2.0` takes two thirds of SSPRK3's right-hand-side
  evaluations at 0.8 for the same result: `cbc_les` gives the same spectra
  at both stations (log10 RMS deviation 0.107 / 0.104 and resolved energy
  1.250 / 1.020 on 64³ cells, 0.153 / 0.151 and 1.538 / 1.505 on 32³) in 408
  steps against 1,018 (64³), and the kinetic energy of
  the Taylor–Green vortex (2D as above, and 3D on 32³ cells to t = 10) agrees
  within 0.06%. Under-resolved double shear layers stay stable up to `cfl = 3.2`
  on quads and triangles, and a turbulent channel on stretched cells (32 x
  48 x 32) at 2.5.
- **`reacting`** (second order): the scheme of the validated flames and detonations
  ([benchmark](https://matthewbonanni.github.io/mallard/validation/#reacting-flow)).
  `cfl = 0.35` keeps the Strang splitting error of a CJ detonation's
  induction length within 5% (25% at 1.0). A stoichiometric H2/air flame at
  700 K, 6 cells per thermal thickness, propagates within 0.2% of Cantera's
  grid-converged speed. Steady flames alone are insensitive to `cfl` (0.05% from 0.2 to
  2.0): set `cfl = 1.0` to run them three times faster, or use
  `[chemistry] coupling = "simpler"`.

Any key the input sets wins over the preset, so a preset is also a starting
point:

```toml
[numerics]
preset = "high_order"
riemann_solver = "RHLL"     # grid-aligned strong shocks

[numerics.face_reconstruction]
order = 3                   # TENO-E 3 instead of 5
```

Reconstruction options (`order`, `limiter`) apply only when the
reconstruction type is the preset's: `type = "MUSCL"` under `high_order` gets
MUSCL's own defaults, not `order = 5`. The preset's `cfl` applies only when
`[run]` sets neither `cfl` nor `dt`. An input with `[numerics.face_reconstruction]`
and no preset gets no preset: the defaults below apply to every key it leaves
out (`type = "FO"`, first order, when the table leaves out `type`). The terminal output names the preset, whether it is the default, and every key the
input overrides, and its Numerics section lists what is used:

```
== Numerics ===========================
  setting          value
  Preset           high_order (the input sets numerics.riemann_solver = "RHLL")
  Reconstruction   TENO, order 5 (degree 4), 3 face quadrature points
  Riemann solver   RHLL
...
  quantity      value  units  basis
  CFL number    1      -      every step
  stop at time  0.2    s      simulated time
```

Each example's closest preset runs in the test suite
(`Examples/ExampleUnderPreset.*`).

### Why high order

Refining the mesh (smaller h) and raising the order (larger p) both reduce
the error, but at different rates: the error of an order-p scheme on smooth
flow falls like h<sup>p</sup>, while the cost of a 2D run grows like
h<sup>-3</sup> (cells times time steps) whatever the order. A higher order
costs more per cell, and on any but the coarsest meshes that is repaid many
times over:

![L2 density error of the isentropic vortex on irregular triangles against cell count and CPU time, for FO, MUSCL and TENO-E 3 to 6](../images/guide/high_order_cost-light.svg#gh-light-mode-only)
![L2 density error of the isentropic vortex on irregular triangles against cell count and CPU time, for FO, MUSCL and TENO-E 3 to 6](../images/guide/high_order_cost-dark.svg#gh-dark-mode-only)

*The isentropic vortex of [Shu (1998)](../references.md#shu-1998), strength
5, cut off smoothly at radius 5 so that it is smooth across the box's
periodic sides ([the vortex](../design/work_precision.md#method)),
convected 2 units across a periodic 10 × 10 box of irregular triangles
(nodes jittered by up to a quarter cell), with HLLC, SSPRK3 and `cfl = 1.0`
for every scheme (MUSCL unlimited). Error: the L2 norm of the density cell
averages at t = 2 against the exact solution. Cost: the CPU time of the
whole run, setup and output included, on 2 pinned threads of an AMD EPYC
7763, the fastest of three runs (the wall time is also recorded). Script and
data: `tools/docs/high_order_cost.py`.*

Read off the curves (interpolated between the measured meshes):

| Error | FO | MUSCL | TENO-E 3 | TENO-E 4 | TENO-E 5 | TENO-E 6 |
|---|---|---|---|---|---|---|
| 10<sup>-3</sup> | not reached (1.8 × 10<sup>-3</sup> on 524,288 cells, 1,080 s) | 6,300 cells, 1.96 s | 3,200 cells, 1.73 s | 1,100 cells, 0.69 s | 1,300 cells, 1.29 s | 850 cells, 1.17 s |
| 10<sup>-4</sup> | not reached | 70,000 cells, 81 s | 15,500 cells, 14.9 s | 3,700 cells, 3.6 s | 4,100 cells, 6.3 s | 2,200 cells, 4.3 s |
| 10<sup>-5</sup> | not reached | not reached | 73,000 cells, 151 s | 11,300 cells, 17.2 s | 11,100 cells, 25.0 s | 4,900 cells, 12.9 s |
| Measured order (two finest meshes) | 0.96 | 1.90 (1.42 from 131,072 to 524,288 cells) | 3.00 | 3.92 | 4.89 | 6.02 |

- **At an error of 10<sup>-4</sup>** TENO-E 5 needs 17 times fewer cells than
  MUSCL and 12.9 times less CPU time; FO would need, at its measured first
  order, about 430 times the cells of its finest run (some 230 million).
- **FO's finest run** (524,288 cells, 1,080 s) has an error of 1.8 × 10<sup>-3</sup>;
  TENO-E 5 has 5.0 × 10<sup>-4</sup> on 2,048 cells in 2.3 s.
- **The crossover with second order:** above an error of about 1.8 × 10<sup>-3</sup>
  (here, meshes under about 3,500 cells, some 4 cells per core radius of the
  vortex) MUSCL is as cheap as TENO-E 5 or cheaper; at 10<sup>-3</sup> it
  already costs 1.5 times TENO-E 5's time. Below it the gap widens with every
  refinement, since each halving of h divides TENO-E 5's error by about 30
  and MUSCL's by about 4.
- **Which order is cheapest:** TENO-E 4 from 10<sup>-3</sup> to
  10<sup>-4</sup>, and TENO-E 6 at 10<sup>-5</sup> (12.9 s, against 17.2 s
  for TENO-E 4). TENO-E 4 needs about as many cells as TENO-E 5 for a given
  error, at a smaller stencil, and so reaches it in 0.55 to 0.7 times TENO-E 5's
  CPU time. TENO-E 6 is cheaper than TENO-E 5 below an error of about
  3 × 10<sup>-3</sup> (0.52 times its time at 10<sup>-5</sup>) and, at the
  highest order, overtakes TENO-E 4 as the error falls. TENO-E 3 is cheaper
  than TENO-E 5 only above about 3.5 × 10<sup>-3</sup>.
- **Why `high_order` is order 5 nonetheless:** order 4 keeps its advantage
  on shocks and in 3D (0.3 to 0.7 times order 5's CPU time and 0.4 to 0.8
  times its memory, at the same or lower error). It is not as robust, though:
    - it amplifies an outgoing acoustic wave on the cylinder's stretched O-grid
      (Mach 1 in a Mach 0.2 flow);
    - it undershoots where shocks start from a corner on quads (the density by a
      third in the first steps of the 2D Riemann problem);
    - it grows acoustic modes on graded hexahedra (from 11% cell-to-cell grading).

    Order 5 passes all of these ([robustness study](../design/teno4_robustness.md)).
    For smooth flow, setting `order = 4` under
    `[numerics.face_reconstruction]` is the cheaper choice.

The same comparison on squares, in 3D, with a shock and on a GPU is in
[Performance: choosing a scheme for an accuracy target](performance.md#accuracy-target).

The advantage is for **smooth flow**. At shocks and contacts TENO-E falls
back to its ENO sector stencils and every scheme is first order there, so on
a flow dominated by discontinuities the gain shrinks to the smooth regions
between them; for the strongest shocks and blasts, `second_order` (no stencil
setup, fewer ways to fail) or, as a last resort, `first_order` is the right
tool. TENO-E also has a one-time stencil setup, included in the times above:
for TENO-E 5 it is 14% of the run on 2,048 cells and 5% on 32,768 (it grows
with the cells, the time stepping with cells times steps; seconds per
million cells on a GPU, minutes on CPUs), and it holds more memory per cell.

## Time step

```toml
[run]
cfl = 1.0          # or dt = 1.0e-4 (exactly one of the two)
t_stop = 0.2       # or another stop condition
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
| `cfl` | — | CFL number: the time step adapts to it every step |
| `dt` | — | Fixed time step |
| `cuda_graphs` | `true` | CUDA builds: launch each step as one CUDA graph where possible (same results) |
| `step_queue` | 3 | Steps the host enqueues ahead of the GPU; 1 waits for each step, 0 has the host take each step (same results) |

With a [numerics preset](#presets) `cfl` may be left out: the preset sets it.

A run also needs a [stop condition](running.md#stop-conditions).
`cfl` is the usual unstructured CFL number: on a uniform 2D grid of spacing h,
`dt = cfl * h / (|u| + |v| + 2a)` (viscous, diffusive and source limits
included). Boundary faces count the wave speed of their exterior state too
(the inflow state of `inlet_state` and `dirichlet`, or the
target of an `inlet_state` with `nscbc`), so a fast jet entering a domain at rest runs from the first
step at the requested `cfl`.

![Largest stable CFL number with SSPRK3 for each reconstruction and cell type](../images/guide/cfl_limits-light.svg#gh-light-mode-only)
![Largest stable CFL number with SSPRK3 for each reconstruction and cell type](../images/guide/cfl_limits-dark.svg#gh-dark-mode-only)

*Largest stable `cfl` for smooth flow with SSPRK3 (RK4 allows about 10%
more), measured on periodic boxes ([tables](../numerics/overview.md#time-step)).*

Rules of thumb:

- **`cfl = 1.0` with SSPRK3** is a robust default, shocks included; at most 1.2
  (SSPRK3) or 1.35 (RK4) for any cell type.
- **Extreme shocks** with bound-preserving TENO need less: 0.25 for the Noh
  implosion.
- **Chemistry** can bind first: detonations with Strang splitting need about
  0.35, or `coupling = "simpler"` at 1.0 ([Thermochemistry](thermochemistry.md#finite-rate-chemistry)).
- Inputs from Mallard 0.5 and earlier give the same time step with half their
  `cfl`.

## Reconstruction

```toml
[numerics.face_reconstruction]
type = "TENO"      # "FO", "MUSCL" or "TENO"; without a preset, the default is "FO"
order = 5          # TENO: 3 to 6
```

*Used in:*
[`sod`](https://matthewbonanni.github.io/mallard/docs/examples/#sod),
[`shu_osher`](https://matthewbonanni.github.io/mallard/docs/examples/#shu-osher),
[`riemann_2d`](https://matthewbonanni.github.io/mallard/docs/examples/#riemann-2d),
[`riemann_2d_quads`](https://matthewbonanni.github.io/mallard/docs/examples/#riemann-2d-quads),
[`double_mach`](https://matthewbonanni.github.io/mallard/docs/examples/#double-mach)
and [more](https://matthewbonanni.github.io/mallard/docs/examples/).

!!! note "Defaults"
    Without a [preset](#presets) or this table Mallard runs the `high_order`
    preset (TENO-E 5). With this table and no preset, `type` defaults to
    `"FO"`: set it. Before Mallard 0.10 the default without either was first
    order: add `type = "FO"` to reproduce older results (`mallard input upgrade`
    [notes the inputs this concerns](input_files.md#inputs-from-older-releases)).

![Density of the Sod shock tube at t = 0.2 with first order, MUSCL, TENO-E 3 and TENO-E 5 against the exact solution](../images/guide/sod_schemes-light.svg#gh-light-mode-only)
![Density of the Sod shock tube at t = 0.2 with first order, MUSCL, TENO-E 3 and TENO-E 5 against the exact solution](../images/guide/sod_schemes-dark.svg#gh-dark-mode-only)

*The Sod example (200 cells) with each reconstruction, read through a line
probe. With TENO-E 5 the contact spreads over about five cells and the shock
over two.*

| `type` | Order | Use |
|---|---|---|
| `FO` | 1 | Debugging and start-up transients; the most robust and dissipative |
| `MUSCL` | 2 | Robust and cheap; complex geometry, very large meshes, DNS of wall turbulence at fine resolution |
| `TENO` | 3–6 | TENO-E (Liang, Shyy & Fu 2025): high order in smooth regions, essentially non-oscillatory at shocks. Order 5 is the usual choice |

**MUSCL** keys: `limiter` (`venkatakrishnan`, the default; `barth_jespersen`;
`none`) and `venkatakrishnan_K` (default 5; larger is less limiting). The
limiters bound the velocity along the axes of a frame of each cell, set by
its edges on structured cells and by the flow elsewhere, so a limited run
does not depend on how the mesh is oriented
([theory](../theory/finite_volume.md#muscl)).

**TENO-E** reconstructs each cell from a large central stencil where the flow
is smooth, and switches per characteristic variable to the smoothest of its
sector stencils where a troubled-cell indicator detects a discontinuity:

![The central stencil and the three sector stencils of one triangle, as Mallard builds them for fifth order](../images/guide/teno_stencils-light.svg#gh-light-mode-only)
![The central stencil and the three sector stencils of one triangle, as Mallard builds them for fifth order](../images/guide/teno_stencils-dark.svg#gh-dark-mode-only)

*Stencils of one triangle (black) for fifth-order TENO-E, read back from
Mallard's stencil cache.*

### TENO-E options

```toml
[numerics.face_reconstruction]
type = "TENO"
order = 5
bound_preserving = true   # for very strong shocks
```

*Used in:*
[`sedov_3d`](https://matthewbonanni.github.io/mallard/docs/examples/#sedov-3d),
[`sphere_mach3`](https://matthewbonanni.github.io/mallard/docs/examples/#sphere-mach3),
[`mallard`](https://matthewbonanni.github.io/mallard/docs/examples/#mallard),
[`mallard_logo`](https://matthewbonanni.github.io/mallard/docs/examples/#mallard-logo),
[`noh_axisymmetric`](https://matthewbonanni.github.io/mallard/docs/examples/#noh-axisymmetric)
and [more](https://matthewbonanni.github.io/mallard/docs/examples/).

| Key | Default | Meaning |
|---|---|---|
| `order` | 5 | 3 to 6 |
| `bound_preserving` | `false` | Keep density and pressure in the neighbors' range in troubled cells, and turn the [positivity limiter](#positivity-limiter) on: for very strong shocks, blasts and near vacuum (Noh, Sedov, Mach 8 flows) |
| `stencil_factor` | 2 | Large-stencil size over the number of coefficients; 1.5 is markedly less dissipative for fine smooth waves, less robust at shocks |
| `troubled_threshold`, `troubled_upper` | 1e-3, 1e-2 | Troubled-cell indicator: where stencil selection starts, and where its cutoff is most dissipative |
| `C_T` | adaptive | Fixed TENO cutoff instead of the adaptive one (1e-10 to 1e-6) |
| `characteristic` | `true` | Select stencils on characteristic variables |
| `small_stencil_size` | 10 (2D), 18 (3D) | Cells per sector stencil |
| `max_condition` | 1e8 | Conditioning bound of the least-squares systems |
| `cache_file` | none | Save the stencils and matrices, and reuse them on later runs of the same mesh and options |
| `cache_single_precision` | `false` | Store the cache in single precision (half the size) |
| `single_precision_tables` | `false` | 3D, single gas: keep the matrices in single precision on the device: ~40% less memory, 3–8% faster, results change at round-off |
| `troubled_capacity` | 0.125 (3D), 1 (2D) | Share of cells the troubled-cell passes handle at a time (memory) |
| `curved_mirrors`, `curved_wall_constraints`, `curved_wall_degree` | `false`, `true`, 3 | Stencils at [curved walls](meshes.md#curved-boundaries) |

Pitfalls:

- **Setup time.** TENO-E precomputes its stencils at the start: seconds per
  million cells on a GPU (3D), minutes on CPUs. Set `cache_file` for repeated
  runs of the same mesh; the cache is checked against the mesh and options and
  recomputed if they differ. Its size is several KB per cell (tens in 3D).
- **Memory.** 3D TENO5 needs about 40 KB per unstructured cell on the device
  (an A100-80GB holds about 2.1M); `single_precision_tables` stretches that to
  about 3.4M. Cells of one stencil shape share their tables, so a uniform box
  of hexahedra needs about 5.7 KB per cell at the setup's peak (about 13.7M on an
  A100-80GB; 12.2M hexahedra or tetrahedra of a general mesh).
- The **troubled-cell share** is in every progress row; output `TENO_SIGMA` to
  see where stencils are being selected.

### Viscous gradients

```toml
[numerics]
viscous_gradients = "reconstruction"   # default "least_squares"

[numerics.face_reconstruction]
type = "TENO"
order = 5
```

By default the viscous stress and heat flux take second-order least-squares
gradients, whatever the reconstruction, so viscous-dominated flows (boundary
layers, diffusion, decaying turbulence at low Reynolds numbers) stay second
order under TENO. With `viscous_gradients = "reconstruction"`, each face
between two cells TENO finds smooth takes the gradients of the two cells'
TENO polynomials at its quadrature points instead. That is order `order - 1`
for the face gradients: 3 for TENO4, 4 for TENO5, 5 for TENO6.
Their mean is damped by the jump of the two polynomials' values over the
distance of the cell centers, by a fixed 4/3: without it the viscous operator
has growing modes, and no other value is as accurate on every cell type
([theory](../theory/fluxes.md#polynomial-face-gradients)).

Walls and symmetry planes take polynomial gradients too:

- **Walls.** TENO's stencils near a wall hold mirror images of cells, whose
  velocity (and, at isothermal walls, temperature) is reflected oddly about
  the wall's value. That reflection is smooth only where the second normal
  derivatives vanish, so the polynomials of those cells give first-order
  gradients. For the viscous flux, every cell whose stencil mirrors cells
  across a wall takes a one-sided least-squares fit instead: its stencil's
  own cells, plus the wall velocity (and isothermal temperature) at the
  quadrature points of the walls it mirrored across. On the wall faces the
  fit's gradients, with the jump from its values to the wall's as on interior
  faces, give the shear stress and the heat flux; adiabatic and heat-flux
  walls keep their prescribed heat flux.
- **First cell layer.** On quadrilaterals and hexahedra, the first layer of
  cells at a wall sees one cell layer too few without the mirror images, so
  its fit of the density drops a degree. Velocity gradients and isothermal
  walls' temperature gradients keep their order; next to adiabatic and
  heat-flux walls the temperature gradients there lose one.
- **Corners.** Cells whose stencils mirror across walls of different
  conditions keep their TENO polynomial, and their wall faces least squares.
- **Symmetry planes** take the cell's polynomial, whose mirror images are
  exact for a symmetric flow, and keep the normal stress only.
- Inflow, outflow and transmissive faces keep least squares.
- **Modeled walls** (`wall_model`) keep the model's flux, and the model's
  exchange and edge points take the state of the polynomial of the cell
  holding them, exact to its degree, rather than the cell average plus its
  least-squares gradient ([theory](../theory/boundaries_sources.md#exchange-point)).
  Troubled cells keep the latter. A wall fit at a modeled wall is not used
  there: it asks for the no-slip state, which the outer flow over a modeled
  wall does not have.

Gas mixtures take the species' gradients from the same polynomials: TENO
reconstructs `W = [rho, u, p]` and the mass fractions with the same central
stencils, and at each face point the temperature `T = p / (rho R)` and the
mole fractions `X_k = Y_k W / W_k` follow from them with their gradients, so
the species diffusion, Soret and enthalpy fluxes and the heat flux converge at
the same order as the viscous stress. The transport coefficients stay the
means of the two cells'. Flamelet gases are rejected.

Walls of mixtures take wall fits too. The fits are of the density, the
velocity and `rho T = p / R`, rather than of the conservative variables,
with each stencil cell's `R` taken at that cell's composition. The velocity,
and the temperature at isothermal walls, take the wall's values at its
points. Adiabatic walls fit `T` itself with a zero normal derivative at the
wall, and so are the mass fractions, because no species diffuse into a
non-catalytic wall. The wall faces then take the fit's gradients, and
their viscosity and conductivity come from each point's temperature and
composition rather than from the cell's. Walls with a `wall_model` take no
fits in mixtures.

In axisymmetric runs the polynomials are fitted to the r-weighted cell
averages, the face fluxes are integrated with the weights `r w_q` of the
revolved faces, and the hoop term `u_r / r` of the stress comes from the
polynomial at each face point (its limit `du_r/dr` on the axis), so the
viscous fluxes converge at the same order as in planar runs, up to the axis.

| Key | Default | Meaning |
|---|---|---|
| `viscous_gradients` | `"least_squares"` | `reconstruction`: viscous and species diffusion face gradients from the TENO polynomials, and at walls from one-sided fits (TENO4 or higher, no flamelet gases); with `[les]` the models take the same gradients ([LES guide](les.md#gradients-of-the-reconstruction)) |

Two convergence studies on periodic boxes of every cell type
(`tools/docs/viscous_gradients.py`) compare the two paths against their design
orders. The momentum error of a decaying shear wave, an exact Navier-Stokes
solution, converges with `reconstruction` at least at the face gradients'
order, `order - 1`, and in practice at about `order` (4 for TENO4 and TENO5, 6
for TENO6); least squares gives second order, and stalls on hexahedra:

![Momentum error of a decaying shear wave against mesh size h on quadrilaterals, triangles, hexahedra, prisms and tetrahedra, least squares and reconstruction gradients with TENO4 to 6, with dotted lines at the design orders](../images/guide/viscous-gradients-shear-wave-light.svg#gh-light-mode-only)
![Momentum error of a decaying shear wave against mesh size h on quadrilaterals, triangles, hexahedra, prisms and tetrahedra, least squares and reconstruction gradients with TENO4 to 6, with dotted lines at the design orders](../images/guide/viscous-gradients-shear-wave-dark.svg#gh-dark-mode-only)

The viscous residual of a manufactured solution (velocity, temperature and
density all varying) at its exact cell averages divides the face gradients'
error by h: design order `order - 2` with `reconstruction` (higher on
symmetric meshes), 1 with least squares, which does not converge on
tetrahedra:

![Viscous residual error of a manufactured solution against mesh size h on quadrilaterals, triangles, hexahedra, prisms and tetrahedra, least squares and reconstruction gradients with TENO4 to 6, with dotted lines at the design orders](../images/guide/viscous-gradients-residual-light.svg#gh-light-mode-only)
![Viscous residual error of a manufactured solution against mesh size h on quadrilaterals, triangles, hexahedra, prisms and tetrahedra, least squares and reconstruction gradients with TENO4 to 6, with dotted lines at the design orders](../images/guide/viscous-gradients-residual-dark.svg#gh-dark-mode-only)

Finest-pair orders (design in parentheses), least squares with TENO5:

| Cells | Shear wave, `least_squares` | Shear wave, `reconstruction` TENO4 / 5 / 6 | Residual, `least_squares` | Residual, `reconstruction` TENO4 / 5 / 6 |
|---|---|---|---|---|
| quadrilaterals | 2.6 (2) | 4.0 / 3.9 / 5.9 (3 / 4 / 5) | 2.0 (1) | 4.0 / 3.9 / 5.9 (2 / 3 / 4) |
| triangles | 2.0 (2) | 4.1 / 3.9 / 6.1 | 1.0 (1) | 3.0 / 3.0 / 5.0 |
| hexahedra | -0.1 (2) | 3.9 / 3.9 / 5.9 | 1.9 (1) | 3.7 / 3.6 / 5.3 |
| prisms | 2.0 (2) | 4.1 / 3.9 / 5.9 | 1.0 (1) | 2.9 / 3.0 / 4.8 |
| tetrahedra | 2.0 (2) | 4.1 / 4.0 / 5.9 | 0.0 (1) | 2.0 / 3.0 / 4.1 |

On 32 × 32 × 2 triangles, TENO5's shear-wave error is 24 times smaller with
`reconstruction` than with least squares (1.9e-8 against 4.4e-7), and the gap
grows with resolution.

Derived fields, statistics and resolution diagnostics (vorticity, Q, strain
rate, dissipation, `SCALAR_DISSIPATION`, ...) take each smooth cell's
polynomial gradients at its centroid, wall cells' from the one-sided wall
fits, and mixtures' species gradients from the species polynomials; troubled
cells keep least squares. On a wall-bounded TENO5 flow (8 to 16 cells across
the channel) the vorticity error converges at fourth order in the wall cells
and the interior, against 1.5 to 2 with least squares.

Cost: TENO's smooth pass evaluates each smooth cell's polynomial gradients
at its face points while it holds the coefficients, and keeps those of u and
T for the stage, per face side, with their values (for the wall fits): 7.0 KB
per cell for TENO5 on hexahedra (9 points per face), 3.7 KB on tetrahedra (7),
0.9 KB on quadrilaterals. Gas mixtures also keep, per point, the density
and its gradient and each species' mole fraction and its normal derivative.
The halo sides of partition faces come from their owners with the face states
(mixtures reconstruct halo cells themselves).
A step of the 3D Taylor-Green vortex on an A100 (96^3 hexahedra, 48^3 x 6
tetrahedra) takes, against least squares:

| TENO | hexahedra | tetrahedra |
|---|---|---|
| 4 | 1.5 times | 1.6 times |
| 5 | 1.7 times | 1.3 times |
| 6 | 1.4 times | 1.3 times |

Pitfalls:

- **TENO4 or higher.** TENO3's quadratic polynomials give second-order face
  gradients, with a larger error than least squares, so Mallard rejects it.
- **Smaller viscous time steps.** The polynomial gradients make the viscous
  operator stiffer: in 1D its largest eigenvalue is up to 8.2/h² (5.5/h² for
  least-squares central stencils) against 4/h² for least squares, so the
  viscous part of the time-step limit is 2.05 times as strict with
  `reconstruction`. Viscous-dominated runs (fine near-wall cells, low Reynolds
  numbers) take up to half the time step; convection-dominated runs are
  unaffected.
- **Troubled cells.** Faces next to a cell where TENO selects stencils, or
  whose polynomial is negative in density or pressure at a face point, keep
  the least-squares gradients, as do the walls and boundaries listed above.
  Near shocks the flux is then second order, as before.
- **LES.** The SGS models take the same polynomial gradients, wall fits
  included ([LES guide](les.md#gradients-of-the-reconstruction)).
- **Rotational periodicity.** Faces on the periodic seam are interior faces:
  each side's polynomial and gradients turn into the other's frame, and wall
  fits take cells across the seam turned into the fitted cell's frame, so a
  sector gives the full annulus's solution.
- **Not yet available** for flamelet gases and curved meshes, where Mallard
  reports an error.
- **Probes.** Surface probes of the diffusive fluxes (`ENERGY_DIFFUSIVE_FLUX`,
  `SPECIES_DIFFUSIVE_FLUX_*`) report the polynomial fluxes the scheme applies,
  at the probe's state: writing them reconstructs that state once more.
  On walls with a wall fit, the viscous tractions, wall shear stresses and
  heat fluxes of probes (`TRACTION_VISCOUS`, `TAU_W`, `CF`, `Q_W`, `U_TAU`,
  `Y_PLUS`) and the viscous forces of `[[forces]]` are the scheme's
  polynomial wall flux too; other faces keep least squares.

## Riemann solvers

```toml
[numerics]
riemann_solver = "HLLC"   # default
```

*Used in:*
[`sod`](https://matthewbonanni.github.io/mallard/docs/examples/#sod),
[`shu_osher`](https://matthewbonanni.github.io/mallard/docs/examples/#shu-osher),
[`riemann_2d`](https://matthewbonanni.github.io/mallard/docs/examples/#riemann-2d),
[`riemann_2d_quads`](https://matthewbonanni.github.io/mallard/docs/examples/#riemann-2d-quads),
[`double_mach`](https://matthewbonanni.github.io/mallard/docs/examples/#double-mach)
and [more](https://matthewbonanni.github.io/mallard/docs/examples/).

| `riemann_solver` | Use |
|---|---|
| `HLLC` | Default: resolves contacts and shear layers; all-round choice |
| `HLL` | More dissipative at contacts and shear layers; with bound-preserving TENO for the Mach 3 sphere on tetrahedra |
| `Roe` | Low dissipation, with Harten's entropy fix |
| `Rusanov` | The most dissipative |
| `RHLL` | Rotated hybrid HLL-Roe: no carbuncle at strong shocks on blunt bodies and grid-aligned shocks (the double Mach reflection, Mach 8 flows, blunt-body detonations) |

All five work for gas mixtures. On a 1D problem with fifth-order TENO the
choice matters little (within 20% on Sod); in 2D it decides whether strong
shocks grow carbuncles: use `RHLL` there
([stationary shocks](../numerics/overview.md#stationary-shocks-on-cell-faces)).

## Time integration and other options

```toml
[numerics]
time_integrator = "RK4"
```

*Used in:*
[`couette_dispersion`](https://matthewbonanni.github.io/mallard/docs/examples/#couette-dispersion),
[`cbc_les`](https://matthewbonanni.github.io/mallard/docs/examples/#cbc-les).

| `[numerics]` key | Default | Meaning |
|---|---|---|
| `time_integrator` | `"SSPRK3"` | `FE` (forward Euler), `SSPRK3`, `RK4`, `SSPRK54`, `CK45` or `RDPK3Sp35` (below) |
| `low_mach_cutoff` | 0.1 | Low-Mach correction: the upwind dissipation scales with the flow speed down to this Mach number; 1 disables it |
| `convective_flux` | `"riemann"` | `hybrid`: central kinetic-energy-preserving flux with the Riemann solver at shocks ([LES](les.md#low-dissipation-flux-and-the-budget)) |
| `double_flux` | `false` | Gas mixtures: no pressure oscillations at contacts between different gases ([Thermochemistry](thermochemistry.md#contacts-between-different-gases)) |
| `positivity_limiter` | `bound_preserving` | Keep density and pressure positive in every cell ([below](#positivity-limiter)) |
| `check_nan` | `false` | Stop as soon as the solution is not finite |

The low-Mach correction matters below about Mach 0.3: without it, upwind
dissipation at M = 0.1 removes a third of the resolved enstrophy of an
under-resolved Taylor–Green vortex. Leave it on except for comparisons.

### Choosing an integrator

| Integrator | Order, stages | Registers | Safe `cfl` (smooth) | Cost per unit time vs SSPRK3 (A100, TENO5) |
|---|---|---|---|---|
| `SSPRK3` | 3, 3 | 3 | 1.2 | 1 |
| `RK4` | 4, 4 | 6 | 1.35 | 1.20 |
| `SSPRK54` | 4, 5 (SSP) | 4 | 2.2 | 0.78 |
| `CK45` | 4, 5 (2N) | 3 | 2.2 | 0.89 |
| `RDPK3Sp35` | 3, 5 (embedded 2) | 5 | 2.2 | 0.84 |

- **`SSPRK54`**, the `les` preset's, is the cheapest per unit time for smooth flow and keeps SSP
  (monotone forward-Euler steps stay monotone up to `cfl` 1.5 times
  forward Euler's), with a time error about 45 times smaller than SSPRK3's at
  the same step. With shocks, `cfl` 1.5 to 1.8 matches SSPRK3 at 1.0 in accuracy
  (Shu–Osher, the double Mach reflection and the 2D Riemann problem with TENO5),
  for 7% fewer right-hand-side evaluations at 1.8. The `high_order` preset
  keeps SSPRK3: the saving is small, and an input that sets `cfl = 1.0`
  would take 5/3 as many evaluations with SSPRK54.
- **`CK45`** needs the least memory of the fourth-order methods.
- **`RDPK3Sp35`** with `[numerics.error_control]` chooses the step itself:

```toml
[numerics]
time_integrator = "RDPK3Sp35"

[numerics.error_control]
tolerance = 1e-4   # absolute and relative; [run] cfl only sizes the first step
```

Pitfalls: error control is not available with `[chemistry]` or `double_flux`;
its steps follow the time error, not the stability limit, so a loose
tolerance can still take steps above the `cfl` you would choose by hand (the
controller rejects them once the error grows). Measured limits and costs:
[time integrators](../numerics/overview.md#time-integrators).

## Positivity limiter

```toml
[run]
cfl = 0.5   # at most 0.5

[numerics]
positivity_limiter = true
time_integrator = "SSPRK3"   # or SSPRK54, FE
```

Admissible face states do not make the update admissible: a flux can draw
more mass or internal energy from a cell than the cell holds. That happens
in near vacuum, at the strong rarefactions of fast jets and blasts, and
with Roe's flux, which is not positivity preserving even at first order.
With `positivity_limiter = true`, every face flux is blended toward the
local Lax-Friedrichs flux of the cell averages, just enough to keep density
and pressure positive in both cells after a forward-Euler step
([Hu, Adams & Shu 2013](../references.md#hu-adams-shu-2013);
[theory](../theory/finite_volume.md#reconstruction)). SSP Runge-Kutta
stages are convex combinations of such steps, so density and pressure stay
positive in every stage. A face flux that is not finite is replaced by the
Lax-Friedrichs one.

- **Any scheme.** It works with every reconstruction (`FO`, `MUSCL`, `TENO`
  of any order), every Riemann solver, the low-Mach correction and the
  hybrid flux (it limits the blended flux), on any mesh, with periodicity,
  MPI and step graphs.
- **No accuracy loss on smooth flow.** Faces that need no limiting keep
  their flux bit for bit: on smooth flows the results are identical with
  and without it, so the scheme keeps its order of accuracy.
- **Its time step.** The guarantee holds for `cfl` at most 0.5 (Mallard's
  convention; the first-order bound) with `FE`, `SSPRK3` or `SSPRK54`, at
  the start of each step. An explicit `positivity_limiter = true` with a
  larger `cfl`, a fixed `dt` or another integrator is an input error. TENO's
  `bound_preserving = true` turns the limiter on by default, and there the
  check warns instead (`W-POSITIVITY-CFL`), so existing inputs run
  unchanged.
- **Default.** Off, except with TENO's `bound_preserving = true` in planar
  single-gas runs. Runs that leave it unset give the same results as
  before. Set `positivity_limiter = false` to keep TENO's bounds on its face
  values without the flux limiter.
- **Not yet.** Gas mixtures
  ([#1672](https://github.com/MatthewBonanni/mallard/issues/1672)) and
  axisymmetric runs ([#1673](https://github.com/MatthewBonanni/mallard/issues/1673)),
  where `true` is an input error.

On Einfeldt's double rarefaction (`u = -+3.1`, a near vacuum with
`rho = 1.5e-4` and `p = 1.8e-6` at its center; 100 cells, `cfl = 0.5`),
Roe's flux diverges within 25 steps with `FO`, `MUSCL` and TENO5. With the
limiter, all three stay positive, with L1 density errors of 0.024, 0.0061
and 0.0071 against HLLC's 0.025, 0.0087 and 0.0076. The limiter costs one
pass over the cells and one over the faces per stage, about two
Lax-Friedrichs fluxes per face. On 80,000 triangles (2 CPU threads) that is
26% of a `MUSCL` step and 4% of a TENO5 step.

## See also

- [Input reference: `[numerics]`](../input.md#numerics), [`[numerics.face_reconstruction]`](../input.md#numericsface_reconstruction)
- [Theory manual](../theory/index.md), [Numerical studies](../numerics/overview.md) and [TENO-E details](../numerics/teno_e.md)
- [Verification: order of accuracy](https://matthewbonanni.github.io/mallard/validation/#accuracy), [shocks](https://matthewbonanni.github.io/mallard/validation/#shocks)
