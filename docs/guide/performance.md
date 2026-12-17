# Performance

Throughput of Mallard on the 2D Riemann problem (configuration 3, the [`riemann_2d_quads`](https://matthewbonanni.github.io/mallard/docs/examples/) example) on 1000 × 1000 quadrilaterals (the example's input with `Nx = Ny = 1000`, `n_steps = 300` in place of `t_stop`, and no `[[write_data]]`): Euler equations, HLLC flux, SSPRK3, double precision. The time per step and cell is the solver's own report over its last 100 steps (best of two runs on the CPU); it excludes setup (mesh, TENO stencil precomputation) and counts one SSPRK3 step, which evaluates the right-hand side three times.

| Reconstruction | CPU, 6 threads: ns per step and cell (0.3.0) | A100: ns per step and cell (0.4.0) | A100: million cell-steps per second | A100 / CPU |
|---|---:|---:|---:|---:|
| MUSCL (Venkatakrishnan) | 91 | 4.3 | 230 | 21× |
| TENO-E, order 3 | 125 | 7.2 | 139 | 17× |
| TENO-E, order 5 | 593 | 19.4 | 51 | 31× |

CPU: 6 of the 14 cores of an Apple M4 Pro, Kokkos `Threads` backend. GPU: one NVIDIA A100, Kokkos CUDA backend (`Kokkos_ARCH_AMPERE80`) with a serial host backend, which slows the setup but not the time steps. Both are Release builds; the GPU runs use Mallard 0.4.0, the CPU runs Mallard 0.3.0 (the CPU was too heavily shared to repeat them for 0.4.0). The machines were shared with other work, the CPU heavily (repeated CPU runs varied by up to 15%), so these numbers are indicative, not best case. On the same A100, TENO-E 5 took 21.7 ns per step and cell with Mallard 0.2.0 and 20.1 with 0.3.0 (MUSCL 4.3 and TENO-E 3 7.3 with 0.3.0); the CPU runs with 0.2.0, on a less loaded machine, 553.

At these rates the A100 advances the million-cell TENO-E 5 case by one time step in about 19 ms.

Fifth-order TENO-E costs 4.7 times as much per step as third order on the CPU and 2.7 times on the A100; its central stencil has 28 neighbors of each cell, against 10 for third order.

## Structured fast path {#structured-fast-path}

Mallard is an unstructured solver with an automatic structured fast path. Where a mesh is structured, it finds the blocks, numbers their cells along the blocks' axes, lets the cells of each stencil shape share one set of TENO tables, and has TENO and MUSCL read the stencils of block cells by index arithmetic; walls, transitions and irregular cells keep the unstructured path. There is no input key, and results stay bitwise independent of the cell numbering, partition and rank count.

**When it engages.** With the default `[mesh] cell_order = "auto"`, each rank finds the structured blocks among its owned cells from their nodes alone: boxes of quadrilaterals or hexahedra that meet face to face, at least 2n + 1 cells long along each axis when the reconstruction reads n vertex layers (two for TENO5). Detection uses the connectivity only, not the cells' shape, so it covers uniform, stretched, graded and warped blocks alike: generated `cartesian` boxes and the hexahedral bulk of mesh files, whatever their numbering or the cells' node order. Every block cell gets the block numbering and, where its stencil lies in the block, index-based stencil reads. TENO shares its tables wherever cells have the same stencil shape: lattices, and uniformly stretched or extruded directions, where a stretched channel has one shape per plane of cells.

**Memory and speed.** TENO tables per hexahedron of a uniform periodic box and the most cells per A100-80GB (`mallard check --memory a100-80 --steps 1` on an A100, 16³ cells, Euler). In 0.11.0 the setup's peak sets the limit: 5.70 kB per cell at TENO5.

| Order | 0.10.0: tables | cells per GPU | 0.11.0: tables | cells per GPU |
|---|---:|---:|---:|---:|
| TENO3 | 10.3 kB | 5.64M | 630 B | 22.5M |
| TENO4 | 18.1 kB | 3.58M | 845 B | 20.7M |
| TENO5 | 32.0 kB | 2.08M | 1.05 kB | 13.7M |
| TENO6 | 65.1 kB | 1.10M | 1.50 kB | 12.3M |

The smooth pass also reads fewer distinct rows: on one A100, the 96³ Taylor-Green vortex of `teno5_3d` runs at 8.20M cells per second against 8.08M with a row per cell at order 5, and 3.83M against 3.60M at order 6. The TENO block kernel ([#1034](https://github.com/MatthewBonanni/mallard/pull/1034)) then reads each block cell's central stencil as the cell plus its block shape's offsets, bitwise as the unstructured path does: on the same A100, the 96³ TENO5 Taylor-Green vortex runs 2.3% faster with symmetry walls (88% of the cells on the block path) and 4.4% faster when periodic (100%). The fast path is mostly a memory saving; its speedup is a few percent. Details: [design notes](../design/performance.md#14-teno-table-memory-431) and [structured blocks](../design/structured_blocks.md).

**Checking it.** The log's Mesh section reports the blocks in its cell order, e.g. `structured blocks first (1 block, 100.0% of the cells)`, and its Numerics section the share of cells on TENO's block path, e.g. `Structured blocks  88.0% of the cells on the block path, 1 block shape`. `mallard check --memory` gives the tables per cell.

**Limits.** Triangles, tetrahedra, prisms, pyramids and hexahedra that do not form a box stay on the unstructured path, as do blocks shorter than 2n + 1 cells and, with several ranks, cells near the partition. Block cells whose TENO stencil holds a mirror image (next to straight walls and symmetry planes) stay off the block path. A block continues across a periodic boundary where a rank owns the cells on both sides, but not across an O-grid's seam; a periodic box that is one block on its rank keeps the cells along its seams on the block path, their offsets wrapping. `cell_order = "hilbert"` or `"input"` numbers no blocks. MUSCL shares its table rows only on lattices (8 or more cells per row), and takes the block path only for cells with a neighbor across every face. Detection adds about 1 s per million cells to the mesh setup.

### Cell numbering {#cell-numbering}

Each rank (and a serial run) can number its cells along a Hilbert curve through their centroids, its owned cells and each layer of halo cells separately, so that memory locality does not depend on how a mesh file numbers its cells. The default, `[mesh] cell_order = "auto"`, counts the cache lines that blocks of consecutive cells read over the cells the reconstruction reads around each (one vertex layer; two for TENO5), in the input order and along the curve, and takes the curve when it reads a tenth fewer. It then numbers the cells of each structured block first, along its axes, blocks meeting across periodic boundaries too ([structured fast path](#structured-fast-path); a generated `cartesian` box is one block in its own numbering). The Mesh section of the log says which order it took, both counts, and the blocks' share of the cells. `hilbert` or `input` force either. Results and output files are bitwise the same with either numbering.

![Structured blocks of a 2D mesh periodic in x: a block of 12 x 8 quadrilaterals that continues across the periodic boundary, numbered first along x; a block of 4 x 8 numbered along y; the triangles and a short column of quadrilaterals numbered after them](../images/guide/structured_blocks-light.svg#gh-light-mode-only)
![Structured blocks of a 2D mesh periodic in x: a block of 12 x 8 quadrilaterals that continues across the periodic boundary, numbered first along x; a block of 4 x 8 numbered along y; the triangles and a short column of quadrilaterals numbered after them](../images/guide/structured_blocks-dark.svg#gh-dark-mode-only)

The blocks of a mesh of quadrilaterals and triangles, periodic in x, with MUSCL (one vertex layer, so blocks are at least 3 cells long). The quadrilaterals on either side of the periodic boundary make one block of 12 × 8 cells, numbered from cell 0 along x and across the boundary; a block numbered column by column in the mesh file keeps i along y. The triangles and the column of two quadrilaterals beside the second block, too short to be a block, come after the blocks. A block's i axis is the one along which its lowest cell has its nearest neighbor in the mesh file's numbering.

The performance set on one A100, cells per second, best of six runs over two interleaved rounds, before 0.10.0 and with `auto`:

| Case | before | `auto` | order taken | cache lines per cell, input / curve |
|---|---:|---:|---|---|
| `sphere_3d`: 180k Gmsh tetrahedra and prisms, MUSCL | 19.1M | 24.4M (+28%) | Hilbert | 5.72 / 0.514 |
| `teno5_3d`: 96³ hexahedra, TENO5 | 5.56M | 5.97M (+7%) | Hilbert | 0.771 / 0.525 |
| `probes_3d`: TENO5 with probes | 3.81M | 4.01M (+5%) | Hilbert | 0.771 / 0.525 |
| `teno5_2d`: 1024² quadrilaterals, TENO5 | 51.7M | 53.5M (+3%) | Hilbert | 0.332 / 0.139 |
| `muscl_2d`: 1024² quadrilaterals, MUSCL | 271M | 278M (+3%) | Hilbert | 0.199 / 0.139 |
| `air_3d`: 96 × 48 × 48 hexahedra, MUSCL, LES | 52.3M | 52.5M | input | 0.263 / 0.379 |
| `flame_3d`: `air_3d` with premixed propane–air | 6.45M | 6.44M | input | 0.263 / 0.379 |

The count and the curve add to setup: 0.7 s for `muscl_2d`, 2-3 s for `teno5_3d` (two layers). Forcing either order, milliseconds per step on one A100 (four in parentheses):

| Case | x-first (generated) | Hilbert | random file numbering, before 0.10.0 |
|---|---:|---:|---:|
| 2D TENO5, 1M quadrilaterals | 19.9 (6.39) | 19.3 (6.19) | 52.8 (10.7) |
| 2D MUSCL, 1M quadrilaterals | 3.61 (1.44) | 3.57 (1.39) | 20.7 (2.90) |
| 3D TENO5, 96³ hexahedra | 150 (40.9) | 143 (39.6) | 294 (72.2) |
| 3D MUSCL, 1M tetrahedra | 33.0 (10.4) | 36.8 (11.3) | 198 (32.3) |

On generated boxes, already numbered x first, the curve is within a few percent either way: faster where the reconstruction reads several layers (TENO) or in 2D, and up to 11% slower for one-layer reconstructions in 3D, where `auto` keeps the x-first order of `air_3d` and `flame_3d`. Details: [design notes](../design/performance.md#cell-numbering).

### Block path {#block-path}

The cells of the structured blocks ([cell numbering](#cell-numbering)) can take the block path: the reconstruction reads a cell's stencil as the cell's index plus offsets its block shape shares with the cells around it, instead of reading the stencil's members one by one. Near a wall or a symmetry boundary the shape also holds the mirror images: each image's cell and mirror face are found by offsets too, so the cells along the walls share shapes, one per distance from the wall. The quadrilaterals or hexahedra outside the blocks, along partition cuts (whichever axes they cut, edges and corners included) and beside blocks, take the block path through their positions in the lattice of their connected cells, halo cells included: one indirect read per stencil member. Only a stencil that reaches across a rotational periodic boundary keeps the unstructured path. TENO also shares its central least-squares tables: the cells of one stencil shape read the table of the shape's cell with the lowest global id, whatever the partition. The log gives the totals: the blocks and their share of the cells in the Mesh section's cell order, the share on the block path under Structured blocks, and TENO shared tables, the pseudo-inverse entries stored, as a percentage of one table per cell.

Three output fields show which cells these are, for `[[write_data]]` and `mallard check --mesh-fields` ([mesh and stencil fields](output.md#mesh-and-stencil-fields)):

| Field | Meaning |
|---|---|
| `STRUCTURED_BLOCK` | The cell's structured block, named by the lowest global id of its cells; -1 outside the blocks |
| `BLOCK_PATH` | 1 where the reconstruction reads the cell's stencil by index |
| `TENO_TABLE_GROUP` | TENO: the global id of the cell whose shared central table the cell reads; -1 with other reconstructions |

`TENO_TABLE_GROUP` does not depend on the partition. The blocks do: each rank finds its blocks among its owned cells beyond the reconstruction's reach of its partition faces, so a block cut by a partition reads as two, and its cells along the cut read -1 in `STRUCTURED_BLOCK`. They stay on the block path through the lattice.

```toml
[[write_data]]
prefix = "solut/fast_path"
fields = ["STRUCTURED_BLOCK", "BLOCK_PATH", "TENO_TABLE_GROUP"]
```

![The structured fast path of a 2D mesh of quadrilateral patches and triangles, from STRUCTURED_BLOCK, BLOCK_PATH and TENO_TABLE_GROUP: two blocks, all their cells on the block path, mirror images along the walls included, and the cells that read each shared TENO table](../images/guide/structured_fast_path-light.svg#gh-light-mode-only)
![The structured fast path of a 2D mesh of quadrilateral patches and triangles, from STRUCTURED_BLOCK, BLOCK_PATH and TENO_TABLE_GROUP: two blocks, all their cells on the block path, mirror images along the walls included, and the cells that read each shared TENO table](../images/guide/structured_fast_path-dark.svg#gh-dark-mode-only)

`mallard check --mesh-fields` of fifth-order TENO on a mesh of 636 cells with symmetry boundaries all around: a patch of 10 × 14 quadrilaterals at the left, one of 12 × 7 at the lower right, a strip of 12 × 3 above it, and triangles elsewhere. Top: `STRUCTURED_BLOCK` and `BLOCK_PATH`. The two large patches are blocks (named by their lowest cells, 0 and 30), 35.2% of the cells; the strip, three cells tall where fifth order needs five, is not a block, and its cells' stencils reach the triangles, so it keeps the unstructured path. Every block cell takes the block path, those within two vertex layers of a wall with the mirror images of their central stencils: 35.2% of the cells. Bottom: `TENO_TABLE_GROUP`. Cells of one color read one central table, that of the circled cell (the lowest global id of the shape); the seven largest tables are colored. The interiors of both blocks, and the wall cells whose mirrored stencils have the same shape, read one table; the triangles in the middle read four, one per orientation. The check's log agrees: cell order with `structured blocks first (2 blocks, 35.2% of the cells)`, `Structured blocks: 35.2% of the cells on the block path, 134 block shapes` and `TENO shared tables 20.5%`, 129 tables for 636 cells.

## Choosing a scheme for an accuracy target {#accuracy-target}

What a given error costs with each scheme, measured on the isentropic vortex
(2D squares and irregular triangles, 3D hexahedra and tetrahedra) and on the
Shu-Osher problem, on 2 CPU threads and on one A100 (v0.10.0-217; Shu-Osher
v0.10.0-48):

![Error of the isentropic vortex on 2D squares against cells and wall time on 2 CPU threads and on an A100](../images/guide/work_precision_vortex_2d_quad-light.svg#gh-light-mode-only)
![Error of the isentropic vortex on 2D squares against cells and wall time on 2 CPU threads and on an A100](../images/guide/work_precision_vortex_2d_quad-dark.svg#gh-dark-mode-only)

| Target ($L_2$ error of $\rho$, smooth flow) | Cheapest on CPUs (2D and 3D) | Cheapest on a GPU (2D) |
|---|---|---|
| 10<sup>-3</sup> (coarse) | TENO-E 4; MUSCL takes 1.7 to 2.8× as long | MUSCL; every scheme within 1.3× |
| 10<sup>-4</sup> to 10<sup>-5</sup> | TENO-E 4 (TENO-E 6 at 10<sup>-5</sup> on triangles and hexahedra); MUSCL takes 9 to 55× as long or never gets there | TENO-E 4 (TENO-E 6 as fast at 10<sup>-5</sup> on squares); MUSCL takes 1.4 to 82× as long |
| 10<sup>-6</sup> and below | TENO-E 6 (TENO-E 4: 1.2× on squares, 2.4× on triangles) | TENO-E 6 (TENO-E 4: 1.1× on squares, 1.3× on triangles) |
| Flow with shocks | TENO-E 4 down to an $L_1$ error of 10<sup>-2</sup> (half MUSCL's time); below it every scheme within 2.2× | not measured yet ([#1171](https://github.com/MatthewBonanni/mallard/issues/1171)) |

- **TENO-E 4** is the cheapest scheme over most of the range, on every cell
  type. **TENO-E 5**, the order of the `high_order` preset, costs 1.0 to 2.3
  times as much on CPUs (3.5 to 4.1 times on tetrahedra) and 1.05 to 1.2 times
  on a GPU (1.6 to 2.8 times on tetrahedra); it is the preset for robustness
  ([why high order](numerics.md#why-high-order)). For smooth flow on meshes
  without pyramids, `order = 4` under `[numerics.face_reconstruction]` is the
  cheaper choice.
- **On a GPU** a small 2D run takes 0.3 to 0.4 s whatever the scheme, so at
  coarse targets the scheme hardly matters; TENO-E 4 reaches 10<sup>-6</sup>
  on squares in 0.68 s, 18 times faster than 2 CPU threads. 11 to 61% of a
  2D TENO-E run's time there is its setup, which runs on the host. In 3D the
  setup dominates too: 78% of a TENO-E 3 run on 221,184 hexahedra.
- **Below about 10<sup>-7</sup>** SSPRK3 at `cfl = 1.0` limits TENO-E 5 and 6
  toward third order: lower `cfl` for smaller errors.

Design notes: [work-precision study](../design/work_precision.md) (every case,
platform and order, and the method).

## 3D TENO-E: setup and memory {#teno-3d}

**Setup on the GPU** ([#247](https://github.com/MatthewBonanni/mallard/pull/247)). The 3D TENO-E setup — stencil search, moments, least-squares pseudo-inverses, Lebesgue bounds, smoothness indicators — runs one cell per team on the GPU. Its tables are bitwise identical to the host's. That makes starts without a stencil cache, restarts on another rank count and re-setup after repartitioning cheap. Fifth order on one A100 (host: 16 threads of an AMD EPYC 7763):

| Setup, TENO5 | 100³ hexahedra (1.0M) | 55³ × 6 tetrahedra (998k) |
|---|---:|---:|
| host (before 0.8.0) | 43.5 s | 123.2 s |
| GPU (0.8.0) | 4.56 s (9.5×) | 20.0 s (6.2×) |

On tetrahedra the least-squares fits are latency-bound under the bitwise constraint, hence the smaller speedup; the 2D setup still runs on the host.

**Device memory** ([#265](https://github.com/MatthewBonanni/mallard/pull/265)). Cells keep their central moments instead of their smoothness-indicator matrices, the troubled-cell passes work in bounded rounds, and the setup's peak is no higher than the steady state. Results are bitwise unchanged. Bytes per cell on an A100-80GB, everything included:

| | before 0.8.0 (setup peak / steady) | 0.8.0 | 0.8.0, `single_precision_tables` |
|---|---:|---:|---:|
| TENO5, hexahedra | 47.3 / 47.3 KB | 39.8 KB | 25.0 KB |
| TENO5, tetrahedra | 58.7 / 58.7 KB | 51.2 KB | 30.6 KB |
| TENO6, hexahedra | 129.6 / 99.6 KB | 77.9 KB | 46.5 KB |

- **Capacity:** one A100-80GB now holds about 2.1M hexahedra or 1.65M tetrahedra at TENO5 (before: about 1.8M / 1.45M), and 3.4M / 2.75M with `single_precision_tables`. A 125³ Taylor–Green vortex that ran out of memory now runs.
- **Since 0.11.0** ([#978](https://github.com/MatthewBonanni/mallard/issues/978)): the troubled-cell passes take an eighth of the cells per round (`troubled_capacity`, was half); results are bitwise unchanged. At TENO5 that is 1,320 bytes less per cell (7.6 → 6.0 KB per hexahedron for a perfect gas, everything included: 21% more cells per A100-80GB) at a cost within the run-to-run spread ([measurements](../design/performance.md#19-troubled-scratch-for-a-quarter-of-the-cells-978)).
- **Setup's peak** ([#552](https://github.com/MatthewBonanni/mallard/issues/552)): the stages and face buffers are allocated after the setup frees the mesh's node lists on the GPU, so the setup's peak no longer exceeds the steady state, which now sets the limit: 2.6% more hexahedra per A100-80GB at TENO5, 3.8% at TENO3, 1.2% more tetrahedra, 3.5% for the MUSCL flame of `flame_3d` and 4.5% in 2D (`mallard check --memory a100-80`; [measurements](../design/performance.md#stages-and-face-buffers-after-the-node-lists-552)). Results are bitwise unchanged.
- **`single_precision_tables`** (opt-in, 3D, single gas) stores the pseudo-inverses in single precision and is another 3–8% faster. It changes results at single-precision round-off: below 10<sup>−7</sup> of each field's range on the Taylor–Green vortex, but up to 6.9 × 10<sup>−3</sup> in shock cells of a blast wave.

**Shared face quadrature weights** ([#965](https://github.com/MatthewBonanni/mallard/issues/965)). The 3D quadrature weights of the faces (and in 2D those of curved faces and of axisymmetric runs) are stored once per distinct row, bitwise, with a row index per face: the faces of a box have a few rows per direction (1,826 for the 798,720 faces of a 64³ box) and triangles one. Results are bitwise unchanged. `mallard check`, 64³ hexahedra, Navier–Stokes:

| mesh and geometry per cell | before | after |
|---|---:|---:|
| TENO5 | 2.01 kB | 1.80 kB |
| TENO3 | 1.52 kB | 1.44 kB |

## Chemistry {#chemistry}

Mallard runs the stiff chemistry of reacting flows on GPUs with one thread per cell for small mechanisms. Larger ones use one warp per cell, or a team of up to 16 warps for the few cells that need many sub-steps, and a sparse LU factorization from 30 species up. The benchmark (`benchmarks/chemistry/` in the repository) advances states sampled along a constant-volume ignition (fresh, igniting and burnt gas, replicated over many cells) by one splitting step, as the solver does in every cell. Cells per second, the best of several calls after a warm-up, in double precision:

| Mechanism | Species | A100: dt = 10<sup>−8</sup> s | A100: dt = 10<sup>−6</sup> s | CPU, 16 cores: dt = 10<sup>−8</sup> s (0.5.0) | CPU, 16 cores: dt = 10<sup>−6</sup> s (0.5.0) |
|---|---:|---:|---:|---:|---:|
| H<sub>2</sub>/O<sub>2</sub> (`h2o2`) | 10 | 9.7M | 5.4M | 952k | 438k |
| GRI-Mech 3.0 | 53 | 535k | 541k | 79.7k | 77.5k |
| n-dodecane (Wang et al. 2014) | 100 | 307k | 60.2k | 60.7k | 24.7k |
| n-hexane (NUIG) | 1268 | 6.28k | 1.28k | 2.93k | 877 |

- **A100 columns:** the 0.8.0 development code. h2o2 is from [#264](https://github.com/MatthewBonanni/mallard/pull/264), whose thread-per-cell work memory on the stack took it from 6.5 to 9.7M cells/s at 10<sup>−8</sup> s. The others are from [#246](https://github.com/MatthewBonanni/mallard/pull/246), whose staged sparse LU took n-hexane at 10<sup>−6</sup> s from 576 to 1278 cells/s and n-dodecane from 48.0k to 60.2k.
- **CPU columns:** Mallard 0.5.0, on 16 cores of an AMD EPYC 7763 with OpenMP and one thread per cell, on a shared node with about 10% run-to-run variation.
- **Time-step sizes:** steps of 10<sup>−8</sup> s are typical of detonations, where every cell takes one sub-step. At 10<sup>−6</sup> s, typical of flames, the igniting cells of the large mechanisms take up to about 100 sub-steps and set the time.

### Reacting mixtures in the flow solver {#mixtures}

The performance case `flame_3d` is a propane–air flame with the two-step mechanism: 221,000 hexahedra, mixture-averaged transport, the Sigma model and TFLES, 72% of the cells reacting. Since [#257](https://github.com/MatthewBonanni/mallard/pull/257) and [#264](https://github.com/MatthewBonanni/mallard/pull/264), stencil kernels loop over the stencil once with the variables innermost, and the chemistry keeps its work memory on the thread's stack; results are bitwise unchanged. Time per step on one A100:

| `flame_3d`, ms per step | before | 0.8.0 | 0.8.0, `chemistry.C_reg = 1e-10` |
|---|---:|---:|---:|
| step | 64.9 | 32.7 | 24.6 |
| chemistry | 27.6 | 18.5 | 10.4 |
| mixture stencil kernels | 30.2 | 6.5 | 6.5 |
| the rest | 7.1 | 7.0 | 7.0 |
| cost per cell and step over the same flow of air | 15.5× | 7.8× | 5.9× |

The opt-in `C_reg = 1e-10` cheapens trace fuel burning out in hot gas. After 100 steps the temperature is within 0.54 K and the integrated heat release within 0.08% of the default.

Device memory: the reconstruction's work memory and the transport properties of a mixture share one allocation, since a step never needs both at once ([#552](https://github.com/MatthewBonanni/mallard/issues/552)). An A100-80GB holds 4% more cells of the two-step flame at TENO5, 9% with MUSCL and 18% with GRI-Mech 3.0; `mallard check --memory` counts it under faces and gradients.

The vertex gradient (viscous fluxes, the hybrid flux's sensor, MUSCL on tetrahedra, LES, mixture transport) keeps each cell's least-squares fit and recomputes the weights of the cell's vertex neighbors in its kernels, instead of storing a weight for every neighbor, wherever that takes less memory; results are bitwise unchanged ([#552](https://github.com/MatthewBonanni/mallard/issues/552)). In 3D it saves 400 bytes per hexahedron and about 1.4 kB per tetrahedron: an A100-80GB holds 8% more cells of a viscous TENO5 case on hexahedra, 38% more on tetrahedra, 24% more of the propane flame with MUSCL, and 2-4% more in 2D ([measurements](../design/performance.md#vertex-gradient-weights-from-each-cells-fit-552)).

### Chemistry load balancing {#chemistry-load-balancing}

`[chemistry] load_balance = true` ([#255](https://github.com/MatthewBonanni/mallard/pull/255)) moves the integration of cells from ranks with more chemistry work than the mean to ranks with less, in every call; results stay bitwise the same. Time per step on A100s, with the share of the step spent waiting for the slowest rank's chemistry:

| Case | Cells | GPUs | Without | With | Speedup |
|---|---:|---:|---:|---:|---:|
| `detonation_2d` | 1.2M | 4 | 86.3 ms (35.9%) | 69.4 ms (6.0%) | 1.24 |
| | | 8 | 56.5 ms (51.6%) | 35.1 ms (8.0%) | 1.61 |
| `flame_turbulence` DNS | 3.67M | 4 | 384 ms (17.8%) | 349 ms (3.5%) | 1.10 |
| | | 8 | 191 ms (18.7%) | 165 ms (0.3%) | 1.16 |
| `detonation_3d` | 19.2M | 4 | 1.27 s (8.2%) | 1.22 s (1.1%) | 1.04 |
| | | 8 | 631 ms (7.1%) | 596 ms (0.4%) | 1.06 |

The [performance dashboard](https://matthewbonanni.github.io/mallard/docs/dashboard/) follows the GPU benchmarks from merge to merge, with their baselines.

## Multi-GPU scaling {#multi-gpu-scaling}

The [performance dashboard](https://matthewbonanni.github.io/mallard/docs/dashboard/#scaling) plots the efficiencies below.

### 3D Taylor–Green vortex, Mallard 0.11.0 {#scaling-3d-taylor-green}

The viscous Taylor–Green vortex at Re = 1600 with fifth-order TENO-E, HLLC and SSPRK3, on hexahedra, from `examples/taylor_green_3d/scaling.toml`. The hardware is NVIDIA A100-SXM4-80GB GPUs, 8 per node, with NVLink within a node and HDR InfiniBand with GPUDirect RDMA between nodes. There is one rank per GPU (12 OpenMP host threads each), NCCL halo exchanges, multi-jagged partitions and the step's CUDA graph, all defaults. Each point is the median time per step from step 60 to 160 over its runs, setup excluded. Efficiency is T<sub>1</sub>/(n T<sub>n</sub>) for strong scaling and T<sub>1</sub>/T<sub>n</sub> for weak scaling.

![Strong scaling of a 128³ box and weak scaling at 64³ hexahedra per GPU of the Taylor-Green vortex on A100s](../images/guide/scaling-taylor-green-3d-light.svg#gh-light-mode-only)
![Strong scaling of a 128³ box and weak scaling at 64³ hexahedra per GPU of the Taylor-Green vortex on A100s](../images/guide/scaling-taylor-green-3d-dark.svg#gh-dark-mode-only)

**Strong scaling**, 128³ hexahedra (2,097,152 cells), main a7a5432e4:

| GPUs | cells per GPU | time per step | efficiency |
|---:|---:|---:|---:|
| 1 | 2,097,152 | 244.9 ms | |
| 2 | 1,048,576 | 119.6 ms | 102% |
| 4 | 524,288 | 60.9 ms | 100.5% |
| 8 | 262,144 | 32.0 ms | 95.7% |

**Weak scaling**, 64³ hexahedra per GPU (Nx = 64 n), main b3c2c91f7, the median over six runs on one node and four on two nodes:

| GPUs | mesh | one node | efficiency | two nodes | efficiency |
|---:|---|---:|---:|---:|---:|
| 1 | 64³ | 29.64 ms | | | |
| 2 | 128 × 64 × 64 | 29.70 ms | 99.8% | | |
| 4 | 256 × 64 × 64 | 29.68 ms | 99.9% | | |
| 8 | 512 × 64 × 64 | 29.81 ms | 99.4% | | |
| 14 | 896 × 64 × 64 | | | 30.27 ms (7 + 7) | 97.9% |

- **Strong scaling:** at or above 100% up to 4 GPUs. An A100 advances 8.77M cells per second with 1M cells, against 8.56M with 2.1M or 262,144 cells. At 8 GPUs each rank holds a 64³ cube with neighbors on all six sides, whereas the weak-scaling boxes are cut along x only. The larger partition surface is the likely cause of the extra 1 ms per step over the weak-scaling run with the same cells per GPU on main 9da4ab1e7 (32.0 against 31.0 ms).
- **One node loses at most 0.6%:** 0.17 ms per step at 8 GPUs, where the halo-dependent cells' and NCCL's kernels share the device with the interior cells' reconstruction.
- **Crossing nodes costs 0.46 ms per step** (7 + 7 against 8 GPUs on one node), the inter-node exchange that the interior work does not yet hide. The step stays a single CUDA graph across nodes.

**Measuring your own machine.** `scaling.py` in the example writes the inputs of the whole study. Run them one after the other, then reduce their run logs:

```bash
cd examples/taylor_green_3d
python scaling.py --gpus 1 2 4 8          # writes strong/n1 ... weak/n8 and prints the command of each run
# run the printed commands one at a time (on a cluster, from your job script), then:
python ../../tools/docs/scaling.py --strong strong/n* --weak weak/n* --out scaling.json
```

The input is the example's flow, shortened to 160 steps with no output, so the time per step is all that is measured:

```toml
[run]
n_steps = 160
cfl = 0.4

[mesh]
type = "cartesian"
Nx = 128   # weak scaling: Nx = 64 n and Lx = 2 pi n on n GPUs, Ny = Nz = 64
Ny = 128
Nz = 128
Lx = 6.283185307179586
Ly = 6.283185307179586
Lz = 6.283185307179586
```

It adds no keys; `[output] check_interval = 20` sets how often the progress records that `tools/docs/scaling.py` reads are written. Pitfalls:

- **Grow the box, not the cells.** The weak-scaling boxes keep cubic cells and grow along x. Refining in one direction changes TENO's stencils and their cost, so the time per step would no longer compare.
- **Skip the first steps.** The first steps include capturing the step graph and warming up the GPU, so the times start at step 60 (`--from`).
- **One run per GPU at a time.** Two runs sharing a GPU, or a rank count above the GPUs of the node without `--kokkos-map-device-id-by=mpi_rank`, measure contention rather than Mallard.

### 3D, Mallard 0.8.0 {#scaling-3d}

The Taylor–Green vortex (viscous) on hexahedra with fifth-order TENO-E and HLLC, on NVIDIA A100-80GB GPUs: 4 per node, NVLink within a node, HDR InfiniBand with GPUDirect RDMA between nodes, GPU-aware MPI. Times are steady times per step, setup excluded; efficiency is T<sub>1</sub>/(n T<sub>n</sub>) for strong and T<sub>1</sub>/T<sub>n</sub> for weak scaling. Measured with the development code of [#261](https://github.com/MatthewBonanni/mallard/pull/261), which made multi-jagged partitions the default; `docs/design/performance.md` in the repository has the details.

**Strong scaling**, 96³ hexahedra (one GPU: 154 ms per step):

| GPUs | Hilbert | graph | multi-jagged (default) | efficiency, multi-jagged |
|---:|---:|---:|---:|---:|
| 4 | 41.2 ms | | 41.4 ms | 93% |
| 8 | 23.1 ms | 23.5 ms | 23.1 ms | 83% |
| 12 | 17.8 ms | 17.2 ms | 16.6 ms | 77% (Hilbert 72%) |
| 16 | 13.4 ms | 13.3 ms | 13.1 ms | 73% |

**Weak scaling**, 64³ hexahedra per GPU (one GPU: 48.1 ms per step):

| GPUs | mesh | Hilbert | graph | multi-jagged (default) | efficiency, multi-jagged |
|---:|---|---:|---:|---:|---:|
| 4 | 128 × 128 × 64 | 49.8 ms | | 49.8 ms | 97% |
| 8 | 128³ | 50.8 ms | 51.4 ms | 50.5 ms | 95% |
| 12 | 192 × 128 × 128 | 54.7 ms | 52.7 ms | 51.9 ms | 93% (Hilbert 88%) |
| 16 | 256 × 128 × 128 | 55.8 ms | 53.9 ms | 52.7 ms | 91% (Hilbert 86%) |

- **Multi-jagged partitions:** the parts of a box are cuboid blocks. These are the same as Hilbert parts at power-of-two rank counts on cubes, and have 30–45% fewer cells in the first halo layer otherwise (12 ranks, and the weak-scaling boxes). In 2D at 16 GPUs the partitioners are within 1–4% of each other.
- **Strong-scaling loss:** most of what is left at 16 GPUs (55k cells per GPU) is the TENO kernel itself running less efficiently on fewer cells, and the redundant reconstruction of halo layer 1, which grows with the partition surface.
- **Slimmer halo exchanges** ([#258](https://github.com/MatthewBonanni/mallard/pull/258)): 3D TENO5 at 12 GPUs went from 85% to 88% weak and from 68% to 72% strong scaling.
- **Small meshes per GPU:** there the step is latency-bound. The CUDA graph and NCCL exchange ([#217](https://github.com/MatthewBonanni/mallard/pull/217)) take 262,000 MUSCL cells on 4 GPUs from 667 to 523 µs per step, and a 4,000-cell MUSCL step from 286 to 230 µs.

### 3D weak scaling, owner-computes partition faces {#weak-scaling-3d}

The Taylor–Green vortex of the 0.8.0 measurements, on the same hardware, with 64³ hexahedra per GPU and multi-jagged partitions; median of the steady intervals of 160-step runs (one GPU: 46.8 ms per step):

| GPUs | time per step | efficiency vs 1 GPU | vs 4 GPUs (one node) |
|---:|---:|---:|---:|
| 4 | 47.0 ms | 99.6% | |
| 8 | 48.6 ms | 96% | 97% |
| 12 | 48.9 ms | 96% | 96% |
| 16 | 48.5 ms | 96.5% | 97% |

With 128³ cells per GPU, 4 GPUs take 346 ms per step and one takes 344 ms (99.4%).

- **Owner-computes partition faces:** each rank reconstructs only the cells it owns and receives the far side of each partition face from the rank owning it, while the other faces' fluxes are computed. TENO keeps its tables for those cells only, so halo cells cost little memory. Mixtures also reconstruct the first halo layer.
- **Overlapped time step:** the first stage's reconstruction starts before the time-step exchange and the time-step reduction, and covers both; halo-dependent cells, the exchanges and the time-step reduction run on a high-priority stream, also inside the step's CUDA graph, so that they fill the device alongside the interior cells instead of in a tail of their own.
- **What is left** (one node, NCCL and CUDA graphs, 33.1 ms per step on one GPU; 33.45 ms on 2 GPUs, 99.0%, and 33.5 ms on 4, 98.8%): the interior cells' reconstruction takes longer while the halo-dependent cells' and NCCL's kernels share the device with it, and NCCL's send and receive kernels hold their SMs while they wait for the other rank. Each rank numbers its cells and faces as [interior | near the partition], so the cells reconstructed before and after the halo arrives and the faces that wait for the partition faces are contiguous ranges.

### 2D, Mallard 0.3.0 {#scaling-2d}

The 2D Riemann problem (configuration 3) on Cartesian quadrilaterals, fifth-order TENO-E, HLLC, SSPRK3, double precision, with Mallard 0.3.0 on NVIDIA A100-80GB GPUs, one MPI rank per GPU, the Hilbert partition and GPU-aware MPI. Builds use `-DKokkos_ENABLE_CUDA=ON -DKokkos_ARCH_AMPERE80=ON -DKokkos_ENABLE_OPENMP=ON -DMallard_ENABLE_MPI=ON -DMallard_GPU_AWARE_MPI=ON`. Up to 8 GPUs share one node over NVLink; 16 GPUs are 4 nodes of 4, connected by HDR InfiniBand with GPUDirect RDMA. Times are seconds of wall time for 50 time steps, excluding setup; efficiency is relative to one GPU (for 16M cells, to 8).

**Strong scaling** (fixed mesh):

| GPUs | 1M cells | efficiency | 4M cells | efficiency | 16M cells | efficiency |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.938 s | | 3.50 s | | | |
| 2 | 0.553 s | 85% | 1.93 s | 91% | | |
| 4 | 0.311 s | 75% | 1.00 s | 88% | | |
| 8 | 0.190 s | 62% | 0.534 s | 82% | 1.93 s | |
| 16 | 0.152 s | 39% | 0.316 s | 69% | 1.01 s | 96% |

**Weak scaling** (1M cells per GPU):

| GPUs | 1 | 2 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|---:|
| cells | 1M | 2M | 4M | 8M | 16M |
| time | 0.938 s | 0.999 s | 1.000 s | 1.005 s | 1.013 s |
| efficiency | | 94% | 94% | 93% | 93% |

Eight GPUs on 2 nodes of 4 run as fast as on one node of 8. Staging halo data through host memory, without `Mallard_GPU_AWARE_MPI`, makes multi-GPU runs 15–25% slower, and the `graph` partitioner is within a few percent of `hilbert` on this mesh. On one GPU this build takes 18.8 ms per step of 1M cells, against 20.1 ms for the plain single-GPU build [above](#performance) (no MPI, serial host backend), on a different A100. The halo exchange overlaps the reconstruction of interior cells, and the work of TENO's troubled cells is split across faces and characteristic variables, so that the few troubled cells of a small partition do not serialize a stage; the [MPI design notes](../design/mpi.md) have the profile behind these choices.
