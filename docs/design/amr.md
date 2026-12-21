# Adaptive mesh refinement

Status: proposed, for review (#161). Nothing here is implemented. Decisions
are marked **Decision**; the open questions for review are at the
[end](#open-questions).

Thin fronts (detonations, shocks, flames) need cells of a few micrometers
over a band a few dozen cells thick. A uniform mesh at that spacing wastes
almost all of its cells. This note designs dynamic h-refinement for
Mallard's unstructured meshes. It must keep TENO-E, bitwise rank-count
independence, exact restarts, the step graph, chemistry, LES, NSCBC,
particles and, once it exists, conjugate heat transfer (#437) working. It
ends with a staged plan, the alternatives, and a recommendation.

#161 names two routes over the polyhedral foundation of #439 stage 1: (a)
octree refinement with hanging faces inside the unstructured solver, its bulk
accelerated by the structured patch path (#1355), and (b) Voronoi
re-tessellation (#439 stage 4). This note designs route (a) and compares it
with (b) in section 12. Per-cell order adaptivity is #282.

## Summary

**The TENO setup no longer decides AMR; the mesh rebuild does.** When this
note was first drafted, a rebuilt cell's TENO tables cost about a thousand of
its time steps on the host, and that alone made AMR along a fast front as
expensive as the uniform fine mesh. The setup has since moved to the device
(#140) and shares one fit per stencil shape (#986), and
`TENO::rebuild_cells()` rebuilds a list of cells bitwise
([performance.md](performance.md) §4, §20). A rebuilt hexahedron's tables cost
4 us without sharing and almost nothing on an octree, where few shapes
occur. What remains O(N) per adaptation is the local mesh, the halo,
`cells_independent_of_halo`, and the TENO packing: about 20 us per cell of
the rank today ([mpi.md](mpi.md) §10.2). That caps the gain of AMR along
a fast front at about 3x; at about 2 us per cell it is about 10x
(section 9).

**Recommendation** (section 12):

1. Build a forest of refinement trees over the input mesh, with hanging
   faces, 2:1 balance, and isotropic refinement. Ship it first for quads and
   hexahedra (Cartesian boxes, structured blocks, body-fitted hex meshes),
   then for the other four types.
2. Ship static and restart-time adaptation first, then in-run adaptation
   for slow fronts with a full rebuild and a re-captured step graph.
3. Commit to frequent adaptation for shocks and detonations only after the
   per-adaptation rebuild measures under about 2 us per cell of the rank.
4. Until then, run moving fronts in a frame moving with the front, on
   statically refined meshes.

| # | Decision | Main alternative | Why |
|---|---|---|---|
| 1 | h-refinement by element subdivision with **hanging faces**, 2:1 balanced across faces and edges | Conforming red-green closure | A cell-centered FV scheme handles non-conforming faces exactly and conservatively. Green closures of mixed elements need dozens of templates, create the thin cells TENO-E is fragile on, and must be undone before refining again |
| 2 | A **forest of trees**: every input cell is a root, leaves form the flat mesh the solver sees | Flat remeshing; block-structured AMR; Voronoi re-tessellation | Keeps the solver's data structures. Gives stable hierarchical ids, coarsening by families, and a space-filling-curve order |
| 3 | **Isotropic** refinement only at first (tri/quad 1:4, tet/prism/hex 1:8, pyramid 1:10); **quads and hexahedra first** | Anisotropic, or all types, from the start | Anisotropic children create the high-aspect-ratio configurations TENO-E needs the metric for. Octrees of hexes have few stencil shapes, so their tables are nearly free (#986) and their bulk can take the patch path (#1355) |
| 4 | A cell with split faces keeps its **standard type**, with a logical-face-to-subface map stored in the face-table layout of polyhedra (#484) | Treat it as a general polyhedron | TENO-E's reference tables, sector stencils, and shape keys stay those of the standard type; only the face quadrature sees subfaces |
| 5 | **Level-view stencils**: each cell builds its stencil from the mesh as seen at its own level, with finer regions replaced by virtual parent cells (restricted averages) | Stencils from raw leaves | Coarse cells keep their tables bitwise when neighbors refine, so the rebuild band halves. Coarse stencils do not become one-sided bundles of fine cells |
| 6 | **Conservative high-order prolongation** from the parent's TENO polynomial (the remap operator of #323), scaled toward the mean for positivity (Zhang-Shu). Restriction by volume-weighted averaging | Injection | Design order through refinement, conservation to round-off, positivity |
| 7 | **Global time step**; adaptation only between full steps, as a stop of the step queue, with the step graph re-captured afterwards | Subcycling (Berger-Colella) | Keeps the step path graph-capturable and unchanged. Subcycling would save at most about a quarter of the work in front-dominated cases (section 6) |
| 8 | **Space-filling-curve partition of leaves** for adapted runs, rebalanced at adaptations, families kept on one rank | Multi-jagged or dKaMinPar repartitioning | Incremental (only chunk ends move), deterministic, coarsening stays local |
| 9 | **Ids from the tree** (root gid, child path); flags and closures are functions of the solution only | Renumbering after each adaptation | Bitwise rank-count independence, and restarts on any rank count |
| 10 | **In-house forest**, algorithms after p4est/t8code | p4est or t8code as dependencies | GPL-2.0 against Mallard's Apache-2.0. Neither is GPU-resident. Neither knows TENO stencils, which are most of the work |
| 11 | A measured per-adaptation rebuild of about 2 us per cell of the rank is the **go/no-go gate** for fast-front AMR | Build fast-front AMR first and optimize later | The economics of AMR depend on it (section 9) |

## Goals

- Dynamic refinement and coarsening on 2D and 3D meshes, driven by solution
  sensors and by user-defined regions; quads and hexahedra first, then
  triangles, tetrahedra, prisms, and pyramids.
- Every reconstruction (FO, MUSCL, TENO-E orders 3 to 6) and every physics
  module keeps working on adapted meshes, or refuses adaptation with a
  message naming its issue.
- Conservation to round-off through adaptation, in the conservation ledger.
- Design order of accuracy through static refinement interfaces and
  through prolongation.
- Results bitwise independent of the rank count, the partition, and
  rebalancing, as today ([mpi.md](mpi.md)).
- Exact restarts on any rank count, including mid-adaptation history.
- The step path stays graph-capturable; adaptation re-captures the graph
  only at adaptation steps.
- No cost and no change without `[adaptation]`: unadapted runs stay
  bitwise identical and keep their speed.

## Non-goals

- Local time stepping or subcycling (section 6).
- Order adaptation (p-refinement), which is #282.
- Metric-based anisotropic remeshing (moving nodes, swapping edges). The
  forest only subdivides cells.
- Adjoint-based (output-targeted) error estimation
  ([Venditti & Darmofal 2002](#ref-venditti-2002)). Mallard has no adjoint.
- General polyhedral roots. Polyhedra (#484) are not refined; adapted
  runs on such meshes refine their standard cells only.

## 1. Refinement strategy

### 1.1 Hanging faces or conforming refinement

| | Hanging faces (non-conforming) | Conforming red-green | Conforming bisection |
|---|---|---|---|
| Element types | all, one template each (section 2) | all, plus transition templates for every pattern of refined edges per type (dozens for hexes and pyramids) | simplices only ([Rivara 1984](#ref-rivara-1984); [Stevenson 2008](#ref-stevenson-2008)) |
| FV fluxes | exact: the coarse cell's face splits into subfaces, and each subface flux is computed once and summed by both sides | conforming | conforming |
| Cell quality | children similar to the parent (with Bey's rule for tetrahedra) | green cells are thin, and green closures must be removed before the next refinement | bounded classes for simplices |
| Locality of a change | the refined family and 2:1 ripple | the closure spreads, and coarsening undoes it | bisection closure spreads |
| TENO-E | cells keep their shapes and shape keys. Stencils near level jumps mix cell sizes (section 4) | green cells: aspect ratios 2-4 and mixed tilings, each its own shape | as red-green for simplices; hex and prism meshes are excluded |

**Decision 1: hanging faces with 2:1 balance.** For a cell-centered FV
scheme, a hanging node costs nothing in the flux: the face list of the
coarse cell grows by subfaces. The FE complications (constraining hanging
DOFs) do not arise. Balance is enforced across faces and, in 3D, across
edges:

- Face balance bounds a coarse face at 4 subfaces.
- Edge balance keeps vertex neighborhoods (stencil gathering, halo layers,
  viscous vertex fits) from mixing levels three apart.
- Vertex balance is not required.

The balance closure only ever refines, so its result does not depend on the
order in which it is applied (section 7).

### 1.2 Tree or flat

**Decision 2: a forest of trees** ([Burstedde, Wilcox & Ghattas 2011](#ref-burstedde-2011);
[Holke, Knapp & Burstedde 2021](#ref-holke-2021) for hybrid elements;
[Khokhlov 1998](#ref-khokhlov-1998) for the cell-based tree of compressible
reacting codes; [Gamezo, Ogawa & Oran 2008](#ref-gamezo-2008) for DDT on one).

- Each input cell is the root of a tree. Its children follow from its type
  and refinement template, and the leaves are the cells of the mesh.
- The solver keeps working on a flat local `Mesh` of leaves. The forest is
  host-side bookkeeping used only to adapt, to name cells, to order them,
  and to coarsen them.
- Internal nodes keep their geometry (volume, centroid, moments). They
  serve as virtual cells for stencils (section 4) and as the targets of
  coarsening.
- A Cartesian box is the special case of hexahedral roots on a lattice: the
  "Cartesian-AMR mesh type" of #161 is this forest over a generated box, not
  a separate mesh type.

A flat approach regenerates an unrelated mesh at each adaptation (MMG /
ParMmg remeshing, [Dapogny, Dobrzynski & Frey 2014](#ref-dapogny-2014)).
The conservative remap that needs now exists (#323, [remap.md](remap.md)),
but at the cost of a full setup per remesh, no coarsening by restriction, no
stable ids, and tetrahedra only. Block-structured AMR (AMReX,
[Zhang et al. 2019](#ref-zhang-2019); PeleC,
[Henry de Frahan et al. 2023](#ref-henry-de-frahan-2023)) works on Cartesian
patches with embedded boundaries: a different code. Voronoi re-tessellation
is section 12, alternative I.

### 1.3 Anisotropic refinement

Boundary layers are already resolved by prism and hex layers in the input
mesh, or modeled ([wall_model.md](wall_model.md)). Flames and detonations
wrinkle, so a normal-only refinement must follow a changing direction.

Anisotropic children of quads, hexes, and prisms raise the aspect ratio by 2
per level. Above a spacing ratio of 2.5 the stencil ranking switches to the
anisotropic metric ([teno_e.md](../numerics/teno_e.md)), and anisotropic
prisms needed the 3D Lebesgue bound of 4 (#126, #229).

**Decision 3: isotropic only** until stage 4. The one benign anisotropic
case is a later candidate: in-plane-only refinement of thin boundary-layer
prisms and hexes, which lowers their aspect ratio.

## 2. Refinement templates by element type

Every face subdivides in the same way, whatever cell it belongs to:

- a triangle into 4 by its edge midpoints;
- a quadrilateral into 4 by its edge midpoints and its vertex average.

So any two refined cells match on the shared face, across types.

| Type | Children | Template | Notes |
|---|---|---|---|
| Quadrilateral | 4 | midpoints + vertex average | bilinear parent: children lie on the parent's map |
| Hexahedron | 8 | trilinear midpoints | anisotropic later: 4 or 2 |
| Triangle | 4 | red (midpoints) | all children similar to the parent |
| Tetrahedron | 8 | 4 corner tets + octahedron split along one diagonal | diagonal by Bey's rule ([Bey 1995](#ref-bey-1995)) from the local vertex order, ties broken by node key: at most 3 similarity classes under repeated refinement; Kuhn tetrahedra refine into Kuhn tetrahedra |
| Prism | 8 | triangle 1:4 x 2 layers | anisotropic later: 4 (in-plane) or 2 (axial) |
| Pyramid | 10 | 6 pyramids + 4 tetrahedra | quad base 1:4, triangle faces 1:4; order 4 on pyramid lattices needed #236's fix, so pyramid families get their own linear-stability test |

New node coordinates:

- An edge midpoint is `0.5 (x_a + x_b)` with the operands ordered by node
  key.
- A face or cell center is the vertex average in the order of its key.

So every rank computes the same bits. Node keys (section 7) are functions of
the parents' keys, so midpoints on periodic seams get matching periodic keys
without a new matching pass ([periodic.md](periodic.md)).

**Warped faces.** Bilinear quadrilateral faces are not planar, and Mallard
fans them around their vertex average. After refinement, the four subfaces
fan around their own averages, so the neighbor's volume changes slightly
once its face is split. **Decision:** a cell whose geometry changes keeps
its integral `V U`: `U_new = (V_old / V_new) U_old`. This is exactly
conservative. The change is O(warp), and it is zero for triangles, planar
quads, and straight-sided tetrahedra.

**Curved boundaries.** With curved walls (#162, [curved_boundaries.md](curved_boundaries.md)),
new boundary nodes are projected onto the wall's geometry source, as the
input's nodes are. That is a geometry change handled by the rescaling above,
and the children's curved face quadrature follows the existing path.

## 3. Refinement criteria

Each criterion is evaluated per leaf on the device from the state and the
cell's stencil. Their outputs combine into a flag: refine, keep, or coarsen.

| Criterion | Detects | Cost | Notes |
|---|---|---|---|
| TENO troubled-cell indicator `sigma` (variance of relative density jumps) | shocks, contacts | free: computed every stage | the scheme's own discontinuity sensor (`TENO_SIGMA`) |
| Löhner's normalized second difference ([Löhner 1987](#ref-lohner-1987)) of a chosen variable (`rho`, `p`, `T`, `Y_k`) | shocks, flames, shear layers | one pass over vertex neighbors | scale-free, threshold O(0.1-0.3) |
| Heat release `HRR / max HRR`, or a progress-variable gradient | flames, reaction zones of detonations | `HRR` exists | a global max is exact and rank-independent |
| Top-degree coefficients of the TENO polynomial, scaled by `h^r` | smooth under-resolution (truncation error estimate) | one reconstruction pass at adaptation | an analog of the modal-decay sensor of [Persson & Peraire 2006](#ref-persson-2006) |
| Multiresolution details: children's averages against their prediction from the parent ([Harten 1995](#ref-harten-1995); [Cohen et al. 2003](#ref-cohen-2003)) | coarsening (where the fine data adds nothing) | uses the prolongation operator (section 5) | the natural coarsening test, with a threshold tied to the scheme's error |
| Regions: the shapes of `[regions]`, or expressions in `x`, `t`, with min/max level | static refinement, wakes, inflow | none | also caps levels near NSCBC zones and inlets (section 8) |

**Decision:** stage 1 ships regions and `sigma`. Stage 2 adds Löhner, `HRR`,
and multiresolution coarsening. Every flag is a function of the state and
of rank-independent global reductions, never of the partition. A target
cell count, if wanted, is reached by bisecting a threshold on exact
integer counts.

Each criterion has a refine threshold above its coarsen threshold
(hysteresis). Flags are then dilated by `n_buffer` cells. The buffer must
cover the distance a front travels between adaptations, `b >= v n_a`, with
`v` the front's speed in fine cells per step and `n_a` the steps between
adaptations. Section 9 picks `n_a`.

## 4. TENO-E stencils and tables on a changing mesh

### 4.1 What a stencil depends on

A cell's TENO-E tables are its central and sector stencils, pseudo-inverses,
and smoothness-indicator matrices. They depend on:

- the geometry of every candidate cell gathered by the vertex-neighbor
  layer search, not only the selected ones;
- the ranking metric from the vertex neighbors' offsets;
- the mirror images;
- the Lebesgue constant at the cell's face quadrature points
  ([lebesgue_stencils.md](lebesgue_stencils.md)).

Any change inside a cell's search reach invalidates its tables.
`TENO::cells_within_reach()` already returns the cells whose searches see a
set of changed cells.

### 4.2 Level-view stencils (decision 5)

Built naively, a coarse cell next to a refined region would see eight
small cells per neighbor on that side. Ranked by distance, they make up
most of its stencil. The stencil is one-sided, its Lebesgue constant large,
and every coarse cell within reach of a change must be rebuilt.

Instead, each cell of level `L` gathers its stencil in the **level-`L`
view** of the forest:

- a region refined beyond `L` appears as its level-`L` ancestors;
- coarser cells appear as they are.

A level-`L` ancestor is a virtual cell: its geometry is the tree node's
own, and its average is the volume-weighted restriction of its leaves.

- A coarse cell's tables are then **identical** before and after a neighbor
  refines, since its level view did not change. They are kept bitwise and
  need no recomputation.
- A fine cell next to a coarse region sees larger cells in that direction,
  as in any graded mesh. Stage 1's validation decides whether the
  Lebesgue bound and the metric's 2.5 cut-off hold there, or whether
  sizes need normalizing in the ranking.
- Virtual cells are extra rows of the state array, filled by a restriction
  kernel after each halo exchange and never advanced in time. TENO kernels
  index them like leaves, so the kernels do not change. The restriction is
  a fixed-extent kernel in the step graph. The halo must hold all leaves of
  every virtual cell it references.
- With warped faces, a virtual cell's own volume differs from the sum of
  its children by O(warp). That costs accuracy near such interfaces
  (reconstruction data only, not conservation).
- Fluxes are unaffected: a coarse cell evaluates its polynomial at the
  quadrature points of its subfaces. The face-point basis values are
  recomputed for the split face, which is cheap and involves no least
  squares. The Lebesgue acceptance test uses the cell's unsplit faces, so
  the stencil does not depend on its neighbors' levels.
- Sector stencils stay one per logical face of the cell type, not one per
  subface (decision 4).
- Shape keys (#986) see the level view, so a 2:1 octree has a bounded set of
  shapes: the interior, each level-jump configuration, and the wall and
  periodic combinations. Their tables are shared like a lattice's.

### 4.3 Invalidation, reuse, and cost

After an adaptation, a cell is rebuilt if:

- it is new; or
- a cell in its level view within its search reach changed.

Reused tables equal recomputed ones bitwise, because they are a function of
the level view alone, and `rebuild_cells()` already reproduces a full setup
bitwise. So adaptation history cannot leak into the results, and a restart
that recomputes everything reproduces a run that reused tables.

Cost per rebuilt cell (`c_r`), against a step (`c_s` = 0.12 us per cell for
3D TENO5 hexahedra on an A100, 0.019 us for 2D TENO5;
[performance.md](performance.md) §21 and baseline):

| Path, 3D TENO5, one A100 | `c_r` | Source |
|---|---|---|
| Host setup, one core (first draft of this note) | about 3-5 ms | #140 |
| Device, hexahedra, one fit per cell | 4.0 us | performance.md §4 |
| Device, Kuhn tetrahedra / jittered tetrahedra | 19.5 / about 120 us | §4, §20 |
| Device, shared shapes (lattice, octree) | keys only, about 1.3 us | §20 ($96^3$ box: 873 shapes of 884,736 cells) |

Two parts are still O(N) per call:

- **Packing**: `rebuild_cells()` repacks every cell's stencils, about 2 us
  per cell of the rank on a box. Stage 0 makes it a device permutation of
  kept slices plus the new cells' entries.
- **Setup cache**: `[teno] cache_file` is per rank and keyed on the
  partition. With device setup and shared shapes a restart recomputes the
  tables in seconds, so adapted runs do not need a rank-independent cache;
  they ignore `cache_file`.

The viscous quadratic least-squares fits over vertex neighbors are
invalidated by the same rule. They are much cheaper.

## 5. Prolongation and restriction

**Restriction** (coarsening a family): `U_p = sum_c V_c U_c / V_p`, summed
in child order. It is exact and conservative. With warped faces, `V_p`
is the sum of the children's volumes, and section 2's rescaling follows.
This is what remap does for a source cell inside one target cell.

**Prolongation** (refining a parent):

1. **Smooth parents** (not troubled): child averages are the integrals of
   the parent's large-stencil polynomial over the children,
   `U_c = U_p + sum_l a_l mean_c(psi_l)`.
    - This is the remap operator ([remap.md](remap.md)) with the children as
      the target. Children lie inside one parent, so no supermesh is built.
    - The basis has zero mean on the parent, so `sum_c V_c U_c = V_p U_p` up
      to round-off.
    - The order is the scheme's own: the high-order FV prolongation of
      [Ivan & Groth 2014](#ref-ivan-groth-2014) and
      [Dumbser et al. 2013](#ref-dumbser-2013).
2. **Troubled parents**: limited linear prolongation (the MUSCL gradient
   with Barth-Jespersen limiting against the parent's neighbors).
3. **Positivity**: if any child has `rho`, `p`, or `rho Y_k` out of bounds,
   the deviations of the whole family are scaled by `theta` in [0, 1]
   toward `U_p`, as in `bound_preserving`
   ([Zhang & Shu 2010](../references.md#zhang-shu-2010)). Scaling a
   mean-zero deviation keeps conservation. `theta = 0` is injection.
4. **Species**: `rho Y_k` prolong linearly with limiting, matching the
   linear species reconstruction of [chemistry.md](chemistry.md)
   decision 4. Then `rho_child = sum_k rho Y_k` keeps `sum Y = 1` to
   round-off (open question 2).

The prolongation runs on the device before the parent's tables are
discarded. It needs the parent's stencil, which exists because the parent
was a leaf.

**Auxiliary per-cell fields:**

| Field | Prolongation (copied to children) | Restriction |
|---|---|---|
| `T_SEED`, `CHEM_H` | parent's value | value of the child with the lowest key |
| `P_MAX` | parent's value | max |
| `[statistics]` means, covariances, and weights | parent's value | volume-weighted average |

Synthetic-inflow and NSCBC face states are split to child faces and
averaged back.

**Axisymmetric runs** use `cell_measure` (the r-weighted volume) in place
of `V` everywhere above, and r-weighted child moments.

## 6. Time stepping and the step graph

**Decision 7: one global time step, adaptation as a stop of the step
queue.** The step's end is decided on the device ([performance.md](performance.md)
§10, `step_queue.h`): it accepts or rejects the step, advances `t`, and
writes a record whose `Reason` bits stop the queue so the host can act.
Adaptation fits that model without touching the step body:

- **When.** By step count or simulated time, through the existing
  `Horizon` (`step_limit`, `t_limit`), or by a criterion: a cheap reduction
  in the step graph counts flagged leaves outside the current fine band and
  sets a new `ADAPT` reason bit. Never by wall time.
- **Where in the step.** Only between full steps: after any closing Strang
  chemistry half step, and not at fused half steps (`fuse_half_steps`),
  the rule output already follows. RK stages never see a changing mesh.
- **What runs outside the graph.** Steps queued after the stop do nothing.
  The host drains the queue, then runs the adaptation (section 10)
  kernel by kernel, as the first step after setup does.
- **Re-capture.** The graph bakes in View pointers and extents, staging
  buffers, the halo and NCCL plans, and the split between structured blocks
  and unstructured cells. Adaptation changes all of them, so it calls
  `destroy_step_graph()`, and the next launch captures again, as after
  `adapt_balance()` of chemistry. A capture costs 0.6-2.4 ms
  ([performance.md](performance.md) §21), negligible at any useful `n_a`.
- **Nothing dynamic in the step path.** Between adaptations every array
  has a fixed size; virtual-cell restriction and the adaptation indicator
  are fixed-extent kernels. A run whose step graph is unsupported today
  (MPI halo exchange, distributed particles, HIP, SYCL) runs adapted
  kernel by kernel, as it does unadapted.
- The dt of the first step after an adaptation is computed on the new mesh,
  on the device as now.

Local time stepping is out of scope. What AMR would gain from subcycling
([Berger & Oliger 1984](#ref-berger-oliger-1984);
[Berger & Colella 1989](#ref-berger-colella-1989)):

- In section 9's example, levels coarser than the finest hold about 40% of
  the cells. Subcycling would step them a quarter and half as often,
  saving at most about 27% of the step work.
- Mallard's stencils span several coarse cells across a level jump. Their
  time interpolation of ghost data would be far wider than the 2-4 ghost
  cells of structured AMR.
- Subcycling needs a refluxing correction for conservation, breaks the
  one-exchange-per-stage overlap of [mpi.md](mpi.md) §7, and puts
  level-dependent control flow into the captured step.

None of this is needed for AMR to pay off.

## 7. Determinism, ids, and rank-count independence

The invariant of [mpi.md](mpi.md) §10 holds unchanged: results are bitwise
identical on any rank count, with or without rebalancing, with tables
reused or recomputed, and across restarts.

- **Ids.**
    - A cell key is `(root gid, path)`, with 4 bits per level (pyramids
      have 10 children).
    - The key fits 64 bits for 2^40 roots and 6 levels; deeper forests use
      128-bit keys (open question 3).
    - Node keys are `(min, max)` parent node keys plus a tag (edge midpoint),
      or the owning cell or face key (centers). They are hashed to 64 bits
      for the node directory, and a collision is checked and fatal.
    - Global order: roots in the input's global order, then the depth-first
      child order (a Morton-like order within each root). For tetrahedra a
      TM-type order ([Burstedde & Holke 2016](#ref-burstedde-holke-2016))
      keeps children local.
    - Every tie-break that uses global ids today (stencil candidates, shape
      owners, face order, ordered reductions, particle seeds) uses this key.
- **Flags.** Per leaf, from the state and the stencil, which are identical
  on all ranks. Global thresholds come from exact reductions (min, max,
  integer counts) or the existing key-ordered sums.
- **Balance closure.** It only refines, so its least fixed point is unique
  and independent of processing order. It is computed in rounds of local
  passes plus halo exchanges of levels, until a global "changed" flag is
  false.
- **Coarsening.** A family coarsens, at most one level per adaptation, iff
  all its children are leaves flagged for coarsening and every face and edge
  neighbor's level *after refinement* is at most the children's level. The
  decision depends only on post-refinement levels, so it does not depend on
  order.
- **Numerics.** Prolongation and restriction sum in child order. New
  geometry follows section 2. The tables follow section 4.3.
- **Schedule.** Adaptation is triggered by step count, simulated time, or a
  solution criterion (section 6). Rebalancing may use measured times, since
  the partition does not affect results.

Tests (section 11) compare adapted runs on 1-3 ranks, with forced
rebalancing, against serial runs bitwise, as the DLB prototype did.

## 8. Physics, boundaries, and other consumers of the mesh

- **Chemistry.**
    - Pointwise, so it only needs section 5's auxiliary fields.
    - Chemistry load balancing (`adapt_balance()`) moves states, not cells,
      and is rebuilt after an adaptation.
    - Refinement concentrates chemistry cost, which the partition weights
      must include.
- **LES.**
    - The filter width `V^(1/d)` changes across level jumps. This causes
      commutation errors and spurious energy transfer at grid discontinuities
      ([Ghosal & Moin 1995](#ref-ghosal-moin-1995);
      [Vanella, Piomelli & Balaras 2008](#ref-vanella-2008)).
    - Recommendation: in LES, keep the turbulent region at a fixed level
      (regions), and adapt only around flames and shocks (open question 4).
    - TFLES's dynamic thickening already follows `Delta`, so refined flames
      thicken less.
    - Wall-modeled LES: exchange points ([wall_model.md](wall_model.md)) are
      located again for refined wall cells.
- **NSCBC, inlets, sponges.**
    - Characteristic zones and synthetic or precursor inlets carry per-face
      state and transverse terms. Stage 1 caps levels within `n` cells of
      them, which keeps their faces unsplit at a fixed level.
    - Sponge strengths and reference states are expressions, re-evaluated
      at new cells.
- **Mirror images and periodic seams.**
    - Mirrors are recomputed for rebuilt cells, as at setup.
    - Periodic keys propagate to new nodes (section 2).
    - 2:1 balance crosses seams through the forest's face connectivity,
      which includes periodic faces.
- **Viscous fluxes.**
    - The vertex-neighbor quadratic fits are rebuilt like TENO tables.
    - A hanging node joins the node-to-cell incidence of the coarse cell
      whose face or edge it lies on. Vertex adjacency, halos, and gradients
      therefore see the coarse cell.
- **Particles** ([particles.md](particles.md)).
    - After an adaptation each particle's host cell is remapped: into a child
      by point location within the refined parent, into the parent by
      ancestry. No global search; seeds and `relocate` keep `locate_points`.
    - Then particles are sorted by cell, and the face actions of the walk,
      the coupling deposit's Laplacian weights, and its pseudo-time step (set
      by the smallest cells) are rebuilt.
    - Two-way coupling deposits into leaves; restriction and prolongation of
      pending deposits follow section 5.
    - Particle load (#763) adds to the partition weights.
- **Conjugate heat transfer** (#437, not yet implemented).
    - Solid zones are cell zones of the same mesh; children inherit their
      zone, so a family never mixes fluid and solid.
    - Stage 1 keeps solid zones at a fixed level and caps fluid levels at the
      interface, so interface faces are never split. Refining solids, and
      split interface faces with the heat flux summed over subfaces, come
      with #437's design.
    - An implicit solid conduction solve rebuilds its matrix structure at an
      adaptation that touches the solid.
- **Probes, integrals, and statistics.**
    - Probes and phase-averaging probes are located again after adaptation.
      Surface integrals iterate over subfaces.
    - `[statistics.spectra]` needs the `cartesian` mesh's global numbering
      and refuses `[adaptation]`.
- **Triggers** ([triggers.md](triggers.md)). An `adapt` action fits the
  trigger model. Unlike a remap, an adaptation keeps the triggers' state.
- **Session** ([session.md](session.md)). `mesh.info`, `mesh.pick`, and
  `mesh.quality` return leaf keys, and each answer names the mesh version
  it refers to.

## 9. Mesh, partition, halos, and the cost of adaptation

### 9.1 Partitioning and halos

**Decision 8.** Adapted runs partition the leaves in global key order, a
space-filling curve:

- A partition is a split of that order into contiguous chunks of equal
  weight.
- Cut points are snapped to family boundaries, so coarsening is local
  ("partition for coarsening", as in p4est).
- Weights: a base per cell plus TENO stencil size, as the partitioners'
  weights today, plus chemistry, particle, and troubled-cell cost.
- Repartitioning moves only the cells near chunk ends, the incremental
  scheme [mpi.md](mpi.md) §10.3 names as what would make rebalancing pay.
- The roots' initial partition stays the run's partitioner: multi-jagged
  by default, Hilbert, or dKaMinPar (#1876). Only adapted runs switch to the
  key order after their first adaptation.

The cost: on unrefined boxes the Hilbert curve weak-scales at 86% where
multi-jagged reaches 91% (16 A100s, [performance.md](performance.md),
"Partitions"), from more halo cells per rank. Weighted multi-jagged cuts of
leaf centroids, with families kept together, are the fallback if the curve
costs more than rebalancing saves (open question 5).

Refinement changes a rank's cell count by factors of 8 per level, not the
12-29% imbalance mpi.md §10.2 measured. So adapted runs rebalance at every
adaptation whose imbalance exceeds a threshold. Moved cells carry their
tables, keyed by leaf key, as the DLB prototype did (#108, closed by
#152 with the branch and the results kept).

**Halos.** The halo is a distributed breadth-first search over vertex
neighbors to the depth TENO needs (`TENO::find_gather_depth`), then
trimmed. In adapted runs it also holds every leaf of each virtual cell it
references. Partition faces are owner-computes (#305) through
`FaceExchange`; a split partition face is owned subface by subface, by the
lower leaf key. `cells_independent_of_halo` stays exact from the stencils,
recomputed for the cells within reach of a change.

### 9.2 When does adaptation pay?

Take a front of area `A` (in fine cells) and thickness `w` fine cells,
moving `v` fine cells per step, with stencil reach `R`, adapting every
`n_a` steps with a buffer `v n_a`. Per step:

- stepping the fine band costs `c_s A (w + 2 v n_a)`;
- rebuilding tables costs `c_r A (2 v + 2 R / n_a)`. New cells and fine
  cells within `R` of changes are rebuilt; level-view stencils spare the
  coarse side;
- rebuilding the rank's mesh, halo, and packing costs `c_m N / n_a`, with
  `N` the cells of the rank.

Without `c_m` the optimum is `n_a = sqrt(R c_r / (v c_s))`. With 3D TENO5,
`c_s` = 0.12 us, `w` = 20, and `R` = 3, the cost of the fine band relative
to an ideal static band of width `w`:

| `c_r` per cell | shock / detonation (`v` = 0.3): `n_a`, cost | flame (`v` = 0.005): `n_a`, cost |
|---|---|---|
| 120 us (jittered tetrahedra) | 100 steps, 37x | 770 steps, 2.3x |
| 20 us (Kuhn tetrahedra) | 40, 8.5x | 320, 1.4x |
| 4 us (hexahedra, one fit per cell) | 18, 3.1x | 140, 1.16x |
| 1.3 us (shared shapes) | 10, 1.95x | 80, 1.09x |

`c_m` is about 20 us per cell of the rank today: the DLB prototype's local
mesh, `cells_independent_of_halo`, data exchange, and partition took 2.5 s
for 125k cells per GPU (mpi.md §10.2), and packing adds about 2 us. Whole
problem: a 3D detonation in a cube resolved at 1000^3 fine-equivalent cells
(planar-ish front, area 10^6 fine faces, base level 4x coarser, two
levels), with `n_a` optimized including `c_m`:

| `c_r`, `c_m` | shock: `n_a`, cell-steps per step, gain over uniform 10^9 | flame (`v` = 0.005): `n_a`, gain |
|---|---|---|
| 20 us, 22 us (tetrahedra, full rebuild) | 120, 4.0e8, 2.5x | 950, 15x |
| 4 us, 22 us (hexahedra, full rebuild) | 120, 3.1e8, 3.2x | 900, 16x |
| 4 us, 2 us (hexahedra, device rebuild) | 40, 1.2e8, 8.3x | 300, 20x |
| 1.3 us, 2 us (octree shapes, device rebuild) | 35, 1.0e8, 9.6x | 280, 20x |

Memory follows the cell count. TENO5 on hexahedra fits about 13.7M cells
per A100-80GB ([performance.md](performance.md) §14), so the uniform 10^9
cells need about 75 A100s and the adapted 5-7e7 about 5. Capacity is no
longer what AMR buys; cost per answer is.

**Conclusion:**

- Slow fronts (flames, quasi-steady features) gain 15-20x with today's
  setup and a full rebuild per adaptation.
- Shocks and detonations gain about 3x with a full rebuild, and about 10x
  only with a device-side, incremental rebuild of the mesh, the halo, and the
  packing at about 2 us per cell of the rank. The TENO tables are no longer
  the obstacle for hexahedra.

## 10. Data structures, adaptation pipeline, restart and output

- **Host.**
    - The forest holds per leaf its key, level, type, and flags, and per
      internal node its geometry moments and children range. It is O(cells)
      with small constants, and updated only for changed families.
    - The `DistributedMesh` (blocks, node directory, dual graph) is kept for
      the run, as in the DLB prototype.
- **Device.**
    - The leaf `Mesh` (CSR arrays as today), plus virtual-cell rows and their
      children CSR.
    - Cell types are explicit (`CellType`), since a cell with split faces has
      more nodes than its type. Split cells keep their faces in the face-table
      layout of polyhedra (#484), with a logical-face-to-subface map for
      sector stencils and the Lebesgue test (decision 4).
    - Kernels work on leaves as today. Structured blocks (#440) are detected
      again after each adaptation; octree leaves on the patch path are #1355.
- **Adaptation pipeline**, at a stop of the step queue (section 6):
    1. Flags kernel, then 1 byte per cell to the host.
    2. Host: closure, coarsening rule, new families, new keys. Each rank
       handles its families, with halo exchanges of levels.
    3. Device: prolongation and restriction into new state arrays.
    4. Local mesh patch: a full rebuild in stage 2, device and incremental in
       stage 3.
    5. Halo patch, exchange and NCCL plans, `cells_independent_of_halo`.
    6. `rebuild_cells()` for invalidated cells, repacking kept tables.
    7. Repartition if imbalanced, moving states and tables by key.
    8. `destroy_step_graph()`; the next launch captures again.
- **Restart** (format 8; today's format 7 stores cells in global order).
    - Contents: a reference to the root mesh (path and content hash), the
      leaf keys in global order, the per-leaf state and auxiliary fields of
      format 7, NSCBC face states keyed by (leaf key, face, subface), and the
      adaptation scheduler (step of the last adaptation).
    - A reader on any rank count takes a contiguous range of leaves, which is
      already a valid key-order partition, and rebuilds the forest from the
      root mesh.
    - `[initialize] type = "remap"` from an adapted restart onto any mesh
      works through the leaf mesh, as from any other.
- **Output.**
    - Leaves are ordinary cells with their own nodes, and hanging nodes are
      ordinary nodes, so VTU, VTKHDF, and XDMF need no new cell types. A coarse
      cell with split faces is written as a VTK polyhedron. On planar faces
      there are no visible cracks.
    - VTKHDF series write the mesh once and link it from each snapshot
      ([output.md](../guide/output.md) already provides for geometry in each
      snapshot where cells change). Adapted runs write a new mesh file at
      each adaptation, and snapshots link the current one.
    - Readers ([output_reader.md](output_reader.md)) take `global_order` and
      the mesh hash per snapshot instead of per run.
    - High-order output rebuilds its node geometry and basis tables at an
      adaptation.

## 11. Staged plan

Each stage is a PR series with its own validation and changelog fragments.
Effort is a rough estimate in developer-weeks.

| Stage | Content | Validation (each must fail under a plausible bug) | Effort |
|---|---|---|---|
| 0 | Prerequisites. Done: device TENO setup (#140), `rebuild_cells`, shared shapes (#986). Left: split faces in `Mesh` and in TENO face quadrature (decision 4), face tables in `DistributedMesh` (shared with #484), incremental packing | Tables bitwise equal between full and incremental setup, across rank counts and batch sizes. Measured `c_r` on 2:1 octree patches (3D TENO5 hexes, 2D quads) | 3-4 |
| 1 | Forest, keys, quad and hex templates, 2:1 closure, level-view stencils with virtual cells, prolongation and restriction, key-order partition of leaves, restart format 8, and output. Adaptation at startup (regions, or criteria on the initial condition) and at restart. Then 1b: triangle, tetrahedron, prism, and pyramid templates | Free-stream preservation on refined meshes of each type and order. Conservation to round-off over 100 random refine/coarsen cycles. Isentropic vortex through a static 2:1 patch, convergence order of TENO3-6 within 0.2 of uniform. **Linear stability** (acoustics at rest, max Re lambda as in teno_e.md) on 2:1 patches, per type and order. Sod and shock-vortex through level jumps (spurious reflection < 1%). 1-3 ranks bitwise; restart on 3 ranks read on 2 bitwise | 8-10, then 1b 4-6 |
| 2 | In-run adaptation at low frequency with a full rebuild: criteria (sigma, Löhner, HRR, multiresolution), buffers, hysteresis, `ADAPT` stops, and graph re-capture, rebalancing at adaptations, particles | 2D H2/air premixed flame: speed within 1% of uniform-fine. DMR and Riemann problem 3: error against uniform fine at equal finest h, and cost. Adapted runs bitwise on 1-3 ranks with forced rebalancing, with and without the step graph. Restart mid-run bitwise. Measured `c_m` | 6-8 |
| 3 | Fast fronts: device-side incremental mesh, halo, `cells_independent_of_halo`, and packing patches, O(changed) host work. **Gate:** `c_m` about 2 us per cell of the rank, measured in stage 2 | Cellular H2-O2-Ar detonation, cell size against [Deiterding 2011](#ref-deiterding-2011). 3D DMR-type shock reflection. Cost against uniform fine at equal accuracy, against section 9's model | 8-12 |
| 4 | Optional: anisotropic quads, hexes, and prisms (in-plane first); octree leaves on the patch path (#1355); refined solids (#437); output-targeted criteria | eigenvalue stability on anisotropic children; BL profiles; patch path bitwise against the unstructured path | 4-8 |

Risks:

- **TENO-E at level jumps.**
    - Fine cells next to coarse ones may break the Lebesgue bound or the
      metric cut-off.
    - Stage 1's eigenvalue tests find this before anything dynamic is built.
    - Mitigations: size-normalized candidate ranking; order reduction in the
      one fine layer at a jump.
- **Pyramids** (#236) and **jittered prisms** (#229) needed fixes before;
  refinement adds more of both, so each gets its own stability test in 1b.
- **The rebuild may not reach 2 us per cell.** Then stage 3 is not built,
  and stages 1-2 plus the moving frame cover the use cases.

## 12. Alternatives considered and recommendation

| Alternative | For | Against |
|---|---|---|
| **A. No AMR: static refinement (Gmsh size fields) + scaling** | No solver complexity. 3D weak scaling at 98.5% on 8 and 14 A100s. Covers stationary flames, jets, wakes, and boundary layers | Moving fronts in large domains need uniform fine spacing: 3-20x the cost (section 9) |
| **B. Frame moving with the front + static refinement** | Steady propagating detonations and flames stay in a short refined domain with existing BCs | Only steady propagation: not DDT, reflections, blasts, or ignition |
| **C. Restart-time adaptation only** (stage 1) | Most of the machinery at low risk; solution-adaptive meshes for quasi-steady problems | Fronts must be slow compared with a restart cycle |
| **D. Remeshing (MMG/ParMmg) + conservative remap (#323)** | Anisotropic metric meshes ([Alauzet & Loseille 2016](#ref-alauzet-2016)); remap exists | Tetrahedra only; a full setup per remesh; supermesh remap; no coarsening by restriction |
| **E. Conforming red-green or bisection** | No hanging faces | See section 1.1 |
| **F. p4est / t8code** | Mature balance, ghost, and SFC algorithms; t8code has hybrid elements | GPL-2.0 against Apache-2.0; host only; the stencil, determinism, and GPU work stays ours. Their algorithms are reused, not their code |
| **G. Block-structured AMR (AMReX/PeleC)** | Mature and GPU-ready, with subcycling | Cartesian with embedded boundaries: a different code |
| **H. Subcycling** | Saves coarse-level steps | Rejected (section 6) |
| **I. Voronoi re-tessellation** (#439 stage 4) | Near-isotropic convex cells with smooth grading, no hanging faces; refinement by inserting seeds | Needs #439 stages 1-3 (polyhedral TENO-E, the generator, walls) first; every re-tessellated cell is a new shape and a remap target; no tree for coarsening or ids |

**Recommendation.**

1. **Finish stage 0's remaining parts**: split faces, distributed face
   tables (with #484), and incremental packing.
2. **Then stage 1** on quads and hexahedra. It delivers static and
   restart-time adaptation, and settles the one real numerical risk: TENO-E
   stability at 2:1 interfaces. Stage 1b adds the other types.
3. **Stage 2** when a flame, LES, or blast case needs a mesh that follows
   its front. It measures `c_m`.
4. **Stage 3 only if** stage 2's measurements show a path to the 2 us per
   cell gate and a moving-front science case (DDT, detonation reflection,
   blasts) needs it. Until then, use alternatives A and B for moving fronts.
5. **Route (b) of #161** stays with #439: once Voronoi meshes run, their
   adaptivity reuses this note's criteria, prolongation (remap), step-graph
   handling, and key-order partition.

## Open questions

1. Gate: is about 2 us per cell of the rank for the per-adaptation rebuild
   the right bar for fast fronts, or is section 9's 3x with a full rebuild
   already enough to build stage 3?
2. Species prolongation (section 5): `rho = sum rho Y_k` with linear
   species, or high-order `rho` with separately limited `Y`, which conserves
   `rho` but `rho Y_k` only to the limiter's accuracy.
3. Key width: 64-bit (6 levels over 2^40 roots) or 128-bit from the start.
4. LES: allow different levels in turbulent regions, or only static
   regions there (section 8)?
5. Partition of adapted runs: key order (Hilbert-like, 86% weak scaling on
   boxes against multi-jagged's 91%) or weighted multi-jagged with families
   kept together; to measure with #1876.
6. Walls: refine body-fitted input meshes (this note), or also clip
   octree cells at walls as #161 suggests? Clipped cells are polyhedra and
   share their open problem, TENO-E on cut cells, with #439.
7. Edge balance in 3D: required here for stencil locality. Is face-only
   balance worth measuring?

## References

DOIs checked against Crossref. Entries move to [references.md](../references.md)
with the stage that implements them.

- <a id="ref-alauzet-2016"></a>Alauzet & Loseille 2016, *Comput.-Aided Des.* 72, 13. [doi:10.1016/j.cad.2015.09.005](https://doi.org/10.1016/j.cad.2015.09.005)
- <a id="ref-berger-colella-1989"></a>Berger & Colella 1989, *J. Comput. Phys.* 82, 64. [doi:10.1016/0021-9991(89)90035-1](https://doi.org/10.1016/0021-9991%2889%2990035-1)
- <a id="ref-berger-oliger-1984"></a>Berger & Oliger 1984, *J. Comput. Phys.* 53, 484. [doi:10.1016/0021-9991(84)90073-1](https://doi.org/10.1016/0021-9991%2884%2990073-1)
- <a id="ref-bey-1995"></a>Bey 1995, *Computing* 55, 355. [doi:10.1007/BF02238487](https://doi.org/10.1007/BF02238487)
- <a id="ref-burstedde-2011"></a>Burstedde, Wilcox & Ghattas 2011, *SIAM J. Sci. Comput.* 33, 1103 (p4est). [doi:10.1137/100791634](https://doi.org/10.1137/100791634)
- <a id="ref-burstedde-holke-2016"></a>Burstedde & Holke 2016, *SIAM J. Sci. Comput.* 38, C471. [doi:10.1137/15M1040049](https://doi.org/10.1137/15M1040049)
- <a id="ref-cohen-2003"></a>Cohen, Kaber, Müller & Postel 2003, *Math. Comp.* 72, 183. [doi:10.1090/S0025-5718-01-01391-6](https://doi.org/10.1090/S0025-5718-01-01391-6)
- <a id="ref-dapogny-2014"></a>Dapogny, Dobrzynski & Frey 2014, *J. Comput. Phys.* 262, 358. [doi:10.1016/j.jcp.2014.01.005](https://doi.org/10.1016/j.jcp.2014.01.005)
- <a id="ref-deiterding-2011"></a>Deiterding 2011, *J. Combust.* 2011, 738969. [doi:10.1155/2011/738969](https://doi.org/10.1155/2011/738969)
- <a id="ref-dumbser-2013"></a>Dumbser, Zanotti, Hidalgo & Balsara 2013, *J. Comput. Phys.* 248, 257. [doi:10.1016/j.jcp.2013.04.017](https://doi.org/10.1016/j.jcp.2013.04.017)
- <a id="ref-gamezo-2008"></a>Gamezo, Ogawa & Oran 2008, *Combust. Flame* 155, 302 (DDT with cell-based AMR). [doi:10.1016/j.combustflame.2008.06.004](https://doi.org/10.1016/j.combustflame.2008.06.004)
- <a id="ref-ghosal-moin-1995"></a>Ghosal & Moin 1995, *J. Comput. Phys.* 118, 24. [doi:10.1006/jcph.1995.1077](https://doi.org/10.1006/jcph.1995.1077)
- <a id="ref-harten-1995"></a>Harten 1995, *Comm. Pure Appl. Math.* 48, 1305. [doi:10.1002/cpa.3160481201](https://doi.org/10.1002/cpa.3160481201)
- <a id="ref-henry-de-frahan-2023"></a>Henry de Frahan et al. 2023, *Int. J. High Perform. Comput. Appl.* 37, 115 (PeleC). [doi:10.1177/10943420221121151](https://doi.org/10.1177/10943420221121151)
- <a id="ref-holke-2021"></a>Holke, Knapp & Burstedde 2021, *SIAM J. Sci. Comput.* 43, C359 (t8code hybrid forests). [doi:10.1137/20M1383033](https://doi.org/10.1137/20M1383033)
- <a id="ref-ivan-groth-2014"></a>Ivan & Groth 2014, *J. Comput. Phys.* 257, 830. [doi:10.1016/j.jcp.2013.09.045](https://doi.org/10.1016/j.jcp.2013.09.045)
- <a id="ref-khokhlov-1998"></a>Khokhlov 1998, *J. Comput. Phys.* 143, 519. [doi:10.1006/jcph.1998.9998](https://doi.org/10.1006/jcph.1998.9998)
- <a id="ref-lohner-1987"></a>Löhner 1987, *Comput. Methods Appl. Mech. Eng.* 61, 323. [doi:10.1016/0045-7825(87)90098-3](https://doi.org/10.1016/0045-7825%2887%2990098-3)
- <a id="ref-persson-2006"></a>Persson & Peraire 2006, AIAA Paper 2006-112. [doi:10.2514/6.2006-112](https://doi.org/10.2514/6.2006-112)
- <a id="ref-rivara-1984"></a>Rivara 1984, *Int. J. Numer. Methods Eng.* 20, 745. [doi:10.1002/nme.1620200412](https://doi.org/10.1002/nme.1620200412)
- <a id="ref-stevenson-2008"></a>Stevenson 2008, *Math. Comp.* 77, 227. [doi:10.1090/S0025-5718-07-01959-X](https://doi.org/10.1090/S0025-5718-07-01959-X)
- <a id="ref-vanella-2008"></a>Vanella, Piomelli & Balaras 2008, *J. Turbul.* 9, N32. [doi:10.1080/14685240802446737](https://doi.org/10.1080/14685240802446737)
- <a id="ref-venditti-2002"></a>Venditti & Darmofal 2002, *J. Comput. Phys.* 176, 40. [doi:10.1006/jcph.2001.6967](https://doi.org/10.1006/jcph.2001.6967)
- <a id="ref-zhang-2019"></a>Zhang et al. 2019, *J. Open Source Softw.* 4, 1370 (AMReX). [doi:10.21105/joss.01370](https://doi.org/10.21105/joss.01370)
