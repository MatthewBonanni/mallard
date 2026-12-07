# Conjugate heat transfer

Status: implemented (#437), stages 1 to 3, curved interfaces (#1757), and the heated-cylinder validation
(`examples/heated_cylinder`, #1756). Not yet: ledger terms, probes and
region snapshots in solids, sources over regions (they are per solid zone),
and the Luikov and flame-quenching validations. Decisions are marked **Decision**, and the alternatives
considered are kept with each, so a decision can still be revisited.

Conjugate heat transfer (CHT) solves heat conduction in solid regions and
couples it to the flow at the walls they share. Typical cases are turbine
blades, combustor liners, and flame-wall interaction with a finite wall. In
the solid, Mallard solves

$$\rho c\,\frac{\partial T}{\partial t} = \nabla\cdot(k\nabla T) + \dot q,$$

with $\rho$, $c$ and $k$ given per material ($k$ constant, a polynomial in
$T$, or a table), and an optional volumetric source $\dot q$ on regions or
cell zones. At a fluid-solid interface the temperature and the normal heat
flux are continuous. The interface is conservative: the energy that leaves
the fluid over a step is exactly the energy the solid receives.

## Goals

- **One input, any mesh with zones.** Solid zones are cell zones of the case
  mesh: Gmsh volume physical groups, CGNS families, Fluent cell zones, or
  OpenFOAM `cellZones`. All four readers already fill `Mesh::h_cell_zone`, it
  survives distribution and the mesh cache, and regions can already select a
  zone by name.
- **Conservative coupling, checked by the ledger** (#469): the interface
  heat flow becomes a ledger term on both sides.
- **The solid never limits the flow step.** Conduction in the solid is
  implicit (maintainer decision, 2026-10-27); the gas stays explicit.
- **Accuracy**: second order in space on curved, mixed meshes in the solid,
  verified against exact solutions. The fluid keeps its own order.
- **GPUs, MPI, graphs**: device kernels throughout, deterministic sums, and
  results bitwise independent of the rank count.
- **No change without solids.** Runs without a `[[solids]]` entry are
  byte-identical to main, and pay nothing.

## Non-goals (for now)

- Non-matching fluid and solid meshes, including solids read from a separate
  file with interpolation at the interface. Section 1 keeps the data
  structures ready for this.
- Radiation inside the solid, and contact resistance between two solids.
  Contact resistance is a small follow-up once solid-solid interfaces exist.
- Moving or deforming solids.

## Summary of decisions

| # | Question | Decision |
|---|---|---|
| 1 | Where solid cells live | B: a separate solid mesh, split from the case mesh before partitioning and partitioned on its own |
| 2 | Fluid side of the interface | An isothermal wall with its own temperature on each face, set each stage by a flux-continuity kernel |
| 3 | Time coupling | (a): one implicit solid step per fluid step, fed the stage-weighted heat flow the fluid computed |
| 4 | Solid time integrator | Implicit: BDF2 (the default, variable step) or backward Euler |
| 5 | Linear solver | Jacobi-preconditioned CG on the compact two-point operator, non-orthogonal parts deferred; a residual tolerance outside the step graph, or a fixed iteration count inside it |
| 6 | Quasi-steady solids | `heat_capacity_scale`, a documented accelerated mode that keeps the steady state exact |
| 7 | Input | `[[materials]]`, a `[[solids]]` entry per cell zone, `[[solid_boundaries]]` for the solids' outer faces |

## 1. Where solid cells live (decision 1)

Interior faces between two zones are plain interior faces today, with no face
zone. Both options below find the interface as the faces whose two cells have
different zone kinds. That also covers Fluent's coupled wall/shadow pairs,
which the reader already turns into interior faces.

**A. Partition the whole mesh, then split each rank's local mesh.** Each
rank's local mesh is restricted to its fluid cells. This uses a variant of
`restrict_local_mesh`, the routine the halo trim already uses, except that it
may drop owned cells. The interface faces become boundary faces of an
interface zone, and the solid cells become a second local mesh on the same
rank.

- Pros: an interface face and its two cells are always on the same rank, so
  the coupling needs no communication of its own. One partitioner run and one
  set of global ids.
- Cons: the partitioner balances the sum of fluid and solid cells. A solid
  cell costs maybe 1-10% of a fluid cell, so a rank that holds a thick wall
  idles in every fluid stage. Fixing that needs two-constraint partitioning,
  which the in-house partitioner, ParMETIS and KaMinPar support unevenly.
  Global numbering in output and restarts is shared and has gaps on both
  sides. Every fluid setup path (stencils, TENO, statistics, output) must
  accept a mesh whose global ids are not contiguous.

**B. A separate solid mesh.** The global (or chunk-read) mesh is split into a
fluid mesh and a solid mesh before partitioning. Each gets its own interface
boundary zone, `<solid>/interface`, and a global map pairing each fluid
interface face with its solid face. Each mesh then goes through the normal
pipeline independently. The fluid sees a mesh with one more boundary zone. The
solid gets its own `Distribution`, halo plan and partition, balanced on its
own cells.

- Pros: the fluid code path is unchanged apart from one boundary condition,
  which makes "features must be ignorable" structural. Both meshes are load
  balanced. The fluid output and restart layout is unchanged, and the solid
  writes its own block. This is the same structure that non-matching or
  separate-file solids need later.
- Cons: the coupling exchanges two numbers per interface face per stage
  between the rank that owns the fluid face and the rank that owns the solid
  face. A sparse neighbor exchange is set up once; it is face-sized, not
  cell-sized. With NCCL it can be captured in the step graph, while with
  host MPI it is one more uncaptured exchange, like the halo. The parallel
  reader (`read_parallel`) must split chunks by zone.

**Decision: B.** The interface exchange is small. Load balance and an
untouched fluid path matter more. A can be reached from B later by
co-locating the partitions, while B cannot easily be reached from A.

## 2. The fluid side (decision 2)

Each interface face is a `WALL_ISOTHERMAL` face with its own boundary
condition, using the existing per-face boundary mechanism (`field_faces`).
Before each RHS evaluation, a kernel sets the face's wall temperature from
continuity of the two-point flux:

$$T_w = \frac{(k_f/d_f)\,T_f + (k_s/d_s)\,T_s}{k_f/d_f + k_s/d_s},$$

Here $T_f$ is the fluid cell's temperature at the stage, with the molecular
conductivity $k_f$ at that temperature and $d_f$ the normal distance from the
cell's centroid to the face. $T_s$ is the solid cell's temperature moved
along the face by its gradient to the foot of the face's normal, and
$k_s/d_s$ its conductance. The solid's two numbers per face are fixed over a
fluid step and sent once per step; the kernel runs after the halo exchange,
on the faces of owned and halo cells alike, so every rank sets the same $T_w$
on a face and the run stays bitwise independent of the rank count. Everything downstream already handles isothermal walls:
the viscous flux, mixtures (#351), wall models (#256/#426), forces, probes,
and the boundary-data probes (#318). They need no changes. The heat flow that
the fluid actually computes on that face, the energy component of its face
flux (with its gradient correction, or the wall model's $q_w$), is what the
solid receives. The
coupling is therefore conservative by construction, whatever the fluid's
reconstruction. Continuity of the two-point part makes this a Robin-type
coupling, and avoids the instability of Dirichlet-Neumann partitioning when
$k_f/d_f \gtrsim k_s/d_s$.

### Curved interfaces

The interface faces are interior faces of the case's mesh, which carry no
high-order data of their own, so a curved interface comes from a boundary
zone of the file named `solid_interface` (its high-order elements, or a
`[[mesh.curved]]` projection). `split_block` keeps that zone's faces, with
their high-order nodes, in both blocks, where the meshes built from them put
them in the interface zone they create anyway. The curved surfaces of each
side are gathered from its block, which names every zone of the file, so a
`[[mesh.curved]]` entry for a zone of one side alone is valid on both, and
both meshes get `Mesh::apply_curved` with the same faces. The interface is
then the same curve to both: the two sides' cells tile the domain exactly
(in the annulus test, on 48 cells around, the solid ring's area to 1e-12
where straight solid faces lose 2.9e-3 of it), and in 3D the curved faces'
area vectors, exact for their edges, are the same on both sides. Pairing is
by corner coordinates, which curving does not move. The two-point fluxes of
both sides keep the flat face centroid and the area vector, as the flow's
viscous fluxes do, which is second order on curved faces (1.91 between 24
and 48 cells around in the annulus test).

Two details keep distributed runs the serial run bit for bit. The solids'
halo cells take their owners' centroids and volumes, as the flow's do,
because a halo cell may lack the curved face that curves it. And a serial
split numbers each side's nodes in the file's order, not in the order its
cells reach them, because the curved geometry orients each curved edge by
comparing its nodes' ids, and a distributed split keeps the file's ids.

A face of the file's `solid_interface` zone that is not between flow and
solid is reported by the pairing (a face between the flow and no solid) or,
between two cells of one side, by the mesh.

## 3. Time coupling (decision 3)

The fluid is explicit with step $\Delta t$ and stage weights $b_i$, which
`ConservationLedger::stage_weights` already extracts. In each stage, the
interface kernel uses the fluid's stage state and the solid temperature from
the start of the step, and records $q_{f,i}$ on each face.

**(a) Once per fluid step (decision).** After the fluid step, the solid
takes one implicit step of $\Delta t$ with Neumann data
$\bar q = \sum_i b_i q_{f,i}$ on its interface faces. The energy is then
exactly what the fluid lost, so the coupling is conservative to round-off,
with one linear solve per step. The solid's interface temperature lags by
less than one step, which makes the coupling first order in time. Because the
explicit fluid step is tiny compared with any solid time scale, this error is
negligible in practice. The convergence study in section 8 measures it. In the
composite-wall case of `test/conjugate_test.cpp` (gas and solid halves of a
strip, 8 cells across, halfway to steady state) the heat that entered the solid
changes by $3.2\times10^{-5}$ of $0.0586$ with a time step four times smaller,
and by $2.5\times10^{-4}$ with a mesh twice as fine: the lag is about an
eighth of the spatial error.

**(b) Once per stage.** The solid is advanced to each stage time, so the
fluid always sees a current $T_s$. This makes the coupling high order in
time, at 3-5 linear solves per step. The implicit stage solutions must also
match the explicit tableau to keep conservation exact (an IMEX pair), which
fixes the solid integrator to the fluid's choice of method.

## 4. Solid time integration (decision 4)

Is implicit time stepping needed for stability? The explicit limit is
$\Delta t_s \approx \Delta x_s^2/(2d\,\alpha)$. For steel ($\alpha \approx
4\times10^{-6}$ m²/s) with 0.1 mm cells, this is about 0.4 ms. The acoustic
limit of the gas on the same cells is about 0.25 µs. Explicit conduction would
therefore be stable for most metals and meshes. Implicit time stepping is
still needed:

- for finely meshed or highly conductive solids, such as thin coatings or
  copper at µm cells;
- above all for the accelerated quasi-steady mode (section 6). There, scaling
  the heat capacity down by $10^3$-$10^5$ raises $\alpha$ by the same factor,
  and the explicit limit collapses. Reaching a steady solid temperature, which
  takes seconds of solid time, is the main practical use of CHT.

**Decision:** BDF2 by default, started with backward Euler, with `solid.time_scheme =
"BDF1"` available. Both are L-stable, so stiff modes are damped. BDF2 keeps
second order in time when coupling (a) is replaced by (b). Restarts store the
previous level, which makes a restarted run reproduce an uninterrupted one
bitwise.

## 5. Linear solver (decision 5)

The operator is $M/\Delta t + K(T)$, with $K$ the FV diffusion operator. A
temperature-dependent $k$ is lagged, with an optional Picard iteration.

**PCG on a compact operator (decision).** The two-point (orthogonal) part of
$K$ is symmetric positive definite: its coefficient on face $f$ is
$k_f A_f/d_n$, with $k_f$ the distance-weighted harmonic mean of the two
cells' conductivities, so a wall of two materials is exact. It is applied
matrix-free over the faces of each cell. The non-orthogonal part,
$k_f A_f\,\bar g\cdot(\mathbf n - \mathbf d/d_n)$, is the same split the
fluid's viscous flux makes; it is deferred, evaluated from the LSQ gradient
of the temperature extrapolated to $t^{n+1}$, which keeps second order in
space and time with one solve per step. Across a material interface the
gradient takes the interface temperature from flux continuity instead of the
neighbor cell, so it stays one-sided where the gradient jumps. The
preconditioner is Jacobi. Each iteration does one halo exchange on the solid
plan and two reductions with the existing exact sums (`ExactSums`), so the
result is bitwise independent of the rank count, and its scalars stay on the
device.

**Matrix-free GMRES on the full operator.** This reuses the high-order
gradient machinery exactly, and needs no deferred correction. It is not
symmetric, has more reductions per iteration, needs more memory for the
Krylov basis, and its preconditioning is harder.

**Graph capture** (either solver): a fixed iteration count is capturable
everywhere. A tolerance with a convergence check needs a CUDA conditional
while-node (CUDA only) or a host read per iteration. **Decision:** a
tolerance by default, with the steps on the host (no step queue or graph);
`[solid] iterations = N` runs exactly N iterations, which read nothing on the
host, so the solid step joins the device steps and the step graph.

## 6. Quasi-steady solids (decision 6)

`heat_capacity_scale = s` multiplies $\rho c$ by $s \le 1$. Transients in the
solid run $1/s$ times faster. The steady state is unchanged, because
$\rho c$ does not enter it. The guide documents that solid transients are
then unphysical, and the run log and provenance record the scale.

## 7. Input, output, and infrastructure (decision 7)

```toml
[[materials]]
name = "steel"
density = 7900.0
specific_heat = 500.0
conductivity = 16.0            # or { polynomial = [...] } or { table = "k.csv" }

[[solids]]
zone = "liner"                 # cell zone of the mesh
material = "steel"
initial_temperature = 300.0    # or an expression
# heat_source = { value = "...", where = "region" }   # W/m^3

[[solid_boundaries]]           # the solids' outer faces; interfaces need no entry
name = "liner_outer"
type = "convective"            # fixed_temperature, heat_flux, convective (h, T_inf), adiabatic
heat_transfer_coefficient = 50.0
ambient_temperature = 300.0
```

The solids' outer faces have their own list, so the fluid's `[[boundaries]]`
and its types are unchanged. All keys are read through `Input`, added to docs/input.md and the key catalog,
and cell zones that are not listed in `[[solids]]` stay fluid. Outputs:
`temperature` on solid cells (a separate VTKHDF block), the interface heat
flux and wall temperature as boundary fields, probes in solids, and ledger
terms `interface_heat` on both sides with `solid_energy` (#435/#469).
Restarts write the solid state, plus the BDF2 history.

## 8. Tests and validation

- 1D/2D transient conduction against exact solutions (an erfc half-space and
  a separable 2D mode), with design order of accuracy in space and time on
  mixed and curved meshes.
- MPI: bitwise equality of the solid state between 1 and 3 ranks.
- 1D composite wall (fluid layer and solid layer, steady and transient):
  exact interface temperature and flux, and ledger closure to round-off.
- Flat plate with a conducting wall (Luikov), heated cylinder with a solid
  core against literature Nusselt numbers, and head-on flame quenching on a
  finite wall (extends #381) as examples.
- Without solids: the existing regression suite, byte-identical.

## 9. Stages (native gh stack)

1. Solid zones and implicit conduction: mesh split, materials, external
   boundaries, BDF1/2 and PCG, restarts, output, and the exact-solution and
   order tests. No coupling yet: the solid can run with a still fluid or no
   fluid.
2. Fluid-solid coupling: interface exchange and $T_w$ kernel, the
   conservative flux, ledger terms, and the composite-wall and Luikov
   validations.
3. Sources (`heat_source` on regions), $k(T)$, the accelerated mode, the
   guide, theory chapter, figures, and examples.

## References

- Luikov, A. V. (1974). Conjugate convective heat transfer problems. *Int. J.
  Heat Mass Transfer* 17, 257-265.
- Giles, M. B. (1997). Stability analysis of numerical interface conditions
  in fluid-structure thermal analysis. *Int. J. Numer. Meth. Fluids* 25,
  421-436.
- Duchaine, F. et al. (2009). Analysis of high performance conjugate heat
  transfer with the OpenPALM coupler. *Comput. Sci. Discov.* 2, 015003.
