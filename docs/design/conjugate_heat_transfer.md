# Conjugate heat transfer

Status: design (#437). Nothing is implemented yet. Recommendations are marked
**Decision**, and the alternatives considered are listed with each. Items
marked **Open** need the maintainer's choice before implementation starts.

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
| 1 | Where solid cells live | **Open**: A (split locally after partitioning the whole mesh) or B (separate solid mesh, partitioned on its own). B is recommended. |
| 2 | Fluid side of the interface | An isothermal wall with its own temperature on each face, set each stage by a flux-continuity kernel |
| 3 | Time coupling | **Open**: (a) once per fluid step, or (b) once per stage. (a) is recommended. |
| 4 | Solid time integrator | Implicit: backward Euler, or BDF2 (the default) |
| 5 | Linear solver | **Open**: PCG on a compact operator with deferred correction (recommended), or matrix-free GMRES on the full operator |
| 6 | Quasi-steady solids | `heat_capacity_scale`, a documented accelerated mode that keeps the steady state exact |
| 7 | Input | A `[[solids]]` table per zone, `[[materials]]`, external solid boundaries in `[[boundaries]]` |

## 1. Where solid cells live (decision 1, open)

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

**Recommendation: B.** The interface exchange is small. Load balance and an
untouched fluid path matter more. A can be reached from B later by
co-locating the partitions, while B cannot easily be reached from A.

## 2. The fluid side (decision 2)

Each interface face is a `WALL_ISOTHERMAL` face with its own boundary
condition, using the existing per-face boundary mechanism (`field_faces`).
Before each RHS evaluation, a kernel sets the face's wall temperature from
continuity of the two-point flux:

$$T_w = \frac{(k_f/d_f)\,T_f + (k_s/d_s)\,T_s}{k_f/d_f + k_s/d_s},$$

Here $T_f$ and $T_s$ are reconstructed at the face (cell value plus the LSQ
gradient times the offset), and $d$ is the normal distance from the
reconstruction point. Everything downstream already handles isothermal walls:
the viscous flux, mixtures (#351), wall models (#256/#426), forces, probes,
and the boundary-data probes (#318). They need no changes. The heat flux that
the fluid actually computes on that face, $q_f$ (with its gradient
correction, or the wall model's $q_w$), is what the solid receives. The
coupling is therefore conservative by construction, whatever the fluid's
reconstruction. Continuity of the two-point part makes this a Robin-type
coupling, and avoids the instability of Dirichlet-Neumann partitioning when
$k_f/d_f \gtrsim k_s/d_s$.

## 3. Time coupling (decision 3, open)

The fluid is explicit with step $\Delta t$ and stage weights $b_i$, which
`ConservationLedger::stage_weights` already extracts. In each stage, the
interface kernel uses the fluid's stage state and the solid temperature from
the start of the step, and records $q_{f,i}$ on each face.

**(a) Once per fluid step (recommended).** After the fluid step, the solid
takes one implicit step of $\Delta t$ with Neumann data
$\bar q = \sum_i b_i q_{f,i}$ on its interface faces. The energy is then
exactly what the fluid lost, so the coupling is conservative to round-off,
with one linear solve per step. The solid's interface temperature lags by
less than one step, which makes the coupling first order in time. Because the
explicit fluid step is tiny compared with any solid time scale, this error is
negligible in practice. The convergence study in section 8 measures it.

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

## 5. Linear solver (decision 5, open)

The operator is $M/\Delta t + K(T)$, with $K$ the FV diffusion operator. A
temperature-dependent $k$ is lagged, with an optional Picard iteration.

**PCG on a compact operator (recommended).** Assemble the two-point
(orthogonal) part of $K$, which is symmetric positive definite, in CSR on the
device. Treat the non-orthogonal and curved-face corrections, which use the
LSQ gradient, explicitly from the latest iterate (deferred correction). This
keeps second order on skewed meshes at steady state, and in time with one
correction sweep. Use a Jacobi preconditioner, or Chebyshev-Jacobi for large
solids. Each solve has fixed work per iteration: a halo exchange on the solid
plan and two reductions, using the existing deterministic sums so results
stay bitwise across rank counts.

**Matrix-free GMRES on the full operator.** This reuses the high-order
gradient machinery exactly, and needs no deferred correction. It is not
symmetric, has more reductions per iteration, needs more memory for the
Krylov basis, and its preconditioning is harder.

**Graph capture** (either solver): a fixed iteration count is capturable
everywhere. A tolerance with a convergence check needs a CUDA conditional
while-node (CUDA only) or a host sync per solve. **Proposal:** a tolerance
by default, run outside the captured fluid step. With coupling (a) the solid
step happens once per fluid step after the captured graph, so it costs one
host check per step. `solid.iterations = N` turns on a fixed-count captured
mode.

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

[[boundaries]]                 # external solid faces; interfaces need no entry
name = "liner_outer"
type = "convective"            # fixed_temperature, heat_flux, convective (h, T_inf), adiabatic
heat_transfer_coefficient = 50.0
ambient_temperature = 300.0
```

All keys are read through `Input`, added to docs/input.md and the key catalog,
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
