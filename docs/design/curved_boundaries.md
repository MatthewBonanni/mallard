# Curved high-order boundaries

Status: implemented (#162), 2D and 3D, serial and distributed, CPU and GPU.

A straight-sided cell next to a curved wall misplaces the wall by
`O(h^2 / R)`. That error enters the face quadrature points, the face normals,
the cell volume and centroid, and every moment that TENO-E fits its
polynomials with. At slip walls the polygonal wall also turns the flow at
every node. In the vortex below, orders 3 to 6 with straight walls do not
converge at all (Bassi & Rebay, J. Comput. Phys. 138, 1997, show the same for
DG).

## Goals

- Faces on curved walls follow the true geometry to the order of the scheme:
  face quadrature points, per-point normals and Jacobians, and the volume,
  centroid and moments of every cell touching them.
- Straight-sided meshes stay bitwise identical to main: nothing below runs
  without curved data.
- Any rank count gives bitwise identical geometry, and restarts are exact.
- The TENO setup stays on the device; only the few curved cells are handled on
  the host.

## Geometry sources

1. **High-order Gmsh boundary elements** (`line3`, `line4` in 2D; `triangle6`,
   `triangle9`, `triangle10`, `quadrangle8`, `quadrangle9`, `quadrangle16` in
   3D) in the physical groups. Cells may be of order 1 to 3; only their
   corners are kept, so interior faces are straight unless they share a
   curved edge. High-order edges whose nodes lie on their chord stay straight
   (Gmsh writes planes at the mesh's order too). `mallard mesh convert` keeps
   the high-order boundary faces in the HDF5 file (`boundary/high_order`).
2. **Projection onto a region's surface** for meshes without high-order nodes
   (generated, P1 Gmsh, HDF5): `[[mesh.curved]]` names a zone and a surface
   [region](../guide/geometry.md#regions) (#407; 2D: a curve), the boundary
   of a filled region of primitives, booleans or implicit functions
   (`filled = false`), or in 2D a `circle` or `ellipse`.
   A point of the straight face is projected onto the surface, minus the
   linear interpolant of the corners' own projection offsets, so faces still
   meet at the mesh nodes.

`[mesh] curved_geometry = false` ignores both, for straight-versus-curved
comparisons on the same file.

## Projection onto region surfaces

The filled region that the surface bounds is known by its signed distance,
or for `implicit` regions by any function `phi` negative inside
(`src/common/geometry.h`), on the host; the zone lies on `phi = 0`. The
projection of a point `x` is its closest point `p` on `phi = 0`, with the
Jacobian `dp/dx` that the face map's derivatives need:

- **Closed forms.** `circle` and `disk` (2D), `sphere` and `cylinder`
  without `length` or `inner_radius` (3D), with `filled = false` where they
  are filled and no transforms, are projected
  radially as before regions existed: the same operations on the same
  numbers, so these walls are bitwise unchanged. Everything else, including
  a transformed sphere, takes the general path.
- **Closest-point iterations.** From `p = x`: a Newton step onto the level
  set along the gradient, `-phi g / |g|^2`, plus the tangential part of the
  remaining offset toward `x`. The fixed point is the foot of the normal
  through `x`. The steps stop at round-off (`4 eps (|x| + h)`, `h` the
  face's longest side) or, below `1e-10 h`, once they stop halving, so `p`
  is a smooth function of `x` to round-off; 100 steps or a point farther than
  `h` from `x` is an error naming the zone and the point.
- **Derivatives.** Gradient and Hessian by fourth-order central differences
  of step `1e-2 h`, divided by 4 (up to 4 times) until two gradients agree to
  1e-8, so that stencils do not straddle the creases of booleans and
  polygons. Then `dp/dx = (I + lambda K)^-1 (I - n n^T)`, with `n` the unit
  normal, `lambda = (x - p) . n` and `K = T H T / |g|` the shape operator
  (`T = I - n n^T`). A root where `phi` does not change sign at about
  `|g| h` across `p` (a double root such as `(x^2 + y^2 - 1)^2`) is an error.
- **Corner offsets** of a face and the end offsets of its curved edges are
  projected once, when the face is set up, instead of at every evaluation.

In 2D the surface is the slice `z = 0`, and only `x`, `y` are differenced.

## Representation

Every curved face is a map from its reference element, built from **curved
edges** plus a correction for the face interior:

- 2D: the face is its edge, `x(s)`, `s` in `[-1, 1]`.
- Boundary faces carry their own map: the analytic projection, or edge
  blending plus the interior nodes of the Gmsh element (`triangle10`,
  `quadrangle9`, `quadrangle16`), which reproduces its Lagrange map.
- In 3D a curved boundary face curves its edges, and every face sharing such
  an edge (the side faces of a prism layer, tetrahedra touching the wall
  along an edge, symmetry planes meeting the sphere) is blended from its edges:
  Szabo-Babuska blending on triangles (`x = linear + sum_e lambda_i lambda_j
  q_e(t)`, `t = (1 + lambda_j - lambda_i) / 2`), a Coons patch on
  quadrilaterals. For polynomial edges both are polynomial and reproduce the
  Lagrange element of that order.

The curved boundary faces of the whole mesh form a small table (surface only)
that every rank holds, keyed by sorted global node ids: Gmsh files are read
whole by every rank anyway, and distributed runs allgather it from their
blocks. Each rank evaluates its local faces from it, with the same
operations, so the geometry does not depend on the partition.

## Derived geometry

- **Face quadrature.** The flat rule (Gauss on edges, Dunavant on triangles,
  Gauss tensor on quadrilaterals) is mapped through the face map: point
  `x(xi_q)`, area vector `w_q (x_u x x_v)(xi_q)`. The area vectors are shifted
  by a common vector so that they sum exactly to the face's area vector
  `int n dS = 1/2 closed-integral x x dx`, which is exact for its (curved)
  edges. Every cell then still closes and gas at rest stays at rest to round
  off (without the shift, `|u|` reaches 5e-3 in 20 steps). Per point the
  solver keeps a unit normal and a weight (`face_quad_normals`,
  `face_quad_weights`, also in 2D on curved meshes); the flux kernels and the
  boundary conditions use the point's normal.
- **Face normals and areas** (`face_normals`, `face_area`) remain the area
  vector `int n dS` and its length: unchanged in 2D (the chord), and exact for
  curved edges in 3D. `face_coords` stays the flat centroid.
- **Cells** with a curved face integrate over cones from their vertex average
  to each face (`x = o + tau (x_f(xi) - o)`): the tetrahedra of
  `cell_tetrahedra` for straight faces, and tensor Gauss rules over the curved
  ones. The signed cones are exact for polynomials even where a cell is not
  star-shaped. The volume, centroid, TENO moments (2D: monomial means over the
  rule, which the host computes; 3D: the rows of the device's moment table) and initial averages of curved cells
  come from this rule.

## TENO at curved walls

- **No mirror images across curved walls and symmetry faces.** A reflection
  across the face's plane matches a curved wall only to `O(h^2)`; in the
  vortex below, mirrored stencils do not converge (orders 3-6, errors 1e-2 to
  1e-1). Stencils are one-sided
  there (`curved_mirrors = false`). Curved far fields and inflows keep their
  mirror images: one-sided far fields made the order-5 cylinder's drag noisy
  (high-frequency rms 2.5e-3 against 6e-5).
- **Degree cap near curved walls.** One-sided central fits of degree 4 and 5
  grow in time at curved walls: in the vortex, the density error of orders 5
  and 6 grows exponentially from `t ~ 2` to `6` at every resolution, with
  Lebesgue bounds of 4 or 2, wall-normal-stretched (deeper) stencils, or degree
  4 alike. Cells whose central stencil reaches a curved wall (one of its first
  `ns` candidates has a one-sided wall face) fit degree
  `curved_wall_degree = 3` from that degree's stencil size: stable, with the
  error drifting linearly in time as at orders 3 and 4. Orders 5 and 6 are
  then fourth order at the walls and of their order elsewhere, unless the
  wall cells are constrained (below).

### Constrained central polynomials

`constrained_walls = true` (#297) fits the central polynomial of each cell
with a one-sided curved wall or symmetry face subject to the wall condition
at that face's quadrature points, the boundary-constrained least squares of
Ollivier-Gooch & Van Altena (J. Comput. Phys. 181, 2002). The condition that
is linear in the reconstructed variables is zero normal momentum (velocity,
for mixtures), so the momentum components are fitted together; the free
coefficients are corrected by the residuals of the condition times gains set
up once (theory: [TENO-E](../theory/finite_volume.md#teno-e)). The correction
is a few multiply-adds per wall point in the wall cells only, on every path
that forms the central coefficients; the tables and the cache are unchanged.

The likely reason it stabilizes (measured below, not proven): a one-sided
fit is least determined toward the wall it cannot see past, where its values
are most amplified, and the correction acts along exactly those directions
(the gains carry $(\mathbf{A}^T\mathbf{A})^{-1}$), pinning the normal
momentum at the wall points.

Steady vortex between circular slip walls (`tools/dev/curved_convergence.py`,
Mach 0.5, quadrilaterals, HLLC, SSPRK3, CFL 0.4, t = 12, CPU), density error
against the exact averages (`tools/docs/constrained_walls.py`, whose figures
are in the [guide](../guide/numerics.md#curved-walls)):

| Order | Walls | L1, n_r = 8 / 16 / 32 / 64 | L1 rate (last) | Linf, n_r = 64 | Linf rate |
|---|---|---|---|---|---|
| 5 | degree 3 (default) | 1.3e-5 / 2.8e-7 / 9.5e-9 / 3.2e-10 | 4.90 | 7.4e-9 | 3.95 |
| 5 | degree 3, constrained | 2.9e-6 / 1.4e-7 / 4.7e-9 / 1.5e-10 | 4.95 | 2.6e-9 | 3.92 |
| 5 | full degree, constrained | 1.9e-6 / 4.8e-8 / 8.6e-10 / 1.8e-11 | 5.60 | 4.3e-10 | 4.98 |
| 5 | full degree, free | 8.8e-2 / 2.4e-5 (grows) | - | - | - |
| 6 | degree 3 (default) | 1.3e-5 / 1.6e-6 / 1.2e-8 / 3.8e-10 | 4.92 | 7.3e-9 | 3.65 |
| 6 | degree 3, constrained | 2.9e-6 / 1.4e-7 / 4.8e-9 / 1.4e-10 | 5.04 | 2.6e-9 | 3.94 |
| 6 | full degree, constrained | 1.1e-6 / 2.3e-8 / 2.1e-10 / 1.8e-12 | 6.85 | 6.1e-11 | 5.89 |
| 6 | full degree, free | 6.3e-2 / 4.7e-2 (grows) | - | - | - |

Constrained at the full degree, both orders converge at their order at the
walls too (Linf), with L1 errors at n_r = 64 18 (TENO5) and 210 (TENO6) times
the default's smaller. The constraint alone, at degree 3, roughly halves the error.
Longer, at n_r = 8 and t = 60, TENO5's L1 error is 1.2e-3 by default
(drifting), 9.4e-6 capped and constrained, and 6.1e-6 constrained at the full
degree (TENO6: 3.5e-6). At Mach 0.8 with one wall `wall_adiabatic` (the
`CurvedSolver` test), TENO5 from n_r = 6 to 12 converges at L1 rate 4.26
capped and 5.81 constrained at the full degree.

Choices:

- **Only the wall cells.** Cells whose stencils reach a wall cell, but have no
  wall face of their own, keep free fits: constraining the cells at the wall
  is enough for stability above.
- **Normal momentum only.** It is the one wall condition linear in the
  conservative variables at every wall, slip or no-slip, viscous or not. The
  no-slip condition `m = 0` of viscous walls, and the wall temperature of
  isothermal ones, are not imposed; walls moving with a velocity other than
  zero are left unconstrained (their normal momentum is not linear in the
  state).
- **The central polynomial only.** Troubled cells select sector stencils per
  characteristic variable, which the condition does not reach.
- **Off by default**, with `curved_wall_degree = 3`, until 3D and viscous
  cases have been run with it.

## Validation

### Steady vortex between circular walls

`tools/dev/curved_convergence.py`: the irrotational vortex `u_theta = M / r` in
the annulus `1 <= r <= 1.384` (`M` at the inner wall), an exact steady Euler
solution, with slip walls (`symmetry`) on both circles and no other boundary.
Quadrilateral O-grids of `n_r x 16 n_r` cells (triangles: each split in two),
HLLC, SSPRK3, CFL 0.4, from the exact cell averages to `t = 12`. Density
error against the exact averages at `t = 12`, A100.

Subsonic (`M = 0.5`), quadrilaterals:

| Order | Walls | L1, n_r = 8 / 16 / 32 / 64 | L1 rate (last) | Linf, n_r = 64 | Linf rate |
|---|---|---|---|---|---|
| 3 | straight | 1.8e-2 / 9.0e-3 / 4.4e-3 / 2.5e-5 | erratic | 5.9e-4 | - |
| 3 | curved | 3.9e-5 / 3.5e-6 / 3.4e-7 / 4.2e-8 | 3.03 | 3.6e-7 | 2.86 |
| 4 | straight | 1.0e-1 / 6.9e-2 / 7.9e-2 / 7.8e-2 | 0.0 | 6.2e-1 | - |
| 4 | curved | 1.3e-5 / 1.1e-6 / 1.0e-8 / 3.5e-10 | 4.89 | 8.2e-9 | 3.99 |
| 5 | straight | 6.6e-2 / 7.2e-2 / 6.7e-2 / 4.8e-2 | 0.5 | 5.2e-1 | - |
| 5 | curved | 1.3e-5 / 2.8e-7 / 9.5e-9 / 3.2e-10 | 4.90 | 7.4e-9 | 3.95 |
| 6 | straight | 1.1e-1 / 7.3e-2 / 4.3e-2 / 2.0e-2 | 1.1 | 3.8e-1 | - |
| 6 | curved | 1.3e-5 / 1.6e-6 / 1.2e-8 / 3.8e-10 | 4.92 | 7.3e-9 | 3.65 |

Triangles, curved walls (straight walls do not converge, L1 2e-2 to 6e-2 at
`n_r = 64`): L1 rates 3.45, 4.38, 4.91, 4.91 for orders 3-6 (Linf 2.95,
3.94, 3.94, 3.96), L1 at `n_r = 64` 9.4e-9, 1.8e-10, 1.0e-10, 9.9e-11.

Supersonic (`M = 2.25`, quadrilaterals): straight walls shed waves at every
node and do not converge (L1 0.05 to 0.26). Curved: L1 rates 3.64, 4.86, 5.00,
5.57 for orders 3-6 (Linf 2.80, 3.99, 4.07, 4.18), L1 at `n_r = 64` 7.7e-6,
1.5e-7, 1.0e-7, 1.0e-7.

The same circles projected by closest-point iterations (`--geometry
curved_general`: the inner wall an `implicit` circle, the outer one an
`ellipse` of equal semi-axes) give the closed form's errors to 3e-10 relative
(L1, orders 3-6, `n_r` = 4, 8, 16, `M = 2.25`), and the closed form itself
is bitwise unchanged by #407. Ellipses, ellipsoids, tori, cones, unions and
implicit surfaces are checked in `test/curved_test.cpp` and
`test/curved3d_test.cpp`: closest points and their Jacobians, exact areas,
volumes and centroids of the curved cells, and TENO wall values at the design
order on ellipses (2D) and ellipsoids (3D) as on circles and spheres.

P3 walls from the Gmsh file (`line4`) match the projected walls to three
digits at every level. With mirror images across the curved walls
(`curved_mirrors = true`), orders 3-6 do not converge (L1 1e-2 to 1e-1).

### Cylinder at Re = 100

`examples/cylinder` (Mach 0.2), t = 60-160, walls and far field curved:

| Mesh | Order | Walls | St | mean Cd | Cl' |
|---|---|---|---|---|---|
| 128 x 64 | 3 | straight | 0.1633 | 1.3671 | 0.335 |
| 128 x 64 | 3 | curved | 0.1633 | 1.3643 | 0.337 |
| 128 x 64 | 5 | straight | 0.1647 | 1.3698 | 0.335 |
| 128 x 64 | 5 | curved | 0.1647 | 1.3656 | 0.333 |
| 384 x 128 | 3 | straight | 0.1648 | 1.3637 | 0.334 |
| 384 x 128 | 3 | curved | 0.1648 | 1.3629 | 0.335 |
| 384 x 128 | 5 | straight | (noise) | 1.349 | 2.76 |
| 384 x 128 | 5 | curved | 0.1648 | 1.3614 | 0.331 |

At Re = 100 the viscous layer is resolved by many cells, so curving the wall
moves the drag by 0.1-0.3% (toward the incompressible 1.33-1.35). On the fine
mesh, order 5 with straight walls is unstable (drag fluctuations of ±2.9);
with curved walls it runs. These runs once left order 5 a residual drag noise
of rms 7e-4 from an odd-even mode of the far field's outermost ring. The
mode is gone on main (#427). The 2D mirror-image rules and ranking metric of
#434, which came after those runs, are the likely cause; this was not
bisected. Rerun at t = 0-160 (`farfield` condition, both circles curved,
`make_cylinder_mesh.py --order 2`):

| Order | St | mean Cd | Cl' | Cd minus its 1-time-unit moving mean, rms |
|---|---|---|---|---|
| 3 | 0.1647 | 1.3629 | 0.334 | 5.3e-5 |
| 5 | 0.1649 | 1.3627 | 0.334 | 5.9e-5 |

The far field's outermost ring is as smooth at order 5 as at order 3: the
sign-alternating part of its pressure's second difference, averaged over 9
faces, stays below 7e-5 of the dynamic pressure up to t = 90, at both orders.
Both then reach 5e-4 to 1.5e-3 where the wake leaves through the outflow.

### Mach 3 sphere

`examples/sphere_mach3` (Euler, Mach 3, `make_sphere_mesh.py` resolution,
810k tetrahedra) in a quarter box instead of the quarter cylinder, whose
faceted lateral far field exceeded the 3D setup's former limit of 32 mirror
planes per stencil search (#388), at t = 3:

| Scheme | Walls | Delta / R (Billig 0.205) | Cd (pressure) |
|---|---|---|---|
| MUSCL | straight | 0.2211 | 0.9716 |
| MUSCL | curved | 0.2212 | 0.9720 |
| TENO5, bound-preserving | curved | 0.2213 | 0.9790 |

With 0.02 D cells on the wall the facets sit 1e-4 D inside the sphere, so the
standoff does not move. TENO5 with straight walls could not run here then:
the sphere's facets are mirror planes of their own, beyond that limit.

## Alternatives considered

- **Fully isoparametric cells** (curved interior faces from the Gmsh cell
  nodes). Interior curvature does not change the accuracy of a finite volume
  scheme, which only needs a consistent partition of the true domain, and
  would need per-point normals on every face.
- **Curved quadrature points only** (straight volumes and moments). The
  `O(h^2)` volume and centroid errors of the boundary cells still cap the
  order (the reconstruction test's straight-geometry case: second order).
- **Normal correction only** (Krivodonova & Berger, J. Comput. Phys. 211,
  2006: straight faces with the exact wall normal at the quadrature points).
  Cheap and enough for slip walls in DG, but the cell moments of a finite
  volume reconstruction stay wrong.
- **CAD projection** (OpenCASCADE). A heavy dependency; Gmsh already projects
  its high-order nodes onto the CAD model.

## Limitations

- Orders 5 and 6 are fourth order at curved walls by default (degree cap,
  above); `constrained_walls = true` with `curved_wall_degree = 5` keeps their
  order.
- A face that spans a crease of a region's surface (a box's edge, where the
  members of a union meet) is curved onto one side of it; zones should meet
  at creases.
- An edge shared by two different analytic shapes takes the first shape's
  curve; the other face's own projection then differs along that edge (the
  closure shift keeps every cell closed).
- Every facet of a straight-sided curved boundary with mirror images (a
  faceted far field, or a straight-walled sphere) is a mirror plane of its
  own: stencil searches next to it meet 20-60 planes, and image every visited
  cell across each, which doubles the setup time per cell on the coarse
  `make_sphere_mesh.py` meshes. A 3D search holds at most 255 planes.
