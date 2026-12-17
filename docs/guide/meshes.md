# Meshes

Mallard is a cell-centered finite volume solver for unstructured meshes:
triangles and quadrilaterals in 2D; tetrahedra, hexahedra, prisms and
pyramids in 3D, in any mix. The mesh comes from `[mesh]`: generated boxes for
simple domains, Gmsh files for anything else, and Mallard's HDF5 mesh format
for large distributed runs. Each boundary face belongs to a named **zone**,
which `[[boundaries]]` assigns a condition to.

The spatial dimension is a build option (`-DMallard_DIM=2`, the default, or
`3`): one solver per dimension, `mallard2d` and `mallard3d`, with the same input
keys. `mallard` runs the one a case needs, by its mesh: a mesh file's own
dimension, and for a generated mesh 3D when `[mesh]` sets `Nz` or `Lz` (or a
`[[periodic]]` pair joins `back` and `front`, or the type has 3D cells). `mallard --dim 2|3 -i input.toml`
states it.

## Generated meshes

```toml
[mesh]
type = "cartesian"    # quadrilaterals
Nx = 200              # cells along x
Ny = 100              # cells along y
Lx = 2.0              # the domain is [0, Lx] x [0, Ly]
Ly = 1.0
```

*Used in:*
[`sod`](https://matthewbonanni.github.io/mallard/docs/examples/#sod),
[`shu_osher`](https://matthewbonanni.github.io/mallard/docs/examples/#shu-osher),
[`riemann_2d`](https://matthewbonanni.github.io/mallard/docs/examples/#riemann-2d),
[`riemann_2d_quads`](https://matthewbonanni.github.io/mallard/docs/examples/#riemann-2d-quads),
[`double_mach`](https://matthewbonanni.github.io/mallard/docs/examples/#double-mach)
and [more](https://matthewbonanni.github.io/mallard/docs/examples/).

![The three generated 2D meshes: quadrilaterals, triangles split along the bottom-left to top-right diagonal, and the 8 degree compression ramp](../images/guide/mesh_types_2d-light.svg#gh-light-mode-only)
![The three generated 2D meshes: quadrilaterals, triangles split along the bottom-left to top-right diagonal, and the 8 degree compression ramp](../images/guide/mesh_types_2d-dark.svg#gh-dark-mode-only)

| `type` | Cells |
|---|---|
| `cartesian` | Quadrilaterals (2D) or hexahedra (3D) |
| `cartesian_tri` | Each quadrilateral split into two triangles along its bottom-left to top-right diagonal |
| `wedge` | Quadrilaterals over an 8 degree compression ramp starting at x = 0.5 (the `wedge` example) |
| `cartesian_tet`, `cartesian_prism`, `cartesian_pyramid`, `cartesian_mixed` | 3D only, see below |
| `annulus` | The annulus `r_inner <= r <= r_outer` (default 1, 2) about the z axis, or its sector of `angle` degrees (default 360), of `Ntheta x Nr` quadrilaterals (default 64 x 16); in 3D extruded over `[0, Lz]` into `Nz` layers of hexahedra. Zones `inner`, `outer`, for a sector `start` and `end`, in 3D `back` and `front` |

The zones of a generated mesh are `left` (x = 0), `right` (x = Lx), `bottom`
(y = 0), `top` (y = Ly) and, in 3D, `back` (z = 0) and `front` (z = Lz).

In 3D, the box `[0, Lx] x [0, Ly] x [0, Lz]` is cut into `Nx x Ny x Nz`
blocks, each filled with cells of the chosen type (`cartesian_mixed`:
hexahedra, pyramids and prisms in successive thirds of x):

![The cells of one block of each generated 3D mesh type](../images/guide/mesh_types_3d-light.svg#gh-light-mode-only)
![The cells of one block of each generated 3D mesh type](../images/guide/mesh_types_3d-dark.svg#gh-dark-mode-only)

| Key | Default | Meaning |
|---|---|---|
| `type` | `"file"` | Mesh type, above |
| `Nx`, `Ny`, `Nz` | 100 | Cells (2D) or blocks (3D) along each axis |
| `Lx`, `Ly`, `Lz` | 1.0 | Domain size |
| `stretching` | zeros | One factor per axis clustering nodes toward both ends |

Opposite sides are joined with [`[[periodic]]`](#periodic-boundaries).

### Stretching

```toml
[mesh]
type = "cartesian"
Nx = 64
Ny = 64
Lx = 1.0
Ly = 2.0
stretching = [0.0, 1.7]   # cluster cells toward y = 0 and y = Ly
```

*Used in:*
[`channel_retau180`](https://matthewbonanni.github.io/mallard/docs/examples/#channel-retau180),
[`channel_inflow_retau180`](https://matthewbonanni.github.io/mallard/docs/examples/#channel-inflow-retau180),
[`channel_les`](https://matthewbonanni.github.io/mallard/docs/examples/#channel-les).

`stretching = [beta_x, beta_y]` (three factors in 3D) clusters nodes toward
both ends of each axis with a nonzero factor: node `j` of `N` sits at
`L/2 (1 + tanh(beta (2j/N - 1)) / tanh(beta))`. Wall-bounded flows use it to
resolve both walls of a channel:

```toml
[mesh]
type = "cartesian"
Nx = 192
Ny = 96
Nz = 128
Lx = 12.566370614359172
Ly = 2.0
Lz = 4.1887902047863905
stretching = [0.0, 1.7, 0.0]   # cells at the walls ~8x thinner than at the center

[[periodic]]
zones = ["left", "right"]

[[periodic]]
zones = ["back", "front"]
```

![Uniform and stretched node spacing across a channel](../images/guide/stretching-light.svg#gh-light-mode-only)
![Uniform and stretched node spacing across a channel](../images/guide/stretching-dark.svg#gh-dark-mode-only)

## Periodic boundaries

```toml
[mesh]
type = "cartesian"
Nx = 64
Ny = 64

[[periodic]]
zones = ["left", "right"]     # joined; the mesh gives the translation, [Lx, 0]
```

*Used in:*
[`rotational_sector`](https://matthewbonanni.github.io/mallard/docs/examples/#rotational-sector),
[`turbulent_hot_spot_2d`](https://matthewbonanni.github.io/mallard/docs/examples/#turbulent-hot-spot-2d),
[`poiseuille_pipe`](https://matthewbonanni.github.io/mallard/docs/examples/#poiseuille-pipe),
[`moving_heaters`](https://matthewbonanni.github.io/mallard/docs/examples/#moving-heaters),
[`vortex_ring_3d`](https://matthewbonanni.github.io/mallard/docs/examples/#vortex-ring-3d)
and [more](https://matthewbonanni.github.io/mallard/docs/examples/).

Periodic boundaries join two zones into interior faces: every scheme sees the
seam as the inside of the domain, and the zones disappear from
`[[boundaries]]` (a fully periodic box needs no `[[boundaries]]` at all).

![A periodic seam: the cells of zone A are translated next to zone B, so the faces of the seam become interior faces](../images/guide/periodic-light.svg#gh-light-mode-only)
![A periodic seam: the cells of zone A are translated next to zone B, so the faces of the seam become interior faces](../images/guide/periodic-dark.svg#gh-dark-mode-only)

Each `[[periodic]]` entry pairs two zones, `zones = [A, B]`, of any mesh: zone
B must be zone A translated by `translation` (B = A + translation), or rotated
by `angle` ([below](#rotational-periodicity)), node for node (to 1e-6 of the
zones' shortest edge).

- **Generated meshes:** opposite sides need neither. `["left", "right"]`,
  `["bottom", "top"]` and (3D) `["back", "front"]` are the box length apart,
  and the annulus' `["start", "end"]` its `angle`. A `translation` or `angle`
  given anyway must match the mesh. Not for `wedge`.
- **Mesh files:** give the `translation` (or `angle`); Gmsh's `Periodic`
  constraint makes matching zones. A node without a partner is reported with
  its coordinates.

```toml
[mesh]
type = "file"
filename = "box.msh"

[[periodic]]
zones = ["left", "right"]
translation = [1.0, 0.0]     # B = A + translation
```

| Key | Default | Meaning |
|---|---|---|
| `zones` | required | `[A, B]`, the two zones |
| `translation` | generated meshes: from the mesh | B = A + translation, `[t_x, t_y]` (`[t_x, t_y, t_z]` in 3D) |
| `angle` | generated `annulus`: from the mesh | Instead of `translation`: degrees from A to B ([below](#rotational-periodicity)) |

Each periodic direction needs at least 3 cells, and each zone joins at most
one pair. Periodic meshes work in distributed runs, and with every
reconstruction ([design order across seams](https://matthewbonanni.github.io/mallard/validation/#periodic-seams)).

Before 0.9.0, generated meshes took `periodic = ["x", "z"]` in `[mesh]`; it
was removed in 0.10.0, and `mallard input upgrade` rewrites it into `[[periodic]]` entries (`x`: `left`/`right`, `y`:
`bottom`/`top`, `z`: `back`/`front`, `theta`: `start`/`end`).

### Rotational periodicity

Sectors of annular combustors or blade rows are periodic through a rotation:
zone B is zone A turned by `angle` degrees about an axis. Give `angle`
instead of `translation` (with `center`, a point of the axis, and in 3D
`axis`); on the generated `annulus`, `zones = ["start", "end"]` needs no
angle.
Velocity, momentum and gradients turn across the seam; density, pressure,
temperature, species and scalars carry over unchanged.

![A sector of an annulus: zone B is zone A turned by alpha about the axis, and the velocity of a cell next to B, seen from the cells next to A, turns with it](../images/guide/rotational_periodic-light.svg#gh-light-mode-only)
![A sector of an annulus: zone B is zone A turned by alpha about the axis, and the velocity of a cell next to B, seen from the cells next to A, turns with it](../images/guide/rotational_periodic-dark.svg#gh-dark-mode-only)

| Key | Default | Meaning |
|---|---|---|
| `angle` | none | Degrees from A to B, right-handed about `axis` (counterclockwise in 2D) |
| `center` | origin | A point of the axis (2D: the center of rotation) |
| `axis` | `[0, 0, 1]` | (3D) The axis direction |

```toml
[[periodic]]
zones = ["side_a", "side_b"]   # a 30 degree sector about the z axis
angle = 30.0
```

Pitfalls:

- One rotation per mesh; in 3D it combines with translations along its axis
  only (an annular sector periodic in z), in 2D with none.
- The sector must not reach the axis, and needs at least 3 cells around.
- MUSCL limits each Cartesian velocity component and TENO-E weighs Cartesian
  derivatives, so a sector reproduces the full annulus to rounding only for
  multiples of 90 degrees; other angles agree to the truncation error.
- Transmissive boundary images and the transverse terms of characteristic
  boundaries do not reach across the rotation; axisymmetric runs take none.

![The full annulus and a quarter run with rotational periodicity agree to rounding](../images/guide/rotational_sector-light.svg#gh-light-mode-only)
![The full annulus and a quarter run with rotational periodicity agree to rounding](../images/guide/rotational_sector-dark.svg#gh-dark-mode-only)

The quarter of `examples/rotational_sector` against its full annulus: the
largest difference over all cells is that of the annulus with its own copies.

## Mesh files (Gmsh)

```toml
[mesh]
type = "file"
filename = "cylinder.msh"
```

*Used in:*
[`sphere_mach3`](https://matthewbonanni.github.io/mallard/docs/examples/#sphere-mach3),
[`ellipsoid`](https://matthewbonanni.github.io/mallard/docs/examples/#ellipsoid),
[`mallard`](https://matthewbonanni.github.io/mallard/docs/examples/#mallard),
[`nozzle`](https://matthewbonanni.github.io/mallard/docs/examples/#nozzle),
[`mallard_logo`](https://matthewbonanni.github.io/mallard/docs/examples/#mallard-logo)
and [more](https://matthewbonanni.github.io/mallard/docs/examples/).

Mallard reads ASCII Gmsh meshes, format 2.2 or 4.1, of linear triangles and
quadrilaterals (2D) or tetrahedra, pyramids, prisms and hexahedra (3D).

- Each **physical curve** (2D) or **physical surface** (3D) becomes a zone
  named after it (`physical_<tag>` if it has no name). Boundary faces in no
  physical group form the zone `unassigned`.
- Elements of other dimensions (points, and curves in 3D) are ignored.
- Second- and third-order elements are read by their corners; high-order
  boundary elements also [curve their faces](#curved-boundaries).

Several examples build their meshes with scripts in `tools/` (numpy only,
except where noted):

| Script | Mesh |
|---|---|
| `make_cylinder_mesh.py` | O-grid of quadrilaterals around a cylinder; `--half` for the axisymmetric sphere; `--order 2` or `3` for curved high-order boundary elements |
| `make_annulus_mesh.py` | Quadrilaterals between two circles |
| `make_mallard_mesh.py` | Triangles around a flying mallard (needs the `gmsh` Python module) |
| `make_sphere_mesh.py`, `make_sphere_re300_mesh.py` | Tetrahedra, and prism layers plus tetrahedra, around a sphere (need `gmsh`) |
| `make_volvo_mesh.py` | Hexahedra of the Volvo bluff-body combustor |

![The O-grid of the cylinder example (drawn coarser than it runs), with its zones](../images/guide/domain_cylinder-light.svg#gh-light-mode-only)
![The O-grid of the cylinder example (drawn coarser than it runs), with its zones](../images/guide/domain_cylinder-dark.svg#gh-dark-mode-only)

*The `cylinder` example: an O-grid from `make_cylinder_mesh.py` (drawn here
four times coarser than the example's 384 x 128 cells), with the zones
`cylinder` and `farfield`.*

## Other mesh formats

```toml
[mesh]
type = "file"
filename = "wing.cgns"    # or a Fluent .msh/.cas, or an OpenFOAM case directory
```

*Used in:* the mesh-import tests (`test/data/meshes/`).

| Format | `filename` | Zones | Build |
|---|---|---|---|
| CGNS (unstructured, HDF5-based) | `*.cgns` | `BC_t` by family name (Gmsh's physical names), else by BC name; boundary sections in no BC by section name | `-DMallard_ENABLE_CGNS=ON` |
| ANSYS Fluent mesh or case, ASCII or binary | `*.msh` starting with `(`, `*.cas` | Non-interior face zones, by name | always |
| OpenFOAM polyMesh, ASCII or binary | the case directory (or its `constant/polyMesh`) | Patches (2D: all but `empty`) | always |

Every format gives the same mesh as the Gmsh file it was exported from (the
tests check cells, faces and zones), so a case can switch formats without
renaming its `[[boundaries]]`.

![One mesh read from Gmsh, CGNS, Fluent and OpenFOAM, with its boundary zones](../images/guide/mesh_import-light.svg#gh-light-mode-only)
![One mesh read from Gmsh, CGNS, Fluent and OpenFOAM, with its boundary zones](../images/guide/mesh_import-dark.svg#gh-dark-mode-only)

Pitfalls:

- CGNS: one base, unstructured zones only; several zones are joined only
  through `Abutting1to1` vertex connectivity (as Gmsh writes partitioned
  meshes); polyhedral `NGON_n`/`NFACE_n` sections are rejected. Higher-order
  elements are read by their corners, and high-order boundary elements curve
  faces as in Gmsh files.
- Fluent: the 3D build reads [polyhedral cells](#polyhedral-cells); 2D cells
  must be triangles or quadrilaterals, and adapted meshes (cell and face
  trees) are rejected. Periodic face zones stay boundary zones: pair them
  with `[[periodic]]`.
- OpenFOAM: the 2D build reads a mesh one cell thick in z between `empty`
  patches (OpenFOAM's 2D convention); compressed (`.gz`) and decomposed
  (`processor*`) meshes must be decompressed or reconstructed first. The 3D
  build reads [polyhedral cells](#polyhedral-cells); 2D cells must be
  triangles or quadrilaterals.
- `mallard` runs the solver of the mesh's dimension, which must be installed
  (built with the matching `-DMallard_DIM`); `mallard2d` and `mallard3d` run
  directly reject a mesh of the other dimension.

### Polyhedral cells

OpenFOAM and Fluent meshes may hold polyhedra of any shape (3D): the
hexahedra that snappyHexMesh splits at refinement interfaces, the cells of
polyDualMesh, Fluent's polyhedral cell zones (converted or meshed as
polyhedra), or any cell that is not a tetrahedron, pyramid, prism or
hexahedron. Each is
read with its own faces, of any number of nodes, warped or not, and need not
be convex. Cells of the four standard types stay those types.

So far, polyhedral meshes run:

- on one rank (a distributed run stops with an error);
- with `type = "FO"` or `"MUSCL"` face reconstruction, Euler or Navier-Stokes,
  any boundary condition and `[[periodic]]` seams;
- writing VTU snapshots, the default for them (`format = "vtkhdf"` and
  `"xdmf"` are errors); ParaView shows the polyhedra as they are.

TENO, `[[mesh.curved]]`, regions of cells, particles, remap and values at
mesh nodes (high-order and continuous output) stop with an error naming
polyhedral cells, as do CGNS (`NGON_n`/`NFACE_n`) and HDF5 meshes with
polyhedra. MUSCL
keeps its second order on them: on a warped snappyHexMesh-like mesh its
errors match those on hexahedra and tetrahedra of the same size
([theory](../theory/finite_volume.md#polyhedral-cells)).
[Design notes](../design/polyhedra.md)

## Transform on read

```toml
[mesh.transform]
scale = 0.001                            # mm to m; or one factor per axis
rotate = 90                              # 2D: degrees counterclockwise
# rotate = {axis = [0, 0, 1], angle = 90}  3D: right-handed about the axis
translate = [0.1, 0.0]
```

*Used in:* the mesh-import tests.

`[mesh.transform]` maps every node of a mesh file, `x -> R (S x) + t`: scale,
then rotate about the origin, then translate.

![A mesh as read and with a transform; + marks the origin](../images/guide/mesh_transform-light.svg#gh-light-mode-only)
![A mesh as read and with a transform; + marks the origin](../images/guide/mesh_transform-dark.svg#gh-dark-mode-only)

Pitfalls:

- Everything else in the input (`[[periodic]]` translations,
  `[[mesh.curved]]` surfaces, regions, probes, initial conditions) is in the
  transformed coordinates.
- Mesh files only: generated meshes reject it.
- `mallard mesh convert input.toml mesh.h5` writes the transformed mesh; do
  not transform it again when running from `mesh.h5`.

## HDF5 meshes for large runs

```toml
[mesh]
type = "file"
filename = "mesh.h5"   # from mallard mesh convert
```

*Used in:* any example, after `mallard mesh convert input.toml mesh.h5`.

In a distributed run, the ranks read a mesh file of any format together, each
parsing its share of the nodes, elements or faces, so no rank holds the whole
mesh. Mallard's HDF5 mesh format, of which each rank reads only its own part,
needs no parsing and no exchange between ranks, so a large mesh used for many
runs is still best converted to it once (builds with
`-DMallard_ENABLE_HDF5=ON`):

```sh
mallard mesh convert mesh.msh mesh.h5                # from any mesh file
mpirun -n 8 mallard mesh convert input.toml mesh.h5  # the mesh of an input, written in parallel
```

and then `filename = "mesh.h5"`. Generated meshes are always produced per
rank, so no rank ever holds a whole generated or HDF5 mesh. The file layout is
in the [input reference](../input.md#mesh). Later releases keep reading these
files ([compatibility](output.md#formats-and-compatibility)).

## Curved boundaries

```toml
[[mesh.curved]]
zone = "cylinder"
type = "circle"          # a curve (2D)
center = [0.0, 0.0]
radius = 0.5

[[mesh.curved]]           # 3D: the surface of a sphere
zone = "ball"
type = "sphere"
center = [0.0, 0.0, 0.0]
radius = 0.5
filled = false
```

*Used in:*
[`ellipsoid`](https://matthewbonanni.github.io/mallard/docs/examples/#ellipsoid),
[`taylor_couette_rotating`](https://matthewbonanni.github.io/mallard/docs/examples/#taylor-couette-rotating).

Boundary faces can follow the true geometry instead of straight edges or flat
facets. Curved faces get quadrature points on the curve with their own normals,
and the cells next to them their exact volumes and centroids, so TENO-E keeps
orders 3 to 6 at curved walls
([convergence](https://matthewbonanni.github.io/mallard/validation/#curved-boundaries)).
In [axisymmetric runs](physics.md#axisymmetric-flows) the curved geometry is
revolved too: a sphere or a nozzle contour in the meridian plane gets its
volumes, `r`-weighted centroids and face areas per radian from the curve.

![Straight faces of a coarse mesh around a circle, and the curved faces on the circle with their quadrature points and normals](../images/guide/curved_faces-light.svg#gh-light-mode-only)
![Straight faces of a coarse mesh around a circle, and the curved faces on the circle with their quadrature points and normals](../images/guide/curved_faces-dark.svg#gh-dark-mode-only)

The geometry comes from either

- **high-order boundary elements** of a Gmsh file (`line3`, `line4` in 2D;
  `triangle6`, `triangle9`, `triangle10`, `quadrangle8`, `quadrangle9`,
  `quadrangle16` in 3D), e.g. `make_cylinder_mesh.py --order 3` or
  `make_mallard_mesh.py --order 3`; or
- **a surface [region](geometry.md#regions)** (2D: a curve) that a zone is
  projected onto, on any mesh: a `[[mesh.curved]]` entry is the zone's name
  and a region, with the region's `type` and keys beside `zone`.

| Key | Default | Meaning |
|---|---|---|
| `[mesh] curved_geometry` | `true` | `false` ignores high-order nodes and `[[mesh.curved]]` |
| `zone` | required | Boundary zone to curve |
| `type` | required | A surface (2D: a curve) that bounds a region: a filled [primitive](geometry.md#primitives), [boolean](geometry.md#booleans) or [`implicit`](geometry.md#implicit-regions) region with `filled = false`, its `{type = "boundary", of = ...}`, or in 2D a `circle` or `ellipse` |
| `filled` | `true` | `false` on a filled region: its [boundary](geometry.md#boundaries-and-interiors), which the zone lies on; required for filled types (a filled region is an error) |
| the region's keys | | `center`, `radius`, `semi_axes`, `axis`, `regions`, `f`, ..., and the [transforms](geometry.md#transforms) `translate`, `rotate`, `scale`, `pivot` |

The zone lies on a surface (2D: a curve): the whole boundary of a filled
region of primitives, booleans or implicit functions, written with
`filled = false`, or in 2D a `circle` or `ellipse`. Surfaces that only part of
a boundary forms (flat surfaces of 3D, boundary zones, clipped surfaces) are
an error. A wing section, a body of revolution or a blended fillet becomes a
boolean of primitives or an implicit function:

```toml
# An elliptic cylinder at 10 degrees of incidence (2D)
[[mesh.curved]]
zone = "body"
type = "ellipse"
center = [0.0, 0.0]
semi_axes = [0.5, 0.25]
rotate = -10

# A superellipsoid (3D): any smooth f(x, y, z) = 0
[[mesh.curved]]
zone = "capsule"
type = "implicit"
f = "x^4 + y^4 + (z / 2)^4 - 1"
filled = false
```

![Curved faces of a coarse mesh on a rotated ellipse, a union of two disks and an implicit curve, with their quadrature points and normals](../images/guide/curved_regions-light.svg#gh-light-mode-only)
![Curved faces of a coarse mesh on a rotated ellipse, a union of two disks and an implicit curve, with their quadrature points and normals](../images/guide/curved_regions-dark.svg#gh-dark-mode-only)

Circles in 2D (`circle`, or `disk` with `filled = false`), and the surfaces
of spheres and infinite cylinders (no `length` or `inner_radius`) in 3D,
without transforms, are projected in closed form, radially. Every other surface is projected by closest-point
iterations on the region's function: Newton steps onto its zero level set
along the gradient, then along the surface toward the point, with the
gradient and curvature from fourth-order differences. They converge to round-off
of the face size, and the faces' geometry with them.

Pitfalls:

- Zone nodes farther than 5% of an edge length from the surface are an error:
  the mesh must already approximate it.
- The surface must be smooth where the zone is, with a nonzero gradient of
  `f` for `implicit` regions (`(x^2 + y^2 - 1)^2` has none on its circle: an
  error). A face that spans a crease (an edge of a `box`, where the members of
  a `union` meet) is curved onto one side of it: give each side its own zone,
  meeting at the crease.
- In 2D the zone lies in the plane `z = 0`: a region's surface is its slice
  there.
- `edge` (smooth region edges) is an error here: the surface is sharp.
- Not with `[physics] axisymmetric = true` yet.
- At curved walls TENO-E uses one-sided stencils whose central fits impose
  no flow through the wall (`curved_wall_constraints`), so orders 5 and 6
  keep their order there. Moving curved walls are not constrained, and fits
  reaching them stay at degree `curved_wall_degree` (default 3): fourth
  order there. So do stencils that span a gap between two curved walls
  (a gap only a few cells across); see [Numerics](numerics.md#teno-e-options).
- Before 0.9.0 the key `type` was `shape`, and `"sphere"` and `"cylinder"`
  meant their surfaces. `shape` was removed in 0.10.0, and `mallard input
  upgrade` rewrites it (adding `filled = false` to spheres and cylinders) ([inputs from older releases](input_files.md#inputs-from-older-releases)).

## Mesh quality

`mallard check input.toml` ([Checking an input](input_files.md#checking-an-input))
measures every cell of the mesh, taking for each the worst of its faces:

| Metric | Definition | Warning above |
|---|---|---|
| Non-orthogonality | Angle in degrees between the face normal and the line joining the centroids of the two cells (cell to face centroid at a boundary) | 70 |
| Skewness | Distance from the face centroid to where that line crosses the face, over the distance between the centroids | 0.5 |
| Volume ratio | Larger over smaller volume of the two cells | 10 |
| Aspect ratio | Largest over smallest distance from the cell centroid to its face centroids | 1000 |

It reports the largest and mean value of each and where the worst cells are;
`--mesh-fields PREFIX` writes the four fields to `PREFIX_000000.vtkhdf`
(`PREFIX_000000.vtu` in builds without HDF5) for ParaView, with the
reconstruction's stencil fields ([Mesh and stencil fields](output.md#mesh-and-stencil-fields)).
`mallard info mesh.msh --mesh-fields PREFIX` writes the four from the mesh file
alone, and `tools/mesh/plot_mesh_quality.py PREFIX_000000.vtkhdf out.png` draws a
2D mesh's with the worst cells circled.

![Non-orthogonality and skewness of a coarse triangle mesh around the mallard (examples/mallard), the six worst cells of each circled](../images/guide/mesh_quality-light.svg#gh-light-mode-only)
![Non-orthogonality and skewness of a coarse triangle mesh around the mallard (examples/mallard), the six worst cells of each circled](../images/guide/mesh_quality-dark.svg#gh-dark-mode-only)

## See also

- [Input reference: `[mesh]`](../input.md#mesh), [`[[periodic]]`](../input.md#periodic)
- [Boundary conditions](boundary_conditions.md): what to put on each zone
- [Running in parallel](parallel.md): partitions and halos
- [Geometry](geometry.md): regions shared by sources, probes and other features
- Design notes: [periodic boundaries](../design/periodic.md),
  [curved boundaries](../design/curved_boundaries.md)
