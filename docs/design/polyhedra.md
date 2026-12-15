# Polyhedral cells

Status: part of #484. 3D polyhedra are read from OpenFOAM polyMesh
directories and Fluent mesh and case files, and run serially with first-order
and MUSCL reconstruction, inviscid and viscous, with VTU output. CGNS
polyhedra, distributed runs, TENO-E and the features listed under
[What is left](#what-is-left) follow.

Production meshes from snappyHexMesh, polyDualMesh, Fluent and Star are
largely polyhedral: hexahedra cut by refinement interfaces (a hexahedron
with a split side has 9 to 26 nodes), and dual cells of tetrahedral meshes.
Until now each cell's type followed from its node count, so none of these
meshes could be read.

## Goals

- Polyhedra of any shape: convex or not, faces of any number of nodes,
  non-planar faces.
- Every existing mesh stays bitwise identical: a cell that is a tetrahedron,
  pyramid, prism or hexahedron is read as one, whatever its format, and
  nothing below runs for meshes without polyhedra.
- The geometry of a polyhedron is the same decomposition that defines the
  standard cells, so mixed meshes stay closed and consistent.
- A feature that does not handle polyhedra yet says so, naming the issue,
  instead of reading a polyhedron with 8 nodes as a hexahedron.

## Data layout

A cell is its list of nodes everywhere (`MeshBlock`, `CellNodes`,
`Mesh::nodes_of_cell`): the corners of a standard cell in Gmsh/VTK order,
whose faces `cell_local_faces` gives by node count. A polyhedron lists its
distinct nodes and carries its own local face table, `PolyhedronFaces`:

```text
[n_0, i_0, ..., i_{n_0 - 1}, n_1, ...]     face sizes, then positions in the cell's node list
```

each face ordered so that its right-hand normal points out of the cell. The
tables of a block's or mesh's cells are one CSR beside the node lists
(`polyhedron_offsets`, `polyhedron_faces`), with empty ranges for standard
cells, and empty altogether when there is no polyhedron.

Positions in the cell's node list rather than node ids, because:

- everything that walks a cell's nodes (vertex neighbors, cell order,
  structured blocks, node boxes, used-node renumbering, halo node lists)
  works unchanged on the distinct nodes;
- renumbering nodes (`place_used_nodes`, periodic keys, local numbering)
  never touches the face table, and reordering cells moves a cell's table
  with it (`CellNodes::append`).

The alternatives were a face stream in place of the node list (VTK's own
polyhedron layout), which every node walker would have had to decode, and
splitting polyhedra into tetrahedra on read, which changes the unknowns the
user meshed and degrades the reconstruction stencils.

`Mesh::h_polyhedron(c)` returns a cell's table (host), `h_cell_type` returns
`CellType::POLYHEDRON`, and `Mesh::require_no_polyhedra(feature)` is the guard
of features that do not handle them yet.

## Reading

Face-based formats (Fluent, OpenFOAM) rebuild cells from their faces
(`cells_of_faces`, `cells_from_faces.cpp`). A cell whose faces are exactly
those of a standard cell becomes that cell, as before. Otherwise, where the
reader allows polyhedra (OpenFOAM and Fluent), `cell_of_faces` builds a
polyhedron: its nodes in the order its faces (in file order) reach them, and
each face reversed where the cell lies on the side its normal points to
(OpenFOAM: the cell is the face's neighbor; Fluent: its `c1`, toward which the
right-hand normal points), so all faces point out of the
cell or all into it. The cell must be closed and consistently oriented,
every edge crossed once each way, or the reader names the cell and the
problem. Building the mesh orients each polyhedron outward by the sign of its
volume, as it reflects standard cells.

Faces are matched between cells by a key of sorted node ids. Keys stay 4
ids: a polygon of more than 4 nodes is keyed by its 3 smallest ids and
`NO_NODE - n`, which no node id reaches, and two polygons with equal keys are
compared node by node. Faces of up to 4 nodes keep their keys, so the face
order and orientation of existing meshes do not change.

## Geometry

The faces of every cell are fanned around their vertex averages into
triangles, which is exact for warped faces and closes every cell: the area
vector of a face is the sum of its triangles', which neighbors share. The
volume and centroid of a cell come from the tetrahedra joining these
triangles to the cell's vertex average (`cell_tetrahedra`), the decomposition
that already defined them for standard cells, now taking a polyhedron's own
face table.

The decomposition is exact for any closed, consistently oriented polyhedron,
convex or not. By the divergence theorem the signed volumes of the
tetrahedra sum to the volume enclosed by the triangulated surface, whatever
the apex: tetrahedra outside a non-convex cell have negative volume and
cancel the excess, and the volume-weighted centroids sum to the cell's
centroid likewise. The vertex average stays inside star-shaped cells, so
their tetrahedra are positive; a cell that is not star-shaped about it still
gets its exact volume and centroid. The theory manual's
[Polyhedral cells](../theory/finite_volume.md#polyhedral-cells) gives the
formulas.

Cell averages of initial conditions integrate over the same tetrahedra, on
the device (`initial_state.cpp`), so a polyhedron's average is that of its
geometry; point location (probes, triggers) tests a polyhedron's tetrahedra.

## Reconstruction

First order and MUSCL need of a cell only its centroid, volume, faces (area
vector, centroid) and neighbors across faces and nodes: the least-squares
gradients over face or vertex neighbors (`gradient.h`), the limiters and the
viscous face gradients are written in those terms already, and run on
polyhedra unchanged, as do the boundary conditions and the periodic seams.
A polyhedron has more neighbors than a hexahedron (a whole block of the
checkerboard below has 24 face neighbors), which only enlarges its fit. The
one exception is the limiter's per-cell frame, which compares the cell's face
normals with its edges and keeps the neighbor velocities in arrays sized for a
hexahedron: a polyhedron with more faces or vertices keeps the axes and never
takes the flow's frame, as every cell did before frames existed.

TENO-E needs more of a cell: its moments over a reference element, stencil
candidates by sector, quadrature of its faces as triangles or bilinear
quadrilaterals, and wall fits. Its setup reads the standard types' tables
throughout, so polyhedra need a reference-free path for each, which is a
later part of #484; until then TENO refuses polyhedral meshes.

## Output

VTU files list a polyhedron as `VTK_POLYHEDRON` (42) with its distinct
points as connectivity and the `faces` and `faceoffsets` arrays of the
classic VTU polyhedron layout, which ParaView and VTK read. VTKHDF (2.3 adds
polyhedra) and XDMF follow; meanwhile a polyhedral mesh writes VTU by
default, and asking for the others is an input error.

## Verification

`PolyhedraTest` checks the exact volume and centroid of a non-convex
polyhedron in either orientation, reading faces into standard cells or
polyhedra, the exact geometry and closure of OpenFOAM and Fluent meshes
(ASCII and binary, faces of either orientation), free-stream preservation
and conservation with first order and MUSCL, and the VTU output. The meshes are a snappyHexMesh-like 2:1 refinement written by the
tests (`test/polyhedral_fixtures.h`): blocks in a checkerboard, every other
one split into 8 hexahedra, the others whole polyhedra of 26 nodes and 24
faces, with the interior nodes moved by a smooth map that warps the faces
out of their planes. A periodic advection study on these meshes
(`PeriodicAdvection3D`, cells "polyhedra" in the
[verification manual](../verification/index.md)) shows MUSCL at second order
and first order at first; the numbers are in the theory section.

## What is left

Each of these refuses polyhedral meshes with a message naming #484 until it
handles them:

- The CGNS (`NGON_n`/`NFACE_n`) reader, which reuses `cell_of_faces`;
  snappyHexMesh meshes beyond the OpenFOAM reader are no separate work.
- Distributed runs: `DistributedMesh` moves cells between ranks as node
  lists, which must carry their face tables; HDF5 mesh files must hold them.
- TENO-E stencils, moments and face quadrature, and the troubled-cell
  fallback (#484).
- Curved boundaries, regions of cells, moving regions, particles, remap and
  overlap, node values (high-order and continuous output), VTKHDF and XDMF
  output, mesh quality in `mallard check`.
- 2D polygons (OpenFOAM 2D meshes of polyhedral extrusions).
