/**
 * @file mesh.h
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Mesh class declaration.
 * @version 0.1
 * @date 2023-12-17
 * 
 * @copyright Copyright (c) 2023 Matthew Bonanni
 * 
 */

#ifndef MESH_H
#define MESH_H

#include <array>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>
#include <unordered_map>

#include <Kokkos_Core.hpp>
#include "input.h"

#include "cell_order.h"
#include "curved.h"
#include "periodic_maps.h"
#include "zone.h"

class BoxTree;

enum class MeshType {
    FROM_FILE,
    CARTESIAN,
    CARTESIAN_TRI,
    WEDGE,
    CARTESIAN_TET,
    CARTESIAN_PRISM,
    CARTESIAN_PYRAMID,
    CARTESIAN_MIXED,
    ANNULUS
};

static const std::unordered_map<std::string, MeshType> MESH_TYPES = {
    {"file", MeshType::FROM_FILE},
    {"cartesian", MeshType::CARTESIAN},
    {"cartesian_tri", MeshType::CARTESIAN_TRI},
    {"wedge", MeshType::WEDGE},
    {"cartesian_tet", MeshType::CARTESIAN_TET},
    {"cartesian_prism", MeshType::CARTESIAN_PRISM},
    {"cartesian_pyramid", MeshType::CARTESIAN_PYRAMID},
    {"cartesian_mixed", MeshType::CARTESIAN_MIXED},
    {"annulus", MeshType::ANNULUS}
};

static const std::unordered_map<MeshType, std::string> MESH_NAMES = {
    {MeshType::FROM_FILE, "file"},
    {MeshType::CARTESIAN, "cartesian"},
    {MeshType::CARTESIAN_TRI, "cartesian_tri"},
    {MeshType::WEDGE, "wedge"},
    {MeshType::CARTESIAN_TET, "cartesian_tet"},
    {MeshType::CARTESIAN_PRISM, "cartesian_prism"},
    {MeshType::CARTESIAN_PYRAMID, "cartesian_pyramid"},
    {MeshType::CARTESIAN_MIXED, "cartesian_mixed"},
    {MeshType::ANNULUS, "annulus"}
};

/** @brief Tanh stretching factor of each direction of a generated mesh, 0 for uniform spacing. */
using Stretching = std::array<rtype, 3>;

/** @brief Affine map x -> matrix x + translation applied to the nodes of a mesh file on read ([mesh.transform]). */
struct MeshTransform {
    std::array<std::array<double, N_DIM>, N_DIM> matrix{};
    std::array<double, N_DIM> translation{};
    std::string description;  // empty for the identity

    MeshTransform() {
        for (size_t i = 0; i < N_DIM; i++) matrix[i][i] = 1.0;
    }
    bool is_identity() const { return description.empty(); }
    std::array<double, N_DIM> operator()(const std::array<double, N_DIM> & x) const {
        std::array<double, N_DIM> y = translation;
        for (size_t i = 0; i < N_DIM; i++) {
            for (size_t j = 0; j < N_DIM; j++) y[i] += matrix[i][j] * x[j];
        }
        return y;
    }
};

enum class CellType {
    TRIANGLE,
    QUAD,
    TETRAHEDRON,
    PYRAMID,
    PRISM,
    HEXAHEDRON,
    POLYHEDRON
};

static const std::unordered_map<std::string, CellType> CELL_TYPES = {
    {"triangle", CellType::TRIANGLE},
    {"quad", CellType::QUAD},
    {"tetrahedron", CellType::TETRAHEDRON},
    {"pyramid", CellType::PYRAMID},
    {"prism", CellType::PRISM},
    {"hexahedron", CellType::HEXAHEDRON},
    {"polyhedron", CellType::POLYHEDRON}
};

static const std::unordered_map<CellType, std::string> CELL_NAMES = {
    {CellType::TRIANGLE, "triangle"},
    {CellType::QUAD, "quad"},
    {CellType::TETRAHEDRON, "tetrahedron"},
    {CellType::PYRAMID, "pyramid"},
    {CellType::PRISM, "prism"},
    {CellType::HEXAHEDRON, "hexahedron"},
    {CellType::POLYHEDRON, "polyhedron"}
};

/**
 * @brief The rotation of a periodic lattice: lattice direction `direction`
 *        (-1 if no pair rotates) turns by angle (radians, right-handed) about
 *        the axis through center along axis (the z axis in 2D).
 */
struct PeriodicRotation {
    int direction = -1;
    double angle = 0.0;
    std::array<double, 3> center = {0.0, 0.0, 0.0};
    std::array<double, 3> axis = {0.0, 0.0, 1.0};
};

/**
 * @brief Local faces of a positively oriented 3D cell with n_nodes nodes
 *        (4 tetrahedron, 5 pyramid, 6 prism, 8 hexahedron; Gmsh/VTK node
 *        order), each ordered so its right-hand normal points out of the cell.
 */
const std::vector<std::vector<uint8_t>> & cell_local_faces(uint32_t n_nodes);

/**
 * @brief Decompose a 3D cell (node coordinates in Gmsh/VTK order, positively
 *        oriented; a polyhedron's nodes and its faces) into tetrahedra: each
 *        face is fanned around its vertex average and joined to the cell's
 *        vertex average. This is the decomposition that defines the mesh's cell
 *        volumes and centroids; the tetrahedra of a non-convex polyhedron may
 *        be negatively oriented, and their signed volumes still sum to its own.
 */
void cell_tetrahedra(const std::vector<std::array<double, 3>> & nodes,
                     std::vector<std::array<std::array<double, 3>, 4>> & tets, PolyhedronFaces faces = {});

struct CellGeometry {
    rtype volume;
    rtype measure;  // the volume, or per radian int y dA of an axisymmetric cell
    std::array<rtype, N_DIM> centroid;  // of the measure
};

/**
 * @brief Volume (area in 2D), measure and centroid of a straight-sided cell
 *        of these node coordinates (Gmsh/VTK order, either orientation; a
 *        polyhedron's nodes and its faces, consistently oriented either way),
 *        bit for bit as the mesh computes them (after make_axisymmetric when
 *        axisymmetric).
 */
CellGeometry cell_geometry(const std::vector<std::array<rtype, N_DIM>> & cell_nodes, bool axisymmetric = false,
                           PolyhedronFaces faces = {});

struct AxisymmetricCell {
    double measure;
    std::array<double, 2> centroid;
};

/**
 * @brief Per radian volume int y dA of a 2D cell about the x axis (y the
 *        radius) and the centroid of that volume, from its nodes as the mesh
 *        stores them.
 */
AxisymmetricCell axisymmetric_cell(const std::vector<std::array<rtype, N_DIM>> & nodes);


struct MeshBlock;
struct PeriodicNodes;

/**
 * @brief The vertex neighbors of every cell (the cells sharing a node with it,
 *        or a periodic node class), CSR, each by increasing global id, and the
 *        shift row of each: vertex neighbor k of a cell is at
 *        Q cell_coords(cells(k)) + shifts(shift(k)). shift holds no rows when
 *        no neighbor crosses a periodic boundary.
 */
struct VertexNeighbors {
    Kokkos::View<uint32_t *> offsets;
    Kokkos::View<uint32_t *> cells;
    ShiftRows shift;
    Kokkos::View<uint32_t *>::host_mirror_type h_offsets;
    Kokkos::View<uint32_t *>::host_mirror_type h_cells;
    HostShiftRows h_shift;
};

class Mesh {
    public:
        /**
         * @brief Construct a new Mesh object
         */
        Mesh();

        /**
         * @brief Destroy the Mesh object
         */
        ~Mesh();

        /**
         * @brief A periodic pair of boundary zones: zone_b is zone_a translated
         *        by translation, or, with a nonzero angle, zone_a rotated by
         *        angle (radians, right-handed about axis) about the axis
         *        through center (2D: about the point center).
         */
        struct PeriodicPair {
            std::string zone_a, zone_b;
            std::array<rtype, N_DIM> translation{};
            rtype angle = 0.0;
            std::array<rtype, N_DIM> center{};
            std::array<rtype, 3> axis = {0.0, 0.0, 1.0};
        };

        /**
         * @brief Initialize the mesh.
         * @param input TOML input data.
         */
        void init(const Input & input);

        /**
         * @brief Periodic pairs from the [[periodic]] entries. On a generated
         *        mesh, opposite sides (left/right, bottom/top, back/front, the
         *        annulus' start/end) need no translation or angle: the mesh
         *        gives it, and checks one that is set.
         */
        static std::vector<PeriodicPair> periodic_pairs(const Input & input);

        /**
         * @brief Get the type of mesh.
         */
        MeshType get_type() const;

        /**
         * @brief Set the type of mesh.
         */
        void set_type(MeshType type);

        /**
         * @brief Get the number of face zones.
         * @return Number of face zones.
         */
        uint32_t n_face_zones() const;

        /**
         * @brief Get the face zones.
         * @return Pointer to the vector of face zones.
         */
        std::vector<FaceZone> * face_zones();

        /**
         * @brief Get face zone by name.
         * @return Pointer to the face zone.
         */
        FaceZone * get_face_zone(const std::string& name);

        /**
         * @brief Get the number of nodes comprising a cell - host version.
         * @param i_cell Index of the cell.
         * @return Number of nodes comprising the cell.
         */
        uint32_t h_n_nodes_of_cell(uint32_t i_cell) const;

        /**
         * @brief Get the number of faces comprising a cell - host version.
         * @param i_cell Index of the cell.
         * @return Number of faces comprising the cell.
         */
        uint32_t h_n_faces_of_cell(uint32_t i_cell) const;

        /**
         * @brief Get the number of nodes comprising a face - host version.
         * @param i_face Index of the face.
         * @return Number of nodes comprising the face.
         */
        uint32_t h_n_nodes_of_face(uint32_t i_face) const;

        /**
         * @brief Get the id of the i-th node of a cell - host version.
         * @param i_cell Index of the cell.
         * @param i_node_local Index of the node.
         * @return Node id.
         */
        uint32_t h_node_of_cell(uint32_t i_cell, uint32_t i_node_local) const;

        /**
         * @brief Get the id of the i-th face of a cell - host version.
         * @param i_cell Index of the cell.
         * @param i_face_local Index of the face.
         * @return Face id.
         */
        uint32_t h_face_of_cell(uint32_t i_cell, uint32_t i_face_local) const;

        /**
         * @brief Get the id of the i-th node of a face - host version.
         * @param i_face Index of the face.
         * @param i_node_local Index of the node.
         * @return Node id.
         */
        uint32_t h_node_of_face(uint32_t i_face, uint32_t i_node_local) const;

        /**
         * @brief Get the type of a cell.
         * @param i_cell Index of the cell.
         */
        CellType h_cell_type(uint32_t i_cell) const;
        /** @brief The faces of a polyhedral cell (empty for the other cells). */
        PolyhedronFaces h_polyhedron(uint32_t i_cell) const {
            if (h_polyhedron_offsets.empty()) return {};
            return {h_polyhedron_faces.data() + h_polyhedron_offsets[i_cell],
                    h_polyhedron_offsets[i_cell + 1] - h_polyhedron_offsets[i_cell]};
        }
        /** @brief Whether some local cell is a polyhedron. */
        bool has_polyhedra() const { return !h_polyhedron_faces.empty(); }
        /**
         * @brief Throws, naming feature, if the mesh has polyhedra, which it
         *        does not support yet (#484).
         */
        void require_no_polyhedra(const std::string & feature) const;

        /**
         * @brief Get neighbors of a cell up to n_order graph distance.
         * @param i_cell Index of the cell.
         * @param n_order Maximum graph distance.
         * @param neighbors Vector to store the neighbors.
         */
        void h_neighbors_of_cell(uint32_t i_cell,
                                 uint8_t n_order,
                                 std::vector<uint32_t> & neighbors) const;

        /** @brief Cell volumes and centroids (cell_geometry). */
        void compute_cell_volumes_and_centroids();

        /**
         * @brief Compute face areas.
         */
        void compute_face_areas();

        /**
         * @brief Compute face normals.
         */
        void compute_face_normals();

        /**
         * @brief Compute the face centroids.
         */
        void compute_face_centroids();

        /**
         * @brief Find the periodic shift rows, then allocate and compute all
         *        derived geometry (face areas and normals, cell volumes and
         *        centroids, face centroids) from the node coordinates and
         *        connectivity.
         */
        void compute_geometry();

        /**
         * @brief Turn the planar 2D geometry into that of the solid of
         *        revolution about the x axis (y = r >= 0), per radian:
         *        cell_measure = int r dA, face_measure = r L (exact for
         *        straight edges), and cell_coords become the r-weighted
         *        centroids, where linear functions equal their r-weighted
         *        averages. Planar areas, lengths and normals are kept.
         *        Curved cells and faces (after apply_curved) are integrated
         *        over their curved geometry.
         */
        void make_axisymmetric();

        /**
         * @brief Tetrahedra of a 3D cell (see cell_tetrahedra).
         */
        void h_cell_tetrahedra(uint32_t i_cell, std::vector<std::array<std::array<double, 3>, 4>> & tets) const;

        /**
         * @brief The vertex neighbors, built on first use: the mesh does not
         *        hold them until then, and after release_setup_data only the
         *        kernels that kept their views do (a later call builds them
         *        again, the same). Host loops on several threads call it
         *        first outside them.
         */
        const VertexNeighbors & vertex_neighbors() const;

        /**
         * @brief Tree of every cell's node box (cell_boxes), built on first
         *        use and dropped by release_setup_data, as vertex_neighbors.
         */
        const BoxTree & cell_tree() const;

        /**
         * @brief Copy mesh data from host to device.
         */
        void copy_host_to_device();

        /**
         * @brief Copy mesh data from device to host.
         */
        void copy_device_to_host();

        /**
         * @brief Drop what only the setup reads: the node coordinates and the
         *        cells' and faces' node lists on the device, the zones' device
         *        lists, and the vertex neighbors. Kernels that read the nodes
         *        or the vertex neighbors later keep their own views (2D TENO,
         *        vertex gradients); output keeps the host nodes and connectivity.
         */
        void release_setup_data();

        /**
         * @brief Bytes that release_setup_data frees in device builds but not
         *        in this build, whose device views are their host mirrors: what
         *        a host build's memory check leaves out when it sizes a GPU run.
         */
        uint64_t released_on_devices = 0;

        /**
         * @brief Initialize the mesh as a cartesian grid.
         * 
         * @param nx Number of cells in the x-direction.
         * @param ny Number of cells in the y-direction.
         * @param Lx Length of the domain in the x-direction.
         * @param Ly Length of the domain in the y-direction.
         */
        void init_cart(uint32_t nx, uint32_t ny, rtype Lx, rtype Ly);

        /**
         * @brief Initialize the mesh as a cartesian grid,
         * with each cell split into two triangles.
         * 
         * @param nx Number of cells in the x-direction.
         * @param ny Number of cells in the y-direction.
         * @param Lx Length of the domain in the x-direction.
         * @param Ly Length of the domain in the y-direction.
         */
        void init_cart_tri(uint32_t nx, uint32_t ny, rtype Lx, rtype Ly);

        /**
         * @brief Initialize a 3D box [0, Lx] x [0, Ly] x [0, Lz] of nx x ny x nz
         *        blocks, each a hexahedron or split into tetrahedra (6, Kuhn),
         *        prisms (2) or pyramids (6, apex at the block center). The
         *        mixed type uses hexahedra, pyramids and prisms in thirds of x.
         *        Boundary zones: left/right (x), bottom/top (y), back/front (z).
         *        Nodes are uniform, or clustered toward both ends of each
         *        direction with a nonzero stretching factor (see stretched_coordinate).
         */
        void init_cart_3d(uint32_t nx, uint32_t ny, uint32_t nz, rtype Lx, rtype Ly, rtype Lz, MeshType kind,
                          const std::vector<PeriodicPair> & periodic = {}, const Stretching & stretching = {});

        /**
         * @brief A boundary face (2 nodes in 2D; 3 or 4 nodes in 3D) and its
         *        zone name.
         */
        struct BoundaryFace {
            std::vector<uint32_t> nodes;
            std::string zone;
        };

        /**
         * @brief Build the mesh from nodes, cells (any orientation) and named
         *        boundary faces. Boundary faces without a named face go to the
         *        zone unlisted_zone. Cells are triangles and quadrilaterals in 2D;
         *        tetrahedra, pyramids, prisms and hexahedra (Gmsh/VTK node
         *        order) in 3D. The zones of each periodic pair are joined into
         *        interior faces (see docs/design/periodic.md). Without global
         *        ids, the cells are numbered by cell_order (their given order
         *        becoming their global ids); faces are numbered in the order the
         *        cells reach them and oriented by global ids.
         */
        void init_from_connectivity(const std::vector<std::array<rtype, N_DIM>> & nodes,
                                    const std::vector<std::vector<uint32_t>> & cells,
                                    const std::vector<BoundaryFace> & boundary_faces,
                                    const std::string & unlisted_zone = "unassigned",
                                    const std::vector<PeriodicPair> & periodic = {});

        /**
         * @brief Build the mesh with periodic node classes found beforehand
         *        (e.g. across ranks); boundary faces of classes.zones, if given,
         *        are dropped. Takes the nodes, cells and classes, and frees the
         *        nodes and cells as soon as the mesh holds them. With
         *        drop_unmatched, boundary faces that are no cell's face are
         *        dropped instead of an error (a side of split_block).
         */
        void init_from_connectivity(std::vector<std::array<rtype, N_DIM>> nodes, CellNodes cells,
                                    const std::vector<BoundaryFace> & boundary_faces,
                                    const std::string & unlisted_zone, PeriodicNodes classes,
                                    bool drop_unmatched = false);

        /**
         * @brief Build the mesh from a block holding the whole mesh, freeing the
         *        block's cells and nodes as soon as the mesh holds them.
         */
        void init_from_block(MeshBlock block, const std::vector<PeriodicPair> & periodic = {});

        /**
         * @brief Curve the faces on the given surfaces (see curved::Geometry):
         *        3D area vectors of the curved faces, and the volumes and
         *        centroids of the cells touching them, on the host. Nothing
         *        changes for empty surfaces. Collective (checks the analytic
         *        shapes against the zones' nodes on every rank).
         */
        void apply_curved(const curved::Surfaces & surfaces);

        /** @brief The face zones (host). */
        const std::vector<FaceZone> & h_face_zones() const { return m_face_zones; }

        /** @brief Whether some zones were joined periodically. */
        bool is_periodic() const { return !periodic_translations.empty(); }

        /** @brief Whether some periodic pair rotates, so that vectors turn across it. */
        bool is_rotational() const { return periodic_rotation.direction >= 0; }

        /** @brief Whether shift row s turns vectors. */
        bool h_rotated_row(uint32_t s) const {
            return is_rotational() && shift_lattice[s][static_cast<size_t>(periodic_rotation.direction)] != 0;
        }

        /** @brief The device maps of the shift rows. */
        PeriodicMaps periodic_maps() const { return PeriodicMaps{shifts, shift_rotations}; }

        /** @brief Host point x of the frame of cell 1 of face f seen from cell 0 (Q x + t). */
        void h_forward(uint32_t s, const rtype * x, rtype * y) const;

        /** @brief Host inverse of h_forward: Q^T (y - t). */
        void h_backward(uint32_t s, const rtype * x, rtype * y) const;

        /**
         * @brief Face f's centroid in the frame of cell c, one of its cells
         *        (the face is stored in its cell 0's frame).
         */
        std::array<rtype, N_DIM> h_face_point(uint32_t f, uint32_t c) const;

        /** @brief Face f's (area-weighted, out of cell 0) normal in the frame of cell c, one of its cells. */
        std::array<rtype, N_DIM> h_face_normal(uint32_t f, uint32_t c) const;

        /**
         * @brief Read a Mallard HDF5 mesh file (.h5, .hdf5) or another mesh
         *        file (see read_file_block), and map its nodes by transform.
         */
        void init_file(const std::string & filename, const std::vector<PeriodicPair> & periodic = {},
                       const MeshTransform & transform = MeshTransform());

        /**
         * @brief Initialize the supersonic wedge mesh.
         * 
         * @param nx Number of cells in the x-direction.
         * @param ny Number of cells in the y-direction.
         * @param Lx Length of the domain in the x-direction.
         * @param Ly Length of the domain in the y-direction.
         */
        void init_wedge(uint32_t nx, uint32_t ny, rtype Lx, rtype Ly);

        /**
         * @brief Global id of local cell i_cell (i_cell itself if the cells are
         *        not renumbered). Connectivity is ordered by global ids, so that
         *        every rank count and cell order builds bitwise identical faces
         *        and stencils.
         */
        uint64_t h_global_cell(uint32_t i_cell) const {
            return h_global_cell_id.empty() ? i_cell : h_global_cell_id[i_cell];
        }

        /** @brief Local cells in increasing global id (the first cell to visit a face becomes its cell 0). */
        std::vector<uint32_t> cells_by_global_id() const;

        uint32_t n_cells, n_nodes, n_faces;
        // High-order boundary elements of the mesh file (global node ids), for curved::surfaces_of_mesh
        std::vector<curved::SurfaceFace> high_order_faces;
        // Curved geometry, or null for straight-sided meshes; it refers to this mesh
        std::shared_ptr<const curved::Geometry> curved_geometry;
        // Cells [0, n_owned()) are owned by this rank; the rest are halo cells
        uint32_t n_owned_cells = 0;
        uint32_t n_owned() const { return n_owned_cells ? n_owned_cells : n_cells; }
        // Cells [0, n_interior()) are owned and farther than the reconstruction's vertex layers from every halo cell.
        // Faces are numbered: those of no halo cell, then those between an owned and a halo cell, then the rest
        uint32_t n_interior_cells = 0;
        uint32_t n_interior() const { return n_owned_cells ? n_interior_cells : n_cells; }
        // Cells [0, n_reconstructed()) need face values: owned cells and halo layer 1
        uint32_t n_reconstructed_cells = 0;
        uint32_t n_reconstructed() const { return n_reconstructed_cells ? n_reconstructed_cells : n_cells; }
        // Faces [0, n_state_faces()) hold face states: the faces of cells [0, n_reconstructed()), which come
        // first since faces are numbered in the order of the local cells, and the image faces they read, which
        // Solver::init_boundaries adds once the boundary data has found them
        uint32_t n_state_faces_count = 0;
        uint32_t n_state_faces() const { return n_state_faces_count ? n_state_faces_count : n_faces; }
        // Cells [0, n_complete()) have all their vertex neighbors: all but the outermost halo layer
        uint32_t n_complete_cells = 0;
        uint32_t n_complete() const { return n_complete_cells ? n_complete_cells : n_cells; }
        // Numbering of the cells of a whole mesh (init_from_connectivity); distributed meshes are numbered by
        // DistributedMesh
        CellNumbering cell_order;
        // The order the cells were numbered in
        CellOrderChoice cell_order_choice;
        // Structured blocks of owned cells (cell_order auto), each a contiguous range of cells
        std::vector<StructuredBlock> structured_blocks;
        /** @brief structured_lattice of the local cells; their positions go to position. */
        uint32_t structured_lattice(std::vector<int32_t> & position) const;
        // Global id of every local cell (empty if the local order is the global one). Distributed runs: also of
        // every local node, and the global counts (0 otherwise)
        std::vector<uint64_t> h_global_cell_id;
        uint64_t n_global_cells = 0;
        std::vector<uint64_t> h_global_node_id;
        uint64_t n_global_nodes = 0;
        // Cell zones of the mesh file (Gmsh physical groups of cells, Fluent cell zones, CGNS families,
        // OpenFOAM cellZones), and the zone of every local cell (empty without zones; NO_CELL_ZONE: none)
        std::vector<std::string> cell_zone_names;
        std::vector<uint32_t> h_cell_zone;
        static constexpr uint32_t NO_CELL_ZONE = ~uint32_t(0);
        // Volume of each cell and area of each face in the flow's geometry: the
        // revolved ones per radian in axisymmetric runs, else the same views as
        // cell_volume and face_area
        bool axisymmetric = false;
        Kokkos::View<rtype *> cell_measure;
        Kokkos::View<rtype *> face_measure;
        Kokkos::View<rtype *>::host_mirror_type h_cell_measure;
        Kokkos::View<rtype *>::host_mirror_type h_face_measure;
        // Axisymmetric runs: r-weighted second central moments of each cell
        // [xx, xy, yy] about its center (empty otherwise)
        Kokkos::View<rtype *[3]> cell_covariance;
        Kokkos::View<rtype *[3]>::host_mirror_type h_cell_covariance;
        Kokkos::View<rtype *[N_DIM]> node_coords;
        Kokkos::View<rtype *[N_DIM]> cell_coords;
        Kokkos::View<rtype *> cell_volume;
        Kokkos::View<rtype *> face_area;
        Kokkos::View<rtype *[N_DIM]> face_normals;
        Kokkos::View<rtype *[N_DIM]> face_coords;
        Kokkos::View<uint32_t *> nodes_of_cell;
        Kokkos::View<uint32_t *> offsets_nodes_of_cell;
        Kokkos::View<uint32_t *> faces_of_cell;
        Kokkos::View<uint32_t *> offsets_faces_of_cell;
        Kokkos::View<uint32_t *> nodes_of_face;
        Kokkos::View<uint32_t *> offsets_nodes_of_face;
        Kokkos::View<int32_t *[2]> cells_of_face;
        // Polyhedra (host): CSR per cell into the faces of each polyhedron (PolyhedronFaces), empty
        // ranges for the other cells; empty if no local cell is one
        std::vector<uint32_t> h_polyhedron_offsets;
        std::vector<uint32_t> h_polyhedron_faces;
        // Periodic maps: row 0 is the identity. Cell 1 of face f, seen from
        // cell 0, is at Q cell_coords(c1) + shifts(face_shift(f)), with Q that
        // row of shift_rotations (empty, and Q the identity, without
        // rotational pairs). The rows of the vertex neighbors' shifts are
        // numbered with the mesh, after the faces'
        Kokkos::View<rtype *[N_DIM]> shifts;
        Kokkos::View<rtype *[N_DIM][N_DIM]> shift_rotations;
        Kokkos::View<uint8_t *> face_shift;

        Kokkos::View<rtype *[N_DIM]>::host_mirror_type h_node_coords;
        Kokkos::View<rtype *[N_DIM]>::host_mirror_type h_cell_coords;
        Kokkos::View<rtype *>::host_mirror_type h_cell_volume;
        Kokkos::View<rtype *>::host_mirror_type h_face_area;
        Kokkos::View<rtype *[N_DIM]>::host_mirror_type h_face_normals;
        Kokkos::View<rtype *[N_DIM]>::host_mirror_type h_face_coords;
        Kokkos::View<uint32_t *>::host_mirror_type h_nodes_of_cell;
        Kokkos::View<uint32_t *>::host_mirror_type h_offsets_nodes_of_cell;
        Kokkos::View<uint32_t *>::host_mirror_type h_faces_of_cell;
        Kokkos::View<uint32_t *>::host_mirror_type h_offsets_faces_of_cell;
        Kokkos::View<uint32_t *>::host_mirror_type h_nodes_of_face;
        Kokkos::View<uint32_t *>::host_mirror_type h_offsets_nodes_of_face;
        Kokkos::View<int32_t *[2]>::host_mirror_type h_cells_of_face;
        Kokkos::View<rtype *[N_DIM]>::host_mirror_type h_shifts;
        Kokkos::View<rtype *[N_DIM][N_DIM]>::host_mirror_type h_shift_rotations;
        Kokkos::View<uint8_t *>::host_mirror_type h_face_shift;

        // Periodicity (host): the translation of each lattice direction (zero
        // for the rotation's), the rotation, the zones the pairs joined, and
        // per node its key (the lowest node id of its periodic class) and
        // lattice offset L, x_n = M(L) x_key with M the composed rigid maps
        // (see periodic_lattice_map; empty for meshes without periodic pairs)
        std::vector<std::array<rtype, N_DIM>> periodic_translations;
        PeriodicRotation periodic_rotation;
        std::vector<std::string> periodic_zones;
        std::vector<uint32_t> h_node_key;
        std::vector<std::array<int8_t, 3>> h_node_lattice;
        // Lattice offset of every row of shifts
        std::vector<std::array<int8_t, 3>> shift_lattice;

        /** @brief Row of shifts for a lattice offset, added if new. */
        uint8_t shift_index(const std::array<int8_t, 3> & lattice);
    protected:
    private:
        /**
         * @brief make_axisymmetric of the curved cells and faces: measures,
         *        centroids and covariances by the cells' curved rules, and
         *        int r dS of the curved faces.
         */
        void revolve_curved();
        void init_box(uint32_t nx, uint32_t ny, rtype Lx, rtype Ly, bool triangles, bool wedge);
        /** @brief Orient 3D cells positively (Gmsh/VTK convention), in place. */
        static void orient_cells_3d(const std::vector<std::array<rtype, N_DIM>> & nodes, CellNodes & cells);

        /** @brief Allocate the cell and face geometry views (planar measures, no covariance). */
        void allocate_geometry();

        /** @brief Copy the connectivity into the mesh's views, freeing each vector once copied. */
        void allocate_and_fill(std::vector<std::array<rtype, N_DIM>> && nodes, CellNodes && cells,
                               std::vector<uint32_t> && cell_face_offsets,
                               std::vector<uint32_t> && cell_faces,
                               std::vector<uint32_t> && face_node_offsets,
                               std::vector<uint32_t> && face_nodes,
                               std::vector<std::array<int32_t, 2>> && face_cells,
                               std::vector<uint8_t> && face_shifts,
                               std::vector<uint32_t> && interior,
                               std::map<std::string, std::vector<uint32_t>> && zone_faces);

        void h_neighbors_of_cell_helper(uint32_t i_cell,
                                        uint8_t n_order,
                                        std::vector<uint32_t> & neighbors) const;

        /**
         * @brief Number the shift rows of the vertex neighbors after the
         *        faces', and check that no cell touches itself or another cell
         *        both directly and across a periodic boundary; then fill the
         *        shift views.
         */
        void compute_periodic_shifts();
        VertexNeighbors build_vertex_neighbors() const;

        MeshType type = MeshType::FROM_FILE;
        std::vector<CellZone> m_cell_zones;
        std::vector<FaceZone> m_face_zones;
        mutable std::optional<VertexNeighbors> m_vertex_neighbors;
        mutable std::shared_ptr<const BoxTree> m_cell_tree;
};

#endif // MESH_H