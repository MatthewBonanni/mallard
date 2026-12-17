/**
 * @file mesh_block.h
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief A rank's contiguous block of a mesh, by global id, and the sources
 *        that produce one: HDF5 mesh files, other mesh files and generated
 *        meshes.
 * @version 0.4
 * @date 2026-10-02
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#ifndef MESH_BLOCK_H
#define MESH_BLOCK_H

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "input.h"

#include "common_typedef.h"
#include "mesh.h"

/** @brief The boundary zone of the faces between a fluid cell and a solid cell, on both sides. */
inline const std::string SOLID_INTERFACE_ZONE = "solid_interface";

/**
 * @brief Contiguous ranges of a mesh's cells and nodes and a set of its
 *        boundary faces. Global ids are positions in the whole mesh: cell
 *        first_cell + i is local cell i, node first_node + i local node i.
 *        Cells and boundary faces list global node ids; cell types follow from
 *        the node count (triangle 3, quadrilateral 4; tetrahedron 4, pyramid 5,
 *        prism 6, hexahedron 8; Gmsh/VTK node order), except for polyhedra
 *        (3D), which list their distinct nodes and carry their faces
 *        (PolyhedronFaces). Concatenating the blocks of ranks 0, 1, ... gives
 *        the whole mesh.
 */
struct MeshBlock {
    uint64_t first_cell = 0;
    uint64_t first_node = 0;
    std::vector<uint64_t> cell_offsets{0};  // CSR into cell_nodes
    std::vector<uint64_t> cell_nodes;
    // Polyhedra: CSR per cell into the faces of each polyhedron (PolyhedronFaces), empty ranges for the
    // other cells; empty if the block has none
    std::vector<uint64_t> polyhedron_offsets;
    std::vector<uint32_t> polyhedron_faces;
    std::vector<std::array<double, N_DIM>> node_coords;
    std::vector<uint64_t> face_offsets{0};  // boundary faces, CSR into face_nodes
    std::vector<uint64_t> face_nodes;
    std::vector<uint32_t> face_zone;        // index into zone_names
    std::vector<std::string> zone_names;    // every zone, on every rank
    std::vector<uint32_t> cell_zone;          // per cell, index into cell_zone_names; empty without cell zones
    std::vector<std::string> cell_zone_names; // every rank
    // High-order boundary faces: CSR per boundary face (empty if none at all)
    // into the coordinates of all its nodes, corners first in Gmsh order;
    // linear faces have none
    std::vector<uint64_t> face_high_order_offsets;
    std::vector<std::array<double, N_DIM>> face_high_order_nodes;
    // One side of split_block: meshes built from it drop the boundary faces of
    // no cell, and put the faces of no zone in SOLID_INTERFACE_ZONE
    bool split = false;

    uint64_t n_cells() const { return cell_offsets.size() - 1; }
    uint64_t n_nodes() const { return node_coords.size(); }
    uint64_t n_faces() const { return face_offsets.size() - 1; }

    template <typename Range>
    void add_cell(const Range & nodes) {
        cell_nodes.insert(cell_nodes.end(), std::begin(nodes), std::end(nodes));
        cell_offsets.push_back(cell_nodes.size());
        if (!polyhedron_offsets.empty()) polyhedron_offsets.push_back(polyhedron_offsets.back());
    }
    template <typename Range>
    void add_polyhedron(const Range & nodes, std::span<const uint32_t> faces) {
        if (polyhedron_offsets.empty()) polyhedron_offsets.assign(cell_offsets.size(), 0);
        cell_nodes.insert(cell_nodes.end(), std::begin(nodes), std::end(nodes));
        cell_offsets.push_back(cell_nodes.size());
        polyhedron_faces.insert(polyhedron_faces.end(), faces.begin(), faces.end());
        polyhedron_offsets.push_back(polyhedron_faces.size());
    }
    /** @brief Whether some cell of the block is a polyhedron. */
    bool has_polyhedra() const { return !polyhedron_faces.empty(); }
    void add_cell(std::initializer_list<uint64_t> nodes) { add_cell<std::initializer_list<uint64_t>>(nodes); }

    template <typename Range>
    void add_face(const Range & nodes, uint32_t zone) {
        face_nodes.insert(face_nodes.end(), std::begin(nodes), std::end(nodes));
        face_offsets.push_back(face_nodes.size());
        face_zone.push_back(zone);
    }
};

/**
 * @brief Node i of n along a side of length L of a generated mesh, clustered
 *        toward both ends by the tanh stretching factor beta > 0:
 *        L / 2 (1 + tanh(beta (2 i / n - 1)) / tanh(beta)).
 */
rtype stretched_coordinate(uint32_t i, uint32_t n, rtype L, rtype beta);

/** @brief [mesh] stretching: the tanh factor of each direction, 0 (uniform) if not given. */
Stretching mesh_stretching(const Input & input);

/**
 * @brief Part r of p of a generated 2D mesh (cartesian, cartesian_tri or
 *        wedge): near-equal blocks of its cells and nodes, numbered as
 *        Mesh::init_cart, init_cart_tri and init_wedge number them, and the
 *        boundary faces of those cells.
 */
MeshBlock cartesian_2d_block(uint32_t nx, uint32_t ny, rtype Lx, rtype Ly, MeshType kind, int r, int p,
                             const Stretching & stretching = {});

/**
 * @brief A generated 3D box (see Mesh::init_cart_3d): the cells
 *        [first_cell, end_cell) and nodes [first_node, end_node) in the global
 *        numbering of the whole box, and the boundary faces of those cells.
 */
MeshBlock cartesian_3d_block(uint32_t nx, uint32_t ny, uint32_t nz, rtype Lx, rtype Ly, rtype Lz,
                             MeshType kind, uint64_t first_cell, uint64_t end_cell,
                             uint64_t first_node, uint64_t end_node, const Stretching & stretching = {});

/** @brief Total cell and node counts of a generated 3D box. */
/**
 * @brief An annulus r_in <= r <= r_out, or its sector 0 <= theta <= angle
 *        (radians, angle < 2 pi), of n_theta x n_r quadrilaterals, extruded in
 *        3D over 0 <= z <= Lz into n_theta x n_r x n_z hexahedra: rank r of p
 *        holds its share of cells and nodes. Zones: inner, outer, start
 *        (theta = 0) and end (theta = angle) of a sector, and in 3D back
 *        (z = 0) and front (z = Lz).
 */
MeshBlock annulus_block(uint32_t n_theta, uint32_t n_r, uint32_t n_z, double r_in, double r_out, double angle,
                        double Lz, int r, int p);

/**
 * @brief The [mesh] table, read and checked without the mesh file: its type and
 *        the keys of that type. Mesh::init and read_mesh_block make the mesh it describes.
 */
struct MeshInput {
    MeshType type = MeshType::FROM_FILE;
    std::string filename;                 // a mesh file's, which is not opened
    std::array<uint32_t, 3> n{};          // cells per direction; an annulus: theta, r, z
    std::array<rtype, 3> length{};        // a box's sides; an annulus: Lz third
    double angle = 0.0, r_inner = 0.0, r_outer = 0.0;  // an annulus' sweep (radians) and radii
    Stretching stretching{};
    MeshTransform transform;
};

/** @brief The [mesh] table of the input (see MeshInput). */
MeshInput read_mesh_input(const Input & input);

/** @brief annulus_block of the [mesh] table (type = "annulus"), for rank r of p. */
MeshBlock annulus_block(const MeshInput & mesh, int r, int p);

std::array<uint64_t, 2> cartesian_3d_size(uint32_t nx, uint32_t ny, uint32_t nz, MeshType kind);

/**
 * @brief [mesh.transform] of a mesh file: x -> R (S x) + t for scale S
 *        (`scale`, a number or one per axis), rotation R (`rotate`: degrees
 *        counterclockwise in 2D; {axis, angle} in 3D) and translation t
 *        (`translate`). The identity if absent; an error for generated meshes.
 */
MeshTransform mesh_transform(const Input & input);

/** @brief Map a block's node coordinates (and high-order face nodes) by transform. */
void transform_block(MeshBlock & block, const MeshTransform & transform);

/** @brief Node (x, y) of the supersonic wedge mesh, moved from the box node (x, y). */
std::array<rtype, 2> wedge_node(rtype x, rtype y, rtype Ly);

/** @brief First element of block r of n elements split into p near-equal blocks. */
inline uint64_t block_begin(uint64_t n, int r, int p) { return n * uint64_t(r) / uint64_t(p); }

/**
 * @brief This rank's block of the mesh described by the [mesh] table
 *        (collective): an HDF5 mesh file (.h5), another mesh file (see
 *        read_file_block), or a generated mesh. Generated meshes number cells
 *        and nodes exactly as Mesh::init.
 */
MeshBlock read_mesh_block(const Input & input);

/**
 * @brief Volume and centroid of each of the block's cells, as Mesh computes
 *        them, without building faces (collective: nodes of other ranks'
 *        blocks are fetched). Straight-sided cells; see cell_geometry.
 */
std::vector<CellGeometry> block_cell_geometry(const MeshBlock & block, bool axisymmetric = false);

/**
 * @brief This rank's block of a mesh file other than HDF5, read by the ranks
 *        together (collective; see mesh_file.h) by its extension: Gmsh or
 *        Fluent (.msh, told apart by their first character), Fluent case
 *        (.cas), CGNS (.cgns), or a directory: OpenFOAM.
 */
MeshBlock read_file_block(const std::string & filename);

/**
 * @brief While one is alive, mesh files read whole by Mesh::init_file are kept, untransformed, by path, size and
 *        modification time, so a setup reads a file again only when it changed: mallard session's setups after an
 *        edit outside [mesh]. One at a time.
 */
class MeshFileCache {
    public:
        MeshFileCache();
        ~MeshFileCache();
        MeshFileCache(const MeshFileCache &) = delete;
        MeshFileCache & operator=(const MeshFileCache &) = delete;
        /** @brief Mesh files read from disk since it was made. */
        uint64_t files_read() const { return reads; }
        /** @brief The absolute paths of the files asked for since it was made, in order, whether read or kept. */
        const std::vector<std::string> & files_asked() const { return asked; }
        /** @brief The file's block, read only if absent or changed. */
        MeshBlock block(const std::string & filename, MeshBlock (*read)(const std::string &));

    private:
        struct Entry {
            std::string path;
            uintmax_t bytes = 0;
            int64_t modified = 0;
            MeshBlock block;
        };
        std::vector<Entry> entries;
        std::vector<std::string> asked;
        uint64_t reads = 0;
};

/**
 * @brief mesh.filename (default mesh.msh), or an error naming the key, its line
 *        and the directory relative paths start from if no such file exists.
 */
std::string mesh_filename(const Input & input);

/** @brief The error of a generated mesh.type that this dimension's solver does not make. */
InputError mesh_type_dimension_error(const Input & input, const std::string & type);

/** @brief Whether a mesh file name denotes an HDF5 mesh file (.h5 or .hdf5). */
bool is_hdf5_mesh(const std::string & filename);

/** @brief Whether this build reads and writes HDF5 mesh files. */
bool have_hdf5();

/** @brief Whether several ranks can write one HDF5 mesh file together. */
bool have_parallel_hdf5();

/** @brief The dimension (2 or 3) of an HDF5 mesh file, read by this rank alone. */
int mesh_h5_dimension(const std::string & filename);

/**
 * @brief Read this rank's block of an HDF5 mesh file (collective): cells,
 *        nodes and boundary faces split evenly in global order. With whole,
 *        this rank reads the whole file on its own (not collective).
 */
MeshBlock read_mesh_h5(const std::string & filename, bool whole = false);

/**
 * @brief Write the mesh whose blocks the ranks hold, in rank order, to an HDF5
 *        mesh file (collective; several ranks need parallel HDF5).
 */
void write_mesh_h5(const std::string & filename, const MeshBlock & block);

#endif // MESH_BLOCK_H
