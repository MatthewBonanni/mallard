/**
 * @file node_projection.h
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief The C0 projection of the reconstruction: at each mesh node, the
 *        average of the values the polynomials of the cells sharing it take
 *        there, and the surfaces cut from it, watertight with shared vertices.
 * @version 0.1
 * @date 2026-12-01
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#ifndef NODE_PROJECTION_H
#define NODE_PROJECTION_H

#include <array>
#include <memory>
#include <span>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include <Kokkos_Core.hpp>

#include "common_typedef.h"
#include "input.h"
#include "lagrange.h"
#include "region_mesh.h"
#include "state.h"

class Mesh;
struct Distribution;
class HaloExchange;

namespace continuity {

/** @brief The key of [[write_data]] entries, and its values. */
inline const std::string KEY = "continuity";
inline const std::string DISCONTINUOUS = "discontinuous";
inline const std::string C0 = "C0";

/** @brief Whether entry asks for the C0 projection (continuity = "C0"); "discontinuous" by default. */
bool read_c0(const Input & entry, const std::string & key);

} // namespace continuity

/**
 * @brief Averages per-cell values over the cells sharing a point: each local
 *        cell has a row of `width` slots (slot cell * width + k), the halo's
 *        rows come from their owners through a HaloExchange, and each group
 *        of slots (a point) is summed in the order given, by global cell id,
 *        and divided by its size. Bitwise the same on any number of ranks,
 *        partition and thread count. Only the rows of the groups' cells and
 *        those the neighbors' groups read are held and exchanged (on the
 *        device stream with NCCL, else through MPI). Construction is
 *        collective, average among the neighbors; with reserve, packing and
 *        averaging allocate nothing and wait for nothing on the host, so a
 *        CUDA graph can capture them.
 */
class NodeProjection {
    public:
        /**
         * @param dist Distributed runs: the halo's (else null); nccl: its messages through NCCL.
         * @param group_slots Per group, its slots (local cell * width + slot), in the order summed.
         */
        NodeProjection(const Mesh & mesh, const Distribution * dist, bool nccl, uint32_t width,
                       const std::vector<uint32_t> & group_offsets, const std::vector<uint32_t> & group_slots);

        uint32_t n_groups() const { return groups; }
        /** @brief The owned cells whose rows must be packed: those of the groups and those neighbors read. */
        const std::vector<uint32_t> & packed_cells() const { return owned_rows; }
        /** @brief How many of n_columns to average at a time, alike on every rank. */
        uint32_t columns_per_pass(uint32_t n_columns) const;
        /** @brief Holds room for n_columns values per slot from now on, and readies the halo for it (collective). */
        void reserve(uint32_t n_columns);

        /** @brief Makes room for n_columns values per slot (reserved: within it). */
        void begin(uint32_t n_columns) const;
        /**
         * @brief Row r of values, from column first_column on, into slot slots(first + r) (local cell * width +
         *        slot); slots of cells the projection does not hold are skipped.
         */
        void pack(const Kokkos::View<const rtype **, Kokkos::LayoutRight> & values,
                  const Kokkos::View<const uint32_t *> & slots, uint32_t first, uint32_t first_column) const;
        /**
         * @brief out(g, first_column + j) = the average of column j over group g, the halo cells' values from
         *        their owners; frees the room of begin unless reserved.
         */
        void average(const Kokkos::View<double **, Kokkos::LayoutRight> & out, uint32_t first_column) const;

    private:
        uint32_t width = 0, groups = 0, max_rows = 0, reserved = 0;
        std::vector<uint32_t> owned_rows;
        Kokkos::View<uint32_t *> offsets, slots;  // slots: row * width + slot
        Kokkos::View<uint32_t *> row_of;          // per local cell, its row or UINT32_MAX
        uint32_t n_rows = 0;
        std::shared_ptr<HaloExchange> halo;
        mutable uint32_t n_columns = 0;
        mutable State buffer;  // species (row, column * width + slot), exchanged to the halo
};

namespace node_projection {

/**
 * @brief The pieces of a cell of n nodes. Anchors 0 to n - 1 are its nodes,
 *        then (3D) the centers of its faces of more than three nodes, then
 *        its center; each face of more than three nodes is split about its
 *        center, the cell about its own, into simplices, whose edges are
 *        listed once each.
 */
struct Anchors {
    std::vector<std::vector<uint8_t>> faces;  // the local nodes of the centered faces
    std::vector<std::vector<uint16_t>> simplices;
    std::vector<std::array<uint16_t, 2>> edges;
    uint16_t center = 0;
    /** @brief The edge between anchors a and b, or -1. */
    int32_t edge(uint16_t a, uint16_t b) const;
};
const Anchors & anchors(uint32_t n_nodes);

/**
 * @brief The continuous field of the owned cells, of degree q on each simplex:
 *        rows of 1 + m values (the level's field, then m values) at the
 *        anchors and, for q > 1, at the q - 1 equispaced points inside each
 *        crossed edge, in the order of the edge's ends (cell center, face
 *        centers, then nodes by global id). Degree 1 takes the face and cell
 *        centers' rows as the averages of their nodes'.
 */
struct Field {
    uint32_t q = 1, m = 0;
    bool plane = false;                // level n . (x - x0), else the field minus value
    std::array<double, 3> x0{}, n{};
    // Else a given level of x (a region's signed distance), cut where it is zero on each edge
    std::function<double(const std::array<double, 3> &)> analytic;
    double value = 0.0;
    std::vector<double> rows;
    std::span<const uint32_t> first;   // per owned cell, its anchors in anchor_row (q = 1: its nodes)
    std::span<const uint32_t> anchor_row;
    std::vector<uint32_t> edge_first;  // q > 1: per owned cell, its edges in edge_row
    std::vector<int64_t> edge_row;     // the row of its point i (1 to q - 1) is edge_row + (flip ? q - i : i) - 1; -1 uncrossed
    std::vector<uint8_t> edge_flip;
};

/**
 * @brief A surface (3D) or curve (2D) cut from the field on the owned cells'
 *        simplices where the level is zero, facing toward increasing level.
 *        Each crossing of a simplex edge is computed from the edge's ends and
 *        points in a fixed order (degree q > 1: the root of the level's
 *        polynomial on the edge), so the cells sharing it give it bit for
 *        bit: the triangles (segments) of neighboring cells share their
 *        vertices exactly. The values are interpolated to the vertices into
 *        vertex_values.
 */
struct Cut {
    region::Elements elements;          // triangles (segments), one quadrature point each at the center
    std::vector<double> vertex_values;  // m per vertex of the elements
};
Cut cut(const Mesh & mesh, const Field & field);

/**
 * @brief The part of cut in the box [lo, hi]: elements clipped by each of its
 *        planes, a crossing of an element edge computed from the edge's ends
 *        in the order of their coordinates (so neighbors share it), values
 *        linear along the edge, and clipped polygons split into triangles.
 */
Cut clip(const Cut & cut, uint32_t m, const std::array<double, 3> & lo, const std::array<double, 3> & hi);

/**
 * @brief The points a field of degree q is projected at, on the local cells:
 *        the anchors of the owned cells (q = 1: their nodes) as samples, the
 *        projection averaging them over the cells sharing each (a node over
 *        the cells of its periodic class, unless the periodicity rotates),
 *        and for q > 1 what edges() needs. Collective.
 */
struct Layout {
    /** @param dist, nccl As NodeProjection's. */
    Layout(const Mesh & mesh, uint32_t q, const Distribution * dist, bool nccl);
    uint32_t q = 1;
    const Distribution * dist = nullptr;
    bool nccl = false;
    std::shared_ptr<NodeProjection> projection;
    std::vector<uint32_t> first, anchor_row;  // per owned cell, the group of each anchor (as Field)
    std::vector<uint32_t> sample_cells;       // per sample (owned cell, anchor), its cell, slot and point
    Kokkos::View<uint32_t *> sample_slots;
    std::vector<std::array<double, 3>> sample_points;
    // q > 1: per node its class, the local cells sharing each class, and per centered face of a local cell
    // (face_first) its group, whose cells and their faces are in face_cells
    std::vector<uint32_t> node_class, class_offsets, class_cells, face_first, face_group, face_offsets, face_cells;
    uint32_t edge_width = 0;
};

/** @brief The samples of the points inside the crossed edges of the owned cells and their projection. */
struct EdgeSamples {
    std::shared_ptr<NodeProjection> projection;
    std::vector<uint32_t> cells;
    Kokkos::View<uint32_t *> slots;
    std::vector<std::array<double, 3>> points;
};

/**
 * @brief q > 1: the edges of the owned cells whose ends' levels differ in
 *        sign, from field's anchor rows; their rows numbered after those of
 *        the anchors (group g at row field.rows.size() / (1 + m) + g), into
 *        field.edge_first, edge_row and edge_flip.
 */
EdgeSamples edges(const Mesh & mesh, const Layout & layout, Field & field);

/** @brief The level of a row of field at x. */
double level(const Field & field, const double * row, const std::array<double, 3> & x);

/**
 * @brief The anchors of owned cell c of mesh: their points (face and cell
 *        centers the averages of their nodes in the order of their global
 *        ids) and their order keys (kind: 0 the center, 1 a face center, 2 a
 *        node; then the node's global id).
 */
void anchor_points(const Mesh & mesh, uint32_t c, std::vector<std::array<double, 3>> & x,
                   std::vector<std::pair<int, uint64_t>> & key);

/**
 * @brief A node of a cell's Lagrange cells on the cell's boundary, alike on
 *        every cell sharing it: the mesh nodes of its nonzero linear weights
 *        (global ids, or periodic classes) in increasing order, and those
 *        weights times q^dim, integers. A pyramid's base is bilinear in its
 *        four corners, as a hexahedron's face.
 */
struct LagrangeKey {
    std::array<uint64_t, 4> node{UINT64_MAX, UINT64_MAX, UINT64_MAX, UINT64_MAX};
    std::array<uint32_t, 4> w{};
    auto operator<=>(const LagrangeKey &) const = default;
};

/**
 * @brief A local cell as Lagrange cells of degree q and its slots: one per
 *        distinct key on its boundary, in increasing order, then, with
 *        interior, one per node inside it in the order of its pieces. Alike on
 *        every rank that has the cell.
 */
struct LagrangeSlots {
    std::vector<lagrange::Piece> pieces;
    std::vector<int32_t> slot;                   // per node of its pieces in turn: its slot, or -1 inside the cell
    std::vector<LagrangeKey> keys;               // per boundary slot
    std::vector<std::array<uint32_t, 4>> local;  // per boundary slot: its key's local mesh nodes
    uint32_t n_slots = 0;
};
LagrangeSlots lagrange_slots(const Mesh & mesh, const curved::Geometry * curves, uint32_t c, uint32_t q, bool interior);

/** @brief key with the periodic classes of its nodes (local: their local nodes) for their global ids. */
LagrangeKey class_key(const Mesh & mesh, const LagrangeKey & key, const std::array<uint32_t, 4> & local);

/** @brief The most slots of lagrange_slots any local cell may have, over the ranks (collective when distributed). */
uint32_t lagrange_width(const Mesh & mesh, uint32_t q, bool interior);

} // namespace node_projection

#endif // NODE_PROJECTION_H
