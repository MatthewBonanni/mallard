/**
 * @file cell_order.h
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Local cell numbering for memory locality.
 * @version 0.1
 * @date 2026-10-15
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#ifndef CELL_ORDER_H
#define CELL_ORDER_H

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#include "common_typedef.h"
#include "input.h"
#include "structured_blocks.h"

/**
 * @brief The faces of a polyhedral cell: each face's node count, then its nodes
 *        as positions in the cell's node list, ordered so that the right-hand
 *        normal points out of the cell: [n, i_0, ..., i_{n-1}, n, ...]. Empty
 *        for tetrahedra, pyramids, prisms and hexahedra, whose faces follow from
 *        their node order (cell_local_faces).
 */
using PolyhedronFaces = std::span<const uint32_t>;

/** @brief The faces of a polyhedron, each as a span of local node positions. */
inline std::vector<std::span<const uint32_t>> polyhedron_face_list(PolyhedronFaces faces) {
    std::vector<std::span<const uint32_t>> out;
    for (size_t k = 0; k < faces.size(); k += faces[k] + 1) out.push_back(faces.subspan(k + 1, faces[k]));
    return out;
}

/**
 * @brief The nodes of every cell (CSR: cell c holds nodes[offsets[c]] to
 *        nodes[offsets[c + 1] - 1]) and, if some cells are polyhedra, the faces
 *        of every cell (CSR, empty for the other cells): a polyhedron's nodes are
 *        its distinct corners.
 */
struct CellNodes {
    std::vector<uint32_t> offsets{0};
    std::vector<uint32_t> nodes;
    std::vector<uint32_t> polyhedron_offsets;  // empty without polyhedra
    std::vector<uint32_t> polyhedron_faces;

    uint32_t size() const { return static_cast<uint32_t>(offsets.size() - 1); }
    std::span<const uint32_t> operator[](uint32_t c) const { return {nodes.data() + offsets[c], offsets[c + 1] - offsets[c]}; }
    PolyhedronFaces polyhedron(uint32_t c) const {
        if (polyhedron_offsets.empty()) return {};
        return {polyhedron_faces.data() + polyhedron_offsets[c], polyhedron_offsets[c + 1] - polyhedron_offsets[c]};
    }
    bool is_polyhedron(uint32_t c) const { return !polyhedron(c).empty(); }
    template <typename Range>
    void add(const Range & cell) {
        nodes.insert(nodes.end(), std::begin(cell), std::end(cell));
        offsets.push_back(static_cast<uint32_t>(nodes.size()));
        if (!polyhedron_offsets.empty()) polyhedron_offsets.push_back(polyhedron_offsets.back());
    }
    template <typename Range>
    void add_polyhedron(const Range & cell, PolyhedronFaces faces) {
        if (polyhedron_offsets.empty()) polyhedron_offsets.assign(offsets.size(), 0);
        nodes.insert(nodes.end(), std::begin(cell), std::end(cell));
        offsets.push_back(static_cast<uint32_t>(nodes.size()));
        polyhedron_faces.insert(polyhedron_faces.end(), faces.begin(), faces.end());
        polyhedron_offsets.push_back(static_cast<uint32_t>(polyhedron_faces.size()));
    }
    /** @brief Append cell c of another set of cells, polyhedron or not. */
    void append(const CellNodes & from, uint32_t c) {
        if (from.is_polyhedron(c)) {
            add_polyhedron(from[c], from.polyhedron(c));
        } else {
            add(from[c]);
        }
    }
};

/** @brief How a rank numbers its cells (see docs/design/mpi.md, section 6). */
enum class CellOrder {
    INPUT,    // as given: global order (owned cells, then each halo layer)
    HILBERT,  // along the Hilbert curve of the vertex averages
    AUTO      // whichever of the two touches fewer cache lines (see locality_order)
};

static const std::unordered_map<std::string, CellOrder> CELL_ORDERS = {
    {"auto", CellOrder::AUTO}, {"input", CellOrder::INPUT}, {"hilbert", CellOrder::HILBERT}};

/**
 * @brief A cell order, the vertex layers around a cell that its reconstruction
 *        reads, and whether structured blocks of owned cells come first.
 */
struct CellNumbering {
    CellOrder order = CellOrder::INPUT;
    uint32_t layers = 1;
    bool blocks = false;
};

/** @brief [mesh] cell_order (default auto, with blocks), with the layers of [numerics.face_reconstruction]. */
CellNumbering cell_numbering_of_input(const Input & input);

/** @brief The order a numbering chose, and auto's cache lines per owned cell in each order (0 otherwise). */
struct CellOrderChoice {
    CellOrder order = CellOrder::INPUT;
    double input_lines = 0.0;
    double hilbert_lines = 0.0;
};

struct LocalityOrder {
    std::vector<uint32_t> order;  // new -> old
    CellOrderChoice choice;
    std::vector<StructuredBlock> blocks;  // in the new numbering
    uint32_t n_interior = 0;              // owned cells farther than numbering.layers from the halo, first
};

/**
 * @brief Permutation of the cells that keeps every group [group_ends[k - 1],
 *        group_ends[k]) in place and numbers each by locality; group_ends ends
 *        with cells.size(). Ties keep the given order. Auto counts, for both
 *        orders, the 128-byte lines of a cell field that blocks of 256
 *        consecutive owned cells (group 0) read when each reads the cells
 *        within numbering.layers vertex layers, and takes the Hilbert order
 *        only if it needs a tenth fewer. With halo groups, the owned cells
 *        within numbering.layers vertex layers of a halo cell go last among the
 *        owned cells (nodes with the same node_key, periodic images, are one
 *        vertex), so that the others, whose reconstruction reads no halo cell,
 *        form the range [0, n_interior). With numbering.blocks, the
 *        structured blocks of those interior cells at least 2 layers + 1 cells
 *        long (continuing across periodic boundaries, by node_key) come first, each numbered i fastest, then the other owned cells
 *        in the chosen order.
 */
LocalityOrder locality_order(const CellNumbering & numbering, const std::vector<std::array<rtype, N_DIM>> & nodes,
                             const CellNodes & cells, const std::vector<uint32_t> & group_ends,
                             const std::vector<uint32_t> & node_key = {});

#endif // CELL_ORDER_H
