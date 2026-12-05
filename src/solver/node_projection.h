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
#include <cstdint>
#include <string>
#include <vector>

#include <Kokkos_Core.hpp>

#include "common_typedef.h"
#include "input.h"
#include "region_mesh.h"
#include "state.h"

class Mesh;
struct Distribution;

namespace continuity {

/** @brief The key of [[write_data]] entries, and its values. */
inline const std::string KEY = "continuity";
inline const std::string DISCONTINUOUS = "discontinuous";
inline const std::string C0 = "C0";

/** @brief Whether entry asks for the C0 projection (continuity = "C0"); "discontinuous" by default. */
bool read_c0(const Input & entry, const std::string & key);

} // namespace continuity

/**
 * @brief Averages per-cell values at the nodes of the owned cells: a sample per
 *        (owned cell, node of the cell), in the order of the cells and their
 *        nodes; each node's average is the sum over the local cells sharing it
 *        (the halo holds every cell sharing a node with an owned cell), in the
 *        order of their global ids, divided by their count. The halo cells'
 *        values come from their owners through a HaloExchange. Bitwise the same
 *        on any number of ranks, partition and thread count.
 */
class NodeProjection {
    public:
        explicit NodeProjection(const Mesh & mesh);

        /** @brief The cell and node of each sample. */
        const std::vector<uint32_t> & sample_cells() const { return h_sample_cells; }
        const std::vector<uint32_t> & sample_nodes() const { return h_sample_nodes; }

        /** @brief Makes room for n_columns values per sample. */
        void begin(uint32_t n_columns) const;
        /** @brief The values (row: a sample from first on, columns as begin's) of some samples. */
        void pack(const Kokkos::View<const rtype **, Kokkos::LayoutRight> & values, uint32_t first) const;
        /**
         * @brief node_values(n, j) = the average of column j at node n (of an owned cell), the halo cells' values
         *        from their owners through a HaloExchange of dist (nccl: on the device stream); frees the room of
         *        begin. Collective among neighbors.
         */
        void average(const Distribution * dist, bool nccl,
                     const Kokkos::View<double **, Kokkos::LayoutRight> & node_values) const;

    private:
        uint32_t n_owned = 0, n_cells = 0, width = 0;
        std::vector<uint32_t> h_sample_cells, h_sample_nodes;
        Kokkos::View<uint32_t *> sample_cell, cell_offsets;  // of each sample, and of each owned cell's samples
        Kokkos::View<uint32_t *> node_offsets, slots;        // per node, cell * width + local node, by global cell id
        mutable uint32_t n_columns = 0;
        mutable State buffer;  // species (cell, column * width + local node), exchanged to the halo
};

namespace node_projection {

/**
 * @brief A surface (3D) or curve (2D) cut from per-node levels on the owned
 *        cells' simplices (each face of more than three nodes split about its
 *        node average, each cell about its own), where the linear interpolant
 *        of the levels is zero, facing toward increasing level. Each crossing
 *        of a simplex edge is computed from the edge's ends in a fixed order,
 *        so the cells sharing it give it bit for bit: the triangles
 *        (segments) of neighboring cells share their vertices exactly.
 *        values: m per node, interpolated to the vertices into vertex_values.
 */
struct Cut {
    region::Elements elements;          // triangles (segments), one quadrature point each at the center
    std::vector<double> vertex_values;  // m per vertex of the elements
};
Cut cut(const Mesh & mesh, const std::vector<double> & levels, const std::vector<double> & values, uint32_t m);

} // namespace node_projection

#endif // NODE_PROJECTION_H
