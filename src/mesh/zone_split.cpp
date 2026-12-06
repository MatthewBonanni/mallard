/**
 * @file zone_split.cpp
 * @brief Splitting a mesh block by cell zone.
 * @version 0.1
 * @date 2026-12-06
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include "zone_split.h"

#include <stdexcept>

#include "comm.h"

namespace {

/** @brief The cells of block whose side (solid or not) is side, and its boundary faces. */
MeshBlock side_of(const MeshBlock & block, const std::vector<uint8_t> & is_solid, const bool side, const bool whole) {
    MeshBlock out;
    out.split = true;
    out.zone_names = block.zone_names;
    out.cell_zone_names = block.cell_zone_names;
    std::vector<uint64_t> kept;
    for (uint64_t c = 0; c < block.n_cells(); c++) {
        if (bool(is_solid[c]) == side) kept.push_back(c);
    }
    const std::vector<uint64_t> counts = comm::allgatherv(std::vector<uint64_t>{kept.size()});
    for (int r = 0; r < comm::rank(); r++) out.first_cell += counts[static_cast<size_t>(r)];

    std::vector<int64_t> new_node;
    if (whole) {
        new_node.assign(block.n_nodes(), -1);
        for (const uint64_t c : kept) {
            for (uint64_t k = block.cell_offsets[c]; k < block.cell_offsets[c + 1]; k++) {
                int64_t & n = new_node[block.cell_nodes[k]];
                if (n < 0) {
                    n = static_cast<int64_t>(out.node_coords.size());
                    out.node_coords.push_back(block.node_coords[block.cell_nodes[k]]);
                }
            }
        }
    } else {
        out.first_node = block.first_node;
        out.node_coords = block.node_coords;
    }
    const auto node = [&](const uint64_t g) { return whole ? static_cast<uint64_t>(new_node[g]) : g; };
    for (const uint64_t c : kept) {
        for (uint64_t k = block.cell_offsets[c]; k < block.cell_offsets[c + 1]; k++) {
            out.cell_nodes.push_back(node(block.cell_nodes[k]));
        }
        out.cell_offsets.push_back(out.cell_nodes.size());
        if (!block.cell_zone.empty()) out.cell_zone.push_back(block.cell_zone[c]);
    }

    const bool high_order = block.face_high_order_offsets.size() == block.n_faces() + 1;
    if (high_order) out.face_high_order_offsets = {0};
    for (uint64_t f = 0; f < block.n_faces(); f++) {
        bool used = true;
        for (uint64_t k = block.face_offsets[f]; k < block.face_offsets[f + 1]; k++) {
            used = used && (!whole || new_node[block.face_nodes[k]] >= 0);
        }
        // A face with a node no kept cell uses is a face of no kept cell
        if (!used) continue;
        for (uint64_t k = block.face_offsets[f]; k < block.face_offsets[f + 1]; k++) {
            out.face_nodes.push_back(node(block.face_nodes[k]));
        }
        out.face_offsets.push_back(out.face_nodes.size());
        out.face_zone.push_back(block.face_zone[f]);
        if (high_order) {
            for (uint64_t k = block.face_high_order_offsets[f]; k < block.face_high_order_offsets[f + 1]; k++) {
                out.face_high_order_nodes.push_back(block.face_high_order_nodes[k]);
            }
            out.face_high_order_offsets.push_back(out.face_high_order_nodes.size());
        }
    }
    return out;
}

} // namespace

SplitBlocks split_block(const MeshBlock & block, const std::vector<uint8_t> & solid, const bool whole) {
    if (block.cell_zone.size() != block.n_cells()) {
        throw std::logic_error("split_block: the block has no cell zones");
    }
    for (const std::string & name : block.zone_names) {
        if (name == SOLID_INTERFACE_ZONE) {
            throw std::runtime_error("Mesh: the boundary zone " + SOLID_INTERFACE_ZONE +
                                     " is reserved for the faces between the flow and the solids. Rename it.");
        }
    }
    std::vector<uint8_t> is_solid(block.n_cells(), 0);
    for (uint64_t c = 0; c < block.n_cells(); c++) {
        const uint32_t z = block.cell_zone[c];
        is_solid[c] = z < solid.size() && solid[z];
    }
    return {side_of(block, is_solid, false, whole), side_of(block, is_solid, true, whole)};
}
