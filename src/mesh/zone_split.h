/**
 * @file zone_split.h
 * @brief Splitting a mesh block by cell zone into the blocks of the flow and
 *        of the solids (docs/design/conjugate_heat_transfer.md).
 * @version 0.1
 * @date 2026-12-06
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#ifndef ZONE_SPLIT_H
#define ZONE_SPLIT_H

#include <cstdint>
#include <string>
#include <vector>

#include "mesh_block.h"

/** @brief The two blocks of split_block. */
struct SplitBlocks {
    MeshBlock fluid;
    MeshBlock solid;
};

/**
 * @brief The cells of the cell zones marked in solid (by index into
 *        block.cell_zone_names) and the other cells, as two blocks numbered
 *        contiguously in rank order (collective). Both keep every boundary
 *        face: the meshes built from them drop those of the other side
 *        (MeshBlock::split), and the faces between the two sides fall in
 *        SOLID_INTERFACE_ZONE, which the block may also name to give them
 *        high-order nodes (curved interfaces). A whole block (one rank holds the mesh) keeps
 *        only the nodes its cells use; a distributed one keeps all nodes.
 */
SplitBlocks split_block(const MeshBlock & block, const std::vector<uint8_t> & solid, bool whole);

#endif // ZONE_SPLIT_H
