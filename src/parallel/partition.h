/**
 * @file partition.h
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Cell partitioning for distributed runs.
 * @version 0.3
 * @date 2026-10-02
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#ifndef PARTITION_H
#define PARTITION_H

#include <array>
#include <cstdint>
#include <span>
#include <vector>

#include "common_typedef.h"

class DistributedMesh;

/**
 * @brief Position along the Hilbert curve of a point in the box [lo, hi]
 *        (any dimension; 63 / N_DIM bits per axis).
 */
uint64_t hilbert_key(const std::array<double, N_DIM> & x, const std::array<double, N_DIM> & lo,
                     const std::array<double, N_DIM> & hi);

/**
 * @brief Owner rank of every block cell of a distributed mesh: cells sorted
 *        along the Hilbert curve of their vertex averages (ties by global id)
 *        by a distributed sample sort, split into n_parts contiguous pieces of
 *        nearly equal size (collective). With weights (per block cell, see
 *        particle_weights), pieces of nearly equal weight instead.
 */
std::vector<int> partition_hilbert(const DistributedMesh & mesh, int n_parts, std::span<const uint64_t> weights = {});

/**
 * @brief Parts per axis of the grid of n_parts blocks of a box with these
 *        extents that has the least total area between blocks.
 */
std::array<int, N_DIM> grid_shape(int n_parts, const std::array<double, N_DIM> & extent);

/**
 * @brief Owner rank of every block cell of a distributed mesh by multi-jagged
 *        coordinate partitioning (collective): the cells, keyed by the
 *        coordinates of their vertex averages (ties by global id), are split
 *        along x into equal slabs, each slab along y, and so on, with the
 *        number of pieces per axis from grid_shape() on their bounding box.
 *        A box of cuboid cells gives cuboid parts. With weights (per block
 *        cell), the pieces have equal weight instead of equal counts.
 */
std::vector<int> partition_multijagged(const DistributedMesh & mesh, int n_parts,
                                       std::span<const uint64_t> weights = {});

/**
 * @brief Owner rank of every block cell of a distributed mesh from dKaMinPar
 *        on its dual graph (collective), with weights (per block cell) as node
 *        weights. Requires Mallard_ENABLE_KAMINPAR.
 */
std::vector<int> partition_graph(const DistributedMesh & mesh, int n_parts, std::span<const uint64_t> weights = {});

/** @brief The weight of a cell without particles in particle_weights. */
inline constexpr uint64_t CELL_WEIGHT = 1024;

/**
 * @brief Partition weights of the block cells of a distributed mesh from the
 *        cells (global ids) of particles: CELL_WEIGHT per cell plus
 *        round(particle_cost * CELL_WEIGHT) per particle in it, each at most
 *        1/32 of the average part's weight, so that no part is left empty and
 *        dKaMinPar's balancer terminates (collective). Empty when
 *        particle_cost is 0 or there are no particles: the partitioners then
 *        weigh cells equally. Integers, so that weighted splits are exact.
 */
std::vector<uint64_t> particle_weights(const DistributedMesh & mesh, int n_parts, std::span<const double> particle_cells,
                                       double particle_cost);

/**
 * @brief The global id of the block cell whose vertex average is nearest each point, ties to the lowest id
 *        (collective; every rank gives the same points). For particle_weights, before the mesh is distributed.
 */
std::vector<double> nearest_block_cells(const DistributedMesh & mesh, std::span<const std::array<double, N_DIM>> points);

/** @brief Whether this build has a graph partitioner. */
bool have_graph_partitioner();

struct MeshBlock;

/** @brief Cells of the part with the most local (owned and halo) cells, and whom its halo comes from. */
struct PartSize {
    uint64_t owned = 0;
    uint64_t halo = 0;
    int neighbors = 0;         // parts owning its halo cells
    int remote_neighbors = 0;  // of those, the parts on other nodes
    uint64_t halo_remote = 0;  // halo cells owned by parts on other nodes
};

/**
 * @brief The largest part of a partition of a whole mesh (owner of each block
 *        cell), with halo layers of cells sharing a node as in a distributed
 *        run. node_keys (per block node, the block node its periodic class is
 *        keyed by; empty without periodic pairs) joins cells across periodic
 *        seams as the run does. Parts p and q are on the same node when
 *        p / ranks_per_node == q / ranks_per_node (ranks_per_node 0: one node).
 */
PartSize largest_part(const MeshBlock & block, const std::vector<int> & owner, int n_parts, int halo_layers,
                      const std::vector<uint64_t> & node_keys = {}, int ranks_per_node = 0);

#endif // PARTITION_H
