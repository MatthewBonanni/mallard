/**
 * @file partition.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Cell partitioning for distributed runs.
 * @version 0.3
 * @date 2026-10-02
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include "partition.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

#include "comm.h"
#include "distributed_mesh.h"
#include "mesh_block.h"

#ifdef Mallard_HAS_KAMINPAR
#include <dkaminpar.h>
#endif

uint64_t hilbert_key(const std::array<double, N_DIM> & x, const std::array<double, N_DIM> & lo,
                     const std::array<double, N_DIM> & hi) {
    constexpr int bits = 63 / N_DIM;
    constexpr uint32_t max_coord = (uint32_t(1) << bits) - 1;
    std::array<uint32_t, N_DIM> X;
    for (size_t d = 0; d < N_DIM; d++) {
        const double span = hi[d] - lo[d];
        const double t = span > 0.0 ? (x[d] - lo[d]) / span : 0.0;
        X[d] = static_cast<uint32_t>(std::clamp(t, 0.0, 1.0) * max_coord);
    }
    // Skilling, "Programming the Hilbert curve" (AIP Conf. Proc. 707, 2004): axes to transpose
    for (uint32_t Q = uint32_t(1) << (bits - 1); Q > 1; Q >>= 1) {
        const uint32_t P = Q - 1;
        for (size_t i = 0; i < N_DIM; i++) {
            if (X[i] & Q) {
                X[0] ^= P;
            } else {
                const uint32_t t = (X[0] ^ X[i]) & P;
                X[0] ^= t;
                X[i] ^= t;
            }
        }
    }
    for (size_t i = 1; i < N_DIM; i++) X[i] ^= X[i - 1];
    uint32_t t = 0;
    for (uint32_t Q = uint32_t(1) << (bits - 1); Q > 1; Q >>= 1) {
        if (X[N_DIM - 1] & Q) t ^= Q - 1;
    }
    for (size_t i = 0; i < N_DIM; i++) X[i] ^= t;
    // Interleave the transposed bits, most significant first
    uint64_t key = 0;
    for (int b = bits - 1; b >= 0; b--) {
        for (size_t i = 0; i < N_DIM; i++) key = (key << 1) | ((X[i] >> b) & 1u);
    }
    return key;
}


bool have_graph_partitioner() {
#ifdef Mallard_HAS_KAMINPAR
    return true;
#else
    return false;
#endif
}


namespace {

__extension__ typedef unsigned __int128 uint128;

/** @brief floor(a * b / c), exact. */
uint64_t scaled(uint64_t a, uint64_t b, uint64_t c) { return static_cast<uint64_t>((uint128(a) * b) / c); }

} // namespace

std::vector<int> partition_hilbert(const DistributedMesh & mesh, int n_parts, std::span<const uint64_t> weights) {
    const size_t p = static_cast<size_t>(comm::size());
    const auto centers = mesh.block_cell_centers();
    std::array<double, N_DIM> lo, hi;
    lo.fill(std::numeric_limits<double>::max());
    hi.fill(std::numeric_limits<double>::lowest());
    for (const auto & x : centers) {
        for (size_t d = 0; d < N_DIM; d++) {
            lo[d] = std::min(lo[d], x[d]);
            hi[d] = std::max(hi[d], x[d]);
        }
    }
    lo = comm::allreduce(lo, comm::Op::MIN);
    hi = comm::allreduce(hi, comm::Op::MAX);
    // (key, global id, weight): key and id unique, so splitters are exact
    using Item = std::array<uint64_t, 3>;
    std::vector<Item> items(centers.size());
    for (size_t c = 0; c < centers.size(); c++) {
        items[c] = {hilbert_key(centers[c], lo, hi), mesh.first_cell() + c, weights.empty() ? 1 : weights[c]};
    }
    std::sort(items.begin(), items.end());

    // Sample sort: evenly spaced samples from every rank pick p - 1 splitters.
    // Parts come from global positions, so splitters only balance the sort
    // itself; a bounded oversampling keeps the gathered samples O(p).
    constexpr size_t MAX_SAMPLES = 64;
    const size_t n_samples = std::min(p, MAX_SAMPLES);
    std::vector<uint64_t> samples;
    for (size_t k = 0; k < n_samples && !items.empty(); k++) {
        const Item & s = items[(items.size() * k) / n_samples];
        samples.push_back(s[0]);
        samples.push_back(s[1]);
    }
    using Key = std::pair<uint64_t, uint64_t>;
    const std::vector<uint64_t> all = comm::allgatherv(samples);
    std::vector<Key> sorted_samples;
    for (size_t i = 0; i < all.size(); i += 2) sorted_samples.push_back({all[i], all[i + 1]});
    std::sort(sorted_samples.begin(), sorted_samples.end());
    std::vector<Key> splitters;
    for (size_t k = 1; k < p && !sorted_samples.empty(); k++) {
        splitters.push_back(sorted_samples[(sorted_samples.size() * k) / p]);
    }
    std::vector<std::vector<uint64_t>> send(p);
    for (const Item & item : items) {
        const Key key{item[0], item[1]};
        const size_t dest = static_cast<size_t>(std::upper_bound(splitters.begin(), splitters.end(), key) - splitters.begin());
        send[dest].insert(send[dest].end(), item.begin(), item.end());
    }
    items.clear();
    for (const auto & from : comm::alltoallv(send)) {
        for (size_t i = 0; i < from.size(); i += 3) items.push_back({from[i], from[i + 1], from[i + 2]});
    }
    std::sort(items.begin(), items.end());

    // Weight before each cell along the curve -> part, sent to each cell's block rank
    uint64_t local = 0;
    for (const Item & item : items) local += item[2];
    const std::vector<uint64_t> totals = comm::allgatherv(std::vector<uint64_t>{local});
    uint64_t before = 0, total = 0;
    for (size_t r = 0; r < totals.size(); r++) {
        if (r < static_cast<size_t>(comm::rank())) before += totals[r];
        total += totals[r];
    }
    const auto & dist = mesh.cell_distribution();
    send.assign(p, {});
    for (const Item & item : items) {
        const uint64_t g = item[1];
        const size_t r = static_cast<size_t>(std::upper_bound(dist.begin(), dist.end(), g) - dist.begin() - 1);
        send[r].push_back(g);
        send[r].push_back(scaled(before, static_cast<uint64_t>(n_parts), total));
        before += item[2];
    }
    std::vector<int> owner(mesh.n_block_cells());
    for (const auto & from : comm::alltoallv(send)) {
        for (size_t i = 0; i < from.size(); i += 2) owner[from[i] - mesh.first_cell()] = static_cast<int>(from[i + 1]);
    }
    return owner;
}

std::array<int, N_DIM> grid_shape(int n_parts, const std::array<double, N_DIM> & extent) {
    std::array<int, N_DIM> best{}, shape{};
    double best_area = std::numeric_limits<double>::max();
    auto search = [&](auto & self, size_t d, int rest) -> void {
        if (d == N_DIM - 1) {
            shape[d] = rest;
            double area = 0.0;
            for (size_t i = 0; i < N_DIM; i++) {
                double face = 1.0;
                for (size_t j = 0; j < N_DIM; j++) face *= j == i ? 1.0 : extent[j];
                area += (shape[i] - 1) * face;
            }
            if (area < best_area) {
                best_area = area;
                best = shape;
            }
            return;
        }
        // Ties go to more pieces along earlier axes: cells numbered x first
        // then sit closer in memory to their neighbors across later axes
        for (int k = rest; k >= 1; k--) {
            if (rest % k != 0) continue;
            shape[d] = k;
            self(self, d + 1, rest / k);
        }
    };
    search(search, 0, n_parts);
    return best;
}

namespace {

/** @brief Unsigned key that sorts as the double does. */
uint64_t ordered_bits(double x) {
    if (x == 0.0) x = 0.0;  // -0.0 sorts with 0.0
    const uint64_t bits = std::bit_cast<uint64_t>(x);
    return (bits >> 63) ? ~bits : bits | (uint64_t(1) << 63);
}

} // namespace

std::vector<int> partition_multijagged(const DistributedMesh & mesh, int n_parts, std::span<const uint64_t> weights) {
    const auto centers = mesh.block_cell_centers();
    std::array<double, N_DIM> lo, hi, extent;
    lo.fill(std::numeric_limits<double>::max());
    hi.fill(std::numeric_limits<double>::lowest());
    for (const auto & x : centers) {
        for (size_t d = 0; d < N_DIM; d++) {
            lo[d] = std::min(lo[d], x[d]);
            hi[d] = std::max(hi[d], x[d]);
        }
    }
    lo = comm::allreduce(lo, comm::Op::MIN);
    hi = comm::allreduce(hi, comm::Op::MAX);
    for (size_t d = 0; d < N_DIM; d++) extent[d] = std::max(hi[d] - lo[d], 0.0);
    const std::array<int, N_DIM> shape = grid_shape(n_parts, extent);

    // Each axis splits every group of the previous axes into shape[d] pieces of
    // equal weight, at keys (coordinate, global id) found by distributed bisection
    using Key = std::pair<uint64_t, uint64_t>;
    constexpr uint64_t MAX_KEY = std::numeric_limits<uint64_t>::max();
    std::vector<uint32_t> group(centers.size(), 0);
    uint32_t n_groups = 1;
    for (size_t d = 0; d < N_DIM; d++) {
        const auto f = static_cast<uint32_t>(shape[d]);
        if (f == 1) continue;
        std::vector<std::vector<std::pair<Key, uint64_t>>> weighted(n_groups);
        for (size_t c = 0; c < centers.size(); c++) {
            weighted[group[c]].push_back({{ordered_bits(centers[c][d]), mesh.first_cell() + c}, weights.empty() ? 1 : weights[c]});
        }
        std::vector<std::vector<Key>> keys(n_groups);
        std::vector<std::vector<uint64_t>> below(n_groups);  // weight of the keys before each, and the group's
        std::vector<uint64_t> size(n_groups);
        for (uint32_t g = 0; g < n_groups; g++) {
            std::sort(weighted[g].begin(), weighted[g].end());
            below[g].assign(1, 0);
            for (const auto & [key, weight] : weighted[g]) {
                keys[g].push_back(key);
                below[g].push_back(below[g].back() + weight);
            }
            size[g] = below[g].back();
        }
        weighted.clear();
        comm::allreduce(std::span<uint64_t>(size), comm::Op::SUM);
        auto count_le = [&](size_t g, const Key & k) {
            return below[g][size_t(std::upper_bound(keys[g].begin(), keys[g].end(), k) - keys[g].begin())];
        };

        // Split s of group g is the first key with more than target[s] of the group's weight at or below it
        const size_t n_splits = size_t(n_groups) * (f - 1);
        std::vector<uint64_t> target(n_splits);
        for (size_t g = 0; g < n_groups; g++) {
            for (uint32_t s = 1; s < f; s++) target[g * (f - 1) + s - 1] = scaled(size[g], s, f);
        }
        std::vector<Key> split(n_splits);
        std::vector<uint64_t> a(n_splits), b(n_splits), counts(n_splits);
        // The smallest coordinate, then the smallest id at it, with more than target keys at or below
        for (int phase = 0; phase < 2; phase++) {
            for (size_t i = 0; i < n_splits; i++) {
                a[i] = 0;
                b[i] = phase == 0 ? MAX_KEY : mesh.n_global_cells() - 1;
            }
            while (true) {
                bool done = true;
                for (size_t i = 0; i < n_splits; i++) {
                    const uint64_t mid = a[i] + (b[i] - a[i]) / 2;
                    const Key k = phase == 0 ? Key{mid, MAX_KEY} : Key{split[i].first, mid};
                    counts[i] = count_le(i / (f - 1), k);
                    done = done && a[i] == b[i];
                }
                if (done) break;
                comm::allreduce(std::span<uint64_t>(counts), comm::Op::SUM);
                for (size_t i = 0; i < n_splits; i++) {
                    if (a[i] == b[i]) continue;
                    const uint64_t mid = a[i] + (b[i] - a[i]) / 2;
                    if (counts[i] > target[i]) {
                        b[i] = mid;
                    } else {
                        a[i] = mid + 1;
                    }
                }
            }
            for (size_t i = 0; i < n_splits; i++) (phase == 0 ? split[i].first : split[i].second) = a[i];
        }

        for (size_t c = 0; c < centers.size(); c++) {
            const Key k{ordered_bits(centers[c][d]), mesh.first_cell() + c};
            const auto first = split.begin() + static_cast<std::ptrdiff_t>(size_t(group[c]) * (f - 1));
            group[c] = group[c] * f + uint32_t(std::upper_bound(first, first + (f - 1), k) - first);
        }
        n_groups *= f;
    }

    // Blocks numbered along a Hilbert curve, so that consecutive ranks (one
    // node's) hold a compact group of blocks
    const auto n_blocks = static_cast<size_t>(n_parts);
    std::array<double, N_DIM> grid_lo{}, grid_hi;
    grid_hi.fill(*std::max_element(shape.begin(), shape.end()));
    std::vector<std::pair<uint64_t, uint32_t>> blocks(n_blocks);
    for (size_t p = 0; p < n_blocks; p++) {
        std::array<double, N_DIM> center;
        size_t rest = p;
        for (size_t d = N_DIM; d-- > 0;) {
            const auto n = static_cast<size_t>(shape[d]);
            center[d] = static_cast<double>(rest % n) + 0.5;
            rest /= n;
        }
        blocks[p] = {hilbert_key(center, grid_lo, grid_hi), static_cast<uint32_t>(p)};
    }
    std::sort(blocks.begin(), blocks.end());
    std::vector<int> rank_of_block(n_blocks);
    for (size_t r = 0; r < n_blocks; r++) rank_of_block[blocks[r].second] = static_cast<int>(r);
    std::vector<int> owner(group.size());
    for (size_t c = 0; c < group.size(); c++) owner[c] = rank_of_block[group[c]];
    return owner;
}

std::vector<int> partition_graph(const DistributedMesh & mesh, int n_parts, std::span<const uint64_t> weights) {
#ifdef Mallard_HAS_KAMINPAR
    using kaminpar::dist::GlobalEdgeID;
    using kaminpar::dist::GlobalNodeID;
    using kaminpar::dist::GlobalNodeWeight;
    const auto & d = mesh.cell_distribution();
    std::vector<GlobalNodeID> vtxdist(d.begin(), d.end());
    std::vector<GlobalEdgeID> xadj(mesh.graph_offsets().begin(), mesh.graph_offsets().end());
    std::vector<GlobalNodeID> adjncy(mesh.graph_neighbors().begin(), mesh.graph_neighbors().end());
    // The same partition on every call, so per-rank caches (TENO stencils) can be reused
    kaminpar::dKaMinPar::reseed(0);
    kaminpar::dKaMinPar partitioner(comm::communicator(), 1, kaminpar::dist::create_default_context());
    partitioner.set_output_level(kaminpar::OutputLevel::QUIET);
    std::vector<GlobalNodeWeight> vwgt;
    for (const uint64_t w : weights) vwgt.push_back(static_cast<GlobalNodeWeight>(w));
    partitioner.copy_graph(vtxdist, xadj, adjncy, vwgt);
    std::vector<kaminpar::dist::BlockID> blocks(mesh.n_block_cells());
    partitioner.compute_partition(static_cast<kaminpar::dist::BlockID>(n_parts), blocks);
    return std::vector<int>(blocks.begin(), blocks.end());
#else
    (void)mesh;
    (void)n_parts;
    (void)weights;
    throw std::runtime_error("This build has no graph partitioner (configure with Mallard_ENABLE_KAMINPAR=ON).");
#endif
}

std::vector<uint64_t> particle_weights(const DistributedMesh & mesh, const int n_parts,
                                       std::span<const double> particle_cells, const double particle_cost) {
    if (!(particle_cost > 0.0) || particle_cells.empty()) return {};
    const auto per_particle = static_cast<uint64_t>(std::llround(particle_cost * double(CELL_WEIGHT)));
    std::vector<uint64_t> weights(mesh.n_block_cells(), CELL_WEIGHT);
    const uint64_t first = mesh.first_cell();
    for (const double cell : particle_cells) {
        const auto g = static_cast<uint64_t>(cell);
        if (g >= first && g - first < weights.size()) weights[g - first] += per_particle;
    }
    // The largest cap c with 32 n_parts c <= sum of min(w, c): the left side grows faster in c than the right
    const auto fits = [&](const uint64_t c) {
        uint64_t total = 0;
        for (const uint64_t w : weights) total += std::min(w, c);
        return uint128(32 * uint64_t(n_parts)) * c <= comm::allreduce(total, comm::Op::SUM);
    };
    uint64_t lo = CELL_WEIGHT;
    uint64_t hi = comm::allreduce(weights.empty() ? 0 : *std::max_element(weights.begin(), weights.end()), comm::Op::MAX);
    if (!fits(lo)) {
        hi = lo;
    } else {
        while (lo < hi) {
            const uint64_t mid = hi - (hi - lo) / 2;
            if (fits(mid)) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
    }
    for (uint64_t & w : weights) w = std::min(w, hi);
    return weights;
}

std::vector<uint64_t> particles_per_part(const DistributedMesh & mesh, const std::vector<int> & owner, const int n_parts,
                                         std::span<const double> particle_cells) {
    std::vector<uint64_t> count(static_cast<size_t>(n_parts), 0);
    const uint64_t first = mesh.first_cell();
    for (const double cell : particle_cells) {
        const auto g = static_cast<uint64_t>(cell);
        if (g < first || g - first >= owner.size()) continue;
        count[static_cast<size_t>(owner[g - first])]++;
    }
    comm::allreduce(std::span<uint64_t>(count), comm::Op::SUM);
    return count;
}

PartSize largest_part(const MeshBlock & block, const std::vector<int> & owner, const int n_parts,
                      const int halo_layers, const std::vector<uint64_t> & node_keys, const int ranks_per_node) {
    const uint64_t n_cells = block.n_cells();
    auto key = [&](const uint64_t node) { return node_keys.empty() ? node : node_keys[node]; };
    std::vector<uint64_t> node_offsets(block.n_nodes() + 1, 0);
    for (const uint64_t node : block.cell_nodes) node_offsets[key(node - block.first_node) + 1]++;
    std::partial_sum(node_offsets.begin(), node_offsets.end(), node_offsets.begin());
    std::vector<uint64_t> node_cells(node_offsets.back());
    std::vector<uint64_t> fill(node_offsets.begin(), node_offsets.end() - 1);
    for (uint64_t c = 0; c < n_cells; c++) {
        for (uint64_t k = block.cell_offsets[c]; k < block.cell_offsets[c + 1]; k++) {
            node_cells[fill[key(block.cell_nodes[k] - block.first_node)]++] = c;
        }
    }
    std::vector<std::vector<uint64_t>> owned(static_cast<size_t>(n_parts));
    for (uint64_t c = 0; c < n_cells; c++) owned[static_cast<size_t>(owner[c])].push_back(c);
    auto node_of = [&](const int part) { return ranks_per_node > 0 ? part / ranks_per_node : 0; };

    PartSize largest;
    std::vector<int> seen(n_cells, -1);
    std::vector<int> neighbor_seen(static_cast<size_t>(n_parts), -1);
    for (int p = 0; p < n_parts; p++) {
        const auto & cells = owned[static_cast<size_t>(p)];
        for (const uint64_t c : cells) seen[c] = p;
        std::vector<uint64_t> front = cells, next;
        PartSize part{cells.size(), 0, 0, 0, 0};
        for (int layer = 0; layer < halo_layers; layer++) {
            next.clear();
            for (const uint64_t c : front) {
                for (uint64_t k = block.cell_offsets[c]; k < block.cell_offsets[c + 1]; k++) {
                    const uint64_t node = key(block.cell_nodes[k] - block.first_node);
                    for (uint64_t j = node_offsets[node]; j < node_offsets[node + 1]; j++) {
                        const uint64_t other = node_cells[j];
                        if (seen[other] == p) continue;
                        seen[other] = p;
                        next.push_back(other);
                    }
                }
            }
            for (const uint64_t c : next) {
                const int q = owner[c];
                const bool remote = node_of(q) != node_of(p);
                if (remote) part.halo_remote++;
                if (neighbor_seen[static_cast<size_t>(q)] == p) continue;
                neighbor_seen[static_cast<size_t>(q)] = p;
                part.neighbors++;
                if (remote) part.remote_neighbors++;
            }
            part.halo += next.size();
            front.swap(next);
        }
        if (part.owned + part.halo > largest.owned + largest.halo) largest = part;
    }
    return largest;
}
