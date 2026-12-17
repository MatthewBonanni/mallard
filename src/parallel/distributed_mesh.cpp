/**
 * @file distributed_mesh.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Scalable setup of a distributed mesh.
 * @version 0.4
 * @date 2026-10-02
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include "distributed_mesh.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>

#include "comm.h"
#include "mesh.h"

namespace {

constexpr uint64_t NONE = ~uint64_t(0);
constexpr uint32_t NO_ZONE = ~uint32_t(0);

// A face's sorted node ids, padded with NONE (triangles in 3D)
constexpr int KEY = N_DIM == 2 ? 2 : 4;
using FaceKey = std::array<uint64_t, KEY>;

// The face matching tags each face with one word: a cell face with its cell
// and local face, a boundary face with ZONE | zone, so cell faces sort first
constexpr uint64_t ZONE = uint64_t(1) << 63;
constexpr int FACE_BITS = 3;
constexpr uint64_t MAX_CELLS = ZONE >> FACE_BITS;
// Rounds of the face matching: each sends about 60 B per hexahedron (3D) and receives as much
constexpr uint64_t MATCH_ROUNDS = 4;

uint64_t face_tag(uint64_t cell, uint64_t k) { return cell << FACE_BITS | k; }

uint64_t mix(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

uint64_t hash(const FaceKey & key) {
    uint64_t h = 0;
    for (uint64_t v : key) h = mix(h ^ v);
    return h;
}

FaceKey face_key(const std::vector<uint64_t> & nodes) {
    FaceKey key;
    if (nodes.size() > key.size()) throw std::logic_error("DistributedMesh: face with too many nodes.");
    key.fill(NONE);
    std::copy(nodes.begin(), nodes.end(), key.begin());
    std::sort(key.begin(), key.end());  // the NONE padding sorts last
    return key;
}

bool valid_cell(uint64_t n_nodes) {
    if constexpr (N_DIM == 2) return n_nodes == 3 || n_nodes == 4;
    return n_nodes == 4 || n_nodes == 5 || n_nodes == 6 || n_nodes == 8;
}

uint32_t n_cell_faces(uint32_t n_nodes) {
    if constexpr (N_DIM == 2) return n_nodes;
    return static_cast<uint32_t>(cell_local_faces(n_nodes).size());
}

/** @brief Nodes of local face k of a cell, ordered as Mesh orders them. */
void cell_face(const uint64_t * cell, uint32_t n_nodes, uint32_t k, std::vector<uint64_t> & face) {
    face.clear();
    if constexpr (N_DIM == 2) {
        face = {cell[k], cell[(k + 1) % n_nodes]};
    } else {
        for (uint8_t i : cell_local_faces(n_nodes)[k]) face.push_back(cell[i]);
    }
}

/** @brief Throw on every rank if any rank found an error (avoids a deadlock in the next collective). */
void check_all(const std::string & error) {
    if (comm::allreduce(uint32_t(!error.empty()), comm::Op::MAX) == 0) return;
    throw std::runtime_error(error.empty() ? "Mesh: invalid mesh (reported by another rank)." : error);
}

/** @brief Prefix sums of every rank's count: rank r holds [dist[r], dist[r + 1]). */
std::vector<uint64_t> distribution(uint64_t count) {
    const std::vector<uint64_t> counts = comm::allgatherv(std::vector<uint64_t>{count});
    std::vector<uint64_t> dist(counts.size() + 1, 0);
    std::partial_sum(counts.begin(), counts.end(), dist.begin() + 1);
    return dist;
}

size_t rank_in(const std::vector<uint64_t> & dist, uint64_t g) {
    return static_cast<size_t>(std::upper_bound(dist.begin(), dist.end(), g) - dist.begin() - 1);
}

PeriodicGrid::Point to_point(const std::array<double, N_DIM> & x) {
    PeriodicGrid::Point y;
    FOR_I_DIM y[i] = static_cast<rtype>(x[i]);
    return y;
}

// Signs of periodic links
constexpr uint64_t PLUS = 1, MINUS = 0;

uint64_t pack_lattice(const std::array<int8_t, 3> & l) {
    uint64_t x = 0;
    for (size_t j = 0; j < 3; j++) x |= uint64_t(uint8_t(l[j])) << (8 * j);
    return x;
}

std::array<int8_t, 3> unpack_lattice(uint64_t x) {
    std::array<int8_t, 3> l;
    for (size_t j = 0; j < 3; j++) l[j] = int8_t(uint8_t(x >> (8 * j)));
    return l;
}

} // namespace

size_t DistributedMesh::rank_of_cell(uint64_t g) const { return rank_in(cell_dist, g); }

const std::pair<uint64_t, std::array<int8_t, 3>> * DistributedMesh::periodic_class(uint64_t g) const {
    auto it = cells.periodic.find(g);
    if (it != cells.periodic.end()) return &it->second;
    it = block_periodic.find(g);
    return it == block_periodic.end() ? nullptr : &it->second;
}

uint64_t DistributedMesh::node_key(uint64_t g) const {
    const auto * c = periodic_class(g);
    return c ? c->first : g;
}

void DistributedMesh::match_periodic(const std::vector<Mesh::PeriodicPair> & pairs) {
    const size_t p = static_cast<size_t>(comm::size());
    const int me = comm::rank();
    const size_t n_pairs = pairs.size();
    // Role of every periodic zone: 2 * pair + side (0 for zone_a, 1 for zone_b)
    std::vector<uint32_t> role(block.zone_names.size(), NO_ZONE);
    for (size_t k = 0; k < n_pairs; k++) {
        for (uint32_t side = 0; side < 2; side++) {
            const std::string & zone = side ? pairs[k].zone_b : pairs[k].zone_a;
            const auto it = std::find(block.zone_names.begin(), block.zone_names.end(), zone);
            if (it == block.zone_names.end()) {
                std::string names;
                for (const auto & name : block.zone_names) names += (names.empty() ? "" : ", ") + name;
                throw std::runtime_error("Periodic zone " + zone + " is not a boundary zone of the mesh (zones: " +
                                         names + "). Pair zones of the mesh in [[periodic]] zones. See "
                                         "docs/guide/meshes.md#periodic-boundaries.");
            }
            role[static_cast<size_t>(it - block.zone_names.begin())] = static_cast<uint32_t>(2 * k + side);
        }
    }
    const std::vector<size_t> dirs = periodic_directions(pairs, periodic_classes);

    // The block's zone nodes; each pair's shortest zone edge h sets its grid
    // and tolerance, as in the serial matching
    std::vector<std::pair<uint64_t, uint64_t>> zone_nodes;  // (role, node)
    std::vector<uint64_t> ids;
    for (uint64_t f = 0; f < block.n_faces(); f++) {
        if (role[block.face_zone[f]] == NO_ZONE) continue;
        for (uint64_t k = block.face_offsets[f]; k < block.face_offsets[f + 1]; k++) {
            zone_nodes.push_back({role[block.face_zone[f]], block.face_nodes[k]});
            ids.push_back(block.face_nodes[k]);
        }
    }
    std::sort(zone_nodes.begin(), zone_nodes.end());
    zone_nodes.erase(std::unique(zone_nodes.begin(), zone_nodes.end()), zone_nodes.end());
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    const std::vector<std::array<double, N_DIM>> coords = fetch_nodes(ids);
    auto coords_of = [&](uint64_t g) -> const std::array<double, N_DIM> & {
        return coords[static_cast<size_t>(std::lower_bound(ids.begin(), ids.end(), g) - ids.begin())];
    };
    std::vector<rtype> min_edge(n_pairs, std::numeric_limits<rtype>::max());
    for (uint64_t f = 0; f < block.n_faces(); f++) {
        if (role[block.face_zone[f]] == NO_ZONE) continue;
        rtype & h = min_edge[role[block.face_zone[f]] / 2];
        const uint64_t * face_nodes = &block.face_nodes[block.face_offsets[f]];
        const uint64_t n = block.face_offsets[f + 1] - block.face_offsets[f];
        for (uint64_t k = 0; k < n; k++) {
            const auto a = to_point(coords_of(face_nodes[k])), b = to_point(coords_of(face_nodes[(k + 1) % n]));
            rtype d2 = 0.0;
            FOR_I_DIM d2 += (a[i] - b[i]) * (a[i] - b[i]);
            if (d2 > 0.0_r) h = std::min(h, std::sqrt(d2));
        }
    }
    std::vector<double> h(n_pairs);
    for (size_t k = 0; k < n_pairs; k++) h[k] = static_cast<double>(min_edge[k]);
    comm::allreduce(std::span<double>(h), comm::Op::MIN);
    std::vector<PeriodicGrid> grids;
    for (size_t k = 0; k < n_pairs; k++) grids.emplace_back(static_cast<rtype>(h[k]));

    // Each node of zone_a, translated, goes to the rank its grid cell hashes
    // to; each node of zone_b to the ranks of every cell around its own, so
    // that rank sees all the candidates the serial matching sees. Records are
    // (role, node, coordinates).
    constexpr int WIDTH = 2 + N_DIM;
    auto rank_of_grid_cell = [&](size_t k, const PeriodicGrid::Cell & c) {
        uint64_t x = mix(k);
        for (int64_t v : c) x = mix(x ^ uint64_t(v));
        return static_cast<size_t>(x % p);
    };
    auto translated = [&](size_t k, const PeriodicGrid::Point & x) { return periodic_image(pairs[k], x); };
    std::vector<std::vector<uint64_t>> send(p);
    std::vector<size_t> ranks;
    for (const auto & [r, g] : zone_nodes) {
        const size_t k = r / 2;
        const auto & x = coords_of(g);
        ranks.clear();
        if (r % 2 == 0) {
            ranks.push_back(rank_of_grid_cell(k, grids[k].cell_of(translated(k, to_point(x)))));
        } else {
            const PeriodicGrid::Cell c = grids[k].cell_of(to_point(x));
            for (int m = 0; m < PeriodicGrid::N_NEIGHBORS; m++) {
                ranks.push_back(rank_of_grid_cell(k, PeriodicGrid::neighbor(c, m)));
            }
            std::sort(ranks.begin(), ranks.end());
            ranks.erase(std::unique(ranks.begin(), ranks.end()), ranks.end());
        }
        for (size_t q : ranks) {
            send[q].insert(send[q].end(), {r, g});
            for (double v : x) send[q].push_back(std::bit_cast<uint64_t>(v));
        }
    }
    release(zone_nodes);
    comm::Received<uint64_t> received = comm::exchange(std::move(send));
    const uint64_t n_records = received.data.size() / WIDTH;
    const uint64_t * rec = received.data.data();
    // Sorted by (role, node), each node once
    std::vector<uint64_t> order(n_records);
    std::iota(order.begin(), order.end(), uint64_t(0));
    auto same_node = [&](uint64_t x, uint64_t y) { return std::equal(rec + x * WIDTH, rec + x * WIDTH + 2, rec + y * WIDTH); };
    std::sort(order.begin(), order.end(), [&](uint64_t x, uint64_t y) {
        return std::lexicographical_compare(rec + x * WIDTH, rec + x * WIDTH + 2, rec + y * WIDTH, rec + y * WIDTH + 2);
    });
    order.erase(std::unique(order.begin(), order.end(), same_node), order.end());
    auto record_point = [&](uint64_t j) {
        std::array<double, N_DIM> x;
        FOR_I_DIM x[i] = std::bit_cast<double>(rec[j * WIDTH + 2 + i]);
        return to_point(x);
    };

    // Zone sizes, each node counted by the rank of its own grid cell
    std::vector<uint64_t> b_nodes;
    std::vector<uint64_t> counts(2 * n_pairs, 0);
    for (uint64_t j : order) {
        const uint64_t r = rec[j * WIDTH], k = r / 2;
        if (r % 2 == 0) {
            counts[r]++;
        } else {
            const auto x = record_point(j);
            grids[k].insert(static_cast<uint32_t>(b_nodes.size()), x);
            b_nodes.push_back(rec[j * WIDTH + 1]);
            counts[r] += rank_of_grid_cell(k, grids[k].cell_of(x)) == static_cast<size_t>(me);
        }
    }
    comm::allreduce(std::span<uint64_t>(counts), comm::Op::SUM);
    for (size_t k = 0; k < n_pairs; k++) {
        for (size_t side = 0; side < 2; side++) {
            if (counts[2 * k + side] == 0) {
                throw std::runtime_error("Periodic zone " + (side ? pairs[k].zone_b : pairs[k].zone_a) +
                                         " is not a boundary zone of the mesh. Pair zones of the mesh in [[periodic]] "
                                         "zones. See docs/guide/meshes.md#periodic-boundaries.");
            }
        }
        if (counts[2 * k] != counts[2 * k + 1]) {
            throw std::runtime_error("Periodic zones " + pairs[k].zone_a + " and " + pairs[k].zone_b + " have " +
                                     std::to_string(counts[2 * k]) + " and " + std::to_string(counts[2 * k + 1]) +
                                     " nodes, but periodic zones need matching nodes. Make the mesh periodic in "
                                     "the generator (in Gmsh: Periodic Curve or Surface). See "
                                     "docs/guide/meshes.md#periodic-boundaries.");
        }
    }

    // Each match becomes two links (node, other, pair, sign): x_node is x_other
    // mapped by the pair (sign + 1) or back (sign - 1), at the ranks holding the nodes
    std::string error;
    send.assign(p, {});
    for (uint64_t j : order) {
        const uint64_t r = rec[j * WIDTH], k = r / 2, a = rec[j * WIDTH + 1];
        if (r % 2) continue;
        const auto x = record_point(j);
        uint32_t match = 0;
        const uint32_t n_found = grids[k].find(translated(k, x), match);
        if (n_found != 1) {
            error = "Periodic zones " + pairs[k].zone_a + " and " + pairs[k].zone_b + ": node " +
                    periodic_point_string(x) + " of " + pairs[k].zone_a + " has " +
                    (n_found ? "several matches" : "no match") + " in " + pairs[k].zone_b +
                    " after " + periodic_map_string(pairs[k]) + ".";
            continue;
        }
        const uint64_t b = b_nodes[match];
        send[rank_of_node(b)].insert(send[rank_of_node(b)].end(), {b, a, k, PLUS});
        send[rank_of_node(a)].insert(send[rank_of_node(a)].end(), {a, b, k, MINUS});
    }
    received = {};
    release(order);
    release(grids);
    release(b_nodes);
    check_all(error);
    std::vector<std::array<uint64_t, 4>> links;
    {
        const std::vector<uint64_t> data = comm::exchange(std::move(send)).data;
        for (size_t i = 0; i < data.size(); i += 4) links.push_back({data[i], data[i + 1], data[i + 2], data[i + 3]});
    }
    std::sort(links.begin(), links.end());
    auto block_point = [&](uint64_t g) { return to_point(block.node_coords[g - block.first_node]); };
    for (size_t i = 1; i < links.size(); i++) {
        const auto & [n, m, k, sign] = links[i];
        const auto & prev = links[i - 1];
        if (sign == PLUS && prev[0] == n && prev[2] == k && prev[3] == PLUS) {
            error = "Periodic zones " + pairs[k].zone_a + " and " + pairs[k].zone_b + ": node " +
                    periodic_point_string(block_point(n)) + " of " + pairs[k].zone_b + " matches several nodes.";
        }
    }
    check_all(error);

    // Classes: every node takes the lowest key its links offer, with the
    // offset the link implies, until no key changes. A class has a few nodes
    // (8 at a box corner), so this takes a few rounds; once keys settle, an
    // offer of the same key at another offset is a contradiction.
    using Lattice = std::array<int64_t, 3>;
    struct Class {
        uint64_t key;
        Lattice offset;
    };
    std::unordered_map<uint64_t, Class> classes;
    for (const auto & link : links) classes.emplace(link[0], Class{link[0], {0, 0, 0}});
    while (true) {
        // x_other = x_node - sign * T = x_key + offset - sign * e_dir
        send.assign(p, {});
        for (const auto & [n, other, k, sign] : links) {
            const Class & c = classes.at(n);
            Lattice offset = c.offset;
            offset[dirs[k]] -= sign == PLUS ? 1 : -1;
            auto & out = send[rank_of_node(other)];
            out.insert(out.end(), {other, c.key});
            for (int64_t l : offset) out.push_back(uint64_t(l));
        }
        const std::vector<uint64_t> offers = comm::exchange(std::move(send)).data;
        uint32_t changed = 0;
        for (size_t i = 0; i < offers.size(); i += 5) {
            Class & c = classes.at(offers[i]);
            const Lattice offset = {int64_t(offers[i + 2]), int64_t(offers[i + 3]), int64_t(offers[i + 4])};
            if (offers[i + 1] < c.key) {
                c = {offers[i + 1], offset};
                changed = 1;
            } else if (offers[i + 1] == c.key && offset != c.offset) {
                error = "Periodic pairs map node " + periodic_point_string(block_point(offers[i])) +
                        " onto itself (do the zones of a pair touch?).";
            }
        }
        if (comm::allreduce(changed, comm::Op::MAX) == 0) break;
        error.clear();
    }
    for (const auto & [n, c] : classes) {
        for (int64_t l : c.offset) {
            if (l < -127 || l > 127) error = "Periodic lattice offset out of range.";
        }
    }
    check_all(error);
    release(links);

    // Each rank learns the classes of its block's nodes from the ranks whose
    // node blocks hold them
    ids.assign(block.cell_nodes.begin(), block.cell_nodes.end());
    ids.insert(ids.end(), block.face_nodes.begin(), block.face_nodes.end());
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    std::vector<std::vector<uint64_t>> wanted(p);
    for (uint64_t g : ids) wanted[rank_of_node(g)].push_back(g);
    const auto asked = comm::exchange(std::move(wanted));
    std::vector<std::vector<uint64_t>> answer(p);
    for (size_t r = 0; r < p; r++) {
        for (uint64_t g : asked.from(r)) {
            const auto it = classes.find(g);
            if (it == classes.end()) {
                answer[r].insert(answer[r].end(), {NONE, 0});
                continue;
            }
            std::array<int8_t, 3> offset;
            for (size_t j = 0; j < 3; j++) offset[j] = int8_t(it->second.offset[j]);
            answer[r].insert(answer[r].end(), {it->second.key, pack_lattice(offset)});
        }
    }
    const std::vector<uint64_t> got = comm::exchange(std::move(answer)).data;
    for (size_t i = 0; i < ids.size(); i++) {
        if (got[2 * i] != NONE) block_periodic[ids[i]] = {got[2 * i], unpack_lattice(got[2 * i + 1])};
    }
}

size_t DistributedMesh::rank_of_node(uint64_t g) const { return rank_in(node_dist, g); }

DistributedMesh::DistributedMesh(MeshBlock b, const std::vector<Mesh::PeriodicPair> & periodic)
    : block(std::move(b)) {
    const size_t p = static_cast<size_t>(comm::size());
    const int me = comm::rank();
    cell_dist = distribution(block.n_cells());
    node_dist = distribution(block.n_nodes());
    std::string error;
    if (cell_dist[static_cast<size_t>(me)] != block.first_cell || node_dist[static_cast<size_t>(me)] != block.first_node) {
        error = "Mesh: blocks are not contiguous in rank order.";
    }
    check_all(block.has_polyhedra() ? "Mesh: polyhedral cells run on one rank so far; run this mesh without "
                                      "mpirun, or on one rank (issue #484)." : "");
    for (uint64_t c = 0; c < block.n_cells(); c++) {
        if (!valid_cell(block.cell_offsets[c + 1] - block.cell_offsets[c])) {
            error = "Mesh: cell " + std::to_string(block.first_cell + c) + " has an unsupported number of nodes.";
        }
    }
    for (uint64_t f = 0; f < block.n_faces(); f++) {
        const uint64_t n = block.face_offsets[f + 1] - block.face_offsets[f];
        if (N_DIM == 2 ? n != 2 : (n != 3 && n != 4)) error = "Mesh: boundary face with " + std::to_string(n) + " nodes.";
        if (block.face_zone[f] >= block.zone_names.size()) error = "Mesh: boundary zone out of range.";
    }
    for (uint64_t node : block.cell_nodes) {
        if (node >= node_dist.back()) error = "Mesh: node id " + std::to_string(node) + " out of range.";
    }
    // Face tags, and the node directory's cell * ranks + owner
    const uint64_t max_cells = std::min(MAX_CELLS, ~uint64_t(0) / p);
    if (cell_dist.back() > max_cells) error = "Mesh: more than " + std::to_string(max_cells) + " cells.";
    check_all(error);
    zones = block.zone_names;
    const uint32_t unassigned = static_cast<uint32_t>(zones.size());
    zones.push_back(block.split ? SOLID_INTERFACE_ZONE : "unassigned");
    if (!periodic.empty()) match_periodic(periodic);
    std::vector<bool> periodic_zone(zones.size(), false);
    for (const std::string & zone : periodic_classes.zones) {
        periodic_zone[static_cast<size_t>(std::find(zones.begin(), zones.end(), zone) - zones.begin())] = true;
    }

    // Every cell face and boundary face goes to the rank its node set hashes
    // to, as (key, tag); faces of periodic zones are found as interior faces
    // instead. In rounds, by another part of the hash, so that the messages,
    // sent and received at once, stay small next to the block
    constexpr int WIDTH = KEY + 1;
    std::vector<uint64_t> face;
    // post(key, tag) for every face numbered i (cell faces, then boundary faces) that visit(i) takes
    auto for_each_face = [&](auto && visit, auto && post) {
        uint64_t i = 0;
        for (uint64_t c = 0; c < block.n_cells(); c++) {
            const uint32_t n = static_cast<uint32_t>(block.cell_offsets[c + 1] - block.cell_offsets[c]);
            for (uint32_t k = 0; k < n_cell_faces(n); k++) {
                if (!visit(i++)) continue;
                cell_face(&block.cell_nodes[block.cell_offsets[c]], n, k, face);
                for (uint64_t & node : face) node = node_key(node);
                post(face_key(face), face_tag(block.first_cell + c, k));
            }
        }
        for (uint64_t f = 0; f < block.n_faces(); f++) {
            if (periodic_zone[block.face_zone[f]] || !visit(i++)) continue;
            face.assign(block.face_nodes.begin() + static_cast<std::ptrdiff_t>(block.face_offsets[f]),
                        block.face_nodes.begin() + static_cast<std::ptrdiff_t>(block.face_offsets[f + 1]));
            for (uint64_t & node : face) node = node_key(node);
            post(face_key(face), ZONE | block.face_zone[f]);
        }
    };
    // Per block cell, in local face order: the other cell or ZONE | zone. Each
    // local face has one reply, so it goes straight to the face's slot
    std::vector<uint64_t> half_offsets(block.n_cells() + 1, 0);
    for (uint64_t c = 0; c < block.n_cells(); c++) {
        half_offsets[c + 1] = half_offsets[c] + n_cell_faces(static_cast<uint32_t>(block.cell_offsets[c + 1] - block.cell_offsets[c]));
    }
    std::vector<uint64_t> half_other(half_offsets.back());
    uint64_t n_neighbors = 0, n_boundary = 0;
    // The round of every face, and the words each round sends to each rank: the lists get exactly their size
    std::vector<uint8_t> face_round(half_offsets.back() + block.n_faces());
    std::vector<uint64_t> round_count(MATCH_ROUNDS * p, 0);
    for_each_face([](uint64_t) { return true; }, [&, i = uint64_t(0)](const FaceKey & key, uint64_t) mutable {
        const uint64_t h = hash(key);
        face_round[i++] = static_cast<uint8_t>(h / p % MATCH_ROUNDS);
        round_count[h / p % MATCH_ROUNDS * p + h % p] += WIDTH;
    });
    std::vector<uint64_t> count(p, 0);
    for (uint64_t round = 0; round < MATCH_ROUNDS; round++) {
        std::vector<std::vector<uint64_t>> send(p);
        for (size_t q = 0; q < p; q++) send[q].reserve(round_count[round * p + q]);
        for_each_face([&](uint64_t i) { return face_round[i] == round; }, [&](const FaceKey & key, uint64_t tag) {
            const uint64_t h = hash(key);
            auto & out = send[h % p];
            out.insert(out.end(), key.begin(), key.end());
            out.push_back(tag);
        });
        comm::Received<uint64_t> received = comm::exchange(std::move(send));

        // Sorted by key, then tag: each face's cells come first, then the
        // boundary faces matching it. Two cells make a graph edge; one cell a
        // boundary face in the zone of the first matching boundary face (lowest
        // zone index), else unassigned. Each cell face gets the reply
        // (its tag, the other cell or ZONE | zone). Equal records are the same
        // words, so any sort gives the same order; std::sort takes twice as
        // long on some meshes' rounds.
        std::vector<std::array<uint64_t, WIDTH>> records(received.data.size() / WIDTH);
        std::memcpy(records.data(), received.data.data(), received.data.size() * sizeof(uint64_t));
        received = {};
        std::stable_sort(records.begin(), records.end());
        const uint64_t n_records = records.size();
        send.assign(p, {});
        {
            // Each record of a cell face sends one reply
            std::fill(count.begin(), count.end(), 0);
            for (uint64_t i = 0; i < n_records; i++) {
                if (records[i][KEY] < ZONE) count[rank_of_cell(records[i][KEY] >> FACE_BITS)] += 2;
            }
            for (size_t q = 0; q < p; q++) send[q].reserve(count[q]);
        }
        for (uint64_t i = 0; i < n_records;) {
            uint64_t j = i + 1;
            while (j < n_records && std::equal(records[i].begin(), records[i].begin() + KEY, records[j].begin())) j++;
            uint32_t n_cells = 0;
            while (i + n_cells < j && records[i + n_cells][KEY] < ZONE) n_cells++;
            const bool zoned = i + n_cells < j;
            const uint64_t zone = zoned ? records[i + n_cells][KEY] & ~ZONE : unassigned;
            if (n_cells == 0 && block.split) {
                // A boundary face of the other side of a split mesh
            } else if (n_cells == 0) {
                error = "Mesh: boundary face of " + zones[zone] + " is not a cell face.";
            } else if (n_cells > 2) {
                error = "Mesh: a face is shared by more than two cells.";
            } else if (n_cells == 2 &&
                       records[i][KEY] >> FACE_BITS == records[i + 1][KEY] >> FACE_BITS) {
                error = "Mesh: a cell touches itself across a periodic boundary; periodic directions need at least 3 cells.";
            } else if (n_cells == 2 && zoned) {
                error = "Mesh: boundary face of " + zones[zone] + " is an interior face.";
            } else {
                for (uint32_t m = 0; m < n_cells; m++) {
                    const uint64_t tag = records[i + m][KEY];
                    const uint64_t other = n_cells == 2 ? records[i + 1 - m][KEY] >> FACE_BITS : ZONE | zone;
                    auto & out = send[rank_of_cell(tag >> FACE_BITS)];
                    out.insert(out.end(), {tag, other});
                }
            }
            i = j;
        }
        release(records);
        check_all(error);
        received = comm::exchange(std::move(send));
        if (round + 1 == MATCH_ROUNDS) release(face_round);
        for (size_t i = 0; i < received.data.size(); i += 2) {
            const uint64_t tag = received.data[i], other = received.data[i + 1];
            half_other[half_offsets[(tag >> FACE_BITS) - block.first_cell] + (tag & ((uint64_t(1) << FACE_BITS) - 1))] = other;
            (other < ZONE ? n_neighbors : n_boundary)++;
        }
    }
    graph_offsets_.assign(block.n_cells() + 1, 0);
    boundary_offsets.assign(block.n_cells() + 1, 0);
    graph_neighbors_.reserve(n_neighbors);
    boundary.reserve(n_boundary);
    for (uint64_t c = 0; c < block.n_cells(); c++) {
        for (uint64_t h = half_offsets[c]; h < half_offsets[c + 1]; h++) {
            if (half_other[h] < ZONE) {
                graph_offsets_[c + 1]++;
                graph_neighbors_.push_back(half_other[h]);
            } else {
                boundary_offsets[c + 1]++;
                boundary.push_back({uint32_t(h - half_offsets[c]), static_cast<uint32_t>(half_other[h] & ~ZONE)});
            }
        }
    }
    std::partial_sum(graph_offsets_.begin(), graph_offsets_.end(), graph_offsets_.begin());
    std::partial_sum(boundary_offsets.begin(), boundary_offsets.end(), boundary_offsets.begin());
}

std::vector<std::array<double, N_DIM>> DistributedMesh::fetch_nodes(const std::vector<uint64_t> & sorted_ids) const {
    const size_t p = static_cast<size_t>(comm::size());
    std::vector<std::vector<uint64_t>> wanted(p);
    for (uint64_t g : sorted_ids) wanted[rank_of_node(g)].push_back(g);
    const auto asked = comm::exchange(std::move(wanted));
    std::vector<std::vector<double>> answer(p);
    for (size_t r = 0; r < p; r++) {
        for (uint64_t g : asked.from(r)) {
            const auto & x = block.node_coords[g - block.first_node];
            answer[r].insert(answer[r].end(), x.begin(), x.end());
        }
    }
    const auto got = comm::exchange(std::move(answer));
    // Ids are sorted, so the ranks' answers come back in the same order
    std::vector<std::array<double, N_DIM>> coords(sorted_ids.size());
    for (size_t k = 0; k < coords.size(); k++) FOR_I_DIM coords[k][i] = got.data[k * N_DIM + i];
    return coords;
}

std::vector<std::array<double, N_DIM>> DistributedMesh::block_cell_centers() const {
    std::vector<uint64_t> ids(block.cell_nodes);
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    const auto coords = fetch_nodes(ids);
    std::vector<std::array<double, N_DIM>> centers(block.n_cells());
    for (uint64_t c = 0; c < block.n_cells(); c++) {
        std::array<double, N_DIM> x{};
        for (uint64_t k = block.cell_offsets[c]; k < block.cell_offsets[c + 1]; k++) {
            const auto & y = coords[static_cast<size_t>(std::lower_bound(ids.begin(), ids.end(), block.cell_nodes[k]) - ids.begin())];
            FOR_I_DIM x[i] += y[i];
        }
        const double n = static_cast<double>(block.cell_offsets[c + 1] - block.cell_offsets[c]);
        FOR_I_DIM x[i] /= n;
        centers[c] = x;
    }
    return centers;
}

void DistributedMesh::append_record(std::vector<uint64_t> & out, uint32_t c) const {
    out.push_back(block.first_cell + c);
    out.push_back(static_cast<uint64_t>(owner[c]));
    if (!block.cell_zone_names.empty()) out.push_back(block.cell_zone[c]);
    out.push_back(block.cell_offsets[c + 1] - block.cell_offsets[c]);
    out.insert(out.end(), block.cell_nodes.begin() + static_cast<std::ptrdiff_t>(block.cell_offsets[c]),
               block.cell_nodes.begin() + static_cast<std::ptrdiff_t>(block.cell_offsets[c + 1]));
    out.push_back(boundary_offsets[c + 1] - boundary_offsets[c]);
    for (uint32_t i = boundary_offsets[c]; i < boundary_offsets[c + 1]; i++) {
        out.push_back(boundary[i][0]);
        out.push_back(boundary[i][1]);
    }
    if (periodic_classes.zones.empty()) return;
    // Periodic classes of the cell's nodes, as (node, key, lattice offset)
    const size_t n_at = out.size();
    out.push_back(0);
    for (uint64_t k = block.cell_offsets[c]; k < block.cell_offsets[c + 1]; k++) {
        const auto it = block_periodic.find(block.cell_nodes[k]);
        if (it == block_periodic.end()) continue;
        out.insert(out.end(), {it->first, it->second.first, pack_lattice(it->second.second)});
        out[n_at]++;
    }
}

void DistributedMesh::read_records(const std::vector<uint64_t> & from, uint8_t layer) {
    const bool periodic = !periodic_classes.zones.empty();
    {
        for (size_t i = 0; i < from.size();) {
            const uint64_t g = from[i++];
            if (layer > 0) halo_index.emplace(g, cells.gid.size());
            cells.gid.push_back(g);
            cells.owner.push_back(static_cast<int>(from[i++]));
            if (!block.cell_zone_names.empty()) cells.zone.push_back(static_cast<uint32_t>(from[i++]));
            cells.layer.push_back(layer);
            const uint64_t n = from[i++];
            cells.nodes.insert(cells.nodes.end(), &from[i], &from[i] + n);
            cells.node_offsets.push_back(cells.nodes.size());
            i += n;
            const uint64_t nb = from[i++];
            for (uint64_t k = 0; k < nb; k++, i += 2) cells.boundary.push_back({uint32_t(from[i]), uint32_t(from[i + 1])});
            cells.boundary_offsets.push_back(static_cast<uint32_t>(cells.boundary.size()));
            const uint64_t n_periodic = periodic ? from[i++] : 0;
            for (uint64_t k = 0; k < n_periodic; k++, i += 3) {
                cells.periodic.emplace(from[i], std::pair{from[i + 1], unpack_lattice(from[i + 2])});
            }
        }
    }
}

void DistributedMesh::distribute(const std::vector<int> & cell_owner) {
    const size_t p = static_cast<size_t>(comm::size());
    std::string error;
    if (cell_owner.size() != block.n_cells()) error = "DistributedMesh::distribute: one owner per block cell.";
    for (int o : cell_owner) {
        if (o < 0 || static_cast<size_t>(o) >= p) error = "DistributedMesh::distribute: owner out of range.";
    }
    check_all(error);
    owner = cell_owner;
    // The dual graph only serves the partitioner
    release(graph_offsets_);
    release(graph_neighbors_);
    send_to_owners();
}

void DistributedMesh::release_cells() {
    cells = Cells();
    release_search();
    layers = 0;
    sent = false;
}

void DistributedMesh::release_search() {
    release(halo_index);
    release(owned_nodes);
    release(searched_nodes);
    release(next_layer);
    release(directory_offsets);
    release(directory_cells);
    release(directory_owners);
}

void DistributedMesh::send_to_owners() {
    const size_t p = static_cast<size_t>(comm::size());
    release_cells();

    // Every block cell to its owner. Ranks hold increasing ranges of global
    // ids, so the owned cells arrive sorted.
    std::vector<std::vector<uint64_t>> send(p);
    for (uint32_t c = 0; c < block.n_cells(); c++) append_record(send[static_cast<size_t>(owner[c])], c);
    read_records(comm::exchange(std::move(send)).data, 0);
    owned_nodes = cells.nodes;
    for (uint64_t & node : owned_nodes) node = node_key(node);
    std::sort(owned_nodes.begin(), owned_nodes.end());
    owned_nodes.erase(std::unique(owned_nodes.begin(), owned_nodes.end()), owned_nodes.end());
    owned_nodes.shrink_to_fit();

    // Node directory: the cells using each block node (all nodes of a
    // periodic class count as its key), and their owners, sent as
    // (key, cell * ranks + owner). In rounds of increasing nodes of every
    // block, each filling the directory of its nodes, so that the messages
    // stay small next to the block. First the round of every node use and the
    // words each round sends to each rank
    std::vector<uint8_t> use_round(block.cell_nodes.size());
    std::vector<uint64_t> round_count(MATCH_ROUNDS * p, 0);
    for (size_t k = 0; k < block.cell_nodes.size(); k++) {
        const uint64_t key = node_key(block.cell_nodes[k]);
        const size_t q = rank_of_node(key);
        use_round[k] = static_cast<uint8_t>((key - node_dist[q]) * MATCH_ROUNDS / (node_dist[q + 1] - node_dist[q]));
        round_count[use_round[k] * p + q] += 2;
    }
    {
        std::vector<std::vector<uint64_t>> counts(p, std::vector<uint64_t>(1, 0));
        for (size_t q = 0; q < p; q++) {
            for (uint64_t round = 0; round < MATCH_ROUNDS; round++) counts[q][0] += round_count[round * p + q] / 2;
        }
        uint64_t total = 0;
        for (uint64_t n : comm::exchange(std::move(counts)).data) total += n;
        directory_offsets.assign(block.n_nodes() + 1, 0);
        directory_cells.reserve(total);
        directory_owners.reserve(total);
    }
    for (uint64_t round = 0; round < MATCH_ROUNDS; round++) {
        send.assign(p, {});
        for (size_t q = 0; q < p; q++) send[q].reserve(round_count[round * p + q]);
        for (uint32_t c = 0; c < block.n_cells(); c++) {
            for (uint64_t k = block.cell_offsets[c]; k < block.cell_offsets[c + 1]; k++) {
                if (use_round[k] != round) continue;
                const uint64_t key = node_key(block.cell_nodes[k]);
                send[rank_of_node(key)].insert(send[rank_of_node(key)].end(), {key, (block.first_cell + c) * p + uint64_t(owner[c])});
            }
        }
        const std::vector<uint64_t> uses = comm::exchange(std::move(send)).data;
        // This round's nodes of the block: [lo, hi)
        const uint64_t n = block.n_nodes(), lo = (round * n + MATCH_ROUNDS - 1) / MATCH_ROUNDS,
                       hi = ((round + 1) * n + MATCH_ROUNDS - 1) / MATCH_ROUNDS;
        for (size_t i = 0; i < uses.size(); i += 2) directory_offsets[uses[i] - block.first_node + 1]++;
        for (uint64_t m = lo; m < hi; m++) directory_offsets[m + 1] += directory_offsets[m];
        directory_cells.resize(directory_offsets[hi]);
        directory_owners.resize(directory_offsets[hi]);
        std::vector<uint64_t> fill(directory_offsets.begin() + static_cast<std::ptrdiff_t>(lo),
                                   directory_offsets.begin() + static_cast<std::ptrdiff_t>(hi));
        for (size_t i = 0; i < uses.size(); i += 2) {
            const uint64_t j = fill[uses[i] - block.first_node - lo]++;
            directory_cells[j] = uses[i + 1] / p;
            directory_owners[j] = int(uses[i + 1] % p);
        }
    }
    release(use_round);

    // Halo layer 1: at every node shared by several owners, each owner gets
    // the cells there that it does not own
    send.assign(p, {});
    std::vector<int> owners;
    for (uint64_t n = 0; n < block.n_nodes(); n++) {
        owners.clear();
        for (uint64_t i = directory_offsets[n]; i < directory_offsets[n + 1]; i++) owners.push_back(directory_owners[i]);
        std::sort(owners.begin(), owners.end());
        owners.erase(std::unique(owners.begin(), owners.end()), owners.end());
        if (owners.size() < 2) continue;
        for (int o : owners) {
            for (uint64_t i = directory_offsets[n]; i < directory_offsets[n + 1]; i++) {
                if (directory_owners[i] != o) send[static_cast<size_t>(o)].insert(send[static_cast<size_t>(o)].end(), {directory_cells[i], uint64_t(directory_owners[i])});
            }
        }
    }
    next_layer.clear();
    const std::vector<uint64_t> pushed = comm::exchange(std::move(send)).data;
    for (size_t i = 0; i < pushed.size(); i += 2) next_layer.push_back({pushed[i], int(pushed[i + 1])});
    std::sort(next_layer.begin(), next_layer.end());
    next_layer.erase(std::unique(next_layer.begin(), next_layer.end()), next_layer.end());
    sent = true;
}

void DistributedMesh::grow_layer() {
    const size_t p = static_cast<size_t>(comm::size());
    const uint8_t layer = static_cast<uint8_t>(layers + 1);
    std::vector<std::pair<uint64_t, int>> found;
    if (layer == 1) {
        found.swap(next_layer);
    } else {
        // Ask the directory for the cells around the previous layer's nodes;
        // the cells around nodes of owned cells are all here already
        std::vector<std::vector<uint64_t>> query(p);
        for (uint32_t i = 0; i < cells.gid.size(); i++) {
            if (cells.layer[i] != layer - 1) continue;
            for (uint64_t k = cells.node_offsets[i]; k < cells.node_offsets[i + 1]; k++) {
                const uint64_t node = node_key(cells.nodes[k]);
                if (std::binary_search(owned_nodes.begin(), owned_nodes.end(), node)) continue;
                if (searched_nodes.insert(node).second) query[rank_of_node(node)].push_back(node);
            }
        }
        const auto asked = comm::exchange(std::move(query));
        std::vector<std::vector<uint64_t>> answer(p);
        for (size_t r = 0; r < p; r++) {
            for (uint64_t node : asked.from(r)) {
                const uint64_t n = node - block.first_node;
                for (uint64_t i = directory_offsets[n]; i < directory_offsets[n + 1]; i++) {
                    answer[r].insert(answer[r].end(), {directory_cells[i], uint64_t(directory_owners[i])});
                }
            }
        }
        const auto n_owned = cells.gid.begin() + std::count(cells.layer.begin(), cells.layer.end(), 0);
        const std::vector<uint64_t> around = comm::exchange(std::move(answer)).data;
        for (size_t i = 0; i < around.size(); i += 2) {
            const uint64_t g = around[i];
            if (std::binary_search(cells.gid.begin(), n_owned, g) || halo_index.count(g)) continue;
            found.push_back({g, int(around[i + 1])});
        }
        std::sort(found.begin(), found.end());
        found.erase(std::unique(found.begin(), found.end()), found.end());
    }

    // Fetch the new cells from the ranks whose blocks hold them, in global order
    std::vector<std::vector<uint64_t>> wanted(p);
    for (const auto & [g, o] : found) wanted[rank_of_cell(g)].push_back(g);
    const auto asked = comm::exchange(std::move(wanted));
    std::vector<std::vector<uint64_t>> records(p);
    for (size_t r = 0; r < p; r++) {
        for (uint64_t g : asked.from(r)) append_record(records[r], static_cast<uint32_t>(g - block.first_cell));
    }
    read_records(comm::exchange(std::move(records)).data, layer);
    layers = layer;
}

std::shared_ptr<Mesh> DistributedMesh::build_local_mesh(int halo_layers, Distribution & dist,
                                                        const CellNumbering & cell_order) & {
    return local_mesh(halo_layers, dist, cell_order, false);
}

std::shared_ptr<Mesh> DistributedMesh::build_local_mesh(int halo_layers, Distribution & dist,
                                                        const CellNumbering & cell_order) && {
    return local_mesh(halo_layers, dist, cell_order, true);
}

std::shared_ptr<Mesh> DistributedMesh::local_mesh(int halo_layers, Distribution & dist, const CellNumbering & cell_order,
                                                  bool last) {
    if (!sent) send_to_owners();
    while (layers < halo_layers) grow_layer();
    release_search();
    const uint32_t n_local = static_cast<uint32_t>(std::count_if(cells.layer.begin(), cells.layer.end(),
                                           [&](uint8_t l) { return l <= halo_layers; }));

    // Nodes, numbered in order of first use
    std::vector<uint64_t> sorted_ids(cells.nodes.begin(), cells.nodes.begin() + static_cast<std::ptrdiff_t>(cells.node_offsets[n_local]));
    std::sort(sorted_ids.begin(), sorted_ids.end());
    sorted_ids.erase(std::unique(sorted_ids.begin(), sorted_ids.end()), sorted_ids.end());
    sorted_ids.shrink_to_fit();
    constexpr uint32_t UNNUMBERED = ~uint32_t(0);
    std::vector<uint32_t> local_of_sorted(sorted_ids.size(), UNNUMBERED);
    auto local_node = [&](uint64_t g) -> uint32_t & {
        return local_of_sorted[static_cast<size_t>(std::lower_bound(sorted_ids.begin(), sorted_ids.end(), g) - sorted_ids.begin())];
    };
    std::vector<uint64_t> node_ids;
    node_ids.reserve(sorted_ids.size());
    CellNodes local_cells;
    local_cells.offsets.reserve(n_local + 1);
    local_cells.nodes.reserve(cells.node_offsets[n_local]);
    for (uint32_t i = 0; i < n_local; i++) {
        for (uint64_t k = cells.node_offsets[i]; k < cells.node_offsets[i + 1]; k++) {
            uint32_t & local = local_node(cells.nodes[k]);
            if (local == UNNUMBERED) {
                local = static_cast<uint32_t>(node_ids.size());
                node_ids.push_back(cells.nodes[k]);
            }
            local_cells.nodes.push_back(local);
        }
        local_cells.offsets.push_back(static_cast<uint32_t>(local_cells.nodes.size()));
    }
    std::vector<std::array<rtype, N_DIM>> nodes(node_ids.size());
    {
        const auto coords = fetch_nodes(sorted_ids);
        for (size_t j = 0; j < sorted_ids.size(); j++) FOR_I_DIM nodes[local_of_sorted[j]][i] = static_cast<rtype>(coords[j][i]);
    }

    // Faces on the global boundary; the remaining one-sided faces border other ranks
    std::vector<Mesh::BoundaryFace> boundary_faces;
    std::vector<uint64_t> face;
    for (uint32_t i = 0; i < n_local; i++) {
        const uint32_t n = static_cast<uint32_t>(cells.node_offsets[i + 1] - cells.node_offsets[i]);
        for (uint32_t b = cells.boundary_offsets[i]; b < cells.boundary_offsets[i + 1]; b++) {
            cell_face(&cells.nodes[cells.node_offsets[i]], n, cells.boundary[b][0], face);
            std::vector<uint32_t> local;
            for (uint64_t node : face) local.push_back(local_node(node));
            boundary_faces.push_back({std::move(local), zones[cells.boundary[b][1]]});
        }
    }
    release(sorted_ids);
    release(local_of_sorted);
    // Periodic classes of the local nodes, keyed by their first local node
    PeriodicNodes classes = periodic_classes;
    if (!classes.zones.empty()) {
        std::vector<std::pair<uint64_t, uint32_t>> by_key(node_ids.size());  // (global key, local node)
        classes.key.resize(node_ids.size());
        classes.lattice.resize(node_ids.size());
        for (uint32_t j = 0; j < node_ids.size(); j++) {
            const auto it = cells.periodic.find(node_ids[j]);
            const bool found = it != cells.periodic.end();
            by_key[j] = {found ? it->second.first : node_ids[j], j};
            classes.lattice[j] = found ? it->second.second : std::array<int8_t, 3>{0, 0, 0};
        }
        std::sort(by_key.begin(), by_key.end());
        for (size_t i = 0; i < by_key.size(); i++) {
            classes.key[by_key[i].second] = i > 0 && by_key[i - 1].first == by_key[i].first ? classes.key[by_key[i - 1].second]
                                                                                           : by_key[i].second;
        }
    }
    // Owned cells and each halo layer, each numbered by locality
    std::vector<uint32_t> group_ends;
    for (uint32_t i = 0; i < n_local; i++) {
        if (i + 1 == n_local || cells.layer[i + 1] != cells.layer[i]) group_ends.push_back(i + 1);
    }
    LocalityOrder numbered = locality_order(cell_order, nodes, local_cells, group_ends, classes.key);
    const std::vector<uint32_t> & order = numbered.order;
    CellNodes ordered_cells;
    ordered_cells.offsets.reserve(n_local + 1);
    ordered_cells.nodes.reserve(local_cells.nodes.size());
    std::vector<int> owners(n_local);
    dist = Distribution();
    dist.halo_layers = static_cast<uint8_t>(halo_layers);
    dist.global_cell.resize(n_local);
    dist.layer.resize(n_local);
    for (uint32_t i = 0; i < n_local; i++) {
        ordered_cells.add(local_cells[order[i]]);
        owners[i] = cells.owner[order[i]];
        dist.global_cell[i] = cells.gid[order[i]];
        dist.layer[i] = cells.layer[order[i]];
    }
    local_cells = {};
    dist.n_owned = static_cast<uint32_t>(std::count(dist.layer.begin(), dist.layer.end(), 0));
    plan_halo_exchange(dist, std::vector<int>(owners.begin() + dist.n_owned, owners.end()));
    release(owners);

    std::vector<uint32_t> cell_zone;
    if (!block.cell_zone_names.empty()) {
        cell_zone.resize(n_local);
        for (uint32_t i = 0; i < n_local; i++) cell_zone[i] = cells.zone[order[i]];
    }
    release(numbered.order);
    // Deeper halos later start again from the block and the owners
    release_cells();
    if (last) {
        MeshBlock names;
        names.cell_zone_names = std::move(block.cell_zone_names);
        block = std::move(names);
        release(block_periodic);
        release(boundary_offsets);
        release(boundary);
        release(owner);
    }

    auto mesh = std::make_shared<Mesh>();
    // Global ids first: they order the faces and neighbor lists like the serial mesh's
    mesh->cell_order_choice = numbered.choice;
    mesh->structured_blocks = numbered.blocks;
    mesh->h_global_cell_id = dist.global_cell;
    mesh->n_global_cells = n_global_cells();
    mesh->h_global_node_id = std::move(node_ids);
    mesh->n_global_nodes = node_dist.back();
    mesh->n_owned_cells = dist.n_owned;
    mesh->n_interior_cells = numbered.n_interior;
    mesh->init_from_connectivity(std::move(nodes), std::move(ordered_cells), boundary_faces, PARTITION_ZONE, std::move(classes));
    if (!block.cell_zone_names.empty()) {
        mesh->cell_zone_names = block.cell_zone_names;
        mesh->h_cell_zone = std::move(cell_zone);
    }
    mesh->n_reconstructed_cells =
        static_cast<uint32_t>(std::count_if(dist.layer.begin(), dist.layer.end(), [](uint8_t l) { return l <= 1; }));
    for (uint32_t k = 0; k < mesh->h_offsets_faces_of_cell(mesh->n_reconstructed_cells); k++) {
        mesh->n_state_faces_count = std::max(mesh->n_state_faces_count, mesh->h_faces_of_cell(k) + 1);
    }
    mesh->n_complete_cells =
        static_cast<uint32_t>(std::count_if(dist.layer.begin(), dist.layer.end(), [&](uint8_t l) { return l < halo_layers; }));
    return mesh;
}

std::shared_ptr<Mesh> restrict_local_mesh(const Mesh & mesh, Distribution & dist, const std::vector<uint8_t> & keep,
                                          std::vector<int32_t> & new_cell, std::vector<int32_t> & new_face) {
    const uint32_t n_owned = mesh.n_owned();
    if (keep.size() != mesh.n_cells ||
        !std::all_of(keep.begin(), keep.begin() + n_owned, [](uint8_t k) { return k; })) {
        throw std::logic_error("restrict_local_mesh: every owned cell must be kept");
    }
    new_cell.assign(mesh.n_cells, -1);
    std::vector<uint32_t> old_cell;
    for (uint32_t c = 0; c < mesh.n_cells; c++) {
        if (!keep[c]) continue;
        new_cell[c] = static_cast<int32_t>(old_cell.size());
        old_cell.push_back(c);
    }
    const uint32_t n_kept = static_cast<uint32_t>(old_cell.size());

    // The kept cells' nodes, in their present order
    std::vector<int32_t> new_node(mesh.n_nodes, -1);
    for (const uint32_t c : old_cell) {
        for (uint32_t k = 0; k < mesh.h_n_nodes_of_cell(c); k++) new_node[mesh.h_node_of_cell(c, k)] = 0;
    }
    std::vector<uint32_t> old_node;
    for (uint32_t n = 0; n < mesh.n_nodes; n++) {
        if (new_node[n] < 0) continue;
        new_node[n] = static_cast<int32_t>(old_node.size());
        old_node.push_back(n);
    }
    std::vector<std::array<rtype, N_DIM>> nodes(old_node.size());
    for (size_t j = 0; j < old_node.size(); j++) FOR_I_DIM nodes[j][i] = mesh.h_node_coords(old_node[j], i);
    CellNodes cells;
    cells.offsets.reserve(n_kept + 1);
    for (const uint32_t c : old_cell) {
        for (uint32_t k = 0; k < mesh.h_n_nodes_of_cell(c); k++) {
            cells.nodes.push_back(static_cast<uint32_t>(new_node[mesh.h_node_of_cell(c, k)]));
        }
        cells.offsets.push_back(static_cast<uint32_t>(cells.nodes.size()));
    }
    // Faces towards dropped cells join the partition zone
    std::vector<Mesh::BoundaryFace> boundary_faces;
    for (const FaceZone & zone : mesh.h_face_zones()) {
        if (zone.get_type() != FaceZoneType::BOUNDARY || zone.get_name() == PARTITION_ZONE) continue;
        for (size_t i = 0; i < zone.h_faces.extent(0); i++) {
            const uint32_t f = zone.h_faces(i);
            if (!keep[static_cast<uint32_t>(mesh.h_cells_of_face(f, 0))]) continue;
            Mesh::BoundaryFace face{{}, zone.get_name()};
            for (uint32_t k = 0; k < mesh.h_n_nodes_of_face(f); k++) {
                face.nodes.push_back(static_cast<uint32_t>(new_node[mesh.h_node_of_face(f, k)]));
            }
            boundary_faces.push_back(std::move(face));
        }
    }
    // Periodic classes keyed by their first kept node
    PeriodicNodes classes{mesh.periodic_zones, mesh.periodic_translations, mesh.periodic_rotation, {}, {}};
    if (!mesh.h_node_key.empty()) {
        std::vector<int32_t> class_key(mesh.n_nodes, -1);
        classes.key.resize(old_node.size());
        classes.lattice.resize(old_node.size());
        for (uint32_t j = 0; j < old_node.size(); j++) {
            int32_t & key = class_key[mesh.h_node_key[old_node[j]]];
            if (key < 0) key = static_cast<int32_t>(j);
            classes.key[j] = static_cast<uint32_t>(key);
            classes.lattice[j] = mesh.h_node_lattice[old_node[j]];
        }
    }

    Distribution kept;
    kept.n_owned = dist.n_owned;
    kept.halo_layers = dist.halo_layers;
    kept.neighbors = dist.neighbors;
    kept.send_cells = dist.send_cells;
    for (const uint32_t c : old_cell) {
        kept.global_cell.push_back(dist.global_cell[c]);
        kept.layer.push_back(dist.layer[c]);
    }
    for (const auto & recv : dist.recv_cells) {
        std::vector<uint32_t> cells_of;
        for (const uint32_t c : recv) {
            if (new_cell[c] < 0) throw std::logic_error("restrict_local_mesh: a received cell is dropped");
            cells_of.push_back(static_cast<uint32_t>(new_cell[c]));
        }
        kept.recv_cells.push_back(std::move(cells_of));
    }

    auto out = std::make_shared<Mesh>();
    out->set_type(mesh.get_type());
    out->cell_order_choice = mesh.cell_order_choice;
    out->structured_blocks = mesh.structured_blocks;
    out->h_global_cell_id = kept.global_cell;
    out->n_global_cells = mesh.n_global_cells;
    for (const uint32_t n : old_node) out->h_global_node_id.push_back(mesh.h_global_node_id[n]);
    out->n_global_nodes = mesh.n_global_nodes;
    out->n_owned_cells = mesh.n_owned_cells;
    out->n_interior_cells = mesh.n_interior_cells;
    out->high_order_faces = mesh.high_order_faces;
    out->init_from_connectivity(std::move(nodes), std::move(cells), boundary_faces, PARTITION_ZONE, std::move(classes));
    out->cell_zone_names = mesh.cell_zone_names;
    for (uint32_t c = 0; c < mesh.h_cell_zone.size(); c++) {
        if (keep[c]) out->h_cell_zone.push_back(mesh.h_cell_zone[c]);
    }
    // Every kept cell keeps its faces in their local order
    new_face.assign(mesh.n_faces, -1);
    for (const uint32_t c : old_cell) {
        const uint32_t d = static_cast<uint32_t>(new_cell[c]);
        if (out->h_n_faces_of_cell(d) != mesh.h_n_faces_of_cell(c)) {
            throw std::logic_error("restrict_local_mesh: faces differ");
        }
        for (uint32_t k = 0; k < mesh.h_n_faces_of_cell(c); k++) {
            int32_t & f = new_face[mesh.h_face_of_cell(c, k)];
            const int32_t g = static_cast<int32_t>(out->h_face_of_cell(d, k));
            if (f >= 0 && f != g) throw std::logic_error("restrict_local_mesh: a face splits");
            f = g;
        }
    }
    out->n_reconstructed_cells = mesh.n_reconstructed_cells;
    for (uint32_t k = 0; k < out->h_offsets_faces_of_cell(out->n_reconstructed()); k++) {
        out->n_state_faces_count = std::max(out->n_state_faces_count, out->h_faces_of_cell(k) + 1);
    }
    // Cells keep all their vertex neighbors up to the first that lost one
    const VertexNeighbors & neighbors = mesh.vertex_neighbors();
    uint32_t complete = 0;
    for (; complete < std::min(n_kept, mesh.n_complete()) && old_cell[complete] == complete; complete++) {
        bool whole = true;
        for (uint32_t k = neighbors.h_offsets(complete); k < neighbors.h_offsets(complete + 1); k++) {
            whole = whole && keep[neighbors.h_cells(k)];
        }
        if (!whole) break;
    }
    out->n_complete_cells = complete;
    dist = std::move(kept);
    return out;
}
