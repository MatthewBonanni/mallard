/**
 * @file distributed_mesh_test.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief The scalable distributed setup reproduces the setup from a global mesh.
 * @version 0.4
 * @date 2026-10-02
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <span>
#include <unordered_map>
#include <string>
#include <utility>
#include <vector>

#include "comm.h"
#include "distributed_mesh.h"
#include "distribution.h"
#include "gmsh_fixtures.h"
#include "mesh.h"
#include "mesh_block.h"
#include "partition.h"
#include "periodic.h"
#include "test_fixtures.h"

namespace {

// The serial meshes keep the global numbering, which the references index by
std::vector<std::string> mesh_inputs() {
    if constexpr (N_DIM == 2) {
        return {"type = \"cartesian_tri\"\nNx = 9\nNy = 7\ncell_order = \"input\"\n",
                "type = \"wedge\"\nNx = 11\nNy = 6\ncell_order = \"input\"\n"};
    }
    return {"type = \"cartesian_mixed\"\nNx = 6\nNy = 3\nNz = 3\ncell_order = \"input\"\n",
            "type = \"cartesian_tet\"\nNx = 3\nNy = 3\nNz = 2\ncell_order = \"input\"\n"};
}

/**
 * @brief Reference: the local mesh built from the whole mesh, which every
 *        rank holds (the setup before DistributedMesh).
 */
std::shared_ptr<Mesh> build_local_mesh_from_global(Mesh & global, const std::vector<int> & owner, int halo_layers,
                                       Distribution & dist) {
    const int me = comm::rank();
    const uint32_t n_global = global.n_cells;
    if (owner.size() != n_global) throw std::invalid_argument("build_local_mesh: one owner per cell");

    // Vertex neighbors on the global mesh
    std::vector<std::vector<uint32_t>> cells_of_node(global.n_nodes);
    for (uint32_t c = 0; c < n_global; c++) {
        for (uint32_t k = 0; k < global.h_n_nodes_of_cell(c); k++) {
            cells_of_node[global.h_node_of_cell(c, k)].push_back(c);
        }
    }

    // Owned cells, then halo layers by breadth-first search over vertex neighbors
    std::vector<int32_t> local_of(n_global, -1);
    dist = Distribution();
    dist.halo_layers = static_cast<uint8_t>(halo_layers);
    for (uint32_t c = 0; c < n_global; c++) {
        if (owner[c] != me) continue;
        local_of[c] = static_cast<int32_t>(dist.global_cell.size());
        dist.global_cell.push_back(c);
        dist.layer.push_back(0);
    }
    dist.n_owned = static_cast<uint32_t>(dist.global_cell.size());
    // Owned cells with a vertex neighbor on another rank last (one vertex layer, as build_local_mesh's default)
    auto near = [&](uint64_t c) {
        for (uint32_t k = 0; k < global.h_n_nodes_of_cell(uint32_t(c)); k++) {
            for (uint32_t nb : cells_of_node[global.h_node_of_cell(uint32_t(c), k)]) {
                if (owner[nb] != me) return true;
            }
        }
        return false;
    };
    std::stable_partition(dist.global_cell.begin(), dist.global_cell.end(), [&](uint64_t c) { return !near(c); });
    for (uint32_t i = 0; i < dist.n_owned; i++) local_of[dist.global_cell[i]] = static_cast<int32_t>(i);
    size_t layer_begin = 0;
    for (int l = 1; l <= halo_layers; l++) {
        const size_t layer_end = dist.global_cell.size();
        std::vector<uint32_t> next;
        for (size_t i = layer_begin; i < layer_end; i++) {
            const uint32_t c = static_cast<uint32_t>(dist.global_cell[i]);
            for (uint32_t k = 0; k < global.h_n_nodes_of_cell(c); k++) {
                for (uint32_t nb : cells_of_node[global.h_node_of_cell(c, k)]) {
                    if (local_of[nb] == -1) {
                        local_of[nb] = -2;
                        next.push_back(nb);
                    }
                }
            }
        }
        std::sort(next.begin(), next.end());
        for (uint32_t c : next) {
            local_of[c] = static_cast<int32_t>(dist.global_cell.size());
            dist.global_cell.push_back(c);
            dist.layer.push_back(static_cast<uint8_t>(l));
        }
        layer_begin = layer_end;
    }

    // Local nodes and cells
    std::unordered_map<uint32_t, uint32_t> local_node;
    std::vector<std::array<rtype, N_DIM>> nodes;
    std::vector<std::vector<uint32_t>> cells(dist.global_cell.size());
    for (size_t i = 0; i < dist.global_cell.size(); i++) {
        const uint32_t c = static_cast<uint32_t>(dist.global_cell[i]);
        for (uint32_t k = 0; k < global.h_n_nodes_of_cell(c); k++) {
            const uint32_t gn = global.h_node_of_cell(c, k);
            auto [it, inserted] = local_node.emplace(gn, nodes.size());
            if (inserted) {
                std::array<rtype, N_DIM> x;
                for (size_t d = 0; d < N_DIM; d++) x[d] = global.h_node_coords(gn, d);
                nodes.push_back(x);
            }
            cells[i].push_back(it->second);
        }
    }

    // Boundary faces: global boundary zones, and faces towards non-local cells
    std::vector<const std::string *> zone_of_face(global.n_faces, nullptr);
    std::vector<std::string> zone_names;
    zone_names.reserve(global.n_face_zones());
    for (FaceZone & zone : *global.face_zones()) {
        if (zone.get_type() != FaceZoneType::BOUNDARY) continue;
        zone_names.push_back(zone.get_name());
    }
    {
        size_t k = 0;
        for (FaceZone & zone : *global.face_zones()) {
            if (zone.get_type() != FaceZoneType::BOUNDARY) continue;
            for (uint32_t i = 0; i < zone.n_faces(); i++) zone_of_face[zone.h_faces(i)] = &zone_names[k];
            k++;
        }
    }
    std::vector<Mesh::BoundaryFace> boundary_faces;
    for (uint64_t g : dist.global_cell) {
        const uint32_t c = static_cast<uint32_t>(g);
        for (uint32_t k = 0; k < global.h_n_faces_of_cell(c); k++) {
            const uint32_t f = global.h_face_of_cell(c, k);
            const int32_t c0 = global.h_cells_of_face(f, 0), c1 = global.h_cells_of_face(f, 1);
            const int32_t other = (c0 == static_cast<int32_t>(c)) ? c1 : c0;
            std::string zone;
            if (other < 0) {
                zone = zone_of_face[f] ? *zone_of_face[f] : "unassigned";
            } else if (local_of[static_cast<size_t>(other)] < 0) {
                zone = PARTITION_ZONE;
            } else {
                continue;
            }
            std::vector<uint32_t> face_nodes;
            for (uint32_t j = 0; j < global.h_n_nodes_of_face(f); j++) {
                face_nodes.push_back(local_node.at(global.h_node_of_face(f, j)));
            }
            boundary_faces.push_back({std::move(face_nodes), zone});
        }
    }

    auto local = std::make_shared<Mesh>();
    // Global ids first: they order the faces and neighbor lists like the serial mesh's
    local->h_global_cell_id = dist.global_cell;
    local->n_global_cells = n_global;
    local->n_owned_cells = dist.n_owned;
    local->init_from_connectivity(nodes, cells, boundary_faces);
    local->n_reconstructed_cells =
        static_cast<uint32_t>(std::count_if(dist.layer.begin(), dist.layer.end(), [](uint8_t l) { return l <= 1; }));
    local->n_complete_cells =
        static_cast<uint32_t>(std::count_if(dist.layer.begin(), dist.layer.end(), [&](uint8_t l) { return l < halo_layers; }));

    std::vector<int> halo_owner;
    for (size_t i = dist.n_owned; i < dist.global_cell.size(); i++) halo_owner.push_back(owner[dist.global_cell[i]]);
    plan_halo_exchange(dist, halo_owner);
    return local;
}

using Point = std::array<rtype, N_DIM>;

/** @brief Face centroids of every boundary zone, sorted. */
std::map<std::string, std::vector<Point>> zone_faces(Mesh & mesh) {
    std::map<std::string, std::vector<Point>> zones;
    for (FaceZone & zone : *mesh.face_zones()) {
        auto & points = zones[zone.get_name()];
        for (uint32_t j = 0; j < zone.n_faces(); j++) {
            Point x;
            FOR_I_DIM x[i] = mesh.h_face_coords(zone.h_faces(j), i);
            points.push_back(x);
        }
        std::sort(points.begin(), points.end());
    }
    return zones;
}

void expect_same(Mesh & mesh, const Distribution & dist, Mesh & ref, const Distribution & ref_dist) {
    EXPECT_EQ(dist.n_owned, ref_dist.n_owned);
    ASSERT_EQ(dist.global_cell, ref_dist.global_cell);
    EXPECT_EQ(dist.layer, ref_dist.layer);
    EXPECT_EQ(dist.neighbors, ref_dist.neighbors);
    EXPECT_EQ(dist.send_cells, ref_dist.send_cells);
    EXPECT_EQ(dist.recv_cells, ref_dist.recv_cells);
    EXPECT_EQ(mesh.h_global_cell_id, ref.h_global_cell_id);
    EXPECT_EQ(mesh.n_global_cells, ref.n_global_cells);
    EXPECT_EQ(mesh.n_reconstructed(), ref.n_reconstructed());
    EXPECT_EQ(mesh.n_complete(), ref.n_complete());
    ASSERT_EQ(mesh.n_cells, ref.n_cells);
    EXPECT_EQ(mesh.n_nodes, ref.n_nodes);
    EXPECT_EQ(mesh.n_faces, ref.n_faces);
    for (uint32_t c = 0; c < mesh.n_cells; c++) {
        ASSERT_EQ(mesh.h_n_nodes_of_cell(c), ref.h_n_nodes_of_cell(c));
        for (uint32_t k = 0; k < mesh.h_n_nodes_of_cell(c); k++) {
            FOR_I_DIM ASSERT_EQ(mesh.h_node_coords(mesh.h_node_of_cell(c, k), i),
                                ref.h_node_coords(ref.h_node_of_cell(c, k), i));
        }
        EXPECT_EQ(mesh.h_cell_volume(c), ref.h_cell_volume(c));
        FOR_I_DIM EXPECT_EQ(mesh.h_cell_coords(c, i), ref.h_cell_coords(c, i));
    }
    EXPECT_EQ(zone_faces(mesh), zone_faces(ref));
}

} // namespace

/**
 * @brief The distributed setup (face matching by hashing, migration, halo
 *        layers by distributed search, regrowing them, and the last build that
 *        frees the block) must build exactly
 *        the local meshes and exchange plans that the global-mesh setup builds
 *        for the same owners, so solutions stay rank-count independent.
 */
TEST(DistributedMeshTest, LocalMeshesMatchTheSetupFromTheGlobalMesh) {
    for (const std::string & mesh_input : mesh_inputs()) {
        SCOPED_TRACE(mesh_input);
        const Input input = parse_toml("[mesh]\n" + mesh_input);
        Mesh global;
        global.init(input);
        DistributedMesh distributed(read_mesh_block(input));

        // The dual graph of each block cell: its face neighbors in the global mesh
        for (uint32_t c = 0; c < distributed.n_block_cells(); c++) {
            const uint32_t g = static_cast<uint32_t>(distributed.first_cell() + c);
            std::vector<uint64_t> expected, graph(distributed.graph_neighbors().begin() + static_cast<std::ptrdiff_t>(distributed.graph_offsets()[c]),
                                                  distributed.graph_neighbors().begin() + static_cast<std::ptrdiff_t>(distributed.graph_offsets()[c + 1]));
            for (uint32_t k = 0; k < global.h_n_faces_of_cell(g); k++) {
                const uint32_t f = global.h_face_of_cell(g, k);
                const int32_t c0 = global.h_cells_of_face(f, 0), c1 = global.h_cells_of_face(f, 1);
                if (c1 >= 0) expected.push_back(static_cast<uint64_t>(c0 == int32_t(g) ? c1 : c0));
            }
            std::sort(expected.begin(), expected.end());
            std::sort(graph.begin(), graph.end());
            ASSERT_EQ(graph, expected) << "cell " << g;
        }

        const std::vector<int> owner = partition_hilbert(distributed, comm::size());
        const std::vector<int32_t> all_owners = comm::allgatherv(std::vector<int32_t>(owner.begin(), owner.end()));
        distributed.distribute(owner);
        // One layer, then grown to three
        for (int layers : {1, 3}) {
            SCOPED_TRACE(layers);
            Distribution dist, ref_dist;
            auto mesh = distributed.build_local_mesh(layers, dist);
            auto ref = build_local_mesh_from_global(global, std::vector<int>(all_owners.begin(), all_owners.end()), layers, ref_dist);
            expect_same(*mesh, dist, *ref, ref_dist);
        }
        // Built for the last time, freeing the block before the Mesh
        Distribution dist, ref_dist;
        auto mesh = std::move(distributed).build_local_mesh(2, dist);
        auto ref = build_local_mesh_from_global(global, std::vector<int>(all_owners.begin(), all_owners.end()), 2, ref_dist);
        expect_same(*mesh, dist, *ref, ref_dist);
    }
}

/** @brief Auto's footprint is the reconstruction's: one vertex layer, (order - 1) / 2 for TENO. */
TEST(DistributedMeshTest, AutoCellOrderReadsTheReconstructionsLayers) {
    const auto numbering = [](const std::string & numerics) {
        return cell_numbering_of_input(parse_toml("[mesh]\ntype = \"cartesian\"\n" + numerics));
    };
    EXPECT_EQ(numbering("").order, CellOrder::AUTO);
    EXPECT_EQ(numbering("").layers, 1u);
    EXPECT_EQ(numbering("[numerics.face_reconstruction]\ntype = \"MUSCL\"\n").layers, 1u);
    EXPECT_EQ(numbering("[numerics.face_reconstruction]\ntype = \"TENO\"\n").layers, 2u);
    EXPECT_EQ(numbering("[numerics.face_reconstruction]\ntype = \"TENO\"\norder = 7\n").layers, 3u);
}

/** @brief Auto renumbers a shuffled box along the curve and keeps one already numbered along it. */
TEST(DistributedMeshTest, AutoCellOrderRenumbersOnlyWhenItSavesCacheLines) {
    // A box of m^N_DIM cells, numbered x first
    const uint32_t m = N_DIM == 2 ? 64 : 16, k = N_DIM == 2 ? 1 : m + 1;
    std::vector<std::array<rtype, N_DIM>> nodes;
    for (uint32_t z = 0; z < k; z++) {
        for (uint32_t y = 0; y <= m; y++) {
            for (uint32_t x = 0; x <= m; x++) {
                std::array<rtype, N_DIM> p{};
                p[0] = rtype(x);
                p[1] = rtype(y);
                if constexpr (N_DIM == 3) p[2] = rtype(z);
                nodes.push_back(p);
            }
        }
    }
    const auto node = [&](uint32_t x, uint32_t y, uint32_t z) { return (z * (m + 1) + y) * (m + 1) + x; };
    std::vector<std::vector<uint32_t>> cells;
    for (uint32_t z = 0; z < std::max(1u, k - 1); z++) {
        for (uint32_t y = 0; y < m; y++) {
            for (uint32_t x = 0; x < m; x++) {
                std::vector<uint32_t> c = {node(x, y, z), node(x + 1, y, z), node(x + 1, y + 1, z), node(x, y + 1, z)};
                if constexpr (N_DIM == 3) {
                    for (uint32_t i = 0; i < 4; i++) c.push_back(c[i] + (m + 1) * (m + 1));
                }
                cells.push_back(c);
            }
        }
    }
    std::mt19937 rng(7);
    std::shuffle(cells.begin(), cells.end(), rng);
    const uint32_t n = static_cast<uint32_t>(cells.size());
    CellNodes shuffled_cells;
    for (const auto & c : cells) shuffled_cells.add(c);
    const LocalityOrder shuffled = locality_order({CellOrder::AUTO, 1}, nodes, shuffled_cells, {n});
    EXPECT_EQ(shuffled.choice.order, CellOrder::HILBERT);
    EXPECT_LT(shuffled.choice.hilbert_lines, 0.5 * shuffled.choice.input_lines);
    EXPECT_EQ(shuffled.order, locality_order({CellOrder::HILBERT}, nodes, shuffled_cells, {n}).order);

    CellNodes along;
    for (uint32_t c = 0; c < n; c++) along.add(cells[shuffled.order[c]]);
    const LocalityOrder kept = locality_order({CellOrder::AUTO, 1}, nodes, along, {n});
    EXPECT_EQ(kept.choice.order, CellOrder::INPUT);
    for (uint32_t c = 0; c < n; c++) ASSERT_EQ(kept.order[c], c);
}

/**
 * @brief Numbering a rank's cells by locality permutes the owned cells and
 *        each halo layer among themselves and renumbers the faces, but every
 *        cell, face orientation and geometry by global id stays bitwise the
 *        same, and so do the cells exchanged with each neighbor. Auto with
 *        structured blocks puts each block's owned cells first.
 */
TEST(DistributedMeshTest, CellOrdersPermuteEachLayerAndKeepTheMeshByGlobalId) {
    for (const std::string & mesh_input : mesh_inputs()) {
        SCOPED_TRACE(mesh_input);
        DistributedMesh distributed(read_mesh_block(parse_toml("[mesh]\n" + mesh_input)));
        distributed.distribute(partition_hilbert(distributed, comm::size()));
        Distribution ref_dist;
        const auto ref = distributed.build_local_mesh(3, ref_dist, {CellOrder::INPUT});
        std::unordered_map<uint64_t, uint32_t> ref_cell;
        for (uint32_t c = 0; c < ref->n_cells; c++) ref_cell[ref->h_global_cell(c)] = c;
        // A face by the global ids of its cells (-1 outside) and its node coordinates
        auto face = [](const Mesh & m, uint32_t f) {
            std::vector<double> key;
            for (int s = 0; s < 2; s++) {
                const int32_t c = m.h_cells_of_face(f, s);
                key.push_back(c < 0 ? -1.0 : double(m.h_global_cell(uint32_t(c))));
            }
            for (uint32_t j = 0; j < m.h_n_nodes_of_face(f); j++) {
                FOR_I_DIM key.push_back(double(m.h_node_coords(m.h_node_of_face(f, j), i)));
            }
            FOR_I_DIM key.push_back(double(m.h_face_normals(f, i)));
            key.push_back(double(m.h_face_area(f)));
            return key;
        };
        std::set<std::vector<double>> ref_faces;
        for (uint32_t f = 0; f < ref->n_faces; f++) ref_faces.insert(face(*ref, f));

        for (const CellNumbering numbering : {CellNumbering{CellOrder::HILBERT}, CellNumbering{CellOrder::AUTO, 1, true}}) {
            Distribution dist;
            const auto mesh = distributed.build_local_mesh(3, dist, numbering);
            ASSERT_EQ(mesh->n_cells, ref->n_cells);
            EXPECT_EQ(mesh->n_owned(), ref->n_owned());
            EXPECT_EQ(mesh->n_reconstructed(), ref->n_reconstructed());
            EXPECT_EQ(mesh->n_complete(), ref->n_complete());
            EXPECT_EQ(dist.layer, ref_dist.layer);
            EXPECT_EQ(dist.neighbors, ref_dist.neighbors);
            uint32_t moved = 0;
            for (uint32_t c = 0; c < mesh->n_cells; c++) {
                const uint32_t r = ref_cell.at(mesh->h_global_cell(c));
                moved += r != c;
                ASSERT_EQ(dist.layer[c], ref_dist.layer[r]);
                EXPECT_EQ(mesh->h_cell_volume(c), ref->h_cell_volume(r));
                FOR_I_DIM EXPECT_EQ(mesh->h_cell_coords(c, i), ref->h_cell_coords(r, i));
            }
            if (comm::size() == 1 && numbering.order == CellOrder::HILBERT) {
                EXPECT_GT(moved, 0u);
            }
            for (const StructuredBlock & block : mesh->structured_blocks) {
                uint32_t size = 1;
                for (uint32_t e : block.n) size *= e;
                EXPECT_LE(block.first + size, mesh->n_owned());
            }
            // The same cells go to and come from each neighbor (in the receiver's order)
            auto global = [](const Mesh & m, const std::vector<uint32_t> & cells) {
                std::vector<uint64_t> g;
                for (uint32_t c : cells) g.push_back(m.h_global_cell(c));
                std::sort(g.begin(), g.end());
                return g;
            };
            for (size_t k = 0; k < dist.send_cells.size(); k++) {
                EXPECT_EQ(global(*mesh, dist.send_cells[k]), global(*ref, ref_dist.send_cells[k]));
                EXPECT_EQ(global(*mesh, dist.recv_cells[k]), global(*ref, ref_dist.recv_cells[k]));
            }
            ASSERT_EQ(mesh->n_faces, ref->n_faces);
            std::set<std::vector<double>> faces;
            for (uint32_t f = 0; f < mesh->n_faces; f++) faces.insert(face(*mesh, f));
            EXPECT_EQ(faces, ref_faces);
        }
    }
}

/**
 * @brief The distributed sample sort must give the same order as sorting all
 *        cells along the curve on one rank, and so equal pieces in curve order.
 */
TEST(DistributedMeshTest, HilbertPartitionSplitsTheGlobalCurveOrderEvenly) {
    const Input input = parse_toml("[mesh]\n" + mesh_inputs()[0]);
    DistributedMesh distributed(read_mesh_block(input));
    const std::vector<int> owner = partition_hilbert(distributed, comm::size());

    const auto centers = distributed.block_cell_centers();
    std::vector<double> flat;
    for (const auto & x : centers) flat.insert(flat.end(), x.begin(), x.end());
    std::vector<double> all;
    {
        // Gather every center (test-only: a global array)
        std::vector<std::vector<double>> send(static_cast<size_t>(comm::size()), flat);
        for (const auto & from : comm::alltoallv(send)) all.insert(all.end(), from.begin(), from.end());
    }
    const uint64_t n = all.size() / N_DIM;
    ASSERT_EQ(n, distributed.n_global_cells());
    std::array<double, N_DIM> lo, hi;
    lo.fill(1e300);
    hi.fill(-1e300);
    for (uint64_t c = 0; c < n; c++) {
        FOR_I_DIM {
            lo[i] = std::min(lo[i], all[c * N_DIM + i]);
            hi[i] = std::max(hi[i], all[c * N_DIM + i]);
        }
    }
    std::vector<std::pair<uint64_t, uint64_t>> order(n);
    for (uint64_t c = 0; c < n; c++) {
        std::array<double, N_DIM> x;
        FOR_I_DIM x[i] = all[c * N_DIM + i];
        order[c] = {hilbert_key(x, lo, hi), c};
    }
    std::sort(order.begin(), order.end());
    std::vector<int> expected(n);
    for (uint64_t k = 0; k < n; k++) expected[order[k].second] = static_cast<int>((k * static_cast<uint64_t>(comm::size())) / n);
    for (uint32_t c = 0; c < distributed.n_block_cells(); c++) {
        ASSERT_EQ(owner[c], expected[distributed.first_cell() + c]) << "cell " << distributed.first_cell() + c;
    }
}

namespace {

/** @brief A box of quads (hexahedra in 3D) with heavy cells, 20 cells' weight each, in its corner x, y < 0.3. */
struct WeightedBox {
    DistributedMesh mesh;
    std::vector<uint64_t> weights;
    WeightedBox()
        : mesh(read_mesh_block(parse_toml(N_DIM == 2 ? "[mesh]\ntype = \"cartesian\"\nNx = 60\nNy = 48\n"
                                                     : "[mesh]\ntype = \"cartesian\"\nNx = 20\nNy = 16\nNz = 12\n"))) {
        for (const auto & x : mesh.block_cell_centers()) weights.push_back(x[0] < 0.3 && x[1] < 0.3 ? 20 : 1);
    }

    /** @brief Largest over mean weight of the parts of a partition into n_parts. */
    double imbalance(const std::vector<int> & owner, int n_parts) const {
        std::vector<uint64_t> part(static_cast<size_t>(n_parts), 0);
        for (size_t c = 0; c < owner.size(); c++) part[static_cast<size_t>(owner[c])] += weights[c];
        comm::allreduce(std::span<uint64_t>(part), comm::Op::SUM);
        uint64_t total = 0;
        for (const uint64_t w : part) total += w;
        return double(*std::max_element(part.begin(), part.end())) * n_parts / double(total);
    }
};

} // namespace

/**
 * @brief Weighted, the curve splits at equal weight: the part of a cell is its weight before it along the
 *        curve, scaled to the parts; equal weights are the unweighted partition.
 */
TEST(DistributedMeshTest, WeightedHilbertPartitionSplitsTheCurveAtEqualWeight) {
    const int n_parts = 5;
    WeightedBox box;
    const std::vector<int> owner = partition_hilbert(box.mesh, n_parts, box.weights);
    const std::vector<uint64_t> equal(box.weights.size(), CELL_WEIGHT);
    EXPECT_EQ(partition_hilbert(box.mesh, n_parts, equal), partition_hilbert(box.mesh, n_parts));

    // Every cell's key, center and weight, gathered (test-only: global arrays)
    const auto centers = box.mesh.block_cell_centers();
    std::vector<double> flat;
    for (size_t c = 0; c < centers.size(); c++) {
        flat.insert(flat.end(), centers[c].begin(), centers[c].end());
        flat.push_back(double(box.weights[c]));
    }
    std::vector<double> all;
    std::vector<std::vector<double>> send(static_cast<size_t>(comm::size()), flat);
    for (const auto & from : comm::alltoallv(send)) all.insert(all.end(), from.begin(), from.end());
    const uint64_t n = all.size() / (N_DIM + 1);
    ASSERT_EQ(n, box.mesh.n_global_cells());
    std::array<double, N_DIM> lo, hi;
    lo.fill(1e300);
    hi.fill(-1e300);
    for (uint64_t c = 0; c < n; c++) {
        FOR_I_DIM {
            lo[i] = std::min(lo[i], all[c * (N_DIM + 1) + i]);
            hi[i] = std::max(hi[i], all[c * (N_DIM + 1) + i]);
        }
    }
    std::vector<std::pair<uint64_t, uint64_t>> order(n);
    uint64_t total = 0;
    for (uint64_t c = 0; c < n; c++) {
        std::array<double, N_DIM> x;
        FOR_I_DIM x[i] = all[c * (N_DIM + 1) + i];
        order[c] = {hilbert_key(x, lo, hi), c};
        total += uint64_t(all[c * (N_DIM + 1) + N_DIM]);
    }
    std::sort(order.begin(), order.end());
    std::vector<int> expected(n);
    uint64_t before = 0;
    for (const auto & [key, c] : order) {
        expected[c] = static_cast<int>(before * uint64_t(n_parts) / total);
        before += uint64_t(all[c * (N_DIM + 1) + N_DIM]);
    }
    for (uint32_t c = 0; c < box.mesh.n_block_cells(); c++) {
        ASSERT_EQ(owner[c], expected[box.mesh.first_cell() + c]) << "cell " << box.mesh.first_cell() + c;
    }
    EXPECT_GT(box.imbalance(partition_hilbert(box.mesh, n_parts), n_parts), 1.5);
    EXPECT_LT(box.imbalance(owner, n_parts), 1.05);
}

/** @brief Weighted, the slabs of the multi-jagged partition hold equal weight; equal weights change nothing. */
TEST(DistributedMeshTest, WeightedMultijaggedPartitionBalancesTheWeight) {
    for (const int n_parts : {3, 4, 6}) {
        WeightedBox box;
        const std::vector<uint64_t> equal(box.weights.size(), CELL_WEIGHT);
        const std::vector<int> unweighted = partition_multijagged(box.mesh, n_parts);
        EXPECT_EQ(partition_multijagged(box.mesh, n_parts, equal), unweighted) << n_parts << " parts";
        EXPECT_GT(box.imbalance(unweighted, n_parts), 1.5) << n_parts << " parts";
        EXPECT_LT(box.imbalance(partition_multijagged(box.mesh, n_parts, box.weights), n_parts), 1.1)
            << n_parts << " parts";
    }
}

/** @brief Each particle adds its cost to its cell, up to 1/32 of the average part's weight; no cost, no weights. */
TEST(DistributedMeshTest, ParticleWeightsAddEachParticlesCostToItsCellUpToACap) {
    WeightedBox box;
    const uint64_t n = box.mesh.n_global_cells();
    // On 2 parts the capped weights sum to 64 times the cap: (n - 2) light cells, cell 0 and the capped cell
    const uint64_t cap = ((n - 2) * CELL_WEIGHT + CELL_WEIGHT + 3 * CELL_WEIGHT / 2) / 63;
    // Cell 0 holds 3 particles, the last cell more than the cap
    std::vector<double> cells = {0.0, 0.0, 0.0};
    for (uint64_t k = 0; k < 2 * n; k++) cells.push_back(double(n - 1));
    EXPECT_TRUE(particle_weights(box.mesh, 2, cells, 0.0).empty());
    EXPECT_TRUE(particle_weights(box.mesh, 2, {}, 0.5).empty());
    const std::vector<uint64_t> w = particle_weights(box.mesh, 2, cells, 0.5);
    ASSERT_EQ(w.size(), box.mesh.n_block_cells());
    for (uint32_t c = 0; c < box.mesh.n_block_cells(); c++) {
        const uint64_t g = box.mesh.first_cell() + c;
        EXPECT_EQ(w[c], g == 0 ? CELL_WEIGHT + 3 * CELL_WEIGHT / 2 : g == n - 1 ? cap : CELL_WEIGHT) << "cell " << g;
    }
}

/**
 * @brief Each point goes to the block cell with the nearest vertex average, whichever rank holds it, ties to the lowest
 *        global id; a point outside the box to the cell nearest it.
 */
TEST(DistributedMeshTest, NearestBlockCellsMatchASearchOfEveryCell) {
    // Cells of power-of-two sizes, so that a point on a face is exactly as far from the centers of both its cells
    const DistributedMesh mesh(read_mesh_block(parse_toml(
        N_DIM == 2 ? "[mesh]\ntype = \"cartesian\"\nNx = 64\nNy = 32\n"
                   : "[mesh]\ntype = \"cartesian\"\nNx = 32\nNy = 16\nNz = 8\n")));
    std::vector<std::array<double, N_DIM>> points;
    std::mt19937_64 random(7);
    std::uniform_real_distribution<double> u(-0.1, 1.1);
    for (int k = 0; k < 500; k++) {
        std::array<double, N_DIM> x;
        FOR_I_DIM x[i] = u(random);
        points.push_back(x);
    }
    // On the face between the first two cells along x, and far outside the box
    const std::array<double, 3> on_face = N_DIM == 2 ? std::array<double, 3>{1.0 / 64, 1.0 / 64, 0.0}
                                                      : std::array<double, 3>{1.0 / 32, 1.0 / 32, 1.0 / 16};
    std::array<double, N_DIM> face, far;
    FOR_I_DIM {
        face[i] = on_face[i];
        far[i] = -50.0;
    }
    points.push_back(face);
    points.push_back(far);

    // Every cell's center, gathered (test-only: global arrays)
    const auto centers = mesh.block_cell_centers();
    std::vector<double> flat;
    for (size_t c = 0; c < centers.size(); c++) {
        flat.push_back(double(mesh.first_cell() + c));
        flat.insert(flat.end(), centers[c].begin(), centers[c].end());
    }
    const std::vector<double> all = comm::allgatherv(flat);
    std::vector<double> expected;
    int ties = 0;
    for (const auto & x : points) {
        double best = 1e300, best_g = 0.0;
        ties = 0;
        for (size_t k = 0; k < all.size(); k += N_DIM + 1) {
            double d2 = 0.0;
            FOR_I_DIM d2 += (x[i] - all[k + 1 + i]) * (x[i] - all[k + 1 + i]);
            if (d2 == best) ties++;
            if (d2 < best || (d2 == best && all[k] < best_g)) {
                if (d2 < best) ties = 1;
                best = d2;
                best_g = all[k];
            }
        }
        expected.push_back(best_g);
        if (&x == &points[points.size() - 2]) {
            EXPECT_EQ(ties, 2);
        }
    }
    EXPECT_EQ(nearest_block_cells(mesh, points), expected);
    EXPECT_TRUE(nearest_block_cells(mesh, {}).empty());
}

TEST(DistributedMeshTest, OwnedCellsAndFacesNearThePartitionComeLast) {
    // Every numbering puts the owned cells within `layers` vertex layers of a
    // halo cell (across periodic seams too) after the others, and orders the
    // faces as: no halo cell, an owned and a halo cell, halo cells only
    const std::string input = N_DIM == 2
        ? "[mesh]\ntype = \"cartesian\"\nNx = 24\nNy = 16\ncell_order = \"input\"\n[[periodic]]\nzones = [\"left\", \"right\"]\n[[periodic]]\nzones = [\"bottom\", \"top\"]\n"
        : "[mesh]\ntype = \"cartesian\"\nNx = 16\nNy = 8\nNz = 8\ncell_order = \"input\"\n[[periodic]]\nzones = [\"left\", \"right\"]\n[[periodic]]\nzones = [\"bottom\", \"top\"]\n[[periodic]]\nzones = [\"back\", \"front\"]\n";
    const Input parsed = parse_toml(input);
    Mesh global;
    global.init(parsed);
    DistributedMesh distributed(read_mesh_block(parsed), Mesh::periodic_pairs(parsed));
    const std::vector<int> block_owner = partition_hilbert(distributed, comm::size());
    std::vector<uint64_t> pairs;
    for (uint32_t c = 0; c < block_owner.size(); c++) {
        pairs.insert(pairs.end(), {distributed.first_cell() + c, uint64_t(block_owner[c])});
    }
    pairs = comm::allgatherv(pairs);
    std::vector<int> owner(global.n_cells);
    for (size_t i = 0; i < pairs.size(); i += 2) owner[pairs[i]] = static_cast<int>(pairs[i + 1]);
    distributed.distribute(block_owner);

    constexpr uint32_t layers = 2;
    // Vertex steps from each cell to the nearest cell of another rank, up to layers + 1
    std::vector<uint32_t> distance(global.n_cells, layers + 1);
    std::vector<uint32_t> front;
    for (uint32_t c = 0; c < global.n_cells; c++) {
        if (owner[c] != comm::rank()) {
            distance[c] = 0;
            front.push_back(c);
        }
    }
    for (uint32_t l = 1; l <= layers; l++) {
        std::vector<uint32_t> next;
        for (uint32_t c : front) {
            for (uint32_t k = global.vertex_neighbors().h_offsets(c); k < global.vertex_neighbors().h_offsets(c + 1); k++) {
                const uint32_t nb = global.vertex_neighbors().h_cells(k);
                if (distance[nb] > l) {
                    distance[nb] = l;
                    next.push_back(nb);
                }
            }
        }
        front = next;
    }
    for (const CellNumbering numbering : {CellNumbering{CellOrder::INPUT, layers}, CellNumbering{CellOrder::HILBERT, layers},
                                          CellNumbering{CellOrder::AUTO, layers, true}}) {
        Distribution dist;
        const auto mesh = distributed.build_local_mesh(4, dist, numbering);
        if (comm::size() > 1) {
            EXPECT_LT(mesh->n_interior(), mesh->n_owned());
        }
        for (uint32_t c = 0; c < mesh->n_owned(); c++) {
            EXPECT_EQ(distance[mesh->h_global_cell(c)] > layers, c < mesh->n_interior()) << "cell " << c;
        }
        for (const StructuredBlock & block : mesh->structured_blocks) {
            uint32_t size = 1;
            for (uint32_t e : block.n) size *= e;
            EXPECT_LE(block.first + size, mesh->n_interior());
        }
        auto halo = [&](int32_t c) { return c >= static_cast<int32_t>(mesh->n_owned()); };
        int last = 0;
        for (uint32_t f = 0; f < mesh->n_faces; f++) {
            const int32_t c0 = mesh->h_cells_of_face(f, 0), c1 = mesh->h_cells_of_face(f, 1);
            const int group = halo(c0) && (c1 < 0 || halo(c1)) ? 2 : (halo(c0) || halo(c1)) ? 1 : 0;
            EXPECT_GE(group, last) << "face " << f;
            last = group;
        }
    }
}

TEST(DistributedMeshTest, StructuredBlocksContinueAcrossPeriodicSeamsWithinARank) {
    // Bands along x shifted by a quarter of the box: the first rank's band
    // straddles the x seam. Every rank's interior cells form one box, so the
    // blocks hold them all, across the seams of the bands and the full y and z rings
    constexpr uint32_t NX = 36;
    const std::string input = std::string("[mesh]\ntype = \"cartesian\"\nNx = 36\nNy = 5\n") + (N_DIM == 3 ? "Nz = 5\n" : "") +
                              "Lx = 36.0\nLy = 5.0\n" + (N_DIM == 3 ? "Lz = 5.0\n" : "") +
                              "[[periodic]]\nzones = [\"left\", \"right\"]\n[[periodic]]\nzones = [\"bottom\", \"top\"]\n" +
                              (N_DIM == 3 ? "[[periodic]]\nzones = [\"back\", \"front\"]\n" : "");
    const Input parsed = parse_toml(input);
    DistributedMesh distributed(read_mesh_block(parsed), Mesh::periodic_pairs(parsed));
    std::vector<int> owner;
    for (const auto & x : distributed.block_cell_centers()) {
        const uint32_t shifted = (static_cast<uint32_t>(x[0]) + NX / 4) % NX;
        owner.push_back(static_cast<int>(shifted * static_cast<uint32_t>(comm::size()) / NX));
    }
    distributed.distribute(owner);
    Distribution dist;
    const auto mesh = distributed.build_local_mesh(3, dist, CellNumbering{CellOrder::AUTO, 2, true});
    uint32_t in_blocks = 0;
    for (const StructuredBlock & block : mesh->structured_blocks) {
        uint32_t size = 1;
        for (uint32_t e : block.n) size *= e;
        in_blocks += size;
    }
    EXPECT_EQ(mesh->structured_blocks.size(), 1u);
    EXPECT_EQ(in_blocks, mesh->n_interior());
    EXPECT_EQ(mesh->n_interior(), (comm::size() == 1 ? NX : NX / uint32_t(comm::size()) - 4) * (N_DIM == 3 ? 25u : 5u));
}

TEST(DistributedMeshTest, PeriodicHaloLayersFollowVertexNeighborsAcrossSeams) {
    // Each halo layer holds exactly the cells one vertex-neighbor step further,
    // including neighbors across the seams of a fully periodic box
    const std::string input = N_DIM == 2
        ? "[mesh]\ntype = \"cartesian_tri\"\nNx = 9\nNy = 7\ncell_order = \"input\"\n[[periodic]]\nzones = [\"left\", \"right\"]\n[[periodic]]\nzones = [\"bottom\", \"top\"]\n"
        : "[mesh]\ntype = \"cartesian_tet\"\nNx = 4\nNy = 3\nNz = 3\ncell_order = \"input\"\n[[periodic]]\nzones = [\"left\", \"right\"]\n[[periodic]]\nzones = [\"bottom\", \"top\"]\n[[periodic]]\nzones = [\"back\", \"front\"]\n";
    const Input parsed = parse_toml(input);
    Mesh global;
    global.init(parsed);
    DistributedMesh distributed(read_mesh_block(parsed), Mesh::periodic_pairs(parsed));
    const std::vector<int> block_owner = partition_hilbert(distributed, comm::size());
    std::vector<uint64_t> pairs;
    for (uint32_t c = 0; c < block_owner.size(); c++) {
        pairs.insert(pairs.end(), {distributed.first_cell() + c, uint64_t(block_owner[c])});
    }
    pairs = comm::allgatherv(pairs);
    std::vector<int> owner(global.n_cells);
    for (size_t i = 0; i < pairs.size(); i += 2) owner[pairs[i]] = static_cast<int>(pairs[i + 1]);
    distributed.distribute(block_owner);
    const int layers = 3;
    Distribution dist;
    distributed.build_local_mesh(layers, dist);

    std::vector<int> expected(global.n_cells, -1);
    std::vector<uint32_t> front;
    for (uint32_t c = 0; c < global.n_cells; c++) {
        if (owner[c] == comm::rank()) {
            expected[c] = 0;
            front.push_back(c);
        }
    }
    for (int l = 1; l <= layers; l++) {
        std::vector<uint32_t> next;
        for (uint32_t c : front) {
            for (uint32_t k = global.vertex_neighbors().h_offsets(c); k < global.vertex_neighbors().h_offsets(c + 1); k++) {
                const uint32_t nb = global.vertex_neighbors().h_cells(k);
                if (expected[nb] < 0) {
                    expected[nb] = l;
                    next.push_back(nb);
                }
            }
        }
        front = next;
    }
    const auto n_expected = std::count_if(expected.begin(), expected.end(), [](int l) { return l >= 0; });
    EXPECT_EQ(dist.global_cell.size(), size_t(n_expected));
    for (size_t i = 0; i < dist.global_cell.size(); i++) {
        EXPECT_EQ(int(dist.layer[i]), expected[dist.global_cell[i]]) << "cell " << dist.global_cell[i];
    }
}

namespace {

std::string periodic_pairs_input(int n_dirs) {
    static const char * zones[3][2] = {{"left", "right"}, {"bottom", "top"}, {"back", "front"}};
    std::string s;
    for (size_t d = 0; d < static_cast<size_t>(n_dirs); d++) {
        s += std::string("[[periodic]]\nzones = [\"") + zones[d][0] + "\", \"" + zones[d][1] + "\"]\ntranslation = [";
        for (size_t i = 0; i < N_DIM; i++) s += std::string(i ? ", " : "") + (i == d ? "1.0" : "0.0");
        s += "]\n";
    }
    return s;
}

/** @brief Periodic meshes: generated with one to N_DIM directions, and a Gmsh mesh with jittered seams. */
std::vector<std::string> periodic_inputs() {
    if constexpr (N_DIM == 2) {
        const std::string file = write_temp_shared("mallard_distributed_periodic.msh", jittered_periodic_mesh_2d(7));
        return {"[mesh]\ntype = \"cartesian\"\nNx = 9\nNy = 7\n[[periodic]]\nzones = [\"left\", \"right\"]\n[[periodic]]\nzones = [\"bottom\", \"top\"]\n",
                "[mesh]\ntype = \"cartesian_tri\"\nNx = 6\nNy = 5\n[[periodic]]\nzones = [\"left\", \"right\"]\n",
                "[mesh]\ntype = \"file\"\nfilename = \"" + file + "\"\n" + periodic_pairs_input(2)};
    }
    const std::string file = write_temp_shared("mallard_distributed_periodic.msh", jittered_periodic_mesh_3d(4));
    return {"[mesh]\ntype = \"cartesian_tet\"\nNx = 4\nNy = 3\nNz = 3\n[[periodic]]\nzones = [\"left\", \"right\"]\n[[periodic]]\nzones = [\"bottom\", \"top\"]\n[[periodic]]\nzones = [\"back\", \"front\"]\n",
            "[mesh]\ntype = \"cartesian_mixed\"\nNx = 6\nNy = 3\nNz = 4\n[[periodic]]\nzones = [\"left\", \"right\"]\n[[periodic]]\nzones = [\"back\", \"front\"]\n",
            "[mesh]\ntype = \"file\"\nfilename = \"" + file + "\"\n" + periodic_pairs_input(3)};
}

/**
 * @brief The serial matcher on the whole mesh, gathered from the blocks; and
 *        which nodes lie on the periodic zones.
 */
std::pair<PeriodicNodes, std::vector<bool>> serial_classes(const MeshBlock & block,
                                                           const std::vector<Mesh::PeriodicPair> & pairs) {
    std::vector<double> coords;
    for (const auto & x : block.node_coords) coords.insert(coords.end(), x.begin(), x.end());
    coords = comm::allgatherv(coords);
    std::vector<uint64_t> faces;
    for (uint64_t f = 0; f < block.n_faces(); f++) {
        faces.push_back(block.face_zone[f]);
        faces.push_back(block.face_offsets[f + 1] - block.face_offsets[f]);
        faces.insert(faces.end(), block.face_nodes.begin() + static_cast<std::ptrdiff_t>(block.face_offsets[f]),
                     block.face_nodes.begin() + static_cast<std::ptrdiff_t>(block.face_offsets[f + 1]));
    }
    faces = comm::allgatherv(faces);
    std::vector<std::array<rtype, N_DIM>> nodes(coords.size() / N_DIM);
    for (size_t k = 0; k < nodes.size(); k++) FOR_I_DIM nodes[k][i] = static_cast<rtype>(coords[k * N_DIM + i]);
    std::vector<Mesh::BoundaryFace> boundary_faces;
    for (size_t i = 0; i < faces.size(); i += 2 + faces[i + 1]) {
        Mesh::BoundaryFace bf;
        bf.zone = block.zone_names[faces[i]];
        const auto first = faces.begin() + static_cast<std::ptrdiff_t>(i + 2);
        bf.nodes.assign(first, first + static_cast<std::ptrdiff_t>(faces[i + 1]));
        boundary_faces.push_back(std::move(bf));
    }
    PeriodicNodes classes = match_periodic_nodes(nodes, boundary_faces, pairs);
    std::vector<bool> on_zone(nodes.size(), false);
    for (const auto & bf : boundary_faces) {
        if (std::find(classes.zones.begin(), classes.zones.end(), bf.zone) == classes.zones.end()) continue;
        for (uint32_t n : bf.nodes) on_zone[n] = true;
    }
    return {std::move(classes), std::move(on_zone)};
}

} // namespace

/**
 * @brief Distributed periodic matching finds the serial matcher's keys and
 *        lattice offsets (doubly and triply periodic corners included), and no
 *        rank learns the classes of nodes outside its block: the periodic
 *        zones are never gathered.
 */
TEST(DistributedMeshTest, PeriodicClassesMatchTheSerialMatcherWithoutGatheringTheZones) {
    for (const std::string & input : periodic_inputs()) {
        SCOPED_TRACE(input);
        const Input parsed = parse_toml(input);
        const MeshBlock block = read_mesh_block(parsed);
        const auto pairs = Mesh::periodic_pairs(parsed);
        const auto [expected, on_zone] = serial_classes(block, pairs);
        const DistributedMesh distributed(block, pairs);
        const auto & held = distributed.block_periodic_classes();

        std::vector<uint64_t> used(block.cell_nodes);
        used.insert(used.end(), block.face_nodes.begin(), block.face_nodes.end());
        std::sort(used.begin(), used.end());
        used.erase(std::unique(used.begin(), used.end()), used.end());
        size_t n_periodic = 0;
        for (uint64_t g : used) {
            const auto it = held.find(g);
            if (!on_zone[g]) {
                EXPECT_TRUE(it == held.end()) << "node " << g;
                continue;
            }
            n_periodic++;
            ASSERT_TRUE(it != held.end()) << "node " << g;
            EXPECT_EQ(it->second.first, expected.key[g]) << "node " << g;
            EXPECT_EQ(it->second.second, expected.lattice[g]) << "node " << g;
        }
        EXPECT_EQ(held.size(), n_periodic);
        if (comm::size() > 1) {
            EXPECT_LT(held.size(), size_t(std::count(on_zone.begin(), on_zone.end(), true)));
        }
    }
}

TEST(DistributedMeshTest, PeriodicZonesThatDoNotMatchAreRejectedOnEveryRank) {
    const std::string file = write_temp_shared("mallard_distributed_mismatch.msh",
                                               N_DIM == 2 ? jittered_periodic_mesh_2d(5) : jittered_periodic_mesh_3d(4));
    std::string pairs = periodic_pairs_input(N_DIM);
    const std::string unit = "translation = [1.0";
    pairs.replace(pairs.find(unit), unit.size(), "translation = [0.9");
    const Input parsed = parse_toml("[mesh]\ntype = \"file\"\nfilename = \"" + file + "\"\n" + pairs);
    uint32_t reported = 0;
    try {
        DistributedMesh distributed(read_mesh_block(parsed), Mesh::periodic_pairs(parsed));
        ADD_FAILURE() << "mismatched zones were accepted";
    } catch (const std::runtime_error & e) {
        const std::string what = e.what();
        reported = what.find("Periodic zones left and right: node") != std::string::npos &&
                   what.find("has no match in right") != std::string::npos;
    }
    EXPECT_EQ(comm::allreduce(reported, comm::Op::MAX), 1u);
}
