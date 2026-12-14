/**
 * @file node_projection.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief The C0 projection of the reconstruction at the mesh nodes, and the
 *        surfaces cut from it.
 * @version 0.1
 * @date 2026-12-01
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include "node_projection.h"

#include <algorithm>
#include <cmath>
#include <deque>
#include <map>
#include <numeric>
#include <tuple>
#include <unordered_map>
#include <utility>

#include "comm.h"
#include "distribution.h"
#include "gated.h"
#include "halo_exchange.h"
#include "mesh.h"

namespace continuity {

bool read_c0(const Input & entry, const std::string & key) {
    const std::string value = find_value_or<std::string>(entry, KEY, DISCONTINUOUS);
    record_options(key + "." + KEY, {DISCONTINUOUS, C0});
    if (value != DISCONTINUOUS && value != C0) {
        throw InputError(Diagnostic{.key = key + "." + KEY,
                                    .line = line_of(entry, KEY),
                                    .message = "= \"" + value + "\" is not one of: " + DISCONTINUOUS + ", " + C0,
                                    .fix = "Set " + KEY + " = \"" + C0 + "\" or remove it",
                                    .docs = "docs/guide/output.md#continuous-surfaces"});
    }
    return value == C0;
}

} // namespace continuity

NodeProjection::NodeProjection(const Mesh & mesh, const Distribution * dist, const bool nccl, const uint32_t width_in,
                               const std::vector<uint32_t> & group_offsets, const std::vector<uint32_t> & group_slots)
    : width(width_in), groups(static_cast<uint32_t>(group_offsets.size()) - 1) {
    mesh.require_no_polyhedra("Values at mesh nodes (high-order or continuous output)");
    const uint32_t n_owned = mesh.n_owned(), n_cells = mesh.n_cells;
    const bool distributed = dist && mesh.n_global_cells > 0;
    std::vector<uint8_t> used(n_cells, 0);
    for (const uint32_t s : group_slots) used[s / width] = 1;
    Distribution plan;
    if (distributed) {
        plan = *dist;
        trim_halo_exchange(plan, used);
        for (const auto & cells : plan.send_cells) {
            for (const uint32_t c : cells) used[c] = 1;
        }
    }
    std::vector<uint32_t> row(n_cells, UINT32_MAX);
    for (uint32_t c = 0; c < n_cells; c++) {
        if (!used[c]) continue;
        row[c] = n_rows++;
        if (c < n_owned) owned_rows.push_back(c);
    }
    if (distributed) {
        for (auto * lists : {&plan.send_cells, &plan.recv_cells}) {
            for (auto & cells : *lists) {
                for (uint32_t & c : cells) c = row[c];
            }
        }
        plan.global_cell.assign(n_rows, 0);
        plan.layer.clear();
        plan.n_owned = static_cast<uint32_t>(owned_rows.size());
        halo = std::make_shared<HaloExchange>(plan, nccl);
    }
    std::vector<uint32_t> h_slots(group_slots.size());
    for (size_t i = 0; i < group_slots.size(); i++) h_slots[i] = row[group_slots[i] / width] * width + group_slots[i] % width;
    const auto to_device = [](const std::vector<uint32_t> & v, const char * label) {
        Kokkos::View<uint32_t *> d(label, v.size());
        Kokkos::deep_copy(d, Kokkos::View<const uint32_t *, Kokkos::HostSpace>(v.data(), v.size()));
        return d;
    };
    offsets = to_device(group_offsets, "node_projection_offsets");
    slots = to_device(h_slots, "node_projection_slots");
    row_of = to_device(row, "node_projection_rows");
    max_rows = distributed ? comm::allreduce(n_rows, comm::Op::MAX) : n_rows;
}

uint32_t NodeProjection::columns_per_pass(const uint32_t columns) const {
    constexpr uint64_t BUDGET = uint64_t(1) << 27;
    const uint64_t row = std::max<uint64_t>(uint64_t(max_rows) * width, 1);
    return static_cast<uint32_t>(std::clamp<uint64_t>(BUDGET / row, 1, std::max(columns, 1u)));
}

void NodeProjection::reserve(const uint32_t columns) {
    reserved = 0;
    begin(columns);
    reserved = columns;
    if (halo) {
        halo->exchange(buffer);
        Kokkos::fence("node_projection_reserve");
    }
}

void NodeProjection::begin(const uint32_t columns) const {
    n_columns = columns;
    if (reserved > 0) {
        if (columns > reserved) throw std::logic_error("NodeProjection: more columns than reserved");
        return;
    }
    buffer = State("node_projection", n_rows, width * columns);
}

void NodeProjection::pack(const Kokkos::View<const rtype **, Kokkos::LayoutRight> & values,
                          const Kokkos::View<const uint32_t *> & sample_slots, const uint32_t first,
                          const uint32_t first_column) const {
    const SpeciesView packed = buffer.species;
    const auto rows = row_of;
    const uint32_t w = width, m = n_columns;
    gated::parallel_for("node_projection_pack", static_cast<uint32_t>(values.extent(0)), KOKKOS_LAMBDA(const uint32_t r) {
        const uint32_t s = sample_slots(first + r), row = rows(s / w);
        if (row == UINT32_MAX) return;
        for (uint32_t j = 0; j < m; j++) packed(row, j * w + s % w) = values(r, first_column + j);
    });
}

void NodeProjection::average(const Kokkos::View<double **, Kokkos::LayoutRight> & out, const uint32_t first_column) const {
    if (halo) halo->exchange(buffer);
    const SpeciesView packed = buffer.species;
    const auto first = offsets;
    const auto slot = slots;
    const uint32_t w = width, m = n_columns;
    gated::parallel_for("node_projection_average", groups, KOKKOS_LAMBDA(const uint32_t g) {
        const uint32_t count = first(g + 1) - first(g);
        for (uint32_t j = 0; j < m; j++) {
            double sum = 0.0;
            for (uint32_t i = first(g); i < first(g + 1); i++) {
                sum += static_cast<double>(packed(slot(i) / w, j * w + slot(i) % w));
            }
            out(g, first_column + j) = count > 0 ? sum / static_cast<double>(count) : 0.0;
        }
    });
    if (reserved == 0) buffer = State();
}

namespace node_projection {

namespace {

using Vec = std::array<double, 3>;
using Key = std::pair<int, uint64_t>;

Vec sub(const Vec & a, const Vec & b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
double dot(const Vec & a, const Vec & b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
[[maybe_unused]] Vec cross(const Vec & a, const Vec & b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}

/** @brief The largest of w over the ranks: the halo exchange sends whole rows, so every rank lays them out alike. */
uint32_t common_width(const uint32_t w) { return comm::size() > 1 ? comm::allreduce(w, comm::Op::MAX) : w; }

Kokkos::View<uint32_t *> to_device(const std::vector<uint32_t> & v, const char * label) {
    Kokkos::View<uint32_t *> d(label, v.size());
    Kokkos::deep_copy(d, Kokkos::View<const uint32_t *, Kokkos::HostSpace>(v.data(), v.size()));
    return d;
}

/** @brief The Lagrange weights of the q + 1 equispaced points of [0, 1] at t. */
std::vector<double> lagrange_weights(const uint32_t q, const double t) {
    std::vector<double> w(q + 1, 1.0);
    for (uint32_t i = 0; i <= q; i++) {
        for (uint32_t j = 0; j <= q; j++) {
            if (j != i) w[i] *= (static_cast<double>(q) * t - static_cast<double>(j)) / (static_cast<double>(i) - static_cast<double>(j));
        }
    }
    return w;
}

} // namespace

int32_t Anchors::edge(const uint16_t a, const uint16_t b) const {
    for (size_t e = 0; e < edges.size(); e++) {
        if ((edges[e][0] == a && edges[e][1] == b) || (edges[e][0] == b && edges[e][1] == a)) return static_cast<int32_t>(e);
    }
    return -1;
}

const Anchors & anchors(const uint32_t n_nodes) {
    static std::map<uint32_t, Anchors> cache;
    auto [it, fresh] = cache.try_emplace(n_nodes);
    Anchors & a = it->second;
    if (!fresh) return a;
    const auto add = [&a](std::vector<uint16_t> s) {
        for (size_t i = 0; i < s.size(); i++) {
            for (size_t j = i + 1; j < s.size(); j++) {
                if (a.edge(s[i], s[j]) < 0) a.edges.push_back({s[i], s[j]});
            }
        }
        a.simplices.push_back(std::move(s));
    };
    const auto u16 = [](const size_t i) { return static_cast<uint16_t>(i); };
    if constexpr (N_DIM == 2) {
        a.center = u16(n_nodes);
        for (uint32_t k = 0; k < n_nodes; k++) add({a.center, u16(k), u16((k + 1) % n_nodes)});
    } else {
        for (const auto & face : cell_local_faces(n_nodes)) {
            if (face.size() > 3) a.faces.push_back(face);
        }
        a.center = u16(n_nodes + a.faces.size());
        size_t j = 0;
        for (const auto & face : cell_local_faces(n_nodes)) {
            if (face.size() == 3) {
                add({a.center, face[0], face[1], face[2]});
                continue;
            }
            const uint16_t f = u16(n_nodes + j++);
            for (size_t k = 0; k < face.size(); k++) add({a.center, f, face[k], face[(k + 1) % face.size()]});
        }
    }
    return a;
}

void anchor_points(const Mesh & mesh, const uint32_t c, std::vector<Vec> & x, std::vector<Key> & key) {
    const uint32_t n = mesh.h_n_nodes_of_cell(c);
    const Anchors & a = anchors(n);
    x.assign(size_t(a.center) + 1, Vec{});
    key.assign(size_t(a.center) + 1, Key{});
    for (uint32_t k = 0; k < n; k++) {
        const uint32_t node = mesh.h_node_of_cell(c, k);
        for (size_t d = 0; d < N_DIM; d++) x[k][d] = static_cast<double>(mesh.h_node_coords(node, d));
        key[k] = {2, mesh.h_global_node_id.empty() ? node : mesh.h_global_node_id[node]};
    }
    const auto average = [&](std::vector<uint32_t> local, Vec & out) {
        std::sort(local.begin(), local.end(), [&](const uint32_t i, const uint32_t j) { return key[i] < key[j]; });
        out = {};
        for (const uint32_t i : local) {
            for (size_t d = 0; d < 3; d++) out[d] += x[i][d];
        }
        for (size_t d = 0; d < 3; d++) out[d] /= static_cast<double>(local.size());
    };
    for (size_t j = 0; j < a.faces.size(); j++) {
        average(std::vector<uint32_t>(a.faces[j].begin(), a.faces[j].end()), x[n + j]);
        key[n + j] = {1, 0};
    }
    std::vector<uint32_t> all(n);
    std::iota(all.begin(), all.end(), 0u);
    average(all, x[a.center]);
    key[a.center] = {0, 0};
}

double level(const Field & field, const double * row, const Vec & x) {
    if (field.analytic) return field.analytic(x);
    if (!field.plane) return row[0] - field.value;
    double l = 0.0;
    for (size_t d = 0; d < N_DIM; d++) l += field.n[d] * (x[d] - field.x0[d]);
    return l;
}

Layout::Layout(const Mesh & mesh, const uint32_t q_in, const Distribution * dist_in, const bool nccl_in)
    : q(q_in), dist(dist_in), nccl(nccl_in) {
    const uint32_t n_owned = mesh.n_owned(), n_cells = mesh.n_cells;
    const bool classes = !mesh.h_node_key.empty() && !mesh.is_rotational();
    node_class.resize(mesh.n_nodes);
    for (uint32_t n = 0; n < mesh.n_nodes; n++) node_class[n] = classes ? mesh.h_node_key[n] : n;
    uint32_t w = 0, w_edges = 0;
    for (uint32_t c = 0; c < n_cells; c++) {
        const uint32_t n = mesh.h_n_nodes_of_cell(c);
        const Anchors & a = anchors(n);
        w = std::max(w, q == 1 ? n : a.center + 1u);
        w_edges = std::max(w_edges, static_cast<uint32_t>(a.edges.size()) * (q - 1));
    }
    w = common_width(w);
    if (q > 1) edge_width = common_width(w_edges);
    using Slots = std::vector<std::pair<uint64_t, uint32_t>>;  // (global cell, slot), summed in this order
    std::vector<Slots> by_class(mesh.n_nodes), by_face;
    for (uint32_t c = 0; c < n_cells; c++) {
        for (uint32_t k = 0; k < mesh.h_n_nodes_of_cell(c); k++) {
            by_class[node_class[mesh.h_node_of_cell(c, k)]].emplace_back(mesh.h_global_cell(c), c * w + k);
        }
    }
    for (Slots & s : by_class) std::sort(s.begin(), s.end());
    if (q > 1) {
        std::map<std::vector<uint32_t>, uint32_t> faces;
        face_first.push_back(0);
        for (uint32_t c = 0; c < n_cells; c++) {
            const uint32_t n = mesh.h_n_nodes_of_cell(c);
            const Anchors & a = anchors(n);
            for (size_t j = 0; j < a.faces.size(); j++) {
                std::vector<uint32_t> k;
                for (const uint8_t l : a.faces[j]) k.push_back(node_class[mesh.h_node_of_cell(c, l)]);
                std::sort(k.begin(), k.end());
                const auto [it, fresh] = faces.try_emplace(std::move(k), static_cast<uint32_t>(faces.size()));
                if (fresh) by_face.emplace_back();
                by_face[it->second].emplace_back(mesh.h_global_cell(c), c * w + n + static_cast<uint32_t>(j));
                face_group.push_back(it->second);
            }
            face_first.push_back(static_cast<uint32_t>(face_group.size()));
        }
        class_offsets = {0};
        for (const Slots & s : by_class) {
            for (size_t i = 0; i < s.size(); i++) {
                if (i == 0 || s[i].second / w != s[i - 1].second / w) class_cells.push_back(s[i].second / w);
            }
            class_offsets.push_back(static_cast<uint32_t>(class_cells.size()));
        }
        face_offsets = {0};
        for (Slots & s : by_face) {
            std::sort(s.begin(), s.end());
            for (const auto & [g, slot] : s) {
                const uint32_t c = slot / w;
                face_cells.push_back(c * 16 + (slot % w - mesh.h_n_nodes_of_cell(c)));
            }
            face_offsets.push_back(static_cast<uint32_t>(face_cells.size()));
        }
    }
    std::vector<uint32_t> offsets = {0}, slots, h_slots;
    std::vector<int64_t> class_row(mesh.n_nodes, -1), face_row(by_face.size(), -1);
    const auto add = [&](const Slots & s) {
        for (const auto & [g, slot] : s) slots.push_back(slot);
        offsets.push_back(static_cast<uint32_t>(slots.size()));
        return static_cast<int64_t>(offsets.size()) - 2;
    };
    std::vector<Vec> x;
    std::vector<Key> key;
    first = {0};
    for (uint32_t c = 0; c < n_owned; c++) {
        const uint32_t n = mesh.h_n_nodes_of_cell(c);
        const Anchors & a = anchors(n);
        anchor_points(mesh, c, x, key);
        for (uint32_t k = 0; k < (q == 1 ? n : a.center + 1u); k++) {
            int64_t g = 0;
            if (k < n) {
                int64_t & r = class_row[node_class[mesh.h_node_of_cell(c, k)]];
                if (r < 0) r = add(by_class[node_class[mesh.h_node_of_cell(c, k)]]);
                g = r;
            } else if (k < a.center) {
                const uint32_t f = face_group[face_first[c] + (k - n)];
                if (face_row[f] < 0) face_row[f] = add(by_face[f]);
                g = face_row[f];
            } else {
                g = add({{mesh.h_global_cell(c), c * w + k}});
            }
            anchor_row.push_back(static_cast<uint32_t>(g));
            sample_cells.push_back(c);
            h_slots.push_back(c * w + k);
            sample_points.push_back(x[k]);
        }
        first.push_back(static_cast<uint32_t>(anchor_row.size()));
    }
    projection = std::make_shared<NodeProjection>(mesh, dist, nccl, w, offsets, slots);
    sample_slots = to_device(h_slots, "node_projection_sample_slots");
}

EdgeSamples edges(const Mesh & mesh, const Layout & layout, Field & field) {
    const uint32_t q = layout.q, w = layout.edge_width;
    const size_t stride = 1 + field.m;
    const int64_t base = static_cast<int64_t>(field.rows.size() / stride);
    EdgeSamples out;
    std::vector<uint32_t> offsets = {0}, slots, h_slots;
    std::unordered_map<uint64_t, int64_t> shared;
    int64_t n_groups = 0;
    using Member = std::tuple<uint64_t, uint32_t, uint32_t, bool>;  // global cell, cell, edge, its points reversed
    const auto add = [&](std::vector<Member> members) {
        std::sort(members.begin(), members.end());
        for (uint32_t i = 1; i < q; i++) {
            for (const auto & [g, c, e, flip] : members) slots.push_back(c * w + e * (q - 1) + (flip ? q - i : i) - 1);
            offsets.push_back(static_cast<uint32_t>(slots.size()));
        }
        return n_groups++;
    };
    const auto node_class = [&](const uint32_t c, const uint32_t k) { return layout.node_class[mesh.h_node_of_cell(c, k)]; };
    const auto global_node = [&](const uint32_t c, const uint32_t k) {
        const uint32_t node = mesh.h_node_of_cell(c, k);
        return mesh.h_global_node_id.empty() ? uint64_t(node) : mesh.h_global_node_id[node];
    };
    std::vector<Vec> x;
    std::vector<Key> key;
    std::vector<double> levels;
    field.edge_first = {0};
    field.edge_row.clear();
    field.edge_flip.clear();
    for (uint32_t c = 0; c < mesh.n_owned(); c++) {
        const uint32_t n = mesh.h_n_nodes_of_cell(c);
        const Anchors & a = anchors(n);
        anchor_points(mesh, c, x, key);
        levels.resize(x.size());
        for (size_t k = 0; k < x.size(); k++) {
            levels[k] = level(field, field.rows.data() + size_t(field.anchor_row[field.first[c] + k]) * stride, x[k]);
        }
        for (uint32_t e = 0; e < a.edges.size(); e++) {
            uint16_t u = a.edges[e][0], v = a.edges[e][1];
            if ((levels[u] >= 0.0) == (levels[v] >= 0.0)) {
                field.edge_row.push_back(-1);
                field.edge_flip.push_back(0);
                continue;
            }
            if (key[v] < key[u]) std::swap(u, v);
            int64_t g = 0;
            bool flip = false;
            if (u == a.center) {
                g = add({{mesh.h_global_cell(c), c, e, false}});
            } else if (u >= n) {
                const uint32_t f = layout.face_group[layout.face_first[c] + (u - n)], k = node_class(c, v);
                const uint64_t edge_key = (uint64_t(1) << 63) | (uint64_t(f) << 32) | k;
                const auto it = shared.find(edge_key);
                if (it != shared.end()) {
                    g = it->second;
                } else {
                    std::vector<Member> members;
                    for (uint32_t i = layout.face_offsets[f]; i < layout.face_offsets[f + 1]; i++) {
                        const uint32_t c2 = layout.face_cells[i] / 16, j2 = layout.face_cells[i] % 16;
                        const uint32_t n2 = mesh.h_n_nodes_of_cell(c2);
                        const Anchors & a2 = anchors(n2);
                        for (const uint8_t k2 : a2.faces[j2]) {
                            if (node_class(c2, k2) != k) continue;
                            const int32_t e2 = a2.edge(static_cast<uint16_t>(n2 + j2), k2);
                            if (e2 >= 0) members.emplace_back(mesh.h_global_cell(c2), c2, static_cast<uint32_t>(e2), false);
                            break;
                        }
                    }
                    g = shared[edge_key] = add(std::move(members));
                }
            } else {
                const uint32_t ku = node_class(c, u), kv = node_class(c, v), lo = std::min(ku, kv), hi = std::max(ku, kv);
                flip = ku > kv;
                const uint64_t edge_key = (uint64_t(lo) << 32) | hi;
                const auto it = shared.find(edge_key);
                if (it != shared.end()) {
                    g = it->second;
                } else {
                    std::vector<Member> members;
                    for (uint32_t i = layout.class_offsets[lo]; i < layout.class_offsets[lo + 1]; i++) {
                        const uint32_t c2 = layout.class_cells[i], n2 = mesh.h_n_nodes_of_cell(c2);
                        int32_t k_lo = -1, k_hi = -1;
                        for (uint32_t k2 = 0; k2 < n2; k2++) {
                            if (k_lo < 0 && node_class(c2, k2) == lo) k_lo = static_cast<int32_t>(k2);
                            if (k_hi < 0 && node_class(c2, k2) == hi) k_hi = static_cast<int32_t>(k2);
                        }
                        if (k_lo < 0 || k_hi < 0) continue;
                        const int32_t e2 = anchors(n2).edge(static_cast<uint16_t>(k_lo), static_cast<uint16_t>(k_hi));
                        if (e2 < 0) continue;
                        const bool flip2 = global_node(c2, static_cast<uint32_t>(k_hi)) < global_node(c2, static_cast<uint32_t>(k_lo));
                        members.emplace_back(mesh.h_global_cell(c2), c2, static_cast<uint32_t>(e2), flip2);
                    }
                    g = shared[edge_key] = add(std::move(members));
                }
            }
            field.edge_row.push_back(base + g * (q - 1));
            field.edge_flip.push_back(flip ? 1 : 0);
            for (uint32_t i = 1; i < q; i++) {
                const double s = static_cast<double>(i) / static_cast<double>(q);
                Vec p{};
                for (size_t d = 0; d < 3; d++) p[d] = x[u][d] + s * (x[v][d] - x[u][d]);
                out.cells.push_back(c);
                h_slots.push_back(c * w + e * (q - 1) + i - 1);
                out.points.push_back(p);
            }
        }
        field.edge_first.push_back(static_cast<uint32_t>(field.edge_row.size()));
    }
    out.projection = std::make_shared<NodeProjection>(mesh, layout.dist, layout.nccl, w, offsets, slots);
    out.slots = to_device(h_slots, "node_projection_edge_slots");
    return out;
}

namespace {

/** @brief A point of a cell's simplices: an anchor, its level and values. */
struct Point {
    Vec x{};
    double level = 0.0;
    const double * row = nullptr;  // degree > 1: its row
    const double * values = nullptr;
    Key key{};
    uint16_t anchor = 0;
};

bool before(const Point & a, const Point & b) { return a.key < b.key; }

class Cutter {
    public:
        Cutter(const Mesh & mesh_in, const Field & field_in)
            : mesh(mesh_in), field(field_in), m(field_in.m), stride(1 + field_in.m) {
            out.elements.dimension = N_DIM - 1;
            out.elements.exact = false;
        }

        Cut run() {
            std::vector<Vec> x;
            std::vector<Key> key;
            std::vector<Point> points;
            for (uint32_t c = 0; c < mesh.n_owned(); c++) {
                const uint32_t n = mesh.h_n_nodes_of_cell(c);
                const Anchors & a = anchors(n);
                anchor_points(mesh, c, x, key);
                averaged.clear();
                points.assign(x.size(), Point{});
                for (uint32_t k = 0; k < (field.q == 1 ? n : x.size()); k++) {
                    const double * row = field.rows.data() + size_t(field.anchor_row[field.first[c] + k]) * stride;
                    points[k] = Point{x[k], level(field, row, x[k]), row, row + 1, key[k], static_cast<uint16_t>(k)};
                }
                if (field.q == 1) {
                    for (size_t j = 0; j < a.faces.size(); j++) {
                        std::vector<Point> corners;
                        for (const uint8_t k : a.faces[j]) corners.push_back(points[k]);
                        points[n + j] = average(std::move(corners), key[n + j], static_cast<uint16_t>(n + j));
                    }
                    points[a.center] = average(std::vector<Point>(points.begin(), points.begin() + n), key[a.center], a.center);
                    if (field.analytic) {
                        for (size_t k = n; k < points.size(); k++) points[k].level = field.analytic(points[k].x);
                    }
                }
                bool positive = false, negative = false;
                for (const Point & p : points) (p.level >= 0.0 ? positive : negative) = true;
                if (!positive || !negative) continue;
                for (const auto & s : a.simplices) {
                    std::vector<Point> simplex_points;
                    for (const uint16_t k : s) simplex_points.push_back(points[k]);
                    simplex(c, simplex_points);
                }
            }
            return std::move(out);
        }

    private:
        const Mesh & mesh;
        const Field & field;
        const uint32_t m;
        const size_t stride;
        Cut out;
        std::deque<std::vector<double>> averaged;  // values of the averages of the current cell

        /** @brief Degree 1: the average of points, summed in the order of their keys. */
        Point average(std::vector<Point> points, const Key & key, const uint16_t anchor) {
            std::sort(points.begin(), points.end(), before);
            Point a;
            a.key = key;
            a.anchor = anchor;
            std::vector<double> & v = averaged.emplace_back(m, 0.0);
            for (const Point & p : points) {
                for (size_t d = 0; d < 3; d++) a.x[d] += p.x[d];
                a.level += p.level;
                for (uint32_t j = 0; j < m; j++) v[j] += p.values[j];
            }
            const double count = static_cast<double>(points.size());
            for (size_t d = 0; d < 3; d++) a.x[d] /= count;
            a.level /= count;
            for (uint32_t j = 0; j < m; j++) v[j] /= count;
            a.values = v.data();
            return a;
        }

        /** @brief Where the edge between p and r crosses zero, from its end first in the order of before(). */
        size_t crossing(const uint32_t c, const Point & p, const Point & r) {
            const Point & a = before(p, r) ? p : r;
            const Point & b = before(p, r) ? r : p;
            if (field.analytic) {
                // The zero of the given level on the edge, by bisection from its ends' signs
                const bool up = a.level >= 0.0;
                double lo = 0.0, hi = 1.0;
                for (int k = 0; k < 64; k++) {
                    const double mid = 0.5 * (lo + hi);
                    Vec y{};
                    for (size_t d = 0; d < 3; d++) y[d] = a.x[d] + mid * (b.x[d] - a.x[d]);
                    ((field.analytic(y) >= 0.0) == up ? lo : hi) = mid;
                }
                return vertex(c, a, b, 0.5 * (lo + hi));
            }
            if (field.q == 1) return vertex(c, a, b, a.level / (a.level - b.level));
            double t = a.level / (a.level - b.level);
            if (!field.plane) {
                // The root of the level's polynomial on the edge, by bisection from its ends' signs
                const std::vector<const double *> rows = edge_rows(c, a, b);
                const bool up = a.level >= 0.0;
                double lo = 0.0, hi = 1.0;
                for (int k = 0; k < 64; k++) {
                    const double mid = 0.5 * (lo + hi);
                    const std::vector<double> w = lagrange_weights(field.q, mid);
                    double l = 0.0;
                    for (uint32_t i = 0; i <= field.q; i++) l += w[i] * (rows[i][0] - field.value);
                    ((l >= 0.0) == up ? lo : hi) = mid;
                }
                t = 0.5 * (lo + hi);
            }
            return vertex(c, a, b, t);
        }

        /** @brief Degree > 1: the rows of the edge from a to b, its ends' and its points'. */
        std::vector<const double *> edge_rows(const uint32_t c, const Point & a, const Point & b) const {
            const uint32_t q = field.q;
            const size_t i_edge = field.edge_first[c] + static_cast<size_t>(anchors(mesh.h_n_nodes_of_cell(c)).edge(a.anchor, b.anchor));
            const int64_t first = field.edge_row[i_edge];
            const bool flip = field.edge_flip[i_edge] != 0;
            if (first < 0) throw std::logic_error("node_projection::cut: a crossed edge without its points");
            std::vector<const double *> rows(q + 1);
            rows[0] = a.row;
            rows[q] = b.row;
            for (uint32_t i = 1; i < q; i++) rows[i] = field.rows.data() + size_t(first + (flip ? q - i : i) - 1) * stride;
            return rows;
        }

        /** @brief The vertex at t from a to b, its values linear (degree 1) or from the edge's polynomial. */
        size_t vertex(const uint32_t c, const Point & a, const Point & b, const double t) {
            Vec x{};
            for (size_t d = 0; d < 3; d++) x[d] = a.x[d] + t * (b.x[d] - a.x[d]);
            out.elements.vertices.push_back(x);
            if (field.q == 1) {
                for (uint32_t j = 0; j < m; j++) out.vertex_values.push_back(a.values[j] + t * (b.values[j] - a.values[j]));
            } else {
                const std::vector<const double *> rows = edge_rows(c, a, b);
                const std::vector<double> w = lagrange_weights(field.q, t);
                for (uint32_t j = 0; j < m; j++) {
                    double v = 0.0;
                    for (uint32_t i = 0; i <= field.q; i++) v += w[i] * rows[i][1 + j];
                    out.vertex_values.push_back(v);
                }
            }
            return out.elements.vertices.size() - 1;
        }

        /** @brief The normal of the element through xs in their order (2D: the segment's, to its right). */
        static Vec normal(const std::vector<Vec> & xs) {
            const Vec t = sub(xs[1], xs[0]);
            if constexpr (N_DIM == 2) {
                return {t[1], -t[0], 0.0};
            } else {
                return cross(t, sub(xs[2], xs[0]));
            }
        }

        /**
         * @brief An element of the crossings v of the simplex edges ends, facing toward increasing level, from
         *        up (the mean of the ends at or above zero) less down. Its order comes from the element of the
         *        edges' midpoints, which only the simplex shapes: an element through or near a point of the
         *        simplex, all but flat, faces the way its neighbors do.
         */
        void element(const uint32_t c, std::vector<size_t> v, const std::vector<std::pair<const Point *, const Point *>> & ends,
                     const Vec & up) {
            std::vector<Vec> mid;
            for (const auto & [p, r] : ends) {
                Vec x{};
                for (size_t d = 0; d < 3; d++) x[d] = 0.5 * (p->x[d] + r->x[d]);
                mid.push_back(x);
            }
            std::vector<Vec> xs;
            for (const size_t i : v) xs.push_back(out.elements.vertices[i]);
            Vec n = normal(xs);
            if (dot(n, n) == 0.0) {
                out.elements.vertices.resize(out.elements.vertices.size() - v.size());
                out.vertex_values.resize(out.elements.vertices.size() * m);
                return;
            }
            if (dot(normal(mid), up) < 0.0) {
                std::swap(v[0], v[1]);
                for (double & x : n) x = -x;
            }
            // Each element's vertices are the last ones, in order
            xs.clear();
            std::vector<double> vs;
            for (const size_t i : v) {
                xs.push_back(out.elements.vertices[i]);
                vs.insert(vs.end(), out.vertex_values.begin() + std::ptrdiff_t(i * m),
                          out.vertex_values.begin() + std::ptrdiff_t((i + 1) * m));
            }
            const size_t first = out.elements.vertices.size() - v.size();
            std::copy(xs.begin(), xs.end(), out.elements.vertices.begin() + std::ptrdiff_t(first));
            std::copy(vs.begin(), vs.end(), out.vertex_values.begin() + std::ptrdiff_t(first * m));
            region::Elements & e = out.elements;
            const double measure = std::sqrt(dot(n, n)) * (N_DIM == 2 ? 1.0 : 0.5);
            Vec center{}, direction{};
            for (size_t d = 0; d < 3; d++) {
                for (const Vec & x : xs) center[d] += x[d];
                center[d] /= static_cast<double>(xs.size());
                direction[d] = n[d] / std::sqrt(dot(n, n));
            }
            e.cell.push_back(c);
            e.center.push_back(center);
            e.direction.push_back(direction);
            e.measure.push_back(measure);
            e.offsets.push_back(static_cast<uint32_t>(e.vertices.size()));
            e.quad_points.push_back(center);
            e.quad_weights.push_back(measure);
            e.quad_normals.push_back(direction);
            e.quad_offsets.push_back(static_cast<uint32_t>(e.quad_points.size()));
        }

        void simplex(const uint32_t c, const std::vector<Point> & s) {
            std::vector<size_t> up, down;
            for (size_t i = 0; i < s.size(); i++) (s[i].level >= 0.0 ? up : down).push_back(i);
            if (up.empty() || down.empty()) return;
            Vec rise{};
            for (size_t d = 0; d < 3; d++) {
                for (const size_t i : up) rise[d] += s[i].x[d] / static_cast<double>(up.size());
                for (const size_t i : down) rise[d] -= s[i].x[d] / static_cast<double>(down.size());
            }
            if (up.size() == 2 && down.size() == 2) {
                const size_t a = up[0], b = up[1], p = down[0], q = down[1];
                const size_t ap = crossing(c, s[a], s[p]), aq = crossing(c, s[a], s[q]), bq = crossing(c, s[b], s[q]);
                element(c, {ap, aq, bq}, {{&s[a], &s[p]}, {&s[a], &s[q]}, {&s[b], &s[q]}}, rise);
                const size_t ap2 = crossing(c, s[a], s[p]), bq2 = crossing(c, s[b], s[q]), bp = crossing(c, s[b], s[p]);
                element(c, {ap2, bq2, bp}, {{&s[a], &s[p]}, {&s[b], &s[q]}, {&s[b], &s[p]}}, rise);
                return;
            }
            const bool lone_up = up.size() == 1;
            const size_t i = lone_up ? up[0] : down[0];
            const std::vector<size_t> & others = lone_up ? down : up;
            std::vector<size_t> v;
            std::vector<std::pair<const Point *, const Point *>> ends;
            for (const size_t j : others) {
                v.push_back(crossing(c, s[i], s[j]));
                ends.emplace_back(&s[i], &s[j]);
            }
            element(c, v, ends, rise);
        }
};

} // namespace

Cut cut(const Mesh & mesh, const Field & field) { return Cutter(mesh, field).run(); }

Cut clip(const Cut & in, const uint32_t m, const Vec & lo, const Vec & hi) {
    struct Vertex {
        Vec x{};
        std::vector<double> v;
    };
    // Where the edge between p and r crosses side's zero, from the end first by its coordinates
    const auto crossing = [&](const Vertex & p, const Vertex & r, const auto & side) {
        const Vertex & a = p.x < r.x ? p : r;
        const Vertex & b = p.x < r.x ? r : p;
        const double fa = side(a.x), t = fa / (fa - side(b.x));
        Vertex c;
        for (size_t d = 0; d < 3; d++) c.x[d] = a.x[d] + t * (b.x[d] - a.x[d]);
        for (uint32_t j = 0; j < m; j++) c.v.push_back(a.v[j] + t * (b.v[j] - a.v[j]));
        return c;
    };
    Cut out;
    region::Elements & o = out.elements;
    o.dimension = in.elements.dimension;
    o.exact = false;
    const auto add = [&](const uint32_t cell, const std::vector<Vertex> & vs, const Vec & direction) {
        double measure = 0.0;
        if constexpr (N_DIM == 2) {
            measure = std::sqrt(dot(sub(vs[1].x, vs[0].x), sub(vs[1].x, vs[0].x)));
        } else {
            const Vec n = cross(sub(vs[1].x, vs[0].x), sub(vs[2].x, vs[0].x));
            measure = 0.5 * std::sqrt(dot(n, n));
        }
        if (measure == 0.0) return;
        Vec center{};
        for (const Vertex & v : vs) {
            for (size_t d = 0; d < 3; d++) center[d] += v.x[d] / static_cast<double>(vs.size());
            o.vertices.push_back(v.x);
            out.vertex_values.insert(out.vertex_values.end(), v.v.begin(), v.v.end());
        }
        o.cell.push_back(cell);
        o.center.push_back(center);
        o.direction.push_back(direction);
        o.measure.push_back(measure);
        o.offsets.push_back(static_cast<uint32_t>(o.vertices.size()));
        o.quad_points.push_back(center);
        o.quad_weights.push_back(measure);
        o.quad_normals.push_back(direction);
        o.quad_offsets.push_back(static_cast<uint32_t>(o.quad_points.size()));
    };
    const region::Elements & e = in.elements;
    for (size_t k = 0; k < e.size(); k++) {
        std::vector<Vertex> poly;
        for (uint32_t i = e.offsets[k]; i < e.offsets[k + 1]; i++) {
            poly.push_back({e.vertices[i], std::vector<double>(in.vertex_values.begin() + std::ptrdiff_t(size_t(i) * m),
                                                               in.vertex_values.begin() + std::ptrdiff_t(size_t(i + 1) * m))});
        }
        for (size_t d = 0; d < N_DIM && !poly.empty(); d++) {
            for (const double s : {-1.0, 1.0}) {
                const double bound = s < 0.0 ? lo[d] : hi[d];
                const auto side = [d, s, bound](const Vec & x) { return s * (x[d] - bound); };
                std::vector<Vertex> kept;
                if (N_DIM == 2) {
                    const bool in0 = side(poly[0].x) <= 0.0, in1 = side(poly[1].x) <= 0.0;
                    if (in0 && in1) kept = poly;
                    if (in0 != in1) kept = in0 ? std::vector<Vertex>{poly[0], crossing(poly[0], poly[1], side)}
                                               : std::vector<Vertex>{crossing(poly[0], poly[1], side), poly[1]};
                } else {
                    for (size_t i = 0; i < poly.size(); i++) {
                        const Vertex & a = poly[i];
                        const Vertex & b = poly[(i + 1) % poly.size()];
                        const bool in_a = side(a.x) <= 0.0, in_b = side(b.x) <= 0.0;
                        if (in_a) kept.push_back(a);
                        if (in_a != in_b) kept.push_back(crossing(a, b, side));
                    }
                    if (kept.size() < 3) kept.clear();
                }
                poly = std::move(kept);
                if (poly.empty()) break;
            }
        }
        if (poly.empty()) continue;
        if constexpr (N_DIM == 2) {
            add(e.cell[k], poly, e.direction[k]);
        } else {
            for (size_t j = 1; j + 1 < poly.size(); j++) add(e.cell[k], {poly[0], poly[j], poly[j + 1]}, e.direction[k]);
        }
    }
    return out;
}

namespace {

/** @brief Per node of the Lagrange cell of this shape and degree, its linear weights of the vertices times q^dim. */
const std::vector<uint32_t> & scaled_weights(const lagrange::Shape shape, const uint32_t q) {
    static std::map<std::pair<lagrange::Shape, uint32_t>, std::vector<uint32_t>> cache;
    auto [it, fresh] = cache.try_emplace({shape, q});
    if (fresh) {
        double scale = 1.0;
        for (uint32_t d = 0; d < N_DIM; d++) scale *= double(q);
        for (const double x : lagrange::basis(shape, 1, lagrange::reference_nodes(shape, q))) {
            it->second.push_back(static_cast<uint32_t>(std::llround(x * scale)));
        }
    }
    return it->second;
}

} // namespace

LagrangeSlots lagrange_slots(const Mesh & mesh, const curved::Geometry * curves, const uint32_t c, const uint32_t q,
                             const bool interior) {
    LagrangeSlots out;
    out.pieces = lagrange::pieces(mesh, curves, c, q);
    const auto global_node = [&](const uint32_t n) {
        return mesh.h_global_node_id.empty() ? uint64_t(n) : mesh.h_global_node_id[n];
    };
    const bool pyramid = N_DIM == 3 && mesh.h_n_nodes_of_cell(c) == 5;
    std::vector<LagrangeKey> keys;
    std::vector<std::array<uint32_t, 4>> locals;
    std::vector<int64_t> at;  // per node: its entry in keys, or -1 inside
    for (size_t pi = 0; pi < out.pieces.size(); pi++) {
        const lagrange::Piece & piece = out.pieces[pi];
        const std::vector<uint32_t> & w = scaled_weights(piece.shape, q);
        const uint32_t nv = static_cast<uint32_t>(piece.nodes.size());
        for (size_t l = 0; l < w.size() / nv; l++) {
            std::vector<std::pair<uint64_t, std::pair<uint32_t, uint32_t>>> terms;  // global node, (weight, local)
            const auto add = [&](const uint32_t node, const uint32_t weight) {
                if (weight == 0) return;
                const auto same = std::ranges::find_if(terms, [&](const auto & t) { return t.second.second == node; });
                if (same != terms.end()) {
                    same->second.first += weight;
                } else {
                    terms.push_back({global_node(node), {weight, node}});
                }
            };
            // A pyramid's base, split along its diagonal 0-2: bilinear in its four corners, as a hexahedron's face,
            // so that the nodes of both are one
            const bool base = pyramid && w[l * nv + 3] == 0;
            if (base) {
                const uint32_t w1 = w[l * nv + 1] / (q * q), w2 = w[l * nv + 2] / (q * q);
                const uint32_t i = pi == 0 ? w1 + w2 : w1, j = pi == 0 ? w2 : w1 + w2;
                const std::array<uint32_t, 4> corner = {out.pieces[0].nodes[0], out.pieces[0].nodes[1],
                                                        out.pieces[0].nodes[2], out.pieces[1].nodes[2]};
                add(corner[0], (q - i) * (q - j) * q);
                add(corner[1], i * (q - j) * q);
                add(corner[2], i * j * q);
                add(corner[3], (q - i) * j * q);
            } else {
                for (uint32_t k = 0; k < nv; k++) add(piece.nodes[k], w[l * nv + k]);
            }
            if (!base && terms.size() == nv) {
                at.push_back(-1);
                continue;
            }
            if (terms.size() > 4) throw std::logic_error("lagrange_slots: a boundary node of more than four vertices");
            std::sort(terms.begin(), terms.end());
            LagrangeKey k;
            std::array<uint32_t, 4> local{};
            for (size_t i = 0; i < terms.size(); i++) {
                k.node[i] = terms[i].first;
                k.w[i] = terms[i].second.first;
                local[i] = terms[i].second.second;
            }
            at.push_back(static_cast<int64_t>(keys.size()));
            keys.push_back(k);
            locals.push_back(local);
        }
    }
    std::vector<uint32_t> sorted(keys.size()), slot_of_entry(keys.size());
    std::iota(sorted.begin(), sorted.end(), 0u);
    std::sort(sorted.begin(), sorted.end(), [&](uint32_t i, uint32_t j) { return keys[i] < keys[j]; });
    for (size_t i = 0; i < sorted.size(); i++) {
        if (i == 0 || keys[sorted[i]] != keys[sorted[i - 1]]) {
            out.keys.push_back(keys[sorted[i]]);
            out.local.push_back(locals[sorted[i]]);
        }
        slot_of_entry[sorted[i]] = static_cast<uint32_t>(out.keys.size()) - 1;
    }
    out.n_slots = static_cast<uint32_t>(out.keys.size());
    for (const int64_t e : at) {
        if (e >= 0) {
            out.slot.push_back(static_cast<int32_t>(slot_of_entry[size_t(e)]));
        } else {
            out.slot.push_back(interior ? static_cast<int32_t>(out.n_slots++) : -1);
        }
    }
    return out;
}

LagrangeKey class_key(const Mesh & mesh, const LagrangeKey & key, const std::array<uint32_t, 4> & local) {
    LagrangeKey k;
    std::vector<std::pair<uint64_t, uint32_t>> terms;
    for (size_t i = 0; i < 4 && key.node[i] != UINT64_MAX; i++) {
        const uint64_t c = mesh.h_node_key[local[i]];
        const auto same = std::ranges::find_if(terms, [&](const auto & t) { return t.first == c; });
        if (same != terms.end()) {
            same->second += key.w[i];
        } else {
            terms.push_back({c, key.w[i]});
        }
    }
    std::sort(terms.begin(), terms.end());
    for (size_t i = 0; i < terms.size(); i++) k.node[i] = terms[i].first, k.w[i] = terms[i].second;
    return k;
}

uint32_t lagrange_width(const Mesh & mesh, const uint32_t q, const bool interior) {
    uint32_t width = 0;
    for (uint32_t c = 0; c < mesh.n_cells; c++) {
        const uint32_t n = mesh.h_n_nodes_of_cell(c);
        const bool pyramid = N_DIM == 3 && n == 5;
        const lagrange::Shape shape = pyramid ? lagrange::Shape::TETRAHEDRON : lagrange::shape_of(N_DIM, n);
        uint32_t nodes = lagrange::n_nodes(shape, q) * (pyramid ? 2 : 1);
        if (!interior && q < 2) nodes = std::min(nodes, n);
        width = std::max(width, nodes);
    }
    return mesh.n_global_cells > 0 ? comm::allreduce(width, comm::Op::MAX) : width;
}

} // namespace node_projection
