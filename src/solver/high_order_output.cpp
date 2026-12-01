/**
 * @file high_order_output.cpp
 * @brief The high-order view of the snapshots.
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 */

#include "high_order_output.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <string>
#include <tuple>
#include <type_traits>

#include "comm.h"
#include "gated.h"
#include "lagrange.h"
#include "mesh_block.h"
#include "node_projection.h"
#include "teno.h"

namespace {

/** @brief The fields at the nodes: their codes, in the order of field_names. */
enum Code : uint8_t { RHO, RHOU, RHOU_X, RHOU_Y, RHOU_Z, U, U_X, U_Y, U_Z, P, RHOE, T, H, MACH, N_CODES };

constexpr const char * NAMES[N_CODES] = {"RHO", "RHOU", "RHOU_X", "RHOU_Y", "RHOU_Z", "U", "U_X",
                                         "U_Y", "U_Z", "P", "RHOE", "T", "H", "MACH"};

/** @brief The fields a gas has at the nodes: those of rho, u and p, and with a single gas those of its constant gamma. */
std::vector<std::string> field_names(bool mixture) {
    std::vector<std::string> out;
    for (uint8_t c = 0; c < N_CODES; c++) {
        if ((c == RHOU_Z || c == U_Z) && N_DIM == 2) continue;
        if (mixture && c >= RHOE) continue;
        out.emplace_back(NAMES[c]);
    }
    return out;
}

uint8_t code_of(const std::string & name) {
    return static_cast<uint8_t>(std::find(std::begin(NAMES), std::end(NAMES), name) - std::begin(NAMES));
}

constexpr uint64_t CHUNK_NODES = uint64_t(1) << 18;

/**
 * @brief A node on the boundary of a Lagrange cell, the same on every cell
 *        sharing it: the mesh nodes of its nonzero linear weights (global ids,
 *        or periodic classes), in increasing order, and those weights times
 *        order^dim, integers.
 */
struct Key {
    std::array<uint64_t, 4> node{UINT64_MAX, UINT64_MAX, UINT64_MAX, UINT64_MAX};
    std::array<uint32_t, 4> w{};
    auto operator<=>(const Key &) const = default;
};

/** @brief A local cell's slot: the key of its point, its cell and that cell's global id. */
struct Slot {
    Key key;
    uint64_t global_cell = 0;
    uint32_t cell = 0, slot = 0;
    std::array<uint32_t, 4> local{};  // the key's mesh nodes
};

/** @brief The values of a, 16 bits per column, exact in any rtype. */
constexpr uint32_t ID_COLUMNS = 3;

} // namespace

void HighOrderOutput::init(std::shared_ptr<Mesh> mesh_in, const FaceReconstruction * reconstruction, bool mixture,
                           LagrangeView & view_in) {
    mesh = std::move(mesh_in);
    view = &view_in;
    built.reset();
    *view = LagrangeView{};
    if (!reconstruction || reconstruction->get_type() != FaceReconstructionType::TENO) return;
    const uint32_t degree = static_cast<const TENO *>(reconstruction)->degree;
    view->order = degree;
    view->method = "TENO";
    view->reconstruction_order = int(degree) + 1;
    view->fields = field_names(mixture);
}

void HighOrderOutput::setup() {
    built.reset();
    welded.reset();
    if (!view || view->requested.empty()) return;
    Built b;
    b.view = view;
    build(b);
    if (view->welded.wanted) weld(b);
    built = std::move(b);
}

void HighOrderOutput::weld(Built & b) {
    LagrangeView & v = *b.view;
    LagrangeView::Welded & out = v.welded;
    const Mesh & m = *mesh;
    const uint32_t q = v.order, n_owned = m.n_owned(), n_cells = m.n_cells;
    const bool distributed = m.n_global_cells > 0;
    const bool classes = !m.h_node_key.empty() && !m.is_rotational();
    const auto global_node = [&](uint32_t n) { return m.h_global_node_id.empty() ? uint64_t(n) : m.h_global_node_id[n]; };
    double scale = 1.0;
    for (uint32_t d = 0; d < N_DIM; d++) scale *= double(q);

    // Each node of the Lagrange cells of a local cell: inside it (-1), or on its boundary, its key
    std::map<lagrange::Shape, std::vector<uint32_t>> weights;  // [node][vertex] times scale
    std::vector<Slot> slots;
    std::vector<uint64_t> cell_first(size_t(n_cells) + 1, 0);
    std::vector<std::vector<int32_t>> node_slot(n_owned);  // owned cells: per node of its Lagrange cells
    std::vector<Slot> cell;
    uint32_t width = 0;
    for (uint32_t c = 0; c < n_cells; c++) {
        cell.clear();
        std::vector<int64_t> at;  // per node: its entry in cell, or -1
        const std::vector<lagrange::Piece> pieces = lagrange::pieces(m, nullptr, c, q);
        const bool pyramid = N_DIM == 3 && m.h_n_nodes_of_cell(c) == 5;
        for (size_t pi = 0; pi < pieces.size(); pi++) {
            const lagrange::Piece & piece = pieces[pi];
            auto [it, fresh] = weights.try_emplace(piece.shape);
            const uint32_t nv = static_cast<uint32_t>(piece.nodes.size());
            if (fresh) {
                const std::vector<double> linear = lagrange::basis(piece.shape, 1, lagrange::reference_nodes(piece.shape, q));
                for (const double x : linear) it->second.push_back(static_cast<uint32_t>(std::llround(x * scale)));
            }
            const std::vector<uint32_t> & w = it->second;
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
                // A pyramid's base, split along its diagonal 0-2: bilinear in its four corners, as a hexahedron's
                // face, so that the nodes of both are one
                const bool base = pyramid && w[l * nv + 3] == 0;
                if (base) {
                    const uint32_t w1 = w[l * nv + 1] / (q * q), w2 = w[l * nv + 2] / (q * q);
                    const uint32_t i = pi == 0 ? w1 + w2 : w1, j = pi == 0 ? w2 : w1 + w2;
                    const std::array<uint32_t, 4> corner = {pieces[0].nodes[0], pieces[0].nodes[1], pieces[0].nodes[2],
                                                            pieces[1].nodes[2]};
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
                if (terms.size() > 4) throw std::logic_error("HighOrderOutput: a boundary node of more than four vertices");
                std::sort(terms.begin(), terms.end());
                Slot s{{}, m.h_global_cell(c), c, 0, {}};
                for (size_t i = 0; i < terms.size(); i++) {
                    s.key.node[i] = terms[i].first;
                    s.key.w[i] = terms[i].second.first;
                    s.local[i] = terms[i].second.second;
                }
                at.push_back(static_cast<int64_t>(cell.size()));
                cell.push_back(s);
            }
        }
        // The cell's slots: its distinct keys in order, alike on every rank that has the cell
        std::vector<uint32_t> sorted(cell.size()), slot_of_entry(cell.size());
        std::iota(sorted.begin(), sorted.end(), 0u);
        std::sort(sorted.begin(), sorted.end(), [&](uint32_t i, uint32_t j) { return cell[i].key < cell[j].key; });
        uint32_t n_slots = 0;
        for (size_t i = 0; i < sorted.size(); i++) {
            if (i == 0 || cell[sorted[i]].key != cell[sorted[i - 1]].key) {
                slots.push_back(cell[sorted[i]]);
                slots.back().slot = n_slots++;
            }
            slot_of_entry[sorted[i]] = n_slots - 1;
        }
        width = std::max(width, n_slots);
        cell_first[c + 1] = cell_first[c] + n_slots;
        if (c < n_owned) {
            for (const int64_t e : at) node_slot[c].push_back(e < 0 ? -1 : static_cast<int32_t>(slot_of_entry[size_t(e)]));
        }
    }
    width = comm::size() > 1 ? comm::allreduce(width, comm::Op::MAX) : width;
    if (uint64_t(n_cells) * width > UINT32_MAX) throw std::logic_error("HighOrderOutput: too many welded slots on a rank");
    const auto slot_of = [&](const Slot & s) { return s.cell * width + s.slot; };

    // The points: slots of the same key, the first of the lowest global cell owning it
    std::vector<uint32_t> order(slots.size());
    std::iota(order.begin(), order.end(), 0u);
    const auto by = [&](const std::vector<Key> & key) {
        std::sort(order.begin(), order.end(), [&](uint32_t i, uint32_t j) {
            return std::tie(key[i], slots[i].global_cell) < std::tie(key[j], slots[j].global_cell);
        });
    };
    std::vector<Key> key(slots.size());
    for (size_t i = 0; i < slots.size(); i++) key[i] = slots[i].key;
    by(key);
    std::vector<uint32_t> run(slots.size()), owner(slots.size());  // per slot: its point's run, the run's first slot
    for (size_t i = 0, r = 0; i < order.size(); i++) {
        if (i > 0 && slots[order[i]].key != slots[order[i - 1]].key) r = i;
        run[order[i]] = static_cast<uint32_t>(r);
        owner[order[i]] = order[r];
    }
    // The groups averaged: the slots of the same key, or periodic class
    const auto class_key = [&](const Slot & s) {
        Key k;
        std::vector<std::pair<uint64_t, uint32_t>> terms;
        for (size_t i = 0; i < 4 && s.key.node[i] != UINT64_MAX; i++) {
            const uint64_t c = m.h_node_key[s.local[i]];
            const auto same = std::ranges::find_if(terms, [&](const auto & t) { return t.first == c; });
            if (same != terms.end()) {
                same->second += s.key.w[i];
            } else {
                terms.push_back({c, s.key.w[i]});
            }
        }
        std::sort(terms.begin(), terms.end());
        for (size_t i = 0; i < terms.size(); i++) k.node[i] = terms[i].first, k.w[i] = terms[i].second;
        return k;
    };
    if (classes) {
        for (size_t i = 0; i < slots.size(); i++) key[i] = class_key(slots[i]);
        by(key);
    }
    std::vector<int64_t> group(slots.size(), -1);
    std::vector<uint32_t> offsets = {0}, members;
    for (size_t i = 0; i < order.size();) {
        size_t j = i;
        bool owned = false;
        while (j < order.size() && key[order[j]] == key[order[i]]) owned |= slots[order[j++]].cell < n_owned;
        if (owned) {
            for (size_t k = i; k < j; k++) {
                members.push_back(slot_of(slots[order[k]]));
                group[order[k]] = static_cast<int64_t>(offsets.size()) - 1;
            }
            offsets.push_back(static_cast<uint32_t>(members.size()));
        }
        i = j;
    }

    Weld wd;
    wd.projection = std::make_shared<NodeProjection>(m, width, offsets, members);
    out.point_of.assign(v.n_nodes(), 0);
    out.points.clear();
    std::vector<int64_t> point_of_run(slots.size(), -1);
    std::vector<uint32_t> sample_node(slots.size(), UINT32_MAX);
    // Per owned cell, the points it owns in the order of its nodes: their index there
    std::vector<uint64_t> n_own(n_owned, 0);
    std::vector<int64_t> own_index(slots.size(), -1);
    std::vector<std::pair<uint32_t, uint64_t>> owned_points;  // per point: its owner cell (owned) and index, or UINT32_MAX
    std::vector<uint32_t> owned_cells = m.cells_by_global_id();
    std::erase_if(owned_cells, [&](uint32_t c) { return c >= n_owned; });
    for (size_t k = 0; k < owned_cells.size(); k++) {
        const uint32_t c = owned_cells[k];
        const uint64_t first = v.first_node[v.first_entry[k]];
        for (size_t l = 0; l < node_slot[c].size(); l++) {
            const uint64_t node = first + l;
            const int32_t e = node_slot[c][l];
            if (e < 0) {
                out.point_of[node] = wd.point_node.size();
                wd.point_node.push_back(node);
                wd.point_group.push_back(-1);
                owned_points.push_back({c, n_own[c]++});
                for (size_t d = 0; d < 3; d++) out.points.push_back(v.points[3 * node + d]);
                continue;
            }
            const size_t i = cell_first[c] + uint32_t(e);
            if (sample_node[i] == UINT32_MAX) sample_node[i] = static_cast<uint32_t>(node);
            const size_t o = owner[i];
            if (slots[o].cell == c && own_index[o] < 0) own_index[o] = static_cast<int64_t>(n_own[c]++);
            int64_t & p = point_of_run[run[i]];
            if (p < 0) {
                p = static_cast<int64_t>(wd.point_node.size());
                wd.point_node.push_back(node);
                wd.point_group.push_back(group[i]);
                owned_points.push_back({UINT32_MAX, o});
                const Slot & s = slots[i];
                std::array<double, 3> x{};
                for (size_t t = 0; t < 4 && s.key.node[t] != UINT64_MAX; t++) {
                    for (size_t d = 0; d < N_DIM; d++) x[d] += double(s.key.w[t]) / scale * double(m.h_node_coords(s.local[t], d));
                }
                for (size_t d = 0; d < 3; d++) out.points.push_back(static_cast<rtype>(x[d]));
            }
            out.point_of[node] = static_cast<uint64_t>(p);
        }
    }

    // The global ids: the owner cells' points numbered in the order of their global ids
    std::vector<uint64_t> offset(n_owned, 0);
    if (distributed) {
        const int p = comm::size();
        std::vector<std::vector<uint64_t>> send(static_cast<size_t>(p));
        for (const uint32_t c : owned_cells) {
            const uint64_t g = m.h_global_cell(c);
            int r = static_cast<int>(g * uint64_t(p) / m.n_global_cells);
            while (r > 0 && block_begin(m.n_global_cells, r, p) > g) r--;
            while (r + 1 < p && block_begin(m.n_global_cells, r + 1, p) <= g) r++;
            send[size_t(r)].insert(send[size_t(r)].end(), {g, n_own[c]});
        }
        const comm::Received<uint64_t> got = comm::exchange(std::move(send));
        std::vector<std::pair<uint64_t, size_t>> cells;  // global id, received pair
        for (size_t i = 0; i < got.data.size(); i += 2) cells.push_back({got.data[i], i / 2});
        std::sort(cells.begin(), cells.end());
        std::vector<uint64_t> start(cells.size());
        uint64_t total = 0;
        for (const auto & [g, i] : cells) {
            start[i] = total;
            total += got.data[2 * i + 1];
        }
        const std::vector<uint64_t> totals = comm::allgatherv(std::vector<uint64_t>{total});
        const uint64_t before = std::accumulate(totals.begin(), totals.begin() + comm::rank(), uint64_t(0));
        out.n_global = std::accumulate(totals.begin(), totals.end(), uint64_t(0));
        std::vector<std::vector<uint64_t>> reply(static_cast<size_t>(p));
        for (int r = 0; r < p; r++) {
            for (uint64_t i = got.offsets[size_t(r)] / 2; i < got.offsets[size_t(r) + 1] / 2; i++) {
                reply[size_t(r)].push_back(before + start[i]);
            }
        }
        const comm::Received<uint64_t> back = comm::exchange(std::move(reply));
        std::vector<size_t> next(static_cast<size_t>(p), 0);
        for (const uint32_t c : owned_cells) {
            const uint64_t g = m.h_global_cell(c);
            int r = static_cast<int>(g * uint64_t(p) / m.n_global_cells);
            while (r > 0 && block_begin(m.n_global_cells, r, p) > g) r--;
            while (r + 1 < p && block_begin(m.n_global_cells, r + 1, p) <= g) r++;
            offset[c] = back.data[back.offsets[size_t(r)] + next[size_t(r)]++];
        }
    } else {
        for (const uint32_t c : owned_cells) {
            offset[c] = out.n_global;
            out.n_global += n_own[c];
        }
    }
    out.ids.assign(wd.point_node.size(), 0);
    std::vector<uint32_t> fetch_offsets = {0}, fetch_slots, own_slot;
    std::vector<rtype> own_ids;
    wd.fetched.assign(wd.point_node.size(), -1);
    for (size_t pt = 0; pt < owned_points.size(); pt++) {
        const auto [c, i] = owned_points[pt];
        if (c != UINT32_MAX) {
            out.ids[pt] = offset[c] + i;
            continue;
        }
        const Slot & o = slots[i];
        if (o.cell < n_owned) {
            out.ids[pt] = offset[o.cell] + uint64_t(own_index[i]);
            continue;
        }
        wd.fetched[pt] = static_cast<int64_t>(fetch_offsets.size()) - 1;
        fetch_slots.push_back(slot_of(o));
        fetch_offsets.push_back(static_cast<uint32_t>(fetch_slots.size()));
    }
    for (uint32_t c = 0; c < n_owned; c++) {
        for (uint64_t i = cell_first[c]; i < cell_first[c + 1]; i++) {
            if (own_index[i] < 0) continue;
            own_slot.push_back(slot_of(slots[i]));
            const uint64_t id = offset[c] + uint64_t(own_index[i]);
            for (uint32_t j = 0; j < ID_COLUMNS; j++) own_ids.push_back(static_cast<rtype>((id >> (16 * j)) & 0xffff));
        }
    }
    wd.owners = std::make_shared<NodeProjection>(m, width, fetch_offsets, fetch_slots);
    wd.own_slot = Kokkos::View<uint32_t *>("high_order_own_slot", own_slot.size());
    Kokkos::deep_copy(wd.own_slot, Kokkos::View<const uint32_t *, Kokkos::HostSpace>(own_slot.data(), own_slot.size()));
    wd.own_ids = Kokkos::View<rtype **, Kokkos::LayoutRight>("high_order_own_ids", own_slot.size(), ID_COLUMNS);
    Kokkos::deep_copy(wd.own_ids, Kokkos::View<const rtype **, Kokkos::LayoutRight, Kokkos::HostSpace>(own_ids.data(), own_slot.size(), ID_COLUMNS));

    // The samples averaged: per slot of an owned cell, a node of it
    std::vector<uint32_t> h_node, h_slot;
    for (uint32_t c = 0; c < n_owned; c++) {
        for (uint64_t i = cell_first[c]; i < cell_first[c + 1]; i++) {
            if (sample_node[i] == UINT32_MAX) continue;
            h_node.push_back(sample_node[i]);
            h_slot.push_back(slot_of(slots[i]));
        }
    }
    const auto upload = [](const std::vector<uint32_t> & h, const char * label) {
        Kokkos::View<uint32_t *> d(label, h.size());
        Kokkos::deep_copy(d, Kokkos::View<const uint32_t *, Kokkos::HostSpace>(h.data(), h.size()));
        return d;
    };
    wd.sample_node = upload(h_node, "high_order_sample_node");
    wd.sample_slot = upload(h_slot, "high_order_sample_slot");
    std::vector<uint32_t> base, size, h_columns;
    for (const std::string & name : v.requested) {
        const uint32_t n_comp = LagrangeView::components(name);
        h_columns.push_back(static_cast<uint32_t>(base.size()));
        for (uint32_t d = 0; d < n_comp; d++) {
            base.push_back(h_columns.back());
            size.push_back(n_comp);
        }
    }
    wd.n_columns = static_cast<uint32_t>(base.size());
    wd.column_base = upload(base, "high_order_column_base");
    wd.column_size = upload(size, "high_order_column_size");
    wd.values.assign(size_t(wd.n_columns) * wd.point_node.size(), rtype(0));
    out.values = [this, n = wd.point_node.size(), h_columns, names = v.requested](const std::string & name) {
        const size_t f = static_cast<size_t>(std::find(names.begin(), names.end(), name) - names.begin());
        return static_cast<const rtype *>(welded->values.data() + uint64_t(h_columns.at(f)) * n);
    };
    welded = std::move(wd);
}

void HighOrderOutput::fetch_ids(const Distribution * dist, const bool nccl) {
    Weld & wd = *welded;
    LagrangeView::Welded & out = view->welded;
    const NodeProjection & owners = *wd.owners;
    Kokkos::View<double **, Kokkos::LayoutRight> ids("high_order_fetched_ids", owners.n_groups(), ID_COLUMNS);
    owners.begin(ID_COLUMNS);
    owners.pack(wd.own_ids, wd.own_slot, 0, 0);
    owners.average(dist, nccl, ids, 0);
    const auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ids);
    for (size_t pt = 0; pt < wd.fetched.size(); pt++) {
        if (wd.fetched[pt] < 0) continue;
        uint64_t id = 0;
        for (uint32_t j = 0; j < ID_COLUMNS; j++) id |= static_cast<uint64_t>(h(size_t(wd.fetched[pt]), j)) << (16 * j);
        out.ids[pt] = id;
    }
    wd.owners.reset();
    wd.own_slot = {};
    wd.own_ids = {};
}

void HighOrderOutput::average(const Distribution * dist, const bool nccl) {
    Weld & wd = *welded;
    const Built & b = *built;
    const NodeProjection & projection = *wd.projection;
    const uint32_t n_cols = wd.n_columns;
    const uint64_t n = b.n_nodes;
    const Kokkos::View<rtype *, Kokkos::SharedHostPinnedSpace> values = b.values;
    const Kokkos::View<uint32_t *> node = wd.sample_node, base = wd.column_base, size = wd.column_size;
    Kokkos::View<rtype **, Kokkos::LayoutRight> rows("high_order_weld_rows", node.extent(0), n_cols);
    gated::parallel_for("high_order_weld_rows", static_cast<uint32_t>(node.extent(0)), KOKKOS_LAMBDA(const uint32_t s) {
        for (uint32_t j = 0; j < n_cols; j++) rows(s, j) = values(uint64_t(base(j)) * n + uint64_t(node(s)) * size(j) + (j - base(j)));
    });
    Kokkos::View<double **, Kokkos::LayoutRight> averages("high_order_weld_averages", projection.n_groups(), n_cols);
    const uint32_t block = projection.columns_per_pass(n_cols);
    for (uint32_t j0 = 0; j0 < n_cols; j0 += block) {
        projection.begin(std::min(block, n_cols - j0));
        projection.pack(rows, wd.sample_slot, 0, j0);
        projection.average(dist, nccl, averages, j0);
    }
    const auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), averages);
    const auto h_base = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), base);
    const auto h_size = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), size);
    const size_t n_points = wd.point_node.size();
    for (uint32_t j = 0; j < n_cols; j++) {
        const uint64_t at = uint64_t(h_base(j)) * n_points, d = j - h_base(j), k = h_size(j);
        for (size_t p = 0; p < n_points; p++) {
            wd.values[at + p * k + d] = wd.point_group[p] < 0
                                            ? values(uint64_t(h_base(j)) * n + wd.point_node[p] * k + d)
                                            : static_cast<rtype>(h(size_t(wd.point_group[p]), j));
        }
    }
}

void HighOrderOutput::build(Built & b) {
    LagrangeView & v = *b.view;
    const uint32_t order = v.order;
    std::vector<uint32_t> owned = mesh->cells_by_global_id();
    std::erase_if(owned, [&](uint32_t c) { return c >= mesh->n_owned(); });

    // The Lagrange cells of each shape, with given nodes or not
    constexpr uint32_t N_SHAPES = 5;
    struct Host {
        std::vector<uint32_t> cells, geometry;
        std::vector<uint64_t> first_node;
        std::vector<lagrange::Point> reference;
        std::vector<double> linear;
    } host[N_SHAPES][2];
    std::vector<lagrange::Point> geometry_points;
    v.first_entry.assign(1, 0);
    v.first_node.assign(1, 0);
    v.types.clear();
    v.points.clear();
    const curved::Geometry * curves = mesh->curved_geometry.get();
    for (const uint32_t c : owned) {
        for (const lagrange::Piece & piece : lagrange::pieces(*mesh, curves, c, order)) {
            Host & h = host[static_cast<uint32_t>(piece.shape)][piece.exact ? 1 : 0];
            if (h.reference.empty()) {
                h.reference = lagrange::reference_nodes(piece.shape, order);
                if (!piece.exact) h.linear = lagrange::basis(piece.shape, 1, h.reference);
            }
            h.cells.push_back(c);
            h.geometry.push_back(static_cast<uint32_t>(geometry_points.size()));
            h.first_node.push_back(v.first_node.back());
            const size_t m = h.reference.size(), n = piece.points.size();
            for (size_t l = 0; l < m; l++) {
                for (size_t d = 0; d < 3; d++) {
                    double x = 0.0;
                    if (piece.exact) {
                        x = piece.points[l][d];
                    } else {
                        for (size_t k = 0; k < n; k++) x += h.linear[l * n + k] * piece.points[k][d];
                    }
                    v.points.push_back(static_cast<rtype>(x));
                }
            }
            geometry_points.insert(geometry_points.end(), piece.points.begin(), piece.points.end());
            v.first_node.push_back(v.first_node.back() + m);
            v.types.push_back(lagrange::vtk_type(piece.shape));
        }
        v.first_entry.push_back(v.types.size());
    }
    b.n_nodes = v.first_node.back();

    b.geometry = Kokkos::View<rtype *[N_DIM]>("high_order_geometry", geometry_points.size());
    {
        auto h_geometry = Kokkos::create_mirror_view(b.geometry);
        for (size_t k = 0; k < geometry_points.size(); k++) {
            FOR_I_DIM h_geometry(k, i) = static_cast<rtype>(geometry_points[k][i]);
        }
        Kokkos::deep_copy(b.geometry, h_geometry);
    }
    const auto upload = [](const auto & values, const std::string & label) {
        using T = typename std::decay_t<decltype(values)>::value_type;
        Kokkos::View<T *> out(label, values.size());
        Kokkos::deep_copy(out, Kokkos::View<const T *, Kokkos::HostSpace>(values.data(), values.size()));
        return out;
    };
    for (auto & shape : host) {
        for (uint32_t e = 0; e < 2; e++) {
            Host & h = shape[e];
            if (h.cells.empty()) continue;
            Group g;
            g.exact = e == 1;
            g.m = static_cast<uint32_t>(h.reference.size());
            g.n_cells = static_cast<uint32_t>(h.cells.size());
            g.chunk = static_cast<uint32_t>(std::clamp<uint64_t>(CHUNK_NODES / g.m, 1, g.n_cells));
            const size_t padded = (size_t(g.n_cells) + g.chunk - 1) / g.chunk * g.chunk;
            h.cells.resize(padded, h.cells.back());
            h.geometry.resize(padded, h.geometry.back());
            h.first_node.resize(padded, h.first_node.back());
            g.cells = upload(h.cells, "high_order_cells");
            g.geometry = upload(h.geometry, "high_order_geometry_first");
            g.first_node = upload(h.first_node, "high_order_first_node");
            if (!g.exact) {
                g.n_basis = static_cast<uint32_t>(h.linear.size() / g.m);
                g.basis = Kokkos::View<rtype **>("high_order_basis", g.m, g.n_basis);
                auto basis = Kokkos::create_mirror_view(g.basis);
                for (uint32_t l = 0; l < g.m; l++) {
                    for (uint32_t k = 0; k < g.n_basis; k++) basis(l, k) = static_cast<rtype>(h.linear[l * g.n_basis + k]);
                }
                Kokkos::deep_copy(g.basis, basis);
            }
            g.offsets = Kokkos::View<rtype *[N_DIM]>("high_order_offsets", size_t(g.chunk) * g.m);
            g.W = Kokkos::View<rtype *[N_CONSERVATIVE]>("high_order_W", size_t(g.chunk) * g.m);
            b.groups.push_back(std::move(g));
        }
    }

    // The requested fields' columns
    std::vector<uint8_t> h_codes;
    std::vector<uint32_t> h_columns;
    uint32_t n_columns = 0;
    for (const std::string & name : v.requested) {
        h_codes.push_back(code_of(name));
        h_columns.push_back(n_columns);
        n_columns += LagrangeView::components(name);
    }
    b.codes = upload(h_codes, "high_order_codes");
    b.columns = upload(h_columns, "high_order_columns");
    b.values = Kokkos::View<rtype *, Kokkos::SharedHostPinnedSpace>("high_order_values", b.n_nodes * n_columns);
    v.values = [values = b.values, n = b.n_nodes, h_columns, names = v.requested](const std::string & name) {
        const size_t f = static_cast<size_t>(std::find(names.begin(), names.end(), name) - names.begin());
        return static_cast<const rtype *>(values.data() + uint64_t(h_columns.at(f)) * n);
    };
}

void HighOrderOutput::update(FaceReconstruction & reconstruction, Kokkos::View<rtype *[N_CONSERVATIVE]> W_cells,
                             const Euler & physics, const Distribution * dist, const bool nccl) {
    const Kokkos::View<rtype *[N_DIM]> centroids = mesh->cell_coords;
    const Euler phys = physics;
    if (built) {
        const Built & b = *built;
        const Kokkos::View<rtype *[N_DIM]> geom = b.geometry;
        const Kokkos::View<uint8_t *> code = b.codes;
        const Kokkos::View<uint32_t *> column = b.columns;
        const Kokkos::View<rtype *, Kokkos::SharedHostPinnedSpace> out = b.values;
        const uint64_t n = b.n_nodes;
        const uint32_t n_fields = static_cast<uint32_t>(b.codes.extent(0));
        for (const Group & g : b.groups) {
            const uint32_t m = g.m;
            const Kokkos::View<rtype *[N_DIM]> offsets = g.offsets;
            const Kokkos::View<rtype *[N_CONSERVATIVE]> W = g.W;
            const Kokkos::View<uint32_t *> geometry_first = g.geometry;
            const Kokkos::View<uint64_t *> first_node = g.first_node;
            const Kokkos::View<rtype **> basis = g.basis;
            const uint32_t n_basis = g.n_basis;
            const bool exact = g.exact;
            const uint32_t n_cells = g.n_cells;
            for (uint32_t a = 0; a < n_cells; a += g.chunk) {
                const Kokkos::View<uint32_t *> cells = Kokkos::subview(g.cells, std::make_pair(a, a + g.chunk));
                gated::parallel_for("high_order_nodes", g.chunk * m, KOKKOS_LAMBDA(const uint32_t p) {
                    const uint32_t j = p / m, l = p % m;
                    const uint32_t c = cells(j), first = geometry_first(a + j);
                    FOR_I_DIM {
                        rtype x = 0.0_r;
                        if (exact) {
                            x = geom(first + l, i);
                        } else {
                            for (uint32_t k = 0; k < n_basis; k++) x += basis(l, k) * geom(first + k, i);
                        }
                        offsets(p, i) = x - centroids(c, i);
                    }
                    FOR_I_CONSERVATIVE W(p, i) = W_cells(c, i);
                });
                reconstruction.point_values(W_cells, cells, offsets, W, true, false);
                gated::parallel_for("high_order_fields", g.chunk * m, KOKKOS_LAMBDA(const uint32_t p) {
                    const uint32_t j = p / m;
                    if (a + j >= n_cells) return;
                    const uint64_t node = first_node(a + j) + p % m;
                    rtype Wn[N_CONSERVATIVE], cons[N_CONSERVATIVE], prim[N_PRIMITIVE];
                    FOR_I_CONSERVATIVE Wn[i] = W(p, i);
                    const rtype rho = Wn[0], pressure = Wn[N_DIM + 1];
                    phys.compute_conservatives_from_W(cons, Wn);
                    phys.compute_primitives_from_conservatives(prim, cons);
                    for (uint32_t f = 0; f < n_fields; f++) {
                        const uint64_t at = uint64_t(column(f)) * n;
                        const uint8_t k = code(f);
                        if (k == RHOU || k == U) {
                            for (uint32_t d = 0; d < 3; d++) {
                                const rtype u = d < N_DIM ? Wn[1 + d] : 0.0_r;
                                out(at + node * 3 + d) = k == RHOU ? rho * u : u;
                            }
                            continue;
                        }
                        rtype v = 0.0_r;
                        switch (k) {
                            case RHO: v = rho; break;
                            case RHOU_X: case RHOU_Y: case RHOU_Z: v = rho * Wn[1 + k - RHOU_X]; break;
                            case U_X: case U_Y: case U_Z: v = Wn[1 + k - U_X]; break;
                            case P: v = pressure; break;
                            case RHOE: v = cons[N_DIM + 1]; break;
                            case T: v = phys.get_temperature_from_density_pressure(rho, pressure); break;
                            case H: v = prim[N_DIM + 2]; break;
                            case MACH:
                                v = Kokkos::sqrt(dot<N_DIM>(Wn + 1, Wn + 1)) /
                                    phys.get_sound_speed_from_pressure_density(pressure, rho);
                                break;
                            default: break;
                        }
                        out(at + node) = v;
                    }
                });
            }
        }
    }
    if (welded) {
        if (welded->owners) fetch_ids(dist, nccl);
        average(dist, nccl);
    }
}
