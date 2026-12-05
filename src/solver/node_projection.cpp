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
#include <numeric>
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

NodeProjection::NodeProjection(const Mesh & mesh) : n_owned(mesh.n_owned()), n_cells(mesh.n_cells) {
    for (uint32_t c = 0; c < n_cells; c++) width = std::max(width, mesh.h_n_nodes_of_cell(c));
    // The halo exchange sends whole rows, so every rank lays them out alike
    if (comm::size() > 1) width = comm::allreduce(width, comm::Op::MAX);
    std::vector<uint32_t> h_offsets = {0};
    for (uint32_t c = 0; c < n_owned; c++) {
        for (uint32_t k = 0; k < mesh.h_n_nodes_of_cell(c); k++) {
            h_sample_cells.push_back(c);
            h_sample_nodes.push_back(mesh.h_node_of_cell(c, k));
        }
        h_offsets.push_back(static_cast<uint32_t>(h_sample_cells.size()));
    }
    std::vector<std::vector<std::pair<uint64_t, uint32_t>>> sharing(mesh.n_nodes);
    for (uint32_t c = 0; c < n_cells; c++) {
        for (uint32_t k = 0; k < mesh.h_n_nodes_of_cell(c); k++) {
            sharing[mesh.h_node_of_cell(c, k)].emplace_back(mesh.h_global_cell(c), c * width + k);
        }
    }
    std::vector<uint32_t> h_node_offsets = {0}, h_slots;
    for (auto & s : sharing) {
        std::sort(s.begin(), s.end());
        for (const auto & [global, slot] : s) h_slots.push_back(slot);
        h_node_offsets.push_back(static_cast<uint32_t>(h_slots.size()));
    }
    const auto to_device = [](const std::vector<uint32_t> & v, const char * label) {
        Kokkos::View<uint32_t *> d(label, v.size());
        Kokkos::deep_copy(d, Kokkos::View<const uint32_t *, Kokkos::HostSpace>(v.data(), v.size()));
        return d;
    };
    sample_cell = to_device(h_sample_cells, "node_projection_sample_cell");
    cell_offsets = to_device(h_offsets, "node_projection_cell_offsets");
    node_offsets = to_device(h_node_offsets, "node_projection_node_offsets");
    slots = to_device(h_slots, "node_projection_slots");
}

void NodeProjection::begin(const uint32_t columns) const {
    n_columns = columns;
    buffer = State("node_projection", n_cells, width * columns);
}

void NodeProjection::pack(const Kokkos::View<const rtype **, Kokkos::LayoutRight> & values, const uint32_t first) const {
    const SpeciesView packed = buffer.species;
    const auto cell = sample_cell;
    const auto offsets = cell_offsets;
    const uint32_t w = width, m = n_columns;
    gated::parallel_for("node_projection_pack", static_cast<uint32_t>(values.extent(0)), KOKKOS_LAMBDA(const uint32_t r) {
        const uint32_t s = first + r, c = cell(s), k = s - offsets(c);
        for (uint32_t j = 0; j < m; j++) packed(c, j * w + k) = values(r, j);
    });
}

void NodeProjection::average(const Distribution * dist, const bool nccl,
                             const Kokkos::View<double **, Kokkos::LayoutRight> & node_values) const {
    if (dist && n_cells > n_owned) {
        HaloExchange halo(*dist, nccl);
        halo.exchange(buffer);
    }
    const SpeciesView packed = buffer.species;
    const auto first = node_offsets;
    const auto slot = slots;
    const uint32_t w = width, m = n_columns;
    gated::parallel_for("node_projection_average", static_cast<uint32_t>(node_values.extent(0)),
                        KOKKOS_LAMBDA(const uint32_t n) {
        const uint32_t count = first(n + 1) - first(n);
        for (uint32_t j = 0; j < m; j++) {
            double sum = 0.0;
            for (uint32_t i = first(n); i < first(n + 1); i++) {
                sum += static_cast<double>(packed(slot(i) / w, j * w + slot(i) % w));
            }
            node_values(n, j) = count > 0 ? sum / static_cast<double>(count) : 0.0;
        }
    });
    buffer = State();
}

namespace node_projection {

namespace {

using Vec = std::array<double, 3>;

/** @brief A point of a cell's simplices: a node, a face's node average, or the cell's. */
struct Point {
    Vec x{};
    double level = 0.0;
    const double * values = nullptr;  // m, of a node; else into averaged
    int kind = 0;                     // 0 the cell's average, 1 a face's, 2 a node
    uint64_t id = 0;                  // a node's global id
};

bool before(const Point & a, const Point & b) { return a.kind != b.kind ? a.kind < b.kind : a.id < b.id; }

Vec sub(const Vec & a, const Vec & b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
double dot(const Vec & a, const Vec & b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
[[maybe_unused]] Vec cross(const Vec & a, const Vec & b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}

class Cutter {
    public:
        Cutter(const Mesh & mesh_in, const std::vector<double> & levels_in, const std::vector<double> & values_in,
               const uint32_t m_in)
            : mesh(mesh_in), levels(levels_in), values(values_in), m(m_in) {
            out.elements.dimension = N_DIM - 1;
            out.elements.exact = false;
        }

        Cut run() {
            for (uint32_t c = 0; c < mesh.n_owned(); c++) {
                const uint32_t n = mesh.h_n_nodes_of_cell(c);
                bool positive = false, negative = false;
                for (uint32_t k = 0; k < n; k++) {
                    (levels[mesh.h_node_of_cell(c, k)] >= 0.0 ? positive : negative) = true;
                }
                if (positive && negative) cut_cell(c);
            }
            return std::move(out);
        }

    private:
        const Mesh & mesh;
        const std::vector<double> & levels;
        const std::vector<double> & values;
        const uint32_t m;
        Cut out;
        std::deque<std::vector<double>> averaged;  // values of the averages of the current cell

        Point node(const uint32_t i) const {
            Point p;
            for (size_t d = 0; d < N_DIM; d++) p.x[d] = static_cast<double>(mesh.h_node_coords(i, d));
            p.level = levels[i];
            p.values = values.data() + size_t(i) * m;
            p.kind = 2;
            p.id = mesh.h_global_node_id.empty() ? i : mesh.h_global_node_id[i];
            return p;
        }

        /** @brief The average of nodes, summed in the order of their global ids. */
        Point average(std::vector<Point> nodes, const int kind) {
            std::sort(nodes.begin(), nodes.end(), before);
            Point a;
            a.kind = kind;
            std::vector<double> & v = averaged.emplace_back(m, 0.0);
            for (const Point & p : nodes) {
                for (size_t d = 0; d < 3; d++) a.x[d] += p.x[d];
                a.level += p.level;
                for (uint32_t j = 0; j < m; j++) v[j] += p.values[j];
            }
            const double count = static_cast<double>(nodes.size());
            for (size_t d = 0; d < 3; d++) a.x[d] /= count;
            a.level /= count;
            for (uint32_t j = 0; j < m; j++) v[j] /= count;
            return a;
        }

        void cut_cell(const uint32_t c) {
            const uint32_t n = mesh.h_n_nodes_of_cell(c);
            std::vector<Point> nodes;
            for (uint32_t k = 0; k < n; k++) nodes.push_back(node(mesh.h_node_of_cell(c, k)));
            averaged.clear();
            Point o = average(nodes, 0);
            o.values = averaged.back().data();
            if constexpr (N_DIM == 2) {
                for (uint32_t k = 0; k < n; k++) simplex(c, {o, nodes[k], nodes[(k + 1) % n]});
            } else {
                for (const auto & face : cell_local_faces(n)) {
                    if (face.size() == 3) {
                        simplex(c, {o, nodes[face[0]], nodes[face[1]], nodes[face[2]]});
                        continue;
                    }
                    std::vector<Point> corners;
                    for (const uint8_t k : face) corners.push_back(nodes[k]);
                    Point f = average(corners, 1);
                    f.values = averaged.back().data();
                    for (size_t k = 0; k < corners.size(); k++) {
                        simplex(c, {o, f, corners[k], corners[(k + 1) % corners.size()]});
                    }
                }
            }
        }

        /** @brief Where the edge between a and b crosses zero, from its end first in the order of before(). */
        size_t crossing(const Point & p, const Point & q) {
            const Point & a = before(p, q) ? p : q;
            const Point & b = before(p, q) ? q : p;
            const double t = a.level / (a.level - b.level);
            Vec x{};
            for (size_t d = 0; d < 3; d++) x[d] = a.x[d] + t * (b.x[d] - a.x[d]);
            out.elements.vertices.push_back(x);
            for (uint32_t j = 0; j < m; j++) out.vertex_values.push_back(a.values[j] + t * (b.values[j] - a.values[j]));
            return out.elements.vertices.size() - 1;
        }

        /** @brief An element of the crossings v, facing toward increasing level: away from x_off if side < 0. */
        void element(const uint32_t c, std::vector<size_t> v, const Vec & x_off, const double side) {
            const Vec a = out.elements.vertices[v[0]];
            const Vec t = sub(out.elements.vertices[v[1]], a);
            Vec n{};
            if constexpr (N_DIM == 2) {
                n = {t[1], -t[0], 0.0};
            } else {
                n = cross(t, sub(out.elements.vertices[v[2]], a));
            }
            if (dot(n, n) == 0.0) {
                out.elements.vertices.resize(out.elements.vertices.size() - v.size());
                out.vertex_values.resize(out.elements.vertices.size() * m);
                return;
            }
            if (side * dot(n, sub(x_off, a)) < 0.0) {
                std::swap(v[0], v[1]);
                for (double & x : n) x = -x;
            }
            // Each element's vertices are the last ones, in order
            std::vector<Vec> xs;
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
            // The point farthest from the zero set (strictly off it) orients the elements
            size_t far = 0;
            for (size_t i = 1; i < s.size(); i++) {
                if (std::abs(s[i].level) > std::abs(s[far].level)) far = i;
            }
            const Vec & x_off = s[far].x;
            const double side = s[far].level > 0.0 ? 1.0 : -1.0;
            if (up.size() == 2 && down.size() == 2) {
                const size_t a = up[0], b = up[1], p = down[0], q = down[1];
                const size_t ap = crossing(s[a], s[p]), aq = crossing(s[a], s[q]), bq = crossing(s[b], s[q]);
                element(c, {ap, aq, bq}, x_off, side);
                const size_t ap2 = crossing(s[a], s[p]), bq2 = crossing(s[b], s[q]), bp = crossing(s[b], s[p]);
                element(c, {ap2, bq2, bp}, x_off, side);
                return;
            }
            const bool lone_up = up.size() == 1;
            const size_t i = lone_up ? up[0] : down[0];
            const std::vector<size_t> & others = lone_up ? down : up;
            std::vector<size_t> v;
            for (const size_t j : others) v.push_back(crossing(s[i], s[j]));
            element(c, v, x_off, side);
        }
};

} // namespace

Cut cut(const Mesh & mesh, const std::vector<double> & levels, const std::vector<double> & values, const uint32_t m) {
    return Cutter(mesh, levels, values, m).run();
}

} // namespace node_projection
