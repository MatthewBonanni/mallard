/**
 * @file region_mesh.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Surfaces, curves and points of regions on a mesh.
 * @version 0.1
 * @date 2026-10-30
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include "region_mesh.h"

#include <algorithm>
#include <numeric>
#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <span>

#include "comm.h"
#include "region_cut.h"
#include "mesh.h"
#include "region_surface.h"
#include "statistics.h"

namespace region {

namespace {

using Vec = std::array<double, 3>;
constexpr double PI = 3.14159265358979323846;

Vec add(const Vec & a, const Vec & b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
Vec sub(const Vec & a, const Vec & b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
Vec mul(const double s, const Vec & a) { return {s * a[0], s * a[1], s * a[2]}; }
double dot(const Vec & a, const Vec & b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
Vec cross(const Vec & a, const Vec & b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
double norm(const Vec & a) { return std::sqrt(dot(a, a)); }
Vec unit(const Vec & a) {
    const double n = norm(a);
    return n > 0.0 ? mul(1.0 / n, a) : Vec{0.0, 0.0, 0.0};
}
Vec lerp(const Vec & a, const Vec & b, const double t) { return add(a, mul(t, sub(b, a))); }

/** @brief A vertex of a cut: its position and the values of the level functions there. */
struct Vertex {
    Vec x;
    std::vector<double> phi;
};

Vertex lerp(const Vertex & a, const Vertex & b, const double t) {
    Vertex v{lerp(a.x, b.x, t), a.phi};
    for (size_t k = 0; k < v.phi.size(); k++) v.phi[k] = a.phi[k] + t * (b.phi[k] - a.phi[k]);
    return v;
}

/** @brief Where s changes sign along pq (s(p) = a, s(q) = b of opposite signs): regula falsi from the linear guess. */
Vertex crossing(const Vertex & p, const Vertex & q, const double a, const double b,
                const std::function<double(const Vertex &)> & s) {
    double t0 = 0.0, t1 = 1.0, f0 = a, f1 = b, t = a / (a - b);
    const double small = 1e-13 * (std::abs(a) + std::abs(b));
    for (int side = 0, it = 0; it < 60 && t1 - t0 > 1e-15; it++) {
        t = (t0 * f1 - t1 * f0) / (f1 - f0);
        const double f = s(lerp(p, q, t));
        if (std::abs(f) <= small) break;
        // Illinois: halve the end that stays, so that both ends move
        if ((f < 0.0) == (f0 < 0.0)) {
            t0 = t;
            f0 = f;
            if (side < 0) f1 *= 0.5;
            side = -1;
        } else {
            t1 = t;
            f1 = f;
            if (side > 0) f0 *= 0.5;
            side = 1;
        }
    }
    return lerp(p, q, t);
}

/** @brief The part of a polygon (or segment, or point) where s is negative, its edges cut where s changes sign. */
std::vector<Vertex> clip(const std::vector<Vertex> & poly, const std::function<double(const Vertex &)> & s) {
    if (poly.size() <= 2) {
        std::vector<Vertex> out;
        if (poly.size() == 1) {
            if (s(poly[0]) < 0.0) out = poly;
            return out;
        }
        const double a = s(poly[0]), b = s(poly[1]);
        if (a >= 0.0 && b >= 0.0) return out;
        if (a < 0.0 && b < 0.0) return poly;
        const Vertex m = crossing(poly[0], poly[1], a, b, s);
        return a < 0.0 ? std::vector<Vertex>{poly[0], m} : std::vector<Vertex>{m, poly[1]};
    }
    std::vector<Vertex> out;
    for (size_t i = 0; i < poly.size(); i++) {
        const Vertex & p = poly[i];
        const Vertex & q = poly[(i + 1) % poly.size()];
        const double a = s(p), b = s(q);
        if (a < 0.0) out.push_back(p);
        if ((a < 0.0) != (b < 0.0)) out.push_back(crossing(p, q, a, b, s));
    }
    return out;
}

/** @brief The zero set of level k on a simplex (2D triangle, 3D tetrahedron): a segment or a polygon. */
std::vector<Vertex> cut(const std::vector<Vertex> & simplex, const size_t k) {
    std::vector<Vertex> out;
    for (size_t i = 0; i < simplex.size(); i++) {
        for (size_t j = i + 1; j < simplex.size(); j++) {
            const double a = simplex[i].phi[k], b = simplex[j].phi[k];
            if ((a < 0.0) != (b < 0.0)) out.push_back(lerp(simplex[i], simplex[j], a / (a - b)));
        }
    }
    return out;
}

/** @brief The zero set of level k on a polygon (or segment): a segment (or point). */
std::vector<Vertex> cut_polygon(const std::vector<Vertex> & poly, const size_t k) {
    std::vector<Vertex> out;
    const size_t n = poly.size() == 2 ? 1 : poly.size();
    for (size_t i = 0; i < n; i++) {
        const Vertex & p = poly[i];
        const Vertex & q = poly[(i + 1) % poly.size()];
        const double a = p.phi[k], b = q.phi[k];
        if ((a < 0.0) != (b < 0.0)) out.push_back(lerp(p, q, a / (a - b)));
    }
    return out;
}

/** @brief Gradient of the linear function with values phi at the simplex's vertices. */
Vec gradient(const std::vector<Vertex> & s, const size_t k) {
    if constexpr (N_DIM == 2) {
        const Vec e1 = sub(s[1].x, s[0].x), e2 = sub(s[2].x, s[0].x);
        const double det = e1[0] * e2[1] - e1[1] * e2[0];
        const double d1 = s[1].phi[k] - s[0].phi[k], d2 = s[2].phi[k] - s[0].phi[k];
        return {(d1 * e2[1] - d2 * e1[1]) / det, (d2 * e1[0] - d1 * e2[0]) / det, 0.0};
    } else {
        const Vec e1 = sub(s[1].x, s[0].x), e2 = sub(s[2].x, s[0].x), e3 = sub(s[3].x, s[0].x);
        const double det = dot(e1, cross(e2, e3));
        const double d1 = s[1].phi[k] - s[0].phi[k], d2 = s[2].phi[k] - s[0].phi[k], d3 = s[3].phi[k] - s[0].phi[k];
        return mul(1.0 / det, add(add(mul(d1, cross(e2, e3)), mul(d2, cross(e3, e1))), mul(d3, cross(e1, e2))));
    }
}

/** @brief A polygon's vertices ordered counterclockwise about n. */
void order_about(std::vector<Vertex> & poly, const Vec & n) {
    if (poly.size() < 3) return;
    std::vector<cut::Vec> x(poly.size());
    for (size_t i = 0; i < poly.size(); i++) x[i] = {{poly[i].x[0], poly[i].x[1], poly[i].x[2]}};
    std::vector<uint32_t> order(poly.size());
    std::iota(order.begin(), order.end(), 0u);
    const uint32_t count = static_cast<uint32_t>(poly.size());
    cut::insertion_sort(order.data(), count, cut::AngleAbout(x.data(), count, {{n[0], n[1], n[2]}}));
    std::vector<Vertex> sorted;
    for (const uint32_t i : order) sorted.push_back(poly[i]);
    poly = std::move(sorted);
}

/** @brief Area and centroid of a planar polygon, or length and midpoint of a segment; 1 and the point itself. */
std::pair<double, Vec> measure_of(const std::vector<Vec> & v) {
    if (v.size() == 1) return {1.0, v[0]};
    if (v.size() == 2) return {norm(sub(v[1], v[0])), mul(0.5, add(v[0], v[1]))};
    Vec area = {0.0, 0.0, 0.0}, c = {0.0, 0.0, 0.0};
    double total = 0.0;
    for (size_t i = 1; i + 1 < v.size(); i++) {
        const Vec a = cross(sub(v[i], v[0]), sub(v[i + 1], v[0]));
        area = add(area, a);
        const double w = norm(a);
        total += w;
        c = add(c, mul(w / 3.0, add(add(v[0], v[i]), v[i + 1])));
    }
    return {0.5 * norm(area), total > 0.0 ? mul(1.0 / total, c) : v[0]};
}

/** @brief Inverse of a 3 x 3 matrix (rows). */
std::array<double, 9> inverse(const double * m) {
    const double det = m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) +
                       m[2] * (m[3] * m[7] - m[4] * m[6]);
    return {(m[4] * m[8] - m[5] * m[7]) / det, (m[2] * m[7] - m[1] * m[8]) / det, (m[1] * m[5] - m[2] * m[4]) / det,
            (m[5] * m[6] - m[3] * m[8]) / det, (m[0] * m[8] - m[2] * m[6]) / det, (m[2] * m[3] - m[0] * m[5]) / det,
            (m[3] * m[7] - m[4] * m[6]) / det, (m[1] * m[6] - m[0] * m[7]) / det, (m[0] * m[4] - m[1] * m[3]) / det};
}

/** @brief A primitive's local coordinates and the world: x = M^-1 (q - d). */
struct Local {
    std::array<double, 9> inv;
    Vec d;
    explicit Local(const Node & n) : inv(inverse(n.m)), d{n.d[0], n.d[1], n.d[2]} {}
    Vec vector(const Vec & q) const {
        return {inv[0] * q[0] + inv[1] * q[1] + inv[2] * q[2], inv[3] * q[0] + inv[4] * q[1] + inv[5] * q[2],
                inv[6] * q[0] + inv[7] * q[1] + inv[8] * q[2]};
    }
    Vec point(const Vec & q) const { return vector(sub(q, d)); }
};

/** @brief Whether a node's frame keeps the z = 0 plane and the z axis (2D runs: its slice is its own z = 0 section). */
bool planar(const Node & n) {
    return n.m[2] == 0.0 && n.m[5] == 0.0 && n.m[6] == 0.0 && n.m[7] == 0.0 && n.m[8] > 0.0 && n.d[2] == 0.0;
}

/**
 * @brief A surface patch (or curve, with v unused) of a primitive in its local
 *        coordinates over [u0, u1] x [v0, v1], split into nu x nv patches:
 *        position and derivatives, oriented so that q_u x q_v (2D curves:
 *        the right of q_u) faces out.
 */
struct Patch {
    std::function<void(double, double, Vec &, Vec &, Vec &)> at;
    double u0, u1, v0 = 0.0, v1 = 0.0;
    bool cap = false;  // an end of a cylinder or cone
};

const double GAUSS_X[3] = {-0.7745966692414834, 0.0, 0.7745966692414834};
const double GAUSS_W[3] = {5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0};

/** @brief A quadrature point: its position, weight (its share of the measure) and unit normal (tangent of 3D curves). */
struct Quadrature {
    Vec x;
    double w = 0.0;
    Vec n = {0.0, 0.0, 0.0};
};

/**
 * @brief The quadrature of a primitive's patch clipped to where the clipping
 *        functions are negative. Along lines of one parameter at the Gauss
 *        points of the other, the kept intervals end at the functions' roots,
 *        found to round-off, so the quadrature converges at the Gauss rule's
 *        order where the clipping boundary is a graph over the other
 *        parameter; patches where it is not, or that several functions cross,
 *        are subdivided.
 */
struct Clipper {
    using Clip = std::function<double(const Vec &)>;
    const Local & map;
    const Patch & patch;
    const std::vector<Clip> & clips;
    bool bounded;
    bool curve;
    static constexpr int MAX_DEPTH = 6;  // subdivisions of patches a clip crosses

    Vec world(const double u, const double v) const {
        Vec q, qu, qv;
        patch.at(u, v, q, qu, qv);
        return map.point(q);
    }

    /** @brief The point at (u, v), weighing w_param in the parameters. */
    Quadrature point(const double u, const double v, const double w_param) const {
        Vec q, qu, qv;
        patch.at(u, v, q, qu, qv);
        const Vec xu = map.vector(qu), xv = map.vector(qv);
        Quadrature out;
        out.x = map.point(q);
        if (curve) {
            const Vec t = unit(xu);
            out.w = w_param * norm(xu);
            out.n = N_DIM == 2 ? Vec{t[1], -t[0], 0.0} : t;
        } else {
            const Vec n = cross(xu, xv);
            out.w = w_param * norm(n);
            out.n = unit(n);
        }
        return out;
    }

    /** @brief The ends a, b and the roots of the active clips on the line t in [a, b] through f(t), sorted. */
    std::vector<double> roots(const double a, const double b, const std::function<Vec(double)> & f,
                              const std::vector<size_t> & active) const {
        std::vector<double> cuts = {a, b};
        constexpr int N = 8;
        for (const size_t k : active) {
            double t0 = a, g0 = clips[k](f(a));
            for (int i = 1; i <= N; i++) {
                const double t1 = a + (b - a) * i / N, g1 = clips[k](f(t1));
                if ((g0 < 0.0) != (g1 < 0.0)) {
                    double lo = t0, hi = t1, glo = g0;
                    for (int it = 0; it < 64 && hi - lo > 1e-15 * (b - a); it++) {
                        const double mid = 0.5 * (lo + hi), gm = clips[k](f(mid));
                        if ((gm < 0.0) == (glo < 0.0)) {
                            lo = mid;
                            glo = gm;
                        } else {
                            hi = mid;
                        }
                    }
                    cuts.push_back(0.5 * (lo + hi));
                }
                t0 = t1;
                g0 = g1;
            }
        }
        std::sort(cuts.begin(), cuts.end());
        return cuts;
    }

    /** @brief The kept intervals of the line t in [a, b] through f(t): between the roots of the active clips. */
    std::vector<std::pair<double, double>> kept(const double a, const double b, const std::function<Vec(double)> & f,
                                                const std::vector<size_t> & active) const {
        const std::vector<double> cuts = roots(a, b, f, active);
        std::vector<std::pair<double, double>> out;
        for (size_t i = 0; i + 1 < cuts.size(); i++) {
            if (!(cuts[i + 1] > cuts[i])) continue;
            const Vec mid = f(0.5 * (cuts[i] + cuts[i + 1]));
            bool in = true;
            for (const size_t k : active) in = in && clips[k](mid) < 0.0;
            if (in) out.emplace_back(cuts[i], cuts[i + 1]);
        }
        return out;
    }

    /** @brief Whether clip k is monotone along v (or u) on the patch: its boundary a graph over the other parameter. */
    bool graph(const size_t k, const double u0, const double u1, const double v0, const double v1, const bool along_v) const {
        int sign = 0;
        constexpr int LINES = 4, SAMPLES = 8;
        for (int i = 0; i <= LINES; i++) {
            double prev = 0.0;
            for (int j = 0; j <= SAMPLES; j++) {
                const double a = along_v ? u0 + (u1 - u0) * i / LINES : u0 + (u1 - u0) * j / SAMPLES;
                const double b = along_v ? v0 + (v1 - v0) * j / SAMPLES : v0 + (v1 - v0) * i / LINES;
                const double g = clips[k](world(a, b));
                if (j > 0) {
                    const int s = g > prev ? 1 : g < prev ? -1 : 0;
                    if (s == 0 || (sign != 0 && s != sign)) return false;
                    sign = s;
                }
                prev = g;
            }
        }
        return true;
    }

    void run(const double u0, const double u1, const double v0, const double v1, const int depth,
             std::vector<Quadrature> & out) const {
        // The clips that may cross the patch (bounded distances: those nearer than its extent)
        const Vec c = world(0.5 * (u0 + u1), 0.5 * (v0 + v1));
        double radius = 0.0;
        for (int i = 0; i <= 2; i++) {
            for (int j = 0; j <= (curve ? 0 : 2); j++) {
                radius = std::max(radius, norm(sub(world(u0 + (u1 - u0) * i / 2.0, v0 + (v1 - v0) * j / 2.0), c)));
            }
        }
        std::vector<size_t> active;
        for (size_t k = 0; k < clips.size(); k++) {
            const double g = clips[k](c);
            if (bounded && std::abs(g) > 1.5 * radius) {
                if (g > 0.0) return;
                continue;
            }
            active.push_back(k);
        }
        if (curve) {
            for (const auto & [a, b] : kept(u0, u1, [&](double t) { return world(t, 0.0); }, active)) {
                for (int g = 0; g < 3; g++) out.push_back(point(a + 0.5 * (1.0 + GAUSS_X[g]) * (b - a), 0.0, GAUSS_W[g] * 0.5 * (b - a)));
            }
            return;
        }
        // Lines along the direction in which every active clip is monotone, the steeper one first (the
        // clip boundary then a graph of bounded slope over the other parameter)
        int along = -1;
        int first_dir = 1;
        if (!active.empty()) {
            const double gu = std::abs(clips[active[0]](world(u1, 0.5 * (v0 + v1))) - clips[active[0]](world(u0, 0.5 * (v0 + v1))));
            const double gv = std::abs(clips[active[0]](world(0.5 * (u0 + u1), v1)) - clips[active[0]](world(0.5 * (u0 + u1), v0)));
            first_dir = gv >= gu ? 1 : 0;
        }
        for (const int dir : {first_dir, 1 - first_dir}) {
            bool all = true;
            for (const size_t k : active) all = all && graph(k, u0, u1, v0, v1, dir == 1);
            if (all) {
                along = dir;
                break;
            }
        }
        if ((along < 0 || active.size() > 1) && depth < MAX_DEPTH) {
            const double um = 0.5 * (u0 + u1), vm = 0.5 * (v0 + v1);
            run(u0, um, v0, vm, depth + 1, out);
            run(um, u1, v0, vm, depth + 1, out);
            run(u0, um, vm, v1, depth + 1, out);
            run(um, u1, vm, v1, depth + 1, out);
            return;
        }
        const bool along_v = along != 0;
        const double a0 = along_v ? u0 : v0, a1 = along_v ? u1 : v1, b0 = along_v ? v0 : u0, b1 = along_v ? v1 : u1;
        auto at = [&](const double s, const double t) { return along_v ? world(s, t) : world(t, s); };
        // The kept length is smooth in s between where the clips cross the lines' ends: Gauss points on each piece
        std::vector<double> pieces = roots(a0, a1, [&](double s) { return at(s, b0); }, active);
        const std::vector<double> other = roots(a0, a1, [&](double s) { return at(s, b1); }, active);
        pieces.insert(pieces.end(), other.begin(), other.end());
        std::sort(pieces.begin(), pieces.end());
        for (size_t p = 0; p + 1 < pieces.size(); p++) {
            const double s0 = pieces[p], s1 = pieces[p + 1];
            if (!(s1 > s0)) continue;
            for (int i = 0; i < 3; i++) {
                const double s = s0 + 0.5 * (1.0 + GAUSS_X[i]) * (s1 - s0), ws = GAUSS_W[i] * 0.5 * (s1 - s0);
                for (const auto & [a, b] : kept(b0, b1, [&](double t) { return at(s, t); }, active)) {
                    for (int j = 0; j < 3; j++) {
                        const double t = a + 0.5 * (1.0 + GAUSS_X[j]) * (b - a), w = ws * GAUSS_W[j] * 0.5 * (b - a);
                        out.push_back(along_v ? point(s, t, w) : point(t, s, w));
                    }
                }
            }
        }
    }

    void patch_quadrature(const double u0, const double u1, const double v0, const double v1, std::vector<Quadrature> & out) const {
        run(u0, u1, v0, v1, 0, out);
    }
};

/** @brief A bound of the distance from cell c's centroid to its points (curved cells: to their bounding box). */
double cell_radius(const Mesh & mesh, const uint32_t c) {
    Vec x0 = {0.0, 0.0, 0.0};
    for (size_t d = 0; d < N_DIM; d++) x0[d] = double(mesh.h_cell_coords(c, d));
    double radius = 0.0;
    for (uint32_t k = 0; k < mesh.h_n_nodes_of_cell(c); k++) {
        Vec x = {0.0, 0.0, 0.0};
        for (size_t d = 0; d < N_DIM; d++) x[d] = double(mesh.h_node_coords(mesh.h_node_of_cell(c, k), d));
        radius = std::max(radius, norm(sub(x, x0)));
    }
    if (mesh.curved_geometry && mesh.curved_geometry->cell_is_curved(c)) {
        curved::Vec3 lo, hi;
        mesh.curved_geometry->bounds(c, lo, hi);
        for (size_t d = 0; d < N_DIM; d++) radius = std::max(radius, std::max(std::abs(lo[d] - x0[d]), std::abs(hi[d] - x0[d])) * std::sqrt(double(N_DIM)));
    }
    return radius;
}

bool is_condition(const Region & region, const uint32_t i) { return region.filled()[i].kind == Filled::Kind::CONDITION; }

bool has_condition(const Region & region, const uint32_t i) {
    const Filled & f = region.filled()[i];
    return f.kind == Filled::Kind::CONDITION ||
           std::any_of(f.parts.begin(), f.parts.end(), [&](const uint32_t k) { return has_condition(region, k); });
}

/** @brief Whether a condition bounds or clips a piece. */
bool conditional(const Region & region, const Piece & p) {
    for (const auto * list : {&p.carriers, &p.inside, &p.outside}) {
        for (const uint32_t i : *list) {
            if (has_condition(region, i)) return true;
        }
    }
    return false;
}

/** @brief Whether a piece is cut from its carriers' conditions' levels. */
bool cut_from_conditions(const Region & region, const Piece & p) {
    return p.zones.empty() && p.cells < 0 &&
           std::any_of(p.carriers.begin(), p.carriers.end(), [&](const uint32_t i) { return is_condition(region, i); });
}

const Mesh & no_mesh() {
    static const Mesh mesh;
    return mesh;
}

/** @brief The fractions of clipping region i of whole cells, and of those it is made of, into cells. Collective. */
void need_cells(const Mesh & mesh, const Region & region, const uint32_t i, std::vector<std::vector<double>> & cells) {
    const Filled & f = region.filled()[i];
    if (f.kind == Filled::Kind::SHAPES || !cells[i].empty()) return;
    if (f.cells) {
        cells[i] = cell_fractions(mesh, region, i);
    } else {
        for (const uint32_t part : f.parts) need_cells(mesh, region, part, cells);
    }
}

class Builder {
    public:
        Builder(const Mesh & mesh, const Region & region, const Extraction::Constants & constants,
                const Levels * levels = nullptr) :
            m_mesh(mesh), m_region(region), m_levels(levels), m_views(constants.views), m_cells(constants.cells),
            m_lo(constants.lo), m_hi(constants.hi), m_h(constants.h) {}

        Elements build() {
            m_out.dimension = m_region.dimension();
            for (const Piece & p : m_region.pieces()) {
                if (!p.zones.empty() || p.cells >= 0) {
                    faces(p);
                } else if (conditional(p)) {
                    m_out.exact = false;
                    extract(p);
                } else if (!exact_piece(p) && !on_sheet(p)) {
                    m_out.exact = m_out.exact && affine(p);
                    extract(p);
                }
            }
            return m_out;
        }

    private:
        const Mesh & m_mesh;
        const Region & m_region;
        const Levels * m_levels = nullptr;
        const std::vector<RegionView<Kokkos::HostSpace>> & m_views;
        const std::vector<std::vector<double>> & m_cells;
        const Vec & m_lo;
        const Vec & m_hi;
        const double m_h;
        Elements m_out;
        std::vector<std::array<std::array<double, 3>, 4>> m_tets;  // a cell's, reused

        bool is_condition(const uint32_t i) const { return region::is_condition(m_region, i); }
        bool conditional(const Piece & p) const { return region::conditional(m_region, p); }

        /** @brief The linear level of condition i of the filled regions at x in local cell c. */
        double condition_level(const uint32_t i, const Vec & x, const int32_t c) const {
            if (c < 0) throw std::logic_error("region::elements: a condition is evaluated in its cell.");
            const uint32_t k = m_region.filled()[i].first, cell = static_cast<uint32_t>(c);
            const size_t row = level_row(cell);
            double g = m_levels->values(row, k, 0);
            for (size_t d = 0; d < N_DIM; d++) g += m_levels->values(row, k, 1 + d) * (x[d] - double(m_mesh.h_cell_coords(cell, d)));
            return g;
        }

        size_t level_row(const uint32_t c) const {
            const auto it = std::lower_bound(m_levels->cells.begin(), m_levels->cells.end(), c);
            if (it == m_levels->cells.end() || *it != c) throw std::logic_error("region::elements: no levels in a cell.");
            return static_cast<size_t>(it - m_levels->cells.begin());
        }

        /** @brief The level of a carrier at x in cell c: its signed distance (implicit function), or condition's level. */
        double carrier(const uint32_t i, const Vec & x, const int32_t c) const {
            return is_condition(i) ? condition_level(i, x, c) : m_views[i].distance(x.data());
        }

        /** @brief Whether x (in local cell c, or -1) is inside filled region i. */
        bool inside(const uint32_t i, const Vec & x, const int32_t c) const {
            const Filled & f = m_region.filled()[i];
            if (f.kind == Filled::Kind::SHAPES) return m_views[i].distance(x.data()) < 0.0;
            if (f.kind == Filled::Kind::CONDITION) return condition_level(i, x, c) < 0.0;
            if (f.cells) return c >= 0 && m_cells[i][static_cast<size_t>(c)] > 0.5;
            bool in = f.kind != Filled::Kind::UNION;
            for (size_t k = 0; k < f.parts.size(); k++) {
                const bool part = inside(f.parts[k], x, c);
                if (f.kind == Filled::Kind::UNION) in = in || part;
                if (f.kind == Filled::Kind::INTERSECTION) in = in && part;
                if (f.kind == Filled::Kind::DIFFERENCE) in = k == 0 ? part : in && !part;
            }
            return in;
        }

        /** @brief A level of filled region i, negative inside: its signed distance, or -1 / 1 at x in cell c. */
        double level(const uint32_t i, const Vec & x, const int32_t c) const {
            if (m_region.filled()[i].kind == Filled::Kind::SHAPES) return m_views[i].distance(x.data());
            if (is_condition(i)) return condition_level(i, x, c);
            return inside(i, x, c) ? -1.0 : 1.0;
        }

        bool kept(const Piece & p, const Vec & x, const int32_t c) const {
            for (const uint32_t i : p.inside) {
                if (!inside(i, x, c)) return false;
            }
            for (const uint32_t i : p.outside) {
                if (inside(i, x, c)) return false;
            }
            return true;
        }

        /** @brief Clip a polygon in cell c by the piece's clipping regions: at their levels' roots along its edges. */
        std::vector<Vertex> clipped(const Piece & p, std::vector<Vertex> poly, const int32_t c) const {
            for (const bool in : {true, false}) {
                for (const uint32_t i : in ? p.inside : p.outside) {
                    if (poly.empty()) return poly;
                    poly = clip(poly, [&](const Vertex & v) { return (in ? 1.0 : -1.0) * level(i, v.x, c); });
                }
            }
            return poly;
        }

        void emit(const uint32_t c, std::vector<Vec> v, Vec direction, const bool flip, double measure = -1.0,
                  const Vec * center = nullptr, const std::vector<Quadrature> * quadrature = nullptr) {
            const auto [m, centroid] = measure_of(v);
            if (measure < 0.0) measure = m;
            if (!(measure > 0.0)) return;
            std::vector<Quadrature> q = quadrature ? *quadrature : default_quadrature(v, direction);
            if (flip) {
                direction = mul(-1.0, direction);
                std::reverse(v.begin(), v.end());
                for (Quadrature & point : q) point.n = mul(-1.0, point.n);
            }
            m_out.cell.push_back(c);
            m_out.center.push_back(center ? *center : centroid);
            m_out.direction.push_back(direction);
            m_out.measure.push_back(measure);
            m_out.vertices.insert(m_out.vertices.end(), v.begin(), v.end());
            m_out.offsets.push_back(static_cast<uint32_t>(m_out.vertices.size()));
            for (const Quadrature & point : q) {
                m_out.quad_points.push_back(point.x);
                m_out.quad_weights.push_back(point.w);
                m_out.quad_normals.push_back(point.n);
            }
            m_out.quad_offsets.push_back(static_cast<uint32_t>(m_out.quad_points.size()));
        }

        /** @brief Flat elements: 3 Gauss points on a segment, the degree-5 rule of 7 points on each triangle of a fan. */
        static std::vector<Quadrature> default_quadrature(const std::vector<Vec> & v, const Vec & n) {
            std::vector<Quadrature> out;
            if (v.size() == 1) return {{v[0], 1.0, n}};
            if (v.size() == 2) {
                const double length = norm(sub(v[1], v[0]));
                for (int g = 0; g < 3; g++) out.push_back({lerp(v[0], v[1], 0.5 * (1.0 + GAUSS_X[g])), 0.5 * GAUSS_W[g] * length, n});
                return out;
            }
            const double r = std::sqrt(15.0);
            const double a1 = (6.0 - r) / 21.0, a2 = (6.0 + r) / 21.0;
            const double w0 = 9.0 / 40.0, w1 = (155.0 - r) / 1200.0, w2 = (155.0 + r) / 1200.0;
            const std::array<std::array<double, 4>, 7> rule = {{{1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, w0},
                                                                {a1, a1, 1.0 - 2.0 * a1, w1},
                                                                {a1, 1.0 - 2.0 * a1, a1, w1},
                                                                {1.0 - 2.0 * a1, a1, a1, w1},
                                                                {a2, a2, 1.0 - 2.0 * a2, w2},
                                                                {a2, 1.0 - 2.0 * a2, a2, w2},
                                                                {1.0 - 2.0 * a2, a2, a2, w2}}};
            for (size_t i = 1; i + 1 < v.size(); i++) {
                const double area = 0.5 * norm(cross(sub(v[i], v[0]), sub(v[i + 1], v[0])));
                for (const auto & b : rule) {
                    out.push_back({add(add(mul(b[0], v[0]), mul(b[1], v[i])), mul(b[2], v[i + 1])), b[3] * area, n});
                }
            }
            return out;
        }

        Vec node(const uint32_t n) const {
            Vec x = {0.0, 0.0, 0.0};
            for (size_t i = 0; i < N_DIM; i++) x[i] = double(m_mesh.h_node_coords(n, i));
            return x;
        }

        // ------------------------------------------------------------ mesh faces

        uint64_t key(const uint32_t n) const {
            return m_mesh.h_global_node_id.empty() ? uint64_t(n) : m_mesh.h_global_node_id[n];
        }

        struct Face {
            uint32_t f, cell;
            bool reversed;  // facing into its cell
        };

        /** @brief Zone faces, the faces around a region of whole cells, or the edges of zone faces. */
        void faces(const Piece & p) {
            std::vector<Face> list;
            if (!p.zones.empty()) {
                for (const FaceZone & z : m_mesh.h_face_zones()) {
                    if (z.get_type() != FaceZoneType::BOUNDARY) continue;
                    if (std::find(p.zones.begin(), p.zones.end(), z.get_name()) == p.zones.end()) continue;
                    for (uint32_t i = 0; i < z.n_faces(); i++) {
                        const uint32_t f = z.h_faces(i);
                        const auto c = static_cast<uint32_t>(m_mesh.h_cells_of_face(f, 0));
                        if (c < m_mesh.n_owned()) list.push_back({f, c, false});
                    }
                }
            } else {
                const auto & in = m_cells[static_cast<size_t>(p.cells)];
                for (uint32_t f = 0; f < m_mesh.n_faces; f++) {
                    const int32_t a = m_mesh.h_cells_of_face(f, 0), b = m_mesh.h_cells_of_face(f, 1);
                    const bool in_a = in[static_cast<size_t>(a)] > 0.5, in_b = b >= 0 && in[static_cast<size_t>(b)] > 0.5;
                    if (in_a == in_b) continue;
                    // Periodic neighbors sit elsewhere: their faces are not this region's surface
                    if (b >= 0 && m_mesh.h_face_shift.extent(0) > f && m_mesh.h_face_shift(f) != 0) continue;
                    const auto c = static_cast<uint32_t>(in_a ? a : b);
                    if (c < m_mesh.n_owned()) list.push_back({f, c, !in_a});
                }
            }
            if (p.edges) {
                edges(p, list);
                return;
            }
            for (const Face & face : list) {
                std::vector<Vertex> poly;
                for (uint32_t k = m_mesh.h_offsets_nodes_of_face(face.f); k < m_mesh.h_offsets_nodes_of_face(face.f + 1); k++) {
                    poly.push_back({node(m_mesh.h_nodes_of_face(k)), {}});
                }
                Vec n = {0.0, 0.0, 0.0};
                for (size_t i = 0; i < N_DIM; i++) n[i] = double(m_mesh.h_face_normals(face.f, i));
                n = unit(n);  // the mesh's normals carry the face area
                if (face.reversed) {
                    n = mul(-1.0, n);
                    std::reverse(poly.begin(), poly.end());
                }
                const bool whole = p.inside.empty() && p.outside.empty();
                const std::vector<Vertex> corners = poly;
                poly = clipped(p, poly, static_cast<int32_t>(face.cell));
                const bool curved = m_mesh.curved_geometry && m_mesh.curved_geometry->face_is_curved(face.f);
                if (curved || shape_clipped(p)) {
                    const std::vector<Quadrature> q = face_quadrature(p, face, corners, n, curved);
                    double measure = 0.0;
                    Vec center = {0.0, 0.0, 0.0}, direction = {0.0, 0.0, 0.0};
                    for (const Quadrature & point : q) {
                        measure += point.w;
                        center = add(center, mul(point.w, point.x));
                        direction = add(direction, mul(point.w, point.n));
                    }
                    if (!(measure > 0.0)) continue;
                    center = mul(1.0 / measure, center);
                    std::vector<Vec> v;
                    for (const Vertex & x : poly.empty() ? corners : poly) v.push_back(x.x);
                    emit(face.cell, v, unit(direction), p.flip, measure, &center, &q);
                    continue;
                }
                if (poly.empty()) continue;
                std::vector<Vec> v;
                for (const Vertex & x : poly) v.push_back(x.x);
                emit(face.cell, v, n, p.flip, whole ? double(m_mesh.h_face_area(face.f)) : -1.0);
            }
        }

        /** @brief Whether a shape clips the piece (the levels of whole cells are constant on a face). */
        bool shape_clipped(const Piece & p) const {
            for (const auto * masks : {&p.inside, &p.outside}) {
                for (const uint32_t i : *masks) {
                    if (m_region.filled()[i].kind == Filled::Kind::SHAPES) return true;
                }
            }
            return false;
        }

        /**
         * @brief Quadrature of a face's part the piece keeps: the face (its
         *        curved geometry's reference box, or its flat polygon) split into
         *        segments (3D: triangles), halved where a clipping shape's
         *        surface may cross them, each leaf clipped at the roots of the
         *        levels along its edges and integrated with default_quadrature,
         *        mapped onto the face. Normals face out of the face's cell (into
         *        it if reversed).
         */
        std::vector<Quadrature> face_quadrature(const Piece & p, const Face & face, const std::vector<Vertex> & corners,
                                                const Vec & normal, const bool curved) const {
            // Parameters: the curved face's box coordinates, or the flat face's own points
            std::function<void(const Vec &, Vec &, Vec &)> image;
            std::vector<std::vector<Vec>> pieces;
            if (curved) {
                const curved::Geometry & g = *m_mesh.curved_geometry;
                std::array<double, 2> lo, hi;
                g.box_of(face.f, lo, hi);
                image = [&g, &face](const Vec & box, Vec & x, Vec & n) {
                    double xi[2] = {0.0, 0.0};
                    const double j = g.face_coordinates(face.f, box.data(), xi);
                    curved::Vec3 y, dx[2];
                    g.eval(face.f, xi, y, dx);
                    x = {y[0], y[1], y[2]};
                    const Vec t0 = {dx[0][0], dx[0][1], dx[0][2]};
                    n = N_DIM == 2 ? Vec{t0[1], -t0[0], 0.0} : cross(t0, Vec{dx[1][0], dx[1][1], dx[1][2]});
                    n = mul(face.reversed ? -j : j, n);
                };
                constexpr int PIECES = N_DIM == 2 ? 16 : 6;
                const int nb = N_DIM == 2 ? 1 : PIECES;
                for (int a = 0; a < PIECES; a++) {
                    for (int b = 0; b < nb; b++) {
                        const double a0 = lo[0] + (hi[0] - lo[0]) * a / PIECES, a1 = lo[0] + (hi[0] - lo[0]) * (a + 1) / PIECES;
                        const double b0 = lo[1] + (hi[1] - lo[1]) * b / nb, b1 = lo[1] + (hi[1] - lo[1]) * (b + 1) / nb;
                        if (N_DIM == 2) {
                            pieces.push_back({{a0, 0.0, 0.0}, {a1, 0.0, 0.0}});
                        } else {
                            pieces.push_back({{a0, b0, 0.0}, {a1, b0, 0.0}, {a1, b1, 0.0}});
                            pieces.push_back({{a0, b0, 0.0}, {a1, b1, 0.0}, {a0, b1, 0.0}});
                        }
                    }
                }
            } else {
                image = [&normal](const Vec & y, Vec & x, Vec & n) {
                    x = y;
                    n = normal;
                };
                if (N_DIM == 2) {
                    pieces.push_back({corners[0].x, corners[1].x});
                } else {
                    for (size_t k = 1; k + 1 < corners.size(); k++) pieces.push_back({corners[0].x, corners[k].x, corners[k + 1].x});
                }
            }
            const int32_t c = static_cast<int32_t>(face.cell);
            constexpr int MAX_LEVEL = N_DIM == 2 ? 8 : 5;
            std::vector<Quadrature> out;
            std::function<void(const std::vector<Vec> &, int)> refine = [&](const std::vector<Vec> & simplex, const int depth) {
                Vec center_param = {0.0, 0.0, 0.0};
                for (const Vec & v : simplex) center_param = add(center_param, mul(1.0 / double(simplex.size()), v));
                Vec center, n;
                image(center_param, center, n);
                double radius = 0.0;
                for (const Vec & v : simplex) {
                    Vec x, m;
                    image(v, x, m);
                    radius = std::max(radius, norm(sub(x, center)));
                }
                bool crossed = false;
                for (const bool in : {true, false}) {
                    for (const uint32_t i : in ? p.inside : p.outside) {
                        if (m_region.filled()[i].kind != Filled::Kind::SHAPES) continue;
                        const double phi = level(i, center, c);
                        if (m_region.bounded()) {
                            crossed = crossed || std::abs(phi) < 1.25 * radius;
                        } else {
                            for (const Vec & v : simplex) {
                                Vec x, m;
                                image(v, x, m);
                                crossed = crossed || (level(i, x, c) < 0.0) != (phi < 0.0);
                            }
                        }
                    }
                }
                if (crossed && depth < MAX_LEVEL) {
                    if (simplex.size() == 2) {
                        const Vec m = lerp(simplex[0], simplex[1], 0.5);
                        refine({simplex[0], m}, depth + 1);
                        refine({m, simplex[1]}, depth + 1);
                    } else {
                        const Vec ab = lerp(simplex[0], simplex[1], 0.5), bc = lerp(simplex[1], simplex[2], 0.5);
                        const Vec ca = lerp(simplex[2], simplex[0], 0.5);
                        refine({simplex[0], ab, ca}, depth + 1);
                        refine({ab, simplex[1], bc}, depth + 1);
                        refine({ca, bc, simplex[2]}, depth + 1);
                        refine({ab, bc, ca}, depth + 1);
                    }
                    return;
                }
                std::vector<Vertex> poly;
                for (const Vec & v : simplex) poly.push_back({v, {}});
                for (const bool in : {true, false}) {
                    for (const uint32_t i : in ? p.inside : p.outside) {
                        if (poly.empty()) return;
                        poly = clip(poly, [&](const Vertex & v) {
                            Vec x, m;
                            image(v.x, x, m);
                            return (in ? 1.0 : -1.0) * level(i, x, c);
                        });
                    }
                }
                if (poly.empty()) return;
                std::vector<Vec> param;
                for (const Vertex & v : poly) param.push_back(v.x);
                // Flat faces' own points: the rule of the polygon itself; curved ones' boxes: mapped by the Jacobian
                for (const Quadrature & r : default_quadrature(param, normal)) {
                    Quadrature q;
                    Vec m;
                    image(r.x, q.x, m);
                    q.w = r.w * (curved ? norm(m) : 1.0);
                    q.n = unit(m);
                    out.push_back(q);
                }
            };
            for (const auto & piece : pieces) refine(piece, 0);
            return out;
        }

        /** @brief The edges (2D: end points) of a set of faces: those of one face only, across every rank. */
        void edges(const Piece & p, const std::vector<Face> & list) {
            std::vector<uint64_t> keys;
            auto edges_of = [&](const Face & face, auto && use) {
                const uint32_t a = m_mesh.h_offsets_nodes_of_face(face.f), b = m_mesh.h_offsets_nodes_of_face(face.f + 1);
                for (uint32_t k = a; k < b; k++) {
                    if (N_DIM == 2) {
                        use(m_mesh.h_nodes_of_face(k), m_mesh.h_nodes_of_face(k));
                    } else {
                        uint32_t u = m_mesh.h_nodes_of_face(k), v = m_mesh.h_nodes_of_face(k + 1 < b ? k + 1 : a);
                        if (face.reversed) std::swap(u, v);
                        use(u, v);
                    }
                }
            };
            for (const auto & face : list) {
                edges_of(face, [&](const uint32_t u, const uint32_t v) {
                    keys.push_back(std::min(key(u), key(v)));
                    keys.push_back(std::max(key(u), key(v)));
                });
            }
            if (m_mesh.n_global_cells > 0) keys = comm::allgatherv(keys);
            std::map<std::pair<uint64_t, uint64_t>, int> count;
            for (size_t i = 0; i < keys.size(); i += 2) count[{keys[i], keys[i + 1]}]++;
            for (const auto & face : list) {
                edges_of(face, [&](const uint32_t u, const uint32_t v) {
                    if (count[{std::min(key(u), key(v)), std::max(key(u), key(v))}] != 1) return;
                    std::vector<Vertex> seg = {{node(u), {}}};
                    if (N_DIM == 3) seg.push_back({node(v), {}});
                    seg = clipped(p, seg, static_cast<int32_t>(face.cell));
                    if (seg.empty()) return;
                    std::vector<Vec> x;
                    for (const Vertex & s : seg) x.push_back(s.x);
                    emit(face.cell, x, N_DIM == 3 ? unit(sub(node(v), node(u))) : Vec{0.0, 0.0, 0.0}, p.flip);
                });
            }
        }

        // ------------------------------------------------------------ extracted

        bool affine(const Piece & p) const {
            for (const uint32_t i : p.carriers) {
                const Filled & f = m_region.filled()[i];
                if (f.count != 1 || m_region.host(f).nodes(0).kind != Kind::HALF_SPACE) return false;
            }
            return true;
        }

        /**
         * @brief The simplices of an owned cell, as vertex positions. Curved
         *        cells: their cones (curved::Geometry::cone_eval), each face
         *        split into CONE_PIECES pieces per direction, as straight
         *        simplices between the images of the pieces' corners.
         */
        std::vector<std::vector<Vec>> simplices(const uint32_t c) {
            std::vector<std::vector<Vec>> out;
            const curved::Geometry * curves = m_mesh.curved_geometry.get();
            if (curves && curves->cell_is_curved(c)) {
                constexpr int CONE_PIECES = N_DIM == 2 ? 8 : 4;
                for (uint32_t k = 0; k < m_mesh.h_n_faces_of_cell(c); k++) {
                    const uint32_t f = m_mesh.h_face_of_cell(c, k);
                    std::array<double, 2> lo, hi;
                    curves->box_of(f, lo, hi);
                    auto at = [&](const double a, const double b, const double t) {
                        const double box[2] = {a, b};
                        double xi[2] = {0.0, 0.0};
                        curves->face_coordinates(f, box, xi);
                        curved::Vec3 x, dx[3];
                        curves->cone_eval(c, k, xi, t, x, dx);
                        return Vec{x[0], x[1], x[2]};
                    };
                    const int nb = N_DIM == 2 ? 1 : CONE_PIECES;
                    for (int i = 0; i < CONE_PIECES; i++) {
                        for (int j = 0; j < nb; j++) {
                            const double a0 = lo[0] + (hi[0] - lo[0]) * i / CONE_PIECES, a1 = lo[0] + (hi[0] - lo[0]) * (i + 1) / CONE_PIECES;
                            const double b0 = lo[1] + (hi[1] - lo[1]) * j / nb, b1 = lo[1] + (hi[1] - lo[1]) * (j + 1) / nb;
                            const Vec o = at(a0, b0, 0.0);
                            if constexpr (N_DIM == 2) {
                                out.push_back({o, at(a0, b0, 1.0), at(a1, b0, 1.0)});
                            } else {
                                // The piece's quadrilateral (a triangle's collapsed corner repeats a point) in two triangles
                                const Vec p00 = at(a0, b0, 1.0), p10 = at(a1, b0, 1.0), p11 = at(a1, b1, 1.0), p01 = at(a0, b1, 1.0);
                                out.push_back({o, p00, p10, p11});
                                out.push_back({o, p00, p11, p01});
                            }
                        }
                    }
                }
                return out;
            }
            if constexpr (N_DIM == 2) {
                const uint32_t n = m_mesh.h_n_nodes_of_cell(c);
                const Vec v0 = node(m_mesh.h_node_of_cell(c, 0));
                for (uint32_t k = 1; k + 1 < n; k++) {
                    out.push_back({v0, node(m_mesh.h_node_of_cell(c, k)), node(m_mesh.h_node_of_cell(c, k + 1))});
                }
            } else {
                m_mesh.h_cell_tetrahedra(c, m_tets);
                for (const auto & t : m_tets) out.push_back({t[0], t[1], t[2], t[3]});
            }
            return out;
        }

        void extract(const Piece & p) {
            // Planes, and conditions' linear levels in each cell, are cut exactly without subdividing
            const bool conditions = std::any_of(p.carriers.begin(), p.carriers.end(), [&](const uint32_t i) { return is_condition(i); });
            if (conditions) {
                for (size_t row = 0; row < m_levels->cells.size(); row++) {
                    const uint32_t c = m_levels->cells[row];
                    if (off_conditions(p, c, row)) continue;
                    for (const auto & s : simplices(c)) extract(p, c, s, 0, 0);
                }
                return;
            }
            const int levels = affine(p) ? 0 : m_region.resolution();
            // A plane's levels at the nodes. A cell with none negative has no negative simplex vertex either (and
            // the cells on the negative side take a face in the plane); one with all clearly negative has no zero
            std::vector<std::vector<double>> phi;
            if (levels == 0) {
                for (const uint32_t i : p.carriers) {
                    std::vector<double> & at = phi.emplace_back(m_mesh.n_nodes);
                    for (uint32_t n = 0; n < m_mesh.n_nodes; n++) at[n] = m_views[i].distance(node(n).data());
                }
            }
            // Implicit functions of one sign over a cell have no zero set there: tested once per cell and node
            std::vector<std::vector<int8_t>> signs;
            if (!m_region.bounded()) {
                for (const uint32_t i : p.carriers) signs.push_back(one_signed_cells(m_mesh, m_views[i]));
            }
            for (uint32_t c = 0; c < m_mesh.n_owned(); c++) {
                const bool curved_cell = m_mesh.curved_geometry && m_mesh.curved_geometry->cell_is_curved(c);
                if (levels == 0 && !curved_cell && off_planes(phi, c)) continue;
                if (std::any_of(signs.begin(), signs.end(), [c](const std::vector<int8_t> & s) { return s[c] >= 0; })) continue;
                for (const auto & s : simplices(c)) extract(p, c, s, 0, levels);
            }
        }

        /** @brief Whether a condition's linear level in cell c (row of levels) keeps its sign over a sphere around the cell. */
        bool off_conditions(const Piece & p, const uint32_t c, const size_t row) const {
            const double radius = cell_radius(m_mesh, c);
            const auto & L = m_levels->values;
            for (const uint32_t i : p.carriers) {
                if (!is_condition(i)) continue;
                const uint32_t k = m_region.filled()[i].first;
                double slope = 0.0;
                for (size_t d = 0; d < N_DIM; d++) slope += L(row, k, 1 + d) * L(row, k, 1 + d);
                if (std::abs(L(row, k, 0)) > 1.01 * std::sqrt(slope) * radius) return true;
            }
            return false;
        }

        bool off_planes(const std::vector<std::vector<double>> & phi, const uint32_t c) const {
            const uint32_t n = m_mesh.h_n_nodes_of_cell(c);
            Vec lo = node(m_mesh.h_node_of_cell(c, 0)), hi = lo;
            for (uint32_t k = 1; k < n; k++) {
                const Vec x = node(m_mesh.h_node_of_cell(c, k));
                for (size_t d = 0; d < 3; d++) lo[d] = std::min(lo[d], x[d]), hi[d] = std::max(hi[d], x[d]);
            }
            const double margin = 1e-9 * norm(sub(hi, lo));
            for (const std::vector<double> & at : phi) {
                double phi_min = std::numeric_limits<double>::max(), phi_max = -phi_min;
                for (uint32_t k = 0; k < n; k++) {
                    phi_min = std::min(phi_min, at[m_mesh.h_node_of_cell(c, k)]);
                    phi_max = std::max(phi_max, at[m_mesh.h_node_of_cell(c, k)]);
                }
                if (phi_min >= 0.0 || phi_max < -margin) return true;
            }
            return false;
        }

        void extract(const Piece & p, const uint32_t c, const std::vector<Vec> & s, const int level, const int levels) {
            Vec center = {0.0, 0.0, 0.0};
            for (const Vec & x : s) center = add(center, mul(1.0 / double(s.size()), x));
            double radius = 0.0;
            for (const Vec & x : s) radius = std::max(radius, norm(sub(x, center)));
            // Most simplices lie away from the surface: bounded distances say so before any vertex is evaluated
            const int32_t cell = static_cast<int32_t>(c);
            if (m_region.bounded()) {
                for (const uint32_t i : p.carriers) {
                    if (!is_condition(i) && std::abs(m_views[i].distance(center.data())) >= radius) return;
                }
            }
            std::vector<Vertex> simplex;
            for (const Vec & x : s) {
                Vertex v{x, {}};
                for (const uint32_t i : p.carriers) v.phi.push_back(carrier(i, x, cell));
                simplex.push_back(v);
            }
            // Vertices within round-off of a zero set lie on it: a plane through mesh faces takes them once, from
            // the cells on its negative side, and no simplex gets a sliver
            for (Vertex & v : simplex) {
                for (double & phi : v.phi) phi = std::abs(phi) < 1e-12 * radius ? 0.0 : phi;
            }
            for (size_t k = 0; k < p.carriers.size(); k++) {
                // No zero set here: bounded distances farther than the simplex's radius, or implicit
                // functions of one sign with a margin of twice their slope
                if (m_region.bounded() || is_condition(p.carriers[k])) continue;
                const double phi = m_views[p.carriers[k]].distance(center.data());
                bool positive = false, negative = false;
                double slope = 0.0;
                for (const Vertex & v : simplex) {
                    (v.phi[k] < 0.0 ? negative : positive) = true;
                    slope = std::max(slope, std::abs(v.phi[k] - phi) / std::max(norm(sub(v.x, center)), 1e-300));
                }
                if (positive != negative && std::abs(phi) > 2.0 * slope * radius) return;
            }
            if (level < levels) {
                for (const auto & child : subdivide(s)) extract(p, c, child, level + 1, levels);
                return;
            }
            std::vector<Vertex> poly = cut(simplex, 0);
            if (poly.empty()) return;
            Vec direction = unit(gradient(simplex, 0));
            if (p.carriers.size() == 2) {
                poly = cut_polygon(N_DIM == 3 ? ordered(poly, direction) : poly, 1);
                direction = N_DIM == 3 ? unit(cross(direction, gradient(simplex, 1))) : Vec{0.0, 0.0, 0.0};
                if (N_DIM == 3 && poly.size() == 2 && dot(sub(poly[1].x, poly[0].x), direction) < 0.0) {
                    std::swap(poly[0], poly[1]);
                }
            } else if (N_DIM == 3) {
                poly = ordered(poly, direction);
            } else if (poly.size() == 2) {
                // 2D: the normal to the right of travel
                const Vec t = sub(poly[1].x, poly[0].x);
                if (t[1] * direction[0] - t[0] * direction[1] < 0.0) std::swap(poly[0], poly[1]);
            }
            poly = clipped(p, poly, static_cast<int32_t>(c));
            if (poly.empty()) return;
            std::vector<Vec> v;
            for (const Vertex & x : poly) v.push_back(x.x);
            emit(c, v, direction, p.flip);
        }

        static std::vector<Vertex> ordered(std::vector<Vertex> poly, const Vec & n) {
            order_about(poly, n);
            return poly;
        }

        static std::vector<std::vector<Vec>> subdivide(const std::vector<Vec> & v) {
            auto mid = [&](const size_t a, const size_t b) { return mul(0.5, add(v[a], v[b])); };
            if constexpr (N_DIM == 2) {
                const Vec m01 = mid(0, 1), m12 = mid(1, 2), m02 = mid(0, 2);
                return {{v[0], m01, m02}, {m01, v[1], m12}, {m02, m12, v[2]}, {m01, m12, m02}};
            } else {
                const Vec m01 = mid(0, 1), m02 = mid(0, 2), m03 = mid(0, 3), m12 = mid(1, 2), m13 = mid(1, 3),
                          m23 = mid(2, 3);
                return {{v[0], m01, m02, m03}, {m01, v[1], m12, m13}, {m02, m12, v[2], m23}, {m03, m13, m23, v[3]},
                        {m01, m23, m02, m03},  {m01, m23, m03, m13}, {m01, m23, m13, m12}, {m01, m23, m12, m02}};
            }
        }

        // ------------------------------------------------------------ exact

        const Node & only_node(const uint32_t i) const { return m_views[i].nodes(0); }
        bool single(const uint32_t i) const { return m_region.filled()[i].count == 1; }
        static bool sheet(const Node & n) { return n.kind == Kind::TRIANGLES && n.p[0] != 0.0; }
        /** @brief Whether a piece lies on an open surface from a file, which has only its exact form (none: outside the domain). */
        bool on_sheet(const Piece & p) const {
            return p.carriers.size() == 1 && single(p.carriers[0]) && sheet(only_node(p.carriers[0]));
        }

        /** @brief The range of local coordinate k over the domain's bounding box. */
        std::pair<double, double> local_range(const Node & n, const size_t k) const {
            double lo = std::numeric_limits<double>::max(), hi = std::numeric_limits<double>::lowest();
            for (int corner = 0; corner < 8; corner++) {
                const Vec x = {(corner & 1) ? m_hi[0] : m_lo[0], (corner & 2) ? m_hi[1] : m_lo[1],
                               (corner & 4) ? m_hi[2] : m_lo[2]};
                const double q = n.m[3 * k] * x[0] + n.m[3 * k + 1] * x[1] + n.m[3 * k + 2] * x[2] + n.d[k];
                lo = std::min(lo, q);
                hi = std::max(hi, q);
            }
            return {lo, hi};
        }

        static Patch ring(const double r, const double z, const bool ccw) {
            return {[r, z, ccw](double u, double, Vec & q, Vec & qu, Vec &) {
                        const double a = ccw ? u : -u;
                        q = {r * std::cos(a), r * std::sin(a), z};
                        qu = {-r * std::sin(a) * (ccw ? 1.0 : -1.0), r * std::cos(a) * (ccw ? 1.0 : -1.0), 0.0};
                    },
                    0.0, 2.0 * PI};
        }

        static Patch segment(const Vec & a, const Vec & b) {
            return {[a, b](double u, double, Vec & q, Vec & qu, Vec &) {
                        q = lerp(a, b, u);
                        qu = sub(b, a);
                    },
                    0.0, 1.0};
        }

        /** @brief A triangle a, b, c as a quadrilateral collapsed at c, facing along (b - a) x (c - a). */
        static Patch triangle(const std::array<Vec, 3> & t) {
            return {[t](double u, double v, Vec & q, Vec & qu, Vec & qv) {
                        q = add(t[0], add(mul(u, sub(t[1], t[0])), mul(u * v, sub(t[2], t[1]))));
                        qu = add(sub(t[1], t[0]), mul(v, sub(t[2], t[1])));
                        qv = mul(u, sub(t[2], t[1]));
                    },
                    0.0, 1.0, 0.0, 1.0};
        }

        /**
         * @brief Triangle t (local to n) clipped to the domain's bounding box widened by a cell, as a fan: what lies
         *        outside the mesh is never kept, and a surface far larger than the domain (a CAD file read in the
         *        wrong units) would otherwise split into more pieces than sampling allows. A triangle inside is t.
         */
        std::vector<std::array<Vec, 3>> in_domain(const Node & n, const std::array<Vec, 3> & t) const {
            const Local world(n);
            std::vector<Vec> polygon(t.begin(), t.end());
            for (size_t k = 0; k < 3; k++) {
                for (const bool upper : {false, true}) {
                    const double bound = upper ? m_hi[k] + m_h : m_lo[k] - m_h;
                    auto beyond = [&](const Vec & q) { return upper ? world.point(q)[k] - bound : bound - world.point(q)[k]; };
                    std::vector<Vec> kept;
                    for (size_t i = 0; i < polygon.size(); i++) {
                        const Vec & a = polygon[i];
                        const Vec & b = polygon[(i + 1) % polygon.size()];
                        const double fa = beyond(a), fb = beyond(b);
                        if (fa <= 0.0) kept.push_back(a);
                        if ((fa < 0.0 && fb > 0.0) || (fa > 0.0 && fb < 0.0)) kept.push_back(lerp(a, b, fa / (fa - fb)));
                    }
                    polygon = std::move(kept);
                }
            }
            std::vector<std::array<Vec, 3>> out;
            for (size_t i = 1; i + 1 < polygon.size(); i++) out.push_back({polygon[0], polygon[i], polygon[i + 1]});
            return out;
        }

        /** @brief The flat region z = 0 inside a prism along z (disk, ring, ellipse, rectangle, polygon): surface patches. */
        std::vector<Patch> flat_patches(const Node & m) const {
            std::vector<Patch> out;
            if (m.kind == Kind::CYLINDER || m.kind == Kind::ELLIPSOID) {
                const double a = m.p[0], b = m.kind == Kind::ELLIPSOID ? m.p[1] : m.p[0];
                const double r0 = m.kind == Kind::CYLINDER ? m.p[1] / m.p[0] : 0.0;
                out.push_back({[a, b](double u, double v, Vec & q, Vec & qu, Vec & qv) {
                                   q = {a * u * std::cos(v), b * u * std::sin(v), 0.0};
                                   qu = {a * std::cos(v), b * std::sin(v), 0.0};
                                   qv = {-a * u * std::sin(v), b * u * std::cos(v), 0.0};
                               },
                               r0, 1.0, 0.0, 2.0 * PI});
            } else if (m.kind == Kind::BOX) {
                const double a = m.p[0], b = m.p[1];
                out.push_back({[](double u, double v, Vec & q, Vec & qu, Vec & qv) {
                                   q = {u, v, 0.0};
                                   qu = {1.0, 0.0, 0.0};
                                   qv = {0.0, 1.0, 0.0};
                               },
                               -a, a, -b, b});
            } else {
                for (const auto & t : triangles(m)) out.push_back(triangle(t));
            }
            return out;
        }

        /** @brief The closed curves of the prism's section z = 0, counterclockwise about z (holes clockwise). */
        std::vector<Patch> outline(const Node & m) const {
            std::vector<Patch> out;
            if (m.kind == Kind::CYLINDER) {
                out.push_back(ring(m.p[0], 0.0, true));
                if (m.p[1] > 0.0) out.push_back(ring(m.p[1], 0.0, false));
            } else if (m.kind == Kind::ELLIPSOID) {
                const double a = m.p[0], b = m.p[1];
                out.push_back({[a, b](double u, double, Vec & q, Vec & qu, Vec &) {
                                   q = {a * std::cos(u), b * std::sin(u), 0.0};
                                   qu = {-a * std::sin(u), b * std::cos(u), 0.0};
                               },
                               0.0, 2.0 * PI});
            } else {
                std::vector<Vec> v;
                if (m.kind == Kind::BOX) {
                    v = {{-m.p[0], -m.p[1], 0.0}, {m.p[0], -m.p[1], 0.0}, {m.p[0], m.p[1], 0.0}, {-m.p[0], m.p[1], 0.0}};
                } else {
                    v = polygon(m);
                }
                for (size_t i = 0; i < v.size(); i++) out.push_back(segment(v[i], v[(i + 1) % v.size()]));
            }
            return out;
        }

        /** @brief A polygon node's vertices, counterclockwise. */
        std::vector<Vec> polygon(const Node & m) const {
            std::vector<Vec> v;
            const auto & all = m_views[0].vertices;
            for (uint32_t k = 0; k < m.count; k++) v.push_back({all(2 * (m.first + k)), all(2 * (m.first + k) + 1), 0.0});
            double area = 0.0;
            for (size_t i = 0; i < v.size(); i++) area += cross(v[i], v[(i + 1) % v.size()])[2];
            if (area < 0.0) std::reverse(v.begin(), v.end());
            return v;
        }

        /** @brief A simple polygon cut into triangles (ear clipping), counterclockwise. */
        std::vector<std::array<Vec, 3>> triangles(const Node & m) const {
            std::vector<Vec> v = polygon(m);
            std::vector<std::array<Vec, 3>> out;
            while (v.size() > 3) {
                bool cut = false;
                for (size_t i = 0; i < v.size() && !cut; i++) {
                    const Vec & a = v[(i + v.size() - 1) % v.size()];
                    const Vec & b = v[i];
                    const Vec & c = v[(i + 1) % v.size()];
                    if (cross(sub(b, a), sub(c, b))[2] <= 0.0) continue;
                    bool empty = true;
                    for (const Vec & x : v) {
                        if (&x == &a || &x == &b || &x == &c) continue;
                        if (cross(sub(b, a), sub(x, a))[2] > 0.0 && cross(sub(c, b), sub(x, b))[2] > 0.0 &&
                            cross(sub(a, c), sub(x, c))[2] > 0.0) {
                            empty = false;
                        }
                    }
                    if (!empty) continue;
                    out.push_back({a, b, c});
                    v.erase(v.begin() + static_cast<std::ptrdiff_t>(i));
                    cut = true;
                }
                if (!cut) break;
            }
            if (v.size() == 3) out.push_back({v[0], v[1], v[2]});
            return out;
        }

        /** @brief The surface (2D: curve) of a primitive, in patches, or none if it has no exact form here. */
        std::optional<std::vector<Patch>> surface(const Node & n) const {
            std::vector<Patch> out;
            if (N_DIM == 2 && sheet(n)) {
                // The section by the plane z = 0 of the world, in local coordinates (q = m x + d)
                std::vector<::region::surface::Triangle> world;
                const Local map(n);
                for (const auto & t : ::region::surface::triangles(m_views[0].vertices.data() + 2 * n.first)) {
                    world.push_back({map.point(t[0]), map.point(t[1]), map.point(t[2])});
                }
                const auto local = [&](const Vec & x) {
                    Vec q;
                    for (size_t i = 0; i < 3; i++) q[i] = n.m[3 * i] * x[0] + n.m[3 * i + 1] * x[1] + n.m[3 * i + 2] * x[2] + n.d[i];
                    return q;
                };
                for (const auto & [a, b] : ::region::surface::section(world, 0.0)) out.push_back(segment(local(a), local(b)));
                return out;
            }
            if (N_DIM == 2) {
                if (!planar(n)) return std::nullopt;
                if (n.kind == Kind::SPHERE) {
                    out.push_back(ring(n.p[0], 0.0, true));
                } else if (n.kind == Kind::ELLIPSOID || n.kind == Kind::BOX || n.kind == Kind::POLYGON ||
                           n.kind == Kind::CYLINDER) {
                    return outline(n);
                } else if (n.kind == Kind::TRIANGLES) {
                    for (const auto & [a, b] : ::region::surface::section(m_views[0].vertices.data() + 2 * n.first, 0.0)) {
                        out.push_back(segment(a, b));
                    }
                } else {
                    return std::nullopt;
                }
                return out;
            }
            const double inf = std::numeric_limits<double>::infinity();
            if (n.kind == Kind::SPHERE || n.kind == Kind::ELLIPSOID) {
                const double a = n.p[0], b = n.kind == Kind::SPHERE ? n.p[0] : n.p[1],
                             c = n.kind == Kind::SPHERE ? n.p[0] : n.p[2];
                out.push_back({[a, b, c](double u, double v, Vec & q, Vec & qu, Vec & qv) {
                                   q = {a * std::sin(u) * std::cos(v), b * std::sin(u) * std::sin(v), c * std::cos(u)};
                                   qu = {a * std::cos(u) * std::cos(v), b * std::cos(u) * std::sin(v), -c * std::sin(u)};
                                   qv = {-a * std::sin(u) * std::sin(v), b * std::sin(u) * std::cos(v), 0.0};
                               },
                               0.0, PI, 0.0, 2.0 * PI});
            } else if (n.kind == Kind::CYLINDER || n.kind == Kind::CONE) {
                // Sides along z with radius r(z), outer and inner, and the caps
                double h, r_lo, r_hi, inner;
                if (n.kind == Kind::CYLINDER) {
                    h = n.p[2];
                    r_lo = r_hi = n.p[0];
                    inner = n.p[1];
                } else {
                    h = n.p[0];
                    r_lo = n.p[1];
                    r_hi = n.p[2];
                    inner = 0.0;
                }
                auto [z0, z1] = h == inf ? local_range(n, 2) : std::pair<double, double>{-h, h};
                for (const double sign : {1.0, -1.0}) {
                    if (sign < 0.0 && !(inner > 0.0)) continue;
                    const double a = sign > 0.0 ? r_lo : inner, b = sign > 0.0 ? r_hi : inner;
                    const double H = h;
                    out.push_back({[a, b, H, sign](double u, double v, Vec & q, Vec & qu, Vec & qv) {
                                       // u around, v along z (inner side: v around, u along)
                                       const double t = sign > 0.0 ? u : v, z = sign > 0.0 ? v : u;
                                       const double s = H == std::numeric_limits<double>::infinity() ? 0.0 : (z + H) / (2.0 * H);
                                       const double r = a + (b - a) * s;
                                       const double dr = H == std::numeric_limits<double>::infinity() ? 0.0 : (b - a) / (2.0 * H);
                                       q = {r * std::cos(t), r * std::sin(t), z};
                                       const Vec dt = {-r * std::sin(t), r * std::cos(t), 0.0}, dz = {dr * std::cos(t), dr * std::sin(t), 1.0};
                                       qu = sign > 0.0 ? dt : dz;
                                       qv = sign > 0.0 ? dz : dt;
                                   },
                                   sign > 0.0 ? 0.0 : z0, sign > 0.0 ? 2.0 * PI : z1, sign > 0.0 ? z0 : 0.0,
                                   sign > 0.0 ? z1 : 2.0 * PI});
                }
                if (h != inf) {
                    for (const double z : {-h, h}) {
                        const double r = z > 0.0 ? r_hi : r_lo;
                        if (!(r > 0.0)) continue;
                        const double r0 = inner / r;
                        out.push_back({[r, z](double u, double v, Vec & q, Vec & qu, Vec & qv) {
                                           // Top: (radius, angle) faces +z; bottom: (angle, radius) faces -z
                                           const double rho = z > 0.0 ? u : v, t = z > 0.0 ? v : u;
                                           q = {r * rho * std::cos(t), r * rho * std::sin(t), z};
                                           const Vec dr = {r * std::cos(t), r * std::sin(t), 0.0},
                                                     dt = {-r * rho * std::sin(t), r * rho * std::cos(t), 0.0};
                                           qu = z > 0.0 ? dr : dt;
                                           qv = z > 0.0 ? dt : dr;
                                       },
                                       z > 0.0 ? r0 : 0.0, z > 0.0 ? 1.0 : 2.0 * PI, z > 0.0 ? 0.0 : r0,
                                       z > 0.0 ? 2.0 * PI : 1.0, true});
                    }
                }
            } else if (n.kind == Kind::BOX) {
                const Vec hs = {n.p[0], n.p[1], n.p[2]};
                for (size_t k = 0; k < 3; k++) {
                    for (const double sign : {1.0, -1.0}) {
                        // Face of axis k at sign * h_k, spanned by the next two axes (in this order it faces out)
                        const size_t i = (k + 1) % 3, j = (k + 2) % 3;
                        const size_t a = sign > 0.0 ? i : j, b = sign > 0.0 ? j : i;
                        out.push_back({[k, a, b, sign, hs](double u, double v, Vec & q, Vec & qu, Vec & qv) {
                                           q = {0.0, 0.0, 0.0};
                                           q[k] = sign * hs[k];
                                           q[a] = u;
                                           q[b] = v;
                                           qu = {0.0, 0.0, 0.0};
                                           qv = {0.0, 0.0, 0.0};
                                           qu[a] = 1.0;
                                           qv[b] = 1.0;
                                       },
                                       -hs[a], hs[a], -hs[b], hs[b]});
                    }
                }
            } else if (n.kind == Kind::TRIANGLES) {
                for (const auto & t : ::region::surface::triangles(m_views[0].vertices.data() + 2 * n.first)) {
                    for (const auto & piece : in_domain(n, t)) out.push_back(triangle(piece));
                }
            } else if (n.kind == Kind::TORUS) {
                const double R = n.p[0], r = n.p[1];
                out.push_back({[R, r](double u, double v, Vec & q, Vec & qu, Vec & qv) {
                                   const double A = R + r * std::cos(v);
                                   q = {A * std::cos(u), A * std::sin(u), r * std::sin(v)};
                                   qu = {-A * std::sin(u), A * std::cos(u), 0.0};
                                   qv = {-r * std::sin(v) * std::cos(u), -r * std::sin(v) * std::sin(u), r * std::cos(v)};
                               },
                               0.0, 2.0 * PI, 0.0, 2.0 * PI});
            } else {
                return std::nullopt;
            }
            return out;
        }

        bool same_frame(const Node & a, const Node & b) const {
            return std::equal(a.m, a.m + 9, b.m) && std::equal(a.d, a.d + 3, b.d);
        }

        bool prism(const Node & m) const {
            const double inf = std::numeric_limits<double>::infinity();
            return m.kind == Kind::POLYGON || ((m.kind == Kind::CYLINDER || m.kind == Kind::ELLIPSOID || m.kind == Kind::BOX) &&
                                               m.p[2] == inf);
        }

        /** @brief Sample a piece of exact form on its patches, if it has one. */
    public:
        /**
         * @brief The patches of a piece of exact form, with the frame they are in,
         *        and the piece's clipping regions left to apply (a flat surface's
         *        own outline is its patches); none if it has no exact form.
         */
        bool exact_patches(const Piece & p, std::vector<Patch> & patches, const Node *& frame, Piece & rest) const {
            rest = p;
            if (p.carriers.size() == 1 && single(p.carriers[0])) {
                const Node & n = only_node(p.carriers[0]);
                if (N_DIM == 3 && n.kind == Kind::HALF_SPACE && !p.inside.empty() && single(p.inside[0]) &&
                    prism(only_node(p.inside[0])) && same_frame(n, only_node(p.inside[0]))) {
                    // A flat surface
                    patches = flat_patches(only_node(p.inside[0]));
                    rest.inside.erase(rest.inside.begin());
                } else if (const auto s = surface(n)) {
                    patches = *s;
                }
                frame = &n;
            } else if (N_DIM == 3 && p.carriers.size() == 2 && single(p.carriers[0]) && single(p.carriers[1])) {
                const Node & plane = only_node(p.carriers[0]);
                const Node & m = only_node(p.carriers[1]);
                if (plane.kind == Kind::HALF_SPACE && prism(m) && same_frame(plane, m)) {
                    patches = outline(m);
                    frame = &plane;
                }
            }
            return !patches.empty();
        }

    private:
        bool exact_piece(const Piece & p) {
            std::vector<Patch> patches;
            const Node * frame = nullptr;
            Piece rest;
            if (!exact_patches(p, patches, frame, rest)) return false;
            sample(rest, Local(*frame), patches);
            return true;
        }

        /** @brief Patches of a curve (one parameter) or surface (two), split near the cell size, sampled at Gauss points. */
        void sample(const Piece & p, const Local & map, const std::vector<Patch> & patches) {
            const int dim = m_region.dimension();
            const bool curve = dim == 1;
            struct Cell {
                double u0, u1, v0, v1;
                const Patch * patch;
            };
            std::vector<Cell> cells;
            for (const Patch & patch : patches) {
                // Splits from the patch's extent along each parameter
                auto extent = [&](const bool along_u) {
                    double longest = 0.0;
                    for (int k = 0; k <= 4; k++) {
                        double length = 0.0;
                        for (int i = 0; i < 64; i++) {
                            const double t = (i + 0.5) / 64.0, w = k / 4.0;
                            const double u = along_u ? patch.u0 + t * (patch.u1 - patch.u0) : patch.u0 + w * (patch.u1 - patch.u0);
                            const double v = along_u ? patch.v0 + w * (patch.v1 - patch.v0) : patch.v0 + t * (patch.v1 - patch.v0);
                            Vec q, qu, qv;
                            patch.at(u, v, q, qu, qv);
                            length += norm(map.vector(along_u ? qu : qv)) * (along_u ? patch.u1 - patch.u0 : patch.v1 - patch.v0) / 64.0;
                        }
                        longest = std::max(longest, length);
                    }
                    return static_cast<int>(std::clamp(std::ceil(2.0 * longest / m_h), 2.0, 4096.0));
                };
                const int nu = extent(true), nv = curve ? 1 : extent(false);
                if (double(cells.size()) + double(nu) * nv > 1e7) {
                    throw InputError("region " + m_region.summary() + ": its surface is too large for the cells to "
                                     "sample (more than 10^7 pieces).");
                }
                for (int i = 0; i < nu; i++) {
                    for (int j = 0; j < nv; j++) {
                        cells.push_back({patch.u0 + (patch.u1 - patch.u0) * i / nu, patch.u0 + (patch.u1 - patch.u0) * (i + 1) / nu,
                                         patch.v0 + (patch.v1 - patch.v0) * j / nv, patch.v0 + (patch.v1 - patch.v0) * (j + 1) / nv,
                                         &patch});
                    }
                }
            }
            // Each patch's quadrature, clipped by the regions of primitives along their exact surfaces
            std::vector<std::function<double(const Vec &)>> clips;
            Piece rest = p;
            rest.inside.clear();
            rest.outside.clear();
            for (const bool in : {true, false}) {
                for (const uint32_t i : in ? p.inside : p.outside) {
                    if (m_region.filled()[i].kind == Filled::Kind::SHAPES) {
                        clips.push_back([this, i, in](const Vec & x) { return (in ? 1.0 : -1.0) * m_views[i].distance(x.data()); });
                    } else {
                        (in ? rest.inside : rest.outside).push_back(i);
                    }
                }
            }
            // Patches that the mesh's boundary crosses (some of their points in it, some not) are split, so their
            // kept part ends within round-off of a fraction of the patch: the boundary has no distance function
            // (a crossed curve has one patch per crossing at each halving, a surface one per patch along the crossing)
            const int max_splits = curve ? 30 : 6;
            for (int split = 0; !cells.empty(); split++) {
                std::vector<std::array<double, N_DIM>> points;
                std::vector<Quadrature> quad;
                std::vector<size_t> first{0}, corners_at;
                for (const Cell & c : cells) {
                    const Clipper clipper{map, *c.patch, clips, m_region.bounded(), curve};
                    clipper.patch_quadrature(c.u0, c.u1, c.v0, c.v1, quad);
                    // Then its corners (a segment's ends), where the mesh's boundary may cross it between the
                    // ends and the outermost Gauss points, and its center, which places it when kept
                    corners_at.push_back(quad.size());
                    for (const double v : curve ? std::vector<double>{c.v0} : std::vector<double>{c.v0, c.v1}) {
                        for (const double u : {c.u0, c.u1}) quad.push_back(clipper.point(u, v, 0.0));
                    }
                    quad.push_back(clipper.point(0.5 * (c.u0 + c.u1), 0.5 * (c.v0 + c.v1), 0.0));
                    first.push_back(quad.size());
                }
                for (const Quadrature & q : quad) {
                    std::array<double, N_DIM> point;
                    for (size_t i = 0; i < N_DIM; i++) point[i] = q.x[i];
                    points.push_back(point);
                }
                std::vector<uint8_t> contained;
                const std::vector<int32_t> located = locate_points(m_mesh, points, &contained);
                std::vector<uint32_t> keep(points.size(), 0);
                for (size_t k = 0; k < points.size(); k++) {
                    keep[k] = located[k] >= 0 && contained[k] && kept(rest, quad[k].x, located[k]) ? 1 : 0;
                }
                if (m_mesh.n_global_cells > 0) comm::allreduce(std::span<uint32_t>(keep), comm::Op::MAX);
                std::vector<Cell> crossed;
                for (size_t c = 0; c < cells.size(); c++) {
                    const size_t center = first[c + 1] - 1, gauss_end = corners_at[c];
                    size_t n_kept = 0;
                    for (size_t k = first[c]; k < center; k++) n_kept += keep[k];
                    if (n_kept > 0 && n_kept < center - first[c] && split < max_splits) {
                        const Cell & cell = cells[c];
                        const double um = 0.5 * (cell.u0 + cell.u1), vm = 0.5 * (cell.v0 + cell.v1);
                        crossed.push_back({cell.u0, um, cell.v0, curve ? cell.v1 : vm, cell.patch});
                        crossed.push_back({um, cell.u1, cell.v0, curve ? cell.v1 : vm, cell.patch});
                        if (!curve) {
                            crossed.push_back({cell.u0, um, vm, cell.v1, cell.patch});
                            crossed.push_back({um, cell.u1, vm, cell.v1, cell.patch});
                        }
                        continue;
                    }
                    std::vector<Quadrature> kept_points;
                    size_t owner = keep[center] && inside_clips(clips, quad[center].x) ? center : first[c + 1];
                    for (size_t k = first[c]; k < gauss_end; k++) {
                        if (!keep[k]) continue;
                        kept_points.push_back(quad[k]);
                        if (owner == first[c + 1]) owner = k;
                    }
                    if (kept_points.empty() || located[owner] < 0) continue;  // none, or another rank's
                    double measure = 0.0;
                    for (const Quadrature & q : kept_points) measure += q.w;
                    if (!(measure > 0.0)) continue;
                    // Vertices: the patch's corners in order (a segment's ends)
                    std::vector<Vec> corners;
                    const auto & cell = cells[c];
                    const std::vector<std::pair<double, double>> uv =
                        curve ? std::vector<std::pair<double, double>>{{cell.u0, 0.0}, {cell.u1, 0.0}}
                              : std::vector<std::pair<double, double>>{{cell.u0, cell.v0}, {cell.u1, cell.v0}, {cell.u1, cell.v1}, {cell.u0, cell.v1}};
                    for (const auto & [u, v] : uv) {
                        Vec q, qu, qv;
                        cell.patch->at(u, v, q, qu, qv);
                        const Vec x = map.point(q);
                        if (corners.empty() || norm(sub(x, corners.back())) > 1e-14 * m_h) corners.push_back(x);
                    }
                    if (corners.size() > 2 && norm(sub(corners.front(), corners.back())) <= 1e-14 * m_h) corners.pop_back();
                    Vec n = quad[center].n;
                    if (norm(n) == 0.0) {
                        for (const Quadrature & q : kept_points) n = add(n, mul(q.w, q.n));
                        n = unit(n);
                    }
                    emit(static_cast<uint32_t>(located[owner]), corners, n, p.flip, measure, &quad[owner].x, &kept_points);
                }
                cells = std::move(crossed);
            }
        }

        static bool inside_clips(const std::vector<std::function<double(const Vec &)>> & clips, const Vec & x) {
            for (const auto & g : clips) {
                if (!(g(x) < 0.0)) return false;
            }
            return true;
        }
};

} // namespace

std::vector<SurfacePatch> surface_patches(const Region & region, const std::string & where) {
    Extraction::Constants constants;  // no mesh, so no extent for unbounded surfaces
    for (const auto & f : region.filled()) constants.views.push_back(region.host(f));
    const Builder builder(no_mesh(), region, constants);
    std::vector<Patch> patches;
    const Node * frame = nullptr;
    Piece rest, piece;
    if (region.dimension() == N_DIM) {
        piece.carriers = {region.root()};  // a filled region's surface
    } else if (region.dimension() == N_DIM - 1 && region.pieces().size() == 1) {
        piece = region.pieces()[0];
    }
    if (!builder.exact_patches(piece, patches, frame, rest) || !rest.inside.empty() || !rest.outside.empty()) {
        throw InputError(where + ": a resampled surface is the surface of one primitive, or a flat surface.");
    }
    const Local map(*frame);
    const bool flip = piece.flip;
    std::vector<SurfacePatch> out;
    for (const Patch & patch : patches) {
        SurfacePatch s;
        s.u0 = patch.u0;
        s.u1 = patch.u1;
        s.v0 = patch.v0;
        s.v1 = patch.v1;
        s.cap = patch.cap;
        // A flipped surface runs v backwards, so that x_u x x_v turns around
        s.at = [at = patch.at, map, flip, v0 = patch.v0, v1 = patch.v1](double u, double v, Vec & x, Vec & xu, Vec & xv) {
            Vec q, qu, qv;
            at(u, flip ? v0 + v1 - v : v, q, qu, qv);
            x = map.point(q);
            xu = map.vector(qu);
            xv = mul(flip ? -1.0 : 1.0, map.vector(qv));
        };
        out.push_back(s);
    }
    return out;
}

Grid sample_grid(const std::vector<SurfacePatch> & patches, const uint32_t nu, const uint32_t nv) {
    Grid g;
    for (const SurfacePatch & patch : patches) {
        // A parameter spanning a full turn closes: its last nodes are its first
        auto same = [&](const Vec & a, const Vec & b) { return norm(sub(a, b)) <= 1e-12 * std::max(1.0, norm(a)); };
        auto x_at = [&](double u, double v) {
            Vec x, xu, xv;
            patch.at(u, v, x, xu, xv);
            return x;
        };
        bool wrap_v = true, wrap_u = true;
        for (const double t : {0.25, 0.5, 0.75}) {
            wrap_v = wrap_v && same(x_at(patch.u0 + t * (patch.u1 - patch.u0), patch.v0), x_at(patch.u0 + t * (patch.u1 - patch.u0), patch.v1));
            wrap_u = wrap_u && same(x_at(patch.u0, patch.v0 + t * (patch.v1 - patch.v0)), x_at(patch.u1, patch.v0 + t * (patch.v1 - patch.v0)));
        }
        const uint32_t su = wrap_u ? nu : nu - 1, sv = wrap_v ? nv : nv - 1;  // intervals
        auto u_of = [&](uint32_t i) { return patch.u0 + (patch.u1 - patch.u0) * double(i) / double(su); };
        auto v_of = [&](uint32_t j) { return patch.v0 + (patch.v1 - patch.v0) * double(j) / double(sv); };
        const uint32_t first = static_cast<uint32_t>(g.nodes.size());
        for (uint32_t i = 0; i < nu; i++) {
            for (uint32_t j = 0; j < nv; j++) {
                Vec x, xu, xv;
                patch.at(u_of(i), v_of(j), x, xu, xv);
                Vec n = cross(xu, xv);
                if (norm(n) == 0.0) {
                    // A degenerate node (a pole): the normal just inside the grid
                    const double u = u_of(i) + 1e-6 * (i + 1 < nu || wrap_u ? u_of(i + 1) - u_of(i) : u_of(i - 1) - u_of(i));
                    Vec y;
                    patch.at(u, v_of(j), y, xu, xv);
                    n = cross(xu, xv);
                }
                g.nodes.push_back(x);
                g.normals.push_back(unit(n));
            }
        }
        for (uint32_t i = 0; i < su; i++) {
            for (uint32_t j = 0; j < sv; j++) {
                const uint32_t i1 = (i + 1) % nu, j1 = (j + 1) % nv;
                g.quads.push_back({first + i * nv + j, first + i1 * nv + j, first + i1 * nv + j1, first + i * nv + j1});
                const double hu = 0.5 * (u_of(i + 1) - u_of(i)), mu = 0.5 * (u_of(i + 1) + u_of(i));
                const double hv = 0.5 * (v_of(j + 1) - v_of(j)), mv = 0.5 * (v_of(j + 1) + v_of(j));
                for (int a = 0; a < 3; a++) {
                    for (int b = 0; b < 3; b++) {
                        Vec x, xu, xv;
                        patch.at(mu + hu * GAUSS_X[a], mv + hv * GAUSS_X[b], x, xu, xv);
                        const Vec n = cross(xu, xv);
                        const double dA = norm(n);
                        g.quad_points.push_back(x);
                        g.quad_weights.push_back(GAUSS_W[a] * GAUSS_W[b] * std::abs(hu * hv) * dA);
                        g.quad_normals.push_back(dA > 0.0 ? mul(1.0 / dA, n) : n);
                    }
                }
            }
        }
    }
    return g;
}

Extraction::Extraction(const Mesh & mesh, const Region & region) : m_mesh(mesh), m_region(region) {
    if (region.dimension() == N_DIM) throw std::logic_error("region::elements: the region is filled.");
    Constants & c = m_constants;
    const bool distributed = mesh.n_global_cells > 0;
    double volume = 0.0;
    for (uint32_t cell = 0; cell < mesh.n_owned(); cell++) volume += double(mesh.h_cell_volume(cell));
    for (size_t i = 0; i < 3; i++) {
        c.lo[i] = i < N_DIM ? std::numeric_limits<double>::max() : 0.0;
        c.hi[i] = i < N_DIM ? std::numeric_limits<double>::lowest() : 0.0;
    }
    for (uint32_t n = 0; n < mesh.n_nodes; n++) {
        for (size_t i = 0; i < N_DIM; i++) {
            c.lo[i] = std::min(c.lo[i], double(mesh.h_node_coords(n, i)));
            c.hi[i] = std::max(c.hi[i], double(mesh.h_node_coords(n, i)));
        }
    }
    double n_cells = double(mesh.n_owned());
    if (distributed) {
        volume = comm::allreduce(volume, comm::Op::SUM);
        n_cells = double(mesh.n_global_cells);
        c.lo = comm::allreduce(c.lo, comm::Op::MIN);
        c.hi = comm::allreduce(c.hi, comm::Op::MAX);
    }
    c.h = std::pow(volume / std::max(n_cells, 1.0), 1.0 / N_DIM);
    for (const auto & f : region.filled()) c.views.push_back(region.host(f));
    c.cells.resize(region.filled().size());
    for (const Piece & p : region.pieces()) {
        for (const auto * masks : {&p.inside, &p.outside}) {
            for (const uint32_t i : *masks) need_cells(mesh, region, i, c.cells);
        }
        if (p.cells >= 0) need_cells(mesh, region, static_cast<uint32_t>(p.cells), c.cells);
    }
}

Elements Extraction::elements() const {
    if (m_region.solution()) throw std::logic_error("region::elements: the region's conditions need levels.");
    return Builder(m_mesh, m_region, m_constants).build();
}

Elements Extraction::elements(const Levels & levels) const {
    return Builder(m_mesh, m_region, m_constants, &levels).build();
}

Elements elements(const Mesh & mesh, const Region & region) { return Extraction(mesh, region).elements(); }

Elements elements(const Mesh & mesh, const Region & region, const Levels & levels) {
    return Extraction(mesh, region).elements(levels);
}

LevelCells level_cells(const Mesh & mesh, const Region & region) {
    LevelCells out;
    for (const Piece & p : region.pieces()) {
        if (cut_from_conditions(region, p)) {
            std::vector<uint32_t> & k = out.conditions.emplace_back();
            for (const uint32_t i : p.carriers) {
                if (is_condition(region, i)) k.push_back(region.filled()[i].first);
            }
        } else if (conditional(region, p)) {
            out.every = true;
        }
    }
    if (!out.conditions.empty()) {
        out.radii.resize(mesh.n_owned());
        for (uint32_t c = 0; c < mesh.n_owned(); c++) out.radii[c] = cell_radius(mesh, c);
    }
    return out;
}

bool cuts_on_device(const Mesh & mesh, const Region & region) {
    if (mesh.curved_geometry || region.dimension() == N_DIM || region.pieces().empty()) return false;
    const auto clips = [&](auto && self, const uint32_t i) -> bool {
        const Filled & f = region.filled()[i];
        if (f.kind == Filled::Kind::SHAPES) return region.bounded();
        if (f.kind == Filled::Kind::CONDITION || f.cells) return true;
        if (f.parts.empty()) return false;
        return std::all_of(f.parts.begin(), f.parts.end(), [&](const uint32_t k) { return self(self, k); });
    };
    return std::all_of(region.pieces().begin(), region.pieces().end(), [&](const Piece & p) {
        return cut_from_conditions(region, p) && p.carriers.size() == 1 &&
               std::all_of(p.inside.begin(), p.inside.end(), [&](const uint32_t i) { return clips(clips, i); }) &&
               std::all_of(p.outside.begin(), p.outside.end(), [&](const uint32_t i) { return clips(clips, i); });
    });
}

std::optional<uint32_t> single_level(const Region & region) {
    if (region.pieces().size() != 1) return std::nullopt;
    const Piece & p = region.pieces()[0];
    if (!cut_from_conditions(region, p) || p.carriers.size() != 1 || !p.inside.empty() || !p.outside.empty() ||
        p.flip) {
        return std::nullopt;
    }
    return region.filled()[p.carriers[0]].first;
}

Measures measures_in_domain(const Mesh & mesh, const Region & region, const std::vector<double> & fractions) {
    Measures out;
    double volume = 0.0, surface = 0.0;
    for (uint32_t c = 0; c < mesh.n_owned(); c++) volume += fractions[c] * double(mesh.h_cell_measure(c));
    const Elements e = elements(mesh, region.surface_in_domain());
    for (size_t k = 0; k < e.size(); k++) {
        for (uint32_t q = e.quad_offsets[k]; q < e.quad_offsets[k + 1]; q++) {
            surface += e.quad_weights[q] * (mesh.axisymmetric ? std::max(e.quad_points[q][1], 0.0) : 1.0);
        }
    }
    if (mesh.n_global_cells > 0) {
        volume = comm::allreduce(volume, comm::Op::SUM);
        surface = comm::allreduce(surface, comm::Op::SUM);
    }
    out.volume = volume;
    out.surface = surface;
    return out;
}

} // namespace region
