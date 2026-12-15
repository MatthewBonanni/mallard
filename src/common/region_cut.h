/**
 * @file region_cut.h
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief A surface (2D: curve) cut from conditions' linear levels in a
 *        cell and clipped, on the host or the device: its quadrature points
 *        as region::elements gives them, bit for bit (the same double
 *        arithmetic in the same order, without contraction).
 * @version 0.1
 * @date 2026-11-18
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#ifndef REGION_CUT_H
#define REGION_CUT_H

#include <cstdint>

#include <Kokkos_Core.hpp>
#include "common_typedef.h"

namespace region::cut {

constexpr uint32_t MAX_CELL_NODES = 8;

/**
 * @brief Whether the point (x, y) comes before (u, v) in the order of atan2: angles in (-pi, pi], -pi only for
 *        y = -0 and x < 0. Exact arithmetic, so that the host and the device order alike.
 */
KOKKOS_INLINE_FUNCTION bool angle_before(const double y, const double x, const double v, const double u) {
    const auto group = [](const double b, const double a) {
        if (b == 0.0 && a < 0.0) return Kokkos::signbit(b) ? 0 : 4;
        return b < 0.0 ? 1 : b == 0.0 ? 2 : 3;
    };
    const int g = group(y, x), h = group(v, u);
    if (g != h) return g < h;
    return (g == 1 || g == 3) && x * v - y * u > 0.0;
}

/**
 * @brief Sorts the first n items with less(a, b), as libstdc++'s std::sort does a range this short (an insertion
 *        sort that first tries the front): the same order on the host and the device.
 */
template <typename T, typename Less>
KOKKOS_INLINE_FUNCTION void insertion_sort(T * items, const uint32_t n, const Less & less) {
    for (uint32_t i = 1; i < n; i++) {
        T v = items[i];
        if (less(v, items[0])) {
            for (uint32_t j = i; j > 0; j--) items[j] = items[j - 1];
            items[0] = v;
            continue;
        }
        uint32_t j = i;
        while (less(v, items[j - 1])) {
            items[j] = items[j - 1];
            j--;
        }
        items[j] = v;
    }
}

struct Vec {
    double x[3] = {0.0, 0.0, 0.0};
};

KOKKOS_INLINE_FUNCTION Vec add(const Vec & a, const Vec & b) { return {{a.x[0] + b.x[0], a.x[1] + b.x[1], a.x[2] + b.x[2]}}; }
KOKKOS_INLINE_FUNCTION Vec sub(const Vec & a, const Vec & b) { return {{a.x[0] - b.x[0], a.x[1] - b.x[1], a.x[2] - b.x[2]}}; }
KOKKOS_INLINE_FUNCTION Vec mul(const double s, const Vec & a) { return {{s * a.x[0], s * a.x[1], s * a.x[2]}}; }
KOKKOS_INLINE_FUNCTION double dot(const Vec & a, const Vec & b) { return a.x[0] * b.x[0] + a.x[1] * b.x[1] + a.x[2] * b.x[2]; }
KOKKOS_INLINE_FUNCTION Vec cross(const Vec & a, const Vec & b) {
    return {{a.x[1] * b.x[2] - a.x[2] * b.x[1], a.x[2] * b.x[0] - a.x[0] * b.x[2], a.x[0] * b.x[1] - a.x[1] * b.x[0]}};
}
KOKKOS_INLINE_FUNCTION double norm(const Vec & a) { return Kokkos::sqrt(dot(a, a)); }
KOKKOS_INLINE_FUNCTION Vec unit(const Vec & a) {
    const double n = norm(a);
    return n > 0.0 ? mul(1.0 / n, a) : Vec{};
}
KOKKOS_INLINE_FUNCTION Vec lerp(const Vec & a, const Vec & b, const double t) { return add(a, mul(t, sub(b, a))); }
KOKKOS_INLINE_FUNCTION double max(const double a, const double b) { return a < b ? b : a; }

/**
 * @brief Orders the n vertices of a planar polygon by index, counterclockwise about its normal n, from their
 *        angles about their mean (region_mesh.cpp: order_about).
 */
struct AngleAbout {
    const Vec * v;
    Vec c, e1, e2;
    KOKKOS_INLINE_FUNCTION AngleAbout(const Vec * vertices, const uint32_t count, const Vec & n) : v(vertices) {
        for (uint32_t i = 0; i < count; i++) c = add(c, mul(1.0 / double(count), v[i]));
        e1 = unit(sub(v[0], c));
        e2 = cross(n, e1);
    }
    KOKKOS_INLINE_FUNCTION bool operator()(const uint32_t a, const uint32_t b) const {
        const Vec p = sub(v[a], c), q = sub(v[b], c);
        return angle_before(dot(p, e2), dot(p, e1), dot(q, e2), dot(q, e1));
    }
};

/** @brief The local nodes of each face of a 3D cell of n nodes, as cell_local_faces lists them (-1 ends a face). */
KOKKOS_INLINE_FUNCTION int8_t local_face_node(const uint32_t n, const uint32_t f, const uint32_t k) {
    constexpr int8_t tet[4][4] = {{0, 2, 1, -1}, {0, 1, 3, -1}, {0, 3, 2, -1}, {1, 2, 3, -1}};
    constexpr int8_t pyramid[5][4] = {{0, 3, 2, 1}, {0, 1, 4, -1}, {1, 2, 4, -1}, {2, 3, 4, -1}, {3, 0, 4, -1}};
    constexpr int8_t prism[5][4] = {{0, 2, 1, -1}, {3, 4, 5, -1}, {0, 1, 4, 3}, {1, 2, 5, 4}, {2, 0, 3, 5}};
    constexpr int8_t hex[6][4] = {{0, 3, 2, 1}, {4, 5, 6, 7}, {0, 1, 5, 4}, {1, 2, 6, 5}, {2, 3, 7, 6}, {3, 0, 4, 7}};
    if (k >= 4) return -1;
    switch (n) {
        case 4: return f < 4 ? tet[f][k] : -1;
        case 5: return f < 5 ? pyramid[f][k] : -1;
        case 6: return f < 5 ? prism[f][k] : -1;
        case 8: return f < 6 ? hex[f][k] : -1;
        default: return -1;
    }
}

/** @brief Most vertices a cut polygon keeps through its clips (more: the cell is left to the host). */
constexpr uint32_t MAX_POLYGON = 16;

/** @brief A vertex of a cut: its position and the level of the piece's carrier there. */
struct Vertex {
    Vec x;
    double phi = 0.0;
};

KOKKOS_INLINE_FUNCTION Vertex lerp(const Vertex & a, const Vertex & b, const double t) {
    return {lerp(a.x, b.x, t), a.phi + t * (b.phi - a.phi)};
}

struct Polygon {
    Vertex v[MAX_POLYGON];
    uint32_t n = 0;
    bool overflow = false;
    KOKKOS_INLINE_FUNCTION void push(const Vertex & x) {
        if (n < MAX_POLYGON) {
            v[n++] = x;
        } else {
            overflow = true;
        }
    }
};

/** @brief Where s changes sign along pq (region_mesh.cpp: crossing, regula falsi from the linear guess). */
template <typename S>
KOKKOS_INLINE_FUNCTION Vertex crossing(const Vertex & p, const Vertex & q, const double a, const double b, const S & s) {
    double t0 = 0.0, t1 = 1.0, f0 = a, f1 = b, t = a / (a - b);
    const double small = 1e-13 * (Kokkos::fabs(a) + Kokkos::fabs(b));
    for (int side = 0, it = 0; it < 60 && t1 - t0 > 1e-15; it++) {
        t = (t0 * f1 - t1 * f0) / (f1 - f0);
        const double f = s(lerp(p.x, q.x, t));
        if (Kokkos::fabs(f) <= small) break;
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

/** @brief The part of a polygon (or segment, or point) where s is negative (region_mesh.cpp: clip). */
template <typename S>
KOKKOS_INLINE_FUNCTION void clip(const Polygon & poly, const S & s, Polygon & out) {
    out.n = 0;
    out.overflow = poly.overflow;
    if (poly.n <= 2) {
        if (poly.n == 1) {
            if (s(poly.v[0].x) < 0.0) out.push(poly.v[0]);
            return;
        }
        if (poly.n == 0) return;
        const double a = s(poly.v[0].x), b = s(poly.v[1].x);
        if (a >= 0.0 && b >= 0.0) return;
        if (a < 0.0 && b < 0.0) {
            out.push(poly.v[0]);
            out.push(poly.v[1]);
            return;
        }
        const Vertex m = crossing(poly.v[0], poly.v[1], a, b, s);
        out.push(a < 0.0 ? poly.v[0] : m);
        out.push(a < 0.0 ? m : poly.v[1]);
        return;
    }
    for (uint32_t i = 0; i < poly.n; i++) {
        const Vertex & p = poly.v[i];
        const Vertex & q = poly.v[(i + 1) % poly.n];
        const double a = s(p.x), b = s(q.x);
        if (a < 0.0) out.push(p);
        if ((a < 0.0) != (b < 0.0)) out.push(crossing(p, q, a, b, s));
    }
}

/** @brief Gradient of the linear function with values phi at the simplex's vertices (region_mesh.cpp: gradient). */
KOKKOS_INLINE_FUNCTION Vec gradient(const Vertex * s) {
    if constexpr (N_DIM == 2) {
        const Vec e1 = sub(s[1].x, s[0].x), e2 = sub(s[2].x, s[0].x);
        const double det = e1.x[0] * e2.x[1] - e1.x[1] * e2.x[0];
        const double d1 = s[1].phi - s[0].phi, d2 = s[2].phi - s[0].phi;
        return {{(d1 * e2.x[1] - d2 * e1.x[1]) / det, (d2 * e1.x[0] - d1 * e2.x[0]) / det, 0.0}};
    } else {
        const Vec e1 = sub(s[1].x, s[0].x), e2 = sub(s[2].x, s[0].x), e3 = sub(s[3].x, s[0].x);
        const double det = dot(e1, cross(e2, e3));
        const double d1 = s[1].phi - s[0].phi, d2 = s[2].phi - s[0].phi, d3 = s[3].phi - s[0].phi;
        return mul(1.0 / det, add(add(mul(d1, cross(e2, e3)), mul(d2, cross(e3, e1))), mul(d3, cross(e1, e2))));
    }
}

/** @brief A polygon's vertices ordered counterclockwise about n (region_mesh.cpp: order_about). */
KOKKOS_INLINE_FUNCTION void order_about(Polygon & poly, const Vec & n) {
    if (poly.n < 3) return;
    Vec x[MAX_POLYGON];
    uint32_t order[MAX_POLYGON];
    for (uint32_t i = 0; i < poly.n; i++) {
        x[i] = poly.v[i].x;
        order[i] = i;
    }
    insertion_sort(order, poly.n, AngleAbout(x, poly.n, n));
    Vertex sorted[MAX_POLYGON];
    for (uint32_t i = 0; i < poly.n; i++) sorted[i] = poly.v[order[i]];
    for (uint32_t i = 0; i < poly.n; i++) poly.v[i] = sorted[i];
}

/**
 * @brief Emits the quadrature points (x, w, n) of a flat element with vertices v and normal n (region_mesh.cpp:
 *        emit, measure_of then default_quadrature), its normals reversed if flip. Returns how many it emitted.
 */
template <typename Emit>
KOKKOS_INLINE_FUNCTION uint32_t emit_element(const Polygon & poly, const Vec & direction, const bool flip,
                                             const Emit & emit) {
    const uint32_t n = poly.n;
    const auto at = [&](const uint32_t i) -> const Vec & { return poly.v[i].x; };
    double measure = 1.0;
    if (n == 2) {
        measure = norm(sub(at(1), at(0)));
    } else if (n > 2) {
        Vec area;
        for (uint32_t i = 1; i + 1 < n; i++) area = add(area, cross(sub(at(i), at(0)), sub(at(i + 1), at(0))));
        measure = 0.5 * norm(area);
    }
    if (!(measure > 0.0)) return 0;
    const Vec normal = flip ? mul(-1.0, direction) : direction;
    uint32_t n_out = 0;
    if (n == 1) {
        emit(at(0), 1.0, normal);
        return 1;
    }
    if (n == 2) {
        const double gauss_x[3] = {-0.7745966692414834, 0.0, 0.7745966692414834};
        const double gauss_w[3] = {5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0};
        const double length = norm(sub(at(1), at(0)));
        for (int q = 0; q < 3; q++) emit(lerp(at(0), at(1), 0.5 * (1.0 + gauss_x[q])), 0.5 * gauss_w[q] * length, normal);
        return 3;
    }
    const double rt = Kokkos::sqrt(15.0);
    const double a1 = (6.0 - rt) / 21.0, a2 = (6.0 + rt) / 21.0;
    const double w0 = 9.0 / 40.0, w1 = (155.0 - rt) / 1200.0, w2 = (155.0 + rt) / 1200.0;
    const double rule[7][4] = {{1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, w0},
                               {a1, a1, 1.0 - 2.0 * a1, w1},
                               {a1, 1.0 - 2.0 * a1, a1, w1},
                               {1.0 - 2.0 * a1, a1, a1, w1},
                               {a2, a2, 1.0 - 2.0 * a2, w2},
                               {a2, 1.0 - 2.0 * a2, a2, w2},
                               {1.0 - 2.0 * a2, a2, a2, w2}};
    for (uint32_t i = 1; i + 1 < n; i++) {
        const double area = 0.5 * norm(cross(sub(at(i), at(0)), sub(at(i + 1), at(0))));
        for (int q = 0; q < 7; q++) {
            const double * b = rule[q];
            emit(add(add(mul(b[0], at(0)), mul(b[1], at(i))), mul(b[2], at(i + 1))), b[3] * area, normal);
            n_out++;
        }
    }
    return n_out;
}

/**
 * @brief A step of a filled region's inside in postfix order: a leaf (shapes, nodes [a, a + b), inside where their
 *        distance is negative; condition a, where its level is; column a of whole cells, where its fraction exceeds
 *        1/2) or a boolean of the two before it.
 */
struct ClipOp {
    enum Kind : uint8_t { SHAPES, CONDITION, CELLS, UNION, INTERSECTION, DIFFERENCE };
    uint8_t kind = SHAPES;
    uint32_t a = 0, b = 0;
};

/**
 * @brief A region a piece is clipped by (region_mesh.cpp: level): the distance of its shapes, its condition's level,
 *        or -1 inside and 1 outside, times sign (1: the piece keeps its inside, -1: its outside).
 */
struct Clip {
    enum Kind : uint8_t { DISTANCE, LEVEL, INDICATOR };
    uint8_t kind = DISTANCE;
    uint32_t first_op = 0, n_ops = 0;
    double sign = 1.0;
};

/** @brief A piece cut from the level of one condition (its column of the levels), clipped, its normals reversed if flip. */
struct Piece {
    uint32_t carrier = 0;
    uint32_t first_clip = 0, n_clips = 0;
    bool flip = false;
};

/**
 * @brief Emits the quadrature points (x, w, n) of a piece in a straight cell, as region::elements cuts a piece cut
 *        from one condition alone: nodes (z = 0 in 2D) and centroid xc of the cell, and levels with
 *        value(k, d), the condition k's level [value, gradient] there, carrier(k, x), its level at x, and
 *        clip(j, x), the piece's j-th clipping level (negative where it keeps). Returns how many points it emitted,
 *        or false in ok if a polygon outgrew MAX_POLYGON.
 */
template <typename Levels, typename Emit>
KOKKOS_INLINE_FUNCTION uint32_t piece_cut(const Vec * nodes, const uint32_t n_nodes, const Vec & xc, const Piece & piece,
                                          const Levels & levels, const Emit & emit, bool & ok) {
    // A level that keeps its sign over a sphere around the cell (region_mesh.cpp: off_conditions)
    const uint32_t level = piece.carrier;
    double radius = 0.0;
    for (uint32_t i = 0; i < n_nodes; i++) radius = max(radius, norm(sub(nodes[i], xc)));
    double slope = 0.0;
    for (int d = 0; d < N_DIM; d++) slope += levels.value(level, 1 + d) * levels.value(level, 1 + d);
    if (Kokkos::fabs(levels.value(level, 0)) > 1.01 * Kokkos::sqrt(slope) * radius) return 0;
    uint32_t n_out = 0;
    const auto simplex = [&](const Vec * s) {
        constexpr int S = N_DIM + 1;
        Vec center;
        for (int i = 0; i < S; i++) center = add(center, mul(1.0 / double(S), s[i]));
        double r = 0.0;
        for (int i = 0; i < S; i++) r = max(r, norm(sub(s[i], center)));
        Vertex v[S];
        for (int i = 0; i < S; i++) {
            const double g = levels.carrier(level, s[i]);
            v[i] = {s[i], Kokkos::fabs(g) < 1e-12 * r ? 0.0 : g};
        }
        Polygon poly;
        for (int i = 0; i < S; i++) {
            for (int j = i + 1; j < S; j++) {
                const double a = v[i].phi, b = v[j].phi;
                if ((a < 0.0) != (b < 0.0)) poly.push(lerp(v[i], v[j], a / (a - b)));
            }
        }
        if (poly.n == 0) return;
        const Vec direction = unit(gradient(v));
        if constexpr (N_DIM == 3) {
            order_about(poly, direction);
        } else if (poly.n == 2) {
            const Vec t = sub(poly.v[1].x, poly.v[0].x);
            if (t.x[1] * direction.x[0] - t.x[0] * direction.x[1] < 0.0) {
                const Vertex swap = poly.v[0];
                poly.v[0] = poly.v[1];
                poly.v[1] = swap;
            }
        }
        // region_mesh.cpp: clipped, the regions it keeps the inside of first
        for (uint32_t j = 0; j < piece.n_clips && poly.n > 0; j++) {
            Polygon kept;
            clip(poly, [&](const Vec & x) { return levels.clip(piece.first_clip + j, x); }, kept);
            poly = kept;
        }
        if (poly.overflow) ok = false;
        if (poly.n == 0 || !ok) return;
        n_out += emit_element(poly, direction, piece.flip, emit);
    };
    // The cell's simplices (region_mesh.cpp: simplices; mesh_3d.cpp: cell_tetrahedra)
    if constexpr (N_DIM == 2) {
        for (uint32_t k = 1; k + 1 < n_nodes; k++) {
            const Vec s[3] = {nodes[0], nodes[k], nodes[k + 1]};
            simplex(s);
        }
    } else {
        Vec o;
        for (uint32_t k = 0; k < n_nodes; k++) {
            for (int i = 0; i < 3; i++) o.x[i] += nodes[k].x[i];
        }
        for (int i = 0; i < 3; i++) o.x[i] /= static_cast<double>(n_nodes);
        for (uint32_t f = 0; local_face_node(n_nodes, f, 0) >= 0; f++) {
            uint32_t n = 0;
            while (n < 4 && local_face_node(n_nodes, f, n) >= 0) n++;
            const auto node = [&](const uint32_t k) { return nodes[static_cast<uint32_t>(local_face_node(n_nodes, f, k))]; };
            if (n == 3) {
                const Vec s[4] = {o, node(0), node(1), node(2)};
                simplex(s);
                continue;
            }
            Vec c;
            for (uint32_t k = 0; k < n; k++) {
                for (int i = 0; i < 3; i++) c.x[i] += node(k).x[i];
            }
            for (int i = 0; i < 3; i++) c.x[i] /= static_cast<double>(n);
            for (uint32_t k = 0; k < n; k++) {
                const Vec s[4] = {o, c, node(k), node((k + 1) % n)};
                simplex(s);
            }
        }
    }
    return n_out;
}

} // namespace region::cut

#endif // REGION_CUT_H
