/**
 * @file probe_geometry.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Geometry of [[probes]]: points and curves, with transforms.
 * @version 0.1
 * @date 2026-10-15
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include "probe_geometry.h"

#include <tuple>

#include "region.h"
#include "region_mesh.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <fstream>
#include <functional>
#include <memory>
#include <numbers>
#include <sstream>

#include "expression.h"
#include "input.h"
#include "provenance.h"

namespace probe {

namespace {

constexpr double DEG = std::numbers::pi / 180.0;

Vec3 add(const Vec3 & a, const Vec3 & b) { return {a[0] + b[0], a[1] + b[1], a[2] + b[2]}; }
Vec3 sub(const Vec3 & a, const Vec3 & b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
Vec3 mul(double s, const Vec3 & a) { return {s * a[0], s * a[1], s * a[2]}; }
double dot(const Vec3 & a, const Vec3 & b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
double norm(const Vec3 & a) { return std::sqrt(dot(a, a)); }
Vec3 cross(const Vec3 & a, const Vec3 & b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}

Vec3 unit(const Vec3 & a, const std::string & what) {
    const double n = norm(a);
    if (!(n > 0.0)) throw InputError(what + " must not be zero.");
    return mul(1.0 / n, a);
}

/** @brief A vector of N_DIM numbers (z = 0 in 2D); full names it in errors. */
Vec3 as_vector(const Input & v, const std::string & full, const Dimension & dimension = dim::length) {
    if (!v.is_array() || v.as_array().size() != N_DIM) {
        throw InputError(full + " must have " + std::to_string(N_DIM) + " components.");
    }
    Vec3 x = {0.0, 0.0, 0.0};
    for (size_t d = 0; d < N_DIM; d++) x[d] = as_double(v.as_array()[d], full, dimension);
    return x;
}

/** @brief Records for the key catalog how a geometry reads its key name: type, dimension, and whether it must be set. */
void use(const Input & entry, const std::string & name, const std::string & type, const Dimension & dimension,
         const bool required = true) {
    entry.as_table().record_use(name, KeyUse{type, dimension, "", required, ""});
}

/** @brief Records for the key catalog what the array key name of a probe of key holds under its type (record_shape). */
void shape(const Input & entry, const std::string & name, const std::string & key, const std::string & s) {
    const auto & entries = entry.as_table().unobserved();
    const auto type = entries.find("type");
    record_shape(key + "." + name, type != entries.end() && type->second.is_string() ? type->second.as_string() : "", s);
}

Vec3 read_vector(const Input & entry, const std::string & name, const std::string & key,
                 const Dimension & dimension = dim::length) {
    use(entry, name, "array", dimension);
    shape(entry, name, key, dimension.same_as(dim::none) ? "direction" : "point");
    if (!entry.contains(name)) throw InputError(key + ": " + name + " not specified.");
    return as_vector(entry.at(name), key + "." + name, dimension);
}

double read_number(const Input & entry, const std::string & name, const std::string & key,
                   const Dimension & dimension) {
    use(entry, name, "number", dimension);
    if (!entry.contains(name)) throw InputError(key + ": " + name + " not specified.");
    return as_double(entry.at(name), key + "." + name, dimension);
}

uint64_t read_count(const Input & entry, const std::string & name, const std::string & key, uint64_t min) {
    const uint64_t n = find_value<uint64_t>(entry, name);
    if (n < min) throw InputError(key + "." + name + " must be at least " + std::to_string(min) + ".");
    return n;
}

Point to_point(const Vec3 & x) {
    Point p;
    for (size_t d = 0; d < N_DIM; d++) p[d] = x[d];
    return p;
}

/**
 * @brief A parametric piece of a curve, x(s) with derivative dx(s), sampled
 *        at the parameters s (monotonic). A closed piece ends where it
 *        starts, so its last parameter adds no node.
 */
struct Piece {
    std::function<Vec3(double)> x, dx;
    std::vector<double> s;
    bool closed = false;
    bool straight = false;
};

std::vector<double> linspace(double a, double b, uint64_t n) {
    std::vector<double> s(n);
    for (uint64_t i = 0; i < n; i++) s[i] = a + (b - a) * static_cast<double>(i) / static_cast<double>(n - 1);
    return s;
}

/** @brief 2D: the unit normal to the right of a curve run along its tangent t (reversed if backward). */
Vec3 curve_normal(const Vec3 & t, bool backward) {
    const double l = norm(t);
    if (!(l > 0.0)) return {0.0, 0.0, 0.0};
    const double sign = backward ? -1.0 : 1.0;
    return {sign * t[1] / l, -sign * t[0] / l, 0.0};
}

/**
 * @brief Add one curve made of consecutive pieces (each starting where the
 *        previous one ends): nodes, arc lengths, the polyline and three Gauss
 *        points per element (exact for polynomials of degree 5 along straight
 *        elements).
 */
void add_curve(Geometry & g, const std::vector<Piece> & pieces, const Transform & T, const bool native) {
    if (native) {
        // Each piece over its whole parameter range, as s in [0, 1] along the curve
        Curve curve;
        for (const Piece & piece : pieces) {
            const double a = piece.s.front(), b = piece.s.back();
            curve.pieces.push_back({[x = piece.x, T, a, b](double s) { return T.point(x(a + s * (b - a))); },
                                    [dx = piece.dx, T, a, b](double s) { return mul(b - a, T.vector(dx(a + s * (b - a)))); },
                                    piece.straight});
        }
        curve.closed = pieces.size() == 1 && pieces[0].closed;
        g.curves.push_back(std::move(curve));
        return;
    }
    static const double XI[3] = {-std::sqrt(0.6), 0.0, std::sqrt(0.6)};
    static const double W[3] = {5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0};
    std::vector<uint32_t> line;
    double length = 0.0;
    for (size_t k = 0; k < pieces.size(); k++) {
        const Piece & piece = pieces[k];
        const size_t n = piece.s.size();
        for (size_t i = (k == 0 ? 0 : 1); i < n; i++) {
            if (i > 0) {
                const double a = piece.s[i - 1], b = piece.s[i], half = 0.5 * (b - a), mid = 0.5 * (a + b);
                for (int q = 0; q < 3; q++) {
                    const double s = mid + half * XI[q];
                    const Vec3 t = T.vector(piece.dx(s));
                    const double w = W[q] * std::fabs(half) * norm(t);
                    g.quad_points.push_back(to_point(T.point(piece.x(s))));
                    g.quad_weights.push_back(w);
                    if (N_DIM == 2) g.quad_normals.push_back(to_point(curve_normal(t, b < a)));
                    length += w;
                }
            }
            if (piece.closed && i == n - 1) {
                line.push_back(line.front());
                continue;
            }
            line.push_back(static_cast<uint32_t>(g.nodes.size()));
            g.nodes.push_back(to_point(T.point(piece.x(piece.s[i]))));
            g.arc_length.push_back(length);
            if (N_DIM == 2) {
                const bool backward = n > 1 && piece.s[n - 1] < piece.s[0];
                g.normals.push_back(to_point(curve_normal(T.vector(piece.dx(piece.s[i])), backward)));
            }
        }
    }
    g.polylines.push_back(std::move(line));
}

Piece segment(const Vec3 & a, const Vec3 & b, uint64_t n) {
    const Vec3 d = sub(b, a);
    return Piece{[a, d](double s) { return add(a, mul(s, d)); }, [d](double) { return d; }, linspace(0.0, 1.0, n), false,
                 true};
}

/**
 * @brief Unit vectors (e1, e2) normal to the vector `name` of the entry (the
 *        x-y plane in 2D), e1 along `reference` projected (default: the axis
 *        least aligned with the vector), so that (e1, e2, n) is right-handed.
 */
std::pair<Vec3, Vec3> circle_frame(const Input & entry, const std::string & key,
                                   const std::string & name = "normal") {
    if constexpr (N_DIM == 2) {
        return {Vec3{1.0, 0.0, 0.0}, Vec3{0.0, 1.0, 0.0}};
    } else {
        const Vec3 n = unit(read_vector(entry, name, key, dim::none), key + "." + name);
        Vec3 a;
        if (contains_optional(entry, "reference")) {
            a = read_vector(entry, "reference", key, dim::none);
        } else {
            const int d = (std::fabs(n[0]) <= std::fabs(n[1]) && std::fabs(n[0]) <= std::fabs(n[2])) ? 0
                          : (std::fabs(n[1]) <= std::fabs(n[2]))                                    ? 1
                                                                                                      : 2;
            a = {0.0, 0.0, 0.0};
            a[static_cast<size_t>(d)] = 1.0;
        }
        const Vec3 e1 = unit(sub(a, mul(dot(a, n), n)), key + ".reference (in the circle's plane)");
        return {e1, cross(n, e1)};
    }
}

/** @brief An expression of the curve parameter s, or of the surface parameters u and v. */
class ParameterExpression {
    public:
        ParameterExpression(const std::string & text, const std::string & what, std::size_t line, bool surface = false)
            : e(what, line, text, surface ? std::vector<std::string>{"u", "v"} : std::vector<std::string>{"s"}),
              two_parameters(surface) {}
        double operator()(double a, double b = 0.0) const {
            const double p[2] = {a, b};
            return e.value({p, two_parameters ? 2u : 1u});
        }
        /** @brief Derivative with respect to the first (k = 0) or second parameter. */
        double derivative(double a, double b = 0.0, int k = 0) const {
            const double p[2] = {a, b};
            return e.derivative(static_cast<size_t>(k), {p, two_parameters ? 2u : 1u});
        }

    private:
        Expression e;
        bool two_parameters;
};

/**
 * @brief Add a resampled surface (3D): its grid's nodes with unit normals, its
 *        quadrilaterals over them, and their Gauss points (region_mesh's).
 */
void add_grid_nodes(Geometry & g, const region::Grid & grid) {
    g.dim = 2;
    const uint32_t first = static_cast<uint32_t>(g.nodes.size());
    for (size_t i = 0; i < grid.nodes.size(); i++) {
        g.nodes.push_back(to_point(grid.nodes[i]));
        g.normals.push_back(to_point(grid.normals[i]));
    }
    if (g.polygon_offsets.empty()) g.polygon_offsets.push_back(0);
    for (const auto & q : grid.quads) {
        for (const uint32_t k : q) g.polygon_vertices.push_back(first + k);
        g.polygon_offsets.push_back(g.polygon_vertices.size());
    }
    for (size_t i = 0; i < grid.quad_points.size(); i++) {
        g.quad_points.push_back(to_point(grid.quad_points[i]));
        g.quad_weights.push_back(grid.quad_weights[i]);
        g.quad_normals.push_back(to_point(grid.quad_normals[i]));
    }
}

/** @brief [n_u, n_v] of a surface entry, each at least min. */
std::pair<uint64_t, uint64_t> read_counts(const Input & entry, const std::string & key, uint64_t min_u,
                                          uint64_t min_v) {
    const std::string full = key + ".n_points";
    use(entry, "n_points", "array", dim::none);
    shape(entry, "n_points", key, "[2]");
    if (!entry.contains("n_points") || !entry.at("n_points").is_array() || entry.at("n_points").as_array().size() != 2) {
        throw InputError(full + " must be [n_u, n_v].");
    }
    const auto & a = entry.at("n_points").as_array();
    const uint64_t nu = static_cast<uint64_t>(a[0].as_integer()), nv = static_cast<uint64_t>(a[1].as_integer());
    if (nu < min_u || nv < min_v) {
        throw InputError(full + " must be at least [" + std::to_string(min_u) + ", " + std::to_string(min_v) + "].");
    }
    return {nu, nv};
}

/**
 * @brief The nodes of a plane entry: a uniform grid between the corners start and end, which share
 *        the coordinate of one axis (the normal), with n_points ([n_1, n_2] in 3D) points along the
 *        others, ends included; translated by the transform, which may do nothing else.
 */
std::vector<Vec3> plane_nodes(const Input & entry, const std::string & key, const Transform & T,
                              inflow_plane::Grid & grid) {
    const Vec3 a = T.point(read_vector(entry, "start", key)), b = T.point(read_vector(entry, "end", key));
    for (size_t r = 0; r < 3; r++) {
        for (size_t c = 0; c < 3; c++) {
            if (T.A[r][c] != (r == c ? 1.0 : 0.0)) {
                throw InputError(Diagnostic{.key = key,
                                            .message = "is a plane normal to a coordinate axis, which scale and "
                                                       "rotate would tilt",
                                            .fix = "Remove scale and rotate; translate moves the plane",
                                            .docs = "docs/guide/probes.md#planes-for-precursor-inflows"});
            }
        }
    }
    std::vector<uint32_t> along, normal;
    for (uint32_t d = 0; d < N_DIM; d++) (a[d] == b[d] ? normal : along).push_back(d);
    if (normal.size() != 1) {
        throw InputError(Diagnostic{.key = key + ".end",
                                    .line = line_of(entry, "end"),
                                    .message = "must share exactly one coordinate with start, the plane's position "
                                               "along its normal axis, and differ in the others",
                                    .fix = N_DIM == 3 ? "E.g. start = [4.0, -1.0, 0.0], end = [4.0, 1.0, 3.0] for a "
                                                        "plane at x = 4"
                                                      : "E.g. start = [4.0, -1.0], end = [4.0, 1.0] for a line at x = 4",
                                    .docs = "docs/guide/probes.md#planes-for-precursor-inflows"});
    }
    grid.dim = N_DIM;
    grid.normal = normal[0];
    grid.position = a[normal[0]];
    const std::string full = key + ".n_points";
    std::vector<uint64_t> n;
    use(entry, "n_points", N_DIM == 2 ? "integer" : "array", dim::none);
    if (N_DIM == 3) shape(entry, "n_points", key, "[2]");
    if (N_DIM == 2 && entry.contains("n_points") && !entry.at("n_points").is_array()) {
        n.push_back(read_count(entry, "n_points", key, 2));
    } else {
        if (!entry.contains("n_points") || !entry.at("n_points").is_array() ||
            entry.at("n_points").as_array().size() != N_DIM - 1) {
            throw InputError(full + (N_DIM == 3 ? " must be [n_1, n_2], the points along the plane's two axes."
                                                : " must be the number of points along the line."));
        }
        for (const auto & v : entry.at("n_points").as_array()) n.push_back(static_cast<uint64_t>(v.as_integer()));
    }
    for (size_t d = 0; d < along.size(); d++) {
        if (n[d] < 2 || n[d] > (1u << 20)) throw InputError(full + " must be from 2 to 2^20 along each axis.");
        grid.axes[d] = along[d];
        grid.n[d] = static_cast<uint32_t>(n[d]);
        grid.lo[d] = std::min(a[along[d]], b[along[d]]);
        grid.hi[d] = std::max(a[along[d]], b[along[d]]);
    }
    std::vector<Vec3> nodes;
    for (uint32_t i0 = 0; i0 < grid.n[0]; i0++) {
        for (uint32_t i1 = 0; i1 < grid.n[1]; i1++) {
            Vec3 x = {0.0, 0.0, 0.0};
            x[grid.normal] = grid.position;
            x[grid.axes[0]] = grid.coordinate(0, i0);
            if (N_DIM == 3) x[grid.axes[1]] = grid.coordinate(1, i1);
            nodes.push_back(x);
        }
    }
    return nodes;
}

/** @brief A parametric surface entry x(u, v) under the transform, on its grid. */
region::Grid parametric_grid(const Input & entry, const std::string & key, const Transform & T) {
    std::vector<std::shared_ptr<ParameterExpression>> f;
    for (size_t d = 0; d < 3; d++) {
        const std::string name(1, "xyz"[d]);
        if (!entry.contains(name)) throw InputError(key + ": " + name + " (an expression of u and v) not specified.");
        f.push_back(std::make_shared<ParameterExpression>(find_value<std::string>(entry, name), key + "." + name,
                                                         line_of(entry, name), true));
    }
    auto range = [&](const char * name) {
        use(entry, name, "array", dim::none, false);
        if (!entry.contains(name)) return std::pair{0.0, 1.0};
        const Input & r = entry.at(name);
        if (!r.is_array() || r.as_array().size() != 2) throw InputError(key + "." + name + " must be [a, b].");
        return std::pair{as_double(r.as_array()[0], key + "." + name, dim::none),
                         as_double(r.as_array()[1], key + "." + name, dim::none)};
    };
    region::SurfacePatch patch;
    std::tie(patch.u0, patch.u1) = range("u_range");
    std::tie(patch.v0, patch.v1) = range("v_range");
    patch.at = [f, T](double u, double v, Vec3 & x, Vec3 & xu, Vec3 & xv) {
        x = T.point(Vec3{(*f[0])(u, v), (*f[1])(u, v), (*f[2])(u, v)});
        xu = T.vector(Vec3{f[0]->derivative(u, v, 0), f[1]->derivative(u, v, 0), f[2]->derivative(u, v, 0)});
        xv = T.vector(Vec3{f[0]->derivative(u, v, 1), f[1]->derivative(u, v, 1), f[2]->derivative(u, v, 1)});
    };
    const auto [nu, nv] = read_counts(entry, key, 2, 2);
    return region::sample_grid({patch}, static_cast<uint32_t>(nu), static_cast<uint32_t>(nv));
}

} // namespace

Geometry grid_geometry(const region::Grid & grid) {
    Geometry g;
    add_grid_nodes(g, grid);
    return g;
}

Geometry clip(const Geometry & g, const std::vector<uint8_t> & keep, const std::vector<uint8_t> & keep_quad) {
    constexpr uint32_t DROPPED = std::numeric_limits<uint32_t>::max();
    Geometry c;
    c.dim = g.dim;
    c.type = g.type;
    c.revolved = g.revolved;
    std::vector<uint32_t> index(g.nodes.size(), DROPPED);
    for (size_t i = 0; i < g.nodes.size(); i++) {
        if (!keep[i]) continue;
        index[i] = static_cast<uint32_t>(c.nodes.size());
        c.nodes.push_back(g.nodes[i]);
        if (!g.arc_length.empty()) c.arc_length.push_back(g.arc_length[i]);
        if (!g.normals.empty()) c.normals.push_back(g.normals[i]);
        if (!g.node_weights.empty()) c.node_weights.push_back(g.node_weights[i]);
    }
    for (const auto & line : g.polylines) {
        const bool closed = line.size() > 2 && line.front() == line.back();
        std::vector<uint32_t> order = line;
        const auto dropped = std::find_if(line.begin(), line.end(), [&](uint32_t k) { return index[k] == DROPPED; });
        if (closed && dropped != line.end()) {
            order.assign(dropped, line.end() - 1);
            order.insert(order.end(), line.begin(), dropped + 1);
        }
        std::vector<uint32_t> run;
        for (size_t k = 0; k <= order.size(); k++) {
            if (k < order.size() && index[order[k]] != DROPPED) {
                run.push_back(index[order[k]]);
                continue;
            }
            if (run.size() >= 2) c.polylines.push_back(run);
            run.clear();
        }
    }
    for (size_t i = 0; i < g.quad_points.size(); i++) {
        if (!keep_quad[i]) continue;
        c.quad_points.push_back(g.quad_points[i]);
        c.quad_weights.push_back(g.quad_weights[i]);
        if (!g.quad_normals.empty()) c.quad_normals.push_back(g.quad_normals[i]);
    }
    if (!g.polygon_offsets.empty()) {
        c.vertices = g.vertices;
        c.polygon_offsets.push_back(0);
        for (size_t k = 0; k + 1 < g.polygon_offsets.size(); k++) {
            const auto first = g.polygon_vertices.begin() + static_cast<std::ptrdiff_t>(g.polygon_offsets[k]);
            const auto last = g.polygon_vertices.begin() + static_cast<std::ptrdiff_t>(g.polygon_offsets[k + 1]);
            // With vertices, polygon k is sample k; without, its vertices are nodes
            if (!g.vertices.empty()) {
                if (!keep[k]) continue;
                c.polygon_vertices.insert(c.polygon_vertices.end(), first, last);
            } else {
                if (std::any_of(first, last, [&](uint32_t v) { return index[v] == DROPPED; })) continue;
                for (auto v = first; v != last; ++v) c.polygon_vertices.push_back(index[*v]);
            }
            c.polygon_offsets.push_back(c.polygon_vertices.size());
        }
    }
    return c;
}

Vec3 Transform::point(const Vec3 & x) const { return add(vector(x), t); }

Vec3 Transform::vector(const Vec3 & v) const { return {dot(A[0], v), dot(A[1], v), dot(A[2], v)}; }

std::array<Vec3, 3> read_rotation(const Input & v, const std::string & rkey) {
    std::array<Vec3, 3> R = Transform().A;
    Vec3 axis = {0.0, 0.0, 1.0};
    double angle = 0.0;
    if (N_DIM == 3 && v.is_table() && v.contains("axes")) {
        // The rotated x, y, z axes in world coordinates: the columns of R
        const Input & axes = v.at("axes");
        if (!axes.is_array() || axes.as_array().size() != 3) throw InputError(rkey + ".axes must list 3 axes.");
        for (size_t j = 0; j < 3; j++) {
            const Vec3 e = as_vector(axes.as_array()[j], rkey + ".axes", dim::none);
            for (size_t i = 0; i < 3; i++) R[i][j] = e[i];
        }
        for (size_t i = 0; i < 3; i++) {
            for (size_t j = 0; j < 3; j++) {
                const double d = R[0][i] * R[0][j] + R[1][i] * R[1][j] + R[2][i] * R[2][j];
                if (std::fabs(d - (i == j ? 1.0 : 0.0)) > 1e-9) throw InputError(rkey + ".axes must be orthonormal.");
            }
        }
        const Vec3 x = {R[0][0], R[1][0], R[2][0]}, y = {R[0][1], R[1][1], R[2][1]}, z = {R[0][2], R[1][2], R[2][2]};
        if (dot(cross(x, y), z) < 0.0) throw InputError(rkey + ".axes must be right-handed.");
    } else {
        if (N_DIM == 2 && !v.is_table()) {
            angle = as_double(v, rkey, dim::angle_degrees) * DEG;
        } else {
            if (!v.is_table()) {
                throw InputError(rkey + " must be a table {axis = [...], angle = degrees} or {axes = [...]}.");
            }
            angle = read_number(v, "angle", rkey, dim::angle_degrees) * DEG;
            if (N_DIM == 3) axis = unit(read_vector(v, "axis", rkey, dim::none), rkey + ".axis");
        }
        // Rodrigues: R = cos I + sin [axis]x + (1 - cos) axis axis^T
        const double c = std::cos(angle), sn = std::sin(angle);
        const Vec3 & k = axis;
        R = {Vec3{c + k[0] * k[0] * (1 - c), k[0] * k[1] * (1 - c) - k[2] * sn, k[0] * k[2] * (1 - c) + k[1] * sn},
             Vec3{k[1] * k[0] * (1 - c) + k[2] * sn, c + k[1] * k[1] * (1 - c), k[1] * k[2] * (1 - c) - k[0] * sn},
             Vec3{k[2] * k[0] * (1 - c) - k[1] * sn, k[2] * k[1] * (1 - c) + k[0] * sn, c + k[2] * k[2] * (1 - c)}};
    }
    return R;
}

Transform Transform::read(const Input & entry, const std::string & key) {
    Transform T;
    Vec3 s = {1.0, 1.0, 1.0};
    if (contains_optional(entry, "scale")) {
        const Input & v = entry.at("scale");
        if (v.is_array()) {
            s = read_vector(entry, "scale", key, dim::none);
            if (N_DIM == 2) s[2] = 1.0;
        } else {
            s.fill(as_double(v, key + ".scale", dim::none));
        }
        for (double f : s) {
            if (!(f > 0.0)) throw InputError(key + ".scale must be positive.");
        }
    }
    std::array<Vec3, 3> R = T.A;
    if (entry.contains("rotate")) R = read_rotation(entry.at("rotate"), key + ".rotate");
    for (size_t i = 0; i < 3; i++) {
        for (size_t j = 0; j < 3; j++) T.A[i][j] = R[i][j] * s[j];
    }
    // About the pivot: x -> A (x - pivot) + pivot + translate
    record_with(key + ".pivot", {{"rotate", ""}, {"scale", ""}});
    if ((entry.contains("rotate") || entry.contains("scale")) && contains_optional(entry, "pivot")) {
        const Vec3 pivot = read_vector(entry, "pivot", key);
        T.t = sub(pivot, T.vector(pivot));
    }
    if (contains_optional(entry, "translate")) T.t = add(T.t, read_vector(entry, "translate", key));
    return T;
}

std::vector<Point> read_points(const std::string & file, const std::string & key) {
    std::ifstream in(file);
    if (!in.good()) throw InputError(key + ": could not open " + file + ".");
    provenance::read_file("probe_points", file);
    std::vector<Point> points;
    std::string line;
    uint64_t row = 0;
    while (std::getline(in, line)) {
        row++;
        line = line.substr(0, line.find('#'));
        for (char & c : line) {
            if (c == ',' || c == ';' || c == '\t' || c == '\r') c = ' ';
        }
        std::istringstream ss(line);
        std::vector<double> values;
        std::string token;
        bool numeric = true;
        while (ss >> token) {
            try {
                size_t used = 0;
                values.push_back(std::stod(token, &used));
                numeric = numeric && used == token.size();
            } catch (const std::exception &) {
                numeric = false;
            }
        }
        if (values.empty() && numeric) continue;
        if (!numeric) {
            if (points.empty()) continue;  // a header
            throw InputError(key + ": " + file + " row " + std::to_string(row) + " is not a list of numbers.");
        }
        if (values.size() < N_DIM) {
            throw InputError(key + ": " + file + " row " + std::to_string(row) + " has fewer than " +
                             std::to_string(N_DIM) + " coordinates.");
        }
        Point p;
        for (size_t d = 0; d < N_DIM; d++) p[d] = values[d];
        points.push_back(p);
    }
    if (points.empty()) throw InputError(key + ": " + file + " holds no points.");
    return points;
}

Geometry make_geometry(const Input & entry, const std::string & key) {
    const std::optional<std::string> given =
        find_optional<std::string>(entry, "type", "point or line, from point or start and end");
    std::string type = given.value_or("");
    std::vector<std::string> types = {"point", "points", "line", "polyline", "circle", "arc", "curve", "cut_plane", "plane"};
    if (N_DIM == 3) types.push_back("surface");
    record_options(key + ".type", types);
    if (!given) {
        const bool point = entry.contains("point");
        const bool line = entry.contains("start") || entry.contains("end");
        if (point == line) throw InputError(key + ": give a type, or either point or start, end and n_points.");
        type = point ? "point" : "line";
    }
    const Transform T = Transform::read(entry, key);
    Geometry g;
    g.type = type;
    // Curves: n_points samples, or one per cell they cross (only the ends of each piece's parameters here)
    bool native = false;
    auto count = [&](const uint64_t min) -> uint64_t {
        if (entry.contains("n_points") && entry.at("n_points").is_string()) {
            const std::string n = find_value<std::string>(entry, "n_points");
            if (n != "cells") {
                throw InputError(Diagnostic{.key = key + ".n_points",
                                            .line = line_of(entry, "n_points"),
                                            .message = "= \"" + n + "\" is not a number of points or \"cells\"",
                                            .fix = "Give a number, e.g. n_points = 100, or n_points = \"cells\" for "
                                                   "one sample per cell the curve crosses",
                                            .docs = "docs/guide/probes.md#curves-on-their-cells"});
            }
            native = true;
            return 2;
        }
        return read_count(entry, "n_points", key, min);
    };
    auto add_points = [&](const std::vector<Vec3> & points) {
        g.dim = 0;
        for (const auto & x : points) {
            g.nodes.push_back(to_point(T.point(x)));
            g.quad_points.push_back(g.nodes.back());
            g.quad_weights.push_back(1.0);
        }
    };
    if (type == "point") {
        add_points({read_vector(entry, "point", key)});
    } else if (type == "points") {
        std::vector<Vec3> points;
        use(entry, "points", "array", dim::length, !entry.contains("points_file"));  // or points_file
        shape(entry, "points", key, "points");
        use(entry, "points_file", "string", dim::none, false);
        const bool listed = entry.contains("points"), from_file = entry.contains("points_file");
        if (listed == from_file) throw InputError(key + ": give either points or points_file.");
        if (listed) {
            const Input & list = entry.at("points");
            if (!list.is_array() || list.as_array().empty()) throw InputError(key + ".points must be a list of points.");
            for (size_t i = 0; i < list.as_array().size(); i++) {
                points.push_back(as_vector(list.as_array()[i], key + ".points[" + std::to_string(i) + "]"));
            }
        } else {
            for (const auto & p : read_points(find_value<std::string>(entry, "points_file"), key)) {
                Vec3 x = {0.0, 0.0, 0.0};
                for (size_t d = 0; d < N_DIM; d++) x[d] = p[d];
                points.push_back(x);
            }
        }
        add_points(points);
    } else if (type == "line") {
        g.dim = 1;
        const Piece piece = segment(read_vector(entry, "start", key), read_vector(entry, "end", key), count(2));
        add_curve(g, {piece}, T, native);
    } else if (type == "polyline") {
        g.dim = 1;
        use(entry, "vertices", "array", dim::length);
        shape(entry, "vertices", key, "points");
        if (!entry.contains("vertices") || !entry.at("vertices").is_array() ||
            entry.at("vertices").as_array().size() < 2) {
            throw InputError(key + ".vertices must list at least 2 points.");
        }
        const auto & list = entry.at("vertices").as_array();
        std::vector<Vec3> v;
        for (size_t i = 0; i < list.size(); i++) {
            v.push_back(as_vector(list[i], key + ".vertices[" + std::to_string(i) + "]"));
        }
        const uint64_t n = count(2);
        std::vector<Piece> pieces;
        for (size_t i = 0; i + 1 < v.size(); i++) pieces.push_back(segment(v[i], v[i + 1], n));
        add_curve(g, pieces, T, native);
    } else if (type == "circle" || type == "arc") {
        g.dim = 1;
        const Vec3 c = read_vector(entry, "center", key);
        const double r = read_number(entry, "radius", key, dim::length);
        if (!(r > 0.0)) throw InputError(key + ".radius must be positive.");
        const auto [e1, e2] = circle_frame(entry, key);
        Piece piece{[c, r, e1, e2](double a) { return add(c, add(mul(r * std::cos(a), e1), mul(r * std::sin(a), e2))); },
                    [r, e1, e2](double a) { return add(mul(-r * std::sin(a), e1), mul(r * std::cos(a), e2)); },
                    {}};
        if (type == "circle") {
            const uint64_t n = count(3);
            piece.s = linspace(0.0, 2.0 * std::numbers::pi, native ? 2 : n + 1);
            piece.closed = true;
        } else {
            use(entry, "angles", "array", dim::angle_degrees);
            shape(entry, "angles", key, "[2]");
            const Input & angles = entry.contains("angles") ? entry.at("angles") : Input();
            if (!angles.is_array() || angles.as_array().size() != 2) {
                throw InputError(key + ".angles must be [start, end] in degrees.");
            }
            const double a0 = as_double(angles.as_array()[0], key + ".angles", dim::angle_degrees) * DEG;
            const double a1 = as_double(angles.as_array()[1], key + ".angles", dim::angle_degrees) * DEG;
            if (a0 == a1) throw InputError(key + ".angles must differ.");
            piece.s = linspace(a0, a1, count(2));
        }
        add_curve(g, {piece}, T, native);
    } else if (type == "curve") {
        g.dim = 1;
        std::vector<std::shared_ptr<ParameterExpression>> f;
        for (size_t d = 0; d < N_DIM; d++) {
            const std::string name(1, "xyz"[d]);
            if (!entry.contains(name)) throw InputError(key + ": " + name + " (an expression of s) not specified.");
            f.push_back(std::make_shared<ParameterExpression>(find_value<std::string>(entry, name), key + "." + name,
                                                             line_of(entry, name)));
        }
        double s0 = 0.0, s1 = 1.0;
        use(entry, "s_range", "array", dim::none, false);
        if (entry.contains("s_range")) {
            const Input & range = entry.at("s_range");
            if (!range.is_array() || range.as_array().size() != 2) throw InputError(key + ".s_range must be [s0, s1].");
            s0 = as_double(range.as_array()[0], key + ".s_range", dim::none);
            s1 = as_double(range.as_array()[1], key + ".s_range", dim::none);
        }
        if (!(s1 > s0)) throw InputError(key + ".s_range must be increasing.");
        Piece piece{[f](double s) {
                        Vec3 x = {0.0, 0.0, 0.0};
                        for (size_t d = 0; d < f.size(); d++) x[d] = (*f[d])(s);
                        return x;
                    },
                    [f](double s) {
                        Vec3 x = {0.0, 0.0, 0.0};
                        for (size_t d = 0; d < f.size(); d++) x[d] = f[d]->derivative(s);
                        return x;
                    },
                    linspace(s0, s1, count(2))};
        add_curve(g, {piece}, T, native);
    } else if (type == "plane") {
        add_points(plane_nodes(entry, key, T, g.plane.emplace()));
    } else if (N_DIM == 3 && type == "surface") {
        add_grid_nodes(g, parametric_grid(entry, key, T));
    } else if (type == "sphere" || type == "cylinder" || type == "cone" || type == "rectangle" || type == "disk") {
        throw InputError(key + ".type = \"" + type + "\": surfaces are regions; give region = {type = \"" + type +
                         "\", ...}" + (type == "rectangle" || type == "disk" ? "" : " with filled = false") +
                         " (n_points samples it on a grid). See docs/guide/probes.md#region-probes.");
    } else {
        throw InputError(key + ".type = \"" + type + "\" is not one of: point, points, line, polyline, circle, " +
                         "arc, curve, plane" + (N_DIM == 3 ? ", surface" : "") + ", cut_plane.");
    }
    return g;
}

} // namespace probe
