/**
 * @file surface_decimate.cpp
 * @brief Quadric-error half-edge collapse (Garland and Heckbert 1997) with
 *        area-weighted transfer of triangle values.
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 */

#include "surface_decimate.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <functional>
#include <queue>
#include <unordered_map>

namespace decimate {

namespace {

using Vec = std::array<double, 3>;

constexpr uint32_t NONE = std::numeric_limits<uint32_t>::max();
// Collapses of equal quadric error (a flat region) take the shortest edge first, for even triangles
constexpr double LENGTH_WEIGHT = 1e-3;
// Planes through boundary edges, normal to the surface, keep the boundary and its corners in place
constexpr double BOUNDARY_WEIGHT = 1e3;
// A collapse may not turn a triangle's normal by more than about 78 degrees, nor leave a sliver
constexpr double MIN_NORMAL_COSINE = 0.2;
constexpr double MIN_QUALITY = 1e-3;
// Points this close, relative to the surface's size, are one point
constexpr double WELD_TOLERANCE = 1e-9;

Vec sub(const Vec & a, const Vec & b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
Vec cross(const Vec & a, const Vec & b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
double dot(const Vec & a, const Vec & b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
double norm2(const Vec & a) { return dot(a, a); }

/** @brief The symmetric 4x4 matrix of a sum of squared distances to planes: its upper triangle. */
struct Quadric {
    std::array<double, 10> a{};
    void add_plane(const Vec & n, const Vec & p, double w) {
        const double d = -dot(n, p);
        const double v[4] = {n[0], n[1], n[2], d};
        size_t k = 0;
        for (size_t i = 0; i < 4; i++) {
            for (size_t j = i; j < 4; j++) a[k++] += w * v[i] * v[j];
        }
    }
    double error(const Vec & p) const {
        const double v[4] = {p[0], p[1], p[2], 1.0};
        double e = 0.0;
        size_t k = 0;
        for (size_t i = 0; i < 4; i++) {
            for (size_t j = i; j < 4; j++) e += (i == j ? 1.0 : 2.0) * a[k++] * v[i] * v[j];
        }
        return e;
    }
    Quadric & operator+=(const Quadric & q) {
        for (size_t k = 0; k < a.size(); k++) a[k] += q.a[k];
        return *this;
    }
};

struct Candidate {
    double cost;
    uint32_t u, v;  // u collapses into v
    uint32_t version_u, version_v;
    bool operator>(const Candidate & o) const {
        if (cost != o.cost) return cost > o.cost;
        return u != o.u ? u > o.u : v > o.v;
    }
};

uint64_t edge_key(uint32_t a, uint32_t b) {
    return (uint64_t(std::min(a, b)) << 32) | uint64_t(std::max(a, b));
}

class Decimator {
  public:
    Decimator(const Surface & s, bool weld) : n_input_triangles(s.n_triangles()) {
        const size_t n = s.n_points();
        std::vector<uint32_t> rep(n);
        std::iota(rep.begin(), rep.end(), 0u);
        if (weld) weld_points(s, rep);
        std::vector<uint32_t> id(n, NONE);
        for (uint32_t i = 0; i < n; i++) {
            if (rep[i] != i) continue;
            id[i] = static_cast<uint32_t>(origin.size());
            origin.push_back(i);
            pos.push_back({s.points[3 * i], s.points[3 * i + 1], s.points[3 * i + 2]});
        }
        for (uint32_t i = 0; i < n; i++) id[i] = id[rep[i]];
        const size_t nv = origin.size();
        incident.resize(nv);
        quadric.resize(nv);
        version.assign(nv, 0);
        removed.assign(nv, 0);
        boundary.assign(nv, 0);
        locked.assign(nv, 0);
        into.assign(nv, NONE);
        members.resize(n_input_triangles);
        for (uint32_t t = 0; t < n_input_triangles; t++) {
            const std::array<uint32_t, 3> v = {id[s.triangles[3 * t]], id[s.triangles[3 * t + 1]], id[s.triangles[3 * t + 2]]};
            if (v[0] == v[1] || v[1] == v[2] || v[0] == v[2]) {
                orphans.push_back({t, v[0]});
                continue;
            }
            tris.push_back(v);
            alive.push_back(1);
            members[tris.size() - 1] = {t};
            for (const uint32_t x : v) incident[x].push_back(static_cast<uint32_t>(tris.size() - 1));
        }
        members.resize(tris.size());
        n_alive = tris.size();

        std::unordered_map<uint64_t, uint32_t> edges;
        for (const auto & t : tris) {
            for (size_t e = 0; e < 3; e++) edges[edge_key(t[e], t[(e + 1) % 3])]++;
        }
        std::vector<uint32_t> boundary_edges(nv, 0);
        for (const auto & t : tris) {
            const Vec normal = cross(sub(pos[t[1]], pos[t[0]]), sub(pos[t[2]], pos[t[0]]));
            const double area2 = std::sqrt(norm2(normal));
            if (area2 > 0.0) {
                const Vec unit = {normal[0] / area2, normal[1] / area2, normal[2] / area2};
                for (const uint32_t x : t) quadric[x].add_plane(unit, pos[t[0]], 0.5 * area2);
            }
            for (size_t e = 0; e < 3; e++) {
                const uint32_t a = t[e], b = t[(e + 1) % 3];
                const uint32_t count = edges.at(edge_key(a, b));
                if (count > 2) locked[a] = locked[b] = 1;
                if (count != 1) continue;
                boundary[a] = boundary[b] = 1;
                boundary_edges[a]++;
                boundary_edges[b]++;
                const Vec along = sub(pos[b], pos[a]);
                const Vec m = cross(along, normal);
                const double length = std::sqrt(norm2(m));
                if (length == 0.0) continue;
                const Vec unit = {m[0] / length, m[1] / length, m[2] / length};
                const double w = BOUNDARY_WEIGHT * norm2(along);
                quadric[a].add_plane(unit, pos[a], w);
                quadric[b].add_plane(unit, pos[a], w);
            }
        }
        // A point where more than two boundary edges meet joins pieces of surface at a point
        for (size_t x = 0; x < nv; x++) {
            if (boundary_edges[x] > 2) locked[x] = 1;
        }
    }

    Result run(uint64_t target) {
        for (uint32_t x = 0; x < pos.size(); x++) push_around(x);
        while (n_alive > target && !heap.empty()) {
            const Candidate c = heap.top();
            heap.pop();
            if (removed[c.u] || removed[c.v] || version[c.u] != c.version_u || version[c.v] != c.version_v) continue;
            collapse(c.u, c.v);
        }
        return result();
    }

  private:
    size_t n_input_triangles;
    std::vector<uint32_t> origin;  // the input point of each working point
    std::vector<Vec> pos;
    std::vector<std::array<uint32_t, 3>> tris;
    std::vector<uint8_t> alive;
    std::vector<std::vector<uint32_t>> incident;  // alive triangles of each point
    std::vector<Quadric> quadric;
    std::vector<uint32_t> version;
    std::vector<uint8_t> removed, boundary, locked;
    std::vector<uint32_t> into;  // the point a removed point collapsed into
    std::vector<std::vector<uint32_t>> members;  // input triangles of each working triangle
    std::vector<std::pair<uint32_t, uint32_t>> orphans;  // input triangles with repeated points, and one of them
    size_t n_alive = 0;
    std::priority_queue<Candidate, std::vector<Candidate>, std::greater<Candidate>> heap;

    static bool has(const std::array<uint32_t, 3> & t, uint32_t x) { return t[0] == x || t[1] == x || t[2] == x; }

    /**
     * @brief Points within WELD_TOLERANCE of the bounding box's diagonal of an earlier point into rep: those
     *        neighboring elements computed apart, to rounding (the cuts of a shared edge from each of its cells).
     */
    static void weld_points(const Surface & s, std::vector<uint32_t> & rep) {
        const size_t n = s.n_points();
        if (n == 0) return;
        Vec lo = {s.points[0], s.points[1], s.points[2]}, hi = lo;
        for (size_t i = 0; i < n; i++) {
            for (size_t d = 0; d < 3; d++) {
                lo[d] = std::min(lo[d], s.points[3 * i + d]);
                hi[d] = std::max(hi[d], s.points[3 * i + d]);
            }
        }
        const double tolerance = WELD_TOLERANCE * std::sqrt(norm2(sub(hi, lo)));
        const auto at = [&](size_t i) { return Vec{s.points[3 * i], s.points[3 * i + 1], s.points[3 * i + 2]}; };
        if (tolerance == 0.0) {
            for (size_t i = 1; i < n; i++) rep[i] = 0;
            return;
        }
        using Bin = std::array<int64_t, 3>;
        struct Hash {
            size_t operator()(const Bin & b) const {
                const auto u = [](int64_t x) { return static_cast<uint64_t>(x); };
                return std::hash<uint64_t>()(u(b[0]) * 73856093u ^ u(b[1]) * 19349663u ^ u(b[2]) * 83492791u);
            }
        };
        std::unordered_map<Bin, std::vector<uint32_t>, Hash> bins;
        const auto bin_of = [&](const Vec & p) {
            Bin b;
            for (size_t d = 0; d < 3; d++) b[d] = static_cast<int64_t>(std::floor((p[d] - lo[d]) / tolerance));
            return b;
        };
        for (uint32_t i = 0; i < n; i++) {
            const Vec p = at(i);
            const Bin b = bin_of(p);
            uint32_t found = NONE;
            for (int64_t dx = -1; dx <= 1 && found == NONE; dx++) {
                for (int64_t dy = -1; dy <= 1 && found == NONE; dy++) {
                    for (int64_t dz = -1; dz <= 1 && found == NONE; dz++) {
                        const auto it = bins.find({b[0] + dx, b[1] + dy, b[2] + dz});
                        if (it == bins.end()) continue;
                        for (const uint32_t j : it->second) {
                            if (norm2(sub(at(j), p)) <= tolerance * tolerance) {
                                found = j;
                                break;
                            }
                        }
                    }
                }
            }
            if (found == NONE) {
                bins[b].push_back(i);
            } else {
                rep[i] = found;
            }
        }
    }

    std::vector<uint32_t> neighbors(uint32_t x) const {
        std::vector<uint32_t> out;
        for (const uint32_t t : incident[x]) {
            for (const uint32_t y : tris[t]) {
                if (y != x) out.push_back(y);
            }
        }
        std::sort(out.begin(), out.end());
        out.erase(std::unique(out.begin(), out.end()), out.end());
        return out;
    }

    void push(uint32_t u, uint32_t v) {
        if (locked[u]) return;
        const Quadric & a = quadric[u];
        Quadric q = quadric[v];
        q += a;
        const double length2 = norm2(sub(pos[u], pos[v]));
        heap.push({q.error(pos[v]) + LENGTH_WEIGHT * length2 * length2, u, v, version[u], version[v]});
    }

    void push_around(uint32_t x) {
        for (const uint32_t y : neighbors(x)) {
            push(x, y);
            push(y, x);
        }
    }

    /** @brief The triangles a collapse of u into v removes, each with the triangle its members go to; empty if none may. */
    bool plan(uint32_t u, uint32_t v, std::vector<std::pair<uint32_t, uint32_t>> & gone) const {
        gone.clear();
        std::vector<uint32_t> opposite;
        for (const uint32_t t : incident[u]) {
            if (!has(tris[t], v)) continue;
            for (const uint32_t w : tris[t]) {
                if (w != u && w != v) opposite.push_back(w);
            }
            gone.push_back({t, NONE});
        }
        if (gone.empty()) return false;
        const bool boundary_edge = gone.size() == 1;
        if (boundary[u] && !(boundary[v] && boundary_edge)) return false;
        // Link condition: u and v share no neighbor but the points opposite the edge
        std::vector<uint32_t> common;
        const std::vector<uint32_t> nu = neighbors(u), nv = neighbors(v);
        std::set_intersection(nu.begin(), nu.end(), nv.begin(), nv.end(), std::back_inserter(common));
        std::sort(opposite.begin(), opposite.end());
        if (common != opposite) return false;
        for (auto & [t, to] : gone) {
            const uint32_t w = tris[t][0] != u && tris[t][0] != v ? tris[t][0] : tris[t][1] != u && tris[t][1] != v ? tris[t][1] : tris[t][2];
            for (const uint32_t x : {u, v}) {
                for (const uint32_t r : incident[x]) {
                    if (to == NONE && has(tris[r], w) && !has(tris[r], x == u ? v : u)) to = r;
                }
            }
            if (to == NONE) return false;
        }
        const Vec & p = pos[v];
        for (const uint32_t t : incident[u]) {
            if (has(tris[t], v)) continue;
            Vec a = pos[tris[t][0]], b = pos[tris[t][1]], c = pos[tris[t][2]];
            const Vec before = cross(sub(b, a), sub(c, a));
            (tris[t][0] == u ? a : tris[t][1] == u ? b : c) = p;
            const Vec after = cross(sub(b, a), sub(c, a));
            const double longest = std::max({norm2(sub(b, a)), norm2(sub(c, b)), norm2(sub(a, c))});
            const double area2 = std::sqrt(norm2(after));
            if (area2 <= MIN_QUALITY * longest) return false;
            const double size = std::sqrt(norm2(before));
            if (size > 0.0 && dot(before, after) <= MIN_NORMAL_COSINE * size * area2) return false;
        }
        return true;
    }

    void collapse(uint32_t u, uint32_t v) {
        std::vector<std::pair<uint32_t, uint32_t>> gone;
        if (!plan(u, v, gone)) return;
        for (const auto & [t, to] : gone) {
            alive[t] = 0;
            n_alive--;
            members[to].insert(members[to].end(), members[t].begin(), members[t].end());
            members[t].clear();
            for (const uint32_t x : tris[t]) {
                auto & list = incident[x];
                list.erase(std::remove(list.begin(), list.end(), t), list.end());
            }
        }
        for (const uint32_t t : incident[u]) {
            for (uint32_t & x : tris[t]) {
                if (x == u) x = v;
            }
            incident[v].push_back(t);
        }
        incident[u].clear();
        quadric[v] += quadric[u];
        removed[u] = 1;
        into[u] = v;
        version[u]++;
        version[v]++;
        for (const uint32_t y : neighbors(v)) version[y]++;
        for (const uint32_t y : neighbors(v)) push_around(y);
    }

    uint32_t resolve(uint32_t x) const {
        while (removed[x]) x = into[x];
        return x;
    }

    Result result() const {
        Result r;
        std::vector<uint32_t> out_point(pos.size(), NONE), out_triangle(tris.size(), NONE);
        for (uint32_t t = 0; t < tris.size(); t++) {
            if (!alive[t]) continue;
            out_triangle[t] = static_cast<uint32_t>(r.surface.triangles.size() / 3);
            for (const uint32_t x : tris[t]) {
                if (out_point[x] == NONE) {
                    out_point[x] = static_cast<uint32_t>(r.point_of.size());
                    r.point_of.push_back(origin[x]);
                    for (const double c : pos[x]) r.surface.points.push_back(c);
                }
                r.surface.triangles.push_back(out_point[x]);
            }
        }
        std::vector<std::vector<uint32_t>> lists(r.surface.n_triangles());
        for (uint32_t t = 0; t < tris.size(); t++) {
            if (alive[t]) lists[out_triangle[t]] = members[t];
        }
        for (const auto & [t, x] : orphans) {
            const uint32_t y = resolve(x);
            if (!incident[y].empty()) lists[out_triangle[incident[y].front()]].push_back(t);
        }
        for (auto & list : lists) {
            std::sort(list.begin(), list.end());
            r.members.insert(r.members.end(), list.begin(), list.end());
            r.member_offsets.push_back(r.members.size());
        }
        return r;
    }
};

}  // namespace

Result decimate(const Surface & s, uint64_t target, bool weld) {
    Decimator d(s, weld);
    return d.run(target);
}

std::vector<double> areas(const Surface & s) {
    std::vector<double> out(s.n_triangles());
    for (size_t t = 0; t < out.size(); t++) {
        Vec p[3];
        for (size_t k = 0; k < 3; k++) {
            const size_t i = s.triangles[3 * t + k];
            p[k] = {s.points[3 * i], s.points[3 * i + 1], s.points[3 * i + 2]};
        }
        out[t] = 0.5 * std::sqrt(norm2(cross(sub(p[1], p[0]), sub(p[2], p[0]))));
    }
    return out;
}

}  // namespace decimate
