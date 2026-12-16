/**
 * @file surface_decimate_test.cpp
 * @brief Decimation of surfaces for viewing: within budget, boundaries and topology kept, every input triangle
 *        accounted for once, points kept exact.
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <numbers>
#include <numeric>
#include <vector>

#include "surface_decimate.h"

namespace {

/** @brief The unit square split into n x n quads, each two triangles; points duplicated per quad if split. */
decimate::Surface square(uint32_t n, bool split = false) {
    decimate::Surface s;
    const auto point = [&](uint32_t i, uint32_t j) {
        s.points.insert(s.points.end(), {double(i) / n, double(j) / n, 0.0});
        return static_cast<uint32_t>(s.points.size() / 3 - 1);
    };
    std::vector<uint32_t> id;
    if (!split) {
        for (uint32_t j = 0; j <= n; j++) {
            for (uint32_t i = 0; i <= n; i++) id.push_back(point(i, j));
        }
    }
    for (uint32_t j = 0; j < n; j++) {
        for (uint32_t i = 0; i < n; i++) {
            uint32_t a, b, c, d;
            if (split) {
                a = point(i, j), b = point(i + 1, j), c = point(i + 1, j + 1), d = point(i, j + 1);
            } else {
                a = id[j * (n + 1) + i], b = id[j * (n + 1) + i + 1], c = id[(j + 1) * (n + 1) + i + 1],
                d = id[(j + 1) * (n + 1) + i];
            }
            s.triangles.insert(s.triangles.end(), {a, b, c, a, c, d});
        }
    }
    return s;
}

/** @brief A unit sphere: an octahedron's faces subdivided k times, projected. */
decimate::Surface sphere(int k) {
    decimate::Surface s;
    s.points = {1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1};
    s.triangles = {0, 2, 4, 2, 1, 4, 1, 3, 4, 3, 0, 4, 2, 0, 5, 1, 2, 5, 3, 1, 5, 0, 3, 5};
    for (int level = 0; level < k; level++) {
        std::map<std::pair<uint32_t, uint32_t>, uint32_t> middle;
        const auto mid = [&](uint32_t a, uint32_t b) {
            const auto key = std::minmax(a, b);
            if (const auto it = middle.find(key); it != middle.end()) return it->second;
            double p[3], r = 0.0;
            for (size_t d = 0; d < 3; d++) {
                p[d] = 0.5 * (s.points[3 * a + d] + s.points[3 * b + d]);
                r += p[d] * p[d];
            }
            for (double & x : p) s.points.push_back(x / std::sqrt(r));
            return middle[key] = static_cast<uint32_t>(s.points.size() / 3 - 1);
        };
        std::vector<uint32_t> finer;
        for (size_t t = 0; t < s.n_triangles(); t++) {
            const uint32_t a = s.triangles[3 * t], b = s.triangles[3 * t + 1], c = s.triangles[3 * t + 2];
            const uint32_t ab = mid(a, b), bc = mid(b, c), ca = mid(c, a);
            finer.insert(finer.end(), {a, ab, ca, ab, b, bc, ca, bc, c, ab, bc, ca});
        }
        s.triangles = finer;
    }
    return s;
}

double total(const std::vector<double> & v) { return std::accumulate(v.begin(), v.end(), 0.0); }

/** @brief Every input triangle is in exactly one output triangle, and each output point is the input point it names. */
void expect_accounted(const decimate::Surface & in, const decimate::Result & r) {
    ASSERT_EQ(r.member_offsets.size(), r.surface.n_triangles() + 1);
    std::vector<int> seen(in.n_triangles(), 0);
    for (const uint32_t t : r.members) seen[t]++;
    for (size_t t = 0; t < seen.size(); t++) EXPECT_EQ(seen[t], 1) << "input triangle " << t;
    ASSERT_EQ(r.point_of.size(), r.surface.n_points());
    for (size_t p = 0; p < r.point_of.size(); p++) {
        for (size_t d = 0; d < 3; d++) EXPECT_EQ(r.surface.points[3 * p + d], in.points[3 * r.point_of[p] + d]);
    }
}

}  // namespace

TEST(SurfaceDecimateTest, FlatSquareKeepsItsOutlineWithinBudget) {
    const decimate::Surface s = square(40);
    const decimate::Result r = decimate::decimate(s, 200, true);
    EXPECT_LE(r.surface.n_triangles(), 200u);
    EXPECT_GT(r.surface.n_triangles(), 100u);
    expect_accounted(s, r);
    // The outline is kept, so the decimated square covers the square, unfolded
    EXPECT_NEAR(total(decimate::areas(r.surface)), 1.0, 1e-12);
    for (size_t t = 0; t < r.surface.n_triangles(); t++) {
        const uint32_t * v = &r.surface.triangles[3 * t];
        const double * a = &r.surface.points[3 * v[0]], * b = &r.surface.points[3 * v[1]], * c = &r.surface.points[3 * v[2]];
        EXPECT_GT((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]), 0.0) << "triangle " << t << " folded";
    }
}

TEST(SurfaceDecimateTest, ClosedSurfaceStaysClosedAndNearTheInput) {
    const decimate::Surface s = sphere(5);  // 8192 triangles
    const decimate::Result r = decimate::decimate(s, 500, true);
    EXPECT_LE(r.surface.n_triangles(), 500u);
    expect_accounted(s, r);
    std::map<std::pair<uint32_t, uint32_t>, int> edges;
    for (size_t t = 0; t < r.surface.n_triangles(); t++) {
        for (size_t e = 0; e < 3; e++) edges[std::minmax(r.surface.triangles[3 * t + e], r.surface.triangles[3 * t + (e + 1) % 3])]++;
    }
    for (const auto & [edge, n] : edges) EXPECT_EQ(n, 2);
    // Euler characteristic of a sphere
    EXPECT_EQ(int64_t(r.surface.n_points()) - int64_t(edges.size()) + int64_t(r.surface.n_triangles()), 2);
    EXPECT_NEAR(total(decimate::areas(r.surface)), 4.0 * std::numbers::pi, 0.05 * 4.0 * std::numbers::pi);
}

TEST(SurfaceDecimateTest, CoincidentPointsAreWeldedOnlyWhenAsked) {
    const decimate::Surface s = square(10, true);
    const decimate::Result welded = decimate::decimate(s, 20, true);
    EXPECT_LE(welded.surface.n_triangles(), 20u);
    expect_accounted(s, welded);
    // Unwelded, each quad is a piece of its own, which may shrink to a triangle but not vanish
    const decimate::Result apart = decimate::decimate(s, 20, false);
    EXPECT_EQ(apart.surface.n_triangles(), 100u);
    expect_accounted(s, apart);
}
