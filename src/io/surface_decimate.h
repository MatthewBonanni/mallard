/**
 * @file surface_decimate.h
 * @brief Decimation of a triangulated surface to a target triangle count, for
 *        viewing: half-edge collapses ordered by quadric error, so the points
 *        kept are points of the input (their values exact), and each output
 *        triangle stands for a set of input triangles whose values it averages
 *        by area. Open boundaries and corners are kept.
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 */

#ifndef SURFACE_DECIMATE_H
#define SURFACE_DECIMATE_H

#include <cstdint>
#include <vector>

namespace decimate {

/** @brief A triangulated surface: x, y, z of each point and three point indices per triangle. */
struct Surface {
    std::vector<double> points;
    std::vector<uint32_t> triangles;
    size_t n_points() const { return points.size() / 3; }
    size_t n_triangles() const { return triangles.size() / 3; }
};

/** @brief A decimated surface and where it comes from. */
struct Result {
    Surface surface;
    std::vector<uint32_t> point_of;              ///< the input point each output point is
    std::vector<uint64_t> member_offsets{0};     ///< output triangle t stands for members[member_offsets[t], ...[t + 1])
    std::vector<uint32_t> members;               ///< input triangles, each in exactly one output triangle
};

/**
 * @brief Collapses edges of s, least quadric error first, until at most target
 *        triangles are left or no collapse keeps the surface valid: no folded
 *        or degenerate triangle, no change of topology, boundary points moved
 *        only along the boundary, points on non-manifold edges kept. Points
 *        that coincide are merged first when weld is set. Deterministic.
 */
Result decimate(const Surface & s, uint64_t target, bool weld);

/** @brief The area of each triangle of s. */
std::vector<double> areas(const Surface & s);

}  // namespace decimate

#endif  // SURFACE_DECIMATE_H
