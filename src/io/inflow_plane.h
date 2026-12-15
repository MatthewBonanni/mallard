/**
 * @file inflow_plane.h
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Plane files: the solution on a uniform grid on a plane normal to a
 *        coordinate axis at one time, written by a [[probes]] entry of type
 *        "plane" with format "planes" and read by precursor inflows.
 * @version 0.1
 * @date 2026-12-02
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#ifndef INFLOW_PLANE_H
#define INFLOW_PLANE_H

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace inflow_plane {

/** @brief Schema name and version in each file's first line. */
inline constexpr const char * SCHEMA = "mallard-inflow-plane";
inline constexpr int VERSION = 1;
/** @brief Extension of plane files. */
inline constexpr const char * EXTENSION = ".plane";

/**
 * @brief A uniform grid on a plane normal to axis `normal` at `position`:
 *        n[d] points from lo[d] to hi[d], both included, along the transverse
 *        axes axes[d] (ascending); the point (i_0, i_1) is number i_0 n[1] + i_1.
 *        Two dimensions have one transverse axis (n[1] = 1).
 */
struct Grid {
    uint32_t dim = 3;
    uint32_t normal = 0;
    double position = 0.0;
    std::array<uint32_t, 2> axes = {1, 2};
    std::array<uint32_t, 2> n = {1, 1};
    std::array<double, 2> lo = {0.0, 0.0}, hi = {0.0, 0.0};

    uint32_t transverse() const { return dim - 1; }
    uint64_t points() const { return uint64_t(n[0]) * n[1]; }
    /** @brief Coordinate along transverse direction d of grid index i. */
    double coordinate(uint32_t d, uint32_t i) const;
    /** @brief Whether two grids are the same points (to round-off of their extents). */
    bool same(const Grid & other) const;
};

/** @brief One plane: where and when it was sampled, and the values of each field at each point. */
struct Plane {
    uint64_t step = 0;
    double time = 0.0;
    Grid grid;
    std::vector<std::string> fields;
    std::vector<double> values;  // (point, field)
};

/** @brief The file of output number index in directory dir. */
std::string file_name(const std::string & dir, uint64_t index);

/** @brief Writes a plane file (under partial_name, then renamed). */
void write(const std::string & file, const Plane & plane);

/** @brief Reads a plane file; with header_only, values stays empty. Throws std::runtime_error naming the file. */
Plane read(const std::string & file, bool header_only = false);

/** @brief The plane files of directory dir, in the order of their names (empty if there is none). */
std::vector<std::string> list(const std::string & dir);

} // namespace inflow_plane

#endif // INFLOW_PLANE_H
