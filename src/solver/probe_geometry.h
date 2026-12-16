/**
 * @file probe_geometry.h
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Geometry of [[probes]]: points and curves, with transforms.
 * @version 0.1
 * @date 2026-10-15
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#ifndef PROBE_GEOMETRY_H
#define PROBE_GEOMETRY_H

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "input.h"
#include "region_mesh.h"
#include "inflow_plane.h"

#include "common_typedef.h"

namespace kexpr {
class Program;
}

namespace probe {

using Vec3 = std::array<double, 3>;
using Point = std::array<double, N_DIM>;

/**
 * @brief Affine map x -> A x + t with A = R S, as the regions of #317 take
 *        it: scale (a number or one factor per axis), then rotate (2D: an
 *        angle in degrees; 3D: {axis, angle} or {axes}), both about `pivot`,
 *        then translate.
 */
struct Transform {
    std::array<Vec3, 3> A = {Vec3{1.0, 0.0, 0.0}, Vec3{0.0, 1.0, 0.0}, Vec3{0.0, 0.0, 1.0}};
    Vec3 t = {0.0, 0.0, 0.0};

    Vec3 point(const Vec3 & x) const;
    Vec3 vector(const Vec3 & v) const;
};

/**
 * @brief The transform keys of a [[probes]] entry, whose translate components and rotate angle may be
 *        expressions of t, the time in seconds: a rigid motion.
 */
class Placement {
    public:
        static Placement read(const Input & entry, const std::string & key);
        bool moving() const;
        /** @brief The transform at time t. */
        Transform at(double t) const;
        /** @brief The rigid map from where the transform places a point at t = 0 to where it places it at t. */
        Transform motion(double t) const;
        struct Rotation;

    private:
        Vec3 s = {1.0, 1.0, 1.0};
        std::shared_ptr<const Rotation> rotation;
        std::optional<Vec3> pivot, translate;
        std::array<std::shared_ptr<const kexpr::Program>, 3> translate_t;
        Vec3 translation(double t) const;
};

/**
 * @brief A rotation as `rotate` gives it (2D: an angle in degrees, counterclockwise; 3D: {axis, angle},
 *        right-handed, or {axes}, the rotated axes in world coordinates); full: the key, for messages.
 */
std::array<Vec3, 3> read_rotation(const Input & v, const std::string & full);

/** @brief A smooth piece of a curve, x(s) and its derivative for s in [0, 1], in the curve's direction. */
struct CurvePiece {
    std::function<Vec3(double)> x, dx;
    bool straight = false;
};

/** @brief A curve sampled on the cells it crosses (n_points = "cells"): its pieces, end to end. */
struct Curve {
    std::vector<CurvePiece> pieces;
    bool closed = false;
};

/**
 * @brief Where a probe samples. nodes are the points written out; quadrature
 *        points with weights (length elements of curves, 1 for points)
 *        are those the reductions sum over.
 */
struct Geometry {
    uint8_t dim = 0;  // 0: points, 1: curves, 2: surfaces
    std::string type;
    std::vector<Point> nodes;
    std::vector<double> arc_length;                // curves: per node, from the start of its curve
    std::vector<std::vector<uint32_t>> polylines;  // curves: node indices in order, closed ones end at their start
    std::vector<Point> quad_points;
    std::vector<double> quad_weights;
    std::vector<Point> quad_normals;  // surfaces and 2D curves: unit normals of the quadrature points
    // Samples that are their own quadrature points (no quad_points): the
    // measure of each one's element (empty: unit weights); unit normals of
    // the samples of surfaces and 2D curves
    std::vector<double> node_weights;
    std::vector<Point> normals;
    bool revolved = false;  // axisymmetric runs: node_weights per radian of the revolved surface
    // Surfaces: polygons over the vertices, each a sample (cell data), or
    // without vertices over the nodes (point data)
    std::vector<Point> vertices;
    std::vector<uint64_t> polygon_offsets;  // polygons + 1
    std::vector<uint32_t> polygon_vertices;
    std::vector<Curve> curves;  // n_points = "cells": the curves, not yet sampled (no nodes)
    // 2D boundary zones: each sample's face, its two ends with the fluid on the left, and their global node ids
    std::vector<Point> segments;
    std::vector<uint64_t> segment_nodes;
    // Snapshots of Lagrange elements (lagrange): the VTK type of each cell over
    // the nodes (polygon_offsets, polygon_vertices), whose samples are the nodes
    bool lagrange = false;
    std::vector<uint8_t> cell_types;
    // Planes: the grid of the nodes, in its order
    std::optional<inflow_plane::Grid> plane;
    // Points and curves that move: their transform at each time (null: fixed), the geometry being where it is at t = 0
    std::shared_ptr<const Placement> placement;
};

/** @brief A resampled surface's geometry: its grid's nodes with normals, quadrilaterals and Gauss points. */
Geometry grid_geometry(const region::Grid & grid);

/** @brief The geometry of a [[probes]] entry (key names it in errors). */
Geometry make_geometry(const Input & entry, const std::string & key);

/**
 * @brief The part of g with the nodes and quadrature points kept (1 in keep,
 *        keep_quad): curves split where nodes are dropped (a closed one
 *        opens there), polygons kept whose nodes all are.
 */
Geometry clip(const Geometry & g, const std::vector<uint8_t> & keep, const std::vector<uint8_t> & keep_quad);

/** @brief Points of a text file: rows of N_DIM coordinates split by commas or blanks; '#' starts a comment. */
std::vector<Point> read_points(const std::string & file, const std::string & key);

} // namespace probe

#endif // PROBE_GEOMETRY_H
