/**
 * @file region_test.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Regions: membership and distances of primitives, transforms and
 *        booleans; device against host; cell fractions on unstructured meshes.
 * @version 0.1
 * @date 2026-10-15
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include <gtest/gtest.h>
#include <Kokkos_Core.hpp>

#include <array>
#include <cmath>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "gmsh_fixtures.h"
#include "input.h"
#include "region_input.h"
#include "region_clip.h"
#include "test_fixtures.h"

namespace {

using Point = std::array<double, 3>;
constexpr double PI = 3.14159265358979323846;

region::Region make_region(const std::string & table) {
    return region::read(parse_toml("r = " + table).at("r"), "r");
}

std::vector<Point> random_points(const int n, const double lo, const double hi, const uint32_t seed = 3) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> u(lo, hi);
    std::vector<Point> points;
    for (int i = 0; i < n; i++) points.push_back({u(rng), u(rng), N_DIM == 3 ? u(rng) : 0.0});
    return points;
}

double dot(const Point & a, const Point & b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

Point normalized(Point a) {
    const double n = std::sqrt(dot(a, a));
    for (double & v : a) v /= n;
    return a;
}

/** @brief Rotation of v about the unit axis a by angle (radians). */
Point rotate(const Point & v, const Point & a, const double angle) {
    const double c = std::cos(angle), s = std::sin(angle);
    const Point axv = {a[1] * v[2] - a[2] * v[1], a[2] * v[0] - a[0] * v[2], a[0] * v[1] - a[1] * v[0]};
    Point r;
    for (size_t i = 0; i < 3; i++) r[i] = v[i] * c + axv[i] * s + a[i] * dot(a, v) * (1.0 - c);
    return r;
}

struct Case {
    std::string table;
    std::function<bool(const Point &)> inside;
    double volume;  // in the unit square or cube
};

const double TILT_ANGLE = 0.7;
const Point TILT_AXIS = normalized({1.0, 2.0, 3.0});

/** @brief Regions inside the unit square (2D) or cube (3D), with membership and measure. */
std::vector<Case> cases() {
    std::vector<Case> c;
    const Point center = {0.5, 0.5, N_DIM == 3 ? 0.5 : 0.0};
    auto rel = [center](const Point & x) { return Point{x[0] - center[0], x[1] - center[1], x[2] - center[2]}; };
    // Box of size (0.5, 0.3, 0.2) rotated by TILT_ANGLE (degrees in the input), then moved to the center
    auto in_box = [rel](const Point & x) {
        const Point a = N_DIM == 3 ? TILT_AXIS : Point{0.0, 0.0, 1.0};
        const Point q = rotate(rel(x), a, -TILT_ANGLE);
        return std::abs(q[0]) < 0.25 && std::abs(q[1]) < 0.15 && (N_DIM == 2 || std::abs(q[2]) < 0.1);
    };
    const std::string deg = std::to_string(TILT_ANGLE * 180.0 / PI);
    if constexpr (N_DIM == 2) {
        c.push_back({"{type = \"disk\", center = [0.5, 0.5], radius = 0.35}",
                     [rel](const Point & x) { return dot(rel(x), rel(x)) < 0.35 * 0.35; }, PI * 0.35 * 0.35});
        c.push_back({"{type = \"annulus\", center = [0.5, 0.5], radius = 0.35, inner_radius = 0.15}",
                     [rel](const Point & x) {
                         const double r2 = dot(rel(x), rel(x));
                         return r2 < 0.35 * 0.35 && r2 > 0.15 * 0.15;
                     },
                     PI * (0.35 * 0.35 - 0.15 * 0.15)});
        c.push_back({"{type = \"rectangle\", center = [0, 0], size = [0.5, 0.3], rotate = " + deg +
                         ", translate = [0.5, 0.5]}",
                     in_box, 0.15});
        c.push_back({"{type = \"ellipsoid\", center = [0.5, 0.5], semi_axes = [0.4, 0.2]}",
                     [rel](const Point & x) {
                         const Point q = rel(x);
                         return q[0] * q[0] / 0.16 + q[1] * q[1] / 0.04 < 1.0;
                     },
                     PI * 0.4 * 0.2});
        c.push_back({"{type = \"polygon\", vertices = [[0.1, 0.1], [0.9, 0.2], [0.5, 0.5], [0.6, 0.9]]}",
                     [](const Point & x) {
                         // Two triangles: (0.1,0.1)-(0.9,0.2)-(0.5,0.5) and (0.1,0.1)-(0.5,0.5)-(0.6,0.9)
                         auto in_tri = [&x](Point a, Point b, Point p) {
                             auto side = [](const Point & u, const Point & v, const Point & w) {
                                 return (v[0] - u[0]) * (w[1] - u[1]) - (v[1] - u[1]) * (w[0] - u[0]);
                             };
                             const double s1 = side(a, b, x), s2 = side(b, p, x), s3 = side(p, a, x);
                             return (s1 > 0 && s2 > 0 && s3 > 0) || (s1 < 0 && s2 < 0 && s3 < 0);
                         };
                         return in_tri({0.1, 0.1, 0}, {0.9, 0.2, 0}, {0.5, 0.5, 0}) ||
                                in_tri({0.1, 0.1, 0}, {0.5, 0.5, 0}, {0.6, 0.9, 0});
                     },
                     0.5 * std::abs(0.8 * 0.4 - 0.1 * 0.4) + 0.5 * std::abs(0.4 * 0.8 - 0.4 * 0.5)});
        c.push_back({"{type = \"difference\", a = {type = \"disk\", center = [0.5, 0.5], radius = 0.4}, "
                     "b = {type = \"rectangle\", center = [0.5, 0.5], size = [0.3, 0.2], rotate = 45, pivot = [0.5, 0.5]}}",
                     [rel](const Point & x) {
                         const Point q = rotate(rel(x), {0.0, 0.0, 1.0}, -PI / 4.0);
                         return dot(rel(x), rel(x)) < 0.16 && !(std::abs(q[0]) < 0.15 && std::abs(q[1]) < 0.1);
                     },
                     PI * 0.16 - 0.06});
        c.push_back({"{type = \"intersection\", regions = [{type = \"half_space\", point = [0.5, 0.5], normal = [1, 1]}, "
                     "{type = \"disk\", center = [0.5, 0.5], radius = 0.4}]}",
                     [rel](const Point & x) { return dot(rel(x), rel(x)) < 0.16 && rel(x)[0] + rel(x)[1] < 0.0; },
                     0.5 * PI * 0.16});
    } else {
        c.push_back({"{type = \"sphere\", center = [0.5, 0.5, 0.5], radius = 0.35}",
                     [rel](const Point & x) { return dot(rel(x), rel(x)) < 0.35 * 0.35; },
                     4.0 / 3.0 * PI * 0.35 * 0.35 * 0.35});
        const Point axis = normalized({1.0, 1.0, 0.5});
        c.push_back({"{type = \"cylinder\", center = [0.5, 0.5, 0.5], axis = [1, 1, 0.5], radius = 0.3, "
                     "inner_radius = 0.15, length = 0.4}",
                     [rel, axis](const Point & x) {
                         const Point q = rel(x);
                         const double a = dot(q, axis), r2 = dot(q, q) - a * a;
                         return std::abs(a) < 0.2 && r2 < 0.09 && r2 > 0.0225;
                     },
                     PI * (0.09 - 0.0225) * 0.4});
        c.push_back({"{type = \"box\", center = [0, 0, 0], size = [0.5, 0.3, 0.2], "
                     "rotate = {axis = [1, 2, 3], angle = " + deg + "}, translate = [0.5, 0.5, 0.5]}",
                     in_box, 0.03});
        c.push_back({"{type = \"cone\", base = [0.3, 0.5, 0.4], axis = [2, 0, 1], length = 0.5, base_radius = 0.25, "
                     "top_radius = 0.1}",
                     [](const Point & x) {
                         const Point a = normalized({2.0, 0.0, 1.0});
                         const Point q = {x[0] - 0.3, x[1] - 0.5, x[2] - 0.4};
                         const double h = dot(q, a), r2 = dot(q, q) - h * h;
                         const double r = 0.25 + (0.1 - 0.25) * h / 0.5;
                         return h > 0.0 && h < 0.5 && r2 < r * r;
                     },
                     PI * 0.5 / 3.0 * (0.0625 + 0.025 + 0.01)});
        c.push_back({"{type = \"torus\", center = [0.5, 0.5, 0.5], axis = [0, 1, 1], major_radius = 0.3, "
                     "minor_radius = 0.1}",
                     [rel](const Point & x) {
                         const Point a = normalized({0.0, 1.0, 1.0});
                         const Point q = rel(x);
                         const double h = dot(q, a), rho = std::sqrt(std::max(dot(q, q) - h * h, 0.0));
                         return (rho - 0.3) * (rho - 0.3) + h * h < 0.01;
                     },
                     2.0 * PI * PI * 0.3 * 0.01});
        c.push_back({"{type = \"ellipsoid\", center = [0, 0, 0], semi_axes = [0.4, 0.25, 0.15], "
                     "rotate = {axes = [[0, 1, 0], [0, 0, 1], [1, 0, 0]]}, translate = [0.5, 0.5, 0.5]}",
                     [rel](const Point & x) {
                         const Point q = rel(x);
                         // Local axes are the rows: local = (y, z, x)
                         return q[1] * q[1] / 0.16 + q[2] * q[2] / 0.0625 + q[0] * q[0] / 0.0225 < 1.0;
                     },
                     4.0 / 3.0 * PI * 0.4 * 0.25 * 0.15});
        c.push_back({"{type = \"difference\", a = {type = \"sphere\", center = [0.5, 0.5, 0.5], radius = 0.4}, "
                     "b = {type = \"union\", regions = [{type = \"cylinder\", center = [0.5, 0.5, 0.5], axis = [0, 0, 1], "
                     "radius = 0.1}, {type = \"box\", center = [1.4, 1, 1], size = [0.2, 0.2, 0.2], scale = 0.5}]}}",
                     [rel](const Point & x) {
                         const Point q = rel(x);
                         const bool cyl = q[0] * q[0] + q[1] * q[1] < 0.01;
                         // The box scales about the origin: center (0.7, 0.5, 0.5), size 0.1
                         const bool box = std::abs(x[0] - 0.7) < 0.05 && std::abs(x[1] - 0.5) < 0.05 &&
                                          std::abs(x[2] - 0.5) < 0.05;
                         return dot(q, q) < 0.16 && !cyl && !box;
                     },
                     // Sphere minus the cylinder through it (with its caps) minus the box, which lies inside the sphere
                     4.0 / 3.0 * PI * 0.064 - (PI * 0.01 * 2.0 * std::sqrt(0.15) +
                                               2.0 * PI / 3.0 * (0.4 - std::sqrt(0.15)) * (0.4 - std::sqrt(0.15)) *
                                                   (3.0 * 0.4 - (0.4 - std::sqrt(0.15)))) -
                         0.001});
        c.push_back({"{type = \"implicit\", f = \"(x - 0.5)^2 + (y - 0.5)^2 + (z - 0.5)^2 - 0.09\"}",
                     [rel](const Point & x) { return dot(rel(x), rel(x)) < 0.09; }, 4.0 / 3.0 * PI * 0.027});
    }
    return c;
}

/** @brief A region's distance and a cell's nodes for the sampler, which device kernels also call. */
struct ViewDistance {
    const region::RegionView<Kokkos::HostSpace> * view;

    KOKKOS_INLINE_FUNCTION double operator()(const double * x) const { return view->distance(x); }
};

struct CellCorners {
    double x[8][3] = {};

    KOKKOS_INLINE_FUNCTION void operator()(const uint32_t k, double * out) const {
        for (int i = 0; i < 3; i++) out[i] = x[k][i];
    }
};

/** @brief The fraction of the axis-aligned cell from lo to hi in region r, by clipped_cell. */
double box_cell_fraction(const region::Region & r, const Point & lo, const Point & hi) {
    const region::RegionView<Kokkos::HostSpace> & view = r.host();
    const region::sampler::Shape<ViewDistance> shape{ViewDistance{&view}, view.edge, r.bounded()};
    const region::sampler::Planes planes{view.nodes.data(), static_cast<uint32_t>(view.nodes.extent(0)),
                                         view.vertices.data()};
    CellCorners nodes;
    constexpr uint32_t n = N_DIM == 2 ? 4 : 8;
    for (uint32_t k = 0; k < n; k++) {
        // Counterclockwise in x and y, then the same above in 3D
        const bool x_hi = (k & 3) == 1 || (k & 3) == 2, y_hi = (k & 3) >= 2, z_hi = k >= 4;
        nodes.x[k][0] = x_hi ? hi[0] : lo[0];
        nodes.x[k][1] = y_hi ? hi[1] : lo[1];
        nodes.x[k][2] = N_DIM == 3 ? (z_hi ? hi[2] : lo[2]) : 0.0;
    }
    double inside = 0.0, total = 0.0;
    region::sampler::clipped_cell(shape, planes, false, n, nodes, inside, total);
    return inside / total;
}

std::shared_ptr<Mesh> coarse_unstructured_mesh() {
    auto mesh = std::make_shared<Mesh>();
    if constexpr (N_DIM == 2) {
        mesh->init_file(write_temp_shared("mallard_region.msh", jittered_mixed_mesh(8)));
    } else {
        mesh->init_file(write_temp_shared("mallard_region.msh", jittered_periodic_mesh_3d(5, 0.2)));
    }
    return mesh;
}

/** @brief Distances of the region at the points, evaluated on the device. */
std::vector<double> device_distances(const region::Region & r, const std::vector<Point> & points) {
    const uint32_t n = static_cast<uint32_t>(points.size());
    Kokkos::View<double *[3]> d_points("points", n);
    auto h_points = Kokkos::create_mirror_view(d_points);
    for (uint32_t i = 0; i < n; i++) {
        for (size_t k = 0; k < 3; k++) h_points(i, k) = points[i][k];
    }
    Kokkos::deep_copy(d_points, h_points);
    const region::RegionView<> device = r.device();
    Kokkos::View<double *> d_phi("phi", n);
    Kokkos::parallel_for("region_distance", n, KOKKOS_LAMBDA(const uint32_t i) {
        const double x[3] = {d_points(i, 0), d_points(i, 1), d_points(i, 2)};
        d_phi(i) = device.distance(x);
    });
    auto h_phi = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_phi);
    return std::vector<double>(h_phi.data(), h_phi.data() + n);
}

} // namespace

TEST(RegionTest, MembershipMatchesTheShapes) {
    for (const Case & c : cases()) {
        const region::Region r = make_region(c.table);
        int n_inside = 0;
        for (const Point & x : random_points(4000, 0.0, 1.0)) {
            const bool inside = r.distance(x.data()) < 0.0;
            n_inside += inside;
            EXPECT_EQ(inside, c.inside(x)) << c.table << " at (" << x[0] << ", " << x[1] << ", " << x[2] << ")";
        }
        EXPECT_GT(n_inside, 0) << c.table;
    }
}

TEST(RegionTest, DistancesAreOneLipschitzLowerBounds) {
    // |phi(a) - phi(b)| <= |a - b|: what makes cells farther than their size from the surface safe to skip
    const auto a = random_points(3000, -0.2, 1.2, 5), b = random_points(3000, -0.2, 1.2, 6);
    for (const Case & c : cases()) {
        const region::Region r = make_region(c.table);
        if (!r.bounded()) continue;
        for (size_t i = 0; i < a.size(); i++) {
            Point d;
            for (size_t k = 0; k < 3; k++) d[k] = a[i][k] - b[i][k];
            EXPECT_LE(std::abs(r.distance(a[i].data()) - r.distance(b[i].data())), std::sqrt(dot(d, d)) * (1.0 + 1e-12))
                << c.table;
        }
    }
    // Exact where the surface is simple: a sphere scaled by 2 is a sphere of twice the radius
    const region::Region s = make_region("{type = \"sphere\", center = [0.1, 0, 0], radius = 0.5, scale = 2}");
    const Point x = {1.2, 0.0, 0.0};
    EXPECT_NEAR(s.distance(x.data()), 1.2 - 0.2 - 1.0 + 0.0 * x[1], 1e-15);
}

TEST(RegionTest, DeviceMatchesHost) {
    const auto points = random_points(5000, -0.1, 1.1);
    for (const Case & c : cases()) {
        const region::Region r = make_region(c.table);
        const std::vector<double> phi = device_distances(r, points);
        for (size_t i = 0; i < points.size(); i++) {
#ifdef KOKKOS_ENABLE_CUDA
            // Contracted multiply-adds and the device's square roots differ by rounding
            EXPECT_NEAR(phi[i], r.distance(points[i].data()), 1e-14) << c.table;
#else
            EXPECT_EQ(phi[i], r.distance(points[i].data())) << c.table;
#endif
        }
    }
}

TEST(RegionTest, VolumeFractionsIntegrateToTheVolumeOnCoarseUnstructuredMeshes) {
    const auto mesh = coarse_unstructured_mesh();
    for (const Case & c : cases()) {
        const region::Region r = make_region(c.table);
        const std::vector<double> f = region::cell_fractions(*mesh, r);
        double volume = 0.0;
        for (uint32_t i = 0; i < mesh->n_cells; i++) {
            ASSERT_GE(f[i], 0.0);
            ASSERT_LE(f[i], 1.0);
            volume += f[i] * double(mesh->h_cell_volume(i));
        }
        EXPECT_NEAR(volume, c.volume, (N_DIM == 2 ? 2e-5 : 2e-4) * c.volume) << c.table;
    }
}

TEST(RegionTest, RegionsMeasureThemselvesInClosedFormOrWithinTheirTolerance) {
    struct Measured {
        std::string table;
        double volume, surface;
        bool closed_form;
    };
    std::vector<Measured> cases;
    if constexpr (N_DIM == 2) {
        cases = {{"{type = \"disk\", center = [0.5, 0.5], radius = 0.35, scale = 2}", PI * 0.49, 1.4 * PI, true},
                 {"{type = \"rectangle\", center = [0, 0], size = [0.5, 0.3], rotate = 30, translate = [0.5, 0.5]}",
                  0.15, 1.6, true},
                 {"{type = \"polygon\", vertices = [[0, 0], [2, 0], [2, 1], [0, 1]]}", 2.0, 6.0, true},
                 {"{type = \"difference\", a = {type = \"disk\", center = [0.5, 0.5], radius = 0.4}, "
                  "b = {type = \"rectangle\", center = [0.5, 0.5], size = [0.3, 0.2], rotate = 45, pivot = [0.5, 0.5]}}",
                  PI * 0.16 - 0.06, 0.8 * PI + 1.0, false}};
    } else {
        cases = {{"{type = \"sphere\", center = [0.5, 0.5, 0.5], radius = 0.35}", 4.0 / 3.0 * PI * std::pow(0.35, 3),
                  4.0 * PI * 0.35 * 0.35, true},
                 {"{type = \"box\", center = [0, 0, 0], size = [0.5, 0.3, 0.2], rotate = {axis = [1, 2, 3], angle = 40}, "
                  "translate = [0.5, 0.5, 0.5]}",
                  0.03, 0.62, true},
                 {"{type = \"cone\", base = [0, 0, 0], axis = [0, 0, 1], length = 2, base_radius = 1, top_radius = 0.5}",
                  PI * 2.0 / 3.0 * 1.75, PI * 1.5 * std::sqrt(4.25) + PI * 1.25, true},
                 {"{type = \"difference\", a = {type = \"box\", center = [0, 0, 0], size = [0.6, 0.6, 0.6]}, "
                  "b = {type = \"sphere\", center = [0, 0, 0], radius = 0.2}}",
                  0.216 - 4.0 / 3.0 * PI * 0.008, 2.16 + 4.0 * PI * 0.04, false}};
    }
    for (const Measured & c : cases) {
        const region::Measures m = region::measures(make_region(c.table), false);
        if (c.closed_form) {
            EXPECT_EQ(m.tolerance, 0.0) << c.table;
            EXPECT_NEAR(m.volume, c.volume, 1e-14 * c.volume) << c.table;
            EXPECT_NEAR(m.surface, c.surface, 1e-14 * c.surface) << c.table;
        } else {
            EXPECT_GT(m.tolerance, 0.0) << c.table;
            EXPECT_LT(m.tolerance, N_DIM == 2 ? 1e-3 : 1e-2) << c.table;
            EXPECT_NEAR(m.volume, c.volume, m.tolerance * c.volume) << c.table;
            EXPECT_NEAR(m.surface, c.surface, m.tolerance * c.surface) << c.table;
        }
    }
    // Unbounded regions have none
    EXPECT_TRUE(std::isnan(region::measures(make_region("{type = \"half_space\", normal = " +
                                                         std::string(N_DIM == 2 ? "[0, 1]" : "[0, 0, 1]") + "}"),
                                            false)
                               .volume));
#if N_DIM == 2
    // Axisymmetric: per radian, of the solid the region sweeps about the x axis (Pappus), also numerically
    const region::Measures torus = region::measures(make_region("{type = \"disk\", center = [0, 2], radius = 1}"), true);
    EXPECT_NEAR(torus.volume, 2.0 * PI, 1e-14);
    EXPECT_NEAR(torus.surface, 4.0 * PI, 1e-14);
    const region::Measures numeric = region::measures(
        make_region("{type = \"union\", regions = [{type = \"disk\", center = [0, 2], radius = 1}, "
                    "{type = \"disk\", center = [0, 2], radius = 0.5}]}"),
        true);
    EXPECT_GT(numeric.tolerance, 0.0);
    EXPECT_NEAR(numeric.volume, 2.0 * PI, numeric.tolerance * 2.0 * PI);
    EXPECT_NEAR(numeric.surface, 4.0 * PI, numeric.tolerance * 4.0 * PI);
#endif
}

TEST(RegionTest, FractionsAreExactlyOneInsideAndZeroOutside) {
    const auto mesh = coarse_unstructured_mesh();
    const region::Region r = make_region(N_DIM == 2 ? "{type = \"disk\", center = [0.5, 0.5], radius = 0.4}"
                                                    : "{type = \"sphere\", center = [0.5, 0.5, 0.5], radius = 0.45}");
    const std::vector<double> f = region::cell_fractions(*mesh, r);
    int n_one = 0, n_zero = 0, n_cut = 0;
    for (uint32_t c = 0; c < mesh->n_cells; c++) {
        bool all_in = true, all_out = true;
        for (uint32_t k = 0; k < mesh->h_n_nodes_of_cell(c); k++) {
            const uint32_t node = mesh->h_node_of_cell(c, k);
            double x[3] = {0.0, 0.0, 0.0};
            FOR_I_DIM x[i] = double(mesh->h_node_coords(node, i));
            const bool in = r.distance(x) < 0.0;
            all_in = all_in && in;
            all_out = all_out && !in;
        }
        // Convex cells with every node inside a convex region lie inside it
        if (all_in) {
            EXPECT_EQ(f[c], 1.0);
            n_one++;
        } else if (all_out && f[c] == 0.0) {
            n_zero++;
        } else {
            n_cut++;
        }
    }
    EXPECT_GT(n_one, 0);
    EXPECT_GT(n_zero, 0);
    EXPECT_GT(n_cut, 0);
}

TEST(RegionTest, CellsOutsideARegionsBoundsAreZeroAsSamplingThemGives) {
    // cell_fractions skips the straight cells outside the bounds of a region without a smooth edge;
    // sampling (or clipping) every cell gives zero in each of them, and the same fractions elsewhere
    const auto mesh = coarse_unstructured_mesh();
    std::vector<std::string> tables;
    for (const Case & c : cases()) tables.push_back(c.table);
    const std::string small = N_DIM == 2 ? "{type = \"rectangle\", center = [0.31, 0.62], size = [0.17, 0.11], rotate = 20}"
                                         : "{type = \"box\", center = [0.31, 0.62, 0.4], size = [0.17, 0.11, 0.23], "
                                           "rotate = {axis = [1, 2, 3], angle = 20}}";
    const std::string ball = N_DIM == 2 ? "{type = \"disk\", center = [0.35, 0.6], radius = 0.12"
                                        : "{type = \"sphere\", center = [0.35, 0.6, 0.4], radius = 0.12";
    tables.push_back(small);
    tables.push_back(ball + ", edge = 0.1}");
    tables.push_back("{type = \"intersection\", regions = [" + small + ", " + ball + "}]}");
    tables.push_back("{type = \"difference\", a = " + small + ", b = " + ball + "}}");
    if constexpr (N_DIM == 2) {
        // A center off the plane: the cells at z = 0 are within its bounds in x and y
        tables.push_back("{type = \"sphere\", center = [0.5, 0.5, 0.3], radius = 0.4}");
        tables.push_back("{type = \"disk\", center = [0.5, 0.5, 0.3], radius = 0.4}");
        tables.push_back("{type = \"rectangle\", center = [0.5, 0.5, 0.3], size = [0.4, 0.3]}");
    }
    int skipped = 0;
    for (const std::string & table : tables) {
        const region::Region r = make_region(table);
        const std::vector<double> f = region::cell_fractions(*mesh, r);
        const region::RegionView<Kokkos::HostSpace> & view = r.host();
        const region::sampler::Shape<ViewDistance> shape{ViewDistance{&view}, view.edge, r.bounded()};
        const region::sampler::Planes planes{view.nodes.data(), static_cast<uint32_t>(view.nodes.extent(0)),
                                             view.vertices.data()};
        for (uint32_t c = 0; c < mesh->n_cells; c++) {
            CellCorners nodes;
            for (uint32_t k = 0; k < mesh->h_n_nodes_of_cell(c); k++) {
                const uint32_t node = mesh->h_node_of_cell(c, k);
                for (size_t i = 0; i < 3; i++) nodes.x[k][i] = i < N_DIM ? double(mesh->h_node_coords(node, i)) : 0.0;
            }
            double inside = 0.0, total = 0.0;
            region::sampler::clipped_cell(shape, planes, false, mesh->h_n_nodes_of_cell(c), nodes, inside, total);
            const double sampled = inside / total;
            EXPECT_EQ(f[c] == 0.0, sampled == 0.0) << table << " cell " << c << ": " << f[c] << " " << sampled;
            EXPECT_NEAR(f[c], sampled, 1e-12) << table << " cell " << c;
            skipped += sampled == 0.0;
        }
    }
    EXPECT_GT(skipped, 0);
}

TEST(RegionTest, ImplicitRegionsSampleOnlyTheCellsTheirSurfaceMayCross) {
    // An implicit function bounds no distance, so every cell was sampled: on a fine 3D mesh the cells away from
    // the surface took a minute of a check (#1889). The cells it keeps one sign over are 0 or 1 without sampling,
    // as sampling them gives, and the others are a band about the surface: they grow with its area, not the mesh
    const char * ball = N_DIM == 2 ? "{type = \"implicit\", f = \"(x - 0.5)^2 + (y - 0.45)^2 - 0.09\"}"
                                   : "{type = \"implicit\", f = \"(x - 0.5)^2 + (y - 0.45)^2 + (z - 0.55)^2 - 0.09\"}";
    const region::Region r = make_region(ball);
    ASSERT_FALSE(r.bounded());
    const region::RegionView<Kokkos::HostSpace> & view = r.host();
    const region::sampler::Shape<ViewDistance> shape{ViewDistance{&view}, view.edge, false};
    const region::sampler::Planes planes{view.nodes.data(), static_cast<uint32_t>(view.nodes.extent(0)),
                                         view.vertices.data()};
    std::vector<double> sampled_share;
    for (const uint32_t n : {12u, 24u}) {
        const auto mesh = N_DIM == 2 ? make_mesh("cartesian", n, n) : make_mesh_3d("cartesian", n, n, n);
        const std::vector<int8_t> sign = region::one_signed_cells(*mesh, view);
        const std::vector<double> f = region::cell_fractions(*mesh, r);
        uint32_t sampled = 0;
        for (uint32_t c = 0; c < mesh->n_cells; c++) {
            if (sign[c] < 0) {
                sampled++;
                continue;
            }
            CellCorners nodes;
            for (uint32_t k = 0; k < mesh->h_n_nodes_of_cell(c); k++) {
                const uint32_t node = mesh->h_node_of_cell(c, k);
                for (size_t i = 0; i < 3; i++) nodes.x[k][i] = i < N_DIM ? double(mesh->h_node_coords(node, i)) : 0.0;
            }
            double inside = 0.0, total = 0.0;
            region::sampler::clipped_cell(shape, planes, false, mesh->h_n_nodes_of_cell(c), nodes, inside, total);
            EXPECT_EQ(f[c], double(sign[c])) << "cell " << c;
            EXPECT_EQ(inside / total, f[c]) << "cell " << c;
        }
        EXPECT_GT(sampled, 0u);
        sampled_share.push_back(double(sampled) / double(mesh->n_cells));
    }
    // Twice the cells per direction: the band's share of the cells halves, as a surface's does
    EXPECT_LT(sampled_share[1], 0.75 * sampled_share[0]);
}

TEST(RegionTest, RegionsOfPlanarFacesHaveExactFractions) {
    // Cut along their faces, the fractions integrate to the volume to rounding; sampling is off by about 1e-5
    struct Exact {
        std::string table;
        double volume;
    };
    std::vector<Exact> exact;
    const std::string box = N_DIM == 2 ? "{type = \"rectangle\", center = [0.5, 0.5], size = [0.5, 0.3], rotate = 40, pivot = [0.5, 0.5]}"
                                       : "{type = \"box\", center = [0.5, 0.5, 0.5], size = [0.5, 0.3, 0.2], "
                                         "rotate = {axis = [1, 2, 3], angle = 40}, pivot = [0.5, 0.5, 0.5]}";
    const double box_volume = N_DIM == 2 ? 0.15 : 0.03;
    if constexpr (N_DIM == 2) {
        exact = {{"{type = \"half_space\", point = [0.35, 0.35], normal = [1, 1]}", 0.245},
                 {"{type = \"polygon\", vertices = [[0.1, 0.1], [0.9, 0.2], [0.5, 0.5], [0.6, 0.9]]}", 0.2},
                 {"{type = \"union\", regions = [{type = \"rectangle\", center = [0.3, 0.3], size = [0.4, 0.4]}, "
                  "{type = \"rectangle\", center = [0.55, 0.4], size = [0.5, 0.4]}]}",
                  0.3},
                 {"{type = \"difference\", a = {type = \"rectangle\", center = [0.5, 0.5], size = [0.6, 0.5]}, "
                  "b = {type = \"rectangle\", center = [0.45, 0.55], size = [0.2, 0.1], rotate = 25, pivot = [0.45, 0.55]}}",
                  0.28},
                 {"{type = \"rectangle\", center = [0.5, 0.5, 0.3], size = [0.4, 0.3]}", 0.12}};
    } else {
        exact = {{"{type = \"half_space\", point = [0.3, 0.3, 0.3], normal = [1, 1, 1]}", 0.1215},
                 {"{type = \"union\", regions = [{type = \"box\", center = [0.3, 0.3, 0.3], size = [0.4, 0.4, 0.4]}, "
                  "{type = \"box\", center = [0.55, 0.4, 0.45], size = [0.5, 0.4, 0.5]}]}",
                  0.146},
                 {"{type = \"difference\", a = {type = \"box\", center = [0.5, 0.5, 0.5], size = [0.6, 0.5, 0.4]}, "
                  "b = {type = \"box\", center = [0.45, 0.55, 0.5], size = [0.2, 0.1, 0.1], "
                  "rotate = {axis = [1, 1, 0], angle = 25}, pivot = [0.45, 0.55, 0.5]}}",
                  0.118}};
    }
    exact.push_back({box, box_volume});
    // Halved by any plane through its center
    exact.push_back({"{type = \"intersection\", regions = [" + box + ", {type = \"half_space\", point = " +
                         (N_DIM == 2 ? "[0.5, 0.5], normal = [1, -2]" : "[0.5, 0.5, 0.5], normal = [1, -2, 0.5]") + "}]}",
                     0.5 * box_volume});
    const auto mesh = coarse_unstructured_mesh();
    for (const Exact & e : exact) {
        const std::vector<double> f = region::cell_fractions(*mesh, make_region(e.table));
        double volume = 0.0;
        int cut = 0;
        for (uint32_t i = 0; i < mesh->n_cells; i++) {
            volume += f[i] * double(mesh->h_cell_volume(i));
            cut += f[i] > 0.0 && f[i] < 1.0;
        }
        EXPECT_GT(cut, 0) << e.table;
        EXPECT_NEAR(volume, e.volume, roundoff(1e-13)) << e.table;
    }
}

TEST(RegionTest, MeshFacesOnARegionsFacesGiveExactlyZeroOrOne) {
    // Faces at x = 0.3, 0.7 and y = 0.2, 0.5 (z = 0.4, 0.8) of a grid of cells 0.1 wide, all within rounding
    std::vector<std::string> tables;
    for (const int angle : {0, 90, 180, 270}) {
        const std::string size = angle % 180 == 0 ? "0.4, 0.3" : "0.3, 0.4";
        tables.push_back(N_DIM == 2 ? "{type = \"rectangle\", center = [0.5, 0.35], size = [" + size +
                                          "], rotate = " + std::to_string(angle) + ", pivot = [0.5, 0.35]}"
                                    : "{type = \"box\", center = [0.5, 0.35, 0.6], size = [" + size +
                                          ", 0.4], rotate = {axis = [0, 0, 1], angle = " + std::to_string(angle) +
                                          "}, pivot = [0.5, 0.35, 0.6]}");
    }
    for (const std::string & table : tables) {
        const region::Region r = make_region(table);
        int ones = 0;
        const int nz = N_DIM == 2 ? 1 : 10;
        for (int i = 0; i < 10; i++) {
            for (int j = 0; j < 10; j++) {
                for (int k = 0; k < nz; k++) {
                    const Point lo = {0.1 * i, 0.1 * j, 0.1 * k}, hi = {0.1 * (i + 1), 0.1 * (j + 1), 0.1 * (k + 1)};
                    const double f = box_cell_fraction(r, lo, hi);
                    EXPECT_TRUE(f == 0.0 || f == 1.0) << table << " cell " << i << " " << j << " " << k << ": " << f;
                    ones += f == 1.0;
                }
            }
        }
        EXPECT_EQ(ones, N_DIM == 2 ? 12 : 48) << table;
    }
}

/** @brief Faces much smaller than the unit simplex, around its centroid: more than CLIP_DEPTH cuts. */
std::string past_the_clip_budget() {
    std::string table;
    if constexpr (N_DIM == 2) {
        table = "{type = \"polygon\", vertices = [";
        for (int k = 0; k < 64; k++) {
            const double t = 2.0 * PI * k / 64;
            table += (k > 0 ? ", [" : "[") + std::to_string(0.3 + 0.15 * std::cos(t)) + ", " +
                     std::to_string(0.3 + 0.15 * std::sin(t)) + "]";
        }
    } else {
        table = "{type = \"intersection\", regions = [";
        for (const std::string axis : {"[1, 2, 3]", "[3, -1, 2]", "[-2, 3, 1]"}) {
            table += std::string(axis == "[1, 2, 3]" ? "" : ", ") +
                     "{type = \"box\", center = [0.25, 0.25, 0.25], size = [0.2, 0.2, 0.2], rotate = {axis = " + axis +
                     ", angle = 30}, pivot = [0.25, 0.25, 0.25]}";
        }
    }
    return table + "]}";
}

TEST(RegionTest, SimplicesPastTheClipBudgetAreSampledAsBefore) {
    const double exact = 0.5 * 64 * 0.0225 * std::sin(2.0 * PI / 64);  // 2D: the 64-gon's area
    const region::Region r = make_region(past_the_clip_budget());
    const region::RegionView<Kokkos::HostSpace> & view = r.host();
    const region::sampler::Shape<ViewDistance> shape{ViewDistance{&view}, view.edge, r.bounded()};
    const region::sampler::Planes planes{view.nodes.data(), static_cast<uint32_t>(view.nodes.extent(0)),
                                         view.vertices.data()};
    const double v[4][3] = {{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};
    const double measure = N_DIM == 2 ? 0.5 : 1.0 / 6.0;
    double clipped = 0.0, sampled = 0.0, total = 0.0;
    region::sampler::clipped_simplex(shape, planes, false, v, measure, clipped, total);
    region::sampler::simplex(shape, false, v, measure, sampled, total);
    EXPECT_EQ(clipped, sampled);
    if (N_DIM == 2) {
        EXPECT_GT(std::abs(sampled - exact), 1e-9);
    }
}

TEST(RegionTest, TeamsClipWhatOneThreadClips) {
    // A rotated box, cut exactly, and faces past the clip budget, sampled by the team
    const std::string box = N_DIM == 2 ? "{type = \"rectangle\", center = [0.45, 0.5], size = [0.5, 0.3], rotate = 20}"
                                       : "{type = \"box\", center = [0.45, 0.5, 0.55], size = [0.5, 0.3, 0.4], "
                                         "rotate = {axis = [1, 2, 3], angle = 20}}";
    const std::string small = past_the_clip_budget();
    CellCorners nodes;
    constexpr uint32_t n = N_DIM == 2 ? 4 : 8;
    for (uint32_t k = 0; k < n; k++) {
        nodes.x[k][0] = (k & 3) == 1 || (k & 3) == 2 ? 1.0 : 0.0;
        nodes.x[k][1] = (k & 3) >= 2 ? 1.0 : 0.0;
        nodes.x[k][2] = k >= 4 ? 1.0 : 0.0;
    }
    for (const std::string & table : {box, small}) {
        const region::Region r = make_region(table);
        const region::RegionView<Kokkos::HostSpace> & view = r.host();
        const region::sampler::Shape<ViewDistance> shape{ViewDistance{&view}, view.edge, r.bounded()};
        const region::sampler::Planes planes{view.nodes.data(), static_cast<uint32_t>(view.nodes.extent(0)),
                                             view.vertices.data()};
        double inside = 0.0, total = 0.0, sampled = 0.0, sampled_total = 0.0;
        region::sampler::clipped_cell(shape, planes, false, n, nodes, inside, total);
        region::sampler::straight_cell(shape, false, n, nodes, sampled, sampled_total);
        if (table == small) {
            EXPECT_EQ(inside, sampled);
        } else {
            EXPECT_NE(inside, sampled);
        }
        using Policy = Kokkos::TeamPolicy<Kokkos::DefaultHostExecutionSpace>;
        const int size =
            std::min(4, Policy(1, 1).team_size_max([](const Policy::member_type &) {}, Kokkos::ParallelForTag()));
        Policy policy(2, size);
        policy.set_scratch_size(0, Kokkos::PerTeam(region::sampler::team_bytes(size)));
        Kokkos::View<double *[2], Kokkos::HostSpace> out("region_test_team_clip", 2 * size);
        Kokkos::parallel_for("region_test", policy, [=](const Policy::member_type & member) {
            const auto scratch = region::sampler::team_scratch(member);
            double in = 0.0, all = 0.0;
            region::sampler::team_clipped_cell<false>(member, scratch, shape, planes, false, n, nodes, in, all);
            const int i = member.league_rank() * member.team_size() + member.team_rank();
            out(i, 0) = in;
            out(i, 1) = all;
        });
        Kokkos::fence();
        EXPECT_GT(inside, 0.0) << table;
        for (size_t i = 0; i < out.extent(0); i++) {
            EXPECT_EQ(out(i, 0), inside) << table << " thread " << i;
            EXPECT_EQ(out(i, 1), total) << table << " thread " << i;
        }
    }
}

TEST(RegionTest, SmoothEdgesFollowTheSmoothstepAndKeepTheVolume) {
    const region::Region r =
        make_region(N_DIM == 2 ? "{type = \"disk\", center = [0.5, 0.5], radius = 0.3, edge = 0.1}"
                               : "{type = \"sphere\", center = [0.5, 0.5, 0.5], radius = 0.3, edge = 0.1}");
    // Smoothstep across [r - edge / 2, r + edge / 2]
    for (const double d : {-0.06, -0.05, -0.025, 0.0, 0.025, 0.05, 0.06}) {
        const double x[3] = {0.8 + d, 0.5, N_DIM == 3 ? 0.5 : 0.0};
        const double s = std::min(std::max(0.5 - d / 0.1, 0.0), 1.0);
        EXPECT_NEAR(r.weight(x), s * s * (3.0 - 2.0 * s), 1e-14) << d;
    }
    // The odd smoothstep moves as much volume out as in, up to the curvature of the surface
    const auto mesh = coarse_unstructured_mesh();
    const std::vector<double> f = region::cell_fractions(*mesh, r);
    double volume = 0.0;
    for (uint32_t i = 0; i < mesh->n_cells; i++) volume += f[i] * double(mesh->h_cell_volume(i));
    // Disk: pi (R^2 + e^2 / 20); sphere: 4/3 pi R^3 + pi R e^2 / 5 (from the smoothstep's second moment)
    const double exact = N_DIM == 2 ? PI * (0.09 + 0.01 / 20.0) : 4.0 / 3.0 * PI * 0.027 + PI * 0.3 * 0.01 / 5.0;
    EXPECT_NEAR(volume, exact, 2e-4 * exact);
}

TEST(RegionTest, RejectsInvalidRegions) {
    for (const std::string t : {"{type = \"blob\"}", "{type = \"sphere\", radius = 1}",
                                "{type = \"sphere\", center = [0, 0, 0], radius = -1}",
                                "{type = \"union\", regions = []}", "{type = \"difference\", a = {type = \"sphere\", "
                                                                    "center = [0, 0, 0], radius = 1}}",
                                "{type = \"cylinder\", center = [0, 0, 0], axis = [0, 0, 1], radius = 1, "
                                "inner_radius = 2}",
                                "{type = \"implicit\", f = \"x + q\"}",
                                "{type = \"sphere\", center = [0, 0, 0], radius = 1, rotate = {axes = [[1, 0, 0], "
                                "[1, 0, 0], [0, 0, 1]]}}",
                                "{type = \"sphere\", center = [0, 0, 0], radius = 1, edge = -1}"}) {
        EXPECT_ANY_THROW(make_region(t)) << t;
    }
}

TEST(RegionTest, RejectsRegionsOfTheSolutionThatAreNotComparisons) {
    const std::vector<std::pair<std::string, std::string>> cases = {
        {"{type = \"where\"}", "needs condition"},
        {"{type = \"where\", condition = \"T\"}", "is not a comparison"},
        {"{type = \"where\", condition = \"T == 1500\"}", "uses =="},
        {"{type = \"where\", condition = \"1 < T < 2\"}", "chains comparisons"},
        {"{type = \"where\", condition = \"T > \"}", "lacks a side"},
        {"{type = \"where\", condition = \"T > 1\", translate = [0.1, 0, 0]}", "transforms do not move"},
        {"{type = \"isosurface\", field = \"T\"}", "needs value"}};
    for (const auto & [table, message] : cases) {
        try {
            make_region(table);
            ADD_FAILURE() << table << " was accepted";
        } catch (const InputError & e) {
            EXPECT_NE(std::string(e.what()).find(message), std::string::npos) << table << ": " << e.what();
        }
    }
    const region::Region r = make_region("{type = \"isosurface\", field = \"T\", value = 1500}");
    EXPECT_EQ(r.dimension(), N_DIM - 1);
    EXPECT_TRUE(r.solution());
    EXPECT_FALSE(r.rigid());
}

TEST(RegionTest, EachTypeHasOneDimension) {
    const std::string c = N_DIM == 2 ? "center = [0.5, 0.5]" : "center = [0.5, 0.5, 0.5], normal = [0, 0, 1]";
    const std::vector<std::pair<std::string, int>> cases = {
        {"{type = \"circle\", " + c + ", radius = 0.2}", 1},
        {"{type = \"ellipse\", " + c + ", semi_axes = [0.2, 0.1]}", 1},
        {"{type = \"disk\", " + c + ", radius = 0.2}", 2},
        {"{type = \"annulus\", " + c + ", radius = 0.2, inner_radius = 0.1}", 2},
        {"{type = \"rectangle\", " + c + ", size = [0.2, 0.1]}", 2},
        {"{type = \"sphere\", center = [0.5, 0.5, 0.5], radius = 0.2}", N_DIM}};
    for (const auto & [table, dimension] : cases) {
        const region::Region r = make_region(table);
        EXPECT_EQ(r.dimension(), dimension) << table;
        EXPECT_EQ(r.closed(), dimension == 1) << table;
    }
    if constexpr (N_DIM == 2) {
        try {
            make_region("{type = \"box\", center = [0, 0], size = [1, 1]}");
            ADD_FAILURE() << "a 2D box was accepted";
        } catch (const InputError & e) {
            EXPECT_NE(std::string(e.what()).find("Use \"rectangle\""), std::string::npos) << e.what();
        }
    }
}

TEST(RegionTest, BoundaryAndInteriorAreInverses) {
    const auto mesh = coarse_unstructured_mesh();
    const std::string ball = N_DIM == 2 ? "{type = \"disk\", center = [0.45, 0.5], radius = 0.3}"
                                        : "{type = \"sphere\", center = [0.45, 0.5, 0.5], radius = 0.3}";
    const std::string box = N_DIM == 2 ? "{type = \"rectangle\", center = [0.6, 0.5], size = [0.3, 0.9]}"
                                       : "{type = \"box\", center = [0.6, 0.5, 0.5], size = [0.3, 0.9, 0.9]}";
    for (const std::string & table : {ball, "{type = \"difference\", a = " + ball + ", b = " + box + "}"}) {
        const std::vector<double> f = region::cell_fractions(*mesh, make_region(table));
        const region::Region boundary = make_region("{type = \"boundary\", of = " + table + "}");
        EXPECT_EQ(boundary.dimension(), N_DIM - 1);
        EXPECT_TRUE(boundary.closed());
        const std::string unfilled = table.substr(0, table.size() - 1) + ", filled = false}";
        EXPECT_EQ(make_region(unfilled).dimension(), N_DIM - 1);
        for (const std::string & inverse : {"{type = \"interior\", of = {type = \"boundary\", of = " + table + "}}",
                                            "{type = \"interior\", of = " + unfilled + "}"}) {
            EXPECT_EQ(region::cell_fractions(*mesh, make_region(inverse)), f) << inverse;
        }
    }
}

TEST(RegionTest, CurvesAreTheBoundariesOfFlatRegions) {
    const auto mesh = coarse_unstructured_mesh();
    if constexpr (N_DIM == 2) {
        // A circle and an ellipse are the boundaries of a disk and of an ellipsoid's slice
        const std::vector<double> disk =
            region::cell_fractions(*mesh, make_region("{type = \"disk\", center = [0.5, 0.5], radius = 0.3}"));
        EXPECT_EQ(region::cell_fractions(*mesh, make_region("{type = \"interior\", of = {type = \"circle\", "
                                                            "center = [0.5, 0.5], radius = 0.3}}")),
                  disk);
        EXPECT_EQ(region::cell_fractions(*mesh, make_region("{type = \"interior\", of = {type = \"disk\", "
                                                            "center = [0.5, 0.5], radius = 0.3, filled = false}}")),
                  disk);
        const region::Region ellipse =
            make_region("{type = \"interior\", of = {type = \"ellipse\", center = [0.5, 0.5], semi_axes = [0.3, 0.2]}}");
        EXPECT_EQ(region::cell_fractions(*mesh, ellipse),
                  region::cell_fractions(*mesh, make_region("{type = \"ellipsoid\", center = [0.5, 0.5], "
                                                            "semi_axes = [0.3, 0.2]}")));
    } else {
        // Flat surfaces have an edge curve, which is closed
        for (const std::string table : {"{type = \"rectangle\", center = [0.5, 0.5, 0.5], normal = [1, 1, 0], "
                                        "size = [0.4, 0.2], filled = false}",
                                        "{type = \"boundary\", of = {type = \"disk\", center = [0.5, 0.5, 0.5], "
                                        "normal = [0, 0, 1], radius = 0.3}}"}) {
            const region::Region edge = make_region(table);
            EXPECT_EQ(edge.dimension(), 1) << table;
            EXPECT_TRUE(edge.closed()) << table;
        }
        // An annulus has two edges, one piece where each circle of its region meets the plane
        const region::Region rings = make_region("{type = \"boundary\", of = {type = \"annulus\", center = [0, 0, 0], "
                                                 "normal = [0, 0, 1], radius = 2, inner_radius = 1}}");
        EXPECT_EQ(rings.dimension(), 1);
        EXPECT_EQ(rings.pieces().size(), 1u);
        EXPECT_EQ(rings.pieces()[0].carriers.size(), 2u);
    }
}

TEST(RegionTest, BoundariesAndInteriorsFollowTheDimensionRules) {
    const std::string c = N_DIM == 2 ? "center = [0, 0]" : "center = [0, 0, 0], normal = [0, 0, 1]";
    const std::string circle = "{type = \"circle\", " + c + ", radius = 1}";
    const std::string disk = "{type = \"disk\", " + c + ", radius = 1}";
    const std::string sphere = "{type = \"sphere\", center = [0, 0, 0], radius = 1}";
    auto error = [](const std::string & table) {
        try {
            make_region(table);
        } catch (const InputError & e) {
            return std::string(e.what());
        }
        return std::string("accepted");
    };
    // Closed regions have no boundary, open ones no interior, filled ones are already filled
    EXPECT_NE(error("{type = \"boundary\", of = " + circle + "}").find("closed curve, which has no boundary"),
              std::string::npos);
    EXPECT_NE(error("{type = \"boundary\", of = {type = \"boundary\", of = " + sphere + "}}").find("no boundary"),
              std::string::npos);
    EXPECT_NE(error("{type = \"interior\", of = " + sphere + "}").find("already"), std::string::npos);
    const std::string shell = sphere.substr(0, sphere.size() - 1) + ", filled = false}";
    EXPECT_NE(error("{type = \"interior\", of = {type = \"union\", regions = [" + shell + ", " + shell + "]}}")
                  .find("union"),
              std::string::npos);
    EXPECT_NE(error(circle.substr(0, circle.size() - 1) + ", filled = false}").find("{type = \"boundary\", of = ...}"),
              std::string::npos);
    EXPECT_NE(error(circle.substr(0, circle.size() - 1) + ", edge = 0.1}").find("edge"), std::string::npos);
    EXPECT_NE(error("{type = \"intersection\", regions = [" + circle + ", " + circle + "]}").find("combine by union"),
              std::string::npos);
    EXPECT_NE(error("{type = \"union\", regions = [" + circle + ", " + sphere + "]}").find("one dimension"),
              std::string::npos);
    if constexpr (N_DIM == 3) {
        EXPECT_NE(error("{type = \"interior\", of = " + disk + "}").find("not closed"), std::string::npos);
        EXPECT_NE(error("{type = \"interior\", of = " + circle + "}").find("is a curve; interior takes a closed surface"),
                  std::string::npos);
        EXPECT_NE(error("{type = \"boundary\", of = {type = \"boundary\", of = " + disk + "}}").find("no boundary"),
                  std::string::npos);
    } else {
        EXPECT_EQ(error("{type = \"interior\", of = " + circle + "}"), "accepted");
    }
}

TEST(RegionTest, MeshZonesAndTheDomainAreRegionsByName) {
    const auto mesh = coarse_unstructured_mesh();
    const region::MeshRegions automatic(*mesh);
    const auto names = automatic.names();
    EXPECT_EQ(names[0], "domain");
    EXPECT_NE(std::find(names.begin(), names.end(), "left"), names.end());
    auto region = [&](const std::string & table) {
        return region::read(parse_toml("r = " + table).at("r"), "r", nullptr, &automatic);
    };
    EXPECT_EQ(region::cell_fractions(*mesh, region("\"domain\"")), std::vector<double>(mesh->n_cells, 1.0));
    const region::Region left = region("\"left\"");
    EXPECT_EQ(left.dimension(), N_DIM - 1);
    EXPECT_FALSE(left.closed());
    // Shapes and regions of the mesh combine exactly: the domain minus a ball is the ball's complement
    const std::string ball = N_DIM == 2 ? "{type = \"disk\", center = [0.45, 0.5], radius = 0.3}"
                                        : "{type = \"sphere\", center = [0.45, 0.5, 0.5], radius = 0.3}";
    const std::vector<double> in = region::cell_fractions(*mesh, region(ball));
    const std::vector<double> out =
        region::cell_fractions(*mesh, region("{type = \"difference\", regions = [\"domain\", " + ball + "]}"));
    for (uint32_t c = 0; c < mesh->n_cells; c++) EXPECT_EQ(out[c], 1.0 - in[c]);
    EXPECT_EQ(region::cell_fractions(*mesh, region("{type = \"intersection\", regions = [\"domain\", " + ball + "]}")), in);
    EXPECT_EQ(region::cell_fractions(*mesh, region("{type = \"interior\", of = {type = \"boundary\", of = "
                                                   "{type = \"difference\", regions = [\"domain\", " + ball + "]}}}")),
              out);
    // The mesh's regions stay where they are, and have no smooth edge
    EXPECT_ANY_THROW(region("{type = \"union\", regions = [\"domain\"], translate = [1, 0, 0]}"));
    EXPECT_ANY_THROW(region("{type = \"union\", regions = [\"domain\", " + ball + "], edge = 0.1}"));
    EXPECT_ANY_THROW(region("{type = \"interior\", of = \"left\"}"));
    try {
        region("\"lefft\"");
        ADD_FAILURE() << "an unknown name was accepted";
    } catch (const InputError & e) {
        EXPECT_NE(std::string(e.what()).find("of the mesh (domain, "), std::string::npos) << e.what();
    }
}

TEST(RegionTest, TheInteriorOfClosedZonesIsTheCellsTheyEnclose) {
    auto mesh = std::make_shared<Mesh>();
#if N_DIM == 2
    mesh->init_file(write_temp_shared("mallard_region_annulus.msh", annulus_gmsh(4, 24)));
#else
    mesh->init_file(write_temp_shared("mallard_region_shell.msh", shell_gmsh(3, 2, false, false)));
#endif
    const region::MeshRegions automatic(*mesh);
    auto fractions = [&](const std::string & table) {
        return region::cell_fractions(*mesh, region::read(parse_toml("r = " + table).at("r"), "r", nullptr, &automatic));
    };
    EXPECT_TRUE(automatic.closed({"outer"}));
    EXPECT_TRUE(automatic.closed({"inner"}));
    EXPECT_TRUE(automatic.closed({"inner", "outer"}));
    // The outer wall encloses the fluid; the inner one only the hole
    EXPECT_EQ(fractions("{type = \"interior\", of = \"outer\"}"), std::vector<double>(mesh->n_cells, 1.0));
    EXPECT_EQ(fractions("{type = \"interior\", of = \"inner\"}"), std::vector<double>(mesh->n_cells, 0.0));
    EXPECT_EQ(fractions("{type = \"interior\", of = {type = \"boundary\", of = \"domain\"}}"),
              std::vector<double>(mesh->n_cells, 1.0));
}

TEST(RegionTest, CellZonesOfMeshFilesAreRegions) {
    // Two physical groups of cells split the unit square (cube) at x = 0.5
    const auto mesh = coarse_unstructured_mesh();
    std::vector<std::string> names = {"left_half", "right_half"};
    mesh->cell_zone_names = names;
    mesh->h_cell_zone.resize(mesh->n_cells);
    for (uint32_t c = 0; c < mesh->n_cells; c++) mesh->h_cell_zone[c] = mesh->h_cell_coords(c, 0) < 0.5_r ? 0 : 1;
    const region::MeshRegions automatic(*mesh);
    auto fractions = [&](const std::string & table) {
        return region::cell_fractions(*mesh, region::read(parse_toml("r = " + table).at("r"), "r", nullptr, &automatic));
    };
    const std::vector<double> left = fractions("\"left_half\""), right = fractions("\"right_half\"");
    for (uint32_t c = 0; c < mesh->n_cells; c++) {
        EXPECT_EQ(left[c], mesh->h_cell_zone[c] == 0 ? 1.0 : 0.0);
        EXPECT_EQ(left[c] + right[c], 1.0);
    }
    EXPECT_EQ(fractions("{type = \"union\", regions = [\"left_half\", \"right_half\"]}"), fractions("\"domain\""));
    // A shape minus another shape and a cell zone: the shapes' difference, exact where both surfaces cut a cell
    const std::string ball = N_DIM == 2 ? "{type = \"disk\", center = [0.45, 0.5], radius = 0.3}"
                                        : "{type = \"sphere\", center = [0.45, 0.5, 0.5], radius = 0.3}";
    const std::string cut = N_DIM == 2 ? "{type = \"half_space\", point = [0.45, 0.55], normal = [0.3, 1]}"
                                       : "{type = \"half_space\", point = [0.45, 0.55, 0.5], normal = [0.3, 1, 0.2]}";
    const std::vector<double> shapes = fractions("{type = \"difference\", regions = [" + ball + ", " + cut + "]}");
    const std::vector<double> clipped =
        fractions("{type = \"difference\", regions = [" + ball + ", " + cut + ", \"right_half\"]}");
    for (uint32_t c = 0; c < mesh->n_cells; c++) EXPECT_EQ(clipped[c], right[c] == 1.0 ? 0.0 : shapes[c]) << c;
    // A cell zone with the name of a boundary zone, or of the domain, is an error naming it
    for (const std::string clash : {"left", "domain"}) {
        mesh->cell_zone_names = {clash, "right_half"};
        try {
            const region::MeshRegions clashing(*mesh);
            ADD_FAILURE() << clash << " was accepted";
        } catch (const InputError & e) {
            EXPECT_NE(std::string(e.what()).find("cell zone \"" + clash + "\""), std::string::npos) << e.what();
        }
    }
}

TEST(RegionTest, ReportsKeysTheRegionDoesNotRead) {
    const std::string second = N_DIM == 2 ? "{type = \"annulus\", center = [0, 0], radius = 2, inner_radius = 1, "
                                            "axis = [1, 0, 0]}"
                                          : "{type = \"box\", center = [0, 0, 0], size = [1, 1, 1], axis = [1, 0, 0]}";
    const Input input = parse_toml("r = {type = \"union\", regions = [{type = \"sphere\", center = [0, 0, 0], "
                                   "raduis = 1, radius = 1}, " + second + "]}");
    const region::Region r = region::read(input.at("r"), "r");
    std::vector<std::string> unused;
    for (const Diagnostic & d : unused_keys(input)) unused.push_back(d.key);
    EXPECT_EQ(unused, (std::vector<std::string>{"r.regions[0].raduis", "r.regions[1].axis"}));
}

TEST(RegionTest, ReadsLengthsAndAnglesWithUnits) {
    const std::string rotate = N_DIM == 2 ? "\"90 deg\"" : "{axis = [0, 0, 1], angle = \"90 deg\"}";
    const auto r = make_region(std::string("{type = \"") + (N_DIM == 2 ? "rectangle" : "box") + "\", center = [\"50 cm\", 0, 0], size = [\"2 m\", \"100 mm\", 1], "
                               "rotate = " + rotate + ", edge = \"0 mm\"}");
    // Rotated by 90 degrees about z through the origin, the box spans |y - 0.5| < 1 and |x| < 0.05
    const double inside[3] = {0.04, 1.4, 0.0}, outside[3] = {0.06, 0.5, 0.0};
    EXPECT_LT(r.distance(inside), 0.0);
    EXPECT_GT(r.distance(outside), 0.0);
    EXPECT_ANY_THROW(make_region("{type = \"sphere\", center = [0, 0, 0], radius = \"1 s\"}"));
}
