/**
 * @file les_test.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Subgrid-scale models of large-eddy simulation and their coupling to the solver.
 * @version 0.1
 * @date 2026-10-05
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include <gtest/gtest.h>
#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <functional>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "data_paths.h"
#include "exact_riemann.h"
#include "flux_functor.h"
#include "input.h"
#include "les.h"
#include "solver.h"
#include "test_fixtures.h"

namespace {

using Gradient = std::array<std::array<double, 3>, 3>;

const SGSModel MODELS[] = {SGSModel::SMAGORINSKY, SGSModel::WALE, SGSModel::VREMAN, SGSModel::SIGMA};

double D(const SGSModel model, const Gradient & g) {
    double a[3][3];
    for (size_t i = 0; i < 3; i++) {
        for (size_t j = 0; j < 3; j++) a[i][j] = g[i][j];
    }
    return LES::operator_of(model, a);
}

Gradient zero() { return Gradient{}; }

Gradient matmul(const Gradient & a, const Gradient & b) {
    Gradient c{};
    for (size_t i = 0; i < 3; i++) {
        for (size_t j = 0; j < 3; j++) {
            for (size_t k = 0; k < 3; k++) c[i][j] += a[i][k] * b[k][j];
        }
    }
    return c;
}

Gradient transpose(const Gradient & a) {
    Gradient t{};
    for (size_t i = 0; i < 3; i++) {
        for (size_t j = 0; j < 3; j++) t[i][j] = a[j][i];
    }
    return t;
}

const Gradient GENERIC = {{{-0.7819, -0.2572, 0.0081}, {-0.2756, 1.2941, 1.0067}, {-2.7112, -1.8890, -0.1748}}};

/** @brief Eigenvalues of a symmetric 3x3 matrix by cyclic Jacobi rotations, descending. */
std::array<double, 3> jacobi_eigenvalues(Gradient a) {
    for (size_t sweep = 0; sweep < 50; sweep++) {
        for (size_t p = 0; p < 2; p++) {
            for (size_t q = p + 1; q < 3; q++) {
                if (std::abs(a[p][q]) < 1e-300) continue;
                const double theta = 0.5 * std::atan2(2.0 * a[p][q], a[q][q] - a[p][p]);
                const double c = std::cos(theta), s = std::sin(theta);
                Gradient r = {{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
                r[p][p] = c;
                r[q][q] = c;
                r[p][q] = s;
                r[q][p] = -s;
                a = matmul(transpose(r), matmul(a, r));
            }
        }
    }
    std::array<double, 3> e = {a[0][0], a[1][1], a[2][2]};
    std::sort(e.begin(), e.end(), std::greater<double>());
    return e;
}

} // namespace

TEST(LESModels, PureShearHasNoEddyViscosityExceptSmagorinsky) {
    const double s = 3.7;
    Gradient g = zero();
    g[0][1] = s;
    EXPECT_NEAR(D(SGSModel::SMAGORINSKY, g), s, 1e-14 * s);
    for (const SGSModel model : {SGSModel::WALE, SGSModel::VREMAN, SGSModel::SIGMA}) {
        EXPECT_LT(D(model, g), 1e-12 * s) << int(model);
    }
}

TEST(LESModels, SolidRotationHasNoEddyViscosityForSigmaAndSmagorinskyOnly) {
    const double w = 2.3;
    Gradient g = zero();
    g[0][1] = -w;
    g[1][0] = w;
    EXPECT_EQ(D(SGSModel::SMAGORINSKY, g), 0.0);
    EXPECT_LT(D(SGSModel::SIGMA, g), 1e-12 * w);
    // S = 0 and S^d = w^2 diag(-1/3, -1/3, 2/3): (S^d:S^d)^(1/4) = (2/3)^(1/4) w
    EXPECT_NEAR(D(SGSModel::WALE, g), std::pow(2.0 / 3.0, 0.25) * w, 1e-13 * w);
    // b = w^2 diag(1, 1, 0), B = w^4, a:a = 2 w^2
    EXPECT_NEAR(D(SGSModel::VREMAN, g), w / std::sqrt(2.0), 1e-13 * w);
}

TEST(LESModels, SigmaVanishesForExpansionsAndTwoComponentFlows) {
    Gradient isotropic = zero(), axisymmetric = zero(), planar = GENERIC;
    for (size_t i = 0; i < 3; i++) isotropic[i][i] = 1.5;
    axisymmetric[0][0] = axisymmetric[1][1] = -0.8;
    axisymmetric[2][2] = 1.6;
    for (size_t i = 0; i < 3; i++) planar[2][i] = planar[i][2] = 0.0;
    const double scale = D(SGSModel::SMAGORINSKY, GENERIC);
    EXPECT_LT(D(SGSModel::SIGMA, isotropic), 1e-12 * scale);
    EXPECT_LT(D(SGSModel::SIGMA, planar), 1e-12 * scale);
    // Eigenvalues of a repeated pair from the characteristic polynomial are accurate to sqrt(epsilon)
    EXPECT_LT(D(SGSModel::SIGMA, axisymmetric), 1e-7 * scale);
    // WALE vanishes only for the isotropic one (g^2 is then isotropic too)
    for (const Gradient & g : {axisymmetric, planar}) EXPECT_GT(D(SGSModel::WALE, g), 1e-3 * scale);
    for (const Gradient & g : {isotropic, axisymmetric, planar}) EXPECT_GT(D(SGSModel::VREMAN, g), 1e-3 * scale);
}

TEST(LESModels, SigmaUsesTheSingularValuesOfTheGradient) {
    Gradient g = GENERIC;
    // Add a nearly repeated pair of singular values too
    Gradient near = zero();
    near[0][0] = 2.0;
    near[1][1] = 2.0 + 1e-4;
    near[2][2] = 0.5;
    near[0][1] = 0.3;
    for (const Gradient & a : {g, near}) {
        const auto lambda = jacobi_eigenvalues(matmul(transpose(a), a));
        const double s1 = std::sqrt(lambda[0]), s2 = std::sqrt(lambda[1]), s3 = std::sqrt(lambda[2]);
        const double expected = s3 * (s1 - s2) * (s2 - s3) / (s1 * s1);
        EXPECT_NEAR(D(SGSModel::SIGMA, a), expected, 1e-10 * s1);
    }
    EXPECT_GT(D(SGSModel::SIGMA, g), 0.0);
}

TEST(LESModels, EddyViscosityIsRotationAndFrameInvariant) {
    // R = exp of a skew matrix, through Rodrigues' formula
    const double axis[3] = {0.48, -0.64, 0.6}, angle = 1.1;
    Gradient K = {{{0, -axis[2], axis[1]}, {axis[2], 0, -axis[0]}, {-axis[1], axis[0], 0}}};
    Gradient R = matmul(K, K);
    for (size_t i = 0; i < 3; i++) {
        for (size_t j = 0; j < 3; j++) R[i][j] = (i == j) + std::sin(angle) * K[i][j] + (1 - std::cos(angle)) * R[i][j];
    }
    const Gradient rotated = matmul(R, matmul(GENERIC, transpose(R)));
    for (const SGSModel model : MODELS) {
        EXPECT_NEAR(D(model, rotated), D(model, GENERIC), 1e-12 * D(SGSModel::SMAGORINSKY, GENERIC)) << int(model);
    }
}

TEST(LESModels, EddyViscosityScalesWithTheConstantGradientAndFilterWidth) {
    double g[3][3], g2[3][3];
    for (size_t i = 0; i < 3; i++) {
        for (size_t j = 0; j < 3; j++) {
            g[i][j] = GENERIC[i][j];
            g2[i][j] = 2.0 * GENERIC[i][j];
        }
    }
    for (const SGSModel model : MODELS) {
        LES les;
        les.model = model;
        les.C = 0.3_r;
        const double base = static_cast<double>(les.nu_t(g, 0.1_r));
        const double coefficient = model == SGSModel::VREMAN ? 0.3 : 0.09;
        EXPECT_NEAR(base, coefficient * 0.01 * LES::operator_of(model, g), precision_tol<double>(1e-14, 1e-6) * base);
        EXPECT_NEAR(static_cast<double>(les.nu_t(g2, 0.1_r)), 2.0 * base, precision_tol<double>(1e-12, 1e-5) * base);
        EXPECT_NEAR(static_cast<double>(les.nu_t(g, 0.2_r)), 4.0 * base, precision_tol<double>(1e-12, 1e-5) * base);
    }
}

TEST(LESModels, NearWallEddyViscosityGrowsAsTheCubeOfTheWallDistanceForWALEAndSigma) {
    // Incompressible near-wall expansion: u, w ~ y, v ~ y^2, so du/dy and dw/dy
    // are O(1), dv/dx and dv/dz O(y^2), everything else O(y)
    Gradient G0 = zero(), G1 = {{{0.4, -0.2, 0.3}, {0.0, -0.5, 0.0}, {0.1, 0.6, 0.1}}},
             G2 = {{{0.2, 0.1, -0.3}, {0.5, 0.2, -0.4}, {0.3, -0.2, 0.1}}};
    G0[0][1] = 1.3;
    G0[2][1] = -0.7;
    auto at = [&](double y) {
        Gradient g;
        for (size_t i = 0; i < 3; i++) {
            for (size_t j = 0; j < 3; j++) g[i][j] = G0[i][j] + y * G1[i][j] + y * y * G2[i][j];
        }
        return g;
    };
    auto exponent = [&](SGSModel m) { return std::log2(D(m, at(2e-3)) / D(m, at(1e-3))); };
    EXPECT_NEAR(exponent(SGSModel::SIGMA), 3.0, 0.01);
    EXPECT_NEAR(exponent(SGSModel::WALE), 3.0, 0.01);
    EXPECT_NEAR(exponent(SGSModel::VREMAN), 1.0, 0.01);
    EXPECT_NEAR(exponent(SGSModel::SMAGORINSKY), 0.0, 0.01);
}

namespace {

const double TWO_PI = 6.283185307179586;

/** @brief Periodic box [0, 1]^d with a smooth vortical field; viscous perfect gas with R = 1. */
std::string periodic_box(const std::string & mesh, uint32_t n, const std::string & les, const std::string & extra = "",
                         const std::string & run = "n_steps = 10\ncfl = 0.5\n", double mu = 1e-3) {
    std::ostringstream s;
    s << "[run]\n" << run << "[mesh]\ntype = \"" << mesh << "\"\nNx = " << n << "\nNy = " << n << "\nLx = 1.0\nLy = 1.0\n";
    if constexpr (N_DIM == 3) {
        s << "Nz = " << n << "\nLz = 1.0\n[[periodic]]\nzones = [\"left\", \"right\"]\n[[periodic]]\nzones = [\"bottom\", \"top\"]\n[[periodic]]\nzones = [\"back\", \"front\"]\n";
        s << "[initialize]\ntype = \"analytical\"\nrho = \"1.0 + 0.1 * sin(6.283185307179586 * (x + y + z))\"\n"
             "p = \"10.0\"\nu = [\"sin(6.283185307179586 * x) * cos(6.283185307179586 * y) * cos(6.283185307179586 * z)\", "
             "\"-cos(6.283185307179586 * x) * sin(6.283185307179586 * y) * cos(6.283185307179586 * z)\", "
             "\"0.5 * sin(6.283185307179586 * x)\"]\n";
    } else {
        s << "[[periodic]]\nzones = [\"left\", \"right\"]\n[[periodic]]\nzones = [\"bottom\", \"top\"]\n";
        s << "[initialize]\ntype = \"analytical\"\nrho = \"1.0 + 0.1 * sin(6.283185307179586 * (x + y))\"\np = \"10.0\"\n"
             "u = [\"sin(6.283185307179586 * x) * cos(6.283185307179586 * y) + 0.3 * sin(12.566370614359172 * y + 1)\", "
             "\"-cos(6.283185307179586 * x) * sin(6.283185307179586 * y) + 0.2 * cos(12.566370614359172 * x)\"]\n";
    }
    s << "[numerics]\nriemann_solver = \"HLLC\"\n[numerics.face_reconstruction]\ntype = \"MUSCL\"\nlimiter = \"none\"\n"
      << "[physics]\ntype = \"navier_stokes\"\ngamma = 1.4\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\nmu = " << mu
      << "\nPr = 0.72\n[output]\ncheck_interval = 1000000\n"
      << les << extra;
    return s.str();
}

/** @brief Velocity gradient g[i][j] = d u_i / d x_j of the periodic_box field at x. */
Gradient box_gradient(const double * x) {
    const double k = TWO_PI;
    Gradient g{};
    if constexpr (N_DIM == 3) {
        const double sx = std::sin(k * x[0]), cx = std::cos(k * x[0]), sy = std::sin(k * x[1]), cy = std::cos(k * x[1]),
                     sz = std::sin(k * x[2]), cz = std::cos(k * x[2]);
        g[0] = {k * cx * cy * cz, -k * sx * sy * cz, -k * sx * cy * sz};
        g[1] = {k * sx * sy * cz, -k * cx * cy * cz, k * cx * sy * sz};
        g[2] = {0.5 * k * std::cos(k * x[0]), 0.0, 0.0};
    } else {
        const double sx = std::sin(k * x[0]), cx = std::cos(k * x[0]), sy = std::sin(k * x[1]), cy = std::cos(k * x[1]);
        g[0] = {k * cx * cy, -k * sx * sy + 0.3 * 2 * k * std::cos(2 * k * x[1] + 1), 0.0};
        g[1] = {k * sx * sy - 0.2 * 2 * k * std::sin(2 * k * x[0]), -k * cx * cy, 0.0};
    }
    return g;
}

/** @brief tau : grad u / mu for the deviatoric stress tau = mu (g + g^T - 2/3 div I). */
double dissipation_per_viscosity(const Gradient & g) {
    double div = g[0][0] + g[1][1] + g[2][2], sum = 0.0;
    for (size_t i = 0; i < 3; i++) {
        for (size_t j = 0; j < 3; j++) sum += (g[i][j] + g[j][i] - (i == j ? 2.0 / 3.0 * div : 0.0)) * g[i][j];
    }
    return sum;
}

const std::string MESH = N_DIM == 2 ? "cartesian_tri" : "cartesian_tet";
const std::string LES_DEFAULT = N_DIM == 2 ? "[les]\nmodel = \"wale\"\n" : "[les]\nmodel = \"sigma\"\n";

std::unique_ptr<Solver> make_solver(const std::string & input) {
    auto solver = std::make_unique<Solver>();
    solver->init(parse_toml(input));
    return solver;
}

double kinetic_energy(const Solver & solver) {
    const auto mesh = solver.get_mesh();
    double sum = 0.0;
    for (uint32_t c = 0; c < mesh->n_owned(); c++) {
        double m2 = 0.0;
        FOR_I_DIM m2 += double(solver.h_conservatives(c, 1 + i)) * double(solver.h_conservatives(c, 1 + i));
        sum += 0.5 * m2 / double(solver.h_conservatives(c, 0)) * double(mesh->h_cell_measure(c));
    }
    return sum;
}

} // namespace

TEST(LESSolver, EddyViscosityUsesTheCellVolumeAsFilterWidth) {
    // A linear velocity field, whose least-squares gradients are exact away
    // from boundaries, on cells whose edges, areas and volumes all differ
    std::ostringstream s;
    const uint32_t nx = 12, ny = 7;
    s << "[run]\nn_steps = 1\ncfl = 0.5\n[mesh]\ntype = \"" << MESH << "\"\nNx = " << nx << "\nNy = " << ny
      << "\nLx = 1.3\nLy = 0.6\n"
      << (N_DIM == 3 ? "Nz = 5\nLz = 0.45\n" : "")
      << "[initialize]\ntype = \"analytical\"\nrho = \"2.0\"\np = \"10.0\"\n"
      << (N_DIM == 3 ? "u = [\"0.3 * x - 0.7 * y + 0.2 * z\", \"0.9 * x + 0.1 * y - 0.4 * z\", \"-0.5 * x + 0.6 * y - 0.4 * z\"]\n"
                     : "u = [\"0.3 * x - 0.7 * y\", \"0.9 * x + 0.1 * y\"]\n")
      << "[numerics]\nriemann_solver = \"HLLC\"\n[numerics.face_reconstruction]\ntype = \"FO\"\n"
      << "[physics]\ntype = \"navier_stokes\"\ngamma = 1.4\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\nmu = 1e-3\n"
      << "[output]\ncheck_interval = 1000000\n[les]\nmodel = \"wale\"\nC = 0.4\nPr_t = 0.6\nfilter_width = \"volume\"\n";
    for (const char * side : {"left", "right", "bottom", "top", "back", "front"}) {
        if (N_DIM == 2 && (std::string(side) == "back" || std::string(side) == "front")) continue;
        s << "[[boundaries]]\nname = \"" << side << "\"\ntype = \"outlet_extrapolation\"\n";
    }
    auto solver = make_solver(s.str());
    solver->copy_device_to_host();
    Gradient g{};
    g[0] = {0.3, -0.7, N_DIM == 3 ? 0.2 : 0.0};
    g[1] = {0.9, 0.1, N_DIM == 3 ? -0.4 : 0.0};
    if (N_DIM == 3) g[2] = {-0.5, 0.6, -0.4};
    const double d = D(SGSModel::WALE, g);
    const auto mesh = solver->get_mesh();
    const auto & sgs = solver->get_les_coefficients();
    const double h = 0.6 / ny;
    uint32_t checked = 0;
    for (uint32_t c = 0; c < mesh->n_owned(); c++) {
        const double x = double(mesh->h_cell_coords(c, 0)), y = double(mesh->h_cell_coords(c, 1));
        bool interior = x > 2 * h && x < 1.3 - 2 * h && y > 2 * h && y < 0.6 - 2 * h;
        if constexpr (N_DIM == 3) interior = interior && double(mesh->h_cell_coords(c, 2)) > 2 * h && double(mesh->h_cell_coords(c, 2)) < 0.45 - 2 * h;
        if (!interior) continue;
        const double V = double(mesh->h_cell_volume(c));
        const double mu_t = 2.0 * 0.16 * std::pow(V, 2.0 / N_DIM) * d;
        EXPECT_NEAR(sgs(c, 0), mu_t, precision_tol<double>(1e-9, 1e-4) * mu_t) << "cell " << c;
        EXPECT_NEAR(sgs(c, 1), 3.5 * mu_t / 0.6, precision_tol<double>(1e-9, 1e-4) * 3.5 * mu_t / 0.6);
        checked++;
    }
    EXPECT_GT(comm::allreduce(checked, comm::Op::SUM), 10u);
}

TEST(LESModels, ScottiFactorOfTheAspectRatios) {
    // Scotti, Meneveau & Lilly (1993): 1 for cubes, about 1.2 and 1.4 for aspect ratios 5 and 10
    EXPECT_DOUBLE_EQ(LES::scotti_factor(1.0, 1.0, 1.0), 1.0);
    EXPECT_NEAR(LES::scotti_factor(1.0, 1.0, 5.0), 1.198, 1e-3);
    EXPECT_NEAR(LES::scotti_factor(1.0, 1.0, 10.0), 1.420, 1e-3);
    // Only the ratios count
    EXPECT_DOUBLE_EQ(LES::scotti_factor(0.2, 0.5, 2.0), LES::scotti_factor(1.0, 2.5, 10.0));
}

#if Mallard_DIM == 3

TEST(LESSolver, ScottiWidthUsesTheExtentsOfEachCell) {
    // Boxes of 0.1 x 0.02 x 0.05 and a linear velocity: the eddy viscosity grows by the factor squared of
    // the extents' ratios (0.2, 0.5), against the volume width
    auto input = [](const std::string & width) {
        std::ostringstream s;
        s << "[run]\nn_steps = 1\ncfl = 0.5\n[mesh]\ntype = \"cartesian\"\nNx = 8\nNy = 20\nNz = 10\n"
          << "Lx = 0.8\nLy = 0.4\nLz = 0.5\n[[periodic]]\nzones = [\"left\", \"right\"]\n[[periodic]]\nzones = [\"bottom\", \"top\"]\n[[periodic]]\nzones = [\"back\", \"front\"]\n"
          << "[initialize]\ntype = \"analytical\"\nrho = \"2.0\"\np = \"10.0\"\n"
          << "u = [\"0.4 * sin(7.853981633974483 * y)\", \"0.3 * sin(12.566370614359172 * z)\", "
             "\"0.2 * sin(7.853981633974483 * x)\"]\n"
          << "[numerics]\nriemann_solver = \"HLLC\"\n[numerics.face_reconstruction]\ntype = \"FO\"\n"
          << "[physics]\ntype = \"navier_stokes\"\ngamma = 1.4\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\nmu = 1e-3\n"
          << "[output]\ncheck_interval = 1000000\n[les]\nmodel = \"vreman\"\n" << width;
        return make_solver(s.str());
    };
    auto volume = input("filter_width = \"volume\"\n");
    auto scotti = input("filter_width = \"scotti\"\n");
    volume->copy_device_to_host();
    scotti->copy_device_to_host();
    const double f = LES::scotti_factor(0.02, 0.05, 0.1);
    EXPECT_GT(f, 1.1);
    const auto & a = volume->get_les_coefficients();
    const auto & b = scotti->get_les_coefficients();
    uint32_t checked = 0;
    for (uint32_t c = 0; c < volume->get_mesh()->n_owned(); c++) {
        if (double(a(c, 0)) < 1e-12) continue;
        EXPECT_NEAR(double(b(c, 0)), f * f * double(a(c, 0)), precision_tol<double>(1e-12, 1e-5) * f * f * double(a(c, 0)) + 1e-300) << "cell " << c;
        checked++;
    }
    EXPECT_GT(checked, 100u);
}

#endif

namespace {

/** @brief <L:M> / <M:M> of the dynamic procedure after one step of a periodic box of side length with velocity scale u0 plus u_shift. */
double dynamic_constant(const std::string & model, double length, double u0, double u_shift) {
    std::ostringstream s;
    const double k = 6.283185307179586 / length;
    // Modulated plane waves (sums of plain plane waves give <L:M> = 0 exactly), arbitrary phases per component
    const int waves[4][3] = {{1, 2, 0}, {0, 1, 3}, {2, -1, 1}, {3, 1, -2}};
    auto component = [&](int i) {
        std::ostringstream m;
        m << std::setprecision(17) << u_shift;
        for (int w = 0; w < 4; w++) {
            m << " + " << u0 * (1.0 + 0.3 * i - 0.2 * w) << " * sin(" << k << " * (" << waves[w][0] << " * x + "
              << waves[w][1] << " * y" << (N_DIM == 3 ? " + " + std::to_string(waves[w][2]) + " * z" : std::string())
              << ") + " << 0.7 * i + 1.3 * w << ") * (1.2 + cos(" << k << " * (x - 2 * y) + " << w << "))";
        }
        return m.str();
    };
    s << std::setprecision(17) << "[run]\nn_steps = 1\ncfl = 0.1\n[mesh]\ntype = \"cartesian\"\nNx = 12\nNy = 12\n"
      << "Lx = " << length << "\nLy = " << length << "\n"
      << (N_DIM == 3 ? "Nz = 12\nLz = " + std::to_string(length) + "\n[[periodic]]\nzones = [\"left\", \"right\"]\n[[periodic]]\nzones = [\"bottom\", \"top\"]\n[[periodic]]\nzones = [\"back\", \"front\"]\n"
                     : std::string("[[periodic]]\nzones = [\"left\", \"right\"]\n[[periodic]]\nzones = [\"bottom\", \"top\"]\n"))
      << "[initialize]\ntype = \"analytical\"\nrho = \"1.0\"\np = \"100.0\"\n";
    if constexpr (N_DIM == 3) {
        s << "u = [\"" << component(0) << "\", \"" << component(1) << "\", \"" << component(2) << "\"]\n";
    } else {
        s << "u = [\"" << component(0) << "\", \"" << component(1) << "\"]\n";
    }
    s << "[numerics]\nriemann_solver = \"HLLC\"\n[numerics.face_reconstruction]\ntype = \"FO\"\n"
      << "[physics]\ntype = \"navier_stokes\"\ngamma = 1.4\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\nmu = 1e-6\n"
      << "[output]\ncheck_interval = 1000000\n[les]\nmodel = \"" << model << "\"\ndynamic = true\n";
    auto solver = make_solver(s.str());
    solver->run();
    return solver->les_dynamic_ratio();
}

} // namespace

TEST(LESSolver, DynamicConstantIsGalileanAndScaleInvariant) {
    // L, M and so C depend on velocity differences only, and C^2 = <L:M> / <M:M> is dimensionless: a
    // missing Delta^2, a test-filter width in the wrong units or a non-central L would break these
    const std::string model = N_DIM == 3 ? "sigma" : "wale";
    const double c = dynamic_constant(model, 1.0, 1.0, 0.0);
    EXPECT_GT(std::abs(c), 1e-3);
    EXPECT_NEAR(dynamic_constant(model, 1.0, 1.0, 0.7), c, precision_tol<double>(1e-6, 2e-2) * std::abs(c));
    EXPECT_NEAR(dynamic_constant(model, 10.0, 1.0, 0.0), c, precision_tol<double>(1e-6, 2e-2) * std::abs(c));
    EXPECT_NEAR(dynamic_constant(model, 1.0, 5.0, 0.0), c, precision_tol<double>(1e-6, 2e-2) * std::abs(c)) << c;
}

TEST(LESSolver, BudgetSplitsTheKineticEnergyRateOfTheRightHandSide) {
    const uint32_t n = N_DIM == 2 ? 32 : 24;
    auto solver = make_solver(periodic_box("cartesian", n, "[les]\nmodel = \"wale\"\nC = 0.5\n", "", "n_steps = 1\ncfl = 0.5\n"));
    const KineticEnergyBudget b = solver->kinetic_energy_budget();
    const auto mesh = solver->get_mesh();

    State rhs("rhs", mesh->n_cells, 0);
    solver->calc_rhs(solver->state(), rhs, 0.0_r);
    solver->copy_device_to_host();
    auto h_rhs = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), rhs.flow);
    double total = 0.0, viscous = 0.0, sgs = 0.0, scale = 0.0;
    const auto & coefficients = solver->get_les_coefficients();
    for (uint32_t c = 0; c < mesh->n_owned(); c++) {
        const double rho = double(solver->h_conservatives(c, 0)), V = double(mesh->h_cell_measure(c));
        double u[N_DIM], u2 = 0.0, work = 0.0;
        FOR_I_DIM {
            u[i] = double(solver->h_conservatives(c, 1 + i)) / rho;
            u2 += u[i] * u[i];
            work += u[i] * double(h_rhs(c, 1 + i));
        }
        total += (work - 0.5 * u2 * double(h_rhs(c, 0))) * V;
        double x[3] = {};
        FOR_I_DIM x[i] = double(mesh->h_cell_coords(c, i));
        const double phi = dissipation_per_viscosity(box_gradient(x)) * V;
        viscous -= 1e-3 * phi;
        sgs -= double(coefficients(c, 0)) * phi;
        scale += std::abs(work * V);
    }
    const auto sums = comm::allreduce(std::array<double, 4>{total, viscous, sgs, scale}, comm::Op::SUM);
    total = sums[0];
    viscous = sums[1];
    sgs = sums[2];
    scale = sums[3];
    // The three parts add up to the whole convective and diffusive rate
    EXPECT_NEAR(b.convective + b.viscous + b.sgs, total, precision_tol<double>(1e-10, 1e-4) * scale);
    // Each diffusive part is the dissipation of its own stress, -int tau : grad u dV
    EXPECT_LT(b.sgs, 0.0);
    EXPECT_NEAR(b.sgs, sgs, 0.08 * std::abs(sgs));
    EXPECT_NEAR(b.viscous, viscous, 0.08 * std::abs(viscous));
}

namespace {

/**
 * @brief A box of n^d cells with outflow boundaries and a cubic velocity field at uniform density and pressure,
 *        TENO of order 4 (whose central polynomials hold cubics exactly) and Smagorinsky's model.
 */
std::string cubic_box(const uint32_t n, const std::string & les, const std::string & teno = "") {
    std::ostringstream s;
    s << "[run]\nn_steps = 1\ncfl = 0.5\n[mesh]\ntype = \"cartesian\"\nNx = " << n << "\nNy = " << n
      << "\nLx = 1.0\nLy = 1.0\n" << (N_DIM == 3 ? "Nz = " + std::to_string(n) + "\nLz = 1.0\n" : "")
      << "[initialize]\ntype = \"analytical\"\nrho = \"1.0\"\np = \"10.0\"\n"
      << (N_DIM == 3 ? "u = [\"0.3 * x^3 - 0.5 * x * y^2 + 0.2 * z^2\", \"0.4 * y^3 + 0.6 * x^2 * z\", "
                       "\"-0.2 * z^3 + 0.5 * x * y * z\"]\n"
                     : "u = [\"0.3 * x^3 - 0.5 * x * y^2\", \"0.4 * y^3 + 0.6 * x^2 * y\"]\n");
    for (const char * side : {"left", "right", "bottom", "top", "back", "front"}) {
        if (N_DIM == 2 && (std::string(side) == "back" || std::string(side) == "front")) continue;
        s << "[[boundaries]]\nname = \"" << side << "\"\ntype = \"outlet_extrapolation\"\n";
    }
    s << "[numerics]\nriemann_solver = \"HLLC\"\n[numerics.face_reconstruction]\ntype = \"TENO\"\norder = 4\n" << teno
      << "[physics]\ntype = \"navier_stokes\"\ngamma = 1.4\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\nmu = 1e-3\n"
      << "[output]\ncheck_interval = 1000000\n" << les;
    return s.str();
}

Gradient cubic_gradient(const double * x) {
    Gradient g{};
    if constexpr (N_DIM == 3) {
        g[0] = {0.9 * x[0] * x[0] - 0.5 * x[1] * x[1], -x[0] * x[1], 0.4 * x[2]};
        g[1] = {1.2 * x[0] * x[2], 1.2 * x[1] * x[1], 0.6 * x[0] * x[0]};
        g[2] = {0.5 * x[1] * x[2], 0.5 * x[0] * x[2], -0.6 * x[2] * x[2] + 0.5 * x[0] * x[1]};
    } else {
        g[0] = {0.9 * x[0] * x[0] - 0.5 * x[1] * x[1], -x[0] * x[1], 0.0};
        g[1] = {1.2 * x[0] * x[1], 1.2 * x[1] * x[1] + 0.6 * x[0] * x[0], 0.0};
    }
    return g;
}

/** @brief Whether the cell is at least `margin` from the boundaries of [0, 1]^d, beyond the one-sided stencils. */
bool interior(const Mesh & mesh, const uint32_t c, const double margin) {
    FOR_I_DIM {
        const double x = double(mesh.h_cell_coords(c, i));
        if (x < margin || x > 1.0 - margin) return false;
    }
    return true;
}

const std::string SMAGORINSKY = "[les]\nmodel = \"smagorinsky\"\nC = 0.2\nfilter_width = \"volume\"\n";

} // namespace

TEST(LESReconstructionGradients, EddyViscosityOfACubicFieldIsExact) {
    // TENO's central polynomials of degree 3 hold the cubic field, so their gradient at the centroid is the
    // field's: the eddy viscosity is the model's of the exact gradient, which least squares misses at O(h^2)
    const uint32_t n = N_DIM == 2 ? 16 : 10;
    auto polynomial = make_solver(cubic_box(n, SMAGORINSKY + "gradients = \"reconstruction\"\n"));
    auto least_squares = make_solver(cubic_box(n, SMAGORINSKY));
    polynomial->copy_device_to_host();
    least_squares->copy_device_to_host();
    const auto mesh = polynomial->get_mesh();
    double worst_polynomial = 0.0, worst_least_squares = 0.0;
    uint32_t checked = 0;
    for (uint32_t c = 0; c < mesh->n_owned(); c++) {
        if (!interior(*mesh, c, 0.3)) continue;
        double x[3] = {};
        FOR_I_DIM x[i] = double(mesh->h_cell_coords(c, i));
        const double delta = std::pow(double(mesh->h_cell_measure(c)), 1.0 / N_DIM);
        const double exact = 0.2 * 0.2 * delta * delta * D(SGSModel::SMAGORINSKY, cubic_gradient(x));
        worst_polynomial = std::max(worst_polynomial,
                                    std::abs(double(polynomial->get_les_coefficients()(c, 0)) - exact) / exact);
        worst_least_squares = std::max(worst_least_squares,
                                       std::abs(double(least_squares->get_les_coefficients()(c, 0)) - exact) / exact);
        checked++;
    }
    ASSERT_GT(comm::allreduce(checked, comm::Op::SUM), 0u);
    EXPECT_LT(comm::allreduce(worst_polynomial, comm::Op::MAX), precision_tol<double>(1e-9, 1e-4));
    EXPECT_GT(comm::allreduce(worst_least_squares, comm::Op::MAX), 1e-3);
}

TEST(LESReconstructionGradients, RightHandSideTakesTheGradientsOfItsOwnReconstruction) {
    // The reconstruction of each stage writes the gradients the model then uses, and they are the cubic's
    const uint32_t n = N_DIM == 2 ? 16 : 10;
    auto solver = make_solver(cubic_box(n, SMAGORINSKY + "gradients = \"reconstruction\"\n"));
    const auto mesh = solver->get_mesh();
    State rhs("rhs", mesh->n_cells, 0);
    solver->calc_rhs(solver->state(), rhs, 0.0_r);
    const auto g = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), solver->get_les_velocity_gradients());
    uint32_t checked = 0;
    for (uint32_t c = 0; c < mesh->n_owned(); c++) {
        if (!interior(*mesh, c, 0.3)) continue;
        double x[3] = {};
        FOR_I_DIM x[i] = double(mesh->h_cell_coords(c, i));
        const Gradient exact = cubic_gradient(x);
        FOR_I_DIM for (uint8_t j = 0; j < N_DIM; j++) {
            EXPECT_NEAR(double(g(c, i, j)), exact[i][j], precision_tol<double>(1e-9, 1e-4)) << c << " " << i << j;
        }
        checked++;
    }
    EXPECT_GT(comm::allreduce(checked, comm::Op::SUM), 0u);
}

TEST(LESReconstructionGradients, TroubledCellsKeepTheLeastSquaresGradients) {
    // Every cell troubled (sigma >= 0): the run is that of the least-squares gradients, bit for bit
    const uint32_t n = N_DIM == 2 ? 12 : 6;
    const std::string run = "n_steps = 3\ncfl = 0.5\n";
    auto with_flux = [&](const std::string & les) {
        std::string s = periodic_box(MESH, n, les, "", run);
        const std::string from = "type = \"MUSCL\"\nlimiter = \"none\"\n";
        return s.replace(s.find(from), from.size(), "type = \"TENO\"\norder = 3\ntroubled_threshold = 0.0\n");
    };
    auto polynomial = make_solver(with_flux(LES_DEFAULT + "gradients = \"reconstruction\"\n"));
    auto least_squares = make_solver(with_flux(LES_DEFAULT));
    polynomial->run();
    least_squares->run();
    polynomial->copy_device_to_host();
    least_squares->copy_device_to_host();
    for (uint32_t c = 0; c < polynomial->get_mesh()->n_owned(); c++) {
        FOR_I_CONSERVATIVE EXPECT_EQ(polynomial->h_conservatives(c, i), least_squares->h_conservatives(c, i)) << c;
    }
}

namespace {

/**
 * @brief A channel of n x n cells (3D: x n / 2, periodic in z) between isothermal walls at rest (y = 0) and moving
 *        (y = 1), with a velocity that varies along and across it, TENO5, viscous_gradients = "reconstruction"
 *        and Smagorinsky's model.
 */
std::string wall_channel(const uint32_t n, const std::string & mesh, const std::string & les) {
    std::ostringstream s;
    s << "[run]\nn_steps = 1\ncfl = 0.5\n[mesh]\ntype = \"" << mesh << "\"\nNx = " << n << "\nNy = " << n
      << "\nLx = 1.0\nLy = 1.0\n"
      << (N_DIM == 3 ? "Nz = " + std::to_string(n / 2) + "\nLz = 0.5\n[[periodic]]\nzones = [\"back\", \"front\"]\n" : "")
      << "[[periodic]]\nzones = [\"left\", \"right\"]\n"
      << "[initialize]\ntype = \"analytical\"\nn_subdivisions = 6\nrho = \"1.0\"\np = \"1.0\"\n"
      << "u = [\"0.5 * y + 0.3 * sin(2 * pi * x) * y * (1 - y)\", \"0.1 * cos(2 * pi * x) * y^2 * (1 - y)^2\""
      << (N_DIM == 3 ? ", \"0\"]\n" : "]\n")
      << "[[boundaries]]\nname = \"bottom\"\ntype = \"wall_isothermal\"\nT = 1.0\n"
      << "[[boundaries]]\nname = \"top\"\ntype = \"wall_isothermal\"\nT = 1.0\nu = "
      << (N_DIM == 3 ? "[0.5, 0.0, 0.0]" : "[0.5, 0.0]") << "\n"
      << "[numerics]\nriemann_solver = \"HLLC\"\nviscous_gradients = \"reconstruction\"\n"
      << "[numerics.face_reconstruction]\ntype = \"TENO\"\norder = 5\n"
      << "[physics]\ntype = \"navier_stokes\"\ngamma = 1.4\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\nmu = 1e-3\n"
      << "[output]\ncheck_interval = 1000000\n" << les;
    return s.str();
}

Gradient wall_channel_gradient(const double x, const double y) {
    const double k = 2.0 * 3.14159265358979323846;
    Gradient g{};
    g[0] = {0.3 * k * std::cos(k * x) * y * (1 - y), 0.5 + 0.3 * std::sin(k * x) * (1 - 2 * y), 0.0};
    g[1] = {-0.1 * k * std::sin(k * x) * y * y * (1 - y) * (1 - y),
            0.1 * std::cos(k * x) * 2.0 * y * (1 - y) * (1 - 2 * y), 0.0};
    return g;
}

} // namespace

// With viscous_gradients = "reconstruction" the models take the polynomials' gradients too, the wall fits'
// in the cells whose stencils mirror across a wall: in the eddy viscosity of a state, and in the gradients
// each right-hand side's reconstruction writes, which are the state's
TEST(LESReconstructionGradients, ViscousReconstructionGradientsCarryTheModelsThroughTheWallCells) {
    const std::vector<std::string> meshes = N_DIM == 2 ? std::vector<std::string>{"cartesian", "cartesian_tri"}
                                                       : std::vector<std::string>{"cartesian"};
    for (const std::string & mesh : meshes) {
        double nu_t[2][2] = {};
        for (uint32_t m = 0; m < 2; m++) {
            const uint32_t n = 8u << m;
            auto solver = make_solver(wall_channel(n, mesh, SMAGORINSKY));
            const auto grid = solver->get_mesh();
            State rhs("rhs", grid->n_cells, 0);
            solver->calc_rhs(solver->state(), rhs, 0.0_r);
            // A copy: on host backends a mirror view is the view itself, which the state's pass overwrites
            const auto g = Kokkos::create_mirror(Kokkos::HostSpace(), solver->get_les_velocity_gradients());
            Kokkos::deep_copy(g, solver->get_les_velocity_gradients());
            solver->eddy_viscosity_of_state(grid->n_cells);
            solver->copy_device_to_host();
            const auto mu_t = solver->get_les_coefficients();
            const auto of_state = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), solver->get_les_velocity_gradients());
            double sums[2][2] = {};
            for (uint32_t c = 0; c < grid->n_owned(); c++) {
                const double x = double(grid->h_cell_coords(c, 0)), y = double(grid->h_cell_coords(c, 1));
                const Gradient exact = wall_channel_gradient(x, y);
                const double delta = std::pow(double(grid->h_cell_measure(c)), 1.0 / N_DIM);
                const uint32_t wall = (y < 1.0 / n || y > 1.0 - 1.0 / n) ? 1 : 0;
                sums[0][wall] += std::fabs(double(mu_t(c, 0)) / (0.2 * 0.2 * delta * delta) -
                                           D(SGSModel::SMAGORINSKY, exact));
                sums[1][wall] += 1.0;
                FOR_I_DIM for (uint8_t j = 0; j < N_DIM; j++) {
                    EXPECT_NEAR(double(g(c, i, j)), double(of_state(c, i, j)), roundoff(1e-12))
                        << mesh << " n = " << n << ", cell " << c << " at y = " << y;
                }
            }
            for (uint32_t r = 0; r < 2; r++) {
                nu_t[m][r] = comm::allreduce(sums[0][r], comm::Op::SUM) / comm::allreduce(sums[1][r], comm::Op::SUM);
            }
        }
        for (uint32_t r = 0; r < 2; r++) {
            EXPECT_GT(std::log2(nu_t[0][r] / nu_t[1][r]), 3.0)
                << mesh << (r ? " wall" : " interior") << " cells, eddy viscosity / (C Delta)^2: " << nu_t[0][r] << " "
                << nu_t[1][r];
        }
    }
}

TEST(LESReconstructionGradients, LeastSquaresContradictsViscousReconstructionGradients) {
    EXPECT_THROW(make_solver(wall_channel(8, "cartesian", SMAGORINSKY + "gradients = \"least_squares\"\n")), InputError);
}

TEST(LESReconstructionGradients, NeedTENO) {
    EXPECT_THROW(make_solver(periodic_box(MESH, 4, LES_DEFAULT + "gradients = \"reconstruction\"\n")), InputError);
    EXPECT_THROW(make_solver(cubic_box(4, SMAGORINSKY + "gradients = \"polynomial\"\n")), InputError);
}

TEST(LESSolver, ModelDrainsResolvedKineticEnergy) {
    const uint32_t n = N_DIM == 2 ? 24 : 10;
    const std::string run = "t_stop = 0.05\ncfl = 0.5\n";
    auto without = make_solver(periodic_box(MESH, n, "", "", run));
    auto with = make_solver(periodic_box(MESH, n, LES_DEFAULT, "", run));
    without->run();
    with->run();
    without->copy_device_to_host();
    with->copy_device_to_host();
    ASSERT_EQ(with->get_time(), without->get_time());
    const double K0 = kinetic_energy(*without), K1 = kinetic_energy(*with);
    EXPECT_LT(K1, K0 * (1.0 - 1e-4));
}

TEST(LESSolver, BudgetOutputDoesNotChangeTheSolution) {
    const uint32_t n = N_DIM == 2 ? 16 : 8;
    const std::string integrals = "[integrals]\ninterval = 1\nbudget = true\nfile = \"les_budget_test.csv\"\n";
    auto plain = make_solver(periodic_box(MESH, n, LES_DEFAULT));
    auto budgeted = make_solver(periodic_box(MESH, n, LES_DEFAULT, integrals));
    plain->run();
    budgeted->run();
    plain->copy_device_to_host();
    budgeted->copy_device_to_host();
    std::filesystem::remove("les_budget_test.csv");
    for (uint32_t c = 0; c < plain->get_mesh()->n_cells; c++) {
        FOR_I_CONSERVATIVE ASSERT_EQ(plain->h_conservatives(c, i), budgeted->h_conservatives(c, i)) << "cell " << c;
    }
}

TEST(LESSolver, EddyViscosityLimitsTheTimeStep) {
    // A strong Smagorinsky model on a coarse mesh: nu_t far above mu
    const uint32_t n = N_DIM == 2 ? 8 : 6;
    const std::string run = "n_steps = 1\ncfl = 0.5\n";
    auto without = make_solver(periodic_box("cartesian", n, "", "", run));
    auto with = make_solver(periodic_box("cartesian", n, "[les]\nmodel = \"smagorinsky\"\nC = 3.0\n", "", run));
    without->run();
    with->run();
    EXPECT_LT(double(with->get_time()), 0.7 * double(without->get_time()));
}

TEST(LESSolver, InputErrors) {
    std::string euler = periodic_box(MESH, 4, LES_DEFAULT);
    euler.replace(euler.find("type = \"navier_stokes\""), 22, "type = \"euler\"");
    EXPECT_THROW(make_solver(euler), InputError);
    EXPECT_THROW(make_solver(periodic_box(MESH, 4, "[les]\nmodel = \"dynamic\"\n")), InputError);
    EXPECT_THROW(make_solver(periodic_box(MESH, 4, "[les]\nmodel = \"wale\"\nC = -1.0\n")), InputError);
    if constexpr (N_DIM == 2) {
        EXPECT_THROW(make_solver(periodic_box(MESH, 4, "[les]\nmodel = \"sigma\"\n")), InputError);
    }
}

#if Mallard_DIM == 2

namespace {

std::string couette(const std::string & les) {
    return "[run]\nt_stop = 6.0\ncfl = 0.8\n"
           "[mesh]\ntype = \"cartesian\"\nNx = 4\nNy = 12\nLx = 0.5\nLy = 1.0\n[[periodic]]\nzones = [\"left\", \"right\"]\n"
           "[initialize]\ntype = \"analytical\"\nrho = \"1.0\"\nu = [\"0.0\", \"0.0\"]\np = \"1.0\"\n"
           "[[boundaries]]\nname = \"bottom\"\ntype = \"wall_isothermal\"\nT = 1.0\n"
           "[[boundaries]]\nname = \"top\"\ntype = \"wall_isothermal\"\nT = 1.0\nu = [0.1, 0.0]\n"
           "[numerics]\nriemann_solver = \"HLLC\"\n[numerics.face_reconstruction]\ntype = \"MUSCL\"\n"
           "[physics]\ntype = \"navier_stokes\"\ngamma = 1.4\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\nmu = 0.2\n"
           "[output]\ncheck_interval = 1000000\n" + les;
}

} // namespace

TEST(LESSolver, PureShearIsUnchangedByWALEAndVremanButNotBySmagorinsky) {
    auto reference = make_solver(couette(""));
    reference->run();
    reference->copy_device_to_host();
    for (const char * model : {"wale", "vreman", "smagorinsky"}) {
        auto les = make_solver(couette(std::string("[les]\nmodel = \"") + model + "\"\nC = 1.0\n"));
        les->run();
        les->copy_device_to_host();
        double diff = 0.0;
        for (uint32_t c = 0; c < les->get_mesh()->n_owned(); c++) {
            diff = std::max(diff, std::abs(double(les->h_conservatives(c, 1) - reference->h_conservatives(c, 1))));
        }
        diff = comm::allreduce(diff, comm::Op::MAX);
        if (std::string(model) == "smagorinsky") {
            EXPECT_GT(diff, 1e-7) << model;
        } else {
            EXPECT_LT(diff, precision_tol<double>(1e-11, 1e-5)) << model;
        }
    }
}

#endif

namespace {

std::string mixture_box(const std::string & les, const std::string & composition) {
    std::ostringstream s;
    // A fixed time step: the time step's diffusivity grows with nu_t / Sc_t
    s << "[run]\nn_steps = 8\ndt = 2e-7\n[mesh]\ntype = \"" << MESH << "\"\nNx = 8\nNy = 8\nLx = 0.01\nLy = 0.01\n"
      << (N_DIM == 3 ? "Nz = 4\nLz = 0.005\n[[periodic]]\nzones = [\"left\", \"right\"]\n[[periodic]]\nzones = [\"bottom\", \"top\"]\n[[periodic]]\nzones = [\"back\", \"front\"]\n" : "[[periodic]]\nzones = [\"left\", \"right\"]\n[[periodic]]\nzones = [\"bottom\", \"top\"]\n")
      << "[initialize]\ntype = \"analytical\"\np = \"1.0e5\"\nT = \"600 + 200 * sin(628.3185307179586 * x)\"\n"
      << "u = [\"30 * sin(628.3185307179586 * y)\", \"-20 * sin(628.3185307179586 * x)\""
      << (N_DIM == 3 ? ", \"10 * cos(628.3185307179586 * (x + y))\"]\n" : "]\n")
      << composition
      << "[numerics]\nriemann_solver = \"HLLC\"\n[numerics.face_reconstruction]\ntype = \"MUSCL\"\n"
      << "[physics]\ntype = \"navier_stokes\"\ngas = \"mixture\"\nmechanism = \"" + source_dir() + "/mechanisms/h2o2.yaml\"\n"
      << "[output]\ncheck_interval = 1000000\n" << les;
    return s.str();
}

const std::string PURE = "X = { N2 = 1.0 }\n";
const std::string STRATIFIED = "X = { H2 = \"0.2 + 0.15 * sin(628.3185307179586 * y)\", O2 = 0.1, N2 = 0.5 }\n";

} // namespace

TEST(LESMixture, SchmidtNumberActsOnCompositionGradientsOnly) {
    auto run = [](const std::string & les, const std::string & composition) {
        auto solver = make_solver(mixture_box(les, composition));
        solver->run();
        solver->copy_device_to_host();
        return solver;
    };
    const std::string model = N_DIM == 2 ? "model = \"vreman\"\n" : "model = \"sigma\"\n";
    auto low = run("[les]\n" + model + "Sc_t = 0.3\n", PURE);
    auto high = run("[les]\n" + model + "Sc_t = 3.0\n", PURE);
    auto none = run("", PURE);
    const uint32_t n = low->get_mesh()->n_cells;
    double les_effect = 0.0;
    double sc_effect = 0.0;
    for (uint32_t c = 0; c < n; c++) {
        FOR_I_CONSERVATIVE {
            sc_effect = std::max(sc_effect, std::abs(double(low->h_conservatives(c, i) - high->h_conservatives(c, i))));
        }
        les_effect = std::max(les_effect, std::abs(double(low->h_conservatives(c, 1) - none->h_conservatives(c, 1))));
    }
    // A pure gas's X = 1 varies by at most its last bit (in double; not at all in float), and a single
    // species's SGS flux -c dX + Y (c dX / Y) cancels that to an ulp: far below the rounding of the
    // fluxes it joins, so Sc_t changes nothing, bit for bit. A uniform mixture's round-off gradients of
    // X feed SGS fluxes in 1 / Sc_t that shift rho E by ulps of its terms (near 1e5), which no tolerance
    // relative to rho E bounds where it crosses zero, as it does here
    EXPECT_EQ(sc_effect, 0.0);
    EXPECT_GT(les_effect, 1e-6);

    auto low_s = run("[les]\n" + model + "Sc_t = 0.3\n", STRATIFIED);
    auto high_s = run("[les]\n" + model + "Sc_t = 3.0\n", STRATIFIED);
    double species_effect = 0.0;
    const uint32_t ns = static_cast<uint32_t>(low_s->get_species_names().size());
    for (uint32_t c = 0; c < n; c++) {
        double sum = 0.0;
        for (uint32_t k = 0; k < ns; k++) {
            sum += double(low_s->h_species(c, k));
            species_effect = std::max(species_effect, std::abs(double(low_s->h_species(c, k) - high_s->h_species(c, k))));
        }
        // SGS fluxes sum to zero: the partial densities still add up to rho
        EXPECT_NEAR(sum, low_s->h_conservatives(c, 0), precision_tol<double>(1e-12, 1e-5) * sum);
    }
    EXPECT_GT(species_effect, 1e-9);
}

namespace {

/** @brief Sum over faces of A mean(p) (u_1 - u_0) . n: the pressure work of a two-point flux of Jameson's form. */
double pressure_work(const Solver & solver, const double gamma) {
    const auto m = solver.get_mesh();
    auto state = [&](int32_t c, double * u, double & p) {
        const double rho = double(solver.h_conservatives(c, 0));
        double u2 = 0.0;
        FOR_I_DIM {
            u[i] = double(solver.h_conservatives(c, 1 + i)) / rho;
            u2 += u[i] * u[i];
        }
        p = (gamma - 1.0) * (double(solver.h_conservatives(c, N_DIM + 1)) - 0.5 * rho * u2);
    };
    double sum = 0.0;
    for (uint32_t f = 0; f < m->n_faces; f++) {
        if (static_cast<uint32_t>(m->h_cells_of_face(f, 0)) >= m->n_owned()) continue;  // Another rank's face
        double u0[N_DIM], u1[N_DIM], p0, p1, n2 = 0.0, du_n = 0.0;
        state(m->h_cells_of_face(f, 0), u0, p0);
        state(m->h_cells_of_face(f, 1), u1, p1);
        FOR_I_DIM {
            n2 += double(m->h_face_normals(f, i)) * double(m->h_face_normals(f, i));
            du_n += (u1[i] - u0[i]) * double(m->h_face_normals(f, i));
        }
        sum += double(m->h_face_area(f)) * 0.5 * (p0 + p1) * du_n / std::sqrt(n2);
    }
    return comm::allreduce(sum, comm::Op::SUM);
}

std::string with_flux(std::string input, const std::string & numerics, const std::string & reconstruction) {
    input.replace(input.find("[numerics]\n"), 11, "[numerics]\n" + numerics);
    const std::string muscl = "type = \"MUSCL\"\nlimiter = \"none\"\n";
    input.replace(input.find(muscl), muscl.size(), reconstruction);
    return input;
}

} // namespace

TEST(HybridFlux, CentralFluxChangesKineticEnergyOnlyByThePressureWork) {
    // First-order reconstruction: the face states are the cell values, so
    // KEEP's momentum flux C mean(u) + mean(p) n leaves the pressure work as
    // the whole convective kinetic-energy rate, on any mesh
    // (also KEEP-PE's, whose mass and momentum fluxes are KEEP's)
    const uint32_t n = N_DIM == 2 ? 12 : 6;
    const std::string box = periodic_box(MESH, n, "", "", "n_steps = 1\ncfl = 0.5\n");
    auto upwind = make_solver(with_flux(box, "", "type = \"FO\"\n"));
    for (const std::string two_point : {"keep", "pep"}) {
        // A threshold of 1 never selects the Riemann solver
        auto central = make_solver(with_flux(box, "convective_flux = \"hybrid\"\n", "type = \"FO\"\n") +
                                   "[numerics.hybrid]\nsensor_threshold = 1.0\ncontact_threshold = 0.0\ntwo_point = \"" +
                                   two_point + "\"\n");
        central->copy_device_to_host();
        const double work = pressure_work(*central, 1.4);
        double scale = 0.0;
        for (uint32_t c = 0; c < central->get_mesh()->n_owned(); c++) {
            scale += double(std::abs(central->h_conservatives(c, 1)) * central->get_mesh()->h_cell_measure(c));
        }
        scale = comm::allreduce(scale, comm::Op::SUM);
        EXPECT_NEAR(central->kinetic_energy_budget().convective, work, precision_tol<double>(1e-12, 1e-5) * scale)
            << two_point;
        EXPECT_NEAR(central->kinetic_energy_budget().pressure_work, work, precision_tol<double>(1e-12, 1e-5) * scale)
            << two_point;
        // The Riemann solver dissipates on top of it
        EXPECT_LT(upwind->kinetic_energy_budget().convective, work - 1e-3 * scale) << two_point;
    }
}

namespace {

/**
 * @brief Largest relative deviations of p and u, and the relative change of
 *        the total energy, after a density wave (rho = 1 + sin(2 pi x) / 2,
 *        uniform p and u) crossed a periodic channel once under the central
 *        part alone of the hybrid flux (Shima et al. 2021, section 4.1); NaN-safe.
 */
std::array<double, 3> density_wave(const std::string & two_point, const std::string & reconstruction) {
    const uint32_t n = 40;
    std::ostringstream s;
    s << std::setprecision(17) << "[run]\nt_stop = 1.0\ncfl = 0.4\n[mesh]\ntype = \"cartesian\"\nNx = " << n
      << "\nNy = 1\nLx = 1.0\nLy = " << 1.0 / n << "\n"
      << (N_DIM == 3 ? "Nz = 1\nLz = " + std::to_string(1.0 / n) + "\n" : std::string()) << periodic_sides("x")
      << "[initialize]\ntype = \"analytical\"\nrho = \"1.0 + 0.5 * sin(6.283185307179586 * x)\"\np = \"1.0\"\n"
      << "u = " << (N_DIM == 2 ? "[\"1.0\", \"0.0\"]" : "[\"1.0\", \"0.0\", \"0.0\"]") << "\n"
      << "[[boundaries]]\nname = \"bottom\"\ntype = \"symmetry\"\n[[boundaries]]\nname = \"top\"\ntype = \"symmetry\"\n"
      << (N_DIM == 3 ? "[[boundaries]]\nname = \"back\"\ntype = \"symmetry\"\n[[boundaries]]\nname = \"front\"\n"
                       "type = \"symmetry\"\n"
                     : "")
      << "[numerics]\nriemann_solver = \"HLLC\"\nconvective_flux = \"hybrid\"\n[numerics.hybrid]\nsensor_threshold = 1.0\ncontact_threshold = 0.0\n"
      << "two_point = \"" << two_point << "\"\n[numerics.face_reconstruction]\n" << reconstruction
      << "[physics]\ntype = \"euler\"\ngamma = 1.4\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\n"
      << "[output]\ncheck_interval = 1000000\n";
    auto solver = make_solver(s.str());
    const double E0 = double(solver->integrate_conservatives()[N_DIM + 1]);
    solver->run();
    std::array<double, 3> d = {0.0, 0.0, std::abs(double(solver->integrate_conservatives()[N_DIM + 1]) / E0 - 1.0)};
    solver->update_primitives();
    solver->copy_device_to_host();
    for (uint32_t c = 0; c < solver->get_mesh()->n_owned(); c++) {
        const double dp = std::abs(double(solver->h_primitives(c, N_DIM)) - 1.0);
        const double du = std::abs(double(solver->h_primitives(c, 0)) - 1.0);
        d[0] = std::isfinite(dp) ? std::max(d[0], dp) : std::numeric_limits<double>::infinity();
        d[1] = std::isfinite(du) ? std::max(d[1], du) : std::numeric_limits<double>::infinity();
    }
    const std::array<double, 2> worst = comm::allreduce(std::array<double, 2>{d[0], d[1]}, comm::Op::MAX);
    return {worst[0], worst[1], d[2]};
}

} // namespace

TEST(HybridFlux, PressureEquilibriumCentralFluxKeepsADensityWaveInEquilibrium) {
    // KEEP's internal energy flux mean(rho) mean(e) varies across a density
    // wave at uniform p, so the wave radiates pressure waves (Shima et al.
    // 2021); KEEP-PE's mean(p) / (gamma - 1) does not, and p and u stay uniform
    for (const std::string reconstruction : {"type = \"FO\"\n", "type = \"MUSCL\"\nlimiter = \"none\"\n"}) {
        const std::array<double, 3> keep = density_wave("keep", reconstruction);
        const std::array<double, 3> pep = density_wave("pep", reconstruction);
        // KEEP's defect is second order in the face jumps: O(h) with FO, O(h^2) with MUSCL
        EXPECT_GT(keep[0], reconstruction.find("FO") != std::string::npos ? 1e-4 : 1e-9) << reconstruction;
        EXPECT_LT(pep[0], precision_tol<double>(1e-12, 1e-5)) << reconstruction;
        EXPECT_LT(pep[1], precision_tol<double>(1e-12, 1e-5)) << reconstruction;
        EXPECT_LT(pep[2], precision_tol<double>(1e-13, 1e-6)) << reconstruction;
    }
}

TEST(HybridFlux, BudgetPressureWorkMatchesTheSchemeWithOpenBoundaries) {
    // An expanding flow at high pressure leaving through an outlet (a flame's
    // burnt gas): p int div u is orders of magnitude above the dissipation, so
    // the numerical dissipation must come from the scheme's own pressure work
    // and leave the boundary fluxes out, or it measures the discretization
    // error of p div u instead
    std::ostringstream s;
    const uint32_t n = N_DIM == 2 ? 16 : 8;
    s << "[run]\nn_steps = 1\ncfl = 0.5\n[mesh]\ntype = \"" << MESH << "\"\nNx = " << n << "\nNy = " << n
      << "\nLx = 1.0\nLy = 1.0\n" << (N_DIM == 3 ? "Nz = " + std::to_string(n) + "\nLz = 1.0\n[[periodic]]\nzones = [\"bottom\", \"top\"]\n[[periodic]]\nzones = [\"back\", \"front\"]\n"
                                                : std::string("[[periodic]]\nzones = [\"bottom\", \"top\"]\n"))
      << "[initialize]\ntype = \"analytical\"\nrho = \"1.0 + 0.5 * x\"\np = \"1000.0\"\n"
      << (N_DIM == 3 ? "u = [\"-20.0 * x * x + 0.3 * sin(6.283185307179586 * y)\", \"0.2 * cos(6.283185307179586 * (x + z))\", "
                       "\"0.1 * sin(6.283185307179586 * y)\"]\n"
                     : "u = [\"-20.0 * x * x + 0.3 * sin(6.283185307179586 * y)\", \"0.2 * cos(6.283185307179586 * x)\"]\n")
      << "[[boundaries]]\nname = \"left\"\ntype = \"outlet_pressure\"\np = 1000.0\n"
      << "[[boundaries]]\nname = \"right\"\ntype = \"symmetry\"\n"
      << "[numerics]\nriemann_solver = \"HLLC\"\nconvective_flux = \"hybrid\"\n[numerics.hybrid]\nsensor_threshold = 1.0\ncontact_threshold = 0.0\n"
      << "[numerics.face_reconstruction]\ntype = \"FO\"\n"
      << "[physics]\ntype = \"euler\"\ngamma = 1.4\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\n"
      << "[output]\ncheck_interval = 1000000\n";
    auto central = make_solver(s.str());
    const KineticEnergyBudget b = central->kinetic_energy_budget();
    // p int div u from the cell gradients: of order -p0 * 20 (less on the 2D mesh), 1e3-1e4 times the kinetic-energy rates
    const double pi = double(central->integrate_flow_statistics()[3]);
    const double scale = 1000.0 * 20.0;
    EXPECT_GT(std::abs(pi), 0.1 * scale);
    // The central flux with cell values adds no dissipation, open boundary or not
    EXPECT_NEAR(b.pressure_work - b.convective, 0.0, precision_tol<double>(1e-11, 1e-4) * scale);
    std::string upwind_input = s.str();
    const std::string hybrid = "convective_flux = \"hybrid\"\n[numerics.hybrid]\nsensor_threshold = 1.0\ncontact_threshold = 0.0\n";
    upwind_input.replace(upwind_input.find(hybrid), hybrid.size(), "");
    auto upwind = make_solver(upwind_input);
    const KineticEnergyBudget u = upwind->kinetic_energy_budget();
    EXPECT_GT(double(u.pressure_work - u.convective), 1e-3 * std::abs(double(u.pressure_work)));
}

namespace {

/** @brief The convective kinetic-energy rate and the pressure work of a TENO box with the given [numerics.hybrid], and their scale. */
std::array<double, 3> central_budget(const std::string & hybrid) {
    const uint32_t n = N_DIM == 2 ? 12 : 6;
    // One step first: on the initial field the reconstructed states' faces cancel in the sum
    const std::string box = periodic_box(MESH, n, "", "", "n_steps = 1\ncfl = 0.5\n");
    // A threshold of 1 never selects the Riemann solver
    auto solver = make_solver(with_flux(box, "convective_flux = \"hybrid\"\n", "type = \"TENO\"\norder = 3\n") +
                              "[numerics.hybrid]\nsensor_threshold = 1.0\ncontact_threshold = 0.0\n" + hybrid);
    solver->run();
    solver->copy_device_to_host();
    double scale = 0.0;
    for (uint32_t c = 0; c < solver->get_mesh()->n_owned(); c++) {
        scale += double(std::abs(solver->h_conservatives(c, 1)) * solver->get_mesh()->h_cell_measure(c));
    }
    return {double(solver->kinetic_energy_budget().convective), pressure_work(*solver, 1.4),
            comm::allreduce(scale, comm::Op::SUM)};
}

} // namespace

TEST(HybridFlux, TENOsCentralFluxChangesKineticEnergyOnlyByThePressureWork) {
    const auto [convective, work, scale] = central_budget("");
    EXPECT_NEAR(convective, work, precision_tol<double>(1e-12, 1e-5) * scale);
    const auto [reconstructed, work_r, scale_r] = central_budget("central = \"reconstructed\"\n");
    EXPECT_GT(std::abs(reconstructed - work_r), 1e-3 * scale_r);
}

TEST(HybridFlux, ReconstructedCentralFluxAddsNoKineticEnergyAtOpenBoundaries) {
    // Uniform flow through characteristic boundaries, a velocity step on the inlet's cells alone. In the
    // interior the reconstructed central flux's kinetic-energy errors C du . (mean(u_rec) - mean(u)) of
    // neighboring faces cancel (a step on an interior cell layer gives +C du^2 / 8 on one face and -C du^2 / 8 on
    // the next); the inlet's face takes the Riemann flux, so the inner faces of its cells keep their share
    // (C du^2 / 8 with MUSCL's one-sided gradients there), a source that inflow turbulence feeds. The cells'
    // values there leave the pressure work alone
    const std::string u = N_DIM == 2 ? "u = [\"x < 0.0625 ? 45.0 : 40.0\", \"0.0\"]\n"
                                     : "u = [\"x < 0.0625 ? 45.0 : 40.0\", \"0.0\", \"0.0\"]\n";
    std::ostringstream s;
    s << "[run]\nn_steps = 1\ncfl = 0.5\n[mesh]\ntype = \"cartesian\"\nNx = 16\nNy = 4\nLx = 1.0\nLy = 0.25\n"
      << (N_DIM == 3 ? "Nz = 4\nLz = 0.25\n[[periodic]]\nzones = [\"back\", \"front\"]\n" : "")
      << "[[periodic]]\nzones = [\"bottom\", \"top\"]\n"
      << "[initialize]\ntype = \"analytical\"\nrho = \"1.0\"\np = \"1.0e5\"\n" << u
      << "[[boundaries]]\nname = \"left\"\ntype = \"inlet_state\"\nu = " << (N_DIM == 2 ? "[40.0, 0.0]" : "[40.0, 0.0, 0.0]")
      << "\np = 1.0e5\nT = 348.4\n[boundaries.nscbc]\nL = 0.5\n"
      << "[[boundaries]]\nname = \"right\"\ntype = \"outlet_pressure\"\np = 1.0e5\n[boundaries.nscbc]\nL = 0.5\n"
      << "[numerics]\nriemann_solver = \"HLLC\"\nconvective_flux = \"hybrid\"\n[numerics.hybrid]\nsensor_threshold = 1.0\ncontact_threshold = 0.0\n"
      << "[numerics.face_reconstruction]\ntype = \"MUSCL\"\nlimiter = \"none\"\n"
      << "[physics]\ntype = \"euler\"\ngamma = 1.4\np_ref = 1e5\nT_ref = 348.4\nrho_ref = 1.0\n[output]\ncheck_interval = 1000000\n";
    auto solver = make_solver(s.str());
    const KineticEnergyBudget b = solver->kinetic_energy_budget();
    // The pressure work, p du A = -5e5 A at the step, sets the round-off
    const double area = N_DIM == 2 ? 0.25 : 0.0625;
    EXPECT_NEAR(double(b.pressure_work - b.convective), 0.0, precision_tol<double>(1e-10, 1e-3) * 5.0e5 * area);
    EXPECT_LT(double(b.pressure_work), -0.5 * 5.0e5 * area);
}

TEST(HybridFlux, CellAverageCentralFluxConservesMassMomentumAndEnergy) {
    const uint32_t n = N_DIM == 2 ? 12 : 6;
    const std::string box = periodic_box(MESH, n, "", "", "n_steps = 10\ncfl = 0.5\n");
    auto solver = make_solver(with_flux(box, "convective_flux = \"hybrid\"\n", "type = \"TENO\"\norder = 3\n") +
                              "[numerics.hybrid]\nsensor_threshold = 1.0\ncontact_threshold = 0.0\n");
    auto totals = [&] {
        solver->copy_device_to_host();
        std::array<double, N_CONSERVATIVE> t{};
        for (uint32_t c = 0; c < solver->get_mesh()->n_owned(); c++) {
            FOR_I_CONSERVATIVE t[i] += double(solver->h_conservatives(c, i) * solver->get_mesh()->h_cell_measure(c));
        }
        return comm::allreduce(t, comm::Op::SUM);
    };
    const auto before = totals();
    solver->run();
    const auto after = totals();
    FOR_I_CONSERVATIVE EXPECT_NEAR(after[i], before[i], precision_tol<double>(1e-12, 1e-5) * (std::abs(before[i]) + before[0]));
}

TEST(HybridFlux, MixtureCellAverageCentralFluxChangesKineticEnergyOnlyByThePressureWork) {
    // Each side's [gamma, e0] enters only the energy flux, so the cells' values give the single gas's identity
    auto budget = [](const std::string & numerics, const std::string & central) {
        std::string input = mixture_box("", STRATIFIED);
        input.replace(input.find("[numerics]\n"), 11, "[numerics]\nconvective_flux = \"hybrid\"\n" + numerics);
        auto solver = make_solver(input + "[numerics.hybrid]\nsensor_threshold = 1.0\ncontact_threshold = 0.0\n" + central);
        solver->run();
        // The round-off scale: the faces' pressure work, of order p |u| A each, cancels in the sum
        double scale = 0.0;
        for (uint32_t c = 0; c < solver->get_mesh()->n_owned(); c++) {
            scale += 1e5 * 30.0 * std::pow(double(solver->get_mesh()->h_cell_measure(c)), (N_DIM - 1.0) / N_DIM);
        }
        const KineticEnergyBudget b = solver->kinetic_energy_budget();
        return std::array<double, 3>{double(b.convective), double(b.pressure_work), comm::allreduce(scale, comm::Op::SUM)};
    };
    // Also with the pressure-equilibrium-preserving flux, whose composition part changes only the energy flux
    for (const std::string numerics : {"", "double_flux = true\n"}) {
        for (const std::string two_point : {"", "two_point = \"pep\"\n"}) {
            const auto [convective, work, scale] = budget(numerics, "central = \"cell_averages\"\n" + two_point);
            EXPECT_NEAR(convective, work, precision_tol<double>(1e-12, 1e-5) * scale) << numerics << two_point;
        }
    }
    // The reconstructed states depart by a few percent of the net pressure work, below single precision's round-off
    if constexpr (std::is_same_v<rtype, double>) {
        const auto reconstructed = budget("", "");
        EXPECT_GT(std::abs(reconstructed[0] - reconstructed[1]), 0.01 * std::abs(reconstructed[1]));
    }
}

namespace {

/**
 * @brief Upwind fractions of 1 mm cells of air at rest, each with dilatation
 *        div[i] and vorticity omega[i] (SI), in units of length L and time T
 *        (in meters and seconds).
 */
std::vector<double> sensor_decisions(const std::vector<double> & div, const std::vector<double> & omega, const double L,
                                     const double T) {
    const double h = 1e-3 / L, p = 1e5 * L * T * T, rho = 1.2 * L * L * L;
    const uint32_t n = static_cast<uint32_t>(div.size());
    Kokkos::View<rtype *[N_CONSERVATIVE][N_DIM]> gradients("gradients", n);
    Kokkos::View<rtype *[N_CONSERVATIVE]> W("W", n);
    Kokkos::View<rtype *> volume("volume", n), upwind("upwind", n);
    auto h_gradients = Kokkos::create_mirror_view(gradients);
    auto h_W = Kokkos::create_mirror_view(W);
    auto h_volume = Kokkos::create_mirror_view(volume);
    for (uint32_t c = 0; c < n; c++) {
        h_gradients(c, 1, 0) = static_cast<rtype>(div[c] * T);
        h_gradients(c, 2, 0) = static_cast<rtype>(omega[c] * T);
        h_W(c, 0) = static_cast<rtype>(rho);
        h_W(c, N_DIM + 1) = static_cast<rtype>(p);
        h_volume(c) = static_cast<rtype>(std::pow(h, N_DIM));
    }
    Kokkos::deep_copy(gradients, h_gradients);
    Kokkos::deep_copy(W, h_W);
    Kokkos::deep_copy(volume, h_volume);
    Kokkos::parallel_for(n, UpwindSensorFunctor{gradients, W, volume, 1.4_r, {}, upwind, 0.65_r, 0.0_r,
                                                static_cast<rtype>(DEFAULT_DILATATION_SCALE)});
    auto h_upwind = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), upwind);
    std::vector<double> out(n);
    for (uint32_t c = 0; c < n; c++) out[c] = double(h_upwind(c));
    return out;
}

} // namespace

TEST(HybridFlux, SensorIgnoresRoundOffCompressions) {
    // With omega = 0 every compression had theta = 1, round-off ones in
    // uniform flow included: 30% of the cells of the double Mach reflection,
    // most of them ahead of the shocks. Here c / h = 3.4e5 / s: a round-off
    // compression, grid-scale noise (still upwinded: that damps it, and
    // Sod's problem is less accurate without), a shock, a vortex, an expansion
    const std::vector<double> div = {-1e-2, -1e3, -1e5, -1e5, 1e5}, omega = {0.0, 0.0, 0.0, 5e5, 0.0};
    const std::vector<double> expected = {0.0, 1.0, 1.0, 0.0, 0.0};
    // epsilon is (c / h)^2 times a number, so millimetres and microseconds change nothing
    EXPECT_EQ(sensor_decisions(div, omega, 1.0, 1.0), expected);
    EXPECT_EQ(sensor_decisions(div, omega, 1e-3, 1e-6), expected);
}

namespace {

/** @brief Box cell widths for upwind_fraction: a 1 mm cube by default. */
struct CellBox {
    std::array<double, N_DIM> width;
    size_t across = 0;  // the axis the front's gradient points along
};

constexpr CellBox CUBE{.width = []() {
    std::array<double, N_DIM> w{};
    w.fill(1e-3);
    return w;
}(), .across = 0};

/**
 * @brief Upwind fraction of a box cell of air at rest whose density and
 *        pressure change by drho and dp (relative) across it along the
 *        box's `across` axis, with dilatation div (1/s) and the given sensor
 *        settings.
 */
double upwind_fraction(const double drho, const double dp, const double div, const double contact_threshold,
                       const bool smooth, const double threshold = 0.65, const double thickening = 0.0,
                       const CellBox & box = CUBE) {
    const double p = 1e5, rho = 1.2, h = box.width[box.across];
    double V = 1.0;
    FOR_I_DIM V *= box.width[i];
    Kokkos::View<rtype *[N_CONSERVATIVE][N_DIM]> gradients("gradients", 1);
    Kokkos::View<rtype *[N_CONSERVATIVE]> W("W", 1);
    Kokkos::View<rtype *> volume("volume", 1), upwind("upwind", 1);
    Kokkos::View<uint32_t *> offsets("offsets", 2), faces("faces", 2 * N_DIM);
    Kokkos::View<rtype *[N_DIM]> normals("normals", 2 * N_DIM);
    auto h_gradients = Kokkos::create_mirror_view(gradients);
    auto h_W = Kokkos::create_mirror_view(W);
    auto h_volume = Kokkos::create_mirror_view(volume);
    auto h_offsets = Kokkos::create_mirror_view(offsets);
    auto h_faces = Kokkos::create_mirror_view(faces);
    auto h_normals = Kokkos::create_mirror_view(normals);
    h_gradients(0, 0, box.across) = static_cast<rtype>(drho * rho / h);
    h_gradients(0, N_DIM + 1, box.across) = static_cast<rtype>(dp * p / h);
    h_gradients(0, 1, 0) = static_cast<rtype>(div);
    h_W(0, 0) = static_cast<rtype>(rho);
    h_W(0, N_DIM + 1) = static_cast<rtype>(p);
    h_volume(0) = static_cast<rtype>(V);
    h_offsets(1) = 2 * N_DIM;
    for (uint32_t k = 0; k < 2 * N_DIM; k++) {
        h_faces(k) = k;
        const size_t axis = k / 2;
        h_normals(k, axis) = static_cast<rtype>((k % 2 ? 1.0 : -1.0) * V / box.width[axis]);
    }
    Kokkos::deep_copy(gradients, h_gradients);
    Kokkos::deep_copy(W, h_W);
    Kokkos::deep_copy(volume, h_volume);
    Kokkos::deep_copy(offsets, h_offsets);
    Kokkos::deep_copy(faces, h_faces);
    Kokkos::deep_copy(normals, h_normals);
    Kokkos::View<rtype *[3]> tfles;
    if (thickening > 0.0) {
        tfles = Kokkos::View<rtype *[3]>("tfles", 1);
        Kokkos::deep_copy(Kokkos::subview(tfles, 0, 0), static_cast<rtype>(thickening));
    }
    Kokkos::parallel_for(1, UpwindSensorFunctor{gradients, W, volume, 1.4_r, {}, upwind, static_cast<rtype>(threshold),
                                                0.0_r, static_cast<rtype>(DEFAULT_DILATATION_SCALE),
                                                static_cast<rtype>(contact_threshold), smooth, tfles, offsets, faces,
                                                normals});
    auto h_upwind = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), upwind);
    return double(h_upwind(0));
}

} // namespace

TEST(HybridFlux, ContactSensorSeesDensityChangesAtConstantPressureOnly) {
    for (const bool smooth : {false, true}) {
        // A contact or thermal front: 20% across the cell, no compression
        EXPECT_EQ(upwind_fraction(0.2, 0.0, 0.0, 0.05, smooth), 1.0) << smooth;
        EXPECT_EQ(upwind_fraction(-0.2, 0.0, 0.0, 0.05, smooth), 1.0) << smooth;
        // Without the contact threshold, the compression sensor alone keeps it central
        EXPECT_EQ(upwind_fraction(0.2, 0.0, 0.0, 0.0, smooth), 0.0) << smooth;
        // An acoustic wave as strong: isentropic, drho / rho = dp / (gamma p)
        EXPECT_EQ(upwind_fraction(0.2, 0.28, 0.0, 0.05, smooth), 0.0) << smooth;
        // A resolved front, 1% across the cell
        EXPECT_EQ(upwind_fraction(0.01, 0.0, 0.0, 0.05, smooth), 0.0) << smooth;
    }
}

TEST(HybridFlux, ContactSensorMeasuresStretchedCellsAcrossTheFront) {
    // Aspect-10 cells, as in a boundary layer: 1 mm thin along y, 10 mm along the other axes.
    // V^(1/d) would be 3.2 (2D) or 4.6 (3D) times the thin width, upwinding a 3% front across it
    CellBox strip{.width = {}, .across = 1};
    strip.width.fill(1e-2);
    strip.width[1] = 1e-3;
    EXPECT_EQ(upwind_fraction(0.03, 0.0, 0.0, 0.05, false, 0.65, 0.0, strip), 0.0);
    EXPECT_EQ(upwind_fraction(0.06, 0.0, 0.0, 0.05, false, 0.65, 0.0, strip), 1.0);
    // Along x the same changes across the 10 mm side are what the cell sees
    strip.across = 0;
    EXPECT_EQ(upwind_fraction(0.03, 0.0, 0.0, 0.05, false, 0.65, 0.0, strip), 0.0);
    EXPECT_EQ(upwind_fraction(0.06, 0.0, 0.0, 0.05, false, 0.65, 0.0, strip), 1.0);
}

TEST(HybridFlux, ContactSensorLeavesThickenedFlamesCentral) {
    for (const bool smooth : {false, true}) {
        // Where the thickened flame model thickens (F > 1) the front spans n_res cells by construction
        EXPECT_EQ(upwind_fraction(0.2, 0.0, 0.0, 0.05, smooth, 0.65, 4.0), 0.0) << smooth;
        EXPECT_EQ(upwind_fraction(0.2, 0.0, 0.0, 0.05, smooth, 0.65, 1.0 + 1e-6), 0.0) << smooth;
        // Unthickened cells of a TFLES run (F = 1) keep the contact indicator
        EXPECT_EQ(upwind_fraction(0.2, 0.0, 0.0, 0.05, smooth, 0.65, 1.0), 1.0) << smooth;
        // and thickened ones the compression sensor
        EXPECT_GT(upwind_fraction(0.0, 0.0, -1e5, 0.05, smooth, 0.65, 4.0), 0.99) << smooth;
    }
}

TEST(HybridFlux, SmoothBlendingRisesContinuouslyThroughTheThreshold) {
    // Logistic in psi / threshold: one half at the threshold, rising monotonically from 0 to 1
    EXPECT_NEAR(upwind_fraction(0.05, 0.0, 0.0, 0.05, true), 0.5, 1e-5);
    double last = 0.0;
    int partial = 0;
    for (int k = 0; k <= 40; k++) {
        const double phi = upwind_fraction(0.0025 * k, 0.0, 0.0, 0.05, true);
        EXPECT_GE(phi, last) << k;
        if (phi > 0.0 && phi < 1.0) partial++;
        last = phi;
    }
    EXPECT_EQ(last, 1.0);
    EXPECT_GE(partial, 8);
    // The switch jumps at the threshold
    EXPECT_EQ(upwind_fraction(0.049, 0.0, 0.0, 0.05, false), 0.0);
    EXPECT_EQ(upwind_fraction(0.051, 0.0, 0.0, 0.05, false), 1.0);
    // The compression sensor too: a pure compression (theta = 1) is upwind, an expansion central,
    // and sensor_threshold = 1 still turns it off
    EXPECT_GT(upwind_fraction(0.0, 0.0, -1e5, 0.0, true), 0.99);
    EXPECT_EQ(upwind_fraction(0.0, 0.0, 1e5, 0.0, true), 0.0);
    EXPECT_EQ(upwind_fraction(0.0, 0.0, -1e5, 0.0, true, 1.0), 0.0);
}

TEST(HybridFlux, CentralKeyNeedsTheHybridFluxAndAKnownValue) {
    const std::string box = periodic_box(MESH, 4, "", "", "n_steps = 1\ncfl = 0.5\n");
    EXPECT_THROW(make_solver(box + "[numerics.hybrid]\ncentral = \"cell_averages\"\n"), InputError);
    EXPECT_THROW(make_solver(with_flux(box, "convective_flux = \"hybrid\"\n", "type = \"FO\"\n") +
                             "[numerics.hybrid]\ncentral = \"keep\"\n"),
                 InputError);
    const std::string hybrid = with_flux(box, "convective_flux = \"hybrid\"\n", "type = \"FO\"\n");
    EXPECT_THROW(make_solver(hybrid + "[numerics.hybrid]\nblending = \"logistic\"\n"), InputError);
    EXPECT_THROW(make_solver(hybrid + "[numerics.hybrid]\ncontact_threshold = -0.01\n"), InputError);
}

#if Mallard_DIM == 2

namespace {

/** @brief L1 density error of Sod's problem against the exact solution, and the largest density. */
std::pair<double, double> sod(const std::string & numerics) {
    std::string input = "[run]\nt_stop = 0.2\ncfl = 0.5\n[mesh]\ntype = \"cartesian_tri\"\nNx = 200\nNy = 2\nLx = 1.0\n"
                        "Ly = 0.01\n[initialize]\ntype = \"analytical\"\nrho = \"x < 0.5 ? 1.0 : 0.125\"\n"
                        "u = [\"0.0\", \"0.0\"]\np = \"x < 0.5 ? 1.0 : 0.1\"\n"
                        "[[boundaries]]\nname = \"left\"\ntype = \"outlet_extrapolation\"\n"
                        "[[boundaries]]\nname = \"right\"\ntype = \"outlet_extrapolation\"\n"
                        "[[boundaries]]\nname = \"bottom\"\ntype = \"symmetry\"\n"
                        "[[boundaries]]\nname = \"top\"\ntype = \"symmetry\"\n"
                        "[numerics]\nriemann_solver = \"HLLC\"\n" + numerics +
                        "[numerics.face_reconstruction]\ntype = \"MUSCL\"\n"
                        "[physics]\ntype = \"euler\"\ngamma = 1.4\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\n"
                        "[output]\ncheck_interval = 1000000\n";
    auto solver = make_solver(input);
    solver->run();
    solver->copy_device_to_host();
    ExactRiemann exact(1.0, 0.0, 1.0, 0.125, 0.0, 0.1, 1.4);
    const auto m = solver->get_mesh();
    double err = 0.0, vol = 0.0, rho_max = 0.0;
    for (uint32_t c = 0; c < m->n_owned(); c++) {
        double rho, u, p;
        exact.sample((double(m->h_cell_coords(c, 0)) - 0.5) / double(solver->get_time()), rho, u, p);
        err += std::abs(double(solver->h_conservatives(c, 0)) - rho) * double(m->h_cell_volume(c));
        vol += double(m->h_cell_volume(c));
        rho_max = std::max(rho_max, double(solver->h_conservatives(c, 0)));
    }
    const auto sums = comm::allreduce(std::array<double, 2>{err, vol}, comm::Op::SUM);
    return {sums[0] / sums[1], comm::allreduce(rho_max, comm::Op::MAX)};
}

} // namespace

TEST(HybridFlux, ShocksKeepTheRiemannSolver) {
    const auto [riemann_error, riemann_max] = sod("");
    const auto [hybrid_error, hybrid_max] = sod("convective_flux = \"hybrid\"\n[numerics.hybrid]\ncontact_threshold = 0.0\n");
    // Without the sensor, the central flux alone oscillates at the shock
    const auto [central_error, central_max] =
        sod("convective_flux = \"hybrid\"\n[numerics.hybrid]\nsensor_threshold = 1.0\ncontact_threshold = 0.0\n");
    // The contact and the expansion stay central: a little less sharp, overshoot under 1%
    EXPECT_LT(hybrid_error, 2.0 * riemann_error);
    EXPECT_LT(hybrid_max, 1.01);
    EXPECT_GT(central_error, 2.0 * hybrid_error) << central_max;
    (void)riemann_max;
}

TEST(HybridFlux, ContactSensorBringsTheContactBackToTheRiemannSolver) {
    const auto [riemann_error, riemann_max] = sod("");
    const auto [hybrid_error, hybrid_max] = sod("convective_flux = \"hybrid\"\n[numerics.hybrid]\ncontact_threshold = 0.0\n");
    const auto [contact_error, contact_max] =
        sod("convective_flux = \"hybrid\"\n[numerics.hybrid]\ncontact_threshold = 0.02\n");
    const auto [smooth_error, smooth_max] =
        sod("convective_flux = \"hybrid\"\n[numerics.hybrid]\ncontact_threshold = 0.02\nblending = \"smooth\"\n");
    // 1.74 times the Riemann solver's error without the contact sensor, 1.39 and 1.25 with it (the
    // rest is the central expansion's)
    EXPECT_GT(hybrid_error, 1.6 * riemann_error);
    EXPECT_LT(contact_error, 1.5 * riemann_error);
    EXPECT_LT(smooth_error, 1.35 * riemann_error);
    EXPECT_LT(contact_max, 1.01);
    EXPECT_LT(smooth_max, 1.01);
    (void)riemann_max;
    (void)hybrid_max;
}

namespace {

/** @brief Largest |p - 1| after a density spot at uniform pressure crosses half a periodic box. */
double spot_pressure_error(const std::string & hybrid) {
    const std::string input =
        "[run]\nt_stop = 0.5\ncfl = 0.5\n[mesh]\ntype = \"cartesian\"\nNx = 24\nNy = 24\nLx = 1.0\nLy = 1.0\n"
        "[[periodic]]\nzones = [\"left\", \"right\"]\n[[periodic]]\nzones = [\"bottom\", \"top\"]\n"
        "[initialize]\ntype = \"analytical\"\nrho = \"(x - 0.5)^2 + (y - 0.5)^2 < 0.04 ? 0.25 : 1.0\"\n"
        "u = [\"1.0\", \"1.0\"]\np = \"1.0\"\n"
        "[numerics]\nriemann_solver = \"HLLC\"\nconvective_flux = \"hybrid\"\n"
        "[numerics.face_reconstruction]\ntype = \"TENO\"\norder = 3\n"
        "[physics]\ntype = \"euler\"\ngamma = 1.4\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\n"
        "[output]\ncheck_interval = 1000000\n" + hybrid;
    auto solver = make_solver(input);
    solver->run();
    solver->copy_device_to_host();
    double dp = 0.0;
    for (uint32_t c = 0; c < solver->get_mesh()->n_owned(); c++) {
        const double rho = double(solver->h_conservatives(c, 0));
        double m2 = 0.0;
        FOR_I_DIM m2 += double(solver->h_conservatives(c, 1 + i)) * double(solver->h_conservatives(c, 1 + i));
        dp = std::max(dp, std::abs(0.4 * (double(solver->h_conservatives(c, N_DIM + 1)) - 0.5 * m2 / rho) - 1.0));
    }
    return comm::allreduce(dp, comm::Op::MAX);
}

} // namespace

TEST(HybridFlux, ContactSensorKeepsPressureUniformAcrossAnAdvectedContact) {
    // The compression sensor leaves the contact to the central flux, whose
    // oscillations make pressure waves of 2% (TENO-E 3, 6 cells across the
    // spot's radius); upwinding the contact keeps them below 3e-5
    const double compression = spot_pressure_error("[numerics.hybrid]\ncontact_threshold = 0.0\n");
    const double contact = spot_pressure_error("[numerics.hybrid]\ncontact_threshold = 0.02\n");
    const double smooth = spot_pressure_error("[numerics.hybrid]\ncontact_threshold = 0.02\nblending = \"smooth\"\n");
    EXPECT_GT(compression, 1e-2);
    EXPECT_LT(contact, 0.01 * compression);
    EXPECT_LT(smooth, 0.01 * compression);
    // and the default, 0.05 with the switch
    EXPECT_LT(spot_pressure_error(""), 0.01 * compression);
}

#endif

namespace {

/**
 * @brief The convective kinetic-energy rate minus the pressure work of a TENO5 box at sensor threshold T:
 *        u = -0.1 sin(2 pi x) / (2 pi), v = a times that negated, so that every compressing cell has the
 *        sensor value 1 / (1 + a^2) = 0.6 exactly; zero to round-off when no cell takes the Riemann solver.
 */
double sensor_gap(const double T) {
    const double a = std::sqrt(1.0 / 0.6 - 1.0);
    std::ostringstream s;
    s.precision(17);
    s << "[run]\nn_steps = 1\ncfl = 0.5\n[mesh]\ntype = \"" << (N_DIM == 2 ? "cartesian_tri" : "cartesian_tet")
      << "\"\nNx = 8\nNy = 8\nLx = 1.0\nLy = 1.0\n";
    if (N_DIM == 3) s << "Nz = 3\nLz = 1.0\n[[periodic]]\nzones = [\"back\", \"front\"]\n";
    s << "[[periodic]]\nzones = [\"left\", \"right\"]\n[[periodic]]\nzones = [\"bottom\", \"top\"]\n"
      << "[initialize]\ntype = \"analytical\"\nn_subdivisions = 6\nrho = \"1\"\np = \"1\"\n"
      << "u = [\"-0.1 * sin(2 * pi * x) / (2 * pi)\", \"" << 0.1 * a << " * sin(2 * pi * x) / (2 * pi)\""
      << (N_DIM == 3 ? ", \"0\"" : "") << "]\n"
      << "[physics]\ntype = \"euler\"\ngamma = 1.4\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\n"
      << "[numerics]\nriemann_solver = \"HLLC\"\nconvective_flux = \"hybrid\"\n"
      << "[numerics.hybrid]\nsensor_threshold = " << T << "\ndilatation_scale = 0.0\n"
      << "[numerics.face_reconstruction]\ntype = \"TENO\"\norder = 5\n[output]\ncheck_interval = 1000000\n";
    auto solver = make_solver(s.str());
    solver->copy_device_to_host();
    return double(solver->kinetic_energy_budget().convective) - pressure_work(*solver, 1.4);
}

} // namespace

TEST(HybridFlux, TENOsSensorReadsTheCentralPolynomialsGradients) {
    // Below 0.6 every compressing cell is upwinded; just above it none is with the polynomials' gradients,
    // while least squares' second-order errors upwind some of the simplices at 0.605 and 0.61
    const double upwinded = sensor_gap(0.59);
    EXPECT_GT(std::abs(upwinded), 0.0);
    EXPECT_LT(std::abs(sensor_gap(0.605)), precision_tol<double>(1e-6, 1e-1) * std::abs(upwinded));
}
