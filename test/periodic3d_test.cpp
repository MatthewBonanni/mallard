/**
 * @file periodic3d_test.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Periodic boundaries in 3D: seam geometry on every cell type,
 *        conservation, design order and translation invariance across seams,
 *        and zone pairs of Gmsh files.
 * @version 0.1
 * @date 2026-10-02
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include <gtest/gtest.h>
#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include "gmsh_fixtures.h"
#include "periodic_fixtures.h"
#include "polyhedral_fixtures.h"
#include "scratch.h"
#include "solver.h"
#include "test_fixtures.h"
#include "verification.h"

namespace {

constexpr double GAMMA = 1.4;

struct Case {
    std::string mesh = "cartesian";
    std::array<uint32_t, 3> n = {4, 4, 4};
    std::array<double, 3> L = {1.0, 1.0, 1.0};
    std::string dirs = "xyz";
    std::string recon = "FO";
    std::string extra_recon;
    std::string physics = "type = \"euler\"\n";
    std::string run = "n_steps = 10\ncfl = 0.25\n";
    std::string integrator = "SSPRK3";
    std::string boundaries;
    std::string file;  ///< mesh = "polyhedra": the OpenFOAM case of write_checkerboard_polymesh
};

std::string make_input(const Case & c) {
    std::ostringstream s;
    s << "[run]\n" << c.run;
    if (c.mesh == "polyhedra") {
        s << "[mesh]\ntype = \"file\"\nfilename = \"" << c.file << "\"\n";
        const char * pairs[3] = {"\"left\", \"right\"", "\"bottom\", \"top\"", "\"back\", \"front\""};
        for (size_t d = 0; d < 3; d++) {
            s << "[[periodic]]\nzones = [" << pairs[d] << "]\ntranslation = [" << (d == 0) << ", " << (d == 1) << ", "
              << (d == 2) << "]\n";
        }
    } else {
        s << "[mesh]\ntype = \"" << c.mesh << "\"\n";
        for (size_t d = 0; d < 3; d++) s << "N" << "xyz"[d] << " = " << c.n[d] << "\nL" << "xyz"[d] << " = " << c.L[d] << "\n";
        s << periodic_sides(c.dirs);
    }
    s
      << "[initialize]\ntype = \"constant\"\nu = [0.0, 0.0, 0.0]\np = 1.0\nT = 1.0\n"
      << c.boundaries
      << "[numerics]\nriemann_solver = \"HLLC\"\ntime_integrator = \"" << c.integrator << "\"\n"
      << "[numerics.face_reconstruction]\ntype = \"" << c.recon << "\"\n" << c.extra_recon
      << "[physics]\n" << c.physics << "gamma = 1.4\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\n"
      << "[output]\ncheck_interval = 1000000\n";
    return s.str();
}

using PrimitiveField = std::function<void(double, double, double, double *)>;  // W = [rho, u, v, w, p]

std::unique_ptr<Solver> start(const Case & c, const PrimitiveField & W) {
    auto solver = std::make_unique<Solver>();
    solver->set_distributed(false);
    solver->init(parse_toml(make_input(c)));
    set_cell_averages(*solver, [&](double x, double y, double z, double * U) {
        double w[5];
        W(x, y, z, w);
        U[0] = w[0];
        FOR_I_DIM U[1 + i] = w[0] * w[1 + i];
        U[4] = w[4] / (GAMMA - 1.0) + 0.5 * w[0] * (w[1] * w[1] + w[2] * w[2] + w[3] * w[3]);
    });
    return solver;
}

using MeshParam = std::tuple<std::string, std::string>;  // mesh type, periodic directions
class PeriodicMesh3D : public ::testing::TestWithParam<MeshParam> {};

} // namespace

TEST_P(PeriodicMesh3D, SeamFacesAndVertexNeighborsMeetAfterTheirShift) {
    const auto [type, dirs] = GetParam();
    Case c;
    c.mesh = type;
    c.n = {4, 3, 3};
    c.L = {2.0, 1.0, 1.5};
    c.dirs = dirs;
    Mesh mesh;
    mesh.init(parse_toml(make_input(c)));
    expect_shifts_join_cells(mesh);
}

INSTANTIATE_TEST_SUITE_P(Periodic, PeriodicMesh3D,
    ::testing::Values(MeshParam{"cartesian", "xyz"}, MeshParam{"cartesian_tet", "xyz"},
                      MeshParam{"cartesian_prism", "xz"}, MeshParam{"cartesian_pyramid", "xy"},
                      MeshParam{"cartesian_mixed", "xyz"}));

namespace {

using SchemeParam = std::tuple<std::string, std::string>;  // mesh type, reconstruction
class PeriodicBox3D : public ::testing::TestWithParam<SchemeParam> {};

} // namespace

TEST_P(PeriodicBox3D, PreservesUniformFlowAndConservesMassMomentumAndEnergy) {
    Case c;
    std::tie(c.mesh, c.recon) = GetParam();
    if (c.recon == "TENO") c.extra_recon = "order = 3\n";
    auto uniform = start(c, [](double, double, double, double * W) {
        W[0] = 1.3;
        W[1] = 0.4;
        W[2] = -0.25;
        W[3] = 0.1;
        W[4] = 0.9;
    });
    uniform->run();
    uniform->copy_device_to_host();
    const double U[4] = {1.3, 1.3 * 0.4, -1.3 * 0.25, 1.3 * 0.1};
    for (uint32_t cell = 0; cell < uniform->get_mesh()->n_owned(); cell++) {
        for (size_t i = 0; i < 4; i++) EXPECT_NEAR(uniform->h_conservatives(cell, i), U[i], roundoff(1e-12));
    }
    // With no boundary at all, momentum is conserved too
    auto blob = start(c, [](double x, double y, double z, double * W) {
        const double g = std::exp(-30.0 * ((x - 0.4) * (x - 0.4) + (y - 0.55) * (y - 0.55) + (z - 0.5) * (z - 0.5)));
        W[0] = 1.0 + 0.5 * g;
        W[1] = 0.6;
        W[2] = 0.3;
        W[3] = -0.2;
        W[4] = 1.0 + 0.8 * g;
    });
    const auto before = blob->integrate_conservatives();
    blob->run();
    const auto after = blob->integrate_conservatives();
    FOR_I_CONSERVATIVE EXPECT_NEAR(after[i], before[i], roundoff(1e-12)) << "variable " << int(i);
}

INSTANTIATE_TEST_SUITE_P(Periodic, PeriodicBox3D,
    ::testing::Combine(::testing::Values("cartesian", "cartesian_tet", "cartesian_mixed"),
                       ::testing::Values("FO", "MUSCL", "TENO")));

namespace {

/**
 * @brief Max density error after advecting a periodic density wave for a
 *        quarter period with RK4, with dt ~ h^(order / 4). Along a direction
 *        that the mesh type cannot make periodic, the wave is uniform and
 *        bounded by symmetry walls.
 */
double advection_error(const std::string & mesh, const std::string & dirs, const std::string & recon, int order,
                       uint32_t n) {
    Case c;
    c.mesh = mesh;
    c.dirs = dirs;
    c.n = {n, n, n};
    c.recon = recon;
    c.extra_recon = recon == "TENO" ? "order = " + std::to_string(order) + "\n" : recon == "MUSCL" ? "limiter = \"none\"\n" : "";
    c.integrator = "RK4";
    if (mesh == "polyhedra") {
        c.file = (rank_scratch_dir() / ("mallard_polyhedra_" + std::to_string(n))).string();
        write_checkerboard_polymesh(c.file, n, 0.04);
    }
    const char * zones[3][2] = {{"left", "right"}, {"bottom", "top"}, {"back", "front"}};
    std::array<double, 3> velocity = {1.0, 0.5, 0.25};
    for (size_t d = 0; d < 3; d++) {
        if (dirs.find("xyz"[d]) != std::string::npos) continue;
        velocity[d] = 0.0;
        for (const char * zone : zones[d]) c.boundaries += "[[boundaries]]\nname = \"" + std::string(zone) + "\"\ntype = \"symmetry\"\n";
    }
    const double T = 0.25;
    // RK4 at dt = h / 4 is stable on hexahedra only: the other cells are thinner
    const double dt_scale = mesh == "cartesian" ? 0.25 : 0.0625;
    const uint32_t steps = static_cast<uint32_t>(std::ceil(T / (dt_scale * std::pow(1.0 / n, std::max(1.0, order / 4.0)))));
    c.run = "t_stop = " + std::to_string(T) + "\ndt = " + std::to_string(T / steps) + "\n";
    auto wave = [velocity](double t) {
        return [t, velocity](double x, double y, double z, double * W) {
            const double fx = std::sin(2.0 * M_PI * (x - velocity[0] * t));
            const double fy = velocity[1] != 0.0 ? std::sin(2.0 * M_PI * (y - velocity[1] * t)) : 1.0;
            const double fz = velocity[2] != 0.0 ? std::cos(2.0 * M_PI * (z - velocity[2] * t)) : 1.0;
            W[0] = 1.0 + 0.2 * fx * fy * fz;
            W[1] = velocity[0];
            W[2] = velocity[1];
            W[3] = velocity[2];
            W[4] = 1.0;
        };
    };
    auto solver = start(c, wave(0.0));
    solver->run();
    solver->copy_device_to_host();
    const auto exact = cell_averages_3d(*solver->get_mesh(), [&](double x, double y, double z, double * U) {
        double W[5];
        wave(T)(x, y, z, W);
        U[0] = W[0];
    });
    double err = 0.0;
    for (uint32_t i = 0; i < solver->get_mesh()->n_cells; i++) {
        const double e = std::abs(double(solver->h_conservatives(i, 0)) - double(exact(i, 0)));
        err = std::isfinite(e) ? std::max(err, e) : std::numeric_limits<double>::infinity();
    }
    return err;
}

// mesh type, FO, MUSCL or TENO<order>, coarse n, how far below the design order the observed one may fall
using AdvectionParam = std::tuple<std::string, std::string, uint32_t, double>;
class PeriodicAdvection3D : public ::testing::TestWithParam<AdvectionParam> {};

/** @brief The directions in which each generated mesh type can be periodic. */
std::string periodic_directions(const std::string & mesh) {
    if (mesh == "cartesian_prism") return "xz";
    if (mesh == "cartesian_pyramid") return "xy";
    return "xyz";
}

} // namespace

TEST_P(PeriodicAdvection3D, SmoothWaveConvergesAtDesignOrder) {
    const auto [mesh, scheme, n, slack] = GetParam();
    const std::string recon = scheme.rfind("TENO", 0) == 0 ? "TENO" : scheme;
    const int order = recon == "TENO" ? std::stoi(scheme.substr(4)) : recon == "MUSCL" ? 2 : 1;
    const std::string dirs = periodic_directions(mesh);
    verification::expect_order({"advection", scheme, verification::cells_of(mesh), "max density error",
                                {double(n), double(2 * n)},
                                {advection_error(mesh, dirs, recon, order, n), advection_error(mesh, dirs, recon, order, 2 * n)},
                                double(order), order - slack});
}

INSTANTIATE_TEST_SUITE_P(Periodic, PeriodicAdvection3D,
    ::testing::Values(AdvectionParam{"cartesian", "MUSCL", 8, 0.25}, AdvectionParam{"cartesian", "TENO4", 8, 0.25},
                      AdvectionParam{"polyhedra", "MUSCL", 4, 0.5}));

// The rest of the verification manual's matrix of reconstructions and cell
// types: run by tools/docs/verification.py, too slow for every CI run. First
// order, MUSCL and TENO3 need 12 to 16 cells per wavelength to approach their
// rates, and the meshes stay coarse enough that the bound is the design order
// less 0.5, as for the 3D reconstruction (TENO3DOrder). TENO5 and TENO6 run on
// hexahedra only (several minutes on the other cells), their reconstruction
// on every cell type.
std::vector<AdvectionParam> verification_matrix() {
    std::vector<AdvectionParam> cases = {{"cartesian", "FO", 16, 0.5}, {"cartesian", "TENO3", 12, 0.5},
                                         {"cartesian", "TENO5", 12, 0.5}, {"cartesian", "TENO6", 8, 0.5}};
    for (const char * mesh : {"cartesian_tet", "cartesian_prism", "cartesian_pyramid", "cartesian_mixed"}) {
        cases.insert(cases.end(), {{mesh, "FO", 16, 0.5}, {mesh, "MUSCL", 12, 0.5}, {mesh, "TENO3", 12, 0.5},
                                   {mesh, "TENO4", 8, 0.5}});
    }
    // Warped checkerboards of hexahedra and polyhedra (n blocks per side, each 2 cells)
    cases.insert(cases.end(), {{"polyhedra", "FO", 8, 0.5}, {"polyhedra", "MUSCL", 8, 0.5}});
    return cases;
}

INSTANTIATE_TEST_SUITE_P(DISABLED_Verification, PeriodicAdvection3D, ::testing::ValuesIn(verification_matrix()));

namespace {

using InvarianceParam = std::tuple<std::string, std::string, std::string>;  // mesh type, scheme, domain
class PeriodicInvariance3D : public ::testing::TestWithParam<InvarianceParam> {};

} // namespace

TEST_P(PeriodicInvariance3D, PulseCrossingTheSeamMatchesItsInteriorTranslate) {
    // On a uniform periodic mesh every block is equivalent: a pulse that
    // crosses the seams (in a box, through the corner) evolves exactly as the
    // same pulse translated by whole blocks into the interior, up to round-off.
    // A density jump around the core makes TENO select stencils there; the
    // channel has symmetry walls at y = 0 and y = L.
    const auto [mesh, scheme, domain] = GetParam();
    Case c;
    c.mesh = mesh;
    const uint32_t n = mesh == "cartesian_tet" ? 6 : 8;
    c.n = {n, n, n};
    c.L = {4.0, 4.0, 4.0};
    c.run = "t_stop = 0.5\ndt = 0.05\n";
    if (scheme == "MUSCL_NS") {
        c.recon = "MUSCL";
        c.extra_recon = "limiter = \"venkatakrishnan\"\n";
        c.physics = "type = \"navier_stokes\"\nmu = 0.02\n";
    } else {
        c.recon = "TENO";
        c.extra_recon = "order = 4\n";
    }
    const bool channel = domain == "channel";
    if (channel) {
        c.dirs = "xz";
        c.boundaries = "[[boundaries]]\nname = \"bottom\"\ntype = \"symmetry\"\n"
                       "[[boundaries]]\nname = \"top\"\ntype = \"symmetry\"\n";
    }
    const double L = c.L[0];
    const double h = L / c.n[0];
    auto pulse = [&](double xc, double yc, double zc) {
        return [=](double x, double y, double z, double * W) {
            // Periodic stand-ins for x - xc etc., so the field is smooth on the torus
            auto s = [&](double a) { return L / (2.0 * M_PI) * std::sin(2.0 * M_PI * a / L); };
            const double dx = s(x - xc), dy = s(y - yc), dz = s(z - zc);
            const double r2 = dx * dx + dy * dy + dz * dz;
            const double g = std::exp(-r2);
            W[0] = (1.0 + 0.3 * g) * (r2 < 0.8 ? 1.5 : 1.0);
            W[1] = 1.0 - 0.5 * g * dy;
            W[2] = (channel ? 0.0 : 1.0) + 0.5 * g * dx;
            W[3] = 1.0 + 0.3 * g * dx;
            W[4] = 1.0 + 0.2 * g;
        };
    };
    const int k = 3;
    const std::array<double, 3> t = {k * h, channel ? 0.0 : k * h, k * h};
    auto interior = start(c, pulse(2.0, 2.0, 2.0));
    auto across = start(c, pulse(2.0 + t[0], 2.0 + t[1], 2.0 + t[2]));
    interior->run();
    across->run();
    interior->copy_device_to_host();
    across->copy_device_to_host();
    const auto map = translated_cells(*interior->get_mesh(), t);
    double diff = 0.0;
    for (uint32_t cell = 0; cell < map.size(); cell++) {
        FOR_I_CONSERVATIVE diff = std::max(diff, std::abs(double(across->h_conservatives(map[cell], i)) -
                                                          double(interior->h_conservatives(cell, i))));
    }
    EXPECT_LT(diff, precision_tol<double>(1e-10, 2e-4));
}

INSTANTIATE_TEST_SUITE_P(Periodic, PeriodicInvariance3D,
    ::testing::Values(InvarianceParam{"cartesian", "TENO", "box"}, InvarianceParam{"cartesian", "TENO", "channel"},
                      InvarianceParam{"cartesian_tet", "TENO", "channel"},
                      InvarianceParam{"cartesian_tet", "MUSCL_NS", "box"}));

namespace {

const char * PERIODIC_PAIRS_3D = "[[periodic]]\nzones = [\"left\", \"right\"]\ntranslation = [1.0, 0.0, 0.0]\n"
                                 "[[periodic]]\nzones = [\"bottom\", \"top\"]\ntranslation = [0.0, 1.0, 0.0]\n"
                                 "[[periodic]]\nzones = [\"back\", \"front\"]\ntranslation = [0.0, 0.0, 1.0]\n";

} // namespace

TEST(PeriodicFile3D, ZonePairsJoinAJitteredGmshMeshOfHexahedraAndPrisms) {
    const std::string file = write_temp("mallard_periodic3d.msh", jittered_periodic_mesh_3d(5));
    std::ostringstream s;
    s << "[run]\nn_steps = 8\ncfl = 0.25\n[mesh]\ntype = \"file\"\nfilename = \"" << file << "\"\n"
      << "[initialize]\ntype = \"analytical\"\n"
      << "rho = \"1.0 + 0.4 * exp(-30 * ((x - 0.3)^2 + (y - 0.6)^2 + (z - 0.2)^2))\"\n"
      << "u = [\"0.7\", \"-0.4\", \"0.5\"]\np = \"1.0\"\n"
      << "[numerics]\nriemann_solver = \"HLLC\"\ntime_integrator = \"SSPRK3\"\n"
      << "[numerics.face_reconstruction]\ntype = \"TENO\"\norder = 3\n"
      << "[physics]\ntype = \"euler\"\ngamma = 1.4\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\n"
      << "[output]\ncheck_interval = 1000000\n" << PERIODIC_PAIRS_3D;
    Solver solver;
    solver.init(parse_toml(s.str()));
    const Mesh & mesh = *solver.get_mesh();
    EXPECT_EQ(mesh.n_cells, 5u * 5 * 3 + 5u * 5 * 2 * 2);
    for (uint32_t f = 0; f < mesh.n_faces; f++) EXPECT_GE(mesh.h_cells_of_face(f, 1), 0);
    expect_shifts_join_cells(mesh);
    const auto before = solver.integrate_conservatives();
    solver.run();
    const auto after = solver.integrate_conservatives();
    FOR_I_CONSERVATIVE EXPECT_NEAR(after[i], before[i], roundoff(1e-12)) << "variable " << int(i);
}

TEST(PeriodicFile3D, ZonesThatDoNotMatchAreRejected) {
    // A node of the front zone moved within its plane
    std::string msh = jittered_periodic_mesh_3d(4);
    const size_t front = msh.find("\n" + std::to_string(4 * 25 + 2 * 5 + 2 + 1) + " ");
    ASSERT_NE(front, std::string::npos);
    const size_t end = msh.find('\n', front + 1);
    std::istringstream line(msh.substr(front + 1, end - front - 1));
    uint32_t id;
    double x, y, z;
    line >> id >> x >> y >> z;
    std::ostringstream moved;
    moved.precision(17);
    moved << "\n" << id << " " << x + 0.01 << " " << y << " " << z;
    msh.replace(front, end - front, moved.str());
    const std::string file = write_temp("mallard_periodic3d_mismatch.msh", msh);
    try {
        Mesh().init(parse_toml("[mesh]\ntype = \"file\"\nfilename = \"" + file + "\"\n" + PERIODIC_PAIRS_3D));
        ADD_FAILURE() << "mismatched zones were accepted";
    } catch (const std::runtime_error & e) {
        EXPECT_NE(std::string(e.what()).find("Periodic zones back and front: node"), std::string::npos) << e.what();
        EXPECT_NE(std::string(e.what()).find("has no match in front"), std::string::npos) << e.what();
    }
}
