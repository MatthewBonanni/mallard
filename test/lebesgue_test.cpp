/**
 * @file lebesgue_test.cpp
 * @brief The Lebesgue-constant criterion of the TENO-E central stencils
 *        (docs/design/lebesgue_stencils.md): the chosen stencils' constants, and
 *        the studies of tools/docs/lebesgue.py.
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 */

#include <gtest/gtest.h>
#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "face_reconstruction.h"
#include "gmsh_fixtures.h"
#include "solver.h"
#include "teno_lebesgue.h"
#include "teno_setup.h"
#include "test_fixtures.h"
#include "verification.h"

namespace {

constexpr double MAX_LEBESGUE = N_DIM == 2 ? teno_setup::MAX_LEBESGUE_2D : teno_setup::MAX_LEBESGUE_3D;

// Even across every wall of the unit box, so that mirror images are exact
double smooth_density(const double x, const double y, const double z) {
    return 1.0 + 0.2 * std::cos(2.0 * M_PI * x) * std::cos(M_PI * y) * (N_DIM == 3 ? std::cos(M_PI * z) : 1.0);
}

std::vector<double> density_averages(const Mesh & mesh) {
    std::vector<double> out(mesh.n_cells);
#if N_DIM == 2
    const auto avg = cell_averages(mesh, [](double x, double y, double * U) {
        for (size_t i = 0; i < N_CONSERVATIVE; i++) U[i] = 0.0;
        U[0] = smooth_density(x, y, 0.0);
    });
#else
    const auto avg = cell_averages_3d(mesh, [](double x, double y, double z, double * U) {
        for (size_t i = 0; i < N_CONSERVATIVE; i++) U[i] = 0.0;
        U[0] = smooth_density(x, y, z);
    });
#endif
    for (uint32_t c = 0; c < mesh.n_cells; c++) out[c] = double(avg(c, 0));
    return out;
}

/**
 * @brief Gmsh 2.2 file of the unit square: n columns, four rows of
 *        quadrilaterals along the bottom of heights 0.28, 0.4, 0.56 and 0.8
 *        times the column width (aspect ratios 3.6 to 1.25), under rows of
 *        triangles with jittered interior nodes, the transition of a wall
 *        layer to a triangulated core (docs/numerics/teno_e.md#stencils).
 */
std::string stretched_transition_mesh(const uint32_t n) {
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> jitter(-0.2, 0.2);
    const double dx = 1.0 / n;
    std::vector<double> ys = {0.0};
    for (const double r : {0.28, 0.4, 0.56, 0.8}) ys.push_back(ys.back() + r * dx);
    const uint32_t n_quad_rows = 4;
    const double y0 = ys.back();
    const uint32_t m = static_cast<uint32_t>(std::lround((1.0 - y0) / dx));
    for (uint32_t j = 1; j <= m; j++) ys.push_back(y0 + (1.0 - y0) * j / m);
    const uint32_t ny = static_cast<uint32_t>(ys.size()) - 1;
    auto id = [&](uint32_t i, uint32_t j) { return std::to_string(j * (n + 1) + i + 1); };
    std::ostringstream s;
    s << "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$PhysicalNames\n4\n"
      << "1 1 \"bottom\"\n1 2 \"right\"\n1 3 \"top\"\n1 4 \"left\"\n$EndPhysicalNames\n";
    s << "$Nodes\n" << (n + 1) * (ny + 1) << "\n";
    for (uint32_t j = 0; j <= ny; j++) {
        for (uint32_t i = 0; i <= n; i++) {
            const bool moved = i > 0 && i < n && j > n_quad_rows && j < ny;
            const double x = (i + (moved ? jitter(rng) : 0.0)) * dx;
            const double y = ys[j] + (moved ? jitter(rng) * dx : 0.0);
            s << id(i, j) << " " << x << " " << y << " 0\n";
        }
    }
    std::vector<std::string> elements;
    for (uint32_t i = 0; i < n; i++) {
        elements.push_back("1 2 1 1 " + id(i, 0) + " " + id(i + 1, 0));
        elements.push_back("1 2 3 3 " + id(i + 1, ny) + " " + id(i, ny));
    }
    for (uint32_t j = 0; j < ny; j++) {
        elements.push_back("1 2 4 4 " + id(0, j + 1) + " " + id(0, j));
        elements.push_back("1 2 2 2 " + id(n, j) + " " + id(n, j + 1));
    }
    for (uint32_t j = 0; j < ny; j++) {
        for (uint32_t i = 0; i < n; i++) {
            const std::string a = id(i, j), b = id(i + 1, j), c = id(i + 1, j + 1), d = id(i, j + 1);
            if (j < n_quad_rows) {
                elements.push_back("3 2 0 1 " + a + " " + b + " " + c + " " + d);
            } else if ((i + j) % 2 == 0) {
                elements.push_back("2 2 0 1 " + a + " " + b + " " + c);
                elements.push_back("2 2 0 1 " + a + " " + c + " " + d);
            } else {
                elements.push_back("2 2 0 1 " + a + " " + b + " " + d);
                elements.push_back("2 2 0 1 " + b + " " + c + " " + d);
            }
        }
    }
    s << "$EndNodes\n$Elements\n" << elements.size() << "\n";
    for (size_t k = 0; k < elements.size(); k++) s << k + 1 << " " << elements[k] << "\n";
    s << "$EndElements\n";
    return s.str();
}

std::shared_ptr<Mesh> mesh_from(const std::string & type, const uint32_t n) {
    std::string content;
    if (type == "jittered_mixed") content = jittered_mixed_mesh(n);
    if (type == "stretched_transition") content = stretched_transition_mesh(n);
    if (type == "jittered_tet") content = jittered_tetrahedral_mesh(n);
    if (content.empty()) return N_DIM == 2 ? make_mesh(type, n, n) : make_mesh_3d(type, n, n, n);
    const std::string file = write_temp("mallard_lebesgue_" + type + "_" + std::to_string(n) + ".msh", content);
    auto mesh = std::make_shared<Mesh>();
    mesh->init(parse_toml("[mesh]\ntype = \"file\"\nfilename = \"" + file + "\"\n"));
    mesh->copy_host_to_device();
    return mesh;
}

std::unique_ptr<TENO> unshared_teno(std::shared_ptr<Mesh> mesh, const BoundaryData & bd, const int order,
                                    const double stencil_factor = 2.0) {
    auto teno = std::make_unique<TENO>();
    teno->set_mesh(mesh);
    teno->set_boundaries(bd);
    teno->share_tables = false;
    std::ostringstream in;
    in << "type = \"TENO\"\norder = " << order << "\nstencil_factor = " << stencil_factor
       << "\ntroubled_threshold = 1e9\n";
    teno->init(parse_toml(in.str()));
    return teno;
}

/** @brief Density face values of the TENO's reconstruction (central stencils: smooth cells) of the averages. */
Kokkos::View<rtype **[2][N_CONSERVATIVE]>::host_mirror_type face_densities(TENO & teno, const Mesh & mesh,
                                                                            const std::vector<double> & rho) {
    Kokkos::View<rtype *[N_CONSERVATIVE]> W("W", mesh.n_cells);
    auto h_W = Kokkos::create_mirror_view(W);
    for (uint32_t c = 0; c < mesh.n_cells; c++) {
        for (size_t i = 0; i < N_CONSERVATIVE; i++) h_W(c, i) = 0.0_r;
        h_W(c, 0) = rtype(rho[c]);
        h_W(c, N_CONSERVATIVE - 1) = 1.0_r;
    }
    Kokkos::deep_copy(W, h_W);
    Kokkos::View<rtype **[2][N_CONSERVATIVE]> face_W("face_W", mesh.n_faces, teno.n_face_quadrature_points());
    teno.calc_face_values(W, face_W);
    return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), face_W);
}

/** @brief Largest density error of the face values of the smooth field. */
double face_error(TENO & teno, const Mesh & mesh) {
    const auto face_W = face_densities(teno, mesh, density_averages(mesh));
    double err = 0.0;
    for (const auto & face : face_points(teno, mesh)) {
        for (const ReconstructionPoint & p : face) {
            const double exact = smooth_density(p.x[0], p.x[1], p.x[2]);
            for (uint8_t side = 0; side < 2; side++) {
                if (mesh.h_cells_of_face(p.face, side) < 0) continue;
                err = std::max(err, std::abs(double(face_W(p.face, p.q, side, 0)) - exact));
            }
        }
    }
    return err;
}

void write_study(const std::string & line) {
    const char * path = std::getenv("MALLARD_LEBESGUE_STUDY");
    if (path == nullptr || *path == '\0') return;
    std::ofstream(path, std::ios::app) << line << "\n";
}

std::string bound_json() {
    return MAX_LEBESGUE < 1e100 ? verification::json_number(MAX_LEBESGUE) : "null";
}

} // namespace

class LebesgueBound : public ::testing::TestWithParam<int> {};

TEST_P(LebesgueBound, ChosenCentralStencilsAreWithinTheBoundOnAMixedMeshWithWalls) {
    // The setup grows each central stencil until the Lebesgue constant of its
    // reconstruction at the cell's face points is within the bound. In 3D the
    // fixed size ceil(2 N_r) reaches 9.4, 34, 258 and 126 at orders 3 to 6 on
    // this mesh, and with the bound of 10 wall cells of mixed and jittered
    // tilings had growing modes (#126, #229). The constants are recomputed here
    // from the stored tables, which must also reproduce the kernel's face values
    const int order = GetParam();
#if N_DIM == 2
    auto mesh = mesh_from("stretched_transition", 10);
#else
    auto mesh = make_mesh_3d("cartesian_mixed", 6, 6, 6);
#endif
    const BoundaryData bd = make_uniform_boundaries(*mesh, BoundaryType::SYMMETRY, 1.4_r);
    auto teno = unshared_teno(mesh, bd, order);
    const std::vector<double> rho = density_averages(*mesh);
    const auto face_W = face_densities(*teno, *mesh, rho);
    double largest = 0.0, mismatch = 0.0;
    uint32_t over = 0;
    for_each_central_weights(*teno, *mesh, [&](const CentralWeights & w) {
        largest = std::max(largest, w.lebesgue);
        over += w.lebesgue > MAX_LEBESGUE;
        for (size_t q = 0; q < w.c.size(); q++) {
            double u = rho[w.cell];
            for (size_t s = 0; s < w.cells.size(); s++) u += w.c[q][s] * (rho[uint32_t(w.cells[s])] - rho[w.cell]);
            const uint32_t f = w.points[q][0];
            const uint8_t side = mesh->h_cells_of_face(f, 0) == int64_t(w.cell) ? 0 : 1;
            mismatch = std::max(mismatch, std::abs(u - double(face_W(f, w.points[q][1], side, 0))));
        }
    });
    std::cout << "order " << order << ": largest Lebesgue constant " << largest << ", " << over << " cells above "
              << MAX_LEBESGUE << std::endl;
    EXPECT_LT(mismatch, precision_tol<double>(1e-12, 1e-5));
    // Where no stencil up to the cap is within the bound, 3D takes the smallest
    // within LEBESGUE_SLACK of the best: at order 5 four corner prisms (4.8),
    // at order 6 cells next to the walls (up to 7.0) and interior pyramids (4.7).
    // The documented bounds, not the compiled ones, so that raising them fails
    const double bound = N_DIM == 2 ? 10.0 : 4.0;
    const double ceiling = N_DIM == 2 || order <= 4 ? bound : order == 5 ? 1.25 * bound : 2.0 * bound;
    EXPECT_LE(largest, ceiling);
}

INSTANTIATE_TEST_SUITE_P(Orders, LebesgueBound, ::testing::Values(3, 4, 5, 6));

namespace {

using StudyParam = std::tuple<std::string, int, double>;
class LebesgueStudy : public ::testing::TestWithParam<StudyParam> {};

} // namespace

TEST_P(LebesgueStudy, ChosenStencils) {
    // tools/docs/lebesgue.py runs these with builds of other bounds: each
    // cell's Lebesgue constant and central stencil size on a box with walls,
    // and the face-value error of a smooth field there and on twice as many
    // cells per side
    const auto [type, order, factor] = GetParam();
    const uint32_t n = N_DIM == 2 ? 10 : 4;
    double errors[2];
    std::vector<double> lebesgue;
    std::vector<uint32_t> sizes;
    for (const uint32_t k : {1u, 2u}) {
        auto mesh = mesh_from(type, k * n);
        const BoundaryData bd = make_uniform_boundaries(*mesh, BoundaryType::SYMMETRY, 1.4_r);
        std::unique_ptr<TENO> teno;
        try {
            teno = unshared_teno(mesh, bd, order, factor);
        } catch (const std::runtime_error & e) {
            // stencil_factor 3 on 2D quadrilaterals at orders 3 and 4: every size
            // from 3 N_r to the cap of 3.5 N_r splits a shell of the lattice
            GTEST_SKIP() << e.what();
        }
        errors[k - 1] = face_error(*teno, *mesh);
        if (k != 1) continue;
        for_each_central_weights(*teno, *mesh, [&](const CentralWeights & w) {
            lebesgue.push_back(w.lebesgue);
            sizes.push_back(uint32_t(w.cells.size()));
        });
    }
    std::vector<double> s(sizes.begin(), sizes.end());
    std::ostringstream line;
    line << "{\"study\": \"stencils\", \"dim\": " << N_DIM << ", \"bound\": " << bound_json() << ", \"factor\": "
         << verification::json_number(factor) << ", \"cells\": " << verification::json_string(type)
         << ", \"order\": " << order << ", \"n\": [" << n << ", " << 2 * n << "], \"errors\": ["
         << verification::json_number(errors[0]) << ", " << verification::json_number(errors[1])
         << "], \"lebesgue\": " << verification::json_numbers(lebesgue) << ", \"sizes\": "
         << verification::json_numbers(s) << "}";
    write_study(line.str());
    std::cout << type << ", order " << order << ", factor " << factor << ": largest Lebesgue constant "
              << *std::max_element(lebesgue.begin(), lebesgue.end()) << ", errors " << errors[0] << " -> " << errors[1]
              << std::endl;
}

#if N_DIM == 2
INSTANTIATE_TEST_SUITE_P(DISABLED_Verification, LebesgueStudy,
    ::testing::Combine(::testing::Values("cartesian", "cartesian_tri", "jittered_mixed", "stretched_transition"), ::testing::Values(3, 4, 5, 6),
                       ::testing::Values(2.0, 3.0)));
#else
INSTANTIATE_TEST_SUITE_P(DISABLED_Verification, LebesgueStudy,
    ::testing::Combine(::testing::Values("cartesian", "cartesian_tet", "cartesian_prism", "cartesian_pyramid",
                                         "cartesian_mixed", "jittered_tet"),
                       ::testing::Values(3, 4, 5, 6), ::testing::Values(2.0, 3.0)));
#endif

namespace {

/** @brief Largest speed at t = 2 of a grid-scale velocity perturbation of 1e-3 of a gas at rest. */
double largest_speed_at_rest(const std::string & mesh, const int order, const double factor) {
    std::ostringstream in;
    in << "[run]\nt_stop = 2.0\ncfl = 0.2\n" << mesh
       << "[initialize]\ntype = \"analytical\"\nrho = \"1.0\"\n"
       << "u = [\"1e-3 * sin(37 * x + 23 * y)\", \"1e-3 * cos(29 * x - 41 * y)\""
       << (N_DIM == 3 ? ", \"1e-3 * sin(31 * z - 19 * x)\"" : "") << "]\n"
       << "p = \"1.0\"\n[numerics]\nriemann_solver = \"HLLC\"\ntime_integrator = \"SSPRK3\"\n"
       << "[numerics.face_reconstruction]\ntype = \"TENO\"\norder = " << order << "\nstencil_factor = " << factor
       << "\n[physics]\ntype = \"euler\"\ngamma = 1.4\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\n"
       << "[output]\ncheck_interval = 1000000\n";
    Solver solver;
    solver.init(parse_toml(in.str()));
    solver.run();
    solver.copy_device_to_host();
    double speed = 0.0;
    for (uint32_t i = 0; i < solver.get_mesh()->n_cells; i++) {
        double q2 = 0.0;
        for (size_t d = 0; d < N_DIM; d++) q2 += std::pow(double(solver.h_conservatives(i, 1 + d) / solver.h_conservatives(i, 0)), 2);
        speed = std::max(speed, std::sqrt(q2));
    }
    return speed;
}

/** @brief The stability battery's boxes (docs/numerics/teno_e.md, "3D stability"), and two 2D ones. */
std::string battery_mesh(const std::string & name) {
    const char * zones[] = {"left", "right", "bottom", "top", "back", "front"};
    std::ostringstream in;
    const bool side = name == "prisms, side walls";
    if (name == "transition, walls") {
        in << "[mesh]\ntype = \"file\"\nfilename = \""
           << write_temp("mallard_lebesgue_battery_transition.msh", stretched_transition_mesh(10)) << "\"\n";
    } else if (name == "jittered mixed, walls") {
        in << "[mesh]\ntype = \"file\"\nfilename = \""
           << write_temp("mallard_lebesgue_battery_mixed.msh", jittered_mixed_mesh(10)) << "\"\n";
    } else if (name == "mixed, walls") {
        in << "[mesh]\ntype = \"cartesian_mixed\"\nNx = 4\nNy = 4\nNz = 4\n";
    } else if (name == "jittered tetrahedra, walls") {
        in << "[mesh]\ntype = \"file\"\nfilename = \""
           << write_temp("mallard_lebesgue_battery_tets.msh", jittered_tetrahedral_mesh(4)) << "\"\n";
    } else {
        in << "[mesh]\ntype = \"cartesian_prism\"\nNx = 6\nNy = 6\nNz = 4\nLz = " << 4.0 / 6.0 / 2.0 << "\n";
    }
    for (const char * zone : zones) {
        if (N_DIM == 2 && (std::string(zone) == "back" || std::string(zone) == "front")) continue;
        const bool wall = !side || std::string(zone) == "left" || std::string(zone) == "right";
        if (wall) in << "[[boundaries]]\nname = \"" << zone << "\"\ntype = \"symmetry\"\n";
    }
    if (side) {
        in << "[[periodic]]\nzones = [\"bottom\", \"top\"]\ntranslation = [0.0, 1.0, 0.0]\n"
           << "[[periodic]]\nzones = [\"back\", \"front\"]\ntranslation = [0.0, 0.0, " << 4.0 / 6.0 / 2.0 << "]\n";
    }
    return in.str();
}

using StabilityParam = std::tuple<std::string, int, double>;
class LebesgueStability : public ::testing::TestWithParam<StabilityParam> {};

} // namespace

TEST(LebesgueBoundSolver, PerturbationAtRestStaysBoundedWhereFixedStencilsGrow) {
    // At order 4 the fixed central stencils of ceil(2 N_r) entries (Lebesgue
    // constants up to 59 on the 2D wall-layer transition) let a grid-scale
    // perturbation of 1e-3 grow to 0.32 (2D) and 0.57 (3D walled prisms) by
    // t = 2; with the bound it decays (4e-4, 1.3e-4)
    const double speed = largest_speed_at_rest(battery_mesh(N_DIM == 2 ? "transition, walls" : "prisms, walls"), 4, 2.0);
    std::cout << "largest speed at t = 2: " << speed << std::endl;
    EXPECT_LT(speed, 1e-3);
}

TEST_P(LebesgueStability, PerturbationAtRest) {
    // tools/docs/lebesgue.py: the largest speed at t = 2, which a growing mode
    // of the linearized scheme takes far above the initial 1e-3
    const auto [name, order, factor] = GetParam();
    const double speed = largest_speed_at_rest(battery_mesh(name), order, factor);
    std::ostringstream line;
    line << "{\"study\": \"stability\", \"dim\": " << N_DIM << ", \"bound\": " << bound_json() << ", \"factor\": "
         << verification::json_number(factor) << ", \"case\": " << verification::json_string(name)
         << ", \"order\": " << order << ", \"speed\": " << verification::json_number(speed) << "}";
    write_study(line.str());
    std::cout << name << ", order " << order << ", factor " << factor << ": largest speed at t = 2: " << speed << std::endl;
}

#if N_DIM == 2
INSTANTIATE_TEST_SUITE_P(DISABLED_Verification, LebesgueStability,
    ::testing::Combine(::testing::Values("transition, walls", "jittered mixed, walls"), ::testing::Values(3, 4, 5, 6),
                       ::testing::Values(2.0, 3.0)));
#else
INSTANTIATE_TEST_SUITE_P(DISABLED_Verification, LebesgueStability,
    ::testing::Combine(::testing::Values("prisms, walls", "prisms, side walls", "mixed, walls", "jittered tetrahedra, walls"),
                       ::testing::Values(3, 4, 5, 6), ::testing::Values(2.0, 3.0)));
#endif
