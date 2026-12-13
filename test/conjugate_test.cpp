/**
 * @file conjugate_test.cpp
 * @brief Conjugate heat transfer through the solver: a gas at rest and a solid
 *        wall in series reach the composite wall's exact steady state, the
 *        coupling's lag is below the spatial error, distributed runs are the
 *        serial run, and the input's mistakes are reported.
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "comm.h"
#include "gmsh_fixtures.h"
#include "mpi_compare.h"
#include "scratch.h"
#include "solver.h"
#include "test_fixtures.h"

namespace {

// Gas (R = 1, cp = 3.5) with k = mu cp / Pr = 0.25, and a solid of k = 0.5: the composite wall of x in [0, 1/2]
// gas and [1/2, 1] solid between T = 1.5 at x = 0 and T = 1 at x = 1
constexpr double T_LEFT = 1.5, T_RIGHT = 1.0, K_GAS = 0.25, K_SOLID = 0.5;

/** @brief The exact steady temperature, and the heat flux through the wall. */
double exact_T(const double x) {
    const double q = (T_LEFT - T_RIGHT) / (0.5 / K_GAS + 0.5 / K_SOLID);
    return x < 0.5 ? T_LEFT - q * x / K_GAS : T_LEFT - q * 0.5 / K_GAS - q * (x - 0.5) / K_SOLID;
}

/**
 * @brief Gmsh 2.2 file of [0, 1] x [0, 1/4]: nx by 2 cells, quads in the even
 *        columns and triangle pairs in the odd ones (or quads alone), cell zones "gas" (x < 1/2)
 *        and "wall", face zones left, right, bottom, top.
 */
std::string strip(const uint32_t nx, const bool triangles = true) {
    const uint32_t ny = 2;
    std::ostringstream s;
    s.precision(17);
    s << "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$PhysicalNames\n6\n"
      << "1 1 \"bottom\"\n1 2 \"right\"\n1 3 \"top\"\n1 4 \"left\"\n2 5 \"gas\"\n2 6 \"wall\"\n$EndPhysicalNames\n";
    auto id = [&](uint32_t i, uint32_t j) { return j * (nx + 1) + i + 1; };
    s << "$Nodes\n" << (nx + 1) * (ny + 1) << "\n";
    for (uint32_t j = 0; j <= ny; j++) {
        for (uint32_t i = 0; i <= nx; i++) s << id(i, j) << " " << double(i) / nx << " " << 0.125 * j << " 0\n";
    }
    std::vector<std::string> elements;
    for (uint32_t i = 0; i < nx; i++) {
        elements.push_back("1 2 1 1 " + std::to_string(id(i, 0)) + " " + std::to_string(id(i + 1, 0)));
        elements.push_back("1 2 3 3 " + std::to_string(id(i + 1, ny)) + " " + std::to_string(id(i, ny)));
    }
    for (uint32_t j = 0; j < ny; j++) {
        elements.push_back("1 2 4 4 " + std::to_string(id(0, j + 1)) + " " + std::to_string(id(0, j)));
        elements.push_back("1 2 2 2 " + std::to_string(id(nx, j)) + " " + std::to_string(id(nx, j + 1)));
    }
    for (uint32_t j = 0; j < ny; j++) {
        for (uint32_t i = 0; i < nx; i++) {
            const auto a = std::to_string(id(i, j)), b = std::to_string(id(i + 1, j));
            const auto c = std::to_string(id(i + 1, j + 1)), d = std::to_string(id(i, j + 1));
            const std::string tags = 2 * i < nx ? "2 5 1 " : "2 6 1 ";
            if (i % 2 == 0 || !triangles) {
                elements.push_back("3 " + tags + a + " " + b + " " + c + " " + d);
            } else {
                elements.push_back("2 " + tags + a + " " + b + " " + c);
                elements.push_back("2 " + tags + a + " " + c + " " + d);
            }
        }
    }
    s << "$EndNodes\n$Elements\n" << elements.size() << "\n";
    for (size_t k = 0; k < elements.size(); k++) s << k + 1 << " " << elements[k] << "\n";
    s << "$EndElements\n";
    return s.str();
}

/** @brief s with its first from replaced by to; from must be in s. */
void replace_once(std::string & s, const std::string & from, const std::string & to) {
    const size_t at = s.find(from);
    ASSERT_NE(at, std::string::npos) << from;
    s.replace(at, from.size(), to);
}

/** @brief The composite wall case on strip(nx), from T = 1 everywhere. */
std::string composite_wall(const std::string & mesh, const std::string & run, const std::string & extra = "") {
    std::ostringstream s;
    s.precision(17);
    s << "[run]\n" << run << "[mesh]\ntype = \"file\"\nfilename = \"" << mesh << "\"\n"
      << "[initialize]\ntype = \"analytical\"\nrho = 1.0\nu = [0.0, 0.0]\np = 1.0\n"
      << "[[boundaries]]\nname = \"left\"\ntype = \"wall_isothermal\"\nT = " << T_LEFT << "\n"
      << "[[boundaries]]\nname = \"bottom\"\ntype = \"symmetry\"\n[[boundaries]]\nname = \"top\"\ntype = \"symmetry\"\n"
      << "[numerics]\nriemann_solver = \"HLLC\"\ntime_integrator = \"SSPRK3\"\n"
      << "[numerics.face_reconstruction]\ntype = \"MUSCL\"\n"
      << "[physics]\ntype = \"navier_stokes\"\ngamma = 1.4\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\n"
      << "mu = " << K_GAS * 0.7 / 3.5 << "\nPr = 0.7\n"
      << "[[materials]]\nname = \"slab\"\ndensity = 1.0\nspecific_heat = 1.0\nconductivity = " << K_SOLID << "\n"
      << "[[solids]]\nzone = \"wall\"\nmaterial = \"slab\"\ninitial_temperature = 1.0\n"
      << "[[solid_boundaries]]\nname = \"right\"\ntype = \"fixed_temperature\"\ntemperature = " << T_RIGHT << "\n"
      << "[[solid_boundaries]]\nname = \"bottom\"\ntype = \"adiabatic\"\n"
      << "[[solid_boundaries]]\nname = \"top\"\ntype = \"adiabatic\"\n"
      << extra << "[output]\ncheck_interval = 1000000\n";
    return s.str();
}

struct Temperatures {
    std::map<uint64_t, double> gas;    // by global cell
    std::map<uint64_t, double> solid;  // by global solid cell
    double error = 0.0;                // largest |T - exact_T| of both
    double interface_heat = 0.0;       // into the solid since the start
};

/** @brief The temperatures of every rank's owned cells after the run, gathered, and their largest error from exact(x, y). */
Temperatures run_case(const std::string & input,
                      const std::function<double(double, double)> & exact = [](double x, double) { return exact_T(x); }) {
    Solver solver;
    EXPECT_EQ(solver.init(parse_toml(input)), 0);
    solver.run();
    solver.copy_device_to_host();
    Temperatures out;
    const Mesh & mesh = *solver.get_mesh();
    const double R = double(solver.get_physics().R);
    std::vector<double> local;
    for (uint32_t c = 0; c < mesh.n_owned(); c++) {
        const double rho = double(solver.h_conservatives(c, 0));
        double kinetic = 0.0;
        for (uint8_t i = 0; i < N_DIM; i++) kinetic += std::pow(double(solver.h_conservatives(c, 1 + i)), 2);
        const double e = (double(solver.h_conservatives(c, N_DIM + 1)) - 0.5 * kinetic / rho) / rho;
        const double T = e * (double(solver.get_physics().gamma) - 1.0) / R;
        local.insert(local.end(), {0.0, double(mesh.h_global_cell(c)), T, double(mesh.h_cell_coords(c, 0)),
                                   double(mesh.h_cell_coords(c, 1))});
    }
    const ConjugateHeatTransfer & cht = *solver.get_conjugate();
    const Mesh & s_mesh = cht.solid().get_mesh();
    const auto T_s = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), cht.solid().temperature);
    for (uint32_t c = 0; c < s_mesh.n_owned(); c++) {
        local.insert(local.end(), {1.0, double(s_mesh.h_global_cell(c)), double(T_s(c)), double(s_mesh.h_cell_coords(c, 0)),
                                   double(s_mesh.h_cell_coords(c, 1))});
    }
    out.interface_heat = cht.interface_heat();
    const std::vector<double> all = solver.is_distributed() ? comm::allgatherv(local) : local;
    for (size_t i = 0; i + 4 < all.size(); i += 5) {
        (all[i] == 0.0 ? out.gas : out.solid)[uint64_t(all[i + 1])] = all[i + 2];
        out.error = std::max(out.error, std::abs(all[i + 2] - exact(all[i + 3], all[i + 4])));
    }
    return out;
}

// The annulus: gas for r in [1/2, 1] inside a solid ring for r in [1, 3/2], k as in the composite wall,
// between T = 1.5 at r = 1/2 and T = 1 at r = 3/2
constexpr double R_IN = 0.5, R_MID = 1.0, R_OUT = 1.5;

/** @brief The exact steady temperature of the annulus: ln r on either side, the heat per length the same. */
double annulus_T(const double x, const double y) {
    const double r = std::hypot(x, y);
    const double Q = (T_LEFT - T_RIGHT) / (std::log(R_MID / R_IN) / K_GAS + std::log(R_OUT / R_MID) / K_SOLID);
    const double T_mid = T_LEFT - Q * std::log(R_MID / R_IN) / K_GAS;
    return r < R_MID ? T_LEFT - Q * std::log(r / R_IN) / K_GAS : T_mid - Q * std::log(r / R_MID) / K_SOLID;
}

/**
 * @brief Gmsh 2.2 file of the annulus: n_t quadrilaterals around, n_r across the gas and n_r across the ring,
 *        cell zones "gas" and "ring", face zones "inner", "outer" and "solid_interface" (the circle between
 *        gas and ring), each a circle of Gmsh lines of the given order (1 to 3) whose extra nodes lie on it.
 */
std::string annulus(const uint32_t n_t, const uint32_t n_r, const uint32_t order) {
    std::ostringstream s;
    s.precision(17);
    const uint32_t rings = 2 * n_r + 1;
    auto id = [&](uint32_t i, uint32_t j) { return j * n_t + i % n_t + 1; };
    auto radius = [&](uint32_t j) { return j <= n_r ? R_IN + (R_MID - R_IN) * j / n_r : R_MID + (R_OUT - R_MID) * (j - n_r) / n_r; };
    std::vector<std::string> nodes, elements;
    for (uint32_t j = 0; j < rings; j++) {
        for (uint32_t i = 0; i < n_t; i++) {
            const double t = 2.0 * M_PI * i / n_t;
            std::ostringstream n;
            n.precision(17);
            n << id(i, j) << " " << radius(j) * std::cos(t) << " " << radius(j) * std::sin(t) << " 0";
            nodes.push_back(n.str());
        }
    }
    for (const auto & [tag, j] : {std::pair<int, uint32_t>{1, 0}, {2, n_r}, {3, 2 * n_r}}) {
        for (uint32_t i = 0; i < n_t; i++) {
            std::string e = std::string(order == 1 ? "1" : order == 2 ? "8" : "26") + " 2 " + std::to_string(tag) + " " +
                            std::to_string(tag) + " " + std::to_string(id(i, j)) + " " + std::to_string(id(i + 1, j));
            for (uint32_t k = 1; k < order; k++) {
                const double t = 2.0 * M_PI * (i + double(k) / order) / n_t;
                std::ostringstream n;
                n.precision(17);
                n << nodes.size() + 1 << " " << radius(j) * std::cos(t) << " " << radius(j) * std::sin(t) << " 0";
                nodes.push_back(n.str());
                e += " " + std::to_string(nodes.size());
            }
            elements.push_back(e);
        }
    }
    for (uint32_t j = 0; j + 1 < rings; j++) {
        for (uint32_t i = 0; i < n_t; i++) {
            elements.push_back("3 2 " + std::string(j < n_r ? "4" : "5") + " 1 " + std::to_string(id(i, j)) + " " +
                               std::to_string(id(i + 1, j)) + " " + std::to_string(id(i + 1, j + 1)) + " " +
                               std::to_string(id(i, j + 1)));
        }
    }
    s << "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$PhysicalNames\n5\n1 1 \"inner\"\n1 2 \"solid_interface\"\n"
      << "1 3 \"outer\"\n2 4 \"gas\"\n2 5 \"ring\"\n$EndPhysicalNames\n$Nodes\n" << nodes.size() << "\n";
    for (const std::string & n : nodes) s << n << "\n";
    s << "$EndNodes\n$Elements\n" << elements.size() << "\n";
    for (size_t k = 0; k < elements.size(); k++) s << k + 1 << " " << elements[k] << "\n";
    s << "$EndElements\n";
    return s.str();
}

/** @brief The annulus case on mesh: the composite wall's gas and solid, with its walls on the circles. */
std::string annulus_case(const std::string & mesh, const std::string & run, const std::string & extra = "") {
    std::string s = composite_wall(mesh, run, extra);
    replace_once(s, "name = \"left\"", "name = \"inner\"");
    replace_once(s, "[[boundaries]]\nname = \"bottom\"\ntype = \"symmetry\"\n[[boundaries]]\nname = \"top\"\ntype = \"symmetry\"\n", "");
    replace_once(s, "name = \"right\"", "name = \"outer\"");
    replace_once(s, "[[solid_boundaries]]\nname = \"bottom\"\ntype = \"adiabatic\"\n"
                    "[[solid_boundaries]]\nname = \"top\"\ntype = \"adiabatic\"\n", "");
    replace_once(s, "zone = \"wall\"", "zone = \"ring\"");
    return s;
}

/** @brief [[mesh.curved]] circles on the annulus's three zones. */
const std::string ANNULUS_CIRCLES =
    "[[mesh.curved]]\nzone = \"inner\"\ntype = \"circle\"\ncenter = [0.0, 0.0]\nradius = 0.5\n"
    "[[mesh.curved]]\nzone = \"solid_interface\"\ntype = \"circle\"\ncenter = [0.0, 0.0]\nradius = 1.0\n"
    "[[mesh.curved]]\nzone = \"outer\"\ntype = \"circle\"\ncenter = [0.0, 0.0]\nradius = 1.5\n";

} // namespace

// The gas and the solid conduct in series to the composite wall's piecewise
// linear profile, which both discretizations hold exactly: the error is the
// distance to steady state. Fails if the wall temperature does not follow
// flux continuity (the gas sees its initial wall temperature, or the solid
// misses the gas's heat), or if the heat flows go to the wrong faces.
TEST(ConjugateTest, CompositeWallReachesTheExactSteadyState) {
    const std::string mesh = write_temp_shared("mallard_cht_quads_8.msh", strip(8, false));
    const Temperatures T = run_case(composite_wall(mesh, "n_steps = 2000\ncfl = 0.8\n"));
    EXPECT_LT(T.error, std::max(1e-10 * (T_LEFT - T_RIGHT), 100.0 * double(std::numeric_limits<rtype>::epsilon()) * T_LEFT));
    EXPECT_EQ(T.solid.size(), 8u);
}

// The coupling lags by a step: the gas sees the solid's temperature of the
// step's start. Halfway to steady state, the heat that went into the solid
// changes less from a time step four times smaller than from a mesh twice as
// fine (each at its own CFL-limited step), so the lag is below the spatial
// error. Fails if the lag grows, e.g. a solid step every few flow steps or
// the solid's values sent to the flow before its step instead of after.
TEST(ConjugateTest, LagIsBelowTheSpatialError) {
    const std::string coarse = write_temp_shared("mallard_cht_strip_8.msh", strip(8));
    const std::string fine = write_temp_shared("mallard_cht_strip_16.msh", strip(16));
    const double Q = run_case(composite_wall(coarse, "t_stop = 2.0\ncfl = 0.8\n")).interface_heat;
    const double Q_dt = run_case(composite_wall(coarse, "t_stop = 2.0\ncfl = 0.2\n")).interface_heat;
    const double Q_dx = run_case(composite_wall(fine, "t_stop = 2.0\ncfl = 0.8\n")).interface_heat;
    std::cout << "interface heat " << Q << ", lag " << Q - Q_dt << ", spatial " << Q - Q_dx << std::endl;
    EXPECT_GT(Q, 0.01);
    EXPECT_LT(std::abs(Q - Q_dt), 0.5 * std::abs(Q - Q_dx));
}

// In a closed box the energy the gas loses is the heat the solid gains: the
// heat flows carry the face fluxes the gas's update used, stage by stage, and
// backward Euler adds them to the solid exactly. Fails if the heat flows
// miss the stage weights, have the wrong sign, or reach the wrong faces.
TEST(ConjugateTest, EnergyLeavesTheGasIntoTheSolidExactly) {
    const std::string mesh = write_temp_shared("mallard_cht_strip_8.msh", strip(8));
    std::string input = composite_wall(mesh, "n_steps = 200\ncfl = 0.8\n",
                                       "[solid]\ntime_order = 1\ntolerance = 1e-14\nmax_iterations = 500\n");
    const auto replace = [&](const std::string & from, const std::string & to) {
        const size_t at = input.find(from);
        ASSERT_NE(at, std::string::npos) << from;
        input.replace(at, from.size(), to);
    };
    replace("type = \"wall_isothermal\"\nT = 1.5\n", "type = \"wall_adiabatic\"\n");
    replace("type = \"fixed_temperature\"\ntemperature = 1\n", "type = \"adiabatic\"\n");
    replace("p = 1.0\n", "p = 1.5\n");
    Solver solver;
    ASSERT_EQ(solver.init(parse_toml(input)), 0);
    const auto energy = [&]() {
        solver.copy_device_to_host();
        const Mesh & m = *solver.get_mesh();
        double E = 0.0;
        for (uint32_t c = 0; c < m.n_owned(); c++) E += double(solver.h_conservatives(c, N_DIM + 1)) * double(m.h_cell_volume(c));
        if (solver.is_distributed()) E = comm::allreduce(E, comm::Op::SUM);
        return std::array<double, 2>{E, solver.get_conjugate()->solid().heat_content()};
    };
    const auto before = energy();
    solver.run();
    const auto after = energy();
    const double gas = after[0] - before[0], solid = after[1] - before[1];
    EXPECT_GT(solid, 0.01);
    const double tolerance = std::max(1e-12, 100.0 * double(std::numeric_limits<rtype>::epsilon())) * solid;
    EXPECT_NEAR(gas + solid, 0.0, tolerance);
    EXPECT_NEAR(solver.get_conjugate()->interface_heat(), solid, tolerance);
}

// With a source in the solid the closed box gains the source's heat, and a
// heat capacity scaled by s stores s times the heat per degree: gas + s solid
// = q V t to roundoff. Fails if heat_source or heat_capacity_scale is not
// read, or the source is added to the wrong cells.
TEST(ConjugateTest, SourceHeatsTheClosedBoxWithTheScaledHeatCapacity) {
    const std::string mesh = write_temp_shared("mallard_cht_strip_8.msh", strip(8));
    std::string input = composite_wall(mesh, "n_steps = 100\ncfl = 0.8\n",
                                       "[solid]\ntime_order = 1\ntolerance = 1e-14\nmax_iterations = 500\n"
                                       "heat_capacity_scale = 2\n");
    replace_once(input, "type = \"wall_isothermal\"\nT = 1.5\n", "type = \"wall_adiabatic\"\n");
    replace_once(input, "type = \"fixed_temperature\"\ntemperature = 1\n", "type = \"adiabatic\"\n");
    replace_once(input, "initial_temperature = 1.0\n", "initial_temperature = 1.0\nheat_source = 0.4\n");
    Solver solver;
    ASSERT_EQ(solver.init(parse_toml(input)), 0);
    const auto energy = [&]() {
        solver.copy_device_to_host();
        const Mesh & m = *solver.get_mesh();
        double E = 0.0;
        for (uint32_t c = 0; c < m.n_owned(); c++) E += double(solver.h_conservatives(c, N_DIM + 1)) * double(m.h_cell_volume(c));
        if (solver.is_distributed()) E = comm::allreduce(E, comm::Op::SUM);
        return std::array<double, 2>{E, solver.get_conjugate()->solid().heat_content()};
    };
    const auto before = energy();
    solver.run();
    const auto after = energy();
    const Mesh & s_mesh = solver.get_conjugate()->solid().get_mesh();
    double V = 0.0;
    for (uint32_t c = 0; c < s_mesh.n_owned(); c++) V += double(s_mesh.h_cell_volume(c));
    if (solver.is_distributed()) V = comm::allreduce(V, comm::Op::SUM);
    const double source = 0.4 * V * double(solver.get_time());
    const double gas = after[0] - before[0], solid = after[1] - before[1];
    EXPECT_GT(source, 0.01);
    // Single precision: the totals' roundoff over 100 steps, 5e-5 of the source
    EXPECT_NEAR(gas + 2.0 * solid, source, std::max(1e-12, 1000.0 * double(std::numeric_limits<rtype>::epsilon())) * source);
}

// Every snapshot of the whole mesh has a companion file of the solids'
// temperature, <prefix>_solid. Fails if the solids are not written.
TEST(ConjugateTest, SnapshotsWriteTheSolidsTemperature) {
    const std::string mesh = write_temp_shared("mallard_cht_strip_8.msh", strip(8));
    const std::string dir = (scratch_dir() / "mallard_cht_snapshots").string();
    if (comm::is_root()) std::filesystem::remove_all(dir);
    if (comm::size() > 1) comm::barrier();
    Solver solver;
    ASSERT_EQ(solver.init(parse_toml(composite_wall(mesh, "n_steps = 10\ncfl = 0.8\n",
                                                     "[[write_data]]\nprefix = \"" + dir +
                                                         "/flow\"\nformat = \"vtu\"\ninterval = 10\nfields = [\"T\"]\n"))),
              0);
    solver.run();
    uint64_t n = solver.get_conjugate()->solid().get_mesh().n_owned();
    if (solver.is_distributed()) n = comm::allreduce(n, comm::Op::SUM);
    // The step's file, or on several ranks its pieces
    uint64_t cells = 0;
    std::string text;
    for (const auto & entry : std::filesystem::directory_iterator(dir)) {
        const std::string name = entry.path().filename().string();
        if (!name.starts_with("flow_solid_000010") || !name.ends_with(".vtu")) continue;
        std::ifstream f(entry.path());
        text.assign(std::istreambuf_iterator<char>(f), {});
        const size_t at = text.find("NumberOfCells=\"");
        ASSERT_NE(at, std::string::npos) << name;
        cells += std::stoull(text.substr(at + 15));
    }
    ASSERT_FALSE(text.empty()) << "no flow_solid snapshot of step 10 in " << dir;
    EXPECT_EQ(cells, n);
    EXPECT_NE(text.find("Name=\"T\""), std::string::npos);
}

// Restart files keep the solids' temperatures and their last two steps for
// BDF2: a run restarted halfway is the uninterrupted run bit for bit. Fails
// if the solids restart from their initial temperature or with backward
// Euler's first step.
TEST(ConjugateTest, RestartedRunIsTheUninterruptedRun) {
    const std::string mesh = write_temp_shared("mallard_cht_strip_8.msh", strip(8));
    const std::string dir = (scratch_dir() / "mallard_cht_restart").string();
    const auto input = [&](const std::string & sub, const uint32_t n_steps, const bool restart) {
        std::string s = composite_wall(mesh, "n_steps = " + std::to_string(n_steps) + "\ncfl = 0.8\n",
                                       "[[write_data]]\nprefix = \"" + dir + "/" + sub +
                                           "/restart\"\nformat = \"restart\"\ninterval = 20\n");
        // A temperature-dependent conductivity and a source, whose state is the temperature
        replace_once(s, "conductivity = 0.5\n", "conductivity_table = [[1.0, 0.4], [1.5, 0.6]]\n");
        replace_once(s, "initial_temperature = 1.0\n", "initial_temperature = 1.0\nheat_source = 0.05\n");
        if (restart) {
            const std::string init = "type = \"analytical\"\nrho = 1.0\nu = [0.0, 0.0]\np = 1.0\n";
            s.replace(s.find(init), init.size(),
                      "type = \"restart\"\nfile = \"" + dir + "/" + sub + "/restart_000020.restart\"\n");
        }
        return s;
    };
    const Temperatures straight = run_case(input("a", 40, false));
    run_case(input("b", 20, false));
    const Temperatures restarted = run_case(input("b", 40, true));
    EXPECT_EQ(restarted.gas, straight.gas);
    EXPECT_EQ(restarted.solid, straight.solid);
    EXPECT_EQ(restarted.interface_heat, straight.interface_heat);
}

// A remap of a run with solids reads the flow's part of the source mesh, as
// the run wrote it: onto the same mesh it gives the restart's gas state to
// roundoff. Fails if the source mesh keeps the solids' cells (its cells then
// outnumber the file's).
TEST(ConjugateTest, RemapReadsTheFlowsPartOfTheSourceMesh) {
    const std::string mesh = write_temp_shared("mallard_cht_strip_8.msh", strip(8));
    const std::string dir = (scratch_dir() / "mallard_cht_remap").string();
    run_case(composite_wall(mesh, "n_steps = 20\ncfl = 0.8\n",
                            "[[write_data]]\nprefix = \"" + dir + "/restart\"\nformat = \"restart\"\ninterval = 20\n"));
    const std::string file = dir + "/restart_000020.restart";
    const auto gas_state = [&](const std::string & init) {
        std::string input = composite_wall(mesh, "n_steps = 1\ncfl = 0.8\n");
        const std::string analytical = "type = \"analytical\"\nrho = 1.0\nu = [0.0, 0.0]\np = 1.0\n";
        input.replace(input.find(analytical), analytical.size(), init);
        Solver solver;
        EXPECT_EQ(solver.init(parse_toml(input)), 0);
        solver.copy_device_to_host();
        std::map<uint64_t, std::vector<double>> state;
        const Mesh & m = *solver.get_mesh();
        for (uint32_t c = 0; c < m.n_owned(); c++) {
            for (size_t i = 0; i < solver.h_conservatives.extent(1); i++) {
                state[m.h_global_cell(c)].push_back(double(solver.h_conservatives(c, i)));
            }
        }
        return state;
    };
    const auto restarted = gas_state("type = \"restart\"\nfile = \"" + file + "\"\n");
    const auto remapped = gas_state("type = \"remap\"\nfile = \"" + file + "\"\n[initialize.mesh]\ntype = \"file\"\n"
                                    "filename = \"" + mesh + "\"\n");
    ASSERT_EQ(remapped.size(), restarted.size());
    const double tolerance = std::max(1e-12, 100.0 * double(std::numeric_limits<rtype>::epsilon()));
    for (const auto & [cell, values] : restarted) {
        for (size_t i = 0; i < values.size(); i++) {
            EXPECT_NEAR(remapped.at(cell)[i], values[i], tolerance * (1.0 + std::abs(values[i])));
        }
    }
}

// The solids are partitioned on their own and their interface values cross
// between the partitions through the host: every rank count gives the serial
// run bit for bit. Fails if a heat flow or a solid value goes to the wrong
// rank or face, or a rank's solid step differs from the serial one.
TEST(ConjugateTest, DistributedRunIsTheSerialRun) {
    const std::string mesh = write_temp_shared("mallard_cht_strip_16.msh", strip(16));
    expect_matches_serial(composite_wall(mesh, "n_steps = 40\ncfl = 0.8\n"));
}

/** @brief The area of every rank's owned cells of the flow and of the solids, after the setup. */
std::array<double, 2> annulus_areas(const std::string & input) {
    Solver solver;
    EXPECT_EQ(solver.init(parse_toml(input)), 0);
    const auto area = [&](const Mesh & m) {
        double A = 0.0;
        for (uint32_t c = 0; c < m.n_owned(); c++) A += double(m.h_cell_volume(c));
        return solver.is_distributed() ? comm::allreduce(A, comm::Op::SUM) : A;
    };
    return {area(*solver.get_mesh()), area(solver.get_conjugate()->solid().get_mesh())};
}

// The circle between gas and ring is curved on both sides, from the mesh
// file's interface zone or [[mesh.curved]]: the gas and the ring are the
// exact annuli, whose areas the cells' curved rules give to roundoff, so the
// two meshes tile the domain with neither gap nor overlap. Straight solid
// faces (curved geometry applied to the flow alone) leave the ring the
// polygon's area, 2.9e-3 short on 48 cells around.
TEST(ConjugateTest, CurvedInterfaceIsCurvedOnBothSides) {
    const std::string linear = write_temp_shared("mallard_cht_annulus_48_1.msh", annulus(48, 2, 1));
    const std::string run = "n_steps = 1\ncfl = 0.8\n";
    const double gas = M_PI * (R_MID * R_MID - R_IN * R_IN), ring = M_PI * (R_OUT * R_OUT - R_MID * R_MID);
    const auto projected = annulus_areas(annulus_case(linear, run, ANNULUS_CIRCLES));
    const double roundoff = std::max(1e-12, 100.0 * double(std::numeric_limits<rtype>::epsilon()));
    EXPECT_NEAR(projected[0], gas, roundoff * gas);
    EXPECT_NEAR(projected[1], ring, roundoff * ring);
    // Cubic lines through the circle: the areas within the cubic's own error, 1e-7 here
    const std::string cubic = write_temp_shared("mallard_cht_annulus_48_3.msh", annulus(48, 2, 3));
    const auto from_file = annulus_areas(annulus_case(cubic, run));
    EXPECT_NEAR(from_file[0], gas, 1e-6 * gas);
    EXPECT_NEAR(from_file[1], ring, 1e-6 * ring);
    const auto straight = annulus_areas(annulus_case(linear, run));
    EXPECT_GT(ring - straight[1], 1e-3 * ring);
}

// Gas and ring conduct in series to the exact ln r profiles, with the
// interface curved on both sides by quadratic lines of the mesh file: the
// largest error, 0.75% of the drop on 24 cells around, falls at second order
// as the mesh is halved (1.91). Fails if the curved interface's faces lose
// their pairing or their heat flows, or its cells' geometry disagrees between
// the sides at first order.
TEST(ConjugateTest, CurvedInterfaceConvergesAtSecondOrder) {
    std::vector<double> errors;
    for (const uint32_t n : {1u, 2u}) {
        const std::string mesh = write_temp_shared("mallard_cht_annulus_" + std::to_string(24 * n) + "_2.msh",
                                                   annulus(24 * n, 3 * n, 2));
        errors.push_back(run_case(annulus_case(mesh, "t_stop = 30.0\ncfl = 0.8\n", "[solid]\nheat_capacity_scale = 0.1\n"),
                                  annulus_T).error);
    }
    std::cout << "annulus errors " << errors[0] << ", " << errors[1] << ", order " << std::log2(errors[0] / errors[1])
              << std::endl;
    EXPECT_LT(errors[0], 0.03 * (T_LEFT - T_RIGHT));
    EXPECT_GT(std::log2(errors[0] / errors[1]), 1.8);
}

// The curved geometry of the solids does not depend on their partition:
// every rank count gives the serial run bit for bit, with the interface
// curved from the mesh file and the ring's outer circle by [[mesh.curved]].
TEST(ConjugateTest, DistributedCurvedRunIsTheSerialRun) {
    const std::string mesh = write_temp_shared("mallard_cht_annulus_24_2.msh", annulus(24, 3, 2));
    expect_matches_serial(annulus_case(mesh, "n_steps = 40\ncfl = 0.8\n",
                                       "[[mesh.curved]]\nzone = \"outer\"\ntype = \"circle\"\ncenter = [0.0, 0.0]\n"
                                       "radius = 1.5\n"));
}

// A check's estimates for other rank counts partition the flow's cells alone,
// as the run does, also where the file names the interface's zone (curved
// interfaces). Fails if they partition the whole file's mesh, solids included.
TEST(ConjugateTest, CheckPartitionsTheFlowAlone) {
    if (comm::size() > 1) GTEST_SKIP() << "serial estimate";
    const std::string run = "n_steps = 1\ncfl = 0.8\n";
    const std::string strip_mesh = write_temp_shared("mallard_cht_strip_16.msh", strip(16));
    const std::string annulus_mesh = write_temp_shared("mallard_cht_annulus_24_2.msh", annulus(24, 3, 2));
    for (const std::string & input : {composite_wall(strip_mesh, run), annulus_case(annulus_mesh, run)}) {
        CheckOptions options;
        options.ranks = 2;
        Solver solver;
        const CheckReport r = solver.check(parse_toml(input), options);
        ASSERT_TRUE(r.setup_done) << (r.diagnostics.empty() ? "" : r.diagnostics.front().message);
        EXPECT_EQ(r.target_owned, r.n_cells / 2);
    }
}

// The input's mistakes are errors that name the key. Fails if one of them
// runs instead.
TEST(ConjugateTest, InputMistakesAreReported) {
    const std::string mesh = write_temp_shared("mallard_cht_strip_8.msh", strip(8));
    const std::string run = "n_steps = 1\ncfl = 0.8\n";
    const auto fails = [&](const std::string & input, const std::string & key) {
        Solver solver;
        try {
            solver.init(parse_toml(input));
        } catch (const InputError & e) {
            EXPECT_NE(std::string(e.what()).find(key), std::string::npos) << e.what();
            return;
        }
        ADD_FAILURE() << "no error for " << key;
    };
    const std::string good = composite_wall(mesh, run);
    auto without = [&](const std::string & text) {
        std::string out = good;
        const size_t at = out.find(text);
        EXPECT_NE(at, std::string::npos);
        return out.erase(at, text.size());
    };
    fails(without("[[solid_boundaries]]\nname = \"top\"\ntype = \"adiabatic\"\n"), "top");
    fails(composite_wall(mesh, run, "[[boundaries]]\nname = \"solid_interface\"\ntype = \"wall_adiabatic\"\n"),
          "solid_interface");
    std::string unknown = good;
    unknown.replace(unknown.find("zone = \"wall\""), 13, "zone = \"slab\"");
    fails(unknown, "solids");
    std::string material = good;
    material.replace(material.find("material = \"slab\""), 17, "material = \"iron\"");
    fails(material, "material");
    std::string table = good;
    replace_once(table, "conductivity = 0.5\n", "conductivity_table = [[1.5, 0.4], [1.0, 0.6]]\n");
    fails(table, "conductivity_table");
    // A zone of the mesh file named solid_interface holds faces that are not between the flow and the solids
    std::string named = strip(8);
    replace_once(named, "\"right\"", "\"solid_interface\"");
    const std::string misnamed = write_temp_shared("mallard_cht_misnamed.msh", named);
    std::string outer = composite_wall(misnamed, run);
    replace_once(outer, "[[solid_boundaries]]\nname = \"right\"\ntype = \"fixed_temperature\"\ntemperature = 1\n", "");
    fails(outer, "lies between the flow and no solid, or a solid and no flow");
}

// Data of the theory manual's figures (tools/docs/conjugate.py), one JSON line
// per value to $MALLARD_CHT_STUDY: the composite wall's temperature profiles
// on its way to steady state, and the interface heat at t = 2 under time step
// and mesh refinement.
TEST(ConjugateTest, DISABLED_Study) {
    const char * path = std::getenv("MALLARD_CHT_STUDY");
    if (!path) GTEST_SKIP() << "set MALLARD_CHT_STUDY to the file to write";
    std::ofstream out(path);
    out.precision(10);
    const std::string quads = write_temp_shared("mallard_cht_quads_16.msh", strip(16, false));
    for (const double t_stop : {0.1, 0.5, 2.0, 64.0}) {
        Solver solver;
        ASSERT_EQ(solver.init(parse_toml(composite_wall(quads, "t_stop = " + std::to_string(t_stop) + "\ncfl = 0.8\n"))), 0);
        solver.run();
        solver.copy_device_to_host();
        const Mesh & mesh = *solver.get_mesh();
        const double R = double(solver.get_physics().R), gamma = double(solver.get_physics().gamma);
        for (uint32_t c = 0; c < mesh.n_owned(); c++) {
            if (double(mesh.h_cell_coords(c, 1)) > 0.5) continue;
            const double rho = double(solver.h_conservatives(c, 0));
            double kinetic = 0.0;
            for (uint8_t i = 0; i < N_DIM; i++) kinetic += std::pow(double(solver.h_conservatives(c, 1 + i)), 2);
            const double T = (double(solver.h_conservatives(c, N_DIM + 1)) - 0.5 * kinetic / rho) / rho * (gamma - 1.0) / R;
            out << "{\"study\": \"profile\", \"t\": " << t_stop << ", \"side\": \"gas\", \"x\": "
                << double(mesh.h_cell_coords(c, 0)) << ", \"T\": " << T << "}\n";
        }
        const SolidConduction & solid = solver.get_conjugate()->solid();
        const auto T_s = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), solid.temperature);
        for (uint32_t c = 0; c < solid.get_mesh().n_owned(); c++) {
            if (double(solid.get_mesh().h_cell_coords(c, 1)) > 0.5) continue;
            out << "{\"study\": \"profile\", \"t\": " << t_stop << ", \"side\": \"solid\", \"x\": "
                << double(solid.get_mesh().h_cell_coords(c, 0)) << ", \"T\": " << double(T_s(c)) << "}\n";
        }
    }
    for (const uint32_t n : {8u, 16u, 32u, 64u, 128u}) {
        const std::string mesh = write_temp_shared("mallard_cht_strip_" + std::to_string(n) + ".msh", strip(n));
        out << "{\"study\": \"refinement\", \"cells\": " << n << ", \"cfl\": 0.8, \"Q\": "
            << run_case(composite_wall(mesh, "t_stop = 2.0\ncfl = 0.8\n")).interface_heat << "}\n";
    }
    const std::string coarse = write_temp_shared("mallard_cht_strip_8.msh", strip(8));
    for (const double cfl : {0.4, 0.2, 0.1, 0.05, 0.025}) {
        out << "{\"study\": \"refinement\", \"cells\": 8, \"cfl\": " << cfl << ", \"Q\": "
            << run_case(composite_wall(coarse, "t_stop = 2.0\ncfl = " + std::to_string(cfl) + "\n")).interface_heat << "}\n";
    }
}
