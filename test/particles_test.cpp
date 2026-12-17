/**
 * @file particles_test.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Tests of the tracer particles: exact pathlines, their order in space
 *        and time, walls and outlets, migration between ranks and restarts.
 * @version 0.1
 * @date 2026-11-15
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <fstream>
#include <limits>
#include <numbers>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "comm.h"
#include "mpi_compare.h"
#include "particles.h"
#include "scratch.h"
#include "solver.h"
#include "test_fixtures.h"
#include "verification.h"

namespace {

const std::string PHYSICS = "[physics]\ntype = \"euler\"\ngamma = 1.4\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\n";
const std::string TENO4 = "type = \"TENO\"\norder = 4\n";

std::string vec(const std::string & x, const std::string & y, const std::string & z) {
    return "[\"" + x + "\", \"" + y + (N_DIM == 3 ? "\", \"" + z : std::string()) + "\"]";
}

std::string numbers(double x, double y, double z) {
    std::ostringstream s;
    s.precision(17);
    s << "[" << x << ", " << y;
    if (N_DIM == 3) s << ", " << z;
    s << "]";
    return s.str();
}

/**
 * @brief A unit box of n cells per side (n / 2 along z, which is periodic and
 *        half as long), with the given velocity, sides joined periodically,
 *        boundaries, run table and [particles] keys.
 */
std::string box(uint32_t n, const std::string & u, const std::string & periodic, const std::string & boundaries,
                const std::string & run, const std::string & particles, const std::string & recon = TENO4,
                const std::string & integrator = "RK4") {
    std::ostringstream s;
    s << "[run]\n" << run << "[mesh]\ntype = \"cartesian\"\nNx = " << n << "\nNy = " << n << "\nLx = 1.0\nLy = 1.0\n";
    if (N_DIM == 3) s << "Nz = " << n / 2 << "\nLz = 0.5\n";
    s << periodic_sides(N_DIM == 3 ? periodic + "z" : periodic) << boundaries
      << "[initialize]\ntype = \"analytical\"\nrho = \"1.0\"\nu = " << u << "\np = \"1.0\"\n"
      << "[numerics]\nriemann_solver = \"HLLC\"\ntime_integrator = \"" << integrator << "\"\n"
      << "[numerics.face_reconstruction]\n" << recon << PHYSICS << "[output]\ncheck_interval = 1000000\n"
      << "[particles]\ntype = \"tracer\"\n" << particles;
    return s.str();
}

/** @brief A lattice of 4 particles per direction (one along z, at its middle) inside [lo, hi]. */
std::string lattice(double lo, double hi) {
    return "[particles.lattice]\nlo = " + numbers(lo, lo, 0.25) + "\nhi = " + numbers(hi, hi, 0.25) + "\nn = " +
           (N_DIM == 3 ? "[4, 4, 1]" : "[4, 4]") + "\n";
}

/** @brief The seeds of lattice(lo, hi), in id order. */
std::vector<std::array<double, N_DIM>> lattice_points(double lo, double hi) {
    std::vector<std::array<double, N_DIM>> points;
    for (int j = 0; j < 4; j++) {
        for (int i = 0; i < 4; i++) {
            std::array<double, N_DIM> x{};
            x[0] = lo + (hi - lo) * i / 3.0;
            x[1] = lo + (hi - lo) * j / 3.0;
            if constexpr (N_DIM == 3) x[2] = 0.25;
            points.push_back(x);
        }
    }
    return points;
}

double wrap(double x, double length) { return x - length * std::floor(x / length); }

/** @brief Every particle at its exact position, wrapped into the periodic box. */
void expect_pathlines(const Particles & particles, const std::vector<std::array<double, N_DIM>> & exact, double tol) {
    const std::vector<particles::Record> records = particles.gather();
    ASSERT_EQ(records.size(), exact.size());
    for (size_t k = 0; k < records.size(); k++) {
        ASSERT_EQ(records[k].id, k);
        for (size_t d = 0; d < N_DIM; d++) {
            EXPECT_NEAR(records[k].x[d], exact[k][d], tol) << "particle " << k << ", direction " << d;
        }
    }
}

} // namespace

TEST(ParticlesTest, UniformFlowCarriesTracersExactlyAcrossPeriodicSidesAndRanks) {
    // Each particle crosses a periodic side, and on several ranks a partition, at least once
    const double u[3] = {0.3, -0.2, 0.1};
    const double t = 0.6;
    const std::string input = box(12, vec("0.3", "-0.2", "0.1"), "xy", "", "n_steps = 60\ndt = 0.01\n",
                                  lattice(0.07, 0.93));
    std::vector<std::array<double, N_DIM>> exact = lattice_points(0.07, 0.93);
    for (auto & x : exact) {
        for (size_t d = 0; d < N_DIM; d++) x[d] = wrap(x[d] + u[d] * t, d == 2 ? 0.5 : 1.0);
    }
    auto check = [&](const Solver & s) {
        const Particles & p = *s.get_particles();
        EXPECT_EQ(p.count(), exact.size());
        EXPECT_EQ(p.removed(), (std::array<uint64_t, 3>{0, 0, 0}));
        expect_pathlines(p, exact, roundoff(1e-12));
    };
    if (comm::size() == 1) {
        expect_matches_serial_with_and_without_step_graphs(input, check);
    } else {
        // Particles migrate through the host: steps are not graphed
        expect_matches_serial(input, check);
    }
}

namespace {

/**
 * @brief A compact vortex at the middle of the periodic unit box, an exact
 *        steady solution of the Euler equations: the angular velocity
 *        omega(r) = OMEGA (1 - r^2 / R^2)^4 inside r = R and the flow at rest
 *        outside, with the pressure that balances it. Particles move on circles
 *        at omega of their radius. In 3D the box is VORTEX_NZ cells deep, at rest
 *        along z.
 */
constexpr double OMEGA = 4.0, R_VORTEX = 0.45;
constexpr uint32_t VORTEX_NZ = 6;

/** @brief Seeds at several radii, so the particles turn at different rates. */
std::vector<std::array<double, N_DIM>> vortex_seeds(uint32_t n) {
    std::vector<std::array<double, N_DIM>> seeds;
    for (int k = 0; k < 6; k++) {
        const double r = 0.03 + 0.04 * k, a = 0.3 + 0.7 * k;
        std::array<double, N_DIM> x{};
        x[0] = 0.5 + r * std::cos(a);
        x[1] = 0.5 + r * std::sin(a);
        if constexpr (N_DIM == 3) x[2] = 0.5 * VORTEX_NZ / n;
        seeds.push_back(x);
    }
    return seeds;
}

std::string vortex(uint32_t n, double dt, uint32_t n_steps, const std::string & recon, const std::string & integrator,
                   const std::string & init = "", const std::string & extra = "", bool with_particles = true) {
    std::ostringstream s;
    s.precision(17);
    const std::string f = "max(0, 1 - ((x - 0.5)^2 + (y - 0.5)^2) / " + std::to_string(R_VORTEX * R_VORTEX) + ")";
    s << "[run]\nn_steps = " << n_steps << "\ndt = " << dt << "\n"
      << "[mesh]\ntype = \"cartesian\"\nNx = " << n << "\nNy = " << n << "\nLx = 1.0\nLy = 1.0\n";
    if (N_DIM == 3) s << "Nz = " << VORTEX_NZ << "\nLz = " << double(VORTEX_NZ) / n << "\n";
    s << periodic_sides(N_DIM == 3 ? "xyz" : "xy") << "[initialize]\n";
    if (init.empty()) {
        s << "type = \"analytical\"\nrho = \"1.0\"\nu = "
          << vec("-" + std::to_string(OMEGA) + " * (y - 0.5) * " + f + "^4",
                 std::to_string(OMEGA) + " * (x - 0.5) * " + f + "^4", "0.0")
          << "\np = \"1.0 - " << OMEGA * OMEGA * R_VORTEX * R_VORTEX / 18.0 << " * " << f << "^9\"\n";
    } else {
        s << init;
    }
    s << "[numerics]\nriemann_solver = \"HLLC\"\ntime_integrator = \"" << integrator << "\"\n"
      << "[numerics.face_reconstruction]\n" << recon << PHYSICS << "[output]\ncheck_interval = 1000000\n" << extra;
    if (with_particles) {
        s << "[particles]\ntype = \"tracer\"\npoints = [";
        const auto seeds = vortex_seeds(n);
        for (size_t k = 0; k < seeds.size(); k++) {
            s << (k ? ", " : "") << numbers(seeds[k][0], seeds[k][1], N_DIM == 3 ? seeds[k][2] : 0.0);
        }
        s << "]\n";
    }
    return s.str();
}

/** @brief The largest distance of the particles of a vortex run from their exact positions at time t. */
double pathline_error(const Particles & particles, uint32_t n, double t) {
    const auto seeds = vortex_seeds(n);
    const std::vector<particles::Record> records = particles.gather();
    EXPECT_EQ(records.size(), seeds.size());
    double error = 0.0;
    for (const auto & r : records) {
        const double rx = seeds[r.id][0] - 0.5, ry = seeds[r.id][1] - 0.5;
        const double q = 1.0 - (rx * rx + ry * ry) / (R_VORTEX * R_VORTEX);
        const double angle = OMEGA * q * q * q * q * t;
        const double ex = 0.5 + std::cos(angle) * rx - std::sin(angle) * ry;
        const double ey = 0.5 + std::sin(angle) * rx + std::cos(angle) * ry;
        double e2 = (r.x[0] - ex) * (r.x[0] - ex) + (r.x[1] - ey) * (r.x[1] - ey);
        if constexpr (N_DIM == 3) e2 += (r.x[2] - seeds[r.id][2]) * (r.x[2] - seeds[r.id][2]);
        error = std::max(error, std::sqrt(e2));
    }
    return error;
}

/** @brief The input on generated meshes of another cell type than its quadrilaterals (hexahedra). */
std::string on_mesh(std::string input, const std::string & mesh_type) {
    const std::string cartesian = "type = \"cartesian\"\n";
    input.replace(input.find(cartesian), cartesian.size(), "type = \"" + mesh_type + "\"\n");
    return input;
}

double vortex_error(uint32_t n, double dt, double t, const std::string & recon, const std::string & integrator,
                    const std::string & mesh_type = "cartesian", const std::string & riemann = "HLLC") {
    std::string input = on_mesh(vortex(n, dt, static_cast<uint32_t>(std::lround(t / dt)), recon, integrator), mesh_type);
    const std::string hllc = "riemann_solver = \"HLLC\"";
    input.replace(input.find(hllc), hllc.size(), "riemann_solver = \"" + riemann + "\"");
    Solver solver;
    solver.set_distributed(false);
    solver.init(parse_toml(input));
    solver.run();
    return pathline_error(*solver.get_particles(), n, t);
}

void expect_same_particles(const Particles & a, const Particles & b) {
    const std::vector<particles::Record> ra = a.gather(), rb = b.gather();
    ASSERT_EQ(ra.size(), rb.size());
    for (size_t k = 0; k < ra.size(); k++) {
        EXPECT_EQ(ra[k].id, rb[k].id);
        for (size_t d = 0; d < N_DIM; d++) {
            EXPECT_EQ(ra[k].x[d], rb[k].x[d]) << "particle " << ra[k].id << ", direction " << d;
            EXPECT_EQ(ra[k].v[d], rb[k].v[d]) << "particle " << ra[k].id << ", direction " << d;
        }
        if (!std::isnan(ra[k].T) || !std::isnan(rb[k].T)) {
            EXPECT_EQ(ra[k].T, rb[k].T) << "particle " << ra[k].id;
        }
    }
    EXPECT_EQ(a.removed(), b.removed());
}

} // namespace

namespace {

/**
 * @brief The largest error of the particles of a uniform flow turned by the force rhou = K rho (-u_y, u_x)
 *        after one turn, in the given number of steps. The flow stays uniform, so every reconstruction is
 *        exact and the error is that of time stepping: the velocity turns at the rate K and the particles
 *        move on circles, x(t) = x0 + (u0_x sin Kt + u0_y (cos Kt - 1)) / K, y(t) = y0 + (u0_x (1 - cos Kt) +
 *        u0_y sin Kt) / K. A particle whose stages read the flow of another stage, such as that at the start
 *        of the step, loses the integrator's order.
 */
double turning_error(const std::string & integrator, uint32_t n_steps) {
    const double K = 2.0 * std::numbers::pi, t = 1.0, u0[2] = {0.3, -0.2};
    std::ostringstream run;
    run.precision(17);
    run << "n_steps = " << n_steps << "\ndt = " << t / n_steps << "\n";
    std::string input = box(12, vec("0.3", "-0.2", "0.0"), "xy", "", run.str(), lattice(0.1, 0.9), TENO4, integrator);
    input.insert(input.find("[numerics]"), "[source]\nrhou = " + vec("-2 * pi * rho * u_y", "2 * pi * rho * u_x", "0.0") + "\n");
    Solver solver;
    solver.set_distributed(false);
    solver.init(parse_toml(input));
    solver.run();
    std::vector<std::array<double, N_DIM>> exact = lattice_points(0.1, 0.9);
    const double c = std::cos(K * t), s = std::sin(K * t);
    for (auto & x : exact) {
        x[0] = wrap(x[0] + (u0[0] * s + u0[1] * (c - 1.0)) / K, 1.0);
        x[1] = wrap(x[1] + (u0[0] * (1.0 - c) + u0[1] * s) / K, 1.0);
    }
    const std::vector<particles::Record> records = solver.get_particles()->gather();
    EXPECT_EQ(records.size(), exact.size());
    double error = 0.0;
    for (const auto & r : records) {
        for (size_t d = 0; d < N_DIM; d++) error = std::max(error, std::abs(r.x[d] - exact[r.id][d]));
    }
    return error;
}

} // namespace

TEST(ParticlesTest, TrajectoriesAreBitwiseIndependentOfTheRankCount) {
    // The vortex carries particles across the partitions of 2 and 3 ranks
    const std::string input = vortex(24, 0.01, 40, TENO4, "RK4");
    if (comm::size() == 1) GTEST_SKIP() << "compares distributed runs with serial ones";
    Solver distributed;
    distributed.init(parse_toml(input));
    distributed.run();
    Solver serial;
    serial.set_distributed(false);
    serial.init(parse_toml(input));
    serial.run();
    expect_same_particles(*distributed.get_particles(), *serial.get_particles());
}

TEST(ParticlesTest, RestartedRunContinuesTheTrajectoriesExactly) {
    // On several ranks rank 0 restarts serially: the file restarts on any rank count. Quantities, integrated
    // and extrema, continue too
    const std::string dir = (scratch_dir() / "mallard_particles_restart").string();
    const std::string writer = "[[write_data]]\nprefix = \"" + dir + "/restart\"\nformat = \"restart\"\ninterval = 20\n";
    const std::string q = "[[particles.quantities]]\nname = \"I\"\nintegral = \"U_X * U_Y\"\n"
                          "[[particles.quantities]]\nname = \"TOP\"\nmax = \"y\"\n";
    Solver straight;
    straight.init(parse_toml(vortex(16, 0.01, 40, TENO4, "SSPRK3") + q));
    straight.run();
    const std::vector<particles::Record> expected = straight.get_particles()->gather();
    const std::array<uint64_t, 3> removed = straight.get_particles()->removed();
    Solver first;
    first.init(parse_toml(vortex(16, 0.01, 20, TENO4, "SSPRK3", "", writer) + q));
    first.run();
    comm::barrier();
    if (!comm::is_root()) return;
    Solver second;
    second.set_distributed(false);
    second.init(parse_toml(vortex(16, 0.01, 40, TENO4, "SSPRK3",
                                  "type = \"restart\"\nfile = \"" + dir + "/restart_000020.restart\"\n") + q));
    second.run();
    const std::vector<particles::Record> records = second.get_particles()->gather();
    ASSERT_EQ(records.size(), expected.size());
    for (size_t k = 0; k < records.size(); k++) {
        EXPECT_EQ(records[k].id, expected[k].id);
        for (size_t d = 0; d < N_DIM; d++) EXPECT_EQ(records[k].x[d], expected[k].x[d]) << "particle " << k;
        EXPECT_EQ(records[k].q, expected[k].q) << "particle " << k;
    }
    EXPECT_EQ(second.get_particles()->removed(), removed);
}

TEST(ParticlesTest, ARestartFileWithoutParticlesSeedsThem) {
    // Tracers added to a developed flow
    const std::string dir = (scratch_dir() / "mallard_particles_restart_seed").string();
    const std::string writer = "[[write_data]]\nprefix = \"" + dir + "/restart\"\nformat = \"restart\"\ninterval = 5\n";
    Solver flow;
    flow.init(parse_toml(vortex(16, 0.01, 5, TENO4, "SSPRK3", "", writer, false)));
    flow.run();
    Solver tracers;
    tracers.init(parse_toml(vortex(16, 0.01, 5, TENO4, "SSPRK3",
                                   "type = \"restart\"\nfile = \"" + dir + "/restart_000005.restart\"\n")));
    const std::vector<particles::Record> records = tracers.get_particles()->gather();
    const auto seeds = vortex_seeds(16);
    ASSERT_EQ(records.size(), seeds.size());
    for (size_t k = 0; k < records.size(); k++) {
        for (size_t d = 0; d < N_DIM; d++) EXPECT_EQ(records[k].x[d], static_cast<double>(static_cast<rtype>(seeds[k][d])));
    }
}

TEST(ParticlesTest, WallsReflectTracers) {
    // A particle that crossed a wall within a step is mirrored in the wall's plane. Unsorted, the slots are in seed order
    const std::string walls = "[[boundaries]]\nname = \"bottom\"\ntype = \"wall_adiabatic\"\n"
                              "[[boundaries]]\nname = \"top\"\ntype = \"symmetry\"\n";
    Solver solver;
    solver.set_distributed(false);
    solver.init(parse_toml(box(12, vec("0.0", "0.0", "0.0"), "x", walls, "n_steps = 1\ndt = 0.01\n",
                               "points = [" + numbers(0.5, 0.02, 0.25) + ", " + numbers(0.3, 0.97, 0.25) +
                                   "]\nsort_interval = 0\n")));
    Particles & p = *solver.get_particles();
    auto x = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), p.values());
    x(1) = static_cast<rtype>(-0.03);                 // 0.03 below the wall
    x(N_DIM + 1) = static_cast<rtype>(1.04);          // 0.04 above the symmetry plane
    Kokkos::deep_copy(p.values(), x);
    p.relocate();
    const std::vector<particles::Record> records = p.gather();
    ASSERT_EQ(records.size(), 2u);
    EXPECT_NEAR(records[0].x[0], 0.5, roundoff(1e-14));
    EXPECT_NEAR(records[0].x[1], 0.03, roundoff(1e-14));
    EXPECT_NEAR(records[1].x[0], 0.3, roundoff(1e-14));
    EXPECT_NEAR(records[1].x[1], 0.96, roundoff(1e-14));
    EXPECT_EQ(p.removed(), (std::array<uint64_t, 3>{0, 0, 0}));
}

TEST(ParticlesTest, TracersLeaveThroughOutlets) {
    // Supersonic uniform flow at u = 2: in t = 0.25 the particles move by 0.5
    const std::string boundaries = "[[boundaries]]\nname = \"left\"\ntype = \"inlet_state\"\nu = " +
                                   numbers(2.0, 0.0, 0.0) + "\np = 1.0\nT = 1.0\n"
                                   "[[boundaries]]\nname = \"right\"\ntype = \"outlet_extrapolation\"\n";
    Solver solver;
    solver.init(parse_toml(box(12, vec("2.0", "0.0", "0.0"), "y", boundaries, "n_steps = 25\ndt = 0.01\n",
                               lattice(0.1, 0.9))));
    solver.run();
    const Particles & p = *solver.get_particles();
    // Columns at x = 0.1 and 0.3667 stay, those at 0.6333 and 0.9 leave
    EXPECT_EQ(p.count(), 8u);
    EXPECT_EQ(p.removed(), (std::array<uint64_t, 3>{8, 0, 0}));
    for (const auto & r : p.gather()) {
        const double x0 = 0.1 + 0.8 * static_cast<double>(r.id % 4) / 3.0;
        EXPECT_NEAR(r.x[0], x0 + 0.5, roundoff(1e-12)) << "particle " << r.id;
    }
}

TEST(ParticlesTest, SeedsOutsideTheMeshAreErrors) {
    Solver solver;
    const std::string points = "points = [" + numbers(0.5, 0.5, 0.25) + ", " + numbers(1.5, 0.5, 0.25) + "]\n";
    try {
        solver.init(parse_toml(box(8, vec("0.0", "0.0", "0.0"), "xy", "", "n_steps = 1\ndt = 0.01\n", points)));
        FAIL() << "no error";
    } catch (const InputError & e) {
        EXPECT_NE(std::string(e.what()).find("seed point 1"), std::string::npos) << e.what();
    }
}

namespace {

/** @brief The quantity named name of each particle, by id. */
std::vector<double> quantity_of(const Particles & particles, const std::string & name) {
    const auto & names = particles.quantity_names();
    const auto at = std::find(names.begin(), names.end(), name);
    EXPECT_NE(at, names.end()) << name;
    const size_t k = static_cast<size_t>(at - names.begin());
    std::vector<double> out;
    for (const auto & r : particles.gather()) out.push_back(r.q.at(k));
    return out;
}

/** @brief The rows of a CSV file after its comment and header lines, as numbers. */
std::vector<std::vector<double>> csv_rows(const std::string & file) {
    std::ifstream in(file);
    std::vector<std::vector<double>> rows;
    std::string line;
    bool header = true;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        if (header) {
            header = false;
            continue;
        }
        std::vector<double> row;
        std::stringstream s(line);
        std::string cell;
        while (std::getline(s, cell, ',')) row.push_back(std::stod(cell));
        rows.push_back(row);
    }
    return rows;
}

/** @brief The largest error of integral = "x" after one turn of the turning flow of turning_error. */
double turning_integral_error(const std::string & integrator, uint32_t n_steps) {
    const double K = 2.0 * std::numbers::pi, t = 1.0, u0[2] = {0.3, -0.2};
    std::ostringstream run;
    run.precision(17);
    run << "n_steps = " << n_steps << "\ndt = " << t / n_steps << "\n";
    std::string input = box(12, vec("0.3", "-0.2", "0.0"), "xy", "", run.str(),
                            lattice(0.3, 0.7) + "[[particles.quantities]]\nname = \"X_INT\"\nintegral = \"x\"\n", TENO4,
                            integrator);
    input.insert(input.find("[numerics]"), "[source]\nrhou = " + vec("-2 * pi * rho * u_y", "2 * pi * rho * u_x", "0.0") + "\n");
    Solver solver;
    solver.set_distributed(false);
    solver.init(parse_toml(input));
    solver.run();
    const std::vector<double> X = quantity_of(*solver.get_particles(), "X_INT");
    const auto seeds = lattice_points(0.3, 0.7);
    // x(t) = x0 + (u0_x sin Kt + u0_y (cos Kt - 1)) / K, so int_0^t x = x0 t + (u0_x (1 - cos Kt) + u0_y (sin Kt - K t)) / K^2
    double error = 0.0;
    for (size_t k = 0; k < seeds.size(); k++) {
        const double exact = seeds[k][0] * t + (u0[0] * (1.0 - std::cos(K * t)) + u0[1] * (std::sin(K * t) - K * t)) / (K * K);
        error = std::max(error, std::abs(X[k] - exact));
    }
    return error;
}

/** @brief Uniform flow at U_UNIFORM along x through the periodic box, for n_steps of DT_UNIFORM. */
constexpr double U_UNIFORM = 0.3, DT_UNIFORM = 0.01;

std::string uniform(const std::string & particles, uint32_t n_steps, const std::string & extra = "") {
    return box(12, vec("0.3", "0.0", "0.0"), "xy", "", "n_steps = " + std::to_string(n_steps) + "\ndt = 0.01\n",
               particles) + extra;
}

} // namespace

TEST(ParticleQuantitiesTest, IntegralsConvergeAtTheIntegratorOrder) {
    SKIP_IN_SINGLE_PRECISION("RK4's error with 80 steps is near single-precision round-off");
    // The integrand reads each stage's position: integrals take the integrator's stage weights
    const double fe = std::log2(turning_integral_error("FE", 80) / turning_integral_error("FE", 160));
    const double ssprk3 = std::log2(turning_integral_error("SSPRK3", 40) / turning_integral_error("SSPRK3", 80));
    const double rk4 = std::log2(turning_integral_error("RK4", 40) / turning_integral_error("RK4", 80));
    EXPECT_GT(fe, 0.9);
    EXPECT_GT(ssprk3, 2.8);
    EXPECT_GT(rk4, 3.8);
}

TEST(ParticleQuantitiesTest, WindingCountsTheTurnsAboutTheVortexAxis) {
    // Each particle turns at omega(r) about the vortex's axis, t omega(r) / (2 pi) turns, up to the error of its
    // pathline; the winding is its own angle, unwrapped, to the integrator's error. integral = "1" is its age
    const uint32_t n = 32;
    const double dt = 0.005, t = 2.0;
    const std::string axis = N_DIM == 3 ? ", axis = [0.0, 0.0, 2.0]" : "";
    const std::string q = "[[particles.quantities]]\nname = \"TURNS\"\nwinding = {point = " + numbers(0.5, 0.5, 0.0) +
                          axis + "}\n[[particles.quantities]]\nname = \"AGE\"\nintegral = \"1\"\n";
    Solver solver;
    solver.set_distributed(false);
    solver.init(parse_toml(vortex(n, dt, static_cast<uint32_t>(std::lround(t / dt)), TENO4, "RK4") + q));
    solver.run();
    const Particles & p = *solver.get_particles();
    const std::vector<double> turns = quantity_of(p, "TURNS"), age = quantity_of(p, "AGE");
    const auto seeds = vortex_seeds(n);
    const std::vector<particles::Record> records = p.gather();
    ASSERT_EQ(turns.size(), seeds.size());
    for (size_t k = 0; k < seeds.size(); k++) {
        const double rx = seeds[k][0] - 0.5, ry = seeds[k][1] - 0.5;
        const double s = 1.0 - (rx * rx + ry * ry) / (R_VORTEX * R_VORTEX);
        const double exact = OMEGA * s * s * s * s * t / (2.0 * std::numbers::pi);
        EXPECT_NEAR(turns[k], exact, 3e-3 * exact) << "particle " << k;
        const double swept = (std::atan2(records[k].x[1] - 0.5, records[k].x[0] - 0.5) - std::atan2(ry, rx)) /
                             (2.0 * std::numbers::pi);
        EXPECT_NEAR(turns[k], swept + std::round(turns[k] - swept), roundoff(1e-8)) << "particle " << k;
        EXPECT_NEAR(age[k], t, roundoff(1e-12)) << "particle " << k;
    }
}

TEST(ParticleQuantitiesTest, ExtremaAndFirstTimesAreThoseOfTheStepStarts) {
    // Particles move exactly in uniform flow, so the values at the step starts are known: the extrema of
    // sin(2 pi x) over them, the first with x > 0.6, and the largest x among those with y > 0.5
    const std::string q = "[[particles.quantities]]\nname = \"TOP\"\nmax = \"sin(2 * pi * x)\"\n"
                          "[[particles.quantities]]\nname = \"BOTTOM\"\nmin = \"sin(2 * pi * x)\"\n"
                          "[[particles.quantities]]\nname = \"ARRIVAL\"\nfirst_time = \"x > 0.6\"\n"
                          "[[particles.quantities]]\nname = \"GATED\"\nmax = \"x\"\nwhile = \"y > 0.5\"\n";
    const uint32_t n_steps = 150;
    auto check = [&](const Solver & s) {
        const Particles & p = *s.get_particles();
        const std::vector<double> top = quantity_of(p, "TOP"), bottom = quantity_of(p, "BOTTOM");
        const std::vector<double> arrival = quantity_of(p, "ARRIVAL"), gated = quantity_of(p, "GATED");
        const auto seeds = lattice_points(0.07, 0.93);
        ASSERT_EQ(top.size(), seeds.size());
        for (size_t k = 0; k < seeds.size(); k++) {
            double hi = -1e300, lo = 1e300, first = std::numeric_limits<double>::quiet_NaN(), x_max = -1e300;
            for (uint32_t i = 0; i < n_steps; i++) {
                const double x = wrap(seeds[k][0] + U_UNIFORM * DT_UNIFORM * i, 1.0);
                hi = std::max(hi, std::sin(2.0 * std::numbers::pi * x));
                lo = std::min(lo, std::sin(2.0 * std::numbers::pi * x));
                if (std::isnan(first) && x > 0.6) first = DT_UNIFORM * i;
                x_max = std::max(x_max, x);
            }
            EXPECT_NEAR(top[k], hi, roundoff(1e-10)) << "particle " << k;
            EXPECT_NEAR(bottom[k], lo, roundoff(1e-10)) << "particle " << k;
            if (std::isnan(first)) {
                EXPECT_TRUE(std::isnan(arrival[k])) << "particle " << k << ": " << arrival[k];
            } else {
                EXPECT_NEAR(arrival[k], first, roundoff(1e-12)) << "particle " << k;
            }
            if (seeds[k][1] > 0.5) {
                EXPECT_NEAR(gated[k], x_max, roundoff(1e-10)) << "particle " << k;
            } else {
                EXPECT_EQ(gated[k], -std::numeric_limits<double>::infinity()) << "particle " << k;
            }
        }
    };
    const std::string input = uniform(lattice(0.07, 0.93) + q, n_steps);
    if (comm::size() == 1) {
        expect_matches_serial_with_and_without_step_graphs(input, check);
    } else {
        expect_matches_serial(input, check);
    }
}

TEST(ParticleQuantitiesTest, ResidenceTimeInARegionIsItsLengthOverTheSpeed) {
    // A particle crosses a slab 0.31 long at U = 0.3: 0.31 / 0.3 inside out of 2.5. A sharp in() is a step
    // function, integrated within a step (here 0.0033 off); a smooth edge makes the integrand smooth and the
    // residence time exact to the integrator's error
    const std::string slab = std::string("type = \"") + (N_DIM == 3 ? "box" : "rectangle") + "\"\ncenter = " + numbers(0.355, 0.5, 0.25) + "\nsize = " + numbers(0.31, 4.0, 4.0) + "\n";
    const std::string regions = "[regions.slab]\n" + slab + "[regions.soft]\n" + slab + "edge = 0.05\n";
    const std::string q = "[[particles.quantities]]\nname = \"SHARP\"\nintegral = \"in(slab)\"\n"
                          "[[particles.quantities]]\nname = \"SMOOTH\"\nintegral = \"in(soft)\"\n";
    // Entering at t = 0.4925 and leaving at 1.5258, within steps
    Solver solver;
    solver.set_distributed(false);
    solver.init(parse_toml(uniform("points = [" + numbers(0.05225, 0.5, 0.25) + "]\n" + q, 250, regions)));
    solver.run();
    const Particles & p = *solver.get_particles();
    const double sharp = quantity_of(p, "SHARP").at(0), smooth = quantity_of(p, "SMOOTH").at(0);
    const double exact = 0.31 / U_UNIFORM;
    EXPECT_NEAR(sharp, exact, DT_UNIFORM);
    EXPECT_NEAR(smooth, exact, 1e-4);
}

TEST(ParticleProbesTest, StatisticsOfTheParticlesInARegion) {
    // After 0.1 at U = 0.3 the lattice's columns are at x = 0.1, 0.3867, 0.6733, 0.96: the slab
    // 0.3 < x < 0.7 holds the middle two, 8 particles; every particle reads U_X = 0.3
    const std::string file = (rank_scratch_dir() / "mallard_particle_probe_slab.csv").string();
    const std::string all = (rank_scratch_dir() / "mallard_particle_probe_all.csv").string();
    const std::string probes = "[[particles.probes]]\nname = \"slab\"\nregion = \"slab\"\nfields = [\"x\", \"y\", "
                               "\"U_X\"]\ninterval = 5\nfile = \"" + file + "\"\n"
                               "[[particles.probes]]\nname = \"all\"\nfields = [\"x\"]\nfile = \"" + all + "\"\n";
    const std::string regions = std::string("[regions.slab]\ntype = \"") + (N_DIM == 3 ? "box" : "rectangle") +
                                "\"\ncenter = " + numbers(0.5, 0.5, 0.25) + "\nsize = " + numbers(0.4, 4.0, 4.0) + "\n";
    auto check = [&](const Solver &) {
        if (!comm::is_root()) return;
        const auto rows = csv_rows(file);
        ASSERT_EQ(rows.size(), 2u);
        const std::vector<double> & r = rows[1];
        ASSERT_EQ(r.size(), 3u + 12u);
        EXPECT_EQ(r[0], 10.0);
        EXPECT_NEAR(r[1], 0.1, roundoff(1e-15));
        EXPECT_EQ(r[2], 8.0);
        const double a = 0.07 + 0.86 / 3.0 + 0.03, b = 0.07 + 2.0 * 0.86 / 3.0 + 0.03;
        EXPECT_NEAR(r[3], 0.5 * (a + b), roundoff(1e-12));     // x mean
        EXPECT_NEAR(r[4], 0.5 * (b - a), roundoff(1e-7));      // x std
        EXPECT_NEAR(r[5], a, roundoff(1e-12));                 // x min
        EXPECT_NEAR(r[6], b, roundoff(1e-12));                 // x max
        EXPECT_NEAR(r[7], 0.5, roundoff(1e-12));               // y mean
        EXPECT_NEAR(r[9], 0.07, roundoff(1e-12));              // y min
        EXPECT_NEAR(r[10], 0.93, roundoff(1e-12));             // y max
        EXPECT_NEAR(r[11], U_UNIFORM, roundoff(1e-12));        // U_X mean
        EXPECT_NEAR(r[12], 0.0, roundoff(1e-6));               // U_X std
        const auto every = csv_rows(all);
        ASSERT_EQ(every.size(), 10u);
        EXPECT_EQ(every.back()[2], 16.0);
    };
    const std::string input = uniform(lattice(0.07, 0.93) + probes, 10, regions);
    if (comm::size() == 1) {
        expect_matches_serial_with_and_without_step_graphs(input, check);
    } else {
        expect_matches_serial(input, check);
    }
}

TEST(ParticleProbesTest, ConditionalStatisticsCountEachTracerOnce) {
    // Tracers in uniform flow, every one in the single bin of U_X: the weight is the tracers times the time, their
    // number per volume that over the box's volume; tracers have no diameter of their own
    const std::string entry = "[statistics]\nt_start = 0.0\n[[statistics.conditional]]\non = \"U_X\"\n"
                              "particles = true\nbins = 1\nrange = [0.0, 1.0]\nfile = \"" +
                              (rank_scratch_dir() / "tracer_conditional.csv").string() + "\"\n";
    Solver solver;
    solver.set_distributed(false);
    solver.init(parse_toml(uniform(lattice(0.07, 0.93), 4, entry)));
    solver.run();
    const Mesh & mesh = *solver.get_mesh();
    double volume = 0.0;
    for (uint32_t c = 0; c < mesh.n_owned(); c++) volume += double(mesh.h_cell_measure(c));
    const double n = double(solver.get_particles()->count());
    ASSERT_GT(n, 0.0);
    const auto r = solver.get_statistics().get_conditional()[0].result();
    EXPECT_EQ(r.samples, 4u);
    EXPECT_NEAR(r.total, n * 4.0 * DT_UNIFORM, roundoff(1e-13));
    EXPECT_EQ(r.outside, 0.0);
    ASSERT_EQ(r.density.size(), 1u);
    EXPECT_NEAR(r.density[0], n / volume, roundoff(1e-12) * n / volume);
    Solver refused;
    refused.set_distributed(false);
    try {
        refused.init(parse_toml(uniform(lattice(0.07, 0.93), 4, entry + "fields = [\"D_P\"]\n")));
        ADD_FAILURE() << "D_P of tracers";
    } catch (const InputError & e) {
        EXPECT_NE(std::string(e.what()).find("statistics.conditional[0].fields"), std::string::npos) << e.what();
        EXPECT_NE(std::string(e.what()).find("tracers"), std::string::npos) << e.what();
    }
}

TEST(ParticleQuantitiesTest, AQuantityGivesExactlyOneKind) {
    Solver solver;
    try {
        solver.init(parse_toml(uniform(lattice(0.07, 0.93) +
                                           "[[particles.quantities]]\nname = \"Q\"\nmax = \"x\"\nmin = \"x\"\n",
                                       1)));
        FAIL() << "no error";
    } catch (const InputError & e) {
        EXPECT_NE(std::string(e.what()).find("gives 2 kinds"), std::string::npos) << e.what();
    }
}

TEST(ParticleQuantitiesTest, ANameIsAnUppercaseFieldName) {
    const auto error_of = [](const std::string & quantity) {
        Solver solver;
        try {
            solver.init(parse_toml(uniform(lattice(0.07, 0.93) + "[[particles.quantities]]\n" + quantity, 1)));
        } catch (const InputError & e) {
            return std::string(e.what());
        }
        return std::string();
    };
    const std::string lowercase = error_of("name = \"speed_max\"\nmax = \"U_X\"\n");
    EXPECT_NE(lowercase.find("particles.quantities[0].name"), std::string::npos) << lowercase;
    EXPECT_NE(lowercase.find("line "), std::string::npos) << lowercase;
    EXPECT_NE(lowercase.find("\"SPEED_MAX\""), std::string::npos) << lowercase;
    EXPECT_NE(lowercase.find("mallard input upgrade"), std::string::npos) << lowercase;
    EXPECT_NE(error_of("name = \"Turns\"\nintegral = \"1\"\n").find("\"TURNS\""), std::string::npos);
    // The uppercase forms of the particle variables, x and t included, are taken
    for (const char * taken : {"X", "T", "T_P", "U_X"}) {
        const std::string e = error_of("name = \"" + std::string(taken) + "\"\nintegral = \"1\"\n");
        EXPECT_NE(e.find("is the particle variable"), std::string::npos) << taken << ": " << e;
    }
    EXPECT_EQ(error_of("name = \"SPEED_MAX\"\nmax = \"U_X\"\n"), "");
}

namespace {

constexpr double MU = 0.01;

/**
 * @brief The input with solid particles of the given density, diameter, drag and extra [particles] keys in
 *        place of its tracers, in a viscous gas (mu = MU); gravity in [particles] only, so the gas is unchanged.
 */
std::string solid(const std::string & input, double density, double diameter, const std::string & drag,
                  const std::string & keys) {
    std::string s = input;
    const std::string tracer = "type = \"tracer\"\n";
    std::ostringstream p;
    p.precision(17);
    p << "type = \"solid\"\ndensity = " << density << "\ndiameter = " << diameter << "\ndrag = \"" << drag << "\"\n"
      << keys;
    s.replace(s.find(tracer), tracer.size(), p.str());
    const std::string euler = "type = \"euler\"";
    s.replace(s.find(euler), euler.size(), "type = \"navier_stokes\"\nmu = 0.01");
    return s;
}

/** @brief The diameter of particles of density rho_p whose Stokes relaxation time in the gas of solid() (rho = 1) is tau. */
double diameter_for(double tau, double density) { return std::sqrt(18.0 * MU * tau / density); }

/**
 * @brief The largest errors of position and velocity at time t of particles of relaxation time tau (Stokes
 *        drag) in the turning flow of turning_error, which start at the gas velocity: with w = v_x + i v_y and the
 *        gas U e^{iKt}, w = A e^{iKt} + (U - A) e^{-t/tau} with A = U / (1 + iK tau), and the position moves
 *        by A (e^{iKt} - 1) / (iK) + (U - A) tau (1 - e^{-t/tau}).
 */
std::array<double, 2> inertial_turning_error(const std::string & integrator, uint32_t n_steps, double tau = 0.2,
                                             double t = 1.0) {
    using C = std::complex<double>;
    const double K = 2.0 * std::numbers::pi, density = 1000.0;
    std::ostringstream run;
    run.precision(17);
    run << "n_steps = " << n_steps << "\ndt = " << t / n_steps << "\n";
    std::string input = solid(box(12, vec("0.3", "-0.2", "0.0"), "xy", "", run.str(), lattice(0.3, 0.7), TENO4, integrator),
                              density, diameter_for(tau, density), "stokes", "");
    input.insert(input.find("[numerics]"), "[source]\nrhou = " + vec("-2 * pi * rho * u_y", "2 * pi * rho * u_x", "0.0") + "\n");
    Solver solver;
    solver.set_distributed(false);
    solver.init(parse_toml(input));
    solver.run();
    const C U(0.3, -0.2), I(0.0, 1.0);
    const C A = U / (1.0 + I * K * tau);
    const C w = A * std::exp(I * K * t) + (U - A) * std::exp(-t / tau);
    const C dz = A * (std::exp(I * K * t) - 1.0) / (I * K) + (U - A) * tau * (1.0 - std::exp(-t / tau));
    const auto seeds = lattice_points(0.3, 0.7);
    std::array<double, 2> error{0.0, 0.0};
    const std::vector<particles::Record> records = solver.get_particles()->gather();
    EXPECT_EQ(records.size(), seeds.size());
    for (const auto & r : records) {
        error[0] = std::max({error[0], std::abs(r.x[0] - wrap(seeds[r.id][0] + dz.real(), 1.0)),
                             std::abs(r.x[1] - wrap(seeds[r.id][1] + dz.imag(), 1.0))});
        error[1] = std::max({error[1], std::abs(r.v[0] - w.real()), std::abs(r.v[1] - w.imag())});
    }
    return error;
}

/** @brief Solid particles starting at rest in gas at rest, under gravity (0, -g) in [particles], for n_steps of dt. */
std::string settling(double tau, double g, const std::string & drag, uint32_t n_steps, double dt,
                     const std::string & integrator = "RK4", const std::string & keys = "") {
    std::ostringstream run;
    run.precision(17);
    run << "n_steps = " << n_steps << "\ndt = " << dt << "\n";
    const double density = 100.0;
    return solid(box(12, vec("0.0", "0.0", "0.0"), "xy", "", run.str(), lattice(0.1, 0.9), TENO4, integrator), density,
                 diameter_for(tau, density), drag, "gravity = " + numbers(0.0, -g, 0.0) + "\n" + keys);
}

/**
 * @brief Solid particles of relaxation time 0.05 in the vortex, which flings them out across the partitions,
 *        starting hotter than the gas, whose temperature they relax to in about a step, with the history force.
 */
std::string solid_vortex(uint32_t n_steps, const std::string & init = "", const std::string & extra = "") {
    return solid(vortex(16, 0.01, n_steps, TENO4, "SSPRK3", init, extra), 1000.0, diameter_for(0.05, 1000.0),
                 "schiller_naumann", "specific_heat = 1.0\ntemperature = 1.5\nforces = [\"basset_history\", \"inviscid_unsteady\"]\n");
}

} // namespace

TEST(SolidParticlesTest, StokesSettlingIsExact) {
    // v(t) = v_t (1 - e^{-t/tau}) with v_t = -tau g (1 - rho / rho_p), from rest in gas at rest
    const double tau = 0.1, g = 1.0, t = 0.5;
    const double v_t = -tau * g * (1.0 - 1.0 / 100.0);
    const double v = v_t * (1.0 - std::exp(-t / tau)), dy = v_t * (t - tau * (1.0 - std::exp(-t / tau)));
    auto check = [&](const Solver & s) {
        const auto seeds = lattice_points(0.1, 0.9);
        const std::vector<particles::Record> records = s.get_particles()->gather();
        ASSERT_EQ(records.size(), seeds.size());
        for (const auto & r : records) {
            EXPECT_NEAR(r.x[0], seeds[r.id][0], roundoff(1e-14));
            EXPECT_NEAR(r.x[1], wrap(seeds[r.id][1] + dy, 1.0), roundoff(1e-9));
            EXPECT_NEAR(r.v[0], 0.0, roundoff(1e-14));
            EXPECT_NEAR(r.v[1], v, roundoff(1e-8));
        }
    };
    const std::string input = settling(tau, g, "stokes", 100, 0.005);
    if (comm::size() == 1) {
        expect_matches_serial_with_and_without_step_graphs(input, check);
    } else {
        expect_matches_serial(input, check);
    }
}

TEST(SolidParticlesTest, SchillerNaumannTerminalVelocity) {
    // At Re of order 1 the drag is 1 + 0.15 Re^0.687 times Stokes drag: v_t = tau g' / f(Re(v_t))
    const double tau = 0.1, g = 10.0, density = 100.0;
    const double d = diameter_for(tau, density), g_eff = g * (1.0 - 1.0 / density);
    double v_t = tau * g_eff;
    for (int i = 0; i < 200; i++) v_t = tau * g_eff / (1.0 + 0.15 * std::pow(v_t * d / MU, 0.687));
    Solver solver;
    solver.set_distributed(false);
    solver.init(parse_toml(settling(tau, g, "schiller_naumann", 300, 0.01)));
    solver.run();
    const std::vector<particles::Record> records = solver.get_particles()->gather();
    ASSERT_EQ(records.size(), 16u);
    for (const auto & r : records) EXPECT_NEAR(r.v[1], -v_t, roundoff(1e-10) * v_t);
    EXPECT_LT(v_t, 0.9 * tau * g_eff);  // the correction is not negligible
}

TEST(SolidParticlesTest, TinyParticlesTrackTheGasAtAnyStep) {
    // tau = 1e-5 is a thousandth of the step, where explicit integration diverges. Integrated exponentially,
    // the particles move exactly as v(t) = v_t (1 - e^{-t/tau}) from rest
    // Their temperature, which relaxes in about 3e-6, is the gas's
    const double tau = 1e-5, g = 1000.0, t = 0.5;
    const double v_t = -tau * g * (1.0 - 1.0 / 100.0);
    Solver solver;
    solver.set_distributed(false);
    solver.init(parse_toml(settling(tau, g, "stokes", 50, t / 50, "RK4", "specific_heat = 1.0\ntemperature = 2.0\n")));
    solver.run();
    const auto seeds = lattice_points(0.1, 0.9);
    const std::vector<particles::Record> records = solver.get_particles()->gather();
    ASSERT_EQ(records.size(), seeds.size());
    for (const auto & r : records) {
        EXPECT_NEAR(r.x[1], seeds[r.id][1] + v_t * (t - tau * (1.0 - std::exp(-t / tau))), roundoff(1e-14));
        EXPECT_NEAR(r.v[1], v_t, roundoff(1e-12) * std::abs(v_t));
        EXPECT_NEAR(r.T, 1.0, roundoff(1e-14));
    }
}

TEST(SolidParticlesTest, WallsReboundWithTheRestitutionCoefficientsOrStick) {
    // In gas at rest Stokes drag slows both components by one factor, so v_y / v_x changes only at the
    // bounce, by -e_n / e_t
    const double e_n = 0.5, e_t = 0.8;
    const auto run = [&](const std::string & wall) {
    const std::string walls = "[[boundaries]]\nname = \"bottom\"\ntype = \"wall_adiabatic\"\n"
                                  "[[boundaries]]\nname = \"top\"\ntype = \"wall_adiabatic\"\n";
        const std::string keys = "velocity = " + numbers(0.3, -0.4, 0.0) + "\npoints = [" + numbers(0.5, 0.06, 0.25) +
                                 "]\n[[particles.walls]]\nzones = [\"bottom\"]\n" + wall;
        auto solver = std::make_unique<Solver>();
        solver->set_distributed(false);
        solver->init(parse_toml(solid(box(12, vec("0.0", "0.0", "0.0"), "x", walls, "n_steps = 50\ndt = 0.01\n", "",
                                          TENO4, "RK4"),
                                      1000.0, diameter_for(5.0, 1000.0), "stokes", keys)));
        solver->run();
        return solver;
    };
    std::ostringstream rebound;
    rebound << "restitution = " << e_n << "\ntangential_restitution = " << e_t << "\n";
    const auto bounced = run(rebound.str());
    const std::vector<particles::Record> records = bounced->get_particles()->gather();
    ASSERT_EQ(records.size(), 1u);
    EXPECT_GT(records[0].v[1], 0.0);
    EXPECT_GT(records[0].x[1], 0.0);
    EXPECT_NEAR(records[0].v[1] / records[0].v[0], (e_n / e_t) * (0.4 / 0.3), roundoff(1e-12));
    const auto stuck = run("interaction = \"stick\"\n");
    EXPECT_EQ(stuck->get_particles()->count(), 0u);
    EXPECT_EQ(stuck->get_particles()->removed(), (std::array<uint64_t, 3>{0, 0, 1}));
}

TEST(SolidParticlesTest, VelocitiesTurnAcrossRotationalPeriodicSides) {
    // In gas at rest a particle moves straight on, slowing by e^{-t/tau}; crossing the side of a quarter
    // annulus at 90 degrees it continues in the sector turned back by 90 degrees, its velocity turned too
    const double tau = 5.0, t = 0.5, s0 = 0.5, theta0 = 85.0 * std::numbers::pi / 180.0;
    std::ostringstream input;
    input.precision(17);
    input << "[run]\nn_steps = 50\ndt = 0.01\n"
          << "[mesh]\ntype = \"annulus\"\nNtheta = 12\nNr = 6\nNz = 3\nr_inner = 1.0\nr_outer = 2.0\nLz = 0.6\n"
          << "angle = 90.0\n[[periodic]]\nzones = [\"start\", \"end\"]\n"
          << (N_DIM == 3 ? "[[periodic]]\nzones = [\"back\", \"front\"]\n" : "")
          << "[initialize]\ntype = \"constant\"\nu = " << numbers(0.0, 0.0, 0.0) << "\np = 1.0\nT = 1.0\n"
          << "[[boundaries]]\nname = \"inner\"\ntype = \"wall_adiabatic\"\n"
          << "[[boundaries]]\nname = \"outer\"\ntype = \"wall_adiabatic\"\n"
          << "[numerics]\nriemann_solver = \"HLLC\"\ntime_integrator = \"RK4\"\n"
          << "[numerics.face_reconstruction]\ntype = \"MUSCL\"\n" << PHYSICS
          << "[output]\ncheck_interval = 1000000\n[particles]\ntype = \"tracer\"\n"
          << "points = [" << numbers(1.5 * std::cos(theta0), 1.5 * std::sin(theta0), 0.3) << "]\n"
          << "velocity = " << numbers(-s0 * std::sin(theta0), s0 * std::cos(theta0), 0.0) << "\n";
    Solver solver;
    solver.set_distributed(false);
    solver.init(parse_toml(solid(input.str(), 1000.0, diameter_for(tau, 1000.0), "stokes", "")));
    solver.run();
    const double L = s0 * tau * (1.0 - std::exp(-t / tau)), s = s0 * std::exp(-t / tau);
    const double x = 1.5 * std::cos(theta0) - L * std::sin(theta0), y = 1.5 * std::sin(theta0) + L * std::cos(theta0);
    ASSERT_GT(std::atan2(y, x), std::numbers::pi / 2.0);  // it crossed
    const std::vector<particles::Record> records = solver.get_particles()->gather();
    ASSERT_EQ(records.size(), 1u);
    // (x, y) turned by -90 degrees is (y, -x)
    EXPECT_NEAR(records[0].x[0], y, roundoff(1e-12));
    EXPECT_NEAR(records[0].x[1], -x, roundoff(1e-12));
    EXPECT_NEAR(records[0].v[0], s * std::cos(theta0), roundoff(1e-12));
    EXPECT_NEAR(records[0].v[1], s * std::sin(theta0), roundoff(1e-12));
}

TEST(SolidParticlesTest, TrajectoriesAreBitwiseIndependentOfTheRankCount) {
    if (comm::size() == 1) GTEST_SKIP() << "compares distributed runs with serial ones";
    const std::string input = solid_vortex(40);
    Solver distributed;
    distributed.init(parse_toml(input));
    distributed.run();
    Solver serial;
    serial.set_distributed(false);
    serial.init(parse_toml(input));
    serial.run();
    expect_same_particles(*distributed.get_particles(), *serial.get_particles());
}

TEST(SolidParticlesTest, RestartedRunContinuesTheVelocitiesExactly) {
    // A restart's particles keep their velocities, temperatures and histories instead of starting at the gas's
    const std::string dir = (scratch_dir() / "mallard_solid_particles_restart").string();
    const std::string writer = "[[write_data]]\nprefix = \"" + dir + "/restart\"\nformat = \"restart\"\ninterval = 20\n";
    Solver straight;
    straight.init(parse_toml(solid_vortex(40)));
    straight.run();
    // Collective: before the other ranks leave
    const std::vector<particles::Record> expected = straight.get_particles()->gather();
    const std::array<uint64_t, 3> removed = straight.get_particles()->removed();
    Solver first;
    first.init(parse_toml(solid_vortex(20, "", writer)));
    first.run();
    comm::barrier();
    if (!comm::is_root()) return;
    Solver second;
    second.set_distributed(false);
    second.init(parse_toml(solid_vortex(40, "type = \"restart\"\nfile = \"" + dir + "/restart_000020.restart\"\n")));
    second.run();
    const std::vector<particles::Record> records = second.get_particles()->gather();
    ASSERT_EQ(records.size(), expected.size());
    for (size_t k = 0; k < records.size(); k++) {
        EXPECT_EQ(records[k].id, expected[k].id);
        EXPECT_EQ(records[k].x, expected[k].x) << "particle " << k;
        EXPECT_EQ(records[k].v, expected[k].v) << "particle " << k;
        EXPECT_EQ(records[k].T, expected[k].T) << "particle " << k;
    }
    EXPECT_EQ(second.get_particles()->removed(), removed);
}

namespace {

/**
 * @brief Velocity and displacement at time t of a sphere in gas at rest under drag, an acceleration a_g and the
 *        Basset force, starting at v0 (the slip jumps there): with p1, p2 the real roots of
 *        p^2 + beta sqrt(pi) p + 1 / tau, beta = 9 sqrt(rho mu / pi) / (d m), the Laplace transform
 *        V = [v0 + a_g / s] / ((sqrt(s) - p1)(sqrt(s) - p2)) inverts with E(p) = e^{p^2 t} erfc(-p sqrt(t)).
 */
std::array<double, 2> basset_motion(double tau, double beta, double v0, double a_g, double t) {
    const double b = beta * std::sqrt(std::numbers::pi), disc = b * b - 4.0 / tau;
    EXPECT_GE(disc, 0.0);
    const double p1 = 0.5 * (-b + std::sqrt(disc)), p2 = 0.5 * (-b - std::sqrt(disc));
    const auto E = [&](double p) { return std::exp(p * p * t) * std::erfc(-p * std::sqrt(t)); };
    const auto F = [&](double p) { return (E(p) - 1.0) / p; };
    const auto G = [&](double p) { return ((F(p) - 2.0 * std::sqrt(t / std::numbers::pi)) / p - t) / p; };
    const double v = (v0 * (p1 * E(p1) - p2 * E(p2)) + a_g * (F(p1) - F(p2))) / (p1 - p2);
    const double x = (v0 * (F(p1) - F(p2)) + a_g * (G(p1) - G(p2))) / (p1 - p2);
    return {v, x};
}

/** @brief beta of basset_motion for particles of mass m per volume and diameter d in the gas of solid(). */
double basset_beta(double m, double d) { return 9.0 * std::sqrt(MU / std::numbers::pi) / (d * m); }

/** @brief One particle at (0.5, 0.5) in gas at rest, for t = 0.3 in n_steps, with the [particles] keys. */
std::string basset_box(double density, double diameter, uint32_t n_steps, const std::string & keys) {
    std::ostringstream run;
    run.precision(17);
    run << "n_steps = " << n_steps << "\ndt = " << 0.3 / n_steps << "\n";
    return solid(box(12, vec("0.0", "0.0", "0.0"), "xy", "", run.str(), "points = [" + numbers(0.5, 0.5, 0.25) + "]\n"),
                 density, diameter, "stokes", "forces = [\"basset_history\"]\n" + keys);
}

/** @brief The velocity and position of the one particle of a run. */
particles::Record only_particle(const std::string & input) {
    Solver solver;
    solver.set_distributed(false);
    solver.init(parse_toml(input));
    solver.run();
    const std::vector<particles::Record> records = solver.get_particles()->gather();
    EXPECT_EQ(records.size(), 1u);
    return records.empty() ? particles::Record{} : records[0];
}

} // namespace

TEST(ParticleForcesTest, BassetKernelExponentialsApproximateTheKernel) {
    // sum_k a_k e^{-lambda_k t} against 1 / sqrt(t), in units of t_ref, over the nine decades they cover
    particles::Solid solid;
    solid.enable_history();
    for (double e = -6.0; e <= 3.0; e += 0.01) {
        const double t = std::pow(10.0, e);
        double sum = 0.0;
        for (uint32_t k = 0; k < particles::BASSET_MODES; k++) {
            sum += static_cast<double>(solid.history_weight[k]) * std::exp(-static_cast<double>(solid.history_rate[k]) * t);
        }
        EXPECT_NEAR(sum * std::sqrt(t), 1.0, 7.5e-4) << "t = " << t;
    }
}

TEST(SolidParticlesTest, BassetForceOnAnImpulsivelyStartedSphere) {
    // A sphere as dense as the gas thrown at v0 through gas at rest: the history force of the slip's jump,
    // v0 / sqrt(t) at first, stops it in half the distance drag alone would, v0 tau (1 - e^{-t/tau})
    const double tau = 0.1, v0 = 0.4, t = 0.3, d = diameter_for(tau, 1.0), beta = basset_beta(1.0, d);
    const std::string keys = "velocity = " + numbers(v0, 0.0, 0.0) + "\ngravity = " + numbers(0.0, 0.0, 0.0) + "\n";
    const std::array<double, 2> exact = basset_motion(tau, beta, v0, 0.0, t);
    const auto error = [&](uint32_t n_steps) {
        const particles::Record r = only_particle(basset_box(1.0, d, n_steps, keys));
        EXPECT_NEAR(r.v[1], 0.0, roundoff(1e-14));
        return std::array<double, 2>{std::abs(r.v[0] - exact[0]), std::abs(r.x[0] - 0.5 - exact[1])};
    };
    const std::array<double, 2> coarse = error(75), fine = error(150);
    EXPECT_LT(fine[0], 5e-4 * v0);
    EXPECT_LT(fine[1], 2.5e-4 * v0);
    EXPECT_GT(std::abs(exact[1] - v0 * tau * (1.0 - std::exp(-t / tau))), 100.0 * fine[1]);
    // The scheme is of order 3/2 in the step, the order of the kernel's singularity
    EXPECT_GT(std::log2(coarse[0] / fine[0]), 1.4);
    EXPECT_GT(std::log2(coarse[1] / fine[1]), 1.4);
    if (comm::size() == 1) {
        expect_matches_serial_with_and_without_step_graphs(basset_box(1.0, d, 75, keys));
    } else {
        expect_matches_serial(basset_box(1.0, d, 75, keys));
    }
}

TEST(SolidParticlesTest, BassetForceOnASphereRisingFromRest) {
    // A sphere of half the gas's density with added mass, m = rho_p + rho / 2 = 1, released at the gas's
    // velocity: buoyancy lifts it at (rho - rho_p) g / m against drag and the history of its slip
    const double tau = 0.1, g = 1.0, t = 0.3, m = 1.0, d = diameter_for(tau, m);
    const double a_g = 0.5 * g / m;
    const std::string keys = "gravity = " + numbers(0.0, -g, 0.0) + "\nforces = [\"basset_history\", \"added_mass\"]\n";
    std::string input = basset_box(0.5, d, 150, keys);
    input.replace(input.find("forces = [\"basset_history\"]\n"), 28, "");
    const particles::Record r = only_particle(input);
    const std::array<double, 2> exact = basset_motion(tau, basset_beta(m, d), 0.0, a_g, t);
    EXPECT_NEAR(r.v[1], exact[0], 2e-3 * exact[0]);
    EXPECT_NEAR(r.x[1] - 0.5, exact[1], 2e-3 * exact[1]);
    EXPECT_GT(a_g * tau * (1.0 - std::exp(-t / tau)) - exact[0], 0.1 * exact[0]);
}

TEST(SolidParticlesTest, BassetHistoryTurnsAcrossRotationalPeriodicSides) {
    // As in VelocitiesTurnAcrossRotationalPeriodicSides, with the history force on a sphere as dense as the
    // gas: its history turns with it, so it slows along its turned direction as the impulsively started sphere
    const double tau = 5.0, t = 0.5, s0 = 0.5, theta0 = 85.0 * std::numbers::pi / 180.0, d = diameter_for(tau, 1.0);
    std::ostringstream input;
    input.precision(17);
    input << "[run]\nn_steps = 50\ndt = 0.01\n"
          << "[mesh]\ntype = \"annulus\"\nNtheta = 12\nNr = 6\nNz = 3\nr_inner = 1.0\nr_outer = 2.0\nLz = 0.6\n"
          << "angle = 90.0\n[[periodic]]\nzones = [\"start\", \"end\"]\n"
          << (N_DIM == 3 ? "[[periodic]]\nzones = [\"back\", \"front\"]\n" : "")
          << "[initialize]\ntype = \"constant\"\nu = " << numbers(0.0, 0.0, 0.0) << "\np = 1.0\nT = 1.0\n"
          << "[[boundaries]]\nname = \"inner\"\ntype = \"wall_adiabatic\"\n"
          << "[[boundaries]]\nname = \"outer\"\ntype = \"wall_adiabatic\"\n"
          << "[numerics]\nriemann_solver = \"HLLC\"\ntime_integrator = \"RK4\"\n"
          << "[numerics.face_reconstruction]\ntype = \"MUSCL\"\n" << PHYSICS
          << "[output]\ncheck_interval = 1000000\n[particles]\ntype = \"tracer\"\n"
          << "points = [" << numbers(1.5 * std::cos(theta0), 1.5 * std::sin(theta0), 0.3) << "]\n"
          << "velocity = " << numbers(-s0 * std::sin(theta0), s0 * std::cos(theta0), 0.0) << "\n";
    const particles::Record r = only_particle(solid(input.str(), 1.0, d, "stokes", "forces = [\"basset_history\"]\n"));
    const std::array<double, 2> exact = basset_motion(tau, basset_beta(1.0, d), s0, 0.0, t);
    const double L = exact[1], s = exact[0];
    const double x = 1.5 * std::cos(theta0) - L * std::sin(theta0), y = 1.5 * std::sin(theta0) + L * std::cos(theta0);
    ASSERT_GT(std::atan2(y, x), std::numbers::pi / 2.0);
    EXPECT_NEAR(r.x[0], y, 1e-3 * L);
    EXPECT_NEAR(r.x[1], -x, 1e-3 * L);
    EXPECT_NEAR(r.v[0], s * std::cos(theta0), 1e-3 * s);
    EXPECT_NEAR(r.v[1], s * std::sin(theta0), 1e-3 * s);
    EXPECT_GT(s0 * std::exp(-t / tau) - s, 0.05 * s);
}

namespace {

/** @brief Parmar et al.'s (2008) added-mass coefficient of a sphere at the Mach number M, below 0.6. */
double parmar_added_mass(double M) { return 0.5 * (1.0 + 1.8 * M * M + 7.6 * M * M * M * M); }

/** @brief A sphere of diameter d with the inviscid unsteady force, in gas of sound speed 1 at rho = 1. */
particles::Solid unsteady_sphere(double d) {
    particles::Solid solid;
    solid.gas.viscosity_model = ViscosityModel::CONSTANT;
    solid.gas.mu_ref = 0.01_r;
    solid.gas.R = 1.0_r;
    solid.gas.gamma = 1.4_r;
    solid.diameter = static_cast<rtype>(d);
    solid.density = 1000.0_r;
    solid.unsteady = true;
    return solid;
}

/** @brief The gas state of unsteady_sphere's gas (rho = 1, p = 1 / 1.4) at the velocity (u, 0, 0). */
std::array<rtype, N_CONSERVATIVE> unsteady_gas(double u) {
    std::array<rtype, N_CONSERVATIVE> W{};
    W[0] = 1.0_r;
    W[1] = static_cast<rtype>(u);
    W[N_DIM + 1] = static_cast<rtype>(1.0 / 1.4);
    return W;
}

} // namespace

TEST(ParticleForcesTest, InviscidUnsteadyKernelGivesParmarsAddedMassAtEachMachNumber) {
    // The kernel's integral a / (a^2 + b^2) is the added-mass coefficient: Longhorn's 1/2 at M = 0, and within
    // 2% of Parmar et al.'s fit up to M = 0.5, where it is about twice the incompressible value
    rtype a, b;
    particles::unsteady_kernel(0.0_r, a, b);
    EXPECT_EQ(a, 1.0_r);
    EXPECT_EQ(b, 1.0_r);
    for (double M = 0.0; M <= 0.5 + 1e-9; M += 0.05) {
        particles::unsteady_kernel(static_cast<rtype>(M), a, b);
        const double C_M = static_cast<double>(a / (a * a + b * b));
        EXPECT_NEAR(C_M, parmar_added_mass(M), 0.02 * parmar_added_mass(M)) << "M = " << M;
    }
    EXPECT_GT(static_cast<double>(a / (a * a + b * b)), 1.9 * 0.5);
    // Held at M = 0.6, the fit's end, above it
    rtype a6, b6;
    particles::unsteady_kernel(0.6_r, a6, b6);
    particles::unsteady_kernel(0.9_r, a, b);
    EXPECT_EQ(a, a6);
    EXPECT_EQ(b, b6);
}

TEST(ParticleForcesTest, InviscidUnsteadyForceOfAGasStepFollowsTheKernel) {
    // A step delta in the gas velocity past a fixed sphere, taken over one step: the force is the kernel's
    // exact response to that ramp at every stage, Re[lambda rho delta / dt int e^{-sigma (t - s)} ds] with
    // sigma = (a - i b) lambda of the slip Mach number, and its impulse C_M(M) rho delta, Mach dependent
    using C = std::complex<double>;
    const double d = 0.02, lambda = 2.0 / d, dt = 0.05 / lambda, delta = 1e-4;
    for (const double M0 : {0.0, 0.4}) {
        particles::Solid solid = unsteady_sphere(d);
        rtype h[particles::Solid::IU_SIZE] = {}, f[N_DIM], G[N_CONSERVATIVE * N_DIM] = {}, v[N_DIM] = {};
        const auto sigma = [&](double M) {
            rtype a, b;
            particles::unsteady_kernel(static_cast<rtype>(M), a, b);
            return C(static_cast<double>(a), -static_cast<double>(b)) * lambda;
        };
        const C s0 = sigma(M0), s1 = sigma(M0 + delta);
        const C z1 = lambda * delta / dt * (1.0 - std::exp(-s0 * dt)) / s0;  // at t = dt
        const double scale = lambda * delta;
        std::array<rtype, N_CONSERVATIVE> W = unsteady_gas(M0);
        solid.unsteady_force(W.data(), G, v, true, 0.0_r, h, f);
        W = unsteady_gas(M0 + delta);
        double impulse = 0.0;
        for (int k = 1; k <= 2000; k++) {
            const double t = k * dt;
            for (const double since : {0.0, 0.5 * dt}) {
                solid.unsteady_force(W.data(), G, v, since == 0.0, static_cast<rtype>(t + since), h, f);
                const double exact = (std::exp(-s1 * (t + since - dt)) * z1).real();
                EXPECT_NEAR(static_cast<double>(f[0]), exact, roundoff(1e-9) * scale) << "M = " << M0 << ", t = " << t + since;
                for (uint8_t i = 1; i < N_DIM; i++) EXPECT_EQ(f[i], 0.0_r);
                if (since > 0.0) impulse += static_cast<double>(f[0]) * dt;
            }
        }
        // The first step, the ramp, by its midpoint too
        impulse += dt * (lambda * delta / dt * (1.0 - std::exp(-s0 * 0.5 * dt)) / s0).real();
        rtype a, b;
        particles::unsteady_kernel(static_cast<rtype>(M0 + delta), a, b);
        EXPECT_NEAR(impulse / delta, static_cast<double>(a / (a * a + b * b)), 2e-3);
        EXPECT_NEAR(impulse / delta, parmar_added_mass(M0), 0.02 * parmar_added_mass(M0));
    }
}

TEST(ParticleForcesTest, InviscidUnsteadyForceTendsToTheAddedMassOfTheGasAcceleration) {
    // The incompressible limit, the kernel much shorter than the gas's changes and the slip much slower than
    // sound: rho Du/Dt / 2, the gas's acceleration along its own path. The sphere moves across a shear
    // du_x/dy = k at v_y, so the gas at it changes at A + v_y k, and the convective term
    // rho (w . grad) u = -rho v_y k takes the difference back off
    const double d = 1e-4, A = 0.03, k = 50.0, v_y = 0.002, dt = 1e-3;
    particles::Solid solid = unsteady_sphere(d);
    rtype h[particles::Solid::IU_SIZE] = {}, f[N_DIM], G[N_CONSERVATIVE * N_DIM] = {}, v[N_DIM] = {};
    v[1] = static_cast<rtype>(v_y);
    G[1 * N_DIM + 1] = static_cast<rtype>(k);
    for (int n = 0; n <= 20; n++) {
        const double t = n * dt;
        const std::array<rtype, N_CONSERVATIVE> W = unsteady_gas((A + v_y * k) * t);
        const rtype C_M = solid.unsteady_force(W.data(), G, v, true, static_cast<rtype>(t), h, f);
        if (n < 10) continue;
        EXPECT_NEAR(static_cast<double>(C_M), 0.5, 1e-3);
        EXPECT_NEAR(static_cast<double>(f[0]), static_cast<double>(C_M) * A, 1e-4 * A) << "t = " << t;
        EXPECT_NEAR(static_cast<double>(f[1]), 0.0, roundoff(1e-12));
    }
}

TEST(SolidParticlesTest, InviscidUnsteadyForceOnALightSphereIsTheAddedMassInTheIncompressibleLimit) {
    // A sphere a tenth as dense as the gas rises from rest under buoyancy, at a slip Mach number below 0.003
    // and with a kernel a twentieth of its relaxation time: it has the added mass rho / 2 of "added_mass", its
    // inertia rho_p + rho / 2 taken implicitly, which keeps the step stable although rho / rho_p = 10
    const double rho_p = 0.1, g = 1.0, tau = 0.2, t = 0.3, m = rho_p + 0.5, d = diameter_for(tau, m);
    const auto run = [&](const std::string & forces) {
        std::string input = basset_box(rho_p, d, 150, "gravity = " + numbers(0.0, -g, 0.0) + "\nforces = [" + forces + "]\n");
        input.replace(input.find("forces = [\"basset_history\"]\n"), 28, "");
        input.replace(input.find("p = \"1.0\""), 9, "p = \"100.0\"");
        return input;
    };
    const particles::Record r = only_particle(run("\"inviscid_unsteady\""));
    const double a_g = (1.0 - rho_p) * g / m, v = a_g * tau * (1.0 - std::exp(-t / tau));
    EXPECT_NEAR(r.v[1], v, 1e-3 * v);
    EXPECT_NEAR(r.v[1], only_particle(run("\"added_mass\"")).v[1], 1e-3 * v);
    EXPECT_GT(std::abs(only_particle(run("")).v[1] - v), 0.2 * v);
    if (comm::size() == 1) {
        expect_matches_serial_with_and_without_step_graphs(run("\"inviscid_unsteady\""));
    } else {
        expect_matches_serial(run("\"inviscid_unsteady\""));
    }
}

TEST(SolidParticlesTest, InviscidUnsteadyImpulseOfAShockOnASphere) {
    // A Mach 1.22 shock in air passes a heavy sphere. The impulse of the inviscid unsteady force, the
    // difference of runs with and without it, in Behrendt et al.'s (2022) units I = int C_D dt / (d / U_s)
    // = 4 U_s rho_p dv / (3 rho_2 u_2^2): 2.20 for their point-particle model, whose time history needs the
    // particle resolved by the mesh but whose impulse does not, and 2.13 for a sphere that resolves the shock
    // (Table III). It holds for a sphere twice a cell and one a tenth of a cell, whose kernel is 4 steps long
    // or a quarter step: the force's history is exact for the gas linear in time over a step
    const double gamma = 1.4, Ms = 1.22, x_s = 0.8, x_p = 1.0, rho_p = 1000.0;
    const double rho2 = (gamma + 1.0) * Ms * Ms / ((gamma - 1.0) * Ms * Ms + 2.0);
    const double u2 = 2.0 / (gamma + 1.0) * (Ms - 1.0 / Ms);
    const double p2 = (1.0 + 2.0 * gamma / (gamma + 1.0) * (Ms * Ms - 1.0)) / gamma;
    const auto run = [&](double d, bool unsteady) {
        std::ostringstream s;
        s.precision(17);
        s << "[run]\nn_steps = 400\ndt = 0.001\n[mesh]\ntype = \"cartesian\"\nNx = 400\nNy = 3\nLx = 2.0\nLy = 0.015\n"
          << (N_DIM == 3 ? "Nz = 3\nLz = 0.015\n" : "") << periodic_sides(N_DIM == 3 ? "xyz" : "xy")
          << "[initialize]\ntype = \"analytical\"\nrho = \"x < " << x_s << " ? " << rho2 << " : 1.0\"\n"
          << "u = " << vec("x < " + std::to_string(x_s) + " ? " + std::to_string(u2) + " : 0.0", "0.0", "0.0") << "\n"
          << "p = \"x < " << x_s << " ? " << p2 << " : " << 1.0 / gamma << "\"\n"
          << "[numerics]\nriemann_solver = \"HLLC\"\ntime_integrator = \"SSPRK3\"\n"
          << "[numerics.face_reconstruction]\ntype = \"MUSCL\"\n" << PHYSICS << "[output]\ncheck_interval = 1000000\n"
          << "[particles]\ntype = \"tracer\"\npoints = [" << numbers(x_p, 0.0075, 0.0075) << "]\n"
          << "velocity = " << numbers(0.0, 0.0, 0.0) << "\n";
        std::string input = solid(s.str(), rho_p, d, "stokes", unsteady ? "forces = [\"inviscid_unsteady\"]\n" : "");
        // Drag that relaxes the particle much more slowly than the run, which would take the difference back
        input.replace(input.find("mu = 0.01"), 9, "mu = 1e-6");
        return only_particle(input).v[0];
    };
    std::vector<double> impulses;
    for (const double d : {0.01, 0.0005}) {
        const double dv = run(d, true) - run(d, false);
        impulses.push_back(4.0 * Ms * rho_p * dv / (3.0 * rho2 * u2 * u2));
        EXPECT_GT(impulses.back(), 2.10) << "d = " << d;
        EXPECT_LT(impulses.back(), 2.30) << "d = " << d;
    }
    EXPECT_NEAR(impulses[0], impulses[1], 0.02 * impulses[0]);
}

TEST(SolidParticlesTest, SolidParticlesNeedAViscousGas) {
    Solver solver;
    std::string input = solid(uniform(lattice(0.07, 0.93), 1), 1000.0, 1e-3, "stokes", "");
    input.replace(input.find("type = \"navier_stokes\"\nmu = 0.01"), 32, "type = \"euler\"");
    try {
        solver.init(parse_toml(input));
        FAIL() << "no error";
    } catch (const InputError & e) {
        EXPECT_NE(std::string(e.what()).find("needs the gas viscosity"), std::string::npos) << e.what();
    }
}

// ------------------------------------------------------------------ verification studies
//
// The particles' section of the verification manual (docs/verification/): observed orders in time against
// exact trajectories, also of relaxations stiffer than the step, and in space under mesh refinement.

namespace {

double integrator_order(const std::string & integrator) {
    if (integrator == "FE") return 1.0;
    if (integrator == "SSPRK3" || integrator == "RDPK3Sp35") return 3.0;
    return 4.0;
}

/** @brief Steps of the coarsest of three levels of a study in time with this integrator (FE: twice as many). */
uint32_t coarse_steps(const std::string & integrator) { return integrator == "FE" ? 80u : 40u; }

} // namespace

class ParticleTimeOrder : public ::testing::TestWithParam<std::string> {};

TEST_P(ParticleTimeOrder, TracerPathlinesInATurningFlow) {
    // The gas velocity turns at the rate K everywhere, so every reconstruction is exact and the error is that
    // of the integrator: each stage reads the gas of its own time
    SKIP_IN_SINGLE_PRECISION("the errors of the finest level are near single-precision round-off");
    const std::string integrator = GetParam();
    const uint32_t n = coarse_steps(integrator);
    const double p = integrator_order(integrator);
    verification::expect_order({"particles", integrator, "", "max pathline error, tracers in a turning flow",
                                {double(n), 2.0 * n, 4.0 * n},
                                {turning_error(integrator, n), turning_error(integrator, 2 * n),
                                 turning_error(integrator, 4 * n)},
                                p, p - 0.15});
}

TEST_P(ParticleTimeOrder, DragRelaxationInATurningFlow) {
    // Solid particles of tau = 0.2 lag the turning gas: each stage reads the gas and the particle velocity
    // of its own stage
    SKIP_IN_SINGLE_PRECISION("the errors of the finest level are near single-precision round-off");
    const std::string integrator = GetParam();
    const uint32_t n = coarse_steps(integrator);
    const double p = integrator_order(integrator);
    std::array<std::array<double, 2>, 3> e;
    for (uint32_t k = 0; k < 3; k++) e[k] = inertial_turning_error(integrator, n << k);
    for (size_t j = 0; j < 2; j++) {
        verification::expect_order({"particles", integrator, "",
                                    std::string(j == 0 ? "max position" : "max velocity") +
                                        " error, drag relaxation, tau = 0.2",
                                    {double(n), 2.0 * n, 4.0 * n}, {e[0][j], e[1][j], e[2][j]}, p, p - 0.15});
    }
}

TEST_P(ParticleTimeOrder, DragRelaxationNearTheStiffLimit) {
    // tau = 0.02 with dt = tau/2, tau/4, tau/8: one halving from the switch to exponential integration at
    // dt = tau, and within a factor 4 to 6 of the explicit stability limit, the integrator keeps its order
    SKIP_IN_SINGLE_PRECISION("the errors of the finest level are near single-precision round-off");
    const std::string integrator = GetParam();
    const double p = integrator_order(integrator), tau = 0.02;
    std::array<double, 3> e;
    for (uint32_t k = 0; k < 3; k++) e[k] = inertial_turning_error(integrator, 100u << k, tau)[0];
    verification::expect_order({"particles", integrator, "", "max position error, drag relaxation near the stiff limit, dt/tau = 1/2 to 1/8",
                                {100, 200, 400}, {e[0], e[1], e[2]}, p, p - 0.3});
}

INSTANTIATE_TEST_SUITE_P(Particles, ParticleTimeOrder, ::testing::Values("FE", "SSPRK3", "RK4"));

// The rest of the verification manual's integrators: run by tools/docs/verification.py
INSTANTIATE_TEST_SUITE_P(DISABLED_Verification, ParticleTimeOrder, ::testing::Values("SSPRK54", "CK45", "RDPK3Sp35"));

TEST(ParticleOrder, StokesSettlingFromRest) {
    // From rest in gas at rest: v(t) = v_t (1 - e^{-t/tau}), y(t) = y0 + v_t (t - tau (1 - e^{-t/tau})) with
    // v_t = -tau g (1 - rho / rho_p), to t = 0.5
    SKIP_IN_SINGLE_PRECISION("the errors of the finest level are near single-precision round-off");
    const double tau = 0.1, g = 1.0, t = 0.5;
    const double v_t = -tau * g * (1.0 - 1.0 / 100.0);
    const double v = v_t * (1.0 - std::exp(-t / tau)), dy = v_t * (t - tau * (1.0 - std::exp(-t / tau)));
    const auto seeds = lattice_points(0.1, 0.9);
    std::array<double, 3> ex{}, ev{};
    for (uint32_t k = 0; k < 3; k++) {
        const uint32_t n = 10u << k;
        Solver solver;
        solver.set_distributed(false);
        solver.init(parse_toml(settling(tau, g, "stokes", n, t / n, "SSPRK3")));
        solver.run();
        for (const auto & r : solver.get_particles()->gather()) {
            ex[k] = std::max(ex[k], std::abs(r.x[1] - wrap(seeds[r.id][1] + dy, 1.0)));
            ev[k] = std::max(ev[k], std::abs(r.v[1] - v));
        }
    }
    verification::expect_order({"particles", "SSPRK3", "", "max position error, Stokes settling from rest",
                                {10, 20, 40}, {ex[0], ex[1], ex[2]}, 3.0, 2.85});
    verification::expect_order({"particles", "SSPRK3", "", "max velocity error, Stokes settling from rest",
                                {10, 20, 40}, {ev[0], ev[1], ev[2]}, 3.0, 2.85});
}

TEST(ParticleOrder, SchillerNaumannResponseToAStepInGasVelocity) {
    // Particles at rest in a uniform stream U at a slip Reynolds number of 20, where Schiller-Naumann drag is
    // 1 + 0.15 Re^0.687 = 2.2 times Stokes drag: dv/dt = (U - v) f(Re(U - v)) / tau_St, against the same
    // equation integrated by RK4 in 20000 steps
    SKIP_IN_SINGLE_PRECISION("the errors of the finest level are near single-precision round-off");
    const double U = 0.5, mu = 1e-4, density = 10.0, t = 0.5;
    const double d = 20.0 * mu / U, tau = density * d * d / (18.0 * mu);
    auto rate = [&](double v) {
        const double slip = U - v;
        return slip * (1.0 + 0.15 * std::pow(std::abs(slip) * d / mu, 0.687)) / tau;
    };
    double v_ref = 0.0, x_ref = 0.0;
    const uint32_t n_ref = 20000;
    const double h = t / n_ref;
    for (uint32_t i = 0; i < n_ref; i++) {
        const double k1 = rate(v_ref), k2 = rate(v_ref + 0.5 * h * k1), k3 = rate(v_ref + 0.5 * h * k2),
                     k4 = rate(v_ref + h * k3);
        x_ref += h * (v_ref + h * (k1 + k2 + k3) / 6.0);
        v_ref += h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0;
    }
    ASSERT_GT(v_ref, 0.9 * U);  // relaxed over several tau_St / f
    const auto seeds = lattice_points(0.1, 0.9);
    std::array<double, 3> ex{}, ev{};
    for (uint32_t k = 0; k < 3; k++) {
        const uint32_t n = 25u << k;
        std::ostringstream run, keys;
        run.precision(17);
        keys.precision(17);
        run << "n_steps = " << n << "\ndt = " << t / n << "\n";
        keys << "velocity = " << numbers(0.0, 0.0, 0.0) << "\n";
        std::string input = solid(box(12, vec("0.5", "0.0", "0.0"), "xy", "", run.str(), lattice(0.1, 0.9)), density,
                                  d, "schiller_naumann", keys.str());
        input.replace(input.find("mu = 0.01"), 9, "mu = 0.0001");
        Solver solver;
        solver.set_distributed(false);
        solver.init(parse_toml(input));
        solver.run();
        for (const auto & r : solver.get_particles()->gather()) {
            ex[k] = std::max(ex[k], std::abs(r.x[0] - wrap(seeds[r.id][0] + x_ref, 1.0)));
            ev[k] = std::max(ev[k], std::abs(r.v[0] - v_ref));
        }
    }
    verification::expect_order({"particles", "RK4", "", "max position error, Schiller-Naumann step response",
                                {25, 50, 100}, {ex[0], ex[1], ex[2]}, 4.0, 3.85});
    verification::expect_order({"particles", "RK4", "", "max velocity error, Schiller-Naumann step response",
                                {25, 50, 100}, {ev[0], ev[1], ev[2]}, 4.0, 3.85});
}

TEST(ParticleOrder, ExponentialIntegrationOfRelaxationsStifferThanTheStep) {
    // tau = 0.002 at dt = 1/40 to 1/160 (dt / tau = 12.5 to 3.1), where RK4 alone is unstable: the velocity
    // relaxes exponentially within each step toward u + tau a, and the trajectory converges in dt to the
    // inertial one, lag tau du/dt included
    SKIP_IN_SINGLE_PRECISION("the errors of the finest level are near single-precision round-off");
    const double tau = 0.002;
    std::array<std::array<double, 2>, 3> e;
    for (uint32_t k = 0; k < 3; k++) e[k] = inertial_turning_error("RK4", 20u << k, tau, 0.5);
    for (size_t j = 0; j < 2; j++) {
        verification::expect_order({"particles", "RK4, exponential", "",
                                    std::string(j == 0 ? "max position" : "max velocity") +
                                        " error, exponential integration, tau = 0.002, dt/tau = 12.5 to 3.1",
                                    {20, 40, 80}, {e[0][j], e[1][j], e[2][j]}, 3.0, 2.6});
    }
}

namespace {

/** @brief The [numerics.face_reconstruction] table of a scheme name of the manual, and the design order of the gas
 *         values at the particles: the order of the polynomial they read, or 2, the linear least-squares fit,
 *         with FO and MUSCL. */
std::pair<std::string, double> particle_scheme(const std::string & scheme) {
    if (scheme == "FO" || scheme == "MUSCL") return {"type = \"" + scheme + "\"\n", 2.0};
    const int order = std::stoi(scheme.substr(4));
    return {"type = \"TENO\"\norder = " + std::to_string(order) + "\n", double(order)};
}

/** @brief The smooth gas velocity of the interpolation study, component d at x. */
double interpolation_field(size_t d, const std::array<double, N_DIM> & x) {
    const double pi2 = 2.0 * std::numbers::pi;
    const double z = N_DIM == 3 ? std::cos(2.0 * pi2 * x[N_DIM - 1]) : 1.0;
    if (d == 0) return 0.1 * std::sin(pi2 * x[0]) * std::cos(pi2 * x[1]) * z;
    if (d == 1) return -0.1 * std::cos(pi2 * x[0]) * std::sin(pi2 * x[1]) * z;
    return 0.05 * std::sin(pi2 * (x[0] + x[1]));
}

/**
 * @brief The largest error of the gas velocity at 9 x 9 (x 4) particles in the smooth field interpolation_field,
 *        on the box of box() with n cells per side: the velocity the particles read at the start of their first
 *        step (quantities max = "U_X", ...), from the reconstruction polynomial of their cells.
 */
double interpolation_error(const std::string & mesh_type, const std::string & scheme, uint32_t n) {
    const std::array<double, 3> lo = {0.0371, 0.0529, 0.0213}, hi = {0.9629, 0.9471, 0.4787};
    const uint32_t m[3] = {9, 9, 4};
    std::ostringstream keys;
    keys.precision(17);
    keys << "[particles.lattice]\nlo = " << numbers(lo[0], lo[1], lo[2]) << "\nhi = " << numbers(hi[0], hi[1], hi[2])
         << "\nn = " << (N_DIM == 3 ? "[9, 9, 4]" : "[9, 9]") << "\n";
    const char * names[3] = {"VX", "VY", "VZ"};
    const char * fields[3] = {"U_X", "U_Y", "U_Z"};
    for (size_t d = 0; d < N_DIM; d++) {
        keys << "[[particles.quantities]]\nname = \"" << names[d] << "\"\nmax = \"" << fields[d] << "\"\n";
    }
    const std::string z = N_DIM == 3 ? " * cos(4 * pi * z)" : "";
    const std::string u = vec("0.1 * sin(2 * pi * x) * cos(2 * pi * y)" + z, "-0.1 * cos(2 * pi * x) * sin(2 * pi * y)" + z,
                              "0.05 * sin(2 * pi * (x + y))");
    const std::string input = on_mesh(box(n, u, "xy", "", "n_steps = 1\ndt = 1e-9\n", keys.str(),
                                          particle_scheme(scheme).first, "FE"), mesh_type);
    Solver solver;
    solver.set_distributed(false);
    solver.init(parse_toml(input));
    solver.run();
    const Particles & p = *solver.get_particles();
    double error = 0.0;
    for (size_t d = 0; d < N_DIM; d++) {
        const std::vector<double> sampled = quantity_of(p, names[d]);
        EXPECT_EQ(sampled.size(), size_t(N_DIM == 3 ? 324 : 81));
        for (size_t k = 0; k < sampled.size(); k++) {
            std::array<double, N_DIM> x{};
            size_t rest = k;
            for (size_t c = 0; c < N_DIM; c++) {
                x[c] = lo[c] + (hi[c] - lo[c]) * double(rest % m[c]) / double(m[c] - 1);
                rest /= m[c];
            }
            error = std::max(error, std::abs(sampled[k] - interpolation_field(d, x)));
        }
    }
    return error;
}

/** @brief Cells per side of the three levels of a study in space on a cell type. */
std::array<uint32_t, 3> space_levels(const std::string & mesh_type) {
    if (N_DIM == 2) return {16, 32, 64};
    return mesh_type == "cartesian" ? std::array<uint32_t, 3>{8, 16, 32} : std::array<uint32_t, 3>{6, 12, 24};
}

} // namespace

class ParticleSpaceOrder : public ::testing::TestWithParam<std::tuple<std::string, std::string>> {};

TEST_P(ParticleSpaceOrder, GasVelocityAtTheParticles) {
    // The interpolation alone: the particles read the polynomial of their cell where it is, not its average
    SKIP_IN_SINGLE_PRECISION("the errors of the finest level are near single-precision round-off");
    const auto [mesh_type, scheme] = GetParam();
    const auto n = space_levels(mesh_type);
    const double p = particle_scheme(scheme).second;
    verification::expect_order({"particles", scheme, verification::cells_of(mesh_type),
                                "max gas-velocity error at the particles", {double(n[0]), double(n[1]), double(n[2])},
                                {interpolation_error(mesh_type, scheme, n[0]), interpolation_error(mesh_type, scheme, n[1]),
                                 interpolation_error(mesh_type, scheme, n[2])},
                                p, p - (N_DIM == 2 ? 0.25 : 0.5)});
}

TEST_P(ParticleSpaceOrder, TracerPathlinesInACompactVortex) {
    // The steady vortex of vortex(): particles circle at omega(r) for t = 0.5, with steps short enough
    // (dt ~ h^(p/4), RK4) that the error is that of the reconstruction. A pathline is no more accurate than
    // the flow: first-order fluxes diffuse the vortex at first order, whatever the particles read
    SKIP_IN_SINGLE_PRECISION("the errors of the finest level are near single-precision round-off");
    const auto [mesh_type, scheme] = GetParam();
    const bool tets = N_DIM == 3 && mesh_type != "cartesian";
    if (tets && scheme != "FO" && scheme != "MUSCL") {
        GTEST_SKIP() << "on tetrahedra TENO's pathlines need finer meshes than affordable to reach their design order; "
                        "GasVelocityAtTheParticles covers the particles there";
    }
    // On tetrahedra the linear reconstruction's truncation error is first order, and HLLC damps it at the face-normal
    // speed, which vanishes on the vortex's axis: HLL damps it at the sound speed, and the flow converges at second order
    const std::string recon = particle_scheme(scheme).first;
    const double p = scheme == "FO" ? 1.0 : particle_scheme(scheme).second;
    const std::array<uint32_t, 3> n = N_DIM == 2 ? std::array<uint32_t, 3>{16, 32, 64} : std::array<uint32_t, 3>{12, 24, 48};
    std::array<double, 3> e;
    for (size_t k = 0; k < 3; k++) {
        const double dt = 0.005 * std::pow(16.0 / n[k], std::max(1.0, p / 4.0));
        const double t = 0.5;
        e[k] = vortex_error(n[k], t / std::ceil(t / dt), t, recon, "RK4", mesh_type, tets ? "HLL" : "HLLC");
    }
    verification::expect_order({"particles", scheme, verification::cells_of(mesh_type),
                                "max pathline error, tracers in a compact vortex",
                                {double(n[0]), double(n[1]), double(n[2])}, {e[0], e[1], e[2]}, p,
                                p - (N_DIM == 2 ? 0.25 : 0.5)});
}

INSTANTIATE_TEST_SUITE_P(Particles, ParticleSpaceOrder,
    ::testing::Values(std::tuple{"cartesian", "MUSCL"}, std::tuple{"cartesian", "TENO4"}));

// The rest of the verification manual's matrix: run by tools/docs/verification.py
INSTANTIATE_TEST_SUITE_P(DISABLED_Verification, ParticleSpaceOrder,
    ::testing::Values(std::tuple{"cartesian", "FO"}, std::tuple{"cartesian", "TENO3"}, std::tuple{"cartesian", "TENO5"},
                      std::tuple{N_DIM == 2 ? "cartesian_tri" : "cartesian_tet", "FO"},
                      std::tuple{N_DIM == 2 ? "cartesian_tri" : "cartesian_tet", "MUSCL"},
                      std::tuple{N_DIM == 2 ? "cartesian_tri" : "cartesian_tet", "TENO3"},
                      std::tuple{N_DIM == 2 ? "cartesian_tri" : "cartesian_tet", "TENO4"},
                      std::tuple{N_DIM == 2 ? "cartesian_tri" : "cartesian_tet", "TENO5"}));

namespace {

/**
 * @brief 9 x 9 (x 4) points from lo spanning about span on the mesh of n cells per side (cells of size 1 / n), each
 *        point at the same offsets in its cell on every n, so that the largest error compares like with like:
 *        x_j = (round(lo n) + xi_0 + j s) / n with s = delta + floor(span n / (m - 1) - delta), or delta if smaller.
 */
std::vector<std::array<double, 3>> self_similar_points(uint32_t n, const std::array<double, 3> & lo,
                                                       const std::array<double, 3> & span) {
    const uint32_t m[3] = {9, 9, 4};
    const double xi0[3] = {0.13, 0.31, 0.57}, delta[3] = {0.37, 0.29, 0.43};
    std::vector<std::array<double, 3>> points;
    const uint32_t total = N_DIM == 3 ? m[0] * m[1] * m[2] : m[0] * m[1];
    for (uint32_t k = 0; k < total; k++) {
        std::array<double, 3> x{};
        uint32_t rest = k;
        for (size_t c = 0; c < N_DIM; c++) {
            const double step = std::max(0.0, std::floor(span[c] * n / (m[c] - 1) - delta[c])) + delta[c];
            x[c] = (std::round(lo[c] * n) + xi0[c] + double(rest % m[c]) * step) / n;
            rest /= m[c];
        }
        points.push_back(x);
    }
    return points;
}

/**
 * @brief The largest error of the acceleration of the solid particles of self_similar_points over one forward
 *        Euler step, on the periodic box of box() with n cells per side, against that in the exact gas: with
 *        "pressure_gradient", in gas at rest with p = 1 + 0.1 sin(2 pi x) cos(2 pi y) (cos(4 pi z)), particles at
 *        rest, -grad p / rho_p; with "saffman_lift", in the shear u = (0.1 cos(2 pi y), 0.03 sin(2 pi x)
 *        (, 0.05 sin(2 pi (x + y)))), whose vorticity has no zero where the particles are, particles moving at
 *        V = 0.5 along x, the Saffman lift and the drag (u - V) / tau, which tau = 1e4 keeps negligible.
 */
double force_error(const std::string & mesh_type, const std::string & scheme, uint32_t n, const std::string & force) {
    const bool lift = force == "saffman_lift";
    const double density = 10.0, tau = 1e4, dt = 0.01, V = lift ? 0.5 : 0.0, d = diameter_for(tau, density);
    const auto points = self_similar_points(n, {0.04, lift ? 0.11 : 0.05, 0.02}, {0.9, lift ? 0.27 : 0.9, 0.3});
    std::ostringstream keys;
    keys.precision(17);
    keys << "forces = [\"" << force << "\"]\nvelocity = " << numbers(V, 0.0, 0.0) << "\npoints = [";
    for (size_t k = 0; k < points.size(); k++) keys << (k ? ", " : "") << numbers(points[k][0], points[k][1], points[k][2]);
    keys << "]\n";
    const std::string u = lift ? vec("0.1 * cos(2 * pi * y)", "0.03 * sin(2 * pi * x)", "0.05 * sin(2 * pi * (x + y))")
                               : vec("0.0", "0.0", "0.0");
    std::ostringstream run;
    run.precision(17);
    run << "n_steps = 1\ndt = " << dt << "\n";
    std::string input = solid(on_mesh(box(n, u, "xy", "", run.str(), "", particle_scheme(scheme).first, "FE"), mesh_type),
                              density, d, "stokes", keys.str());
    if (!lift) {
        const std::string uniform = "p = \"1.0\"";
        input.replace(input.find(uniform), uniform.size(),
                      std::string("p = \"1 + 0.1 * sin(2 * pi * x) * cos(2 * pi * y)") +
                          (N_DIM == 3 ? " * cos(4 * pi * z)\"" : "\""));
    }
    Solver solver;
    solver.set_distributed(false);
    solver.init(parse_toml(input));
    solver.run();
    const std::vector<particles::Record> records = solver.get_particles()->gather();
    EXPECT_EQ(records.size(), points.size());
    const double pi = std::numbers::pi, pi2 = 2.0 * pi;
    double error = 0.0;
    for (const auto & r : records) {
        const std::array<double, 3> & x = points[r.id];
        std::array<double, 3> a{};
        if (lift) {
            const double s[3] = {0.1 * std::cos(pi2 * x[1]) - V, 0.03 * std::sin(pi2 * x[0]),
                                 N_DIM == 3 ? 0.05 * std::sin(pi2 * (x[0] + x[1])) : 0.0};
            const double dw = N_DIM == 3 ? 0.1 * pi * std::cos(pi2 * (x[0] + x[1])) : 0.0;
            const double w[3] = {dw, -dw, 0.06 * pi * std::cos(pi2 * x[0]) + 0.2 * pi * std::sin(pi2 * x[1])};
            const double w_norm = std::sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
            const double k = 1.615 * 6.0 / (pi * d) * std::sqrt(MU / w_norm);
            const double cross[3] = {s[1] * w[2] - s[2] * w[1], s[2] * w[0] - s[0] * w[2], s[0] * w[1] - s[1] * w[0]};
            for (size_t i = 0; i < 3; i++) a[i] = s[i] / tau + k * cross[i] / density;
        } else {
            const double z = N_DIM == 3 ? std::cos(2.0 * pi2 * x[2]) : 1.0;
            a[0] = -0.1 * pi2 * std::cos(pi2 * x[0]) * std::cos(pi2 * x[1]) * z / density;
            a[1] = 0.1 * pi2 * std::sin(pi2 * x[0]) * std::sin(pi2 * x[1]) * z / density;
            a[2] = 0.4 * pi * std::sin(pi2 * x[0]) * std::cos(pi2 * x[1]) * std::sin(2.0 * pi2 * x[2]) / density;
        }
        const double v0[3] = {V, 0.0, 0.0};
        for (size_t i = 0; i < N_DIM; i++) error = std::max(error, std::abs((r.v[i] - v0[i]) / dt - a[i]));
    }
    return error;
}

} // namespace

class ParticleForceOrder : public ::testing::TestWithParam<std::tuple<std::string, std::string, std::string>> {};

TEST_P(ParticleForceOrder, ForcesReadTheGradientOfTheReconstructionAtTheParticles) {
    // The gradient of the polynomial whose value the particles read, one order below it; the cell's
    // least-squares gradient, constant in the cell, would make these forces first order
    SKIP_IN_SINGLE_PRECISION("the errors of the finest level are near single-precision round-off");
    const auto [mesh_type, scheme, force] = GetParam();
    // The lift goes as |w|^(1/2), whose varying constant the levels' points sample differently: finer levels in 3D
    const bool lift = force == "saffman_lift";
    const auto n = lift && N_DIM == 3 ? std::array<uint32_t, 3>{8, 16, 32} : space_levels(mesh_type);
    const double p = particle_scheme(scheme).second - 1.0;
    const double slack = lift || N_DIM == 3 ? 0.5 : 0.25;
    verification::expect_order({"particles", scheme, verification::cells_of(mesh_type),
                                "max " + force + " acceleration error", {double(n[0]), double(n[1]), double(n[2])},
                                {force_error(mesh_type, scheme, n[0], force), force_error(mesh_type, scheme, n[1], force),
                                 force_error(mesh_type, scheme, n[2], force)},
                                p, p - slack});
}

INSTANTIATE_TEST_SUITE_P(Particles, ParticleForceOrder,
    ::testing::Values(std::tuple{"cartesian", "TENO3", "pressure_gradient"},
                      std::tuple{"cartesian", "TENO4", "pressure_gradient"},
                      std::tuple{N_DIM == 2 ? "cartesian_tri" : "cartesian_tet", "TENO3", "pressure_gradient"},
                      std::tuple{N_DIM == 2 ? "cartesian_tri" : "cartesian_tet", "TENO4", "pressure_gradient"},
                      std::tuple{"cartesian", "TENO4", "saffman_lift"},
                      std::tuple{N_DIM == 2 ? "cartesian_tri" : "cartesian_tet", "TENO4", "saffman_lift"}));

TEST(SolidParticlesTest, RelaxationsStifferThanTheStepAreIntegratedExponentially) {
    SKIP_IN_SINGLE_PRECISION("the errors at 40 steps are near single-precision round-off");
    // tau = 0.01 at dt = 1/40 and 1/80 (dt / tau = 2.5, 1.25), where RK4 is unstable or barely stable: the
    // exponential integration converges at third order in dt, where the stiff limit's equilibrium velocity
    // u + tau g' does not converge at all (its error is the lag tau du/dt of the velocity)
    const auto coarse = inertial_turning_error("RK4", 40, 0.01), fine = inertial_turning_error("RK4", 80, 0.01);
    EXPECT_GT(std::log2(coarse[0] / fine[0]), 2.5) << "position";
    EXPECT_GT(std::log2(coarse[1] / fine[1]), 2.5) << "velocity";
    EXPECT_LT(fine[0], 1e-6);
    EXPECT_LT(fine[1], 1e-4);
}

TEST(SolidParticlesTest, HeatTransferRelaxesAtTheRanzMarshallRate) {
    // T_p(t) = T + (T_p0 - T) e^{-t/tau_T}, tau_T = rho_p c_p d^2 / (6 k Nu), with k = mu c_p,gas / Pr and
    // Nu = 2 + 0.6 Re^{1/2} Pr^{1/3}: at rest in gas at rest (Nu = 2), and at a slip U that the drag keeps
    // (tau = 5600)
    const double Pr = 0.72, k = MU * 3.5 / Pr, c_p = 5e-4, density = 1e7, d = 0.01, t = 0.5, T0 = 2.0;
    for (const auto & [U, tol] : {std::pair{0.0, 1e-9}, std::pair{2.0, 1e-5}}) {
        std::ostringstream keys;
        keys.precision(17);
        keys << "specific_heat = " << c_p << "\ntemperature = " << T0 << "\nvelocity = " << numbers(U, 0.0, 0.0) << "\n";
        Solver solver;
        solver.set_distributed(false);
        solver.init(parse_toml(solid(box(12, vec("0.0", "0.0", "0.0"), "xy", "", "n_steps = 50\ndt = 0.01\n",
                                         lattice(0.1, 0.9)),
                                     density, d, "stokes", keys.str())));
        solver.run();
        const double Nu = 2.0 + 0.6 * std::sqrt(U * d / MU) * std::cbrt(Pr);
        const double tau_T = density * c_p * d * d / (6.0 * k * Nu);
        const double T = 1.0 + (T0 - 1.0) * std::exp(-t / tau_T);
        const std::vector<particles::Record> records = solver.get_particles()->gather();
        ASSERT_EQ(records.size(), 16u);
        for (const auto & r : records) EXPECT_NEAR(r.T, T, roundoff(tol)) << "U = " << U;
    }
}

TEST(SolidParticlesTest, ProbesReadTheParticleVelocityAndTemperature) {
    const std::string file = (rank_scratch_dir() / "mallard_solid_particle_probe.csv").string();
    const std::string probe = "[[particles.probes]]\nname = \"all\"\nfields = [\"V_Y\", \"T_P\"]\ninterval = 20\nfile = \"" +
                              file + "\"\n";
    Solver solver;
    solver.set_distributed(false);
    solver.init(parse_toml(settling(0.1, 1.0, "stokes", 20, 0.01, "RK4", "specific_heat = 10.0\ntemperature = 2.0\n" + probe)));
    solver.run();
    const std::vector<particles::Record> records = solver.get_particles()->gather();
    ASSERT_EQ(records.size(), 16u);
    const auto rows = csv_rows(file);
    ASSERT_EQ(rows.size(), 1u);
    ASSERT_EQ(rows[0].size(), 3u + 8u);
    EXPECT_NEAR(rows[0][3], records[0].v[1], roundoff(1e-14));
    EXPECT_LT(rows[0][3], -1e-3);  // not the gas's, which is at rest
    EXPECT_NEAR(rows[0][7], records[0].T, roundoff(1e-14));
    EXPECT_GT(rows[0][7], 1.01);  // not the gas's
}

namespace {

/**
 * @brief Gas at rest in hydrostatic balance with [source] gravity (0, -1) between walls, p = 2 - y, and a
 *        particle at its middle of density 2 (the gas's is 1) and Stokes relaxation time 0.1 with the
 *        [particles] keys.
 */
std::string hydrostatic(const std::string & keys) {
    const std::string walls = "[[boundaries]]\nname = \"bottom\"\ntype = \"wall_adiabatic\"\n"
                              "[[boundaries]]\nname = \"top\"\ntype = \"wall_adiabatic\"\n";
    std::string input = box(24, vec("0.0", "0.0", "0.0"), "x", walls, "n_steps = 40\ndt = 0.005\n",
                            "points = [" + numbers(0.5, 0.5, 0.25) + "]\n");
    input.replace(input.find("p = \"1.0\""), 9, "p = \"2.0 - y\"");
    input.insert(input.find("[numerics]"), "[source]\ngravity = " + numbers(0.0, -1.0, 0.0) + "\n");
    return solid(input, 2.0, diameter_for(0.1, 2.0), "stokes", keys);
}

/** @brief The vertical velocity of the one particle of a hydrostatic() run. */
double vertical_velocity(const std::string & keys) {
    Solver solver;
    solver.set_distributed(false);
    solver.init(parse_toml(hydrostatic(keys)));
    solver.run();
    const std::vector<particles::Record> records = solver.get_particles()->gather();
    EXPECT_EQ(records.size(), 1u);
    return records.empty() ? 0.0 : records[0].v[1];
}

} // namespace

TEST(ParticleForcesTest, PressureGradientAddedMassAndSaffmanLift) {
    // a and tau of particles::Solid::response against the forces per volume: rho_p g, the buoyancy -rho g or
    // the pressure gradient -grad p, the added mass's (rho g_gas - grad p) / 2 and Saffman's
    // 1.615 (6 / (pi d)) sqrt(rho mu / |w|) (u - v) x w, over rho_p (+ rho / 2 with added mass)
    particles::Solid solid;
    solid.gas.viscosity_model = ViscosityModel::CONSTANT;
    solid.gas.mu_ref = 0.01_r;
    solid.gas.R = 1.0_r;
    solid.diameter = 0.02_r;
    solid.density = 3.0_r;
    const double rho = 1.5, p = 2.0, mu = 0.01, d = 0.02, rho_p = 3.0, g[3] = {0.1, -1.0, 0.2}, g_gas[3] = {0.0, -0.5, 0.3};
    const double u[3] = {0.4, -0.1, 0.2}, v[3] = {0.1, 0.3, -0.2}, dp[3] = {0.3, -0.7, 0.4};
    FOR_I_DIM {
        solid.gravity[i] = static_cast<rtype>(g[i]);
        solid.gas_gravity[i] = static_cast<rtype>(g_gas[i]);
    }
    rtype W[N_CONSERVATIVE], G[N_CONSERVATIVE * N_DIM] = {}, vp[N_DIM];
    W[0] = static_cast<rtype>(rho);
    W[N_DIM + 1] = static_cast<rtype>(p);
    FOR_I_DIM {
        W[1 + i] = static_cast<rtype>(u[i]);
        vp[i] = static_cast<rtype>(v[i]);
        G[(N_DIM + 1) * N_DIM + i] = static_cast<rtype>(dp[i]);
    }
    // du_x/dy = 0.8, du_y/dx = -0.4 (and in 3D du_y/dz = 0.5, du_z/dx = 0.6)
    G[1 * N_DIM + 1] = 0.8_r;
    G[2 * N_DIM + 0] = -0.4_r;
    double w[3] = {0.0, 0.0, -0.4 - 0.8};
    if constexpr (N_DIM == 3) {
        G[2 * N_DIM + 2] = 0.5_r;
        G[3 * N_DIM + 0] = 0.6_r;
        w[0] = -0.5;
        w[1] = -0.6;
    }
    const double tau_stokes = rho_p * d * d / (18.0 * mu);
    const auto check = [&](const char * what, double tau, const std::array<double, 3> & a) {
        const rtype x[N_DIM] = {};
        const particles::Solid::Response r = solid.response(W, G, x, vp, 1.0_r);
        EXPECT_NEAR(r.tau, tau, roundoff(1e-14) * tau) << what;
        FOR_I_DIM EXPECT_NEAR(r.a[i], a[i], roundoff(1e-13)) << what << ", direction " << int(i);
    };
    solid.pressure_gradient = true;
    check("pressure gradient", tau_stokes,
          {(rho_p * g[0] - dp[0]) / rho_p, (rho_p * g[1] - dp[1]) / rho_p, (rho_p * g[2] - dp[2]) / rho_p});
    solid.pressure_gradient = false;
    solid.added_mass = true;
    const double m = rho_p + 0.5 * rho;
    std::array<double, 3> a{};
    for (size_t i = 0; i < 3; i++) a[i] = ((rho_p - rho) * g[i] + 0.5 * (rho * g_gas[i] - dp[i])) / m;
    check("added mass", tau_stokes * m / rho_p, a);
    solid.added_mass = false;
    solid.lift = true;
    const double s[3] = {u[0] - v[0], u[1] - v[1], N_DIM == 3 ? u[2] - v[2] : 0.0};
    const double w_norm = std::sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
    const double k = 1.615 * 6.0 / (std::numbers::pi * d) * std::sqrt(rho * mu / w_norm);
    const double cross[3] = {s[1] * w[2] - s[2] * w[1], s[2] * w[0] - s[0] * w[2], s[0] * w[1] - s[1] * w[0]};
    for (size_t i = 0; i < 3; i++) a[i] = ((rho_p - rho) * g[i] + k * cross[i]) / rho_p;
    check("Saffman lift", tau_stokes, a);
}

TEST(SolidParticlesTest, PressureGradientAndAddedMassForcesInAHydrostaticGas) {
    // To within 0.2%: the scheme does not balance the gas exactly, and the gradient at the particle, at a cell
    // corner, reads the imbalance: 0.06% on 24 cells per side, 0.3% on 12
    const double tau = 0.1, t = 0.2, rho_p = 2.0;
    // The pressure gradient alone, without the particle's weight: the buoyancy -grad p / rho_p = g / rho_p lifts it
    const double lifted = tau / rho_p * (1.0 - std::exp(-t / tau));
    EXPECT_NEAR(vertical_velocity("forces = [\"pressure_gradient\"]\ngravity = " + numbers(0.0, 0.0, 0.0) + "\n"), lifted,
                2e-3 * lifted);
    // Added mass: the same terminal velocity tau g (1 - rho / rho_p), reached in tau (rho_p + rho / 2) / rho_p
    const double v_t = -tau * (1.0 - 1.0 / rho_p), tau_a = tau * (rho_p + 0.5) / rho_p;
    const double sinking = v_t * (1.0 - std::exp(-t / tau_a));
    EXPECT_NEAR(vertical_velocity("forces = [\"added_mass\"]\n"), sinking, 2e-3 * std::abs(sinking));
}

TEST(SolidParticlesTest, SaffmanLiftPushesALeadingParticleTowardTheSlowerGas) {
    // In the shear u_x = S (y - 0.5), a particle at y = 0.5 moving at V along x feels the lift
    // 1.615 (6 / (pi d)) sqrt(rho mu / S) (u - v) x w per volume, w = -S z: -1.615 (6 / (pi d)) sqrt(rho mu S) V
    // along y. tau = 1e4 keeps the slip
    const double S = 0.5, V = 0.5, t = 0.2, density = 1000.0, d = diameter_for(1e4, density);
    const std::string walls = "[[boundaries]]\nname = \"bottom\"\ntype = \"wall_adiabatic\"\n"
                              "[[boundaries]]\nname = \"top\"\ntype = \"wall_adiabatic\"\n";
    const std::string keys = "forces = [\"saffman_lift\"]\nvelocity = " + numbers(V, 0.0, 0.0) + "\npoints = [" +
                             numbers(0.5, 0.5, 0.25) + "]\n";
    Solver solver;
    solver.set_distributed(false);
    solver.init(parse_toml(solid(box(12, vec("0.5 * (y - 0.5)", "0.0", "0.0"), "x", walls, "n_steps = 20\ndt = 0.01\n", ""),
                                 density, d, "stokes", keys)));
    solver.run();
    const double a = -1.615 * 6.0 / (std::numbers::pi * d) * std::sqrt(MU * S) * V / density;
    const std::vector<particles::Record> records = solver.get_particles()->gather();
    ASSERT_EQ(records.size(), 1u);
    EXPECT_NEAR(records[0].v[1], a * t, 1e-3 * std::abs(a * t));
}

namespace {

/**
 * @brief Talbot et al.'s thermophoretic velocity, the terminal velocity under Stokes drag, of a sphere of
 *        diameter d and conductivity k_p in gas of kinematic viscosity nu, conductivity k, mean free path
 *        lambda and grad T / T: -2 C_s nu (K + C_t Kn) / ((1 + 3 C_m Kn)(1 + 2 K + 2 C_t Kn)) grad T / T with
 *        K = k / k_p, Kn = 2 lambda / d.
 */
double talbot_velocity(double d, double k_p, double nu, double k, double lambda, double grad_T_over_T) {
    const double C_s = 1.17, C_t = 2.18, C_m = 1.14, K = k / k_p, Kn = 2.0 * lambda / d;
    return -2.0 * C_s * nu * (K + C_t * Kn) / ((1.0 + 3.0 * C_m * Kn) * (1.0 + 2.0 * K + 2.0 * C_t * Kn)) * grad_T_over_T;
}

/** @brief The height of a cell center of the 12-cell box, where the particle of conduction_layer() starts. */
constexpr double SEED_Y = 5.5 / 12.0;

/**
 * @brief Gas at rest between isothermal walls at T = 1 (bottom) and 2 (top), p = 1 and T = 1 + y, which heat
 *        conduction keeps, and one particle at (0.5, SEED_Y), a cell center (the forces read the cell's
 *        gradients), of density 4 and diameter 0.03 (Stokes relaxation time
 *        0.02), conductivity 0.1, with the [particles] keys, for 40 steps of 0.01.
 */
std::string conduction_layer(const std::string & keys) {
    const std::string walls = "[[boundaries]]\nname = \"bottom\"\ntype = \"wall_isothermal\"\nT = 1.0\n"
                              "[[boundaries]]\nname = \"top\"\ntype = \"wall_isothermal\"\nT = 2.0\n";
    std::string input = box(12, vec("0.0", "0.0", "0.0"), "x", walls, "n_steps = 40\ndt = 0.01\n",
                            "points = [" + numbers(0.5, SEED_Y, 0.25) + "]\nconductivity = 0.1\n");
    input.replace(input.find("rho = \"1.0\""), 11, "rho = \"1.0 / (1.0 + y)\"");
    return solid(input, 4.0, 0.03, "stokes", keys);
}

} // namespace

TEST(ParticleForcesTest, ThermophoreticVelocityOfTalbotAndItsFreeMolecularLimit) {
    // The equilibrium slip tau a of particles::Solid::response in gas at rest with grad T / T = grad p / p -
    // grad rho / rho along y, against Talbot et al.'s velocity (Stokes drag), across Kn; with Singh et al.'s
    // drag at Kn = 1e4, Waldmann's free-molecular -3 / (4 (1 + pi / 8)) nu grad T / T = -0.538 nu grad T / T,
    // which Talbot's fit meets within 3%
    const double rho = 0.8, p = 1.2, mu = 0.01, gamma = 1.4, k_p = 0.1, drho = -0.3, dp = 0.2;
    particles::Solid solid;
    solid.gas = Euler::from_reference(static_cast<rtype>(gamma), 1.0_r, 1.0_r, 1.0_r);
    solid.gas.viscosity_model = ViscosityModel::CONSTANT;
    solid.gas.mu_ref = static_cast<rtype>(mu);
    solid.density = 2.0_r;
    solid.thermophoresis = true;
    solid.conductivity = static_cast<rtype>(k_p);
    rtype W[N_CONSERVATIVE] = {}, G[N_CONSERVATIVE * N_DIM] = {}, x[N_DIM] = {}, v[N_DIM] = {};
    W[0] = static_cast<rtype>(rho);
    W[N_DIM + 1] = static_cast<rtype>(p);
    G[1] = static_cast<rtype>(drho);
    G[(N_DIM + 1) * N_DIM + 1] = static_cast<rtype>(dp);
    const double nu = mu / rho, k = static_cast<double>(solid.gas.conductivity(static_cast<rtype>(mu)));
    const double lambda = nu * std::sqrt(std::numbers::pi * rho / (2.0 * p)), grad = dp / p - drho / rho;
    const auto slip = [&](double d) {
        solid.diameter = static_cast<rtype>(d);
        const particles::Solid::Response r = solid.response(W, G, x, v, static_cast<rtype>(p / rho));
        EXPECT_EQ(r.a[0], 0.0_r);
        return static_cast<double>(r.tau * r.a[1]);
    };
    for (const double Kn : {0.01, 0.3, 3.0}) {
        const double d = 2.0 * lambda / Kn, v_t = talbot_velocity(d, k_p, nu, k, lambda, grad);
        EXPECT_NEAR(slip(d), v_t, roundoff(1e-13) * std::abs(v_t)) << Kn;
        EXPECT_LT(v_t, 0.0);  // toward the colder gas
    }
    solid.drag = particles::Drag::SINGH;
    const double waldmann = -0.75 / (1.0 + std::numbers::pi / 8.0) * nu * grad;
    EXPECT_NEAR(slip(lambda / 1e4) / waldmann, 1.0, 0.03);
}

TEST(SolidParticlesTest, ThermophoresisDrivesParticlesTowardTheColdWall) {
    // In the conduction layer the particle reaches Talbot et al.'s velocity at its height y in about 0.02:
    // nu = mu (1 + y), grad T / T = 1 / (1 + y), lambda = nu sqrt(pi / (2 (1 + y))), k = mu c_p / Pr. It slips
    // by that velocity through the gas, which the start drives at about 3% of it: the slip is the velocity less
    // that of the same particle without thermophoresis (which follows the gas)
    const auto record = [](const std::string & keys) {
        std::string input = conduction_layer(keys);
        if (keys.empty()) input.erase(input.find("conductivity = 0.1\n"), 19);
        Solver solver;
        solver.set_distributed(false);
        solver.init(parse_toml(input));
        solver.run();
        const std::vector<particles::Record> records = solver.get_particles()->gather();
        EXPECT_EQ(records.size(), 1u);
        return records.at(0);
    };
    const particles::Record drifting = record("forces = [\"thermophoresis\"]\n"), carried = record("");
    const double y = drifting.x[1], T = 1.0 + y, nu = MU * T, k = MU * 3.5 / 0.72;
    const double v_t = talbot_velocity(0.03, 0.1, nu, k, nu * std::sqrt(std::numbers::pi / (2.0 * T)), 1.0 / T);
    EXPECT_NEAR(drifting.v[1] - carried.v[1], v_t, 5e-3 * std::abs(v_t));
    EXPECT_LT(y, SEED_Y);
    EXPECT_NEAR(drifting.v[0], 0.0, roundoff(1e-12));
}

TEST(SolidParticlesTest, ThermophoresisNeedsTheParticleConductivity) {
    std::string input = conduction_layer("forces = [\"thermophoresis\"]\n");
    input.erase(input.find("conductivity = 0.1\n"), 19);
    Solver solver;
    solver.set_distributed(false);
    try {
        solver.init(parse_toml(input));
        ADD_FAILURE() << "no error without conductivity";
    } catch (const InputError & e) {
        EXPECT_NE(std::string(e.what()).find("particles.conductivity"), std::string::npos) << e.what();
    }
}

TEST(ParticleDragTest, SinghReducesToItsLimits) {
    const double gamma = 1.4, C0 = 24.0 / (9.4 * 9.4);
    const auto C_D = [&](double Re, double M, double Kn, double Tp_T = 1.0) {
        return 24.0 / Re * static_cast<double>(particles::singh_drag_factor(static_cast<rtype>(Re), static_cast<rtype>(M),
                                                                            static_cast<rtype>(Kn), static_cast<rtype>(Tp_T),
                                                                            static_cast<rtype>(gamma)));
    };
    const auto Kn_of = [&](double Re, double M) { return std::sqrt(gamma * std::numbers::pi / 2.0) * M / Re; };
    // Creeping continuum flow: Stokes
    EXPECT_NEAR(C_D(1e-6, 1e-12, Kn_of(1e-6, 1e-12)) * 1e-6 / 24.0, 1.0, 1e-3);
    // Incompressible continuum flow: Abraham's C0 (1 + delta0 / Re^{1/2})^2
    for (const double Re : {10.0, 100.0, 1000.0}) {
        const double M = 1e-6;
        EXPECT_NEAR(C_D(Re, M, Kn_of(Re, M)), C0 * std::pow(1.0 + 9.4 / std::sqrt(Re), 2.0), roundoff(1e-4)) << Re;
    }
    // Hypersonic continuum flow: C_D -> 0.9
    EXPECT_NEAR(C_D(1e8, 100.0, Kn_of(1e8, 100.0)), 0.9, 2e-3);
    // Free-molecular flow: Patterson's C_D at s = M sqrt(gamma / 2)
    for (const auto & [M, Tp_T] : {std::pair{0.1, 1.0}, std::pair{2.0, 1.0}, std::pair{2.0, 3.0}}) {
        const double Kn = 1e4, Re = std::sqrt(gamma * std::numbers::pi / 2.0) * M / Kn, s = M * std::sqrt(gamma / 2.0);
        const double fm = (1.0 + 2.0 * s * s) * std::exp(-s * s) / (s * s * s * std::sqrt(std::numbers::pi)) +
                          (4.0 * std::pow(s, 4) + 4.0 * s * s - 1.0) * std::erf(s) / (2.0 * std::pow(s, 4)) +
                          2.0 / (3.0 * s) * std::sqrt(std::numbers::pi * Tp_T);
        EXPECT_NEAR(C_D(Re, M, Kn, Tp_T) / fm, 1.0, 2e-3) << M << " " << Tp_T;
    }
    // The free-molecular series and the closed form meet at s = 0.3
    const double M3 = 0.3 / std::sqrt(gamma / 2.0), Kn3 = 10.0;
    EXPECT_NEAR(C_D(Kn_of(1.0, M3) / Kn3, M3 * (1.0 - 1e-9), Kn3) / C_D(Kn_of(1.0, M3) / Kn3, M3 * (1.0 + 1e-9), Kn3), 1.0,
                roundoff(1e-8));
}

TEST(SolidParticlesTest, SinghTerminalVelocityInARarefiedGas) {
    // Kn = 0.93: slip at the surface lowers the drag, and the particles settle more than twice as fast as Stokes's
    const double tau = 0.1, g = 1.0, density = 100.0, gamma = 1.4;
    const double d = diameter_for(tau, density), g_eff = g * (1.0 - 1.0 / density), c = std::sqrt(gamma);
    const double Kn = MU / (c * d) * std::sqrt(gamma * std::numbers::pi / 2.0);
    double v_t = tau * g_eff;
    for (int i = 0; i < 200; i++) {
        v_t = tau * g_eff / static_cast<double>(particles::singh_drag_factor(static_cast<rtype>(v_t * d / MU),
                                                                             static_cast<rtype>(v_t / c),
                                                                             static_cast<rtype>(Kn), 1.0_r, 1.4_r));
    }
    Solver solver;
    solver.set_distributed(false);
    solver.init(parse_toml(settling(tau, g, "singh", 600, 0.02)));
    solver.run();
    const std::vector<particles::Record> records = solver.get_particles()->gather();
    ASSERT_EQ(records.size(), 16u);
    for (const auto & r : records) EXPECT_NEAR(r.v[1], -v_t, roundoff(1e-10) * v_t);
    EXPECT_GT(v_t, 2.0 * tau * g_eff);
}

TEST(SolidParticlesTest, ABounceIsLocatedWithinTheStep) {
    // Under gravity alone (tau = 1e10), from (0.5, y0) at (v_x, v_y) a particle reaches the floor at the root t_c
    // of y0 + v_y t - g' t^2 / 2, g' = g (1 - rho / rho_p), leaves it at (e_t v_x, -e_n (v_y - g' t_c)) and moves
    // on ballistically
    const double e_n = 0.5, e_t = 0.8, y0 = 0.06, vx = 0.3, vy = -0.4, t = 0.5, g_p = 1.0, g = g_p * (1.0 - 1.0 / 1000.0);
    const std::string walls = "[[boundaries]]\nname = \"bottom\"\ntype = \"wall_adiabatic\"\n"
                              "[[boundaries]]\nname = \"top\"\ntype = \"wall_adiabatic\"\n";
    std::ostringstream keys;
    keys << "velocity = " << numbers(vx, vy, 0.0) << "\ngravity = " << numbers(0.0, -g_p, 0.0) << "\npoints = ["
         << numbers(0.5, y0, 0.25) << "]\n[[particles.walls]]\nzones = [\"bottom\"]\nrestitution = " << e_n
         << "\ntangential_restitution = " << e_t << "\n";
    Solver solver;
    solver.set_distributed(false);
    solver.init(parse_toml(solid(box(12, vec("0.0", "0.0", "0.0"), "x", walls, "n_steps = 50\ndt = 0.01\n", "", TENO4, "RK4"),
                                 1000.0, diameter_for(1e10, 1000.0), "stokes", keys.str())));
    solver.run();
    const double t_c = (vy + std::sqrt(vy * vy + 2.0 * g * y0)) / g, s = t - t_c;
    ASSERT_GT(std::fmod(t_c, 0.01), 0.002);  // well within a step
    const double up = -e_n * (vy - g * t_c);
    const std::vector<particles::Record> records = solver.get_particles()->gather();
    ASSERT_EQ(records.size(), 1u);
    EXPECT_NEAR(records[0].x[0], 0.5 + vx * t_c + e_t * vx * s, roundoff(1e-9));
    EXPECT_NEAR(records[0].x[1], up * s - 0.5 * g * s * s, roundoff(1e-9));
    EXPECT_NEAR(records[0].v[0], e_t * vx, roundoff(1e-9));
    EXPECT_NEAR(records[0].v[1], up - g * s, roundoff(1e-9));
}
