/**
 * @file particle_lagrangian_test.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief [[particles.autocorrelation]] and [[particles.pairs]]: exact pair separation and single-particle
 *        displacements across a vortex sheet and periodic sides, the autocorrelation and the single-particle and
 *        pair dispersion of solid-body rotation, bit for bit on any rank count and across restarts.
 * @version 0.1
 * @date 2026-12-08
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "comm.h"
#include "mpi_compare.h"
#include "particle_lagrangian.h"
#include "scratch.h"
#include "solver.h"
#include "test_fixtures.h"

namespace {

const std::string PHYSICS = "[physics]\ntype = \"euler\"\ngamma = 1.4\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\n";

std::string numbers(double x, double y, double z) {
    std::ostringstream s;
    s.precision(17);
    s << "[" << x << ", " << y;
    if (N_DIM == 3) s << ", " << z;
    s << "]";
    return s.str();
}

/** @brief The rows of a CSV file after its header, without its comment lines. */
std::vector<std::string> lines(const std::string & file) {
    std::ifstream in(file);
    std::vector<std::string> out;
    std::string line;
    bool header = true;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        if (!header) out.push_back(line);
        header = false;
    }
    return out;
}

std::vector<std::vector<double>> rows(const std::string & file) {
    std::vector<std::vector<double>> out;
    for (const std::string & line : lines(file)) {
        std::vector<double> r;
        std::stringstream s(line);
        std::string cell;
        while (std::getline(s, cell, ',')) r.push_back(std::stod(cell));
        out.push_back(r);
    }
    return out;
}

/**
 * @brief Two layers, u = -1/2 below y = 1/2 and 1/2 above, in the unit box of 12^2 cells (z: 6 cells over 0.5),
 *        periodic in every direction: the vortex sheets at y = 0 and 1/2 are exactly steady, and with MUSCL the
 *        tracers two cells or more from them move at exactly +-1/2. 4 x 4 tracers 0.2 apart in [0.2, 0.8]^2, a
 *        pair entry every 5 steps.
 */
std::string sheets(const std::string & file, uint64_t n_steps = 40, const std::string & extra = "") {
    std::ostringstream s;
    s.precision(17);
    s << "[run]\nn_steps = " << n_steps << "\ndt = 0.01\n[mesh]\ntype = \"cartesian\"\nNx = 12\nNy = 12\nLx = 1.0\nLy = 1.0\n";
    if (N_DIM == 3) s << "Nz = 6\nLz = 0.5\n";
    s << periodic_sides(N_DIM == 3 ? "xyz" : "xy")
      << "[initialize]\ntype = \"analytical\"\nrho = \"1.0\"\nu = [\"y < 0.5 ? -0.5 : 0.5\", \"0.0\""
      << (N_DIM == 3 ? ", \"0.0\"" : "") << "]\np = \"1.0\"\n"
      << "[numerics]\nriemann_solver = \"HLLC\"\ntime_integrator = \"RK4\"\n[numerics.face_reconstruction]\n"
      << "type = \"MUSCL\"\n" << PHYSICS << "[output]\ncheck_interval = 1000000\n"
      << "[particles]\ntype = \"tracer\"\n[particles.lattice]\nlo = " << numbers(0.2, 0.2, 0.25)
      << "\nhi = " << numbers(0.8, 0.8, 0.25) << "\nn = " << (N_DIM == 3 ? "[4, 4, 1]" : "[4, 4]") << "\n"
      << "[[particles.pairs]]\nname = \"near\"\nseparation = [0.19, 0.21]\ninterval = 5\nfile = \"" << file << "\"\n"
      << extra;
    return s.str();
}

constexpr double OMEGA = 0.2;
const std::string LINEAR_FIT = "type = \"MUSCL\"\n";

/**
 * @brief Solid-body rotation u = Omega (-y, x) in the annulus 0.2 < r < 1 between slip walls (3D: extruded,
 *        periodic in z), the pressure balancing it; 6 x 6 tracers 0.05 apart in [0.3, 0.55]^2, an autocorrelation
 *        and a pair entry (the lattice's neighbors) every 4 steps from t = start.
 */
std::string rotation(const std::string & dir, const std::string & name, uint64_t n_steps, const std::string & init = "",
                     const std::string & extra = "", const std::string & recon = "type = \"TENO\"\norder = 4\n") {
    std::ostringstream s;
    s.precision(17);
    s << "[run]\nn_steps = " << n_steps << "\ndt = 0.025\n"
      << "[mesh]\ntype = \"annulus\"\nNtheta = 32\nNr = 10\nr_inner = 0.2\nr_outer = 1.0\n"
      << (N_DIM == 3 ? "Nz = 3\nLz = 0.3\n[[periodic]]\nzones = [\"back\", \"front\"]\n" : "")
      << "[initialize]\n"
      << (init.empty() ? "type = \"analytical\"\nrho = \"1.0\"\nu = [\"-0.2 * y\", \"0.2 * x\"" +
                             std::string(N_DIM == 3 ? ", \"0.0\"" : "") + "]\np = \"1 / 1.4 + 0.02 * (x^2 + y^2)\"\n"
                       : init)
      << "[[boundaries]]\nname = \"inner\"\ntype = \"symmetry\"\n[[boundaries]]\nname = \"outer\"\ntype = \"symmetry\"\n"
      << "[numerics]\nriemann_solver = \"HLLC\"\ntime_integrator = \"RK4\"\n[numerics.face_reconstruction]\n"
      << recon << PHYSICS << "[output]\ncheck_interval = 1000000\n"
      << "[particles]\ntype = \"tracer\"\n[particles.lattice]\nlo = " << numbers(0.3, 0.3, 0.15)
      << "\nhi = " << numbers(0.55, 0.55, 0.15) << "\nn = " << (N_DIM == 3 ? "[6, 6, 1]" : "[6, 6]") << "\n"
      << "[[particles.autocorrelation]]\nname = \"v\"\nstart = 0.5\ninterval = 4\nfile = \"" << dir << "/" << name
      << "_v.csv\"\n"
      << "[[particles.pairs]]\nname = \"near\"\nseparation = [0.045, 0.055]\nstart = 0.5\ninterval = 4\nfile = \""
      << dir << "/" << name << "_pairs.csv\"\n" << extra;
    return s.str();
}

} // namespace

TEST(ParticleLagrangianTest, NearestImageIsTheShortestSeparationAcrossPeriodicSides) {
    std::vector<std::array<double, N_DIM>> T(N_DIM == 3 ? 2 : 1);
    T[0][0] = 1.0;
    if constexpr (N_DIM == 3) T[1][2] = 0.5;
    std::array<double, N_DIM> r{};
    r[0] = 0.8;
    r[1] = 0.3;
    if constexpr (N_DIM == 3) r[2] = -0.4;
    const auto s = particles::nearest_image(r, T);
    EXPECT_DOUBLE_EQ(s[0], 0.8 - 1.0);
    EXPECT_EQ(s[1], 0.3);
    if constexpr (N_DIM == 3) EXPECT_DOUBLE_EQ(s[2], -0.4 + 0.5);
    r[0] = 0.4;
    EXPECT_EQ(particles::nearest_image(r, {})[0], 0.4);
    EXPECT_EQ(particles::nearest_image(r, T)[0], 0.4);
}

TEST(ParticleLagrangianTest, PairsAcrossAVortexSheetSeparateExactlyAcrossPeriodicSides) {
    // Of the 24 pairs of neighbors h = 0.2 apart, the 4 across the sheet at y = 1/2 separate as r = (t, h) (the
    // layers slide at a relative speed of 1); the others keep theirs, every tracer crossing the periodic sides
    // in x. So R2 = h^2 + t^2 / 6, DR2 = tau^2 / 6, R2_X = h^2 / 2 + t^2 / 6 and R2_Y = h^2 / 2, with tau the
    // time since the origin, the first row (t0 = 0.05)
    const double h = 0.2;
    const std::string file = (rank_scratch_dir() / "mallard_particle_pairs_sheets.csv").string();
    auto check = [&](const Solver &) {
        if (!comm::is_root()) return;
        const auto r = rows(file);
        ASSERT_EQ(r.size(), 8u);  // steps 5 to 40
        for (size_t k = 0; k < r.size(); k++) {
            const double t = 0.05 * static_cast<double>(k + 1), tau = t - 0.05;
            ASSERT_EQ(r[k].size(), 6u + N_DIM);
            EXPECT_EQ(r[k][0], 5.0 * static_cast<double>(k + 1));
            EXPECT_NEAR(r[k][1], t, 1e-15);
            EXPECT_NEAR(r[k][2], tau, 1e-15);
            EXPECT_EQ(r[k][3], 24.0);
            EXPECT_NEAR(r[k][4], h * h + t * t / 6.0, roundoff(1e-15)) << "tau " << tau;
            EXPECT_NEAR(r[k][5], tau * tau / 6.0, roundoff(1e-15)) << "tau " << tau;
            EXPECT_NEAR(r[k][6], h * h / 2.0 + t * t / 6.0, roundoff(1e-15)) << "tau " << tau;
            EXPECT_NEAR(r[k][7], h * h / 2.0, roundoff(1e-15)) << "tau " << tau;
            if constexpr (N_DIM == 3) EXPECT_EQ(r[k][8], 0.0);
        }
    };
    if (comm::size() == 1) {
        expect_matches_serial_with_and_without_step_graphs(sheets(file), check);
    } else {
        expect_matches_serial(sheets(file), check);
    }
}

TEST(ParticleLagrangianTest, DisplacementsAcrossPeriodicSidesAreExactPastHalfThePeriod) {
    // Every tracer moves at +-1/2 in x, 8 each way, crossing the periodic sides: by the last row (tau = 1.4) each
    // has moved 0.7, more than half the box, so only displacements summed row by row give X2 = X2_X = tau^2 / 4,
    // X2_Y = 0 and DX_X = 0; the velocities keep their covariance, C_XX = 1/4 and RHO = 1
    const std::string dir = (scratch_dir() / "mallard_particle_dispersion_sheets").string();
    const auto input = [&](const std::string & name) {
        return sheets(dir + "/" + name + "_pairs.csv", 150,
                      "[[particles.autocorrelation]]\nname = \"v\"\ninterval = 10\nfile = \"" + dir + "/" + name +
                          "_v.csv\"\n");
    };
    Solver run;
    run.init(parse_toml(input("run")));
    run.run();
    comm::barrier();
    if (!comm::is_root()) return;
    const auto r = rows(dir + "/run_v.csv");
    ASSERT_EQ(r.size(), 15u);  // steps 10 to 150
    for (size_t k = 0; k < r.size(); k++) {
        const double tau = 0.1 * static_cast<double>(k);
        ASSERT_EQ(r[k].size(), 6u + 3 * N_DIM);
        EXPECT_NEAR(r[k][2], tau, 1e-14);
        EXPECT_EQ(r[k][3], 16.0);
        EXPECT_NEAR(r[k][4], 0.25, roundoff(1e-15));
        EXPECT_NEAR(r[k][4 + N_DIM], 1.0, roundoff(1e-15));
        EXPECT_NEAR(r[k][5 + N_DIM], tau * tau / 4.0, roundoff(1e-13)) << "tau " << tau;
        EXPECT_NEAR(r[k][6 + N_DIM], tau * tau / 4.0, roundoff(1e-13)) << "tau " << tau;
        for (size_t d = 1; d < N_DIM; d++) EXPECT_EQ(r[k][6 + N_DIM + d], 0.0) << "tau " << tau;
        for (size_t d = 0; d < N_DIM; d++) EXPECT_NEAR(r[k][6 + 2 * N_DIM + d], 0.0, roundoff(1e-14)) << "tau " << tau;
    }
    if (comm::size() == 1) return;
    Solver serial;
    serial.set_distributed(false);
    serial.init(parse_toml(input("serial")));
    serial.run();
    EXPECT_EQ(lines(dir + "/run_v.csv"), lines(dir + "/serial_v.csv"));
}

TEST(ParticleLagrangianTest, SolidBodyRotationTurnsTheAutocorrelationAndPairsByOmegaTau) {
    // A rigid rotation turns every velocity, position and separation by Omega tau: RHO = cos(Omega tau),
    // X2 = 2 <r^2> (1 - cos(Omega tau)), R2 = h^2 and DR2 = 2 h^2 (1 - cos(Omega tau)); the rotation is steady
    // to the scheme's error at this resolution
    const std::string dir = rank_scratch_dir().string();
    Solver solver;
    solver.set_distributed(false);
    solver.init(parse_toml(rotation(dir, "rotation", 320)));
    solver.run();
    if (!comm::is_root()) return;
    const auto v = rows(dir + "/rotation_v.csv");
    const auto p = rows(dir + "/rotation_pairs.csv");
    ASSERT_EQ(v.size(), 76u);  // steps 20 (t = 0.5) to 320
    ASSERT_EQ(p.size(), v.size());
    const double h = 0.05;
    double r2 = 0.0;  // <r^2> of the 6 x 6 lattice
    for (int i = 0; i < 6; i++) {
        for (int j = 0; j < 6; j++) r2 += (std::pow(0.3 + 0.05 * i, 2) + std::pow(0.3 + 0.05 * j, 2)) / 36.0;
    }
    for (size_t k = 0; k < v.size(); k++) {
        const double tau = v[k][2];
        EXPECT_NEAR(tau, 0.1 * static_cast<double>(k), 1e-12);
        EXPECT_EQ(v[k][3], 36.0);
        EXPECT_NEAR(v[k][4 + N_DIM], std::cos(OMEGA * tau), 2e-3) << "tau " << tau;
        EXPECT_NEAR(v[k][5 + N_DIM], 2.0 * r2 * (1.0 - std::cos(OMEGA * tau)), 2e-3 * r2) << "tau " << tau;
        EXPECT_EQ(p[k][3], 60.0);  // 2 x 6 x 5 neighbors
        EXPECT_NEAR(p[k][4], h * h, 4e-3 * h * h) << "tau " << tau;
        EXPECT_NEAR(p[k][5], 2.0 * h * h * (1.0 - std::cos(OMEGA * tau)), 2e-3 * h * h) << "tau " << tau;
    }
    EXPECT_LT(v.back()[4 + N_DIM], 0.1);  // turned past 84 degrees
}

TEST(ParticleLagrangianTest, RowsAreBitwiseTheSameOnAnyRankCount) {
    if (comm::size() == 1) GTEST_SKIP() << "compares distributed runs with serial ones";
    const std::string dir = (scratch_dir() / "mallard_particle_lagrangian_ranks").string();
    Solver distributed;
    distributed.init(parse_toml(rotation(dir, "distributed", 80, "", "", LINEAR_FIT)));
    distributed.run();
    comm::barrier();
    if (!comm::is_root()) return;
    Solver serial;
    serial.set_distributed(false);
    serial.init(parse_toml(rotation(dir, "serial", 80, "", "", LINEAR_FIT)));
    serial.run();
    for (const std::string entry : {"_v.csv", "_pairs.csv"}) {
        const auto a = lines(dir + "/distributed" + entry);
        EXPECT_EQ(a.size(), 16u) << entry;
        EXPECT_EQ(a, lines(dir + "/serial" + entry)) << entry;
    }
}

TEST(ParticleLagrangianTest, ARestartContinuesTheRowsOfTheUninterruptedRun) {
    // The restart at step 40 is after both origins (step 20): restart files carry them
    const std::string dir = (scratch_dir() / "mallard_particle_lagrangian_restart").string();
    const std::string writer = "[[write_data]]\nprefix = \"" + dir + "/restart\"\nformat = \"restart\"\ninterval = 40\n";
    Solver straight;
    straight.init(parse_toml(rotation(dir, "straight", 80, "", "", LINEAR_FIT)));
    straight.run();
    Solver first;
    first.init(parse_toml(rotation(dir, "continued", 40, "", writer, LINEAR_FIT)));
    first.run();
    comm::barrier();
    Solver second;
    second.init(parse_toml(rotation(dir, "continued", 80,
                                    "type = \"restart\"\nfile = \"" + dir + "/restart_000040.restart\"\n", "", LINEAR_FIT)));
    second.run();
    comm::barrier();
    if (!comm::is_root()) return;
    for (const std::string entry : {"_v.csv", "_pairs.csv"}) {
        const auto a = lines(dir + "/straight" + entry);
        EXPECT_EQ(a.size(), 16u) << entry;
        EXPECT_EQ(lines(dir + "/continued" + entry), a) << entry;
    }
}

TEST(ParticleLagrangianTest, InputErrorsNameTheKey) {
    auto error = [](const std::string & input) {
        try {
            Solver solver;
            solver.set_distributed(false);
            solver.init(parse_toml(input));
        } catch (const InputError & e) {
            return std::string(e.what());
        }
        return std::string();
    };
    const std::string file = (rank_scratch_dir() / "mallard_particle_pairs_errors.csv").string();
    std::string input = sheets(file);
    const std::string band = "separation = [0.19, 0.21]";
    std::string reversed = input;
    reversed.replace(reversed.find(band), band.size(), "separation = [0.16, 0.14]");
    const std::string message = error(reversed);
    EXPECT_NE(message.find("particles.pairs[0].separation"), std::string::npos) << message;
    std::string twice = input + "[[particles.pairs]]\nname = \"near\"\nseparation = [0.1, 0.2]\n";
    EXPECT_NE(error(twice).find("names two entries"), std::string::npos) << error(twice);
    // A quarter annulus joined through its rotation
    std::ostringstream sector;
    sector << "[run]\nn_steps = 1\ndt = 0.01\n"
           << "[mesh]\ntype = \"annulus\"\nNtheta = 12\nNr = 6\nNz = 3\nr_inner = 1.0\nr_outer = 2.0\nLz = 0.6\n"
           << "angle = 90.0\n[[periodic]]\nzones = [\"start\", \"end\"]\n"
           << (N_DIM == 3 ? "[[periodic]]\nzones = [\"back\", \"front\"]\n" : "")
           << "[initialize]\ntype = \"constant\"\nu = " << numbers(0.0, 0.0, 0.0) << "\np = 1.0\nT = 1.0\n"
           << "[[boundaries]]\nname = \"inner\"\ntype = \"symmetry\"\n[[boundaries]]\nname = \"outer\"\n"
           << "type = \"symmetry\"\n[numerics]\nriemann_solver = \"HLLC\"\ntime_integrator = \"RK4\"\n"
           << "[numerics.face_reconstruction]\ntype = \"MUSCL\"\n" << PHYSICS
           << "[output]\ncheck_interval = 1000000\n[particles]\ntype = \"tracer\"\npoints = ["
           << numbers(1.2, 0.5, 0.3) << ", " << numbers(1.25, 0.5, 0.3) << "]\n"
           << "[[particles.pairs]]\nname = \"p\"\nseparation = [0.0, 0.1]\nfile = \"" << file << "\"\n";
    const std::string rotational = error(sector.str());
    EXPECT_NE(rotational.find("rotational periodic"), std::string::npos) << rotational;
}
