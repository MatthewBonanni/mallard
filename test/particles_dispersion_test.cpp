/**
 * @file particles_dispersion_test.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Tests of the LES subgrid dispersion of tracers: the step's exact
 *        Ornstein-Uhlenbeck statistics, the spreading of a cloud in Couette
 *        flow against the model's variance, the undispersed particles left
 *        bit for bit as without the model, rank-count, step-graph and restart
 *        independence, and the input errors.
 * @version 0.1
 * @date 2026-12-08
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include <gtest/gtest.h>

#include <cmath>
#include <sstream>
#include <string>
#include <vector>

#include "comm.h"
#include "mpi_compare.h"
#include "particle_dispersion.h"
#include "particles.h"
#include "scratch.h"
#include "solver.h"
#include "test_fixtures.h"

namespace {

using particles::SubgridDispersion;

/** @brief Variances of the displacement and the velocity, and their covariance, after t of a process started at rest. */
struct Moments {
    double xx, uu, xu;
};

Moments exact_moments(const double sigma2, const double T, const double t) {
    const double a = std::exp(-t / T);
    return {sigma2 * T * T * (2.0 * t / T - 3.0 + 4.0 * a - a * a), sigma2 * (1.0 - a * a), sigma2 * T * (1.0 - a) * (1.0 - a)};
}

/** @brief Sample moments over every particle and component. */
Moments sample_moments(const std::vector<double> & x, const std::vector<double> & u) {
    Moments m{0.0, 0.0, 0.0};
    for (size_t k = 0; k < x.size(); k++) {
        m.xx += x[k] * x[k];
        m.uu += u[k] * u[k];
        m.xu += x[k] * u[k];
    }
    const double n = static_cast<double>(x.size());
    return {m.xx / n, m.uu / n, m.xu / n};
}

std::string numbers(double x, double y, double z) {
    std::ostringstream s;
    s.precision(17);
    s << "[" << x << ", " << y;
    if (N_DIM == 3) s << ", " << z;
    s << "]";
    return s.str();
}

/** @brief Couette flow's wall speeds, Smagorinsky constant and cells per unit length. */
constexpr double U = 0.2, C_S = 0.17, CELLS = 16.0;

/** @brief Where the injector releases its tracers: a cell center by the centerline. */
constexpr double X0 = 4.5 / CELLS, Y0 = 8.5 / CELLS, Z0 = 2.5 / CELLS;

/**
 * @brief LES of Couette flow in a unit box of 16 cells per side (4 along z, 0.25 long), walls at y = 0 and 1 moving
 *        at -U and U, periodic along x and z: the Smagorinsky eddy viscosity (C_S Delta)^2 2U is uniform. Tracers
 *        with the given [particles] keys.
 */
std::string couette(const std::string & run, const std::string & particles) {
    std::ostringstream s;
    s.precision(17);
    s << "[run]\n" << run << "[mesh]\ntype = \"cartesian\"\nNx = 16\nNy = 16\nLx = 1.0\nLy = 1.0\n";
    if (N_DIM == 3) s << "Nz = 4\nLz = 0.25\n";
    s << periodic_sides(N_DIM == 3 ? "xz" : "x")
      << "[[boundaries]]\nname = \"bottom\"\ntype = \"wall_isothermal\"\nT = 1.0\nu = " << numbers(-U, 0.0, 0.0) << "\n"
      << "[[boundaries]]\nname = \"top\"\ntype = \"wall_isothermal\"\nT = 1.0\nu = " << numbers(U, 0.0, 0.0) << "\n"
      << "[initialize]\ntype = \"analytical\"\nrho = \"1.0\"\np = \"1.0\"\nu = [\"" << U << " * (2 * y - 1)\", \"0\""
      << (N_DIM == 3 ? ", \"0\"" : "") << "]\n"
      << "[numerics]\nriemann_solver = \"HLLC\"\ntime_integrator = \"RK4\"\n"
      << "[numerics.face_reconstruction]\ntype = \"MUSCL\"\n"
      << "[physics]\ntype = \"navier_stokes\"\nunits = \"nondimensional\"\nmu = 1e-3\ngamma = 1.4\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\n"
      << "[les]\nmodel = \"smagorinsky\"\nC = " << C_S << "\n"
      << "[output]\ncheck_interval = 1000000\n"
      << "[particles]\ntype = \"tracer\"\n" << particles;
    return s.str();
}

/** @brief An injector releasing n tracers with subgrid dispersion at once at the center of the box. */
std::string dispersed_burst(const uint32_t n) {
    return "[[particles.injectors]]\nname = \"burst\"\npoint = " + numbers(X0, Y0, Z0) + "\ncount = " +
           std::to_string(n) + "\nsubgrid_dispersion = true\n";
}

std::vector<particles::Record> run_particles(const std::string & input) {
    Solver solver;
    solver.init(parse_toml(input));
    solver.run();
    return solver.get_particles()->gather();
}

void expect_same_particles(const std::vector<particles::Record> & a, const std::vector<particles::Record> & b) {
    ASSERT_EQ(a.size(), b.size());
    for (size_t k = 0; k < a.size(); k++) {
        ASSERT_EQ(a[k].id, b[k].id);
        for (size_t i = 0; i < N_DIM; i++) EXPECT_EQ(a[k].x[i], b[k].x[i]) << "particle " << a[k].id;
    }
}

} // namespace

TEST(SubgridDispersionTest, StepsSampleTheExactOrnsteinUhlenbeckProcess) {
    // From rest, the displacement and subgrid velocity of 20,000 particles: 1,000 steps of T / 1000 (the series of
    // the step's variance), then steps of 0.3 T and 3 T (its closed form), against the process's exact moments
    const SubgridDispersion model{.seed = 7, .Sc_t = 0.9};
    const double nu_t = 2e-3, delta = 0.05;
    double sigma2, T;
    model.scales(nu_t, delta, sigma2, T);
    ASSERT_NEAR(sigma2 * T, nu_t / 0.9, 1e-15);  // diffuses as the LES's subgrid scalar flux
    const uint64_t n = 20000;
    std::vector<double> x(N_DIM * n, 0.0), u(N_DIM * n, 0.0);
    uint64_t draw = 0;
    double t = 0.0;
    const auto advance = [&](const double h, const int steps) {
        for (int k = 0; k < steps; k++, draw++) {
            for (uint64_t p = 0; p < n; p++) {
                double z[2 * N_DIM], u1[N_DIM], dx[N_DIM];
                model.normals(p, draw, z);
                SubgridDispersion::advance(sigma2, T, h, &u[N_DIM * p], z, u1, dx);
                for (uint32_t i = 0; i < N_DIM; i++) {
                    x[N_DIM * p + i] += dx[i];
                    u[N_DIM * p + i] = u1[i];
                }
            }
            t += h;
        }
    };
    // Sampling error of a variance of N_DIM n samples: sqrt(2 / (N_DIM n)), under 1%
    const auto check = [&](const char * when) {
        const Moments exact = exact_moments(sigma2, T, t), sampled = sample_moments(x, u);
        EXPECT_NEAR(sampled.xx / exact.xx, 1.0, 0.04) << when;
        EXPECT_NEAR(sampled.uu / exact.uu, 1.0, 0.04) << when;
        EXPECT_NEAR(sampled.xu / exact.xu, 1.0, 0.05) << when;
    };
    advance(T / 1000.0, 1000);
    check("at t = T, in steps of T / 1000");
    advance(0.3 * T, 10);
    advance(3.0 * T, 3);
    check("at t = 13 T, in steps of 0.3 T and 3 T");
    // Far beyond T the cloud spreads as diffusion of D = nu_t / Sc_t: 2 D t less the start's lag 3 sigma^2 T^2
    EXPECT_NEAR(exact_moments(sigma2, T, t).xx / (2.0 * nu_t / 0.9 * t - 3.0 * sigma2 * T * T), 1.0, 1e-5);
}

TEST(SubgridDispersionTest, ACloudInCouetteFlowSpreadsAsTheModelPredicts) {
    // 4,000 dispersed tracers from one point by the centerline; across the flow (y) their spread is the model's of
    // the uniform eddy viscosity alone. 20 seeds without dispersion stay together.
    const double dt = 0.02;
    const int steps = 300;
    std::string seeds = "points = [";
    for (int k = 0; k < 20; k++) seeds += (k ? ", " : "") + numbers(X0 + 0.5, Y0, Z0);
    seeds += "]\n";
    const auto records = run_particles(couette("n_steps = " + std::to_string(steps) + "\ndt = 0.02\n", seeds + dispersed_burst(4000)));
    ASSERT_EQ(records.size(), 4020u);
    const double delta = 1.0 / CELLS, nu_t = C_S * C_S * delta * delta * 2.0 * U;
    double sigma2, T;
    SubgridDispersion{.seed = 0, .Sc_t = 0.9}.scales(nu_t, delta, sigma2, T);
    const double t = dt * steps;
    ASSERT_GT(t, 3.0 * T);
    double mean = 0.0, var = 0.0;
    uint64_t n = 0;
    for (const auto & r : records) {
        if (r.id < 20) {
            for (uint32_t i = 0; i < N_DIM; i++) EXPECT_EQ(r.x[i], records.front().x[i]) << "seed " << r.id;
            continue;
        }
        mean += r.x[1] - Y0;
        var += (r.x[1] - Y0) * (r.x[1] - Y0);
        n++;
    }
    mean /= static_cast<double>(n);
    var /= static_cast<double>(n);
    const double expected = exact_moments(sigma2, T, t).xx;
    // Sampling error of the variance of 4,000 samples: 2.2%
    EXPECT_NEAR(var / expected, 1.0, 0.08);
    EXPECT_LT(std::abs(mean), 4.0 * std::sqrt(expected / static_cast<double>(n)));
}

TEST(SubgridDispersionTest, ParticlesWithoutItMoveBitForBitAsInARunWithoutTheModel) {
    // A lattice of seeds across the shear, in a run with no subgrid dispersion and in one with a dispersed injector
    const std::string run = "n_steps = 40\ndt = 0.02\n";
    const std::string lattice = "[particles.lattice]\nlo = " + numbers(0.1, 0.1, 0.05) + "\nhi = " + numbers(0.9, 0.9, 0.2) +
                                "\nn = [5, 7" + std::string(N_DIM == 3 ? ", 2" : "") + "]\n";
    const auto plain = run_particles(couette(run, lattice));
    auto mixed = run_particles(couette(run, dispersed_burst(100) + lattice));
    ASSERT_EQ(mixed.size(), plain.size() + 100);
    mixed.resize(plain.size());  // the seeds come first, by id
    expect_same_particles(mixed, plain);
    // The seeds moved with the shear
    EXPECT_GT(std::abs(plain.front().x[0] - 0.1), 0.01);
}

TEST(SubgridDispersionTest, DispersedTracersAreBitwiseIndependentOfRanksAndStepGraphs) {
    const std::string input = couette("n_steps = 30\ndt = 0.02\n", dispersed_burst(300));
    std::vector<std::vector<particles::Record>> runs;
    const auto keep = [&](const Solver & s) { runs.push_back(s.get_particles()->gather()); };
    if (comm::size() == 1) {
        expect_matches_serial_with_and_without_step_graphs(input, keep);
    } else {
        expect_matches_serial(input, keep);
    }
    Solver serial;
    serial.set_distributed(false);
    serial.init(parse_toml(input));
    serial.run();
    const std::vector<particles::Record> reference = serial.get_particles()->gather();
    ASSERT_EQ(reference.size(), 300u);
    EXPECT_NE(reference.front().x[1], reference.back().x[1]);
    for (const auto & run : runs) expect_same_particles(run, reference);
}

TEST(SubgridDispersionTest, ARestartedRunContinuesTheSubgridVelocitiesAndRandomNumbers) {
    const std::string dir = (scratch_dir() / "mallard_particles_dispersion_restart").string();
    const std::string writer = "[[write_data]]\nprefix = \"" + dir + "/restart\"\nformat = \"restart\"\ninterval = 15\n";
    const auto expected = run_particles(couette("n_steps = 30\ndt = 0.02\n", dispersed_burst(200)));
    Solver first;
    first.init(parse_toml(couette("n_steps = 15\ndt = 0.02\n", dispersed_burst(200)) + writer));
    first.run();
    comm::barrier();
    if (!comm::is_root()) return;
    Solver second;
    second.set_distributed(false);
    std::string input = couette("n_steps = 30\ndt = 0.02\n", dispersed_burst(200));
    const size_t at = input.find("type = \"analytical\"");
    ASSERT_NE(at, std::string::npos);
    input.replace(at, input.find("[numerics]") - at, "type = \"restart\"\nfile = \"" + dir + "/restart_000015.restart\"\n");
    second.init(parse_toml(input));
    second.run();
    expect_same_particles(second.get_particles()->gather(), expected);
}

TEST(SubgridDispersionTest, InputErrors) {
    const auto error = [](const std::string & input) -> std::string {
        try {
            Solver solver;
            solver.init(parse_toml(input));
        } catch (const InputError & e) {
            return e.what();
        }
        return "";
    };
    const std::string run = "n_steps = 1\ndt = 0.02\n";
    std::string no_les = couette(run, "subgrid_dispersion = true\npoints = [" + numbers(0.5, 0.5, 0.1) + "]\n");
    no_les.erase(no_les.find("[les]"), no_les.find("[output]") - no_les.find("[les]"));
    EXPECT_NE(error(no_les).find("needs an explicit subgrid model"), std::string::npos);
    std::string solid = couette(run, "density = 1e3\ndiameter = 1e-3\n" + dispersed_burst(10));
    solid.replace(solid.find("type = \"tracer\""), 15, "type = \"solid\"");
    const std::string message = error(solid);
    EXPECT_NE(message.find("is for tracers"), std::string::npos) << message;
    EXPECT_NE(message.find("injectors[0].subgrid_dispersion"), std::string::npos) << message;
}
