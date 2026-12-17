/**
 * @file particles_volume_filter_test.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Tests of the volume-filtered gas of dense suspensions ([particles]
 *        volume_filtered): a gas at rest stays at rest in a non-uniform
 *        particle field, a shock through a frozen particle layer gives the
 *        quasi-1D nozzle solution of its area change alpha, converging under
 *        refinement at a fixed deposition width, the gas mass of moving
 *        particles' cells is kept, and runs are bitwise independent of the
 *        rank count and step graphs.
 * @version 0.1
 * @date 2026-12-16
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <sstream>
#include <string>
#include <vector>

#include "check.h"
#include "comm.h"
#include "diagnostic_code.h"
#include "mpi_compare.h"
#include "particles.h"
#include "solver.h"
#include "test_fixtures.h"

namespace {

constexpr double GAMMA = 1.4;
constexpr double PI = std::numbers::pi;

std::string numbers(double x, double y, double z) {
    std::ostringstream s;
    s.precision(17);
    s << "[" << x << ", " << y;
    if (N_DIM == 3) s << ", " << z;
    s << "]";
    return s.str();
}

/** @brief [particles] of heavy spheres of diameter d, weight w, filtered: the gas cannot move them in a run. */
std::string frozen(double d, double w, double width) {
    std::ostringstream s;
    s.precision(17);
    s << "[particles]\ntype = \"solid\"\ncoupling = \"two-way\"\nvolume_filtered = true\ndensity = 1e8\ndrag = \"stokes\"\n"
      << "velocity = " << numbers(0.0, 0.0, 0.0) << "\ndiameter = " << d << "\nweight = " << w
      << "\ndeposition_width = " << width << "\n";
    return s.str();
}

/** @brief Points of a deterministic generator, gathered toward (0.4, 0.55) of the unit box. */
std::string scattered(uint32_t n) {
    uint64_t state = 12345;
    const auto next = [&] {
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<double>(state >> 11) / 9007199254740992.0;
    };
    std::ostringstream s;
    s.precision(17);
    s << "points = [";
    for (uint32_t k = 0; k < n; k++) {
        const double r = 0.25 * std::sqrt(next()), a = 2.0 * PI * next();
        s << (k ? ", " : "") << numbers(0.4 + r * std::cos(a), 0.55 + r * std::sin(a), 0.1 + 0.3 * next());
    }
    s << "]\n";
    return s.str();
}

/** @brief The smallest gas fraction of the owned cells, of the last deposit. */
double smallest_gas_fraction(const Solver & solver) {
    const auto alpha = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), solver.get_particles()->gas_fraction());
    double low = 1.0;
    for (uint32_t c = 0; c < solver.get_mesh()->n_owned(); c++) low = std::min(low, static_cast<double>(alpha(c, 0)));
    return low;
}

} // namespace

TEST(VolumeFilterTest, GasAtRestStaysAtRestInANonUniformParticleField) {
    // The p grad(alpha) source is the sum of the faces' gas fractions times the area vectors the fluxes take, so it
    // cancels a uniform pressure's fluxes to round-off however alpha varies (a weak drag: the gas's explicit drag on
    // stiff particles would amplify that round-off)
    const uint32_t n = 16;
    const double d = 0.01;
    std::ostringstream s;
    s << "[run]\nn_steps = 20\ndt = 0.01\n[mesh]\ntype = \"cartesian\"\nNx = " << n << "\nNy = " << n
      << "\nLx = 1.0\nLy = 1.0\n";
    if (N_DIM == 3) s << "Nz = " << n / 2 << "\nLz = 0.5\n";
    s << periodic_sides(N_DIM == 3 ? "xyz" : "xy")
      << "[initialize]\ntype = \"analytical\"\nrho = \"1.0\"\nu = " << numbers(0.0, 0.0, 0.0) << "\np = \"1.0\"\n"
      << "[numerics]\nriemann_solver = \"HLLC\"\ntime_integrator = \"SSPRK3\"\n"
      << "[numerics.face_reconstruction]\ntype = \"TENO\"\norder = 4\n"
      << "[physics]\ntype = \"navier_stokes\"\nmu = 1e-4\ngamma = " << GAMMA
      << "\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\n[output]\ncheck_interval = 1000000\n"
      << frozen(d, (N_DIM == 3 ? 4e-4 : 1.2e-3) / (PI / 6.0 * d * d * d), 0.06) << scattered(60);
    Solver solver;
    solver.set_distributed(false);
    solver.init(parse_toml(s.str()));
    solver.run();
    solver.copy_device_to_host();
    ASSERT_LT(smallest_gas_fraction(solver), 0.75);  // far from uniform
    double u_max = 0.0, p_change = 0.0;
    for (uint32_t c = 0; c < solver.get_mesh()->n_owned(); c++) {
        const double rho = static_cast<double>(solver.h_conservatives(c, 0));
        double ke = 0.0;
        for (uint32_t i = 0; i < N_DIM; i++) {
            const double u = static_cast<double>(solver.h_conservatives(c, 1 + i)) / rho;
            u_max = std::max(u_max, std::abs(u));
            ke += 0.5 * rho * u * u;
        }
        const double p = (GAMMA - 1.0) * (static_cast<double>(solver.h_conservatives(c, N_DIM + 1)) - ke);
        p_change = std::max(p_change, std::abs(p - 1.0));
    }
    EXPECT_LT(u_max, roundoff(1e-12));
    EXPECT_LT(p_change, roundoff(1e-12));
}

namespace {

/**
 * @brief The quasi-1D solution of a shock of Mach number Ms, into gas at rest (rho = p = 1), meeting a step of
 *        the area from 1 to alpha: a reflected shock to state 2, the steady isentropic flow through the step to
 *        state 3, and a contact and a transmitted shock into the gas at rest, which share 3's p and u.
 */
struct NozzleShock {
    double p1, rho1, u1, p2, u2, p3, u3, S_r, S_t;

    /** @brief The velocity change across a shock or rarefaction from (rho_k, p_k) to p (Toro's f_K). */
    static double f(double p, double rho_k, double p_k) {
        if (p > p_k) {
            const double A = 2.0 / ((GAMMA + 1.0) * rho_k), B = (GAMMA - 1.0) / (GAMMA + 1.0) * p_k;
            return (p - p_k) * std::sqrt(A / (p + B));
        }
        const double a = std::sqrt(GAMMA * p_k / rho_k);
        return 2.0 * a / (GAMMA - 1.0) * (std::pow(p / p_k, (GAMMA - 1.0) / (2.0 * GAMMA)) - 1.0);
    }

    static double shocked_density(double p, double rho_k, double p_k) {
        const double r = p / p_k, m = (GAMMA - 1.0) / (GAMMA + 1.0);
        return rho_k * (r + m) / (m * r + 1.0);
    }

    template <typename F>
    static double bisect(double lo, double hi, F && g) {
        const bool rising = g(hi) > 0.0;
        for (int k = 0; k < 200; k++) {
            const double mid = 0.5 * (lo + hi);
            ((g(mid) > 0.0) == rising ? hi : lo) = mid;
        }
        return 0.5 * (lo + hi);
    }

    /** @brief State 3 from state 2 (p, rho, u) through the step to area alpha, subsonic. */
    static void through(double alpha, double p, double rho, double u, double & p_out, double & u_out) {
        const double K = p / std::pow(rho, GAMMA), m = rho * u, H = GAMMA / (GAMMA - 1.0) * p / rho + 0.5 * u * u;
        const auto g = [&](double r) {
            const double v = m / (alpha * r);
            return GAMMA / (GAMMA - 1.0) * K * std::pow(r, GAMMA - 1.0) + 0.5 * v * v - H;
        };
        const double sonic = std::pow(m * m / (alpha * alpha * GAMMA * K), 1.0 / (GAMMA + 1.0));
        const double stagnant = std::pow(H * (GAMMA - 1.0) / (GAMMA * K), 1.0 / (GAMMA - 1.0));
        if (!(g(sonic) < 0.0)) throw std::runtime_error("the step chokes the flow");
        const double r = bisect(sonic, stagnant, g);
        p_out = K * std::pow(r, GAMMA);
        u_out = m / (alpha * r);
    }

    NozzleShock(double Ms, double alpha) {
        const double c0 = std::sqrt(GAMMA);
        p1 = 1.0 + 2.0 * GAMMA / (GAMMA + 1.0) * (Ms * Ms - 1.0);
        rho1 = (GAMMA + 1.0) * Ms * Ms / ((GAMMA - 1.0) * Ms * Ms + 2.0);
        u1 = Ms * c0 * (1.0 - 1.0 / rho1);
        const auto mismatch = [&](double p) {
            double p_3, u_3;
            through(alpha, p, shocked_density(p, rho1, p1), u1 - f(p, rho1, p1), p_3, u_3);
            return u_3 - f(p_3, 1.0, 1.0);
        };
        p2 = bisect(1.2 * p1, 3.0 * p1, mismatch);
        u2 = u1 - f(p2, rho1, p1);
        through(alpha, p2, shocked_density(p2, rho1, p1), u2, p3, u3);
        const double rho2 = shocked_density(p2, rho1, p1), rho4 = shocked_density(p3, 1.0, 1.0);
        S_r = (rho2 * u2 - rho1 * u1) / (rho2 - rho1);
        S_t = rho4 * u3 / (rho4 - 1.0);
    }
};

constexpr double MACH = 1.5, PHI = 0.2, EDGE = 0.5, SHOCK = 0.25, WIDTH = 0.01, SIDE = 0.04;

/**
 * @brief A Mach 1.5 shock from x = 0.25 toward a frozen layer of particles of volume fraction 0.2 from x = 0.5 to
 *        the end wall at x = 1, in a channel of side 0.04 (periodic across) of nx square cells along it, until t.
 */
std::string layer(uint32_t nx, double t, const NozzleShock & q) {
    const uint32_t ny = nx / 25, px = 100, py = 4;
    const double d = 1e-3, area = (1.0 - EDGE) * (N_DIM == 3 ? SIDE * SIDE : SIDE);
    const double parcels = N_DIM == 3 ? px * py * py : px * py;
    const double weight = PHI * area / parcels / (PI / 6.0 * d * d * d);
    std::ostringstream s;
    s.precision(17);
    const auto left = [&](double inside, double outside) {
        std::ostringstream e;
        e.precision(17);
        e << "\"x < " << SHOCK << " ? " << inside << " : " << outside << "\"";
        return e.str();
    };
    s << "[run]\nt_stop = " << t << "\ncfl = 0.5\n[mesh]\ntype = \"cartesian\"\nNx = " << nx << "\nNy = " << ny
      << "\nLx = 1.0\nLy = " << SIDE << "\n";
    if (N_DIM == 3) s << "Nz = " << ny << "\nLz = " << SIDE << "\n";
    s << periodic_sides(N_DIM == 3 ? "yz" : "y") << "[[boundaries]]\nname = \"left\"\ntype = \"dirichlet\"\nrho = "
      << q.rho1 << "\nu = " << numbers(q.u1, 0.0, 0.0) << "\np = " << q.p1
      << "\n[[boundaries]]\nname = \"right\"\ntype = \"symmetry\"\n"
      << "[initialize]\ntype = \"analytical\"\nrho = " << left(q.rho1, 1.0) << "\nu = [" << left(q.u1, 0.0)
      << ", \"0.0\"" << (N_DIM == 3 ? ", \"0.0\"" : "") << "]\np = " << left(q.p1, 1.0) << "\n"
      << "[numerics]\nriemann_solver = \"HLLC\"\ntime_integrator = \"SSPRK3\"\n"
      << "[numerics.face_reconstruction]\ntype = \"TENO\"\norder = 5\n"
      << "[physics]\ntype = \"navier_stokes\"\nmu = 1e-10\ngamma = " << GAMMA
      << "\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\n[output]\ncheck_interval = 1000000\n"
      << frozen(d, weight, WIDTH) << "[particles.lattice]\nlo = "
      << numbers(EDGE + 0.5 * (1.0 - EDGE) / px, 0.125 * SIDE, 0.125 * SIDE) << "\nhi = "
      << numbers(1.0 - 0.5 * (1.0 - EDGE) / px, 0.875 * SIDE, 0.875 * SIDE) << "\nn = "
      << (N_DIM == 3 ? "[100, 4, 4]" : "[100, 4]") << "\n";
    return s.str();
}

/** @brief Means of p and u over the cells whose centers lie in [a, b] along x. */
struct Plateau {
    double p = 0.0, u = 0.0;
};

Plateau mean_over(const Solver & solver, double a, double b) {
    const Mesh & mesh = *solver.get_mesh();
    Plateau m;
    double n = 0.0;
    for (uint32_t c = 0; c < mesh.n_owned(); c++) {
        const double x = static_cast<double>(mesh.h_cell_coords(c, 0));
        if (x < a || x > b) continue;
        const double rho = static_cast<double>(solver.h_conservatives(c, 0));
        const double u = static_cast<double>(solver.h_conservatives(c, 1)) / rho;
        double ke = 0.0;
        for (uint32_t i = 0; i < N_DIM; i++) ke += 0.5 * std::pow(static_cast<double>(solver.h_conservatives(c, 1 + i)), 2) / rho;
        m.p += (GAMMA - 1.0) * (static_cast<double>(solver.h_conservatives(c, N_DIM + 1)) - ke);
        m.u += u;
        n += 1.0;
    }
    m.p /= n;
    m.u /= n;
    return m;
}

/** @brief The largest relative error of the plateaus either side of the layer's edge on nx cells. */
double layer_error(uint32_t nx, const NozzleShock & q) {
    const double t_hit = (EDGE - SHOCK) / (MACH * std::sqrt(GAMMA)), elapsed = 0.2;
    Solver solver;
    solver.set_distributed(false);
    solver.init(parse_toml(layer(nx, t_hit + elapsed, q)));
    solver.run();
    solver.copy_device_to_host();
    const auto alpha = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), solver.get_particles()->gas_fraction());
    for (uint32_t c = 0; c < solver.get_mesh()->n_owned(); c++) {
        const double x = static_cast<double>(solver.get_mesh()->h_cell_coords(c, 0));
        if (x > EDGE + 0.1 && x < 0.9) {
            EXPECT_NEAR(static_cast<double>(alpha(c, 0)), 1.0 - PHI, 1e-3) << x;
        }
    }
    // Clear of the shocks and of the edge, which the deposit spreads over a few widths
    const double margin = 0.03, edge = 4.0 * WIDTH;
    const Plateau upstream = mean_over(solver, EDGE + q.S_r * elapsed + margin, EDGE - edge);
    const Plateau downstream = mean_over(solver, EDGE + edge, EDGE + q.S_t * elapsed - margin);
    const double error = std::max({std::abs(upstream.p / q.p2 - 1.0), std::abs(upstream.u / q.u2 - 1.0),
                                   std::abs(downstream.p / q.p3 - 1.0), std::abs(downstream.u / q.u3 - 1.0)});
    return error;
}

} // namespace

TEST(VolumeFilterTest, ShockThroughAFrozenLayerGivesTheQuasi1DNozzleSolution) {
    // The layer is an area change of 1 - phi: the shock reflects off it as off a contraction, and the flow through
    // its edge is steady and isentropic once the waves leave. At a fixed deposition width the plateaus converge to
    // that solution as the mesh resolves the edge (sigma / h = 1, 2): in 2D 5e-4, then 1e-4, about where the
    // transients that remain at that time take over (8e-5 on 400 cells); in 3D, whose finer mesh would take minutes,
    // 2e-3 on the coarse one
    const NozzleShock q(MACH, 1.0 - PHI);
    ASSERT_GT(q.p2, 1.1 * q.p1);  // a reflection the dilute equations do not have
    const double coarse = layer_error(100, q);
    if (N_DIM == 3) {
        EXPECT_LT(coarse, 3e-3);
        return;
    }
    const double medium = layer_error(200, q);
    EXPECT_LT(medium, 0.5 * coarse);
    EXPECT_LT(medium, 1.5e-4);
}

namespace {

/** @brief Particles thrown through the gas at rest of a periodic box, filtered. */
std::string thrown(uint32_t n_steps) {
    const double d = 0.01;
    std::ostringstream s;
    s.precision(17);
    s << "[run]\nn_steps = " << n_steps << "\ndt = 0.005\n[mesh]\ntype = \"cartesian\"\nNx = 12\nNy = 12\nLx = 1.0\nLy = 1.0\n";
    if (N_DIM == 3) s << "Nz = 6\nLz = 0.5\n";
    s << periodic_sides(N_DIM == 3 ? "xyz" : "xy")
      << "[initialize]\ntype = \"analytical\"\nrho = \"1.0\"\nu = " << numbers(0.0, 0.0, 0.0) << "\np = \"1.0\"\n"
      << "[numerics]\nriemann_solver = \"HLLC\"\ntime_integrator = \"SSPRK3\"\n"
      << "[numerics.face_reconstruction]\ntype = \"TENO\"\norder = 4\n"
      << "[physics]\ntype = \"navier_stokes\"\nmu = 0.01\ngamma = " << GAMMA
      << "\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\n[output]\ncheck_interval = 1000000\n"
      << "[particles]\ntype = \"solid\"\ncoupling = \"two-way\"\nvolume_filtered = true\ndensity = 1000.0\n"
      << "diameter = " << d << "\nweight = " << (N_DIM == 3 ? 3e-4 : 6e-4) / (PI / 6.0 * d * d * d)
      << "\ndeposition_width = 0.12\nvelocity = " << numbers(1.5, -0.7, 0.4) << "\n"
      << "[particles.lattice]\nlo = " << numbers(0.3, 0.35, 0.2) << "\nhi = " << numbers(0.55, 0.6, 0.3)
      << "\nn = " << (N_DIM == 3 ? "[4, 4, 2]" : "[4, 4]") << "\n";
    return s.str();
}

/** @brief The gas mass sum alpha rho V over the owned cells, at the particles' present positions. */
double gas_mass(Solver & solver) {
    Particles & particles = *solver.get_particles();
    particles.deposit_gas_fraction(solver.state().particles, [](const State &) {});
    solver.copy_device_to_host();
    const auto alpha = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), particles.gas_fraction());
    const Mesh & mesh = *solver.get_mesh();
    double m = 0.0;
    for (uint32_t c = 0; c < mesh.n_owned(); c++) {
        m += static_cast<double>(alpha(c, 0)) * static_cast<double>(solver.h_conservatives(c, 0)) *
             static_cast<double>(mesh.h_cell_measure(c));
    }
    return m;
}

} // namespace

TEST(VolumeFilterTest, MovingParticlesKeepTheGasMass) {
    // The particles push the gas aside as they move: the gas fraction's rate, the deposit's along the particles'
    // velocities, compresses the gas in the cells they enter and expands it in those they leave, and when one changes
    // cell the gas keeps alpha U across the jump of its deposit, so sum alpha rho V stays to the integrator's accuracy
    // (2e-4 of it without the jumps' correction on this mesh, 6e-7 with it)
    SKIP_IN_SINGLE_PRECISION("compares the gas mass at double-precision accuracy");
    Solver start;
    start.set_distributed(false);
    start.init(parse_toml(thrown(40)));
    const double before = gas_mass(start);
    Solver solver;
    solver.set_distributed(false);
    solver.init(parse_toml(thrown(40)));
    solver.run();
    const double after = gas_mass(solver);
    const auto alpha = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), solver.get_particles()->gas_fraction());
    double phi = 0.0;
    for (uint32_t c = 0; c < solver.get_mesh()->n_owned(); c++) phi = std::max(phi, 1.0 - static_cast<double>(alpha(c, 0)));
    ASSERT_GT(phi, 0.05);
    EXPECT_NEAR(after, before, 5e-6 * before);
}

TEST(VolumeFilterTest, FilteredRunsAreBitwiseIndependentOfRanksAndStepGraphs) {
    // The gas fraction's halo comes from its owners, and the deposits are exact sums
    const std::string input = thrown(10);
    Solver serial;
    serial.set_distributed(false);
    serial.init(parse_toml(input));
    serial.run();
    const std::vector<particles::Record> expected = serial.get_particles()->gather();
    auto check = [&](const Solver & s) {
        const std::vector<particles::Record> records = s.get_particles()->gather();
        ASSERT_EQ(records.size(), expected.size());
        for (size_t k = 0; k < records.size(); k++) {
            EXPECT_EQ(records[k].x, expected[k].x) << "particle " << k;
            EXPECT_EQ(records[k].v, expected[k].v) << "particle " << k;
        }
    };
    if (comm::size() == 1) {
        expect_matches_serial_with_and_without_step_graphs(input, check);
    } else {
        expect_matches_serial(input, check);
    }
}

TEST(VolumeFilterTest, VolumeFilteringNeedsTwoWayCouplingAndADepositionWidth) {
    const auto refused = [](std::string input, const std::string & from, const std::string & to) {
        input.replace(input.find(from), from.size(), to);
        Solver solver;
        try {
            solver.init(parse_toml(input));
            return std::string("no error");
        } catch (const InputError & e) {
            return std::string(e.what());
        }
    };
    const std::string input = thrown(1);
    EXPECT_NE(refused(input, "coupling = \"two-way\"", "coupling = \"one-way\"").find("particles.volume_filtered"),
              std::string::npos);
    EXPECT_NE(refused(input, "deposition_width = 0.12", "deposition_width = 0.0").find("deposition_width"),
              std::string::npos);
}

TEST(VolumeFilterTest, CheckPointsDenseSuspensionsToVolumeFiltering) {
    const auto warning = [](const std::string & input) {
        Solver solver;
        const CheckReport r = solver.check(parse_toml(input), {});
        for (const auto & diagnostic : r.diagnostics) {
            if (diagnostic.code == diagnostic_code::PARTICLE_VOLUME_FRACTION) return diagnostic.message;
        }
        return std::string();
    };
    std::string dilute = thrown(1);
    dilute.replace(dilute.find("volume_filtered = true\n"), 23, "");
    EXPECT_NE(warning(dilute).find("volume_filtered = true"), std::string::npos) << warning(dilute);
    const std::string filtered = warning(thrown(1));
    EXPECT_FALSE(filtered.empty());
    EXPECT_EQ(filtered.find("volume_filtered"), std::string::npos) << filtered;
}
