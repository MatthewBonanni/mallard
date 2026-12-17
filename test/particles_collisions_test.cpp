/**
 * @file particles_collisions_test.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Tests of four-way coupling ([particles] coupling = "four-way"): the
 *        granular stress of MP-PIC stops a settling bed below close packing,
 *        moves particles without changing their total momentum, and runs are
 *        bitwise independent of the rank count and step graphs.
 * @version 0.1
 * @date 2026-12-16
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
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

constexpr double PI = std::numbers::pi;
constexpr double D = 0.01;

std::string numbers(double x, double y, double z) {
    std::ostringstream s;
    s.precision(17);
    s << "[" << x << ", " << y;
    if (N_DIM == 3) s << ", " << z;
    s << "]";
    return s.str();
}

/** @brief Gas at rest at pressure p in the unit box (depth 0.375 in 3D, periodic across it), cells of 1/8. */
std::string box(uint32_t n_steps, double p, bool walls) {
    std::ostringstream s;
    s.precision(17);
    s << "[run]\nn_steps = " << n_steps << "\ndt = 0.002\n[mesh]\ntype = \"cartesian\"\nNx = 8\nNy = 8\nLx = 1.0\nLy = 1.0\n";
    if (N_DIM == 3) s << "Nz = 3\nLz = 0.375\n" << periodic_sides("z");
    if (walls) {
        for (const char * side : {"left", "right", "bottom", "top"}) {
            s << "[[boundaries]]\nname = \"" << side << "\"\ntype = \"wall_adiabatic\"\n";
        }
    } else {
        s << periodic_sides("xy");
    }
    s << "[initialize]\ntype = \"analytical\"\nrho = \"1.0\"\nu = " << numbers(0.0, 0.0, 0.0) << "\np = \"" << p << "\"\n"
      << "[numerics]\nriemann_solver = \"HLLC\"\ntime_integrator = \"SSPRK3\"\n"
      << "[numerics.face_reconstruction]\ntype = \"MUSCL\"\n"
      << "[physics]\ntype = \"navier_stokes\"\nmu = 0.002\ngamma = 1.4\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\n"
      << "[output]\ncheck_interval = 1000000\n";
    return s.str();
}

/**
 * @brief Spheres of density 100 on a lattice over [lo, hi] (n per side, 2 deep in 3D) whose volume, spread over the
 *        box, is the fraction phi of it.
 */
std::string spheres(const std::string & coupling, double phi, const std::array<double, 2> & lo,
                    const std::array<double, 2> & hi, const std::array<uint32_t, 2> & n, double width) {
    const double box_volume = N_DIM == 3 ? 0.375 : 1.0;
    const double count = n[0] * n[1] * (N_DIM == 3 ? 2.0 : 1.0);
    std::ostringstream s;
    s.precision(17);
    s << "[particles]\ntype = \"solid\"\ncoupling = \"" << coupling << "\"\ndensity = 100.0\ndrag = \"stokes\"\n"
      << "diameter = " << D << "\nweight = " << phi * box_volume / count / (PI / 6.0 * D * D * D)
      << "\ndeposition_width = " << width << "\nvelocity = " << numbers(0.0, 0.0, 0.0) << "\n";
    return s.str() + "[particles.lattice]\nlo = " + numbers(lo[0], lo[1], 0.0625) + "\nhi = " +
           numbers(hi[0], hi[1], 0.3125) + "\nn = " +
           (N_DIM == 3 ? "[" + std::to_string(n[0]) + ", " + std::to_string(n[1]) + ", 2]"
                       : "[" + std::to_string(n[0]) + ", " + std::to_string(n[1]) + "]") +
           "\n";
}

/** @brief A bed of a sixth of the box, falling from [0.1, 0.5] onto the bottom wall under gravity. */
std::string settling(const std::string & coupling, uint32_t n_steps) {
    std::string s = box(n_steps, 400.0, true) + spheres(coupling, 1.0 / 6.0, {0.02, 0.1}, {0.98, 0.5}, {24, 12}, 0.25);
    const std::string anchor = "[particles.lattice]";
    s.insert(s.find(anchor), "gravity = " + numbers(0.0, -1.0, 0.0) + "\n" +
                                 (coupling == "four-way" ? "granular_pressure = 1.0\n" : ""));
    return s;
}

/** @brief The largest particle volume fraction of the owned cells, of the last deposit. */
double largest_solid_fraction(Solver & solver) {
    Particles & particles = *solver.get_particles();
    particles.deposit_gas_fraction(solver.state().particles, [](const State &) {});
    const auto alpha = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), particles.gas_fraction());
    double phi = 0.0;
    for (uint32_t c = 0; c < solver.get_mesh()->n_owned(); c++) phi = std::max(phi, 1.0 - static_cast<double>(alpha(c, 0)));
    return phi;
}

/** @brief The largest particle volume fraction of the box's 8 x 8 (x 3) cells, counting each particle in its own. */
double largest_cell_fraction(const std::vector<particles::Record> & records) {
    std::vector<double> volume(N_DIM == 3 ? 192 : 64, 0.0);
    for (const auto & r : records) {
        size_t c = static_cast<size_t>(std::min(7.0, std::floor(r.x[0] * 8.0))) +
                   8 * static_cast<size_t>(std::min(7.0, std::floor(r.x[1] * 8.0)));
        if (N_DIM == 3) c += 64 * static_cast<size_t>(std::min(2.0, std::floor(r.x[N_DIM - 1] * 8.0)));
        volume[c] += r.w * PI / 6.0 * r.d * r.d * r.d;
    }
    const double cell = N_DIM == 3 ? 0.125 * 0.125 * 0.125 : 0.125 * 0.125;
    return *std::max_element(volume.begin(), volume.end()) / cell;
}

double fastest(const std::vector<particles::Record> & records) {
    double v_max = 0.0;
    for (const auto & r : records) {
        double v2 = 0.0;
        for (uint32_t i = 0; i < N_DIM; i++) v2 += r.v[i] * r.v[i];
        v_max = std::max(v_max, std::sqrt(v2));
    }
    return v_max;
}

} // namespace

TEST(GranularStressTest, IsHarrisAndCrightonsPressureCappedPastClosePacking) {
    const particles::GranularStress s{.pressure = 2.0_r, .exponent = 3.0_r, .close_packing = 0.6_r};
    EXPECT_EQ(s.stress(0.0_r), 0.0_r);
    EXPECT_NEAR(static_cast<double>(s.stress(0.3_r)), 2.0 * 0.027 / 0.3, roundoff(1e-14));
    // At and past close packing the denominator is epsilon (1 - phi): finite, and steeply larger
    const double at = static_cast<double>(s.stress(0.6_r));
    EXPECT_NEAR(at, 2.0 * 0.216 / (1e-7 * 0.4), roundoff(1e-12) * at);
    EXPECT_GT(at, 1e5 * static_cast<double>(s.stress(0.59_r)));
}

TEST(CollisionTest, ASettlingBedStopsBelowClosePacking) {
    // Falling at about tau g = 0.28 onto the bottom wall, the bed comes to rest where the granular stress carries
    // its weight, below close packing (0.64; the deposit spread over 0.25 smooths its peak). Without collisions the
    // particles pile into the bottom cells far past it.
    Solver collide;
    collide.set_distributed(false);
    collide.init(parse_toml(settling("four-way", 3000)));
    collide.run();
    const double phi = largest_solid_fraction(collide);
    EXPECT_GT(phi, 0.45);
    EXPECT_LE(phi, 0.64);
    EXPECT_LT(fastest(collide.get_particles()->gather()), 0.01);

    Solver pile;
    pile.set_distributed(false);
    pile.init(parse_toml(settling("two-way", 3000)));
    pile.run();
    EXPECT_GT(largest_cell_fraction(pile.get_particles()->gather()), 0.8);
}

TEST(CollisionTest, TheGranularStressKeepsTheTotalMomentum) {
    // A packed block, at rest in gas at rest in a periodic box, spreads: each cell's particles feel -grad(tau) / phi
    // times their volume, phi V of the cell's, so the forces sum to that of the faces' stresses, which cancel in
    // pairs (a face beside an empty cell carries none), and the gas receives none of it: the particles' and the
    // gas's momentum stay zero to round-off
    std::string input = box(40, 400.0, false) + spheres("four-way", 0.02, {0.3, 0.35}, {0.55, 0.5}, {9, 7}, 0.0);
    input.insert(input.find("[particles.lattice]"), "granular_pressure = 50.0\n");
    Solver solver;
    solver.set_distributed(false);
    solver.init(parse_toml(input));
    solver.run();
    solver.copy_device_to_host();
    const std::vector<particles::Record> records = solver.get_particles()->gather();
    double p[N_DIM] = {}, scale = 0.0;
    for (const auto & r : records) {
        const double m = r.w * 100.0 * PI / 6.0 * r.d * r.d * r.d;
        for (uint32_t i = 0; i < N_DIM; i++) {
            p[i] += m * r.v[i];
            scale += m * std::abs(r.v[i]);
        }
    }
    const Mesh & mesh = *solver.get_mesh();
    for (uint32_t c = 0; c < mesh.n_owned(); c++) {
        for (uint32_t i = 0; i < N_DIM; i++) {
            p[i] += static_cast<double>(solver.h_conservatives(c, 1 + i)) * static_cast<double>(mesh.h_cell_measure(c));
        }
    }
    ASSERT_GT(fastest(records), 0.01);  // the block spread
    for (uint32_t i = 0; i < N_DIM; i++) EXPECT_LT(std::abs(p[i]), roundoff(1e-12) * scale) << "axis " << i;
}

TEST(CollisionTest, FourWayRunsAreBitwiseIndependentOfRanksAndStepGraphs) {
    const std::string input = settling("four-way", 30);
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

TEST(CollisionTest, FourWayCouplingRefusesTracersAndAClosePackingOutsideZeroToOne) {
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
    const std::string input = settling("four-way", 1);
    EXPECT_NE(refused(input, "type = \"solid\"", "type = \"tracer\"").find("\"four-way\" is for solid particles"),
              std::string::npos);
    EXPECT_NE(refused(input, "granular_pressure", "close_packing = 1.2\ngranular_pressure").find("particles.close_packing"),
              std::string::npos);
}

TEST(CollisionTest, CheckPointsDenseSuspensionsToFourWayCoupling) {
    const auto warning = [](const std::string & input) {
        Solver solver;
        const CheckReport r = solver.check(parse_toml(input), {});
        for (const auto & diagnostic : r.diagnostics) {
            if (diagnostic.code == diagnostic_code::PARTICLE_VOLUME_FRACTION) return diagnostic.message;
        }
        return std::string();
    };
    const std::string two_way = settling("two-way", 1);
    EXPECT_NE(warning(two_way).find("coupling = \"four-way\""), std::string::npos) << warning(two_way);
    const std::string four_way = warning(settling("four-way", 1));
    EXPECT_FALSE(four_way.empty());
    EXPECT_EQ(four_way.find("four-way"), std::string::npos) << four_way;
}
