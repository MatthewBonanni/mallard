/**
 * @file particle_sort_test.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief [particles] sort_interval: the particles reordered by cell, and every
 *        result bitwise the same as without sorting, on any rank count, with
 *        and without step graphs.
 * @version 0.1
 * @date 2026-12-08
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <span>
#include <sstream>
#include <string>
#include <vector>

#include "comm.h"
#include "mpi_compare.h"
#include "particles.h"
#include "scratch.h"
#include "solver.h"
#include "test_fixtures.h"

namespace {

std::string numbers(double x, double y, double z) {
    std::ostringstream s;
    s.precision(17);
    s << "[" << x << ", " << y;
    if (N_DIM == 3) s << ", " << z;
    s << "]";
    return s.str();
}

/**
 * @brief A channel of viscous gas from an inlet on the left to an outlet on the right, between walls at the bottom
 *        and top (periodic along z), carrying two-way coupled, heated spheres that gravity pulls down: injected at
 *        the inlet with a size distribution and released at once in the whole domain, rebounding off the bottom and
 *        sticking to the top, with quantities, and crossings written to file. The particles change cells, ranks and
 *        slots, enter and leave, and act on the gas.
 */
std::string channel(uint64_t sort_interval, const std::string & file, const std::string & run = "") {
    std::ostringstream s;
    s.precision(17);
    s << "[run]\nn_steps = 24\ndt = 0.004\n" << run
      << "[mesh]\ntype = \"cartesian\"\nNx = 16\nNy = 16\nLx = 1.0\nLy = 1.0\n";
    if (N_DIM == 3) s << "Nz = 8\nLz = 0.5\n" << periodic_sides("z");
    s << "[[boundaries]]\nname = \"left\"\ntype = \"inlet_state\"\nu = " << numbers(1.0, 0.0, 0.0)
      << "\np = 1.0\nT = 1.0\n[[boundaries]]\nname = \"right\"\ntype = \"outlet_extrapolation\"\n"
      << "[[boundaries]]\nname = \"bottom\"\ntype = \"wall_adiabatic\"\n"
      << "[[boundaries]]\nname = \"top\"\ntype = \"wall_adiabatic\"\n"
      << "[initialize]\ntype = \"constant\"\nT = 1.0\np = 1.0\nu = " << numbers(1.0, 0.0, 0.0) << "\n"
      << "[numerics]\nriemann_solver = \"HLLC\"\ntime_integrator = \"RK4\"\n"
      << "[numerics.face_reconstruction]\ntype = \"MUSCL\"\n"
      << "[physics]\ntype = \"navier_stokes\"\nunits = \"nondimensional\"\nmu = 1e-3\ngamma = 1.4\np_ref = 1.0\n"
      << "T_ref = 1.0\nrho_ref = 1.0\n[output]\ncheck_interval = 1000000\n"
      << "[particles]\ntype = \"solid\"\ncoupling = \"two-way\"\ndensity = 1000.0\ndiameter = 2e-3\nweight = 3.0\n"
      << "specific_heat = 3.0\ntemperature = 1.2\ngravity = " << numbers(0.0, -20.0, 0.0)
      << "\ndeposition_width = 0.1\nsort_interval = " << sort_interval << "\n"
      << "[[particles.injectors]]\nname = \"inlet\"\nregion = \"left\"\nrate = 1500.0\nspeed = 1.5\ncone_angle = 20.0\n"
      << "diameter = {distribution = \"rosin_rammler\", size = 1e-3, spread = 2.5, basis = \"mass\", min = 2e-4, "
         "max = 3e-3}\n"
      << "[[particles.injectors]]\nname = \"burst\"\nregion = \"domain\"\ncount = 300\nvelocity = [\"0.5\", "
         "\"6 * (y - 0.5)\"" << (N_DIM == 3 ? ", \"0\"" : "") << "]\n"
      << "[[particles.quantities]]\nname = \"HEAT\"\nintegral = \"T - T_P\"\n"
      << "[[particles.quantities]]\nname = \"FASTEST\"\nmax = \"V_X\"\n"
      << "[[particles.walls]]\nzones = [\"bottom\"]\nrestitution = 0.7\n"
      << "[[particles.walls]]\nzones = [\"top\"]\ninteraction = \"stick\"\n"
      << "[[particles.crossings]]\nname = \"outlet\"\nregion = \"right\"\nfields = [\"V\", \"HEAT\"]\nfile = \""
      << file << "_outlet.csv\"\n"
      << "[[particles.crossings]]\nname = \"middle\"\nregion = {type = \"boundary\", of = {type = \"half_space\", "
         "point = " << numbers(0.5, 0.0, 0.0) << ", normal = " << numbers(-1.0, 0.0, 0.0) << "}}\nfile = \""
      << file << "_middle.csv\"\n";
    return s.str();
}

/** @brief The rows of a CSV file, without its comments. */
std::vector<std::string> rows(const std::string & file) {
    std::ifstream in(file);
    std::vector<std::string> out;
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line[0] != '#') out.push_back(line);
    }
    return out;
}

/**
 * @brief The conservatives of every owned cell as the host last copied them, by global cell, on every rank
 *        (collective in distributed runs).
 */
std::vector<double> gas(const Solver & s) {
    const Mesh & mesh = *s.get_mesh();
    const uint64_t n_global = s.is_distributed() ? comm::allreduce(uint64_t(mesh.n_owned()), comm::Op::SUM) : mesh.n_cells;
    std::vector<double> out(n_global * N_CONSERVATIVE, 0.0);
    for (uint32_t c = 0; c < mesh.n_owned(); c++) {
        const uint64_t g = s.is_distributed() ? s.get_distribution().global_cell[c] : mesh.h_global_cell(c);
        FOR_I_CONSERVATIVE out[g * N_CONSERVATIVE + i] = static_cast<double>(s.h_conservatives(c, i));
    }
    if (s.is_distributed()) comm::allreduce(std::span<double>(out), comm::Op::SUM);
    return out;
}

void expect_bitwise(double a, double b, const std::string & what) {
    EXPECT_EQ(std::bit_cast<uint64_t>(a), std::bit_cast<uint64_t>(b)) << what << ": " << a << " and " << b;
}

/** @brief Every particle with all its values, the removal counts and the gas, bit for bit. */
void expect_same_run(const Solver & s, const std::vector<particles::Record> & particles, const std::array<uint64_t, 3> & removed,
                     const std::vector<double> & reference_gas) {
    const std::vector<particles::Record> records = s.get_particles()->gather();
    ASSERT_EQ(records.size(), particles.size());
    for (size_t k = 0; k < records.size(); k++) {
        const particles::Record & a = records[k];
        const particles::Record & b = particles[k];
        ASSERT_EQ(a.id, b.id);
        const std::string at = "particle " + std::to_string(a.id);
        for (size_t d = 0; d < N_DIM; d++) {
            expect_bitwise(a.x[d], b.x[d], at + " x");
            expect_bitwise(a.v[d], b.v[d], at + " v");
        }
        expect_bitwise(a.T, b.T, at + " T");
        expect_bitwise(a.d, b.d, at + " d");
        expect_bitwise(a.w, b.w, at + " w");
        expect_bitwise(a.m, b.m, at + " m");
        ASSERT_EQ(a.q.size(), b.q.size());
        for (size_t j = 0; j < a.q.size(); j++) expect_bitwise(a.q[j], b.q[j], at + " quantity " + std::to_string(j));
    }
    EXPECT_EQ(s.get_particles()->removed(), removed);
    const std::vector<double> g = gas(s);
    ASSERT_EQ(g.size(), reference_gas.size());
    for (size_t k = 0; k < g.size(); k++) expect_bitwise(g[k], reference_gas[k], "gas value " + std::to_string(k));
}

} // namespace

TEST(ParticleSortTest, SortingByCellLeavesEveryResultBitwiseTheSame) {
    // Sorted after every step against never: the particles, the gas they act on, the removals and the crossings
    const std::string reference_file = (rank_scratch_dir() / "unsorted").string();
    Solver unsorted;
    unsorted.set_distributed(false);
    unsorted.init(parse_toml(channel(0, reference_file)));
    unsorted.run();
    unsorted.copy_device_to_host();
    const std::vector<particles::Record> particles = unsorted.get_particles()->gather();
    const std::array<uint64_t, 3> removed = unsorted.get_particles()->removed();
    const std::vector<double> reference_gas = gas(unsorted);
    // The particles' slots fall out of order, and they leave, rebound and stick
    EXPECT_FALSE(unsorted.get_particles()->in_cell_order());
    EXPECT_GT(particles.size(), 200u);
    EXPECT_GT(removed[0], 0u);
    EXPECT_GT(removed[2], 0u);
    const std::vector<std::string> outlet = rows(reference_file + "_outlet.csv");
    const std::vector<std::string> middle = rows(reference_file + "_middle.csv");
    EXPECT_GT(outlet.size(), 2u);
    EXPECT_GT(middle.size(), 2u);

    const auto check_files = [&](const std::string & file) {
        EXPECT_EQ(rows(file + "_outlet.csv"), outlet);
        EXPECT_EQ(rows(file + "_middle.csv"), middle);
    };
    // Through the host's step, undistributed
    {
        const std::string file = (rank_scratch_dir() / "host").string();
        Solver sorted;
        sorted.set_distributed(false);
        sorted.init(parse_toml(channel(1, file, "step_queue = 0\n")));
        sorted.run();
        sorted.copy_device_to_host();
        EXPECT_EQ(sorted.get_graph_steps(), 0u);
        EXPECT_TRUE(sorted.get_particles()->in_cell_order());
        expect_same_run(sorted, particles, removed, reference_gas);
        check_files(file);
    }
    // Device steps, with step graphs and without, and on every rank count (migration through the host)
    const std::string file = (scratch_dir() / "sorted").string();
    const auto check = [&](const Solver & s) {
        EXPECT_TRUE(s.get_particles()->in_cell_order());
        expect_same_run(s, particles, removed, reference_gas);
        comm::barrier();
        if (comm::is_root()) check_files(file);
    };
    if (comm::size() == 1) {
        expect_matches_serial_with_and_without_step_graphs(channel(1, file), check);
    } else {
        expect_matches_serial(channel(1, file), check);
    }
}

TEST(ParticleSortTest, ADefaultIntervalSortsAtItsMultiplesOnly) {
    // 20 steps by default: in order after step 20, out of it again 3 steps later
    const auto run = [](uint64_t n_steps) {
        std::string input = channel(0, (rank_scratch_dir() / ("default_" + std::to_string(n_steps))).string(),
                                    "step_queue = 0\n");
        input.replace(input.find("n_steps = 24"), 12, "n_steps = " + std::to_string(n_steps));
        input.replace(input.find("sort_interval = 0\n"), 18, "");
        Solver solver;
        solver.set_distributed(false);
        solver.init(parse_toml(input));
        EXPECT_EQ(solver.get_particles()->get_sort_interval(), 20u);
        solver.run();
        return solver.get_particles()->in_cell_order();
    };
    EXPECT_TRUE(run(20));
    EXPECT_FALSE(run(23));
}
