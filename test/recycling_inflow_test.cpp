/**
 * @file recycling_inflow_test.cpp
 * @brief Recycling inflow: the inlet's target is the velocity of its plane,
 *        and rescaling sets the boundary layer's thickness at the inlet.
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "solver.h"
#include "step_graph_guard.h"
#include "test_fixtures.h"

namespace {

constexpr uint32_t NY = N_DIM == 3 ? 16 : 32;

/**
 * @brief A box 2 x 1 (x 0.5, periodic in z), FE and first order: an inlet_state with nscbc and the given recycling
 *        table at x = 0, a wall at y = 0, symmetry at y = 1; the initial velocity u.
 */
std::string recycling_box(const std::string & recycling, const std::string & u, const std::string & extra = "") {
    std::ostringstream s;
    s << "[run]\nn_steps = 1\ndt = 1e-4\n"
      << "[mesh]\ntype = \"cartesian\"\nNx = 16\nNy = " << NY << "\nLx = 2.0\nLy = 1.0\n"
      << (N_DIM == 3 ? "Nz = 4\nLz = 0.5\n[[periodic]]\nzones = [\"back\", \"front\"]\n" : "")
      << "[initialize]\ntype = \"analytical\"\nu = " << u << "\np = \"1.0\"\nT = \"1.0\"\n"
      << "[[boundaries]]\nname = \"left\"\ntype = \"inlet_state\"\np = 1.0\nT = 1.0\nnscbc.L = 1.0\n" << extra
      << "[boundaries.recycling]\n" << recycling
      << "[[boundaries]]\nname = \"right\"\ntype = \"outlet_pressure\"\np = 1.0\nnscbc.L = 1.0\n"
      << "[[boundaries]]\nname = \"bottom\"\ntype = \"wall_adiabatic\"\n"
      << "[[boundaries]]\nname = \"top\"\ntype = \"symmetry\"\n"
      << "[numerics]\nriemann_solver = \"HLLC\"\ntime_integrator = \"FE\"\n[numerics.face_reconstruction]\ntype = \"FO\"\n"
      << "[physics]\ntype = \"euler\"\ngamma = 1.4\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\n"
      << "[output]\ncheck_interval = 1000000\n";
    return s.str();
}

std::string vector_of(const std::string & u, const std::string & v, const std::string & w) {
    return "[\"" + u + "\", \"" + v + "\"" + (N_DIM == 3 ? ", \"" + w + "\"" : "") + "]";
}

/** @brief The inlet's faces with their characteristic index. */
std::vector<std::pair<uint32_t, int32_t>> inlet_faces(const Solver & solver) {
    const Mesh & mesh = *solver.get_mesh();
    auto h_char = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), solver.get_boundary_data().face_char);
    std::vector<std::pair<uint32_t, int32_t>> faces;
    for (uint32_t f = 0; f < mesh.n_faces; f++) {
        if (mesh.h_cells_of_face(f, 1) >= 0 || h_char(f) < 0) continue;
        if (std::abs(double(mesh.h_face_coords(f, 0))) < 1e-12) faces.emplace_back(f, h_char(f));
    }
    return faces;
}

} // namespace

// Without rescaling each face's target is the velocity of the cell its center lands in, `distance` into the
// domain, of the state the stage starts from, to the bit. Fails if the plane is sampled elsewhere (the velocity
// varies along x, y and z), from another state, or not written into the target
TEST(RecyclingInflowTest, TargetIsThePlanesVelocity) {
    const double distance = 0.53;
    Solver solver;
    solver.set_distributed(false);
    solver.init(parse_toml(recycling_box("distance = " + std::to_string(distance) + "\n",
                                         vector_of("0.5 + 0.2 * y + 0.05 * sin(5 * x)", "0.03 * cos(4 * x) * y",
                                                   "0.02 * sin(12 * z) + 0.01 * x"))));
    solver.copy_device_to_host();
    const Mesh & mesh = *solver.get_mesh();
    std::vector<std::array<double, N_DIM>> u0(mesh.n_owned());
    for (uint32_t c = 0; c < mesh.n_owned(); c++) {
        FOR_I_DIM u0[c][i] = double(solver.h_conservatives(c, 1 + i) / solver.h_conservatives(c, 0));
    }
    solver.run();
    auto target = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), solver.get_boundary_data().char_target);
    const auto faces = inlet_faces(solver);
    ASSERT_EQ(faces.size(), size_t(NY * (N_DIM == 3 ? 4 : 1)));
    for (const auto & [f, k] : faces) {
        double p[N_DIM];
        FOR_I_DIM p[i] = double(mesh.h_face_coords(f, i));
        p[0] += distance;
        uint32_t cell = 0;
        double best = std::numeric_limits<double>::infinity();
        for (uint32_t c = 0; c < mesh.n_owned(); c++) {
            double d2 = 0.0;
            FOR_I_DIM d2 += std::pow(double(mesh.h_cell_coords(c, i)) - p[i], 2);
            if (d2 < best) {
                best = d2;
                cell = c;
            }
        }
        FOR_I_DIM EXPECT_EQ(double(target(k, i)), u0[cell][i]) << f << ", " << int(i);
    }
}

// A boundary layer of thickness 0.5 at the plane, rescaled to 0.25: the inlet's mean profile has the given
// thickness (where its mean streamwise velocity reaches 0.99 of the free stream's) to within a row. Fails if the
// rescaling maps the rows the wrong way or not at all (the inlet then has the plane's 0.5)
TEST(RecyclingInflowTest, RescalingSetsTheInletsThickness) {
    const double delta_in = 0.25;
    Solver solver;
    solver.set_distributed(false);
    solver.init(parse_toml(recycling_box("distance = 1.03\nthickness = " + std::to_string(delta_in) + "\n",
                                         vector_of("tanh(2.6467 * y / 0.5) * (1 + 0.05 * sin(12 * z))", "0.0",
                                                   "0.0"))));
    solver.run();
    auto target = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), solver.get_boundary_data().char_target);
    const Mesh & mesh = *solver.get_mesh();
    // Mean of each row of faces, by wall distance y
    std::vector<std::pair<double, double>> rows;  // (y, sum)
    std::vector<int> count;
    for (const auto & [f, k] : inlet_faces(solver)) {
        const double y = double(mesh.h_face_coords(f, 1));
        size_t r = 0;
        while (r < rows.size() && std::abs(rows[r].first - y) > 1e-9) r++;
        if (r == rows.size()) {
            rows.emplace_back(y, 0.0);
            count.push_back(0);
        }
        rows[r].second += double(target(k, 0));
        count[r]++;
    }
    std::vector<size_t> order(rows.size());
    for (size_t r = 0; r < order.size(); r++) order[r] = r;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return rows[a].first < rows[b].first; });
    std::vector<double> y, m;
    for (const size_t r : order) {
        y.push_back(rows[r].first);
        m.push_back(rows[r].second / count[r]);
    }
    const double edge = 0.99 * m.back();
    double delta = y.back();
    for (size_t j = 0; j < m.size(); j++) {
        if (m[j] < edge) continue;
        delta = j == 0 ? y[0] : y[j - 1] + (edge - m[j - 1]) / (m[j] - m[j - 1]) * (y[j] - y[j - 1]);
        break;
    }
    EXPECT_NEAR(delta, delta_in, 1.0 / NY);
    // Below the edge the thinner layer is faster than the plane at the same height
    EXPECT_GT(m[NY / 8], std::tanh(2.6467 * y[NY / 8] / 0.5));
}

// Steps queued in step graphs (uncaptured off CUDA) match steps taken one at a time, bit for bit, and their
// capture records no host work. Fails if the plane's sampling or rescaling leaves the device or reads the host
TEST(RecyclingInflowTest, StepGraphsMatchStepsOneAtATime) {
    std::vector<std::vector<rtype>> states;
    for (const int queue : {0, 3}) {
        std::string input = recycling_box("distance = 1.03\nthickness = 0.25\n",
                                          vector_of("tanh(2.6467 * y / 0.5) * (1 + 0.05 * sin(12 * z + 3 * x))",
                                                    "0.02 * sin(7 * x)", "0.01 * cos(5 * y)"));
        input.replace(input.find("n_steps = 1\n"), 12, "n_steps = 6\nstep_queue = " + std::to_string(queue) + "\n");
        const StepGraphGuard guard;
        Solver solver;
        solver.set_distributed(false);
        solver.set_uncaptured_step_graphs(queue > 0);
        solver.init(parse_toml(input));
        solver.run();
        if (queue > 0) {
            EXPECT_TRUE(solver.step_graph_unsupported().empty()) << solver.step_graph_unsupported();
            EXPECT_GT(guard.captures(), 0u);
            EXPECT_GT(solver.get_queued_steps(), 0u);
            for (const std::string & v : guard.violations()) ADD_FAILURE() << "in a step graph's capture: " << v;
        }
        solver.copy_device_to_host();
        std::vector<rtype> state;
        for (uint32_t c = 0; c < solver.get_mesh()->n_owned(); c++) {
            for (uint8_t v = 0; v < N_CONSERVATIVE; v++) state.push_back(solver.h_conservatives(c, v));
        }
        states.push_back(state);
    }
    ASSERT_EQ(states[0].size(), states[1].size());
    for (size_t i = 0; i < states[0].size(); i++) ASSERT_EQ(states[0][i], states[1][i]) << i;
}

TEST(RecyclingInflowTest, InvalidInputIsRejected) {
    const std::string u = vector_of("1.0", "0.0", "0.0");
    auto fails = [&](const std::string & input, const std::string & message) {
        Solver solver;
        solver.set_distributed(false);
        try {
            solver.init(parse_toml(input));
            ADD_FAILURE() << "no error for " << message;
        } catch (const std::exception & e) {
            EXPECT_NE(std::string(e.what()).find(message), std::string::npos) << e.what();
        }
    };
    std::string no_nscbc = recycling_box("distance = 0.5\n", u);
    no_nscbc.replace(no_nscbc.find("nscbc.L = 1.0\n"), 14, "");
    fails(no_nscbc, "needs `nscbc`");
    fails(recycling_box("distance = 0.5\n", u, "u = " + u + "\n"), "is given together with recycling");
    fails(recycling_box("distance = -0.5\n", u), "must be positive");
    fails(recycling_box("distance = 3.0\n", u), "outside the domain");
    fails(recycling_box("distance = 0.5\nthickness = 0.0\n", u), "must be positive");
}
