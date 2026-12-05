/**
 * @file positivity_test.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief [numerics] positivity_limiter: the limiter of the convective fluxes
 *        keeps density and pressure positive for every reconstruction, leaves
 *        smooth flow bit for bit, follows bound_preserving by default, and
 *        refuses explicit requests whose time step cannot give its guarantee.
 * @version 0.1
 * @date 2026-12-02
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <memory>
#include <sstream>
#include <string>

#include "check.h"
#include "data_paths.h"
#include "diagnostic_code.h"
#include "exact_riemann.h"
#include "scratch.h"
#include "solver.h"
#include "test_fixtures.h"
#include "test_utils.h"

namespace {

std::string reconstruction(const std::string & name) {
    if (name == "TENO5") return "type = \"TENO\"\norder = 5\n";
    if (name == "TENO5_BP") return "type = \"TENO\"\norder = 5\nbound_preserving = true\n";
    return "type = \"" + name + "\"\n";
}

/**
 * @brief Einfeldt's double rarefaction, u = -+3.1 from x = 0.5 (rho = 1, p = 0.4), on an
 *        n x 4 strip to t = 0.15: a near vacuum in the middle (rho 1.5e-4, p 1.8e-6),
 *        where Roe's flux draws more mass and energy from the cells than they hold.
 */
std::string double_rarefaction(const std::string & recon, const std::string & riemann, const std::string & extra) {
    std::ostringstream s;
    const uint32_t n = 100;
    s << "[run]\nt_stop = 0.15\ncfl = 0.5\n"
      << "[mesh]\ntype = \"cartesian\"\nNx = " << n << "\nNy = 4\nLx = 1.0\nLy = " << 4.0 / n << "\n"
      << "[initialize]\ntype = \"analytical\"\nrho = \"1.0\"\nu = [\"x < 0.5 ? -3.1 : 3.1\", \"0.0\"]\np = \"0.4\"\n"
      << "[[boundaries]]\nname = \"left\"\ntype = \"outlet_extrapolation\"\n"
      << "[[boundaries]]\nname = \"right\"\ntype = \"outlet_extrapolation\"\n"
      << "[[boundaries]]\nname = \"top\"\ntype = \"symmetry\"\n"
      << "[[boundaries]]\nname = \"bottom\"\ntype = \"symmetry\"\n"
      << "[numerics]\nriemann_solver = \"" << riemann << "\"\ntime_integrator = \"SSPRK3\"\ncheck_nan = true\n"
      << extra << "[numerics.face_reconstruction]\n" << reconstruction(recon)
      << "[physics]\ntype = \"euler\"\ngamma = 1.4\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\n"
      << "[output]\ncheck_interval = 1000000\n";
    return s.str();
}

/** @brief A density wave down to rho = 0.01, advected at (1, 0.5) across a periodic 16 x 16 box of triangles. */
std::string smooth_wave(const std::string & recon, const std::string & extra) {
    std::ostringstream s;
    s << "[run]\nt_stop = 0.1\ncfl = 0.5\n"
      << "[mesh]\ntype = \"cartesian_tri\"\nNx = 16\nNy = 16\nLx = 1.0\nLy = 1.0\n"
      << "[[periodic]]\nzones = [\"left\", \"right\"]\n[[periodic]]\nzones = [\"bottom\", \"top\"]\n"
      << "[initialize]\ntype = \"analytical\"\nrho = \"1.0 + 0.99 * sin(2 * pi * x) * sin(2 * pi * y)\"\n"
      << "u = [\"1.0\", \"0.5\"]\np = \"1.0\"\n"
      << "[numerics]\nriemann_solver = \"Roe\"\ntime_integrator = \"SSPRK3\"\n" << extra
      << "[numerics.face_reconstruction]\n" << reconstruction(recon)
      << "[physics]\ntype = \"euler\"\ngamma = 1.4\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\n"
      << "[output]\ncheck_interval = 1000000\n";
    return s.str();
}

/** @brief Each rank runs the whole case, so a divergence's restart and report go to the rank's own directory. */
struct InRankDirectory {
    std::filesystem::path previous = std::filesystem::current_path();
    InRankDirectory() { std::filesystem::current_path(rank_scratch_dir()); }
    ~InRankDirectory() { std::filesystem::current_path(previous); }
    InRankDirectory(const InRankDirectory &) = delete;
    InRankDirectory & operator=(const InRankDirectory &) = delete;
};

std::unique_ptr<Solver> run(const std::string & input) {
    const InRankDirectory in_rank_directory;
    auto solver = std::make_unique<Solver>();
    solver->set_distributed(false);
    solver->init(parse_toml(input));
    solver->run();
    solver->update_primitives();
    solver->copy_device_to_host();
    return solver;
}

bool bitwise_equal(const Solver & a, const Solver & b) {
    for (uint32_t c = 0; c < a.get_mesh()->n_owned(); c++) {
        FOR_I_CONSERVATIVE {
            if (a.h_conservatives(c, i) != b.h_conservatives(c, i)) return false;
        }
    }
    return true;
}

std::string input_error(const std::string & input) {
    Solver solver;
    solver.set_distributed(false);
    try {
        solver.init(parse_toml(input));
    } catch (const InputError & e) {
        return e.what();
    }
    return "";
}

class PositivityLimiterReconstruction : public ::testing::TestWithParam<std::string> {};

} // namespace

TEST_P(PositivityLimiterReconstruction, KeepsRoesNearVacuumPositive) {
    SKIP_IN_SINGLE_PRECISION("the near-vacuum pressure is below single precision's resolution of the energy");
    const std::string recon = GetParam();
    // Without the limiter Roe's flux empties the middle cells within the first 25 steps
    EXPECT_THROW(run(double_rarefaction(recon, "Roe", "")), diagnostic_code::Error);

    auto solver = run(double_rarefaction(recon, "Roe", "positivity_limiter = true\n"));
    const auto & m = *solver->get_mesh();
    ExactRiemann exact(1.0, -3.1, 0.4, 1.0, 3.1, 0.4, 1.4);
    double rho_min = 1e30, p_min = 1e30, err = 0.0, vol = 0.0;
    for (uint32_t c = 0; c < m.n_owned(); c++) {
        rho_min = std::min(rho_min, double(solver->h_conservatives(c, 0)));
        p_min = std::min(p_min, double(solver->h_primitives(c, N_DIM)));
        double rho, u, p;
        exact.sample((double(m.h_cell_coords(c, 0)) - 0.5) / double(solver->get_time()), rho, u, p);
        err += std::abs(double(solver->h_conservatives(c, 0)) - rho) * double(m.h_cell_volume(c));
        vol += double(m.h_cell_volume(c));
    }
    EXPECT_GT(rho_min, 0.0);
    EXPECT_GT(p_min, 0.0);
    // 0.024 (FO), 0.0061 (MUSCL) and 0.0071 (TENO5); HLLC, positive without the limiter, has 0.025, 0.0087 and 0.0076
    EXPECT_LT(err / vol, recon == "FO" ? 0.03 : 0.01);
}

INSTANTIATE_TEST_SUITE_P(PositivityLimiter, PositivityLimiterReconstruction,
                         ::testing::Values("FO", "MUSCL", "TENO5"));

TEST(PositivityLimiter, LeavesSmoothFlowBitForBit) {
    for (const std::string recon : {"MUSCL", "TENO5"}) {
        auto off = run(smooth_wave(recon, ""));
        auto on = run(smooth_wave(recon, "positivity_limiter = true\n"));
        EXPECT_TRUE(bitwise_equal(*on, *off)) << recon;
    }
}

TEST(PositivityLimiter, IsOnByDefaultWithBoundPreservingTENO) {
    SKIP_IN_SINGLE_PRECISION("the near-vacuum pressure is below single precision's resolution of the energy");
    auto by_default = run(double_rarefaction("TENO5_BP", "Roe", ""));
    auto requested = run(double_rarefaction("TENO5_BP", "Roe", "positivity_limiter = true\n"));
    EXPECT_TRUE(bitwise_equal(*by_default, *requested));
    EXPECT_THROW(run(double_rarefaction("TENO5_BP", "Roe", "positivity_limiter = false\n")), diagnostic_code::Error);
}

TEST(PositivityLimiter, ExplicitRequestsNeedATimeStepThatGuaranteesIt) {
    const std::string on = "positivity_limiter = true\n";
    std::string input = double_rarefaction("MUSCL", "HLLC", on);
    EXPECT_EQ(input_error(input), "");

    std::string cfl = input;
    cfl.replace(cfl.find("cfl = 0.5"), 9, "cfl = 0.8");
    EXPECT_NE(input_error(cfl).find("run.cfl is 0.8"), std::string::npos) << input_error(cfl);

    std::string dt = input;
    dt.replace(dt.find("cfl = 0.5"), 9, "dt = 1e-4");
    EXPECT_NE(input_error(dt).find("fixed run.dt"), std::string::npos) << input_error(dt);

    std::string rk4 = input;
    rk4.replace(rk4.find("\"SSPRK3\""), 8, "\"RK4\"");
    EXPECT_NE(input_error(rk4).find("RK4 is not strong stability preserving"), std::string::npos) << input_error(rk4);

    std::string ssprk54 = input;
    ssprk54.replace(ssprk54.find("\"SSPRK3\""), 8, "\"SSPRK54\"");
    EXPECT_EQ(input_error(ssprk54), "");

    std::string mixture = input;
    mixture.replace(mixture.find("[physics]"), std::string::npos,
                    "[physics]\ntype = \"euler\"\ngas = \"mixture\"\nmechanism = \"" + source_dir() +
                        "/test/data/chemistry/perfect_air.yaml\"\nphase = \"air\"\n[output]\ncheck_interval = 1000000\n");
    EXPECT_NE(input_error(mixture).find("#1672"), std::string::npos) << input_error(mixture);

    std::string axisymmetric = input;
    axisymmetric.replace(axisymmetric.find("type = \"euler\"\n"), 15, "type = \"euler\"\naxisymmetric = true\n");
    EXPECT_NE(input_error(axisymmetric).find("#1673"), std::string::npos) << input_error(axisymmetric);
}

TEST(PositivityLimiter, BoundPreservingWarnsWhenItsTimeStepCannotGuaranteeIt) {
    const auto warns = [](const std::string & cfl) {
        std::string input = double_rarefaction("TENO5_BP", "HLLC", "");
        input.replace(input.find("cfl = 0.5"), 9, cfl);
        Solver checker;
        checker.set_distributed(false);
        const CheckReport report = checker.check(parse_toml(input), CheckOptions{});
        return std::any_of(report.diagnostics.begin(), report.diagnostics.end(), [](const CheckDiagnostic & d) {
            return d.code == diagnostic_code::POSITIVITY_CFL;
        });
    };
    EXPECT_TRUE(warns("cfl = 1.0"));
    EXPECT_FALSE(warns("cfl = 0.5"));
}

