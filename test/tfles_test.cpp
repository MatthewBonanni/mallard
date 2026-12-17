/**
 * @file tfles_test.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Thickened flame model: sensor, thickening, efficiency and the scaled chemistry.
 * @version 0.1
 * @date 2026-10-05
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include <gtest/gtest.h>
#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "data_paths.h"
#include "input.h"
#include "pasr.h"
#include "scratch.h"
#include "solver.h"
#include "test_fixtures.h"
#include "tfles.h"

namespace {

ThickenedFlame flame() {
    ThickenedFlame tf;
    tf.delta_L = 4e-4;
    tf.s_L = 2.0;
    tf.T_u = 300.0;
    tf.T_b = 2300.0;
    tf.efficiency = ThickenedFlame::Efficiency::CHARLETTE;
    tf.beta = 0.5;
    return tf;
}

} // namespace

TEST(ThickenedFlame, SensorCoversTheFlameAndVanishesOutside) {
    const ThickenedFlame tf = flame();
    EXPECT_EQ(tf.sensor(300.0), 0.0);
    EXPECT_EQ(tf.sensor(250.0), 0.0);
    EXPECT_EQ(tf.sensor(2300.0), 0.0);
    EXPECT_EQ(tf.sensor(2500.0), 0.0);
    // The whole preheat zone and reaction zone, c = 0.05 to 0.95
    for (const double c : {0.05, 0.2, 0.5, 0.8, 0.95}) EXPECT_DOUBLE_EQ(tf.sensor(300.0 + 2000.0 * c), 1.0) << c;
    EXPECT_GT(tf.sensor(300.0 + 2000.0 * 0.02), 0.0);
    EXPECT_LT(tf.sensor(300.0 + 2000.0 * 0.02), 1.0);
}

TEST(ThickenedFlame, ThickeningResolvesTheFlameOverNResCells) {
    const ThickenedFlame tf = flame();
    EXPECT_DOUBLE_EQ(tf.thickening(1e-3, 1.0), 5.0 * 1e-3 / 4e-4);
    EXPECT_DOUBLE_EQ(tf.thickening(1e-3, 0.0), 1.0);
    EXPECT_DOUBLE_EQ(tf.thickening(1e-3, 0.5), 1.0 + 0.5 * (12.5 - 1.0));
    // Already resolved: no thickening
    EXPECT_DOUBLE_EQ(tf.thickening(5e-5, 1.0), 1.0);
}

TEST(ThickenedFlame, EfficiencyIsOneWithoutSubgridTurbulenceAndSaturatesAtFToTheBeta) {
    ThickenedFlame tf = flame();
    const double nu = 1.6e-5;
    EXPECT_EQ(tf.wrinkling(10.0, 0.0, nu), 1.0);
    EXPECT_EQ(tf.wrinkling(1.0, 5.0, nu), 1.0);
    double last = 1.0;
    for (const double u : {0.2, 1.0, 5.0, 20.0}) {
        const double E = tf.wrinkling(10.0, u, nu);
        EXPECT_GT(E, last) << u;
        EXPECT_LE(E, std::sqrt(10.0) * (1.0 + 1e-12));
        last = E;
    }
    // Strong subgrid turbulence: the wrinkling of the scales between delta_L and F delta_L is complete
    EXPECT_NEAR(tf.wrinkling(10.0, 500.0, nu), std::sqrt(10.0), 1e-9);
    tf.efficiency = ThickenedFlame::Efficiency::NONE;
    EXPECT_EQ(tf.wrinkling(10.0, 5.0, nu), 1.0);
}

namespace {

/** @brief A uniform reacting H2/air box: no gradients, so only the chemistry changes the state. */
std::string uniform_box(const std::string & run, const std::string & combustion,
                        const std::string & coupling = "strang") {
    std::ostringstream s;
    s << "[run]\n" << run << "[mesh]\ntype = \"cartesian\"\nNx = 4\nNy = 4\nLx = 0.04\nLy = 0.04\n"
      << (N_DIM == 3 ? "Nz = 3\nLz = 0.03\n[[periodic]]\nzones = [\"left\", \"right\"]\n[[periodic]]\nzones = [\"bottom\", \"top\"]\n[[periodic]]\nzones = [\"back\", \"front\"]\n" : "[[periodic]]\nzones = [\"left\", \"right\"]\n[[periodic]]\nzones = [\"bottom\", \"top\"]\n")
      << "[initialize]\ntype = \"analytical\"\np = \"101325.0\"\nT = \"1500.0\"\n"
      << (N_DIM == 3 ? "u = [\"0.0\", \"0.0\", \"0.0\"]\n" : "u = [\"0.0\", \"0.0\"]\n")
      << "X = { H2 = 2.0, O2 = 1.0, N2 = 3.76 }\n"
      << "[numerics]\nriemann_solver = \"HLLC\"\n[numerics.face_reconstruction]\ntype = \"FO\"\n"
      << "[physics]\ntype = \"navier_stokes\"\ngas = \"mixture\"\nmechanism = \"" + source_dir() + "/mechanisms/h2o2.yaml\"\n"
      << "[chemistry]\ncoupling = \"" << coupling << "\"\n[output]\ncheck_interval = 1000000\n[les]\n" << (N_DIM == 3 ? "model = \"sigma\"\n" : "model = \"wale\"\n")
      << combustion;
    return s.str();
}

} // namespace

TEST(ThickenedFlame, ReactionRatesAreDividedByTheThickening) {
    // Delta = 1 cm everywhere and n_res Delta / delta_L = 4, the sensor is 1
    // throughout the ignition (T_u = 0, T_b = 4000 K) and there is no
    // subgrid turbulence: the chemistry of each step is that of a step 4
    // times shorter without the model (with either splitting)
    const std::string combustion = "[les.combustion]\nmodel = \"tfles\"\ndelta_L = 1.25e-2\ns_L = 2.0\n"
                                   "T_unburnt = 0.0\nT_burnt = 4000.0\nn_res = 5.0\n";
    for (const std::string coupling : {"strang", "simpler"}) {
        Solver thick, plain;
        thick.init(parse_toml(uniform_box("n_steps = 60\ndt = 2e-6\n", combustion, coupling)));
        plain.init(parse_toml(uniform_box("n_steps = 60\ndt = 5e-7\n", "", coupling)));
        thick.run();
        plain.run();
        thick.copy_device_to_host();
        plain.copy_device_to_host();
        const uint32_t ns = static_cast<uint32_t>(thick.get_species_names().size());
        double change = 0.0, diff = 0.0;
        Solver initial;
        initial.init(parse_toml(uniform_box("n_steps = 1\ndt = 1e-6\n", "")));
        initial.copy_device_to_host();
        for (uint32_t k = 0; k < ns; k++) {
            change = std::max(change, std::abs(double(plain.h_species(0, k) - initial.h_species(0, k))));
            diff = std::max(diff, std::abs(double(thick.h_species(0, k) - plain.h_species(0, k))));
        }
        EXPECT_GT(change, 1e-4);  // the mixture reacts
        EXPECT_LT(diff, precision_tol<double>(1e-6, 1e-5) * change);
        EXPECT_NEAR(double(thick.get_time()), 4.0 * double(plain.get_time()), precision_tol<double>(1e-15, 1e-9));
    }
}

TEST(ThickenedFlame, EddyViscosityVelocitySetsTheEfficiency) {
    // u' = C_u nu_t / Delta in Charlette's efficiency, cell by cell (a swirling field so that nu_t > 0; the
    // sensor is 1 throughout: T_u = 0, T_b = 4000 K at 1500 K)
    // One step of 1e-13 s: the fields of the step start and the coefficients of its end agree to ~1e-9
    std::string input = uniform_box("n_steps = 1\ndt = 1e-13\n",
                                    "[les.combustion]\nmodel = \"tfles\"\ndelta_L = 2e-3\ns_L = 2.0\nT_unburnt = 0.0\n"
                                    "T_burnt = 4000.0\nefficiency = \"charlette\"\n"
                                    "subgrid_velocity = \"eddy_viscosity\"\nC_u = 26.0\n");
    const std::string still = N_DIM == 3 ? "u = [\"0.0\", \"0.0\", \"0.0\"]\n" : "u = [\"0.0\", \"0.0\"]\n";
    input.replace(input.find(still), still.size(),
                  N_DIM == 3 ? "u = [\"30 * sin(157.08 * y) * cos(78.54 * z)\", \"25 * sin(157.08 * z + 0.4) * cos(157.08 * x)\", "
                               "\"20 * sin(157.08 * x + 1.1)\"]\n"
                             : "u = [\"30 * sin(157.08 * y)\", \"25 * sin(157.08 * x + 0.4) + 10 * cos(157.08 * y)\"]\n");
    Solver solver;
    solver.init(parse_toml(input));
    solver.run();
    solver.copy_device_to_host();
    ThickenedFlame tf = flame();
    tf.delta_L = 2e-3;
    tf.T_u = 0.0;
    tf.T_b = 4000.0;
    const auto & fields = solver.get_tfles_fields();
    const auto & sgs = solver.get_les_coefficients();
    const auto & transport = solver.get_cell_transport();
    const auto m = solver.get_mesh();
    uint32_t turbulent = 0;
    for (uint32_t c = 0; c < m->n_owned(); c++) {
        const double rho = double(solver.h_conservatives(c, 0)), delta = std::pow(double(m->h_cell_volume(c)), 1.0 / N_DIM);
        const double F = double(fields(c, 0));
        const double u_prime = 26.0 * double(sgs(c, 0)) / (rho * delta);
        EXPECT_NEAR(double(fields(c, 1)), tf.wrinkling(F, u_prime, double(transport(c, 0)) / rho),
                    precision_tol<double>(1e-7, 1e-5)) << "cell " << c;
        turbulent += double(fields(c, 1)) > 1.01;
    }
    EXPECT_GT(turbulent, m->n_owned() / 2);
}

namespace {

/**
 * @brief A periodic box of cubes (squares in 2D) of side h * scale with two flame fronts at rest, x = 16 h and 48 h,
 *        displaced by amplitude * h sin(2 pi y / 12 h) and of thickness 2 h; delta_L = h so that F = n_res = 5.
 *        One step of 1e-13 s computes the (default, dynamic) efficiency of the initial state.
 */
std::unique_ptr<Solver> corrugated_flames(const double amplitude, const double scale) {
    const double h = 1e-3 * scale;
    auto num = [](const double v) {
        std::ostringstream o;
        o << std::setprecision(17) << v;
        return o.str();
    };
    std::ostringstream s;
    s << std::setprecision(17);
    const std::string wave = num(amplitude * h) + " * sin(" + num(2 * M_PI / (12 * h)) + " * y)";
    const std::string front = "(x - " + num(16 * h) + " - " + wave + ")";
    const std::string back = "(" + num(48 * h) + " - x + " + wave + ")";
    s << "[run]\nn_steps = 1\ndt = 1e-13\n[mesh]\ntype = \"cartesian\"\nNx = 64\nNy = 12\nLx = " << 64 * h
      << "\nLy = " << 12 * h << "\n";
    if (N_DIM == 3) s << "Nz = 3\nLz = " << 3 * h << "\n";
    s << "[[periodic]]\nzones = [\"left\", \"right\"]\n[[periodic]]\nzones = [\"bottom\", \"top\"]\n"
      << (N_DIM == 3 ? "[[periodic]]\nzones = [\"back\", \"front\"]\n" : "");
    s << "[initialize]\ntype = \"analytical\"\np = \"101325.0\"\n"
      << "T = \"300 + 1000 * (tanh(" << front << " / " << h << ") + tanh(" << back << " / " << h << "))\"\n"
      << (N_DIM == 3 ? "u = [\"0.0\", \"0.0\", \"0.0\"]\n" : "u = [\"0.0\", \"0.0\"]\n")
      << "X = { H2 = 2.0, O2 = 1.0, N2 = 3.76 }\n"
      << "[numerics]\nriemann_solver = \"HLLC\"\n[numerics.face_reconstruction]\ntype = \"FO\"\n"
      << "[physics]\ntype = \"navier_stokes\"\ngas = \"mixture\"\nmechanism = \"" + source_dir() + "/mechanisms/h2o2.yaml\"\n"
      << "[chemistry]\n[output]\ncheck_interval = 1000000\n[les]\n" << (N_DIM == 3 ? "model = \"sigma\"\n" : "model = \"vreman\"\n")
      << "[les.combustion]\nmodel = \"tfles\"\ndelta_L = " << h << "\ns_L = 2.0\nT_unburnt = 300.0\nT_burnt = 2300.0\n";
    auto solver = std::make_unique<Solver>();
    solver->init(parse_toml(s.str()));
    solver->run();
    solver->copy_device_to_host();
    return solver;
}

} // namespace

TEST(ThickenedFlame, DynamicEfficiencyFollowsTheResolvedWrinkling) {
    // Planar fronts lose no surface to the test filter: beta = 0 and E = 1. Corrugated fronts lose more the larger
    // the corrugation, and E = F^beta in every cell
    auto planar = corrugated_flames(0.0, 1.0);
    // 12 / d tr(cov) = 8 h^2 per pass of the 3^d stencil; Delta_e^2 = (5 h)^2: ceil(25 / 8) passes
    EXPECT_EQ(planar->tfles_test_filter_passes(), 4u);
    EXPECT_LT(planar->tfles_beta(), precision_tol<double>(1e-8, 1e-5));
    double last = 0.0;
    for (const double amplitude : {1.0, 2.0, 4.0}) {
        auto wrinkled = corrugated_flames(amplitude, 1.0);
        const double beta = wrinkled->tfles_beta();
        EXPECT_GT(beta, last + 0.02) << amplitude;
        EXPECT_LT(beta, 1.0) << amplitude;
        last = beta;
        const auto & fields = wrinkled->get_tfles_fields();
        uint32_t flame = 0;
        for (uint32_t c = 0; c < wrinkled->get_mesh()->n_owned(); c++) {
            const double F = double(fields(c, 0));
            EXPECT_NEAR(double(fields(c, 1)), std::pow(F, beta), precision_tol<double>(1e-12, 1e-6) * std::pow(F, beta))
                << "cell " << c;
            flame += F > 4.9;
        }
        EXPECT_GT(comm::allreduce(flame, comm::Op::SUM), 0u);
    }
    // Only ratios of lengths enter
    auto large = corrugated_flames(2.0, 10.0);
    EXPECT_NEAR(large->tfles_beta(), corrugated_flames(2.0, 1.0)->tfles_beta(), precision_tol<double>(1e-9, 1e-5));
}

namespace {

/**
 * @brief Upwind fractions of the hybrid flux with contact_threshold = 0.02 and TF_F after one step of two
 *        planar H2/air fronts, h wide, with or without the thickened flame model (F = 5 in the fronts).
 */
std::pair<std::vector<double>, std::vector<double>> fronts_upwind(const bool tfles) {
    const double h = 1e-3;
    std::ostringstream s;
    s << std::setprecision(17);
    s << "[run]\nn_steps = 1\ndt = 1e-13\n[mesh]\ntype = \"cartesian\"\nNx = 64\nNy = 3\nLx = " << 64 * h
      << "\nLy = " << 3 * h << "\n";
    if (N_DIM == 3) s << "Nz = 3\nLz = " << 3 * h << "\n";
    s << "[[periodic]]\nzones = [\"left\", \"right\"]\n[[periodic]]\nzones = [\"bottom\", \"top\"]\n"
      << (N_DIM == 3 ? "[[periodic]]\nzones = [\"back\", \"front\"]\n" : "");
    s << "[initialize]\ntype = \"analytical\"\np = \"101325.0\"\n"
      << "T = \"300 + 1000 * (tanh((x - " << 16 * h << ") / " << h << ") + tanh((" << 48 * h << " - x) / " << h
      << "))\"\n"
      << (N_DIM == 3 ? "u = [\"0.0\", \"0.0\", \"0.0\"]\n" : "u = [\"0.0\", \"0.0\"]\n")
      << "X = { H2 = 2.0, O2 = 1.0, N2 = 3.76 }\n"
      << "[numerics]\nriemann_solver = \"HLLC\"\nconvective_flux = \"hybrid\"\n"
      << "[numerics.face_reconstruction]\ntype = \"FO\"\n[numerics.hybrid]\ncontact_threshold = 0.02\n"
      << "[physics]\ntype = \"navier_stokes\"\ngas = \"mixture\"\nmechanism = \"" + source_dir() + "/mechanisms/h2o2.yaml\"\n"
      << "[chemistry]\n[output]\ncheck_interval = 1000000\n[les]\n" << (N_DIM == 3 ? "model = \"sigma\"\n" : "model = \"vreman\"\n");
    if (tfles) {
        s << "[les.combustion]\nmodel = \"tfles\"\ndelta_L = " << h << "\ns_L = 2.0\nT_unburnt = 300.0\nT_burnt = 2300.0\n"
          << "efficiency = \"none\"\n";
    }
    Solver solver;
    std::vector<Data> upwind;
    solver.set_output_data([&](const Mesh &, std::vector<Data> & data) {
        for (const Data & d : data) {
            if (d.name() == "UPWIND_FRACTION") upwind.push_back(d);
        }
    });
    solver.init(parse_toml(s.str()));
    solver.run();
    solver.copy_device_to_host();
    EXPECT_EQ(upwind.size(), 1u);
    const uint32_t n = solver.get_mesh()->n_owned();
    std::vector<double> phi(n), F(n, 1.0);
    for (uint32_t c = 0; c < n; c++) {
        phi[c] = double(upwind[0][c]);
        if (tfles) F[c] = double(solver.get_tfles_fields()(c, 0));
    }
    return {phi, F};
}

} // namespace

TEST(ThickenedFlame, ContactSensorLeavesTheThickenedFlameCentral) {
    // The thickened front spans n_res cells by construction, and upwinding it slows it by 5% (1D H2/air, F = 4,
    // docs/design/les.md section 4.3): the contact indicator stays off where F > 1
    const std::vector<double> plain = fronts_upwind(false).first;
    const auto [thickened, F] = fronts_upwind(true);
    uint32_t flame = 0, upwinded = 0;
    for (size_t c = 0; c < F.size(); c++) {
        if (F[c] <= 1.0) continue;
        flame++;
        upwinded += plain[c] == 1.0;
        EXPECT_EQ(thickened[c], 0.0) << "cell " << c << ", F = " << F[c];
    }
    EXPECT_GT(comm::allreduce(flame, comm::Op::SUM), 0u);
    // without the model the same fronts are upwinded
    EXPECT_GT(comm::allreduce(upwinded, comm::Op::SUM), 0u);
}

TEST(ThickenedFlame, InputErrors) {
    const std::string bad = "[les.combustion]\nmodel = \"tfles\"\ndelta_L = 1e-3\ns_L = 2.0\nT_unburnt = 2000.0\n"
                            "T_burnt = 300.0\n";
    Solver s;
    EXPECT_THROW(s.init(parse_toml(uniform_box("n_steps = 1\ndt = 1e-6\n", bad))), InputError);
    std::string no_chemistry = uniform_box("n_steps = 1\ndt = 1e-6\n",
                                           "[les.combustion]\nmodel = \"tfles\"\ndelta_L = 1e-3\ns_L = 2.0\n"
                                           "T_unburnt = 300.0\nT_burnt = 2000.0\n");
    no_chemistry.replace(no_chemistry.find("[chemistry]\n"), 12, "");
    Solver t;
    EXPECT_THROW(t.init(parse_toml(no_chemistry)), InputError);
    // The dynamic procedure sets beta and needs no subgrid velocity
    for (const std::string extra : {"beta = 0.5\n", "subgrid_velocity = \"eddy_viscosity\"\n"}) {
        Solver d;
        EXPECT_THROW(d.init(parse_toml(uniform_box("n_steps = 1\ndt = 1e-6\n",
                                                   "[les.combustion]\nmodel = \"tfles\"\ndelta_L = 1e-3\ns_L = 2.0\n"
                                                   "T_unburnt = 300.0\nT_burnt = 2000.0\nefficiency = \"dynamic\"\n" +
                                                       extra))),
                     InputError)
            << extra;
    }
    // The progress sensor reads a flamelet table's progress variable: a mixture has none
    Solver m;
    try {
        m.init(parse_toml(uniform_box("n_steps = 1\ndt = 1e-6\n", "[les.combustion]\nmodel = \"tfles\"\n"
                                                                    "sensor = \"progress\"\ndelta_L = 1e-3\ns_L = 2.0\n")));
        ADD_FAILURE() << "sensor = \"progress\" was accepted with a mixture";
    } catch (const InputError & e) {
        EXPECT_NE(std::string(e.what()).find("les.combustion.sensor"), std::string::npos) << e.what();
    }
}

namespace {

/** @brief The run of a box that uniform_cells sets up without taking a step. */
const std::string SETUP_ONLY = "n_steps = 1\ndt = 1e-6\n";

/** @brief The uniform box with cells of side h (or of composition X), run as given (or set up only) and copied to the host. */
std::unique_ptr<Solver> uniform_cells(const double h, const std::string & run, const std::string & combustion,
                                      const std::string & X = "") {
    std::string input = uniform_box(run, combustion);
    const std::string uniform = "X = { H2 = 2.0, O2 = 1.0, N2 = 3.76 }\n";
    if (!X.empty()) input.replace(input.find(uniform), uniform.size(), X);
    auto set = [&](const std::string & key, const double value) {
        const size_t at = input.find(key + " = ");
        const size_t end = input.find('\n', at);
        std::ostringstream v;
        v << std::setprecision(17) << key << " = " << value;
        input.replace(at, end - at, v.str());
    };
    set("Lx", 4 * h);
    set("Ly", 4 * h);
    if (N_DIM == 3) set("Lz", 3 * h);
    auto solver = std::make_unique<Solver>();
    solver->init(parse_toml(input));
    if (run != SETUP_ONLY) solver->run();
    solver->copy_device_to_host();
    return solver;
}

} // namespace

namespace {

/** @brief A flame table of rows (Z, s_L, delta_L, omega_max) in this rank's scratch directory. */
std::string flame_table(const std::string & name, const std::vector<std::array<double, 4>> & rows) {
    const std::string path = (rank_scratch_dir() / (name + ".csv")).string();
    std::ofstream f(path);
    f << std::setprecision(17) << "# test table\nZ,s_L,delta_L,omega_max,T_b\n";
    for (const auto & r : rows) f << r[0] << "," << r[1] << "," << r[2] << "," << r[3] << ",2000\n";
    return path;
}

/** @brief [les.combustion] with the reaction sensor, H2 against air, no efficiency. */
std::string reaction_combustion(const std::string & table, const std::string & extra = "") {
    return "[les.combustion]\nmodel = \"tfles\"\nsensor = \"reaction\"\nflame_table = \"" + table +
           "\"\nfuel = {X = {H2 = 1.0}}\noxidizer = {X = {O2 = 1.0, N2 = 3.76}}\n" + extra;
}

} // namespace

TEST(ThickenedFlame, ReactionSensorRampsWithTheConsumptionRate) {
    EXPECT_EQ(ThickenedFlame::reaction_sensor(0.0, 2.0), 0.0);
    EXPECT_EQ(ThickenedFlame::reaction_sensor(-5.0, 2.0), 0.0);
    EXPECT_EQ(ThickenedFlame::reaction_sensor(0.02, 2.0), 0.0);
    EXPECT_NEAR(ThickenedFlame::reaction_sensor(0.06, 2.0), 0.5, 1e-12);
    EXPECT_EQ(ThickenedFlame::reaction_sensor(0.1, 2.0), 1.0);
    EXPECT_EQ(ThickenedFlame::reaction_sensor(3.0, 2.0), 1.0);
}

TEST(ThickenedFlame, ReactionSensorThickensTheLocalPremixedFlameWithinTheFlammableRangeOnly) {
    // Stoichiometric H2/air at 1500 K, diluted with N2 along x so that H2 and O2 fall together (a premixed flame's
    // gradients), reacts in every cell (Delta = 1 cm, n_res = 5) at its Bilger Z (about 0.03) of the streams. The flame
    // of the cell's Z comes from the table: delta_L interpolated between its rows. A reference rate far below the
    // cell's makes the sensor 1, one far above it 0, and a table that starts above Z (the mixture is outside the
    // flammable range) leaves it at 0 however fast the cell burns; so do opposed gradients of H2 and O2 (a
    // diffusion flame's)
    const std::string run = "n_steps = 1\ndt = 1e-13\n";
    const std::string none = "efficiency = \"none\"\n";
    const std::string slow = flame_table("slow", {{{0.0, 2.0, 1e-3, 1e-6}, {0.1, 1.0, 3e-3, 1e-6}}});
    const std::string fast = flame_table("fast", {{{0.0, 2.0, 1e-3, 1e12}, {0.1, 1.0, 3e-3, 1e12}}});
    const std::string rich = flame_table("rich", {{{0.05, 2.0, 1e-3, 1e-6}, {0.1, 1.0, 3e-3, 1e-6}}});
    const std::string premixed = "X = { H2 = \"2 * (1 + 0.2 * sin(157.08 * x))\", O2 = \"1 + 0.2 * sin(157.08 * x)\", N2 = 3.76 }\n";
    const std::string opposed = "X = { H2 = \"2 * (1 + 0.2 * sin(157.08 * x))\", O2 = \"1 - 0.2 * sin(157.08 * x)\", N2 = 3.76 }\n";
    auto burning = uniform_cells(0.01, run, reaction_combustion(slow, none), premixed);
    const auto names = burning->get_species_names();
    const auto index = [&](const char * name) {
        return static_cast<uint32_t>(std::find(names.begin(), names.end(), name) - names.begin());
    };
    const uint32_t h2 = index("H2"), o2 = index("O2");
    // Bilger's coupling function 2 C + H/2 - O per unit mass of H2 and O2, and of the streams H2 and air
    const double W_H2 = 2.016, W_O2 = 31.998, Y_O2_air = W_O2 / (W_O2 + 3.76 * 28.014);
    const double beta_F = 1.0 / W_H2, beta_O = -2.0 * Y_O2_air / W_O2;
    const auto m = burning->get_mesh();
    for (uint32_t c = 0; c < m->n_owned(); c++) {
        const double rho = double(burning->h_conservatives(c, 0));
        const double beta = (double(burning->h_species(c, h2)) / W_H2 - 2.0 * double(burning->h_species(c, o2)) / W_O2) / rho;
        const double Z = (beta - beta_O) / (beta_F - beta_O);
        const double F = 5.0 * 0.01 / (1e-3 + 2e-3 * Z / 0.1);
        EXPECT_NEAR(double(burning->get_tfles_fields()(c, 0)), F, precision_tol<double>(1e-9, 1e-5) * F) << c;
        EXPECT_EQ(double(burning->get_tfles_fields()(c, 1)), 1.0);
        EXPECT_EQ(double(burning->get_tfles_fields()(c, 2)), 1.0);
    }
    for (const auto & [table, X] : {std::pair{fast, premixed}, std::pair{rich, premixed}, std::pair{slow, opposed}}) {
        auto cold = uniform_cells(0.01, run, reaction_combustion(table, none), X);
        for (uint32_t c = 0; c < m->n_owned(); c++) {
            EXPECT_EQ(double(cold->get_tfles_fields()(c, 0)), 1.0) << table << X;
            EXPECT_EQ(double(cold->get_tfles_fields()(c, 2)), 0.0) << table << X;
        }
    }
}

TEST(ThickenedFlame, EfficiencyCapHolds) {
    // The swirling box of EddyViscosityVelocitySetsTheEfficiency: Charlette's efficiency clipped at efficiency_max
    std::string input = uniform_box("n_steps = 1\ndt = 1e-13\n",
                                    "[les.combustion]\nmodel = \"tfles\"\ndelta_L = 2e-3\ns_L = 2.0\nT_unburnt = 0.0\n"
                                    "T_burnt = 4000.0\nefficiency = \"charlette\"\n"
                                    "subgrid_velocity = \"eddy_viscosity\"\nC_u = 26.0\nefficiency_max = 1.01\n");
    const std::string still = N_DIM == 3 ? "u = [\"0.0\", \"0.0\", \"0.0\"]\n" : "u = [\"0.0\", \"0.0\"]\n";
    input.replace(input.find(still), still.size(),
                  N_DIM == 3 ? "u = [\"30 * sin(157.08 * y) * cos(78.54 * z)\", \"25 * sin(157.08 * z + 0.4) * cos(157.08 * x)\", "
                               "\"20 * sin(157.08 * x + 1.1)\"]\n"
                             : "u = [\"30 * sin(157.08 * y)\", \"25 * sin(157.08 * x + 0.4) + 10 * cos(157.08 * y)\"]\n");
    Solver solver;
    solver.init(parse_toml(input));
    solver.run();
    solver.copy_device_to_host();
    ThickenedFlame tf = flame();
    tf.delta_L = 2e-3;
    tf.T_u = 0.0;
    tf.T_b = 4000.0;
    const auto & fields = solver.get_tfles_fields();
    const auto & sgs = solver.get_les_coefficients();
    const auto & transport = solver.get_cell_transport();
    const auto m = solver.get_mesh();
    uint32_t capped = 0;
    for (uint32_t c = 0; c < m->n_owned(); c++) {
        const double rho = double(solver.h_conservatives(c, 0)), delta = std::pow(double(m->h_cell_volume(c)), 1.0 / N_DIM);
        const double E = tf.wrinkling(double(fields(c, 0)), 26.0 * double(sgs(c, 0)) / (rho * delta),
                                      double(transport(c, 0)) / rho);
        EXPECT_LE(double(fields(c, 1)), 1.01 * (1.0 + precision_tol<double>(1e-15, 1e-7))) << c;
        EXPECT_NEAR(double(fields(c, 1)), std::min(E, 1.01), precision_tol<double>(1e-7, 1e-5)) << c;
        capped += E > 1.01;
    }
    EXPECT_GT(capped, m->n_owned() / 2);
}

TEST(ThickenedFlame, ReactionSensorInputErrors) {
    const std::string table = flame_table("errors", {{{0.0, 2.0, 1e-3, 1.0}, {0.1, 1.0, 3e-3, 1.0}}});
    const std::string unordered = flame_table("unordered", {{{0.1, 2.0, 1e-3, 1.0}, {0.0, 1.0, 3e-3, 1.0}}});
    const std::string base = "[les.combustion]\nmodel = \"tfles\"\nsensor = \"reaction\"\n";
    const std::string streams = "fuel = {X = {H2 = 1.0}}\noxidizer = {X = {O2 = 1.0, N2 = 3.76}}\n";
    const std::string bad[] = {
        reaction_combustion(table, "efficiency = \"dynamic\"\n"),  // the dynamic procedure needs one fresh gas
        reaction_combustion(table, "delta_L = 1e-3\n"),            // the table gives the flames
        reaction_combustion(table, "efficiency_max = 0.5\n"),
        reaction_combustion(table, "sensor_species = \"XX\"\n"),
        reaction_combustion(unordered),
        base + streams,                                          // no flame_table
        base + "flame_table = \"" + table + "\"\nfuel = {X = {H2 = 1.0}}\n",  // one stream
        "[les.combustion]\nmodel = \"tfles\"\nsensor = \"pressure\"\n",
    };
    for (const std::string & combustion : bad) {
        Solver s;
        EXPECT_THROW(s.init(parse_toml(uniform_box("n_steps = 1\ndt = 1e-6\n", combustion))), InputError) << combustion;
    }
}

TEST(PartiallyStirredReactor, FractionOfTheChemicalAndMixingTimes) {
    PartiallyStirredReactor pasr;
    const double rho_cp_T = 5e5, q = 2e9, nu = 2e-4;
    // kappa = tau_c / (tau_c + tau_mix), tau_c = rho cp T / |q|, tau_mix = Delta^2 / (nu + nu_t)
    const double tau_c = rho_cp_T / q, tau_mix = 1e-8 / (nu + 3e-4);
    EXPECT_NEAR(pasr.fraction(rho_cp_T, q, 1e-4, nu, 3e-4), tau_c / (tau_c + tau_mix), 1e-14);
    EXPECT_EQ(pasr.fraction(rho_cp_T, -q, 1e-4, nu, 3e-4), pasr.fraction(rho_cp_T, q, 1e-4, nu, 3e-4));
    // Resolved mixing (the DNS limit) or no reaction: the rates of the filtered state
    EXPECT_GT(pasr.fraction(rho_cp_T, q, 1e-9, nu, 0.0), 1.0 - 1e-9);
    EXPECT_EQ(pasr.fraction(rho_cp_T, 0.0, 1e-2, nu, 0.0), 1.0);
    // Fast chemistry: the heat release kappa q tends to the mixing-limited rho cp T / tau_mix
    const double limited = rho_cp_T / (1e-6 / nu);
    EXPECT_NEAR(pasr.fraction(rho_cp_T, 1e20, 1e-3, nu, 0.0) * 1e20, limited, 1e-6 * limited);
    pasr.C_mix = 2.0;
    EXPECT_NEAR(1.0 / pasr.fraction(rho_cp_T, q, 1e-4, nu, 3e-4) - 1.0, 2.0 * tau_mix / tau_c, 1e-12 * tau_mix / tau_c);
}


TEST(PartiallyStirredReactor, ReactionRatesAreScaledByTheReactingFraction) {
    // A step of dt with PaSR is the chemistry of a step of kappa dt without it; kappa follows
    // tau_mix ~ C_mix Delta^2 / nu (a uniform state has no SGS viscosity) across meshes and constants
    const std::string pasr = "[les.combustion]\nmodel = \"pasr\"\n";
    const double h = 0.01;
    auto mixed = uniform_cells(h, "n_steps = 1\ndt = 2e-6\n", pasr);
    const double kappa = double(mixed->get_chem_time_scale()(0));
    EXPECT_GT(kappa, 0.02);
    EXPECT_LT(kappa, 0.98);
    auto coarse = uniform_cells(2 * h, "n_steps = 1\ndt = 2e-6\n", pasr);
    EXPECT_NEAR(1.0 / double(coarse->get_chem_time_scale()(0)) - 1.0, 4.0 * (1.0 / kappa - 1.0),
                precision_tol<double>(1e-9, 1e-6) / kappa);
    auto slow = uniform_cells(h, "n_steps = 1\ndt = 2e-6\n", pasr + "C_mix = 2.0\n");
    EXPECT_NEAR(1.0 / double(slow->get_chem_time_scale()(0)) - 1.0, 2.0 * (1.0 / kappa - 1.0),
                precision_tol<double>(1e-9, 1e-6) / kappa);
    std::ostringstream run;
    run << std::setprecision(17) << "n_steps = 1\ndt = " << 2e-6 * kappa << "\n";
    auto plain = uniform_cells(h, run.str(), "");
    auto initial = uniform_cells(h, SETUP_ONLY, "");
    double change = 0.0, diff = 0.0;
    for (uint32_t k = 0; k < mixed->get_species_names().size(); k++) {
        change = std::max(change, std::abs(double(plain->h_species(0, k) - initial->h_species(0, k))));
        diff = std::max(diff, std::abs(double(mixed->h_species(0, k) - plain->h_species(0, k))));
    }
    EXPECT_GT(change, 1e-7);
    EXPECT_LT(diff, precision_tol<double>(1e-6, 1e-4) * change);
}
