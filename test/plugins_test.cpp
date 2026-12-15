/**
 * @file plugins_test.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Plugins (include/mallard/plugin.h): the example plugin's source against the same source as an expression,
 *        in step graphs and on any rank count; its keys checked as Mallard's; and the refusal of a plugin built
 *        for another build.
 * @version 0.1
 * @date 2026-12-13
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include <gtest/gtest.h>
#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "data_paths.h"
#include "mpi_compare.h"
#include "solver.h"
#include "test_fixtures.h"

namespace {

const std::string PLUGIN = MALLARD_TEST_PLUGIN;
const std::string PLUGIN_OTHER_DIM = MALLARD_TEST_PLUGIN_OTHER;

/**
 * @brief Gas at rest in the unit square or cube, closed by symmetry planes, with these sources and plugins; the left
 *        zone's condition is `left` (the keys of its [[boundaries]] entry after the name).
 */
std::string closed_box(const std::string & sources, const std::string & plugins = "plugins = [\"" + PLUGIN + "\"]\n",
                       const std::string & left = "type = \"symmetry\"\n") {
    std::ostringstream s;
    s << plugins << "[run]\nn_steps = 4\ncfl = 0.5\n[mesh]\ntype = \"cartesian\"\nNx = 12\nNy = 12\nLx = 1.0\nLy = 1.0\n";
    if (N_DIM == 3) s << "Nz = 6\nLz = 1.0\n";
    s << "[initialize]\ntype = \"constant\"\nu = " << (N_DIM == 2 ? "[0.0, 0.0]" : "[0.0, 0.0, 0.0]")
      << "\np = 1.0\nT = 1.0\n"
      << "[physics]\ntype = \"euler\"\nunits = \"nondimensional\"\ngamma = 1.4\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\n";
    for (const char * zone : {"left", "right", "bottom", "top", "back", "front"}) {
        if (N_DIM == 2 && (std::string(zone) == "back" || std::string(zone) == "front")) break;
        s << "[[boundaries]]\nname = \"" << zone << "\"\n" << (std::string(zone) == "left" ? left : "type = \"symmetry\"\n");
    }
    s << "[numerics]\nriemann_solver = \"HLLC\"\ntime_integrator = \"SSPRK3\"\n"
      << "[numerics.face_reconstruction]\ntype = \"MUSCL\"\n[output]\ncheck_interval = 1000000\n" << sources;
    return s.str();
}

const std::string CENTER = N_DIM == 2 ? "[0.4, 0.55]" : "[0.4, 0.55, 0.5]";

const std::string BLOB = "[[sources]]\ntype = \"heat_blob\"\nrate = 20.0\nradius = 0.25\ncenter = " + CENTER + "\n";

/** @brief The example plugin's release as an expression, with the plugin's operations in the plugin's order. */
const std::string BLOB_EXPRESSION =
    std::string("[[sources]]\nrhoE = \"20.0 * exp(-((x - 0.4)^2 + (y - 0.55)^2") + (N_DIM == 3 ? " + (z - 0.5)^2" : "") +
    ") / (0.25 * 0.25))\"\n";

const std::string RAMPED = "type = \"ramped_inflow\"\nrho = 1.0\np = 1.0\nspeed = 0.2\nramp = 0.5\n";

/** @brief ramped_inflow as dirichlet expressions, with the plugin's operations in the plugin's order. */
const std::string RAMPED_EXPRESSION = std::string("type = \"dirichlet\"\nrho = \"1.0\"\np = \"1.0\"\nu = [\"0.2 * (1.0 + 0.5 * t)\", \"0.0\"") +
                                      (N_DIM == 3 ? ", \"0.0\"" : "") + "]\n";

/** @brief A periodic box of sheared flow with this [les] table: a mixture of H2, O2 and N2 if mixture. */
std::string les_box(const std::string & les, const bool mixture, const std::string & plugins = "plugins = [\"" + PLUGIN + "\"]\n") {
    std::ostringstream s;
    s << plugins << "[run]\nn_steps = 4\ndt = 2e-7\n[mesh]\ntype = \"cartesian\"\nNx = 8\nNy = 8\nLx = 0.01\nLy = 0.01\n"
      << (N_DIM == 3 ? "Nz = 4\nLz = 0.005\n[[periodic]]\nzones = [\"back\", \"front\"]\n" : "")
      << "[[periodic]]\nzones = [\"left\", \"right\"]\n[[periodic]]\nzones = [\"bottom\", \"top\"]\n"
      << "[initialize]\ntype = \"analytical\"\np = \"1.0e5\"\nT = \"600 + 200 * sin(628.3185307179586 * x)\"\n"
      << "u = [\"30 * sin(628.3185307179586 * y)\", \"-20 * sin(628.3185307179586 * x)\""
      << (N_DIM == 3 ? ", \"10 * cos(628.3185307179586 * (x + y))\"]\n" : "]\n")
      << (mixture ? "X = { H2 = \"0.2 + 0.15 * sin(628.3185307179586 * y)\", O2 = 0.1, N2 = 0.5 }\n" : "")
      << "[numerics]\nriemann_solver = \"HLLC\"\n[numerics.face_reconstruction]\ntype = \"MUSCL\"\n"
      << "[physics]\ntype = \"navier_stokes\"\n"
      << (mixture ? "gas = \"mixture\"\nmechanism = \"" + source_dir() + "/mechanisms/h2o2.yaml\"\n"
                  : "gamma = 1.4\np_ref = 1.0e5\nT_ref = 600.0\nrho_ref = 0.5807200929152149\nmu = 1.8e-5\nPr = 0.71\n")
      << "[output]\ncheck_interval = 1000000\n" << les;
    return s.str();
}

/**
 * @brief Gas flowing right through the unit square or cube, from a symmetry plane on the left to the condition
 *        `right`, at first order. A mixture: nitrogen, with oxygen entering through `left` if it is an inflow.
 */
std::string channel(const std::string & right, const bool mixture, const std::string & left = "type = \"symmetry\"\n",
                    const std::string & plugins = "plugins = [\"" + PLUGIN + "\"]\n") {
    std::ostringstream s;
    s << plugins << "[run]\nn_steps = 6\n" << (mixture ? "dt = 2e-6\n" : "cfl = 0.5\n")
      << "[mesh]\ntype = \"cartesian\"\nNx = 12\nNy = 6\nLx = " << (mixture ? "0.01" : "1.0") << "\nLy = "
      << (mixture ? "0.005" : "0.5") << "\n" << (N_DIM == 3 ? std::string("Nz = 3\nLz = ") + (mixture ? "0.005" : "0.5") + "\n" : "")
      << "[initialize]\ntype = \"analytical\"\nu = " << (N_DIM == 2 ? "[\"" : "[\"") << (mixture ? "40.0" : "0.3")
      << "\", \"0.0\"" << (N_DIM == 3 ? ", \"0.0\"" : "") << "]\n";
    if (mixture) {
        s << "p = \"1.0e5 * (1 + 0.05 * sin(628.3185307179586 * x))\"\nT = \"300.0\"\nX = { N2 = 1.0 }\n"
          << "[physics]\ntype = \"euler\"\ngas = \"mixture\"\nmechanism = \"" << source_dir() << "/mechanisms/h2o2.yaml\"\n";
    } else {
        s << "p = \"1.0 + 0.1 * sin(6.283185307179586 * x)\"\nT = \"1.0\"\n"
          << "[physics]\ntype = \"euler\"\nunits = \"nondimensional\"\ngamma = 1.4\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\n";
    }
    for (const char * zone : {"left", "right", "bottom", "top", "back", "front"}) {
        if (N_DIM == 2 && (std::string(zone) == "back" || std::string(zone) == "front")) break;
        const std::string z = zone;
        s << "[[boundaries]]\nname = \"" << z << "\"\n" << (z == "left" ? left : z == "right" ? right : "type = \"symmetry\"\n");
    }
    s << "[numerics]\npreset = \"first_order\"\n[output]\ncheck_interval = 1000000\n";
    return s.str();
}

/** @brief The conservative state after the input's steps, on the host. */
std::vector<double> state_after(const std::string & input) {
    Solver solver;
    solver.set_distributed(false);
    solver.init(parse_toml(input));
    solver.run();
    solver.copy_device_to_host();
    std::vector<double> out;
    for (uint32_t c = 0; c < solver.get_mesh()->n_owned(); c++) {
        FOR_I_CONSERVATIVE out.push_back(static_cast<double>(solver.h_conservatives(c, i)));
    }
    return out;
}

std::string error_of(const std::string & input) {
    Solver solver;
    solver.set_distributed(false);
    try {
        solver.init(parse_toml(input));
    } catch (const std::exception & e) {
        return e.what();
    }
    return "";
}

} // namespace

TEST(PluginsTest, ASourceStepsAsItsExpressionBitForBit) {
    const std::vector<double> plugin = state_after(closed_box(BLOB));
    const std::vector<double> expression = state_after(closed_box(BLOB_EXPRESSION, ""));
    ASSERT_EQ(plugin.size(), expression.size());
    size_t heated = 0;
    for (size_t i = 0; i < plugin.size(); i++) {
        ASSERT_EQ(plugin[i], expression[i]) << "value " << i;
        if (i % N_CONSERVATIVE == N_DIM + 1 && plugin[i] > 1.0 / 0.4 + 1e-3) heated++;
    }
    EXPECT_GT(heated, 0u);
}

TEST(PluginsTest, ASourceRunsInStepGraphsOnAnyRankCount) {
    expect_matches_serial_with_and_without_step_graphs(closed_box(BLOB));
}

TEST(PluginsTest, ThePluginsKeysAreCheckedAsMallards) {
    // A key the plugin does not read, a required key left out, a unit of another dimension
    EXPECT_NE(error_of(closed_box(BLOB + "radiuss = 0.2\n")).find("sources[0].radiuss"), std::string::npos);
    const std::string no_rate = "[[sources]]\ntype = \"heat_blob\"\ncenter = " + CENTER + "\n";
    EXPECT_NE(error_of(closed_box(no_rate)).find("sources[0].rate"), std::string::npos);
    const std::string meters = "[[sources]]\ntype = \"heat_blob\"\nrate = \"3 m\"\ncenter = " + CENTER + "\n";
    EXPECT_NE(error_of(closed_box(meters)).find("sources[0].rate"), std::string::npos);
    // The plugin's own check, through Keys::fail
    const std::string flat = "[[sources]]\ntype = \"heat_blob\"\nrate = 1.0\ncenter = [0.5]\n";
    EXPECT_NE(error_of(closed_box(flat)).find("has 1 components"), std::string::npos);
}

TEST(PluginsTest, ATypeNeedsItsPluginInTheInput) {
    // Loaded by an earlier input of the process, but not named by this one
    state_after(closed_box(BLOB));
    const std::string error = error_of(closed_box(BLOB, ""));
    EXPECT_NE(error.find("sources[0].type"), std::string::npos) << error;
    EXPECT_NE(error.find("plugins = "), std::string::npos) << error;
}

TEST(PluginsTest, RefusesAPluginBuiltForTheOtherDimension) {
    const std::string error = error_of(closed_box(BLOB, "plugins = [\"" + PLUGIN_OTHER_DIM + "\"]\n"));
    EXPECT_NE(error.find("plugins[0]"), std::string::npos) << error;
    EXPECT_NE(error.find("is built for plugin API 1, " + std::to_string(5 - N_DIM) + "D"), std::string::npos) << error;
}

TEST(PluginsTest, ABoundaryImposesItsStateAsDirichletBitForBit) {
    const std::vector<double> plugin = state_after(closed_box("", "plugins = [\"" + PLUGIN + "\"]\n", RAMPED));
    const std::vector<double> expression = state_after(closed_box("", "", RAMPED_EXPRESSION));
    ASSERT_EQ(plugin.size(), expression.size());
    size_t moving = 0;
    for (size_t i = 0; i < plugin.size(); i++) {
        ASSERT_EQ(plugin[i], expression[i]) << "value " << i;
        if (i % N_CONSERVATIVE == 1 && plugin[i] > 1e-3) moving++;
    }
    EXPECT_GT(moving, 0u);
}

TEST(PluginsTest, ABoundaryRunsInStepGraphsOnAnyRankCount) {
    expect_matches_serial_with_and_without_step_graphs(closed_box("", "plugins = [\"" + PLUGIN + "\"]\n", RAMPED));
}

TEST(PluginsTest, ABoundarysKeysAndTypeAreCheckedAsMallards) {
    const std::string plugins = "plugins = [\"" + PLUGIN + "\"]\n";
    std::string error = error_of(closed_box("", plugins, RAMPED + "speeds = 0.3\n"));
    EXPECT_NE(error.find("speeds"), std::string::npos) << error;
    error = error_of(closed_box("", plugins, "type = \"ramped_inflw\"\nrho = 1.0\np = 1.0\nspeed = 0.2\n"));
    EXPECT_NE(error.find("ramped_inflow"), std::string::npos) << error;
    error = error_of(closed_box("", plugins, "type = \"ramped_inflow\"\nrho = 1.0\np = 1.0\n"));
    EXPECT_NE(error.find("speed"), std::string::npos) << error;
}

TEST(PluginsTest, ABoundaryReadsTheStagesInteriorAsOutletExtrapolationBitForBit) {
    // Fails if the boundary saw the interior of another stage, or the halo before its exchange
    const std::vector<double> plugin = state_after(channel("type = \"zero_gradient\"\n", false));
    const std::vector<double> built_in = state_after(channel("type = \"outlet_extrapolation\"\n", false, "type = \"symmetry\"\n", ""));
    ASSERT_EQ(plugin.size(), built_in.size());
    for (size_t i = 0; i < plugin.size(); i++) ASSERT_EQ(plugin[i], built_in[i]) << "value " << i;
}

TEST(PluginsTest, ABoundaryReadingTheInteriorRunsInStepGraphsOnAnyRankCount) {
    expect_matches_serial_with_and_without_step_graphs(channel("type = \"zero_gradient\"\np = 0.9\n", false));
    expect_matches_serial_with_and_without_step_graphs(channel("type = \"zero_gradient\"\n", true));
}

TEST(PluginsTest, AMixtureBoundarySetsTheCompositionThatEnters) {
    // ramped_inflow of oxygen against inlet_state's, and zero_gradient against outlet_extrapolation; the plugins'
    // exterior gas comes from its temperature on the device, the built-ins' from the host
    const double R_O2 = 8.31446261815324 / 31.998e-3, T = 300.0, p = 1.0e5;
    std::ostringstream ramped;
    ramped.precision(17);
    ramped << "type = \"ramped_inflow\"\nrho = " << p / (R_O2 * T) << "\np = " << p << "\nspeed = 40.0\n"
           << "Y = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]\n";
    const std::string inlet = std::string("type = \"inlet_state\"\nu = [40.0, 0.0") + (N_DIM == 3 ? ", 0.0" : "") +
                              "]\np = 1.0e5\nT = 300.0\nX = { O2 = 1.0 }\n";
    Solver plugin, built_in;
    for (Solver * solver : {&plugin, &built_in}) {
        const bool p_in = solver == &plugin;
        solver->set_distributed(false);
        solver->init(parse_toml(channel(p_in ? "type = \"zero_gradient\"\n" : "type = \"outlet_extrapolation\"\n", true,
                                        p_in ? ramped.str() : inlet, p_in ? "plugins = [\"" + PLUGIN + "\"]\n" : "")));
        solver->run();
        solver->copy_device_to_host();
    }
    const auto & names = plugin.get_species_names();
    const size_t O2 = static_cast<size_t>(std::find(names.begin(), names.end(), "O2") - names.begin());
    double entered = 0.0;
    for (uint32_t c = 0; c < plugin.get_mesh()->n_owned(); c++) {
        FOR_I_CONSERVATIVE {
            const double a = static_cast<double>(plugin.h_conservatives(c, i));
            const double b = static_cast<double>(built_in.h_conservatives(c, i));
            ASSERT_NEAR(a, b, 1e-9 * std::max(1.0, std::fabs(b))) << "cell " << c << ", value " << int(i);
        }
        const double rhoY = static_cast<double>(plugin.h_species(c, O2));
        ASSERT_NEAR(rhoY, static_cast<double>(built_in.h_species(c, O2)), 1e-9) << "cell " << c;
        entered += rhoY;
    }
    EXPECT_GT(entered, 0.0);
}

TEST(PluginsTest, AnSGSModelGivesItsBuiltInTwinsEddyViscosityBitForBit) {
    for (const bool mixture : {false, true}) {
        const std::vector<double> plugin = state_after(les_box("[les]\nmodel = \"strain\"\nC = 0.2\n", mixture));
        const std::vector<double> built_in = state_after(les_box("[les]\nmodel = \"smagorinsky\"\nC = 0.2\n", mixture, ""));
        const std::vector<double> none = state_after(les_box("", mixture, ""));
        ASSERT_EQ(plugin.size(), built_in.size());
        bool differs_from_dns = false;
        for (size_t i = 0; i < plugin.size(); i++) {
            ASSERT_EQ(plugin[i], built_in[i]) << (mixture ? "mixture" : "single gas") << ", value " << i;
            differs_from_dns = differs_from_dns || plugin[i] != none[i];
        }
        EXPECT_TRUE(differs_from_dns) << (mixture ? "mixture" : "single gas");
    }
}

TEST(PluginsTest, AnSGSModelRunsInStepGraphsOnAnyRankCount) {
    expect_matches_serial_with_and_without_step_graphs(les_box("[les]\nmodel = \"strain\"\nC = 0.2\n", false));
}

TEST(PluginsTest, AnSGSModelHasNoDynamicProcedure) {
    std::string error = error_of(les_box("[les]\nmodel = \"strain\"\ndynamic = true\n", false));
    EXPECT_NE(error.find("les.dynamic"), std::string::npos) << error;
    error = error_of(les_box("[les]\nmodel = \"strian\"\n", false));
    EXPECT_NE(error.find("strain"), std::string::npos) << error;
}

TEST(PluginsTest, AnOutputIsCalledWhenDueAndAtTheEndWithTheState) {
    const std::filesystem::path file = std::filesystem::temp_directory_path() / "mallard_plugins_test_energy.csv";
    const std::string output = "[[plugin_outputs]]\ntype = \"energy_log\"\ninterval = 3\nfile = \"" + file.string() + "\"\n";
    // Steps queued on the device too: the host takes the steps the output is due at
    for (const bool graphs : {false, true}) {
        SCOPED_TRACE(graphs ? "step graphs" : "no step graphs");
        std::filesystem::remove(file);
        std::string text = closed_box(BLOB + output);
        text.insert(text.find("[run]\n") + 6, std::string("cuda_graphs = ") + (graphs ? "true" : "false") + "\n");
        Solver solver;
        solver.set_distributed(false);
        solver.set_uncaptured_step_graphs(graphs);
        solver.init(parse_toml(text));
        solver.run();
        solver.copy_device_to_host();
        double total = 0.0;
        for (uint32_t c = 0; c < solver.get_mesh()->n_owned(); c++) {
            total += static_cast<double>(solver.h_conservatives(c, N_DIM + 1)) *
                     static_cast<double>(solver.get_mesh()->h_cell_volume(c));
        }
        std::ifstream in(file);
        std::string line;
        std::vector<uint64_t> steps;
        double last_total = 0.0;
        std::getline(in, line);
        while (std::getline(in, line)) {
            std::stringstream row(line);
            std::string cell;
            std::getline(row, cell, ',');
            steps.push_back(std::stoull(cell));
            std::getline(row, cell, ',');
            std::getline(row, cell, ',');
            std::getline(row, cell, ',');
            last_total = std::stod(cell);
        }
        // At steps 0 and 3, then at the end (step 4)
        EXPECT_EQ(steps, (std::vector<uint64_t>{0, 3, 4}));
        EXPECT_NEAR(last_total, total, 1e-12 * total);
    }
    std::filesystem::remove(file);
}

TEST(PluginsTest, AnOutputsScheduleAndTypeAreCheckedAsMallards) {
    std::string error = error_of(closed_box("[[plugin_outputs]]\ntype = \"energy_log\"\nfile = \"e.csv\"\n"));
    EXPECT_NE(error.find("plugin_outputs[0].interval"), std::string::npos) << error;
    error = error_of(closed_box("[[plugin_outputs]]\ntype = \"energy_lg\"\ninterval = 1\nfile = \"e.csv\"\n"));
    EXPECT_NE(error.find("energy_log"), std::string::npos) << error;
    error = error_of(closed_box("[[plugin_outputs]]\ntype = \"energy_log\"\ninterval = 1\nfile = \"e.csv\"\nfiles = 2\n"));
    EXPECT_NE(error.find("files"), std::string::npos) << error;
}
