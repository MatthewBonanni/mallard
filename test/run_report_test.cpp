/**
 * @file run_report_test.cpp
 * @brief The setup banner, the progress table, the summary and the health section of a run.
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 */

#include <gtest/gtest.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "common.h"
#include "comm.h"
#include "data_paths.h"
#include "les.h"
#include "log.h"
#include "pasr.h"
#include "physics.h"
#include "run_report.h"
#include "step_control.h"
#include "tfles.h"
#include "units.h"

namespace {

const ProgressColumns ALL{true, true, true};

ProgressRow typical() {
    return {.step = 1200, .t = 0.0123, .dt = 1.1e-5, .done = 0.4, .wall_per_step = 0.035, .cells_per_second = 4.52e5,
            .eta = 3725.2, .min_rho = 0.0812, .min_p = 9.87e4, .max_mach = 1.879, .troubled = 0.0734, .min_T = 298.4,
            .max_T = 2401.7, .sum_Y_error = 3.1e-15, .reacting = 0.215, .chemistry_steps = 37,
            .written = "7 vtkhdf, 1 restart"};
}

/** @brief The text, or rewrites the golden file with MALLARD_UPDATE_GOLDEN=1. */
void expect_golden(const std::string & text, const std::string & name) {
    const std::filesystem::path golden = std::filesystem::path(source_dir()) / "test" / "data" / "run" / name;
    if (const char * update = std::getenv("MALLARD_UPDATE_GOLDEN"); update && std::string(update) == "1") {
        std::filesystem::create_directories(golden.parent_path());
        std::ofstream(golden) << text;
    }
    std::ifstream file(golden);
    ASSERT_TRUE(file) << golden;
    const std::string expected((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    EXPECT_EQ(text, expected) << "the text differs from " << golden << "; MALLARD_UPDATE_GOLDEN=1 updates it";
}

std::string progress_text(const units::System system) {
    units::set_system(system);
    const report::Stream table = progress_stream(ALL, false);
    report::Text legend(false);
    legend.note(progress_legend(ALL));
    std::string text = legend.str();
    for (const std::string & line : table.header()) text += line + "\n";
    ProgressRow first = typical();
    first.step = 0;
    first.done = 0.0;
    first.wall_per_step = first.eta = -1.0;
    first.written = "";
    text += table.row(progress_cells(ALL, first)) + "\n";
    text += table.row(progress_cells(ALL, typical())) + "\n";
    units::set_system(units::System::SI);
    return text;
}

} // namespace

// Guards every column, unit and format of the progress table, and the units row of a nondimensional case
TEST(RunReport, ProgressTableMatchesTheGolden) {
    expect_golden(progress_text(units::System::SI) + "\n" + progress_text(units::System::NONDIMENSIONAL),
                  "progress.txt");
}

TEST(RunReport, EveryRowKeepsTheColumnsAligned) {
    const report::Stream table = progress_stream(ALL, false);
    const std::string names = table.header()[0];
    const size_t written = names.find("written");
    ProgressRow wide = typical();
    wide.step = 123'456'789;
    wide.eta = 999.0 * 3600.0;
    wide.min_rho = -1.234e-30;
    wide.min_p = -9.876e+30;
    wide.max_mach = 123.456;
    wide.wall_per_step = 12345.0;
    wide.troubled = wide.reacting = 1.0;
    wide.min_T = wide.max_T = 99999.9;
    wide.sum_Y_error = -1.0e-10;
    wide.chemistry_steps = 99999;
    ProgressRow small = typical();
    small.wall_per_step = 1.2e-3;
    small.min_p = -3.2;
    small.max_mach = 0.05;
    small.min_T = 50.0;
    small.troubled = 0.0;
    const auto points = [](const std::string & line) {
        std::vector<size_t> at;
        for (size_t i = line.find('.'); i != std::string::npos; i = line.find('.', i + 1)) at.push_back(i);
        return at;
    };
    const std::vector<size_t> typical_points = points(table.row(progress_cells(ALL, typical())));
    for (const ProgressRow & row : {typical(), wide, small}) {
        const std::string line = table.row(progress_cells(ALL, row));
        EXPECT_EQ(line.find(row.written), written) << line;
        EXPECT_EQ(points(line), typical_points) << "a decimal point out of its column: " << line;
    }
}

TEST(RunReport, ValuesAreBareAndTheirUnitsInTheUnitsRow) {
    const report::Stream table({{"t", "s", 8}, {"written", "files", 0, report::Column::Kind::TEXT}}, false);
    EXPECT_NO_THROW(table.row({"1.5e-03", "2 vtu"}));
    EXPECT_THROW(table.row({"1.5 ms", "2 vtu"}), std::logic_error);
    EXPECT_THROW(table.row({"1.5e-03"}), std::logic_error);
    EXPECT_THROW(report::Stream({{"t", "", 8}}, false), std::logic_error);
}

TEST(RunReport, WrittenFilesAreCountedByKindUntilTheNextRow) {
    if (!comm::is_root()) GTEST_SKIP() << "rank 0 counts the files";
    logging::take_written();
    logging::written(4, 0.1, "vtu", "a_000004.vtu", "interval", "a");
    logging::written(5, 0.2, "restart", "r_000005.restart", "interval", "r");
    logging::written(8, 0.3, "vtu", "a_000008.vtu", "interval", "a");
    EXPECT_TRUE(logging::written_pending());
    EXPECT_EQ(logging::take_written(), "2 vtu, 1 restart");
    EXPECT_FALSE(logging::written_pending());
    EXPECT_EQ(logging::take_written(), "");
}

TEST(RunReport, NumbersOfAColumnShareTheirDecimalPoint) {
    const std::vector<std::string> column = logging::align_decimals(
        {"1.5", "-12.25", "1,024", "3e-05", "27.1 kB", "-", "nan", "HLLC", "1 key: see E-KEY-UNUSED"});
    const std::vector<std::string> expected = {"    1.5     ", "  -12.25    ", "1,024       ",
                                               "    3e-05   ", "   27.1   kB", "    -       ",
                                               "  nan       ", "HLLC",         "1 key: see E-KEY-UNUSED"};
    EXPECT_EQ(column, expected);
}

TEST(RunReport, UnitsOfAColumnStartInOneColumn) {
    const std::vector<std::string> column = logging::align_decimals({"27.1 kB", "212 B", "0 B", "80.0 GB", "1.60 GB"});
    const std::vector<std::string> expected = {" 27.1  kB", "212    B ", "  0    B ", " 80.0  GB", "  1.60 GB"};
    EXPECT_EQ(column, expected);
}

TEST(RunReport, UnitsOfSetupPhaseTimesStartInOneColumn) {
    if (!comm::is_root()) GTEST_SKIP() << "phase lines print on rank 0";
    std::ostringstream out;
    std::streambuf * const saved = std::cout.rdbuf(out.rdbuf());
    for (const auto & [name, seconds] : std::vector<std::pair<const char *, double>>{
             {"boundaries", 260.0e-6}, {"numerics", 827.0e-6}, {"output", 5.36e-3}, {"mesh", 12.3}, {"long", 125.0}}) {
        logging::begin_phase(name);
        logging::end_phase(seconds);
    }
    std::cout.rdbuf(saved);
    std::vector<std::string> times;
    std::istringstream lines(out.str());
    // A phase another test left open is closed by the first begin_phase with a bare newline
    const size_t at = 2 + logging::KEY_WIDTH + 10;
    for (std::string l; std::getline(lines, l);) {
        if (!l.empty()) times.push_back(l.substr(at));
    }
    const std::string one_us = logging::duration(1.0e-6), us = one_us.substr(one_us.find(' ') + 1);
    const std::vector<std::string> expected = {"260    " + us, "827    " + us, "  5.36 ms", " 12.3  s", "   2m 05s"};
    EXPECT_EQ(times, expected);
}

TEST(RunReport, ACountOfOneTakesTheSingular) {
    EXPECT_EQ(logging::count(1, "cell"), "1 cell");
    EXPECT_EQ(logging::count(0, "cell"), "0 cells");
    EXPECT_EQ(logging::count(1234, "boundary face"), "1,234 boundary faces");
}

// Guards the summary's and the health section's tables, units and what they leave out
TEST(RunReport, SummaryAndHealthMatchTheGolden) {
    if (N_DIM != 2) GTEST_SKIP() << "the golden is of a 2D run (points with two coordinates)";
    RunSummary s{.outcome = "finished",
                 .stop = "t_stop = 0.2 reached",
                 .step = 1822,
                 .steps = 1822,
                 .t = 0.2,
                 .n_cells = 460'800,
                 .total = 125.3,
                 .setup = 4.1,
                 .stepping = 117.6,
                 .diagnostics = 0.0,
                 .output = 3.6,
                 .reacting = true,
                 .chemistry = 61.2,
                 .chemistry_slowest = 61.2,
                 .chemistry_mean = 55.0,
                 .chemistry_sent = 0.123,
                 .rejected_counted = true,
                 .rejected = 3,
                 .writers = true,
                 .bytes = 8.14e9,
                 .writing = 12.5,
                 .hashing = 3.4,
                 .hash_queue = 0.2,
                 .background = true,
                 .files = {{"vtkhdf", 11, "solut/dmr.vtkhdf.series"},
                           {"restart", 10, "last restart_001822.restart"},
                           {"forces", 0, "forces_wall.csv"}}};
    health::Report h;
    h.margins_run = {{"rho", 1.38, {0.84, 0.022, 0.0}, 1800, true}, {"p", 0.999, {0.84, 0.022, 0.0}, 1800, true},
                     {"T", 0.713, {1.19, 0.978, 0.0}, 400, true}};
    h.activity = {{"troubled_cells", 0.0743, 0.0612, 0.0911}};
    h.repairs_run = {{"positivity", 12, 7, {}}};
    h.balance_run = {{"mass", 1.0, 2.2e-14, 0.0, 0.0, 0.0, 1.0, true, ""}};
    h.timing = {{"output_sync", 3.63e-5, 3.1e-5, 3.63e-5}};
    report::Text text(false);
    summary_section(text, s);
    health_section(text, h);
    expect_golden(text.str(), "summary_2d.txt");
}

/** @brief A Physics and a Numerics section from the components' summaries, as Solver::print_setup builds them. */
std::vector<SetupSection> component_sections(const bool thickened_flame) {
    Euler gas = Euler::from_reference(1.4_r, 101325.0_r, 288.15_r, 1.225_r);
    gas.viscosity_model = ViscosityModel::SUTHERLAND;
    gas.mu_ref = 1.716e-5_r;
    LES les{.model = SGSModel::WALE, .C = 0.5_r};
    ThickenedFlame flame{.delta_L = 4.0e-4, .s_L = 0.38, .T_u = 300.0, .T_b = 2200.0};
    flame.efficiency = ThickenedFlame::Efficiency::CHARLETTE;
    flame.beta = 0.5;
    flame.eddy_viscosity_velocity = true;
    StepController controller;
    controller.init(1.0e-6_r, 1.0e-4_r, {0.64_r, -0.31_r, 0.04_r}, 3);
    SetupSection physics{.title = "Physics"};
    physics.add(gas.summary());
    SetupSection numerics{.title = "Numerics"};
    numerics.add(controller.summary());
    numerics.add(les.summary());
    numerics.add(thickened_flame ? flame.summary() : PartiallyStirredReactor{}.summary());
    return {physics, numerics};
}

// Guards the setup banner's sections: settings, quantities with units, the mesh's ranges and partition, the
// boundaries' and the outputs' tables, the components' constants
TEST(RunReport, SetupBannerMatchesTheGolden) {
    if (N_DIM != 2) GTEST_SKIP() << "the golden is of a 2D mesh (two extents, cell areas)";
    MeshSetup mesh{.settings = {{"Type", "file mesh.msh"}, {"Cell order", "Hilbert curve"}},
                   .cells = {{"tri", 300'000}, {"quad", 160'800}},
                   .faces = 692'400,
                   .boundary_faces = 2'400,
                   .lo = {0.0, -0.5, 0.0},
                   .hi = {4.0, 1.0, 0.0},
                   .size_min = 8.681e-6,
                   .size_max = 3.4e-5,
                   .partition = MeshSetup::Partition{.partitioner = "multi-jagged",
                                                     .exchange = "MPI",
                                                     .ranks = 3,
                                                     .halo_layers = 2,
                                                     .owned_min = 151'000,
                                                     .owned_max = 157'000,
                                                     .halo_max = 4'200,
                                                     .cut_faces = 1'900,
                                                     .layer1_max = 1'300,
                                                     .layer1_all = 3'800,
                                                     .received_max = 2'600,
                                                     .received_all = 7'600}};
    SetupSection numerics{.title = "Numerics", .settings = {{"Riemann solver", "HLLC"}, {"Time integrator", "SSPRK3"}}};
    numerics.quantities = time_quantities({.use_cfl = false, .dt = 1.0e-5, .controlled = true, .n_steps = 5'000,
                                           .t_stop = 0.2, .wall_stop = 3600.0});
    SetupSection cfl{.title = "Time step at a CFL number"};
    cfl.quantities = time_quantities({.use_cfl = true, .cfl = 0.8});
    SetupSection boundaries{.title = "Boundaries"};
    boundaries.tables.push_back(boundary_table({{"inlet", "dirichlet", 240, "u from inflow.csv", "synthetic, 5% intensity"},
                                                {"wall", "no_slip_wall", 960, "isothermal 300 K", ""}}));
    SetupSection output{.title = "Output"};
    output.tables.push_back(output_table({{.kind = "progress", .file = "", .steps = 200, .contents = ""},
                                          {.kind = "vtkhdf", .file = "solut/flow.vtkhdf", .seconds = 2.0e-3,
                                           .contents = "RHO, P"},
                                          {.kind = "forces", .file = "forces_wall.csv", .steps = 10, .contents = "wall"},
                                          {.kind = "statistics", .file = "", .contents = "from t = 0.1 s"}}));
    report::Text si(false);
    setup_text(si, {mesh_section(mesh), numerics, cfl, boundaries, output});
    setup_text(si, component_sections(true));
    units::set_system(units::System::NONDIMENSIONAL);
    numerics.quantities = time_quantities({.use_cfl = false, .dt = 1.0e-5, .t_stop = 0.2});
    report::Text nondimensional(false);
    setup_text(nondimensional, {mesh_section(mesh), numerics});
    setup_text(nondimensional, component_sections(false));
    units::set_system(units::System::SI);
    expect_golden(si.str() + "\n" + nondimensional.str(), "setup_2d.txt");
}
