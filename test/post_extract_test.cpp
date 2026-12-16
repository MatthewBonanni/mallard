/**
 * @file post_extract_test.cpp
 * @brief mallard post extract: probes of existing output are the run's own probes at those steps.
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include "cli.h"
#include "comm.h"
#include "commands.h"
#include "data_writer.h"
#include "memory_tracker.h"
#include "mesh_block.h"
#include "output_reader.h"
#include "scratch.h"
#include "solver.h"
#include "test_fixtures.h"
#include "test_utils.h"

constexpr double ROUNDING = std::max(1e-12, 4.0 * double(std::numeric_limits<rtype>::epsilon()));

namespace {

namespace fs = std::filesystem;

std::string fresh_dir(const std::string & name) {
    const std::string dir = (scratch_dir() / ("extract_" + name)).string();
    comm::barrier();
    if (comm::is_root()) fs::remove_all(dir);
    comm::barrier();
    return dir;
}

bool vtkhdf() { return have_hdf5() && (comm::size() == 1 || have_parallel_hdf5()); }

const std::string BOX = N_DIM == 3 ? "{type = \"box\", center = [0.5, 0.5, 0.5], size = [0.4, 0.2, 0.6]}"
                                   : "{type = \"rectangle\", center = [0.5, 0.5], size = [0.4, 0.2]}";

const std::string FRONT = "{type = \"isosurface\", field = \"RHO\", value = 1.1}";

const std::string DENSE = "{type = \"where\", condition = \"RHO > 1.1\"}";

/** @brief A periodic box with a curve probe of point values, a region probe and restart files and snapshots every 2 steps. */
std::string case_input(const std::string & dir, uint32_t n) {
    std::ostringstream s;
    s << "[run]\nn_steps = 4\ndt = 1.0e-3\n[mesh]\ntype = \"cartesian\"\nNx = " << n << "\nNy = " << n
      << "\nLx = 1.0\nLy = 1.0\ncell_order = \"hilbert\"\n";
    if (N_DIM == 3) s << "Nz = 4\nLz = 1.0\n[[periodic]]\nzones = [\"back\", \"front\"]\n";
    s << "[[periodic]]\nzones = [\"left\", \"right\"]\n[[periodic]]\nzones = [\"bottom\", \"top\"]\n"
      << "[initialize]\ntype = \"analytical\"\nrho = \"1.0 + 0.2 * sin(2 * pi * x) * sin(2 * pi * y)\"\n"
      << "u = " << (N_DIM == 3 ? "[\"0.3\", \"-0.1\", \"0.2\"]" : "[\"0.3\", \"-0.1\"]") << "\np = \"1.0\"\n"
      << "[numerics]\nriemann_solver = \"HLLC\"\ntime_integrator = \"SSPRK3\"\n"
      << "[numerics.face_reconstruction]\ntype = \"MUSCL\"\n"
      << "[physics]\ntype = \"euler\"\ngamma = 1.4\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\n"
      << "[output]\ncheck_interval = 1000000\nrun_log = \"\"\n"
      << "[[probes]]\nname = \"line\"\ntype = \"line\"\nstart = " << (N_DIM == 3 ? "[0.1, 0.3, 0.5]" : "[0.1, 0.3]")
      << "\nend = " << (N_DIM == 3 ? "[0.9, 0.6, 0.5]" : "[0.9, 0.6]")
      << "\nn_points = 7\nfields = [\"RHO\", \"U\", \"P\"]\nsampling = \"point\"\ninterval = 2\n"
      << "file = \"" << dir << "/probe_line.csv\"\n"
      << "[[probes]]\nname = \"box\"\nregion = " << BOX << "\nfields = [\"RHO\", \"T\", \"P\"]\n"
      << "time_interval = 0.002\nreductions_file = \"" << dir << "/probe_box_reductions.csv\"\n"
      << "[[probes]]\nname = \"front\"\nregion = " << FRONT << "\nfields = [\"RHO\", \"MASS_FLUX\"]\n"
      << "reductions = [\"integral\", \"mean\"]\ninterval = 2\nreductions_file = \"" << dir
      << "/probe_front_reductions.csv\"\n"
      << "[[write_data]]\nprefix = \"" << dir << "/restart\"\nformat = \"restart\"\ninterval = 2\n"
      << "[[write_data]]\nprefix = \"" << dir << "/dense\"\nformat = \"vtu\"\nregion = " << DENSE
      << "\nfields = [\"RHO\", \"U\", \"P\"]\ninterval = 2\n"
      << "[[write_data]]\nprefix = \"" << dir << "/front\"\nformat = \"vtu\"\nregion = " << FRONT
      << "\nfields = [\"RHO\", \"U\", \"P\"]\ninterval = 2\n";
    if (vtkhdf()) {
        s << "[[write_data]]\nprefix = \"" << dir << "/flow\"\nformat = \"vtkhdf\"\nfields = [\"RHO\", \"U\", \"P\"]\n"
          << "interval = 2\n";
    }
    return s.str();
}

/** @brief Runs the case; afterwards every rank can read its files. */
std::string run_dir() {
    const std::string dir = fresh_dir("run");
    Solver solver;
    solver.init(parse_toml(case_input(dir, 16)));
    solver.run();
    comm::barrier();
    return dir;
}

/** @brief The data rows of a CSV file, as text. */
std::vector<std::string> rows(const std::string & file) {
    std::ifstream in(file);
    std::vector<std::string> out;
    std::string line;
    std::getline(in, line);
    while (std::getline(in, line)) {
        if (!line.empty() && line[0] != '#') out.push_back(line);
    }
    return out;
}

/** @brief The rows of the run's probe file from step 2 on: those of the snapshots after the first. */
std::vector<std::string> after_step_0(const std::string & file) {
    std::vector<std::string> out;
    for (const std::string & r : rows(file)) {
        if (!r.starts_with("0,")) out.push_back(r);
    }
    return out;
}

/** @brief Runs mallard post extract; errors, if any, of rank 0 in errors, and its standard output in printed. */
int extract(const std::vector<std::string> & words, std::string * errors = nullptr, std::string * printed = nullptr) {
    cli::Args args;
    std::string error;
    EXPECT_TRUE(cli::parse(*cli::command("post extract"), words, args, error)) << error;
    std::ostringstream report, messages;
    std::streambuf * out = std::cout.rdbuf(report.rdbuf());
    std::streambuf * err = std::cerr.rdbuf(messages.rdbuf());
    const int status = post_extract(args);
    std::cout.rdbuf(out);
    std::cerr.rdbuf(err);
    if (errors) *errors = messages.str();
    if (printed) *printed = report.str();
    comm::barrier();
    return status;
}

std::string slurp(const std::string & file) {
    std::ifstream in(file, std::ios::binary);
    std::stringstream s;
    s << in.rdbuf();
    return s.str();
}

std::vector<double> numbers(const std::string & row) {
    std::vector<double> out;
    std::stringstream s(row);
    std::string cell;
    while (std::getline(s, cell, ',')) out.push_back(std::stod(cell));
    return out;
}

} // namespace

TEST(PostExtractTest, RestartFilesGiveTheRunsProbesBitForBit) {
    const std::string run = run_dir();
    const std::string out = fresh_dir("restart");
    ASSERT_EQ(extract({run + "/restart_000000.restart", run + "/restart_000002.restart", run + "/restart_000004.restart",
                       "--steps", "2,4", "-o", out}),
              0);
    EXPECT_EQ(rows(out + "/probe_line.csv"), after_step_0(run + "/probe_line.csv"));
    EXPECT_EQ(rows(out + "/probe_box_reductions.csv"), after_step_0(run + "/probe_box_reductions.csv"));
    EXPECT_FALSE(fs::exists(out + "/restart_000002.restart"));

    // The input's region, given on the command line, is the same probe
    const std::string region = fresh_dir("region");
    ASSERT_EQ(extract({run + "/restart_000004.restart", "--region", BOX, "--fields", "RHO,T,P", "--name", "b", "-o",
                       region}),
              0);
    EXPECT_EQ(rows(region + "/probe_b_reductions.csv"), std::vector<std::string>{rows(run + "/probe_box_reductions.csv").back()});

    // Regions of the solution are those of the file's solution
    EXPECT_EQ(rows(out + "/probe_front_reductions.csv"), after_step_0(run + "/probe_front_reductions.csv"));
    const std::string front = fresh_dir("front");
    ASSERT_EQ(extract({run + "/restart_000002.restart", "--region", FRONT, "--fields", "RHO,MASS_FLUX", "--reductions",
                       "integral,mean", "--name", "f", "-o", front}),
              0);
    EXPECT_EQ(rows(front + "/probe_f_reductions.csv"), std::vector<std::string>{after_step_0(run + "/probe_front_reductions.csv").front()});
}

TEST(PostExtractTest, SnapshotsOfRegionsOfTheSolutionAreTheRunsBitForBit) {
    // The cells of a where region and the elements of an isosurface, placed on each restart file's state
    const std::string run = run_dir();
    if (comm::size() > 1) GTEST_SKIP() << "VTU snapshots of several ranks are pieces in each run's own order";
    for (const auto & [name, region, piece] : {std::tuple{"dense", DENSE, ".vtu"}, std::tuple{"front", FRONT, ".vtp"}}) {
        const std::string out = fresh_dir(std::string("snapshot_") + name);
        ASSERT_EQ(extract({run + "/restart_000002.restart", run + "/restart_000004.restart", "--snapshot", "vtu",
                           "--region", region, "--fields", "RHO,U,P", "--name", name, "-o", out}),
                  0);
        for (const char * step : {"_000002", "_000004"}) {
            const std::string mine = slurp(out + "/" + name + step + piece);
            EXPECT_GT(mine.size(), 1000u) << name << step;
            EXPECT_EQ(without_run_metadata(mine), without_run_metadata(slurp(run + "/" + name + step + piece)))
                << name << step;
        }
    }
}

TEST(PostExtractTest, SnapshotsOfPrimitivesGiveTheRunsProbesToRounding) {
    if (!vtkhdf()) GTEST_SKIP() << "VTKHDF snapshots need HDF5, parallel HDF5 on several ranks";
    const std::string run = run_dir();
    const std::string out = fresh_dir("snapshots");
    ASSERT_EQ(extract({run + "/flow.vtkhdf", "--times", "0.001:0.005", "--probe", "line", "-o", out}), 0);
    const std::vector<std::string> expected = after_step_0(run + "/probe_line.csv");
    const std::vector<std::string> got = rows(out + "/probe_line.csv");
    ASSERT_EQ(got.size(), expected.size());
    EXPECT_FALSE(fs::exists(out + "/probe_box_reductions.csv"));
    for (size_t i = 0; i < got.size(); i++) {
        const std::vector<double> a = numbers(got[i]), b = numbers(expected[i]);
        ASSERT_EQ(a.size(), b.size());
        // The step each snapshot's block records
        EXPECT_EQ(a[0], b[0]) << got[i];
        for (size_t c = 1; c < a.size(); c++) EXPECT_NEAR(a[c], b[c], ROUNDING * (1.0 + std::abs(b[c]))) << got[i];
    }
}

TEST(PostExtractTest, StepsAndTimesAreThoseTheFilesRecordNotTheirNames) {
    const std::string run = run_dir();
    const std::string renamed = fresh_dir("renamed");
    if (comm::is_root()) fs::create_directories(renamed);
    std::vector<std::string> files = {"restart_000004.restart"};
    if (vtkhdf()) files.push_back("flow.vtkhdf");
    std::string at_step_4;
    for (const std::string & r : rows(run + "/probe_line.csv")) {
        if (r.starts_with("4,")) at_step_4 = r;
    }
    ASSERT_FALSE(at_step_4.empty());
    for (const std::string & file : files) {
        const std::string misnamed = renamed + "/" + file.substr(0, file.find_first_of("_.")) + "_000099" + fs::path(file).extension().string();
        if (comm::is_root()) fs::copy_file(run + "/" + file, misnamed, fs::copy_options::overwrite_existing);
        comm::barrier();
        const std::string out = fresh_dir("renamed_out_" + fs::path(file).extension().string().substr(1));
        ASSERT_EQ(extract({misnamed, "--latest", "--probe", "line", "-o", out}), 0) << file;
        const std::vector<std::string> got = rows(out + "/probe_line.csv");
        ASSERT_FALSE(got.empty()) << file;
        const std::vector<double> a = numbers(got[0]), b = numbers(at_step_4);
        EXPECT_EQ(a[0], 4.0) << file;
        EXPECT_EQ(a[1], b[1]) << file;
    }
}

TEST(PostExtractTest, BoundaryProbesOfTheRecordedInputAreTheRunsBitForBit) {
    // Without -i, extract reads the input the restart file records: its boundary probes must read back
    const std::string run = fresh_dir("boundary_run");
    std::ostringstream s;
    s << "[run]\nn_steps = 4\ndt = 1.0e-3\n[mesh]\ntype = \"cartesian\"\nNx = 8\nNy = 8\nLx = 1.0\nLy = 1.0\n"
      << (N_DIM == 3 ? "Nz = 4\nLz = 1.0\n[[periodic]]\nzones = [\"back\", \"front\"]\n" : "")
      << "[[periodic]]\nzones = [\"left\", \"right\"]\n"
      << "[[boundaries]]\nname = \"bottom\"\ntype = \"wall_adiabatic\"\n"
      << "[[boundaries]]\nname = \"top\"\ntype = \"wall_adiabatic\"\n"
      << "[initialize]\ntype = \"analytical\"\nrho = \"1.0 + 0.2 * sin(2 * pi * x) * y\"\np = \"1.0\"\nu = "
      << (N_DIM == 3 ? "[\"0.3\", \"0.0\", \"0.1\"]" : "[\"0.3\", \"0.0\"]") << "\n"
      << "[numerics]\nriemann_solver = \"HLLC\"\n[numerics.face_reconstruction]\ntype = \"MUSCL\"\n"
      << "[physics]\ntype = \"euler\"\ngamma = 1.4\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\n"
      << "[output]\ncheck_interval = 1000000\nrun_log = \"\"\n"
      << "[[probes]]\nname = \"bottom\"\nboundary = \"bottom\"\nfields = [\"RHO\", \"P\"]\ninterval = 2\n"
      << "file = \"" << run << "/probe_bottom.csv\"\n"
      << "[[probes]]\nname = \"walls\"\nboundary_type = \"wall\"\nfields = [\"P\"]\ninterval = 2\n"
      << "reductions = [\"integral\"]\nfile = \"" << run << "/probe_walls.csv\"\nreductions_file = \"" << run
      << "/probe_walls_reductions.csv\"\n"
      << "[[probes]]\nname = \"bottom_point\"\nboundary = \"bottom\"\nfields = [\"P\", \"TRACTION_PRESSURE\"]\n"
      << "sampling = \"point\"\ninterval = 2\nfile = \"" << run << "/probe_bottom_point.csv\"\n"
      << "[[write_data]]\nprefix = \"" << run << "/restart\"\nformat = \"restart\"\ninterval = 2\n";
    {
        Solver solver;
        solver.init(parse_toml(s.str()));
        solver.run();
    }
    comm::barrier();
    const std::string out = fresh_dir("boundary");
    for (const char * name : {"bottom", "walls"}) {
        ASSERT_EQ(extract({run + "/restart_000004.restart", "--probe", name, "-o", out}), 0) << name;
    }
    auto at_step_4 = [](const std::string & file) {
        std::vector<std::string> kept;
        for (const std::string & r : rows(file)) {
            if (r.starts_with("4,")) kept.push_back(r);
        }
        return kept;
    };
    for (const char * file : {"/probe_bottom.csv", "/probe_walls.csv", "/probe_walls_reductions.csv"}) {
        const std::vector<std::string> expected = at_step_4(run + file);
        EXPECT_FALSE(expected.empty()) << file;
        EXPECT_EQ(rows(out + file), expected) << file;
    }

    // A boundary zone given as --region is the run's boundary probe of that zone, face quantities included
    const std::string zone = fresh_dir("boundary_zone");
    ASSERT_EQ(extract({run + "/restart_000004.restart", "--region", "bottom", "--fields", "RHO,P", "--name", "bottom",
                       "-o", zone}),
              0);
    ASSERT_EQ(extract({run + "/restart_000004.restart", "--region", "bottom", "--fields", "P,TRACTION_PRESSURE",
                       "--sampling", "point", "--name", "bottom_point", "-o", zone}),
              0);
    for (const char * file : {"/probe_bottom.csv", "/probe_bottom_point.csv"}) {
        const std::vector<std::string> expected = at_step_4(run + file);
        EXPECT_FALSE(expected.empty()) << file;
        EXPECT_EQ(rows(zone + file), expected) << file;
    }
    EXPECT_EQ(rows(zone + "/probe_bottom_reductions.csv").size(), 1u);
}

TEST(PostExtractTest, FileOfAnotherMeshIsAnError) {
    const std::string run = run_dir();
    const std::string dir = fresh_dir("coarse");
    if (comm::is_root()) {
        fs::create_directories(dir);
        std::ofstream(dir + "/input.toml") << case_input(dir, 8);
    }
    comm::barrier();
    std::string errors;
    EXPECT_EQ(extract({run + "/restart_000002.restart", "-i", dir + "/input.toml", "-o", dir + "/out"}, &errors), 1);
    if (comm::is_root()) {
        EXPECT_NE(errors.find(" cells, but the case's mesh has "), std::string::npos) << errors;
        EXPECT_NE(errors.find("docs/guide/running.md#e-extract"), std::string::npos) << errors;
    }
    EXPECT_TRUE(!fs::exists(dir + "/out/probe_line.csv") || rows(dir + "/out/probe_line.csv").empty());
}

TEST(PostExtractTest, TimeAveragedProbesAreSkippedOrRefused) {
    const std::string run = run_dir();
    const std::string dir = fresh_dir("averaged");
    if (comm::is_root()) {
        fs::create_directories(dir);
        std::ofstream(dir + "/input.toml") << case_input(run, 16) << "[statistics]\n"
                                           << "[[probes]]\nname = \"mean\"\ntype = \"line\"\nstart = "
                                           << (N_DIM == 3 ? "[0.1, 0.3, 0.5]" : "[0.1, 0.3]") << "\nend = "
                                           << (N_DIM == 3 ? "[0.9, 0.6, 0.5]" : "[0.9, 0.6]")
                                           << "\nn_points = 3\nfields = [\"P\"]\naverage = true\n";
    }
    comm::barrier();
    const std::string restart = run + "/restart_000002.restart";
    ASSERT_EQ(extract({restart, "-i", dir + "/input.toml", "-o", dir + "/all"}), 0);
    EXPECT_EQ(rows(dir + "/all/probe_line.csv").size(), 7u);
    EXPECT_FALSE(fs::exists(dir + "/all/probe_mean.csv"));
    std::string errors;
    EXPECT_EQ(extract({restart, "-i", dir + "/input.toml", "--probe", "mean", "-o", dir + "/mean"}, &errors), 2);
    if (comm::is_root()) {
        EXPECT_NE(errors.find("averages in time"), std::string::npos) << errors;
    }
}

TEST(PostExtractTest, StencilFieldsAreTheRunsBitForBit) {
    // TENO's sectors, which states read from files need only for these fields; the run's stencil file is not rewritten
    const std::string run = fresh_dir("stencils_run");
    std::string fields, quoted;
    for (const char * f : stencils::FIELDS) {
        fields += (fields.empty() ? "" : ",") + std::string(f);
        quoted += (quoted.empty() ? "\"" : ", \"") + std::string(f) + "\"";
    }
    std::string input = case_input(run, 16);
    input.replace(input.find("type = \"MUSCL\""), 14, "type = \"TENO\"");
    input.replace(input.find("run_log = \"\"\n"), 13, "run_log = \"\"\n" +
                  (vtkhdf() ? "write_stencils = \"" + run + "/stencils.h5\"\n" : std::string()));
    input += "[[write_data]]\nprefix = \"" + run + "/sten\"\nformat = \"vtu\"\nfields = [" + quoted + "]\ninterval = 2\n";
    {
        Solver solver;
        solver.init(parse_toml(input));
        solver.run();
    }
    comm::barrier();
    if (vtkhdf() && comm::is_root()) {
        ASSERT_TRUE(fs::remove(run + "/stencils.h5"));
    }
    comm::barrier();
    const std::string out = fresh_dir("stencils");
    ASSERT_EQ(extract({run + "/restart_000004.restart", "--snapshot", "vtu", "--fields", fields, "--name", "sten", "-o", out}), 0);
    EXPECT_FALSE(fs::exists(run + "/stencils.h5"));
    const output::Contents written = output::open(run + "/sten.pvd"), extracted = output::open(out + "/sten.pvd");
    ASSERT_EQ(written.snapshots.size(), 3u);
    ASSERT_EQ(extracted.snapshots.size(), 1u);
    for (const char * f : stencils::FIELDS) {
        const std::vector<double> a = output::read(written, f, 2), b = output::read(extracted, f, 0);
        ASSERT_EQ(a.size(), b.size()) << f;
        size_t differ = 0;
        for (size_t i = 0; i < a.size(); i++) differ += a[i] != b[i];
        EXPECT_EQ(differ, 0u) << f;
    }
    const std::vector<double> sectors = output::read(extracted, "STENCIL_SECTORS", 0);
    EXPECT_EQ(*std::min_element(sectors.begin(), sectors.end()), N_DIM == 3 ? 6.0 : 4.0);
}

TEST(PostExtractTest, OutputOfStatesHoldsNoTimeSteppingBuffers) {
    const std::string run = run_dir();
    const std::string dir = fresh_dir("buffers");
    const std::vector<std::string> prefixes = {"face_solution", "face_flux", "solution", "rhs", "last_good"};
    auto held = [&](const bool from_file) {
        memory::Tracker tracker;
        Solver solver;
        if (from_file) {
            solver.set_state_reader([&](const Mesh & mesh) {
                return read_restart(run + "/restart_000002.restart",
                                    mesh.h_global_cell_id.empty() ? nullptr : &mesh.h_global_cell_id);
            });
        }
        solver.init(parse_toml(case_input(dir, 16)));
        std::vector<std::string> labels;
        for (const bool device : {true, false}) {
            for (const auto & [label, bytes] : tracker.live(device)) {
                for (const std::string & prefix : prefixes) {
                    if (bytes > 0 && label.starts_with(prefix) && memory::category(label) != memory::Category::MESH) {
                        labels.push_back(label);
                    }
                }
            }
        }
        return labels;
    };
    EXPECT_FALSE(held(false).empty());
    EXPECT_EQ(held(true), std::vector<std::string>{});
}

TEST(PostExtractTest, DecimatedSlicesKeepTheirIntegralsAndStream) {
    if (N_DIM == 2) GTEST_SKIP() << "slices of 2D runs are curves";
    const std::string run = run_dir();
    const std::string plane = "{type = \"cut_plane\", point = [0.5, 0.5, 0.37], normal = [0, 0.3, 1]}";
    const std::vector<std::string> slice = {run + "/restart_000004.restart", "--snapshot", "vtu", "--region", plane,
                                            "--fields", "RHO,P", "--name", "s"};
    const auto with = [&](std::vector<std::string> more) {
        std::vector<std::string> words = slice;
        words.insert(words.end(), more.begin(), more.end());
        return words;
    };
    const std::string full = fresh_dir("slice_full"), coarse = fresh_dir("slice_coarse");
    ASSERT_EQ(extract(with({"-o", full})), 0);
    ASSERT_EQ(extract(with({"--triangles", "60", "-o", coarse})), 0);
    std::string streamed;
    ASSERT_EQ(extract(with({"--triangles", "60", "-o", "-"}), nullptr, &streamed), 0);
    const std::string file = fresh_dir("slice_streamed") + ".vtp";
    if (!comm::is_root()) return;

    const output::Contents a = output::open(full + "/s.pvd"), b = output::open(coarse + "/s.pvd");
    ASSERT_EQ(b.snapshots.size(), 1u);
    EXPECT_EQ(b.snapshots[0].step, 4);
    const output::Geometry ga = output::read_geometry(a, 0), gb = output::read_geometry(b, 0);
    EXPECT_LE(gb.types.size(), 60u);
    EXPECT_GE(gb.types.size(), 30u);
    EXPECT_GT(ga.types.size(), 200u);
    // AREA sums the faces each triangle stands for, and values are their AREA-weighted means: integrals are kept
    const auto integral = [](const output::Contents & c, const std::string & field) {
        const std::vector<double> area = output::read(c, "AREA", 0), v = output::read(c, field, 0);
        double sum = 0.0;
        for (size_t i = 0; i < area.size(); i++) sum += area[i] * (field == "AREA" ? 1.0 : v[i]);
        return sum;
    };
    for (const char * field : {"AREA", "RHO", "P"}) {
        const double expected = integral(a, field);
        EXPECT_NEAR(integral(b, field), expected, 1e-12 * std::abs(expected)) << field;
    }
    // Its points are points of the slice
    for (size_t p = 0; p < gb.points.size(); p += 3) {
        bool found = false;
        for (size_t q = 0; q < ga.points.size() && !found; q += 3) {
            found = ga.points[q] == gb.points[p] && ga.points[q + 1] == gb.points[p + 1] && ga.points[q + 2] == gb.points[p + 2];
        }
        EXPECT_TRUE(found) << "point " << p / 3;
    }

    // Streamed, the same surface and nothing else on standard output
    std::ofstream(file, std::ios::binary) << streamed;
    const output::Contents c = output::open(file);
    EXPECT_EQ(c.snapshots.at(0).step, 4);
    EXPECT_EQ(output::read_geometry(c, 0).connectivity, gb.connectivity);
    EXPECT_EQ(output::read(c, "P", 0), output::read(b, "P", 0));
}

TEST(PostExtractTest, DecimationAndStreamingTakeOneSurfaceSnapshot) {
    const std::string run = run_dir();
    const std::string plane = N_DIM == 3 ? "{type = \"cut_plane\", point = [0.5, 0.5, 0.5], normal = [0, 0, 1]}"
                                         : "{type = \"cut_plane\", point = [0.5, 0.5], normal = [0, 1]}";
    const std::string out = fresh_dir("surface_usage");
    EXPECT_EQ(extract({run + "/restart_000004.restart", "--region", plane, "--triangles", "100", "-o", out}), 2);
    EXPECT_EQ(extract({run + "/restart_000002.restart", run + "/restart_000004.restart", "--snapshot", "vtu",
                       "--region", plane, "-o", "-"}),
              2);
    std::string errors;
    EXPECT_EQ(extract({run + "/restart_000004.restart", "--snapshot", "vtu", "--region", BOX, "--triangles", "100",
                       "-o", out},
                      &errors),
              1);
    if (comm::is_root()) {
        EXPECT_NE(errors.find("not a surface"), std::string::npos) << errors;
    }
}
