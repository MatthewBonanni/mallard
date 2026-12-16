/**
 * @file post_flame_test.cpp
 * @brief mallard post flame: the position, thickness and speeds of a premixed flame from saved states.
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "cli.h"
#include "comm.h"
#include "commands.h"
#include "data_paths.h"
#include "json.h"
#include "mesh_block.h"
#include "output_reader.h"
#include "scratch.h"
#include "solver.h"
#include "test_fixtures.h"
#include "test_utils.h"

namespace {

namespace fs = std::filesystem;

// The stoichiometric H2/air flame at 700 K and 1 atm of preset_validation_test.cpp: a tanh profile of
// half-width W at X_0 burning toward a closed end through gas at rest
const double DELTA = 4.775e-4, TAU = DELTA / 9.7473, LENGTH = 10 * DELTA, X_0 = 3.34e-3, W = 1.2e-4;
const double T_U = 700.0, T_B = 2573.8;

std::string fresh_dir(const std::string & name) {
    const std::string dir = (scratch_dir() / ("flame_" + name)).string();
    comm::barrier();
    if (comm::is_root()) fs::remove_all(dir);
    comm::barrier();
    return dir;
}

struct Case {
    uint32_t cells = 60;      // along the strip: 6 per thermal thickness
    bool along_y = false;     // fresh gas at high y (the mirror image) instead of low x
    std::string stop;         // the [run] line that ends it
    double interval = 0.1 * TAU;  // between restart files
    bool chemistry = true;
    bool snapshots = false;  // also VTKHDF snapshots of what post flame reads, OMEGA_* included
    bool rich = false;       // twice the H2 (equivalence ratio 2), nearly all of it burnt, less than half the O2
    uint32_t across = 1;     // cells along y, h wide; one cell is 10 h wide
    double wrinkle = 0.0;    // amplitude of the sine of one wavelength across y that displaces the profile along x
};

/** @brief The width of the strip across the flame. */
double width(const Case & c) { return (c.across > 1 ? c.across : 10) * LENGTH / c.cells; }

std::string flame_input(const std::string & dir, const Case & c) {
    const double h = LENGTH / c.cells;
    const auto exact = [](double v) {
        std::ostringstream o;
        o << std::setprecision(17) << v;
        return o.str();
    };
    const std::string coordinate =
        c.along_y      ? "(" + std::to_string(LENGTH) + " - y)"
        : c.wrinkle > 0 ? "(x - " + exact(c.wrinkle) + " * sin(" + exact(2 * M_PI / width(c)) + " * y))"
                        : "x";
    const std::string s =
        "0.5 * (1 + tanh((" + coordinate + " - " + std::to_string(X_0) + ") / " + std::to_string(W) + "))";
    std::ostringstream in;
    in << std::setprecision(17) << "[run]\n" << c.stop << "\n"
       << "[mesh]\ntype = \"cartesian\"\nNx = " << (c.along_y ? 1 : c.cells) << "\nNy = " << (c.along_y ? c.cells : c.across)
       << "\nLx = " << (c.along_y ? 10 * h : LENGTH) << "\nLy = " << (c.along_y ? LENGTH : width(c)) << "\n";
    if (N_DIM == 3) in << "Nz = 1\nLz = " << 10 * h << "\n";
    in << "[initialize]\ntype = \"analytical\"\np = \"101325.0\"\nT = \"" << T_U << " + " << T_B - T_U << " * " << s
       << "\"\nu = [\"0.0\", \"0.0\"" << (N_DIM == 3 ? ", \"0.0\"" : "") << "]\nbalance = \"N2\"\n"
       << "Y = { H2 = \"" << (c.rich ? "0.0570448 - 0.0565 * " : "0.0285224 - 0.0263594 * ") << s << "\", O2 = \""
       << (c.rich ? "0.2263540 - 0.1 * " : "0.2263540 - 0.2132528 * ") << s << "\", "
       << "H2O = \"0.2276783 * " << s << "\", OH = \"0.0103755 * " << s << "\", O = \"0.0013623 * " << s << "\", "
       << "H = \"0.0002325 * " << s << "\" }\n";
    const std::string open = c.along_y ? "bottom" : "right";
    for (const std::string zone : {"left", "right", "bottom", "top", "back", "front"}) {
        if (N_DIM == 2 && (zone == "back" || zone == "front")) continue;
        in << "[[boundaries]]\nname = \"" << zone << "\"\n"
           << (zone == open ? "type = \"outlet_pressure\"\np = 101325.0\n" : "type = \"symmetry\"\n");
    }
    in << "[numerics]\npreset = \"reacting\"\ncheck_nan = true\n"
       << "[physics]\ntype = \"navier_stokes\"\ngas = \"mixture\"\nmechanism = \"" << source_dir()
       << "/mechanisms/h2o2.yaml\"\nphase = \"ohmech\"\ntransport = \"mixture_averaged\"\n";
    if (c.chemistry) in << "[chemistry]\nrtol = 1.0e-6\natol = 1.0e-10\n";
    in << "[output]\ncheck_interval = 1000000\nrun_log = \"\"\n"
       << "[[write_data]]\nprefix = \"" << dir << "/restart\"\nformat = \"restart\"\ntime_interval = " << c.interval
       << "\n";
    if (c.snapshots) {
        in << "[[write_data]]\nprefix = \"" << dir << "/flame\"\nformat = \"vtkhdf\"\ntime_interval = " << c.interval
           << "\nfields = [\"RHO\", \"U\", \"T\", \"Y_*\", \"OMEGA_*\"]\n";
    }
    return in.str();
}

void run(const std::string & dir, const Case & c) {
    {
        Solver solver;
        solver.init(parse_toml(flame_input(dir, c)));
        solver.run();
    }
    comm::barrier();
}

std::vector<std::string> restart_files(const std::string & dir) {
    std::vector<std::string> out;
    for (const auto & entry : fs::directory_iterator(dir)) {
        if (entry.path().extension() == ".restart") out.push_back(entry.path().string());
    }
    std::sort(out.begin(), out.end());
    return out;
}

int flame(const std::vector<std::string> & words, std::string & report, std::string * messages_out = nullptr) {
    cli::Args args;
    std::string error;
    EXPECT_TRUE(cli::parse(*cli::command("post flame"), words, args, error)) << error;
    std::ostringstream out, messages;
    std::streambuf * const o = std::cout.rdbuf(out.rdbuf());
    std::streambuf * const e = std::cerr.rdbuf(messages.rdbuf());
    const int status = post_flame(args);
    std::cout.rdbuf(o);
    std::cerr.rdbuf(e);
    report = out.str() + (messages_out ? "" : messages.str());
    if (messages_out) *messages_out = messages.str();
    comm::barrier();
    return status;
}

/** @brief The JSON report of post flame, on every rank (rank 0 prints it). */
json::Value measure(std::vector<std::string> words) {
    words.insert(words.end(), {"--format", "json"});
    std::string report, messages;
    EXPECT_EQ(flame(words, report, &messages), 0) << messages;
    return json::parse(comm::broadcast(report));
}

// Relative tolerance of quantities that are exact up to the build's rounding (the mesh is stored in rtype)
const double EXACT = std::max(1e-10, 64 * static_cast<double>(std::numeric_limits<rtype>::epsilon()));

double number(const json::Value & v, const char * key) {
    const json::Value * x = v.find(key);
    EXPECT_NE(x, nullptr) << key;
    return x ? x->number : std::nan("");
}

} // namespace

TEST(PostFlameTest, ConsumptionSpeedBurnsTheFuelTheStripLoses) {
    // Restart files hold no production rates: post flame computes them from each state. Between two of
    // them, the H2 the strip loses is what burns plus what leaves through the outlet, so the time integral
    // of S_c rho_u (Y_u - Y_b) matches the change of its H2 and the outflow
    const std::string dir = fresh_dir("consumption");
    run(dir, {.stop = "t_stop = " + std::to_string(1.5 * TAU), .snapshots = have_hdf5()});
    std::vector<std::string> files = restart_files(dir);
    files.erase(files.begin(), files.begin() + 5);
    std::vector<std::string> words = files;
    words.insert(words.end(), {"-o", dir + "/out"});
    const json::Value r = measure(words);
    EXPECT_EQ(r.find("fresh_end")->string, "low");
    // Stoichiometric, where O2 is depleted slightly more than H2 relative to its fresh mass fraction: the fuel
    EXPECT_EQ(r.find("species")->string, "H2");
    EXPECT_NEAR(number(r, "equivalence_ratio"), 1.0, 1e-3);
    const std::vector<json::Value> & rows = r.find("snapshots")->array;
    ASSERT_EQ(rows.size(), files.size());
    const double h = LENGTH / 60;
    std::vector<double> t, burnt, inventory, outflow;
    for (size_t k = 0; k < files.size(); k++) {
        const output::Contents c = output::open(files[k]);
        const std::vector<double> rho = output::read(c, "RHO", 0), rho_u = output::read(c, "RHOU_X", 0);
        const std::vector<double> rho_y = output::read(c, "RHOY_H2", 0);
        double m = 0.0;
        for (const double v : rho_y) m += v * h;
        t.push_back(c.snapshots[0].t);
        inventory.push_back(m);
        // The cartesian mesh numbers its cells along x: the last is at the outlet
        outflow.push_back(rho_u.back() * rho_y.back() / rho.back());
        const json::Value & row = rows[k];
        burnt.push_back(number(row, "S_C") * number(row, "RHO_U") * (number(row, "Y_U") - number(row, "Y_B")));
    }
    double burnt_total = 0.0, outflow_total = 0.0;
    for (size_t k = 1; k < t.size(); k++) {
        burnt_total += 0.5 * (burnt[k] + burnt[k - 1]) * (t[k] - t[k - 1]);
        outflow_total += 0.5 * (outflow[k] + outflow[k - 1]) * (t[k] - t[k - 1]);
    }
    const double lost = inventory.front() - inventory.back();
    // Within 1e-4 here; the outflow is 7% of it
    EXPECT_NEAR(burnt_total + outflow_total, lost, 2e-3 * lost);
    std::ifstream table(dir + "/out/flame.csv");
    std::string header;
    std::getline(table, header);
    EXPECT_EQ(header, "step,t,X_F,DELTA_T,DTDX_MAX,S_C,S_D,U_U,T_U,T_B,RHO_U,Y_H2_U,Y_H2_B");
    if (!have_hdf5()) return;
    // Snapshots of the run's own OMEGA_* are read as they are, without the case's chemistry: the same speeds,
    // but for the chemistry half step that restart files hold pending and snapshots applied (fuse_half_steps)
    const double h_cell = LENGTH / 60;
    const json::Value v = measure({dir + "/flame.vtkhdf", "--species", "H2", "-o", dir + "/stored"});
    EXPECT_EQ(v.find("rates")->string, "stored");
    EXPECT_EQ(r.find("rates")->string, "computed");
    const std::vector<json::Value> & stored = v.find("snapshots")->array;
    size_t compared = 0;
    for (const json::Value & a : rows) {
        for (const json::Value & b : stored) {
            if (number(*b.find("snapshot"), "step") != number(*a.find("snapshot"), "step")) continue;
            EXPECT_NEAR(number(b, "S_C"), number(a, "S_C"), 3e-3 * number(a, "S_C"));
            EXPECT_NEAR(number(b, "X_F"), number(a, "X_F"), 0.1 * h_cell);
            compared++;
        }
    }
    EXPECT_EQ(compared, rows.size());
    // The stored path cuts the flame surface on a mesh of its own: the strip's cross-section in every snapshot
    const json::Value f = measure({dir + "/flame.vtkhdf", "--species", "H2", "--surface", "-o", dir + "/surface"});
    const double side = 10 * LENGTH / 60;
    const double cross = N_DIM == 3 ? side * side : side;
    for (const json::Value & row : f.find("snapshots")->array) {
        EXPECT_NEAR(number(row, "A_F"), cross, EXACT * cross);
        EXPECT_NEAR(number(row, "A_P"), cross, EXACT * cross);
    }
}

TEST(PostFlameTest, PositionAndThicknessOfAResolvedTanhProfileAreItsCenterAndTwiceItsWidth) {
    // T = T_u + (T_b - T_u) (1 + tanh((x - X_0) / W)) / 2: midway at X_0, (T_b - T_u) / max dT/dx = 2 W
    const std::string dir = fresh_dir("tanh");
    run(dir, {.cells = 600, .stop = "n_steps = 1"});
    const json::Value r = measure({dir + "/restart_000000.restart", "-o", dir + "/out"});
    const json::Value & row = r.find("snapshots")->array.front();
    EXPECT_NEAR(number(row, "T_U"), T_U, 1e-6 * T_U);
    EXPECT_NEAR(number(row, "T_B"), T_B, 1e-6 * T_B);
    EXPECT_NEAR(number(row, "X_F"), X_0, 1e-3 * W);
    // The largest slope between cell centers h apart underestimates the tangent's by about (h / W)^2 / 12
    EXPECT_NEAR(number(row, "DELTA_T"), 2 * W, 1e-2 * W);
    EXPECT_NEAR(number(row, "DTDX_MAX"), (T_B - T_U) / (2 * W), 1e-2 * (T_B - T_U) / (2 * W));
    EXPECT_GT(number(row, "S_C"), 0.0);
    // A burnt temperature given, as where the burnt gas has not reached equilibrium: the same slope, a thicker
    // flame, and x_f where T crosses midway to it
    const double T_given = T_B + 200.0;
    const json::Value g = measure({dir + "/restart_000000.restart", "--burnt-temperature", std::to_string(T_given),
                                   "-o", dir + "/given"});
    const json::Value & given = g.find("snapshots")->array.front();
    EXPECT_EQ(g.find("burnt_temperature")->string, "given");
    EXPECT_DOUBLE_EQ(number(given, "T_B"), T_given);
    EXPECT_DOUBLE_EQ(number(given, "DTDX_MAX"), number(row, "DTDX_MAX"));
    EXPECT_NEAR(number(given, "DELTA_T"), (T_given - T_U) / number(row, "DTDX_MAX"), 1e-12 * W);
    const double x_mid = X_0 + W * std::atanh(2.0 * (0.5 * (T_U + T_given) - T_U) / (T_B - T_U) - 1.0);
    EXPECT_NEAR(number(given, "X_F"), x_mid, 1e-2 * W);
    // A planar flame's surface is the strip's cross-section, exactly, and the speed per unit area is S_C
    const json::Value p = measure({dir + "/restart_000000.restart", "--surface", "-o", dir + "/surface"});
    const json::Value & flat = p.find("snapshots")->array.front();
    const double side = 10 * LENGTH / 600;
    const double cross = N_DIM == 3 ? side * side : side;
    EXPECT_NEAR(number(flat, "A_F"), cross, EXACT * cross);
    EXPECT_NEAR(number(flat, "A_P"), cross, EXACT * cross);
    EXPECT_NEAR(number(flat, "WRINKLING"), 1.0, EXACT);
    EXPECT_NEAR(number(flat, "S_C_SURFACE"), number(row, "S_C"), EXACT * number(row, "S_C"));
    EXPECT_DOUBLE_EQ(number(flat, "X_F"), number(row, "X_F"));
}

TEST(PostFlameTest, TheSurfaceOfAWrinkledFlameIsTheArcOfItsSine) {
    // The profile displaced along x by a sin(k y), one wavelength across, a k = 1: the isotherm of X_F is that
    // sine, of arc length L_y / (2 pi) int_0^2pi sqrt(1 + cos^2) per unit depth, and it projects onto L_y
    Case c{.cells = 120, .stop = "n_steps = 1", .across = 50};
    const double L_y = width(c), depth = N_DIM == 3 ? 10 * LENGTH / c.cells : 1.0;
    c.wrinkle = L_y / (2 * M_PI);
    const std::string dir = fresh_dir("wrinkled");
    run(dir, c);
    const json::Value r = measure({dir + "/restart_000000.restart", "--surface", "-o", dir + "/out"});
    const json::Value & row = r.find("snapshots")->array.front();
    const int n = 100000;
    double arc = 0.0;
    for (int i = 0; i < n; i++) arc += std::sqrt(1.0 + std::pow(std::cos(2 * M_PI * (i + 0.5) / n), 2)) / n;
    // Watertight: the projection is exact; the area within 2.2e-3 here, 3.3e-4 on a mesh twice as fine
    EXPECT_NEAR(number(row, "A_F"), arc * L_y * depth, 5e-3 * arc * L_y * depth);
    EXPECT_NEAR(number(row, "A_P"), L_y * depth, EXACT * L_y * depth);
    EXPECT_NEAR(number(row, "WRINKLING"), arc, 5e-3 * arc);
}

TEST(PostFlameTest, ARichFlameBurnsItsOxidizer) {
    // Equivalence ratio 2, with the profile burning nearly all its H2 and under half its O2: the oxidizer
    const std::string dir = fresh_dir("rich");
    run(dir, {.cells = 120, .stop = "n_steps = 1", .rich = true});
    const json::Value r = measure({dir + "/restart_000000.restart", "-o", dir + "/out"});
    EXPECT_EQ(r.find("species")->string, "O2");
    EXPECT_NEAR(number(r, "equivalence_ratio"), 2.0, 1e-3);
}

TEST(PostFlameTest, AMirroredFlameAlongAnotherDirectionMeasuresTheSame) {
    // The fresh gas at the high end of y: the flame moves the other way, at the same speeds
    const std::string x_dir = fresh_dir("along_x"), y_dir = fresh_dir("along_y");
    const std::string stop = "t_stop = " + std::to_string(0.3 * TAU);
    run(x_dir, {.stop = stop});
    run(y_dir, {.along_y = true, .stop = stop});
    const json::Value x = measure({x_dir + "/restart_000000.restart", "-o", x_dir + "/out"});
    const json::Value y = measure({y_dir + "/restart_000000.restart", "--direction", "y", "-o", y_dir + "/out"});
    EXPECT_EQ(x.find("fresh_end")->string, "low");
    EXPECT_EQ(y.find("fresh_end")->string, "high");
    EXPECT_EQ(y.find("species")->string, x.find("species")->string);
    const json::Value & a = x.find("snapshots")->array.front();
    const json::Value & b = y.find("snapshots")->array.front();
    EXPECT_NEAR(number(b, "S_C"), number(a, "S_C"), roundoff(1e-11) * std::abs(number(a, "S_C")));
    EXPECT_NEAR(number(b, "DELTA_T"), number(a, "DELTA_T"), roundoff(1e-11) * DELTA);
    EXPECT_NEAR(number(b, "X_F"), LENGTH - number(a, "X_F"), roundoff(1e-11) * LENGTH);
    // The flame burns toward the closed end, into the fresh gas: a positive displacement speed from each end
    std::vector<std::string> x_series = restart_files(x_dir), y_series = restart_files(y_dir);
    x_series.insert(x_series.end(), {"-o", x_dir + "/out"});
    y_series.insert(y_series.end(), {"--direction", "y", "-o", y_dir + "/out"});
    const double s_x = number(*measure(x_series).find("summary"), "S_D");
    const double s_y = number(*measure(y_series).find("summary"), "S_D");
    EXPECT_GT(s_x, 0.0);
    EXPECT_NEAR(s_y, s_x, roundoff(1e-11) * std::abs(s_x));
}

TEST(PostFlameTest, RefusesACaseWithoutChemistryAndAnUnknownSpecies) {
    const std::string dir = fresh_dir("errors");
    const Case c{.stop = "n_steps = 1"};
    run(dir, c);
    const std::string restart = dir + "/restart_000000.restart";
    std::string report;
    EXPECT_EQ(flame({restart, "--species", "H3", "-o", dir + "/out"}, report), 2);
    if (comm::is_root()) {
        EXPECT_NE(report.find("did you mean"), std::string::npos) << report;
    }
    const std::string inert = dir + "/inert.toml";
    Case without = c;
    without.chemistry = false;
    if (comm::is_root()) std::ofstream(inert) << flame_input(dir, without);
    comm::barrier();
    EXPECT_EQ(flame({restart, "-i", inert, "-o", dir + "/out"}, report), 1);
    if (comm::is_root()) {
        EXPECT_NE(report.find("no [chemistry]"), std::string::npos) << report;
    }
}
