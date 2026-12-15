/**
 * @file boundary_types_test.cpp
 * @brief Boundary types and their options: the guide's support matrix is the
 *        parser's table, vectors given either way agree, and numbers given as
 *        expressions of x, y, z, t act as the conditions they stand for.
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "boundary.h"
#include "comm.h"
#include "data_paths.h"
#include "solver.h"
#include "test_fixtures.h"

namespace {

std::vector<std::string> cells_of_row(const std::string & line) {
    std::vector<std::string> cells;
    std::stringstream s(line);
    std::string cell;
    std::getline(s, cell, '|');
    while (std::getline(s, cell, '|')) {
        cell.erase(0, cell.find_first_not_of(' '));
        cell.erase(cell.find_last_not_of(' ') + 1);
        cells.push_back(cell);
    }
    if (!cells.empty() && cells.back().empty()) cells.pop_back();
    return cells;
}

/** @brief The rows of the first table after `heading` in the guide, by their first cell without backticks or links. */
std::map<std::string, std::vector<std::string>> guide_table(const std::string & heading,
                                                           std::vector<std::string> & header) {
    std::ifstream in(std::string(source_dir()) + "/docs/guide/boundary_conditions.md");
    std::string line;
    while (std::getline(in, line) && line != heading) {}
    std::map<std::string, std::vector<std::string>> rows;
    bool table = false;
    while (std::getline(in, line)) {
        if (line.rfind("|", 0) != 0) {
            if (table) break;
            continue;
        }
        std::vector<std::string> cells = cells_of_row(line);
        if (!table) {
            header = cells;
            table = true;
            continue;
        }
        if (cells[0].rfind("---", 0) == 0) continue;
        std::string name = cells[0];
        const size_t a = name.find('`'), b = name.find('`', a + 1);
        if (a != std::string::npos && b != std::string::npos) name = name.substr(a + 1, b - a - 1);
        rows[name] = cells;
    }
    return rows;
}

std::string vec(const std::string & x, const std::string & y, const std::string & z = "0.0") {
    return "[" + x + ", " + y + (N_DIM == 3 ? ", " + z : "") + "]";
}

/** @brief A 12 x 6 channel along x: entries for left, right, bottom, top (and back/front symmetry in 3D). */
std::string channel(const std::string & left, const std::string & right, const std::string & bottom,
                    const std::string & top, const std::string & physics = "euler", const std::string & run = "",
                    const std::string & init = "") {
    std::ostringstream s;
    s.precision(17);
    s << "[run]\n" << (run.empty() ? "n_steps = 12\ncfl = 0.5\n" : run)
      << "[mesh]\ntype = \"cartesian\"\nNx = 12\nNy = 6\nLx = 2.0\nLy = 1.0\n"
      << (N_DIM == 3 ? "Nz = 2\nLz = 0.3\n[[periodic]]\nzones = [\"back\", \"front\"]\n" : "")
      << "[initialize]\n"
      << (init.empty() ? "type = \"analytical\"\nrho = \"1.0 + 0.05 * sin(3 * x) * cos(2 * y)\"\nu = " +
                             vec("\"0.3\"", "\"0.05 * sin(2 * x)\"", "\"0.0\"") + "\np = \"1.0 + 0.02 * cos(x + y)\"\n"
                       : init)
      << "[[boundaries]]\nname = \"left\"\n" << left << "[[boundaries]]\nname = \"right\"\n" << right
      << "[[boundaries]]\nname = \"bottom\"\n" << bottom << "[[boundaries]]\nname = \"top\"\n" << top
      << "[numerics]\nriemann_solver = \"HLLC\"\ntime_integrator = \"SSPRK3\"\n"
      << "[numerics.face_reconstruction]\ntype = \"MUSCL\"\n"
      << "[physics]\ntype = \"" << physics << "\"\ngamma = 1.4\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\n"
      << (physics == "navier_stokes" ? "mu = 0.01\nPr = 0.72\n" : "") << "[output]\ncheck_interval = 1000000\n";
    return s.str();
}

/** @brief The conservative state of every owned cell after the run. */
std::vector<double> final_state(const std::string & input) {
    Solver solver;
    solver.init(parse_toml(input));
    solver.run();
    solver.copy_device_to_host();
    std::vector<double> U;
    for (uint32_t c = 0; c < solver.get_mesh()->n_owned(); c++) {
        for (uint8_t i = 0; i < N_CONSERVATIVE; i++) U.push_back(double(solver.h_conservatives(c, i)));
    }
    return U;
}

/** @brief The largest difference over the owned cells of every rank. */
double max_difference(const std::vector<double> & a, const std::vector<double> & b) {
    double d = 0.0;
    for (size_t i = 0; i < a.size(); i++) d = std::max(d, std::abs(a[i] - b[i]));
    return comm::allreduce(d, comm::Op::MAX);
}

const std::string WALL = "type = \"wall_adiabatic\"\n";
const std::string OUTLET = "type = \"outlet_pressure\"\np = 1.0\n";
const std::string STATE = "p = 1.0\nT = 1.0\n";

} // namespace

// The guide's support matrix and its table of types are the parser's: a
// subtype that gains or loses an option, or a required key, without the docs
// (or the docs without the parser) turns this red.
TEST(BoundaryTypesTest, GuideTablesAreTheParsersTables) {
    std::vector<std::string> header;
    const auto matrix = guide_table("### Support matrix", header);
    ASSERT_GE(header.size(), 7u);
    std::vector<std::string> available_header;
    const auto available = guide_table("## Available boundary conditions", available_header);
    for (const BoundarySubtype & s : boundary_subtypes()) {
        const std::string name = BOUNDARY_NAMES.at(s.type);
        ASSERT_TRUE(matrix.count(name)) << name << " has no row in the support matrix";
        const auto & row = matrix.at(name);
        for (size_t col = 1; col + 1 < header.size(); col++) {
            std::string option = header[col];
            option.erase(std::remove(option.begin(), option.end(), '`'), option.end());
            if (option == "u field") option = "u-field";
            const bool parser = std::find(s.options.begin(), s.options.end(), option) != s.options.end();
            EXPECT_EQ(row[col].rfind("✓", 0) == 0, parser) << name << ", " << option;
        }
        ASSERT_TRUE(available.count(name)) << name << " has no row in Available boundary conditions";
        std::string required;
        for (const std::string & r : s.required) {
            std::string text = "`" + r + "`";
            if (const size_t bar = r.find('|'); bar != std::string::npos) {
                text = "`" + r.substr(0, bar) + "` or `" + r.substr(bar + 1) + "`";
            }
            required += (required.empty() ? "" : ", ") + text;
        }
        EXPECT_EQ(available.at(name)[2], required.empty() ? "—" : required) << name;
    }
    EXPECT_EQ(matrix.size(), boundary_subtypes().size());
}

// A speed along a direction is the vector it stands for, and without a
// direction it is along each face's inward normal. Fails if the speed form
// misses the direction, takes the outward normal, or is applied to the
// condition before it is split by face.
TEST(BoundaryTypesTest, SpeedAlongADirectionIsTheVector) {
    const auto vector = final_state(channel("type = \"inlet_state\"\nu = " + vec("0.6", "0.8") + "\n" + STATE, OUTLET,
                                            WALL, WALL));
    const auto speed = final_state(channel("type = \"inlet_state\"\nu = 1.0\ndirection = " + vec("3.0", "4.0") + "\n" +
                                           STATE, OUTLET, WALL, WALL));
    EXPECT_LT(max_difference(vector, speed), roundoff(1e-14));
    const auto along_x = final_state(channel("type = \"inlet_state\"\nu = " + vec("0.4", "0.0") + "\n" + STATE, OUTLET,
                                             WALL, WALL));
    const auto normal = final_state(channel("type = \"inlet_state\"\nu = 0.4\n" + STATE, OUTLET, WALL, WALL));
    EXPECT_EQ(along_x, normal);
    EXPECT_GT(max_difference(vector, along_x), 1e-3);
    // With nscbc the speed sets the target velocity of each face
    const std::string nscbc = "nscbc = { L = 2.0 }\n";
    EXPECT_EQ(final_state(channel("type = \"inlet_state\"\nu = " + vec("0.4", "0.0") + "\n" + STATE + nscbc, OUTLET, WALL,
                                  WALL)),
              final_state(channel("type = \"inlet_state\"\nu = \"0.4 + 0 * t\"\n" + STATE + nscbc, OUTLET, WALL, WALL)));
}

TEST(BoundaryTypesTest, WallSpeedAlongADirectionIsTheVector) {
    const std::string ns = "navier_stokes";
    const auto vector =
        final_state(channel(WALL, WALL, WALL, "type = \"wall_isothermal\"\nT = 1.0\nu = " + vec("0.2", "0.0") + "\n", ns));
    const auto speed = final_state(channel(WALL, WALL, WALL, "type = \"wall_isothermal\"\nT = 1.0\nu = 0.2\ndirection = " +
                                                                 vec("1.0", "0.0") + "\n", ns));
    EXPECT_EQ(vector, speed);
    EXPECT_GT(max_difference(vector, final_state(channel(WALL, WALL, WALL, "type = \"wall_isothermal\"\nT = 1.0\n", ns))),
              1e-6);
}

// A direction of x, y, z is the direction of each face: a speed along a swirl
// is the vector field it stands for (also as nscbc targets), and a direction
// split by y is the two entries split by where, for stagnation and mass-flow
// inlets and walls. Fails if the direction is read once for the zone,
// evaluated at the wrong face, or left unnormalized.
TEST(BoundaryTypesTest, DirectionOfXIsTheDirectionOfEachFace) {
    const std::string norm = "sqrt(1 + (y - 0.5) * (y - 0.5))";
    const std::string nscbc = "nscbc = { L = 2.0 }\n";
    for (const std::string & extra : {std::string(), nscbc}) {
        const auto vector = final_state(channel("type = \"inlet_state\"\nu = " +
                                                    vec("\"0.5 / " + norm + "\"", "\"0.5 * (y - 0.5) / " + norm + "\"") +
                                                    "\n" + STATE + extra,
                                                OUTLET, WALL, WALL));
        const auto speed = final_state(channel("type = \"inlet_state\"\nu = 0.5\ndirection = " +
                                                   vec("1.0", "\"y - 0.5\"") + "\n" + STATE + extra,
                                               OUTLET, WALL, WALL));
        EXPECT_LT(max_difference(vector, speed), roundoff(1e-14)) << extra;
    }
    const std::string split = "\"y < 0.5 ? 0.3 : -0.3\"";
    for (const std::string & inlet : {std::string("type = \"inlet_stagnation\"\np0 = 1.1\nT0 = 1.0\n"),
                                      std::string("type = \"inlet_mass_flow\"\nmass_flux = 0.3\nT = 1.0\n")}) {
        const auto expression = final_state(channel(inlet + "direction = " + vec("1.0", split) + "\n", OUTLET, WALL, WALL));
        const auto where = final_state(channel(inlet + "direction = " + vec("1.0", "0.3") + "\nwhere = \"y < 0.5\"\n"
                                               "[[boundaries]]\nname = \"left\"\n" + inlet + "direction = " +
                                               vec("1.0", "-0.3") + "\nwhere = \"y >= 0.5\"\n", OUTLET, WALL, WALL));
        const auto fixed = final_state(channel(inlet + "direction = " + vec("1.0", "0.3") + "\n", OUTLET, WALL, WALL));
        EXPECT_LT(max_difference(expression, where), roundoff(1e-14)) << inlet;
        EXPECT_GT(max_difference(expression, fixed), 1e-6) << inlet;
    }
    const std::string ns = "navier_stokes", top = "type = \"wall_isothermal\"\nT = 1.0\nu = 0.2\n";
    const auto expression =
        final_state(channel(WALL, WALL, WALL, top + "direction = " + vec("\"x < 1 ? 1 : -1\"", "0.0") + "\n", ns));
    const auto where = final_state(channel(WALL, WALL, WALL, top + "direction = " + vec("1.0", "0.0") +
                                           "\nwhere = \"x < 1\"\n[[boundaries]]\nname = \"top\"\n" + top +
                                           "direction = " + vec("-1.0", "0.0") + "\nwhere = \"x >= 1\"\n", ns));
    EXPECT_EQ(expression, where);
}

// A direction of t turns the flow at every stage: a speed along it is the
// vector of t it stands for (also as nscbc targets), a mass flux along it the
// mass flux vector of t, and a direction of t that stays put is the fixed
// one, at inlets and walls. Fails if the direction of t is evaluated once, at
// the wrong time, or left unnormalized on the device.
TEST(BoundaryTypesTest, DirectionOfTFollowsAtEveryStage) {
    const std::string a = "0.5 * sin(20 * t)", norm = "sqrt(1 + (" + a + ") * (" + a + "))";
    const std::string nscbc = "nscbc = { L = 2.0 }\n";
    for (const std::string & extra : {std::string(), nscbc}) {
        const auto vector = final_state(channel("type = \"inlet_state\"\nu = " +
                                                    vec("\"0.5 / " + norm + "\"", "\"0.5 * " + a + " / " + norm + "\"") +
                                                    "\n" + STATE + extra,
                                                OUTLET, WALL, WALL));
        const auto speed = final_state(channel("type = \"inlet_state\"\nu = 0.5\ndirection = " +
                                                   vec("1.0", "\"" + a + "\"") + "\n" + STATE + extra,
                                               OUTLET, WALL, WALL));
        const auto fixed = final_state(channel("type = \"inlet_state\"\nu = 0.5\n" + STATE + extra, OUTLET, WALL, WALL));
        EXPECT_LT(max_difference(vector, speed), roundoff(1e-14)) << extra;
        EXPECT_GT(max_difference(speed, fixed), 1e-4) << extra;
    }
    const auto scalar = final_state(channel("type = \"inlet_mass_flow\"\nmass_flux = 0.3\nT = 1.0\ndirection = " +
                                            vec("1.0", "\"" + a + "\"") + "\n", OUTLET, WALL, WALL));
    const auto vector = final_state(channel("type = \"inlet_mass_flow\"\nmass_flux = " +
                                            vec("0.3", "\"0.3 * " + a + "\"") + "\nT = 1.0\n", OUTLET, WALL, WALL));
    EXPECT_LT(max_difference(scalar, vector), roundoff(1e-13));
    const std::string stagnation = "type = \"inlet_stagnation\"\np0 = 1.1\nT0 = 1.0\ndirection = ";
    EXPECT_LT(max_difference(final_state(channel(stagnation + vec("1.0", "\"0.3 + 0 * t\"") + "\n", OUTLET, WALL, WALL)),
                             final_state(channel(stagnation + vec("1.0", "0.3") + "\n", OUTLET, WALL, WALL))),
              roundoff(1e-14));
    const std::string ns = "navier_stokes", top = "type = \"wall_isothermal\"\nT = 1.0\nu = 0.2\ndirection = ";
    EXPECT_LT(max_difference(final_state(channel(WALL, WALL, WALL, top + vec("\"1 + 0 * t\"", "0.0") + "\n", ns)),
                             final_state(channel(WALL, WALL, WALL, top + vec("1.0", "0.0") + "\n", ns))),
              roundoff(1e-14));
}

// A mass flux vector m flows along m / |m| with m . n_in at each face: along
// the normal it is the scalar mass flux. Fails if the vector's normal
// component, its direction or its per-face split is lost.
TEST(BoundaryTypesTest, MassFluxVectorIsTheFluxAndItsDirection) {
    const auto scalar = final_state(channel("type = \"inlet_mass_flow\"\nmass_flux = 0.3\nT = 1.0\ndirection = " +
                                            vec("1.0", "0.25") + "\n", OUTLET, WALL, WALL));
    const auto vector = final_state(channel("type = \"inlet_mass_flow\"\nmass_flux = " + vec("0.3", "0.075") +
                                            "\nT = 1.0\n", OUTLET, WALL, WALL));
    EXPECT_LT(max_difference(scalar, vector), roundoff(1e-13));
    const auto timed = final_state(channel("type = \"inlet_mass_flow\"\nmass_flux = " + vec("\"0.3 + 0 * t\"", "0.075") +
                                           "\nT = 1.0\n", OUTLET, WALL, WALL));
    EXPECT_LT(max_difference(scalar, timed), roundoff(1e-13));
}

// A wall temperature, a heat flux, an outlet pressure and a free stream that
// vary along the boundary are the conditions of the faces split by `where`.
// Fails if one of these numbers is read only as a number again, or evaluated
// at the wrong face.
TEST(BoundaryTypesTest, ExpressionsOfXAreTheConditionsSplitByWhere) {
    const std::string ns = "navier_stokes";
    struct Case {
        std::string zone, expression, low, high, physics;
    };
    const std::vector<Case> cases = {
        {"top", "type = \"wall_isothermal\"\nT = \"x < 1 ? 1.0 : 1.3\"\n", "type = \"wall_isothermal\"\nT = 1.0\n",
         "type = \"wall_isothermal\"\nT = 1.3\n", ns},
        {"top", "type = \"wall_heat_flux\"\nq = \"x < 1 ? 0.0 : 0.05\"\n", "type = \"wall_heat_flux\"\nq = 0.0\n",
         "type = \"wall_heat_flux\"\nq = 0.05\n", ns},
        {"top", "type = \"farfield\"\nu = " + vec("0.3", "0.0") + "\np = 1.0\nT = \"x < 1 ? 1.0 : 1.2\"\n",
         "type = \"farfield\"\nu = " + vec("0.3", "0.0") + "\np = 1.0\nT = 1.0\n",
         "type = \"farfield\"\nu = " + vec("0.3", "0.0") + "\np = 1.0\nT = 1.2\n", "euler"},
    };
    for (const Case & c : cases) {
        const std::string split = c.low + "where = \"x < 1\"\n[[boundaries]]\nname = \"top\"\n" + c.high + "where = \"x >= 1\"\n";
        const auto expression = final_state(channel(WALL, OUTLET, WALL, c.expression, c.physics));
        const auto where = final_state(channel(WALL, OUTLET, WALL, split, c.physics));
        const auto uniform = final_state(channel(WALL, OUTLET, WALL, c.low, c.physics));
        EXPECT_EQ(expression, where) << c.expression;
        EXPECT_GT(max_difference(expression, uniform), 1e-8) << c.expression;
    }
    const std::string inflow = "type = \"inlet_state\"\nu = " + vec("0.3", "0.0") + "\n" + STATE;
    const auto expression = final_state(channel(inflow, "type = \"outlet_pressure\"\np = \"y < 0.5 ? 1.0 : 0.9\"\n", WALL, WALL));
    const auto where = final_state(channel(inflow, "type = \"outlet_pressure\"\np = 1.0\nwhere = \"y < 0.5\"\n"
                                                   "[[boundaries]]\nname = \"right\"\ntype = \"outlet_pressure\"\np = 0.9\n"
                                                   "where = \"y >= 0.5\"\n", WALL, WALL));
    EXPECT_EQ(expression, where);
}

// The target of an area-averaged outlet may follow t: on an outlet uniform
// across, the run follows a local outlet at the same p(t) (up to the face
// states' departure from the cells' mean, which the average does not see),
// far from one at a fixed p. Fails if the target of t is not evaluated (it
// would be zero) or only once.
TEST(BoundaryTypesTest, AveragePressureOfTFollowsTheTarget) {
    const std::string inflow = "type = \"inlet_state\"\nu = " + vec("0.3", "0.0") + "\np = 1.0\nT = 1.0\n";
    const std::string p = "p = \"1.0 + 0.5 * t\"\n";
    const std::string run = "n_steps = 30\ncfl = 0.5\n";
    const std::string init = "type = \"analytical\"\nrho = \"1.0 + 0.05 * sin(3 * x)\"\nu = " +
                             vec("\"0.3\"", "\"0.0\"", "\"0.0\"") + "\np = \"1.0\"\n";
    const auto averaged = final_state(channel(inflow, "type = \"outlet_pressure\"\naverage = true\n" + p,
                                              "type = \"symmetry\"\n", "type = \"symmetry\"\n", "euler", run, init));
    const auto local = final_state(channel(inflow, "type = \"outlet_pressure\"\n" + p, "type = \"symmetry\"\n",
                                           "type = \"symmetry\"\n", "euler", run, init));
    const auto fixed = final_state(channel(inflow, "type = \"outlet_pressure\"\naverage = true\np = 1.0\n",
                                           "type = \"symmetry\"\n", "type = \"symmetry\"\n", "euler", run, init));
    EXPECT_LT(max_difference(averaged, local), 0.15 * max_difference(averaged, fixed));
}

// Where flow re-enters an outlet with backflow, the ghost comes from a
// reservoir at the back pressure and backflow.T along the inward normal: its
// stagnation temperature and pressure are the reservoir's, it has no
// tangential velocity, and its pressure and normal velocity meet the
// interior's outgoing acoustic wave, so that a hot and a cold reservoir give
// nearly the same entering speed. Faces flowing out see the outlet without
// backflow, bit for bit. Fails if backflow keeps the interior's temperature or
// tangential velocity, matches the interior's Riemann invariant with the
// reservoir's sound speed (a hot reservoir then drives an inflow several times
// faster, a cold one none), applies on outflow faces, or misses average's shift.
TEST(BoundaryTypesTest, BackflowReentersFromTheReservoir) {
    constexpr uint8_t E = N_DIM + 1;
    const rtype gamma = 1.4_r, R = 1.0_r;
    const double cp = double(gamma * R / (gamma - 1.0_r));
    rtype n[N_DIM] = {};
    n[0] = 1.0_r;
    rtype W_in[N_DIM + 2] = {}, W_out[N_DIM + 2] = {};
    W_in[0] = W_out[0] = 1.0_r;
    W_in[1] = -0.1_r;
    W_out[1] = 0.1_r;
    W_in[2] = W_out[2] = 0.2_r;
    W_in[E] = W_out[E] = 0.8_r;
    for (const bool average : {false, true}) {
        BoundaryCondition plain;
        plain.type = BoundaryType::OUTLET_PRESSURE;
        plain.data[E] = 1.0_r;
        if (average) {
            plain.options = BoundaryCondition::AVERAGE;
            plain.data[0] = 0.25_r;  // the local back pressure is p_i + 0.25 = 1.05
        }
        plain.set_dispatch();
        const double p0 = average ? 1.05 : 1.0;
        std::vector<double> speeds;
        for (const rtype T0 : {0.5_r, 2.0_r}) {
            BoundaryCondition bc = plain;
            bc.options = static_cast<uint8_t>(bc.options | BoundaryCondition::BACKFLOW);
            bc.data[1] = T0;
            bc.set_dispatch();
            rtype W_g[N_DIM + 2], W_p[N_DIM + 2];
            bc.ghost_W(W_in, n, gamma, R, false, W_g);
            const double T = double(W_g[E] / (W_g[0] * R)), V = -double(W_g[1]);
            EXPECT_GT(V, 0.0) << T0;
            EXPECT_NEAR(T + 0.5 * V * V / cp, double(T0), roundoff(1e-12)) << T0;
            EXPECT_NEAR(double(W_g[E]) * std::pow(double(T0) / T, cp / double(R)), p0, roundoff(1e-12)) << T0;
            for (uint8_t i = 1; i < N_DIM; i++) EXPECT_EQ(W_g[1 + i], 0.0_r) << T0;
            const double Z = std::sqrt(double(gamma * W_in[E] * W_in[0]));
            EXPECT_NEAR(double(W_g[E]) - Z * V, double(W_in[E]) + Z * double(W_in[1]), roundoff(1e-12)) << T0;
            speeds.push_back(V);
            bc.ghost_W(W_out, n, gamma, R, false, W_g);
            plain.ghost_W(W_out, n, gamma, R, false, W_p);
            for (uint8_t i = 0; i < N_DIM + 2; i++) EXPECT_EQ(W_g[i], W_p[i]) << T0;
        }
        EXPECT_NEAR(speeds[1] / speeds[0], 1.0, 0.25) << average;
    }
}

// Flow entering through an outlet with backflow = { T = 2 } fills the cells
// at the outlet with gas at that stagnation temperature, through the local,
// area-averaged and characteristic outlets alike; without backflow it enters
// at the interior's temperature. Fails if the option is parsed but not
// applied by one of the three ghost states.
TEST(BoundaryTypesTest, BackflowFillsTheOutletWithItsTemperature) {
    const std::string init = "type = \"constant\"\nu = " + vec("-0.2", "0.0") + "\np = 1.0\nT = 1.0\n";
    const std::string run = "n_steps = 60\ncfl = 0.5\n";
    auto outlet_temperature = [&](const std::string & right) {
        Solver solver;
        solver.init(parse_toml(channel("type = \"outlet_extrapolation\"\n", right, WALL, WALL, "euler", run, init)));
        solver.run();
        solver.copy_device_to_host();
        const Mesh & mesh = *solver.get_mesh();
        double lo = 1e30, hi = -1e30;
        for (uint32_t c = 0; c < mesh.n_owned(); c++) {
            if (mesh.h_cell_coords(c, 0) < 1.8_r) continue;
            const double rho = double(solver.h_conservatives(c, 0));
            double ke = 0.0;
            for (uint8_t i = 0; i < N_DIM; i++) ke += 0.5 * std::pow(double(solver.h_conservatives(c, 1 + i)), 2) / rho;
            const double p = 0.4 * (double(solver.h_conservatives(c, N_DIM + 1)) - ke);
            lo = std::min(lo, p / rho);
            hi = std::max(hi, p / rho);
        }
        return std::array<double, 2>{-comm::allreduce(-lo, comm::Op::MAX), comm::allreduce(hi, comm::Op::MAX)};
    };
    const std::string backflow = "backflow = { T = 2.0 }\n";
    for (const std::string & option : {std::string(), std::string("average = true\n"),
                                       std::string("nscbc = { L = 2.0 }\n")}) {
        const auto T = outlet_temperature(OUTLET + option + backflow);
        EXPECT_GT(T[0], 1.9) << option;
        EXPECT_LT(T[1], 2.05) << option;
        const auto T_plain = outlet_temperature(OUTLET + option);
        EXPECT_LT(T_plain[1], 1.1) << option;
    }
}
