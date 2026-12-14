/**
 * @file rotating_frame_test.cpp
 * @brief Tests of the rotating reference frame: exact equilibria of the
 *        Coriolis and centrifugal forces and the pressure gradient.
 * @version 0.1
 * @date 2026-12-02
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include <gtest/gtest.h>
#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <iomanip>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include "curved.h"
#include "mpi_compare.h"
#include "solver.h"
#include "test_fixtures.h"
#include "test_utils.h"
#include "verification.h"

namespace {

std::string number(const double v) {
    std::ostringstream s;
    s << std::setprecision(17) << v;
    return s.str();
}

/** @brief A frame of angular velocity w (2D: about z, w[2]) about the axis through x0. */
struct Frame {
    double w[3];
    double x0[3];

    std::string toml() const {
        std::ostringstream s;
        s << "[frame]\n";
        if (N_DIM == 2) {
            s << "angular_velocity = " << number(w[2]) << "\norigin = [" << number(x0[0]) << ", " << number(x0[1]) << "]\n";
        } else {
            s << "angular_velocity = [" << number(w[0]) << ", " << number(w[1]) << ", " << number(w[2]) << "]\n"
              << "origin = [" << number(x0[0]) << ", " << number(x0[1]) << ", " << number(x0[2]) << "]\n";
        }
        return s.str();
    }

    /** @brief The centrifugal potential |w x r|^2 / 2 as an expression of x, y, z. */
    std::string potential() const {
        const std::string r[3] = {"(x - " + number(x0[0]) + ")", "(y - " + number(x0[1]) + ")",
                                  N_DIM == 3 ? "(z - " + number(x0[2]) + ")" : "0"};
        const double w2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
        std::ostringstream s;
        s << "0.5 * (" << number(w2) << " * (" << r[0] << "^2 + " << r[1] << "^2 + " << r[2] << "^2) - ("
          << number(w[0]) << " * " << r[0] << " + " << number(w[1]) << " * " << r[1] << " + " << number(w[2])
          << " * " << r[2] << ")^2)";
        return s.str();
    }
};

std::string zero_velocity() { return N_DIM == 2 ? "[\"0.0\", \"0.0\"]" : "[\"0.0\", \"0.0\", \"0.0\"]"; }

/**
 * @brief Gas of uniform density at rest in the frame, in a box with slip walls and symmetry planes, with the
 *        pressure p = 1 + rho |w x r|^2 / 2 that balances the centrifugal force: a steady state of the equations.
 */
std::string box_at_rest(const Frame & frame, const uint32_t n, const std::string & recon) {
    std::ostringstream s;
    s << "[run]\nn_steps = 30\ncfl = 0.4\n"
      << "[mesh]\ntype = \"cartesian\"\nNx = " << n << "\nNy = " << n << "\nLx = 1.0\nLy = 1.0\n";
    if (N_DIM == 3) s << "Nz = " << n << "\nLz = 1.0\n";
    s << "[initialize]\ntype = \"analytical\"\nrho = \"1.0\"\nu = " << zero_velocity() << "\n"
      << "p = \"1.0 + " << frame.potential() << "\"\n"
      << "[[boundaries]]\nname = \"left\"\ntype = \"symmetry\"\n"
      << "[[boundaries]]\nname = \"right\"\ntype = \"wall_adiabatic\"\n"
      << "[[boundaries]]\nname = \"top\"\ntype = \"symmetry\"\n"
      << "[[boundaries]]\nname = \"bottom\"\ntype = \"wall_adiabatic\"\n";
    if (N_DIM == 3) {
        s << "[[boundaries]]\nname = \"back\"\ntype = \"symmetry\"\n"
          << "[[boundaries]]\nname = \"front\"\ntype = \"wall_adiabatic\"\n";
    }
    s << "[numerics]\nriemann_solver = \"HLLC\"\ntime_integrator = \"SSPRK3\"\n"
      << "[numerics.face_reconstruction]\n" << recon
      << "[physics]\ntype = \"euler\"\ngamma = 1.4\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\n"
      << "[output]\ncheck_interval = 1000000\n"
      << frame.toml();
    return s.str();
}

/** @brief The largest relative speed |rho u| / rho of the owned cells, over all ranks. */
double largest_speed(Solver & solver) {
    solver.copy_device_to_host();
    double v = 0.0;
    for (uint32_t c = 0; c < solver.get_mesh()->n_owned(); c++) {
        double m2 = 0.0;
        FOR_I_DIM m2 += std::pow(double(solver.h_conservatives(c, 1 + i)), 2);
        v = std::max(v, std::sqrt(m2) / double(solver.h_conservatives(c, 0)));
    }
    return comm::allreduce(v, comm::Op::MAX);
}

double run_box(const Frame & frame, const uint32_t n, const std::string & recon) {
    Solver solver;
    solver.init(parse_toml(box_at_rest(frame, n, recon)));
    solver.run();
    return largest_speed(solver);
}

const std::string TENO5 = "type = \"TENO\"\norder = 5\n";

/** @brief A frame whose axis is oblique to the box in 3D, about a point off its center. */
Frame oblique_frame(const double scale = 1.0) {
    return N_DIM == 2 ? Frame{{0.0, 0.0, 1.5 * scale}, {0.37, 0.58, 0.0}}
                      : Frame{{0.6 * scale, -0.8 * scale, 1.2 * scale}, {0.37, 0.58, 0.44}};
}

/**
 * @brief Inviscid gas in solid-body rotation at angular velocity Omega (inertial) between the curved walls of
 *        the annulus 1 <= r <= 2, seen from a frame rotating at w about the z axis: the relative velocity
 *        (Omega - w) z x r and the pressure p = 1 + rho Omega^2 r^2 / 2 are steady, the centrifugal and Coriolis
 *        forces together balancing the pressure gradient less the relative centripetal acceleration.
 */
std::string annulus(const double Omega, const double w, const uint32_t n_theta, const uint32_t n_r,
                    const std::string & run) {
    const double wr = Omega - w;
    std::ostringstream s;
    s << "[run]\n" << run
      << "[mesh]\ntype = \"annulus\"\nr_inner = 1.0\nr_outer = 2.0\nNtheta = " << n_theta << "\nNr = " << n_r << "\n";
    if (N_DIM == 3) s << "Nz = 3\nLz = 0.3\n[[periodic]]\nzones = [\"back\", \"front\"]\n";
    s << "[[mesh.curved]]\nzone = \"inner\"\n";
    if (N_DIM == 2) {
        s << "type = \"circle\"\ncenter = [0.0, 0.0]\nradius = 1.0\n";
    } else {
        s << "type = \"cylinder\"\nfilled = false\ncenter = [0.0, 0.0, 0.15]\nradius = 1.0\naxis = [0.0, 0.0, 1.0]\n";
    }
    s << "[[mesh.curved]]\nzone = \"outer\"\n";
    if (N_DIM == 2) {
        s << "type = \"circle\"\ncenter = [0.0, 0.0]\nradius = 2.0\n";
    } else {
        s << "type = \"cylinder\"\nfilled = false\ncenter = [0.0, 0.0, 0.15]\nradius = 2.0\naxis = [0.0, 0.0, 1.0]\n";
    }
    s << "[initialize]\ntype = \"analytical\"\nrho = \"1.0\"\n"
      << "u = [\"" << number(-wr) << " * y\", \"" << number(wr) << " * x\"" << (N_DIM == 3 ? ", \"0.0\"" : "") << "]\n"
      << "p = \"10.0 + 0.5 * " << number(Omega * Omega) << " * (x^2 + y^2)\"\n"
      << "[[boundaries]]\nname = \"inner\"\ntype = \"wall_adiabatic\"\n"
      << "[[boundaries]]\nname = \"outer\"\ntype = \"wall_adiabatic\"\n"
      << "[numerics]\nriemann_solver = \"HLLC\"\ntime_integrator = \"SSPRK3\"\n"
      << "[numerics.face_reconstruction]\n" << TENO5
      << "[physics]\ntype = \"euler\"\ngamma = 1.4\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\n"
      << "[output]\ncheck_interval = 1000000\n"
      << "[frame]\nangular_velocity = " << (N_DIM == 2 ? number(w) : "[0.0, 0.0, " + number(w) + "]") << "\n";
    return s.str();
}

/** @brief The largest error of the relative velocity of an annulus run against (Omega - w) z x r. */
double annulus_velocity_error(const double Omega, const double w, const uint32_t n_theta, const uint32_t n_r) {
    Solver solver;
    solver.init(parse_toml(annulus(Omega, w, n_theta, n_r, "t_stop = 0.5\ncfl = 0.4\n")));
    solver.run();
    solver.copy_device_to_host();
    const Mesh & mesh = *solver.get_mesh();
    const double wr = Omega - w;
    double e = 0.0;
    for (uint32_t c = 0; c < mesh.n_owned(); c++) {
        const double x = double(mesh.h_cell_coords(c, 0)), y = double(mesh.h_cell_coords(c, 1));
        const double rho = double(solver.h_conservatives(c, 0));
        const double du = double(solver.h_conservatives(c, 1)) / rho + wr * y;
        const double dv = double(solver.h_conservatives(c, 2)) / rho - wr * x;
        e = std::max(e, std::hypot(du, dv));
    }
    return comm::allreduce(e, comm::Op::MAX);
}


/**
 * @brief Circular Couette flow between the inner cylinder r = 1, turning at Omega = 0.1, and the outer one r = 2,
 *        at rest, in a quarter of the annulus with rotational periodicity, started from the exact azimuthal
 *        velocity u_theta = A r + B / r and its radial pressure balance; in the frame of the inner cylinder
 *        (relative velocities, the outer wall moving at -Omega z x r) or in the laboratory frame.
 */
std::string couette(const bool rotating) {
    const double W = 0.1, A = -W / 3.0, B = 4.0 * W / 3.0;
    const std::string a = number(A), b = number(B), w = rotating ? number(W) : "0.0";
    const std::string s_theta = "(" + a + " + " + b + " / (x^2 + y^2))";
    std::ostringstream s;
    s << "[run]\nt_stop = 2.0\ncfl = 0.8\n"
      << "[mesh]\ntype = \"annulus\"\nangle = 90.0\nNtheta = 12\nNr = 12\nr_inner = 1.0\nr_outer = 2.0\n";
    if (N_DIM == 3) s << "Nz = 3\nLz = 0.3\n";
    s << "[[periodic]]\nzones = [\"start\", \"end\"]\n";
    if (N_DIM == 3) s << "[[periodic]]\nzones = [\"back\", \"front\"]\n";
    for (const char * zone : {"inner", "outer"}) {
        const char * r = zone[0] == 'i' ? "1.0" : "2.0";
        s << "[[mesh.curved]]\nzone = \"" << zone << "\"\n";
        if (N_DIM == 2) {
            s << "type = \"circle\"\ncenter = [0.0, 0.0]\nradius = " << r << "\n";
        } else {
            s << "type = \"cylinder\"\nfilled = false\ncenter = [0.0, 0.0, 0.15]\nradius = " << r
              << "\naxis = [0.0, 0.0, 1.0]\n";
        }
    }
    s << "[initialize]\ntype = \"analytical\"\nrho = \"1.0\"\n"
      << "u = [\"-(" << s_theta << " - " << w << ") * y\", \"(" << s_theta << " - " << w << ") * x\""
      << (N_DIM == 3 ? ", \"0.0\"" : "") << "]\n"
      << "p = \"1.0 + 0.5 * " << number(A * A) << " * (x^2 + y^2) + " << number(A * B) << " * log(x^2 + y^2) - 0.5 * "
      << number(B * B) << " / (x^2 + y^2)\"\n"
      << "[[boundaries]]\nname = \"inner\"\ntype = \"wall_isothermal\"\nT = 1.0\n";
    if (!rotating) s << "u = [\"-0.1 * y\", \"0.1 * x\"" << (N_DIM == 3 ? ", \"0.0\"" : "") << "]\n";
    s << "[[boundaries]]\nname = \"outer\"\ntype = \"wall_isothermal\"\nT = 1.0\n";
    if (rotating) s << "u = [\"0.1 * y\", \"-0.1 * x\"" << (N_DIM == 3 ? ", \"0.0\"" : "") << "]\n";
    s << "[numerics]\nriemann_solver = \"HLLC\"\ntime_integrator = \"SSPRK3\"\n"
      << "[numerics.face_reconstruction]\n" << TENO5
      << "[physics]\ntype = \"navier_stokes\"\ngamma = 1.4\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\nmu = 0.05\n"
      << "[output]\ncheck_interval = 1000000\n";
    if (rotating) s << "[frame]\nangular_velocity = " << (N_DIM == 2 ? w : "[0.0, 0.0, " + w + "]") << "\n";
    return s.str();
}

/** @brief The absolute azimuthal velocity of each owned cell of a couette() run, by global cell id. */
std::vector<double> couette_u_theta(const bool rotating) {
    Solver solver;
    solver.set_distributed(false);
    solver.init(parse_toml(couette(rotating)));
    solver.run();
    solver.copy_device_to_host();
    const Mesh & mesh = *solver.get_mesh();
    const double w = rotating ? 0.1 : 0.0;
    std::vector<double> out(mesh.n_owned());
    for (uint32_t c = 0; c < mesh.n_owned(); c++) {
        const double x = double(mesh.h_cell_coords(c, 0)), y = double(mesh.h_cell_coords(c, 1));
        const double rho = double(solver.h_conservatives(c, 0));
        const double ux = double(solver.h_conservatives(c, 1)) / rho - w * y;
        const double uy = double(solver.h_conservatives(c, 2)) / rho + w * x;
        out[mesh.h_global_cell(c)] = (-y * ux + x * uy) / std::hypot(x, y);
    }
    return out;
}

} // namespace

TEST(RotatingFrame, GasAtRestInTheFrameStaysAtRestToRoundOff) {
    // The pressure is quadratic, which TENO5 reconstructs exactly; the face fluxes then sum to the cell integral of
    // grad p, and the centrifugal force rho a(x_c) V is exact for a linear a and a uniform density. The wall and
    // symmetry ghosts continue the pressure across the face. A wrong sign or a missing term moves the gas at
    // about dt |w|^2 L per step
    const uint32_t n = N_DIM == 2 ? 12 : 6;
    EXPECT_LT(run_box(oblique_frame(), n, TENO5), roundoff(2e-12));
    // The same state in an inertial frame is far from rest, so the test sees the forces
    std::string inertial = box_at_rest(oblique_frame(), n, TENO5);
    inertial.resize(inertial.find("[frame]"));
    Solver solver;
    solver.init(parse_toml(inertial));
    solver.run();
    EXPECT_GT(largest_speed(solver), 1e-3);
}

TEST(RotatingFrame, SecondOrderSchemeConvergesToRest) {
    // MUSCL does not reconstruct the quadratic pressure: the spurious velocity is truncation error, second order
    const std::string muscl = "type = \"MUSCL\"\n";
    const double v1 = run_box(oblique_frame(), N_DIM == 2 ? 16 : 6, muscl);
    const double v2 = run_box(oblique_frame(), N_DIM == 2 ? 32 : 12, muscl);
    EXPECT_LT(v1, 1e-3);
    EXPECT_LT(v2, 0.5 * v1);
}

TEST(RotatingFrame, SolidBodyRotationSeenFromAnotherFrameIsSteady) {
    // Rotation at Omega = 1 seen from w = -0.5: relative rotation at 1.5, the Coriolis force 2 w (Omega - w) r
    // and the centrifugal force w^2 r against the pressure gradient. A Coriolis force of the wrong sign leaves
    // 4 w (Omega - w) r = 3 r unbalanced, and a missing one 1.5 r: errors of order 1 by t = 0.5
    const double e1 = annulus_velocity_error(1.0, -0.5, 32, 4);
    const double e2 = annulus_velocity_error(1.0, -0.5, 64, 8);
    EXPECT_LT(e1, std::max(1e-7, roundoff(1e-12)));
    EXPECT_LT(e2, std::max(0.1 * e1, roundoff(1e-12)));
}

TEST(RotatingFrame, MatchesSerialWithAndWithoutStepGraphs) {
    expect_matches_serial_with_and_without_step_graphs(annulus(1.0, -0.5, 32, 4, "n_steps = 5\ncfl = 0.4\n"));
}

TEST(RotatingFrame, CouetteFlowInTheFrameOfTheInnerCylinder) {
    // The same viscous flow in two frames: walls that turn with the frame need no velocity, walls at rest in the
    // laboratory move at -Omega z x r, and the sector's periodic rotation turns the relative velocity. Both runs
    // stay at the exact profile to the truncation error and agree with each other to it; walls of the wrong frame
    // or a missing Coriolis force leave errors of order Omega R = 0.1
    const std::vector<double> rot = couette_u_theta(true), lab = couette_u_theta(false);
    ASSERT_EQ(rot.size(), lab.size());
    double diff = 0.0;
    for (size_t c = 0; c < rot.size(); c++) diff = std::max(diff, std::abs(rot[c] - lab[c]));
    EXPECT_LT(diff, 1e-3);
}

namespace {

/** @brief The message of the InputError the setup of text throws, or empty. */
std::string setup_error(const std::string & text) {
    try {
        Solver solver;
        solver.init(parse_toml(text));
    } catch (const InputError & e) {
        return e.what();
    }
    return "";
}

} // namespace

TEST(RotatingFrame, PeriodicRotationMustTurnAboutTheFrameAxis) {
    // The sector's periodic pair turns about the z axis through the origin: a frame about it runs, one about a
    // parallel axis elsewhere or (3D) a tilted one would map the relative velocity of one zone wrongly onto the other
    const std::string base = couette(true);
    const std::string frame = base.substr(base.find("[frame]"));
    const std::string head = base.substr(0, base.find("[frame]"));
    EXPECT_EQ(setup_error(base), "");
    const std::string shifted = head + frame + (N_DIM == 2 ? "origin = [0.25, 0.0]\n" : "origin = [0.25, 0.0, 0.0]\n");
    EXPECT_NE(setup_error(shifted).find("periodic[0].center"), std::string::npos) << setup_error(shifted);
    // A point further along the axis is on it
    if (N_DIM == 3) {
        EXPECT_EQ(setup_error(head + frame + "origin = [0.0, 0.0, 5.0]\n"), "");
    }
    if (N_DIM == 3) {
        const std::string tilted = head + "[frame]\nangular_velocity = [0.0, 0.01, 0.1]\n";
        EXPECT_NE(setup_error(tilted).find("periodic[0].axis"), std::string::npos) << setup_error(tilted);
        EXPECT_EQ(setup_error(head + "[frame]\nangular_velocity = [0.0, 0.0, -0.1]\n"), "");
    }
}

namespace {

/** @brief The conserved state of every owned cell after the run of text, undistributed. */
std::vector<double> final_state(const std::string & text) {
    Solver solver;
    solver.set_distributed(false);
    solver.init(parse_toml(text));
    solver.run();
    solver.copy_device_to_host();
    std::vector<double> out;
    for (uint32_t c = 0; c < solver.get_mesh()->n_owned(); c++) {
        FOR_I_CONSERVATIVE out.push_back(double(solver.h_conservatives(c, i)));
    }
    return out;
}

std::string replaced(std::string text, const std::string & from, const std::string & to) {
    const size_t at = text.find(from);
    EXPECT_NE(at, std::string::npos) << from;
    if (at != std::string::npos) text.replace(at, from.size(), to);
    return text;
}

std::string short_couette() { return replaced(couette(true), "t_stop = 2.0", "n_steps = 10"); }

} // namespace

TEST(RotatingFrame, WallAtRestInTheLaboratoryNeedsNoExpression) {
    // frame = "absolute" with no u is the laboratory at rest: u = -Omega x r per face, the expression the guide gave
    // before. The two runs agree bitwise; a wrong sign or a velocity left relative moves the outer wall at 0.2
    const std::string expression = short_couette();
    const std::string u = std::string("u = [\"0.1 * y\", \"-0.1 * x\"") + (N_DIM == 3 ? ", \"0.0\"" : "") + "]\n";
    const std::string absolute = replaced(expression, "T = 1.0\n" + u, "T = 1.0\nframe = \"absolute\"\n");
    EXPECT_EQ(final_state(absolute), final_state(expression));
}

TEST(RotatingFrame, AbsoluteVelocityOfTimeIsConvertedOnTheDevice) {
    // The inner wall turns with the frame: its laboratory velocity Omega x r, given as an expression of t so that
    // the device evaluates it each stage, converts to zero relative velocity, the inner wall's default, bitwise
    const std::string relative = short_couette();
    const std::string lab = std::string("u = [\"-0.1 * y + 0 * t\", \"0.1 * x + 0 * t\"") +
                            (N_DIM == 3 ? ", \"0 * t\"" : "") + "]\nframe = \"absolute\"\n";
    const std::string inner = "name = \"inner\"\ntype = \"wall_isothermal\"\nT = 1.0\n";
    EXPECT_EQ(final_state(replaced(relative, inner, inner + lab)), final_state(relative));
}

TEST(RotatingFrame, AbsoluteVelocityNeedsAFrameAndAWord) {
    std::string inertial = couette(false);
    inertial = replaced(inertial, "name = \"outer\"\ntype = \"wall_isothermal\"\nT = 1.0\n",
                        "name = \"outer\"\ntype = \"wall_isothermal\"\nT = 1.0\nframe = \"absolute\"\n");
    EXPECT_NE(setup_error(inertial).find("has no [frame]"), std::string::npos) << setup_error(inertial);
    const std::string typo = replaced(short_couette(), "name = \"inner\"\ntype = \"wall_isothermal\"\nT = 1.0\n",
                                      "name = \"inner\"\ntype = \"wall_isothermal\"\nT = 1.0\nframe = \"lab\"\n");
    EXPECT_NE(setup_error(typo).find(".frame"), std::string::npos) << setup_error(typo);
}

namespace {

/**
 * @brief A solid particle of Stokes relaxation time tau at x0 with the relative velocity v0, in the gas of
 *        annulus(Omega, w) run for n_steps of dt; walls at rest in the laboratory with lab_walls.
 */
std::string particle_in_annulus(const double Omega, const double w, const double tau, const double x0[2],
                                const double v0[2], const uint32_t n_steps, const double dt, const bool lab_walls,
                                const std::string & keys) {
    const double density = 1000.0, mu = 0.01, d = std::sqrt(18.0 * mu * tau / density);
    std::string s = annulus(Omega, w, 32, 4, "n_steps = " + std::to_string(n_steps) + "\ndt = " + number(dt) + "\n");
    s = replaced(s, "type = \"euler\"", "type = \"navier_stokes\"\nmu = " + number(mu));
    for (const char * zone : {"inner", "outer"}) {
        const std::string wall = std::string("name = \"") + zone + "\"\ntype = \"wall_adiabatic\"\n";
        if (lab_walls) s = replaced(s, wall, wall + "frame = \"absolute\"\n");
    }
    s += "[particles]\ntype = \"solid\"\ndrag = \"stokes\"\ndensity = " + number(density) + "\ndiameter = " +
         number(d) + "\npoints = [[" + number(x0[0]) + ", " + number(x0[1]) + (N_DIM == 3 ? ", 0.15" : "") +
         "]]\nvelocity = [" + number(v0[0]) + ", " + number(v0[1]) + (N_DIM == 3 ? ", 0.0" : "") + "]\n" + keys;
    return s;
}

/** @brief The particle of a particle_in_annulus run: position and velocity. */
particles::Record run_particle(const std::string & text) {
    Solver solver;
    solver.set_distributed(false);
    solver.init(parse_toml(text));
    solver.run();
    const std::vector<particles::Record> records = solver.get_particles()->gather();
    EXPECT_EQ(records.size(), 1u);
    return records.empty() ? particles::Record{} : records[0];
}

} // namespace

TEST(RotatingFrame, ParticleInGasAtRestInTheLaboratoryMovesStraightThere) {
    // Gas at rest in the laboratory, at uniform pressure: there the particle slows on a straight line,
    // x = x0 + V0 tau (1 - e^{-t/tau}), and in the frame that path turns by -w t. The pressure-gradient force
    // keeps the buoyancy exact (the gas is not at rest in the frame). Without the Coriolis and centrifugal forces
    // on the particle it leaves the path by about w^2 r t^2 / 2 = 0.19 at t = 0.5. The tolerance is the gas's own
    // truncation error on the coarse annulus, which the particle samples (it falls by 3 when the mesh is refined twice)
    const double w = 1.0, tau = 0.1, t = 0.5, x0[2] = {1.5, 0.0}, V0[2] = {0.0, 0.2};
    const double v0[2] = {V0[0] + w * x0[1], V0[1] - w * x0[0]};
    const particles::Record r = run_particle(
        particle_in_annulus(0.0, w, tau, x0, v0, 200, t / 200, true, "forces = [\"pressure_gradient\"]\n"));
    const double s = tau * (1.0 - std::exp(-t / tau)), decay = std::exp(-t / tau);
    const double lab[2] = {x0[0] + V0[0] * s, x0[1] + V0[1] * s}, v_lab[2] = {V0[0] * decay, V0[1] * decay};
    const double c = std::cos(w * t), sn = std::sin(w * t);
    const double x[2] = {c * lab[0] + sn * lab[1], -sn * lab[0] + c * lab[1]};
    // v = R(-wt) v_lab - w z x x
    const double v[2] = {c * v_lab[0] + sn * v_lab[1] + w * x[1], -sn * v_lab[0] + c * v_lab[1] - w * x[0]};
    for (size_t i = 0; i < 2; i++) {
        EXPECT_NEAR(r.x[i], x[i], 5e-3) << "direction " << i;
        EXPECT_NEAR(r.v[i], v[i], 5e-3) << "direction " << i;
    }
}

TEST(RotatingFrame, ParticleInACentrifuge) {
    // Gas at rest in the frame, its pressure balancing the centrifugal force: a particle released at rest drifts
    // out under the centrifugal force less its buoyancy, k z with k = (1 - rho / rho_p) w^2, and Stokes drag,
    // deflected by the Coriolis force. With z = x + i y: z'' = k z - z' / tau - 2 i w z', so
    // z = (lambda_1 e^{lambda_2 t} - lambda_2 e^{lambda_1 t}) z0 / (lambda_1 - lambda_2) for the roots of
    // lambda^2 + (1 / tau + 2 i w) lambda - k. A Coriolis force of the wrong sign deflects the other way, one
    // missing not at all, by 0.2 at t = 1; the tolerance is the gas's truncation error, as above
    using C = std::complex<double>;
    const double w = 1.0, tau = 0.5, t = 1.0, x0[2] = {1.5, 0.0}, v0[2] = {0.0, 0.0};
    const particles::Record r = run_particle(particle_in_annulus(w, w, tau, x0, v0, 400, t / 400, false, ""));
    const double k = (1.0 - 1.0 / 1000.0) * w * w;
    const C b(1.0 / tau, 2.0 * w), root = std::sqrt(b * b + 4.0 * k);
    const C l1 = 0.5 * (-b + root), l2 = 0.5 * (-b - root), z0(x0[0], x0[1]);
    const C z = (l1 * std::exp(l2 * t) - l2 * std::exp(l1 * t)) * z0 / (l1 - l2);
    const C dz = l1 * l2 * (std::exp(l2 * t) - std::exp(l1 * t)) * z0 / (l1 - l2);
    ASSERT_GT(std::abs(z - z0), 0.1);
    EXPECT_NEAR(r.x[0], z.real(), 5e-3);
    EXPECT_NEAR(r.x[1], z.imag(), 5e-3);
    EXPECT_NEAR(r.v[0], dz.real(), 5e-3);
    EXPECT_NEAR(r.v[1], dz.imag(), 5e-3);
}

namespace {

constexpr double SOURCE_W[3] = {N_DIM == 3 ? 0.6 : 0.0, N_DIM == 3 ? -0.8 : 0.0, 1.3};
constexpr double SOURCE_X0[3] = {0.3, 0.2, 0.4};

double source_rho(const double * x) {
    return 1.0 + 0.2 * std::sin(2.0 * M_PI * x[0]) * std::cos(2.0 * M_PI * x[1]) *
                     (N_DIM == 3 ? std::cos(2.0 * M_PI * x[2]) : 1.0);
}

void source_u(const double * x, double * u) {
    u[0] = 0.3 + 0.1 * std::cos(2.0 * M_PI * x[1]);
    u[1] = 0.2 * std::sin(2.0 * M_PI * x[0]);
    u[2] = 0.1 * std::sin(2.0 * M_PI * x[1]);
}

/** @brief A smooth state of varying density and momentum in a periodic box, in the [frame] of SOURCE_W, or none. */
std::string source_box(const std::string & mesh, const uint32_t n, const std::string & recon, const bool frame) {
    std::ostringstream s;
    s << "[run]\nn_steps = 1\ncfl = 0.4\n[mesh]\ntype = \"" << mesh << "\"\nNx = " << n << "\nNy = " << n
      << "\nLx = 1.0\nLy = 1.0\n";
    if (N_DIM == 3) s << "Nz = " << n << "\nLz = 1.0\n";
    s << "[[periodic]]\nzones = [\"left\", \"right\"]\n[[periodic]]\nzones = [\"bottom\", \"top\"]\n";
    if (N_DIM == 3) s << "[[periodic]]\nzones = [\"back\", \"front\"]\n";
    s << "[initialize]\ntype = \"analytical\"\nn_subdivisions = " << (N_DIM == 2 ? 6 : 2) << "\n"
      << "rho = \"1 + 0.2 * sin(2 * pi * x) * cos(2 * pi * y)" << (N_DIM == 3 ? " * cos(2 * pi * z)" : "") << "\"\n"
      << "u = [\"0.3 + 0.1 * cos(2 * pi * y)\", \"0.2 * sin(2 * pi * x)\""
      << (N_DIM == 3 ? ", \"0.1 * sin(2 * pi * y)\"" : "") << "]\np = \"1 + 0.1 * cos(2 * pi * x)\"\n"
      << "[numerics]\nriemann_solver = \"HLLC\"\ntime_integrator = \"SSPRK3\"\n"
      << "[numerics.face_reconstruction]\n" << recon
      << "[physics]\ntype = \"euler\"\ngamma = 1.4\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\n"
      << "[output]\ncheck_interval = 1000000\n";
    if (frame) {
        s << "[frame]\nangular_velocity = "
          << (N_DIM == 2 ? number(SOURCE_W[2])
                         : "[" + number(SOURCE_W[0]) + ", " + number(SOURCE_W[1]) + ", " + number(SOURCE_W[2]) + "]")
          << "\norigin = [" << number(SOURCE_X0[0]) << ", " << number(SOURCE_X0[1])
          << (N_DIM == 3 ? ", " + number(SOURCE_X0[2]) : "") << "]\n";
    }
    return s.str();
}

/** @brief The right-hand side of every owned cell of a solver's state (per unit volume, as calc_rhs leaves it). */
std::vector<std::array<double, N_CONSERVATIVE>> rhs_of(Solver & solver) {
    const Mesh & mesh = *solver.get_mesh();
    State rhs("rhs", mesh.n_cells, 0);
    solver.calc_rhs(solver.state(), rhs, 0.0_r);
    auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), rhs.flow);
    std::vector<std::array<double, N_CONSERVATIVE>> out(mesh.n_owned());
    for (uint32_t c = 0; c < mesh.n_owned(); c++) FOR_I_CONSERVATIVE out[c][i] = double(h(c, i));
    return out;
}

/**
 * @brief The mean error over the cells of the frame's momentum and energy sources of a source_box against their
 *        exact cell averages, int (rho a_c - 2 Omega x rho u) dV / V and int rho u . a_c dV / V.
 */
double frame_source_error(const std::string & mesh_type, const uint32_t n, const std::string & recon) {
    std::vector<std::array<double, N_CONSERVATIVE>> without;
    {
        Solver solver;
        solver.set_distributed(false);
        solver.init(parse_toml(source_box(mesh_type, n, recon, false)));
        without = rhs_of(solver);
    }
    Solver solver;
    solver.set_distributed(false);
    solver.init(parse_toml(source_box(mesh_type, n, recon, true)));
    const auto with = rhs_of(solver);
    const Mesh & mesh = *solver.get_mesh();
    const curved::Geometry geometry(mesh, curved::Surfaces{});
    double sum = 0.0;
    for (uint32_t c = 0; c < mesh.n_owned(); c++) {
        std::vector<curved::Vec3> x;
        std::vector<double> w;
        geometry.cell_rule(c, 10, x, w);
        double V = 0.0, exact[N_DIM + 1] = {};
        for (size_t q = 0; q < w.size(); q++) {
            double r[3] = {}, u[3];
            FOR_I_DIM r[i] = x[q][i] - SOURCE_X0[i];
            source_u(x[q].data(), u);
            const double rho = source_rho(x[q].data()), m[3] = {rho * u[0], rho * u[1], N_DIM == 3 ? rho * u[2] : 0.0};
            const double w2 = SOURCE_W[0] * SOURCE_W[0] + SOURCE_W[1] * SOURCE_W[1] + SOURCE_W[2] * SOURCE_W[2];
            const double wr = SOURCE_W[0] * r[0] + SOURCE_W[1] * r[1] + SOURCE_W[2] * r[2];
            const double wm[3] = {SOURCE_W[1] * m[2] - SOURCE_W[2] * m[1], SOURCE_W[2] * m[0] - SOURCE_W[0] * m[2],
                                  SOURCE_W[0] * m[1] - SOURCE_W[1] * m[0]};
            FOR_I_DIM {
                const double a = w2 * r[i] - wr * SOURCE_W[i];
                exact[i] += w[q] * (rho * a - 2.0 * wm[i]);
                exact[N_DIM] += w[q] * m[i] * a;
            }
            V += w[q];
        }
        for (uint8_t i = 0; i <= N_DIM; i++) sum += std::abs(with[c][1 + i] - without[c][1 + i] - exact[i] / V);
    }
    return sum / (mesh.n_owned() * (N_DIM + 1));
}

} // namespace

using FrameSourceParam = std::tuple<std::string, std::string>;
class FrameSourceOrder : public ::testing::TestWithParam<FrameSourceParam> {};

TEST_P(FrameSourceOrder, CentrifugalSourceOfVaryingDensityConvergesAtTheReconstructionsOrder) {
    // The centroid rule rho a_c(x_c) misses K int (rho - avg rho)(x - x_c) dV / V = O(h^2) of the centrifugal force
    // and its work where density and momentum vary (K the gradient of a_c); TENO of order p integrates its
    // polynomials, whose error O(h^p) times x - x_c leaves O(h^(p+1)). MUSCL keeps the centroid rule
    const auto [mesh, scheme] = GetParam();
    const bool teno = scheme != "MUSCL";
    const int p = teno ? scheme.back() - '0' : 1;
    if (teno) {
        SKIP_IN_SINGLE_PRECISION("TENO's errors at n = 64 reach the round-off of omega and of the sources");
    }
    // No cell troubled: the smooth state is resolved, and troubled cells fall back to the centroid rule
    const std::string recon = teno ? "type = \"TENO\"\norder = " + std::string(1, scheme.back()) +
                                         "\ntroubled_threshold = 1.0\ntroubled_upper = 10.0\n"
                                   : "type = \"MUSCL\"\n";
    const std::vector<double> n = N_DIM == 2 ? std::vector<double>{16, 32, 64} : std::vector<double>{8, 12, 16};
    std::vector<double> errors;
    for (const double k : n) errors.push_back(frame_source_error(mesh, uint32_t(k), recon));
    verification::expect_order({"rotating_frame", scheme, verification::cells_of(mesh),
                                "mean error of the frame's sources, varying density", n, errors, p + 1.0,
                                p + 1.0 - 0.5});
}

INSTANTIATE_TEST_SUITE_P(RotatingFrame, FrameSourceOrder,
                         ::testing::Combine(::testing::Values("cartesian", N_DIM == 2 ? "cartesian_tri" : "cartesian_tet"),
                                            ::testing::Values("MUSCL", "TENO3", "TENO5")));
INSTANTIATE_TEST_SUITE_P(DISABLED_Verification, FrameSourceOrder,
                         ::testing::Combine(::testing::Values("cartesian", N_DIM == 2 ? "cartesian_tri" : "cartesian_tet"),
                                            ::testing::Values("TENO4")));
