/**
 * @file entropy_flux_test.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Entropy-conservative two-point flux of the hybrid convective flux.
 * @version 0.1
 * @date 2026-12-01
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include <gtest/gtest.h>
#include <Kokkos_Core.hpp>

#include <array>
#include <cmath>
#include <memory>
#include <sstream>
#include <string>

#include "comm.h"
#include "data_paths.h"
#include "input.h"
#include "riemann_solver.h"
#include "solver.h"
#include "test_fixtures.h"

namespace {

constexpr double GAMMA = 1.4;

/** @brief Entropy variables dU/dU_cons of U = -rho s / (gamma - 1), s = ln(p rho^-gamma), of W = [rho, u, p]. */
std::array<double, N_CONSERVATIVE> entropy_variables(const double * W) {
    std::array<double, N_CONSERVATIVE> v{};
    const double rho = W[0], p = W[N_DIM + 1];
    double u2 = 0.0;
    FOR_I_DIM u2 += W[1 + i] * W[1 + i];
    const double s = std::log(p) - GAMMA * std::log(rho);
    v[0] = (GAMMA - s) / (GAMMA - 1.0) - 0.5 * rho * u2 / p;
    FOR_I_DIM v[1 + i] = rho * W[1 + i] / p;
    v[N_DIM + 1] = -rho / p;
    return v;
}

/** @brief [v] . F - [rho u . n] of a two-point flux, and the scale |[v]| |F| of its round-off. */
template <typename Flux>
std::pair<double, double> tadmor_residual(Flux flux, const double * W_l, const double * W_r, const double * n) {
    rtype Wl[N_CONSERVATIVE], Wr[N_CONSERVATIVE], nr[N_DIM], F[N_CONSERVATIVE];
    FOR_I_CONSERVATIVE {
        Wl[i] = static_cast<rtype>(W_l[i]);
        Wr[i] = static_cast<rtype>(W_r[i]);
    }
    FOR_I_DIM nr[i] = static_cast<rtype>(n[i]);
    flux(F, nr, Wl, Wr);
    const auto v_l = entropy_variables(W_l), v_r = entropy_variables(W_r);
    double residual = 0.0, scale = 0.0;
    FOR_I_CONSERVATIVE {
        residual += (v_r[i] - v_l[i]) * double(F[i]);
        scale += std::abs((v_r[i] - v_l[i]) * double(F[i]));
    }
    double un_l = 0.0, un_r = 0.0;
    FOR_I_DIM {
        un_l += W_l[1 + i] * n[i];
        un_r += W_r[1 + i] * n[i];
    }
    return {residual - (W_r[0] * un_r - W_l[0] * un_l), scale};
}

void ranocha(rtype * F, const rtype * n, const rtype * W_l, const rtype * W_r) {
    riemann::Ranocha::calc_flux(F, n, W_l, W_r, static_cast<rtype>(GAMMA));
}

void keep(rtype * F, const rtype * n, const rtype * W_l, const rtype * W_r) {
    riemann::KEEP::calc_flux(F, n, W_l, W_r, static_cast<rtype>(GAMMA));
}

} // namespace

TEST(EntropyFlux, LogMeanMatchesItsDefinitionOnBothSidesOfTheSeriesThreshold) {
    // Ratios from round-off (the series) through the threshold (f2 = 1e-4 in
    // double, 1e-2 in single) to far apart (the logarithm)
    for (const double ratio : {1.0 + 1e-7, 1.0 + 1e-3, 1.015, 1.02, 1.1, 1.22, 1.3, 3.0, 100.0}) {
        const long double x = 0.7L, y = x * static_cast<long double>(ratio);
        const long double exact = ratio == 1.0 + 1e-7 ? (x + y) / 2.0L : (y - x) / std::log(y / x);
        const double mean = double(riemann::ln_mean(static_cast<rtype>(x), static_cast<rtype>(y)));
        EXPECT_NEAR(mean, static_cast<double>(exact), precision_tol<double>(1e-14, 1e-6) * static_cast<double>(exact))
            << "y / x = " << ratio;
        EXPECT_EQ(riemann::ln_mean(static_cast<rtype>(x), static_cast<rtype>(y)),
                  riemann::ln_mean(static_cast<rtype>(y), static_cast<rtype>(x)));
    }
}

TEST(EntropyFlux, RanochaFluxSatisfiesTadmorsConditionAndIsConsistent) {
    // Pairs far apart: a shock's, a contact's, a shear layer's
    const double n[3] = {0.6, -0.48, N_DIM == 3 ? 0.64 : 0.0};
    double norm = 0.0;
    FOR_I_DIM norm += n[i] * n[i];
    double n_unit[3];
    FOR_I_DIM n_unit[i] = n[i] / std::sqrt(norm);
    const double states[][5] = {{1.0, 0.3, -0.2, 0.1, 1.0},  {0.125, -0.4, 0.5, 0.2, 0.1}, {3.0, 0.0, 0.0, 0.0, 1.0},
                                {0.9, 2.0, -1.0, 0.5, 0.05}, {1.0, 0.31, -0.2, 0.1, 1.001}};
    double worst_keep = 0.0;
    for (const auto & a : states) {
        for (const auto & b : states) {
            double W_l[N_CONSERVATIVE], W_r[N_CONSERVATIVE];
            W_l[0] = a[0];
            W_r[0] = b[0];
            FOR_I_DIM {
                W_l[1 + i] = a[1 + i];
                W_r[1 + i] = b[1 + i];
            }
            W_l[N_DIM + 1] = a[4];
            W_r[N_DIM + 1] = b[4];
            const auto [residual, scale] = tadmor_residual(ranocha, W_l, W_r, n_unit);
            EXPECT_NEAR(residual, 0.0, precision_tol<double>(1e-13, 2e-5) * (scale + 1.0));
            const auto [keep_residual, keep_scale] = tadmor_residual(keep, W_l, W_r, n_unit);
            worst_keep = std::max(worst_keep, std::abs(keep_residual) / (keep_scale + 1.0));
        }
        // Equal states: the physical flux
        rtype W[N_CONSERVATIVE], nr[N_DIM], F[N_CONSERVATIVE], U[N_CONSERVATIVE], F_exact[N_CONSERVATIVE];
        W[0] = static_cast<rtype>(a[0]);
        FOR_I_DIM W[1 + i] = static_cast<rtype>(a[1 + i]);
        W[N_DIM + 1] = static_cast<rtype>(a[4]);
        FOR_I_DIM nr[i] = static_cast<rtype>(n_unit[i]);
        ranocha(F, nr, W, W);
        riemann::physical_flux(W, nr, static_cast<rtype>(GAMMA), U, F_exact);
        FOR_I_CONSERVATIVE EXPECT_NEAR(F[i], F_exact[i], precision_tol<double>(1e-14, 1e-6) * (std::abs(double(F_exact[i])) + 1.0));
    }
    // KEEP is not entropy conservative
    EXPECT_GT(worst_keep, 1e-3);
}

namespace {

std::unique_ptr<Solver> make_solver(const std::string & input) {
    auto solver = std::make_unique<Solver>();
    solver->init(parse_toml(input));
    return solver;
}

/** @brief Periodic Euler box [0, 1]^d of n^d cells (triangles, tetrahedra) with a smooth vortical field. */
std::string euler_box(const uint32_t n, const std::string & numerics, const std::string & reconstruction,
                      const std::string & initial) {
    std::ostringstream s;
    s << "[run]\nn_steps = 10\ncfl = 0.5\n[mesh]\ntype = \"" << (N_DIM == 2 ? "cartesian_tri" : "cartesian_tet")
      << "\"\nNx = " << n << "\nNy = " << n << "\nLx = 1.0\nLy = 1.0\n"
      << (N_DIM == 3 ? "Nz = " + std::to_string(n) + "\nLz = 1.0\n[[periodic]]\nzones = [\"back\", \"front\"]\n" : "")
      << "[[periodic]]\nzones = [\"left\", \"right\"]\n[[periodic]]\nzones = [\"bottom\", \"top\"]\n"
      << "[initialize]\ntype = \"analytical\"\n" << initial
      << "[numerics]\nriemann_solver = \"HLLC\"\n" << numerics << "[numerics.face_reconstruction]\n" << reconstruction
      << "[physics]\ntype = \"euler\"\ngamma = 1.4\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\n"
      << "[output]\ncheck_interval = 1000000\n";
    return s.str();
}

const std::string VORTICAL =
    N_DIM == 2 ? "rho = \"1.0 + 0.3 * sin(6.283185307179586 * (x + y))\"\np = \"1.0 + 0.2 * cos(6.283185307179586 * x)\"\n"
                 "u = [\"sin(6.283185307179586 * x) * cos(6.283185307179586 * y)\", "
                 "\"-cos(6.283185307179586 * x) * sin(6.283185307179586 * y) + 0.2\"]\n"
               : "rho = \"1.0 + 0.3 * sin(6.283185307179586 * (x + y + z))\"\np = \"1.0 + 0.2 * cos(6.283185307179586 * x)\"\n"
                 "u = [\"sin(6.283185307179586 * x) * cos(6.283185307179586 * y) * cos(6.283185307179586 * z)\", "
                 "\"-cos(6.283185307179586 * x) * sin(6.283185307179586 * y) * cos(6.283185307179586 * z)\", "
                 "\"0.3 * sin(6.283185307179586 * x)\"]\n";

// A threshold of 1 never selects the Riemann solver
const std::string CENTRAL = "convective_flux = \"hybrid\"\n[numerics.hybrid]\nsensor_threshold = 1.0\ncontact_threshold = 0.0\n";

/** @brief sum_c V_c v(U_c) . dU_c/dt of the solver's state, the rate of the entropy -rho s / (gamma - 1), and its scale. */
std::pair<double, double> entropy_rate(Solver & solver) {
    const auto mesh = solver.get_mesh();
    State rhs("rhs", mesh->n_cells, 0);
    solver.calc_rhs(solver.state(), rhs, 0.0_r);
    solver.copy_device_to_host();
    auto h_rhs = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), rhs.flow);
    double rate = 0.0, scale = 0.0;
    for (uint32_t c = 0; c < mesh->n_owned(); c++) {
        double W[N_CONSERVATIVE];
        const double rho = double(solver.h_conservatives(c, 0));
        double u2 = 0.0;
        W[0] = rho;
        FOR_I_DIM {
            W[1 + i] = double(solver.h_conservatives(c, 1 + i)) / rho;
            u2 += W[1 + i] * W[1 + i];
        }
        W[N_DIM + 1] = (GAMMA - 1.0) * (double(solver.h_conservatives(c, N_DIM + 1)) - 0.5 * rho * u2);
        const auto v = entropy_variables(W);
        const double V = double(mesh->h_cell_measure(c));
        FOR_I_CONSERVATIVE {
            rate += v[i] * double(h_rhs(c, i)) * V;
            scale += std::abs(v[i] * double(h_rhs(c, i))) * V;
        }
    }
    const auto sums = comm::allreduce(std::array<double, 2>{rate, scale}, comm::Op::SUM);
    return {sums[0], sums[1]};
}

} // namespace

TEST(EntropyFlux, CellAverageRanochaFluxProducesNoEntropyOnAPeriodicMesh) {
    // On the cells' values every face's entropy flux telescopes: the
    // semi-discrete entropy changes by round-off only, after the flow has left
    // its initial field. MUSCL's states feed nothing: two_point = "ranocha"
    // defaults to central = "cell_averages"
    const uint32_t n = N_DIM == 2 ? 16 : 6;
    const std::string muscl = "type = \"MUSCL\"\nlimiter = \"none\"\n";
    auto ec = make_solver(euler_box(n, CENTRAL + "two_point = \"ranocha\"\n", muscl, VORTICAL));
    ec->run();
    const auto [rate, scale] = entropy_rate(*ec);
    EXPECT_GT(scale, 1.0);
    EXPECT_NEAR(rate, 0.0, precision_tol<double>(1e-12, 1e-5) * scale);
    // KEEP on the same states produces entropy of either sign
    auto keep = make_solver(euler_box(n, CENTRAL + "central = \"cell_averages\"\n", muscl, VORTICAL));
    keep->run();
    const auto [keep_rate, keep_scale] = entropy_rate(*keep);
    EXPECT_GT(std::abs(keep_rate), 1e-6 * keep_scale);
    // On the reconstructed states the flux is no longer entropy conservative
    auto reconstructed = make_solver(euler_box(n, CENTRAL + "two_point = \"ranocha\"\ncentral = \"reconstructed\"\n",
                                               muscl, VORTICAL));
    reconstructed->run();
    const auto [rec_rate, rec_scale] = entropy_rate(*reconstructed);
    EXPECT_GT(std::abs(rec_rate), 1e-6 * rec_scale);
}

TEST(EntropyFlux, RanochaFluxKeepsPressureAndVelocityUniformAcrossDensityWaves) {
    // Pressure equilibrium: a density wave advected at uniform u and p leaves
    // them uniform to round-off; KEEP's arithmetic means of rho and e do not
    const uint32_t n = N_DIM == 2 ? 16 : 6;
    const std::string wave = N_DIM == 2 ? "rho = \"1.0 + 0.5 * sin(6.283185307179586 * (x + 2 * y))\"\np = \"1.0\"\n"
                                          "u = [\"0.7\", \"-0.4\"]\n"
                                        : "rho = \"1.0 + 0.5 * sin(6.283185307179586 * (x + 2 * y - z))\"\np = \"1.0\"\n"
                                          "u = [\"0.7\", \"-0.4\", \"0.3\"]\n";
    auto deviation = [&](const std::string & two_point) {
        auto solver = make_solver(euler_box(n, CENTRAL + two_point, "type = \"FO\"\n", wave));
        solver->run();
        solver->copy_device_to_host();
        double worst = 0.0;
        for (uint32_t c = 0; c < solver->get_mesh()->n_owned(); c++) {
            const double rho = double(solver->h_conservatives(c, 0));
            double u2 = 0.0;
            FOR_I_DIM u2 += std::pow(double(solver->h_conservatives(c, 1 + i)) / rho, 2);
            const double p = (GAMMA - 1.0) * (double(solver->h_conservatives(c, N_DIM + 1)) - 0.5 * rho * u2);
            worst = std::max(worst, std::abs(p - 1.0));
        }
        return comm::allreduce(worst, comm::Op::MAX);
    };
    EXPECT_LT(deviation("two_point = \"ranocha\"\n"), precision_tol<double>(1e-12, 1e-5));
    EXPECT_GT(deviation("two_point = \"keep\"\n"), 1e-4);
}

TEST(EntropyFlux, TwoPointKeyNeedsAKnownValueAndASingleGas) {
    const std::string box = euler_box(4, CENTRAL + "two_point = \"chandrashekar\"\n", "type = \"FO\"\n", VORTICAL);
    EXPECT_THROW(make_solver(box), InputError);
    std::string mixture = euler_box(4, CENTRAL + "two_point = \"ranocha\"\n", "type = \"FO\"\n",
                                    "p = \"1.0e5\"\nT = \"300.0\"\nu = [" + std::string(N_DIM == 2 ? "\"0\", \"0\"" : "\"0\", \"0\", \"0\"") +
                                        "]\nX = { O2 = 1.0, N2 = 3.76 }\n");
    const std::string gas = "gamma = 1.4\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\n";
    mixture.replace(mixture.find(gas), gas.size(), "gas = \"mixture\"\nmechanism = \"" + source_dir() + "/mechanisms/h2o2.yaml\"\n");
    EXPECT_THROW(make_solver(mixture), InputError);
    mixture.replace(mixture.find("ranocha"), 7, "keep");
    EXPECT_NO_THROW(make_solver(mixture));
}
