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

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "comm.h"
#include "data_paths.h"
#include "exact_riemann.h"
#include "gmsh_fixtures.h"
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

/**
 * @brief Periodic Euler box [0, 1]^d with a smooth vortical field: n^d cells
 *        (triangles, tetrahedra), or the mesh file mesh_file.
 */
std::string euler_box(const uint32_t n, const std::string & numerics, const std::string & reconstruction,
                      const std::string & initial, const std::string & mesh_file = "") {
    std::ostringstream s;
    s << "[run]\nn_steps = 10\ncfl = 0.5\n[mesh]\n";
    if (mesh_file.empty()) {
        s << "type = \"" << (N_DIM == 2 ? "cartesian_tri" : "cartesian_tet") << "\"\nNx = " << n << "\nNy = " << n
          << "\nLx = 1.0\nLy = 1.0\n" << (N_DIM == 3 ? "Nz = " + std::to_string(n) + "\nLz = 1.0\n" : "");
    } else {
        s << "type = \"file\"\nfilename = \"" << mesh_file << "\"\n";
    }
    // A mesh file's periodic zones need their translation
    const auto shift = [&](const int d) {
        if (mesh_file.empty()) return std::string();
        std::string t = "translation = [";
        for (int i = 0; i < static_cast<int>(N_DIM); i++) t += std::string(i ? ", " : "") + (i == d ? "1.0" : "0.0");
        return t + "]\n";
    };
    s << (N_DIM == 3 ? "[[periodic]]\nzones = [\"back\", \"front\"]\n" + shift(2) : "")
      << "[[periodic]]\nzones = [\"left\", \"right\"]\n" << shift(0) << "[[periodic]]\nzones = [\"bottom\", \"top\"]\n"
      << shift(1)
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
const std::string CENTRAL = "convective_flux = \"hybrid\"\n[numerics.hybrid]\nsensor_threshold = 1.0\n";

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

TEST(EntropyFlux, CellAverageFluxConservesEntropyOnAJitteredMixedMeshAndDissipationDissipatesIt) {
    // Quadrilaterals and triangles in 2D, hexahedra and prisms in 3D, every
    // interior node displaced: faces of several quadrature rules and
    // non-orthogonal normals, which the identity holds through only if each
    // face's weights sum to its area and both cells see the same normal
    const std::string mesh = N_DIM == 2
                                 ? write_temp_shared("mallard_entropy_mixed.msh", jittered_mixed_mesh(12))
                                 : write_temp_shared("mallard_entropy_mixed.msh", jittered_periodic_mesh_3d(5, 0.2));
    const std::string teno = "type = \"TENO\"\norder = 3\n";
    auto ec = make_solver(euler_box(0, CENTRAL + "two_point = \"ranocha\"\n", teno, VORTICAL, mesh));
    ec->run();
    const auto [rate, scale] = entropy_rate(*ec);
    EXPECT_GT(scale, 1.0);
    EXPECT_NEAR(rate, 0.0, precision_tol<double>(1e-12, 1e-5) * scale);
    auto es = make_solver(euler_box(0, "convective_flux = \"hybrid\"\n[numerics.hybrid]\n"
                                       "dissipation = \"entropy_stable\"\nupwind_floor = 1.0\n",
                                    teno, VORTICAL, mesh));
    es->run();
    const auto [es_rate, es_scale] = entropy_rate(*es);
    EXPECT_LT(es_rate, -1e-4 * es_scale);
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

namespace {

/** @brief W_0 + eps * dW in a rtype array. */
void perturbed(const double * W_0, const double * dW, const double eps, rtype * W) {
    FOR_I_CONSERVATIVE W[i] = static_cast<rtype>(W_0[i] + eps * dW[i]);
}

void jump(const rtype * W_l, const rtype * W_r, rtype * dv) {
    rtype v_l[N_CONSERVATIVE];
    riemann::entropy_variables(W_l, static_cast<rtype>(GAMMA), v_l);
    riemann::entropy_variables(W_r, static_cast<rtype>(GAMMA), dv);
    FOR_I_CONSERVATIVE dv[i] -= v_l[i];
}

} // namespace

TEST(EntropyStableDissipation, MatchesRoesDissipationForSmallJumps) {
    // With the cells' jump as the faces', D is Roe's -|A| [U] / 2 to second
    // order in the jump: R T R^T = dU/dv makes the scaled waves Roe's
    const double n[3] = {0.8, 0.6 * (N_DIM == 3 ? 0.6 : 1.0), N_DIM == 3 ? 0.48 : 0.0};
    rtype n_r[N_DIM];
    FOR_I_DIM n_r[i] = static_cast<rtype>(n[i]);
    // Subsonic (u_n about 0.3 a, clear of Roe's entropy fix), with shear
    const double W_0[N_CONSERVATIVE] = {1.2, 0.4, -0.3,
#if Mallard_DIM == 3
                                        0.2,
#endif
                                        1.0};
    const double dW[N_CONSERVATIVE] = {0.3, -0.5, 0.7,
#if Mallard_DIM == 3
                                       0.4,
#endif
                                       -0.6};
    auto error = [&](const double eps) {
        rtype W_l[N_CONSERVATIVE], W_r[N_CONSERVATIVE], dv[N_CONSERVATIVE], D[N_CONSERVATIVE];
        perturbed(W_0, dW, -0.5 * eps, W_l);
        perturbed(W_0, dW, 0.5 * eps, W_r);
        jump(W_l, W_r, dv);
        riemann::EntropyStableDissipation(W_l, W_r, static_cast<rtype>(GAMMA)).flux(dv, dv, n_r, D);
        rtype roe[N_CONSERVATIVE], U[N_CONSERVATIVE], F_l[N_CONSERVATIVE], F_r[N_CONSERVATIVE];
        riemann::Roe::calc_flux(roe, n_r, W_l, W_r, static_cast<rtype>(GAMMA));
        riemann::physical_flux(W_l, n_r, static_cast<rtype>(GAMMA), U, F_l);
        riemann::physical_flux(W_r, n_r, static_cast<rtype>(GAMMA), U, F_r);
        double diff = 0.0, size = 0.0;
        FOR_I_CONSERVATIVE {
            const double roe_D = double(roe[i]) - 0.5 * (double(F_l[i]) + double(F_r[i]));
            diff += std::pow(double(D[i]) - roe_D, 2);
            size += roe_D * roe_D;
        }
        return std::sqrt(diff / size);
    };
    // The relative error falls as eps^2 (0.5 eps^2) over rounding of about 10 u / eps (u the unit roundoff):
    // single precision's finer jump stays above (200 u)^(1/3), where the rounding is under a tenth of the error
    const double coarse = precision_tol<double>(1e-3, 1e-1), fine = coarse / precision_tol<double>(10.0, 3.0);
    EXPECT_LT(error(coarse), 0.05);
    EXPECT_LT(error(fine), 0.2 * error(coarse));
}

TEST(EntropyStableDissipation, EveryFaceDissipatesEntropyWhateverTheReconstructedJump) {
    // The reconstructed states' jump may have any sign: the waves whose sign
    // differs from the cells' take the cells', so [v]_cells . D <= 0
    uint64_t seed = 12345;
    auto uniform = [&seed](const double lo, const double hi) {
        seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        return lo + (hi - lo) * double(seed >> 11) / double(1ULL << 53);
    };
    rtype n_r[N_DIM];
    FOR_I_DIM n_r[i] = static_cast<rtype>(1.0 / std::sqrt(double(N_DIM)));
    double unfixed_worst = 0.0;
    for (int sample = 0; sample < 2000; sample++) {
        rtype W[4][N_CONSERVATIVE];
        for (auto & w : W) {
            w[0] = static_cast<rtype>(uniform(0.2, 2.0));
            FOR_I_DIM w[1 + i] = static_cast<rtype>(uniform(-1.5, 1.5));
            w[N_DIM + 1] = static_cast<rtype>(uniform(0.2, 2.0));
        }
        rtype dv_cells[N_CONSERVATIVE], dv_faces[N_CONSERVATIVE], D[N_CONSERVATIVE], D_unfixed[N_CONSERVATIVE];
        jump(W[0], W[1], dv_cells);
        jump(W[2], W[3], dv_faces);
        const riemann::EntropyStableDissipation dissipation(W[0], W[1], static_cast<rtype>(GAMMA));
        dissipation.flux(dv_cells, dv_faces, n_r, D);
        double rate = 0.0, scale = 0.0;
        FOR_I_CONSERVATIVE {
            rate += double(dv_cells[i]) * double(D[i]);
            scale += std::abs(double(dv_cells[i]) * double(D[i]));
        }
        EXPECT_LE(rate, precision_tol<double>(1e-13, 1e-5) * scale) << "sample " << sample;
        // The faces' jump as the cells' (no sign check passes) is not entropy stable
        dissipation.flux(dv_faces, dv_faces, n_r, D_unfixed);
        double unfixed = 0.0;
        FOR_I_CONSERVATIVE unfixed += double(dv_cells[i]) * double(D_unfixed[i]);
        unfixed_worst = std::max(unfixed_worst, unfixed);
    }
    EXPECT_GT(unfixed_worst, 0.0);
}

TEST(EntropyStableDissipation, DissipatesEntropyOnAPeriodicMeshAndVanishesWithItsSensor) {
    const uint32_t n = N_DIM == 2 ? 16 : 6;
    const std::string teno = "type = \"TENO\"\norder = 3\n";
    // Dissipation on every face, from TENO's states
    auto everywhere = make_solver(euler_box(n, "convective_flux = \"hybrid\"\n[numerics.hybrid]\n"
                                               "dissipation = \"entropy_stable\"\nupwind_floor = 1.0\n",
                                            teno, VORTICAL));
    everywhere->run();
    const auto [rate, scale] = entropy_rate(*everywhere);
    EXPECT_LT(rate, -1e-4 * scale);
    // Nowhere: the entropy-conservative flux alone
    auto nowhere = make_solver(euler_box(n, CENTRAL + "dissipation = \"entropy_stable\"\n", teno, VORTICAL));
    nowhere->run();
    const auto [ec_rate, ec_scale] = entropy_rate(*nowhere);
    EXPECT_NEAR(ec_rate, 0.0, precision_tol<double>(1e-12, 1e-5) * ec_scale);
}

namespace {

/** @brief W = [rho, u, p] of cell c of the solver's host state. */
void cell_W(const Solver & solver, const int32_t c, rtype * W) {
    const double rho = double(solver.h_conservatives(c, 0));
    double u2 = 0.0;
    W[0] = static_cast<rtype>(rho);
    FOR_I_DIM {
        const double u = double(solver.h_conservatives(c, 1 + i)) / rho;
        W[1 + i] = static_cast<rtype>(u);
        u2 += u * u;
    }
    W[N_DIM + 1] = static_cast<rtype>((GAMMA - 1.0) * (double(solver.h_conservatives(c, N_DIM + 1)) - 0.5 * rho * u2));
}

} // namespace

TEST(EntropyStableDissipation, SolverRateIsTheSumOfTheFacesScaledByTheSensor) {
    // First order: each face's term of the entropy rate is phi A [v] . D of
    // the two cells (the entropy-conservative part adds none), with phi the
    // upwind floor where the sensor never fires
    const uint32_t n = N_DIM == 2 ? 12 : 5;
    auto solver = make_solver(euler_box(n, CENTRAL + "dissipation = \"entropy_stable\"\nupwind_floor = 0.5\n",
                                        "type = \"FO\"\n", VORTICAL));
    const auto [rate, scale] = entropy_rate(*solver);
    const auto m = solver->get_mesh();
    double faces = 0.0;
    for (uint32_t f = 0; f < m->n_faces; f++) {
        const int32_t c0 = m->h_cells_of_face(f, 0), c1 = m->h_cells_of_face(f, 1);
        if (static_cast<uint32_t>(c0) >= m->n_owned() || c1 < 0) continue;
        rtype W_0[N_CONSERVATIVE], W_1[N_CONSERVATIVE], dv[N_CONSERVATIVE], D[N_CONSERVATIVE], normal[N_DIM];
        cell_W(*solver, c0, W_0);
        cell_W(*solver, c1, W_1);
        jump(W_0, W_1, dv);
        double norm = 0.0;
        FOR_I_DIM norm += double(m->h_face_normals(f, i)) * double(m->h_face_normals(f, i));
        FOR_I_DIM normal[i] = static_cast<rtype>(double(m->h_face_normals(f, i)) / std::sqrt(norm));
        riemann::EntropyStableDissipation(W_0, W_1, static_cast<rtype>(GAMMA)).flux(dv, dv, normal, D);
        FOR_I_CONSERVATIVE faces += 0.5 * double(m->h_face_area(f)) * double(dv[i]) * double(D[i]);
    }
    faces = comm::allreduce(faces, comm::Op::SUM);
    EXPECT_LT(faces, 0.0);
    EXPECT_NEAR(rate, faces, precision_tol<double>(1e-10, 1e-4) * scale);
}

TEST(EntropyStableDissipation, DissipatesTheReconstructedJumpNotTheCells) {
    // In smooth flow TENO's jump is far below the cells', and so is the dissipation
    const uint32_t n = N_DIM == 2 ? 16 : 6;
    const std::string everywhere = CENTRAL + "dissipation = \"entropy_stable\"\nupwind_floor = 1.0\n";
    auto teno = make_solver(euler_box(n, everywhere, "type = \"TENO\"\norder = 3\n", VORTICAL));
    auto first_order = make_solver(euler_box(n, everywhere, "type = \"FO\"\n", VORTICAL));
    const double teno_rate = entropy_rate(*teno).first, fo_rate = entropy_rate(*first_order).first;
    EXPECT_LT(fo_rate, 0.0);
    EXPECT_LT(teno_rate, 0.0);
    EXPECT_LT(std::abs(teno_rate), 0.3 * std::abs(fo_rate));
}

TEST(EntropyStableDissipation, NeedsTheEntropyConservativeFluxOnTheCellValues) {
    const std::string es = "convective_flux = \"hybrid\"\n[numerics.hybrid]\ndissipation = \"entropy_stable\"\n";
    const std::string fo = "type = \"FO\"\n";
    EXPECT_NO_THROW(make_solver(euler_box(4, es, fo, VORTICAL)));
    EXPECT_THROW(make_solver(euler_box(4, es + "two_point = \"keep\"\n", fo, VORTICAL)), InputError);
    EXPECT_THROW(make_solver(euler_box(4, es + "central = \"reconstructed\"\n", fo, VORTICAL)), InputError);
    EXPECT_THROW(make_solver(euler_box(4, "convective_flux = \"hybrid\"\n[numerics.hybrid]\ndissipation = \"tecno\"\n",
                                       fo, VORTICAL)),
                 InputError);
}

#if Mallard_DIM == 2

namespace {

/** @brief L1 density error of Sod's problem (TENO5, 200 cells) against the exact solution, and the largest density. */
std::pair<double, double> sod(const std::string & numerics) {
    std::string input = "[run]\nt_stop = 0.2\ncfl = 0.5\n[mesh]\ntype = \"cartesian_tri\"\nNx = 200\nNy = 2\nLx = 1.0\n"
                        "Ly = 0.01\n[initialize]\ntype = \"analytical\"\nrho = \"x < 0.5 ? 1.0 : 0.125\"\n"
                        "u = [\"0.0\", \"0.0\"]\np = \"x < 0.5 ? 1.0 : 0.1\"\n"
                        "[[boundaries]]\nname = \"left\"\ntype = \"outlet_extrapolation\"\n"
                        "[[boundaries]]\nname = \"right\"\ntype = \"outlet_extrapolation\"\n"
                        "[[boundaries]]\nname = \"bottom\"\ntype = \"symmetry\"\n"
                        "[[boundaries]]\nname = \"top\"\ntype = \"symmetry\"\n"
                        "[numerics]\nriemann_solver = \"HLLC\"\n" + numerics +
                        "[numerics.face_reconstruction]\ntype = \"TENO\"\norder = 5\n"
                        "[physics]\ntype = \"euler\"\ngamma = 1.4\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\n"
                        "[output]\ncheck_interval = 1000000\n";
    auto solver = make_solver(input);
    solver->run();
    solver->copy_device_to_host();
    ExactRiemann exact(1.0, 0.0, 1.0, 0.125, 0.0, 0.1, 1.4);
    const auto m = solver->get_mesh();
    double err = 0.0, vol = 0.0, rho_max = 0.0;
    for (uint32_t c = 0; c < m->n_owned(); c++) {
        double rho, u, p;
        exact.sample((double(m->h_cell_coords(c, 0)) - 0.5) / double(solver->get_time()), rho, u, p);
        err += std::abs(double(solver->h_conservatives(c, 0)) - rho) * double(m->h_cell_volume(c));
        vol += double(m->h_cell_volume(c));
        rho_max = std::max(rho_max, double(solver->h_conservatives(c, 0)));
    }
    const auto sums = comm::allreduce(std::array<double, 2>{err, vol}, comm::Op::SUM);
    return {sums[0] / sums[1], comm::allreduce(rho_max, comm::Op::MAX)};
}

} // namespace

TEST(EntropyStableDissipation, CapturesSodsShockWithoutOscillations) {
    const auto [riemann_error, riemann_max] = sod("convective_flux = \"hybrid\"\n");
    const auto [es_error, es_max] = sod("convective_flux = \"hybrid\"\n[numerics.hybrid]\ndissipation = \"entropy_stable\"\n");
    // Without dissipation the shock oscillates
    const auto [ec_error, ec_max] = sod("convective_flux = \"hybrid\"\n[numerics.hybrid]\ndissipation = \"entropy_stable\"\n"
                                        "sensor_threshold = 1.0\n");
    // The central fluxes differ too: Ranocha's is a little less accurate at the contact than KEEP
    EXPECT_LT(es_error, 1.4 * riemann_error);
    EXPECT_LT(es_max, 1.01);
    EXPECT_GT(ec_error, 1.5 * es_error);
}

#endif

namespace {

/** @brief The integrals table that turns the entropy budget on, writing to file. */
std::string entropy_integrals(const std::string & file, const std::string & more = "") {
    return "[integrals]\ninterval = 1000000\nentropy = true\nfile = \"" + file + "\"\n" + more;
}

/** @brief sum_c V rho s, s = c_v ln(p rho^-gamma), of the solver's state (R = 1). */
double entropy_of_state(Solver & solver) {
    solver.copy_device_to_host();
    const auto mesh = solver.get_mesh();
    double sum = 0.0;
    for (uint32_t c = 0; c < mesh->n_owned(); c++) {
        const double rho = double(solver.h_conservatives(c, 0));
        double u2 = 0.0;
        FOR_I_DIM u2 += std::pow(double(solver.h_conservatives(c, 1 + i)) / rho, 2);
        const double p = (GAMMA - 1.0) * (double(solver.h_conservatives(c, N_DIM + 1)) - 0.5 * rho * u2);
        sum += rho / (GAMMA - 1.0) * (std::log(p) - GAMMA * std::log(rho)) * double(mesh->h_cell_measure(c));
    }
    return comm::allreduce(sum, comm::Op::SUM);
}

} // namespace

TEST(EntropyBudget, ProductionIsTheEntropyRateOfAPeriodicMeshAndVanishesForTheEntropyConservativeFlux) {
    // With R = 1, rho s = -rho s / (gamma - 1) of entropy_rate's sign flipped: on a periodic mesh the
    // production is the whole rate, zero for the entropy-conservative flux and positive with its
    // dissipation
    const std::string mesh = N_DIM == 2
                                 ? write_temp_shared("mallard_entropy_budget.msh", jittered_mixed_mesh(12))
                                 : write_temp_shared("mallard_entropy_budget.msh", jittered_periodic_mesh_3d(5, 0.2));
    const std::string teno = "type = \"TENO\"\norder = 3\n";
    const std::string file = "entropy_budget_periodic.csv";
    auto ec = make_solver(euler_box(0, CENTRAL + "two_point = \"ranocha\"\n", teno, VORTICAL, mesh) +
                          entropy_integrals(file));
    ec->run();
    const auto [rate, scale] = entropy_rate(*ec);
    const EntropyBudget b = ec->entropy_budget();
    EXPECT_GT(scale, 1.0);
    EXPECT_NEAR(double(b.production), 0.0, precision_tol<double>(1e-12, 1e-5) * scale);
    const double s = entropy_of_state(*ec);
    EXPECT_NEAR(double(b.entropy), s, precision_tol<double>(1e-12, 1e-5) * std::abs(s));
    auto es = make_solver(euler_box(0, "convective_flux = \"hybrid\"\n[numerics.hybrid]\n"
                                       "dissipation = \"entropy_stable\"\nupwind_floor = 1.0\n",
                                    teno, VORTICAL, mesh) +
                          entropy_integrals(file));
    es->run();
    const auto [es_rate, es_scale] = entropy_rate(*es);
    const EntropyBudget e = es->entropy_budget();
    EXPECT_GT(double(e.production), 1e-4 * es_scale);
    EXPECT_NEAR(double(e.production), -es_rate, precision_tol<double>(1e-12, 1e-5) * es_scale);
    std::filesystem::remove(file);
}

TEST(EntropyBudget, ProductionLeavesOutTheEntropyThatCrossesTheBoundaries) {
    // Flow through open ends carries entropy in and out; the entropy-conservative flux produces none
    const uint32_t n = N_DIM == 2 ? 16 : 6;
    const std::string file = "entropy_budget_open.csv";
    std::string input = euler_box(n, CENTRAL + "two_point = \"ranocha\"\n", "type = \"MUSCL\"\nlimiter = \"none\"\n",
                                  VORTICAL) +
                        entropy_integrals(file) +
                        "[[boundaries]]\nname = \"left\"\ntype = \"outlet_extrapolation\"\n"
                        "[[boundaries]]\nname = \"right\"\ntype = \"outlet_extrapolation\"\n";
    const std::string periodic = "[[periodic]]\nzones = [\"left\", \"right\"]\n";
    input.erase(input.find(periodic), periodic.size());
    auto solver = make_solver(input);
    solver->run();
    const auto [rate, scale] = entropy_rate(*solver);
    const EntropyBudget b = solver->entropy_budget();
    EXPECT_GT(std::abs(rate), 1e-3 * scale);
    EXPECT_NEAR(double(b.production), 0.0, precision_tol<double>(1e-12, 1e-5) * scale);
    std::filesystem::remove(file);
}

TEST(EntropyBudget, IntegralsWriteItsColumnsAfterTheKineticEnergyBudget) {
    const uint32_t n = N_DIM == 2 ? 8 : 4;
    const std::string file = "entropy_budget_columns.csv";
    auto solver = make_solver(euler_box(n, "convective_flux = \"hybrid\"\n[numerics.hybrid]\nupwind_floor = 0.5\n",
                                        "type = \"FO\"\n", VORTICAL) +
                              "[integrals]\ninterval = 1\nbudget = true\nentropy = true\nfile = \"" + file + "\"\n");
    solver->run();
    const EntropyBudget e = solver->entropy_budget();
    const KineticEnergyBudget k = solver->kinetic_energy_budget();
    if (comm::is_root()) {
        std::ifstream in(file);
        std::string header, units, line, last;
        std::getline(in, header);
        std::getline(in, units);
        while (std::getline(in, line)) last = line;
        std::vector<std::string> names, values;
        for (auto [text, out] : {std::pair{header, &names}, std::pair{last, &values}}) {
            std::stringstream s(text);
            for (std::string cell; std::getline(s, cell, ',');) out->push_back(cell);
        }
        ASSERT_EQ(names.size(), values.size());
        const auto column = [&](const std::string & name) {
            const auto it = std::find(names.begin(), names.end(), name);
            EXPECT_NE(it, names.end()) << name;
            return it == names.end() ? 0.0 : std::stod(values[size_t(it - names.begin())]);
        };
        const double tol = precision_tol<double>(1e-9, 1e-5);
        EXPECT_NEAR(column("ENTROPY"), double(e.entropy), tol * std::abs(double(e.entropy)));
        EXPECT_NEAR(column("ENTROPY_PRODUCTION"), double(e.production), tol * std::abs(double(e.production)));
        EXPECT_NEAR(column("KE_RATE_CONVECTIVE"), double(k.convective), tol * std::abs(double(k.convective)));
        EXPECT_GT(double(e.production), 0.0);
    }
    std::filesystem::remove(file);
}
