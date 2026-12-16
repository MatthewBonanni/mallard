/**
 * @file particles_dense_test.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Tests of the drag and heat transfer of dense suspensions ([particles]
 *        drag = "tenneti", "gidaspow" or "khalloufi_capecelatro", nusselt =
 *        "gunn"): the published correlations at sampled volume fractions,
 *        Reynolds and Mach numbers, their isolated-sphere limits, and runs
 *        that read the deposited volume fraction, bitwise independent of the
 *        rank count and step graphs.
 * @version 0.1
 * @date 2026-12-16
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include <gtest/gtest.h>

#include <cmath>
#include <numbers>
#include <sstream>
#include <string>
#include <vector>

#include "check.h"
#include "comm.h"
#include "diagnostic_code.h"
#include "mpi_compare.h"
#include "particle_forces.h"
#include "particles.h"
#include "solver.h"
#include "test_fixtures.h"

namespace {

constexpr double GAMMA = 1.4;

double schiller_naumann(double Re) { return static_cast<double>(particles::drag_factor(particles::Drag::SCHILLER_NAUMANN, static_cast<rtype>(Re))); }

double tenneti(double Re, double phi) {
    return static_cast<double>(particles::tenneti_drag_factor(static_cast<rtype>(Re), static_cast<rtype>(phi)));
}

double gidaspow(double Re, double phi) {
    return static_cast<double>(particles::gidaspow_drag_factor(static_cast<rtype>(Re), static_cast<rtype>(phi)));
}

double gunn(double Re, double Pr, double phi) {
    return static_cast<double>(particles::gunn_nusselt(static_cast<rtype>(Re), static_cast<rtype>(Pr), static_cast<rtype>(phi)));
}

/** @brief A sphere of diameter 1 and density rho_p in gas of constant viscosity mu (rho = p = 1 at T = 1). */
particles::Solid sphere(particles::Drag drag, double mu, double rho_p) {
    particles::Solid solid;
    solid.gas = Euler::from_reference(static_cast<rtype>(GAMMA), 1.0_r, 1.0_r, 1.0_r);
    solid.gas.viscosity_model = ViscosityModel::CONSTANT;
    solid.gas.mu_ref = static_cast<rtype>(mu);
    solid.diameter = 1.0_r;
    solid.density = static_cast<rtype>(rho_p);
    solid.drag = drag;
    return solid;
}

/** @brief f = C_D Re / 24 of a particle at rest at volume fraction phi in gas of density 1 and pressure p at speed u. */
double drag_of(particles::Solid solid, double phi, double u, double p) {
    solid.solid_fraction = static_cast<rtype>(phi);
    rtype W[N_CONSERVATIVE] = {}, G[N_CONSERVATIVE * N_DIM] = {}, x[N_DIM] = {}, v[N_DIM] = {};
    W[0] = 1.0_r;
    W[1] = static_cast<rtype>(u);
    W[N_DIM + 1] = static_cast<rtype>(p);
    const particles::Solid::Response r = solid.response(W, G, x, v, static_cast<rtype>(p));
    return static_cast<double>(solid.density) / (18.0 * static_cast<double>(solid.gas.mu_ref) * static_cast<double>(r.tau));
}

/** @brief C_D Re / 24 over the superficial slip's Stokes drag of Khalloufi & Capecelatro (2023), Eqs. 3.2-3.4, continuum. */
double khalloufi_capecelatro(double Re, double M, double phi) {
    const double delta0 = 9.4, C0 = 24.0 / (delta0 * delta0), n = 0.74;
    const double M_eff = M * (1.0 + 0.33 * (1.0 - std::exp(-34.0 * phi)));
    const double theta = std::pow(1.0 + 0.5 * (GAMMA - 1.0) * M_eff * M_eff, GAMMA / (GAMMA - 1.0));
    const double Re_hat = Re * std::pow(theta, (GAMMA + 1.0) / (2.0 * GAMMA) - n * (GAMMA - 1.0) / GAMMA);
    const double root = 1.0 + delta0 / std::sqrt(Re_hat);
    return (1.0 + 2.0 * phi) / ((1.0 - phi) * (1.0 - phi)) * C0 * theta * root * root * Re / 24.0;
}

} // namespace

TEST(DenseDragTest, EachLawIsItsIsolatedSphereLawAtZeroVolumeFraction) {
    for (const double Re : {1e-3, 0.5, 20.0, 300.0, 2000.0}) {
        EXPECT_EQ(tenneti(Re, 0.0), schiller_naumann(Re)) << Re;
        EXPECT_EQ(gidaspow(Re, 0.0), schiller_naumann(Re)) << Re;
        // Gunn's single sphere: 2 + 1.4 Re^0.2 Pr^1/3 + 0.13 Re^0.7 Pr^1/3
        const double Pr3 = std::cbrt(0.72);
        EXPECT_NEAR(gunn(Re, 0.72, 0.0), 2.0 + 1.4 * std::pow(Re, 0.2) * Pr3 + 0.13 * std::pow(Re, 0.7) * Pr3,
                    roundoff(1e-13) * gunn(Re, 0.72, 0.0))
            << Re;
    }
    // Conduction alone at rest, as Ranz-Marshall's
    EXPECT_EQ(gunn(0.0, 0.72, 0.0), 2.0);
    // Khalloufi-Capecelatro is Singh et al.'s, here across the subsonic, transonic and supersonic slip
    const double mu = 0.01;
    for (const double u : {0.05, 0.3, 1.1, 2.0}) {
        EXPECT_EQ(drag_of(sphere(particles::Drag::KHALLOUFI_CAPECELATRO, mu, 1000.0), 0.0, u, 1.0),
                  drag_of(sphere(particles::Drag::SINGH, mu, 1000.0), 0.0, u, 1.0))
            << u;
    }
}

TEST(DenseDragTest, TennetiMatchesItsPublishedCorrelation) {
    // Tenneti, Garg & Subramaniam (2011), Eq. 43: F = F_isol(Re_m) / (1 - phi)^3 + F_phi + F_phi,Re over
    // 3 pi mu d (1 - phi) |W|, with the mean pressure gradient's force; the drag is (1 - phi) of it, so
    // f = (1 - phi)^2 F. F(0.2, Re_m = 40) = 8.9079, F(0.4, Re_m = 120) = 44.869, F(0.1, Re_m = 0.9) = 2.70055
    EXPECT_NEAR(tenneti(50.0, 0.2), 0.64 * 8.907899374605687, roundoff(1e-13) * 6.0);
    EXPECT_NEAR(tenneti(200.0, 0.4), 0.36 * 44.86902756198103, roundoff(1e-13) * 20.0);
    EXPECT_NEAR(tenneti(1.0, 0.1), 0.81 * 2.7005506510519233, roundoff(1e-13) * 3.0);
    // The neighbors raise the drag severalfold at 20% (the issue's 3 to 5 times at moderate Re)
    EXPECT_GT(tenneti(50.0, 0.2) / schiller_naumann(50.0), 1.4);
}

TEST(DenseDragTest, GidaspowIsErgunInDenseBedsAndWenYuAbove) {
    const double mu = 1.8e-5, rho = 1.2, d = 1e-3;
    // Ergun (1952) in a fixed bed, gas fraction 0.6: the mean pressure gradient that the drag of the
    // n = phi / V_p spheres balances over the gas's (1 - phi): -dp/dx = n 3 pi mu d f W / (1 - phi) =
    // 150 mu phi^2 U / ((1 - phi)^3 d^2) + 1.75 rho phi U^2 / ((1 - phi)^3 d), U = (1 - phi) W superficial
    const double phi = 0.4, W = 0.05, U = (1.0 - phi) * W, Re = rho * W * d / mu;
    const double n = phi / (std::numbers::pi / 6.0 * d * d * d);
    const double drag = n * 3.0 * std::numbers::pi * mu * d * gidaspow(Re, phi) * W / (1.0 - phi);
    const double ergun = 150.0 * mu * phi * phi * U / std::pow(1.0 - phi, 3.0) / (d * d) +
                         1.75 * rho * phi * U * U / std::pow(1.0 - phi, 3.0) / d;
    EXPECT_NEAR(drag / ergun, 1.0, roundoff(1e-13));
    // Wen & Yu (1966) at gas fraction 0.9: beta = 3/4 C_D phi (1 - phi) rho W / d (1 - phi)^-2.65,
    // C_D = 24 / Re_m (1 + 0.15 Re_m^0.687), Re_m = (1 - phi) Re
    EXPECT_NEAR(gidaspow(50.0, 0.1), 4.032929567370702, roundoff(1e-13) * 4.0);
    // The switch at the gas fraction 0.8 (Gidaspow's, discontinuous)
    EXPECT_NE(gidaspow(50.0, 0.2 - 1e-6), gidaspow(50.0, 0.2 + 1e-6));
}

TEST(DenseDragTest, KhalloufiCapecelatroMatchesItsPublishedCorrelationAndData) {
    // The continuum formulation of Khalloufi & Capecelatro (2023, Eqs. 3.2-3.4), which normalizes the drag by
    // the Stokes drag at the superficial slip; Re = 500 is their Re_m = 300 at phi = 0.4, where their
    // particle-resolved simulations give <F_d> / F_St of about 60 (their Fig. 5) and the correlation 57.7.
    // Mallard adds Singh et al.'s rarefaction: a few parts in 1e4 at Kn = 1e-4 to 3e-4
    const double mu = 1e-4, c = std::sqrt(GAMMA);
    const particles::Solid kc = sphere(particles::Drag::KHALLOUFI_CAPECELATRO, mu, 1000.0);
    // Subsonic M* (their Eq. 3.3's middle branch), at Kn of about 1e-4
    for (const auto & [phi, M] : std::vector<std::pair<double, double>>{{0.4, 0.1}, {0.2, 0.6}, {0.05, 0.6}, {0.1, 0.3}}) {
        const double u = M * c, Re = u / mu;
        const double superficial = drag_of(kc, phi, u, 1.0) / (1.0 - phi);
        EXPECT_NEAR(superficial / khalloufi_capecelatro(Re, M, phi), 1.0, 1e-3) << phi << " " << M;
    }
    const double u = 0.1 * c;
    const double at_300 = drag_of(sphere(particles::Drag::KHALLOUFI_CAPECELATRO, u / 500.0, 1000.0), 0.4, u, 1.0) / 0.6;
    EXPECT_NEAR(at_300 / 60.0, 1.0, 0.05);
}

TEST(DenseHeatTransferTest, GunnMatchesItsPublishedCorrelation) {
    // Gunn (1978): Nu = (7 - 10 e + 5 e^2)(1 + 0.7 Re_m^0.2 Pr^1/3) + (1.33 - 2.4 e + 1.2 e^2) Re_m^0.7 Pr^1/3,
    // e = 1 - phi and Re_m = e Re on the superficial slip
    EXPECT_NEAR(gunn(100.0, 0.7, 0.4), 11.769455949364994, roundoff(1e-13) * 12.0);
    EXPECT_NEAR(gunn(100.0, 0.7, 0.0), 8.021847839042804, roundoff(1e-13) * 8.0);
    // Packed beds conduct more at rest: Nu(Re = 0) = 7 - 10 e + 5 e^2 > 2
    EXPECT_NEAR(gunn(0.0, 0.7, 0.4), 7.0 - 6.0 + 1.8, roundoff(1e-13) * 3.0);
}

TEST(DenseDragTest, AnOverFullCellReadsRandomClosePacking) {
    particles::Solid solid;
    solid.set_gas_fraction(-0.5_r);
    EXPECT_EQ(solid.solid_fraction, particles::MAX_SOLID_FRACTION);
    solid.set_gas_fraction(1.0_r + 1e-6_r);
    EXPECT_EQ(solid.solid_fraction, 0.0_r);
    solid.set_gas_fraction(0.75_r);
    EXPECT_NEAR(static_cast<double>(solid.solid_fraction), 0.25, roundoff(1e-15));
}

namespace {

constexpr double U_GAS = 0.2, MU = 1e-4, D = 0.01, RHO_P = 1000.0, CP = 800.0, PHI = 0.2, STEP_DT = 0.01;

std::string numbers(double x, double y, double z) {
    std::ostringstream s;
    s.precision(17);
    s << "[" << x << ", " << y;
    if (N_DIM == 3) s << ", " << z;
    s << "]";
    return s.str();
}

/**
 * @brief Particles at rest, heated, at gas temperature 1 / 2, four to each cell of a periodic box of uniform gas
 *        moving at U_GAS (one way: it stays so), at volume fraction PHI, for n_steps forward Euler steps.
 */
std::string suspension(const std::string & keys, uint32_t n_steps, const std::string & integrator = "FE") {
    const uint32_t n = 8, nz = N_DIM == 3 ? 4 : 1;
    const double volume = N_DIM == 3 ? 0.5 : 1.0, n_particles = 4.0 * n * n * nz * (N_DIM == 3 ? 2.0 : 1.0);
    const double weight = PHI * volume / (n_particles * std::numbers::pi / 6.0 * D * D * D);
    std::ostringstream s;
    s.precision(17);
    s << "[run]\nn_steps = " << n_steps << "\ndt = " << STEP_DT << "\n[mesh]\ntype = \"cartesian\"\nNx = " << n
      << "\nNy = " << n << "\nLx = 1.0\nLy = 1.0\n";
    if (N_DIM == 3) s << "Nz = " << nz << "\nLz = 0.5\n";
    s << periodic_sides(N_DIM == 3 ? "xyz" : "xy") << "[initialize]\ntype = \"analytical\"\nrho = \"1.0\"\nu = "
      << numbers(U_GAS, 0.0, 0.0) << "\np = \"1.0\"\n[numerics]\nriemann_solver = \"HLLC\"\ntime_integrator = \""
      << integrator << "\"\n[physics]\ntype = \"navier_stokes\"\nmu = " << MU << "\ngamma = " << GAMMA
      << "\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\n[output]\ncheck_interval = 1000000\n"
      << "[particles]\ntype = \"solid\"\ndensity = " << RHO_P << "\ndiameter = " << D << "\nweight = " << weight
      << "\nspecific_heat = " << CP << "\ntemperature = 0.5\nvelocity = " << numbers(0.0, 0.0, 0.0) << "\n" << keys
      << "[particles.lattice]\nlo = " << numbers(1.0 / 32.0, 1.0 / 32.0, 1.0 / 32.0) << "\nhi = "
      << numbers(31.0 / 32.0, 31.0 / 32.0, 15.0 / 32.0) << "\nn = " << (N_DIM == 3 ? "[16, 16, 8]" : "[16, 16]")
      << "\n";
    return s.str();
}

} // namespace

TEST(DenseSuspensionTest, ParticlesReadTheDepositedVolumeFraction) {
    // A forward Euler step from rest: v = dt U / tau and T_p = T_p0 + dt (T - T_p0) / tau_T, with tau and tau_T
    // of the law at the deposited volume fraction, exactly PHI in every cell (four particles each)
    for (const auto & [drag, law] : std::vector<std::pair<std::string, particles::Drag>>{
             {"tenneti", particles::Drag::TENNETI},
             {"gidaspow", particles::Drag::GIDASPOW},
             {"khalloufi_capecelatro", particles::Drag::KHALLOUFI_CAPECELATRO}}) {
        Solver solver;
        solver.set_distributed(false);
        solver.init(parse_toml(suspension("drag = \"" + drag + "\"\nnusselt = \"gunn\"\n", 1)));
        solver.run();
        solver.copy_device_to_host();
        const auto alpha = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), solver.get_particles()->gas_fraction());
        for (uint32_t c = 0; c < solver.get_mesh()->n_owned(); c++) {
            ASSERT_NEAR(1.0 - static_cast<double>(alpha(c, 0)), PHI, roundoff(1e-12)) << c;
        }
        particles::Solid solid = sphere(law, MU, RHO_P);
        solid.diameter = static_cast<rtype>(D);
        solid.specific_heat = static_cast<rtype>(CP);
        solid.nusselt = particles::Nusselt::GUNN;
        solid.set_gas_fraction(alpha(0, 0));
        rtype W[N_CONSERVATIVE] = {}, G[N_CONSERVATIVE * N_DIM] = {}, x[N_DIM] = {}, v[N_DIM] = {};
        W[0] = 1.0_r;
        W[1] = static_cast<rtype>(U_GAS);
        W[N_DIM + 1] = 1.0_r;
        const particles::Solid::Response r = solid.response(W, G, x, v, 0.5_r);
        const double v_expected = STEP_DT * U_GAS / static_cast<double>(r.tau);
        const double T_expected = 0.5 + STEP_DT * 0.5 / static_cast<double>(r.tau_T);
        const std::vector<particles::Record> records = solver.get_particles()->gather();
        ASSERT_FALSE(records.empty());
        for (const particles::Record & p : records) {
            EXPECT_NEAR(p.v[0], v_expected, roundoff(1e-12) * v_expected) << drag;
            EXPECT_NEAR(p.T, T_expected, roundoff(1e-12)) << drag;
        }
        // Against the isolated sphere, the neighbors' drag and heat transfer
        particles::Solid isolated = solid;
        isolated.drag = law == particles::Drag::KHALLOUFI_CAPECELATRO ? particles::Drag::SINGH : particles::Drag::SCHILLER_NAUMANN;
        isolated.nusselt = particles::Nusselt::RANZ_MARSHALL;
        const particles::Solid::Response single = isolated.response(W, G, x, v, 0.5_r);
        EXPECT_GT(single.tau / r.tau, 1.4_r) << drag;
        EXPECT_GT(single.tau_T / r.tau_T, 1.1_r) << drag;
    }
}

TEST(DenseSuspensionTest, DenseRunsAreBitwiseIndependentOfRanksAndStepGraphs) {
    // The gas fraction's halo comes from its owners, and the deposits are exact sums
    const std::string input = suspension("drag = \"tenneti\"\nnusselt = \"gunn\"\ncoupling = \"two-way\"\n"
                                         "deposition_width = 0.2\n",
                                         6, "SSPRK3");
    Solver serial;
    serial.set_distributed(false);
    serial.init(parse_toml(input));
    serial.run();
    const std::vector<particles::Record> expected = serial.get_particles()->gather();
    auto check = [&](const Solver & s) {
        const std::vector<particles::Record> records = s.get_particles()->gather();
        ASSERT_EQ(records.size(), expected.size());
        for (size_t k = 0; k < records.size(); k++) {
            EXPECT_EQ(records[k].x, expected[k].x) << "particle " << k;
            EXPECT_EQ(records[k].v, expected[k].v) << "particle " << k;
            EXPECT_EQ(records[k].T, expected[k].T) << "particle " << k;
        }
    };
    if (comm::size() == 1) {
        expect_matches_serial_with_and_without_step_graphs(input, check);
    } else {
        expect_matches_serial(input, check);
    }
}

TEST(DenseSuspensionTest, InputErrors) {
    const auto error = [](const std::string & input) {
        Solver solver;
        solver.set_distributed(false);
        try {
            solver.init(parse_toml(input));
            return std::string("no error");
        } catch (const InputError & e) {
            return std::string(e.what());
        }
    };
    std::string unheated = suspension("nusselt = \"gunn\"\n", 1);
    unheated.erase(unheated.find("specific_heat"), unheated.find("velocity") - unheated.find("specific_heat"));
    EXPECT_NE(error(unheated).find("particles.nusselt"), std::string::npos) << error(unheated);
    EXPECT_NE(error(suspension("nusselt = \"whitaker\"\n", 1)).find("particles.nusselt"), std::string::npos);
}

TEST(DenseSuspensionTest, CheckPointsDenseSuspensionsToTheLawsAmongNeighbors) {
    const auto warning = [](const std::string & input) {
        Solver solver;
        const CheckReport r = solver.check(parse_toml(input), {});
        for (const auto & diagnostic : r.diagnostics) {
            if (diagnostic.code == diagnostic_code::PARTICLE_VOLUME_FRACTION) return diagnostic.message;
        }
        return std::string();
    };
    const std::string isolated = warning(suspension("", 1));
    EXPECT_NE(isolated.find("drag = \"tenneti\""), std::string::npos) << isolated;
    const std::string dense = warning(suspension("drag = \"tenneti\"\n", 1));
    EXPECT_FALSE(dense.empty());
    EXPECT_EQ(dense.find("tenneti"), std::string::npos) << dense;
}
