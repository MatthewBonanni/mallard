/**
 * @file particles_evaporation_test.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Tests of evaporating droplets: the liquid's saturation curve, the d^2
 *        law's rate and an isolated droplet's wet-bulb temperature against the
 *        film properties computed here from the mechanism, boiling, closed-box
 *        conservation of mass, species, momentum and energy, removal at the
 *        minimum diameter, input errors, and bitwise independence of the rank
 *        count, step graphs and restarts.
 * @version 0.1
 * @date 2026-11-21
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <numbers>
#include <span>
#include <sstream>
#include <string>
#include <vector>

#include "check.h"
#include "comm.h"
#include "data_paths.h"
#include "mechanism.h"
#include "mpi_compare.h"
#include "particles.h"
#include "scratch.h"
#include "solver.h"
#include "test_fixtures.h"
#include "thermo.h"
#include "transport.h"

namespace {

constexpr double PI = std::numbers::pi;
const std::string MECHANISM = source_dir() + "/mechanisms/h2o2.yaml";

// Water, and air at 1000 K and one atmosphere
constexpr double RHO_L = 958.0, CP_L = 4216.0, L_B = 2.257e6, T_B = 373.15, P_B = 101325.0, T_C = 647.1,
                 P_C = 22.064e6;
constexpr double P_GAS = 101325.0, T_GAS = 1000.0;

std::string vector3(double x, double y, double z) {
    std::ostringstream s;
    s.precision(17);
    s << "[" << x << ", " << y;
    if (N_DIM == 3) s << ", " << z;
    s << "]";
    return s.str();
}

std::string liquid_table(const std::string & extra = "") {
    return "[particles.liquid]\nspecies = \"H2O\"\ndensity = 958.0\nspecific_heat = 4216.0\nlatent_heat = 2257000.0\n"
           "boiling_temperature = 373.15\ncritical_temperature = 647.1\ncritical_pressure = 22064000.0\n" + extra;
}

/**
 * @brief A periodic box of side length, n cells per side (n / 2 along z, half as long), of air at 1000 K and one
 *        atmosphere (or temperature T) with velocity u, and droplets of the given [particles] keys (the liquid table after them).
 */
std::string box(double length, uint32_t n, const std::string & u, const std::string & run, const std::string & particles,
                const std::string & liquid_extra = "", const std::string & T = "1000") {
    std::ostringstream s;
    s.precision(17);
    s << "[run]\n" << run << "[mesh]\ntype = \"cartesian\"\nNx = " << n << "\nNy = " << n << "\nLx = " << length
      << "\nLy = " << length << "\n";
    if (N_DIM == 3) s << "Nz = " << n / 2 << "\nLz = " << 0.5 * length << "\n";
    s << periodic_sides(N_DIM == 3 ? "xyz" : "xy") << "[initialize]\ntype = \"analytical\"\np = \"" << P_GAS
      << "\"\nT = \"" << T << "\"\nu = " << u << "\nX = { O2 = 0.21, N2 = 0.79 }\n"
      << "[numerics]\nriemann_solver = \"HLLC\"\ntime_integrator = \"SSPRK3\"\n"
      << "[numerics.face_reconstruction]\ntype = \"MUSCL\"\n"
      << "[physics]\ntype = \"navier_stokes\"\ngas = \"mixture\"\nmechanism = \"" << MECHANISM
      << "\"\ntransport = \"mixture_averaged\"\n[output]\ncheck_interval = 1000000\n"
      << "[particles]\ntype = \"droplet\"\n" << particles << liquid_table(liquid_extra);
    return s.str();
}

std::string zero_velocity() { return "[\"0.0\", \"0.0\"" + std::string(N_DIM == 3 ? ", \"0.0\"]" : "]"); }

std::string run(uint32_t n_steps, double dt) {
    std::ostringstream s;
    s.precision(17);
    s << "n_steps = " << n_steps << "\ndt = " << dt << "\n";
    return s.str();
}

/** @brief The air of box() and water, on the host: the film properties as the 1/3 rule gives them. */
struct Air {
    chemistry::Mechanism mech = chemistry::read_mechanism(MECHANISM);
    chemistry::ThermoTable<Kokkos::HostSpace> thermo = chemistry::make_thermo_table<Kokkos::HostSpace>(mech);
    chemistry::TransportTable<Kokkos::HostSpace> transport =
        chemistry::make_transport_table<Kokkos::HostSpace>(mech, chemistry::TransportModel::MIXTURE_AVERAGED);
    uint32_t k_v = 0;
    std::vector<double> Y;  // of the air

    Air() {
        const auto names = mech.species_names();
        k_v = static_cast<uint32_t>(std::find(names.begin(), names.end(), "H2O") - names.begin());
        Y.assign(names.size(), 0.0);
        const auto at = [&](const char * name) { return std::find(names.begin(), names.end(), name) - names.begin(); };
        const double W_O2 = mech.species[static_cast<size_t>(at("O2"))].molecular_weight;
        const double W_N2 = mech.species[static_cast<size_t>(at("N2"))].molecular_weight;
        const double W = 0.21 * W_O2 + 0.79 * W_N2;
        Y[static_cast<size_t>(at("O2"))] = 0.21 * W_O2 / W;
        Y[static_cast<size_t>(at("N2"))] = 0.79 * W_N2 / W;
    }

    double h_vapor(double T) const {
        return chemistry::GAS_CONSTANT * T * thermo.inv_W(k_v) * thermo.h_RT(k_v, decltype(thermo)::powers(T));
    }
    double cp_vapor(double T) const {
        return chemistry::GAS_CONSTANT * thermo.inv_W(k_v) * thermo.cp_R(k_v, decltype(thermo)::powers(T));
    }
    /** @brief Kirchhoff's latent heat of the water of box(). */
    double latent(double T) const { return h_vapor(T) - (h_vapor(T_B) - L_B) - CP_L * (T - T_B); }

    /** @brief The film at a surface at Ts in the air of box(). */
    struct Film {
        double rho, D, k, cp, B_M;
    };
    Film film(double Ts) const {
        const double R_v = chemistry::GAS_CONSTANT * thermo.inv_W(k_v);
        const double X_s = P_B * std::exp(L_B / R_v * (1.0 / T_B - 1.0 / Ts)) / P_GAS;
        double n_air = 0.0;
        for (uint32_t k = 0; k < Y.size(); k++) n_air += Y[k] * thermo.inv_W(k);
        const double W_v = 1.0 / thermo.inv_W(k_v), W_air = 1.0 / n_air;
        const double Y_s = X_s * W_v / (X_s * W_v + (1.0 - X_s) * W_air);
        std::vector<double> Y_f(Y.size());
        const double Yv_f = 2.0 / 3.0 * Y_s;
        for (uint32_t k = 0; k < Y.size(); k++) Y_f[k] = k == k_v ? Yv_f : Y[k] * (1.0 - Yv_f);
        const chemistry::MassFractions y{Y_f.data()};
        const double T_f = Ts + (T_GAS - Ts) / 3.0;
        Film f;
        f.rho = P_GAS / (thermo.gas_constant(y) * T_f);
        f.cp = thermo.cp_mass(T_f, y);
        std::vector<double> D(Y.size());
        double mu;
        transport.properties(T_f, P_GAS, f.rho, f.cp, y, mu, f.k, D.data());
        f.D = D[k_v];
        f.B_M = Y_s / (1.0 - Y_s);
        return f;
    }
};

/** @brief The root of f in [a, b] by bisection, f(a) and f(b) of opposite signs. */
double bisect(const std::function<double(double)> & f, double a, double b) {
    const double fa = f(a);
    for (int i = 0; i < 200; i++) {
        const double m = 0.5 * (a + b);
        if ((f(m) > 0.0) == (fa > 0.0)) {
            a = m;
        } else {
            b = m;
        }
    }
    return 0.5 * (a + b);
}

std::string number(double x) {
    std::ostringstream s;
    s.precision(17);
    s << x;
    return s.str();
}

/** @brief One droplet at rest at the center of box(1, 8): the d^2 law keeps a gas at rest at rest. */
std::string quiescent(double d0, double T0, const std::string & model, const std::string & run_keys,
                      const std::string & extra = "") {
    return box(1.0, 8, zero_velocity(), run_keys,
               "diameter = " + number(d0) + "\ntemperature = " + number(T0) + "\nevaporation = \"" + model +
                   "\"\nvelocity = " + vector3(0.0, 0.0, 0.0) + "\npoints = [" + vector3(0.43, 0.56, 0.21) + "]\n" +
                   extra);
}

} // namespace

TEST(DropletTest, SaturationCurvesPassThroughTheBoilingPointAndInvert) {
    particles::Liquid l;
    l.boiling_temperature = T_B;
    l.boiling_pressure = P_B;
    l.latent_heat = L_B;
    l.R_vapor = 8314.46 / 18.015;
    l.critical_temperature = T_C;
    l.critical_pressure = P_C;
    EXPECT_NEAR(l.saturation_pressure(T_B), P_B, 1e-9 * P_B);
    // Clausius-Clapeyron: d ln p / d(1/T) = -L / R_v
    const double slope = (std::log(l.saturation_pressure(350.0)) - std::log(l.saturation_pressure(300.0))) /
                         (1.0 / 350.0 - 1.0 / 300.0);
    EXPECT_NEAR(slope, -L_B / l.R_vapor, 1e-9 * L_B / l.R_vapor);
    for (const double p : {5e3, 1e5, 2e6}) EXPECT_NEAR(l.saturation_pressure(l.boiling_temperature_at(p)), p, 1e-9 * p);
    // Antoine's water (Pa, K): 101.3 kPa at 373.1 K
    l.antoine = true;
    l.A = 10.19621;
    l.B = 1730.63;
    l.C = -39.724;
    EXPECT_NEAR(l.saturation_pressure(373.15), 101325.0, 0.01 * 101325.0);
    for (const double p : {5e3, 1e5, 2e6}) EXPECT_NEAR(l.saturation_pressure(l.boiling_temperature_at(p)), p, 1e-9 * p);
    // Above the critical pressure the saturation curve has ended
    EXPECT_EQ(l.boiling_temperature_at(10.0 * P_C), T_C);
    l.antoine = false;
    EXPECT_EQ(l.boiling_temperature_at(10.0 * P_C), T_C);
}

TEST(DropletTest, FilmCorrectionOfAbramzonAndSirignano) {
    for (const double B : {-0.3, 1e-8, 0.05, 1.0, 7.0}) {
        EXPECT_NEAR(particles::film_correction(B), std::pow(1.0 + B, 0.7) * std::log(1.0 + B) / B, 1e-7) << B;
        EXPECT_NEAR(particles::log_ratio(B), std::log(1.0 + B) / B, 1e-7) << B;
    }
}

TEST(DropletTest, DiameterSquaredFallsLinearlyAtTheD2LawRate) {
    // At its wet-bulb temperature, where the heat from the gas, 2 pi d k (T - T_s), evaporates it,
    // 2 pi d rho D ln(1 + B_M) L, a droplet at rest keeps its temperature, and d^2 falls at
    // K = 8 rho D ln(1 + B_M) / rho_l, film properties by the 1/3 rule
    const Air air;
    const double T_wb = bisect([&](double T) {
        const Air::Film f = air.film(T);
        return f.k * (T_GAS - T) - f.rho * f.D * std::log1p(f.B_M) * air.latent(T);
    }, 280.0, T_B - 1.0);
    const Air::Film f = air.film(T_wb);
    const double K = 8.0 * f.rho * f.D * std::log1p(f.B_M) / RHO_L;
    const double d0 = 50e-6, t_life = d0 * d0 / K, dt = t_life / 400.0;
    const std::string quantities =
        "[[particles.quantities]]\nname = \"T75\"\nfirst_time = \"D_P^2 < " + number(0.75 * d0 * d0) + "\"\n"
        "[[particles.quantities]]\nname = \"T25\"\nfirst_time = \"D_P^2 < " + number(0.25 * d0 * d0) + "\"\n"
        "[[particles.quantities]]\nname = \"T_LO\"\nmin = \"T_P\"\n[[particles.quantities]]\nname = \"T_HI\"\nmax = \"T_P\"\n";
    Solver solver;
    solver.set_distributed(false);
    solver.init(parse_toml(quiescent(d0, T_wb, "d2_law", run(320, dt), quantities)));
    solver.run();
    const auto records = solver.get_particles()->gather();
    ASSERT_EQ(records.size(), 1u);
    const auto & q = records[0].q;
    const double tolerance = dt + roundoff(1e-3) * t_life;
    EXPECT_NEAR(q[0], 0.25 * t_life, tolerance);
    EXPECT_NEAR(q[1], 0.75 * t_life, tolerance);
    EXPECT_NEAR(q[2], T_wb, roundoff(1e-6) * T_wb);
    EXPECT_NEAR(q[3], T_wb, roundoff(1e-6) * T_wb);
    // At 0.8 t_life
    EXPECT_NEAR(records[0].d * records[0].d, 0.2 * d0 * d0, roundoff(1e-3) * d0 * d0);
}

TEST(DropletTest, DropletIsRemovedAtTheMinimumDiameterAfterItsLifetime) {
    const Air air;
    const Air::Film f = air.film(340.0);
    const double K = 8.0 * f.rho * f.D * std::log1p(f.B_M) / RHO_L;
    const double d0 = 20e-6, t_life = d0 * d0 / K;
    for (const auto & [fraction, alive] : {std::pair{0.6, true}, std::pair{1.6, false}}) {
        Solver solver;
        solver.set_distributed(false);
        solver.init(parse_toml(quiescent(d0, 340.0, "d2_law", run(200, fraction * t_life / 200.0))));
        solver.run();
        EXPECT_EQ(solver.get_particles()->count(), alive ? 1u : 0u) << fraction;
        EXPECT_EQ(solver.get_particles()->evaporated(), alive ? 0u : 1u) << fraction;
    }
}

TEST(DropletTest, SnapshotsHoldTheDropletsTemperatureDiameterAndMass) {
    const double d0 = 50e-6;
    Solver solver;
    solver.set_distributed(false);
    solver.init(parse_toml(quiescent(d0, 340.0, "d2_law", run(20, 1e-5))));
    solver.run();
    Particles & p = *solver.get_particles();
    const uint32_t k = p.add_snapshot({"T_P", "D_P", "M_P"}, nullptr, "write_data[0].particle_fields", 0);
    EXPECT_FALSE(p.snapshot_reads_gas(k));
    p.stage_snapshot(k);
    Kokkos::fence();
    const ParticleCloud cloud = p.snapshot(k);
    const auto records = p.gather();
    ASSERT_EQ(records.size(), 1u);
    ASSERT_EQ(cloud.values.size(), 3u);
    EXPECT_LT(records[0].d, d0);
    EXPECT_NEAR(cloud.values[0], records[0].T, roundoff(1e-12) * records[0].T);
    EXPECT_NEAR(cloud.values[1], records[0].d, roundoff(1e-12) * records[0].d);
    EXPECT_NEAR(cloud.values[2], records[0].m, roundoff(1e-12) * records[0].m);
}

TEST(DropletTest, IsolatedDropletHeatsToTheWetBulbTemperatureOfAbramzonAndSirignano) {
    // At rest (Sh* = Nu* = 2), the droplet stops heating where the heat into the liquid,
    // mdot (cp_v (T - T_s) / B_T - L), vanishes: B_T = cp_v (T - T_s) / L, B_T = (1 + B_M)^phi - 1,
    // phi = (cp_v / cp_f) / Le_f
    const Air air;
    const auto B_T = [&](double T) {
        const Air::Film f = air.film(T);
        const double T_f = T + (T_GAS - T) / 3.0;
        const double Le = f.k / (f.rho * f.cp * f.D);
        return std::pow(1.0 + f.B_M, air.cp_vapor(T_f) / f.cp / Le) - 1.0;
    };
    const double T_wb = bisect([&](double T) {
        const double T_f = T + (T_GAS - T) / 3.0;
        return air.cp_vapor(T_f) * (T_GAS - T) / air.latent(T) - B_T(T);
    }, 280.0, T_B - 1.0);
    Solver solver;
    solver.set_distributed(false);
    solver.init(parse_toml(quiescent(50e-6, 300.0, "abramzon_sirignano", run(200, 1e-4))));
    solver.run();
    const auto records = solver.get_particles()->gather();
    ASSERT_EQ(records.size(), 1u);
    EXPECT_NEAR(records[0].T, T_wb, roundoff(1e-6) * T_wb);
    EXPECT_LT(records[0].d, 0.9 * 50e-6);
}

TEST(DropletTest, SuperheatedDropletBoilsDownTowardTheBoilingTemperature) {
    // Above the boiling temperature the heat from the gas and the droplet's superheat evaporate it: it cools
    // toward the boiling temperature, also in gas far hotter, and loses mass; flash boiling cools it faster
    for (const char * model : {"abramzon_sirignano", "d2_law"}) {
        double T_end[2];
        for (const int flash : {0, 1}) {
            Solver solver;
            solver.set_distributed(false);
            solver.init(parse_toml(quiescent(100e-6, 450.0, model, run(100, 2e-4),
                                             std::string("flash_boiling = \"") + (flash ? "adachi" : "none") +
                                                 "\"\n[[particles.quantities]]\nname = \"T_HI\"\nmax = \"T_P\"\n")));
            solver.run();
            const auto records = solver.get_particles()->gather();
            ASSERT_EQ(records.size(), 1u);
            EXPECT_LE(records[0].q[0], 450.0) << model;
            EXPECT_LT(records[0].T, 440.0) << model;
            EXPECT_GT(records[0].T, T_B) << model;
            EXPECT_LT(records[0].d, 0.97 * 100e-6) << model;
            T_end[flash] = records[0].T;
        }
        EXPECT_LT(T_end[1] - T_B, 0.2 * (T_end[0] - T_B)) << model;
    }
}

TEST(DropletTest, FlashCoefficientIsAdachisCorrelationJoinedContinuously) {
    // Adachi et al. (1997): 0.76 dT^0.26, 0.027 dT^2.33 and 13.8 dT^0.39 kW/m^2/K below 5 K, to 25 K and above
    for (const double dT : {0.3, 2.0, 4.9}) EXPECT_NEAR(particles::flash_coefficient(dT), 760.0 * std::pow(dT, 0.26), 1e-9 * 760.0);
    for (const double dT : {5.1, 12.0, 24.0}) EXPECT_NEAR(particles::flash_coefficient(dT), 27.0 * std::pow(dT, 2.33), 1e-9 * 4e4);
    for (const double dT : {26.0, 80.0, 300.0}) EXPECT_NEAR(particles::flash_coefficient(dT), 13800.0 * std::pow(dT, 0.39), 1e-9 * 1e5);
    EXPECT_EQ(particles::flash_coefficient(0.0), 0.0);
    // Continuous, and increasing, across the joins
    for (double dT = 0.01; dT < 100.0; dT *= 1.001) {
        const double a = particles::flash_coefficient(dT), b = particles::flash_coefficient(dT * 1.0001);
        EXPECT_GT(b, a) << dT;
        EXPECT_LT(b - a, 1e-3 * a) << dT;
    }
}

TEST(DropletTest, SubcooledDropletsAreBitwiseUnchangedByFlashBoiling) {
    // Below the boiling temperature flash boiling is inert: heating to the wet bulb and evaporating, bit for bit
    for (const char * model : {"abramzon_sirignano", "d2_law"}) {
        std::vector<particles::Record> records[2];
        for (const int flash : {0, 1}) {
            Solver solver;
            solver.set_distributed(false);
            solver.init(parse_toml(quiescent(50e-6, 300.0, model, run(150, 1e-4),
                                             std::string("flash_boiling = \"") + (flash ? "adachi" : "none") + "\"\n")));
            solver.run();
            records[flash] = solver.get_particles()->gather();
        }
        ASSERT_EQ(records[0].size(), 1u);
        ASSERT_EQ(records[1].size(), 1u);
        EXPECT_LT(records[0][0].d, 0.95 * 50e-6) << model;
        EXPECT_EQ(records[1][0].T, records[0][0].T) << model;
        EXPECT_EQ(records[1][0].m, records[0][0].m) << model;
    }
}

namespace {

/** @brief The boiling temperature of the water of box() at pressure p, by Clausius-Clapeyron. */
double boiling_temperature(const Air & air, double p) {
    const double R_v = chemistry::GAS_CONSTANT * air.thermo.inv_W(air.k_v);
    return 1.0 / (1.0 / T_B - R_v / L_B * std::log(p / P_B));
}

/**
 * @brief quiescent() in a chamber of air at pressure p and temperature T: one droplet of diameter d0 at T0 at rest.
 */
std::string chamber(double p, double T, double d0, double T0, const std::string & run_keys, const std::string & extra) {
    std::string text = quiescent(d0, T0, "abramzon_sirignano", run_keys, extra);
    const std::string from = "p = \"" + number(P_GAS) + "\"\nT = \"" + number(T_GAS) + "\"";
    const size_t at = text.find(from);
    EXPECT_NE(at, std::string::npos);
    return text.replace(at, from.size(), "p = \"" + number(p) + "\"\nT = \"" + number(T) + "\"");
}

} // namespace

TEST(DropletTest, CheckReportsTheSuperheatAndWhetherDropletsFlashBoil) {
    const Air air;
    const double p = 5000.0, T_b = boiling_temperature(air, p);
    const auto superheat = [&](double T0, const std::string & extra) {
        Solver solver;
        solver.set_distributed(false);
        const CheckReport r = solver.check(parse_toml(chamber(p, T_b, 50e-6, T0, run(1, 1e-6), extra)), CheckOptions{});
        for (const CheckEstimate & e : r.resolution) {
            if (e.id == "droplet_superheat") return e;
        }
        ADD_FAILURE() << "no droplet_superheat";
        return CheckEstimate{};
    };
    const CheckEstimate hot = superheat(T_b + 25.0, "");
    EXPECT_NEAR(hot.value, 25.0, 1e-6);
    EXPECT_NE(hot.basis.find("flash boiling (Adachi"), std::string::npos) << hot.basis;
    const CheckEstimate off = superheat(T_b + 25.0, "flash_boiling = \"none\"\n");
    EXPECT_NE(off.basis.find("no flash boiling"), std::string::npos) << off.basis;
    const CheckEstimate cold = superheat(T_b - 5.0, "");
    EXPECT_EQ(cold.value, 0.0);
    EXPECT_NE(cold.basis.find("surface evaporation"), std::string::npos) << cold.basis;
}

TEST(DropletTest, FlashBoilingEvaporatesAtAdachisRateOverTheSurface) {
    // One short step of a droplet superheated by 30 K: flash boiling adds pi d^2 h(dT) dT / L(T_b) to the
    // evaporation rate of the boiling droplet
    const Air air;
    const double p = 5000.0, T_b = boiling_temperature(air, p), dT = 30.0, d0 = 50e-6, dt = 1e-9;
    double mass[2];
    for (const int flash : {0, 1}) {
        Solver solver;
        solver.set_distributed(false);
        solver.init(parse_toml(chamber(p, T_b, d0, T_b + dT, run(1, dt),
                                       std::string("flash_boiling = \"") + (flash ? "adachi" : "none") + "\"\n")));
        solver.run();
        const auto records = solver.get_particles()->gather();
        ASSERT_EQ(records.size(), 1u);
        mass[flash] = records[0].m;
    }
    const double expected = PI * d0 * d0 * particles::flash_coefficient(dT) * dT / air.latent(T_b);
    EXPECT_NEAR((mass[0] - mass[1]) / dt, expected, roundoff(1e-5) * expected);
}

TEST(DropletTest, FlashBoilingEvaporatesTheAdiabaticFlashFraction) {
    // In gas at the boiling temperature the gas gives no heat, and the heat that cools the superheated liquid
    // evaporates it: M c dT = L(T_b) dM, so M / M0 = exp(-c (T0 - T) / L(T_b)) at every temperature T, whatever the
    // rate. Flash boiling brings the droplet near the boiling temperature, flashing that fraction; without it,
    // the superheat relaxes at the far slower heating rate
    SKIP_IN_SINGLE_PRECISION("compares the mass with the energy balance to 1e-6");
    const Air air;
    const double p = 5000.0, T_b = boiling_temperature(air, p), dT = 40.0, d0 = 50e-6;
    const double M0 = RHO_L * PI / 6.0 * d0 * d0 * d0, L = air.latent(T_b);
    double superheat[2];
    for (const int flash : {0, 1}) {
        Solver solver;
        solver.set_distributed(false);
        solver.init(parse_toml(chamber(p, T_b, d0, T_b + dT, run(2000, 1e-5),
                                       std::string("flash_boiling = \"") + (flash ? "adachi" : "none") + "\"\n")));
        solver.run();
        const auto records = solver.get_particles()->gather();
        ASSERT_EQ(records.size(), 1u);
        const double T = records[0].T;
        superheat[flash] = T - T_b;
        EXPECT_NEAR(records[0].m / M0, std::exp(-CP_L * (T_b + dT - T) / L), 1e-6) << flash;
    }
    EXPECT_LT(superheat[1], 0.1 * dT);
    EXPECT_GT(superheat[0], 0.5 * dT);
}

namespace {

constexpr double WEIGHT = 2e5;

/**
 * @brief Droplets of diameter d0 thrown through a Taylor-Green flow of a periodic box of 10 cm, in a two-way
 *        coupled closed system of air between 600 and 1400 K, with the given extra [particles] keys, released at T0,
 *        on n cells per side.
 */
std::string thrown(double d0, uint32_t n_steps, const std::string & extra = "", double T0 = 320.0, uint32_t n = 8) {
    std::ostringstream keys;
    keys.precision(17);
    keys << "coupling = \"two-way\"\nweight = " << WEIGHT << "\ndiameter = " << d0
         << "\ntemperature = " << T0 << "\nvelocity = " << vector3(9.0, -4.0, 2.0) << "\n" << extra
         << "[particles.lattice]\nlo = " << vector3(0.007, 0.011, 0.013) << "\nhi = " << vector3(0.093, 0.087, 0.041)
         << "\nn = " << (N_DIM == 3 ? "[5, 4, 2]" : "[5, 4]") << "\n";
    return box(0.1, n,
               "[\"5 * sin(2 * pi * x / 0.1) * cos(2 * pi * y / 0.1)\", \"-5 * cos(2 * pi * x / 0.1) * sin(2 * pi * y / "
               "0.1)\"" + std::string(N_DIM == 3 ? ", \"0.0\"]" : "]"),
               run(n_steps, 5e-6), keys.str(), "", "1000 + 400 * sin(2 * pi * x / 0.1)");
}

/** @brief Mass, vapor mass, momentum and energy of gas and droplets, on all ranks (collective). */
std::array<double, N_DIM + 3> totals(Solver & solver) {
    solver.copy_device_to_host();
    const Mesh & mesh = *solver.get_mesh();
    const Air air;
    std::array<double, N_DIM + 3> t{};
    for (uint32_t c = 0; c < mesh.n_owned(); c++) {
        const double V = static_cast<double>(mesh.h_cell_measure(c));
        t[0] += V * static_cast<double>(solver.h_conservatives(c, 0));
        t[1] += V * static_cast<double>(solver.h_species(c, air.k_v));
        for (uint32_t i = 0; i <= N_DIM; i++) t[2 + i] += V * static_cast<double>(solver.h_conservatives(c, 1 + i));
    }
    if (solver.is_distributed()) comm::allreduce(std::span<double>(t), comm::Op::SUM);
    const double h_ref = air.h_vapor(T_B) - L_B;
    for (const auto & r : solver.get_particles()->gather()) {
        double v2 = 0.0;
        for (size_t d = 0; d < N_DIM; d++) {
            t[2 + d] += WEIGHT * r.m * r.v[d];
            v2 += r.v[d] * r.v[d];
        }
        t[0] += WEIGHT * r.m;
        t[1] += WEIGHT * r.m;
        t[N_DIM + 2] += WEIGHT * r.m * (h_ref + CP_L * (r.T - T_B) + 0.5 * v2);
    }
    return t;
}

} // namespace

TEST(DropletTest, ClosedBoxConservesMassVaporMomentumAndEnergyToRoundOff) {
    // Large droplets evaporate in part, most small ones entirely within the run (their remains go to the gas)
    SKIP_IN_SINGLE_PRECISION("compares totals at double-precision round-off");
    for (const double d0 : {40e-6, 6e-6}) {
        for (const char * width : {"0.0", "0.02"}) {
            const std::string input = thrown(d0, 200, std::string("deposition_width = ") + width + "\n");
            Solver start;
            start.init(parse_toml(input));
            const auto before = totals(start);
            Solver solver;
            solver.init(parse_toml(input));
            solver.run();
            const auto after = totals(solver);
            std::array<double, N_DIM + 3> scale;
            scale.fill(before[0]);
            for (size_t i = 0; i < N_DIM; i++) scale[2 + i] = 10.0 * before[0];
            scale[N_DIM + 2] = std::abs(before[N_DIM + 2]);
            for (size_t i = 0; i < before.size(); i++) {
                EXPECT_NEAR(after[i], before[i], 1e-13 * scale[i]) << "d0 " << d0 << ", width " << width << ", total " << i;
            }
            // The droplets did give the gas vapor, and small ones were removed
            const double vapor_before = before[1] - static_cast<double>(start.get_particles()->count()) * WEIGHT *
                                                        RHO_L * PI / 6.0 * d0 * d0 * d0;
            const double vapor_after = [&] {
                double carried = 0.0;
                for (const auto & r : solver.get_particles()->gather()) carried += WEIGHT * r.m;
                return after[1] - carried;
            }();
            EXPECT_GT(vapor_after - vapor_before, 0.01 * (before[1] - vapor_before)) << "d0 " << d0;
            if (d0 < 1e-5) {
                EXPECT_GT(solver.get_particles()->evaporated(), 0u);
                EXPECT_EQ(solver.get_particles()->count() + solver.get_particles()->evaporated(),
                          start.get_particles()->count());
            }
        }
    }
}

namespace {

/** @brief [[statistics.conditional]] of the droplets of thrown() on the gas temperature, sampled at its last step. */
std::string droplet_statistics(const std::string & dir, double t_start) {
    return "[statistics]\nt_start = " + number(t_start) + "\n"
           "[[statistics.conditional]]\non = \"T\"\nparticles = true\nbins = 4\nrange = [600.0, 1400.0]\n"
           "fields = [\"D_P\", \"T_P\", \"M_P\", \"U_X\"]\nfile = \"" + dir + "/number.csv\"\n"
           "[[statistics.conditional]]\non = \"T\"\nparticles = true\nweight = \"mass\"\nbins = 4\n"
           "range = [600.0, 1400.0]\nfields = [\"D_P\", \"MDOT_P\"]\nfile = \"" + dir + "/mass.csv\"\n";
}

bool same_bits(const ConditionalStatistics::Result & a, const ConditionalStatistics::Result & b) {
    const auto same = [](const std::vector<double> & x, const std::vector<double> & y) {
        if (x.size() != y.size()) return false;
        for (size_t i = 0; i < x.size(); i++) {
            if (!(x[i] == y[i] || (std::isnan(x[i]) && std::isnan(y[i])))) return false;
        }
        return true;
    };
    return a.total == b.total && a.samples == b.samples && same(a.weight, b.weight) && same(a.mean, b.mean) &&
           same(a.variance, b.variance) && same(a.density, b.density);
}

} // namespace

TEST(DropletTest, CoupledDropletsAreBitwiseIndependentOfRanksAndStepGraphs) {
    // Droplets in the hotter air evaporate within the run, some on each rank, the others not; their conditional
    // statistics are exact sums, the same bit for bit
    const std::string input = thrown(8e-6, 140, "deposition_width = 0.02\n") +
                              droplet_statistics((rank_scratch_dir() / "droplet_ranks").string(), 3e-4);
    Solver serial;
    serial.set_distributed(false);
    serial.init(parse_toml(input));
    serial.run();
    const std::vector<particles::Record> expected = serial.get_particles()->gather();
    const auto & conditional = serial.get_statistics().get_conditional();
    ASSERT_EQ(conditional.size(), 2u);
    ASSERT_GT(conditional[0].result().samples, 0u);
    const uint64_t evaporated = serial.get_particles()->evaporated();
    ASSERT_GT(evaporated, 0u);
    ASSERT_GT(expected.size(), 0u);
    auto check = [&](const Solver & s) {
        const std::vector<particles::Record> records = s.get_particles()->gather();
        ASSERT_EQ(records.size(), expected.size());
        for (size_t k = 0; k < records.size(); k++) {
            EXPECT_EQ(records[k].x, expected[k].x) << "droplet " << k;
            EXPECT_EQ(records[k].v, expected[k].v) << "droplet " << k;
            EXPECT_EQ(records[k].T, expected[k].T) << "droplet " << k;
            EXPECT_EQ(records[k].m, expected[k].m) << "droplet " << k;
        }
        EXPECT_EQ(s.get_particles()->evaporated(), evaporated);
        for (size_t e = 0; e < 2; e++) {
            EXPECT_TRUE(same_bits(s.get_statistics().get_conditional()[e].result(), conditional[e].result())) << e;
        }
    };
    if (comm::size() == 1) {
        expect_matches_serial_with_and_without_step_graphs(input, check);
    } else {
        expect_matches_serial(input, check);
    }
}

namespace {

/**
 * @brief A seed at p of thrown()'s flow and diameter d0, and injectors_keys after the liquid table (one-way coupled,
 *        with [particles] velocity unless at_gas).
 */
std::string seed_and_injectors(double d0, const std::array<double, 3> & p, bool at_gas, const std::string & injector_keys) {
    std::ostringstream keys;
    keys.precision(17);
    keys << "diameter = " << d0 << "\ntemperature = 320.0\nweight = 50.0\n";
    if (!at_gas) keys << "velocity = " << vector3(9.0, -4.0, 2.0) << "\n";
    keys << "points = [" << vector3(p[0], p[1], p[2]) << "]\n";
    return box(0.1, 8,
               "[\"5 * sin(2 * pi * x / 0.1) * cos(2 * pi * y / 0.1)\", \"-5 * cos(2 * pi * x / 0.1) * sin(2 * pi * y / "
               "0.1)\"" + std::string(N_DIM == 3 ? ", \"0.0\"]" : "]"),
               run(60, 5e-6), keys.str(), "", "1000 + 400 * sin(2 * pi * x / 0.1)") +
           injector_keys;
}

/**
 * @brief A two-way coupled point spray of droplets of diameter d0 at rate parcels per second into thrown()'s hot
 *        gas, from t = 0 on, with no seeds.
 */
std::string spray(double d0, double rate, uint32_t n_steps) {
    std::ostringstream keys;
    keys.precision(17);
    keys << "coupling = \"two-way\"\ndeposition_width = 0.02\nweight = " << WEIGHT << "\ndiameter = " << d0
         << "\ntemperature = 320.0\n";
    std::ostringstream injector;
    injector.precision(17);
    injector << "[[particles.injectors]]\nname = \"nozzle\"\npoint = " << vector3(0.031, 0.047, 0.023) << "\nrate = " << rate
             << "\nspeed = 12.0\ndirection = " << vector3(1.0, 0.3, 0.2) << "\ncone_angle = 25.0\n";
    return box(0.1, 8,
               "[\"5 * sin(2 * pi * x / 0.1) * cos(2 * pi * y / 0.1)\", \"-5 * cos(2 * pi * x / 0.1) * sin(2 * pi * y / "
               "0.1)\"" + std::string(N_DIM == 3 ? ", \"0.0\"]" : "]"),
               run(n_steps, 5e-6), keys.str(), "", "1000 + 400 * sin(2 * pi * x / 0.1)") +
           injector.str();
}

} // namespace

TEST(DropletTest, InjectedDropletsCarryTheLiquidStateOfASeedOfTheirDiameter) {
    // A droplet released by an injector where a seed of the same diameter starts is that seed, bit for bit, at its
    // velocity or the gas's, as both evaporate; another temperature is the injected droplet's own
    const double d0 = 30e-6, m0 = RHO_L * PI / 6.0 * d0 * d0 * d0;
    const std::array<double, 3> p = {0.031, 0.047, 0.023};
    for (const bool at_gas : {false, true}) {
        const std::string twin = "[[particles.injectors]]\nname = \"twin\"\npoint = " + vector3(p[0], p[1], p[2]) +
                                 "\ncount = 1\n" + (at_gas ? "" : "velocity = " + vector3(9.0, -4.0, 2.0) + "\n");
        const std::string cold = "[[particles.injectors]]\nname = \"cold\"\npoint = " + vector3(0.07, 0.05, 0.025) +
                                 "\ncount = 1\nvelocity = " + vector3(0.0, 0.0, 0.0) + "\ntemperature = 290.0\n";
        for (const uint32_t n_steps : {1u, 60u}) {
            std::string input = seed_and_injectors(d0, p, at_gas, twin + cold);
            input.replace(input.find("n_steps = 60"), 12, "n_steps = " + std::to_string(n_steps));
            Solver solver;
            solver.set_distributed(false);
            solver.init(parse_toml(input));
            solver.run();
            const std::vector<particles::Record> records = solver.get_particles()->gather();
            ASSERT_EQ(records.size(), 3u) << at_gas;
            EXPECT_EQ(records[1].x, records[0].x) << at_gas << n_steps;
            EXPECT_EQ(records[1].v, records[0].v) << at_gas << n_steps;
            EXPECT_EQ(records[1].T, records[0].T) << at_gas << n_steps;
            EXPECT_EQ(records[1].m, records[0].m) << at_gas << n_steps;
            EXPECT_EQ(records[1].d, records[0].d) << at_gas << n_steps;
            EXPECT_EQ(records[1].w, records[0].w) << at_gas << n_steps;
            if (n_steps == 1) {
                // Within a step of 5 us of their start (heating about 1 K in it): the seed's velocity or the gas's,
                // and each its temperature
                const double u = at_gas ? 5.0 * std::sin(2.0 * PI * p[0] / 0.1) * std::cos(2.0 * PI * p[1] / 0.1) : 9.0;
                EXPECT_NEAR(records[1].v[0], u, 0.3) << at_gas;
                EXPECT_NEAR(records[0].T, 320.0, 3.0);
                EXPECT_NEAR(records[2].T, 290.0, 3.0);
                EXPECT_NEAR(records[2].m, m0, 1e-3 * m0);
                EXPECT_EQ(records[2].w, 50.0);
            } else {
                EXPECT_LT(records[0].m, 0.999 * m0) << at_gas;
            }
        }
    }
}

TEST(DropletTest, PointSprayConservesGasAndLiquidMassBitwiseOnAnyRankCount) {
    // Droplets enter at the nozzle all run long and evaporate in the hot gas, the first entirely: the gas's mass and
    // vapor and the droplets' liquid grow by the liquid injected, to round-off, on any rank count bit for bit
    const double d0 = 8e-6, rate = 3e5;
    const uint32_t n_steps = 140;
    const std::string input = spray(d0, rate, n_steps);
    const double m0 = RHO_L * PI / 6.0 * d0 * d0 * d0;
    Solver serial;
    serial.set_distributed(false);
    serial.init(parse_toml(input));
    EXPECT_EQ(serial.get_particles()->count(), 0u);
    const auto before = totals(serial);
    serial.run();
    const auto after = totals(serial);
    const uint64_t evaporated = serial.get_particles()->evaporated();
    const uint64_t injected = serial.get_particles()->count() + evaporated;
    EXPECT_GT(evaporated, 0u);
    EXPECT_GT(serial.get_particles()->count(), 0u);
    EXPECT_NEAR(static_cast<double>(injected), rate * n_steps * 5e-6, 1.0);
    const double liquid = static_cast<double>(injected) * WEIGHT * m0;
    if constexpr (sizeof(rtype) == sizeof(double)) {
        EXPECT_NEAR(after[0] - before[0], liquid, 1e-13 * before[0]);
        EXPECT_NEAR(after[1] - before[1], liquid, 1e-13 * before[0]);
    }
    // The vapor the droplets gave the gas
    double carried = 0.0;
    const std::vector<particles::Record> expected = serial.get_particles()->gather();
    for (const auto & r : expected) carried += WEIGHT * r.m;
    EXPECT_GT(after[1] - carried - before[1], 0.1 * liquid);
    auto check = [&](const Solver & s) {
        const std::vector<particles::Record> records = s.get_particles()->gather();
        ASSERT_EQ(records.size(), expected.size());
        for (size_t k = 0; k < records.size(); k++) {
            EXPECT_EQ(records[k].id, expected[k].id) << "droplet " << k;
            EXPECT_EQ(records[k].x, expected[k].x) << "droplet " << k;
            EXPECT_EQ(records[k].v, expected[k].v) << "droplet " << k;
            EXPECT_EQ(records[k].T, expected[k].T) << "droplet " << k;
            EXPECT_EQ(records[k].m, expected[k].m) << "droplet " << k;
        }
        EXPECT_EQ(s.get_particles()->evaporated(), evaporated);
    };
    if (comm::size() == 1) {
        expect_matches_serial_with_and_without_step_graphs(input, check);
    } else {
        expect_matches_serial(input, check);
    }
}

TEST(DropletTest, FlashingDropletsAreBitwiseIndependentOfRanksAndStepGraphs) {
    // Released 80 K above the boiling temperature, the droplets flash-boil, the small ones away within the run
    const std::string input = thrown(12e-6, 120, "deposition_width = 0.02\n", 453.15);
    Solver serial;
    serial.set_distributed(false);
    serial.init(parse_toml(input));
    serial.run();
    const std::vector<particles::Record> expected = serial.get_particles()->gather();
    ASSERT_GT(expected.size(), 0u);
    auto check = [&](const Solver & s) {
        const std::vector<particles::Record> records = s.get_particles()->gather();
        ASSERT_EQ(records.size(), expected.size());
        for (size_t k = 0; k < records.size(); k++) {
            EXPECT_EQ(records[k].x, expected[k].x) << "droplet " << k;
            EXPECT_EQ(records[k].T, expected[k].T) << "droplet " << k;
            EXPECT_EQ(records[k].m, expected[k].m) << "droplet " << k;
        }
        EXPECT_EQ(s.get_particles()->evaporated(), serial.get_particles()->evaporated());
    };
    if (comm::size() == 1) {
        expect_matches_serial_with_and_without_step_graphs(input, check);
    } else {
        expect_matches_serial(input, check);
    }
}

TEST(DropletTest, RestartedDropletsContinueExactly) {
    // Each rank runs serially and writes its own files
    const std::string dir = (rank_scratch_dir() / "droplet_restart").string();
    const std::string writer = "[[write_data]]\nprefix = \"" + dir + "/restart\"\nformat = \"restart\"\ninterval = 70\n";
    const auto input = [&](uint32_t n_steps, const std::string & init, const std::string & extra) {
        std::string text = thrown(8e-6, n_steps, "deposition_width = 0.02\n") + droplet_statistics(dir, 1e-4) + extra;
        if (!init.empty()) {
            const size_t at = text.find("[initialize]");
            const size_t end = text.find("[numerics]");
            text.replace(at, end - at, "[initialize]\n" + init);
        }
        return text;
    };
    Solver straight;
    straight.set_distributed(false);
    straight.init(parse_toml(input(140, "", "")));
    straight.run();
    const std::vector<particles::Record> expected = straight.get_particles()->gather();
    Solver first;
    first.set_distributed(false);
    first.init(parse_toml(input(70, "", writer)));
    first.run();
    Solver second;
    second.set_distributed(false);
    second.init(parse_toml(input(140, "type = \"restart\"\nfile = \"" + dir + "/restart_000070.restart\"\n", "")));
    second.run();
    const std::vector<particles::Record> records = second.get_particles()->gather();
    ASSERT_EQ(records.size(), expected.size());
    for (size_t k = 0; k < records.size(); k++) {
        EXPECT_EQ(records[k].x, expected[k].x) << "droplet " << k;
        EXPECT_EQ(records[k].v, expected[k].v) << "droplet " << k;
        EXPECT_EQ(records[k].T, expected[k].T) << "droplet " << k;
        EXPECT_EQ(records[k].m, expected[k].m) << "droplet " << k;
    }
    EXPECT_EQ(second.get_particles()->evaporated(), straight.get_particles()->evaporated());
    EXPECT_GT(straight.get_particles()->evaporated(), first.get_particles()->evaporated());
    EXPECT_EQ(totals(second), totals(straight));
    for (size_t e = 0; e < 2; e++) {
        EXPECT_TRUE(same_bits(second.get_statistics().get_conditional()[e].result(),
                              straight.get_statistics().get_conditional()[e].result())) << e;
    }
}

namespace {

/** @brief thrown() with n cells per side, starting from [initialize] init in place of its own. */
std::string thrown_from(uint32_t n_steps, const std::string & init, const std::string & extra = "", uint32_t n = 8) {
    std::string text = thrown(8e-6, n_steps, "deposition_width = 0.02\n", 320.0, n) + extra;
    if (!init.empty()) {
        const size_t at = text.find("[initialize]");
        text.replace(at, text.find("[numerics]") - at, "[initialize]\n" + init);
    }
    return text;
}

/** @brief [initialize] of a remap from file, written on thrown()'s mesh of 8 cells per side. */
std::string remap_from(const std::string & file) {
    return "type = \"remap\"\nfile = \"" + file + "\"\n[initialize.mesh]\ntype = \"cartesian\"\nNx = 8\nNy = 8\nLx = 0.1\n"
           "Ly = 0.1\n" + std::string(N_DIM == 3 ? "Nz = 4\nLz = 0.05\n" : "");
}

} // namespace

TEST(DropletTest, ARemapOnTheSameMeshAndAnotherRankCountContinuesExactly) {
    // On several ranks rank 0 continues the distributed run's file serially
    const std::string dir = (scratch_dir() / "droplet_remap_ranks").string();
    const std::string writer = "[[write_data]]\nprefix = \"" + dir + "/restart\"\nformat = \"restart\"\ninterval = 70\n";
    Solver straight;
    straight.init(parse_toml(thrown_from(140, "")));
    straight.run();
    // Collective: before the other ranks leave
    const std::vector<particles::Record> expected = straight.get_particles()->gather();
    const uint64_t evaporated = straight.get_particles()->evaporated();
    Solver first;
    first.init(parse_toml(thrown_from(70, "", writer)));
    first.run();
    comm::barrier();
    if (!comm::is_root()) return;
    Solver second;
    second.set_distributed(false);
    second.init(parse_toml(thrown_from(140, remap_from(dir + "/restart_000070.restart"))));
    second.run();
    const std::vector<particles::Record> records = second.get_particles()->gather();
    ASSERT_GT(expected.size(), 0u);
    ASSERT_EQ(records.size(), expected.size());
    for (size_t k = 0; k < records.size(); k++) {
        EXPECT_EQ(records[k].id, expected[k].id);
        EXPECT_EQ(records[k].x, expected[k].x) << "droplet " << k;
        EXPECT_EQ(records[k].v, expected[k].v) << "droplet " << k;
        EXPECT_EQ(records[k].T, expected[k].T) << "droplet " << k;
        EXPECT_EQ(records[k].m, expected[k].m) << "droplet " << k;
    }
    EXPECT_EQ(second.get_particles()->evaporated(), evaporated);
}

TEST(DropletTest, ARemapOntoAFinerMeshKeepsEveryDropletAndTheLiquidMass) {
    // Each rank runs serially and writes its own files; 12 cells per side do not nest in 8
    const std::string dir = (rank_scratch_dir() / "droplet_remap_finer").string();
    const std::string writer = "[[write_data]]\nprefix = \"" + dir + "/restart\"\nformat = \"restart\"\ninterval = 70\n";
    Solver first;
    first.set_distributed(false);
    first.init(parse_toml(thrown_from(70, "", writer)));
    first.run();
    const std::vector<particles::Record> expected = first.get_particles()->gather();
    ASSERT_GT(expected.size(), 0u);
    Solver finer;
    finer.set_distributed(false);
    finer.init(parse_toml(thrown_from(140, remap_from(dir + "/restart_000070.restart"), "", 12)));
    const std::vector<particles::Record> records = finer.get_particles()->gather();
    ASSERT_EQ(records.size(), expected.size());
    double liquid = 0.0, expected_liquid = 0.0;
    for (size_t k = 0; k < records.size(); k++) {
        EXPECT_EQ(records[k].id, expected[k].id);
        EXPECT_EQ(records[k].x, expected[k].x) << "droplet " << k;
        EXPECT_EQ(records[k].v, expected[k].v) << "droplet " << k;
        EXPECT_EQ(records[k].T, expected[k].T) << "droplet " << k;
        liquid += WEIGHT * records[k].m;
        expected_liquid += WEIGHT * expected[k].m;
    }
    EXPECT_EQ(liquid, expected_liquid);
    EXPECT_EQ(finer.get_particles()->removed(), first.get_particles()->removed());
    // and the run continues from them
    finer.run();
    EXPECT_GT(finer.get_particles()->count(), 0u);
}

TEST(DropletTest, ARemapCountsTheDropletsOutsideTheNewMeshAsLost) {
    const std::string dir = (rank_scratch_dir() / "droplet_remap_shorter").string();
    const std::string writer = "[[write_data]]\nprefix = \"" + dir + "/restart\"\nformat = \"restart\"\ninterval = 70\n";
    Solver first;
    first.set_distributed(false);
    first.init(parse_toml(thrown_from(70, "", writer)));
    first.run();
    const std::vector<particles::Record> all = first.get_particles()->gather();
    std::vector<uint64_t> inside;
    for (const auto & r : all) {
        if (r.x[0] < 0.05) inside.push_back(r.id);
    }
    ASSERT_GT(inside.size(), 0u);
    ASSERT_LT(inside.size(), all.size());
    // Half as long along x: the [mesh] table comes before [initialize.mesh]
    std::string input = thrown_from(140, remap_from(dir + "/restart_000070.restart"));
    const size_t at = input.find("Lx = ");
    input.replace(at, input.find('\n', at) - at, "Lx = 0.05");
    Solver shorter;
    shorter.set_distributed(false);
    shorter.init(parse_toml(input));
    const std::vector<particles::Record> records = shorter.get_particles()->gather();
    ASSERT_EQ(records.size(), inside.size());
    for (size_t k = 0; k < records.size(); k++) EXPECT_EQ(records[k].id, inside[k]);
    EXPECT_EQ(shorter.get_particles()->removed()[1], first.get_particles()->removed()[1] + all.size() - inside.size());
}

TEST(DropletTest, UnsupportedInputIsRefusedNamingTheKey) {
    const auto expect_error = [](const std::string & input, const std::string & key) {
        Solver solver;
        solver.set_distributed(false);
        try {
            solver.init(parse_toml(input));
            ADD_FAILURE() << "no error for " << key;
        } catch (const InputError & e) {
            EXPECT_NE(std::string(e.what()).find(key), std::string::npos) << key << ": " << e.what();
        }
    };
    const std::string good = quiescent(50e-6, 300.0, "d2_law", run(1, 1e-4));
    const auto replaced = [&](const std::string & from, const std::string & to) {
        std::string text = good;
        const size_t at = text.find(from);
        EXPECT_NE(at, std::string::npos) << from;
        return text.replace(at, from.size(), to);
    };
    // A single gas has no vapor species
    std::string single = good;
    const auto erase_line = [](std::string & text, const std::string & start) {
        const size_t at = text.find(start);
        text.erase(at, text.find('\n', at) + 1 - at);
    };
    single.replace(single.find("gas = \"mixture\""), 15,
                   "mu = 4e-5\ngamma = 1.4\np_ref = 101325.0\nT_ref = 1000.0\nrho_ref = 0.353");
    erase_line(single, "X = ");
    erase_line(single, "mechanism = ");
    erase_line(single, "transport = ");
    expect_error(single, "particles.type");
    expect_error(replaced("species = \"H2O\"", "species = \"H2O_l\""), "particles.liquid.species");
    expect_error(replaced("evaporation = \"d2_law\"", "evaporation = \"spalding\""), "particles.evaporation");
    expect_error(replaced("evaporation = \"d2_law\"", "evaporation = \"d2_law\"\nflash_boiling = \"kawano\""),
                 "particles.flash_boiling");
    expect_error(replaced("temperature = 300", "minimum_diameter = 1.0\ntemperature = 300"), "particles.minimum_diameter");
    expect_error(replaced("temperature = 300", "temperature = 700"), "particles.temperature");
    expect_error(replaced("temperature = 300", "density = 1000.0\ntemperature = 300"), "particles.density");
    expect_error(replaced("temperature = 300", "forces = [\"thermophoresis\"]\ntemperature = 300"), "particles.forces");
    expect_error(replaced("specific_heat = 4216.0", "specific_heat = 42160.0"), "particles.liquid.specific_heat");
    expect_error(replaced("critical_temperature = 647.1", "critical_temperature = 350"), "particles.liquid.critical_temperature");
    expect_error(replaced("latent_heat = 2257000.0", "antoine = [1.0, 2.0]\nlatent_heat = 2257000.0"), "particles.liquid.antoine");
    // An injector's droplets below the liquid's critical temperature, as the seeds
    expect_error(good + "[[particles.injectors]]\nname = \"hot\"\npoint = " + vector3(0.7, 0.5, 0.25) +
                     "\ncount = 1\ntemperature = 700.0\n",
                 "particles.injectors[0].temperature");
    // whose mean mass, for mass_flow, is that of a temperature that is a number
    expect_error(good + "[[particles.injectors]]\nname = \"warm\"\npoint = " + vector3(0.7, 0.5, 0.25) +
                     "\nmass_flow = 1e-6\ntemperature = \"300 + 10 * t\"\n",
                 "particles.injectors[0].mass_flow");
    std::string no_liquid = good;
    no_liquid.erase(no_liquid.find("[particles.liquid]"));
    expect_error(no_liquid, "particles.liquid");
}

TEST(DropletTest, ConditionalStatisticsOfDropletsAreThoseOfTheDroplets) {
    // Thrown droplets sampled once, at the last step: each droplet counts its parcel (or its parcel's mass) in the
    // bin of its cell's temperature, with its diameter, temperature, mass and its cell's U_X; the droplets per
    // volume of a bin are those of its cells
    const std::string dir = (rank_scratch_dir() / "droplet_conditional").string();
    const uint32_t n_steps = 20;
    Solver solver;
    solver.set_distributed(false);
    solver.init(parse_toml(thrown(40e-6, n_steps) + droplet_statistics(dir, (n_steps - 0.5) * 5e-6)));
    solver.run();
    solver.copy_device_to_host();
    const Mesh & mesh = *solver.get_mesh();
    const auto & entries = solver.get_statistics().get_conditional();
    ASSERT_EQ(entries.size(), 2u);
    const auto records = solver.get_particles()->gather();
    ASSERT_EQ(records.size(), N_DIM == 3 ? 40u : 20u);
    const auto cell_of = [&](const particles::Record & r) {
        uint32_t best = 0;
        double best_d2 = std::numeric_limits<double>::infinity();
        for (uint32_t c = 0; c < mesh.n_owned(); c++) {
            double d2 = 0.0;
            for (uint32_t i = 0; i < N_DIM; i++) d2 += std::pow(r.x[i] - double(mesh.h_cell_coords(c, i)), 2);
            if (d2 < best_d2) {
                best_d2 = d2;
                best = c;
            }
        }
        return best;
    };
    const auto bin_of = [&](uint32_t c) {
        const double T = double(solver.h_primitives(c, N_DIM + 1));
        const double y = (T - 600.0) / 200.0;
        return y >= 0.0 && y < 4.0 ? static_cast<int>(std::floor(y)) : -1;
    };
    std::array<double, 4> volume{};
    for (uint32_t c = 0; c < mesh.n_owned(); c++) {
        if (bin_of(c) >= 0) volume[size_t(bin_of(c))] += double(mesh.h_cell_measure(c));
    }
    for (const bool by_mass : {false, true}) {
        const auto r = entries[by_mass ? 1 : 0].result();
        ASSERT_EQ(r.samples, 1u);
        const double dt = r.t_last - r.t_first;  // from t_start
        ASSERT_GT(dt, 0.0);
        std::array<double, 4> W{}, S{}, S2{}, T{}, U{};
        double total = 0.0;
        for (const auto & p : records) {
            const uint32_t c = cell_of(p);
            const double w = p.w * (by_mass ? p.m : 1.0);
            total += w;
            const int b = bin_of(c);
            if (b < 0) continue;
            W[size_t(b)] += w;
            S[size_t(b)] += w * p.d;
            S2[size_t(b)] += w * p.d * p.d;
            T[size_t(b)] += w * p.T;
            U[size_t(b)] += w * double(solver.h_primitives(c, 0));
        }
        EXPECT_NEAR(r.total, total * dt, 1e-12 * total * dt) << by_mass;
        ASSERT_EQ(r.density.size(), 4u);
        const size_t F = r.fields.size();
        int filled = 0;
        for (size_t b = 0; b < 4; b++) {
            EXPECT_NEAR(r.weight[b], W[b] * dt, 1e-12 * total * dt) << by_mass << " bin " << b;
            if (!(W[b] > 0.0)) {
                EXPECT_TRUE(std::isnan(r.mean[b * F])) << by_mass << " bin " << b;
                EXPECT_EQ(r.density[b], 0.0) << by_mass << " bin " << b;
                continue;
            }
            filled++;
            const double d = S[b] / W[b];
            EXPECT_NEAR(r.mean[b * F], d, 1e-12 * d) << by_mass << " bin " << b;
            EXPECT_NEAR(r.variance[b * F], S2[b] / W[b] - d * d, 1e-9 * d * d) << by_mass << " bin " << b;
            EXPECT_NEAR(r.density[b], W[b] / volume[b], 1e-12 * W[b] / volume[b]) << by_mass << " bin " << b;
            if (!by_mass) {
                EXPECT_NEAR(r.mean[b * F + 1], T[b] / W[b], 1e-12 * T[b] / W[b]) << "bin " << b;
                EXPECT_NEAR(r.mean[b * F + 3], U[b] / W[b], 1e-12 * (1.0 + std::abs(U[b] / W[b]))) << "bin " << b;
            } else {
                EXPECT_GT(r.mean[b * F + 1], 0.0) << "evaporation rate, bin " << b;
            }
        }
        EXPECT_GE(filled, 2) << by_mass;
    }
}

TEST(DropletTest, ConditionalEvaporationRateIsTheFilmsRate) {
    // MDOT_P of a droplet at rest at its wet-bulb temperature in air at rest: 2 pi d rho_f D_f ln(1 + B_M) of the
    // d^2 law (Sh0 = 2), film properties by the 1/3 rule; binned on the droplet's own diameter, with no cells
    const Air air;
    const double T_wb = bisect([&](double T) {
        const Air::Film f = air.film(T);
        return f.k * (T_GAS - T) - f.rho * f.D * std::log1p(f.B_M) * air.latent(T);
    }, 280.0, T_B - 1.0);
    const Air::Film f = air.film(T_wb);
    const std::string statistics =
        "[statistics]\nt_start = 0.0\n[[statistics.conditional]]\non = \"D_P\"\nparticles = true\nbins = 1\n"
        "range = [0.0, 60e-6]\nfields = [\"MDOT_P\"]\nfile = \"" +
        (rank_scratch_dir() / "droplet_mdot.csv").string() + "\"\n";
    Solver solver;
    solver.set_distributed(false);
    solver.init(parse_toml(quiescent(50e-6, T_wb, "d2_law", run(4, 1e-5)) + statistics));
    solver.run();
    const auto records = solver.get_particles()->gather();
    ASSERT_EQ(records.size(), 1u);
    const auto r = solver.get_statistics().get_conditional()[0].result();
    EXPECT_EQ(r.samples, 4u);
    EXPECT_TRUE(r.density.empty());
    // Sampled at each of the four steps' ends; the rate is linear in d, which falls by a few 1e-4
    const double expected = 2.0 * PI * records[0].d * f.rho * f.D * std::log1p(f.B_M);
    EXPECT_NEAR(r.mean[0], expected, 1e-3 * expected);
    EXPECT_GT(r.variance[0], 0.0);
    EXPECT_LT(std::sqrt(r.variance[0]), 1e-3 * expected);
}

TEST(DropletTest, ParticleConditionalStatisticsRefuseWhatTheyCannotSample) {
    const auto expect_error = [](const std::string & input, const std::string & key, const std::string & words) {
        Solver solver;
        solver.set_distributed(false);
        try {
            solver.init(parse_toml(input));
            ADD_FAILURE() << "no error for " << key;
        } catch (const InputError & e) {
            const std::string what = e.what();
            EXPECT_NE(what.find(key), std::string::npos) << key << ": " << what;
            EXPECT_NE(what.find(words), std::string::npos) << key << ": " << what;
        }
    };
    const std::string good = quiescent(50e-6, 300.0, "d2_law", run(1, 1e-4));
    const auto entry = [&](const std::string & keys) {
        return good + "[statistics]\n[[statistics.conditional]]\non = \"T\"\nrange = [200.0, 1200.0]\n" + keys;
    };
    expect_error(entry("particles = true\nweight = \"volume\"\n"), "statistics.conditional[0].weight", "\"number\"");
    expect_error(entry("weight = \"number\"\n"), "statistics.conditional[0].weight", "particles = true");
    expect_error(entry("fields = [\"D_P\"]\n"), "statistics.conditional[0].fields", "D_P");
}
