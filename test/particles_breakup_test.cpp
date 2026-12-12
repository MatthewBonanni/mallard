/**
 * @file particles_breakup_test.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Tests of the secondary breakup of droplets: the Taylor analogy's
 *        distortion, breakup time and child size against its closed-form
 *        solution, the child parcels of Kelvin-Helmholtz stripping and the
 *        Rayleigh-Taylor breakup against their rates and wavelengths, the
 *        bursting of flashing droplets against the bubbles' inertial growth and
 *        critical void fraction, conservation in a closed box, and bitwise
 *        independence of the rank count, step graphs and restarts.
 * @version 0.1
 * @date 2026-12-07
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <functional>
#include <numbers>
#include <span>
#include <sstream>
#include <string>
#include <vector>

#include "comm.h"
#include "data_paths.h"
#include "mechanism.h"
#include "mpi_compare.h"
#include "particle_breakup.h"
#include "particles.h"
#include "scratch.h"
#include "solver.h"
#include "test_fixtures.h"

namespace {

constexpr double PI = std::numbers::pi;
const std::string MECHANISM = source_dir() + "/mechanisms/h2o2.yaml";

// Water at room temperature in air at 300 K and one atmosphere
constexpr double RHO_L = 997.0, CP_L = 4180.0, L_B = 2.257e6, T_B = 373.15, MU_L = 8.9e-4, SIGMA = 0.072;
constexpr double P_GAS = 101325.0, T_GAS = 300.0, T_DROP = 300.0;

std::string number(double x) {
    std::ostringstream s;
    s.precision(17);
    s << x;
    return s.str();
}

std::string vector3(double x, double y, double z) {
    return "[" + number(x) + ", " + number(y) + (N_DIM == 3 ? ", " + number(z) : std::string()) + "]";
}

/** @brief The density of the air of box(). */
double air_density() {
    const chemistry::Mechanism mech = chemistry::read_mechanism(MECHANISM);
    double W_O2 = 0.0, W_N2 = 0.0;
    for (const auto & s : mech.species) {
        if (s.name == "O2") W_O2 = s.molecular_weight;
        if (s.name == "N2") W_N2 = s.molecular_weight;
    }
    return P_GAS * (0.21 * W_O2 + 0.79 * W_N2) / (chemistry::GAS_CONSTANT * T_GAS);
}

/**
 * @brief A periodic box of side length, 8 cells per side (4 along z, half as long), of air at 300 K and one atmosphere
 *        flowing at u_gas along x, with water droplets of the given [particles] keys and [particles.breakup] keys.
 */
std::string box(double length, double u_gas, const std::string & run, const std::string & particles,
                const std::string & breakup) {
    std::ostringstream s;
    s << "[run]\n" << run << "[mesh]\ntype = \"cartesian\"\nNx = 8\nNy = 8\nLx = " << number(length)
      << "\nLy = " << number(length) << "\n";
    if (N_DIM == 3) s << "Nz = 4\nLz = " << number(0.5 * length) << "\n";
    s << periodic_sides(N_DIM == 3 ? "xyz" : "xy") << "[initialize]\ntype = \"analytical\"\np = \"" << number(P_GAS)
      << "\"\nT = \"" << number(T_GAS) << "\"\nu = [\"" << number(u_gas) << "\", \"0.0\""
      << (N_DIM == 3 ? ", \"0.0\"]" : "]") << "\nX = { O2 = 0.21, N2 = 0.79 }\n"
      << "[numerics]\nriemann_solver = \"HLLC\"\ntime_integrator = \"SSPRK3\"\n"
      << "[numerics.face_reconstruction]\ntype = \"MUSCL\"\n"
      << "[physics]\ntype = \"navier_stokes\"\ngas = \"mixture\"\nmechanism = \"" << MECHANISM
      << "\"\ntransport = \"mixture_averaged\"\n[output]\ncheck_interval = 1000000\n"
      << "[particles]\ntype = \"droplet\"\ntemperature = " << number(T_DROP) << "\n" << particles
      << "[particles.liquid]\nspecies = \"H2O\"\ndensity = " << number(RHO_L) << "\nspecific_heat = " << number(CP_L)
      << "\nlatent_heat = " << number(L_B) << "\nboiling_temperature = " << number(T_B)
      << "\ncritical_temperature = 647.1\ncritical_pressure = 22064000.0\nviscosity = " << number(MU_L)
      << "\nsurface_tension = " << number(SIGMA) << "\n";
    if (!breakup.empty()) s << "[particles.breakup]\n" << breakup;
    return s.str();
}

std::string run(uint32_t n_steps, double dt) { return "n_steps = " + std::to_string(n_steps) + "\ndt = " + number(dt) + "\n"; }

/** @brief Droplets of diameter d0 at rest in the stream of box(1 m) at u_gas: one at the center, or a lattice of n per side. */
std::string in_stream(double d0, double u_gas, const std::string & run_keys, const std::string & breakup, uint32_t n = 1) {
    std::string keys = "diameter = " + number(d0) + "\nvelocity = " + vector3(0.0, 0.0, 0.0) + "\n";
    if (n == 1) {
        keys += "points = [" + vector3(0.43, 0.56, 0.21) + "]\n";
    } else {
        keys += "[particles.lattice]\nlo = " + vector3(0.1, 0.1, 0.1) + "\nhi = " + vector3(0.9, 0.9, 0.4) + "\nn = [" +
                std::to_string(n) + ", " + std::to_string(n) + (N_DIM == 3 ? ", 1]" : "]") + "\n";
    }
    return box(1.0, u_gas, run_keys, keys, breakup);
}

/** @brief The input text with the gas at pressure p and the droplets seeded at temperature T. */
std::string superheated(std::string text, double p, double T) {
    const std::string gas = "p = \"" + number(P_GAS) + "\"", drops = "temperature = " + number(T_DROP) + "\n";
    text.replace(text.find(gas), gas.size(), "p = \"" + number(p) + "\"");
    text.replace(text.find(drops), drops.size(), "temperature = " + number(T) + "\n");
    return text;
}

std::vector<particles::Record> records_after(const std::string & input) {
    Solver solver;
    solver.set_distributed(false);
    solver.init(parse_toml(input));
    solver.run();
    return solver.get_particles()->gather();
}

} // namespace

TEST(BreakupTest, TaylorAnalogyIsTheDampedOscillatorAndBreaksUpWhereItReachesOne) {
    // y'' = (We_c - y) omega0^2 - 2 y' / t_d from rest: y = We_c (1 - e^(-t/t_d) (cos wt + sin wt / (w t_d)))
    particles::TabOscillator o;
    const double omega0 = 2.0e4;
    o.inv_td = 3.0e3;
    o.omega = std::sqrt(omega0 * omega0 - o.inv_td * o.inv_td);
    o.We_c = 0.55;
    const auto exact = [&](double t) {
        const double e = std::exp(-t * o.inv_td);
        return o.We_c * (1.0 - e * (std::cos(o.omega * t) + o.inv_td / o.omega * std::sin(o.omega * t)));
    };
    const auto rate = [&](double t) { return o.We_c * std::exp(-t * o.inv_td) * (omega0 * omega0 / o.omega) * std::sin(o.omega * t); };
    // Below the overshoot that reaches 1: steps of any length follow the solution, and it never breaks up
    double y = 0.0, dy = 0.0, t = 0.0;
    for (const double dt : {1e-5, 3e-4, 7e-6, 2e-3}) {
        EXPECT_FALSE(o.advance(dt, y, dy));
        t += dt;
        EXPECT_NEAR(y, exact(t), 1e-12);
        EXPECT_NEAR(dy, rate(t), 1e-12 * omega0);
    }
    // Above it: in one long step, it breaks up at the first time y = 1, with the rate there
    o.We_c = 0.9;
    y = dy = 0.0;
    const double t_b = [&] {
        double a = 0.0, b = PI / o.omega;
        for (int i = 0; i < 200; i++) (exact(0.5 * (a + b)) < 1.0 ? a : b) = 0.5 * (a + b);
        return a;
    }();
    ASSERT_GT(exact(PI / o.omega), 1.0);
    EXPECT_TRUE(o.advance(10.0 / o.omega, y, dy));
    EXPECT_EQ(y, 1.0);
    EXPECT_NEAR(dy, rate(t_b), 1e-9 * rate(t_b));
    // And a step that ends before then does not
    y = dy = 0.0;
    EXPECT_FALSE(o.advance(0.99 * t_b, y, dy));
}

TEST(BreakupTest, WaveCorrelationsReachReitzsLimits) {
    // Inviscid, in still gas (We_g, Oh -> 0): Lambda = 9.02 r and Omega = 0.34 (sigma / (rho_l r^3))^(1/2)
    const double r = 1e-4;
    const particles::KelvinHelmholtz still(r, 1e-6, 1.2, RHO_L, 1e-12, SIGMA);
    EXPECT_NEAR(still.wavelength, 9.02 * r, 1e-5 * still.wavelength);
    EXPECT_NEAR(still.rate, 0.34 * std::sqrt(SIGMA / (RHO_L * r * r * r)), 1e-5 * still.rate);
    // Fast gas, inviscid: Lambda -> 9.02 r / (0.87 We_g^1.67)^0.6 and Omega -> 0.38 We_g^1.5 (sigma / (rho_l r^3))^(1/2)
    const double U = 3000.0, We = 1.2 * U * U * r / SIGMA;
    const particles::KelvinHelmholtz fast(r, U, 1.2, RHO_L, 1e-12, SIGMA);
    EXPECT_NEAR(fast.wavelength, 9.02 * r / std::pow(0.87 * std::pow(We, 1.67), 0.6), 1e-3 * fast.wavelength);
    EXPECT_NEAR(fast.rate, 0.38 * std::pow(We, 1.5) * std::sqrt(SIGMA / (RHO_L * r * r * r)), 1e-3 * fast.rate);
    // Rayleigh-Taylor on a front decelerated at g: K = (g drho / (3 sigma))^(1/2), Omega = (2 / (3^(3/2) sigma)
    // (g drho)^(3/2) / (rho_l + rho_g))^(1/2)
    const double g = 2e4, drive = g * (RHO_L - 1.2);
    const particles::RayleighTaylor rt(g, 1.2, RHO_L, SIGMA);
    EXPECT_NEAR(rt.wavenumber, std::sqrt(drive / (3.0 * SIGMA)), 1e-12 * rt.wavenumber);
    EXPECT_NEAR(rt.rate, std::sqrt(2.0 / (std::pow(3.0, 1.5) * SIGMA) * std::pow(drive, 1.5) / (RHO_L + 1.2)), 1e-12 * rt.rate);
}

TEST(BreakupTest, TabBreaksUpAtTheAnalyticTimeIntoChildrenOfTheSauterRadius) {
    // 200 um water in air at 100 m/s: We_c = We / 12 = 1.39 (the droplet hardly accelerates before it breaks up,
    // about 1% of the speed); thousands of parcels draw their children from the distribution by mass of radius r32
    SKIP_IN_SINGLE_PRECISION("compares the breakup time with the closed form to 2%");
    const double d0 = 200e-6, r = 0.5 * d0, U = 100.0, dt = 1e-6, rho_g = air_density();
    const double We_c = rho_g * U * U * r / SIGMA / 12.0, omega0_2 = 8.0 * SIGMA / (RHO_L * r * r * r);
    const double inv_td = 2.5 * MU_L / (RHO_L * r * r), omega = std::sqrt(omega0_2 - inv_td * inv_td);
    const auto y = [&](double t) {
        return We_c * (1.0 - std::exp(-t * inv_td) * (std::cos(omega * t) + inv_td / omega * std::sin(omega * t)));
    };
    double a = 0.0, b = PI / omega;
    for (int i = 0; i < 200; i++) (y(0.5 * (a + b)) < 1.0 ? a : b) = 0.5 * (a + b);
    const double t_b = a, dy_b = We_c * std::exp(-t_b * inv_td) * omega0_2 / omega * std::sin(omega * t_b);
    const uint32_t n_before = static_cast<uint32_t>(0.98 * t_b / dt), n_after = static_cast<uint32_t>(1.02 * t_b / dt) + 1;
    const uint32_t side = 45;
    for (const auto & rec : records_after(in_stream(d0, U, run(n_before, dt), "model = \"tab\"\n"))) {
        EXPECT_EQ(rec.w, 1.0) << "broke up before " << n_before * dt << " s; t_b = " << t_b;
    }
    const std::vector<particles::Record> after = records_after(in_stream(d0, U, run(n_after, dt), "model = \"tab\"\n", side));
    ASSERT_EQ(after.size(), size_t(side) * side);
    // Children by mass from Gamma(4, r32 / 3) up to the parent's radius: their Sauter radius is 1 / E[1 / r]
    const double r32 = r / (1.0 + 8.0 * (10.0 / 3.0) / 20.0 + RHO_L * r * r * r * dy_b * dy_b / SIGMA * 15.0 / 120.0);
    double m0 = 0.0, m1 = 0.0;
    for (int k = 0; k < 100000; k++) {
        const double x = (k + 0.5) / 100000.0 * r, f = x * x * std::exp(-3.0 * x / r32);
        m0 += x * f;
        m1 += f;
    }
    double n3 = 0.0, n2 = 0.0, mass = 0.0;
    const double M0 = RHO_L * PI / 6.0 * d0 * d0 * d0;
    for (const auto & rec : after) {
        EXPECT_GT(rec.w, 1.0);
        EXPECT_LE(rec.d, d0);
        const double rc = 0.5 * rec.d;
        n3 += rec.w * rc * rc * rc;
        n2 += rec.w * rc * rc;
        mass += rec.w * rec.m;
    }
    EXPECT_NEAR(n3 / n2, m0 / m1, 0.05 * m0 / m1);
    // The parcels kept their mass (but for the little that evaporated)
    const double n_parcels = static_cast<double>(after.size());
    EXPECT_NEAR(mass, n_parcels * M0, 1e-3 * n_parcels * M0);
}

TEST(BreakupTest, KelvinHelmholtzShedsChildParcelsOfB0TimesTheWavelength) {
    // The mass stripped toward radius B0 Lambda at 1 / tau, tau = 3.726 B1 r / (Lambda Omega), stays in the parcel
    // until it is shed_fraction (0.03) of the droplet's; it then leaves as a child parcel of droplets of radius
    // B0 Lambda at the parent's velocity and temperature, and the parent keeps its weight with smaller droplets.
    // C_tau holds off Rayleigh-Taylor breakup
    SKIP_IN_SINGLE_PRECISION("compares the shedding time with the stripping rate to 5%");
    const double d0 = 200e-6, U = 100.0, dt = 1e-7, rho_g = air_density();
    const std::string kh = "model = \"kh_rt\"\nC_tau = 1e9\n";
    const auto shed_after = [&](uint32_t n) { return records_after(in_stream(d0, U, run(n, dt), kh)).size() > 1; };
    uint32_t lo = 1, hi = 1000;
    ASSERT_FALSE(shed_after(lo));
    ASSERT_TRUE(shed_after(hi));
    while (hi - lo > 1) {
        const uint32_t mid = (lo + hi) / 2;
        (shed_after(mid) ? hi : lo) = mid;
    }
    const particles::Record still = records_after(in_stream(d0, U, run(hi, dt), ""))[0];
    const std::vector<particles::Record> shed = records_after(in_stream(d0, U, run(hi, dt), kh));
    ASSERT_EQ(shed.size(), 2u);
    const particles::Record & parent = shed[0], & child = shed[1];
    const double r = 0.5 * still.d, u = U - still.v[0];
    const particles::KelvinHelmholtz wave(r, u, rho_g, RHO_L, MU_L, SIGMA);
    const double r_c = 0.61 * wave.wavelength, tau = 3.726 * 40.0 * r / (wave.wavelength * wave.rate);
    // Shed when (r_s / r)^3 = 0.97, r_s = r_c + (r - r_c) e^(-t / tau)
    const double t_shed = -tau * std::log((std::cbrt(0.97) * r - r_c) / (r - r_c));
    EXPECT_NEAR(hi * dt, t_shed, 0.05 * t_shed + dt);
    EXPECT_EQ(child.id, particles::CHILD_ID + (parent.id << 16));
    EXPECT_NEAR(0.5 * child.d, r_c, roundoff(1e-9) * r_c);
    EXPECT_EQ(parent.w, 1.0);
    EXPECT_NEAR(parent.m, 0.97 * still.m, 0.001 * still.m);
    EXPECT_NEAR(parent.m + child.w * child.m, still.m, roundoff(1e-12) * still.m);
    EXPECT_NEAR(child.v[0], parent.v[0], roundoff(1e-12) * std::abs(parent.v[0]));
    EXPECT_NEAR(child.T, parent.T, roundoff(1e-12) * parent.T);
    // Later children carry 0.03 of the parent's starting mass each: a parcel of the parent's size and many small ones
    const std::vector<particles::Record> later = records_after(in_stream(d0, U, run(8 * hi, dt), kh));
    ASSERT_GT(later.size(), 4u);
    double mass = 0.0;
    for (size_t k = 1; k < later.size(); k++) {
        EXPECT_LT(later[k].d, 0.5 * d0) << k;
        EXPECT_NEAR(later[k].w * later[k].m, 0.03 * still.m, 0.003 * still.m) << k;
        mass += later[k].w * later[k].m;
    }
    EXPECT_GT(later[0].d, 0.9 * d0);
    EXPECT_NEAR(later[0].m + mass, still.m, 2e-3 * still.m);
}

TEST(BreakupTest, RayleighTaylorBreaksUpAfterItsGrowthTimeIntoHalfItsWavelength) {
    // With Kelvin-Helmholtz stripping held off (B1 huge) the droplet follows the run without breakup until the
    // Rayleigh-Taylor wave, shorter than its diameter, has grown for 1 / Omega_RT; it then breaks into children of
    // radius pi C_RT / K_RT, from the deceleration (u - v) / tau, here from the change of v over the step
    SKIP_IN_SINGLE_PRECISION("compares the breakup time with the growth time to 3%");
    const double d0 = 200e-6, U = 100.0, dt = 1e-6, rho_g = air_density();
    const std::string rt = "model = \"kh_rt\"\nB1 = 1e12\n";
    const auto broken_after = [&](uint32_t n) { return records_after(in_stream(d0, U, run(n, dt), rt))[0].w > 2.0; };
    uint32_t lo = 1, hi = 200;
    ASSERT_FALSE(broken_after(lo));
    ASSERT_TRUE(broken_after(hi));
    while (hi - lo > 1) {
        const uint32_t mid = (lo + hi) / 2;
        (broken_after(mid) ? hi : lo) = mid;
    }
    const uint32_t n_b = hi;
    const particles::Record before = records_after(in_stream(d0, U, run(n_b - 1, dt), ""))[0];
    const particles::Record at = records_after(in_stream(d0, U, run(n_b, dt), ""))[0];
    const particles::Record broken = records_after(in_stream(d0, U, run(n_b, dt), rt))[0];
    const double g = (at.v[0] - before.v[0]) / dt;
    const particles::RayleighTaylor wave(g, rho_g, RHO_L, SIGMA);
    EXPECT_NEAR(n_b * dt, 1.0 / wave.rate, 0.03 / wave.rate + dt);
    EXPECT_NEAR(0.5 * broken.d, PI * 0.1 / wave.wavenumber, 0.03 * PI * 0.1 / wave.wavenumber);
    EXPECT_NEAR(broken.w * broken.m, at.m, roundoff(1e-12) * at.m);
}

namespace {

// Water at 420 K in gas at half an atmosphere: 66 K above its boiling temperature there
constexpr double P_FLASH = 0.5 * P_GAS, T_FLASH = 420.0;

/** @brief The saturation pressure and boiling temperature of the water of box(): Clausius-Clapeyron through 1 atm. */
double saturation_pressure(double T) { return P_GAS * std::exp(L_B / 461.52 * (1.0 / T_B - 1.0 / T)); }
double boiling_temperature(double p) { return 1.0 / (1.0 / T_B - std::log(p / P_GAS) / (L_B / 461.52)); }

/** @brief Droplets of diameter d0 at T_FLASH, at rest in still gas at P_FLASH, without the heat flux of flash boiling. */
std::string flashing(double d0, const std::string & run_keys, const std::string & breakup) {
    std::string text = superheated(in_stream(d0, 0.0, run_keys, breakup), P_FLASH, T_FLASH);
    text.insert(text.find("[particles]\n") + 12, "flash_boiling = \"none\"\n");
    return text;
}

} // namespace

TEST(BreakupTest, FlashingDropletsBurstWhenTheirBubblesReachTheCriticalVoidFraction) {
    // The bubbles grow at the inertial rate (2/3 (p_sat - p) / rho_l)^(1/2) until their volume is the fraction 0.55
    // of the droplet's, n 4/3 pi R^3 = 0.55 / 0.45 with n = 5.757e12 exp(-5.279 / dT) per m^3 (Senda et al. 1994);
    // the droplet then bursts into droplets of their spacing, 2 R, keeping its mass
    SKIP_IN_SINGLE_PRECISION("compares the burst time with the growth time to 1%");
    const double d0 = 200e-6, dt = 2e-8;
    for (const double eps : {0.55, 0.7}) {
        const std::string keys = "flash = \"senda\"\nvoid_fraction = " + number(eps) + "\n";
        const auto burst_after = [&](uint32_t n) { return records_after(flashing(d0, run(n, dt), keys))[0].w > 1.0; };
        uint32_t lo = 1, hi = 400;
        ASSERT_FALSE(burst_after(lo)) << eps;
        ASSERT_TRUE(burst_after(hi)) << eps;
        while (hi - lo > 1) {
            const uint32_t mid = (lo + hi) / 2;
            (burst_after(mid) ? hi : lo) = mid;
        }
        const particles::Record at = records_after(flashing(d0, run(hi, dt), ""))[0];
        const particles::Record burst = records_after(flashing(d0, run(hi, dt), keys))[0];
        const double dT = at.T - boiling_temperature(P_FLASH);
        const double n = 5.757e12 * std::exp(-5.279 / dT);
        const double R_c = std::cbrt(3.0 * eps / (4.0 * PI * n * (1.0 - eps)));
        const double t_b = R_c / std::sqrt(2.0 / 3.0 * (saturation_pressure(at.T) - P_FLASH) / RHO_L);
        EXPECT_NEAR(hi * dt, t_b, 0.01 * t_b + dt) << eps;
        EXPECT_NEAR(burst.d, 2.0 * R_c, 1e-6 * R_c) << eps;
        EXPECT_NEAR(burst.w * burst.m, at.m, roundoff(1e-12) * at.m) << eps;
    }
}

TEST(BreakupTest, SubcooledAndSmallDropletsDoNotBurst) {
    const std::string keys = "flash = \"senda\"\n";
    // Below the boiling temperature (425 K at 5 atm) the bubbles do not grow
    std::string subcooled = flashing(200e-6, run(400, 2e-8), keys);
    const std::string gas = "p = \"" + number(P_FLASH) + "\"";
    subcooled.replace(subcooled.find(gas), gas.size(), "p = \"" + number(10.0 * P_FLASH) + "\"");
    EXPECT_EQ(records_after(subcooled)[0].w, 1.0);
    // A droplet smaller than the bubbles' spacing (76 um here) stays whole
    EXPECT_EQ(records_after(flashing(60e-6, run(400, 2e-8), keys))[0].w, 1.0);
}

namespace {

constexpr double WEIGHT = 50.0;

/** @brief Droplets of 150 um thrown at 120 m/s through still air, two-way coupled, a closed system. */
std::string thrown(const std::string & breakup, uint32_t n_steps) {
    const std::string keys = "coupling = \"two-way\"\nweight = " + number(WEIGHT) + "\ndiameter = 150e-6\nvelocity = " +
                             vector3(120.0, -40.0, 10.0) + "\ndeposition_width = 0.02\n[particles.lattice]\nlo = " +
                             vector3(0.007, 0.011, 0.013) + "\nhi = " + vector3(0.093, 0.087, 0.041) +
                             "\nn = " + (N_DIM == 3 ? "[5, 4, 2]" : "[5, 4]") + "\n";
    return box(0.1, 0.0, run(n_steps, 2e-6), keys, breakup);
}

/** @brief The breakup keys of each case of thrown(): TAB, KH-RT, and KH-RT with flash breakup of superheated droplets. */
const std::vector<std::pair<std::string, std::string>> CASES = {
    {"tab", "model = \"tab\"\nseed = 7\n"},
    {"kh_rt", "model = \"kh_rt\"\n"},
    {"flash", "model = \"kh_rt\"\nflash = \"senda\"\n"},
};

std::string thrown(const std::pair<std::string, std::string> & c, uint32_t n_steps) {
    const std::string text = thrown(c.second, n_steps);
    return c.first == "flash" ? superheated(text, P_FLASH, T_FLASH) : text;
}

/** @brief Mass, momentum and energy of gas and droplets, on all ranks (collective). */
std::array<double, N_DIM + 2> totals(Solver & solver) {
    solver.copy_device_to_host();
    const Mesh & mesh = *solver.get_mesh();
    std::array<double, N_DIM + 2> t{};
    for (uint32_t c = 0; c < mesh.n_owned(); c++) {
        const double V = static_cast<double>(mesh.h_cell_measure(c));
        for (uint32_t i = 0; i < N_DIM + 2; i++) t[i] += V * static_cast<double>(solver.h_conservatives(c, i));
    }
    if (solver.is_distributed()) comm::allreduce(std::span<double>(t), comm::Op::SUM);
    // The droplets' energy is that of the vapor they would give the gas: the gas's total energy references it
    const chemistry::Mechanism mech = chemistry::read_mechanism(MECHANISM);
    const auto thermo = chemistry::make_thermo_table<Kokkos::HostSpace>(mech);
    uint32_t k_v = 0;
    while (mech.species[k_v].name != "H2O") k_v++;
    const double h_ref = chemistry::GAS_CONSTANT * T_B * thermo.inv_W(k_v) *
                             thermo.h_RT(k_v, decltype(thermo)::powers(T_B)) - L_B;
    for (const auto & r : solver.get_particles()->gather()) {
        double v2 = 0.0;
        for (size_t d = 0; d < N_DIM; d++) {
            t[1 + d] += r.w * r.m * r.v[d];
            v2 += r.v[d] * r.v[d];
        }
        t[0] += r.w * r.m;
        t[N_DIM + 1] += r.w * r.m * (h_ref + CP_L * (r.T - T_B) + 0.5 * v2);
    }
    return t;
}

} // namespace

TEST(BreakupTest, BrokenUpParcelsConserveMassMomentumAndEnergyToRoundOff) {
    SKIP_IN_SINGLE_PRECISION("compares totals at double-precision round-off");
    for (const auto & c : CASES) {
        const char * model = c.first.c_str();
        const std::string input = thrown(c, 150);
        Solver start;
        start.init(parse_toml(input));
        const auto before = totals(start);
        Solver solver;
        solver.init(parse_toml(input));
        solver.run();
        const auto after = totals(solver);
        std::array<double, N_DIM + 2> scale;
        scale.fill(before[0]);
        for (size_t i = 0; i < N_DIM; i++) scale[1 + i] = 100.0 * before[0];
        scale[N_DIM + 1] = std::abs(before[N_DIM + 1]);
        for (size_t i = 0; i < before.size(); i++) {
            EXPECT_NEAR(after[i], before[i], 1e-13 * scale[i]) << model << ", total " << i;
        }
        uint64_t broken = 0;
        for (const auto & r : solver.get_particles()->gather()) broken += r.w != WEIGHT ? 1u : 0u;
        EXPECT_GT(broken, 0u) << model;
    }
}

TEST(BreakupTest, BrokenUpDropletsAreBitwiseIndependentOfRanksAndStepGraphs) {
    for (const auto & c : CASES) {
        const char * model = c.first.c_str();
        const std::string text = thrown(c, 120);
        Solver serial;
        serial.set_distributed(false);
        serial.init(parse_toml(text));
        serial.run();
        const std::vector<particles::Record> expected = serial.get_particles()->gather();
        uint64_t broken = 0;
        for (const auto & r : expected) broken += r.w != WEIGHT ? 1u : 0u;
        ASSERT_GT(broken, 0u) << model;
        auto check = [&](const Solver & s) {
            const std::vector<particles::Record> records = s.get_particles()->gather();
            ASSERT_EQ(records.size(), expected.size());
            for (size_t k = 0; k < records.size(); k++) {
                EXPECT_EQ(records[k].x, expected[k].x) << model << " droplet " << k;
                EXPECT_EQ(records[k].v, expected[k].v) << model << " droplet " << k;
                EXPECT_EQ(records[k].m, expected[k].m) << model << " droplet " << k;
                EXPECT_EQ(records[k].w, expected[k].w) << model << " droplet " << k;
            }
        };
        if (comm::size() == 1) {
            expect_matches_serial_with_and_without_step_graphs(text, check);
        } else {
            expect_matches_serial(text, check);
        }
    }
}

TEST(BreakupTest, RejectedStepsBreakNoDropletUp) {
    // Error-controlled steps, some rejected: the device's step path, which takes a rejected step again in the next
    // launch, breaks droplets up after accepted steps only, as the host's path, which retries them in place, does
    for (const auto & c : CASES) {
        const char * model = c.first.c_str();
        std::string text = thrown(c, 60);
        text.replace(text.find("\"SSPRK3\""), 8, "\"RDPK3Sp35\"");
        // A first step at an acoustic CFL number near 11, rejected for its truncation error alone: in both precisions
        // its estimate is some fifty times the threshold. Round-off in the still air's pressure fluxes puts estimates
        // of order one into single precision's momentum at a tolerance of 1e-7, which would leave rejections to chance
        text += "[numerics.error_control]\ntolerance = 1e-5\n";
        const size_t dt = text.find("dt = ");
        text.replace(dt, text.find('\n', dt) - dt, "dt = 4e-4");
        std::vector<particles::Record> runs[2];
        for (const bool device : {false, true}) {
            std::string input = text;
            if (!device) input.insert(input.find("[run]\n") + 6, "step_queue = 0\n");
            Solver solver;
            solver.set_distributed(false);
            solver.init(parse_toml(input));
            solver.run();
            ASSERT_GT(solver.get_rejected_steps(), 0u) << model;
            EXPECT_EQ(solver.device_steps_unsupported().empty(), device) << solver.device_steps_unsupported();
            runs[device] = solver.get_particles()->gather();
        }
        ASSERT_EQ(runs[0].size(), runs[1].size());
        for (size_t k = 0; k < runs[0].size(); k++) {
            EXPECT_EQ(runs[1][k].m, runs[0][k].m) << model << " droplet " << k;
            EXPECT_EQ(runs[1][k].w, runs[0][k].w) << model << " droplet " << k;
        }
        uint64_t broken = 0;
        for (const auto & r : runs[0]) broken += r.w != WEIGHT ? 1u : 0u;
        EXPECT_GT(broken, 0u) << model;
    }
}

TEST(BreakupTest, RestartedBreakupContinuesExactly) {
    // TAB's distortion and KH-RT's growth time continue from the file
    for (const auto & c : CASES) {
        const char * model = c.first.c_str();
        const std::string dir = (rank_scratch_dir() / (std::string("breakup_restart_") + model)).string();
        const std::string writer = "[[write_data]]\nprefix = \"" + dir + "/restart\"\nformat = \"restart\"\ninterval = 6\n";
        const auto input = [&](uint32_t n_steps, const std::string & init, const std::string & extra) {
            std::string text = thrown(c, n_steps) + extra;
            if (!init.empty()) {
                const size_t at = text.find("[initialize]");
                text.replace(at, text.find("[numerics]") - at, "[initialize]\n" + init);
            }
            return text;
        };
        Solver straight;
        straight.set_distributed(false);
        straight.init(parse_toml(input(60, "", "")));
        straight.run();
        Solver first;
        first.set_distributed(false);
        first.init(parse_toml(input(6, "", writer)));
        first.run();
        Solver second;
        second.set_distributed(false);
        second.init(parse_toml(input(60, "type = \"restart\"\nfile = \"" + dir + "/restart_000006.restart\"\n", "")));
        second.run();
        const auto expected = straight.get_particles()->gather(), records = second.get_particles()->gather();
        ASSERT_EQ(records.size(), expected.size());
        const auto early = first.get_particles()->gather();
        uint64_t broken_late = expected.size() - early.size();
        for (size_t k = 0; k < records.size(); k++) {
            EXPECT_EQ(records[k].id, expected[k].id) << model << " droplet " << k;
            EXPECT_EQ(records[k].x, expected[k].x) << model << " droplet " << k;
            EXPECT_EQ(records[k].m, expected[k].m) << model << " droplet " << k;
            EXPECT_EQ(records[k].w, expected[k].w) << model << " droplet " << k;
            if (k < early.size()) broken_late += expected[k].w != early[k].w ? 1u : 0u;
        }
        EXPECT_GT(broken_late, 0u) << model << ": no droplet broke up after the restart";
    }
}

TEST(BreakupTest, UnsupportedInputIsRefusedNamingTheKey) {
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
    const auto with = [](const std::string & breakup) { return in_stream(200e-6, 100.0, run(1, 1e-6), breakup); };
    expect_error(with("seed = 1\n"), "particles.breakup.model");
    expect_error(with("model = \"wave\"\n"), "particles.breakup.model");
    expect_error(with("model = \"kh_rt\"\nB1 = -1.0\n"), "particles.breakup.B1");
    expect_error(with("model = \"tab\"\nB0 = 0.61\n"), "particles.breakup.B0");
    expect_error(with("model = \"kh_rt\"\nshed_fraction = 1.0\n"), "particles.breakup.shed_fraction");
    expect_error(with("flash = \"boil\"\n"), "particles.breakup.flash");
    expect_error(with("flash = \"senda\"\nvoid_fraction = 1.0\n"), "particles.breakup.void_fraction");
    expect_error(with("model = \"tab\"\nvoid_fraction = 0.5\n"), "particles.breakup.void_fraction");
    std::string no_tension = with("model = \"tab\"\n");
    no_tension.erase(no_tension.find("surface_tension"), no_tension.find('\n', no_tension.find("surface_tension")) -
                                                             no_tension.find("surface_tension") + 1);
    expect_error(no_tension, "particles.breakup");
}

TEST(BreakupTest, ChildParcelsBeyondTheCapacityStopTheRun) {
    // As many slots as parcels: the first child parcel has no slot, and the run says to raise the capacity
    std::string text = thrown("model = \"kh_rt\"\n", 150);
    text.insert(text.find("[particles]\n") + 12, N_DIM == 3 ? "capacity = 40\n" : "capacity = 20\n");
    Solver solver;
    solver.set_distributed(false);
    solver.init(parse_toml(text));
    try {
        solver.run();
        ADD_FAILURE() << "no error";
    } catch (const std::exception & e) {
        EXPECT_NE(std::string(e.what()).find("capacity"), std::string::npos) << e.what();
    }
}
