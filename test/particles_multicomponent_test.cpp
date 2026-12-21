/**
 * @file particles_multicomponent_test.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Tests of droplets of several components: a liquid split into two
 *        identical components evaporates as the single liquid does,
 *        closed-box conservation of every species, momentum and energy,
 *        preferential evaporation, bitwise independence of the rank count,
 *        step graphs and restarts, input errors, and a heptane-decane droplet
 *        against the measurements of Bouaziz et al. (2001).
 * @version 0.1
 * @date 2026-12-17
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <span>
#include <sstream>
#include <string>
#include <vector>

#include "comm.h"
#include "data_paths.h"
#include "mechanism.h"
#include "mpi_compare.h"
#include "particles.h"
#include "scratch.h"
#include "solver.h"
#include "test_fixtures.h"
#include "thermo.h"

namespace {

const std::string MECHANISM = source_dir() + "/mechanisms/heptane_decane_air.yaml";

std::string number(double x) {
    std::ostringstream s;
    s.precision(17);
    s << x;
    return s.str();
}

std::string vector3(double x, double y, double z) {
    return "[" + number(x) + ", " + number(y) + (N_DIM == 3 ? ", " + number(z) : std::string()) + "]";
}

/** @brief A liquid of constant properties near its boiling point at one atmosphere. */
struct Constant {
    const char * species;
    double density, specific_heat, latent_heat, boiling_temperature, critical_temperature, critical_pressure;
};
constexpr Constant HEPTANE{"NC7H16", 614.0, 2500.0, 317000.0, 371.6, 540.2, 2.74e6};
constexpr Constant DECANE{"NC10H22", 603.0, 2600.0, 276000.0, 447.3, 617.7, 2.11e6};

std::string properties(const Constant & l) {
    return "species = \"" + std::string(l.species) + "\"\ndensity = " + number(l.density) + "\nspecific_heat = " +
           number(l.specific_heat) + "\nlatent_heat = " + number(l.latent_heat) + "\nboiling_temperature = " +
           number(l.boiling_temperature) + "\ncritical_temperature = " + number(l.critical_temperature) +
           "\ncritical_pressure = " + number(l.critical_pressure) + "\n";
}

/** @brief [[particles.liquid]] of heptane at mass fraction Y and decane. */
std::string heptane_decane(double Y = 0.75) {
    return "[[particles.liquid]]\n" + properties(HEPTANE) + "mass_fraction = " + number(Y) + "\n[[particles.liquid]]\n" +
           properties(DECANE) + "mass_fraction = " + number(1.0 - Y) + "\n";
}

constexpr double WEIGHT = 2e5;

/**
 * @brief Droplets of diameter d0 thrown through a Taylor-Green flow of a periodic box of 10 cm, in a two-way
 *        coupled closed system of air between 600 and 1400 K (mechanism), with the given [particles] keys and liquid.
 */
std::string thrown(double d0, uint32_t n_steps, const std::string & extra, const std::string & liquid,
                   const std::string & mechanism = MECHANISM) {
    std::ostringstream s;
    s.precision(17);
    s << "[run]\nn_steps = " << n_steps << "\ndt = 5e-6\n[mesh]\ntype = \"cartesian\"\nNx = 8\nNy = 8\nLx = 0.1\nLy = 0.1\n";
    if (N_DIM == 3) s << "Nz = 4\nLz = 0.05\n";
    s << periodic_sides(N_DIM == 3 ? "xyz" : "xy") << "[initialize]\ntype = \"analytical\"\np = \"101325\"\n"
      << "T = \"1000 + 400 * sin(2 * pi * x / 0.1)\"\nu = [\"5 * sin(2 * pi * x / 0.1) * cos(2 * pi * y / 0.1)\", "
      << "\"-5 * cos(2 * pi * x / 0.1) * sin(2 * pi * y / 0.1)\"" << (N_DIM == 3 ? ", \"0.0\"]" : "]")
      << "\nX = { O2 = 0.21, N2 = 0.79 }\n[numerics]\nriemann_solver = \"HLLC\"\ntime_integrator = \"SSPRK3\"\n"
      << "[numerics.face_reconstruction]\ntype = \"MUSCL\"\n[physics]\ntype = \"navier_stokes\"\ngas = \"mixture\"\n"
      << "mechanism = \"" << mechanism << "\"\ntransport = \"mixture_averaged\"\n[output]\ncheck_interval = 1000000\n"
      << "[particles]\ntype = \"droplet\"\ncoupling = \"two-way\"\nweight = " << WEIGHT << "\ndiameter = " << d0
      << "\ntemperature = 320.0\nvelocity = " << vector3(9.0, -4.0, 2.0) << "\n" << extra << "[particles.lattice]\nlo = "
      << vector3(0.007, 0.011, 0.013) << "\nhi = " << vector3(0.093, 0.087, 0.041)
      << "\nn = " << (N_DIM == 3 ? "[5, 4, 2]" : "[5, 4]") << "\n" << liquid;
    return s.str();
}

/** @brief The gas thermodynamics of a mechanism on the host, and species indices by name. */
struct Gas {
    chemistry::Mechanism mech;
    chemistry::ThermoTable<Kokkos::HostSpace> thermo;
    explicit Gas(const std::string & file = MECHANISM)
        : mech(chemistry::read_mechanism(file)), thermo(chemistry::make_thermo_table<Kokkos::HostSpace>(mech)) {}
    uint32_t index(const std::string & name) const {
        const auto names = mech.species_names();
        return static_cast<uint32_t>(std::find(names.begin(), names.end(), name) - names.begin());
    }
    double h(uint32_t k, double T) const {
        return chemistry::GAS_CONSTANT * T * thermo.inv_W(k) * thermo.h_RT(k, decltype(thermo)::powers(T));
    }
};

/**
 * @brief Totals of gas and droplets of thrown(), on all ranks (collective): mass, heptane, decane (vapor and liquid),
 *        momentum and energy.
 */
std::array<double, N_DIM + 5> totals(Solver & solver) {
    solver.copy_device_to_host();
    const Mesh & mesh = *solver.get_mesh();
    const Gas gas;
    const uint32_t k7 = gas.index("NC7H16"), k10 = gas.index("NC10H22");
    std::array<double, N_DIM + 5> t{};
    for (uint32_t c = 0; c < mesh.n_owned(); c++) {
        const double V = static_cast<double>(mesh.h_cell_measure(c));
        t[0] += V * static_cast<double>(solver.h_conservatives(c, 0));
        t[1] += V * static_cast<double>(solver.h_species(c, k7));
        t[2] += V * static_cast<double>(solver.h_species(c, k10));
        for (uint32_t i = 0; i <= N_DIM; i++) t[3 + i] += V * static_cast<double>(solver.h_conservatives(c, 1 + i));
    }
    if (solver.is_distributed()) comm::allreduce(std::span<double>(t), comm::Op::SUM);
    const Constant liquids[2] = {HEPTANE, DECANE};
    const uint32_t vapors[2] = {k7, k10};
    for (const auto & r : solver.get_particles()->gather()) {
        double v2 = 0.0;
        for (size_t d = 0; d < N_DIM; d++) {
            t[3 + d] += WEIGHT * r.m * r.v[d];
            v2 += r.v[d] * r.v[d];
        }
        t[0] += WEIGHT * r.m;
        t[N_DIM + 3] += WEIGHT * 0.5 * r.m * v2;
        for (size_t k = 0; k < 2; k++) {
            const Constant & l = liquids[k];
            const double h_ref = gas.h(vapors[k], l.boiling_temperature) - l.latent_heat;
            t[1 + k] += WEIGHT * r.masses[k];
            t[N_DIM + 3] += WEIGHT * r.masses[k] * (h_ref + l.specific_heat * (r.T - l.boiling_temperature));
        }
    }
    return t;
}

/** @brief The heptane fraction of the droplets' liquid. */
double heptane_fraction(const Solver & solver) {
    double m = 0.0, m7 = 0.0;
    for (const auto & r : solver.get_particles()->gather()) {
        m += r.m;
        m7 += r.masses[0];
    }
    return m7 / m;
}

} // namespace

TEST(MulticomponentDropletTest, ClosedBoxConservesEverySpeciesMomentumAndEnergyToRoundOff) {
    // Large droplets evaporate in part, preferentially their heptane; most small ones entirely within the run
    SKIP_IN_SINGLE_PRECISION("compares totals at double-precision round-off");
    for (const double d0 : {40e-6, 6e-6}) {
        for (const char * width : {"0.0", "0.02"}) {
            const std::string input = thrown(d0, 200, std::string("deposition_width = ") + width + "\n", heptane_decane());
            Solver start;
            start.init(parse_toml(input));
            const auto before = totals(start);
            Solver solver;
            solver.init(parse_toml(input));
            solver.run();
            const auto after = totals(solver);
            std::array<double, N_DIM + 5> scale;
            scale.fill(before[0]);
            for (size_t i = 0; i < N_DIM; i++) scale[3 + i] = 10.0 * before[0];
            scale[N_DIM + 3] = std::abs(before[N_DIM + 3]);
            for (size_t i = 0; i < before.size(); i++) {
                EXPECT_NEAR(after[i], before[i], 1e-13 * scale[i]) << "d0 " << d0 << ", width " << width << ", total " << i;
            }
            const auto liquid = [](const Solver & s, size_t k) {
                double m = 0.0;
                for (const auto & r : s.get_particles()->gather()) m += WEIGHT * r.masses[k];
                return m;
            };
            for (size_t k = 0; k < 2; k++) {
                const double vapor_before = before[1 + k] - liquid(start, k), vapor_after = after[1 + k] - liquid(solver, k);
                EXPECT_GT(vapor_after, vapor_before) << "d0 " << d0 << ", component " << k;
            }
            if (d0 > 1e-5) {
                EXPECT_LT(heptane_fraction(solver), 0.75 - 0.03) << "the more volatile heptane leaves first";
            } else {
                EXPECT_GT(solver.get_particles()->evaporated(), 0u);
            }
        }
    }
}

TEST(MulticomponentDropletTest, CoupledDropletsAreBitwiseIndependentOfRanksAndStepGraphs) {
    const std::string input = thrown(8e-6, 60, "deposition_width = 0.02\n", heptane_decane());
    Solver serial;
    serial.set_distributed(false);
    serial.init(parse_toml(input));
    serial.run();
    const std::vector<particles::Record> expected = serial.get_particles()->gather();
    ASSERT_GT(expected.size(), 0u);
    ASSERT_GT(serial.get_particles()->evaporated(), 0u);
    auto check = [&](const Solver & s) {
        const std::vector<particles::Record> records = s.get_particles()->gather();
        ASSERT_EQ(records.size(), expected.size());
        for (size_t k = 0; k < records.size(); k++) {
            EXPECT_EQ(records[k].x, expected[k].x) << "droplet " << k;
            EXPECT_EQ(records[k].v, expected[k].v) << "droplet " << k;
            EXPECT_EQ(records[k].T, expected[k].T) << "droplet " << k;
            EXPECT_EQ(records[k].m, expected[k].m) << "droplet " << k;
            EXPECT_EQ(records[k].masses, expected[k].masses) << "droplet " << k;
        }
        EXPECT_EQ(s.get_particles()->evaporated(), serial.get_particles()->evaporated());
    };
    if (comm::size() == 1) {
        expect_matches_serial_with_and_without_step_graphs(input, check);
    } else {
        expect_matches_serial(input, check);
    }
}

TEST(MulticomponentDropletTest, RestartedDropletsContinueExactly) {
    const std::string dir = (rank_scratch_dir() / "multicomponent_restart").string();
    const std::string writer = "[[write_data]]\nprefix = \"" + dir + "/restart\"\nformat = \"restart\"\ninterval = 30\n";
    const auto input = [&](uint32_t n_steps, const std::string & init, const std::string & extra) {
        std::string text = thrown(8e-6, n_steps, "deposition_width = 0.02\n", heptane_decane()) + extra;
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
    first.init(parse_toml(input(30, "", writer)));
    first.run();
    Solver second;
    second.set_distributed(false);
    second.init(parse_toml(input(60, "type = \"restart\"\nfile = \"" + dir + "/restart_000030.restart\"\n", "")));
    second.run();
    const std::vector<particles::Record> expected = straight.get_particles()->gather(),
                                         records = second.get_particles()->gather();
    ASSERT_GT(expected.size(), 0u);
    ASSERT_EQ(records.size(), expected.size());
    for (size_t k = 0; k < records.size(); k++) {
        EXPECT_EQ(records[k].x, expected[k].x) << "droplet " << k;
        EXPECT_EQ(records[k].T, expected[k].T) << "droplet " << k;
        EXPECT_EQ(records[k].m, expected[k].m) << "droplet " << k;
        EXPECT_EQ(records[k].masses, expected[k].masses) << "droplet " << k;
    }
    EXPECT_EQ(totals(second), totals(straight));
}

namespace {

/** @brief The air and heptane of MECHANISM, with a copy of heptane named HEPTANE2: two components of one liquid. */
std::string split_mechanism() {
    std::ifstream in(MECHANISM);
    std::stringstream text;
    text << in.rdbuf();
    std::string s = text.str();
    s.replace(s.find("species: [NC7H16, NC10H22, N2, O2]"), 34, "species: [NC7H16, HEPTANE2, N2, O2]");
    const size_t at = s.find("  - name: NC7H16"), end = s.find("  - name: NC10H22");
    std::string copy = s.substr(at, end - at);
    copy.replace(copy.find("NC7H16"), 6, "HEPTANE2");
    s.replace(end, s.find("  - name: N2") - end, copy);
    const std::string file = (rank_scratch_dir() / "split_heptane.yaml").string();
    std::ofstream(file) << s;
    return file;
}

} // namespace

namespace {

/** @brief The evaporation of a droplet of drop at rest of diameter d0 and temperature Tp in air of 1000 K at pressure p. */
struct Rates {
    double mdot, Q, latent, first;  // first: the rate of component 0
};

Rates rates_at(const particles::Droplet & drop, const std::vector<double> & Y_air, const double d0, const double Tp,
               const std::array<double, 2> & Yl, const double p = 101325.0) {
    const uint32_t n_species = drop.gas.n_species;
    Kokkos::View<rtype *> gas_Y("air", n_species);
    Kokkos::View<double *> work("work", n_species), out("out", 4);
    auto h = Kokkos::create_mirror_view(gas_Y);
    for (uint32_t k = 0; k < n_species; k++) h(k) = static_cast<rtype>(Y_air[k]);
    Kokkos::deep_copy(gas_Y, h);
    const double Y0 = Yl[0], Y1 = Yl[1];
    Kokkos::parallel_for("droplet_rates", Kokkos::RangePolicy<>(0, 1), KOKKOS_LAMBDA(const int) {
        rtype W[N_CONSERVATIVE] = {}, G[N_CONSERVATIVE * N_DIM] = {}, x[N_DIM] = {}, v[N_DIM] = {};
        const particles::GasFractions y{gas_Y.data()};
        W[0] = static_cast<rtype>(p / (drop.gas.thermo.gas_constant(y) * 1000.0));
        W[N_DIM + 1] = static_cast<rtype>(p);
        const double Ys[particles::MAX_COMPONENTS] = {Y0, Y1};
        particles::Vapors vapors{};
        const bool mixed = drop.multicomponent();
        const double M = mixed ? drop.mass_of(d0, Tp, Ys) : drop.mass_of(d0, Tp);
        const particles::Transfer t = mixed ? drop.transfer_mixture(W, G, gas_Y.data(), x, v, Tp, M, Ys, work.data(), vapors)
                                            : drop.transfer(W, G, gas_Y.data(), x, v, Tp, M, work.data());
        out(0) = t.mdot;
        out(1) = t.Q;
        out(2) = t.latent;
        out(3) = vapors.mdot[0];
    });
    const auto r = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
    return {r(0), r(1), r(2), r(3)};
}

} // namespace

TEST(MulticomponentDropletTest, ALiquidSplitIntoTwoIdenticalComponentsEvaporatesAsOne) {
    // Boiling does not depend on the vapors' diffusivities, so there the split liquid is the single one to round-off.
    // Below boiling each half of the vapor also diffuses through the other in the mixture-averaged diffusivities, a
    // difference that vanishes linearly with the vapor's fraction at the surface
    SKIP_IN_SINGLE_PRECISION("compares rates at double-precision round-off");
    const std::string mechanism = split_mechanism();
    Constant second = HEPTANE;
    second.species = "HEPTANE2";
    const std::string split = "[[particles.liquid]]\n" + properties(HEPTANE) + "mass_fraction = 0.3\n"
                              "[[particles.liquid]]\n" + properties(second) + "mass_fraction = 0.7\n";
    const std::string single = "[particles.liquid]\n" + properties(HEPTANE);
    const Gas gas(mechanism);
    std::vector<double> Y(4, 0.0);
    Y[gas.index("O2")] = 0.233;
    Y[gas.index("N2")] = 0.767;
    for (const char * model : {"abramzon_sirignano", "d2_law"}) {
        const std::string extra = std::string("evaporation = \"") + model + "\"\n";
        Solver one, two;
        one.set_distributed(false);
        two.set_distributed(false);
        one.init(parse_toml(thrown(20e-6, 1, extra, single, mechanism)));
        two.init(parse_toml(thrown(20e-6, 1, extra, split, mechanism)));
        const particles::Droplet & a = one.get_particles()->get_droplet();
        const particles::Droplet & b = two.get_particles()->get_droplet();
        for (const double Tp : {HEPTANE.boiling_temperature + 1.0, HEPTANE.boiling_temperature + 20.0}) {
            const Rates s = rates_at(a, Y, 20e-6, Tp, {1.0, 0.0}), m = rates_at(b, Y, 20e-6, Tp, {0.3, 0.7});
            EXPECT_GT(s.mdot, 0.0);
            EXPECT_NEAR(m.mdot, s.mdot, 1e-11 * s.mdot) << model << " at " << Tp;
            EXPECT_NEAR(m.Q, s.Q, 1e-11 * std::abs(s.Q)) << model << " at " << Tp;
            EXPECT_NEAR(m.latent, s.latent, 1e-11 * s.latent) << model << " at " << Tp;
            EXPECT_NEAR(m.first, 0.3 * m.mdot, 1e-11 * s.mdot) << model << " at " << Tp;
        }
        // The vapor's fraction at the surface falls with the pressure, at one film temperature
        double before = 0.0;
        for (const double p : {1e6, 1e7, 1e8}) {
            const double Tp = 300.0;
            const Rates one_rate = rates_at(a, Y, 20e-6, Tp, {1.0, 0.0}, p), m = rates_at(b, Y, 20e-6, Tp, {0.3, 0.7}, p);
            const double error = std::max(std::abs(m.mdot / one_rate.mdot - 1.0), std::abs(m.first / m.mdot / 0.3 - 1.0));
            const double ratio = error / (a.liquid.saturation_pressure(Tp) / p);
            EXPECT_LT(ratio, 1.0) << model << " at " << p;
            if (before > 0.0) EXPECT_NEAR(ratio / before, 1.0, 0.1) << model << " at " << p;
            before = ratio;
        }
    }
}

TEST(MulticomponentDropletTest, AListOfOneComponentIsThatLiquidBitForBit) {
    const std::string listed = "[[particles.liquid]]\n" + properties(HEPTANE) + "mass_fraction = 1.0\n";
    const std::string table = "[particles.liquid]\n" + properties(HEPTANE);
    Solver a, b;
    a.set_distributed(false);
    b.set_distributed(false);
    a.init(parse_toml(thrown(8e-6, 40, "", table)));
    b.init(parse_toml(thrown(8e-6, 40, "", listed)));
    a.run();
    b.run();
    const auto ra = a.get_particles()->gather(), rb = b.get_particles()->gather();
    ASSERT_GT(ra.size(), 0u);
    ASSERT_EQ(ra.size(), rb.size());
    for (size_t k = 0; k < ra.size(); k++) {
        EXPECT_EQ(ra[k].x, rb[k].x);
        EXPECT_EQ(ra[k].T, rb[k].T);
        EXPECT_EQ(ra[k].m, rb[k].m);
        EXPECT_TRUE(rb[k].masses.empty());
    }
    a.copy_device_to_host();
    b.copy_device_to_host();
    const uint32_t vapor = Gas().index("NC7H16");
    for (uint32_t c = 0; c < a.get_mesh()->n_owned(); c++) {
        for (uint32_t i = 0; i < N_CONSERVATIVE; i++) EXPECT_EQ(a.h_conservatives(c, i), b.h_conservatives(c, i));
        EXPECT_EQ(a.h_species(c, vapor), b.h_species(c, vapor));
    }
}

namespace {

std::string input_error(const std::string & input) {
    try {
        Solver solver;
        solver.set_distributed(false);
        solver.init(parse_toml(input));
    } catch (const InputError & e) {
        return e.what();
    }
    return "";
}

} // namespace

TEST(MulticomponentDropletTest, InputErrorsNameTheKey) {
    const auto expect = [](const std::string & error, const std::string & key, const std::string & words) {
        EXPECT_NE(error.find(key), std::string::npos) << error;
        EXPECT_NE(error.find(words), std::string::npos) << error;
    };
    std::string short_of_one = heptane_decane(0.7);
    short_of_one.replace(short_of_one.find("mass_fraction = 0.3"), 19, "mass_fraction = 0.2");
    expect(input_error(thrown(8e-6, 1, "", short_of_one)), "particles.liquid", "summing to");
    std::string twice = heptane_decane();
    twice.replace(twice.find("NC10H22"), 7, "NC7H16");
    expect(input_error(thrown(8e-6, 1, "", twice)), "particles.liquid[1].species", "component 0");
    expect(input_error(thrown(8e-6, 1, "", "[particles.liquid]\n" + properties(HEPTANE) + "mass_fraction = 1.0\n")),
           "particles.liquid.mass_fraction", "several");
    std::string many;
    for (int k = 0; k < 9; k++) many += "[[particles.liquid]]\n" + properties(HEPTANE) + "mass_fraction = 0.1\n";
    expect(input_error(thrown(8e-6, 1, "", many)), "particles.liquid", "1 to 8");
    std::string unfractioned = heptane_decane();
    unfractioned.erase(unfractioned.find("mass_fraction = 0.25"), 20);
    expect(input_error(thrown(8e-6, 1, "", unfractioned)), "particles.liquid[1].mass_fraction", "");
    expect(input_error(thrown(8e-6, 1, "", heptane_decane() + "[particles.breakup]\nmodel = \"tab\"\n")),
           "particles.breakup", "several components");
    // The names an expression may read: the components of this liquid only
    const auto unknown = [](const std::string & liquid) {
        try {
            Solver solver;
            solver.set_distributed(false);
            solver.init(parse_toml(thrown(8e-6, 1, "", liquid + "[[particles.quantities]]\nname = \"Q\"\nmax = \"U_P\"\n")));
        } catch (const std::exception & e) {
            return std::string(e.what());
        }
        return std::string();
    };
    expect(unknown(heptane_decane()), "SIGMA_P, Y_P_NC7H16, Y_P_NC10H22)", "U_P");
    expect(unknown("[particles.liquid]\n" + properties(HEPTANE)), "SIGMA_P)", "U_P");
}

#ifdef Mallard_HAS_COOLPROP

namespace {

/** @brief d^2, the liquid's heptane mass fraction and the temperature of a droplet held at rest, at sample times. */
struct Trace {
    std::vector<double> d2, heptane, T;
};

/**
 * @brief The droplet of drop's liquid, of diameter d0, temperature T0 and liquid mass fractions Yl0, held at rest in
 *        dry air (mass fractions Y) of temperature T and pressure p that flows past it at speed u, integrated by
 *        SSPRK3 in steps dt of the droplet's rates (the solver's, its momentum held at zero) to the sample times.
 */
Trace held(const particles::Droplet & drop, const std::vector<double> & Y, const double T, const double p, const double u,
           const double d0, const double T0, const std::vector<double> & Yl0, const double dt,
           const std::vector<double> & times) {
    const uint32_t n_species = drop.gas.n_species, n_samples = static_cast<uint32_t>(times.size());
    Kokkos::View<double *[3]> out("held_droplet", n_samples);
    Kokkos::View<rtype *> gas_Y("held_droplet_air", n_species);
    Kokkos::View<double *> work("held_droplet_work", n_species);
    Kokkos::View<double *> samples("held_droplet_times", n_samples);
    {
        auto h = Kokkos::create_mirror_view(gas_Y);
        for (uint32_t k = 0; k < n_species; k++) h(k) = static_cast<rtype>(Y[k]);
        Kokkos::deep_copy(gas_Y, h);
        auto t = Kokkos::create_mirror_view(samples);
        for (uint32_t k = 0; k < n_samples; k++) t(k) = times[k];
        Kokkos::deep_copy(samples, t);
    }
    double Yl[particles::MAX_COMPONENTS] = {};
    for (size_t k = 0; k < Yl0.size(); k++) Yl[k] = Yl0[k];
    const double M0 = drop.mass_of(d0, T0, Yl);
    constexpr uint32_t W_SIZE = N_CONSERVATIVE, MAX = particles::Droplet::MAX_VALUES;
    Kokkos::parallel_for("held_droplet", Kokkos::RangePolicy<>(0, 1), KOKKOS_LAMBDA(const int) {
        rtype W[W_SIZE] = {}, G[N_CONSERVATIVE * N_DIM] = {}, x[N_DIM] = {}, v[N_DIM] = {};
        double gas_rho = 0.0;
        {
            double inv = 0.0;
            for (uint32_t k = 0; k < n_species; k++) inv += static_cast<double>(gas_Y(k)) * drop.gas.thermo.inv_W(k);
            gas_rho = p / (chemistry::GAS_CONSTANT * inv * T);
        }
        W[0] = static_cast<rtype>(gas_rho);
        W[1] = static_cast<rtype>(u);
        W[N_DIM + 1] = static_cast<rtype>(p);
        double Ys[particles::MAX_COMPONENTS];
        for (uint32_t k = 0; k < particles::MAX_COMPONENTS; k++) Ys[k] = Yl[k];
        rtype y0[MAX], y1[MAX], rate[N_DIM + MAX], start[particles::Droplet::MAX_START];
        drop.values(M0, Ys, v, T0, y0);
        const uint32_t n = drop.n_values();
        const auto stage = [&](const rtype * y, const bool first, rtype * r) {
            drop.rates(W, G, gas_Y.data(), x, y, static_cast<rtype>(dt), first, start, r, work.data());
            FOR_I_DIM r[N_DIM + particles::Droplet::MOMENTUM + i] = 0.0_r;
        };
        double t = 0.0;
        uint32_t next = 0;
        while (next < n_samples) {
            if (t >= samples(next) - 0.5 * dt) {
                const double Tp = drop.temperature(y0);
                const double d = drop.diameter(y0, Tp);
                double Yc[particles::MAX_COMPONENTS];
                drop.composition(y0, Yc);
                out(next, 0) = d * d;
                out(next, 1) = Yc[0];
                out(next, 2) = Tp;
                next++;
                continue;
            }
            if (!(static_cast<double>(y0[particles::Droplet::MASS]) > drop.minimum_mass)) {
                for (; next < n_samples; next++) out(next, 0) = out(next, 1) = out(next, 2) = 0.0;
                break;
            }
            rtype y2[MAX];
            stage(y0, true, rate);
            for (uint32_t k = 0; k < n; k++) y1[k] = y0[k] + static_cast<rtype>(dt) * rate[N_DIM + k];
            stage(y1, false, rate);
            for (uint32_t k = 0; k < n; k++) {
                y2[k] = 0.75_r * y0[k] + 0.25_r * (y1[k] + static_cast<rtype>(dt) * rate[N_DIM + k]);
            }
            stage(y2, false, rate);
            for (uint32_t k = 0; k < n; k++) {
                y0[k] = y0[k] / 3.0_r + 2.0_r / 3.0_r * (y2[k] + static_cast<rtype>(dt) * rate[N_DIM + k]);
            }
            t += dt;
        }
    });
    auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
    Trace trace;
    for (uint32_t k = 0; k < n_samples; k++) {
        trace.d2.push_back(h(k, 0));
        trace.heptane.push_back(h(k, 1));
        trace.T.push_back(h(k, 2));
    }
    return trace;
}

} // namespace

TEST(MulticomponentDropletTest, HeptaneDecaneDropletFollowsTheMeasurementsOfBouazizEtAl) {
    // A suspended droplet of 75 % heptane, 25 % decane by mass, radius 0.54 mm at 294 K, in air at 348 K and one
    // atmosphere flowing past at 3.1 m/s: the measured r^2 and surface temperature of Bouaziz, Dgheim, Bresson and
    // Zeghmati (2001), the centers of their markers in Fig. 2 of Dgheim et al. (2020, arXiv:2004.14159), read from
    // the figure's vector paths. The well-mixed liquid follows them, the heptane leaving first
    SKIP_IN_SINGLE_PRECISION("integrates 15 s of a droplet in double precision");
    const std::vector<double> t = {0.7093, 2.4840, 3.4639, 4.6356, 5.7045, 6.7735, 7.4861,
                                   8.5687, 9.6377, 10.7067, 11.7755, 12.4883, 13.5641, 14.9961};
    const std::vector<double> r2 = {2.7509e-3, 2.1210e-3, 2.0007e-3, 1.5013e-3, 1.3708e-3, 1.2506e-3, 1.1201e-3,
                                    1.0019e-3, 8.7550e-4, 7.5114e-4, 6.8795e-4, 5.0041e-4, 4.0053e-4, 3.5160e-4};  // cm^2
    const std::vector<double> Ts = {299.01, 306.67, 310.02, 314.68, 321.35, 325.34, 326.68,
                                    332.01, 329.36, 331.02, 330.03, 330.03, 329.01, 330.03};  // K
    const std::string liquid = "[[particles.liquid]]\nspecies = \"NC7H16\"\nfluid = \"n-heptane\"\nmass_fraction = 0.75\n"
                               "[[particles.liquid]]\nspecies = \"NC10H22\"\nfluid = \"n-decane\"\nmass_fraction = 0.25\n";
    Solver solver;
    solver.set_distributed(false);
    solver.init(parse_toml(thrown(1.08e-3, 1, "minimum_diameter = 1e-5\n", liquid)));
    const particles::Droplet & drop = solver.get_particles()->get_droplet();
    const Gas gas;
    std::vector<double> Y(drop.gas.n_species, 0.0);
    const double W_O2 = 1.0 / gas.thermo.inv_W(gas.index("O2")), W_N2 = 1.0 / gas.thermo.inv_W(gas.index("N2"));
    Y[gas.index("O2")] = 0.21 * W_O2 / (0.21 * W_O2 + 0.79 * W_N2);
    Y[gas.index("N2")] = 1.0 - Y[gas.index("O2")];
    const Trace trace = held(drop, Y, 348.0, 101325.0, 3.1, 1.08e-3, 294.0, {0.75, 0.25}, 1e-3, t);
    // The curves of tools/docs/multicomponent_droplet.py
    if (const char * path = std::getenv("MALLARD_DROPLET_CURVE")) {
        std::vector<double> fine;
        for (int k = 0; k <= 160; k++) fine.push_back(0.1 * k);
        const Trace curve = held(drop, Y, 348.0, 101325.0, 3.1, 1.08e-3, 294.0, {0.75, 0.25}, 1e-3, fine);
        std::ofstream file(path);
        file.precision(10);
        file << "t,d2,heptane,T\n";
        for (size_t k = 0; k < fine.size(); k++) {
            file << fine[k] << "," << curve.d2[k] << "," << curve.heptane[k] << "," << curve.T[k] << "\n";
        }
        file << "measured\n";
        for (size_t k = 0; k < t.size(); k++) file << t[k] << "," << r2[k] << "," << Ts[k] << "\n";
    }
    const double r0_2 = 0.054 * 0.054;
    double sum = 0.0, worst = 0.0, T_sum = 0.0, T_worst = 0.0;
    for (size_t k = 0; k < t.size(); k++) {
        const double model = 0.25 * trace.d2[k] * 1e4;  // r^2 in cm^2
        const double e = (model - r2[k]) / r0_2, eT = trace.T[k] - Ts[k];
        sum += e * e;
        worst = std::max(worst, std::abs(e));
        T_sum += eT * eT;
        T_worst = std::max(T_worst, std::abs(eT));
        std::printf("t %7.4f s: r^2/r0^2 %.4f (measured %.4f), T %.2f K (measured %.2f), heptane %.4f\n", t[k],
                    model / r0_2, r2[k] / r0_2, trace.T[k], Ts[k], trace.heptane[k]);
    }
    const double rms = std::sqrt(sum / static_cast<double>(t.size())), T_rms = std::sqrt(T_sum / static_cast<double>(t.size()));
    std::printf("r^2/r0^2 error: rms %.4f, largest %.4f; T error: rms %.2f K, largest %.2f K\n", rms, worst, T_rms, T_worst);
    EXPECT_LT(rms, 0.04);
    // Once the heptane has left, the droplet is at decane's wet-bulb temperature, 337.2 K by Cantera's properties; the
    // thermocouple read 330 K
    EXPECT_NEAR(trace.T.back(), 337.2, 0.5);
    EXPECT_LT(T_rms, 6.0);
    // Heptane leaves first: the liquid is nearly all decane by the end
    for (size_t k = 1; k < t.size(); k++) EXPECT_LT(trace.heptane[k], trace.heptane[k - 1]) << t[k];
    EXPECT_LT(trace.heptane.back(), 0.05);
}

#endif
