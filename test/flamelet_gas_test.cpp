/**
 * @file flamelet_gas_test.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief The flamelet gas: saghafian2015 thermodynamics against a quadrature
 *        of cv(T), device lookups of thermodynamics, transport and the progress
 *        source on a synthetic table with exact answers, and the host states.
 * @version 0.1
 * @date 2026-11-20
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include <gtest/gtest.h>
#include <Kokkos_Core.hpp>

#include <cmath>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "common.h"
#include "flamelet.h"

using flamelet::Table;

namespace {

/** @brief int_T0^T R / (gamma0 + a (T' - T0) - 1) dT' by composite Simpson. */
double cv_integral(const flamelet::Thermo & th, const double T) {
    const int n = 4000;
    const double h = (T - th.T0) / n;
    double sum = th.cv(th.T0) + th.cv(T);
    for (int i = 1; i < n; i++) sum += (i % 2 ? 4.0 : 2.0) * th.cv(th.T0 + i * h);
    return sum * h / 3.0;
}

// A table of the fpv / saghafian2015 contract whose fields are multilinear in (Z, SZ, LAMBDA), so that
// lookups reproduce them exactly anywhere in the table; C = C_MIN + LAMBDA (C_MAX - C_MIN) between bilinear bounds,
// C_MIN nonzero.
const std::vector<std::string> FIELDS = {"OMEGA_C", "RHO0",    "T0", "E0",    "R",
                                         "GAMMA0",  "A_GAMMA", "MU", "KAPPA", "CP"};
const std::vector<std::string> UNITS = {"kg m-3 s-1", "kg m-3", "K",    "J kg-1",    "J kg-1 K-1",
                                        "1",          "K-1",    "Pa s", "W m-1 K-1", "J kg-1 K-1"};

double C_min(const double Z, const double Sz) { return 0.01 + 0.02 * Z * (1.0 - Sz); }
double C_max(const double Z, const double Sz) { return (0.05 + 0.25 * Z) * (1.0 - 0.4 * Sz); }
double progress(const double Z, const double Sz, const double Lambda) {
    return C_min(Z, Sz) + Lambda * (C_max(Z, Sz) - C_min(Z, Sz));
}

double exact(const size_t f, const double Z, const double Sz, const double Lambda) {
    switch (f) {
        case 0: return 30.0 * Lambda * (1.0 + Z) * (1.0 - 0.5 * Sz) + 5.0 * Z;
        case 1: return 1.1 - 0.7 * Lambda + 0.2 * Z;
        case 2: return 320.0 + 1600.0 * Lambda * (1.0 - 0.3 * Sz) + 40.0 * Z;
        case 3: return -1.0e5 - 2.0e6 * Lambda * (1.0 - 0.2 * Sz) + 3.0e5 * Z;
        case 4: return 290.0 + 100.0 * Z - 10.0 * Lambda;
        case 5: return 1.38 - 0.08 * Lambda - 0.03 * Z;
        case 6: return -5.0e-5 * (1.0 + Lambda) + 1.0e-5 * Z * Sz;
        case 7: return 1.7e-5 * (1.0 + 2.0 * Lambda) * (1.0 + 0.2 * Z);
        case 8: return 0.025 * (1.0 + 3.0 * Lambda) * (1.0 + 0.1 * Sz);
        default: return 1050.0 * (1.0 + 0.3 * Z) * (1.0 + 0.25 * Lambda);
    }
}

/** @brief The synthetic table, the solver's fields float32 if single, the bounds float32 if single_bounds. */
Table synthetic_table(const bool single = false, const bool single_bounds = false) {
    const std::vector<Table::Axis> axes = {{"Z", {0.0, 0.15, 0.4, 1.0}, "1", "Z", "identity", ""},
                                           {"SZ", {0.0, 0.3, 1.0}, "1", "ZVAR", "normalized-variance", "Z"},
                                           {"LAMBDA", {0.0, 0.25, 0.6, 1.0}, "1", "C", "bounds", ""}};
    auto field = [&](const std::string & name, const std::string & units, std::vector<std::string> on,
                     const std::vector<double> & values) {
        Table::Field f{name, units, std::move(on), {}, {}};
        if (f.axes.size() == 3 ? single : single_bounds) {
            for (const double v : values) f.values32.push_back(static_cast<float>(v));
        } else {
            f.values = values;
        }
        return f;
    };
    std::vector<double> lo, hi;
    for (double Z : axes[0].nodes) {
        for (double Sz : axes[1].nodes) {
            lo.push_back(C_min(Z, Sz));
            hi.push_back(C_max(Z, Sz));
        }
    }
    std::vector<Table::Field> fields = {field("C_MIN", "1", {"Z", "SZ"}, lo), field("C_MAX", "1", {"Z", "SZ"}, hi)};
    for (size_t f = 0; f < FIELDS.size(); f++) {
        std::vector<double> values;
        for (double Z : axes[0].nodes) {
            for (double Sz : axes[1].nodes) {
                for (double Lambda : axes[2].nodes) values.push_back(exact(f, Z, Sz, Lambda));
            }
        }
        fields.push_back(field(FIELDS[f], UNITS[f], {"Z", "SZ", "LAMBDA"}, values));
    }
    return Table("fpv", "saghafian2015", axes, fields);
}

/** @brief The table's normalized coordinates (Sz, Lambda) of a point (Z, Zvar, C) inside its bounds. */
void coordinates(const double Z, const double Zvar, const double C, double & Sz, double & Lambda) {
    Sz = Zvar / (Z * (1.0 - Z));
    Lambda = (C - C_min(Z, Sz)) / (C_max(Z, Sz) - C_min(Z, Sz));
}

/** @brief The fields at each point q, from a device kernel. */
void look_up(const flamelet::Gas<> & gas, const Kokkos::View<double *[4]> & q, const Kokkos::View<double *[10]> & out) {
    Kokkos::parallel_for("flamelet_gas", q.extent(0), KOKKOS_LAMBDA(const size_t i) {
        const flamelet::Point<3> p = gas.locate(q(i, 0), q(i, 1), q(i, 2));
        const flamelet::Thermo th = gas.thermo(p);
        const flamelet::Transport tr = gas.transport(p);
        const double v[10] = {th.T0, th.e0, th.R, th.gamma0, th.a_gamma, tr.mu, tr.kappa, tr.cp,
                              gas.source(p, q(i, 3)), gas.lambda(q(i, 0), q(i, 1), q(i, 2))};
        for (int k = 0; k < 10; k++) out(i, k) = v[k];
    });
}

} // namespace

// The closed-form T(e) and its inverse e(T) are the integral of cv = R / (gamma(T) - 1) with gamma
// linear in T, on both sides of T0, for a_gamma of either sign, at zero and across the switch to
// the series near zero: catches a wrong exponent or logarithm, a sign, or a series that departs
// from the closed form.
TEST(FlameletGasTest, ThermodynamicsIntegrateTheSpecificHeat) {
    for (const double a : {-6.0e-5, 4.0e-5, 0.0, 2.0e-10, -3.0e-10}) {
        const flamelet::Thermo th{1200.0, -1.5e5, 310.0, 1.31, a};
        for (const double T : {300.0, 900.0, 1200.0, 1700.0, 2600.0}) {
            const double e = th.e0 + cv_integral(th, T);
            EXPECT_NEAR(th.energy(T), e, 1e-9 * std::abs(e) + 1e-6) << a << " " << T;
            EXPECT_NEAR(th.temperature(e), T, 1e-9 * T) << a << " " << T;
        }
    }
}

// Device lookups at transported points (Z, Zvar, C) return each field as the table holds it at
// (Z, SZ, LAMBDA), the source OMEGA_C (rho / RHO0)^2 and LAMBDA itself, with C_MIN nonzero: catches swapped
// field indices in the packed record, a variance that does not reach the map, a source scaled other than to
// second order in density, and LAMBDA normalized from zero rather than from C_MIN.
TEST(FlameletGasTest, DeviceLookupsReturnTheTabulatedFields) {
    const flamelet::FlameletModel model(synthetic_table(), true);
    const flamelet::Gas<> gas = model.device();
    ASSERT_TRUE(gas.active());
    std::mt19937 rng(287);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    const uint32_t n = 100;
    Kokkos::View<double *[4]> q("q", n);
    Kokkos::View<double *[10]> out("out", n);
    auto h_q = Kokkos::create_mirror_view(q);
    for (uint32_t i = 0; i < n; i++) {
        const double Z = 0.02 + 0.96 * u(rng), Sz = 0.9 * u(rng), Lambda = u(rng);
        h_q(i, 0) = Z;
        h_q(i, 1) = Sz * Z * (1.0 - Z);
        h_q(i, 2) = progress(Z, Sz, Lambda);
        h_q(i, 3) = 0.5 + u(rng);  // rho
    }
    Kokkos::deep_copy(q, h_q);
    look_up(gas, q, out);
    auto h_out = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
    for (uint32_t i = 0; i < n; i++) {
        double Sz, Lambda;
        coordinates(h_q(i, 0), h_q(i, 1), h_q(i, 2), Sz, Lambda);
        auto f = [&](size_t k) { return exact(k, h_q(i, 0), Sz, Lambda); };
        const double expected[10] = {f(2), f(3), f(4), f(5), f(6), f(7), f(8), f(9),
                                     f(0) * std::pow(h_q(i, 3) / f(1), 2), Lambda};
        for (int k = 0; k < 10; k++) {
            EXPECT_NEAR(h_out(i, k), expected[k], 1e-11 * std::abs(expected[k]) + 1e-15) << i << " " << k;
        }
    }
}

// Host states for initial and boundary conditions: rho = p / (R T) with the table's R at (Z, C),
// the energy whose closed-form temperature is T, the scalars' partial densities, and Riemann
// surrogates with which rho e = p / (gamma - 1) + rho e0 holds: catches a state built from the
// wrong table point or an energy inconsistent with the solver's T(e).
TEST(FlameletGasTest, HostStatesAreConsistentWithTheTable) {
    const flamelet::FlameletModel model(synthetic_table(), false);
    const double p = 1.2e5, T = 850.0, u[3] = {12.0, -3.0, 4.0}, Z = 0.3;
    const double C = progress(Z, 0.0, 0.4);
    EXPECT_NEAR(model.burnt_progress(Z), C_max(Z, 0.0), 1e-15);
    double U[N_CONSERVATIVE], rhoY[2];
    model.conservatives(p, T, u, Z, C, U, rhoY);
    const double R = exact(4, Z, 0.0, 0.4);
    EXPECT_NEAR(U[0], p / (R * T), 1e-12 * U[0]);
    double kinetic = 0.0;
    FOR_I_DIM {
        EXPECT_NEAR(U[1 + i], U[0] * u[i], 1e-12 * std::abs(U[0] * u[i]));
        kinetic += 0.5 * u[i] * u[i];
    }
    const double e = U[N_DIM + 1] / U[0] - kinetic;
    EXPECT_NEAR(model.thermo(Z, C).temperature(e), T, 1e-9 * T);
    EXPECT_NEAR(rhoY[0], U[0] * Z, 1e-15);
    EXPECT_NEAR(rhoY[1], U[0] * C, 1e-15);
    double gamma, e0;
    model.surrogates(T, Z, C, gamma, e0);
    EXPECT_NEAR(gamma, exact(5, Z, 0.0, 0.4) + exact(6, Z, 0.0, 0.4) * (T - exact(2, Z, 0.0, 0.4)), 1e-12);
    EXPECT_NEAR(U[0] * e, p / (gamma - 1.0) + U[0] * e0, 1e-9 * std::abs(U[0] * e));
}

// Each record (the solver's fields, the bounds of C) packs float32 exactly when its own fields are
// float32, and lookups of float32 records sum in double: bitwise those of the same values stored as
// float64. Catches a precision decided over both records at once, a float32 record read with the wrong
// strides or order, or lookups summed in float.
TEST(FlameletGasTest, Float32RecordsLookUpAsTheirValuesInFloat64) {
    std::mt19937 rng(1582);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    const uint32_t n = 100;
    Kokkos::View<double *[4]> q("q", n);
    auto h_q = Kokkos::create_mirror_view(q);
    for (uint32_t i = 0; i < n; i++) {
        const double Z = u(rng);
        h_q(i, 0) = Z;
        h_q(i, 1) = 0.9 * u(rng) * Z * (1.0 - Z);
        h_q(i, 2) = u(rng) * C_max(Z, 0.0);
        h_q(i, 3) = 0.5 + u(rng);
    }
    Kokkos::deep_copy(q, h_q);
    for (const auto & [single, single_bounds] : {std::pair{true, true}, {true, false}, {false, true}}) {
        const Table table = synthetic_table(single, single_bounds);
        const flamelet::FlameletModel f32(table, true);
        ASSERT_EQ(f32.device().fpv.table.single, single);
        ASSERT_EQ(f32.device().fpv.bounds.single, single_bounds);
        std::vector<Table::Field> widened;
        for (Table::Field f : table.fields()) {
            for (const float v : f.values32) f.values.push_back(static_cast<double>(v));
            f.values32.clear();
            widened.push_back(f);
        }
        const flamelet::FlameletModel f64(Table("fpv", "saghafian2015", table.axes(), widened), true);
        ASSERT_FALSE(f64.device().fpv.table.single || f64.device().fpv.bounds.single);
        Kokkos::View<double *[10]> a("a", n), b("b", n);
        look_up(f32.device(), q, a);
        look_up(f64.device(), q, b);
        auto h_a = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), a);
        auto h_b = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), b);
        for (uint32_t i = 0; i < n; i++) {
            for (int k = 0; k < 10; k++) EXPECT_EQ(h_a(i, k), h_b(i, k)) << single << single_bounds << " " << i << " " << k;
        }
    }
}
