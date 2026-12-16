/**
 * @file flamelet_table_test.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Tabulated chemistry: the table format and its reader contract
 *        (docs/design/table_format.md), the packed records, the device lookup
 *        and the FPV map, against exact multilinear functions and a synthetic
 *        fixture table.
 * @version 0.1
 * @date 2026-11-15
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include <gtest/gtest.h>
#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "data_paths.h"
#include "flamelet_table.h"
#include "input.h"
#include "scratch.h"

#ifdef Mallard_HAS_HDF5
#include "hdf5_util.h"
#endif

using flamelet::Table;

namespace {

const std::string FIXTURE = source_dir() + "/test/data/flamelet/fixture_fpv.h5";

/** @brief Fields fields at each query point q[i] (D coordinates each), looked up in a device kernel. */
template <uint32_t D, typename Value>
std::vector<double> lookup_device(const flamelet::TableView<D, Value> & t, const std::vector<std::vector<double>> & q,
                                  const std::vector<uint32_t> & fields) {
    const uint32_t n = static_cast<uint32_t>(q.size()), nf = static_cast<uint32_t>(fields.size()), na = D;
    Kokkos::View<double **, Kokkos::LayoutRight> d_q("q", n, na), d_out("out", n, nf);
    Kokkos::View<uint32_t *> d_f("fields", nf);
    auto h_q = Kokkos::create_mirror_view(d_q);
    auto h_f = Kokkos::create_mirror_view(d_f);
    for (uint32_t i = 0; i < n; i++) {
        for (uint32_t a = 0; a < na; a++) h_q(i, a) = q[i][a];
    }
    for (uint32_t k = 0; k < nf; k++) h_f(k) = fields[k];
    Kokkos::deep_copy(d_q, h_q);
    Kokkos::deep_copy(d_f, h_f);
    Kokkos::parallel_for("lookup", n, KOKKOS_LAMBDA(const uint32_t i) {
        const flamelet::Point<D> p = t.locate(&d_q(i, 0));
        t.evaluate(p, d_f.data(), nf, &d_out(i, 0));
    });
    auto h_out = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_out);
    std::vector<double> out(static_cast<size_t>(n) * nf);
    for (uint32_t i = 0; i < n; i++) {
        for (uint32_t k = 0; k < nf; k++) out[i * nf + k] = h_out(i, k);
    }
    return out;
}

/** @brief An axis without a transform. */
Table::Axis axis(const std::string & name, const std::vector<double> & nodes) {
    Table::Axis a;
    a.name = name;
    a.nodes = nodes;
    return a;
}

/** @brief The values of f at the nodes of axes, in C order (last axis fastest). */
std::vector<double> sample(const std::vector<const Table::Axis *> & axes,
                           const std::function<double(const std::vector<double> &)> & f) {
    std::vector<double> values;
    std::vector<size_t> i(axes.size(), 0);
    while (true) {
        std::vector<double> x(axes.size());
        for (size_t a = 0; a < axes.size(); a++) x[a] = axes[a]->nodes[i[a]];
        values.push_back(f(x));
        size_t a = axes.size();
        while (a > 0 && ++i[a - 1] == axes[a - 1]->nodes.size()) i[--a] = 0;
        if (a == 0) return values;
    }
}

void expect_refused(const std::function<void()> & action, const std::string & reason) {
    try {
        action();
        ADD_FAILURE() << "not refused: " << reason;
    } catch (const std::runtime_error & e) {
        EXPECT_NE(std::string(e.what()).find(reason), std::string::npos) << e.what();
    }
}

#ifdef Mallard_HAS_HDF5
const std::string FIXTURE_F32 = source_dir() + "/test/data/flamelet/fixture_fpv_f32.h5";
const std::string FIXTURE_FPI = source_dir() + "/test/data/flamelet/fixture_fpi.h5";
const std::string FIXTURE_HEAT_LOSS = source_dir() + "/test/data/flamelet/fixture_fpv_heat_loss.h5";

// The fixture's full-rank fields, as the writer in test/data/flamelet/fixture_fpv.h5 (/provenance/input) computes
// them: multilinear in (Z, SZ, LAMBDA), so multilinear lookups reproduce them anywhere in the table; the bounds of
// C = Y_H2O are C_MIN = 0 and C_MAX, bilinear in (Z, SZ). fixture_fpv_f32.h5 holds them rounded to float32.
const std::vector<std::string> FIXTURE_FIELDS = {"OMEGA_C", "RHO0", "T0",   "E0",   "R",     "GAMMA0", "A_GAMMA",
                                                 "MU",      "KAPPA", "CP",  "Y_H2", "Y_O2",  "Y_H2O",  "Y_N2"};
double fixture(const size_t f, const double Z, const double Sz, const double Lambda) {
    switch (f) {
        case 0: return 40.0 * Lambda * (1.0 + Z) * (1.0 - Sz);
        case 1: return 1.2 - 0.8 * Lambda + 0.1 * Z;
        case 2: return 300.0 + 1500.0 * Lambda * (1.0 - 0.5 * Sz) + 20.0 * Z;
        case 3: return -2.0e5 + 1.2e6 * Lambda - 1.0e5 * Z;
        case 4: return 287.0 * (1.0 + Z);
        case 5: return 1.4 - 0.1 * Lambda - 0.05 * Z;
        case 6: return -1.0e-4 * (1.0 + Lambda);
        case 7: return 1.8e-5 * (1.0 + Lambda) * (1.0 + 0.1 * Z);
        case 8: return 0.026 * (1.0 + 2.0 * Lambda) * (1.0 + 0.1 * Sz);
        case 9: return 1000.0 * (1.0 + 0.4 * Z) * (1.0 + 0.2 * Lambda);
        case 10: return 0.1 * Z * (1.0 - Lambda);
        case 11: return 0.23 * (1.0 - Z) * (1.0 - Lambda);
        case 12: return Lambda * (0.1 + 0.2 * Z) * (1.0 - 0.5 * Sz);
        default: return 0.7 - 0.1 * Z;
    }
}
double fixture_C_max(const double Z, const double Sz) { return (0.1 + 0.2 * Z) * (1.0 - 0.5 * Sz); }

// The heat-loss fixture's fields, as the writer in fixture_fpv_heat_loss.h5 (/provenance/input) computes them:
// multilinear in (Z, SZ, H_NORM, LAMBDA); H_NORM between H_MIN and H_MAX on (Z, SZ), LAMBDA between C_MIN and C_MAX
// on (Z, SZ, H_NORM), and C = Y_H2O = C_MIN + LAMBDA (C_MAX - C_MIN).
const std::vector<std::string> HEAT_LOSS_FIELDS = {"OMEGA_C", "RHO0", "T0", "E0", "GAMMA0", "MU", "Y_H2O"};
double heat_loss_H_max(const double Z) { return -1.0e5 + 2.0e5 * Z; }
double heat_loss_H_min(const double Z, const double Sz) { return heat_loss_H_max(Z) - 3.0e5 * (1.0 - 0.5 * Sz); }
double heat_loss_C_min(const double H) { return 0.01 * H; }
double heat_loss_C_max(const double Z, const double Sz, const double H) {
    return (0.1 + 0.2 * Z) * (1.0 - 0.5 * Sz) * (0.5 + 0.5 * H);
}
double heat_loss_fixture(const size_t f, const double Z, const double Sz, const double H, const double L) {
    switch (f) {
        case 0: return 40.0 * L * (1.0 + Z) * (1.0 - Sz) * (0.2 + 0.8 * H);
        case 1: return 1.2 - 0.8 * L + 0.1 * Z + 0.05 * (1.0 - H);
        case 2: return 300.0 + 1500.0 * L * (1.0 - 0.5 * Sz) * (0.6 + 0.4 * H) + 20.0 * Z;
        case 3: return -2.0e5 + 1.2e6 * L - 1.0e5 * Z - 2.0e5 * (1.0 - H);
        case 4: return 1.4 - 0.1 * L - 0.05 * Z + 0.01 * (1.0 - H);
        case 5: return 1.8e-5 * (1.0 + L * H) * (1.0 + 0.1 * Z);
        default: return heat_loss_C_min(H) + L * (heat_loss_C_max(Z, Sz, H) - heat_loss_C_min(H));
    }
}

/** @brief Fields at the FPV points (Z, Zvar, C), looked up in a device kernel. */
template <typename Value>
std::vector<double> fpv_device(const flamelet::FPV<Value> & fpv, const std::vector<std::array<double, 3>> & q,
                               const std::vector<uint32_t> & fields) {
    const uint32_t n = static_cast<uint32_t>(q.size()), nf = static_cast<uint32_t>(fields.size());
    Kokkos::View<double *[3]> d_q("q", n);
    Kokkos::View<double **, Kokkos::LayoutRight> d_out("out", n, nf);
    Kokkos::View<uint32_t *> d_f("fields", nf);
    auto h_q = Kokkos::create_mirror_view(d_q);
    auto h_f = Kokkos::create_mirror_view(d_f);
    for (uint32_t i = 0; i < n; i++) {
        for (uint32_t a = 0; a < 3; a++) h_q(i, a) = q[i][a];
    }
    for (uint32_t k = 0; k < nf; k++) h_f(k) = fields[k];
    Kokkos::deep_copy(d_q, h_q);
    Kokkos::deep_copy(d_f, h_f);
    Kokkos::parallel_for("fpv", n, KOKKOS_LAMBDA(const uint32_t i) {
        const flamelet::Point<3> p = fpv.locate(d_q(i, 0), d_q(i, 1), d_q(i, 2));
        fpv.table.evaluate(p, d_f.data(), nf, &d_out(i, 0));
    });
    auto h_out = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_out);
    std::vector<double> out(static_cast<size_t>(n) * nf);
    for (uint32_t i = 0; i < n; i++) {
        for (uint32_t k = 0; k < nf; k++) out[i * nf + k] = h_out(i, k);
    }
    return out;
}

/**
 * @brief At each point q[i] = (Z, Zvar, H, C), field 0 of the heat-loss map's record and the point's H_NORM (from
 *        the axis' nodes H_nodes), looked up in a device kernel: out[2 i], out[2 i + 1].
 */
std::vector<double> heat_loss_device(const flamelet::HeatLoss<> & map, const std::vector<double> & H_nodes,
                                     const std::vector<std::array<double, 4>> & q) {
    const uint32_t n = static_cast<uint32_t>(q.size());
    Kokkos::View<double *[4]> d_q("q", n);
    Kokkos::View<double *[2]> d_out("out", n);
    Kokkos::View<double *> d_H_nodes("H_nodes", H_nodes.size());
    auto h_q = Kokkos::create_mirror_view(d_q);
    auto h_H_nodes = Kokkos::create_mirror_view(d_H_nodes);
    for (uint32_t i = 0; i < n; i++) {
        for (uint32_t a = 0; a < 4; a++) h_q(i, a) = q[i][a];
    }
    for (size_t k = 0; k < H_nodes.size(); k++) h_H_nodes(k) = H_nodes[k];
    Kokkos::deep_copy(d_q, h_q);
    Kokkos::deep_copy(d_H_nodes, h_H_nodes);
    Kokkos::parallel_for("heat_loss", n, KOKKOS_LAMBDA(const uint32_t i) {
        const flamelet::Point<4> p = map.locate(d_q(i, 0), d_q(i, 1), d_q(i, 2), d_q(i, 3));
        d_out(i, 0) = map.table(p, 0);
        d_out(i, 1) = d_H_nodes(p.lo[2]) + p.t[2] * (d_H_nodes(p.lo[2] + 1) - d_H_nodes(p.lo[2]));
    });
    auto h_out = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d_out);
    std::vector<double> out(2 * static_cast<size_t>(n));
    for (uint32_t i = 0; i < n; i++) {
        out[2 * i] = h_out(i, 0);
        out[2 * i + 1] = h_out(i, 1);
    }
    return out;
}
#endif

} // namespace

// Multilinear interpolation reproduces every multilinear function exactly, on uneven axes, and
// clamps to the ends outside them, from a record packed in the order asked: catches wrong strides,
// corner order or weights, and fields packed out of order.
TEST(FlameletTableTest, LookupIsExactForMultilinearFunctions) {
    const std::vector<Table::Axis> axes = {axis("X", {0.0, 0.1, 0.35, 1.0}), axis("Y", {-1.0, 2.0, 2.5}),
                                           axis("Z", {0.0, 0.2, 0.3, 0.7, 1.0}), axis("W", {1.0, 4.0})};
    auto f0 = [](double x, double y, double z, double w) { return 1.0 + 2.0 * x - 3.0 * y + 0.5 * z + 7.0 * x * y * z * w; };
    auto f1 = [](double x, double y, double z, double w) { return x * y - z * w + 4.0 * x * z * w; };
    const std::vector<const Table::Axis *> all = {&axes[0], &axes[1], &axes[2], &axes[3]};
    const std::vector<std::string> names = {"X", "Y", "Z", "W"};
    const Table t("test", "test", axes,
                  {{"F0", "1", names, sample(all, [&](const auto & x) { return f0(x[0], x[1], x[2], x[3]); }), {}},
                   {"F1", "1", names, sample(all, [&](const auto & x) { return f1(x[0], x[1], x[2], x[3]); }), {}}});
    std::mt19937 rng(631);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    std::vector<std::vector<double>> q;
    for (int i = 0; i < 200; i++) q.push_back({u(rng), -1.0 + 3.5 * u(rng), u(rng), 1.0 + 3.0 * u(rng)});
    q.push_back({-0.5, 3.0, 2.0, 0.0});  // outside every axis: the corner node
    const auto out = lookup_device(flamelet::on_device(t.pack<4>({"F1", "F0"})), q, {0, 1});
    for (size_t i = 0; i < q.size(); i++) {
        auto c = [&](size_t a) { return std::clamp(q[i][a], axes[a].nodes.front(), axes[a].nodes.back()); };
        EXPECT_NEAR(out[2 * i], f1(c(0), c(1), c(2), c(3)), 1e-12) << i;
        EXPECT_NEAR(out[2 * i + 1], f0(c(0), c(1), c(2), c(3)), 1e-12) << i;
    }
}

// The reader and the lookup take any number of axes: six, past any fixed limit, are exact for a
// multilinear function too. Catches an axis limit or a stride that holds only for few axes.
TEST(FlameletTableTest, LookupTakesAnyNumberOfAxes) {
    constexpr uint32_t D = 6;
    std::vector<Table::Axis> axes;
    std::vector<std::string> names;
    for (uint32_t a = 0; a < D; a++) {
        Table::Axis x = axis("X" + std::to_string(a), {});
        for (uint32_t i = 0; i < 2 + a % 3; i++) x.nodes.push_back(static_cast<double>(i * i) - static_cast<double>(a));
        axes.push_back(x);
        names.push_back(x.name);
    }
    auto f = [](const std::vector<double> & x) {
        double v = 1.0, product = 1.0;
        for (size_t a = 0; a < x.size(); a++) {
            v += static_cast<double>(a + 1) * x[a];
            product *= 0.5 + 0.1 * x[a];
        }
        return v + product;
    };
    std::vector<const Table::Axis *> all;
    for (const auto & a : axes) all.push_back(&a);
    const Table t("test", "test", axes, {{"F", "1", names, sample(all, f), {}}});
    std::mt19937 rng(6);
    std::uniform_real_distribution<double> u(-0.1, 1.1);
    std::vector<std::vector<double>> q;
    for (int k = 0; k < 200; k++) {
        std::vector<double> x(D);
        for (uint32_t a = 0; a < D; a++) x[a] = axes[a].nodes.front() + u(rng) * (axes[a].nodes.back() - axes[a].nodes.front());
        q.push_back(x);
    }
    const auto out = lookup_device(flamelet::on_device(t.pack<D>({"F"})), q, {0});
    for (size_t k = 0; k < q.size(); k++) {
        std::vector<double> c(D);
        for (uint32_t a = 0; a < D; a++) c[a] = std::clamp(q[k][a], axes[a].nodes.front(), axes[a].nodes.back());
        EXPECT_NEAR(out[k], f(c), 1e-12 * (1.0 + std::abs(f(c)))) << k;
    }
}

// A field on a subset of the axes (here the middle one left out) packs onto its own axes and looks up
// exactly, and a record never mixes fields of different axes or reads a field on other than its own
// number of axes: catches a reduced field read with the full table's strides.
TEST(FlameletTableTest, RecordsHoldFieldsOfTheirOwnAxes) {
    const std::vector<Table::Axis> axes = {axis("X", {0.0, 0.4, 1.0}), axis("Y", {0.0, 1.0}), axis("Z", {-1.0, 0.5, 2.0, 3.0})};
    auto g = [](const std::vector<double> & x) { return 2.0 - x[0] + 0.25 * x[1] + 3.0 * x[0] * x[1]; };
    const std::vector<double> full = sample({&axes[0], &axes[1], &axes[2]}, [](const auto & x) { return x[0] + x[1] + x[2]; });
    const Table t("test", "test", axes,
                  {{"F", "1", {"X", "Y", "Z"}, full, {}}, {"G", "1", {"X", "Z"}, sample({&axes[0], &axes[2]}, g), {}}});
    std::mt19937 rng(1582);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    std::vector<std::vector<double>> q;
    for (int i = 0; i < 100; i++) q.push_back({u(rng), -1.0 + 4.0 * u(rng)});
    const auto out = lookup_device(flamelet::on_device(t.pack<2>({"G"})), q, {0});
    for (size_t i = 0; i < q.size(); i++) EXPECT_NEAR(out[i], g(q[i]), 1e-12) << i;
    expect_refused([&] { t.pack<3>({"F", "G"}); }, "the fields \"F\" and \"G\" are on different axes");
    expect_refused([&] { t.pack<3>({"G"}); }, "the field \"G\" is on 2 axes, where this lookup reads 3");
}

#ifdef Mallard_HAS_HDF5

namespace {

std::vector<uint32_t> first_fields(const size_t n) {
    std::vector<uint32_t> f(n);
    for (uint32_t k = 0; k < n; k++) f[k] = k;
    return f;
}

/** @brief The values of /fields/<name> exactly as HDF5 reads them, as float. */
std::vector<float> h5_field32(const std::string & file, const std::string & name) {
    const std::lock_guard<std::mutex> lock(h5::mutex());
    const h5::Handle h5(H5Fopen(file.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Fclose, "opening " + file);
    const h5::Handle data(H5Dopen2(h5, ("fields/" + name).c_str(), H5P_DEFAULT), H5Dclose, name);
    const h5::Handle space(H5Dget_space(data), H5Sclose, "space");
    std::vector<float> values(static_cast<size_t>(H5Sget_simple_extent_npoints(space)));
    h5::check(H5Dread(data, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data()), "reading " + name);
    return values;
}

/** @brief Random points of the fixture's (Z, SZ, LAMBDA) space, a fifth of them outside it. */
std::vector<std::vector<double>> fixture_points(const uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> u(-0.1, 1.1);
    std::vector<std::vector<double>> q;
    for (int i = 0; i < 300; i++) q.push_back({u(rng), u(rng), u(rng)});
    return q;
}

} // namespace

// The heat-loss fixture (axes Z, SZ, H_NORM, LAMBDA, its writer in its /provenance/input) reads with its axes and
// bounds, and every field looks up in a device kernel as the writer computed it, the enthalpy bounds on (Z, SZ) and
// those of C on (Z, SZ, H_NORM): catches the fourth axis dropped, misplaced or read with another's strides.
TEST(FlameletTableTest, ReadsTheHeatLossFixture) {
    const Table t = Table::read(FIXTURE_HEAT_LOSS);
    EXPECT_EQ(t.model(), "fpv");
    EXPECT_TRUE(t.heat_loss());
    EXPECT_FALSE(Table::read(FIXTURE).heat_loss());
    ASSERT_EQ(t.axes().size(), 4u);
    EXPECT_EQ(t.axes()[2].name, "H_NORM");
    EXPECT_EQ(t.axes()[2].quantity, "H");
    EXPECT_EQ(t.axes()[2].transform, "bounds");
    EXPECT_EQ(t.field("H_MIN")->axes, (std::vector<std::string>{"Z", "SZ"}));
    EXPECT_EQ(t.field("C_MAX")->axes, (std::vector<std::string>{"Z", "SZ", "H_NORM"}));
    EXPECT_EQ(t.field("H_MAX")->units, "J kg-1");
    std::mt19937 rng(1659);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    std::vector<std::vector<double>> q;
    for (int i = 0; i < 200; i++) q.push_back({u(rng), u(rng), u(rng), u(rng)});
    const size_t nf = HEAT_LOSS_FIELDS.size();
    const auto out = lookup_device(flamelet::on_device(t.pack<4>(HEAT_LOSS_FIELDS)), q, first_fields(nf));
    std::vector<std::vector<double>> zs, zsh;
    for (const auto & x : q) {
        zs.push_back({x[0], x[1]});
        zsh.push_back({x[0], x[1], x[2]});
    }
    const auto H = lookup_device(flamelet::on_device(t.pack<2>({"H_MIN", "H_MAX"})), zs, {0, 1});
    const auto C = lookup_device(flamelet::on_device(t.pack<3>({"C_MIN", "C_MAX"})), zsh, {0, 1});
    for (size_t i = 0; i < q.size(); i++) {
        const double Z = q[i][0], Sz = q[i][1], Hn = q[i][2];
        for (size_t k = 0; k < nf; k++) {
            const double expected = heat_loss_fixture(k, Z, Sz, Hn, q[i][3]);
            EXPECT_NEAR(out[i * nf + k], expected, 1e-12 * (1.0 + std::abs(expected))) << HEAT_LOSS_FIELDS[k] << " at " << i;
        }
        EXPECT_NEAR(H[2 * i], heat_loss_H_min(Z, Sz), 1e-9) << i;
        EXPECT_NEAR(H[2 * i + 1], heat_loss_H_max(Z), 1e-9) << i;
        EXPECT_NEAR(C[2 * i], heat_loss_C_min(Hn), 1e-15) << i;
        EXPECT_NEAR(C[2 * i + 1], heat_loss_C_max(Z, Sz, Hn), 1e-15) << i;
    }
}

// The heat-loss map locates H_NORM from the enthalpy H between H_MIN and H_MAX at (Z, SZ), then LAMBDA from C
// between the bounds of C at that H_NORM, each clamped to its axis: the lookup of Y_H2O = C returns C itself between
// its bounds, and the point's H_NORM is the normalized H. Catches LAMBDA normalized with the bounds of another
// H_NORM (or of H_NORM = 0 or 1), the enthalpy normalized against the bounds of C, and an unclamped H_NORM.
TEST(FlameletTableTest, HeatLossMapLocatesTheEnthalpyThenTheProgressVariable) {
    const Table t = Table::read(FIXTURE_HEAT_LOSS);
    const std::vector<double> & H_nodes = t.axes()[2].nodes;
    std::mt19937 rng(631);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    const uint32_t n = 300;
    std::vector<std::array<double, 4>> q(n);
    std::vector<double> expected_C(n), expected_H(n);
    for (uint32_t i = 0; i < n; i++) {
        const double Z = u(rng), Sz = u(rng) * u(rng), Hn = -0.2 + 1.4 * u(rng);
        const double H_min = heat_loss_H_min(Z, Sz), H_max = heat_loss_H_max(Z);
        expected_H[i] = std::clamp(Hn, 0.0, 1.0);
        const double lo = heat_loss_C_min(expected_H[i]), hi = heat_loss_C_max(Z, Sz, expected_H[i]);
        const double C = lo + (-0.2 + 1.4 * u(rng)) * (hi - lo);
        expected_C[i] = std::clamp(C, lo, hi);
        q[i] = {Z, Sz * Z * (1.0 - Z), H_min + Hn * (H_max - H_min), C};
    }
    const auto out = heat_loss_device(t.heat_loss_map({"Y_H2O"}), H_nodes, q);
    for (uint32_t i = 0; i < n; i++) {
        EXPECT_NEAR(out[2 * i], expected_C[i], 1e-12) << i;
        EXPECT_NEAR(out[2 * i + 1], expected_H[i], 1e-12) << i;
    }
    expect_refused([&] { t.fpv({"Y_H2O"}); }, "it has the heat-loss axis H_NORM, where this map of (Z, Zvar, C)");
    expect_refused([&] { Table::read(FIXTURE).heat_loss_map({"Y_H2O"}); }, "it has no heat-loss axis H_NORM");
}

// The FPV map returns the transported C itself wherever C lies between its bounds C_MIN and C_MAX at
// (Z, SZ), and the bounds outside, in float64 tables and to float32 rounding in float32 tables: with
// C = Y_H2O in the fixture, the lookup of Y_H2O at the mapped point is C. Catches a normalization of
// LAMBDA against the wrong bounds, or bounds read with the full table's strides.
TEST(FlameletTableTest, FpvReproducesTheProgressVariable) {
    auto check = [](const Table & t, auto value, const double tolerance) {
        using Value = decltype(value);
        std::mt19937 rng(287);
        std::uniform_real_distribution<double> u(0.0, 1.0);
        std::vector<std::array<double, 3>> q;
        std::vector<double> expected;
        for (int i = 0; i < 300; i++) {
            const double Z = u(rng), Sz = u(rng) * u(rng);
            const double hi = fixture_C_max(Z, Sz), target = (-0.2 + 1.4 * u(rng)) * hi;
            q.push_back({Z, Sz * Z * (1.0 - Z), target});
            expected.push_back(std::clamp(target, 0.0, hi));
        }
        const auto out = fpv_device(t.fpv<Value>({"Y_H2O"}), q, {0});
        for (size_t i = 0; i < q.size(); i++) EXPECT_NEAR(out[i], expected[i], 1e-12 + tolerance * expected[i]) << i;
    };
    check(Table::read(FIXTURE), 0.0, 1e-10);
    check(Table::read(FIXTURE_F32), 0.0f, 1e-6);
    check(Table::read(FIXTURE_FPI), 0.0, 1e-10);
}

// The fixture, written by an independent writer (h5py, its /provenance/input), reads with its tags,
// species, pressure, transport, axes and provenance, and every field looks up as the writer computed
// it, the bounds on (Z, SZ): catches a wrong node order, field order, stride, or axis attribute.
TEST(FlameletTableTest, ReadsTheFixture) {
    const Table t = Table::read(FIXTURE);
    EXPECT_EQ(t.model(), "fpv");
    EXPECT_EQ(t.thermodynamics(), "saghafian2015");
    EXPECT_EQ(t.species(), (std::vector<std::string>{"H2", "O2", "H2O", "N2"}));
    EXPECT_EQ(t.pressure(), 101325.0);
    EXPECT_EQ(t.transport(), "unity-lewis");
    EXPECT_EQ(t.generator(), "mallard-test-fixture 3");
    EXPECT_EQ(t.mechanism(), "h2o2.yaml sha256:0efc6c52862741a29e0c29b65d979c7d8cb409db5282bca83b9c5437b3d8c8d4");
    ASSERT_EQ(t.axes().size(), 3u);
    EXPECT_EQ(t.axes()[1].name, "SZ");
    EXPECT_EQ(t.axes()[1].quantity, "ZVAR");
    EXPECT_EQ(t.axes()[1].transform, "normalized-variance");
    EXPECT_EQ(t.axes()[1].of, "Z");
    EXPECT_EQ(t.axes()[2].transform, "bounds");
    EXPECT_EQ(t.fields().size(), FIXTURE_FIELDS.size() + 2);
    EXPECT_FALSE(t.single(FIXTURE_FIELDS));
    std::mt19937 rng(631);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    std::vector<std::vector<double>> q;
    for (int i = 0; i < 200; i++) q.push_back({u(rng), u(rng), u(rng)});
    for (double Z : t.axes()[0].nodes) q.push_back({Z, 1.0, 0.25});
    const auto out = lookup_device(flamelet::on_device(t.pack<3>(FIXTURE_FIELDS)), q, first_fields(FIXTURE_FIELDS.size()));
    std::vector<std::vector<double>> zs;
    for (const auto & x : q) zs.push_back({x[0], x[1]});
    const auto bounds = lookup_device(flamelet::on_device(t.pack<2>({"C_MIN", "C_MAX"})), zs, {0, 1});
    const size_t nf = FIXTURE_FIELDS.size();
    for (size_t i = 0; i < q.size(); i++) {
        for (size_t k = 0; k < nf; k++) {
            const double expected = fixture(k, q[i][0], q[i][1], q[i][2]);
            EXPECT_NEAR(out[i * nf + k], expected, 1e-12 * (1.0 + std::abs(expected)))
                << FIXTURE_FIELDS[k] << " at query " << i;
        }
        EXPECT_EQ(bounds[2 * i], 0.0) << i;
        EXPECT_NEAR(bounds[2 * i + 1], fixture_C_max(q[i][0], q[i][1]), 1e-15) << i;
    }
}

// The fpi fixture (fixture_fpv.h5's fields under the fpi tag, its writer in its /provenance/input) reads with its
// premixed model data and its optional SL and DELTA_L on (Z, SZ) (it maps C to Lambda as an fpv table does in
// FpvReproducesTheProgressVariable): catches its model data or optional fields dropped, or read on the wrong axes.
TEST(FlameletTableTest, ReadsTheFpiFixture) {
    const Table t = Table::read(FIXTURE_FPI);
    EXPECT_EQ(t.model(), "fpi");
    EXPECT_EQ(t.flame(), "free");
    EXPECT_EQ(t.flammability()[0], 0.05);
    EXPECT_EQ(t.flammability()[1], 0.8);
    EXPECT_EQ(t.generator(), "mallard-test-fixture-fpi 1");
    EXPECT_EQ(t.fields().size(), FIXTURE_FIELDS.size() + 4);
    const Table::Field * speed = t.field("SL");
    const Table::Field * thickness = t.field("DELTA_L");
    ASSERT_NE(speed, nullptr);
    ASSERT_NE(thickness, nullptr);
    EXPECT_EQ(speed->axes, (std::vector<std::string>{"Z", "SZ"}));
    EXPECT_EQ(speed->units, "m s-1");
    EXPECT_EQ(thickness->units, "m");
    EXPECT_EQ(speed->value(2 * 3 + 0), 1.2);   // Z = 0.3, SZ = 0
    EXPECT_EQ(speed->value(2 * 3 + 2), 0.6);   // Z = 0.3, SZ = 1
    EXPECT_EQ(thickness->value(4 * 3 + 0), 1.0e-4);
    EXPECT_TRUE(Table::read(FIXTURE).flame().empty());
}

// A float32 table packs float32 records holding bitwise the values HDF5 reads, and looks up as its
// float64 source to float32 rounding; a float64 table never packs into float32: catches float32
// fields widened, mis-ordered or rounded twice, and silent narrowing.
TEST(FlameletTableTest, Float32TablesPackFloat32Records) {
    const Table t32 = Table::read(FIXTURE_F32);
    const Table t64 = Table::read(FIXTURE);
    ASSERT_TRUE(t32.single(FIXTURE_FIELDS));
    const flamelet::TableView<3, float, Kokkos::HostSpace> h = t32.pack<3, float>(FIXTURE_FIELDS);
    const size_t nf = FIXTURE_FIELDS.size();
    for (size_t k = 0; k < nf; k++) {
        const std::vector<float> expected = h5_field32(FIXTURE_F32, FIXTURE_FIELDS[k]);
        ASSERT_EQ(h.values.size(), expected.size() * nf);
        for (size_t node = 0; node < expected.size(); node++) {
            EXPECT_EQ(std::memcmp(&h.values(node * nf + k), &expected[node], sizeof(float)), 0) << FIXTURE_FIELDS[k];
        }
    }
    const auto q = fixture_points(1222);
    const auto f32 = lookup_device(flamelet::on_device(h), q, first_fields(nf));
    const auto f64 = lookup_device(flamelet::on_device(t64.pack<3>(FIXTURE_FIELDS)), q, first_fields(nf));
    for (size_t k = 0; k < nf; k++) {
        double scale = 0.0;
        for (const double v : t64.field(FIXTURE_FIELDS[k])->values) scale = std::max(scale, std::abs(v));
        for (size_t i = 0; i < q.size(); i++) {
            EXPECT_NEAR(f32[i * nf + k], f64[i * nf + k], 1.2e-7 * scale) << FIXTURE_FIELDS[k] << " at query " << i;
        }
    }
    expect_refused([&] { t64.pack<3, float>(FIXTURE_FIELDS); }, "is float64, where this lookup reads float32");
}

// Files that break the format or the contract are refused with the file and the reason, never
// read as garbage: catches a check that is dropped or that tests the wrong thing.
TEST(FlameletTableTest, RefusesMalformedTables) {
    auto refused = [&](const std::string & name, const std::function<void(hid_t)> & edit, const std::string & reason,
                       const std::string & source = FIXTURE) {
        const std::string file = (rank_scratch_dir() / name).string();
        std::filesystem::copy_file(source, file, std::filesystem::copy_options::overwrite_existing);
        {
            const std::lock_guard<std::mutex> lock(h5::mutex());
            const h5::Handle h5(H5Fopen(file.c_str(), H5F_ACC_RDWR, H5P_DEFAULT), H5Fclose, "opening " + file);
            edit(h5);
        }
        try {
            Table::read(file);
            ADD_FAILURE() << name << " was read";
        } catch (const std::runtime_error & e) {
            const std::string what = e.what();
            EXPECT_NE(what.find(file), std::string::npos) << what;
            EXPECT_NE(what.find(reason), std::string::npos) << name << ": " << what;
        }
    };
    auto on = [](const std::string & path, const std::function<void(hid_t)> & edit) {
        return [path, edit](const hid_t h5) {
            const h5::Handle object(H5Oopen(h5, path.c_str(), H5P_DEFAULT), H5Oclose, path);
            edit(object);
        };
    };
    auto set_text = [](const hid_t object, const char * attribute, const std::string & value) {
        if (H5Aexists(object, attribute) > 0) h5::check(H5Adelete(object, attribute), attribute);
        h5::write_string_scalar_attribute(object, attribute, value);
    };
    auto set_texts = [](const hid_t object, const char * attribute, const std::vector<std::string> & values) {
        h5::check(H5Adelete(object, attribute), attribute);
        h5::write_strings_attribute(object, attribute, values);
    };
    auto set_number = [](const hid_t parent, const char * group, const char * attribute, const double value) {
        const h5::Handle g(H5Oopen(parent, group, H5P_DEFAULT), H5Oclose, group);
        h5::set_attribute(g, attribute, value);
    };
    auto remove = [](const std::string & path) {
        return [path](const hid_t h5) { h5::check(H5Ldelete(h5, path.c_str(), H5P_DEFAULT), "delete " + path); };
    };
    auto move = [](const std::string & from, const std::string & to) {
        return [from, to](const hid_t h5) {
            h5::check(H5Lmove(h5, from.c_str(), h5, to.c_str(), H5P_DEFAULT, H5P_DEFAULT), "move " + from);
        };
    };
    auto drop = [](const std::string & path, const char * attribute) {
        return [path, attribute](const hid_t h5) {
            const h5::Handle object(H5Oopen(h5, path.c_str(), H5P_DEFAULT), H5Oclose, path);
            h5::check(H5Adelete(object, attribute), attribute);
        };
    };
    // Value i (C order) of a dataset
    auto set_value = [](const std::string & path, const hsize_t i, const double v) {
        return [path, i, v](const hid_t h5) {
            const h5::Handle data(H5Dopen2(h5, path.c_str(), H5P_DEFAULT), H5Dclose, path);
            const h5::Handle space(H5Dget_space(data), H5Sclose, "space");
            std::vector<hsize_t> dims(static_cast<size_t>(H5Sget_simple_extent_ndims(space))), at(dims.size());
            H5Sget_simple_extent_dims(space, dims.data(), nullptr);
            hsize_t rest = i;
            for (size_t a = dims.size(); a-- > 0;) {
                at[a] = rest % dims[a];
                rest /= dims[a];
            }
            h5::check(H5Sselect_elements(space, H5S_SELECT_SET, 1, at.data()), "select");
            const hsize_t one = 1;
            const h5::Handle memory(H5Screate_simple(1, &one, nullptr), H5Sclose, "memory");
            h5::check(H5Dwrite(data, H5T_NATIVE_DOUBLE, memory, space, H5P_DEFAULT, &v), "write");
        };
    };
    // Writes /fields/<name>, replacing any, as a float64 dataset of the given axes holding value, chunked and
    // shuffled if filtered
    auto put_field = [](const std::string & name, const std::vector<std::string> & axes, const std::vector<hsize_t> & dims,
                        const bool filtered, const std::string & units = "kg m-3", const double value = 0.1) {
        return [=](const hid_t h5) {
            const std::string path = "fields/" + name;
            if (H5Lexists(h5, path.c_str(), H5P_DEFAULT) > 0) h5::check(H5Ldelete(h5, path.c_str(), H5P_DEFAULT), "delete " + path);
            const h5::Handle space(H5Screate_simple(static_cast<int>(dims.size()), dims.data(), nullptr), H5Sclose, "space");
            const h5::Handle dcpl(H5Pcreate(H5P_DATASET_CREATE), H5Pclose, "dcpl");
            if (filtered) {
                h5::check(H5Pset_chunk(dcpl, static_cast<int>(dims.size()), dims.data()), "chunk");
                h5::check(H5Pset_shuffle(dcpl), "shuffle");
            }
            const h5::Handle data(H5Dcreate2(h5, path.c_str(), H5T_IEEE_F64LE, space, H5P_DEFAULT, dcpl, H5P_DEFAULT),
                                  H5Dclose, path);
            hsize_t n = 1;
            for (const hsize_t d : dims) n *= d;
            const std::vector<double> values(n, value);
            h5::check(H5Dwrite(data, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, values.data()), "write");
            h5::write_strings_attribute(data, "axes", axes);
            h5::write_string_scalar_attribute(data, "units", units);
        };
    };

    const std::string truncated = (rank_scratch_dir() / "truncated.h5").string();
    std::filesystem::copy_file(FIXTURE, truncated, std::filesystem::copy_options::overwrite_existing);
    std::filesystem::resize_file(truncated, std::filesystem::file_size(truncated) - 8);
    const std::string text = (rank_scratch_dir() / "text.h5").string();
    std::ofstream(text) << "mallard-table 1\n";
    for (const std::string & file : {truncated, text}) {
        expect_refused([&] { Table::read(file); }, file + ": it is not an HDF5 file, or it is damaged");
    }
    refused("format.h5", [&](hid_t h5) { set_text(h5, "format", "mallard-mesh"); }, "it is not a Mallard table");
    refused("version.h5", [&](hid_t h5) { set_number(h5, ".", "version", 2.0); },
            "a Mallard table of version 2, which this version of Mallard does not read");
    refused("model.h5", [&](hid_t h5) { set_text(h5, "model", "fgm"); },
            "model \"fgm\" is not supported by this version of Mallard (supported: fpv, fpi)");
    refused("thermo.h5", [&](hid_t h5) { set_text(h5, "thermodynamics", "low-mach"); },
            "thermodynamics \"low-mach\" is not supported");
    refused("pressure.h5", drop(".", "pressure"), "no valid attribute \"pressure\" on /");
    refused("nan.h5", set_value("fields/T0", 7, std::nan("")), "the value of field \"T0\" at node 7 is not finite");
    refused("units.h5", on("fields/MU", [&](hid_t d) { set_text(d, "units", "P"); }),
            "the field \"MU\" is in \"P\", where Mallard reads \"Pa s\"");
    refused("missing.h5", move("fields/KAPPA", "fields/CONDUCTIVITY"), "it has no field \"KAPPA\"");
    refused("old_name.h5", move("fields/RHO0", "fields/rho0"), "the field name \"rho0\" is not of the form [A-Z][A-Z0-9_]*");
    refused("species.h5", [&](hid_t h5) { set_texts(h5, "species", {"H2", "O2", "H2O"}); }, "\"Y_N2\" is not of a species");
    refused("axis.h5", remove("axes/LAMBDA"), "no valid dataset /axes/LAMBDA");
    refused("range.h5", set_value("axes/SZ", 2, 1.5),
            "axis 1 of a table of model \"fpv\" is \"SZ\", in units \"1\", from 0 to at most 1");
    refused("end.h5", set_value("axes/LAMBDA", 3, 0.9), "axis 2 of a table of model \"fpv\" is \"LAMBDA\"");
    refused("transform.h5", on("axes/LAMBDA", [&](hid_t d) { set_text(d, "transform", "identity"); }),
            "the axis \"LAMBDA\" maps \"C\" by \"identity\", where Mallard's map for model \"fpv\" takes \"C\" by "
            "\"bounds\"");
    refused("of.h5", on("axes/SZ", [&](hid_t d) { set_text(d, "of", "LAMBDA"); }),
            "the axis \"SZ\" is a normalized variance of \"LAMBDA\", which is not an axis before it");
    refused("quantity.h5", on("axes/LAMBDA", [&](hid_t d) { set_text(d, "quantity", "H"); }),
            "it has no field \"H_MIN\", a bound of \"H\" for the axis \"LAMBDA\"");
    refused("shape.h5", on("fields/C_MAX", [&](hid_t d) { set_texts(d, "axes", {"Z", "SZ", "LAMBDA"}); }),
            "its field \"C_MAX\" has shape (5, 3), where its axes (Z, SZ, LAMBDA) need (5, 3, 4)");
    refused("order.h5", on("fields/C_MAX", [&](hid_t d) { set_texts(d, "axes", {"SZ", "Z"}); }),
            "the axes of the field \"C_MAX\" (SZ, Z) are not in the order of the table's");
    refused("rank.h5", put_field("C_MAX", {"Z", "SZ", "LAMBDA"}, {5, 3, 4}, false),
            "the field \"C_MAX\" is on the axes (Z, SZ, LAMBDA), where the bounds of the axis \"LAMBDA\" are on the "
            "axes before it (Z, SZ)");
    refused("reduced.h5", put_field("RHO0", {"Z", "SZ"}, {5, 3}, false),
            "the field \"RHO0\" is on the axes (Z, SZ), where Mallard reads it on (Z, SZ, LAMBDA)");
    refused("filtered.h5", put_field("RHO0", {"Z", "SZ", "LAMBDA"}, {5, 3, 4}, true),
            "its field \"RHO0\" is stored with filters");
    refused("crossed.h5", set_value("fields/C_MAX", 4, -0.01), "C_MAX is below C_MIN at node 4 of (Z, SZ)");
    refused("transport.h5", drop("model_data", "transport"), "no valid attribute \"transport\" on /model_data");
    for (const std::string typo : {"unity_lewis", ""}) {
        refused("transport_value.h5", on("model_data", [&](hid_t g) { set_text(g, "transport", typo); }),
                "its attribute \"transport\" on /model_data is \"" + typo + "\", which is not a transport model of the "
                "format (unity-lewis, mixture-averaged, multicomponent)");
    }
    refused("old_layout.h5",
            [&](hid_t h5) {
                h5::check(H5Adelete(h5, "axes"), "axes");
                move("fields/T0", "values")(h5);
            },
            "its layout (one packed dataset /values, no attribute \"axes\" on /) predates the revision of the format");
    refused("empty_species.h5",
            [&](hid_t h5) {
                h5::check(H5Adelete(h5, "species"), "species");
                const hsize_t zero = 0;
                const h5::Handle space(H5Screate_simple(1, &zero, nullptr), H5Sclose, "space");
                h5::Handle(H5Acreate2(h5, "species", H5T_IEEE_F64LE, space, H5P_DEFAULT, H5P_DEFAULT), H5Aclose, "species");
            },
            "its attribute \"species\" on / is an empty array of numbers, not of strings: h5py writes an empty Python "
            "list as float64");
    refused("sha.h5", on("provenance/mechanism", [&](hid_t g) { set_text(g, "sha256", "x"); }),
            "\"sha256\" on /provenance/mechanism");
    refused("generator.h5", move("provenance/generator", "provenance/writer"), "no valid group /provenance/generator");
    refused("input.h5", remove("provenance/input"), "no valid dataset /provenance/input");
    refused("dependencies.h5", remove("provenance/dependencies"), "no valid group /provenance/dependencies");
    refused("Zst.h5", [&](hid_t h5) { set_number(h5, "model_data", "stoichiometric_mixture_fraction", 1.3); },
            "attribute \"stoichiometric_mixture_fraction\" on /model_data");
    refused("gamma.h5", set_value("fields/GAMMA0", 5, 0.9), "the field \"GAMMA0\" is not above 1 at node 5");
    refused("fraction.h5", set_value("fields/Y_O2", 3, 1.5), "the field \"Y_O2\" is outside [0, 1] at node 3");
    refused("weights.h5", on("model_data/progress_variable", [&](hid_t g) { set_text(g, "H2O", "1"); }),
            "attribute \"H2O\" on /model_data/progress_variable");
    refused("stream.h5", [&](hid_t h5) { set_number(h5, "model_data/streams/fuel/Y", "H2", 1.1); },
            "the mass fraction of H2 in /model_data/streams/fuel/Y is not in [0, 1]");
    refused("stream_sum.h5", [&](hid_t h5) { set_number(h5, "model_data/streams/fuel/Y", "H2", 0.2); },
            "the mass fractions of /model_data/streams/fuel/Y sum to 1.1, not 1");
    refused("weighs.h5", [&](hid_t h5) { set_number(h5, "model_data/progress_variable", "OH", 1.0); },
            "its progress variable weighs OH, which is not in its species block");
    refused("weighted.h5", set_value("fields/Y_H2O", 5, 0.9),
            "its progress variable C = C_MIN + LAMBDA (C_MAX - C_MIN) (0.02) is not the weighted sum of its mass "
            "fractions sum_k w_k Y_k (0.9)");
    refused("fpi_flame.h5", on("model_data", [&](hid_t g) { set_text(g, "flame", "counterflow"); }),
            "its attribute \"flame\" on /model_data is \"counterflow\", which is not a premixed flame of the format "
            "(free, burner)", FIXTURE_FPI);
    refused("fpi_no_flame.h5", drop("model_data", "flame"), "no valid attribute \"flame\" on /model_data", FIXTURE_FPI);
    refused("fpi_limits.h5", [&](hid_t h5) { set_number(h5, "model_data", "flammability", 0.05); },
            "its attribute \"flammability\" on /model_data is not two increasing", FIXTURE_FPI);
    refused("fpi_no_limits.h5", drop("model_data", "flammability"), "no valid attribute \"flammability\" on /model_data",
            FIXTURE_FPI);
    refused("fpi_speed.h5", set_value("fields/SL", 4, -0.1), "the field \"SL\" is negative at node 4", FIXTURE_FPI);
    refused("fpi_thickness.h5", set_value("fields/DELTA_L", 0, 0.0), "the field \"DELTA_L\" is not positive at node 0",
            FIXTURE_FPI);
    refused("fpi_speed_units.h5", on("fields/SL", [&](hid_t d) { set_text(d, "units", "cm s-1"); }),
            "the field \"SL\" is in \"cm s-1\", where Mallard reads \"m s-1\"", FIXTURE_FPI);
    refused("fpi_speed_axes.h5", put_field("SL", {"Z", "SZ", "LAMBDA"}, {5, 3, 4}, false, "m s-1"),
            "the field \"SL\" is on the axes (Z, SZ, LAMBDA), where Mallard reads it on (Z, SZ)", FIXTURE_FPI);
    refused("retired_tag.h5", [&](hid_t h5) { set_text(h5, "model", "fpv-h"); },
            "its model \"fpv-h\" is the retired tag of heat-loss tables, which are \"fpv\" tables with the axis H_NORM",
            FIXTURE_HEAT_LOSS);
    refused("heat_loss_quantity.h5", on("axes/H_NORM", [&](hid_t d) { set_text(d, "transform", "identity"); }),
            "the axis \"H_NORM\" maps \"H\" by \"identity\", where Mallard's map for model \"fpv\" takes \"H\" by "
            "\"bounds\"", FIXTURE_HEAT_LOSS);
    refused("heat_loss_units.h5", on("fields/H_MIN", [&](hid_t d) { set_text(d, "units", "J mol-1"); }),
            "the field \"H_MIN\" is in \"J mol-1\", where Mallard reads \"J kg-1\"", FIXTURE_HEAT_LOSS);
    refused("heat_loss_bounds.h5", move("fields/H_MAX", "fields/H_TOP"),
            "it has no field \"H_MAX\", a bound of \"H\" for the axis \"H_NORM\"", FIXTURE_HEAT_LOSS);
    refused("heat_loss_crossed.h5", set_value("fields/H_MAX", 4, -1.0e6), "H_MAX is below H_MIN at node 4 of (Z, SZ)",
            FIXTURE_HEAT_LOSS);
    refused("heat_loss_progress_axes.h5",
            [&](hid_t h5) {
                put_field("C_MIN", {"Z", "SZ"}, {5, 3}, false, "1", 0.0)(h5);
                put_field("C_MAX", {"Z", "SZ"}, {5, 3}, false, "1", 0.1)(h5);
            },
            "the field \"C_MIN\" is on the axes (Z, SZ), where the bounds of the axis \"LAMBDA\" are on the axes "
            "before it (Z, SZ, H_NORM)", FIXTURE_HEAT_LOSS);

    // A species source is OMEGA_Y_<species>, the species part in the mechanism's spelling; OMEGA_<species> of a
    // species that is no name is not a field name, so that OMEGA_C stays the source of C whatever the species
    const std::vector<hsize_t> full = {5, 3, 4};
    auto with_species = [&](const std::string & source) {
        return [&, source](hid_t h5) {
            set_texts(h5, "species", {"H2", "O2", "H2O", "N2", "CH2(S)"});
            put_field("Y_CH2(S)", {"Z", "SZ", "LAMBDA"}, full, false, "1", 0.0)(h5);
            put_field(source, {"Z", "SZ", "LAMBDA"}, full, false, "kg m-3 s-1", 0.0)(h5);
        };
    };
    refused("species_source.h5", with_species("OMEGA_CH2(S)"), "the field name \"OMEGA_CH2(S)\" is not of the form");
    const std::string sources = (rank_scratch_dir() / "species_sources.h5").string();
    std::filesystem::copy_file(FIXTURE, sources, std::filesystem::copy_options::overwrite_existing);
    {
        const std::lock_guard<std::mutex> lock(h5::mutex());
        const h5::Handle h5(H5Fopen(sources.c_str(), H5F_ACC_RDWR, H5P_DEFAULT), H5Fclose, "opening " + sources);
        with_species("OMEGA_Y_CH2(S)")(h5);
        put_field("OMEGA_Y_CH2(S)_PROD", {"Z", "SZ", "LAMBDA"}, full, false, "kg m-3 s-1", 0.0)(h5);
    }
    EXPECT_EQ(Table::read(sources).species().back(), "CH2(S)");

    // fpi takes the heat-loss axis as fpv does, its SL and DELTA_L still on (Z, SZ)
    const std::string premixed = (rank_scratch_dir() / "heat_loss_fpi.h5").string();
    std::filesystem::copy_file(FIXTURE_HEAT_LOSS, premixed, std::filesystem::copy_options::overwrite_existing);
    {
        const std::lock_guard<std::mutex> lock(h5::mutex());
        const h5::Handle h5(H5Fopen(premixed.c_str(), H5F_ACC_RDWR, H5P_DEFAULT), H5Fclose, "opening " + premixed);
        set_text(h5, "model", "fpi");
        on("model_data", [&](hid_t g) {
            set_text(g, "flame", "free");
            h5::write_array_attribute(g, "flammability", std::vector<double>{0.05, 0.8});
        })(h5);
        put_field("SL", {"Z", "SZ"}, {5, 3}, false, "m s-1", 1.0)(h5);
        put_field("DELTA_L", {"Z", "SZ"}, {5, 3}, false, "m", 1e-4)(h5);
    }
    const Table premixed_table = Table::read(premixed);
    EXPECT_EQ(premixed_table.model(), "fpi");
    EXPECT_TRUE(premixed_table.heat_loss());

    const Table fixture_table = Table::read(FIXTURE);
    const size_t n_Z = fixture_table.axes()[0].nodes.size(), n_Lambda = fixture_table.axes()[2].nodes.size();
    std::vector<Table::Field> fields;
    for (Table::Field f : fixture_table.fields()) {
        f.axes = f.axes.size() == 3 ? std::vector<std::string>{"Z", "LAMBDA"} : std::vector<std::string>{"Z"};
        f.values.assign(f.axes.size() == 2 ? n_Z * n_Lambda : n_Z, 0.0);
        fields.push_back(f);
    }
    const Table two_axes("fpv", "saghafian2015", {fixture_table.axes()[0], fixture_table.axes()[2]}, fields, "two axes");
    expect_refused([&] { two_axes.fpv({"RHO0"}); },
                   "a table of model \"fpv\" has 3 axes (Z, SZ, LAMBDA), or with heat loss 4 (Z, SZ, H_NORM, LAMBDA), "
                   "where this one has 2");
}

#else

// A build without HDF5 refuses a table with an input error that says how to get HDF5, rather than
// failing to parse it: catches the reader compiled out silently.
TEST(FlameletTableTest, ReadingNeedsHdf5) {
    try {
        Table::read(FIXTURE);
        ADD_FAILURE() << "a table was read without HDF5";
    } catch (const InputError & e) {
        const std::string what = e.what();
        EXPECT_NE(what.find(FIXTURE), std::string::npos) << what;
        EXPECT_NE(what.find("this build has no HDF5. Rebuild with -DMallard_ENABLE_HDF5=ON"), std::string::npos) << what;
    }
}

#endif
