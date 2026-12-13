/**
 * @file synthetic_inflow_test.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Synthetic turbulence of characteristic inlets: statistics at the
 *        inlet plane, determinism, restarts.
 * @version 0.1
 * @date 2026-10-05
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include <gtest/gtest.h>
#include <Kokkos_Core.hpp>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "boundary_fields.h"
#include "data_paths.h"
#include "solver.h"
#include "synthetic_inflow.h"
#include "test_fixtures.h"
#include "scratch.h"

namespace {

/** @brief The synthetic turbulence of an inlet entry, read and made as the solver makes it. */
SyntheticInflow inflow_of(const Input & boundary, const std::string & where, uint64_t stream, const Mesh & mesh,
                          const std::vector<uint32_t> & faces, const std::vector<FacePoint> & points,
                          const std::vector<int32_t> & chars) {
    return SyntheticInflow(SyntheticInflow::read(boundary, where), InletProfile(boundary, where), stream, mesh, faces,
                           points, chars);
}

constexpr double U0 = 1.0;

/** @brief Reynolds stress list of the input: [xx, yy, (zz,) xy(, xz, yz)]. */
std::string stress_list(double xx, double yy, double zz, double xy) {
    std::ostringstream s;
    s.precision(17);
    if constexpr (N_DIM == 3) {
        s << "[" << xx << ", " << yy << ", " << zz << ", " << xy << ", 0.0, 0.0]";
    } else {
        (void)zz;
        s << "[" << xx << ", " << yy << ", " << xy << "]";
    }
    return s.str();
}

/** @brief Box mesh with the inlet "left" at x = 0, periodic across it. */
std::shared_ptr<Mesh> inlet_mesh(uint32_t n, double width) {
    std::ostringstream s;
    s.precision(17);
    s << "[mesh]\ntype = \"cartesian\"\nNx = 4\nNy = " << n << "\nLx = 0.5\nLy = " << width << "\n";
    if constexpr (N_DIM == 3) s << "Nz = " << n << "\nLz = " << width << "\n[[periodic]]\nzones = [\"bottom\", \"top\"]\n[[periodic]]\nzones = [\"back\", \"front\"]\n";
    else s << "[[periodic]]\nzones = [\"bottom\", \"top\"]\n";
    auto mesh = std::make_shared<Mesh>();
    mesh->init(parse_toml(s.str()));
    mesh->copy_host_to_device();
    return mesh;
}

std::vector<uint32_t> zone_faces(Mesh & mesh, const std::string & name) {
    FaceZone * zone = mesh.get_face_zone(name);
    std::vector<uint32_t> faces;
    for (uint32_t i = 0; i < zone->n_faces(); i++) faces.push_back(zone->h_faces(i));
    return faces;
}

/** @brief The faces' centers as points of boundary expressions. */
std::vector<FacePoint> points_of(const Mesh & mesh, const std::vector<uint32_t> & faces) {
    std::vector<FacePoint> points;
    for (const uint32_t f : faces) {
        Point x{};
        for (size_t d = 0; d < N_DIM; d++) x[d] = double(mesh.h_face_coords(f, d));
        points.emplace_back(x);
    }
    return points;
}

struct Sampled {
    std::vector<uint32_t> faces;
    std::vector<std::vector<std::array<double, N_DIM>>> u;  // [time][face]
};

/** @brief Inlet velocities of the generator of boundary at n_t times dt apart. */
Sampled sample(const std::string & boundary, Mesh & mesh, uint32_t n_t, double dt) {
    Sampled s;
    s.faces = zone_faces(mesh, "left");
    std::vector<int32_t> chars(s.faces.size());
    for (size_t i = 0; i < chars.size(); i++) chars[i] = static_cast<int32_t>(i);
    SyntheticInflow inflow = inflow_of(parse_toml(boundary), "inlet", 0, mesh, s.faces, points_of(mesh, s.faces), chars);
    Kokkos::View<rtype *[N_DIM]> target("target", s.faces.size());
    auto h_target = Kokkos::create_mirror_view(target);
    for (uint32_t k = 0; k < n_t; k++) {
        inflow.fill(k * dt, target);
        Kokkos::deep_copy(h_target, target);
        s.u.emplace_back(s.faces.size());
        for (size_t i = 0; i < s.faces.size(); i++) {
            for (size_t d = 0; d < N_DIM; d++) s.u.back()[i][d] = double(h_target(i, d));
        }
    }
    return s;
}

/** @brief Integral of a correlation sampled at spacing h, up to its first zero crossing. */
double integral_scale(const std::vector<double> & rho, double h) {
    double sum = 0.0;
    for (size_t k = 1; k < rho.size(); k++) {
        if (rho[k] <= 0.0) break;
        sum += 0.5 * (rho[k - 1] + rho[k]) * h;
    }
    return sum;
}

} // namespace

TEST(SyntheticInflowTest, InletPlaneReproducesTargetStressesAndScales) {
    // Anisotropic stress with a shear component, and different integral scales per
    // component and direction: (component, direction) = (u, x), (u, y), ...
    const double width = 2.0, Lx_u = 0.5, Ly_u = 0.2, Ly_v = 0.12;
    const double R_xx = 0.04, R_yy = 0.01, R_zz = 0.02, R_xy = -0.012;
    std::ostringstream b;
    b.precision(17);
    b << "name = \"left\"\ntype = \"inlet_state\"\nu = [" << U0 << ", 0.0" << (N_DIM == 3 ? ", 0.0" : "") << "]\n"
      << "p = 1.0\nT = 1.0\nnscbc.L = 1.0\n[turbulence]\nreynolds_stress = " << stress_list(R_xx, R_yy, R_zz, R_xy)
      // The plane mode removed by zero_net_flux carries about 4 L_y L_z / A of R_xx (2 L_y / W in 2D)
      << "\nzero_net_flux = false\n";
    if constexpr (N_DIM == 3) {
        b << "length_scale = [[" << Lx_u << ", " << Ly_u << ", 0.15], [0.3, " << Ly_v << ", 0.1], [0.3, 0.15, 0.1]]\n";
    } else {
        b << "length_scale = [[" << Lx_u << ", " << Ly_u << "], [0.3, " << Ly_v << "]]\n";
    }
    const uint32_t n = 40;
    auto mesh = inlet_mesh(n, width);
    const double dt = 0.02;
    const uint32_t n_t = (N_DIM == 3) ? 3000 : 20000;
    const Sampled s = sample(b.str(), *mesh, n_t, dt);
    const size_t n_f = s.faces.size();

    // One-point statistics pooled over faces and times
    double mean[N_DIM] = {}, cov[N_DIM][N_DIM] = {};
    for (const auto & row : s.u) {
        for (const auto & u : row) {
            for (size_t i = 0; i < N_DIM; i++) mean[i] += u[i];
        }
    }
    for (double & m : mean) m /= double(n_t * n_f);
    for (const auto & row : s.u) {
        for (const auto & u : row) {
            for (size_t i = 0; i < N_DIM; i++) {
                for (size_t j = 0; j < N_DIM; j++) cov[i][j] += (u[i] - mean[i]) * (u[j] - mean[j]);
            }
        }
    }
    for (auto & r : cov) {
        for (double & c : r) c /= double(n_t * n_f);
    }
    EXPECT_NEAR(mean[0], U0, 0.01);
    EXPECT_NEAR(mean[1], 0.0, 0.01);
    EXPECT_NEAR(cov[0][0] / R_xx, 1.0, 0.05);
    EXPECT_NEAR(cov[1][1] / R_yy, 1.0, 0.05);
    EXPECT_NEAR(cov[0][1] / R_xy, 1.0, 0.07);
    if constexpr (N_DIM == 3) {
        EXPECT_NEAR(cov[2][2] / R_zz, 1.0, 0.05);
        EXPECT_NEAR(cov[0][2], 0.0, 0.03 * std::sqrt(R_xx * R_zz));
    }

    // Transverse integral scales along y: u alone holds the first filtered field
    // (Lund's lower-triangular factor), so its scales are those of component 0
    // Faces on the lattice of the inlet: index by (row along y, column along z)
    const double h = width / n;
    std::vector<size_t> at(size_t(n) * n, 0);
    std::vector<uint32_t> iy(n_f), iz(n_f, 0);
    for (size_t i = 0; i < n_f; i++) {
        iy[i] = static_cast<uint32_t>(std::floor(double(mesh->h_face_coords(s.faces[i], 1)) / h));
        if constexpr (N_DIM == 3) iz[i] = static_cast<uint32_t>(std::floor(double(mesh->h_face_coords(s.faces[i], 2)) / h));
        at[size_t(iy[i]) * n + iz[i]] = i;
    }
    std::vector<double> rho_y(n / 2, 0.0);
    std::vector<double> rho_t(60, 0.0);
    for (size_t i = 0; i < n_f; i++) {
        for (uint32_t lag = 0; lag < n / 2; lag++) {
            const size_t j = at[size_t((iy[i] + lag) % n) * n + iz[i]];
            for (uint32_t t = 0; t < n_t; t++) rho_y[lag] += (s.u[t][i][0] - mean[0]) * (s.u[t][j][0] - mean[0]);
        }
        for (uint32_t lag = 0; lag < rho_t.size(); lag++) {
            double sum = 0.0;
            for (uint32_t t = 0; t + lag < n_t; t++) sum += (s.u[t][i][0] - mean[0]) * (s.u[t + lag][i][0] - mean[0]);
            rho_t[lag] += sum / double(n_t - lag);
        }
    }
    for (double & r : rho_y) r /= double(n_f * n_t) * cov[0][0];
    for (double & r : rho_t) r /= double(n_f) * cov[0][0];
    std::printf("inlet plane: R_xx %.4f R_yy %.4f R_xy %.4f R_zz %.4f (target %.4f %.4f %.4f %.4f), "
                "L_y(u) %.4f (%.4f), U_c T(u) %.4f (%.4f)\n", cov[0][0], cov[1][1], cov[0][1],
                N_DIM == 3 ? cov[N_DIM - 1][N_DIM - 1] : 0.0, R_xx, R_yy, R_xy, R_zz, integral_scale(rho_y, h), Ly_u,
                integral_scale(rho_t, dt) * U0, Lx_u);
    EXPECT_NEAR(integral_scale(rho_y, h) / Ly_u, 1.0, 0.1);
    // Taylor's hypothesis: the integral time scale is L_x / U_c
    EXPECT_NEAR(integral_scale(rho_t, dt) * U0 / Lx_u, 1.0, 0.12);
}

namespace {

std::string isotropic_inlet(bool zero_net_flux) {
    std::ostringstream b;
    b << "name = \"left\"\ntype = \"inlet_state\"\nu = [1.0, 0.0" << (N_DIM == 3 ? ", 0.0" : "") << "]\n"
      << "p = 1.0\nT = 1.0\nnscbc.L = 1.0\n[turbulence]\nreynolds_stress = " << stress_list(0.01, 0.01, 0.01, 0.0) << "\n"
      << "length_scale = 0.3\nzero_net_flux = " << (zero_net_flux ? "true" : "false") << "\n";
    return b.str();
}

/** @brief Area-weighted mean of the normal velocity fluctuation over the inlet at every sampled time. */
std::vector<double> net_flux(const Sampled & s, const Mesh & mesh) {
    std::vector<double> q;
    for (const auto & row : s.u) {
        double sum = 0.0, area = 0.0;
        for (size_t i = 0; i < s.faces.size(); i++) {
            sum += double(mesh.h_face_area(s.faces[i])) * (row[i][0] - 1.0);
            area += double(mesh.h_face_area(s.faces[i]));
        }
        q.push_back(sum / area);
    }
    return q;
}

constexpr double P_DUCT = 1.0 / 1.4 / 0.09;  // Mach 0.3 at u = 1, rho = 1

/** @brief Box with a turbulent inlet_state with nscbc at x = 0 and an outlet_pressure with nscbc at x = Lx, periodic across. */
std::string duct_input(const std::string & dir, const std::string & init, uint32_t n_steps) {
    std::ostringstream s;
    s.precision(17);
    s << "[run]\nn_steps = " << n_steps << "\ncfl = 0.5\n"
      << "[mesh]\ntype = \"cartesian\"\nNx = 10\nNy = 6\nLx = 1.0\nLy = 0.6\n"
      << (N_DIM == 3 ? "Nz = 6\nLz = 0.6\n[[periodic]]\nzones = [\"bottom\", \"top\"]\n[[periodic]]\nzones = [\"back\", \"front\"]\n" : "[[periodic]]\nzones = [\"bottom\", \"top\"]\n")
      << "[initialize]\n" << init
      << "[[boundaries]]\nname = \"left\"\ntype = \"inlet_state\"\nu = [\"1.0 + 0.1 * y\", 0.0"
      << (N_DIM == 3 ? ", 0.0" : "") << "]\np = " << P_DUCT << "\nT = 1.0\nnscbc.L = 1.0\n"
      << "[boundaries.turbulence]\nreynolds_stress = " << stress_list(0.01, 0.005, 0.005, -0.002)
      << "\nlength_scale = 0.2\nseed = 7\n"
      << "[[boundaries]]\nname = \"right\"\ntype = \"outlet_pressure\"\np = " << P_DUCT << "\nnscbc.L = 1.0\n"
      << "[numerics]\nriemann_solver = \"HLLC\"\ntime_integrator = \"SSPRK3\"\n"
      << "[numerics.face_reconstruction]\ntype = \"MUSCL\"\n"
      << "[physics]\ntype = \"navier_stokes\"\nmu = 0.002\nPr = 0.72\ngamma = 1.4\np_ref = " << P_DUCT
      << "\nT_ref = 1.0\nrho_ref = 1.0\n"
      << "[output]\ncheck_interval = 1000000\n"
      << "[[write_data]]\nprefix = \"" << dir << "/restart\"\nformat = \"restart\"\ninterval = 20\n";
    return s.str();
}

std::string duct_constant() {
    std::ostringstream s;
    s.precision(17);
    s << "type = \"constant\"\nu = [1.0, 0.0" << (N_DIM == 3 ? ", 0.0" : "") << "]\np = " << P_DUCT << "\nT = 1.0\n";
    return s.str();
}

} // namespace

TEST(SyntheticInflowTest, ZeroNetFluxRemovesThePlaneAcousticMode) {
    // The inlet's area-averaged normal velocity drives a plane acoustic wave;
    // the default removes it from the fluctuations exactly
    auto mesh = inlet_mesh(24, 1.0);
    const Sampled with = sample(isotropic_inlet(true), *mesh, 200, 0.03);
    const Sampled without = sample(isotropic_inlet(false), *mesh, 200, 0.03);
    double max_with = 0.0, rms_without = 0.0;
    for (double q : net_flux(with, *mesh)) max_with = std::max(max_with, std::abs(q));
    for (double q : net_flux(without, *mesh)) rms_without += q * q / 200.0;
    rms_without = std::sqrt(rms_without);
    EXPECT_LT(max_with, precision_tol(1e-14, 1e-6));
    // Without it, the plane average fluctuates by about u' / sqrt(number of eddies across the inlet)
    EXPECT_GT(rms_without, 0.003);
}

namespace {

/** @brief isotropic_inlet with the streamwise mean velocity u_x (a number or an expression). */
std::string inlet_with_mean(const std::string & u_x, bool zero_net_flux) {
    std::string b = isotropic_inlet(zero_net_flux);
    const std::string steady = "u = [1.0,";
    b.replace(b.find(steady), steady.size(), "u = [" + u_x + ",");
    return b;
}

} // namespace

TEST(SyntheticInflowTest, FluctuationsRideOnAMeanOfTime) {
    // The mean of t comes from TimedInletTargets, the fluctuations from the
    // generator on top of it: they are those of the steady inlet of the same
    // mean at t = 0 (and so the same convection velocity), whatever the mean
    const double A = 0.5, omega = 0.2, dt = 0.03;
    const uint32_t n_t = N_DIM == 2 ? 2000 : 800, n_window = N_DIM == 2 ? 400 : 200;
    const std::string u_x = "\"1.0 + 0.5 * sin(0.2 * t)\"";
    auto mean_at = [&](double t) { return 1.0 + A * std::sin(omega * t); };
    auto mesh = inlet_mesh(N_DIM == 2 ? 48 : 16, N_DIM == 2 ? 4.0 : 2.0);
    const std::vector<uint32_t> faces = zone_faces(*mesh, "left");
    const size_t n_f = faces.size();
    std::vector<int32_t> chars(n_f);
    const std::vector<FacePoint> x = points_of(*mesh, faces);
    std::vector<Point> n_in(n_f);
    for (size_t i = 0; i < n_f; i++) {
        chars[i] = static_cast<int32_t>(i);
        for (size_t d = 0; d < N_DIM; d++) {
            n_in[i][d] = -double(mesh->h_face_normals(faces[i], d)) / double(mesh->h_face_area(faces[i]));
        }
    }
    for (const bool zero_net_flux : {true, false}) {
        const Input timed_input = parse_toml(inlet_with_mean(u_x, zero_net_flux));
        SyntheticInflow steady = inflow_of(parse_toml(isotropic_inlet(zero_net_flux)), "steady", 0, *mesh, faces, points_of(*mesh, faces), chars);
        SyntheticInflow timed = inflow_of(timed_input, "timed", 0, *mesh, faces, points_of(*mesh, faces), chars);
        TimedInletTargets means;
        means.add(timed_input, "timed", chars, x, n_in);
        means.finish();
        Kokkos::View<rtype *[N_DIM]> u_steady("u_steady", n_f), u_timed("u_timed", n_f);
        const Kokkos::View<rtype> time("time");
        double max_diff = 0.0, max_area_error = 0.0, max_window_error = 0.0, window = 0.0, window_mean = 0.0;
        for (uint32_t k = 0; k < n_t; k++) {
            const double t = k * dt;
            steady.fill(t, u_steady);
            Kokkos::deep_copy(time, static_cast<rtype>(t));
            means.fill(time, u_timed);
            timed.fill(t, u_timed);
            auto hs = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), u_steady);
            auto ht = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), u_timed);
            const double m = mean_at(t);
            double sum = 0.0, area = 0.0;
            for (size_t i = 0; i < n_f; i++) {
                max_diff = std::max(max_diff, std::abs((double(ht(i, 0)) - m) - (double(hs(i, 0)) - 1.0)));
                for (size_t d = 1; d < N_DIM; d++) max_diff = std::max(max_diff, std::abs(double(ht(i, d) - hs(i, d))));
                const double a = double(mesh->h_face_area(faces[i]));
                sum += a * double(ht(i, 0));
                area += a;
            }
            max_area_error = std::max(max_area_error, std::abs(sum / area - m));
            window += sum / area;
            window_mean += m;
            if ((k + 1) % n_window == 0) {
                max_window_error = std::max(max_window_error, std::abs(window - window_mean) / n_window);
                window = window_mean = 0.0;
            }
        }
        EXPECT_LT(max_diff, precision_tol(1e-13, 1e-5)) << zero_net_flux;
        if (zero_net_flux) {
            // No net flux of the fluctuations: the inlet's area-averaged velocity is the mean exactly
            EXPECT_LT(max_area_error, precision_tol(1e-13, 1e-5));
        } else {
            // The plane mode is noise about the mean (rms 0.04 in 2D, 0.01 over windows of 12 L / U_c): window
            // averages follow it
            EXPECT_GT(max_area_error, 1e-3);
            EXPECT_LT(max_window_error, 0.04);
        }
    }
}

TEST(SyntheticInflowTest, TurbulentInletWithAMeanOfTimeRuns) {
    const std::string steady = "u = [\"1.0 + 0.1 * y\",";
    std::string input = duct_input((rank_scratch_dir() / "mallard_inflow_mean_of_t").string(), duct_constant(), 30);
    input.replace(input.find(steady), steady.size(), "u = [\"1.0 + 0.1 * y + 0.2 * sin(20 * t)\",");
    Solver solver;
    solver.set_distributed(false);
    solver.init(parse_toml(input));
    solver.run();
    solver.copy_device_to_host();
    double v_max = 0.0;
    for (uint32_t i = 0; i < solver.get_mesh()->n_owned(); i++) {
        for (uint8_t v = 0; v < N_CONSERVATIVE; v++) ASSERT_TRUE(std::isfinite(double(solver.h_conservatives(i, v))));
        v_max = std::max(v_max, std::abs(double(solver.h_primitives(i, 2))));
    }
    // The turbulence has entered the domain
    EXPECT_GT(v_max, 0.01);
}

TEST(SyntheticInflowTest, FieldDependsOnlyOnTimeAndSeed) {
    // Counter-based random numbers: the field at a time is the same whatever
    // was evaluated before (no state), and another stream gives another field
    auto mesh = inlet_mesh(16, 1.0);
    const std::vector<uint32_t> faces = zone_faces(*mesh, "left");
    std::vector<int32_t> chars(faces.size());
    for (size_t i = 0; i < chars.size(); i++) chars[i] = static_cast<int32_t>(i);
    SyntheticInflow a = inflow_of(parse_toml(isotropic_inlet(true)), "a", 0, *mesh, faces, points_of(*mesh, faces), chars);
    SyntheticInflow b = inflow_of(parse_toml(isotropic_inlet(true)), "b", 0, *mesh, faces, points_of(*mesh, faces), chars);
    SyntheticInflow c = inflow_of(parse_toml(isotropic_inlet(true)), "c", 1, *mesh, faces, points_of(*mesh, faces), chars);
    Kokkos::View<rtype *[N_DIM]> ua("ua", faces.size()), ub("ub", faces.size()), uc("uc", faces.size());
    for (double t : {0.0, 0.37, 5.0, 0.11}) a.fill(t, ua);
    b.fill(0.11, ub);
    c.fill(0.11, uc);
    auto ha = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ua);
    auto hb = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), ub);
    auto hc = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), uc);
    double diff = 0.0;
    for (size_t i = 0; i < faces.size(); i++) {
        for (size_t d = 0; d < N_DIM; d++) {
            EXPECT_EQ(ha(i, d), hb(i, d));
            diff = std::max(diff, std::abs(double(ha(i, d) - hc(i, d))));
        }
    }
    EXPECT_GT(diff, 0.01);
}

namespace {

/** @brief duct_input with the given extra keys in its turbulence table. */
std::string duct_input_with(const std::string & extra, const std::string & dir, const std::string & init,
                            uint32_t n_steps) {
    std::string text = duct_input(dir, init, n_steps);
    const std::string seed = "seed = 7\n";
    text.replace(text.find(seed), seed.size(), seed + extra);
    return text;
}

} // namespace

TEST(SyntheticInflowTest, RestartedRunMatchesUninterruptedRunExactly) {
    // The generator has no state; the characteristic faces' state goes into the restart file. Without nscbc the
    // face states are the generator's at each stage
    for (const auto & [nscbc, extra] : {std::pair<bool, std::string>{true, ""}, {true, "solenoidal = true\n"},
                                        {false, ""}}) {
        const std::string dir = (rank_scratch_dir() / "mallard_inflow_restart_test").string() +
                                (extra.empty() ? "" : "_solenoidal") + (nscbc ? "" : "_state");
        auto input = [&](const std::string & sub, const std::string & init, uint32_t n) {
            std::string s = duct_input_with(extra, dir + sub, init, n);
            if (!nscbc) s.replace(s.find("nscbc.L = 1.0\n"), 14, "");
            return s;
        };
        Solver straight;
        straight.set_distributed(false);
        straight.init(parse_toml(input("/a", duct_constant(), 40)));
        straight.run();
        straight.copy_device_to_host();

        Solver first;
        first.set_distributed(false);
        first.init(parse_toml(input("/b", duct_constant(), 20)));
        first.run();
        Solver second;
        second.set_distributed(false);
        second.init(parse_toml(input("/b", "type = \"restart\"\nfile = \"" + dir + "/b/restart_000020.restart\"\n", 40)));
        second.run();
        second.copy_device_to_host();

        ASSERT_EQ(second.get_step(), straight.get_step());
        EXPECT_EQ(second.get_time(), straight.get_time());
        double v_max = 0.0;
        for (uint32_t i = 0; i < straight.get_mesh()->n_cells; i++) {
            for (uint8_t v = 0; v < N_CONSERVATIVE; v++) {
                EXPECT_EQ(second.h_conservatives(i, v), straight.h_conservatives(i, v)) << nscbc << extra;
            }
            v_max = std::max(v_max, std::abs(double(straight.h_primitives(i, 2))));
        }
        // The turbulence has entered the domain
        EXPECT_GT(v_max, 0.01) << nscbc << extra;
    }
}

namespace {

/**
 * @brief A supersonic box (Mach 2 at 300 K) with a turbulent inlet_state without nscbc at x = 0, one forward-Euler
 *        step of first order from the inlet's mean state: a single gas or the one-species mixture of the same air.
 */
std::string supersonic_inlet(bool mixture, double dt) {
    const std::string u = N_DIM == 3 ? "[700.0, 0.0, 0.0]" : "[700.0, 0.0]";
    const std::string Y = mixture ? "Y = { AIR = 1.0 }\n" : "";
    std::ostringstream s;
    s.precision(17);
    s << "[run]\nn_steps = 1\ndt = " << dt << "\n"
      << "[mesh]\ntype = \"cartesian\"\nNx = 4\nNy = " << (N_DIM == 3 ? 8 : 24) << "\nLx = 0.5\nLy = 1.0\n"
      << (N_DIM == 3 ? "Nz = 8\nLz = 1.0\n[[periodic]]\nzones = [\"bottom\", \"top\"]\n[[periodic]]\nzones = [\"back\", \"front\"]\n"
                     : "[[periodic]]\nzones = [\"bottom\", \"top\"]\n")
      << "[initialize]\ntype = \"constant\"\nu = " << u << "\np = 101325.0\nT = 300.0\n" << Y
      << "[[boundaries]]\nname = \"left\"\ntype = \"inlet_state\"\nu = " << u << "\np = 101325.0\nT = 300.0\n" << Y
      << "[boundaries.turbulence]\nreynolds_stress = " << stress_list(4900.0, 4900.0, 4900.0, 1000.0)
      << "\nlength_scale = 0.3\nseed = 3\n"
      << "[[boundaries]]\nname = \"right\"\ntype = \"outlet_extrapolation\"\n"
      << "[numerics]\nriemann_solver = \"HLLC\"\ntime_integrator = \"FE\"\n[numerics.face_reconstruction]\ntype = \"FO\"\n"
      << "[output]\ncheck_interval = 1000000\n";
    if (mixture) {
        s << "[physics]\ntype = \"euler\"\ngas = \"mixture\"\nmechanism = \"" << source_dir()
          << "/test/data/chemistry/perfect_air.yaml\"\nphase = \"air\"\n";
    } else {
        s << "[physics]\ntype = \"euler\"\ngamma = 1.4\np_ref = 101325.0\nT_ref = 300.0\nrho_ref = 1.1768292682926829\n";
    }
    return s.str();
}

} // namespace

TEST(SyntheticInflowTest, InletWithoutNscbcImposesTheGeneratorsVelocity) {
    // Supersonic inflow: the flux through the inlet is the physical flux of its face state alone, so after one
    // step from the mean state the transverse momentum of each inlet cell is dt / dx rho u_g v_g of the generator's
    // velocity at t = 0. Fails if the face states are not filled, belong to other faces, or (mixture) if the
    // exterior state bypasses them for the condition's mean
    const double dt = 1e-5, dx = 0.5 / 4;
    for (const bool mixture : {false, true}) {
        const std::string input = supersonic_inlet(mixture, dt);
        Solver solver;
        solver.set_distributed(false);
        solver.init(parse_toml(input));
        solver.copy_device_to_host();
        const double rho = double(solver.h_conservatives(0, 0));
        solver.run();
        solver.copy_device_to_host();
        // The generator alone: the inlet is boundary 0, its random stream
        Mesh & m = *solver.get_mesh();
        const std::vector<uint32_t> faces = zone_faces(m, "left");
        std::vector<int32_t> rows(faces.size());
        for (size_t i = 0; i < rows.size(); i++) rows[i] = static_cast<int32_t>(i);
        const Input boundary = parse_toml(input).at("boundaries").as_array()[0];
        SyntheticInflow inflow = inflow_of(boundary, "inlet", 0, m, faces, points_of(m, faces), rows);
        Kokkos::View<rtype *[N_DIM]> target("target", faces.size());
        inflow.fill(0.0, target);
        auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), target);
        double worst = 0.0, v_rms = 0.0;
        for (size_t i = 0; i < faces.size(); i++) {
            const uint32_t c = static_cast<uint32_t>(m.h_cells_of_face(faces[i], 0));
            for (size_t d = 1; d < N_DIM; d++) {
                const double expected = dt / dx * rho * double(h(i, 0)) * double(h(i, d));
                worst = std::max(worst, std::abs(double(solver.h_conservatives(c, 1 + d)) - expected) /
                                            (dt / dx * rho * 700.0 * 70.0));
                v_rms += double(h(i, d)) * double(h(i, d)) / double(faces.size() * (N_DIM - 1));
            }
        }
        EXPECT_LT(worst, precision_tol(1e-11, 1e-4)) << mixture;
        // The field is turbulence (u' = 70 m/s, 20 m/s at one instant over three eddies across)
        EXPECT_GT(std::sqrt(v_rms), 10.0) << mixture;
    }
}

namespace {

/** @brief An inlet of isotropic turbulence (u' = 0.1), with the extra keys of its turbulence table. */
std::string isotropic_inlet_with(const std::string & extra) {
    std::ostringstream b;
    b << "name = \"left\"\ntype = \"inlet_state\"\nu = [1.0, 0.0" << (N_DIM == 3 ? ", 0.0" : "") << "]\n"
      << "p = 1.0\nT = 1.0\nnscbc.L = 1.0\n[turbulence]\nreynolds_stress = " << stress_list(0.01, 0.01, 0.01, 0.0)
      << "\n" << extra;
    return b.str();
}

/** @brief Derivative at the second of four points spaced h apart, exact for cubics. */
double slope(const double f[4], double h) { return (-2.0 * f[0] - 3.0 * f[1] + 6.0 * f[2] - f[3]) / (6.0 * h); }

/**
 * @brief Divergence of the inlet's field by Taylor's hypothesis, du/dx = -(1 / U_c) du/dt, at faces and times
 *        inside the cells of the generator's grid in space and time (4 faces and 4 times a cell), against the
 *        rms of dv/dy. Inside a cell the solenoidal field is a cubic in each variable, which the differences
 *        differentiate exactly.
 */
std::pair<double, double> inlet_divergence(const std::string & turbulence) {
    // L = 0.125 at 4 points per length: a grid spacing of 1/32 across a period of 1 and in time (U_c = 1)
    const uint32_t n = 128, per_cell = 4;
    const double h = 1.0 / n, dt_plane = 1.0 / 32;
    auto mesh = inlet_mesh(n, 1.0);
    const std::vector<uint32_t> faces = zone_faces(*mesh, "left");
    const size_t n_f = faces.size();
    std::vector<int32_t> chars(n_f);
    std::vector<size_t> at(N_DIM == 3 ? size_t(n) * n : n);
    for (size_t i = 0; i < n_f; i++) {
        chars[i] = static_cast<int32_t>(i);
        const size_t iy = static_cast<size_t>(std::floor(double(mesh->h_face_coords(faces[i], 1)) / h));
        const size_t iz = N_DIM == 3 ? static_cast<size_t>(std::floor(double(mesh->h_face_coords(faces[i], N_DIM - 1)) / h)) : 0;
        at[iy * (N_DIM == 3 ? n : 1) + iz] = i;
    }
    SyntheticInflow inflow = inflow_of(parse_toml(isotropic_inlet_with(turbulence)), "inlet", 0, *mesh, faces,
                                       points_of(*mesh, faces), chars);
    EXPECT_EQ(inflow.time_spacing(), dt_plane);
    EXPECT_EQ(inflow.convection_velocity(), 1.0);
    Kokkos::View<rtype *[N_DIM]> target("target", n_f);
    double max_div = 0.0, sum2 = 0.0;
    size_t count = 0;
    for (const int64_t m : {3, 17, 40}) {
        std::vector<std::vector<std::array<double, N_DIM>>> u(4, std::vector<std::array<double, N_DIM>>(n_f));
        for (uint32_t k = 0; k < 4; k++) {
            inflow.fill((double(m) + 0.25 * k) * dt_plane, target);
            auto h_target = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), target);
            for (size_t i = 0; i < n_f; i++) {
                for (size_t d = 0; d < N_DIM; d++) u[k][i][d] = double(h_target(i, d));
            }
        }
        const size_t n_z = N_DIM == 3 ? n : 1;
        for (size_t cy = 0; cy < n; cy += per_cell) {
            for (size_t cz = 0; cz < n_z; cz += (N_DIM == 3 ? per_cell : 1)) {
                const size_t iz = cz + (N_DIM == 3 ? 1 : 0);
                const size_t center = at[(cy + 1) * n_z + iz];
                double fx[4], fy[4], fz[4];
                for (size_t k = 0; k < 4; k++) {
                    fx[k] = u[k][center][0];
                    fy[k] = u[1][at[(cy + k) * n_z + iz]][1];
                    fz[k] = N_DIM == 3 ? u[1][at[(cy + 1) * n_z + cz + k]][N_DIM - 1] : 0.0;
                }
                const double dvdy = slope(fy, h);
                const double div = -slope(fx, 0.25 * dt_plane) + dvdy + (N_DIM == 3 ? slope(fz, h) : 0.0);
                max_div = std::max(max_div, std::abs(div));
                sum2 += dvdy * dvdy;
                count++;
            }
        }
    }
    return {max_div, std::sqrt(sum2 / double(count))};
}

} // namespace

TEST(SyntheticInflowTest, SolenoidalFieldIsDivergenceFree) {
    const std::string grid = "length_scale = 0.125\npoints_per_length = 4\nzero_net_flux = false\n";
    const auto [div, dvdy] = inlet_divergence(grid + "solenoidal = true\n");
    const auto [div_filter, dvdy_filter] = inlet_divergence(grid);
    std::printf("inlet divergence / rms dv/dy: solenoidal %.3g, digital filter %.3g\n", div / dvdy,
                div_filter / dvdy_filter);
    EXPECT_GT(dvdy, 0.1);
    EXPECT_LT(div / dvdy, precision_tol(1e-10, 1e-3));
    // The same differences find the divergence of the independent components
    EXPECT_GT(div_filter / dvdy_filter, 0.3);
}

namespace {

/** @brief Pooled covariance of the inlet's fluctuations, and the integral scales of u along t (times U_c) and of v along y. */
struct InletStatistics {
    double cov[N_DIM][N_DIM] = {};
    double L_t_u = 0.0, L_y_v = 0.0;
};

InletStatistics inlet_statistics(const std::string & boundary, uint32_t n, double width, uint32_t n_t, double dt) {
    auto mesh = inlet_mesh(n, width);
    const Sampled s = sample(boundary, *mesh, n_t, dt);
    const size_t n_f = s.faces.size();
    InletStatistics r;
    double mean[N_DIM] = {};
    for (const auto & row : s.u) {
        for (const auto & u : row) {
            for (size_t i = 0; i < N_DIM; i++) mean[i] += u[i] / double(n_t * n_f);
        }
    }
    for (const auto & row : s.u) {
        for (const auto & u : row) {
            for (size_t i = 0; i < N_DIM; i++) {
                for (size_t j = 0; j < N_DIM; j++) r.cov[i][j] += (u[i] - mean[i]) * (u[j] - mean[j]) / double(n_t * n_f);
            }
        }
    }
    const double h = width / n;
    std::vector<size_t> at(size_t(n) * n, 0);
    std::vector<uint32_t> iy(n_f), iz(n_f, 0);
    for (size_t i = 0; i < n_f; i++) {
        iy[i] = static_cast<uint32_t>(std::floor(double(mesh->h_face_coords(s.faces[i], 1)) / h));
        if constexpr (N_DIM == 3) iz[i] = static_cast<uint32_t>(std::floor(double(mesh->h_face_coords(s.faces[i], 2)) / h));
        at[size_t(iy[i]) * n + iz[i]] = i;
    }
    std::vector<double> rho_y(n / 2, 0.0), rho_t(80, 0.0);
    for (size_t i = 0; i < n_f; i++) {
        for (uint32_t lag = 0; lag < n / 2; lag++) {
            const size_t j = at[size_t((iy[i] + lag) % n) * n + iz[i]];
            for (uint32_t t = 0; t < n_t; t++) rho_y[lag] += (s.u[t][i][1] - mean[1]) * (s.u[t][j][1] - mean[1]);
        }
        for (uint32_t lag = 0; lag < rho_t.size(); lag++) {
            double sum = 0.0;
            for (uint32_t t = 0; t + lag < n_t; t++) sum += (s.u[t][i][0] - mean[0]) * (s.u[t + lag][i][0] - mean[0]);
            rho_t[lag] += sum / double(n_t - lag);
        }
    }
    for (double & x : rho_y) x /= double(n_f * n_t) * r.cov[1][1];
    for (double & x : rho_t) x /= double(n_f) * r.cov[0][0];
    r.L_y_v = integral_scale(rho_y, h);
    r.L_t_u = integral_scale(rho_t, dt) * U0;
    return r;
}

std::string solenoidal_inlet(const std::string & stress, const std::string & length_scale) {
    return "name = \"left\"\ntype = \"inlet_state\"\nu = [1.0, 0.0" + std::string(N_DIM == 3 ? ", 0.0" : "") +
           "]\np = 1.0\nT = 1.0\nnscbc.L = 1.0\n[turbulence]\nreynolds_stress = " + stress +
           "\nlength_scale = " + length_scale + "\nzero_net_flux = false\nsolenoidal = true\n";
}

} // namespace

TEST(SyntheticInflowTest, SolenoidalInletReproducesTargetStressesAndScales) {
    // The curl's components are normalized to unit variance and uncorrelated, so Lund's factor gives any
    // stress; length_scale gives the potential's scales, the longitudinal integral scales of the velocity
    const double width = 2.0, L_x = 0.5, L_y = 0.2;
    const uint32_t n = 40, n_t = N_DIM == 3 ? 3000 : 20000;
    const std::string scales = "[" + std::to_string(L_x) + ", " + std::to_string(L_y) + (N_DIM == 3 ? ", 0.2]" : "]");
    const double R_xx = 0.04, R_yy = 0.01, R_zz = 0.02, R_xy = -0.012;
    const InletStatistics sheared = inlet_statistics(solenoidal_inlet(stress_list(R_xx, R_yy, R_zz, R_xy), scales),
                                                     n, width, n_t, 0.02);
    // Without shear, v is the curl's v alone, whose scale along y is longitudinal
    const InletStatistics normal = inlet_statistics(solenoidal_inlet(stress_list(R_xx, R_yy, R_zz, 0.0), scales),
                                                    n, width, n_t, 0.02);
    std::printf("solenoidal inlet: R_xx %.4f R_yy %.4f R_xy %.4f R_zz %.4f (target %.4f %.4f %.4f %.4f), "
                "U_c T(u) %.4f (%.4f), L_y(v) %.4f (%.4f)\n", sheared.cov[0][0], sheared.cov[1][1],
                sheared.cov[0][1], sheared.cov[N_DIM - 1][N_DIM - 1], R_xx, R_yy, R_xy, N_DIM == 3 ? R_zz : R_yy,
                sheared.L_t_u, L_x, normal.L_y_v, L_y);
    EXPECT_NEAR(sheared.cov[0][0] / R_xx, 1.0, 0.05);
    EXPECT_NEAR(sheared.cov[1][1] / R_yy, 1.0, 0.05);
    EXPECT_NEAR(sheared.cov[0][1] / R_xy, 1.0, 0.07);
    if constexpr (N_DIM == 3) {
        EXPECT_NEAR(sheared.cov[2][2] / R_zz, 1.0, 0.05);
        EXPECT_NEAR(sheared.cov[0][2], 0.0, 0.03 * std::sqrt(R_xx * R_zz));
    }
    EXPECT_NEAR(sheared.L_t_u / L_x, 1.0, 0.12);
    EXPECT_NEAR(normal.L_y_v / L_y, 1.0, 0.1);
}

namespace {

/**
 * @brief Pressure fluctuation (rms in time, averaged over the cells) next to a turbulent inlet_state with nscbc
 *        of u' = 0.1 at U = 1 and M = 0.3, after the turbulence has crossed the first cells.
 */
double inlet_pressure_rms(bool solenoidal) {
    const uint32_t nx = N_DIM == 2 ? 24 : 16, ny = N_DIM == 2 ? 16 : 10;
    const double h = 0.05 * (N_DIM == 2 ? 1.0 : 1.6);
    std::ostringstream s;
    s.precision(17);
    s << "[run]\nn_steps = 100000\ncfl = 0.5\n"
      << "[mesh]\ntype = \"cartesian\"\nNx = " << nx << "\nNy = " << ny << "\nLx = " << nx * h << "\nLy = " << ny * h << "\n"
      << (N_DIM == 3 ? "Nz = " + std::to_string(ny) + "\nLz = " + std::to_string(ny * h) +
                           "\n[[periodic]]\nzones = [\"back\", \"front\"]\n" : std::string())
      << "[[periodic]]\nzones = [\"bottom\", \"top\"]\n"
      << "[initialize]\n" << duct_constant()
      << "[[boundaries]]\nname = \"left\"\ntype = \"inlet_state\"\nu = [1.0, 0.0" << (N_DIM == 3 ? ", 0.0" : "")
      << "]\np = " << P_DUCT << "\nT = 1.0\nnscbc.L = 1.0\n"
      << "[boundaries.turbulence]\nreynolds_stress = " << stress_list(0.01, 0.01, 0.01, 0.0)
      << "\nlength_scale = " << 4 * h << "\nsolenoidal = " << (solenoidal ? "true" : "false") << "\n"
      << "[[boundaries]]\nname = \"right\"\ntype = \"outlet_pressure\"\np = " << P_DUCT << "\nnscbc.L = 1.0\n"
      << "[numerics]\nriemann_solver = \"HLLC\"\ntime_integrator = \"SSPRK3\"\n"
      << "[numerics.face_reconstruction]\ntype = \"MUSCL\"\n"
      << "[physics]\ntype = \"navier_stokes\"\nmu = 0.0005\nPr = 0.72\ngamma = 1.4\np_ref = " << P_DUCT
      << "\nT_ref = 1.0\nrho_ref = 1.0\n[output]\ncheck_interval = 1000000\nrun_log = \"\"\nreport = \"\"\n";
    Solver solver;
    solver.set_distributed(false);
    solver.init(parse_toml(s.str()));
    solver.start_run();
    const auto mesh = solver.get_mesh();
    std::vector<uint32_t> cells;
    for (uint32_t i = 0; i < mesh->n_owned(); i++) {
        if (double(mesh->h_cell_coords(i, 0)) < 2 * h) cells.push_back(i);
    }
    // Samples every 0.01 over t = 0.5-2.5, after the inflow has crossed the cells
    const uint32_t n_samples = 200;
    std::vector<std::vector<double>> p(cells.size());
    for (uint32_t k = 0; k < n_samples; k++) {
        solver.advance_run(std::numeric_limits<uint64_t>::max(), static_cast<rtype>(0.5 + 0.01 * (k + 1)));
        solver.copy_device_to_host();
        for (size_t c = 0; c < cells.size(); c++) {
            const double rho = double(solver.h_conservatives(cells[c], 0));
            double m2 = 0.0;
            for (uint32_t d = 1; d <= N_DIM; d++) m2 += std::pow(double(solver.h_conservatives(cells[c], d)), 2);
            p[c].push_back(0.4 * (double(solver.h_conservatives(cells[c], N_DIM + 1)) - 0.5 * m2 / rho));
        }
    }
    solver.finish_run();
    double variance = 0.0;
    for (const auto & series : p) {
        double mean = 0.0;
        for (double x : series) mean += x / n_samples;
        for (double x : series) variance += (x - mean) * (x - mean) / n_samples / double(cells.size());
    }
    return std::sqrt(variance);
}

} // namespace

TEST(SyntheticInflowTest, SolenoidalInflowLowersInletPressureFluctuations) {
    // The flow sheds the independent components' dilatational part as pressure next to the inlet
    // (about rho U u'); the curl enters as vortices alone
    const double filter = inlet_pressure_rms(false), solenoidal = inlet_pressure_rms(true);
    std::printf("inlet p'_rms / (rho U u'): digital filter %.4f, solenoidal %.4f\n", filter / 0.1, solenoidal / 0.1);
    EXPECT_LT(solenoidal, 0.5 * filter);
}

TEST(SyntheticInflowTest, InvalidInputIsRejected) {
    const std::string base = duct_input("unused", duct_constant(), 1);
    auto with = [&](const std::string & from, const std::string & to) {
        std::string s = base;
        s.replace(s.find(from), from.size(), to);
        return s;
    };
    const std::string stress = "reynolds_stress = " + stress_list(0.01, 0.005, 0.005, -0.002) + "\n";
    for (const std::string & input : {
             with("seed = 7\n", "seed = 7\nlength = 1.0\n"),  // unknown key
             with("length_scale = 0.2\n", ""),
             with("length_scale = 0.2\n", "length_scale = -0.2\n"),
             with(stress, "reynolds_stress = " + stress_list(0.01, 0.005, 0.005, 0.02) + "\n"),  // not semidefinite
             with(stress, "reynolds_stress = [0.01]\n"),
             with(stress, "profile = \"no_such_file.csv\"\n"),
             // A solenoidal field cannot take scales per component
             with("length_scale = 0.2\n", std::string("solenoidal = true\nlength_scale = ") +
                                              (N_DIM == 3 ? "[[0.2, 0.2, 0.2], [0.1, 0.1, 0.1], [0.1, 0.1, 0.1]]\n"
                                                          : "[[0.2, 0.2], [0.1, 0.1]]\n")),
         }) {
        Solver solver;
        EXPECT_THROW(solver.init(parse_toml(input)), std::runtime_error) << input;
    }
    // A value that is not a finite number in a column the profile reads is an error naming its file, line and
    // column; the columns it does not read (T, and the z columns in 2D) are not checked
    const std::string not_finite = (rank_scratch_dir() / "mallard_inflow_not_finite.csv").string();
    {
        std::ofstream out(not_finite);
        out << "y,MEAN_U_X,MEAN_U_Y,MEAN_U_Z,COV_U_X_U_X,COV_U_Y_U_Y,COV_U_Z_U_Z,T\n"
               "0.0,1,0,0,0.01,0.01,0.01,nan\n1.0,1,nan,0,0.01,0.01,0.01,300\n";
    }
    try {
        Solver solver;
        solver.init(parse_toml(with(stress, "profile = \"" + not_finite + "\"\n")));
        ADD_FAILURE() << "nan was accepted";
    } catch (const InputError & e) {
        EXPECT_NE(std::string(e.what()).find(not_finite + ":3: column MEAN_U_Y is \"nan\""), std::string::npos) << e.what();
    }
    // With a mean of t, each error names the key to change
    const std::string csv = (rank_scratch_dir() / "mallard_inflow_profile.csv").string();
    {
        std::ofstream out(csv);
        out << "y,MEAN_U_X,MEAN_U_Y,MEAN_U_Z,COV_U_X_U_X,COV_U_Y_U_Y,COV_U_Z_U_Z\n"
               "0.0,1,0,0,0.01,0.01,0.01\n1.0,1,0,0,0.01,0.01,0.01\n";
    }
    const std::string u = "u = [\"1.0 + 0.1 * y\",";
    std::string profiled = with(u, "u = [\"1.0 + t\",");
    profiled.replace(profiled.find(stress), stress.size(), "profile = \"" + csv + "\"\n");
    std::string stress_of_t = with(stress, "reynolds_stress = " + stress_list(0.01, 0.005, 0.005, -0.002) + "\n");
    stress_of_t.replace(stress_of_t.find("[0.01"), 5, "[\"0.01 * (1 + t)\"");
    for (const auto & [input, key] : std::vector<std::pair<std::string, std::string>>{
             {profiled, "turbulence.profile"},
             {with(u, "u = [\"t\","), "convection_velocity"},
             {stress_of_t, "reynolds_stress[0]"},
         }) {
        Solver solver;
        try {
            solver.init(parse_toml(input));
            ADD_FAILURE() << input;
        } catch (const std::runtime_error & e) {
            EXPECT_NE(std::string(e.what()).find(key), std::string::npos) << e.what();
        }
    }
}
