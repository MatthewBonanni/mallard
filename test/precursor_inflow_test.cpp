/**
 * @file precursor_inflow_test.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Precursor inflow planes: plane files, the plane probe that writes
 *        them, and the inlet that reads them, in space, in time, on any
 *        number of ranks and across restarts.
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
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "boundary_fields.h"
#include "comm.h"
#include "gmsh_fixtures.h"
#include "inflow_plane.h"
#include "mpi_compare.h"
#include "precursor_inflow.h"
#include "renumbered_mesh.h"
#include "scratch.h"
#include "solver.h"
#include "test_fixtures.h"

namespace {

constexpr double P0 = 5.0;  // c = 2.65 at rho = 1: Mach 0.38 at u = 1
constexpr double LX = 1.0, LY = 0.6, LZ = 0.4;

/** @brief The velocity of the linear field the plane tests sample: exact for every reconstruction. */
std::array<double, N_DIM> linear_u(const Point & x) {
    std::array<double, N_DIM> u{};
    u[0] = 1.0 + 0.3 * x[1] - 0.2 * x[0];
    u[1] = -0.1 + 0.2 * x[0] + 0.4 * x[1];
    if constexpr (N_DIM == 3) {
        u[0] += 0.25 * x[2];
        u[2] = 0.05 - 0.5 * x[1] + 0.3 * x[2];
    }
    return u;
}

std::string linear_u_text() {
    if constexpr (N_DIM == 3) {
        return "[\"1.0 + 0.3 * y - 0.2 * x + 0.25 * z\", \"-0.1 + 0.2 * x + 0.4 * y\", \"0.05 - 0.5 * y + 0.3 * z\"]";
    }
    return "[\"1.0 + 0.3 * y - 0.2 * x\", \"-0.1 + 0.2 * x + 0.4 * y\"]";
}

/** @brief A convected periodic disturbance: what the precursor records. */
std::string wavy_u_text() {
    const std::string w = N_DIM == 3 ? ", \"0.04 * sin(6.283185307179586 * (x + z / 0.4))\"" : "";
    return "[\"1.0 + 0.05 * sin(6.283185307179586 * x) * sin(6.283185307179586 * y / 0.6)\", "
           "\"0.06 * cos(6.283185307179586 * x) * cos(6.283185307179586 * y / 0.6)\"" + w + "]";
}

std::string mesh_text(const std::string & type, uint32_t nx, uint32_t ny, uint32_t nz, bool periodic_x) {
    std::ostringstream s;
    s.precision(17);
    s << "[mesh]\ntype = \"" << type << "\"\nNx = " << nx << "\nNy = " << ny << "\nLx = " << LX << "\nLy = " << LY << "\n";
    if constexpr (N_DIM == 3) s << "Nz = " << nz << "\nLz = " << LZ << "\n[[periodic]]\nzones = [\"back\", \"front\"]\n";
    s << "[[periodic]]\nzones = [\"bottom\", \"top\"]\n";
    if (periodic_x) s << "[[periodic]]\nzones = [\"left\", \"right\"]\n";
    return s.str();
}

std::string physics_text() {
    std::ostringstream s;
    s.precision(17);
    s << "[numerics]\nriemann_solver = \"HLLC\"\ntime_integrator = \"SSPRK3\"\n"
      << "[physics]\ntype = \"navier_stokes\"\nmu = 0.002\nPr = 0.72\ngamma = 1.4\np_ref = " << P0
      << "\nT_ref = 1.0\nrho_ref = 1.0\n[output]\ncheck_interval = 1000000\n";
    return s.str();
}

/** @brief The plane probe at x = 0.5 across the whole periodic section, every 0.01 into dir. */
std::string plane_probe(const std::string & dir, uint32_t ny, uint32_t nz) {
    std::ostringstream s;
    s.precision(17);
    s << "[[probes]]\nname = \"inlet\"\ntype = \"plane\"\nfields = [\"RHO\", \"U\", \"P\"]\nsampling = \"point\"\n"
      << "format = \"planes\"\ntime_interval = 0.01\nfile = \"" << dir << "\"\n";
    if constexpr (N_DIM == 3) {
        s << "start = [0.5, 0.0, 0.0]\nend = [0.5, " << LY << ", " << LZ << "]\nn_points = [" << ny << ", " << nz << "]\n";
    } else {
        (void)nz;
        s << "start = [0.5, 0.0]\nend = [0.5, " << LY << "]\nn_points = " << ny << "\n";
    }
    return s.str();
}

/**
 * @brief The linear field on a periodic box, sampled at t = 0 on a plane inset from the box's seams, where the
 *        field jumps, by more than the reconstruction's stencils reach.
 */
std::string linear_input(const std::string & dir) {
    std::ostringstream s;
    s.precision(17);
    s << "[run]\nt_stop = 0.005\ncfl = 0.5\n" << mesh_text("cartesian", 16, 16, 16, true)
      << "[initialize]\ntype = \"analytical\"\nu = " << linear_u_text() << "\np = " << P0 << "\nT = 1.0\n"
      << physics_text() << "[[probes]]\nname = \"inlet\"\ntype = \"plane\"\nfields = [\"RHO\", \"U\", \"P\"]\n"
      << "sampling = \"point\"\nformat = \"planes\"\ntime_interval = 0.01\nfile = \"" << dir << "\"\n";
    if constexpr (N_DIM == 3) {
        s << "start = [0.5, 0.2, 0.15]\nend = [0.5, 0.4, 0.25]\nn_points = [9, 5]\n";
    } else {
        s << "start = [0.5, 0.2]\nend = [0.5, 0.4]\nn_points = 9\n";
    }
    return s.str();
}

/** @brief A periodic box carrying the disturbance (or init), writing planes into dir until t_stop. */
std::string precursor_input(const std::string & dir, double t_stop) {
    std::ostringstream s;
    s.precision(17);
    s << "[run]\nt_stop = " << t_stop << "\ncfl = 0.5\n" << mesh_text("cartesian", 12, 8, 6, true)
      << "[initialize]\ntype = \"analytical\"\nu = " << wavy_u_text() << "\np = " << P0 << "\nT = 1.0\n"
      << physics_text() << plane_probe(dir, 9, 7);
    return s.str();
}

/** @brief A box fed through its left side by the planes of dir, on another mesh than the precursor's. */
std::string main_input(const std::string & dir, const std::string & init, uint32_t n_steps,
                       const std::string & precursor_extra = "", const std::string & restart_dir = "") {
    std::ostringstream s;
    s.precision(17);
    s << "[run]\nn_steps = " << n_steps << "\ncfl = 0.5\n"
      << mesh_text(N_DIM == 3 ? "cartesian" : "cartesian_tri", 10, 7, 5, false) << "[initialize]\n" << init
      << "[[boundaries]]\nname = \"left\"\ntype = \"inlet_state\"\np = " << P0 << "\nT = 1.0\nnscbc.L = 1.0\n"
      << "[boundaries.precursor]\nplanes = \"" << dir << "\"\n" << precursor_extra
      << "[[boundaries]]\nname = \"right\"\ntype = \"outlet_pressure\"\np = " << P0 << "\nnscbc.L = 1.0\n"
      << physics_text();
    if (!restart_dir.empty()) {
        s << "[[write_data]]\nprefix = \"" << restart_dir << "/restart\"\nformat = \"restart\"\ninterval = 20\n";
    }
    return s.str();
}

std::string uniform_init() {
    std::ostringstream s;
    s.precision(17);
    s << "type = \"constant\"\nu = [1.0, 0.0" << (N_DIM == 3 ? ", 0.0" : "") << "]\np = " << P0 << "\nT = 1.0\n";
    return s.str();
}

/** @brief Runs the precursor of input undistributed (every rank writes its own copy of the planes). */
void run_serial(const std::string & input) {
    Solver s;
    s.set_distributed(false);
    s.init(parse_toml(input));
    s.run();
}

std::vector<uint32_t> zone_faces(Mesh & mesh, const std::string & name) {
    FaceZone * zone = mesh.get_face_zone(name);
    std::vector<uint32_t> faces;
    for (uint32_t i = 0; i < zone->n_faces(); i++) faces.push_back(zone->h_faces(i));
    return faces;
}

/** @brief The inlet "left" of an undistributed mesh, with the precursor of the table text (of an entry "inlet"). */
struct Inlet {
    std::shared_ptr<Mesh> mesh;
    std::vector<uint32_t> faces;
    std::vector<Point> x;
    std::unique_ptr<PrecursorInflow> inflow;
    Kokkos::View<rtype *[N_DIM]> target;

    Inlet(const std::string & mesh_toml, const std::string & precursor) {
        mesh = std::make_shared<Mesh>();
        mesh->init(parse_toml(mesh_toml));
        mesh->copy_host_to_device();
        faces = zone_faces(*mesh, "left");
        std::vector<FacePoint> points;
        std::vector<int32_t> chars;
        for (const uint32_t f : faces) {
            Point p{};
            for (size_t d = 0; d < N_DIM; d++) p[d] = double(mesh->h_face_coords(f, d));
            x.push_back(p);
            points.emplace_back(p);
            chars.push_back(static_cast<int32_t>(chars.size()));
        }
        const Input entry = parse_toml("[precursor]\n" + precursor);
        inflow = std::make_unique<PrecursorInflow>(PrecursorInflow::read(entry, "inlet"), *mesh, faces, points, chars);
        target = Kokkos::View<rtype *[N_DIM]>("target", faces.size());
    }

    /** @brief The targets at time t, (face, component). */
    std::vector<std::array<double, N_DIM>> at(double t) {
        inflow->fill(t, target);
        auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), target);
        std::vector<std::array<double, N_DIM>> u(faces.size());
        for (size_t i = 0; i < faces.size(); i++) {
            for (size_t d = 0; d < N_DIM; d++) u[i][d] = double(h(i, d));
        }
        return u;
    }

    /** @brief The temperature or density targets at time t, by face. */
    std::vector<double> thermo_at(double t) {
        Kokkos::View<rtype> time("time");
        Kokkos::deep_copy(time, static_cast<rtype>(t));
        Kokkos::View<rtype *> thermo("thermo", faces.size());
        inflow->fill_thermo(time, thermo);
        auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), thermo);
        return std::vector<double>(h.data(), h.data() + faces.size());
    }
};

/** @brief A plane grid over the box's section at x = 0.5, n points per direction. */
inflow_plane::Grid section_grid(uint32_t n0, uint32_t n1) {
    inflow_plane::Grid g;
    g.dim = N_DIM;
    g.normal = 0;
    g.position = 0.5;
    g.axes = {1, 2};
    g.n = {n0, N_DIM == 3 ? n1 : 1u};
    g.lo = {0.0, 0.0};
    g.hi = {LY, LZ};
    return g;
}

/** @brief Velocity of the synthetic record at grid point (y, z) and time t: linear in y, z and t, plus a sine. */
std::array<double, N_DIM> record_u(double y, double z, double t) {
    std::array<double, N_DIM> u{};
    u[0] = 1.0 + 0.2 * y + 0.1 * z + 0.5 * t + 0.07 * std::sin(40.0 * t);
    u[1] = -0.3 * y + 0.2 * t;
    if constexpr (N_DIM == 3) u[2] = 0.4 * z - 0.1 * t;
    return u;
}

/** @brief Temperature and density of the synthetic record, linear in y and z (not one gas's: tests tell them apart). */
double record_T(double y, double z, double t) { return 1.3 + 0.1 * y - 0.2 * z + 0.3 * t + 0.02 * std::sin(40.0 * t); }
double record_rho(double y, double z, double t) { return 0.8 - 0.1 * y + 0.05 * z - 0.1 * t; }

/** @brief Field f of the record of n planes dt apart from t0 at (y, z) and record time r: linear between planes. */
template <typename F>
auto record_at(const F & f, double y, double z, double r, uint32_t n, double t0, double dt) {
    const uint32_t m = std::min(static_cast<uint32_t>(std::floor(r / dt)), n - 2);
    const double a = r / dt - m;
    const auto v0 = f(y, z, t0 + m * dt), v1 = f(y, z, t0 + (m + 1) * dt);
    auto v = v0;
    if constexpr (std::is_same_v<decltype(v0), const double>) {
        v = (1.0 - a) * v0 + a * v1;
    } else {
        for (size_t d = 0; d < v.size(); d++) v[d] = (1.0 - a) * v0[d] + a * v1[d];
    }
    return v;
}

/** @brief The time mean of field f over the record. */
template <typename F>
auto record_mean(const F & f, double y, double z, uint32_t n, double t0, double dt) {
    auto m = f(y, z, t0);
    if constexpr (std::is_same_v<decltype(m), double>) {
        m = 0.0;
        for (uint32_t k = 0; k < n; k++) m += f(y, z, t0 + k * dt) / n;
    } else {
        m.fill(0.0);
        for (uint32_t k = 0; k < n; k++) {
            const auto v = f(y, z, t0 + k * dt);
            for (size_t d = 0; d < m.size(); d++) m[d] += v[d] / n;
        }
    }
    return m;
}

/**
 * @brief Writes n planes of record_u, record_T and record_rho, dt apart from t0, into dir; with single_time, at times
 *        a single-precision run reaches by adding dt in float.
 */
void write_record(const std::string & dir, uint32_t n, double t0, double dt, bool single_time = false) {
    std::filesystem::remove_all(dir);
    const inflow_plane::Grid g = section_grid(7, 5);
    float t_single = static_cast<float>(t0);
    for (uint32_t k = 0; k < n; k++) {
        inflow_plane::Plane p;
        p.step = k;
        p.time = single_time ? double(t_single) : t0 + k * dt;
        t_single += static_cast<float>(dt);
        p.grid = g;
        p.fields = {"U_X", "U_Y"};
        if constexpr (N_DIM == 3) p.fields.push_back("U_Z");
        p.fields.insert(p.fields.end(), {"T", "RHO"});
        for (uint32_t i0 = 0; i0 < g.n[0]; i0++) {
            for (uint32_t i1 = 0; i1 < g.n[1]; i1++) {
                const double y = g.coordinate(0, i0), z = N_DIM == 3 ? g.coordinate(1, i1) : 0.0;
                const auto u = record_u(y, z, p.time);
                p.values.insert(p.values.end(), u.begin(), u.end());
                p.values.push_back(record_T(y, z, p.time));
                p.values.push_back(record_rho(y, z, p.time));
            }
        }
        inflow_plane::write(inflow_plane::file_name(dir, 100 + k), p);
    }
}

/** @brief [mesh.transform] keys of the rigid motion that tilts the test boxes' inlets off every axis. */
std::string tilt() {
    return N_DIM == 3 ? "rotate = {axis = [1.0, 2.0, 0.5], angle = 40.0}\ntranslate = [0.7, -0.2, 0.1]\n"
                      : "rotate = 30.0\ntranslate = [0.7, -0.2]\n";
}

MeshTransform tilt_transform() {
    return mesh_transform(parse_toml("[mesh]\nfilename = \"x\"\n[mesh.transform]\n" + tilt()));
}

/** @brief The box [0, lx] x [0, LY] (x [0, LZ]) of n cells per direction moved by tilt(), as a [mesh] table. */
std::string tilted_box(const std::string & name, double lx, const std::array<uint32_t, N_DIM> & n) {
    std::array<double, N_DIM> L{};
    L[0] = lx;
    L[1] = LY;
    if constexpr (N_DIM == 3) L[2] = LZ;
    const std::string file = write_temp(name, renumbered_gmsh(jittered_box(MeshType::CARTESIAN, n, L, 0.0)).gmsh);
    return "[mesh]\ntype = \"file\"\nfilename = \"" + file + "\"\n[mesh.transform]\n" + tilt();
}

} // namespace

TEST(PrecursorInflowTest, PlaneFilesRoundTripExactly) {
    const std::string dir = (rank_scratch_dir() / "mallard_planes_roundtrip").string();
    std::filesystem::remove_all(dir);
    inflow_plane::Plane p;
    p.step = 123456789012ull;
    p.time = 0.1 + 0.2;
    p.grid = section_grid(4, 3);
    p.grid.position = 1.0 / 3.0;
    p.fields = {"RHO", "U_X", "P"};
    for (uint64_t i = 0; i < p.grid.points() * 3; i++) p.values.push_back(std::sqrt(double(i) + 0.1) / 7.0);
    p.values[1] = -0.0;
    const std::string file = inflow_plane::file_name(dir, 42);
    inflow_plane::write(file, p);
    EXPECT_EQ(std::filesystem::path(file).filename().string(), "000042.plane");
    EXPECT_FALSE(std::filesystem::exists(partial_name(file)));

    const inflow_plane::Plane q = inflow_plane::read(file);
    EXPECT_EQ(q.step, p.step);
    EXPECT_EQ(q.time, p.time);
    EXPECT_TRUE(q.grid.same(p.grid));
    EXPECT_EQ(q.grid.position, p.grid.position);
    EXPECT_EQ(q.grid.n, p.grid.n);
    EXPECT_EQ(q.fields, p.fields);
    ASSERT_EQ(q.values.size(), p.values.size());
    for (size_t i = 0; i < p.values.size(); i++) EXPECT_EQ(q.values[i], p.values[i]) << i;
    EXPECT_TRUE(std::signbit(q.values[1]));
    EXPECT_TRUE(inflow_plane::read(file, true).values.empty());

    // The grid's ends are its bounds exactly
    EXPECT_EQ(q.grid.coordinate(0, q.grid.n[0] - 1), LY);
    EXPECT_EQ(q.grid.coordinate(0, 0), 0.0);

    // A truncated file, or one with more bytes, is not read as a plane
    const std::string bad = (std::filesystem::path(dir) / "000043.plane").string();
    {
        std::ifstream in(file, std::ios::binary);
        std::string bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        std::ofstream(bad, std::ios::binary) << bytes.substr(0, bytes.size() - 8);
    }
    EXPECT_THROW(inflow_plane::read(bad), std::runtime_error);
    {
        std::ofstream out(bad, std::ios::binary | std::ios::app);
        out << "0123456789abcdef";
    }
    EXPECT_THROW(inflow_plane::read(bad), std::runtime_error);
    EXPECT_EQ(inflow_plane::list(dir), (std::vector<std::string>{file, bad}));
}

TEST(PrecursorInflowTest, PlaneProbeAndInletReproduceALinearField) {
    // A linear field is exact for the point values of every reconstruction and for the inlet's bilinear
    // interpolation, so the plane written by the precursor and the targets on another mesh are its values
    const std::string dir = (rank_scratch_dir() / "mallard_planes_linear").string();
    std::filesystem::remove_all(dir);
    run_serial(linear_input(dir));
    const std::vector<std::string> files = inflow_plane::list(dir);
    ASSERT_GE(files.size(), 1u);
    const inflow_plane::Plane p = inflow_plane::read(files[0]);
    EXPECT_EQ(p.time, 0.0);
    EXPECT_EQ(p.step, 0u);
    const std::vector<std::string> fields = N_DIM == 3 ? std::vector<std::string>{"RHO", "U_X", "U_Y", "U_Z", "P"}
                                                       : std::vector<std::string>{"RHO", "U_X", "U_Y", "P"};
    ASSERT_EQ(p.fields, fields);
    EXPECT_EQ(p.grid.normal, 0u);
    EXPECT_EQ(p.grid.n[0], 9u);
    EXPECT_EQ(p.grid.lo[0], 0.2);
    EXPECT_EQ(p.grid.hi[0], 0.4);
    double err = 0.0;
    for (uint32_t i0 = 0; i0 < p.grid.n[0]; i0++) {
        for (uint32_t i1 = 0; i1 < p.grid.n[1]; i1++) {
            Point x{};
            x[0] = 0.5;
            x[1] = p.grid.coordinate(0, i0);
            if constexpr (N_DIM == 3) x[2] = p.grid.coordinate(1, i1);
            const auto u = linear_u(x);
            const size_t row = (size_t(i0) * p.grid.n[1] + i1) * fields.size();
            err = std::max(err, std::abs(p.values[row] - 1.0));
            for (size_t d = 0; d < N_DIM; d++) err = std::max(err, std::abs(p.values[row + 1 + d] - u[d]));
            err = std::max(err, std::abs(p.values[row + 1 + N_DIM] - P0) / P0);
        }
    }
    EXPECT_LT(err, precision_tol(1e-11, 1e-5));

    // Two planes of the linear field (a record needs two): the targets at any time are the field at x = 0.5
    inflow_plane::Plane second = p;
    second.time = 0.01;
    inflow_plane::write(inflow_plane::file_name(dir, 1), second);
    // An inlet of another mesh over [0, 0.2] x [0, 0.1], moved onto the plane by translate
    std::ostringstream section;
    section << "[mesh]\ntype = \"" << (N_DIM == 3 ? "cartesian" : "cartesian_tri") << "\"\nNx = 3\nNy = 7\nLx = 0.3\nLy = 0.2\n"
            << (N_DIM == 3 ? "Nz = 4\nLz = 0.1\n" : "");
    Inlet inlet(section.str(), "planes = \"" + dir + "\"\ntranslate = [0.0, -0.2" + (N_DIM == 3 ? ", -0.15]\n" : "]\n"));
    double target_err = 0.0;
    for (const double t : {0.0, 0.004, 0.37}) {
        const auto u = inlet.at(t);
        for (size_t i = 0; i < inlet.faces.size(); i++) {
            Point x = inlet.x[i];
            x[0] = 0.5;
            x[1] += 0.2;
            if constexpr (N_DIM == 3) x[2] += 0.15;
            const auto exact = linear_u(x);
            for (size_t d = 0; d < N_DIM; d++) target_err = std::max(target_err, std::abs(u[i][d] - exact[d]));
        }
    }
    EXPECT_LT(target_err, precision_tol(1e-11, 1e-5));
}

TEST(PrecursorInflowTest, TargetsInterpolateTheRecordInTimeAndLoopOverIt) {
    const std::string dir = (rank_scratch_dir() / "mallard_planes_record").string();
    constexpr uint32_t N = 11;
    constexpr double T0 = 2.0, DT = 0.05;  // the record spans t = 2 to 2.5
    write_record(dir, N, T0, DT);
    const std::string mesh = mesh_text("cartesian", 6, 9, 4, false);
    // The record's value at a face and record time r (from its first plane): linear between planes
    auto record = [&](const Point & x, double r) {
        const double q = r / DT;
        const uint32_t m = std::min(static_cast<uint32_t>(std::floor(q)), N - 2);
        const double a = q - m;
        const auto u0 = record_u(x[1], N_DIM == 3 ? x[2] : 0.0, T0 + m * DT);
        const auto u1 = record_u(x[1], N_DIM == 3 ? x[2] : 0.0, T0 + (m + 1) * DT);
        std::array<double, N_DIM> u{};
        for (size_t d = 0; d < N_DIM; d++) u[d] = (1.0 - a) * u0[d] + a * u1[d];
        return u;
    };
    auto mean = [&](const Point & x) {
        std::array<double, N_DIM> u{};
        for (uint32_t k = 0; k < N; k++) {
            const auto v = record_u(x[1], N_DIM == 3 ? x[2] : 0.0, T0 + k * DT);
            for (size_t d = 0; d < N_DIM; d++) u[d] += v[d] / N;
        }
        return u;
    };
    const double tol = precision_tol<double>(1e-12, 2e-5);
    auto max_error = [&](Inlet & inlet, double t, auto expected) {
        const auto u = inlet.at(t);
        double e = 0.0;
        for (size_t i = 0; i < inlet.faces.size(); i++) {
            const auto v = expected(inlet.x[i]);
            for (size_t d = 0; d < N_DIM; d++) e = std::max(e, std::abs(u[i][d] - v[d]));
        }
        return e;
    };

    // Default: run time 0 is the first plane; within the record the planes are interpolated linearly
    {
        Inlet inlet(mesh, "planes = \"" + dir + "\"\n");
        EXPECT_EQ(inlet.inflow->n_planes(), N);
        EXPECT_NEAR(inlet.inflow->spacing(), DT, 1e-14);
        EXPECT_NEAR(inlet.inflow->period(), (N - 1) * DT - DT, 1e-14);  // the blend defaults to a plane spacing
        for (const double t : {0.0, 0.05, 0.123, 0.3999}) {
            EXPECT_LT(max_error(inlet, t, [&](const Point & x) { return record(x, t); }), tol) << t;
        }
    }
    // start_time drops the planes before it; past the record's end without a blend it starts over
    {
        Inlet inlet(mesh, "planes = \"" + dir + "\"\nstart_time = 2.1\nblend_time = 0.0\n");
        EXPECT_EQ(inlet.inflow->n_planes(), N - 2);
        EXPECT_NEAR(inlet.inflow->period(), 0.4, 1e-14);
        EXPECT_LT(max_error(inlet, 0.07, [&](const Point & x) { return record(x, 0.17); }), tol);
        EXPECT_LT(max_error(inlet, 0.4 + 0.07, [&](const Point & x) { return record(x, 0.17); }), tol);
    }
    // With a blend B, pass k > 0 starts with the end of the record faded into its start, the fluctuations
    // weighted to keep their variance, and the scales apply to the mean and the fluctuations
    {
        const double B = 0.12, P = (N - 1) * DT - B;
        Inlet inlet(mesh, "planes = \"" + dir + "\"\nblend_time = 0.12\nmean_scale = 1.5\nfluctuation_scale = 0.5\n");
        EXPECT_NEAR(inlet.inflow->period(), P, 1e-14);
        auto scaled = [&](const Point & x, double r_new, double r_old, double w) {
            const auto m = mean(x);
            const auto a = record(x, r_new), b = record(x, r_old);
            std::array<double, N_DIM> u{};
            const double norm = r_old < 0.0 ? 1.0 : 1.0 / std::sqrt(w * w + (1.0 - w) * (1.0 - w));
            for (size_t d = 0; d < N_DIM; d++) {
                const double f = r_old < 0.0 ? a[d] - m[d] : norm * (w * (a[d] - m[d]) + (1.0 - w) * (b[d] - m[d]));
                u[d] = 1.5 * m[d] + 0.5 * f;
            }
            return u;
        };
        // The first pass has nothing to blend with
        EXPECT_LT(max_error(inlet, 0.03, [&](const Point & x) { return scaled(x, 0.03, -1.0, 1.0); }), tol);
        // The second pass at s = 0.03 into the blend: w = 0.25
        EXPECT_LT(max_error(inlet, P + 0.03, [&](const Point & x) { return scaled(x, 0.03, P + 0.03, 0.25); }), tol);
        // ... and after the blend, the record alone again; the third pass repeats the second
        EXPECT_LT(max_error(inlet, P + 0.2, [&](const Point & x) { return scaled(x, 0.2, -1.0, 1.0); }), tol);
        EXPECT_LT(max_error(inlet, 2 * P + 0.03, [&](const Point & x) { return scaled(x, 0.03, P + 0.03, 0.25); }), tol);
        // Continuous across the loop: the blend starts where the record's end left off
        const auto before = inlet.at(P - 1e-9), after = inlet.at(P + 1e-9);
        double jump = 0.0;
        for (size_t i = 0; i < before.size(); i++) {
            for (size_t d = 0; d < N_DIM; d++) jump = std::max(jump, std::abs(before[i][d] - after[i][d]));
        }
        EXPECT_LT(jump, precision_tol(1e-6, 1e-4));
    }
}

TEST(PrecursorInflowTest, PlaneFilesDoNotDependOnTheRanks) {
    // The precursor distributed (on the ranks of the run) and undistributed writes the same planes bit for bit
    const std::string shared = (scratch_dir() / "mallard_planes_ranks").string();
    const std::string own = (rank_scratch_dir() / "mallard_planes_ranks_serial").string();
    if (comm::is_root()) std::filesystem::remove_all(shared);
    std::filesystem::remove_all(own);
    comm::barrier();
    {
        Solver s;
        s.init(parse_toml(precursor_input(shared, 0.05)));
        s.run();
    }
    // A fresh run empties the directory of the planes of an earlier one
    inflow_plane::Plane stale;
    stale.grid = section_grid(2, 2);
    stale.time = 7.0;
    stale.fields = {"U_X"};
    stale.values.assign(stale.grid.points(), 1.0);
    inflow_plane::write(inflow_plane::file_name(own, 700), stale);
    run_serial(precursor_input(own, 0.05));
    comm::barrier();
    const std::vector<std::string> a = inflow_plane::list(shared), b = inflow_plane::list(own);
    ASSERT_EQ(a.size(), 6u);
    ASSERT_EQ(a.size(), b.size());
    double varies = 0.0;
    for (size_t k = 0; k < a.size(); k++) {
        const inflow_plane::Plane p = inflow_plane::read(a[k]), q = inflow_plane::read(b[k]);
        EXPECT_EQ(p.time, q.time);
        EXPECT_NEAR(p.time, 0.01 * double(k), precision_tol<double>(1e-12, 1e-8)) << "planes land on their times, in rtype";
        ASSERT_EQ(p.values.size(), q.values.size());
        for (size_t i = 0; i < p.values.size(); i++) {
            EXPECT_EQ(p.values[i], q.values[i]) << a[k] << " value " << i << " on " << comm::size() << " ranks";
        }
        const inflow_plane::Plane first = inflow_plane::read(a[0]);
        for (size_t i = 0; i < p.values.size(); i++) varies = std::max(varies, std::abs(p.values[i] - first.values[i]));
    }
    EXPECT_GT(varies, 1e-3) << "the record changes in time";
}

TEST(PrecursorInflowTest, InletMatchesSerialOnAnyRanksWithAndWithoutStepGraphs) {
    // Planes of an undistributed precursor feed a main run on another mesh and partition
    const std::string dir = (rank_scratch_dir() / "mallard_planes_main").string();
    std::filesystem::remove_all(dir);
    run_serial(precursor_input(dir, 0.05));  // 20 steps run past the record and loop
    expect_matches_serial_with_and_without_step_graphs(main_input(dir, uniform_init(), 20));
}

TEST(PrecursorInflowTest, RestartedRunMatchesUninterruptedRunExactly) {
    // The inlet's only state is the time; the run loops over the record (0.1) with a blend
    const std::string dir = (rank_scratch_dir() / "mallard_planes_restart").string();
    std::filesystem::remove_all(dir);
    run_serial(precursor_input(dir + "/planes", 0.1));
    const std::string extra = "blend_time = 0.02\n";
    Solver straight;
    straight.set_distributed(false);
    straight.init(parse_toml(main_input(dir + "/planes", uniform_init(), 40, extra, dir + "/a")));
    straight.run();
    straight.copy_device_to_host();
    EXPECT_GT(straight.get_time(), 0.1 + 0.02) << "the run loops over the record";

    Solver first;
    first.set_distributed(false);
    first.init(parse_toml(main_input(dir + "/planes", uniform_init(), 20, extra, dir + "/b")));
    first.run();
    Solver second;
    second.set_distributed(false);
    second.init(parse_toml(main_input(dir + "/planes",
                                      "type = \"restart\"\nfile = \"" + dir + "/b/restart_000020.restart\"\n", 40,
                                      extra, dir + "/b")));
    second.run();
    second.copy_device_to_host();

    ASSERT_EQ(second.get_step(), straight.get_step());
    EXPECT_EQ(second.get_time(), straight.get_time());
    double v_max = 0.0;
    for (uint32_t i = 0; i < straight.get_mesh()->n_cells; i++) {
        for (uint8_t v = 0; v < N_CONSERVATIVE; v++) {
            EXPECT_EQ(second.h_conservatives(i, v), straight.h_conservatives(i, v));
        }
        v_max = std::max(v_max, std::abs(double(straight.h_primitives(i, 2))));
    }
    EXPECT_GT(v_max, 1e-3) << "the precursor's disturbance has entered the domain";
}

TEST(PrecursorInflowTest, InvalidInputIsRejected) {
    const std::string dir = (rank_scratch_dir() / "mallard_planes_invalid").string();
    write_record(dir, 4, 0.0, 0.1);
    auto fails = [&](const std::string & input, const std::string & text) {
        Solver s;
        s.set_distributed(false);
        try {
            s.init(parse_toml(input));
            ADD_FAILURE() << "accepted: " << text;
        } catch (const std::exception & e) {
            EXPECT_NE(std::string(e.what()).find(text), std::string::npos) << e.what();
        }
    };
    const std::string base = main_input(dir, uniform_init(), 1);
    auto with = [&](const std::string & from, const std::string & to) {
        std::string s = base;
        s.replace(s.find(from), from.size(), to);
        return s;
    };
    fails(with("nscbc.L = 1.0\n[boundaries.precursor]", "[boundaries.precursor]"), "needs `nscbc`");
    fails(with("T = 1.0\nnscbc.L", "T = 1.0\nu = [1.0, 0.0" + std::string(N_DIM == 3 ? ", 0.0" : "") + "]\nnscbc.L"),
          "planes give the velocity");
    fails(main_input(dir + "_none", uniform_init(), 1), "holds no plane files");
    fails(main_input(dir, uniform_init(), 1, "blend_time = 0.2\n"), "more than half the record");
    fails(main_input(dir, uniform_init(), 1, "translate = [0.0, 0.5" + std::string(N_DIM == 3 ? ", 0.0" : "") + "]\n"),
          "lies outside the planes");
    fails(main_input(dir, uniform_init(), 1, "pivot = [0.0, 0.0" + std::string(N_DIM == 3 ? ", 0.0" : "") + "]\n"),
          "center of rotate");
    fails(main_input(dir, uniform_init(), 1, "fields = [\"U\", \"T\", \"RHO\"]\n"), "both T and RHO");
    fails(main_input(dir, uniform_init(), 1, "fields = [\"T\"]\n"), "has no \"U\"");
    fails(main_input(dir, uniform_init(), 1, "resident_planes = 3\n"), "at least 4 planes");
    // A missing plane leaves the record unevenly spaced
    std::filesystem::remove(inflow_plane::file_name(dir, 102));
    fails(base, "not evenly spaced");
    // A plane probe's corners share one coordinate, and planes are written by plane probes only
    std::string p = precursor_input(dir + "_probe", 0.01);
    fails(p.replace(p.find("end = [0.5"), 10, "end = [0.7"), "share exactly one coordinate");
    std::string q = precursor_input(dir + "_probe", 0.01);
    fails(q.replace(q.find("type = \"plane\""), 14, "type = \"points\"\npoints = [[0.5, 0.1" +
                                                       std::string(N_DIM == 3 ? ", 0.1" : "") + "]]"),
          "not one");
}

TEST(PrecursorInflowTest, ObliqueInletReadsThePlanesTurnedOntoIt) {
    // The planes, normal to x, turned and moved by the motion that tilted the inlet: each face reads them at its
    // point carried back, q = Q^T (x - t), and its velocity is the planes' turned by Q
    const std::string dir = (rank_scratch_dir() / "mallard_planes_oblique").string();
    constexpr uint32_t N = 6;
    constexpr double DT = 0.05;
    write_record(dir, N, 0.0, DT);
    const MeshTransform M = tilt_transform();
    std::array<uint32_t, N_DIM> n{};
    n.fill(4);
    n[1] = 6;
    const std::string mesh = tilted_box("precursor_oblique_inlet.msh", 0.3, n);
    std::string table = "planes = \"" + dir + "\"\n" + tilt();
    Inlet inlet(mesh, table);
    double normal = 0.0;
    for (const uint32_t f : inlet.faces) {
        double largest = 0.0;
        for (size_t d = 0; d < N_DIM; d++) {
            const double n_d = double(inlet.mesh->h_face_normals(f, d)) / double(inlet.mesh->h_face_area(f));
            largest = std::max(largest, std::abs(n_d));
        }
        normal = std::max(normal, largest);
    }
    ASSERT_LT(normal, 0.95) << "the inlet is normal to no axis";
    double err = 0.0;
    for (const double t : {0.0, 0.05, 0.123}) {
        const auto u = inlet.at(t);
        for (size_t i = 0; i < inlet.faces.size(); i++) {
            std::array<double, N_DIM> q{};
            for (size_t a = 0; a < N_DIM; a++) {
                for (size_t e = 0; e < N_DIM; e++) q[a] += M.matrix[e][a] * (inlet.x[i][e] - M.translation[e]);
            }
            const auto v = record_at(record_u, q[1], N_DIM == 3 ? q[2] : 0.0, t, N, 0.0, DT);
            for (size_t d = 0; d < N_DIM; d++) {
                double expected = 0.0;
                for (size_t e = 0; e < N_DIM; e++) expected += M.matrix[d][e] * v[e];
                err = std::max(err, std::abs(u[i][d] - expected));
            }
        }
    }
    EXPECT_LT(err, precision_tol(1e-11, 2e-5));
    // Unturned, the planes are normal to x and the inlet is not
    const std::string translate = N_DIM == 3 ? "translate = [0.7, -0.2, 0.1]\n" : "translate = [0.7, -0.2]\n";
    try {
        Inlet unturned(mesh, "planes = \"" + dir + "\"\n" + translate);
        ADD_FAILURE() << "an inlet off the planes' axis was accepted";
    } catch (const InputError & e) {
        EXPECT_NE(std::string(e.what()).find("precursor.rotate"), std::string::npos) << e.what();
    }
}

TEST(PrecursorInflowTest, TemperatureAndDensityTargetsComeFromThePlanes) {
    // fields adds T or RHO: its mean plus fluctuation_scale times its fluctuation (mean_scale is the velocity's)
    const std::string dir = (rank_scratch_dir() / "mallard_planes_thermo").string();
    constexpr uint32_t N = 9;
    constexpr double DT = 0.05;
    write_record(dir, N, 0.0, DT);
    const std::string mesh = mesh_text("cartesian", 6, 9, 4, false);
    const double tol = precision_tol<double>(1e-12, 2e-5);
    for (const std::string field : {"T", "RHO"}) {
        auto f = [&](double y, double z, double t) { return field == "T" ? record_T(y, z, t) : record_rho(y, z, t); };
        Inlet inlet(mesh, "planes = \"" + dir + "\"\nfields = [\"U\", \"" + field +
                              "\"]\nmean_scale = 1.5\nfluctuation_scale = 0.5\n");
        double err = 0.0, u_err = 0.0;
        for (const double t : {0.0, 0.07, 0.33}) {
            const auto thermo = inlet.thermo_at(t);
            const auto u = inlet.at(t);
            for (size_t i = 0; i < inlet.faces.size(); i++) {
                const double y = inlet.x[i][1], z = N_DIM == 3 ? inlet.x[i][2] : 0.0;
                const double m = record_mean(f, y, z, N, 0.0, DT);
                err = std::max(err, std::abs(thermo[i] - (m + 0.5 * (record_at(f, y, z, t, N, 0.0, DT) - m))));
                const auto mu = record_mean(record_u, y, z, N, 0.0, DT);
                const auto v = record_at(record_u, y, z, t, N, 0.0, DT);
                for (size_t d = 0; d < N_DIM; d++) {
                    u_err = std::max(u_err, std::abs(u[i][d] - (1.5 * mu[d] + 0.5 * (v[d] - mu[d]))));
                }
            }
        }
        EXPECT_LT(err, tol) << field;
        EXPECT_LT(u_err, tol) << field;
    }
}

TEST(PrecursorInflowTest, PlaneTemperatureOrDensityEntersTheDomain) {
    // The inlet's own T = 1 and rho = 1; the planes' T is about 1.35, their rho about 0.75
    const std::string dir = (rank_scratch_dir() / "mallard_planes_thermo_run").string();
    write_record(dir, 11, 0.0, 0.05);
    auto first_column = [&](const std::string & extra) {
        Solver s;
        s.set_distributed(false);
        s.init(parse_toml(main_input(dir, uniform_init(), 30, extra)));
        s.run();
        s.copy_device_to_host();
        double T = 0.0, rho = 0.0;
        uint32_t n = 0;
        for (uint32_t i = 0; i < s.get_mesh()->n_cells; i++) {
            if (!(s.get_mesh()->h_cell_coords(i, 0) < rtype(0.1))) continue;
            T += double(s.h_primitives(i, N_DIM + 1));
            rho += double(s.h_conservatives(i, 0));
            n++;
        }
        return std::array<double, 2>{T / n, rho / n};
    };
    const auto own = first_column("");
    const auto by_T = first_column("fields = [\"U\", \"T\"]\n");
    const auto by_rho = first_column("fields = [\"U\", \"RHO\"]\n");
    EXPECT_NEAR(own[0], 1.0, 0.05);
    EXPECT_NEAR(own[1], 1.0, 0.05);
    // Partly there after 30 steps, far from the inlet's own state
    EXPECT_GT(by_T[0], 1.15) << by_T[0];
    EXPECT_LT(by_rho[1], 0.9) << by_rho[1];
}

TEST(PrecursorInflowTest, ObliqueInletWithTemperatureMatchesSerialOnAnyRanksWithAndWithoutStepGraphs) {
    const std::string dir = (rank_scratch_dir() / "mallard_planes_oblique_run").string();
    write_record(dir, 11, 0.0, 0.05);
    std::array<uint32_t, N_DIM> n{};
    n.fill(4);
    n[0] = 8;
    n[1] = 6;
    std::ostringstream s;
    s.precision(17);
    s << "[run]\nn_steps = 20\ncfl = 0.5\n" << tilted_box("precursor_oblique_run.msh", 1.0, n) << "[initialize]\n"
      << "type = \"constant\"\nu = [0.0, 0.0" << (N_DIM == 3 ? ", 0.0" : "") << "]\np = " << P0 << "\nT = 1.0\n"
      << "[[boundaries]]\nname = \"left\"\ntype = \"inlet_state\"\np = " << P0 << "\nT = 1.0\nnscbc.L = 1.0\n"
      << "[boundaries.precursor]\nplanes = \"" << dir << "\"\nfields = [\"U\", \"T\"]\n" << tilt()
      << "[[boundaries]]\nname = \"right\"\ntype = \"outlet_pressure\"\np = " << P0 << "\nnscbc.L = 1.0\n"
      << physics_text();
    for (const char * side : {"bottom", "top", "back", "front"}) {
        if (N_DIM == 3 || std::string(side) == "bottom" || std::string(side) == "top") {
            s << "[[boundaries]]\nname = \"" << side << "\"\ntype = \"symmetry\"\n";
        }
    }
    expect_matches_serial_with_and_without_step_graphs(s.str());
}

TEST(PrecursorInflowTest, WindowOfResidentPlanesMatchesTheWholeRecord) {
    // 21 planes, 6 on the device: the window follows the time forward, across the loop's blend, and back
    const std::string dir = (rank_scratch_dir() / "mallard_planes_window").string();
    constexpr uint32_t N = 21;
    write_record(dir, N, 1.0, 0.05);
    const std::string mesh = mesh_text("cartesian", 6, 9, 4, false);
    const std::string table = "planes = \"" + dir + "\"\nblend_time = 0.12\nmean_scale = 1.5\nfluctuation_scale = 0.5\n"
                              "fields = [\"U\", \"T\"]\n";
    Inlet whole(mesh, table);
    Inlet window(mesh, table + "resident_planes = 6\n");
    EXPECT_EQ(whole.inflow->capacity(), N);
    EXPECT_EQ(window.inflow->capacity(), 6u);
    const double P = whole.inflow->period();
    std::vector<double> times;
    for (double t = 0.0; t < 2.5 * P; t += 0.0137) times.push_back(t);
    times.insert(times.end(), {P - 1e-7, P, P + 1e-7, P + 0.12, 2.0 * P + 0.05, 0.3, 0.0});
    for (const double t : times) {
        const auto a = whole.at(t), b = window.at(t);
        const auto ta = whole.thermo_at(t), tb = window.thermo_at(t);
        for (size_t i = 0; i < a.size(); i++) {
            for (size_t d = 0; d < N_DIM; d++) ASSERT_EQ(a[i][d], b[i][d]) << "t = " << t << ", face " << i;
            ASSERT_EQ(ta[i], tb[i]) << "t = " << t << ", face " << i;
        }
    }
    EXPECT_NO_THROW(window.inflow->check());
    EXPECT_GT(window.inflow->loads(), 2 * N) << "the window moved over the record more than twice";

    // Ahead of steps on the device: every stage up to the returned time reads resident planes ...
    const double until = window.inflow->prepare(0.4, 0.1);
    EXPECT_GE(until, 0.5);
    EXPECT_LT(until, 0.4 + 6 * 0.05);
    Kokkos::View<rtype> time("time");
    Kokkos::deep_copy(time, static_cast<rtype>(until));
    window.inflow->fill(time, window.target);
    EXPECT_NO_THROW(window.inflow->check());
    // ... and a stage past it, had the host not moved the window, is an error rather than other planes
    Kokkos::deep_copy(time, static_cast<rtype>(until + 0.1));
    window.inflow->fill(time, window.target);
    EXPECT_THROW(window.inflow->check(), InputError);
    // Steps longer than the window holds are refused
    Inlet small(mesh, "planes = \"" + dir + "\"\nresident_planes = 4\n");
    try {
        small.inflow->prepare(0.0, 0.2);
        ADD_FAILURE() << "a reach of 5 planes in a window of 4";
    } catch (const InputError & e) {
        EXPECT_NE(std::string(e.what()).find("resident_planes"), std::string::npos) << e.what();
    }
}

TEST(PrecursorInflowTest, RunWithResidentPlanesMatchesTheWholeRecordOnAnyRanksWithAndWithoutStepGraphs) {
    // A run of 120 steps loops over the record twice with 10 of its 21 planes on the device: the window is refilled
    // between the device's steps, and a stage that read a plane not resident would stop the run with an error
    const std::string dir = (rank_scratch_dir() / "mallard_planes_window_run").string();
    std::filesystem::remove_all(dir);
    run_serial(precursor_input(dir, 0.2));
    ASSERT_EQ(inflow_plane::list(dir).size(), 21u);
    const std::string windowed = main_input(dir, uniform_init(), 120, "blend_time = 0.03\nresident_planes = 10\n");
    auto run = [](std::string input, const std::string & run_keys, const bool graph_path) {
        input.insert(input.find("[run]\n") + 6, run_keys);
        auto s = std::make_unique<Solver>();
        s->set_distributed(false);
        s->set_uncaptured_step_graphs(graph_path);
        s->init(parse_toml(input));
        s->run();
        s->copy_device_to_host();
        return s;
    };
    const auto whole = run(main_input(dir, uniform_init(), 120, "blend_time = 0.03\n"), "", false);
    EXPECT_GT(whole->get_time(), 2.0 * 0.2) << "the run loops over the record twice";
    // Steps by the host (step_queue = 0), and on the device, by kernel and by the step graph's path
    for (const auto & [keys, graph_path] : {std::pair<std::string, bool>{"step_queue = 0\n", false},
                                            std::pair<std::string, bool>{"", false}, std::pair<std::string, bool>{"", true}}) {
        const auto s = run(windowed, keys, graph_path);
        SCOPED_TRACE(keys + (graph_path ? "with the step graph's path" : ""));
        ASSERT_EQ(s->get_step(), whole->get_step());
        EXPECT_EQ(s->get_time(), whole->get_time());
        uint64_t differ = 0;
        for (uint32_t i = 0; i < whole->get_mesh()->n_cells; i++) {
            for (uint8_t v = 0; v < N_CONSERVATIVE; v++) differ += s->h_conservatives(i, v) != whole->h_conservatives(i, v);
        }
        EXPECT_EQ(differ, 0u);
    }
    expect_matches_serial_with_and_without_step_graphs(windowed);
}

TEST(PrecursorInflowTest, PlaneTimesOfASinglePrecisionPrecursorAreEvenlySpaced) {
    // A single-precision precursor's plane times are its float time: within roundings of the even record, which
    // the inlet reads in any build, while a missing plane is still caught
    const std::string dir = (rank_scratch_dir() / "mallard_planes_single_time").string();
    write_record(dir, 101, 0.0, 0.01, true);
    const std::string mesh = mesh_text("cartesian", 6, 9, 4, false);
    Inlet inlet(mesh, "planes = \"" + dir + "\"\n");
    EXPECT_EQ(inlet.inflow->n_planes(), 101u);
    EXPECT_NEAR(inlet.inflow->spacing(), 0.01, 1e-8);
    std::filesystem::remove(inflow_plane::file_name(dir, 150));
    try {
        Inlet missing(mesh, "planes = \"" + dir + "\"\n");
        ADD_FAILURE() << "a record without plane 50 accepted";
    } catch (const InputError & e) {
        EXPECT_NE(std::string(e.what()).find("not evenly spaced"), std::string::npos) << e.what();
    }
}
