/**
 * @file polyhedra_test.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Polyhedral cells: their geometry, OpenFOAM and Fluent meshes of them,
 *        and the solver and output on them.
 * @version 0.12
 * @date 2026-12-07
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
#include <iterator>
#include <memory>
#include <span>
#include <sstream>
#include <string>
#include <vector>

#include "face_reconstruction.h"
#include "mesh.h"
#include "mesh_file.h"
#include "periodic_fixtures.h"
#include "polyhedral_fixtures.h"
#include "scratch.h"
#include "solver.h"
#include "test_fixtures.h"

namespace {

/** @brief Faces (PolyhedronFaces) from lists of local nodes. */
std::vector<uint32_t> stream(const std::vector<std::vector<uint32_t>> & faces) {
    std::vector<uint32_t> out;
    for (const auto & f : faces) {
        out.push_back(static_cast<uint32_t>(f.size()));
        out.insert(out.end(), f.begin(), f.end());
    }
    return out;
}

std::vector<std::vector<uint32_t>> reversed(std::vector<std::vector<uint32_t>> faces) {
    for (auto & f : faces) std::reverse(f.begin(), f.end());
    return faces;
}

/**
 * @brief The L-shaped prism: the hexagon (0,0) (2,0) (2,1) (1,1) (1,2) (0,2),
 *        not convex, extruded over 0 <= z <= 1 (area 3, centroid (5/6, 5/6)),
 *        outward faces.
 */
void l_prism(std::vector<std::array<rtype, 3>> & nodes, std::vector<std::vector<uint32_t>> & faces) {
    const double xy[6][2] = {{0, 0}, {2, 0}, {2, 1}, {1, 1}, {1, 2}, {0, 2}};
    nodes.clear();
    for (int z = 0; z < 2; z++) {
        for (const auto & p : xy) nodes.push_back({rtype(p[0]), rtype(p[1]), rtype(z)});
    }
    faces = {{5, 4, 3, 2, 1, 0}, {6, 7, 8, 9, 10, 11}};
    for (uint32_t k = 0; k < 6; k++) faces.push_back({k, (k + 1) % 6, (k + 1) % 6 + 6, k + 6});
}

std::string case_dir(const std::string & name) { return (rank_scratch_dir() / ("mallard_polyhedra_" + name)).string(); }

/** @brief A solver on the checkerboard mesh, periodic in every direction. */
std::unique_ptr<Solver> periodic_solver(const std::string & dir, const std::string & recon, const std::string & run,
                                        const std::string & extra = "", const std::string & physics = "type = \"euler\"\n") {
    std::ostringstream s;
    s << "[run]\n" << run << "[mesh]\ntype = \"file\"\nfilename = \"" << dir << "\"\n"
      << "[[periodic]]\nzones = [\"left\", \"right\"]\ntranslation = [1.0, 0.0, 0.0]\n"
      << "[[periodic]]\nzones = [\"bottom\", \"top\"]\ntranslation = [0.0, 1.0, 0.0]\n"
      << "[[periodic]]\nzones = [\"back\", \"front\"]\ntranslation = [0.0, 0.0, 1.0]\n"
      << "[initialize]\ntype = \"constant\"\nu = [0.0, 0.0, 0.0]\np = 1.0\nT = 1.0\n"
      << "[numerics]\nriemann_solver = \"HLLC\"\ntime_integrator = \"SSPRK3\"\ncheck_nan = true\n"
      << "[numerics.face_reconstruction]\ntype = \"" << recon << "\"\n"
      << "[physics]\n" << physics << "gamma = 1.4\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\n"
      << "[output]\ncheck_interval = 1000000\n" << extra;
    auto solver = std::make_unique<Solver>();
    solver->set_distributed(false);
    solver->init(parse_toml(s.str()));
    return solver;
}

} // namespace

TEST(PolyhedraTest, VolumeAndCentroidOfANonConvexPolyhedronInEitherOrientation) {
    std::vector<std::array<rtype, 3>> nodes;
    std::vector<std::vector<uint32_t>> faces;
    l_prism(nodes, faces);
    for (const auto & f : {stream(faces), stream(reversed(faces))}) {
        const CellGeometry g = cell_geometry(nodes, false, f);
        EXPECT_NEAR(g.volume, 3.0, roundoff(1e-14));
        EXPECT_NEAR(g.centroid[0], 5.0 / 6.0, roundoff(1e-14));
        EXPECT_NEAR(g.centroid[1], 5.0 / 6.0, roundoff(1e-14));
        EXPECT_NEAR(g.centroid[2], 0.5, roundoff(1e-14));
    }
}

TEST(PolyhedraTest, FaceBasedCellsBecomePolyhedraOnlyWhenNoStandardTypeFits) {
    // The L prism by its faces in global node ids, one face given inward (its cell on the normal's side)
    std::vector<std::array<rtype, 3>> nodes;
    std::vector<std::vector<uint32_t>> local;
    l_prism(nodes, local);
    std::vector<std::vector<uint64_t>> faces;
    for (const auto & f : local) faces.emplace_back(f.begin(), f.end());
    std::vector<bool> inward(faces.size(), false);
    std::reverse(faces[3].begin(), faces[3].end());
    inward[3] = true;
    std::vector<std::span<const uint64_t>> spans(faces.begin(), faces.end());
    std::vector<uint64_t> cell;
    std::vector<uint32_t> polyhedron;
    ASSERT_TRUE(cell_of_faces(spans, inward, 0, "test", cell, polyhedron));
    EXPECT_EQ(cell.size(), 12u);
    EXPECT_EQ(polyhedron_face_list(polyhedron).size(), 8u);
    std::vector<std::array<rtype, 3>> ordered;
    for (uint64_t n : cell) ordered.push_back(nodes[n]);
    EXPECT_NEAR(cell_geometry(ordered, false, polyhedron).volume, 3.0, roundoff(1e-14));

    // A hexahedron stays one
    const std::vector<std::vector<uint64_t>> hex = {{0, 3, 2, 1}, {4, 5, 6, 7}, {0, 1, 5, 4},
                                                    {1, 2, 6, 5}, {2, 3, 7, 6}, {3, 0, 4, 7}};
    spans.assign(hex.begin(), hex.end());
    EXPECT_FALSE(cell_of_faces(spans, std::vector<bool>(6, false), 0, "test", cell, polyhedron));
    EXPECT_EQ(cell.size(), 8u);

    // Open (a side missing) or inconsistently oriented (a face's orientation flag wrong): errors
    spans.assign(faces.begin(), faces.end() - 1);
    EXPECT_THROW(cell_of_faces(spans, std::vector<bool>(inward.begin(), inward.end() - 1), 0, "test", cell, polyhedron),
                 std::runtime_error);
    spans.assign(faces.begin(), faces.end());
    EXPECT_THROW(cell_of_faces(spans, std::vector<bool>(faces.size(), false), 0, "test", cell, polyhedron),
                 std::runtime_error);
}

TEST(PolyhedraTest, OpenFoamAndFluentCheckerboardMeshesHaveExactGeometry) {
    // OpenFOAM; Fluent ASCII (mixed cell types) and binary (a polyhedral cell zone), faces of either orientation
    struct Case {
        const char * format;
        bool binary, normal_into_c0;
    };
    for (const Case & m : {Case{"openfoam", false, false}, Case{"fluent", false, false}, Case{"fluent", true, false},
                           Case{"fluent", false, true}}) {
        for (const double warp : {0.0, 0.04}) {
            SCOPED_TRACE(std::string(m.format) + (m.binary ? " binary" : "") + (m.normal_into_c0 ? " normals into c0" : "") +
                         " warp " + std::to_string(warp));
            const bool fluent = std::string(m.format) == "fluent";
            const std::string dir = case_dir("geometry");
            const std::string file = fluent ? dir + "/mesh.msh" : dir;
            const uint64_t n_cells = fluent ? write_checkerboard_fluent(file, 4, warp, m.binary, m.normal_into_c0)
                                            : write_checkerboard_polymesh(dir, 4, warp);
            Mesh mesh;
            mesh.init_file(file);
            ASSERT_EQ(mesh.n_cells, n_cells);
            uint32_t n_polyhedra = 0;
            double total = 0.0;
            for (uint32_t c = 0; c < mesh.n_cells; c++) {
                total += double(mesh.h_cell_volume(c));
                // Closed: the outward area vectors cancel
                std::array<double, 3> sum = {0.0, 0.0, 0.0};
                for (uint32_t k = 0; k < mesh.h_n_faces_of_cell(c); k++) {
                    const uint32_t f = mesh.h_face_of_cell(c, k);
                    const double sign = mesh.h_cells_of_face(f, 0) == int32_t(c) ? 1.0 : -1.0;
                    for (size_t i = 0; i < 3; i++) sum[i] += sign * double(mesh.h_face_normals(f, i));
                }
                for (size_t i = 0; i < 3; i++) EXPECT_NEAR(sum[i], 0.0, roundoff(1e-14)) << "cell " << c;
                if (mesh.h_cell_type(c) != CellType::POLYHEDRON) continue;
                n_polyhedra++;
                EXPECT_EQ(mesh.h_n_nodes_of_cell(c), 26u);
                EXPECT_EQ(mesh.h_n_faces_of_cell(c), 24u);
                if (warp > 0.0) continue;
                // A whole block of the unwarped mesh: its volume and center
                EXPECT_NEAR(mesh.h_cell_volume(c), 1.0 / 64.0, roundoff(1e-15));
                for (size_t i = 0; i < 3; i++) {
                    const double x = double(mesh.h_cell_coords(c, i));
                    EXPECT_NEAR(x * 4.0 - 0.5, std::round(x * 4.0 - 0.5), roundoff(1e-13)) << "cell " << c;
                }
            }
            EXPECT_EQ(n_polyhedra, 32u);
            EXPECT_NEAR(total, 1.0, roundoff(1e-13));
            for (const char * zone : CheckerboardMesh::patch_names) EXPECT_NE(mesh.get_face_zone(zone), nullptr) << zone;
        }
    }
}

TEST(PolyhedraTest, LimiterFramesOfPolyhedraAreTheAxesAndNeverTheFlows) {
    // The frames of edges hold at most a hexahedron's faces and vertices; warped hexahedra take frames of the flow
    const std::string dir = case_dir("frames");
    write_checkerboard_polymesh(dir, 4, 0.04);
    auto mesh = std::make_shared<Mesh>();
    mesh->init_file(dir);
    mesh->copy_host_to_device();
    auto muscl = std::make_unique<MUSCL>();
    muscl->set_mesh(mesh);
    muscl->set_boundaries(make_uniform_boundaries(*mesh, BoundaryType::OUTLET_EXTRAPOLATION));
    muscl->init(parse_toml("type = \"MUSCL\"\nlimiter = \"barth_jespersen\"\n"));
    ASSERT_GT(muscl->flow_cells.extent(0), 0u);
    const auto flow = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), muscl->flow_cells);
    const auto frames = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), muscl->setup_frames);
    uint32_t n_polyhedra = 0;
    for (uint32_t c = 0; c < mesh->n_cells; c++) {
        if (mesh->h_cell_type(c) != CellType::POLYHEDRON) continue;
        n_polyhedra++;
        EXPECT_EQ(flow(c), 0) << "cell " << c;
        if (frames.extent(0) == 0) continue;
        FOR_I_DIM for (uint8_t j = 0; j < N_DIM; j++) EXPECT_EQ(frames(c, i, j), (i == j) ? 1.0_r : 0.0_r) << "cell " << c;
    }
    EXPECT_GT(n_polyhedra, 0u);
}

TEST(PolyhedraTest, UniformFlowStaysExactAndMassMomentumAndEnergyAreConserved) {
    const std::string dir = case_dir("free_stream");
    write_checkerboard_polymesh(dir, 4, 0.04);
    for (const char * recon : {"FO", "MUSCL"}) {
        auto uniform = periodic_solver(dir, recon, "n_steps = 10\ncfl = 0.4\n");
        set_cell_averages(*uniform, [](double, double, double, double * U) {
            U[0] = 1.3;
            U[1] = 1.3 * 0.4;
            U[2] = -1.3 * 0.25;
            U[3] = 1.3 * 0.1;
            U[4] = 0.9 / 0.4 + 0.5 * 1.3 * (0.16 + 0.0625 + 0.01);
        });
        uniform->run();
        uniform->copy_device_to_host();
        const double expected[4] = {1.3, 1.3 * 0.4, -1.3 * 0.25, 1.3 * 0.1};
        for (uint32_t c = 0; c < uniform->get_mesh()->n_owned(); c++) {
            for (size_t i = 0; i < 4; i++) ASSERT_NEAR(uniform->h_conservatives(c, i), expected[i], roundoff(1e-12)) << recon;
        }
        auto blob = periodic_solver(dir, recon, "n_steps = 10\ncfl = 0.4\n");
        set_cell_averages(*blob, [](double x, double y, double z, double * U) {
            const double g = std::exp(-30.0 * ((x - 0.4) * (x - 0.4) + (y - 0.55) * (y - 0.55) + (z - 0.5) * (z - 0.5)));
            U[0] = 1.0 + 0.5 * g;
            U[1] = 0.6 * U[0];
            U[2] = 0.3 * U[0];
            U[3] = -0.2 * U[0];
            U[4] = (1.0 + 0.8 * g) / 0.4 + 0.5 * U[0] * (0.36 + 0.09 + 0.04);
        });
        const auto before = blob->integrate_conservatives();
        blob->run();
        const auto after = blob->integrate_conservatives();
        FOR_I_CONSERVATIVE EXPECT_NEAR(after[i], before[i], roundoff(1e-12)) << recon << " variable " << int(i);
    }
}

TEST(PolyhedraTest, ShearWaveDecaysAtTheViscousRate) {
    // u = A sin(2 pi y) decays as exp(-nu (2 pi)^2 t)
    const std::string dir = case_dir("shear_wave");
    write_checkerboard_polymesh(dir, 8, 0.04);
    const double A = 0.01, nu = 0.02, t_end = 0.5;
    auto solver = periodic_solver(dir, "MUSCL", "t_stop = 0.5\ncfl = 0.4\n", "",
                                  "type = \"navier_stokes\"\nmu = 0.02\nPr = 0.72\n");
    set_cell_averages(*solver, [&](double, double y, double, double * U) {
        const double u = A * std::sin(2.0 * M_PI * y);
        U[0] = 1.0;
        U[1] = u;
        U[2] = U[3] = 0.0;
        U[4] = 1.0 / 0.4 + 0.5 * u * u;
    });
    auto amplitude = [&]() {
        solver->copy_device_to_host();
        const Mesh & m = *solver->get_mesh();
        double sum = 0.0;
        for (uint32_t c = 0; c < m.n_owned(); c++) {
            sum += 2.0 * double(solver->h_conservatives(c, 1) / solver->h_conservatives(c, 0)) *
                   std::sin(2.0 * M_PI * double(m.h_cell_coords(c, 1))) * double(m.h_cell_volume(c));
        }
        return sum;
    };
    const double a0 = amplitude();
    solver->run();
    const double decay = amplitude() / a0, exact = std::exp(-nu * 4.0 * M_PI * M_PI * t_end);
    // 0.8% off at this resolution; without viscous fluxes it would not decay at all
    EXPECT_NEAR(decay, exact, 0.02 * exact);
}

TEST(PolyhedraTest, SnapshotsAreVtuPolyhedra) {
    const std::string dir = case_dir("output");
    write_checkerboard_polymesh(dir, 4, 0.0);
    const std::string prefix = case_dir("output_snapshot");
    auto solver = periodic_solver(dir, "MUSCL", "n_steps = 1\ncfl = 0.4\n",
                                  "[[write_data]]\nprefix = \"" + prefix + "\"\nformat = \"vtu\"\ninterval = 1\nfields = [\"RHO\"]\n");
    solver->run();
    std::ifstream in(prefix + "_000001.vtu", std::ios::binary);
    ASSERT_TRUE(in) << prefix;
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    EXPECT_NE(text.find("NumberOfCells=\"288\""), std::string::npos);
    EXPECT_NE(text.find("Name=\"faces\""), std::string::npos);
    EXPECT_NE(text.find("Name=\"faceoffsets\""), std::string::npos);
    // The appended arrays, in the header's order; the last are types, faces and face offsets
    size_t n_arrays = 0;
    const std::string appended = "format=\"appended\"";
    for (size_t k = text.find(appended); k != std::string::npos; k = text.find(appended, k + 1)) n_arrays++;
    size_t at = text.find("<AppendedData encoding=\"raw\">\n_") + 31;
    std::vector<std::vector<char>> arrays;
    while (arrays.size() < n_arrays) {
        uint64_t n = 0;
        std::memcpy(&n, text.data() + at, 8);
        arrays.emplace_back(text.begin() + std::ptrdiff_t(at + 8), text.begin() + std::ptrdiff_t(at + 8 + n));
        at += 8 + n;
    }
    const auto & types = arrays[n_arrays - 3];
    ASSERT_EQ(types.size(), 288u);
    EXPECT_EQ(std::count(types.begin(), types.end(), char(VTK_POLYHEDRON)), 32);
    EXPECT_EQ(std::count(types.begin(), types.end(), char(12)), 256);
    const auto & face_bytes = arrays[n_arrays - 2], & offset_bytes = arrays[n_arrays - 1];
    std::vector<int64_t> faces(face_bytes.size() / 8), face_offsets(offset_bytes.size() / 8);
    std::memcpy(faces.data(), face_bytes.data(), face_bytes.size());
    std::memcpy(face_offsets.data(), offset_bytes.data(), offset_bytes.size());
    // Each polyhedron: 24 faces of 4 points
    EXPECT_EQ(faces.size(), 32u * (1 + 24 * 5));
    EXPECT_EQ(std::count(face_offsets.begin(), face_offsets.end(), int64_t(-1)), 256);
    for (size_t c = 0, start = 0; c < face_offsets.size(); c++) {
        if (face_offsets[c] < 0) continue;
        EXPECT_EQ(faces[start], 24);
        start = size_t(face_offsets[c]);
    }
}

TEST(PolyhedraTest, UnsupportedFeaturesSaySo) {
    const std::string dir = case_dir("teno");
    write_checkerboard_polymesh(dir, 4, 0.0);
    try {
        periodic_solver(dir, "TENO", "n_steps = 1\ncfl = 0.4\n");
        FAIL() << "TENO ran on polyhedra";
    } catch (const std::exception & e) {
        EXPECT_NE(std::string(e.what()).find("polyhedral cells"), std::string::npos) << e.what();
    }
}
