/**
 * @file gradient3d_test.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Tests for 3D gradients, MUSCL reconstruction and viscous stresses.
 * @version 0.1
 * @date 2026-10-02
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include <gtest/gtest.h>
#include <Kokkos_Core.hpp>

#include <cmath>
#include <string>
#include <vector>

#include "test_fixtures.h"
#include "comm.h"
#include "face_reconstruction.h"
#include "gradient.h"
#include "viscous_flux.h"

namespace {

// Linear field W = c + g . x, positive in the unit cube
constexpr rtype C[N_CONSERVATIVE] = {2.0_r, 0.3_r, -0.2_r, 0.1_r, 3.0_r};
constexpr rtype G[N_CONSERVATIVE][3] = {
    {0.5_r, -0.25_r, 0.3_r},
    {-1.0_r, 0.5_r, 0.2_r},
    {0.25_r, 1.5_r, -0.7_r},
    {0.4_r, -0.3_r, 1.1_r},
    {0.75_r, -0.5_r, 0.6_r},
};

rtype linear(uint8_t i, const rtype * x) {
    return C[i] + G[i][0] * x[0] + G[i][1] * x[1] + G[i][2] * x[2];
}

template <typename T>
rtype linear_at(uint8_t i, const T & coords, uint32_t k) {
    const rtype x[3] = {coords(k, 0), coords(k, 1), coords(k, 2)};
    return linear(i, x);
}

Kokkos::View<rtype *[N_CONSERVATIVE]> linear_cell_field(const Mesh & mesh) {
    Kokkos::View<rtype *[N_CONSERVATIVE]> W("W", mesh.n_cells);
    auto h_W = Kokkos::create_mirror_view(W);
    for (uint32_t c = 0; c < mesh.n_cells; c++) {
        FOR_I_CONSERVATIVE h_W(c, i) = linear_at(i, mesh.h_cell_coords, c);
    }
    Kokkos::deep_copy(W, h_W);
    return W;
}

BoundaryData linear_dirichlet_boundaries(const Mesh & mesh) {
    std::vector<int32_t> face_bc(mesh.n_faces, -1);
    for (uint32_t f = 0; f < mesh.n_faces; f++) face_bc[f] = mesh.h_cells_of_face(f, 1) < 0 ? 0 : -1;
    BoundaryCondition dir;
    dir.type = BoundaryType::DIRICHLET;
    BoundaryData bd = make_boundary_data(mesh, face_bc, {dir}, 1.4_r);
    auto h_index = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), bd.face_state_index);
    auto h_state = Kokkos::create_mirror_view(bd.face_state);
    for (uint32_t f = 0; f < mesh.n_faces; f++) {
        if (h_index(f) < 0) continue;
        FOR_I_CONSERVATIVE h_state(h_index(f), i) = linear_at(i, mesh.h_face_coords, f);
    }
    Kokkos::deep_copy(bd.face_state, h_state);
    return bd;
}

void expect_exact_gradient(const Mesh & mesh, Kokkos::View<rtype *[N_CONSERVATIVE][N_DIM]> grad,
                           bool interior_only) {
    auto h_grad = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), grad);
    for (uint32_t c = 0; c < mesh.n_cells; c++) {
        if (interior_only && is_boundary_cell(mesh, c)) continue;
        FOR_I_CONSERVATIVE {
            for (int d = 0; d < 3; d++) {
                ASSERT_NEAR(h_grad(c, i, d), G[i][d], roundoff(1e-10)) << "cell " << c << " var " << static_cast<int>(i) << " dir " << d;
            }
        }
    }
}

class MeshTypes3D : public ::testing::TestWithParam<std::string> {};
class ExtrapolationColumn3D : public ::testing::TestWithParam<std::string> {};

} // namespace

TEST_P(MeshTypes3D, LSQGradientExactForLinearFieldInInterior) {
    auto mesh = make_mesh_3d(GetParam(), 4, 3, 4);
    BoundaryData bd = make_uniform_boundaries(*mesh, BoundaryType::OUTLET_EXTRAPOLATION);
    auto W = linear_cell_field(*mesh);
    Kokkos::View<rtype *[N_CONSERVATIVE][N_DIM]> grad("grad", mesh->n_cells);
    LSQGradientFunctor functor = make_gradient(*mesh, bd, W, grad);
    Kokkos::parallel_for(mesh->n_cells, functor);
    expect_exact_gradient(*mesh, grad, true);
}

TEST_P(MeshTypes3D, LSQGradientsExactForLinearFieldWithDirichletBoundaries) {
    // A Dirichlet state is the value at the face, so boundary cells are exact too
    auto mesh = make_mesh_3d(GetParam(), 4, 3, 4);
    BoundaryData bd = linear_dirichlet_boundaries(*mesh);
    auto W = linear_cell_field(*mesh);
    Kokkos::View<rtype *[N_CONSERVATIVE][N_DIM]> grad("grad", mesh->n_cells);
    LSQGradientFunctor functor = make_gradient(*mesh, bd, W, grad);
    Kokkos::parallel_for(mesh->n_cells, functor);
    expect_exact_gradient(*mesh, grad, false);

    Kokkos::View<rtype *[N_CONSERVATIVE][N_DIM]> grad_v("grad_v", mesh->n_cells);
    functor.gradients = grad_v;
    Kokkos::parallel_for(mesh->n_cells, make_vertex_gradient(functor, *mesh));
    expect_exact_gradient(*mesh, grad_v, false);
}

TEST_P(MeshTypes3D, LimiterFramesOfBoxesAndTheirKuhnTetrahedraAndPrismsAreTheAxes) {
    // Limited runs on them are those that limit along the axes; the pyramids' apexes give no frame of edges
    auto mesh = make_mesh_3d(GetParam(), 4, 3, 4);
    auto muscl = std::make_unique<MUSCL>();
    muscl->set_mesh(mesh);
    muscl->set_boundaries(make_uniform_boundaries(*mesh, BoundaryType::OUTLET_EXTRAPOLATION));
    muscl->init(parse_toml("type = \"MUSCL\"\nlimiter = \"barth_jespersen\"\n"));
    const bool pyramids = GetParam() == "cartesian_pyramid" || GetParam() == "cartesian_mixed";
    EXPECT_EQ(muscl->setup_frames.extent(0), 0u);
    EXPECT_EQ(muscl->frames.extent(0) > 0, pyramids);
}

TEST_P(MeshTypes3D, UnlimitedMUSCLReproducesLinearFieldAtInteriorFaces) {
    auto mesh = make_mesh_3d(GetParam(), 4, 3, 4);
    BoundaryData bd = make_uniform_boundaries(*mesh, BoundaryType::OUTLET_EXTRAPOLATION);
    auto W = linear_cell_field(*mesh);
    auto muscl = std::make_unique<MUSCL>();
    muscl->set_mesh(mesh);
    muscl->set_boundaries(bd);
    muscl->init(parse_toml("type = \"MUSCL\"\nlimiter = \"none\"\n"));
    Kokkos::View<rtype **[2][N_CONSERVATIVE]> face_W("face_W", mesh->n_faces, 1);
    muscl->calc_face_values(W, face_W);
    auto h_face_W = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), face_W);
    // Stencils that reach across the extrapolation boundary, also through a node,
    // continue the field unchanged along the normal
    std::vector<bool> on_boundary(mesh->n_nodes, false);
    for (uint32_t f = 0; f < mesh->n_faces; f++) {
        if (mesh->h_cells_of_face(f, 1) >= 0) continue;
        for (uint32_t j = 0; j < mesh->h_n_nodes_of_face(f); j++) on_boundary[mesh->h_node_of_face(f, j)] = true;
    }
    auto touches_boundary = [&](uint32_t c) {
        for (uint32_t k = 0; k < mesh->h_n_nodes_of_cell(c); k++) {
            if (on_boundary[mesh->h_node_of_cell(c, k)]) return true;
        }
        return false;
    };
    for (uint32_t f = 0; f < mesh->n_faces; f++) {
        for (uint8_t side = 0; side < 2; side++) {
            const int32_t c = mesh->h_cells_of_face(f, side);
            if (c < 0 || touches_boundary(static_cast<uint32_t>(c))) continue;
            FOR_I_CONSERVATIVE {
                ASSERT_NEAR(h_face_W(f, 0, side, i), linear_at(i, mesh->h_face_coords, f), roundoff(1e-10))
                    << "face " << f << " side " << static_cast<int>(side);
            }
        }
    }
}

TEST(MUSCL3D, FusedAndBlockPathsGiveTheSeparateKernelsFaceValuesAndLimitersBitwise) {
    // A blast in a box with walls, and in one periodic in x and y: every cell has a row and takes the block
    // path, the walls' cells with their boundary faces
    for (const bool periodic : {false, true}) {
        Input input = parse_toml(std::string("[mesh]\ntype = \"cartesian\"\nNx = 10\nNy = 10\nNz = 10\n") +
                                 (periodic ? "[[periodic]]\nzones = [\"left\", \"right\"]\n[[periodic]]\nzones = [\"bottom\", \"top\"]\n" : ""));
        auto mesh = std::make_shared<Mesh>();
        mesh->init(input);
        mesh->copy_host_to_device();
        BoundaryData bd = make_uniform_boundaries(*mesh, BoundaryType::SYMMETRY);
        Kokkos::View<rtype *[N_CONSERVATIVE]> W("W", mesh->n_cells);
        auto h_W = Kokkos::create_mirror_view(W);
        for (uint32_t c = 0; c < mesh->n_cells; c++) {
            double r2 = 0.0;
            for (int d = 0; d < 3; d++) r2 += std::pow(double(mesh->h_cell_coords(c, d)) - 0.45, 2);
            const bool inside = r2 < 0.06;
            h_W(c, 0) = inside ? 1.0_r : 0.125_r;
            for (int d = 0; d < 3; d++) h_W(c, 1 + d) = static_cast<rtype>(0.1 * std::sin(3.0 * double(mesh->h_cell_coords(c, d))));
            h_W(c, 4) = inside ? 1.0_r : 0.1_r;
        }
        Kokkos::deep_copy(W, h_W);
        auto results = [&](const bool block_path, const bool fused) {
            auto muscl = std::make_unique<MUSCL>();
            muscl->set_mesh(mesh);
            muscl->set_boundaries(bd);
            muscl->block_path = block_path;
            muscl->init(parse_toml("type = \"MUSCL\"\n"));
            EXPECT_EQ(muscl->n_table_cells, uint64_t(mesh->n_cells)) << "periodic " << periodic;
            EXPECT_EQ(muscl->n_block_cells, block_path ? uint64_t(mesh->n_cells) : 0u) << "periodic " << periodic;
            Kokkos::View<rtype **[2][N_CONSERVATIVE]> face_W("face_W", mesh->n_faces, 1);
            if (fused) {
                muscl->calc_cell_face_values(Kokkos::DefaultExecutionSpace(), W, face_W, IndexSet{{}, 0, mesh->n_cells});
            } else {
                muscl->calc_face_values(W, face_W);
            }
            auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), face_W);
            auto phi = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), muscl->limiters);
            std::vector<rtype> out(h.data(), h.data() + h.span());
            out.insert(out.end(), phi.data(), phi.data() + phi.span());
            return out;
        };
        const auto separate = results(false, false);
        for (const bool block_path : {false, true}) {
            for (const bool fused : {false, true}) {
                EXPECT_TRUE(results(block_path, fused) == separate)
                    << "periodic " << periodic << ", block path " << block_path << ", fused " << fused;
            }
        }
    }
}

TEST(MUSCL3D, NoRowsWhenFewerThanEightCellsShareEachRow) {
    // Stretched along every axis, every cell's geometry is its own
    Input input = parse_toml("[mesh]\ntype = \"cartesian\"\nNx = 8\nNy = 8\nNz = 8\nstretching = [1.8, 1.8, 1.8]\n");
    auto mesh = std::make_shared<Mesh>();
    mesh->init(input);
    mesh->copy_host_to_device();
    std::vector<int32_t> face_bc(mesh->n_faces, -1);
    for (uint32_t f = 0; f < mesh->n_faces; f++) {
        if (mesh->h_cells_of_face(f, 1) < 0) face_bc[f] = 0;
    }
    BoundaryCondition extrapolation;
    extrapolation.type = BoundaryType::OUTLET_EXTRAPOLATION;
    auto muscl = std::make_unique<MUSCL>();
    muscl->set_mesh(mesh);
    muscl->set_boundaries(make_boundary_data(*mesh, face_bc, {extrapolation}, 1.4_r));
    muscl->init(parse_toml("type = \"MUSCL\"\n"));
    EXPECT_EQ(muscl->n_candidates_global, comm::allreduce(uint64_t(mesh->n_cells), comm::Op::SUM));
    EXPECT_GT(muscl->n_rows_global * MUSCL::MIN_CELLS_PER_ROW, muscl->n_candidates_global);
    EXPECT_EQ(muscl->n_table_cells, 0u);
    EXPECT_EQ(muscl->tables.row.extent(0), 0u);
}

TEST(MUSCL3D, TableGradientsMatchTheLeastSquaresSolveOnAStretchedBoxWithBoundaryCells) {
    // Image cells across extrapolation faces, ghosts at Dirichlet faces and mirrored ghosts at symmetry faces;
    // shared rows are each cell's own up to the sharing grid
    Input input = parse_toml("[mesh]\ntype = \"cartesian\"\nNx = 12\nNy = 12\nNz = 12\nstretching = [0, 0, 1.8]\n");
    auto mesh = std::make_shared<Mesh>();
    mesh->init(input);
    mesh->copy_host_to_device();
    std::vector<int32_t> face_bc(mesh->n_faces, -1);
    for (uint32_t f = 0; f < mesh->n_faces; f++) {
        if (mesh->h_cells_of_face(f, 1) >= 0) continue;
        int axis = 0;
        for (int d = 1; d < 3; d++) {
            if (std::abs(mesh->h_face_normals(f, d)) > std::abs(mesh->h_face_normals(f, axis))) axis = d;
        }
        face_bc[f] = axis;
    }
    BoundaryCondition extrapolation, dirichlet, symmetry;
    extrapolation.type = BoundaryType::OUTLET_EXTRAPOLATION;
    dirichlet.type = BoundaryType::DIRICHLET;
    symmetry.type = BoundaryType::SYMMETRY;
    BoundaryData bd = make_boundary_data(*mesh, face_bc, {extrapolation, dirichlet, symmetry}, 1.4_r);
    auto field = [](const uint8_t i, const double x, const double y, const double z) {
        return 1.0 + 0.1 * i + 0.3 * std::sin(2.0 * x + i) * std::cos(3.0 * y) + 0.2 * z * z;
    };
    auto h_index = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), bd.face_state_index);
    auto h_state = Kokkos::create_mirror_view(bd.face_state);
    for (uint32_t f = 0; f < mesh->n_faces; f++) {
        if (h_index(f) < 0) continue;
        FOR_I_CONSERVATIVE h_state(h_index(f), i) = static_cast<rtype>(field(
            i, double(mesh->h_face_coords(f, 0)), double(mesh->h_face_coords(f, 1)), double(mesh->h_face_coords(f, 2))));
    }
    Kokkos::deep_copy(bd.face_state, h_state);
    Kokkos::View<rtype *[N_CONSERVATIVE]> W("W", mesh->n_cells);
    auto h_W = Kokkos::create_mirror_view(W);
    for (uint32_t c = 0; c < mesh->n_cells; c++) {
        FOR_I_CONSERVATIVE h_W(c, i) = static_cast<rtype>(field(
            i, double(mesh->h_cell_coords(c, 0)), double(mesh->h_cell_coords(c, 1)), double(mesh->h_cell_coords(c, 2))));
    }
    Kokkos::deep_copy(W, h_W);

    auto muscl = std::make_unique<MUSCL>();
    muscl->set_mesh(mesh);
    muscl->set_boundaries(bd);
    muscl->init(parse_toml("type = \"MUSCL\"\nlimiter = \"none\"\n"));
    ASSERT_EQ(muscl->n_table_cells, uint64_t(mesh->n_cells));
    ASSERT_LT(muscl->n_rows_global * MUSCL::MIN_CELLS_PER_ROW, muscl->n_candidates_global);
    Kokkos::View<rtype **[2][N_CONSERVATIVE]> face_W("face_W", mesh->n_faces, 1);
    muscl->calc_face_values(W, face_W);
    const auto table = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), muscl->gradients);

    LSQGradientFunctor solve = make_gradient(*mesh, bd, W, Kokkos::View<rtype *[N_CONSERVATIVE][N_DIM]>("grad", mesh->n_cells));
    Kokkos::parallel_for(mesh->n_cells, solve);
    const auto direct = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), solve.gradients);
    // Rows share on a grid of about 1e-9 of their magnitude in double, 4e-6 in single precision
    const double tol = sizeof(rtype) == sizeof(double) ? 1e-7 : 2e-4;
    for (uint32_t c = 0; c < mesh->n_cells; c++) {
        FOR_I_CONSERVATIVE {
            for (int d = 0; d < 3; d++) {
                ASSERT_NEAR(table(c, i, d), direct(c, i, d), tol * (1.0 + std::abs(double(direct(c, i, d)))))
                    << "cell " << c << " var " << static_cast<int>(i) << " dir " << d;
            }
        }
    }
}

TEST_P(ExtrapolationColumn3D, GradientsMatchThoseOfAPeriodicColumn) {
    // A field of z alone, in a column of 3 x 3 cells whose sides are either
    // extrapolation boundaries or periodic: the image neighbors continue every
    // stencil across the boundary as across the periodic seam, so the
    // gradients agree (one-sided stencils are off by O(h) on tetrahedra)
    auto column = [&](bool periodic) {
        Input input = parse_toml("[mesh]\ntype = \"" + GetParam() + "\"\nNx = 3\nNy = 3\nNz = 4\nLx = 0.75\nLy = 0.75\n" +
                                 (periodic ? "[[periodic]]\nzones = [\"left\", \"right\"]\n[[periodic]]\nzones = [\"bottom\", \"top\"]\n" : ""));
        auto mesh = std::make_shared<Mesh>();
        mesh->init(input);
        mesh->copy_host_to_device();
        return mesh;
    };
    auto field = [](uint8_t i, rtype z) { return C[i] + G[i][2] * z + 0.5_r * z * z - 0.75_r * z * z * z; };
    auto gradients = [&](const Mesh & mesh) {
        std::vector<int32_t> face_bc(mesh.n_faces, -1);
        for (uint32_t f = 0; f < mesh.n_faces; f++) {
            if (mesh.h_cells_of_face(f, 1) >= 0) continue;
            face_bc[f] = std::abs(mesh.h_face_normals(f, 2)) > 0.5_r * mesh.h_face_area(f) ? 1 : 0;
        }
        BoundaryCondition extrapolation, dirichlet;
        extrapolation.type = BoundaryType::OUTLET_EXTRAPOLATION;
        dirichlet.type = BoundaryType::DIRICHLET;
        BoundaryData bd = make_boundary_data(mesh, face_bc, {extrapolation, dirichlet}, 1.4_r);
        auto h_index = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), bd.face_state_index);
        auto h_state = Kokkos::create_mirror_view(bd.face_state);
        for (uint32_t f = 0; f < mesh.n_faces; f++) {
            if (h_index(f) >= 0) FOR_I_CONSERVATIVE h_state(h_index(f), i) = field(i, mesh.h_face_coords(f, 2));
        }
        Kokkos::deep_copy(bd.face_state, h_state);
        Kokkos::View<rtype *[N_CONSERVATIVE]> W("W", mesh.n_cells);
        auto h_W = Kokkos::create_mirror_view(W);
        for (uint32_t c = 0; c < mesh.n_cells; c++) FOR_I_CONSERVATIVE h_W(c, i) = field(i, mesh.h_cell_coords(c, 2));
        Kokkos::deep_copy(W, h_W);
        std::vector<Kokkos::View<rtype *[N_CONSERVATIVE][N_DIM]>::host_mirror_type> out;
        LSQGradientFunctor faces = make_gradient(mesh, bd, W, Kokkos::View<rtype *[N_CONSERVATIVE][N_DIM]>("grad", mesh.n_cells));
        Kokkos::parallel_for(mesh.n_cells, faces);
        out.push_back(Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), faces.gradients));
        for (const bool quadratic : {true, false}) {
            faces.gradients = Kokkos::View<rtype *[N_CONSERVATIVE][N_DIM]>("grad", mesh.n_cells);
            Kokkos::parallel_for(mesh.n_cells, make_vertex_gradient(faces, mesh, quadratic));
            out.push_back(Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), faces.gradients));
        }
        return out;
    };
    auto open = column(false), closed = column(true);
    ASSERT_EQ(open->n_cells, closed->n_cells);
    const auto g_open = gradients(*open), g_closed = gradients(*closed);
    const char * names[3] = {"face", "vertex quadratic", "vertex linear"};
    for (size_t k = 0; k < g_open.size(); k++) {
        for (uint32_t c = 0; c < open->n_cells; c++) {
            for (int d = 0; d < 3; d++) ASSERT_EQ(open->h_cell_coords(c, d), closed->h_cell_coords(c, d));
            FOR_I_CONSERVATIVE {
                for (int d = 0; d < 3; d++) {
                    ASSERT_NEAR(g_open[k](c, i, d), g_closed[k](c, i, d), roundoff(1e-11))
                        << names[k] << " gradient, cell " << c << " var " << static_cast<int>(i) << " dir " << d;
                }
            }
        }
    }
}

TEST_P(MeshTypes3D, VertexFitFromCellFitsGivesTheStoredWeightsGradientsBitwise) {
    // Periodic along x (shifted neighbors), images across the extrapolation sides along y, ghosts of
    // Dirichlet states on the z faces
    Input input = parse_toml("[mesh]\ntype = \"" + GetParam() + "\"\nNx = 4\nNy = 3\nNz = 5\nLx = 0.8\nLy = 0.6\n" +
                             periodic_sides("x"));
    auto mesh = std::make_shared<Mesh>();
    mesh->init(input);
    mesh->copy_host_to_device();
    auto field = [](const uint8_t i, const rtype * x) {
        return C[i] + std::sin(3.0_r * x[0] + i) * std::cos(2.0_r * x[1]) + x[2] * x[2] * (1.0_r - 0.5_r * x[2]);
    };
    std::vector<int32_t> face_bc(mesh->n_faces, -1);
    for (uint32_t f = 0; f < mesh->n_faces; f++) {
        if (mesh->h_cells_of_face(f, 1) >= 0) continue;
        face_bc[f] = std::abs(mesh->h_face_normals(f, 2)) > 0.5_r * mesh->h_face_area(f) ? 1 : 0;
    }
    BoundaryCondition extrapolation, dirichlet;
    extrapolation.type = BoundaryType::OUTLET_EXTRAPOLATION;
    dirichlet.type = BoundaryType::DIRICHLET;
    BoundaryData bd = make_boundary_data(*mesh, face_bc, {extrapolation, dirichlet}, 1.4_r);
    auto h_index = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), bd.face_state_index);
    auto h_state = Kokkos::create_mirror_view(bd.face_state);
    for (uint32_t f = 0; f < mesh->n_faces; f++) {
        const rtype x[3] = {mesh->h_face_coords(f, 0), mesh->h_face_coords(f, 1), mesh->h_face_coords(f, 2)};
        if (h_index(f) >= 0) FOR_I_CONSERVATIVE h_state(h_index(f), i) = field(i, x);
    }
    Kokkos::deep_copy(bd.face_state, h_state);
    Kokkos::View<rtype *[N_CONSERVATIVE]> W("W", mesh->n_cells);
    auto h_W = Kokkos::create_mirror_view(W);
    for (uint32_t c = 0; c < mesh->n_cells; c++) {
        const rtype x[3] = {mesh->h_cell_coords(c, 0), mesh->h_cell_coords(c, 1), mesh->h_cell_coords(c, 2)};
        FOR_I_CONSERVATIVE h_W(c, i) = field(i, x);
    }
    Kokkos::deep_copy(W, h_W);
    expect_cell_fits_reproduce_stored_weights(*mesh, bd, W);
}

TEST(Gradient3D, VertexFitKeepsCellFitsOnAPeriodicHexahedralBox) {
    // 26 vertex neighbors per cell: 78 weights against a fit of 28 doubles
    Input input = parse_toml("[mesh]\ntype = \"cartesian\"\nNx = 4\nNy = 4\nNz = 4\nLx = 1.0\nLy = 1.0\nLz = 1.0\n" +
                             periodic_sides("xyz"));
    auto mesh = std::make_shared<Mesh>();
    mesh->init(input);
    mesh->copy_host_to_device();
    BoundaryData bd = make_uniform_boundaries(*mesh, BoundaryType::OUTLET_EXTRAPOLATION);
    const LSQVertexGradientFunctor g = make_vertex_gradient(make_gradient(*mesh, bd, {}, {}), *mesh);
    EXPECT_EQ(g.weights.cells.span(), 0u);
    EXPECT_EQ(g.weights.fits.extent(0), mesh->n_cells);
}

INSTANTIATE_TEST_SUITE_P(Gradient3D, MeshTypes3D,
                         ::testing::Values("cartesian", "cartesian_tet", "cartesian_prism",
                                           "cartesian_pyramid", "cartesian_mixed"));

TEST(ViscousTraction3DTest, RigidRotationAndIsotropicExpansionAreStressFree) {
    // Stokes' hypothesis: no deviatoric stress for isotropic dilation in 3D
    const rtype mu = 0.7_r;
    const rtype n[3] = {2.0_r / 7.0_r, 3.0_r / 7.0_r, 6.0_r / 7.0_r};
    const rtype rotation[3][3] = {{0.0_r, -0.3_r, 0.5_r}, {0.3_r, 0.0_r, -0.2_r}, {-0.5_r, 0.2_r, 0.0_r}};
    const rtype dilation[3][3] = {{0.4_r, 0.0_r, 0.0_r}, {0.0_r, 0.4_r, 0.0_r}, {0.0_r, 0.0_r, 0.4_r}};
    rtype tau_n[3];
    viscous_traction(mu, rotation, n, tau_n);
    for (int d = 0; d < 3; d++) EXPECT_NEAR(tau_n[d], 0.0, 1e-15);
    viscous_traction(mu, dilation, n, tau_n);
    for (int d = 0; d < 3; d++) EXPECT_NEAR(tau_n[d], 0.0, roundoff(1e-15));
}

TEST(ViscousTraction3DTest, SimpleShearGivesTangentialTraction) {
    // u_x = s z: the traction on a z-plane is mu s along x, on an x-plane mu s along z
    const rtype mu = 0.7_r, s = 1.3_r;
    const rtype g[3][3] = {{0.0, 0.0, s}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
    const rtype nz[3] = {0.0, 0.0, 1.0}, nx[3] = {1.0, 0.0, 0.0};
    rtype tau_n[3];
    viscous_traction(mu, g, nz, tau_n);
    EXPECT_NEAR(tau_n[0], mu * s, 1e-15);
    EXPECT_NEAR(tau_n[1], 0.0, 1e-15);
    EXPECT_NEAR(tau_n[2], 0.0, 1e-15);
    viscous_traction(mu, g, nx, tau_n);
    EXPECT_NEAR(tau_n[0], 0.0, 1e-15);
    EXPECT_NEAR(tau_n[2], mu * s, 1e-15);
}

// Meshes that repeat along x and y (the mixed mesh changes cell type along x)
INSTANTIATE_TEST_SUITE_P(Gradient3D, ExtrapolationColumn3D,
                         ::testing::Values("cartesian", "cartesian_tet", "cartesian_prism", "cartesian_pyramid"));
