/**
 * @file solid_conduction_test.cpp
 * @brief Tests of the zone split and of heat conduction in solids.
 * @version 0.1
 * @date 2026-12-06
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <memory>
#include <numbers>
#include <string>
#include <vector>

#include "comm.h"
#include "distributed_mesh.h"
#include "gmsh_fixtures.h"
#include "mesh.h"
#include "mesh_block.h"
#include "partition.h"
#include "solid_conduction.h"
#include "test_utils.h"
#include "zone_split.h"

namespace {

SolidMaterial material(const std::string & name, double density, double specific_heat, double conductivity) {
    return {.name = name, .density = density, .specific_heat = specific_heat, .conductivity = conductivity};
}

/** @brief The faces of each boundary zone of a mesh. */
std::map<std::string, uint32_t> zone_faces(const Mesh & mesh) {
    std::map<std::string, uint32_t> out;
    for (const FaceZone & zone : mesh.h_face_zones()) {
        if (zone.get_type() == FaceZoneType::BOUNDARY && zone.n_faces() > 0) out[zone.get_name()] = zone.n_faces();
    }
    return out;
}

/** @brief Cell zone flags marking the named zones of a block solid. */
std::vector<uint8_t> solid_zones(const MeshBlock & block, const std::vector<std::string> & names) {
    std::vector<uint8_t> out(block.cell_zone_names.size(), 0);
    for (size_t z = 0; z < out.size(); z++) {
        for (const std::string & n : names) out[z] = out[z] || block.cell_zone_names[z] == n;
    }
    return out;
}

/** @brief The whole mesh of a block side, on the device. */
std::shared_ptr<Mesh> whole_mesh(MeshBlock block) {
    auto mesh = std::make_shared<Mesh>();
    mesh->init_from_block(std::move(block));
    mesh->copy_host_to_device();
    return mesh;
}

/** @brief The material of each cell: index of its cell zone in names. */
std::vector<uint32_t> materials_by_zone(const Mesh & mesh, const std::vector<std::string> & names) {
    std::vector<uint32_t> out(mesh.n_cells, 0);
    for (uint32_t c = 0; c < mesh.n_cells; c++) {
        const std::string & zone = mesh.cell_zone_names[mesh.h_cell_zone[c]];
        for (uint32_t k = 0; k < names.size(); k++) {
            if (names[k] == zone) out[c] = k;
        }
    }
    return out;
}

/** @brief A field f(x) at the cell centroids. */
template <typename F>
Kokkos::View<rtype *> cell_field(const Mesh & mesh, F f) {
    Kokkos::View<rtype *> T("T", mesh.n_cells);
    auto h = Kokkos::create_mirror_view(T);
    for (uint32_t c = 0; c < mesh.n_cells; c++) h(c) = static_cast<rtype>(f(double(mesh.h_cell_coords(c, 0)), double(mesh.h_cell_coords(c, 1))));
    Kokkos::deep_copy(T, h);
    return T;
}

/** @brief Largest |T - f| and volume-weighted L2 error over the owned cells. */
template <typename F>
std::pair<double, double> errors(const SolidConduction & solid, F f) {
    const Mesh & mesh = solid.get_mesh();
    auto T = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), solid.temperature);
    double max = 0.0, l2 = 0.0, volume = 0.0;
    for (uint32_t c = 0; c < mesh.n_owned(); c++) {
        const double e = double(T(c)) - f(double(mesh.h_cell_coords(c, 0)), double(mesh.h_cell_coords(c, 1)));
        max = std::max(max, std::abs(e));
        l2 += e * e * double(mesh.h_cell_volume(c));
        volume += double(mesh.h_cell_volume(c));
    }
    return {max, std::sqrt(l2 / volume)};
}

/**
 * @brief Gmsh 2.2 file of the unit square, cell zones "left_half" (x < 1/2)
 *        and "right_half", columns alternating quads and triangle pairs. With
 *        jitter, interior nodes move by up to jitter / n, except that nodes on
 *        x = 1/2 move only along it, so the zones meet on a straight line.
 */
std::string two_zone_square(const uint32_t n, const double jitter) {
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> shift(-jitter, jitter);
    std::ostringstream s;
    s << "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$PhysicalNames\n6\n"
      << "1 1 \"bottom\"\n1 2 \"right\"\n1 3 \"top\"\n1 4 \"left\"\n2 5 \"left_half\"\n2 6 \"right_half\"\n"
      << "$EndPhysicalNames\n";
    auto id = [&](uint32_t i, uint32_t j) { return j * (n + 1) + i + 1; };
    s << "$Nodes\n" << (n + 1) * (n + 1) << "\n";
    s.precision(17);
    for (uint32_t j = 0; j <= n; j++) {
        for (uint32_t i = 0; i <= n; i++) {
            const double sx = shift(rng), sy = shift(rng);
            const bool free_x = i > 0 && i < n && 2 * i != n, free_y = j > 0 && j < n && i > 0 && i < n;
            s << id(i, j) << " " << (i + (free_x ? sx : 0.0)) / n << " " << (j + (free_y ? sy : 0.0)) / n << " 0\n";
        }
    }
    std::vector<std::string> elements;
    for (uint32_t i = 0; i < n; i++) {
        elements.push_back("1 2 1 1 " + std::to_string(id(i, 0)) + " " + std::to_string(id(i + 1, 0)));
        elements.push_back("1 2 3 3 " + std::to_string(id(i + 1, n)) + " " + std::to_string(id(i, n)));
        elements.push_back("1 2 4 4 " + std::to_string(id(0, i + 1)) + " " + std::to_string(id(0, i)));
        elements.push_back("1 2 2 2 " + std::to_string(id(n, i)) + " " + std::to_string(id(n, i + 1)));
    }
    for (uint32_t j = 0; j < n; j++) {
        for (uint32_t i = 0; i < n; i++) {
            const auto a = std::to_string(id(i, j)), b = std::to_string(id(i + 1, j));
            const auto c = std::to_string(id(i + 1, j + 1)), d = std::to_string(id(i, j + 1));
            const std::string tags = 2 * i < n ? "2 5 1 " : "2 6 1 ";
            if (i % 2 == 0) {
                elements.push_back("3 " + tags + a + " " + b + " " + c + " " + d);
            } else {
                elements.push_back("2 " + tags + a + " " + b + " " + c);
                elements.push_back("2 " + tags + a + " " + c + " " + d);
            }
        }
    }
    s << "$EndNodes\n$Elements\n" << elements.size() << "\n";
    for (size_t k = 0; k < elements.size(); k++) s << k + 1 << " " << elements[k] << "\n";
    s << "$EndElements\n";
    return s.str();
}

/** @brief The solid of the whole two-zone square (both zones solid), on this rank alone. */
std::shared_ptr<Mesh> solid_square(const std::string & name, const uint32_t n, const double jitter) {
    const std::string path = write_temp_shared(name, two_zone_square(n, jitter));
    comm::SelfScope self;
    const MeshBlock block = read_file_block(path);
    return whole_mesh(split_block(block, solid_zones(block, {"left_half", "right_half"}), true).solid);
}

} // namespace

TEST(SolidConductionTest, SplitKeepsEveryCellAndFaceOnOneSideAndPairsTheInterface) {
    const std::string path = write_temp_shared("mallard_solid_split.msh", two_zone_square(8, 0.2));
    comm::SelfScope self;
    const MeshBlock block = read_file_block(path);
    const SplitBlocks split = split_block(block, solid_zones(block, {"right_half"}), true);
    const auto whole = whole_mesh(block);
    const auto fluid = whole_mesh(split.fluid);
    const auto solid = whole_mesh(split.solid);
    EXPECT_EQ(fluid->n_cells + solid->n_cells, whole->n_cells);
    EXPECT_GT(solid->n_cells, 0u);
    for (uint32_t c = 0; c < solid->n_cells; c++) EXPECT_EQ(solid->cell_zone_names[solid->h_cell_zone[c]], "right_half");
    for (uint32_t c = 0; c < fluid->n_cells; c++) EXPECT_EQ(fluid->cell_zone_names[fluid->h_cell_zone[c]], "left_half");
    const auto zf = zone_faces(*fluid), zs = zone_faces(*solid), zw = zone_faces(*whole);
    // Left on the fluid, right on the solid, top and bottom shared; the interface is the column x = 1/2
    EXPECT_EQ(zf.count("right"), 0u);
    EXPECT_EQ(zs.count("left"), 0u);
    for (const auto & [name, n] : zw) EXPECT_EQ((zf.count(name) ? zf.at(name) : 0u) + (zs.count(name) ? zs.at(name) : 0u), n) << name;
    ASSERT_EQ(zf.count(SOLID_INTERFACE_ZONE), 1u);
    EXPECT_EQ(zf.at(SOLID_INTERFACE_ZONE), 8u);
    EXPECT_EQ(zs.at(SOLID_INTERFACE_ZONE), 8u);
    EXPECT_EQ(fluid->h_node_coords.extent(0) + solid->h_node_coords.extent(0), whole->h_node_coords.extent(0) + 9u);
}

TEST(SolidConductionTest, SplitDistributedBlocksBuildTheSameMeshes) {
    const std::string path = write_temp_shared("mallard_solid_split_dist.msh", two_zone_square(10, 0.2));
    std::map<std::string, uint32_t> serial;
    uint64_t serial_cells = 0;
    {
        comm::SelfScope self;
        const MeshBlock block = read_file_block(path);
        const auto solid = whole_mesh(split_block(block, solid_zones(block, {"right_half"}), true).solid);
        serial = zone_faces(*solid);
        serial_cells = solid->n_cells;
    }
    const MeshBlock block = read_file_block(path);
    DistributedMesh setup(split_block(block, solid_zones(block, {"right_half"}), false).solid);
    setup.distribute(partition_hilbert(setup, comm::size()));
    Distribution dist;
    auto mesh = std::move(setup).build_local_mesh(1, dist);
    EXPECT_EQ(comm::allreduce(uint64_t(mesh->n_owned()), comm::Op::SUM), serial_cells);
    for (const auto & [name, n] : serial) {
        const FaceZone * zone = mesh->get_face_zone(name);
        uint64_t owned = 0;
        for (uint32_t k = 0; zone && k < zone->n_faces(); k++) {
            owned += uint32_t(mesh->h_cells_of_face(zone->h_faces(k), 0)) < mesh->n_owned();
        }
        EXPECT_EQ(comm::allreduce(owned, comm::Op::SUM), uint64_t(n)) << name;
    }
}

TEST(SolidConductionTest, SplitRejectsAZoneNamedLikeTheInterface) {
    const std::string path = write_temp_shared("mallard_solid_reserved.msh", two_zone_square(4, 0.0));
    comm::SelfScope self;
    MeshBlock block = read_file_block(path);
    block.zone_names[0] = SOLID_INTERFACE_ZONE;
    EXPECT_THROW(split_block(block, solid_zones(block, {"right_half"}), true), std::runtime_error);
}

TEST(SolidConductionTest, LinearFieldIsExactOnASkewedMixedMesh) {
    SKIP_IN_SINGLE_PRECISION("the pure Neumann problem's level drifts by more than the exactness checked");
    // The deferred non-orthogonal parts make the steady solution exact for a linear field
    const auto mesh = solid_square("mallard_solid_linear.msh", 8, 0.25);
    const auto exact = [](double x, double y) { return 300.0 + 40.0 * x - 25.0 * y; };
    // Fluxes on every wall: a pure Neumann problem whose level the start sets, a linear field staying exact
    const std::vector<SolidBoundary> walls = {
        {.zone = "left", .type = SolidBoundaryType::HEAT_FLUX, .heat_flux = -40.0},
        {.zone = "right", .type = SolidBoundaryType::HEAT_FLUX, .heat_flux = 40.0},
        {.zone = "top", .type = SolidBoundaryType::HEAT_FLUX, .heat_flux = -25.0},
        {.zone = "bottom", .type = SolidBoundaryType::HEAT_FLUX, .heat_flux = 25.0}};
    SolidSettings settings{.time_order = 1, .tolerance = 1e-14};
    SolidConduction solid(mesh, Distribution{}, false, {material("m", 1.0, 1.0, 1.0), material("m2", 1.0, 1.0, 1.0)},
                          materials_by_zone(*mesh, {"left_half", "right_half"}), walls, settings);
    solid.set_temperature(cell_field(*mesh, exact));
    for (int i = 0; i < 30; i++) solid.step(rtype(10.0));
    EXPECT_LT(errors(solid, exact).first, 1e-9);
}

TEST(SolidConductionTest, TwoMaterialWallWithFluxAndConvectionIsPiecewiseLinear) {
    const auto mesh = solid_square("mallard_solid_wall.msh", 8, 0.0);
    const double q0 = 1000.0, h = 50.0, T_inf = 300.0, k1 = 2.0, k2 = 15.0;
    const double T_wall = T_inf + q0 / h, T_i = T_wall + q0 * 0.5 / k2;
    const auto exact = [&](double x, double) { return x < 0.5 ? T_i + q0 * (0.5 - x) / k1 : T_wall + q0 * (1.0 - x) / k2; };
    const std::vector<SolidBoundary> walls = {
        {.zone = "left", .type = SolidBoundaryType::HEAT_FLUX, .heat_flux = q0},
        {.zone = "right", .type = SolidBoundaryType::CONVECTIVE, .heat_transfer_coefficient = h, .ambient_temperature = T_inf},
        {.zone = "top", .type = SolidBoundaryType::ADIABATIC},
        {.zone = "bottom", .type = SolidBoundaryType::ADIABATIC}};
    SolidConduction solid(mesh, Distribution{}, false, {material("a", 1000.0, 500.0, k1), material("b", 8000.0, 400.0, k2)},
                          materials_by_zone(*mesh, {"left_half", "right_half"}), walls,
                          SolidSettings{.time_order = 2, .tolerance = 1e-14});
    solid.set_temperature(cell_field(*mesh, [](double, double) { return 300.0; }));
    for (int i = 0; i < 60; i++) solid.step(rtype(1e6));
    EXPECT_LT(errors(solid, exact).first, std::max(1e-7, 100.0 * double(std::numeric_limits<rtype>::epsilon())) * T_wall);
    EXPECT_TRUE(solid.stats().converged);
}

TEST(SolidConductionTest, DecayingModeConvergesAtSecondOrderInSpaceAndTime) {
    // T = sin(pi x) sin(pi y) exp(-2 pi^2 alpha t), T = 0 on the walls, dt proportional to h
    const double pi = std::numbers::pi, t_end = 0.02;
    const auto exact = [&](double x, double y, double t) { return std::sin(pi * x) * std::sin(pi * y) * std::exp(-2.0 * pi * pi * t); };
    for (const uint8_t order : {uint8_t(1), uint8_t(2)}) {
        std::vector<double> l2;
        for (const uint32_t n : {8u, 16u, 32u}) {
            const auto mesh = solid_square("mallard_solid_mode" + std::to_string(n) + ".msh", n, 0.2);
            std::vector<SolidBoundary> walls;
            for (const char * zone : {"left", "right", "top", "bottom"}) {
                walls.push_back({.zone = zone, .type = SolidBoundaryType::FIXED_TEMPERATURE, .temperature = 0.0});
            }
            SolidConduction solid(mesh, Distribution{}, false, {material("m", 1.0, 1.0, 1.0), material("m", 1.0, 1.0, 1.0)},
                                  materials_by_zone(*mesh, {"left_half", "right_half"}), walls,
                                  SolidSettings{.time_order = order, .tolerance = 1e-13});
            solid.set_temperature(cell_field(*mesh, [&](double x, double y) { return exact(x, y, 0.0); }));
            const uint32_t steps = n / 2;
            for (uint32_t s = 0; s < steps; s++) solid.step(rtype(t_end / steps));
            l2.push_back(errors(solid, [&](double x, double y) { return exact(x, y, t_end); }).second);
        }
        const double p = std::log2(l2[1] / l2[2]);
        SCOPED_TRACE("BDF" + std::to_string(order));
        if (order == 2) {
            EXPECT_GT(p, 1.8);
        } else {
            EXPECT_LT(p, 1.5);
        }
    }
}

TEST(SolidConductionTest, SourcesHeatAnInsulatedSolidAtTheExactRate) {
    // q / (rho c scale) = 50 K/s in both materials: T stays uniform and rises linearly, which BDF2 holds exactly
    const auto mesh = solid_square("mallard_solid_source.msh", 8, 0.2);
    std::vector<SolidBoundary> walls;
    for (const char * zone : {"left", "right", "top", "bottom"}) walls.push_back({.zone = zone, .type = SolidBoundaryType::ADIABATIC});
    std::vector<SolidMaterial> materials = {material("a", 2.0, 3.0, 1.0), material("b", 1.0, 3.0, 5.0)};
    materials[0].heat_source = 600.0;
    materials[1].heat_source = 300.0;
    SolidConduction solid(mesh, Distribution{}, false, materials, materials_by_zone(*mesh, {"left_half", "right_half"}),
                          walls, SolidSettings{.tolerance = 1e-14, .heat_capacity_scale = 2.0});
    solid.set_temperature(cell_field(*mesh, [](double, double) { return 300.0; }));
    for (int i = 0; i < 5; i++) solid.step(rtype(0.1));
    const double tolerance = std::max(1e-9, 100.0 * double(std::numeric_limits<rtype>::epsilon())) * 325.0;
    EXPECT_LT(errors(solid, [](double, double) { return 325.0; }).first, tolerance);
}

TEST(SolidConductionTest, TemperatureDependentConductivityConverges) {
    // k = 10 + (T - 300) / 60 between T = 300 and 900: the Kirchhoff transform int k dT is linear in x
    const auto exact = [](double x, double) { return 300.0 + 60.0 * (-10.0 + std::sqrt(100.0 + 300.0 * x)); };
    std::vector<double> error;
    for (const uint32_t n : {8u, 16u, 32u}) {
        const auto mesh = solid_square("mallard_solid_kT" + std::to_string(n) + ".msh", n, 0.0);
        const std::vector<SolidBoundary> walls = {
            {.zone = "left", .type = SolidBoundaryType::FIXED_TEMPERATURE, .temperature = 300.0},
            {.zone = "right", .type = SolidBoundaryType::FIXED_TEMPERATURE, .temperature = 900.0},
            {.zone = "top", .type = SolidBoundaryType::ADIABATIC},
            {.zone = "bottom", .type = SolidBoundaryType::ADIABATIC}};
        SolidMaterial m = material("steel", 1.0, 1.0, 0.0);
        m.conductivity_table = {{300.0, 10.0}, {900.0, 20.0}};
        SolidConduction solid(mesh, Distribution{}, false, {m, m}, materials_by_zone(*mesh, {"left_half", "right_half"}),
                              walls, SolidSettings{.tolerance = 1e-13});
        solid.set_temperature(cell_field(*mesh, [](double x, double) { return 300.0 + 600.0 * x; }));
        for (int i = 0; i < 100; i++) solid.step(rtype(1.0));
        error.push_back(errors(solid, exact).first);
    }
    // Measured: 1.19, 0.364, 0.099 K of a 600 K drop
    EXPECT_GT(std::log2(error[1] / error[2]), 1.8);
    EXPECT_LT(error[2], 0.2);
}

TEST(SolidConductionTest, FixedIterationsReachTheToleranceSolution) {
    const auto mesh = solid_square("mallard_solid_fixed.msh", 8, 0.2);
    std::vector<SolidBoundary> walls;
    for (const char * zone : {"left", "right", "top", "bottom"}) {
        walls.push_back({.zone = zone, .type = SolidBoundaryType::FIXED_TEMPERATURE, .temperature = 400.0});
    }
    const auto start = cell_field(*mesh, [](double x, double y) { return 300.0 + 100.0 * x * y; });
    std::vector<Kokkos::View<rtype *>::host_mirror_type> results;
    for (const uint32_t fixed : {0u, 200u}) {
        SolidConduction solid(mesh, Distribution{}, false, {material("m", 1.0, 1.0, 1.0), material("m", 1.0, 1.0, 1.0)},
                              materials_by_zone(*mesh, {"left_half", "right_half"}), walls,
                              SolidSettings{.tolerance = 1e-13, .fixed_iterations = fixed});
        solid.set_temperature(start);
        for (int i = 0; i < 3; i++) solid.step(rtype(1e-3));
        EXPECT_EQ(solid.stats().iterations, fixed ? fixed : solid.stats().iterations);
        results.push_back(Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), solid.temperature));
    }
    for (uint32_t c = 0; c < mesh->n_cells; c++) EXPECT_NEAR(results[0](c), results[1](c), 1e-9);
}

TEST(SolidConductionTest, DistributedSolveIsBitwiseTheSerialOne) {
    const std::string path = write_temp_shared("mallard_solid_mpi.msh", two_zone_square(12, 0.2));
    const std::vector<SolidMaterial> materials = {material("a", 1000.0, 500.0, 2.0), material("b", 8000.0, 400.0, 15.0)};
    const std::vector<SolidBoundary> walls = {
        {.zone = "right", .type = SolidBoundaryType::CONVECTIVE, .heat_transfer_coefficient = 50.0, .ambient_temperature = 300.0},
        {.zone = "top", .type = SolidBoundaryType::HEAT_FLUX, .heat_flux = 2000.0},
        {.zone = "bottom", .type = SolidBoundaryType::FIXED_TEMPERATURE, .temperature = 350.0}};
    const auto start = [](double x, double y) { return 300.0 + 20.0 * x + 10.0 * y * y; };
    const auto run = [&](std::shared_ptr<Mesh> mesh, const Distribution & dist) {
        SolidConduction solid(mesh, dist, false, materials, materials_by_zone(*mesh, {"left_half", "right_half"}), walls,
                              SolidSettings{.tolerance = 1e-12});
        // The interface (to the flow on the left half) takes a flux varying along it
        auto h_q = Kokkos::create_mirror_view(solid.face_heat_flow);
        const FaceZone * zone = mesh->get_face_zone(SOLID_INTERFACE_ZONE);
        for (uint32_t k = 0; zone && k < zone->n_faces(); k++) {
            const uint32_t f = zone->h_faces(k);
            h_q(f) = static_cast<rtype>(500.0 * (1.0 + double(mesh->h_face_coords(f, 1))) * double(mesh->h_face_area(f)));
        }
        Kokkos::deep_copy(solid.face_heat_flow, h_q);
        solid.set_temperature(cell_field(*mesh, start));
        for (const double dt : {5.0, 5.0, 7.0, 3.0}) solid.step(rtype(dt));
        std::map<uint64_t, double> by_id;
        auto T = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), solid.temperature);
        for (uint32_t c = 0; c < mesh->n_owned(); c++) {
            by_id[mesh->h_global_cell(c)] = double(T(c));
        }
        return by_id;
    };
    std::map<uint64_t, double> serial;
    {
        comm::SelfScope self;
        const MeshBlock block = read_file_block(path);
        serial = run(whole_mesh(split_block(block, solid_zones(block, {"right_half"}), true).solid), Distribution{});
    }
    const MeshBlock block = read_file_block(path);
    DistributedMesh setup(split_block(block, solid_zones(block, {"right_half"}), false).solid);
    setup.distribute(partition_hilbert(setup, comm::size()));
    Distribution dist;
    auto mesh = std::move(setup).build_local_mesh(1, dist);
    mesh->copy_host_to_device();
    const std::map<uint64_t, double> distributed = run(mesh, dist);
    // Both number the cells by their position in the solid block
    uint64_t compared = 0;
    for (const auto & [id, T] : distributed) {
        ASSERT_TRUE(serial.count(id)) << id;
        EXPECT_EQ(T, serial.at(id)) << "cell " << id;
        compared++;
    }
    EXPECT_EQ(comm::allreduce(compared, comm::Op::SUM), uint64_t(serial.size()));
}
