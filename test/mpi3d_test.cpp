/**
 * @file mpi3d_test.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Distributed 3D runs reproduce the serial solution, on any number of ranks.
 * @version 0.4
 * @date 2026-10-02
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <utility>

#include "data_paths.h"
#include "gmsh_fixtures.h"
#include "hdf5_output.h"
#include "memory_tracker.h"
#include "mesh_block.h"
#include "mpi_compare.h"
#include "partition.h"
#include "renumbered_mesh.h"
#include "scratch.h"

namespace {

const char * ZONES[6] = {"left", "right", "bottom", "top", "back", "front"};

std::string blast_input(const std::string & mesh, const std::string & recon) {
    const std::string blob = "exp(-20 * ((x - 0.4)^2 + (y - 0.55)^2 + (z - 0.45)^2))";
    std::ostringstream s;
    s << "[run]\nn_steps = 3\ncfl = 0.25\n"
      << "[mesh]\ntype = \"" << mesh << "\"\nNx = 12\nNy = 12\nNz = 12\nLx = 1.0\nLy = 1.0\nLz = 1.0\n"
      << "[initialize]\ntype = \"analytical\"\nrho = \"1.0 + 0.5 * " << blob << "\"\n"
      << "u = [\"0.3\", \"-0.1\", \"0.2\"]\np = \"1.0 + 0.8 * " << blob << "\"\n";
    for (int k = 0; k < 6; k++) {
        s << "[[boundaries]]\nname = \"" << ZONES[k] << "\"\ntype = \""
          << (k % 2 ? "outlet_extrapolation" : "symmetry") << "\"\n";
    }
    s << "[numerics]\nriemann_solver = \"HLLC\"\ntime_integrator = \"SSPRK3\"\n"
      << "[numerics.face_reconstruction]\n" << recon
      << "[physics]\ntype = \"euler\"\ngamma = 1.4\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\n"
      << "[output]\ncheck_interval = 1000000\n";
    return s.str();
}

std::string box_input(const std::string & mesh, const std::string & recon, const std::string & physics) {
    const char * types[6] = {"type = \"outlet_extrapolation\"\n", "type = \"symmetry\"\n", "type = \"wall_adiabatic\"\n",
                             "type = \"outlet_extrapolation\"\n", "type = \"symmetry\"\n", "type = \"outlet_extrapolation\"\n"};
    std::ostringstream s;
    s << "[run]\nn_steps = 8\ncfl = 0.25\n"
      << "[mesh]\ntype = \"" << mesh << "\"\nNx = 6\nNy = 4\nNz = 3\nLx = 1.0\nLy = 0.8\nLz = 0.6\n"
      << "[initialize]\ntype = \"analytical\"\n"
      << "rho = \"1.0 + 0.8 * exp(-20 * ((x - 0.35)^2 + (y - 0.45)^2 + (z - 0.3)^2))\"\n"
      << "u = [\"0.3\", \"-0.1\", \"0.2\"]\n"
      << "p = \"1.0 + 2.0 * exp(-20 * ((x - 0.35)^2 + (y - 0.45)^2 + (z - 0.3)^2))\"\n";
    for (int k = 0; k < 6; k++) s << "[[boundaries]]\nname = \"" << ZONES[k] << "\"\n" << types[k];
    s << "[numerics]\nriemann_solver = \"HLLC\"\ntime_integrator = \"SSPRK3\"\n"
      << "[numerics.face_reconstruction]\n" << recon
      << "[physics]\n" << physics << "gamma = 1.4\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\n"
      << "[output]\ncheck_interval = 1000000\n";
    return s.str();
}

} // namespace

TEST(MPI3DTest, TENOOnHexahedraMatchesSerial) {
    // Order 5 needs five distinct cell planes across a planar partition
    // interface; a halo that cuts the stencil search short must be deepened
    // rather than reported as a rank-deficient stencil. The deep halo the searches
    // visited is then dropped down to the cells received, with the tables carried over
    expect_matches_serial(blast_input("cartesian", "type = \"TENO\"\norder = 5\n"), [](const Solver & solver) {
        const Distribution & dist = solver.get_distribution();
        uint64_t received = 0;
        for (const auto & cells : dist.recv_cells) received += cells.size();
        EXPECT_EQ(received, solver.get_mesh()->n_cells - solver.get_mesh()->n_owned());
    });
}

TEST(MPI3DTest, TENOPlacesPlanarFacePointsAlikeWithAndWithoutStepGraphs) {
    // The kernels place the quadrature points of planar faces from the faces'
    // nodes, in the step graph too: smooth and troubled cells, triangles and
    // quadrilaterals, the troubled cells over several rounds
    expect_matches_serial_with_and_without_step_graphs(
        blast_input("cartesian_mixed", "type = \"TENO\"\norder = 5\ntroubled_capacity = 0.05\n"));
}

TEST(MPI3DTest, TENOTablesCoverOnlyTheOwnedCells) {
    // With owner-computes partition faces no halo cell is reconstructed, and every
    // transmissive face of a hexahedron has an image face, so no halo cell's polynomial is read
    memory::Tracker tracker;
    Solver solver;
    solver.init(parse_toml(blast_input("cartesian", "type = \"TENO\"\norder = 3\n")));
    const Mesh & mesh = *solver.get_mesh();
    constexpr bool device = !Kokkos::SpaceAccessibility<Kokkos::HostSpace, Kokkos::DefaultExecutionSpace::memory_space>::accessible;
    const auto live = tracker.live(device);
    EXPECT_EQ(live.at("teno_scale"), sizeof(rtype) * mesh.n_owned());
    EXPECT_EQ(live.at("teno_stencil_large_size"), sizeof(uint16_t) * mesh.n_owned());
    if (comm::size() > 1) {
        EXPECT_GT(mesh.n_reconstructed(), mesh.n_owned());
    }
}

namespace {

// Each owned cell's block row against its packed stencil, and how many read the lattice (a free function: CUDA's
// extended lambdas cannot be in a test's TestBody)
std::pair<uint64_t, uint64_t> block_row_mismatches(const TENO & teno, const uint32_t n_owned) {
    const teno::BlockStencils block = teno.block_stencils;
    const teno::PackedStencils packed = teno.stencil_large;
    const auto sizes = teno.stencil_large_size;
    uint64_t wrong = 0, on_lattice = 0;
    Kokkos::parallel_reduce(
        "block_rows", n_owned,
        KOKKOS_LAMBDA(const uint32_t c, uint64_t & w, uint64_t & l) {
            const uint32_t k = block.shape_of(c);
            if (k == teno::BlockStencils::NONE) return;
            l += k >= block.n_direct;
            const auto row = packed.row(c);
            const teno::BlockShape shape = block.shape_at(c, k);
            auto compare = [&](const auto & shaped) {
                for (uint32_t s = 0; s < sizes(c); s++) {
                    w += shaped.cell(s) != row.cell(s) || shaped.face(s) != row.face(s);
                }
            };
            if (k < block.n_plain) {
                compare(packed.block_row<rtype, false, false>(c, shape));
            } else if (k < block.n_direct) {
                compare(packed.block_row<rtype, false, true>(c, shape));
            } else if (k < block.n_mirrored) {
                compare(packed.block_row<rtype, true, true>(c, shape));
            } else {
                compare(packed.block_row<rtype, true, false>(c, shape));
            }
        },
        wrong, on_lattice);
    return {wrong, on_lattice};
}

}  // namespace

TEST(MPI3DTest, BlockPathAcrossPartitionCutsMatchesSerial) {
    // Every owned cell takes the block path: the cells along a partition cut, its edges and corners read their
    // stencils by offsets from their lattice positions, through the halo across the cut, near walls with their
    // mirror images too. Multijagged cuts the box into slabs, Hilbert into staircases cut along every axis. In a
    // periodic box the shapes stay few, one per distance from a seam along each axis, wherever the cuts are
    for (const std::string partitioner : {"multijagged", "hilbert"}) {
        for (const bool periodic : {true, false}) {
            for (const std::string recon : {"type = \"TENO\"\norder = 5\n", "type = \"MUSCL\"\n"}) {
                SCOPED_TRACE(partitioner + (periodic ? " periodic " : " bounded ") + recon);
                std::string input = blast_input("cartesian", recon);
                const std::string generated = "Nx = 12\nNy = 12\nNz = 12\nLx = 1.0\n";
                input.replace(input.find(generated), generated.size(),
                              "Nx = 24\nNy = 12\nNz = 10\nLx = 2.0\ncell_order = \"auto\"\n");
                if (periodic) {
                    input.erase(input.find("[[boundaries]]"), input.find("[numerics]") - input.find("[[boundaries]]"));
                    input += "[[periodic]]\nzones = [\"left\", \"right\"]\n[[periodic]]\nzones = [\"bottom\", \"top\"]\n"
                             "[[periodic]]\nzones = [\"back\", \"front\"]\n";
                }
                input += "[parallel]\npartitioner = \"" + partitioner + "\"\n";
                expect_matches_serial(input, [&](const Solver & solver) {
                    const FaceReconstruction & reconstruction = solver.get_face_reconstruction();
                    EXPECT_EQ(reconstruction.n_block_cells, solver.get_mesh()->n_owned());
                    const auto * teno = dynamic_cast<const TENO *>(&reconstruction);
                    const uint32_t classes = 2 * (teno ? 2 : 1) + 1;
                    if (periodic) {
                        EXPECT_LE(reconstruction.n_block_shapes, 2 * classes * classes * classes);
                    }
                    if (!teno) return;
                    // Every block row names the packed stencil's cells and mirror faces
                    const auto [wrong, on_lattice] = block_row_mismatches(*teno, solver.get_mesh()->n_owned());
                    EXPECT_EQ(wrong, 0u);
                    if (comm::size() > 1) {
                        EXPECT_GT(on_lattice, 0u);
                    }
                });
            }
        }
    }
}

TEST(MPI3DTest, SharedTENOTablesOnTetrahedraMatchSerial) {
    // Every rank's cells of a stencil shape read the table of the shape's cell
    // with the lowest global id, which another rank may own
    expect_matches_serial(blast_input("cartesian_tet", "type = \"TENO\"\norder = 3\n"));
}

TEST(MPI3DTest, TENOStencilsPastTheCentralStencilCapMatchSerial) {
    // Order-6 prisms stretched 1.3 : 1 along their axis search past the central-stencil cap
    // (#1232), on the host, in halos deepened for them, with the tables shared by default. The
    // search alone does not see that, so the numerics are set up again on a deeper halo
    std::string input = blast_input("cartesian_prism", "type = \"TENO\"\norder = 6\n");
    const std::string box = "Nx = 12\nNy = 12\nNz = 12\nLx = 1.0\nLy = 1.0\nLz = 1.0\n";
    input.replace(input.find(box), box.size(), "Nx = 4\nNy = 4\nNz = 4\nLx = 1.0\nLy = 1.0\nLz = 1.3\n");
    input.erase(input.find("[[boundaries]]"), input.find("[numerics]") - input.find("[[boundaries]]"));
    input += "[[periodic]]\nzones = [\"left\", \"right\"]\n[[periodic]]\nzones = [\"bottom\", \"top\"]\n"
             "[[periodic]]\nzones = [\"back\", \"front\"]\n";
    expect_matches_serial(input, [](const Solver & solver) {
        const auto & teno = dynamic_cast<const TENO &>(solver.get_face_reconstruction());
        uint64_t largest = 0;
        teno.for_each_stencil([&](uint32_t, const TENO::CellStencils & st) { largest = std::max<uint64_t>(largest, st.central); }, false);
        EXPECT_GT(double(comm::allreduce(largest, comm::Op::MAX)), std::ceil(3.5 * teno.n_dof_large) + 64.0);
        if (comm::size() > 1) {
            const auto & phases = solver.get_setup_phases();
            EXPECT_TRUE(std::any_of(phases.begin(), phases.end(), [](const auto & p) { return p.first.starts_with("numerics again"); }));
        }
    });
}

TEST(MPI3DTest, InitialRegionsAndDataMatchSerial) {
    // Cell averages, region layers and nearest-point searches are per cell
    const std::string rank = std::to_string(comm::rank());
    const std::string profile = (scratch_dir() / ("profile_" + rank + ".csv")).string();
    std::ofstream(profile) << "r,T\n0,3\n0.1,2.5\n0.25,1.2\n0.6,1\n";
    const std::string points = (scratch_dir() / ("points_" + rank + ".csv")).string();
    {
        std::ofstream f(points);
        f << "x,y,z,v\n";
        for (int i = 0; i < 60; i++) {
            f << 0.0167 * i << "," << std::abs(std::sin(1.7 * i)) << "," << std::abs(std::cos(2.3 * i)) << "," << 0.01 * (i % 7) << "\n";
        }
    }
    const std::string layers =
        "[[initialize.data]]\nname = \"flame\"\nfile = \"" + profile + "\"\n"
        "region = {type = \"sphere\", center = [0.4, 0.5, 0.5], radius = 0.1}\n"
        "[[initialize.data]]\nname = \"cloud\"\ntype = \"points\"\nfile = \"" + points + "\"\n"
        "[[initialize.regions]]\nregion = {type = \"sphere\", center = [0.4, 0.5, 0.5], radius = 0.35}\n"
        "T = \"flame_T\"\nu = [\"cloud_v\", \"0\", \"0\"]\n"
        "[[initialize.regions]]\nrho = \"2\"\n"
        "region = {type = \"box\", center = [0.6, 0.4, 0.5], size = [0.4, 0.3, 0.2], pivot = [0.6, 0.4, 0.5], "
        "rotate = {axis = [1, 1, 0], angle = 40}}\n";
    expect_matches_serial(blast_input("cartesian_tet", "type = \"MUSCL\"\n") + layers);
}

TEST(MPI3DTest, MUSCLTablesOnHexahedraMatchSerial) {
    // Rows shared over the ranks, with block cells and boundary cells
    expect_matches_serial(blast_input("cartesian", "type = \"MUSCL\"\n"), [](const Solver & s) {
        const auto & muscl = dynamic_cast<const MUSCL &>(s.get_face_reconstruction());
        EXPECT_EQ(muscl.n_table_cells, uint64_t(s.get_mesh()->n_reconstructed()));
    });
}

TEST(MPI3DTest, MUSCLOnMixedCellsMatchesSerial) {
    expect_matches_serial(box_input("cartesian_mixed", "type = \"MUSCL\"\n", "type = \"euler\"\n"));
}

TEST(MPI3DTest, SyntheticTurbulenceMatchesSerial) {
    // The default period is the mesh's bounding box, reduced over the ranks;
    // the modes come from the seed alone
    expect_matches_serial(blast_input("cartesian_tet", "type = \"MUSCL\"\n") +
                          "[initialize.turbulence]\nspectrum = \"passot_pouquet\"\nintensity = 0.1\nlength_scale = 0.2\n"
                          "[[initialize.regions]]\nregion = {type = \"box\", center = [0.4, 0.5, 0.5], size = [0.4, 0.5, 0.3], "
                          "pivot = [0.4, 0.5, 0.5], rotate = {axis = [1, 1, 0], angle = 30}}\n"
                          "turbulence = {intensity = 0.05, length_scale = 0.15, kolmogorov_scale = 0.02, seed = 2}\n");
}

TEST(MPI3DTest, NavierStokesOnTetrahedraMatchesSerial) {
    expect_matches_serial(box_input("cartesian_tet", "type = \"MUSCL\"\n",
                                    "type = \"navier_stokes\"\nmu = 0.01\nPr = 0.72\n"));
}

namespace {

/** @brief TENO Navier-Stokes on a jittered mixed mesh whose global ids are in random order. */
std::string renumbered_teno_input() {
    const RenumberedMesh mesh = renumbered_gmsh(jittered_box(MeshType::CARTESIAN_MIXED, {6, 4, 3}, {1.0, 0.8, 0.6}), 2026);
    const std::string file = write_temp_shared("mallard_mpi3d_renumbered.msh", mesh.gmsh);
    std::string input = box_input("cartesian_mixed", "type = \"TENO\"\norder = 3\n",
                                  "type = \"navier_stokes\"\nmu = 0.01\nPr = 0.72\n");
    const std::string generated = "type = \"cartesian_mixed\"\nNx = 6\nNy = 4\nNz = 3\nLx = 1.0\nLy = 0.8\nLz = 0.6\n";
    input.replace(input.find(generated), generated.size(), "type = \"file\"\nfilename = \"" + file + "\"\n");
    return input;
}

} // namespace

TEST(MPI3DTest, RenumberedMeshesMatchSerialWithEveryPartitioner) {
    // Global ids in random order carry no locality: partitions, halos and the
    // global orders of faces and stencils must not lean on them
    const std::string input = renumbered_teno_input();
    for (const std::string partitioner : {"hilbert", "multijagged", "graph"}) {
        if (partitioner == "graph" && !have_graph_partitioner()) continue;
        expect_matches_serial(input + "[parallel]\npartitioner = \"" + partitioner + "\"\n");
    }
    comm::barrier();
}

TEST(MPI3DTest, TENOTableRowsOfHaloCellsCarryTheirCellsGlobalIds) {
    // Halo cells whose polynomials transmissive faces of prisms read get rows after the owned cells;
    // shared tables give a stencil shape the table of its cell with the lowest global id
    const std::string input = renumbered_teno_input();
    uint64_t n_extra = 0;
    for (const std::string partitioner : {"hilbert", "multijagged", "graph"}) {
        if (partitioner == "graph" && !have_graph_partitioner()) continue;
        Solver solver;
        solver.init(parse_toml(input + "[parallel]\npartitioner = \"" + partitioner + "\"\n"));
        const auto & teno = dynamic_cast<const TENO &>(solver.get_face_reconstruction());
        const Mesh & mesh = *solver.get_mesh();
        n_extra += comm::allreduce(uint64_t(teno.extra_cells.size()), comm::Op::SUM);
        const uint64_t * ids = teno.global_cell_ids();
        if (comm::size() == 1) continue;
        ASSERT_NE(ids, nullptr);
        for (uint32_t r = 0; r < teno.n_rows(); r++) {
            EXPECT_EQ(ids[r], mesh.h_global_cell_id[teno.cell_of_row(r)]) << partitioner << " row " << r;
        }
    }
    if (comm::size() > 1) {
        EXPECT_GT(n_extra, 0u);
    }
    comm::barrier();
}

TEST(MPI3DTest, LargeEddySimulationOnTetrahedraMatchesSerial) {
    std::string input =
        box_input("cartesian_tet", "type = \"MUSCL\"\n", "type = \"navier_stokes\"\nmu = 0.01\nPr = 0.72\n");
    const std::string u = "u = [\"0.3\", \"-0.1\", \"0.2\"]\n";
    input.replace(input.find(u), u.size(),
                  "u = [\"0.3 + 0.4 * sin(9 * y)\", \"-0.1 + 0.3 * sin(7 * z)\", \"0.2 + 0.3 * sin(8 * x + 3 * y)\"]\n");
    expect_matches_serial(input + "[les]\nmodel = \"sigma\"\nC = 3.0\n");
    // The dynamic constant is a domain sum: exact in fixed point, so the same on any rank count
    expect_matches_serial(input + "[les]\nmodel = \"sigma\"\ndynamic = true\n");
    // Only owned cells have central polynomials: the halo cells take their owners' gradients by exchange
    const std::string muscl = "type = \"MUSCL\"\n";
    input.replace(input.find(muscl), muscl.size(), "type = \"TENO\"\norder = 3\n");
    expect_matches_serial(input + "[les]\nmodel = \"sigma\"\nC = 3.0\ngradients = \"reconstruction\"\n");
}

TEST(MPI3DTest, WallModelsMatchSerial) {
    // Exchange and edge points several cells off the walls, in cells that a
    // partition may leave beyond the default halo, which must then deepen.
    // Without LES or the hybrid flux, only the wall model reads the gradients
    // of the deep halo cells holding its points. The mass flow forcing's
    // domain sums are exact, so the same on any rank count
    for (const char * partitioner : {"multijagged", "hilbert"}) for (const bool les : {true, false}) {
        std::ostringstream s;
        s << "[run]\nn_steps = 6\ncfl = 0.4\n"
          << "[mesh]\ntype = \"cartesian_tet\"\nNx = 6\nNy = 8\nNz = 4\nLx = 1.0\nLy = 1.0\nLz = 0.6\n"
          << "[[periodic]]\nzones = [\"left\", \"right\"]\n[[periodic]]\nzones = [\"back\", \"front\"]\n"
          << "[parallel]\npartitioner = \"" << partitioner << "\"\n"
          << "[initialize]\ntype = \"analytical\"\nrho = \"1.0 + 0.1 * sin(6.283 * x)\"\n"
          << "u = [\"0.5 + 0.1 * sin(6.283 * z)\", \"0.05 * sin(6.283 * x)\", \"0.02\"]\np = \"1.0\"\n"
          << "[[boundaries]]\nname = \"bottom\"\ntype = \"wall_isothermal\"\nT = 1.0\n"
          << "wall_model = { model = \"gfm\", exchange_distance = 0.45, edge_distance = 0.9 }\n"
          << "[[boundaries]]\nname = \"top\"\ntype = \"wall_adiabatic\"\n"
          << "wall_model = { model = \"equilibrium\", exchange_cells = 3.0 }\n"
          << "[numerics]\nriemann_solver = \"HLLC\"\ntime_integrator = \"SSPRK3\"\n"
          << (les ? "convective_flux = \"hybrid\"\n" : "")
          << "[numerics.face_reconstruction]\ntype = \"MUSCL\"\nlimiter = \"none\"\n"
          << "[physics]\ntype = \"navier_stokes\"\ngamma = 1.4\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\n"
          << "mu = 1e-3\nPr = 0.72\n"
          << (les ? "[les]\nmodel = \"sigma\"\n" : "")
          << "[output]\ncheck_interval = 1000000\n"
          << "[source]\nmass_flow = [0.5, 0.0, 0.0]\n";
        expect_matches_serial(s.str());
    }
}

TEST(MPI3DTest, WallModelsOfReconstructionGradientsMatchSerialWithAndWithoutStepGraphs) {
    // The exchange and edge points take the polynomials of their cells, which only their owners have: the
    // owners evaluate them and send them to the ranks of the walls, also within a step graph
    for (const char * partitioner : {"multijagged", "hilbert"}) {
        std::ostringstream s;
        s << "[run]\nn_steps = 4\ncfl = 0.4\n"
          << "[mesh]\ntype = \"cartesian_tet\"\nNx = 6\nNy = 8\nNz = 4\nLx = 1.0\nLy = 1.0\nLz = 0.6\n"
          << "[[periodic]]\nzones = [\"left\", \"right\"]\n[[periodic]]\nzones = [\"back\", \"front\"]\n"
          << "[parallel]\npartitioner = \"" << partitioner << "\"\n"
          << "[initialize]\ntype = \"analytical\"\nrho = \"1.0 + 0.1 * sin(6.283 * x)\"\n"
          << "u = [\"0.5 + 0.1 * sin(6.283 * z)\", \"0.05 * sin(6.283 * x)\", \"0.02\"]\np = \"1.0\"\n"
          << "[[boundaries]]\nname = \"bottom\"\ntype = \"wall_isothermal\"\nT = 1.0\n"
          << "wall_model = { model = \"gfm\", exchange_distance = 0.45, edge_distance = 0.9 }\n"
          << "[[boundaries]]\nname = \"top\"\ntype = \"wall_adiabatic\"\n"
          << "wall_model = { model = \"equilibrium\", exchange_cells = 3.0 }\n"
          << "[numerics]\nriemann_solver = \"HLLC\"\ntime_integrator = \"SSPRK3\"\n"
          << "viscous_gradients = \"reconstruction\"\n"
          << "[numerics.face_reconstruction]\ntype = \"TENO\"\norder = 4\n"
          << "[physics]\ntype = \"navier_stokes\"\ngamma = 1.4\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\n"
          << "mu = 1e-3\nPr = 0.72\n"
          << "[output]\ncheck_interval = 1000000\n"
          << "[source]\nmass_flow = [0.5, 0.0, 0.0]\n";
        expect_matches_serial_with_and_without_step_graphs(s.str());
    }
}

TEST(MPI3DTest, DynamicFlameEfficiencyOnTetrahedraMatchesSerial) {
    // The test filter passes exchange the filtered progress variable; beta is an exact domain sum
    std::ostringstream s;
    s << "[run]\nn_steps = 3\ncfl = 0.25\n"
      << "[mesh]\ntype = \"cartesian_tet\"\nNx = 8\nNy = 5\nNz = 4\nLx = 0.008\nLy = 0.005\nLz = 0.004\n"
      << "[initialize]\ntype = \"analytical\"\np = \"101325.0\"\n"
      << "T = \"1300 + 1000 * tanh((x - 0.004 - 0.001 * sin(1200 * y) * cos(900 * z)) / 0.0008)\"\n"
      << "u = [\"3 * sin(1500 * y)\", \"2 * sin(1300 * z)\", \"0.0\"]\nX = { H2 = 2.0, O2 = 1.0, N2 = 3.76 }\n";
    for (int k = 0; k < 6; k++) {
        s << "[[boundaries]]\nname = \"" << ZONES[k] << "\"\ntype = \"" << (k == 0 ? "outlet_pressure\"\np = 101325.0" : "symmetry\"")
          << "\n";
    }
    s << "[numerics]\nriemann_solver = \"HLLC\"\n[numerics.face_reconstruction]\ntype = \"MUSCL\"\n"
      << "[physics]\ntype = \"navier_stokes\"\ngas = \"mixture\"\nmechanism = \"" + source_dir() +
"/mechanisms/h2o2.yaml\"\n"
      << "[chemistry]\n[output]\ncheck_interval = 1000000\n[les]\nmodel = \"sigma\"\n"
      << "[les.combustion]\nmodel = \"tfles\"\ndelta_L = 3e-4\ns_L = 2.3\nT_unburnt = 300.0\nT_burnt = 2300.0\n"
      << "efficiency = \"dynamic\"\n";
    expect_matches_serial(s.str(), [](const Solver & solver) { EXPECT_GT(solver.tfles_beta(), 0.0); });
}

TEST(MPI3DTest, TENOTroubledRoundsMatchSerialWithAndWithoutStepGraphs) {
    // At the default capacity the blast's troubled cells take several rounds,
    // which the step graph launches whether or not they find cells
    expect_matches_serial_with_and_without_step_graphs(blast_input("cartesian", "type = \"TENO\"\norder = 5\n"));
}

TEST(MPI3DTest, CharacteristicBoundariesMatchSerial) {
    std::string input = box_input("cartesian_tet", "type = \"MUSCL\"\n", "type = \"euler\"\n");
    const std::string from = "name = \"right\"\ntype = \"symmetry\"\n";
    input.replace(input.find(from), from.size(), "name = \"right\"\ntype = \"outlet_pressure\"\np = 1.0\nnscbc.L = 1.0\n");
    const std::string left = "name = \"left\"\ntype = \"outlet_extrapolation\"\n";
    input.replace(input.find(left), left.size(),
                  "name = \"left\"\ntype = \"inlet_state\"\nu = [0.3, 0.0, 0.0]\np = 1.0\nT = 1.0\nnscbc.L = 1.0\n");
    expect_matches_serial(input);
}

TEST(MPI3DTest, SyntheticTurbulenceInletMatchesSerialWithAndWithoutStepGraphs) {
    // The inflow field is a function of the time and the inlet's geometry alone,
    // and its zero-net-flux correction sums over the whole inlet in a fixed order;
    // a step graph picks and filters its planes at the device's times
    std::string input = box_input("cartesian_tet", "type = \"MUSCL\"\n", "type = \"euler\"\n");
    const std::string from = "name = \"right\"\ntype = \"symmetry\"\n";
    input.replace(input.find(from), from.size(), "name = \"right\"\ntype = \"outlet_pressure\"\np = 1.0\nnscbc.L = 1.0\n");
    const std::string left = "name = \"left\"\ntype = \"outlet_extrapolation\"\n";
    input.replace(input.find(left), left.size(),
                  "name = \"left\"\ntype = \"inlet_state\"\nu = [\"0.3 + 0.1 * y\", 0.0, 0.0]\np = 1.0\nT = 1.0\nnscbc.L = 1.0\n"
                  "[boundaries.turbulence]\nreynolds_stress = [0.004, 0.002, 0.002, -0.001, 0.0, 0.0]\n"
                  "length_scale = [0.3, 0.15, 0.1]\n");
    expect_matches_serial_with_and_without_step_graphs(input);
    // The solenoidal field: B-splines of four planes, and a zero net flux of the potential's derivatives
    const std::string scales = "length_scale = [0.3, 0.15, 0.1]\n";
    input.replace(input.find(scales), scales.size(), scales + "solenoidal = true\n");
    expect_matches_serial_with_and_without_step_graphs(input);
}

TEST(MPI3DTest, PeriodicZonePairsOfAGmshMeshMatchSerial) {
    // Fully periodic: every node class of the box corners spans eight nodes
    const std::string file = write_temp_shared("mallard_mpi3d_periodic.msh", jittered_periodic_mesh_3d(6));
    std::string input = blast_input("cartesian", "type = \"TENO\"\norder = 3\n");
    input = input.substr(0, input.find("[[boundaries]]")) + input.substr(input.find("[numerics]"));
    const std::string generated = "type = \"cartesian\"\nNx = 12\nNy = 12\nNz = 12\nLx = 1.0\nLy = 1.0\nLz = 1.0\n";
    input.replace(input.find(generated), generated.size(), "type = \"file\"\nfilename = \"" + file + "\"\n");
    for (int d = 0; d < 3; d++) {
        input += std::string("[[periodic]]\nzones = [\"") + ZONES[2 * d] + "\", \"" + ZONES[2 * d + 1] +
                 "\"]\ntranslation = [" + (d == 0 ? "1.0" : "0.0") + ", " + (d == 1 ? "1.0" : "0.0") + ", " +
                 (d == 2 ? "1.0" : "0.0") + "]\n";
    }
    expect_matches_serial(input + "[parallel]\npartitioner = \"hilbert\"\n");
    comm::barrier();
}

TEST(MPI3DTest, StencilShapeKeysAcrossRanksTakeTheTablesOfTheirLowestGlobalId) {
    // Tetrahedra periodic along x, numbered along a Hilbert curve: keys whose tables are equal on the
    // comparison grid share the table of the cell with the lowest global id, which is seldom the first
    // cell of its key in a rank's batch
    std::string input = blast_input("cartesian_tet", "type = \"TENO\"\norder = 3\n");
    for (const std::string zone : {"left", "right"}) {
        const std::string bc = "[[boundaries]]\nname = \"" + zone + "\"\n";
        const size_t at = input.find(bc);
        input.erase(at, input.find("[", at + bc.size()) - at);
    }
    const std::string box = "Lz = 1.0\n";
    input.insert(input.find(box) + box.size(), "cell_order = \"hilbert\"\n");
    input += "[[periodic]]\nzones = [\"left\", \"right\"]\ntranslation = [1.0, 0.0, 0.0]\n"
             "[parallel]\npartitioner = \"hilbert\"\n";
    expect_matches_serial(input);
    comm::barrier();
}

TEST(MPI3DTest, SurfaceOutputOfAZoneMissingFromSomeRanks) {
    // Ranks whose part of the mesh does not touch the zone have no faces to send
    const std::string dir = (scratch_dir() / "mallard_mpi3d_faces").string();
    if (comm::is_root()) std::filesystem::remove_all(dir);
    comm::barrier();
    Solver solver;
    solver.init(parse_toml(blast_input("cartesian", "type = \"FO\"\n") +
                           "[[write_data]]\nprefix = \"" + dir + "/left\"\nformat = \"vtu\"\nregion = \"left\"\n"
                           "interval = 3\nfields = [\"RHO\"]\n"));
    solver.run();
    comm::barrier();
    std::ifstream in(dir + "/left_000003.vtp");
    std::stringstream ss;
    ss << in.rdbuf();
    const std::string text = ss.str();
    const size_t k = text.find("NumberOfPolys=\"");
    ASSERT_NE(k, std::string::npos);
    EXPECT_EQ(std::stoull(text.substr(k + 15)), 12u * 12u);
}

TEST(MPI3DTest, BoundaryProbesDoNotDependOnTheRankCount) {
    // Faces in the order of their cells' global ids, polygons over shared vertices
    const std::string dir = (scratch_dir() / "mallard_mpi3d_probes").string();
    if (comm::is_root()) std::filesystem::remove_all(dir);
    comm::barrier();
    auto input = [&](const std::string & sub) {
        return box_input("cartesian_tet", "type = \"MUSCL\"\n", "type = \"navier_stokes\"\nmu = 0.01\nPr = 0.72\n") +
               "[[probes]]\nname = \"walls\"\nboundary = [\"bottom\", \"left\"]\nformat = \"vtp\"\nfile = \"" + dir + "/" +
               sub + "/walls.pvd\"\nfields = [\"P\", \"TAU_W\", \"Q_W\", \"MASS_FLUX\"]\ninterval = 4\n"
               "reductions = [\"integral\", \"max\"]\nreductions_file = \"" + dir + "/" + sub + "/walls.csv\"\n"
               "[[probes]]\nname = \"cut\"\ntype = \"cut_plane\"\npoint = [0.5, 0.4, 0.3]\nnormal = [1.0, 0.6, 0.3]\n"
               "fields = [\"P\", \"MASS_FLUX\"]\nformat = \"vtp\"\nfile = \"" + dir + "/" + sub + "/cut.pvd\"\n"
               "interval = 8\nreductions = [\"integral\"]\nreductions_file = \"" + dir + "/" + sub + "/cut.csv\"\n";
    };
    Solver reference;
    reference.set_distributed(false);
    reference.init(parse_toml(input(serial_name("serial"))));
    reference.run();
    Solver distributed;
    distributed.init(parse_toml(input("ranks")));
    distributed.run();
    comm::barrier();
    if (comm::is_root()) {
        auto read = [](const std::string & path) {
            std::ifstream in(path);
            std::stringstream ss;
            ss << in.rdbuf();
            return ss.str();
        };
        for (const char * file : {"walls.csv", "walls.pvd", "walls_000008.vtp", "cut.csv", "cut_000008.vtp"}) {
            const std::string a = without_run_metadata(read(dir + "/serial/" + file));
            EXPECT_FALSE(a.empty()) << file;
            EXPECT_EQ(without_run_metadata(read(dir + "/ranks/" + file)), a) << file;
        }
        // Each hexahedral block's face splits into two triangles: 6 x 3 at the bottom, 4 x 3 on the left
        EXPECT_NE(read(dir + "/serial/walls_000008.vtp").find("NumberOfPolys=\"" + std::to_string(2 * (18 + 12)) + "\""),
                  std::string::npos);
    }
    comm::barrier();
}

TEST(MPI3DTest, HDF5OutputDoesNotDependOnTheRankCount) {
    // Tetrahedra, pyramids, prisms and hexahedra at their global ids
    if (!have_hdf5()) GTEST_SKIP() << "built without HDF5";
    if (comm::size() > 1 && !have_parallel_hdf5()) GTEST_SKIP() << "needs parallel HDF5";
#ifdef Mallard_HAS_HDF5
    const std::string dir = (scratch_dir() / "mallard_mpi3d_hdf5").string();
    expect_hdf5_output_matches_serial(box_input("cartesian_mixed", "type = \"MUSCL\"\n", "type = \"euler\"\n"),
                                      "interval = 4\nfields = [\"RHO\", \"U\", \"P\"]\n", dir, {0, 4, 8});
#endif
}

TEST(MPI3DTest, VTKHDFOutputDoesNotDependOnTheRankCount) {
    // Tetrahedra, pyramids, prisms and hexahedra, and the quadratic cells of
    // a curved shell, at their global places
    if (!have_hdf5()) GTEST_SKIP() << "built without HDF5";
    if (comm::size() > 1 && !have_parallel_hdf5()) GTEST_SKIP() << "needs parallel HDF5";
#ifdef Mallard_HAS_HDF5
    const std::string dir = (scratch_dir() / "mallard_mpi3d_vtkhdf").string();
    expect_vtkhdf_output_matches_serial(box_input("cartesian_mixed", "type = \"MUSCL\"\n", "type = \"euler\"\n"),
                                        "interval = 4\nseries = false\nfields = [\"RHO\", \"U\", \"P\"]\n", dir,
                                        {"_000000", "_000004", "_000008"});
    const std::string file = write_temp_shared("mallard_mpi_vtkhdf_shell.msh", shell_gmsh(4, 3, true, false));
    expect_vtkhdf_output_matches_serial(
        "[run]\nn_steps = 2\ncfl = 0.3\n[mesh]\ntype = \"file\"\nfilename = \"" + file + "\"\n"
        "[[mesh.curved]]\nzone = \"inner\"\ntype = \"sphere\"\nfilled = false\ncenter = [0.0, 0.0, 0.0]\nradius = 1.0\n"
        "[[mesh.curved]]\nzone = \"outer\"\ntype = \"sphere\"\nfilled = false\ncenter = [0.0, 0.0, 0.0]\nradius = 1.5\n"
        "[initialize]\ntype = \"analytical\"\nrho = \"1.0 + 0.1 * x\"\nu = [\"0.0\", \"0.0\", \"0.0\"]\np = \"1.0\"\n"
        "[[boundaries]]\nname = \"inner\"\ntype = \"wall_adiabatic\"\n[[boundaries]]\nname = \"outer\"\n"
        "type = \"symmetry\"\n[numerics]\nriemann_solver = \"HLLC\"\n[numerics.face_reconstruction]\n"
        "type = \"MUSCL\"\n[physics]\ntype = \"euler\"\ngamma = 1.4\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\n"
        "[output]\ncheck_interval = 1000000\n",
        "interval = 2\nfields = [\"RHO\", \"U\"]\n", dir + "_curved", {""});
#endif
}

TEST(MPI3DTest, CurvedWallsMatchSerial) {
    // A spherical shell of prisms: walls projected onto the spheres (in closed form, and by
    // closest points on an implicit sphere and an ellipsoid of equal axes), or from triangle6
    // faces of the file
    const std::string closed = "[[mesh.curved]]\nzone = \"inner\"\n"
                               "type = \"sphere\"\nfilled = false\ncenter = [0.0, 0.0, 0.0]\nradius = 1.0\n"
                               "[[mesh.curved]]\nzone = \"outer\"\n"
                               "type = \"sphere\"\nfilled = false\ncenter = [0.0, 0.0, 0.0]\nradius = 1.5\n";
    const std::string general = "[[mesh.curved]]\nzone = \"inner\"\ntype = \"implicit\"\nfilled = false\nf = \"x^2 + y^2 + z^2 - 1\"\n"
                                "[[mesh.curved]]\nzone = \"outer\"\n"
                                "type = \"ellipsoid\"\nfilled = false\ncenter = [0.0, 0.0, 0.0]\nsemi_axes = [1.5, 1.5, 1.5]\n";
    for (const auto & [quadratic, shapes] : {std::pair{false, closed}, std::pair{false, general}, std::pair{true, std::string()}}) {
        const std::string file = write_temp_shared(std::string("mallard_mpi_shell_") + (quadratic ? "p2" : "p1") + ".msh",
                                                   shell_gmsh(4, 3, true, quadratic));
        const std::string input =
            "[run]\nn_steps = 6\ncfl = 0.3\n[mesh]\ntype = \"file\"\nfilename = \"" + file + "\"\n" + shapes +
            "[initialize]\ntype = \"analytical\"\nrho = \"1.0 + 0.2 * exp(-4 * ((x - 1.2)^2 + y^2 + z^2))\"\n"
            "u = [\"0.0\", \"0.3 * z\", \"-0.3 * y\"]\np = \"1.0\"\n"
            "[[boundaries]]\nname = \"inner\"\ntype = \"wall_adiabatic\"\n"
            "[[boundaries]]\nname = \"outer\"\ntype = \"symmetry\"\n"
            "[numerics]\nriemann_solver = \"HLLC\"\ntime_integrator = \"SSPRK3\"\n"
            "[numerics.face_reconstruction]\ntype = \"TENO\"\norder = 3\n"
            "[physics]\ntype = \"euler\"\ngamma = 1.4\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\n"
            "[output]\ncheck_interval = 1000000\n";
        expect_matches_serial(input, [](const Solver & solver) {
            EXPECT_TRUE(solver.get_mesh()->curved_geometry);
            expect_halo_geometry_matches_owners(solver);
        });
    }
    comm::barrier();
}

TEST(MPI3DTest, RemapDoesNotDependOnTheRankCount) {
    // A prism run's restart file remapped to tetrahedra of another size
    const std::string dir = (scratch_dir() / "mallard_mpi3d_remap").string();
    if (comm::is_root()) std::filesystem::remove_all(dir);
    comm::barrier();
    std::string coarse = box_input("cartesian_prism", "type = \"MUSCL\"\n", "type = \"euler\"\n");
    coarse.replace(coarse.find("n_steps = 8"), 11, "n_steps = 4");
    {
        Solver solver;
        solver.init(parse_toml(coarse + "[[write_data]]\nprefix = \"" + dir +
                               "/c\"\nformat = \"restart\"\ninterval = 4\n"));
        solver.run();
    }
    comm::barrier();
    std::string input = box_input("cartesian_tet", "type = \"MUSCL\"\n", "type = \"euler\"\n");
    input.replace(input.find("Nx = 6\nNy = 4\nNz = 3"), 20, "Nx = 5\nNy = 5\nNz = 4");
    input.replace(input.find("n_steps = 8"), 11, "n_steps = 6");
    const size_t at = input.find("[initialize]\n");
    const size_t end = input.find("[[boundaries]]", at);
    input.replace(at, end - at,
                  "[initialize]\ntype = \"remap\"\nfile = \"" + dir + "/c_000004.restart\"\ndegree = 3\n"
                  "[initialize.mesh]\ntype = \"cartesian_prism\"\nNx = 6\nNy = 4\nNz = 3\nLx = 1.0\nLy = 0.8\nLz = 0.6\n");
    expect_matches_serial(input);
    comm::barrier();
}
