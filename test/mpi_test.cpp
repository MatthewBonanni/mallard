/**
 * @file mpi_test.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Distributed runs reproduce the serial solution, on any number of ranks.
 * @version 0.3
 * @date 2026-10-02
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include <gtest/gtest.h>
#include <Kokkos_Core.hpp>

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "comm.h"
#include "compression.h"
#include "data_paths.h"
#include "device_comm.h"
#include "example_inputs.h"
#include "file_hash.h"
#include "gmsh_fixtures.h"
#include "hdf5_output.h"
#include "mesh_block.h"
#include "mpi_compare.h"
#include "partition.h"
#include "json.h"
#include "provenance.h"
#include "renumbered_mesh.h"
#include "test_fixtures.h"
#include "solver.h"
#include "teno_shapes.h"
#include "scratch.h"

namespace {

const char * BLAST =
    "type = \"analytical\"\n"
    "rho = \"1.0 + 0.8 * exp(-40 * ((x - 0.35)^2 + (y - 0.45)^2))\"\n"
    "u = [\"0.3\", \"-0.1\"]\n"
    "p = \"1.0 + 2.0 * exp(-40 * ((x - 0.35)^2 + (y - 0.45)^2))\"\n";

std::string box_input(const std::string & mesh, const std::string & recon, const std::string & physics,
                      const std::string & boundaries, uint32_t n_steps) {
    std::ostringstream s;
    s << "[run]\nn_steps = " << n_steps << "\ncfl = 0.25\n"
      << "[mesh]\ntype = \"" << mesh << "\"\nNx = 24\nNy = 18\nLx = 1.0\nLy = 0.8\n"
      << "[initialize]\n" << BLAST << boundaries
      << "[numerics]\nriemann_solver = \"HLLC\"\ntime_integrator = \"SSPRK3\"\n"
      << "[numerics.face_reconstruction]\n" << recon
      << "[physics]\n" << physics << "gamma = 1.4\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\n"
      << "[output]\ncheck_interval = 1000000\n";
    return s.str();
}

std::string bcs(const char * left, const char * right, const char * top, const char * bottom) {
    std::ostringstream s;
    for (auto [name, type] : {std::pair{"left", left}, {"right", right}, {"top", top}, {"bottom", bottom}}) {
        s << "[[boundaries]]\nname = \"" << name << "\"\n" << type;
    }
    return s.str();
}

std::string mixture_input(const std::string & extra, const std::string & reconstruction,
                          const std::string & chemistry, const std::string & type) {
    return "[run]\nn_steps = 20\ncfl = 0.25\n"
           "[mesh]\ntype = \"cartesian_tri\"\nNx = 24\nNy = 8\nLx = 1.0\nLy = 0.3\n"
           "[initialize]\ntype = \"analytical\"\np = \"x < 0.5 ? 1.0e5 : 1.0e4\"\nT = \"x < 0.5 ? 1000.0 : 300.0\"\n"
           "u = [\"0.0\", \"y * 100.0\"]\n"
           "X = { H2 = \"x < 0.5 ? 2 : 0\", O2 = \"x < 0.5 ? 1 : 0\", N2 = \"x < 0.5 ? 0 : 1\" }\n"
           "[[boundaries]]\nname = \"left\"\ntype = \"inlet_state\"\nu = [100.0, 0.0]\np = 1.0e5\nT = 1000.0\n"
           "X = { H2 = 2.0, O2 = 1.0 }\n"
           "[[boundaries]]\nname = \"right\"\ntype = \"outlet_extrapolation\"\n"
           "[[boundaries]]\nname = \"bottom\"\ntype = \"wall_adiabatic\"\n"
           "[[boundaries]]\nname = \"top\"\ntype = \"outlet_pressure\"\np = 3.0e4\n"
           "[numerics]\nriemann_solver = \"HLLC\"\n" + extra + "[numerics.face_reconstruction]\n" + reconstruction +
           "[physics]\ntype = \"" + type + "\"\ngas = \"mixture\"\nmechanism = \"" + source_dir() + "/mechanisms/h2o2.yaml\"\n"
           "[output]\ncheck_interval = 1000000\n" + chemistry;
}

const std::string EULER = "type = \"euler\"\n";
const std::string NS = "type = \"navier_stokes\"\nmu = 0.01\nPr = 0.72\n";

} // namespace

TEST(MPITest, HaloExchangeFillsEveryHaloCellFromItsOwner) {
    Solver solver;
    solver.init(parse_toml(box_input("cartesian_tri", "type = \"MUSCL\"\n", EULER,
                                     bcs("type = \"outlet_extrapolation\"\n", "type = \"outlet_extrapolation\"\n",
                                         "type = \"symmetry\"\n", "type = \"symmetry\"\n"), 1)));
    if (!solver.is_distributed()) GTEST_SKIP() << "needs more than one rank";
    const auto & dist = solver.get_distribution();
    const uint32_t n_local = solver.get_mesh()->n_cells;
    std::vector<bool> backends = {false};
    if (comm::nccl_available()) backends.push_back(true);
    for (const bool nccl : backends) {
        HaloExchange halo(dist, nccl);
        // Flow block alone, then with species, through the same exchange object
        for (const uint32_t n_species : {0u, 3u}) {
            State U("U", n_local, n_species);
            auto h_flow = Kokkos::create_mirror_view(U.flow);
            auto h_species = Kokkos::create_mirror_view(U.species);
            for (uint32_t c = 0; c < n_local; c++) {
                const bool owned = c < dist.n_owned;
                FOR_I_CONSERVATIVE h_flow(c, i) = static_cast<rtype>(owned ? static_cast<double>(dist.global_cell[c]) + 0.25 * i : -1.0);
                for (uint32_t k = 0; k < n_species; k++) h_species(c, k) = static_cast<rtype>(owned ? static_cast<double>(dist.global_cell[c]) + 0.125 * k : -1.0);
            }
            Kokkos::deep_copy(U.flow, h_flow);
            Kokkos::deep_copy(U.species, h_species);
            halo.exchange(U);
            Kokkos::deep_copy(h_flow, U.flow);
            Kokkos::deep_copy(h_species, U.species);
            for (uint32_t c = 0; c < n_local; c++) {
                FOR_I_CONSERVATIVE EXPECT_EQ(h_flow(c, i), static_cast<double>(dist.global_cell[c]) + 0.25 * i) << "local cell " << c;
                for (uint32_t k = 0; k < n_species; k++) {
                    EXPECT_EQ(h_species(c, k), static_cast<double>(dist.global_cell[c]) + 0.125 * k) << "local cell " << c;
                }
            }
        }
    }
    std::set<uint64_t> ids(dist.global_cell.begin(), dist.global_cell.end());
    EXPECT_EQ(ids.size(), dist.global_cell.size());
}

TEST(MPITest, FirstOrderMatchesSerial) {
    expect_matches_serial(box_input("cartesian_tri", "type = \"FO\"\n", EULER,
                                    bcs("type = \"outlet_extrapolation\"\n", "type = \"symmetry\"\n",
                                        "type = \"wall_adiabatic\"\n", "type = \"outlet_extrapolation\"\n"), 30));
}

TEST(MPITest, LowStorageIntegratorsAndErrorControlMatchSerial) {
    // The error is a maximum over all ranks' cells, so every rank count takes the same steps
    const std::string input = box_input("cartesian_tri", "type = \"MUSCL\"\n", EULER,
                                        bcs("type = \"outlet_extrapolation\"\n", "type = \"symmetry\"\n",
                                            "type = \"wall_adiabatic\"\n", "type = \"outlet_extrapolation\"\n"), 30);
    const std::string ssprk3 = "time_integrator = \"SSPRK3\"\n";
    for (const std::string numerics : {"time_integrator = \"SSPRK54\"\n", "time_integrator = \"CK45\"\n",
                                       "time_integrator = \"RDPK3Sp35\"\n[numerics.error_control]\ntolerance = 1e-4\n"}) {
        std::string s = input;
        s.replace(s.find(ssprk3), ssprk3.size(), numerics);
        expect_matches_serial(s);
    }
}

TEST(MPITest, GasMixtureMatchesSerialWithAndWithoutStepGraphs) {
    // Species and the temperature seeds of halo cells follow the same history
    // as their owners'; with TENO also the troubled cells' stencil choices and
    // the scalars' bound-preserving factors, and with double flux the frozen
    // thermodynamics of each step (of halo cells, after their owners'
    // chemistry); with chemistry each cell's reactor; with
    // transport the halo cells' coefficients and gradients; radiation is pointwise
    const std::array<std::string, 4> schemes[] = {{"", "type = \"MUSCL\"\n", "", "euler"},
                                                  {"", "type = \"TENO\"\norder = 3\n", "", "euler"},
                                                  {"double_flux = true\n", "type = \"MUSCL\"\n", "", "euler"},
                                                  {"", "type = \"MUSCL\"\n", "[chemistry]\n", "euler"},
                                                  {"", "type = \"MUSCL\"\n", "[chemistry]\n", "navier_stokes"},
                                                  {"double_flux = true\n", "type = \"MUSCL\"\n", "[chemistry]\n",
                                                   "navier_stokes"},
                                                  {"", "type = \"MUSCL\"\n", "[chemistry]\n[radiation]\n", "navier_stokes"},
                                                  {"", "type = \"MUSCL\"\n", "[chemistry]\ncoupling = \"simpler\"\n",
                                                   "navier_stokes"},
                                                  {"time_integrator = \"RDPK3Sp35\"\n"
                                                   "[numerics.error_control]\ntolerance = 1e-4\n",
                                                   "type = \"MUSCL\"\n", "", "navier_stokes"}};
    for (const auto & [extra, reconstruction, chemistry, type] : schemes) {
        expect_matches_serial_with_and_without_step_graphs(mixture_input(extra, reconstruction, chemistry, type));
    }
}

TEST(MPITest, ChemistryLoadBalancingMatchesSerialWithAndWithoutStepGraphs) {
    // The hot half of the channel reacts and the cold half does not, so ranks
    // integrate each other's cells; each cell's reactor gives the same bits
    // wherever it runs, also with fused half steps, explicit steps, the thickened flame's
    // multiplier of dt and SIMPLER's forcing. The capacities grow after the
    // first step, which records the step graph again
    const std::string balanced = "[chemistry]\nload_balance = true\n";
    const std::string tfles = "[les]\nmodel = \"vreman\"\n[les.combustion]\nmodel = \"tfles\"\ndelta_L = 2e-3\n"
                              "s_L = 2.0\nT_unburnt = 300.0\nT_burnt = 2400.0\n";
    const std::string explicit_step = "explicit_step = true\n", simpler = "coupling = \"simpler\"\n";
    auto input = [&](const std::string & chemistry, const std::string & type = "navier_stokes") {
        return mixture_input("", "type = \"MUSCL\"\n", balanced + chemistry, type);
    };
    const std::string inputs[] = {input("", "euler"),
                                  input("fuse_half_steps = true\n"),
                                  input(explicit_step),
                                  input("") + tfles,
                                  input(explicit_step) + tfles,
                                  input(simpler),
                                  input(simpler) + tfles,
                                  input(simpler + explicit_step) + tfles};
    for (const std::string & text : inputs) {
        const bool explicit_steps = text.find(explicit_step) != std::string::npos;
        expect_matches_serial_with_and_without_step_graphs(text, [&](const Solver & s) {
            if (s.is_distributed()) {
                EXPECT_GT(s.chemistry_cells_sent(), 0.0);
            }
            EXPECT_EQ(s.chemistry_explicit_steps() > 0.0, explicit_steps);
        });
    }
}

TEST(MPITest, ThermalDiffusionMatchesSerial) {
    // The halo cells' thermal diffusion coefficients follow their owners'
    std::string input = mixture_input("", "type = \"MUSCL\"\n", "[chemistry]\n", "navier_stokes");
    input.insert(input.find("[physics]\n") + 10, "soret = true\n");
    expect_matches_serial(input);
}

TEST(MPITest, MixtureWallsMatchSerial) {
    // Isothermal and heat-flux walls of a reacting mixture with thermal
    // diffusion, also with double flux
    std::string input = mixture_input("", "type = \"MUSCL\"\n", "[chemistry]\n", "navier_stokes");
    input.insert(input.find("[physics]\n") + 10, "soret = true\n");
    const std::string adiabatic = "type = \"wall_adiabatic\"\n";
    for (const std::string wall : {"type = \"wall_isothermal\"\nT = 500.0\nu = [10.0, 0.0]\n",
                                   "type = \"wall_heat_flux\"\nq = 1e6\n"}) {
        std::string walled = input;
        walled.replace(walled.find(adiabatic), adiabatic.size(), wall);
        expect_matches_serial(walled);
        walled.insert(walled.find("[numerics]\n") + 11, "double_flux = true\n");
        expect_matches_serial(walled);
    }
}

TEST(MPITest, MixtureReconstructionGradientsMatchSerial) {
    // Halo layer 1 reconstructs its own species polynomials and point gradients
    const std::string input =
        mixture_input("viscous_gradients = \"reconstruction\"\n", "type = \"TENO\"\norder = 5\n", "", "navier_stokes");
    expect_matches_serial(input);
    // And the LES models, from the same polynomials
    expect_matches_serial(input + "[les]\nmodel = \"wale\"\n");
}

TEST(MPITest, MUSCLMatchesSerial) {
    // Also MUSCL's rows: the outermost halo layer has none, since its missing faces would look like boundary
    // faces and give it rows, equal on the grid to its owners' but not bitwise, that its owners' cells could share
    expect_matches_serial(box_input("cartesian_tri", "type = \"MUSCL\"\n", EULER,
                                    bcs("type = \"outlet_extrapolation\"\n", "type = \"symmetry\"\n",
                                        "type = \"wall_adiabatic\"\n", "type = \"outlet_extrapolation\"\n"), 30));
}

TEST(MPITest, FusedMUSCLMatchesSerial) {
    // Large meshes reconstruct in one kernel per cell, over every local cell: the halo cells past layer 1 fill
    // the outer sides of layer 1's faces but have faces without face states. Mixtures take that path every stage
    struct Fused {
        const uint32_t saved = MUSCL::fused_cells;
        Fused() { MUSCL::fused_cells = 1; }
        ~Fused() { MUSCL::fused_cells = saved; }
    } fused;
    expect_matches_serial(box_input("cartesian_tri", "type = \"MUSCL\"\n", EULER,
                                    bcs("type = \"outlet_extrapolation\"\n", "type = \"symmetry\"\n",
                                        "type = \"wall_adiabatic\"\n", "type = \"outlet_extrapolation\"\n"), 10));
    expect_matches_serial(mixture_input("", "type = \"MUSCL\"\n", "", "euler"));
}

TEST(MPITest, TENOOnQuadsMatchesSerial) {
    // Stencils reach several layers into neighboring ranks and mirror across
    // physical boundaries, never across partition faces
    expect_matches_serial(box_input("cartesian", "type = \"TENO\"\norder = 5\n", EULER,
                                    bcs("type = \"outlet_extrapolation\"\n", "type = \"symmetry\"\n",
                                        "type = \"symmetry\"\n", "type = \"outlet_extrapolation\"\n"), 20));
}

TEST(MPITest, ReconstructionGradientsAtWallsAndSymmetryPlanesMatchSerial) {
    // Wall fits read cells of the stencil that may be halo cells, and walls and symmetry planes take the
    // polynomial gradients of their cells
    for (const std::string mesh : {"cartesian", "cartesian_tri"}) {
        std::string input = box_input(mesh, "type = \"TENO\"\norder = 5\n", NS,
                                      bcs("type = \"outlet_extrapolation\"\n", "type = \"symmetry\"\n",
                                          "type = \"wall_adiabatic\"\nu = [0.2, 0.0]\n",
                                          "type = \"wall_isothermal\"\nT = 1.2\n"), 10);
        input.insert(input.find("[numerics]\n") + 11, "viscous_gradients = \"reconstruction\"\n");
        expect_matches_serial(input);
    }
}

TEST(MPITest, AxisymmetricReconstructionGradientsMatchSerial) {
    // r-weighted face points and the hoop stress at the face points, with wall fits on the top wall
    for (const std::string mesh : {"cartesian", "cartesian_tri"}) {
        std::string input = box_input(mesh, "type = \"TENO\"\norder = 5\n", NS + "axisymmetric = true\n",
                                      bcs("type = \"outlet_extrapolation\"\n", "type = \"outlet_extrapolation\"\n",
                                          "type = \"wall_isothermal\"\nT = 1.2\n", "type = \"symmetry\"\n"), 10);
        input.insert(input.find("[numerics]\n") + 11, "viscous_gradients = \"reconstruction\"\n");
        expect_matches_serial(input);
    }
}

TEST(MPITest, TENOOnTrianglesMatchesSerial) {
    expect_matches_serial(box_input("cartesian_tri", "type = \"TENO\"\norder = 4\n", EULER,
                                    bcs("type = \"outlet_extrapolation\"\n", "type = \"symmetry\"\n",
                                        "type = \"wall_adiabatic\"\n", "type = \"outlet_extrapolation\"\n"), 15));
}

TEST(MPITest, TENOSigmaOfTheStartSnapshotMatchesSerial) {
    // No stage has run at the start: its output has no troubled-cell measure on any rank count
    const std::string input = box_input("cartesian_tri", "type = \"TENO\"\norder = 5\nbound_preserving = true\n", EULER,
                                        bcs("type = \"outlet_extrapolation\"\n", "type = \"symmetry\"\n",
                                            "type = \"wall_adiabatic\"\n", "type = \"outlet_extrapolation\"\n"), 4);
    auto start_sigma = [&](const bool distributed) {
        Input text = parse_toml(input);
        text["mesh"]["cell_order"] = distributed ? "hilbert" : "input";
        Solver solver;
        solver.set_distributed(distributed);
        std::vector<Data> sigma;
        solver.set_output_data([&](const Mesh &, std::vector<Data> & data) {
            for (const Data & d : data) {
                if (d.name() == "TENO_SIGMA") sigma.push_back(d);
            }
        });
        solver.init(text);
        solver.start_run();
        solver.copy_device_to_host();
        EXPECT_EQ(sigma.size(), 1u);
        const Mesh & mesh = *solver.get_mesh();
        const uint32_t n_owned = mesh.n_owned();
        std::vector<double> by_global(distributed ? comm::allreduce(uint64_t(n_owned), comm::Op::SUM) : n_owned, 0.0);
        for (uint32_t c = 0; c < n_owned; c++) {
            const uint64_t g = solver.is_distributed() ? solver.get_distribution().global_cell[c] : mesh.h_global_cell(c);
            by_global[g] = static_cast<double>(sigma[0][c]);
        }
        solver.finish_run();
        if (distributed) comm::allreduce(std::span<double>(by_global), comm::Op::SUM);
        return by_global;
    };
    const std::vector<double> serial = start_sigma(false), ranks = start_sigma(true);
    EXPECT_EQ(ranks, serial) << "on " << comm::size() << " ranks";
}

TEST(MPITest, StreamsWaitForEachOtherWhenOneRunsLate) {
#ifndef KOKKOS_ENABLE_CUDA
    GTEST_SKIP() << "other backends fence instead of enqueuing waits";
#else
    // The halo exchange, the early cells' reconstruction and the face exchange run on their own streams. With
    // every stream held back after each wait, the reconstruction and the fluxes read nothing a wait does not order
    struct Delay {
        Delay() { comm::set_wait_delay(uint64_t(1) << 18); }
        ~Delay() { comm::set_wait_delay(0); }
    } delay;
    const std::string sides = bcs("type = \"outlet_extrapolation\"\n", "type = \"symmetry\"\n",
                                  "type = \"wall_adiabatic\"\n", "type = \"outlet_extrapolation\"\n");
    expect_matches_serial_with_and_without_step_graphs(box_input("cartesian", "type = \"TENO\"\norder = 3\n", NS, sides, 8));
    expect_matches_serial_with_and_without_step_graphs(box_input("cartesian_tri", "type = \"MUSCL\"\n", EULER, sides, 8));
    expect_matches_serial_with_and_without_step_graphs(
        mixture_input("", "type = \"TENO\"\norder = 3\n", "", "navier_stokes"));
#endif
}

namespace {

/**
 * @brief Gmsh file of nx x ny quadrilaterals of [0, 1] x [0, ly], clustered
 *        toward x = 0 and x = 1 alike, with zones left/right/bottom/top; the
 *        interior nodes move by up to 1e-13 of a cell, far below the stencil
 *        shapes' grid, so that cells of one shape have fits that differ at
 *        round-off.
 */
std::string clustered_quads(const uint32_t nx, const uint32_t ny, const double ly) {
    std::mt19937 rng(3);
    std::uniform_real_distribution<double> jitter(-1e-13, 1e-13);
    auto id = [&](uint32_t i, uint32_t j) { return std::to_string(j * (nx + 1) + i + 1); };
    std::ostringstream s;
    s << "$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$PhysicalNames\n4\n"
      << "1 1 \"bottom\"\n1 2 \"right\"\n1 3 \"top\"\n1 4 \"left\"\n$EndPhysicalNames\n"
      << "$Nodes\n" << (nx + 1) * (ny + 1) << "\n";
    s.precision(17);
    for (uint32_t j = 0; j <= ny; j++) {
        for (uint32_t i = 0; i <= nx; i++) {
            double x = 0.5 + 0.5 * std::tanh(1.2 * (2.0 * i / nx - 1.0)) / std::tanh(1.2), y = ly * j / ny;
            if (i > 0 && i < nx && j > 0 && j < ny) {
                x += jitter(rng) / nx;
                y += jitter(rng) * ly / ny;
            }
            s << id(i, j) << " " << x << " " << y << " 0\n";
        }
    }
    std::vector<std::string> elements;
    for (uint32_t i = 0; i < nx; i++) {
        elements.push_back("1 2 1 1 " + id(i, 0) + " " + id(i + 1, 0));
        elements.push_back("1 2 3 3 " + id(i + 1, ny) + " " + id(i, ny));
    }
    for (uint32_t j = 0; j < ny; j++) {
        elements.push_back("1 2 4 4 " + id(0, j + 1) + " " + id(0, j));
        elements.push_back("1 2 2 2 " + id(nx, j) + " " + id(nx, j + 1));
    }
    for (uint32_t j = 0; j < ny; j++) {
        for (uint32_t i = 0; i < nx; i++) {
            elements.push_back("3 2 0 1 " + id(i, j) + " " + id(i + 1, j) + " " + id(i + 1, j + 1) + " " + id(i, j + 1));
        }
    }
    s << "$EndNodes\n$Elements\n" << elements.size() << "\n";
    for (size_t k = 0; k < elements.size(); k++) s << k + 1 << " " << elements[k] << "\n";
    s << "$EndElements\n";
    return s.str();
}

} // namespace

TEST(MPITest, TENOStencilShapesAtWallsAndInHalosMatchSerial) {
    // Order 3: each cell takes the fit of its stencil shape's cell with the lowest
    // global id, which differs from its own fit at round-off, so every rank must
    // give a cell the same shape and tables, halo cells included (gas mixtures
    // reconstruct halo layer 1 locally). Each column and its mirror image have a
    // shape of their own: on 3 ranks the first rank's halo column has a shape
    // that the rank owns no cell of
    const std::string teno3 = "type = \"TENO\"\norder = 3\n";
    auto on_file = [](std::string input, const std::string & mesh, const std::string & file) {
        return input.replace(input.find(mesh), mesh.size(), "type = \"file\"\nfilename = \"" + file + "\"\n");
    };
    expect_matches_serial(on_file(box_input("cartesian", teno3, EULER,
                                            bcs("type = \"wall_adiabatic\"\n", "type = \"symmetry\"\n",
                                                "type = \"wall_adiabatic\"\n", "type = \"outlet_extrapolation\"\n"), 15),
                                  "type = \"cartesian\"\nNx = 24\nNy = 18\nLx = 1.0\nLy = 0.8\n",
                                  write_temp_shared("mallard_mpi_clustered.msh", clustered_quads(24, 18, 0.8))));
    expect_matches_serial(on_file(mixture_input("", teno3, "", "euler"),
                                  "type = \"cartesian_tri\"\nNx = 24\nNy = 8\nLx = 1.0\nLy = 0.3\n",
                                  write_temp_shared("mallard_mpi_clustered_strip.msh", clustered_quads(24, 24, 0.3))));
}

TEST(MPITest, DroppingTheUnreadHaloKeepsTheFacesImagesMirrorAcrossAndChangesNoBit) {
    // On 3 ranks the cylinder wall's stencils mirror cells across wall faces of halo cells no stencil reads
    if (comm::size() == 1) GTEST_SKIP() << "needs several ranks";
    const Input input = example_under_preset({"cylinder/input.toml", "high_order", 2, "",
                                              {{{"inlet", "farfield"}, {"outlet", "farfield"}, {"walls", "farfield"},
                                                {"cylinder", "cylinder"}}}, ""}, 3, 16);
    std::vector<double> states[2];
    uint32_t n_cells[2];
    for (const bool keep : {true, false}) {
        Solver solver;
        solver.set_keep_unread_halo(keep);
        solver.init(input);
        solver.run();
        solver.copy_device_to_host();
        n_cells[keep] = solver.get_mesh()->n_cells;
        for (uint32_t c = 0; c < solver.get_mesh()->n_owned(); c++) {
            for (size_t i = 0; i < solver.h_conservatives.extent(1); i++) {
                states[keep].push_back(double(solver.h_conservatives(c, i)));
            }
        }
    }
    EXPECT_GT(comm::allreduce(uint64_t(n_cells[true] - n_cells[false]), comm::Op::SUM), 0u);
    EXPECT_EQ(states[false], states[true]);
}

TEST(MPITest, TENOStencilShapeKeysOfReconstructedHaloCellsAreTheirOwnersKeys) {
    // A gas mixture reconstructs halo layer 1: each rank must give every cell it
    // reconstructs its owner's key, or none where the owner has none, halo cells
    // whose key the rank owns no cell of included
    if (comm::size() == 1) GTEST_SKIP() << "needs several ranks";
    const uint32_t nx = 24, ny = 24;
    const double ly = 0.3;
    std::string input = mixture_input("", "type = \"TENO\"\norder = 3\n", "", "euler");
    const std::string grid = "type = \"cartesian_tri\"\nNx = 24\nNy = 8\nLx = 1.0\nLy = 0.3\n";
    input.replace(input.find(grid), grid.size(),
                  "type = \"file\"\nfilename = \"" +
                      write_temp_shared("mallard_mpi_clustered_keys.msh", clustered_quads(nx, ny, ly)) + "\"\n");
    Solver solver;
    // The keys are those of the halo the setup searched, before the cells no stencil reads are dropped
    solver.set_keep_unread_halo(true);
    solver.init(parse_toml(input));
    const auto mesh = solver.get_mesh();
    const uint32_t n = mesh->n_reconstructed(), n_owned = mesh->n_owned();
    ASSERT_GT(n, n_owned);
    // The solver releases the device's node views after the setup
    auto restore = [](auto & device, const auto & host) {
        device = std::remove_reference_t<decltype(device)>("restored", host.extent(0));
        Kokkos::deep_copy(device, host);
    };
    restore(mesh->node_coords, mesh->h_node_coords);
    restore(mesh->nodes_of_cell, mesh->h_nodes_of_cell);
    restore(mesh->offsets_nodes_of_cell, mesh->h_offsets_nodes_of_cell);
    const BoundaryData bd = make_uniform_boundaries(*mesh, BoundaryType::SYMMETRY, 1.4_r);
    const std::vector<teno::ShapeKey> keys = teno::ShapeKeys(*mesh, bd, 18, 10, 256).keys(n);
    std::set<std::pair<uint64_t, uint64_t>> owned_keys;
    for (uint32_t c = 0; c < n_owned; c++) owned_keys.insert({keys[c].hash, keys[c].check});
    // (global id, owned, hash, check, column, row) of each reconstructed cell; the
    // columns invert clustered_quads' clustering
    std::vector<uint64_t> local;
    uint64_t halo_only = 0;
    for (uint32_t c = 0; c < n; c++) {
        const double x = double(mesh->h_cell_coords(c, 0)), y = double(mesh->h_cell_coords(c, 1));
        const double i = 0.5 * nx * (std::atanh((2.0 * x - 1.0) * std::tanh(1.2)) / 1.2 + 1.0);
        local.insert(local.end(), {mesh->h_global_cell(c), uint64_t(c < n_owned), keys[c].hash, keys[c].check,
                                   uint64_t(std::floor(i)), uint64_t(std::floor(y / ly * ny))});
        if (c >= n_owned && keys[c] && !owned_keys.count({keys[c].hash, keys[c].check})) halo_only++;
    }
    EXPECT_GT(comm::allreduce(halo_only, comm::Op::SUM), 0u) << "no halo cell has a key its rank owns no cell of";
    const std::vector<uint64_t> all = comm::allgatherv(local);
    std::map<uint64_t, std::pair<uint64_t, uint64_t>> owner_key;
    for (size_t k = 0; k < all.size(); k += 6) {
        if (all[k + 1]) owner_key[all[k]] = {all[k + 2], all[k + 3]};
    }
    ASSERT_EQ(owner_key.size(), size_t(nx) * ny);
    // Away from the walls, the cells of a column have one shape
    std::map<uint64_t, std::set<std::pair<uint64_t, uint64_t>>> column_keys;
    for (size_t k = 0; k < all.size(); k += 6) {
        EXPECT_EQ(std::make_pair(all[k + 2], all[k + 3]), owner_key.at(all[k]))
            << "cell " << all[k] << (all[k + 1] ? ", owned" : ", in a halo");
        if (all[k + 5] >= 8 && all[k + 5] < ny - 8) column_keys[all[k + 4]].insert({all[k + 2], all[k + 3]});
    }
    EXPECT_EQ(column_keys.size(), size_t(nx));
    for (const auto & [column, set] : column_keys) {
        EXPECT_EQ(set.size(), 1u) << "column " << column;
        EXPECT_NE(set.begin()->first, 0u) << "column " << column;
    }
}

namespace {

/**
 * @brief Periodic faces whose cells are on different ranks, summed over the
 *        ranks: halo cells reached across a seam.
 */
uint64_t seam_faces_cut_by_partition(const std::string & input) {
    Solver solver;
    solver.init(parse_toml(input));
    const auto mesh = solver.get_mesh();
    uint64_t n = 0;
    for (uint32_t f = 0; f < mesh->n_faces; f++) {
        const int32_t c0 = mesh->h_cells_of_face(f, 0), c1 = mesh->h_cells_of_face(f, 1);
        if (c1 < 0 || mesh->h_face_shift(f) == 0) continue;
        n += (uint32_t(c0) < mesh->n_owned()) != (uint32_t(c1) < mesh->n_owned());
    }
    return comm::allreduce(n, comm::Op::SUM);
}

std::string periodic_box(const std::string & mesh, const std::string & recon, const std::string & physics,
                         const std::string & dirs, const std::string & boundaries, uint32_t n_steps) {
    std::string input = box_input(mesh, recon, physics, boundaries, n_steps);
    // A Hilbert partition always cuts the seams; a graph partition of a torus need not
    const std::string anchor = "Ly = 0.8\n";
    return input.replace(input.find(anchor), anchor.size(), anchor + periodic_sides(dirs)) +
           "[parallel]\npartitioner = \"hilbert\"\n";
}

} // namespace

TEST(MPITest, PeriodicRunsMatchSerialAcrossSeamsCutByThePartition) {
    // Stencils and halos wrap across the seams, and the partition cuts them
    const std::string none = "";
    const std::string walls = "[[boundaries]]\nname = \"top\"\ntype = \"symmetry\"\n"
                              "[[boundaries]]\nname = \"bottom\"\ntype = \"wall_adiabatic\"\n";
    const std::string teno = periodic_box("cartesian", "type = \"TENO\"\norder = 5\n", EULER, "[\"x\", \"y\"]", none, 15);
    if (comm::size() > 1) {
        EXPECT_GT(seam_faces_cut_by_partition(teno), 0u);
    }
    expect_matches_serial(teno);
    expect_matches_serial(periodic_box("cartesian_tri", "type = \"TENO\"\norder = 4\n", EULER, "[\"x\"]", walls, 10));
    expect_matches_serial(periodic_box("cartesian_tri", "type = \"MUSCL\"\n", NS, "[\"x\", \"y\"]", none, 20));
}

TEST(MPITest, PeriodicZonePairsOfAGmshMeshMatchSerial) {
    const std::string file = write_temp_shared("mallard_mpi_periodic.msh", jittered_mixed_mesh(16));
    std::string input = box_input("cartesian", "type = \"TENO\"\norder = 4\n", EULER, "", 12);
    const std::string generated = "type = \"cartesian\"\nNx = 24\nNy = 18\nLx = 1.0\nLy = 0.8\n";
    input.replace(input.find(generated), generated.size(), "type = \"file\"\nfilename = \"" + file + "\"\n");
    input += "[[periodic]]\nzones = [\"left\", \"right\"]\ntranslation = [1.0, 0.0]\n"
             "[[periodic]]\nzones = [\"bottom\", \"top\"]\ntranslation = [0.0, 1.0]\n"
             "[parallel]\npartitioner = \"hilbert\"\n";
    if (comm::size() > 1) {
        EXPECT_GT(seam_faces_cut_by_partition(input), 0u);
    }
    expect_matches_serial(input);
    comm::barrier();
}

TEST(MPITest, RenumberedMeshesMatchSerialWithEveryPartitioner) {
    // Global ids in random order carry no locality: partitions, halos and the
    // global orders of faces and stencils must not lean on them
    const RenumberedMesh mesh = renumbered_gmsh(jittered_box(MeshType::CARTESIAN_TRI, {24, 18}, {1.0, 0.8}), 2026);
    const std::string file = write_temp_shared("mallard_mpi_renumbered.msh", mesh.gmsh);
    std::string input = box_input("cartesian_tri", "type = \"TENO\"\norder = 4\n", EULER,
                                  bcs("type = \"outlet_extrapolation\"\n", "type = \"symmetry\"\n",
                                      "type = \"wall_adiabatic\"\n", "type = \"outlet_extrapolation\"\n"), 10);
    const std::string generated = "type = \"cartesian_tri\"\nNx = 24\nNy = 18\nLx = 1.0\nLy = 0.8\n";
    input.replace(input.find(generated), generated.size(), "type = \"file\"\nfilename = \"" + file + "\"\n");
    for (const std::string partitioner : {"hilbert", "multijagged", "graph"}) {
        if (partitioner == "graph" && !have_graph_partitioner()) continue;
        expect_matches_serial(input + "[parallel]\npartitioner = \"" + partitioner + "\"\n");
    }
    comm::barrier();
}

TEST(MPITest, NavierStokesWithBoundaryConditionsMatchesSerial) {
    expect_matches_serial(box_input(
        "cartesian", "type = \"MUSCL\"\n", NS,
        bcs("type = \"dirichlet\"\nrho = \"1.0\"\nu = [\"0.3\", \"0.0\"]\np = \"1.0 + 0.1 * sin(6 * y) * sin(20 * t)\"\n",
            "type = \"outlet_pressure\"\naverage = true\np = 1.0\n",
            "type = \"wall_isothermal\"\nT = 1.2\nu = [0.1, 0.0]\n",
            "type = \"wall_adiabatic\"\n"),
        25));
}

TEST(MPITest, OutletAndSourceAveragesMatchSerialWithAndWithoutStepGraphs) {
    // Average-pressure outlets and sources of domain averages sum over the
    // ranks in fixed point on the device, with NCCL inside the step's CUDA
    // graph or with MPI through the host: the same sums in every case
    const std::string outlet = box_input(
        "cartesian", "type = \"MUSCL\"\n", NS,
        bcs("type = \"dirichlet\"\nrho = \"1.0\"\nu = [\"0.3\", \"0.0\"]\np = \"1.0\"\n",
            "type = \"outlet_pressure\"\naverage = true\np = \"1.0 + 0.05 * sin(20 * t)\"\n",
            "type = \"wall_adiabatic\"\n", "type = \"outlet_pressure\"\naverage = true\np = 0.95\n"),
        25);
    const std::string forcing = box_input("cartesian_tri", "type = \"MUSCL\"\n", EULER,
                                          bcs("type = \"symmetry\"\n", "type = \"symmetry\"\n", "type = \"symmetry\"\n",
                                              "type = \"symmetry\"\n"),
                                          25) +
                                "[[sources]]\nrhou = [\"(1 - mean_ke / mean_rho) * rho * u_x\", \"0\"]\n"
                                "rhoE = \"(1 - mean_ke / mean_rho) * rho * u_x^2\"\n";
    for (const std::string & input : {outlet, forcing}) expect_matches_serial_with_and_without_step_graphs(input);
}

TEST(MPITest, LargeEddySimulationMatchesSerialWithAndWithoutStepGraphs) {
    // The eddy viscosity and the dynamic constant (an exact sum over the ranks) stay on the device, with the
    // boundary states at the step's time: the step graph takes LES, with a time-dependent inlet too
    std::string input = box_input("cartesian_tri", "type = \"MUSCL\"\n", NS,
                                  bcs("type = \"dirichlet\"\nrho = \"1.0\"\nu = [\"0.3 + 0.1 * sin(30 * t)\", \"0.0\"]\n"
                                      "p = \"1.0\"\n",
                                      "type = \"outlet_pressure\"\np = 1.0\n", "type = \"wall_isothermal\"\nT = 1.2\n",
                                      "type = \"wall_adiabatic\"\n"),
                                  25);
    const std::string u = "u = [\"0.3\", \"-0.1\"]\n";
    input.replace(input.find(u), u.size(), "u = [\"0.3 + 0.4 * sin(9 * y)\", \"-0.1 + 0.3 * sin(7 * x + 2 * y)\"]\n");
    expect_matches_serial_with_and_without_step_graphs(input + "[les]\nmodel = \"wale\"\n");
    expect_matches_serial_with_and_without_step_graphs(input + "[les]\nmodel = \"smagorinsky\"\ndynamic = true\n");
    std::string teno = input;
    const std::string muscl = "type = \"MUSCL\"\n";
    teno.replace(teno.find(muscl), muscl.size(), "type = \"TENO\"\norder = 3\n");
    expect_matches_serial_with_and_without_step_graphs(teno + "[les]\nmodel = \"vreman\"\ndynamic = true\n"
                                                              "gradients = \"reconstruction\"\n");
    // Viscous gradients of the reconstruction: the models' too, with the walls' fits
    std::string polynomial = input;
    polynomial.replace(polynomial.find(muscl), muscl.size(), "type = \"TENO\"\norder = 5\n");
    polynomial.insert(polynomial.find("[numerics]\n") + 11, "viscous_gradients = \"reconstruction\"\n");
    expect_matches_serial_with_and_without_step_graphs(polynomial + "[les]\nmodel = \"wale\"\ndynamic = true\n");
}

TEST(MPITest, StepReductionsKernelByKernelMatchSerial) {
    // Steps without the CUDA graph reduce over the ranks with NCCL (or MPI) on
    // the device: the time step and the run-control requests, the step error,
    // the dynamic LES constant, the dynamic TFLES efficiency, the chemistry
    // loads and failures, and check_nan's count
    auto graphs_off = [](std::string text) { return text.insert(text.find("[run]\n") + 6, "cuda_graphs = false\n"); };
    std::string controlled = box_input("cartesian_tri", "type = \"MUSCL\"\n", EULER,
                                       bcs("type = \"outlet_extrapolation\"\n", "type = \"symmetry\"\n",
                                           "type = \"wall_adiabatic\"\n", "type = \"outlet_extrapolation\"\n"),
                                       25);
    const std::string ssprk3 = "time_integrator = \"SSPRK3\"\n";
    controlled.replace(controlled.find(ssprk3), ssprk3.size(),
                       "time_integrator = \"RDPK3Sp35\"\ncheck_nan = true\n[numerics.error_control]\ntolerance = 1e-4\n");
    std::string dynamic = box_input("cartesian_tri", "type = \"MUSCL\"\n", NS,
                                    bcs("type = \"outlet_extrapolation\"\n", "type = \"outlet_pressure\"\np = 1.0\n",
                                        "type = \"wall_isothermal\"\nT = 1.2\n", "type = \"wall_adiabatic\"\n"),
                                    25);
    const std::string u = "u = [\"0.3\", \"-0.1\"]\n";
    dynamic.replace(dynamic.find(u), u.size(), "u = [\"0.3 + 0.4 * sin(9 * y)\", \"-0.1 + 0.3 * sin(7 * x + 2 * y)\"]\n");
    dynamic += "[les]\nmodel = \"smagorinsky\"\ndynamic = true\n";
    const std::string combustion = "[les]\nmodel = \"vreman\"\n[les.combustion]\n";
    const std::string tfles = combustion + "model = \"tfles\"\ndelta_L = 2e-3\ns_L = 2.0\nT_unburnt = 300.0\n"
                                           "T_burnt = 2400.0\n";
    const std::string chemistry = "[chemistry]\nload_balance = true\n";
    expect_matches_serial(graphs_off(controlled));
    expect_matches_serial(graphs_off(dynamic), [](const Solver & s) { EXPECT_NE(s.les_dynamic_ratio(), 0.0); });
    expect_matches_serial(graphs_off(mixture_input("", "type = \"MUSCL\"\n", chemistry, "navier_stokes") + tfles),
                          [](const Solver & s) { EXPECT_GT(s.tfles_beta(), 0.0); });
    expect_matches_serial(graphs_off(mixture_input("", "type = \"MUSCL\"\n", chemistry, "navier_stokes") + combustion +
                                     "model = \"pasr\"\n"));
    expect_matches_serial(graphs_off(mixture_input("", "type = \"MUSCL\"\n", chemistry, "euler")),
                          [](const Solver & s) {
                              if (s.is_distributed()) {
                                  EXPECT_GT(s.chemistry_cells_sent(), 0.0);
                              }
                          });
}

TEST(MPITest, IntegralsOfAnUndistributedSolverAreThoseOfItsOwnMesh) {
    // A serial reference on every rank integrates its whole mesh once, not once per rank
    const std::string input = box_input("cartesian_tri", "type = \"MUSCL\"\n", NS,
                                        bcs("type = \"outlet_extrapolation\"\n", "type = \"outlet_extrapolation\"\n",
                                            "type = \"wall_adiabatic\"\n", "type = \"wall_adiabatic\"\n"),
                                        3);
    Solver distributed, serial;
    serial.set_distributed(false);
    distributed.init(parse_toml(input));
    serial.init(parse_toml(input));
    distributed.run();
    serial.run();
    auto expect_close = [](double a, double b, const char * what) {
        EXPECT_NEAR(a, b, precision_tol<double>(1e-12, 1e-5) * std::abs(b)) << what;
    };
    const auto U = serial.integrate_conservatives(), U_ref = distributed.integrate_conservatives();
    FOR_I_CONSERVATIVE expect_close(double(U[i]), double(U_ref[i]), "integrate_conservatives");
    expect_close(double(serial.integrate_flow_statistics()[0]), double(distributed.integrate_flow_statistics()[0]),
                 "integrate_flow_statistics");
    expect_close(double(serial.kinetic_energy_budget().convective),
                 double(distributed.kinetic_energy_budget().convective), "kinetic_energy_budget");
}

TEST(MPITest, InletsMatchSerial) {
    expect_matches_serial(box_input("cartesian_tri", "type = \"TENO\"\norder = 4\n", EULER,
                                    bcs("type = \"inlet_stagnation\"\np0 = 1.5\nT0 = 1.1\ndirection = [1.0, 0.3]\n",
                                        "type = \"outlet_pressure\"\np = 1.0\n", "type = \"symmetry\"\n",
                                        "type = \"wall_adiabatic\"\n"),
                                    25));
    // Conditions of x, y and t evaluated per face at the stage times
    expect_matches_serial(box_input("cartesian_tri", "type = \"MUSCL\"\n", NS,
                                    bcs("type = \"inlet_state\"\nu = [\"0.3 + 0.1 * sin(30 * t)\", \"0.05 * y\"]\np = 1.0\n"
                                        "T = \"1 + 0.1 * cos(20 * t)\"\n",
                                        "type = \"outlet_pressure\"\np = 1.0\n", "type = \"symmetry\"\n",
                                        "type = \"wall_adiabatic\"\nu = [\"0.2 * sin(10 * t)\", \"0\"]\n"),
                                    25));
    // The total mass flow is divided among the faces by an area integral over all ranks
    expect_matches_serial(box_input("cartesian_tri", "type = \"MUSCL\"\n", EULER,
                                    bcs("type = \"inlet_mass_flow\"\nmdot = 0.5\nprofile = \"1 + y\"\nT = 1.0\n",
                                        "type = \"outlet_pressure\"\np = 1.0\n", "type = \"symmetry\"\n",
                                        "type = \"wall_adiabatic\"\n"),
                                    25));
    // mdot and profile of t: every rank integrates the profile over all the inlet's faces at every stage
    expect_matches_serial(box_input("cartesian_tri", "type = \"MUSCL\"\n", EULER,
                                    bcs("type = \"inlet_mass_flow\"\nmdot = \"0.5 * (1 + 0.3 * sin(60 * t))\"\n"
                                        "profile = \"1 + y * (1 + sin(40 * t))\"\n"
                                        "T = 1.0\n",
                                        "type = \"outlet_pressure\"\np = 1.0\n", "type = \"symmetry\"\n",
                                        "type = \"wall_adiabatic\"\n"),
                                    25));
    // Directions of x, y and t, per face and per stage, at an inlet and a moving wall
    expect_matches_serial(box_input("cartesian_tri", "type = \"MUSCL\"\n", NS,
                                    bcs("type = \"inlet_stagnation\"\np0 = 1.5\nT0 = 1.1\n"
                                        "direction = [1.0, \"0.3 * y * (1 + sin(30 * t))\"]\n",
                                        "type = \"outlet_pressure\"\np = 1.0\n", "type = \"symmetry\"\n",
                                        "type = \"wall_adiabatic\"\nu = 0.2\ndirection = [\"cos(10 * t)\", \"0\"]\n"),
                                    25));
}

TEST(MPITest, LargeEddySimulationMatchesSerial) {
    // Eddy viscosity of halo cells from their own gradients, as their owners'
    for (const char * model : {"wale", "vreman"}) {
        std::string input = box_input(
            "cartesian_tri", "type = \"MUSCL\"\n", NS,
            bcs("type = \"outlet_extrapolation\"\n", "type = \"outlet_pressure\"\np = 1.0\n", "type = \"wall_isothermal\"\nT = 1.2\n",
                "type = \"wall_adiabatic\"\n"),
            25);
        const std::string u = "u = [\"0.3\", \"-0.1\"]\n";
        input.replace(input.find(u), u.size(), "u = [\"0.3 + 0.4 * sin(9 * y)\", \"-0.1 + 0.3 * sin(7 * x + 2 * y)\"]\n");
        expect_matches_serial(input + "[les]\nmodel = \"" + model + "\"\nC = 1.0\n");
    }
    expect_matches_serial(mixture_input("", "type = \"MUSCL\"\n", "", "navier_stokes") + "[les]\nmodel = \"vreman\"\n");
    // Only owned cells have central polynomials: the halo cells take their owners' gradients by exchange
    const std::string polynomial = "gradients = \"reconstruction\"\n";
    std::string input = box_input("cartesian_tri", "type = \"TENO\"\norder = 3\n", NS,
                                  bcs("type = \"outlet_extrapolation\"\n", "type = \"outlet_pressure\"\np = 1.0\n",
                                      "type = \"wall_isothermal\"\nT = 1.2\n", "type = \"wall_adiabatic\"\n"),
                                  25);
    const std::string u = "u = [\"0.3\", \"-0.1\"]\n";
    input.replace(input.find(u), u.size(), "u = [\"0.3 + 0.4 * sin(9 * y)\", \"-0.1 + 0.3 * sin(7 * x + 2 * y)\"]\n");
    expect_matches_serial(input + "[les]\nmodel = \"wale\"\nC = 1.0\n" + polynomial);
    expect_matches_serial(mixture_input("", "type = \"TENO\"\norder = 3\n", "", "navier_stokes") +
                          "[les]\nmodel = \"vreman\"\n" + polynomial);
}

TEST(MPITest, ThickenedFlameMatchesSerial) {
    // The dynamic efficiency's test filter passes exchange the filtered field and its exponent is an exact
    // domain sum; Charlette's efficiency exchanges the vorticity; the flame fields are exchanged once per step
    const std::string flame = "[les]\nmodel = \"vreman\"\n[les.combustion]\nmodel = \"tfles\"\ndelta_L = 2e-3\n"
                              "s_L = 2.0\nT_unburnt = 300.0\nT_burnt = 2400.0\n";
    for (const std::string coupling : {"strang", "simpler"}) {
        expect_matches_serial(mixture_input("", "type = \"MUSCL\"\n", "[chemistry]\ncoupling = \"" + coupling + "\"\n",
                                            "navier_stokes") + flame,
                              [](const Solver & s) { EXPECT_GT(s.tfles_beta(), 0.0); });
    }
    expect_matches_serial(mixture_input("", "type = \"MUSCL\"\n", "[chemistry]\n", "navier_stokes") + flame +
                          "efficiency = \"charlette\"\n");
}

TEST(MPITest, ReactionSensorMatchesSerialWithAndWithoutStepGraphs) {
    // The consumption rates, the mixture fraction and the flame table are local; the sensor's filter passes exchange
    // the filtered field. The table's small omega_max lets the slow reactions of the hot H2/O2 half fire the sensor,
    // the N2 half not
    const std::string table = (rank_scratch_dir() / "flames.csv").string();
    std::ofstream(table) << "Z,s_L,delta_L,omega_max\n0,2,0.001,0.001\n1,2,0.001,0.001\n";
    const std::string flame = "[les]\nmodel = \"vreman\"\n[les.combustion]\nmodel = \"tfles\"\nsensor = \"reaction\"\n"
                              "flame_table = \"" + table + "\"\n"
                              "fuel = {X = {H2 = 1.0}}\noxidizer = {X = {O2 = 1.0}}\nefficiency_max = 1.5\n";
    expect_matches_serial_with_and_without_step_graphs(
        mixture_input("", "type = \"MUSCL\"\n", "[chemistry]\n", "navier_stokes") + flame, [](const Solver & s) {
            const auto & fields = s.get_tfles_fields();
            uint32_t thickened = 0;
            for (uint32_t c = 0; c < s.get_mesh()->n_owned(); c++) thickened += fields(c, 2) > 0.0_r;
            const uint32_t n = s.get_mesh()->n_owned();
            EXPECT_GT(comm::allreduce(thickened, comm::Op::SUM), 0u);
            EXPECT_LT(comm::allreduce(thickened, comm::Op::SUM), comm::allreduce(n, comm::Op::SUM));
        });
}

TEST(MPITest, HybridConvectiveFluxMatchesSerial) {
    // The sensor reads the gradients of halo-layer-1 cells, also with FO Euler
    const std::string hybrid = "convective_flux = \"hybrid\"\n";
    std::string input = box_input("cartesian_tri", "type = \"FO\"\n", EULER,
                                  bcs("type = \"outlet_extrapolation\"\n", "type = \"symmetry\"\n",
                                      "type = \"wall_adiabatic\"\n", "type = \"outlet_extrapolation\"\n"), 30);
    input.replace(input.find("[numerics]\n"), 11, "[numerics]\n" + hybrid);
    expect_matches_serial(input);
    // TENO's central flux reads the halo cells' W
    std::string teno = box_input("cartesian_tri", "type = \"TENO\"\norder = 3\n", EULER,
                                 bcs("type = \"outlet_extrapolation\"\n", "type = \"symmetry\"\n",
                                     "type = \"wall_adiabatic\"\n", "type = \"outlet_extrapolation\"\n"), 30);
    teno.replace(teno.find("[numerics]\n"), 11, "[numerics]\n" + hybrid);
    expect_matches_serial(teno);
    expect_matches_serial(mixture_input(hybrid, "type = \"MUSCL\"\n", "", "euler"));
    expect_matches_serial(mixture_input(hybrid + "double_flux = true\n", "type = \"MUSCL\"\n", "", "euler"));
    // And the halo cells' [gamma, e0]
    const std::string cells = "[numerics.hybrid]\ncentral = \"cell_averages\"\n";
    expect_matches_serial(mixture_input(hybrid + cells, "type = \"MUSCL\"\n", "", "euler"));
    expect_matches_serial(mixture_input(hybrid + "double_flux = true\n" + cells, "type = \"MUSCL\"\n", "", "euler"));
    // The contact sensor reads the halo cells' density and pressure gradients, and a mixture's their gamma
    const std::string contact = "[numerics.hybrid]\ncontact_threshold = 0.02\nblending = \"smooth\"\n";
    teno.insert(teno.find("[numerics.face_reconstruction]"), contact);
    expect_matches_serial(teno);
    expect_matches_serial(mixture_input(hybrid + contact, "type = \"MUSCL\"\n", "", "euler"));
}

TEST(MPITest, EntropyConservativeHybridFluxMatchesSerialWithAndWithoutStepGraphs) {
    // The central flux reads the halo cells' W, the sensor their gradients
    std::string input = box_input("cartesian_tri", "type = \"TENO\"\norder = 3\n", EULER,
                                  bcs("type = \"outlet_extrapolation\"\n", "type = \"symmetry\"\n",
                                      "type = \"wall_adiabatic\"\n", "type = \"outlet_extrapolation\"\n"), 20);
    input.replace(input.find("[numerics]\n"), 11, "[numerics]\nconvective_flux = \"hybrid\"\n");
    expect_matches_serial_with_and_without_step_graphs(input + "[numerics.hybrid]\ntwo_point = \"ranocha\"\n");
    // And the entropy-stable dissipation, on every face
    expect_matches_serial_with_and_without_step_graphs(
        input + "[numerics.hybrid]\ndissipation = \"entropy_stable\"\nupwind_floor = 0.1\n");
}

TEST(MPITest, PressureEquilibriumHybridFluxMatchesSerialWithAndWithoutStepGraphs) {
    // APEC's energy kernel reads the halo cells' eps_k and the faces' species slots
    const std::string pep = "convective_flux = \"hybrid\"\n[numerics.hybrid]\ntwo_point = \"pep\"\n";
    expect_matches_serial_with_and_without_step_graphs(mixture_input(pep, "type = \"MUSCL\"\n", "", "euler"));
    expect_matches_serial(mixture_input("double_flux = true\n" + pep, "type = \"MUSCL\"\n", "", "euler"));
}

TEST(MPITest, MixtureEntropyConservativeHybridFluxMatchesSerialWithAndWithoutStepGraphs) {
    // The species kernel reads the halo cells' thermodynamics and adds to the faces' species slots
    const std::string ec = "convective_flux = \"hybrid\"\n[numerics.hybrid]\ntwo_point = \"gouasmi\"\n";
    expect_matches_serial_with_and_without_step_graphs(mixture_input(ec, "type = \"MUSCL\"\n", "", "euler"));
    expect_matches_serial_with_and_without_step_graphs(mixture_input(
        "convective_flux = \"hybrid\"\n[numerics.hybrid]\ndissipation = \"entropy_stable\"\nupwind_floor = 0.1\n",
        "type = \"MUSCL\"\n", "", "euler"));
}

TEST(MPITest, CharacteristicBoundariesAndSpongesMatchSerialWithAndWithoutStepGraphs) {
    // The transverse terms read the cells of neighboring boundary faces, which
    // may be halo cells; the incoming waves advance over the device's dt, and
    // an inlet velocity of t is evaluated at the device's stage and step-end times
    const std::string sponge = "[[sponges]]\nstrength = \"x > 0.7 ? 5 * (x - 0.7) : 0\"\nu = [0.3, 0.0]\np = 1.0\n"
                               "T = 1.0\n";
    for (const std::string & recon : {std::string("type = \"MUSCL\"\n"), std::string("type = \"TENO\"\norder = 5\n")}) {
        for (const std::string & u : {std::string("[0.3, 0.0]"), std::string("[\"0.3 + 0.05 * sin(40 * t)\", \"0.0\"]")}) {
            expect_matches_serial_with_and_without_step_graphs(
                box_input("cartesian_tri", recon, NS,
                          bcs(("type = \"inlet_state\"\nu = " + u + "\np = 1.0\nT = 1.0\nnscbc.L = 1.0\n"
                               "nscbc.sigma_T = 1.0\nnscbc.sigma_t = 1.0\n").c_str(),
                              "type = \"outlet_pressure\"\np = 1.0\nnscbc.L = 1.0\n",
                              "type = \"outlet_pressure\"\np = 1.0\nnscbc.L = 1.0\nnscbc.sigma = 2.0\nnscbc.beta = 0.5\n",
                              "type = \"wall_adiabatic\"\n"),
                          20) +
                sponge);
        }
    }
    // Stagnation and mass-flow inlets relax toward their p0 and mass flux
    for (const std::string & inlet : {std::string("type = \"inlet_stagnation\"\np0 = 1.07\nT0 = 1.02\ndirection = [1.0, 0.2]\n"),
                                      std::string("type = \"inlet_mass_flow\"\nmass_flux = 0.3\nT = 1.0\n")}) {
        expect_matches_serial_with_and_without_step_graphs(
            box_input("cartesian_tri", "type = \"MUSCL\"\n", NS,
                      bcs((inlet + "nscbc.L = 1.0\nnscbc.sigma = 2.0\n").c_str(),
                          "type = \"outlet_pressure\"\np = 1.0\nnscbc.L = 1.0\n", "type = \"wall_adiabatic\"\n",
                          "type = \"wall_adiabatic\"\n"),
                      20));
    }
}

TEST(MPITest, SourcesInRegionsMatchSerial) {
    // Totals over regions are normalized by integrals summed in global cell
    // order, domain averages by exact sums; sources of t and of the solution
    // are local to each cell, and so are the levels of regions of the solution
    const std::string ring =
        "[[sources]]\ntotal = true\nrhoE = \"2 + sin(20 * t)\"\n"
        "region = {type = \"annulus\", center = [0.4, 0.4], radius = 0.25, inner_radius = 0.1, edge = 0.05}\n";
    const std::string relax =
        "[[sources]]\nrho = \"-0.5 * (rho - 1)\"\n"
        "region = {type = \"rectangle\", center = [0, 0], size = [0.5, 0.2], rotate = 30, translate = [0.6, 0.4]}\n";
    const std::string plain = "[[sources]]\nrhoE = \"0.1 * x\"\n";
    const std::string forcing = "[[sources]]\nrhou = [\"(1 - mean_ke / mean_rho) * rho * u_x\", \"0\"]\n"
                                "rhoE = \"(1 - mean_ke / mean_rho) * rho * u_x^2\"\n";
    const std::string hot = "[[sources]]\ntotal = true\nrhoE = 2.0\nregion = {type = \"where\", condition = \"P > 2.0\"}\n";
    for (const std::string & sources : {plain, ring, relax, forcing, hot}) {
        SCOPED_TRACE(sources);
        expect_matches_serial(box_input("cartesian_tri", "type = \"MUSCL\"\n", "type = \"euler\"\n",
                                        bcs("type = \"symmetry\"\n", "type = \"symmetry\"\n", "type = \"symmetry\"\n",
                                            "type = \"symmetry\"\n"),
                                        20) +
                              sources);
    }
}

TEST(MPITest, InitialRegionsAndDataMatchSerial) {
    // Cell averages, region layers and nearest-point searches are per cell
    const std::string rank = std::to_string(comm::rank());
    const std::string profile = (scratch_dir() / ("profile_" + rank + ".csv")).string();
    std::ofstream(profile) << "r,T,u\n0,3,0.5\n0.1,2.5,0.3\n0.25,1.2,0.1\n0.6,1,0\n";
    const std::string points = (scratch_dir() / ("points_" + rank + ".csv")).string();
    {
        std::ofstream f(points);
        f << "x,y,v\n";
        for (int i = 0; i < 40; i++) f << 0.025 * i << "," << 0.8 * std::abs(std::sin(1.7 * i)) << "," << 0.01 * (i % 7) << "\n";
    }
    const std::string layers =
        "[[initialize.data]]\nname = \"flame\"\nfile = \"" + profile + "\"\ninterpolation = \"cubic\"\n"
        "at = [\"hypot(x - 0.4, y - 0.4)\"]\n"
        "[[initialize.data]]\nname = \"cloud\"\ntype = \"points\"\nneighbors = 4\nfile = \"" + points + "\"\n"
        "[[initialize.regions]]\nregion = {type = \"disk\", center = [0.4, 0.4], radius = 0.3, edge = 0.05}\n"
        "T = \"flame_T\"\nu = [\"flame_u\", \"cloud_v\"]\n"
        "[[initialize.regions]]\npriority = 1\nrho = \"2\"\n"
        "region = {type = \"rectangle\", center = [0, 0], size = [0.5, 0.2], rotate = 30, translate = [0.6, 0.4]}\n"
        "[[initialize.regions]]\ncells = \"center\"\np = \"0.5\"\n"
        "region = {type = \"implicit\", f = \"y - 0.5 - 0.1 * sin(10 * x)\"}\n";
    expect_matches_serial(box_input("cartesian_tri", "type = \"MUSCL\"\n", EULER,
                                    bcs("type = \"symmetry\"\n", "type = \"symmetry\"\n", "type = \"symmetry\"\n",
                                        "type = \"symmetry\"\n"),
                                    2) +
                          layers);
    expect_matches_serial(mixture_input("", "type = \"MUSCL\"\n", "", "euler") +
                          "[[initialize.regions]]\nT = \"2000\"\nX = {H2 = \"1\", N2 = \"1 + x\"}\n"
                          "region = {type = \"disk\", center = [0.7, 0.15], radius = 0.1, edge = 0.02}\n");
}

TEST(MPITest, InitialDataRangesAtTheCellsMatchSerial) {
    // Each rank counts its owned cells beyond the table; the log and the error are the whole mesh's
    const std::string table = write_temp("coverage.csv", "r,T\n0,3\n0.25,1.2\n0.6,1\n");
    const std::string data = "[[initialize.regions]]\nregion = {type = \"disk\", center = [0.4, 0.4], radius = 0.3}\n"
                             "T = \"flame_T\"\n"
                             "[[initialize.data]]\nname = \"flame\"\nfile = \"" + table + "\"\n"
                             "at = [\"hypot(x - 0.4, y - 0.4)\"]\n";
    const std::string input = box_input("cartesian_tri", "type = \"MUSCL\"\n", EULER,
                                        bcs("type = \"symmetry\"\n", "type = \"symmetry\"\n", "type = \"symmetry\"\n",
                                            "type = \"symmetry\"\n"),
                                        1) +
                              data;
    Solver distributed;
    distributed.init(parse_toml(input));
    Solver serial;
    serial.set_distributed(false);
    serial.init(parse_toml(input));
    EXPECT_NE(serial.get_initial_state().find("cells beyond the column's 0 to 0.6 take its end values"),
              std::string::npos)
        << serial.get_initial_state();
    EXPECT_EQ(distributed.get_initial_state(), serial.get_initial_state());
    EXPECT_THROW(Solver().init(parse_toml(input + "outside = \"error\"\n")), InputError);
}

TEST(MPITest, SyntheticTurbulenceMatchesSerial) {
    // The default period is the mesh's bounding box, reduced over the ranks;
    // the modes come from the seed alone
    expect_matches_serial(box_input("cartesian_tri", "type = \"MUSCL\"\n", EULER,
                                    bcs("type = \"symmetry\"\n", "type = \"symmetry\"\n", "type = \"symmetry\"\n",
                                        "type = \"symmetry\"\n"),
                                    2) +
                          "[initialize.turbulence]\nspectrum = \"passot_pouquet\"\nintensity = 0.1\nlength_scale = 0.15\n"
                          "[[initialize.regions]]\nregion = {type = \"disk\", center = [0.4, 0.4], radius = 0.25, edge = 0.05}\n"
                          "turbulence = {intensity = 0.05, length_scale = 0.1, kolmogorov_scale = 0.01, seed = 2}\n");
}

TEST(MPITest, SyntheticTurbulenceInletMatchesSerialWithAndWithoutStepGraphs) {
    // A step graph picks and filters the inflow planes at the device's stage and
    // step-end times; planes enter and leave the cache within the run. The solenoidal
    // field's zero net flux sums the potential's derivatives over the whole inlet
    const std::string inlet = "type = \"inlet_state\"\nu = [0.3, 0.0]\np = 1.0\nT = 1.0\nnscbc.L = 1.0\n"
                              "[boundaries.turbulence]\nreynolds_stress = [0.004, 0.002, -0.001]\nlength_scale = 0.2\n"
                              "convection_velocity = 2.0\n";
    for (const std::string & flux :
         {std::string(""), std::string("zero_net_flux = false\n"), std::string("solenoidal = true\n")}) {
        expect_matches_serial_with_and_without_step_graphs(
            box_input("cartesian_tri", "type = \"MUSCL\"\n", NS,
                      bcs((inlet + flux).c_str(), "type = \"outlet_pressure\"\np = 1.0\nnscbc.L = 1.0\n",
                          "type = \"symmetry\"\n", "type = \"symmetry\"\n"),
                      20));
    }
}

TEST(MPITest, AxisymmetricRunsMatchSerial) {
    // Revolved geometry, r-weighted stencils, the high-order geometric source
    // and the axis-corrected viscous gradients of halo cells
    const std::string axis = "axisymmetric = true\n";
    const std::string boundaries = bcs("type = \"outlet_extrapolation\"\n", "type = \"wall_adiabatic\"\n",
                                       "type = \"wall_isothermal\"\nT = 1.2\n", "type = \"symmetry\"\n");
    expect_matches_serial(box_input("cartesian_tri", "type = \"TENO\"\norder = 4\n", NS + axis, boundaries, 12));
    expect_matches_serial(box_input("cartesian", "type = \"MUSCL\"\n", NS + axis, boundaries, 20));
}

TEST(MPITest, BoundaryConditionsSurviveTheHaloRebuild) {
    // TENO stencils need a deeper halo than the first one, so the local mesh is
    // built twice. Dirichlet face lists of the first mesh used to survive, and
    // their faces, renumbered, could have no Dirichlet state in the second.
    expect_matches_serial(box_input(
        "cartesian", "type = \"TENO\"\norder = 3\n", EULER,
        bcs("type = \"dirichlet\"\nrho = \"1.0\"\nu = [\"0.3\", \"0.0\"]\np = \"1.0 + 0.1 * sin(6 * y) * sin(20 * t)\"\n",
            "type = \"outlet_pressure\"\naverage = true\np = 1.0\n",
            "type = \"dirichlet\"\nrho = \"1.0\"\nu = [\"0.0\", \"0.0\"]\np = \"1.0\"\n",
            "type = \"dirichlet\"\nrho = \"1.0\"\nu = [\"0.0\", \"0.0\"]\np = \"1.0\"\n"),
        10));
}

namespace {

std::string io_dir() {
    // Same path on every rank (they share a file system)
    return (scratch_dir() / "mallard_mpi_io").string();
}

std::string restart_case(uint32_t n_steps, const std::string & output) {
    return box_input("cartesian_tri", "type = \"MUSCL\"\n", EULER,
                     bcs("type = \"outlet_extrapolation\"\n", "type = \"symmetry\"\n", "type = \"wall_adiabatic\"\n",
                         "type = \"outlet_extrapolation\"\n"),
                     n_steps) +
           output;
}

std::vector<double> gather(Solver & solver) {
    solver.copy_device_to_host();
    const auto mesh = solver.get_mesh();
    const uint64_t n_global = mesh->n_global_cells ? mesh->n_global_cells : mesh->n_cells;
    std::vector<double> U(n_global * N_CONSERVATIVE, 0.0);
    for (uint32_t c = 0; c < mesh->n_owned(); c++) {
        const uint64_t g = mesh->h_global_cell(c);
        FOR_I_CONSERVATIVE U[g * N_CONSERVATIVE + i] = double(solver.h_conservatives(c, i));
    }
    // A serial run holds every cell on every rank already
    if (mesh->n_global_cells > 0) comm::allreduce(std::span<double>(U), comm::Op::SUM);
    return U;
}

double max_rel_diff(const std::vector<double> & a, const std::vector<double> & b) {
    double m = 0.0;
    for (size_t k = 0; k < a.size(); k++) m = std::max(m, std::abs(a[k] - b[k]) / (std::abs(b[k]) + 1e-3));
    return m;
}

} // namespace

TEST(MPITest, RestartFilesDoNotDependOnTheRankCount) {
    const std::string dir = io_dir();
    if (comm::is_root()) std::filesystem::remove_all(dir);
    comm::barrier();
    const std::string writer = "[[write_data]]\nprefix = \"" + dir + "/r\"\nformat = \"restart\"\ninterval = 10\n";
    auto from = [&](const std::string & file) { return "type = \"restart\"\nfile = \"" + file + "\"\n"; };
    std::string init = BLAST;

    // Uninterrupted serial reference
    Solver reference;
    reference.set_distributed(false);
    reference.init(parse_toml(restart_case(20, "")));
    reference.run();
    const auto U_ref = gather(reference);

    // Written by all ranks at step 10, continued by all ranks
    {
        Solver first;
        first.init(parse_toml(restart_case(10, writer)));
        first.run();
    }
    comm::barrier();
    std::string input = restart_case(20, "");
    input.replace(input.find("[initialize]\n") + 13, init.size(), from(dir + "/r_000010.restart"));
    Solver second;
    second.init(parse_toml(input));
    EXPECT_EQ(second.get_step(), 10u);
    second.run();
    EXPECT_EQ(max_rel_diff(gather(second), U_ref), 0.0);

    // The same file read by a single rank
    Solver serial;
    serial.set_distributed(false);
    serial.init(parse_toml(input));
    serial.run();
    EXPECT_EQ(max_rel_diff(gather(serial), U_ref), 0.0);
    comm::barrier();
}

namespace {

/** @brief Tracers sprayed into a corner of a periodic box, densely: a few of its cells hold every particle. */
std::string spray_case(uint32_t n_steps, const std::string & initialize, const std::string & extra) {
    std::ostringstream s;
    s << "[run]\nn_steps = " << n_steps << "\ndt = 0.004\n"
      << "[mesh]\ntype = \"cartesian\"\nNx = 32\nNy = 32\nLx = 1.0\nLy = 1.0\n"
      << "[[periodic]]\nzones = [\"left\", \"right\"]\n[[periodic]]\nzones = [\"bottom\", \"top\"]\n"
      << "[initialize]\n" << initialize << "[numerics]\nriemann_solver = \"HLLC\"\ntime_integrator = \"SSPRK3\"\n"
      << "[numerics.face_reconstruction]\ntype = \"MUSCL\"\n"
      << "[physics]\n" << EULER << "gamma = 1.4\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\n"
      << "[output]\ncheck_interval = 1000000\n"
      << "[particles]\ntype = \"tracer\"\n"
      << "[[particles.injectors]]\nname = \"spray\"\nregion = {type = \"rectangle\", center = [0.2, 0.2], size = "
         "[0.25, 0.25]}\nrate = 1e5\n"
      << extra;
    return s.str();
}

const std::string SPRAY_FLOW = "type = \"analytical\"\nrho = \"1.0\"\np = \"1.0\"\n"
                               "u = [\"0.5 + 0.2 * sin(2 * pi * y)\", \"0.3 + 0.2 * sin(2 * pi * x)\"]\n";

/**
 * @brief Largest over mean work of the ranks: owned cells, and the restart file's particles in them at the default
 *        particle_weight, a tenth of a cell each.
 */
double work_imbalance(const Solver & solver, const std::string & file) {
    std::ifstream in(file, std::ios::binary);
    const RestartHeader header = read_restart_header(in, file);
    const std::vector<double> * cells = nullptr;
    for (const auto & [name, values] : header.arrays) {
        if (name == "PARTICLE_CELL") cells = &values;
    }
    EXPECT_NE(cells, nullptr);
    if (cells == nullptr) return 0.0;
    const Mesh & mesh = *solver.get_mesh();
    std::set<uint64_t> owned;
    for (uint32_t c = 0; c < mesh.n_owned(); c++) owned.insert(mesh.h_global_cell(c));
    uint64_t mine = 10 * mesh.n_owned();
    for (const double g : *cells) mine += owned.count(uint64_t(g));
    const uint64_t most = comm::allreduce(mine, comm::Op::MAX);
    const uint64_t total = comm::allreduce(mine, comm::Op::SUM);
    return double(most) * comm::size() / double(total);
}

} // namespace

TEST(MPITest, ParticleWeightedPartitionSpreadsADenseSprayAndChangesNoBit) {
    const std::string dir = io_dir() + "/spray";
    if (comm::is_root()) std::filesystem::remove_all(dir);
    comm::barrier();
    const std::string writer = "[[write_data]]\nprefix = \"" + dir + "/r\"\nformat = \"restart\"\ninterval = 20\n";
    const std::string file = dir + "/r_000020.restart";
    const std::string from = "type = \"restart\"\nfile = \"" + file + "\"\n";

    Solver reference;
    reference.set_distributed(false);
    reference.init(parse_toml(spray_case(40, SPRAY_FLOW, "")));
    reference.run();
    const auto U_ref = gather(reference);
    const std::vector<particles::Record> expected = reference.get_particles()->gather();
    ASSERT_GT(expected.size(), 1000u);
    {
        Solver first;
        first.init(parse_toml(spray_case(20, SPRAY_FLOW, writer)));
        first.run();
    }
    comm::barrier();

    // The restart partitions by the file's particles, and continues bit for bit
    Solver weighted;
    weighted.init(parse_toml(spray_case(40, from, "")));
    const double balanced = work_imbalance(weighted, file);
    weighted.run();
    EXPECT_EQ(max_rel_diff(gather(weighted), U_ref), 0.0);
    const std::vector<particles::Record> records = weighted.get_particles()->gather();
    ASSERT_EQ(records.size(), expected.size());
    for (size_t k = 0; k < records.size(); k++) {
        ASSERT_EQ(records[k].id, expected[k].id);
        for (size_t d = 0; d < N_DIM; d++) EXPECT_EQ(records[k].x[d], expected[k].x[d]) << "particle " << k;
    }
    EXPECT_EQ(weighted.get_particles()->removed(), reference.get_particles()->removed());

    if (comm::size() > 1) {
        // Unweighted, one rank's slab holds the whole spray
        Solver unweighted;
        unweighted.init(parse_toml(spray_case(40, from, "[parallel]\nparticle_weight = 0.0\n")));
        EXPECT_GT(work_imbalance(unweighted, file), 1.3);
        EXPECT_LT(balanced, 1.1);
    }
    comm::barrier();
}

namespace {

/**
 * @brief The spray case's flow and box, with 64 tracers in each of the 8 x 8 cells of its corner, on a lattice of
 *        spacing an eighth of a cell that keeps them off the faces.
 */
std::string seeded_case(uint32_t n_steps, const std::string & extra) {
    std::string input = spray_case(n_steps, SPRAY_FLOW, "");
    input = input.substr(0, input.find("[[particles.injectors]]"));
    const double h = 1.0 / 32.0;
    std::ostringstream s;
    s.precision(17);
    s << "[particles.lattice]\nlo = [" << h / 16 << ", " << h / 16 << "]\nhi = [" << 8 * h - h / 16 << ", "
      << 8 * h - h / 16 << "]\nn = [64, 64]\n";
    return input + s.str() + extra;
}

/** @brief Largest over mean work, owned cells plus a tenth of a cell per tracer, from where seeded_case puts them. */
double seeded_imbalance(const Solver & solver) {
    const Mesh & mesh = *solver.get_mesh();
    uint64_t tracers = 0;
    for (uint32_t c = 0; c < mesh.n_owned(); c++) {
        std::array<double, N_DIM> x{};
        const uint32_t n = mesh.h_n_nodes_of_cell(c);
        for (uint32_t k = 0; k < n; k++) FOR_I_DIM x[i] += double(mesh.h_node_coords(mesh.h_node_of_cell(c, k), i)) / n;
        if (x[0] < 0.25 && x[1] < 0.25) tracers += 64;
    }
    const double work = double(mesh.n_owned()) + 0.1 * double(tracers);
    return comm::allreduce(work, comm::Op::MAX) * comm::size() / (1024.0 + 0.1 * 4096.0);
}

} // namespace

/**
 * @brief Seeds weigh the partition as a restart file's particles do: the corner's tracers spread over the ranks, the
 *        run report's work imbalance is that of where they are, and the run matches a serial one bit for bit.
 */
TEST(MPITest, SeededParticlesWeighThePartitionAndChangeNoBit) {
    Solver reference;
    reference.set_distributed(false);
    reference.init(parse_toml(seeded_case(10, "")));
    reference.run();
    const auto U_ref = gather(reference);
    const std::vector<particles::Record> expected = reference.get_particles()->gather();
    ASSERT_EQ(expected.size(), 4096u);

    Solver weighted;
    weighted.init(parse_toml(seeded_case(10, "")));
    const double balanced = seeded_imbalance(weighted);
    if (comm::size() > 1) {
        const MeshSetup::Partition & p = *weighted.get_mesh_setup().partition;
        EXPECT_EQ(p.particles, 4096u);
        EXPECT_DOUBLE_EQ(p.work_imbalance, balanced);
        EXPECT_NE(p.partitioner.find("weighted by particles"), std::string::npos) << p.partitioner;
    }
    weighted.run();
    EXPECT_EQ(max_rel_diff(gather(weighted), U_ref), 0.0);
    const std::vector<particles::Record> records = weighted.get_particles()->gather();
    ASSERT_EQ(records.size(), expected.size());
    for (size_t k = 0; k < records.size(); k++) {
        ASSERT_EQ(records[k].id, expected[k].id);
        for (size_t d = 0; d < N_DIM; d++) EXPECT_EQ(records[k].x[d], expected[k].x[d]) << "particle " << k;
    }

    if (comm::size() > 1) {
        Solver unweighted;
        unweighted.init(parse_toml(seeded_case(10, "[parallel]\nparticle_weight = 0.0\n")));
        const double skewed = seeded_imbalance(unweighted);
        EXPECT_DOUBLE_EQ(unweighted.get_mesh_setup().partition->work_imbalance, skewed);
        EXPECT_GT(skewed, 1.25);
        EXPECT_LT(balanced, 1.1);
    }
    comm::barrier();
}

TEST(MPITest, AsynchronousAndCompressedRestartFilesDoNotDependOnTheRankCount) {
    // Each rank writes its runs of cells (or chunks) on its own, at offsets
    // agreed on beforehand: the file is that of a serial run byte for byte
    const std::string dir = io_dir() + "_async";
    if (comm::is_root()) std::filesystem::remove_all(dir);
    comm::barrier();
    std::vector<std::string> variants = {""};
    if (compression::have_zlib()) variants.push_back("compression = \"zlib\"\nchunk_cells = 40\n");

    Solver reference;
    reference.set_distributed(false);
    reference.init(parse_toml(restart_case(20, "")));
    reference.run();
    const auto U_ref = gather(reference);

    for (size_t k = 0; k < variants.size(); k++) {
        auto writing = [&](const std::string & name) {
            std::string input = restart_case(10, "[[write_data]]\nprefix = \"" + dir + "/" + name + std::to_string(k) +
                                                     "\"\nformat = \"restart\"\ninterval = 10\n" + variants[k]);
            const std::string output = "[output]\n";
            input.insert(input.find(output) + output.size(), "async = true\nio_threads = 2\n");
            return parse_toml(input);
        };
        {
            Solver distributed;
            distributed.init(writing("d"));
            distributed.run();
            Solver serial;
            serial.set_distributed(false);
            serial.init(writing(serial_name("s")));
            serial.run();
        }
        comm::barrier();
        const std::string file = dir + "/d" + std::to_string(k) + "_000010.restart";
        if (comm::is_root()) {
            for (const char * step : {"_000000", "_000010"}) {
                const std::string d = dir + "/d" + std::to_string(k) + step + ".restart";
                const std::string s = dir + "/s" + std::to_string(k) + step + ".restart";
                std::ifstream a(d, std::ios::binary), b(s, std::ios::binary);
                const std::string bytes_d((std::istreambuf_iterator<char>(a)), std::istreambuf_iterator<char>());
                const std::string bytes_s((std::istreambuf_iterator<char>(b)), std::istreambuf_iterator<char>());
                EXPECT_FALSE(bytes_s.empty()) << s;
                EXPECT_TRUE(without_run_metadata(bytes_d) == without_run_metadata(bytes_s)) << d << " on " << comm::size() << " ranks";
            }
        }
        std::string input = restart_case(20, "");
        input.replace(input.find("[initialize]\n") + 13, std::strlen(BLAST), "type = \"restart\"\nfile = \"" + file + "\"\n");
        Solver second;
        second.init(parse_toml(input));
        second.run();
        EXPECT_EQ(max_rel_diff(gather(second), U_ref), 0.0) << variants[k];
    }
    comm::barrier();
}

TEST(MPITest, CharacteristicBoundaryStateRestartsOnAnyRankCount) {
    // The faces' pressure and normal velocity are keyed by cell global ids, so
    // a file written on any rank count continues on any other bitwise
    const std::string dir = io_dir() + "_nscbc";
    if (comm::is_root()) std::filesystem::remove_all(dir);
    comm::barrier();
    auto input = [&](uint32_t n_steps, const std::string & output) {
        return box_input("cartesian_tri", "type = \"MUSCL\"\n", EULER,
                         bcs("type = \"inlet_state\"\nu = [0.3, 0.0]\np = 1.0\nT = 1.0\nnscbc.L = 1.0\nnscbc.sigma = 2.0\n",
                             "type = \"outlet_pressure\"\np = 1.0\nnscbc.L = 1.0\nnscbc.sigma = 2.0\n",
                             "type = \"outlet_pressure\"\np = 1.0\nnscbc.L = 1.0\nnscbc.sigma = 2.0\nnscbc.beta = 0.5\n",
                             "type = \"wall_adiabatic\"\n"),
                         n_steps) +
               output;
    };
    auto writer = [&](const std::string & prefix) {
        return "[[write_data]]\nprefix = \"" + prefix + "\"\nformat = \"restart\"\ninterval = 10\n";
    };
    auto from = [&](const std::string & file) {
        std::string s = input(20, "");
        s.replace(s.find(BLAST), std::strlen(BLAST), "type = \"restart\"\nfile = \"" + file + "\"\n");
        return parse_toml(s);
    };

    Solver reference;
    reference.set_distributed(false);
    reference.init(parse_toml(input(20, "")));
    reference.run();
    const auto U_ref = gather(reference);

    // Written by all ranks, and by one (each rank its own copy)
    {
        Solver first;
        first.init(parse_toml(input(10, writer(dir + "/all"))));
        first.run();
        Solver serial;
        serial.set_distributed(false);
        serial.init(parse_toml(input(10, writer(dir + "/one_" + std::to_string(comm::rank())))));
        serial.run();
    }
    comm::barrier();
    for (const std::string & file : {dir + "/all_000010.restart", dir + "/one_0_000010.restart"}) {
        Solver distributed;
        distributed.init(from(file));
        distributed.run();
        EXPECT_EQ(max_rel_diff(gather(distributed), U_ref), 0.0) << file << " on " << comm::size() << " ranks";
        Solver serial;
        serial.set_distributed(false);
        serial.init(from(file));
        serial.run();
        EXPECT_EQ(max_rel_diff(gather(serial), U_ref), 0.0) << file << " on one rank";
    }
    comm::barrier();
}

namespace {

/** @brief Means, then covariances, of every global cell. */
std::vector<double> gather_statistics(Solver & solver) {
    solver.copy_device_to_host();
    const auto mesh = solver.get_mesh();
    const auto & mean = solver.get_statistics().host_means();
    const auto & cov = solver.get_statistics().host_covariances();
    const uint32_t n_vars = static_cast<uint32_t>(mean.extent(1) + cov.extent(1));
    const uint64_t n_global = mesh->n_global_cells ? mesh->n_global_cells : mesh->n_cells;
    std::vector<double> values(n_global * n_vars, 0.0);
    for (uint32_t c = 0; c < mesh->n_owned(); c++) {
        const uint64_t g = mesh->h_global_cell(c);
        for (uint32_t i = 0; i < mean.extent(1); i++) values[g * n_vars + i] = double(mean(c, i));
        for (uint32_t p = 0; p < cov.extent(1); p++) values[g * n_vars + mean.extent(1) + p] = double(cov(c, p));
    }
    if (mesh->n_global_cells > 0) comm::allreduce(std::span<double>(values), comm::Op::SUM);
    return values;
}

} // namespace

TEST(MPITest, StatisticsAndProbesDoNotDependOnTheRankCount) {
    // Averages are per cell; probe points on faces between ranks take the same
    // cell on every rank count; averages written by all ranks continue on one,
    // and so do the time averages of probes (rank 0 sums them in sample order),
    // those of a moving region and of an isosurface kept for the cells covered
    const std::string dir = io_dir() + "_statistics";
    if (comm::is_root()) std::filesystem::remove_all(dir);
    comm::barrier();
    const std::string stats = "[statistics]\ninterval = 2\nfields = [\"P\"]\nproducts = [\"U_X*U_Y\", \"RHO*RHO\"]\n";
    auto probe = [&](const std::string & file) {
        return "[[probes]]\nname = \"line\"\nfile = \"" + dir + "/" + file + "\"\nfields = [\"RHO\", \"P\", "
               "\"MEAN_P\", \"COV_U_X_U_Y\"]\nstart = [0.0, 0.4]\nend = [1.0, 0.4]\nn_points = 13\n"
               "[[probes]]\nname = \"mean_line\"\nfile = \"" + dir + "/mean_" + file + "\"\nfields = [\"RHO\", "
               "\"P\", \"MASS_FLUX\"]\nstart = [0.0, 0.4]\nend = [1.0, 0.4]\nn_points = 13\naverage = true\n"
               "interval = 5\nreductions = [\"integral\", \"max\"]\nreductions_file = \"" + dir + "/mean_red_" + file + "\"\n"
               "[[probes]]\nname = \"outflow\"\nfile = \"" + dir + "/out_" + file + "\"\n"
               "boundary_type = \"outlet_extrapolation\"\nfields = [\"MASS_FLUX\", \"ENTHALPY_FLUX\"]\n"
               "average = true\ninterval = 5\nreductions = [\"integral\"]\nreductions_file = \"" + dir +
               "/out_red_" + file + "\"\n"
               "[[probes]]\nname = \"disk\"\nregion = {type = \"disk\", center = [\"0.3 + 5 * t\", 0.4], radius = 0.12}\n"
               "fields = [\"RHO\", \"P\"]\naverage = true\ninterval = 5\nreductions = [\"integral\", \"mean\", \"max\"]\n"
               "reductions_file = \"" + dir + "/disk_red_" + file + "\"\n"
               "[[probes]]\nname = \"front\"\nregion = {type = \"isosurface\", field = \"RHO\", value = 1.3}\n"
               "fields = [\"RHO\", \"P\"]\naverage = true\ninterval = 5\nreductions = [\"integral\", \"mean\", \"max\"]\n"
               "reductions_file = \"" + dir + "/front_red_" + file + "\"\n";
    };
    Solver reference;
    reference.set_distributed(false);
    reference.init(parse_toml(restart_case(20, stats + probe(serial_name("reference") + ".csv"))));
    reference.run();
    const auto ref = gather_statistics(reference);

    Solver distributed;
    distributed.init(parse_toml(restart_case(20, stats + probe("distributed.csv") + "[[write_data]]\nprefix = \"" +
                                                     dir + "/r\"\nformat = \"restart\"\ninterval = 10\n")));
    distributed.run();
    EXPECT_EQ(max_rel_diff(gather_statistics(distributed), ref), 0.0);
    comm::barrier();

    std::string input = restart_case(20, stats + probe(serial_name("continued") + ".csv"));
    const std::string init = BLAST;
    input.replace(input.find("[initialize]\n") + 13, init.size(),
                  "type = \"restart\"\nfile = \"" + dir + "/r_000010.restart\"\n");
    Solver continued;
    continued.set_distributed(false);
    continued.init(parse_toml(input));
    continued.run();
    EXPECT_EQ(max_rel_diff(gather_statistics(continued), ref), 0.0);

    if (comm::is_root()) {
        auto read = [](const std::string & path) {
            std::ifstream in(path);
            std::stringstream ss;
            ss << in.rdbuf();
            return ss.str();
        };
        for (const char * prefix : {"", "mean_", "mean_red_", "out_", "out_red_", "disk_red_", "front_red_"}) {
            const std::string a = without_comment_lines(read(dir + "/" + prefix + "reference.csv"));
            EXPECT_FALSE(a.empty()) << prefix;
            EXPECT_EQ(without_comment_lines(read(dir + "/" + prefix + "distributed.csv")), a) << prefix;
            // The run continued from step 10 writes the same last row
            const auto last_line = [](const std::string & text) {
                const size_t end = text.find_last_not_of('\n');
                return text.substr(text.rfind('\n', end) + 1, end - text.rfind('\n', end));
            };
            const std::string c = without_comment_lines(read(dir + "/" + prefix + "continued.csv"));
            EXPECT_EQ(last_line(c), last_line(a)) << prefix;
        }
    }
    comm::barrier();
}

TEST(MPITest, EveryRankWritesRankZerosProvenance) {
    const std::string dir = io_dir() + "_provenance";
    if (comm::is_root()) std::filesystem::remove_all(dir);
    comm::barrier();
    Solver solver;
    solver.init(parse_toml(restart_case(2, "[[write_data]]\nprefix = \"" + dir + "/f\"\nformat = \"vtu\"\n"
                                                  "interval = 2\nfields = [\"RHO\"]\n"
                                                  "[[write_data]]\nprefix = \"" + dir + "/r\"\nformat = \"restart\"\n"
                                                  "interval = 2\n")));
    solver.run();
    comm::barrier();
    const std::string expected = provenance::json();
    EXPECT_EQ(comm::broadcast(expected), expected);
    EXPECT_EQ(json::parse(expected)["run"]["ranks"].number, comm::size());
    std::ostringstream piece;
    piece << dir << "/f_000002";
    if (comm::size() > 1) piece << "_p" << std::setw(4) << std::setfill('0') << comm::rank();
    std::ifstream in(piece.str() + ".vtu");
    std::stringstream ss;
    ss << in.rdbuf();
    EXPECT_EQ(provenance::parse_comment(ss.str()), expected) << piece.str();
    EXPECT_EQ(read_restart(dir + "/r_000002.restart").provenance, expected);
    comm::barrier();
}

TEST(MPITest, PointProbesAndReductionsDoNotDependOnTheRankCount) {
    // TENO point values (least squares in troubled cells), sample order and
    // reductions summed on rank 0 in that order: the files match bitwise
    const std::string dir = io_dir() + "_probes";
    if (comm::is_root()) std::filesystem::remove_all(dir);
    comm::barrier();
    auto probes = [&](const std::string & sub) {
        const std::string at = "file = \"" + dir + "/" + sub;
        return "[[probes]]\nname = \"circle\"\n" + at + "/circle.csv\"\nfields = [\"RHO\", \"U\", \"T\", \"H\"]\n"
               "sampling = \"point\"\ntype = \"circle\"\ncenter = [0.43, 0.37]\nradius = 0.21\nn_points = 29\n"
               "interval = 5\nreductions = [\"integral\", \"favre\", \"min\", \"max\", \"rms\"]\nreductions_" + at +
               "/circle_red.csv\"\n"
               "[[probes]]\nname = \"line\"\nformat = \"vtp\"\n" + at + "/line.pvd\"\nfields = [\"P\"]\n"
               "sampling = \"point\"\nstart = [0.0, 0.4]\nend = [1.0, 0.4]\nn_points = 31\ninterval = 10\n";
    };
    auto input = [&](const std::string & sub) {
        return box_input("cartesian_tri", "type = \"TENO\"\norder = 3\n", EULER,
                         bcs("type = \"outlet_extrapolation\"\n", "type = \"symmetry\"\n", "type = \"wall_adiabatic\"\n",
                             "type = \"outlet_extrapolation\"\n"),
                         20) +
               probes(sub);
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
        for (const char * file : {"circle.csv", "circle_red.csv", "line.pvd", "line_000020.vtp"}) {
            const std::string a = without_run_metadata(read(dir + "/serial/" + file));
            EXPECT_FALSE(a.empty()) << file;
            EXPECT_EQ(without_run_metadata(read(dir + "/ranks/" + file)), a) << file;
        }
    }
    comm::barrier();
}

TEST(MPITest, MovingProbesDoNotDependOnTheRankCount) {
    // Points and a line that move across the ranks' cells and out of the domain, located anew at each write: the
    // samples (NaN outside), their cells' point values and the reductions match bitwise
    const std::string dir = io_dir() + "_moving_probes";
    if (comm::is_root()) std::filesystem::remove_all(dir);
    comm::barrier();
    auto probes = [&](const std::string & sub) {
        const std::string at = "file = \"" + dir + "/" + sub;
        return "[[probes]]\nname = \"points\"\n" + at + "/points.csv\"\nfields = [\"RHO\", \"P\"]\nsampling = \"point\"\n"
               "type = \"points\"\npoints = [[0.13, 0.41], [0.52, 0.77], [0.86, 0.2]]\ntranslate = [\"5 * t\", \"-2 * t\"]\n"
               "reductions = [\"mean\", \"min\"]\nreductions_" + at + "/points_red.csv\"\ninterval = 4\n"
               "[[probes]]\nname = \"line\"\n" + at + "/line.csv\"\nfields = [\"RHO\", \"U\"]\nstart = [0.1, 0.4]\n"
               "end = [0.9, 0.45]\nn_points = 23\nrotate = \"300 * t\"\npivot = [0.6, 0.4]\ntranslate = [\"3 * t\", 0]\n"
               "reductions = [\"integral\", \"max\"]\nreductions_" + at + "/line_red.csv\"\ninterval = 4\n";
    };
    auto input = [&](const std::string & sub) {
        return box_input("cartesian_tri", "type = \"TENO\"\norder = 3\n", EULER,
                         bcs("type = \"outlet_extrapolation\"\n", "type = \"symmetry\"\n", "type = \"wall_adiabatic\"\n",
                             "type = \"outlet_extrapolation\"\n"),
                         20) +
               probes(sub);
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
        for (const char * file : {"points.csv", "points_red.csv", "line.csv", "line_red.csv"}) {
            const std::string a = without_run_metadata(read(dir + "/serial/" + file));
            EXPECT_FALSE(a.empty()) << file;
            EXPECT_EQ(without_run_metadata(read(dir + "/ranks/" + file)), a) << file;
        }
        // The samples moved, and some left the domain
        const std::string line = read(dir + "/ranks/line.csv");
        EXPECT_NE(line.find("nan"), std::string::npos);
    }
    comm::barrier();
}

TEST(MPITest, BoundaryProbesDoNotDependOnTheRankCount) {
    // Wall polylines chained across ranks, face states, wall gradients, the
    // scheme's diffusive fluxes and the moments summed on rank 0
    const std::string dir = io_dir() + "_boundary_probes";
    if (comm::is_root()) std::filesystem::remove_all(dir);
    comm::barrier();
    auto input = [&](const std::string & sub) {
        return box_input("cartesian_tri", "type = \"TENO\"\norder = 3\n", NS,
                         bcs("type = \"outlet_extrapolation\"\n", "type = \"symmetry\"\n", "type = \"wall_adiabatic\"\n",
                             "type = \"wall_isothermal\"\nT = 1.2\n"),
                         10) +
               "[[probes]]\nname = \"walls\"\nboundary_type = \"wall\"\nsampling = \"point\"\nfile = \"" + dir + "/" +
               sub + "/walls.csv\"\nfields = [\"P\", \"T\", \"CF\", \"Q_W\", \"Y_PLUS\", \"ENERGY_DIFFUSIVE_FLUX\", "
               "\"TRACTION_PRESSURE\", \"TRACTION_VISCOUS\"]\ninterval = 5\n"
               "reference = {rho = 1.0, u = [1.0, 0.0], p = 1.0}\nreductions = [\"integral\", \"moment\"]\n"
               "moment_center = [0.3, 0.2]\nreductions_file = \"" + dir + "/" + sub + "/walls_red.csv\"\n"
               "[[probes]]\nname = \"cut\"\ntype = \"cut_plane\"\npoint = [0.5, 0.4]\nnormal = [1.0, 0.7]\n"
               "sampling = \"point\"\nfields = [\"RHO\", \"MASS_FLUX\"]\nformat = \"vtp\"\nfile = \"" + dir + "/" + sub +
               "/cut.pvd\"\ninterval = 10\nreductions = [\"integral\", \"max\"]\nreductions_file = \"" + dir + "/" + sub +
               "/cut.csv\"\n"
               "[[probes]]\nname = \"open\"\nboundary = [\"left\", \"right\"]\nformat = \"vtp\"\nfile = \"" + dir + "/" +
               sub + "/open.pvd\"\nfields = [\"MASS_FLUX\", \"MOMENTUM_FLUX\", \"ENERGY_TOTAL_FLUX\"]\ninterval = 10\n"
               "reductions = [\"integral\"]\nreductions_file = \"" + dir + "/" + sub + "/open.csv\"\n";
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
        for (const char * file : {"walls.csv", "walls_red.csv", "open.csv", "open.pvd", "open_000010.vtp", "cut.csv",
                                  "cut_000010.vtp"}) {
            const std::string a = without_run_metadata(read(dir + "/serial/" + file));
            EXPECT_FALSE(a.empty()) << file;
            EXPECT_EQ(without_run_metadata(read(dir + "/ranks/" + file)), a) << file;
        }
    }
    comm::barrier();
}

TEST(MPITest, EveryCellIsInExactlyOneOutputPiece) {
    const std::string dir = io_dir() + "_vtu";
    if (comm::is_root()) std::filesystem::remove_all(dir);
    comm::barrier();
    Solver solver;
    solver.init(parse_toml(restart_case(2, "[[write_data]]\nprefix = \"" + dir + "/f\"\nformat = \"vtu\"\n"
                                                  "interval = 2\nfields = [\"RHO\"]\n")));
    solver.run();
    comm::barrier();
    const uint64_t n_global = solver.get_mesh()->n_global_cells ? solver.get_mesh()->n_global_cells
                                                                : solver.get_mesh()->n_cells;
    auto read = [](const std::string & path) {
        std::ifstream in(path);
        std::stringstream ss;
        ss << in.rdbuf();
        return ss.str();
    };
    if (comm::size() == 1) {
        EXPECT_TRUE(std::filesystem::exists(dir + "/f_000002.vtu"));
        return;
    }
    const std::string index = read(dir + "/f_000002.pvtu");
    uint64_t total = 0;
    for (int r = 0; r < comm::size(); r++) {
        std::ostringstream piece;
        piece << "f_000002_p" << std::setw(4) << std::setfill('0') << r << ".vtu";
        EXPECT_NE(index.find(piece.str()), std::string::npos) << piece.str();
        const std::string text = read(dir + "/" + piece.str());
        const size_t k = text.find("NumberOfCells=\"");
        ASSERT_NE(k, std::string::npos) << piece.str();
        total += std::stoull(text.substr(k + 15));
    }
    EXPECT_EQ(total, n_global);
    EXPECT_NE(read(dir + "/f.pvd").find("f_000002.pvtu"), std::string::npos);
}

TEST(MPITest, OutputRecordsListEveryRanksPieceWithItsSizeAndHash) {
    const std::string dir = io_dir() + "_records";
    if (comm::is_root()) std::filesystem::remove_all(dir);
    comm::barrier();
    Solver solver;
    // run_log continues box_input's [output] table
    solver.init(parse_toml(restart_case(2, "run_log = \"" + dir + "/run.jsonl\"\n[[write_data]]\nprefix = \"" + dir +
                                                  "/f\"\nformat = \"vtu\"\ninterval = 2\nfields = [\"RHO\"]\n")));
    solver.run();
    comm::barrier();
    if (!comm::is_root()) return;
    const bool pieces = comm::size() > 1;
    std::ifstream in(dir + "/run.jsonl");
    size_t records = 0;
    for (std::string line; std::getline(in, line);) {
        const json::Value r = json::parse(line);
        if (r["type"].string != "output" || r["step"].number != 2.0) continue;
        records++;
        std::set<std::string> names;
        std::set<double> piece_sizes;
        for (const json::Value & f : r["files"].array) {
            const std::string file = f["path"].string;
            names.insert(std::filesystem::path(file).filename().string());
            EXPECT_EQ(f["bytes"].number, double(std::filesystem::file_size(file))) << file;
            EXPECT_EQ(f["sha256"].string, provenance::sha256_file(file)) << file;
            if (file.ends_with(".vtu")) piece_sizes.insert(f["bytes"].number);
        }
        std::set<std::string> expected;
        for (int rank = 0; rank < comm::size(); rank++) {
            std::ostringstream piece;
            piece << "f_000002";
            if (pieces) piece << "_p" << std::setw(4) << std::setfill('0') << rank;
            expected.insert(piece.str() + ".vtu");
        }
        if (pieces) expected.insert("f_000002.pvtu");
        EXPECT_EQ(names, expected);
        // Ranks' pieces of different sizes, each recorded with its own
        if (comm::size() == 3) {
            EXPECT_GT(piece_sizes.size(), 1u);
        }
    }
    EXPECT_EQ(records, 1u);
}

TEST(MPITest, SharedFilesAreHashedAsChunkTreesByEveryRank) {
    const std::string dir = io_dir() + "_chunks";
    if (comm::is_root()) std::filesystem::remove_all(dir);
    comm::barrier();
    constexpr uint64_t chunk = 4096;
    struct ChunkBytes {
        ChunkBytes() { file_hash::set_chunk_bytes(chunk); }
        ~ChunkBytes() { file_hash::set_chunk_bytes(file_hash::DEFAULT_CHUNK_BYTES); }
    } chunk_bytes;
    const bool vtkhdf = have_hdf5() && (comm::size() == 1 || have_parallel_hdf5());
    Solver solver;
    solver.init(parse_toml(restart_case(
        2, "run_log = \"" + dir + "/run.jsonl\"\n[[write_data]]\nprefix = \"" + dir +
               "/r\"\nformat = \"restart\"\ninterval = 2\n" +
               (vtkhdf ? "[[write_data]]\nprefix = \"" + dir + "/v\"\nformat = \"vtkhdf\"\nseries = false\ninterval = 2\nfields = [\"RHO\", \"U\"]\n"
                       : std::string()))));
    solver.run();
    comm::barrier();
    if (!comm::is_root()) return;
    std::ifstream in(dir + "/run.jsonl");
    std::set<std::string> trees;
    for (std::string line; std::getline(in, line);) {
        const json::Value r = json::parse(line);
        if (r["type"].string != "output" || r["step"].number != 2.0) continue;
        for (const json::Value & f : r["files"].array) {
            const std::string file = f["path"].string;
            const uint64_t bytes = std::filesystem::file_size(file);
            EXPECT_EQ(f["bytes"].number, double(bytes)) << file;
            if (bytes <= chunk) {
                EXPECT_EQ(f["sha256"].string, provenance::sha256_file(file)) << file;
                continue;
            }
            const file_hash::Hash expected = file_hash::of_file(file, chunk);
            EXPECT_FALSE(f.has("sha256")) << file;
            EXPECT_EQ(f["sha256_tree"].string, expected.sha256_tree) << file;
            EXPECT_EQ(f["chunk_bytes"].number, double(chunk)) << file;
            ASSERT_EQ(f["chunks"].array.size(), file_hash::n_chunks(bytes, chunk)) << file;
            for (size_t c = 0; c < expected.chunks.size(); c++) EXPECT_EQ(f["chunks"].array[c].string, expected.chunks[c]);
            trees.insert(r["kind"].string);
        }
    }
    EXPECT_TRUE(trees.contains("restart"));
    EXPECT_EQ(trees.contains("vtkhdf"), vtkhdf);
}

TEST(MPITest, HDF5OutputDoesNotDependOnTheRankCount) {
    // Cells and nodes of every rank land at their global ids: triangles and
    // quads, vectors, statistics and species
    if (!have_hdf5()) GTEST_SKIP() << "built without HDF5";
    if (comm::size() > 1 && !have_parallel_hdf5()) GTEST_SKIP() << "needs parallel HDF5";
#ifdef Mallard_HAS_HDF5
    const std::string file = write_temp_shared("mallard_mpi_h5_output.msh", jittered_mixed_mesh(16));
    std::string input = box_input("cartesian", "type = \"MUSCL\"\n", EULER,
                                  bcs("type = \"outlet_extrapolation\"\n", "type = \"symmetry\"\n",
                                      "type = \"wall_adiabatic\"\n", "type = \"outlet_extrapolation\"\n"), 6);
    const std::string generated = "type = \"cartesian\"\nNx = 24\nNy = 18\nLx = 1.0\nLy = 0.8\n";
    input.replace(input.find(generated), generated.size(), "type = \"file\"\nfilename = \"" + file + "\"\n");
    expect_hdf5_output_matches_serial(input + "[statistics]\ninterval = 2\nfields = [\"P\"]\n",
                                      "interval = 3\nfields = [\"RHO\", \"U\", \"P\", \"MEAN_P\"]\n",
                                      io_dir() + "_hdf5", {0, 3, 6});
    std::string mixture = mixture_input("", "type = \"MUSCL\"\n", "", "euler");
    mixture.replace(mixture.find("n_steps = 20"), 12, "n_steps = 4");
    expect_hdf5_output_matches_serial(mixture, "interval = 4\nfields = [\"T\", \"Y_*\"]\n",
                                      io_dir() + "_hdf5_species", {0, 4});
#endif
}

TEST(MPITest, VTKHDFOutputDoesNotDependOnTheRankCount) {
    // Every rank writes its cells and zone faces at their global places:
    // triangles and quads, a region's cells, a boundary zone, a cut plane, a
    // series of one file, compression, and curved cells with their quadratic nodes
    if (!have_hdf5()) GTEST_SKIP() << "built without HDF5";
    if (comm::size() > 1 && !have_parallel_hdf5()) GTEST_SKIP() << "needs parallel HDF5";
#ifdef Mallard_HAS_HDF5
    const std::string file = write_temp_shared("mallard_mpi_vtkhdf.msh", jittered_mixed_mesh(16));
    std::string input = box_input("cartesian", "type = \"MUSCL\"\n", EULER,
                                  bcs("type = \"outlet_extrapolation\"\n", "type = \"symmetry\"\n",
                                      "type = \"wall_adiabatic\"\n", "type = \"outlet_extrapolation\"\n"), 6);
    const std::string generated = "type = \"cartesian\"\nNx = 24\nNy = 18\nLx = 1.0\nLy = 0.8\n";
    input.replace(input.find(generated), generated.size(), "type = \"file\"\nfilename = \"" + file + "\"\n");
    const std::string zlib = have_hdf5_deflate() ? "compression = \"zlib\"\n" : "";
    expect_vtkhdf_output_matches_serial(input + "[statistics]\ninterval = 2\nfields = [\"P\"]\n",
                                        "interval = 3\nseries = false\nfields = [\"RHO\", \"U\", \"P\", \"MEAN_P\"]\n" + zlib,
                                        io_dir() + "_vtkhdf", {"_000000", "_000003", "_000006"});
    expect_vtkhdf_output_matches_serial(input, "interval = 3\nfields = [\"RHO\", \"U\"]\n",
                                        io_dir() + "_vtkhdf_series", {""});
    expect_vtkhdf_output_matches_serial(input,
                                        "interval = 3\nfields = [\"P\", \"U\"]\n" + zlib +
                                            "regions = [{type = \"disk\", center = [0.5, 0.4], radius = 0.25}, \"bottom\", "
                                            "{type = \"cut_plane\", point = [0.45, 0.4], normal = [1.0, 0.3]}]\n",
                                        io_dir() + "_vtkhdf_regions", {"_0", "_bottom", "_2"});
    const std::string annulus = write_temp_shared("mallard_mpi_vtkhdf_annulus.msh", annulus_gmsh(3, 40, 1, true));
    expect_vtkhdf_output_matches_serial(
        "[run]\nn_steps = 2\ncfl = 0.3\n[mesh]\ntype = \"file\"\nfilename = \"" + annulus + "\"\n"
        "[[mesh.curved]]\nzone = \"inner\"\ntype = \"circle\"\ncenter = [0.0, 0.0]\nradius = 1.0\n"
        "[[mesh.curved]]\nzone = \"outer\"\ntype = \"circle\"\ncenter = [0.0, 0.0]\nradius = 1.384\n"
        "[initialize]\ntype = \"analytical\"\nrho = \"1.0 + 0.1 * x\"\nu = [\"0.0\", \"0.0\"]\np = \"1.0\"\n"
        "[[boundaries]]\nname = \"inner\"\ntype = \"wall_adiabatic\"\n[[boundaries]]\nname = \"outer\"\n"
        "type = \"symmetry\"\n[numerics]\nriemann_solver = \"HLLC\"\n[numerics.face_reconstruction]\n"
        "type = \"MUSCL\"\n[physics]\ntype = \"euler\"\ngamma = 1.4\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\n"
        "[output]\ncheck_interval = 1000000\n",
        "interval = 2\nseries = false\nfields = [\"RHO\"]\n", io_dir() + "_vtkhdf_curved", {"_000000", "_000002"});
#endif
}

TEST(MPITest, GraphPartitionIsBalancedAndMatchesSerial) {
    if (!have_graph_partitioner()) GTEST_SKIP() << "built without a graph partitioner";
    const std::string input =
        box_input("cartesian_tri", "type = \"TENO\"\norder = 4\n", EULER,
                  bcs("type = \"outlet_extrapolation\"\n", "type = \"symmetry\"\n", "type = \"wall_adiabatic\"\n",
                      "type = \"outlet_extrapolation\"\n"),
                  10) +
        "[parallel]\npartitioner = \"graph\"\n";
    expect_matches_serial(input);
    Solver solver;
    solver.init(parse_toml(input));
    if (!solver.is_distributed()) return;
    const uint64_t n_owned = solver.get_distribution().n_owned;
    const uint64_t n_global = solver.get_mesh()->n_global_cells;
    EXPECT_LE(comm::allreduce(n_owned, comm::Op::MAX), 1.03 * static_cast<double>(n_global) / comm::size() + 1);
}

TEST(MPITest, MultiJaggedPartitionCutsABoxIntoBlocksAndMatchesSerial) {
    const std::string input =
        box_input("cartesian", "type = \"TENO\"\norder = 4\n", EULER,
                  bcs("type = \"outlet_extrapolation\"\n", "type = \"symmetry\"\n", "type = \"wall_adiabatic\"\n",
                      "type = \"outlet_extrapolation\"\n"),
                  10) +
        "[parallel]\npartitioner = \"multijagged\"\n";
    expect_matches_serial(input);
    Solver solver;
    solver.init(parse_toml(input));
    if (!solver.is_distributed()) return;
    const uint32_t n_owned = solver.get_distribution().n_owned;
    const uint64_t n_global = solver.get_mesh()->n_global_cells;
    EXPECT_LE(comm::allreduce(uint64_t(n_owned), comm::Op::MAX), n_global / uint64_t(comm::size()) + 2);
    // 24 x 18 cells: a grid of blocks that divides them is cut by straight lines only
    const auto shape = grid_shape(comm::size(), {1.0 - 1.0 / 24, 0.8 - 0.8 / 18});
    if (24 % shape[0] != 0 || 18 % shape[1] != 0) return;
    const auto & mesh = *solver.get_mesh();
    uint64_t cut = 0;
    for (uint32_t f = 0; f < mesh.n_faces; f++) {
        const int32_t a = mesh.h_cells_of_face(f, 0), b = mesh.h_cells_of_face(f, 1);
        cut += b >= 0 && (uint32_t(a) < n_owned) != (uint32_t(b) < n_owned);
    }
    EXPECT_EQ(comm::allreduce(cut, comm::Op::SUM) / 2, uint64_t((shape[0] - 1) * 18 + (shape[1] - 1) * 24));
}

TEST(MPITest, TENOCacheOfEachRankReproducesItsSetupAndHalo) {
    const std::string cache = (scratch_dir() / "mallard_mpi_teno_cache.bin").string();
    const std::string rank_file =
        comm::size() > 1 ? cache + ".r" + std::to_string(comm::rank()) + "-of-" + std::to_string(comm::size()) : cache;
    std::filesystem::remove(rank_file);
    comm::barrier();
    auto input = [&](const std::string & partitioner) {
        return box_input("cartesian_tri", "type = \"TENO\"\norder = 4\ncache_file = \"" + cache + "\"\n", EULER,
                         bcs("type = \"outlet_extrapolation\"\n", "type = \"outlet_extrapolation\"\n", "type = \"symmetry\"\n",
                             "type = \"symmetry\"\n"), 5) +
               "[parallel]\npartitioner = \"" + partitioner + "\"\n";
    };
    struct Run {
        std::vector<double> U;
        int halo_layers;
    };
    auto run = [&](const std::string & partitioner) {
        Solver solver;
        solver.init(parse_toml(input(partitioner)));
        solver.run();
        solver.copy_device_to_host();
        Run out{{}, solver.get_distribution().halo_layers};
        for (uint32_t c = 0; c < solver.get_mesh()->n_owned(); c++) {
            FOR_I_CONSERVATIVE out.U.push_back(static_cast<double>(solver.h_conservatives(c, i)));
        }
        return out;
    };

    const Run fresh = run("hilbert");
    ASSERT_TRUE(std::filesystem::exists(rank_file));
    const auto written = std::filesystem::last_write_time(rank_file);
    // Starts from the recorded halo depth, so the setup runs once
    const Run cached = run("hilbert");
    EXPECT_EQ(std::filesystem::last_write_time(rank_file), written);  // Loaded, not rewritten
    EXPECT_EQ(cached.halo_layers, fresh.halo_layers);
    ASSERT_EQ(cached.U.size(), fresh.U.size());
    size_t n_diff = 0;
    for (size_t i = 0; i < fresh.U.size(); i++) n_diff += std::memcmp(&fresh.U[i], &cached.U[i], sizeof(double)) != 0;
    EXPECT_EQ(n_diff, 0u) << "on rank " << comm::rank() << " of " << comm::size();

    // Another partition of the same mesh has other local meshes: recomputed.
    // Graph partitions repeat too, so their caches are reused.
    if (comm::size() > 1 && have_graph_partitioner()) {
        run("graph");
        const auto graph_written = std::filesystem::last_write_time(rank_file);
        EXPECT_NE(graph_written, written);
        run("graph");
        EXPECT_EQ(std::filesystem::last_write_time(rank_file), graph_written);
    }
    comm::barrier();
    std::filesystem::remove(rank_file);
}

TEST(MPITest, RunFromHDF5MeshFileMatchesSerial) {
    if (!have_hdf5()) GTEST_SKIP() << "built without HDF5";
    if (comm::size() > 1 && !have_parallel_hdf5()) GTEST_SKIP() << "needs parallel HDF5 to write the mesh";
    const std::string file = (scratch_dir() / "mallard_mpi_mesh.h5").string();
    write_mesh_h5(file, read_mesh_block(parse_toml("[mesh]\ntype = \"cartesian_tri\"\nNx = 24\nNy = 18\n"
                                                   "Lx = 1.0\nLy = 0.8\n")));
    comm::barrier();
    std::string input = box_input("cartesian_tri", "type = \"MUSCL\"\n", EULER,
                                  bcs("type = \"outlet_extrapolation\"\n", "type = \"symmetry\"\n",
                                      "type = \"wall_adiabatic\"\n", "type = \"outlet_extrapolation\"\n"), 10);
    const std::string generated = "type = \"cartesian_tri\"\nNx = 24\nNy = 18\nLx = 1.0\nLy = 0.8\n";
    input.replace(input.find(generated), generated.size(), "type = \"file\"\nfilename = \"" + file + "\"\n");
    expect_matches_serial(input);
    comm::barrier();
}

TEST(MPITest, CurvedWallsMatchSerial) {
    // Walls from P3 lines of the file, or projected onto circles (in closed
    // form, and by closest points on an implicit circle and an ellipse of
    // equal axes); the HDF5 copy of the file keeps the P3 lines
    const std::string closed = "[[mesh.curved]]\nzone = \"inner\"\ntype = \"circle\"\ncenter = [0.0, 0.0]\nradius = 1.0\n"
                               "[[mesh.curved]]\nzone = \"outer\"\ntype = \"circle\"\ncenter = [0.0, 0.0]\nradius = 1.384\n";
    const std::string general = "[[mesh.curved]]\nzone = \"inner\"\ntype = \"implicit\"\nfilled = false\nf = \"x^2 + y^2 - 1\"\n"
                                "[[mesh.curved]]\nzone = \"outer\"\n"
                                "type = \"ellipse\"\ncenter = [0.0, 0.0]\nsemi_axes = [1.384, 1.384]\n";
    for (const auto & [order, shapes] : {std::pair{1, closed}, std::pair{1, general}, std::pair{3, std::string()}}) {
        const std::string file =
            write_temp_shared("mallard_mpi_annulus_" + std::to_string(order) + ".msh", annulus_gmsh(5, 60, order, order == 3));
        std::string input = box_input("cartesian", "type = \"TENO\"\norder = 5\ncurved_mirrors = false\n", EULER,
                                      "[[boundaries]]\nname = \"inner\"\ntype = \"symmetry\"\n"
                                      "[[boundaries]]\nname = \"outer\"\ntype = \"wall_adiabatic\"\n", 10);
        const size_t a = input.find("type = \"cartesian\""), b = input.find("[initialize]");
        input.replace(a, b - a, "type = \"file\"\nfilename = \"" + file + "\"\n" + shapes);
        expect_matches_serial(input, [](const Solver & s) {
            EXPECT_TRUE(s.get_mesh()->curved_geometry);
            expect_halo_geometry_matches_owners(s);
        });
        if (order == 3 && have_hdf5() && (comm::size() == 1 || have_parallel_hdf5())) {
            const std::string h5 = (scratch_dir() / "mallard_mpi_annulus_3.h5").string();
            write_mesh_h5(h5, read_file_block(file));
            std::string from_h5 = input;
            from_h5.replace(from_h5.find(file), file.size(), h5);
            expect_matches_serial(from_h5, [](const Solver & s) { EXPECT_TRUE(s.get_mesh()->curved_geometry); });
        }
    }
    comm::barrier();
}

TEST(MPITest, AxisymmetricCurvedWallsMatchSerial) {
    // The meridian half-plane of a spherical shell, walls projected onto the
    // circles or P2 lines of the file: revolved curved cells and faces, the
    // r-weighted flux points and TENO's curved source rules of halo cells
    const std::string closed = "[[mesh.curved]]\nzone = \"inner\"\ntype = \"circle\"\ncenter = [0.0, 0.0]\nradius = 1.0\n"
                               "[[mesh.curved]]\nzone = \"outer\"\ntype = \"circle\"\ncenter = [0.0, 0.0]\nradius = 2.0\n";
    const std::string boundaries = "[[boundaries]]\nname = \"axis\"\ntype = \"symmetry\"\n"
                                   "[[boundaries]]\nname = \"inner\"\ntype = \"wall_adiabatic\"\n"
                                   "[[boundaries]]\nname = \"outer\"\ntype = \"symmetry\"\n";
    const std::string blast = "exp(-40 * ((x + 0.5)^2 + (y - 1.3)^2))";
    for (const auto & [order, shapes] : {std::pair{1, closed}, std::pair{2, std::string()}}) {
        const std::string file = write_temp_shared("mallard_mpi_half_annulus_" + std::to_string(order) + ".msh",
                                                   half_annulus_gmsh(5, 15, 1.0, 2.0, order, order == 2));
        for (const std::string recon : {"type = \"TENO\"\norder = 4\n", "type = \"MUSCL\"\n"}) {
            std::string input = box_input("cartesian", recon, NS + "axisymmetric = true\n", boundaries, 10);
            const size_t a = input.find("type = \"cartesian\""), b = input.find("[initialize]");
            input.replace(a, b - a, "type = \"file\"\nfilename = \"" + file + "\"\n" + shapes);
            const std::string centered = "exp(-40 * ((x - 0.35)^2 + (y - 0.45)^2))";
            for (size_t at; (at = input.find(centered)) != std::string::npos;) input.replace(at, centered.size(), blast);
            expect_matches_serial(input, [](const Solver & s) {
                EXPECT_TRUE(s.get_mesh()->curved_geometry);
                EXPECT_TRUE(s.get_mesh()->axisymmetric);
                expect_halo_geometry_matches_owners(s);
            });
        }
    }
    comm::barrier();
}

TEST(MPITest, RemapDoesNotDependOnTheRankCount) {
    // Restart files of a coarse triangle run and of a reacting mixture, each
    // remapped to a quad mesh of another size: contributions are summed by
    // source cell id, so no partition of either mesh changes a bit
    const std::string dir = io_dir() + "_remap";
    if (comm::is_root()) std::filesystem::remove_all(dir);
    comm::barrier();
    {
        Solver coarse;
        coarse.init(parse_toml(restart_case(5, "[[write_data]]\nprefix = \"" + dir +
                                                   "/c\"\nformat = \"restart\"\ninterval = 5\n")));
        coarse.run();
    }
    std::string mixture = mixture_input("", "type = \"MUSCL\"\n", "[chemistry]\n", "euler");
    mixture.replace(mixture.find("n_steps = 20"), 12, "n_steps = 5");
    {
        Solver coarse;
        coarse.init(parse_toml(mixture + "[[write_data]]\nprefix = \"" + dir +
                               "/m\"\nformat = \"restart\"\ninterval = 5\n"));
        coarse.run();
    }
    comm::barrier();
    auto remapped = [](std::string input, const std::string & init, const std::string & source) {
        const size_t at = input.find("[initialize]\n");
        const size_t end = input.find("[[boundaries]]", at);
        input.replace(at, end - at, "[initialize]\n" + init + "[initialize.mesh]\n" + source);
        input.replace(input.find("type = \"cartesian_tri\""), 22, "type = \"cartesian\"");
        input.replace(input.find("Nx = 24"), 7, "Nx = 31");
        return input;
    };
    expect_matches_serial(remapped(restart_case(8, ""),
                                   "type = \"remap\"\nfile = \"" + dir + "/c_000005.restart\"\ndegree = 3\n",
                                   "type = \"cartesian_tri\"\nNx = 24\nNy = 18\nLx = 1.0\nLy = 0.8\n"));
    mixture.replace(mixture.find("n_steps = 5"), 11, "n_steps = 7");
    expect_matches_serial(remapped(mixture, "type = \"remap\"\nfile = \"" + dir + "/m_000005.restart\"\n",
                                   "type = \"cartesian_tri\"\nNx = 24\nNy = 8\nLx = 1.0\nLy = 0.3\n"));
    comm::barrier();
}
