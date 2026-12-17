/**
 * @file format_compat_test.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Restart and mesh files written by past releases (test/data/formats)
 *        are read, and files of newer format versions are rejected clearly.
 * @version 0.9
 * @date 2026-10-16
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <type_traits>
#include <vector>

#include <toml.hpp>

#include "build_info.h"
#include "compression.h"
#include "data_paths.h"
#include "data_writer.h"
#include "file_format.h"
#include "mesh_block.h"
#include "scratch.h"
#include "solver.h"
#include "test_fixtures.h"
#ifdef Mallard_HAS_HDF5
#include "hdf5_util.h"
#endif

namespace {

namespace fs = std::filesystem;

const fs::path FORMATS = fs::path(source_dir()) / "test" / "data" / "formats";

/** @brief Releases with fixtures, and the restart format version each case was written in. */
struct Fixture {
    std::string release, name;
    uint32_t version;
};

[[maybe_unused]] const std::vector<Fixture> RESTART_FIXTURES = {
    {"v0.6.0", "gas", 2},   {"v0.6.0", "statistics", 3}, {"v0.6.0", "mixture", 2},
    {"v0.7.0", "gas", 2},   {"v0.7.0", "statistics", 3}, {"v0.7.0", "mixture", 2}, {"v0.7.0", "nscbc", 4},
    {"v0.8.0", "gas", 2},   {"v0.8.0", "statistics", 3}, {"v0.8.0", "mixture", 2}, {"v0.8.0", "nscbc", 4},
    {"v0.10.0", "gas", 7},  {"v0.10.0", "statistics", 7}, {"v0.10.0", "mixture", 7}, {"v0.10.0", "nscbc", 7},
};

/** @brief Whether a release (vX.Y.Z) is older than another. */
[[maybe_unused]] bool older(const std::string & release, const std::string & than) {
    const auto parts = [](const std::string & r) {
        std::array<int, 3> v{};
        std::sscanf(r.c_str(), "v%d.%d.%d", &v[0], &v[1], &v[2]);
        return v;
    };
    return parts(release) < parts(than);
}

/** @brief The fixture's input, without output; from a restart file if one is given, as that release ran it. */
[[maybe_unused]] Input fixture_input(const std::string & name, const fs::path & restart = {},
                                     const std::string & release = "") {
    Input input = parse_input((FORMATS / (name + ".toml")).string());
    input.as_table().erase("write_data");
    auto & physics = input.at("physics");
    if (physics.contains("mechanism")) {
        physics["mechanism"] = (FORMATS / physics.at("mechanism").as_string()).lexically_normal().string();
    }
    // Releases before 0.10.0 took the chemistry's half steps separately
    if (input.contains("chemistry") && older(release, "v0.10.0")) input["chemistry"]["fuse_half_steps"] = false;
    if (!restart.empty()) {
        Input init(Input::table_type{});
        init["type"] = "restart";
        init["file"] = restart.string();
        input["initialize"] = init;
    }
    return input;
}

/** @brief Each conserved variable and species density of every cell, after init (and the run's steps if run). */
[[maybe_unused]] std::vector<std::vector<double>> solver_state(const Input & input, bool run) {
    Solver solver;
    solver.set_distributed(false);
    solver.init(input);
    if (run) {
        solver.run();
        solver.copy_device_to_host();
    }
    const uint32_t n_cells = solver.get_mesh()->n_cells;
    const size_t n_species = solver.h_species.is_allocated() ? solver.h_species.extent(1) : 0;
    std::vector<std::vector<double>> state(N_CONSERVATIVE + n_species, std::vector<double>(n_cells));
    for (uint32_t i = 0; i < n_cells; i++) {
        for (uint32_t v = 0; v < N_CONSERVATIVE; v++) state[v][i] = double(solver.h_conservatives(i, v));
        for (size_t k = 0; k < n_species; k++) state[N_CONSERVATIVE + k][i] = double(solver.h_species(i, k));
    }
    return state;
}

[[maybe_unused]] uint32_t restart_version(const fs::path & file) {
    std::ifstream in(file, std::ios::binary);
    char header[20];
    in.read(header, sizeof(header));
    uint32_t version;
    std::memcpy(&version, header + 16, sizeof(version));
    return version;
}

template <typename F>
std::string error_of(F && f) {
    try {
        f();
    } catch (const std::exception & e) {
        return e.what();
    }
    return "";
}

} // namespace

TEST(FormatCompatTest, RestartFilesOfPastReleasesStartARun) {
    if constexpr (N_DIM != 2 || !std::is_same_v<rtype, double>) {
        GTEST_SKIP() << "2D double-precision fixtures";
    } else {
        for (const Fixture & f : RESTART_FIXTURES) {
            SCOPED_TRACE(f.release + "/" + f.name);
            const fs::path first = FORMATS / f.release / (f.name + "_000000.restart");
            const fs::path last = FORMATS / f.release / (f.name + "_000002.restart");
            ASSERT_EQ(restart_version(last), f.version);

            // Step 0 holds the analytical initial state, which 2D builds compute the same since 0.5 up
            // to the quadrature error of quadrilaterals (averaged from their vertex average since 0.9,
            // #436); step 2 the two steps this build takes from it, up to the round-off of scheme changes.
            // The mixture of releases before 0.11.0 ran with every species bound on the cell's shared
            // limiter: bounds on the species' own slopes (#1169) put the cells at its ignition front back at
            // second order, which moves the energy by 2.1e-5 and the momentum by 1.2e-5.
            // The nscbc inlet of releases before 0.11.0 took transverse terms (beta = M, #1179): leaving
            // them out moves the momentum by 1.5e-6.
            // Running to step 2 from step 2 applies a pending chemistry half step (fused since 0.10.0).
            const auto analytical = solver_state(fixture_input(f.name), false);
            const auto from_first = solver_state(fixture_input(f.name, first), false);
            const auto from_last = solver_state(fixture_input(f.name, last, f.release), true);
            const auto rerun = solver_state(fixture_input(f.name, first, f.release), true);
            ASSERT_EQ(from_first.size(), analytical.size());
            auto size_of = [](const std::vector<double> & x) {
                double m = 0;
                for (double value : x) m = std::max(m, std::abs(value));
                return m;
            };
            const double tolerance = !older(f.release, "v0.11.0") ? 1e-10
                                     : f.name == "mixture"            ? 1e-4
                                     : f.name == "nscbc"              ? 3e-6
                                                                      : 1e-10;
            bool moved = false;
            for (size_t v = 0; v < analytical.size(); v++) {
                // Species densities, some zero everywhere, compare with the density
                const double size = std::max(size_of(analytical[v]), v < N_CONSERVATIVE ? 0.0 : size_of(analytical[0]));
                for (size_t i = 0; i < analytical[v].size(); i++) {
                    ASSERT_NEAR(from_first[v][i], analytical[v][i], 1e-7 * size) << "variable " << v << ", cell " << i;
                    ASSERT_NEAR(from_last[v][i], rerun[v][i], tolerance * size) << "variable " << v << ", cell " << i;
                    moved = moved || from_last[v][i] != from_first[v][i];
                }
            }
            EXPECT_TRUE(moved);

            const RestartData data = read_restart(last.string());
            EXPECT_EQ(data.step, 2u);
            EXPECT_GT(data.t, 0.0);
            if (f.name == "statistics") {
                EXPECT_NE(data.find("MEAN_RHO"), nullptr);
                EXPECT_NE(data.find("COV_P_P"), nullptr);
                EXPECT_FALSE(data.attributes.empty());
            }
            if (f.name == "mixture") {
                EXPECT_NE(data.find("RHOY_H2"), nullptr);
            }
            // One face per boundary edge of the inlet and the outlet (Ny = 5 each)
            if (f.name == "nscbc") {
                EXPECT_EQ(data.faces.keys.size(), 10u);
            }
        }
    }
}

TEST(FormatCompatTest, UnreadableVersionsNameThisBuildsVersion) {
    for (const int64_t version : {int64_t{0}, int64_t{99}}) {
        const std::string error =
            error_of([&] { file_format::check_version(file_format::RESTART, "gas.restart", version); });
        EXPECT_NE(error.find("Mallard " + mallard_version() + " reads restart files"), std::string::npos) << error;
    }
}

TEST(FormatCompatTest, RestartFilesOfANewerFormatAreRejectedClearly) {
    if constexpr (N_DIM != 2) {
        GTEST_SKIP() << "2D fixtures";
    } else {
        const fs::path file = rank_scratch_dir() / "mallard_newer.restart";
        fs::copy_file(FORMATS / "v0.8.0" / "gas_000000.restart", file, fs::copy_options::overwrite_existing);
        {
            std::fstream out(file, std::ios::in | std::ios::out | std::ios::binary);
            const uint32_t version = 99;
            out.seekp(16);
            out.write(reinterpret_cast<const char *>(&version), sizeof(version));
        }
        const std::string error = error_of([&] { read_restart(file.string()); });
        EXPECT_NE(error.find("format version 99 is from a newer Mallard"), std::string::npos) << error;
        EXPECT_NE(error.find("reads restart files of versions 1 to 7"), std::string::npos) << error;
        fs::remove(file);
    }
}

TEST(FormatCompatTest, RestartIncompatibilitiesNameEachReasonThisBuildCannotContinue) {
    RestartHeader h;
    h.version = static_cast<uint32_t>(file_format::RESTART.version);
    h.real_size = sizeof(rtype);
    h.names.assign(CONSERVATIVE_NAMES.begin(), CONSERVATIVE_NAMES.end());
    h.names.emplace_back("Y_O2");
    EXPECT_EQ(restart_incompatibilities(h, "gas.restart"), std::vector<std::string>{});
    const auto expect_only = [](const RestartHeader & changed, const std::string & reason) {
        const std::vector<std::string> why = restart_incompatibilities(changed, "gas.restart");
        ASSERT_EQ(why.size(), 1u) << reason;
        EXPECT_NE(why[0].find(reason), std::string::npos) << why[0];
    };
    // A newer format's header is read no further than its version
    RestartHeader newer;
    newer.version = h.version + 1;
    expect_only(newer, "restart format version " + std::to_string(newer.version) + " is from a newer Mallard");
    RestartHeader precision = h;
    precision.real_size = sizeof(rtype) == 8 ? 4 : 8;
    expect_only(precision, "different floating-point precision");
    RestartHeader dimension = h;
    if constexpr (N_DIM == 3) {
        std::erase(dimension.names, "RHOU_Z");
    } else {
        dimension.names.emplace_back("RHOU_Z");
    }
    expect_only(dimension, "holds a " + std::to_string(5 - N_DIM) + "D run, but Mallard was built with Mallard_DIM = " +
                               std::to_string(N_DIM));
    RestartHeader energy = h;
    std::erase(energy.names, "RHOE");
    expect_only(energy, "has no variable RHOE");
    RestartHeader compressed = h;
    compressed.chunk_cells = 4096;
    if (compression::have_zlib()) {
        EXPECT_EQ(restart_incompatibilities(compressed, "gas.restart"), std::vector<std::string>{});
    } else {
        expect_only(compressed, "needs a build with zlib");
    }
}

TEST(FormatCompatTest, RestartFilesOfAnotherBuildNameTheDifference) {
    const std::string error = error_of([] { read_restart((FORMATS / "v0.8.0" / "gas_000000.restart").string()); });
    // The precision is checked first
    if constexpr (!std::is_same_v<rtype, double>) {
        EXPECT_NE(error.find("different floating-point precision"), std::string::npos) << error;
    } else if constexpr (N_DIM != 2) {
        EXPECT_NE(error.find("holds a 2D run"), std::string::npos) << error;
    } else {
        EXPECT_EQ(error, "");
    }
}

#ifdef Mallard_HAS_HDF5

namespace {

[[maybe_unused]] void expect_same_mesh(const MeshBlock & a, const MeshBlock & b) {
    EXPECT_EQ(a.cell_offsets, b.cell_offsets);
    EXPECT_EQ(a.cell_nodes, b.cell_nodes);
    EXPECT_EQ(a.node_coords, b.node_coords);
    EXPECT_EQ(a.face_offsets, b.face_offsets);
    EXPECT_EQ(a.face_nodes, b.face_nodes);
    EXPECT_EQ(a.face_zone, b.face_zone);
    EXPECT_EQ(a.zone_names, b.zone_names);
    EXPECT_EQ(a.face_high_order_offsets, b.face_high_order_offsets);
    EXPECT_EQ(a.face_high_order_nodes, b.face_high_order_nodes);
}

} // namespace

TEST(FormatCompatTest, MeshFilesOfPastReleasesAreRead) {
    if (comm::size() > 1) GTEST_SKIP() << "compares whole meshes with a generated one, which ranks split";
    if constexpr (N_DIM != 2 || !std::is_same_v<rtype, double>) {
        GTEST_SKIP() << "2D fixtures, compared with double-precision meshes";
    } else {
        const MeshBlock generated = read_mesh_block(fixture_input("gas"));
        for (const std::string release : {"v0.6.0", "v0.7.0", "v0.8.0", "v0.10.0"}) {
            SCOPED_TRACE(release);
            expect_same_mesh(read_mesh_h5((FORMATS / release / "mesh.h5").string(), true), generated);
        }
        // Curved boundaries: the second-order nodes of the walls
        const MeshBlock annulus = read_file_block((FORMATS / "annulus.msh").string());
        for (const std::string release : {"v0.8.0", "v0.10.0"}) {
            SCOPED_TRACE(release);
            const MeshBlock curved = read_mesh_h5((FORMATS / release / "curved_mesh.h5").string(), true);
            ASSERT_FALSE(curved.face_high_order_nodes.empty());
            expect_same_mesh(curved, annulus);
        }
    }
}

TEST(FormatCompatTest, MeshFilesOfANewerFormatAreRejectedClearly) {
    if constexpr (N_DIM != 2) {
        GTEST_SKIP() << "2D fixtures";
    } else {
        const fs::path file = rank_scratch_dir() / "mallard_newer_mesh.h5";
        fs::copy_file(FORMATS / "v0.8.0" / "mesh.h5", file, fs::copy_options::overwrite_existing);
        {
            h5::Handle h(H5Fopen(file.string().c_str(), H5F_ACC_RDWR, H5P_DEFAULT), H5Fclose, "H5Fopen");
            h5::Handle root(H5Gopen2(h, "/", H5P_DEFAULT), H5Gclose, "H5Gopen2");
            h5::check(H5Adelete(root, "version"), "H5Adelete");
            h5::write_int_attribute(root, "version", 99);
        }
        const std::string error = error_of([&] { read_mesh_h5(file.string(), true); });
        EXPECT_NE(error.find("format version 99 is from a newer Mallard"), std::string::npos) << error;
        EXPECT_NE(error.find("reads HDF5 mesh files of version 1."), std::string::npos) << error;
        fs::remove(file);
    }
}

#endif
