/**
 * @file region_snapshots_test.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief [[write_data]] of regions: volumes as subsets of the mesh; surfaces,
 *        curves, points and boundary zones as the probes of them write them.
 * @version 0.1
 * @date 2026-10-30
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include <gtest/gtest.h>
#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <numbers>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "comm.h"
#include "data_paths.h"
#include "input.h"
#include "mesh_block.h"
#include "region_input.h"
#include "scratch.h"
#include "solver.h"
#include "step_graph_guard.h"
#include "test_fixtures.h"
#include "test_utils.h"

#ifdef Mallard_HAS_HDF5
#include "hdf5_output.h"
#include "hdf5_util.h"
#endif

namespace {

std::string point(double x, double y, double z) {
    std::ostringstream s;
    s << "[" << x << ", " << y << (N_DIM == 3 ? ", " + std::to_string(z) : "") << "]";
    return s.str();
}

std::string fresh_dir(const std::string & name) {
    const std::string dir = (scratch_dir() / ("region_snapshots_" + name)).string();
    comm::barrier();
    if (comm::is_root()) std::filesystem::remove_all(dir);
    comm::barrier();
    return dir;
}

std::string read_all(const std::string & file) {
    std::ifstream in(file);
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

/** @brief A box of extrapolation boundaries but a symmetric bottom, with smooth fields. */
std::string box_case(const std::string & mesh, const std::string & recon, const std::string & extra,
                     const std::string & run = "n_steps = 4\ndt = 2.0e-3\n") {
    std::ostringstream s;
    s << "[run]\n" << run << "[mesh]\ntype = \"" << mesh << "\"\nNx = 8\nNy = 6\nLx = 1.0\nLy = 1.0\n"
      << (N_DIM == 3 ? "Nz = 4\nLz = 1.0\n" : "")
      << "[initialize]\ntype = \"analytical\"\nrho = \"1.0 + 0.2 * sin(2 * pi * x) * cos(pi * y)\"\n"
      << "u = " << (N_DIM == 3 ? "[\"0.3\", \"-0.1 * x\", \"0.2\"]" : "[\"0.3\", \"-0.1 * x\"]")
      << "\np = \"1.0 + 0.1 * x * y\"\n";
    const char * zones[6] = {"left", "right", "bottom", "top", "back", "front"};
    for (int k = 0; k < 2 * N_DIM; k++) {
        s << "[[boundaries]]\nname = \"" << zones[k] << "\"\ntype = \""
          << (k == 2 ? "symmetry" : "outlet_extrapolation") << "\"\n";
    }
    s << "[numerics]\nriemann_solver = \"HLLC\"\ntime_integrator = \"SSPRK3\"\n[numerics.face_reconstruction]\n" << recon
      << "[physics]\ntype = \"euler\"\ngamma = 1.4\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\n"
      << "[output]\ncheck_interval = 1000000\n" << extra;
    return s.str();
}

void run_case(const std::string & input) {
    Solver solver;
    solver.init(parse_toml(input));
    solver.run();
    comm::barrier();
}

/** @brief The keys of the regions of lower dimension the tests write, by name. */
std::map<std::string, std::string> sampled_regions() {
    std::map<std::string, std::string> r = {
        {"slice", "type = \"cut_plane\"\npoint = " + point(0.43, 0.5, 0.5) + "\nnormal = " + point(1.0, 0.4, 0.2) + "\n"},
        {"line", "type = \"line\"\nstart = " + point(0.1, 0.2, 0.3) + "\nend = " + point(0.9, 0.7, 0.6) + "\nn_points = 9\n"},
        {"pts", "type = \"points\"\npoints = [" + point(0.3, 0.3, 0.3) + ", " + point(0.7, 0.6, 0.4) + "]\n"},
    };
    if (N_DIM == 3) {
        r["surf"] = "type = \"surface\"\nx = \"0.2 + 0.6 * u\"\ny = \"0.3 + 0.4 * v\"\nz = \"0.5 + 0.1 * u * v\"\n"
                    "n_points = [4, 5]\n";
    }
    return r;
}


/**
 * @brief The appended raw arrays of an uncompressed VTU file, by name (Points,
 *        connectivity, offsets, types and the cell data).
 */
std::map<std::string, std::string> vtu_arrays(const std::string & filename) {
    const std::string text = read_all(filename);
    const std::string marker = "<AppendedData encoding=\"raw\">\n_";
    const size_t base = text.find(marker) + marker.size();
    std::map<std::string, std::string> arrays;
    for (size_t at = 0; (at = text.find("<DataArray", at)) < base; at++) {
        const size_t end = text.find("/>", at);
        const std::string tag = text.substr(at, end - at);
        const size_t name = tag.find("Name=\""), offset = tag.find("offset=\"");
        if (offset == std::string::npos) continue;
        const std::string key = name == std::string::npos ? "Points" : tag.substr(name + 6, tag.find('"', name + 6) - name - 6);
        size_t p = base + std::stoull(tag.substr(offset + 8));
        uint64_t n = 0;
        std::memcpy(&n, text.data() + p, sizeof(n));
        arrays[key] = text.substr(p + sizeof(n), n);
    }
    return arrays;
}

template <typename T>
std::vector<T> as(const std::string & bytes) {
    std::vector<T> values(bytes.size() / sizeof(T));
    std::memcpy(values.data(), bytes.data(), values.size() * sizeof(T));
    return values;
}

/** @brief Each cell's node coordinates, in the order of its connectivity. */
std::vector<std::vector<double>> cell_points(const std::vector<double> & points, const std::vector<int64_t> & connectivity,
                                             const std::vector<int64_t> & offsets, bool leading_zero) {
    std::vector<std::vector<double>> cells;
    int64_t first = 0;
    for (size_t c = leading_zero ? 1 : 0; c < offsets.size(); c++) {
        std::vector<double> x;
        for (int64_t k = first; k < offsets[c]; k++) {
            for (int d = 0; d < 3; d++) x.push_back(points[3 * size_t(connectivity[size_t(k)]) + size_t(d)]);
        }
        cells.push_back(x);
        first = offsets[c];
    }
    return cells;
}

/** @brief The region's cells (fraction > 0) of the solver's mesh, in global order, and every cell's fraction. */
std::pair<std::vector<uint32_t>, std::vector<double>> region_cells(const Solver & solver, const std::string & table) {
    const Input value = parse_toml("r = " + table + "\n").at("r");
    const region::Region region = region::read(value, "test");
    const std::vector<double> fractions = region::cell_fractions(*solver.get_mesh(), region);
    std::vector<uint32_t> cells;  // in global order, as files hold them
    for (uint32_t c : solver.get_mesh()->cells_by_global_id()) {
        if (c < solver.get_mesh()->n_owned() && fractions[c] > 0.0) cells.push_back(c);
    }
    return {cells, fractions};
}

} // namespace

TEST(RegionSnapshotsTest, ZonesCutPlanesSurfacesCurvesAndPointsAreWrittenAsTheirPointProbesWriteThem) {
    // The snapshot (one value per element) and the probe of a region share their
    // sampling code: the same point values (of the reconstruction) on the same geometry
    const std::string dir = fresh_dir("sampled");
    std::string names = "\"bottom\"";
    std::ostringstream s;
    s << "[regions]\n";
    for (const auto & [name, keys] : sampled_regions()) {
        std::string inline_keys = keys;
        for (size_t k; (k = inline_keys.find('\n')) != std::string::npos;) inline_keys.replace(k, 1, ", ");
        s << name << " = {" << inline_keys.substr(0, inline_keys.size() - 2) << "}\n";
        names += ", \"" + name + "\"";
    }
    const std::string variables = "fields = [\"RHO\", \"U\", \"P\"]\ninterval = 2\n";
    s << "[[write_data]]\nprefix = \"" << dir << "/s/s\"\nformat = \"vtu\"\nregions = [" << names << "]\n" << "high_order = false\n" << variables;
    auto probe = [&](const std::string & name, const std::string & format, const std::string & where) {
        const std::string sub = format == "vtp" ? "p" : "pk";
        s << "[[probes]]\nname = \"" << sub << "_" << name << "\"\nsampling = \"point\"\nformat = \"" << format
          << "\"\nfile = \"" << dir << "/" << sub << "/" << name << (format == "vtp" ? ".pvd" : ".vtkhdf") << "\"\n"
          << where << variables;
    };
    probe("named_slice", "vtp", "region = \"slice\"\n");
    probe("bottom", "vtp", "boundary = \"bottom\"\n");
    for (const auto & [name, keys] : sampled_regions()) probe(name, "vtp", keys);
#ifdef Mallard_HAS_HDF5
    s << "[[write_data]]\nprefix = \"" << dir << "/k/k\"\nformat = \"vtkhdf\"\nregions = [" << names << "]\n" << "high_order = false\n" << variables;
    probe("bottom", "vtkhdf", "boundary = \"bottom\"\n");
    for (const auto & [name, keys] : sampled_regions()) probe(name, "vtkhdf", keys);
#endif
    run_case(box_case("cartesian", "type = \"TENO\"\norder = 3\n", s.str()));
    if (!comm::is_root()) return;

    std::vector<std::string> all = {"bottom"};
    for (const auto & [name, keys] : sampled_regions()) all.push_back(name);
    for (const auto & name : all) {
        for (const char * step : {"_000000.vtp", "_000002.vtp", "_000004.vtp"}) {
            const std::string snapshot = read_all(dir + "/s/s_" + name + step);
            EXPECT_GT(snapshot.size(), 500u) << name << step;
            EXPECT_EQ(without_run_metadata(snapshot), without_run_metadata(read_all(dir + "/p/" + name + step))) << name << step;
        }
        EXPECT_TRUE(std::filesystem::exists(dir + "/s/s_" + name + ".pvd")) << name;
#ifdef Mallard_HAS_HDF5
        const auto snapshot = h5_all_datasets(dir + "/k/k_" + name + ".vtkhdf");
        EXPECT_GT(snapshot.size(), 8u) << name;
        EXPECT_EQ(snapshot, h5_all_datasets(dir + "/pk/" + name + ".vtkhdf")) << name;
#endif
    }
    EXPECT_EQ(without_run_metadata(read_all(dir + "/p/named_slice_000002.vtp")),
              without_run_metadata(read_all(dir + "/p/slice_000002.vtp")))
        << "a probe of a named region of lower dimension samples it as its type keys do";
}

TEST(RegionSnapshotsTest, ZonesCutPlanesSurfacesCurvesAndPointsDoNotDependOnTheRankCount) {
    const std::string dir = fresh_dir("ranks");
    auto input = [&](const std::string & sub) {
        std::ostringstream s;
        std::string names = "\"bottom\"";
        s << "[regions]\n";
        for (const auto & [name, keys] : sampled_regions()) {
            std::string inline_keys = keys;
            for (size_t k; (k = inline_keys.find('\n')) != std::string::npos;) inline_keys.replace(k, 1, ", ");
            s << name << " = {" << inline_keys.substr(0, inline_keys.size() - 2) << "}\n";
            names += ", \"" + name + "\"";
        }
        s << "[[write_data]]\nprefix = \"" << dir << "/" << sub << "/v\"\nformat = \"vtu\"\ninterval = 2\n"
          << "fields = [\"RHO\", \"U\", \"MASS_FLUX\", \"CFL\"]\nregions = [\"bottom\", \"slice\"" << (N_DIM == 3 ? ", \"surf\"" : "")
          << "]\n[[write_data]]\nprefix = \"" << dir << "/" << sub << "/c\"\nformat = \"vtu\"\ninterval = 2\n"
          << "fields = [\"RHO\", \"P\"]\nregions = [" << names << "]\n";
#ifdef Mallard_HAS_HDF5
        s << "[[write_data]]\nprefix = \"" << dir << "/" << sub << "/k\"\nformat = \"vtkhdf\"\ninterval = 2\n"
          << "fields = [\"RHO\", \"P\"]\nregions = [" << names << "]\n";
#endif
        return box_case(N_DIM == 3 ? "cartesian_tet" : "cartesian_tri", "type = \"MUSCL\"\n", s.str());
    };
    {
        Solver distributed;
        distributed.init(parse_toml(input("d")));
        distributed.run();
        Solver serial;
        serial.set_distributed(false);
        serial.init(parse_toml(input(serial_name("s"))));
        serial.run();
    }
    comm::barrier();
    if (!comm::is_root()) return;
    std::vector<std::string> files = {"v_bottom_000004.vtp", "v_slice_000004.vtp"};
    if (N_DIM == 3) files.push_back("v_surf_000004.vtp");
    files.push_back("c_bottom_000002.vtp");
    for (const auto & [name, keys] : sampled_regions()) files.push_back("c_" + name + "_000002.vtp");
    for (const auto & f : files) {
        const std::string serial = read_all(dir + "/s/" + f);
        EXPECT_GT(serial.size(), 500u) << f;
        EXPECT_EQ(without_run_metadata(read_all(dir + "/d/" + f)), without_run_metadata(serial)) << f << " on " << comm::size()
                                                                                             << " ranks";
    }
#ifdef Mallard_HAS_HDF5
    for (const auto & [name, keys] : sampled_regions()) {
        EXPECT_EQ(h5_all_datasets(dir + "/d/k_" + name + ".vtkhdf"), h5_all_datasets(dir + "/s/k_" + name + ".vtkhdf"))
            << name;
    }
    EXPECT_EQ(h5_all_datasets(dir + "/d/k_bottom.vtkhdf"), h5_all_datasets(dir + "/s/k_bottom.vtkhdf"));
#endif
}

TEST(RegionSnapshotsTest, AVolumeIsTheFullSnapshotRestrictedToTheCellsItCovers) {
    // Serial, where the files hold every cell at its global id (MPITest compares ranks)
    if (comm::size() > 1) GTEST_SKIP() << "serial";
    const std::string dir = (rank_scratch_dir() / "region_snapshots_volume").string();
    const std::string ball = std::string("{type = \"sphere\", center = ") + point(0.45, 0.5, 0.5) +
                             ", radius = 0.3, edge = 0.1}";
    const std::string variables = "fields = [\"RHO\", \"U\", \"P\"]\ninterval = 2\n";
    std::string writers = "[[write_data]]\nprefix = \"" + dir + "/flow\"\nformat = \"vtu\"\n" + variables +
                          "[[write_data]]\nprefix = \"" + dir + "/near\"\nformat = \"vtu\"\nregion = " + ball + "\n" + variables;
#ifdef Mallard_HAS_HDF5
    writers += "[[write_data]]\nprefix = \"" + dir + "/kflow\"\nformat = \"vtkhdf\"\nseries = false\n" + variables +
               "[[write_data]]\nprefix = \"" + dir + "/knear\"\nformat = \"vtkhdf\"\nseries = false\nregion = " + ball + "\n" + variables;
#endif
    const std::string input = box_case(N_DIM == 3 ? "cartesian_tet" : "cartesian_tri", "type = \"MUSCL\"\n", writers);
    Solver solver;
    solver.set_distributed(false);
    solver.init(parse_toml(input));
    solver.run();
    const auto [cells, fractions] = region_cells(solver, ball);
    ASSERT_GT(cells.size(), 4u);
    ASSERT_LT(cells.size(), size_t(solver.get_mesh()->n_owned()));
    size_t n_partial = 0;
    for (uint32_t c : cells) n_partial += fractions[c] < 1.0;
    EXPECT_GT(n_partial, 0u) << "cells across the edge";

    // Every array of the subset is the full one's at the region's cells, which keep their nodes
    auto check = [&](const std::vector<std::vector<double>> & full_cells, const std::vector<std::vector<double>> & near_cells,
                     const std::map<std::string, std::vector<rtype>> & full, const std::map<std::string, std::vector<rtype>> & near,
                     const std::vector<rtype> & fraction, const std::string & what) {
        ASSERT_EQ(near_cells.size(), cells.size()) << what;
        ASSERT_EQ(fraction.size(), cells.size()) << what;
        for (size_t k = 0; k < cells.size(); k++) {
            const uint64_t g = solver.get_mesh()->h_global_cell(cells[k]);
            EXPECT_EQ(near_cells[k], full_cells[g]) << what << " " << k;
            EXPECT_EQ(double(fraction[k]), double(static_cast<rtype>(fractions[cells[k]]))) << what << " " << k;
            for (const auto & [name, values] : full) {
                const size_t width = values.size() / full_cells.size();
                for (size_t i = 0; i < width; i++) {
                    EXPECT_EQ(near.at(name)[width * k + i], values[width * g + i]) << what << " " << name << " " << k;
                }
            }
        }
    };
    for (const char * step : {"_000000", "_000004"}) {
        auto full = vtu_arrays(dir + "/flow" + step + ".vtu"), near = vtu_arrays(dir + "/near" + step + ".vtu");
        auto geometry = [](std::map<std::string, std::string> & a) {
            const std::vector<rtype> points = as<rtype>(a.at("Points"));
            return cell_points(std::vector<double>(points.begin(), points.end()), as<int64_t>(a.at("connectivity")), as<int64_t>(a.at("offsets")),
                               false);
        };
        std::map<std::string, std::vector<rtype>> full_values, near_values;
        for (const char * v : {"RHO", "U", "P"}) {
            full_values[v] = as<rtype>(full.at(v));
            near_values[v] = as<rtype>(near.at(v));
        }
        check(geometry(full), geometry(near), full_values, near_values, as<rtype>(near.at("REGION_FRACTION")),
              std::string("vtu") + step);
        const std::vector<int64_t> connectivity = as<int64_t>(near.at("connectivity"));
        const std::set<int64_t> used(connectivity.begin(), connectivity.end());
        EXPECT_EQ(as<rtype>(near.at("Points")).size(), 3 * used.size()) << "only the region's nodes";
#ifdef Mallard_HAS_HDF5
        const std::string kf = dir + "/kflow" + step + ".vtkhdf", kn = dir + "/knear" + step + ".vtkhdf";
        auto h5_geometry = [](const std::string & f) {
            return cell_points(h5_values<double>(f, "VTKHDF/Points"), h5_values<int64_t>(f, "VTKHDF/Connectivity"),
                               h5_values<int64_t>(f, "VTKHDF/Offsets"), true);
        };
        std::map<std::string, std::vector<rtype>> kfull, knear;
        for (const char * v : {"RHO", "U", "P"}) {
            kfull[v] = h5_values<rtype>(kf, std::string("VTKHDF/CellData/") + v);
            knear[v] = h5_values<rtype>(kn, std::string("VTKHDF/CellData/") + v);
        }
        check(h5_geometry(kf), h5_geometry(kn), kfull, knear, h5_values<rtype>(kn, "VTKHDF/CellData/REGION_FRACTION"),
              std::string("vtkhdf") + step);
        std::set<int64_t> k_used;
        for (int64_t i : h5_values<int64_t>(kn, "VTKHDF/Connectivity")) k_used.insert(i);
        EXPECT_EQ(h5_values<int64_t>(kn, "VTKHDF/NumberOfPoints"), std::vector<int64_t>{int64_t(k_used.size())});
        h5::Handle file(H5Fopen(kn.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Fclose, kn);
        h5::Handle fraction(H5Dopen2(file, "VTKHDF/CellData/REGION_FRACTION", H5P_DEFAULT), H5Dclose, "REGION_FRACTION");
        EXPECT_EQ(h5::read_string_attribute(fraction, "units"), "1");
#endif
    }
}

TEST(RegionSnapshotsTest, RegionsWriteOneSeriesEachAndTheLastStateToo) {
    // regions = [...] writes a series per region, after its name or place;
    // "domain" is the whole mesh; the run's end writes every region once more
    const std::string dir = fresh_dir("list");
    const std::string writers =
        "[regions]\nslice = {type = \"cut_plane\", point = " + point(0.5, 0.5, 0.5) + ", normal = " + point(0.0, 1.0, 0.0) +
        "}\n[[write_data]]\nprefix = \"" + dir + "/r\"\nformat = \"vtu\"\ninterval = 3\nfields = [\"P\"]\n"
        "regions = [\"slice\", {type = \"" + std::string(N_DIM == 3 ? "box" : "rectangle") + "\", center = " + point(0.25, 0.25, 0.25) + ", size = " + point(0.5, 0.5, 0.5) +
        "}, \"domain\", \"top\"]\n";
    Solver solver;
    solver.init(parse_toml(box_case("cartesian", "type = \"MUSCL\"\n", writers)));
    solver.run();
    comm::barrier();
    if (!comm::is_root()) return;
    const bool pieces = solver.get_mesh()->n_global_cells > 0;
    for (const char * step : {"_000000", "_000003", "_000004"}) {
        EXPECT_TRUE(std::filesystem::exists(dir + "/r_slice" + std::string(step) + ".vtp")) << step;
        EXPECT_TRUE(std::filesystem::exists(dir + "/r_top" + std::string(step) + ".vtp")) << step;
        EXPECT_TRUE(std::filesystem::exists(dir + "/r_1" + std::string(step) + (pieces ? ".pvtu" : ".vtu"))) << step;
        EXPECT_TRUE(std::filesystem::exists(dir + "/r_domain" + std::string(step) + (pieces ? ".pvtu" : ".vtu"))) << step;
    }
    EXPECT_FALSE(std::filesystem::exists(dir + "/r_slice_000001.vtp"));
    if (!pieces) {
        const std::string box = read_all(dir + "/r_1_000003.vtu"), domain = read_all(dir + "/r_domain_000003.vtu");
        EXPECT_NE(box.find("NumberOfCells=\"" + std::to_string(4 * 3 * (N_DIM == 3 ? 2 : 1)) + "\""), std::string::npos);
        EXPECT_NE(domain.find("NumberOfCells=\"" + std::to_string(8 * 6 * (N_DIM == 3 ? 4 : 1)) + "\""), std::string::npos);
        EXPECT_NE(box.find("Name=\"REGION_FRACTION\""), std::string::npos);
        EXPECT_EQ(domain.find("Name=\"REGION_FRACTION\""), std::string::npos);
    }
}

TEST(RegionSnapshotsTest, SurfacesAndCurvesOfRegionsHaveASampleAtEachElement) {
    // A sphere's surface (3D) or a circle (2D) of [regions]: one sample per element of the region on the mesh,
    // with its measure and outward normal; the measures sum to the exact area (length)
    const std::string dir = fresh_dir("elements");
    const double r = 0.3;
    const std::string shell = N_DIM == 3 ? "{type = \"sphere\", center = [0.5, 0.5, 0.5], radius = 0.3, filled = false}"
                                         : "{type = \"circle\", center = [0.5, 0.5], radius = 0.3}";
    run_case(box_case("cartesian", "type = \"MUSCL\"\n",
                      "[regions]\nshell = " + shell + "\n[[write_data]]\nprefix = \"" + dir +
                          "/e\"\nformat = \"vtu\"\ninterval = 2\nfields = [\"P\", \"MASS_FLUX\"]\nregion = \"shell\"\n"));
    if (!comm::is_root()) return;
    const std::string text = read_all(dir + "/e_000002.vtp");
    const std::string marker = "<AppendedData encoding=\"raw\">";
    const size_t base = text.find('_', text.find(marker)) + 1;
    auto array = [&](const std::string & name) {
        const size_t tag = text.find("Name=\"" + name + "\"");
        EXPECT_NE(tag, std::string::npos) << name;
        const size_t at = base + std::stoull(text.substr(text.find("offset=\"", tag) + 8));
        uint64_t n = 0;
        std::memcpy(&n, text.data() + at, sizeof(n));
        return text.substr(at + sizeof(n), n);
    };
    const std::vector<double> measure = as<double>(array("AREA")), points = as<double>(array("Points")),
                              normal = as<double>(array("NORMAL")), p = as<double>(array("P"));
    const std::vector<int64_t> connectivity = as<int64_t>(array("connectivity")), offsets = as<int64_t>(array("offsets"));
    ASSERT_GT(measure.size(), 8u);
    EXPECT_EQ(offsets.size(), measure.size()) << "a cell per element";
    EXPECT_EQ(p.size(), measure.size());
    double total = 0.0;
    for (double m : measure) total += m;
    EXPECT_NEAR(total, N_DIM == 3 ? 4.0 * std::numbers::pi * r * r : 2.0 * std::numbers::pi * r, 1e-9);
    int64_t first = 0;
    for (size_t k = 0; k < offsets.size(); k++) {
        double outward = 0.0;
        for (size_t d = 0; d < size_t(N_DIM); d++) {
            double c = 0.0;
            for (int64_t v = first; v < offsets[k]; v++) c += points[3 * size_t(connectivity[size_t(v)]) + d];
            outward += (c / double(offsets[k] - first) - 0.5) * normal[3 * k + d];
        }
        EXPECT_GT(outward, 0.0) << k;
        first = offsets[k];
    }
}

TEST(RegionSnapshotsTest, KeysThatDoNotFitTheRegionAreErrors) {
    const std::string dir = fresh_dir("errors");
    const std::string writer = "[[write_data]]\nprefix = \"" + dir + "/e\"\ninterval = 1\nfields = [\"P\"]\n";
    const std::string slice = "{type = \"cut_plane\", point = " + point(0.5, 0.5, 0.5) + ", normal = " + point(1, 0, 0) + "}";
    const std::string ball = "{type = \"sphere\", center = " + point(0.5, 0.5, 0.5) + ", radius = 0.2}";
    auto message = [&](const std::string & keys) {
        Solver solver;
        try {
            solver.init(parse_toml(box_case("cartesian", "type = \"MUSCL\"\n", writer + keys)));
        } catch (const InputError & e) {
            return std::string(e.what());
        }
        return std::string();
    };
    EXPECT_NE(message("region = \"bottom\"\nregions = [\"top\"]\n").find("write_data.regions"), std::string::npos);
    const std::string unknown = message("region = \"botom\"\n");
    EXPECT_NE(unknown.find("no region named \"botom\""), std::string::npos) << unknown;
    EXPECT_NE(unknown.find("bottom"), std::string::npos) << unknown;
    EXPECT_NE(message("format = \"restart\"\nregion = " + slice + "\n").find("does not hold surfaces"), std::string::npos);
    EXPECT_NE(message("format = \"vtu\"\nseries = false\nregion = " + slice + "\n").find("write_data.series"),
              std::string::npos);
    EXPECT_NE(message("format = \"restart\"\nregion = " + ball + "\n").find("only as vtkhdf or vtu"), std::string::npos);
    EXPECT_NE(message("format = \"restart\"\nregion = \"top\"\n").find("does not hold surfaces"), std::string::npos);
    EXPECT_NE(message("format = \"vtu\"\nregion = {type = \"sphere\", center = " + point(5, 5, 5) + ", radius = 0.1}\n")
                  .find("part of any cell"),
              std::string::npos);
    EXPECT_EQ(message("format = \"vtu\"\nregion = " + slice + "\n"), "");
}

namespace {

/** @brief The raw appended array of a VTK XML file by name (Points, connectivity, offsets, the data). */
std::string appended_array(const std::string & text, const std::string & name) {
    const size_t base = text.find('_', text.find("<AppendedData encoding=\"raw\">")) + 1;
    const size_t tag = name == "Points" ? text.find("<Points>") : text.find("Name=\"" + name + "\"");
    EXPECT_NE(tag, std::string::npos) << name;
    if (tag == std::string::npos) return "";
    const size_t at = base + std::stoull(text.substr(text.find("offset=\"", tag) + 8));
    uint64_t n = 0;
    std::memcpy(&n, text.data() + at, sizeof(n));
    return text.substr(at + sizeof(n), n);
}

/** @brief An appended array a snapshot writes in rtype (its points and fields), as doubles. */
std::vector<double> reals(const std::string & text, const std::string & name) {
    const std::vector<rtype> v = as<rtype>(appended_array(text, name));
    return {v.begin(), v.end()};
}

/** @brief A tolerance for values written in rtype: tol in double builds, rtype's round-off of magnitude 1 if larger. */
double written(const double tol) { return std::max(tol, 16.0 * double(std::numeric_limits<rtype>::epsilon())); }

/** @brief Rows [first, first + n) of a flat array of width values each. */
template <typename T>
std::vector<T> slice(const std::vector<T> & v, int64_t first, int64_t n, size_t width = 1) {
    return std::vector<T>(v.begin() + first * int64_t(width), v.begin() + (first + n) * int64_t(width));
}

} // namespace

TEST(RegionSnapshotsTest, RegionsThatMoveOrFollowTheSolutionWriteTheCellsTheyCoverAtEachWrite) {
    // A condition linear in x, read through the solution (RHO > 0 holds everywhere), is cut exactly; a moving
    // box covers at each write the cells of the fixed box where it is then
    if (comm::size() > 1) GTEST_SKIP() << "serial";
    const std::string dir = (rank_scratch_dir() / "region_snapshots_changing").string();
    const std::string where = "{type = \"where\", condition = \"x < 0.31 + 25 * t and RHO > 0\"}";
    const std::string moving = std::string("{type = \"") + (N_DIM == 3 ? "box" : "rectangle") +
                               "\", center = [\"0.2 + 25 * t\", 0.5" + (N_DIM == 3 ? ", 0.5" : "") +
                               "], size = [0.25, 2.0" + (N_DIM == 3 ? ", 2.0" : "") + "]}";
    const std::string variables = "fields = [\"RHO\", \"P\"]\ninterval = 2\n";
    std::string writers = "[regions]\nwhere = " + where + "\nmoving = " + moving + "\n[[write_data]]\nprefix = \"" + dir +
                          "/v\"\nformat = \"vtu\"\nregions = [\"where\", \"moving\"]\n" + variables;
#ifdef Mallard_HAS_HDF5
    writers += "[[write_data]]\nprefix = \"" + dir + "/k\"\nformat = \"vtkhdf\"\nseries = false\nregion = \"where\"\n" + variables +
               "[[write_data]]\nprefix = \"" + dir + "/s\"\nformat = \"vtkhdf\"\nseries = true\nregion = \"where\"\n" +
               variables;
#endif
    Solver solver;
    solver.set_distributed(false);
    solver.init(parse_toml(box_case("cartesian", "type = \"MUSCL\"\n", writers)));
    solver.run();
    const Mesh & mesh = *solver.get_mesh();
    const double dt = 2.0e-3, dx = 1.0 / 8.0, tolerance = sizeof(rtype) == 8 ? 1e-12 : 1e-6;
    const uint64_t layer = 6 * (N_DIM == 3 ? 4 : 1);
    const region::Region box = region::read(parse_toml("r = " + moving + "\n").at("r"), "test");
    for (const int step : {0, 2, 4}) {
        const double t = step * dt, c = 0.31 + 25.0 * t;
        std::ostringstream stem;
        stem << "_" << std::setw(6) << std::setfill('0') << step;
        const std::string text = read_all(dir + "/v_where" + stem.str() + ".vtu");
        const std::vector<rtype> points = as<rtype>(appended_array(text, "Points"));
        const auto cells = cell_points(std::vector<double>(points.begin(), points.end()),
                                       as<int64_t>(appended_array(text, "connectivity")),
                                       as<int64_t>(appended_array(text, "offsets")), false);
        const std::vector<rtype> fraction = as<rtype>(appended_array(text, "REGION_FRACTION"));
        ASSERT_EQ(cells.size(), layer * uint64_t(std::ceil(c / dx))) << "the columns of cells left of x = " << c;
        ASSERT_EQ(fraction.size(), cells.size());
        for (size_t k = 0; k < cells.size(); k++) {
            double x0 = 1.0;
            for (size_t i = 0; i < cells[k].size(); i += 3) x0 = std::min(x0, cells[k][i]);
            EXPECT_NEAR(double(fraction[k]), std::clamp((c - x0) / dx, 0.0, 1.0), tolerance) << step << " " << k;
        }

        const std::vector<double> expected = region::cell_fractions(mesh, box.at(t));
        std::vector<double> inside;
        for (uint32_t cell : mesh.cells_by_global_id()) {
            if (cell < mesh.n_owned() && expected[cell] > 0.0) inside.push_back(expected[cell]);
        }
        const std::vector<rtype> moved = as<rtype>(appended_array(read_all(dir + "/v_moving" + stem.str() + ".vtu"),
                                                                  "REGION_FRACTION"));
        ASSERT_EQ(moved.size(), inside.size()) << step;
        for (size_t k = 0; k < inside.size(); k++) EXPECT_NEAR(double(moved[k]), inside[k], tolerance) << step << " " << k;

#ifdef Mallard_HAS_HDF5
        // Step k of the series is the snapshot of its own file, its mesh after the previous steps'
        const std::string one = dir + "/k" + stem.str() + ".vtkhdf", series = dir + "/s.vtkhdf";
        const int64_t k = step / 2;
        const int64_t p0 = h5_values<int64_t>(series, "VTKHDF/Steps/PointOffsets")[size_t(k)];
        const int64_t c0 = h5_values<int64_t>(series, "VTKHDF/Steps/CellOffsets")[size_t(k)];
        const int64_t i0 = h5_values<int64_t>(series, "VTKHDF/Steps/ConnectivityIdOffsets")[size_t(k)];
        EXPECT_EQ(h5_values<int64_t>(series, "VTKHDF/Steps/PartOffsets")[size_t(k)], k);
        const int64_t n_points = h5_values<int64_t>(series, "VTKHDF/NumberOfPoints")[size_t(k)];
        const int64_t n_cells = h5_values<int64_t>(series, "VTKHDF/NumberOfCells")[size_t(k)];
        const int64_t n_ids = h5_values<int64_t>(series, "VTKHDF/NumberOfConnectivityIds")[size_t(k)];
        EXPECT_EQ(n_cells, int64_t(cells.size()));
        EXPECT_EQ(h5_values<int64_t>(series, "VTKHDF/Steps/CellDataOffsets/REGION_FRACTION")[size_t(k)], c0);
        EXPECT_EQ(slice(h5_values<double>(series, "VTKHDF/Points"), p0, n_points, 3), h5_values<double>(one, "VTKHDF/Points"));
        EXPECT_EQ(slice(h5_values<int64_t>(series, "VTKHDF/Offsets"), c0 + k, n_cells + 1),
                  h5_values<int64_t>(one, "VTKHDF/Offsets"));
        EXPECT_EQ(slice(h5_values<int64_t>(series, "VTKHDF/Connectivity"), i0, n_ids),
                  h5_values<int64_t>(one, "VTKHDF/Connectivity"));
        EXPECT_EQ(slice(h5_values<uint8_t>(series, "VTKHDF/Types"), c0, n_cells), h5_values<uint8_t>(one, "VTKHDF/Types"));
        for (const char * v : {"RHO", "P", "REGION_FRACTION"}) {
            const std::string path = std::string("VTKHDF/CellData/") + v;
            EXPECT_EQ(slice(h5_values<rtype>(series, path), c0, n_cells), h5_values<rtype>(one, path)) << v;
        }
        EXPECT_EQ(h5_values<rtype>(one, "VTKHDF/CellData/REGION_FRACTION"), fraction);
#endif
    }
}

TEST(RegionSnapshotsTest, SurfacesAndCurvesThatMoveWriteTheirElementsWhereTheyAreAtEachWrite) {
    // A circle (3D: a sphere's surface) at x = 0.4 + 25 t, written at t = 0, 4e-3 and 8e-3: each snapshot's elements
    // have the exact length (area), and their measure-weighted centers are at the circle's center then
    const std::string dir = fresh_dir("moving_elements");
    const double r = 0.25;
    const std::string shell = N_DIM == 3 ? "{type = \"sphere\", center = [\"0.4 + 25 * t\", 0.5, 0.5], radius = 0.25, "
                                           "filled = false}"
                                         : "{type = \"circle\", center = [\"0.4 + 25 * t\", 0.5], radius = 0.25}";
    run_case(box_case("cartesian", "type = \"MUSCL\"\n",
                      "[[write_data]]\nprefix = \"" + dir + "/e\"\nformat = \"vtu\"\ninterval = 2\nfields = [\"P\"]\n"
                      "region = " + shell + "\n"));
    if (!comm::is_root()) return;
    for (const int step : {0, 2, 4}) {
        std::ostringstream name;
        name << dir << "/e_" << std::setw(6) << std::setfill('0') << step << ".vtp";
        const std::string text = read_all(name.str());
        const std::vector<double> measure = as<double>(appended_array(text, "AREA")),
                                  points = as<double>(appended_array(text, "Points"));
        const std::vector<int64_t> connectivity = as<int64_t>(appended_array(text, "connectivity")),
                                   offsets = as<int64_t>(appended_array(text, "offsets"));
        ASSERT_EQ(offsets.size(), measure.size()) << step;
        double total = 0.0, x = 0.0;
        int64_t first = 0;
        for (size_t k = 0; k < offsets.size(); k++) {
            double c = 0.0;
            for (int64_t v = first; v < offsets[k]; v++) c += points[3 * size_t(connectivity[size_t(v)])];
            total += measure[k];
            x += measure[k] * c / double(offsets[k] - first);
            first = offsets[k];
        }
        EXPECT_NEAR(total, N_DIM == 3 ? 4.0 * std::numbers::pi * r * r : 2.0 * std::numbers::pi * r, 1e-9) << step;
        EXPECT_NEAR(x / total, 0.4 + 25.0 * 2.0e-3 * step, 1e-2) << step;
    }
}

TEST(RegionSnapshotsTest, IsosurfacesWriteTheElementsExtractedAtEachWrite) {
    // The elements of each snapshot are those the probe of the isosurface integrates over then; the VTKHDF
    // file holds each step's elements after the previous steps'
    const std::string dir = fresh_dir("isosurface");
    const std::string front = "{type = \"isosurface\", field = \"RHO\", value = 1.05}";
    const std::string variables = "fields = [\"RHO\", \"P\"]\ninterval = 2\n";
    std::string writers = "[regions]\nflame = " + front + "\n[[write_data]]\nprefix = \"" + dir +
                          "/v\"\nformat = \"vtu\"\nregion = \"flame\"\n" + variables + "[[probes]]\nname = \"f\"\n"
                          "region = \"flame\"\nreductions = [\"integral\"]\nreductions_file = \"" + dir + "/f.csv\"\n" +
                          variables;
#ifdef Mallard_HAS_HDF5
    writers += "[[write_data]]\nprefix = \"" + dir + "/k\"\nformat = \"vtkhdf\"\nregion = \"flame\"\n" + variables;
#endif
    run_case(box_case(N_DIM == 3 ? "cartesian_tet" : "cartesian_tri", "type = \"MUSCL\"\n", writers,
                      "n_steps = 4\ndt = 2.0e-2\n"));
    if (!comm::is_root()) return;
    std::ifstream csv(dir + "/f.csv");
    std::vector<double> probe_measure;
    for (std::string line; std::getline(csv, line);) {
        if (line.empty() || !std::isdigit(static_cast<unsigned char>(line[0]))) continue;
        std::stringstream row(line);
        std::string cell;
        for (int column = 0; column < 3; column++) std::getline(row, cell, ',');
        probe_measure.push_back(std::stod(cell));
    }
    ASSERT_EQ(probe_measure.size(), 3u);
    EXPECT_GT(std::abs(probe_measure[2] - probe_measure[0]), 1e-6 * probe_measure[0]) << "the front moves";
    for (size_t k = 0; k < 3; k++) {
        std::ostringstream name;
        name << dir << "/v_" << std::setw(6) << std::setfill('0') << 2 * k << ".vtp";
        const std::string text = read_all(name.str());
        const std::vector<double> measure = as<double>(appended_array(text, "AREA"));
        ASSERT_GT(measure.size(), 4u) << k;
        double total = 0.0;
        for (double m : measure) total += m;
        EXPECT_NEAR(total, probe_measure[k], 1e-12 * probe_measure[k]) << k;
#ifdef Mallard_HAS_HDF5
        const std::string file = dir + "/k.vtkhdf";
        const char * kind = N_DIM == 3 ? "Polygons" : "Lines";
        const std::string group = std::string("VTKHDF/") + kind + "/";
        const auto counts = h5_values<int64_t>(file, group + "NumberOfCells");
        const auto ids = h5_values<int64_t>(file, group + "NumberOfConnectivityIds");
        const auto cell_offsets = h5_values<int64_t>(file, "VTKHDF/Steps/CellOffsets");
        const auto id_offsets = h5_values<int64_t>(file, "VTKHDF/Steps/ConnectivityIdOffsets");
        const int64_t which = N_DIM == 3 ? 2 : 1, c0 = cell_offsets[4 * k + size_t(which)];
        const int64_t i0 = id_offsets[4 * k + size_t(which)];
        const int64_t p0 = h5_values<int64_t>(file, "VTKHDF/Steps/PointOffsets")[k];
        const int64_t n_points = h5_values<int64_t>(file, "VTKHDF/NumberOfPoints")[k];
        ASSERT_EQ(counts[k], int64_t(measure.size())) << k;
        EXPECT_EQ(slice(h5_values<double>(file, "VTKHDF/CellData/AREA"), c0, counts[k]), measure) << k;
        EXPECT_EQ(slice(h5_values<double>(file, "VTKHDF/CellData/P"), c0, counts[k]), as<double>(appended_array(text, "P")));
        EXPECT_EQ(slice(h5_values<double>(file, "VTKHDF/Points"), p0, n_points, 3), as<double>(appended_array(text, "Points")));
        EXPECT_EQ(slice(h5_values<int64_t>(file, group + "Connectivity"), i0, ids[k]),
                  as<int64_t>(appended_array(text, "connectivity")));
        const std::vector<int64_t> offsets = slice(h5_values<int64_t>(file, group + "Offsets"), c0 + int64_t(k), counts[k] + 1);
        EXPECT_EQ(std::vector<int64_t>(offsets.begin() + 1, offsets.end()), as<int64_t>(appended_array(text, "offsets")));
#endif
    }
}

TEST(RegionSnapshotsTest, RegionsOfTheSolutionDoNotDependOnTheRankCount) {
    const std::string dir = fresh_dir("solution_ranks");
    const std::string input = box_case(N_DIM == 3 ? "cartesian_tet" : "cartesian_tri", "type = \"MUSCL\"\n", "",
                                       "n_steps = 4\ndt = 2.0e-2\n");
    const std::string dense = "region = {type = \"where\", condition = \"RHO > 1.05\"}\n";
    const std::string front = "region = {type = \"isosurface\", field = \"RHO\", value = 1.05}\n";
    const std::string fields = "interval = 2\nfields = [\"RHO\", \"P\"]\n";
    {
        // The pieces of the ranks hold the serial snapshot's cells; the isosurface's file is the serial one
        auto with = [&](const std::string & sub) {
            return input + "[[write_data]]\nprefix = \"" + dir + "/" + sub + "/w\"\nformat = \"vtu\"\n" + fields + dense +
                   "[[write_data]]\nprefix = \"" + dir + "/" + sub + "/f\"\nformat = \"vtu\"\n" + fields + front;
        };
        Solver distributed;
        distributed.init(parse_toml(with("d")));
        distributed.run();
        const bool pieces = distributed.get_mesh()->n_global_cells > 0;
        Solver serial;
        serial.set_distributed(false);
        serial.init(parse_toml(with(serial_name("s"))));
        serial.run();
        comm::barrier();
        if (comm::is_root()) {
            for (const char * step : {"_000000", "_000002", "_000004"}) {
                const std::string f = read_all(dir + "/s/f" + std::string(step) + ".vtp");
                EXPECT_GT(f.size(), 500u) << step;
                EXPECT_EQ(without_run_metadata(read_all(dir + "/d/f" + std::string(step) + ".vtp")), without_run_metadata(f))
                    << step;
                std::multiset<rtype> serial_fractions, distributed_fractions;
                for (rtype v : as<rtype>(appended_array(read_all(dir + "/s/w" + std::string(step) + ".vtu"), "REGION_FRACTION"))) {
                    serial_fractions.insert(v);
                }
                for (int r = 0; r < (pieces ? comm::size() : 1); r++) {
                    std::ostringstream piece;
                    piece << dir << "/d/w" << step;
                    if (pieces) piece << "_p" << std::setw(4) << std::setfill('0') << r;
                    for (rtype v : as<rtype>(appended_array(read_all(piece.str() + ".vtu"), "REGION_FRACTION"))) {
                        distributed_fractions.insert(v);
                    }
                }
                EXPECT_GT(serial_fractions.size(), 4u) << step;
                EXPECT_EQ(distributed_fractions, serial_fractions) << step << " on " << comm::size() << " ranks";
            }
        }
        comm::barrier();
    }
#ifdef Mallard_HAS_HDF5
    if (comm::size() > 1 && !have_parallel_hdf5()) return;
    expect_vtkhdf_output_matches_serial(input, fields + "series = true\n" + dense, dir + "/series", {""});
    expect_vtkhdf_output_matches_serial(input, fields + "series = false\n" + dense, dir + "/files", {"_000000", "_000002", "_000004"});
    expect_vtkhdf_output_matches_serial(input, fields + front, dir + "/front", {""});
#endif
}

namespace {

/**
 * @brief The edges (2D: vertices) of a snapshot's elements that bound one element only, off the faces of the box
 *        [lo, hi], and those that bound more than two.
 */
std::pair<size_t, size_t> unpaired_edges(const std::string & text, const std::array<double, 3> & lo = {0.0, 0.0, 0.0},
                                         const std::array<double, 3> & hi = {1.0, 1.0, 1.0}) {
    const std::vector<double> x = as<double>(appended_array(text, "Points"));
    const std::vector<int64_t> ids = as<int64_t>(appended_array(text, "connectivity"));
    const std::vector<int64_t> ends = as<int64_t>(appended_array(text, "offsets"));
    const auto on_box = [&](const int64_t i) {
        for (size_t d = 0; d < N_DIM; d++) {
            const double v = x[3 * size_t(i) + d];
            if (std::abs(v - lo[d]) < 1e-12 || std::abs(v - hi[d]) < 1e-12) return true;
        }
        return false;
    };
    std::map<std::pair<int64_t, int64_t>, int> count;
    int64_t start = 0;
    for (const int64_t end : ends) {
        for (int64_t j = start; j < end; j++) {
            const int64_t a = ids[size_t(j)], b = N_DIM == 3 ? ids[size_t(start + (j + 1 - start) % (end - start))] : a;
            count[{std::min(a, b), std::max(a, b)}]++;
        }
        start = end;
    }
    size_t open = 0, over = 0;
    for (const auto & [e, c] : count) {
        if (c == 1 && !(on_box(e.first) && on_box(e.second))) open++;
        if (c > 2) over++;
    }
    // Neighbors face the same way: a shared edge runs both ways (2D: a shared vertex ends one segment, starts one)
    std::map<std::pair<int64_t, int64_t>, int> directed;
    start = 0;
    for (const int64_t end : ends) {
        for (int64_t j = start; j < end; j++) {
            const int64_t a = ids[size_t(j)], b = ids[size_t(start + (j + 1 - start) % (end - start))];
            if (N_DIM == 3) directed[{a, b}]++;
            if (N_DIM == 2) directed[{a, j == start ? 0 : 1}]++;
        }
        start = end;
    }
    for (const auto & [e, c] : directed) {
        if (c > 1) over++;
    }
    return {open, over};
}

const std::string RECONSTRUCTION_MUSCL = "type = \"MUSCL\"\n", RECONSTRUCTION_TENO = "type = \"TENO\"\norder = 4\n";

/** @brief periodic: x periodic, and rho's phase off the period's ends. */
std::string c0_case(const std::string & mesh, const int n, const std::string & writers, const std::string & run,
                    const std::string & reconstruction = RECONSTRUCTION_MUSCL, const bool periodic = false) {
    std::ostringstream s;
    s << "[run]\n" << run << "[mesh]\ntype = \"" << mesh << "\"\nNx = " << n << "\nNy = " << n
      << "\nLx = 1.0\nLy = 1.0\n" << (N_DIM == 3 ? "Nz = 4\nLz = 1.0\n" : "")
      << "[initialize]\ntype = \"analytical\"\nrho = \"1.0 + 0.2 * sin(2 * pi * x" << (periodic ? " + 1.0" : "")
      << ") * cos(pi * y)\"\n"
      << "u = " << (N_DIM == 3 ? "[\"0.3\", \"-0.1 * x\", \"0.2\"]" : "[\"0.3\", \"-0.1 * x\"]") << "\np = \"1.0\"\n";
    const char * zones[6] = {"left", "right", "bottom", "top", "back", "front"};
    for (int k = periodic ? 2 : 0; k < 2 * N_DIM; k++) {
        s << "[[boundaries]]\nname = \"" << zones[k] << "\"\ntype = \"outlet_extrapolation\"\n";
    }
    if (periodic) s << "[[periodic]]\nzones = [\"left\", \"right\"]\ntranslation = " << point(1.0, 0.0, 0.0) << "\n";
    s << "[numerics]\nriemann_solver = \"HLLC\"\ntime_integrator = \"SSPRK3\"\n[numerics.face_reconstruction]\n"
      << reconstruction << "[physics]\ntype = \"euler\"\ngamma = 1.4\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\n"
      << "[output]\ncheck_interval = 1000000\n" << writers;
    return s.str();
}

/** @brief c0_case on the annulus 1 < r < 2 (3D: extruded over two layers), its walls curved onto their circles. */
std::string annulus_case(const std::string & writers, const std::string & run,
                         const std::string & reconstruction = RECONSTRUCTION_MUSCL) {
    std::string s = c0_case("cartesian", 6, writers, run, reconstruction);
    const size_t mesh = s.find("[mesh]"), init = s.find("[initialize]");
    std::string curved;
    for (const auto & [zone, r] : {std::pair{"inner", "1.0"}, {"outer", "2.0"}}) {
        curved += std::string("[[mesh.curved]]\nzone = \"") + zone + "\"\n" +
                  (N_DIM == 3 ? std::string("type = \"cylinder\"\nfilled = false\ncenter = [0.0, 0.0, 0.0]\naxis = [0.0, 0.0, 1.0]\n")
                              : std::string("type = \"circle\"\ncenter = [0.0, 0.0]\n")) +
                  "radius = " + r + "\n";
    }
    s.replace(mesh, init - mesh, std::string("[mesh]\ntype = \"annulus\"\nNtheta = 16\nNr = 4\n") +
                                     (N_DIM == 3 ? "Nz = 2\nLz = 1.0\n" : "") + curved);
    for (const auto & [from, to] : {std::pair{"left", "inner"}, {"right", "outer"}}) {
        s.replace(s.find("\"" + std::string(from) + "\""), std::strlen(from) + 2, "\"" + std::string(to) + "\"");
    }
    const size_t bottom = s.find("[[boundaries]]\nname = \"bottom\"");
    s.erase(bottom, s.find("[numerics]") - bottom);
    if (N_DIM == 3) {
        s.insert(bottom, "[[boundaries]]\nname = \"back\"\ntype = \"outlet_extrapolation\"\n"
                         "[[boundaries]]\nname = \"front\"\ntype = \"outlet_extrapolation\"\n");
    }
    return s;
}

const std::string FRONT = "region = {type = \"isosurface\", field = \"RHO\", value = 1.1}\n";

} // namespace

TEST(RegionSnapshotsTest, C0IsosurfacesAreWatertightWithPointDataAtSharedVertices) {
    // Each cell's own cut leaves every edge of a discontinuous isosurface bounding one element; the C0 one
    // shares each edge inside the box between two
    if (comm::size() > 1) GTEST_SKIP() << "serial";
    const std::string dir = fresh_dir("c0_watertight");
    // RECONSTRUCTION_TENO: the cut of the polynomials' projection on each edge, from the points inside it
    for (const auto & [name, mesh, reconstruction] :
         std::vector<std::tuple<std::string, std::string, std::string>>{{"cartesian", "cartesian", RECONSTRUCTION_MUSCL},
                                                                        {"simplex", N_DIM == 3 ? "cartesian_tet" : "cartesian_tri", RECONSTRUCTION_MUSCL},
                                                                        {"teno", N_DIM == 3 ? "cartesian_mixed" : "cartesian_tri", RECONSTRUCTION_TENO}}) {
        const std::string fields = "format = \"vtu\"\ninterval = 1\nfields = [\"RHO\", \"U\"]\n" + FRONT;
        // And a cut plane through cell centers, where the cuts pass through the node averages of cells and faces
        const std::string plane = std::string("format = \"vtu\"\ninterval = 1\nfields = [\"RHO\"]\ncontinuity = \"C0\"\n") +
                                  "region = {type = \"cut_plane\", point = " + point(0.5625, 0.41, 0.375) + ", normal = " +
                                  point(N_DIM == 3 ? 0.0 : 1.0, 0.0, 1.0) + "}\n";
        run_case(c0_case(mesh, 8,
                         "[[write_data]]\nprefix = \"" + dir + "/" + name + "_c\"\ncontinuity = \"C0\"\n" + fields +
                             "[[write_data]]\nprefix = \"" + dir + "/" + name + "_d\"\nhigh_order = false\n" + fields +
                             "[[write_data]]\nprefix = \"" + dir + "/" + name + "_p\"\n" + plane,
                         "n_steps = 1\ndt = 1.0e-6\n", reconstruction));
        const std::string centers = read_all(dir + "/" + name + "_p_000000.vtp");
        EXPECT_EQ(unpaired_edges(centers), std::make_pair(size_t(0), size_t(0))) << name;
        for (const double n : as<double>(appended_array(centers, "NORMAL"))) EXPECT_TRUE(n == 0.0 || n == 1.0) << name;
        const std::string c0 = read_all(dir + "/" + name + "_c_000000.vtp");
        const std::string cells = read_all(dir + "/" + name + "_d_000000.vtp");
        const auto [open, over] = unpaired_edges(c0);
        EXPECT_EQ(open, 0u) << name;
        EXPECT_EQ(over, 0u) << name;
        EXPECT_GT(unpaired_edges(cells).first, 20u) << name << ": the per-cell surface is not watertight";
        const size_t n_points = as<double>(appended_array(c0, "Points")).size() / 3;
        EXPECT_EQ(as<double>(appended_array(c0, "RHO")).size(), n_points) << name;
        EXPECT_EQ(as<double>(appended_array(c0, "NORMAL")).size(), 3 * n_points) << name;
        EXPECT_NE(c0.find("\"continuity\":\"C0\""), std::string::npos) << name;
        EXPECT_NE(c0.find("Name=\"CONTINUITY\""), std::string::npos) << name;
        EXPECT_EQ(cells.find("CONTINUITY"), std::string::npos) << name;
        // The surface's point values of RHO are its level
        for (const double rho : as<double>(appended_array(c0, "RHO"))) EXPECT_NEAR(rho, 1.1, 1e-12) << name;
    }
}

TEST(RegionSnapshotsTest, C0SurfacesConvergeAtTheOrderOfTheReconstruction) {
    // rho = 1.1 where sin(2 pi x) cos(pi y) = 1/2: the largest distance of a vertex from it, to first order
    // |F| / |grad F|, and the largest error of RHO on a cut plane fall by about 4 per halving of the cells with
    // RECONSTRUCTION_MUSCL, and by far more with the cubic polynomials of RECONSTRUCTION_TENO, projected at the points inside the edges
    if (comm::size() > 1) GTEST_SKIP() << "serial";
    const std::string dir = fresh_dir("c0_convergence");
    const std::string plane = std::string("region = {type = \"cut_plane\", point = ") + point(0.43, 0.5, 0.5) +
                              ", normal = " + point(1.0, 0.4, 0.2) + "}\n";
    for (const std::string & reconstruction : {RECONSTRUCTION_MUSCL, RECONSTRUCTION_TENO}) {
        std::vector<double> iso, cut;
        for (const int n : {8, 16, 32}) {
            const std::string prefix = dir + "/" + (reconstruction == RECONSTRUCTION_MUSCL ? "muscl" : "teno") + std::to_string(n);
            const std::string fields = "continuity = \"C0\"\nformat = \"vtu\"\ninterval = 1\nfields = [\"RHO\"]\n";
            run_case(c0_case("cartesian", n,
                             "[[write_data]]\nprefix = \"" + prefix + "\"\n" + fields + FRONT + "[[write_data]]\nprefix = \"" +
                                 prefix + "p\"\n" + fields + plane,
                             "n_steps = 1\ndt = 1.0e-6\n", reconstruction));
            const std::vector<double> x = as<double>(appended_array(read_all(prefix + "_000000.vtp"), "Points"));
            ASSERT_GT(x.size(), 30u) << n;
            double worst = 0.0;
            for (size_t i = 0; i < x.size(); i += 3) {
                const double a = 2.0 * std::numbers::pi * x[i], b = std::numbers::pi * x[i + 1];
                const double F = std::sin(a) * std::cos(b) - 0.5;
                const double gx = 2.0 * std::numbers::pi * std::cos(a) * std::cos(b), gy = -std::numbers::pi * std::sin(a) * std::sin(b);
                worst = std::max(worst, std::abs(F) / std::hypot(gx, gy));
            }
            iso.push_back(worst);
            const std::string p = read_all(prefix + "p_000000.vtp");
            const std::vector<double> y = as<double>(appended_array(p, "Points")), rho = as<double>(appended_array(p, "RHO"));
            ASSERT_EQ(rho.size() * 3, y.size()) << n;
            worst = 0.0;
            for (size_t i = 0; i < rho.size(); i++) {
                const double exact = 1.0 + 0.2 * std::sin(2.0 * std::numbers::pi * y[3 * i]) * std::cos(std::numbers::pi * y[3 * i + 1]);
                worst = std::max(worst, std::abs(rho[i] - exact));
            }
            cut.push_back(worst);
        }
        const double rate = reconstruction == RECONSTRUCTION_MUSCL ? 3.0 : 8.0;
        for (const auto & errors : {iso, cut}) {
            EXPECT_GT(errors[0] / errors[1], 3.0) << reconstruction << errors[0] << " " << errors[1];
            EXPECT_GT(errors[1] / errors[2], rate) << reconstruction << errors[1] << " " << errors[2];
        }
    }
}

TEST(RegionSnapshotsTest, C0SurfacesDoNotDependOnTheRankCount) {
    const std::string dir = fresh_dir("c0_ranks");
    const std::string plane = std::string("region = {type = \"cut_plane\", point = ") + point(0.43, 0.5, 0.5) +
                              ", normal = " + point(1.0, 0.4, 0.2) + "}\n";
    const std::string bounded = std::string("region = {type = \"cut_plane\", point = ") + point(0.43, 0.5, 0.5) +
                                ", normal = " + point(1.0, 0.4, 0.2) + ", bounds = [" + point(0.2, 0.25, 0.1) + ", " +
                                point(0.8, 0.7, 0.9) + "]}\n";
    for (const std::string & reconstruction : {RECONSTRUCTION_MUSCL, RECONSTRUCTION_TENO}) {
        const std::string sub = reconstruction == RECONSTRUCTION_MUSCL ? "muscl" : "teno";
        const auto with = [&](const std::string & run) {
            const std::string fields = "format = \"vtu\"\ninterval = 2\ncontinuity = \"C0\"\nfields = [\"RHO\", \"P\", \"U\"]\n";
            return c0_case(N_DIM == 3 ? "cartesian_mixed" : "cartesian_tri", 10,
                           "[[write_data]]\nprefix = \"" + dir + "/" + run + "/f\"\n" + fields + FRONT +
                               "[[write_data]]\nprefix = \"" + dir + "/" + run + "/c\"\n" + fields + plane +
                               "[[write_data]]\nprefix = \"" + dir + "/" + run + "/s\"\n" + fields +
                               "region = {type = \"sphere\", center = " + point(0.45, 0.5, 0.5) +
                               ", radius = 0.3, filled = false}\n[[write_data]]\nprefix = \"" + dir + "/" + run +
                               "/b\"\n" + fields + bounded + "[[write_data]]\nprefix = \"" + dir + "/" + run + "/z\"\n" +
                               fields + "region = \"bottom\"\n",
                           "n_steps = 4\ndt = 2.0e-2\n", reconstruction);
        };
        Solver distributed;
        distributed.init(parse_toml(with(sub + "_d")));
        distributed.run();
        Solver serial;
        serial.set_distributed(false);
        serial.init(parse_toml(with(serial_name(sub + "_s"))));
        serial.run();
        comm::barrier();
        if (!comm::is_root()) continue;
        for (const char * file :
             {"/f_000000.vtp", "/f_000004.vtp", "/c_000004.vtp", "/s_000004.vtp", "/b_000004.vtp", "/z_000004.vtp"}) {
            const std::string s = read_all(dir + "/" + sub + "_s" + file);
            EXPECT_GT(s.size(), 500u) << sub << file;
            EXPECT_EQ(without_run_metadata(read_all(dir + "/" + sub + "_d" + file)), without_run_metadata(s))
                << sub << file << " on " << comm::size() << " ranks";
        }
    }
}

TEST(RegionSnapshotsTest, C0SurfacesOfShapesAndBoundedCutPlanes) {
    // A shape's surface is cut where its distance is zero on each edge, exactly, closed and facing out; a bounded
    // cut plane is clipped to its box, open only on the box's faces
    if (comm::size() > 1) GTEST_SKIP() << "serial";
    const std::string dir = fresh_dir("c0_shapes");
    const std::array<double, 3> center{0.45, 0.5, 0.5}, lo{0.2, 0.25, 0.1}, hi{0.8, 0.7, 0.9};
    for (const std::string & reconstruction : {RECONSTRUCTION_MUSCL, RECONSTRUCTION_TENO}) {
        const std::string prefix = dir + "/" + (reconstruction == RECONSTRUCTION_MUSCL ? "muscl" : "teno");
        const std::string fields = "continuity = \"C0\"\nformat = \"vtu\"\ninterval = 1\nfields = [\"RHO\"]\n";
        run_case(c0_case(N_DIM == 3 ? "cartesian_mixed" : "cartesian_tri", 10,
                         "[[write_data]]\nprefix = \"" + prefix + "_s\"\n" + fields +
                             "region = {type = \"sphere\", center = " + point(center[0], center[1], center[2]) +
                             ", radius = 0.3, filled = false}\n[[write_data]]\nprefix = \"" + prefix + "_b\"\n" + fields +
                             "region = {type = \"cut_plane\", point = " + point(0.43, 0.5, 0.5) + ", normal = " +
                             point(1.0, 0.4, 0.2) + ", bounds = [" + point(lo[0], lo[1], lo[2]) + ", " +
                             point(hi[0], hi[1], hi[2]) + "]}\n",
                         "n_steps = 1\ndt = 1.0e-6\n", reconstruction));
        const std::string sphere = read_all(prefix + "_s_000000.vtp");
        EXPECT_EQ(unpaired_edges(sphere), std::make_pair(size_t(0), size_t(0))) << prefix;
        EXPECT_NE(sphere.find("Name=\"CONTINUITY\""), std::string::npos) << prefix;
        const std::vector<double> x = as<double>(appended_array(sphere, "Points")), n = as<double>(appended_array(sphere, "NORMAL"));
        ASSERT_GT(x.size(), 60u) << prefix;
        for (size_t i = 0; i < x.size(); i += 3) {
            double r = 0.0, outward = 0.0;
            for (size_t d = 0; d < N_DIM; d++) {
                r += (x[i + d] - center[d]) * (x[i + d] - center[d]);
                outward += n[i + d] * (x[i + d] - center[d]);
            }
            EXPECT_NEAR(std::sqrt(r), 0.3, 1e-12) << prefix;
            EXPECT_GT(outward, 0.0) << prefix;
        }
        const std::string box = read_all(prefix + "_b_000000.vtp");
        const std::vector<double> y = as<double>(appended_array(box, "Points"));
        ASSERT_GT(y.size(), 30u) << prefix;
        size_t on_faces = 0;
        for (size_t i = 0; i < y.size(); i += 3) {
            bool face = false;
            for (size_t d = 0; d < N_DIM; d++) {
                EXPECT_GE(y[i + d], lo[d]) << prefix;
                EXPECT_LE(y[i + d], hi[d]) << prefix;
                face = face || y[i + d] == lo[d] || y[i + d] == hi[d];
            }
            if (face) on_faces++;
        }
        EXPECT_GT(on_faces, N_DIM == 3 ? 8u : 1u) << prefix;
        EXPECT_EQ(unpaired_edges(box, lo, hi), std::make_pair(size_t(0), size_t(0))) << prefix;
    }
}

TEST(RegionSnapshotsTest, C0ProjectionAveragesAcrossPeriodicBoundaries) {
    // The nodes, and RECONSTRUCTION_TENO's points inside the edges, on x = 0 and x = 1 are one point each: the surfaces meet
    // both ends of the period with the same values, which each side's cells alone would not give
    if (comm::size() > 1) GTEST_SKIP() << "serial";
    const std::string dir = fresh_dir("c0_periodic");
    const std::string plane = std::string("region = {type = \"cut_plane\", point = ") + point(0.43, 0.5, 0.5) +
                              ", normal = " + point(0.0, 1.0, 0.2) + "}\n";
    for (const std::string & reconstruction : {RECONSTRUCTION_MUSCL, RECONSTRUCTION_TENO}) {
        const std::string prefix = dir + "/" + (reconstruction == RECONSTRUCTION_MUSCL ? "muscl" : "teno");
        const std::string fields = "continuity = \"C0\"\nformat = \"vtu\"\ninterval = 1\nfields = [\"RHO\"]\n";
        run_case(c0_case("cartesian", 12,
                         "[[write_data]]\nprefix = \"" + prefix + "_f\"\n" + fields + FRONT + "[[write_data]]\nprefix = \"" +
                             prefix + "_c\"\n" + fields + plane,
                         "n_steps = 1\ndt = 1.0e-6\n", reconstruction, true));
        for (const char * surface : {"_f", "_c"}) {
            const std::string s = read_all(prefix + surface + "_000000.vtp");
            const std::vector<double> x = as<double>(appended_array(s, "Points")), rho = as<double>(appended_array(s, "RHO"));
            std::vector<std::pair<std::array<double, 2>, double>> left, right;
            for (size_t i = 0; i < rho.size(); i++) {
                const std::pair<std::array<double, 2>, double> v{{x[3 * i + 1], x[3 * i + 2]}, rho[i]};
                if (x[3 * i] == 0.0) left.push_back(v);
                if (x[3 * i] == 1.0) right.push_back(v);
            }
            ASSERT_GE(left.size(), N_DIM == 3 ? 2u : 1u) << prefix << surface;
            ASSERT_EQ(left.size(), right.size()) << prefix << surface;
            for (const auto & [p, value] : left) {
                const auto match = std::find_if(right.begin(), right.end(), [&](const auto & r) {
                    return std::abs(r.first[0] - p[0]) < 1e-12 && std::abs(r.first[1] - p[1]) < 1e-12;
                });
                ASSERT_NE(match, right.end()) << prefix << surface;
                EXPECT_NEAR(match->second, value, 1e-12) << prefix << surface;
            }
        }
    }
}

TEST(RegionSnapshotsTest, C0VolumesHaveOneValuePerNodeAtTheOrderOfTheReconstruction) {
    // The whole mesh's and a box's RHO and U at the nodes, P a cell field still: the nodes' RHO falls by far more
    // than 4 per halving of RECONSTRUCTION_TENO's cells (the cell averages at the nodes would by 2) away from the
    // extrapolated x boundaries, and the box's nodes carry the whole mesh's values, averaged over cells it leaves out
    if (comm::size() > 1) GTEST_SKIP() << "serial";
    const std::string dir = fresh_dir("c0_volume");
    const std::string box = std::string("region = {type = \"") + (N_DIM == 3 ? "box" : "rectangle") + "\", center = " +
                            point(0.5, 0.4, 0.5) + ", size = " + point(0.3, 0.4, 0.5) + "}\n";
    std::vector<double> errors;
    for (const int n : {16, 32}) {
        const std::string prefix = dir + "/n" + std::to_string(n);
        const std::string fields = "continuity = \"C0\"\nformat = \"vtu\"\ninterval = 1\nfields = [\"RHO\", \"U\", \"CFL\"]\n";
        run_case(c0_case("cartesian", n,
                         "[[write_data]]\nprefix = \"" + prefix + "\"\n" + fields + "[[write_data]]\nprefix = \"" + prefix +
                             "b\"\n" + fields + box,
                         "n_steps = 1\ndt = 1.0e-6\n", RECONSTRUCTION_TENO));
        const std::string s = read_all(prefix + "_000000.vtu");
        const std::string point_data = s.substr(s.find("<PointData>"), s.find("</PointData>") - s.find("<PointData>"));
        const std::string cell_data = s.substr(s.find("<CellData>"), s.find("</CellData>") - s.find("<CellData>"));
        EXPECT_NE(point_data.find("Name=\"RHO\""), std::string::npos);
        EXPECT_NE(point_data.find("Name=\"U\" NumberOfComponents=\"3\""), std::string::npos);
        EXPECT_NE(cell_data.find("Name=\"CFL\""), std::string::npos);
        EXPECT_EQ(cell_data.find("Name=\"RHO\""), std::string::npos);
        EXPECT_NE(s.find("Name=\"CONTINUITY\""), std::string::npos);
        EXPECT_NE(s.find("\"continuity\":\"C0\""), std::string::npos);
        const std::vector<double> x = reals(s, "Points"), rho = reals(s, "RHO");
        ASSERT_EQ(rho.size() * 3, x.size()) << n;
        EXPECT_EQ(reals(s, "U").size(), x.size()) << n;
        double worst = 0.0;
        std::map<std::array<double, 3>, double> at;
        for (size_t i = 0; i < rho.size(); i++) {
            at[{x[3 * i], x[3 * i + 1], x[3 * i + 2]}] = rho[i];
            if (x[3 * i] < 0.2 || x[3 * i] > 0.8) continue;
            const double exact = 1.0 + 0.2 * std::sin(2.0 * std::numbers::pi * x[3 * i]) * std::cos(std::numbers::pi * x[3 * i + 1]);
            worst = std::max(worst, std::abs(rho[i] - exact));
        }
        errors.push_back(worst);
        const std::string b = read_all(prefix + "b_000000.vtu");
        const std::vector<double> y = reals(b, "Points"), rho_b = reals(b, "RHO");
        ASSERT_EQ(rho_b.size() * 3, y.size()) << n;
        ASSERT_GT(rho_b.size(), 20u) << n;
        ASSERT_LT(rho_b.size(), rho.size()) << n;
        for (size_t i = 0; i < rho_b.size(); i++) {
            const auto match = at.find({y[3 * i], y[3 * i + 1], y[3 * i + 2]});
            ASSERT_NE(match, at.end()) << n;
            EXPECT_EQ(match->second, rho_b[i]) << n;
        }
    }
    EXPECT_GT(errors[0] / errors[1], 8.0) << errors[0] << " " << errors[1];
}

TEST(RegionSnapshotsTest, C0VolumesAreOfTheirOwnStep) {
    // A snapshot inside a run, which the step queue runs past, has the node values of its step: those of the same
    // step written at the end of a run
    if (comm::size() > 1) GTEST_SKIP() << "serial";
    const std::string dir = fresh_dir("c0_volume_step");
    std::vector<double> rho;
    for (const int n_steps : {4, 2}) {
        const std::string prefix = dir + "/s" + std::to_string(n_steps);
        run_case(c0_case("cartesian", 8,
                         "[[write_data]]\nprefix = \"" + prefix +
                             "\"\ncontinuity = \"C0\"\nformat = \"vtu\"\ninterval = 2\nfields = [\"RHO\"]\n",
                         "n_steps = " + std::to_string(n_steps) + "\ndt = 1.0e-3\n"));
        rho.push_back(0.0);
        for (const double v : reals(read_all(prefix + "_000002.vtu"), "RHO")) rho.back() += v * v;
        EXPECT_NE(rho.back(), 0.0);
    }
    EXPECT_EQ(rho[0], rho[1]);
}

TEST(RegionSnapshotsTest, C0HighOrderViewsShareTheirPoints) {
    // With TENO, a C0 snapshot also writes the high-order view, its Lagrange cells welded: one point per position (a
    // pyramid's base and its neighbor's face too), its values the mean of the per-cell view's values there
    if (comm::size() > 1) GTEST_SKIP() << "serial";
    const std::string dir = fresh_dir("c0_high_order");
    const std::string fields = "format = \"vtu\"\ninterval = 1\nfields = [\"RHO\", \"U\"]\n";
    run_case(c0_case(N_DIM == 3 ? "cartesian_mixed" : "cartesian_tri", 4,
                     "[[write_data]]\nprefix = \"" + dir + "/c\"\ncontinuity = \"C0\"\n" + fields +
                         "[[write_data]]\nprefix = \"" + dir + "/d\"\n" + fields,
                     "n_steps = 1\ndt = 1.0e-3\n", RECONSTRUCTION_TENO));
    const std::string c = read_all(dir + "/c_high_order_000001.vtu"), d = read_all(dir + "/d_high_order_000001.vtu");
    EXPECT_NE(c.find("Name=\"CONTINUITY\""), std::string::npos);
    using Position = std::array<int64_t, 3>;
    const auto position = [](const std::vector<double> & x, const size_t i) {
        // The nodes lie at multiples of 1/24, far from the bins' edges
        return Position{std::llround(x[3 * i] * 1e5), std::llround(x[3 * i + 1] * 1e5), std::llround(x[3 * i + 2] * 1e5)};
    };
    const std::vector<double> xd = reals(d, "Points"), rho_d = reals(d, "RHO");
    // Per cell: a pyramid's two tetrahedra give its value twice
    std::map<Position, std::vector<double>> cells;
    for (size_t i = 0; i < rho_d.size(); i++) cells[position(xd, i)].push_back(rho_d[i]);
    std::map<Position, std::pair<double, size_t>> mean;
    for (auto & [x, values] : cells) {
        std::sort(values.begin(), values.end());
        for (size_t k = 0; k < values.size(); k++) {
            if (k > 0 && values[k] - values[k - 1] <= 1e-11) continue;
            mean[x].first += values[k];
            mean[x].second++;
        }
    }
    const std::vector<double> xc = reals(c, "Points"), rho_c = reals(c, "RHO");
    ASSERT_EQ(rho_c.size(), mean.size());
    ASSERT_LT(rho_c.size(), rho_d.size());
    // Single precision cannot tell a pyramid's two values (alike to round-off) from neighbors' (1e-6 apart)
    const bool values = sizeof(rtype) == sizeof(double);
    for (size_t i = 0; i < rho_c.size(); i++) {
        const auto match = mean.find(position(xc, i));
        ASSERT_NE(match, mean.end()) << i;
        if (values) {
            EXPECT_NEAR(rho_c[i], match->second.first / double(match->second.second), 1e-13) << i;
        }
    }
    EXPECT_EQ(as<int64_t>(appended_array(c, "connectivity")).size(), rho_d.size());
}

TEST(RegionSnapshotsTest, C0VolumesKeysThatDoNotFitAreErrors) {
    const std::string dir = fresh_dir("c0_volume_errors");
    auto message = [&](const std::string & keys) {
        Solver solver;
        try {
            solver.init(parse_toml(c0_case("cartesian", 8, "[[write_data]]\nprefix = \"" + dir + "/e\"\ninterval = 1\n" +
                                                               "continuity = \"C0\"\n" + keys,
                                           "n_steps = 1\ndt = 1.0e-6\n", RECONSTRUCTION_TENO)));
        } catch (const InputError & e) {
            return std::string(e.what());
        }
        return std::string();
    };
    EXPECT_NE(message("format = \"restart\"\n").find("restart files hold the cell averages"), std::string::npos);
    EXPECT_EQ(message("format = \"vtu\"\nhigh_order = true\nfields = [\"RHO\"]\n"), "");
    EXPECT_NE(message("format = \"vtu\"\nfields = [\"CFL\"]\n").find("no field with values at the nodes"),
              std::string::npos);
    EXPECT_EQ(message("format = \"vtu\"\nfields = [\"RHO\", \"CFL\"]\n"), "");
}

TEST(RegionSnapshotsTest, C0BoundaryZonesAverageTheirFacesBoundaryStatesAtTheNodes) {
    // A no-slip wall's nodes have zero velocity; each node's RHO is the mean of the faces' sharing it, which the
    // default writes one per face (3D: polygons; 2D: at the faces' centers along the wall)
    if (comm::size() > 1) GTEST_SKIP() << "serial";
    const std::string dir = fresh_dir("c0_zones");
    std::string input = c0_case("cartesian", 6,
                                "[[write_data]]\nprefix = \"" + dir + "/c\"\nformat = \"vtu\"\ninterval = 1\n"
                                "continuity = \"C0\"\nregion = \"bottom\"\nfields = [\"RHO\", \"U\"]\n"
                                "[[write_data]]\nprefix = \"" + dir + "/d\"\nformat = \"vtu\"\ninterval = 1\n"
                                "region = \"bottom\"\nfields = [\"RHO\", \"U\"]\n",
                                "n_steps = 1\ndt = 1.0e-4\n");
    const std::string outlet = "name = \"bottom\"\ntype = \"outlet_extrapolation\"";
    input.replace(input.find(outlet), outlet.size(), "name = \"bottom\"\ntype = \"wall_adiabatic\"");
    const std::string euler = "type = \"euler\"";
    input.replace(input.find(euler), euler.size(), "type = \"navier_stokes\"\nmu = 0.01\nPr = 0.72");
    run_case(input);
    const std::string c = read_all(dir + "/c_000001.vtp");
    EXPECT_NE(c.find("Name=\"CONTINUITY\""), std::string::npos);
    const std::vector<double> x = as<double>(appended_array(c, "Points")), rho = as<double>(appended_array(c, "RHO"));
    ASSERT_EQ(rho.size() * 3, x.size());
    ASSERT_EQ(rho.size(), N_DIM == 3 ? 7u * 5u : 7u);
    for (const char * u : {"U_X", "U_Y"}) {
        for (const double v : as<double>(appended_array(c, u))) EXPECT_EQ(v, 0.0) << u;
    }
    const std::string d = read_all(dir + "/d_000001.vtp");
    const std::vector<double> rho_d = as<double>(appended_array(d, "RHO"));
    std::map<std::array<double, 3>, std::pair<double, int>> sums;
    if (N_DIM == 3) {
        const std::vector<double> y = as<double>(appended_array(d, "Points"));
        const std::vector<int64_t> ids = as<int64_t>(appended_array(d, "connectivity")),
                                   offsets = as<int64_t>(appended_array(d, "offsets"));
        ASSERT_EQ(offsets.size(), rho_d.size());
        for (size_t f = 0, first = 0; f < offsets.size(); first = size_t(offsets[f++])) {
            for (size_t k = first; k < size_t(offsets[f]); k++) {
                const size_t v = size_t(ids[k]);
                auto & [sum, n] = sums[{y[3 * v], y[3 * v + 1], y[3 * v + 2]}];
                sum += rho_d[f];
                n++;
            }
        }
    } else {
        // The faces' centers, one per face along the wall: their ends are 1/12 to either side
        const std::vector<double> y = as<double>(appended_array(d, "Points"));
        ASSERT_EQ(y.size(), 3 * rho_d.size());
        for (size_t f = 0; f < rho_d.size(); f++) {
            for (const double side : {-1.0 / 12.0, 1.0 / 12.0}) {
                auto & [sum, n] = sums[{std::round((y[3 * f] + side) * 12.0) / 12.0, 0.0, 0.0}];
                sum += rho_d[f];
                n++;
            }
        }
    }
    for (size_t i = 0; i < rho.size(); i++) {
        const std::array<double, 3> key = N_DIM == 3 ? std::array<double, 3>{x[3 * i], x[3 * i + 1], x[3 * i + 2]}
                                                     : std::array<double, 3>{std::round(x[3 * i] * 12.0) / 12.0, 0.0, 0.0};
        const auto match = sums.find(key);
        ASSERT_NE(match, sums.end()) << i;
        EXPECT_NEAR(rho[i], match->second.first / match->second.second, 1e-14) << i;
    }
}

#ifdef Mallard_HAS_HDF5
TEST(RegionSnapshotsTest, C0VolumesDoNotDependOnTheRankCount) {
    if (comm::size() > 1 && !have_parallel_hdf5()) GTEST_SKIP() << "needs parallel HDF5";
    const std::string mesh = N_DIM == 3 ? "cartesian_mixed" : "cartesian_tri";
    const std::string box = std::string("region = {type = \"") + (N_DIM == 3 ? "box" : "rectangle") + "\", center = " +
                            point(0.5, 0.4, 0.5) + ", size = " + point(0.3, 0.4, 0.5) + "}\n";
    for (const std::string & reconstruction : {RECONSTRUCTION_MUSCL, RECONSTRUCTION_TENO}) {
        const std::string sub = reconstruction == RECONSTRUCTION_MUSCL ? "muscl" : "teno";
        const std::string input = c0_case(mesh, 10, "", "n_steps = 2\ndt = 2.0e-2\n", reconstruction);
        const std::string writer = "interval = 2\nseries = false\ncontinuity = \"C0\"\nfields = [\"RHO\", \"U\", \"CFL\"]\n";
        // With TENO, the welded high-order view too
        std::vector<std::string> stems = {"_000002"};
        if (reconstruction == RECONSTRUCTION_TENO) stems.push_back("_high_order_000002");
        expect_vtkhdf_output_matches_serial(input, writer, (scratch_dir() / ("region_snapshots_c0_ranks_" + sub)).string(),
                                            stems);
        expect_vtkhdf_output_matches_serial(input, writer + box,
                                            (scratch_dir() / ("region_snapshots_c0_ranks_box_" + sub)).string(),
                                            {"_000002"});
        // On curved walls, the welded points from their owner cells
        expect_vtkhdf_output_matches_serial(annulus_case("", "n_steps = 2\ndt = 2.0e-2\n", reconstruction), writer,
                                            (scratch_dir() / ("region_snapshots_c0_ranks_annulus_" + sub)).string(), stems);
        const std::string dir = fresh_dir("c0_ranks_xdmf_" + sub);
        const auto with = [&](const std::string & name) {
            return input + "[[write_data]]\nprefix = \"" + dir + "/" + name + "\"\nformat = \"xdmf\"\ninterval = 2\n" +
                   "continuity = \"C0\"\nfields = [\"RHO\", \"U\", \"CFL\"]\n";
        };
        Solver distributed;
        distributed.init(parse_toml(with("d")));
        distributed.run();
        Solver serial;
        serial.set_distributed(false);
        serial.init(parse_toml(with(serial_name("s"))));
        serial.run();
        comm::barrier();
        if (!comm::is_root()) continue;
        const auto a = h5_all_datasets(dir + "/d_000002.h5"), b = h5_all_datasets(dir + "/s_000002.h5");
        EXPECT_TRUE(b.count("fields/RHO") && b.count("fields/U") && b.count("fields/CFL")) << sub;
        for (const auto & [name, bytes] : b) {
            EXPECT_TRUE(a.count(name) && a.at(name) == bytes) << sub << " " << name << " on " << comm::size() << " ranks";
        }
        const std::string xmf = read_all(dir + "/d_000002.xmf");
        EXPECT_NE(xmf.find("Name=\"RHO\" AttributeType=\"Scalar\" Center=\"Node\""), std::string::npos) << xmf;
        EXPECT_NE(xmf.find("Name=\"CFL\" AttributeType=\"Scalar\" Center=\"Cell\""), std::string::npos) << xmf;
    }
}
#endif

namespace {

/** @brief The data rows of a probe's CSV file, each its numbers, keyed by the header's names. */
std::vector<std::map<std::string, double>> probe_rows(const std::string & file) {
    std::ifstream in(file);
    std::string line;
    std::getline(in, line);
    std::vector<std::string> names;
    std::stringstream hs(line);
    for (std::string cell; std::getline(hs, cell, ',');) names.push_back(cell);
    std::vector<std::map<std::string, double>> rows;
    while (std::getline(in, line)) {
        if (line.empty() || !(std::isdigit(static_cast<unsigned char>(line[0])))) continue;
        std::stringstream ss(line);
        std::map<std::string, double> row;
        std::string cell;
        for (size_t i = 0; std::getline(ss, cell, ','); i++) row[names.at(i)] = std::stod(cell);
        rows.push_back(row);
    }
    return rows;
}

std::string points_list(const std::vector<std::array<double, 3>> & x) {
    std::ostringstream s;
    s << std::setprecision(17) << "[";
    for (size_t i = 0; i < x.size(); i++) {
        s << (i ? ", [" : "[") << x[i][0] << ", " << x[i][1];
        if (N_DIM == 3) s << ", " << x[i][2];
        s << "]";
    }
    s << "]";
    return s.str();
}

} // namespace

TEST(RegionSnapshotsTest, C0ProbesAreContinuousAcrossCells) {
    // Pairs of points on either side of faces, 1e-7 from them: a probe reading each cell's polynomial jumps between
    // them, a C0 one does not
    if (comm::size() > 1) GTEST_SKIP() << "serial";
    const std::string dir = fresh_dir("c0_probes_continuous");
    // 1e-7 from the faces, farther where rtype cannot tell the sides apart there
    const double gap = written(1.0e-7);
    std::vector<std::array<double, 3>> x;
    for (const double face : {2.0 / 6.0, 3.0 / 6.0, 4.0 / 6.0}) {
        for (const double side : {-gap, gap}) x.push_back({face + side, 0.43, 0.61});
    }
    const std::vector<std::string> meshes =
        N_DIM == 3 ? std::vector<std::string>{"cartesian_tet", "cartesian_prism"} : std::vector<std::string>{"cartesian_tri"};
    for (const std::string & mesh : meshes) {
    for (const std::string & reconstruction : {RECONSTRUCTION_MUSCL, RECONSTRUCTION_TENO}) {
        SCOPED_TRACE(mesh + " " + reconstruction);
        const std::string fields = "type = \"points\"\npoints = " + points_list(x) + "\ninterval = 1\n";
        run_case(c0_case(mesh, 6,
                         "[[probes]]\nname = \"c\"\nfile = \"" + dir + "/c.csv\"\ncontinuity = \"C0\"\n" + fields +
                             "fields = [\"RHO\", \"P\", \"U\", \"Q_CRITERION\"]\n"
                             "[[probes]]\nname = \"d\"\nfile = \"" + dir + "/d.csv\"\nsampling = \"point\"\n" + fields +
                             "fields = [\"RHO\", \"P\", \"U\"]\n",
                         "n_steps = 1\ndt = 1.0e-3\n", reconstruction));
        const auto c = probe_rows(dir + "/c.csv"), d = probe_rows(dir + "/d.csv");
        ASSERT_EQ(c.size(), d.size());
        ASSERT_GE(c.size(), x.size());
        double jump_c = 0.0, jump_d = 0.0, jump_q = 0.0;
        for (size_t r = c.size() - x.size(); r < c.size(); r += 2) {
            for (const char * v : {"RHO", "U_X", "U_Y"}) {
                jump_c = std::max(jump_c, std::abs(c[r].at(v) - c[r + 1].at(v)));
                jump_d = std::max(jump_d, std::abs(d[r].at(v) - d[r + 1].at(v)));
            }
            jump_q = std::max(jump_q, std::abs(c[r].at("Q_CRITERION") - c[r + 1].at("Q_CRITERION")));
        }
        EXPECT_GT(jump_d, 1.0e-5);
        EXPECT_LT(jump_c, 10.0 * gap);
        EXPECT_LT(jump_q, 1.0e3 * gap);
    }
    }
    std::string sampling = read_all(dir + "/c.csv");
    EXPECT_NE(sampling.find("\"continuity\":\"C0\""), std::string::npos);
}

TEST(RegionSnapshotsTest, C0ProbesReadTheC0Snapshots) {
    // At the points of the C0 snapshots (MUSCL: the mesh nodes; TENO order 4: the welded high-order view's nodes, at
    // thirds of the cells), a C0 probe reads the snapshots' values
    if (comm::size() > 1) GTEST_SKIP() << "serial";
    const std::string dir = fresh_dir("c0_probes_snapshots");
    for (const bool teno : {false, true}) {
        SCOPED_TRACE(teno ? "TENO" : "MUSCL");
        const int n = 4;
        const double h = teno ? 1.0 / (3.0 * n) : 1.0 / n;
        std::vector<std::array<double, 3>> x;
        for (const int i : {1, 2, 3}) {
            for (const int j : {1, 2}) x.push_back({i * h, j * h + (teno ? 0.0 : 0.25), N_DIM == 3 ? 2 * h : 0.0});
        }
        run_case(c0_case("cartesian", n,
                         "[[write_data]]\nprefix = \"" + dir + "/v\"\nformat = \"vtu\"\ninterval = 1\ncontinuity = \"C0\"\n"
                         "fields = [\"RHO\", \"P\"]\n"
                         "[[probes]]\nname = \"c\"\nfile = \"" + dir + "/c.csv\"\ncontinuity = \"C0\"\ntype = \"points\"\n"
                         "points = " + points_list(x) + "\ninterval = 1\nfields = [\"RHO\", \"P\"]\n",
                         "n_steps = 1\ndt = 1.0e-3\n", teno ? RECONSTRUCTION_TENO : RECONSTRUCTION_MUSCL));
        const std::string v = read_all(dir + (teno ? "/v_high_order_000001.vtu" : "/v_000001.vtu"));
        const std::vector<double> points = reals(v, "Points"), rho = reals(v, "RHO");
        const auto rows = probe_rows(dir + "/c.csv");
        ASSERT_GE(rows.size(), x.size());
        for (size_t i = 0; i < x.size(); i++) {
            const auto & row = rows[rows.size() - x.size() + i];
            size_t found = rho.size();
            for (size_t p = 0; p < rho.size(); p++) {
                bool same = true;
                for (size_t d = 0; d < N_DIM; d++) same = same && std::abs(points[3 * p + d] - x[i][d]) < written(1e-12);
                if (same) found = p;
            }
            ASSERT_LT(found, rho.size()) << i;
            EXPECT_NEAR(row.at("RHO"), rho[found], written(1e-12)) << i;
        }
    }
}

TEST(RegionSnapshotsTest, C0OnCurvedMeshes) {
    // On the annulus with curved walls: the welded high-order view has one point per position, those of the walls
    // on their circles, and C0 probes at its points read its values; MUSCL writes the volume's node values
    if (comm::size() > 1) GTEST_SKIP() << "serial";
    const std::string dir = fresh_dir("c0_curved");
    const std::string writer = "[[write_data]]\nprefix = \"" + dir + "/v\"\nformat = \"vtu\"\ninterval = 1\n"
                               "continuity = \"C0\"\nfields = [\"RHO\", \"P\"]\n";
    run_case(annulus_case(writer, "n_steps = 1\ndt = 1.0e-3\n", RECONSTRUCTION_TENO));
    const auto points_of = [&] {
        return reals(read_all(dir + "/v_high_order_000001.vtu"), "Points");
    };
    const std::vector<double> points = points_of();
    std::set<std::array<double, 3>> distinct;
    size_t on_wall = 0;
    std::vector<std::array<double, 3>> x;
    for (size_t p = 0; 3 * p < points.size(); p++) {
        const std::array<double, 3> y = {points[3 * p], points[3 * p + 1], points[3 * p + 2]};
        distinct.insert(y);
        const double r = std::hypot(y[0], y[1]);
        if (std::abs(r - 1.0) < written(1e-12) || std::abs(r - 2.0) < written(2e-12)) on_wall++;
        if (r > 1.0 + 1e-9 && r < 1.2 && x.size() < 8 && p % 5 == 0) x.push_back(y);
    }
    EXPECT_EQ(distinct.size(), points.size() / 3);
    // q = 3: three points on each wall edge, of 16 edges per circle (3D: on 5 levels of the two layers)
    EXPECT_GE(on_wall, size_t(2 * 16 * 3 * (N_DIM == 3 ? 5 : 1)));
    ASSERT_GE(x.size(), 4u);
    run_case(annulus_case(writer + "[[probes]]\nname = \"c\"\nfile = \"" + dir + "/c.csv\"\ncontinuity = \"C0\"\n"
                                   "type = \"points\"\npoints = " + points_list(x) + "\ninterval = 1\nfields = [\"RHO\"]\n",
                          "n_steps = 1\ndt = 1.0e-3\n", RECONSTRUCTION_TENO));
    const std::vector<double> again = points_of(),
                              rho = reals(read_all(dir + "/v_high_order_000001.vtu"), "RHO");
    EXPECT_EQ(again, points);
    const auto rows = probe_rows(dir + "/c.csv");
    ASSERT_GE(rows.size(), x.size());
    for (size_t i = 0; i < x.size(); i++) {
        size_t found = rho.size();
        for (size_t p = 0; p < rho.size(); p++) {
            if (points[3 * p] == x[i][0] && points[3 * p + 1] == x[i][1] && points[3 * p + 2] == x[i][2]) found = p;
        }
        ASSERT_LT(found, rho.size()) << i;
        EXPECT_NEAR(rows[rows.size() - x.size() + i].at("RHO"), rho[found], written(1e-12)) << i;
    }
    run_case(annulus_case(writer, "n_steps = 1\ndt = 1.0e-3\n", RECONSTRUCTION_MUSCL));
    const std::string v = read_all(dir + "/v_000001.vtu");
    EXPECT_NE(v.find("\"continuity\":\"C0\""), std::string::npos);
    EXPECT_EQ(reals(v, "RHO").size(), reals(v, "Points").size() / 3);
}

TEST(RegionSnapshotsTest, C0SurfacesOnCurvedMeshes) {
    // On the annulus with curved walls, an isosurface and a shape across the inner wall are cut from the curved
    // cells' straight versions: the level and the shape's distance exact at every vertex, no edge shared by more
    // than two elements, the shape reaching the inner wall's straight faces, and the same on any number of ranks
    const std::string dir = fresh_dir("c0_curved_surfaces");
    const std::array<double, 3> center{0.0, 1.0, 0.5};
    for (const std::string & reconstruction : {RECONSTRUCTION_MUSCL, RECONSTRUCTION_TENO}) {
        const std::string sub = reconstruction == RECONSTRUCTION_MUSCL ? "muscl" : "teno";
        const auto with = [&](const std::string & run) {
            const std::string fields = "format = \"vtu\"\ninterval = 1\ncontinuity = \"C0\"\nfields = [\"RHO\", \"U\"]\n";
            return annulus_case("[[write_data]]\nprefix = \"" + dir + "/" + run + "/f\"\n" + fields + FRONT +
                                    "[[write_data]]\nprefix = \"" + dir + "/" + run + "/s\"\n" + fields +
                                    "region = {type = \"sphere\", center = " + point(center[0], center[1], center[2]) +
                                    ", radius = 0.45, filled = false}\n",
                                "n_steps = 1\ndt = 1.0e-3\n", reconstruction);
        };
        Solver distributed;
        distributed.init(parse_toml(with(sub + "_d")));
        distributed.run();
        Solver serial;
        serial.set_distributed(false);
        serial.init(parse_toml(with(serial_name(sub + "_s"))));
        serial.run();
        comm::barrier();
        if (!comm::is_root()) continue;
        // The chord of a wall's cell, 1/16 of the circle, lies within 1 - cos(pi / 16) of it
        const double sag = 1.0 - std::cos(std::numbers::pi / 16.0);
        for (const char * f : {"/f_000001.vtp", "/s_000001.vtp"}) {
            const std::string file = sub + f;
            const std::string text = read_all(dir + "/" + sub + "_s" + f);
            EXPECT_EQ(without_run_metadata(read_all(dir + "/" + sub + "_d" + f)), without_run_metadata(text))
                << file << " on " << comm::size() << " ranks";
            EXPECT_NE(text.find("\"continuity\":\"C0\""), std::string::npos) << file;
            EXPECT_EQ(unpaired_edges(text).second, 0u) << file;
            const std::vector<double> x = as<double>(appended_array(text, "Points"));
            const std::vector<double> rho = as<double>(appended_array(text, "RHO"));
            ASSERT_GT(x.size(), N_DIM == 3 ? 60u : 12u) << file;
            ASSERT_EQ(rho.size() * 3, x.size()) << file;
            double r_min = 3.0, r_max = 0.0;
            for (size_t i = 0; i < rho.size(); i++) {
                const double r = std::hypot(x[3 * i], x[3 * i + 1]);
                r_min = std::min(r_min, r);
                r_max = std::max(r_max, r);
                if (f[1] == 'f') {
                    EXPECT_NEAR(rho[i], 1.1, 1e-12) << file;
                } else {
                    double d = 0.0;
                    for (size_t k = 0; k < N_DIM; k++) d += (x[3 * i + k] - center[k]) * (x[3 * i + k] - center[k]);
                    EXPECT_NEAR(std::sqrt(d), 0.45, 1e-12) << file;
                }
            }
            EXPECT_GE(r_min, 1.0 - sag - 1e-12) << file;
            EXPECT_LE(r_max, 2.0 + 1e-12) << file;
            if (f[1] == 's') {
                EXPECT_LT(r_min, 1.0 + 1e-12) << file << ": the shape stops short of the inner wall";
            }
        }
    }
}

TEST(RegionSnapshotsTest, C0ProbesAndSnapshotsAreTheSameOnTheStepGraph) {
    // Steps queued on the device, each probe sampled and each snapshot projected inside the step graph (whose
    // capture records no fence, allocation or host copy), write what the host's steps write, bit for bit
    if (comm::size() > 1) GTEST_SKIP() << "serial";
    if (Solver::are_cuda_graphs_off()) GTEST_SKIP() << "MALLARD_TEST_CUDA_GRAPHS=off";
    const std::string dir = fresh_dir("c0_step_graph");
    std::map<std::string, std::string> files[2];
    for (const int queue : {0, 1}) {
        const std::string sub = dir + "/q" + std::to_string(queue);
        const std::string writers =
            "[[write_data]]\nprefix = \"" + sub + "/v\"\nformat = \"vtu\"\ninterval = 2\ncontinuity = \"C0\"\n"
            "fields = [\"RHO\", \"U\", \"Q_CRITERION\"]\n"
            "[[probes]]\nname = \"line\"\nfile = \"" + sub + "/line.csv\"\ncontinuity = \"C0\"\ntype = \"line\"\n"
            "start = " + point(0.05, 0.3, 0.4) + "\nend = " + point(0.95, 0.7, 0.6) + "\nn_points = 17\ninterval = 1\n"
            "fields = [\"RHO\", \"U\", \"VORTICITY" + std::string(N_DIM == 3 ? "_Z" : "") + "\"]\nreductions = [\"mean\"]\n"
            "reductions_file = \"" + sub + "/line_reductions.csv\"\n";
        const StepGraphGuard guard;
        Solver solver;
        solver.set_uncaptured_step_graphs(queue > 0);
        solver.init(parse_toml(c0_case(N_DIM == 3 ? "cartesian_mixed" : "cartesian_tri", 6, writers,
                                       "n_steps = 4\ndt = 1.0e-3\nstep_queue = " + std::to_string(queue == 0 ? 0 : 3) + "\n",
                                       RECONSTRUCTION_TENO)));
        solver.run();
        if (queue > 0) {
            EXPECT_TRUE(solver.step_graph_unsupported().empty()) << solver.step_graph_unsupported();
            EXPECT_GT(guard.captures(), 0u);
            EXPECT_GT(solver.get_queued_steps(), 0u);
            for (const std::string & violation : guard.violations()) ADD_FAILURE() << "in a step graph's capture: " << violation;
        }
        for (const std::string f : {"v_000002.vtu", "v_000004.vtu", "v_high_order_000004.vtu"}) {
            const std::string text = read_all(sub + "/" + f);
            files[queue][f] = appended_array(text, "RHO") + appended_array(text, "U") +
                              (f.find("high_order") == std::string::npos ? appended_array(text, "Q_CRITERION") : "");
        }
        for (const std::string f : {"line.csv", "line_reductions.csv"}) {
            std::string rows;
            std::ifstream in(sub + "/" + f);
            for (std::string line; std::getline(in, line);) {
                if (!line.empty() && std::isdigit(static_cast<unsigned char>(line[0]))) rows += line + "\n";
            }
            files[queue][f] = rows;
        }
    }
    for (const auto & [f, bytes] : files[0]) {
        EXPECT_GT(bytes.size(), 100u) << f;
        EXPECT_TRUE(bytes == files[1][f]) << f << " differs between the host's steps and the step graph's";
    }
}

TEST(RegionSnapshotsTest, C0ProbesDoNotDependOnTheRankCount) {
    // On a mixed mesh, and on the curved annulus (each cell's polynomials at its own nodes on the exact walls)
    const std::string dir = fresh_dir("c0_probes_ranks");
    for (const bool annulus : {false, true}) {
    for (const std::string & reconstruction : {RECONSTRUCTION_MUSCL, RECONSTRUCTION_TENO}) {
        const auto input = [&](const std::string & sub) {
            const std::string probe =
                "[[probes]]\nname = \"line\"\nfile = \"" + dir + "/" + sub + ".csv\"\ncontinuity = \"C0\"\n"
                "type = \"line\"\nstart = " + (annulus ? point(1.0, 0.05, 0.4) : point(0.05, 0.3, 0.4)) +
                "\nend = " + (annulus ? point(0.0, 1.95, 0.6) : point(0.95, 0.7, 0.6)) +
                "\nn_points = 23\ninterval = 2\nfields = [\"RHO\", \"U\", \"P\", \"Q_CRITERION\"]\n"
                "reductions_file = \"" + dir + "/" + sub + "_reductions.csv\"\nreductions = [\"mean\", \"max\"]\n";
            return annulus ? annulus_case(probe, "n_steps = 4\ndt = 1.0e-3\n", reconstruction)
                           : c0_case(N_DIM == 3 ? "cartesian_mixed" : "cartesian_tri", 6, probe, "n_steps = 4\ndt = 1.0e-3\n",
                                     reconstruction);
        };
        {
            Solver distributed;
            distributed.set_uncaptured_step_graphs(true);
            distributed.init(parse_toml(input("d")));
            distributed.run();
            Solver serial;
            serial.set_distributed(false);
            serial.set_uncaptured_step_graphs(true);
            serial.init(parse_toml(input(serial_name("s"))));
            serial.run();
        }
        comm::barrier();
        if (!comm::is_root()) continue;
        for (const std::string f : {".csv", "_reductions.csv"}) {
            const std::string serial = without_run_metadata(read_all(dir + "/s" + f));
            EXPECT_GT(serial.size(), 500u) << f;
            EXPECT_EQ(without_run_metadata(read_all(dir + "/d" + f)), serial)
                << reconstruction << f << (annulus ? " annulus" : "") << " on " << comm::size() << " ranks";
        }
    }
    }
}

TEST(RegionSnapshotsTest, C0ProbesKeysThatDoNotFitAreErrors) {
    const std::string dir = fresh_dir("c0_probe_errors");
    auto message = [&](const std::string & keys) {
        Solver solver;
        try {
            solver.init(parse_toml(c0_case("cartesian", 6,
                                           "[statistics]\nfields = [\"P\"]\n[[probes]]\nname = \"p\"\ninterval = 1\n"
                                           "continuity = \"C0\"\n" + keys,
                                           "n_steps = 1\ndt = 1.0e-6\n")));
        } catch (const InputError & e) {
            return std::string(e.what());
        }
        return std::string();
    };
    const std::string at = "type = \"point\"\npoint = " + point(0.4, 0.4, 0.4) + "\n";
    EXPECT_EQ(message(at + "fields = [\"RHO\"]\nfile = \"" + dir + "/a.csv\"\n"), "");
    EXPECT_NE(message(at + "fields = [\"RHO\"]\nsampling = \"cell\"\n").find("reads cell averages"), std::string::npos);
    EXPECT_NE(message(at + "fields = [\"MEAN_P\"]\n").find("no value at a point"), std::string::npos);
    EXPECT_NE(message("boundary = \"bottom\"\nfields = [\"P\"]\n").find("not boundary probes"), std::string::npos);
}

namespace {

/**
 * @brief c0_case for the h2o2 gas: O2 quadratic in x, H2 jumping at x = 0.8 (TENO's cells there are troubled), N2
 *        the balance.
 */
std::string mixture_case(const std::string & mesh, const int n, const std::string & writers, const std::string & run,
                         const std::string & reconstruction) {
    std::string s = c0_case(mesh, n, writers, run, reconstruction);
    const size_t init = s.find("[initialize]"), bcs = s.find("[[boundaries]]");
    s.replace(init, bcs - init,
              std::string("[initialize]\ntype = \"analytical\"\np = \"1.0e5\"\nT = \"300.0\"\nu = ") +
                  (N_DIM == 3 ? "[\"30.0\", \"-10.0 * x\", \"20.0\"]" : "[\"30.0\", \"-10.0 * x\"]") +
                  "\nY = { H2 = \"x < 0.8 ? 0.02 : 0.12\", O2 = \"0.1 + 0.08 * x^2\" }\nbalance = \"N2\"\n");
    const size_t physics = s.find("[physics]"), output = s.find("[output]");
    s.replace(physics, output - physics,
              "[physics]\ntype = \"euler\"\ngas = \"mixture\"\nmechanism = \"" + source_dir() + "/mechanisms/h2o2.yaml\"\n");
    return s;
}

const std::vector<std::string> H2O2_SPECIES = {"H2", "H", "O", "O2", "OH", "H2O", "HO2", "H2O2", "AR", "N2"};

/** @brief The largest |sum of Y_k - 1| over the points of a vtu file's point data. */
double worst_sum(const std::string & text) {
    std::vector<double> sum;
    for (const std::string & s : H2O2_SPECIES) {
        const std::vector<double> y = reals(text, "Y_" + s);
        sum.resize(y.size(), 0.0);
        for (size_t i = 0; i < y.size(); i++) sum[i] += y[i];
    }
    double worst = 0.0;
    for (const double v : sum) worst = std::max(worst, std::abs(v - 1.0));
    EXPECT_GT(sum.size(), 20u);
    return worst;
}

std::string point_data(const std::string & s) {
    const size_t a = s.find("<PointData>");
    return a == std::string::npos ? "" : s.substr(a, s.find("</PointData>") - a);
}

} // namespace

TEST(RegionSnapshotsTest, C0MassFractionsAreTheSpeciesReconstructionAtTheNodes) {
    // The C0 volumes' and the welded high-order view's mass fractions sum to one at every point, troubled cells
    // included, and TENO's reproduce a quadratic profile at the nodes away from the boundaries (the cell averages
    // miss it by 1e-4, the polynomials by 2e-7); a C0 probe at a node reads the volume's value there; plain snapshots and their high-order view keep the
    // mass fractions as cell data
    if (comm::size() > 1) GTEST_SKIP() << "serial";
    const std::string dir = fresh_dir("c0_species");
    const int n = 16;
    std::vector<std::array<double, 3>> x;
    for (const int i : {5, 8, 12, 13}) x.push_back({i / double(n), 8.0 / n, N_DIM == 3 ? 0.5 : 0.0});
    for (const std::string & reconstruction : {RECONSTRUCTION_MUSCL, RECONSTRUCTION_TENO}) {
        SCOPED_TRACE(reconstruction);
        const bool teno = reconstruction == RECONSTRUCTION_TENO;
        const std::string fields = "format = \"vtu\"\ninterval = 1\nfields = [\"RHO\", \"Y_*\"]\n";
        run_case(mixture_case("cartesian", n,
                              "[[write_data]]\nprefix = \"" + dir + "/c\"\ncontinuity = \"C0\"\n" + fields +
                                  "[[write_data]]\nprefix = \"" + dir + "/d\"\n" + fields +
                                  "[[probes]]\nname = \"p\"\nfile = \"" + dir + "/p.csv\"\ncontinuity = \"C0\"\n"
                                  "type = \"points\"\npoints = " + points_list(x) + "\ninterval = 1\nfields = [\"Y_*\"]\n",
                              "n_steps = 1\ndt = 1.0e-6\n", reconstruction));
        const std::string c = read_all(dir + "/c_000001.vtu");
        EXPECT_NE(point_data(c).find("Name=\"Y_H2\""), std::string::npos);
        EXPECT_LT(worst_sum(c), written(1.0e-12));
        const std::vector<double> points = reals(c, "Points");
        const std::vector<double> o2 = reals(c, "Y_O2"), h2 = reals(c, "Y_H2");
        if (teno) {
            // At the initial state: the profile moves with the flow
            const std::string c0 = read_all(dir + "/c_000000.vtu");
            const std::vector<double> o2_0 = reals(c0, "Y_O2");
            ASSERT_EQ(o2_0.size(), o2.size());
            double worst = 0.0;
            size_t at = 0;
            for (size_t i = 0; i < o2.size(); i++) {
                const double xi = points[3 * i];
                const bool inner = points[3 * i + 1] > 0.1 && points[3 * i + 1] < 0.9 &&
                                   (N_DIM == 2 || (points[3 * i + 2] > 0.1 && points[3 * i + 2] < 0.9));
                if (xi < 0.3 || xi > 0.55 || !inner) continue;
                const double e = std::abs(o2_0[i] - (0.1 + 0.08 * xi * xi));
                if (e > worst) at = i;
                worst = std::max(worst, e);
            }
            EXPECT_LT(worst, 1.0e-6) << point(points[3 * at], points[3 * at + 1], points[3 * at + 2]);
            const std::string welded = read_all(dir + "/c_high_order_000001.vtu");
            EXPECT_NE(point_data(welded).find("Name=\"Y_H2\""), std::string::npos);
            EXPECT_LT(worst_sum(welded), written(1.0e-12));
            const std::string plain = read_all(dir + "/d_high_order_000001.vtu");
            EXPECT_EQ(point_data(plain).find("Name=\"Y_H2\""), std::string::npos);
            EXPECT_NE(plain.find("Name=\"Y_H2\""), std::string::npos);
        }
        EXPECT_EQ(point_data(read_all(dir + "/d_000001.vtu")).find("Name=\"Y_H2\""), std::string::npos);
        const auto rows = probe_rows(dir + "/p.csv");
        ASSERT_GE(rows.size(), x.size());
        for (size_t i = 0; i < x.size(); i++) {
            const auto & row = rows[rows.size() - x.size() + i];
            size_t found = o2.size();
            for (size_t p = 0; p < o2.size(); p++) {
                bool same = true;
                for (size_t d = 0; d < N_DIM; d++) same = same && std::abs(points[3 * p + d] - x[i][d]) < written(1e-12);
                if (same) found = p;
            }
            ASSERT_LT(found, o2.size()) << i;
            EXPECT_NEAR(row.at("Y_O2"), o2[found], written(1e-13)) << i;
            EXPECT_NEAR(row.at("Y_H2"), h2[found], written(1e-13)) << i;
        }
    }
}

TEST(RegionSnapshotsTest, C0MassFractionsAreContinuousAcrossCells) {
    // Pairs of points on either side of faces, 1e-7 from them about H2's jump: plain point probes read the cell values,
    // which jump there, C0 ones do not
    if (comm::size() > 1) GTEST_SKIP() << "serial";
    const std::string dir = fresh_dir("c0_species_continuous");
    // 1e-7 from the faces, farther where rtype cannot tell the sides apart there
    const double gap = written(1.0e-7);
    std::vector<std::array<double, 3>> x;
    for (const double face : {4.0 / 6.0, 5.0 / 6.0}) {
        for (const double side : {-gap, gap}) x.push_back({face + side, 0.43, 0.61});
    }
    for (const std::string & reconstruction : {RECONSTRUCTION_MUSCL, RECONSTRUCTION_TENO}) {
        SCOPED_TRACE(reconstruction);
        const std::string fields = "type = \"points\"\npoints = " + points_list(x) + "\ninterval = 1\nfields = [\"Y_*\"]\n";
        run_case(mixture_case(N_DIM == 3 ? "cartesian_tet" : "cartesian_tri", 6,
                              "[[probes]]\nname = \"c\"\nfile = \"" + dir + "/c.csv\"\ncontinuity = \"C0\"\n" + fields +
                                  "[[probes]]\nname = \"d\"\nfile = \"" + dir + "/d.csv\"\nsampling = \"point\"\n" + fields,
                              "n_steps = 1\ndt = 1.0e-6\n", reconstruction));
        const auto c = probe_rows(dir + "/c.csv"), d = probe_rows(dir + "/d.csv");
        ASSERT_EQ(c.size(), d.size());
        ASSERT_GE(c.size(), x.size());
        double jump_c = 0.0, jump_d = 0.0;
        for (size_t r = c.size() - x.size(); r < c.size(); r += 2) {
            for (const char * v : {"Y_H2", "Y_O2", "Y_N2"}) {
                jump_c = std::max(jump_c, std::abs(c[r].at(v) - c[r + 1].at(v)));
                jump_d = std::max(jump_d, std::abs(d[r].at(v) - d[r + 1].at(v)));
            }
        }
        EXPECT_GT(jump_d, 1.0e-3);
        EXPECT_LT(jump_c, 10.0 * gap);
    }
}

TEST(RegionSnapshotsTest, C0MassFractionsAreTheSameOnTheStepGraph) {
    // Mass fractions at the points, projected inside the step graph (no fence, allocation or host copy in its
    // capture), are those of the host's steps, bit for bit
    if (comm::size() > 1) GTEST_SKIP() << "serial";
    if (Solver::are_cuda_graphs_off()) GTEST_SKIP() << "MALLARD_TEST_CUDA_GRAPHS=off";
    const std::string dir = fresh_dir("c0_species_step_graph");
    for (const std::string & reconstruction : {RECONSTRUCTION_MUSCL, RECONSTRUCTION_TENO}) {
        const bool teno = reconstruction == RECONSTRUCTION_TENO;
        std::map<std::string, std::string> files[2];
        for (const int queue : {0, 1}) {
            const std::string sub = dir + "/" + (teno ? "t" : "m") + std::to_string(queue);
            const std::string writers =
                "[[write_data]]\nprefix = \"" + sub + "/v\"\nformat = \"vtu\"\ninterval = 2\ncontinuity = \"C0\"\n"
                "fields = [\"Y_*\"]\n"
                "[[probes]]\nname = \"line\"\nfile = \"" + sub + "/line.csv\"\ncontinuity = \"C0\"\ntype = \"line\"\n"
                "start = " + point(0.05, 0.3, 0.4) + "\nend = " + point(0.95, 0.7, 0.6) + "\nn_points = 17\ninterval = 1\n"
                "fields = [\"Y_H2\", \"Y_O2\", \"RHO\"]\n";
            const StepGraphGuard guard;
            Solver solver;
            solver.set_uncaptured_step_graphs(queue > 0);
            solver.init(parse_toml(mixture_case(N_DIM == 3 ? "cartesian_mixed" : "cartesian_tri", 6, writers,
                                                "n_steps = 4\ndt = 1.0e-6\nstep_queue = " + std::to_string(queue == 0 ? 0 : 3) + "\n",
                                                reconstruction)));
            solver.run();
            if (queue > 0) {
                EXPECT_TRUE(solver.step_graph_unsupported().empty()) << solver.step_graph_unsupported();
                EXPECT_GT(guard.captures(), 0u);
                EXPECT_GT(solver.get_queued_steps(), 0u);
                for (const std::string & violation : guard.violations()) ADD_FAILURE() << "in a step graph's capture: " << violation;
            }
            std::vector<std::string> vtus = {"v_000002.vtu", "v_000004.vtu"};
            if (teno) vtus.push_back("v_high_order_000004.vtu");
            for (const std::string & f : vtus) {
                const std::string text = read_all(sub + "/" + f);
                files[queue][f] = appended_array(text, "Y_H2") + appended_array(text, "Y_O2") + appended_array(text, "Y_H2O");
            }
            std::string rows;
            std::ifstream in(sub + "/line.csv");
            for (std::string line; std::getline(in, line);) {
                if (!line.empty() && std::isdigit(static_cast<unsigned char>(line[0]))) rows += line + "\n";
            }
            files[queue]["line.csv"] = rows;
        }
        for (const auto & [f, bytes] : files[0]) {
            EXPECT_GT(bytes.size(), 100u) << f;
            EXPECT_TRUE(bytes == files[1][f]) << reconstruction << f << " differs between the host's steps and the step graph's";
        }
    }
}

TEST(RegionSnapshotsTest, C0MassFractionsDoNotDependOnTheRankCount) {
    const std::string dir = fresh_dir("c0_species_ranks");
    for (const std::string & reconstruction : {RECONSTRUCTION_MUSCL, RECONSTRUCTION_TENO}) {
        const auto input = [&](const std::string & sub) {
            const std::string probe =
                "[[probes]]\nname = \"line\"\nfile = \"" + dir + "/" + sub + ".csv\"\ncontinuity = \"C0\"\n"
                "type = \"line\"\nstart = " + point(0.05, 0.3, 0.4) + "\nend = " + point(0.95, 0.7, 0.6) +
                "\nn_points = 23\ninterval = 2\nfields = [\"Y_*\"]\n"
                "reductions_file = \"" + dir + "/" + sub + "_reductions.csv\"\nreductions = [\"mean\", \"max\"]\n";
            return mixture_case(N_DIM == 3 ? "cartesian_mixed" : "cartesian_tri", 6, probe, "n_steps = 4\ndt = 1.0e-6\n",
                                reconstruction);
        };
        {
            Solver distributed;
            distributed.set_uncaptured_step_graphs(true);
            distributed.init(parse_toml(input("d")));
            distributed.run();
            Solver serial;
            serial.set_distributed(false);
            serial.set_uncaptured_step_graphs(true);
            serial.init(parse_toml(input(serial_name("s"))));
            serial.run();
        }
        comm::barrier();
        if (!comm::is_root()) continue;
        for (const std::string f : {".csv", "_reductions.csv"}) {
            const std::string serial = without_run_metadata(read_all(dir + "/s" + f));
            EXPECT_GT(serial.size(), 500u) << f;
            EXPECT_EQ(without_run_metadata(read_all(dir + "/d" + f)), serial)
                << reconstruction << f << " on " << comm::size() << " ranks";
        }
    }
}
