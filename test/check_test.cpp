/**
 * @file check_test.cpp
 * @brief Pre-flight check (mallard check): unused keys, boundary coverage,
 *        mesh quality, time step, memory, cost and warnings.
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <numeric>
#include <numbers>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>

#include "hdf5_output.h"
#include "interfaces.h"
#include "json.h"
#include "mesh_block.h"
#include "data_paths.h"
#include "gmsh_fixtures.h"
#include "test_fixtures.h"
#include "case_image.h"
#include "check.h"
#include "tfles.h"
#include "comm.h"
#include "cost_model.h"
#include "cost_model_data.h"
#include "common_io.h"
#include "memory_tracker.h"
#include "mesh_block.h"
#include "mesh_quality.h"
#include "output_reader.h"
#include "partition.h"
#include "region_input.h"
#include "report.h"
#include "scratch.h"
#include "solver.h"
#include "view_entries.h"

namespace {

const char * const U_ZERO = N_DIM == 3 ? "[\"0.0\", \"0.0\", \"0.0\"]" : "[\"0.0\", \"0.0\"]";

/** @brief A periodic-free box of Nx x 8 cells and size 2 x 1 with wall boundaries; u_x as an expression of x;
 *         first order unless `extra` sets the reconstruction. */
std::string box(const std::string & u_x = "1.0", const std::string & run = "t_stop = 0.5\ncfl = 0.8\n",
                const std::string & extra = "", const std::vector<std::string> & zones = {}) {
    std::ostringstream s;
    s << "[run]\n" << run
      << "[mesh]\ntype = \"cartesian\"\nNx = 16\nNy = 8\nLx = 2.0\nLy = 1.0\n"
      << (N_DIM == 3 ? "Nz = 2\nLz = 0.25\n" : "")
      << "[initialize]\ntype = \"analytical\"\nrho = \"1.0\"\np = \"1.0\"\nu = [\"" << u_x << "\", \"0.0\""
      << (N_DIM == 3 ? ", \"0.0\"" : "") << "]\n"
      << "[numerics]\nriemann_solver = \"HLLC\"\ntime_integrator = \"SSPRK3\"\n"
      << "[physics]\ntype = \"euler\"\ngamma = 1.4\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\n";
    std::vector<std::string> names = zones;
    if (names.empty()) {
        names = {"left", "right", "bottom", "top"};
        if (N_DIM == 3) names.insert(names.end(), {"back", "front"});
    }
    for (const auto & name : names) s << "[[boundaries]]\nname = \"" << name << "\"\ntype = \"symmetry\"\n";
    s << extra;
    if (extra.find("[numerics.face_reconstruction]") == std::string::npos) {
        s << "[numerics.face_reconstruction]\ntype = \"FO\"\n";
    }
    return s.str();
}

CheckReport check(const std::string & input, const CheckOptions & options = {}) {
    Solver solver;
    return solver.check(parse_input_string(input), options);
}

/** @brief The first error's message, or empty. */
std::string first_error(const CheckReport & r) {
    const std::vector<std::string> errors = r.errors();
    return errors.empty() ? "" : errors.front();
}

bool mentions(const std::vector<std::string> & messages, const std::string & text) {
    for (const auto & m : messages) {
        if (m.find(text) != std::string::npos) return true;
    }
    return false;
}

} // namespace

TEST(CheckKeys, MisspelledKeysAreReportedWithLineAndSuggestion) {
    std::string input = box();
    input.replace(input.find("Ny = 8"), 6, "Nyy = 8");
    input.replace(input.find("[numerics]\nriemann_solver"), 25, "[numerics]\nriemann_solvr");
    input += "[foo]\nbar = 1\n";
    const CheckReport r = check(input);
    ASSERT_EQ(r.unused.size(), 3u);
    EXPECT_EQ(r.unused[0].key, "mesh.Nyy");
    EXPECT_EQ(r.unused[0].suggestion, "mesh.Ny");
    EXPECT_EQ(r.unused[0].line, 7u);
    EXPECT_EQ(r.unused[0].docs, "docs/input.md#mesh");
    EXPECT_EQ(r.unused[1].key, "numerics.riemann_solvr");
    EXPECT_EQ(r.unused[1].suggestion, "numerics.riemann_solver");
    EXPECT_EQ(r.unused[2].key, "foo");  // a table nobody read, not its keys
    EXPECT_EQ(r.unused[2].suggestion, "");
    EXPECT_FALSE(r.ok());
}

TEST(CheckKeys, UnclosedNestedArrayBeforeAKeyIsASyntaxError) {
    // Once an endless loop in toml11's error recovery (test/fuzz/corpus/input/unclosed_nested_array)
    EXPECT_THROW(parse_input_string("s=[\"\",[\"\",\"\"[\n[="), InputError);
}

TEST(CheckKeys, MalformedNestingIsASyntaxErrorNotACrash) {
    // Once a stack overflow and endless loops in toml11's error recovery (test/fuzz/corpus/input/
    // deep_unclosed_array, comment_in_unclosed_array, key_on_the_line_of_a_nested_array)
    EXPECT_THROW(parse_input_string("s=[\"\",[\"\"" + std::string(1000000, '[')), InputError);
    EXPECT_THROW(parse_input_string("s=[\"\",[\"\"[#\n"), InputError);
    EXPECT_THROW(parse_input_string("s=[\n\"\",[\"\"[="), InputError);
}

TEST(CheckKeys, NestingDeeperThan64IsAnInputError) {
    const auto nested = [](size_t depth) { return std::string(depth, '[') + std::string(depth, ']'); };
    const auto error = [](const std::string & text) {
        try {
            parse_input_string(text);
        } catch (const InputError & e) {
            return std::string(e.what());
        }
        return std::string("no error");
    };
    const std::string too_deep = "tables, arrays and inline tables are nested more than 64 deep";
    EXPECT_NO_THROW(parse_input_string("a = " + nested(64)));
    EXPECT_TRUE(mentions({error("x = 1\na = " + nested(65))}, "line 2: a: " + too_deep));
    EXPECT_TRUE(mentions({error("[t]\na = " + nested(64))}, "line 2: t.a: " + too_deep));
    std::string dotted = "a";
    for (int i = 0; i < 64; i++) dotted += ".a";
    EXPECT_TRUE(mentions({error(dotted + " = 1")}, too_deep));
}

TEST(CheckKeys, RemovedKeysNameWhatReplacedThem) {
    std::string input = box();
    input.replace(input.find("rho_ref = 1.0\n"), 14, "rho_ref = 1.0\np_min = 0.0\n");
    const CheckReport r = check(input);
    EXPECT_FALSE(r.ok());
    EXPECT_TRUE(mentions(r.errors(), "physics.p_min was removed in 0.2.0")) << first_error(r);
    EXPECT_TRUE(mentions(r.errors(), "mallard input upgrade"));
}

TEST(CheckKeys, KeyInTheWrongTableSuggestsWhereItIsRead) {
    std::string input = box();
    input.replace(input.find("Lx = 2.0\n"), 9, "Lx = 2.0\ncfl = 0.5\n");
    const CheckReport r = check(input);
    ASSERT_EQ(r.unused.size(), 1u);
    EXPECT_EQ(r.unused[0].key, "mesh.cfl");
    EXPECT_EQ(r.unused[0].suggestion, "run.cfl");
}

TEST(CheckKeys, ShortKeysGetNoFarFetchedSuggestion) {
    std::string input = box();
    input.replace(input.find("p = \"1.0\""), 9, "q = \"1.0\"\np = \"1.0\"");
    const CheckReport r = check(input);
    ASSERT_EQ(r.unused.size(), 1u);
    EXPECT_EQ(r.unused[0].key, "initialize.q");
    EXPECT_EQ(r.unused[0].suggestion, "");
}

TEST(CheckKeys, AValidInputUsesEveryKeyIncludingArraysOfTables) {
    const std::string dir = (scratch_dir() / "mallard_check_valid").string();
    const CheckReport r = check(box("1.0", "t_stop = 0.5\ncfl = 0.8\n",
                                    "[[write_data]]\nprefix = \"" + dir + "/flow\"\nformat = \"vtu\"\ninterval = 5\n"
                                    "fields = [\"RHO\", \"P\"]\n[[forces]]\nzone = \"bottom\"\nfile = \"" + dir +
                                        "/forces.csv\"\n"));
    EXPECT_TRUE(r.unused.empty()) << (r.unused.empty() ? "" : describe(r.unused[0]));
    EXPECT_TRUE(r.ok());
}

TEST(CheckKeys, KeysReadOnlyIfPresentAreOptionalInTheCatalog) {
    const Input input = parse_input_string("[t]\nn = 1\nx = 2.0\nchecked = 3\n");
    const Input & t = input.at("t");
    if (contains_optional(t, "n")) find_value<int>(t, "n");
    if (contains_optional(t, "x")) find_real(input, "t", "x", dim::length);
    if (!t.contains("checked")) throw missing_key(t, "t.checked");
    find_value<int>(t, "checked");
    const ResolvedInput resolved = resolve_input(input);
    for (const auto & [path, required] :
         {std::pair{"t.n", false}, std::pair{"t.x", false}, std::pair{"t.checked", true}}) {
        const KeyRecord * record = resolved.find(path);
        ASSERT_NE(record, nullptr) << path;
        EXPECT_EQ(record->use.required, required) << path;
    }
}

TEST(CheckKeys, KeysWithNoDefaultSayWhatLeavingThemOutMeans) {
    Solver solver;
    solver.init(parse_input_string(box()));
    const json::Value catalog = json::parse(key_catalog(resolve_input(solver.resolved_input())));
    for (const auto & [key, unset] : {std::pair{"run.n_steps", "no step limit"},
                                      std::pair{"run.t_wall_stop", "no wall-clock limit"},
                                      std::pair{"run.control_file_interval", "control files are not polled"}}) {
        ASSERT_TRUE(catalog.has(key)) << key;
        EXPECT_FALSE(catalog[key].has("default")) << key;
        EXPECT_FALSE(catalog[key].has("required")) << key;
        EXPECT_EQ(catalog[key]["unset"].string, unset) << key;
    }
    EXPECT_EQ(catalog["run.t_stop"]["set"].boolean, true);
    EXPECT_FALSE(catalog["run.t_stop"].has("default"));
}

namespace {

/** @brief The key catalog of the input phase of box() with every boundary of this type, with these keys. */
json::Value boundary_catalog(const std::string & type_and_keys) {
    std::string input = box();
    const std::string symmetry = "type = \"symmetry\"";
    for (size_t at = input.find(symmetry); at != std::string::npos; at = input.find(symmetry, at + 1)) {
        input.replace(at, symmetry.size(), type_and_keys);
    }
    Solver solver;
    solver.read_keys(parse_input_string(input));
    return json::parse(key_catalog(resolve_input(solver.resolved_input())));
}

} // namespace

TEST(CheckKeys, ABoundaryListsTheKeysOfItsTypeAndDimensionOnly) {
    const json::Value farfield = boundary_catalog(std::string("type = \"farfield\"\np = 1.0\nT = 1.0\nu = ") +
                                                  (N_DIM == 3 ? "[1.0, 0.0, 0.0]" : "[1.0, 0.0]"));
    for (const char * key : {"boundaries.direction", "boundaries.wall_model", "boundaries.q", "boundaries.mdot"}) {
        EXPECT_FALSE(farfield.has(key)) << key;
    }
    for (const char * key : {"boundaries.u", "boundaries.p", "boundaries.T", "boundaries.walls", "boundaries.origin"}) {
        EXPECT_TRUE(farfield.has(key)) << key;
    }
    EXPECT_EQ(farfield.has("boundaries.corners"), N_DIM == 3);
    EXPECT_EQ(farfield.has("boundaries.toward"), N_DIM == 3);

    const json::Value wall = boundary_catalog("type = \"wall_isothermal\"\nT = 1.0");
    for (const char * key : {"boundaries.direction", "boundaries.wall_model", "boundaries.u", "boundaries.T"}) {
        EXPECT_TRUE(wall.has(key)) << key;
    }
    EXPECT_FALSE(wall.has("boundaries.p"));
    EXPECT_EQ(wall.has("boundaries.corners"), N_DIM == 3);
    EXPECT_EQ(wall["boundaries.wall_model"]["when"].string,
              "type = \"wall_adiabatic\", \"wall_isothermal\" or \"wall_heat_flux\"");
    EXPECT_NE(wall["boundaries.walls"]["when"].string.find("reads n"), std::string::npos);
}

TEST(CheckKeys, TheCatalogGivesEachTablesForm) {
    const Input input = parse_input_string("[[b]]\nx = 1\n[[b]]\nx = 2\n[t]\nn = 1\n[X]\nH2 = 1.0\nO2 = 2.0\n"
                                           "[f]\na = 1\n[regions.box]\ntype = \"box\"\n");
    for (const Input & item : input.at("b").as_array()) find_value<int>(item, "x");
    const Input & t = input.at("t");
    find_value<int>(t, "n");
    t.contains("m");
    // Iterated and read by the names it holds: named; iterated but read by fixed keys, one absent: a table
    for (const auto & [species, value] : input.at("X").as_table()) find_real(input, "X", species, dim::none);
    const Input & f = input.at("f");
    for (const auto & entry : f.as_table()) static_cast<void>(entry);
    find_value<int>(f, "a");
    f.contains("b");
    find_value<std::string>(input.at("regions").at("box"), "type");
    const json::Value catalog = json::parse(key_catalog(resolve_input(input)));
    for (const auto & [key, form] : {std::pair{"b", "array"}, std::pair{"t", "table"}, std::pair{"X", "named"},
                                     std::pair{"f", "table"}, std::pair{"regions", "named"},
                                     std::pair{"regions.<name>", "table"}}) {
        ASSERT_TRUE(catalog.has(key)) << key;
        EXPECT_EQ(catalog[key]["form"].string, form) << key;
    }
    EXPECT_FALSE(catalog["b.x"].has("form"));
}

TEST(CheckKeys, WriteDataOfABoundaryOrProbeTypeRecordsNoProbeGeometryKeys) {
    const std::string start = N_DIM == 3 ? "[0.1, 0.5, 0.1]" : "[0.1, 0.5]";
    const std::string end = N_DIM == 3 ? "[1.9, 0.5, 0.1]" : "[1.9, 0.5]";
    const std::string entries =
        "[[write_data]]\nprefix = \"wall/w\"\nformat = \"vtu\"\nfields = [\"P\"]\ninterval = 5\nregion = \"bottom\"\n"
        "[[write_data]]\nprefix = \"line/l\"\nformat = \"vtu\"\nfields = [\"P\"]\ninterval = 5\n"
        "region = {type = \"line\", start = " + start + ", end = " + end + ", n_points = 5}\n";
    Solver solver;
    solver.init(parse_input_string(box("1.0", "t_stop = 0.5\ncfl = 0.8\n", entries)));
    const json::Value catalog = json::parse(key_catalog(resolve_input(solver.resolved_input())));
    ASSERT_TRUE(catalog.has("write_data.region"));
    for (const char * k : {"type", "point", "start", "end", "boundary", "boundary_type", "reference"}) {
        EXPECT_FALSE(catalog.has(std::string("write_data.") + k)) << k;
    }
}

TEST(CheckKeys, WriteDataListsTheCompressionAndSeriesKeysOnlyWhereTheyApply) {
    const auto catalog_of = [](const std::string & keys) {
        const Input input = parse_input_string("[[write_data]]\nprefix = \"out/flow\"\ninterval = 5\n"
                                               "fields = [\"P\"]\n" + keys);
        DataWriter::read(input.at("write_data").as_array()[0]);
        return json::parse(key_catalog(resolve_input(input)));
    };
    const json::Value plain = catalog_of("format = \"vtu\"\n");
    for (const char * key : {"write_data.series", "write_data.chunk_cells", "write_data.relative_error"}) {
        EXPECT_FALSE(plain.has(key)) << key;
    }
    const json::Value lossy = catalog_of("format = \"vtu\"\ncompression = \"zlib\"\n");
    EXPECT_EQ(lossy["write_data.relative_error"]["when"].string, "compression = \"zlib\", and format is not \"restart\"");
    EXPECT_FALSE(lossy.has("write_data.chunk_cells"));
    const json::Value restart = catalog_of("format = \"restart\"\ncompression = \"zlib\"\n");
    EXPECT_EQ(restart["write_data.chunk_cells"]["when"].string, "format = \"restart\" and compression = \"zlib\"");
    EXPECT_FALSE(restart.has("write_data.relative_error"));
    EXPECT_FALSE(restart.has("write_data.series"));
    EXPECT_TRUE(catalog_of("").has("write_data.series"));
    EXPECT_NE(first_error(check(box("1.0", "t_stop = 0.5\ncfl = 0.8\n",
                                    "[[write_data]]\nprefix = \"out/flow\"\ninterval = 5\nformat = \"restart\"\n"
                                    "relative_error = 1e-3\n")))
                  .find("restart files are lossless"),
              std::string::npos);
}

TEST(CheckKeys, TheCatalogSaysWhatKeysNameAndWhichEntriesReadThem) {
    const std::string two = N_DIM == 3 ? ", 0.1" : "";
    const std::string ball = N_DIM == 2 ? "{type = \"disk\", center = [0.5, 0.5], radius = 0.3}"
                                        : "{type = \"sphere\", center = [0.5, 0.5, 0.125], radius = 0.1}";
    const std::string extra =
        "[regions]\nball = " + ball + "\n"
        "[[probes]]\nname = \"wake\"\ntype = \"line\"\nfields = [\"P\"]\nstart = [1.5, 0.1" + two + "]\n"
        "end = [1.5, 0.9" + two + "]\nn_points = 5\n"
        "[[probes]]\nname = \"tap\"\ntype = \"point\"\nfields = [\"P\"]\npoint = [0.25, 0.75" + two + "]\n"
        "[[probes]]\nname = \"in\"\nfields = [\"P\"]\nregion = \"ball\"\n"
        "[[write_data]]\nprefix = \"out/flow\"\nformat = \"vtu\"\nfields = [\"P\"]\ninterval = 5\n";
    Solver solver;
    solver.init(parse_input_string(box("1.0", "t_stop = 0.5\ncfl = 0.8\n", extra)));
    const json::Value catalog = json::parse(key_catalog(resolve_input(solver.resolved_input())));
    for (const auto & [key, names] : {std::pair{"probes.fields", "fields"}, std::pair{"write_data.fields", "fields"},
                                      std::pair{"probes.region", "regions"}, std::pair{"boundaries.name", "zones"}}) {
        ASSERT_TRUE(catalog.has(key)) << key;
        EXPECT_EQ(catalog[key]["references"].string, names) << key;
    }
    const auto types = [&](const std::string & key) {
        std::vector<std::string> out;
        for (const json::Value & t : catalog[key]["for_types"].array) out.push_back(t.string);
        return out;
    };
    EXPECT_EQ(types("probes.fields"), (std::vector<std::string>{"", "line", "point"}));
    EXPECT_EQ(types("probes.n_points"), std::vector<std::string>{"line"});
    EXPECT_EQ(types("probes.copies"), std::vector<std::string>{""});
    ASSERT_EQ(catalog["probes.copies"]["with"].array.size(), 1u);
    EXPECT_EQ(catalog["probes.copies"]["with"].array[0]["key"].string, "region");
    EXPECT_FALSE(catalog["write_data.fields"].has("for_types"));
}

TEST(CheckKeys, TheCatalogRecordsTheKeysOfEachRegionAndProbeTypeAndWhatTheyHold) {
    const std::string z = N_DIM == 3 ? ", 0.125" : "";
    const std::string normal = N_DIM == 3 ? ", normal = [0.0, 0.0, 1.0]" : "";
    const std::string extra =
        "[regions]\nring = {type = \"annulus\", center = [0.5, 0.5" + z + "], radius = 0.3, inner_radius = 0.1" +
        normal + "}\n"
        "tube = {type = \"cylinder\", center = [0.5, 0.5" + z + "], radius = 0.2" +
        (N_DIM == 3 ? ", axis = [0.0, 0.0, 1.0]" : "") + "}\n"
        "[[probes]]\nname = \"in_ring\"\nfields = [\"P\"]\nregion = \"ring\"\n"
        "[[probes]]\nname = \"in_tube\"\nfields = [\"P\"]\nregion = \"tube\"\n"
        "[[probes]]\nname = \"zigzag\"\ntype = \"polyline\"\nfields = [\"P\"]\nn_points = 3\n"
        "vertices = [[0.2, 0.2" + z + "], [0.5, 0.8" + z + "], [0.8, 0.2" + z + "]]\n"
        "[[probes]]\nname = \"cut\"\ntype = \"cut_plane\"\nfields = [\"P\"]\npoint = [0.5, 0.5" + z + "]\n"
        "normal = [1.0, 0.0" + (N_DIM == 3 ? ", 0.0" : "") + "]\n";
    Solver solver;
    solver.init(parse_input_string(box("1.0", "t_stop = 0.5\ncfl = 0.8\n", extra)));
    const json::Value catalog = json::parse(key_catalog(resolve_input(solver.resolved_input())));
    const auto strings = [&](const std::string & key, const std::string & field) {
        std::vector<std::string> out;
        for (const json::Value & v : catalog[key][field].array) out.push_back(v.string);
        return out;
    };
    // Each type's keys are typed and required for it; an optional one (a cylinder's length, left out) is neither
    EXPECT_EQ(strings("regions.<name>.radius", "required_for"), (std::vector<std::string>{"annulus", "cylinder"}));
    EXPECT_EQ(catalog["regions.<name>.radius"]["type"].string, "number");
    EXPECT_EQ(catalog["regions.<name>.radius"]["dimension"].string, "length (m)");
    EXPECT_EQ(strings("regions.<name>.inner_radius", "required_for"), std::vector<std::string>{"annulus"});
    EXPECT_EQ(strings("regions.<name>.inner_radius", "for_types"), std::vector<std::string>{"annulus"});
    EXPECT_FALSE(catalog.has("regions.<name>.length") && catalog["regions.<name>.length"].has("required_for"));
    EXPECT_FALSE(catalog.has("regions.<name>.translate") && catalog["regions.<name>.translate"].has("required"));
    EXPECT_EQ(strings("probes.vertices", "required_for"), std::vector<std::string>{"polyline"});
    EXPECT_EQ(strings("probes.n_points", "required_for"), std::vector<std::string>{"polyline"});
    // What an array holds, per type
    EXPECT_EQ(catalog["regions.<name>.center"]["shapes"]["annulus"].string, "point");
    EXPECT_EQ(catalog["probes.vertices"]["shapes"]["polyline"].string, "points");
    EXPECT_EQ(catalog["probes.point"]["shapes"]["cut_plane"].string, "point");
    EXPECT_EQ(catalog["probes.normal"]["shapes"]["cut_plane"].string, "direction");
    if (N_DIM == 3) EXPECT_EQ(catalog["regions.<name>.normal"]["shapes"]["annulus"].string, "direction");
    // The types each build accepts: cut_plane always, surface probes and box regions in 3D only
    const std::vector<std::string> probes = strings("probes.type", "values");
    EXPECT_NE(std::find(probes.begin(), probes.end(), "cut_plane"), probes.end());
    EXPECT_EQ(std::find(probes.begin(), probes.end(), "surface") != probes.end(), N_DIM == 3);
    const std::vector<std::string> regions = strings("regions.<name>.type", "values");
    EXPECT_EQ(std::find(regions.begin(), regions.end(), "box") != regions.end(), N_DIM == 3);
}

TEST(CheckKeys, TheCaseCatalogListsTheKeysPastAMissingOneAsRequired) {
    const std::string input = box("1.0", "t_stop = 0.5\ncfl = 0.8\n", "[[triggers]]\nname = \"hot\"\n");
    Solver solver;
    const CheckReport report = solver.read_keys(parse_input_string(input));
    ASSERT_FALSE(report.setup_done);
    ASSERT_TRUE(report.only_missing());
    const json::Value first = json::parse(key_catalog(resolve_input(solver.resolved_input())));
    EXPECT_FALSE(first.has("triggers.do"));
    const json::Value catalog = json::parse(key_catalog(solver.keys_past_missing(parse_input_string(input), report, "")));
    for (const char * key : {"triggers.when", "triggers.do"}) {
        ASSERT_TRUE(catalog.has(key)) << key;
        EXPECT_TRUE(catalog[key]["required"].boolean) << key;
        EXPECT_FALSE(catalog[key]["set"].boolean) << key;
    }
    EXPECT_EQ(catalog["triggers.repeat"]["default"].string, "false");

    // A missing type has no stand-in that would choose the keys of some type
    std::string untyped = box();
    const std::string left = "name = \"left\"\ntype = \"symmetry\"\n";
    untyped.replace(untyped.find(left), left.size(), "name = \"left\"\n");
    Solver again;
    const CheckReport missing_type = again.read_keys(parse_input_string(untyped));
    const json::Value boundaries = json::parse(key_catalog(again.keys_past_missing(parse_input_string(untyped), missing_type, "")));
    EXPECT_TRUE(boundaries["boundaries.type"]["required"].boolean);
    EXPECT_FALSE(boundaries.has("boundaries.p"));
}

TEST(CheckKeys, LesKeysListOnlyWhatThisCaseAccepts) {
    std::string input = box("1.0", "t_stop = 0.5\ncfl = 0.8\n", "[les]\nmodel = \"vreman\"\n");
    input.replace(input.find("type = \"euler\""), 14, "type = \"navier_stokes\"\nmu = 1e-3");
    Solver solver;
    solver.init(parse_input_string(input));
    const json::Value catalog = json::parse(key_catalog(resolve_input(solver.resolved_input())));
    const auto values = [&](const std::string & key) {
        std::vector<std::string> names;
        for (const auto & v : catalog[key]["values"].array) names.push_back(v.string);
        return names;
    };
    EXPECT_FALSE(catalog.has("les.combustion"));
    EXPECT_FALSE(catalog.has("les.combustion.model"));
    std::vector<std::string> models = {"smagorinsky", "vreman", "wale"};
    if (N_DIM == 3) models.insert(models.begin(), "sigma");
    EXPECT_EQ(values("les.model"), models);
    const std::vector<std::string> widths =
        N_DIM == 3 ? std::vector<std::string>{"scotti", "volume"} : std::vector<std::string>{"volume"};
    EXPECT_EQ(values("les.filter_width"), widths);
    EXPECT_EQ(values("les.gradients"), (std::vector<std::string>{"least_squares", "reconstruction"}));
    // A single gas transports no species; the constant's default is the model's
    EXPECT_FALSE(catalog.has("les.Sc_t"));
    EXPECT_EQ(catalog["les.C"]["default"].string, "0.07");
    EXPECT_EQ(catalog["les.C"]["default_by"]["key"].string, "les.model");
    EXPECT_EQ(catalog["les.C"]["default_by"]["defaults"].keys(), models);
    EXPECT_EQ(catalog["les.C"]["default_by"]["defaults"]["wale"].string, "0.5");
}

TEST(CheckKeys, ClosedSetStringKeysListTheirValues) {
    const Input input = parse_input_string("[les.combustion]\nmodel = \"tfles\"\ndelta_L = 5e-4\ns_L = 0.4\n"
                                           "T_unburnt = 300.0\nT_burnt = 2000.0\nefficiency = \"none\"\n");
    ThickenedFlame::from_input(input.at("les").at("combustion"), false);
    const json::Value catalog = json::parse(key_catalog(resolve_input(input)));
    std::vector<std::string> names;
    for (const auto & v : catalog["les.combustion.efficiency"]["values"].array) names.push_back(v.string);
    EXPECT_EQ(names, (std::vector<std::string>{"dynamic", "charlette", "none"}));
    EXPECT_THROW(ThickenedFlame::from_input(parse_input_string("[les.combustion]\nmodel = \"tfles\"\ndelta_L = 5e-4\n"
                                                               "s_L = 0.4\nT_unburnt = 300.0\nT_burnt = 2000.0\n"
                                                               "efficiency = \"dynamik\"\n")
                                                .at("les")
                                                .at("combustion"),
                                            false),
                 InputError);
}

TEST(CheckKeys, NormalSetupRejectsUnusedKeys) {
    std::string input = box();
    input.replace(input.find("Ny = 8"), 6, "Nyy = 8");
    Solver solver;
    try {
        solver.init(parse_input_string(input));
        FAIL() << "no error";
    } catch (const InputError & e) {
        EXPECT_NE(std::string(e.what()).find("line 7: mesh.Nyy (did you mean mesh.Ny?)"), std::string::npos)
            << e.what();
    }
}

TEST(CheckKeys, SetupErrorsNameLikelyMisspellings) {
    std::string input = box();
    input.replace(input.find("cfl = 0.8"), 9, "clf = 0.8");
    Solver solver;
    try {
        solver.init(parse_input_string(input));
        FAIL() << "no error";
    } catch (const InputError & e) {
        const std::string text = e.what();
        EXPECT_NE(text.find("specify exactly one of dt and cfl"), std::string::npos) << text;
        EXPECT_NE(text.find("line 3: run.clf (did you mean run.cfl?)"), std::string::npos) << text;
    }
}

TEST(CheckBoundaries, ZonesWithoutAConditionAreNamed) {
    std::vector<std::string> zones = {"left", "right", "bottom"};
    if (N_DIM == 3) zones.insert(zones.end(), {"back", "front"});
    const CheckReport r = check(box("1.0", "t_stop = 0.5\ncfl = 0.8\n", "", zones));
    EXPECT_FALSE(r.setup_done);
    const uint32_t n_top = N_DIM == 3 ? 16 * 2 : 16;
    EXPECT_TRUE(mentions(r.errors(), "no condition for zone top (" + std::to_string(n_top) + " faces)"))
        << (first_error(r));
    EXPECT_FALSE(r.ok());
    ASSERT_EQ(r.unassigned.size(), 1u);
    EXPECT_EQ(r.unassigned[0].zone, "top");
    EXPECT_EQ(r.unassigned[0].faces, n_top);
}

TEST(CheckBoundaries, ASetupStoppedByAZoneWithoutAConditionStillDrawsTheMesh) {
    const std::filesystem::path dir = scratch_dir() / "mallard_check_unassigned_view";
    if (comm::is_root()) std::filesystem::remove_all(dir);
    comm::barrier();
    CheckOptions options;
    options.view_dir = dir.string();
    const CheckReport r = check(box("1.0", "t_stop = 0.5\ncfl = 0.8\n", "", {"left", "right", "bottom"}), options);
    EXPECT_FALSE(r.setup_done);
    EXPECT_FALSE(r.view_file.empty());
    comm::barrier();
    if (!comm::is_root()) return;
#ifndef Mallard_HAS_HDF5
    std::ifstream vtm(r.view_file);
    const std::string text((std::istreambuf_iterator<char>(vtm)), std::istreambuf_iterator<char>());
    EXPECT_NE(text.find("name=\"top\""), std::string::npos);
#endif
}

TEST(CheckBoundaries, PeriodicPairsGiveTheirMapFacesAreaAndHowWellTheyMatch) {
    const std::string input =
        box("1.0", "t_stop = 0.5\ncfl = 0.8\n", "[[periodic]]\nzones = [\"left\", \"right\"]\n",
            N_DIM == 3 ? std::vector<std::string>{"bottom", "top", "back", "front"}
                       : std::vector<std::string>{"bottom", "top"});
    const CheckReport r = check(input);
    ASSERT_TRUE(r.ok()) << (first_error(r));
    ASSERT_EQ(r.periodic.size(), 1u);
    const CheckPeriodic & p = r.periodic[0];
    EXPECT_EQ(p.zone_a, "left");
    EXPECT_EQ(p.zone_b, "right");
    EXPECT_FALSE(p.rotation);
    EXPECT_NEAR(p.translation[0], 2.0, 1e-12);
    EXPECT_EQ(p.faces, N_DIM == 3 ? 16u : 8u);
    EXPECT_NEAR(p.area, N_DIM == 3 ? 0.25 : 1.0, 1e-12);
    EXPECT_LT(p.node_offset_relative, roundoff(1e-10));
}

TEST(CheckBoundaries, ZonesWithoutAConditionAndPeriodicPairsAreGivenWheneverTheMeshWasRead) {
    std::vector<std::string> zones = {"bottom"};
    if (N_DIM == 3) zones.insert(zones.end(), {"back", "front"});
    const std::string input = box("1.0", "t_stop = 0.5\ncfl = 0.8\n", "[[periodic]]\nzones = [\"left\", \"right\"]\n", zones);
    std::string misnamed = input;
    misnamed.replace(misnamed.find("\"bottom\""), 8, "\"bottm\"");
    // Stopped by the zone itself, and by an entry that names no zone, before the zones were assigned
    for (const std::string & text : {input, misnamed}) {
        const CheckReport r = check(text);
        EXPECT_FALSE(r.setup_done);
        ASSERT_EQ(r.unassigned.size(), text == input ? 1u : 2u) << first_error(r);
        EXPECT_EQ(r.unassigned.back().zone, "top");
        EXPECT_EQ(r.unassigned.back().faces, N_DIM == 3 ? 32u : 16u);
        ASSERT_EQ(r.periodic.size(), 1u) << first_error(r);
        EXPECT_EQ(r.periodic[0].zone_a, "left");
        EXPECT_EQ(r.periodic[0].faces, N_DIM == 3 ? 16u : 8u);
    }
}

TEST(CheckTimeStep, MatchesTheUniformGridFormulaAndFindsTheFastestRegion) {
    // dt = cfl h / (|u| + |v| + 2a) on a uniform 2D grid (docs/input.md); the
    // flow is 3 times faster for x > 1.5, so that is where dt is set
    const double a = std::sqrt(1.4), h = 2.0 / 16;
    const CheckReport r = check(box("1.0 + 2.0 * (x > 1.5)"));
    ASSERT_TRUE(r.ok()) << (first_error(r));
    if (N_DIM == 2) {
        EXPECT_NEAR(r.dt, 0.8 * h / (3.0 + 2.0 * a), roundoff(1e-12));
    }
    EXPECT_EQ(r.dt_limit, "CFL");
    EXPECT_NEAR(r.cfl, 0.8, roundoff(1e-12));
    EXPECT_GT(r.limiting_x[0], 1.5);
    EXPECT_GT(r.region_lo[0], 1.5);
    EXPECT_GT(r.n_region_cells, 0u);
}

TEST(CheckTimeStep, FixedTimeStepReportsItsCflAndWarnsAboveTheIntegratorsLimit) {
    const CheckReport ok = check(box("1.0", "t_stop = 0.5\ndt = 1e-3\n"));
    EXPECT_NEAR(ok.dt, 1e-3, roundoff(1e-18));
    EXPECT_NEAR(ok.cfl, 1e-3 / ok.dt_cfl1, roundoff(1e-12));
    EXPECT_FALSE(mentions(ok.warnings(), "stability limit"));
    const CheckReport fast = check(box("1.0", "t_stop = 0.5\ncfl = 1.5\n"));
    EXPECT_TRUE(mentions(fast.warnings(), "stability limit of SSPRK3"));
    EXPECT_TRUE(fast.ok());  // a warning, not an error
}

TEST(CheckTimeStep, EveryIntegratorHasItsLimitAndWarnsAboveIt) {
    for (const auto & [name, type] : TIME_INTEGRATOR_TYPES) {
        std::string input = box("1.0", "t_stop = 0.5\ncfl = 5.0\n");
        input.replace(input.find("\"SSPRK3\""), 8, "\"" + name + "\"");
        const CheckReport r = check(input);
        EXPECT_EQ(r.integrator, name);
        EXPECT_EQ(r.cfl_limit, cfl_limit(type)) << name;
        EXPECT_TRUE(mentions(r.warnings(), "stability limit of " + name)) << name;
    }
}

TEST(CheckCost, GivenThroughputCostsTheLargestPartOnEachRankCountBelowLinearScaling) {
    CheckOptions options;
    options.throughput = 1e6;
    options.ranks = comm::size() == 1 ? 2 : comm::size();  // estimates for other counts need a serial check
    const CheckReport r = check(box(), options);
    ASSERT_TRUE(r.ok());
    ASSERT_NE(r.scaling, nullptr) << "every CPU and the A100 have a step-time model";
    const double n_cells = N_DIM == 3 ? 16 * 8 * 2 : 16 * 8;
    EXPECT_EQ(r.n_cells, uint64_t(n_cells));
    EXPECT_EQ(r.throughput_source, "option");
    // Overheads, neighbors and the halo make the run slower than ranks at the single rank's throughput
    EXPECT_GT(r.wall_per_time, 1.01 * n_cells / (options.ranks * 1e6 * r.dt));
    EXPECT_LT(r.efficiency, 0.99);
    EXPECT_GT(r.target_part.halo, 0u);
    EXPECT_NEAR(r.wall_per_time, check_step_seconds(r, r.target_part, options.ranks) / r.dt,
                roundoff(1e-12) * r.wall_per_time);
    EXPECT_NEAR(r.flow_through_time, 2.0, roundoff(1e-12));  // Lx / u
}

TEST(CheckCost, StepTimeGrowsWithTheHaloNeighborsAndExchangesBetweenNodes) {
    // Every term of the model, with coefficients that all count
    static const cost_model::Scaling every{"test", 1.0e-4, 0.25, 1.0e-5, 1.0e-8, 1.0e-9, 1.0e-3, 1, 1, 0.0, 0.0, "", ""};
    CheckReport r;
    r.throughput = 1e7;
    r.n_cells = 4'000'000;
    r.scaling = &every;
    const PartSize part{1'000'000, 50'000, 2, 0, 0};
    const double base = check_step_seconds(r, part, 4);
    PartSize more = part;
    more.halo *= 4;
    EXPECT_GT(check_step_seconds(r, more, 4), base);
    more = part;
    more.neighbors = 26;
    EXPECT_GT(check_step_seconds(r, more, 4), base);
    more = part;
    more.remote_neighbors = 1;
    more.halo_remote = 25'000;
    EXPECT_GT(check_step_seconds(r, more, 16), base);
    r.particles = 1e5;
    EXPECT_GT(check_step_seconds(r, part, 4), base);
    // The fitted models: the halo costs on every device class (CPUs compute it, A100s exchange it between nodes),
    // and fewer owned cells cost less, but not proportionally less
    for (const char * device : {"a100", "cpu-apple-m"}) {
        r.particles = 0.0;
        r.scaling = cost_model::scaling(device);
        ASSERT_NE(r.scaling, nullptr) << device;
        EXPECT_GT(r.scaling->beta + r.scaling->delta, 0.0) << device;
        const double fitted = check_step_seconds(r, part, 4);
        PartSize smaller = part;
        smaller.owned /= 2;
        EXPECT_GT(check_step_seconds(r, smaller, 8), 0.5 * fitted * 1.01) << device;
    }
}

TEST(CheckCost, EachDeviceClassHasItsOwnModel) {
    EXPECT_EQ(cost_model::device_class("NVIDIA A100-SXM4-80GB (85 GB)", true), "a100");
    EXPECT_EQ(cost_model::device_class("A100-80GB", true), "a100");
    EXPECT_EQ(cost_model::device_class("Apple M4 Pro", false), "cpu-apple-m");
    EXPECT_EQ(cost_model::device_class("AMD EPYC 7763 64-Core Processor", false), "cpu");
    EXPECT_EQ(cost_model::device_class("NVIDIA H100 80GB HBM3 (85 GB)", true), "gpu");
    const cost_model::Scaling * gpu = cost_model::scaling("a100");
    const cost_model::Scaling * cpu = cost_model::scaling("cpu-apple-m");
    ASSERT_TRUE(gpu && cpu);
    EXPECT_NE(gpu->t0, cpu->t0);
    EXPECT_EQ(cost_model::scaling("cpu"), cpu);
    EXPECT_EQ(cost_model::scaling("gpu"), nullptr);
    // Throughput: an A100's measurement of the key, not a CPU's, and none for a GPU without measurements
    cost_model::Workload w{"a100", "NVIDIA A100-SXM4-80GB", 1, 3, "teno5", "ns", 0};
    const cost_model::Throughput a100 = cost_model::throughput(w);
    w.device = "cpu-apple-m";
    w.threads = 2;
    const cost_model::Throughput apple = cost_model::throughput(w);
    w.threads = 4;
    EXPECT_NEAR(cost_model::throughput(w).cells_per_second, 2.0 * apple.cells_per_second, 1e-9 * apple.cells_per_second);
    EXPECT_GT(a100.cells_per_second, 10.0 * apple.cells_per_second);
    w.device = "gpu";
    EXPECT_EQ(cost_model::throughput(w).cells_per_second, 0.0);
}

TEST(CheckCost, ThroughputIsTheKeysMeasurementsElseTheFitWithItsHeldOutError) {
    // A measured key: the geometric mean of its measurements
    const cost_model::Measurement & m = cost_model::MEASUREMENTS[0];
    cost_model::Workload w{m.device, m.hardware, std::max(1, m.threads), m.dim, m.reconstruction, m.physics,
                           m.species};
    double log_sum = 0.0;
    int n = 0;
    for (const cost_model::Measurement & k : cost_model::MEASUREMENTS) {
        if (w.device == k.device && w.dim == k.dim && w.reconstruction == k.reconstruction &&
            w.physics == k.physics && (w.physics != "reacting" || w.species == k.species)) {
            log_sum += std::log(k.cells_per_second);
            n++;
        }
    }
    const double per = std::string(m.device).rfind("cpu", 0) == 0 ? double(w.threads) : 1.0;
    cost_model::Throughput t = cost_model::throughput(w);
    EXPECT_NEAR(t.cells_per_second, per * std::exp(log_sum / n), 1e-9 * t.cells_per_second);
    EXPECT_EQ(t.uncertainty, cost_model::SAME_KEY_ERROR);
    // TENO-E of order 4 is measured nowhere: fitted halfway between orders 3 and 5 (none measured with LES)
    w = {"a100", "A100", 1, 3, "teno4", "les", 0};
    t = cost_model::throughput(w);
    EXPECT_GT(t.cells_per_second, 0.0);
    EXPECT_EQ(t.uncertainty, cost_model::MODEL_ERROR);
    w.reconstruction = "teno3";
    const cost_model::Throughput teno3 = cost_model::throughput(w);
    w.reconstruction = "teno5";
    const cost_model::Throughput teno5 = cost_model::throughput(w);
    ASSERT_EQ(teno3.uncertainty, cost_model::MODEL_ERROR);
    ASSERT_EQ(teno5.uncertainty, cost_model::MODEL_ERROR);
    EXPECT_LT(teno5.cells_per_second, teno3.cells_per_second);
    EXPECT_NEAR(t.cells_per_second, std::sqrt(teno3.cells_per_second * teno5.cells_per_second),
                1e-9 * t.cells_per_second);
}

TEST(CheckCost, EvaluatesTheStepTimeAsTheFitDoesAndInvertsAMeasuredStep) {
    for (const cost_model::StepCheck & c : cost_model::STEP_CHECKS) {
        const cost_model::Scaling * s = cost_model::scaling(c.device);
        ASSERT_NE(s, nullptr) << c.device;
        cost_model::Part p;
        p.owned = c.owned;
        p.halo = c.halo;
        p.neighbors = c.neighbors;
        p.halo_remote = c.halo_remote;
        p.particles = c.particles;
        p.ranks = c.ranks;
        const double step = cost_model::step_seconds(*s, c.seconds_per_cell, p);
        EXPECT_NEAR(step, c.step, 1e-6 * c.step) << c.device;
        EXPECT_NEAR(cost_model::seconds_per_cell(*s, p, step), c.seconds_per_cell, 1e-9 * c.seconds_per_cell);
    }
}

TEST(CheckCost, StepsMeasureTheThroughput) {
    CheckOptions options;
    options.steps = 2;
    const CheckReport r = check(box(), options);
    EXPECT_TRUE(r.throughput_measured);
    EXPECT_GT(r.throughput, 0.0);
    EXPECT_GT(r.wall_per_time, 0.0);
}

TEST(CheckMemory, MeasuresAllocationsAndScalesThemToTheTargetRanks) {
    if (comm::size() > 1) GTEST_SKIP() << "serial estimate";
    CheckOptions options;
    options.ranks = 4;
    const CheckReport r = check(box(), options);
    ASSERT_TRUE(r.ok()) << (first_error(r));
    // Conservatives alone are N_CONSERVATIVE reals per cell
    EXPECT_GT(r.bytes, r.n_cells * N_CONSERVATIVE * sizeof(rtype));
    EXPECT_GE(r.bytes_peak, r.bytes);
    EXPECT_EQ(r.target_ranks, 4);
    EXPECT_EQ(r.target_owned, r.n_cells / 4);
    EXPECT_GT(r.target_halo, 0u);
    const double per_cell = double(r.bytes) / double(r.n_cells);
    EXPECT_NEAR(double(r.target_bytes), per_cell * double(r.target_owned + r.target_halo), 1.0);
}

namespace {

/** @brief The box at Nx x Ny cells (x 2 in 3D), with TENO3 or first order. */
std::string sized_box(const int nx, const int ny, const bool teno = true) {
    std::string input =
        box("1.0", "t_stop = 0.5\ncfl = 0.8\n",
            teno ? "[numerics.face_reconstruction]\ntype = \"TENO\"\norder = 3\n" : "");
    const std::string mesh = "Nx = 16\nNy = 8\n";
    input.replace(input.find(mesh), mesh.size(), "Nx = " + std::to_string(nx) + "\nNy = " + std::to_string(ny) + "\n");
    return input;
}

uint64_t sum(const memory::Bytes & b) { return std::accumulate(b.begin(), b.end(), uint64_t(0)); }

} // namespace

TEST(CheckMemory, CategoriesSumToTheTotalsAndNameEveryAllocation) {
    if (comm::size() > 1) GTEST_SKIP() << "one rank's allocations";
    const CheckReport r = check(sized_box(16, 8));
    ASSERT_TRUE(r.ok()) << (first_error(r));
    EXPECT_EQ(sum(r.setup_bytes), r.bytes_peak);
    EXPECT_EQ(sum(r.steady_bytes), r.bytes);
    EXPECT_EQ(r.setup_bytes[size_t(memory::Category::OTHER)], 0u);
    EXPECT_GT(r.steady_bytes[size_t(memory::Category::TABLES)], 0u);
    // The setup's workspace is freed by the time stepping
    EXPECT_GT(r.setup_bytes[size_t(memory::Category::SETUP)], 0u);
    EXPECT_EQ(r.steady_bytes[size_t(memory::Category::SETUP)], 0u);
}

TEST(CheckMemory, PeakPredictedFromACoarseMeshMatchesTheMeasuredOne) {
    if (comm::size() > 1) GTEST_SKIP() << "one rank's allocations";
    // From 16,384 cells, the size of the initial solution's chunks, to four times as many along x (the same
    // share of cells near the walls across y and z, whose TENO stencils are smaller)
    const int ny = N_DIM == 2 ? 128 : 64;
    const CheckReport coarse = check(sized_box(128, ny)), fine = check(sized_box(512, ny));
    ASSERT_TRUE(coarse.ok() && fine.ok());
    const double predicted = predicted_peak(coarse, double(fine.local_cells));
    EXPECT_NEAR(predicted, double(fine.bytes_peak), 0.05 * double(fine.bytes_peak));
}

TEST(CheckSizing, FewestRanksTheMeshFitsOn) {
    if (comm::size() > 1) GTEST_SKIP() << "partitions the whole mesh";
    const std::string input = sized_box(256, 64, false);
    CheckOptions options;
    options.memory = 1ull << 40;
    options.memory_name = "1TiB";
    const CheckReport whole = check(input, options);
    ASSERT_TRUE(whole.ok());
    EXPECT_EQ(whole.min_ranks, 1);
    EXPECT_GT(whole.max_local_cells, whole.n_cells);
    // Room for a third of the cells: three parts with their halos do not fit, four do
    const double third = predicted_peak(whole, double(whole.n_cells) / 3.0);
    options.memory = static_cast<uint64_t>(third / (1.0 - SIZING_MARGIN));
    const CheckReport r = check(input, options);
    ASSERT_TRUE(r.ok());
    EXPECT_EQ(r.min_ranks, 4);
    EXPECT_GT(r.min_halo, 0u);
    EXPECT_LE(double(r.min_peak), third);
    EXPECT_NEAR(double(r.min_peak), predicted_peak(r, double(r.min_owned + r.min_halo)), 1.0);
    EXPECT_NEAR(double(r.max_local_cells), double(whole.n_cells) / 3.0, 1.0);
}

TEST(CheckSizing, AGpuSizedFromAHostBuildLeavesOutWhatGpusFreeAfterSetup) {
    // The mesh's node lists: GPU runs free them after setup, a host build's device views are the host copies
    CheckOptions options;
    ASSERT_EQ(set_memory_target("a100-80", options), "");
    CheckReport r = check(sized_box(64, 32, false), options);
    ASSERT_TRUE(r.ok()) << first_error(r);
    const uint64_t released = r.released_on_devices[size_t(memory::Category::MESH)];
    if (r.device_memory) {
        EXPECT_EQ(sum(r.released_on_devices), 0u);
        return;
    }
    EXPECT_GT(released, 0u);
    EXPECT_EQ(sum(r.released_on_devices), released);
    EXPECT_LT(released, r.steady_bytes[size_t(memory::Category::MESH)]);
    r.setup_phases.clear();
    CheckReport kept = r;
    kept.released_on_devices.fill(0);
    const double n = 1e6;
    EXPECT_NEAR(predicted_peak(kept, n) - predicted_peak(r, n), double(released) / double(r.local_cells) * n, 1.0);
}

TEST(CheckSizing, CellsPerRankStayWithinTheEntriesOfAView) {
    // With a terabyte per rank, a View of rank 2 or more runs out of entries before the memory does
    CheckOptions options;
    options.memory = 1ull << 40;
    options.memory_name = "1TiB";
    const CheckReport r = check(sized_box(256, 64), options);
    ASSERT_TRUE(r.ok()) << first_error(r);
    ASSERT_GE(r.view_entries_per_cell, double(N_CONSERVATIVE));  // the conserved state at least
    EXPECT_EQ(r.view_max_local_cells, uint64_t(double(view_entries::MAX) / r.view_entries_per_cell));
    EXPECT_TRUE(r.sizing_view_entries);
    EXPECT_EQ(r.max_local_cells, r.view_max_local_cells);
    EXPECT_LT(double(r.max_local_cells) * r.bytes_per_cell, double(options.memory));
}

TEST(CheckSizing, MemoryIsASizeWithItsUnitOrAGpu) {
    CheckOptions options;
    EXPECT_EQ(set_memory_target("40GB", options), "");
    EXPECT_EQ(options.memory, 40'000'000'000u);
    EXPECT_EQ(set_memory_target("512MiB", options), "");
    EXPECT_EQ(options.memory, 512u << 20);
    EXPECT_EQ(set_memory_target("A100-80", options), "");
    EXPECT_EQ(options.memory_name, "A100-80GB");
    EXPECT_TRUE(options.memory_gpu);
    EXPECT_NE(set_memory_target("40", options).find("a100-40"), std::string::npos);
    EXPECT_NE(set_memory_target("-3GB", options), "");
    EXPECT_NE(set_memory_target("a100", options), "");
}

TEST(CheckOutput, CheckCreatesNoFilesAndWritesTheQualityFieldsOnRequest) {
    const std::filesystem::path dir = scratch_dir() / "mallard_check_files";
    if (comm::is_root()) std::filesystem::remove_all(dir);
    comm::barrier();
    CheckOptions options;
    options.mesh_fields = (dir / "quality" / "mesh").string();
    const CheckReport r = check(box("1.0", "t_stop = 0.5\ncfl = 0.8\n",
                                    "[[write_data]]\nprefix = \"" + (dir / "out" / "flow").string() +
                                        "\"\nformat = \"vtu\"\ninterval = 5\nfields = [\"RHO\"]\n[[forces]]\n"
                                        "zone = \"bottom\"\nfile = \"" + (dir / "forces.csv").string() +
                                        "\"\n[integrals]\nfile = \"" + (dir / "integrals.csv").string() + "\"\n"),
                                options);
    ASSERT_TRUE(r.ok()) << (first_error(r));
    EXPECT_FALSE(std::filesystem::exists(dir / "out"));
    EXPECT_FALSE(std::filesystem::exists(dir / "forces.csv"));
    EXPECT_FALSE(std::filesystem::exists(dir / "integrals.csv"));
    EXPECT_TRUE(output_files_enabled());
    // The default snapshot format: VTKHDF, or VTU pieces without (parallel) HDF5
#ifdef Mallard_HAS_HDF5
    if (comm::size() == 1 || have_parallel_hdf5()) {
        comm::barrier();
        if (!comm::is_root()) return;
        const auto datasets = h5_all_datasets((dir / "quality" / "mesh_000000.vtkhdf").string());
        for (const char * field : MeshQuality::FIELDS) {
            EXPECT_TRUE(datasets.count(std::string("VTKHDF/CellData/") + field)) << field;
        }
        return;
    }
#endif
    std::ostringstream piece;  // each rank's own piece
    piece << "mesh_000000" << (comm::size() > 1 ? "_p" + std::string(3, '0') + std::to_string(comm::rank()) : "")
          << ".vtu";
    std::ifstream vtu(dir / "quality" / piece.str());
    ASSERT_TRUE(vtu.good());
    const std::string text((std::istreambuf_iterator<char>(vtu)), std::istreambuf_iterator<char>());
    for (const char * field : MeshQuality::FIELDS) EXPECT_NE(text.find(field), std::string::npos) << field;
}

TEST(CheckOutput, InitialWritesTheInitialStateAsASnapshot) {
    const std::filesystem::path dir = scratch_dir() / "mallard_check_initial";
    if (comm::is_root()) std::filesystem::remove_all(dir);
    comm::barrier();
    CheckOptions options;
    options.initial = (dir / "initial").string();
    std::string input = box();
    input.replace(input.find("rho = \"1.0\""), 11, "rho = \"1 + x\"");
    const CheckReport r = check(input, options);
    ASSERT_TRUE(r.ok()) << (first_error(r));
    ASSERT_FALSE(r.initial_file.empty());
    EXPECT_TRUE(output_files_enabled());
    comm::barrier();
    if (!comm::is_root() || comm::size() > 1) return;
    const output::Contents file = output::open(r.initial_file);
    const std::vector<double> rho = output::read(file, "RHO", 0);
    ASSERT_EQ(rho.size(), N_DIM == 3 ? 256u : 128u);
    // The cell averages of 1 + x over 16 cells across [0, 2]
    EXPECT_NEAR(*std::min_element(rho.begin(), rho.end()), 1.0625, roundoff(1e-10));
    EXPECT_NEAR(*std::max_element(rho.begin(), rho.end()), 2.9375, roundoff(1e-10));
    EXPECT_EQ(output::read(file, "P", 0).size(), rho.size());
}

TEST(CheckUnits, PhysicsUnitsSetsTheUnitsOfWhatIsPrinted) {
    std::string nondimensional = box();
    nondimensional.replace(nondimensional.find("gamma = 1.4"), 11, "gamma = 1.4\nunits = \"nondimensional\"");
    ASSERT_TRUE(check(nondimensional).ok());
    EXPECT_EQ(units::system(), units::System::NONDIMENSIONAL);
    EXPECT_EQ(units::with("0.5", "s"), "0.5");
    ASSERT_TRUE(check(box()).ok());
    EXPECT_EQ(units::system(), units::System::SI);
    EXPECT_EQ(units::with("0.5", "s"), "0.5 s");

    std::string unknown = box();
    unknown.replace(unknown.find("gamma = 1.4"), 11, "gamma = 1.4\nunits = \"cgs\"");
    EXPECT_NE(first_error(check(unknown)).find("physics.units"), std::string::npos);
    std::string mixture = box();
    mixture.replace(mixture.find("gamma = 1.4"), 11, "gas = \"mixture\"\nunits = \"nondimensional\"");
    EXPECT_NE(first_error(check(mixture)).find("always in SI units"), std::string::npos);
}

namespace {

std::string tfles_box(double delta_L) {
    std::ostringstream s;
    s << "[run]\nn_steps = 1\ndt = 1e-7\n[mesh]\ntype = \"cartesian\"\nNx = 4\nNy = 4\nLx = 0.04\nLy = 0.04\n"
      << (N_DIM == 3 ? "Nz = 4\nLz = 0.04\n[[periodic]]\nzones = [\"left\", \"right\"]\n[[periodic]]\nzones = [\"bottom\", \"top\"]\n[[periodic]]\nzones = [\"back\", \"front\"]\n" : "[[periodic]]\nzones = [\"left\", \"right\"]\n[[periodic]]\nzones = [\"bottom\", \"top\"]\n")
      << "[initialize]\ntype = \"analytical\"\np = \"101325.0\"\nT = \"300.0\"\nu = " << U_ZERO << "\n"
      << "X = { H2 = 2.0, O2 = 1.0, N2 = 3.76 }\n"
      << "[numerics]\nriemann_solver = \"HLLC\"\n"
      << "[physics]\ntype = \"navier_stokes\"\ngas = \"mixture\"\nmechanism = \"" + source_dir() +
"/mechanisms/h2o2.yaml\"\n[chemistry]\n[les]\nmodel = \""
      << (N_DIM == 3 ? "sigma" : "wale") << "\"\n[les.combustion]\nmodel = \"tfles\"\ndelta_L = " << delta_L
      << "\ns_L = 2.0\nT_unburnt = 300.0\nT_burnt = 2400.0\nn_res = 5.0\n";
    return s.str();
}

} // namespace

TEST(CheckKeys, CombustionLesIsAcceptedWhereTheRequirementTheCatalogRecordsHolds) {
    const std::string reacting = tfles_box(0.01);
    Solver solver;
    solver.set_distributed(false);
    solver.init(parse_input_string(reacting));
    const json::Value catalog = json::parse(key_catalog(resolve_input(solver.resolved_input())));
    ASSERT_TRUE(catalog["les.combustion"].has("requires"));
    // Each condition holds by the key's value, or its default when unset; one without a value by the key being set
    const auto meets = [&](const std::string & text) {
        const Input input = unrecorded(parse_input_string(text));
        for (const json::Value & all_of : catalog["les.combustion"]["requires"].array) {
            bool met = true;
            for (const json::Value & c : all_of.array) {
                const std::string key = c["key"].string;
                const Input * v = &input;
                for (size_t start = 0; v && start <= key.size();) {
                    const size_t dot = std::min(key.find('.', start), key.size());
                    const std::string name = key.substr(start, dot - start);
                    const bool has = v->is_table() && v->as_table().unobserved().contains(name);
                    v = has ? &v->as_table().unobserved().at(name) : nullptr;
                    start = dot + 1;
                }
                if (!c.has("value")) {
                    met = met && v;
                    continue;
                }
                std::string value;
                if (v && v->is_string()) value = v->as_string();
                if (v && v->is_boolean()) value = v->as_boolean() ? "true" : "false";
                if (!v && catalog.has(key) && catalog[key].has("default")) value = catalog[key]["default"].string;
                if (value.size() > 1 && value.front() == '"') value = value.substr(1, value.size() - 2);
                met = met && value == c["value"].string;
            }
            if (met) return true;
        }
        return false;
    };
    EXPECT_TRUE(meets(reacting));
    std::string frozen = reacting;
    frozen.replace(frozen.find("[chemistry]\n"), 12, "[chemistry]\nenabled = false\n");
    std::string inert = reacting;
    inert.erase(inert.find("[chemistry]\n"), 12);
    std::string inviscid = reacting;
    inviscid.replace(inviscid.find("type = \"navier_stokes\""), 22, "type = \"euler\"");
    for (const std::string & text : {frozen, inert, inviscid}) {
        EXPECT_FALSE(meets(text)) << text;
        EXPECT_FALSE(check(text).ok()) << text;
    }
}

TEST(CheckKeys, EachKeyOfAnEntryListsItsSelectorsValuesWhereSetupReadIt) {
    Solver solver;
    solver.init(parse_input_string(box()));
    const json::Value catalog = json::parse(key_catalog(resolve_input(solver.resolved_input())));
    ASSERT_EQ(catalog["physics.gamma"]["read_under"].array.size(), 1u);
    const json::Value & under = catalog["physics.gamma"]["read_under"].array[0];
    EXPECT_EQ(under["gas"].string, "perfect");
    EXPECT_EQ(under["type"].string, "euler");
    EXPECT_FALSE(catalog["physics.gas"]["read_under"].array[0].has("gas"));
    ASSERT_EQ(catalog["physics"]["entries"].array.size(), 1u);
    EXPECT_EQ(catalog["physics"]["entries"].array[0]["gas"].string, "perfect");
    EXPECT_FALSE(catalog.has("physics.mechanism"));
}

TEST(CheckSettings, TflesThickeningAboveFiveIsAWarning) {
    // Delta = 1 cm (4 x 4 cells of a 4 cm box), so F = n_res Delta / delta_L
    const double delta = 0.01;
    const CheckReport fine = check(tfles_box(5.0 * delta / 4.0));    // F = 4
    ASSERT_TRUE(fine.ok()) << (first_error(fine));
    EXPECT_FALSE(mentions(fine.warnings(), "TFLES"));
    const CheckReport coarse = check(tfles_box(5.0 * delta / 10.0));  // F = 10
    EXPECT_TRUE(mentions(coarse.warnings(), "F = 10"));
    EXPECT_NEAR(fine.cells_per_delta_L_min, 1.25, roundoff(1e-12));
    EXPECT_NEAR(coarse.cells_per_delta_L_max, 0.5, roundoff(1e-12));
}

TEST(CheckKeys, LesCombustionModelListsItsValues) {
    Solver solver;
    solver.init(parse_input_string(tfles_box(0.0125)));
    const json::Value catalog = json::parse(key_catalog(resolve_input(solver.resolved_input())));
    std::vector<std::string> names;
    for (const auto & v : catalog["les.combustion.model"]["values"].array) names.push_back(v.string);
    EXPECT_EQ(names, (std::vector<std::string>{"pasr", "tfles"}));
}

TEST(CheckSettings, TriggerThatCannotFireBeforeTStopIsAWarning) {
    auto warned = [](const std::string & trigger) {
        const CheckReport r = check(box("1.0", "t_stop = 0.5\ncfl = 0.8\n", "[[triggers]]\nname = \"late\"\n" + trigger +
                                                                                  "do = \"checkpoint\"\n"));
        EXPECT_TRUE(r.ok()) << first_error(r);
        return mentions(r.warnings(), "triggers[0] (late)");
    };
    EXPECT_TRUE(warned("when = \"t >= 5\"\n"));  // ms meant
    EXPECT_TRUE(warned("when = \"t > 0.6 or t < 0\"\n"));
    EXPECT_TRUE(warned("when = \"0\"\n"));
    EXPECT_TRUE(warned("when = \"t >= 0.25\"\nfor = 1.0\n"));
    EXPECT_FALSE(warned("when = \"t >= 0.25\"\n"));
    EXPECT_FALSE(warned("when = \"t > 0.6 or t == 0.5\"\n"));
    EXPECT_FALSE(warned("when = \"step >= 1000000\"\n"));  // reads more than t: not decided
}

namespace {

/** @brief A periodic box of n^d cells and side 2 pi with viscosity mu, rho = 1; velocity components as expressions. */
std::string periodic_box(const int n, const double mu, const std::vector<std::string> & u) {
    std::ostringstream s;
    s << "[run]\nt_stop = 1.0\ncfl = 0.5\n[mesh]\ntype = \"cartesian\"\nNx = " << n << "\nNy = " << n
      << "\nLx = 6.283185307179586\nLy = 6.283185307179586\n"
      << (N_DIM == 3 ? "Nz = " + std::to_string(n) + "\nLz = 6.283185307179586\n" : "")
      << "[[periodic]]\nzones = [\"left\", \"right\"]\n[[periodic]]\nzones = [\"bottom\", \"top\"]\n"
      << (N_DIM == 3 ? "[[periodic]]\nzones = [\"back\", \"front\"]\n" : "")
      << "[initialize]\ntype = \"analytical\"\nrho = \"1.0\"\np = \"100.0\"\nu = [";
    for (size_t i = 0; i < N_DIM; i++) s << (i ? ", " : "") << "\"" << u[i] << "\"";
    s << "]\n[numerics]\nriemann_solver = \"HLLC\"\n[physics]\ntype = \"navier_stokes\"\ngamma = 1.4\n"
      << "p_ref = 100.0\nT_ref = 1.0\nrho_ref = 1.0\nmu = " << mu << "\nPr = 0.72\n";
    return s.str();
}

} // namespace

TEST(CheckResolution, TaylorGreenDissipationGivesTheKolmogorovLength) {
    // epsilon = 2 nu |k|^2 E: |k|^2 = d, E = 1/4 (2D) or 1/8 (3D); u'^2 = 2 E / d
    const double nu = 0.01;
    const std::vector<std::string> u = N_DIM == 3
        ? std::vector<std::string>{"sin(x) * cos(y) * cos(z)", "-cos(x) * sin(y) * cos(z)", "0.0"}
        : std::vector<std::string>{"sin(x) * cos(y)", "-cos(x) * sin(y)"};
    const double E = N_DIM == 3 ? 0.125 : 0.25, epsilon = 2.0 * nu * N_DIM * E;
    const int n = N_DIM == 3 ? 48 : 64;
    const CheckReport r = check(periodic_box(n, nu, u));
    ASSERT_TRUE(r.ok()) << (first_error(r));
    EXPECT_NEAR(r.epsilon, epsilon, 0.05 * epsilon);
    EXPECT_NEAR(r.eta, std::pow(nu * nu * nu / r.epsilon, 0.25), roundoff(1e-11) * r.eta);
    EXPECT_NEAR(r.taylor, std::sqrt(15.0 * nu * (2.0 * E / N_DIM) / r.epsilon), 0.01 * r.taylor);
    EXPECT_NEAR(r.delta_over_eta, 2.0 * std::numbers::pi / n / r.eta, roundoff(1e-9) * r.delta_over_eta);
    EXPECT_FALSE(mentions(r.warnings(), "DNS"));
    // A hundredth of the viscosity dissipates a hundredth as much: eta ten times smaller
    const CheckReport coarse = check(periodic_box(n, nu / 100.0, u));
    EXPECT_TRUE(mentions(coarse.warnings(), "DNS: cells of"));
}

TEST(CheckResolution, AFlowWithoutGradientsOrForcingHasNoKolmogorovLength) {
    const CheckReport r = check(periodic_box(8, 0.01, std::vector<std::string>(N_DIM, "1.0")));
    ASSERT_TRUE(r.ok()) << (first_error(r));
    EXPECT_EQ(r.eta, 0.0);
    bool said = false;
    for (const CheckEstimate & e : r.resolution) {
        said |= e.id == "eta" && std::isnan(e.value) && e.basis.rfind("not estimated", 0) == 0;
    }
    EXPECT_TRUE(said);
}

TEST(CheckResolution, ChannelWallUnitsFromTheForcingsBulkReynoldsNumber) {
    // Re_b = U_b 2h / nu = 5600, for which Dean's correlation gives Re_tau = u_tau h / nu = 182 (Re_tau 180 cases)
    const double nu = 1.0 / 2800.0;
    std::ostringstream s;
    s << "[run]\nt_stop = 1.0\ncfl = 0.9\n[mesh]\ntype = \"cartesian\"\nNx = 8\nNy = 16\nLx = 4.0\nLy = 2.0\n"
      << (N_DIM == 3 ? "Nz = 4\nLz = 2.0\n[[periodic]]\nzones = [\"back\", \"front\"]\n" : "")
      << "[[periodic]]\nzones = [\"left\", \"right\"]\n"
      << "[initialize]\ntype = \"analytical\"\nrho = \"1.0\"\np = \"17.857142857142858\"\n"
      << "u = [\"1.5 * (1 - (y - 1) * (y - 1))\", \"0.0\"" << (N_DIM == 3 ? ", \"0.0\"" : "") << "]\n"
      << "[[boundaries]]\nname = \"bottom\"\ntype = \"wall_isothermal\"\nT = 1.0\n"
      << "[[boundaries]]\nname = \"top\"\ntype = \"wall_isothermal\"\nT = 1.0\n"
      << "[source]\nmass_flow = [1.0, 0.0" << (N_DIM == 3 ? ", 0.0" : "") << "]\n"
      << "[numerics]\nriemann_solver = \"HLLC\"\n[physics]\ntype = \"navier_stokes\"\ngamma = 1.4\n"
      << "p_ref = 17.857142857142858\nT_ref = 1.0\nrho_ref = 1.0\nmu = " << nu << "\nPr = 0.72\n";
    const CheckReport r = check(s.str());
    ASSERT_TRUE(r.ok()) << (first_error(r));
    EXPECT_NEAR(r.u_tau / nu, 180.0, 0.03 * 180.0);
    const double y1 = 1.0 / 16.0;  // the first cell centers: half of 2 / 16
    EXPECT_NEAR(r.y_plus_max, y1 * r.u_tau / nu, 1e-5 * r.y_plus_max);
    EXPECT_NEAR(r.y_plus_mean, r.y_plus_max, 1e-5 * r.y_plus_max);
    EXPECT_NEAR(r.x_plus_max, 0.5 * r.u_tau / nu, 1e-5 * r.x_plus_max);
    if (N_DIM == 3) {
        EXPECT_NEAR(r.z_plus_max, 0.5 * r.u_tau / nu, 1e-5 * r.z_plus_max);
    }
    EXPECT_NEAR(r.epsilon, r.u_tau * r.u_tau, 1e-5 * r.epsilon);  // u_tau^2 U_b / h with U_b = h = 1
    EXPECT_TRUE(mentions(r.warnings(), "first cells at y+ up to"));
    EXPECT_TRUE(mentions(r.warnings(), "wall cells up to x+"));
    // Every wall face of an owned cell has its y+ for the case view, and no other face
    uint64_t walls = 0;
    for (const double y : r.face_y_plus) {
        if (!std::isfinite(y)) continue;
        walls++;
        EXPECT_NEAR(y, r.y_plus_max, 1e-5 * r.y_plus_max);
    }
    EXPECT_EQ(comm::allreduce(walls, comm::Op::SUM), N_DIM == 3 ? 2u * 8u * 4u : 2u * 8u);
}

namespace {

// Taylor-Green on the periodic box of side 2 pi, of n^d cells, and the corner [0, pi/4]^d (whole cells for n a
// multiple of 8): over it <cos^2> = a and <sin^2> = b, so that <|S|^2> = 4 a^2 (2D) or 4 a^3 + 2 a b^2 (3D),
// against 1 and 3/4 over the box
const int TG_N = N_DIM == 3 ? 24 : 64;
const double TG_NU = 0.01;

std::vector<std::string> taylor_green() {
    return N_DIM == 3 ? std::vector<std::string>{"sin(x) * cos(y) * cos(z)", "-cos(x) * sin(y) * cos(z)", "0.0"}
                      : std::vector<std::string>{"sin(x) * cos(y)", "-cos(x) * sin(y)"};
}

double tg_strain(const bool corner) {
    const double a = corner ? 0.5 + 1.0 / std::numbers::pi : 0.5, b = 1.0 - a;
    return N_DIM == 3 ? 4.0 * a * a * a + 2.0 * a * b * b : 4.0 * a * a;
}

std::string with_check(std::string input, const std::string & check) {
    const std::string corner = N_DIM == 3
        ? "{type = \"box\", center = [0.39269908169872414, 0.39269908169872414, 0.39269908169872414], "
          "size = [0.7853981633974483, 0.7853981633974483, 0.7853981633974483]}"
        : "{type = \"rectangle\", center = [0.39269908169872414, 0.39269908169872414], "
          "size = [0.7853981633974483, 0.7853981633974483]}";
    return input + "[regions]\ncorner = " + corner + "\n[check]\nregions = [\"corner\"]\n" + check;
}

const CheckEstimate * find_estimate(const CheckReport & r, const std::string & id) {
    for (const CheckEstimate & e : r.resolution) {
        if (e.id == id) return &e;
    }
    return nullptr;
}

/** @brief The restart file of one tiny step of Taylor-Green averaging these [statistics] fields and products. */
std::string tg_statistics(const std::string & name, const std::string & statistics) {
    const std::string prefix = (rank_scratch_dir() / name).string();
    std::string input = periodic_box(TG_N, TG_NU, taylor_green());
    input.replace(input.find("t_stop = 1.0\ncfl = 0.5\n"), 22, "n_steps = 1\ndt = 1e-7\n");
    input += "[output]\ncheck_interval = 1000000\n[statistics]\n" + statistics + "[[write_data]]\nprefix = \"" +
             prefix + "\"\nformat = \"restart\"\ninterval = 1\n";
    Solver solver;
    solver.set_distributed(false);
    solver.init(parse_input_string(input));
    solver.run();
    return prefix + "_000001.restart";
}

} // namespace

TEST(CheckResolution, ValuesPerRegionFromTheInitialDissipation) {
    const CheckReport r = check(with_check(periodic_box(TG_N, TG_NU, taylor_green()), ""));
    ASSERT_TRUE(r.ok()) << (first_error(r));
    const CheckEstimate * size = find_estimate(r, "region.corner.cell_size_mean");
    const CheckEstimate * eps = find_estimate(r, "region.corner.epsilon");
    const CheckEstimate * eta = find_estimate(r, "region.corner.eta");
    ASSERT_TRUE(size && eps && eta);
    EXPECT_EQ(eps->region, "corner");
    EXPECT_EQ(eps->quantity, "corner: dissipation epsilon, mean");
    EXPECT_NEAR(size->value, 2.0 * std::numbers::pi / TG_N, roundoff(1e-12));
    const double expected = TG_NU * tg_strain(true);
    EXPECT_NEAR(eps->value, expected, 0.05 * expected);
    EXPECT_NEAR(r.epsilon, TG_NU * tg_strain(false), 0.05 * TG_NU * tg_strain(false));
    EXPECT_NEAR(eta->value, std::pow(TG_NU * TG_NU * TG_NU / eps->value, 0.25), roundoff(1e-11) * eta->value);
    // The region dissipates more than the box: a DNS needing finer cells there warns of the region
    const CheckReport coarse = check(with_check(periodic_box(TG_N, TG_NU / 100.0, taylor_green()), ""));
    EXPECT_TRUE(mentions(coarse.warnings(), "eta on average in region corner"));
}

TEST(CheckResolution, DissipationFromAnEarlierRunsStatistics) {
    const std::string file =
        tg_statistics("tg_strain", "fields = [\"STRAIN_RATE\"]\nproducts = [\"STRAIN_RATE*STRAIN_RATE\"]\n");
    // A flow at rest has no dissipation of its own: every value comes from the file
    const std::string at_rest = periodic_box(TG_N, TG_NU, std::vector<std::string>(N_DIM, "0.0"));
    const CheckReport r = check(with_check(at_rest, "statistics = \"" + file + "\"\n"));
    ASSERT_TRUE(r.ok()) << (first_error(r));
    EXPECT_NEAR(r.epsilon, TG_NU * tg_strain(false), 0.05 * TG_NU * tg_strain(false));
    const CheckEstimate * domain = find_estimate(r, "epsilon");
    const CheckEstimate * corner = find_estimate(r, "region.corner.epsilon");
    ASSERT_TRUE(domain && corner);
    EXPECT_NE(domain->basis.find(file), std::string::npos);
    EXPECT_NEAR(corner->value, TG_NU * tg_strain(true), 0.05 * TG_NU * tg_strain(true));
    EXPECT_EQ(find_estimate(r, "taylor"), nullptr);
    // Enstrophy alone gives nu <omega^2>, which equals nu <|S|^2> over the periodic box
    const std::string vorticity = tg_statistics("tg_enstrophy", "fields = [\"ENSTROPHY\"]\n");
    const CheckReport w = check(with_check(at_rest, "statistics = \"" + vorticity + "\"\n"));
    ASSERT_TRUE(w.ok()) << (first_error(w));
    EXPECT_NEAR(w.epsilon, r.epsilon, 0.02 * r.epsilon);
    // A file without either is an error that says what to average
    const std::string density = tg_statistics("tg_density", "fields = [\"RHO\"]\n");
    const CheckReport none = check(with_check(at_rest, "statistics = \"" + density + "\"\n"));
    EXPECT_NE(first_error(none).find("STRAIN_RATE*STRAIN_RATE"), std::string::npos) << first_error(none);
}

TEST(CheckRestart, EachKeyTheCaseChangesFromTheRestartsInputIsClassified) {
    const std::string file = tg_statistics("tg_restart", "fields = [\"RHO\"]\n");
    // The input tg_statistics ran, started from its restart file
    std::string input = periodic_box(TG_N, TG_NU, taylor_green());
    input.replace(input.find("t_stop = 1.0\ncfl = 0.5\n"), 22, "n_steps = 1\ndt = 1e-7\n");
    input += "[output]\ncheck_interval = 1000000\n[statistics]\nfields = [\"RHO\"]\n";
    Input same = parse_input_string(input);
    Solver::start_from_restart(same, file);
    const CheckReport r = Solver().check(same, {});
    ASSERT_TRUE(r.has_restart);
    EXPECT_EQ(r.restart.file, file);
    EXPECT_EQ(r.restart.step, 1u);
    EXPECT_TRUE(r.restart.input_recorded);
    EXPECT_FALSE(r.restart.run_id.empty());
    // tg_statistics wrote the file with a [[write_data]] this input does not have: output is accepted
    for (const restart_changes::Change & c : r.restart.changes) {
        EXPECT_EQ(c.effect, restart_changes::Effect::ACCEPTED) << c.key << ": " << c.detail;
    }
    EXPECT_TRUE(r.ok()) << first_error(r);

    // More steps continue; other averages cannot, without a reset
    std::string edited = input;
    edited.replace(edited.find("n_steps = 1"), 11, "n_steps = 5");
    edited.replace(edited.find("fields = [\"RHO\"]"), 16, "fields = [\"RHO\", \"P\"]");
    Input changed = parse_input_string(edited);
    Solver::start_from_restart(changed, file);
    const CheckReport e = Solver().check(changed, {});
    ASSERT_TRUE(e.has_restart);
    std::map<std::string, restart_changes::Effect> effects;
    for (const restart_changes::Change & c : e.restart.changes) effects[c.key] = c.effect;
    EXPECT_EQ(effects.at("run.n_steps"), restart_changes::Effect::ACCEPTED);
    EXPECT_EQ(effects.at("statistics.fields"), restart_changes::Effect::INCOMPATIBLE);
    EXPECT_FALSE(e.ok());
    EXPECT_TRUE(mentions(e.errors(), "statistics.fields: the restart file holds the averages"));
    const json::Value report = json::parse(check_json(e));
    const json::Value * restart = report.find("restart");
    ASSERT_TRUE(restart && restart->find("changes"));
    EXPECT_EQ((*restart)["file"].string, file);
    bool listed = false;
    for (const json::Value & c : restart->find("changes")->array) {
        if (c["key"].string != "statistics.fields") continue;
        listed = true;
        EXPECT_EQ(c["effect"].string, "incompatible");
        EXPECT_EQ(c["restart"].string, "[\"RHO\"]");
    }
    EXPECT_TRUE(listed);
    EXPECT_EQ(json::parse(check_json(check(input)))["restart"].type, json::Value::Type::NUL);
}

TEST(CheckRestart, AnotherMechanismsSpeciesAreIncompatibleThoughTheSetupStopsOnTheFile) {
    const auto mixture = [](const std::string & mechanism, const std::string & X) {
        std::ostringstream s;
        s << "[run]\nn_steps = 1\ndt = 1e-9\n[mesh]\ntype = \"cartesian\"\nNx = 4\nNy = 4\nLx = 0.1\nLy = 0.1\n"
          << (N_DIM == 3 ? "Nz = 4\nLz = 0.1\n" : "")
          << "[[periodic]]\nzones = [\"left\", \"right\"]\n[[periodic]]\nzones = [\"bottom\", \"top\"]\n"
          << (N_DIM == 3 ? "[[periodic]]\nzones = [\"back\", \"front\"]\n" : "")
          << "[physics]\ntype = \"euler\"\ngas = \"mixture\"\nmechanism = \"" << source_dir() << "/mechanisms/"
          << mechanism << "\"\n[initialize]\np = 101325.0\nT = 300.0\nu = [" << (N_DIM == 3 ? "1.0, 0.0, 0.0" : "1.0, 0.0")
          << "]\nX = {" << X << "}\n[output]\ncheck_interval = 1000000\n";
        return s.str();
    };
    const std::string prefix = (rank_scratch_dir() / "gri30_restart").string();
    Solver writer;
    writer.set_distributed(false);
    writer.init(parse_input_string(mixture("gri30.yaml", "CH4 = 0.5, H2 = 1.0, O2 = 2.0, N2 = 7.52") +
                                   "[[write_data]]\nprefix = \"" + prefix + "\"\nformat = \"restart\"\ninterval = 1\n"));
    writer.run();
    // The file's species are not the case's: the setup stops on the file, and the mechanism is why
    Input other = parse_input_string(mixture("ch4_bfer.yaml", "CH4 = 0.5, O2 = 2.0, N2 = 7.52"));
    Solver::start_from_restart(other, prefix + "_000001.restart");
    const CheckReport r = Solver().check(other, {});
    ASSERT_TRUE(r.has_restart);
    std::map<std::string, restart_changes::Effect> effects;
    for (const restart_changes::Change & c : r.restart.changes) effects[c.key] = c.effect;
    EXPECT_EQ(effects.at("physics.mechanism"), restart_changes::Effect::INCOMPATIBLE);
    EXPECT_EQ(effects.at("variables"), restart_changes::Effect::INCOMPATIBLE);
    EXPECT_TRUE(mentions(r.errors(), "physics.mechanism: the restart file's variables are not this case's"));
}

TEST(MeshQualityMetrics, UniformQuadsAreIdealAndElongatedOnesHaveTheirAspectRatio) {
    if (N_DIM != 2) GTEST_SKIP() << "2D mesh";
    const auto mesh = make_mesh("cartesian", 10, 2, 1.0, 1.0);  // cells 0.1 x 0.5
    const auto s = summarize(*mesh, mesh_quality(*mesh), 3);
    EXPECT_NEAR(s[0].max, 0.0, roundoff(1e-10));
    EXPECT_NEAR(s[1].max, 0.0, roundoff(1e-12));
    EXPECT_NEAR(s[2].max, 5.0, roundoff(1e-12));
    EXPECT_NEAR(s[2].mean, 5.0, roundoff(1e-12));
    EXPECT_NEAR(s[3].max, 1.0, roundoff(1e-12));
    EXPECT_EQ(s[2].worst.size(), 3u);
}

TEST(MeshQualityMetrics, SkewedPairOfCellsAgainstHandComputedValues) {
    if (N_DIM != 2) GTEST_SKIP() << "2D mesh";
    // Unit square (centroid (1/2, 1/2)) beside the triangle (1,0), (2,0), (1,1)
    // (centroid (4/3, 1/3)): the centroid line crosses x = 1 at y = 0.4, 0.1
    // below the shared face's midpoint, at atan(1/5) from its normal
    Mesh mesh;
    mesh.init_from_connectivity({{0.0, 0.0}, {1.0, 0.0}, {1.0, 1.0}, {0.0, 1.0}, {2.0, 0.0}},
                                {{0, 1, 2, 3}, {1, 4, 2}}, {});
    const MeshQuality q = mesh_quality(mesh);
    const uint32_t tri = mesh.h_n_nodes_of_cell(0) == 3 ? 0 : 1, square = 1 - tri;
    const double d = std::sqrt(26.0) / 6.0;
    EXPECT_NEAR(q.cells[0][square], std::atan(0.2) * 180.0 / std::numbers::pi, roundoff(1e-10));
    EXPECT_NEAR(q.cells[1][square], 0.1 / d, roundoff(1e-12));
    EXPECT_NEAR(q.cells[1][tri], 0.1 / d, roundoff(1e-12));
    EXPECT_NEAR(q.cells[3][tri], 2.0, roundoff(1e-12));
    EXPECT_NEAR(q.cells[2][square], 1.0, roundoff(1e-12));
    // Triangle: centroid to edge midpoints sqrt(5)/6 (legs) and sqrt(2)/6 (hypotenuse)
    EXPECT_NEAR(q.cells[2][tri], std::sqrt(5.0) / std::sqrt(2.0), roundoff(1e-12));
    // The triangle's bottom leg: its centroid is 1/6 off the leg's midpoint, 1/3 above it
    EXPECT_NEAR(q.cells[0][tri], std::atan(0.5) * 180.0 / std::numbers::pi, roundoff(1e-10));
}

TEST(MeshQualityMetrics, HistogramsCountEveryCellFromTheSmallestValueToTheLargest) {
    if (N_DIM != 2) GTEST_SKIP() << "2D mesh";
    Mesh stretched;
    stretched.init(parse_input_string(
        "[mesh]\ntype = \"cartesian\"\nNx = 4\nNy = 20\nLx = 1.0\nLy = 1.0\nstretching = [0.0, 2.0]\n"));
    const MeshQuality q = mesh_quality(stretched);
    const auto s = summarize(stretched, q, 1);
    const QualitySummary & aspect = s[2];
    ASSERT_EQ(aspect.counts.size(), QualitySummary::N_BINS);
    const uint64_t cells = comm::allreduce(uint64_t(stretched.n_owned()), comm::Op::SUM);
    EXPECT_EQ(std::accumulate(aspect.counts.begin(), aspect.counts.end(), uint64_t(0)), cells);
    EXPECT_EQ(aspect.min, -comm::allreduce(-*std::min_element(q.cells[2].begin(), q.cells[2].end()), comm::Op::MAX));
    EXPECT_EQ(aspect.max, comm::allreduce(*std::max_element(q.cells[2].begin(), q.cells[2].end()), comm::Op::MAX));
    const double width = (aspect.max - aspect.min) / double(QualitySummary::N_BINS);
    for (size_t k = 0; k < QualitySummary::N_BINS; k++) {
        const auto n = std::count_if(q.cells[2].begin(), q.cells[2].end(), [&](double v) {
            const double lo = aspect.min + width * double(k);
            return v >= lo - 1e-12 && (k + 1 == QualitySummary::N_BINS ? true : v < lo + width - 1e-12);
        });
        EXPECT_EQ(aspect.counts[k], comm::allreduce(uint64_t(n), comm::Op::SUM)) << k;
    }
    const std::string json = histogram_json(aspect);
    EXPECT_EQ(json.rfind("{\"edges\": [", 0), 0u) << json;
}

TEST(MeshQualityMetrics, StretchedMeshVolumeRatioIsTheLargestSpacingRatio) {
    if (N_DIM != 2) GTEST_SKIP() << "2D mesh";
    const auto input = parse_input_string(
        "[mesh]\ntype = \"cartesian\"\nNx = 4\nNy = 20\nLx = 1.0\nLy = 1.0\nstretching = [0.0, 2.0]\n");
    Mesh mesh;
    mesh.init(input);
    double expected = 1.0;
    for (uint32_t j = 0; j + 2 <= 20; j++) {
        const double a = double(stretched_coordinate(j + 1, 20, 1.0, 2.0) - stretched_coordinate(j, 20, 1.0, 2.0));
        const double b =
            double(stretched_coordinate(j + 2, 20, 1.0, 2.0) - stretched_coordinate(j + 1, 20, 1.0, 2.0));
        expected = std::max({expected, a / b, b / a});
    }
    const auto s = summarize(mesh, mesh_quality(mesh), 1);
    EXPECT_NEAR(s[3].max, expected, roundoff(1e-10));
}

TEST(LargestPart, PeriodicSeamsNeighborsAndHaloOnOtherNodes) {
    // 8 x 8 quads periodic in x, in slabs: each slab's first halo layer is the column on either side, across the
    // seam too, owned by its neighbors
    if (N_DIM != 2) GTEST_SKIP() << "2D block";
    const MeshBlock block = cartesian_2d_block(8, 8, 1.0, 1.0, MeshType::CARTESIAN, 0, 1);
    auto slabs = [&](const int n) {
        std::vector<int> owner(block.n_cells());
        for (uint64_t c = 0; c < block.n_cells(); c++) {
            double x = 0.0;
            for (uint64_t k = block.cell_offsets[c]; k < block.cell_offsets[c + 1]; k++) {
                x += block.node_coords[block.cell_nodes[k] - block.first_node][0];
            }
            owner[c] = static_cast<int>(n * x / double(block.cell_offsets[c + 1] - block.cell_offsets[c]));
        }
        return owner;
    };
    // Nodes at x = 1 are keyed by those at x = 0
    std::vector<uint64_t> keys(block.n_nodes());
    for (uint64_t n = 0; n < block.n_nodes(); n++) {
        keys[n] = n;
        for (uint64_t m = 0; m < block.n_nodes() && block.node_coords[n][0] > 1.0 - 1e-12; m++) {
            if (block.node_coords[m][0] < 1e-12 && std::fabs(block.node_coords[m][1] - block.node_coords[n][1]) < 1e-12) {
                keys[n] = m;
            }
        }
    }
    EXPECT_EQ(largest_part(block, slabs(2), 2, 1).halo, 8u);
    const PartSize two = largest_part(block, slabs(2), 2, 1, keys);
    EXPECT_EQ(two.halo, 16u);
    EXPECT_EQ(two.neighbors, 1);
    const PartSize four = largest_part(block, slabs(4), 4, 1, keys);
    EXPECT_EQ(four.owned, 16u);
    EXPECT_EQ(four.halo, 16u);
    EXPECT_EQ(four.neighbors, 2);
    EXPECT_EQ(four.remote_neighbors, 0);
    // Two ranks per node: slab 0 has slab 1 beside it, and slab 3, on the other node, across the seam
    const PartSize nodes = largest_part(block, slabs(4), 4, 1, keys, 2);
    EXPECT_EQ(nodes.remote_neighbors, 1);
    EXPECT_EQ(nodes.halo_remote, 8u);
}

TEST(LargestPart, HaloLayersOfNodeNeighbors) {
    // 8 x 8 quads cut at x = 1/2: each half has 32 cells, a first halo layer of
    // the 8 cells across the cut (node neighbors) and a second of 8 more
    if (N_DIM != 2) GTEST_SKIP() << "2D block";
    const MeshBlock block = cartesian_2d_block(8, 8, 1.0, 1.0, MeshType::CARTESIAN, 0, 1);
    std::vector<int> owner(block.n_cells());
    for (uint64_t c = 0; c < block.n_cells(); c++) {
        double x = 0.0;
        for (uint64_t k = block.cell_offsets[c]; k < block.cell_offsets[c + 1]; k++) {
            x += block.node_coords[block.cell_nodes[k] - block.first_node][0];
        }
        owner[c] = x / double(block.cell_offsets[c + 1] - block.cell_offsets[c]) < 0.5 ? 0 : 1;
    }
    EXPECT_EQ(largest_part(block, owner, 2, 1).owned, 32u);
    EXPECT_EQ(largest_part(block, owner, 2, 1).halo, 8u);
    EXPECT_EQ(largest_part(block, owner, 2, 2).halo, 16u);
}

TEST(MemoryTracker, CountsLiveAllocationsAndThePeak) {
    memory::Tracker tracker;
    const bool device = !Kokkos::SpaceAccessibility<Kokkos::HostSpace,
                                                    Kokkos::DefaultExecutionSpace::memory_space>::accessible;
    auto usage = [&] { return device ? tracker.device() : tracker.host(); };
    {
        Kokkos::View<double *> a("a", 1000);
        EXPECT_GE(usage().current, 8000u);
        {
            Kokkos::View<double *> b("b", 3000);
            EXPECT_GE(usage().current, 32000u);
        }
        EXPECT_LT(usage().current, 32000u);
    }
    EXPECT_EQ(usage().current, 0u);
    EXPECT_GE(usage().peak, 32000u);
    EXPECT_EQ(tracker.unclassified(), (std::vector<std::string>{"a", "b"}));
    Kokkos::View<double *> c("conservatives", 500);
    tracker.reset_peak();
    EXPECT_EQ(usage().peak, usage().current);
    EXPECT_GE(usage().at_peak[size_t(memory::Category::STATE)], 4000u);
}

TEST(SetupMemory, NothingOnlyTheSetupReadsSurvivesIt) {
    const bool device = !Kokkos::SpaceAccessibility<Kokkos::HostSpace,
                                                    Kokkos::DefaultExecutionSpace::memory_space>::accessible;
    const std::string ball = N_DIM == 2 ? "{type = \"disk\", center = [1.0, 0.5], radius = 0.3}"
                                        : "{type = \"sphere\", center = [1.0, 0.5, 0.125], radius = 0.3}";
    const std::string source = "[[sources]]\nrhoE = \"1.0 + x\"\nregion = " + ball + "\n";
    // Setup scratch of the initial state, the TENO tables and the mesh: what the run would hold from setup
    const std::vector<std::string> setup = {"init_", "teno_setup_", "teno_batch_", "teno_boxes"};
    const std::vector<std::string> mesh_device = {"node_coords", "nodes_of_cell", "offsets_nodes_of_cell",
                                                  "nodes_of_face", "offsets_nodes_of_face", "zone_"};
    const std::vector<std::string> mesh_host = {"cells_of_cell_mirror", "offsets_cells_of_cell_mirror",
                                                "cells_of_cell_shift_mirror"};
    // Host builds share the mesh's device views with the host copies that output reads
    auto survivors = [&](const std::string & reconstruction, const bool mesh) {
        memory::Tracker tracker;
        Solver solver;
        solver.init(parse_input_string(box("1.0 + 0.1 * x", "n_steps = 1\ncfl = 0.5\n", source + reconstruction)));
        std::vector<std::string> held;
        auto find = [&](const bool space, const std::vector<std::string> & prefixes) {
            for (const auto & [label, bytes] : tracker.live(space)) {
                for (const std::string & prefix : prefixes) {
                    if (bytes > 0 && label.rfind(prefix, 0) == 0) held.push_back(label);
                }
            }
        };
        find(true, setup);
        find(false, setup);
        if (mesh && device) {
            find(true, mesh_device);
            find(false, mesh_host);
        }
        return held;
    };
    EXPECT_EQ(survivors("[numerics.face_reconstruction]\ntype = \"TENO\"\norder = 5\n", false),
              std::vector<std::string>());
    EXPECT_EQ(survivors("[numerics.face_reconstruction]\ntype = \"MUSCL\"\n", true), std::vector<std::string>());
}

TEST(CheckRegions, ListsEveryRegionWithItsDimensionMeasureAndCells) {
    // The box is 2 x 1 (x 0.25): its regions, a probe's ball and the ball's surface
    const std::string ball = N_DIM == 2 ? "{type = \"disk\", center = [0.5, 0.5], radius = 0.3"
                                        : "{type = \"sphere\", center = [0.5, 0.5, 0.125], radius = 0.1";
    const std::string extra = "[regions]\nball = " + ball + "}\n[[probes]]\nname = \"in\"\nfields = [\"P\"]\n"
                              "region = \"ball\"\n[[probes]]\nname = \"on\"\nfields = [\"P\"]\nregion = " + ball +
                              ", filled = false}\n";
    auto report = [&](const bool distributed) {
        Solver solver;
        solver.set_distributed(distributed);
        return solver.check(parse_input_string(box("1.0", "t_stop = 0.5\ncfl = 0.8\n", extra)), CheckOptions{});
    };
    const CheckReport r = report(true);
    ASSERT_TRUE(r.ok()) << (first_error(r));
    std::map<std::string, CheckRegion> regions;
    for (const CheckRegion & g : r.regions) regions[g.name] = g;
    const CheckRegion & domain = regions.at("domain");
    EXPECT_TRUE(domain.of_mesh);
    EXPECT_EQ(domain.dimension, N_DIM);
    EXPECT_DOUBLE_EQ(domain.measure, N_DIM == 2 ? 2.0 : 0.5);
    EXPECT_EQ(domain.cells, N_DIM == 2 ? 128u : 256u);
    const CheckRegion & left = regions.at("left");
    EXPECT_EQ(left.dimension, N_DIM - 1);
    EXPECT_DOUBLE_EQ(left.measure, N_DIM == 2 ? 1.0 : 0.25);
    EXPECT_EQ(left.cells, N_DIM == 2 ? 8u : 16u);
    EXPECT_EQ(regions.at("ball").dimension, N_DIM);
    EXPECT_FALSE(regions.at("ball").of_mesh);
    const CheckRegion & on = regions.at("probes[name = \"on\"].region");
    EXPECT_EQ(on.dimension, N_DIM - 1);
    const double sphere = N_DIM == 2 ? 2.0 * std::numbers::pi * 0.3 : 4.0 * std::numbers::pi * 0.01;
    EXPECT_NEAR(on.measure, sphere, 1e-6 * sphere);
    EXPECT_TRUE(on.exact);
    // The same on one rank as on several
    const CheckReport serial = report(false);
    ASSERT_EQ(serial.regions.size(), r.regions.size());
    for (size_t i = 0; i < r.regions.size(); i++) {
        EXPECT_EQ(serial.regions[i].name, r.regions[i].name);
        EXPECT_EQ(serial.regions[i].cells, r.regions[i].cells);
        EXPECT_DOUBLE_EQ(serial.regions[i].measure, r.regions[i].measure);
    }
}

TEST(CheckRegions, RegionsOfTheSolutionAreMeasuredOnTheInitialSolution) {
    // u = (x, 0) on the 2 x 1 box (x 0.25), first order: MACH = x / sqrt(1.4) and Q = -1/2, so both regions
    // are x < 0.55, across five of the 16 columns of cells, and the isosurface the line (plane) x = 0.55;
    // MACH within the cell averages' pressure, rho E averaged with the kinetic energy of the linear u
    const std::string extra = "[regions]\nslow = {type = \"where\", condition = \"MACH * sqrt(1.4) < 0.55\"}\n"
                              "strained = {type = \"where\", condition = \"Q_CRITERION * x > -0.275\"}\n"
                              "level = {type = \"isosurface\", field = \"MACH\", value = 0.46483484010068415}\n";
    std::string probes;
    for (const char * name : {"slow", "strained", "level"}) {
        probes += std::string("[[probes]]\nname = \"") + name + "\"\nfields = [\"P\"]\nregion = \"" + name + "\"\n";
    }
    auto report = [&](const bool distributed) {
        Solver solver;
        solver.set_distributed(distributed);
        return solver.check(parse_input_string(box("x", "t_stop = 0.5\ncfl = 0.8\n", extra + probes)), CheckOptions{});
    };
    const CheckReport r = report(true);
    ASSERT_TRUE(r.ok()) << (first_error(r));
    std::map<std::string, CheckRegion> regions;
    for (const CheckRegion & g : r.regions) regions[g.name] = g;
    const double depth = N_DIM == 2 ? 1.0 : 0.25;
    for (const char * name : {"slow", "strained"}) {
        EXPECT_TRUE(regions.at(name).solution) << name;
        EXPECT_NEAR(regions.at(name).measure, 0.55 * depth, (name == std::string("slow") ? 2e-4 : 1e-12) * depth) << name;
        EXPECT_EQ(regions.at(name).cells, N_DIM == 2 ? 40u : 80u) << name;
    }
    EXPECT_NEAR(regions.at("level").measure, depth, 1e-12);
    EXPECT_EQ(regions.at("level").cells, N_DIM == 2 ? 8u : 16u);
    const CheckReport serial = report(false);
    ASSERT_EQ(serial.regions.size(), r.regions.size());
    for (size_t i = 0; i < r.regions.size(); i++) {
        EXPECT_EQ(serial.regions[i].cells, r.regions[i].cells) << r.regions[i].name;
        EXPECT_DOUBLE_EQ(serial.regions[i].measure, r.regions[i].measure) << r.regions[i].name;
    }
}

TEST(CheckRegions, ARegionOutsideTheDomainIsAnErrorWithItsExtent) {
    const std::string far = N_DIM == 2 ? "{type = \"rectangle\", center = [5, 5], size = [1, 2]}"
                                       : "{type = \"box\", center = [5, 5, 5], size = [1, 2, 1]}";
    const CheckReport r = check(box("1.0", "t_stop = 0.5\ncfl = 0.8\n",
                                    "[[sponges]]\nstrength = 1.0\nregion = " + far + "\nu = " + U_ZERO +
                                        "\np = 1.0\nT = 1.0\n"));
    EXPECT_TRUE(mentions(r.errors(), "region sponges[0].region lies outside the domain: it spans (4.5, 4"))
        << (first_error(r));
}

TEST(CheckRegions, RegionsFromSurfaceFilesReportTheirBoxAndWarnOfLikelyUnitErrors) {
    // A box 0.4 m wide in the 2 x 1 domain (3D: 2 x 1 x 0.25): in 2D across z = 0, which its section is
    const auto box_stl = [](const double scale) {
        const double z0 = N_DIM == 3 ? 0.05 : -0.1, z1 = N_DIM == 3 ? 0.2 : 0.1;
        const double lo[3] = {0.8 * scale, 0.3 * scale, z0 * scale}, hi[3] = {1.2 * scale, 0.7 * scale, z1 * scale};
        const int faces[6][4] = {{0, 2, 3, 1}, {4, 5, 7, 6}, {0, 1, 5, 4}, {2, 6, 7, 3}, {0, 4, 6, 2}, {1, 3, 7, 5}};
        std::ostringstream s;
        s << "solid box\n";
        for (const auto & f : faces) {
            for (const int t : {0, 1}) {
                s << "facet normal 0 0 0\nouter loop\n";
                for (const int c : {f[0], f[1 + t], f[2 + t]}) {
                    s << "vertex " << ((c & 1) ? hi[0] : lo[0]) << " " << ((c & 2) ? hi[1] : lo[1]) << " "
                      << ((c & 4) ? hi[2] : lo[2]) << "\n";
                }
                s << "endloop\nendfacet\n";
            }
        }
        return s.str() + "endsolid box\n";
    };
    const std::string m = write_temp_shared("check_box_m.stl", box_stl(1.0));
    const std::string mm = write_temp_shared("check_box_mm.stl", box_stl(1000.0));
    const auto run = [](const std::string & region) {
        return check(box("1.0", "t_stop = 0.5\ncfl = 0.8\n",
                         "[[sponges]]\nstrength = 1.0\nregion = " + region + "\nu = " + U_ZERO + "\np = 1.0\nT = 1.0\n"));
    };
    const CheckReport placed = run("{type = \"stl\", file = \"" + m + "\", units = \"m\"}");
    ASSERT_TRUE(placed.ok()) << first_error(placed);
    EXPECT_FALSE(mentions(placed.warnings(), "region sponges[0].region"));
    const CheckRegion & g = placed.regions.back();
    ASSERT_TRUE(g.from_file);
    EXPECT_NEAR(g.box[0][0], 0.8, 1e-15);
    EXPECT_NEAR(g.box[1][1], 0.7, 1e-15);
    EXPECT_NEAR(g.own_measure, N_DIM == 3 ? 0.4 * 0.4 * 0.15 : 0.4 * 0.4, 1e-15);
    EXPECT_NE(check_text(placed, false).find("Regions from surface files"), std::string::npos);
    // Millimeters read as meters: 1000 times larger than it should be
    const CheckReport wrong = run("{type = \"stl\", file = \"" + mm + "\", units = \"m\"}");
    EXPECT_TRUE(mentions(wrong.warnings(), "times larger, which is likely a unit error")) << first_error(wrong);
    EXPECT_FALSE(mentions(run("{type = \"stl\", file = \"" + mm + "\", units = \"mm\"}").warnings(), "region sponges[0].region"));
    const CheckReport out = run("{type = \"stl\", file = \"" + m + "\", units = \"m\", translate = [1, 0, 0]}");
    EXPECT_TRUE(mentions(out.warnings(), "region sponges[0].region spans (1.8, 0.3")) << first_error(out);
    EXPECT_TRUE(mentions(out.warnings(), "its part outside the domain is left out"));
}

namespace {

std::string read_file(const std::filesystem::path & path) {
    std::ifstream file(path);
    return std::string((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
}

/** @brief A box with an inlet, an outlet and walls, a named region, a line and a point probe, and one on a curve. */
std::string view_case() {
    const std::string two = N_DIM == 2 ? "" : ", 0.125";
    const std::string surface = N_DIM == 2 ? "{type = \"circle\", center = [1, 0.5], radius = 0.25}"
                                           : "{type = \"disk\", center = [1, 0.5, 0.125], normal = [1, 0, 0], radius = 0.1}";
    const std::string heater = N_DIM == 2 ? "{type = \"disk\", center = [0.5, 0.5], radius = 0.2}"
                                          : "{type = \"sphere\", center = [0.5, 0.5, 0.125], radius = 0.1}";
    std::string zones = N_DIM == 2 ? "" : "[[boundaries]]\nname = \"back\"\ntype = \"symmetry\"\n"
                                          "[[boundaries]]\nname = \"front\"\ntype = \"symmetry\"\n";
    zones += "[[boundaries]]\nname = \"bottom\"\ntype = \"wall_isothermal\"\nT = 1.2\n"
             "[[boundaries]]\nname = \"top\"\ntype = \"wall_adiabatic\"\n[regions]\nheater = " + heater + "\n"
             "[[sources]]\nregion = \"heater\"\nrhoE = 1.0\n"
             "[[probes]]\nname = \"s\"\nfields = [\"P\"]\nregion = " + surface + "\n"
             "[[probes]]\nname = \"wake\"\nfields = [\"P\"]\nstart = [1.5, 0.1" + two + "]\nend = [1.5, 0.9" + two + "]\n"
             "n_points = 5\n[[probes]]\nname = \"tap\"\nfields = [\"P\"]\npoint = [0.25, 0.75" + two + "]\n";
    std::string input = box("1.0", "t_stop = 0.5\ncfl = 0.8\n", zones, {"none"});
    const std::string none = "[[boundaries]]\nname = \"none\"\ntype = \"symmetry\"\n";
    input.replace(input.find(none), none.size(),
                  "[[boundaries]]\nname = \"left\"\ntype = \"inlet_state\"\nu = [1.0, 0.0" + std::string(N_DIM == 3 ? ", 0.0" : "") +
                      "]\np = 1.0\nT = 1.0\n[[boundaries]]\nname = \"right\"\ntype = \"outlet_pressure\"\np = 1.0\n");
    return input;
}

} // namespace

TEST(CheckRegions, TheCaseViewHoldsEveryRegionZoneAndProbeAndLabelsThem) {
    const std::filesystem::path dir = scratch_dir() / "mallard_check_view";
    if (comm::is_root()) std::filesystem::remove_all(dir);
    comm::barrier();
    CheckOptions options;
    options.view_dir = dir.string();
    const CheckReport r = check(view_case(), options);
    ASSERT_TRUE(r.ok()) << (first_error(r));
    ASSERT_EQ(r.view_images.size(), 2u);
    comm::barrier();
    if (!comm::is_root()) return;
    std::vector<std::string> blocks = {"domain", "left", "right", "bottom", "top", "heater",
                                       "probes[name = \"s\"].region", "probes[name = \"wake\"]", "probes[name = \"tap\"]"};
    if (N_DIM == 3) blocks.insert(blocks.end(), {"back", "front"});
#ifdef Mallard_HAS_HDF5
    EXPECT_EQ(r.view_file, (dir / "case.vtkhdf").string());
    const auto datasets = h5_all_datasets(r.view_file);
    for (const std::string & block : blocks) EXPECT_TRUE(datasets.count("VTKHDF/" + block + "/Connectivity")) << block;
    EXPECT_TRUE(datasets.count("VTKHDF/probes[name = \"s\"].region/CellData/NORMAL"));
#else
    EXPECT_EQ(r.view_file, (dir / "case.vtm").string());
    const std::string vtm = read_file(r.view_file);
    for (const std::string & block : blocks) {
        EXPECT_NE(vtm.find("name=\"" + case_image::xml_text(block) + "\""), std::string::npos) << block;
    }
#endif
    // Every block but the mesh labeled in both images; the zones with their conditions and values in units
    for (const std::string & image : r.view_images) {
        const std::string svg = read_file(image);
        for (size_t k = 1; k < blocks.size(); k++) {
            EXPECT_NE(svg.find(">" + case_image::xml_text(blocks[k])), std::string::npos) << blocks[k] << " in " << image;
        }
        EXPECT_NE(svg.find(">left: inlet_state, T = 1.0 K, p = 1.0 Pa, u = [1.0, 0.0"), std::string::npos) << image;
        EXPECT_NE(svg.find(">bottom: wall_isothermal, T = 1.2 K<"), std::string::npos) << image;
        EXPECT_NE(svg.find(">right: outlet_pressure, p = 1.0 Pa<"), std::string::npos) << image;
    }
}

#ifndef Mallard_HAS_HDF5
TEST(CaseView, BlockFilesHaveDistinctNamesWindowsAccepts) {
    const std::vector<std::string> names = {"inlet", "Inlet", "probes[name = \"wake\"]", "a:b", "a_b", "a/b",
                                            "con", "Aux.region", "x<y>z|w?*\\v", "trailing. "};
    std::vector<case_view::Block> blocks;
    for (const std::string & name : names) {
        case_view::Block b;
        b.name = name;
        b.add_cell(case_view::VERTEX, std::vector<std::array<double, 3>>{{0.0, 0.0, 0.0}});
        blocks.push_back(b);
    }
    const std::filesystem::path dir = scratch_dir() / "mallard_case_view_names";
    if (comm::is_root()) std::filesystem::remove_all(dir);
    comm::barrier();
    const std::string vtm = case_view::write((dir / "case.vtkhdf").string(), blocks);
    comm::barrier();
    if (!comm::is_root()) return;
    const std::set<std::string> devices = {"CON",  "PRN",  "AUX",  "NUL",  "COM1", "COM2", "COM3", "COM4",
                                           "COM5", "COM6", "COM7", "COM8", "COM9", "LPT1", "LPT2", "LPT3",
                                           "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9"};
    std::set<std::string> seen;
    for (const auto & entry : std::filesystem::directory_iterator(dir / "case_blocks")) {
        const std::string file = entry.path().filename().string();
        EXPECT_EQ(file.find_first_of("<>:\"/\\|?*"), std::string::npos) << file;
        EXPECT_TRUE(std::none_of(file.begin(), file.end(), [](char c) { return static_cast<unsigned char>(c) < 0x20; }));
        EXPECT_NE(file.back(), '.') << file;
        EXPECT_NE(file.back(), ' ') << file;
        std::string device = file.substr(0, file.find('.'));
        while (!device.empty() && device.back() == ' ') device.pop_back();
        std::transform(device.begin(), device.end(), device.begin(), [](char c) { return char(std::toupper(c)); });
        EXPECT_FALSE(devices.count(device)) << file;
        std::string folded = file;
        std::transform(folded.begin(), folded.end(), folded.begin(), [](char c) { return char(std::tolower(c)); });
        EXPECT_TRUE(seen.insert(folded).second) << file;
    }
    EXPECT_EQ(seen.size(), names.size());
    // Readers follow file= to every block, which keeps its name; names Windows accepts are the files'
    const std::string text = read_file(vtm);
    for (const std::string & name : names) {
        const std::string tag = "name=\"" + case_image::xml_text(name) + "\" file=\"";
        const size_t at = text.find(tag);
        ASSERT_NE(at, std::string::npos) << name;
        const std::string file = text.substr(at + tag.size(), text.find('"', at + tag.size()) - at - tag.size());
        EXPECT_TRUE(std::filesystem::exists(dir / file)) << name;
        if (name == "inlet" || name == "a_b") {
            EXPECT_EQ(file, "case_blocks/" + name + ".vtu");
        }
    }
}
#endif
namespace {

/** @brief view_case with a snapshot region and a sponge, whose blocks need their elements found by prefix and index. */
std::string view_case_with_elements() {
    const std::string box_region = N_DIM == 2 ? "{type = \"rectangle\", center = [1.5, 0.5], size = [0.2, 0.2]}"
                                              : "{type = \"box\", center = [1.5, 0.5, 0.125], size = [0.2, 0.2, 0.1]}";
    return view_case() + "[[write_data]]\nprefix = \"out/near_wake\"\nformat = \"vtu\"\nfields = [\"P\"]\ninterval = 5\nregion = " +
           box_region + "\n[[sponges]]\nstrength = 1.0\nregion = " + box_region + "\nu = " + U_ZERO +
           "\np = 1.0\nT = 1.0\n";
}

const case_view::BlockInfo * find_block(const std::vector<case_view::BlockInfo> & blocks, const std::string & name) {
    for (const case_view::BlockInfo & b : blocks) {
        if (b.name == name) return &b;
    }
    return nullptr;
}

} // namespace

TEST(CheckRegions, CaseViewBlocksCarryTheirKindKeyElementAndZone) {
    const std::filesystem::path dir = scratch_dir() / "mallard_check_view_metadata";
    if (comm::is_root()) std::filesystem::remove_all(dir);
    comm::barrier();
    CheckOptions options;
    options.view_dir = dir.string();
    const CheckReport r = check(view_case_with_elements(), options);
    ASSERT_TRUE(r.ok()) << first_error(r);
    struct Expected {
        std::string name, kind, key, element;
        int64_t index;
        std::string zone;
    };
    const int64_t bottom = N_DIM == 3 ? 4 : 2;  // left, right, (back, front,) bottom, top
    const std::string wake = "write_data[prefix = \"out/near_wake\"]";
    const std::vector<Expected> expected = {
        {"domain", "mesh", "", "", -1, ""},
        {"left", "boundary", "boundaries[name = \"left\"]", "boundaries[name = \"left\"]", 0, "left"},
        {"bottom", "boundary", "boundaries[name = \"bottom\"]", "boundaries[name = \"bottom\"]", bottom, "bottom"},
        {"heater", "region", "regions.heater", "regions.heater", -1, ""},
        {"probes[name = \"s\"].region", "probe", "probes[name = \"s\"].region", "probes[name = \"s\"]", 0, ""},
        {"probes[name = \"wake\"]", "probe", "probes[name = \"wake\"]", "probes[name = \"wake\"]", 1, ""},
        {"probes[name = \"tap\"]", "probe", "probes[name = \"tap\"]", "probes[name = \"tap\"]", 2, ""},
        // The block's name has no slashes; its key is the input's
        {"write_data[prefix = \"out_near_wake\"].region", "snapshot", wake + ".region", wake, 0, ""},
        {"sponges[0].region", "region", "sponges[0].region", "sponges[0]", 0, ""},
    };
    for (const Expected & e : expected) {
        const case_view::BlockInfo * b = find_block(r.view_blocks, e.name);
        ASSERT_NE(b, nullptr) << e.name;
        EXPECT_EQ(case_view::kind_name(b->kind), e.kind) << e.name;
        EXPECT_EQ(b->key, e.key) << e.name;
        EXPECT_EQ(b->element, e.element) << e.name;
        EXPECT_EQ(b->index, e.index) << e.name;
        EXPECT_EQ(b->zone, e.zone) << e.name;
        EXPECT_GT(b->cells, 0u) << e.name;
    }

    const json::Value report = json::parse(check_json(r));
    const json::Value * view = report.find("view");
    ASSERT_NE(view, nullptr);
    EXPECT_EQ(view->find("schema")->string, interfaces::CASE_VIEW.name);
    EXPECT_EQ(view->find("version")->number, interfaces::CASE_VIEW.version);
    EXPECT_FALSE(view->find("geometry_only")->boolean);
    EXPECT_EQ(view->find("files")->array.size(), 3u);
    ASSERT_EQ(view->find("blocks")->array.size(), r.view_blocks.size());
    for (const json::Value & b : view->find("blocks")->array) {
        if (b.find("key")->string != wake + ".region") continue;
        EXPECT_EQ(b.find("kind")->string, "snapshot");
        EXPECT_EQ(b.find("element")->string, wake);
        EXPECT_EQ(b.find("index")->number, 0.0);
        EXPECT_EQ(b.find("zone")->type, json::Value::Type::NUL);
    }

    // Each block's metadata as its field data, in the ParaView file
    comm::barrier();
    if (!comm::is_root()) return;
    const std::string block = "probes[name = \"s\"].region";
#ifdef Mallard_HAS_HDF5
    const auto datasets = h5_all_datasets(r.view_file);
    auto text = [&](const std::string & name) {
        const std::vector<char> & bytes = datasets.at("VTKHDF/" + block + "/FieldData/" + name);
        return std::string(bytes.begin(), std::find(bytes.begin(), bytes.end(), '\0'));
    };
    EXPECT_EQ(text("kind"), "probe");
    EXPECT_EQ(text("key"), block);
    EXPECT_EQ(text("element"), "probes[name = \"s\"]");
    EXPECT_TRUE(datasets.count("VTKHDF/" + block + "/FieldData/element_index"));
    EXPECT_TRUE(datasets.count("VTKHDF/" + block + "/FieldData/metadata_version"));
#else
    const std::string vtu = read_file(dir / "case_blocks" / "probes[name = _s_].region.vtu");  // Windows-safe file name
    auto bytes = [](const std::string & s) {
        std::string out;
        for (const char ch : s) out += std::to_string(int(static_cast<unsigned char>(ch))) + " ";
        return out + "0";
    };
    EXPECT_NE(vtu.find("Name=\"kind\" NumberOfTuples=\"1\" format=\"ascii\">\n" + bytes("probe")), std::string::npos);
    EXPECT_NE(vtu.find("Name=\"element\" NumberOfTuples=\"1\" format=\"ascii\">\n" + bytes("probes[name = \"s\"]")),
              std::string::npos);
    EXPECT_NE(vtu.find("Name=\"element_index\" NumberOfTuples=\"1\" format=\"ascii\">\n0\n"), std::string::npos);
#endif
}

TEST(CheckRegions, AGeometryOnlyViewDrawsWhatTheWholeCheckDrawsWithoutTheInitialState) {
    const std::filesystem::path full_dir = scratch_dir() / "mallard_check_view_full";
    const std::filesystem::path geometry_dir = scratch_dir() / "mallard_check_view_geometry";
    if (comm::is_root()) {
        std::filesystem::remove_all(full_dir);
        std::filesystem::remove_all(geometry_dir);
    }
    comm::barrier();
    // TENO's stencils and an initial state from a restart file that is not there yet: neither is geometry
    std::string input = view_case_with_elements();
    const std::string first_order = "[numerics.face_reconstruction]\ntype = \"FO\"\n";
    input.replace(input.find(first_order), first_order.size(), "[numerics.face_reconstruction]\ntype = \"TENO\"\n");
    std::string missing_restart = input;
    const std::string analytical = "[initialize]\ntype = \"analytical\"\n";
    missing_restart.replace(missing_restart.find(analytical), analytical.size(),
                            "[initialize]\ntype = \"restart\"\nfile = \"" +
                                (scratch_dir() / "mallard_no_such.restart").string() + "\"\n");
    CheckOptions full;
    full.view_dir = full_dir.string();
    const CheckReport whole = check(input, full);
    ASSERT_TRUE(whole.ok()) << first_error(whole);
    EXPECT_FALSE(check(missing_restart).setup_done);
    CheckOptions geometry;
    geometry.view_dir = geometry_dir.string();
    geometry.geometry_only = true;
    const CheckReport g = check(missing_restart, geometry);
    ASSERT_TRUE(g.ok()) << first_error(g);
    EXPECT_TRUE(g.geometry_only);
    EXPECT_EQ(g.dt, 0.0);

    ASSERT_EQ(g.view_blocks.size(), whole.view_blocks.size());
    for (size_t i = 0; i < g.view_blocks.size(); i++) {
        const case_view::BlockInfo & a = whole.view_blocks[i], & b = g.view_blocks[i];
        EXPECT_EQ(b.name, a.name);
        EXPECT_EQ(b.kind, a.kind) << a.name;
        EXPECT_EQ(b.key, a.key) << a.name;
        EXPECT_EQ(b.element, a.element) << a.name;
        EXPECT_EQ(b.index, a.index) << a.name;
        EXPECT_EQ(b.cells, a.cells) << a.name;
    }
    ASSERT_EQ(g.regions.size(), whole.regions.size());
    for (size_t i = 0; i < g.regions.size(); i++) {
        EXPECT_EQ(g.regions[i].name, whole.regions[i].name);
        EXPECT_EQ(g.regions[i].cells, whole.regions[i].cells) << whole.regions[i].name;
        EXPECT_EQ(g.regions[i].measure, whole.regions[i].measure) << whole.regions[i].name;
    }
    EXPECT_TRUE(json::parse(check_json(g))["view"]["geometry_only"].boolean);
    comm::barrier();
    if (!comm::is_root()) return;
#ifdef Mallard_HAS_HDF5
    EXPECT_EQ(h5_all_datasets(g.view_file), h5_all_datasets(whole.view_file));
#else
    for (const auto & entry : std::filesystem::directory_iterator(full_dir / "case_blocks")) {
        EXPECT_EQ(read_file(geometry_dir / "case_blocks" / entry.path().filename()), read_file(entry.path()))
            << entry.path().filename();
    }
#endif
    for (const char * image : {"case-light.svg", "case-dark.svg"}) {
        EXPECT_EQ(read_file(geometry_dir / image), read_file(full_dir / image)) << image;
    }
}

TEST(CaseView, PeriodicFacesAndTheirImagesLieOnThePairsZones) {
    Mesh mesh;
    mesh.init(parse_input_string("[mesh]\ntype = \"cartesian\"\nNx = 4\nNy = 3\nLx = 2.0\nLy = 1.0\n" +
                                 std::string(N_DIM == 3 ? "Nz = 2\nLz = 0.5\n" : "") +
                                 "[[periodic]]\nzones = [\"left\", \"right\"]\n"));
    const MeshView view = mesh_view(mesh, region::MeshRegions(mesh));
    std::vector<const case_view::Block *> periodic;
    for (const case_view::Block & b : view.blocks) {
        if (b.kind == case_view::Kind::PERIODIC) periodic.push_back(&b);
        EXPECT_TRUE(b.name != "left" && b.name != "right") << b.name;
    }
    ASSERT_EQ(periodic.size(), 1u);
    const case_view::Block & b = *periodic[0];
    EXPECT_EQ(b.label, N_DIM == 2 ? "periodic left / right: translation (2, 0) m"
                                  : "periodic left / right: translation (2, 0, 0) m");
    const size_t faces = N_DIM == 2 ? 3 : 6;
    ASSERT_EQ(b.n_cells(), 2 * faces);
    for (size_t c = 0; c < b.n_cells(); c += 2) {
        // The face on one zone, its image on the other
        const double x_face = b.points[size_t(b.connectivity[size_t(b.offsets[c])])][0];
        const double x_image = b.points[size_t(b.connectivity[size_t(b.offsets[c + 1])])][0];
        EXPECT_NEAR(std::abs(x_face - x_image), 2.0, 1e-12);
        EXPECT_EQ(b.fields[0].values[c], 0.0);
        EXPECT_EQ(b.fields[0].values[c + 1], 1.0);
    }
}

// A wall projected onto a circle (3D: a sphere) is drawn on it, not on its faces' chords, in the faces' own order
TEST(CaseView, CurvedWallsLieOnTheirShapes) {
    const std::string shapes = N_DIM == 2 ? "[[mesh.curved]]\nzone = \"inner\"\ntype = \"circle\"\ncenter = [0.0, 0.0]\nradius = 1.0\n"
                                          : "[[mesh.curved]]\nzone = \"inner\"\ntype = \"sphere\"\nfilled = false\n"
                                            "center = [0.0, 0.0, 0.0]\nradius = 1.0\n";
    std::vector<std::string> files;
#if N_DIM == 2
    files.push_back(write_temp("case_view_annulus.msh", annulus_gmsh(2, 12)));
#else
    for (const bool prisms : {false, true}) {
        files.push_back(write_temp(prisms ? "case_view_shell_prisms.msh" : "case_view_shell.msh", shell_gmsh(2, 1, prisms, false)));
    }
#endif
    for (const std::string & file : files) {
        auto inner = [&](Mesh & mesh, const bool curved) {
            const std::string input = "[mesh]\nfilename = \"" + file + "\"\n";
            mesh.init(parse_input_string(input));
            if (curved) mesh.apply_curved(curved::surfaces_of_mesh(mesh, parse_input_string(input + shapes)));
            mesh.copy_host_to_device();
            for (case_view::Block & b : mesh_view(mesh, region::MeshRegions(mesh)).blocks) {
                if (b.name == "inner") return b;
            }
            return case_view::Block{};
        };
        Mesh straight_mesh, curved_mesh;
        const case_view::Block straight = inner(straight_mesh, false), curved = inner(curved_mesh, true);
        ASSERT_GT(straight.n_cells(), 0u) << file;
        ASSERT_EQ(curved.n_cells(), straight.n_cells()) << file;
        ASSERT_EQ(curved.fields.size(), straight.fields.size());
        for (size_t f = 0; f < curved.fields.size(); f++) EXPECT_EQ(curved.fields[f].values.size(), straight.fields[f].values.size());
        for (size_t c = 0; c < curved.n_cells(); c++) {
            const int64_t n = straight.offsets[c + 1] - straight.offsets[c], m = curved.offsets[c + 1] - curved.offsets[c];
            ASSERT_GT(m, 2 * n) << "cell " << c << " of " << file;
            // On the shape to the round-off of the rtype nodes its faces are fitted to
            const double tol = std::max(1e-9, 4.0 * double(std::numeric_limits<rtype>::epsilon()));
            for (int64_t k = 0; k < m; k++) {
                const auto & x = curved.points[size_t(curved.connectivity[size_t(curved.offsets[c] + k)])];
                EXPECT_NEAR(std::hypot(x[0], x[1], x[2]), 1.0, tol) << "cell " << c << " of " << file;
            }
            // The corners where the straight face has them: every (m - 1) / (n - 1)-th point in 2D, m / n-th in 3D
            const int64_t step = N_DIM == 2 ? (m - 1) / (n - 1) : m / n;
            for (int64_t k = 0; k < n; k++) {
                const auto & a = straight.points[size_t(straight.connectivity[size_t(straight.offsets[c] + k)])];
                const auto & b = curved.points[size_t(curved.connectivity[size_t(curved.offsets[c] + k * step)])];
                for (size_t i = 0; i < 3; i++) EXPECT_NEAR(a[i], b[i], 1e-12) << "corner " << k << " of cell " << c;
            }
        }
    }
}

namespace {

/** @brief The titled groups of an SVG image (each block, legend entry, scale bar and extent): title -> contents. */
std::vector<std::pair<std::string, std::string>> svg_groups(const std::string & svg) {
    std::vector<std::pair<std::string, std::string>> out;
    for (size_t at = svg.find("<g"); at != std::string::npos; at = svg.find("<g", at + 1)) {
        const size_t open = svg.find("<title>", at), end = svg.find("</g>", at);
        if (open == std::string::npos || end == std::string::npos || open > end) continue;
        const size_t close = svg.find("</title>", open);
        out.emplace_back(svg.substr(open + 7, close - open - 7), svg.substr(at, end - at));
    }
    return out;
}

std::string group(const std::vector<std::pair<std::string, std::string>> & groups, const std::string & prefix) {
    for (const auto & [title, body] : groups) {
        if (title.starts_with(prefix)) return body;
    }
    return "";
}

/** @brief The first stroke color in a group. */
std::string stroke(const std::string & body) {
    const size_t at = body.find("stroke=\"");
    return at == std::string::npos ? "" : body.substr(at + 8, body.find('"', at + 8) - at - 8);
}

/** @brief The numbers of the k-th path of a group: x0 y0 x1 y1 ... */
std::vector<double> path_numbers(const std::string & body, const size_t k = 0) {
    size_t at = body.find("<path d=\"");
    for (size_t i = 0; i < k && at != std::string::npos; i++) at = body.find("<path d=\"", at + 1);
    std::vector<double> out;
    if (at == std::string::npos) return out;
    std::string d = body.substr(at + 9, body.find('"', at + 9) - at - 9);
    for (char & c : d) {
        if (c == 'M' || c == 'L' || c == 'Z') c = ' ';
    }
    std::istringstream in(d);
    for (double v; in >> v;) out.push_back(v);
    return out;
}

} // namespace

// What the images must show, whatever their palette and layout: every block drawn in its condition's legend
// color, a scale bar and an extent drawn to the plot's scale, and a filled region's own boundary
TEST(CaseView, TheImagesDrawEveryBlockInItsLegendColorAndToScale) {
    const std::filesystem::path dir = scratch_dir() / "mallard_check_view_images";
    if (comm::is_root()) std::filesystem::remove_all(dir);
    comm::barrier();
    CheckOptions options;
    options.view_dir = dir.string();
    const CheckReport r = check(view_case(), options);
    ASSERT_TRUE(r.ok()) << (first_error(r));
    comm::barrier();
    if (!comm::is_root()) return;
    std::map<std::string, std::string> wall_color;
    for (const std::string theme : {"light", "dark"}) {
        const auto groups = svg_groups(read_file(dir / ("case-" + theme + ".svg")));
        auto legend = [&](const std::string & name) { return stroke(group(groups, "legend: " + name)); };
        const std::map<std::string, std::string> expected = {
            {"left: ", "inlet"},   {"right: ", "outlet"}, {"bottom: ", "wall"},
            {"top: ", "wall"},     {"heater", "region"},  {"probes[name = \"s\"].region", "probe"},
            {"probes[name = \"wake\"]", "probe"}, {"probes[name = \"tap\"]", "probe"}};
        for (const auto & [block, entry] : expected) {
            const std::string body = group(groups, case_image::xml_text(block));
            ASSERT_FALSE(body.empty()) << block << " is not drawn in the " << theme << " image";
            EXPECT_TRUE(body.find("<path") != std::string::npos || body.find("<circle") != std::string::npos) << block;
            EXPECT_FALSE(legend(entry).empty()) << "no legend entry " << entry;
            const std::string color = block == "probes[name = \"tap\"]" ? body.substr(body.find("fill=\"") + 6, 7)
                                                                          : stroke(body);
            EXPECT_EQ(color, legend(entry)) << block << " in the " << theme << " image";
        }
        EXPECT_NE(legend("wall"), legend("inlet"));
        EXPECT_NE(legend("inlet"), legend("outlet"));
        wall_color[theme] = legend("wall");
        // A scale bar in every view, its length that of its label at the plot's scale
        size_t bars = 0;
        double px_per_m = 0.0;
        for (const auto & [title, body] : groups) {
            if (!title.starts_with("scale bar: ")) continue;
            bars++;
            const double length = std::stod(title.substr(11));
            const std::vector<double> bar = path_numbers(body);
            ASSERT_GE(bar.size(), 4u);
            if (bars == 1) px_per_m = (bar[2] - bar[0]) / length;
        }
        EXPECT_EQ(bars, N_DIM == 2 ? 1u : 4u);
        if constexpr (N_DIM == 2) {
            // The extent's dimension lines: 2 m and 1 m at the scale bar's scale
            const std::string extent = group(groups, "domain extent: 2 m by 1 m");
            const std::vector<double> x = path_numbers(extent, 0), y = path_numbers(extent, 1);
            ASSERT_EQ(x.size(), 4u);
            ASSERT_EQ(y.size(), 4u);
            EXPECT_NEAR(x[2] - x[0], 2.0 * px_per_m, 0.2);
            EXPECT_NEAR(y[1] - y[3], 1.0 * px_per_m, 0.2);
            // The heater, a disk of radius 0.2 about (0.5, 0.5): its boundary, not its cells' outline
            const std::vector<double> heater = path_numbers(group(groups, "heater"));
            ASSERT_GT(heater.size(), 40u);
            for (size_t k = 0; k + 1 < heater.size(); k += 2) {
                const double wx = (heater[k] - x[0]) / px_per_m, wy = (y[1] - heater[k + 1]) / px_per_m;
                EXPECT_NEAR(std::hypot(wx - 0.5, wy - 0.5), 0.2, 2e-3) << "at (" << wx << ", " << wy << ")";
            }
        }
    }
    EXPECT_NE(wall_color["light"], wall_color["dark"]);
}

namespace {

/** @brief Where two images differ, beyond one step of their numbers' last digit (0.1 px), or empty. */
std::string image_difference(const std::string & a, const std::string & b) {
    // Numbers, and colors (#7b3f6e), which are text
    const std::regex number(R"(#[0-9a-fA-F]+|-?[0-9]+(\.[0-9]+)?)");
    auto split = [&](const std::string & s, std::vector<std::string> & text, std::vector<double> & values) {
        size_t at = 0;
        for (auto it = std::sregex_iterator(s.begin(), s.end(), number); it != std::sregex_iterator(); ++it) {
            if (it->str()[0] == '#') continue;
            text.push_back(s.substr(at, size_t(it->position()) - at));
            values.push_back(std::stod(it->str()));
            at = size_t(it->position() + it->length());
        }
        text.push_back(s.substr(at));
    };
    std::vector<std::string> ta, tb;
    std::vector<double> va, vb;
    split(a, ta, va);
    split(b, tb, vb);
    if (va.size() != vb.size()) return std::to_string(va.size()) + " numbers vs " + std::to_string(vb.size());
    for (size_t k = 0; k < ta.size(); k++) {
        if (ta[k] != tb[k]) return "text \"" + ta[k] + "\" vs \"" + tb[k] + "\" after number " + std::to_string(k);
    }
    for (size_t k = 0; k < va.size(); k++) {
        if (std::abs(va[k] - vb[k]) > 0.1 + 1e-9) {
            return "number " + std::to_string(k) + ": " + std::to_string(va[k]) + " vs " + std::to_string(vb[k]) +
                   " after \"" + ta[k] + "\"";
        }
    }
    return "";
}

} // namespace

// The 2D image is the same whatever the order of the cells (the device backends number them otherwise), up to the
// rounding of its numbers. After a deliberate change of the drawing, MALLARD_UPDATE_GOLDEN=1 rewrites the expected
// image (then look at it and review its diff).
TEST(CaseView, The2DImageMatchesTheGoldenImageInAnyCellOrder) {
    if (N_DIM != 2 || sizeof(rtype) != 8 || comm::size() > 1) {
        GTEST_SKIP() << "the golden image is of a serial 2D double-precision check";
    }
    const std::filesystem::path golden =
        std::filesystem::path(source_dir()) / "test" / "data" / "check" / "case_view_2d.svg";
    for (const std::string order : {"input", "hilbert"}) {
        const std::filesystem::path dir = scratch_dir() / ("mallard_check_view_golden_" + order);
        std::filesystem::remove_all(dir);
        CheckOptions options;
        options.view_dir = dir.string();
        std::string input = view_case();
        input.replace(input.find("[mesh]\n"), 7, "[mesh]\ncell_order = \"" + order + "\"\n");
        const CheckReport r = check(input, options);
        ASSERT_TRUE(r.ok()) << (first_error(r));
        const std::string svg = read_file(dir / "case-light.svg");
        if (const char * update = std::getenv("MALLARD_UPDATE_GOLDEN"); update && std::string(update) == "1" && order == "input") {
            std::ofstream(golden) << svg;
        }
        const std::string expected = read_file(golden);
        ASSERT_FALSE(expected.empty()) << golden;
        EXPECT_EQ(image_difference(svg, expected), "")
            << "cell order " << order << ": the image differs from " << golden << "; MALLARD_UPDATE_GOLDEN=1 updates it";
    }
}

namespace {

/**
 * @brief The check of a 2D box with an unused key, a CFL above SSPRK3's limit, a sponge outside the domain and
 *        a probe on a circle, with the numbers that depend on the build or the machine (memory) set by hand.
 */
CheckReport report_case() {
    const std::string far = N_DIM == 2 ? "{type = \"rectangle\", center = [5, 5], size = [1, 2]}"
                                       : "{type = \"box\", center = [5, 5, 5], size = [1, 2, 1]}";
    const std::string ring = N_DIM == 2 ? "{type = \"circle\", center = [1, 0.5], radius = 0.25}"
                                        : "{type = \"disk\", center = [1, 0.5, 0.125], normal = [1, 0, 0], radius = 0.1}";
    const std::string extra = "[[sponges]]\nstrength = 1.0\nregion = " + far + "\nu = " + U_ZERO +
                              "\np = 1.0\nT = 1.0\n[[probes]]\nname = \"ring\"\nfields = [\"P\"]\nregion = " + ring +
                              "\n";
    std::string input = box("1.0", "t_stop = 0.5\ncfl = 1.5\n", extra);
    input.replace(input.find("riemann_solver"), 14, "riemann_solvr");
    CheckOptions options;
    options.input_file = "input.toml";
    options.throughput = 1e6;
    CheckReport r = check(input, options);
    r.device_memory = false;
    r.device_capacity = 0;
    r.outside_kokkos = 0;
    r.sizing_name = "A100-80GB";
    r.sizing_gpu = true;
    r.sizing_memory = 80'000'000'000;
    r.sizing_overhead = 1'600'000'000;
    r.overhead_measured = false;
    r.bytes_per_cell = 547.0;
    r.fixed_bytes = 58'100;
    r.sizing_setup = true;
    r.max_local_cells = 128'683'729;
    r.min_ranks = 1;
    r.min_owned = 128;
    r.min_halo = 0;
    r.min_peak = 1'600'128'100;
    r.min_partitioned = true;
    r.halo_ranks = 0;
    r.setup_bytes.fill(0);
    r.steady_bytes.fill(0);
    r.setup_bytes[size_t(memory::Category::STATE)] = r.steady_bytes[size_t(memory::Category::STATE)] = 27'100;
    r.setup_bytes[size_t(memory::Category::MESH)] = r.steady_bytes[size_t(memory::Category::MESH)] = 42'900;
    r.setup_bytes[size_t(memory::Category::SETUP)] = 58'100;
    r.released_on_devices.fill(0);
    r.released_on_devices[size_t(memory::Category::MESH)] = 4'200;
    r.bytes = r.target_bytes = 70'000;
    r.bytes_peak = r.target_bytes_peak = 128'100;
    // The cost on an A100 by a model of fixed coefficients
    static const cost_model::Scaling scaling{"a100", 1.0e-4, 0.25, 1.0e-5, 1.0e-8, 0.0, 0.0, 40, 6, 0.03, 0.05,
                                             "case a 4.0%, case b 6.0%", "NVIDIA A100-SXM4-80GB, 2026-11-22"};
    r.workload = {"a100", "A100-80GB", 1, 2, "fo", "euler", 0};
    r.scaling = &scaling;
    r.ranks_per_node = 8;
    r.ranks_per_node_basis = "8 GPUs per node";
    r.uncertainty = scaling.held_out_error;
    r.scalings.clear();
    for (const PartSize & part : {PartSize{128, 0, 0, 0, 0}, PartSize{64, 16, 1, 0, 0}, PartSize{32, 24, 3, 0, 0}}) {
        CheckScaling row;
        row.ranks = static_cast<int>(128 / part.owned);
        row.part = part;
        row.step = check_step_seconds(r, part, row.ranks);
        row.efficiency = r.scalings.empty() ? 1.0 : r.scalings[0].step / (row.ranks * row.step);
        row.wall_per_time = row.step / r.dt;
        r.scalings.push_back(row);
    }
    r.efficiency = 1.0;
    r.wall_per_time = r.sizing_wall_per_time = r.scalings[0].wall_per_time;
    return r;
}

} // namespace

// Guards every section, column, unit and status of the text report. After a deliberate change of the report,
// MALLARD_UPDATE_GOLDEN=1 rewrites the expected text (then review its diff).
TEST(CheckReportText, MatchesTheGoldenReport) {
    if (N_DIM != 2 || sizeof(rtype) != 8 || comm::size() > 1) {
        GTEST_SKIP() << "the golden report is of a serial 2D double-precision check";
    }
    const std::string text = check_text(report_case(), false);
    const std::filesystem::path golden =
        std::filesystem::path(source_dir()) / "test" / "data" / "check" / "report_2d.txt";
    if (const char * update = std::getenv("MALLARD_UPDATE_GOLDEN"); update && std::string(update) == "1") {
        std::ofstream(golden) << text;
    }
    std::ifstream file(golden);
    ASSERT_TRUE(file) << golden;
    const std::string expected((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    EXPECT_EQ(text, expected) << "the report differs from " << golden << "; MALLARD_UPDATE_GOLDEN=1 updates it";
}

TEST(ReportTable, KeepsEveryValueOfAUnitsColumnTableBare) {
    using Kind = report::Column::Kind;
    const std::vector<report::Column> header = {"quantity", {"value", Kind::VALUE}, {"units", Kind::UNITS}, "basis"};
    auto table = [&](const std::string & value, const std::string & units) {
        report::Text text(false);
        text.table(header, {{report::Status::NONE, {"wall time", value, units, "on 4 GPUs"}}});
    };
    for (const char * value : {"21.0", "1,024", "-1.5e-06", "-", "none"}) EXPECT_NO_THROW(table(value, "s")) << value;
    for (const char * value : {"21.0 s", "5%", "1.60 GB", "2h 05m", "(1, 2) m"}) {
        EXPECT_THROW(table(value, "s"), std::logic_error) << value;
    }
    EXPECT_THROW(table("21.0", ""), std::logic_error);
    EXPECT_NO_THROW(table("-", ""));
    report::Text text(false);
    EXPECT_THROW(text.table({"quantity", "value", "units"}, {}), std::logic_error);
    EXPECT_THROW(text.quantities({{report::Status::NONE, {"memory per GPU", "80.0 GB", "", "", "A100-80GB"}}}),
                 std::logic_error);
}

TEST(CheckReportText, ColorChangesOnlyTheStyles) {
    const CheckReport r = report_case();
    std::string colored = check_text(r, true);
    EXPECT_NE(colored.find("\033["), std::string::npos);
    for (size_t at = colored.find("\033["); at != std::string::npos; at = colored.find("\033[")) {
        colored.erase(at, colored.find('m', at) + 1 - at);
    }
    EXPECT_EQ(colored, check_text(r, false));
}

TEST(CheckReportJson, ReadsBackTheReportsNumbersAndDiagnostics) {
    const CheckReport r = report_case();
    const json::Value v = json::parse(check_json(r));
    EXPECT_EQ(v["version"].number, 1.0);
    EXPECT_EQ(v["status"].string, "error");
    EXPECT_EQ(v["errors"].number, double(r.errors().size()));
    EXPECT_EQ(v["warnings"].number, double(r.warnings().size()));
    ASSERT_EQ(v["diagnostics"].array.size(), r.diagnostics.size());
    for (size_t i = 0; i < r.diagnostics.size(); i++) {
        const json::Value & d = v["diagnostics"].array[i];
        EXPECT_EQ(d["code"].string, r.diagnostics[i].code);
        EXPECT_EQ(d["message"].string, r.diagnostics[i].message);
        EXPECT_EQ(d["severity"].string, report::status_name(r.diagnostics[i].severity));
        EXPECT_EQ(d["docs"].string, r.diagnostics[i].docs());
    }
    ASSERT_EQ(v["unused_keys"].array.size(), 1u);
    EXPECT_EQ(v["unused_keys"].array[0]["suggestion"].string, "numerics.riemann_solver");
    EXPECT_EQ(v["time_step"]["dt"].number, r.dt);
    EXPECT_EQ(v["time_step"]["cfl"].number, r.cfl);
    EXPECT_EQ(v["time_step"]["cfl_limit"].number, 1.2);
    EXPECT_EQ(v["time_step"]["limiting_cell"].number, double(r.limiting_cell));
    ASSERT_EQ(v["regions"].array.size(), r.regions.size());
    for (size_t i = 0; i < r.regions.size(); i++) {
        EXPECT_EQ(v["regions"].array[i]["name"].string, r.regions[i].name);
        EXPECT_EQ(v["regions"].array[i]["measure"].number, r.regions[i].measure);
        EXPECT_EQ(v["regions"].array[i]["cells"].number, double(r.regions[i].cells));
    }
    ASSERT_FALSE(r.resolution.empty());
    for (const CheckEstimate & e : r.resolution) {
        const json::Value & j = v["resolution"][e.id];
        if (std::isnan(e.value)) {
            EXPECT_TRUE(j["value"].is_null()) << e.id;
        } else {
            EXPECT_EQ(j["value"].number, e.value) << e.id;
        }
        EXPECT_EQ(j["units"].string, e.units) << e.id;
    }
    EXPECT_EQ(v["memory"]["bytes_peak"].number, double(r.bytes_peak));
    EXPECT_EQ(v["memory"]["at_setup_peak"]["setup"].number, 58'100.0);
    EXPECT_EQ(v["cost"]["wall_per_time"].number, r.wall_per_time);
    EXPECT_EQ(v["cost"]["model"]["held_out_error"].number, 0.05);
    ASSERT_EQ(v["cost"]["scaling"].array.size(), r.scalings.size());
    for (size_t i = 0; i < r.scalings.size(); i++) {
        EXPECT_EQ(v["cost"]["scaling"].array[i]["ranks"].number, r.scalings[i].ranks);
        EXPECT_EQ(v["cost"]["scaling"].array[i]["halo"].number, double(r.scalings[i].part.halo));
        EXPECT_EQ(v["cost"]["scaling"].array[i]["efficiency"].number, r.scalings[i].efficiency);
    }
    EXPECT_EQ(v["mesh_quality"]["ASPECT_RATIO"]["max"].number, r.quality[2].max);
}

TEST(CheckReportJson, ASetupThatStopsStillGivesEveryTopLevelKey) {
    std::string input = box();
    input.replace(input.find("Nx = 16"), 7, "Nx = 16.0");
    const json::Value v = json::parse(check_json(check(input)));
    EXPECT_EQ(v["status"].string, "error");
    EXPECT_EQ(v["diagnostics"].array.at(0)["code"].string, diagnostic_code::INPUT);
    for (const char * key : {"time_step", "memory", "sizing", "cost", "mesh_quality"}) {
        EXPECT_TRUE(v[key].is_null()) << key;
    }
}

TEST(Diagnostics, AWarningNamesItsCodeAndTheDocsThatExplainIt) {
    EXPECT_EQ(logging::diagnostic(false, diagnostic_code::CUDA_GRAPH, "steps run kernel by kernel", false),
              "warning W-CUDA-GRAPH: steps run kernel by kernel\n  docs/guide/running.md#w-cuda-graph");
    EXPECT_EQ(logging::diagnostic(true, diagnostic_code::INPUT, "input.toml: line 6", false),
              "error E-INPUT: input.toml: line 6\n  docs/guide/input_files.md#e-input");
    EXPECT_THROW(diagnostic_code::docs("W-NOT-A-CODE"), std::logic_error);
}

TEST(Diagnostics, EveryCodeIsExplainedInTheDocs) {
    if (!std::filesystem::exists(std::filesystem::path(source_dir()) / "docs")) GTEST_SKIP() << "no docs in an install tree";
    for (const auto & [code, page] : diagnostic_code::ALL) {
        std::ifstream file(std::filesystem::path(source_dir()) / page);
        const std::string docs((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        const std::string link = diagnostic_code::docs(code);
        const std::string anchor = link.substr(link.find('#') + 1);
        EXPECT_NE(docs.find("<a id=\"" + anchor + "\"></a>`" + code + "`"), std::string::npos) << code << " in " << page;
    }
}
