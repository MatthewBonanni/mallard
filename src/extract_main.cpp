/**
 * @file extract_main.cpp
 * @brief `mallard post extract`: the probes, regions and snapshots of existing output,
 *        `mallard post derive`: snapshots of derived fields of it, `mallard post average`: its
 *        statistics over snapshots, and `mallard post flame`: the position, thickness and speeds of a
 *        premixed flame in it, all by the run's own code on a case set up from the output's input.
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <unistd.h>

#include <Kokkos_Core.hpp>

#include "chemistry/mechanism.h"
#include "cli.h"
#include "common_io.h"
#include "commands.h"
#include "derived_catalog.h"
#include "distributed_mesh.h"
#include "diagnostic_code.h"
#include "favre_average.h"
#include "field_units.h"
#include "file_format.h"
#include "gated.h"
#include "homogeneous_average.h"
#include "input.h"
#include "input_upgrade.h"
#include "json.h"
#include "log.h"
#include "mesh_block.h"
#include "node_projection.h"
#include "output_reader.h"
#include "parallel/binding.h"
#include "parallel/comm.h"
#include "partition.h"
#include "provenance.h"
#include "region_input.h"
#include "region_motion.h"
#include "remap.h"
#include "solver/solver.h"
#include "surface_decimate.h"

namespace fs = std::filesystem;

namespace {

using logging::count;
using logging::format;
using logging::item;


/** @brief A usage error found after parsing: printed by rank 0 as cli::usage_error does. */
struct UsageError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

std::vector<std::string> split_list(const std::string & text) {
    std::vector<std::string> out;
    std::stringstream in(text);
    std::string item;
    while (std::getline(in, item, ',')) {
        const size_t a = item.find_first_not_of(" \t"), b = item.find_last_not_of(" \t");
        if (a != std::string::npos) out.push_back(item.substr(a, b - a + 1));
    }
    return out;
}

std::string list_text(const std::vector<std::string> & items) {
    std::string out;
    for (const auto & s : items) out += (out.empty() ? "" : ", ") + s;
    return out;
}

// The fewest digits (at most 9) that give back the run's own time: 0.02, not 0.0199999996, in single precision
std::string seconds(double t) {
    for (int digits = 1; digits < 9; digits++) {
        const std::string text = format("%.*g", digits, t);
        if (static_cast<rtype>(std::stod(text)) == static_cast<rtype>(t)) return text;
    }
    return format("%.9g", t);
}

std::string units_text(const std::string & units) {
    if (units.empty()) return "not recorded";
    return units == "1" ? "dimensionless" : units;
}

/** @brief One snapshot to extract: of which file, its index there, and its step as the file records it
 *        (its position only in files that record none, written before 0.10). */
struct Selected {
    size_t file = 0;
    size_t index = 0;  // in the file's snapshots
    output::Snapshot snapshot;
    int64_t step = 0;
    bool step_recorded = false;
};

double parse_number(const std::string & text, const std::string & option) {
    try {
        size_t used = 0;
        const double x = std::stod(text, &used);
        if (used == text.size() && std::isfinite(x)) return x;
    } catch (const std::exception &) {
    }
    throw UsageError(option + " takes numbers, not " + text);
}

uint64_t parse_count(const std::string & text, const std::string & option) {
    const double x = parse_number(text, option);
    if (x < 0.0 || x != std::floor(x)) throw UsageError(option + " takes non-negative integers, not " + text);
    return static_cast<uint64_t>(x);
}

/** @brief The snapshots of the files, in order, then those --steps, --times, --every and --latest choose. */
std::vector<Selected> select(const std::vector<output::Contents> & files, const cli::Args & args) {
    std::vector<Selected> all;
    for (size_t f = 0; f < files.size(); f++) {
        const output::Contents & c = files[f];
        const bool xdmf = c.format.find("XDMF") != std::string::npos;
        for (size_t k = 0; k < c.snapshots.size(); k++) {
            const output::Snapshot & s = c.snapshots[k];
            Selected e{f, k, s, s.step, s.step >= 0};
            // An XDMF index records the step of its last snapshot only; each member file has its own
            if (!e.step_recorded && xdmf && s.file != c.path) {
                const output::Contents member = output::open(s.file);
                if (!member.snapshots.empty() && member.snapshots[0].step >= 0) {
                    e.step = member.snapshots[0].step;
                    e.step_recorded = true;
                }
            }
            all.push_back(e);
        }
    }
    const bool recorded = std::all_of(all.begin(), all.end(), [](const Selected & e) { return e.step_recorded; });
    for (size_t i = 0; i < all.size() && !recorded; i++) {
        all[i].step = static_cast<int64_t>(i);
        all[i].step_recorded = false;
    }
    std::vector<Selected> out = all;
    if (args.has("--steps")) {
        if (!recorded) {
            throw UsageError("--steps needs files that record their steps, which VTKHDF files do not; choose with "
                             "--times");
        }
        std::vector<Selected> chosen;
        for (const std::string & s : split_list(args.value_or("--steps", ""))) {
            const auto step = static_cast<int64_t>(parse_count(s, "--steps"));
            const auto it = std::find_if(out.begin(), out.end(), [&](const Selected & e) { return e.step == step; });
            if (it == out.end()) throw std::runtime_error("no snapshot of step " + s + " in the files given");
            chosen.push_back(*it);
        }
        out = chosen;
    }
    if (args.has("--times")) {
        const std::string text = args.value_or("--times", "");
        const size_t colon = text.find(':');
        std::vector<Selected> chosen;
        if (colon == std::string::npos) {
            const double t = parse_number(text, "--times");
            const auto nearest = std::min_element(out.begin(), out.end(), [&](const Selected & a, const Selected & b) {
                return std::abs(a.snapshot.t - t) < std::abs(b.snapshot.t - t);
            });
            if (nearest != out.end()) chosen.push_back(*nearest);
        } else {
            const double lo = parse_number(text.substr(0, colon), "--times");
            const double hi = parse_number(text.substr(colon + 1), "--times");
            for (const Selected & e : out) {
                if (e.snapshot.t >= lo && e.snapshot.t <= hi) chosen.push_back(e);
            }
        }
        out = chosen;
    }
    if (args.has("--every")) {
        const uint64_t n = parse_count(args.value_or("--every", ""), "--every");
        if (n == 0) throw UsageError("--every takes a positive integer");
        std::vector<Selected> chosen;
        for (size_t i = 0; i < out.size(); i += n) chosen.push_back(out[i]);
        out = chosen;
    }
    if (args.has("--latest") && !out.empty()) out = {out.back()};
    if (out.empty()) throw std::runtime_error("no snapshot of the files given matches the selection");
    return out;
}

/** @brief c's run block, else that of its first snapshot's file (a series index records none). */
std::string run_block(const output::Contents & c) {
    if (c.run.empty() && !c.snapshots.empty() && c.snapshots[0].file != c.path) return output::open(c.snapshots[0].file).run;
    return c.run;
}

/** @brief The input recorded in an output file's run block: resolved where recorded so, else as written. */
std::string recorded_input(const output::Contents & c, bool & resolved) {
    const std::string block = run_block(c);
    if (block.empty()) return "";
    const json::Value p = json::parse(block);
    const json::Value * input = p.find("input");
    for (const char * key : {"resolved", "text"}) {
        const json::Value * text = input ? input->find(key) : nullptr;
        if (text && text->type == json::Value::Type::STRING && !text->string.empty()) {
            resolved = std::string(key) == "resolved";
            return text->string;
        }
    }
    return "";
}

/** @brief path under the output directory: relative paths keep their directories, absolute ones their name. */
std::string under(const std::string & dir, const std::string & path) {
    const fs::path p(path);
    return (fs::path(dir) / (p.is_absolute() ? p.filename() : p)).lexically_normal().string();
}

Input string_array(const std::vector<std::string> & items) {
    Input::array_type a;
    for (const auto & s : items) a.emplace_back(s);
    return Input(a);
}

/** @brief The value of --region: a name, or an inline TOML table. */
Input region_value(const std::string & text) {
    if (text.find('{') == std::string::npos) return Input(text);
    const Input parsed = parse_input_string("region = " + text, "--region");
    return parsed.as_table().entries().at("region");
}

/** @brief Whether a --region value is the name of a boundary zone: of a [[boundaries]] entry, and not of [regions]. */
bool boundary_zone(const Input & input, const Input & value) {
    if (!value.is_string()) return false;
    const Input * names = region::named_regions(input);
    if (names && names->as_table().entries().contains(value.as_string())) return false;
    const auto & top = input.as_table().entries();
    if (!top.contains("boundaries") || !top.at("boundaries").is_array()) return false;
    for (const Input & b : top.at("boundaries").as_array()) {
        if (!b.is_table()) continue;
        const auto & t = b.as_table().entries();
        if (t.contains("name") && t.at("name").is_string() && t.at("name").as_string() == value.as_string()) return true;
    }
    return false;
}

/** @brief Whether a [[probes]] entry writes samples, not only reductions: a region probe writes none without n_points. */
bool writes_samples(const Input & input, const Input::table_type & entry) {
    if (!entry.entries().contains("region")) return true;
    const Input & value = entry.entries().at("region");
    const Input * names = region::named_regions(input);
    const bool named = value.is_string() && names && names->as_table().entries().contains(value.as_string());
    const Input & table = named ? names->as_table().entries().at(value.as_string()) : value;
    return probe::sampled(table) || entry.entries().contains("n_points");
}

std::string probe_extension(const Input::table_type & entry) {
    const auto it = entry.entries().find("format");
    const std::string format = it != entry.entries().end() && it->second.is_string() ? it->second.as_string() : "csv";
    return format == "hdf5" ? ".h5" : format == "vtkhdf" ? ".vtkhdf" : format == "vtp" ? ".pvd" : ".csv";
}

/** @brief Whether a probe entry averages in time: average = true, or [statistics] averages as variables. */
bool time_averaged(const Input & entry) {
    const auto & t = entry.as_table().entries();
    if (t.contains("average") && t.at("average").is_boolean() && t.at("average").as_boolean()) return true;
    if (!t.contains("fields") || !t.at("fields").is_array()) return false;
    for (const Input & v : t.at("fields").as_array()) {
        if (v.is_string() && (v.as_string().starts_with("MEAN_") || v.as_string().starts_with("COV_"))) return true;
    }
    return false;
}

/** @brief What the extraction writes, as the case input sets it up. */
struct Plan {
    std::vector<std::string> probes;  // names
    std::vector<std::string> files;   // that may be written: probe files, reductions files, snapshot indexes
    std::string snapshot_prefix;
    std::vector<std::string> conditional;  // the conditional statistics files
};

/** @brief Whether a whole-mesh snapshot entry of post also writes its high-order view (--high-order), and its files. */
void high_order_option(Input::table_type & entry, const cli::Args & args, const std::string & format, Plan & plan) {
    const std::string value = args.value_or("--high-order", "off");
    if (value != "on" && value != "off") throw UsageError("--high-order takes on or off, not " + value);
    if (args.has("--region")) {
        if (args.has("--high-order") && value == "on") throw UsageError("--high-order applies to the whole mesh, not --region");
        return;
    }
    entry["high_order"] = Input(value == "on");
    if (value == "off") return;
    const std::string view = plan.snapshot_prefix + "_high_order";
    plan.files.push_back(view + (format == "vtkhdf" ? ".vtkhdf.series" : ".pvd"));
    plan.files.push_back(view + ".vtkhdf");
}

/** @brief Whether the input's face reconstruction is TENO. */
bool teno(const Input & input) {
    const auto & top = input.as_table().entries();
    const auto numerics = top.find("numerics");
    if (numerics == top.end() || !numerics->second.is_table()) return false;
    const auto & n = numerics->second.as_table().entries();
    const auto r = n.find("face_reconstruction");
    if (r == n.end() || !r->second.is_table()) return false;
    const auto & t = r->second.as_table().entries();
    const auto type = t.find("type");
    return type != t.end() && type->second.is_string() && type->second.as_string() == "TENO";
}

/**
 * @brief The case input of a run made to write only what is extracted: the probes chosen, written
 *        every time to the output directory, and the snapshots of --snapshot; no other output, no
 *        [initialize] (the state is the file's) and no statistics.
 */
Plan prepare(Input & input, const cli::Args & args, const std::string & dir, const std::string & snapshot_dir) {
    Plan plan;
    auto & top = input.as_table().entries();
    for (const char * key : {"write_data", "forces", "integrals", "statistics", "initialize"}) top.erase(key);
    if (!top.contains("output") || !top.at("output").is_table()) top["output"] = Input(Input::table_type{});
    auto & output = top.at("output").as_table().entries();
    output["run_log"] = Input("");
    output["report"] = Input("");  // Nor its setup check, which only the report shows
    output["health"] = Input(false);  // Its ledger and repair audit follow time steps
    output.erase("write_stencils");    // The run's stencils, not output of its states

    const bool chosen = args.has("--probe");
    const bool others = args.has("--region") || args.has("--snapshot");
    std::vector<std::string> wanted = split_list(args.value_or("--probe", ""));
    Input::array_type probes;
    std::vector<std::string> available, kept, averaged;
    if (top.contains("probes") && top.at("probes").is_array()) {
        for (const Input & entry : top.at("probes").as_array()) {
            const auto & t = entry.as_table().entries();
            const std::string name = t.contains("name") && t.at("name").is_string() ? t.at("name").as_string() : "";
            available.push_back(name);
            if (chosen ? std::find(wanted.begin(), wanted.end(), name) == wanted.end() : others) continue;
            // Averages over the run's steps are not in a snapshot's state
            if (time_averaged(entry)) {
                if (chosen) {
                    throw UsageError("the probe " + name + " averages in time (average = true, or MEAN_/COV_ "
                                     "variables), over the run's steps, which output does not hold");
                }
                averaged.push_back(name);
                continue;
            }
            probes.push_back(entry);
            kept.push_back(name);
        }
    }
    for (const std::string & name : wanted) {
        if (std::find(available.begin(), available.end(), name) == available.end()) {
            throw std::runtime_error("the input has no probe named " + name + " (its [[probes]]: " +
                                     (available.empty() ? "none" : list_text(available)) + ")");
        }
    }
    const std::string name = args.value_or("--name", "extract");
    const std::vector<std::string> fields = split_list(args.value_or("--fields", "RHO,U,P,T"));
    if (fields.empty()) throw UsageError("--fields lists no variable");
    if (args.has("--region")) {
        Input::table_type entry;
        entry["name"] = Input(name);
        const Input region = region_value(args.value_or("--region", ""));
        const bool zone = boundary_zone(input, region);
        entry[zone ? "boundary" : "region"] = region;
        entry["fields"] = string_array(fields);
        if (args.has("--reductions")) {
            entry["reductions"] = string_array(split_list(args.value_or("--reductions", "")));
        } else if (zone) {
            entry["reductions"] = string_array({"integral", "mean", "min", "max"});
        }
        if (args.has("--sampling")) entry["sampling"] = Input(args.value_or("--sampling", ""));
        if (std::find(kept.begin(), kept.end(), name) != kept.end()) {
            throw UsageError("the probe " + name + " of the input is extracted too: give --region another --name");
        }
        probes.emplace_back(entry);
    } else if (args.has("--reductions") || args.has("--sampling")) {
        throw UsageError(std::string(args.has("--reductions") ? "--reductions" : "--sampling") + " applies to --region");
    }
    if (!averaged.empty() && comm::is_root()) {
        logging::warning(diagnostic_code::EXTRACT_AVERAGED, "not extracted: the probes " + list_text(averaged) + ", which average in time over the "
                         "run's steps");
    }
    if (!others && probes.empty()) {
        throw UsageError("the input has no [[probes]]: give --region or --snapshot, or an input with [[probes]] (-i)");
    }
    for (Input & entry : probes) {
        auto & t = entry.as_table().entries();
        if (!t.contains("name") || !t.at("name").is_string()) continue;
        const std::string probe = t.at("name").as_string();
        plan.probes.push_back(probe);
        t.erase("time_interval");
        t["interval"] = Input(1);
        const auto file = t.find("file");
        if (file != t.end() || writes_samples(input, entry.as_table())) {
            const std::string path = under(dir, file != t.end() ? file->second.as_string()
                                                                : "probe_" + probe + probe_extension(entry.as_table()));
            t["file"] = Input(path);
            plan.files.push_back(path);
        }
        const auto reductions = t.find("reductions_file");
        const std::string path = under(dir, reductions != t.end() ? reductions->second.as_string()
                                                                  : "probe_" + probe + "_reductions.csv");
        t["reductions_file"] = Input(path);
        plan.files.push_back(path);
    }
    if (probes.empty()) {
        top.erase("probes");
    } else {
        top["probes"] = Input(probes);
    }
    if (args.has("--snapshot")) {
        const std::string format = args.value_or("--snapshot", "");
        if (format != "vtkhdf" && format != "vtu") throw UsageError("--snapshot takes vtkhdf or vtu, not " + format);
        Input::table_type entry;
        plan.snapshot_prefix = under(snapshot_dir, name);
        entry["prefix"] = Input(plan.snapshot_prefix);
        entry["fields"] = string_array(fields);
        entry["interval"] = Input(1);
        entry["format"] = Input(format);
        if (args.has("--region")) entry["region"] = region_value(args.value_or("--region", ""));
        plan.files.push_back(plan.snapshot_prefix + (format == "vtkhdf" ? ".vtkhdf.series" : ".pvd"));
        plan.files.push_back(plan.snapshot_prefix + ".vtkhdf");
        high_order_option(entry, args, format, plan);
        // Decimated and streamed surfaces are of their faces, not of the Lagrange cells of a TENO run's surfaces
        if ((args.has("--triangles") || args.value_or("--output", "") == "-") && teno(input)) {
            entry["high_order"] = Input(false);
        }
        if (args.has("--continuity")) entry["continuity"] = Input(args.value_or("--continuity", ""));
        top["write_data"] = Input(Input::array_type{Input(entry)});
    } else if (args.has("--continuity")) {
        throw UsageError("--continuity applies to --snapshot");
    }
    return plan;
}

/** @brief The value of an option that takes an inline TOML table, as the input has it. */
Input inline_table(const std::string & text, const std::string & option) {
    const Input parsed = parse_input_string("value = " + text, option);
    const Input & value = parsed.as_table().entries().at("value");
    if (!value.is_table()) throw UsageError(option + " takes an inline TOML table ({...}), not " + text);
    return value;
}

/** @brief An example of the [output] table a derived-field need takes, for messages. */
std::string need_hint(uint16_t need) {
    if (need == derived::need::REFERENCE) return "--reference '{rho = 1.2, u = [30, 0], p = 101325}'";
    if (need == derived::need::PROGRESS) return "--mixture '{progress = {T_unburnt = 300, T_burnt = 2200}}'";
    return "--mixture '{fuel = {X = {CH4 = 1}}, oxidizer = {X = {O2 = 1, N2 = 3.76}}}'";
}

/**
 * @brief The case input of mallard post derive: no probes, one snapshot of the --fields (with the
 *        state, with --with-state) at each step, and [output] reference and mixture from --reference
 *        and --mixture, which replace the input's.
 */
Plan prepare_derive(Input & input, const cli::Args & args, const std::string & dir) {
    Plan plan;
    auto & top = input.as_table().entries();
    for (const char * key : {"write_data", "forces", "integrals", "statistics", "initialize", "probes"}) top.erase(key);
    if (!top.contains("output") || !top.at("output").is_table()) top["output"] = Input(Input::table_type{});
    auto & output = top.at("output").as_table().entries();
    output["run_log"] = Input("");
    output["report"] = Input("");
    output["health"] = Input(false);
    output.erase("write_stencils");
    if (args.has("--reference")) output["reference"] = inline_table(args.value_or("--reference", ""), "--reference");
    if (args.has("--mixture")) output["mixture"] = inline_table(args.value_or("--mixture", ""), "--mixture");

    if (!args.has("--fields")) throw UsageError("--fields is required: the derived fields to write (MACH,P0,CP)");
    const std::vector<std::string> fields = split_list(args.value_or("--fields", ""));
    if (fields.empty()) throw UsageError("--fields lists no field");
    const auto has = [&](const char * table, const char * key) {
        if (!output.contains(table)) return false;
        return key == nullptr || (output.at(table).is_table() && output.at(table).contains(key));
    };
    const bool flamelet = top.contains("physics") && top.at("physics").is_table() &&
                          top.at("physics").contains("gas") && top.at("physics").at("gas").is_string() &&
                          top.at("physics").at("gas").as_string() == "flamelet";
    for (const std::string & name : fields) {
        if (!field_units::post_derive(name)) {
            std::vector<std::string> names;
            for (const CatalogField & c : field_units::catalog()) {
                if (c.post_derive) names.push_back(c.name);
            }
            const std::string like = suggest_value(name, names);
            throw UsageError("--fields: mallard post derive does not write " + name +
                             (like.empty() ? "" : " (did you mean " + like + "?)") +
                             "; mallard list fields names those it writes");
        }
        const derived::Field f = derived::find(name.c_str());
        if (f == derived::N_FIELDS) continue;
        // A flamelet gas has Z and C of its own
        if (flamelet && (f == derived::MIXTURE_FRACTION || f == derived::C_NORM)) continue;
        const uint16_t needs = derived::FIELDS[f].needs;
        uint16_t missing = 0;
        if ((needs & derived::need::REFERENCE) && !has("reference", nullptr)) missing = derived::need::REFERENCE;
        if ((needs & derived::need::STREAMS) && !has("mixture", "fuel")) missing = derived::need::STREAMS;
        if ((needs & derived::need::PROGRESS) && !has("mixture", "progress")) missing = derived::need::PROGRESS;
        if ((needs & derived::need::SPECIES_PAIR) && !has("mixture", "fuel") &&
            !(has("mixture", "fuel_species") && has("mixture", "oxidizer_species"))) {
            missing = derived::need::STREAMS;
        }
        if (missing) {
            throw std::runtime_error(name + " needs [output] " +
                                     (missing == derived::need::REFERENCE ? "reference" : "mixture keys") +
                                     " (" + derived::FIELDS[f].needs_text + "), which the run's input does not " +
                                     "have: give them, e.g. " + need_hint(missing));
        }
    }
    std::vector<std::string> variables;
    if (args.has("--with-state")) variables = {"RHO", "U", "P", "T"};
    variables.insert(variables.end(), fields.begin(), fields.end());
    const std::string format = args.value_or(
        "--snapshot", have_hdf5() && (comm::size() == 1 || have_parallel_hdf5()) ? "vtkhdf" : "vtu");
    if (format != "vtkhdf" && format != "vtu") throw UsageError("--snapshot takes vtkhdf or vtu, not " + format);
    Input::table_type entry;
    plan.snapshot_prefix = under(dir, args.value_or("--name", "derived"));
    entry["prefix"] = Input(plan.snapshot_prefix);
    entry["fields"] = string_array(variables);
    entry["interval"] = Input(1);
    entry["format"] = Input(format);
    if (args.has("--region")) entry["region"] = region_value(args.value_or("--region", ""));
    plan.files.push_back(plan.snapshot_prefix + (format == "vtkhdf" ? ".vtkhdf.series" : ".pvd"));
    plan.files.push_back(plan.snapshot_prefix + ".vtkhdf");
    high_order_option(entry, args, format, plan);
    if (args.has("--continuity")) entry["continuity"] = Input(args.value_or("--continuity", ""));
    top["write_data"] = Input(Input::array_type{Input(entry)});
    return plan;
}

/** @brief Fields the state needs, read from a snapshot: the conservative variables if it holds them, else primitives. */
std::vector<std::string> state_fields(const output::Contents & c) {
    const bool conservative = c.field("RHO") && c.field("RHOE") && (c.field("RHOU") || c.field("RHOU_X"));
    std::vector<std::string> out;
    for (const output::Field & f : c.fields) {
        const std::string & n = f.name;
        const bool flow = conservative ? n == "RHO" || n == "RHOE" || n.starts_with("RHOU") || n.starts_with("RHOY_")
                                       : n == "RHO" || n == "U" || n.starts_with("U_") || n == "P" || n.starts_with("Y_");
        if (flow || n == "T") out.push_back(n);
    }
    return out;
}

/** @brief The state of a snapshot or restart file on the mesh's local cells (collective for nothing: each rank reads). */
RestartData read_state(const output::Contents & c, const Selected & e, const Mesh & mesh) {
    const bool distributed = mesh.n_global_cells > 0;
    const uint64_t n_global = distributed ? mesh.n_global_cells : mesh.n_cells;
    const auto wrong_mesh = [&](uint64_t n) {
        return std::runtime_error("has " + count(n, "cell") + ", but the case's mesh has " +
                                  count(n_global) + ": give the input of the run that wrote it (-i)");
    };
    if (c.kind == output::Kind::restart) {
        RestartData data = read_restart(c.path, mesh.h_global_cell_id.empty() ? nullptr : &mesh.h_global_cell_id);
        if (data.n_cells != n_global) throw wrong_mesh(data.n_cells);
        return data;
    }
    RestartData data;
    data.step = static_cast<uint64_t>(e.step);
    data.t = e.snapshot.t;
    data.n_cells = n_global;
    const std::vector<std::string> fields = state_fields(c);
    for (const std::string & name : fields) {
        const std::vector<double> values = output::read(c, name, e.index);
        const uint32_t components = c.field(name)->components;
        if (values.size() != n_global * components) throw wrong_mesh(values.size() / components);
        for (uint32_t d = 0; d < components && d < N_DIM; d++) {
            data.names.push_back(components == 1 ? name : name + "_" + "XYZ"[d]);
            std::vector<rtype> & local = data.fields.emplace_back(mesh.n_cells);
            for (uint32_t i = 0; i < mesh.n_cells; i++) {
                local[i] = static_cast<rtype>(values[mesh.h_global_cell(i) * components + d]);
            }
        }
    }
    return data;
}

/** @brief The run block a snapshot is recorded by: its file's, with the run id its own snapshot block gives. */
std::string source_block(const output::Contents & c, const Selected & e) {
    std::string block = c.run;
    if (e.snapshot.file != c.path) {
        try {
            block = output::open(e.snapshot.file).run;
        } catch (const std::exception &) {
        }
    }
    if (e.snapshot.run_id.empty() || provenance::find_string(block, "run", "run_id") == e.snapshot.run_id) return block;
    json::Object run;
    run.add("run_id", e.snapshot.run_id);
    const std::string directory = provenance::find_string(block, "run", "directory");
    if (!directory.empty()) run.add("directory", directory);
    return json::Object().raw("run", run.str()).str();
}

/** @brief A file the extraction wrote, as the reader reads it back. */
struct Written {
    output::Contents contents;
    std::vector<std::pair<std::string, double>> last;  // tables: every column of the last time, after step and t
};

/** @brief A surface snapshot as decimated. */
struct Decimated {
    double t = 0.0;
    int64_t step = -1;
    uint64_t triangles_in = 0, triangles_out = 0, points_out = 0;
};

std::vector<Written> read_written(const Plan & plan, fs::file_time_type since) {
    std::vector<Written> out;
    for (const std::string & file : plan.files) {
        std::error_code error;
        if (!fs::exists(file, error) || fs::last_write_time(file, error) < since) continue;
        Written w{output::open(file), {}};
        if (w.contents.kind == output::Kind::table && !w.contents.snapshots.empty()) {
            const size_t k = w.contents.snapshots.size() - 1;
            for (const output::Field & f : w.contents.fields) {
                if (f.name == "step" || f.name == "t") continue;
                const std::vector<double> v = output::read(w.contents, f.name, k);
                if (v.size() == 1) w.last.emplace_back(f.name, v[0]);
            }
        }
        out.push_back(std::move(w));
    }
    return out;
}

std::string snapshot_json(const output::Contents & c, const Selected & e) {
    return json::Object()
        .add("file", c.path)
        .add("member", e.snapshot.file)
        .add("index", e.snapshot.index)
        .add("t", e.snapshot.t)
        .add("step", e.step)
        .add("step_recorded", e.step_recorded)
        .str();
}

void print_json(const std::vector<output::Contents> & files, const std::vector<Selected> & selected,
                const std::string & case_from, const std::string & dir, const std::vector<Written> & written,
                const std::vector<Decimated> & decimated) {
    json::Object o;
    std::string list = "[";
    for (const auto & c : files) list += (list.size() > 1 ? "," : "") + json::quote(c.path);
    o.raw("files", list + "]").add("input", case_from).add("output", dir);
    std::string snaps = "[";
    for (const auto & e : selected) snaps += (snaps.size() > 1 ? "," : "") + snapshot_json(files[e.file], e);
    o.raw("snapshots", snaps + "]");
    std::string out = "[";
    for (const Written & w : written) {
        const output::Contents & c = w.contents;
        json::Object f;
        f.add("path", c.path).add("kind", std::string(output::kind_name(c.kind))).add("format", c.format);
        f.add("times", c.snapshots.size());
        std::string fields = "[";
        for (const auto & field : c.fields) {
            fields += (fields.size() > 1 ? "," : "") +
                      json::Object().add("name", field.name).add("units", field.units).add("components", field.components).str();
        }
        f.raw("fields", fields + "]");
        if (!w.last.empty()) {
            json::Object last;
            last.add("t", c.snapshots.back().t);
            json::Object values;
            for (const auto & [name, value] : w.last) {
                const output::Field * field = c.field(name);
                values.raw(name, json::Object().add("value", value).add("units", field ? field->units : "").str());
            }
            last.raw("values", values.str());
            f.raw("last", last.str());
        }
        out += (out.size() > 1 ? "," : "") + f.str();
    }
    o.raw("written", out + "]");
    if (!decimated.empty()) {
        std::string items = "[";
        for (const Decimated & d : decimated) {
            items += (items.size() > 1 ? "," : "") + json::Object()
                                                        .add("t", d.t)
                                                        .add("step", d.step)
                                                        .add("triangles_in", d.triangles_in)
                                                        .add("triangles_out", d.triangles_out)
                                                        .add("points_out", d.points_out)
                                                        .str();
        }
        o.raw("decimated", items + "]");
    }
    std::cout << o.str() << "\n";
}

/** @brief The triangles of each surface snapshot before and after decimation. */
void print_decimated(const std::vector<Decimated> & decimated, uint64_t target) {
    if (decimated.empty()) return;
    logging::section("Decimated", "to at most " + count(target, "triangle"));
    std::vector<std::vector<std::string>> rows;
    for (const Decimated & d : decimated) {
        rows.push_back({seconds(d.t), d.step >= 0 ? std::to_string(d.step) : "-", count(d.triangles_in),
                        count(d.triangles_out), count(d.points_out)});
    }
    logging::table({"t [s]", "step", "triangles in", "triangles out", "points out"}, rows);
}

/** @brief The last row of each table written. */
void print_last(const std::vector<Written> & written) {
    for (const Written & w : written) {
        if (w.last.empty()) continue;
        const output::Contents & c = w.contents;
        const output::Snapshot & s = c.snapshots.back();
        logging::section(fs::path(c.path).filename().string(),
                         "t = " + seconds(s.t) + " s" + (c.snapshots.size() > 1 ? ", the last" : ""));
        std::vector<std::vector<std::string>> rows;
        for (const auto & [name, value] : w.last) {
            const output::Field * f = c.field(name);
            rows.push_back({name, format("%.9g", value), units_text(f ? f->units : "")});
        }
        logging::table({"column", "value", "units"}, rows);
    }
}

void print_text(const std::vector<output::Contents> & files, const std::vector<Selected> & selected,
                const std::string & case_from, const std::string & dir, const std::vector<Written> & written,
                size_t n_available, bool derive) {
    logging::section(derive ? "Derive" : "Extract");
    std::vector<std::string> names;
    for (const auto & c : files) names.push_back(c.path + " (" + c.format + ")");
    item(files.size() == 1 ? "File" : "Files", list_text(names));
    item("Case", case_from);
    const Selected & first = selected.front();
    const Selected & last = selected.back();
    item("Snapshots", count(selected.size()) + " of " + count(n_available) + ", t = " + seconds(first.snapshot.t) +
                          (selected.size() > 1 ? " to " + seconds(last.snapshot.t) : "") + " s");
    if (!first.step_recorded) item("Steps", "not recorded in the files: numbered by position, from 0");
    item("Output", dir);

    logging::section("Snapshots", count(selected.size()) + (derive ? " derived" : " extracted"));
    std::vector<std::vector<std::string>> rows;
    for (size_t i = 0; i < selected.size(); i++) {
        const Selected & e = selected[i];
        rows.push_back({std::to_string(i), seconds(e.snapshot.t), std::to_string(e.step) + (e.step_recorded ? "" : " *"),
                        fs::path(e.snapshot.file).filename().string() +
                            (e.snapshot.index ? ", index " + std::to_string(e.snapshot.index) : "")});
    }
    logging::table({"#", "t [s]", "step", "file"}, rows);
    if (!first.step_recorded) logging::line("  *: position in the files, which record no step.");

    logging::section("Written", count(written.size(), "file"));
    rows.clear();
    for (const Written & w : written) {
        const output::Contents & c = w.contents;
        const bool timed = !c.snapshots.empty();
        rows.push_back({c.path, output::kind_name(c.kind), timed ? count(c.snapshots.size()) : "-",
                        timed ? seconds(c.snapshots.front().t) : "-", timed ? seconds(c.snapshots.back().t) : "-",
                        count(c.fields.size()), c.format});
    }
    logging::table({"file", "kind", "times", "first t [s]", "last t [s]", "fields", "format"}, rows);
    print_last(written);
}

/** @brief The files of the command line: restart files and snapshots of the whole mesh, in its order. */
std::vector<output::Contents> open_files(const cli::Args & args, const std::string & verb) {
    std::vector<output::Contents> files;
    for (const std::string & path : args.positional) {
        output::Contents c = output::open(path);
        if (c.kind != output::Kind::snapshot && c.kind != output::Kind::restart) {
            throw std::runtime_error(path + " is a " + output::kind_name(c.kind) +
                                     " file; " + verb + " takes restart files and snapshots of the whole mesh");
        }
        if (!c.global_order) {
            throw std::runtime_error(path + " holds cells in an order of its own (" + c.format +
                                     "), not the mesh's: " + verb + " from restart files, VTKHDF or XDMF snapshots of the "
                                     "whole mesh");
        }
        files.push_back(std::move(c));
    }
    return files;
}

/** @brief The files a run's input names relative to its working directory, as they resolve from the run's directory. */
void rebase_on_run_directory(Input & input, const std::string & directory) {
    if (directory.empty()) return;
    const auto rebase = [&](const char * table, const char * sub, const char * key) {
        auto & top = input.as_table().entries();
        const auto t = top.find(table);
        if (t == top.end() || !t->second.is_table()) return;
        auto * entries = &t->second.as_table().entries();
        if (sub) {
            const auto s = entries->find(sub);
            if (s == entries->end() || !s->second.is_table()) return;
            entries = &s->second.as_table().entries();
        }
        const auto v = entries->find(key);
        if (v == entries->end() || !v->second.is_string() || v->second.as_string().empty()) return;
        const fs::path path(v->second.as_string());
        if (path.is_relative()) v->second = Input((fs::path(directory) / path).lexically_normal().string());
    };
    if (find_value_or<std::string>(input, "mesh", "type", "file") == "file") rebase("mesh", nullptr, "filename");
    rebase("physics", nullptr, "mechanism");
    rebase("numerics", "face_reconstruction", "cache_file");
}

/** @brief The case's input: -i, else the input in the first file's run block; case_from says which. */
Input case_input(const cli::Args & args, const output::Contents & first, std::string & case_from) {
    Input input;
    if (args.has("-i")) {
        case_from = args.value_or("-i", "");
        input = parse_input(case_from);
    } else {
        bool resolved = false;
        const std::string text = recorded_input(first, resolved);
        if (text.empty()) {
            throw std::runtime_error(first.path + " records no input (files of Mallard 0.9 and later do, in their "
                                     "run block): give the input file with -i");
        }
        case_from = std::string(resolved ? "the resolved input" : "the input as written") + " in the run block of " +
                    first.path;
        input = parse_input_string(text, first.path + " (its run block)");
        rebase_on_run_directory(input, provenance::find_string(run_block(first), "run", "directory"));
    }
    for (const auto & finding : input_upgrade::apply(input)) {
        if (comm::is_root()) logging::warning(diagnostic_code::KEY_DEPRECATED, input_upgrade::advice(finding));
    }
    return input;
}

/** @brief An array of a surface written by write_surface: per triangle or per point, components interleaved. */
struct SurfaceArray {
    std::string name;
    uint32_t components = 1;
    std::vector<double> values;
    std::string units, long_name;
};

/** @brief A VTK XML PolyData file of triangles, its arrays appended raw, with the time, step and blocks of s. */
void write_surface(std::ostream & out, const output::Contents & c, const output::Snapshot & s,
                   const decimate::Surface & surface, const std::vector<SurfaceArray> & cells,
                   const std::vector<SurfaceArray> & points, const std::string & decimation) {
    std::vector<std::vector<char>> blobs;
    const auto bytes = [](const auto & v) {
        std::vector<char> b(v.size() * sizeof(v[0]));
        if (!b.empty()) std::memcpy(b.data(), v.data(), b.size());
        return b;
    };
    std::vector<int64_t> connectivity(surface.triangles.begin(), surface.triangles.end()), offsets;
    for (size_t t = 1; t <= surface.n_triangles(); t++) offsets.push_back(static_cast<int64_t>(3 * t));
    uint64_t offset = 0;
    std::string body;
    const auto array = [&](const std::string & name, const char * type, uint32_t components, std::vector<char> b) {
        body += "        <DataArray type=\"" + std::string(type) + "\" Name=\"" + field_units::xml_escape(name) +
                "\" NumberOfComponents=\"" + std::to_string(components) + "\" format=\"appended\" offset=\"" +
                std::to_string(offset) + "\"/>\n";
        offset += sizeof(uint64_t) + b.size();
        blobs.push_back(std::move(b));
    };
    body += "      <Points>\n";
    array("Points", "Float64", 3, bytes(surface.points));
    body += "      </Points>\n      <Polys>\n";
    array("connectivity", "Int64", 1, bytes(connectivity));
    array("offsets", "Int64", 1, bytes(offsets));
    body += "      </Polys>\n";
    std::vector<std::string> names;
    std::vector<FieldDescription> descriptions;
    for (const auto & [section, list] : {std::pair{"CellData", &cells}, std::pair{"PointData", &points}}) {
        if (list->empty()) continue;
        body += "      <" + std::string(section) + ">\n";
        for (const SurfaceArray & a : *list) {
            array(a.name, "Float64", a.components, bytes(a.values));
            names.push_back(a.name);
            descriptions.push_back({{}, a.long_name, "", a.units.empty() ? "1" : a.units});
        }
        body += "      </" + std::string(section) + ">\n";
    }
    out << "<?xml version=\"1.0\"?>\n" << provenance::xml_comment() << "\n";
    if (s.has_block) out << provenance::xml_comment(snapshot_block::NAME, s.block.json()) << "\n";
    if (!c.sampling.empty()) out << provenance::xml_comment(snapshot_block::PROBE_SAMPLING, c.sampling) << "\n";
    if (!decimation.empty()) out << provenance::xml_comment("mallard-decimation", decimation) << "\n";
    out << "<VTKFile type=\"PolyData\" version=\"1.0\" byte_order=\"LittleEndian\" header_type=\"UInt64\">\n"
        << "  <PolyData>\n    <FieldData>\n      <DataArray type=\"Float64\" Name=\"TIME\" NumberOfTuples=\"1\" "
           "format=\"ascii\">"
        << std::setprecision(17) << s.t << "</DataArray>\n";
    if (s.step >= 0) {
        out << "      <DataArray type=\"Int64\" Name=\"STEP\" NumberOfTuples=\"1\" format=\"ascii\">" << s.step
            << "</DataArray>\n";
    }
    out << "      <DataArray type=\"Int32\" Name=\"MALLARD_FORMAT_VERSION\" NumberOfTuples=\"1\" format=\"ascii\">"
        << file_format::PROBE_OUTPUT.version << "</DataArray>\n"
        << field_units::vtk_field_data(names, descriptions, "      ") << "    </FieldData>\n"
        << "    <Piece NumberOfPoints=\"" << surface.n_points() << "\" NumberOfVerts=\"0\" NumberOfLines=\"0\" "
        << "NumberOfStrips=\"0\" NumberOfPolys=\"" << surface.n_triangles() << "\">\n"
        << body << "    </Piece>\n  </PolyData>\n  <AppendedData encoding=\"raw\">\n   _";
    for (const auto & b : blobs) {
        const uint64_t size = b.size();
        out.write(reinterpret_cast<const char *>(&size), sizeof(size));
        out.write(b.data(), static_cast<std::streamsize>(b.size()));
    }
    out << "\n  </AppendedData>\n</VTKFile>\n";
}

/**
 * @brief The k-th snapshot of a surface file c decimated to at most target triangles, into out: each output
 *        triangle's cell values the mean of the input triangles it stands for, weighted by their AREA (by their
 *        area where c has none), AREA their sum, NORMAL renormalized; point values those of the input points kept.
 */
Decimated decimate_snapshot(const output::Contents & c, size_t k, uint64_t target, std::ostream & out) {
    const output::Snapshot & s = c.snapshots[k];
    const output::Geometry g = output::read_geometry(c, k);
    decimate::Surface surface;
    surface.points = g.points;
    std::vector<uint32_t> cell_of;  // the input cell of each triangle
    const size_t n_cells = g.types.size();
    for (size_t i = 0; i < n_cells; i++) {
        const uint64_t first = g.offsets[i], n = g.offsets[i + 1] - first;
        if (g.types[i] != 5 && g.types[i] != 7 && g.types[i] != 9) {
            throw std::runtime_error(s.file + " is not a surface of polygons (it holds curves, points or high-order "
                                     "cells): --triangles decimates surfaces");
        }
        for (uint64_t j = 1; j + 1 < n; j++) {
            for (const uint64_t v : {first, first + j, first + j + 1}) {
                surface.triangles.push_back(static_cast<uint32_t>(g.connectivity[v]));
            }
            cell_of.push_back(static_cast<uint32_t>(i));
        }
    }
    struct Values {
        const output::Field * field;
        std::vector<double> values;
    };
    std::vector<Values> cell_fields, point_fields;
    for (const output::Field & f : c.fields) {
        Values in{&f, output::read(c, f.name, k)};
        const bool cell = in.values.size() == n_cells * f.components;
        if (!cell && in.values.size() != surface.n_points() * f.components) {
            throw std::runtime_error(s.file + ": " + f.name + " has " + std::to_string(in.values.size()) +
                                     " values, neither one per cell nor one per point");
        }
        (cell ? cell_fields : point_fields).push_back(std::move(in));
    }
    // Points that coincide are merged only where no value is the points' own
    const decimate::Result r = decimate::decimate(surface, target, point_fields.empty());

    const std::vector<double> triangle_area = decimate::areas(surface);
    std::vector<double> cell_area(n_cells, 0.0);
    for (size_t t = 0; t < cell_of.size(); t++) cell_area[cell_of[t]] += triangle_area[t];
    const auto area_field =
        std::find_if(cell_fields.begin(), cell_fields.end(), [](const Values & f) { return f.field->name == "AREA"; });
    std::vector<double> weight(cell_of.size());
    for (size_t t = 0; t < weight.size(); t++) {
        const uint32_t i = cell_of[t];
        if (area_field == cell_fields.end()) {
            weight[t] = triangle_area[t];
        } else {
            weight[t] = cell_area[i] > 0.0 ? area_field->values[i] * triangle_area[t] / cell_area[i] : 0.0;
        }
    }
    const size_t n_out = r.surface.n_triangles();
    std::vector<double> total(n_out, 0.0);
    for (size_t o = 0; o < n_out; o++) {
        for (uint64_t j = r.member_offsets[o]; j < r.member_offsets[o + 1]; j++) total[o] += weight[r.members[j]];
    }
    std::vector<SurfaceArray> cells, points;
    for (const Values & in : cell_fields) {
        const uint32_t m = in.field->components;
        const std::string & name = in.field->name;
        SurfaceArray a{name, m, std::vector<double>(n_out * m, 0.0), in.field->units, in.field->long_name};
        for (size_t o = 0; o < n_out; o++) {
            if (name == "AREA") {
                a.values[o] = total[o];
                continue;
            }
            const uint64_t n_members = r.member_offsets[o + 1] - r.member_offsets[o];
            for (uint64_t j = r.member_offsets[o]; j < r.member_offsets[o + 1]; j++) {
                const uint32_t t = r.members[j];
                const double w = total[o] > 0.0 ? weight[t] / total[o] : 1.0 / static_cast<double>(n_members);
                for (uint32_t d = 0; d < m; d++) a.values[o * m + d] += w * in.values[size_t(cell_of[t]) * m + d];
            }
            if (name == "NORMAL") {
                double length = 0.0;
                for (uint32_t d = 0; d < m; d++) length += a.values[o * m + d] * a.values[o * m + d];
                length = std::sqrt(length);
                for (uint32_t d = 0; d < m && length > 0.0; d++) a.values[o * m + d] /= length;
            }
        }
        cells.push_back(std::move(a));
    }
    for (const Values & in : point_fields) {
        const uint32_t m = in.field->components;
        SurfaceArray a{in.field->name, m, std::vector<double>(r.point_of.size() * m), in.field->units,
                       in.field->long_name};
        for (size_t p = 0; p < r.point_of.size(); p++) {
            for (uint32_t d = 0; d < m; d++) a.values[p * m + d] = in.values[size_t(r.point_of[p]) * m + d];
        }
        points.push_back(std::move(a));
    }
    const std::string record = json::Object()
                                   .add("target", target)
                                   .add("triangles_in", surface.n_triangles())
                                   .add("triangles_out", n_out)
                                   .add("source", fs::path(s.file).filename().string())
                                   .str();
    write_surface(out, c, s, r.surface, cells, points, record);
    return {s.t, s.step, surface.n_triangles(), n_out, r.surface.n_points()};
}

/**
 * @brief Rank 0: the surface snapshot written aside (its series index) decimated to triangles into dir as
 *        NAME_<step>.vtp and NAME.pvd, whose path goes into files; with stream, its one snapshot to standard output.
 */
std::vector<Decimated> write_surfaces(const cli::Args & args, const std::string & index, const std::string & dir,
                                      uint64_t triangles, bool stream, std::vector<std::string> & files) {
    std::vector<Decimated> decimated;
    if (!fs::exists(index)) throw std::runtime_error("--region " + args.value_or("--region", "") + " is not a surface");
    const output::Contents c = output::open(index);
    if (c.kind != output::Kind::probe) {
        throw std::runtime_error("--region " + args.value_or("--region", "") + " is a volume, not a surface: " +
                                 (stream ? "-o -" : "--triangles") + " applies to surfaces");
    }
    if (stream && !args.has("--triangles")) {
        std::ifstream in(c.snapshots.at(0).file, std::ios::binary);
        std::cout << in.rdbuf();
    } else if (stream) {
        decimate_snapshot(c, 0, triangles, std::cout);
    }
    if (stream) {
        std::cout.flush();
        return {};
    }
    const std::string prefix = under(dir, args.value_or("--name", "extract"));
    std::vector<output::Snapshot> series;
    for (size_t k = 0; k < c.snapshots.size(); k++) {
        std::ostringstream piece;
        piece << fs::path(prefix).filename().string() << "_" << std::setw(6) << std::setfill('0')
              << std::max<int64_t>(c.snapshots[k].step, 0) << ".vtp";
        const std::string file = (fs::path(prefix).parent_path() / piece.str()).string();
        create_parent_directories("the surface", file);
        std::ofstream f(partial_name(file), std::ios::binary | std::ios::trunc);
        if (!f.good()) throw cannot_write("the surface", file);
        decimated.push_back(decimate_snapshot(c, k, triangles, f));
        f.close();
        if (!f) throw cannot_write("the surface", file);
        publish_file("the surface", file);
        series.push_back(c.snapshots[k]);
        series.back().file = piece.str();
    }
    const std::string pvd = prefix + ".pvd";
    std::ofstream f(partial_name(pvd), std::ios::trunc);
    f << "<?xml version=\"1.0\"?>\n" << provenance::xml_comment()
      << "\n<VTKFile type=\"Collection\" version=\"1.0\">\n  <Collection>\n"
      << std::setprecision(std::numeric_limits<double>::max_digits10);
    for (const output::Snapshot & e : series) {
        f << "    <DataSet timestep=\"" << e.t << "\"";
        if (e.step >= 0) f << " step=\"" << e.step << "\"";
        f << " file=\"" << e.file << "\"/>\n";
    }
    f << "  </Collection>\n</VTKFile>\n";
    f.close();
    if (!f) throw cannot_write("the surface index", pvd);
    publish_file("the surface index", pvd);
    files.push_back(pvd);
    return decimated;
}

/** @brief A new directory of its own, made by rank 0, its path on every rank. */
std::string private_directory() {
    std::string path;
    if (comm::is_root()) {
        path = (fs::temp_directory_path() / "mallard-extract-XXXXXX").string();
        if (mkdtemp(path.data()) == nullptr) path.clear();
    }
    path = comm::broadcast(path);
    if (path.empty()) throw std::runtime_error("cannot create a directory in " + fs::temp_directory_path().string());
    return path;
}

int extract(const cli::Args & args, const bool derive) {
    const std::string verb = derive ? "derive" : "extract";
    const std::string dir = args.value_or("--output", derive ? "derived" : "extract");
    const std::string report = args.value_or("--format", "text");
    if (report != "text" && report != "json") throw UsageError("--format takes text or json, not " + report);
    if (args.has("--sampling") && args.value_or("--sampling", "") != "cell" && args.value_or("--sampling", "") != "point") {
        throw UsageError("--sampling takes cell or point, not " + args.value_or("--sampling", ""));
    }
    const std::vector<output::Contents> files = open_files(args, verb);
    size_t n_available = 0;
    for (const auto & c : files) n_available += c.snapshots.size();
    const std::vector<Selected> selected = select(files, args);

    // Decimated and streamed surfaces are made from the full-resolution snapshot, written aside
    const bool stream = !derive && dir == "-";
    uint64_t triangles = std::numeric_limits<uint64_t>::max();
    if (!derive && args.has("--triangles")) {
        triangles = parse_count(args.value_or("--triangles", ""), "--triangles");
        if (triangles == 0) throw UsageError("--triangles takes a positive integer");
    }
    const bool surface = stream || args.has("--triangles");
    if (surface) {
        const std::string option = args.has("--triangles") ? "--triangles" : "-o -";
        if (args.value_or("--snapshot", "") != "vtu" || !args.has("--region")) {
            throw UsageError(option + " applies to a --snapshot vtu of a surface --region (a boundary zone, cut "
                             "plane, isosurface or other surface), written as VTP");
        }
        if (stream && selected.size() != 1) {
            throw UsageError("-o - writes one snapshot, and " + std::to_string(selected.size()) +
                             " are selected: choose one with --latest, --steps or --times");
        }
    }
    const std::string aside = surface ? private_directory() : "";
    struct Remove {
        std::string dir;
        ~Remove() {
            std::error_code error;
            if (!dir.empty() && comm::is_root()) fs::remove_all(dir, error);
        }
    } remove{aside};
    const std::string out_dir = stream ? aside : dir;

    std::string case_from;
    Input input = case_input(args, files[0], case_from);
    const Plan plan =
        derive ? prepare_derive(input, args, dir) : prepare(input, args, out_dir, surface ? aside : out_dir);

    // The setup's report and the writers' events are the run's, not this command's: errors and warnings still show
    std::ostringstream quiet;
    std::streambuf * const out = std::cout.rdbuf(quiet.rdbuf());
    struct Restore {
        std::streambuf * out;
        ~Restore() { std::cout.rdbuf(out); }
    } restore{out};
    if (comm::is_root()) fs::create_directories(stream ? aside : dir);
    const auto since = fs::file_time_type::clock::now() - std::chrono::seconds(1);
    Solver solver;
    size_t current = 0;
    solver.set_state_reader([&](const Mesh & mesh) {
        // The first state is read within init, after the run block starts and before it lists the files read
        if (current == 0 && comm::is_root()) {
            for (const Selected & e : selected) {
                provenance::read_start_file("snapshot", e.snapshot.file, source_block(files[e.file], e),
                                            static_cast<uint64_t>(e.step), e.snapshot.t);
            }
        }
        try {
            return read_state(files[selected[current].file], selected[current], mesh);
        } catch (const std::exception & e) {
            throw std::runtime_error(selected[current].snapshot.file + ": " + e.what());
        }
    });
    try {
        solver.init(input);
    } catch (const InputError & e) {
        // The high_order = false of a decimated or streamed surface, on a volume
        if (surface && e.diagnostic.key == "write_data.high_order") {
            throw std::runtime_error("--region " + args.value_or("--region", "") + " is a volume, not a surface: " +
                                     (stream ? "-o -" : "--triangles") + " applies to surfaces");
        }
        throw;
    }
    const auto hash = [](const std::string & block) { return provenance::find_string(block, "mesh", "sha256"); };
    const std::string then = hash(files[0].run), now = hash(provenance::json());
    if (comm::is_root() && !then.empty() && !now.empty() && then != now) {
        logging::warning(diagnostic_code::MESH_DIFFERS, files[0].path + " was written on a mesh file of other contents (the sha256 in its run block "
                         "differs) with as many cells: check that the case's mesh is the run's.");
    }
    for (current = 0; current < selected.size(); current++) {
        try {
            solver.write_output_of_state(current > 0);
        } catch (const std::exception & e) {
            const std::string what = e.what();
            if (what.starts_with(selected[current].snapshot.file)) throw;
            throw std::runtime_error(selected[current].snapshot.file + ": " + what);
        }
    }
    comm::barrier();
    std::cout.rdbuf(out);
    // Rank 0 decimates; every rank returns its status, as for errors of the run's setup
    std::vector<Decimated> decimated;
    Plan shown = plan;
    std::erase_if(shown.files, [&](const std::string & f) { return surface && f.starts_with(aside); });
    std::string failed;
    if (surface && comm::is_root()) {
        try {
            decimated = write_surfaces(args, plan.snapshot_prefix + ".pvd", dir, triangles, stream, shown.files);
        } catch (const std::exception & e) {
            failed = e.what();
        }
    }
    if (surface) failed = comm::broadcast(failed);
    if (!failed.empty()) throw std::runtime_error(failed);
    if (!comm::is_root() || stream) return 0;
    const std::vector<Written> written = read_written(shown, since);
    if (report == "json") {
        print_json(files, selected, case_from, dir, written, decimated);
    } else {
        print_text(files, selected, case_from, dir, written, n_available, derive);
        print_decimated(decimated, triangles);
    }
    return 0;
}

/** @brief What mallard post average computes. */
struct Averages {
    std::vector<std::string> fields;
    std::vector<std::pair<uint32_t, uint32_t>> products;  // indices into fields
    bool favre = false;
    std::vector<Input> conditional;  // [[statistics.conditional]] entries
    std::string homogeneous;  // the directions averaged over ("xz"); empty: a snapshot of every cell
    double rtol = 1e-6;

    std::string product(const std::pair<uint32_t, uint32_t> & p) const { return fields[p.first] + "_" + fields[p.second]; }
    /** @brief Favre averages: of the fields and products without RHO, as indices into fields. */
    std::vector<uint32_t> favre_fields() const {
        std::vector<uint32_t> out;
        for (uint32_t i = 0; i < fields.size(); i++) {
            if (fields[i] != "RHO") out.push_back(i);
        }
        return out;
    }
    std::vector<std::pair<uint32_t, uint32_t>> favre_products() const {
        std::vector<std::pair<uint32_t, uint32_t>> out;
        for (const auto & p : products) {
            if (fields[p.first] != "RHO" && fields[p.second] != "RHO") out.push_back(p);
        }
        return out;
    }
    /** @brief The products of a field with itself, whose square roots are RMS_<field>. */
    std::vector<uint32_t> variances() const {
        std::vector<uint32_t> out;
        for (uint32_t p = 0; p < products.size(); p++) {
            if (products[p].first == products[p].second) out.push_back(p);
        }
        return out;
    }
    /** @brief The fields written: MEAN_, COV_, RMS_, then FAVRE_MEAN_ and FAVRE_COV_. */
    std::vector<std::string> variables() const {
        std::vector<std::string> out;
        for (const auto & f : fields) out.push_back("MEAN_" + f);
        for (const auto & p : products) out.push_back("COV_" + product(p));
        for (const uint32_t p : variances()) out.push_back("RMS_" + fields[products[p].first]);
        if (!favre) return out;
        for (const uint32_t i : favre_fields()) out.push_back("FAVRE_MEAN_" + fields[i]);
        for (const auto & p : favre_products()) out.push_back("FAVRE_COV_" + product(p));
        return out;
    }
};

std::vector<std::string> velocity_names() {
    std::vector<std::string> out;
    for (size_t d = 0; d < N_DIM; d++) out.push_back(std::string("U_") + "XYZ"[d]);
    return out;
}

/** @brief Whether [statistics] fields take name (species variables are checked against the case later). */
void check_variable(const std::string & name, const std::string & option) {
    if (name.starts_with("Y_") || name.starts_with("RHOY_") || name.starts_with("OMEGA_") || name == "HRR" ||
        derived::find(name.c_str()) != derived::N_FIELDS) {
        return;
    }
    std::vector<std::string> known = {"RHO"};
    known.insert(known.end(), PRIMITIVE_NAMES.begin(), PRIMITIVE_NAMES.end());
    known.insert(known.end(), CONSERVATIVE_NAMES.begin() + 1, CONSERVATIVE_NAMES.end());
    if (std::find(known.begin(), known.end(), name) != known.end()) return;
    std::vector<std::string> names = known;
    for (const auto & d : derived::FIELDS) names.emplace_back(d.name);
    const std::string like = suggest_value(name, names);
    throw UsageError(option + ": " + name + " is not a variable [statistics] averages" +
                     (like.empty() ? "" : " (did you mean " + like + "?)") + "; it takes " + list_text(known) +
                     ", Y_<species>, RHOY_<species>, HRR, OMEGA_<species> and the derived fields of mallard list "
                     "fields");
}

/** @brief --conditional: an inline table, or an array of them, of [[statistics.conditional]] entries. */
std::vector<Input> conditional_entries(const std::string & text) {
    const Input parsed = parse_input_string("value = " + text, "--conditional");
    const Input & value = parsed.as_table().entries().at("value");
    std::vector<Input> out;
    if (value.is_table()) out.push_back(value);
    if (value.is_array()) {
        for (const Input & item : value.as_array()) {
            if (!item.is_table()) break;
            out.push_back(item);
        }
        if (out.size() != value.as_array().size()) out.clear();
    }
    if (out.empty()) {
        throw UsageError("--conditional takes an inline TOML table ({on = \"MIXTURE_FRACTION\", fields = [\"T\"]}) "
                         "or an array of them, not " + text);
    }
    for (const Input & entry : out) {
        for (const std::string & name : ConditionalStatistics::sampled(entry)) check_variable(name, "--conditional");
    }
    return out;
}

Averages choose_averages(const cli::Args & args) {
    Averages a;
    a.favre = args.has("--favre");
    if (args.has("--conditional")) a.conditional = conditional_entries(args.value_or("--conditional", ""));
    std::vector<std::string> fields = {"RHO"};
    for (const auto & u : velocity_names()) fields.push_back(u);
    fields.insert(fields.end(), {"P", "T"});
    if (!a.conditional.empty() && !a.favre && !args.has("--products")) fields.clear();
    if (args.has("--fields")) fields = split_list(args.value_or("--fields", ""));
    if (fields.empty() && (args.has("--fields") || a.conditional.empty())) throw UsageError("--fields lists no variable");
    const auto add_field = [&](const std::string & name, const std::string & option) {
        check_variable(name, option);
        const auto it = std::find(a.fields.begin(), a.fields.end(), name);
        if (it != a.fields.end()) return static_cast<uint32_t>(it - a.fields.begin());
        a.fields.push_back(name);
        return static_cast<uint32_t>(a.fields.size() - 1);
    };
    for (size_t i = 0; i < fields.size(); i++) {
        if (std::find(fields.begin(), fields.begin() + static_cast<std::ptrdiff_t>(i), fields[i]) !=
            fields.begin() + static_cast<std::ptrdiff_t>(i)) {
            throw UsageError("--fields: " + fields[i] + " is listed twice");
        }
    }
    if (a.favre && std::find(fields.begin(), fields.end(), "RHO") == fields.end()) a.fields.push_back("RHO");
    for (const auto & f : fields) add_field(f, "--fields");
    const auto add_product = [&](uint32_t i, uint32_t j) {
        for (const auto & p : a.products) {
            if ((p.first == i && p.second == j) || (p.first == j && p.second == i)) return false;
        }
        a.products.emplace_back(i, j);
        return true;
    };
    if (args.has("--products")) {
        const std::string text = args.value_or("--products", "");
        for (const std::string & product : text == "none" ? std::vector<std::string>{} : split_list(text)) {
            const size_t star = product.find('*');
            if (star == std::string::npos || product.find('*', star + 1) != std::string::npos) {
                throw UsageError("--products: " + product + " is not of the form A*B");
            }
            const uint32_t i = add_field(product.substr(0, star), "--products");
            if (!add_product(i, add_field(product.substr(star + 1), "--products"))) {
                throw UsageError("--products: " + product + " is listed twice");
            }
        }
    } else {
        for (uint32_t i = 0; i < a.fields.size(); i++) add_product(i, i);
        const std::vector<std::string> u = velocity_names();
        for (size_t d = 0; d < u.size(); d++) {
            for (size_t e = d + 1; e < u.size(); e++) {
                const auto i = std::find(a.fields.begin(), a.fields.end(), u[d]);
                const auto j = std::find(a.fields.begin(), a.fields.end(), u[e]);
                if (i == a.fields.end() || j == a.fields.end()) continue;
                add_product(static_cast<uint32_t>(i - a.fields.begin()), static_cast<uint32_t>(j - a.fields.begin()));
            }
        }
    }
    for (const std::string & d : split_list(args.value_or("--homogeneous", ""))) {
        if (d.size() != 1 || d[0] < 'x' || d[0] > 'z' || a.homogeneous.find(d) != std::string::npos) {
            throw UsageError("--homogeneous takes directions x, y and z, each once, separated by commas, not " +
                             args.value_or("--homogeneous", ""));
        }
        a.homogeneous += d;
    }
    if (args.has("--homogeneous") && a.homogeneous.empty()) throw UsageError("--homogeneous lists no direction");
    if (!a.homogeneous.empty() && a.fields.empty()) {
        throw UsageError("--homogeneous averages fields over directions: give --fields with --conditional");
    }
    if (args.has("--rtol")) {
        a.rtol = parse_number(args.value_or("--rtol", ""), "--rtol");
        if (a.rtol <= 0.0) throw UsageError("--rtol takes a positive number");
    }
    return a;
}

/**
 * @brief The case input of mallard post average: [statistics] of the fields and products, from
 *        t_start at every state read, [output] reference and mixture from --reference and
 *        --mixture, no other output, and a snapshot of the averages unless they are averaged over
 *        homogeneous directions; for a --region defined by the solution, instead of the snapshot,
 *        a probe of it that keeps the time averages of the fields and their products per cell.
 */
Plan prepare_average(Input & input, const cli::Args & args, const std::string & dir, const Averages & a, double t_start,
                     bool solution) {
    Plan plan;
    auto & top = input.as_table().entries();
    for (const char * key : {"write_data", "forces", "integrals", "statistics", "initialize", "probes"}) top.erase(key);
    if (!top.contains("output") || !top.at("output").is_table()) top["output"] = Input(Input::table_type{});
    auto & output = top.at("output").as_table().entries();
    output["run_log"] = Input("");
    output["report"] = Input("");
    output["health"] = Input(false);
    output.erase("write_stencils");
    if (args.has("--reference")) output["reference"] = inline_table(args.value_or("--reference", ""), "--reference");
    if (args.has("--mixture")) output["mixture"] = inline_table(args.value_or("--mixture", ""), "--mixture");
    std::vector<std::string> products;
    for (const auto & [i, j] : a.products) products.push_back(a.fields[i] + "*" + a.fields[j]);
    Input::table_type statistics;
    statistics["fields"] = string_array(a.fields);
    statistics["products"] = string_array(solution ? std::vector<std::string>{} : products);
    statistics["t_start"] = Input(t_start);
    statistics["interval"] = Input(1);
    if (!a.conditional.empty()) {
        Input::array_type entries;
        for (Input entry : a.conditional) {
            auto & e = entry.as_table().entries();
            if (!e.contains("file")) {
                e["file"] = Input(under(dir, ConditionalStatistics::default_file(ConditionalStatistics::on_of(entry))));
            }
            plan.conditional.push_back(e.at("file").as_string());
            entries.push_back(entry);
        }
        statistics["conditional"] = Input(entries);
    }
    top["statistics"] = Input(statistics);
    if (solution) {
        const std::string name = args.value_or("--name", "average");
        Input::table_type probe;
        probe["name"] = Input(name);
        probe["region"] = region_value(args.value_or("--region", ""));
        probe["fields"] = string_array(a.fields);
        probe["average"] = Input(true);
        probe["reductions"] = string_array({"integral", "mean"});
        probe["interval"] = Input(1);
        top["probes"] = Input(Input::array_type{Input(probe)});
        plan.probes.push_back(name);
        if (a.homogeneous.empty()) plan.files.push_back(under(dir, name + "_reductions.csv"));
        return plan;
    }
    if (!a.homogeneous.empty() || a.fields.empty()) return plan;
    const std::string format = args.value_or(
        "--snapshot", have_hdf5() && (comm::size() == 1 || have_parallel_hdf5()) ? "vtkhdf" : "vtu");
    if (format != "vtkhdf" && format != "vtu") throw UsageError("--snapshot takes vtkhdf or vtu, not " + format);
    Input::table_type entry;
    plan.snapshot_prefix = under(dir, args.value_or("--name", "average"));
    entry["prefix"] = Input(plan.snapshot_prefix);
    entry["fields"] = string_array(a.variables());
    entry["interval"] = Input(1);
    entry["format"] = Input(format);
    if (args.has("--region")) entry["region"] = region_value(args.value_or("--region", ""));
    top["write_data"] = Input(Input::array_type{Input(entry)});
    plan.files.push_back(plan.snapshot_prefix + (format == "vtkhdf" ? ".vtkhdf.series" : ".pvd"));
    plan.files.push_back(plan.snapshot_prefix + ".vtkhdf");
    return plan;
}

/** @brief Whether a region's value, or a region of [regions] it names, has a part of type where or isosurface. */
bool has_solution_part(const Input & value, const Input * names, std::vector<std::string> & named) {
    if (value.is_string()) {
        const std::string & name = value.as_string();
        if (!names || !names->as_table().entries().contains(name) ||
            std::find(named.begin(), named.end(), name) != named.end()) {
            return false;
        }
        named.push_back(name);
        return has_solution_part(names->as_table().entries().at(name), names, named);
    }
    if (value.is_array()) {
        for (const Input & item : value.as_array()) {
            if (has_solution_part(item, names, named)) return true;
        }
        return false;
    }
    if (!value.is_table()) return false;
    for (const auto & [key, item] : value.as_table().entries()) {
        if (key == "type" && item.is_string() && (item.as_string() == "where" || item.as_string() == "isosurface")) {
            return true;
        }
        if (has_solution_part(item, names, named)) return true;
    }
    return false;
}

/**
 * @brief Whether a --region follows the solution, before the mesh is read: a region that names
 *        regions of the mesh does when it has a part defined by the solution (checked once the mesh
 *        is built).
 */
bool follows_solution(const Input & input, const Input & value) {
    const Input * names = region::named_regions(input);
    try {
        return region::read(value, "--region", names).solution();
    } catch (const InputError &) {
        std::vector<std::string> named;
        return has_solution_part(value, names, named);
    }
}

/**
 * @brief The products a --region defined by the solution averages, as indices into the fields: the
 *        covariances' pairs, then with --favre RHO times each Favre field and RHO times each Favre product.
 */
std::vector<std::vector<uint32_t>> region_products(const Averages & a) {
    std::vector<std::vector<uint32_t>> out;
    for (const auto & [i, j] : a.products) out.push_back({i, j});
    if (!a.favre) return out;
    const uint32_t rho = static_cast<uint32_t>(std::find(a.fields.begin(), a.fields.end(), "RHO") - a.fields.begin());
    for (const uint32_t k : a.favre_fields()) out.push_back({rho, k});
    for (const auto & [i, j] : a.favre_products()) out.push_back({rho, i, j});
    return out;
}

struct RegionColumn {
    std::string name;
    Dimension dimension;
    double value = 0.0;
};

/**
 * @brief Over a --region defined by the solution, from the time averages of its probe per cell
 *        (rank 0): its mean measure, the time averages of the integrals of the fields and of the
 *        products (INTEGRAL_MEAN_), the means (MEAN_MEAN_: mean integral over mean measure), and the
 *        covariances and Favre averages of these means, as the per-cell averages name them.
 */
std::vector<RegionColumn> region_columns(const Averages & a, const Probes::CellAverages & c) {
    const size_t n_cells = c.weights.size(), n_fields = a.fields.size();
    const size_t n_products = n_cells == 0 ? 0 : c.products.size() / n_cells;
    double measure = 0.0;
    std::vector<double> integral(n_fields, 0.0), product(n_products, 0.0);
    for (size_t i = 0; i < n_cells; i++) {
        measure += c.weights[i];
        for (size_t k = 0; k < n_fields; k++) integral[k] += c.values[i * c.n_columns + k];
        for (size_t m = 0; m < n_products; m++) product[m] += c.products[i * n_products + m];
    }
    if (!(measure > 0.0)) throw std::runtime_error("--region is empty in every snapshot averaged");
    std::vector<Dimension> d;
    for (const auto & f : a.fields) d.push_back(field_units::describe(f).dimension);
    std::vector<double> mean(n_fields);
    for (size_t k = 0; k < n_fields; k++) mean[k] = integral[k] / measure;
    std::vector<RegionColumn> out = {{c.measure, c.measure_dimension, measure}};
    for (size_t k = 0; k < n_fields; k++) {
        out.push_back({"INTEGRAL_MEAN_" + a.fields[k], d[k].times(c.measure_dimension), integral[k]});
    }
    for (size_t k = 0; k < n_fields; k++) out.push_back({"MEAN_MEAN_" + a.fields[k], d[k], mean[k]});
    std::vector<double> cov(a.products.size());
    for (size_t p = 0; p < a.products.size(); p++) {
        const auto [i, j] = a.products[p];
        out.push_back({"INTEGRAL_MEAN_" + a.product(a.products[p]), d[i].times(d[j]).times(c.measure_dimension),
                       product[p]});
        cov[p] = product[p] / measure - mean[i] * mean[j];
    }
    for (size_t p = 0; p < a.products.size(); p++) {
        out.push_back({"COV_" + a.product(a.products[p]), d[a.products[p].first].times(d[a.products[p].second]), cov[p]});
    }
    for (const uint32_t p : a.variances()) {
        const uint32_t i = a.products[p].first;
        out.push_back({"RMS_" + a.fields[i], d[i], std::sqrt(std::max(0.0, cov[p]))});
    }
    if (!a.favre) return out;
    const std::vector<uint32_t> fields = a.favre_fields();
    const std::vector<std::pair<uint32_t, uint32_t>> products = a.favre_products();
    const size_t rho = static_cast<size_t>(std::find(a.fields.begin(), a.fields.end(), "RHO") - a.fields.begin());
    std::vector<double> favre(n_fields, 0.0);
    for (size_t k = 0; k < fields.size(); k++) {
        favre[fields[k]] = product[a.products.size() + k] / integral[rho];
        out.push_back({"FAVRE_MEAN_" + a.fields[fields[k]], d[fields[k]], favre[fields[k]]});
    }
    for (size_t q = 0; q < products.size(); q++) {
        const auto [i, j] = products[q];
        out.push_back({"FAVRE_COV_" + a.product(products[q]), d[i].times(d[j]),
                       product[a.products.size() + fields.size() + q] / integral[rho] - favre[i] * favre[j]});
    }
    return out;
}

/** @brief Writes the averages over a --region defined by the solution as a CSV row at (step, t), as probes do. */
void write_region_columns(const std::vector<RegionColumn> & columns, uint64_t step, double t, const std::string & path) {
    fs::create_directories(fs::path(path).parent_path());
    std::ofstream out(path);
    std::vector<Dimension> units = {dim::none, dim::time};
    out << "step,t";
    for (const RegionColumn & c : columns) {
        out << "," << c.name;
        units.push_back(c.dimension);
    }
    out << "\n" << field_units::csv_line(units) << "\n" << provenance::csv_comment() << "\n";
    out << step << "," << std::setprecision(std::numeric_limits<double>::max_digits10) << t;
    for (const RegionColumn & c : columns) out << "," << c.value;
    out << "\n";
    if (!out) throw std::runtime_error("cannot write " + path);
}

/**
 * @brief The per-cell columns of a profile over homogeneous directions of a --region defined by the
 *        solution, on rank 0 in global cell order (empty elsewhere): MEAN_ = mean w q / mean w,
 *        COV_ and the Favre ones likewise, so that homogeneous::average weighing each cell by mean w
 *        (and by mean w RHO for Favre columns) gives the region's averages per row.
 */
std::vector<homogeneous::Column> region_cell_columns(const Averages & a, const Probes::CellAverages & c,
                                                     std::vector<double> & density) {
    const size_t n_cells = comm::is_root() ? c.weights.size() : 0, n_fields = a.fields.size();
    const size_t n_products = n_cells == 0 ? 0 : c.products.size() / n_cells;
    std::vector<homogeneous::Column> columns;
    columns.reserve(n_fields + a.products.size() + (a.favre ? a.favre_fields().size() + a.favre_products().size() : 0));
    const auto add = [&](const std::string & name, bool favre, int32_t mean_a, int32_t mean_b) {
        homogeneous::Column col;
        col.name = name;
        col.favre = favre;
        col.mean_a = mean_a;
        col.mean_b = mean_b;
        col.values.assign(n_cells, 0.0);
        columns.push_back(std::move(col));
        return &columns.back().values;
    };
    const auto per_weight = [&](size_t i, double x) { return c.weights[i] > 0.0 ? x / c.weights[i] : 0.0; };
    for (size_t k = 0; k < n_fields; k++) {
        std::vector<double> & v = *add("MEAN_" + a.fields[k], false, -1, -1);
        for (size_t i = 0; i < n_cells; i++) v[i] = per_weight(i, c.values[i * c.n_columns + k]);
    }
    for (size_t p = 0; p < a.products.size(); p++) {
        const auto [ia, ib] = a.products[p];
        std::vector<double> & v = *add("COV_" + a.product(a.products[p]), false, static_cast<int32_t>(ia),
                                      static_cast<int32_t>(ib));
        for (size_t i = 0; i < n_cells; i++) {
            v[i] = per_weight(i, c.products[i * n_products + p]) - columns[ia].values[i] * columns[ib].values[i];
        }
    }
    density.clear();
    if (!a.favre) return columns;
    const size_t rho = static_cast<size_t>(std::find(a.fields.begin(), a.fields.end(), "RHO") - a.fields.begin());
    density = columns[rho].values;
    const std::vector<uint32_t> fields = a.favre_fields();
    const std::vector<std::pair<uint32_t, uint32_t>> products = a.favre_products();
    const size_t first = columns.size();
    const auto per_mass = [&](size_t i, double x) {
        const double m = c.values[i * c.n_columns + rho];
        return m > 0.0 ? x / m : 0.0;
    };
    for (size_t k = 0; k < fields.size(); k++) {
        std::vector<double> & v = *add("FAVRE_MEAN_" + a.fields[fields[k]], true, -1, -1);
        for (size_t i = 0; i < n_cells; i++) v[i] = per_mass(i, c.products[i * n_products + a.products.size() + k]);
    }
    const auto favre_column = [&](uint32_t f) {
        return first + static_cast<size_t>(std::find(fields.begin(), fields.end(), f) - fields.begin());
    };
    for (size_t q = 0; q < products.size(); q++) {
        const size_t ia = favre_column(products[q].first), ib = favre_column(products[q].second);
        std::vector<double> & v = *add("FAVRE_COV_" + a.product(products[q]), true, static_cast<int32_t>(ia),
                                      static_cast<int32_t>(ib));
        for (size_t i = 0; i < n_cells; i++) {
            v[i] = per_mass(i, c.products[i * n_products + a.products.size() + fields.size() + q]) -
                   columns[ia].values[i] * columns[ib].values[i];
        }
    }
    return columns;
}

/** @brief The centers of every cell of the mesh, on rank 0 in global cell order (empty elsewhere). */
std::vector<std::array<double, N_DIM>> global_cell_centers(const Mesh & mesh) {
    std::vector<uint64_t> ids;
    std::vector<double> coords;
    for (uint32_t c = 0; c < mesh.n_owned(); c++) {
        ids.push_back(mesh.h_global_cell(c));
        FOR_I_DIM coords.push_back(double(mesh.h_cell_coords(c, i)));
    }
    if (mesh.n_global_cells > 0) {
        ids = comm::gatherv(ids);
        coords = comm::gatherv(coords);
    }
    std::vector<std::array<double, N_DIM>> out(comm::is_root() ? ids.size() : 0);
    for (size_t k = 0; k < out.size(); k++) FOR_I_DIM out[ids[k]][i] = coords[k * N_DIM + i];
    return out;
}

/** @brief Each owned cell's weight in averages over homogeneous directions: its volume, times its fraction of --region. */
std::vector<double> cell_weights(const cli::Args & args, const Input & input, const Mesh & mesh) {
    std::vector<double> w(mesh.n_owned());
    for (uint32_t c = 0; c < mesh.n_owned(); c++) w[c] = double(mesh.h_cell_measure(c));
    if (!args.has("--region")) return w;
    region::Regions regions(input, mesh);
    const Input value = region_value(args.value_or("--region", ""));
    region::require_full_dimension(regions.get(value, "--region"), value, "--region");
    const std::vector<double> & fractions = regions.fractions(value, "--region");
    for (uint32_t c = 0; c < mesh.n_owned(); c++) w[c] *= fractions[c];
    double total = 0.0;
    for (const double x : w) total += x;
    if (comm::allreduce(total, comm::Op::SUM) <= 0.0) throw std::runtime_error("--region contains no part of any cell");
    return w;
}

std::vector<std::array<double, N_DIM>> cell_centers(const Mesh & mesh) {
    std::vector<std::array<double, N_DIM>> out(mesh.n_owned());
    for (uint32_t c = 0; c < mesh.n_owned(); c++) FOR_I_DIM out[c][i] = double(mesh.h_cell_coords(c, i));
    return out;
}

/** @brief RMS_<a> = sqrt(COV_a_a) of every averaged covariance of a field with itself, as columns of the profile. */
void add_rms(homogeneous::Profile & p) {
    const size_t n = p.names.size();
    std::vector<std::pair<std::string, size_t>> rms;
    for (size_t j = 0; j < n; j++) {
        const std::string & name = p.names[j];
        if (!name.starts_with("COV_")) continue;
        const std::string body = name.substr(4);
        const size_t k = body.size() / 2;
        if (body.size() % 2 == 1 && body[k] == '_' && body.substr(0, k) == body.substr(k + 1)) {
            rms.emplace_back("RMS_" + body.substr(0, k), j);
        }
    }
    if (rms.empty()) return;
    std::vector<double> values;
    for (size_t r = 0; r < p.rows(); r++) {
        for (size_t j = 0; j < n; j++) values.push_back(p.values[r * n + j]);
        for (const auto & entry : rms) values.push_back(std::sqrt(std::max(0.0, p.values[r * n + entry.second])));
    }
    for (const auto & entry : rms) p.names.push_back(entry.first);
    p.values = std::move(values);
}

std::string json_strings(const std::vector<std::string> & items) {
    std::string out = "[";
    for (const auto & s : items) out += (out.size() > 1 ? "," : "") + json::quote(s);
    return out + "]";
}

/** @brief Where a profile comes from, for its metadata: the command and the snapshots it averaged. */
std::string profile_source(const std::vector<Selected> & selected, const std::string & homogeneous, const bool statistics) {
    std::string axes;
    for (const char d : homogeneous) axes += std::string(axes.empty() ? "" : ",") + d;
    std::string text = std::string("mallard post average") + (statistics ? " --statistics" : "") + " --homogeneous " +
                       axes + " of ";
    const output::Snapshot & first = selected.front().snapshot, & last = selected.back().snapshot;
    if (selected.size() == 1) return text + first.file + " at t = " + seconds(first.t) + " s";
    return text + count(selected.size(), "snapshot") + ", " + first.file + " at t = " + seconds(first.t) + " s to " +
           last.file + " at t = " + seconds(last.t) + " s";
}

/**
 * @brief The "# mallard-profile" metadata of a profile (docs/guide/boundary_conditions.md#profile-files-metadata-and-rescaling):
 *        its coordinates, the SI unit of each column of a case in SI units (none for a nondimensional case, so that
 *        rescaling it is an error), and its source.
 */
std::string profile_metadata(const homogeneous::Profile & p, const Input & input, const std::string & source) {
    json::Object units;
    if (find_value_or<std::string>(input, "physics", "units", "SI") == "SI") {
        for (const std::string & a : p.axes) units.add(a, std::string("m"));
        units.add("N_CELLS", std::string("1"));
        for (const std::string & name : p.names) {
            const std::optional<FieldDescription> f = field_units::find(name);
            if (!f || !f->non_si_units.empty()) continue;
            units.add(name, f->dimension.same_as(dim::none) ? std::string("1") : f->dimension.symbol());
        }
    }
    json::Object o;
    o.raw("coordinates", json_strings(p.axes));
    if (!units.empty()) o.raw("units", units.str());
    return o.add("source", source).raw("transforms", "[]").str();
}

/** @brief Writes the profile to OUTPUT/NAME.csv (rank 0); its path. */
std::string write_profile(homogeneous::Profile & p, const cli::Args & args, const std::string & dir, const Input & input,
                          const std::string & source) {
    const std::string path = under(dir, args.value_or("--name", "average") + ".csv");
    p.metadata = profile_metadata(p, input, source);
    if (!comm::is_root()) return path;
    fs::create_directories(dir);
    std::ofstream out(path);
    out << p.csv();
    if (!out) throw std::runtime_error("cannot write " + path);
    return path;
}

std::string directions_text(const std::string & directions) {
    std::vector<std::string> out;
    for (const char d : directions) out.emplace_back(1, d);
    return list_text(out);
}

void print_profile(const homogeneous::Profile & p, const std::string & path, const std::string & homogeneous,
                   const std::string & weights) {
    logging::section("Profile", count(p.rows(), "row"));
    item("Averaged over", directions_text(homogeneous) + ", weighted by " + weights + "; a row per position in " +
                              list_text(p.axes));
    item("Columns", list_text(p.names));
    item("Written", path);
}

/** @brief The owned cells of a case's mesh, read without setting the case up. */
struct OwnedCells {
    std::vector<uint64_t> global;  // global ids
    std::vector<std::array<double, N_DIM>> centers;
    std::vector<double> weights;  // cell_weights
    uint64_t n_global = 0;
};

/** @brief The owned cells of the case's mesh, with the weights of cell_weights; faces only for --region and curved cells. */
OwnedCells owned_cells(const cli::Args & args, const Input & input) {
    Input setup(Input::table_type{});
    for (const char * key : {"mesh", "periodic", "regions"}) {
        if (input.contains(key)) setup.as_table()[key] = input.at(key);
    }
    const bool axisymmetric = find_value_or<bool>(input, "physics", "axisymmetric", false);
    OwnedCells out;
    std::ostringstream quiet;
    std::streambuf * const stdout_buffer = std::cout.rdbuf(quiet.rdbuf());
    struct Restore {
        std::streambuf * out;
        ~Restore() { std::cout.rdbuf(out); }
    } restore{stdout_buffer};
    const MeshBlock block = read_mesh_block(setup);
    const bool curved = comm::allreduce(uint32_t(!block.face_high_order_offsets.empty()), comm::Op::MAX) > 0;
    if (args.has("--region") || curved) {
        const std::shared_ptr<Mesh> mesh = remap::source_mesh(setup, 1);
        if (axisymmetric) mesh->make_axisymmetric();
        out.n_global = mesh->n_global_cells > 0 ? mesh->n_global_cells : mesh->n_cells;
        for (uint32_t i = 0; i < mesh->n_owned(); i++) out.global.push_back(mesh->h_global_cell(i));
        out.centers = cell_centers(*mesh);
        out.weights = cell_weights(args, input, *mesh);
        return out;
    }
    out.n_global = comm::allreduce(block.n_cells(), comm::Op::SUM);
    for (const CellGeometry & g : block_cell_geometry(block, axisymmetric)) {
        out.global.push_back(block.first_cell + out.global.size());
        std::array<double, N_DIM> x;
        FOR_I_DIM x[i] = double(g.centroid[i]);
        out.centers.push_back(x);
        out.weights.push_back(double(g.measure));
    }
    return out;
}

/**
 * @brief mallard post average --statistics: the [statistics] fields one snapshot holds (MEAN_,
 *        COV_, FAVRE_MEAN_, FAVRE_COV_), averaged over homogeneous directions, on the case's mesh.
 */
int average_statistics(const cli::Args & args, const std::string & dir, const std::string & report) {
    for (const char * option : {"--fields", "--products", "--favre", "--t-start", "--snapshot", "--reference", "--mixture"}) {
        if (args.has(option)) {
            throw UsageError(std::string(option) + " does not apply to --statistics, which averages the time "
                             "averages the file holds");
        }
    }
    const Averages a = choose_averages(args);
    if (a.homogeneous.empty()) {
        throw UsageError("--statistics needs --homogeneous: the [statistics] fields are time averages already");
    }
    const std::vector<output::Contents> files = open_files(args, "average");
    const std::vector<Selected> selected = select(files, args);
    if (selected.size() > 1) {
        throw UsageError("--statistics averages the [statistics] fields of one snapshot, and " +
                         count(selected.size()) + " are selected: choose one with --latest, --steps or --times");
    }
    const Selected & e = selected.front();
    const output::Contents & c = files[e.file];
    std::string case_from;
    const Input input = case_input(args, files[0], case_from);
    const OwnedCells cells = owned_cells(args, input);
    const std::vector<uint64_t> & global = cells.global;
    const std::vector<std::array<double, N_DIM>> & centers = cells.centers;
    const std::vector<double> & weights = cells.weights;
    const uint64_t n_global = cells.n_global;
    const uint32_t n_owned = static_cast<uint32_t>(global.size());
    std::vector<homogeneous::Column> columns;
    const auto index = [&](const std::string & name) {
        for (size_t j = 0; j < columns.size(); j++) {
            if (columns[j].name == name) return static_cast<int32_t>(j);
        }
        return int32_t(-1);
    };
    for (const std::string prefix : {"MEAN_", "FAVRE_MEAN_", "COV_", "FAVRE_COV_"}) {
        for (const output::Field & f : c.fields) {
            if (!f.name.starts_with(prefix)) continue;
            const std::vector<double> values = output::read(c, f.name, e.index);
            if (values.size() != n_global * f.components) {
                throw std::runtime_error(c.path + " has " + count(values.size() / f.components, "cell") + ", but the "
                                         "case's mesh has " + count(n_global) + ": give the input of the run that "
                                         "wrote it (-i)");
            }
            for (uint32_t d = 0; d < f.components && d < N_DIM; d++) {
                homogeneous::Column col;
                col.name = f.components == 1 ? f.name : f.name + "_" + "XYZ"[d];
                col.favre = prefix.starts_with("FAVRE_");
                col.values.resize(n_owned);
                for (uint32_t i = 0; i < n_owned; i++) {
                    col.values[i] = values[global[i] * f.components + d];
                }
                columns.push_back(std::move(col));
            }
        }
    }
    if (columns.empty()) {
        throw std::runtime_error(c.path + " holds no [statistics] fields (MEAN_, COV_): average its states "
                                 "without --statistics, or write them with fields = [\"MEAN_*\", \"COV_*\"]");
    }
    // COV_<a>_<b> pairs with MEAN_<a> and MEAN_<b> where the file holds both
    for (homogeneous::Column & col : columns) {
        const std::string cov = col.favre ? "FAVRE_COV_" : "COV_", mean = col.favre ? "FAVRE_MEAN_" : "MEAN_";
        if (!col.name.starts_with(cov)) continue;
        const std::string body = col.name.substr(cov.size());
        for (size_t k = 1; k + 1 < body.size(); k++) {
            if (body[k] != '_') continue;
            const int32_t i = index(mean + body.substr(0, k)), j = index(mean + body.substr(k + 1));
            if (i >= 0 && j >= 0) {
                col.mean_a = i;
                col.mean_b = j;
                break;
            }
        }
    }
    std::vector<double> density;
    if (std::any_of(columns.begin(), columns.end(), [](const auto & col) { return col.favre; })) {
        const int32_t rho = index("MEAN_RHO");
        if (rho < 0) throw std::runtime_error(c.path + " holds Favre averages but not MEAN_RHO, which weighs them");
        density = columns[static_cast<size_t>(rho)].values;
    }
    homogeneous::Profile profile = homogeneous::average(centers, weights, density,
                                                        columns, a.homogeneous, a.rtol);
    add_rms(profile);
    const std::string path = write_profile(profile, args, dir, input, profile_source(selected, a.homogeneous, true));
    if (!comm::is_root()) return 0;
    if (report == "json") {
        json::Object o;
        o.add("file", c.path).add("input", case_from).raw("snapshot", snapshot_json(c, e));
        o.add("homogeneous", a.homogeneous).add("rows", profile.rows()).raw("columns", json_strings(profile.names));
        o.raw("written", json_strings({path}));
        std::cout << o.str() << "\n";
        return 0;
    }
    logging::section("Average");
    item("File", c.path + " (" + c.format + ")");
    item("Case", case_from);
    item("Snapshot", "t = " + seconds(e.snapshot.t) + " s, step " + std::to_string(e.step) +
                         (e.step_recorded ? "" : " (its position: the file records no step)"));
    item("Averaged", "its [statistics] fields, over space only");
    print_profile(profile, path, a.homogeneous, "cell volume");
    return 0;
}

int average(const cli::Args & args) {
    const std::string dir = args.value_or("--output", "average");
    const std::string report = args.value_or("--format", "text");
    if (report != "text" && report != "json") throw UsageError("--format takes text or json, not " + report);
    if (args.has("--statistics")) return average_statistics(args, dir, report);
    const Averages a = choose_averages(args);
    if (!a.homogeneous.empty() && args.has("--snapshot")) {
        throw UsageError("--snapshot does not apply to --homogeneous, which writes a CSV profile");
    }
    const std::vector<output::Contents> files = open_files(args, "average");
    size_t n_available = 0;
    for (const auto & c : files) n_available += c.snapshots.size();
    const std::vector<Selected> selected = select(files, args);
    for (size_t k = 1; k < selected.size(); k++) {
        if (selected[k].snapshot.t <= selected[k - 1].snapshot.t) {
            throw std::runtime_error(selected[k].snapshot.file + " (t = " + seconds(selected[k].snapshot.t) +
                                     " s) follows " + selected[k - 1].snapshot.file + " (t = " +
                                     seconds(selected[k - 1].snapshot.t) + " s): give the snapshots in increasing "
                                     "time, each once");
        }
    }
    const double t_first = selected.front().snapshot.t;
    double t_start = 0.0;
    if (args.has("--t-start")) {
        t_start = parse_number(args.value_or("--t-start", ""), "--t-start");
        if (t_start >= t_first) {
            throw UsageError("--t-start must come before the first snapshot (t = " + seconds(t_first) + " s), where "
                             "its weight starts");
        }
    } else if (selected.size() < 2) {
        throw UsageError("one snapshot has no time since a previous one to weigh it by: give --t-start");
    } else {
        t_start = t_first - (selected[1].snapshot.t - t_first);
    }

    std::string case_from;
    Input input = case_input(args, files[0], case_from);
    const Input region = args.has("--region") ? region_value(args.value_or("--region", "")) : Input();
    const bool solution = args.has("--region") && follows_solution(input, region);
    if (solution && args.has("--snapshot")) {
        throw UsageError("--snapshot does not apply to a --region defined by the solution, whose time averages are "
                         "integrals over it, written to a CSV file");
    }
    if (solution && args.has("--conditional")) {
        throw UsageError("--conditional does not apply to a --region defined by the solution, whose time averages are "
                         "integrals over it");
    }
    const Plan plan = prepare_average(input, args, dir, a, t_start, solution);

    std::ostringstream quiet;
    std::streambuf * const out = std::cout.rdbuf(quiet.rdbuf());
    struct Restore {
        std::streambuf * out;
        ~Restore() { std::cout.rdbuf(out); }
    } restore{out};
    if (comm::is_root()) fs::create_directories(dir);
    const auto since = fs::file_time_type::clock::now() - std::chrono::seconds(1);
    Solver solver;
    size_t current = 0;
    solver.set_state_reader([&](const Mesh & mesh) {
        try {
            return read_state(files[selected[current].file], selected[current], mesh);
        } catch (const std::exception & e) {
            throw std::runtime_error(selected[current].snapshot.file + ": " + e.what());
        }
    });
    const std::vector<uint32_t> variances = solution ? std::vector<uint32_t>{} : a.variances();
    const std::vector<uint32_t> favre_fields = a.favre_fields();
    const std::vector<std::pair<uint32_t, uint32_t>> favre_products = a.favre_products();
    Kokkos::View<rtype **, Kokkos::LayoutLeft, Kokkos::HostSpace> rms;
    std::unique_ptr<FavreAverage> favre;
    solver.set_output_data([&](const Mesh & mesh, std::vector<Data> & data) {
        rms = decltype(rms)("rms", mesh.n_cells, variances.size());
        for (size_t k = 0; k < variances.size(); k++) {
            data.emplace_back("RMS_" + a.fields[a.products[variances[k]].first], Kokkos::subview(rms, Kokkos::ALL(), k));
        }
        if (!a.favre || solution) return;
        std::vector<std::string> fields;
        std::vector<uint32_t> column(a.fields.size());
        for (const uint32_t i : favre_fields) {
            column[i] = static_cast<uint32_t>(fields.size());
            fields.push_back(a.fields[i]);
        }
        std::vector<std::pair<uint32_t, uint32_t>> products;
        for (const auto & [i, j] : favre_products) products.emplace_back(column[i], column[j]);
        favre = std::make_unique<FavreAverage>(fields, products, solver.get_species_names(), solver.derived_selection,
                                               mesh.n_cells);
        favre->register_data(data);
    });
    {
        // A region of the solution writes no file through the solver: post average writes its averages
        struct Files {
            bool on;
            ~Files() { set_output_files_enabled(on); }
        } files_on{output_files_enabled()};
        if (solution) set_output_files_enabled(false);
        solver.init(input);
    }
    const auto hash = [](const std::string & block) { return provenance::find_string(block, "mesh", "sha256"); };
    const std::string then = hash(files[0].run), now = hash(provenance::json());
    if (comm::is_root() && !then.empty() && !now.empty() && then != now) {
        logging::warning(diagnostic_code::MESH_DIFFERS,
                         files[0].path + " was written on a mesh file of other contents (the sha256 in its run block "
                                         "differs) with as many cells: check that the case's mesh is the run's.");
    }
    const Mesh & mesh = *solver.get_mesh();
    const std::string name = args.value_or("--name", "average");
    if (args.has("--region")) {
        region::Regions regions(input, mesh);
        const region::Region & r = regions.get(region, "--region");
        if (r.solution() != solution) {
            throw std::runtime_error("--region " + r.summary() + (r.solution() ? " is" : " is not") +
                                     " defined by the solution, unlike what its input gave before the mesh was read");
        }
        if (solution && !a.homogeneous.empty()) region::require_full_dimension(r, region, "--region");
        if (solution) {
            std::vector<std::vector<std::string>> products;
            for (const auto & factors : region_products(a)) {
                products.emplace_back();
                for (const uint32_t i : factors) products.back().push_back(a.fields[i]);
            }
            solver.get_probes().average_products(name, products);
        }
    }
    std::vector<double> weights;
    rtype t_last = static_cast<rtype>(t_start);
    for (current = 0; current < selected.size(); current++) {
        try {
            const CellSampler sampler = solver.sample_statistics_of_state(current > 0);
            const rtype w = solver.get_time() - t_last;
            t_last = solver.get_time();
            weights.push_back(double(w));
            if (favre) favre->sample(w, sampler, mesh.n_owned());
        } catch (const std::exception & e) {
            const std::string what = e.what();
            if (what.starts_with(selected[current].snapshot.file)) throw;
            throw std::runtime_error(selected[current].snapshot.file + ": " + what);
        }
    }
    const Statistics & statistics = solver.get_statistics();
    const auto & means = statistics.host_means();
    const auto & cov = statistics.host_covariances();
    for (size_t k = 0; k < variances.size(); k++) {
        for (uint32_t c = 0; c < mesh.n_cells; c++) rms(c, k) = std::sqrt(std::max(0.0_r, cov(c, variances[k])));
    }
    if (favre) favre->copy_device_to_host();

    homogeneous::Profile profile;
    std::string profile_path;
    if (solution) {
        const Probes::CellAverages averages = solver.get_probes().cell_averages(name);
        if (a.homogeneous.empty()) {
            if (comm::is_root()) {
                write_region_columns(region_columns(a, averages), solver.get_step(), double(solver.get_time()),
                                     plan.files.front());
            }
        } else {
            std::vector<double> density;
            const std::vector<homogeneous::Column> columns = region_cell_columns(a, averages, density);
            const std::vector<double> region_weights = comm::is_root() ? averages.weights : std::vector<double>{};
            profile = homogeneous::average(global_cell_centers(mesh), region_weights, density, columns, a.homogeneous, a.rtol);
            add_rms(profile);
            profile_path = write_profile(profile, args, dir, input, profile_source(selected, a.homogeneous, false));
        }
    } else if (a.homogeneous.empty() && !a.fields.empty()) {
        solver.write_output_of_state(false);
    } else if (!a.conditional.empty()) {
        statistics.write(solver.get_step(), solver.get_time(), snapshot_block::current_reason(true));
    }
    if (!solution && !a.homogeneous.empty()) {
        std::vector<homogeneous::Column> columns;
        const auto add_column = [&](const std::string & column, const auto & view, uint32_t k, bool is_favre) {
            homogeneous::Column col;
            col.name = column;
            col.favre = is_favre;
            col.values.resize(mesh.n_owned());
            for (uint32_t c = 0; c < mesh.n_owned(); c++) col.values[c] = double(view(c, k));
            columns.push_back(std::move(col));
        };
        for (uint32_t i = 0; i < a.fields.size(); i++) add_column("MEAN_" + a.fields[i], means, i, false);
        for (uint32_t p = 0; p < a.products.size(); p++) {
            add_column("COV_" + a.product(a.products[p]), cov, p, false);
            columns.back().mean_a = static_cast<int32_t>(a.products[p].first);
            columns.back().mean_b = static_cast<int32_t>(a.products[p].second);
        }
        std::vector<double> density;
        if (favre) {
            const int32_t first = static_cast<int32_t>(columns.size());
            const auto favre_column = [&](uint32_t i) {
                return first + static_cast<int32_t>(std::find(favre_fields.begin(), favre_fields.end(), i) -
                                                    favre_fields.begin());
            };
            for (uint32_t k = 0; k < favre_fields.size(); k++) {
                add_column("FAVRE_MEAN_" + a.fields[favre_fields[k]], favre->host_means(), k, true);
            }
            for (uint32_t p = 0; p < favre_products.size(); p++) {
                add_column("FAVRE_COV_" + a.product(favre_products[p]), favre->host_covariances(), p, true);
                columns.back().mean_a = favre_column(favre_products[p].first);
                columns.back().mean_b = favre_column(favre_products[p].second);
            }
            const auto rho = std::find(a.fields.begin(), a.fields.end(), "RHO");
            density = columns[static_cast<size_t>(rho - a.fields.begin())].values;
        }
        profile = homogeneous::average(cell_centers(mesh), cell_weights(args, input, mesh), density, columns,
                                       a.homogeneous, a.rtol);
        add_rms(profile);
        profile_path = write_profile(profile, args, dir, input, profile_source(selected, a.homogeneous, false));
    }
    comm::barrier();
    std::cout.rdbuf(out);
    if (!comm::is_root()) return 0;
    const std::vector<Written> written =
        a.homogeneous.empty() && !a.fields.empty() ? read_written(plan, since) : std::vector<Written>{};
    std::vector<std::string> products;
    for (const auto & [i, j] : a.products) products.push_back(a.fields[i] + "*" + a.fields[j]);
    std::vector<std::string> paths;
    for (const Written & w : written) {
        paths.push_back(w.contents.path);
        for (const output::Snapshot & snapshot : w.contents.snapshots) {
            if (snapshot.file != w.contents.path) paths.push_back(snapshot.file);
        }
    }
    if (!profile_path.empty()) paths.push_back(profile_path);
    for (const std::string & path : plan.conditional) paths.push_back(path);
    // The window of the means, or of the conditional statistics without them
    double window_start = statistics.average_start(), window_end = statistics.average_end();
    uint64_t samples = statistics.samples();
    if (a.fields.empty() && !statistics.get_conditional().empty()) {
        const ConditionalStatistics::Result r = statistics.get_conditional().front().result();
        window_start = r.t_first;
        window_end = r.t_last;
        samples = r.samples;
    }
    if (report == "json") {
        json::Object o;
        std::vector<std::string> names;
        for (const auto & c : files) names.push_back(c.path);
        o.raw("files", json_strings(names)).add("input", case_from).add("output", dir);
        o.raw("window", json::Object()
                            .add("start", window_start)
                            .add("end", window_end)
                            .add("samples", samples)
                            .str());
        o.raw("fields", json_strings(a.fields)).raw("products", json_strings(products));
        o.add("favre", a.favre).add("homogeneous", a.homogeneous).raw("conditional", json_strings(plan.conditional));
        std::string snaps = "[";
        for (size_t k = 0; k < selected.size(); k++) {
            json::Object s;
            s.raw("snapshot", snapshot_json(files[selected[k].file], selected[k])).add("weight", weights[k]);
            snaps += (snaps.size() > 1 ? "," : "") + s.str();
        }
        o.raw("snapshots", snaps + "]").raw("written", json_strings(paths));
        std::cout << o.str() << "\n";
        return 0;
    }
    logging::section("Average");
    std::vector<std::string> names;
    for (const auto & c : files) names.push_back(c.path + " (" + c.format + ")");
    item(files.size() == 1 ? "File" : "Files", list_text(names));
    item("Case", case_from);
    item("Snapshots", count(selected.size()) + " of " + count(n_available) + ", t = " + seconds(t_first) +
                          (selected.size() > 1 ? " to " + seconds(selected.back().snapshot.t) : "") + " s");
    item("Window", seconds(window_start) + " to " + seconds(window_end) +
                       " s; each snapshot weighs the time since the previous one (the first: since " +
                       (args.has("--t-start") ? "--t-start" : "as long before it as the second is after it") + ")");
    if (!a.fields.empty()) {
        item("Fields", list_text(a.fields));
        item("Covariances", products.empty() ? "none" : list_text(products));
        item("Favre", a.favre ? "means and covariances, weighted by density" : "no (--favre adds them)");
    }
    if (solution) {
        item("Region", "defined by the solution, as it is in each snapshot: the means are mean integrals over its "
                       "mean measure" + std::string(a.homogeneous.empty() ? "" : ", per row of the profile"));
    }
    for (const ConditionalStatistics & c : statistics.get_conditional()) {
        const OutputSummary o = c.summary();
        item("Conditional", o.contents + ", every " + count(o.steps, "step") + " -> " + o.file);
    }
    logging::section("Snapshots", count(selected.size()) + " averaged");
    std::vector<std::vector<std::string>> rows;
    for (size_t i = 0; i < selected.size(); i++) {
        const Selected & e = selected[i];
        rows.push_back({std::to_string(i), seconds(e.snapshot.t), std::to_string(e.step) + (e.step_recorded ? "" : " *"),
                        format("%.6g", weights[i]),
                        fs::path(e.snapshot.file).filename().string() +
                            (e.snapshot.index ? ", index " + std::to_string(e.snapshot.index) : "")});
    }
    logging::table({"#", "t [s]", "step", "weight [s]", "file"}, rows);
    if (!selected.front().step_recorded) logging::line("  *: position in the files, which record no step.");
    if (!a.homogeneous.empty()) {
        print_profile(profile, profile_path, a.homogeneous,
                      solution ? "the time average of the measure of the region in each cell" : "cell volume");
        for (const std::string & path : plan.conditional) item("Written", path);
        return 0;
    }
    logging::section("Written", count(paths.size(), "file"));
    for (const auto & p : paths) logging::line("  " + p);
    print_last(written);
    return 0;
}

/** @brief The premixed flame of one snapshot, from its profile along the direction of propagation. */
struct FlameRow {
    int64_t step = 0;
    double t = 0.0;
    double x_f = 0.0;    // where T is midway between the fresh and burnt temperatures
    double delta = 0.0;     // thermal thickness (T_b - T_u) / max |dT/dx|
    double gradient = 0.0;  // max |dT/dx|
    double S_c = 0.0;    // consumption speed
    double S_d = std::numeric_limits<double>::quiet_NaN();  // displacement speed, from the motion of x_f
    double u_u = 0.0, T_u = 0.0, T_b = 0.0, rho_u = 0.0, Y_u = 0.0, Y_b = 0.0;
    // With --surface: the area of the isotherm of x_f, its projection along the direction, and S_c per unit area
    double A_f = std::numeric_limits<double>::quiet_NaN(), A_p = A_f, S_c_surface = A_f;
};

/** @brief A profile of the flame along the direction of propagation: per row, its position and the plane means. */
struct FlameProfile {
    std::vector<double> x, T, u, rho;
    std::vector<std::vector<double>> Y, omega;  // per species
};

/** @brief The rows of the profile: from the fresh end (the colder one) to the burnt end. */
std::vector<size_t> fresh_to_burnt(const FlameProfile & p) {
    std::vector<size_t> order(p.x.size());
    for (size_t i = 0; i < order.size(); i++) order[i] = p.T.front() <= p.T.back() ? i : order.size() - 1 - i;
    return order;
}

/** @brief Per species, per unit mass [kmol/kg]: the O2 its C and H take to burn, and the O2 its O gives. */
struct Oxygen {
    std::vector<double> takes, gives;
};

Oxygen oxygen_of(const chemistry::Mechanism & mech, const std::vector<std::string> & species) {
    Oxygen o;
    for (const std::string & name : species) {
        const int32_t k = mech.species_index(name);
        if (k < 0) throw std::runtime_error("the case's mechanism has no species " + name + ": give the species with --species");
        const chemistry::Species & sp = mech.species[static_cast<size_t>(k)];
        double C = 0.0, H = 0.0, O = 0.0;
        for (const auto & [element, n] : sp.composition) {
            if (element == "C") C = n;
            if (element == "H") H = n;
            if (element == "O") O = n;
        }
        o.takes.push_back((C + 0.25 * H) / sp.molecular_weight);
        o.gives.push_back(0.5 * O / sp.molecular_weight);
    }
    return o;
}

/** @brief Fresh mixtures within this of stoichiometric burn their fuel. */
const double STOICHIOMETRIC_TOLERANCE = 0.01;

struct Deficient {
    uint32_t k = 0;
    double phi = 0.0;  // the fresh gas's equivalence ratio
};

/**
 * @brief The reactant the fresh gas runs out of: the fuel when its equivalence ratio is at most 1, else the
 *        oxidizer; of several, the one the flame depletes most relative to its fresh mass fraction.
 */
Deficient deficient_species(const FlameProfile & p, const Oxygen & o) {
    const std::vector<size_t> order = fresh_to_burnt(p);
    const size_t u = order.front(), b = order.back();
    double takes = 0.0, gives = 0.0;
    for (size_t k = 0; k < o.takes.size(); k++) {
        takes += p.Y[k][u] * o.takes[k];
        gives += p.Y[k][u] * o.gives[k];
    }
    if (!(takes > 0.0) || !(gives > 0.0)) {
        throw std::runtime_error("the fresh gas holds no " + std::string(takes > 0.0 ? "oxygen" : "fuel (C or H)") +
                                 ": give the species the flame consumes with --species");
    }
    Deficient d;
    d.phi = takes / gives;
    const bool fuel = d.phi <= 1.0 + STOICHIOMETRIC_TOLERANCE;
    double depletion = -1.0;
    for (uint32_t k = 0; k < o.takes.size(); k++) {
        const double Y_u = p.Y[k][u];
        if (!(Y_u > 1e-12) || (fuel ? !(o.takes[k] > o.gives[k]) : !(o.gives[k] > o.takes[k]))) continue;
        const double depleted = (Y_u - p.Y[k][b]) / Y_u;
        if (depleted > depletion) {
            depletion = depleted;
            d.k = k;
        }
    }
    if (!(depletion > 0.0)) {
        throw std::runtime_error(std::string("no ") + (fuel ? "fuel" : "oxidizer") + " of the fresh gas (equivalence "
                                 "ratio " + format("%.3g", d.phi) + ") is consumed between the fresh and the burnt end: "
                                 "is there a premixed flame along the direction given?");
    }
    return d;
}

/**
 * @brief Position, thermal thickness and consumption speed of the flame of a profile, burning species k;
 *        T_b the burnt temperature given, else (0) the profile's peak.
 */
FlameRow flame_of(const FlameProfile & p, uint32_t k, double T_b) {
    const size_t n = p.x.size();
    if (n < 3) throw std::runtime_error("the profile has " + count(n, "row") + ": a flame needs more along it");
    const std::vector<size_t> order = fresh_to_burnt(p);
    const size_t u = order.front(), b = order.back();
    FlameRow r;
    r.T_u = p.T[u];
    // The burnt gas cools behind the flame where heat is lost or pressure waves pass: its peak is the flame's
    r.T_b = T_b > 0.0 ? T_b : *std::max_element(p.T.begin(), p.T.end());
    r.u_u = p.u[u];
    r.rho_u = p.rho[u];
    r.Y_u = p.Y[k][u];
    r.Y_b = p.Y[k][b];
    if (!(r.T_b > r.T_u)) {
        throw std::runtime_error(T_b > 0.0 ? "--burnt-temperature is not above the fresh gas's, " + format("%.6g", r.T_u) + " K"
                                           : "the temperature is the same at both ends: no flame");
    }
    if (!(r.Y_u > r.Y_b)) throw std::runtime_error("the burnt gas has as much of the species as the fresh gas");
    // Rows end midway between centers, the outer ones as far out as in
    double consumed = 0.0, gradient = 0.0;
    for (size_t i = 0; i < n; i++) {
        const double lo = i > 0 ? 0.5 * (p.x[i - 1] + p.x[i]) : p.x[0] - 0.5 * (p.x[1] - p.x[0]);
        const double hi = i + 1 < n ? 0.5 * (p.x[i] + p.x[i + 1]) : p.x[n - 1] + 0.5 * (p.x[n - 1] - p.x[n - 2]);
        consumed -= p.omega[k][i] * (hi - lo);
        if (i + 1 < n) gradient = std::max(gradient, std::abs((p.T[i + 1] - p.T[i]) / (p.x[i + 1] - p.x[i])));
    }
    r.S_c = consumed / (r.rho_u * (r.Y_u - r.Y_b));
    r.gradient = gradient;
    r.delta = (r.T_b - r.T_u) / gradient;
    const double T_mid = 0.5 * (r.T_u + r.T_b);
    for (size_t j = 1; j < n; j++) {
        const size_t i0 = order[j - 1], i1 = order[j];
        if (p.T[i1] < T_mid) continue;
        r.x_f = p.x[i0] + (T_mid - p.T[i0]) / (p.T[i1] - p.T[i0]) * (p.x[i1] - p.x[i0]);
        return r;
    }
    throw std::runtime_error("the temperature does not cross midway between its ends");
}

/** @brief Least-squares slope of y over x. */
double slope(const std::vector<double> & x, const std::vector<double> & y) {
    const double n = double(x.size());
    double sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
    for (size_t i = 0; i < x.size(); i++) {
        sx += x[i];
        sy += y[i];
        sxx += x[i] * x[i];
        sxy += x[i] * y[i];
    }
    return (n * sxy - sx * sy) / (n * sxx - sx * sx);
}

/**
 * @brief The speeds over the end of the series: S_c, and the thickness, over its last third, S_d from x_f
 *        fitted over its last half.
 */
struct FlameSummary {
    double S_c = 0.0, S_c_spread = 0.0, S_c_from = 0.0, delta = 0.0, gradient = 0.0;
    size_t S_c_samples = 0;
    double S_d = std::numeric_limits<double>::quiet_NaN(), drift = 0.0, S_d_from = 0.0;
    size_t S_d_samples = 0;
    double A_f = 0.0, A_p = 0.0, S_c_surface = 0.0;  // means over the snapshots of S_c, with --surface
};

FlameSummary summarize(const std::vector<FlameRow> & rows, double sense) {
    FlameSummary s;
    const double t0 = rows.front().t, t1 = rows.back().t;
    s.S_c_from = t0 + 2.0 / 3.0 * (t1 - t0);
    double lo = std::numeric_limits<double>::max(), hi = -lo, sum = 0.0;
    for (const FlameRow & r : rows) {
        if (r.t < s.S_c_from) continue;
        sum += r.S_c;
        s.delta += r.delta;
        s.gradient += r.gradient;
        s.A_f += r.A_f;
        s.A_p += r.A_p;
        s.S_c_surface += r.S_c_surface;
        lo = std::min(lo, r.S_c);
        hi = std::max(hi, r.S_c);
        s.S_c_samples++;
    }
    s.S_c = sum / double(s.S_c_samples);
    s.delta /= double(s.S_c_samples);
    s.gradient /= double(s.S_c_samples);
    s.A_f /= double(s.S_c_samples);
    s.A_p /= double(s.S_c_samples);
    s.S_c_surface /= double(s.S_c_samples);
    s.S_c_spread = hi - lo;
    s.S_d_from = t0 + 0.5 * (t1 - t0);
    std::vector<double> t, x;
    double u = 0.0;
    for (const FlameRow & r : rows) {
        if (r.t < s.S_d_from) continue;
        t.push_back(r.t);
        x.push_back(r.x_f);
        u += r.u_u;
    }
    s.S_d_samples = t.size();
    if (t.size() < 2) return s;
    s.drift = slope(t, x);
    s.S_d = sense * (s.drift - u / double(t.size()));
    return s;
}

/** @brief The table of the flame per snapshot, as probes write theirs: names, units, provenance, then a row each. */
void write_flame_table(const std::vector<FlameRow> & rows, const std::string & species, const Dimension * area,
                       const std::string & path) {
    fs::create_directories(fs::path(path).parent_path());
    std::ofstream out(path);
    std::vector<Dimension> units = {dim::none,        dim::time,        dim::length,  dim::length, dim::of(0, -1, 0, 1),
                                    dim::velocity,    dim::velocity,    dim::velocity, dim::temperature,
                                    dim::temperature, dim::density,     dim::none,     dim::none};
    out << "step,t,X_F,DELTA_T,DTDX_MAX,S_C,S_D,U_U,T_U,T_B,RHO_U,Y_" << species << "_U,Y_" << species << "_B";
    if (area) {
        out << ",A_F,A_P,WRINKLING,S_C_SURFACE";
        units.insert(units.end(), {*area, *area, dim::none, dim::velocity});
    }
    out << "\n" << field_units::csv_line(units) << "\n" << provenance::csv_comment() << "\n"
        << std::setprecision(std::numeric_limits<double>::max_digits10);
    for (const FlameRow & r : rows) {
        out << r.step << "," << r.t << "," << r.x_f << "," << r.delta << "," << r.gradient << "," << r.S_c << ",";
        if (std::isfinite(r.S_d)) out << r.S_d;
        out << "," << r.u_u << "," << r.T_u << "," << r.T_b << "," << r.rho_u << "," << r.Y_u << "," << r.Y_b;
        if (area) out << "," << r.A_f << "," << r.A_p << "," << r.A_f / r.A_p << "," << r.S_c_surface;
        out << "\n";
    }
    if (!out) throw std::runtime_error("cannot write " + path);
}

/**
 * @brief The species of the snapshots post flame reads as they are: those of which every file selected holds
 *        Y_ and OMEGA_, with T, RHO and the velocity along axis; none if a file lacks them.
 */
std::vector<std::string> stored_species(const std::vector<output::Contents> & files, const std::vector<Selected> & selected,
                                        uint32_t axis) {
    std::vector<std::string> out;
    bool first = true;
    for (size_t f = 0; f < files.size(); f++) {
        if (std::none_of(selected.begin(), selected.end(), [&](const Selected & e) { return e.file == f; })) continue;
        const output::Contents & c = files[f];
        if (c.kind != output::Kind::snapshot || !c.field("T") || !c.field("RHO") ||
            !(c.field(std::string("U_") + "XYZ"[axis]) || c.field("U"))) {
            return {};
        }
        std::vector<std::string> species;
        for (const output::Field & field : c.fields) {
            if (field.name.starts_with("Y_") && c.field("OMEGA_" + field.name.substr(2))) {
                species.push_back(field.name.substr(2));
            }
        }
        if (species.empty() || (!first && species != out)) return {};
        out = species;
        first = false;
    }
    return out;
}

/** @brief A field of a snapshot on the owned cells (U_X, U_Y, U_Z also from a vector U). */
std::vector<double> owned_values(const output::Contents & c, const Selected & e, const std::string & name,
                                 const OwnedCells & cells) {
    const bool component = !c.field(name) && name.starts_with("U_");
    const std::string field = component ? "U" : name;
    const uint32_t components = c.field(field)->components;
    const uint32_t d = component ? static_cast<uint32_t>(name[2] - 'X') : 0;
    const std::vector<double> values = output::read(c, field, e.index);
    if (values.size() != cells.n_global * components) {
        throw std::runtime_error("has " + count(values.size() / components, "cell") + ", but the case's mesh has " +
                                 count(cells.n_global) + ": give the input of the run that wrote it (-i)");
    }
    std::vector<double> out(cells.global.size());
    for (size_t i = 0; i < out.size(); i++) out[i] = values[cells.global[i] * components + d];
    return out;
}

/** @brief A flame surface: its area and its projection along the direction of propagation (per radian if axisymmetric). */
struct FlameSurface {
    double area = 0.0, projected = 0.0;
};

/**
 * @brief The mesh of the case, partitioned as the solver's, on which flame surfaces are cut: with its halo's
 *        distribution, and the points at which the cells' linear temperature is averaged into the C0 projection.
 */
struct SurfaceMesh {
    std::shared_ptr<Mesh> mesh;
    std::unique_ptr<Distribution> dist = std::make_unique<Distribution>();
    std::unique_ptr<node_projection::Layout> layout;
};

SurfaceMesh surface_mesh(const Input & input) {
    Input setup(Input::table_type{});
    for (const char * key : {"mesh", "periodic"}) {
        if (input.contains(key)) setup.as_table()[key] = input.at(key);
    }
    SurfaceMesh out;
    DistributedMesh distributed(read_mesh_block(setup), Mesh::periodic_pairs(setup));
    distributed.distribute(partition_multijagged(distributed, comm::size()));
    out.mesh = std::move(distributed).build_local_mesh(remap::halo_layers(1), *out.dist);
    if (find_value_or<bool>(input, "physics", "axisymmetric", false)) out.mesh->make_axisymmetric();
    // build_local_mesh fills the host views alone: field_levels reads the centroids and shifts on the device
    out.mesh->copy_host_to_device();
    out.layout = std::make_unique<node_projection::Layout>(*out.mesh, 1, comm::size() > 1 ? out.dist.get() : nullptr,
                                                           false);
    return out;
}

/**
 * @brief The isotherm T = T_iso of the temperatures of a snapshot in global cell order: each cell's linear
 *        temperature (its value and least-squares gradient), averaged at the mesh nodes into the C0 projection
 *        and cut on the cells' simplices, watertight. Collective.
 */
FlameSurface flame_surface(const SurfaceMesh & on, const std::vector<double> & T, double T_iso, uint32_t axis) {
    const Mesh & mesh = *on.mesh;
    const node_projection::Layout & layout = *on.layout;
    std::vector<double> local(mesh.n_cells);
    for (uint32_t c = 0; c < mesh.n_cells; c++) local[c] = T[mesh.h_global_cell(c)];
    const region::Levels levels = region::field_levels(mesh, local, T_iso);
    const size_t n_samples = layout.sample_cells.size();
    Kokkos::View<rtype **, Kokkos::LayoutRight> samples("flame_surface_samples", n_samples, 1);
    const auto h_samples = Kokkos::create_mirror_view(samples);
    for (size_t k = 0; k < n_samples; k++) {
        const uint32_t c = layout.sample_cells[k];
        double level = levels.values(c, 0, 0);
        for (uint32_t d = 0; d < N_DIM; d++) {
            level += levels.values(c, 0, 1 + d) * (layout.sample_points[k][d] - double(mesh.h_cell_coords(c, d)));
        }
        h_samples(k, 0) = static_cast<rtype>(level);
    }
    Kokkos::deep_copy(samples, h_samples);
    Kokkos::View<double **, Kokkos::LayoutRight> averages("flame_surface_levels", layout.projection->n_groups(), 1);
    layout.projection->begin(1);
    layout.projection->pack(samples, layout.sample_slots, 0, 0);
    layout.projection->average(averages, 0);
    const auto h_averages = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), averages);
    node_projection::Field field;
    field.rows.assign(h_averages.data(), h_averages.data() + h_averages.size());
    field.first = layout.first;
    field.anchor_row = layout.anchor_row;
    const region::Elements e = node_projection::cut(mesh, field).elements;
    FlameSurface s;
    for (size_t q = 0; q < e.quad_weights.size(); q++) {
        const double w = e.quad_weights[q] * (mesh.axisymmetric ? std::max(e.quad_points[q][1], 0.0) : 1.0);
        s.area += w;
        s.projected += w * e.quad_normals[q][axis];
    }
    s.area = comm::allreduce(s.area, comm::Op::SUM);
    s.projected = std::abs(comm::allreduce(s.projected, comm::Op::SUM));
    return s;
}

int flame(const cli::Args & args) {
    const std::string dir = args.value_or("--output", "flame");
    const std::string report = args.value_or("--format", "text");
    if (report != "text" && report != "json") throw UsageError("--format takes text or json, not " + report);
    const std::string direction = args.value_or("--direction", "x");
    if (direction.size() != 1 || direction[0] < 'x' || direction[0] >= 'x' + N_DIM) {
        throw UsageError("--direction takes " + std::string(N_DIM == 3 ? "x, y or z" : "x or y") + ", not " + direction);
    }
    const uint32_t axis = static_cast<uint32_t>(direction[0] - 'x');
    std::string averaged;
    for (uint32_t d = 0; d < N_DIM; d++) {
        if (d != axis) averaged += static_cast<char>('x' + d);
    }
    const double rtol = args.has("--rtol") ? parse_number(args.value_or("--rtol", ""), "--rtol") : 1e-6;
    if (!(rtol > 0.0)) throw UsageError("--rtol takes a positive number");
    const bool reference = args.has("--reference-speed");
    const double S_ref = reference ? parse_number(args.value_or("--reference-speed", ""), "--reference-speed") : 0.0;
    if (reference && !(S_ref > 0.0)) throw UsageError("--reference-speed takes a positive speed in m/s");
    const bool surface = args.has("--surface");
    const bool burnt_given = args.has("--burnt-temperature");
    const double T_b =
        burnt_given ? parse_number(args.value_or("--burnt-temperature", ""), "--burnt-temperature") : 0.0;
    if (burnt_given && !(T_b > 0.0)) throw UsageError("--burnt-temperature takes a temperature in K");

    const std::vector<output::Contents> files = open_files(args, "flame");
    size_t n_available = 0;
    for (const auto & c : files) n_available += c.snapshots.size();
    const std::vector<Selected> selected = select(files, args);
    for (size_t k = 1; k < selected.size(); k++) {
        if (selected[k].snapshot.t <= selected[k - 1].snapshot.t) {
            throw std::runtime_error(selected[k].snapshot.file + " (t = " + seconds(selected[k].snapshot.t) +
                                     " s) follows " + selected[k - 1].snapshot.file + " (t = " +
                                     seconds(selected[k - 1].snapshot.t) + " s): give the snapshots in increasing "
                                     "time, each once");
        }
    }

    std::string case_from;
    Input input = case_input(args, files[0], case_from);
    std::vector<std::string> species = stored_species(files, selected, axis);
    const bool stored = !species.empty();

    std::ostringstream quiet;
    std::streambuf * const out = std::cout.rdbuf(quiet.rdbuf());
    struct Restore {
        std::streambuf * out;
        ~Restore() { std::cout.rdbuf(out); }
    } restore{out};
    // Snapshots of the run's production rates are read as they are, on the mesh alone; the states of other
    // files go to the case, whose chemistry computes them
    std::unique_ptr<Solver> solver;
    size_t current = 0;
    OwnedCells cells;
    if (stored) {
        cells = owned_cells(args, input);
    } else {
        const bool chemistry = input.contains("chemistry") && find_value_or<bool>(input, "chemistry", "enabled", true);
        if (!chemistry) {
            throw std::runtime_error("the case has no [chemistry], which the production rates of the consumption "
                                     "speed need: give the input of a reacting run (-i), or snapshots of T, RHO, U, "
                                     "Y_* and OMEGA_*");
        }
        // The heat release, sampled as a [statistics] field, makes the solver compute every production rate
        auto & top = input.as_table().entries();
        for (const char * key : {"write_data", "forces", "integrals", "statistics", "initialize", "probes"}) top.erase(key);
        if (!top.contains("output") || !top.at("output").is_table()) top["output"] = Input(Input::table_type{});
        auto & output = top.at("output").as_table().entries();
        output["run_log"] = Input("");
        output["report"] = Input("");
        output["health"] = Input(false);
        Input::table_type statistics;
        statistics["fields"] = string_array({"HRR"});
        statistics["products"] = string_array({});
        statistics["t_start"] = Input(selected.front().snapshot.t - 1.0);
        statistics["interval"] = Input(1);
        top["statistics"] = Input(statistics);
        solver = std::make_unique<Solver>();
        solver->set_state_reader([&](const Mesh & on) {
            try {
                return read_state(files[selected[current].file], selected[current], on);
            } catch (const std::exception & e) {
                throw std::runtime_error(selected[current].snapshot.file + ": " + e.what());
            }
        });
        solver->init(input);
        const auto hash = [](const std::string & block) { return provenance::find_string(block, "mesh", "sha256"); };
        const std::string then = hash(files[0].run), now = hash(provenance::json());
        if (comm::is_root() && !then.empty() && !now.empty() && then != now) {
            logging::warning(diagnostic_code::MESH_DIFFERS,
                             files[0].path + " was written on a mesh file of other contents (the sha256 in its run "
                                             "block differs) with as many cells: check that the case's mesh is the run's.");
        }
        species = solver->get_species_names();
        if (species.empty()) throw std::runtime_error("the case is of a single gas: a premixed flame needs a mixture");
        const Mesh & mesh = *solver->get_mesh();
        cells.centers = cell_centers(mesh);
        for (uint32_t c = 0; c < mesh.n_owned(); c++) cells.weights.push_back(double(mesh.h_cell_measure(c)));
        cells.n_global = mesh.n_global_cells > 0 ? mesh.n_global_cells : mesh.n_cells;
        cells.global.resize(mesh.n_owned());
        for (uint32_t c = 0; c < mesh.n_owned(); c++) cells.global[c] = mesh.h_global_cell(c);
    }
    const SurfaceMesh on = surface ? surface_mesh(input) : SurfaceMesh{};
    int32_t chosen = -1;
    if (args.has("--species")) {
        const std::string name = args.value_or("--species", "");
        const auto it = std::find(species.begin(), species.end(), name);
        if (it == species.end()) {
            const std::string like = suggest_value(name, species);
            throw UsageError("--species: " +
                             std::string(stored ? "the snapshots hold no Y_ and OMEGA_ of " : "the case has no species ") +
                             name + (like.empty() ? "" : " (did you mean " + like + "?)") + "; its species: " +
                             list_text(species));
        }
        chosen = static_cast<int32_t>(it - species.begin());
    }
    Oxygen oxygen;
    if (chosen < 0) {
        const std::string mechanism = find_value<std::string>(input, "physics", "mechanism");
        const std::string phase = find_optional<std::string>(input, "physics", "phase", "the mechanism's first phase").value_or("");
        oxygen = oxygen_of(chemistry::read_mechanism(mechanism, phase), species);
    }
    double phi = std::numeric_limits<double>::quiet_NaN();

    // Per owned cell: T, the velocity along the direction, RHO, then Y and OMEGA of every species
    const uint32_t n_owned = static_cast<uint32_t>(cells.centers.size());
    const uint32_t n_species = static_cast<uint32_t>(species.size());
    std::vector<std::string> names = {"T", std::string("U_") + "XYZ"[axis], "RHO"};
    for (const std::string & s : species) names.push_back("Y_" + s);
    for (const std::string & s : species) names.push_back("OMEGA_" + s);
    const uint32_t n_columns = static_cast<uint32_t>(names.size());
    Kokkos::View<int32_t *> codes;
    Kokkos::View<double **, Kokkos::LayoutLeft> values;
    Kokkos::View<double **, Kokkos::LayoutLeft>::host_mirror_type h_values;
    if (solver) {
        codes = Kokkos::View<int32_t *>("flame_codes", n_columns);
        const auto h_codes = Kokkos::create_mirror_view(codes);
        for (uint32_t j = 0; j < n_columns; j++) h_codes(j) = CellSampler::code(names[j], species, "--species", nullptr, true);
        Kokkos::deep_copy(codes, h_codes);
        values = Kokkos::View<double **, Kokkos::LayoutLeft>("flame_values", n_owned, n_columns);
        h_values = Kokkos::create_mirror_view(values);
    }
    std::vector<homogeneous::Column> columns(n_columns);
    for (uint32_t j = 0; j < n_columns; j++) columns[j].name = names[j];

    std::vector<FlameRow> rows;
    size_t n_rows = 0;
    double sense = 0.0;
    for (current = 0; current < selected.size(); current++) {
        const Selected & e = selected[current];
        try {
            double t = e.snapshot.t;
            if (stored) {
                for (uint32_t j = 0; j < n_columns; j++) columns[j].values = owned_values(files[e.file], e, names[j], cells);
            } else {
                const CellSampler sampler = solver->sample_statistics_of_state(current > 0);
                gated::parallel_for("flame_values", n_owned, KOKKOS_LAMBDA(const uint32_t c) {
                    for (uint32_t j = 0; j < n_columns; j++) values(c, j) = double(sampler(c, codes(j)));
                });
                Kokkos::deep_copy(h_values, values);
                for (uint32_t j = 0; j < n_columns; j++) {
                    columns[j].values.resize(n_owned);
                    for (uint32_t c = 0; c < n_owned; c++) columns[j].values[c] = h_values(c, j);
                }
                t = double(solver->get_time());
            }
            const homogeneous::Profile profile =
                homogeneous::average(cells.centers, cells.weights, {}, columns, averaged, rtol);
            // The isotherm of x_f, which rank 0 finds, is extracted by every rank
            const auto measure_surface = [&](double T_mid) {
                const double T_iso = comm::allreduce(T_mid, comm::Op::SUM);
                std::vector<double> T;
                if (stored) {
                    T = output::read(files[e.file], "T", e.index);
                } else {
                    T.assign(cells.n_global, 0.0);
                    for (uint32_t c = 0; c < n_owned; c++) T[cells.global[c]] = h_values(c, 0);
                    comm::allreduce(std::span<double>(T), comm::Op::SUM);
                }
                return flame_surface(on, T, T_iso, axis);
            };
            if (!comm::is_root()) {
                if (surface) measure_surface(0.0);
                continue;
            }
            const size_t n = profile.rows();
            FlameProfile p;
            p.x = profile.coords;
            const auto column = [&](uint32_t j) {
                std::vector<double> v(n);
                for (size_t i = 0; i < n; i++) v[i] = profile.values[i * n_columns + j];
                return v;
            };
            p.T = column(0);
            p.u = column(1);
            p.rho = column(2);
            for (uint32_t k = 0; k < n_species; k++) {
                p.Y.push_back(column(3 + k));
                p.omega.push_back(column(3 + n_species + k));
            }
            if (chosen < 0) {
                const Deficient d = deficient_species(p, oxygen);
                chosen = static_cast<int32_t>(d.k);
                phi = d.phi;
            }
            FlameRow r = flame_of(p, static_cast<uint32_t>(chosen), T_b);
            r.step = e.step;
            r.t = t;
            if (surface) {
                const FlameSurface f = measure_surface(0.5 * (r.T_u + r.T_b));
                if (!(f.area > 0.0)) throw std::runtime_error("the isotherm of X_F crosses no cell");
                r.A_f = f.area;
                r.A_p = f.projected;
                r.S_c_surface = r.S_c * f.projected / f.area;
            }
            rows.push_back(r);
            n_rows = n;
            sense = p.T.front() <= p.T.back() ? -1.0 : 1.0;
        } catch (const std::exception & error) {
            const std::string what = error.what();
            if (what.starts_with(e.snapshot.file)) throw;
            throw std::runtime_error(e.snapshot.file + ": " + what);
        }
    }
    comm::barrier();
    std::cout.rdbuf(out);
    if (!comm::is_root()) return 0;
    // S_d of each snapshot from the motion of x_f: centered differences, one-sided at the ends
    for (size_t i = 0; rows.size() > 1 && i < rows.size(); i++) {
        const size_t a = i > 0 ? i - 1 : 0, b = i + 1 < rows.size() ? i + 1 : i;
        rows[i].S_d = sense * ((rows[b].x_f - rows[a].x_f) / (rows[b].t - rows[a].t) - rows[i].u_u);
    }
    const FlameSummary s = summarize(rows, sense);
    const std::string & burnt = species[static_cast<size_t>(chosen)];
    const std::string path = under(dir, args.value_or("--name", "flame") + ".csv");
    const bool axisymmetric = surface && on.mesh->axisymmetric;
    const Dimension area = dim::of(0, axisymmetric ? 2 : N_DIM - 1, 0);
    write_flame_table(rows, burnt, surface ? &area : nullptr, path);
    const auto error = [&](double v) { return 100.0 * (v / S_ref - 1.0); };
    const std::string fresh_end = std::string(sense < 0.0 ? "low" : "high") + " " + direction;
    if (report == "json") {
        json::Object o;
        std::vector<std::string> paths;
        for (const auto & c : files) paths.push_back(c.path);
        o.raw("files", json_strings(paths)).add("input", case_from).add("direction", direction);
        o.add("fresh_end", std::string(sense < 0.0 ? "low" : "high")).add("species", burnt).add("rows", n_rows);
        if (std::isfinite(phi)) o.add("equivalence_ratio", phi);
        o.add("burnt_temperature", std::string(burnt_given ? "given" : "peak"));
        o.add("rates", std::string(stored ? "stored" : "computed"));
        if (surface) o.add("surface_per_radian", axisymmetric);
        std::string list = "[";
        for (size_t k = 0; k < rows.size(); k++) {
            const FlameRow & r = rows[k];
            json::Object row;
            row.raw("snapshot", snapshot_json(files[selected[k].file], selected[k]));
            row.add("X_F", r.x_f).add("DELTA_T", r.delta).add("DTDX_MAX", r.gradient).add("S_C", r.S_c);
            if (std::isfinite(r.S_d)) row.add("S_D", r.S_d);
            row.add("U_U", r.u_u).add("T_U", r.T_u).add("T_B", r.T_b).add("RHO_U", r.rho_u).add("Y_U", r.Y_u).add("Y_B", r.Y_b);
            if (surface) {
                row.add("A_F", r.A_f).add("A_P", r.A_p).add("WRINKLING", r.A_f / r.A_p).add("S_C_SURFACE", r.S_c_surface);
            }
            list += (list.size() > 1 ? "," : "") + row.str();
        }
        o.raw("snapshots", list + "]");
        json::Object summary;
        summary.add("S_C", s.S_c).add("S_C_SPREAD", s.S_c_spread).add("S_C_FROM", s.S_c_from).add("S_C_SAMPLES", s.S_c_samples);
        summary.add("DELTA_T", s.delta).add("DTDX_MAX", s.gradient);
        if (std::isfinite(s.S_d)) summary.add("S_D", s.S_d).add("DRIFT", s.drift);
        summary.add("S_D_FROM", s.S_d_from).add("S_D_SAMPLES", s.S_d_samples);
        if (surface) {
            summary.add("A_F", s.A_f).add("A_P", s.A_p).add("WRINKLING", s.A_f / s.A_p).add("S_C_SURFACE", s.S_c_surface);
        }
        if (reference) {
            summary.add("REFERENCE", S_ref).add("S_C_ERROR_PERCENT", error(s.S_c));
            if (std::isfinite(s.S_d)) summary.add("S_D_ERROR_PERCENT", error(s.S_d));
        }
        o.raw("summary", summary.str()).raw("written", json_strings({path}));
        std::cout << o.str() << "\n";
        return 0;
    }
    logging::section("Flame");
    std::vector<std::string> file_names;
    for (const auto & c : files) file_names.push_back(c.path + " (" + c.format + ")");
    item(files.size() == 1 ? "File" : "Files", list_text(file_names));
    item("Case", case_from);
    item("Snapshots", count(selected.size()) + " of " + count(n_available) + ", t = " +
                          seconds(selected.front().snapshot.t) +
                          (selected.size() > 1 ? " to " + seconds(selected.back().snapshot.t) : "") + " s");
    item("Profile", count(n_rows, "row") + " along " + direction +
                        (averaged.empty() ? "" : ", each the mean over " + directions_text(averaged) + " weighted by "
                                                 "cell volume") + "; fresh gas at the " + fresh_end + " end");
    const std::string role = phi <= 1.0 + STOICHIOMETRIC_TOLERANCE ? "fuel" : "oxidizer";
    item("Consumed", burnt + (args.has("--species")
                                  ? " (--species)"
                                  : ", the " + role + ": the fresh gas's equivalence ratio is " + format("%.4g", phi)));
    item("Burnt gas", burnt_given ? format("%.6g K (--burnt-temperature)", T_b) : "the peak temperature of each snapshot");
    item("Rates", stored ? "OMEGA_" + burnt + " as the snapshots hold it"
                         : "computed from each state by the case's chemistry");
    logging::section("Snapshots", count(rows.size()));
    std::vector<std::vector<std::string>> table;
    const std::string area_unit = axisymmetric || N_DIM == 3 ? "m^2" : "m";
    for (size_t k = 0; k < rows.size(); k++) {
        const FlameRow & r = rows[k];
        table.push_back({seconds(r.t), std::to_string(r.step) + (selected[k].step_recorded ? "" : " *"),
                         format("%.6g", r.x_f), format("%.6g", r.delta), format("%.6g", r.gradient), format("%.6g", r.S_c),
                         std::isfinite(r.S_d) ? format("%.6g", r.S_d) : "-", format("%.6g", r.u_u)});
        if (surface) table.back().insert(table.back().end(), {format("%.6g", r.A_f), format("%.4f", r.A_f / r.A_p)});
    }
    std::vector<std::string> header = {"t [s]",     "step",      "X_F [m]",  "DELTA_T [m]", "DTDX_MAX [K/m]",
                                       "S_C [m/s]", "S_D [m/s]", "U_U [m/s]"};
    if (surface) header.insert(header.end(), {"A_F [" + area_unit + "]", "WRINKLING"});
    logging::table(header, table);
    if (!selected.front().step_recorded) logging::line("  *: position in the files, which record no step.");
    logging::section("Speeds");
    item("Consumption", format("%.6g", s.S_c) + " m/s, the mean of " + count(s.S_c_samples, "snapshot") +
                            " from t = " + seconds(s.S_c_from) + " s (spread " + format("%.3g", s.S_c_spread) + " m/s)" +
                            (reference ? format(", %+.3f%% from --reference-speed", error(s.S_c)) : ""));
    if (std::isfinite(s.S_d)) {
        item("Displacement", format("%.6g", s.S_d) + " m/s, from X_F fitted over " + count(s.S_d_samples, "snapshot") +
                                 " from t = " + seconds(s.S_d_from) + " s (the front moves at " +
                                 format("%.4g", s.drift) + " m/s)" +
                                 (reference ? format(", %+.3f%% from --reference-speed", error(s.S_d)) : ""));
    } else {
        item("Displacement", "needs two snapshots in the last half of the series");
    }
    item("Thermal thickness", format("%.6g", s.delta) + " m, from max |dT/dx| = " + format("%.6g", s.gradient) +
                                  " K/m: the means over the snapshots of S_C");
    if (surface) {
        logging::section("Flame surface", "the isotherm of X_F" + std::string(axisymmetric ? ", per radian" : ""));
        item("Area A_F", format("%.6g ", s.A_f) + area_unit);
        item("Projected A_P", format("%.6g ", s.A_p) + area_unit);
        item("Wrinkling", format("%.4f", s.A_f / s.A_p));
        item("S_C per area", format("%.6g m/s", s.S_c_surface) +
                                 (reference ? format(", %+.3f%% from --reference-speed", error(s.S_c_surface)) : ""));
    }
    item("Written", path);
    return 0;
}

} // namespace

namespace {

enum class Post { extract, derive, average, flame };

int post_command(const cli::Args & args, const Post post) {
    const std::string command = post == Post::extract  ? "post extract"
                                : post == Post::derive ? "post derive"
                                : post == Post::flame  ? "post flame"
                                                       : "post average";
    try {
        if (post == Post::flame) return flame(args);
        return post == Post::average ? average(args) : extract(args, post == Post::derive);
    } catch (const UsageError & e) {
        return comm::is_root() ? cli::usage_error(*cli::command(command), e.what()) : 2;
    } catch (const InputError & e) {
        if (comm::is_root()) logging::error(diagnostic_code::EXTRACT, "mallard " + command + ": the case's input: " + e.what());
    } catch (const std::exception & e) {
        if (comm::is_root()) logging::error(diagnostic_code::EXTRACT, "mallard " + command + ": " + e.what());
    }
    return 1;
}

int post_main(const cli::Args & args, const Post post) {
    int argc = args.argc;
    char ** argv = args.argv;
    comm::Session session(argc, argv);
    binding::select_device(argc, argv);
    Kokkos::initialize(argc, argv);
    const int status = post_command(args, post);
    // A rank that failed alone would leave the others waiting in a collective
    if (status == 1 && comm::size() > 1) comm::abort(1);
    Kokkos::finalize();
    return status;
}

} // namespace

int post_extract(const cli::Args & args) { return post_command(args, Post::extract); }

int post_derive(const cli::Args & args) { return post_command(args, Post::derive); }

int post_average(const cli::Args & args) { return post_command(args, Post::average); }

int post_flame(const cli::Args & args) { return post_command(args, Post::flame); }

int extract_main(const cli::Args & args) { return post_main(args, Post::extract); }

int derive_main(const cli::Args & args) { return post_main(args, Post::derive); }

int average_main(const cli::Args & args) { return post_main(args, Post::average); }

int flame_main(const cli::Args & args) { return post_main(args, Post::flame); }
