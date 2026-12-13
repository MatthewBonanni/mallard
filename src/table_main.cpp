/**
 * @file table_main.cpp
 * @brief `mallard table check FILE`: the flamelet table reader as a validator,
 *        with a summary of what it read.
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 */

#include <exception>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include "cli.h"
#include "commands.h"
#include "diagnostic_code.h"
#include "flamelet_table.h"
#include "interfaces.h"
#include "json.h"
#include "log.h"
#include "report.h"

namespace {

using flamelet::Table;

std::string precision(const Table::Field & f) { return f.single() ? "float32" : "float64"; }

/** float64 or float32 when every field read is, else mixed. */
std::string table_precision(const Table & t) {
    size_t single = 0;
    for (const Table::Field & f : t.fields()) single += f.single() ? 1U : 0U;
    return single == 0 ? "float64" : (single == t.fields().size() ? "float32" : "mixed");
}

std::string joined(const std::vector<std::string> & items) {
    std::string s;
    for (const auto & item : items) s += (s.empty() ? "" : ", ") + item;
    return s;
}

std::string strings_json(const std::vector<std::string> & items) {
    std::string out = "[";
    for (const auto & item : items) out += (out.size() > 1 ? "," : "") + json::quote(item);
    return out + "]";
}

std::string summary_json(const Table & t) {
    std::string axes = "[";
    for (const Table::Axis & a : t.axes()) {
        json::Object o;
        o.add("name", a.name)
            .add("nodes", a.nodes.size())
            .add("min", a.nodes.front())
            .add("max", a.nodes.back())
            .add("units", a.units)
            .add("quantity", a.quantity)
            .add("transform", a.transform);
        if (a.of.empty()) o.raw("of", "null");
        else o.add("of", a.of);
        axes += (axes.size() > 1 ? "," : "") + o.str();
    }
    std::string fields = "[";
    for (const Table::Field & f : t.fields()) {
        fields += (fields.size() > 1 ? "," : "") + json::Object()
                                                       .add("name", f.name)
                                                       .add("units", f.units)
                                                       .raw("axes", strings_json(f.axes))
                                                       .add("precision", precision(f))
                                                       .str();
    }
    const Table::Provenance & p = t.provenance();
    json::Object dependencies;
    for (const auto & [library, version] : p.dependencies) dependencies.add(library, version);
    const std::string provenance =
        json::Object()
            .raw("generator", json::Object().add("name", p.generator).add("version", p.generator_version).str())
            .add("created", p.created)
            .raw("mechanism", json::Object().add("name", p.mechanism).add("sha256", p.mechanism_sha256).str())
            .raw("dependencies", dependencies.str())
            .str();
    json::Object o;
    o.add("format_version", 1)
        .add("model", t.model())
        .add("thermodynamics", t.thermodynamics())
        .add("transport", t.transport());
    if (t.pressure() > 0.0) o.add("pressure", t.pressure());
    else o.raw("pressure", "null");
    if (t.flame().empty()) {
        o.raw("flame", "null").raw("flammability", "null");
    } else {
        o.add("flame", t.flame())
            .raw("flammability", "[" + json::number(t.flammability()[0]) + "," + json::number(t.flammability()[1]) + "]");
    }
    return o.add("precision", table_precision(t))
        .raw("species", strings_json(t.species()))
        .raw("axes", axes + "]")
        .raw("fields", fields + "]")
        .raw("provenance", provenance)
        .str();
}

void print_text(const std::string & file, const Table & t, const std::string & warning) {
    report::Text text(logging::color_stdout());
    text.section("Table " + file, warning.empty() ? report::Status::OK : report::Status::WARNING);
    text.line("A Mallard table of format version 1 that this Mallard reads: it meets the format and the contract of "
              "its model and thermodynamics.");
    const Table::Provenance & p = t.provenance();
    std::vector<std::string> dependencies;
    for (const auto & [library, version] : p.dependencies) dependencies.push_back(library + " " + version);
    std::vector<std::pair<std::string, std::string>> settings = {
        {"model", t.model()},
        {"thermodynamics", t.thermodynamics()},
        {"transport", t.transport()},
        {"pressure", t.pressure() > 0.0 ? logging::real(t.pressure()) + " Pa" : "an axis"},
        {"precision", table_precision(t)},
    };
    if (!t.flame().empty()) {
        settings.emplace_back("flames", t.flame() + " premixed flames");
        settings.emplace_back("flammability", "Z from " + logging::real(t.flammability()[0]) + " to " +
                                                  logging::real(t.flammability()[1]));
    }
    settings.insert(settings.end(), {
                                        {"species", t.species().empty() ? "none" : joined(t.species())},
                                        {"generator", p.generator + " " + p.generator_version},
                                        {"created", p.created},
                                        {"mechanism", p.mechanism},
                                        {"mechanism sha256", p.mechanism_sha256},
                                        {"dependencies", dependencies.empty() ? "none" : joined(dependencies)},
                                    });
    for (const auto & [name, value] : settings) text.line(name + ": " + value);

    text.section("Axes");
    std::vector<report::Row> rows;
    for (const Table::Axis & a : t.axes()) {
        rows.push_back({{}, {a.name, std::to_string(a.nodes.size()), logging::real(a.nodes.front()),
                             logging::real(a.nodes.back()), a.units, a.quantity,
                             a.transform + (a.of.empty() ? "" : " of " + a.of)}});
    }
    using Kind = report::Column::Kind;
    text.table({"axis", "nodes", {"from", Kind::VALUE}, {"to", Kind::VALUE}, {"units", Kind::UNITS}, "quantity",
                "transform"},
               rows, false);

    text.section("Fields");
    text.note("The fields Mallard reads; it ignores the others.");
    rows.clear();
    for (const Table::Field & f : t.fields()) rows.push_back({{}, {f.name, joined(f.axes), precision(f), f.units}});
    text.table({"field", "axes", "precision", "units (UDUNITS-2)"}, rows, false);
    text.print();
    if (!warning.empty()) logging::warning(diagnostic_code::TABLE_TRANSPORT, warning);
}

} // namespace

int table_check_main(const cli::Args & args) {
    const cli::Command & command = *cli::command("table check");
    const std::string format = args.value_or("--format", "text");
    if (format != "text" && format != "json") return cli::usage_error(command, "--format takes text or json, not " + format);
    const std::string & file = args.positional[0];
    std::string error, warning, summary = "null";
    try {
        const Table t = Table::read(file);
        warning = flamelet::transport_warning(t, file);
        if (format == "json") summary = summary_json(t);
        else print_text(file, t, warning);
    } catch (const std::exception & e) {
        error = e.what();
    }
    if (format == "json") {
        json::Object o;
        o.add("schema", interfaces::TABLE_CHECK.name)
            .add("version", interfaces::TABLE_CHECK.version)
            .add("file", file)
            .add("valid", error.empty());
        if (error.empty()) o.raw("error", "null");
        else o.add("error", error);
        const std::string warnings =
            warning.empty() ? "[]"
                            : "[" + json::Object().add("code", diagnostic_code::TABLE_TRANSPORT).add("message", warning).str() + "]";
        std::cout << o.raw("warnings", warnings).raw("table", summary).str() << std::endl;
    }
    if (!error.empty()) {
        logging::error(diagnostic_code::TABLE, "mallard table check: " + error);
        return 1;
    }
    return 0;
}
