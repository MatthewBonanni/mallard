/**
 * @file expression_main.cpp
 * @brief mallard list expressions and mallard expression eval: the expression
 *        language's functions and constants, and an expression evaluated on a
 *        grid by the solver's own evaluator.
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 */

#include <charconv>
#include <cstdlib>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include <Kokkos_Core.hpp>

#include "cli.h"
#include "comm.h"
#include "commands.h"
#include "diagnostic_code.h"
#include "expression.h"
#include "input.h"
#include "interfaces.h"
#include "json.h"
#include "kexpr.h"
#include "log.h"

namespace {

bool json_format(const cli::Args & args) { return args.value_or("--format", "text") == "json"; }

int format_error(const cli::Args & args, const char * command) {
    const std::string f = args.value_or("--format", "text");
    if (f == "text" || f == "json") return 0;
    return cli::usage_error(*cli::command(command), "--format takes text or json, not " + f);
}

std::string strings_json(const std::vector<std::string> & items) {
    std::string out = "[";
    for (const std::string & s : items) out += (out.size() > 1 ? "," : "") + json::quote(s);
    return out + "]";
}

std::string numbers_json(const std::vector<double> & items) {
    std::string out = "[";
    for (const double v : items) out += (out.size() > 1 ? "," : "") + json::number(v);
    return out + "]";
}

std::string arity_text(const kexpr::Builtin & f) {
    if (f.max_args < 0) return std::to_string(f.min_args) + " or more";
    return std::to_string(f.min_args);
}

/** @brief A variable's values on the grid, from NAME=START:STOP:N (N evenly spaced, both ends) or NAME=VALUE. */
struct Axis {
    std::string name;
    std::vector<double> values;
};

bool parse_number(const std::string & text, double & out) {
    if (text.empty()) return false;
    char * end = nullptr;
    out = std::strtod(text.c_str(), &end);
    return end == text.c_str() + text.size();
}

bool parse_axis(const std::string & text, Axis & axis, std::string & error) {
    const size_t eq = text.find('=');
    if (eq == std::string::npos || eq == 0) {
        error = "--grid takes NAME=START:STOP:N or NAME=VALUE, not " + text;
        return false;
    }
    axis.name = text.substr(0, eq);
    const std::string spec = text.substr(eq + 1);
    std::vector<std::string> parts;
    size_t from = 0;
    for (size_t at = spec.find(':'); at != std::string::npos; at = spec.find(':', from)) {
        parts.push_back(spec.substr(from, at - from));
        from = at + 1;
    }
    parts.push_back(spec.substr(from));
    double value = 0.0;
    if (parts.size() == 1 && parse_number(parts[0], value)) {
        axis.values = {value};
        return true;
    }
    double start = 0.0, stop = 0.0;
    size_t n = 0;
    const auto [end, ec] = parts.size() == 3 ? std::from_chars(parts[2].data(), parts[2].data() + parts[2].size(), n)
                                             : std::from_chars_result{nullptr, std::errc::invalid_argument};
    if (parts.size() != 3 || !parse_number(parts[0], start) || !parse_number(parts[1], stop) || ec != std::errc() ||
        end != parts[2].data() + parts[2].size() || n == 0) {
        error = "--grid takes NAME=START:STOP:N (N >= 1 points) or NAME=VALUE, not " + text;
        return false;
    }
    axis.values.resize(n);
    for (size_t i = 0; i < n; i++) {
        axis.values[i] = n == 1 ? start : start + (stop - start) * static_cast<double>(i) / static_cast<double>(n - 1);
    }
    axis.values[n - 1] = n == 1 ? start : stop;
    return true;
}

std::vector<std::string> split_list(const std::string & text) {
    std::vector<std::string> out;
    size_t from = 0;
    for (size_t at = text.find(','); at != std::string::npos; at = text.find(',', from)) {
        out.push_back(text.substr(from, at - from));
        from = at + 1;
    }
    out.push_back(text.substr(from));
    return out;
}

/** @brief The variables the key catalog gives the key's expressions; error says why there are none. */
std::vector<std::string> catalog_variables(const std::string & key, std::string & error) {
    const json::Value catalog = general_key_catalog();
    const std::string path = catalog_path(key);
    const json::Value * entry = catalog.find(path);
    if (!entry) {
        const std::string near = suggest_value(path, catalog.keys());
        error = key + " is not in the key catalog" + (near.empty() ? "" : " (did you mean " + near + "?)");
        return {};
    }
    const json::Value * expression = entry->find("expression");
    if (!expression || !expression->find("variables")) {
        error = key + " does not take an expression (mallard list keys " + path + ")";
        return {};
    }
    std::vector<std::string> out;
    for (const json::Value & v : (*expression)["variables"].array) out.push_back(v.string);
    return out;
}

std::string diagnostic_json(const Diagnostic & d, const std::string & message) {
    json::Object o;
    o.add("key", d.key).add("message", d.message.empty() ? message : d.message);
    if (!d.docs.empty()) o.add("docs", d.docs);
    return o.str();
}

} // namespace

int list_expressions_main(const cli::Args & args) {
    if (const int e = format_error(args, "list expressions")) return e;
    const std::vector<kexpr::Builtin> functions = kexpr::builtin_functions(), constants = kexpr::builtin_constants();
    if (json_format(args)) {
        std::string f = "[", c = "[";
        for (const kexpr::Builtin & b : functions) {
            f += (f.size() > 1 ? "," : "") + json::Object()
                                                 .add("name", b.name)
                                                 .add("min_args", b.min_args)
                                                 .raw("max_args", b.max_args < 0 ? "null" : std::to_string(b.max_args))
                                                 .add("description", b.description)
                                                 .str();
        }
        for (const kexpr::Builtin & b : constants) {
            c += (c.size() > 1 ? "," : "") +
                 json::Object().add("name", b.name).add("value", b.value).add("description", b.description).str();
        }
        std::cout << json::Object()
                         .add("schema", interfaces::EXPRESSIONS.name)
                         .add("version", interfaces::EXPRESSIONS.version)
                         .raw("functions", f + "]")
                         .raw("constants", c + "]")
                         .str()
                  << "\n";
        return 0;
    }
    std::vector<std::vector<std::string>> rows;
    for (const kexpr::Builtin & b : functions) rows.push_back({b.name, arity_text(b), b.description});
    logging::section("Expressions: functions", logging::count(rows.size(), "function"));
    logging::table({"function", "arguments", "description"}, rows);
    rows.clear();
    for (const kexpr::Builtin & b : constants) rows.push_back({b.name, json::number(b.value), b.description});
    logging::section("Expressions: constants", logging::count(rows.size(), "constant"));
    logging::table({"constant", "value", "description"}, rows);
    std::cout << "\nOperators, conditionals, local variables and loops: docs/guide/expressions.md.\n";
    return 0;
}

int expression_eval_main(const cli::Args & args) {
    int argc = args.argc;
    char ** argv = args.argv;
    comm::Session session(argc, argv);
    const cli::Command & command = *cli::command("expression eval");
    if (const int e = format_error(args, "expression eval")) return e;
    if (!args.has("--expr")) return cli::usage_error(command, "give the expression with --expr");
    if (!args.has("--key") && !args.has("--variables")) return cli::usage_error(command, "give --key or --variables");
    const std::string key = args.value_or("--key", "");
    const std::string text = args.value_or("--expr", "");

    std::vector<std::string> variables;
    if (args.has("--variables")) {
        variables = split_list(args.value_or("--variables", ""));
    } else {
        std::string error;
        try {
            variables = catalog_variables(key, error);
        } catch (const std::exception & e) {
            error = e.what();
        }
        if (variables.empty()) {
            logging::error(diagnostic_code::INPUT, "mallard expression eval: " + error);
            return 1;
        }
    }
    std::vector<Axis> axes;
    for (const std::string & g : args.every("--grid")) {
        Axis axis;
        std::string error;
        if (!parse_axis(g, axis, error)) return cli::usage_error(command, error);
        bool known = false;
        for (const std::string & v : variables) known = known || v == axis.name;
        if (!known) {
            std::string list;
            for (const std::string & v : variables) list += (list.empty() ? "" : ", ") + v;
            return cli::usage_error(command, "--grid " + axis.name + ": " + (key.empty() ? "the expression" : key) +
                                                 " has no variable " + axis.name + " (its variables: " + list + ")");
        }
        for (const Axis & a : axes) {
            if (a.name == axis.name) return cli::usage_error(command, "--grid gives " + axis.name + " twice");
        }
        axes.push_back(std::move(axis));
    }

    Kokkos::ScopeGuard kokkos(argc, argv);
    // The points of the grid, the first axis slowest; variables not on it are 0
    size_t n_points = 1;
    for (const Axis & a : axes) n_points *= a.values.size();
    std::vector<size_t> slot(axes.size());
    for (size_t a = 0; a < axes.size(); a++) {
        for (size_t v = 0; v < variables.size(); v++) {
            if (variables[v] == axes[a].name) slot[a] = v;
        }
    }
    std::vector<double> points(n_points * variables.size(), 0.0);
    for (size_t k = 0; k < n_points; k++) {
        size_t rest = k;
        for (size_t a = axes.size(); a-- > 0;) {
            points[k * variables.size() + slot[a]] = axes[a].values[rest % axes[a].values.size()];
            rest /= axes[a].values.size();
        }
    }

    std::vector<double> values;
    std::string error_json, error_text;
    try {
        const kexpr::Program program = compile_expression(key.empty() ? "expression" : key, 0, text, variables);
        values = evaluate_points(program, points, variables.size());
    } catch (const InputError & e) {
        error_json = diagnostic_json(e.diagnostic, e.what());
        error_text = e.what();
    } catch (const std::exception & e) {
        error_json = diagnostic_json(Diagnostic{.key = key}, e.what());
        error_text = e.what();
    }

    if (json_format(args)) {
        json::Object grid;
        std::string shape = "[";
        for (const Axis & a : axes) {
            grid.raw(a.name, numbers_json(a.values));
            shape += (shape.size() > 1 ? "," : "") + std::to_string(a.values.size());
        }
        std::cout << json::Object()
                         .add("schema", interfaces::EXPRESSION_EVAL.name)
                         .add("version", interfaces::EXPRESSION_EVAL.version)
                         .raw("key", key.empty() ? "null" : json::quote(key))
                         .add("expression", text)
                         .raw("variables", strings_json(variables))
                         .raw("grid", grid.str())
                         .raw("shape", shape + "]")
                         .raw("values", error_json.empty() ? numbers_json(values) : "null")
                         .raw("error", error_json.empty() ? "null" : error_json)
                         .str()
                  << "\n";
        return error_json.empty() ? 0 : 1;
    }
    if (!error_json.empty()) {
        logging::error(diagnostic_code::INPUT, "mallard expression eval: " + error_text);
        return 1;
    }
    std::vector<std::string> header;
    for (const Axis & a : axes) header.push_back(a.name);
    header.emplace_back("value");
    std::vector<std::vector<std::string>> rows;
    for (size_t k = 0; k < n_points; k++) {
        std::vector<std::string> row;
        for (size_t a = 0; a < axes.size(); a++) row.push_back(json::number(points[k * variables.size() + slot[a]]));
        row.push_back(json::number(values[k]));
        rows.push_back(std::move(row));
    }
    logging::table(header, rows);
    return 0;
}
