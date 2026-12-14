/**
 * @file input.cpp
 * @brief Parsing of input files, and the keys no setup code read.
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 */

#include "input.h"

#include "build_info.h"
#include "common_io.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <sstream>

// toml11 4.4's skip_comment_block, with the advance its loop over the comment's characters lacks
// (it never ended on a comment in a malformed array or inline table).
template <>
void toml::detail::skip_comment_block<InputConfig>(location & loc, const context<InputConfig> & ctx) {
    while (!loc.eof()) {
        skip_whitespace(loc, ctx);
        if (loc.current() == '#') {
            while (!loc.eof() && loc.current() != '\n') loc.advance();
            if (!loc.eof()) loc.advance();
        } else if (!syntax::newline(ctx.toml_spec()).scan(loc).is_ok()) {
            return;
        }
    }
}

namespace {

constexpr int max_nesting = 64;
thread_local int nesting = 0;
thread_local size_t outermost_value = 0;  // where the value of the key = value pair being parsed starts

/** @brief "key" of the line "key = [[..." of this position. */
std::string key_before(const toml::detail::location & loc, size_t position) {
    const auto & text = *loc.source();
    size_t begin = position;
    while (begin > 0 && text[begin - 1] != '\n') begin--;
    const std::string line(text.begin() + static_cast<std::ptrdiff_t>(begin),
                           text.begin() + static_cast<std::ptrdiff_t>(position));
    const size_t eq = line.find('=');
    const size_t first = line.find_first_not_of(" \t");
    if (eq == std::string::npos || first >= eq) return "";
    return line.substr(first, line.find_last_not_of(" \t", eq - 1) - first + 1);
}

[[noreturn]] void too_deep(const std::string & key, size_t line) {
    Diagnostic d;
    d.key = key;
    d.line = line;
    d.message = "tables, arrays and inline tables are nested more than " + std::to_string(max_nesting) + " deep";
    d.fix = "Close each [ with ] and each { with }; a deeper value needs a flatter layout";
    d.docs = "docs/guide/input_files.md#anatomy-of-an-input";
    throw InputError(d);
}

/**
 * @brief toml11 4.4's skip_array_like and skip_inline_table_like (error recovery in a malformed
 *        array or inline table), iterative: each level of the stack is one of their recursive calls.
 *        A `=` ends the whole skip at the start of its line (toml11 ends only the innermost level,
 *        and an enclosing level that rescans that line can re-enter the same `[` or `{` without end),
 *        but not before the skip's own start: parse_array, which detects a skip that made no
 *        progress, would otherwise parse the same elements again without end.
 */
void skip_nested(toml::detail::location & loc, const toml::detail::context<InputConfig> & ctx) {
    using namespace toml::detail;
    const auto & spec = ctx.toml_spec();
    const size_t start = loc.get_location();
    std::vector<bool> arrays{loc.current() == '['};  // the levels, innermost last: array or inline table
    loc.advance();
    while (!arrays.empty() && !loc.eof()) {
        const auto c = loc.current();
        const bool array = arrays.back();
        if (c == '\"' || c == '\'') {
            skip_string_like(loc, ctx);
        } else if (c == '#') {
            skip_comment_block(loc, ctx);
            if (!array && !spec.v1_1_0_allow_newlines_in_inline_tables) arrays.pop_back();
        } else if (c == '{') {
            arrays.push_back(false);
            loc.advance();
        } else if (c == '[') {
            const auto checkpoint = loc;
            if (syntax::std_table(spec).scan(loc).is_ok() || syntax::array_table(spec).scan(loc).is_ok()) {
                loc = checkpoint;
                return;
            }
            arrays.push_back(true);
            loc.advance();
        } else if (array && c == '=') {
            while (loc.get_location() > start) {
                loc.retrace();
                if (loc.current() == '\n') {
                    loc.advance();
                    break;
                }
            }
            return;
        } else if (array ? c == ']' : c == '}' || (c == '\n' && !spec.v1_1_0_allow_newlines_in_inline_tables)) {
            arrays.pop_back();
        } else {
            loc.advance();
        }
    }
}

} // namespace

template <>
void toml::detail::skip_array_like<InputConfig>(location & loc, const context<InputConfig> & ctx) {
    skip_nested(loc, ctx);
}

template <>
void toml::detail::skip_inline_table_like<InputConfig>(location & loc, const context<InputConfig> & ctx) {
    skip_nested(loc, ctx);
}

// toml11 4.4's parse_value, which parse_array and parse_inline_table call for each element: their
// recursion has no depth limit, so deep nesting overflowed the stack. Here it ends at max_nesting
// (check_nesting bounds the tables of dotted keys and [headers], which do not recurse here).
template <>
toml::result<toml::basic_value<InputConfig>, toml::error_info>
toml::detail::parse_value<InputConfig>(location & loc, context<InputConfig> & ctx) {
    struct Level {
        Level() { nesting++; }
        ~Level() { nesting--; }
    } level;
    if (nesting == 1) outermost_value = loc.get_location();
    if (nesting > max_nesting) too_deep(key_before(loc, outermost_value), loc.line_number());
    const auto type = guess_value_type(loc, ctx);
    if (type.is_err()) return err(type.unwrap_err());
    switch (type.unwrap()) {
    case value_t::boolean: return parse_boolean(loc, ctx);
    case value_t::integer: return parse_integer(loc, ctx);
    case value_t::floating: return parse_floating(loc, ctx);
    case value_t::string: return parse_string(loc, ctx);
    case value_t::offset_datetime: return parse_offset_datetime(loc, ctx);
    case value_t::local_datetime: return parse_local_datetime(loc, ctx);
    case value_t::local_date: return parse_local_date(loc, ctx);
    case value_t::local_time: return parse_local_time(loc, ctx);
    case value_t::array: return parse_array(loc, ctx);
    case value_t::table: return parse_inline_table(loc, ctx);
    case value_t::empty:
        if (ctx.toml_spec().ext_null_value) return parse_null(loc, ctx);
        [[fallthrough]];
    default:
        return err(make_error_info("toml::parse_value: unknown value appeared", source_location(region(loc)), "here"));
    }
}

namespace {

/** @brief Forget the lookups parsing made, and give every table its path. */
void forget_lookups(Input & v, const std::string & path = "") {
    if (v.is_table()) {
        auto & table = v.as_table();
        table.set_path(path);
        for (auto & entry : table.entries()) forget_lookups(entry.second, path.empty() ? entry.first : path + "." + entry.first);
        table.forget_lookups();
    } else if (v.is_array()) {
        auto & array = v.as_array();
        for (size_t i = 0; i < array.size(); i++) forget_lookups(array[i], path + "[" + std::to_string(i) + "]");
    }
}

std::string lower(std::string s) {
    for (char & c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

/** @brief Optimal string alignment distance, ignoring case. */
size_t edit_distance(const std::string & a_in, const std::string & b_in) {
    const std::string a = lower(a_in), b = lower(b_in);
    std::vector<std::vector<size_t>> d(a.size() + 1, std::vector<size_t>(b.size() + 1));
    for (size_t i = 0; i <= a.size(); i++) d[i][0] = i;
    for (size_t j = 0; j <= b.size(); j++) d[0][j] = j;
    for (size_t i = 1; i <= a.size(); i++) {
        for (size_t j = 1; j <= b.size(); j++) {
            const size_t cost = a[i - 1] == b[j - 1] ? 0 : 1;
            d[i][j] = std::min({d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost});
            if (i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1]) {
                d[i][j] = std::min(d[i][j], d[i - 2][j - 2] + 1);
            }
        }
    }
    return d[a.size()][b.size()];
}

std::string without_indices(const std::string & path) {
    std::string out;
    bool in_index = false;
    for (char c : path) {
        if (c == '[') in_index = true;
        if (!in_index) out += c;
        if (c == ']') in_index = false;
    }
    return out;
}

std::string join(const std::string & table, const std::string & key) { return table.empty() ? key : table + "." + key; }

} // namespace

std::string catalog_path(const std::string & path) {
    std::string out = without_indices(path);
    const std::string prefix = "regions.";
    if (out.compare(0, prefix.size(), prefix) != 0) return out;
    const size_t end = out.find('.', prefix.size());
    return prefix + "<name>" + (end == std::string::npos ? "" : out.substr(end));
}

namespace {

using Lookups = std::multimap<std::string, std::string>;  // key -> path of the table it was looked up in

void collect_lookups(const Input & v, const std::string & path, Lookups & out) {
    if (v.is_table()) {
        const auto & table = v.as_table();
        for (const auto & key : table.lookups_made().keys) out.emplace(key, path);
        for (const auto & [key, value] : table.entries()) collect_lookups(value, join(path, key), out);
    } else if (v.is_array()) {
        const auto & array = v.as_array();
        for (size_t i = 0; i < array.size(); i++) collect_lookups(array[i], path + "[" + std::to_string(i) + "]", out);
    }
}

std::string suggest(const InputTable<std::string, Input> & table, const std::string & path, const std::string & key,
                    const Lookups & lookups) {
    std::string best;
    size_t best_distance = (key.size() <= 2 ? 0 : std::max<size_t>(1, key.size() / 3)) + 1;
    for (const auto & candidate : table.lookups_made().keys) {
        if (table.entries().count(candidate)) continue;
        const size_t distance = edit_distance(key, candidate);
        if (distance < best_distance) {
            best_distance = distance;
            best = join(path, candidate);
        }
    }
    if (!best.empty()) return best;
    const auto [first, last] = lookups.equal_range(key);
    for (auto it = first; it != last; ++it) {
        if (without_indices(it->second) != without_indices(path)) return join(it->second, key);
    }
    return "";
}

void collect_unused(const Input & v, const std::string & path, const Lookups & lookups, std::vector<Diagnostic> & out) {
    if (v.is_table()) {
        const auto & table = v.as_table();
        const auto & made = table.lookups_made();
        for (const auto & [key, value] : table.entries()) {
            if (made.all || made.keys.count(key)) {
                collect_unused(value, join(path, key), lookups, out);
            } else {
                const auto location = value.location();
                if (!location.is_ok()) continue;  // set by the program (e.g. a numerics preset), not the file
                Diagnostic d;
                d.key = join(path, key);
                d.line = location.first_line_number();
                d.message = "unknown, or unused with these settings";
                d.suggestion = suggest(table, path, key, lookups);
                const std::string section = d.key.substr(0, d.key.find_first_of(".["));
                d.docs = section == d.key ? "docs/input.md" : docs_of(d.key);
                out.push_back(std::move(d));
            }
        }
    } else if (v.is_array()) {
        const auto & array = v.as_array();
        for (size_t i = 0; i < array.size(); i++) {
            collect_unused(array[i], path + "[" + std::to_string(i) + "]", lookups, out);
        }
    }
}

std::map<std::string, std::vector<std::string>> & recorded_options() {
    static std::map<std::string, std::vector<std::string>> options;
    return options;
}

std::map<std::string, std::vector<std::string>> & recorded_expressions() {
    static std::map<std::string, std::vector<std::string>> expressions;
    return expressions;
}

std::set<std::string> & recorded_case_variables() {
    static std::set<std::string> names;
    return names;
}

/** @brief The variables of the expressions of each key of each entry, by path without the key's own indices. */
std::map<std::string, std::vector<std::string>> & recorded_entry_expressions() {
    static std::map<std::string, std::vector<std::string>> expressions;
    return expressions;
}

std::map<std::string, std::string> & recorded_when() {
    static std::map<std::string, std::string> when;
    return when;
}

std::map<std::string, DefaultBy> & recorded_defaults_by() {
    static std::map<std::string, DefaultBy> defaults_by;
    return defaults_by;
}

std::map<std::string, std::string> & recorded_references() {
    static std::map<std::string, std::string> references;
    return references;
}

std::map<std::string, std::map<std::string, std::string>> & recorded_shapes() {
    static std::map<std::string, std::map<std::string, std::string>> shapes;
    return shapes;
}

std::map<std::string, std::vector<KeyCondition>> & recorded_with() {
    static std::map<std::string, std::vector<KeyCondition>> with;
    return with;
}

std::map<std::string, std::vector<std::vector<KeyCondition>>> & recorded_requirements() {
    static std::map<std::string, std::vector<std::vector<KeyCondition>>> requirements;
    return requirements;
}

/** @brief A key path without the indices of its last part: boundaries[name = "inlet"].u for ...u[0]. */
std::string without_last_indices(std::string path) {
    while (!path.empty() && path.back() == ']') {
        const size_t open = path.rfind('[');
        if (open == std::string::npos) break;
        path.erase(open);
    }
    return path;
}

std::map<std::string, Dimension> & recorded_dimensions() {
    static std::map<std::string, Dimension> dimensions;
    return dimensions;
}

std::mutex & options_mutex() {
    static std::mutex m;
    return m;
}

std::string json_string(const std::string & s) {
    std::string out = "\"";
    for (const char c : s) {
        if (c == '"' || c == '\\') out += '\\';
        if (static_cast<unsigned char>(c) < 0x20) continue;
        out += c;
    }
    return out + "\"";
}

bool table_array(const Input & v) {
    if (!v.is_array() || v.as_array().empty()) return false;
    return std::all_of(v.as_array().begin(), v.as_array().end(), [](const Input & item) { return item.is_table(); });
}

std::vector<std::string> sorted_keys(const Input & table) {
    std::vector<std::string> keys;
    for (const auto & entry : table.as_table().entries()) keys.push_back(entry.first);
    std::sort(keys.begin(), keys.end());
    return keys;
}

std::string key_text(const std::string & key) {
    const bool bare = !key.empty() && std::all_of(key.begin(), key.end(), [](char c) {
        return std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '-';
    });
    return bare ? key : input_detail::string_text(key);
}

/** @brief A value as TOML writes it after `key = `, tables inline, keys sorted. */
std::string inline_text(const Input & v) {
    if (v.is_boolean()) return v.as_boolean() ? "true" : "false";
    if (v.is_integer()) return std::to_string(v.as_integer());
    if (v.is_floating()) return input_detail::float_text(v.as_floating());
    if (v.is_string()) return input_detail::string_text(v.as_string());
    if (v.is_array()) {
        std::string out;
        for (const auto & item : v.as_array()) out += (out.empty() ? "" : ", ") + inline_text(item);
        return "[" + out + "]";
    }
    if (v.is_table()) {
        std::string out;
        for (const auto & key : sorted_keys(v)) {
            out += (out.empty() ? "" : ", ") + key_text(key) + " = " + inline_text(v.as_table().entries().at(key));
        }
        return out.empty() ? "{}" : "{ " + out + " }";
    }
    return toml::format(v);
}

/** @brief The table's keys under its header: values first, then tables, then arrays of tables. */
void write_table(const Input & table, const std::string & header, std::string & out) {
    const auto keys = sorted_keys(table);
    const auto & entries = table.as_table().entries();
    for (const auto & key : keys) {
        const Input & v = entries.at(key);
        if (!v.is_table() && !table_array(v)) out += key_text(key) + " = " + inline_text(v) + "\n";
    }
    for (const auto & key : keys) {
        const std::string sub = header.empty() ? key_text(key) : header + "." + key_text(key);
        const Input & v = entries.at(key);
        if (v.is_table()) {
            out += "\n[" + sub + "]\n";
            write_table(v, sub, out);
        } else if (table_array(v)) {
            for (const auto & item : v.as_array()) {
                out += "\n[[" + sub + "]]\n";
                write_table(item, sub, out);
            }
        }
    }
}

/** @brief A string with a unit, of a key of this dimension, as the number quantity() reads; else v. */
Input in_plain_units(const Input & v, const Dimension & dimension) {
    if (!v.is_string() || dimension.same_as(dim::none) || !has_unit(v.as_string())) return v;
    try {
        const Quantity q = parse_quantity(v.as_string());
        if (q.has_unit && q.dimension.same_as(dimension)) return Input(q.value / dimension.plain);
    } catch (const UnitError &) {
    }
    return v;
}

struct Resolver {
    std::map<std::string, std::vector<std::string>> options;
    std::map<std::string, Dimension> dimensions;
    std::map<std::string, std::vector<std::string>> expressions, entry_expressions;
    std::set<std::string> case_variables;
    std::map<std::string, std::string> when;
    std::map<std::string, DefaultBy> defaults_by;
    std::map<std::string, std::string> references;
    std::map<std::string, std::vector<KeyCondition>> with;
    std::map<std::string, std::vector<std::vector<KeyCondition>>> requirements;
    std::map<std::string, std::map<std::string, std::string>> shapes;
    std::vector<KeyRecord> keys;

    /** @brief named: the path with entries that have a name selected by it (boundaries[name = "inlet"]), as setup
     *         names keys in its messages and records. */
    Input value(const Input & v, const std::string & path, const std::string & named, const Dimension & dimension) {
        if (v.is_table()) return table(v, path, named);
        if (!v.is_array()) return in_plain_units(v, dimension);
        Input::array_type items;
        const auto & array = v.as_array();
        for (size_t i = 0; i < array.size(); i++) {
            const Input & item = array[i];
            const auto & entries = item.is_table() ? item.as_table().entries() : Input::table_type{};
            const auto name = entries.find("name");
            const std::string index = "[" + std::to_string(i) + "]";
            items.push_back(value(item, path + index,
                                  named + (name != entries.end() && name->second.is_string()
                                               ? "[name = \"" + name->second.as_string() + "\"]"
                                               : index),
                                  dimension));
        }
        return Input(std::move(items));
    }

    /** @brief The variables of the expressions a key takes: its entry's, else every entry's of its path. */
    void add_expression(KeyRecord & record, const std::string & named) {
        const std::vector<std::string> * variables = nullptr;
        for (const auto & [map, path] : {std::pair{&entry_expressions, named}, std::pair{&entry_expressions, record.path},
                                         std::pair{&expressions, catalog_path(record.path)}}) {
            if (const auto e = map->find(path); !variables && e != map->end()) variables = &e->second;
        }
        if (!variables) return;
        for (const std::string & name : *variables) {
            (case_variables.count(name) ? record.case_variables : record.expression).push_back(name);
        }
    }

    /** @brief The keys of the table that setup looked up (all, if it iterated it), absent ones at their defaults. */
    Input table(const Input & v, const std::string & path, const std::string & named) {
        const auto & entries = v.as_table().entries();
        const auto & made = v.as_table().lookups_made();
        std::set<std::string> looked_up = made.keys;
        if (made.all) {
            for (const auto & entry : entries) looked_up.insert(entry.first);
        }
        Input out(Input::table_type{});
        for (const auto & key : looked_up) {
            KeyRecord record;
            record.path = join(path, key);
            record.by_name = made.keys.count(key) > 0;
            record.optional = made.optional.count(key) > 0;
            if (const auto use = made.uses.find(key); use != made.uses.end()) record.use = use->second;
            const std::string catalog = catalog_path(record.path);
            const auto d = dimensions.find(catalog);
            if (d != dimensions.end() && record.use.dimension.same_as(dim::none)) record.use.dimension = d->second;
            if (const auto o = options.find(catalog); o != options.end()) record.values = o->second;
            if (const auto w = when.find(catalog); w != when.end()) record.when = w->second;
            if (const auto b = defaults_by.find(catalog); b != defaults_by.end()) record.default_by = b->second;
            if (const auto r = references.find(catalog); r != references.end()) record.references = r->second;
            if (const auto c = with.find(catalog); c != with.end()) record.with = c->second;
            if (const auto q = requirements.find(catalog); q != requirements.end()) record.requirements = q->second;
            if (const auto s = shapes.find(catalog); s != shapes.end()) record.shapes = s->second;
            add_expression(record, join(named, key));
            std::optional<Input> resolved;
            if (const auto entry = entries.find(key); entry != entries.end()) {
                record.set = true;
                record.iterated = entry->second.is_table() && entry->second.as_table().lookups_made().all;
                resolved = value(entry->second, record.path, join(named, key), record.use.dimension);
                if (!resolved->is_table() && !table_array(*resolved)) record.value = inline_text(*resolved);
            } else if (!record.use.type.empty() && !record.use.required && !record.use.fallback.empty()) {
                resolved = parse_input_string("v = " + record.use.fallback).as_table().entries().at("v");
                record.value = inline_text(*resolved);
            }
            keys.push_back(std::move(record));
            if (resolved) out.as_table().emplace(key, std::move(*resolved));
        }
        return out;
    }
};

} // namespace

/** @brief The dimension of a real value read under this key path (values read directly, not through find_). */
static void record_dimension(const std::string & key, const Dimension & dimension) {
    if (dimension.same_as(dim::none)) return;
    std::lock_guard<std::mutex> lock(options_mutex());
    recorded_dimensions()[catalog_path(key)] = dimension;
}

void record_options(const std::string & key, std::vector<std::string> names) {
    std::lock_guard<std::mutex> lock(options_mutex());
    recorded_options()[catalog_path(key)] = std::move(names);
}

void record_expression(const std::string & key, const std::vector<std::string> & variables) {
    std::lock_guard<std::mutex> lock(options_mutex());
    for (std::vector<std::string> * recorded :
         {&recorded_expressions()[catalog_path(key)], &recorded_entry_expressions()[without_last_indices(key)]}) {
        for (const std::string & v : variables) {
            if (!v.empty() && std::find(recorded->begin(), recorded->end(), v) == recorded->end()) recorded->push_back(v);
        }
    }
}

void record_when(const std::string & key, const std::string & when) {
    std::lock_guard<std::mutex> lock(options_mutex());
    recorded_when()[catalog_path(key)] = when;
}

void record_default_by(const std::string & key, DefaultBy by) {
    std::lock_guard<std::mutex> lock(options_mutex());
    recorded_defaults_by()[catalog_path(key)] = std::move(by);
}

void record_reference(const std::string & key, const std::string & names) {
    std::lock_guard<std::mutex> lock(options_mutex());
    recorded_references()[catalog_path(key)] = names;
}

void record_shape(const std::string & key, const std::string & type, const std::string & shape) {
    std::lock_guard<std::mutex> lock(options_mutex());
    recorded_shapes()[catalog_path(key)][type] = shape;
}

void record_with(const std::string & key, std::vector<KeyCondition> any_of) {
    std::lock_guard<std::mutex> lock(options_mutex());
    recorded_with()[catalog_path(key)] = std::move(any_of);
}

void record_requires(const std::string & key, std::vector<std::vector<KeyCondition>> any_of) {
    std::lock_guard<std::mutex> lock(options_mutex());
    recorded_requirements()[catalog_path(key)] = std::move(any_of);
}

void record_case_variables(const std::vector<std::string> & names) {
    std::lock_guard<std::mutex> lock(options_mutex());
    recorded_case_variables().insert(names.begin(), names.end());
}

const KeyRecord * ResolvedInput::find(const std::string & path) const {
    for (const auto & key : keys) {
        if (key.path == path) return &key;
    }
    return nullptr;
}

ResolvedInput resolve_input(const Input & input) {
    Resolver r;
    {
        std::lock_guard<std::mutex> lock(options_mutex());
        r.options = recorded_options();
        r.dimensions = recorded_dimensions();
        r.expressions = recorded_expressions();
        r.entry_expressions = recorded_entry_expressions();
        r.case_variables = recorded_case_variables();
        r.when = recorded_when();
        r.defaults_by = recorded_defaults_by();
        r.references = recorded_references();
        r.with = recorded_with();
        r.requirements = recorded_requirements();
        r.shapes = recorded_shapes();
    }
    ResolvedInput resolved;
    write_table(r.table(input, "", ""), "", resolved.toml);
    if (!resolved.toml.empty() && resolved.toml.front() == '\n') resolved.toml.erase(0, 1);
    resolved.keys = std::move(r.keys);
    return resolved;
}

namespace {

/**
 * @brief Each table's form, from the paths of the keys read in it: "array" (of tables, [[boundaries]]),
 *        "named" (entries under names of the input's choosing: setup iterates it and reads no key it lacks, as
 *        X, or the catalog names its entries <name>, as [regions]) or "table".
 */
std::map<std::string, std::string> section_forms(const std::vector<KeyRecord> & records) {
    std::map<std::string, std::string> forms;
    std::map<std::string, bool> named;  // by table path, with indices
    for (const KeyRecord & record : records) {
        const std::string & path = record.path;
        for (size_t i = 0; i < path.size(); i++) {
            if (path[i] == '[' && path.find("].", i) == path.find(']', i)) forms[catalog_path(path.substr(0, i))] = "array";
            if (path[i] == '.' && path[i - 1] != ']') forms.emplace(catalog_path(path.substr(0, i)), "table");
        }
        if (record.iterated) named.emplace(path, true);
    }
    for (const KeyRecord & record : records) {
        const size_t dot = record.path.rfind('.');
        if (dot == std::string::npos) continue;
        if (const auto table = named.find(record.path.substr(0, dot)); table != named.end() && !record.set) {
            table->second = false;
        }
    }
    std::map<std::string, bool> all_named;  // by catalog path: named in every instance
    for (const auto & [path, is_named] : named) {
        const auto [it, added] = all_named.emplace(catalog_path(path), is_named);
        if (!added) it->second = it->second && is_named;
    }
    for (auto & [path, form] : forms) {
        const auto all = all_named.find(path);
        // The catalog's own <name> (regions.<name>) marks a table read by the names its entries are given
        if (form == "table" && ((all != all_named.end() && all->second) || forms.count(path + ".<name>"))) form = "named";
    }
    return forms;
}

std::string json_strings(const std::vector<std::string> & strings) {
    std::string out = "[";
    for (size_t i = 0; i < strings.size(); i++) out += (i ? ", " : "") + json_string(strings[i]);
    return out + "]";
}

/**
 * @brief The value of the type of the entry a record's key is in ("line" for probes[0].n_points): "" for an entry
 *        without one, nullopt for a table setup looks up no type in, and for the type itself.
 */
std::optional<std::string> entry_type(const KeyRecord & record, const std::map<std::string, const KeyRecord *> & by_path) {
    const size_t dot = record.path.rfind('.');
    if (dot == std::string::npos || record.path.compare(dot + 1, std::string::npos, "type") == 0) return std::nullopt;
    const auto type = by_path.find(record.path.substr(0, dot + 1) + "type");
    if (type == by_path.end()) return std::nullopt;
    const std::string & text = type->second->value;
    if (text.empty() || text.front() != '"') return "";
    const Input value = parse_input_string("v = " + text).as_table().entries().at("v");
    return value.as_string();
}

} // namespace

std::string key_catalog(const ResolvedInput & resolved) {
    struct Entry {
        KeyUse use;
        std::vector<std::string> values;
        std::vector<std::string> expression, case_variables;
        std::string when;
        DefaultBy default_by;
        std::string references;
        std::vector<KeyCondition> with;
        std::vector<std::vector<KeyCondition>> requirements;
        std::map<std::string, std::string> shapes;
        std::set<std::string> types;  // of the entries setup read it in, "" for those without a type
        std::set<std::string> required_types;  // of those, the ones it was required in
        std::set<std::string> read_under, required_under, entries;  // selector values, as JSON objects
        bool set = false;
    };
    const std::map<std::string, std::string> forms = section_forms(resolved.keys);
    std::map<std::string, const KeyRecord *> by_path;
    for (const auto & record : resolved.keys) by_path.emplace(record.path, &record);
    std::map<std::string, Entry> keys;
    for (const auto & record : resolved.keys) {
        if (!record.by_name) continue;
        Entry & entry = keys[catalog_path(record.path)];
        if (!record.use.type.empty()) {
            // A key read as another type by an entry of another type (n_points: a count, or [n_u, n_v]) lists both
            const std::string had = entry.use.type;
            entry.use = record.use;
            if (!had.empty() && had != record.use.type) {
                std::set<std::string> types;
                for (const std::string & list : {had, record.use.type}) {
                    std::stringstream parts(list);
                    for (std::string part; std::getline(parts, part, '|');) types.insert(part);
                }
                entry.use.type.clear();
                for (const std::string & type : types) entry.use.type += (entry.use.type.empty() ? "" : "|") + type;
            }
        } else if (record.use.required) {
            entry.use.required = true;
        }
        // A key read, not only looked up for an error, applies to its entry's type
        if (!record.use.type.empty() || record.set) {
            if (const auto type = entry_type(record, by_path)) {
                entry.types.insert(*type);
                if (record.use.required) entry.required_types.insert(*type);
            }
        }
        if (!record.references.empty()) entry.references = record.references;
        if (!record.with.empty()) entry.with = record.with;
        if (!record.requirements.empty()) entry.requirements = record.requirements;
        entry.shapes.insert(record.shapes.begin(), record.shapes.end());
        if (!record.values.empty()) entry.values = record.values;
        for (const auto & [from, to] : {std::pair{&record.expression, &entry.expression},
                                         std::pair{&record.case_variables, &entry.case_variables}}) {
            for (const std::string & v : *from) {
                if (std::find(to->begin(), to->end(), v) == to->end()) to->push_back(v);
            }
        }
        if (!record.when.empty()) entry.when = record.when;
        if (!record.default_by.key.empty()) entry.default_by = record.default_by;
        entry.set = entry.set || record.set;
    }
    // The selectors of each entry (its keys that choose among fixed names), with the values the case gave them:
    // the read of every key of the entry is recorded under them, and every entry under them all
    std::map<std::string, std::map<std::string, std::string>> selectors;  // by entry path, with indices
    for (const auto & record : resolved.keys) {
        const size_t dot = record.path.rfind('.');
        if (!record.by_name || record.values.empty() || record.use.type != "string" || dot == std::string::npos) continue;
        std::string value;
        if (!record.value.empty() && record.value.front() == '"') {
            value = parse_input_string("v = " + record.value).as_table().entries().at("v").as_string();
        }
        selectors[record.path.substr(0, dot)][record.path.substr(dot + 1)] = value;
    }
    const auto tuple = [](const std::map<std::string, std::string> & of, const std::string & without) {
        std::string text = "{";
        for (const auto & [name, value] : of) {
            if (name == without) continue;
            text += (text.size() > 1 ? ", " : "") + json_string(name) + ": " + json_string(value);
        }
        return text + "}";
    };
    std::set<std::string> selected_tables;
    for (const auto & [entry_path, of] : selectors) selected_tables.insert(catalog_path(entry_path));
    std::set<std::string> entry_paths;
    for (const auto & record : resolved.keys) {
        const size_t dot = record.path.rfind('.');
        if (!record.by_name || dot == std::string::npos) continue;
        const std::string parent = record.path.substr(0, dot);
        if (!selected_tables.contains(catalog_path(parent))) continue;
        entry_paths.insert(parent);
        if (record.use.type.empty() && !record.set && !record.optional) continue;
        const auto of = selectors.find(parent);
        const std::string under = tuple(of == selectors.end() ? std::map<std::string, std::string>{} : of->second,
                                        record.path.substr(dot + 1));
        Entry & entry = keys[catalog_path(record.path)];
        entry.read_under.insert(under);
        if (record.use.required) entry.required_under.insert(under);
    }
    for (const std::string & parent : entry_paths) {
        const auto table = keys.find(catalog_path(parent));
        if (table == keys.end()) continue;
        const auto of = selectors.find(parent);
        table->second.entries.insert(tuple(of == selectors.end() ? std::map<std::string, std::string>{} : of->second, ""));
    }
    std::string out = "{\n";
    bool first = true;
    for (const auto & [path, entry] : keys) {
        out += first ? "" : ",\n";
        first = false;
        out += "  " + json_string(path) + ": {\"set\": " + (entry.set ? "true" : "false");
        if (!entry.use.type.empty()) {
            const Dimension & d = entry.use.dimension;
            out += ", \"type\": " + json_string(entry.use.type);
            if (!d.same_as(dim::none)) out += ", \"dimension\": " + json_string(d.describe());
            if (std::string(d.plain_unit) != "SI") out += ", \"unit\": " + json_string(d.plain_unit);
            if (!entry.use.required && !entry.use.fallback.empty()) {
                out += ", \"default\": " + json_string(entry.use.fallback);
            } else if (!entry.use.required && !entry.use.unset.empty()) {
                out += ", \"unset\": " + json_string(entry.use.unset);
            }
        }
        if (entry.use.required) out += ", \"required\": true";
        if (const auto form = forms.find(path); form != forms.end()) out += ", \"form\": " + json_string(form->second);
        if (!entry.values.empty()) out += ", \"values\": " + json_strings(entry.values);
        if (!entry.references.empty()) out += ", \"references\": " + json_string(entry.references);
        if (!entry.types.empty()) out += ", \"for_types\": " + json_strings({entry.types.begin(), entry.types.end()});
        if (!entry.required_types.empty()) {
            out += ", \"required_for\": " + json_strings({entry.required_types.begin(), entry.required_types.end()});
        }
        if (!entry.shapes.empty()) {
            out += ", \"shapes\": {";
            bool first_shape = true;
            for (const auto & [type, shape] : entry.shapes) {
                out += (first_shape ? "" : ", ") + json_string(type) + ": " + json_string(shape);
                first_shape = false;
            }
            out += "}";
        }
        const auto conditions = [](const std::vector<KeyCondition> & all_of) {
            std::string text = "[";
            for (size_t i = 0; i < all_of.size(); i++) {
                text += std::string(i ? ", " : "") + "{\"key\": " + json_string(all_of[i].key);
                if (!all_of[i].value.empty()) text += ", \"value\": " + json_string(all_of[i].value);
                text += "}";
            }
            return text + "]";
        };
        if (!entry.with.empty()) out += ", \"with\": " + conditions(entry.with);
        if (!entry.requirements.empty()) {
            out += ", \"requires\": [";
            for (size_t i = 0; i < entry.requirements.size(); i++) {
                out += std::string(i ? ", " : "") + conditions(entry.requirements[i]);
            }
            out += "]";
        }
        if (!entry.expression.empty() || !entry.case_variables.empty()) {
            const auto list = [](const std::vector<std::string> & names) {
                std::string text = "[";
                for (size_t i = 0; i < names.size(); i++) text += (i ? ", " : "") + json_string(names[i]);
                return text + "]";
            };
            out += ", \"expression\": {\"variables\": " + list(entry.expression);
            if (!entry.case_variables.empty()) out += ", \"case_variables\": " + list(entry.case_variables);
            out += "}";
        }
        for (const auto & [field, tuples] : {std::pair{"read_under", &entry.read_under},
                                              std::pair{"required_under", &entry.required_under},
                                              std::pair{"entries", &entry.entries}}) {
            if (tuples->empty()) continue;
            out += std::string(", \"") + field + "\": [";
            for (auto it = tuples->begin(); it != tuples->end(); ++it) out += (it == tuples->begin() ? "" : ", ") + *it;
            out += "]";
        }
        if (!entry.when.empty()) out += ", \"when\": " + json_string(entry.when);
        if (!entry.default_by.key.empty()) {
            out += ", \"default_by\": {\"key\": " + json_string(entry.default_by.key) + ", \"defaults\": {";
            bool first_default = true;
            for (const auto & [value, fallback] : entry.default_by.defaults) {
                out += (first_default ? "" : ", ") + json_string(value) + ": " + json_string(fallback);
                first_default = false;
            }
            out += "}}";
        }
        out += "}";
    }
    return out + "\n}\n";
}

namespace {

/** @brief toml11's syntax error, and what usually causes one. */
[[noreturn]] void syntax_error(const toml::syntax_error & e) {
    std::string text = e.what();
    if (text.rfind("[error] ", 0) == 0) text.erase(0, 8);
    while (!text.empty() && text.back() == '\n') text.pop_back();
    throw InputError(text + "\nThe input is not valid TOML there. Common causes: text values without quotes "
                            "(type = \"euler\"), a missing = or closing bracket, or a key set twice. See "
                            "docs/guide/input_files.md#anatomy-of-an-input.");
}

/** @brief Rejects values deeper than max_nesting (the root table is depth 0), before anything recurses. */
void check_nesting(const Input & root) {
    struct Node {
        const Input * value;
        int depth;
        std::string path;
    };
    std::vector<Node> stack{{&root, 0, ""}};
    while (!stack.empty()) {
        const Node node = std::move(stack.back());
        stack.pop_back();
        if (node.depth > max_nesting) too_deep(without_indices(node.path), line_of(*node.value));
        if (node.value->is_table()) {
            for (const auto & [key, value] : node.value->as_table().entries()) {
                stack.push_back({&value, node.depth + 1, join(node.path, key)});
            }
        } else if (node.value->is_array()) {
            const auto & array = node.value->as_array();
            for (size_t i = 0; i < array.size(); i++) {
                stack.push_back({&array[i], node.depth + 1, node.path + "[" + std::to_string(i) + "]"});
            }
        }
    }
}

} // namespace

Input parse_input(const std::string & filename) {
    if (!std::ifstream(filename)) throw cannot_read("the input file", filename);
    Input input;
    try {
        input = toml::parse<InputConfig>(filename);
    } catch (const toml::syntax_error & e) {
        syntax_error(e);
    }
    check_nesting(input);
    forget_lookups(input);
    return input;
}

Input parse_input_string(const std::string & text, const std::string & name) {
    std::istringstream stream(text);
    Input input;
    try {
        input = toml::parse<InputConfig>(stream, name);
    } catch (const toml::syntax_error & e) {
        syntax_error(e);
    }
    check_nesting(input);
    forget_lookups(input);
    return input;
}

Input unrecorded(Input value) {
    forget_lookups(value);
    return value;
}

std::vector<Diagnostic> unused_keys(const Input & input) {
    Lookups lookups;
    collect_lookups(input, "", lookups);
    std::vector<Diagnostic> out;
    collect_unused(input, "", lookups, out);
    std::stable_sort(out.begin(), out.end(), [](const Diagnostic & a, const Diagnostic & b) { return a.line < b.line; });
    return out;
}

std::string catalog_key_of_file(const std::string & stem) {
    std::string key;
    for (size_t i = 0; i < stem.size(); i++) {
        if (stem[i] == '%' && i + 2 < stem.size()) {
            key += static_cast<char>(std::stoi(stem.substr(i + 1, 2), nullptr, 16));
            i += 2;
        } else {
            key += stem[i];
        }
    }
    return key;
}

const std::set<std::string> & catalog_keys() {
    static const std::set<std::string> keys = [] {
        std::set<std::string> out;
        for (const std::filesystem::path & dir : data_dirs()) {
            const std::filesystem::path catalog = dir / "docs" / "input-keys";
            std::error_code ec;
            if (!std::filesystem::is_directory(catalog, ec)) continue;
            for (const auto & entry : std::filesystem::directory_iterator(catalog, ec)) {
                if (entry.path().extension() == ".json") out.insert(catalog_key_of_file(entry.path().stem().string()));
            }
            break;
        }
        return out;
    }();
    return keys;
}

namespace {

std::vector<std::string> dotted_parts(const std::string & path) {
    std::vector<std::string> parts;
    for (size_t start = 0; start <= path.size();) {
        const size_t end = std::min(path.find('.', start), path.size());
        parts.push_back(path.substr(start, end - start));
        start = end + 1;
    }
    return parts;
}

/** @brief What unknown_keys knows of Mallard's keys. */
struct Vocabulary {
    const std::set<std::string> & catalog;
    std::set<std::string> names;  // of every part of a catalog key, and of every key setup looked up
    Lookups lookups;

    bool known(const std::string & key) const {
        static const std::set<std::string> free_form = {"X", "Y", "rhoY", "lewis", "units"};
        const std::string path = catalog_path(key);
        if (catalog.count(path)) return true;
        const std::vector<std::string> parts = dotted_parts(path);
        return names.count(parts.back()) ||
               std::any_of(parts.begin(), parts.end() - 1, [](const std::string & p) { return free_form.count(p) > 0; });
    }
};

/** @brief The unknown keys under v (at path); read: whether setup read v itself, so that its tables' lookups count. */
void collect_unknown(const Input & v, const std::string & path, const bool read, const Vocabulary & vocabulary,
                     std::vector<Diagnostic> & out) {
    if (v.is_table()) {
        const auto & table = v.as_table();
        const auto & made = table.lookups_made();
        for (const auto & [key, value] : table.entries()) {
            const std::string at = join(path, key);
            const bool looked_up = read && (made.all || made.keys.count(key));
            if (looked_up || vocabulary.known(at)) {
                collect_unknown(value, at, looked_up, vocabulary, out);
                continue;
            }
            const auto location = value.location();
            if (!location.is_ok()) continue;
            Diagnostic d;
            d.key = at;
            d.line = location.first_line_number();
            d.message = "unknown";
            d.suggestion = suggest(table, path, key, vocabulary.lookups);
            const std::string section = d.key.substr(0, d.key.find_first_of(".["));
            d.docs = section == d.key ? "docs/input.md" : docs_of(d.key);
            out.push_back(std::move(d));
        }
    } else if (v.is_array()) {
        const auto & array = v.as_array();
        for (size_t i = 0; i < array.size(); i++) {
            collect_unknown(array[i], path + "[" + std::to_string(i) + "]", read, vocabulary, out);
        }
    }
}

} // namespace

std::vector<Diagnostic> unknown_keys(const Input & input, const std::set<std::string> & catalog) {
    if (catalog.empty()) return {};
    Vocabulary vocabulary{catalog, {}, {}};
    for (const std::string & key : catalog) {
        for (const std::string & part : dotted_parts(key)) vocabulary.names.insert(part);
    }
    collect_lookups(input, "", vocabulary.lookups);
    for (const auto & entry : vocabulary.lookups) vocabulary.names.insert(entry.first);
    std::vector<Diagnostic> out;
    collect_unknown(input, "", true, vocabulary, out);
    std::stable_sort(out.begin(), out.end(), [](const Diagnostic & a, const Diagnostic & b) { return a.line < b.line; });
    return out;
}

void reject_unused_keys(const Input & input) {
    const std::vector<Diagnostic> unused = unused_keys(input);
    if (unused.empty()) return;
    std::string list;
    for (const Diagnostic & key : unused) list += "\n  " + describe(key);
    InputError error("keys that are unknown or unused with these settings (mallard check lists them all):" + list);
    error.code = diagnostic_code::KEY_UNUSED;
    throw error;
}

std::string possibly_misspelled(const Input & input) {
    std::string misspelled;
    for (const Diagnostic & key : unused_keys(input)) {
        if (!key.suggestion.empty()) misspelled += "\n  " + describe(key);
    }
    return misspelled.empty() ? misspelled : "\npossibly misspelled:" + misspelled;
}

std::string describe(const Diagnostic & key) {
    std::string text = key.line > 0 ? "line " + std::to_string(key.line) + ": " : "";
    text += key.key;
    if (!key.suggestion.empty()) text += " (did you mean " + key.suggestion + "?)";
    if (!key.valid.empty()) {
        text += ": one of";
        for (const auto & v : key.valid) text += " " + v;
    }
    return text;
}

std::string explain(const Diagnostic & d) {
    std::string text = d.line > 0 ? "line " + std::to_string(d.line) + ": " : "";
    text += d.key.empty() ? d.message : d.key + ": " + d.message;
    if (!d.suggestion.empty() && d.message.find("did you mean") == std::string::npos) {
        text += " (did you mean " + d.suggestion + "?)";
    }
    if (!text.empty() && text.back() != '.') text += ".";
    if (!d.valid.empty()) {
        text += " Accepted values:";
        for (size_t i = 0; i < d.valid.size(); i++) text += (i ? ", " : " ") + d.valid[i];
        text += ".";
    }
    if (!d.expected.empty()) text += " Expected " + d.expected + ".";
    if (!d.fix.empty()) text += " " + d.fix + (d.fix.back() == '.' ? "" : ".");
    const std::string docs = d.docs.empty() && !d.key.empty() ? docs_of(d.key) : d.docs;
    if (!docs.empty()) text += " See " + docs + ".";
    return text;
}

std::string docs_of(const std::string & key) {
    const std::string section = lower(key.substr(0, key.find_first_of(".[ ")));
    if (section == "reactor" || section == "benchmark") return "docs/input.md#mallard-reactor";
    return section.empty() ? "docs/input.md" : "docs/input.md#" + section;
}

std::string with_docs(const std::string & text) {
    if (text.find("See docs/") != std::string::npos || text.rfind("[error]", 0) == 0) return text;
    size_t begin = 0;
    while (begin < text.size() && text[begin] == '[') begin++;
    size_t end = begin;
    while (end < text.size() && (std::islower(static_cast<unsigned char>(text[end])) || text[end] == '_')) end++;
    if (end == begin || end == text.size()) return text;
    const char next = text[end];
    const bool key = next == '.' || next == ':' || (begin > 0 && next == ']') || (next == '[' && begin == 0) ||
                     text.compare(end, 2, " =") == 0;
    if (!key) return text;
    std::string out = text;
    while (!out.empty() && (out.back() == '\n' || out.back() == ' ')) out.pop_back();
    if (!out.empty() && out.back() != '.') out += ".";
    return out + " See " + docs_of(text.substr(begin, end - begin)) + ".";
}

size_t line_of(const Input & v) {
    const auto location = v.location();
    return location.is_ok() ? location.first_line_number() : 0;
}

size_t line_of(const Input & table, const std::string & key) {
    if (table.is_table() && table.as_table().entries().count(key)) return line_of(table.as_table().entries().at(key));
    return line_of(table);
}

namespace {

/** @brief A part of a key path: a name, or the element of an array by index ([2]) or by a key's value ([name = "x"]). */
struct PathPart {
    std::string name{};
    bool element = false;
    size_t index = std::string::npos;  // npos: by field and value
    std::string field{}, value{};
};

bool name_start(const char c) { return std::isalpha(static_cast<unsigned char>(c)) || c == '_'; }
bool name_char(const char c) { return std::isalnum(static_cast<unsigned char>(c)) || c == '_'; }

/** @brief The key path of text from at, with at moved past it; empty if none starts there. */
std::vector<PathPart> parse_path(const std::string & text, size_t & at) {
    std::vector<PathPart> parts;
    size_t i = at;
    auto name = [&](size_t & j) {
        const size_t begin = j;
        if (j >= text.size() || !name_start(text[j])) return std::string();
        while (j < text.size() && name_char(text[j])) j++;
        return text.substr(begin, j - begin);
    };
    PathPart first;
    first.name = name(i);
    if (first.name.empty()) return {};
    parts.push_back(first);
    while (i < text.size()) {
        if (text[i] == '.' && i + 1 < text.size() && name_start(text[i + 1])) {
            i++;
            parts.push_back({.name = name(i)});
        } else if (text[i] == '[' && i + 1 < text.size() && std::isdigit(static_cast<unsigned char>(text[i + 1]))) {
            size_t j = i + 1;
            while (j < text.size() && std::isdigit(static_cast<unsigned char>(text[j]))) j++;
            if (j >= text.size() || text[j] != ']') break;
            parts.push_back({.element = true, .index = std::stoul(text.substr(i + 1, j - i - 1))});
            i = j + 1;
        } else if (text[i] == '[') {
            size_t j = i + 1;
            PathPart part{.element = true};
            part.field = name(j);
            if (part.field.empty() || text.compare(j, 4, " = \"") != 0) break;
            const size_t close = text.find("\"]", j + 4);
            if (close == std::string::npos) break;
            part.value = text.substr(j + 4, close - j - 4);
            parts.push_back(part);
            i = close + 2;
        } else {
            break;
        }
    }
    at = i;
    return parts;
}

} // namespace

std::string key_in_text(const std::string & text) {
    size_t at = 0;
    if (text.rfind("line ", 0) == 0) {
        at = 5;
        while (at < text.size() && std::isdigit(static_cast<unsigned char>(text[at]))) at++;
        if (at == 5 || text.compare(at, 2, ": ") != 0) return "";
        at += 2;
    }
    const bool bracketed = at < text.size() && text[at] == '[';
    const size_t begin = at + bracketed;
    size_t end = begin;
    const std::vector<PathPart> parts = parse_path(text, end);
    if (parts.empty()) return "";
    const std::string key = text.substr(begin, end - begin);
    if (bracketed) return end < text.size() && text[end] == ']' ? key : "";
    const char next = end < text.size() ? text[end] : '\0';
    return next == ':' || (parts.size() > 1 && (next == ' ' || next == '\0')) ? key : "";
}

bool locate(const Input & input, Diagnostic & d) {
    size_t end = 0;
    const std::vector<PathPart> parts = parse_path(d.key, end);
    if (parts.empty() || end != d.key.size() || !input.is_table()) return false;
    const auto & root = input.as_table();
    if (!root.entries().count(parts[0].name) && !root.lookups_made().keys.contains(parts[0].name)) return false;
    const Input * v = &input;
    const Input * found = nullptr;
    for (const PathPart & part : parts) {
        const Input * next = nullptr;
        if (part.element && v->is_array()) {
            const auto & array = v->as_array();
            if (part.index != std::string::npos) {
                if (part.index < array.size()) next = &array[part.index];
            } else {
                for (const Input & item : array) {
                    if (!item.is_table() || !item.as_table().entries().count(part.field)) continue;
                    const Input & field = item.as_table().entries().at(part.field);
                    if (field.is_string() && field.as_string() == part.value) next = &item;
                }
            }
        } else if (!part.element && v->is_table() && v->as_table().entries().count(part.name)) {
            next = &v->as_table().entries().at(part.name);
        }
        if (!next) break;
        v = found = next;
    }
    if (!found) return true;
    const auto location = found->location();
    if (!location.is_ok()) return true;
    if (d.line == 0) d.line = location.first_line_number();
    if (d.line == location.first_line_number()) d.column = location.first_column_number();
    return true;
}

std::string suggest_value(const std::string & value, const std::vector<std::string> & names) {
    std::string best;
    size_t best_distance = std::max<size_t>(1, value.size() / 3) + 1;
    for (const auto & name : names) {
        const size_t distance = edit_distance(value, name);
        if (distance < best_distance) {
            best_distance = distance;
            best = name;
        }
    }
    if (!best.empty()) return "\"" + best + "\"";
    std::vector<std::string> containing;
    if (value.size() >= 3) {
        for (const auto & name : names) {
            if (lower(name).find(lower(value)) != std::string::npos) containing.push_back(name);
        }
    }
    if (containing.empty() || containing.size() > 3) return "";
    std::string text;
    for (size_t i = 0; i < containing.size(); i++) {
        text += (i == 0 ? "" : i + 1 == containing.size() ? " or " : ", ") + ("\"" + containing[i] + "\"");
    }
    return text;
}

std::string uppercase_name(const std::string & old, const std::vector<std::string> & names) {
    if (std::find(names.begin(), names.end(), old) != names.end()) return "";
    const auto key = [](const std::string & name) {
        std::string out;
        for (const char c : name) {
            if (c != '_') out += static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
        }
        return out;
    };
    std::string found;
    for (const auto & name : names) {
        if (key(name) != key(old)) continue;
        if (!found.empty()) return "";
        found = name;
    }
    return found;
}

InputError missing_key(const Input & table, const std::string & key, const std::string & fix) {
    Diagnostic d;
    d.key = key;
    d.line = line_of(table);
    const size_t dot = key.rfind('.');
    const std::string name = dot == std::string::npos ? key : key.substr(dot + 1);
    d.message = "missing; this key is required here";
    d.missing = true;
    d.fix = !fix.empty() ? fix
            : dot == std::string::npos
                ? "Add " + name + " = ... to the input"
                : "Add " + name + " = ... to [" + key.substr(0, dot) + "]";
    return InputError(d);
}

InputError not_accepted(const Input & table, const std::string & key, const std::string & value,
                        std::vector<std::string> valid) {
    Diagnostic d;
    d.key = key;
    const size_t dot = key.find_last_of('.');
    d.line = line_of(table, dot == std::string::npos ? key : key.substr(dot + 1));
    d.message = "\"" + value + "\" is not accepted";
    d.suggestion = suggest_value(value, valid);
    d.valid = std::move(valid);
    return InputError(d);
}

std::string find_choice_or(const Input & table, const std::string & path, const std::string & fallback,
                           std::vector<std::string> names) {
    const size_t dot = path.find_last_of('.');
    const std::string key = dot == std::string::npos ? path : path.substr(dot + 1);
    const std::string value = find_value_or<std::string>(table, key, fallback);
    record_options(path, names);
    if (std::find(names.begin(), names.end(), value) == names.end()) throw not_accepted(table, path, value, names);
    return value;
}

std::string find_choice(const Input & table, const std::string & path, std::vector<std::string> names) {
    const size_t dot = path.find_last_of('.');
    const std::string key = dot == std::string::npos ? path : path.substr(dot + 1);
    const std::string value = find_value<std::string>(table, key);
    record_options(path, names);
    if (std::find(names.begin(), names.end(), value) == names.end()) throw not_accepted(table, path, value, names);
    return value;
}

namespace input_detail {

namespace {

std::string value_text(const Input & v) {
    if (v.is_string()) return "\"" + v.as_string() + "\" (a string)";
    if (v.is_integer()) return std::to_string(v.as_integer()) + " (an integer)";
    if (v.is_floating()) {
        std::ostringstream os;
        os << v.as_floating();
        return os.str() + " (a float)";
    }
    if (v.is_boolean()) return v.as_boolean() ? "true" : "false";
    if (v.is_array()) return "an array";
    if (v.is_table()) return "a table";
    return "a date or time";
}

bool is_number_text(const std::string & s) {
    if (s.empty()) return false;
    char * end = nullptr;
    std::strtod(s.c_str(), &end);
    return end && *end == '\0';
}

} // namespace

std::string float_text(const double x, const bool single) {
    if (std::isnan(x)) return "nan";
    if (std::isinf(x)) return x > 0 ? "inf" : "-inf";
    // Whole numbers below 1e17 without an exponent: 60.0, not 6e+01
    const int whole = std::fabs(x) >= 1.0 ? static_cast<int>(std::floor(std::log10(std::fabs(x)))) + 1 : 1;
    std::string text;
    for (int digits = 1; digits <= 17; digits++) {
        char buffer[32];
        std::snprintf(buffer, sizeof(buffer), "%.*g", whole <= 17 ? std::max(digits, whole) : digits, x);
        text = buffer;
        const double back = std::strtod(buffer, nullptr);
        if (single ? static_cast<float>(back) == static_cast<float>(x) : back == x) break;
    }
    if (text.find_first_of(".e") == std::string::npos) text += ".0";
    return text;
}

std::string string_text(const std::string & s) {
    std::string out = "\"";
    for (const char c : s) {
        const auto u = static_cast<unsigned char>(c);
        if (c == '"' || c == '\\') {
            out += '\\';
            out += c;
        } else if (c == '\n') {
            out += "\\n";
        } else if (c == '\t') {
            out += "\\t";
        } else if (u < 0x20 || u == 0x7f) {
            char buffer[8];
            std::snprintf(buffer, sizeof(buffer), "\\u%04x", static_cast<unsigned>(u));
            out += buffer;
        } else {
            out += c;
        }
    }
    return out + "\"";
}

InputError wrong_type(const Input & v, const std::string & key, const std::string & wanted, int64_t lo, int64_t hi) {
    Diagnostic d;
    d.key = key;
    d.line = line_of(v);
    const bool integer = wanted.find("integer") != std::string::npos && wanted.find("array") == std::string::npos;
    if (integer && v.is_integer()) {
        d.message = std::to_string(v.as_integer()) + " is out of range";
        d.expected = wanted + (lo == 0 ? " up to " + std::to_string(hi) : " from " + std::to_string(lo) + " to " +
                                                                           std::to_string(hi));
        return InputError(d);
    }
    d.message = "is " + value_text(v) + ", but must be " + wanted;
    if (integer && v.is_floating() && v.as_floating() == std::floor(v.as_floating())) {
        d.fix = "Write it without a decimal point: " + std::to_string(static_cast<long long>(v.as_floating()));
    } else if ((integer || wanted == "a number") && v.is_string() && is_number_text(v.as_string())) {
        d.fix = "Remove the quotes: " + v.as_string();
    } else if (wanted == "true or false" && v.is_string() && (v.as_string() == "true" || v.as_string() == "false")) {
        d.fix = "Remove the quotes: " + v.as_string();
    } else if (wanted.rfind("a string", 0) == 0 && !v.is_array() && !v.is_table()) {
        d.fix = "Put the value in double quotes";
    } else if (wanted.rfind("an array", 0) == 0 && v.is_table()) {
        d.fix = "For a list of tables, write each one's header with double brackets: [[" + key + "]]";
    } else if (wanted.rfind("an array", 0) == 0 && !v.is_array()) {
        d.fix = "Write it in square brackets, e.g. [a, b]";
    } else if (wanted == "a table" && v.is_array_of_tables()) {
        d.fix = "For one table, write its header with single brackets: [" + key + "]";
    } else if (wanted == "a table") {
        d.fix = "Write it as a table: " + key + " = { ... }";
    }
    return InputError(d);
}

const Input * holder(const Input & v, const std::string & key) {
    if (v.is_table()) return &v;
    if (v.is_empty()) return nullptr;
    Diagnostic d;
    d.key = key;
    d.line = line_of(v);
    d.message = "is looked up in " + value_text(v) + ", which is not a table";
    d.fix = "Write the entry as a table, e.g. { " + key + " = ... }";
    throw InputError(d);
}

const Input * holder(const Input & v, const std::string & table, const std::string & key) {
    const Input * outer = holder(v, table + "." + key);
    if (!outer || !outer->as_table().contains(table)) return nullptr;
    const Input & inner = outer->as_table().at(table);
    if (!inner.is_table()) throw wrong_type(inner, path_of(v, table), "a table", 0, 0);
    return &inner;
}

} // namespace input_detail

namespace {

std::string expected_text(const Dimension & d) {
    if (d.same_as(dim::none)) return "a number";
    std::string text = d.describe();
    const std::string examples = d.examples();
    if (!examples.empty()) text += ", e.g. in " + examples;
    return text + "; a number without a unit is in " + d.plain_unit;
}

[[noreturn]] void value_error(const Input & v, const std::string & key, const Dimension & d, const std::string & message,
                              const std::string & suggestion = "") {
    Diagnostic diagnostic;
    diagnostic.key = key;
    const auto location = v.location();
    diagnostic.line = location.is_ok() ? location.first_line_number() : 0;
    diagnostic.message = message;
    diagnostic.suggestion = suggestion;
    diagnostic.expected = expected_text(d);
    diagnostic.docs = "docs/guide/input_files.md#units";
    throw InputError(diagnostic);
}

std::string number_text(const double x) {
    std::ostringstream text;
    text << std::setprecision(17) << x;
    return text.str();
}

} // namespace

double quantity(const Input & v, const std::string & key, const Dimension & dimension) {
    record_dimension(key, dimension);
    if (v.is_floating()) return v.as_floating();
    if (v.is_integer()) return static_cast<double>(v.as_integer());
    if (!v.is_string()) {
        value_error(v, key, dimension,
                    "is " + input_detail::value_text(v) + ", but must be a number" +
                        (dimension.same_as(dim::none) ? "" : ", or a string of a number and a unit"));
    }
    const std::string & text = v.as_string();
    Quantity q;
    try {
        q = parse_quantity(text);
    } catch (const UnitError & e) {
        value_error(v, key, dimension, e.what(), e.suggestion);
    }
    if (!q.has_unit) return q.value;
    if (!q.dimension.same_as(dimension)) {
        const std::string what = q.dimension.same_as(dim::none) ? "is dimensionless"
                                                                 : "has the dimension of " + q.dimension.describe();
        value_error(v, key, dimension, "\"" + text + "\" " + what);
    }
    if (q.absolute && dimension.interval) {
        value_error(v, key, dimension,
                    "\"" + text + "\" is an absolute temperature, but this key is a temperature difference: use K or degR");
    }
    return q.value / dimension.plain;
}

std::string quantity_or_expression(const Input & v, const std::string & key, const Dimension & dimension) {
    record_dimension(key, dimension);
    // Numbers as the solver reads them (in its precision), as expressions always have
    if (!v.is_string()) return number_text(static_cast<double>(as_real(v, key, dimension)));
    return has_unit(v.as_string()) ? number_text(quantity(v, key, dimension)) : v.as_string();
}
