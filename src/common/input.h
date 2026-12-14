/**
 * @file input.h
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Lookup of real-valued input parameters.
 * @version 0.1
 * @date 2026-10-02
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#ifndef INPUT_H
#define INPUT_H

#include <algorithm>
#include <cstddef>
#include <iomanip>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include <toml.hpp>

#include "common_typedef.h"
#include "diagnostic_code.h"
#include "units.h"

/**
 * @brief How setup reads a key, as the accessors below record it: the type it
 *        asks for, its physical dimension, and the value it uses when the key is
 *        absent, or that it is required. The key records (resolve_input) are
 *        made of these.
 */
struct KeyUse {
    std::string type;       // bool, integer, number, string, array, or empty if not recorded
    Dimension dimension{};  // of a number; dim::none if it has none
    std::string fallback;   // the value used when absent, as TOML writes it
    bool required = false;
    std::string unset;      // what absence means for a key with no default ("no wall-clock limit"), or empty
};

/**
 * @brief A TOML table that records which keys the program looked up, present
 *        or not. Copies share the record, so a key read through a copy counts
 *        as read. Iterating the table counts every key as read. Mallard code
 *        holds the input only as Input: a conversion to toml::value would
 *        iterate it (src/CMakeLists.txt rejects toml::value). Keys are sorted, so
 *        what iterates a table (the species of a composition) does it in one order,
 *        whatever the file's order and the standard library: results do not
 *        depend on them, and the resolved input, sorted too, runs bitwise the same.
 */
template <typename K, typename V>
class InputTable : public std::map<K, V> {
        using Base = std::map<K, V>;

    public:
        struct Lookups {
            std::set<K> keys;
            std::map<K, KeyUse> uses;
            std::set<K> optional;
            std::set<K> not_applicable;
            bool all = false;
            bool inspected = false;  // its entries were read without lookups (entries())
        };

        using Base::Base;
        InputTable() = default;

        auto find(const K & k) { note(k); return Base::find(k); }
        auto find(const K & k) const { note(k); return Base::find(k); }
        V & at(const K & k) { note(k); return Base::at(k); }
        const V & at(const K & k) const { note(k); return Base::at(k); }
        std::size_t count(const K & k) const { note(k); return Base::count(k); }
        bool contains(const K & k) const { note(k); return Base::contains(k); }
        /** @brief Whether the table holds k, an optional key: a read of it that follows records no requirement. */
        bool contains_optional(const K & k) const {
            lookups->optional.insert(k);
            return contains(k);
        }
        V & operator[](const K & k) { note(k); return Base::operator[](k); }

        auto begin() { lookups->all = true; return Base::begin(); }
        auto begin() const { lookups->all = true; return Base::begin(); }
        auto cbegin() const { lookups->all = true; return Base::cbegin(); }

        /** @brief The entries, without counting them as read; the table is recorded as inspected. */
        const Base & entries() const { lookups->inspected = true; return *this; }
        Base & entries() { lookups->inspected = true; return *this; }
        /** @brief The entries, with nothing recorded at all. */
        const Base & unobserved() const { return *this; }
        const Lookups & lookups_made() const { return *lookups; }
        /**
         * @brief Sets the table's lookups aside, all but which keys are optional, and records anew: what reads it
         *        next is then what read it alone (mallard session's setup stages). @return the lookups set aside
         */
        Lookups set_aside_lookups() const {
            Lookups aside = *lookups;
            lookups->keys.clear();
            lookups->uses.clear();
            lookups->all = false;
            lookups->inspected = false;
            return aside;
        }
        /** @brief Puts lookups set aside back, with the ones made since after them. */
        void restore_lookups(const Lookups & aside) const {
            const Lookups since = *lookups;
            *lookups = aside;
            merge_lookups(since);
        }
        /** @brief Adds lookups made elsewhere to this table's, as if they had been made on it. */
        void merge_lookups(const Lookups & more) const {
            lookups->keys.insert(more.keys.begin(), more.keys.end());
            for (const auto & [k, use] : more.uses) lookups->uses[k] = use;
            lookups->optional.insert(more.optional.begin(), more.optional.end());
            lookups->all = lookups->all || more.all;
            lookups->inspected = lookups->inspected || more.inspected;
        }
        void record_use(const K & k, KeyUse use) const {
            if (lookups->not_applicable.contains(k)) return;
            note(k);
            if (lookups->optional.contains(k)) use.required = false;
            lookups->uses[k] = std::move(use);
        }
        /**
         * @brief Keys that don't apply to this table (those of other types of a [[boundaries]] entry): their
         *        lookups, made and to come, are not recorded, so the key catalog leaves them out.
         */
        void not_applicable(const std::vector<K> & keys) const {
            for (const K & k : keys) {
                lookups->not_applicable.insert(k);
                lookups->keys.erase(k);
                lookups->uses.erase(k);
            }
        }
        void forget_lookups() { lookups = std::make_shared<Lookups>(); }
        /** @brief Where the table is in its input file ("boundaries[2]"), empty for the root or a table the program made. */
        const std::string & path() const { return path_; }
        void set_path(std::string path) { path_ = std::move(path); }

    private:
        void note(const K & k) const {
            if (!lookups->not_applicable.contains(k)) lookups->keys.insert(k);
        }

        std::shared_ptr<Lookups> lookups = std::make_shared<Lookups>();
        std::string path_;
};

struct InputConfig : toml::type_config {
    template <typename K, typename V>
    using table_type = InputTable<K, V>;
};

/**
 * @brief A parsed input file. Every read goes through InputTable, so the keys
 *        no setup code read are known afterwards (see unused_keys).
 */
using Input = toml::basic_value<InputConfig>;

/**
 * @brief Whether the table holds an optional key. Setup tests a key it reads only
 *        if present with this rather than contains(), so that the read, which
 *        would otherwise record the key as required, records it as optional.
 */
inline bool contains_optional(const Input & table, const std::string & key) {
    return table.as_table().contains_optional(key);
}

/** @brief Parse an input file, with no key counted as read. */
Input parse_input(const std::string & filename);
/** @brief Parse TOML text, with no key counted as read. */
Input parse_input_string(const std::string & text, const std::string & name = "input");

/** @brief A copy of an input whose reads (e.g. formatting it) do not count as reads of the original. */
Input unrecorded(Input value);

/**
 * @brief A problem with one key of the input, as normal runs and --check report
 *        it: what is wrong, where, what the key takes, what to do about it, and
 *        where the docs explain it.
 */
struct Diagnostic {
    std::string key{};                // e.g. "mesh.Nxx" or "boundaries[2].tpye"
    std::size_t line = 0;             // 0 if unknown
    std::string message{};            // what is wrong
    std::vector<std::string> valid{}; // accepted values, if a closed set
    std::string suggestion{};         // full path of the likely intended key (or value, or unit), or empty
    std::string expected{};           // what the key takes, e.g. "pressure (kg m^-1 s^-2): Pa, kPa, bar, atm, psi"
    std::string fix{};                // what to do, as a sentence, or empty
    std::string docs{};               // page and anchor of the docs; the key's section of docs/input.md if empty
    std::size_t column = 0;           // of the key's value (or its table) on line, 0 if unknown
    bool missing = false;             // a required key, table or file that is absent: incomplete, not wrong
};

/**
 * @brief Keys of the input that were never read, outermost first (a table
 *        nobody read is reported, not its contents), each with the closest key
 *        the setup looked up, at the same level or (exact name) elsewhere.
 */
std::vector<Diagnostic> unused_keys(const Input & input);

/** @brief A key path from its file name in the key catalog, which percent-encodes it (tools/dev/input_catalog.py). */
std::string catalog_key_of_file(const std::string & stem);

/** @brief The key paths of the key catalog (docs/input-keys/: no indices, regions.<name>); empty if not found. */
const std::set<std::string> & catalog_keys();

/**
 * @brief The keys of the input unknown to Mallard, for a setup that stopped before it read them all: keys setup did
 *        not read, also within tables it did not read, that are not in catalog, named like no part of its keys nor
 *        any key setup looked up, and not in a table of species or data columns (X, Y, rhoY, lewis, units). None if
 *        catalog is empty.
 */
std::vector<Diagnostic> unknown_keys(const Input & input, const std::set<std::string> & catalog);

/** @brief "line 12: mesh.Nxx (did you mean mesh.Nx?)". */
std::string describe(const Diagnostic & key);

/**
 * @brief The message of an invalid value: "line 12: boundaries[0].p: \"300 K\"
 *        has the dimension of temperature (K). Expected ... Fix. See ...".
 */
std::string explain(const Diagnostic & d);

/** @brief The section of docs/input.md that documents a key path: "docs/input.md#mesh" for "mesh.Nx". */
std::string docs_of(const std::string & key);

/**
 * @brief The text of an error that starts with a key ("mesh.Nx must ...",
 *        "[mesh] angle ..."), followed by the docs of the key's table.
 */
std::string with_docs(const std::string & text);

/**
 * @brief The key path an error or warning starts with, after an optional "line N: ": "mesh.Nx" of "mesh.Nx must
 *        be positive", "boundaries[0].T" of "line 3: boundaries[0].T: missing", "mesh" of "[mesh] angle ...";
 *        empty if it starts with none. A single name counts only followed by ':' or as [name].
 */
std::string key_in_text(const std::string & text);

/**
 * @brief Where d.key is in the input: its value's line and column, or those of the innermost table of its path
 *        the input has. Keeps a line d has and takes the column only on that line. Returns whether d.key is a
 *        key path whose first name the input has or setup looked up.
 */
bool locate(const Input & input, Diagnostic & d);

/** @brief The line of a value in its input file, or 0 if the program set it. */
std::size_t line_of(const Input & v);
/** @brief The line of table.key, or of the table itself if the key is absent (0 if unknown). */
std::size_t line_of(const Input & table, const std::string & key);

/**
 * @brief The names a mistyped value most likely meant, quoted: the closest by
 *        edit distance (ignoring case), else up to three that contain it
 *        ("\"wall_adiabatic\" or \"wall_isothermal\""), else empty.
 */
std::string suggest_value(const std::string & value, const std::vector<std::string> & names);

/**
 * @brief The one name of names that `old`, an output name of a release
 *        before 0.11.0, became when output names became uppercase
 *        (integrals_kinetic_energy: integrals_KINETIC_ENERGY,
 *        forces_wall_Fx_pressure: forces_wall_F_X_PRESSURE, outlet_mean_P:
 *        outlet_MEAN_P), or empty if none or several.
 */
std::string uppercase_name(const std::string & old, const std::vector<std::string> & names);

/**
 * @brief An invalid or missing input value. The message names the key and the
 *        offending value; the caller adds the input file name.
 */
struct InputError : std::runtime_error {
    /** @brief An error given as text, with the docs of the key it starts with ("mesh.Nx must ..."). */
    explicit InputError(const std::string & text) : std::runtime_error(with_docs(text)) {}
    explicit InputError(const char * text) : InputError(std::string(text)) {}
    explicit InputError(Diagnostic d) : std::runtime_error(explain(d)), diagnostic(std::move(d)) {}
    Diagnostic diagnostic;  // empty key for errors given as text only
    const char * code = diagnostic_code::INPUT;
};

/**
 * @brief Throws an InputError (E-KEY-UNUSED) listing the keys no setup code
 *        read, if there are any: once the setup has read every key it takes.
 */
void reject_unused_keys(const Input & input);

/**
 * @brief The unused keys with a suggestion, for an error that stopped the setup:
 *        "\npossibly misspelled:\n  line 3: mesh.Nxx (did you mean mesh.Nx?)", or empty.
 */
std::string possibly_misspelled(const Input & input);

/** @brief A required key that is absent: names it, the line of its table, and its docs. */
InputError missing_key(const Input & table, const std::string & key, const std::string & fix = "");

/**
 * @brief A value outside a closed set: names the key (a full path, whose last
 *        part is read from table for the line), the accepted values and the closest one.
 */
InputError not_accepted(const Input & table, const std::string & key, const std::string & value,
                        std::vector<std::string> valid);

/** @brief Record the values a key accepts, by its path ("numerics.riemann_solver"; indices are dropped). */
void record_options(const std::string & key, std::vector<std::string> names);

/** @brief A key path as the catalog lists it: no array indices, and regions.<name> for every named region. */
std::string catalog_path(const std::string & path);

/** @brief Record that a key takes an expression of these variables, by its path (indices are dropped). */
void record_expression(const std::string & key, const std::vector<std::string> & variables);

/** @brief Record variables of expressions that the case defines (of its species, of its data), not every case has. */
void record_case_variables(const std::vector<std::string> & names);

/** @brief Record when a key applies, where setup reads it only then ("3D", "type = \"farfield\""), by its path. */
void record_when(const std::string & key, const std::string & when);

/**
 * @brief Record that a key's values name things the case defines elsewhere, by its path: "regions" ([regions] or
 *        the mesh's), "zones" (boundary zones of the mesh), "species" (of the mechanism), "fields" (output fields),
 *        "particle_fields" (particle variables and [[particles.quantities]]) or "field_products" ("A*B").
 */
void record_reference(const std::string & key, const std::string & names);

/**
 * @brief Record what an array key of a typed entry holds under that entry's type (the table's `type`, "" for none),
 *        by its path, so a client can start an entry of that type: "point" (a position), "points" (a list of
 *        them), "direction", "extent" (a length along each axis), or "[n]", n of the key's own kind (n_points
 *        [n_u, n_v], angles [a, b]); "extent[n]" for an extent of n lengths other than the dimension's.
 */
void record_shape(const std::string & key, const std::string & type, const std::string & shape);

/** @brief A key of an entry that is set, or with value, whose value is value or a list that holds it. */
struct KeyCondition {
    std::string key;
    std::string value;
};

/** @brief Record that setup reads a key only when its entry meets one of these conditions, by its path. */
void record_with(const std::string & key, std::vector<KeyCondition> any_of);

/**
 * @brief Record what a key or section needs elsewhere in the input, by its path: any one of these alternatives,
 *        each met when all of its conditions are (keys by their full paths: [chemistry] set, physics.gas = "mixture").
 */
void record_requires(const std::string & key, std::vector<std::vector<KeyCondition>> any_of);

/** @brief A default that depends on another key's value: that key's path, and the default (as TOML) for each value. */
struct DefaultBy {
    std::string key;
    std::map<std::string, std::string> defaults;
};

/** @brief Record that a key's default depends on another key's value (les.C on les.model), by its path. */
void record_default_by(const std::string & key, DefaultBy by);

/** @brief A key setup looked up, as the accessors recorded it, and the value the run used. */
struct KeyRecord {
    std::string path;                 // "boundaries[0].p"
    KeyUse use;                       // empty type if only looked up (contains, a table, a value read directly)
    std::vector<std::string> values;  // accepted values, if a closed set
    std::vector<std::string> expression;      // the variables of an expression it takes, if it takes one
    std::vector<std::string> case_variables;  // those of them the case defines (record_case_variables)
    std::string when;                 // when it applies (record_when), or empty
    DefaultBy default_by;             // the default for each value of another key (record_default_by), or no key
    std::string references;           // what its values name (record_reference), or empty
    std::vector<KeyCondition> with;   // the conditions on its entry under which setup reads it (record_with)
    std::vector<std::vector<KeyCondition>> requirements;  // what it needs elsewhere in the input (record_requires)
    std::map<std::string, std::string> shapes;  // what it holds under each type of its entry (record_shape)
    bool set = false;                 // in the input, or written into it by the program (a preset, --restart)
    bool by_name = true;              // looked up by its name, not only read by iterating its table
    bool iterated = false;            // a table whose entries setup iterated
    bool optional = false;            // looked up as optional (contains_optional): it applies, set or not
    std::string value;                // as TOML: the input's (in the key's plain units) or the default; empty
                                      // for a table, an array of tables, or a key with neither
};

/**
 * @brief The input as setup used it, from the accessors' records: every key
 *        looked up, and the input with every key explicit (toml), which runs
 *        bitwise the same and resolves to the same text. Keys the setup did not
 *        read are left out; so are tables the input leaves out, whose presence
 *        can turn a feature on.
 */
struct ResolvedInput {
    std::vector<KeyRecord> keys;  // in the order of toml
    std::string toml;

    /** @brief The record of a key path ("numerics.riemann_solver"), or nullptr. */
    const KeyRecord * find(const std::string & path) const;
};

/** @brief The records of the keys setup looked up in the input, and the input they resolve to. */
ResolvedInput resolve_input(const Input & input);

/**
 * @brief The key catalog of the records: every key path (without array indices),
 *        whether the input set it, and its KeyUse and accepted values, as JSON. The selectors of an entry are
 *        its string keys of accepted values (physics.gas, physics.type, a region's type); each key read in an
 *        entry with selectors lists their values there ("read_under", "required_under": {"gas": "mixture", ...},
 *        "" for a selector not read), and the entry's table lists those of each of its entries ("entries"), from
 *        which tools/dev/input_catalog.py finds the selectors that decide where a key applies.
 */
std::string key_catalog(const ResolvedInput & resolved);

/**
 * @brief The entry of options named by value, or an error listing the accepted
 *        values; records them for the key catalog.
 */
template <typename T>
auto find_option(const std::unordered_map<std::string, T> & options, const std::string & key,
                 const std::string & value, const std::size_t line = 0) {
    std::vector<std::string> names;
    for (const auto & entry : options) names.push_back(entry.first);
    std::sort(names.begin(), names.end());
    record_options(key, names);
    const auto it = options.find(value);
    if (it == options.end()) {
        Diagnostic d;
        d.key = key;
        d.line = line;
        d.message = "\"" + value + "\" is not accepted";
        d.valid = names;
        d.suggestion = suggest_value(value, names);
        throw InputError(d);
    }
    return it;
}

namespace input_detail {

template <typename T> struct is_vector : std::false_type {};
template <typename T, typename A> struct is_vector<std::vector<T, A>> : std::true_type {};

template <typename T> std::string type_name() {
    if constexpr (std::is_same_v<T, bool>) return "bool";
    else if constexpr (std::is_integral_v<T>) return "integer";
    else if constexpr (std::is_floating_point_v<T>) return "number";
    else if constexpr (std::is_convertible_v<T, std::string>) return "string";
    else if constexpr (is_vector<T>::value) return "array";
    else return "";
}

/** @brief The shortest TOML float that reads back as x: as a double, or as a float if single. */
std::string float_text(double x, bool single = false);
/** @brief A TOML basic string, quoted and escaped. */
std::string string_text(const std::string & s);

template <typename T> std::string toml_text(const T & x) {
    if constexpr (std::is_same_v<T, bool>) {
        return x ? "true" : "false";
    } else if constexpr (std::is_integral_v<T>) {
        return std::to_string(x);
    } else if constexpr (std::is_floating_point_v<T>) {
        return float_text(static_cast<double>(x), sizeof(T) < sizeof(double));
    } else if constexpr (std::is_convertible_v<T, std::string>) {
        return string_text(std::string(x));
    } else if constexpr (is_vector<T>::value) {
        std::string t;
        for (const auto & item : x) t += (t.empty() ? "" : ", ") + toml_text(item);
        return "[" + t + "]";
    } else {
        return "";
    }
}

/** @brief The table holding the key, if every enclosing table is in the input. */
inline const InputTable<std::string, Input> * table_of(const Input & v) {
    return v.is_table() ? &v.as_table() : nullptr;
}
inline const InputTable<std::string, Input> * table_of(const Input & v, const std::string & table) {
    return v.is_table() && v.contains(table) && v.at(table).is_table() ? &v.at(table).as_table() : nullptr;
}

/** @brief The full path of key in v ("reactor.T"): key prefixed by the path of the table v, if it has one. */
inline std::string path_of(const Input & v, const std::string & key) {
    return v.is_table() && !v.as_table().path().empty() ? v.as_table().path() + "." + key : key;
}

/**
 * @brief The table the accessors read key from: v, or nullptr if v is empty (no
 *        table given); an InputError naming key if v is a value of another type.
 */
const Input * holder(const Input & v, const std::string & key);
/** @brief v's table named table, or nullptr if it is absent; an InputError if it is not a table. */
const Input * holder(const Input & v, const std::string & table, const std::string & key);

/** @brief The value of key in table (nullptr: no table), recording how it is read; nullptr if absent. */
inline const Input * lookup(const Input * table, const std::string & key, KeyUse use) {
    if (!table) return nullptr;
    const auto & t = table->as_table();
    t.record_use(key, std::move(use));
    return t.contains(key) ? &t.at(key) : nullptr;
}

/** @brief The KeyUse of a real-valued key of this dimension, with this fallback text or required. */
inline KeyUse real_use(const std::string & type, const Dimension & dimension, std::string fallback, bool required) {
    return {type, dimension, std::move(fallback), required, ""};
}

/** @brief What a value of type T is called in messages: "an integer", "an array of strings". */
template <typename T> std::string wanted() {
    if constexpr (std::is_same_v<T, bool>) return "true or false";
    else if constexpr (std::is_integral_v<T> && std::is_unsigned_v<T>) return "a non-negative integer";
    else if constexpr (std::is_integral_v<T>) return "an integer";
    else if constexpr (std::is_floating_point_v<T>) return "a number";
    else if constexpr (std::is_convertible_v<T, std::string>) return "a string (in quotes)";
    else if constexpr (is_vector<T>::value) {
        using E = typename T::value_type;
        if constexpr (std::is_same_v<E, Input>) return "an array";
        else if constexpr (std::is_convertible_v<E, std::string>) return "an array of strings";
        else if constexpr (std::is_integral_v<E>) return "an array of integers";
        else return "an array of numbers";
    } else {
        return "a table";
    }
}

/** @brief An InputError for a value of the wrong type or out of range. */
InputError wrong_type(const Input & v, const std::string & key, const std::string & wanted, int64_t lo, int64_t hi);

/** @brief The value as T, or an InputError naming the key, its line and the type it takes. */
template <typename T> T get(const Input & v, const std::string & key) {
    if constexpr (std::is_same_v<T, bool>) {
        if (!v.is_boolean()) throw wrong_type(v, key, wanted<T>(), 0, 0);
        return v.as_boolean();
    } else if constexpr (std::is_integral_v<T>) {
        constexpr int64_t lo = std::is_unsigned_v<T> ? 0 : static_cast<int64_t>(std::numeric_limits<T>::min());
        constexpr int64_t hi = sizeof(T) >= sizeof(int64_t) ? std::numeric_limits<int64_t>::max()
                                                            : static_cast<int64_t>(std::numeric_limits<T>::max());
        if (!v.is_integer() || v.as_integer() < lo || v.as_integer() > hi) throw wrong_type(v, key, wanted<T>(), lo, hi);
        return static_cast<T>(v.as_integer());
    } else if constexpr (std::is_floating_point_v<T>) {
        if (v.is_integer()) return static_cast<T>(v.as_integer());
        if (!v.is_floating()) throw wrong_type(v, key, wanted<T>(), 0, 0);
        return static_cast<T>(v.as_floating());
    } else if constexpr (std::is_convertible_v<T, std::string>) {
        if (!v.is_string()) throw wrong_type(v, key, wanted<T>(), 0, 0);
        return v.as_string();
    } else if constexpr (is_vector<T>::value) {
        if (!v.is_array()) throw wrong_type(v, key, wanted<T>(), 0, 0);
        T out;
        const auto & array = v.as_array();
        for (std::size_t i = 0; i < array.size(); i++) {
            using E = typename T::value_type;
            if constexpr (std::is_same_v<E, Input>) {
                out.push_back(array[i]);
            } else {
                out.push_back(get<E>(array[i], key + "[" + std::to_string(i) + "]"));
            }
        }
        return out;
    } else {
        return toml::get<T>(v);
    }
}

} // namespace input_detail

/**
 * Lookups of typed values, the way setup reads every key that is not a real
 * number: like toml::find and toml::find_or, but a value of the wrong type is
 * an error naming the key and its line rather than toml::find_or's silent
 * fallback, and an integer is accepted for a float. They record the type and
 * the fallback (or that the key is required) for the key catalog.
 * src/CMakeLists.txt rejects toml::find and toml::find_or.
 */
template <typename T, typename... Tables>
T find_value(const Input & v, const Tables &... keys) {
    static_assert(sizeof...(Tables) == 1 || sizeof...(Tables) == 2, "find_value(v, [table,] key)");
    const std::string path[] = {keys...};
    const std::string & key = path[sizeof...(Tables) - 1];
    const Input * table = sizeof...(Tables) == 1 ? input_detail::holder(v, key) : input_detail::holder(v, path[0], key);
    const std::string name = input_detail::path_of(v, sizeof...(Tables) == 1 ? key : path[0] + "." + key);
    const Input * value = input_detail::lookup(table, key, {input_detail::type_name<T>(), {}, "", true, ""});
    if (!value) throw missing_key(table ? *table : v, name);
    return input_detail::get<T>(*value, name);
}

template <typename T>
T find_value_or(const Input & v, const std::string & key, const T & fallback) {
    const Input * value = input_detail::lookup(input_detail::holder(v, key), key,
                                               {input_detail::type_name<T>(), {}, input_detail::toml_text(fallback), false, ""});
    return value ? input_detail::get<T>(*value, input_detail::path_of(v, key)) : fallback;
}

template <typename T>
T find_value_or(const Input & v, const std::string & table_name, const std::string & key, const T & fallback) {
    const Input * value = input_detail::lookup(input_detail::holder(v, table_name, key), key,
                                               {input_detail::type_name<T>(), {}, input_detail::toml_text(fallback), false, ""});
    return value ? input_detail::get<T>(*value, input_detail::path_of(v, table_name + "." + key)) : fallback;
}

/**
 * @brief A string key that takes one of names: its value, or fallback if the table leaves it out; any other value
 *        is an error listing names, which are recorded for the key catalog. path: the key's full path.
 */
std::string find_choice_or(const Input & table, const std::string & path, const std::string & fallback,
                           std::vector<std::string> names);

/** @brief find_choice_or for a required key. */
std::string find_choice(const Input & table, const std::string & path, std::vector<std::string> names);

/**
 * Optional keys with no default: absent, the feature they set is off or the run
 * chooses, which `unset` says for the key catalog ("no wall-clock limit"). Such a
 * key never takes a value that stands for "off" (-1, 0, "").
 */
template <typename T>
std::optional<T> find_optional(const Input & v, const std::string & key, const std::string & unset) {
    const Input * value = input_detail::lookup(input_detail::holder(v, key), key,
                                               {input_detail::type_name<T>(), {}, "", false, unset});
    if (!value) return std::nullopt;
    return input_detail::get<T>(*value, input_detail::path_of(v, key));
}

template <typename T>
std::optional<T> find_optional(const Input & v, const std::string & table_name, const std::string & key,
                               const std::string & unset) {
    const Input * value = input_detail::lookup(input_detail::holder(v, table_name, key), key,
                                               {input_detail::type_name<T>(), {}, "", false, unset});
    if (!value) return std::nullopt;
    return input_detail::get<T>(*value, input_detail::path_of(v, table_name + "." + key));
}

/**
 * Real-valued lookups. Each names the key's Dimension: a value is a plain
 * number (SI, or the unit the key documents: Dimension::plain) or a string
 * with a unit ("1 atm", "300 K", "5 mm"), converted on read; a unit of the
 * wrong dimension is an error naming the key and the expected dimension.
 * Integers count as numbers: TOML tells them from floats, and
 * find_value_or<double> would silently fall back to its default for `cfl = 1`.
 * The find_ helpers record each key's dimension, default or requiredness for
 * the key catalog.
 */

/** @brief The value of v in the units the key reads (SI unless the dimension says otherwise). */
double quantity(const Input & v, const std::string & key, const Dimension & dimension);

/**
 * @brief The text of an expression in x, y, z (and t) for a value that is a
 *        number or a quantity with a unit (converted as quantity() does), or
 *        else an expression, which is in SI units.
 */
std::string quantity_or_expression(const Input & v, const std::string & key, const Dimension & dimension);

inline rtype as_real(const Input & v, const std::string & key, const Dimension & dimension) {
    return static_cast<rtype>(quantity(v, key, dimension));
}

/** @brief Double-precision lookups, for inputs of the chemistry (double in every build). */
inline double as_double(const Input & v, const std::string & key, const Dimension & dimension) {
    return quantity(v, key, dimension);
}

inline double find_double(const Input & v, const std::string & key, const Dimension & dimension) {
    const Input * value = input_detail::lookup(input_detail::holder(v, key), key,
                                               input_detail::real_use("number", dimension, "", true));
    const std::string name = input_detail::path_of(v, key);
    if (!value) throw missing_key(v, name);
    return as_double(*value, name, dimension);
}

inline double find_double_or(const Input & v, const std::string & key, const Dimension & dimension,
                             const double fallback) {
    const Input * value = input_detail::lookup(
        input_detail::holder(v, key), key, input_detail::real_use("number", dimension, input_detail::toml_text(fallback), false));
    return value ? as_double(*value, input_detail::path_of(v, key), dimension) : fallback;
}

/** @brief An optional double-precision key with no default; `unset` says what absence means (see find_optional). */
inline std::optional<double> find_double_optional(const Input & v, const std::string & key, const Dimension & dimension,
                                                  const std::string & unset) {
    const Input * value = input_detail::lookup(input_detail::holder(v, key), key, {"number", dimension, "", false, unset});
    if (!value) return std::nullopt;
    return as_double(*value, input_detail::path_of(v, key), dimension);
}

inline rtype find_real(const Input & v, const std::string & key, const Dimension & dimension) {
    const Input * value = input_detail::lookup(input_detail::holder(v, key), key,
                                               input_detail::real_use("number", dimension, "", true));
    const std::string name = input_detail::path_of(v, key);
    if (!value) throw missing_key(v, name);
    return as_real(*value, name, dimension);
}

inline rtype find_real(const Input & v, const std::string & table, const std::string & key,
                       const Dimension & dimension) {
    const Input * t = input_detail::holder(v, table, key);
    const Input * value = input_detail::lookup(t, key, input_detail::real_use("number", dimension, "", true));
    const std::string name = input_detail::path_of(v, table + "." + key);
    if (!value) throw missing_key(t ? *t : v, name);
    return as_real(*value, name, dimension);
}

inline rtype find_real_or(const Input & v, const std::string & key, const Dimension & dimension,
                          const rtype fallback) {
    const Input * value = input_detail::lookup(
        input_detail::holder(v, key), key, input_detail::real_use("number", dimension, input_detail::toml_text(fallback), false));
    return value ? as_real(*value, input_detail::path_of(v, key), dimension) : fallback;
}

inline rtype find_real_or(const Input & v, const std::string & table, const std::string & key,
                          const Dimension & dimension, const rtype fallback) {
    const Input * value = input_detail::lookup(
        input_detail::holder(v, table, key), key,
        input_detail::real_use("number", dimension, input_detail::toml_text(fallback), false));
    return value ? as_real(*value, input_detail::path_of(v, table + "." + key), dimension) : fallback;
}

/** @brief An optional real-valued key with no default; `unset` says what absence means (see find_optional). */
inline std::optional<rtype> find_real_optional(const Input & v, const std::string & key, const Dimension & dimension,
                                               const std::string & unset) {
    const Input * value = input_detail::lookup(input_detail::holder(v, key), key, {"number", dimension, "", false, unset});
    if (!value) return std::nullopt;
    return as_real(*value, input_detail::path_of(v, key), dimension);
}

inline std::optional<rtype> find_real_optional(const Input & v, const std::string & table, const std::string & key,
                                               const Dimension & dimension, const std::string & unset) {
    const Input * value =
        input_detail::lookup(input_detail::holder(v, table, key), key, {"number", dimension, "", false, unset});
    if (!value) return std::nullopt;
    return as_real(*value, input_detail::path_of(v, table + "." + key), dimension);
}

inline std::vector<rtype> as_real_vector(const Input & v, const std::string & key, const Dimension & dimension) {
    if (!v.is_array()) throw input_detail::wrong_type(v, key, "an array of numbers", 0, 0);
    std::vector<rtype> out;
    for (const auto & item : v.as_array()) out.push_back(as_real(item, key, dimension));
    return out;
}

inline std::vector<double> find_double_vector(const Input & v, const std::string & key, const Dimension & dimension) {
    const Input * value = input_detail::lookup(input_detail::holder(v, key), key,
                                               input_detail::real_use("array", dimension, "", true));
    const std::string name = input_detail::path_of(v, key);
    if (!value) throw missing_key(v, name);
    if (!value->is_array()) throw input_detail::wrong_type(*value, name, "an array of numbers", 0, 0);
    std::vector<double> out;
    for (const auto & item : value->as_array()) out.push_back(as_double(item, name, dimension));
    return out;
}

inline std::vector<rtype> find_real_vector(const Input & v, const std::string & key, const Dimension & dimension) {
    const Input * value = input_detail::lookup(input_detail::holder(v, key), key,
                                               input_detail::real_use("array", dimension, "", true));
    const std::string name = input_detail::path_of(v, key);
    if (!value) throw missing_key(v, name);
    return as_real_vector(*value, name, dimension);
}

inline std::vector<rtype> find_real_vector(const Input & v, const std::string & table, const std::string & key,
                                           const Dimension & dimension) {
    const Input * t = input_detail::holder(v, table, key);
    const Input * value = input_detail::lookup(t, key, input_detail::real_use("array", dimension, "", true));
    const std::string name = input_detail::path_of(v, table + "." + key);
    if (!value) throw missing_key(t ? *t : v, name);
    return as_real_vector(*value, name, dimension);
}

inline std::vector<double> as_double_vector(const Input & v, const std::string & key, const Dimension & dimension) {
    if (!v.is_array()) throw input_detail::wrong_type(v, key, "an array of numbers", 0, 0);
    std::vector<double> out;
    for (const auto & item : v.as_array()) out.push_back(as_double(item, key, dimension));
    return out;
}

inline std::vector<double> find_double_vector(const Input & v, const std::string & table, const std::string & key,
                                              const Dimension & dimension) {
    const Input * t = input_detail::holder(v, table, key);
    const Input * value = input_detail::lookup(t, key, input_detail::real_use("array", dimension, "", true));
    const std::string name = input_detail::path_of(v, table + "." + key);
    if (!value) throw missing_key(t ? *t : v, name);
    return as_double_vector(*value, name, dimension);
}

#endif // INPUT_H
