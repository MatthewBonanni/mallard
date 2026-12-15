/**
 * @file plugins.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Plugins: loading, the ABI check, the registry and the keys of plugin entries.
 * @version 0.1
 * @date 2026-12-13
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include "plugins.h"

#include <dlfcn.h>

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <map>
#include <optional>
#include <set>
#include <utility>

#include "comm.h"
#include "log.h"
#include "provenance.h"
#include "units.h"

namespace plugins {

namespace {

const std::string DOCS = "docs/guide/plugins.md";

struct Library {
    Plugin plugin;
    void * handle = nullptr;
};

/** @brief What the process has loaded: libraries stay loaded until it ends, since kernels and graphs hold their code. */
struct Loaded {
    std::map<std::string, Library> libraries;  // by resolved path
    std::map<std::string, SourceType> sources;  // by type
    std::map<std::string, BoundaryKind> boundaries;
    std::map<std::string, SubgridKind> subgrid_models;
    std::map<std::string, OutputKind> outputs;
};

Loaded & loaded() {
    static Loaded l;
    return l;
}

class Registry final : public mallard::plugin::Registry {
    public:
        explicit Registry(std::string plugin_path) : plugin(std::move(plugin_path)) {}

        void add_source(std::string_view type, std::string_view description, mallard::plugin::SourceFactory make) override {
            sources.push_back({std::string(type), std::string(description), plugin, make});
        }

        void add_boundary(std::string_view type, std::string_view description,
                          mallard::plugin::BoundaryFactory make) override {
            boundaries.push_back({std::string(type), std::string(description), plugin, make});
        }

        std::string plugin;
        std::vector<SourceType> sources;
        void add_subgrid_model(std::string_view type, std::string_view description,
                               mallard::plugin::SubgridFactory make) override {
            subgrid_models.push_back({std::string(type), std::string(description), plugin, make});
        }

        void add_output(std::string_view type, std::string_view description,
                        mallard::plugin::OutputFactory make) override {
            outputs.push_back({std::string(type), std::string(description), plugin, make});
        }

        std::vector<BoundaryKind> boundaries;
        std::vector<SubgridKind> subgrid_models;
        std::vector<OutputKind> outputs;
};

std::string describe(const MallardPluginAbi & a) {
    return "plugin API " + std::to_string(a.plugin_api) + ", " + std::to_string(a.dim) + "D, " +
           (a.real_bytes == 8 ? "double" : "single") + " precision, Kokkos " + std::to_string(a.kokkos_version) + " (" +
           a.execution_space + ", host " + a.host_space + "), " + a.stdlib;
}

/** @brief Why a plugin of this ABI record cannot run in this Mallard, or empty. */
std::string incompatibility(const MallardPluginAbi & a) {
    const MallardPluginAbi self = mallard::plugin::abi_of("", "");
    if (a.plugin_api != self.plugin_api || a.struct_size < sizeof(MallardPluginAbi)) {
        return "is built for plugin API " + std::to_string(a.plugin_api) + ", but this Mallard's is " +
               std::to_string(self.plugin_api);
    }
    const bool same = a.dim == self.dim && a.real_bytes == self.real_bytes && a.kokkos_version == self.kokkos_version &&
                      std::strcmp(a.execution_space, self.execution_space) == 0 &&
                      std::strcmp(a.host_space, self.host_space) == 0 && std::strcmp(a.stdlib, self.stdlib) == 0;
    return same ? "" : "is built for " + describe(a) + ", but this Mallard is " + describe(self);
}

template <class F>
F symbol(void * handle, const char * name) {
    void * s = dlsym(handle, name);
    F f = nullptr;
    static_assert(sizeof(f) == sizeof(s));
    std::memcpy(&f, &s, sizeof(f));
    return f;
}

/** @brief Throws error(...) if a plugin registers a type twice, without a name, or one another plugin has. */
template <class T, class Error>
void check_types(const std::vector<T> & added, const std::map<std::string, T> & have, const std::string & kind,
                 const std::string & path, const Error & error) {
    std::set<std::string> types;
    for (const T & t : added) {
        if (t.type.empty() || !types.insert(t.type).second) {
            throw error(path + " registers the " + kind + " type '" + t.type + "' twice, or with no name", "");
        }
        if (const auto it = have.find(t.type); it != have.end()) {
            throw error(path + " registers the " + kind + " type '" + t.type + "', which " + it->second.plugin +
                            " registers already",
                        "Load one of the two, or rename the type in one plugin");
        }
    }
}

void load_one(const Input & input, const std::string & where, const std::string & path) {
    const auto error = [&](const std::string & message, const std::string & fix) {
        return InputError(Diagnostic{.key = where, .line = line_of(input, "plugins"), .message = message, .fix = fix,
                                     .docs = DOCS});
    };
    std::error_code ec;
    const std::filesystem::path file(path);
    if (!std::filesystem::is_regular_file(file, ec)) {
        throw error("names " + path + ", which is not a file",
                    "Give the path of the plugin's library, relative to the working directory");
    }
    const std::string resolved = std::filesystem::canonical(file, ec).string();
    provenance::read_file("plugin", path);
    Loaded & l = loaded();
    if (l.libraries.count(resolved)) return;

    void * handle = dlopen(resolved.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
        const char * why = dlerror();
        throw error(path + " could not be loaded: " + (why ? why : "unknown error"),
                    "A plugin built against another Mallard or Kokkos misses symbols: rebuild it against this "
                    "install (find_package(Mallard), Mallard::plugin" + std::to_string(N_DIM) + "d)");
    }
    using AbiFunction = const MallardPluginAbi * (*)();
    using RegisterFunction = void (*)(mallard::plugin::Registry &);
    const AbiFunction abi = symbol<AbiFunction>(handle, "mallard_plugin_abi");
    const RegisterFunction add = symbol<RegisterFunction>(handle, "mallard_plugin_register");
    if (!abi || !add) {
        dlclose(handle);
        throw error(path + " is not a Mallard plugin: it defines no mallard_plugin_abi and mallard_plugin_register",
                    "Define the plugin's entry with MALLARD_PLUGIN (mallard/plugin.h)");
    }
    const std::string why = incompatibility(*abi());
    if (!why.empty()) {
        dlclose(handle);
        throw error(path + " " + why,
                    "Rebuild the plugin against this install: find_package(Mallard) with CMAKE_PREFIX_PATH at its "
                    "prefix, and link Mallard::plugin" + std::to_string(N_DIM) + "d");
    }
    Registry registry(resolved);
    try {
        add(registry);
    } catch (const std::exception & e) {
        throw error(path + "'s registration failed: " + e.what(), "");
    }
    check_types(registry.sources, l.sources, "source", path, error);
    check_types(registry.boundaries, l.boundaries, "boundary", path, error);
    check_types(registry.subgrid_models, l.subgrid_models, "SGS model", path, error);
    check_types(registry.outputs, l.outputs, "output", path, error);
    for (SourceType & t : registry.sources) l.sources.emplace(t.type, std::move(t));
    for (BoundaryKind & t : registry.boundaries) l.boundaries.emplace(t.type, std::move(t));
    for (SubgridKind & t : registry.subgrid_models) l.subgrid_models.emplace(t.type, std::move(t));
    for (OutputKind & t : registry.outputs) l.outputs.emplace(t.type, std::move(t));
    const MallardPluginAbi & a = *abi();
    l.libraries.emplace(resolved, Library{{path, resolved, a.name ? a.name : "", a.version ? a.version : ""}, handle});
}

std::set<std::string> resolved_paths(const Input & input) {
    std::set<std::string> out;
    for (const Plugin & p : of(input)) out.insert(p.resolved);
    return out;
}

} // namespace

void load(const Input & input) {
    const std::vector<std::string> paths = find_value_or<std::vector<std::string>>(input, "plugins", {});
    if (paths.empty()) return;
    std::optional<InputError> failed;
    try {
        for (size_t i = 0; i < paths.size(); i++) load_one(input, "plugins[" + std::to_string(i) + "]", paths[i]);
    } catch (const InputError & e) {
        failed = e;
    }
    const std::string first = comm::first_error(failed ? failed->what() : "");
    if (failed) throw *failed;
    if (!first.empty()) throw InputError(first);
    for (const Plugin & p : of(input)) {
        logging::item("Plugin", p.name + " " + p.version + " (" + p.path + ")");
    }
}

std::vector<Plugin> of(const Input & input) {
    std::vector<Plugin> out;
    const Loaded & l = loaded();
    for (const std::string & path : find_value_or<std::vector<std::string>>(input, "plugins", {})) {
        std::error_code ec;
        const auto it = l.libraries.find(std::filesystem::canonical(path, ec).string());
        if (it == l.libraries.end()) continue;
        Plugin p = it->second.plugin;
        p.path = path;
        out.push_back(std::move(p));
    }
    return out;
}

namespace {

template <class T>
const T * find_type(const Input & input, const std::map<std::string, T> & types, const std::string & type) {
    const auto it = types.find(type);
    if (it == types.end() || !resolved_paths(input).count(it->second.plugin)) return nullptr;
    return &it->second;
}

template <class T>
std::vector<std::string> names_of(const Input & input, const std::map<std::string, T> & types) {
    const std::set<std::string> mine = resolved_paths(input);
    std::vector<std::string> out;
    for (const auto & [type, t] : types) {
        if (mine.count(t.plugin)) out.push_back(type);
    }
    return out;
}

} // namespace

const SourceType * source_type(const Input & input, const std::string & type) {
    return find_type(input, loaded().sources, type);
}

std::vector<std::string> source_types(const Input & input) { return names_of(input, loaded().sources); }

const BoundaryKind * boundary_type(const Input & input, const std::string & type) {
    return find_type(input, loaded().boundaries, type);
}

std::vector<std::string> boundary_types(const Input & input) { return names_of(input, loaded().boundaries); }

const SubgridKind * subgrid_model(const Input & input, const std::string & type) {
    return find_type(input, loaded().subgrid_models, type);
}

std::vector<std::string> subgrid_models(const Input & input) { return names_of(input, loaded().subgrid_models); }

const OutputKind * output_type(const Input & input, const std::string & type) {
    return find_type(input, loaded().outputs, type);
}

std::vector<std::string> output_types(const Input & input) { return names_of(input, loaded().outputs); }

Dimension Keys::dimension_of(std::string_view key, std::string_view unit) const {
    if (unit.empty() || unit == "1") return dim::none;
    Quantity q;
    try {
        q = parse_quantity("1 " + std::string(unit));
    } catch (const UnitError & e) {
        throw InputError(Diagnostic{.key = input_detail::path_of(table, std::string(key)), .line = line_of(table, std::string(key)),
                                    .message = "is read by its plugin in '" + std::string(unit) +
                                               "', which is not a unit: " + e.what(),
                                    .fix = "Fix the unit in the plugin's call of Keys::real", .docs = DOCS});
    }
    if (q.value != 1.0 || q.absolute) {
        throw InputError(Diagnostic{.key = input_detail::path_of(table, std::string(key)), .line = line_of(table, std::string(key)),
                                    .message = "is read by its plugin in '" + std::string(unit) +
                                               "', which is not an SI unit",
                                    .fix = "Read the key in the SI unit of its dimension (W, not kW)", .docs = DOCS});
    }
    return q.dimension;
}

double Keys::real(std::string_view key, std::string_view unit) {
    const Dimension d = dimension_of(key, unit);
    return find_double(table, std::string(key), d);
}

double Keys::real_or(std::string_view key, std::string_view unit, double fallback) {
    const Dimension d = dimension_of(key, unit);
    return find_double_or(table, std::string(key), d, fallback);
}

std::vector<double> Keys::reals(std::string_view key, std::string_view unit) {
    const Dimension d = dimension_of(key, unit);
    return find_double_vector(table, std::string(key), d);
}

int64_t Keys::integer(std::string_view key) { return find_value<int64_t>(table, std::string(key)); }

int64_t Keys::integer_or(std::string_view key, int64_t fallback) {
    return find_value_or<int64_t>(table, std::string(key), fallback);
}

std::string Keys::string(std::string_view key) { return find_value<std::string>(table, std::string(key)); }

std::string Keys::string_or(std::string_view key, std::string_view fallback) {
    return find_value_or<std::string>(table, std::string(key), std::string(fallback));
}

bool Keys::boolean_or(std::string_view key, bool fallback) {
    return find_value_or<bool>(table, std::string(key), fallback);
}

bool Keys::has(std::string_view key) { return contains_optional(table, std::string(key)); }

void Keys::fail(std::string_view key, std::string_view message, std::string_view fix) {
    throw InputError(Diagnostic{.key = input_detail::path_of(table, std::string(key)), .line = line_of(table, std::string(key)),
                                .message = std::string(message), .fix = std::string(fix)});
}

} // namespace plugins
