/**
 * @file plugins.h
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Plugins (include/mallard/plugin.h): loading the libraries the input names, checking that each is built for
 *        this Mallard, and the extensions they register (docs/design/plugins.md).
 * @version 0.1
 * @date 2026-12-13
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#ifndef PLUGINS_H
#define PLUGINS_H

#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <mallard/plugin.h>

#include "input.h"

namespace plugins {

/** @brief A plugin of the process. */
struct Plugin {
    std::string path;      // as the input gives it
    std::string resolved;  // canonical
    std::string name, version;
};

/**
 * @brief Loads the plugins of input's `plugins` (each library once per process), checks that each is built for this
 *        Mallard, and registers its extensions. Throws an InputError at plugins[i] otherwise. Collective: a failure
 *        on any rank fails every rank.
 */
void load(const Input & input);

/** @brief The plugins input names, as loaded by load(input). */
std::vector<Plugin> of(const Input & input);

/** @brief An extension type of a plugin: a source or boundary type. */
template <class Factory>
struct Type {
    std::string type, description;
    std::string plugin;  // resolved path of the plugin that registered it
    Factory make = nullptr;
};
using SourceType = Type<mallard::plugin::SourceFactory>;
using BoundaryKind = Type<mallard::plugin::BoundaryFactory>;
using SubgridKind = Type<mallard::plugin::SubgridFactory>;
using OutputKind = Type<mallard::plugin::OutputFactory>;

/** @brief The source type of this name of one of input's plugins, or nullptr. */
const SourceType * source_type(const Input & input, const std::string & type);

/** @brief The source types of input's plugins, sorted. */
std::vector<std::string> source_types(const Input & input);

/** @brief The boundary type of this name of one of input's plugins, or nullptr. */
const BoundaryKind * boundary_type(const Input & input, const std::string & type);

/** @brief The boundary types of input's plugins, sorted. */
std::vector<std::string> boundary_types(const Input & input);

/** @brief The SGS model of this name of one of input's plugins, or nullptr. */
const SubgridKind * subgrid_model(const Input & input, const std::string & type);

/** @brief The SGS models of input's plugins, sorted. */
std::vector<std::string> subgrid_models(const Input & input);

/** @brief The output type of this name of one of input's plugins, or nullptr. */
const OutputKind * output_type(const Input & input, const std::string & type);

/** @brief The output types of input's plugins, sorted. */
std::vector<std::string> output_types(const Input & input);

/**
 * @brief The plugin's view of one entry of the input: reads through input.h's accessors, so lookups are recorded
 *        as Mallard's own.
 */
class Keys final : public mallard::plugin::Keys {
    public:
        /**
         * @param entry The entry's table.
         * @param species The run's species (empty for a single gas).
         */
        Keys(const Input & entry, std::vector<std::string> species) : table(entry), species_names(std::move(species)) {}

        double real(std::string_view key, std::string_view unit) override;
        double real_or(std::string_view key, std::string_view unit, double fallback) override;
        std::vector<double> reals(std::string_view key, std::string_view unit) override;
        int64_t integer(std::string_view key) override;
        int64_t integer_or(std::string_view key, int64_t fallback) override;
        std::string string(std::string_view key) override;
        std::string string_or(std::string_view key, std::string_view fallback) override;
        bool boolean_or(std::string_view key, bool fallback) override;
        bool has(std::string_view key) override;
        std::vector<std::string> species() override { return species_names; }
        [[noreturn]] void fail(std::string_view key, std::string_view message, std::string_view fix) override;

    private:
        Dimension dimension_of(std::string_view key, std::string_view unit) const;
        const Input & table;
        std::vector<std::string> species_names;
};

/** @brief The extension of type t from entry's keys; an exception other than an InputError becomes one at where. */
template <class Factory>
auto make(const Type<Factory> & t, const Input & entry, const std::string & where, std::vector<std::string> species) {
    Keys keys(entry, std::move(species));
    try {
        return t.make(keys, t.type);
    } catch (const InputError &) {
        throw;
    } catch (const std::exception & e) {
        throw InputError(where + ": the plugin's " + t.type + " failed: " + e.what());
    }
}

} // namespace plugins

#endif // PLUGINS_H
