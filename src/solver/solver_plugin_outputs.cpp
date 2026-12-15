/**
 * @file solver_plugin_outputs.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief [[plugin_outputs]]: the outputs of plugins (include/mallard/plugin.h), called on the host when due.
 * @version 0.1
 * @date 2026-12-13
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include "solver.h"
#include "plugins.h"

#include <string>
#include <vector>

#include <Kokkos_Core.hpp>

#include "comm.h"
#include "input.h"

void Solver::read_plugin_outputs() {
    plugin_outputs.clear();
    if (!contains_optional(input, "plugin_outputs")) return;
    const std::vector<Input> entries = find_value<std::vector<Input>>(input, "plugin_outputs");
    for (size_t i = 0; i < entries.size(); i++) {
        const Input & entry = entries[i];
        const std::string where = "plugin_outputs[" + std::to_string(i) + "]";
        PluginOutput & p = plugin_outputs.emplace_back();
        p.where = where;
        if (!entry.contains("type")) throw missing_key(entry, where + ".type", "Add type = \"...\": an output type of a plugin");
        p.type = find_value<std::string>(entry, "type");
        const plugins::OutputKind * kind = plugins::output_type(input, p.type);
        if (!kind) {
            Diagnostic d;
            d.key = where + ".type";
            d.line = line_of(entry, "type");
            d.valid = plugins::output_types(input);
            d.message = "\"" + p.type + "\" is no output type of the plugins this input loads";
            d.suggestion = suggest_value(p.type, d.valid);
            d.fix = "Load the plugin that defines it (plugins = [\"path/to/libplugin.so\"] at the top of the input)";
            d.docs = "docs/guide/plugins.md#outputs";
            throw InputError(d);
        }
        const bool has_interval = contains_optional(entry, "interval");
        if (has_interval == contains_optional(entry, "time_interval")) {
            throw InputError({.key = where + (has_interval ? ".time_interval" : ".interval"),
                              .line = line_of(entry, has_interval ? "time_interval" : "type"),
                              .message = has_interval ? "sets both interval and time_interval; specify exactly one"
                                                      : "specify exactly one of interval and time_interval",
                              .fix = "Use interval for every N steps, or time_interval for every T of simulated time",
                              .docs = "docs/input.md#plugin_outputs"});
        }
        if (has_interval) {
            p.clock.interval = find_value<uint64_t>(entry, "interval");
            if (p.clock.interval == 0) {
                throw InputError({.key = where + ".interval", .line = line_of(entry, "interval"),
                                  .message = "must be positive", .fix = "Give the number of steps between calls",
                                  .docs = "docs/input.md#plugin_outputs"});
            }
        } else {
            p.clock.time_interval = find_real(entry, "time_interval", dim::time);
            if (!(p.clock.time_interval > 0.0_r)) {
                throw InputError({.key = where + ".time_interval", .line = line_of(entry, "time_interval"),
                                  .message = "must be positive", .fix = "Give the simulated time between calls",
                                  .docs = "docs/input.md#plugin_outputs"});
            }
        }
        p.output = plugins::make(*kind, entry, where, species_names);
    }
}

void Solver::write_plugin_outputs(const bool last) {
    if (plugin_outputs.empty()) return;
    mallard::plugin::OutputContext c;
    c.step = step;
    c.t = static_cast<double>(t);
    c.last = last;
    c.n_cells = mesh->n_owned();
    c.n_species = species.extent(1) > 0 ? static_cast<uint32_t>(species.extent(1)) : 0u;
    c.U = {conservatives.data(), conservatives.stride(0), conservatives.stride(1)};
    if (c.n_species > 0) c.rhoY = {species.data(), species.stride(0), species.stride(1)};
    c.x = {mesh->cell_coords.data(), mesh->cell_coords.stride(0), mesh->cell_coords.stride(1)};
    c.volume = mesh->cell_volume.data();
    if (!is_mixture()) {
        c.R = static_cast<double>(physics.R);
        c.gamma = static_cast<double>(physics.gamma);
    }
    c.rank = comm::rank();
    c.n_ranks = comm::size();
#ifdef Mallard_HAS_MPI
    c.comm = static_cast<int>(MPI_Comm_c2f(comm::communicator()));
#endif
    bool fenced = false;
    for (PluginOutput & p : plugin_outputs) {
        if (!last && !p.clock.due(step, t)) continue;
        if (!fenced) Kokkos::fence("plugin_outputs");
        fenced = true;
        try {
            p.output->write(c);
        } catch (const std::exception & e) {
            throw std::runtime_error(p.where + " (" + p.type + "): " + e.what());
        }
        if (!last) p.clock.written(t);
    }
}
