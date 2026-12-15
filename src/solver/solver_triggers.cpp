/**
 * @file solver_triggers.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief [[triggers]] in the time loop: the values they read and their actions.
 * @version 0.1
 * @date 2026-11-04
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include "solver.h"
#include "gated.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "comm.h"
#include "json.h"
#include "log.h"
#include "snapshot_block.h"

std::vector<Convergence::Monitored> Solver::monitored() const {
    std::vector<Convergence::Monitored> all;
    if (integral_monitor.interval > 0) {
        for (const auto & [column, dimension] : integral_columns()) all.emplace_back("integrals_" + column, dimension);
    }
    for (const auto & monitor : force_monitors) {
        for (const auto & [column, dimension] : force_columns(monitor.modeled)) {
            all.emplace_back("forces_" + monitor.zone + "_" + column, dimension);
        }
    }
    const auto names = probes.value_names();
    const auto dimensions = probes.value_dimensions();
    for (size_t i = 0; i < names.size(); i++) all.emplace_back(names[i], dimensions[i]);
    for (auto & [name, dimension] : all) name = trigger_variable(name);
    return all;
}

std::vector<double> Solver::monitored_values() const {
    std::vector<double> values;
    auto add = [&](const MonitorValues & last, size_t n) {
        if (last.values.size() != n) {
            values.insert(values.end(), n, std::numeric_limits<double>::quiet_NaN());
            return;
        }
        for (const auto & value : last.values) values.push_back(value.second);
    };
    if (integral_monitor.interval > 0) add(integral_monitor.last, integral_columns().size());
    for (const auto & monitor : force_monitors) add(monitor.last, 2 * N_DIM + (monitor.modeled ? 1 : 0));
    for (const double value : probes.values()) values.push_back(value);
    return values;
}

std::vector<uint64_t> Solver::monitored_steps() const {
    std::vector<uint64_t> steps;
    auto add = [&](const MonitorValues & last, size_t n) {
        steps.insert(steps.end(), n, last.name.empty() ? Probes::NO_VALUE : last.step);
    };
    if (integral_monitor.interval > 0) add(integral_monitor.last, integral_columns().size());
    for (const auto & monitor : force_monitors) add(monitor.last, 2 * N_DIM + (monitor.modeled ? 1 : 0));
    for (const uint64_t s : probes.value_steps()) steps.push_back(s);
    return steps;
}

void Solver::add_trigger_probes(region::Regions & regions) {
    const std::vector<Triggers::RegionReduction> regional = Triggers::region_reductions(input);
    for (size_t k = 0; k < regional.size(); k++) {
        const Triggers::RegionReduction & r = regional[k];
        Input::array_type fields, reductions;
        for (const auto & f : r.fields) fields.push_back(f);
        for (const auto & f : r.reductions) reductions.push_back(f);
        const Input entry(Input::table_type{{"name", Triggers::region_probe(k)},
                                            {"region", r.region},
                                            {"fields", fields},
                                            {"reductions", reductions},
                                            {"interval", 1}});
        try {
            probes.add_internal(input, *mesh, regions, species_names, is_viscous(), entry, data);
        } catch (const InputError & e) {
            const std::vector<Input> entries = find_value<std::vector<Input>>(input, "triggers");
            std::string what = e.diagnostic.key.empty() ? e.what() : e.diagnostic.message;
            const std::string own = "probes[name = \"" + Triggers::region_probe(k) + "\"]";
            for (size_t at = what.find(own); at != std::string::npos; at = what.find(own)) what.replace(at, own.size(), "probe");
            throw InputError({.key = "triggers[" + std::to_string(r.trigger) + "]." + r.key,
                              .line = line_of(entries[r.trigger], r.key),
                              .message = "\"" + r.call + "\": " + what,
                              .valid = e.diagnostic.valid,
                              .fix = e.diagnostic.fix,
                              .docs = "docs/guide/running.md#triggers"});
        }
    }
}

void Solver::init_triggers() {
    const std::vector<Convergence::Monitored> all = monitored();
    convergence.init(input, all, find_value_or<std::string>(input, "initialize", "type", "") == "restart");
    std::vector<std::string> monitored_names, writers;
    for (const auto & [name, dimension] : all) monitored_names.push_back(name);
    if (convergence.enabled()) {
        for (const auto & [name, dimension] : convergence.columns()) monitored_names.push_back("convergence_" + name);
    }
    for (const auto & writer : data_writers) writers.push_back(writer->get_prefix());
    triggers.init(input, monitored_names, writers, statistics.enabled());
    const bool health = find_value_or<bool>(input, "output", "health", true);
    if (!(health && keep_last_good)) {
        const std::vector<Input> entries = triggers.empty() ? std::vector<Input>{}
                                                            : find_value<std::vector<Input>>(input, "triggers");
        for (size_t i = 0; i < triggers.size(); i++) {
            const auto & used = triggers[i].used;
            const auto residual = [](uint16_t v) { return v >= Triggers::RESIDUALS && v < Triggers::RESIDUALS + 3; };
            if (std::none_of(used.begin(), used.end(), residual)) continue;
            throw InputError({.key = "triggers[" + std::to_string(i) + "].when",
                              .line = line_of(entries[i], "when"),
                              .message = "reads the residuals of the progress rows, which a run with " +
                                         std::string(health ? "[run] keep_last_good = false" : "[output] health = false") +
                                         " does not compute",
                              .fix = health ? "Remove keep_last_good = false" : "Remove health = false",
                              .docs = "docs/guide/running.md#triggers"});
        }
    }
    for (size_t i = 0; i < triggers.size(); i++) {
        for (const auto & act : triggers[i].actions) {
            for (const auto & [key, value] : act.settings) {
                const auto [accepted, what] = apply_setting(key, value, false);
                if (accepted) continue;
                const std::vector<Input> entries = find_value<std::vector<Input>>(input, "triggers");
                throw InputError({.key = "triggers[" + std::to_string(i) + "].do",
                                  .line = line_of(entries[i], "do"),
                                  .message = "\"set " + key + "=" + value + "\": " + what,
                                  .fix = "Set what mallard ctl set can, with a value it takes",
                                  .docs = "docs/guide/running.md#triggers"});
            }
        }
    }
    if (!triggers.starts_statistics()) return;
    const Input & table = input.at("statistics");
    for (const std::string section : {"", "spectra", "phase"}) {
        const Input * part = &table;
        if (!section.empty()) {
            if (!table.contains(section)) continue;
            part = &table.at(section);
        }
        if (!part->contains("t_start")) continue;
        const std::string key = "statistics." + section + (section.empty() ? "" : ".") + "t_start";
        throw InputError({.key = key,
                          .line = line_of(*part, "t_start"),
                          .message = "set, but a trigger starts the statistics",
                          .fix = "Remove " + key + ", or the trigger's \"start statistics\"",
                          .docs = "docs/guide/running.md#triggers"});
    }
    statistics.set_start(std::numeric_limits<rtype>::infinity());
}

std::vector<double> Solver::trigger_values() const {
    std::vector<double> values = {static_cast<double>(t), static_cast<double>(step), static_cast<double>(dt),
                                  timer.seconds()};
    // Triggers::built_in's residuals, NaN at a row without them
    for (const char * name : {"rho", "momentum", "energy"}) {
        const auto & residuals = run_health.last.residuals;
        const auto r = std::find_if(residuals.begin(), residuals.end(), [&](const auto & e) { return e.first == name; });
        values.push_back(r == residuals.end() ? std::numeric_limits<double>::quiet_NaN() : r->second);
    }
    for (const double value : monitored_values()) values.push_back(value);
    if (convergence.enabled()) {
        const MonitorValues & last = convergence.last();
        if (last.name.empty()) {
            values.insert(values.end(), convergence.columns().size(), std::numeric_limits<double>::quiet_NaN());
        } else {
            for (const auto & value : last.values) values.push_back(value.second);
        }
    }
    return values;
}

rtype Solver::next_landing_time() const {
    rtype next = std::numeric_limits<rtype>::infinity();
    const double tol = precision_tol<double>(1e-9, 1e-5);
    for (const double c : triggers.landing_times()) {
        // Within round-off of a step that landed there; in rtype, at c or just after, where t >= c holds
        if (!(static_cast<double>(t) < c - tol * std::fabs(c))) continue;
        rtype at = static_cast<rtype>(c);
        if (static_cast<double>(at) < c) at = std::nextafter(at, std::numeric_limits<rtype>::infinity());
        next = std::min(next, at);
    }
    return next;
}

bool Solver::triggers_on_device() const {
    return !triggers.empty() && triggers.fit_device() && triggers.size() <= 64;
}

bool Solver::triggers_read_residuals() const {
    for (uint16_t v = Triggers::RESIDUALS; v < Triggers::RESIDUALS + 3; v++) {
        if (triggers.reads(v)) return true;
    }
    return false;
}

bool Solver::triggers_read_probe(const size_t k) const {
    if (!triggers_on_device()) return false;
    const std::vector<size_t> from = probes.value_probes();
    const size_t end = triggers.variables().size() - (convergence.enabled() ? convergence.columns().size() : 0);
    for (size_t j = 0; j < from.size(); j++) {
        if (from[j] == k && triggers.reads(static_cast<uint16_t>(end - from.size() + j))) return true;
    }
    return false;
}

bool Solver::triggers_read_probes() const {
    for (size_t k = 0; k < probes.size(); k++) {
        if (triggers_read_probe(k)) return true;
    }
    return false;
}

bool Solver::convergence_on_device() const {
    if (!convergence.enabled() || !triggers_on_device()) return false;
    const size_t n = triggers.variables().size();
    for (size_t v = n - convergence.columns().size(); v < n; v++) {
        if (triggers.reads(static_cast<uint16_t>(v))) return true;
    }
    return false;
}

bool Solver::convergence_reads_probe(const size_t k) const {
    if (!convergence_on_device()) return false;
    const std::vector<size_t> from = probes.value_probes();
    const size_t first = monitored_steps().size() - from.size();
    return std::any_of(convergence.sources().begin(), convergence.sources().end(),
                       [&](size_t source) { return source >= first && from[source - first] == k; });
}

void Solver::load_trigger_values() {
    const Kokkos::View<step_queue::Loop> loop = step_loop;
    const Kokkos::View<step_queue::Record *, Kokkos::SharedHostPinnedSpace> records = step_records;
    const uint64_t n_records = step_records.extent(0);
    const Kokkos::View<double *> vars = trigger_vars;
    const Kokkos::View<TriggerSource *> sources = trigger_sources;
    const Kokkos::View<double *> results = monitor_results;
    const rtype * const scalars = step_time_device();
    const rtype * const step_dt = step_dt_device();
    const rtype * const wall = step_wall_device();
    const uint32_t n_sources = static_cast<uint32_t>(trigger_sources.extent(0));
    gated::parallel_for("step_trigger_values", 1, KOKKOS_LAMBDA(const int) {
        const step_queue::Loop & L = loop();
        if (!(L.active && L.advanced)) return;
        const step_queue::Record & record = records((L.seq - 1) % n_records);
        // trigger_values at the step: t, step, dt, wall, and the rows the monitors wrote
        vars(0) = static_cast<double>(*scalars);
        vars(1) = static_cast<double>(L.step);
        vars(2) = static_cast<double>(*step_dt);
        vars(3) = -static_cast<double>(*wall);
        for (uint32_t k = 0; k < n_sources; k++) {
            const TriggerSource & src = sources(k);
            if (!(record.monitors >> src.monitor & 1)) continue;
            const double v = results(src.column);
            vars(src.variable) = src.rounded ? static_cast<double>(static_cast<rtype>(v)) : v;
        }
    });
}

void Solver::evaluate_triggers() {
    const Kokkos::View<step_queue::Loop> loop = step_loop;
    const Kokkos::View<step_queue::Record *, Kokkos::SharedHostPinnedSpace> records = step_records;
    const uint64_t n_records = step_records.extent(0);
    const Kokkos::View<double *> vars = trigger_vars;
    const Kokkos::View<Triggers::DeviceState *> states = trigger_states;
    const kexpr::ProgramTable<> table = trigger_conditions;
    const uint32_t n_triggers = static_cast<uint32_t>(trigger_states.extent(0));
    gated::parallel_for("step_triggers", 1, KOKKOS_LAMBDA(const int) {
        step_queue::Loop & L = loop();
        if (!(L.active && L.advanced)) return;
        step_queue::Record & record = records((L.seq - 1) % n_records);
        const double t_now = vars(0);
        // Triggers::evaluate and advance, kept only if none fires: the host then takes that step itself
        bool fires = false;
        Triggers::DeviceState next[64];
        for (uint32_t i = 0; i < n_triggers; i++) {
            Triggers::DeviceState st = states(i);
            bool unknown = false;
            for (uint32_t u = 0; u < st.n_used; u++) unknown = unknown || Kokkos::isnan(vars(st.used[u]));
            bool on = false;
            if (!unknown) {
                const double value = table(i, vars);
                on = value != 0.0 && !Kokkos::isnan(value);
            }
            if (!on) {
                st.holding = 0;
                if (st.repeat) st.armed = 1;
            } else {
                if (!st.holding) {
                    st.holding = 1;
                    st.since = t_now;
                }
                if (st.armed && !(t_now < trigger_hold_end(st.since, st.hold))) fires = true;
            }
            next[i] = st;
        }
        if (table.loops && table.runaway() != 0) fires = true;
        if (fires) {
            record.reasons |= step_queue::TRIGGER;
            L.active = 0;
            L.progress = 0;
            return;
        }
        for (uint32_t i = 0; i < n_triggers; i++) states(i) = next[i];
    });
}

double Solver::averages_start() const {
    return statistics.samples() > 0 ? statistics.average_start() : -std::numeric_limits<double>::infinity();
}

void Solver::update_convergence(const step_queue::Record * record) {
    if (!convergence.enabled()) return;
    bool written = (integral_monitor.interval > 0 && step % integral_monitor.interval == 0) || probes.wrote_values(step);
    for (const auto & monitor : force_monitors) written = written || step % monitor.interval == 0;
    if (!written) return;
    const std::vector<uint64_t> steps = monitored_steps();
    const size_t first_probe = steps.size() - probes.value_steps().size();
    std::vector<std::pair<size_t, double>> samples;
    bool from_probes = false;
    for (size_t i = 0; i < convergence.sources().size(); i++) {
        const size_t source = convergence.sources()[i];
        if (steps[source] != step) continue;
        samples.emplace_back(i, 0.0);
        from_probes = from_probes || source >= first_probe;
    }
    if (samples.empty()) return;
    // Rank 0 holds the probes' values; the integrals and forces are on every rank
    std::vector<double> fresh;
    if (!is_distributed() || comm::is_root() || !from_probes) {
        const std::vector<double> values = monitored_values();
        for (const auto & [i, value] : samples) fresh.push_back(values[convergence.sources()[i]]);
    }
    if (is_distributed() && from_probes) fresh = comm::allgatherv(comm::is_root() ? fresh : std::vector<double>{});
    for (size_t k = 0; k < samples.size(); k++) samples[k].second = fresh[k];
    // The device holds the statistics' clock, which the record read at the step
    convergence.add(step, double(t), samples, record ? record->window_start : averages_start());
}

void Solver::act_on_triggers() {
    if (triggers.empty()) return;
    triggers_evaluated_by_host = true;
    // Rank 0 holds the probes' values, and its wall time counts
    std::vector<double> values;
    std::string conditions;
    if (!is_distributed() || comm::is_root()) {
        values = trigger_values();
        conditions = triggers.evaluate(values);
    }
    if (is_distributed()) conditions = comm::broadcast(conditions);
    for (const size_t i : triggers.advance(conditions, step, static_cast<double>(t))) {
        const Triggers::Trigger & trigger = triggers[i];
        json::Object read;
        if (!values.empty()) {
            for (const uint16_t v : trigger.used) read.add(triggers.shown(v), values[v]);
        }
        logging::event(step, double(t), "trigger", trigger.name + ": " + Triggers::describe(trigger),
                       {{"name", json::quote(trigger.name)},
                        {"firing", std::to_string(trigger.firings)},
                        {"values", read.str()}});
        for (const auto & act : trigger.actions) {
            switch (act.action) {
                case Triggers::Action::STOP:
                    trigger_stop = {"stopped", "trigger", "trigger " + trigger.name + " (" + trigger.when + ")", trigger.name};
                    break;
                case Triggers::Action::CHECKPOINT: checkpoint_requested = true; break;
                case Triggers::Action::START_STATISTICS:
                    statistics.set_start(t);
                    statistics.start(t);
                    break;
                case Triggers::Action::STOP_STATISTICS: statistics.set_start(std::numeric_limits<rtype>::infinity()); break;
                case Triggers::Action::LOG:
                    // Rank 0 logs, and holds the values
                    if (!values.empty()) {
                        logging::event(step, double(t), "log", triggers.message(act, values),
                                       {{"trigger", json::quote(trigger.name)}});
                    }
                    break;
                case Triggers::Action::SET:
                    for (const auto & [key, value] : act.settings) {
                        const auto [accepted, what] = apply_setting(key, value);
                        logging::event(step, double(t), "set", accepted ? what : "refused: " + what,
                                       {{"trigger", json::quote(trigger.name)}});
                    }
                    break;
                case Triggers::Action::WRITE: {
                    const auto writer = std::find_if(data_writers.begin(), data_writers.end(),
                                                     [&](const auto & w) { return w->get_prefix() == act.writer; });
                    const snapshot_block::Reason reason(snapshot_block::reason::TRIGGER);
                    flush_chemistry();
                    update_primitives();
                    copy_device_to_host();
                    if ((*writer)->get_format() == DataFormat::RESTART) {
                        swap_unflushed();
                        (*writer)->write(step, t, true, restart_attributes(), characteristic_restart_faces(),
                                         statistics.arrays());
                        swap_unflushed();
                    } else {
                        (*writer)->write(step, t, true);
                    }
                    break;
                }
            }
        }
    }
}
