/**
 * @file triggers.h
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief [[triggers]]: conditions on the run (an expression of t, the step,
 *        the wall time and the monitored values) that stop it, write a
 *        restart or a snapshot, start or stop the statistics, log a message
 *        or change a setting.
 * @version 0.1
 * @date 2026-11-04
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#ifndef TRIGGERS_H
#define TRIGGERS_H

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "data_writer.h"
#include "input.h"
#include "kexpr.h"

/** @brief The time until which a condition true since `since` must hold for `hold` (within round-off), the same
 *         on the host and the device: each product rounded on its own. */
KOKKOS_INLINE_FUNCTION double trigger_hold_end(const double since, const double hold) {
    volatile double h = hold * (1.0 - 1e-9);
    return since + h;
}

/**
 * @brief The [[triggers]] of a run. Each step the solver evaluates every
 *        condition on the host from values already reduced (where only rank 0
 *        holds them, it evaluates them and broadcasts the outcome), and
 *        advance() moves each trigger's state the same way on every rank.
 *        A trigger fires when its condition has held for `for` seconds of
 *        simulated time; it fires once, or with repeat again each time the
 *        condition turns true after being false. Restart files carry the state.
 */
class Triggers {
    public:
        enum class Action { STOP, CHECKPOINT, WRITE, START_STATISTICS, STOP_STATISTICS, LOG, SET };

        struct Act {
            Action action = Action::STOP;
            std::string writer;   // WRITE: the [[write_data]] prefix
            std::string message;  // LOG: the text, with {<variable>} replaced by its value
            std::string resolved;  // LOG: the text with each {<region reduction>} as the name of its variable
            std::vector<std::pair<std::string, std::string>> settings;  // SET: (key, value), as mallard ctl set
        };

        struct Trigger {
            std::string name;
            std::string when;
            std::vector<Act> actions;
            bool repeat = false;
            double hold = 0.0;
            kexpr::Program condition;
            std::vector<uint16_t> used;  // variables the condition reads
            bool armed = true;
            bool holding = false;  // the condition has been true since `since`
            double since = 0.0;
            uint64_t firings = 0;
            double t_first = 0.0;  // of the first firing
            uint64_t step_last = 0;  // of the last firing
            double t_last = 0.0;
            std::vector<double> times;  // the numbers its condition compares t with
        };

        /** @brief A [[triggers]] entry as read, before its condition and actions are checked against the run. */
        struct Entry {
            Input input;
            std::string where;  // triggers[i]
            std::string name;
            std::string when;
            std::vector<std::string> actions;
            double hold = 0.0;
            bool repeat = false;
        };

        /** @brief Reads [[triggers]] without the run's monitored values, writers or statistics. */
        static std::vector<Entry> read(const Input & input);

        /**
         * @brief Names of the variables before the monitored values, in this order: t, step, dt, wall, then the
         *        progress rows' health.residuals of rho, momentum and energy (residuals_RHO, ...).
         */
        static const std::vector<std::string> & built_in();
        /** @brief The index of residuals_RHO in built_in(), followed by residuals_MOMENTUM and residuals_ENERGY. */
        static constexpr uint16_t RESIDUALS = 4;

        /**
         * @brief The reductions over one region that conditions (and the {...} of log messages) read, as
         *        `max(T, "domain")`: an internal probe of the region, named region_probe(k) for the k-th, reduces
         *        its fields every step.
         */
        struct RegionReduction {
            std::string region;
            std::vector<std::string> fields;
            std::vector<std::string> reductions;
            size_t trigger = 0;  // the first trigger that reads it, for errors
            std::string key;     // of that trigger: when or do
            std::string call;    // as it first reads it
        };
        /** @brief The region reductions of [[triggers]], one per region in the order they appear. Throws InputError. */
        static std::vector<RegionReduction> region_reductions(const Input & input);
        /** @brief The name of the internal probe of the k-th region reduction. */
        static std::string region_probe(size_t k) { return "__trigger_region_" + std::to_string(k); }

        /**
         * @brief Read [[triggers]]. monitored names the values the solver passes after
         *        the built-in ones; writers the [[write_data]] prefixes; statistics
         *        whether the run has [statistics]. Throws InputError.
         */
        void init(const Input & input, const std::vector<std::string> & monitored,
                  const std::vector<std::string> & writers, bool statistics);

        /**
         * @brief [run] n_steps, t_stop and t_wall_stop: built-in triggers, each a comparison of the step, t or the
         *        wall time with its limit and the action stop. They keep the limits' own semantics (t_stop within
         *        round-off, t_wall_stop acted on by every rank after the next step), are evaluated on the host by
         *        reached() alone, and are no [[triggers]] entry: not in empty() or size(), the device's
         *        conditions, restart files or mallard ctl status.
         */
        struct Limits {
            std::optional<uint64_t> n_steps;
            std::optional<rtype> t_stop;
            std::optional<rtype> t_wall_stop;
        };
        /** @brief The built-in trigger that stops the run, as Solver::stop_reason reports it. */
        struct Stop {
            std::string outcome;  // finished or wall_time_limit
            std::string cause;    // n_steps or t_stop; empty for t_wall_stop
            std::string reason;
        };

        /** @brief Read [run] n_steps, t_stop and t_wall_stop. Throws InputError. */
        void read_limits(const Input & input);
        const Limits & limits() const { return limit; }
        /** @brief The built-in trigger that holds at the step and t (wall_reached: t_wall_stop's request acted on). */
        std::optional<Stop> reached(uint64_t step, rtype t, bool wall_reached) const;
        /** @brief The time from which t_stop holds, within round-off: an output time that rounds just below it. */
        rtype t_stop_reached() const { return *limit.t_stop - precision_tol(1e-9, 1e-5) * *limit.t_stop; }
        /** @brief Whether t_wall_stop is due after this many seconds, to be requested of every rank. */
        bool wall_due(double seconds) const { return limit.t_wall_stop && seconds >= double(*limit.t_wall_stop); }
        /** @brief mallard ctl set of n_steps, t_stop or t_wall_stop (one must remain); apply false only checks it. */
        std::pair<bool, std::string> set_limit(const std::string & key, const std::string & value, bool apply);
        /** @brief Whether key is one set_limit takes. */
        static bool is_limit(const std::string & key) { return key == "n_steps" || key == "t_stop" || key == "t_wall_stop"; }
        /** @brief What stops the run: the limits, then each [[triggers]] entry that stops it. */
        std::string stop_conditions() const;

        bool empty() const { return triggers.empty(); }
        size_t size() const { return triggers.size(); }
        const Trigger & operator[](size_t i) const { return triggers[i]; }
        const std::vector<std::string> & variables() const { return names; }
        /** @brief Variable v as conditions write it: `max(T, "domain")` for a region reduction. */
        const std::string & shown(size_t v) const { return shown_names[v]; }

        /**
         * @brief Each condition at values (by variables(), NaN where not yet known),
         *        as '1' or '0'; a condition reading an unknown value is false.
         */
        std::string evaluate(const std::vector<double> & values) const;

        /** @brief Advance every trigger with its condition (from evaluate) at the step and time t; those that fire. */
        std::vector<size_t> advance(const std::string & conditions, uint64_t step, double t);

        /** @brief The numbers the conditions of triggers that may still fire compare t with, where steps land. */
        std::vector<double> landing_times() const;

        /** @brief A log action's message with each {<variable>} replaced by its value in values (by variables()). */
        std::string message(const Act & act, const std::vector<double> & values) const;

        /**
         * @brief Whether trigger i's condition is false at every time in (t0, t_end] (t_end may be infinite):
         *        it reads no other variable than t, and t only in comparisons with numbers.
         */
        bool never_true(size_t i, double t0, double t_end) const;

        /** @brief A trigger's state between firings, as a step graph advances it (firings stay the host's). */
        struct DeviceState {
            uint32_t armed;
            uint32_t holding;
            uint32_t repeat;
            uint32_t n_used;
            double since;
            double hold;
            uint16_t used[32];  // the variables its condition reads (n_used of them)
        };
        /** @brief Whether some condition reads variable v. */
        bool reads(uint16_t v) const;
        /** @brief Whether every condition reads at most 32 variables (the step graph's limit). */
        bool fit_device() const;
        std::vector<const kexpr::Program *> conditions() const;
        std::vector<DeviceState> device_states() const;
        /** @brief The armed, holding and since of each trigger, from a step graph's states. */
        void set_states(const std::vector<DeviceState> & states);

        /** @brief Whether a trigger starts the statistics (which wait for it). */
        bool starts_statistics() const;
        /** @brief Time a trigger started the statistics, if one has. */
        std::optional<double> statistics_started() const;
        /** @brief Whether the last trigger to start or stop the statistics stopped them. */
        bool statistics_stopped() const;

        /** @brief TRIGGER_<name>_{FIRINGS,ARMED,HOLDING,SINCE,T_FIRST,STEP_LAST,T_LAST} of each trigger. */
        RestartAttributes attributes() const;
        /** @brief Continue the state of a restart file's attributes (fresh where it has none). */
        void restore(const RestartAttributes & attributes);

        /** @brief "when -> do" of a trigger, for the log. */
        static std::string describe(const Trigger & trigger);
        std::vector<std::pair<std::string, std::string>> summary() const;
        /** @brief Each trigger's state, as mallard ctl status shows it: armed, holding since, fired at. */
        std::vector<std::pair<std::string, std::string>> states() const;

    private:
        Limits limit;
        std::vector<Trigger> triggers;
        std::vector<std::string> names;
        std::vector<std::string> shown_names;
        std::vector<std::string> visible;  // the names but region reductions', for messages
};

/** @brief A monitored value's name in conditions: characters other than letters, digits and _ become _. */
std::string trigger_variable(const std::string & name);

#endif // TRIGGERS_H
