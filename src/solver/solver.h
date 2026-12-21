/**
 * @file solver.h
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Solver class declaration.
 * @version 0.2
 * @date 2023-12-20
 *
 * @copyright Copyright (c) 2023 Matthew Bonanni
 *
 */

#ifndef SOLVER_H
#define SOLVER_H

#include <array>
#include <deque>
#include <exception>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "input.h"

#include "mesh.h"
#include "boundary.h"
#include "boundary_fields.h"
#include "face_reconstruction.h"
#include "riemann_solver.h"
#include "time_integrator.h"
#include "step_control.h"
#include "physics.h"
#include "les.h"
#include "pasr.h"
#include "tfles.h"
#include "mixture.h"
#include "cell_chemistry.h"
#include "radiation.h"
#include "scalar_reconstruction.h"
#include "data_writer.h"
#include "high_order_output.h"
#include "derived_fields.h"
#include "probes.h"
#include "statistics.h"
#include "statistical_convergence.h"
#include "triggers.h"
#include "health_state.h"
#include "step_queue.h"
#include "divergence_report.h"
#include "synthetic_inflow.h"
#include "precursor_inflow.h"
#include "source_terms.h"
#include "wall_exchange.h"
#include "expression.h"
#include "comm.h"
#include "run_control.h"
#include "exact_sums.h"
#include "distributed_mesh.h"
#include "distribution.h"
#include "face_exchange.h"
#include "partition.h"
#include "pinned_mirrors.h"
#include "halo_exchange.h"
#include "log.h"
#include "check.h"
#include "run_report.h"
#include "memory_tracker.h"
#include "scratch_arena.h"
#include "numerics_preset.h"
#include "run_status.h"
#include "input_upgrade.h"
#include "region_input.h"
#include "stencils.h"
#include "particles.h"

class SetupCache;
class SetupStages;

struct ForceMonitor {
    std::string zone;
    std::size_t line = 0;  // of zone in the input
    std::string file;
    Kokkos::View<uint32_t *> faces;
    uint64_t interval = 1;
    std::shared_ptr<std::ofstream> out;
    MonitorValues last;
    bool modeled = false;  // the zone has modeled walls: a column Q, their heat flux into the fluid
};

constexpr int N_FLOW_STATISTICS = 9;

struct IntegralMonitor {
    uint64_t interval = 0;
    std::string file;
    std::shared_ptr<std::ofstream> out;
    bool budget = false;  // also the kinetic-energy budget (Solver::kinetic_energy_budget)
    bool entropy = false;  // also the entropy and its production (Solver::entropy_budget)
    MonitorValues last;
};

/**
 * @brief Rates of change of the resolved kinetic energy sum_c V rho |u|^2 / 2
 *        caused by the convective, molecular viscous and SGS fluxes.
 */
struct KineticEnergyBudget {
    rtype convective = 0.0;
    rtype viscous = 0.0;
    rtype sgs = 0.0;
    rtype pressure_work = 0.0;  // the convective rate of a scheme without numerical dissipation
};

/** @brief The integral of rho s and the rate at which the convective fluxes of interior faces produce it. */
struct EntropyBudget {
    rtype entropy = 0.0;
    rtype production = 0.0;
};

/**
 * @brief Faces with a Dirichlet condition and the expressions of x, y, z, t
 *        for their exterior state W = [rho, u, p].
 */
struct DirichletBoundary {
    std::vector<uint32_t> faces;
    std::vector<std::shared_ptr<const kexpr::Program>> W;
    std::shared_ptr<const mallard::plugin::Boundary> plugin;  // a plugin's condition sets the states in place of W
};

class BoundaryProfiles;
class CompositionExpressions;  // solver_mixture.cpp

/** @brief The mdot and profile of an inlet_mass_flow entry (without mdot, a mass_flux is BoundaryFields'). */
struct MassFlowInput {
    bool given = false;  // mdot is given
    double mdot = 0.0;   // at t = 0 if of t
    std::shared_ptr<const kexpr::Program> mdot_of_t;  // null: constant
    std::shared_ptr<const kexpr::Program> shape;      // the profile; null: uniform
};

/** @brief A [[boundaries]] entry as the input phase of the setup decides it, without the mesh. */
struct BoundaryEntry {
    std::string name;
    std::string where_name;  // boundaries[name = "..."], for messages
    BoundaryCondition bc;
    WallModelSpec wall_model;
    std::shared_ptr<const Expression> where;  // keeps the zone's faces where nonzero; null: every face
    std::vector<std::shared_ptr<const kexpr::Program>> dirichlet;  // rho, u and p of a dirichlet condition
    std::shared_ptr<const mallard::plugin::Boundary> plugin;        // a plugin's condition (a dirichlet one)
    std::string plugin_type;
    std::shared_ptr<BoundaryFields> fields;
    std::shared_ptr<const BoundaryProfiles> profiles;
    std::vector<uint16_t> coordinates;  // the local coordinates its expressions and data read
    std::vector<std::string> walls;     // the zones n measures from; empty: every wall entry
    MassFlowInput mass_flow;
    // Mixture inlets: the temperature (unless of the face) and the composition (or its expressions)
    bool T_varies = false;
    double T = 0.0;
    std::shared_ptr<CompositionExpressions> composition;
    std::vector<double> Y;
    // inlet_state with nscbc: the mean velocity and Reynolds stress, and synthetic turbulence
    std::shared_ptr<const InletProfile> inlet;
    std::optional<SyntheticInflow::Settings> turbulence;
    std::optional<PrecursorInflow::Settings> precursor;
};

/** @brief Thrown inside the time loop when the state stops being valid; run() handles it. */
struct DivergedError : std::exception {
    const char * what() const noexcept override { return "solution diverged"; }
};

/** @brief Exit status of a run stopped on request (signal, `mallard ctl stop`, STOP file) after writing a restart. */
constexpr int EXIT_STOPPED = 3;

/** @brief How a run ended, as its end record gives it. */
struct RunEnd {
    std::string outcome;  // finished, stopped, signal, wall_time_limit, diverged or error; empty while running
    std::string cause;    // finished: n_steps or t_stop; stopped: stop_file, mallard_ctl or trigger; signal: its name
    std::string reason;   // in words
    std::string trigger;  // the trigger that stopped the run
    RunEnd() = default;
    RunEnd(std::string outcome_, std::string cause_, std::string reason_, std::string trigger_ = {})
        : outcome(std::move(outcome_)), cause(std::move(cause_)), reason(std::move(reason_)), trigger(std::move(trigger_)) {}
    bool empty() const { return outcome.empty(); }
};

struct ViscousFluxFunctor;
template <typename T_riemann_solver>
struct ConvectiveFluxFunctor;
struct CentralStates;
struct MixtureEntropyCells;

/** @brief Default [numerics.hybrid] dilatation_scale (docs/design/les.md, section 4.3). */
inline constexpr double DEFAULT_DILATATION_SCALE = 1e-5;

/** @brief Whether some [[write_data]] of the input writes the variable. */
bool writes_variable(const Input & input, const std::string & name);

class Solver {
    public:
        /** @brief Values of the step's time-step reduction: dt_cfl1, the run-control requests and minus the wall time. */
        static constexpr int N_STEP_REDUCE = 3 + run_control::N_REQUESTS;

        Solver();
        ~Solver();

        /**
         * @brief Initialize the solver from an input file.
         * @param input_file_name Path to the TOML input file.
         * @param restart_file If given, start from this restart file instead of the input's [initialize].
         * @return Exit status.
         */
        int init(const std::string & input_file_name, const std::string & restart_file = {});

        /**
         * @brief Replaces the input's [initialize] by a start from restart_file (`--restart`).
         *        "latest" is the newest complete restart file the input's restart writers
         *        wrote (newest_restart), or, if there is none, the input's [initialize].
         */
        static void start_from_restart(Input & input, const std::string & restart_file);

        /**
         * @brief Initialize the solver from a parsed TOML input.
         * @param input Parsed TOML input.
         * @return Exit status.
         */
        int init(const Input & input);

        /**
         * @brief Pre-flight check: the setup of init, without the error for
         *        unused keys and without creating output files, then what it
         *        tells about the run (see check.h).
         */
        CheckReport check(const Input & input, const CheckOptions & options);

        /**
         * @brief Post-processing of output (`mallard post extract`), set before init(): the
         *        state comes from reader instead of [initialize], and init() does not fail on unused
         *        keys. reader gives a state on the mesh's local cells: a restart file's data, or a
         *        snapshot's fields (vectors by component, U_X, U_Y, ...) with its step and time.
         */
        void set_state_reader(std::function<RestartData(const Mesh &)> reader) { state_reader = std::move(reader); }

        /**
         * @brief Post-processing: with next, takes the next state from the reader; then writes
         *        every [[write_data]] snapshot and probe of the input at its step and time, as a run
         *        writes them, and waits for the files.
         */
        void write_output_of_state(bool next);

        /**
         * @brief Post-processing (`mallard post average`): with next, takes the next state from the
         *        reader; then adds it to the [statistics] means, and to the time averages of probes, as a
         *        sample at its step and time (both start at statistics.t_start, not from the files'),
         *        updates the means' host copies, and returns the cell values sampled.
         */
        CellSampler sample_statistics_of_state(bool next);

        /** @brief Post-processing, set before init(): fields of the caller's own on the mesh's cells, for [[write_data]]. */
        void set_output_data(std::function<void(const Mesh &, std::vector<Data> &)> add) { output_data = std::move(add); }

        /**
         * @brief Initialize the solver from the text of a TOML input, which provenance records as the run's input.
         * @param name What errors call the input.
         * @return Exit status.
         */
        int init_from_text(const std::string & text, const std::string & name);

        /**
         * @brief Run until a stop condition is reached: start_run, advance_run to the stop, then finish_run.
         * @return Exit status.
         */
        int run();

        /** @brief Starts the run after init(): the start's output and first progress row. */
        void start_run();

        /**
         * @brief Takes steps after start_run until a stop condition is reached, step reaches until_step, or t
         *        reaches until_time, on which the last step lands.
         */
        void advance_run(uint64_t until_step, rtype until_time = std::numeric_limits<rtype>::infinity());

        /**
         * @brief Ends the run: the end's output, summary and end record. Before a stop condition is reached,
         *        the run ends as stopped by the caller.
         * @return Exit status.
         */
        int finish_run();

        /** @brief Whether start_run was called and finish_run was not. */
        bool run_started() const { return run_hold != nullptr; }

        /** @brief Whether a stop condition of the run ([run] n_steps, t_stop, a trigger, a request) is reached. */
        bool run_stopped() const { return !stop_reason().empty(); }

        /**
         * @brief Whether run() takes requests from signals and serves the
         *        control socket (the executable does; tests drive run_control
         *        directly).
         */
        void enable_control(bool on) { control_enabled = on; }

        /**
         * @brief Applies one runtime setting on every rank: whether it was accepted, and what changed or why not;
         *        without apply, whether it would be (a trigger's set action, checked at setup).
         */
        std::pair<bool, std::string> apply_setting(const std::string & key, const std::string & value, bool apply = true);

        /**
         * @brief Applies "key=value" settings with apply_setting, each accepted one recorded as a set event of
         *        the run log with its source ("mallard ctl", "SET file", "--set"): whether all were accepted, and
         *        a line per setting; results, if given, gets each setting's key, value, applied and message as a
         *        JSON array.
         */
        std::pair<bool, std::string> apply_settings(const std::vector<std::string> & assignments, const std::string & source,
                                                    std::string * results = nullptr);

        /**
         * @brief Advance the solution by one time step. With chemistry, the
         *        half step that ends it may be deferred (see run) and fused
         *        with the next step's first half (Strang splitting).
         */
        void take_step();

        /**
         * @brief Compute dU/dt for the given conservative state at time t,
         *        stage t_n + c dt of a step (c matters only to captured steps).
         */
        void calc_rhs(State solution, State rhs, rtype t, rtype c = 0.0_r);

        /**
         * @brief Compute the stable time step for the current solution.
         * @param on_device If given (single gas), the local minimum is left
         *        there instead, without a host synchronization, and 0 returned.
         * @return dt corresponding to CFL = 1.
         */
        rtype calc_dt_cfl1(Kokkos::View<rtype> on_device = {});

        /**
         * @brief Recompute primitives from conservatives on the device.
         */
        void update_primitives();

        /**
         * @brief Raise P_MAX to the current pressure (updates the primitives).
         */
        void update_p_max();

        /**
         * @brief Copy the device solution to the host mirrors: output_arrays_to_host, then finish_output_arrays.
         */
        void copy_device_to_host();

        /**
         * @brief Copy the host mirrors to the device solution.
         */
        void copy_host_to_device();

        /**
         * @brief Force exerted by the fluid on a boundary zone: pressure part
         *        [Fx, Fy] and viscous part [Fx, Fy] (the modeled stress on
         *        modeled walls), then the modeled heat flux into the fluid.
         */
        std::array<rtype, 2 * N_DIM + 1> calc_force(const Kokkos::View<uint32_t *> & faces);
        /** @brief calc_force's values, as doubles, into out on the device (capturable). */
        void reduce_force(const Kokkos::View<uint32_t *> & faces, double * out);

        /**
         * @brief Sum of each conservative variable integrated over the domain.
         */
        std::array<rtype, N_CONSERVATIVE> integrate_conservatives();

        /**
         * @brief Partial density of each species integrated over the domain
         *        (empty for a single gas).
         */
        std::vector<rtype> integrate_species();

        /**
         * @brief Domain integrals of kinetic energy rho |u|^2 / 2, enstrophy
         *        rho |omega|^2 / 2, squared dilatation (div u)^2, pressure
         *        dilatation p div u, |u|^2, |omega|^2, rho^2, T and T^2, with
         *        the reconstruction's velocity gradients (TENO polynomials) or
         *        else least-squares ones.
         */
        std::array<rtype, N_FLOW_STATISTICS> integrate_flow_statistics();
        /** @brief integrate_flow_statistics' values, as doubles, into out on the device (capturable). */
        void reduce_flow_statistics(double * out);

        /**
         * @brief W = [rho, u, p] in W_cells and its gradients in
         *        viscous_gradients on the owned cells: from the reconstruction
         *        polynomials (TENO), else least squares.
         */
        void update_velocity_gradients();

        /**
         * @brief W = [rho, u, p] in W_cells of every local cell, from halo
         *        values and boundary states brought up to date, and the
         *        primitives.
         */
        void update_cell_W();
        /** @brief W_cells (and the primitives) from the conservatives as they are, halo and boundary states untouched. */
        void compute_cell_W();

        /**
         * @brief The vorticity of each owned cell, into vortex_fields, after
         *        update_velocity_gradients.
         */
        void update_vortex_fields();

        /**
         * @brief The written derived fields of each owned cell, into derived_fields, after
         *        update_velocity_gradients (and the transport coefficients and mass-fraction gradients they need).
         */
        void update_derived_fields();

        // Public because nvcc rejects device lambdas in non-public member functions
        /**
         * @brief Each [[boundaries]] entry's values at its faces at the current time, as the boundary evaluates them,
         *        and for stagnation and mass-flow inlets the inflow its flux makes of the cells' state: one CSV file
         *        per entry in dir and the summary (mallard-boundary-values). Collective.
         */
        std::string boundary_values(const std::string & dir) const;
        /** @brief Gravity, the rotating frame's forces and the source terms, added to the volume-integrated rhs. */
        void add_sources(const State & solution, const State & rhs, rtype t_stage, rtype c);
        /** @brief Add the two-way coupled particles' sources of the stage to rhs, and to the conservation ledger. */
        void couple_particles(const State & solution, const State & rhs);
        /**
         * @brief The dispersed-phase fields of the current state (Particles::fields) into particle_fields on the
         *        device, if the run has them (collective).
         */
        void update_particle_fields();
        /** @brief Give injected particles without a velocity or temperature the gas's at their positions. */
        void settle_injected_particles();
        /** @brief central_faces: with central = "reconstructed", the faces of cells next to open boundaries. */
        void init_central_faces();
        /** @brief The dispersed-phase fields (cell, Particles::field_names()), as of the last output or update. */
        const Kokkos::View<rtype **, Kokkos::LayoutRight> & get_particle_fields() const { return particle_fields; }
        /** @brief W_cells (and for mixtures the cell scalars) of the given state, as the RHS computes them. */
        void update_cell_fields(const State & solution);
        /** @brief At a row on the device: stops it where check_timed_boundaries would throw on any rank. */
        void flag_timed_boundaries();
        /** @brief The budget pass's rates of this rank, into budget_rates on the device (calc_rhs). */
        void budget_rates_of_fluxes(int stage);
        /** @brief This rank's entropy production and entropy (entropy_budget) into out[0] and out[1] on the device. */
        void entropy_rates(rtype * out) const;
        /** @brief Inside a captured step: stage_time = t_n + c dt from the step's device scalars. */
        void record_stage_time(rtype c);
        /** @brief Inside a captured step: the step's dt on the device. */
        const rtype * step_dt_device() const;
        /** @brief The step's start time on the device, inside a step graph. */
        const rtype * step_time_device() const;
        /** @brief Minus rank 0's wall time as the host posted it before the step, reduced over the ranks; in a step graph. */
        const rtype * step_wall_device() const;
        /** @brief bc.data[0] of each average-pressure outlet: its target p (of t, from timed_fields) less the mean p. */
        void update_average_pressure_outlets(StateView solution);
        /** @brief stage_time = t_stage, or inside a captured step t_n + c dt (record_stage_time). */
        void set_stage_time(rtype t_stage, rtype c);
        /**
         * @brief Add the uniform body force along the mass flow direction that
         *        holds the volume average of rho u at its target: it cancels the
         *        rate of change of that average from all other terms of the RHS
         *        (integrated over the cells, before division by volume), plus
         *        the remaining gap divided by the time step. The energy gains
         *        the force's work.
         */
        void add_mass_flow_force(StateView solution, StateView rhs);
        /** @brief mass_flow_totals[0, 1]: the sums over all ranks of mass_flow_terms' columns, exact in fixed point
         *         (each term rounded to 2^-b of the largest), so independent of the rank count; no host
         *         synchronization inside a captured step. */
        void sum_mass_flow_terms();
        /** @brief domain_volume, as an exact sum. */
        void init_mass_flow_volume();
        /**
         * @brief At the first stage of each step: the transverse terms of the
         *        characteristic boundaries and their incoming waves, advanced
         *        over the step.
         */
        void update_characteristic_boundaries(rtype t_stage);
        /** @brief The [p, u_n] of the characteristic faces of owned cells, once they hold a state. */
        RestartFaces characteristic_restart_faces() const;
        /** @brief Takes the characteristic faces' [p, u_n] from a restart file that has every face. */
        void restore_characteristic_state(const RestartData & restart);
        /** @brief Rank-count independent key of a boundary face in restart files. */
        uint64_t restart_face_key(uint32_t i_face) const;
        /** @brief Adds the sponge-layer sources to the RHS per unit volume (owned cells). */
        void apply_sponges(const State & solution, const State & rhs, rtype t_stage, rtype c_stage);
        /** @brief Those of sponges in moving regions, weighted by their fractions at the stage time. */
        void apply_moving_sponges(const State & solution, const State & rhs, rtype t_stage, rtype c_stage);
        /** @brief The step's dt; with overlap, also starts the first stage's reconstruction where it can. */
        void calc_dt(bool overlap = true);
        /** @brief step_reduce(0), where calc_dt_cfl1 reduces this rank's time step (allocated at the first call). */
        Kokkos::View<rtype> dt_reduce_slot();
        /** @brief The time step and run-control requests in step_reduce, reduced over the ranks. */
        rtype reduce_dt();
        /**
         * @brief Error-controlled steps: whether step_controller accepts the
         *        step just taken (else the solution is back at U^n).
         */
        bool accept_controlled_step();
        void read_error_control();
        /** @brief Throws once the same step has been rejected too many times. */
        void check_rejections(int tries) const;
        /** @brief The time the next step must not pass: t_stop or the next time-based output (unstaged: of the host's). */
        rtype next_target_time(bool unstaged = false) const;
        void check_fields();

        // Run control and divergence (see run_control.h)
        void save_last_good();
        void save_last_good_if_valid(const Kokkos::View<rtype *> & reduced);
        void note_last_good();
        void restore_last_good();
        std::string describe_invalid_cells();
        [[noreturn]] void diverged();
        /** @brief One pass of the run's loop: one step taken, or one rejected under error control. */
        void advance_once();
        /** @brief What a step that left the state invalid ends in: the divergence report, then its error. */
        [[noreturn]] void stop_diverged();
        /** @brief f() under the solver's communication scope, with the end record of an error it throws. */
        template <typename F>
        auto recording_errors(F && f);
        /**
         * @brief The divergence report's evidence (collective): what failed in each local cell of the failing
         *        state, then, with the last valid state in place (if has_valid), its neighborhood.
         */
        divergence::Evidence diagnose_divergence(bool has_valid, std::vector<int> & failed, MeshQuality & quality);
        /** @brief Ranks the causes, prints the report and writes its files and the snapshot of the neighborhood. */
        std::vector<divergence::Cause> write_divergence_report(divergence::Evidence & e, const std::vector<int> & failed,
                                                               const MeshQuality & quality);
        void act_on_requests();
        void apply_commands();
        std::string write_restarts();
        /** @brief What restart files carry besides the cells: statistics weights, step-control state. */
        RestartAttributes restart_attributes() const;
        void write_checkpoint();
        void poll_control_files();
        // Triggers (see triggers.h) and the convergence of monitored values (convergence.h)
        /** @brief Names (as triggers read them) and dimensions of the values of [integrals], [[forces]] and [[probes]]. */
        std::vector<Convergence::Monitored> monitored() const;
        /** @brief Their latest values (NaN before the first; probes' on rank 0 only when distributed). */
        std::vector<double> monitored_values() const;
        /** @brief The step each was last written at (Probes::NO_VALUE before), on every rank. */
        std::vector<uint64_t> monitored_steps() const;
        /** @brief Adds the internal probes of the region reductions triggers read (Triggers::region_reductions). */
        void add_trigger_probes(region::Regions & regions);
        void init_triggers();
        /** @brief The values triggers read, in the order of init_triggers' names. */
        std::vector<double> trigger_values() const;
        void act_on_triggers();
        /** @brief The next time a condition compares t with, where a step lands: at it or the next rtype after. */
        rtype next_landing_time() const;
        /** @brief Whether the step graph evaluates the triggers. */
        bool triggers_on_device() const;
        /** @brief Whether the step graph's triggers read a value of probe k: the step graph reduces it at its writes,
         *         or, if it cannot stage it (Probes::can_stage), the probe is left to the host and the queue stops there. */
        bool triggers_read_probe(size_t k) const;
        bool triggers_read_probes() const;
        /** @brief Whether a trigger reads the residuals of the progress rows, which the host computes at each row. */
        bool triggers_read_residuals() const;
        /** @brief Whether the step graph's triggers read a convergence value: the step graph updates the convergence. */
        bool convergence_on_device() const;
        /** @brief Whether a convergence value the step graph's triggers read is of probe k, which it then reduces. */
        bool convergence_reads_probe(size_t k) const;
        /** @brief In the step graph: the triggers' variables at the step, but the probes' and the convergence's. */
        void load_trigger_values();
        /**
         * @brief In the step graph: the start of the [statistics] averages into the record, and update_convergence
         *        on the device if convergence_on_device; stops the device if a history is out of room.
         */
        void sample_convergence();
        /** @brief In the step graph: the triggers' states at the step; stops the device before one fires. */
        void evaluate_triggers();
        /** @brief The device's trigger states into the host's, after the queue drained. */
        void pull_trigger_states();
        /** @brief Variable i of the triggers from monitor_results' column (rtype: as the row rounds it), by monitor bit. */
        struct TriggerSource {
            uint32_t variable;
            uint32_t monitor;
            uint32_t column;
            uint32_t rounded;
        };
        /** @brief Variable of a convergence signal, written at the steps of its monitor (bit) or staged probe (probe_due
         *         entry), NO_SOURCE for neither. */
        struct ConvergenceSource {
            uint32_t variable;
            uint32_t monitor;
            uint32_t probe;
        };
        static constexpr uint32_t NO_SOURCE = std::numeric_limits<uint32_t>::max();
        /**
         * @brief Adds the samples of the convergence signals written at this step; collective where a probe's is.
         *        A device step's record carries the start of the [statistics] averages at the step.
         */
        void update_convergence(const step_queue::Record * record = nullptr);
        /** @brief Start of the [statistics] averages, -inf before they run. */
        double averages_start() const;
        void publish_status();

        // Steps decided on the device, enqueued ahead of it, in CUDA builds as one CUDA graph each; see solver_graph.cpp
        /** @brief Why steps are not decided on the device ([run] step_queue, the host taking part), else empty. */
        std::string device_steps_unsupported() const;
        /** @brief Why steps are not captured as CUDA graphs, else empty. */
        std::string step_graph_unsupported() const;
        void record_step();
        void destroy_step_graph();
        void begin_device_steps();
        /** @brief After the host acted at a step: what the device needs for the steps until the next stop. */
        void resume_device_steps();
        step_queue::Horizon step_horizon() const;
        /** @brief Enqueues one step, which does nothing once the device stopped for the host. */
        void launch_device_step();
        void step_prologue();
        /**
         * @brief The launch a step graph captures, in the profiling section "step_graph_capture"; gated: every
         *        device_if body gated (gated.h) instead of under a conditional node.
         */
        void captured_launch(bool gated);
        void device_step_body();
        /**
         * @brief Fused chemistry: applies the pending half step under a conditional node if any of the n device
         *        flags is set and the launch has not yet flushed, for the parts of the step's end that read the state.
         */
        void flush_chemistry_if(const uint32_t * flags, uint32_t n);
        /** @brief Puts back the state flush_chemistry_if kept, if the launch flushed. */
        void unflush_chemistry_on_device();
        void capture_step_graph();
        /** @brief Whether a step can run under a conditional node (NCCL operations in one, tried once on every rank). */
        bool conditional_nodes_work();
        /**
         * @brief Runs body if the device flag is set: in a step graph's capture, under a conditional node, or gated
         *        by the flag and every enclosing one as they were when it began (gating); else as the host reads it.
         */
        template <typename F>
        void device_if(const uint32_t * flag, F && body);
        /** @brief The record of the oldest launch not yet taken, once it ran; passes on requests while waiting. */
        const step_queue::Record & next_record();
        /** @brief What the host does at the end of a step when it waits for every step, from the step's record. */
        void take_record(const step_queue::Record & record);
        /** @brief Waits for every launch: the steps after a stop do nothing. */
        void drain_device_steps();
        /** @brief Run-control requests (and the wall time) to the device's next step reductions. */
        void post_requests();
        void count_nonfinite();
        /** @brief Enqueues a progress row's local values into progress_device and progress_values. */
        void progress_reductions();
        void health_reductions();
        uint32_t n_progress_values() const;
        void mixture_reductions(step_queue::MixtureDiagnostics * out);
        void chemistry_reductions(step_queue::Chemistry * out);
        /** @brief The means sampled in the step graph. */
        bool statistics_on_device() const;
        /** @brief Whether the step graph stages snapshots and restarts in the host's mirrors (set by begin_device_steps). */
        bool outputs_stageable() const;
        /**
         * @brief What copy_device_to_host enqueues on the device: the output fields, then their copies into the
         *        pinned mirrors with the clocks and states restart files carry (capturable).
         */
        void output_arrays_to_host();
        /** @brief The mirrors of the step controller and the characteristic faces, outside step graphs. */
        void allocate_restart_mirrors();
        /** @brief What copy_device_to_host computes on the host from the mirrors once output_arrays_to_host ran. */
        void finish_output_arrays();
        /** @brief The time output fields are computed at on the device: the step graph's t while it records, else t. */
        Kokkos::View<rtype> output_time();
        /** @brief write_data's files from the mirrors: snapshots, restarts and the statistics' files. */
        void write_outputs(bool force);
        /** @brief In the step graph: which writers are due at the step, and a stop if the last staged output is pending. */
        void decide_outputs();
        /** @brief In the step graph: the covered cells of the staged moving probes due at the step, and a stop if one
         *         outgrows its staging. */
        void select_moving_probes();
        /** @brief Writes the outputs the record staged (collective), then frees the mirrors for the next. */
        void write_staged_outputs(const step_queue::Record & record);
        /** @brief Forces and integrals computed in the step graph and written by the host from its records. */
        bool monitors_on_device() const;
        void allocate_monitors();
        /** @brief Monitor k's columns (forces of zone k, or the integrals after the zones) into monitor_results. */
        void monitor_reductions(size_t k);
        void write_force_row(ForceMonitor & monitor, const double * values);
        void write_integral_row(const double * values);
        void write_staged_monitors(const step_queue::Record & record);
        /** @brief Writes the probes the record staged (collective). */
        void write_staged_probes(const step_queue::Record & record);
        /**
         * @brief Statistics, probes, outputs, triggers and checks after a step (the run loop's body after the step):
         *        the host's own, or a device step it stopped after (record), whose statistics the device sampled.
         */
        void after_step(const Kokkos::Timer & step_timer, double capture_before, const step_queue::Record * record);
        void calc_rhs_mixture(State solution, State rhs, rtype t, rtype c);
        /**
         * @brief Axisymmetric runs: add geometric_source, made high order by the
         *        reconstruction where it can (mu: cell viscosities, empty if inviscid),
         *        to the radial momentum of owned cells.
         */
        void add_geometric_source(StateView rhs, Kokkos::View<rtype *, Kokkos::LayoutStride> mu);
        /** @brief Hybrid flux: the upwind fraction of every cell from the gradients of W_cells. */
        void update_upwind_sensor();
        void update_primitives_mixture();
        void init_temperature_seed();
        rtype calc_dt_cfl1_mixture(const Kokkos::View<rtype> & on_device);
        /**
         * @brief Double flux: freeze each cell's [gamma, e0] from the true
         *        equation of state at the start of a step, and after the step
         *        reset rho E to the true equation of state at the pressure the
         *        frozen one gives.
         */
        void freeze_thermodynamics();
        void reset_energy();
        /**
         * @brief Gas mixtures: W = [rho, u, p] and the scalars [Y, gamma, e0]
         *        of every cell, with the temperature found by Newton from the
         *        cached seed; update_seed stores the new temperature as the
         *        seed. Only the RHS updates the seed, so that its history,
         *        and the last bits of T, do not depend on output or diagnostics.
         */
        void update_cell_states(const State & solution, bool update_seed);
        /** @brief update_cell_states of the state and update_primitives, solving each cell's temperature once. */
        void update_cell_states_and_primitives();
        /**
         * @brief Viscous mixtures, after update_cell_states: transport
         *        coefficients of every cell and the gradients of [u, T, X].
         */
        void update_transport();
        /**
         * @brief LES: the SGS coefficients [mu_t, lambda_t, mu_t / (Sc_t W)] of
         *        cells [0, n) from the velocity gradients of the current RHS
         *        (viscous_gradients, or transport_gradients for mixtures, whose
         *        time-step diffusivity NU_EFF also grows).
         */
        void update_eddy_viscosity(uint32_t n, bool of_state = false);
        /**
         * @brief [les] gradients = "reconstruction": les_velocity_gradients of the owned cells from TENO's
         *        central polynomials where its last reconstruction found the cell smooth, else the
         *        least-squares ones; for n beyond the owned cells, the owners' values in the halo. With
         *        of_state, eddy_viscosity_of_state's polynomials, and the flags of the reconstruction before
         *        the one exchange_for_first_stage() started.
         */
        void update_reconstruction_gradients(uint32_t n, bool of_state);
        void update_wall_model();  // the modeled walls' flux from W_cells and viscous_gradients
        /** @brief LES: the eddy viscosity of the current state for the time step (owned cells) or output (all). */
        void eddy_viscosity_of_state(uint32_t n);
        /**
         * @brief Thickened flame: [F, E, Omega] and the chemistry time scale
         *        E / F of every cell from the current state (owned cells,
         *        exchanged to the halo), once per step in calc_dt.
         */
        void update_thickened_flame();
        /**
         * @brief Thickened flame, efficiency = "dynamic": beta of E = F^beta from the flame surface of the state
         *        and of its test-filtered progress variable, summed over the domain exactly (fixed point), so
         *        beta is independent of the rank count (Wang, Boileau & Veynante 2011). The transport values of
         *        the state must be up to date on every cell.
         */
        void update_dynamic_efficiency();
        /** @brief Dynamic efficiency: the test filter's width per pass and number of passes. */
        void init_dynamic_efficiency();
        /**
         * @brief Thickened flame, sensor = "reaction": the sensor of each owned cell's consumption rate of the sensor
         *        species against the largest of the flame of its mixture fraction, filtered (tfles_test).
         */
        void update_reaction_sensor();
        /** @brief sensor = "reaction": the mixture fraction's streams and the sensor species of [les.combustion]. */
        void read_reaction_sensor(const Input & combustion);
        /** @brief PaSR: the reacting fraction kappa of every owned cell (chem_time_scale), once per step in calc_dt. */
        void update_partially_stirred_reactor();
        /**
         * @brief Global dynamic procedure: les_state(0), the constant, from the Germano identity of the current state, summed over
         *        the domain exactly (fixed point), so the constant is independent of the rank count. The
         *        velocity gradients of the state must be up to date on owned cells.
         */
        void update_dynamic_constant();
        /** @brief Thickened flame: multiply the transport of every cell (after update_eddy_viscosity). */
        void thicken_transport();
        /** @brief Overwrite the halo cells of a 3-vector cell field with their owners' values. */
        void exchange_cell_vectors(const Kokkos::View<rtype *[3]> & v);

        /**
         * @brief Reacting mixtures: read [chemistry]; advance every owned cell
         *        that needs it as an adiabatic constant-volume reactor over
         *        dt_chem; heat release rate of every cell for output.
         */
        void init_chemistry();

        /**
         * @brief gas = "flamelet": refuse the models it does not combine with (yet): [chemistry] other than enabled,
         *        [radiation], [les.combustion] of an inert table.
         * @return Whether the table's progress-variable source applies (chemistry.enabled, default true).
         */
        bool check_flamelet_input() const;

        /**
         * @brief gas = "flamelet" in LES: the subgrid variance of Z of every cell of state s, read by every lookup;
         *        algebraic: computed on owned cells and exchanged to the halo (collective); transported:
         *        Z2 - Z^2 in every cell.
         */
        void update_flamelet_variance(const State & s);

        /**
         * @brief gas = "flamelet" in LES: an initial state given by p, T, u, Z and C holds them at its subgrid
         *        variance, not at the laminar flamelet's (InitialState converts them at zero variance); a
         *        transported second moment starts at Z2 = Z^2 of the cell averages, zero variance.
         */
        void apply_initial_variance();

        /**
         * @brief gas = "flamelet": warns (W-TABLE-PRESSURE) where the initial pressure or a boundary's prescribed
         *        pressure differs from the table's by more than 10%.
         */
        void check_table_pressure() const;

        /**
         * @brief gas = "flamelet": the table's source of rho C at each owned cell's state (unless inert), and the
         *        sink of the transported second moment rho Z2, added to rhoY's rates.
         */
        void add_progress_source(SpeciesView rhs);
        void allocate_chemistry();
        void advance_chemistry(double dt_chem, bool audited = true);
        /**
         * @brief Fused half steps: applies the pending half step for what reads the state now (output,
         *        checks, the end of the run), keeping the state to continue from; idempotent.
         */
        void flush_chemistry();
        /** @brief Puts back the state flush_chemistry kept: the run goes on as if no output had read it. */
        void unflush_chemistry();
        void allocate_unflushed();
        /** @brief Copies what a flush changes (state, T seeds, last sub-steps, costs, tallies) to the kept buffers. */
        void keep_unflushed();
        void restore_unflushed();
        /**
         * @brief Exchanges the host mirrors of the state with those of the state before the pending half step,
         *        which output_arrays_to_host copied: restart files hold the state the run continues from. Called
         *        again, it puts them back.
         */
        void swap_unflushed();
        /**
         * @brief SIMPLER balanced splitting (Wu, Ma & Ihme 2019): with
         *        c = -T(U^n), the reaction substep dU/dt = R(U) - c over dt,
         *        then the transport substep dU/dt = T(U) + c over dt / 2.
         */
        void take_simpler_step();
        /** @brief SIMPLER: rhs -= T(U^n) on the owned cells. */
        void subtract_transport_rate(const State & rhs);
        /**
         * @brief Counts the active and sent cells of a chemistry call; throws if any cell failed on
         *        any rank.
         */
        void check_chemistry();
        /** @brief Throws if more cells failed than the last check saw (chem_io, written by the device). */
        void check_chemistry_failures();
        /** @brief The chemistry call over chem_dt(), with the repair audit; capturable in a step graph. */
        void run_chemistry(const ChemistryForcing * forcing, bool audited = true);
        void set_chemistry_dt(double dt_chem);
        /** @brief chem_io's failed cells, over the ranks, from the device. */
        void reduce_chemistry_failures();
        /** @brief SIMPLER's transport half step's rhs: T(U) + c. */
        RHSFunction simpler_transport_rhs();
        /** @brief Inside a captured step: times a chemistry call (the device clock in CUDA builds). */
        void mark_chemistry_time(bool start);
        void update_heat_release_rate();

        /**
         * @brief Rates of change of the resolved kinetic energy by the
         *        convective, viscous and SGS fluxes of the current state,
         *        from an RHS evaluation that leaves the solver's state as it
         *        was (docs/design/les.md, section 4.2). Planar runs only.
         */
        KineticEnergyBudget kinetic_energy_budget();
        /**
         * @brief The entropy sum_c V rho s of the current state and its production by the convective
         *        fluxes of interior faces, from the same evaluation as kinetic_energy_budget
         *        (integrals.entropy, docs/input.md#integrals).
         */
        EntropyBudget entropy_budget();
        /** @brief LES: the model constant in use (the dynamic procedure's latest with les.dynamic). */
        rtype les_constant() const { return les_state.is_allocated() ? static_cast<rtype>(les_value(0)) : les.C; }
        /** @brief LES: <L:M> / <M:M> of the latest dynamic procedure, before clipping at zero. */
        double les_dynamic_ratio() const { return les_value(1); }
        /** @brief Thickened flame: the efficiency's exponent beta (the dynamic procedure's latest with efficiency = "dynamic"). */
        double tfles_beta() const { return les_value(2); }
        bool dynamic_efficiency() const {
            return tfles_on && thickened_flame.efficiency == ThickenedFlame::Efficiency::DYNAMIC;
        }
        /** @brief Dynamic efficiency: passes of the test filter (0 if no cell is thickened). */
        uint32_t tfles_test_filter_passes() const { return tfles_test_passes; }

        /** @brief Whether the run is a large-eddy simulation ([les]). */
        bool is_les() const { return les_on; }
        const LES & get_les() const { return les; }
        /** @brief LES: [mu_t, lambda_t, mu_t / (Sc_t W)] of each cell as of the last copy_device_to_host. */
        const Kokkos::View<rtype *[3]>::host_mirror_type & get_les_coefficients() const { return h_les_coefficients; }
        /** @brief [les] gradients = "reconstruction": the models' velocity gradients of the latest update (device). */
        const Kokkos::View<rtype *[N_DIM][N_DIM]> & get_les_velocity_gradients() const { return les_velocity_gradients; }
        /** @brief PaSR: the reacting fraction kappa per cell, after copy_device_to_host. */
        const Kokkos::View<rtype *>::host_mirror_type & get_chem_time_scale() const { return h_chem_time_scale; }
        /** @brief Thickened flame: [F, E, Omega] per cell, after copy_device_to_host. */
        const Kokkos::View<rtype *[3]>::host_mirror_type & get_tfles_fields() const { return h_tfles_fields; }
        const Kokkos::View<rtype *[3]>::host_mirror_type & get_cell_transport() const { return h_cell_transport; }

        /** @brief Whether the gas is a mixture (a mechanism is given). */
        bool is_mixture() const { return mixture_model != nullptr; }
        /** @brief Whether the flow is viscous (Navier-Stokes), for a single gas or a mixture. */
        bool is_viscous() const { return is_mixture() ? mixture.viscous : physics.is_viscous(); }
        const MixtureModel & get_mixture() const { return *mixture_model; }

        /**
         * @brief Whether a run on several ranks splits the mesh between them
         *        (default). Call before init(); tests turn it off to get a
         *        serial reference on every rank.
         */
        void set_distributed(bool on) { distribute = on; }
        bool is_distributed() const { return distribute && comm::size() > 1; }
        /** @brief Scope of a call that communicates: this rank alone unless distributed. */
        comm::SelfScope communication_scope() const { return comm::SelfScope(!distribute); }
        /**
         * @brief Off CUDA, takes the steps a CUDA build would graph through the
         *        graph's step path without capture, so tests check that path's
         *        captured code on every backend (Kokkos profiling section
         *        "step_graph_capture"). Call before run().
         */
        void set_uncaptured_step_graphs(bool on) { uncaptured_step_graphs = on; }
        /**
         * @brief Tests only: every Solver initialized afterwards runs as with
         *        [run] cuda_graphs = false, whatever its input, for
         *        compute-sanitizer, which misreports the step graph's kernels
         *        (#1076). Set from MALLARD_TEST_CUDA_GRAPHS=off.
         */
        static void set_cuda_graphs_off(bool off) { cuda_graphs_off = off; }
        static bool are_cuda_graphs_off() { return cuda_graphs_off; }
        /** @brief What breaks a step graph's capture inside the step's conditional body (tests). */
        enum class CaptureFault {
            NONE,
            FENCE,               // fails while the stream captures
            LEGACY_STREAM,       // an unchecked copy on the legacy stream: only cudaStreamEndCapture reports it
            LEGACY_STREAM_ONCE,  // that copy in the first capture alone, as a unit's first kernel launch makes it
            SLOW,                // the capture takes a second longer, as loading device code can make it
            CONDITIONAL_NODES    // conditional nodes fail, as NCCL across a network makes them: step graphs gate their bodies
        };
        void set_capture_fault(CaptureFault fault) { capture_fault = fault; }
        /** @brief Tests only: keep the halo the setup searched, which drop_unread_halo would trim. */
        void set_keep_unread_halo(bool keep) { keep_unread_halo = keep; }
        /**
         * @brief false gives each part of stage_scratch its own memory instead of sharing it, so that tests
         *        compare the two bit for bit. Call before init().
         */
        void set_shared_stage_scratch(bool on) { shared_stage_scratch = on; }

        /** @brief Cell integrations done by another rank than the owner so far (chemistry load balancing). */
        double chemistry_cells_sent() const {
            const comm::SelfScope scope = communication_scope();
            return comm::allreduce(double(cell_chemistry.statistics().sent), comm::Op::SUM);
        }
        /** @brief Cell integrations done by an accepted explicit step so far ([chemistry] explicit_step). */
        double chemistry_explicit_steps() const {
            const comm::SelfScope scope = communication_scope();
            return comm::allreduce(double(cell_chemistry.statistics().explicit_steps), comm::Op::SUM);
        }
        /** @brief Owned cells whose last explicit step failed ([chemistry] explicit_step; collective). */
        double chemistry_explicit_marked() const;
        const Distribution & get_distribution() const { return distribution; }

        /** @brief Body force per unit volume, along the mass flow direction, of the last RHS ([source] mass_flow). */
        double get_mass_flow_force() const;

        rtype get_time() const { return t; }
        const Statistics & get_statistics() const { return statistics; }
        Probes & get_probes() { return probes; }
        uint64_t get_step() const { return step; }
        /** @brief Steps launched as a captured CUDA graph so far. */
        uint64_t get_graph_steps() const { return graph_steps; }
        /** @brief Whether the last step graphs gated their bodies (conditional nodes cannot hold NCCL there). */
        bool get_gate_steps() const { return gate_steps; }
        /** @brief Steps the host took from their records without acting on them (steps run ahead of it). */
        uint64_t get_queued_steps() const { return n_queued_steps; }
        /** @brief Launches the host keeps ahead of the device's steps. */
        uint32_t get_queue_depth() const { return queue_depth; }
        /** @brief Steps rejected by the error controller in this run. */
        uint64_t get_rejected_steps() const { return n_rejected; }
        const Euler & get_physics() const { return physics; }
        /** @brief The initial state as the run log describes it. */
        const std::string & get_initial_state() const { return initial_state; }
        std::shared_ptr<Mesh> get_mesh() const { return mesh; }
        /** @brief What the run report's Mesh section shows. */
        const MeshSetup & get_mesh_setup() const { return mesh_setup; }
        const FaceReconstruction & get_face_reconstruction() const { return *face_reconstruction; }
        /** @brief The input after its numerics preset, if any, filled the keys it leaves unset. */
        const Input & resolved_input() const { return input; }
        /** @brief The numerics preset and the origin of each of its keys. */
        const numerics_preset::Resolution & get_numerics_preset() const { return preset; }

        /** @brief Test-only: errors injected into the update, for the conservation ledger's tests. */
        void set_ledger_mutation(const LedgerMutation & m) { run_health.mutation = m; }
        /** @brief The run health of the latest report (empty without [output] health). */
        const health::Report & get_health() const { return run_health.last; }
        /** @brief The phases of the setup and their wall times, in order. */
        const std::vector<std::pair<std::string, double>> & get_setup_phases() const { return run_health.setup_phases; }
        /** @brief Collects the health report now, as a progress row does (collective). */
        void report_health();

        /** @brief The solution: flow block, species partial densities and the particle block. */
        State state() const { return State(conservatives, species, particles ? particles->values() : ParticleView()); }

        /** @brief The particles ([particles]), or null. */
        const Particles * get_particles() const { return particles.get(); }
        Particles * get_particles() { return particles.get(); }

        /** @brief Names of the transported species, empty for a single gas. */
        const std::vector<std::string> & get_species_names() const { return species_names; }

        /**
         * @brief After init: every field [[write_data]] variables accept in this case, those computed
         *        only when a writer asks for them (P_MAX, Q, VORTICITY) included, last.
         */
        std::vector<std::string> output_fields() const;

        /**
         * @brief Instead of init, without the mesh (mallard list fields and species): the input's upgrades and
         *        numerics preset and the physics, which loads the mechanism (get_species_names).
         * @return The output_fields() of init, decided from the input alone.
         */
        std::vector<std::string> init_fields(const Input & input);

        /**
         * @brief Instead of init, without the mesh: the input's upgrades and numerics preset and the
         *        input phase of the setup (read_input), whose key reads resolved_input() records. Errors of the
         *        reads that do not depend on each other are reported together, as check() reports them, located
         *        in the input and named after input_file; setup_done: every read completed without an error.
         */
        CheckReport read_keys(const Input & input, const std::string & input_file = "");

        StateView conservatives;
        SpeciesView species;
        Kokkos::View<rtype *[N_PRIMITIVE]> primitives;
        StateView::host_mirror_type h_conservatives;
        SpeciesView::host_mirror_type h_species;
        Kokkos::View<rtype *[N_PRIMITIVE]>::host_mirror_type h_primitives;
        Kokkos::View<rtype *> p_max;  // largest pressure of each cell so far, if P_MAX is written
        Kokkos::View<rtype *>::host_mirror_type h_p_max;
        // The vorticity (one component in 2D), if written
        Kokkos::View<rtype **> vortex_fields;
        Kokkos::View<rtype **>::host_mirror_type h_vortex_fields;
        // The derived fields written (derived_catalog.h), in the columns of derived_selection
        derived::Selection derived_selection;
        derived::Settings derived_settings;
        derived::Workspace derived_workspace;
        Kokkos::View<rtype **> derived_fields;
        Kokkos::View<rtype **>::host_mirror_type h_derived_fields;
        // gas = "flamelet": the table's fields of each cell, in the order of FlameletModel::output_names()
        Kokkos::View<rtype **, Kokkos::LayoutRight, Kokkos::HostSpace> h_table_fields;

    protected:
        /**
         * @brief The input phase of the setup, before the mesh is read: reads [run], [physics] (and the
         *        mechanism), [mesh], [parallel], [[periodic]], [[boundaries]], [numerics], [les],
         *        [[sources]], [source] and [[sponges]] (and the regions they name), and decides from them.
         *        The mesh phase that follows applies the decisions. With stages (a setup's), records them, and
         *        replays the kept setup instead if the cache chose to reuse it. @return whether it replayed
         */
        bool read_input(SetupStages * stages = nullptr);
        void read_mesh_keys();
        /** @brief Reads [[boundaries]] into boundary_entries. */
        void read_boundaries();
        /** @brief Mixtures: the temperature and composition of an entry, or an error for an unsupported type. */
        void read_mixture_boundary(const Input & bound, BoundaryEntry & entry) const;
        void init_mesh();
        /**
         * @brief The cells (global ids) of the particles the run starts with: a restart file's, those of a remap's
         *        file or the seeds at the block cell with the nearest vertex average (collective).
         */
        std::vector<double> initial_particle_cells(const DistributedMesh & setup) const;
        /** @brief Distributed runs: the run report's particles per rank and work imbalance at the start (collective). */
        void describe_particle_balance();
        /**
         * @brief Curved meshes: halo cells take their owners' centroids, volumes and (axisymmetric) measures and
         *        covariances. A curved cell's rule sums over its faces as the local mesh orients them, which
         *        differs in the outermost halo layer, and so rounds differently (collective among neighbors).
         */
        void exchange_halo_geometry();
        /** @brief Mixtures: read [radiation]; subtract the optically thin radiative loss from the energy RHS. */
        void init_radiation();
        void add_radiation(StateView rhs, SpeciesView rhoY);
        void init_physics();
        void read_numerics();
        void init_numerics();
        /** @brief [numerics] viscous_gradients, checked against the reconstruction (teno: null unless TENO). */
        void read_viscous_gradients(const TENO * teno);
        /** @brief [numerics] positivity_limiter, and the checks of an explicit request (needs the run's cfl). */
        void read_positivity_limiter(const TENO * teno);
        /** @brief Why the time step cannot give the positivity limiter's guarantee, or empty if it can. */
        std::string positivity_unmet() const;
        /** @brief viscous_gradients = "reconstruction" checked against the mesh. */
        void init_viscous_gradients() const;
        /** @brief The functor's polynomial face gradients (viscous_gradients = "reconstruction"). */
        void set_polynomial_flux(ViscousFluxFunctor & functor) const;
        /** @brief TENO::face_point_gradients for the state faces. */
        void allocate_point_gradients();
        void init_boundaries();
        std::vector<CheckUnassigned> zones_without_condition(const std::vector<int32_t> & face_bc) const;
        std::vector<CheckUnassigned> unassigned_zones;  // set by init_boundaries, for the check
        /** @brief The boundary zones no [[boundaries]] entry of case_input names (all if it has none). Collective. */
        std::vector<CheckUnassigned> zones_not_named(const Input & case_input) const;
        void setup_from_input();
        void check_mesh_quality(CheckReport & report, const CheckOptions & options, const CheckFields & extra) const;
        /** @brief The rank owning each local cell. */
        std::vector<int> cell_owners() const;
        /** @brief The stencils of the owned cells, with the members of targets (stencils::build). */
        stencils::Table stencil_table(const std::vector<uint32_t> & targets, bool weights) const;
        /** @brief Whether the setup writes STENCIL_* fields or the stencil file of [output] write_stencils. */
        bool writes_stencils() const;
        /** @brief Whether output evaluates the polynomials at points: probes with sampling = "point" or a high-order view. */
        bool samples_points() const;
        /**
         * @brief The mesh and stencil fields [[write_data]] asks for, once, and
         *        the stencil file of [output] write_stencils.
         */
        void init_mesh_fields();
        /** @brief The mesh against the case's physical scales; the fields of where it falls short. */
        CheckFields check_resolution(CheckReport & report);
        CheckCellScales check_viscous_scales(CheckReport & report, CheckFields & fields,
                                             const std::vector<double> & delta, double delta_mean,
                                             const std::array<double, N_DIM> & coarsest);
        /** @brief Reads and checks [check] without the mesh. */
        void read_check_inputs(region::Regions & regions) const;
        /** @brief Reads [check]: its regions' fractions and the dissipation of check.statistics. Collective. */
        void init_check_inputs();
        void check_time_step(CheckReport & report);
        void check_memory(CheckReport & report, const CheckOptions & options, const memory::Tracker & tracker) const;
        void check_cost(CheckReport & report, const CheckOptions & options, memory::Tracker & tracker);
        void check_sizing(CheckReport & report, const CheckOptions & options) const;
        /** @brief The largest part of the whole mesh on n ranks, as the run's partitioner would make it (serial). */
        PartSize check_part(const DistributedMesh & whole, int n_ranks, int ranks_per_node = 0) const;
        void check_settings(CheckReport & report) const;
        /** @brief What a start from a restart file does with each key the case changes (restart_changes.h). */
        void check_restart(CheckReport & report, const Input & case_input, const std::string & resolved) const;
        /** @brief The frame of each [[boundaries]] entry's local coordinates, for the case view. Collective. */
        void check_frames(CheckReport & r) const;
        /** @brief Each [[write_data]] entry's projected size per snapshot, with its high-order view's (collective). */
        void check_outputs(CheckReport & report) const;
        /** @brief W-PARTICLE-SIZE and W-PARTICLE-VOLUME-FRACTION where the point-particle model is invalid. */
        void check_particles(CheckReport & report);
        /** @brief The superheat of the droplets at the initial state, and whether they flash-boil (droplet_superheat). */
        void check_superheat(CheckReport & r);
        void check_regions(CheckReport & report, const CheckOptions & options) const;
        /** @brief The initial state's primitive fields as a snapshot (check --initial). */
        void check_initial(CheckReport & report, const CheckOptions & options);
        /** @brief The parts of the check a run records at setup (check_summary), with the memory after setup. */
        std::string setup_check();
        /**
         * @brief [run]: sets only what the time loop and the check read, never what a later part of the setup reads
         *        (that part reads its key itself), so mallard session runs it alone after an edit of [run].
         */
        void init_run_parameters();
        void init_output(region::Regions & regions);
        /** @brief Where a [[write_data]] entry writes: the whole mesh (value null without region), or each region. */
        struct WriterTarget {
            probe::RegionValue::Kind kind;
            const Input * value = nullptr;  // the region
            std::string key;                // of the region, for messages
            std::string entry_key;          // write_data[prefix = "..."]
            std::string prefix;             // of its files
            bool vtkhdf = false;            // surfaces, curves and points: as VTKHDF, else VTP
        };
        /** @brief The targets of a [[write_data]] entry, checked without the mesh. */
        std::vector<WriterTarget> write_data_targets(const Input & output, region::Regions & regions) const;
        static Probes::Snapshot snapshot_of(const WriterTarget & target);
        /** @brief Reads and checks [[write_data]] without the mesh; probe_reader takes its snapshots. */
        void read_write_data(region::Regions & regions, Probes & probe_reader);
        /** @brief The writers of a [[write_data]] entry: one per region, or of the whole mesh. */
        void add_data_writers(const Input & output, region::Regions & regions);
        /** @brief Reads and checks [initialize] without the mesh or the files it names. */
        void read_initialize() const;
        void init_solution();
        void init_solution_constant();
        void init_solution_restart();
        /** @brief Remaps a restart file of another mesh ([initialize] type = "remap"). */
        void init_solution_remap();
        /**
         * @brief Takes the state, time and statistics of a restart file's data
         *        for the local cells; resume_output continues the output series.
         */
        void apply_restart(const RestartData & restart, const std::string & file, bool resume_output);
        /** @brief The state of state_reader: its conservative variables, or those of its RHO or P and T, U and Y_*; the primitives are left to their users. */
        void apply_output_state(RestartData state);
        void update_boundary_states(rtype t_eval, rtype c = 0.0_r);
        void init_inlets(const std::vector<Input> & input_boundaries,
                         const std::vector<std::pair<size_t, std::vector<uint32_t>>> & inlets);
        void update_inflow(rtype t_eval, rtype c = 0.0_r);
        /** @brief Before the host's stage at t_eval of the step from t: what the inflows read, on the device. */
        void prepare_inflows(rtype t_eval);
        /** @brief Before steps the device decides: the same from t on, and the time after which the host must refill. */
        double prepare_inflows_ahead();
        /** @brief The faces' own conditions and dirichlet states that depend on t, on the device at the stage time. */
        void update_boundary_fields(rtype t_eval, rtype c);
        /** @brief The faces' own conditions and dirichlet states that depend on t, at the time in stage_time. */
        void apply_boundary_fields();
        /**
         * @brief Mass fluxes of the faces of an inlet_mass_flow entry: per
         *        face for a mass_flux expression or an mdot with a profile,
         *        else empty (an mdot without profile sets bc's uniform flux).
         *        A profile of t gives the fluxes at t = 0 and fills `timed`.
         */
        std::vector<double> mass_flow_inlet_fluxes(const BoundaryEntry & entry, const std::vector<uint32_t> & faces,
                                                   BoundaryCondition & bc, MassFlowProfile & timed) const;
        /** @brief The mdot and profile of an inlet_mass_flow entry. */
        static MassFlowInput read_mass_flow(const Input & bound, const BoundaryCondition & bc, const std::string & where);
        /** @brief Reads [[sources]], [source] (gravity, mass_flow) and [frame], without the mesh. */
        void read_sources(region::Regions & regions);
        /** @brief Reads [frame], the rotating reference frame. */
        void read_frame();
        /** @brief Throws if a rotational periodic pair turns about another axis than [frame]'s. */
        void check_periodic_axis() const;
        /** @brief With [frame] and TENO: TENO::first_moments and their geometry, read by frame_moments. */
        void init_frame_moments();
        void init_sources(region::Regions & regions);
        /** @brief Reads and checks [[sponges]] without the mesh; init_sponges reads them again. */
        void read_sponges(region::Regions & regions) const;
        void init_sponges(region::Regions & regions);
        /** @brief Reads [output], [[forces]] and [integrals] without the mesh. */
        void read_output();
        /** @brief Reads and checks a composition table (numbers or expressions), without the mesh. */
        void read_composition(const Input & table, const std::string & where) const;
        /** @brief Mass fractions of a composition table (numbers or expressions) at the centroids of cells. */
        std::vector<std::vector<double>> composition_at_cells(const Input & table, const std::string & where,
                                                              const std::vector<uint32_t> & cells) const;
        void allocate_memory();
        void allocate_time_stepping();  // Stages and face buffers of the right-hand side
        /** @brief Reads and checks [particles] without the mesh. */
        void read_particles(region::Regions & regions) const;
        void init_particles(region::Regions & regions);  // [particles], before allocate_time_stepping
        void write_particle_probes();   // [[particles.probes]] due at this step
        void write_particle_trajectories();  // [[particles.trajectories]] due at this step
        /** @brief Enqueue the particle snapshot of data_writers[k] into its pinned mirrors (capturable). */
        void stage_particle_snapshot(size_t k);
        std::unique_ptr<Particles> particles;
        /**
         * @brief stage_scratch: the reconstructions' work memory and face_thermo and face_mdot (from the
         *        reconstruction to the species slots) share it with cell_diffusion, transport_values and
         *        transport_gradients (from update_transport to their last reader, also outside the right-hand
         *        side, each reader after the update that fills them).
         */
        void allocate_stage_scratch();
        void register_data();
        /** @brief viscous_gradients, for the vertex gradient or the reconstruction's cell gradients. */
        void allocate_viscous_gradients();
        /**
         * @brief The vertex gradient's weights, once every writer, probe and model is set up, if one of
         *        them reads it (they take as much memory as the mesh's connectivity).
         */
        void init_vertex_gradient();
        /** @brief The vertex gradient, which fills viscous_gradients from W_cells (init_vertex_gradient). */
        const LSQVertexGradientFunctor & viscous_gradient() const;
        /** @brief The host staging of Y_* and X_* that a writer or probe reads, once they are set up. */
        void init_mixture_fractions();
        /** @brief Stages Y_* (Y) and X_* (X) from now on, besides those staged already. */
        void stage_mixture_fractions(bool Y, bool X);
        std::vector<std::string> restart_variables() const;  // Flow block, then RHOY_<species>
        RunEnd stop_reason() const;       // Empty while no stop condition holds
        bool state_needed() const;        // Whether output, checks or the end of the run read the state now
        double progress() const;          // Fraction of the run done, by the first stop condition to hit
        void print_setup(const ResolvedInput & resolved) const;
        void print_progress();
        void print_progress(const step_queue::ProgressLocals & locals, const std::vector<double> & values);
        step_queue::ProgressLocals progress_locals(std::vector<double> & values);
        void report_health(const step_queue::ProgressLocals & locals, const std::vector<double> & rank_values);
        void print_summary(const RunEnd & end) const;
        /** @brief The run log's end record: how the run ended, its last snapshot and restart, its timings. */
        void write_end_record(const RunEnd & end);
        /** @brief The status at this step, throughput since the last progress row; no diagnostics or memory. */
        RunStatus run_status() const;
        void record_mesh_provenance();
        std::array<std::string, 3> mesh_provenance;  // type, file, hash, as record_mesh_provenance gave them
        /** @brief Provenance lines of the CSV files and the run log's start record. */
        void write_provenance();
        // Run health (solver_health.cpp)
        void init_health();
        /** @brief At a run's start: the run health events' settings, the scheduler's end of the job, the heartbeat. */
        void start_health_events();
        /** @brief Rank 0, after each accepted step: the health events of its time step, and the heartbeat. */
        void note_step_health();
        /** @brief Rank 0, at a progress row: its health events, written to the log and the run log. */
        void health_event_row(const RunStatus & status, std::vector<MonitorValues> monitored);
        /** @brief The ledger's terms of one RHS evaluation (viscous: the single gas's viscous flux, else null). */
        void ledger_stage(const State & state, const ViscousFluxFunctor * viscous);
        /** @brief The ledger's boundary fluxes of a single gas (solver_convective_flux.cpp). */
        void ledger_boundary_flux(const ViscousFluxFunctor * viscous);
        /** @brief The columns of the integrals file after step and t, and their dimensions. */
        std::vector<std::pair<std::string, Dimension>> integral_columns() const;
        /** @brief The columns of a forces file after step and t (Q: modeled walls), and their dimensions. */
        std::vector<std::pair<std::string, Dimension>> force_columns(bool modeled) const;
        /** @brief The units of the progress records' quantities, for the start record (udunits; "1": none). */
        std::string progress_units() const;
        /** @brief Dimension of the cell measure: m^N_DIM (per unit depth in 2D); m^3 rad^-1 in axisymmetric runs. */
        Dimension measure_dimension() const;
        template <typename F>
        void timed_phase(const std::string & name, F && f);
        /**
         * @brief Runs a part of the setup the next parts do not depend on. Within check() and read_keys(), an error
         *        is recorded in setup_errors and the setup goes on; element ("boundaries[1]") completes its key.
         */
        template <typename F>
        bool independently(const std::string & element, F && f);
        /** @brief Ends the setup if a part run independently failed: what follows needs them all. */
        void stop_if_failed() const;
        void write_data(bool force = false);
        void write_forces();
        void write_integrals();
        void write_probes();
        /** @brief Adds the current samples to the averaging probes' time averages. */
        void sample_probe_averages();
        /** @brief The named arrays of restart files: averaged spectra and probes (collective). */
        RestartArrays restart_arrays() const;
        CellSampler cell_sampler() const {
            return CellSampler{conservatives, species, primitives, derived_fields, hrr, production};
        }
        /** @brief The cell fields that source expressions and regions defined by the solution read. */
        region::CellFields cell_fields() const;
        /** @brief Add the current state to the [statistics] due, with the derived fields they average. */
        void sample_statistics();
        /** @brief The fields [statistics] sample: the primitives, and the derived fields and HRR they read (capturable). */
        void update_statistics_fields();
        /** @brief What probes read, with the viscous fluxes in fluxes (which must outlive it). */
        ProbeFields probe_fields(ProbeFluxes & fluxes);
        /** @brief Viscous gradients of every cell, and the wall model on them, for probes that read them. */
        void update_probe_gradients();
        /** @brief TENO's face point gradients of the current state, for the polynomial fluxes of probes. */
        void update_point_gradients();
        /** @brief The single-gas viscous flux functor of outputs (probes, forces) on the current point data. */
        ViscousFluxFunctor output_viscous_flux() const;

    private:
        /**
         * @brief Runs f, a check of this rank's faces or cells; if it throws on
         *        any rank, every rank throws the error of the first one
         *        (collective), so that none waits in a later collective.
         */
        template <typename F>
        static void on_every_rank(F && f) {
            std::string error;
            try {
                f();
            } catch (const std::exception & e) {
                error = e.what();
            }
            if (const std::string first = comm::first_error(error); !first.empty()) throw InputError(first);
        }
        /** @brief Throws, on every rank, the error of a time-dependent boundary value that went out of range on any. */
        void check_timed_boundaries() const;
        bool timed_boundaries = false;  // on any rank, so every rank's steps stop at the same rows
        Kokkos::View<double *> boundary_failed;  // [any timed boundary failed], over the ranks

        // Steps on the device (solver_graph.cpp)
        bool cuda_graphs = true;               // [run] cuda_graphs
        uint64_t step_queue_depth = 3;         // [run] step_queue
        bool use_device_steps = false;
        bool use_step_graph = false;           // captured, in CUDA builds
        bool uncaptured_step_graphs = false;
        static inline bool cuda_graphs_off = false;
        bool shared_stage_scratch = true;
        CaptureFault capture_fault = CaptureFault::NONE;
        uint32_t queue_depth = 1;              // launches ahead of the host
        void * step_graph_exec = nullptr;      // cudaGraphExec_t
        void * capture_graph = nullptr;        // cudaGraph_t being captured
        uint64_t graph_steps = 0;
        uint64_t n_launched = 0, n_taken = 0;
        uint64_t n_queued_steps = 0;
        bool conditional_steps = false;        // launches after a stop do nothing
        bool gate_steps = false;               // step graphs gate their bodies: conditional nodes cannot hold NCCL
        std::optional<bool> conditional_nodes_tried;  // conditional_nodes_work, once tried
        bool gating = false;                   // in a gated launch
        uint32_t gate_depth = 0;               // gated device_if's nesting
        Kokkos::View<uint32_t *> step_gates;   // device: each nesting level's gate
        Kokkos::View<rtype *> step_reduce;     // device: [dt_cfl1, requests, outputs written, -wall], local, then reduced
        Kokkos::View<rtype *> step_scalars;    // device: [t, t_target, dt_scales...]
        Kokkos::View<rtype *> step_requests;   // device: this rank's requests in the step's reduction
        Kokkos::View<rtype *, Kokkos::SharedHostPinnedSpace> requests_posted;  // pinned: written by the host any time
        Kokkos::View<step_queue::Loop> step_loop;                                // device
        Kokkos::View<step_queue::Record *, Kokkos::SharedHostPinnedSpace> step_records;  // pinned: one per queued launch
        std::vector<void *> step_events;       // cudaEvent_t, one per record
        Kokkos::View<step_queue::ProgressLocals> progress_device;
        Kokkos::View<double *> progress_values;  // run health: ledger totals, element drift, repairs (rank's values)
        Kokkos::View<double **, Kokkos::LayoutRight, Kokkos::SharedHostPinnedSpace> progress_staging;  // (record, value)
        Kokkos::View<double *> monitor_results;  // columns of every monitor
        Kokkos::View<rtype *> monitor_sums;     // a monitor's reduction
        std::vector<size_t> monitor_offsets;    // first column of each monitor, then their number
        Kokkos::View<uint32_t *> statistics_due;  // the current launch samples [the means, the spectra, the phases, each conditional entry, any]
        Kokkos::View<uint32_t *> monitor_due;   // the current launch computes monitor k
        Kokkos::View<uint32_t *> chemistry_flush;  // [flush now, the current launch flushed]
        std::vector<size_t> staged_probes;       // probes the step graph evaluates
        Kokkos::View<uint32_t *> probe_due;      // of the current launch, per staged probe (see device_step_body)
        std::vector<uint32_t> probe_trigger_vars;  // of each staged probe the step graph reduces, its first trigger variable
        Kokkos::View<Probes::StagedClock *> probe_clocks;  // of the staged probes, on the device
        Kokkos::View<int64_t *> probe_overflow;  // staged moving probe k outgrew its staging (unallocated: none moves)
        Kokkos::View<rtype> step_target;  // next_target_time of all but the staged probes and outputs
        bool staged_time_probes = false;
        bool staged_intervals = false;           // some staged probe reads CI_<average>
        bool staged_outputs = false;             // the step graph stages the [[write_data]] outputs
        bool staged_time_outputs = false;        // some of them by time
        Kokkos::View<OutputClock *> output_clocks;  // of the writers, on the device
        Kokkos::View<uint32_t *> output_due;     // the launch stages writer k's output (n: any, n + 1: a region of the solution)
        Kokkos::View<uint32_t> particle_sort_due;  // the current launch sorts the particles
        Kokkos::View<uint32_t *> output_follows;  // writer k follows the solution (bit 0), projects it (bit 1)
        Kokkos::View<uint32_t *, Kokkos::SharedHostPinnedSpace> output_staged;  // writer k's output is staged, until the host wrote it
        uint64_t n_staged_outputs = 0;           // records whose outputs the host wrote
        PinnedMirrors pinned_mirrors;            // the host mirrors output_arrays_to_host fills
        Kokkos::View<rtype *>::host_mirror_type h_step_control;  // the step controller's slots
        Kokkos::View<rtype *[2]>::host_mirror_type h_char_state;  // the characteristic faces' [p, u_n]
        Kokkos::View<uint32_t *>::host_mirror_type h_char_faces;
        Kokkos::View<Triggers::DeviceState *>::host_mirror_type h_trigger_states;
        Kokkos::View<uint64_t *> monitor_intervals;
        Kokkos::View<double **, Kokkos::LayoutRight, Kokkos::SharedHostPinnedSpace> monitor_staging;  // (record, column)

        // Run control
        bool control_enabled = false;
        bool control_socket = true;              // [run] control_socket
        std::optional<uint64_t> control_file_interval;  // [run] control_file_interval
        uint64_t control_files_polled = 0;       // step / control_file_interval at the last look
        int control_contributed = 0;             // this rank's requests in the last time-step reduction
        int control_reduced = 0;                 // every rank's
        bool checkpoint_requested = false;
        RunEnd control_stop;                     // a request that stopped the run, else empty
        bool wall_time_reached = false;          // on some rank, so on every rank at the same step
        bool end_recorded = false;
        std::string stop_file_note;
        bool checkpoint_file_seen = false;
        std::string endpoint_run_log;  // the run log's path, for the endpoint record
        std::vector<run_control::Command> checkpoint_replies, stop_replies;
        std::unique_ptr<DataWriter> checkpoint_writer;  // restarts on request if no [[write_data]] writes them
        bool publishing = false;
        std::vector<std::pair<std::string, std::string>> monitor_values;
        struct RunHold;
        std::unique_ptr<RunHold> run_hold;  // what lives from start_run to finish_run
        // advance_run's limits, which steps on the device and landing times respect
        uint64_t pause_step = std::numeric_limits<uint64_t>::max();
        rtype pause_time = std::numeric_limits<rtype>::infinity();

        // Divergence: the state at the start of the last step whose state was valid
        bool keep_last_good = true;              // [run] keep_last_good
        State last_good;
        Kokkos::View<rtype *> last_good_T_seed;
        bool last_good_set = false;
        uint64_t last_good_step = 0;
        rtype last_good_t = 0.0;
        double last_good_pending = 0.0;
        bool stepped_past_divergence = false;    // a step graph went on from the invalid state
        std::string divergence_prefix = "divergence_report";  // [output] divergence_report
        std::string run_log_file, report_file;                 // [output] run_log and report
        bool async_output = true;                              // [output] async
        uint32_t io_threads = 1;                               // [output] io_threads
        std::deque<divergence::Sample> progress_history;       // the last progress rows, for the report

        bool distribute = true;
        int halo_layers = 0;
        std::optional<std::vector<int>> block_owners;  // owner of each block cell, during init only
        curved::Surfaces curved_surfaces;               // of the local mesh, during init only
        std::optional<TENO::Carried> carried_tables;    // for the next init_numerics (drop_unread_halo)
        bool keep_unread_halo = false;                  // set_keep_unread_halo
        std::string partitioner;
        /** @brief The cost of a particle's step in cells' steps, measured on CPUs. */
        static constexpr double DEFAULT_PARTICLE_WEIGHT = 0.1;
        double particle_weight = DEFAULT_PARTICLE_WEIGHT;  // [parallel]: partition weight of a starting particle
        bool partition_weighted = false;  // by the particles the run starts with
        bool nccl_exchange = false;  // [parallel] halo_exchange = "nccl"
        Distribution distribution;
        HaloExchange halo;

        int base_halo_layers() const;
        /** @brief A TENO with only the gather_depth of the stencil searches on this mesh (null without TENO, or serial). */
        std::unique_ptr<TENO> stencil_reach();
        /** @brief Whether the halo misses layers that teno's stencil searches (if any), image neighbors or the wall model need; deepens halo_layers to them. */
        bool halo_too_shallow(const TENO * teno);
        /** @brief Mesh, boundaries and options of a TENO before its init(), as this run sets it up. */
        void configure_teno(TENO & teno) const;
        void trim_halo();
        /**
         * @brief Rebuild the local mesh with the owned and received cells only, and set the boundaries and
         *        numerics up on it again, carrying the TENO tables over.
         */
        void drop_unread_halo();
        /** @brief Global ids of the cells whose TENO stencil searches visited the outermost halo layer. */
        std::vector<uint64_t> cut_off_stencils() const;
        /** @brief Rebuilds the mesh on the deeper halo_layers, keeping the TENO tables but those of refit_ids. */
        void deepen_halo_keeping_tables(const std::vector<uint64_t> & refit_ids);
        /**
         * @brief Curved meshes, in drop_unread_halo: the kept cells take the geometry exchange_halo_geometry gave
         *        them, as the trim reorients the faces of the halo's new edge, which curved cell rules sum over.
         */
        void keep_halo_geometry(Mesh & trimmed, const std::vector<int32_t> & new_cell) const;
        uint32_t n_gradient_cells() const;
        void describe_partition_surface();
        void init_rhs_split();
        void init_axisymmetric_weights();
        /** @brief Axisymmetric runs: the r-weighted flux points of the curved faces (flux_normals, h_weights). */
        void revolve_curved_flux_points(const Kokkos::View<rtype **, Kokkos::HostSpace> & h_weights);
        void read_les();
        void init_les();
        /** @brief Exchange points of the modeled walls (after the boundary data). */
        void init_wall_model(const std::vector<int32_t> & face_bc, const std::vector<BoundaryCondition> & bcs);
        /** @brief W of the owned cells, and the reconstruction of the cells independent of the halo on overlap_space. */
        void start_reconstruction(StateView solution);
        /**
         * @brief On comm_space after the default instance's work so far: the halo exchange if asked, then W of the
         *        halo cells and the reconstruction of the cells that read them. calc_rhs joins it.
         */
        void reconstruct_near_partition(const State & state, bool exchange);
        /** @brief Abandon the reconstruction start_reconstruction() began (the state changed). */
        void discard_reconstruction();
        /** @brief calc_dt's exchange, which the first stage reuses; starts that stage's reconstruction where it can. */
        void exchange_for_first_stage(bool overlap = true);
        /** @brief sum over owned cells of u . R_m - |u|^2 / 2 R_rho for R the sum of face_flux over the cell's faces. */
        rtype kinetic_energy_rate() const;
        /** @brief kinetic_energy_rate into *out on the device. */
        void kinetic_energy_rate(rtype * out) const;
        /**
         * @brief Over owned cells, -u . sum_f mean(p) n_f of the interior faces (Jameson's two-point pressure
         *        flux with cell values) plus the kinetic_energy_rate of the boundary faces' face_flux.
         */
        rtype pressure_work_rate() const;
        /** @brief kinetic_energy_budget's rates over the ranks into budget_rates, on the device (capturable). */
        void enqueue_kinetic_energy_budget();
        void allocate_budget();

        template <typename T_riemann_solver>
        ConvectiveFluxFunctor<T_riemann_solver> flux_functor() const;
        CentralStates central_states() const;  // the hybrid flux's cell values where its central part takes them
        MixtureEntropyCells entropy_cells() const;  // two_point = "gouasmi": the cells' thermodynamics, else empty
        Kokkos::View<uint8_t *> central_faces;  // empty: no face takes the cells' values (with "reconstructed")
        template <typename T_riemann_solver>
        void launch_flux_functor(const IndexSet & faces);
        /** @brief The single gas's convective fluxes of faces into face_flux, by the chosen Riemann solver. */
        void launch_convective_flux(const IndexSet & faces);
        /** @brief The mixture's convective fluxes (double flux or not) of rhs_faces, by the chosen Riemann solver. */
        void launch_mixture_convective_flux();
        /** @brief Distributed reconstructions that receive partition faces from their owners (FaceExchange). */
        bool exchanges_partition_faces() const;
        /**
         * @brief Blend the convective face fluxes toward first order where the
         *        update would leave a cell without positive density or pressure
         *        (bound-preserving TENO; see PositivityFluxFunctor).
         */
        void limit_flux_positivity(StateView solution);
        template <typename T_riemann_solver>
        void launch_mixture_flux_functor();
        template <typename T_riemann_solver>
        void launch_double_flux_functor();
        void init_mixture_boundaries(const std::vector<std::array<uint32_t, 2>> & profiled_faces,
                                     std::vector<BoundaryCondition> & bcs);
        /** @brief Write the conditions' bc_Y, bc_thermo and bc_transport_values to the device. */
        void copy_boundary_gas();

        // Reconstructed cells independent of the halo (empty unless split), and the others
        IndexSet early_cells, late_cells;
        // Cells on the block path and their block shapes (empty if none)
        std::string block_path_setting;
        void describe_block_path();
        IndexSet rhs_faces;  // faces of owned cells, whose fluxes are used
        // With exchanges_partition_faces(): the faces of owned cells whose fluxes read no face state of
        // another rank, and those that do (partition faces, transmissive faces with a remote image)
        FaceExchange face_exchange;
        // viscous_gradients = "reconstruction": the halo sides' polynomial gradients at those faces' points
        FaceExchange point_gradient_exchange;
        IndexSet local_faces, partition_faces;
        Kokkos::DefaultExecutionSpace overlap_space;  // runs the early cells while the halo is exchanged
        bool halo_current = false;                     // halo of conservatives filled since its last update
        bool reconstruction_started = false;           // start_reconstruction(conservatives) since its last update
        Kokkos::DefaultExecutionSpace comm_space;      // high priority: exchanges and the work around them

        Input input;
        bool check_only = false;       // within check()
        bool collect_errors = false;   // within check() and read_keys(): see independently
        bool restart_reached = false;  // check(): the setup got to the restart file, so restart_variables() holds
        SetupCache * setup_cache = nullptr;  // mallard session's stages of earlier setups (setup_cache.h), if any
        // With a setup cache, what the checks of the same setup share: the mesh's quality, its view without outlines
        mutable std::optional<MeshQuality> kept_quality;
        mutable std::optional<MeshView> kept_view;
        friend class SetupCache;
        friend class SetupStages;
        struct SetupError {
            std::exception_ptr error;
            std::string element;  // of an array of tables ("write_data[2]"), or empty
        };
        std::vector<SetupError> setup_errors;  // with collect_errors: of the parts run independently
        /** @brief Adds an error of the setup to the report, with the key it is about, completed by its element. */
        void report_setup_error(CheckReport & r, const SetupError & e, const std::string & input_file) const;
        /**
         * @brief Reports the errors of a setup run with collect_errors, which stopped at stopped (or null), and those
         *        of its independent parts, and sets setup_done.
         */
        void report_setup_errors(CheckReport & r, const std::exception_ptr & stopped, const std::string & input_file);
        /** @brief Ends the report of a setup: clears setup_errors, reports the unused keys and the deprecated ones. */
        void report_keys(CheckReport & r, const std::vector<Diagnostic> & unused);
        /** @brief Gives each diagnostic of the report its key (from its text if it has none), line and column. */
        void locate_diagnostics(CheckReport & r, const std::string & input_file) const;
        /**
         * @brief After a setup stopped on errors of independent entries ([[boundaries]], [[write_data]], or zones none
         *        covers), sets up again from original without them (a failed boundary entry, or an uncovered zone, as
         *        a symmetry plane) until a setup ends or stops on another error. Adds the errors and warnings of each
         *        setup to report at their keys in original; returns the keys to report as unused: those the last
         *        setup did not read if it ended, else those unknown to Mallard (unknown_keys), as in the failed entries.
         */
        std::vector<Diagnostic> check_past_errors(CheckReport & report, const Input & original,
                                                  const std::string & input_file);
        bool mesh_read = false;  // the mesh phase of the setup completed
        /** @brief Thrown by stop_if_failed: the errors are in setup_errors. */
        struct SetupStopped : std::runtime_error {
            SetupStopped() : std::runtime_error("the setup stopped at the errors of independent parts") {}
        };
        bool geometry_only = false;  // within check(): set up what the case view draws, no numerics or initial state
        std::function<RestartData(const Mesh &)> state_reader;  // post-processing: the state of output files
        std::function<void(const Mesh &, std::vector<Data> &)> output_data;  // post-processing: fields of its own
        numerics_preset::Resolution preset;
        std::vector<input_upgrade::Finding> deprecated_keys;  // read under their new names

        // Run parameters
        bool use_cfl;
        rtype dt = 0.0;
        rtype dt_cfl1 = 0.0;  // stable time step at CFL 1
        rtype dt_fixed = 0.0;
        rtype cfl;
        rtype t;
        uint64_t step;
        Kokkos::Timer timer;
        uint64_t n_cells_global = 0;

        // Run log
        MeshSetup mesh_setup;
        std::vector<CheckBoundary> boundary_summary;
        std::vector<std::vector<uint32_t>> boundary_entry_faces;  // this rank's faces of each, as boundary_summary
        report::Summary source_summary;
        std::string initial_state;
        double t_wall_setup = 0.0;
        double t_wall_stepping = 0.0;
        double t_wall_checks = 0.0;
        double t_wall_output = 0.0;
        double t_wall_capture = 0.0;  // step graphs' captures, out of t_wall_stepping
        double t_wall_run_start = 0.0;
        double t_stepping_last_check = 0.0;
        double progress_run_start = 0.0;
        uint64_t step_run_start = 0;
        uint64_t step_last_check = 0;
        uint64_t n_progress_rows = 0;
        bool input_from_file = false;  // init(file) has recorded the input's provenance
        bool run_log_on = false;       // the run's records are built: [output] run_log or report is set
        std::string setup_check_json;  // the start record's check, when run_log_on

        // Numerics and physics
        std::shared_ptr<Mesh> mesh;
        std::unique_ptr<region::Regions> used_regions;  // every region the setup used; checks keep it
        CheckInputs check_inputs;
        Euler physics;
        std::vector<std::string> species_names;
        std::shared_ptr<MixtureModel> mixture_model;  // null for a single gas
        Mixture mixture;
        ScalarReconstruction scalar_reconstruction;
        std::vector<std::vector<double>> bc_mass_fractions;  // per boundary condition, empty unless prescribed
        std::vector<std::array<double, 2>> bc_surrogates;    // [gamma, e0] of prescribed states
        std::vector<double> bc_temperatures;                  // T of prescribed states
        BoundaryData boundary_data;
        std::vector<uint8_t> image_reach;  // Halo depth each cell's image neighbors need (make_boundary_data)
        DirichletStates dirichlet_states;
        struct PluginBoundary {
            std::shared_ptr<const mallard::plugin::Boundary> boundary;
            Kokkos::View<int32_t *> rows;          // of BoundaryData::face_state, per face
            Kokkos::View<double *[N_DIM]> x;       // face centers
            Kokkos::View<double *[N_DIM]> normal;  // unit, out of the domain
            Kokkos::View<int32_t *> cells;         // the faces' cells
            Kokkos::View<int32_t *> conditions;    // gas mixtures: the faces' conditions (bc_Y, bc_thermo)
            Kokkos::View<rtype *[N_DIM + 2]> interior;  // W of the faces' cells
            Kokkos::View<rtype **, Kokkos::LayoutRight> interior_Y;  // gas mixtures: Y of the faces' cells
        };
        std::vector<PluginBoundary> plugin_boundaries;
        struct PluginOutput {
            std::string where, type;
            OutputClock clock;
            std::unique_ptr<mallard::plugin::Output> output;
        };
        std::vector<PluginOutput> plugin_outputs;  // [[plugin_outputs]]
        void read_plugin_outputs();
        /** @brief The plugin outputs due at this step, or with last every one (the run's end). */
        void write_plugin_outputs(bool last);
        /**
         * @brief The plugin boundaries' exterior states, from the interior of state s: a single gas's from its
         *        conservatives, a mixture's from W_cells and cell_scalars, which must be s's.
         */
        void apply_plugin_boundaries(const State & s);
        struct AveragePressureOutlet {
            int32_t i_bc;
            Kokkos::View<uint32_t *> faces;   // Faces of owned cells
            Kokkos::View<double *[2]> pA_A;   // Per face: p A, A
            ExactSums sums;                    // of pA_A over the ranks
            std::shared_ptr<const BoundaryFields> fields;  // the target p, a number or an expression of t (in timed_fields)
        };
        std::vector<AveragePressureOutlet> average_pressure_outlets;
        // The numbers of each input boundary, per face where they vary; for mixtures, the composition per input
        // boundary where it depends on t; the faces' own conditions that depend on t, evaluated on the device
        std::vector<BoundaryEntry> boundary_entries;  // by [[boundaries]] entry
        std::vector<std::shared_ptr<BoundaryFields>> boundary_fields;
        std::vector<std::shared_ptr<CompositionPrograms>> boundary_composition;
        std::vector<std::array<uint32_t, 3>> field_faces;  // (input boundary, face, its own condition)
        // Boundary faces with local coordinates (of entries whose expressions read them), during init_boundaries
        std::unordered_map<uint32_t, FacePoint> boundary_points;
        /** @brief Face f's point for boundary expressions: its center and, where computed, its local coordinates. */
        FacePoint boundary_point(uint32_t f) const;
        TimedBoundaryFields timed_fields;
        FaceReconstructionType face_reconstruction_type = FaceReconstructionType::FIRST_ORDER;
        std::unique_ptr<FaceReconstruction> face_reconstruction;
        RiemannSolverType riemann_solver_type;
        rtype low_mach_cutoff = 0.1_r;
        bool polynomial_viscous = false;    // [numerics] viscous_gradients = "reconstruction"
        bool hybrid_flux = false;           // [numerics] convective_flux = "hybrid" (docs/design/les.md, section 4.3)
        rtype hybrid_threshold = 0.65_r;
        rtype hybrid_floor = 0.0;
        rtype hybrid_dilatation_scale = static_cast<rtype>(DEFAULT_DILATATION_SCALE);
        CentralFlux hybrid_central = CentralFlux::RECONSTRUCTED;  // [numerics.hybrid] central
        TwoPointFlux hybrid_two_point = TwoPointFlux::KEEP;       // [numerics.hybrid] two_point
        HybridDissipation hybrid_dissipation = HybridDissipation::RIEMANN;  // [numerics.hybrid] dissipation
        Kokkos::View<rtype *> cell_upwind;  // hybrid flux: upwind fraction of each cell, else empty
        Kokkos::View<rtype *[N_CONSERVATIVE][N_DIM]> sensor_gradients;  // hybrid flux with TENO: (owned cell)
        State sensor_halo;  // its cell_upwind's halo exchange, with a distributed mesh
        bool positivity_limiter = false;         // bound-preserving TENO, planar single gas: limit_flux_positivity
        Kokkos::View<rtype *> positivity_kappa;  // (cell): dt sum_f A_f alpha_f / V
        bool positivity_requested = false;  // [numerics] positivity_limiter = true; unset, bound_preserving decides
        static constexpr rtype POSITIVITY_CFL = 0.5_r;  // kappa_i <= 1 at the step's start (PositivityGeometry)
        std::unique_ptr<TimeIntegrator> time_integrator;
        StepController step_controller;  // [numerics.error_control], else not enabled
        uint64_t n_rejected = 0;         // steps rejected by step_controller in this run

        // Axisymmetric runs (see docs/design/axisymmetric.md)
        bool axisymmetric = false;
        Kokkos::View<rtype *> geometric_source;  // (cell): int (p - tau_thetatheta) dA, the radial momentum source
        Kokkos::View<rtype *> cell_mu;           // (cell): viscosity, viscous single gases

        // Weights of the convective flux points, (face, q): 3D faces, and 2D Gauss
        // weights times the radius in axisymmetric runs; empty for planar 2D runs
        FaceWeights<> flux_weights;
        // Unit normals of the convective flux points, (face, q, dim): curved meshes, else empty.
        // The face reconstruction's, but r-weighted on curved faces of axisymmetric runs
        Kokkos::View<rtype ***> flux_normals;

        // Work arrays
        Kokkos::View<rtype *[N_CONSERVATIVE]> W_cells;
        Kokkos::View<rtype **[2][N_CONSERVATIVE]> face_solution;  // in face_storage
        Kokkos::View<rtype *> face_storage;  // face_solution, and in gas mixtures species_slots too
        // Work memory of the right-hand side's parts that never overlap (allocate_stage_scratch)
        memory::ScratchArena stage_scratch;
        Kokkos::View<rtype *[N_CONSERVATIVE]> face_flux;
        Kokkos::View<rtype *[N_CONSERVATIVE][N_DIM]> viscous_gradients;
        LSQVertexGradientFunctor vertex_gradient;  // viscous_gradient(); without weights if nothing reads it
        Kokkos::View<rtype *> cfl_local;
        Kokkos::View<rtype *>::host_mirror_type h_cfl_local;
        Kokkos::View<rtype *>::host_mirror_type h_teno_sigma;
        std::vector<State> solution_vec;
        std::vector<State> rhs_vec;
        RHSFunction rhs_func;

        // Large-eddy simulation (docs/design/les.md)
        bool les_on = false;
        LES les;
        Kokkos::View<rtype *> les_delta;               // (cell): filter width V^(1/d)
        Kokkos::View<rtype *> les_width;               // (cell): the eddy viscosity's width (les_delta or Scotti's)
        Kokkos::View<rtype *[3]> les_coefficients;     // (cell, [mu_t, lambda_t, mu_t / (Sc_t W)]), empty without LES
        std::shared_ptr<const mallard::plugin::SubgridModel> les_plugin;  // a plugin's les.model
        Kokkos::View<double *> les_operator;           // (cell): les_plugin's operator D(g), empty without it
        void evaluate_les_plugin(uint32_t n);  // les_operator of the first n cells
        // [les] gradients = "reconstruction": the models' velocity gradients (cell, i, j) = d u_i / d x_j
        Kokkos::View<rtype *[N_DIM][N_DIM]> les_velocity_gradients;
        struct ReconstructionGradients {
            Kokkos::View<rtype *[N_CONSERVATIVE][N_DIM]> polynomial;  // (owned cell): of W, by the reconstruction
            Kokkos::View<rtype *[N_CONSERVATIVE][N_DIM]> of_state;    // (owned cell): eddy_viscosity_of_state's
            Kokkos::View<rtype *> troubled;  // (owned cell): TENO's flags, kept from the first stage's early start
            State halo;
        } reconstruction_gradients;
        Kokkos::View<rtype *[3]>::host_mirror_type h_les_coefficients;
        Kokkos::View<rtype *> flamelet_variance;       // gas = "flamelet": (cell) Zvar, mixture.flamelet.variance
        Kokkos::View<rtype *>::host_mirror_type h_flamelet_variance;
        State flamelet_halo;                           // its halo exchange, with a distributed mesh
        bool progress_source = false;                  // gas = "flamelet" with chemistry enabled: the table's OMEGA_C
        bool budget_pass = false;                      // calc_rhs evaluates kinetic_energy_budget (and entropy_budget)
        bool tfles_on = false;                         // [les.combustion]: thickened flame
        ThickenedFlame thickened_flame;
        Kokkos::View<rtype *[3]> tfles_fields;         // (cell, [F, E, Omega])
        Kokkos::View<rtype *[3]>::host_mirror_type h_tfles_fields;
        Kokkos::View<rtype *> chem_time_scale;         // (cell): E / F or kappa, the chemistry's rate multiplier
        Kokkos::View<rtype *>::host_mirror_type h_chem_time_scale;
        bool pasr_on = false;                          // [les.combustion]: partially stirred reactor
        PartiallyStirredReactor pasr;
        Kokkos::View<rtype *[3]> tfles_vorticity;
        Kokkos::View<rtype *[3][N_DIM]> tfles_gradients;
        State tfles_halo;                              // [F, E, Omega] as species, for the halo exchange
        std::array<Kokkos::View<rtype *[3]>, 2> tfles_test;  // dynamic efficiency: [c, |grad c|, .] and their test
                                                             // filter; sensor = "reaction": the sensor's filter passes
        Kokkos::View<rtype *> tfles_test_width2;       // (owned cell): squared width of one test filter pass
        Kokkos::View<double *[4]> tfles_dynamic_terms; // (owned cell): DynamicEfficiencyFunctor's terms
        ExactSums tfles_dynamic_sums;                  // of tfles_dynamic_terms over the ranks
        uint32_t tfles_test_passes = 0;
        State dynamic_halo;                            // [rho, u] as flow, d u_i / d x_j as species, owners' values
        Kokkos::View<double *[2]> dynamic_terms;       // (owned cell, [L:M, M:M] V)
        ExactSums dynamic_sums;                        // of dynamic_terms over the ranks
        Kokkos::View<double *[6]> dynamic_stresses;    // (cell, rho Delta^2 D(g) S^d)
        Kokkos::View<double *> les_state;  // device: [C, <L:M> / <M:M>, TFLES beta] of the dynamic procedures
        /** @brief les_state(k), 0 without LES. */
        double les_value(int k) const;
        // device: [convective, viscous, sgs, pressure work, entropy production, entropy]
        Kokkos::View<rtype *> budget_rates;
        static constexpr size_t N_BUDGET = 5;  // integrals' budget columns
        static constexpr size_t N_ENTROPY = 2;  // integrals' entropy columns
        State budget_rhs;
        Kokkos::View<rtype *> budget_T_seed;

        // Wall-modeled LES (docs/design/wall_model.md)
        bool wall_model_on = false;
        std::vector<WallModelSpec> wall_model_specs;  // by boundary condition (default for unmodeled ones)
        WallModelData wall_model;
        WallModelPoints wall_model_points;

        // Gas mixtures
        ScalarView cell_scalars;                              // (cell, [Y_1 .. Y_Ns, gamma, e0])
        Kokkos::View<rtype **, Kokkos::LayoutRight> cell_epsilon;  // APEC: (cell, k) e_k - R_k T / (gamma - 1)
        Kokkos::View<rtype **, Kokkos::LayoutRight> cell_entropy;  // two_point = "gouasmi": MixtureEntropyCells::data
        Kokkos::View<rtype *[2]> face_central;                     // two_point = "gouasmi": GouasmiSpeciesFunctor's
        Kokkos::View<rtype *> cell_molar_mass;                // TENO: troubled-cell indicator
        bool double_flux = false;
        bool cells_frozen = false;                            // within a double-flux step
        Kokkos::View<rtype *[2]> frozen_thermo;               // (cell, [gamma, e0]) of the step
        Kokkos::View<rtype *> face_energy_1;                  // double flux: energy flux of side 1
        Kokkos::View<rtype *> T_seed;                         // Newton seed of each cell's temperature
        Kokkos::View<rtype *>::host_mirror_type h_T_seed;
        Kokkos::View<rtype **[2][2]> face_thermo;              // (face, q, side, [gamma, e0]), in stage_scratch
        Kokkos::View<rtype **> face_mdot;                     // (face, q), in stage_scratch
        Kokkos::View<rtype ***, Kokkos::LayoutRight> species_slots;  // (face, side, k), in face_storage
        Kokkos::View<rtype *[3]> cell_transport;                     // viscous: (cell, [mu, lambda, nu_eff])
        Kokkos::View<rtype *[3]>::host_mirror_type h_cell_transport;
        // In stage_scratch: cell_diffusion, transport_values and transport_gradients
        Kokkos::View<double **, Kokkos::LayoutRight> cell_diffusion;  // (cell, k): rho D_k W_k / W, then D^T_k (Soret)
        Kokkos::View<double **, Kokkos::LayoutRight>::host_mirror_type h_cell_diffusion;
        Kokkos::View<rtype **, Kokkos::LayoutRight> transport_values;      // (cell, [u, T, X_1 .. X_Ns])
        Kokkos::View<rtype ***, Kokkos::LayoutRight> transport_gradients;  // (cell, variable, dimension)
        Kokkos::View<rtype **, Kokkos::LayoutRight> bc_transport_values;   // (condition, [T, X]) of inlet_state
        Kokkos::View<rtype **, Kokkos::LayoutRight, Kokkos::HostSpace> h_D;  // output: D_k, then D^T_k (Soret)
        Kokkos::View<rtype **, Kokkos::LayoutRight, Kokkos::HostSpace> h_Y, h_X;  // output, when read

        // Chemistry (Strang splitting around each flow step)
        bool reacting = false;
        chemistry::ReactorOptions chemistry_options;
        double T_frozen = 0.0;
        chemistry::KineticsTable<> kinetics;
        Kokkos::View<rtype *> chem_h;     // last chemistry sub-step of each cell (restart: CHEM_H)
        Kokkos::View<rtype *>::host_mirror_type h_chem_h;
        Kokkos::View<rtype *> chem_cost;  // chemistry sub-steps of each cell in the last step
        Kokkos::View<rtype *>::host_mirror_type h_chem_cost;
        Kokkos::View<rtype *> hrr;        // heat release rate, for output
        Kokkos::View<rtype *>::host_mirror_type h_hrr;
        Kokkos::View<rtype **, Kokkos::LayoutRight> production;  // W_k omega_k, for output
        Kokkos::View<rtype **, Kokkos::LayoutRight>::host_mirror_type h_production;
        uint32_t chemistry_lanes = 0;     // vector lanes per cell, 0: automatic
        bool chemistry_explicit_step = false;
        CellChemistry cell_chemistry;
        double t_wall_chemistry = 0.0;    // this rank's
        Kokkos::View<int64_t *> chem_failures;  // [failed cells of every call so far], reduced over the ranks
        Kokkos::View<double> chem_dt;           // the chemistry call's time, on the device
        // [chemistry_pending at the step's start (in), failed cells so far over the ranks (out)]
        Kokkos::View<double *, Kokkos::SharedHostPinnedSpace> chem_io;
        uint64_t chem_failures_seen = 0;
        bool simpler_half_step = false;         // inside a captured step: stage times of SIMPLER's transport half step
        double chemistry_started = 0.0;         // timer.seconds() at the start of a step's chemistry call (no CUDA)
        bool chemistry_load_balance = false;
        bool fuse_chemistry = false;      // run(): fuse consecutive half steps
        bool simpler = false;             // SIMPLER balanced splitting instead of Strang
        State transport_rate;             // SIMPLER: -c = T(U^n), the transport tendency at the step's start
        bool defer_chemistry = false;     // take_step leaves its last half step pending
        double chemistry_pending = 0.0;   // chemistry time not yet applied to the state
        // flush_chemistry: the state before the pending half step, while output reads the state after it
        bool chemistry_flushed = false;
        State unflushed;
        Kokkos::View<rtype *> unflushed_T_seed, unflushed_chem_h, unflushed_chem_cost;
        // Their host mirrors, which swap_unflushed exchanges with the state's while the mirrors hold them
        StateView::host_mirror_type h_unflushed;
        SpeciesView::host_mirror_type h_unflushed_species;
        Kokkos::View<rtype *>::host_mirror_type h_unflushed_T_seed, h_unflushed_chem_h;
        bool mirrors_unflushed = false;

        // Optically thin radiation ([radiation])
        bool radiating = false;
        chemistry::OpticallyThinRadiation radiation;
        Kokkos::View<rtype *, Kokkos::HostSpace> h_qrad;  // output: radiative loss [W/m^3]
        Kokkos::View<rtype **, Kokkos::LayoutRight> source_values;  // output: (cell, SOURCE_*)
        Kokkos::View<rtype **, Kokkos::LayoutRight>::host_mirror_type h_source_values;
        Kokkos::View<rtype **, Kokkos::LayoutRight> particle_fields;  // output: (cell, PARTICLE_*)
        Kokkos::View<rtype **, Kokkos::LayoutRight>::host_mirror_type h_particle_fields;
        Kokkos::View<rtype> host_output_time;  // output_time() outside step graphs
        // Output: the mesh and stencil fields [[write_data]] asks for, constant over the run
        std::vector<std::string> mesh_field_names;
        Kokkos::View<rtype **, Kokkos::LayoutRight, Kokkos::HostSpace> h_mesh_fields;  // (cell, field)

        // Source terms
        bool has_gravity = false;
        rtype gravity[N_DIM] = {};
        RotatingFrame frame;  // [frame]: the equations of the velocity relative to it
        FrameMoments frame_moments;  // off unless TENO reconstructs the conservative variables
        std::unique_ptr<sources::SourceTerms> source_terms;
        Kokkos::View<rtype> stage_time;  // device: the time of the stage being evaluated
        bool recording_step = false;     // inside the capture of a step graph
        bool hold_mass_flow = false;
        double mass_flow_target = 0.0;      // volume average of rho u along the direction
        rtype mass_flow_direction[N_DIM] = {};
        double domain_volume = 0.0;
        double mass_flow_unit = 0.0;                // 2^b of the exact sums
        Kokkos::View<double *[2]> mass_flow_terms;  // device, per owned cell
        Kokkos::View<double *> mass_flow_largest;   // device: the largest |term| of each column
        Kokkos::View<int64_t *> mass_flow_sums;     // device: in units of 2^-b of the largest
        Kokkos::View<double *> mass_flow_totals;    // device: [sum of rho u . e V, of the RHS along e, the force]

        // Sponge layers: owned cells of positive total strength sum_i sigma_i,
        // and sum_i sigma_i U_ref,i of the conservatives, then the partial densities
        Kokkos::View<uint32_t *> sponge_cells;
        Kokkos::View<rtype *> sponge_strength;
        Kokkos::View<rtype **, Kokkos::LayoutRight> sponge_target;
        rtype sponge_dt_max = std::numeric_limits<rtype>::infinity();  // 1 / max strength
        struct MovingSponge {
            std::shared_ptr<const region::MovingFractions> fractions;
            Kokkos::View<rtype *> strength;                        // per owned cell, inside the region
            Kokkos::View<rtype **, Kokkos::LayoutRight> target;    // strength times the target state
        };
        std::vector<MovingSponge> moving_sponges;

        bool characteristic_transverse = false;  // Some characteristic boundary has transverse terms
        rtype t_characteristic = -1.0;           // Time the incoming waves were last advanced from
        Kokkos::View<rtype> characteristic_time;  // device: t + dt, the time of the inlet targets at the step end
        bool characteristic_state_set = false;   // char_state holds the faces' state (from a step or a restart)
        Kokkos::View<rtype *[2]> characteristic_start;  // error control: char_state at the step's start
        // Synthetic turbulence and precursor planes of inlets, and the time of the targets in char_target
        std::vector<std::unique_ptr<InflowGenerator>> inflows;
        // Velocities of inlet_state with nscbc depending on t
        TimedInletTargets timed_inlets;
        rtype t_inflow = -1.0;

        // Checks
        uint32_t check_interval;
        bool check_nan;
        Kokkos::View<int64_t *> n_nonfinite;  // check_fields: [values that are not finite], over the ranks

        // Outputs
        std::vector<Data> data;
        std::vector<std::unique_ptr<DataWriter>> data_writers;
        std::vector<int32_t> writer_particles;  // (writer): its particle snapshot, or -1
        LagrangeView lagrange_view;  // the snapshots' high-order view, filled by high_order_output
        HighOrderOutput high_order_output;
        ScalarPointValues species_points;  // mixtures: mass fractions at the C0 output's points
        NodeValues node_values;  // the snapshots' C0 projection (continuity = "C0"), filled by probes
        std::vector<ForceMonitor> force_monitors;
        IntegralMonitor integral_monitor;
        Statistics statistics;
        Probes probes;
        Triggers triggers;
        Kokkos::View<double *> trigger_vars;                   // the triggers' variables at the device's step
        Kokkos::View<Triggers::DeviceState *> trigger_states;  // between firings
        Kokkos::View<TriggerSource *> trigger_sources;
        kexpr::ProgramTable<> trigger_conditions;
        bool triggers_evaluated_by_host = true;  // since the device's states were last pushed or pulled
        Convergence convergence;
        Kokkos::View<ConvergenceSource *> convergence_sources;  // of the signals, for the step graph
        Kokkos::View<uint32_t> convergence_due;                 // the current launch adds samples
        RunEnd trigger_stop;  // a trigger that stopped the run, else empty
        HealthState run_health;
};

#endif // SOLVER_H
