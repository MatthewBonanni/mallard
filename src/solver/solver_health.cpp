/**
 * @file solver_health.cpp
 * @brief Run health diagnostics of the solver: set up at init, collected at
 *        progress reports, and the end-of-run summary.
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 */

#include "solver.h"
#include "gated.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <ctime>
#include <limits>

#include <Kokkos_Core.hpp>

#include "comm.h"
#include "diagnostic_code.h"
#include "health_events.h"
#include "json.h"
#include "log.h"
#include "mechanism.h"
#include "run_log.h"

namespace {

enum Margin { RHO = 0, P = 1, TEMPERATURE = 2, MASS_FRACTION = 3, N_MARGINS = 4 };

/** @brief Minima of rho, p, T and the mass fractions with their cells, and the volume integrals of rho and p. */
struct MarginsFunctor {
    Euler physics;
    Mixture gas;
    bool mixture;
    StateView U;
    SpeciesView rhoY;
    Kokkos::View<rtype *> T_seed;
    Kokkos::View<rtype *> volume;
    StateView U_start;  // the state at the step's start, for the residuals; empty: none

    using value_type = step_queue::Margins;

    KOKKOS_INLINE_FUNCTION void init(value_type & m) const {
        for (int i = 0; i < N_MARGINS; i++) {
            m.v[i] = Kokkos::Experimental::finite_max_v<double>;
            m.at[i] = -1;
        }
        for (int i = 0; i < value_type::N_SUMS; i++) m.sum[i] = 0.0;
    }

    KOKKOS_INLINE_FUNCTION void join(value_type & dst, const value_type & src) const {
        for (int i = 0; i < N_MARGINS; i++) {
            if (src.v[i] < dst.v[i] || (src.v[i] == dst.v[i] && src.at[i] >= 0 && src.at[i] < dst.at[i])) {
                dst.v[i] = src.v[i];
                dst.at[i] = src.at[i];
            }
        }
        for (int i = 0; i < value_type::N_SUMS; i++) dst.sum[i] += src.sum[i];
    }

    KOKKOS_INLINE_FUNCTION void take(value_type & m, const int i, const double v, const int64_t at) const {
        if (v < m.v[i]) {
            m.v[i] = v;
            m.at[i] = at;
        }
    }

    KOKKOS_INLINE_FUNCTION void operator()(const uint32_t c, value_type & m) const {
        rtype cons[N_CONSERVATIVE], W[N_CONSERVATIVE];
        FOR_I_CONSERVATIVE cons[i] = U(c, i);
        double T;
        if (mixture) {
            rtype gamma, e0, T_c;
            gas.cell_state(cons, cell_species(rhoY, c), T_seed(c), gas.flamelet.cell_variance(c), W, gamma, e0, T_c);
            T = static_cast<double>(T_c);
            for (uint32_t k = 0; k < gas.n_species; k++) {
                take(m, MASS_FRACTION, static_cast<double>(rhoY(c, k) / W[0]), int64_t(c) * gas.n_species + k);
            }
        } else {
            physics.compute_W_from_conservatives(W, cons);
            T = static_cast<double>(W[N_DIM + 1] / (W[0] * physics.R));
        }
        take(m, RHO, static_cast<double>(W[0]), c);
        take(m, P, static_cast<double>(W[N_DIM + 1]), c);
        take(m, TEMPERATURE, T, c);
        const double V = static_cast<double>(volume(c));
        m.sum[0] += V * static_cast<double>(W[0]);
        m.sum[1] += V * static_cast<double>(W[N_DIM + 1]);
        m.sum[2] += V;
        if (U_start.extent(0) == 0) return;
        double change[3] = {0.0, 0.0, 0.0}, scale[3] = {0.0, 0.0, 0.0};
        const double d_rho = static_cast<double>(cons[0] - U_start(c, 0));
        const double d_E = static_cast<double>(cons[N_DIM + 1] - U_start(c, N_DIM + 1));
        change[0] = d_rho * d_rho;
        change[2] = d_E * d_E;
        double momentum2 = 0.0;
        for (int d = 1; d <= N_DIM; d++) {
            const double d_m = static_cast<double>(cons[d] - U_start(c, d));
            change[1] += d_m * d_m;
            momentum2 += static_cast<double>(cons[d]) * static_cast<double>(cons[d]);
        }
        const double rho = static_cast<double>(cons[0]), rho_E = static_cast<double>(cons[N_DIM + 1]);
        scale[0] = rho * rho;
        scale[1] = momentum2 + 2.0 * rho * rho_E;
        scale[2] = rho_E * rho_E;
        for (int i = 0; i < 3; i++) {
            m.sum[3 + i] += V * change[i];
            m.sum[6 + i] += V * scale[i];
        }
    }
};

/** @brief Over owned cells: TENO-troubled cells, cells the MUSCL limiter cuts, the sum of upwind fractions. */
struct ActivityFunctor {
    Kokkos::View<rtype *> sigma;
    rtype sigma_threshold;
    Kokkos::View<rtype *[N_CONSERVATIVE]> limiters;
    Kokkos::View<rtype *> upwind;

    using value_type = step_queue::Activity;

    KOKKOS_INLINE_FUNCTION void init(value_type & a) const {
        for (int i = 0; i < 3; i++) a.v[i] = 0.0;
    }

    KOKKOS_INLINE_FUNCTION void join(value_type & dst, const value_type & src) const {
        for (int i = 0; i < 3; i++) dst.v[i] += src.v[i];
    }

    KOKKOS_INLINE_FUNCTION void operator()(const uint32_t c, value_type & a) const {
        if (sigma.extent(0) > 0 && sigma(c) >= sigma_threshold) a.v[0] += 1.0;
        if (limiters.extent(0) > 0) {
            rtype phi = 1.0_r;
            FOR_I_CONSERVATIVE phi = Kokkos::fmin(phi, limiters(c, i));
            if (phi < rtype(health::LIMITED_BELOW)) a.v[1] += 1.0;
        }
        if (upwind.extent(0) > 0) a.v[2] += static_cast<double>(upwind(c));
    }
};

} // namespace

void Solver::init_health() {
    run_health.on = find_value_or<bool>(input, "output", "health", true);
    run_health.margins_run.clear();
    run_health.warned.clear();
    run_health.last = health::Report{};
    run_health.ledger.off("[output] health = false");
    run_health.repairs = RepairAudit();
    run_health.clip_site = run_health.reset_site = HealthState::NONE;
    run_health.heartbeat_interval =
        std::max(0.0, static_cast<double>(find_real_or(input, "output", "heartbeat_interval", dim::time, 60.0)));
    run_health.steady_residual = 0.0;
    if (contains_optional(input, "output") && input.at("output").contains("steady_residual")) {
        const Input & output = input.at("output");
        run_health.steady_residual = find_value<double>(output, "steady_residual");
        if (!(run_health.steady_residual > 0.0)) {
            throw InputError({.key = "output.steady_residual",
                              .line = line_of(output, "steady_residual"),
                              .message = "must be positive",
                              .fix = "Give the residual at which the run counts as steady, e.g. 1e-8"});
        }
        if (!run_health.on) {
            throw InputError({.key = "output.steady_residual",
                              .line = line_of(output, "steady_residual"),
                              .message = "needs the run health diagnostics, which [output] health = false turns off",
                              .fix = "Remove health = false, or steady_residual"});
        }
        run_health.stall_steps = find_value_or<uint64_t>(input, "output", "stall_steps", 10000);
        if (run_health.stall_steps == 0) {
            throw InputError({.key = "output.stall_steps",
                              .line = line_of(output, "stall_steps"),
                              .message = "must be positive",
                              .fix = "Give the steps the residual has to halve in, e.g. 10000 (the default)"});
        }
    }
    if (!run_health.on) return;
    const uint32_t n_species = static_cast<uint32_t>(species_names.size());

    // Element mass per unit species mass
    std::vector<std::string> element_names;
    Kokkos::View<double **> elements;
    if (is_mixture()) {
        const chemistry::Mechanism & mech = mixture_model->mechanism();
        element_names = mech.elements;
        elements = Kokkos::View<double **>("ledger_elements", element_names.size(), n_species);
        auto h = Kokkos::create_mirror_view(elements);
        for (size_t e = 0; e < element_names.size(); e++) {
            const double weight = chemistry::atomic_weight(element_names[e]);
            for (uint32_t k = 0; k < n_species; k++) {
                double atoms = 0.0;
                for (const auto & [symbol, n] : mech.species[k].composition) {
                    if (symbol == element_names[e]) atoms += n;
                }
                h(e, k) = atoms * weight / mech.species[k].molecular_weight;
            }
        }
        Kokkos::deep_copy(elements, h);
    }

    // Repair sites
    if (reacting) {
        std::vector<std::string> names;
        for (const auto & name : species_names) names.push_back("species_" + name);
        run_health.clip_site = run_health.repairs.add_site("composition_clip", names, mesh->n_cells);
        const auto h_elements = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), elements);
        run_health.repairs.set_derive(run_health.clip_site, [h_elements, element_names](const std::vector<double> & dm) {
            std::vector<std::pair<std::string, double>> out;
            for (size_t e = 0; e < element_names.size(); e++) {
                double m = 0.0;
                for (size_t k = 0; k < dm.size(); k++) m += h_elements(e, k) * dm[k];
                out.emplace_back("element_" + element_names[e], m);
            }
            return out;
        });
        run_health.clip_flags = Kokkos::View<uint8_t *>("clip_flags", mesh->n_cells);
        cell_chemistry.audit(run_health.repairs.recorder(run_health.clip_site), mesh->cell_measure,
                             run_health.clip_flags);
    }
    if (double_flux) {
        run_health.reset_site = run_health.repairs.add_site("energy_reset", {"energy"}, mesh->n_cells);
        run_health.reset_sums = Kokkos::View<double *>("reset_energy_sums", 2);
    }

    // The ledger: boundary faces of owned cells, and the components it cannot close
    const uint32_t n_owned = mesh->n_owned();
    const auto face_bc = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), boundary_data.face_bc);
    const auto bcs = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), boundary_data.bcs);
    std::vector<uint32_t> list;
    bool permeable = false;
    for (uint32_t f = 0; f < mesh->n_faces; f++) {
        const int32_t c0 = mesh->h_cells_of_face(f, 0), c1 = mesh->h_cells_of_face(f, 1);
        if (c1 >= 0 || c0 < 0 || static_cast<uint32_t>(c0) >= n_owned) continue;
        list.push_back(f);
        const BoundaryCondition & bc = bcs(face_bc(f));
        if (!bc.is_wall() && bc.type != BoundaryType::SYMMETRY) permeable = true;
    }
    permeable = comm::allreduce(static_cast<uint32_t>(permeable), comm::Op::MAX) > 0;
    const bool has_boundary = comm::allreduce(static_cast<uint64_t>(list.size()), comm::Op::SUM) > 0;
    Kokkos::View<uint32_t *> faces("ledger_faces", list.size());
    Kokkos::deep_copy(faces, Kokkos::View<uint32_t *, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(list.data(), list.size()));
    ConservationLedger & ledger = run_health.ledger;
    ledger.init(ConservationLedger::stage_weights(*time_integrator), faces, mesh->cell_measure, n_owned, elements,
                element_names);
    if (simpler) {
        ledger.off("chemistry.coupling = \"simpler\" (the transport tendency moves between the substeps)");
        return;
    }
    constexpr uint32_t ENERGY = N_DIM + 1;
    if (is_mixture() && has_boundary) {
        for (uint32_t i = 1; i <= ENERGY; i++) ledger.uncheck(i, "boundary transfers of gas mixtures are not evaluated");
        if (permeable) {
            for (uint32_t i = 0; i < ledger.n_components(); i++) {
                if (i == 0 || i > ENERGY) ledger.uncheck(i, "boundary transfers of gas mixtures are not evaluated");
            }
        }
    }
    if (double_flux) ledger.uncheck(ENERGY, "double flux does not conserve energy (its reset is a repair)");
    if (radiating) ledger.uncheck(ENERGY, "the radiative loss is not re-evaluated");
    if (axisymmetric) ledger.uncheck(2, "the hoop stress source of axisymmetric runs is not re-evaluated");
    if (particles && particles->droplets() && particles->two_way()) {
        for (uint32_t i = 0; i < ledger.n_components(); i++) {
            if (i == 0 || i > ENERGY) ledger.uncheck(i, "evaporating droplets add vapor the ledger does not count");
        }
        for (uint32_t i = 0; i <= ENERGY; i++) {
            ledger.uncheck(i, "droplets removed at the minimum diameter give the gas their remains outside the stages");
        }
    }
    if (particles && particles->volume_filtered()) {
        for (uint32_t i = 0; i <= ENERGY; i++) {
            ledger.uncheck(i, "volume-filtered particles: the gas conserves alpha U, not the U the ledger totals");
        }
    }
    if (mesh->is_rotational()) {
        for (uint32_t i = 1; i <= N_DIM; i++) ledger.uncheck(i, "rotational periodicity turns momentum across the periodic faces");
    }
    if (comm::allreduce(static_cast<uint32_t>(sponge_cells.extent(0)), comm::Op::MAX) > 0) {
        for (uint32_t i = N_CONSERVATIVE; i < ledger.n_components(); i++) {
            ledger.uncheck(i, "the sponges' species sources are not re-evaluated");
        }
    }
}

void Solver::health_reductions() {
    using Memory = Kokkos::DefaultExecutionSpace::memory_space;
    step_queue::ProgressLocals * const out = progress_device.data();
    const uint32_t n_owned = mesh->n_owned();
    gated::parallel_reduce("health_margins", Kokkos::RangePolicy<>(0, n_owned),
                            MarginsFunctor{physics, mixture, is_mixture(), conservatives, species, T_seed,
                                           mesh->cell_measure, last_good.flow},
                            Kokkos::View<step_queue::Margins, Memory>(&out->margins));
    auto * teno = dynamic_cast<TENO *>(face_reconstruction.get());
    auto * muscl = dynamic_cast<MUSCL *>(face_reconstruction.get());
    const bool limiting = muscl && muscl->limiter != LimiterType::NONE;
    if (teno || limiting || hybrid_flux) {
        gated::parallel_reduce("health_activity", n_owned,
                                ActivityFunctor{teno ? teno->troubled : Kokkos::View<rtype *>(),
                                                teno ? teno->sigma_threshold : rtype(0),
                                                limiting ? muscl->limiters : Kokkos::View<rtype *[N_CONSERVATIVE]>(),
                                                hybrid_flux ? cell_upwind : Kokkos::View<rtype *>()},
                                Kokkos::View<step_queue::Activity, Memory>(&out->activity));
    }
    const ConservationLedger & ledger = run_health.ledger;
    if (progress_values.extent(0) != n_progress_values()) {
        progress_values = Kokkos::View<double *>("step_progress_values", n_progress_values());
    }
    const auto part = [&](const size_t first, const size_t n) {
        return Kokkos::View<double *>(progress_values.data() + first, n);
    };
    const uint32_t n_totals = ledger.n_totals(), n_drift = ledger.n_drift();
    ledger.local_totals(conservatives, species, part(0, n_totals));
    ledger.local_drift(part(n_totals, n_drift));
    run_health.repairs.local_values(mesh->n_owned(), part(n_totals + n_drift, run_health.repairs.n_values()));
    if (const Kokkos::View<double *> sums = ledger.run_sums(); sums.is_allocated()) {
        const Kokkos::View<step_queue::ProgressLocals> p = progress_device;
        gated::parallel_for("progress_run_sums", sums.extent(0), KOKKOS_LAMBDA(const size_t i) {
            p().run_sum[i] = sums(i);
        });
    }
}

uint32_t Solver::n_progress_values() const {
    if (!run_health.on) return 0;
    return run_health.ledger.n_totals() + run_health.ledger.n_drift() + run_health.repairs.n_values();
}

void Solver::report_health() {
    std::vector<double> values;
    const step_queue::ProgressLocals locals = progress_locals(values);
    report_health(locals, values);
}

void Solver::report_health(const step_queue::ProgressLocals & locals, const std::vector<double> & rank_values) {
    health::Report & report = run_health.last;
    report = health::Report{};
    const uint32_t n_owned = mesh->n_owned();
    const uint32_t n_species = static_cast<uint32_t>(species_names.size());

    // Admissibility margins, with the cell and step of each minimum
    const step_queue::Margins & m = locals.margins;
    std::vector<double> local;
    for (int i = 0; i < N_MARGINS; i++) {
        local.push_back(m.at[i] >= 0 ? m.v[i] : std::numeric_limits<double>::infinity());
        const int64_t cell = i == MASS_FRACTION && n_species > 0 ? m.at[i] / int64_t(n_species) : m.at[i];
        for (int d = 0; d < 3; d++) {
            local.push_back(cell >= 0 && d < N_DIM ? double(mesh->h_cell_coords(static_cast<uint32_t>(cell), d)) : 0.0);
        }
        local.push_back(i == MASS_FRACTION && n_species > 0 && m.at[i] >= 0 ? double(m.at[i] % int64_t(n_species)) : -1.0);
    }
    const std::vector<double> all = comm::allgatherv(local);
    std::array<double, step_queue::Margins::N_SUMS> local_sums;
    std::copy(m.sum, m.sum + local_sums.size(), local_sums.begin());
    const auto sums = comm::allreduce(local_sums, comm::Op::SUM);
    static const char * MARGIN_NAMES[] = {"rho", "p", "T", "Y"};
    const size_t stride = 5 * N_MARGINS;
    for (int i = 0; i < N_MARGINS; i++) {
        if (i == MASS_FRACTION && n_species == 0) continue;
        health::Extremum e;
        e.name = MARGIN_NAMES[i];
        e.step = step;
        for (size_t r = 0; r < all.size() / stride; r++) {
            const double * v = &all[r * stride + 5 * size_t(i)];
            if (std::isfinite(v[0]) && (!e.valid || v[0] < e.value)) {
                e.valid = true;
                e.value = v[0];
                e.x = {v[1], v[2], v[3]};
                if (i == MASS_FRACTION) e.name = "Y_" + species_names[static_cast<size_t>(v[4])];
            }
        }
        if (i == MASS_FRACTION) e.name = e.valid ? e.name : "Y";
        report.margins.push_back(e);
    }
    if (run_health.margins_run.size() != report.margins.size()) run_health.margins_run = report.margins;
    for (size_t i = 0; i < report.margins.size(); i++) {
        const health::Extremum & e = report.margins[i];
        if (e.valid && (!run_health.margins_run[i].valid || e.value < run_health.margins_run[i].value)) {
            run_health.margins_run[i] = e;
        }
    }
    report.margins_run = run_health.margins_run;
    const double mean_rho = sums[2] > 0.0 ? sums[0] / sums[2] : 0.0, mean_p = sums[2] > 0.0 ? sums[1] / sums[2] : 0.0;
    // The state's change over the step that ended here, from its start (last_good)
    if (last_good.flow.is_allocated() && last_good_set && last_good_step + 1 == step) {
        static const char * RESIDUAL_NAMES[] = {"rho", "momentum", "energy"};
        for (size_t i = 0; i < 3; i++) {
            report.residuals.emplace_back(RESIDUAL_NAMES[i],
                                          sums[6 + i] > 0.0 ? std::sqrt(sums[3 + i] / sums[6 + i]) : 0.0);
        }
    }
    auto warn = [&](const char * code, const std::string & kind, const std::string & message) {
        if (!run_health.warned.insert(kind).second) return;
        logging::warning(code, message,
                         {{"step", std::to_string(step)}, {"t", json::number(static_cast<double>(t))}});
    };
    for (const auto & e : report.margins) {
        if (!e.valid) continue;
        const std::string at = logging::format(" at step %llu, x = (%.4g, %.4g, %.4g)", static_cast<unsigned long long>(step),
                                               e.x[0], e.x[1], e.x[2]);
        if (e.name == "rho" && e.value < 1e-3 * mean_rho) {
            warn(diagnostic_code::HEALTH_MARGIN, "rho", logging::format("density %.3g is below 1e-3 of its mean", e.value) + at);
        } else if (e.name == "p" && e.value < 1e-3 * mean_p) {
            warn(diagnostic_code::HEALTH_MARGIN, "p", logging::format("pressure %.3g is below 1e-3 of its mean", e.value) + at);
        } else if (e.name.rfind("Y", 0) == 0 && e.value < -1e-6) {
            warn(diagnostic_code::HEALTH_MARGIN, "Y", logging::format("mass fraction %s = %.3g is negative", e.name.c_str(), e.value) + at);
        }
    }

    // Numerics activity per rank
    auto * teno = dynamic_cast<TENO *>(face_reconstruction.get());
    auto * muscl = dynamic_cast<MUSCL *>(face_reconstruction.get());
    const bool limiting = muscl && muscl->limiter != LimiterType::NONE;
    if (teno || limiting || hybrid_flux) {
        const double troubled = locals.activity.v[0], limited = locals.activity.v[1], upwinded = locals.activity.v[2];
        std::vector<std::string> names;
        std::vector<double> values, weights;
        const double n = std::max(1.0, double(n_owned));
        auto add = [&](const char * name, double v) {
            names.push_back(name);
            values.push_back(v / n);
            weights.push_back(double(n_owned));
        };
        if (teno) add("troubled_cells", troubled);
        if (limiting) add("limited_cells", limited);
        if (hybrid_flux) add("upwind_fraction", upwinded);
        report.activity = health::spread(names, values, weights);
    }

    // Chemistry over the interval
    if (reacting) {
        const std::array<uint64_t, 2> local_substeps = {locals.chemistry.substeps[0], locals.chemistry.substeps[1]};
        const auto substeps = comm::allreduce(local_substeps, comm::Op::SUM);
        const double interval = t_wall_chemistry - run_health.chemistry_wall_last;
        const double wall = comm::allreduce(interval, comm::Op::MAX);
        const double mean = comm::allreduce(interval, comm::Op::SUM) / comm::size();
        report.chemistry = {{"substeps", double(substeps[0] - run_health.substeps_last[0])},
                            {"rejected_substeps", double(substeps[1] - run_health.substeps_last[1])},
                            {"failures", 0.0},
                            {"reacting_cells", double(comm::allreduce(locals.chemistry.last_active, comm::Op::SUM)) /
                                                   double(std::max<uint64_t>(n_cells_global, 1))},
                            {"wall", wall}};
        report.chemistry.emplace_back("imbalance", mean > 0.0 ? wall / mean : 1.0);
        run_health.substeps_last = substeps;
        run_health.chemistry_wall_last = t_wall_chemistry;
    }

    // Timing: output per step since the previous report
    const uint64_t steps = step - run_health.step_last;
    if (steps > 0) {
        double writing = 0.0;
        for (const auto & writer : data_writers) writing += writer->writing_seconds();
        const std::vector<double> io = {(t_wall_output - run_health.output_last) / double(steps),
                                        (writing - run_health.writing_last) / double(steps)};
        for (const auto & s : health::spread({"output_sync", "output_async"}, io, {1.0, 1.0})) report.timing.push_back(s);
        if (probes.any_solution()) {
            // Regions defined by the solution, placed for the probes (part of output_sync)
            const std::vector<double> placing = {(probes.region_seconds() - run_health.regions_last) / double(steps)};
            for (const auto & s : health::spread({"regions"}, placing, {1.0})) report.timing.push_back(s);
            run_health.regions_last = probes.region_seconds();
        }
        run_health.output_last = t_wall_output;
        run_health.writing_last = writing;
    }
    run_health.step_last = step;

    // Repairs and the ledger
    ConservationLedger & ledger = run_health.ledger;
    const double * const drift = rank_values.data() + ledger.n_totals();
    run_health.repairs.report(drift + ledger.n_drift(), report.repairs, report.repairs_run);
    std::vector<double> repaired(ledger.n_components(), 0.0);
    for (const auto & r : report.repairs_run) {
        for (const auto & [name, value] : r.change) {
            const auto & names = ledger.names();
            const auto it = std::find(names.begin(), names.end(), name);
            if (it != names.end()) repaired[static_cast<size_t>(it - names.begin())] += value;
        }
    }
    const std::vector<double> run_sum(locals.run_sum, locals.run_sum + 2 * N_CONSERVATIVE);
    ledger.report(std::vector<double>(rank_values.begin(), rank_values.begin() + ledger.n_totals()), run_sum, repaired,
                  report.balance, report.balance_run);
    report.element_drift = ledger.element_drift(chemistry_load_balance && is_distributed(), drift);
    for (const auto & b : report.balance_run) {
        if (b.checked && std::fabs(b.relative()) > 1e5 * double(std::numeric_limits<rtype>::epsilon())) {
            warn(diagnostic_code::HEALTH_LEDGER, "balance_" + b.name, logging::format("the %s balance has an unexplained relative change of %.2e",
                                                      b.name.c_str(), b.relative()) + logging::format(" at step %llu",
                                                      static_cast<unsigned long long>(step)));
        }
    }
}

void Solver::start_health_events() {
    health_events::Settings settings;
    const TimeIntegratorType type = time_integrator->get_type();
    settings.integrator = TIME_INTEGRATOR_NAMES.at(type);
    settings.cfl_limit = cfl_limit(type);
    settings.cfl_above_limit = use_cfl && static_cast<double>(cfl) > settings.cfl_limit;
    settings.dt_follows_cfl = use_cfl;
    settings.steady_residual = run_health.steady_residual;
    settings.stall_steps = run_health.stall_steps;
    const double wall = timer.seconds();
    if (const double end = health_events::job_end_from_environment(); end > 0.0) {
        settings.job_end = std::max(end - static_cast<double>(std::time(nullptr)) + wall, 1e-3);
    }
    run_health.events = health_events::Monitor(std::move(settings), step, n_rejected);
    run_health.heartbeat_next = wall + run_health.heartbeat_interval;
    run_health.heartbeat_step = step;
}

namespace {

void emit(const std::vector<health_events::Finding> & found) {
    for (const health_events::Finding & f : found) {
        if (f.code) {
            logging::warning(f.code, f.message,
                             {{"step", std::to_string(f.step)}, {"t", json::number(f.t)}, {"values", f.values}});
        } else {
            logging::event(f.step, f.t, f.kind, f.message, {{"values", f.values}});
        }
    }
}

} // namespace

void Solver::note_step_health() {
    if (!comm::is_root()) return;
    std::vector<health_events::Finding> found;
    run_health.events.step(step, static_cast<double>(t), static_cast<double>(dt), static_cast<double>(dt_cfl1), found);
    emit(found);
    if (!(run_health.heartbeat_interval > 0.0)) return;
    const double wall = timer.seconds();
    if (wall < run_health.heartbeat_next) return;
    run_log::write(json::Object()
                       .add("type", "heartbeat")
                       .add("step", step)
                       .add("t", static_cast<double>(t))
                       .add("wall", wall)
                       .add("steps", step - run_health.heartbeat_step));
    run_health.heartbeat_next = wall + run_health.heartbeat_interval;
    run_health.heartbeat_step = step;
}

void Solver::health_event_row(const RunStatus & status, std::vector<MonitorValues> monitored) {
    if (!comm::is_root()) return;
    health_events::Row row{.step = step,
                           .t = status.t,
                           .dt_cfl1 = static_cast<double>(dt_cfl1),
                           .cfl = status.cfl,
                           .wall = status.wall,
                           .eta = status.eta,
                           .t_wall_stop = static_cast<double>(triggers.limits().t_wall_stop.value_or(0.0_r)),
                           .rejected = n_rejected,
                           .residuals = run_health.last.residuals,
                           .monitored = std::move(monitored)};
    std::vector<health_events::Finding> found;
    run_health.events.row(row, found);
    emit(found);
}
