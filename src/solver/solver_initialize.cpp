/**
 * @file solver_initialize.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Implementation of solution initialization methods for the Solver class.
 * @version 0.2
 * @date 2024-01-11
 *
 * @copyright Copyright (c) 2024 Matthew Bonanni
 *
 */

#include "solver.h"

#include "diagnostic_code.h"
#include "input.h"

#include <algorithm>
#include <limits>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include <Kokkos_Core.hpp>

#include "comm.h"
#include "composition_map.h"
#include "initial_state.h"
#include "log.h"
#include "provenance.h"
#include "remap.h"
#include "run_log.h"

enum class InitType {
    CONSTANT,
    ANALYTICAL,
    RESTART,
    REMAP
};

static const std::unordered_map<std::string, InitType> INIT_TYPES = {
    {"constant", InitType::CONSTANT},
    {"analytical", InitType::ANALYTICAL},
    {"restart", InitType::RESTART},
    {"remap", InitType::REMAP}
};

namespace {

InitType init_type(const Input & input) {
    if (!input.contains("initialize")) {
        throw InputError({.key = "initialize",
                          .message = "the [initialize] table is missing; it sets the initial flow",
                          .fix = N_DIM == 3 ? "Add [initialize] with u = [ux, uy, uz], p and T (a uniform flow), or "
                                              "type = \"analytical\" for expressions of x, y, z"
                                            : "Add [initialize] with u = [ux, uy], p and T (a uniform flow), or "
                                              "type = \"analytical\" for expressions of x, y"});
    }
    const std::string type = find_value_or<std::string>(input, "initialize", "type", "constant");
    return find_option(INIT_TYPES, "initialize.type", type, line_of(input.at("initialize"), "type"))->second;
}

std::string restart_file(const Input & input) {
    if (!input.at("initialize").contains("file")) {
        throw missing_key(input.at("initialize"), "initialize.file",
                          "Add file = \"...\": a restart file written by [[write_data]] with format = \"restart\"");
    }
    return find_value<std::string>(input, "initialize", "file");
}

struct UniformState {
    std::vector<rtype> u;
    rtype p, T;
    std::vector<double> Y;
};

UniformState uniform_state(const Input & input, const MixtureModel * mixture) {
    const Input & init = input.at("initialize");
    for (const char * key : {"u", "p", "T"}) {
        if (!init.contains(key)) {
            Diagnostic d = missing_key(init, std::string("initialize.") + key).diagnostic;
            d.message = "missing; a uniform initial state (type = \"constant\") needs u, p and T";
            throw InputError(d);
        }
    }
    UniformState s;
    s.u = find_real_vector(input, "initialize", "u", dim::velocity);
    if (s.u.size() != N_DIM) {
        throw InputError({.key = "initialize.u",
                          .line = line_of(init, "u"),
                          .message = "has " + logging::count(s.u.size(), "component") + ", but this build is " +
                                     std::to_string(N_DIM) + "D",
                          .fix = N_DIM == 3 ? "Write u = [ux, uy, uz]" : "Write u = [ux, uy]"});
    }
    s.p = find_real(input, "initialize", "p", dim::pressure);
    s.T = find_real(input, "initialize", "T", dim::temperature);
    if (mixture) s.Y = mixture->mass_fractions(init, "initialize");
    return s;
}

} // namespace

void Solver::read_initialize() const {
    if (state_reader) return;
    const InitType type = init_type(input);
    const bool layered = InitialState::layered(input);
    if (type == InitType::CONSTANT && !layered) uniform_state(input, mixture_model.get());
    if (type == InitType::RESTART) restart_file(input);
    if (type == InitType::REMAP) remap::read(input);
    const bool from_file = type == InitType::RESTART || type == InitType::REMAP;
    if (layered || type == InitType::ANALYTICAL) {
        [[maybe_unused]] const InitialState state(input, nullptr, physics, mixture_model.get(), from_file);
    }
}

void Solver::init_solution() {
    conversion.reset();
    if (state_reader) {
        apply_output_state(state_reader(*mesh));
        update_primitives();
        statistics.start(statistics.sampling_start());
        probes.start_averages(statistics.sampling_start());
        initial_state = "output, at step " + std::to_string(step) + ", t = " + logging::real(double(t));
        return;
    }
    const InitType type = init_type(input);
    initial_state = find_value_or<std::string>(input, "initialize", "type", "constant");
    const bool from_file = type == InitType::RESTART || type == InitType::REMAP;
    const bool layered = InitialState::layered(input);
    if (type == InitType::CONSTANT && !layered) {
        init_solution_constant();
    } else if (type == InitType::RESTART) {
        init_solution_restart();
    } else if (type == InitType::REMAP) {
        init_solution_remap();
    }
    if (conversion) initial_state += "; converted from a " + conversion->source_gas + " gas";
    if (!from_file && !(type == InitType::CONSTANT && !layered)) {
        InitialState state(input, mesh.get(), physics, mixture_model.get(), false);
        state.apply(h_conservatives, h_species, h_T_seed);
        if (layered) initial_state = state.summary();
    } else if (layered) {
        InitialState state(input, mesh.get(), physics, mixture_model.get(), true);
        state.apply(h_conservatives, h_species, h_T_seed);
        initial_state += "; " + state.summary();
    }
    copy_host_to_device();
    if (!from_file) {
        statistics.start(t);
        probes.start_averages(t);
    }
    if (!from_file || conversion) apply_initial_variance();
    if (is_mixture() && (!from_file || layered)) init_temperature_seed();
    update_primitives();
    if (p_max.is_allocated()) update_p_max();
    if (mixture.tabulated()) check_table_pressure();
}

void Solver::init_solution_restart() {
    const std::string file = restart_file(input);
    restart_reached = true;
    // Restart files hold cells in global order, so any number of ranks can read
    // them; each rank reads only its local cells
    const bool distributed = mesh->n_global_cells > 0;
    RestartData restart = read_restart(file, mesh->h_global_cell_id.empty() ? nullptr : &mesh->h_global_cell_id);
    const uint64_t n_expected = distributed ? mesh->n_global_cells : mesh->n_cells;
    if (restart.n_cells != n_expected) {
        throw InputError({.key = "initialize.file",
                          .line = line_of(input.at("initialize"), "file"),
                          .message = "restart file " + file + " has " + std::to_string(restart.n_cells) +
                                     " cells, but the mesh has " + std::to_string(n_expected),
                          .fix = "Restart on the mesh that wrote the file; to start from a solution on another mesh, "
                                 "use type = \"remap\"",
                          .docs = "docs/input.md#type--remap"});
    }
    convert_gas(restart, file);
    apply_restart(restart, file, true);
    provenance::read_start_file("restart", file, restart.provenance, restart.step, restart.t);
    provenance::set_restart_of(provenance::find_string(restart.provenance, "run", "run_id"), file, step);
    initial_state = "restart from " + file + " (step " + std::to_string(step) + ", t = " + logging::real(double(t));
    // The mesh file's hash is known on rank 0 only
    auto differs = [&](const char * object) {
        const std::string then = provenance::find_string(restart.provenance, object, "sha256");
        const std::string now = provenance::find_string(provenance::json(), object, "sha256");
        return !then.empty() && !now.empty() && then != now;
    };
    if (comm::is_root() && differs("mesh")) {
        logging::warning(diagnostic_code::MESH_DIFFERS, "Restart file " + file + " was written on a mesh file of other contents (the sha256 in its "
                         "provenance differs) with as many cells: check that it is the mesh of this run.");
    }
    initial_state += comm::is_root() && differs("input") ? "; written by another input)" : ")";
}

void Solver::init_solution_remap() {
    remap::Report report;
    RestartData restart = remap::remap_restart(input, *mesh, mesh->axisymmetric, report);
    const std::string file = find_value<std::string>(input, "initialize", "file");
    convert_gas(restart, file);
    apply_restart(restart, file, false);
    initial_state = "remap of " + file + " (step " + std::to_string(step) + ", t = " + logging::real(double(t)) +
                    "): " + remap::describe(report, restart.names);
}

void Solver::convert_gas(RestartData & restart, const std::string & file) {
    if (!is_mixture()) return;
    const Input & init = input.at("initialize");
    const gas_conversion::Options options = gas_conversion::Options::from_input(init);
    if (!gas_conversion::needed(restart, species_names)) return;
    std::vector<double> volumes(mesh->n_cells);
    for (uint32_t c = 0; c < mesh->n_cells; c++) volumes[c] = static_cast<double>(mesh->h_cell_volume(c));
    gas_conversion::Summary summary =
        gas_conversion::convert(restart, file, options, *mixture_model, mesh->n_owned(), volumes);
    const bool approved = conversion_approval ? conversion_approval(summary)
                                              : summary.exact || options.accept == chemistry::CompositionMap::RULE;
    if (!approved && conversion_approval) throw gas_conversion::Declined("conversion of " + file + " not accepted");
    if (!approved) {
        throw InputError(Diagnostic{
            .key = "initialize.convert.accept",
            .line = line_of(init),
            .message = "is needed: restart file " + file + " holds another gas, and its conversion to this case's "
                       "is not exact\n" + summary.text(),
            .fix = std::string("Once the summary is acceptable, add accept = \"") + chemistry::CompositionMap::RULE +
                   "\" to [initialize.convert] (mallard restart convert --dry-run prints the summary)",
            .docs = "docs/guide/flamelet.md#converting-between-finite-rate-and-fpv"});
    }
    if (comm::is_root()) {
        std::istringstream lines(summary.text());
        for (std::string line; std::getline(lines, line);) logging::line(line);
    }
    conversion = std::move(summary);
}

void Solver::apply_restart(const RestartData & restart, const std::string & file, bool resume_output) {
    // Variables map by name: the flow block, then one RHOY_<name> per species
    // CHEM_H (last chemistry sub-step) only seeds the integrator: a reacting run
    // may start from a non-reacting one, and a non-reacting run ignores it
    std::vector<std::string> expected = restart_variables();
    const std::vector<std::string> averages = statistics.restart_variables();
    auto is_average = [&](const std::string & name) {
        return std::find(averages.begin(), averages.end(), name) != averages.end();
    };
    for (const auto & name : restart.names) {
        // Averages carry over only into a run that keeps them
        if (name == "CHEM_H" || name == "P_MAX" || name.rfind("MEAN_", 0) == 0 || name.rfind("COV_", 0) == 0 ||
            name.rfind("PHASE_", 0) == 0 || name.rfind("BATCH_", 0) == 0) continue;
        if (std::find(expected.begin(), expected.end(), name) == expected.end()) {
            throw std::runtime_error("Restart file " + file + " has variable " + name + ", which this run does not " +
                                     (name.rfind("RHOY_", 0) == 0 ? "transport." : "know."));
        }
    }
    for (uint32_t v = 0; v < expected.size(); v++) {
        if (is_average(expected[v])) continue;
        const std::vector<rtype> * values = restart.find(expected[v]);
        if (expected[v] == "P_MAX") {
            for (uint32_t i_cell = 0; i_cell < mesh->n_cells; ++i_cell) {
                h_p_max(i_cell) = values ? (*values)[i_cell] : 0.0_r;
            }
            continue;
        }
        if (expected[v] == "CHEM_H") {
            for (uint32_t i_cell = 0; i_cell < mesh->n_cells; ++i_cell) {
                h_chem_h(i_cell) = values ? (*values)[i_cell] : 0.0_r;
            }
            continue;
        }
        if (values == nullptr) {
            throw std::runtime_error("Restart file " + file + " has no variable " + expected[v] + ".");
        }
        const uint32_t n_species = static_cast<uint32_t>(species_names.size());
        for (uint32_t i_cell = 0; i_cell < mesh->n_cells; ++i_cell) {
            if (v < N_CONSERVATIVE) {
                h_conservatives(i_cell, v) = (*values)[i_cell];
            } else if (v < N_CONSERVATIVE + n_species) {
                h_species(i_cell, v - N_CONSERVATIVE) = (*values)[i_cell];
            } else {
                h_T_seed(i_cell) = (*values)[i_cell];
            }
        }
    }
    step = restart.step;
    t = static_cast<rtype>(restart.t);
    // Fused half steps: the state is that before the chemistry's pending half step
    const double * pending = restart.attribute("CHEMISTRY_PENDING");
    chemistry_pending = pending ? *pending : 0.0;
    chemistry_flushed = false;
    if (resume_output) {
        triggers.restore(restart.attributes);
        if (const auto started = triggers.statistics_started()) statistics.set_start(static_cast<rtype>(*started));
        if (triggers.statistics_stopped()) statistics.set_start(std::numeric_limits<rtype>::infinity());
    }
    // States read for post-processing never continue the averages they hold
    if (!state_reader) {
        statistics.restore(restart, file, t);
        probes.restore_averages(restart, file, t, statistics.resets());
    }
    probes.restore_spectra(restart, file, statistics.resets());
    if (resume_output && !statistics.resets()) convergence.restore(restart, file, averages_start());
    if (step_controller.enabled()) step_controller.restore(restart.attributes);
    restore_characteristic_state(restart);
    if (!resume_output) return;
    // A rewind sets aside the files of the steps it repeats, before any writer continues
    std::vector<std::string> writers = probes.files();
    for (const auto & writer : data_writers) writers.push_back(writer->get_prefix());
    if (checkpoint_writer) writers.push_back(checkpoint_writer->get_prefix());
    std::string error;
    try {
        run_log::supersede(step, provenance::run_id(), writers);
    } catch (const std::exception & e) {
        error = e.what();
    }
    if (comm::size() > 1) error = comm::broadcast(error);
    if (!error.empty()) throw std::runtime_error(error);
    for (auto & writer : data_writers) {
        const std::string name = writer->snapshot_attribute();
        writer->resume(step, t, name.empty() ? nullptr : restart.attribute(name));
    }
    if (checkpoint_writer) checkpoint_writer->resume(step, t);
    probes.resume(step, t);
    if (particles) {
        particles->resume_trajectories(t);
        particles->resume_fluxes(static_cast<double>(t));
    }
}

void Solver::apply_output_state(RestartData state) {
    const std::vector<std::string> expected = restart_variables();
    const auto has = [&](const std::string & name) { return state.find(name) != nullptr; };
    const auto optional = [](const std::string & name) {
        return name == "T_SEED" || name == "CHEM_H" || name == "P_MAX" || name.starts_with("MEAN_") ||
               name.starts_with("COV_") || name.starts_with("PHASE_");
    };
    const bool conservative = std::all_of(expected.begin(), expected.end(),
                                          [&](const std::string & name) { return optional(name) || has(name); });
    RestartData out;
    out.step = state.step;
    out.t = state.t;
    out.n_cells = state.n_cells;
    out.attributes = std::move(state.attributes);
    out.arrays = std::move(state.arrays);
    out.faces = std::move(state.faces);
    const bool seeded = has("T_SEED") || has("T");
    if (conservative) {
        for (const std::string & name : expected) {
            const std::vector<rtype> * values = state.find(name == "T_SEED" && !has(name) ? "T" : name);
            if (!values && name == "T_SEED") {
                out.names.push_back(name);
                out.fields.emplace_back(mesh->n_cells, 0.0_r);
            } else if (values) {
                out.names.push_back(name);
                out.fields.push_back(*values);
            }
        }
    } else {
        std::vector<std::string> needed;
        for (size_t i = 0; i < N_DIM; i++) needed.push_back(std::string("U_") + "XYZ"[i]);
        if (is_mixture()) {
            needed.insert(needed.end(), {"P", "T"});
            for (const auto & name : species_names) needed.push_back("Y_" + name);
        } else if (!(has("RHO") && has("P"))) {
            needed.insert(needed.end(), {has("RHO") ? "RHO" : "P", "T"});
        } else {
            needed.insert(needed.end(), {"RHO", "P"});
        }
        std::string missing;
        for (const auto & name : needed) {
            if (!has(name)) missing += (missing.empty() ? "" : ", ") + name;
        }
        if (!missing.empty()) {
            std::string list;
            for (const auto & name : expected) {
                if (!optional(name)) list += (list.empty() ? "" : ", ") + name;
            }
            throw std::runtime_error(
                "holds neither the conservative variables (" + list + ") nor " +
                (is_mixture() ? "P, T, U and the mass fractions Y_*" : "RHO and P (or one of them and T) and U") +
                " (missing: " + missing + "). Write them in [[write_data]] fields, or extract from a restart file.");
        }
        const std::vector<rtype> * u[N_DIM];
        FOR_I_DIM u[i] = state.find(needed[i]);
        const std::vector<rtype> * rho = state.find("RHO");
        const std::vector<rtype> * p = state.find("P");
        const std::vector<rtype> * T = state.find("T");
        const size_t n_species = species_names.size();
        std::vector<const std::vector<rtype> *> Y;
        for (const auto & name : species_names) Y.push_back(state.find("Y_" + name));
        out.names.assign(CONSERVATIVE_NAMES.begin(), CONSERVATIVE_NAMES.end());
        for (const auto & name : species_names) out.names.push_back("RHOY_" + name);
        if (is_mixture()) out.names.emplace_back("T_SEED");
        out.fields.assign(out.names.size(), std::vector<rtype>(mesh->n_cells));
        std::vector<double> y(n_species);
        std::vector<rtype> rhoY(n_species);
        for (uint32_t c = 0; c < mesh->n_cells; c++) {
            rtype U[N_CONSERVATIVE];
            rtype velocity[N_DIM];
            FOR_I_DIM velocity[i] = (*u[i])[c];
            if (is_mixture()) {
                for (size_t k = 0; k < n_species; k++) y[k] = static_cast<double>((*Y[k])[c]);
                mixture_model->conservatives(static_cast<double>((*p)[c]), static_cast<double>((*T)[c]), velocity, y,
                                             U, rhoY.data());
                for (size_t k = 0; k < n_species; k++) out.fields[N_CONSERVATIVE + k][c] = rhoY[k];
                out.fields.back()[c] = (*T)[c];
            } else {
                rtype W[N_CONSERVATIVE];
                W[0] = rho ? (*rho)[c] : physics.get_density_from_pressure_temperature((*p)[c], (*T)[c]);
                FOR_I_DIM W[1 + i] = velocity[i];
                W[N_DIM + 1] = p ? (*p)[c] : physics.get_pressure_from_density_temperature((*rho)[c], (*T)[c]);
                physics.compute_conservatives_from_W(U, W);
            }
            FOR_I_CONSERVATIVE out.fields[i][c] = U[i];
        }
    }
    apply_restart(out, "the output file", false);
    copy_host_to_device();
    if (is_mixture() && !seeded) init_temperature_seed();
}

void Solver::init_solution_constant() {
    const UniformState s = uniform_state(input, mixture_model.get());
    if (is_mixture()) {
        rtype cons[N_CONSERVATIVE];
        std::vector<rtype> rhoY(species_names.size());
        mixture_model->conservatives(static_cast<double>(s.p), static_cast<double>(s.T), s.u.data(), s.Y, cons,
                                     rhoY.data());
        for (uint32_t i_cell = 0; i_cell < mesh->n_cells; ++i_cell) {
            FOR_I_CONSERVATIVE h_conservatives(i_cell, i) = cons[i];
            for (size_t k = 0; k < rhoY.size(); k++) h_species(i_cell, k) = rhoY[k];
        }
        return;
    }
    rtype W[N_CONSERVATIVE];
    W[0] = physics.get_density_from_pressure_temperature(s.p, s.T);
    FOR_I_DIM W[1 + i] = s.u[i];
    W[N_DIM + 1] = s.p;
    rtype cons[N_CONSERVATIVE];
    physics.compute_conservatives_from_W(cons, W);
    for (uint32_t i_cell = 0; i_cell < mesh->n_cells; ++i_cell) {
        FOR_I_CONSERVATIVE h_conservatives(i_cell, i) = cons[i];
    }
}
