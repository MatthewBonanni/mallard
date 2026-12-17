/**
 * @file solver.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Solver class implementation: the setup sequence, from the input to the initial
 *        solution, with the physics and numerics setup and their feature refusals.
 * @version 0.2
 * @date 2023-12-20
 *
 * @copyright Copyright (c) 2023 Matthew Bonanni
 *
 */

#include "solver.h"
#include "solver_internal.h"
#include "gated.h"

#include "diagnostic_code.h"
#include "input.h"
#include "setup_cache.h"

#include <cmath>
#include <cstddef>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <tuple>
#ifdef __GLIBC__
#include <malloc.h>
#endif

#include <Kokkos_Core.hpp>

#include "comm.h"
#include "common_io.h"
#include "device_comm.h"
#include "log.h"
#include "region_input.h"
#include "region_motion.h"
#include "provenance.h"
#include "run_endpoint.h"
#include "run_log.h"
#include "snapshot_block.h"
#include "gradient.h"

int Solver::init(const std::string & input_file_name, const std::string & restart_file) {
    std::ifstream in(input_file_name, std::ios::binary);
    provenance::start_run();
    // Before the setup, so that a run stuck in it is found too; signals end it at once until it runs
    if (control_enabled && comm::is_root()) {
        run_endpoint::write(provenance::run_id(), comm::size(), {.state = "setup", .outcome = "", .socket = false,
                                                                  .control_file_interval = 0, .run_log = ""});
    }
    provenance::set_input(input_file_name, std::string(std::istreambuf_iterator<char>(in), {}));
    input_from_file = true;
    Input parsed = parse_input(input_file_name);
    if (!restart_file.empty()) start_from_restart(parsed, restart_file);
    return init(parsed);
}

int Solver::init_from_text(const std::string & text, const std::string & name) {
    provenance::start_run();
    provenance::set_input("", text);
    input_from_file = true;
    return init(parse_input_string(text, name));
}

void Solver::start_from_restart(Input & input, const std::string & restart_file) {
    std::string file = restart_file;
    if (restart_file == "latest") {
        // The files the run's restart writers write: those of the whole mesh, or the on-request default
        std::vector<std::string> prefixes;
        if (contains_optional(input, "write_data")) {
            for (const Input & output : find_value<std::vector<Input>>(input, "write_data")) {
                if (find_value_or<std::string>(output, "format", "") == "restart" && output.contains("prefix") &&
                    !output.contains("region") && !output.contains("regions")) {
                    prefixes.push_back(find_value<std::string>(output, "prefix"));
                }
            }
        }
        if (prefixes.empty()) prefixes.emplace_back("restart");
        std::string list;
        for (const std::string & prefix : prefixes) list += (list.empty() ? "" : ", ") + prefix + "_<step>.restart";
        std::string error;
        if (comm::is_root()) {
            std::vector<std::string> skipped;
            const std::string run_log = find_value_or<std::string>(input, "output", "run_log", "mallard.jsonl");
            const FoundRestart found = newest_restart(prefixes, skipped, run_log);
            for (const std::string & reason : skipped) logging::warning(diagnostic_code::RESTART_SKIPPED, reason + " Skipped by --restart latest.");
            file = found.file;
            if (!file.empty()) {
                logging::line("--restart latest: " + file + " (step " + std::to_string(found.step) + ", t = " +
                              logging::real(found.t) + " s), from " + found.source);
            }
            if (file.empty() && !skipped.empty()) {
                error = "--restart latest: no restart file " + list + " reads completely. Name one with --restart "
                        "FILE, or delete them to start from [initialize].";
            } else if (file.empty()) {
                logging::line("--restart latest: no restart file " + list + "; starting from [initialize]");
            }
        }
        error = comm::broadcast(error);
        if (!error.empty()) throw std::runtime_error(error);
        file = comm::broadcast(file);
        if (file.empty()) return;
    }
    input.as_table()["initialize"] = Input(Input::table_type{{"type", "restart"}, {"file", file}});
}

template <typename F>
void Solver::timed_phase(const std::string & name, F && f) {
    logging::begin_phase(name);
    Kokkos::Timer phase_timer;
    f();
    Kokkos::fence();
    memory::end_phase();
    const double seconds = phase_timer.seconds();
    run_health.setup_phases.emplace_back(name, seconds);
    t_wall_setup += seconds;
    logging::end_phase(seconds);
}

void Solver::stop_if_failed() const {
    if (!setup_errors.empty()) throw SetupStopped();
}

int Solver::init(const Input & input_in) {
    const comm::SelfScope scope = communication_scope();
    this->input = input_in;
    run_log::hold();
    if (!input_from_file) {
        provenance::start_run();
        provenance::set_input("", toml::format(unrecorded(input)));
    }
    input_from_file = false;
    deprecated_keys = input_upgrade::apply(input);
    if (!check_only) {
        for (const auto & finding : deprecated_keys) logging::warning(diagnostic_code::KEY_DEPRECATED, input_upgrade::advice(finding));
    }
    preset = numerics_preset::apply(input);
    try {
        setup_from_input();
    } catch (const std::exception & e) {
        const std::string misspelled = possibly_misspelled(input);
        if (misspelled.empty() || check_only) throw;
        throw InputError(e.what() + misspelled);
    }
    if (!check_only && !state_reader) reject_unused_keys(input);
    const ResolvedInput resolved = resolve_input(input);
    provenance::set_resolved(resolved.toml);
    provenance::set_preset(preset.json(resolved));
    print_setup(resolved);
    provenance::set_placement();
    provenance::set_read_files();
    provenance::share();
    write_provenance();
    return 0;
}

void Solver::drop_unread_halo() {
    if (keep_unread_halo || !is_distributed() || dynamic_cast<const TENO *>(face_reconstruction.get()) == nullptr) {
        return;
    }
    std::vector<uint8_t> keep(mesh->n_cells, 0);
    std::fill_n(keep.begin(), mesh->n_owned(), uint8_t(1));
    for (const auto & cells : distribution.recv_cells) {
        for (const uint32_t c : cells) keep[c] = 1;
    }
    // The walks to the wall model's points find the same cells again
    for (const uint32_t c : wall_model_points.walked) keep[c] = 1;
    // Images read their mirror faces' conditions and geometry, which may be the faces of cells no stencil reads
    for (const uint32_t c : static_cast<const TENO &>(*face_reconstruction).mirror_face_cells()) keep[c] = 1;
    const uint64_t dropped = static_cast<uint64_t>(std::count(keep.begin(), keep.end(), uint8_t(0)));
    if (comm::allreduce(dropped, comm::Op::SUM) == 0) return;
    timed_phase("halo trim (" + logging::count(comm::allreduce(dropped, comm::Op::MAX), "cell") + " dropped)", [&] {
        TENO::Carried carried;
        auto trimmed = restrict_local_mesh(*mesh, distribution, keep, carried.new_cell, carried.new_face);
        trimmed->apply_curved(curved_surfaces);
        if (axisymmetric) trimmed->make_axisymmetric();
        if (trimmed->curved_geometry) keep_halo_geometry(*trimmed, carried.new_cell);
        trimmed->copy_host_to_device();
        carried.from.reset(static_cast<TENO *>(face_reconstruction.release()));
        carried_tables = std::move(carried);
        mesh = std::move(trimmed);
        halo = HaloExchange(distribution, halo.uses_nccl());
        init_boundaries();
        init_numerics();
    });
}

std::vector<uint64_t> Solver::cut_off_stencils() const {
    const auto * teno = dynamic_cast<const TENO *>(face_reconstruction.get());
    if (teno == nullptr) return {};
    // A stencil whose search visited no cell of the outermost halo layer, whose vertex neighbors are
    // missing, is the serial one already: its cell lies farther from that layer than its gather depth
    uint8_t deepest = 0;
    for (uint32_t r = 0; r < teno->n_rows(); r++) deepest = std::max(deepest, teno->gather_depth[r]);
    constexpr uint8_t FAR = std::numeric_limits<uint8_t>::max();
    std::vector<uint8_t> distance(mesh->n_cells, FAR);
    std::fill(distance.begin() + mesh->n_complete(), distance.end(), uint8_t(0));
    const VertexNeighbors & neighbors = mesh->vertex_neighbors();
    for (uint8_t d = 1; d <= deepest; d++) {
        for (uint32_t c = 0; c < mesh->n_complete(); c++) {
            if (distance[c] != FAR) continue;
            for (uint32_t k = neighbors.h_offsets(c); k < neighbors.h_offsets(c + 1); k++) {
                if (distance[neighbors.h_cells(k)] == d - 1) {
                    distance[c] = d;
                    break;
                }
            }
        }
    }
    std::vector<uint64_t> refit_ids;
    for (uint32_t r = 0; r < teno->n_rows(); r++) {
        const uint32_t c = teno->cell_of_row(r);
        if (distance[c] <= teno->gather_depth[r]) refit_ids.push_back(mesh->h_global_cell_id[c]);
    }
    return refit_ids;
}

void Solver::deepen_halo_keeping_tables(const std::vector<uint64_t> & refit_ids) {
    if (dynamic_cast<const TENO *>(face_reconstruction.get()) == nullptr) {
        init_mesh();
        init_boundaries();
        init_numerics();
        return;
    }
    const std::shared_ptr<Mesh> old = mesh;
    init_mesh();
    init_boundaries();
    std::unordered_map<uint64_t, uint32_t> local;
    for (uint32_t c = 0; c < mesh->n_cells; c++) local.emplace(mesh->h_global_cell_id[c], c);
    TENO::Carried carried;
    carried.new_cell.assign(old->n_cells, -1);
    carried.new_face.assign(old->n_faces, -1);
    for (uint32_t c = 0; c < old->n_cells; c++) {
        const auto it = local.find(old->h_global_cell_id[c]);
        if (it == local.end()) throw std::logic_error("deepen_halo_keeping_tables: a cell left the halo");
        const uint32_t d = it->second;
        carried.new_cell[c] = int32_t(d);
        // Every cell keeps its faces in their local order
        if (mesh->h_n_faces_of_cell(d) != old->h_n_faces_of_cell(c)) {
            throw std::logic_error("deepen_halo_keeping_tables: faces differ");
        }
        for (uint32_t k = 0; k < old->h_n_faces_of_cell(c); k++) {
            int32_t & f = carried.new_face[old->h_face_of_cell(c, k)];
            const auto g = static_cast<int32_t>(mesh->h_face_of_cell(d, k));
            if (f >= 0 && f != g) throw std::logic_error("deepen_halo_keeping_tables: a face splits");
            f = g;
        }
    }
    carried.refit.emplace();
    for (const uint64_t id : refit_ids) carried.refit->push_back(local.at(id));
    carried.from.reset(static_cast<TENO *>(face_reconstruction.release()));
    carried_tables = std::move(carried);
    init_numerics();
}

void Solver::keep_halo_geometry(Mesh & trimmed, const std::vector<int32_t> & new_cell) const {
    for (uint32_t c = 0; c < mesh->n_cells; c++) {
        if (new_cell[c] < 0) continue;
        const auto d = static_cast<uint32_t>(new_cell[c]);
        FOR_I_DIM trimmed.h_cell_coords(d, i) = mesh->h_cell_coords(c, i);
        trimmed.h_cell_volume(d) = mesh->h_cell_volume(c);
        if (!trimmed.axisymmetric) continue;
        trimmed.h_cell_measure(d) = mesh->h_cell_measure(c);
        for (uint32_t k = 0; k < 3; k++) trimmed.h_cell_covariance(d, k) = mesh->h_cell_covariance(c, k);
    }
}

std::unique_ptr<TENO> Solver::stencil_reach() {
    const Input reconstruction = toml::find_or(input, "numerics", "face_reconstruction", Input(Input::table_type{}));
    if (!is_distributed() || find_value_or<std::string>(reconstruction, "type", "FO") != "TENO") return nullptr;
    auto teno = std::make_unique<TENO>();
    timed_phase("stencil reach (" + logging::count(uint64_t(halo_layers), "layer") + ")", [&] {
        configure_teno(*teno);
        teno->find_gather_depth(reconstruction);
    });
    return teno;
}

void Solver::setup_from_input() {
    t = 0.0;
    step = 0;
    t_wall_setup = 0.0;
    run_health.setup_phases.clear();

    logging::section("Setup");
    SetupStages stages(setup_cache, *this);
    const bool was_read = mesh_read;
    mesh_read = false;
    bool resumed = false;
    timed_phase("input", [&] { resumed = read_input(&stages); });
    if (resumed) {
        // A resumed setup keeps mesh_read from when it ran
        mesh_read = was_read;
        stop_if_failed();
        return;
    }
    timed_phase("mesh", [&] {
        stages.resume_mesh();
        if (!stages.restore_mesh()) {
            init_mesh();
            record_mesh_provenance();
        }
        stages.end_mesh();
    });
    mesh_read = true;
    timed_phase("boundaries", [&] { init_boundaries(); });
    // The halo holds every layer the stencil searches visit before the numerics are set up on it
    while (!geometry_only && halo_too_shallow(stencil_reach().get())) {
        timed_phase("halo rebuild (" + logging::count(uint64_t(halo_layers), "layer") + ")", [&] {
            init_mesh();
            init_boundaries();
        });
    }
    timed_phase("numerics", [&] { init_numerics(); });
    // Searches with no full-rank central stencil up to the cap go on past it (#1238), which only the fits tell
    while (!geometry_only && halo_too_shallow(dynamic_cast<const TENO *>(face_reconstruction.get()))) {
        const std::vector<uint64_t> refit = cut_off_stencils();
        const uint64_t n_refit = comm::allreduce(uint64_t(refit.size()), comm::Op::SUM);
        timed_phase("numerics again (" + logging::count(uint64_t(halo_layers), "layer") + ", " +
                        logging::count(n_refit, "stencil") + " set up anew)",
                    [&] { deepen_halo_keeping_tables(refit); });
    }
    trim_halo();
    describe_partition_surface();
    // The cache describes the local mesh at this halo depth
    auto * teno = dynamic_cast<TENO *>(face_reconstruction.get());
    if (teno && output_files_enabled()) teno->save_cache(static_cast<uint8_t>(halo_layers));
    block_owners.reset();
    drop_unread_halo();
    curved_surfaces = {};
    timed_phase("fields and output", [&] {
        allocate_memory();
        used_regions = std::make_unique<region::Regions>(input, *mesh);
        // Output of states read from files takes no steps
        if (!state_reader) init_particles(*used_regions);
        if (!geometry_only) {
            init_les();
            if (particles && particles->disperses()) particles->set_subgrid(les_coefficients, les_width);
            init_rhs_split();
        }
        statistics.init(input, species_names, *mesh, derived_selection,
                        {.chemistry = reacting,
                         .regions = used_regions.get(),
                         .distributed = is_distributed(),
                         .nccl = halo.uses_nccl(),
                         .particles = particles.get()});
        init_sources(*used_regions);
        init_sponges(*used_regions);
        init_mesh_fields();
        register_data();
        init_output(*used_regions);
        init_vertex_gradient();
        init_mixture_fractions();
        init_check_inputs();
    });
    if (!geometry_only) timed_phase("initial solution", [&] { init_solution(); });
    // The initial solution is the last to read the mesh's node lists on the device: the stages and face buffers
    // take their place rather than adding to them. A kept mesh keeps its setup data for the setups that take it
    if (!setup_cache) mesh->release_setup_data();
    if (!geometry_only) {
        if (!state_reader) allocate_time_stepping();
        init_health();
        // A geometry-only setup is no setup for SetupCache to keep
        stages.end_rest();
    }
    setup_check_json.clear();
    if (run_log_on && !check_only) timed_phase("mesh quality and resolution", [&] { setup_check_json = setup_check(); });
    if (!check_only) used_regions.reset();
    // glibc keeps what the setup freed in its arenas; hand it back to the system
#ifdef __GLIBC__
    malloc_trim(0);
#endif
    logging::begin_phase("total");
    logging::end_phase(t_wall_setup);
}

bool Solver::read_input(SetupStages * stages) {
    independently("", [&] { init_run_parameters(); });
    if (stages && stages->resume()) return true;
    independently("", [&] { init_physics(); });
    if (stages) stages->end_physics();
    independently("", [&] { read_mesh_keys(); });
    if (stages) stages->pause_mesh();
    stop_if_failed();
    read_boundaries();
    stop_if_failed();
    read_numerics();
    read_les();
    std::vector<std::string> zones;
    for (const BoundaryEntry & entry : boundary_entries) zones.push_back(entry.name);
    for (const Mesh::PeriodicPair & pair : Mesh::periodic_pairs(input)) {
        zones.push_back(pair.zone_a);
        zones.push_back(pair.zone_b);
    }
    region::Regions regions(input, region::MeshRegions::without_mesh(zones));
    read_sources(regions);
    read_sponges(regions);
    read_output();
    Statistics().read(input, &regions);
    convergence.read(input);
    Triggers::read(input);
    read_check_inputs(regions);
    Probes probe_reader;
    probe_reader.read(input, regions, species_names, is_viscous());
    read_write_data(regions, probe_reader);
    read_initialize();
    read_particles(regions);
    stop_if_failed();
    return false;
}

void Solver::read_mesh_keys() {
    read_mesh_input(input);
    // Read in every run, so that an input runs unchanged on any number of ranks
    partitioner = find_value_or<std::string>(input, "parallel", "partitioner", "multijagged");
    record_options("parallel.partitioner", {"graph", "hilbert", "multijagged"});
    if (partitioner != "graph" && partitioner != "hilbert" && partitioner != "multijagged") {
        throw not_accepted(input.at("parallel"), "parallel.partitioner", partitioner, {"graph", "hilbert", "multijagged"});
    }
    particle_weight = find_value_or<double>(input, "parallel", "particle_weight", DEFAULT_PARTICLE_WEIGHT);
    if (!(particle_weight >= 0.0) || particle_weight > 1e6) {
        throw InputError(Diagnostic{.key = "parallel.particle_weight",
                                    .line = line_of(input.at("parallel"), "particle_weight"),
                                    .message = "must be between 0 and 1e6",
                                    .fix = "Give the cost of a particle relative to a cell; 0 weighs cells alone",
                                    .docs = "docs/guide/parallel.md#particles"});
    }
    const std::string exchange =
        find_value_or<std::string>(input, "parallel", "halo_exchange", comm::nccl_available() ? "nccl" : "mpi");
    record_options("parallel.halo_exchange", {"nccl", "mpi"});
    if (exchange != "nccl" && exchange != "mpi") {
        throw not_accepted(input.at("parallel"), "parallel.halo_exchange", exchange, {"mpi", "nccl"});
    }
    nccl_exchange = exchange == "nccl";
    // The mesh phase builds what these describe
    Mesh::periodic_pairs(input);
    cell_numbering_of_input(input);
    curved::read_shapes(input);
    curved::enabled(input);
    axisymmetric = find_value_or<bool>(input, "physics", "axisymmetric", false);
}

void Solver::record_mesh_provenance() {
    const std::string type = find_value_or<std::string>(input, "mesh", "type", "file");
    std::string file, hash;
    if (type == "file") {
        file = find_value_or<std::string>(input, "mesh", "filename", "mesh.msh");
        const bool hash_mesh = find_value_or<bool>(input, "output", "hash_mesh", true);
        if (comm::is_root() && hash_mesh) {
            hash = provenance::sha256_file(file);
        }
    }
    mesh_provenance = {type, file, hash};
    provenance::set_mesh(type, file, hash);
}

void Solver::write_provenance() {
    const std::string line = provenance::csv_comment() + "\n";
    for (auto & monitor : force_monitors) {
        if (monitor.out) *monitor.out << line << std::flush;
    }
    if (integral_monitor.out) *integral_monitor.out << line << std::flush;
    probes.annotate(line, step);
    std::vector<std::string> names;
    std::vector<double> seconds, ones;
    for (const auto & [name, s] : run_health.setup_phases) {
        names.push_back(name);
        seconds.push_back(s);
        ones.push_back(1.0);
    }
    json::Object setup_phases;
    for (const auto & phase : health::spread(names, seconds, ones)) {
        setup_phases.raw(phase.name, json::Object().add("max", phase.max).add("mean", phase.all).str());
    }
    json::Object start;
    start.add("type", "start")
        .add("schema", run_log::SCHEMA)
        .add("version", run_log::VERSION)
        .add("run_id", provenance::run_id())
        .raw("restart_of", provenance::restart_of())
        .raw("provenance", provenance::json())
        .raw("placement", provenance::placement())
        .raw("setup_phases", setup_phases.str())
        .raw("units", progress_units());
    if (!setup_check_json.empty()) start.raw("check", setup_check_json);
    if (find_value_or<std::string>(input, "initialize", "type", "constant") == "restart") {
        json::Object restart;
        restart.add("file", find_value<std::string>(input, "initialize", "file")).add("step", step).add("t", double(t));
        const std::optional<uint64_t> recorded = run_log::last_step();
        if (recorded && *recorded > step) restart.add("rewound_from", *recorded);
        if (!run_log::superseded().empty()) restart.raw("superseded", run_log::superseded());
        start.raw("restart", restart.str());
    }
    run_log::release(start);
}

void Solver::init_physics() {
    // The gradients' weights, set up before the LES fields, cover the cells n_gradient_cells() names
    les_on = LES::in_input(input);
    if (!input.contains("physics")) {
        throw InputError({.key = "physics",
                          .message = "the [physics] table is missing; every input needs one",
                          .fix = "Add [physics] with type = \"euler\" (inviscid) or \"navier_stokes\" (viscous) "
                                 "and the gas properties, e.g. gamma = 1.4",
                          .missing = true});
    }
    const std::string gas = find_value_or<std::string>(input, "physics", "gas", "perfect");
    record_options("physics.gas", {"perfect", "mixture", "flamelet"});
    describe_options("physics.gas",
                     {{"flamelet",
                       {"Reacting gas from a flamelet table, transporting the mixture fraction and a progress variable"}},
                      {"mixture",
                       {"Mixture of species from a mechanism, with mixture-averaged transport and finite-rate chemistry"}},
                      {"perfect", {"A single calorically perfect gas"}}});
    record_models("physics.gas", {{"flamelet", "docs/theory/flamelet.md", "Pierce & Moin 2004"}});
    const std::string unit_system = find_value_or<std::string>(input, "physics", "units", "SI");
    record_options("physics.units", {"SI", "nondimensional"});
    if (unit_system != "SI" && unit_system != "nondimensional") {
        throw not_accepted(input.at("physics"), "physics.units", unit_system, {"SI", "nondimensional"});
    }
    if (unit_system == "nondimensional" && (gas == "mixture" || gas == "flamelet")) {
        throw InputError({.key = "physics.units",
                          .line = line_of(input.at("physics"), "units"),
                          .message = "a gas mixture reads real thermochemistry, so its numbers are always in SI units",
                          .fix = "Remove units = \"nondimensional\" from [physics]",
                          .docs = "docs/guide/input_files.md#units"});
    }
    units::set_system(unit_system == "SI" ? units::System::SI : units::System::NONDIMENSIONAL);
    if (gas == "perfect") {
        if (input.contains("chemistry")) {
            throw InputError({.key = "chemistry",
                              .line = line_of(input, "chemistry"),
                              .message = "[chemistry] needs a mixture of species, but physics.gas is \"perfect\"",
                              .fix = "Set gas = \"mixture\" in [physics], or remove [chemistry]",
                              .docs = "docs/guide/thermochemistry.md"});
        }
        physics = Euler::from_input(input);
        return;
    }
    if (gas != "mixture" && gas != "flamelet") {
        throw not_accepted(input.at("physics"), "physics.gas", gas, {"flamelet", "mixture", "perfect"});
    }
    progress_source = gas == "flamelet" && check_flamelet_input();
    mixture_model = std::make_shared<MixtureModel>(gas == "flamelet" ? MixtureModel::flamelet_from_input(input)
                                                                      : MixtureModel::from_input(input));
    mixture = mixture_model->device();
    species_names = mixture_model->species_names();
    physics = Euler();
    if (gas == "mixture") init_chemistry();
    init_radiation();
}

void Solver::configure_teno(TENO & teno) const {
    teno.set_mesh(mesh);
    teno.set_boundaries(boundary_data);
    teno.partition_faces_exchanged = is_distributed() && !is_mixture() && teno.exchanges_partition_faces();
    teno.own_scratch = static_cast<bool>(state_reader);  // allocate_stage_scratch places it in runs that step
    // Output of states read from files reconstructs no faces; the stencil fields and file show the sectors,
    // and point values of troubled cells select among them
    if (state_reader && !writes_stencils() && !samples_points()) teno.sector_stencils = false;
}

namespace {
std::unique_ptr<FaceReconstruction> make_face_reconstruction(const FaceReconstructionType type) {
    switch (type) {
        case FaceReconstructionType::MUSCL: return std::make_unique<MUSCL>();
        case FaceReconstructionType::TENO: return std::make_unique<TENO>();
        case FaceReconstructionType::FIRST_ORDER: break;
    }
    return std::make_unique<FirstOrder>();
}

Input face_reconstruction_table(const Input & input) {
    return toml::find_or(input, "numerics", "face_reconstruction", Input(Input::table_type{}));
}

InputError viscous_gradients_unavailable(const Input & input, const std::string & why, const std::string & fix) {
    return InputError({.key = "numerics.viscous_gradients",
                       .line = line_of(input.at("numerics"), "viscous_gradients"),
                       .message = "\"reconstruction\" " + why,
                       .fix = fix + ", or remove viscous_gradients",
                       .docs = "docs/guide/numerics.md#viscous-gradients"});
}
} // namespace

void Solver::read_numerics() {
    const Input face_reconstruction_input = face_reconstruction_table(input);
    const std::string face_reconstruction_str = find_value_or<std::string>(face_reconstruction_input, "type", "FO");
    const std::string riemann_solver_str = find_value_or<std::string>(input, "numerics", "riemann_solver", "HLLC");
    const std::string time_integrator_str = find_value_or<std::string>(input, "numerics", "time_integrator", "SSPRK3");

    const auto numerics_line = [&](const char * key) {
        return input.contains("numerics") ? line_of(input.at("numerics"), key) : size_t(0);
    };
    describe_options("numerics.face_reconstruction.type",
                     {{"FO", {"First order: the cell values on both sides of each face"}},
                      {"MUSCL", {"Second order: limited linear states from one least-squares gradient per cell"}},
                      {"TENO",
                       {"High order (TENO-E, order face_reconstruction.order): nonlinear weights of candidate stencils"}}});
    auto it_face = find_option(FACE_RECONSTRUCTION_TYPES, "numerics.face_reconstruction.type", face_reconstruction_str,
                               line_of(face_reconstruction_input, "type"));
    auto it_riemann =
        find_option(RIEMANN_SOLVER_TYPES, "numerics.riemann_solver", riemann_solver_str, numerics_line("riemann_solver"));
    auto it_time = find_option(TIME_INTEGRATOR_TYPES, "numerics.time_integrator", time_integrator_str,
                               numerics_line("time_integrator"));
    record_models("numerics.face_reconstruction.type",
                  {{"FO", "docs/theory/finite_volume.md#first-order", ""},
                   {"MUSCL", "docs/theory/finite_volume.md#muscl", "van Leer 1979"},
                   {"TENO", "docs/theory/finite_volume.md#teno-e", ""}});
    record_models("numerics.riemann_solver",
                  {{"Rusanov", "docs/theory/fluxes.md#rusanov", "Rusanov 1962"},
                   {"HLL", "docs/theory/fluxes.md#hll", "Harten, Lax & van Leer 1983"},
                   {"HLLC", "docs/theory/fluxes.md#hllc", "Toro, Spruce & Speares 1994"},
                   {"Roe", "docs/theory/fluxes.md#roe", "Roe 1981"},
                   {"RHLL", "docs/theory/fluxes.md#rhll", "Nishikawa & Kitamura 2008"}});
    record_models("numerics.time_integrator",
                  {{"FE", "docs/theory/time_integration.md#forward-euler", ""},
                   {"SSPRK3", "docs/theory/time_integration.md#ssprk3", "Shu & Osher 1988"},
                   {"RK4", "docs/theory/time_integration.md#rk4", "Kutta 1901"},
                   {"SSPRK54", "docs/theory/time_integration.md#ssprk54", "Spiteri & Ruuth 2002"},
                   {"RDPK3Sp35", "docs/theory/time_integration.md#rdpk3sp35", "Ranocha et al. 2022"},
                   {"CK45", "docs/theory/time_integration.md#ck45", "Carpenter & Kennedy 1994"}});

    face_reconstruction_type = it_face->second;
    const std::unique_ptr<FaceReconstruction> reconstruction = make_face_reconstruction(face_reconstruction_type);
    reconstruction->read(face_reconstruction_input);
    const auto * teno = dynamic_cast<const TENO *>(reconstruction.get());

    riemann_solver_type = it_riemann->second;

    switch (it_time->second) {
        case TimeIntegratorType::FE:
            time_integrator = std::make_unique<FE>();
            break;
        case TimeIntegratorType::RK4:
            time_integrator = std::make_unique<RK4>();
            break;
        case TimeIntegratorType::SSPRK3:
            time_integrator = std::make_unique<SSPRK3>();
            break;
        case TimeIntegratorType::SSPRK54:
            time_integrator = std::make_unique<SSPRK54>();
            break;
        case TimeIntegratorType::CK45:
            time_integrator = std::make_unique<CK45>();
            break;
        case TimeIntegratorType::RDPK3SP35:
            time_integrator = std::make_unique<RDPK3Sp35>();
            break;
    }
    double_flux = find_value_or<bool>(input, "numerics", "double_flux", false);
    if (double_flux && !is_mixture()) {
        throw InputError({.key = "numerics.double_flux",
                          .line = line_of(input.at("numerics"), "double_flux"),
                          .message = "is for mixtures, but physics.gas is \"perfect\"",
                          .fix = "Remove double_flux, or set gas = \"mixture\" in [physics]"});
    }
    if (double_flux && simpler) {
        throw InputError({.key = "numerics.double_flux",
                          .line = line_of(input.at("numerics"), "double_flux"),
                          .message = "is not available with chemistry.coupling = \"simpler\": its thermodynamics "
                                     "are frozen over a step, which the reaction substep would leave stale",
                          .fix = "Set coupling = \"strang\" in [chemistry], or remove double_flux"});
    }

    check_nan = find_value_or<bool>(input, "numerics", "check_nan", false);
    low_mach_cutoff = find_real_or(input, "numerics", "low_mach_cutoff", dim::none, 0.1_r);
    if (!(low_mach_cutoff > 0.0_r)) {
        throw InputError({.key = "numerics.low_mach_cutoff",
                          .line = line_of(input.at("numerics"), "low_mach_cutoff"),
                          .message = "must be positive",
                          .fix = "Use a value in (0, 1]; 1 disables the low-Mach correction"});
    }
    const std::string flux = find_value_or<std::string>(input, "numerics", "convective_flux", "riemann");
    record_options("numerics.convective_flux", {"riemann", "hybrid"});
    record_models("numerics.convective_flux",
                  {{"riemann", "docs/theory/fluxes.md#riemann-solvers", ""},
                   {"hybrid", "docs/theory/fluxes.md#hybrid-central-upwind-flux", "Kuya, Totani & Kawai 2018"}});
    if (flux != "riemann" && flux != "hybrid") {
        throw not_accepted(input.at("numerics"), "numerics.convective_flux", flux, {"hybrid", "riemann"});
    }
    hybrid_flux = flux == "hybrid";
    read_viscous_gradients(teno);
    if (hybrid_flux && simpler) {
        throw InputError({.key = "numerics.convective_flux",
                          .line = line_of(input.at("numerics"), "convective_flux"),
                          .message = "\"hybrid\" is not available with chemistry.coupling = \"simpler\": SIMPLER "
                                     "turns the flow integrator into 1 + z + z^2/2 + z^3/8 + z^4/48, which amplifies "
                                     "every mode on the imaginary axis, and the hybrid flux's central part has no "
                                     "dissipation to damp them",
                          .fix = "Use chemistry.coupling = \"strang\", or convective_flux = \"riemann\""});
    }
    const Input hybrid_input = toml::find_or(input, "numerics", "hybrid", Input(Input::table_type{}));
    if (!hybrid_flux && !hybrid_input.as_table().empty()) {
        throw InputError({.key = "numerics.hybrid",
                          .line = line_of(input.at("numerics"), "hybrid"),
                          .message = "has no effect: numerics.convective_flux is \"riemann\"",
                          .fix = "Set convective_flux = \"hybrid\" in [numerics], or remove [numerics.hybrid]"});
    }
    hybrid_threshold = find_real_or(hybrid_input, "sensor_threshold", dim::none, 0.65_r);
    hybrid_floor = find_real_or(hybrid_input, "upwind_floor", dim::none, 0.0_r);
    hybrid_dilatation_scale = find_real_or(hybrid_input, "dilatation_scale", dim::none, hybrid_dilatation_scale);
    static const std::map<std::string, HybridDissipation> dissipations = {
        {"riemann", HybridDissipation::RIEMANN}, {"entropy_stable", HybridDissipation::ENTROPY_STABLE}};
    record_options("numerics.hybrid.dissipation", {"entropy_stable", "riemann"});
    const std::string dissipation = find_value_or<std::string>(hybrid_input, "dissipation", "riemann");
    if (!dissipations.contains(dissipation)) {
        throw not_accepted(hybrid_input, "numerics.hybrid.dissipation", dissipation, {"entropy_stable", "riemann"});
    }
    hybrid_dissipation = dissipations.at(dissipation);
    const bool entropy_stable = hybrid_dissipation == HybridDissipation::ENTROPY_STABLE;
    static const std::map<std::string, TwoPointFlux> two_point_fluxes = {{"gouasmi", TwoPointFlux::GOUASMI},
                                                                         {"keep", TwoPointFlux::KEEP},
                                                                         {"ranocha", TwoPointFlux::RANOCHA},
                                                                         {"pep", TwoPointFlux::PEP}};
    record_options("numerics.hybrid.two_point", {"gouasmi", "keep", "pep", "ranocha"});
    const char * entropy_conservative = is_mixture() ? "gouasmi" : "ranocha";
    const std::string two_point =
        find_value_or<std::string>(hybrid_input, "two_point", entropy_stable ? entropy_conservative : "keep");
    if (!two_point_fluxes.contains(two_point)) {
        throw not_accepted(hybrid_input, "numerics.hybrid.two_point", two_point, {"gouasmi", "keep", "pep", "ranocha"});
    }
    hybrid_two_point = two_point_fluxes.at(two_point);
    if (hybrid_two_point == TwoPointFlux::RANOCHA && is_mixture()) {
        throw InputError({.key = "numerics.hybrid.two_point",
                          .line = line_of(hybrid_input, "two_point"),
                          .message = "\"ranocha\" is for a single gas: its entropy is the perfect gas's",
                          .fix = "Use two_point = \"gouasmi\", \"pep\" or \"keep\" with a gas mixture"});
    }
    if (hybrid_two_point == TwoPointFlux::GOUASMI && (!is_mixture() || mixture.tabulated() || double_flux)) {
        throw InputError({.key = "numerics.hybrid.two_point",
                          .line = line_of(hybrid_input, "two_point"),
                          .message = !is_mixture()          ? "\"gouasmi\" is for gas mixtures"
                                     : mixture.tabulated() ? "\"gouasmi\" needs the species' thermodynamics, which a "
                                                              "flamelet gas does not have"
                                                            : "\"gouasmi\" conserves entropy with the mixture's energy, "
                                                              "which double flux does not conserve",
                          .fix = !is_mixture() ? "Use two_point = \"ranocha\" with a single gas"
                                 : mixture.tabulated() ? "Use two_point = \"keep\" with a flamelet gas"
                                                       : "Remove double_flux from [numerics], or use two_point = \"pep\""});
    }
    if (hybrid_two_point == TwoPointFlux::PEP && (reacting || mixture.tabulated())) {
        // docs/design/les.md, section 4.5: flame fronts expand hot gas into dense fresh gas, where the
        // pressure-equilibrium-preserving flux undershoots density and overshoots temperature by thousands of K
        throw InputError({.key = "numerics.hybrid.two_point",
                          .line = line_of(hybrid_input, "two_point"),
                          .message = "\"pep\" is for contacts without combustion: at flame fronts it overshoots the "
                                     "temperature (4900 K against a 1766 K burnt gas on 2 mm cells)",
                          .fix = "Use two_point = \"keep\" with [chemistry] or a flamelet gas"});
    }
    static const std::map<std::string, CentralFlux> central_fluxes = {
        {"reconstructed", CentralFlux::RECONSTRUCTED}, {"cell_averages", CentralFlux::CELL_AVERAGES}};
    // TENO's states make KEEP add kinetic energy (docs/design/les.md, section 4.4); the
    // entropy-conservative flux conserves entropy on the cells' values only
    const bool cell_default =
        teno || hybrid_two_point == TwoPointFlux::RANOCHA || hybrid_two_point == TwoPointFlux::GOUASMI;
    record_options("numerics.hybrid.central", {"cell_averages", "reconstructed"});
    const std::string central =
        find_value_or<std::string>(hybrid_input, "central", cell_default ? "cell_averages" : "reconstructed");
    if (!central_fluxes.contains(central)) {
        throw not_accepted(hybrid_input, "numerics.hybrid.central", central, {"cell_averages", "reconstructed"});
    }
    hybrid_central = central_fluxes.at(central);
    const bool conserves_entropy =
        hybrid_two_point == TwoPointFlux::RANOCHA || hybrid_two_point == TwoPointFlux::GOUASMI;
    if (entropy_stable && (!conserves_entropy || hybrid_central != CentralFlux::CELL_AVERAGES)) {
        throw InputError({.key = "numerics.hybrid.dissipation",
                          .line = line_of(hybrid_input, "dissipation"),
                          .message = "\"entropy_stable\" dissipates entropy on top of the entropy-conservative flux on "
                                     "the cells' values, and needs both",
                          .fix = std::string("Remove two_point and central from [numerics.hybrid]: their defaults with "
                                             "\"entropy_stable\" are \"") +
                                 entropy_conservative + "\" and \"cell_averages\""});
    }
    if (hybrid_two_point == TwoPointFlux::GOUASMI && hybrid_central != CentralFlux::CELL_AVERAGES) {
        throw InputError({.key = "numerics.hybrid.central",
                          .line = line_of(hybrid_input, "central"),
                          .message = "\"gouasmi\" takes the cells' values, whose species it carries itself",
                          .fix = "Remove central from [numerics.hybrid]: its default with \"gouasmi\" is "
                                 "\"cell_averages\""});
    }
    if (!(hybrid_threshold >= 0.0_r && hybrid_threshold <= 1.0_r) || !(hybrid_floor >= 0.0_r && hybrid_floor <= 1.0_r)) {
        throw InputError({.key = "numerics.hybrid",
                          .line = line_of(hybrid_input),
                          .message = "sensor_threshold and upwind_floor must be in [0, 1]",
                          .fix = "The defaults are sensor_threshold = 0.65 and upwind_floor = 0.0"});
    }
    if (!(hybrid_dilatation_scale >= 0.0_r && std::isfinite(hybrid_dilatation_scale))) {
        throw InputError({.key = "numerics.hybrid.dilatation_scale",
                          .line = line_of(hybrid_input, "dilatation_scale"),
                          .message = "must be finite and at least 0",
                          .fix = "The default is 1e-5; 0 drops epsilon"});
    }
    read_positivity_limiter(teno);
    read_error_control();
}

void Solver::read_positivity_limiter(const TENO * teno) {
    const std::optional<bool> requested = find_optional<bool>(
        input, "numerics", "positivity_limiter", "on with TENO's bound_preserving in planar single-gas runs, else off");
    positivity_requested = requested.value_or(false);
    positivity_limiter = requested.value_or(teno && teno->bound_preserving && !axisymmetric && !is_mixture());
    if (!positivity_requested) return;
    const auto error = [&](const std::string & message, const std::string & fix) {
        return InputError({.key = "numerics.positivity_limiter",
                           .line = line_of(input.at("numerics"), "positivity_limiter"),
                           .message = message,
                           .fix = fix,
                           .docs = "docs/guide/numerics.md#positivity-limiter"});
    };
    if (is_mixture()) {
        throw error("is not available for gas mixtures yet (#1672)",
                    "Remove positivity_limiter, or use gas = \"perfect\" in [physics]");
    }
    if (axisymmetric) {
        throw error("is not available for axisymmetric runs yet (#1673)",
                    "Remove positivity_limiter, or set axisymmetric = false in [physics]");
    }
    const std::string unmet = positivity_unmet();
    if (!unmet.empty()) {
        throw error("cannot keep density and pressure positive: " + unmet,
                    "Use time_integrator = \"SSPRK3\" in [numerics] and cfl = 0.5 (or less) in [run]");
    }
}

std::string Solver::positivity_unmet() const {
    const TimeIntegratorType type = time_integrator->get_type();
    if (type != TimeIntegratorType::FE && type != TimeIntegratorType::SSPRK3 && type != TimeIntegratorType::SSPRK54) {
        return TIME_INTEGRATOR_NAMES.at(type) + " is not strong stability preserving (FE, SSPRK3, SSPRK54), so its "
               "stages are not convex combinations of forward-Euler steps";
    }
    if (!use_cfl) return "the limit is cfl = 0.5, which a fixed run.dt does not promise";
    if (cfl > POSITIVITY_CFL) return "the limit is cfl = 0.5, and run.cfl is " + logging::real(static_cast<double>(cfl));
    return "";
}

void Solver::init_numerics() {
    // The case view's geometry needs no stencils
    face_reconstruction =
        make_face_reconstruction(geometry_only ? FaceReconstructionType::FIRST_ORDER : face_reconstruction_type);
    face_reconstruction->set_mesh(mesh);
    face_reconstruction->set_boundaries(boundary_data);
    if (auto * teno = dynamic_cast<TENO *>(face_reconstruction.get())) {
        configure_teno(*teno);
        teno->carried = std::exchange(carried_tables, std::nullopt);
    }
    face_reconstruction->init(face_reconstruction_table(input));
    describe_block_path();
    init_central_faces();
    flux_weights = face_reconstruction->face_quad_weights;
    flux_normals = face_reconstruction->face_quad_normals;
    if (axisymmetric) init_axisymmetric_weights();
    if (is_mixture() && !state_reader) {
        scalar_reconstruction.own_scratch = false;
        scalar_reconstruction.init(mesh, boundary_data, mixture, *face_reconstruction);
    }
    init_viscous_gradients();
    rhs_func = [this](State solution, State rhs, rtype t_stage, rtype c) {
        calc_rhs(solution, rhs, t_stage, c);
        if (particles) {
            if (particles->reads_time()) set_stage_time(t_stage, c);
            // The first stage of every integrator is the step's start, c = 0
            // calc_rhs left the least-squares gradients of the stage where the fluxes or the hybrid sensor read them
            const bool gradients_current = !is_mixture() && (physics.is_viscous() || hybrid_flux);
            particles->velocity(solution.particles, rhs.particles, W_cells, *face_reconstruction, viscous_gradient(),
                                viscous_gradients, gradients_current, c == 0.0_r, stage_time, dt,
                                recording_step ? step_dt_device() : nullptr);
            if (particles->two_way()) couple_particles(solution, rhs);
        }
    };
    if (step_controller.enabled()) {
        characteristic_start = Kokkos::View<rtype *[2]>("char_state_start", boundary_data.char_faces.extent(0));
    }
}

void Solver::read_viscous_gradients(const TENO * teno) {
    const std::string gradients = find_value_or<std::string>(input, "numerics", "viscous_gradients", "least_squares");
    record_options("numerics.viscous_gradients", {"least_squares", "reconstruction"});
    if (gradients != "least_squares" && gradients != "reconstruction") {
        throw not_accepted(input.at("numerics"), "numerics.viscous_gradients", gradients,
                           {"least_squares", "reconstruction"});
    }
    polynomial_viscous = gradients == "reconstruction";
    if (!polynomial_viscous) return;
    auto unavailable = [&](const std::string & why, const std::string & fix) {
        return viscous_gradients_unavailable(input, why, fix);
    };
    if (is_mixture() && mixture.tabulated()) {
        throw unavailable("is not available for flamelet gases yet", "Use gas = \"mixture\" or \"perfect\"");
    }
    if (!is_viscous()) {
        throw unavailable("has no effect without viscosity", "Set type = \"navier_stokes\" in [physics]");
    }
    if (teno == nullptr) {
        throw unavailable("needs the TENO reconstruction, whose polynomials it differentiates",
                          "Set type = \"TENO\" in [numerics.face_reconstruction]");
    }
    if (teno->degree < 3) {
        throw unavailable("gains nothing with TENO of order 3, whose face gradients are second order as the "
                          "least-squares ones",
                          "Set order = 4 or more in [numerics.face_reconstruction]");
    }
}

void Solver::init_viscous_gradients() const {
    if (!polynomial_viscous) return;
    if (mesh->curved_geometry) {
        throw viscous_gradients_unavailable(input, "is not available on curved meshes yet",
                                            "Use a mesh with straight faces");
    }
}

void Solver::describe_block_path() {
    // The setup report of states read from files is not shown
    if (state_reader) return;
    const uint64_t cells = comm::allreduce(face_reconstruction->n_block_cells, comm::Op::SUM);
    if (cells == 0) return;
    const uint64_t most = comm::allreduce(uint64_t(face_reconstruction->n_block_shapes), comm::Op::MAX);
    block_path_setting = logging::format("%.1f%% of the cells on the block path, ",
                                         100.0 * double(cells) / double(n_cells_global)) +
                         (is_distributed() ? "up to " + logging::count(most, "block shape") + " per rank"
                                           : logging::count(most, "block shape"));
}

void Solver::init_run_parameters() {
    if (!input.contains("run")) {
        throw InputError({.key = "run",
                          .message = "the [run] table is missing; it sets the time step and when the run stops",
                          .fix = "Add [run] with cfl = 0.5 (or a fixed dt) and t_stop or n_steps",
                          .missing = true});
    }
    const Input & run = input.at("run");
    record_alternatives("run", {{"dt"}, {"cfl"}}, true);
    if (run.contains("dt") == run.contains("cfl")) {
        throw InputError({.key = "run",
                          .line = line_of(run),
                          .message = run.contains("dt") ? "sets both dt and cfl; specify exactly one"
                                                        : "specify exactly one of dt and cfl",
                          .fix = "Use cfl (e.g. cfl = 0.5) for a time step that adapts to the flow, or dt for a "
                                 "fixed one",
                          .missing = !run.contains("dt")});
    }
    if (!run.contains("n_steps") && !run.contains("t_stop") && !run.contains("t_wall_stop")) {
        throw InputError({.key = "run",
                          .line = line_of(run),
                          .message = "nothing stops the run: specify at least one of n_steps, t_stop and t_wall_stop",
                          .fix = "Add t_stop (simulated time), n_steps or t_wall_stop (wall-clock time)",
                          .missing = true});
    }
    use_cfl = contains_optional(run, "cfl");
    if (use_cfl) {
        cfl = find_real(input, "run", "cfl", dim::none);
        if (!(cfl > 0.0_r)) {
            throw InputError({.key = "run.cfl",
                              .line = line_of(run, "cfl"),
                              .message = "must be positive",
                              .fix = "Start from cfl = 0.5; most explicit schemes are stable up to about 1"});
        }
    } else {
        dt_fixed = find_real(input, "run", "dt", dim::time);
        dt = dt_fixed;
        if (!(dt_fixed > 0.0_r)) {
            throw InputError({.key = "run.dt",
                              .line = line_of(run, "dt"),
                              .message = "must be positive",
                              .fix = "Give the time step in seconds, or use cfl for one that adapts to the flow"});
        }
    }
    triggers.read_limits(input);
    cuda_graphs = find_value_or<bool>(input, "run", "cuda_graphs", true) && !cuda_graphs_off;
    keep_last_good = find_value_or<bool>(input, "run", "keep_last_good", true);
    control_socket = find_value_or<bool>(input, "run", "control_socket", true);
    control_file_interval = find_optional<uint64_t>(input, "run", "control_file_interval", "control files are not polled");
    if (control_file_interval == 0u) {
        throw InputError({.key = "run.control_file_interval",
                          .line = line_of(run, "control_file_interval"),
                          .message = "must be positive",
                          .fix = "Leave control_file_interval out to never look for control files (before 0.12.0, 0 "
                                 "meant that)"});
    }
    step_queue_depth = find_value_or<uint64_t>(input, "run", "step_queue", 3);
    if (step_queue_depth > 64) {
        throw InputError({.key = "run.step_queue",
                          .line = line_of(input.at("run"), "step_queue"),
                          .message = "must be at most 64",
                          .fix = "A few steps ahead keep the GPU busy: use 3, or 1 to wait for every step"});
    }
}

void Solver::read_particles(region::Regions & regions) const {
    if (state_reader || !Particles::configured(input)) return;
    if (simpler) {
        throw InputError(Diagnostic{.key = "particles",
                                    .line = line_of(input.at("particles")),
                                    .message = "is not available yet with chemistry.coupling = \"simpler\"",
                                    .docs = "docs/guide/particles.md"});
    }
    Particles().read(input, regions, is_mixture() ? nullptr : &physics, mixture_model.get());
}

void Solver::init_particles(region::Regions & regions) {
    if (!Particles::configured(input)) return;
    // A restart file's particles continue, those of a remap's file relocated onto this mesh; a file without them
    // seeds them from [particles]
    std::optional<RestartArrays> restart;
    double t_begin = 0.0;
    const std::string type = find_value_or<std::string>(input, "initialize", "type", "constant");
    const bool relocate = type == "remap";
    if ((type == "restart" || relocate) && input.at("initialize").contains("file")) {
        const std::string file = find_value<std::string>(input, "initialize", "file");
        std::ifstream in(file, std::ios::binary);
        if (in) {
            RestartHeader header = read_restart_header(in, file);
            restart = std::move(header.arrays);
            t_begin = header.t;
        }
    }
    // The latest the run can stop, which sizes the slots for the particles injected until then
    double t_end = std::numeric_limits<double>::infinity();
    const Triggers::Limits & limits = triggers.limits();
    if (limits.t_stop) {
        t_end = static_cast<double>(*limits.t_stop);
    } else if (!use_cfl && limits.n_steps) {
        t_end = t_begin + static_cast<double>(*limits.n_steps) * static_cast<double>(dt_fixed);
    }
    particles = std::make_unique<Particles>();
    particles->init(input, mesh, boundary_data, is_distributed() ? &distribution : nullptr,
                    restart ? &*restart : nullptr, relocate, regions, is_mixture() ? nullptr : &physics, mixture_model.get(),
                    cell_scalars, t_begin, t_end);
    if (frame.on) particles->set_frame(frame);
    if (particles->two_way() && axisymmetric) {
        throw InputError(Diagnostic{.key = "particles.coupling",
                                    .line = line_of(input.at("particles"), "coupling"),
                                    .message = "\"two-way\" is not available in axisymmetric runs: the sources would "
                                               "need the particles' ring volumes",
                                    .fix = "Use coupling = \"one-way\", or a 2D or 3D run",
                                    .docs = "docs/guide/particles.md#two-way-coupling"});
    }
    if (particles->reads_time() && !stage_time.is_allocated()) stage_time = Kokkos::View<rtype>("stage_time");
    allocate_viscous_gradients();
    for (auto & setting : particles->settings()) mesh_setup.settings.push_back(setting);
    describe_particle_balance();
}
