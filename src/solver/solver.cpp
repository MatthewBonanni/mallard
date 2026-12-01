/**
 * @file solver.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Solver class implementation.
 * @version 0.2
 * @date 2023-12-20
 *
 * @copyright Copyright (c) 2023 Matthew Bonanni
 *
 */

#include "solver.h"
#include "boundary_coordinates.h"
#include "boundary_profiles.h"
#include "gated.h"

#include "diagnostic_code.h"
#include "input.h"
#include "setup_cache.h"

#include <algorithm>
#include <unordered_set>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#ifdef __GLIBC__
#include <malloc.h>
#endif

#include <Kokkos_Core.hpp>

#include "comm.h"
#include "common_io.h"
#include "device_comm.h"
#include "common.h"
#include "field_units.h"
#include "log.h"
#include "mesh_block.h"
#include "region_input.h"
#include "region_motion.h"
#include "partition.h"
#include "provenance.h"
#include "run_endpoint.h"
#include "run_log.h"
#include "snapshot_block.h"
#include "run_report.h"
#include "expression.h"
#include "gradient.h"
#include "viscous_flux.h"
#include "probe_fluxes.h"

Solver::Solver() {
    // Empty
}

Solver::~Solver() {
    Kokkos::fence();
    destroy_step_graph();
}

namespace {

/**
 * @brief The names of the mesh's boundary zones, sorted, on every rank (collective if
 *        distributed): a rank's part of the mesh may not touch every zone.
 */
std::vector<std::string> boundary_zone_names(Mesh & mesh, const bool distributed) {
    std::string local;
    for (const FaceZone & z : *mesh.face_zones()) {
        if (z.get_type() == FaceZoneType::BOUNDARY && z.get_name() != PARTITION_ZONE) local += z.get_name() + '\n';
    }
    std::vector<std::string> names;
    for (const std::string & part : distributed ? comm::allgather(local) : std::vector<std::string>{local}) {
        std::istringstream lines(part);
        for (std::string name; std::getline(lines, name);) names.push_back(name);
    }
    std::sort(names.begin(), names.end());
    names.erase(std::unique(names.begin(), names.end()), names.end());
    return names;
}

} // namespace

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

template <typename F>
bool Solver::independently(const std::string & element, F && f) {
    if (!collect_errors) {
        f();
        return true;
    }
    try {
        f();
        return true;
    } catch (const SetupStopped &) {
        throw;
    } catch (const std::exception &) {
        setup_errors.push_back({std::current_exception(), element});
        return false;
    }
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
        if (!state_reader) {
            init_particles(*used_regions);
            if (!geometry_only) allocate_time_stepping();
        }
        if (!geometry_only) {
            init_les();
            init_rhs_split();
        }
        statistics.init(input, species_names, *mesh, derived_selection,
                        {.chemistry = reacting,
                         .regions = used_regions.get(),
                         .distributed = is_distributed(),
                         .nccl = halo.uses_nccl()});
        init_sources(*used_regions);
        init_sponges(*used_regions);
        init_mesh_fields();
        register_data();
        init_output(*used_regions);
        init_vertex_gradient();
        init_mixture_fractions();
        init_check_inputs();
    });
    if (!geometry_only) {
        timed_phase("initial solution", [&] { init_solution(); });
        init_health();
        // A geometry-only setup is no setup for SetupCache to keep
        stages.end_rest();
    }
    setup_check_json.clear();
    if (run_log_on && !check_only) timed_phase("mesh quality and resolution", [&] { setup_check_json = setup_check(); });
    // A kept mesh keeps its setup data for the setups that take it
    if (!setup_cache) mesh->release_setup_data();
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

namespace {

/**
 * @brief Cell counts by type, faces, extent and cell size range over all ranks.
 *        Each rank counts its owned cells; a face between two ranks is counted by
 *        the rank owning the side with the lower global cell id.
 */
MeshSetup describe_mesh(const Mesh & mesh) {
    const bool distributed = mesh.n_global_cells > 0;
    const uint32_t n_owned = mesh.n_owned();
    auto owned = [&](int32_t c) { return c >= 0 && static_cast<uint32_t>(c) < n_owned; };

    constexpr int MAX_NODES = 9;
    std::array<uint64_t, MAX_NODES + 2> counts{};  // cells by node count, then faces, boundary faces
    rtype v_min = std::numeric_limits<rtype>::max(), v_max = 0.0;
    for (uint32_t i = 0; i < n_owned; i++) {
        counts[std::min<uint32_t>(mesh.h_n_nodes_of_cell(i), MAX_NODES - 1)]++;
        v_min = std::min(v_min, mesh.h_cell_volume(i));
        v_max = std::max(v_max, mesh.h_cell_volume(i));
    }
    for (uint32_t f = 0; f < mesh.n_faces; f++) {
        const int32_t a = mesh.h_cells_of_face(f, 0), b = mesh.h_cells_of_face(f, 1);
        if (b < 0) {
            counts[MAX_NODES] += owned(a);
            counts[MAX_NODES + 1] += owned(a);
        } else if (owned(a) && owned(b)) {
            counts[MAX_NODES]++;
        } else if (owned(a) != owned(b) && distributed) {
            const int32_t mine = owned(a) ? a : b, other = owned(a) ? b : a;
            counts[MAX_NODES] += mesh.h_global_cell_id[static_cast<size_t>(mine)] < mesh.h_global_cell_id[static_cast<size_t>(other)];
        }
    }
    counts = comm::allreduce(counts, comm::Op::SUM);

    std::array<rtype, 2 * N_DIM + 2> lo_hi;  // -min and max per dimension, -min and max volume
    lo_hi.fill(std::numeric_limits<rtype>::lowest());
    for (uint32_t n = 0; n < mesh.n_nodes; n++) {
        for (size_t d = 0; d < N_DIM; d++) {
            lo_hi[d] = std::max(lo_hi[d], -mesh.h_node_coords(n, d));
            lo_hi[N_DIM + d] = std::max(lo_hi[N_DIM + d], mesh.h_node_coords(n, d));
        }
    }
    lo_hi[2 * N_DIM] = -v_min;
    lo_hi[2 * N_DIM + 1] = v_max;
    lo_hi = comm::allreduce(lo_hi, comm::Op::MAX);
    v_min = -lo_hi[2 * N_DIM];
    v_max = lo_hi[2 * N_DIM + 1];

    const std::map<uint32_t, const char *> names = N_DIM == 2
        ? std::map<uint32_t, const char *>{{3, "tri"}, {4, "quad"}}
        : std::map<uint32_t, const char *>{{4, "tet"}, {5, "pyramid"}, {6, "prism"}, {8, "hex"}};
    MeshSetup m;
    for (uint32_t k = 0; k < MAX_NODES; k++) {
        if (counts[k] == 0) continue;
        const auto it = names.find(k);
        m.cells.emplace_back(it != names.end() ? std::string(it->second) : std::to_string(k) + "-node", counts[k]);
    }
    m.faces = counts[MAX_NODES];
    m.boundary_faces = counts[MAX_NODES + 1];
    for (size_t d = 0; d < N_DIM; d++) {
        m.lo[d] = static_cast<double>(-lo_hi[d]);
        m.hi[d] = static_cast<double>(lo_hi[N_DIM + d]);
    }
    m.size_min = static_cast<double>(v_min);
    m.size_max = static_cast<double>(v_max);
    return m;
}

/** @brief Mesh::n_state_faces of a distributed mesh, with the image faces of its faces. */
uint32_t count_state_faces(const Mesh & mesh, const BoundaryData & boundaries) {
    uint32_t n = mesh.n_state_faces();
    const BoundaryData::HostImages images = boundaries.host_images();
    for (uint32_t f = 0; f < n && f < images.face.size(); f++) {
        if (images.face[f] >= 0) n = std::max(n, static_cast<uint32_t>(images.face[f]) + 1);
    }
    return n;
}

} // namespace

bool writes_variable(const Input & input, const std::string & name) {
    if (!contains_optional(input, "write_data")) return false;
    const auto outputs = find_value<std::vector<Input>>(input, "write_data");
    for (const auto & output : outputs) {
        if (!output.contains("fields")) continue;
        const auto variables = find_value<std::vector<std::string>>(output, "fields");
        if (std::find(variables.begin(), variables.end(), name) != variables.end()) return true;
    }
    return false;
}

bool Solver::samples_points() const {
    if (contains_optional(input, "probes")) {
        for (const auto & entry : find_value<std::vector<Input>>(input, "probes")) {
            if (entry.contains("sampling") && entry.at("sampling").is_string() &&
                entry.at("sampling").as_string() == "point") {
                return true;
            }
        }
    }
    if (contains_optional(input, "write_data")) {
        // Every entry that can write a high-order view and does not turn it off
        for (const auto & entry : find_value<std::vector<Input>>(input, "write_data")) {
            const bool off = entry.contains("high_order") && entry.at("high_order").is_boolean() &&
                             !entry.at("high_order").as_boolean();
            const std::string format =
                entry.contains("format") && entry.at("format").is_string() ? entry.at("format").as_string() : "";
            if (!off && format != "restart" && format != "xdmf") return true;
        }
    }
    return false;
}

void Solver::init_mesh() {
    const std::string type = find_value_or<std::string>(input, "mesh", "type", "file");
    curved::Surfaces surfaces;
    if (!is_distributed()) {
        mesh = std::make_shared<Mesh>();
        mesh->init(input);
        surfaces = curved::surfaces_of_mesh(*mesh, input);
    } else {
        if (halo_layers == 0) {
            // A TENO cache records the halo depth its stencils need, which spares
            // the setup pass that would otherwise find it out
            const Input reconstruction =
                toml::find_or(input, "numerics", "face_reconstruction", Input(Input::table_type{}));
            const bool teno = find_value_or<std::string>(reconstruction, "type", "FO") == "TENO";
            const int cached =
                comm::allreduce(teno ? int(TENO::cached_halo_layers(reconstruction)) : 0, comm::Op::MAX);
            halo_layers = std::max(base_halo_layers(), cached);
        }
        // The block is freed before the Mesh is built, so a deeper halo (see
        // halo_too_shallow) reads it again; it keeps the partition
        DistributedMesh setup(read_mesh_block(input), Mesh::periodic_pairs(input));
        if (!block_owners) {
            block_owners = partitioner == "graph"         ? partition_graph(setup, comm::size())
                         : partitioner == "multijagged" ? partition_multijagged(setup, comm::size())
                                                        : partition_hilbert(setup, comm::size());
        }
        setup.distribute(*block_owners);
        surfaces = curved::surfaces_of_block(setup.mesh_block(), input);
        mesh = std::move(setup).build_local_mesh(halo_layers, distribution, cell_numbering_of_input(input));
        if (nccl_exchange && !comm::nccl_available()) {
            throw InputError({.key = "parallel.halo_exchange",
                              .line = line_of(input.at("parallel"), "halo_exchange"),
                              .message = "\"nccl\" needs a build with NCCL, and this one has none",
                              .fix = "Set halo_exchange = \"mpi\", or rebuild with -DMallard_ENABLE_NCCL=ON",
                              .docs = "docs/guide/parallel.md#mpi"});
        }
        halo = HaloExchange(distribution, nccl_exchange);
    }
    mesh->apply_curved(surfaces);
    if (is_distributed()) curved_surfaces = std::move(surfaces);
    mesh_setup = describe_mesh(*mesh);
    Settings & mesh_settings = mesh_setup.settings;
    mesh_settings.emplace_back("Type", type == "file" ? "file " + find_value_or<std::string>(input, "mesh", "filename",
                                                                                               "mesh.msh")
                                                      : type);
    const MeshTransform transform = mesh_transform(input);
    if (!transform.is_identity()) mesh_settings.emplace_back("Transform", transform.description);
    const Stretching stretching = mesh_stretching(input);
    if (stretching != Stretching{}) {
        std::string text;
        FOR_I_DIM text += (i ? ", " : "[") + logging::real(double(stretching[i]));
        mesh_settings.emplace_back("Stretching", text + "] (tanh, toward both ends)");
    }
    n_cells_global = comm::allreduce(uint64_t(mesh->n_owned()), comm::Op::SUM);
    if (is_distributed()) {
        const uint64_t n_owned = distribution.n_owned;
        const uint64_t n_halo = mesh->n_cells - distribution.n_owned;
        const uint64_t min_owned = comm::allreduce(n_owned, comm::Op::MIN);
        const uint64_t max_owned = comm::allreduce(n_owned, comm::Op::MAX);
        const uint64_t max_halo = comm::allreduce(n_halo, comm::Op::MAX);
        mesh_setup.partition = MeshSetup::Partition{.partitioner = partitioner == "graph"         ? "graph (KaMinPar)"
                                                                   : partitioner == "multijagged" ? "multi-jagged"
                                                                                                  : "Hilbert curve",
                                                    .exchange = halo.uses_nccl() ? "NCCL" : "MPI",
                                                    .ranks = comm::size(),
                                                    .halo_layers = halo_layers,
                                                    .owned_min = min_owned,
                                                    .owned_max = max_owned,
                                                    .halo_max = max_halo};
    }
    {
        const CellOrderChoice & choice = mesh->cell_order_choice;
        const bool hilbert = choice.order == CellOrder::HILBERT;
        std::string text = hilbert ? "Hilbert curve" : "input order";
        if (is_distributed()) {
            const int n_hilbert = comm::allreduce(int(hilbert), comm::Op::SUM);
            if (n_hilbert > 0 && n_hilbert < comm::size()) {
                text = logging::format("Hilbert curve on %d of %d ranks, input order on the others", n_hilbert, comm::size());
            } else {
                text = n_hilbert > 0 ? "Hilbert curve" : "input order";
            }
        } else if (choice.input_lines > 0.0) {
            text += logging::format(" (auto: %.3g cache lines per cell, %.3g %s)",
                                    hilbert ? choice.hilbert_lines : choice.input_lines,
                                    hilbert ? choice.input_lines : choice.hilbert_lines,
                                    hilbert ? "in the input order" : "along the Hilbert curve");
        }
        std::array<uint64_t, 2> blocks = {mesh->structured_blocks.size(), 0};
        for (const StructuredBlock & block : mesh->structured_blocks) {
            uint64_t cells = 1;
            for (uint32_t e : block.n) cells *= e;
            blocks[1] += cells;
        }
        blocks = comm::allreduce(blocks, comm::Op::SUM);
        if (blocks[0] > 0) {
            text += logging::format(", structured blocks first (%llu %s, %.1f%% of the cells)",
                                    static_cast<unsigned long long>(blocks[0]), blocks[0] == 1 ? "block" : "blocks",
                                    100.0 * double(blocks[1]) / double(n_cells_global));
        }
        mesh_settings.emplace_back("Cell order", text);
    }
    if (mesh->curved_geometry) {
        // Curved boundary faces of owned cells, and curved faces in all
        uint64_t counts[2] = {0, 0};
        for (uint32_t f = 0; f < mesh->n_faces; f++) {
            if (!mesh->curved_geometry->face_is_curved(f) || uint32_t(mesh->h_cells_of_face(f, 0)) >= mesh->n_owned()) continue;
            counts[0] += mesh->h_cells_of_face(f, 1) < 0;
            counts[1]++;
        }
        const auto total = comm::allreduce(std::array<uint64_t, 2>{counts[0], counts[1]}, comm::Op::SUM);
        std::string text = logging::count(total[0], "boundary face");
        if (N_DIM == 3) text += " (" + logging::count(total[1], "curved face") + ")";
        uint64_t n_high_order = 0;
        for (const auto & face : surfaces.faces) n_high_order += face.shape < 0;
        if (n_high_order > 0) text += ", high-order faces from the mesh file";
        for (const auto & shape : surfaces.shapes) text += ", " + shape.zone + " projected";
        mesh_settings.emplace_back("Curved boundary", text);
    }
    if (axisymmetric) {
        if (mesh->is_rotational()) {
            throw InputError({.key = "physics.axisymmetric",
                              .line = line_of(input.at("physics"), "axisymmetric"),
                              .message = "rotational periodicity is not supported in axisymmetric runs",
                              .fix = "Remove the angle of the [[periodic]] pair, or run in 3D",
                              .docs = "docs/input.md#axisymmetric-flows"});
        }
        for (const auto & translation : mesh->periodic_translations) {
            if (translation[1] != 0.0_r) {
                throw InputError({.key = "physics.axisymmetric",
                                  .line = line_of(input.at("physics"), "axisymmetric"),
                                  .message = "the mesh is periodic in y, which is the radius of an axisymmetric run",
                                  .fix = "Remove the periodicity in y",
                                  .docs = "docs/input.md#axisymmetric-flows"});
            }
        }
        mesh->make_axisymmetric();
        mesh_setup.settings.emplace_back("Geometry", "axisymmetric about the x axis (y = r), per radian");
    }
    if (mesh->curved_geometry && is_distributed()) exchange_halo_geometry();
    mesh->copy_host_to_device();
}

void Solver::exchange_halo_geometry() {
    // Centroid and volume in the flow block, the axisymmetric measure and covariance as species columns
    const uint32_t n_revolved = mesh->axisymmetric ? 4 : 0;
    const State geometry("halo_geometry", mesh->n_cells, n_revolved);
    auto h_flow = Kokkos::create_mirror_view(geometry.flow);
    auto h_revolved = Kokkos::create_mirror_view(geometry.species);
    for (uint32_t c = 0; c < mesh->n_owned(); c++) {
        FOR_I_DIM h_flow(c, i) = mesh->h_cell_coords(c, i);
        h_flow(c, N_DIM) = mesh->h_cell_volume(c);
        if (n_revolved == 0) continue;
        h_revolved(c, 0) = mesh->h_cell_measure(c);
        for (uint32_t k = 0; k < 3; k++) h_revolved(c, k + 1) = mesh->h_cell_covariance(c, k);
    }
    Kokkos::deep_copy(geometry.flow, h_flow);
    Kokkos::deep_copy(geometry.species, h_revolved);
    halo.exchange(geometry);
    Kokkos::deep_copy(h_flow, geometry.flow);
    Kokkos::deep_copy(h_revolved, geometry.species);
    for (uint32_t c = mesh->n_owned(); c < mesh->n_cells; c++) {
        FOR_I_DIM mesh->h_cell_coords(c, i) = h_flow(c, i);
        mesh->h_cell_volume(c) = h_flow(c, N_DIM);
        if (n_revolved == 0) continue;
        mesh->h_cell_measure(c) = h_revolved(c, 0);
        for (uint32_t k = 0; k < 3; k++) mesh->h_cell_covariance(c, k) = h_revolved(c, k + 1);
    }
}

int Solver::base_halo_layers() const {
    const std::string type = find_value_or<std::string>(
        toml::find_or(input, "numerics", "face_reconstruction", Input(Input::table_type{})), "type", "FO");
    // Faces between owned and halo-layer-1 cells need the layer-1 reconstruction,
    // which reads one more layer (MUSCL gradients and limiters, viscous gradients)
    const bool viscous = find_value_or<std::string>(input, "physics", "type", "euler") == "navier_stokes";
    // The hybrid flux's sensor reads the velocity gradients of halo-layer-1 cells too
    const bool hybrid = find_value_or<std::string>(input, "numerics", "convective_flux", "riemann") == "hybrid";
    // Fields of the velocity gradient in conditions read it in the cells' vertex neighbors
    return (type == "FO" && !viscous && !hybrid && !region::conditions_read_gradients(input)) ? 1 : 2;
}

void Solver::trim_halo() {
    // The deep TENO halo holds every cell the stencil searches visited, so that
    // stencils match the serial ones; the time loop needs only the cells the
    // stencils kept, and the layers the other kernels read
    const auto * teno = dynamic_cast<const TENO *>(face_reconstruction.get());
    if (!is_distributed() || teno == nullptr) return;
    // Owned cells' stencils, or with exchanges_partition_faces() and halo layer 1 not reconstructed, owned cells'
    // and those of the halo image cells of transmissive faces without an image face (image_point_values)
    const bool own_faces = exchanges_partition_faces();
    std::vector<uint8_t> reconstructed(mesh->n_cells, 0);
    std::fill_n(reconstructed.begin(), own_faces ? mesh->n_owned() : mesh->n_reconstructed(), uint8_t(1));
    if (own_faces) {
        for (const uint32_t c : face_reconstruction->halo_image_cells()) reconstructed[c] = 1;
    }
    std::vector<uint8_t> needed = teno->stencil_cells(reconstructed);
    const int base = base_halo_layers();
    for (uint32_t c = 0; c < mesh->n_cells; c++) needed[c] = needed[c] || distribution.layer[c] <= base;
    // Image neighbors of the cells whose gradients are read
    if (boundary_data.image_neighbors.extent(0) > 0) {
        auto offsets = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), boundary_data.image_neighbor_offsets);
        auto neighbors = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), boundary_data.image_neighbors);
        for (uint32_t c = 0; c < mesh->n_cells; c++) {
            if (distribution.layer[c] > 1) continue;
            for (uint32_t k = offsets(c); k < offsets(c + 1); k++) needed[neighbors(k)] = 1;
        }
    }
    // Wall-model points: their cells and the vertex neighbors their gradients read
    for (const uint32_t c : wall_model_points.cells) {
        needed[c] = 1;
        const VertexNeighbors & neighbors = mesh->vertex_neighbors();
        for (uint32_t k = neighbors.h_offsets(c); k < neighbors.h_offsets(c + 1); k++) needed[neighbors.h_cells(k)] = 1;
    }
    trim_halo_exchange(distribution, needed);
    halo = HaloExchange(distribution, halo.uses_nccl());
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

void Solver::describe_partition_surface() {
    if (!is_distributed()) return;
    const uint32_t n_owned = distribution.n_owned;
    uint64_t cut = 0;
    for (uint32_t f = 0; f < mesh->n_faces; f++) {
        const int32_t a = mesh->h_cells_of_face(f, 0), b = mesh->h_cells_of_face(f, 1);
        cut += b >= 0 && (static_cast<uint32_t>(a) < n_owned) != (static_cast<uint32_t>(b) < n_owned);
    }
    uint64_t layer1 = 0;
    for (uint32_t c = n_owned; c < mesh->n_cells; c++) layer1 += distribution.layer[c] == 1;
    uint64_t received = 0;
    for (const auto & cells : distribution.recv_cells) received += cells.size();
    const std::array<uint64_t, 3> local{cut, layer1, received};
    const auto total = comm::allreduce(local, comm::Op::SUM);
    const auto most = comm::allreduce(local, comm::Op::MAX);
    MeshSetup::Partition & p = *mesh_setup.partition;
    p.cut_faces = total[0] / 2;
    p.layer1_max = most[1];
    p.layer1_all = total[1];
    p.received_max = most[2];
    p.received_all = total[2];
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

bool Solver::halo_too_shallow(const TENO * teno) {
    if (!is_distributed()) return false;
    // Every rank takes part in the reduction below, also those without image neighbors
    const bool images = comm::allreduce(int(boundary_data.image_neighbors.extent(0) > 0), comm::Op::MAX) > 0;
    if (teno == nullptr && !wall_model_on && !images) return false;
    // The stencil searches of the cells with TENO tables must see every layer
    // they visited, so stencils match the serial ones exactly
    int needed = 0;
    for (uint32_t r = 0; teno && r < teno->n_rows(); r++) {
        needed = std::max(needed, distribution.layer[teno->cell_of_row(r)] + teno->gather_depth[r] + 1);
    }
    // The same for the gradient stencils that continue across extrapolation boundaries
    for (uint32_t c = 0; !image_reach.empty() && c < mesh->n_cells; c++) {
        if (distribution.layer[c] <= 1) needed = std::max(needed, distribution.layer[c] + image_reach[c]);
    }
    // The wall model's exchange and edge points must lie in cells with complete gradient stencils
    needed = std::max(needed, wall_model_points.needed_layers);
    needed = comm::allreduce(needed, comm::Op::MAX);
    if (needed <= halo_layers) return false;
    halo_layers = needed;
    return true;
}

bool Solver::exchanges_partition_faces() const {
    return is_distributed() && !is_mixture() && face_reconstruction->exchanges_partition_faces();
}

void Solver::init_rhs_split() {
    const uint32_t n_owned = mesh->n_owned();
    auto owned = [&](int32_t c) { return c >= 0 && c < static_cast<int32_t>(n_owned); };
    std::vector<uint32_t> faces;
    for (uint32_t f = 0; f < mesh->n_faces; f++) {
        if (owned(mesh->h_cells_of_face(f, 0)) || owned(mesh->h_cells_of_face(f, 1))) faces.push_back(f);
    }
    rhs_faces = IndexSet::of(faces, "rhs_faces");

    const bool own_faces = exchanges_partition_faces();
    if (own_faces) {
        // Fluxes read the halo side of partition faces, and transmissive
        // boundary faces read a side of their image face, which may be a halo cell's
        const BoundaryData::HostImages images = boundary_data.host_images();
        std::vector<uint32_t> local, remote;
        std::vector<RemoteFaceSide> needed;
        std::vector<bool> requested(2 * size_t(mesh->n_faces), false);
        auto need = [&](uint32_t f, int32_t c) {
            const size_t k = 2 * size_t(f) + (mesh->h_cells_of_face(f, 0) == c ? 0 : 1);
            if (requested[k]) return;
            requested[k] = true;
            needed.push_back({f, static_cast<uint32_t>(c)});
        };
        for (const uint32_t f : faces) {
            const int32_t c0 = mesh->h_cells_of_face(f, 0), c1 = mesh->h_cells_of_face(f, 1);
            bool waits = c1 >= 0 && owned(c0) != owned(c1);
            if (waits) need(f, owned(c0) ? c1 : c0);
            if (c1 < 0 && images.face[f] >= 0) {
                const uint32_t g = static_cast<uint32_t>(images.face[f]);
                const int32_t c = mesh->h_cells_of_face(g, images.side[f]);
                if (!owned(c)) {
                    need(g, c);
                    waits = true;
                }
            }
            (waits ? remote : local).push_back(f);
        }
        local_faces = IndexSet::of(local, "local_faces");
        partition_faces = IndexSet::of(remote, "partition_faces");
        const FacePlan plan = plan_face_exchange(distribution, *mesh, needed);
        face_exchange = FaceExchange(plan, static_cast<uint8_t>(face_solution.extent(1)), halo.uses_nccl());
        if (polynomial_viscous) init_polynomial_exchange(plan, needed);
    } else if (polynomial_viscous) {
        allocate_polynomials(mesh->n_reconstructed());
    }

    // Early: the cells independent of the halo among [0, n_interior()), where the numbering puts them
    std::vector<uint32_t> early, late;
    if (halo.active()) early = face_reconstruction->cells_independent_of_halo(n_owned);
    early.erase(std::lower_bound(early.begin(), early.end(), mesh->n_interior()), early.end());
    if (early.empty() && !(own_faces && halo.active())) return;
    std::vector<bool> is_early(mesh->n_cells, false);
    for (uint32_t c : early) is_early[c] = true;
    for (uint32_t c = 0; c < (own_faces ? n_owned : mesh->n_reconstructed()); c++) {
        if (!is_early[c]) late.push_back(c);
    }
    early_cells = IndexSet::of(early, "rhs_cells");
    late_cells = IndexSet::of(late, "rhs_cells");
    // Host backends run kernels to completion anyway; on devices the early cells get their own stream
    if constexpr (!Kokkos::SpaceAccessibility<Kokkos::HostSpace,
                                              Kokkos::DefaultExecutionSpace::memory_space>::accessible) {
        // Without early cells nothing forks overlap_space into a step graph's capture, and joining a stream
        // outside the capture invalidates it
        overlap_space = !early.empty() ? Kokkos::Experimental::partition_space(Kokkos::DefaultExecutionSpace(), 1)[0]
                                       : Kokkos::DefaultExecutionSpace();
        if (own_faces) comm_space = comm::high_priority_space();
    }
}

void Solver::allocate_polynomials(const uint32_t n_cells) {
    auto & teno = dynamic_cast<TENO &>(*face_reconstruction);
    teno.polynomials = Kokkos::View<rtype **[2][N_CONSERVATIVE]>("viscous_polynomials", (n_cells + 1) / 2,
                                                                 teno.n_dof_large);
}

void Solver::init_polynomial_exchange(const FacePlan & faces, const std::vector<RemoteFaceSide> & needed) {
    // Rows of cell c are (c / 2, side c % 2) of the polynomials: a FaceExchange of NK points per side sends them
    uint32_t n = mesh->n_reconstructed();
    for (const RemoteFaceSide & r : needed) n = std::max(n, r.cell + 1);
    allocate_polynomials(n);
    auto rows = [&](const std::vector<std::vector<uint32_t>> & face_lists,
                    const std::vector<std::vector<uint8_t>> & side_lists, std::vector<std::vector<uint32_t>> & row_lists,
                    std::vector<std::vector<uint8_t>> & lane_lists, std::vector<std::vector<uint64_t>> & global) {
        row_lists.assign(face_lists.size(), {});
        lane_lists.assign(face_lists.size(), {});
        global.assign(face_lists.size(), {});
        // Both ends list a neighbor's cells in the same order, so each keeps the first of repeated cells
        for (size_t k = 0; k < face_lists.size(); k++) {
            std::unordered_set<uint32_t> seen;
            for (size_t j = 0; j < face_lists[k].size(); j++) {
                const uint32_t c = static_cast<uint32_t>(mesh->h_cells_of_face(face_lists[k][j], side_lists[k][j]));
                if (!seen.insert(c).second) continue;
                row_lists[k].push_back(c >> 1);
                lane_lists[k].push_back(static_cast<uint8_t>(c & 1u));
                global[k].push_back(mesh->h_global_cell(c));
            }
        }
    };
    FacePlan plan;
    plan.neighbors = faces.neighbors;
    std::vector<std::vector<uint64_t>> send_cells, recv_cells;
    rows(faces.send_faces, faces.send_sides, plan.send_faces, plan.send_sides, send_cells);
    rows(faces.recv_faces, faces.recv_sides, plan.recv_faces, plan.recv_sides, recv_cells);
    // That order is the plan's: check once that each neighbor sends the cells, in the order, this rank expects
    std::vector<std::vector<uint64_t>> to_rank(static_cast<size_t>(comm::size()));
    for (size_t k = 0; k < plan.neighbors.size(); k++) to_rank[static_cast<size_t>(plan.neighbors[k])] = send_cells[k];
    const auto from_rank = comm::alltoallv(to_rank);
    for (size_t k = 0; k < plan.neighbors.size(); k++) {
        if (from_rank[static_cast<size_t>(plan.neighbors[k])] != recv_cells[k]) {
            throw std::logic_error("init_polynomial_exchange: rank " + std::to_string(plan.neighbors[k]) +
                                   " sends other cells than rank " + std::to_string(comm::rank()) + " expects");
        }
    }
    const auto & teno = dynamic_cast<const TENO &>(*face_reconstruction);
    polynomial_exchange = FaceExchange(plan, teno.n_dof_large, halo.uses_nccl(), 2);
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
    if (gas == "flamelet") check_flamelet_input();
    mixture_model = std::make_shared<MixtureModel>(gas == "flamelet" ? MixtureModel::flamelet_from_input(input)
                                                                      : MixtureModel::from_input(input));
    mixture = mixture_model->device();
    species_names = mixture_model->species_names();
    physics = Euler();
    init_chemistry();
    init_radiation();
}

std::vector<CheckUnassigned> Solver::zones_without_condition(const std::vector<int32_t> & face_bc) const {
    std::vector<int32_t> local;  // "zone=faces;" of this rank's owned boundary faces, as characters
    for (const FaceZone & zone : *mesh->face_zones()) {
        if (zone.get_type() != FaceZoneType::BOUNDARY) continue;
        uint64_t n = 0;
        for (uint32_t i = 0; i < zone.n_faces(); i++) {
            const uint32_t f = zone.h_faces(i);
            n += face_bc[f] < 0 && static_cast<uint32_t>(mesh->h_cells_of_face(f, 0)) < mesh->n_owned();
        }
        if (n == 0) continue;
        for (const char c : zone.get_name() + "=" + std::to_string(n) + ";") local.push_back(c);
    }
    const std::vector<int32_t> all = is_distributed() ? comm::allgatherv(local) : local;
    std::map<std::string, uint64_t> faces;
    std::string entry;
    for (const int32_t c : all) {
        if (c != ';') {
            entry += static_cast<char>(c);
            continue;
        }
        const size_t eq = entry.rfind('=');
        faces[entry.substr(0, eq)] += std::stoull(entry.substr(eq + 1));
        entry.clear();
    }
    std::vector<CheckUnassigned> out;
    for (const auto & [zone, n] : faces) out.push_back({zone, n});
    return out;
}

void Solver::check_frames(CheckReport & r) const {
    const std::vector<Input> entries =
        contains_optional(input, "boundaries") ? find_value<std::vector<Input>>(input, "boundaries") : std::vector<Input>{};
    for (size_t i = 0; i < boundary_summary.size() && i < entries.size(); i++) {
        CheckFrame f;
        f.zone = boundary_summary[i].zone;
        f.entry = "boundaries[name = \"" + f.zone + "\"]";
        try {
            const BoundaryFrame b = boundary_frame(*mesh, boundary_entry_faces[i], entries[i], f.entry, is_distributed());
            f.shape = b.shape;
            f.origin = b.origin;
            f.u_direction = b.u_direction;
            f.normal = b.normal;
            f.length = b.length;
            f.width = b.width;
        } catch (const InputError & e) {
            f.error = e.diagnostic.message.empty() ? e.what() : e.diagnostic.message;
        }
        r.frames.push_back(f);
    }
}

void Solver::read_boundaries() {
    const std::vector<Input> input_boundaries =
        contains_optional(input, "boundaries") ? find_value<std::vector<Input>>(input, "boundaries")
                                               : std::vector<Input>{};
    boundary_entries.clear();
    for (size_t i_bc = 0; i_bc < input_boundaries.size(); i_bc++) {
        const Input & bound = input_boundaries[i_bc];
        BoundaryEntry & e = boundary_entries.emplace_back();
        const std::string entry = "boundaries[" + std::to_string(i_bc) + "]";
        independently(entry, [&] {
            if (!bound.contains("name")) {
                throw missing_key(bound, entry + ".name",
                                  "Add name = \"...\": the mesh zone this condition applies to");
            }
            const std::string name = find_value<std::string>(bound, "name");
            const std::string where_name = "boundaries[name = \"" + name + "\"]";
            e.name = name;
            e.where_name = where_name;
            if (!bound.contains("type")) {
                std::vector<std::string> types;
                for (const auto & entry_type : BOUNDARY_TYPES) types.push_back(entry_type.first);
                std::sort(types.begin(), types.end());
                Diagnostic d = missing_key(bound, where_name + ".type").diagnostic;
                d.valid = types;
                d.fix = "Add type = \"...\"";
                d.docs = "docs/guide/boundary_conditions.md#available-boundary-conditions";
                throw InputError(d);
            }
            e.profiles = std::make_shared<const BoundaryProfiles>(bound, where_name);
            e.bc = BoundaryCondition::from_input(bound, physics);
            if (bound.contains("wall_model")) {
                e.wall_model = WallModelSpec::from_input(bound.at("wall_model"), e.bc, where_name + ".wall_model");
                e.bc.modeled = true;
            }
            // Optional filter selecting part of the zone by face centroid
            if (contains_optional(bound, "where")) {
                e.where = std::make_shared<const Expression>(where_name + ".where", line_of(bound, "where"),
                                                             find_value<std::string>(bound, "where"));
            }
            if (e.bc.type == BoundaryType::DIRICHLET) {
                for (const char * key : {"rho", "u", "p"}) {
                    if (!bound.contains(key)) throw missing_key(bound, where_name + "." + key);
                }
                if (!bound.at("u").is_array() || bound.at("u").as_array().size() != N_DIM) {
                    throw InputError({.key = where_name + ".u",
                                      .line = line_of(bound, "u"),
                                      .message = "must be an array of " + std::to_string(N_DIM) + " components",
                                      .fix = N_DIM == 3 ? "Write u = [ux, uy, uz]" : "Write u = [ux, uy]"});
                }
                const auto & u = bound.at("u").as_array();
                auto add_state = [&](const Input & v, const std::string & field, const Dimension & dimension) {
                    e.dirichlet.push_back(std::make_shared<const kexpr::Program>(compile_expression(
                        where_name + field, line_of(v), quantity_or_expression(v, where_name + field, dimension),
                        BoundaryValue::variables(bound), BoundaryValue::hint, boundary_variable::FIRST_LOCAL)));
                };
                add_state(bound.at("rho"), ".rho", dim::density);
                FOR_I_DIM add_state(u[i], ".u[" + std::to_string(i) + "]", dim::velocity);
                add_state(bound.at("p"), ".p", dim::pressure);
            }
            e.fields = std::make_shared<BoundaryFields>(bound, e.bc, where_name);
            e.coordinates = local_coordinates_used(bound);
            for (const uint16_t i : e.profiles->coordinates_used()) {
                if (std::find(e.coordinates.begin(), e.coordinates.end(), i) == e.coordinates.end()) {
                    e.coordinates.push_back(i);
                }
            }
            std::sort(e.coordinates.begin(), e.coordinates.end());
            bool reads_n = false, reads_patch = false;
            for (const uint16_t i : e.coordinates) {
                const bool wall = i == boundary_variable::N || i == boundary_variable::N_M;
                reads_n = reads_n || wall;
                reads_patch = reads_patch || !wall;
            }
            auto unused_key = [&](const std::string & key, const std::string & what) {
                return InputError({.key = where_name + "." + key, .line = line_of(bound, key),
                                   .message = "no expression of the entry reads " + what + ", so " + key +
                                              " has no effect",
                                   .fix = "Remove " + key + ", or write a value in the local coordinates",
                                   .docs = "docs/guide/boundary_conditions.md#local-coordinates"});
            };
            if (bound.contains("walls")) {
                if (!reads_n) throw unused_key("walls", "the wall distance n");
                e.walls = find_value<std::vector<std::string>>(bound, "walls");
                if (e.walls.empty()) {
                    throw InputError({.key = where_name + ".walls", .line = line_of(bound, "walls"),
                                      .message = "the list of zones is empty",
                                      .fix = "Name the zones n measures the distance from, or remove walls to "
                                             "measure from every wall entry",
                                      .docs = "docs/guide/boundary_conditions.md#local-coordinates"});
                }
            }
            for (const char * key : {"corners", "origin", "toward"}) {
                if (!bound.contains(key)) continue;
                if (N_DIM == 2 && std::string(key) != "origin") {
                    throw InputError({.key = where_name + "." + key, .line = line_of(bound, key),
                                      .message = std::string(key) == "corners"
                                                     ? "a 2D boundary is a curve, which has two ends and no corners"
                                                     : "a 2D boundary is a curve: origin alone says which end u "
                                                       "starts from",
                                      .fix = "Remove " + std::string(key) +
                                             ": u runs along the boundary from 0 to 1, from the end nearest to "
                                             "origin = [x, y] if that is given",
                                      .docs = "docs/guide/boundary_conditions.md#local-coordinates"});
                }
                if (!reads_patch) throw unused_key(key, "u or v");
            }
            read_patch_points(bound, where_name);  // read again with the faces, in local_coordinates
            e.mass_flow = read_mass_flow(bound, e.bc, where_name);
            if (is_mixture()) read_mixture_boundary(bound, e);
            if (e.bc.type == BoundaryType::INLET_STATE && e.bc.is_characteristic()) {
                e.inlet = std::make_shared<const InletProfile>(bound, where_name);
                if (InletProfile::turbulent(bound)) e.turbulence = SyntheticInflow::read(bound, where_name);
            }
        });
    }
}

void Solver::init_boundaries() {
    // A fully periodic mesh has no boundary faces
    const std::vector<Input> input_boundaries =
        contains_optional(input, "boundaries") ? find_value<std::vector<Input>>(input, "boundaries")
                                     : std::vector<Input>{};
    std::vector<int32_t> face_bc(mesh->n_faces, -1);
    std::vector<BoundaryCondition> bcs;
    boundary_summary.clear();
    boundary_entry_faces.clear();
    wall_model_specs.clear();
    std::vector<DirichletBoundary> dirichlet_boundaries;
    average_pressure_outlets.clear();
    // Faces of inlet_state boundaries whose composition varies along them, as (boundary, face):
    // each face gets its own copy of the condition, appended after the input's
    std::vector<std::array<uint32_t, 2>> profiled_faces;
    // Mass-flow inlets with a mass flux varying along them: the flux of each profiled face, else NaN
    std::vector<double> profiled_flux;
    // Faces of each inlet_state with nscbc on this rank, by input boundary
    std::vector<std::pair<size_t, std::vector<uint32_t>>> inlets;
    // Mass-flow inlets whose profile depends on t, by input boundary
    std::vector<std::pair<size_t, MassFlowProfile>> mass_flow_profiles;
    boundary_fields.assign(input_boundaries.size(), nullptr);
    boundary_composition.assign(input_boundaries.size(), nullptr);
    field_faces.clear();
    timed_fields = TimedBoundaryFields();
    boundary_points.clear();
    // The faces n measures from without walls = [...]: those of every wall entry, gathered once if some entry needs them
    std::optional<WallDistance> default_walls;
    auto default_wall_distance = [&]() -> const WallDistance & {
        if (default_walls) return *default_walls;
        std::vector<uint32_t> faces;
        for (const BoundaryEntry & b : boundary_entries) {
            const BoundaryType type = b.bc.type;
            if (type != BoundaryType::WALL_ADIABATIC && type != BoundaryType::WALL_ISOTHERMAL &&
                type != BoundaryType::WALL_HEAT_FLUX) {
                continue;
            }
            const FaceZone * z = mesh->get_face_zone(b.name);
            if (z == nullptr || z->get_type() != FaceZoneType::BOUNDARY) continue;
            std::vector<uint32_t> zone_faces(z->n_faces());
            for (uint32_t i = 0; i < z->n_faces(); i++) zone_faces[i] = z->h_faces(i);
            std::vector<double> keep(zone_faces.size(), 1.0);
            if (b.where) keep = evaluate_at({b.where.get()}, mesh->face_coords, zone_faces);
            for (size_t k = 0; k < zone_faces.size(); k++) {
                if (keep[k] != 0.0) faces.push_back(zone_faces[k]);
            }
        }
        default_walls.emplace(*mesh, faces, is_distributed());
        return *default_walls;
    };

    for (size_t i_bc = 0; i_bc < input_boundaries.size(); i_bc++) {
        const Input & bound = input_boundaries[i_bc];
        const BoundaryEntry & e = boundary_entries[i_bc];
        const std::string & name = e.name;
        const std::string & where_name = e.where_name;
        FaceZone * zone = nullptr;
        const bool found = independently("boundaries[" + std::to_string(i_bc) + "]", [&] {
            const auto & periodic = mesh->periodic_zones;
            if (std::find(periodic.begin(), periodic.end(), name) != periodic.end()) {
                throw InputError({.key = where_name,
                                  .line = line_of(bound),
                                  .message = "zone \"" + name + "\" is periodic, so it takes no condition",
                                  .fix = "Remove this [[boundaries]] entry, or the periodic pairing of the zone",
                                  .docs = "docs/guide/meshes.md#periodic-boundaries"});
            }
            zone = mesh->get_face_zone(name);
            if (zone != nullptr && zone->get_type() != FaceZoneType::BOUNDARY) zone = nullptr;
            // A rank's part of the mesh may not touch every zone
            if (comm::allreduce(uint32_t(zone != nullptr), comm::Op::SUM) == 0) {
                const std::vector<std::string> names = boundary_zone_names(*mesh, is_distributed());
                throw InputError({.key = where_name + ".name",
                                  .line = line_of(bound, "name"),
                                  .message = "the mesh has no boundary zone \"" + name + "\"",
                                  .valid = names,
                                  .suggestion = suggest_value(name, names),
                                  .fix = "Use a zone of the mesh: the physical names of a mesh file, or left, right, "
                                         "bottom, top (back, front in 3D) for generated meshes",
                                  .docs = "docs/guide/boundary_conditions.md"});
            }
        });
        if (!found) continue;
        const BoundaryProfiles & profiles = *e.profiles;
        bcs.push_back(e.bc);
        wall_model_specs.push_back(e.wall_model);
        const Expression * where = e.where.get();
        DirichletBoundary dirichlet;
        dirichlet.W = e.dirichlet;
        const std::shared_ptr<BoundaryFields> & fields = e.fields;
        boundary_fields[i_bc] = fields;
        const bool composition = is_mixture() && bcs.back().prescribes_composition() &&
                                 MixtureModel::composition_varies(bound);
        // The target of an average-pressure outlet is one number, of t at most: one entry of timed_fields
        const bool average = bcs.back().has(BoundaryCondition::AVERAGE);
        const bool profiled = composition || (!average && (fields->varies() || fields->per_face()));
        rtype direction[N_DIM];
        FOR_I_DIM direction[i] = bcs.back().data[1 + i];
        const bool directed = (bcs.back().type == BoundaryType::INLET_STAGNATION ||
                               bcs.back().type == BoundaryType::INLET_MASS_FLOW) &&
                              dot<N_DIM>(direction, direction) > 0.0_r;
        // A direction of x, y, z (and t) is checked at every face, at t = 0 (later times on the device)
        const bool directed_field = (bcs.back().type == BoundaryType::INLET_STATE ||
                                     bcs.back().type == BoundaryType::INLET_STAGNATION ||
                                     bcs.back().type == BoundaryType::INLET_MASS_FLOW) &&
                                    fields->is_directed() && !fields->get_direction().constant();
        uint32_t n_selected = 0;
        uint64_t n_owned_selected = 0;
        std::string twice, outward;
        std::vector<double> selected;
        if (where && zone) {
            std::vector<uint32_t> zone_faces(zone->n_faces());
            for (uint32_t i = 0; i < zone->n_faces(); i++) zone_faces[i] = zone->h_faces(i);
            selected = evaluate_at({where}, mesh->face_coords, zone_faces);
        }
        std::string coordinates, data_summary;
        {
            std::vector<uint32_t> entry_faces;
            for (uint32_t i = 0; zone && i < zone->n_faces(); i++) {
                if (!where || selected[i] != 0.0) entry_faces.push_back(zone->h_faces(i));
            }
            const std::vector<uint16_t> & used = e.coordinates;
            bool reads_n = false;
            for (const uint16_t i : used) reads_n = reads_n || i == boundary_variable::N || i == boundary_variable::N_M;
            std::optional<WallDistance> named;
            if (!e.walls.empty()) {
                std::vector<uint32_t> faces;
                for (const std::string & wall : e.walls) {
                    const FaceZone * z = mesh->get_face_zone(wall);
                    if (z != nullptr && z->get_type() != FaceZoneType::BOUNDARY) z = nullptr;
                    if (comm::allreduce(uint32_t(z != nullptr), comm::Op::SUM) == 0) {
                        const std::vector<std::string> names = boundary_zone_names(*mesh, is_distributed());
                        throw InputError({.key = where_name + ".walls",
                                          .line = line_of(bound, "walls"),
                                          .message = "the mesh has no boundary zone \"" + wall + "\"",
                                          .valid = names,
                                          .suggestion = suggest_value(wall, names),
                                          .fix = "Name the zones n measures the distance from",
                                          .docs = "docs/guide/boundary_conditions.md#local-coordinates"});
                    }
                    for (uint32_t i = 0; z && i < z->n_faces(); i++) faces.push_back(z->h_faces(i));
                }
                named = WallDistance(*mesh, faces, is_distributed());
            }
            const uint64_t n_entry = comm::allreduce(static_cast<uint64_t>(entry_faces.size()), comm::Op::SUM);
            if ((!used.empty() || !profiles.empty()) && n_entry > 0) {
                const WallDistance none;
                const WallDistance & walls = !reads_n ? none : named ? *named : default_wall_distance();
                std::vector<FacePoint> points = local_coordinates(*mesh, entry_faces, bound, where_name, used, walls,
                                                                  is_distributed(), coordinates);
                if (!profiles.empty()) data_summary = profiles.evaluate(*mesh, entry_faces, points, is_distributed());
                for (size_t k = 0; k < entry_faces.size(); k++) boundary_points[entry_faces[k]] = points[k];
            }
        }
        for (uint32_t i = 0; zone && i < zone->n_faces(); i++) {
            const uint32_t i_face = zone->h_faces(i);
            if (where && selected[i] == 0.0) continue;
            if (face_bc[i_face] != -1 && twice.empty()) {
                const auto & first = input_boundaries[static_cast<size_t>(face_bc[i_face])];
                const std::string & first_name = boundary_entries[static_cast<size_t>(face_bc[i_face])].name;
                std::string at;
                for (uint8_t d = 0; d < N_DIM; d++) {
                    at += (d ? ", " : "(") + logging::real(double(mesh->h_face_coords(i_face, d)));
                }
                twice = "the face at " + at + ") already has a condition, from the entry on line " +
                        std::to_string(line_of(first)) + " (name = \"" + first_name + "\")";
            }
            face_bc[i_face] = static_cast<int>(i_bc);
            if (directed) {
                rtype inward = 0.0_r;
                for (uint8_t k = 0; k < N_DIM; k++) inward -= direction[k] * mesh->h_face_normals(i_face, k);
                if (!(inward > 0.0_r)) {
                    if (outward.empty()) {
                        std::string at;
                        for (uint8_t d = 0; d < N_DIM; d++) {
                            at += (d ? ", " : "(") + logging::real(double(mesh->h_face_coords(i_face, d)));
                        }
                        outward = "points out of the domain at the face at " + at + ")";
                    }
                }
            }
            if (directed_field && outward.empty()) {
                Point x{}, n_in{};
                std::string at;
                for (uint8_t d = 0; d < N_DIM; d++) {
                    x[d] = double(mesh->h_face_coords(i_face, d));
                    n_in[d] = -double(mesh->h_face_normals(i_face, d)) / double(mesh->h_face_area(i_face));
                    at += (d ? ", " : "(") + logging::real(x[d]);
                }
                try {
                    const Point d = fields->get_direction().at(boundary_point(i_face), 0.0);
                    double into = 0.0;
                    for (size_t j = 0; j < N_DIM; j++) into += d[j] * n_in[j];
                    if (!(into > 0.0)) {
                        outward = "points out of the domain at the face at " + at + "), t = 0 (" +
                                  logging::real(into) + " along the inward normal)";
                    }
                } catch (const InputError &) {
                    outward = "is zero at the face at " + at + "), t = 0";
                }
            }

            dirichlet.faces.push_back(i_face);
            n_selected++;
            n_owned_selected += static_cast<uint32_t>(mesh->h_cells_of_face(i_face, 0)) < mesh->n_owned();
        }
        // Faces are checked where they are, so every rank throws what the first one found
        if (const std::string message = comm::first_error(twice); !message.empty()) {
            throw InputError({.key = where_name,
                              .line = line_of(bound),
                              .message = message,
                              .fix = "Give each face one condition: one entry per zone, or where = \"...\" "
                                     "filters that do not overlap",
                              .docs = "docs/guide/boundary_conditions.md"});
        }
        if (const std::string message = comm::first_error(outward); !message.empty()) {
            throw InputError({.key = where_name + ".direction",
                              .line = line_of(bound, "direction"),
                              .message = message,
                              .fix = "Give a nonzero direction into the domain at every face of the zone, or "
                                     "remove it to use each face's inward normal",
                              .docs = "docs/guide/boundary_conditions.md#" + BOUNDARY_NAMES.at(bcs.back().type)});
        }
        if (comm::allreduce(n_selected, comm::Op::SUM) == 0) {
            throw InputError({.key = where ? where_name + ".where" : where_name,
                              .line = where ? line_of(bound, "where") : line_of(bound),
                              .message = where ? "selects no face of zone \"" + name + "\""
                                               : "zone \"" + name + "\" has no faces",
                              .fix = where ? "Check the expression against the zone's coordinates; a face is kept "
                                             "where it is nonzero"
                                           : "Remove this entry, or check the zone in the mesh file",
                              .docs = "docs/guide/boundary_conditions.md"});
        }
        MassFlowProfile timed_profile;
        const std::vector<double> flux = mass_flow_inlet_fluxes(e, dirichlet.faces, bcs.back(), timed_profile);
        if (timed_profile.shape) mass_flow_profiles.emplace_back(i_bc, std::move(timed_profile));
        for (size_t k = 0; k < dirichlet.faces.size(); k++) {
            if (!profiled && flux.empty()) break;
            profiled_faces.push_back({static_cast<uint32_t>(i_bc), dirichlet.faces[k]});
            profiled_flux.push_back(flux.empty() ? std::nan("") : flux[k]);
        }
        if (bcs.back().type == BoundaryType::INLET_STATE && bcs.back().is_characteristic()) inlets.emplace_back(i_bc, dirichlet.faces);
        boundary_entry_faces.push_back(dirichlet.faces);
        if (bcs.back().type == BoundaryType::DIRICHLET) {
            dirichlet_boundaries.push_back(std::move(dirichlet));
        } else if (bcs.back().type == BoundaryType::OUTLET_PRESSURE && bcs.back().has(BoundaryCondition::AVERAGE)) {
            // The area average runs over faces of owned cells only, so no face counts twice
            std::vector<uint32_t> owned;
            for (uint32_t f : dirichlet.faces) {
                if (static_cast<uint32_t>(mesh->h_cells_of_face(f, 0)) < mesh->n_owned()) owned.push_back(f);
            }
            Kokkos::View<uint32_t *> faces("average_pressure_faces", owned.size());
            auto h_faces = Kokkos::create_mirror_view(faces);
            for (size_t i = 0; i < owned.size(); i++) h_faces(i) = owned[i];
            Kokkos::deep_copy(faces, h_faces);
            average_pressure_outlets.push_back(
                {static_cast<int32_t>(i_bc), faces, Kokkos::View<double *[2]>("outlet_pA_A", owned.size()),
                 ExactSums(2, static_cast<uint32_t>(owned.size()), is_distributed(), halo.uses_nccl()), fields});
        }
        n_owned_selected = comm::allreduce(n_owned_selected, comm::Op::SUM);
        std::string details;
        auto detail = [&](const std::string & text) { details += (details.empty() ? "" : ", ") + text; };
        if (where) detail("where " + find_value<std::string>(bound, "where"));
        if (composition) detail("varying composition");
        if (fields->varies()) detail(fields->depends_on_time() ? "time dependent" : "varying along it");
        if (!mass_flow_profiles.empty() && mass_flow_profiles.back().first == i_bc) detail("mass flow of t");
        if (bcs.back().modeled) detail(e.wall_model.summary());
        if (!coordinates.empty()) detail("local coordinates: " + coordinates);
        if (!data_summary.empty()) detail(data_summary);
        boundary_summary.push_back({name, BOUNDARY_NAMES.at(bcs.back().type), n_owned_selected, details, ""});
    }
    stop_if_failed();
    on_every_rank([&] {
        for (size_t k = 0; k < profiled_faces.size(); k++) {
            const auto [i_bc, i_face] = profiled_faces[k];
            BoundaryCondition copy = bcs[i_bc];
            if (!std::isnan(profiled_flux[k])) copy.data[N_DIM + 1] = static_cast<rtype>(profiled_flux[k]);
            Point x{}, n_in{};
            FOR_I_DIM {
                x[i] = static_cast<double>(mesh->h_face_coords(i_face, i));
                n_in[i] = -static_cast<double>(mesh->h_face_normals(i_face, i)) /
                          static_cast<double>(mesh->h_face_area(i_face));
            }
            // Single gases: the numbers at t = 0; mixtures complete them in init_mixture_boundaries
            const BoundaryFields & fields = *boundary_fields[i_bc];
            if (fields.varies() || fields.per_face()) fields.apply(copy, boundary_point(i_face), 0.0, double(physics.R), n_in);
            face_bc[i_face] = static_cast<int32_t>(bcs.size());
            field_faces.push_back({i_bc, i_face, static_cast<uint32_t>(bcs.size())});
            bcs.push_back(copy);
            wall_model_specs.push_back(wall_model_specs[i_bc]);
        }
    });

    if (FaceZone * partition = mesh->get_face_zone(PARTITION_ZONE)) {
        BoundaryCondition bc;
        bc.type = BoundaryType::PARTITION;
        bcs.push_back(bc);
        for (uint32_t i = 0; i < partition->n_faces(); i++) face_bc[partition->h_faces(i)] = static_cast<int>(bcs.size() - 1);
    }
    unassigned_zones = zones_without_condition(face_bc);
    if (!unassigned_zones.empty()) {
        std::string uncovered;
        for (const CheckUnassigned & z : unassigned_zones) {
            uncovered += (uncovered.empty() ? "zone " : ", zone ") + z.zone + " (" + logging::count(z.faces, "face") + ")";
        }
        throw InputError({.key = "boundaries",
                          .message = "no condition for " + uncovered + "; every boundary face needs one",
                          .fix = "Add a [[boundaries]] entry with this name and a type (e.g. \"wall_adiabatic\", "
                                 "\"symmetry\" or \"outlet_pressure\") for each zone",
                          .docs = "docs/guide/boundary_conditions.md#available-boundary-conditions"});
    }
    for (uint32_t i_face = 0; i_face < mesh->n_faces; i_face++) {
        // Faces on the axis carry no flux (zero revolved area); their ghost
        // states feed reconstruction and gradients, which need the mirror image
        if (axisymmetric && mesh->h_cells_of_face(i_face, 1) < 0 && mesh->h_face_measure(i_face) == 0.0_r) {
            const BoundaryType type = bcs[static_cast<size_t>(face_bc[i_face])].type;
            if (type != BoundaryType::SYMMETRY && type != BoundaryType::PARTITION) {
                throw InputError({.key = "physics.axisymmetric",
                                  .line = line_of(input.at("physics"), "axisymmetric"),
                                  .message = "boundary faces on the axis (y = 0) have type = \"" +
                                             BOUNDARY_NAMES.at(type) + "\", but the axis is a line of symmetry",
                                  .fix = "Give the zone on the axis type = \"symmetry\"",
                                  .docs = "docs/input.md#axisymmetric-flows"});
            }
        }
    }
    characteristic_transverse = false;
    for (const BoundaryCondition & bc : bcs) {
        characteristic_transverse |= bc.is_characteristic() && bc.relax[BoundaryCondition::BETA] != 0.0_r;
    }
    t_characteristic = -1.0;
    characteristic_state_set = false;
    if (is_mixture()) init_mixture_boundaries(profiled_faces, bcs);
    boundary_data = make_boundary_data(*mesh, face_bc, bcs, physics.gamma, physics.R, is_viscous(), physics, &image_reach);
    if (is_distributed()) mesh->n_state_faces_count = count_state_faces(*mesh, boundary_data);
    boundary_data.mixture = is_mixture();
    init_wall_model(face_bc, bcs);
    if (is_mixture()) {
        const uint32_t n_species = mixture.n_species;
        boundary_data.mixture_gas = mixture;
        boundary_data.bc_Y = Kokkos::View<rtype **, Kokkos::LayoutRight>("bc_Y", bcs.size(), n_species);
        boundary_data.bc_thermo = Kokkos::View<rtype *[2]>("bc_thermo", bcs.size());
        if (is_viscous()) {
            bc_transport_values = Kokkos::View<rtype **, Kokkos::LayoutRight>("bc_transport_values", bcs.size(),
                                                                              n_species + 1);
        }
        copy_boundary_gas();
    }
    for (const auto & [base, i_face, i_bc] : field_faces) {
        const auto & composition = boundary_composition[base];
        if (!boundary_fields[base]->depends_on_time() && !composition) continue;
        Point x{}, n_in{};
        FOR_I_DIM {
            x[i] = static_cast<double>(mesh->h_face_coords(i_face, i));
            n_in[i] = -static_cast<double>(mesh->h_face_normals(i_face, i)) / static_cast<double>(mesh->h_face_area(i_face));
        }
        timed_fields.add(i_bc, boundary_point(i_face), n_in, boundary_fields[base], composition);
    }
    for (const auto & outlet : average_pressure_outlets) {
        if (outlet.fields->depends_on_time()) {
            timed_fields.add(static_cast<uint32_t>(outlet.i_bc), Point{}, Point{}, outlet.fields, nullptr, false);
        }
    }
    for (const auto & [base, profile] : mass_flow_profiles) {
        std::vector<uint32_t> own;
        std::vector<FacePoint> x;
        for (const auto & [b, i_face, i_bc] : field_faces) {
            if (b != base) continue;
            own.push_back(i_bc);
            x.push_back(boundary_point(i_face));
        }
        // Only ranks with faces of the inlet integrate its profile
        if (!own.empty()) timed_fields.add(profile, own, x);
    }
    if (!timed_fields.empty()) timed_fields.finish();
    dirichlet_states = DirichletStates();
    const auto h_state_index = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), boundary_data.face_state_index);
    for (const DirichletBoundary & d : dirichlet_boundaries) {
        std::vector<int32_t> states;
        std::vector<FacePoint> x(d.faces.size());
        for (size_t k = 0; k < d.faces.size(); k++) {
            states.push_back(h_state_index(d.faces[k]));
            x[k] = boundary_point(d.faces[k]);
        }
        dirichlet_states.add(d.W, states, x);
    }
    dirichlet_states.finish(boundary_data.face_state);
    if (!stage_time.is_allocated()) {
        stage_time = Kokkos::View<rtype>("stage_time");
    }
    init_inlets(input_boundaries, inlets);
    const bool timed = !timed_fields.empty() || !dirichlet_states.empty() || !timed_inlets.empty();
    timed_boundaries = comm::allreduce(static_cast<int>(timed), comm::Op::MAX) > 0;
    // A check keeps them for the boundaries' values at their faces
    if (!check_only) boundary_points.clear();
}

FacePoint Solver::boundary_point(const uint32_t f) const {
    if (const auto it = boundary_points.find(f); it != boundary_points.end()) return it->second;
    Point x{};
    FOR_I_DIM x[i] = static_cast<double>(mesh->h_face_coords(f, i));
    return FacePoint(x);
}

region::CellFields Solver::cell_fields() const {
    region::CellFields fields;
    fields.coords = mesh->cell_coords;
    fields.W = W_cells;
    if (is_mixture()) {
        fields.Y = cell_scalars;
        fields.inv_W = mixture.thermo.inv_W;
        fields.R_universal = chemistry::GAS_CONSTANT;
    } else {
        fields.R = double(physics.R);
        fields.gamma = double(physics.get_gamma());
    }
    return fields;
}

void Solver::read_sources(region::Regions & regions) {
    sources::SourceTerms::read(input, species_names, regions);
    if (!input.contains("source")) return;
    const Input & source = input.at("source");
    if (contains_optional(source, "gravity")) {
        std::vector<rtype> g = find_real_vector(input, "source", "gravity", dim::acceleration);
        if (g.size() != N_DIM) {
            throw InputError({.key = "source.gravity",
                              .line = line_of(source, "gravity"),
                              .message = "has " + logging::count(g.size(), "component") + ", but this build is " +
                                         std::to_string(N_DIM) + "D",
                              .fix = N_DIM == 3 ? "Write gravity = [gx, gy, gz]" : "Write gravity = [gx, gy]"});
        }
        has_gravity = true;
        FOR_I_DIM gravity[i] = g[i];
    }
    if (contains_optional(source, "mass_flow")) {
        const std::vector<rtype> m = find_real_vector(input, "source", "mass_flow", dim::mass_flux);
        if (m.size() != N_DIM) {
            throw InputError({.key = "source.mass_flow",
                              .line = line_of(source, "mass_flow"),
                              .message = "has " + logging::count(m.size(), "component") + ", but this build is " +
                                         std::to_string(N_DIM) + "D",
                              .fix = N_DIM == 3 ? "Write mass_flow = [mx, my, mz]" : "Write mass_flow = [mx, my]"});
        }
        rtype norm = 0.0_r;
        FOR_I_DIM norm += m[i] * m[i];
        norm = std::sqrt(norm);
        if (!(norm > 0.0_r) || !std::isfinite(norm)) {
            throw InputError({.key = "source.mass_flow",
                              .line = line_of(source, "mass_flow"),
                              .message = "must be a finite, nonzero vector: its direction is the flow's",
                              .fix = "Give the target mass flux per unit area along the flow, e.g. [1.0, 0.0]"});
        }
        hold_mass_flow = true;
        mass_flow_target = double(norm);
        FOR_I_DIM mass_flow_direction[i] = m[i] / norm;
    }
}

void Solver::init_sources(region::Regions & regions) {
    auto terms = std::make_unique<sources::SourceTerms>(input, mesh, species_names, cell_fields(), regions,
                                                         is_distributed() && halo.uses_nccl());
    if (!terms->empty()) {
        source_summary.add(terms->summary());
        source_terms = std::move(terms);
        stage_time = Kokkos::View<rtype>("stage_time");
    }
    if (has_gravity) {
        FOR_I_DIM boundary_data.gravity[i] = gravity[i];
        face_reconstruction->set_boundaries(boundary_data);
        FOR_I_DIM source_summary.quantity(std::string("gravity ") + "xyz"[i], logging::real(double(gravity[i])),
                                          units::column("m/s^2"), "");
    }
    if (hold_mass_flow) {
        const uint64_t n_global = is_distributed() ? n_cells_global : mesh->n_owned();
        const int bits = 62 - static_cast<int>(std::ceil(std::log2(static_cast<double>(n_global) + 1.0)));
        mass_flow_unit = std::ldexp(1.0, bits);
        mass_flow_terms = Kokkos::View<double *[2]>("mass_flow_terms", mesh->n_owned());
        mass_flow_largest = Kokkos::View<double *>("mass_flow_largest", 2);
        mass_flow_sums = Kokkos::View<int64_t *>("mass_flow_sums", 2);
        mass_flow_totals = Kokkos::View<double *>("mass_flow_totals", 3);
        init_mass_flow_volume();
        source_summary.setting("Mass flow", "volume average of rho u, held by a uniform body force");
        FOR_I_DIM source_summary.quantity(std::string("mass flow ") + "xyz"[i],
                                          logging::real(mass_flow_target * double(mass_flow_direction[i])),
                                          units::column("kg/(m^2 s)"), "volume average of rho u");
    }
}

void Solver::init_mass_flow_volume() {
    const Kokkos::View<double *[2]> terms = mass_flow_terms;
    const Kokkos::View<rtype *> vol = mesh->cell_volume;
    gated::parallel_for("mass_flow_volume", mesh->n_owned(), KOKKOS_LAMBDA(const uint32_t i_cell) {
        terms(i_cell, 0) = static_cast<double>(vol(i_cell));
        terms(i_cell, 1) = 0.0;
    });
    sum_mass_flow_terms();
    Kokkos::deep_copy(domain_volume, Kokkos::subview(mass_flow_totals, 0));
}

void Solver::sum_mass_flow_terms() {
    const uint32_t n_owned = mesh->n_owned();
    const Kokkos::View<double *[2]> terms = mass_flow_terms;
    using DeviceMemory = Kokkos::DefaultExecutionSpace::memory_space;
    for (int k = 0; k < 2; k++) {
        gated::parallel_reduce("mass_flow_largest", n_owned, KOKKOS_LAMBDA(const uint32_t c, double & m) {
            m = Kokkos::fmax(m, Kokkos::fabs(terms(c, k)));
        }, Kokkos::Max<double, DeviceMemory>(Kokkos::View<double, DeviceMemory>(mass_flow_largest.data() + k)));
    }
    if (is_distributed()) comm::allreduce_device(mass_flow_largest, comm::Op::MAX, halo.uses_nccl());
    const Kokkos::View<double *> largest = mass_flow_largest;
    const double unit = mass_flow_unit;
    for (int k = 0; k < 2; k++) {
        gated::parallel_reduce("mass_flow_sum", n_owned, KOKKOS_LAMBDA(const uint32_t c, int64_t & sum) {
            if (largest(k) > 0.0) sum += static_cast<int64_t>(Kokkos::round(terms(c, k) * (unit / largest(k))));
        }, Kokkos::Sum<int64_t, DeviceMemory>(Kokkos::View<int64_t, DeviceMemory>(mass_flow_sums.data() + k)));
    }
    if (is_distributed()) comm::allreduce_device(mass_flow_sums, comm::Op::SUM, halo.uses_nccl());
    const Kokkos::View<int64_t *> sums = mass_flow_sums;
    const Kokkos::View<double *> totals = mass_flow_totals;
    gated::parallel_for("mass_flow_totals", 1, KOKKOS_LAMBDA(const int) {
        for (int k = 0; k < 2; k++) totals(k) = largest(k) > 0.0 ? static_cast<double>(sums(k)) / (unit / largest(k)) : 0.0;
    });
}

void Solver::add_mass_flow_force(StateView solution, StateView rhs) {
    const uint32_t n_owned = mesh->n_owned();
    const Kokkos::View<rtype *> vol = mesh->cell_volume;
    Kokkos::Array<rtype, N_DIM> e;
    FOR_I_DIM e[i] = mass_flow_direction[i];
    // Along e: the volume integral of rho u and the rate of change of that integral from all other terms
    const Kokkos::View<double *[2]> terms = mass_flow_terms;
    gated::parallel_for("mass_flow_terms", n_owned, KOKKOS_LAMBDA(const uint32_t i_cell) {
        rtype m = 0.0_r, r = 0.0_r;
        FOR_I_DIM {
            m += solution(i_cell, 1 + i) * e[i];
            r += rhs(i_cell, 1 + i) * e[i];
        }
        terms(i_cell, 0) = static_cast<double>(m * vol(i_cell));
        terms(i_cell, 1) = static_cast<double>(r);
    });
    sum_mass_flow_terms();
    // Cancel the other terms, and close the gap to the target within the step, whose dt a captured step has only on the device
    const Kokkos::View<double *> totals = mass_flow_totals;
    const double target = mass_flow_target, volume = domain_volume;
    const rtype * dt_device = recording_step ? step_dt_device() : nullptr;
    const rtype dt_host = dt;
    gated::parallel_for("mass_flow_force", 1, KOKKOS_LAMBDA(const int) {
        const rtype dt_ = dt_device ? *dt_device : dt_host;
        double force = -totals(1) / volume;
        if (dt_ > 0.0_r) force += (target - totals(0) / volume) / static_cast<double>(dt_);
        totals(2) = force;
    });
    gated::parallel_for("rhs_mass_flow_force", n_owned, KOKKOS_LAMBDA(const uint32_t i_cell) {
        Kokkos::Array<rtype, N_DIM> f;
        FOR_I_DIM f[i] = static_cast<rtype>(totals(2)) * e[i];
        const rtype V = vol(i_cell);
        rtype work = 0.0_r;
        FOR_I_DIM {
            rhs(i_cell, 1 + i) += f[i] * V;
            work += f[i] * solution(i_cell, 1 + i);
        }
        rhs(i_cell, N_DIM + 1) += work / solution(i_cell, 0) * V;
    });
}

double Solver::get_mass_flow_force() const {
    const comm::SelfScope scope = communication_scope();
    if (!hold_mass_flow) return 0.0;
    double force = 0.0;
    Kokkos::deep_copy(force, Kokkos::subview(mass_flow_totals, 2));
    return force;
}

void Solver::update_average_pressure_outlets(StateView solution) {
    const Euler phys = physics;
    const Kokkos::View<int32_t *[2]> cells_of_face = mesh->cells_of_face;
    const Kokkos::View<rtype *> face_area = mesh->face_measure;
    const Kokkos::View<BoundaryCondition *> bcs = boundary_data.bcs;
    for (const auto & outlet : average_pressure_outlets) {
        const Kokkos::View<uint32_t *> faces = outlet.faces;
        const Kokkos::View<double *[2]> pA_A = outlet.pA_A;
        gated::parallel_for("outlet_average_pressure", faces.extent(0), KOKKOS_LAMBDA(const uint32_t k) {
            const uint32_t f = faces(k);
            const int32_t c = cells_of_face(f, 0);
            rtype U[N_CONSERVATIVE], W[N_CONSERVATIVE];
            FOR_I_CONSERVATIVE U[i] = solution(c, i);
            phys.compute_W_from_conservatives(W, U);
            pA_A(k, 0) = static_cast<double>(W[N_DIM + 1]) * static_cast<double>(face_area(f));
            pA_A(k, 1) = static_cast<double>(face_area(f));
        });
        outlet.sums.sum(pA_A);
        const Kokkos::View<double *> sums = outlet.sums.sums();
        const int32_t i_bc = outlet.i_bc;
        gated::parallel_for("outlet_average_offset", 1, KOKKOS_LAMBDA(const int) {
            bcs(i_bc).data[0] = bcs(i_bc).data[N_DIM + 1] - static_cast<rtype>(sums(0) / sums(1));
        });
    }
}

void Solver::copy_boundary_gas() {
    const uint32_t n_species = mixture.n_species;
    auto h_bc_Y = Kokkos::create_mirror_view(boundary_data.bc_Y);
    auto h_thermo = Kokkos::create_mirror_view(boundary_data.bc_thermo);
    for (size_t i_bc = 0; i_bc < h_bc_Y.extent(0); i_bc++) {
        for (uint32_t k = 0; k < n_species; k++) {
            h_bc_Y(i_bc, k) = bc_mass_fractions[i_bc].empty() ? 0.0_r : static_cast<rtype>(bc_mass_fractions[i_bc][k]);
        }
        h_thermo(i_bc, 0) = static_cast<rtype>(bc_surrogates[i_bc][0]);
        h_thermo(i_bc, 1) = static_cast<rtype>(bc_surrogates[i_bc][1]);
    }
    Kokkos::deep_copy(boundary_data.bc_Y, h_bc_Y);
    Kokkos::deep_copy(boundary_data.bc_thermo, h_thermo);
    if (bc_transport_values.extent(0) == 0) return;
    auto h_values = Kokkos::create_mirror_view(bc_transport_values);
    for (size_t i_bc = 0; i_bc < h_values.extent(0); i_bc++) {
        if (bc_mass_fractions[i_bc].empty()) continue;
        const std::vector<double> X = mixture_model->mole_fractions(bc_mass_fractions[i_bc]);
        // A flamelet gas conducts enthalpy (unity Lewis number), so its gradient variable is h
        const double T = bc_temperatures[i_bc];
        h_values(i_bc, 0) = static_cast<rtype>(
            mixture.tabulated() ? mixture_model->energy(T, bc_mass_fractions[i_bc]) +
                                      mixture_model->gas_constant(bc_mass_fractions[i_bc]) * T
                                : T);
        for (uint32_t k = 0; k < n_species; k++) h_values(i_bc, 1 + k) = static_cast<rtype>(X[k]);
    }
    Kokkos::deep_copy(bc_transport_values, h_values);
}

void Solver::update_boundary_fields(const rtype t_eval, const rtype c) {
    if (timed_fields.empty() && !dirichlet_states.depends_on_time()) return;
    set_stage_time(t_eval, c);
    apply_boundary_fields();
}

void Solver::apply_boundary_fields() {
    dirichlet_states.apply(stage_time, boundary_data.face_state);
    if (timed_fields.empty()) return;
    TimedBoundaryFields::Gas gas;
    gas.R = double(physics.R);
    if (is_mixture()) {
        gas.mixture = true;
        gas.gas = boundary_data.mixture_gas;
        gas.bc_Y = boundary_data.bc_Y;
        gas.bc_thermo = boundary_data.bc_thermo;
        gas.transport = bc_transport_values;
    }
    timed_fields.apply(stage_time, boundary_data.bcs, gas);
}

void Solver::update_boundary_states(const rtype t_eval, const rtype c) {
    update_boundary_fields(t_eval, c);
    update_inflow(t_eval, c);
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
    auto it_face = find_option(FACE_RECONSTRUCTION_TYPES, "numerics.face_reconstruction.type", face_reconstruction_str,
                               line_of(face_reconstruction_input, "type"));
    auto it_riemann =
        find_option(RIEMANN_SOLVER_TYPES, "numerics.riemann_solver", riemann_solver_str, numerics_line("riemann_solver"));
    auto it_time = find_option(TIME_INTEGRATOR_TYPES, "numerics.time_integrator", time_integrator_str,
                               numerics_line("time_integrator"));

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
    static const std::map<std::string, CentralFlux> central_fluxes = {
        {"reconstructed", CentralFlux::RECONSTRUCTED}, {"cell_averages", CentralFlux::CELL_AVERAGES}};
    // TENO's states make KEEP add kinetic energy (docs/design/les.md, section 4.4)
    const std::string central =
        find_value_or<std::string>(hybrid_input, "central", teno ? "cell_averages" : "reconstructed");
    if (!central_fluxes.contains(central)) {
        throw not_accepted(hybrid_input, "numerics.hybrid.central", central, {"cell_averages", "reconstructed"});
    }
    hybrid_central = central_fluxes.at(central);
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
    read_error_control();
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
    flux_weights = face_reconstruction->face_quad_weights;
    flux_normals = face_reconstruction->face_quad_normals;
    if (axisymmetric) init_axisymmetric_weights();
    const auto * teno = dynamic_cast<const TENO *>(face_reconstruction.get());
    positivity_limiter = teno && teno->bound_preserving && !axisymmetric && !is_mixture();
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
            particles->velocity(solution.particles, rhs.particles, W_cells, *face_reconstruction, viscous_gradient(),
                                viscous_gradients, c == 0.0_r, stage_time, dt,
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
    if (is_mixture()) throw unavailable("is not available for gas mixtures yet", "Use gas = \"perfect\"");
    if (!physics.is_viscous()) {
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
    if (axisymmetric) throw unavailable("is not available for axisymmetric runs yet", "Use a planar run");
    if (LES::in_input(input)) throw unavailable("is not available with LES yet", "Remove [les]");
    if (hybrid_flux) {
        throw unavailable("is not available with the hybrid convective flux yet", "Set convective_flux = \"riemann\"");
    }
}

void Solver::init_viscous_gradients() const {
    if (!polynomial_viscous) return;
    if (mesh->curved_geometry) {
        throw viscous_gradients_unavailable(input, "is not available on curved meshes yet",
                                            "Use a mesh with straight faces");
    }
    if (mesh->is_rotational()) {
        throw viscous_gradients_unavailable(input, "is not available with rotational periodicity yet",
                                            "Use translational periodicity");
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

void Solver::init_axisymmetric_weights() {
    // int_f F r dl = L / 2 sum_q w_q r_q F_q, exact in r for any rule (r is linear along a face)
    const auto & points = face_reconstruction->quadrature_face.h_points;
    const auto & weights = face_reconstruction->quadrature_face.h_weights;
    const uint32_t n_q = static_cast<uint32_t>(points.extent(0));
    Kokkos::View<rtype **, Kokkos::HostSpace> h_weights("flux_weights_host", mesh->n_state_faces(), n_q);
    for (uint32_t f = 0; f < mesh->n_state_faces(); f++) {
        const uint32_t a = mesh->h_node_of_face(f, 0), b = mesh->h_node_of_face(f, 1);
        const rtype dy = mesh->h_node_coords(b, 1) - mesh->h_node_coords(a, 1);
        for (uint32_t q = 0; q < n_q; q++) {
            const rtype r_q = mesh->h_face_coords(f, 1) + 0.5_r * points(q, 0) * dy;
            h_weights(f, q) = weights(q) * std::max(r_q, 0.0_r);
        }
    }
    if (mesh->curved_geometry) revolve_curved_flux_points(h_weights);
    flux_weights = share_face_weights("flux_weights", mesh->n_state_faces(), n_q, [&](const uint32_t f, rtype * w_f) {
        for (uint32_t q = 0; q < n_q; q++) w_f[q] = h_weights(f, q);
    });
    geometric_source = Kokkos::View<rtype *>("geometric_source", mesh->n_cells);
    if (!is_mixture() && physics.is_viscous()) cell_mu = Kokkos::View<rtype *>("cell_mu", mesh->n_cells);
}

void Solver::revolve_curved_flux_points(const Kokkos::View<rtype **, Kokkos::HostSpace> & h_weights) {
    // The points' area vectors r_q w_q n_q, shifted by a common vector so that they sum to the
    // face's int r n dS: uniform states then stay uniform, as the geometric source integrates p
    // over the curved cell
    const curved::Geometry & geometry = *mesh->curved_geometry;
    const auto & points = face_reconstruction->quadrature_face.h_points;
    const auto & weights = face_reconstruction->quadrature_face.h_weights;
    const uint32_t n_q = static_cast<uint32_t>(points.extent(0));
    std::vector<std::array<double, 2>> ref(n_q);
    std::vector<double> ref_w(n_q);
    double w_sum = 0.0;
    for (uint32_t q = 0; q < n_q; q++) {
        ref[q] = {double(points(q, 0)), 0.0};
        ref_w[q] = double(weights(q));
        w_sum += ref_w[q];
    }
    flux_normals = Kokkos::View<rtype ***>("flux_normals", mesh->n_state_faces(), n_q, N_DIM);
    Kokkos::deep_copy(flux_normals, face_reconstruction->face_quad_normals);
    auto h_normals = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), flux_normals);
    std::vector<curved::Vec3> x, n, V(n_q);
    std::vector<double> w;
    for (uint32_t f = 0; f < mesh->n_state_faces(); f++) {
        if (!geometry.face_is_curved(f)) continue;
        geometry.face_rule(f, ref, ref_w, x, n, w);
        const curved::Vec3 R = geometry.revolved_area_vector(f);
        curved::Vec3 shift = R;
        for (uint32_t q = 0; q < n_q; q++) {
            for (size_t i = 0; i < 2; i++) {
                V[q][i] = std::max(x[q][1], 0.0) * w[q] * n[q][i];
                shift[i] -= V[q][i];
            }
        }
        for (uint32_t q = 0; q < n_q; q++) {
            for (size_t i = 0; i < 2; i++) V[q][i] += ref_w[q] / w_sum * shift[i];
            const double length = std::sqrt(V[q][0] * V[q][0] + V[q][1] * V[q][1]);
            FOR_I_DIM h_normals(f, q, i) = rtype(V[q][i] / length);
            h_weights(f, q) = rtype(2.0 * length / double(mesh->h_face_area(f)));
        }
    }
    Kokkos::deep_copy(flux_normals, h_normals);
}

void Solver::init_run_parameters() {
    if (!input.contains("run")) {
        throw InputError({.key = "run",
                          .message = "the [run] table is missing; it sets the time step and when the run stops",
                          .fix = "Add [run] with cfl = 0.5 (or a fixed dt) and t_stop or n_steps",
                          .missing = true});
    }
    const Input & run = input.at("run");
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
    n_steps = find_optional<uint64_t>(input, "run", "n_steps", "no step limit");
    t_stop = find_real_optional(input, "run", "t_stop", dim::time, "no simulated-time limit");
    t_wall_stop = find_real_optional(input, "run", "t_wall_stop", dim::time, "no wall-clock limit");
    for (const auto & [key, limit, none] : {std::tuple{"n_steps", n_steps ? rtype(*n_steps) : 1.0_r, "step limit"},
                                            {"t_stop", t_stop.value_or(1.0_r), "simulated-time limit"},
                                            {"t_wall_stop", t_wall_stop.value_or(1.0_r), "wall-clock limit"}}) {
        if (!(limit > 0.0_r)) {
            throw InputError({.key = std::string("run.") + key,
                              .line = line_of(run, key),
                              .message = "must be positive",
                              .fix = std::string("Leave ") + key + " out for no " + none +
                                     " (before 0.12.0, 0 or a negative value meant that)"});
        }
    }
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

void Solver::read_output() {
    check_interval = find_value_or<uint32_t>(input, "output", "check_interval", 1);
    if (check_interval == 0) {
        throw InputError({.key = "output.check_interval",
                          .line = line_of(input.at("output"), "check_interval"),
                          .message = "must be positive",
                          .fix = "Use 1 to check every step"});
    }
    find_value_or<bool>(input, "output", "health", true);
    find_optional<std::string>(input, "output", "write_stencils", "no stencil file");
    find_real_or(input, "output", "heartbeat_interval", dim::time, 60.0);
    if (contains_optional(input, "output") && input.at("output").contains("steady_residual")) {
        find_value<double>(input.at("output"), "steady_residual");
        find_value_or<uint64_t>(input, "output", "stall_steps", 10000);
    }
    const derived::Settings on_request = derived::Settings::from_input(input, physics, mixture_model.get(), is_viscous());
    for (uint8_t f = 0; f < derived::N_FIELDS; f++) {
        if (writes_variable(input, derived::FIELDS[f].name)) on_request.require(static_cast<derived::Field>(f), input);
    }
    for (const derived::Field field : Statistics::derived_fields(input)) on_request.require(field, input);
    async_output = find_value_or<bool>(input, "output", "async", true);
    io_threads = find_value_or<uint32_t>(input, "output", "io_threads", 1);
    if (io_threads == 0) {
        throw InputError({.key = "output.io_threads",
                          .line = line_of(input.at("output"), "io_threads"),
                          .message = "must be positive",
                          .fix = "Use 1 (the default), or more to write several files at once"});
    }
    if (find_value_or<std::string>(input, "mesh", "type", "file") == "file") {
        find_value_or<bool>(input, "output", "hash_mesh", true);
    }
    force_monitors.clear();
    if (contains_optional(input, "forces")) {
        for (const auto & entry : find_value<std::vector<Input>>(input, "forces")) {
            ForceMonitor monitor;
            monitor.zone = find_value<std::string>(entry, "zone");
            monitor.line = line_of(entry, "zone");
            monitor.interval = find_value_or<uint64_t>(entry, "interval", 1);
            if (monitor.interval == 0) {
                throw InputError({.key = "forces.interval",
                                  .line = line_of(entry, "interval"),
                                  .message = "must be positive",
                                  .fix = "Use 1 to write the forces every step"});
            }
            monitor.file = find_value_or<std::string>(entry, "file", "forces_" + monitor.zone + ".csv");
            force_monitors.push_back(monitor);
        }
    }
    integral_monitor = IntegralMonitor();
    if (input.contains("integrals")) {
        integral_monitor.interval = find_value_or<uint64_t>(input, "integrals", "interval", 1);
        if (integral_monitor.interval == 0) {
            throw InputError({.key = "integrals.interval",
                              .line = line_of(input.at("integrals"), "interval"),
                              .message = "must be positive",
                              .fix = "Use 1 to write the integrals every step"});
        }
        integral_monitor.budget = find_value_or<bool>(input, "integrals", "budget", false);
        if (integral_monitor.budget && axisymmetric) {
            throw InputError("integrals.budget is for planar runs (the geometric source of axisymmetric runs is not "
                             "in it).");
        }
        integral_monitor.file = find_value_or<std::string>(input, "integrals", "file", "integrals.csv");
    }
    // An undistributed solver runs on every rank (tests): no run log or report unless asked for
    run_log_file = find_value_or<std::string>(input, "output", "run_log", distribute ? "mallard.jsonl" : "");
    report_file = find_value_or<std::string>(input, "output", "report", distribute ? "report.html" : "");
    divergence_prefix = find_value_or<std::string>(input, "output", "divergence_report", "divergence_report");
}

void Solver::init_output(region::Regions & regions) {
    for (auto & monitor : force_monitors) {
        FaceZone * zone = mesh->get_face_zone(monitor.zone);
        if (zone != nullptr && zone->get_type() != FaceZoneType::BOUNDARY) zone = nullptr;
        if (comm::allreduce(uint32_t(zone != nullptr), comm::Op::SUM) == 0) {
            const std::vector<std::string> names = boundary_zone_names(*mesh, is_distributed());
            throw InputError({.key = "forces.zone",
                              .line = monitor.line,
                              .message = "the mesh has no boundary zone \"" + monitor.zone + "\"",
                              .valid = names,
                              .suggestion = suggest_value(monitor.zone, names)});
        }
        std::vector<uint32_t> owned;
        for (uint32_t i = 0; zone && i < zone->n_faces(); i++) {
            const uint32_t f = zone->h_faces(i);
            if (static_cast<uint32_t>(mesh->h_cells_of_face(f, 0)) < mesh->n_owned()) owned.push_back(f);
        }
        monitor.faces = Kokkos::View<uint32_t *>("force_faces", owned.size());
        auto h_faces = Kokkos::create_mirror_view(monitor.faces);
        for (size_t i = 0; i < owned.size(); i++) h_faces(i) = owned[i];
        Kokkos::deep_copy(monitor.faces, h_faces);
        uint32_t modeled = 0;
        if (wall_model_on) {
            const auto h_face_bc = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), boundary_data.face_bc);
            for (const uint32_t f : owned) {
                const int32_t i_bc = h_face_bc(f);
                modeled |= i_bc >= 0 && wall_model_specs[static_cast<size_t>(i_bc)].parameters.type !=
                                            WallModelType::NONE;
            }
        }
        monitor.modeled = comm::allreduce(modeled, comm::Op::MAX) > 0;
        const std::string & file = monitor.file;
        if (comm::is_root() && output_files_enabled()) {
            create_parent_directories("the forces file", file);
            // init_output runs before the restart state is read, so check the input
            const bool resume = find_value_or<std::string>(input, "initialize", "type", "") == "restart" &&
                                std::filesystem::exists(file) && std::filesystem::file_size(file) > 0;
            monitor.out = std::make_shared<std::ofstream>(file, resume ? std::ios::app : std::ios::trunc);
            if (!monitor.out->good()) throw cannot_write("the forces file", file);
            if (!resume) {
                std::vector<Dimension> units = {dim::none, dim::time};
                *monitor.out << "step,t";
                for (const auto & [name, dimension] : force_columns(monitor.modeled)) {
                    *monitor.out << "," << name;
                    units.push_back(dimension);
                }
                *monitor.out << "\n" << field_units::csv_line(units) << "\n";
            }
        }
    }
    if (integral_monitor.interval > 0) {
        allocate_viscous_gradients();
        const std::string & file = integral_monitor.file;
        if (comm::is_root() && output_files_enabled()) {
            create_parent_directories("the integrals file", file);
            const bool resume = find_value_or<std::string>(input, "initialize", "type", "") == "restart" &&
                                std::filesystem::exists(file) && std::filesystem::file_size(file) > 0;
            integral_monitor.out = std::make_shared<std::ofstream>(file, resume ? std::ios::app : std::ios::trunc);
            if (!integral_monitor.out->good()) throw cannot_write("the integrals file", file);
            if (!resume) {
                std::vector<Dimension> units = {dim::none, dim::time};
                *integral_monitor.out << "step,t";
                for (const auto & [name, dimension] : integral_columns()) {
                    *integral_monitor.out << "," << name;
                    units.push_back(dimension);
                }
                *integral_monitor.out << "\n" << field_units::csv_line(units) << "\n";
            }
        }
    }
    probes.set_reconstruction(face_reconstruction.get());
    probes.set_cell_fields(cell_fields());
    probes.init(input, *mesh, regions, species_names,
                find_value_or<std::string>(input, "initialize", "type", "") == "restart", is_viscous(), data,
                statistics);
    add_trigger_probes(regions);
    run_log_on = (!run_log_file.empty() || !report_file.empty()) && output_files_enabled();
    if (run_log_on) {
        const bool resume = find_value_or<std::string>(input, "initialize", "type", "") == "restart" &&
                            std::filesystem::exists(run_log_file);
        run_log::open(run_log_file, resume, report_file);
        endpoint_run_log = run_log_file;
    } else {
        run_log::close();
    }
    high_order_output.init(mesh, face_reconstruction.get(), is_mixture(), lagrange_view);
    if (contains_optional(input, "write_data")) {
        const auto outputs = find_value<std::vector<Input>>(input, "write_data");
        for (size_t i = 0; i < outputs.size(); i++) {
            independently("write_data[" + std::to_string(i) + "]", [&] { add_data_writers(outputs[i], regions); });
        }
        stop_if_failed();
    }
    high_order_output.setup();
    if (probes.any_gradients()) allocate_viscous_gradients();
    if (std::none_of(data_writers.begin(), data_writers.end(),
                     [](const auto & writer) { return writer->get_format() == DataFormat::RESTART; })) {
        const Input table(Input::table_type{{"prefix", "restart"}, {"format", "restart"}, {"interval", 1}});
        checkpoint_writer = std::make_unique<DataWriter>();
        checkpoint_writer->init(table, data, mesh, restart_variables());
    }
    init_triggers();
}

std::vector<Solver::WriterTarget> Solver::write_data_targets(const Input & output, region::Regions & regions) const {
    const bool one = output.contains("region"), several = output.contains("regions");
    if (!one && !several) {
        WriterTarget whole_mesh;
        whole_mesh.kind = probe::RegionValue::Kind::WHOLE_MESH;
        return {whole_mesh};
    }
    if (one && several) {
        throw InputError({.key = "write_data.regions",
                          .line = line_of(output, "regions"),
                          .message = "is given with region",
                          .fix = "Give region for one region, or regions = [...] for several"});
    }
    if (!output.contains("prefix")) {
        throw missing_key(output, "write_data.prefix", "Add prefix = \"...\": the path the files start with, e.g. \"out/flow\"");
    }
    const std::string prefix = find_value<std::string>(output, "prefix");
    const std::string entry_key = "write_data[prefix = \"" + prefix + "\"]";
    std::vector<std::pair<const Input *, std::string>> values;
    if (one) {
        values.emplace_back(&output.at("region"), entry_key + ".region");
    } else {
        const Input & list = output.at("regions");
        if (!list.is_array() || list.as_array().empty()) {
            throw InputError({.key = "write_data.regions",
                              .line = line_of(output, "regions"),
                              .message = "must be a non-empty list of regions or their names",
                              .fix = "For example regions = [\"x0\", \"x1\"]"});
        }
        for (size_t i = 0; i < list.as_array().size(); i++) {
            values.emplace_back(&list.as_array()[i], entry_key + ".regions[" + std::to_string(i) + "]");
        }
    }
    std::vector<WriterTarget> targets;
    for (size_t i = 0; i < values.size(); i++) {
        const auto & [value, key] = values[i];
        const probe::RegionValue r = probe::classify_region(input, regions, *value, key);
        WriterTarget target{.kind = r.kind,
                            .value = value,
                            .key = key,
                            .entry_key = entry_key,
                            .prefix = one ? prefix : prefix + "_" + (r.name.empty() ? std::to_string(i) : r.name)};
        if (r.kind == probe::RegionValue::Kind::VOLUME) {
            region::require_full_dimension(regions.get(*value, key), *value, key);
        } else if (r.kind != probe::RegionValue::Kind::WHOLE_MESH) {
            // Boundary zones, cut planes, surfaces, curves and points: point values, written as a probe writes them
            const std::string format = find_value_or<std::string>(output, "format", have_hdf5() ? "vtkhdf" : "vtu");
            if (format != "vtkhdf" && format != "vtu") {
                throw InputError({.key = "write_data.format",
                                  .line = line_of(output, "format"),
                                  .message = "\"" + format + "\" does not hold surfaces, curves or points",
                                  .fix = "Use format = \"vtkhdf\" (a series file of every snapshot) or \"vtu\" (VTK PolyData "
                                         "files and a .pvd series)"});
            }
            if (format == "vtkhdf" && !have_hdf5()) {
                throw InputError({.key = "write_data.format",
                                  .line = line_of(output, "format"),
                                  .message = "\"vtkhdf\" needs a build with HDF5, and this one has none",
                                  .fix = "Use format = \"vtu\", or rebuild with -DMallard_ENABLE_HDF5=ON"});
            }
            if (output.contains("series") && !find_value<bool>(output, "series")) {
                throw InputError({.key = "write_data.series",
                                  .line = line_of(output, "series"),
                                  .message = "is false, but a surface, curve or points is written as one series file",
                                  .fix = "Remove series"});
            }
            target.vtkhdf = format == "vtkhdf";
        }
        targets.push_back(std::move(target));
    }
    return targets;
}

Probes::Snapshot Solver::snapshot_of(const WriterTarget & target) {
    return {target.prefix,
            target.entry_key,
            target.value,
            target.key,
            target.prefix + (target.vtkhdf ? ".vtkhdf" : ".pvd"),
            target.vtkhdf ? Probes::Format::VTKHDF : Probes::Format::VTP};
}

void Solver::read_write_data(region::Regions & regions, Probes & probe_reader) {
    if (!contains_optional(input, "write_data")) return;
    const auto outputs = find_value<std::vector<Input>>(input, "write_data");
    for (size_t i = 0; i < outputs.size(); i++) {
        independently("write_data[" + std::to_string(i) + "]", [&] {
            for (const WriterTarget & target : write_data_targets(outputs[i], regions)) {
                if (target.kind == probe::RegionValue::Kind::WHOLE_MESH ||
                    target.kind == probe::RegionValue::Kind::VOLUME) {
                    DataWriter::read(outputs[i]);
                } else {
                    probe_reader.read_snapshot(input, regions, species_names, is_viscous(), outputs[i],
                                               snapshot_of(target));
                }
            }
        });
    }
}

void Solver::add_data_writers(const Input & output, region::Regions & regions) {
    auto add_writer = [&](const CellSubset * subset, const std::string & prefix) {
        data_writers.push_back(std::make_unique<DataWriter>());
        data_writers.back()->init(output, data, mesh, restart_variables(), subset, prefix,
                                  subset ? nullptr : &lagrange_view);
        data_writers.back()->set_async(async_output, io_threads);
    };
    for (const WriterTarget & target : write_data_targets(output, regions)) {
        const std::string & file_prefix = target.prefix;
        if (target.kind == probe::RegionValue::Kind::WHOLE_MESH) {
            add_writer(nullptr, target.value ? file_prefix : "");
        } else if (target.kind == probe::RegionValue::Kind::VOLUME) {
            const Input & value = *target.value;
            const std::string & key = target.key;
            const region::Region & region = regions.get(value, key);
            CellSubset subset;
            subset.name = region.summary();
            if (region.moving() || region.solution()) {
                // Its cells at each write: those of positive fraction where it is then
                std::shared_ptr<const region::SolutionLevels> levels;
                if (region.solution()) {
                    levels = std::make_shared<region::SolutionLevels>(*mesh, region.conditions(), species_names,
                                                                      cell_fields());
                }
                auto fractions = std::make_shared<region::MovingFractions>(*mesh, region, levels);
                subset.update = [fractions](const Kokkos::View<const rtype> & time) { fractions->update(time); };
                subset.moving_fractions = fractions->fractions();
                subset.solution = region.solution();
            } else {
                subset.fractions = regions.fractions(value, key);
                for (uint32_t c = 0; c < mesh->n_owned(); c++) {
                    if (subset.fractions[c] > 0.0) subset.cells.push_back(c);
                }
                if (comm::allreduce(uint64_t(subset.cells.size()), comm::Op::SUM) == 0) {
                    throw InputError(key + " contains no part of any cell.");
                }
            }
            add_writer(&subset, file_prefix);
        } else {
            const Probes::Snapshot snapshot = snapshot_of(target);
            if (output_files_enabled()) create_parent_directories("the output", file_prefix);
            probes.add_snapshot(input, *mesh, regions, species_names,
                                find_value_or<std::string>(input, "initialize", "type", "") == "restart", is_viscous(),
                                output, snapshot, data);
        }
    }
}

Dimension Solver::measure_dimension() const {
    return axisymmetric ? dim::of(0, N_DIM + 1, 0, 0, 0, -1) : dim::of(0, N_DIM, 0);
}

std::vector<std::pair<std::string, Dimension>> Solver::integral_columns() const {
    const Dimension V = measure_dimension(), rate2 = dim::rate.times(dim::rate);
    const Dimension energy = dim::pressure.times(V), power = energy.times(dim::time, -1);
    std::vector<std::pair<std::string, Dimension>> columns = {
        {"KINETIC_ENERGY", energy},
        {"ENSTROPHY", dim::density.times(rate2).times(V)},
        {"DILATATION_SQUARED", rate2.times(V)},
        {"PRESSURE_DILATATION", dim::pressure.times(dim::rate).times(V)},
        {"VELOCITY_SQUARED", dim::velocity_squared.times(V)},
        {"VORTICITY_SQUARED", rate2.times(V)},
        {"DENSITY_SQUARED", dim::density.times(dim::density).times(V)},
        {"TEMPERATURE", dim::temperature.times(V)},
        {"TEMPERATURE_SQUARED", dim::temperature.times(dim::temperature).times(V)}};
    if (integral_monitor.budget) {
        for (const char * name : {"KE_RATE_CONVECTIVE", "KE_RATE_VISCOUS", "KE_RATE_SGS", "EPS_NUMERICAL", "PRESSURE_WORK"}) {
            columns.emplace_back(name, power);
        }
    }
    if (les_on && les.dynamic) columns.emplace_back("LES_C", dim::none);
    if (dynamic_efficiency()) columns.emplace_back("TF_BETA", dim::none);
    return columns;
}

std::vector<std::pair<std::string, Dimension>> Solver::force_columns(const bool modeled) const {
    // Over the zone's faces: per unit depth in 2D, per radian in axisymmetric runs
    const Dimension area = measure_dimension().times(dim::length, -1);
    std::vector<std::pair<std::string, Dimension>> columns;
    for (const char * kind : {"PRESSURE", "VISCOUS"}) {
        FOR_I_DIM columns.emplace_back(std::string("F_") + "XYZ"[i] + "_" + kind, dim::pressure.times(area));
    }
    if (modeled) columns.emplace_back("Q", dim::heat_flux.times(area));
    return columns;
}

std::string Solver::progress_units() const {
    auto object = [](const std::vector<std::pair<std::string, Dimension>> & columns) {
        json::Object o;
        for (const auto & [name, dimension] : columns) o.add(name, units::of(dimension));
        return o.str();
    };
    json::Object u;
    u.add("t", units::of(dim::time)).add("dt", units::of(dim::time)).add("cfl", "1").add("progress", "1");
    u.add("wall", "s").add("wall_per_step", "s").add("cells_per_second", "s-1").add("eta", "s");
    for (const char * memory : {"memory_host", "memory_host_peak", "memory_device", "memory_device_total"}) {
        u.add(memory, "B");
    }
    u.raw("monitors", object({{"min_rho", dim::density}, {"min_p", dim::pressure}, {"max_mach", dim::none},
                              {"troubled_cells", dim::none}, {"min_T", dim::temperature},
                              {"max_T", dim::temperature}, {"max_sum_Y_error", dim::none},
                              {"reacting_cells", dim::none}, {"max_chemistry_cost", dim::none}}));
    u.raw("margins", object({{"rho", dim::density}, {"p", dim::pressure}, {"T", dim::temperature}}));
    if (integral_monitor.interval > 0) u.raw("integrals", object(integral_columns()));
    for (const auto & monitor : force_monitors) u.raw("forces_" + monitor.zone, object(force_columns(monitor.modeled)));
    json::Object by_probe;
    for (const auto & [name, columns] : probes.recorded_columns()) by_probe.raw(name, object(columns));
    if (!by_probe.empty()) u.raw("probes", by_probe.str());
    return u.str();
}

void Solver::allocate_memory() {
    const uint32_t n_species = static_cast<uint32_t>(species_names.size());
    conservatives = StateView("conservatives", mesh->n_cells);
    species = SpeciesView("species", mesh->n_cells, n_species);
    primitives = Kokkos::View<rtype *[N_PRIMITIVE]>("primitives", mesh->n_cells);
    W_cells = Kokkos::View<rtype *[N_CONSERVATIVE]>("W_cells", mesh->n_cells);
    cfl_local = Kokkos::View<rtype *>("cfl_local", mesh->n_cells);
    if (writes_variable(input, "P_MAX")) {
        p_max = Kokkos::View<rtype *>("p_max", mesh->n_cells);
        h_p_max = pinned_mirrors(p_max);
    }
    bool vortex_output = false;
    for (const char * name : {"VORTICITY", "VORTICITY_X", "VORTICITY_Y", "VORTICITY_Z"}) {
        vortex_output = vortex_output || writes_variable(input, name);
    }
    if (vortex_output) {
        vortex_fields = Kokkos::View<rtype **>("vortex_fields", mesh->n_cells, N_DIM == 2 ? 1 : 3);
        h_vortex_fields = pinned_mirrors(vortex_fields);
    }
    derived_settings = derived::Settings::from_input(input, physics, mixture_model.get(), is_viscous());
    derived_selection = {};
    for (uint8_t f = 0; f < derived::N_FIELDS; f++) {
        const auto field = static_cast<derived::Field>(f);
        if (!writes_variable(input, derived::FIELDS[f].name)) continue;
        derived_settings.require(field, input);
        derived_selection.add(field);
    }
    for (const derived::Field field : Statistics::derived_fields(input)) {
        derived_settings.require(field, input);
        derived_selection.add(field);
    }
    if (derived_selection.any()) {
        derived_fields = Kokkos::View<rtype **>("derived_fields", mesh->n_cells, derived_selection.n_columns);
        h_derived_fields = pinned_mirrors(derived_fields);
    }
    if (derived_selection.need(derived::need::SPECIES_GRADIENTS)) derived_workspace = derived::Workspace(mesh->n_cells);
    if (is_viscous() || vortex_output || derived_selection.any()) allocate_viscous_gradients();
    if (positivity_limiter) positivity_kappa = Kokkos::View<rtype *>("positivity_kappa", mesh->n_cells);
    if (hybrid_flux) {
        cell_upwind = Kokkos::View<rtype *>("cell_upwind", mesh->n_cells);
        allocate_viscous_gradients();
    }
    allocate_stage_scratch();
    if (is_mixture() && is_viscous()) {
        cell_transport =Kokkos::View<rtype *[3]>("cell_transport", mesh->n_cells);
        h_cell_transport = pinned_mirrors(cell_transport);
        h_cell_diffusion = pinned_mirrors(cell_diffusion, "cell_diffusion");
        h_D = Kokkos::View<rtype **, Kokkos::LayoutRight, Kokkos::HostSpace>("D", mesh->n_cells, cell_diffusion.extent(1));
    }
    if (is_mixture()) {
        cell_scalars = ScalarView("cell_scalars", mesh->n_cells, n_species + 2);
        T_seed = Kokkos::View<rtype *>("T_seed", mesh->n_cells);
        h_T_seed = pinned_mirrors(T_seed);
        if (double_flux) frozen_thermo = Kokkos::View<rtype *[2]>("frozen_thermo", mesh->n_cells);
        if (auto * teno = dynamic_cast<TENO *>(face_reconstruction.get())) {
            cell_molar_mass = Kokkos::View<rtype *>("cell_molar_mass", mesh->n_cells);
            teno->set_mixture(Kokkos::subview(cell_scalars, Kokkos::ALL(), n_species), cell_molar_mass);
        }
        if (mixture.tabulated()) {
            h_table_fields = Kokkos::View<rtype **, Kokkos::LayoutRight, Kokkos::HostSpace>(
                "table_fields", mesh->n_cells, mixture_model->flamelet().output_names().size());
        }
        if (reacting) allocate_chemistry();
        if (radiating) h_qrad = Kokkos::View<rtype *, Kokkos::HostSpace>("QRAD", mesh->n_cells);
    }
    h_conservatives = pinned_mirrors(conservatives);
    h_species = pinned_mirrors(species);
    h_primitives = pinned_mirrors(primitives);
    h_cfl_local = pinned_mirrors(cfl_local);
}

void Solver::allocate_stage_scratch() {
    // The convective part lives from the reconstruction to the species slots, the diffusive part from
    // update_transport (or the time step's transport) to its last reader. Gas mixtures never start a
    // reconstruction before the time step (exchanges_partition_faces), which would overlap the two
    const size_t CONVECTIVE = 0, DIFFUSIVE = shared_stage_scratch ? 1 : 0;
    memory::ScratchArena & arena = stage_scratch;
    arena = memory::ScratchArena();
    const bool stepping = !state_reader, mixture_stepping = stepping && is_mixture();
    const uint32_t n_cells = mesh->n_cells, n_faces = mesh->n_state_faces();
    const uint32_t n_quad = face_reconstruction->n_face_quadrature_points();
    const uint32_t n_species = static_cast<uint32_t>(species_names.size());
    const uint32_t n_diffusion = (mixture.transport.thermal_diffusion ? 2 : 1) * n_species;
    const uint32_t n_values = N_DIM + 1 + n_species;
    const bool transport = is_mixture() && is_viscous();
    size_t reconstruction = 0, scalars = 0, thermo = 0, mdot = 0, diffusion = 0, values = 0, gradients = 0;
    if (stepping) reconstruction = arena.reserve<std::byte>(CONVECTIVE, face_reconstruction->scratch_bytes());
    if (mixture_stepping) {
        scalars = arena.reserve<std::byte>(CONVECTIVE, scalar_reconstruction.scratch_bytes());
        thermo = arena.reserve<rtype>(CONVECTIVE, size_t(n_faces) * n_quad * 2 * 2);
        mdot = arena.reserve<rtype>(CONVECTIVE, size_t(n_faces) * n_quad);
    }
    if (transport) {
        diffusion = arena.reserve<double>(DIFFUSIVE, size_t(n_cells) * n_diffusion);
        values = arena.reserve<rtype>(DIFFUSIVE, size_t(n_cells) * n_values);
        gradients = arena.reserve<rtype>(DIFFUSIVE, size_t(n_cells) * n_values * N_DIM);
    }
    arena.allocate("stage_scratch");
    if (stepping) face_reconstruction->place_scratch(arena.data(reconstruction));
    if (mixture_stepping) {
        scalar_reconstruction.place_scratch(arena.data(scalars));
        face_thermo = arena.view<Kokkos::View<rtype **[2][2]>>("face_thermo", thermo, n_faces, n_quad);
        face_mdot = arena.view<Kokkos::View<rtype **>>("face_mdot", mdot, n_faces, n_quad);
    }
    if (transport) {
        cell_diffusion = arena.view<Kokkos::View<double **, Kokkos::LayoutRight>>("cell_diffusion", diffusion,
                                                                                  n_cells, n_diffusion);
        transport_values = arena.view<Kokkos::View<rtype **, Kokkos::LayoutRight>>("transport_values", values,
                                                                                   n_cells, n_values);
        transport_gradients = arena.view<Kokkos::View<rtype ***, Kokkos::LayoutRight>>(
            "transport_gradients", gradients, n_cells, n_values, uint32_t(N_DIM));
    }
}

void Solver::allocate_time_stepping() {
    const uint32_t n_species = static_cast<uint32_t>(species_names.size());
    const uint32_t n_quad = face_reconstruction->n_face_quadrature_points();
    const uint32_t n_faces = mesh->n_state_faces();
    // The species slots are filled after the fluxes, the last to read the face states of a stage
    const size_t n_states = size_t(n_faces) * n_quad * 2 * N_CONSERVATIVE;
    const size_t n_slots = is_mixture() ? size_t(n_faces) * 2 * n_species : 0;
    face_storage = Kokkos::View<rtype *>("face_solution", std::max(n_states, n_slots));
    face_solution = Kokkos::View<rtype **[2][N_CONSERVATIVE]>(face_storage.data(), n_faces, n_quad);
    face_flux = Kokkos::View<rtype *[N_CONSERVATIVE]>("face_flux", n_faces);
    // Read here too, so that the setup's stages record the key (init_run_parameters runs before them)
    keep_last_good = find_value_or<bool>(input, "run", "keep_last_good", true);
    const size_t n_particle_values = particles ? particles->n_values() : 0;
    if (keep_last_good) last_good = State("last_good", mesh->n_cells, n_species, n_particle_values);
    if (is_mixture()) {
        species_slots = Kokkos::View<rtype ***, Kokkos::LayoutRight>(face_storage.data(), n_faces, 2, n_species);
        if (double_flux) face_energy_1 = Kokkos::View<rtype *>("face_energy_1", n_faces);
    }
    solution_vec.clear();
    rhs_vec.clear();
    solution_vec.push_back(state());
    for (uint8_t i = 1; i < time_integrator->get_n_solution_vectors(); i++) {
        solution_vec.emplace_back("solution", mesh->n_cells, n_species, n_particle_values);
    }
    for (uint8_t i = 0; i < time_integrator->get_n_rhs_vectors(); i++) {
        rhs_vec.emplace_back("rhs", mesh->n_cells, n_species, n_particle_values);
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
    // A restart file's particles continue; a file without them (or a remap) seeds them from [particles]
    std::optional<RestartArrays> restart;
    double t_begin = 0.0;
    if (find_value_or<std::string>(input, "initialize", "type", "constant") == "restart" &&
        input.at("initialize").contains("file")) {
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
    if (t_stop) {
        t_end = static_cast<double>(*t_stop);
    } else if (!use_cfl && n_steps) {
        t_end = t_begin + static_cast<double>(*n_steps) * static_cast<double>(dt_fixed);
    }
    particles = std::make_unique<Particles>();
    particles->init(input, mesh, boundary_data, is_distributed() ? &distribution : nullptr,
                    restart ? &*restart : nullptr, regions, is_mixture() ? nullptr : &physics, mixture_model.get(),
                    cell_scalars, t_begin, t_end);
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
}

void Solver::copy_host_to_device() {
    Kokkos::deep_copy(conservatives, h_conservatives);
    if (species.span() > 0) Kokkos::deep_copy(species, h_species);
    if (is_mixture()) Kokkos::deep_copy(T_seed, h_T_seed);
    if (reacting) Kokkos::deep_copy(chem_h, h_chem_h);
    if (p_max.is_allocated()) Kokkos::deep_copy(p_max, h_p_max);
    Kokkos::deep_copy(primitives, h_primitives);
}

void Solver::copy_device_to_host() {
    mirrors_unflushed = chemistry_flushed;
    output_arrays_to_host();
    Kokkos::fence("copy_device_to_host");
    if (source_terms) source_terms->check_loops();
    finish_output_arrays();
}

void Solver::output_arrays_to_host() {
    const auto copy = [&](const auto & mirror, const auto & v) { copy_to_pinned(pinned_mirrors, mirror, v); };
    // The mirrors are copies, also off GPUs: their ghost cells hold the current state too
    halo.exchange(state());
    copy(h_conservatives, conservatives);
    copy(h_species, species);
    if (is_mixture()) {
        copy(h_T_seed, T_seed);
        if (is_viscous()) {
            // Coefficients of the current state; W and the scalars are work arrays the next RHS refills
            update_cell_states(state(), false);
            update_transport();
            if (flamelet_variance.is_allocated()) copy(h_flamelet_variance, flamelet_variance);
            copy(h_cell_transport, cell_transport);
            copy(h_cell_diffusion, cell_diffusion);
        }
        if (reacting) {
            update_heat_release_rate();
            copy(h_hrr, hrr);
            copy(h_production, production);
            copy(h_chem_h, chem_h);
            copy(h_chem_cost, chem_cost);
        }
    }
    copy(h_primitives, primitives);
    copy(h_cfl_local, cfl_local);
    if (les_on) {
        eddy_viscosity_of_state(mesh->n_cells);
        copy(h_les_coefficients, les_coefficients);
    }
    if (tfles_on) copy(h_tfles_fields, tfles_fields);
    if (pasr_on) copy(h_chem_time_scale, chem_time_scale);
    statistics.stage_output();
    if (p_max.is_allocated()) copy(h_p_max, p_max);
    if (vortex_fields.is_allocated() || derived_fields.is_allocated()) update_velocity_gradients();
    if (vortex_fields.is_allocated()) {
        update_vortex_fields();
        copy(h_vortex_fields, vortex_fields);
    }
    if (derived_fields.is_allocated()) {
        update_derived_fields();
        copy(h_derived_fields, derived_fields);
    }
    if (auto * teno = dynamic_cast<TENO *>(face_reconstruction.get())) copy(h_teno_sigma, teno->troubled);
    if (source_terms) {
        update_cell_fields(state());
        source_terms->evaluate(state(), output_time(), source_values);
        copy(h_source_values, source_values);
    }
    if (particle_fields.is_allocated()) {
        update_particle_fields();
        copy(h_particle_fields, particle_fields);
    }
    // What restart files carry besides the cells; step graphs stage outputs at flushed steps only
    if (recording_step ? defer_chemistry : chemistry_flushed) {
        copy(h_unflushed, unflushed.flow);
        copy(h_unflushed_species, unflushed.species);
        copy(h_unflushed_T_seed, unflushed_T_seed);
        copy(h_unflushed_chem_h, unflushed_chem_h);
    }
    allocate_restart_mirrors();
    if (particles) particles->stage_output();
    if (step_controller.enabled()) copy(h_step_control, step_controller.slots());
    if (characteristic_state_set) copy(h_char_state, boundary_data.char_state);
}

void Solver::update_particle_fields() {
    if (!particles || !particle_fields.is_allocated()) return;
    update_cell_fields(state());
    particles->fields(W_cells, *face_reconstruction, viscous_gradient(), viscous_gradients,
                      [this](const State & s) { halo.exchange(s); }, particle_fields);
}

void Solver::settle_injected_particles() {
    if (!particles || !particles->injects_at_gas()) return;
    // The boundary states stay those of the step's last stage: updating them here would advance the incoming waves
    halo.exchange(state());
    compute_cell_W();
    particles->settle_injected(W_cells, *face_reconstruction, viscous_gradient(), viscous_gradients);
}

void Solver::allocate_restart_mirrors() {
    if (step_controller.enabled() && h_step_control.data() == nullptr) h_step_control = pinned_mirrors(step_controller.slots());
    const size_t n_char = boundary_data.char_state.extent(0);
    if (n_char > 0 && (h_char_state.data() == nullptr || h_char_state.extent(0) != n_char)) {
        h_char_state = pinned_mirrors(boundary_data.char_state);
        h_char_faces = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), boundary_data.char_faces);
    }
}

void Solver::finish_output_arrays() {
    if (is_mixture()) {
        if (is_viscous() && mixture.tabulated()) {
            // rho D = kappa / cp for every scalar
            for (uint32_t c = 0; c < mesh->n_cells; c++) {
                for (size_t k = 0; k < h_D.extent(1); k++) {
                    h_D(c, k) = static_cast<rtype>(h_cell_diffusion(c, k) / static_cast<double>(h_conservatives(c, 0)));
                }
            }
        } else if (is_viscous()) {
            const auto & mech = mixture_model->mechanism();
            for (uint32_t c = 0; c < mesh->n_cells; c++) {
                const double rho = static_cast<double>(h_conservatives(c, 0));
                double n = 0.0;
                for (size_t k = 0; k < species_names.size(); k++) {
                    n += static_cast<double>(h_species(c, k)) / (rho * mech.species[k].molecular_weight);
                }
                for (size_t k = 0; k < species_names.size(); k++) {
                    h_D(c, k) = static_cast<rtype>(h_cell_diffusion(c, k) / (rho * mech.species[k].molecular_weight * n));
                }
                for (size_t k = species_names.size(); k < h_D.extent(1); k++) {
                    h_D(c, k) = static_cast<rtype>(h_cell_diffusion(c, k));
                }
            }
        }
        const bool stage_Y = h_Y.is_allocated(), stage_X = h_X.is_allocated();
        std::vector<double> Y(species_names.size());
        for (uint32_t c = 0; c < mesh->n_cells && (stage_Y || stage_X); c++) {
            const double rho = static_cast<double>(h_conservatives(c, 0));
            for (size_t k = 0; k < Y.size(); k++) Y[k] = static_cast<double>(h_species(c, k)) / rho;
            if (stage_Y) {
                for (size_t k = 0; k < Y.size(); k++) h_Y(c, k) = static_cast<rtype>(Y[k]);
            }
            if (stage_X) {
                const std::vector<double> X = mixture_model->mole_fractions(Y);
                for (size_t k = 0; k < Y.size(); k++) h_X(c, k) = static_cast<rtype>(X[k]);
            }
        }
        if (mixture.tabulated()) {
            std::vector<double> out(h_table_fields.extent(1));
            for (uint32_t c = 0; c < mesh->n_cells; c++) {
                const double rho = static_cast<double>(h_conservatives(c, 0));
                const double Zvar = h_flamelet_variance.extent(0) > 0 ? static_cast<double>(h_flamelet_variance(c)) : 0.0;
                mixture_model->flamelet().outputs(rho, static_cast<double>(h_species(c, 0)) / rho,
                                                  static_cast<double>(h_species(c, 1)) / rho, Zvar, out.data());
                // The thickened flame's modeled heat release, E / F times the table's, as the source of C
                if (tfles_on && mixture_model->flamelet().heat_release() && h_tfles_fields(c, 0) > 0.0_r) {
                    out[1] *= static_cast<double>(h_tfles_fields(c, 1)) / static_cast<double>(h_tfles_fields(c, 0));
                }
                for (size_t i = 0; i < out.size(); i++) h_table_fields(c, i) = static_cast<rtype>(out[i]);
            }
        }
    }
    if (radiating) {
        for (uint32_t c = 0; c < mesh->n_cells; c++) {
            const PartialDensities rho_k{CellSpecies{&h_species(c, 0), h_species.stride(1)}, 1.0};
            h_qrad(c) = static_cast<rtype>(radiation.loss(static_cast<double>(h_primitives(c, N_DIM + 1)), rho_k));
        }
    }
    statistics.finish_output();
}

void Solver::register_data() {
    data.clear();
    data.reserve(CONSERVATIVE_NAMES.size() + species_names.size() + PRIMITIVE_NAMES.size() + 7);
    for (size_t i = 0; i < CONSERVATIVE_NAMES.size(); i++) {
        data.push_back(Data(CONSERVATIVE_NAMES[i], Kokkos::subview(h_conservatives, Kokkos::ALL(), i)));
    }
    for (size_t k = 0; k < species_names.size(); k++) {
        data.push_back(Data("RHOY_" + species_names[k], Kokkos::subview(h_species, Kokkos::ALL(), k)));
    }
    if (is_mixture()) {
        data.reserve(data.size() + 4 * species_names.size() + h_table_fields.extent(1) + 6 + PRIMITIVE_NAMES.size() +
                     2);
        // Staged once a writer or probe reads them (init_mixture_fractions)
        for (size_t k = 0; k < species_names.size(); k++) {
            data.push_back(Data("Y_" + species_names[k], {}));
            if (!mixture.tabulated()) data.push_back(Data("X_" + species_names[k], {}));
        }
        data.push_back(Data("T_SEED", h_T_seed));
        if (mixture.tabulated()) {
            const std::vector<std::string> & names = mixture_model->flamelet().output_names();
            for (size_t i = 0; i < names.size(); i++) {
                data.push_back(Data(names[i], Kokkos::subview(h_table_fields, Kokkos::ALL(), i)));
            }
        }
        if (is_viscous()) {
            data.push_back(Data("MU", Kokkos::subview(h_cell_transport, Kokkos::ALL(), 0)));
            // A flamelet gas's column holds kappa / cp, the conductivity of enthalpy, which D_ shows
            if (!mixture.tabulated()) data.push_back(Data("LAMBDA", Kokkos::subview(h_cell_transport, Kokkos::ALL(), 1)));
            for (size_t k = 0; k < species_names.size(); k++) {
                data.push_back(Data("D_" + species_names[k], Kokkos::subview(h_D, Kokkos::ALL(), k)));
            }
            if (h_D.extent(1) > species_names.size()) {
                data.reserve(data.size() + species_names.size());
                for (size_t k = 0; k < species_names.size(); k++) {
                    data.push_back(Data("DT_" + species_names[k],
                                        Kokkos::subview(h_D, Kokkos::ALL(), species_names.size() + k)));
                }
            }
        }
        if (reacting) {
            data.push_back(Data("CHEM_H", h_chem_h));
            data.push_back(Data("CHEM_COST", h_chem_cost));
            data.push_back(Data("HRR", h_hrr));
            for (size_t k = 0; k < species_names.size(); k++) {
                data.push_back(Data("OMEGA_" + species_names[k], Kokkos::subview(h_production, Kokkos::ALL(), k)));
            }
        }
        if (radiating) data.push_back(Data("QRAD", h_qrad));
    }
    for (size_t i = 0; i < PRIMITIVE_NAMES.size(); i++) {
        data.push_back(Data(PRIMITIVE_NAMES[i], Kokkos::subview(h_primitives, Kokkos::ALL(), i)));
    }
    data.push_back(Data("CFL", h_cfl_local));
    if (source_terms) {
        if (!source_values.is_allocated()) {
            source_values = Kokkos::View<rtype **, Kokkos::LayoutRight>("SOURCE", mesh->n_cells,
                                                                        N_CONSERVATIVE + species_names.size());
            h_source_values = pinned_mirrors(source_values);
        }
        for (size_t i = 0; i < h_source_values.extent(1); i++) {
            const std::string name = i < N_CONSERVATIVE ? CONSERVATIVE_NAMES[i] : "RHOY_" + species_names[i - N_CONSERVATIVE];
            data.push_back(Data("SOURCE_" + name, Kokkos::subview(h_source_values, Kokkos::ALL(), i)));
        }
    }
    if (particles) {
        const std::vector<std::string> names = Particles::field_names(input);
        if (!names.empty() && !particle_fields.is_allocated()) {
            particle_fields = Kokkos::View<rtype **, Kokkos::LayoutRight>("particle_fields", mesh->n_cells, names.size());
            h_particle_fields = pinned_mirrors(particle_fields);
        }
        for (size_t i = 0; i < names.size(); i++) {
            data.push_back(Data(names[i], Kokkos::subview(h_particle_fields, Kokkos::ALL(), i)));
        }
    }
    if (les_on) data.push_back(Data("MU_T", Kokkos::subview(h_les_coefficients, Kokkos::ALL(), 0)));
    if (flamelet_variance.is_allocated()) data.push_back(Data("MIXTURE_FRACTION_VARIANCE", h_flamelet_variance));
    if (tfles_on) {
        data.push_back(Data("TF_F", Kokkos::subview(h_tfles_fields, Kokkos::ALL(), 0)));
        data.push_back(Data("TF_E", Kokkos::subview(h_tfles_fields, Kokkos::ALL(), 1)));
        data.push_back(Data("TF_OMEGA", Kokkos::subview(h_tfles_fields, Kokkos::ALL(), 2)));
    }
    if (pasr_on) data.push_back(Data("PASR_KAPPA", h_chem_time_scale));
    statistics.register_data(data);
    if (p_max.is_allocated()) data.push_back(Data("P_MAX", h_p_max));
    if (vortex_fields.is_allocated()) {
        if constexpr (N_DIM == 2) {
            data.push_back(Data("VORTICITY", Kokkos::subview(h_vortex_fields, Kokkos::ALL(), 0)));
        } else {
            FOR_I_DIM {
                data.push_back(Data(std::string("VORTICITY_") + "XYZ"[i],
                                    Kokkos::subview(h_vortex_fields, Kokkos::ALL(), i)));
            }
        }
    }
    for (uint8_t f = 0; f < derived::N_FIELDS; f++) {
        if (derived_selection.column[f] < 0) continue;
        data.push_back(Data(derived::FIELDS[f].name, Kokkos::subview(h_derived_fields, Kokkos::ALL(),
                                                                     static_cast<uint32_t>(derived_selection.column[f]))));
    }
    for (size_t k = 0; k < mesh_field_names.size(); k++) {
        data.push_back(Data(mesh_field_names[k], Kokkos::subview(h_mesh_fields, Kokkos::ALL(), k)));
    }
    if (auto * teno = dynamic_cast<TENO *>(face_reconstruction.get())) {
        // Troubled-cell indicator: TENO stencil selection is active where it exceeds the threshold
        if (h_teno_sigma.span() != teno->troubled.span()) h_teno_sigma = pinned_mirrors(teno->troubled);
        data.push_back(Data("TENO_SIGMA", h_teno_sigma));
    }
    if (output_data) output_data(*mesh, data);
}

void Solver::allocate_viscous_gradients() {
    if (!viscous_gradients.is_allocated()) {
        viscous_gradients = Kokkos::View<rtype *[N_CONSERVATIVE][N_DIM]>("viscous_gradients", mesh->n_cells);
    }
}

void Solver::init_vertex_gradient() {
    // Its readers: the right-hand side's viscous fluxes and upwind sensor, the velocity gradients of schemes
    // without cell gradients, mixture transport, LES, probes, mass-fraction gradients, viscous forces and particles
    const bool read = (!state_reader && (is_viscous() || hybrid_flux)) || !face_reconstruction->has_cell_gradients() ||
                      (is_mixture() && is_viscous()) || les_on || tfles_on || probes.any_gradients() ||
                      derived_selection.need(derived::need::SPECIES_GRADIENTS) ||
                      (is_viscous() && !force_monitors.empty()) || particles;
    if (!viscous_gradients.is_allocated() || !read || vertex_gradient.weights.ghost_offsets.is_allocated()) return;
    vertex_gradient = make_vertex_gradient(make_gradient(*mesh, boundary_data, W_cells, viscous_gradients), *mesh, true,
                                           n_gradient_cells());
}

const LSQVertexGradientFunctor & Solver::viscous_gradient() const {
    if (!vertex_gradient.weights.ghost_offsets.is_allocated()) {
        throw std::logic_error("Solver: the vertex gradient is read, but init_vertex_gradient found no reader");
    }
    return vertex_gradient;
}

void Solver::init_mixture_fractions() {
    if (!is_mixture()) return;
    const auto read = [&](const Data & d) {
        return probes.reads(d) || (checkpoint_writer && checkpoint_writer->reads(d)) ||
               std::any_of(data_writers.begin(), data_writers.end(), [&](const auto & w) { return w->reads(d); });
    };
    bool Y = false, X = false;
    for (const Data & d : data) {
        for (const std::string & name : species_names) {
            Y = Y || (d.name() == "Y_" + name && read(d));
            X = X || (d.name() == "X_" + name && read(d));
        }
    }
    stage_mixture_fractions(Y, X);
}

void Solver::stage_mixture_fractions(bool Y, bool X) {
    const size_t n_species = species_names.size();
    if (Y && !h_Y.is_allocated()) {
        h_Y = Kokkos::View<rtype **, Kokkos::LayoutRight, Kokkos::HostSpace>("Y", mesh->n_cells, n_species);
    }
    if (X && !h_X.is_allocated()) {
        h_X = Kokkos::View<rtype **, Kokkos::LayoutRight, Kokkos::HostSpace>("X", mesh->n_cells, n_species);
    }
    // In place: writers and probes hold pointers to the entries
    for (Data & d : data) {
        for (size_t k = 0; k < n_species; k++) {
            if (h_Y.is_allocated() && d.name() == "Y_" + species_names[k]) d.bind(Kokkos::subview(h_Y, Kokkos::ALL(), k));
            if (h_X.is_allocated() && d.name() == "X_" + species_names[k]) d.bind(Kokkos::subview(h_X, Kokkos::ALL(), k));
        }
    }
}

namespace {

/** @brief The fields setup computes only when a writer asks for them (the derived ones the case can have). */
std::vector<std::string> on_request_fields(const derived::Settings & derived_settings) {
    std::vector<std::string> names = {"P_MAX"};
    for (uint8_t f = 0; f < derived::N_FIELDS; f++) {
        if (derived_settings.available(static_cast<derived::Field>(f))) names.emplace_back(derived::FIELDS[f].name);
    }
    for (const char * name : MeshQuality::FIELDS) names.emplace_back(name);
    for (const char * name : stencils::FIELDS) names.emplace_back(name);
    if constexpr (N_DIM == 2) {
        names.emplace_back("VORTICITY");
    } else {
        FOR_I_DIM names.push_back(std::string("VORTICITY_") + "XYZ"[i]);
    }
    return names;
}

} // namespace

std::vector<std::string> Solver::output_fields() const {
    const std::vector<std::string> on_request = on_request_fields(derived_settings);
    std::vector<std::string> names;
    for (const auto & d : data) {
        if (std::find(on_request.begin(), on_request.end(), d.name()) == on_request.end()) names.push_back(d.name());
    }
    names.insert(names.end(), on_request.begin(), on_request.end());
    return names;
}

std::vector<std::string> Solver::init_fields(const Input & input_in) {
    input = input_in;
    deprecated_keys = input_upgrade::apply(input);
    preset = numerics_preset::apply(input);
    init_physics();
    derived_settings = derived::Settings::from_input(input, physics, mixture_model.get(), is_viscous());
    // In the order of register_data
    std::vector<std::string> names(CONSERVATIVE_NAMES.begin(), CONSERVATIVE_NAMES.end());
    for (const auto & s : species_names) names.push_back("RHOY_" + s);
    if (is_mixture()) {
        const bool tabulated = mixture_model->tabulated();
        for (const auto & s : species_names) {
            names.push_back("Y_" + s);
            if (!tabulated) names.push_back("X_" + s);
        }
        names.emplace_back("T_SEED");
        if (tabulated) {
            for (const auto & name : mixture_model->flamelet().output_names()) names.push_back(name);
        }
        if (is_viscous()) {
            names.emplace_back("MU");
            if (!tabulated) names.emplace_back("LAMBDA");
            for (const auto & s : species_names) names.push_back("D_" + s);
            if (mixture.transport.thermal_diffusion) {
                for (const auto & s : species_names) names.push_back("DT_" + s);
            }
        }
        if (reacting) {
            for (const char * name : {"CHEM_H", "CHEM_COST", "HRR"}) names.emplace_back(name);
            for (const auto & s : species_names) names.push_back("OMEGA_" + s);
        }
        if (radiating) names.emplace_back("QRAD");
    }
    names.insert(names.end(), PRIMITIVE_NAMES.begin(), PRIMITIVE_NAMES.end());
    names.emplace_back("CFL");
    if (sources::SourceTerms::in_input(input)) {
        for (const auto & name : CONSERVATIVE_NAMES) names.push_back("SOURCE_" + std::string(name));
        for (const auto & s : species_names) names.push_back("SOURCE_RHOY_" + s);
    }
    for (const auto & name : Particles::field_names(input)) names.push_back(name);
    if (LES::in_input(input)) {
        names.emplace_back("MU_T");
        if (mixture_model && mixture_model->tabulated() &&
            mixture_model->flamelet().variance() != flamelet::FlameletModel::Variance::NONE) {
            names.emplace_back("MIXTURE_FRACTION_VARIANCE");
        }
        if (input.at("les").as_table().entries().contains("combustion")) {
            if (find_value<std::string>(input.at("les").at("combustion"), "model") == "pasr") {
                names.emplace_back("PASR_KAPPA");
            } else {
                for (const char * name : {"TF_F", "TF_E", "TF_OMEGA"}) names.emplace_back(name);
            }
        }
    }
    for (const auto & name : Statistics::data_names(input)) names.push_back(name);
    const Input reconstruction = toml::find_or(input, "numerics", "face_reconstruction", Input(Input::table_type{}));
    if (find_value_or<std::string>(reconstruction, "type", "FO") == "TENO") names.emplace_back("TENO_SIGMA");
    const std::vector<std::string> on_request = on_request_fields(derived_settings);
    names.insert(names.end(), on_request.begin(), on_request.end());
    return names;
}

std::vector<std::string> Solver::restart_variables() const {
    std::vector<std::string> names(CONSERVATIVE_NAMES.begin(), CONSERVATIVE_NAMES.end());
    for (const auto & name : species_names) names.push_back("RHOY_" + name);
    if (is_mixture()) names.push_back("T_SEED");
    if (reacting) names.push_back("CHEM_H");
    if (p_max.is_allocated()) names.push_back("P_MAX");
    for (const auto & name : statistics.restart_variables()) names.push_back(name);
    return names;
}

namespace {

/**
 * @brief Per-check solution diagnostics over owned cells: min density, min
 *        pressure, max Mach number and the number of TENO-troubled cells.
 */
struct DiagnosticsFunctor {
    StateView U;
    Kokkos::View<rtype *> sigma;  // TENO indicator, empty for other reconstructions
    rtype sigma_threshold;
    Euler physics;

    using value_type = step_queue::Diagnostics;

    KOKKOS_INLINE_FUNCTION void init(value_type & d) const {
        d.min_rho = d.min_p = Kokkos::reduction_identity<rtype>::min();
        d.max_mach = Kokkos::reduction_identity<rtype>::max();
        d.n_troubled = 0;
    }

    KOKKOS_INLINE_FUNCTION void join(value_type & dst, const value_type & src) const {
        dst.min_rho = Kokkos::fmin(dst.min_rho, src.min_rho);
        dst.min_p = Kokkos::fmin(dst.min_p, src.min_p);
        dst.max_mach = Kokkos::fmax(dst.max_mach, src.max_mach);
        dst.n_troubled += src.n_troubled;
    }

    KOKKOS_INLINE_FUNCTION
    void operator()(const uint32_t i_cell, value_type & d) const {
        rtype cons[N_CONSERVATIVE], W[N_CONSERVATIVE];
        FOR_I_CONSERVATIVE cons[i] = U(i_cell, i);
        physics.compute_W_from_conservatives(W, cons);
        const rtype rho = W[0], p = W[N_DIM + 1];
        rtype u2 = 0.0;
        FOR_I_DIM u2 += W[1 + i] * W[1 + i];
        d.min_rho = Kokkos::fmin(d.min_rho, rho);
        d.min_p = Kokkos::fmin(d.min_p, p);
        d.max_mach = Kokkos::fmax(d.max_mach, Kokkos::sqrt(u2) / physics.get_sound_speed_from_pressure_density(p, rho));
        if (sigma.extent(0) > 0 && sigma(i_cell) >= sigma_threshold) d.n_troubled++;
    }
};

constexpr int HEADER_EVERY = 25;

} // namespace

// Stop signals are deferred to the end of a step only while a run is started
struct Solver::RunHold {
    struct Accepting {
        bool on;
        explicit Accepting(bool on_) : on(on_) { if (on) run_control::set_accepting(true); }
        ~Accepting() { if (on) run_control::set_accepting(false); }
        Accepting(const Accepting &) = delete;
        Accepting & operator=(const Accepting &) = delete;
    } accepting;
    run_control::Server server;
    explicit RunHold(bool control) : accepting(control) {}
};

template <typename F>
auto Solver::recording_errors(F && f) {
    const comm::SelfScope scope = communication_scope();
    try {
        return f();
    } catch (const std::exception & e) {
        // An error on rank 0, which writes the log; one on another rank alone ends the job without it
        if (!end_recorded) write_end_record({"error", "", e.what()});
        run_hold.reset();
        throw;
    }
}

int Solver::run() {
    start_run();
    advance_run(std::numeric_limits<uint64_t>::max());
    return finish_run();
}

void Solver::stop_diverged() {
    unflush_chemistry();
    defer_chemistry = false;
    destroy_step_graph();
    check_timed_boundaries();
    diverged();
}

void Solver::start_run() {
    if (run_hold) throw std::logic_error("start_run: the run is already started");
    end_recorded = false;
    recording_errors([&] {
        logging::section("Run");
        step_run_start = step;
        progress_history.clear();
        step_last_check = step;
        t_wall_run_start = timer.seconds();
        t_stepping_last_check = t_wall_stepping;
        progress_run_start = progress();
        n_progress_rows = 0;

        run_hold = std::make_unique<RunHold>(control_enabled);
        publishing = control_enabled && control_socket && comm::is_root() && run_hold->server.start();
        control_stop = {};
        trigger_stop = {};
        if (control_file_interval) control_files_polled = step / *control_file_interval;
        wall_time_reached = false;
        checkpoint_requested = false;
        start_health_events();

        try {
            // A restart's pending half step, where this run does not fuse it into its first step
            if (chemistry_pending > 0.0 && simpler) advance_chemistry(chemistry_pending);
            if (!reacting || simpler) chemistry_pending = 0.0;
            if (particles && particles->starts_at_gas()) {
                update_cell_W();
                particles->start_from_gas(W_cells, *face_reconstruction, viscous_gradient(), viscous_gradients);
            }
            if (particles) particles->start_injection(static_cast<double>(t));
            settle_injected_particles();
            // The first step's calc_dt starts its reconstruction: one started here would be discarded, and its
            // troubled-cell measure would show in the start's output
            calc_dt(false);
            // Output before the progress row, which reports the monitors' values and counts the files
            if (step == 0) {
                Kokkos::Timer output_timer;
                write_integrals();
                copy_device_to_host();
                const snapshot_block::Reason reason(snapshot_block::reason::START);
                write_data(true);
                write_probes();
                update_convergence();
                t_wall_output += output_timer.seconds();
            }
            flush_chemistry();
            print_progress();
            unflush_chemistry();
            publish_status();
            // Running once its status is published: a client that finds the run answers to status with its step
            if (control_enabled && comm::is_root()) {
                run_endpoint::write(provenance::run_id(), comm::size(),
                                    {.state = "running", .outcome = "", .socket = publishing,
                                     .control_file_interval = control_file_interval.value_or(0),
                                     .run_log = endpoint_run_log});
            }
            // Strang splitting with the half steps of consecutive steps fused into one chemistry call
            defer_chemistry = reacting && fuse_chemistry;
            use_device_steps = device_steps_unsupported().empty();
            use_step_graph = use_device_steps && step_graph_unsupported().empty();
        } catch (const DivergedError &) {
            stop_diverged();
        }
    });
}

void Solver::advance_run(const uint64_t until_step, const rtype until_time) {
    if (!run_hold) throw std::logic_error("advance_run: start_run first");
    recording_errors([&] {
        struct Pause {
            Solver & s;
            Pause(Solver & s_, uint64_t step_, rtype time_) : s(s_) {
                s.pause_step = step_;
                s.pause_time = time_;
            }
            ~Pause() {
                s.pause_step = std::numeric_limits<uint64_t>::max();
                s.pause_time = std::numeric_limits<rtype>::infinity();
            }
            Pause(const Pause &) = delete;
            Pause & operator=(const Pause &) = delete;
        } pause(*this, until_step, until_time);
        const bool timed = until_time < std::numeric_limits<rtype>::infinity();
        const rtype time_reached = until_time - precision_tol(1e-9, 1e-5) * Kokkos::abs(until_time);
        try {
            while (stop_reason().empty() && step < until_step && !(timed && t >= time_reached)) advance_once();
        } catch (const DivergedError &) {
            stop_diverged();
        }
    });
}

void Solver::advance_once() {
    // The first step runs kernel by kernel, which also sets up what the
    // kernels allocate on first use
    if (use_device_steps && step > step_run_start) {
        const Kokkos::Timer step_timer;
        const double capture_before = t_wall_capture;
        if (n_launched == n_taken) resume_device_steps();
        while (n_launched - n_taken < queue_depth) {
            post_requests();
            launch_device_step();
        }
        const step_queue::Record record = next_record();
        take_record(record);
        if (record.outcome != step_queue::ACCEPTED) return;
        note_step_health();
        if (record.reasons != 0) {
            // The steps enqueued after this one do nothing
            drain_device_steps();
            after_step(step_timer, capture_before, &record);
            if (record.reasons & step_queue::PROBES) destroy_step_graph();
            return;
        }
        n_queued_steps++;
        t_wall_stepping += step_timer.seconds() - (t_wall_capture - capture_before);
        Kokkos::Timer output_timer;
        if (record.spectra) statistics.write_staged_spectra(step, t, (record.seq - 1) % step_records.extent(0));
        write_staged_monitors(record);
        write_staged_probes(record);
        update_convergence(&record);
        write_staged_outputs(record);
        t_wall_output += output_timer.seconds();
        for (auto & writer : data_writers) writer->publish_written();
        if (record.progress) {
            Kokkos::Timer check_timer;
            const size_t n_totals = progress_staging.extent(1);
            const double * const totals =
                progress_staging.data() + (record.seq - 1) % step_records.extent(0) * n_totals;
            print_progress(record.progress_locals, std::vector<double>(totals, totals + n_totals));
            t_wall_checks += check_timer.seconds();
        }
        publish_status();
        return;
    }
    // Acted on by every rank after the next step, whose time-step reduction carries it
    if (t_wall_stop && timer.seconds() >= double(*t_wall_stop)) run_control::request(run_control::WALL_TIME);
    const Kokkos::Timer step_timer;
    calc_dt();
    take_step();
    note_step_health();
    after_step(step_timer, t_wall_capture, nullptr);
}

int Solver::finish_run() {
    if (!run_hold) throw std::logic_error("finish_run: start_run first");
    return recording_errors([&] {
        RunEnd stop = stop_reason();
        if (stop.empty()) stop = {"stopped", "caller", "the program driving the solver ended the run"};
        defer_chemistry = false;
        destroy_step_graph();
        check_timed_boundaries();
        if (particles) particles->check_capacity();
        flush_chemistry();
        const bool row_due = step != step_last_check;
        Kokkos::Timer output_timer;
        probes.finish(step, t);
        copy_device_to_host();
        write_data(true);
        if (particles) particles->write(step, static_cast<double>(t));
        const snapshot_block::Reason reason(snapshot_block::reason::STOP);
        const std::string restart_file =
            control_stop.empty() && trigger_stop.empty() ? std::string() : write_restarts();
        t_wall_output += output_timer.seconds();
        // The solver is left at the state of t
        chemistry_flushed = false;
        chemistry_pending = 0.0;
        // Files written at the step of the last row get a row of their own (rank 0 counts them)
        if (row_due || comm::allreduce(int(logging::written_pending()), comm::Op::MAX) > 0) print_progress();
        output_timer.reset();
        for (auto & writer : data_writers) writer->finish();
        if (checkpoint_writer) checkpoint_writer->finish();
        t_wall_output += output_timer.seconds();
        print_summary(stop);
        for (auto & command : stop_replies) {
            run_control::finish(command, {.ok = true,
                                          .message = "stopped at step " + std::to_string(step) + ", t = " +
                                                     logging::real(double(t)) + "; restart: " + restart_file,
                                          .step = step,
                                          .t = double(t),
                                          .result = run_control::restart_result(restart_file)});
        }
        stop_replies.clear();
        write_end_record(stop);
        run_hold.reset();
        return control_stop.empty() ? 0 : EXIT_STOPPED;
    });
}

void Solver::after_step(const Kokkos::Timer & step_timer, const double capture_before, const step_queue::Record * record) {
    act_on_requests();
    check_fields();
    // Steps on the device update p_max themselves
    if (p_max.is_allocated() && !record) update_p_max();
    if (state_needed()) flush_chemistry();
    if (record && record->statistics) {
        if (record->spectra) statistics.write_staged_spectra(step, t, (record->seq - 1) % step_records.extent(0));
    } else if (statistics.due(step, t)) {
        sample_statistics();
    }
    if (probes.averages_due(step, t)) sample_probe_averages();
    t_wall_stepping += step_timer.seconds() - (t_wall_capture - capture_before);
    Kokkos::Timer output_timer;
    write_forces();
    write_integrals();
    // Probes first, so that triggers read this step's values and restarts carry their state
    write_probes();
    write_particle_probes();
    update_convergence();
    act_on_triggers();
    write_data();
    if (checkpoint_requested) write_checkpoint();
    t_wall_output += output_timer.seconds();
    // The last row comes after the end's own output
    if (step % check_interval == 0 && stop_reason().empty()) {
        Kokkos::Timer check_timer;
        check_timed_boundaries();
        if (particles) particles->check_capacity();
        print_progress();
        t_wall_checks += check_timer.seconds();
    }
    poll_control_files();
    publish_status();
    // The end of the run reads the state too
    if (stop_reason().empty()) unflush_chemistry();
}

RunEnd Solver::stop_reason() const {
    if (!control_stop.empty()) return control_stop;
    if (!trigger_stop.empty()) return trigger_stop;
    if (n_steps && step >= *n_steps) return {"finished", "n_steps", "n_steps = " + logging::count(*n_steps) + " reached"};
    // Within round-off: an output time n * time_interval that rounds just below t_stop lands there
    if (t_stop && t >= t_stop_reached()) {
        return {"finished", "t_stop", "t_stop = " + logging::real(double(*t_stop)) + " reached"};
    }
    if (wall_time_reached && t_wall_stop) {
        return {"wall_time_limit", "", "t_wall_stop = " + logging::duration(double(*t_wall_stop)) + " reached"};
    }
    return {};
}

rtype Solver::t_stop_reached() const { return *t_stop - precision_tol(1e-9, 1e-5) * *t_stop; }

bool Solver::state_needed() const {
    if (!stop_reason().empty() || checkpoint_requested || step % check_interval == 0) return true;
    for (const auto & writer : data_writers) {
        if (writer->due(step, t)) return true;
    }
    for (const auto & monitor : force_monitors) {
        if (step % monitor.interval == 0) return true;
    }
    return (integral_monitor.interval > 0 && step % integral_monitor.interval == 0) || statistics.due(step, t) ||
           probes.due(step, t) || probes.averages_due(step, t) || (particles && particles->probes_due(step));
}

double Solver::progress() const {
    double f = 0.0;
    if (n_steps) f = std::max(f, static_cast<double>(step) / static_cast<double>(*n_steps));
    if (t_stop) f = std::max(f, static_cast<double>(t / *t_stop));
    if (t_wall_stop) f = std::max(f, timer.seconds() / double(*t_wall_stop));
    return std::min(f, 1.0);
}

void Solver::progress_reductions() {
    using Memory = Kokkos::DefaultExecutionSpace::memory_space;
    if (!progress_device.is_allocated()) progress_device = Kokkos::View<step_queue::ProgressLocals>("step_progress");
    step_queue::ProgressLocals * const out = progress_device.data();
    auto * teno = dynamic_cast<TENO *>(face_reconstruction.get());
    DiagnosticsFunctor functor{conservatives, teno ? teno->troubled : Kokkos::View<rtype *>(),
                               teno ? teno->sigma_threshold : rtype(0), physics};
    gated::parallel_reduce("diagnostics", Kokkos::RangePolicy<>(0, mesh->n_owned()), functor,
                            Kokkos::View<step_queue::Diagnostics, Memory>(&out->diagnostics));
    if (is_mixture()) mixture_reductions(&out->mixture);
    if (reacting) chemistry_reductions(&out->chemistry);
    if (run_health.on) health_reductions();
}

step_queue::ProgressLocals Solver::progress_locals(std::vector<double> & values) {
    progress_reductions();
    step_queue::ProgressLocals locals;
    Kokkos::deep_copy(Kokkos::View<step_queue::ProgressLocals, Kokkos::HostSpace>(&locals), progress_device);
    values.assign(progress_values.extent(0), 0.0);
    if (run_health.on) {
        Kokkos::deep_copy(Kokkos::View<double *, Kokkos::HostSpace>(values.data(), values.size()), progress_values);
    }
    return locals;
}

void Solver::print_progress() {
    std::vector<double> values;
    const step_queue::ProgressLocals locals = progress_locals(values);
    print_progress(locals, values);
}

void Solver::print_progress(const step_queue::ProgressLocals & locals, const std::vector<double> & values) {
    auto * teno = dynamic_cast<TENO *>(face_reconstruction.get());
    const step_queue::Diagnostics & d = locals.diagnostics;
    rtype min_rho = d.min_rho, min_p = d.min_p, max_mach = d.max_mach;
    uint64_t n_troubled = d.n_troubled;
    std::array<rtype, 6> mix = {};  // min rho, min p, -max Ma, min T, -max T, -max |sum Y - 1|
    if (is_mixture()) {
        for (size_t i = 0; i < 6; i++) mix[i] = locals.mixture.v[i];
        mix = comm::allreduce(mix, comm::Op::MIN);
        min_rho = mix[0];
        min_p = mix[1];
        max_mach = -mix[2];
    }
    const auto mins = comm::allreduce(std::array<rtype, 3>{min_rho, min_p, -max_mach}, comm::Op::MIN);
    n_troubled = comm::allreduce(n_troubled, comm::Op::SUM);

    using logging::format;
    const ProgressColumns columns{teno != nullptr, is_mixture(), reacting};
    const report::Stream table = progress_stream(columns, logging::color_stdout());
    if (n_progress_rows == 0) {
        report::Text legend(logging::color_stdout());
        legend.note(progress_legend(columns));
        legend.print();
    }
    if (n_progress_rows % HEADER_EVERY == 0) {
        for (const std::string & line : table.header()) logging::line(line);
    }
    n_progress_rows++;

    RunStatus status = run_status();
    ProgressRow row{.step = step,
                    .t = double(t),
                    .dt = double(dt),
                    .done = status.progress,
                    .wall_per_step = status.wall_per_step,
                    .cells_per_second = status.cells_per_second,
                    .eta = status.eta,
                    .min_rho = double(mins[0]),
                    .min_p = double(mins[1]),
                    .max_mach = double(-mins[2]),
                    .troubled = static_cast<double>(n_troubled) / static_cast<double>(n_cells_global)};
    if (is_mixture()) {
        row.min_T = double(mix[3]);
        row.max_T = double(-mix[4]);
        row.sum_Y_error = double(-mix[5]);
    }
    status.monitors = {{"min_rho", double(mins[0])}, {"min_p", double(mins[1])}, {"max_mach", double(-mins[2])}};
    if (teno) {
        status.monitors.emplace_back("troubled_cells",
                                     static_cast<double>(n_troubled) / static_cast<double>(n_cells_global));
    }
    if (is_mixture()) {
        status.monitors.insert(status.monitors.end(),
                               {{"min_T", double(mix[3])}, {"max_T", double(-mix[4])}, {"max_sum_Y_error", double(-mix[5])}});
    }
    if (reacting) {
        const uint64_t active = comm::allreduce(locals.chemistry.last_active, comm::Op::SUM);
        const double max_cost = double(comm::allreduce(locals.chemistry.max_cost, comm::Op::MAX));
        row.reacting = static_cast<double>(active) / static_cast<double>(n_cells_global);
        row.chemistry_steps = max_cost;
        status.monitors.insert(status.monitors.end(),
                               {{"reacting_cells", static_cast<double>(active) / static_cast<double>(n_cells_global)},
                                {"max_chemistry_cost", max_cost}});
    }
    row.written = logging::take_written();
    logging::line(table.row(progress_cells(columns, row)));

    progress_history.push_back({step, double(t), double(dt), dt_cfl1 > 0.0_r ? double(dt / dt_cfl1) : 0.0, double(mins[0]),
                                double(mins[1]), is_mixture() ? double(mix[3]) : divergence::UNKNOWN});
    if (progress_history.size() > 8) progress_history.pop_front();
    monitor_values = {{"monitors_step", std::to_string(step)}};
    for (const auto & [name, value] : status.monitors) monitor_values.emplace_back(name, format("%.6g", value));

    if (run_health.on) {
        report_health(locals, values);
        status.health = run_health.last;
    }
    for (const auto & monitor : force_monitors) {
        if (!monitor.last.name.empty()) status.monitored.push_back(monitor.last);
    }
    if (!integral_monitor.last.name.empty()) status.monitored.push_back(integral_monitor.last);
    status.probes = probes.recorded();
    if (comm::is_root()) {
        std::vector<MonitorValues> monitored = status.monitored;
        monitored.insert(monitored.end(), status.probes.begin(), status.probes.end());
        health_event_row(status, std::move(monitored));
    }
    if (run_log_on || run_log::streams_progress()) {
        const MemoryUsage m = memory_usage();
        const auto largest = comm::allreduce(std::array<double, 4>{m.host, m.host_peak, m.device, m.device_total},
                                             comm::Op::MAX);
        status.memory = {largest[0], largest[1], largest[2], largest[3]};
        if (!convergence.last().name.empty()) status.monitored.push_back(convergence.last());
        for (auto && peaks : probes.spectra_peaks()) status.monitored.push_back(std::move(peaks));
        run_log::write_progress(status.record());
    }

    step_last_check = step;
    t_stepping_last_check = t_wall_stepping;
}

RunStatus Solver::run_status() const {
    RunStatus s;
    s.step = step;
    s.t = double(t);
    s.dt = double(dt);
    s.cfl = dt_cfl1 > 0.0_r ? double(dt / dt_cfl1) : 0.0;
    s.progress = progress();
    s.wall = timer.seconds();
    const uint64_t steps = step - step_last_check;
    const double stepping = t_wall_stepping - t_stepping_last_check;
    if (steps > 0 && stepping > 0.0) {
        s.wall_per_step = stepping / static_cast<double>(steps);
        s.cells_per_second = static_cast<double>(n_cells_global * steps) / stepping;
    }
    const double df = s.progress - progress_run_start;
    s.eta = s.progress >= 1.0 ? 0.0 : df > 0.0 ? (s.wall - t_wall_run_start) * (1.0 - s.progress) / df : -1.0;
    s.n_cells = n_cells_global;
    s.n_ranks = comm::size();
    return s;
}

void Solver::print_setup(const ResolvedInput & resolved) const {
    using logging::real;
    std::vector<SetupSection> sections = {mesh_section(mesh_setup)};

    SetupSection physics_section{.title = "Physics"};
    Settings & physical = physics_section.settings;
    physical.emplace_back("Units", units::system() == units::System::SI
                                       ? "SI (physics.units)"
                                       : "nondimensional: numbers carry no units (physics.units)");
    physics_section.add(is_mixture() ? mixture_model->summary() : physics.summary());
    physics_section.add(source_summary);
    physical.emplace_back("Initial state", initial_state);
    sections.push_back(std::move(physics_section));

    SetupSection numerics{.title = "Numerics"};
    Settings & numerical = numerics.settings;
    numerics.quantities = time_quantities({.use_cfl = use_cfl,
                                           .cfl = double(cfl),
                                           .dt = double(dt_fixed),
                                           .controlled = step_controller.enabled(),
                                           .n_steps = n_steps,
                                           .t_stop = t_stop ? std::optional(double(*t_stop)) : std::nullopt,
                                           .wall_stop = t_wall_stop ? std::optional(double(*t_wall_stop)) : std::nullopt});
    if (!preset.name.empty()) numerical.emplace_back("Preset", preset.summary(resolved));
    numerics.add(face_reconstruction->summary());
    if (!block_path_setting.empty()) numerical.emplace_back("Structured blocks", block_path_setting);
    numerical.emplace_back("Riemann solver", RIEMANN_SOLVER_NAMES.at(riemann_solver_type));
    if (hybrid_flux) {
        numerical.emplace_back("Convective flux", std::string("hybrid: KEEP central on the ") +
                                                      (hybrid_central == CentralFlux::CELL_AVERAGES
                                                           ? "cell values"
                                                           : "reconstructed states") +
                                                      ", the Riemann solver where the compression sensor exceeds "
                                                      "its threshold");
    }
    numerical.emplace_back("Time integrator", TIME_INTEGRATOR_NAMES.at(time_integrator->get_type()));
    if (step_controller.enabled()) numerics.add(step_controller.summary());
    std::string on_device = "decided on the device, up to " + logging::count(step_queue_depth) + " ahead";
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
    const std::string no_graph = step_graph_unsupported();
#ifdef KOKKOS_ENABLE_CUDA
    numerical.emplace_back("CUDA graphs", no_graph.empty() ? "one per step" : "no: " + no_graph);
#endif
    // Steps ahead of the host need the step graph's conditional nodes
    if (!no_graph.empty()) on_device = "decided on the device, one at a time";
#ifndef KOKKOS_ENABLE_CUDA
    if (!no_graph.empty()) on_device += " (" + no_graph + ")";
#endif
#endif
    const std::string by_host = device_steps_unsupported();
    numerical.emplace_back("Steps", by_host.empty() ? on_device : "taken by the host: " + by_host);
    if (check_nan) numerical.emplace_back("NaN check", "every step");
    numerical.emplace_back("Divergence", std::string("stop at the first non-finite value") +
                                             (keep_last_good ? ", writing the last valid state" : ""));
    if (les_on) numerics.add(les.summary());
    if (tfles_on) numerics.add(thickened_flame.summary());
    if (pasr_on) numerics.add(pasr.summary());
    if (double_flux) numerical.emplace_back("Double flux", "frozen gamma and e0 per cell and step (not energy conservative)");
    if (hybrid_flux) {
        numerics.quantities.push_back({report::Status::NONE, {"compression sensor threshold",
                                                              real(double(hybrid_threshold)), "-", "", "hybrid flux"}});
        numerics.quantities.push_back(
            {report::Status::NONE, {"upwind floor", real(double(hybrid_floor)), "-", "", "hybrid flux"}});
    }
    if (reacting) {
        numerical.emplace_back("Chemistry", logging::count(uint64_t(kinetics.n_reactions), "reaction") + ", " +
                                                (simpler ? "SIMPLER balanced splitting" : "Strang splitting") +
                                                (fuse_chemistry ? " (half steps fused)" : "") +
                                                (chemistry_options.method == chemistry::Integrator::BDF ? ", BDF, " : ", RODAS, ") +
                                                (cell_chemistry.lanes() == 1
                                                     ? std::string("one thread per cell")
                                                     : std::to_string(cell_chemistry.lanes()) + " lanes per cell"));
        numerics.quantities.push_back({report::Status::NONE, {"chemistry rtol", real(chemistry_options.integrator.rtol),
                                                              "-", "", "relative tolerance"}});
        numerics.quantities.push_back({report::Status::NONE, {"chemistry atol", real(chemistry_options.atol_Y), "-", "",
                                                              "absolute tolerance of the mass fractions"}});
        if (T_frozen > 0.0) {
            numerics.quantities.push_back({report::Status::NONE, {"chemistry frozen below", real(T_frozen),
                                                                  units::column("K"), "", "temperature"}});
        }
    }
    sections.push_back(std::move(numerics));

    SetupSection boundaries{.title = "Boundaries"};
    boundaries.tables.push_back(boundary_table(boundary_summary));
    sections.push_back(std::move(boundaries));

    SetupSection output{.title = "Output"};
    std::vector<OutputSummary> outputs = {{.kind = "progress", .file = "", .steps = check_interval,
                                           .contents = "a row of the progress table"}};
    for (const auto & writer : data_writers) outputs.push_back(writer->summary());
    for (const auto & monitor : force_monitors) {
        outputs.push_back({.kind = "forces", .file = monitor.file, .steps = monitor.interval, .contents = monitor.zone});
    }
    if (integral_monitor.interval > 0) {
        outputs.push_back({.kind = "integrals", .file = integral_monitor.file, .steps = integral_monitor.interval});
    }
    for (auto && o : statistics.summary()) outputs.push_back(std::move(o));
    for (auto && o : probes.summary()) outputs.push_back(std::move(o));
    for (auto && o : convergence.summary()) outputs.push_back(std::move(o));
    output.tables.push_back(output_table(outputs));
    SetupSection::Table trigger_table{.note = "", .columns = {"trigger", "condition and action"}, .rows = {}};
    for (const auto & [name, text] : triggers.summary()) trigger_table.rows.push_back({report::Status::NONE, {name, text}});
    output.tables.push_back(std::move(trigger_table));
    sections.push_back(std::move(output));

    report::Text text(logging::color_stdout());
    setup_text(text, sections);
    text.print();
}

void Solver::print_summary(const RunEnd & end) const {
    using logging::duration;
    const double total = timer.seconds();
    const uint64_t steps = step - step_run_start;
    RunSummary s{.outcome = end.outcome,
                 .stop = end.reason,
                 .step = step,
                 .steps = steps,
                 .t = double(t),
                 .n_cells = n_cells_global,
                 .total = total,
                 .setup = t_wall_setup,
                 .stepping = t_wall_stepping,
                 .capture = t_wall_capture,
                 .diagnostics = t_wall_checks,
                 .output = t_wall_output,
                 .reacting = reacting,
                 .chemistry = t_wall_chemistry,
                 .rejected_counted = step_controller.enabled(),
                 .rejected = n_rejected};
    if (reacting && comm::size() > 1) {
        const CellChemistry::Statistics totals = cell_chemistry.statistics();
        const auto sums = comm::allreduce(
            std::array<double, 3>{t_wall_chemistry, double(totals.active), double(totals.sent)}, comm::Op::SUM);
        s.chemistry_slowest = comm::allreduce(t_wall_chemistry, comm::Op::MAX);
        s.chemistry_mean = sums[0] / comm::size();
        if (chemistry_load_balance && sums[1] > 0.0) s.chemistry_sent = sums[2] / sums[1];
    }
    if (reacting && chemistry_explicit_step) {
        const comm::SelfScope scope = communication_scope();
        const double active = comm::allreduce(double(cell_chemistry.statistics().active), comm::Op::SUM);
        s.chemistry_explicit = active > 0.0 ? chemistry_explicit_steps() / active : 0.0;
        s.chemistry_marked = chemistry_explicit_marked();
    }
    if (!data_writers.empty()) {
        uint64_t bytes = 0;
        for (const auto & writer : data_writers) {
            s.writing += writer->writing_seconds();
            s.hashing += writer->hashing_seconds();
            s.hash_queue += writer->hash_queue_seconds();
            bytes += writer->bytes_written();
        }
        // Ranks write their parts at the same time
        s.writers = true;
        s.writing = comm::allreduce(s.writing, comm::Op::MAX);
        s.hashing = comm::allreduce(s.hashing, comm::Op::MAX);
        s.hash_queue = comm::allreduce(s.hash_queue, comm::Op::MAX);
        s.bytes = static_cast<double>(comm::allreduce(bytes, comm::Op::SUM));
        s.background = data_writers.front()->is_async();
    }
    for (const auto & writer : data_writers) {
        const bool restart = writer->get_format() == DataFormat::RESTART;
        s.files.push_back({restart ? "restart" : FORMAT_NAMES.at(writer->get_format()), writer->files_written(),
                           restart ? (writer->last_written().empty() ? "-" : "last " + writer->last_written())
                                   : writer->index_file()});
    }
    for (const auto & monitor : force_monitors) s.files.push_back({"forces", 0, monitor.file});
    if (integral_monitor.interval > 0) s.files.push_back({"integrals", 0, integral_monitor.file});
    if (convergence.enabled()) s.files.push_back({"convergence", 0, convergence.file_name()});
    for (const auto & file : probes.files()) s.files.push_back({"probes", 0, file});
    if (particles) {
        for (const auto & file : particles->probe_files()) s.files.push_back({"particle probes", 0, file});
    }
    report::Text text(logging::color_stdout());
    summary_section(text, s);
    if (run_health.on) health_section(text, run_health.last);
    logging::line();
    text.print();
}

void Solver::write_end_record(const RunEnd & how) {
    end_recorded = true;
    if (comm::is_root()) run_endpoint::end(how.outcome);
    const double total = timer.seconds();
    const uint64_t steps = step - step_run_start;
    std::optional<DataWriter::Recorded> snapshot, restart;
    auto latest = [](std::optional<DataWriter::Recorded> & last, const DataWriter::Recorded & r) {
        if (!last || r.step >= last->step) last = r;
    };
    for (const auto & writer : data_writers) {
        if (const auto & r = writer->last_recorded()) latest(r->kind == "restart" ? restart : snapshot, *r);
    }
    if (checkpoint_writer && checkpoint_writer->last_recorded()) latest(restart, *checkpoint_writer->last_recorded());
    auto file = [](const DataWriter::Recorded & r) {
        return json::Object().add("step", r.step).add("t", r.t).add("path", r.path).str();
    };
    json::Object end;
    end.add("type", "end").add("outcome", how.outcome);
    if (!how.cause.empty()) end.add("cause", how.cause);
    if (!how.trigger.empty()) end.add("trigger", how.trigger);
    end.add("reason", how.reason).add("step", step).add("t", double(t));
    if (snapshot) end.raw("last_snapshot", file(*snapshot));
    if (restart) end.raw("last_restart", file(*restart));
    end.add("steps", steps)
        .add("wall", total)
        .add("wall_setup", t_wall_setup)
        .add("wall_stepping", t_wall_stepping)
        .add("wall_diagnostics", t_wall_checks)
        .add("wall_output", t_wall_output);
    if (t_wall_capture > 0.0) end.add("wall_capture", t_wall_capture);
    if (reacting) end.add("wall_chemistry", t_wall_chemistry);
    if (step_controller.enabled()) end.add("rejected_steps", n_rejected);
    end.add_known("cells_per_second", steps > 0 && t_wall_stepping > 0.0
                                          ? static_cast<double>(n_cells_global * steps) / t_wall_stepping
                                          : -1.0);
    run_log::write(end);
}

void Solver::check_fields() {
    if (!check_nan) {
        return;
    }
    count_nonfinite();
    int64_t n_bad = 0;
    Kokkos::deep_copy(n_bad, Kokkos::subview(n_nonfinite, 0));
    if (n_bad > 0) throw DivergedError();
}

RestartAttributes Solver::restart_attributes() const {
    RestartAttributes attributes = statistics.attributes();
    for (const auto & a : probes.attributes()) attributes.push_back(a);
    if (step_controller.enabled()) {
        for (const auto & a : StepController::attributes(h_step_control.data())) attributes.push_back(a);
    }
    for (const auto & writer : data_writers) {
        const std::string name = writer->snapshot_attribute();
        if (!name.empty()) attributes.emplace_back(name, static_cast<double>(writer->snapshots_written()));
    }
    for (const auto & a : triggers.attributes()) attributes.push_back(a);
    for (const auto & a : convergence.attributes()) attributes.push_back(a);
    if (chemistry_pending > 0.0) attributes.emplace_back("CHEMISTRY_PENDING", chemistry_pending);
    return attributes;
}

void Solver::write_data(bool force) {
    const bool snapshots = probes.snapshots_due(step, t) || (force && probes.any_snapshots());
    bool any_due = force || snapshots;
    for (auto & writer : data_writers) {
        writer->publish_written();
        any_due = any_due || writer->due(step, t);
    }
    if (!any_due) {
        return;
    }
    const bool high_order = std::any_of(data_writers.begin(), data_writers.end(),
                                        [&](const auto & w) { return w->high_order_due(step, t, force); });
    if (high_order || std::any_of(data_writers.begin(), data_writers.end(), [&](const auto & w) {
            return w->follows_solution() && (force || w->due(step, t));
        })) {
        update_cell_W();
    }
    update_primitives();
    if (high_order) high_order_output.update(*face_reconstruction, W_cells, physics);
    copy_device_to_host();
    write_outputs(force);
    if (snapshots) {
        // Regions of lower dimension: point values, written as probes write them
        update_cell_W();
        if (is_mixture() && probes.snapshots_need_transport()) update_transport();
        if (probes.all_gradients_due(step, t, wall_model_on, true, force)) update_probe_gradients();
        ProbeFluxes fluxes;
        probes.write(step, t, probe_fields(fluxes), true, force);
    }
}

void Solver::write_outputs(const bool force) {
    if (statistics.means_enabled() || statistics.get_phase().enabled()) statistics.set_snapshot_averages();
    // Snapshots first, so that a restart file at this step counts them
    for (auto & writer : data_writers) {
        if (writer->get_format() != DataFormat::RESTART) writer->write(step, t, force);
    }
    const RestartAttributes attributes = restart_attributes();
    const RestartFaces faces = characteristic_restart_faces();
    const RestartArrays arrays = restart_arrays();
    swap_unflushed();
    for (auto & writer : data_writers) {
        if (writer->get_format() == DataFormat::RESTART) writer->write(step, t, force, attributes, faces, arrays);
    }
    swap_unflushed();
    statistics.write(step, t, snapshot_block::current_reason(force));
}

void Solver::write_output_of_state(bool next) {
    const comm::SelfScope scope = communication_scope();
    if (next) apply_output_state(state_reader(*mesh));
    flush_chemistry();
    write_data(true);
    write_probes();
    for (auto & writer : data_writers) writer->finish();
}

void Solver::sample_statistics() {
    update_statistics_fields();
    statistics.sample(step, t, cell_sampler(), mesh->n_owned());
}

void Solver::update_statistics_fields() {
    if (statistics.samples_derived()) {
        update_velocity_gradients();
        update_derived_fields();
    } else {
        update_primitives();
    }
    if (statistics.samples_chemistry()) update_heat_release_rate();
}

CellSampler Solver::sample_statistics_of_state(bool next) {
    const comm::SelfScope scope = communication_scope();
    if (next) apply_output_state(state_reader(*mesh));
    sample_statistics();
    if (probes.averages_due(step, t)) sample_probe_averages();
    statistics.copy_device_to_host();
    return cell_sampler();
}

void Solver::write_probes() {
    if (!probes.probes_due(step, t)) return;
    if (probes.point_values_due(step, t) || probes.gradients_due(step, t)) {
        update_cell_W();
        if (is_mixture() && probes.transport_due(step, t)) update_transport();
        if (probes.all_gradients_due(step, t, wall_model_on)) update_probe_gradients();
    } else {
        update_primitives();
    }
    if (probes.statistics_due(step, t)) statistics.copy_device_to_host();
    ProbeFluxes fluxes;
    probes.write(step, t, probe_fields(fluxes));
}

void Solver::write_particle_probes() {
    if (!particles || !particles->probes_due(step)) return;
    update_cell_W();
    particles->sample(W_cells, *face_reconstruction, viscous_gradient(), viscous_gradients);
    particles->write_probes(step, static_cast<double>(t));
}

void Solver::sample_probe_averages() {
    const auto [cell_W, transport, all_gradients] = probes.average_needs(wall_model_on);
    if (cell_W) {
        update_cell_W();
        if (is_mixture() && transport) update_transport();
        if (all_gradients) update_probe_gradients();
    } else {
        update_primitives();
    }
    ProbeFluxes fluxes;
    probes.sample_averages(step, t, probe_fields(fluxes));
}

RestartArrays Solver::restart_arrays() const {
    RestartArrays arrays = statistics.arrays();
    for (auto && a : probes.arrays()) arrays.push_back(std::move(a));
    for (auto && a : convergence.arrays()) arrays.push_back(std::move(a));
    if (particles) {
        for (auto && a : particles->restart_arrays()) arrays.push_back(std::move(a));
    }
    return arrays;
}

void Solver::update_probe_gradients() {
    // Diffusive fluxes read the gradients of image cells, and modeled walls those of their exchange points
    gated::parallel_for("probe_all_gradients", n_gradient_cells(), viscous_gradient());
    if (wall_model_on) update_wall_model();
}

ProbeFields Solver::probe_fields(ProbeFluxes & fluxes) {
    ProbeFields fields{cell_sampler(),
                       W_cells,
                       probes.any_gradients() ? viscous_gradient() : LSQVertexGradientFunctor{},
                       viscous_gradients,
                       face_reconstruction.get(),
                       physics,
                       boundary_data,
                       is_viscous(),
                       axisymmetric,
                       mesh->face_coords,
                       {},
                       {}};
    if (is_mixture()) {
        fields.cell_gamma = Kokkos::subview(cell_scalars, Kokkos::ALL(), species_names.size());
        if (is_viscous()) fields.transport = cell_transport;
    }
    if (wall_model_on) {
        fields.wall_model = WallModelFunctor{wall_model,        mesh->face_normals, mesh->face_area, W_cells,
                                             viscous_gradients, boundary_data,      wall_model::Gas{physics}};
    }
    fields.fluxes = &fluxes;
    if (is_viscous() && is_mixture()) {
        fluxes.mixture = MixtureViscousFluxFunctor<true>{
            mesh->face_normals, mesh->face_measure, mesh->face_coords, mesh->cell_coords, mesh->cells_of_face,
            mesh->periodic_maps(), mesh->face_shift, boundary_data, mixture, cell_scalars, transport_values,
            transport_gradients, cell_transport, cell_diffusion, {}, {}, axisymmetric, mesh->cell_covariance,
            {}, false, {}};
    } else if (is_viscous()) {
        fluxes.viscous = ViscousFluxFunctor{
            mesh->face_normals, mesh->face_measure, mesh->face_coords, mesh->cell_coords, mesh->cells_of_face,
            mesh->periodic_maps(), mesh->face_shift, W_cells, viscous_gradients, boundary_data, {}, physics,
            axisymmetric, mesh->cell_covariance, {}, false, wall_model.out};
    }
    return fields;
}

void Solver::take_step() {
    const comm::SelfScope scope = communication_scope();
    if (simpler) {
        cell_chemistry.begin_step();
        take_simpler_step();
        halo_current = false;
        Kokkos::fence();
        if (cell_chemistry.adapt_balance()) destroy_step_graph();
        step++;
        t += dt;
        return;
    }
    if (reacting) {
        cell_chemistry.begin_step();
        Kokkos::deep_copy(chem_cost, 0.0_r);
        advance_chemistry(chemistry_pending + 0.5 * static_cast<double>(dt));
        chemistry_pending = 0.0;
        halo_current = false;
    }
    if (double_flux) {
        // The halo cells' [gamma, e0] are frozen from their owners' states after the chemistry
        if (halo.active() && !halo_current) {
            halo.exchange(state());
            halo_current = true;
        }
        freeze_thermodynamics();
        cells_frozen = true;
    }
    time_integrator->take_step(t, dt, solution_vec, rhs_vec, rhs_func);
    for (int tries = 1; step_controller.enabled() && !accept_controlled_step(); tries++) {
        n_rejected++;
        check_rejections(tries);
        // The retry advances the characteristic faces again, from the step's start
        t_characteristic = -std::numeric_limits<rtype>::infinity();
        calc_dt();
        time_integrator->take_step(t, dt, solution_vec, rhs_vec, rhs_func);
    }
    run_health.ledger.end_step(static_cast<double>(dt));
    if (particles) {
        particles->remove_evaporated(state(), [this](const State & s) { halo.exchange(s); });
        particles->relocate();
        particles->migrate();
        particles->inject(t + dt);
        settle_injected_particles();
    }
    if (double_flux) {
        cells_frozen = false;
        reset_energy();
    }
    if (reacting) {
        if (defer_chemistry) {
            chemistry_pending = 0.5 * static_cast<double>(dt);
        } else {
            advance_chemistry(0.5 * static_cast<double>(dt));
        }
    }
    halo_current = false;
    Kokkos::fence();
    if (reacting && cell_chemistry.adapt_balance()) destroy_step_graph();
    step++;
    t += dt;
}

void Solver::update_primitives() {
    if (is_mixture()) {
        update_primitives_mixture();
        return;
    }
    const Euler phys = physics;
    StateView U = conservatives;
    Kokkos::View<rtype *[N_PRIMITIVE]> P = primitives;
    gated::parallel_for("update_primitives", mesh->n_cells, KOKKOS_LAMBDA(const uint32_t i_cell) {
        rtype cons[N_CONSERVATIVE];
        rtype prim[N_PRIMITIVE];
        FOR_I_CONSERVATIVE cons[i] = U(i_cell, i);
        phys.compute_primitives_from_conservatives(prim, cons);
        FOR_I_PRIMITIVE P(i_cell, i) = prim[i];
    });
}

void Solver::check_timed_boundaries() const {
    on_every_rank([&] {
        timed_fields.check();
        dirichlet_states.check();
        timed_inlets.check();
    });
}

void Solver::update_p_max() {
    update_primitives();
    Kokkos::View<rtype *> peak = p_max;
    Kokkos::View<rtype *[N_PRIMITIVE]> P = primitives;
    gated::parallel_for("update_p_max", mesh->n_cells, KOKKOS_LAMBDA(const uint32_t i_cell) {
        peak(i_cell) = Kokkos::max(peak(i_cell), P(i_cell, N_DIM));
    });
}

rtype Solver::next_target_time(const bool unstaged) const {
    rtype t_target = t_stop.value_or(std::numeric_limits<rtype>::infinity());
    t_target = std::min({t_target, next_landing_time(), pause_time});
    for (const auto & writer : data_writers) {
        if (!(unstaged && staged_outputs)) t_target = std::min(t_target, writer->next_time());
    }
    return std::min(t_target, probes.next_time(unstaged));
}

void Solver::calc_dt(const bool overlap) {
    // Halo values are stale after the last stage of the previous step; the
    // first stage of the next one reuses them
    exchange_for_first_stage(overlap);
    update_boundary_states(t);
    dt_cfl1 = calc_dt_cfl1();
    if (!(dt_cfl1 > 0.0_r)) throw DivergedError();
    save_last_good();
    dt = use_cfl ? cfl * dt_cfl1 : dt_fixed;
    if (step_controller.enabled()) {
        // The first step takes the cfl or dt of [run], later ones the controller's
        const rtype dt_next = step_controller.dt_next();
        if (dt_next > 0.0_r) dt = dt_next;
    }
    dt = std::min(dt, sponge_dt_max);
    // Land exactly on t_stop and on time-based output times
    const rtype t_target = next_target_time();
    if (t + dt > t_target && t_target > t) {
        dt = t_target - t;
    }
    if (!(dt > 0.0_r)) {
        throw std::runtime_error("the time step is " + logging::real(double(dt)) + " at step " + std::to_string(step) +
                                 ", t = " + logging::real(double(t)) +
                                 ": it must be positive. Check run.dt, run.cfl, the sponges' and the step "
                                 "controller's limits, and that t_stop is after the initial time.");
    }
    // cfl_local holds dt_cfl1 per cell; convert to local CFL number
    Kokkos::View<rtype *> c = cfl_local;
    const rtype dt_ = dt;
    gated::parallel_for("local_cfl", mesh->n_cells, KOKKOS_LAMBDA(const uint32_t i) {
        c(i) = dt_ / c(i);
    });
}

/**
 * @brief Per-cell stable time step for CFL = 1 (Blazek eqs. 6.20-6.21, C = 4):
 *        dt_i = 2 V_i / (sum_f (|u_n| + a)_f A_f + 4 nu_eff sum_f A_f^2 / V_i),
 *        with the face wave speed taken as the max over the two adjacent cells
 *        (at boundary faces, the cell and the exterior state) and nu_eff = max(4/3, gamma/Pr) mu / rho for viscous flow. Half the
 *        sums over faces stand for Blazek's sums of projected areas.
 */
struct TimeStepFunctor {
    Kokkos::View<uint32_t *> offsets_faces_of_cell;
    Kokkos::View<uint32_t *> faces_of_cell;
    Kokkos::View<int32_t *[2]> cells_of_face;
    Kokkos::View<rtype *[N_DIM]> face_normals;
    Kokkos::View<rtype *> face_area;
    Kokkos::View<rtype *> cell_volume;
    StateView conservatives;
    Kokkos::View<rtype *> dt_local;
    Euler physics;
    Kokkos::View<rtype *[N_DIM]> radius_coords;  // axisymmetric runs: cell_coords, else empty
    Kokkos::View<rtype *[3]> sgs;                // LES: (cell, [mu_t, ...]), else empty
    rtype Pr_t = 1.0_r;
    BoundaryData boundaries;
    PeriodicMaps periodic;
    Kokkos::View<uint8_t *> face_shift;
    rtype viscous_stiffness = 1.0_r;  // the viscous operator's spectral radius over the compact one's

    KOKKOS_INLINE_FUNCTION
    void cell_W(const int32_t i_cell, rtype * W) const {
        rtype cons[N_CONSERVATIVE];
        FOR_I_CONSERVATIVE cons[i] = conservatives(i_cell, i);
        physics.compute_W_from_conservatives(W, cons);
    }

    KOKKOS_INLINE_FUNCTION
    rtype wave_speed(const int32_t i_cell, const rtype * n) const {
        rtype W[N_CONSERVATIVE];
        cell_W(i_cell, W);
        const rtype u_n = dot<N_DIM>(W + 1, n);
        return Kokkos::fabs(u_n) + physics.get_sound_speed_from_pressure_density(W[N_DIM + 1], W[0]);
    }

    KOKKOS_INLINE_FUNCTION
    bool finite(const uint32_t i_cell) const {
        bool all = true;
        FOR_I_CONSERVATIVE all = all && Kokkos::isfinite(conservatives(i_cell, i));
        return all;
    }

    KOKKOS_INLINE_FUNCTION
    void operator()(const uint32_t i_cell, rtype & dt_min) const {
        rtype sum = 0.0;
        rtype sum_area2 = 0.0;
        for (uint32_t k = offsets_faces_of_cell(i_cell); k < offsets_faces_of_cell(i_cell + 1); k++) {
            const uint32_t i_face = faces_of_cell(k);
            rtype n[N_DIM];
            rtype n_vec[N_DIM];
            FOR_I_DIM n_vec[i] = face_normals(i_face, i);
            unit<N_DIM>(n_vec, n);
            const int32_t c0 = cells_of_face(i_face, 0);
            const int32_t c1 = cells_of_face(i_face, 1);
            rtype lambda = wave_speed(c0, n);
            if (c1 >= 0) {
                // The normal in cell 1's frame
                if (periodic.rotated()) periodic.unrotate(face_shift(i_face), n);
                lambda = Kokkos::fmax(lambda, wave_speed(c1, n));
            } else {
                rtype W[N_CONSERVATIVE];
                cell_W(c0, W);
                lambda = Kokkos::fmax(lambda, boundaries.exterior_wave_speed(i_face, W, n, physics.gamma));
            }
            sum += lambda * face_area(i_face);
            sum_area2 += face_area(i_face) * face_area(i_face);
        }
        if (physics.is_viscous()) {
            rtype cons[N_CONSERVATIVE], W[N_CONSERVATIVE];
            FOR_I_CONSERVATIVE cons[i] = conservatives(i_cell, i);
            physics.compute_W_from_conservatives(W, cons);
            const rtype T = W[N_DIM + 1] / (W[0] * physics.R);
            const rtype mu = physics.viscosity(T);
            rtype coeff = Kokkos::fmax(4.0_r / 3.0_r, physics.gamma / physics.Pr) * mu / W[0];
            if (sgs.extent(0) > 0) {
                const rtype mu_t = sgs(i_cell, 0);
                coeff = Kokkos::fmax(4.0_r / 3.0_r * (mu + mu_t), physics.gamma * (mu / physics.Pr + mu_t / Pr_t)) /
                        W[0];
            }
            sum += 4.0_r * viscous_stiffness * coeff * sum_area2 / cell_volume(i_cell);
            if (radius_coords.extent(0) > 0) {
                // Decay of u_r by the hoop stress
                const rtype r = radius_coords(i_cell, 1);
                sum += coeff * cell_volume(i_cell) / (r * r);
            }
        }
        const rtype dt_i = 2.0_r * cell_volume(i_cell) / sum;
        dt_local(i_cell) = dt_i;
        // A negative minimum flags a non-finite state to the run
        dt_min = Kokkos::fmin(dt_min, finite(i_cell) ? dt_i : -1.0_r);
    }
};

rtype Solver::calc_dt_cfl1(Kokkos::View<rtype> on_device) {
    if (is_mixture()) return calc_dt_cfl1_mixture(on_device);
    TimeStepFunctor functor{mesh->offsets_faces_of_cell,
                            mesh->faces_of_cell,
                            mesh->cells_of_face,
                            mesh->face_normals,
                            mesh->face_measure,
                            mesh->cell_measure,
                            conservatives,
                            cfl_local,
                            physics,
                            axisymmetric ? mesh->cell_coords : Kokkos::View<rtype *[N_DIM]>(),
                            les_coefficients,
                            les.Pr_t,
                            boundary_data,
                            mesh->periodic_maps(),
                            mesh->face_shift};
    // Reconstruction gradients: 1D symbol up to 8.2 / h^2 (central stencils fitted exactly; 5.5 by least squares)
    // against the compact gradients' 4 / h^2, with the jump damping of 4/3
    if (polynomial_viscous) functor.viscous_stiffness = 2.05_r;
    if (les_on) {
        eddy_viscosity_of_state(mesh->n_owned());
        if (les.dynamic) {
            update_dynamic_constant();
            update_eddy_viscosity(mesh->n_owned(), true);
        }
    }
    // On comm_space, so that the reduction ahead of the allreduce does not wait
    // for the reconstruction that exchange_for_first_stage() started
    comm::enqueue_wait(comm_space, Kokkos::DefaultExecutionSpace());
    const Kokkos::RangePolicy<> cells(comm_space, 0, mesh->n_owned());
    if (on_device.data()) {
        gated::parallel_reduce("time_step", cells, functor,
                                Kokkos::Min<rtype, Kokkos::DefaultExecutionSpace::memory_space>(on_device));
        comm::enqueue_wait(Kokkos::DefaultExecutionSpace(), comm_space);
        return 0.0;
    }
    gated::parallel_reduce("time_step", cells, functor,
                            Kokkos::Min<rtype, Kokkos::DefaultExecutionSpace::memory_space>(dt_reduce_slot()));
    comm::enqueue_wait(Kokkos::DefaultExecutionSpace(), comm_space);
    return reduce_dt();
}

Kokkos::View<rtype> Solver::dt_reduce_slot() {
    if (!step_reduce.is_allocated()) step_reduce = Kokkos::View<rtype *>("step_reduce", N_STEP_REDUCE);
    return Kokkos::View<rtype>(step_reduce.data());
}

rtype Solver::reduce_dt() {
    control_contributed = run_control::pending();
    const Kokkos::View<rtype *> values = step_reduce;
    const int contributed = control_contributed;
    gated::parallel_for("time_step_requests", run_control::N_REQUESTS, KOKKOS_LAMBDA(const int k) {
        values(k + 1) = (contributed >> k) & 1 ? rtype(-1) : rtype(0);
    });
    if (is_distributed()) comm::allreduce_device(values, comm::Op::MIN, halo.uses_nccl());
    const auto reduced = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), values);
    control_reduced = 0;
    for (int k = 0; k < run_control::N_REQUESTS; k++) {
        if (reduced(k + 1) < 0) control_reduced |= 1 << k;
    }
    return reduced(0);
}

/**
 * @brief Traction of the fluid on boundary faces, t = p n - tau . n with n
 *        pointing out of the fluid. Pressure is the adjacent cell's; on walls
 *        the velocity gradient is corrected with the wall velocity as in the
 *        viscous flux.
 */
struct ForceFunctor {
    Kokkos::View<uint32_t *> faces;
    Kokkos::View<rtype *[N_DIM]> normals;
    Kokkos::View<rtype *[N_DIM]> face_coords;
    Kokkos::View<rtype *[N_DIM]> cell_coords;
    Kokkos::View<int32_t *[2]> cells_of_face;
    Kokkos::View<rtype *[N_CONSERVATIVE]> W;
    Kokkos::View<rtype *[N_CONSERVATIVE][N_DIM]> gradients;
    BoundaryData boundaries;
    Euler physics;
    bool viscous;
    Kokkos::View<rtype *[3]> mixture_transport;  // viscous mixtures: (cell, [mu, ...]), else empty
    bool axisymmetric = false;  // per radian: tractions weighted by the face radius

    WallModelFlux wall_model = {};  // modeled walls: their stress and heat flux, else empty

    struct value_type {
        rtype v[2 * N_DIM + 1];
    };

    KOKKOS_INLINE_FUNCTION
    void init(value_type & sum) const {
        for (int i = 0; i < 2 * N_DIM + 1; i++) sum.v[i] = 0.0;
    }

    KOKKOS_INLINE_FUNCTION
    void join(value_type & dst, const value_type & src) const {
        for (int i = 0; i < 2 * N_DIM + 1; i++) dst.v[i] += src.v[i];
    }

    KOKKOS_INLINE_FUNCTION
    void operator()(const uint32_t k, value_type & total) const {
        rtype * sum = total.v;
        const uint32_t f = faces(k);
        const int32_t c = cells_of_face(f, 0);
        rtype n_A[N_DIM];
        FOR_I_DIM n_A[i] = normals(f, i);
        rtype n[N_DIM];
        unit<N_DIM>(n_A, n);
        if (axisymmetric) FOR_I_DIM n_A[i] *= face_coords(f, 1);
        FOR_I_DIM sum[i] += W(c, N_DIM + 1) * n_A[i];
        if (!viscous) return;
        const BoundaryCondition & bc = boundaries.bcs(boundaries.face_bc(f));
        if (bc.modeled && wall_model.active()) {
            const int32_t row = wall_model.face_index(f);
            if (row < 0) return;
            const rtype A = Kokkos::sqrt(dot<N_DIM>(n_A, n_A));
            FOR_I_DIM sum[N_DIM + i] -= A * wall_model.flux(row, i);
            sum[2 * N_DIM] += A * wall_model.flux(row, N_DIM);
            return;
        }
        rtype g[N_DIM][N_DIM];
        for (uint8_t v = 0; v < N_DIM; v++) {
            FOR_I_DIM g[v][i] = gradients(c, 1 + v, i);
        }
        if (bc.is_wall()) {
            rtype dn = 0.0;
            FOR_I_DIM dn += (face_coords(f, i) - cell_coords(c, i)) * n[i];
            for (uint8_t v = 0; v < N_DIM; v++) {
                const rtype correction = (bc.data[1 + v] - W(c, 1 + v)) / dn - dot<N_DIM>(g[v], n);
                FOR_I_DIM g[v][i] += correction * n[i];
            }
        }
        const rtype mu = mixture_transport.extent(0) > 0 ? mixture_transport(c, 0)
                                                         : physics.viscosity(W(c, N_DIM + 1) / (W(c, 0) * physics.R));
        rtype tau_n[N_DIM];
        rtype u[N_DIM];
        FOR_I_DIM u[i] = bc.is_wall() ? bc.data[1 + i] : W(c, 1 + i);
        viscous_traction(mu, g, n_A, tau_n, axisymmetric ? hoop_divergence(face_coords(f, 1), u, g) : 0.0_r);
        FOR_I_DIM sum[N_DIM + i] -= tau_n[i];
    }
};

void Solver::reduce_force(const Kokkos::View<uint32_t *> & faces, double * out) {
    const comm::SelfScope scope = communication_scope();
    // The gradients and the wall model read the halo, stale after the last stage
    update_cell_W();
    if (is_viscous()) {
        gated::parallel_for("force_gradients", n_gradient_cells(), viscous_gradient());
        if (is_mixture()) update_transport();
        if (wall_model_on) update_wall_model();
    }
    ForceFunctor functor{faces, mesh->face_normals, mesh->face_coords, mesh->cell_coords, mesh->cells_of_face,
                         W_cells, viscous_gradients, boundary_data, physics, is_viscous(),
                         is_mixture() ? cell_transport : Kokkos::View<rtype *[3]>(), axisymmetric, wall_model.out};
    using DeviceMemory = Kokkos::DefaultExecutionSpace::memory_space;
    constexpr size_t n = 2 * N_DIM + 1;
    const Kokkos::View<rtype *> sum = monitor_sums;
    gated::parallel_reduce("force", faces.extent(0), functor,
                            Kokkos::View<ForceFunctor::value_type, DeviceMemory, Kokkos::MemoryUnmanaged>(
                                reinterpret_cast<ForceFunctor::value_type *>(sum.data())));
    if (is_distributed()) comm::allreduce_device(Kokkos::View<rtype *>(sum.data(), n), comm::Op::SUM, halo.uses_nccl());
    gated::parallel_for("force_out", 1, KOKKOS_LAMBDA(const int) {
        for (size_t i = 0; i < n; i++) out[i] = static_cast<double>(sum(i));
    });
}

std::array<rtype, 2 * N_DIM + 1> Solver::calc_force(const Kokkos::View<uint32_t *> & faces) {
    const comm::SelfScope scope = communication_scope();
    allocate_monitors();
    reduce_force(faces, monitor_results.data());
    const auto values = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), monitor_results);
    std::array<rtype, 2 * N_DIM + 1> F;
    for (size_t i = 0; i < 2 * N_DIM + 1; i++) F[i] = static_cast<rtype>(values(i));
    return F;
}

void Solver::write_force_row(ForceMonitor & monitor, const double * values) {
    monitor.last = {"forces_" + monitor.zone, step, double(t), {}};
    const auto columns = force_columns(monitor.modeled);
    for (size_t i = 0; i < columns.size(); i++) monitor.last.values.emplace_back(columns[i].first, values[i]);
    if (!monitor.out) return;
    *monitor.out << step << "," << std::setprecision(12) << t;
    for (size_t i = 0; i < 2 * N_DIM; i++) *monitor.out << "," << static_cast<rtype>(values[i]);
    if (monitor.modeled) *monitor.out << "," << static_cast<rtype>(values[2 * N_DIM]);
    *monitor.out << "\n";
    monitor.out->flush();
}

void Solver::write_forces() {
    for (size_t k = 0; k < force_monitors.size(); k++) {
        if (step % force_monitors[k].interval != 0) continue;
        allocate_monitors();
        monitor_reductions(k);
        const auto all = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), monitor_results);
        write_force_row(force_monitors[k], all.data() + monitor_offsets[k]);
    }
}

std::array<rtype, N_CONSERVATIVE> Solver::integrate_conservatives() {
    const comm::SelfScope scope = communication_scope();
    std::array<rtype, N_CONSERVATIVE> total;
    StateView U = conservatives;
    Kokkos::View<rtype *> vol = mesh->cell_measure;
    for (uint8_t i_var = 0; i_var < N_CONSERVATIVE; i_var++) {
        rtype sum = 0.0;
        gated::parallel_reduce("integrate", mesh->n_owned(), KOKKOS_LAMBDA(const uint32_t i, rtype & s) {
            s += U(i, i_var) * vol(i);
        }, sum);
        total[i_var] = sum;
    }
    return is_distributed() ? comm::allreduce(total, comm::Op::SUM) : total;
}

/**
 * @brief Per-cell contributions to Solver::integrate_flow_statistics.
 */
struct FlowStatisticsFunctor {
    Kokkos::View<rtype *[N_CONSERVATIVE]> W;
    Kokkos::View<rtype *[N_PRIMITIVE]> primitives;
    Kokkos::View<rtype *[N_CONSERVATIVE][N_DIM]> gradients;
    Kokkos::View<rtype *> volume;
    Kokkos::View<rtype *[N_DIM]> radius_coords;  // axisymmetric runs: cell_coords, else empty

    struct value_type {
        rtype v[N_FLOW_STATISTICS];
    };

    KOKKOS_INLINE_FUNCTION
    void init(value_type & sum) const {
        for (int i = 0; i < N_FLOW_STATISTICS; i++) sum.v[i] = 0.0;
    }

    KOKKOS_INLINE_FUNCTION
    void join(value_type & dst, const value_type & src) const {
        for (int i = 0; i < N_FLOW_STATISTICS; i++) dst.v[i] += src.v[i];
    }

    KOKKOS_INLINE_FUNCTION
    void operator()(const uint32_t c, value_type & sum) const {
        const rtype rho = W(c, 0);
        const rtype T = primitives(c, N_DIM + 1);
        const rtype V = volume(c);
        rtype u2 = 0.0, div = 0.0;
        FOR_I_DIM {
            u2 += W(c, 1 + i) * W(c, 1 + i);
            div += gradients(c, 1 + i, i);
        }
        if (radius_coords.extent(0) > 0) div += W(c, 2) / radius_coords(c, 1);
        // gradients(c, 1 + k, i) = d u_k / d x_i
        rtype omega2 = 0.0;
        if constexpr (N_DIM == 2) {
            const rtype w = gradients(c, 2, 0) - gradients(c, 1, 1);
            omega2 = w * w;
        } else {
            for (uint8_t k = 0; k < 3; k++) {
                const uint8_t a = static_cast<uint8_t>((k + 1) % 3), b = static_cast<uint8_t>((k + 2) % 3);
                const rtype w = gradients(c, 1 + b, a) - gradients(c, 1 + a, b);
                omega2 += w * w;
            }
        }
        sum.v[0] += 0.5_r * rho * u2 * V;
        sum.v[1] += 0.5_r * rho * omega2 * V;
        sum.v[2] += div * div * V;
        sum.v[3] += W(c, N_DIM + 1) * div * V;
        sum.v[4] += u2 * V;
        sum.v[5] += omega2 * V;
        sum.v[6] += rho * rho * V;
        sum.v[7] += T * V;
        sum.v[8] += T * T * V;
    }
};

void Solver::update_velocity_gradients() {
    update_cell_W();
    if (face_reconstruction->has_cell_gradients()) {
        face_reconstruction->cell_gradients(W_cells, viscous_gradients, mesh->n_owned());
    } else {
        gated::parallel_for("statistics_gradients", mesh->n_owned(), viscous_gradient());
    }
}

void Solver::update_cell_W() {
    halo.exchange(state());
    update_boundary_states(t);
    compute_cell_W();
}

void Solver::compute_cell_W() {
    if (is_mixture()) {
        update_cell_states_and_primitives();
        return;
    }
    const Euler phys = physics;
    StateView U = conservatives;
    Kokkos::View<rtype *[N_CONSERVATIVE]> W = W_cells;
    gated::parallel_for("statistics_W", mesh->n_cells, KOKKOS_LAMBDA(const uint32_t i_cell) {
        rtype cons[N_CONSERVATIVE], W_c[N_CONSERVATIVE];
        FOR_I_CONSERVATIVE cons[i] = U(i_cell, i);
        phys.compute_W_from_conservatives(W_c, cons);
        FOR_I_CONSERVATIVE W(i_cell, i) = W_c[i];
    });
    update_primitives();
}

void Solver::reduce_flow_statistics(double * out) {
    const comm::SelfScope scope = communication_scope();
    update_velocity_gradients();
    FlowStatisticsFunctor functor{W_cells, primitives, viscous_gradients, mesh->cell_measure,
                                  axisymmetric ? mesh->cell_coords : Kokkos::View<rtype *[N_DIM]>()};
    using DeviceMemory = Kokkos::DefaultExecutionSpace::memory_space;
    const Kokkos::View<rtype *> sum = monitor_sums;
    gated::parallel_reduce("statistics", mesh->n_owned(), functor,
                            Kokkos::View<FlowStatisticsFunctor::value_type, DeviceMemory, Kokkos::MemoryUnmanaged>(
                                reinterpret_cast<FlowStatisticsFunctor::value_type *>(sum.data())));
    if (is_distributed()) {
        comm::allreduce_device(Kokkos::View<rtype *>(sum.data(), N_FLOW_STATISTICS), comm::Op::SUM, halo.uses_nccl());
    }
    gated::parallel_for("statistics_out", 1, KOKKOS_LAMBDA(const int) {
        for (size_t i = 0; i < N_FLOW_STATISTICS; i++) out[i] = static_cast<double>(sum(i));
    });
}

std::array<rtype, N_FLOW_STATISTICS> Solver::integrate_flow_statistics() {
    const comm::SelfScope scope = communication_scope();
    allocate_monitors();
    reduce_flow_statistics(monitor_results.data());
    const auto values = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), monitor_results);
    std::array<rtype, N_FLOW_STATISTICS> sums;
    for (size_t i = 0; i < N_FLOW_STATISTICS; i++) sums[i] = static_cast<rtype>(values(i));
    return sums;
}

void Solver::update_vortex_fields() {
    Kokkos::View<rtype *[N_CONSERVATIVE][N_DIM]> g = viscous_gradients;
    Kokkos::View<rtype **> out = vortex_fields;
    gated::parallel_for("vortex_fields", mesh->n_owned(), KOKKOS_LAMBDA(const uint32_t c) {
#if N_DIM == 2
        out(c, 0) = g(c, 2, 0) - g(c, 1, 1);
#else
        for (uint8_t k = 0; k < 3; k++) {
            const uint8_t a = static_cast<uint8_t>((k + 1) % 3), b = static_cast<uint8_t>((k + 2) % 3);
            out(c, k) = g(c, 1 + b, a) - g(c, 1 + a, b);
        }
#endif
    });
}

void Solver::update_derived_fields() {
    derived::Inputs inputs{.W = W_cells,
                           .gradients = viscous_gradients,
                           .gamma = physics.get_gamma(),
                           .radius_coords = axisymmetric ? mesh->cell_coords : Kokkos::View<rtype *[N_DIM]>(),
                           .primitives = primitives};
    if (is_mixture()) {
        inputs.cell_gamma = Kokkos::subview(cell_scalars, Kokkos::ALL(), species_names.size());
        inputs.Y = cell_scalars;
        inputs.thermo = mixture.thermo;
        inputs.flamelet = mixture.flamelet;
        if (derived_selection.need(derived::need::VISCOUS)) {
            update_transport();
            inputs.transport = cell_transport;
        }
        if (derived_selection.need(derived::need::SPECIES_GRADIENTS)) {
            derived::scalar_gradients(derived_settings, cell_scalars, viscous_gradient(), boundary_data.bc_Y,
                                      mesh->n_cells, mesh->n_owned(), derived_workspace);
            inputs.scalar_gradients = derived_workspace.gradients;
        }
    }
    derived::compute(derived_selection, derived_settings, inputs, mesh->n_owned(), derived_fields);
}

void Solver::write_integrals() {
    if (integral_monitor.interval == 0 || step % integral_monitor.interval != 0) return;
    allocate_monitors();
    monitor_reductions(force_monitors.size());
    const auto all = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), monitor_results);
    write_integral_row(all.data() + monitor_offsets[force_monitors.size()]);
}

void Solver::write_integral_row(const double * monitored) {
    std::vector<double> values;
    for (size_t i = 0; i < N_FLOW_STATISTICS; i++) values.push_back(double(static_cast<rtype>(monitored[i])));
    if (integral_monitor.budget) values.insert(values.end(), monitored + N_FLOW_STATISTICS + 2,
                                               monitored + N_FLOW_STATISTICS + 2 + N_BUDGET);
    if (les_on && les.dynamic) values.push_back(double(static_cast<rtype>(monitored[N_FLOW_STATISTICS])));
    if (dynamic_efficiency()) values.push_back(monitored[N_FLOW_STATISTICS + 1]);
    const auto columns = integral_columns();
    integral_monitor.last = {"integrals", step, double(t), {}};
    for (size_t i = 0; i < values.size(); i++) integral_monitor.last.values.emplace_back(columns[i].first, values[i]);
    if (!integral_monitor.out) return;
    *integral_monitor.out << step << "," << std::setprecision(12) << t;
    for (const double v : values) *integral_monitor.out << "," << v;
    *integral_monitor.out << "\n";
    integral_monitor.out->flush();
}
