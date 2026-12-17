/**
 * @file data_writer.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Data writer class implementation.
 * @version 0.2
 * @date 2024-01-11
 *
 * @copyright Copyright (c) 2024 Matthew Bonanni
 *
 */

#include "data_writer.h"
#include "node_projection.h"

#include "comm.h"
#include "diagnostic_code.h"
#include "input.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <optional>
#include <sstream>
#include <string_view>
#include <thread>
#include <unistd.h>
#include <unordered_map>

#include "common_io.h"
#include "compression.h"
#include "file_format.h"
#include "json.h"
#include "log.h"
#include "mesh_block.h"
#include "provenance.h"

namespace {

const std::unordered_map<std::string, Compression> COMPRESSION_TYPES = {
    {"none", Compression::NONE},
    {"zlib", Compression::ZLIB},
};

double seconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

uint64_t file_bytes(const std::string & filename) {
    std::error_code error;
    const auto size = std::filesystem::file_size(filename, error);
    return error ? 0 : uint64_t(size);
}

/** @brief Flush a file written by this process to its storage. */
void sync_file(const std::string & filename) {
    const int fd = ::open(filename.c_str(), O_RDONLY);
    const bool synced = fd >= 0 && ::fsync(fd) == 0;
    if (fd >= 0) ::close(fd);
    if (!synced) throw cannot_write("the restart file", filename);
}

/**
 * @brief The one thread that hashes written files for the run log, first in first out. A run writing
 *        faster than it hashes waits to queue more, rather than taking more cores from the solver.
 */
class HashQueue {
    public:
        static HashQueue & instance() {
            static HashQueue queue;
            return queue;
        }

        /** @brief Queue a job, waiting while the queue is full. @return the job's completion */
        std::future<void> submit(std::function<void()> job) {
            std::packaged_task<void()> task(std::move(job));
            std::future<void> done = task.get_future();
            std::unique_lock lock(mutex);
            if (!worker.joinable()) worker = std::thread([this] { work(); });
            room.wait(lock, [this] { return jobs.size() < CAPACITY; });
            jobs.push_back(std::move(task));
            ready.notify_one();
            return done;
        }

        HashQueue(const HashQueue &) = delete;
        HashQueue & operator=(const HashQueue &) = delete;

    private:
        static constexpr size_t CAPACITY = 2;

        HashQueue() = default;

        ~HashQueue() {
            {
                std::lock_guard lock(mutex);
                stopping = true;
            }
            ready.notify_one();
            if (worker.joinable()) worker.join();
        }

        void work() {
            std::unique_lock lock(mutex);
            while (true) {
                ready.wait(lock, [this] { return stopping || !jobs.empty(); });
                if (jobs.empty()) return;
                std::packaged_task<void()> task = std::move(jobs.front());
                jobs.pop_front();
                room.notify_all();
                lock.unlock();
                task();
                lock.lock();
            }
        }

        std::mutex mutex;
        std::condition_variable ready, room;
        std::deque<std::packaged_task<void()>> jobs;
        bool stopping = false;
        std::thread worker;
};

} // namespace

DataWriter::Settings DataWriter::read(const Input & input) {
    Settings out;
    if (!input.contains("prefix")) {
        throw missing_key(input, "write_data.prefix",
                          "Add prefix = \"...\": the path the files start with, e.g. \"out/flow\"");
    }
    const bool has_interval = contains_optional(input, "interval");
    const bool has_time_interval = contains_optional(input, "time_interval");
    if (has_interval == has_time_interval) {
        throw InputError({.key = "write_data",
                          .line = line_of(input),
                          .message = has_interval ? "sets both interval and time_interval; specify exactly one"
                                                  : "specify exactly one of interval and time_interval",
                          .fix = "Use interval for every N steps, or time_interval for every T of simulated time"});
    }
    out.prefix = find_value<std::string>(input, "prefix");
    if (has_interval) {
        out.interval = find_value<uint64_t>(input, "interval");
        if (out.interval == 0) {
            throw InputError({.key = "write_data.interval",
                              .line = line_of(input, "interval"),
                              .message = "must be positive",
                              .fix = "Give the number of steps between files"});
        }
    } else {
        out.time_interval = find_real(input, "time_interval", dim::time);
        if (!(out.time_interval > 0.0_r)) {
            throw InputError({.key = "write_data.time_interval",
                              .line = line_of(input, "time_interval"),
                              .message = "must be positive",
                              .fix = "Give the simulated time between files"});
        }
    }
    if (contains_optional(input, "format")) {
        out.format = find_option(FORMAT_TYPES, "write_data.format", find_value<std::string>(input, "format"),
                                 line_of(input, "format"))
                         ->second;
    } else {
        std::vector<std::string> names;
        for (const auto & entry : FORMAT_TYPES) names.push_back(entry.first);
        std::sort(names.begin(), names.end());
        record_options("write_data.format", names);
    }
    const bool restart = out.format == DataFormat::RESTART;
    if (input.contains("particle_fields")) {
        out.particle_fields = find_value<std::vector<std::string>>(input, "particle_fields");
        out.particles = true;
    }
    out.mesh_output = !out.particles || input.contains("fields");
    record_options("write_data.particles", {"combined", "separate"});
    const std::string layout = find_value_or<std::string>(input, "particles", "combined");
    if (layout != "combined" && layout != "separate") {
        throw not_accepted(input, "write_data.particles", layout, {"combined", "separate"});
    }
    out.combined = layout == "combined";
    if (!restart && out.mesh_output) {
        if (!input.contains("fields")) {
            throw missing_key(input, "write_data.fields",
                              "Add fields = [\"RHO\", \"U\", \"P\"], for example, or particle_fields for particles");
        }
        out.fields = find_value<std::vector<std::string>>(input, "fields");
        if (out.fields.empty()) {
            throw InputError({.key = "write_data.fields",
                              .line = line_of(input, "fields"),
                              .message = "is empty",
                              .fix = "List the fields to write, e.g. [\"RHO\", \"U\", \"P\"]"});
        }
    }
    // Keys that don't apply are tested for unrecorded, so the key catalog lists them only where they apply
    const auto & given = input.as_table().unobserved();
    record_when("write_data.series", "format = \"vtkhdf\" (the default with HDF5)");
    if (out.format && *out.format != DataFormat::VTKHDF) {
        if (given.contains("series")) throw InputError("write_data.series is for format = \"vtkhdf\".");
    } else if (contains_optional(input, "series")) {
        out.series = find_value<bool>(input, "series");
    }
    const std::string compression_str = find_value_or<std::string>(input, "compression", "none");
    out.compression =
        find_option(COMPRESSION_TYPES, "write_data.compression", compression_str, line_of(input, "compression"))->second;
    const bool compressed = out.compression != Compression::NONE;
    record_when("write_data.chunk_cells", "format = \"restart\" and compression = \"zlib\"");
    if (!restart || !compressed) {
        if (given.contains("chunk_cells")) throw InputError("write_data.chunk_cells is for compressed restart files.");
    } else if (contains_optional(input, "chunk_cells")) {
        out.chunk_cells = find_value<uint64_t>(input, "chunk_cells");
        if (out.chunk_cells == 0) throw InputError("write_data.chunk_cells must be positive.");
    }
    record_when("write_data.relative_error", "compression = \"zlib\", and format is not \"restart\"");
    if (restart || !compressed) {
        if (given.contains("relative_error")) {
            throw InputError(restart ? "write_data.relative_error: restart files are lossless."
                                     : "write_data.relative_error needs compression = \"zlib\".");
        }
    } else if (contains_optional(input, "relative_error")) {
        out.relative_error = double(find_real(input, "relative_error", dim::none));
        if (!(out.relative_error > 0.0 && out.relative_error < 1.0)) {
            throw InputError("write_data.relative_error must be between 0 and 1.");
        }
    }
    out.high_order = find_optional<bool>(input, "high_order", HIGH_ORDER_UNSET);
    out.c0 = continuity::read_c0(input, "write_data");
    if (out.c0 && restart) {
        throw InputError(Diagnostic{.key = "write_data." + continuity::KEY,
                                    .line = line_of(input, continuity::KEY),
                                    .message = "= \"" + continuity::C0 + "\" is for snapshots; restart files hold the "
                                               "cell averages",
                                    .fix = "Remove " + continuity::KEY,
                                    .docs = "docs/guide/output.md#continuous-volumes"});
    }
    return out;
}

void DataWriter::init(const Input & input,
                      std::vector<Data> & data,
                      std::shared_ptr<Mesh> mesh_in,
                      const std::vector<std::string> & restart_variables,
                      const CellSubset * cell_subset,
                      const std::string & prefix_in,
                      LagrangeView * view_in,
                      NodeValues * nodes_in) {
    const Settings settings = read(input);
    prefix = prefix_in.empty() ? settings.prefix : prefix_in;
    interval = settings.interval;
    time_interval = settings.time_interval;

    this->mesh = mesh_in;
    owned_by_id = mesh->cells_by_global_id();
    std::erase_if(owned_by_id, [&](uint32_t c) { return c >= mesh->n_owned(); });
    const bool many_writers = mesh->n_global_cells > 0 && comm::size() > 1;
    mesh_output = settings.mesh_output;
    if (settings.format) {
        format = *settings.format;
        if (mesh->has_polyhedra() && format != DataFormat::VTU && format != DataFormat::RESTART) {
            throw InputError({.key = "write_data.format",
                              .line = line_of(input, "format"),
                              .message = "= \"" + FORMAT_NAMES.at(format) + "\" holds no polyhedral cells yet, and "
                                         "this mesh has some (issue #484)",
                              .fix = "Set format = \"vtu\", or remove format (VTU is then the default)",
                              .docs = "docs/guide/meshes.md#polyhedral-cells"});
        }
    } else if (mesh->has_polyhedra()) {
        format = DataFormat::VTU;
    } else if (!have_hdf5() || (many_writers && !have_parallel_hdf5())) {
        format = DataFormat::VTU;
        static bool told = false;
        if (!told && comm::is_root()) {
            logging::warning(diagnostic_code::FORMAT_VTU, std::string("[[write_data]] writes VTU files: the default format, \"vtkhdf\", needs a build "
                                         "with ") +
                             (have_hdf5() ? "parallel HDF5 on several ranks" : "HDF5 (Mallard_ENABLE_HDF5=ON)") +
                             "; set format = \"vtu\" to silence this.");
        }
        told = true;
    } else {
        format = DataFormat::VTKHDF;
    }

    if (settings.particles && format != DataFormat::VTKHDF) {
        const bool chosen = settings.format.has_value();
        throw InputError({.key = "write_data.particle_fields",
                          .line = line_of(input, "particle_fields"),
                          .message = chosen ? "is written as format = \"vtkhdf\" only, not \"" +
                                                  FORMAT_NAMES.at(format) + "\""
                                     : have_hdf5() ? "is written as VTKHDF, which needs parallel HDF5 on several ranks"
                                                   : "is written as VTKHDF, which needs a build with HDF5",
                          .fix = chosen ? "Set format = \"vtkhdf\", or write the particles from another [[write_data]]"
                                 : have_hdf5() ? "Rebuild with a parallel HDF5, or run on one rank"
                                               : "Rebuild with -DMallard_ENABLE_HDF5=ON",
                          .docs = "docs/guide/output.md#particle-snapshots"});
    }
    combined = settings.combined && mesh_output && settings.particles;
    std::vector<std::string> variables = settings.fields;
    if (format == DataFormat::RESTART) {
        if (restart_variables.empty()) {
            variables.assign(CONSERVATIVE_NAMES.begin(), CONSERVATIVE_NAMES.end());
        } else {
            variables = restart_variables;
        }
    }
    auto unknown_variable = [&](const std::string & var, const std::string & message) {
        std::vector<std::string> names;
        for (const auto & data_var : data) names.push_back(data_var.name());
        std::sort(names.begin(), names.end());
        return InputError({.key = "write_data.fields",
                           .line = line_of(input, "fields"),
                           .message = message,
                           .valid = names,
                           .suggestion = suggest_value(var, names),
                           .fix = "Vectors also go by their name without _X, _Y, _Z (e.g. U); a trailing * selects "
                                  "every field it starts (e.g. Y_*); mallard list fields input.toml lists them",
                           .docs = "docs/guide/output.md#solution-snapshots-write_data"});
    };
    auto find_data = [&](const std::string & name) -> const Data * {
        for (const auto & data_var : data) {
            if (data_var.name() == name) return &data_var;
        }
        return nullptr;
    };
    // A trailing * selects every variable with that prefix (e.g. Y_* for all mass fractions)
    std::vector<std::string> expanded;
    for (const auto & var : variables) {
        if (var.empty() || var.back() != '*') {
            expanded.push_back(var);
            continue;
        }
        const std::string stem = var.substr(0, var.size() - 1);
        const size_t n_before = expanded.size();
        for (const auto & data_var : data) {
            if (data_var.name().rfind(stem, 0) == 0) expanded.push_back(data_var.name());
        }
        if (expanded.size() == n_before) {
            throw unknown_variable(var, "no field matches \"" + var + "\"");
        }
    }
    variables = expanded;
    for (const auto & var : variables) {
        Field field{var, {}, {}};
        if (const Data * scalar = find_data(var)) {
            field.components.push_back(scalar);
        } else if (format != DataFormat::RESTART) {
            // A vector name (e.g. U) collects its components U_X, U_Y(, U_Z)
            const char * suffixes[3] = {"_X", "_Y", "_Z"};
            FOR_I_DIM {
                if (const Data * component = find_data(var + suffixes[i])) field.components.push_back(component);
            }
            if (field.components.size() != N_DIM) field.components.clear();
        }
        if (field.components.empty() && var == "Q") {
            throw InputError({.key = "write_data.fields",
                              .line = line_of(input, "fields"),
                              .message = "Q was renamed to Q_CRITERION in 0.10.0",
                              .suggestion = "Q_CRITERION",
                              .fix = "Write \"Q_CRITERION\" instead of \"Q\"",
                              .docs = "docs/guide/output.md#derived-fields"});
        }
        if (field.components.empty()) {
            throw unknown_variable(var, "unknown field \"" + var + "\"");
        }
        if (format != DataFormat::RESTART) field.description = field_units::describe(var);
        fields.push_back(field);
    }

    if (format == DataFormat::HDF5 || format == DataFormat::VTKHDF) {
        const std::string name = FORMAT_NAMES.at(format);
        if (!have_hdf5()) {
            throw InputError({.key = "write_data.format",
                              .line = line_of(input, "format"),
                              .message = "\"" + name + "\" needs a build with HDF5, and this one has none",
                              .fix = "Use format = \"vtu\", or rebuild with -DMallard_ENABLE_HDF5=ON"});
        }
        if (many_writers && !have_parallel_hdf5()) {
            throw InputError({.key = "write_data.format",
                              .line = line_of(input, "format"),
                              .message = "\"" + name + "\" on several ranks needs parallel HDF5, and this build's "
                                         "HDF5 is serial",
                              .fix = "Use format = \"vtu\", run on one rank, or rebuild against a parallel HDF5"});
        }
    }
    one_file = format == DataFormat::VTKHDF && settings.series.value_or(true);
    // The collection of the mesh and its particles is the series index
    combined = combined && one_file;
    if (settings.c0) {
        if (!nodes_in) throw std::logic_error("DataWriter: continuity = \"C0\" without the projection");
        nodes = nodes_in;
        std::vector<Field> cell_fields;
        for (const Field & field : fields) {
            const bool point = std::ranges::all_of(field.components, [&](const Data * d) { return nodes_in->point_field(d->name()); });
            (point ? node_fields : cell_fields).push_back(field);
            for (const Data * d : point ? field.components : std::vector<const Data *>{}) {
                if (std::ranges::find(nodes_in->requested, d->name()) == nodes_in->requested.end()) {
                    nodes_in->requested.push_back(d->name());
                }
            }
        }
        fields = std::move(cell_fields);
        if (node_fields.empty()) {
            throw InputError(Diagnostic{.key = "write_data.fields",
                                        .line = line_of(input, "fields"),
                                        .message = "has no field with values at the nodes for " + continuity::KEY +
                                                   " = \"" + continuity::C0 + "\"",
                                        .fix = "Add one of RHO, U, P, T, MACH, ... to fields, or remove " + continuity::KEY,
                                        .docs = "docs/guide/output.md#continuous-volumes"});
        }
    }

    if (cell_subset) {
        if (format != DataFormat::VTU && format != DataFormat::VTKHDF) {
            throw InputError({.key = "write_data.region",
                              .line = line_of(input, input.contains("region") ? "region" : "regions"),
                              .message = "a region is written only as vtkhdf or vtu",
                              .fix = "Set format = \"vtkhdf\" or \"vtu\" for this [[write_data]]"});
        }
        subset = true;
        region_name = cell_subset->name;
        subset_update = cell_subset->update;
        subset_solution = cell_subset->solution;
        if (subset_update) {
            subset_fractions = cell_subset->moving_fractions;
            h_subset_fractions = subset_mirrors(Kokkos::View<double *>(
                Kokkos::view_alloc(Kokkos::WithoutInitializing, "region_fractions"), subset_fractions.extent(0)));
            subset_time = Kokkos::View<rtype>("region_time");
        }
        fraction_values = Kokkos::View<rtype *, Kokkos::LayoutStride>::host_mirror_type(
            "REGION_FRACTION", Kokkos::LayoutStride(subset_update ? mesh->n_cells : cell_subset->fractions.size(), 1));
        fraction = std::make_unique<Data>("REGION_FRACTION", fraction_values);
        fields.push_back(Field{"REGION_FRACTION", {fraction.get()}, field_units::describe("REGION_FRACTION")});
        if (!subset_update) select_subset(cell_subset->cells, cell_subset->fractions);
    }

    compression = settings.compression;
    if (compression != Compression::NONE) {
        const bool hdf5 = format == DataFormat::HDF5 || format == DataFormat::VTKHDF;
        if (hdf5 ? !have_hdf5_deflate() : !compression::have_zlib()) {
            throw std::runtime_error(hdf5
                                         ? "DataWriter: compression = \"zlib\" needs an HDF5 library with the deflate filter."
                                         : "DataWriter: compression = \"zlib\" needs a build with zlib (configure with "
                                           "Mallard_ENABLE_ZLIB=ON).");
        }
    }
    if (settings.chunk_cells > 0) chunk_cells = settings.chunk_cells;
    relative_error = settings.relative_error;

    const bool whole_mesh = !cell_subset && (format == DataFormat::VTU || format == DataFormat::VTKHDF);
    if (settings.high_order.has_value() && !whole_mesh) {
        throw InputError({.key = "write_data.high_order",
                          .line = line_of(input, "high_order"),
                          .message = "is for vtkhdf and vtu snapshots of the whole mesh",
                          .fix = "Remove high_order here: restart and xdmf files and regions hold cell values",
                          .docs = "docs/guide/output.md#high-order-view"});
    }
    const bool teno = view_in && view_in->order > 0;
    const auto writable = [&](const Field & f) { return view_in->can_write(f.name, nodes != nullptr); };
    const bool node_field = teno && (std::ranges::any_of(fields, writable) || std::ranges::any_of(node_fields, writable));
    if (whole_mesh && settings.high_order.value_or(node_field)) {
        if (!teno) {
            throw InputError({.key = "write_data.high_order",
                              .line = line_of(input, "high_order"),
                              .message = "needs the polynomials of a TENO reconstruction; this run's has none",
                              .fix = "Set [numerics.face_reconstruction] type = \"TENO\", or remove high_order",
                              .docs = "docs/guide/output.md#high-order-view"});
        }
        if (!node_field) {
            throw InputError({.key = "write_data.high_order",
                              .line = line_of(input, "high_order"),
                              .message = "needs a field with values at the nodes; none of fields has",
                              .fix = "Add one of RHO, U, P, T, MACH, ... to fields, or remove high_order",
                              .docs = "docs/guide/output.md#high-order-view"});
        }
        high_order = std::make_unique<DataWriter>();
        high_order->init_view(*this, *view_in);
    }

    if (output_files_enabled()) create_parent_directories("the output", prefix);
}

void DataWriter::init_view(const DataWriter & main, LagrangeView & view_in) {
    view = &view_in;
    prefix = main.prefix + "_high_order";
    interval = main.interval;
    time_interval = main.time_interval;
    format = main.format;
    mesh = main.mesh;
    owned_by_id = main.owned_by_id;
    one_file = main.one_file;
    compression = main.compression;
    relative_error = main.relative_error;
    welded = main.nodes != nullptr;
    if (welded) view_in.welded.wanted = true;
    std::vector<Field> all = main.fields;
    all.insert(all.end(), main.node_fields.begin(), main.node_fields.end());
    for (const Field & field : all) {
        if (!view_in.can_write(field.name, welded)) {
            fields.push_back(field);
            continue;
        }
        node_fields.push_back(Field{field.name, {}, field.description});
        if (std::ranges::find(view_in.requested, field.name) == view_in.requested.end()) {
            view_in.requested.push_back(field.name);
        }
    }
}

void DataWriter::add_companion(std::shared_ptr<Mesh> other, const std::vector<Data> & data, const std::string & suffix) {
    auto w = std::make_unique<DataWriter>();
    w->prefix = prefix + suffix;
    w->interval = interval;
    w->time_interval = time_interval;
    w->format = format;
    w->one_file = one_file;
    w->compression = compression;
    w->chunk_cells = chunk_cells;
    w->relative_error = relative_error;
    w->async = async;
    w->io_threads = io_threads;
    w->mesh = std::move(other);
    w->owned_by_id = w->mesh->cells_by_global_id();
    std::erase_if(w->owned_by_id, [&](uint32_t c) { return c >= w->mesh->n_owned(); });
    for (const Data & d : data) w->fields.push_back(Field{d.name(), {&d}, field_units::describe(d.name())});
    companions.push_back(std::move(w));
}

DataWriter::Values DataWriter::capture_view(const bool expand) const {
    Values values = capture(mesh->n_owned(), false, true);
    if (expand && view->n_entries() != mesh->n_owned()) {
        for (size_t f = 0; f < fields.size(); f++) {
            const size_t n_comp = fields[f].n_vtk_components();
            std::vector<rtype> out;
            out.reserve(view->n_entries() * n_comp);
            for (size_t k = 0; k + 1 < view->first_entry.size(); k++) {
                for (uint64_t e = view->first_entry[k]; e < view->first_entry[k + 1]; e++) {
                    out.insert(out.end(), values[f].begin() + std::ptrdiff_t(k * n_comp),
                               values[f].begin() + std::ptrdiff_t((k + 1) * n_comp));
                }
            }
            values[f] = std::move(out);
        }
    }
    for (const Field & field : node_fields) {
        const rtype * v = welded ? view->welded.values(field.name) : view->values(field.name);
        values.emplace_back(v, v + view_points() * LagrangeView::components(field.name));
    }
    return values;
}

void DataWriter::stage_subset(const Kokkos::View<const rtype> & time) {
    subset_update(time);
    copy_to_pinned(subset_mirrors, h_subset_fractions, subset_fractions);
}

void DataWriter::select_subset(const std::vector<uint32_t> & cells, const std::vector<double> & fractions) {
    subset_cells = cells;
    subset_ids.clear();
    std::sort(subset_cells.begin(), subset_cells.end(),
              [&](uint32_t a, uint32_t b) { return mesh->h_global_cell(a) < mesh->h_global_cell(b); });
    std::vector<uint64_t> global;
    for (uint32_t c : subset_cells) global.push_back(mesh->h_global_cell(c));
    std::vector<uint64_t> all = mesh->n_global_cells > 0 ? comm::allgatherv(global) : global;
    std::sort(all.begin(), all.end());
    n_subset = all.size();
    for (uint64_t g : global) {
        subset_ids.push_back(static_cast<uint64_t>(std::lower_bound(all.begin(), all.end(), g) - all.begin()));
    }
    for (size_t c = 0; c < fraction_values.extent(0); c++) fraction_values(c) = static_cast<rtype>(fractions[c]);
    vtkhdf.built = false;
    vtu_mesh.clear();
}

OutputSummary DataWriter::summary() const {
    const std::string file = prefix + (format == DataFormat::RESTART  ? "_*.restart"
                                       : format == DataFormat::HDF5   ? "_*.h5"
                                       : format == DataFormat::VTKHDF ? (one_file ? ".vtkhdf" : "_*.vtkhdf")
                                                                      : "_*.vtu");
    std::vector<std::string> parts;
    if (!mesh_output) return particle_summary();
    if (subset) {
        parts.push_back(region_name + ", " + (subset_update ? std::string("its cells at each write") : logging::count(n_subset, "cell")));
    }
    if (compression == Compression::ZLIB) {
        parts.push_back(relative_error > 0.0 ? "zlib to relative error " + logging::real(relative_error) : "zlib");
    }
    if (format != DataFormat::RESTART) {
        std::string names;
        for (const auto & field : fields) names += (names.empty() ? "" : ", ") + field.name;
        if (!names.empty()) parts.push_back(names);
        if (nodes) {
            names.clear();
            for (const auto & field : node_fields) names += (names.empty() ? "" : ", ") + field.name;
            parts.push_back("C0 at the nodes: " + names);
        }
    }
    if (particles) parts.push_back("particles " + particle_summary().contents);
    if (high_order) {
        parts.push_back("high-order view " + high_order->index_file() + " (degree " + std::to_string(high_order->view->order) + ")");
    }
    std::string contents;
    for (const std::string & part : parts) contents += (contents.empty() ? "" : "; ") + part;
    return {.kind = FORMAT_NAMES.at(format),
            .file = file,
            .steps = interval,
            .seconds = interval > 0 ? 0.0 : double(time_interval),
            .contents = contents};
}

OutputSummary DataWriter::particle_summary() const {
    std::string contents = particles->region.empty() ? "every particle" : "the particles in " + particles->region;
    contents += ": positions, ID";
    for (const auto & f : particles->fields) contents += ", " + f.name;
    if (combined) contents += ", a block of the series index (ParaView 6.0 and later)";
    return {.kind = "particles",
            .file = combined ? prefix + ".vtkhdf" : particles->prefix + (one_file ? ".vtkhdf" : "_*.vtkhdf"),
            .steps = interval,
            .seconds = interval > 0 ? 0.0 : double(time_interval),
            .contents = contents};
}

void DataWriter::set_particles(std::vector<ParticleField> particle_fields, std::function<ParticleCloud()> capture,
                               const std::string & region) {
    particles = std::make_unique<ParticleOutput>();
    particles->fields = std::move(particle_fields);
    particles->capture = std::move(capture);
    particles->region = region;
    particles->prefix = prefix + "_particles";
}

std::string DataWriter::particle_index_file() const {
    if (!particles) return "";
    return (combined ? prefix : particles->prefix) + (one_file ? ".vtkhdf" : ".vtkhdf.series");
}

double DataWriter::snapshot_bytes() const {
    const uint32_t n_out = subset ? static_cast<uint32_t>(subset_cells.size()) : mesh->n_owned();
    uint64_t ids = 0;
    for (uint32_t k = 0; k < n_out; k++) ids += mesh->h_n_nodes_of_cell(subset ? subset_cells[k] : k);
    const bool distributed = mesh->n_global_cells > 0;
    std::array<uint64_t, 3> counts = {n_out, view ? view_points() : ids, view ? view->n_entries() : n_out};
    if (distributed && comm::size() > 1) counts = comm::allreduce(counts, comm::Op::SUM);
    const double cells = double(counts[2]);
    const double points = view ? double(counts[1]) : double(distributed ? mesh->n_global_nodes : mesh->n_nodes);
    double values = 0.0;
    for (const Field & field : fields) values += cells * (format == DataFormat::RESTART ? 1 : field.n_vtk_components());
    for (const Field & field : node_fields) values += points * node_components(field);
    const double mesh_bytes = 3.0 * points * sizeof(rtype) + double(counts[1]) * 8.0 + cells * 9.0;
    const bool repeated = mesh_output && (format == DataFormat::VTU || (format == DataFormat::VTKHDF && !one_file));
    return values * sizeof(rtype) + (repeated ? mesh_bytes : 0.0);
}

std::string DataWriter::index_file() const {
    if (!mesh_output) return particle_index_file();
    switch (format) {
        case DataFormat::VTKHDF: return prefix + (one_file ? ".vtkhdf" : ".vtkhdf.series");
        case DataFormat::HDF5: return prefix + ".xmf";
        case DataFormat::VTU: return prefix + ".pvd";
        default: return last_file;
    }
}

bool DataWriter::due(uint64_t step, rtype t) const { return output_clock().due(step, t); }

bool DataWriter::reads(const Data & data) const {
    return std::any_of(fields.begin(), fields.end(), [&](const Field & field) {
        return std::find(field.components.begin(), field.components.end(), &data) != field.components.end();
    });
}

rtype DataWriter::due_time() const { return output_clock().due_time(); }

void DataWriter::due_limits(const uint64_t step, uint64_t & step_limit, rtype & t_limit) const {
    if (interval > 0) {
        step_limit = std::min(step_limit, (step / interval + 1) * interval);
    } else {
        t_limit = std::min(t_limit, due_time());
    }
}

rtype DataWriter::next_time() const { return output_clock().next_time(); }

DataWriter::~DataWriter() {
    try {
        if (pending.valid()) pending.get();
    } catch (...) {
        // Unwinding from another error, or the run ended without finish()
    }
    // The hash jobs fill the records
    for (const auto & w : recording) {
        if (w->hashed.valid()) w->hashed.wait();
    }
}

bool DataWriter::run(std::function<void()> job, bool allow_async) {
    auto timed = [this, job = std::move(job)]() {
        const auto start = std::chrono::steady_clock::now();
        job();
        t_writing += seconds_since(start);
    };
    if (async && allow_async) {
        pending = std::async(std::launch::async, std::move(timed));
        return true;
    }
    timed();
    return false;
}

void DataWriter::start_record(uint64_t step, double t, const std::string & kind, const std::string & path,
                              const std::string & reason) {
    in_flight = std::make_unique<InFlight>();
    in_flight->step = step;
    in_flight->t = t;
    in_flight->kind = kind;
    in_flight->path = path;
    in_flight->reason = reason;
    in_flight->chunk_bytes = file_hash::chunk_bytes();
}

void DataWriter::hash_written() {
    queue_hashing(std::move(in_flight));
    if (particles) queue_hashing(std::move(particles->in_flight));
}

void DataWriter::queue_hashing(std::unique_ptr<InFlight> w) {
    if (!w) return;
    if (!w->hash.empty()) {
        // A shared file is complete, and has its name, once every rank is here
        const bool shared = std::ranges::any_of(w->hash, &ToHash::shared);
        if (shared) comm::barrier();
        // The record waits for its hashes, and only a full queue holds up the run
        const auto start = std::chrono::steady_clock::now();
        w->hashed = HashQueue::instance().submit([p = w.get(), rank = uint64_t(comm::rank()),
                                                  ranks = uint64_t(comm::size())]() {
            const auto hashing = std::chrono::steady_clock::now();
            for (const ToHash & h : p->hash) {
                Hashed out{.file = {.path = h.name, .bytes = file_bytes(h.file), .hash = {}}, .shared = h.shared, .first = 0};
                if (h.contents && std::filesystem::exists(h.file)) {
                    const uint64_t n = file_hash::n_chunks(out.file.bytes, p->chunk_bytes);
                    out.first = h.shared ? n * rank / ranks : 0;
                    const uint64_t last = h.shared ? n * (rank + 1) / ranks : n;
                    out.file.hash.chunks = file_hash::chunks(h.file, out.first, last, p->chunk_bytes);
                }
                p->hashed_files.push_back(std::move(out));
            }
            p->seconds = seconds_since(hashing);
        });
        t_hash_queue += seconds_since(start);
    }
    recording.push_back(std::move(w));
}

void DataWriter::record_hashed(bool wait) {
    const bool collective = mesh->n_global_cells > 0 && comm::size() > 1;
    while (!recording.empty()) {
        InFlight & w = *recording.front();
        int32_t done = wait || !w.hashed.valid() ||
                       w.hashed.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
        if (collective) done = comm::allreduce(done, comm::Op::MIN);
        if (!done) return;
        if (w.hashed.valid()) w.hashed.get();
        t_hashing += w.seconds;
        gather_hashes(w, collective);
        logging::written(w.step, w.t, w.kind, w.path, w.reason, prefix, w.files);
        if (w.kind != "particles") last_record = Recorded{w.step, w.t, w.kind, w.path};
        recording.pop_front();
    }
}

void DataWriter::gather_hashes(InFlight & w, bool collective) const {
    std::vector<Hashed> all = std::move(w.hashed_files);
    if (collective) {
        std::string mine;
        for (const Hashed & h : all) {
            mine += h.file.path + "\n" + std::to_string(h.file.bytes) + "\n" + std::to_string(int(h.shared)) + "\n" +
                    std::to_string(h.first) + "\n" + std::to_string(h.file.hash.chunks.size()) + "\n";
            for (const std::string & c : h.file.hash.chunks) mine += c + "\n";
        }
        all.clear();
        for (const std::string & theirs : comm::allgather(mine)) {
            std::istringstream in(theirs);
            Hashed h;
            std::string bytes, shared, first, n;
            while (std::getline(in, h.file.path) && std::getline(in, bytes) && std::getline(in, shared) &&
                   std::getline(in, first) && std::getline(in, n)) {
                h.file.bytes = std::stoull(bytes);
                h.shared = shared == "1";
                h.first = std::stoull(first);
                h.file.hash.chunks.resize(std::stoull(n));
                for (std::string & c : h.file.hash.chunks) std::getline(in, c);
                all.push_back(h);
            }
        }
    }
    // A shared file's shares, in rank order, are its chunks in order
    w.files.clear();
    std::vector<std::vector<std::string>> chunks;
    std::vector<uint64_t> expected;
    std::map<std::string, size_t> shared_at;
    for (Hashed & h : all) {
        const auto [it, added] = h.shared ? shared_at.emplace(h.file.path, w.files.size())
                                          : std::pair{shared_at.end(), true};
        if (added) {
            w.files.push_back({.path = h.file.path, .bytes = h.file.bytes, .hash = {}});
            chunks.emplace_back();
            expected.push_back(file_hash::n_chunks(h.file.bytes, w.chunk_bytes));
        }
        auto & list = chunks[added ? chunks.size() - 1 : it->second];
        list.insert(list.end(), h.file.hash.chunks.begin(), h.file.hash.chunks.end());
    }
    for (size_t i = 0; i < w.files.size(); i++) {
        if (chunks[i].size() == expected[i]) w.files[i].hash = file_hash::of_chunks(std::move(chunks[i]), w.chunk_bytes);
    }
}

void DataWriter::finish() {
    const auto start = std::chrono::steady_clock::now();
    publish_restart(true);
    if (pending.valid()) pending.get();
    // Every rank's part of the files is written before any rank reads them
    if (comm::size() > 1) comm::barrier();
    hash_written();
    record_hashed(true);
    t_blocking += seconds_since(start);
    if (high_order) high_order->finish();
    for (auto & companion : companions) companion->finish();
}

void DataWriter::publish_restart(bool wait) {
    if (partial_file.empty()) return;
    const bool collective = mesh->n_global_cells > 0 && comm::size() > 1;
    if (!wait) {
        auto ready = [](const std::future<void> & f) {
            return !f.valid() || f.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
        };
        int32_t done = ready(pending);
        if (collective) done = comm::allreduce(done, comm::Op::MIN);
        if (!done) return;
    }
    const std::string partial = std::exchange(partial_file, {});
    std::exception_ptr error;
    try {
        if (pending.valid()) pending.get();
    } catch (...) {
        error = std::current_exception();
    }
    int32_t written = !error;
    if (collective) written = comm::allreduce(written, comm::Op::MIN);
    if (error) std::rethrow_exception(error);
    if (!written) throw std::runtime_error("Another rank could not write its part of " + partial + ".");
    int32_t renamed = 1;
    std::error_code rename_error;
    if (comm::is_root()) {
        std::filesystem::rename(partial, last_file, rename_error);
        renamed = !rename_error;
    }
    if (collective) renamed = comm::allreduce(renamed, comm::Op::MIN);
    if (rename_error) {
        errno = rename_error.value();
        throw cannot_write("the restart file", last_file);
    }
    if (!renamed) throw std::runtime_error("Rank 0 could not give " + partial + " its name " + last_file + ".");
    if (in_flight && (collective || comm::is_root())) in_flight->hash.push_back({last_file, last_file, true, collective});
    hash_written();
}

DataWriter::Values DataWriter::capture(uint32_t n_cells, bool in_subset, bool by_id) const {
    if (in_subset) n_cells = static_cast<uint32_t>(subset_cells.size());
    const uint32_t * cell = in_subset ? subset_cells.data() : by_id ? owned_by_id.data() : nullptr;
    Values values(fields.size());
    for (size_t f = 0; f < fields.size(); f++) values[f].resize(size_t(n_cells) * fields[f].n_vtk_components());
    // The run waits for this copy: blocks of cells of every field on io_threads threads
    constexpr uint32_t BLOCK = 1u << 18;
    const size_t n_blocks = (size_t(n_cells) + BLOCK - 1) / BLOCK;
    compression::parallel_for(fields.size() * n_blocks, io_threads, [&](size_t task) {
        const Field & field = fields[task / n_blocks];
        const uint32_t n_comp = field.n_vtk_components();
        const uint32_t first = static_cast<uint32_t>(task % n_blocks) * BLOCK;
        const uint32_t last = std::min(n_cells, first + BLOCK);
        rtype * out = values[task / n_blocks].data();
        if (n_comp == 1) {
            const Data & data = *field.components[0];
            for (uint32_t i = first; i < last; i++) out[i] = data[cell ? cell[i] : i];
            return;
        }
        for (uint32_t i = first; i < last; i++) {
            for (uint32_t k = 0; k < n_comp; k++) out[size_t(i) * n_comp + k] = field.value(cell ? cell[i] : i, k);
        }
    });
    if (nodes) {
        for (const Field & field : node_fields) {
            const uint32_t n_comp = field.n_vtk_components();
            std::vector<rtype> local(size_t(mesh->n_nodes) * n_comp, rtype(0));
            for (size_t k = 0; k < field.components.size(); k++) {
                const rtype * v = nodes->values(field.components[k]->name());
                for (uint32_t n = 0; n < mesh->n_nodes; n++) local[size_t(n) * n_comp + k] = v[n];
            }
            values.push_back(std::move(local));
        }
    }
    return values;
}

std::vector<rtype> DataWriter::at_nodes(const Field & field, const std::vector<rtype> & local,
                                        const std::vector<uint32_t> & at) const {
    const uint32_t n_comp = field.n_vtk_components();
    std::vector<rtype> out(at.size() * n_comp);
    for (size_t i = 0; i < at.size(); i++) {
        for (uint32_t k = 0; k < n_comp; k++) out[i * n_comp + k] = local[size_t(at[i]) * n_comp + k];
    }
    return out;
}

void DataWriter::write(uint64_t step, rtype t, bool force, const RestartAttributes & attributes,
                       const RestartFaces & faces, const RestartArrays & arrays) {
    const bool staged = std::exchange(subset_staged, false);
    if (!(due(step, t) || force) || step == step_last) {
        return;
    }
    const auto start = std::chrono::steady_clock::now();
    // One snapshot at a time: the previous one is written before the next is taken
    publish_restart(true);
    if (pending.valid()) pending.get();
    hash_written();
    record_hashed(false);
    const bool distributed = mesh->n_global_cells > 0;
    const bool root = comm::is_root();
    const std::string stem = snapshot_stem(interval > 0 || format == DataFormat::RESTART ? step : n_snapshots);
    const Block block = snapshot_of(step, t, force);
    ParticleCloud cloud;
    if (particles) cloud = particles->capture();
    if (subset_update) {
        if (!staged) {
            Kokkos::deep_copy(subset_time, t);
            stage_subset(subset_time);
            Kokkos::fence("region_fractions");
        }
        const std::vector<double> fractions(h_subset_fractions.data(),
                                            h_subset_fractions.data() + h_subset_fractions.extent(0));
        std::vector<uint32_t> cells;
        for (uint32_t c = 0; c < mesh->n_owned(); c++) {
            if (fractions[c] > 0.0) cells.push_back(c);
        }
        select_subset(cells, fractions);
    }
    if (!mesh_output) {
        // Particles only
    } else if (format == DataFormat::RESTART) {
        // Written under another name, so that no file of this name is ever incomplete
        last_file = stem + ".restart";
        start_record(step, double(t), "restart", last_file, block.reason);
        write_restart(partial_name(last_file), block, attributes, faces, arrays);
        partial_file = partial_name(last_file);
        publish_restart(false);
    } else if (format == DataFormat::HDF5) {
        last_file = stem + ".h5";
        history.push_back({double(t), static_cast<int64_t>(step), last_file});
        start_record(step, double(t), "xdmf", last_file, block.reason);
        // Parallel HDF5 writes collectively through MPI, which only the main thread calls
        const bool collective = distributed && comm::size() > 1;
        if (distributed || root) {
            const bool new_mesh = !hdf5_mesh_written && !hdf5_reuse_mesh;
            if ((root || collective) && new_mesh) {
                in_flight->hash.push_back({prefix + "_mesh.h5", prefix + "_mesh.h5", true, collective});
            }
            if (root || collective) in_flight->hash.push_back({last_file, last_file, true, collective});
            auto job = [this, stem, block, root, new_mesh, values = capture(mesh->n_owned()), series = history]() {
                if (!hdf5_mesh_written) {
                    write_hdf5_mesh();
                    if (root && new_mesh) {
                        publish_file("the HDF5 mesh file", prefix + "_mesh.h5");
                        n_bytes += file_bytes(prefix + "_mesh.h5");
                    }
                }
                write_hdf5(stem, block, values);
                if (root) {
                    publish_file("the HDF5 snapshot", stem + ".h5");
                    n_bytes += file_bytes(stem + ".h5");
                    write_xdmf(stem, series);
                }
            };
            run(std::move(job), !collective);
        }
    } else if (format == DataFormat::VTKHDF) {
        // A file per snapshot, written once; with series, an index of them as the series file
        const std::string filename = stem + ".vtkhdf";
        last_file = filename;
        history.push_back({double(t), static_cast<int64_t>(step), filename});
        start_record(step, double(t), "vtkhdf", filename, block.reason);
        const bool collective = distributed && comm::size() > 1;
        if (distributed || root) {
            const bool mesh_file = writes_vtkhdf_mesh();
            if (root || collective) {
                if (mesh_file) in_flight->hash.push_back({vtkhdf_mesh_file(), vtkhdf_mesh_file(), true, collective});
                in_flight->hash.push_back({filename, filename, true, collective});
            }
            auto job = [this, filename, block, root, mesh_file,
                        values = view ? capture_view(false) : capture(mesh->n_owned(), subset), list = history]() {
                write_vtkhdf(filename, block, values);
                if (root) {
                    publish_file("the VTKHDF file", filename);
                    n_bytes += file_bytes(filename) + (mesh_file ? file_bytes(vtkhdf_mesh_file()) : 0);
                    if (one_file) {
                        series_steps.push_back(vtkhdf_series::describe(filename).at(0));
                        // A collection with the particles is written once they are
                        if (!combined) vtkhdf_series::write_index(prefix + ".vtkhdf", series_steps);
                    } else {
                        write_vtkhdf_series(list);
                    }
                }
            };
            run(std::move(job), !collective);
        }
    } else {
        // Distributed runs: one piece per rank and a .pvtu index
        std::ostringstream piece;
        piece << stem;
        if (distributed) piece << "_p" << std::setw(4) << std::setfill('0') << comm::rank();
        const std::string filename = stem + (distributed ? ".pvtu" : ".vtu");
        last_file = filename;
        history.push_back({double(t), static_cast<int64_t>(step), filename});
        start_record(step, double(t), "vtu", filename, block.reason);
        const int n_ranks = comm::size();
        if (distributed || root) {
            in_flight->hash.push_back({piece.str() + ".vtu", piece.str() + ".vtu"});
            if (distributed && root) in_flight->hash.push_back({filename, filename});
            auto job = [this, piece = piece.str() + ".vtu", filename, stem, block, root, distributed, n_ranks,
                        values = view ? capture_view(true) : capture(mesh->n_owned(), subset, true),
                        series = history]() mutable {
                write_vtu(partial_name(piece), block, values);
                publish_file("the snapshot", piece);
                n_bytes += file_bytes(piece);
                if (distributed && root) {
                    write_pvtu(partial_name(filename), std::filesystem::path(stem).filename().string(), n_ranks, block);
                    publish_file("the snapshot", filename);
                }
                if (root) write_pvd(series);
            };
            run(std::move(job));
        }
    }
    if (particles) write_particle_snapshot(step, t, force, std::move(cloud));
    if (format != DataFormat::RESTART && !pending.valid()) hash_written();
    OutputClock clock = output_clock();
    clock.written(t);
    n_written = clock.n_written;
    if (format != DataFormat::RESTART) n_snapshots++;
    step_last = step;
    t_last = t;
    n_files++;
    t_blocking += seconds_since(start);
    if (high_order) high_order->write(step, t, force);
    for (auto & companion : companions) companion->write(step, t, force);
}

void DataWriter::write_particle_snapshot(const uint64_t step, const rtype t, const bool force, ParticleCloud cloud) {
    const bool distributed = mesh->n_global_cells > 0;
    const bool root = comm::is_root();
    const bool collective = distributed && comm::size() > 1;
    const std::string filename = particle_file(interval > 0 ? step : n_snapshots);
    const Block block = particle_block(step, t, force);
    particles->history.push_back({double(t), static_cast<int64_t>(step), filename});
    // A collection's particles are part of the mesh's record; separate ones have their own
    InFlight * record = in_flight.get();
    if (!combined) {
        particles->in_flight = std::make_unique<InFlight>();
        record = particles->in_flight.get();
        record->step = step;
        record->t = double(t);
        record->kind = "particles";
        record->path = filename;
        record->reason = block.reason;
        record->chunk_bytes = file_hash::chunk_bytes();
    }
    if (!distributed && !root) return;
    if (root || collective) record->hash.push_back({filename, filename, true, collective});
    auto job = [this, filename, block, root, cloud = std::move(cloud), series = particles->history]() {
        const auto start = std::chrono::steady_clock::now();
        write_particles(filename, block, cloud);
        if (root) {
            publish_file("the particle snapshot", filename);
            n_bytes += file_bytes(filename);
            if (one_file) {
                particles->series_steps.push_back(vtkhdf_series::describe(filename).at(0));
                if (combined) {
                    vtkhdf_series::write_collection(prefix + ".vtkhdf", file_format::VTKHDF_OUTPUT.version,
                                                    {{MESH_BLOCK, series_steps}, {PARTICLE_BLOCK, particles->series_steps}});
                } else {
                    vtkhdf_series::write_index(particles->prefix + ".vtkhdf", particles->series_steps);
                }
            } else {
                write_series_index(particles->prefix, series);
            }
        }
        t_writing += seconds_since(start);
    };
    // Parallel HDF5 writes collectively through MPI, which only the main thread calls
    run_after_pending(std::move(job), !collective);
}

std::string DataWriter::particle_file(const uint64_t number) const {
    std::ostringstream stem;
    stem << particles->prefix << "_" << std::setw(LEN_STEP) << std::setfill('0') << number;
    return stem.str() + ".vtkhdf";
}

void DataWriter::run_after_pending(std::function<void()> job, const bool allow_async) {
    if (!async || !allow_async) {
        if (pending.valid()) pending.get();
        job();
        return;
    }
    // After the mesh of the snapshot, if it is being written
    auto mesh_written = std::make_shared<std::future<void>>(std::move(pending));
    pending = std::async(std::launch::async, [mesh_written, job = std::move(job)]() {
        if (mesh_written->valid()) mesh_written->get();
        job();
    });
}

DataWriter::Block DataWriter::particle_block(const uint64_t step, const rtype t, const bool force) const {
    std::vector<snapshot_block::Field> list;
    for (const auto & field : particles->fields) {
        const auto d = particle_field_description(field.name);
        list.push_back({field.name, d ? d->units() : "", d ? d->long_name : "particle quantity " + field.name,
                        "float64", 0.0, snapshot_block::value::POINT_VALUE, {}});
    }
    return snapshot_block::make(step, double(t), snapshot_block::current_reason(force), "vtkhdf",
                                file_format::PARTICLE_OUTPUT.version, std::move(list));
}

DataWriter::Block DataWriter::snapshot_of(uint64_t step, rtype t, bool force) const {
    std::vector<snapshot_block::Field> list;
    const char * stored = sizeof(rtype) == 8 ? "float64" : "float32";
    for (const auto & field : fields) {
        snapshot_block::Field f{field.name, field.description.units(), field.description.long_name, stored,
                                relative_error, "", {}};
        if (format == DataFormat::RESTART) {
            const auto d = field_units::find(field.name);
            f.units = d ? d->units() : "";
            f.long_name = d ? d->long_name : "";
            f.relative_error = 0.0;
        }
        list.push_back(std::move(f));
    }
    for (const auto & field : node_fields) {
        list.push_back({field.name, field.description.units(), field.description.long_name, stored, relative_error,
                        snapshot_block::value::POINT_VALUE, {}});
    }
    const int64_t version = format == DataFormat::RESTART  ? file_format::RESTART.version
                            : format == DataFormat::HDF5   ? file_format::HDF5_OUTPUT.version
                            : format == DataFormat::VTKHDF ? VTKHDF_MESH_VERSION
                                                           : file_format::VTU_OUTPUT.version;
    Block block = snapshot_block::make(step, double(t), snapshot_block::current_reason(force), FORMAT_NAMES.at(format),
                                       version, std::move(list));
    if (view) block.reconstruction = {view->method, view->reconstruction_order, {"cell_average"}};
    if (nodes || welded) block.continuity = continuity::C0;
    return block;
}

std::string DataWriter::cell_methods(const std::string & name) const {
    if (!snapshot_blocks) return "";
    snapshot_block::Field f;
    f.name = name;
    f.value = snapshot_block::value_kind(name);
    return snapshot_block::cell_methods(f);
}

std::string DataWriter::set_interval(uint64_t steps, const bool apply) {
    if (interval == 0) return "is written every time_interval; set that instead";
    if (steps == 0) return "interval must be positive";
    if (!apply) return "";
    interval = steps;
    if (high_order) high_order->interval = steps;
    return "";
}

std::string DataWriter::set_time_interval(rtype value, rtype t, const bool apply) {
    if (interval > 0) return "is written every interval steps; set that instead";
    if (!(value > 0.0_r)) return "time_interval must be positive";
    if (!apply) return "";
    time_interval = value;
    n_written = static_cast<uint64_t>(std::floor(t / time_interval + precision_tol(1e-9, 1e-5))) + 1;
    if (high_order) high_order->set_time_interval(value, t);
    return "";
}

std::string DataWriter::snapshot_attribute() const {
    return interval > 0 || format == DataFormat::RESTART ? "" : "snapshots " + prefix;
}

void DataWriter::resume(uint64_t step, rtype t, const double * n_before) {
    step_last = step;
    t_last = t;
    if (interval > 0) {
        n_written = step / interval + 1;
    } else {
        n_written = static_cast<uint64_t>(std::floor(t / time_interval + precision_tol(1e-9, 1e-5))) + 1;
    }
    history.clear();
    if (format == DataFormat::HDF5) {
        hdf5_mesh_written = false;
        hdf5_reuse_mesh = std::filesystem::exists(prefix + "_mesh.h5");
        resume_xdmf(t);
    } else if (format == DataFormat::VTKHDF) {
        resume_vtkhdf(t);
    } else {
        resume_pvd(t);
    }
    if (particles) resume_particles(t);
    n_snapshots = mesh_output ? history.size() : particles->history.size();
    if (high_order) {
        // Numbered with the snapshots, whose count the restart files keep
        high_order->resume(step, t);
        high_order->n_snapshots = std::max(n_snapshots, n_before ? static_cast<uint64_t>(*n_before) : 0);
    }
    if (!n_before || static_cast<uint64_t>(*n_before) <= n_snapshots) return;
    // The index lost entries: never overwrite a snapshot still on disk
    n_snapshots = static_cast<uint64_t>(*n_before);
    while (snapshot_exists(n_snapshots)) n_snapshots++;
    if (comm::is_root()) {
        logging::warning(diagnostic_code::SNAPSHOT_INDEX, index_file() + " lists " + std::to_string(history.size()) + " of the " +
                         std::to_string(static_cast<uint64_t>(*n_before)) +
                         " snapshots up to the restart time; numbering continues at " + std::to_string(n_snapshots));
    }
}

std::string DataWriter::snapshot_stem(uint64_t number) const {
    std::ostringstream stream;
    stream << prefix << "_" << std::setw(LEN_STEP) << std::setfill('0') << number;
    return stream.str();
}

bool DataWriter::snapshot_exists(uint64_t number) const {
    const std::string stem = snapshot_stem(number);
    return std::ranges::any_of(std::array{".vtu", ".pvtu", ".vtkhdf", ".h5"},
                               [&](const char * extension) { return std::filesystem::exists(stem + extension); });
}

void DataWriter::resume_pvd(rtype t) {
    // Keep the entries of the previous run's .pvd up to the restart time
    std::ifstream in(prefix + ".pvd");
    std::string line;
    const std::filesystem::path dir = std::filesystem::path(prefix).parent_path();
    while (std::getline(in, line)) {
        const size_t a = line.find("timestep=\"");
        const size_t b = line.find("file=\"");
        if (a == std::string::npos || b == std::string::npos) continue;
        const double t_entry = std::stod(line.substr(a + 10));
        const size_t b0 = b + 6;
        const std::string file = line.substr(b0, line.find('"', b0) - b0);
        const size_t s = line.find(" step=\"");
        const int64_t step_entry = s == std::string::npos ? -1 : std::stoll(line.substr(s + 7));
        if (t_entry <= static_cast<double>(t) * (1.0 + 1.0e-12) + 1.0e-300) {
            history.push_back({t_entry, step_entry, (dir / file).string()});
        }
    }
}

namespace {

constexpr char RESTART_MAGIC[16] = "MALLARD-RESTART";
// Codec of the chunks of compressed restart files (version 5)
constexpr uint32_t RESTART_CODEC_ZLIB = 1;
constexpr char PROVENANCE_MAGIC[16] = "MLRD-PROVENANCE";
constexpr char SNAPSHOT_MAGIC[16] = "MLRD-SNAPSHOT";
constexpr std::streamoff TRAILER_TAIL = sizeof(uint64_t) + sizeof(PROVENANCE_MAGIC);

void append_trailer(std::vector<char> & out, const std::string & text, const char (&magic)[16]) {
    out.insert(out.end(), text.begin(), text.end());
    const uint64_t length = text.size();
    out.insert(out.end(), reinterpret_cast<const char *>(&length), reinterpret_cast<const char *>(&length) + 8);
    out.insert(out.end(), magic, magic + sizeof(magic));
}

/**
 * @brief Trailers, after everything else in a restart file: (version 7) the
 *        snapshot block, its length as a uint64 and SNAPSHOT_MAGIC, then (any
 *        version since 0.9) the run block, its length and PROVENANCE_MAGIC.
 *        Readers that stop after the faces skip them.
 */
std::vector<char> restart_trailers(const std::string & snapshot) {
    std::vector<char> out;
    append_trailer(out, snapshot, SNAPSHOT_MAGIC);
    append_trailer(out, provenance::json(), PROVENANCE_MAGIC);
    return out;
}

/** @brief The JSON of the trailer with this magic that ends at byte end of the file, or "" if there is none. */
std::string read_trailer(std::ifstream & in, std::streamoff end, const char (&expected)[16]) {
    in.clear();
    if (end < TRAILER_TAIL) return "";
    in.seekg(end - TRAILER_TAIL);
    uint64_t length = 0;
    char magic[16] = {};
    in.read(reinterpret_cast<char *>(&length), sizeof(length));
    in.read(magic, sizeof(magic));
    if (!in.good() || std::memcmp(magic, expected, sizeof(magic)) != 0 ||
        length > static_cast<uint64_t>(end - TRAILER_TAIL)) {
        return "";
    }
    std::string text(length, '\0');
    in.seekg(end - TRAILER_TAIL - static_cast<std::streamoff>(length));
    in.read(text.data(), static_cast<std::streamsize>(length));
    return in.good() ? text : "";
}

/** @brief The JSON of the run block's and the snapshot block's trailers, "" for those the file lacks. */
std::pair<std::string, std::string> read_trailers(std::ifstream & in) {
    in.clear();
    in.seekg(0, std::ios::end);
    const std::streamoff size = in.tellg();
    std::string run = read_trailer(in, size, PROVENANCE_MAGIC);
    if (run.empty()) return {"", ""};
    const std::streamoff before = size - TRAILER_TAIL - static_cast<std::streamoff>(run.size());
    std::string snapshot = read_trailer(in, before, SNAPSHOT_MAGIC);
    return {std::move(run), std::move(snapshot)};
}

uint64_t trailers_size(const std::string & run, const std::string & snapshot) {
    const auto size = [](const std::string & text) {
        return text.empty() ? 0 : text.size() + static_cast<uint64_t>(TRAILER_TAIL);
    };
    return size(run) + size(snapshot);
}

/**
 * @brief Restart header: magic, version, real size, cell count, variable
 *        count, step, time, then (version 2) each variable name as a uint32
 *        length and its characters, then (version 3) the attribute count as a
 *        uint64 and each attribute's name, likewise, and double value, then
 *        (version 4) the face count as a uint64 and the values per face as a
 *        uint32, then (version 5) the codec as a uint32 and the cells per
 *        chunk as a uint64. The values follow, one block of n_cells per
 *        variable, then the face keys in increasing order and the faces'
 *        values. In version 5, the blocks are compressed in chunks of
 *        chunk_cells cells, each byte-shuffled and deflated, and the header is
 *        followed by the file offset of every chunk (variable by variable) and
 *        of the faces. Version 6 always has the codec and the cells per chunk
 *        (both 0 when uncompressed), then the array count as a uint64 and
 *        each array's name, its length as a uint64 and its doubles. Files are
 *        written with the lowest version that holds their contents, which
 *        older builds read.
 */
std::vector<char> restart_header(uint64_t n_cells, uint64_t step, double t, const std::vector<std::string> & names,
                                 const RestartAttributes & attributes, uint64_t n_faces, uint64_t chunk_cells = 0,
                                 const RestartArrays & arrays = {}) {
    std::vector<char> header;
    auto put = [&](const void * p, size_t n) {
        header.insert(header.end(), static_cast<const char *>(p), static_cast<const char *>(p) + n);
    };
    const uint32_t real_size = sizeof(rtype);
    const uint64_t n_vars = names.size();
    // Every file ends with its snapshot block, which version 7 added; the header is that of version 6
    static_assert(file_format::RESTART.version == 7, "restart_header writes version 7");
    const uint32_t version = 7;
    put(RESTART_MAGIC, sizeof(RESTART_MAGIC));
    put(&version, sizeof(version));
    put(&real_size, sizeof(real_size));
    put(&n_cells, sizeof(n_cells));
    put(&n_vars, sizeof(n_vars));
    put(&step, sizeof(step));
    put(&t, sizeof(t));
    for (const auto & name : names) {
        const uint32_t length = static_cast<uint32_t>(name.size());
        put(&length, sizeof(length));
        put(name.data(), name.size());
    }
    const uint64_t n_attributes = attributes.size();
    put(&n_attributes, sizeof(n_attributes));
    for (const auto & [name, value] : attributes) {
        const uint32_t length = static_cast<uint32_t>(name.size());
        put(&length, sizeof(length));
        put(name.data(), name.size());
        put(&value, sizeof(value));
    }
    const uint32_t width = RestartFaces::WIDTH;
    put(&n_faces, sizeof(n_faces));
    put(&width, sizeof(width));
    const uint32_t codec = chunk_cells > 0 ? RESTART_CODEC_ZLIB : 0;
    put(&codec, sizeof(codec));
    put(&chunk_cells, sizeof(chunk_cells));
    const uint64_t n_arrays = arrays.size();
    put(&n_arrays, sizeof(n_arrays));
    for (const auto & [name, values] : arrays) {
        const uint32_t length = static_cast<uint32_t>(name.size());
        put(&length, sizeof(length));
        put(name.data(), name.size());
        const uint64_t n = values.size();
        put(&n, sizeof(n));
        put(values.data(), n * sizeof(double));
    }
    return header;
}

/** @brief The faces of every rank in key order: this rank's contiguous part, and where it starts. */
struct OrderedFaces {
    RestartFaces part;
    uint64_t first = 0, total = 0;
};

/** @brief Orders the faces of all ranks by key (collective if distributed). */
OrderedFaces order_faces(const RestartFaces & faces, uint64_t n_cells, bool distributed) {
    constexpr uint32_t W = RestartFaces::WIDTH;
    constexpr uint32_t RECORD = 1 + W;
    static_assert(sizeof(rtype) <= sizeof(uint64_t));
    // Per cell, each of its faces as its key and the bits of its values
    std::vector<uint32_t> order(faces.keys.size());
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return faces.keys[a] < faces.keys[b]; });
    std::vector<uint64_t> cells, offsets{0}, records;
    for (uint32_t i : order) {
        const uint64_t cell = faces.keys[i] / RESTART_FACES_PER_CELL;
        if (cells.empty() || cells.back() != cell) {
            cells.push_back(cell);
            offsets.push_back(offsets.back());
        }
        records.push_back(faces.keys[i]);
        for (uint32_t w = 0; w < W; w++) {
            uint64_t bits = 0;
            std::memcpy(&bits, &faces.values[size_t(i) * W + w], sizeof(rtype));
            records.push_back(bits);
        }
        offsets.back() += RECORD;
    }
    const GlobalOrder by_cell(cells, n_cells, distributed);
    const std::vector<uint64_t> block = by_cell.gather_csr(offsets, records).second;
    OrderedFaces out;
    const uint64_t n = block.size() / RECORD;
    out.part.keys.resize(n);
    out.part.values.resize(n * W);
    for (uint64_t k = 0; k < n; k++) {
        out.part.keys[k] = block[k * RECORD];
        for (uint32_t w = 0; w < W; w++) {
            std::memcpy(&out.part.values[k * W + w], &block[k * RECORD + 1 + w], sizeof(rtype));
        }
    }
    const std::vector<uint64_t> counts =
        distributed ? comm::allgatherv(std::vector<uint64_t>{n}) : std::vector<uint64_t>{n};
    out.first = std::accumulate(counts.begin(), counts.begin() + (distributed ? comm::rank() : 0), uint64_t(0));
    out.total = std::accumulate(counts.begin(), counts.end(), uint64_t(0));
    return out;
}

/**
 * @brief The compressed chunks of the cells [first, first + n) of a restart
 *        file, first a multiple of chunk_cells: chunk c of variable v is
 *        data[v * n_chunks + c].
 */
struct RestartChunks {
    uint64_t n_chunks = 0;
    std::vector<std::vector<char>> data;

    RestartChunks(const std::vector<std::vector<rtype>> & values, uint64_t n, uint64_t chunk_cells, unsigned n_threads)
        : n_chunks((n + chunk_cells - 1) / chunk_cells), data(values.size() * n_chunks) {
        compression::parallel_for(data.size(), n_threads, [&](size_t k) {
            const uint64_t c = k % n_chunks, first = c * chunk_cells;
            const uint64_t n_cells = std::min(chunk_cells, n - first);
            data[k] = compression::deflate(values[k / n_chunks].data() + first, n_cells * sizeof(rtype), sizeof(rtype));
        });
    }

    /** @brief The chunk count, then each chunk's size, for chunk_offsets. */
    std::vector<uint64_t> sizes() const {
        std::vector<uint64_t> out{n_chunks};
        for (const auto & chunk : data) out.push_back(chunk.size());
        return out;
    }
};

/**
 * @brief File offsets of every chunk of a restart file (variable by variable)
 *        and of its faces, from each rank's RestartChunks::sizes in rank order.
 */
std::vector<uint64_t> chunk_offsets(const std::vector<uint64_t> & all_sizes, uint64_t n_vars, uint64_t n_chunks,
                                    uint64_t data_start) {
    std::vector<uint64_t> size(n_vars * n_chunks, 0);
    uint64_t c0 = 0;
    for (size_t at = 0; at < all_sizes.size();) {
        const uint64_t n = all_sizes[at++];
        for (uint64_t v = 0; v < n_vars; v++) {
            for (uint64_t c = 0; c < n; c++) size[v * n_chunks + c0 + c] = all_sizes[at++];
        }
        c0 += n;
    }
    if (c0 != n_chunks) throw std::logic_error("DataWriter: restart chunks do not cover the cells.");
    std::vector<uint64_t> offsets{data_start};
    for (uint64_t s : size) offsets.push_back(offsets.back() + s);
    return offsets;
}

#ifdef Mallard_HAS_MPI
void write_at(int fd, uint64_t offset, const void * data, size_t n, const std::string & filename) {
    const char * p = static_cast<const char *>(data);
    while (n > 0) {
        const ssize_t written = ::pwrite(fd, p, std::min<size_t>(n, size_t(1) << 30), static_cast<off_t>(offset));
        if (written < 0 && errno == EINTR) continue;
        if (written <= 0) throw cannot_write("the restart file", filename);
        p += written;
        n -= static_cast<size_t>(written);
        offset += static_cast<uint64_t>(written);
    }
}
#endif

} // namespace

const std::vector<rtype> * RestartData::find(const std::string & name) const {
    for (size_t v = 0; v < names.size(); v++) {
        if (names[v] == name) return &fields[v];
    }
    return nullptr;
}

const double * RestartData::attribute(const std::string & name) const {
    for (const auto & [key, value] : attributes) {
        if (key == name) return &value;
    }
    return nullptr;
}

const std::vector<double> * RestartData::array(const std::string & name) const {
    for (const auto & [key, values] : arrays) {
        if (key == name) return &values;
    }
    return nullptr;
}

const rtype * RestartData::face(uint64_t key) const {
    const auto it = std::lower_bound(faces.keys.begin(), faces.keys.end(), key);
    if (it == faces.keys.end() || *it != key) return nullptr;
    return &faces.values[size_t(it - faces.keys.begin()) * RestartFaces::WIDTH];
}

void DataWriter::write_restart(const std::string & filename, const Block & block,
                               const RestartAttributes & attributes, const RestartFaces & faces,
                               const RestartArrays & arrays) {
    if (mesh->n_global_cells > 0) {
        write_restart_distributed(filename, block, attributes, faces, arrays);
        return;
    }
    // Serial runs on several ranks (tests) hold the whole mesh on every rank
    if (!comm::is_root()) return;
    const uint64_t step = static_cast<uint64_t>(block.step);
    const double t = block.time;
    auto job = [this, filename, step, t, attributes, arrays, ordered = order_faces(faces, mesh->n_cells, false),
                values = capture(mesh->n_cells, false, true), trailer = restart_trailers(block.json())]() {
        std::ofstream out(filename, std::ios::binary);
        if (!out.good()) {
            throw cannot_write("the restart file", filename);
        }
        std::vector<std::string> names;
        for (const auto & field : fields) names.push_back(field.name);
        auto put = [&](const void * data, size_t n) { out.write(static_cast<const char *>(data), std::streamsize(n)); };
        const uint64_t n_cells = mesh->n_cells;
        if (compression == Compression::NONE) {
            const std::vector<char> header =
                restart_header(n_cells, step, double(t), names, attributes, ordered.total, 0, arrays);
            put(header.data(), header.size());
            for (const auto & var : values) put(var.data(), var.size() * sizeof(rtype));
        } else {
            const RestartChunks chunks(values, n_cells, chunk_cells, io_threads);
            const std::vector<char> header =
                restart_header(n_cells, step, double(t), names, attributes, ordered.total, chunk_cells, arrays);
            const std::vector<uint64_t> offsets = chunk_offsets(
                chunks.sizes(), names.size(), chunks.n_chunks,
                header.size() + (names.size() * chunks.n_chunks + 1) * sizeof(uint64_t));
            put(header.data(), header.size());
            put(offsets.data(), offsets.size() * sizeof(uint64_t));
            for (const auto & chunk : chunks.data) put(chunk.data(), chunk.size());
        }
        put(ordered.part.keys.data(), ordered.part.keys.size() * sizeof(uint64_t));
        put(ordered.part.values.data(), ordered.part.values.size() * sizeof(rtype));
        put(trailer.data(), trailer.size());
        out.close();
        if (!out) throw cannot_write("the restart file", filename);
        sync_file(filename);
        n_bytes += file_bytes(filename);
    };
    run(std::move(job));
}

void DataWriter::write_restart_distributed(const std::string & filename, const Block & snapshot,
                                           const RestartAttributes & attributes, const RestartFaces & faces,
                                           const RestartArrays & arrays) {
#ifdef Mallard_HAS_MPI
    const uint64_t step = static_cast<uint64_t>(snapshot.step);
    const double t = snapshot.time;
    const OrderedFaces ordered = order_faces(faces, mesh->n_global_cells, true);
    const uint64_t n_global = mesh->n_global_cells;
    std::vector<std::string> names;
    for (const auto & field : fields) names.push_back(field.name);
    const uint32_t n_owned = mesh->n_owned();
    constexpr uint32_t W = RestartFaces::WIDTH;
    if (async || compression != Compression::NONE) {
        // Each rank gathers a run of whole chunks of cells in global order, and
        // writes it (and its faces) at offsets that all ranks agree on here,
        // so that writing needs no MPI
        if (!restart_order_built) {
            const std::vector<uint64_t> ids(mesh->h_global_cell_id.begin(), mesh->h_global_cell_id.begin() + n_owned);
            restart_order = GlobalOrder(ids, n_global, true, chunk_cells);
            restart_order_built = true;
        }
        std::vector<std::vector<rtype>> block(fields.size());
        std::vector<rtype> owned(n_owned);
        for (size_t v = 0; v < fields.size(); v++) {
            for (uint32_t i = 0; i < n_owned; i++) owned[i] = fields[v].value(i, 0);
            block[v] = restart_order.gather<rtype>(owned, 1);
        }
        const uint64_t first = restart_order.first(), n = restart_order.size();
        const uint64_t n_vars = fields.size();
        std::shared_ptr<RestartChunks> chunks;
        std::vector<char> header;
        std::vector<uint64_t> offsets;  // file offset of each variable's block of this rank, then of the faces
        std::vector<uint64_t> table;
        if (compression == Compression::NONE) {
            header = restart_header(n_global, step, double(t), names, attributes, ordered.total, 0, arrays);
            for (uint64_t v = 0; v < n_vars; v++) offsets.push_back(header.size() + (v * n_global + first) * sizeof(rtype));
            offsets.push_back(header.size() + n_vars * n_global * sizeof(rtype));
        } else {
            chunks = std::make_shared<RestartChunks>(block, n, chunk_cells, io_threads);
            const uint64_t n_chunks = (n_global + chunk_cells - 1) / chunk_cells;
            header = restart_header(n_global, step, double(t), names, attributes, ordered.total, chunk_cells, arrays);
            table = chunk_offsets(comm::allgatherv(chunks->sizes()), n_vars, n_chunks,
                                  header.size() + (n_vars * n_chunks + 1) * sizeof(uint64_t));
            for (uint64_t v = 0; v < n_vars; v++) offsets.push_back(table[v * n_chunks + first / chunk_cells]);
            offsets.push_back(table.back());
            block.clear();
        }
        const bool root = comm::is_root();
        std::vector<char> trailer = root ? restart_trailers(snapshot.json()) : std::vector<char>();
        if (root) {
            const int fd = ::open(filename.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0644);
            if (fd < 0) throw cannot_write("the restart file", filename);
            const uint64_t size = offsets.back() + ordered.total * (sizeof(uint64_t) + W * sizeof(rtype)) + trailer.size();
            const bool sized = ::ftruncate(fd, static_cast<off_t>(size)) == 0;
            if (::close(fd) != 0 || !sized) throw cannot_write("the restart file", filename);
        }
        comm::barrier();
        auto job = [this, filename, root, header = std::move(header), table = std::move(table),
                    offsets = std::move(offsets), block = std::move(block), chunks, ordered,
                    trailer = std::move(trailer)]() {
            const int fd = ::open(filename.c_str(), O_WRONLY);
            if (fd < 0) throw cannot_write("the restart file", filename);
            uint64_t written = 0;
            auto put = [&](uint64_t at, const void * data, size_t size) {
                write_at(fd, at, data, size, filename);
                written += size;
            };
            try {
                if (root) {
                    put(0, header.data(), header.size());
                    put(header.size(), table.data(), table.size() * sizeof(uint64_t));
                }
                for (size_t v = 0; v + 1 < offsets.size(); v++) {
                    if (!chunks) {
                        put(offsets[v], block[v].data(), block[v].size() * sizeof(rtype));
                        continue;
                    }
                    uint64_t at = offsets[v];
                    for (uint64_t c = 0; c < chunks->n_chunks; c++) {
                        const auto & chunk = chunks->data[v * chunks->n_chunks + c];
                        put(at, chunk.data(), chunk.size());
                        at += chunk.size();
                    }
                }
                const uint64_t faces_at = offsets.back();
                put(faces_at + ordered.first * sizeof(uint64_t), ordered.part.keys.data(),
                    ordered.part.keys.size() * sizeof(uint64_t));
                put(faces_at + ordered.total * sizeof(uint64_t) + ordered.first * W * sizeof(rtype),
                    ordered.part.values.data(), ordered.part.values.size() * sizeof(rtype));
                if (root) put(faces_at + ordered.total * (sizeof(uint64_t) + W * sizeof(rtype)), trailer.data(), trailer.size());
            } catch (...) {
                ::close(fd);
                throw;
            }
            const bool synced = ::fsync(fd) == 0;
            if (::close(fd) != 0 || !synced) throw cannot_write("the restart file", filename);
            n_bytes += written;
        };
        run(std::move(job));
        return;
    }
    // Same layout as a serial restart, cells in global order: each rank writes
    // its owned cells at their global offsets, so any rank count can read it
    const auto start = std::chrono::steady_clock::now();
    MPI_File fh;
    if (MPI_File_open(comm::communicator(), filename.c_str(), MPI_MODE_CREATE | MPI_MODE_WRONLY, MPI_INFO_NULL, &fh) !=
        MPI_SUCCESS) {
        throw cannot_write("the restart file", filename);
    }
    int32_t failed = 0;
    const auto check = [&failed](bool ok) { failed = failed || !ok; };
    check(MPI_File_set_size(fh, 0) == MPI_SUCCESS);
    const std::vector<char> header =
        restart_header(n_global, step, double(t), names, attributes, ordered.total, 0, arrays);
    if (comm::is_root()) {
        check(comm::write_at(fh, 0, header.data(), header.size(), MPI_BYTE));
    }
    const MPI_Offset header_size = static_cast<MPI_Offset>(header.size());
    const MPI_Datatype real_type = sizeof(rtype) == sizeof(double) ? MPI_DOUBLE : MPI_FLOAT;
    // File views need increasing displacements
    std::vector<MPI_Aint> displacements(n_owned);
    for (uint32_t i = 0; i < n_owned; i++) {
        displacements[i] = static_cast<MPI_Aint>(mesh->h_global_cell_id[owned_by_id[i]] * sizeof(rtype));
    }
    std::vector<rtype> values(n_owned);
    for (size_t v = 0; v < fields.size(); v++) {
        for (uint32_t i = 0; i < n_owned; i++) values[i] = fields[v].value(owned_by_id[i], 0);
        check(comm::write_all_hindexed(fh, header_size + MPI_Offset(v * n_global * sizeof(rtype)), values.data(),
                                       displacements.data(), n_owned, real_type));
    }
    // Each rank's faces are a contiguous run of the keys and of the values
    const MPI_Offset faces_at = header_size + MPI_Offset(fields.size() * n_global * sizeof(rtype));
    MPI_File_set_view(fh, 0, MPI_BYTE, MPI_BYTE, "native", MPI_INFO_NULL);
    check(comm::write_at_all(fh, faces_at + MPI_Offset(ordered.first * sizeof(uint64_t)), ordered.part.keys.data(),
                             ordered.part.keys.size(), MPI_UINT64_T));
    check(comm::write_at_all(fh,
                             faces_at + MPI_Offset(ordered.total * sizeof(uint64_t) + ordered.first * W * sizeof(rtype)),
                             ordered.part.values.data(), ordered.part.values.size(), real_type));
    if (comm::is_root()) {
        const std::vector<char> trailer = restart_trailers(snapshot.json());
        check(comm::write_at(fh, faces_at + MPI_Offset(ordered.total * (sizeof(uint64_t) + W * sizeof(rtype))),
                             trailer.data(), trailer.size(), MPI_BYTE));
    }
    check(MPI_File_sync(fh) == MPI_SUCCESS);
    check(MPI_File_close(&fh) == MPI_SUCCESS);
    if (comm::allreduce(failed, comm::Op::MAX)) throw cannot_write("the restart file", filename);
    if (comm::is_root()) n_bytes += file_bytes(filename);
    t_writing += seconds_since(start);
#else
    (void)filename;
    (void)snapshot;
    (void)attributes;
    (void)faces;
    (void)arrays;
    throw std::logic_error("DataWriter: distributed restart without MPI");
#endif
}

uint32_t read_restart_version(std::ifstream & in, const std::string & filename) {
    char magic[16];
    uint32_t version = 0;
    in.read(magic, sizeof(magic));
    in.read(reinterpret_cast<char *>(&version), sizeof(version));
    magic[sizeof(magic) - 1] = '\0';
    if (!in.good() || std::string(magic) != RESTART_MAGIC) {
        throw std::runtime_error("Not a Mallard restart file: " + filename + ".");
    }
    return version;
}

RestartHeader read_restart_header(std::ifstream & in, const std::string & filename) {
    uint64_t n_vars = 0;
    RestartHeader h;
    h.version = read_restart_version(in, filename);
    file_format::check_version(file_format::RESTART, filename, h.version);
    in.read(reinterpret_cast<char *>(&h.real_size), sizeof(h.real_size));
    in.read(reinterpret_cast<char *>(&h.n_cells), sizeof(h.n_cells));
    in.read(reinterpret_cast<char *>(&n_vars), sizeof(n_vars));
    in.read(reinterpret_cast<char *>(&h.step), sizeof(h.step));
    in.read(reinterpret_cast<char *>(&h.t), sizeof(h.t));
    if (!in.good()) throw std::runtime_error("Not a Mallard restart file: " + filename + ".");
    if (h.real_size != 4 && h.real_size != 8) {
        throw std::runtime_error("Restart file " + filename + " has a corrupt header.");
    }
    if (h.version == 1) {
        // Version 1 holds the flow block only, of the run's dimension
        if (n_vars != 4 && n_vars != 5) {
            throw std::runtime_error("Restart file " + filename + " has " + std::to_string(n_vars) +
                                     " variables per cell; version 1 files hold 4 (2D) or 5 (3D).");
        }
        h.names = {"RHO", "RHOU_X", "RHOU_Y"};
        if (n_vars == 5) h.names.push_back("RHOU_Z");
        h.names.push_back("RHOE");
    } else {
        constexpr uint32_t MAX_NAME = 256;
        auto read_name = [&]() {
            uint32_t length = 0;
            in.read(reinterpret_cast<char *>(&length), sizeof(length));
            if (!in.good() || length > MAX_NAME) {
                throw std::runtime_error("Restart file " + filename + " has a corrupt variable list.");
            }
            std::string name(length, '\0');
            in.read(name.data(), length);
            return name;
        };
        for (uint64_t v = 0; v < n_vars && in.good(); v++) h.names.push_back(read_name());
        if (h.version >= 3) {
            uint64_t n_attributes = 0;
            in.read(reinterpret_cast<char *>(&n_attributes), sizeof(n_attributes));
            for (uint64_t a = 0; a < n_attributes && in.good(); a++) {
                std::string name = read_name();
                double value = 0.0;
                in.read(reinterpret_cast<char *>(&value), sizeof(value));
                h.attributes.emplace_back(std::move(name), value);
            }
        }
        if (h.version >= 4) {
            uint32_t width = 0;
            in.read(reinterpret_cast<char *>(&h.n_faces), sizeof(h.n_faces));
            in.read(reinterpret_cast<char *>(&width), sizeof(width));
            if (in.good() && width != RestartFaces::WIDTH) {
                throw std::runtime_error("Restart file " + filename + " has " + std::to_string(width) +
                                         " values per face, not " + std::to_string(RestartFaces::WIDTH) + ".");
            }
        }
        if (h.version >= 5) {
            uint32_t codec = 0;
            in.read(reinterpret_cast<char *>(&codec), sizeof(codec));
            in.read(reinterpret_cast<char *>(&h.chunk_cells), sizeof(h.chunk_cells));
            const bool uncompressed = h.version >= 6 && codec == 0 && h.chunk_cells == 0;
            if (in.good() && !uncompressed && (codec != RESTART_CODEC_ZLIB || h.chunk_cells == 0)) {
                throw std::runtime_error("Restart file " + filename + " has an unknown compression.");
            }
        }
        if (h.version >= 6) {
            uint64_t n_arrays = 0;
            in.read(reinterpret_cast<char *>(&n_arrays), sizeof(n_arrays));
            for (uint64_t a = 0; a < n_arrays && in.good(); a++) {
                std::string name = read_name();
                uint64_t n = 0;
                in.read(reinterpret_cast<char *>(&n), sizeof(n));
                if (!in.good() || n > (uint64_t(1) << 32)) {
                    throw std::runtime_error("Restart file " + filename + " has a corrupt array.");
                }
                std::vector<double> values(n);
                in.read(reinterpret_cast<char *>(values.data()), static_cast<std::streamsize>(n * sizeof(double)));
                h.arrays.emplace_back(std::move(name), std::move(values));
            }
        }
    }
    if (!in.good()) {
        throw std::runtime_error("Restart file " + filename + " is truncated.");
    }
    h.data_offset = static_cast<uint64_t>(in.tellg());
    if (h.chunk_cells > 0) {
        const uint64_t n_chunks = (h.n_cells + h.chunk_cells - 1) / h.chunk_cells;
        h.chunk_at.resize(h.names.size() * n_chunks + 1);
        in.read(reinterpret_cast<char *>(h.chunk_at.data()),
                static_cast<std::streamsize>(h.chunk_at.size() * sizeof(uint64_t)));
        if (!in.good() || !std::is_sorted(h.chunk_at.begin(), h.chunk_at.end())) {
            throw std::runtime_error("Restart file " + filename + " has a corrupt chunk table.");
        }
    }
    h.faces_offset = h.chunk_cells > 0 ? h.chunk_at.back() : h.data_offset + h.names.size() * h.n_cells * h.real_size;
    std::tie(h.provenance, h.snapshot) = read_trailers(in);
    if (h.version >= 7 && h.snapshot.empty()) throw std::runtime_error("Restart file " + filename + " is truncated.");
    in.clear();
    in.seekg(static_cast<std::streamoff>(h.data_offset));
    return h;
}

std::vector<std::string> restart_incompatibilities(const RestartHeader & h, const std::string & filename) {
    if (std::string newer = file_format::version_problem(file_format::RESTART, filename, h.version); !newer.empty()) {
        return {newer};
    }
    std::vector<std::string> why;
    if (h.real_size != sizeof(rtype)) {
        why.push_back("Restart file " + filename + " was written with a different floating-point precision.");
    }
    const uint64_t n_vars = h.names.size();
    if (h.version == 1 && n_vars != N_CONSERVATIVE) {
        why.push_back("Restart file " + filename + " has " + std::to_string(n_vars) + " variables per cell (a " +
                      std::to_string(n_vars - 2) + "D run), but Mallard was built with Mallard_DIM = " +
                      std::to_string(N_DIM) + " (" + std::to_string(N_CONSERVATIVE) + " variables).");
    }
    if (h.chunk_cells > 0 && !compression::have_zlib()) {
        why.push_back("Restart file " + filename +
                      " is compressed, which needs a build with zlib (Mallard_ENABLE_ZLIB=ON).");
    }
    if (h.version > 1) {
        const bool has_z = std::find(h.names.begin(), h.names.end(), "RHOU_Z") != h.names.end();
        if (has_z != (N_DIM == 3)) {
            why.push_back("Restart file " + filename + " holds a " + std::string(has_z ? "3" : "2") +
                          "D run, but Mallard was built with Mallard_DIM = " + std::to_string(N_DIM) + ".");
            return why;
        }
        for (const auto & name : CONSERVATIVE_NAMES) {
            if (std::find(h.names.begin(), h.names.end(), name) == h.names.end()) {
                why.push_back("Restart file " + filename + " has no variable " + name + ".");
            }
        }
    }
    return why;
}

RestartData read_restart(const std::string & filename, const std::vector<uint64_t> * cells) {
    std::ifstream in(filename, std::ios::binary);
    if (!in.good()) {
        throw cannot_read("the restart file", filename);
    }
    const RestartHeader h = read_restart_header(in, filename);
    if (const std::vector<std::string> why = restart_incompatibilities(h, filename); !why.empty()) {
        throw std::runtime_error(why.front());
    }
    const uint64_t n_vars = h.names.size(), n_faces = h.n_faces, chunk_cells = h.chunk_cells;
    RestartData data;
    data.step = h.step;
    data.t = h.t;
    data.n_cells = h.n_cells;
    data.names = h.names;
    data.attributes = h.attributes;
    data.arrays = h.arrays;
    data.provenance = h.provenance;
    data.snapshot = h.snapshot;
    const std::streamoff header = static_cast<std::streamoff>(h.data_offset);
    const std::vector<uint64_t> & chunk_at = h.chunk_at;
    // Chunk c of variable v of a version 5 file, decompressed
    std::vector<char> compressed;
    auto read_chunk = [&](uint64_t v, uint64_t c, std::vector<rtype> & out) {
        const uint64_t n_chunks = (chunk_at.size() - 1) / n_vars;
        const uint64_t k = v * n_chunks + c;
        out.resize(std::min(chunk_cells, data.n_cells - c * chunk_cells));
        compressed.resize(chunk_at[k + 1] - chunk_at[k]);
        in.seekg(static_cast<std::streamoff>(chunk_at[k]));
        in.read(compressed.data(), static_cast<std::streamsize>(compressed.size()));
        if (!in.good()) throw std::runtime_error("Restart file " + filename + " is truncated.");
        compression::inflate(compressed.data(), compressed.size(), out.data(), out.size() * sizeof(rtype),
                             sizeof(rtype));
    };
    if (!cells) {
        data.fields.assign(n_vars, std::vector<rtype>(data.n_cells));
        if (chunk_cells > 0) {
            std::vector<rtype> chunk;
            for (uint64_t v = 0; v < n_vars; v++) {
                for (uint64_t c = 0; c * chunk_cells < data.n_cells; c++) {
                    read_chunk(v, c, chunk);
                    std::copy(chunk.begin(), chunk.end(), data.fields[v].begin() + std::ptrdiff_t(c * chunk_cells));
                }
            }
        } else {
            for (auto & var : data.fields) {
                in.read(reinterpret_cast<char *>(var.data()), static_cast<std::streamsize>(data.n_cells * sizeof(rtype)));
            }
        }
    } else {
        // Runs of consecutive global ids, read with one seek each (or one chunk each)
        std::vector<uint32_t> order(cells->size());
        std::iota(order.begin(), order.end(), 0u);
        std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return (*cells)[a] < (*cells)[b]; });
        if (!order.empty() && (*cells)[order.back()] >= data.n_cells) {
            throw std::runtime_error("Restart file " + filename + " does not match the mesh.");
        }
        data.fields.assign(n_vars, std::vector<rtype>(cells->size()));
        std::vector<rtype> run;
        for (uint64_t v = 0; v < n_vars; v++) {
            for (size_t a = 0; a < order.size();) {
                size_t b = a + 1;
                if (chunk_cells > 0) {
                    const uint64_t c = (*cells)[order[a]] / chunk_cells;
                    while (b < order.size() && (*cells)[order[b]] / chunk_cells == c) b++;
                    read_chunk(v, c, run);
                    for (size_t k = a; k < b; k++) data.fields[v][order[k]] = run[(*cells)[order[k]] - c * chunk_cells];
                    a = b;
                    continue;
                }
                while (b < order.size() && (*cells)[order[b]] == (*cells)[order[b - 1]] + 1) b++;
                run.resize(b - a);
                in.seekg(header + static_cast<std::streamoff>((v * data.n_cells + (*cells)[order[a]]) * sizeof(rtype)));
                in.read(reinterpret_cast<char *>(run.data()), static_cast<std::streamsize>(run.size() * sizeof(rtype)));
                for (size_t k = a; k < b; k++) data.fields[v][order[k]] = run[k - a];
                a = b;
            }
        }
    }
    // Every rank reads all faces: they are few, and any cell may have one
    in.seekg(static_cast<std::streamoff>(h.faces_offset));
    data.faces.keys.resize(n_faces);
    data.faces.values.resize(n_faces * RestartFaces::WIDTH);
    in.read(reinterpret_cast<char *>(data.faces.keys.data()), static_cast<std::streamsize>(n_faces * sizeof(uint64_t)));
    in.read(reinterpret_cast<char *>(data.faces.values.data()),
            static_cast<std::streamsize>(data.faces.values.size() * sizeof(rtype)));
    if (!std::is_sorted(data.faces.keys.begin(), data.faces.keys.end())) {
        throw std::runtime_error("Restart file " + filename + " has unordered faces.");
    }
    if (!in.good()) {
        throw std::runtime_error("Restart file " + filename + " is truncated.");
    }
    const std::streamoff end = in.tellg();
    in.seekg(0, std::ios::end);
    const uint64_t trailer = trailers_size(data.provenance, data.snapshot);
    data.complete = in.tellg() == end + static_cast<std::streamoff>(trailer);
    return data;
}

namespace {

/**
 * @brief The restart files of the output index of a run log, per prefix (in
 *        the order they were written), or nullopt if the log has no index.
 */
std::optional<std::vector<std::vector<std::string>>> indexed_restarts(const std::string & run_log,
                                                                      const std::vector<std::string> & prefixes) {
    std::ifstream in(run_log);
    if (run_log.empty() || !in.good()) return std::nullopt;
    bool indexed = false;
    std::vector<std::vector<std::string>> files(prefixes.size());
    std::string line;
    while (std::getline(in, line)) {
        if (line.find("\"type\":\"output\"") == std::string::npos) continue;
        try {
            const json::Value record = json::parse(line);
            indexed = true;
            const json::Value * kind = record.find("kind");
            const json::Value * writer = record.find("writer");
            const json::Value * path = record.find("path");
            if (!kind || kind->string != "restart" || !writer || !path) continue;
            for (size_t i = 0; i < prefixes.size(); i++) {
                auto & list = files[i];
                if (writer->string == prefixes[i] && std::find(list.begin(), list.end(), path->string) == list.end()) {
                    list.push_back(path->string);
                }
            }
        } catch (const std::exception &) {
            // A line cut short by a killed run
        }
    }
    if (!indexed) return std::nullopt;
    return files;
}

} // namespace

FoundRestart newest_restart(const std::vector<std::string> & prefixes, std::vector<std::string> & skipped,
                            const std::string & run_log) {
    namespace fs = std::filesystem;
    constexpr std::string_view EXTENSION = ".restart";
    FoundRestart best;
    std::string best_started;
    const std::vector<uint64_t> no_cells;
    const auto indexed = indexed_restarts(run_log, prefixes);
    const std::string listed = "the output index of " + run_log;
    const std::string enumerated =
        "the files <prefix>_*.restart (" +
        (run_log.empty() ? std::string("no run log")
         : indexed       ? run_log + " lists none of this writer's"
                         : run_log + " has no output index: written before Mallard 0.10, or none") +
        "), ordered by what they record";
    std::string source = indexed ? listed : enumerated;
    for (size_t i = 0; i < prefixes.size(); i++) {
        std::vector<std::string> files;
        const bool from_index = indexed && !(*indexed)[i].empty();
        if (from_index) {
            for (const std::string & file : (*indexed)[i]) {
                if (fs::exists(file)) files.push_back(file);
            }
        } else {
            const fs::path path(prefixes[i]);
            const std::string stem = path.filename().string() + "_";
            std::error_code error;
            for (fs::directory_iterator it(path.has_parent_path() ? path.parent_path() : fs::path("."), error), end;
                 !error && it != end; it.increment(error)) {
                const std::string name = it->path().filename().string();
                if (name.starts_with(stem) && name.ends_with(EXTENSION)) files.push_back(prefixes[i] + name.substr(stem.size() - 1));
            }
            std::sort(files.begin(), files.end());
        }
        for (const std::string & file : files) {
            try {
                const RestartData data = read_restart(file, &no_cells);
                if (!data.complete) throw std::runtime_error("Restart file " + file + " is truncated.");
                const std::string started = provenance::find_string(data.provenance, "run", "start_time");
                if (best.file.empty() || started > best_started || (started == best_started && data.step > best.step)) {
                    source = from_index ? listed : enumerated;
                    best = {file, data.step, data.t, provenance::find_string(data.provenance, "run", "run_id"), source};
                    best_started = started;
                }
            } catch (const std::exception & e) {
                skipped.emplace_back(e.what());
            }
        }
    }
    best.source = source;
    return best;
}

void DataWriter::write_pvtu(const std::string & filename, const std::string & stem, int n_ranks,
                            const Block & block) const {
    std::ofstream out(filename);
    out << "<?xml version=\"1.0\"?>\n" << provenance::xml_comment() << "\n";
    if (snapshot_blocks) out << provenance::xml_comment(snapshot_block::NAME, block.json()) << "\n";
    out << "<VTKFile type=\"PUnstructuredGrid\" version=\"1.0\" byte_order=\"" << endianness()
        << "\" header_type=\"UInt64\">\n";
    out << "  <PUnstructuredGrid GhostLevel=\"0\">\n";
    if (!node_fields.empty()) {
        out << "    <PPointData>\n";
        for (const auto & field : node_fields) {
            out << "      <PDataArray type=\"" << vtk_float_type() << "\" Name=\"" << field.name << "\"";
            if (node_components(field) > 1) out << " NumberOfComponents=\"3\"";
            out << "/>\n";
        }
        out << "    </PPointData>\n";
    }
    out << "    <PCellData>\n";
    for (const auto & field : fields) {
        out << "      <PDataArray type=\"" << vtk_float_type() << "\" Name=\"" << field.name << "\"";
        if (field.n_vtk_components() > 1) out << " NumberOfComponents=\"" << field.n_vtk_components() << "\"";
        out << "/>\n";
    }
    out << "    </PCellData>\n";
    out << "    <PPoints>\n      <PDataArray type=\"" << vtk_float_type() << "\" NumberOfComponents=\"3\"/>\n    </PPoints>\n";
    for (int r = 0; r < n_ranks; r++) {
        out << "    <Piece Source=\"" << stem << "_p" << std::setw(4) << std::setfill('0') << r << ".vtu\"/>\n";
    }
    out << "  </PUnstructuredGrid>\n";
    out << "</VTKFile>\n";
}

std::string DataWriter::vtu_field_data(const Block & block) const {
    std::vector<std::string> names;
    std::vector<FieldDescription> descriptions;
    for (const auto & list : {&fields, &node_fields}) {
        for (const auto & field : *list) {
            names.push_back(field.name);
            descriptions.push_back(field.description);
        }
    }
    std::ostringstream out;
    out << std::setprecision(17);
    out << "    <FieldData>\n";
    out << "      <DataArray type=\"Float64\" Name=\"TIME\" NumberOfTuples=\"1\" format=\"ascii\">" << block.time
        << "</DataArray>\n";
    if (snapshot_blocks) {
        out << "      <DataArray type=\"Int64\" Name=\"STEP\" NumberOfTuples=\"1\" format=\"ascii\">" << block.step
            << "</DataArray>\n";
    }
    out << "      <DataArray type=\"Int32\" Name=\"MALLARD_FORMAT_VERSION\" NumberOfTuples=\"1\" format=\"ascii\">"
        << file_format::VTU_OUTPUT.version << "</DataArray>\n";
    out << field_units::vtk_field_data(names, descriptions, "      ");
    if (!block.continuity.empty()) {
        out << "      <Array type=\"String\" Name=\"CONTINUITY\" NumberOfTuples=\"1\" format=\"ascii\">";
        for (const char c : block.continuity) out << int(c) << " ";
        out << "0</Array>\n";
    }
    out << "    </FieldData>\n";
    return out.str();
}

void DataWriter::write_pvd(const Index & series) const {
    std::ofstream out(partial_name(prefix + ".pvd"));
    out << "<?xml version=\"1.0\"?>\n" << provenance::xml_comment() << "\n";
    out << "<VTKFile type=\"Collection\" version=\"0.1\" byte_order=\"" << endianness() << "\">\n";
    out << "  <Collection>\n";
    for (const auto & e : series) {
        out << "    <DataSet timestep=\"" << std::setprecision(std::numeric_limits<double>::max_digits10) << e.t << "\"";
        if (e.step >= 0) out << " step=\"" << e.step << "\"";
        out << " file=\"" << std::filesystem::path(e.file).filename().string() << "\"/>\n";
    }
    out << "  </Collection>\n";
    out << "</VTKFile>\n";
    out.close();
    if (!out) throw cannot_write("the PVD index", prefix + ".pvd");
    publish_file("the PVD index", prefix + ".pvd");
}

namespace {

/** @brief Bytes of a vector. */
template <typename T>
std::vector<char> as_bytes(const std::vector<T> & values) {
    std::vector<char> bytes(values.size() * sizeof(T));
    std::memcpy(bytes.data(), values.data(), bytes.size());
    return bytes;
}

/**
 * @brief An appended VTU array compressed as vtkZLibDataCompressor reads it:
 *        the UInt64 block count, block size and size of the last, partial
 *        block (0: full), each block's compressed size, then the blocks.
 */
std::vector<char> vtu_zlib_array(const void * data, size_t n_bytes, unsigned n_threads) {
    constexpr size_t BLOCK = size_t(1) << 20;
    const size_t n_blocks = (n_bytes + BLOCK - 1) / BLOCK;
    std::vector<std::vector<char>> blocks(n_blocks);
    compression::parallel_for(n_blocks, n_threads, [&](size_t b) {
        blocks[b] = compression::deflate(static_cast<const char *>(data) + b * BLOCK, std::min(BLOCK, n_bytes - b * BLOCK));
    });
    std::vector<uint64_t> header{n_blocks, BLOCK, n_bytes % BLOCK};
    for (const auto & block : blocks) header.push_back(block.size());
    std::vector<char> out = as_bytes(header);
    for (const auto & block : blocks) out.insert(out.end(), block.begin(), block.end());
    return out;
}

} // namespace

void DataWriter::write_vtu(const std::string & filename, const Block & block, Values & values) {
    std::ofstream out(filename, std::ios::binary);
    if (!out.good()) {
        throw cannot_write("the snapshot", filename);
    }

    using header_t = uint64_t;
    // Distributed runs write their owned cells (of the subset); unused halo nodes are harmless
    const uint32_t n_out = view      ? static_cast<uint32_t>(view->n_entries())
                           : subset ? static_cast<uint32_t>(subset_cells.size())
                                    : mesh->n_owned();
    const bool zlib = compression == Compression::ZLIB;

    // The mesh's arrays (points, connectivity, offsets, types): the same in
    // every snapshot, so compressed ones are kept
    std::vector<std::vector<char>> mesh_arrays;
    std::vector<std::vector<char>> & arrays = zlib ? vtu_mesh : mesh_arrays;
    if (arrays.empty() && view) {
        // The high-order view: every cell's nodes its own, in the cells' order; welded, the points they share
        std::vector<int64_t> connectivity(view->n_nodes()), offsets(view->first_node.begin() + 1, view->first_node.end());
        std::iota(connectivity.begin(), connectivity.end(), int64_t(0));
        if (welded) std::ranges::copy(view->welded.point_of, connectivity.begin());
        vtu_points = view_points();
        arrays = {as_bytes(welded ? view->welded.points : view->points), as_bytes(connectivity), as_bytes(offsets),
                  as_bytes(view->types)};
        if (zlib) {
            for (auto & array : arrays) array = vtu_zlib_array(array.data(), array.size(), io_threads);
        }
    }
    if (arrays.empty()) {
        // A subset's points are the nodes of its cells
        std::vector<int64_t> point_of(mesh->n_nodes, subset ? -1 : 0);
        for (uint32_t i = 0; subset && i < n_out; i++) {
            for (uint32_t j = 0; j < mesh->h_n_nodes_of_cell(subset_cells[i]); j++) point_of[mesh->h_node_of_cell(subset_cells[i], j)] = 0;
        }
        std::vector<rtype> points;
        for (uint32_t i_node = 0; i_node < mesh->n_nodes; i_node++) {
            if (point_of[i_node] < 0) continue;
            point_of[i_node] = static_cast<int64_t>(points.size() / 3);
            FOR_I_DIM points.push_back(static_cast<rtype>(mesh->h_node_coords(i_node, i)));
            for (uint8_t i = N_DIM; i < 3; i++) points.push_back(static_cast<rtype>(0.0));
        }
        vtu_points = points.size() / 3;
        std::vector<int64_t> connectivity, offsets, faces, face_offsets;
        std::vector<uint8_t> types;
        int64_t cell_offset = 0;
        for (uint32_t k = 0; k < n_out; k++) {
            const uint32_t i = subset ? subset_cells[k] : owned_by_id[k];
            const uint32_t n_nodes = mesh->h_n_nodes_of_cell(i);
            const PolyhedronFaces polyhedron = mesh->h_polyhedron(i);
            for (uint32_t j = 0; j < n_nodes; j++) {
                const uint32_t local = polyhedron.empty() ? vtk_local_node(n_nodes, j) : j;
                connectivity.push_back(point_of[mesh->h_node_of_cell(i, local)]);
            }
            cell_offset += n_nodes;
            offsets.push_back(cell_offset);
            types.push_back(polyhedron.empty() ? vtk_cell_type(N_DIM, n_nodes) : VTK_POLYHEDRON);
            if (!mesh->has_polyhedra()) continue;
            // VTU polyhedra: each one's face count, then each face's size and points, ending at its face offset
            if (!polyhedron.empty()) {
                const auto list = polyhedron_face_list(polyhedron);
                faces.push_back(static_cast<int64_t>(list.size()));
                for (const auto & face : list) {
                    faces.push_back(static_cast<int64_t>(face.size()));
                    for (const uint32_t j : face) faces.push_back(point_of[mesh->h_node_of_cell(i, j)]);
                }
            }
            face_offsets.push_back(polyhedron.empty() ? -1 : static_cast<int64_t>(faces.size()));
        }
        arrays = {as_bytes(points), as_bytes(connectivity), as_bytes(offsets), as_bytes(types)};
        if (mesh->has_polyhedra()) {
            arrays.push_back(as_bytes(faces));
            arrays.push_back(as_bytes(face_offsets));
        }
        if (zlib) {
            for (auto & array : arrays) array = vtu_zlib_array(array.data(), array.size(), io_threads);
        }
    }
    if (nodes) {
        // The points' values: of every local node, or of those of the subset's cells, in order
        std::vector<bool> point(mesh->n_nodes, !subset);
        for (uint32_t i = 0; subset && i < n_out; i++) {
            for (uint32_t j = 0; j < mesh->h_n_nodes_of_cell(subset_cells[i]); j++) point[mesh->h_node_of_cell(subset_cells[i], j)] = true;
        }
        std::vector<uint32_t> at;
        for (uint32_t n = 0; n < mesh->n_nodes; n++) {
            if (point[n]) at.push_back(n);
        }
        for (size_t f = 0; f < node_fields.size(); f++) {
            values[fields.size() + f] = at_nodes(node_fields[f], values[fields.size() + f], at);
        }
    }
    if (relative_error > 0.0) {
        for (auto & field : values) compression::round_to_relative_error(field, relative_error);
    }
    std::vector<std::vector<char>> field_arrays;
    if (zlib) {
        for (const auto & field : values) {
            field_arrays.push_back(vtu_zlib_array(field.data(), field.size() * sizeof(rtype), io_threads));
        }
    }

    // Header with appended-data offsets
    uint64_t offset = 0;
    auto data_array = [&](const std::string & type, const std::string & name, uint32_t n_comp, uint64_t n_bytes_in) {
        out << "        <DataArray type=\"" << type << "\" ";
        if (!name.empty()) out << "Name=\"" << name << "\" ";
        if (n_comp > 1) out << "NumberOfComponents=\"" << n_comp << "\" ";
        out << "format=\"appended\" offset=\"" << offset << "\"/>\n";
        offset += n_bytes_in;
    };
    // An array's appended bytes: its size and its values, or its compressed blocks
    auto appended_size = [&](size_t i_field, const std::vector<char> * mesh_array) -> uint64_t {
        if (mesh_array) return zlib ? mesh_array->size() : sizeof(header_t) + mesh_array->size();
        return zlib ? field_arrays[i_field].size() : sizeof(header_t) + values[i_field].size() * sizeof(rtype);
    };

    out << "<?xml version=\"1.0\"?>\n" << provenance::xml_comment() << "\n";
    if (snapshot_blocks) out << provenance::xml_comment(snapshot_block::NAME, block.json()) << "\n";
    out << "<VTKFile type=\"UnstructuredGrid\" version=\"1.0\" byte_order=\"" << endianness()
        << "\" header_type=\"UInt64\"" << (zlib ? " compressor=\"vtkZLibDataCompressor\"" : "") << ">\n";
    out << "  <UnstructuredGrid>\n";
    out << vtu_field_data(block);
    out << "    <Piece NumberOfPoints=\"" << vtu_points << "\" NumberOfCells=\"" << n_out << "\">\n";
    if (!node_fields.empty()) {
        out << "      <PointData>\n";
        for (size_t f = 0; f < node_fields.size(); f++) {
            data_array(vtk_float_type(), node_fields[f].name, node_components(node_fields[f]),
                       appended_size(fields.size() + f, nullptr));
        }
        out << "      </PointData>\n";
    }
    out << "      <CellData>\n";
    for (size_t f = 0; f < fields.size(); f++) {
        data_array(vtk_float_type(), fields[f].name, fields[f].n_vtk_components(), appended_size(f, nullptr));
    }
    out << "      </CellData>\n";
    out << "      <Points>\n";
    data_array(vtk_float_type(), "", 3, appended_size(0, &arrays[0]));
    out << "      </Points>\n";
    out << "      <Cells>\n";
    data_array("Int64", "connectivity", 1, appended_size(0, &arrays[1]));
    data_array("Int64", "offsets", 1, appended_size(0, &arrays[2]));
    data_array("UInt8", "types", 1, appended_size(0, &arrays[3]));
    if (arrays.size() > 4) {
        data_array("Int64", "faces", 1, appended_size(0, &arrays[4]));
        data_array("Int64", "faceoffsets", 1, appended_size(0, &arrays[5]));
    }
    out << "      </Cells>\n";
    out << "    </Piece>\n";
    out << "  </UnstructuredGrid>\n";
    out << "  <AppendedData encoding=\"raw\">\n_";

    auto append = [&](const void * data, uint64_t n_bytes_in) {
        if (!zlib) out.write(reinterpret_cast<const char *>(&n_bytes_in), sizeof(header_t));
        out.write(static_cast<const char *>(data), static_cast<std::streamsize>(n_bytes_in));
    };
    const auto append_field = [&](size_t f) {
        if (zlib) {
            append(field_arrays[f].data(), field_arrays[f].size());
        } else {
            append(values[f].data(), values[f].size() * sizeof(rtype));
        }
    };
    for (size_t f = 0; f < node_fields.size(); f++) append_field(fields.size() + f);
    for (size_t f = 0; f < fields.size(); f++) append_field(f);
    for (const auto & array : arrays) append(array.data(), array.size());

    out << "\n  </AppendedData>\n";
    out << "</VTKFile>\n";
    out.close();
    if (!out) throw cannot_write("the snapshot", filename);
}
