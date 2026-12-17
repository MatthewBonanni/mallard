/**
 * @file data_writer.h
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Data writer class declaration.
 * @version 0.2
 * @date 2024-01-11
 *
 * @copyright Copyright (c) 2024 Matthew Bonanni
 *
 */

#ifndef DATA_WRITER_H
#define DATA_WRITER_H

#include <algorithm>
#include <deque>
#include <functional>
#include <future>
#include <iosfwd>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common_io.h"
#include "input.h"

#include "data.h"
#include "file_format.h"
#include "field_units.h"
#include "global_order.h"
#include "mesh.h"
#include "output_clock.h"
#include "particle_cloud.h"
#include "pinned_mirrors.h"
#include "snapshot_block.h"
#include "vtkhdf_series.h"

enum class DataFormat {
    VTU,
    RESTART,
    HDF5,
    VTKHDF,
};

static const std::unordered_map<std::string, DataFormat> FORMAT_TYPES = {
    {"vtu", DataFormat::VTU},
    {"restart", DataFormat::RESTART},
    {"xdmf", DataFormat::HDF5},
    {"vtkhdf", DataFormat::VTKHDF},
};

static const std::unordered_map<DataFormat, std::string> FORMAT_NAMES = {
    {DataFormat::VTU, "vtu"},
    {DataFormat::RESTART, "restart"},
    {DataFormat::HDF5, "xdmf"},
    {DataFormat::VTKHDF, "vtkhdf"},
};

/** @brief Named scalars of a restart file (version 3), e.g. the statistics' weight. */
using RestartAttributes = std::vector<std::pair<std::string, double>>;

/** @brief Named arrays of a restart file (version 6), e.g. the averaged spectra; written by rank 0. */
using RestartArrays = std::vector<std::pair<std::string, std::vector<double>>>;

/** @brief Upper bound on the faces of a cell, for the keys of RestartFaces. */
constexpr uint64_t RESTART_FACES_PER_CELL = 8;

/**
 * @brief Face records of a restart file (version 4): the [p, u_n] of the
 *        characteristic boundary faces (docs/design/nscbc.md). A face's key is
 *        RESTART_FACES_PER_CELL times the global id of its cell, plus its local
 *        face in that cell, so that it does not depend on the rank count.
 */
struct RestartFaces {
    static constexpr uint32_t WIDTH = 2;
    std::vector<uint64_t> keys;  // [face]
    std::vector<rtype> values;   // [face][WIDTH]
};

/**
 * @brief Contents of a restart file.
 */
struct RestartData {
    uint64_t step = 0;
    double t = 0.0;
    uint64_t n_cells = 0;                    // in the file
    std::vector<std::string> names;          // [variable]
    std::vector<std::vector<rtype>> fields;  // [variable][cell read]
    RestartAttributes attributes;
    RestartArrays arrays;
    RestartFaces faces;                      // every face of the file, in increasing key
    std::string provenance;                  // the writing run's run block, or empty
    std::string snapshot;                    // its snapshot block, or empty (written before Mallard 0.10)
    bool complete = true;                    // false if cut short in the provenance trailer

    /** @brief Values of the named variable, or nullptr if the file has none. */
    const std::vector<rtype> * find(const std::string & name) const;

    /** @brief Value of the named attribute, or nullptr if the file has none. */
    const double * attribute(const std::string & name) const;

    /** @brief Values of the named array, or nullptr if the file has none. */
    const std::vector<double> * array(const std::string & name) const;

    /** @brief The RestartFaces::WIDTH values of the face with this key, or nullptr if the file has none. */
    const rtype * face(uint64_t key) const;
};

/**
 * @brief The header of a restart file of any version, dimension and
 *        precision: what read_restart reads, and what mallard info reports.
 */
struct RestartHeader {
    uint32_t version = 0;
    uint32_t real_size = 0;          // bytes per value: 8 (double) or 4 (single)
    uint64_t n_cells = 0;
    uint64_t step = 0;
    double t = 0.0;
    std::vector<std::string> names;  // [variable]; version 1: the flow block of its dimension
    RestartAttributes attributes;
    RestartArrays arrays;
    uint64_t n_faces = 0;
    uint64_t chunk_cells = 0;        // cells per compressed chunk; 0: uncompressed
    std::vector<uint64_t> chunk_at;  // compressed: offset of each chunk, variable by variable, then of the faces
    uint64_t data_offset = 0;        // where the values (or the chunk table) start
    uint64_t faces_offset = 0;       // where the face records start
    std::string provenance;          // the run block's trailer, or empty
    std::string snapshot;            // the snapshot block's trailer, or empty (written before Mallard 0.10)
};

/**
 * @brief Reads a restart file's magic and format version, which every version
 *        begins with, and leaves in after them.
 * @throws std::runtime_error for a file that is not a restart file
 */
uint32_t read_restart_version(std::ifstream & in, const std::string & filename);

/**
 * @brief Reads a restart file's header and provenance trailer, and leaves in
 *        at data_offset.
 * @throws std::runtime_error for a file that is not a restart file, of a newer
 *         version, or corrupt
 */
RestartHeader read_restart_header(std::ifstream & in, const std::string & filename);

/**
 * @brief Why this build cannot continue from a restart file with this header, as read_restart would refuse it
 *        (a format version it does not read, precision, dimension, missing flow variables, compression without zlib);
 *        empty if it can. A header of a newer format holds its version alone (output::open with
 *        NewerRestart::describe).
 */
std::vector<std::string> restart_incompatibilities(const RestartHeader & h, const std::string & filename);

/**
 * @brief Read a restart file written by a DataWriter with format = "restart":
 *        every cell, or with cells, only those global cells (fields then hold
 *        their values in the order of cells).
 *
 * Version 2 files list their variable names, version 3 files also named
 * scalar attributes, version 4 files also face records, version 5 files hold
 * the values compressed (compression = "zlib"), version 6 files also named
 * arrays (compressed or not); version 1 files hold the flow
 * block CONSERVATIVE_NAMES only. Either must contain the flow block of this
 * build's dimension. Any version may end with the provenance trailer.
 */
RestartData read_restart(const std::string & filename, const std::vector<uint64_t> * cells = nullptr);

/** @brief A restart file found by newest_restart; file is empty if there is none. */
struct FoundRestart {
    std::string file;
    uint64_t step = 0;
    double t = 0.0;
    std::string run_id;   // of the run that wrote it; empty where the file records none
    std::string source;   // where the file was found: the run log's output index, or the fallback
};

/**
 * @brief The newest complete restart file of the writers with these
 *        prefixes, by what the files record, never by their names: of the
 *        run that started last (the start time of its run block), then of
 *        the highest step (its header), then of the earliest prefix. The
 *        candidates are the restart files of the output index of run_log
 *        (mallard.jsonl; "" for none) written for one of the prefixes; a
 *        run log without an index (written before Mallard 0.10), or none,
 *        falls back to the files of the prefixes' directories that start
 *        with "<prefix>_" and carry the restart magic, as source says.
 *        Files that do not read completely are skipped, each added to
 *        skipped with the reason.
 */
FoundRestart newest_restart(const std::vector<std::string> & prefixes, std::vector<std::string> & skipped,
                            const std::string & run_log = "");

/** @brief Whether the HDF5 library has the shuffle and deflate filters (compressed HDF5 output). */
bool have_hdf5_deflate();

/** @brief Compression of a DataWriter's files. */
enum class Compression {
    NONE,
    ZLIB,  // lossless; with relative_error, after rounding the cell values
};

/** @brief The cells of a region a writer writes: owned ones, with the region's fraction in every cell of the mesh. */
struct CellSubset {
    std::string name;            // the region's, for the log
    std::vector<uint32_t> cells;  // owned, increasing
    std::vector<double> fractions;
    /**
     * @brief For a region that moves or follows the solution: enqueues the
     *        fractions of every cell at the device's time time() into
     *        moving_fractions, without host work (capturable); each snapshot
     *        takes its cells from them, and cells and fractions are unused.
     */
    std::function<void(const Kokkos::View<const rtype> & time)> update;
    Kokkos::View<const double *> moving_fractions;
    bool solution = false;  // update reads the solution's cell values, which must be current
};

/**
 * @brief Units and long name of a field of particle snapshots (a particle variable), or none for a quantity
 *        (units unknown).
 */
std::optional<FieldDescription> particle_field_description(const std::string & name);

/**
 * @brief A high-order view of the snapshots (docs/design/high_order_output.md):
 *        every owned cell as VTK Lagrange cells of one degree with nodes of
 *        their own (a cell, or two tetrahedra for a pyramid), and the fields
 *        that are functions of the state at those nodes, from the
 *        reconstruction polynomials. The solver sets degree and fields, the
 *        writers add the fields they write to requested, and the solver then
 *        fills the rest; the values before each snapshot whose writer writes it.
 */
struct LagrangeView {
    uint32_t order = 0;                   // the cells' degree, the polynomials'; 0 without TENO
    std::string method;                   // the reconstruction, as snapshot blocks name it
    int reconstruction_order = 0;         // and its order
    std::vector<std::string> fields;      // those that can be written at the nodes
    std::vector<std::string> c0_fields;   // and those that only the welded view writes there (Y_*)
    std::vector<std::string> requested;   // those the writers write there
    std::vector<uint64_t> first_entry;    // [owned cell in global-id order + 1]: where its Lagrange cells start
    std::vector<uint64_t> first_node;     // [Lagrange cell + 1]: where its nodes start
    std::vector<rtype> points;            // [node][3]
    std::vector<uint8_t> types;           // [Lagrange cell]: VTK cell type
    /** @brief A requested field's values at the nodes, [node][1 or 3 components]. */
    std::function<const rtype *(const std::string &)> values;
    /**
     * @brief The C0 view (continuity = "C0"): the nodes that coincide, on the
     *        cells sharing them, one point, its values the average of theirs.
     */
    struct Welded {
        bool wanted = false;             // a writer writes it
        std::vector<uint64_t> point_of;  // [node]
        std::vector<rtype> points;       // [point][3]
        std::vector<uint64_t> ids;       // [point]: global, in [0, n_global)
        uint64_t n_global = 0;
        /** @brief A requested field's values at the points, [point][1 or 3 components]. */
        std::function<const rtype *(const std::string &)> values;
        uint64_t n_points() const { return points.size() / 3; }
    } welded;

    /** @brief Whether a field can be written at the nodes, by the welded view (for_welded) or by both views. */
    bool can_write(const std::string & name, bool for_welded = false) const {
        return std::find(fields.begin(), fields.end(), name) != fields.end() ||
               (for_welded && std::find(c0_fields.begin(), c0_fields.end(), name) != c0_fields.end());
    }
    uint64_t n_nodes() const { return first_node.empty() ? 0 : first_node.back(); }
    uint64_t n_entries() const { return types.size(); }
    /** @brief Components of a field at the nodes: 3 for the vectors U and RHOU (z zero in 2D), else 1. */
    static uint32_t components(const std::string & name) { return name == "U" || name == "RHOU" ? 3 : 1; }
};

/**
 * @brief The C0 projection of the snapshots (continuity = "C0"): fields at
 *        the mesh nodes, each the average of the reconstructions of the cells
 *        sharing the node there. The solver sets point_field, the writers add
 *        the fields they write to requested, and the solver fills values
 *        before each snapshot whose writer writes them.
 */
struct NodeValues {
    std::function<bool(const std::string &)> point_field;  // whether a field has values at the nodes
    std::vector<std::string> requested;
    /** @brief A requested field's values at the local mesh nodes (0 at those of no owned cell). */
    std::function<const rtype *(const std::string &)> values;
};


/**
 * @brief Writes snapshots either every `interval` steps or every
 *        `time_interval` units of simulation time. Time-based writers also
 *        constrain the time step so that snapshots land exactly on output times.
 *
 * A snapshot is first copied out of the Data arrays (and, on several ranks,
 * regrouped wherever writing needs other ranks' values); the files are then
 * written from that copy, on a background thread when asynchronous, so that
 * the run continues meanwhile. The files are the same either way.
 */
class DataWriter {
    public:
        DataWriter() = default;
        DataWriter(const DataWriter &) = delete;
        DataWriter & operator=(const DataWriter &) = delete;
        /** @brief Waits for a snapshot still being written. */
        ~DataWriter();

        /** @brief What leaving out [[write_data]] high_order means, for the key catalog. */
        static constexpr const char * HIGH_ORDER_UNSET =
            "on where it applies: TENO runs' whole-mesh vtkhdf and vtu snapshots with a field of the state, and "
            "their boundary zones, cut planes and region surfaces and curves";

        /** @brief A [[write_data]] entry's settings, as read without the mesh or the fields. */
        struct Settings {
            std::string prefix;
            uint64_t interval = 0;
            rtype time_interval = 0.0;
            std::optional<DataFormat> format;  // empty: the default of the build and ranks
            std::vector<std::string> fields;   // empty for restart files
            bool particles = false;                     // particle_fields given
            std::vector<std::string> particle_fields;
            bool mesh_output = true;                    // false: particle_fields alone
            bool combined = true;                       // particles = "combined"
            std::optional<bool> series;
            Compression compression = Compression::NONE;
            uint64_t chunk_cells = 0;  // 0: the default
            double relative_error = 0.0;
            std::optional<bool> high_order;  // empty: on where it applies
            bool c0 = false;                 // continuity = "C0"
        };

        /** @brief Reads and checks a [[write_data]] entry without the mesh or the fields. */
        static Settings read(const Input & input);

        /**
         * @brief Set up from a [[write_data]] entry.
         * @param restart_variables Variables of a restart file, in order
         *        (default: CONSERVATIVE_NAMES); ignored for other formats.
         * @param subset Only these cells (vtkhdf and vtu), with their fractions as REGION_FRACTION.
         * @param prefix The files' prefix, if not the entry's.
         * @param view_in The high-order view (vtkhdf and vtu of the whole mesh, with high_order):
         *        this writer's fields at the nodes are added to its requested ones, and each
         *        snapshot then also writes the view as <prefix>_high_order.
         * @param nodes_in The C0 projection (vtkhdf, vtu and xdmf, with continuity = "C0"): this
         *        writer's fields with values at the nodes are added to its requested ones and
         *        written as point data.
         */
        void init(const Input & input,
                  std::vector<Data> & data,
                  std::shared_ptr<Mesh> mesh,
                  const std::vector<std::string> & restart_variables = {},
                  const CellSubset * subset = nullptr,
                  const std::string & prefix = "",
                  LagrangeView * view_in = nullptr,
                  NodeValues * nodes_in = nullptr);

        /**
         * @brief Also write the particles at every snapshot (particle_fields): a VTKHDF point cloud of their
         *        positions, ids and these fields, each rank's particles at its offset in the file.
         * @param capture This rank's particles of the snapshot being written.
         * @param region The region they are in, for the log, or empty for every particle.
         */
        void set_particles(std::vector<ParticleField> particle_fields, std::function<ParticleCloud()> capture,
                           const std::string & region);
        /** @brief Whether it writes the particles as a block of the mesh's file (ParaView 6.0 and later). */
        bool combines_particles() const { return combined && particles; }
        /**
         * @brief Also write every field of data, on another mesh (the solids of conjugate heat
         *        transfer), at each snapshot: as <prefix><suffix>, in this writer's format and settings.
         *        data's elements must stay in place while it writes.
         */
        void add_companion(std::shared_ptr<Mesh> other, const std::vector<Data> & data, const std::string & suffix);

        /** @brief Whether it writes particles. */
        bool writes_particles() const { return static_cast<bool>(particles); }
        /** @brief The file ParaView opens for the particle snapshots (.vtkhdf, or .vtkhdf.series), or empty. */
        std::string particle_index_file() const;

        /**
         * @brief Write files on a background thread ([output] async), and
         *        compress them with up to n_threads threads.
         */
        void set_async(bool async_in, unsigned n_threads = 1) {
            async = async_in;
            io_threads = n_threads;
            if (high_order) high_order->set_async(async_in, n_threads);
            for (auto & companion : companions) companion->set_async(async_in, n_threads);
        }
        bool is_async() const { return async; }

        /**
         * @brief Wait until the last snapshot is written, and rethrow any
         *        error of writing it (collective on several ranks).
         */
        void finish();

        /**
         * @brief Give a restart file written in the background its name once
         *        every rank's part is in it (collective on a distributed mesh).
         */
        void publish_written() { publish_restart(false); }

        /**
         * @brief Whether a snapshot is due at this step/time.
         */
        bool due(uint64_t step, rtype t) const;
        /**
         * @brief Lowers step_limit and t_limit to the first step after step, and
         *        the time, from which a snapshot may be due: a step s at time t can
         *        be due only if s >= step_limit or t >= t_limit.
         */
        void due_limits(uint64_t step, uint64_t & step_limit, rtype & t_limit) const;

        /**
         * @brief Write a snapshot if due (or forced); restart files also store
         *        the attributes and the faces (of the owned cells; collective).
         */
        void write(uint64_t step, rtype t, bool force = false, const RestartAttributes & attributes = {},
                   const RestartFaces & faces = {}, const RestartArrays & arrays = {});

        /** @brief Write the run block only, no snapshot block (mesh-quality fields, which are not a snapshot of a run). */
        void omit_snapshot_block() { snapshot_blocks = false; }

        /**
         * @brief Next simulation time at which a snapshot is due
         *        (infinity for step-based writers).
         */
        rtype next_time() const;
        /** @brief Time-based writers: due once t is at least this. */
        rtype due_time() const;
        /** @brief When outputs are due, as the step graph decides it too. */
        OutputClock output_clock() const { return {interval, time_interval, n_written}; }
        /** @brief Whether its cells change between snapshots (a region that moves or follows the solution). */
        bool moving_subset() const { return static_cast<bool>(subset_update); }
        /**
         * @brief A moving region's fractions at the device's time time(), enqueued into pinned memory
         *        (capturable); the next write takes its cells from them instead of computing them at its t.
         */
        void stage_subset(const Kokkos::View<const rtype> & time);
        /** @brief The next write takes its cells from the fractions stage_subset enqueued, which have arrived. */
        void use_staged_subset() { subset_staged = true; }

        /**
         * @brief Continue numbering and the .pvd (.xmf) series of a previous
         *        run that stopped at (step, t), whose snapshot at t was already written.
         *        n_snapshots, that run's count of snapshots up to t from its restart
         *        file, numbers on when the series index lists fewer.
         */
        void resume(uint64_t step, rtype t, const double * n_snapshots = nullptr);

        /** @brief Restart attribute of the snapshot count, or "" for writers numbered by step. */
        std::string snapshot_attribute() const;
        uint64_t snapshots_written() const { return n_snapshots; }

        /** @brief The output as the setup banner lists it. */
        OutputSummary summary() const;

        /**
         * @brief Bytes of a snapshot, uncompressed: its values, and its mesh where each snapshot repeats it
         *        (collective on a distributed mesh).
         */
        double snapshot_bytes() const;

        /** @brief Whether a write at (step, t) writes the C0 projection, whose values must then be current. */
        bool nodes_due(uint64_t step, rtype t, bool force) const {
            return nodes && (force || due(step, t)) && step != step_last;
        }
        /** @brief Whether its snapshots write the C0 projection, which the step graph fills when they are due. */
        bool projects() const { return nodes != nullptr; }
        /** @brief Whether a write at (step, t) also writes the high-order view, whose values must then be current. */
        bool high_order_due(uint64_t step, rtype t, bool force) const {
            return high_order && (force || due(step, t)) && step != step_last;
        }
        /** @brief The writer of the high-order view, or null. */
        const DataWriter * high_order_writer() const { return high_order.get(); }

        DataFormat get_format() const { return format; }
        /** @brief Whether a field it writes reads the data array. */
        bool reads(const Data & data) const;
        /** @brief Whether its region follows the solution: a write reads the solution's cell values. */
        bool follows_solution() const { return subset_solution; }
        const std::string & get_prefix() const { return prefix; }
        uint64_t files_written() const { return n_files; }
        /** @brief The file ParaView opens for the whole series: .pvd, .vtkhdf.series, .vtkhdf or .xmf. */
        std::string index_file() const;
        /** @brief The file written last, or empty. */
        const std::string & last_written() const { return last_file; }
        /** @brief Changes the step interval of a writer that has one (without apply: checks only); an error message, or empty. */
        std::string set_interval(uint64_t steps, bool apply = true);
        /** @brief Changes the time interval of a writer that has one, the next file due after t. */
        std::string set_time_interval(rtype value, rtype t, bool apply = true);

        /** @brief Seconds the run waited for output: copying snapshots, and for the previous one to be written. */
        double blocking_seconds() const { return t_blocking + (high_order ? high_order->blocking_seconds() : 0.0); }
        /** @brief Seconds spent writing files (in the background when asynchronous); call after finish(). */
        double writing_seconds() const { return t_writing + (high_order ? high_order->writing_seconds() : 0.0); }
        /** @brief Seconds spent hashing this rank's files for the run log, off the main thread; call after finish(). */
        double hashing_seconds() const { return t_hashing + (high_order ? high_order->hashing_seconds() : 0.0); }
        /** @brief Seconds the run waited for room in the hashing queue: hashing falling behind writing. */
        double hash_queue_seconds() const { return t_hash_queue + (high_order ? high_order->hash_queue_seconds() : 0.0); }
        /** @brief A file of this writer with its output record: complete. */
        struct Recorded {
            uint64_t step = 0;
            double t = 0.0;
            std::string kind, path;
        };
        /** @brief The last file this writer recorded complete, if any. */
        const std::optional<Recorded> & last_recorded() const { return last_record; }
        /** @brief Bytes of this rank's snapshot files; call after finish(). */
        uint64_t bytes_written() const { return n_bytes + (high_order ? high_order->bytes_written() : 0); }

    protected:
        /** @brief A snapshot's cell values: per field, its cells' components interleaved. */
        using Values = std::vector<std::vector<rtype>>;
        using Block = snapshot_block::Block;

        /** @brief A snapshot of a series index: its time, step (-1 where an older index records none) and file. */
        struct IndexEntry {
            double t = 0.0;
            int64_t step = -1;
            std::string file;
        };
        using Index = std::vector<IndexEntry>;

        /** @brief The snapshot block of the snapshot at (step, t), written now. */
        Block snapshot_of(uint64_t step, rtype t, bool force) const;
        /** @brief The CF cell_methods of a field of the snapshots (empty without snapshot blocks or a fitting method). */
        std::string cell_methods(const std::string & name) const;

        /** @brief The values of the first n_cells cells (by_id: of the owned cells by global id), or of the subset's cells. */
        Values capture(uint32_t n_cells, bool in_subset = false, bool by_id = false) const;
        /**
         * @brief The high-order view's values: the cell fields' of the owned cells by global id (expand: of
         *        each of their Lagrange cells), then the node fields'.
         */
        Values capture_view(bool expand) const;
        /** @brief Set up as the writer of main's high-order view. */
        void init_view(const DataWriter & main, LagrangeView & view_in);
        /** @brief The VTKHDF mesh of the high-order view's cells, in global order (collective). */
        void build_vtkhdf_view();
        /** @brief Run a write: in the background if async and allowed. @return whether in the background */
        bool run(std::function<void()> job, bool allow_async = true);
        /** @brief Start the output record of the snapshot about to be written. */
        void start_record(uint64_t step, double t, const std::string & kind, const std::string & path,
                          const std::string & reason);
        /** @brief Start sizing and hashing this rank's files of the snapshot just written, in the background. */
        void hash_written();
        struct InFlight;
        /** @brief Start sizing and hashing the files of w, in the background, and record them in order. */
        void queue_hashing(std::unique_ptr<InFlight> w);
        /**
         * @brief The particles of the snapshot at (step, t): written by every rank of a distributed mesh, in the
         *        background when asynchronous and not collective.
         */
        void write_particle_snapshot(uint64_t step, rtype t, bool force, ParticleCloud cloud);
        /** @brief The file of particle snapshot number (the step, or with time_interval the snapshot's index). */
        std::string particle_file(uint64_t number) const;
        /** @brief Run job after the write in progress: in the background if asynchronous and allowed. */
        void run_after_pending(std::function<void()> job, bool allow_async);
        /** @brief VTKHDF files of the mesh alone: version 2 (VTKHDF_OUTPUT) is a collection of the mesh and its particles. */
        static constexpr int64_t VTKHDF_MESH_VERSION = 1;
        /** @brief The blocks of the collection. */
        static constexpr const char * MESH_BLOCK = "mesh";
        static constexpr const char * PARTICLE_BLOCK = "particles";
        /** @brief The particle snapshots as the setup banner lists them. */
        OutputSummary particle_summary() const;
        /**
         * @brief The output records of the hashed snapshots, in order, every rank's
         *        files gathered: those hashed on every rank, or all if wait
         *        (collective on a distributed mesh).
         */
        void record_hashed(bool wait);
        /** @brief The files of a hashed snapshot, every rank's (collective), each with its hash. */
        void gather_hashes(InFlight & w, bool collective) const;
        /**
         * @brief Rename the restart file written under a temporary name once
         *        every rank has written its part: at once if wait, else only if done.
         */
        void publish_restart(bool wait);

        void write_vtu(const std::string & filename, const Block & block, Values & values);
        void write_pvd(const Index & series) const;

        /** @brief Submit a restart file: written by this rank alone, or by every rank (distributed). */
        void write_restart(const std::string & filename, const Block & block,
                           const RestartAttributes & attributes, const RestartFaces & faces,
                           const RestartArrays & arrays);
        void write_restart_distributed(const std::string & filename, const Block & block,
                                       const RestartAttributes & attributes, const RestartFaces & faces,
                                       const RestartArrays & arrays);

        /**
         * @brief HDF5 output: the mesh once (<prefix>_mesh.h5), then per
         *        snapshot a file of cell fields, every array in global-id
         *        order, and the XDMF indexes that let ParaView read them.
         */
        void write_hdf5_mesh();
        void write_hdf5(const std::string & stem, const Block & block, const Values & values);
        void write_xdmf(const std::string & stem, const Index & series) const;
        std::string xdmf_grid(const std::string & stem, const IndexEntry & entry, const std::string & indent) const;
        void resume_xdmf(rtype t);

        /**
         * @brief VTKHDF output: an UnstructuredGrid of the owned cells (curved
         *        cells as quadratic ones), or of the subset's, written by
         *        every rank in global order; one file per snapshot, with
         *        series its mesh arrays linked to the series' mesh file.
         */
        void write_vtkhdf(const std::string & filename, const Block & block, const Values & values);
        void build_vtkhdf_cells();
        /** @brief The subset of these owned cells, with these fractions of every cell, numbered in global order (collective). */
        void select_subset(const std::vector<uint32_t> & cells, const std::vector<double> & fractions);
        void write_vtkhdf_series(const Index & series) const;
        /** @brief The snapshots of the .vtkhdf.series index of file_prefix that a run restarted at t keeps. */
        static Index kept_series(const std::string & file_prefix, rtype t);
        /**
         * @brief The snapshots of a series index (of its block, if given) up to t, which rank 0 describes into
         *        steps (collective): vtkhdf_series::resume.
         */
        Index resume_index(const std::string & index, rtype t, const std::string & legacy, const std::string & block,
                           bool first, std::vector<vtkhdf_series::Step> & steps) const;
        /** @brief A .vtkhdf.series index of the files of series, named after file_prefix. */
        static void write_series_index(const std::string & file_prefix, const Index & series);
        /**
         * @brief The particles of a snapshot as a VTKHDF PolyData of vertices, a file of its own; each rank's
         *        after the lower ranks'.
         */
        void write_particles(const std::string & filename, const Block & block, const ParticleCloud & cloud);
        void resume_particles(rtype t);
        /** @brief The snapshot block of the particles at (step, t). */
        Block particle_block(uint64_t step, rtype t, bool force) const;
        /** @brief Whether this snapshot writes the series' mesh file. */
        bool writes_vtkhdf_mesh() const { return one_file && !subset_update && !vtkhdf_mesh_ready && !vtkhdf_reuse_mesh; }
        std::string vtkhdf_mesh_file() const { return prefix + "_mesh.vtkhdf"; }
        void resume_vtkhdf(rtype t);
        void resume_pvd(rtype t);
        std::string snapshot_stem(uint64_t number) const;
        bool snapshot_exists(uint64_t number) const;

        /**
         * @brief An output array: one scalar, or the N_DIM components of a
         *        vector (written as 3 components, zero-padded in 2D).
         */
        struct Field {
            std::string name;
            std::vector<const Data *> components;
            FieldDescription description;  // units and long name; unset in restart files
            uint32_t n_vtk_components() const { return components.size() == 1 ? 1 : 3; }
            rtype value(uint32_t i_cell, uint32_t i_comp) const {
                return i_comp < components.size() ? (*components[i_comp])[i_cell] : rtype(0);
            }
        };

        // The high-order view: its writer, or as that writer the view and its fields at the nodes
        std::unique_ptr<DataWriter> high_order;
        std::vector<std::unique_ptr<DataWriter>> companions;
        const LagrangeView * view = nullptr;
        bool welded = false;  // writes view's welded points (continuity = "C0")
        uint64_t view_points() const { return welded ? view->welded.n_points() : view->n_nodes(); }
        // continuity = "C0": the projection, whose values at the nodes node_fields take
        const NodeValues * nodes = nullptr;
        std::vector<Field> node_fields;  // their values come from view or nodes
        uint32_t node_components(const Field & field) const {
            return view ? LagrangeView::components(field.name) : field.n_vtk_components();
        }
        /** @brief The values of a node field at the given local nodes, from the local nodes' (C0). */
        std::vector<rtype> at_nodes(const Field & field, const std::vector<rtype> & local,
                                    const std::vector<uint32_t> & at) const;
        /**
         * @brief vtkhdf, C0 on curved cells: appends to out the values of the quadratic nodes of the written cells
         *        in file order, each its cell's multilinear interpolation of the local nodes' values (collective).
         */
        void append_quadratic_nodes(const Field & field, const std::vector<rtype> & local, std::vector<rtype> & out) const;

        std::string prefix;
        uint64_t interval = 0;
        rtype time_interval = 0.0;
        uint64_t n_written = 0;
        rtype t_last = -std::numeric_limits<rtype>::infinity();
        uint64_t step_last = std::numeric_limits<uint64_t>::max();
        DataFormat format;
        std::vector<Field> fields;
        std::shared_ptr<Mesh> mesh;
        Index history;
        bool snapshot_blocks = true;
        uint64_t n_snapshots = 0;  // numbers the next snapshot of time-based writers
        uint64_t n_files = 0;
        std::string last_file;
        std::string partial_file;  // the restart file being written, renamed to last_file once complete
        void write_pvtu(const std::string & filename, const std::string & stem, int n_ranks, const Block & block) const;
        /** @brief The VTU field data: TIME, STEP, MALLARD_FORMAT_VERSION and the fields' units record. */
        std::string vtu_field_data(const Block & block) const;
        // Owned cells by global id, the order of restart and VTU files
        std::vector<uint32_t> owned_by_id;
        // A region's cells (subset, by global id), their places among the region's cells of every rank, and its fractions
        bool subset = false;
        std::string region_name;
        std::vector<uint32_t> subset_cells;
        std::vector<uint64_t> subset_ids;
        uint64_t n_subset = 0;
        std::unique_ptr<Data> fraction;
        Kokkos::View<rtype *, Kokkos::LayoutStride>::host_mirror_type fraction_values;
        std::function<void(const Kokkos::View<const rtype> &)> subset_update;  // the region changes between snapshots
        Kokkos::View<const double *> subset_fractions;                     // device: what subset_update fills
        PinnedMirrors subset_mirrors;
        Kokkos::View<double *>::host_mirror_type h_subset_fractions;
        Kokkos::View<rtype> subset_time;
        bool subset_staged = false;
        bool subset_solution = false;
        // Compression
        Compression compression = Compression::NONE;
        double relative_error = 0.0;  // 0: lossless
        uint64_t chunk_cells = 65536;  // cells per chunk of compressed restart files
        // Asynchronous writing: the snapshot being written, and the time spent
        bool async = false;
        unsigned io_threads = 1;
        std::future<void> pending;
        // A snapshot's output record: this rank's files to hash (read under file, recorded under name; contents:
        // hashed, else only sized; shared: written by every rank, each hashing its share of the chunks), and once
        // hashed in the background, their sizes and chunks' SHA-256, those of a shared file from chunk first on
        struct ToHash {
            std::string file, name;
            bool contents = true;
            bool shared = false;
        };
        struct Hashed {
            WrittenFile file;
            bool shared = false;
            uint64_t first = 0;
        };
        struct InFlight {
            uint64_t step = 0;
            double t = 0.0;
            std::string kind, path, reason;
            uint64_t chunk_bytes = 0;
            std::vector<ToHash> hash;
            std::vector<Hashed> hashed_files;
            std::vector<WrittenFile> files;
            std::future<void> hashed;
            double seconds = 0.0;
        };
        std::unique_ptr<InFlight> in_flight;              // being written
        std::deque<std::unique_ptr<InFlight>> recording;  // written, being hashed, recorded in order
        std::optional<Recorded> last_record;
        double t_blocking = 0.0, t_writing = 0.0, t_hashing = 0.0, t_hash_queue = 0.0;
        uint64_t n_bytes = 0;
        // VTU arrays of the mesh, built by the first snapshot: raw, or compressed
        std::vector<std::vector<char>> vtu_mesh;
        uint64_t vtu_points = 0;
        // Restart files of a distributed mesh: the owned cells in global order, in runs of chunks
        GlobalOrder restart_order;
        bool restart_order_built = false;
        // HDF5 output: owned cells in global order, and the sizes of the mesh written
        GlobalOrder cell_order;
        bool hdf5_mesh_written = false;
        bool hdf5_reuse_mesh = false;  // a continued series: check the mesh file rather than write it
        uint64_t hdf5_n_nodes = 0, hdf5_topology_size = 0;
        std::vector<uint32_t> hdf5_nodes;  // the local nodes written, in the order of hdf5_node_order
        GlobalOrder hdf5_node_order;
        // VTKHDF output: this rank's block of the topology, in global order, built by the first snapshot
        struct VtkhdfMesh {
            bool built = false;
            uint64_t n_points = 0, n_cells = 0, n_ids = 0;  // in the file
            uint64_t first_point = 0, first_cell = 0, first_id = 0;
            std::vector<rtype> points;                       // 3 per point
            std::vector<int64_t> connectivity, offsets;      // offsets: one more on the last rank
            std::vector<uint8_t> types;                      // cells only
            GlobalOrder order;                               // of the cells
            std::vector<uint32_t> repeat;                    // high-order view: Lagrange cells of each block cell
            std::vector<uint32_t> nodes;                     // C0: the local nodes of point_order's points
            // C0: per written cell, its quadratic nodes' corners (local nodes), each list after its length
            std::vector<std::vector<uint32_t>> extra_corners;
            GlobalOrder point_order;
        } vtkhdf;
        // vtkhdf with series = true (the default): a file per snapshot, the mesh in <prefix>_mesh.vtkhdf unless
        // it changes, and the series file <prefix>.vtkhdf, an index of them (vtkhdf_series.h) built by rank 0
        bool one_file = false;
        std::vector<vtkhdf_series::Step> series_steps;
        bool vtkhdf_mesh_ready = false;  // the mesh file is written, or checked
        bool vtkhdf_reuse_mesh = false;  // a continued series: check the mesh file rather than write it
        // Particle snapshots (particle_fields), and whether the writer has cell fields too
        struct ParticleOutput {
            std::vector<ParticleField> fields;
            std::function<ParticleCloud()> capture;
            std::string region;
            std::string prefix;  // of its files
            std::vector<vtkhdf_series::Step> series_steps;  // rank 0: the snapshots its series index lists
            Index history;       // its files, without series
            std::unique_ptr<InFlight> in_flight;
        };
        std::unique_ptr<ParticleOutput> particles;
        bool mesh_output = true;  // false: particle_fields only
        bool combined = false;    // the series index is a collection of the mesh and the particles
};

#endif // DATA_WRITER_H
