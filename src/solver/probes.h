/**
 * @file probes.h
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief [[probes]]: samples of the solution on points and curves, as
 *        cell averages or high-order point values, written raw (CSV, HDF5,
 *        VTK) or reduced (integrals, means, extrema).
 * @version 0.2
 * @date 2026-10-15
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#ifndef PROBES_H
#define PROBES_H

#include <array>
#include <cstdint>
#include <fstream>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <Kokkos_Core.hpp>
#include "input.h"

#include "common_typedef.h"
#include "face_reconstruction.h"
#include "gradient.h"
#include "mesh.h"
#include "physics.h"
#include "pinned_mirrors.h"
#include "boundary.h"
#include "case_view.h"
#include "cell_fields.h"
#include "probe_geometry.h"
#include "probe_spectra.h"
#include "common_io.h"
#include "probe_surface.h"
#include "snapshot_block.h"
#include "vtkhdf_series.h"
#include "data.h"
#include "exact_sums.h"
#include "probe_reduction.h"
#include "scalar_reconstruction.h"
#include "statistics.h"
#include "wall_exchange.h"

namespace region {
class Region;
class Regions;
class MovingFractions;
class CrossedLevels;
class LevelCut;
class SolutionLevels;
class Extraction;
struct Elements;
}
struct ProbeFluxes;
struct Distribution;
namespace node_projection {
struct Layout;
}
class NodeProjection;
struct NodeValues;

/**
 * @brief The fields probes read. Point values need W of every local cell
 *        (halo included, with current boundary states), the least-squares
 *        gradient functor that fills `gradients` from W, and the face
 *        reconstruction, whose polynomials (if any) give the point values.
 *        Wall quantities need the gradients too, and for mixtures the cell
 *        transport properties; on modeled walls they are the wall model's,
 *        evaluated on the current state. Diffusive fluxes are those of the
 *        scheme's viscous flux (molecular), from the gradients of every cell.
 */
struct ProbeFields {
    CellSampler cells;
    Kokkos::View<rtype *[N_CONSERVATIVE]> W;
    LSQVertexGradientFunctor gradient;
    Kokkos::View<rtype *[N_CONSERVATIVE][N_DIM]> gradients;
    FaceReconstruction * reconstruction = nullptr;
    Euler physics;
    BoundaryData boundaries;
    bool viscous = false;
    bool axisymmetric = false;
    Kokkos::View<rtype *[N_DIM]> face_coords;
    Kokkos::View<rtype *, Kokkos::LayoutStride> cell_gamma;  // mixtures: frozen gamma per cell, else empty
    Kokkos::View<rtype *[3]> transport;                      // viscous mixtures: (cell, [mu, lambda, ...]), else empty
    WallModelFunctor wall_model = {};                        // wall-modeled runs, else empty
    const ProbeFluxes * fluxes = nullptr;                    // viscous runs (probe_fluxes.h)
    const ScalarPointValues * species = nullptr;             // C0 projections of mass fractions (mixtures)
    ScalarView scalars = {};                                 // mixtures: the cell scalars
    const Distribution * distribution = nullptr;             // distributed runs: the halo's, for C0 projections
    bool nccl = false;                                       // whose halo exchanges go through NCCL
};

/** @brief Reference state of C_f and C_p: dynamic pressure, pressure and flow direction. */
struct ProbeReference {
    rtype q = 0.0;
    rtype p = 0.0;
    rtype e[N_DIM] = {};
};

namespace probe {

/** @brief An array a probe file writes beside its variables: its name, components and values. */
struct GeometryArray {
    std::string name;
    int components;
    std::vector<double> values;
};

/**
 * @brief The reference state {rho, u = [...], p} of the table ref (at key, for
 *        errors): of CF and CP of probes, and of the derived field CP.
 */
ProbeReference read_reference(const Input & ref, const std::string & key);

/**
 * @brief Whether [[probes]] fields take a field of a case with these species
 *        (a cell field statistics samples, or a boundary field); the averages of
 *        [statistics] are the other fields it takes.
 */
bool samples(const std::string & name, const std::vector<std::string> & species_names);

/**
 * @brief What a region key of [[write_data]] gives: the whole mesh
 *        (`"domain"`), a filled region, boundary zones, another region of
 *        lower dimension (sampled at its elements), or a probe type as a
 *        region (a table whose `type` is point, points, line, polyline, arc,
 *        curve, cut_plane or surface), sampled like that probe.
 */
struct RegionValue {
    enum class Kind { WHOLE_MESH, VOLUME, ZONE, ELEMENTS, SAMPLED };
    Kind kind = Kind::VOLUME;
    const Input * table = nullptr;            // SAMPLED: its keys
    const region::Region * region = nullptr;  // the others
    std::vector<std::string> zones;           // ZONE
    std::string name;                         // given by name; empty when given inline
};

/** @brief Whether a region table is a probe type (point, points, line, ..., surface), sampled like that probe. */
bool sampled(const Input & table);

/** @brief The region a key's value gives (collective); where names the key in errors. */
RegionValue classify_region(const Input & input, region::Regions & regions, const Input & value,
                            const std::string & where);

} // namespace probe

/**
 * @brief The [[probes]] of a run. Each probe samples its geometry every
 *        `interval` steps or `time_interval` of simulation time. Setup locates
 *        the samples in the owned cells of each rank; a write evaluates them
 *        on the device of the owning ranks and gathers them on rank 0, which
 *        writes the samples and the reductions in a fixed sample order, so the
 *        files do not depend on the number of ranks. A probe with `average`
 *        samples on the [statistics] schedule instead and writes the running
 *        time averages of its samples, accumulated on rank 0 in that order.
 *        A probe with `spectra` keeps a history of its samples (or reductions)
 *        on rank 0 and writes their time spectra (ProbeSpectra).
 */
/**
 * @brief The clock of a probe written by time: due at its n-th write once t is at least due_time, after which it
 *        has written written_after outputs. One function for the host and the step graph, each product and sum
 *        rounded on its own, so that their decisions are the same bit for bit.
 */
namespace probe_clock {

/** @brief n time_interval - tol, tol the round-off allowance of the interval. */
KOKKOS_INLINE_FUNCTION rtype due_time(const uint64_t n, const rtype time_interval, const rtype tol) {
    volatile rtype at = static_cast<rtype>(n) * time_interval;
    return at - tol;
}

KOKKOS_INLINE_FUNCTION rtype next_time(const uint64_t n, const rtype time_interval) {
    return static_cast<rtype>(n) * time_interval;
}

/** @brief The outputs written once the one due at time t is: every n with n time_interval <= t + tol. */
KOKKOS_INLINE_FUNCTION uint64_t written_after(uint64_t n, const rtype time_interval, const rtype tol, const rtype t) {
    volatile rtype end = t + tol;
    for (;;) {
        volatile rtype at = static_cast<rtype>(n) * time_interval;
        if (!(at <= end)) return n;
        n++;
    }
}

} // namespace probe_clock

class Probes {
    public:
        /**
         * @brief Read [[probes]] and locate the samples; resume appends to existing files. The [statistics]
         *        outputs among cell_data are variables too, and its schedule is that of averaging probes.
         */
        void init(const Input & input, const Mesh & mesh, region::Regions & regions,
                  const std::vector<std::string> & species_names, bool resume, bool viscous,
                  const std::vector<Data> & cell_data, const Statistics & statistics);

        enum class Format { CSV, HDF5, VTP, VTKHDF, PLANES };
        /** @brief A [[write_data]] snapshot of a region of lower dimension: point values on it. */
        struct Snapshot {
            std::string name;        // its prefix
            std::string key;         // of the entry, in errors
            const Input * region = nullptr;
            std::string region_key;  // of the region, in errors
            std::string file;
            Format format = Format::VTKHDF;
        };
        /**
         * @brief Adds a snapshot, with the interval, time_interval and variables of its [[write_data]]
         *        entry; variables probes do not sample are cell_data, at each sample's cell.
         */
        void add_snapshot(const Input & input, const Mesh & mesh, region::Regions & regions,
                          const std::vector<std::string> & species_names, bool resume, bool viscous,
                          const Input & entry, const Snapshot & snapshot, const std::vector<Data> & cell_data);
        /** @brief Reads and checks [[probes]] without the mesh; fields registered with it are checked by init. */
        void read(const Input & input, region::Regions & regions, const std::vector<std::string> & species_names,
                  bool viscous);
        /** @brief Reads and checks a snapshot entry of [[write_data]] without the mesh. */
        void read_snapshot(const Input & input, region::Regions & regions,
                           const std::vector<std::string> & species_names, bool viscous, const Input & entry,
                           const Snapshot & snapshot);
        /**
         * @brief Adds a probe the run reads but does not write, list or record (a region reduction of a trigger's
         *        condition), from entry, a [[probes]] table, after init.
         */
        void add_internal(const Input & input, const Mesh & mesh, region::Regions & regions,
                          const std::vector<std::string> & species_names, bool viscous, const Input & entry,
                          const std::vector<Data> & cell_data);
        /** @brief A restarted run at (step, t): next output times, and series cut back to t. */
        void resume(uint64_t step, rtype t);

        /** @brief Whether an averaging probe samples now. */
        bool averages_due(uint64_t step, rtype t) const;
        /**
         * @brief Whether the averaging probes need point values or gradients (ProbeFields::W current),
         *        transport, and, as all_gradients_due, the gradients of every cell and the wall model.
         */
        std::tuple<bool, bool, bool> average_needs(bool wall_state) const;
        /** @brief Adds the samples at (step, t) to the time averages of the averaging probes (collective). */
        void sample_averages(uint64_t step, rtype t, const ProbeFields & fields);
        /**
         * @brief Time averages of an averaging probe of a moving region or of a surface or curve of the
         *        solution, per cell of the mesh in global order (rank 0): of the weight w of the cell's
         *        samples (f V, or the sum of its quadrature weights), of w q for each evaluated variable q,
         *        and of w times each product of average_products.
         */
        struct CellAverages {
            std::string measure;  // the region's measure: length, area or volume
            Dimension measure_dimension;
            size_t n_columns = 0;           // of values: the variables, in the order of fields
            std::vector<double> weights;    // (cell)
            std::vector<double> values;     // (cell, variable)
            std::vector<double> products;   // (cell, product)
        };
        /**
         * @brief Also averages w times each product of the probe's variables (fields), per cell, from its first
         *        sample on (before which it is called). Restart files do not carry them.
         */
        void average_products(const std::string & name, const std::vector<std::vector<std::string>> & products);
        CellAverages cell_averages(const std::string & name) const;
        /** @brief Start the time averages afresh at time t (the first sample weighted from max(t, t_start)). */
        void start_averages(rtype t);
        /** @brief Continue the time averages of a restart file, or start them afresh if it holds none (or with reset). */
        void restore_averages(const RestartData & restart, const std::string & file, rtype t, bool reset);
        /** @brief Continue the spectra histories of a restart file, or start them afresh (none, or reset). */
        void restore_spectra(const RestartData & restart, const std::string & file, bool reset);
        RestartAttributes attributes() const;
        /** @brief The running time averages and spectra histories, from rank 0 (collective). */
        RestartArrays arrays() const;
        /** @brief At the end of a run: writes the spectra of full histories with samples not yet written. */
        void finish(uint64_t step, rtype t);
        /** @brief The peaks of the spectra last written, for the run log. */
        std::vector<MonitorValues> spectra_peaks() const;
        /** @brief Whether a probe due now reads [statistics] outputs, which must then be on the host. */
        bool statistics_due(uint64_t step, rtype t) const;

        /** @brief Whether a probe or a snapshot is due now. */
        bool due(uint64_t step, rtype t) const;
        /**
         * @brief Lowers step_limit and t_limit to the first step after step, and
         *        the time, from which a probe, a snapshot or an average sample may be due: a step s at time t can
         *        be due only if s >= step_limit or t >= t_limit.
         */
        void due_limits(uint64_t step, uint64_t & step_limit, rtype & t_limit) const;
        bool probes_due(uint64_t step, rtype t) const;
        bool snapshots_due(uint64_t step, rtype t) const;
        bool snapshots_need_transport() const;
        bool any_snapshots() const;
        /** @brief Whether a probe due now samples point values (ProbeFields::W must then be current). */
        bool point_values_due(uint64_t step, rtype t) const;
        bool any_point_values() const;
        /** @brief Whether a probe or snapshot reads the cell data array. */
        bool reads(const Data & data) const;
        /** @brief Whether a probe due now needs the gradients (ProbeFields::W current) / mixture transport properties. */
        bool gradients_due(uint64_t step, rtype t) const;
        /**
         * @brief Whether a probe or snapshot due now (or forced) needs the gradients of every cell
         *        and the wall model on the current state: diffusive fluxes, or, with wall_state (a wall
         *        model, or the polynomial wall fluxes of viscous_gradients = "reconstruction"), any wall
         *        quantity.
         */
        bool all_gradients_due(uint64_t step, rtype t, bool wall_state, bool snapshots = false,
                               bool force = false) const;
        bool transport_due(uint64_t step, rtype t) const;
        bool any_gradients() const;
        /**
         * @brief continuity = "C0" snapshots of the whole mesh and of volumes: sets nodes' point_field; once
         *        the writers requested theirs, update_nodes fills its values.
         */
        void init_nodes(NodeValues & nodes, const Mesh & mesh, const std::vector<std::string> & species_names);
        /** @brief Whether a C0 probe or projection samples mass fractions, from ProbeFields::species. */
        bool point_species() const { return point_species_wanted; }
        /** @brief Once the writers requested their fields: readies update_nodes (collective). */
        void setup_nodes();
        /**
         * @brief Enqueues the requested fields at the mesh nodes, the C0 projection of fields (collective among
         *        neighbors; capturable); the values hold them after a fence.
         */
        void update_nodes(const ProbeFields & fields);
        /** @brief Earliest output time of the time-based probes (infinity if none); with unstaged, of those the step
         *         graph does not evaluate. */
        rtype next_time(bool unstaged = false) const;
        /** @brief Writes the probes, or the snapshots, due; with force, every snapshot not yet written at this step. */
        void write(uint64_t step, rtype t, const ProbeFields & fields, bool snapshots = false, bool force = false);

        size_t size() const { return probes.size(); }
        /** @brief Whether a step graph can evaluate probe k: written by step or by time, or averaged, from device
         *         fields and statistics' device columns only. */
        bool can_stage(size_t k, const Statistics & statistics) const;
        /** @brief Whether staged probe k reads intervals CI_<average> (see Statistics::refresh_intervals). */
        bool reads_intervals(size_t k) const;
        /** @brief Probe k's samples are selected anew at each write: it samples a moving region or an isosurface. */
        bool moves(size_t k) const;
        /**
         * @brief Whether stage can reduce probe k on the device: not of an isosurface the device does not cut itself
         *        (cuts_on_device), whose samples only the host extracts.
         */
        bool reduces_staged(size_t k) const;
        /** @brief Probe k's region follows the solution: its selection reads ProbeFields::W. */
        bool follows_solution(size_t k) const;
        /**
         * @brief Probe k is evaluated in a step graph into staging of n_records record slots (a moving region's sized
         *        by the cells it covers at t); with reduce, its values are reduced there too (reduce_staged), over the
         *        ranks with NCCL if use_nccl (collective).
         */
        void stage(size_t k, uint64_t n_records, const Statistics & statistics, double t, bool reduce = false,
                   bool use_nccl = false);
        /** @brief When a staged probe is due, as the host decides it (time_interval 0: by step). */
        struct StagedClock {
            uint64_t interval = 0;
            rtype time_interval = 0.0;
            rtype tol = 0.0;        // the round-off allowance of time_interval
            uint64_t n_written = 0;
            uint32_t average = 0;   // samples for its time averages every average_interval steps after average_start
            // Its time averages' total weight, time of the last sample and samples, and the last sample's weight
            double average_weight = 0.0, average_t_last = 0.0, average_a = 0.0;
            uint64_t average_samples = 0;
        };
        StagedClock staged_clock(size_t k) const;
        uint64_t get_average_interval() const { return average_interval; }
        rtype get_average_start() const { return average_start; }
        /**
         * @brief Adds staged averaging probe k's samples just evaluated on the device to its device means with weight
         *        *a, if *sampled (both in device memory), as sample_average adds them to the host's (reduced probes).
         */
        void average_staged(size_t k, const uint32_t * sampled, const double * a);
        /** @brief Staged probe k's device means, from the host's if the host sampled since (collective). */
        void resume_staged(size_t k);
        /** @brief Adds staged averaging probe k's samples at (step, t) from record slot `slot` (collective). */
        void sample_staged_average(size_t k, uint64_t step, rtype t, uint64_t slot);
        /** @brief As average_needs, of the staged probes. */
        std::tuple<bool, bool, bool> staged_needs(bool wall_state) const;
        /**
         * @brief Enqueues staged moving probe k's covered cells at the device's time, and sets *overflow (device
         *        memory) to whether they are more than its staging holds.
         */
        void select_staged(size_t k, const Kokkos::View<const rtype> & time, int64_t * overflow) const;
        /** @brief Evaluates staged probe k into record slot (*seq - 1) % n_records, *seq in device memory; a moving
         *         region at its select_staged. */
        void evaluate_staged(size_t k, const ProbeFields & fields, const uint64_t * seq);
        /**
         * @brief Reduces staged probe k's values just evaluated on the device into out (device memory), as values()
         *        holds them after the probe's write, if *due (device memory) is nonzero; with seq, also into record
         *        slot (*seq - 1) % n_records of its staged_reductions, if it has them (collective).
         */
        void reduce_staged(size_t k, const uint32_t * due, double * out, const uint64_t * seq = nullptr) const;
        /** @brief Writes staged probe k at (step, t) from the values of record slot `slot` (collective). */
        void write_staged(size_t k, uint64_t step, rtype t, uint64_t slot);

        /** @brief Changes the step interval of the probe of that name (without apply: checks only); an error message, or empty. */
        std::string set_interval(const std::string & name, uint64_t steps, bool snapshot = false, bool apply = true);
        /** @brief Changes the time interval of the probe of that name, the next output due after t. */
        std::string set_time_interval(const std::string & name, rtype value, rtype t, bool snapshot = false,
                                      bool apply = true);

        /** @brief Names of the monitored values: <probe>_<REDUCTION>_<variable> (outlet_MEAN_P), and <probe>_<variable> of one-point probes. */
        std::vector<std::string> value_names() const;
        /** @brief The latest monitored values, as value_names(); NaN before a probe's first write. Rank 0 when distributed. */
        std::vector<double> values() const;
        /** @brief Step of each monitored value's latest write (NO_VALUE before it), as value_names(); on every rank. */
        std::vector<uint64_t> value_steps() const;
        /** @brief Index of the probe each monitored value comes from, as value_names(). */
        std::vector<size_t> value_probes() const;
        /** @brief Whether a probe wrote monitored values at this step. */
        bool wrote_values(uint64_t step) const;
        /** @brief Dimension of each monitored value, as value_names(). */
        std::vector<Dimension> value_dimensions() const;
        static constexpr uint64_t NO_VALUE = UINT64_MAX;

        /** @brief Monitored values the run record keeps per progress row, at most, over every probe. */
        static constexpr size_t RECORDED = 64;
        /** @brief By probe, the monitored values the run record keeps: the first RECORDED, in value_names() order. */
        std::vector<std::pair<std::string, std::vector<std::pair<std::string, Dimension>>>> recorded_columns() const;
        /** @brief The latest of them, of each probe that has written (rank 0 when distributed). */
        std::vector<MonitorValues> recorded() const;

        /** @brief The outputs as the setup banner lists them, one per probe. */
        std::vector<OutputSummary> summary() const;
        /**
         * @brief The case view's blocks of the probes on geometries of their own (not regions, which the
         *        view has already): their points, polylines or polygons, on rank 0 (empty elsewhere).
         */
        std::vector<case_view::Block> view_blocks() const;
        std::vector<std::string> files() const;
        /**
         * @brief Rank 0 adds the run block of a run starting at step to the files written so
         *        far: csv_line to every CSV file, which marks where the run joins them; to HDF5
         *        files, the block as the root attribute and the run in mallard_runs (the row it
         *        starts at). VTP, PVD and VTKHDF files carry it as they are written.
         */
        void annotate(const std::string & csv_line, uint64_t step);

        enum class Sampling { CELL, POINT };
        enum class Reduction { INTEGRAL, MEAN, FAVRE, MIN, MAX, RMS, MOMENT };

        /** @brief Columns of the values filled on the host with a cell field's value in each sample's cell. */
        using CellColumns = std::vector<std::pair<uint32_t, const Data *>>;

        /** @brief Where a located sample is read: its cell (global id) and the cell's centroid. */
        struct Location {
            uint64_t cell = 0;
            probe::Point centroid{};
        };

        /** @brief How point values are evaluated (before init): the face reconstruction's, or linear least squares. */
        void set_reconstruction(const FaceReconstruction * r);
        /** @brief The halo C0 projections exchange through, in distributed runs (before init); nccl: with NCCL. */
        void set_distribution(const Distribution * d, bool nccl) {
            distribution_c0 = d;
            nccl_c0 = nccl;
        }
        /** @brief The C0 projection of codes on the device (continuity = "C0"), and of a set of samples. */
        struct Projection;
        struct C0Samples;
        /** @brief The cell fields that regions defined by the solution read (before init). */
        void set_cell_fields(const region::CellFields & f) { cell_fields = f; }
        /** @brief Wall seconds spent placing regions defined by the solution, so far, and whether any probe has one. */
        double region_seconds() const { return m_region_seconds; }
        bool any_solution() const;

        /** @brief This rank's share of a set of samples, and their values on the device. */
        struct Samples {
            uint64_t n_global = 0;
            bool distributed = false;               // samples split over the ranks (else each holds them all)
            std::vector<uint64_t> ids;              // global index of each local sample
            std::vector<uint64_t> gathered_row;     // rank 0: row in the gathered values of each global sample
            Kokkos::View<uint32_t *> cells;
            Kokkos::View<const uint32_t> count;     // moving regions: the samples are the first count() of cells
            std::vector<uint32_t> host_cells;
            // Samples of surfaces (and 2D curves): their unit normals; samples
            // on boundary faces: the face and its normal distance from the
            // cell centroid (empty otherwise)
            Kokkos::View<rtype *[N_DIM]> normals;
            Kokkos::View<uint32_t *> faces;
            Kokkos::View<rtype *> distance;
            bool located = false;                   // by locate: points of the geometry
            Kokkos::View<uint32_t *> inside;        // local samples inside their cell (point values)
            Kokkos::View<uint32_t *> inside_cells;
            Kokkos::View<rtype *[N_DIM]> inside_offsets;  // from the cell centroid
            Kokkos::View<rtype *[N_CONSERVATIVE]> inside_W;
            Kokkos::View<uint32_t *> unique_cells;  // cells of the inside samples, once each
            Kokkos::View<const uint32_t> unique_count;  // isosurfaces cut on the device: the first count() of them
            // C0 projections of mass fractions: per unique cell its first sample (and the end), and the samples'
            // mass fractions from ScalarPointValues
            Kokkos::View<uint32_t *> unique_first;
            Kokkos::View<rtype **, Kokkos::LayoutRight> species_points;
            Kokkos::View<rtype *[N_CONSERVATIVE]> W;
            // Gradients of W at the samples from the polynomials' derivatives (polynomial_gradients): of the
            // inside samples where the reconstruction has them (inside_exact), then of every sample, the cell's
            // least-squares gradient where not (exact 0), the last slot of exact ones that of p / rho; and
            // axisymmetric runs' radius of each sample
            bool polynomial_gradients = false;
            Kokkos::View<rtype *[N_CONSERVATIVE][N_DIM]> inside_dW, dW;
            Kokkos::View<uint8_t *> inside_exact, exact;
            Kokkos::View<rtype *> radius;
            Kokkos::View<rtype **, Kokkos::LayoutRight> values;  // (local sample, variable)
            std::shared_ptr<C0Samples> c0;  // continuity = "C0": the values are the C0 projection's at the samples
            // Staged probes: values of each record slot, (slot, local sample * variables)
            Kokkos::View<rtype **, Kokkos::LayoutRight, Kokkos::SharedHostPinnedSpace> staging;

            /**
             * @brief Locate points (the same on every rank) in the owned cells, with locator if given; in_cell: whether
             *        a cell contains each point (collective).
             */
            void locate(const Mesh & mesh, const std::vector<probe::Point> & points, uint32_t n_variables,
                        const std::vector<probe::Point> & point_normals = {}, const PointLocator * locator = nullptr,
                        std::vector<uint8_t> * in_cell = nullptr);
            /** @brief Points of known cells, all with the normal n (if given). */
            void in_cells(const Mesh & mesh, const probe::CellPoints & set, const std::vector<probe::Point> & n,
                          uint32_t n_variables);
            void set_normals(const std::vector<probe::Point> & n);
            /** @brief Owned cells as samples, numbered in global cell order. */
            void select(const Mesh & mesh, const std::vector<uint32_t> & owned_cells, uint32_t n_variables);
            /** @brief The faces of a face set, sampled on their cell side. */
            void on_faces(const Mesh & mesh, const probe::FaceSet & set, uint32_t n_variables);
            /**
             * @brief Local sample i becomes the samples at points[first[i]] to points[first[i + 1]] in its cell,
             *        with its face and normal: n_global in all, rank 0's row of each in row.
             */
            void expand(const Mesh & mesh, const std::vector<size_t> & first, const std::vector<probe::Point> & points,
                        uint64_t n_global, std::vector<uint64_t> row, uint32_t n_variables);
            void evaluate(Sampling sampling, Kokkos::View<int32_t *> codes, const ProbeFields & fields,
                          const ProbeReference & reference, bool gradients, bool diffusive = false);
            /**
             * @brief Rank 0: the values of every sample in global order, (sample, variable); empty elsewhere. From
             *        values, or a record slot's staged values.
             */
            void gather(std::vector<double> & out, const CellColumns & columns = {}, const rtype * staged = nullptr) const;
            void allocate_staging(uint64_t n_records, size_t n_rows);
            /** @brief gather's cell columns into values: each sample's cell's value of the column's device field. */
            void fill_columns(const std::vector<std::pair<uint32_t, Statistics::DeviceColumn>> & columns) const;
            /** @brief Copies values into record slot (*seq - 1) % n_records of staging. */
            void copy_to_staging(const uint64_t * seq) const;
            const rtype * staged(uint64_t slot) const { return staging.data() + slot * staging.extent(1); }
            /** @brief The local samples: those of host_cells when counted on the device, else all of cells. */
            size_t rows() const { return count.is_allocated() ? host_cells.size() : cells.extent(0); }
            /**
             * @brief Rows of width values per local sample, from rank 0's rows in global sample order (or each
             *        rank's, undistributed; collective).
             */
            std::vector<double> scatter(const std::vector<double> & global, size_t width) const;
            /** @brief Rank 0: the location of every located sample in global order (collective); empty elsewhere. */
            std::vector<Location> locations(const Mesh & mesh) const;

            private:
                // Reused across writes: fresh pages for every write cost page faults
                mutable PinnedMirrors pinned;
                mutable Kokkos::View<rtype **, Kokkos::LayoutRight>::host_mirror_type host_values;
                /** @brief Rank 0's row of each global sample, from the samples' ids. */
                void order(const Mesh & mesh);
        };

    private:
        /**
         * @brief Drop the samples of g outside the mesh, with a warning, and
         *        return what was dropped as JSON ("" if none); throws if g is
         *        point or points probes with any outside, or nothing is left.
         */
        static std::string clip_to_mesh(probe::Geometry & g, const Mesh & mesh, const std::string & key, size_t line);
        /**
         * @brief The values of codes at points[s] of the polynomial of cells[s], averaged over each group of
         *        projection (sample s in slot slots(s)): rows of one value per code (collective).
         */
        static std::vector<double> project(const Mesh & mesh, const NodeProjection & projection,
                                           const std::vector<uint32_t> & cells, const Kokkos::View<uint32_t *> & slots,
                                           const std::vector<std::array<double, 3>> & points,
                                           const Kokkos::View<int32_t *> & codes, bool gradients,
                                           const ProbeFields & fields, const ProbeReference & reference);
        struct NodeOutput;
        std::shared_ptr<NodeOutput> node_output;
        std::shared_ptr<const PointLocator> point_locator;  // of the moving probes, built for the first
        bool point_species_wanted = false;

        struct Probe {
            std::string name;
            std::string file;
            std::string reductions_file;
            uint64_t interval = 0;
            rtype time_interval = 0.0;
            uint64_t n_written = 0;
            uint64_t step_last = UINT64_MAX;
            Sampling sampling = Sampling::CELL;
            Format format = Format::CSV;
            bool write_samples = true;
            std::vector<Reduction> reductions;
            std::vector<std::string> variables;  // written
            std::vector<std::string> value_kinds; // snapshot_block::value of each written variable
            snapshot_block::Reconstruction reconstruction;  // of the point values
            std::string continuity;                          // "C0": the samples read the C0 projection
            std::vector<Location> locations;     // rank 0: of each located sample (node), in sample order
            std::string clipped;                 // JSON of the samples dropped outside the mesh, or empty
            std::string measures;                // filled regions: JSON of their own measures and in the domain
            /** @brief The probe sampling block: method, variables, and where each located sample is read. */
            std::string sampling_json() const;
            uint32_t rho_column = 0;             // of RHO among the evaluated variables (favre)
            Kokkos::View<int32_t *> codes;       // evaluated: the written ones, then RHO if favre needs it
            bool gradients = false;              // some variable needs velocity or temperature gradients
            bool transport = false;              // some variable needs the viscosity or conductivity
            bool diffusive = false;              // some variable is a diffusive flux
            std::array<double, 3> moment_center = {0.0, 0.0, 0.0};
            // moment: the vectors whose every component is a variable, and those components' columns
            std::vector<std::pair<std::string, std::array<uint32_t, N_DIM>>> moment_vectors;
            bool average = false;                // writes the time averages of its samples
            // Averages: total weight, time of the last sample, samples, and (rank 0) the means of the
            // gathered node and quadrature values; kept per cell (cell_means), for the cells covered so far
            // (mean_cells, sorted): moving regions, the means of f V q and of f V; isosurfaces, the means of
            // the sums of w q and of w over each cell's quadrature points
            double average_weight = 0.0, average_t_last = 0.0;
            uint64_t average_samples = 0;
            std::vector<double> mean_nodes, mean_quadrature, mean_weights;
            std::vector<uint64_t> mean_cells;
            std::vector<std::vector<uint32_t>> products;  // average_products: columns of each
            std::vector<double> mean_products;            // (mean_cells, product)
            ProbeReference reference;
            probe::Geometry geometry;  // regions: no nodes; quadrature weights f V of the cells covered, by global cell
            bool from_region = false;
            bool resampled = false;  // a surface region on an n_points grid
            bool snapshot = false;   // of a [[write_data]] entry
            bool internal = false;   // read by the run (triggers), never written or listed
            bool staged = false;     // evaluated in the step graph
            CellColumns cell_columns;
            // Staged: the device columns of cell_columns' fields
            std::vector<std::pair<uint32_t, Statistics::DeviceColumn>> device_columns;
            /** @brief A staged probe's reductions on the device, of its local samples (see reduce_staged). */
            struct DeviceReduction {
                Kokkos::View<ProbeTerm *> terms;
                Kokkos::View<ProbeOutput *> outputs;
                Kokkos::View<double *> weights;                     // of the reduced samples; empty: 1
                Kokkos::View<const uint32_t> count;                 // moving regions: the first count() are reduced
                Kokkos::View<uint32_t *> points;                    // isosurfaces per cell: points of each row's cell
                Kokkos::View<double *[3]> positions;                // moments: of the reduced samples, from the center
                Kokkos::View<double **, Kokkos::LayoutRight> values;  // (sample, term)
                ExactSums sums;
                Kokkos::View<double *> lo, hi;                      // extrema of each variable
                Kokkos::View<int64_t *> point;                      // one-point probes: its values' bits
                // Averaging probes: the means of the local nodes and quadrature points, the host's as of resume_staged
                Kokkos::View<double **, Kokkos::LayoutRight> mean_nodes, mean_quadrature;
                // Averaging moving regions and isosurfaces (cell_means), per owned cell: mean_quadrature the means
                // of w q (moving regions: w = f V), with the means of w and whether the averages hold the cell (the
                // host's mean_cells); and each one's covered sample (-1: none), and the cells held (the first
                // held_count()) with their weights and mean values, reduced
                Kokkos::View<double *> mean_weights;
                Kokkos::View<uint32_t *> held;
                Kokkos::View<int32_t *> sample_of;
                Kokkos::View<uint32_t *> held_cells;
                Kokkos::View<uint32_t> held_count;
                Kokkos::View<double **, Kokkos::LayoutRight> held_values;
                // Averaging isosurfaces, of each crossed cell: its sums of w and of w q over its points (cell_sums),
                // and how many it has
                Kokkos::View<double *> crossed_weights;
                Kokkos::View<double **, Kokkos::LayoutRight> crossed_sums;
                Kokkos::View<uint32_t *> crossed_points;
                bool means_current = false;
                bool summed = false;                                // some value is of the sums
                bool use_nccl = false;
            };
            std::shared_ptr<DeviceReduction> device_reduction;
            // Reduced on the device for its writes (reduces_on_device): last of each record slot, instead of the
            // samples' values; reduced_for_triggers: reduce_staged writes them where the triggers read theirs
            Kokkos::View<double **, Kokkos::LayoutRight, Kokkos::SharedHostPinnedSpace> staged_reductions;
            bool reduced_for_triggers = false;
            Samples nodes;
            Samples quadrature;  // curves with reductions; regions: the cells they cover
            uint32_t lagrange_degree = 0;  // snapshots of surfaces and curves: elements as Lagrange cells (0: one sample each)
            std::shared_ptr<std::ofstream> out, out_reductions;
            std::unique_ptr<ProbeSpectra> spectra;
            std::shared_ptr<std::ofstream> out_spectra, out_reduction_spectra;
            struct SeriesEntry {
                double t = 0.0;
                int64_t step = -1;  // -1 where an older .pvd records none
                std::string file;
            };
            std::vector<SeriesEntry> series;  // vtp: the snapshots of the .pvd
            uint64_t vtkhdf_steps = 0;                           // vtkhdf: snapshots in the file
            std::vector<vtkhdf_series::Step> index_steps;        // vtkhdf snapshots: those the series file indexes
            std::string last_file;                               // vtp, vtkhdf: the file written last
            bool point_value = false;   // one sample, evaluated at every write: its values are monitored
            std::vector<double> last;   // the latest reductions, then the point's values (rank 0, or every rank undistributed)
            uint64_t step_last_value = NO_VALUE;           // of the latest values, on every rank
            std::vector<std::pair<std::string, Dimension>> monitored;  // what last holds, with its dimensions
            uint64_t last_step = 0;
            double last_t = 0.0;
            double measure = 0.0;      // of the samples, at the latest reduction
            std::vector<double> gathered_nodes, gathered_quad;  // of the latest write, reused
            std::shared_ptr<region::Region> copy;  // copies = "each": the copy it covers
            /**
             * @brief A moving filled region: its fractions, the measures of the owned cells, and at each move the
             *        owned cells it covers (f V > 0, the first count() of covered) with their f V; staged, the
             *        first (at most capacity) of those of each record slot.
             */
            struct Motion {
                const Mesh * mesh = nullptr;
                std::shared_ptr<const region::MovingFractions> fractions;
                Kokkos::View<double *> volumes;
                Kokkos::View<uint32_t *> covered;
                Kokkos::View<double *> weights;
                PinnedMirrors pinned;
                Kokkos::View<uint32_t *>::host_mirror_type h_covered;
                Kokkos::View<double *>::host_mirror_type h_weights;
                Kokkos::View<uint32_t> count;
                Kokkos::View<uint32_t **, Kokkos::LayoutRight, Kokkos::SharedHostPinnedSpace> staged_cells;
                Kokkos::View<double **, Kokkos::LayoutRight, Kokkos::SharedHostPinnedSpace> staged_weights;
                Kokkos::View<uint32_t *, Kokkos::SharedHostPinnedSpace> staged_count;
                uint32_t capacity = 0;        // staged cells of each record slot
                uint64_t n_cells = 0;         // of the mesh, which its averages are kept per
                std::vector<uint64_t> cells;  // rank 0: the global cell of each gathered sample
                bool distributed = false;
            };
            std::shared_ptr<Motion> motion;
            bool solution = false;  // its region follows the solution (ProbeFields::W must be current)
            /**
             * @brief An isosurface (or another surface or curve of the solution), or a surface, curve or points that
             *        move: extracted at each write, from the solution's levels or where the motion puts it.
             */
            struct Isosurface {
                const Mesh * mesh = nullptr;
                std::shared_ptr<region::Region> region;
                std::shared_ptr<region::CrossedLevels> levels;   // null for a moving region
                std::shared_ptr<region::Extraction> extraction;  // of region on mesh, with levels
                uint32_t n_evaluated = 0;
                bool per_cell = false;
                uint64_t n_cells = 0;              // of the mesh, which its averages are kept per
                std::vector<uint64_t> quad_cells;  // rank 0: the global cell of each gathered quadrature point
                // Staged (per_cell): the cells its levels are selected in, sampled on the device, and of each record
                // slot the first (at most capacity) of them, with their levels; and rank 0's values of the samples
                // extracted from a slot, in sample order
                Samples crossed;
                Kokkos::View<uint32_t **, Kokkos::LayoutRight, Kokkos::SharedHostPinnedSpace> staged_cells;
                Kokkos::View<double **, Kokkos::LayoutRight, Kokkos::SharedHostPinnedSpace> staged_levels;
                Kokkos::View<uint32_t *, Kokkos::SharedHostPinnedSpace> staged_count;
                uint32_t capacity = 0;
                std::vector<double> gathered;
                // Staged, and cut on the device (not per_cell, cuts_on_device): its quadrature points, cut and sampled on
                // the device in the crossed cells, and the number of each record slot; per_cell and reduced on the
                // device, the cut gives only its cells' weights
                std::shared_ptr<region::LevelCut> cut;
                Samples points;
                Kokkos::View<uint32_t *, Kokkos::SharedHostPinnedSpace> staged_points;
            };
            std::shared_ptr<Isosurface> isosurface;
            /**
             * @brief Points or curves that move (geometry.placement): where they are at t = 0, located anew where they
             *        are at each write; samples outside the mesh then are NaN and left out of the reductions.
             */
            struct Track {
                const Mesh * mesh = nullptr;
                std::shared_ptr<const PointLocator> locator;
                probe::Geometry start;
                uint32_t n_evaluated = 0;
                bool quadrature = false;  // its quadrature points are located too (reductions of curves)
                std::vector<uint8_t> nodes_inside, quadrature_inside;  // where it was last located
            };
            std::shared_ptr<Track> track;
            /** @brief Moves the samples of a track where they are at t and locates them (collective). */
            void track_to(double t);
            /**
             * @brief A moving region at time t: its samples, the owned cells it covers, and (rank 0) their
             *        weights f V in global cell order (collective).
             */
            void move(double t);
            /** @brief The number of owned cells a moving region covers at t, selected into the first of covered. */
            uint32_t cover(double t) const;
            /** @brief As move, from what the step graph staged in record slot `slot` (collective). */
            void moved(uint64_t slot);
            /** @brief Enqueues the moving region's fractions and covered cells at the device's time. */
            void select_covered(const Kokkos::View<const rtype> & time) const;
            /** @brief Copies the covered cells into record slot (*seq - 1) % n_records of the motion's staging. */
            void stage_covered(const uint64_t * seq) const;
            /** @brief The samples and (rank 0) weights of the n local covered cells, with their f V (collective). */
            void order_covered(uint32_t n, const uint32_t * cells, const double * weights);
            /** @brief The isosurface where the solution or its motion puts it at time t, and its samples (collective). */
            void extract(double t);
            /**
             * @brief continuity = "C0": an isosurface or cut plane of a snapshot, cut from the C0 projection of the
             *        reconstruction; its point fields at the welded vertices, its cell fields per element.
             */
            struct Continuous {
                std::shared_ptr<node_projection::Layout> layout;
                uint32_t degree = 1;                    // of the projected field: the reconstruction's polynomials'
                Kokkos::View<int32_t *> codes;          // the isosurface's field (a plane: unused), then point_variables'
                std::vector<uint32_t> point_variables;  // the variables written as point data
                std::vector<uint8_t> is_point;          // per variable
                bool gradients = false;                 // a code reads the gradients at the nodes
                bool plane = false;
                std::array<double, 3> x{}, n{};         // a cut plane's point and normal
                bool bounded = false;
                std::array<double, 3> lo{}, hi{};       // a bounded cut plane's box
                std::shared_ptr<const region::Region> surface;  // or a region's surface: its carrier's distance
                uint32_t carrier = 0;
                bool zone = false;                      // or boundary zones: the faces' boundary states averaged
                double value = 0.0;                     // an isosurface's level
                const Mesh * mesh = nullptr;
                std::string summary;
                // Rank 0: per welded vertex, the point variables' values and the unit normals
                std::vector<double> point_values, point_normals;
            };
            std::shared_ptr<Continuous> continuous;
            /** @brief Cuts the C0 surface of the current solution and selects its samples (collective). */
            void extract_continuous(const ProbeFields & fields);
            /** @brief Rank 0, boundary zones: the vertices shared by their faces (2D: by their segments), and NORMAL. */
            void weld_zone();
            /** @brief Rank 0, boundary zones: each vertex's point variables, the mean over its faces' of values. */
            void average_zone(const std::vector<double> & values);
            /** @brief Rank 0: the C0 surface's point data, its point variables then NORMAL. */
            std::vector<probe::GeometryArray> continuous_point_arrays() const;
            /** @brief As extract, from the levels and values the step graph staged in record slot `slot` (collective). */
            void extracted(uint64_t slot);
            /** @brief Copies the crossed cells and their levels into record slot (*seq - 1) % n_records. */
            void stage_crossed(const uint64_t * seq) const;
            /** @brief The cut's quadrature points as samples: their offsets from their cells' centroids, and normals. */
            void sample_cut() const;
            /** @brief Whether its time averages are kept per cell: a moving region's or an isosurface's. */
            bool cell_means() const { return average && (motion || isosurface); }
            /** @brief The cells its time averages may cover (cell_means): those of the mesh. */
            uint64_t n_mean_cells() const { return motion ? motion->n_cells : isosurface ? isosurface->n_cells : 0; }
            /**
             * @brief Rank 0 of time averages kept per cell: the weights and values of the cells, mean w q /
             *        mean w (moving regions: w = f V; isosurfaces: the sums over each cell's quadrature points).
             */
            void mean_fields(std::vector<double> & quad);
            /**
             * @brief Rank 0 of time averages kept per cell: the cells its latest samples cover (sorted), with
             *        their sums of w q and of w (isosurfaces: over each cell's points, exact and rounded once).
             */
            void cell_sums(const std::vector<double> & quad, std::vector<uint64_t> & cells, std::vector<double> & sums,
                           std::vector<double> & weights) const;
            /** @brief Rank 0 of time averages kept per cell: the sums of w times each of products over cell_sums' cells. */
            std::vector<double> product_sums(const std::vector<double> & quad, const std::vector<uint64_t> & cells) const;

            bool due(uint64_t step, rtype t) const;
            /** @brief With a time interval: due once t is at least this. */
            rtype due_time() const;
            rtype time_tol() const { return precision_tol<rtype>(1e-9, 1e-5) * time_interval; }
            bool due_or_forced(uint64_t step, rtype t, bool force) const {
                return due(step, t) || (force && snapshot && step != step_last);
            }
            uint64_t n_evaluated() const { return codes.extent(0); }
            bool samples_nodes() const;
            bool samples_quadrature() const;
            /** @brief Whether its writes need only last (no samples, averages, spectra or moving samples): staged,
             *         its reductions are those of the device, and its samples' values stay there. */
            bool reduces_on_device() const;
            /**
             * @brief Evaluates and gathers what a write needs (collective): rank 0 gets node and quadrature values.
             *        With a record slot, the slot's staged values instead.
             */
            void sample(const ProbeFields * fields, std::vector<double> & nodes, std::vector<double> & quad,
                        int64_t slot = -1);
            void write_hdf5(uint64_t step, rtype t, const std::vector<double> & values) const;
            /** @brief Format::PLANES: one plane file of the written variables, numbered by output time (or step). */
            void write_plane(uint64_t step, rtype t, const std::vector<double> & values) const;
            /** @brief The snapshot block entry of written variable v (no units). */
            snapshot_block::Field field_of(size_t v) const {
                snapshot_block::Field f;
                f.name = variables[v];
                f.value = value_kinds[v];
                return f;
            }
            /** @brief The snapshot block of the samples at (step, t), written now for reason. */
            snapshot_block::Block snapshot_of(uint64_t step, rtype t, const std::string & reason,
                                              uint64_t sampled_every) const;
            void write_vtp(const snapshot_block::Block & block, const std::vector<double> & values);
            void write_vtkhdf(const snapshot_block::Block & block, const std::vector<double> & values);
            bool vtkhdf_run_written = false;  // this run's block is in the vtkhdf file
            bool vtkhdf_mesh_checked = false;  // a boundary snapshot's mesh file is written, or compared
            bool vtkhdf_mesh_linked = false;   // the snapshots link to the fixed geometry of the mesh file
            std::string vtkhdf_mesh_written;  // the mesh file, by the last write_vtkhdf that wrote it
            /** @brief The terms its reductions sum (the weight first), and its reduced values as reduction_names(). */
            void reduction_plan(std::vector<ProbeTerm> & terms, std::vector<ProbeOutput> & outputs) const;
            /** @brief Into last and measure: the reductions of the samples, by reduction then variable. */
            void reduce(const std::vector<double> & nodes, const std::vector<double> & quad);
            std::vector<double> reduction_terms;  // reused across writes
            /** @brief Names of the reduced values in last: <REDUCTION>_<variable>, MOMENT_<vector>_<axis>. */
            std::vector<std::string> reduction_names() const;
            /** @brief Writes a row of the reductions in last. */
            void write_reductions(uint64_t step, rtype t) const;
            void write_spectra(uint64_t step, rtype t);
        };
        /** @brief The probes of [[probes]]; with a null mesh, read and checked only. */
        void add_entries(const Input & input, const Mesh * mesh, region::Regions & regions,
                         const std::vector<std::string> & species_names, bool resume, bool viscous,
                         const std::vector<Data> * cell_data);
        /**
         * @brief copy: with copies = "each", the index of the region's copy the probe covers (-1: all); internal:
         *        a probe the run reads but does not write (see add_internal).
         */
        void add(const Input & input, const Mesh * mesh, region::Regions & regions,
                 const std::vector<std::string> & species_names, bool resume, bool viscous, const Input & entry,
                 const Snapshot * snapshot, const std::vector<Data> * cell_data, int32_t copy = -1,
                 bool internal = false);
        /** @brief A snapshot's samples of a region of lower dimension: one at each element's center. */
        static void select_snapshot_elements(Probe & p, const Mesh & mesh, const region::Region & r, uint32_t n_variables);
        static void select_snapshot_elements(Probe & p, const Mesh & mesh, const region::Elements & e, int dimension,
                                             const std::string & summary, uint32_t n_variables,
                                             const std::vector<double> * vertex_values = nullptr);
        /** @brief Rank 0: welds a C0 surface's gathered vertices (corners: rows of width, x then values). */
        static void weld(Probe & p, const std::vector<double> & corners, const std::vector<size_t> & first,
                         const std::vector<uint64_t> & order, size_t width);
        /**
         * @brief A snapshot's elements, one sample each, as Lagrange cells of degree p.lagrange_degree: triangles
         *        and quadrilaterals (other polygons as triangles from their first vertex), curves in 2D, sampled at
         *        their nodes in the element's cell (collective).
         */
        static void lagrange_elements(Probe & p, const Mesh & mesh);
        /**
         * @brief A filled region probe's samples: the owned cells with their weight f V.
         */
        static void select_region(Probe & p, const Mesh & mesh, const region::Region & r,
                                  const std::vector<double> & cell_weights, uint32_t n_variables);
        /**
         * @brief A filled region probe's measures: its own and of its part in
         *        the domain, with a warning and p.clipped where part of it is
         *        outside. Collective. quadrature_volume: the part in the domain from a quadrature (rank 0), not f V.
         */
        static void region_measures(Probe & p, const Mesh & mesh, const region::Region & r,
                                    const std::vector<double> & f, const std::string & key,
                                    const double * quadrature_volume = nullptr);
        /** @brief A surface, curve or points region probe's samples: its elements' quadrature points, with normals. */
        static void select_elements(Probe & p, const Mesh & mesh, const region::Region & r, uint32_t n_variables,
                                    bool per_cell);
        static void select_elements(Probe & p, const Mesh & mesh, region::Elements e, int dimension,
                                    const std::string & summary, uint32_t n_variables, bool per_cell);
        /**
         * @brief select_elements' samples, without their device views: their cells and points, with their normals,
         *        and (rank 0) their order, weights and, of isosurfaces, global cells (collective).
         */
        static probe::CellPoints element_samples(Probe & p, const Mesh & mesh, region::Elements e, bool per_cell,
                                                 std::vector<probe::Point> & normals);

        /** @brief Adds probe p's samples to its time averages (collective): sampled with fields, or from a slot. */
        void sample_average(Probe & p, rtype t, const ProbeFields * fields, int64_t slot);
        /** @brief Writes probe p if due (or forced): sampled with fields, or from a record slot's staged values. */
        void write_probe(Probe & p, uint64_t step, rtype t, const ProbeFields * fields, bool force, int64_t slot);

        std::vector<std::unique_ptr<Probe>> probes;
        snapshot_block::Reconstruction reconstruction{"linear_least_squares", 2, {"cell_average"}};
        uint32_t polynomial_degree = 0;  // of the reconstruction's polynomials (TENO), 0 without
        const Distribution * distribution_c0 = nullptr;
        bool nccl_c0 = false;
        /** @brief continuity = "C0" of a probe: its samples read the C0 projection of degree q (collective). */
        void attach_c0(Samples & s, const Mesh & mesh, const std::vector<int32_t> & codes, bool gradients,
                       uint32_t n_species) const;
        std::vector<std::string> statistics_variables;
        uint64_t average_interval = 1;
        rtype average_start = 0.0;
        bool resumed = false;
        bool distributed = false;  // samples split over the ranks, which set up and write together
        region::CellFields cell_fields;
        double m_region_seconds = 0.0;
};

#endif // PROBES_H
