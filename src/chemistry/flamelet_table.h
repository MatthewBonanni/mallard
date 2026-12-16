/**
 * @file flamelet_table.h
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Tabulated chemistry: Mallard's table format (HDF5, written by an
 *        external table generator; specified in docs/design/table_format.md),
 *        the lookup records Mallard packs from a table's fields,
 *        multilinear lookup on the host and in device kernels,
 *        and the flamelet/progress-variable (FPV) map from the
 *        transported mean mixture fraction, its variance and the mean progress
 *        variable to a table point (docs/design/flamelet.md).
 * @version 0.1
 * @date 2026-11-15
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#ifndef FLAMELET_TABLE_H
#define FLAMELET_TABLE_H

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <Kokkos_Core.hpp>

namespace flamelet {

/** @brief A table coordinate in D dimensions: per axis, the lower node of its cell and the fraction t in [0, 1] across it. */
template <uint32_t D>
struct Point {
    uint32_t lo[D] = {};
    double t[D] = {};
};

/**
 * @brief A record of fields on D axes in one memory space, copyable by value into kernels.
 *        Values (float64 or float32; lookups sum in double either way) are
 *        node-major (last axis fastest) with a node's fields
 *        contiguous, so one lookup of several fields reads 2^D short runs.
 *        D is a compile-time constant so that the corner loop unrolls and a
 *        Point stays in registers on GPUs. Results depend only on the query,
 *        never on the backend or the order of evaluation, so lookups are
 *        bitwise reproducible across ranks.
 */
template <uint32_t D, typename Value = double, typename MemorySpace = Kokkos::DefaultExecutionSpace::memory_space>
struct TableView {
    static_assert(D >= 1 && D <= 16, "a lookup reads 2^D nodes");
    static_assert(std::is_same_v<Value, double> || std::is_same_v<Value, float>, "values are float64 or float32");

    uint32_t n_fields = 0;
    uint32_t n_nodes[D] = {};
    uint32_t axis_first[D] = {};  // axis a's nodes at axes(axis_first[a] ...)
    uint64_t stride[D] = {};      // values between neighboring nodes of axis a
    Kokkos::View<const double *, MemorySpace> axes;
    Kokkos::View<const Value *, MemorySpace> values;  // indexed in 64 bits: tables may exceed 2^31 values

    /**
     * @brief The cell of axis a holding x, and the fraction across it; clamped to the axis' ends
     *        (NaN to the first node). Bisection with a trip count set by the axis alone and no
     *        branch on x, so neighboring GPU threads do not diverge.
     */
    KOKKOS_INLINE_FUNCTION void locate_axis(const uint32_t a, const double x, uint32_t & lo, double & t) const {
        const double * v = axes.data() + axis_first[a];
        const uint32_t n = n_nodes[a];
        const double xc = Kokkos::fmin(Kokkos::fmax(x, v[0]), v[n - 1]);
        uint32_t l = 0, len = n - 1;  // the cell, the last l in [0, n - 2] with v[l] <= xc, is in [l, l + len)
        while (len > 1) {
            const uint32_t half = len / 2;
            l = v[l + half] <= xc ? l + half : l;
            len -= half;
        }
        lo = l;
        t = (xc - v[l]) / (v[l + 1] - v[l]);
    }

    /** @brief The table point of the coordinates q[0, D). */
    KOKKOS_INLINE_FUNCTION Point<D> locate(const double * q) const {
        Point<D> p;
        for (uint32_t a = 0; a < D; a++) locate_axis(a, q[a], p.lo[a], p.t[a]);
        return p;
    }

    /** @brief Field f at point p, interpolated multilinearly over the 2^D nodes of its cell. */
    KOKKOS_INLINE_FUNCTION double operator()(const Point<D> & p, const uint32_t f) const {
        double v = 0.0;
        evaluate(p, &f, 1, &v);
        return v;
    }

    /**
     * @brief Fields fields[0, n) at point p into out[0, n), the corner weights computed once: the
     *        2^D corners of p's cell summed in a fixed order (axis 0 slowest).
     */
    KOKKOS_INLINE_FUNCTION void evaluate(const Point<D> & p, const uint32_t * fields, const uint32_t n, double * out) const {
        for (uint32_t i = 0; i < n; i++) out[i] = 0.0;
        uint64_t base = 0;
        for (uint32_t a = 0; a < D; a++) base += p.lo[a] * stride[a];
        constexpr uint32_t n_corners = 1u << D;
        for (uint32_t k = 0; k < n_corners; k++) {
            uint64_t node = base;
            double w = 1.0;
            for (uint32_t a = 0; a < D; a++) {
                const uint32_t up = (k >> (D - 1 - a)) & 1u;
                node += up * stride[a];
                w *= up ? p.t[a] : 1.0 - p.t[a];
            }
            const Value * row = values.data() + node;
            for (uint32_t i = 0; i < n; i++) out[i] += w * static_cast<double>(row[fields[i]]);
        }
    }
};

/** @brief A host record in memory space Space: a copy, or on host backends the record itself. */
template <typename Space = Kokkos::DefaultExecutionSpace::memory_space, uint32_t D, typename Value>
TableView<D, Value, Space> on_device(const TableView<D, Value, Kokkos::HostSpace> & h) {
    if constexpr (std::is_same_v<Space, Kokkos::HostSpace>) {
        return h;
    } else {
        TableView<D, Value, Space> t;
        t.n_fields = h.n_fields;
        for (uint32_t a = 0; a < D; a++) {
            t.n_nodes[a] = h.n_nodes[a];
            t.axis_first[a] = h.axis_first[a];
            t.stride[a] = h.stride[a];
        }
        Kokkos::View<double *, Space> axes("flamelet_axes", h.axes.size());
        Kokkos::View<Value *, Space> values("flamelet_values", h.values.size());
        Kokkos::deep_copy(axes, h.axes);
        Kokkos::deep_copy(values, h.values);
        t.axes = axes;
        t.values = values;
        return t;
    }
}

/**
 * @brief A record of fields on D axes whose precision, float64 or float32, is chosen when it is
 *        packed: lookups branch on it uniformly across a launch. Copyable by value into kernels.
 */
template <uint32_t D, typename MemorySpace = Kokkos::DefaultExecutionSpace::memory_space>
struct RecordView {
    TableView<D, double, MemorySpace> f64;
    TableView<D, float, MemorySpace> f32;
    bool single = false;  // the values are f32's

    KOKKOS_INLINE_FUNCTION bool active() const { return (single ? f32.values.extent(0) : f64.values.extent(0)) > 0; }

    KOKKOS_INLINE_FUNCTION void locate_axis(const uint32_t a, const double x, uint32_t & lo, double & t) const {
        if (single) f32.locate_axis(a, x, lo, t);
        else f64.locate_axis(a, x, lo, t);
    }

    KOKKOS_INLINE_FUNCTION double operator()(const Point<D> & p, const uint32_t f) const {
        return single ? f32(p, f) : f64(p, f);
    }

    KOKKOS_INLINE_FUNCTION void evaluate(const Point<D> & p, const uint32_t * fields, const uint32_t n, double * out) const {
        if (single) f32.evaluate(p, fields, n, out);
        else f64.evaluate(p, fields, n, out);
    }
};

/** @brief A host record of either precision in memory space Space, as on_device() of its view. */
template <typename Space = Kokkos::DefaultExecutionSpace::memory_space, uint32_t D>
RecordView<D, Space> on_device(const RecordView<D, Kokkos::HostSpace> & h) {
    RecordView<D, Space> r;
    r.single = h.single;
    if (h.single) r.f32 = on_device<Space>(h.f32);
    else r.f64 = on_device<Space>(h.f64);
    return r;
}

/** @brief Normalized variance of Z, Zvar / (Z (1 - Z)), clamped to [0, 1] (0 where Z (1 - Z) vanishes). */
KOKKOS_INLINE_FUNCTION double normalized_variance(const double Z, const double Zvar) {
    const double m = Z * (1.0 - Z);
    if (!(m > 1e-12)) return 0.0;
    const double s = Zvar / m;
    return s < 0.0 ? 0.0 : (s > 1.0 ? 1.0 : s);
}

/** @brief x normalized between the bounds lo and hi of a bounds axis, (x - lo) / (hi - lo); 0 where they coincide. */
KOKKOS_INLINE_FUNCTION double between_bounds(const double x, const double lo, const double hi) {
    const double span = hi - lo;
    return span > 0.0 ? (x - lo) / span : 0.0;
}

/** @brief The point p on its first E axes. */
template <uint32_t E, uint32_t D>
KOKKOS_INLINE_FUNCTION Point<E> leading(const Point<D> & p) {
    static_assert(E <= D, "a point on fewer axes");
    Point<E> q;
    for (uint32_t a = 0; a < E; a++) {
        q.lo[a] = p.lo[a];
        q.t[a] = p.t[a];
    }
    return q;
}

/** @brief The bounds Q_MIN and Q_MAX (fields 0 and 1 of a record) at the point p of the record's axes. */
template <typename Record, uint32_t D>
KOKKOS_INLINE_FUNCTION void evaluate_bounds(const Record & record, const Point<D> & p, double & lo, double & hi) {
    const uint32_t fields[2] = {0, 1};
    double v[2];
    record.evaluate(p, fields, 2, v);
    lo = v[0];
    hi = v[1];
}

/**
 * @brief The FPV map (axes Z, SZ = Zvar / (Z (1 - Z)) and LAMBDA, the mean progress
 *        variable normalized between its bounds C_MIN and C_MAX at that (Z, SZ)), on
 *        a record of the fields a caller packed (on the three axes) and the record of
 *        the bounds (on Z and SZ), each a TableView or a RecordView. Plain aggregate,
 *        captured by value in kernels.
 */
template <typename Record3, typename Record2>
struct FPVMap {
    Record3 table;
    Record2 bounds;  // C_MIN, C_MAX on (Z, SZ)

    /** @brief The bounds C_MIN and C_MAX of the progress variable at the (Z, SZ) of point p. */
    KOKKOS_INLINE_FUNCTION void progress_bounds(const Point<3> & p, double & C_min, double & C_max) const {
        evaluate_bounds(bounds, leading<2>(p), C_min, C_max);
    }

    /**
     * @brief The table point of a mean mixture fraction Z, its variance Zvar
     *        and the mean progress variable C: LAMBDA = (C - C_MIN) / (C_MAX - C_MIN),
     *        clamped to the axis (0 where the bounds coincide).
     */
    KOKKOS_INLINE_FUNCTION Point<3> locate(const double Z, const double Zvar, const double C) const {
        Point<3> p;
        table.locate_axis(0, Z, p.lo[0], p.t[0]);
        table.locate_axis(1, normalized_variance(Z, Zvar), p.lo[1], p.t[1]);
        double C_min, C_max;
        progress_bounds(p, C_min, C_max);
        table.locate_axis(2, between_bounds(C, C_min, C_max), p.lo[2], p.t[2]);
        return p;
    }
};

/**
 * @brief The FPV map of a table with heat loss (axes Z, SZ, H_NORM and LAMBDA): H_NORM is the
 *        mean enthalpy H normalized between its bounds H_MIN and H_MAX at (Z, SZ), then LAMBDA the
 *        mean progress variable between its bounds C_MIN and C_MAX at (Z, SZ, H_NORM). On a record
 *        of the fields a caller packed (on the four axes) and the records of the bounds, each a
 *        TableView or a RecordView. Plain aggregate, captured by value in kernels.
 */
template <typename Record4, typename Record2, typename Record3>
struct HeatLossMap {
    Record4 table;
    Record2 enthalpy;  // H_MIN, H_MAX on (Z, SZ)
    Record3 progress;  // C_MIN, C_MAX on (Z, SZ, H_NORM)

    /** @brief The bounds H_MIN and H_MAX of the enthalpy at the (Z, SZ) of point p. */
    KOKKOS_INLINE_FUNCTION void enthalpy_bounds(const Point<4> & p, double & H_min, double & H_max) const {
        evaluate_bounds(enthalpy, leading<2>(p), H_min, H_max);
    }

    /** @brief The bounds C_MIN and C_MAX of the progress variable at the (Z, SZ, H_NORM) of point p. */
    KOKKOS_INLINE_FUNCTION void progress_bounds(const Point<4> & p, double & C_min, double & C_max) const {
        evaluate_bounds(progress, leading<3>(p), C_min, C_max);
    }

    /**
     * @brief The table point of a mean mixture fraction Z, its variance Zvar, the mean enthalpy H
     *        (J/kg) and the mean progress variable C: H_NORM = (H - H_MIN) / (H_MAX - H_MIN), then
     *        LAMBDA = (C - C_MIN) / (C_MAX - C_MIN) at that H_NORM, each clamped to its axis (0
     *        where its bounds coincide).
     */
    KOKKOS_INLINE_FUNCTION Point<4> locate(const double Z, const double Zvar, const double H, const double C) const {
        Point<4> p;
        table.locate_axis(0, Z, p.lo[0], p.t[0]);
        table.locate_axis(1, normalized_variance(Z, Zvar), p.lo[1], p.t[1]);
        double lo, hi;
        enthalpy_bounds(p, lo, hi);
        table.locate_axis(2, between_bounds(H, lo, hi), p.lo[2], p.t[2]);
        progress_bounds(p, lo, hi);
        table.locate_axis(3, between_bounds(C, lo, hi), p.lo[3], p.t[3]);
        return p;
    }
};

/** @brief The FPV map on records of one precision. */
template <typename Value = double, typename MemorySpace = Kokkos::DefaultExecutionSpace::memory_space>
using FPV = FPVMap<TableView<3, Value, MemorySpace>, TableView<2, Value, MemorySpace>>;

/** @brief The FPV map on records each of its own precision. */
template <typename MemorySpace = Kokkos::DefaultExecutionSpace::memory_space>
using FPVRecords = FPVMap<RecordView<3, MemorySpace>, RecordView<2, MemorySpace>>;

/** @brief The FPV map of a heat-loss table on records of one precision. */
template <typename Value = double, typename MemorySpace = Kokkos::DefaultExecutionSpace::memory_space>
using HeatLoss =
    HeatLossMap<TableView<4, Value, MemorySpace>, TableView<2, Value, MemorySpace>, TableView<3, Value, MemorySpace>>;

/**
 * @brief A table read from an HDF5 file (docs/design/table_format.md): the
 *        model and thermodynamics tags, species and pressure as attributes,
 *        the axes' nodes, the fields Mallard reads (each on its own subset of
 *        the axes, float64 or float32, with its units), model data and
 *        provenance. Lookups run on records packed from named fields.
 */
class Table {
    public:
        /**
         * @brief An axis: a control variable's name, its nodes (strictly increasing), units, the
         *        quantity the solver enters it with, and the transform from that quantity
         *        ("identity", "normalized-variance" of the axis `of`, "bounds", "log").
         */
        struct Axis {
            std::string name;
            std::vector<double> nodes;
            std::string units = "1";
            std::string quantity;
            std::string transform;
            std::string of;
        };

        /** @brief A stored quantity: its name, units, axes and values (C order over its axes), float64 or float32. */
        struct Field {
            std::string name;
            std::string units;
            std::vector<std::string> axes;  // a subset of the table's, in the table's order
            std::vector<double> values;     // a float64 field's values
            std::vector<float> values32;    // a float32 field's values

            bool single() const { return !values32.empty(); }
            uint64_t size() const { return single() ? values32.size() : values.size(); }
            double value(const uint64_t i) const { return single() ? static_cast<double>(values32[i]) : values[i]; }
        };

        /**
         * @brief The definitions of an fpv table's control variables, from /model_data: the weights w_k of the
         *        progress variable C = sum_k w_k Y_k and the mass fractions of its fuel and oxidizer streams, each by
         *        species. Z is Bilger's mixture fraction between the two streams.
         */
        struct Definitions {
            std::vector<std::pair<std::string, double>> progress_variable;
            std::vector<std::pair<std::string, double>> fuel, oxidizer;
        };

        /**
         * @brief Read a table file and check it against the format and the contract of its
         *        model and thermodynamics tags. Reads the fields of the contract, the optional
         *        ones (HRR; SL and DELTA_L of fpi) and the species block; other fields are ignored.
         * @throws InputError in a build without HDF5
         * @throws std::runtime_error naming the file and what is wrong with it
         */
        static Table read(const std::string & file);

        /**
         * @brief A table from its parts, for tests: checked as a container (axes, fields, values,
         *        bounds), not against its tags' contract until fpv() is called.
         */
        Table(std::string model, std::string thermodynamics, std::vector<Axis> axes, std::vector<Field> fields,
              const std::string & where = "table");

        const std::string & model() const { return m_model; }
        const std::string & thermodynamics() const { return m_thermodynamics; }
        const std::vector<Axis> & axes() const { return m_axes; }
        const std::vector<Field> & fields() const { return m_fields; }
        /** @brief The species of the species block; species k is the field "Y_k". */
        const std::vector<std::string> & species() const { return m_species; }
        /** @brief The pressure the table was generated at (Pa); 0 for a table built from parts. */
        double pressure() const { return m_pressure; }
        /** @brief The transport model of the flamelets ("unity-lewis", ...); empty for a table built from parts. */
        const std::string & transport() const { return m_transport; }
        /** @brief An fpi table's premixed flames ("free" or "burner"); empty for other models. */
        const std::string & flame() const { return m_flame; }
        /** @brief The leanest and richest Z of an fpi table's flames; zeros for other models. */
        const std::array<double, 2> & flammability() const { return m_flammability; }
        /** @brief "<name> <version>" of the generator that wrote the table, for the run log. */
        const std::string & generator() const { return m_generator; }
        /** @brief "<name> sha256:<hash>" of the mechanism the table was generated with, for the run log. */
        const std::string & mechanism() const { return m_mechanism; }
        /** @brief The definitions of an fpv table's control variables (empty for a table built from parts). */
        const Definitions & definitions() const { return m_definitions; }

        /** @brief The table's /provenance: its generator, creation time, mechanism and dependencies. */
        struct Provenance {
            std::string generator;
            std::string generator_version;
            std::string created;
            std::string mechanism;
            std::string mechanism_sha256;
            std::vector<std::pair<std::string, std::string>> dependencies;  // library and version, in name order
        };

        /** @brief The provenance read from the file; empty for a table built from parts. */
        const Provenance & provenance() const { return m_provenance; }

        /** @brief The named field, or null. */
        const Field * field(const std::string & name) const;

        /** @brief Whether every named field is float32, so that a record of them packs as float32. */
        bool single(const std::vector<std::string> & names) const;

        /**
         * @brief The record of the named fields in host memory, in their order: float32 values only
         *        from float32 fields, float64 from either.
         * @throws std::runtime_error unless the fields exist, share the same D axes, and are float32 if Value is
         */
        template <uint32_t D, typename Value = double>
        TableView<D, Value, Kokkos::HostSpace> pack(const std::vector<std::string> & names) const {
            const std::vector<uint32_t> axes = record_axes(names, D, std::is_same_v<Value, float>);
            TableView<D, Value, Kokkos::HostSpace> t;
            t.n_fields = static_cast<uint32_t>(names.size());
            size_t n_axis_nodes = 0;
            for (uint32_t a = 0; a < D; a++) {
                t.n_nodes[a] = static_cast<uint32_t>(m_axes[axes[a]].nodes.size());
                t.axis_first[a] = static_cast<uint32_t>(n_axis_nodes);
                n_axis_nodes += t.n_nodes[a];
            }
            uint64_t n_values = t.n_fields;
            for (uint32_t a = D; a-- > 0;) {
                t.stride[a] = n_values;
                n_values *= t.n_nodes[a];
            }
            Kokkos::View<double *, Kokkos::HostSpace> axis_nodes("flamelet_axes", n_axis_nodes);
            for (uint32_t a = 0; a < D; a++) {
                for (uint32_t i = 0; i < t.n_nodes[a]; i++) axis_nodes(t.axis_first[a] + i) = m_axes[axes[a]].nodes[i];
            }
            Kokkos::View<Value *, Kokkos::HostSpace> values(Kokkos::view_alloc(Kokkos::WithoutInitializing, "flamelet_values"),
                                                            n_values);
            for (uint32_t f = 0; f < t.n_fields; f++) {
                const Field & source = *field(names[f]);
                for (uint64_t node = 0; node < source.size(); node++) {
                    if constexpr (std::is_same_v<Value, float>) {
                        values(node * t.n_fields + f) = source.values32[node];
                    } else {
                        values(node * t.n_fields + f) = source.value(node);
                    }
                }
            }
            t.axes = axis_nodes;
            t.values = values;
            return t;
        }

        /**
         * @brief The record of the named fields in host memory, in their order, in the precision of
         *        the format (float32 when every one of them is float32, else float64).
         * @throws std::runtime_error as pack()
         */
        template <uint32_t D>
        RecordView<D, Kokkos::HostSpace> record(const std::vector<std::string> & names) const {
            RecordView<D, Kokkos::HostSpace> r;
            r.single = single(names);
            if (r.single) r.f32 = pack<D, float>(names);
            else r.f64 = pack<D, double>(names);
            return r;
        }

        /**
         * @brief The FPV map of a table that meets the contract of model "fpv" or "fpi" without
         *        the heat-loss axis, in host memory, on the record of the named fields.
         * @throws std::runtime_error naming what the table lacks, or as pack()
         */
        template <typename Value = double>
        FPV<Value, Kokkos::HostSpace> fpv_host(const std::vector<std::string> & names) const {
            require_fpv();
            return FPV<Value, Kokkos::HostSpace>{pack<3, Value>(names), pack<2, Value>({"C_MIN", "C_MAX"})};
        }

        /**
         * @brief The FPV map of a table that meets the contract of model "fpv" or "fpi" without
         *        the heat-loss axis, in host memory, on the record of the named fields and that of the
         *        bounds, each in its fields' precision.
         * @throws std::runtime_error naming what the table lacks, or as pack()
         */
        FPVRecords<Kokkos::HostSpace> fpv_records(const std::vector<std::string> & names) const {
            require_fpv();
            return {record<3>(names), record<2>({"C_MIN", "C_MAX"})};
        }

        /** @brief As fpv_host(), in the default device's memory. */
        template <typename Value = double>
        FPV<Value> fpv(const std::vector<std::string> & names) const {
            const FPV<Value, Kokkos::HostSpace> h = fpv_host<Value>(names);
            return FPV<Value>{on_device(h.table), on_device(h.bounds)};
        }

        /** @brief Whether the table has the heat-loss axis H_NORM. */
        bool heat_loss() const;

        /**
         * @brief The FPV map of a heat-loss table (model "fpv" or "fpi" with the axis H_NORM), in
         *        host memory, on the record of the named fields.
         * @throws std::runtime_error naming what the table lacks, or as pack()
         */
        template <typename Value = double>
        HeatLoss<Value, Kokkos::HostSpace> heat_loss_host(const std::vector<std::string> & names) const {
            require_heat_loss();
            return {pack<4, Value>(names), pack<2, Value>({"H_MIN", "H_MAX"}), pack<3, Value>({"C_MIN", "C_MAX"})};
        }

        /** @brief As heat_loss_host(), in the default device's memory. */
        template <typename Value = double>
        HeatLoss<Value> heat_loss_map(const std::vector<std::string> & names) const {
            const HeatLoss<Value, Kokkos::HostSpace> h = heat_loss_host<Value>(names);
            return {on_device(h.table), on_device(h.enthalpy), on_device(h.progress)};
        }

    private:
        Table() = default;
        void finish();                // container checks: axes, fields, values and bounds
        void check_contract() const;  // the model's and thermodynamics' axes, fields and values
        void require_fpv() const;
        void require_heat_loss() const;
        void check_definitions() const;  // fpv: the weights name species of the block, and C = sum_k w_k Y_k
        std::vector<uint32_t> record_axes(const std::vector<std::string> & names, uint32_t d, bool single) const;

        std::string m_where = "table";  // the file, in errors
        std::string m_model;
        std::string m_thermodynamics;
        std::vector<Axis> m_axes;
        std::vector<Field> m_fields;
        std::vector<std::string> m_species;
        std::string m_transport;
        std::string m_flame;
        std::array<double, 2> m_flammability = {0.0, 0.0};
        std::string m_generator;
        std::string m_mechanism;
        Provenance m_provenance;
        double m_pressure = 0.0;
        Definitions m_definitions;
};

/**
 * @brief The warning W-TABLE-TRANSPORT of a table whose flamelets were not computed at unity Lewis number,
 *        as the flamelet gas diffuses; empty for one that was.
 */
std::string transport_warning(const Table & table, const std::string & file);

} // namespace flamelet

#endif // FLAMELET_TABLE_H
