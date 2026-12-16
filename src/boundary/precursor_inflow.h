/**
 * @file precursor_inflow.h
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Inflow from a precursor's planes: the velocity (and temperature or
 *        density) a [[probes]] entry of type "plane" wrote, interpolated in
 *        space and time onto the faces of an `inlet_state` with `nscbc`.
 * @version 0.1
 * @date 2026-12-02
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#ifndef PRECURSOR_INFLOW_H
#define PRECURSOR_INFLOW_H

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <Kokkos_Core.hpp>
#include "input.h"

#include "boundary_fields.h"
#include "common.h"
#include "inflow_generator.h"

class Mesh;

/**
 * @brief The [boundaries.precursor] table of an `inlet_state` with `nscbc`
 *        (docs/design/precursor_inflow.md).
 *
 * The planes of the directory from start_time on are read at setup, with the
 * time mean of each grid point; run time 0 is the first. The device holds all
 * of them, or with resident_planes a window of that many that prepare() moves
 * along with the time. At each stage every face interpolates the
 * planes bilinearly in space and linearly in time; a run longer than the
 * record loops over it, cross-fading the record's end into its start over
 * blend_time with weights that keep the variance of the fluctuations. The
 * target is mean_scale times the mean plus fluctuation_scale times the
 * fluctuation, turned by the rotation that carries the planes onto the inlet;
 * a temperature or density target is the mean plus fluctuation_scale times the
 * fluctuation. Every rank reads the same files and evaluates its own faces,
 * so the targets do not depend on the partition, and the time is the only
 * state, so a restart continues bitwise; the window changes where planes are,
 * not the arithmetic.
 */
class PrecursorInflow : public InflowGenerator {
    public:
        /** @brief The [boundaries.precursor] table of an entry, read and checked without the mesh. */
        struct Settings {
            std::string where;  // the table's path, for messages
            std::string planes;
            std::optional<double> start_time;  // the record's first plane, at run time 0; default: the first plane
            std::optional<double> blend_time;  // default: the plane spacing (at most half the record)
            double mean_scale = 1.0;
            double fluctuation_scale = 1.0;
            std::array<double, N_DIM> translate{};
            // The planes' point q lands at x = rotation (q - pivot) + pivot + translate
            bool rotated = false;
            std::array<std::array<double, N_DIM>, N_DIM> rotation{};
            std::array<double, N_DIM> pivot{};
            enum class Thermo : uint8_t { NONE, T, RHO } thermo = Thermo::NONE;  // fields: "T" or "RHO" besides "U"
            uint32_t resident_planes = 0;  // planes on the device at once; 0: the whole record
        };
        static Settings read(const Input & boundary, const std::string & where);

        /**
         * @param settings The entry's precursor table (read).
         * @param mesh Mesh.
         * @param faces The inlet's faces on this rank.
         * @param points Their points (centers).
         * @param char_index Index of each face into BoundaryData::char_*.
         */
        PrecursorInflow(const Settings & settings, const Mesh & mesh, const std::vector<uint32_t> & faces,
                        const std::vector<FacePoint> & points, const std::vector<int32_t> & char_index);

        void fill(double t, const Kokkos::View<rtype *[N_DIM]> & target) override;
        void fill(const Kokkos::View<rtype> & time, const Kokkos::View<rtype *[N_DIM]> & target) override;
        void fill_thermo(const Kokkos::View<rtype> & time, const Kokkos::View<rtype *> & target) override;
        double prepare(double t, double reach) override;
        void check() const override;
        void flag_error(const Kokkos::View<double *> & failed) const override;
        std::string summary() const override { return summary_; }

        /** @brief Planes in the record, and the time between them. */
        uint32_t n_planes() const { return n_planes_; }
        double spacing() const { return dt_plane; }
        /** @brief Period of the loop: the record's length less the blend. */
        double period() const { return period_; }
        /** @brief Planes the device holds at once, and planes read into it since setup. */
        uint32_t capacity() const { return capacity_; }
        uint64_t loads() const { return loads_; }

    private:
        static constexpr uint32_t N_T = N_DIM - 1;

        std::string summary_;
        uint32_t n_faces = 0;
        uint32_t n_planes_ = 0;
        uint32_t n_points = 0;
        int32_t n_grid[N_T] = {};
        double dt_plane = 0.0;
        double blend = 0.0;
        double period_ = 0.0;
        double mean_scale = 1.0, fluctuation_scale = 1.0;
        bool rotated = false;
        Kokkos::Array<rtype, N_DIM * N_DIM> rotation{};  // row-major
        bool thermo = false;  // the planes' component N_DIM is a temperature or density

        uint32_t capacity_ = 0;
        uint64_t loads_ = 0;
        std::string where_;
        std::vector<std::string> record_files;
        std::vector<double> record_times;
        std::vector<size_t> columns;  // of the components in a plane file's fields
        // The window: the plane in each slot (-1: free), and the slot of each plane (-1: not resident)
        std::vector<int32_t> h_plane_in, h_slot_of;
        double covered_from = 0.0, covered_to = -1.0;  // the run times whose planes are all resident

        /** @brief The planes stages from run time t0 to t1 read (with a margin for rounding), as flags. */
        std::vector<char> needed(double t0, double t1) const;
        void load(uint32_t plane, int32_t slot, std::vector<double> * sum);

        Kokkos::View<rtype ***, Kokkos::LayoutRight> planes;  // (slot, component, point): the velocity, then T or rho
        Kokkos::View<int32_t *> slot_of;
        Kokkos::View<int32_t> missed;  // a stage read a plane that was not resident
        Kokkos::View<rtype **> mean;      // (component, point)
        Kokkos::View<int32_t *> face_char;
        Kokkos::View<int32_t *[N_T]> face_corner;  // grid index below, per direction
        Kokkos::View<rtype *[N_T]> face_fraction;
        Kokkos::View<rtype> host_time;
};

#endif // PRECURSOR_INFLOW_H
