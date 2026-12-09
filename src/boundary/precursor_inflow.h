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
 * The planes of the directory from start_time on are loaded at setup onto the
 * device, with the time mean of each grid point; run time 0 is the first. At each stage every face interpolates the
 * planes bilinearly in space and linearly in time; a run longer than the
 * record loops over it, cross-fading the record's end into its start over
 * blend_time with weights that keep the variance of the fluctuations. The
 * target is mean_scale times the mean plus fluctuation_scale times the
 * fluctuation, turned by the rotation that carries the planes onto the inlet;
 * a temperature or density target is the mean plus fluctuation_scale times the
 * fluctuation. Every rank reads the same files and evaluates its own faces,
 * so the targets do not depend on the partition, and the time is the only
 * state, so a restart continues bitwise.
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
        std::string summary() const override { return summary_; }

        /** @brief Planes in the record, and the time between them. */
        uint32_t n_planes() const { return n_planes_; }
        double spacing() const { return dt_plane; }
        /** @brief Period of the loop: the record's length less the blend. */
        double period() const { return period_; }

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

        Kokkos::View<rtype ***> planes;   // (plane, component, point): the velocity, then T or rho
        Kokkos::View<rtype **> mean;      // (component, point)
        Kokkos::View<int32_t *> face_char;
        Kokkos::View<int32_t *[N_T]> face_corner;  // grid index below, per direction
        Kokkos::View<rtype *[N_T]> face_fraction;
        Kokkos::View<rtype> host_time;
};

#endif // PRECURSOR_INFLOW_H
