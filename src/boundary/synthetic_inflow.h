/**
 * @file synthetic_inflow.h
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Mean velocity of characteristic inlets, and synthetic turbulence
 *        (digital filter) superposed on it.
 * @version 0.1
 * @date 2026-10-05
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#ifndef SYNTHETIC_INFLOW_H
#define SYNTHETIC_INFLOW_H

#include <array>
#include <climits>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <Kokkos_Core.hpp>
#include "input.h"

#include "common.h"
#include "boundary_fields.h"
#include "expression.h"
#include "inflow_generator.h"

class Mesh;

/** @brief Independent components of a symmetric tensor: 2D [xx, yy, xy], 3D [xx, yy, zz, xy, xz, yz]. */
constexpr uint8_t N_STRESS = N_DIM * (N_DIM + 1) / 2;

/**
 * @brief Mean velocity and Reynolds stress of an `inlet_state` with `nscbc` at
 *        given points: `u` (components or a speed along `direction`, numbers or
 *        expressions of the boundary's variables), and with a
 *        `[boundaries.turbulence]` table its `reynolds_stress` (numbers or
 *        expressions), or both from its `profile`: the columns `MEAN_U_*` and
 *        `COV_U_*_U_*` of a data entry (mallard post average --homogeneous
 *        writes them), read at the faces like any [[boundaries.data]]. With a
 *        [boundaries.precursor] table the planes give the velocity, and this is zero.
 */
class InletProfile {
    public:
        InletProfile(const Input & boundary, const std::string & where);

        /** @brief Whether the boundary has a [boundaries.turbulence] table. */
        static bool turbulent(const Input & boundary) { return boundary.contains("turbulence"); }

        /** @brief Whether the mean velocity is the same everywhere. */
        bool uniform() const { return uniform_; }

        /** @brief The mean velocity at x on a face of unit inward normal n_in (the direction of a speed without one). */
        std::array<double, N_DIM> velocity(const FacePoint & x, const Point & n_in) const;

        /** @brief Reynolds stress in N_STRESS order (zero without turbulence). */
        std::array<double, N_STRESS> stress_at(const FacePoint & x) const;

        /**
         * @brief The columns of a profile's header that turbulence.profile
         *        reads: MEAN_U_<X>, and COV_U_<r>_U_<c> of the diagonal and of the
         *        off-diagonal entries present (in either order); empty for an
         *        empty header.
         */
        static std::vector<std::string> profile_columns(const std::vector<std::string> & header);

    private:
        bool uniform_ = true;
        std::vector<BoundaryValue> u;       // per component, or the speed alone
        bool speed = false, directed = false;
        DirectionKey direction;
        std::vector<BoundaryValue> stress;  // per N_STRESS component, empty without turbulence

        void read_profile(const Input & boundary, const std::string & where, const std::vector<std::string> & variables);
};

/**
 * @brief Synthetic turbulence for one `inlet_state` with `nscbc`: the digital filter of
 *        Klein, Sadiki & Janicka (2003), with the inlet's Reynolds stress
 *        imposed by the Cholesky factor of Lund, Wu & Squires (1998)
 *        (docs/design/synthetic_inflow.md).
 *
 * Unit-variance random numbers on an auxiliary uniform grid on the inlet plane
 * (one plane per generator time step) are filtered with Gaussian kernels
 * along the two transverse directions and in time, the third direction of
 * Klein's filter by Taylor's hypothesis. Face centroids interpolate the
 * filtered field (bilinear in space, linear in time), and the interpolated
 * value is divided by its exact standard deviation, so that the fluctuation
 * of every face has unit variance before the Cholesky factor scales it.
 *
 * Random numbers come from a counter-based hash of (seed, inlet, component,
 * grid point, plane): every plane is a function of its index alone, so the
 * field at time t does not depend on the number of ranks, on the time steps
 * taken before, or on a restart; the generator has no state to store.
 *
 * With `solenoidal`, the filtered fields are the components of a vector
 * potential (a stream function in 2D), interpolated by cubic B-splines in
 * space and time, and the fluctuation is its curl, with the streamwise
 * derivative from Taylor's hypothesis: divergence-free by construction, before
 * the Cholesky factor scales it.
 */
class SyntheticInflow : public InflowGenerator {
    public:
        /** @brief The [boundaries.turbulence] table of an entry, read and checked without the mesh. */
        struct Settings {
            std::string where;  // the table's path, for messages
            uint64_t seed = 1;
            bool zero_net_flux = true;
            double points_per_length = 6.0;
            double L[N_DIM][N_DIM];               // integral length scales: (velocity component, direction)
            double convection_velocity = 0.0;     // 0: the area-averaged mean inflow speed
            bool timed_mean = false;              // the mean velocity depends on t
            bool solenoidal = false;              // the curl of a filtered vector potential
        };
        static Settings read(const Input & boundary, const std::string & where);

        /**
         * @param settings The entry's turbulence table (read).
         * @param profile Its mean velocity and Reynolds stress.
         * @param stream Random stream of the inlet (its index among the boundaries).
         * @param mesh Mesh.
         * @param faces The inlet's faces on this rank.
         * @param points Their points for the inlet's expressions (centers and local coordinates).
         * @param char_index Index of each face into BoundaryData::char_*.
         */
        SyntheticInflow(const Settings & settings, const InletProfile & profile, uint64_t stream, const Mesh & mesh,
                        const std::vector<uint32_t> & faces, const std::vector<FacePoint> & points,
                        const std::vector<int32_t> & char_index);

        /**
         * @brief Write the target velocity (mean plus fluctuation) of the inlet's faces at time t into target(k).
         *        A mean of t is the one already in target, written there by TimedInletTargets at t.
         */
        void fill(double t, const Kokkos::View<rtype *[N_DIM]> & target) override;
        /** @brief The same at the time on the device (kernels only, capturable in a step graph). */
        void fill(const Kokkos::View<rtype> & time, const Kokkos::View<rtype *[N_DIM]> & target) override;

        /** @brief One-line description for the run log. */
        std::string summary() const override { return summary_; }

        /** @brief Time between filtered planes. */
        double time_spacing() const { return dt_plane; }
        /** @brief Convection velocity of Taylor's hypothesis. */
        double convection_velocity() const { return U_c; }

        // Public because nvcc rejects device lambdas in non-public member functions
        void plan(const Kokkos::View<rtype> & time);
        void random_planes();
        void time_filter();
        void net_flux();
        void fill_solenoidal(const Kokkos::View<rtype *[N_DIM]> & target);

    private:
        static constexpr int N_T = N_DIM - 1;  // transverse directions
        static constexpr uint32_t CHUNK = 256;  // points per partial sum of the net flux
        static constexpr int64_t NO_PLANE = INT64_MIN;

        std::string summary_;
        uint64_t seed = 1;
        uint64_t stream = 0;
        uint32_t normal_axis = 0;
        uint32_t axes[N_T] = {};  // global axes of the transverse directions
        // Auxiliary grid: points, spacing, origin and periodicity per transverse direction
        int32_t n_grid[N_T] = {};
        double spacing[N_T] = {};
        double origin[N_T] = {};
        bool periodic[N_T] = {};
        int32_t pad[N_T] = {};      // random points beyond the grid on each side (0 if periodic)
        int32_t n_padded[N_T] = {};
        int32_t n_points = 0;       // grid points of a plane
        double dt_plane = 0.0;      // time between planes
        double U_c = 0.0;           // convection velocity of Taylor's hypothesis
        bool zero_net_flux = true;
        bool timed_mean = false;    // the mean depends on t: superposed on the target, not face_mean
        double area = 0.0;          // of the whole inlet
        uint32_t n_comp = N_DIM;    // filtered fields: velocity components, or those of the potential
        uint32_t n_planes = 2;      // planes in time around t: m, m + 1 (linear), or m - 1 to m + 2 (cubic B-spline)
        uint32_t n_cache = 4;       // planes filtered in time kept

        // Solenoidal: the local frame is (inward normal, transverse directions)
        bool solenoidal = false;
        double inward = 1.0;               // sign of the inward normal along normal_axis
        double h_stream = 0.0;             // U_c dt_plane
        double norm[N_DIM] = {};           // 1 / standard deviation of each component of the curl
        Kokkos::View<int32_t *[N_T][4]> face_spline;      // grid indices of the B-spline per transverse direction
        Kokkos::View<rtype *[N_T][4]> face_spline_value;  // its weights
        Kokkos::View<rtype *[N_T][4]> face_spline_slope;  // their derivatives along the direction
        // Filters: (component, direction: transverse ones, then time), half widths and kernels
        int32_t half_width[N_DIM][N_DIM] = {};
        double rho1[N_DIM][N_DIM] = {};  // correlation of neighboring points of the filtered field
        int32_t n_time = 0;              // largest half width in time
        Kokkos::View<rtype ***> kernels;  // (component, direction, k + half width)

        // Faces of this rank
        uint32_t n_faces = 0;
        Kokkos::View<int32_t *> face_char;
        Kokkos::View<int32_t *[N_T][2]> face_corner;  // grid index below and above per direction
        Kokkos::View<rtype *[N_T]> face_fraction;
        Kokkos::View<rtype *[N_DIM]> face_scale;       // 1 / standard deviation of the interpolated field
        Kokkos::View<rtype *[N_DIM]> face_mean;
        Kokkos::View<rtype *[N_STRESS]> face_cholesky;  // lower triangle, row by row (solenoidal: of the local frame)

        // Planes, and which of them are cached, on the device
        int64_t n_filtered = 0;                  // slots of planes filtered in space: 2 n_time + 3
        Kokkos::View<rtype ***> filter_work;     // (slot, component, point after the first direction)
        Kokkos::View<rtype ***> filtered;        // (slot, component, point): filtered in space, slot = plane mod
        Kokkos::View<rtype ***> planes;          // (cache slot, component, point): filtered in space and time
        // [plane of each cache slot, its last use, use count, plane of each filtered slot]
        Kokkos::View<int64_t *> cache;
        // [plane to filter in space per slot, the n_planes planes to filter in time (or none), the cache slots of all]
        Kokkos::View<int64_t *> jobs;
        Kokkos::View<double> time_fraction;      // (t - t_m) / dt_plane
        Kokkos::View<rtype> host_time;
        Kokkos::View<rtype **> flux_weight;      // (component, point): weight of the net normal flux
        Kokkos::View<rtype ***> chunk_sums;      // (plane around t, chunk, component)
        Kokkos::View<rtype **> plane_flux;       // (cache slot, component): sum of flux_weight * plane
};

#endif // SYNTHETIC_INFLOW_H
