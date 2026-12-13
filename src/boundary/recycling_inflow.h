/**
 * @file recycling_inflow.h
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Recycling inflow: the velocity of a plane downstream of an
 *        `inlet_state` with `nscbc`, optionally rescaled to the inlet's
 *        boundary-layer thickness (Lund, Wu & Squires 1998), as its target.
 * @version 0.1
 * @date 2026-12-13
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#ifndef RECYCLING_INFLOW_H
#define RECYCLING_INFLOW_H

#include <array>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include <Kokkos_Core.hpp>
#include "input.h"

#include "boundary_fields.h"
#include "common.h"
#include "state.h"

class Mesh;

/**
 * @brief The [boundaries.recycling] table of an `inlet_state` with `nscbc`
 *        (docs/guide/boundary_conditions.md#recycling-inflow-recycling).
 *
 * Every face of the inlet samples the cell containing its center moved
 * `distance` into the domain along the inward normal: the recycling plane.
 * Without `thickness` the target of each face is that velocity. With it, the
 * inlet is a boundary layer on one wall (`n_m`, the distance to the walls, of
 * the face), and the plane's velocity is rescaled to the inlet's thickness:
 * the mean over each row of equal wall distance and the fluctuations about
 * it, in inner (y+) and outer (y / delta) variables, blended by Lund's weight,
 * with u_tau,in / u_tau,recycle = (delta_recycle / delta_in)^(1/8). The plane
 * is sampled from the stage's own state, so the targets depend on nothing
 * else: restarts and rank counts give the same bits.
 */
class RecyclingInflow {
    public:
        struct Settings {
            std::string where;  // the table's path, for messages
            double distance = 0.0;
            std::optional<double> thickness;  // delta_99 at the inlet: rescaling
        };
        static Settings read(const Input & boundary, const std::string & where);

        /** @brief This rank's owned cell of each point, or -1, and whether a cell contains it (locate_points). */
        using Locate = std::function<std::vector<int32_t>(const std::vector<std::array<double, N_DIM>> &,
                                                          std::vector<uint8_t> &)>;

        /**
         * @param settings The entry's recycling table (read).
         * @param mesh Mesh.
         * @param faces The inlet's faces on this rank (of reconstructed cells).
         * @param points Their points (centers, and with thickness the wall distance n_m).
         * @param char_index Index of each face into BoundaryData::char_*.
         * @param locate Finds the plane's points in the mesh.
         * @param distributed Whether the run has several ranks.
         */
        RecyclingInflow(const Settings & settings, const Mesh & mesh, const std::vector<uint32_t> & faces,
                        const std::vector<FacePoint> & points, const std::vector<int32_t> & char_index,
                        const Locate & locate, bool distributed);

        /**
         * @brief The targets of the inlet's faces from the state `solution`
         *        (conservatives of a single gas), into target and target_next
         *        (the same: the recycled plane has no known future). On
         *        several ranks the plane is summed on the device (NCCL if
         *        use_nccl), so the step graph captures it.
         */
        void fill(const StateView & solution, const Kokkos::View<rtype *[N_DIM]> & target,
                  const Kokkos::View<rtype *[N_DIM]> & target_next, bool use_nccl) const;

        std::string summary() const { return summary_; }

    private:
        std::string summary_;
        bool distributed = false;
        bool rescale = false;
        double delta_in = 0.0;
        uint32_t axis = 0;      // normal axis of the inlet
        double inward = 1.0;    // sign of the inward normal along it
        uint32_t n_rows = 1, n_columns = 1;

        // The plane: every face of the inlet on all ranks, row-major (row: wall distance, column: across)
        Kokkos::View<int32_t *> plane_cell;    // this rank's owned cell sampled at each plane point, else -1
        Kokkos::View<rtype *[N_DIM]> plane_u;  // its velocity
        Kokkos::View<rtype *> row_y;           // wall distance of each row
        Kokkos::View<rtype *[N_DIM]> row_mean;  // mean velocity of each row
        Kokkos::View<rtype[2]> scales;         // [delta_recycle, gamma = u_tau,in / u_tau,recycle]
        // This rank's faces: char index and plane slot
        Kokkos::View<int32_t *> face_char;
        Kokkos::View<uint32_t *> face_point;
};

#endif // RECYCLING_INFLOW_H
