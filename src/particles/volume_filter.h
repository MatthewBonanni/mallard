/**
 * @file volume_filter.h
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief The volume-filtered gas equations of dense suspensions ([particles]
 *        volume_filtered): the gas holds the fraction alpha = 1 - phi of each
 *        cell, so d(alpha U)/dt + div(alpha F) = p grad(alpha) e_u, in a
 *        discretization that keeps a gas at rest at rest in any particle field.
 *        Design: docs/design/particles.md.
 * @version 0.1
 * @date 2026-12-16
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#ifndef VOLUME_FILTER_H
#define VOLUME_FILTER_H

#include <Kokkos_Core.hpp>

#include "common.h"
#include "periodic_maps.h"
#include "state.h"

namespace particles {

/** @brief The gas fraction of a face: the mean of its cells', or its cell's on a boundary. */
KOKKOS_INLINE_FUNCTION rtype face_gas_fraction(const StateView & alpha, const Kokkos::View<int32_t *[2]> & cells_of_face,
                                               const uint32_t f) {
    const int32_t c0 = cells_of_face(f, 0), c1 = cells_of_face(f, 1);
    return c1 >= 0 ? 0.5_r * (alpha(c0, 0) + alpha(c1, 0)) : alpha(c0, 0);
}

/** @brief Each face's flux (convective and viscous) times the face's gas fraction. */
struct FilteredFluxes {
    StateView alpha;
    Kokkos::View<int32_t *[2]> cells_of_face;
    Kokkos::View<rtype *[N_CONSERVATIVE]> face_flux;

    KOKKOS_INLINE_FUNCTION void operator()(const uint32_t f) const {
        const rtype a = face_gas_fraction(alpha, cells_of_face, f);
        FOR_I_CONSERVATIVE face_flux(f, i) *= a;
    }
};

/**
 * @brief A cell's rates of alpha U from the sum of its filtered fluxes, rhs (times its volume), to those of U:
 *        rhs + p grad(alpha) V in the momentum, over alpha. The gradient is the sum of the faces' gas fractions
 *        times their area vectors, as the fluxes take them, so a uniform pressure's fluxes cancel it to round-off.
 */
struct FilteredRates {
    StateView alpha;
    Kokkos::View<rtype *[N_CONSERVATIVE]> W;
    Kokkos::View<uint32_t *> offsets_faces_of_cell;
    Kokkos::View<uint32_t *> faces_of_cell;
    Kokkos::View<int32_t *[2]> cells_of_face;
    Kokkos::View<rtype *[N_DIM]> face_normals;  // area weighted, out of cell 0
    PeriodicMaps periodic;
    Kokkos::View<uint8_t *> face_shift;
    StateView rhs;

    KOKKOS_INLINE_FUNCTION void operator()(const uint32_t c) const {
        rtype grad[N_DIM] = {};
        for (uint32_t k = offsets_faces_of_cell(c); k < offsets_faces_of_cell(c + 1); k++) {
            const uint32_t f = faces_of_cell(k);
            const bool own = cells_of_face(f, 0) == static_cast<int32_t>(c);
            const rtype a = face_gas_fraction(alpha, cells_of_face, f);
            rtype s[N_DIM];
            FOR_I_DIM s[i] = a * face_normals(f, i);
            // The face's vectors are in its cell 0's frame
            if (!own && periodic.rotated()) periodic.unrotate(face_shift(f), s);
            FOR_I_DIM grad[i] += own ? s[i] : -s[i];
        }
        const rtype p = W(c, N_DIM + 1), inverse = 1.0_r / alpha(c, 0);
        FOR_I_DIM rhs(c, 1 + i) += p * grad[i];
        FOR_I_CONSERVATIVE rhs(c, i) *= inverse;
    }
};

} // namespace particles

#endif // VOLUME_FILTER_H
