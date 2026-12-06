/**
 * @file rotating_frame.h
 * @brief The apparent forces of a frame rotating at constant angular velocity,
 *        for the equations of the velocity relative to it. See
 *        docs/theory/boundaries_sources.md#rotating-frame.
 * @version 0.1
 * @date 2026-12-02
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#ifndef ROTATING_FRAME_H
#define ROTATING_FRAME_H

#include <Kokkos_Core.hpp>

#include "common.h"

/** @brief A reference frame rotating at the constant angular velocity omega about the axis through origin. */
struct RotatingFrame {
    bool on = false;
    rtype omega[3] = {};          // rad/s; 2D builds rotate about z, omega[2]
    rtype origin[N_DIM] = {};     // a point of the axis

    /** @brief The centrifugal acceleration -omega x (omega x r) = |omega|^2 r - (omega . r) omega at the point x. */
    KOKKOS_INLINE_FUNCTION
    void centrifugal(const rtype * x, rtype * a) const {
        rtype r[3] = {};
        FOR_I_DIM r[i] = x[i] - origin[i];
        const rtype w2 = omega[0] * omega[0] + omega[1] * omega[1] + omega[2] * omega[2];
        const rtype wr = omega[0] * r[0] + omega[1] * r[1] + omega[2] * r[2];
        FOR_I_DIM a[i] = w2 * r[i] - wr * omega[i];
    }

    /** @brief The velocity omega x r of the frame at the point x, in double (boundary values are double). */
    KOKKOS_INLINE_FUNCTION
    void velocity(const double * x, double * v) const {
        double r[3] = {}, w[3];
        FOR_I_DIM r[i] = x[i] - static_cast<double>(origin[i]);
        for (int i = 0; i < 3; i++) w[i] = static_cast<double>(omega[i]);
        const double c[3] = {w[1] * r[2] - w[2] * r[1], w[2] * r[0] - w[0] * r[2], w[0] * r[1] - w[1] * r[0]};
        FOR_I_DIM v[i] = c[i];
    }

    /** @brief The Coriolis force per unit volume -2 omega x m on the momentum m = rho u. */
    KOKKOS_INLINE_FUNCTION
    void coriolis(const rtype * m, rtype * f) const {
        rtype v[3] = {};
        FOR_I_DIM v[i] = m[i];
        const rtype c[3] = {omega[1] * v[2] - omega[2] * v[1], omega[2] * v[0] - omega[0] * v[2],
                            omega[0] * v[1] - omega[1] * v[0]};
        FOR_I_DIM f[i] = -2.0_r * c[i];
    }

    /**
     * @brief The momentum and energy sources per unit volume of density rho and momentum m at the point x:
     *        s[i] = rho a_i - 2 (omega x m)_i and s[N_DIM] = m . a, with a the centrifugal acceleration
     *        (the Coriolis force does no work).
     */
    KOKKOS_INLINE_FUNCTION
    void source(const rtype rho, const rtype * m, const rtype * x, rtype * s) const {
        rtype a[N_DIM], f[N_DIM];
        centrifugal(x, a);
        coriolis(m, f);
        s[N_DIM] = 0.0_r;
        FOR_I_DIM {
            s[i] = rho * a[i] + f[i];
            s[N_DIM] += m[i] * a[i];
        }
    }
};

#endif // ROTATING_FRAME_H
