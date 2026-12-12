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
    // Double in every build, as the input gives them: velocity() matches boundary expressions, which are double
    double omega[3] = {};         // rad/s; 2D builds rotate about z, omega[2]
    double origin[N_DIM] = {};    // a point of the axis

    /** @brief omega in rtype, for the sources. */
    KOKKOS_INLINE_FUNCTION
    void omega_r(rtype * w) const {
        for (int i = 0; i < 3; i++) w[i] = static_cast<rtype>(omega[i]);
    }

    /** @brief The centrifugal acceleration -omega x (omega x r) = |omega|^2 r - (omega . r) omega at the point x. */
    KOKKOS_INLINE_FUNCTION
    void centrifugal(const rtype * x, rtype * a) const {
        rtype r[3] = {}, w[3];
        omega_r(w);
        FOR_I_DIM r[i] = x[i] - static_cast<rtype>(origin[i]);
        const rtype w2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
        const rtype wr = w[0] * r[0] + w[1] * r[1] + w[2] * r[2];
        FOR_I_DIM a[i] = w2 * r[i] - wr * w[i];
    }

    /** @brief The velocity omega x r of the frame at the point x, in double (boundary values are double). */
    KOKKOS_INLINE_FUNCTION
    void velocity(const double * x, double * v) const {
        double r[3] = {};
        FOR_I_DIM r[i] = x[i] - origin[i];
        const double * w = omega;
        const double c[3] = {w[1] * r[2] - w[2] * r[1], w[2] * r[0] - w[0] * r[2], w[0] * r[1] - w[1] * r[0]};
        FOR_I_DIM v[i] = c[i];
    }

    /** @brief The Coriolis force per unit volume -2 omega x m on the momentum m = rho u. */
    KOKKOS_INLINE_FUNCTION
    void coriolis(const rtype * m, rtype * f) const {
        rtype v[3] = {}, w[3];
        omega_r(w);
        FOR_I_DIM v[i] = m[i];
        const rtype c[3] = {w[1] * v[2] - w[2] * v[1], w[2] * v[0] - w[0] * v[2], w[0] * v[1] - w[1] * v[0]};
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

    /**
     * @brief The centrifugal sources per unit volume of the first moments M[v][d] = mean of (U_v - avg U_v)
     *        (x - x_c)_d of density (v = 0) and momentum over a cell, added to s as source() lays it out:
     *        a_c is linear, a_c(x) = a_c(x_c) + K (x - x_c) with K = |omega|^2 I - omega omega^T, so the
     *        exact averages of rho a_c and m . a_c are source()'s plus K M[0] and K : M[1..N_DIM].
     */
    KOKKOS_INLINE_FUNCTION
    void moment_source(const rtype M[N_DIM + 1][N_DIM], rtype * s) const {
        rtype o[3], w[N_DIM];
        omega_r(o);
        const rtype w2 = o[0] * o[0] + o[1] * o[1] + o[2] * o[2];
        FOR_I_DIM w[i] = N_DIM == 3 ? o[i] : 0.0_r;  // 2D: omega is along z
        FOR_I_DIM {
            for (uint8_t j = 0; j < N_DIM; j++) {
                const rtype K = (i == j ? w2 : 0.0_r) - w[i] * w[j];
                s[i] += K * M[0][j];
                s[N_DIM] += K * M[1 + i][j];
            }
        }
    }
};

/**
 * @brief The first moments of the cells' density and momentum from their reconstruction polynomials
 *        (TENO::first_moments), for RotatingFrame::moment_source: with them the centrifugal sources are those of the
 *        polynomial, of the reconstruction's order, where the centroid rule is second order.
 */
struct FrameMoments {
    Kokkos::View<rtype *[N_DIM + 1][N_DIM]> moments;  // TENO::first_moments

    KOKKOS_INLINE_FUNCTION
    bool on() const { return moments.extent(0) > 0; }

    /** @brief M[v][d] of cell c for RotatingFrame::moment_source; false where c has no polynomial (troubled). */
    KOKKOS_INLINE_FUNCTION
    bool first(const uint32_t c, rtype M[N_DIM + 1][N_DIM]) const {
        if (Kokkos::isnan(moments(c, 0, 0))) return false;
        for (uint8_t v = 0; v <= N_DIM; v++) FOR_I_DIM M[v][i] = moments(c, v, i);
        return true;
    }
};

#endif // ROTATING_FRAME_H
