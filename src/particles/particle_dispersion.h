/**
 * @file particle_dispersion.h
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief LES subgrid dispersion of tracers (subgrid_dispersion): a Langevin
 *        (Ornstein-Uhlenbeck) subgrid velocity of the subgrid kinetic energy
 *        of the eddy viscosity, sampled exactly over each step from
 *        counter-based random numbers. Theory: docs/theory/particles.md.
 * @version 0.1
 * @date 2026-12-08
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#ifndef PARTICLE_DISPERSION_H
#define PARTICLE_DISPERSION_H

#include <cstdint>
#include <numbers>

#include <Kokkos_Core.hpp>

#include "common.h"
#include "particle_injection.h"

namespace particles {

/**
 * @brief The subgrid velocity u' of a tracer, an Ornstein-Uhlenbeck process
 *        of variance sigma^2 = 2 k / 3 per component and time scale
 *        T = D / sigma^2, with k = (nu_t / (C_k Delta))^2 the subgrid kinetic
 *        energy of the eddy viscosity and D = nu_t / Sc_t the LES's own
 *        subgrid diffusivity, so that over times beyond T a cloud spreads as
 *        the resolved scalars' subgrid flux spreads them. step() samples the
 *        new u' and the displacement over a step jointly from their exact
 *        Gaussian distribution (Gillespie 1996), whatever the step's length.
 */
struct SubgridDispersion {
    /** @brief nu_t = C_k Delta sqrt(k): Lilly's constant for a Kolmogorov spectrum cut at Delta (Pope 2000, 13.4). */
    static constexpr double C_K = 0.094;
    /** @brief The stream of the random numbers, apart from the injectors' (their index, below MAX_INJECTORS). */
    static constexpr uint32_t STREAM = 0x5D15u;

    uint64_t seed = 0;
    double Sc_t = 0.9;

    /** @brief sigma^2 and T of a cell of eddy viscosity nu_t and filter width delta; sigma^2 = 0 without either. */
    KOKKOS_INLINE_FUNCTION void scales(const double nu_t, const double delta, double & sigma2, double & T) const {
        sigma2 = 0.0;
        T = 0.0;
        if (!(nu_t > 0.0) || !(delta > 0.0)) return;
        const double u = nu_t / (C_K * delta);
        sigma2 = 2.0 / 3.0 * u * u;
        T = nu_t / (Sc_t * sigma2);
    }

    /** @brief The 2 N_DIM standard normal numbers of particle id at draw n (Box-Muller). */
    KOKKOS_INLINE_FUNCTION void normals(const uint64_t id, const uint64_t n, double * z) const {
        Random r(seed, STREAM, id);
        r.key = Random::mix(r.key ^ n);
        for (uint32_t i = 0; i < N_DIM; i++) {
            const double radius = Kokkos::sqrt(-2.0 * Kokkos::log(1.0 - r.uniform(2 * i)));
            const double angle = 2.0 * std::numbers::pi * r.uniform(2 * i + 1);
            z[i] = radius * Kokkos::cos(angle);
            z[N_DIM + i] = radius * Kokkos::sin(angle);
        }
    }

    /**
     * @brief Over a step h from the subgrid velocity u0: the new one u1 and the displacement dx it adds, from
     *        2 N_DIM standard normals z. With a = exp(-h / T): u1 = a u0 + sigma sqrt(1 - a^2) z_u and
     *        dx = T (1 - a) u0 + T tanh(h / 2T) (u1 - a u0) + sigma T sqrt(r) z_x, r the variance of dx left
     *        given u1, in units of (sigma T)^2.
     */
    KOKKOS_INLINE_FUNCTION static void advance(const double sigma2, const double T, const double h, const double * u0,
                                               const double * z, double * u1, double * dx) {
        if (!(sigma2 > 0.0) || !(h > 0.0)) {
            for (uint32_t i = 0; i < N_DIM; i++) {
                u1[i] = 0.0;
                dx[i] = 0.0;
            }
            return;
        }
        const double sigma = Kokkos::sqrt(sigma2);
        const double tau = h / T, a = Kokkos::exp(-tau), one_minus_a = -Kokkos::expm1(-tau);
        const double s_u = sigma * Kokkos::sqrt(-Kokkos::expm1(-2.0 * tau));
        const double tau2 = tau * tau;
        // Its series below tau = 0.05, where the closed form cancels
        const double r = tau < 0.05 ? tau * tau2 * (1.0 / 6.0 - tau2 / 60.0 + 17.0 / 10080.0 * tau2 * tau2)
                                    : 2.0 * tau - 3.0 + 4.0 * a - a * a - one_minus_a * one_minus_a * one_minus_a / (1.0 + a);
        const double s_x = sigma * T * Kokkos::sqrt(Kokkos::fmax(r, 0.0)), c = T * Kokkos::tanh(0.5 * tau);
        for (uint32_t i = 0; i < N_DIM; i++) {
            const double g = s_u * z[i];
            u1[i] = a * u0[i] + g;
            dx[i] = T * one_minus_a * u0[i] + c * g + s_x * z[N_DIM + i];
        }
    }
};

} // namespace particles

#endif // PARTICLE_DISPERSION_H
