/**
 * @file particle_forces.h
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Forces on and heat transfer to solid particles: drag correlations,
 *        gravity and buoyancy, the pressure-gradient, added-mass, Saffman
 *        lift, Basset history and thermophoretic forces, Ranz-Marshall heat transfer, and the exponential
 *        integration of the relaxations stiffer than the step. Design:
 *        docs/design/particles.md.
 * @version 0.1
 * @date 2026-11-20
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#ifndef PARTICLE_FORCES_H
#define PARTICLE_FORCES_H

#include <cmath>
#include <cstdint>
#include <numbers>

#include <Kokkos_Core.hpp>

#include "common.h"
#include "physics.h"
#include "rotating_frame.h"

namespace particles {

/** @brief Drag correlation of a sphere: f = C_D Re / 24, the drag over Stokes drag. */
enum class Drag : uint8_t { STOKES, SCHILLER_NAUMANN, SINGH };

/**
 * @brief C_D Re / 24 of Singh et al. (AIAA J. 60(2), 2022, Appendix C), from
 *        continuum to free-molecular flow and from subsonic to hypersonic slip:
 *        at the slip Reynolds number Re, slip Mach number M, Knudsen number Kn
 *        (mean free path over the diameter, Kn = sqrt(gamma pi / 2) M / Re),
 *        particle over gas temperature Tp_T and heat capacity ratio gamma.
 *        Below Mach 1 there is no shock, and the post-shock state is the gas's.
 *        Written in Kn rather than M / Re so that it is finite at zero slip.
 */
KOKKOS_INLINE_FUNCTION rtype singh_drag_factor(const rtype Re, const rtype M, const rtype Kn, const rtype Tp_T,
                                               const rtype gamma) {
    constexpr rtype omega = 0.74_r, delta0 = 9.4_r, alpha0 = 0.356_r, A1 = 2.514_r, A2 = 0.8_r, A3 = 0.55_r,
                    eta = 1.8_r, alpha_hoc = 1.27_r, Cd_hypersonic = 0.9_r;
    constexpr rtype C0 = 24.0_r / (delta0 * delta0);
    const rtype pi = Kokkos::numbers::pi_v<rtype>;
    const rtype gm1 = gamma - 1.0_r, exponent = gamma / gm1;
    // Normal shock, curved by alpha (Eqs. 23, 25, 26, C 12)
    rtype Us_U = 1.0_r, Ms2 = M * M, Ts_T = 1.0_r, alpha = 1.0_r, pressure = 0.0_r;
    if (M > 1.0_r) {
        const rtype M2 = M * M;
        Us_U = (2.0_r + gm1 * M2) / ((gamma + 1.0_r) * M2);
        Ms2 = (gm1 * M2 + 2.0_r) / (2.0_r * gamma * M2 - gm1);
        Ts_T = (gm1 * M2 + 2.0_r) * (2.0_r * gamma * M2 - gm1) / ((gamma + 1.0_r) * (gamma + 1.0_r) * M2);
        alpha = 1.0_r / (alpha0 * M + 1.0_r - alpha0);
        const rtype C1 = (Cd_hypersonic - C0 * Kokkos::pow(1.0_r + gm1 * gm1 / (4.0_r * gamma), exponent)) /
                         (1.0_r - gm1 / ((gamma + 1.0_r) * alpha0 * M));
        pressure = C1 * (1.0_r - alpha * Us_U);
    }
    // Continuum (C 8, C 10), times Re: Re / Re~_s = (alpha^2 Ts / T)^omega Theta_s^-p
    const rtype theta_s = Kokkos::pow(1.0_r + 0.5_r * gm1 * Ms2, exponent);
    const rtype p = (gamma + 1.0_r) / (2.0_r * gamma) - gm1 * omega / gamma;
    const rtype Re_ratio = Kokkos::pow(alpha * alpha * Ts_T, omega) * Kokkos::pow(theta_s, -p);
    const rtype root = Kokkos::sqrt(Re) + delta0 * Kokkos::sqrt(Re_ratio);
    const rtype continuum = pressure * Re + C0 * theta_s * root * root;
    // Rarefaction (C 3 - C 5) and the bridge to free-molecular flow (C 1, C 2)
    const rtype Mw = Kokkos::pow(M, 2.0_r * omega - 1.0_r);
    const rtype wall = Kokkos::pow(1.0_r + Tp_T / Ts_T, omega);
    const rtype Wr_T = Kn * Mw * Kokkos::sqrt(2.0_r / (pi * gamma)) * wall;
    const rtype Br = Kn * Kokkos::sqrt(2.0_r / (pi * gamma)) * wall * (Mw + 1.0_r);
    const rtype f_Kn = 1.0_r / ((1.0_r + Kn * (A1 + A2 * Kokkos::exp(-A3 / Kn))) * (1.0_r + alpha_hoc * Wr_T));
    // Free molecular (C 6, C 7) times s, by its series at small s where the terms cancel; Re / s = sqrt(pi) / Kn
    const rtype s = M * Kokkos::sqrt(0.5_r * gamma), s2 = s * s;
    rtype g;
    if (s < 0.3_r) {
        g = (16.0_r / 3.0_r +
             s2 * (16.0_r / 15.0_r + s2 * (-8.0_r / 105.0_r + s2 * (8.0_r / 945.0_r - s2 * 2.0_r / 2079.0_r)))) /
            Kokkos::sqrt(pi);
    } else {
        g = (1.0_r + 2.0_r * s2) * Kokkos::exp(-s2) / (s2 * Kokkos::sqrt(pi)) +
            (4.0_r * s2 * s2 + 4.0_r * s2 - 1.0_r) * Kokkos::erf(s) / (2.0_r * s2 * s);
    }
    const rtype free_molecular = (g + 2.0_r / 3.0_r * Kokkos::sqrt(pi * Tp_T)) * Kokkos::sqrt(pi) / Kn;
    const rtype B = Kokkos::pow(Br, eta);
    return (continuum * f_Kn + free_molecular * B) / (24.0_r * (1.0_r + B));
}

/**
 * @brief The drag correction f = C_D Re / 24 of a correlation that depends on
 *        the slip Reynolds number Re alone (Stokes, Schiller-Naumann).
 */
KOKKOS_INLINE_FUNCTION rtype drag_factor(const Drag drag, const rtype Re) {
    switch (drag) {
        case Drag::SCHILLER_NAUMANN:
            // C_D = 24 / Re (1 + 0.15 Re^0.687) below Re = 1000, 0.44 above
            return Re < 1000.0_r ? 1.0_r + 0.15_r * Kokkos::pow(Re, 0.687_r) : 0.44_r * Re / 24.0_r;
        default: return 1.0_r;
    }
}

/**
 * @brief Exponential integration over a step of y' = (y_eq(t) - y) / tau, with
 *        h = dt / tau frozen at the step's start. A Runge-Kutta scheme with
 *        sum b_i = 1 and sum b_i c_i = 1/2 (every integrator of order 2 or
 *        more) that integrates the stage rates
 *          y' = [decay (y_eq,0 - y_0) + forcing (y_eq(stage) - y_eq,0)] / dt,
 *        of the step's start values y_0, y_eq,0 and the stage's y_eq, gives
 *          y_1 = y_eq,1 - (y_eq,1 - y_eq,0) phi1(h) + (y_0 - y_eq,0) e^{-h},
 *        phi1(h) = (1 - e^{-h}) / h, the exact solution wherever y_eq is linear
 *        in time over the step; likewise the rates
 *          x' = y_eq,0 + carry (y_0 - y_eq,0) + drift (y_eq(stage) - y_eq,0)
 *        integrate x' = y exactly. Forward Euler, whose one stage is the
 *        step's start, is exact for constant y_eq.
 */
struct Exponential {
    rtype decay, forcing, carry, drift;

    KOKKOS_INLINE_FUNCTION explicit Exponential(const rtype h) {
        const rtype e = Kokkos::exp(-h);
        const rtype phi1 = (1.0_r - e) / h;
        decay = 1.0_r - e;
        forcing = 2.0_r * (1.0_r - phi1);
        carry = phi1;
        drift = 1.0_r - forcing / h;
    }
};

/** @brief phi1(x) = (1 - e^{-x}) / x, 1 at x = 0. */
KOKKOS_INLINE_FUNCTION rtype phi1(const rtype x) { return x > 0.0_r ? -Kokkos::expm1(-x) / x : 1.0_r; }

/**
 * @brief Exponentials of the sum that approximates the Basset kernel,
 *        1 / sqrt(t) = sum_k a_k e^{-lambda_k t}, the trapezoidal rule on
 *        1 / sqrt(t) = pi^{-1/2} int e^{s/2} exp(-e^s t) ds at the nodes
 *        s_k = (k / 2 - 7) ln 10, the slowest weighted with the integral
 *        below it. In units of a time t_ref, within 7.3e-4 of 1 / sqrt(t)
 *        from t = 1e-6 to 1e3.
 */
inline constexpr uint32_t BASSET_MODES = 29;

/**
 * @brief Rates lambda_k t_ref and weights a_k sqrt(t_ref) of the Basset kernel's exponentials (BASSET_MODES).
 */
inline void basset_exponentials(rtype * rate, rtype * weight) {
    const double h = 0.5 * std::log(10.0), root_pi = std::sqrt(std::numbers::pi);
    for (uint32_t k = 0; k < BASSET_MODES; k++) {
        const double s = (0.5 * k - 7.0) * std::log(10.0);
        rate[k] = static_cast<rtype>(std::exp(s));
        weight[k] = static_cast<rtype>((k == 0 ? 0.5 * h + 2.0 : h) * std::exp(0.5 * s) / root_pi);
    }
}

/**
 * @brief The decay a and frequency b of the inviscid unsteady kernel of a sphere at the slip Mach number M,
 *        K = (c / R) e^{-a c t / R} cos(b c t / R): a = b = 1 at M = 0 (Longhorn 1952), and the fit of Behrendt
 *        et al. (Phys. Fluids 34, 016108, 2022, eq. 9) to the kernels of Parmar et al. (2008) up to M = 0.6,
 *        held at its value there above. Its integral is the added-mass coefficient a / (a^2 + b^2).
 */
KOKKOS_INLINE_FUNCTION void unsteady_kernel(const rtype M, rtype & a, rtype & b) {
    const rtype m = Kokkos::fmin(Kokkos::fmax(M, 0.0_r), 0.6_r);
    a = 1.0_r - m * (0.23_r + 1.47_r * m);
    b = 1.0_r - m * (0.10_r + 1.74_r * m);
}

/** @brief phi1(x) = (1 - e^{-x}) / x of a complex x, by its series at small |x|. */
KOKKOS_INLINE_FUNCTION Kokkos::complex<rtype> phi1(const Kokkos::complex<rtype> x) {
    if (Kokkos::abs(x) < 0.1_r) {
        return 1.0_r -
               x * (0.5_r - x * (1.0_r / 6.0_r -
                                 x * (1.0_r / 24.0_r -
                                      x * (1.0_r / 120.0_r - x * (1.0_r / 720.0_r - x * (1.0_r / 5040.0_r - x / 40320.0_r))))));
    }
    return (1.0_r - Kokkos::exp(-x)) / x;
}

/**
 * @brief The step dt / tau above which a relaxation is integrated
 *        exponentially, and at or below which explicitly, at the integrator's order.
 */
inline constexpr rtype EXPONENTIAL_ABOVE = 1.0_r;

/**
 * @brief Solid spheres of one diameter and density in a single gas: the
 *        right-hand sides of dx/dt, dv/dt and, with heat transfer, dT_p/dt from
 *        the gas state at the particle.
 *
 * The velocity relaxes to the gas velocity u in tau = (rho_p + C_A rho) d^2 /
 * (18 mu f), C_A = 1/2 with added mass and 0 without, and the other forces
 * give an acceleration a: dv/dt = (u - v) / tau + a. The temperature relaxes to
 * the gas temperature T in tau_T = rho_p c_p d^2 / (6 k Nu), with the Nusselt
 * number of Ranz and Marshall. A relaxation whose dt / tau is at most
 * EXPONENTIAL_ABOVE is integrated at the integrator's order; above, it is
 * integrated exponentially (Exponential) toward its equilibrium u + tau a
 * (respectively T), so that the flow's step never depends on tau.
 *
 * The Basset history force per volume is (9 / d) sqrt(rho mu / pi) I, with
 * I = int dw(s) / sqrt(t - s) over the path of the slip w = u - v, from the
 * particle's first step (where w jumps from 0 to its starting slip). With the
 * kernel's exponentials (basset_exponentials), I = sum_k a_k z_k, z_k =
 * int e^{-lambda_k (t - s)} dw(s), which each particle keeps (History) at the
 * start of its last step, the slip there, and t_ref, its Stokes relaxation
 * time at its first step. w is taken linear in time over each step, so
 * z_k advances exactly. Within a step, I at a stage a time tau_s past the
 * step's start is sum_k a_k [phi1(lambda_k dt) z_k + phi1(lambda_k tau_s)
 * (w - w_0)]: the history before the step, decaying over the step, by its
 * mean over the step, which every integrator integrates exactly into v and
 * which stays bounded in the impulsive start, and the step's own slip change.
 *
 * The inviscid unsteady force of compressible flow per volume (Parmar et al. 2011, Behrendt et al. 2022) is
 * int K(t - s) [D(rho u)/Dt - d(rho v)/dt](s) ds, with the kernel of unsteady_kernel at the gas's sound speed c
 * and the slip Mach number, D(rho u)/Dt = d(rho u)/dt + rho (w . grad) u along the path. The kernel is one
 * complex exponential, Re[lambda e^{-sigma t}], lambda = 2 c / d and sigma = (a - i b) lambda, so the gas's part
 * is one complex vector z per particle (Unsteady), which advances exactly over each step with rho u and
 * rho linear in time along it, at the step's start rate and frequency. Within a step a stage a time tau_s
 * past its start sees e^{-sigma tau_s} z plus the step's own gas change. The particle's own part,
 * -rho dv/dt, is taken instantaneous: the kernel's integral C_M = a / (a^2 + b^2), at least 1/2, adds
 * C_M rho to the inertia as the added mass does, which keeps light particles stable at any step.
 */
struct Solid {
    rtype diameter = 0.0;
    rtype density = 0.0;
    Drag drag = Drag::STOKES;
    rtype gravity[N_DIM] = {};
    rtype gas_gravity[N_DIM] = {};  // of [source], in the fluid acceleration of the added mass
    bool pressure_gradient = false;
    bool added_mass = false;
    bool lift = false;
    bool thermophoresis = false;
    rtype conductivity = 0.0;   // of the particle, for thermophoresis
    rtype specific_heat = 0.0;  // 0: no heat transfer
    bool energy_state = false;  // with heat transfer: the block holds e = c_p T_p + |v|^2 / 2 in place of T_p
    bool history = false;
    rtype history_rate[BASSET_MODES] = {};    // lambda_k t_ref
    rtype history_weight[BASSET_MODES] = {};  // a_k sqrt(t_ref)
    bool unsteady = false;                    // the compressible inviscid unsteady force, in place of added_mass
    Euler gas;
    RotatingFrame frame;  // velocities are relative to it: Coriolis and centrifugal accelerations

    /**
     * @brief The apparent acceleration of a body at x moving at v in the frame, a_c(x) - 2 omega x v (zero
     *        without a frame): it acts on the particle alone, as gravity does, and the gas does not receive it.
     */
    KOKKOS_INLINE_FUNCTION void apparent(const rtype * x, const rtype * v, rtype * b) const {
        rtype f[N_DIM];
        frame.centrifugal(x, b);
        frame.coriolis(v, f);
        FOR_I_DIM b[i] += f[i];
    }

    /** @brief The values each particle keeps for the history force: z_k (N_DIM each), w at T_LAST, T_LAST, t_ref (0 before the first step). */
    enum History : uint32_t { Z = 0, W_LAST = N_DIM * BASSET_MODES, T_LAST = W_LAST + N_DIM, T_REF = T_LAST + 1 };

    /** @brief Add the Basset history force. */
    void enable_history() {
        history = true;
        basset_exponentials(history_rate, history_weight);
    }

    /**
     * @brief The values each particle keeps for the inviscid unsteady force, from unsteady_at(): z (real then
     *        imaginary parts, N_DIM each), then at IU_T, the last step's start, rho u, v and rho (w . grad) u
     *        (N_DIM each), rho, sigma (real and imaginary) and lambda (0 before the first step).
     */
    enum Unsteady : uint32_t { IU_Z = 0, IU_MOMENTUM = 2 * N_DIM, IU_V = 3 * N_DIM, IU_CONVECTIVE = 4 * N_DIM,
                               IU_RHO = 5 * N_DIM, IU_SIGMA = IU_RHO + 1, IU_LAMBDA = IU_SIGMA + 2, IU_T = IU_LAMBDA + 1,
                               IU_SIZE = IU_T + 1 };

    /** @brief The vectors of Unsteady, which turn with the particle: z (two), rho u, v, rho (w . grad) u. */
    static constexpr uint32_t IU_VECTORS = 5;

    /** @brief Values per particle the history force keeps. */
    KOKKOS_INLINE_FUNCTION uint32_t n_history() const { return unsteady_at() + (unsteady ? uint32_t(IU_SIZE) : 0U); }

    /** @brief Where the values of the inviscid unsteady force start among the history values. */
    KOKKOS_INLINE_FUNCTION uint32_t unsteady_at() const { return history ? T_REF + 1 : 0; }

    /**
     * @brief The gas's part of the inviscid unsteady force per volume, f (N_DIM), at a stage at time t of a
     *        particle at velocity v in gas W with gradients G, from its Unsteady values h, which the first
     *        stage of a step advances to the step's start; returns the added-mass coefficient C_M of the
     *        particle's own part.
     */
    KOKKOS_INLINE_FUNCTION rtype unsteady_force(const rtype * W, const rtype * G, const rtype * v, const bool first,
                                                const rtype t, rtype * h, rtype * f) const {
        using Complex = Kokkos::complex<rtype>;
        const rtype rho = W[0];
        const rtype c = Kokkos::sqrt(gas.gamma * W[N_DIM + 1] / rho);
        rtype w[N_DIM], n[N_DIM], slip2 = 0.0_r;
        FOR_I_DIM {
            w[i] = W[1 + i] - v[i];
            slip2 += w[i] * w[i];
        }
        FOR_I_DIM {
            n[i] = 0.0_r;
            for (uint8_t k = 0; k < N_DIM; k++) n[i] += w[k] * G[(1 + i) * N_DIM + k];
            n[i] *= rho;
        }
        rtype a, b;
        unsteady_kernel(Kokkos::sqrt(slip2) / c, a, b);
        // The gas's change since the last step's start: d(rho u) - v d(rho) + rho (w . grad) u dt, the means of v
        // and the convective term over the interval
        const auto change = [&](const uint32_t i, const rtype elapsed) {
            return rho * W[1 + i] - h[IU_MOMENTUM + i] - 0.5_r * (v[i] + h[IU_V + i]) * (rho - h[IU_RHO]) +
                   0.5_r * elapsed * (n[i] + h[IU_CONVECTIVE + i]);
        };
        const bool started = h[IU_LAMBDA] > 0.0_r;
        if (first && (!started || t != h[IU_T])) {
            if (!started) {
                FOR_I_DIM h[IU_Z + i] = h[IU_Z + N_DIM + i] = 0.0_r;
            } else {
                const rtype elapsed = t - h[IU_T];
                const Complex x = Complex(h[IU_SIGMA], h[IU_SIGMA + 1]) * elapsed;
                const Complex decay = Kokkos::exp(-x), gain = h[IU_LAMBDA] * phi1(x);
                FOR_I_DIM {
                    const Complex z = decay * Complex(h[IU_Z + i], h[IU_Z + N_DIM + i]) + gain * change(i, elapsed);
                    h[IU_Z + i] = z.real();
                    h[IU_Z + N_DIM + i] = z.imag();
                }
            }
            const rtype lambda = 2.0_r * c / diameter;
            FOR_I_DIM {
                h[IU_MOMENTUM + i] = rho * W[1 + i];
                h[IU_V + i] = v[i];
                h[IU_CONVECTIVE + i] = n[i];
            }
            h[IU_RHO] = rho;
            h[IU_SIGMA] = a * lambda;
            h[IU_SIGMA + 1] = -b * lambda;
            h[IU_LAMBDA] = lambda;
            h[IU_T] = t;
        }
        const rtype since = t - h[IU_T];
        const Complex x = Complex(h[IU_SIGMA], h[IU_SIGMA + 1]) * since;
        const Complex decay = Kokkos::exp(-x), gain = h[IU_LAMBDA] * phi1(x);
        FOR_I_DIM f[i] = (decay * Complex(h[IU_Z + i], h[IU_Z + N_DIM + i]) + gain * change(i, since)).real();
        return a / (a * a + b * b);
    }

    /**
     * @brief The values the first stage of a step keeps per particle: its
     *        velocity v, the gas velocity u, the acceleration a, tau, dt, then
     *        with heat transfer T_p, T and tau_T.
     */
    enum Start : uint32_t { V = 0, U = N_DIM, A = 2 * N_DIM, TAU = 3 * N_DIM, DT = 3 * N_DIM + 1, TP = 3 * N_DIM + 2,
                            T = 3 * N_DIM + 3, TAU_T = 3 * N_DIM + 4 };

    KOKKOS_INLINE_FUNCTION bool heated() const { return specific_heat > 0.0_r; }

    /**
     * @brief The temperature of a heated particle whose block values from its velocity on are y: y[N_DIM]
     *        itself, or with energy_state (c_p T_p + |v|^2 / 2) of it.
     */
    KOKKOS_INLINE_FUNCTION rtype temperature(const rtype * y) const {
        if (!energy_state) return y[N_DIM];
        rtype v2 = 0.0_r;
        FOR_I_DIM v2 += y[i] * y[i];
        return (y[N_DIM] - 0.5_r * v2) / specific_heat;
    }

    /** @brief The block value after the velocity v of a heated particle at temperature Tp (inverse of temperature()). */
    KOKKOS_INLINE_FUNCTION rtype thermal_value(const rtype * v, const rtype Tp) const {
        if (!energy_state) return Tp;
        rtype v2 = 0.0_r;
        FOR_I_DIM v2 += v[i] * v[i];
        return specific_heat * Tp + 0.5_r * v2;
    }

    /** @brief The mass of one particle. */
    KOKKOS_INLINE_FUNCTION rtype mass() const {
        return density * Kokkos::numbers::pi_v<rtype> / 6.0_r * diameter * diameter * diameter;
    }

    /**
     * @brief What a particle with block values y from its velocity on, and stage rates rate (of rates()),
     *        gives the gas per unit time: mass, momentum and total energy, out[0, N_CONSERVATIVE). The gas
     *        receives the opposite of the particle's change less gravity's: -m (dv/dt - g) and -m (de/dt - g . v),
     *        e = c_p T_p + |v|^2 / 2 (energy_state; without heat transfer only the kinetic part). In a rotating
     *        frame g includes the apparent acceleration of the particle at x (apparent()), whose Coriolis part
     *        does no work.
     */
    KOKKOS_INLINE_FUNCTION void exchange(const rtype * x, const rtype * y, const rtype * rate, rtype * out) const {
        const rtype m = mass();
        rtype work = 0.0_r, gravity_work = 0.0_r, g[N_DIM];
        FOR_I_DIM g[i] = gravity[i];
        if (frame.on) {
            rtype b[N_DIM];
            apparent(x, y, b);
            FOR_I_DIM g[i] += b[i];
        }
        out[0] = 0.0_r;
        FOR_I_DIM {
            out[1 + i] = -m * (rate[N_DIM + i] - g[i]);
            work += y[i] * rate[N_DIM + i];
            gravity_work += y[i] * g[i];
        }
        out[N_DIM + 1] = -m * ((heated() ? rate[2 * N_DIM] : work) - gravity_work);
    }

    /** @brief Whether the forces read the gradients of the gas state. */
    KOKKOS_INLINE_FUNCTION bool reads_gradients() const { return pressure_gradient || added_mass || lift || thermophoresis || unsteady; }

    /** @brief Values per particle that the first stage of a step keeps. */
    KOKKOS_INLINE_FUNCTION uint32_t n_start() const { return heated() ? TAU_T + 1 : DT + 1; }

    /** @brief The relaxation times of a particle's velocity and temperature, and its acceleration by the other forces. */
    struct Response {
        rtype tau;
        rtype a[N_DIM];
        rtype tau_T;
    };

    /**
     * @brief The history integral I (N_DIM) at a stage at time t of a step of
     *        dt, of a particle at velocity v in gas W, from its History h, which
     *        the first stage of a step advances to the step's start.
     */
    KOKKOS_INLINE_FUNCTION void history_integral(const rtype * W, const rtype * v, const rtype dt, const bool first,
                                                 const rtype t, rtype * h, rtype * I) const {
        rtype w[N_DIM];
        FOR_I_DIM w[i] = W[1 + i] - v[i];
        if (first && !(h[T_REF] > 0.0_r)) {
            const rtype mu = gas.viscosity(W[N_DIM + 1] / (W[0] * gas.R));
            h[T_REF] = density * diameter * diameter / (18.0_r * mu);
            for (uint32_t k = 0; k < BASSET_MODES; k++) FOR_I_DIM h[Z + N_DIM * k + i] = w[i];
            FOR_I_DIM h[W_LAST + i] = w[i];
            h[T_LAST] = t;
        } else if (first && t != h[T_LAST]) {
            const rtype elapsed = (t - h[T_LAST]) / h[T_REF];
            for (uint32_t k = 0; k < BASSET_MODES; k++) {
                const rtype x = history_rate[k] * elapsed, decay = Kokkos::exp(-x), ramp = phi1(x);
                FOR_I_DIM h[Z + N_DIM * k + i] = decay * h[Z + N_DIM * k + i] + ramp * (w[i] - h[W_LAST + i]);
            }
            FOR_I_DIM h[W_LAST + i] = w[i];
            h[T_LAST] = t;
        }
        const rtype t_ref = h[T_REF], step = dt / t_ref, since = (t - h[T_LAST]) / t_ref;
        FOR_I_DIM I[i] = 0.0_r;
        for (uint32_t k = 0; k < BASSET_MODES; k++) {
            const rtype before = phi1(history_rate[k] * step), recent = phi1(history_rate[k] * since);
            FOR_I_DIM I[i] += history_weight[k] * (before * h[Z + N_DIM * k + i] + recent * (w[i] - h[W_LAST + i]));
        }
        const rtype scale = 1.0_r / Kokkos::sqrt(t_ref);
        FOR_I_DIM I[i] *= scale;
    }

    /**
     * @brief The response of a particle at velocity v and temperature Tp to
     *        the gas state W = [rho, u, p] with gradients G (G[k N_DIM + d] =
     *        dW_k/dx_d), which only the forces of reads_gradients() read, at the position x.
     */
    KOKKOS_INLINE_FUNCTION Response response(const rtype * W, const rtype * G, const rtype * x, const rtype * v,
                                             const rtype Tp, const rtype * basset = nullptr,
                                             const rtype * inviscid = nullptr) const {
        const rtype T_gas = W[N_DIM + 1] / (W[0] * gas.R);
        const rtype mu = gas.viscosity(T_gas);
        Response r = motion(W, G, x, v, Tp, T_gas, mu, gas.conductivity(mu), gas.gamma, diameter, basset, inviscid);
        r.tau_T = 0.0_r;
        if (heated()) {
            const rtype Re = reynolds(W, v, mu, diameter);
            const rtype Nu = 2.0_r + 0.6_r * Kokkos::sqrt(Re) * Kokkos::cbrt(gas.Pr);
            r.tau_T = density * specific_heat * diameter * diameter / (6.0_r * gas.conductivity(mu) * Nu);
        }
        return r;
    }

    /** @brief The slip Reynolds number rho |u - v| d / mu of a sphere of diameter d at velocity v in gas W. */
    KOKKOS_INLINE_FUNCTION static rtype reynolds(const rtype * W, const rtype * v, const rtype mu, const rtype d) {
        rtype slip2 = 0.0_r;
        FOR_I_DIM slip2 += (W[1 + i] - v[i]) * (W[1 + i] - v[i]);
        return W[0] * Kokkos::sqrt(slip2) * d / mu;
    }

    /**
     * @brief The relaxation time of the velocity and the acceleration by the other forces (tau_T unset) of a
     *        sphere of diameter d, at position x, velocity v and temperature Tp, in gas W of temperature T_gas,
     *        viscosity mu, conductivity k_gas, and heat capacity ratio gamma, with gradients G, and the history
     *        integral basset (N_DIM) if any, and the gas's part of the inviscid unsteady force inviscid (N_DIM, then
     *        the added-mass coefficient of the particle's part; unsteady_force()) if any. In a rotating frame the
     *        centrifugal acceleration acts as gravity does (on the particle, its buoyancy and its added mass) and the
     *        Coriolis acceleration -2 omega x v on the particle with its added mass. The inviscid unsteady force
     *        sees the relative acceleration of gas and particle in the inertial frame, in which the centrifugal
     *        parts cancel and the Coriolis parts leave 2 omega x (u - v).
     */
    KOKKOS_INLINE_FUNCTION Response motion(const rtype * W, const rtype * G, const rtype * x, const rtype * v,
                                           const rtype Tp, const rtype T_gas, const rtype mu, const rtype k_gas,
                                           const rtype gamma, const rtype d, const rtype * basset = nullptr,
                                           const rtype * inviscid = nullptr) const {
        const rtype rho = W[0], p = W[N_DIM + 1];
        const rtype pi = Kokkos::numbers::pi_v<rtype>;
        rtype slip[N_DIM], slip2 = 0.0_r;
        FOR_I_DIM {
            slip[i] = W[1 + i] - v[i];
            slip2 += slip[i] * slip[i];
        }
        const rtype speed = Kokkos::sqrt(slip2);
        const rtype Re = rho * speed * d / mu;
        // The mean free path over the diameter
        const rtype c = Kokkos::sqrt(gamma * p / rho);
        const rtype Kn = mu / (rho * c * d) * Kokkos::sqrt(0.5_r * pi * gamma);
        rtype f;
        if (drag == Drag::SINGH) {
            f = singh_drag_factor(Re, speed / c, Kn, Tp / T_gas, gamma);
        } else {
            f = drag_factor(drag, Re);
        }
        const rtype C_A = added_mass ? 0.5_r : 0.0_r;
        const rtype C_M = inviscid ? inviscid[N_DIM] : 0.0_r;
        const rtype mass = density + (C_A + C_M) * rho;  // per volume, with the added mass
        Response r;
        r.tau = mass * d * d / (18.0_r * mu * f);
        r.tau_T = 0.0_r;
        // Per volume: gravity, buoyancy or the pressure gradient, the fluid acceleration of the added mass, lift
        rtype force[N_DIM];
        FOR_I_DIM {
            const rtype dp = reads_gradients() ? G[(N_DIM + 1) * N_DIM + i] : 0.0_r;
            force[i] = density * gravity[i] + (pressure_gradient ? -dp : -rho * gravity[i]) +
                       C_A * (rho * gas_gravity[i] - dp);
        }
        if (lift) {
            // Saffman: F / V_p = 1.615 (6 / (pi d)) sqrt(rho mu / |w|) (u - v) x w
            const auto du = [&](const int i, const int k) { return G[(1 + i) * N_DIM + k]; };
            rtype w[3] = {0.0_r, 0.0_r, du(1, 0) - du(0, 1)};
            if constexpr (N_DIM == 3) {
                w[0] = du(2, 1) - du(1, 2);
                w[1] = du(0, 2) - du(2, 0);
            }
            const rtype w_norm = Kokkos::sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
            if (w_norm > 0.0_r) {
                const rtype k = 1.615_r * 6.0_r / (pi * d) * Kokkos::sqrt(rho * mu / w_norm);
                const rtype s[3] = {slip[0], slip[1], N_DIM == 3 ? slip[N_DIM - 1] : 0.0_r};
                const rtype cross[3] = {s[1] * w[2] - s[2] * w[1], s[2] * w[0] - s[0] * w[2], s[0] * w[1] - s[1] * w[0]};
                FOR_I_DIM force[i] += k * cross[i];
            }
        }
        if (basset) {
            const rtype k = 9.0_r / d * Kokkos::sqrt(rho * mu / pi);
            FOR_I_DIM force[i] += k * basset[i];
        }
        if (inviscid) {
            FOR_I_DIM force[i] += inviscid[i];
            if (frame.on) {
                // C_M rho 2 omega x (u - v), less the share of the Coriolis acceleration of v added below
                rtype coriolis[N_DIM];
                frame.coriolis(W + 1, coriolis);
                FOR_I_DIM force[i] -= C_M * rho * coriolis[i];
            }
        }
        if (frame.on) {
            rtype a_c[N_DIM];
            frame.centrifugal(x, a_c);
            const rtype weight = density + C_A * rho - (pressure_gradient ? 0.0_r : rho);
            FOR_I_DIM force[i] += weight * a_c[i];
        }
        if (thermophoresis) {
            // Talbot et al.: F / V_p = -36 mu nu C_s (K + C_t Kn_T) / ((1 + 3 C_m Kn_T)(1 + 2 K + 2 C_t Kn_T) d^2)
            // grad T / T, K = k_gas / k_p, Kn_T = 2 lambda / d, and grad T / T = grad p / p - grad rho / rho
            constexpr rtype C_s = 1.17_r, C_t = 2.18_r, C_m = 1.14_r;
            const rtype K = k_gas / conductivity, Kn_T = 2.0_r * Kn;
            const rtype coefficient = -36.0_r * mu * mu / rho * C_s * (K + C_t * Kn_T) /
                                      ((1.0_r + 3.0_r * C_m * Kn_T) * (1.0_r + 2.0_r * K + 2.0_r * C_t * Kn_T) * d * d);
            FOR_I_DIM force[i] += coefficient * (G[(N_DIM + 1) * N_DIM + i] / p - G[i] / rho);
        }
        FOR_I_DIM r.a[i] = force[i] / mass;
        if (frame.on) {
            rtype coriolis[N_DIM];
            frame.coriolis(v, coriolis);
            FOR_I_DIM r.a[i] += coriolis[i];
        }
        return r;
    }

    /**
     * @brief The rates of a stage: dx/dt into rate[0, N_DIM), dv/dt into
     *        rate[N_DIM, 2 N_DIM) and with heat transfer dT_p/dt (with
     *        energy_state de/dt = c_p dT_p/dt + v . dv/dt) into rate[2 N_DIM], of a particle whose velocity (then temperature) is
     *        y, in gas W with gradients G, for a step dt. The first stage of a
     *        step (its start) writes start (n_start() values), which every
     *        stage reads: the relaxation times there decide which relaxations
     *        are exponential over the step. x is the particle's position.
     *        With the history force, history_values is the particle's
     *        History and t the stage time; without one (null), no history
     *        force. Likewise unsteady_values, the particle's Unsteady values,
     *        for the inviscid unsteady force.
     */
    KOKKOS_INLINE_FUNCTION void rates(const rtype * W, const rtype * G, const rtype * x, const rtype * y, const rtype dt,
                                      const bool first, rtype * start, rtype * rate, rtype * history_values = nullptr,
                                      const rtype t = 0.0_r, rtype * unsteady_values = nullptr) const {
        const rtype T_gas = W[N_DIM + 1] / (W[0] * gas.R);
        const rtype Tp = heated() ? temperature(y) : T_gas;
        rtype basset[N_DIM], inviscid[N_DIM + 1];
        const bool with_history = history && history_values, with_unsteady = unsteady && unsteady_values;
        if (with_history) history_integral(W, y, dt, first, t, history_values, basset);
        if (with_unsteady) inviscid[N_DIM] = unsteady_force(W, G, y, first, t, unsteady_values, inviscid);
        const Response r = response(W, G, x, y, Tp, with_history ? basset : nullptr, with_unsteady ? inviscid : nullptr);
        const rtype * u = W + 1;
        if (first) {
            FOR_I_DIM {
                start[V + i] = y[i];
                start[U + i] = u[i];
                start[A + i] = r.a[i];
            }
            start[TAU] = r.tau;
            start[DT] = dt;
            if (heated()) {
                start[TP] = Tp;
                start[T] = T_gas;
                start[TAU_T] = r.tau_T;
            }
        }
        const rtype h = dt / start[TAU];
        if (h > EXPONENTIAL_ABOVE) {
            const Exponential e(h);
            FOR_I_DIM {
                const rtype v_eq = u[i] + start[TAU] * r.a[i];
                const rtype v_eq0 = start[U + i] + start[TAU] * start[A + i], v0 = start[V + i];
                rate[i] = v_eq0 + e.carry * (v0 - v_eq0) + e.drift * (v_eq - v_eq0);
                rate[N_DIM + i] = (e.decay * (v_eq0 - v0) + e.forcing * (v_eq - v_eq0)) / dt;
            }
        } else {
            FOR_I_DIM {
                rate[i] = y[i];
                rate[N_DIM + i] = (u[i] - y[i]) / r.tau + r.a[i];
            }
        }
        if (heated()) {
            const rtype h_T = dt / start[TAU_T];
            if (h_T > EXPONENTIAL_ABOVE) {
                const Exponential e(h_T);
                rate[2 * N_DIM] = (e.decay * (start[T] - start[TP]) + e.forcing * (T_gas - start[T])) / dt;
            } else {
                rate[2 * N_DIM] = (T_gas - Tp) / r.tau_T;
            }
            if (energy_state) {
                rtype power = 0.0_r;
                FOR_I_DIM power += y[i] * rate[N_DIM + i];
                rate[2 * N_DIM] = specific_heat * rate[2 * N_DIM] + power;
            }
        }
    }
};

/**
 * @brief Rebound of a solid particle found a depth d past a wall of unit normal
 *        n (out of the domain) at the end of a step, from the time within the
 *        step at which it reached the wall. Over the step dt the particle moved
 *        as dv/dt = (u - v) / tau + a with u, a and tau of the step's start
 *        (Solid::Start): it reached the wall a time b before the end
 *        (the root of the distance it then travels along n), left it with the
 *        normal velocity reversed times e_n and the tangential velocity times
 *        e_t, and relaxed on for b. Exact for that motion, constant
 *        acceleration (tau -> infinity) and drag in gas at rest among it. A
 *        particle in its stiff limit (tau below the step) follows the gas
 *        within the step, and rebounds at its end. Updates the position p and
 *        the velocity v.
 */
KOKKOS_INLINE_FUNCTION void rebound(const rtype * u, const rtype * a, const rtype tau, const rtype dt, const rtype * n,
                                    const rtype d, const rtype e_n, const rtype e_t, rtype * p, rtype * v) {
    // (R - I) x for the rebound R x = e_t x_t - e_n x_n n
    const auto change = [&](const rtype * x, rtype * out) {
        rtype x_n = 0.0_r;
        FOR_I_DIM x_n += x[i] * n[i];
        FOR_I_DIM out[i] = (e_t - 1.0_r) * (x[i] - x_n * n[i]) - (e_n + 1.0_r) * x_n * n[i];
    };
    rtype v_n = 0.0_r;
    FOR_I_DIM v_n += v[i] * n[i];
    if (!(dt > 0.0_r) || tau < dt || !(v_n > 0.0_r)) {
        rtype dv[N_DIM];
        change(v, dv);
        FOR_I_DIM {
            v[i] += dv[i];
            p[i] -= (1.0_r + e_n) * d * n[i];
        }
        return;
    }
    // z = b / tau <= 1: phi1 = (1 - e^-z) / z, psi = (e^z - 1) / z, phi2 = (1 - phi1) / z, by series at small z
    const auto functions = [](const rtype z, rtype & phi1, rtype & psi, rtype & phi2) {
        if (z < 0.1_r) {
            phi1 = 1.0_r - z * (0.5_r - z * (1.0_r / 6.0_r - z * (1.0_r / 24.0_r - z / 120.0_r)));
            psi = 1.0_r + z * (0.5_r + z * (1.0_r / 6.0_r + z * (1.0_r / 24.0_r + z / 120.0_r)));
            phi2 = 0.5_r - z * (1.0_r / 6.0_r - z * (1.0_r / 24.0_r - z * (1.0_r / 120.0_r - z / 720.0_r)));
        } else {
            phi1 = -Kokkos::expm1(-z) / z;
            psi = Kokkos::expm1(z) / z;
            phi2 = (1.0_r - phi1) / z;
        }
    };
    rtype u_n = 0.0_r, a_n = 0.0_r;
    FOR_I_DIM {
        u_n += u[i] * n[i];
        a_n += a[i] * n[i];
    }
    const rtype w_n = v_n - u_n;
    // d = u_n b + w_n b psi(z) - a_n b^2 (psi phi1 - phi2)(z), from b = d / v_n
    rtype b = d / v_n, phi1, psi, phi2;
    for (int k = 0; k < 6; k++) {
        functions(Kokkos::min(b, dt) / tau, phi1, psi, phi2);
        const rtype rate = u_n + w_n * psi - a_n * b * (psi * phi1 - phi2);
        if (!(rate > 0.0_r)) break;
        b = d / rate;
    }
    b = Kokkos::min(b, dt);
    const rtype z = b / tau, decay = Kokkos::exp(-z);
    functions(z, phi1, psi, phi2);
    // The velocity at the wall is v_c = u + (v - u) e^z - a b psi; v gains (R - I) v_c e^-z and p (R - I) v_c b phi1
    rtype c[N_DIM], q[N_DIM], dv[N_DIM], dp[N_DIM];
    FOR_I_DIM {
        const rtype w = v[i] - u[i];
        c[i] = u[i] * decay + w - a[i] * b * phi1;
        q[i] = u[i] * b * phi1 + b * psi * (w - a[i] * b * phi1);
    }
    change(c, dv);
    change(q, dp);
    FOR_I_DIM {
        v[i] += dv[i];
        p[i] += dp[i];
    }
}

} // namespace particles

#endif // PARTICLE_FORCES_H
