/**
 * @file particle_breakup.h
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Secondary breakup of droplets: Taylor analogy breakup (TAB), the
 *        Kelvin-Helmholtz/Rayleigh-Taylor wave model (KH-RT), and the bursting
 *        of flashing droplets by the bubbles inside them. A parcel whose
 *        droplets break up takes the size of the children and its weight grows;
 *        the mass Kelvin-Helmholtz waves strip leaves in child parcels. Both keep
 *        mass, momentum and energy.
 * @version 0.1
 * @date 2026-12-07
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#pragma once

#include <Kokkos_Core.hpp>

#include <cstdint>

#include "particle_evaporation.h"
#include "particle_injection.h"

namespace particles {

/** @brief Secondary breakup model of droplets. */
enum class BreakupModel : uint8_t { NONE, TAB, KH_RT };

/** @brief Breakup of flashing droplets: none, or bursting by the bubbles nucleating inside them (Senda et al. 1994). */
enum class FlashBreakup : uint8_t { NONE, SENDA };

/**
 * @brief The radius the bubbles inside a liquid superheated by dT (K) reach when their volume is the fraction eps of
 *        the droplet: (3 eps / (4 pi n (1 - eps)))^(1/3), with n = 5.757e12 exp(-5.279 / dT) bubbles per m^3 of
 *        liquid (Senda et al. 1994). The droplet then bursts into droplets of this radius, whose diameter is the
 *        spacing of the bubbles (Kawano et al. 2004).
 */
KOKKOS_INLINE_FUNCTION double flash_bubble_radius(const double dT, const double eps) {
    const double n = 5.757e12 * Kokkos::exp(-5.279 / dT);
    return Kokkos::cbrt(3.0 * eps / (4.0 * Kokkos::numbers::pi_v<double> * n * (1.0 - eps)));
}

/** @brief Ids of child parcels: CHILD_ID + (parent id << 16) + the parent's count of children, exact in a double. */
inline constexpr uint64_t CHILD_ID = 1ull << 52;
inline constexpr uint32_t CHILD_COUNT_BITS = 16;

/** @brief O'Rourke and Amsden's (1987) constants of the Taylor analogy. */
namespace tab {
inline constexpr double C_F = 1.0 / 3.0, C_K = 8.0, C_D = 5.0, C_B = 0.5, K = 10.0 / 3.0;
}

/**
 * @brief The distortion y = x / (C_b r) of a droplet in the Taylor analogy, a damped oscillator
 *        y'' = (We_c - y) omega0^2 - 2 y' / t_d with We_c = C_F We / (C_k C_b), omega0^2 = C_k sigma / (rho_l r^3)
 *        and 1 / t_d = C_d mu_l / (2 rho_l r^2), integrated exactly over a time with its coefficients frozen.
 */
struct TabOscillator {
    double We_c = 0.0, inv_td = 0.0, omega = 0.0;  // omega^2 = omega0^2 - 1 / t_d^2 > 0

    /** @brief The distortion and its rate after a time t from y0 and dy0. */
    KOKKOS_INLINE_FUNCTION void at(const double t, const double y0, const double dy0, double & y, double & dy) const {
        const double a = y0 - We_c, b = (dy0 + a * inv_td) / omega, c = -b * inv_td - a * omega;
        const double e = Kokkos::exp(-t * inv_td), s = Kokkos::sin(omega * t), co = Kokkos::cos(omega * t);
        y = We_c + e * (a * co + b * s);
        dy = e * (dy0 * co + c * s);
    }

    /**
     * @brief Advance y and dy by dt. If y reaches 1 within it, return true with y = 1 and dy its rate then: the
     *        droplet breaks up. The largest distortion over the step is at its end or at the first maximum.
     */
    KOKKOS_INLINE_FUNCTION bool advance(const double dt, double & y, double & dy) const {
        const double y0 = y, dy0 = dy;
        const double a = y0 - We_c, b = (dy0 + a * inv_td) / omega, c = -b * inv_td - a * omega;
        double t_hit = -1.0, y1, dy1;
        const double pi = Kokkos::numbers::pi_v<double>;
        double theta = Kokkos::atan2(c, dy0) + 0.5 * pi;
        theta = theta - 2.0 * pi * Kokkos::floor(theta / (2.0 * pi));
        const double t_max = theta / omega;
        if (t_max <= dt) {
            at(t_max, y0, dy0, y1, dy1);
            if (y1 >= 1.0) t_hit = t_max;
        }
        if (t_hit < 0.0) {
            at(dt, y0, dy0, y1, dy1);
            if (y1 >= 1.0) t_hit = dt;
        }
        if (t_hit < 0.0) {
            y = y1;
            dy = dy1;
            return false;
        }
        // y rises through 1 in (0, t_hit]
        double lo = 0.0, hi = t_hit;
        for (int it = 0; it < 60; it++) {
            const double mid = 0.5 * (lo + hi);
            at(mid, y0, dy0, y1, dy1);
            (y1 < 1.0 ? lo : hi) = mid;
        }
        at(hi, y0, dy0, y1, dy);
        y = 1.0;
        return true;
    }
};

/** @brief The Sauter mean radius of the children of a droplet of radius r breaking up at y = 1 with rate dy. */
KOKKOS_INLINE_FUNCTION double tab_child_radius(const double r, const double dy, const double rho_l, const double sigma) {
    using namespace tab;
    return r / (1.0 + 8.0 * K / 20.0 + rho_l * r * r * r * dy * dy / sigma * (6.0 * K - 5.0) / 120.0);
}

/**
 * @brief Wavelength and growth rate of the fastest Kelvin-Helmholtz wave on a droplet of radius r in gas at relative
 *        speed U (Reitz 1987).
 */
struct KelvinHelmholtz {
    double wavelength = 0.0, rate = 0.0;

    KOKKOS_INLINE_FUNCTION KelvinHelmholtz(const double r, const double U, const double rho_g, const double rho_l,
                                           const double mu_l, const double sigma) {
        const double We_g = rho_g * U * U * r / sigma, We_l = rho_l * U * U * r / sigma, Re_l = rho_l * U * r / mu_l;
        const double Oh = Kokkos::sqrt(We_l) / Re_l, Ta = Oh * Kokkos::sqrt(We_g);
        wavelength = 9.02 * r * (1.0 + 0.45 * Kokkos::sqrt(Oh)) * (1.0 + 0.4 * Kokkos::pow(Ta, 0.7)) /
                     Kokkos::pow(1.0 + 0.87 * Kokkos::pow(We_g, 1.67), 0.6);
        rate = (0.34 + 0.38 * Kokkos::pow(We_g, 1.5)) / ((1.0 + Oh) * (1.0 + 1.4 * Kokkos::pow(Ta, 0.6))) *
               Kokkos::sqrt(sigma / (rho_l * r * r * r));
    }
};

/**
 * @brief Wave number and growth rate of the fastest Rayleigh-Taylor wave on the front of a droplet decelerated at g
 *        relative to the gas.
 */
struct RayleighTaylor {
    double wavenumber = 0.0, rate = 0.0;

    KOKKOS_INLINE_FUNCTION RayleighTaylor(const double g, const double rho_g, const double rho_l, const double sigma) {
        const double drive = g * (rho_l - rho_g);
        wavenumber = Kokkos::sqrt(drive / (3.0 * sigma));
        rate = Kokkos::sqrt(2.0 / (3.0 * Kokkos::sqrt(3.0) * sigma) * drive * Kokkos::sqrt(drive) / (rho_l + rho_g));
    }
};

/**
 * @brief Secondary breakup of droplets. TAB (O'Rourke and Amsden 1987): the distortion y of the Taylor analogy,
 *        kept per droplet with its rate, breaks a droplet up when it reaches 1, into children whose radius is drawn
 *        from the distribution by mass of their Sauter mean radius (a chi-squared distribution of 6 degrees of
 *        freedom by mass), from counter-based random numbers keyed by the seed and the parcel's id and state. KH-RT
 *        (Reitz 1987; Beale and Reitz 1999): the fastest Kelvin-Helmholtz wave strips a droplet toward B0 times its
 *        wavelength, dr/dt = -(r - B0 Lambda) / tau, tau = 3.726 B1 r / (Lambda Omega); a Rayleigh-Taylor wave
 *        shorter than the diameter, growing for longer than C_tau / Omega_RT (the time kept per droplet), breaks it
 *        into children of half its wavelength, pi C_RT / K_RT. The stripped mass accumulates (kept per droplet, as a
 *        fraction of its mass) and leaves as a child parcel of droplets of radius B0 Lambda once it reaches
 *        shed_fraction of the droplet's mass when it began to be stripped; child parcels strip in place. Flash
 *        breakup (Senda et al. 1994; Kawano et al. 2004): in a droplet above its boiling temperature the bubbles grow
 *        at the inertial (Rayleigh) rate (2/3 (p_sat(T_p) - p) / rho_l)^(1/2) from nothing (their radius kept per
 *        droplet), and when their volume reaches the critical void fraction the droplet bursts into droplets of the
 *        bubbles' spacing.
 */
struct Breakup {
    BreakupModel model = BreakupModel::NONE;
    FlashBreakup flash = FlashBreakup::NONE;
    double B0 = 0.61, B1 = 40.0, C_RT = 0.1, C_tau = 1.0, shed_fraction = 0.03, void_fraction = 0.55;
    uint64_t seed = 0;

    KOKKOS_INLINE_FUNCTION bool active() const { return model != BreakupModel::NONE || flash != FlashBreakup::NONE; }

    /** @brief KH-RT's state: Rayleigh-Taylor growth time, stripped fraction, mass when stripping began, children. */
    enum KhState : uint32_t { T_RT, STRIPPED, M_REF, CHILDREN, N_KH_STATE };

    /** @brief Values of the model each droplet keeps: TAB's distortion and its rate, KH-RT's KhState. */
    KOKKOS_INLINE_FUNCTION uint32_t n_model_state() const {
        return model == BreakupModel::TAB ? 2u : model == BreakupModel::KH_RT ? uint32_t(N_KH_STATE) : 0u;
    }

    /** @brief Values each droplet keeps: the model's, then, with flash breakup, the radius of its bubbles. */
    KOKKOS_INLINE_FUNCTION uint32_t n_state() const { return n_model_state() + (flash != FlashBreakup::NONE ? 1u : 0u); }

    /** @brief Clear the model's state of a droplet that burst, but for its count of children (they keep their ids). */
    KOKKOS_INLINE_FUNCTION void reset_model_state(rtype * state) const {
        for (uint32_t k = 0; k < n_model_state(); k++) {
            if (model != BreakupModel::KH_RT || k != CHILDREN) state[k] = 0.0_r;
        }
    }

    /** @brief Whether the parcel id with that many children sheds child parcels (children strip in place). */
    KOKKOS_INLINE_FUNCTION static bool sheds(const uint64_t id, const double children) {
        return id < (CHILD_ID >> CHILD_COUNT_BITS) && children < double((1u << CHILD_COUNT_BITS) - 1);
    }

    /** @brief The id of the parcel id's child after that many. */
    KOKKOS_INLINE_FUNCTION static uint64_t child_id(const uint64_t id, const double children) {
        return CHILD_ID + (id << CHILD_COUNT_BITS) + static_cast<uint64_t>(children);
    }

    /**
     * @brief What breakup does to a parcel: its droplets' values times scale and its weight over it (they break
     *        up), or, if shed > 0, a child parcel of droplets of child times their mass that takes the fraction shed
     *        of the parcel's mass, the parcel's droplets keeping 1 - shed of theirs.
     */
    struct Split {
        double scale = 1.0, child = 0.0, shed = 0.0;
    };

    /** @brief The draw of the children's radius of the uniform numbers of r: the radius by mass up to r_max. */
    KOKKOS_INLINE_FUNCTION static double draw_radius(const Random & random, const double r32, const double r_max) {
        // Gamma(4, r32 / 3): the sum of four exponentials; draws above the parent's radius are drawn again
        for (uint32_t k = 0; k < 8; k++) {
            double product = 1.0;
            for (uint32_t j = 0; j < 4; j++) product *= 1.0 - random.uniform(4 * k + j);
            const double r = -r32 / 3.0 * Kokkos::log(product);
            if (r <= r_max) return r;
        }
        return r32;
    }

    /**
     * @brief Breakup over the step dt of the droplet with block values y and state of the parcel id, in gas of
     *        density rho_g and pressure p at relative speed U that decelerates it at g. A shed is left to the caller,
     *        which then calls shed(): the state keeps the stripped mass until a child parcel takes it.
     */
    KOKKOS_INLINE_FUNCTION Split apply(const Droplet & drop, const rtype * y, const double rho_g, const double p,
                                       const double U, const double g, const double dt, const uint64_t id,
                                       rtype * state) const {
        const double M = static_cast<double>(y[Droplet::MASS]);
        Split split;
        if (!active() || !(M >= drop.minimum_mass) || !(M > 0.0) || !(dt > 0.0)) return split;
        const double Tp = Kokkos::fmin(drop.temperature(y), drop.liquid.critical_temperature);
        const double rho_l = drop.liquid.density_at(Tp);
        const double r = 0.5 * drop.diameter_of(M, Tp);
        if (flash != FlashBreakup::NONE) {
            const double r_burst = flash_burst(drop.liquid, Tp, rho_l, r, p, dt, state[n_model_state()]);
            if (r_burst < r) {
                reset_model_state(state);
                const double q = r_burst / r;
                split.scale = q * q * q;
                return split;
            }
        }
        if (model == BreakupModel::NONE) return split;
        const double sigma = drop.liquid.surface_tension_at(Tp), mu_l = drop.liquid.viscosity_at(Tp);
        double r_new = r;
        if (model == BreakupModel::TAB) {
            using namespace tab;
            TabOscillator o;
            const double omega0_2 = C_K * sigma / (rho_l * r * r * r);
            o.inv_td = 0.5 * C_D * mu_l / (rho_l * r * r);
            const double omega2 = omega0_2 - o.inv_td * o.inv_td;
            double ys = static_cast<double>(state[0]), dys = static_cast<double>(state[1]);
            if (!(omega2 > 0.0)) {
                // Overdamped droplets do not oscillate and do not break up
                state[0] = state[1] = 0.0_r;
                return split;
            }
            o.omega = Kokkos::sqrt(omega2);
            o.We_c = C_F / (C_K * C_B) * rho_g * U * U * r / sigma;
            if (!o.advance(dt, ys, dys)) {
                state[0] = static_cast<rtype>(ys);
                state[1] = static_cast<rtype>(dys);
                return split;
            }
            const double r32 = tab_child_radius(r, dys, rho_l, sigma);
            const uint64_t bits = Kokkos::bit_cast<uint64_t>(M);
            r_new = draw_radius(Random(seed, MAX_INJECTORS, id ^ Random::mix(bits)), r32, r);
            state[0] = state[1] = 0.0_r;
        } else {
            const RayleighTaylor rt(g, rho_g, rho_l, sigma);
            const double r_rt = Kokkos::numbers::pi_v<double> * C_RT / rt.wavenumber;
            double t_rt = r_rt < r ? static_cast<double>(state[T_RT]) + dt : 0.0;
            if (r_rt < r && t_rt > C_tau / rt.rate) {
                r_new = r_rt;
                t_rt = 0.0;
                state[STRIPPED] = state[M_REF] = 0.0_r;
            } else {
                const KelvinHelmholtz kh(r, U, rho_g, rho_l, mu_l, sigma);
                const double r_c = B0 * kh.wavelength;
                const double tau = 3.726 * B1 * r / (kh.wavelength * kh.rate);
                if (!sheds(id, static_cast<double>(state[CHILDREN]))) {
                    if (U > 0.0 && r_c < r) r_new = r_c + (r - r_c) * Kokkos::exp(-dt / tau);
                } else {
                    // The radius the droplet would have after stripping, from the mass stripped so far
                    const double stripped = static_cast<double>(state[STRIPPED]);
                    double r_s = r * Kokkos::cbrt(1.0 - stripped);
                    if (U > 0.0 && r_c < r_s) {
                        r_s = r_c + (r_s - r_c) * Kokkos::exp(-dt / tau);
                        const double q = r_s / r;
                        state[STRIPPED] = static_cast<rtype>(1.0 - q * q * q);
                        if (!(state[M_REF] > 0.0_r)) state[M_REF] = static_cast<rtype>(M);
                    }
                    const double shed = static_cast<double>(state[STRIPPED]);
                    if (shed > 0.0 && r_c < r && shed * M >= shed_fraction * static_cast<double>(state[M_REF])) {
                        const double qc = r_c / r;
                        split.child = qc * qc * qc;
                        split.shed = shed;
                    }
                }
            }
            state[T_RT] = static_cast<rtype>(t_rt);
        }
        if (r_new < r) {
            const double q = r_new / r;
            split.scale = q * q * q;
        }
        return split;
    }

    /** @brief The state of a parcel after it shed a child parcel. */
    KOKKOS_INLINE_FUNCTION static void shed(rtype * state) {
        state[STRIPPED] = 0.0_r;
        state[CHILDREN] += 1.0_r;
    }

    /**
     * @brief Grow the radius R of the bubbles in a droplet of radius r at temperature Tp over dt, in gas at p: the
     *        radius it bursts into, or r. Bubbles collapse below the boiling temperature, and after a burst the
     *        children start without; a droplet no larger than the bubbles' spacing does not burst.
     */
    KOKKOS_INLINE_FUNCTION double flash_burst(const Liquid & liquid, const double Tp, const double rho_l, const double r,
                                              const double p, const double dt, rtype & R) const {
        const double dT = Tp - liquid.boiling_temperature_at(p), dp = liquid.saturation_pressure(Tp) - p;
        if (!(dT > 0.0) || !(dp > 0.0)) {
            R = 0.0_r;
            return r;
        }
        const double grown = static_cast<double>(R) + Kokkos::sqrt(2.0 / 3.0 * dp / rho_l) * dt;
        const double R_c = flash_bubble_radius(dT, void_fraction);
        if (grown < R_c) {
            R = static_cast<rtype>(grown);
            return r;
        }
        R = 0.0_r;
        return Kokkos::fmin(R_c, r);
    }
};

} // namespace particles
