/**
 * @file inflow.h
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Boundary states of subsonic inlets given stagnation conditions or
 *        or a mass flux, for calorically and thermally perfect gases.
 * @version 0.1
 * @date 2026-10-15
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#ifndef INFLOW_H
#define INFLOW_H

#include <Kokkos_Core.hpp>

#include "common.h"
#include "thermo.h"

namespace inflow {

/**
 * @brief stagnation_state for a calorically perfect gas (gamma, R), in closed
 *        form: with c^2 = (gamma - 1) (cp T0 - V^2 / 2) the invariant gives a
 *        quadratic in V. Every kernel that builds ghost states contains it,
 *        so it stays as light as the far field's.
 */
KOKKOS_INLINE_FUNCTION void perfect_stagnation_state(const double gamma, const double R, const double T0,
                                                     const double p0, const rtype * d, const rtype * W_i,
                                                     const rtype * n, rtype * W_g) {
    constexpr uint8_t E = N_DIM + 1;
    double dir[N_DIM], d2 = 0.0;
    FOR_I_DIM d2 += double(d[i]) * double(d[i]);
    FOR_I_DIM dir[i] = (d2 > 0.0) ? double(d[i]) : -double(n[i]);
    double c_dn = 0.0, u_n = 0.0, u2 = 0.0;
    FOR_I_DIM {
        c_dn += dir[i] * double(n[i]);
        u_n += double(W_i[1 + i]) * double(n[i]);
        u2 += double(W_i[1 + i]) * double(W_i[1 + i]);
    }
    c_dn = Kokkos::fmin(c_dn, 0.0);
    const double a_i = Kokkos::sqrt(gamma * double(W_i[E]) / double(W_i[0]));
    if (u_n >= a_i) {
        for (uint8_t i = 0; i < N_DIM + 2; i++) W_g[i] = W_i[i];
        return;
    }
    const double g1 = gamma - 1.0;
    const double cp = gamma * R / g1;
    const double H0 = cp * T0;
    double V;
    if (u_n <= -a_i) {
        V = Kokkos::sqrt(Kokkos::fmin(u2, 2.0 * H0 * (1.0 - 1e-3)));
    } else {
        const double J = u_n + 2.0 * a_i / g1;
        const double A = 0.25 * g1 * c_dn * c_dn + 0.5, B = -0.5 * g1 * J * c_dn, C = 0.25 * g1 * J * J - H0;
        V = Kokkos::fmax((-B + Kokkos::sqrt(Kokkos::fmax(B * B - 4.0 * A * C, 0.0))) / (2.0 * A), 0.0);
    }
    const double T = T0 - 0.5 * V * V / cp;
    const double p = p0 * Kokkos::pow(T / T0, gamma / g1);
    W_g[0] = static_cast<rtype>(p / (R * T));
    FOR_I_DIM W_g[1 + i] = static_cast<rtype>(V * dir[i]);
    W_g[E] = static_cast<rtype>(p);
}

/** @brief Isentrope of a thermally perfect mixture of fixed composition y. */
template <typename Table, typename F_Y>
struct ThermallyPerfectGas {
    const Table & thermo;
    F_Y y;
    double R;

    KOKKOS_INLINE_FUNCTION double cp(const double T) const { return thermo.cp_mass(T, y); }
    KOKKOS_INLINE_FUNCTION double h(const double T) const { return thermo.h_mass(T, y); }
    KOKKOS_INLINE_FUNCTION double log_p_ratio(const double T, const double T0) const {
        return (thermo.s0_mass(T, y) - thermo.s0_mass(T0, y)) / R;
    }
};

/**
 * @brief Subsonic inflow state at stagnation temperature T0 and pressure p0
 *        flowing along the unit vector d (zero: along -n), given the interior
 *        state W_i: the outgoing Riemann invariant u_n + 2 c / (gamma_c - 1)
 *        of W_i, with c^2 = gamma_c p / rho on both sides, fixes the speed;
 *        the state lies on the isentrope through (T0, p0) with
 *        h(T) + |u|^2 / 2 = h(T0). gamma_c is the ratio of specific heats at
 *        T0 (exact for a calorically perfect gas). Interiors flowing out, or
 *        at a pressure above p0, see the stagnation state at rest. Supersonic
 *        inflow keeps the interior speed, supersonic outflow the interior
 *        state.
 * @param T_b Temperature of the boundary state (output).
 */
template <typename Gas>
KOKKOS_INLINE_FUNCTION void stagnation_state(const Gas & gas, const double gamma_c, const double T0, const double p0,
                                             const rtype * d, const rtype * W_i, const rtype * n, rtype * W_g,
                                             double & T_b) {
    constexpr uint8_t E = N_DIM + 1;
    double dir[N_DIM], d2 = 0.0;
    FOR_I_DIM d2 += double(d[i]) * double(d[i]);
    FOR_I_DIM dir[i] = (d2 > 0.0) ? double(d[i]) : -double(n[i]);
    double c_dn = 0.0, u_n = 0.0, u2 = 0.0;
    FOR_I_DIM {
        c_dn += dir[i] * double(n[i]);
        u_n += double(W_i[1 + i]) * double(n[i]);
        u2 += double(W_i[1 + i]) * double(W_i[1 + i]);
    }
    c_dn = Kokkos::fmin(c_dn, 0.0);
    const double a_i = Kokkos::sqrt(gamma_c * double(W_i[E]) / double(W_i[0]));
    if (u_n >= a_i) {
        for (uint8_t i = 0; i < N_DIM + 2; i++) W_g[i] = W_i[i];
        T_b = double(W_i[E]) / (double(W_i[0]) * gas.R);
        return;
    }
    const double h0 = gas.h(T0);
    const double T_low = 1e-3 * T0;
    const double speed_max2 = 2.0 * (h0 - gas.h(T_low));
    auto speed = [&](const double T) { return Kokkos::sqrt(Kokkos::fmax(2.0 * (h0 - gas.h(T)), 0.0)); };
    double T = T0;
    if (u_n <= -a_i) {
        // Supersonic inflow: T from h(T) = h0 - |u_i|^2 / 2
        const double target = h0 - 0.5 * Kokkos::fmin(u2, speed_max2);
        double lo = T_low, hi = T0;
        T = Kokkos::fmin(Kokkos::fmax(double(W_i[E]) / (double(W_i[0]) * gas.R), lo), hi);
        for (int it = 0; it < 100; it++) {
            const double f = gas.h(T) - target;
            if (f > 0.0) hi = T; else lo = T;
            double T_new = T - f / gas.cp(T);
            if (!(T_new > lo && T_new < hi)) T_new = 0.5 * (lo + hi);
            const bool done = Kokkos::fabs(T_new - T) <= 1e-13 * T0;
            T = T_new;
            if (done) break;
        }
    } else {
        // f(T) = c_dn V(T) + 2 c(T) / (gamma_c - 1) - J rises with T on [T_low, T0]
        const double J = u_n + 2.0 * a_i / (gamma_c - 1.0);
        const double k = 2.0 * Kokkos::sqrt(gamma_c * gas.R) / (gamma_c - 1.0);
        auto f = [&](const double t) { return c_dn * speed(t) + k * Kokkos::sqrt(t) - J; };
        if (f(T0) > 0.0) {
            double lo = T_low, hi = T0;
            T = Kokkos::fmin(Kokkos::fmax(double(W_i[E]) / (double(W_i[0]) * gas.R), lo), hi);
            for (int it = 0; it < 100; it++) {
                const double V = speed(T);
                const double r = f(T);
                if (r > 0.0) hi = T; else lo = T;
                const double slope = (V > 0.0 ? -c_dn * gas.cp(T) / V : 0.0) + 0.5 * k / Kokkos::sqrt(T);
                double T_new = T - r / slope;
                if (!(T_new > lo && T_new < hi)) T_new = 0.5 * (lo + hi);
                const bool done = Kokkos::fabs(T_new - T) <= 1e-13 * T0;
                T = T_new;
                if (done) break;
            }
        }
    }
    const double V = speed(T);
    const double p = p0 * Kokkos::exp(gas.log_p_ratio(T, T0));
    W_g[0] = static_cast<rtype>(p / (gas.R * T));
    FOR_I_DIM W_g[1 + i] = static_cast<rtype>(V * dir[i]);
    W_g[E] = static_cast<rtype>(p);
    T_b = T;
}

/** @brief Isentrope of a calorically perfect gas (gamma, R). */
struct PerfectGas {
    double gamma, R;

    KOKKOS_INLINE_FUNCTION double cp(const double) const { return gamma * R / (gamma - 1.0); }
    KOKKOS_INLINE_FUNCTION double h(const double T) const { return cp(T) * T; }
    KOKKOS_INLINE_FUNCTION double log_p_ratio(const double T, const double T0) const {
        return gamma / (gamma - 1.0) * Kokkos::log(T / T0);
    }
};

/**
 * @brief Temperature and pressure on the isentrope through (T0, p0) at speed
 *        V: h(T) = h(T0) - V^2 / 2, at least 1e-3 T0.
 */
template <typename Gas>
KOKKOS_INLINE_FUNCTION void isentrope_at_speed(const Gas & gas, const double T0, const double p0, const double V2,
                                               double & T, double & p) {
    const double T_low = 1e-3 * T0;
    const double target = gas.h(T0) - 0.5 * Kokkos::fmin(V2, 2.0 * (gas.h(T0) - gas.h(T_low)));
    double lo = T_low, hi = T0;
    T = T0;
    for (int it = 0; it < 100; it++) {
        const double f = gas.h(T) - target;
        if (f > 0.0) hi = T; else lo = T;
        double T_new = T - f / gas.cp(T);
        if (!(T_new >= lo && T_new <= hi)) T_new = 0.5 * (lo + hi);
        const bool done = Kokkos::fabs(T_new - T) <= 1e-13 * T0;
        T = T_new;
        if (done) break;
    }
    p = p0 * Kokkos::exp(gas.log_p_ratio(T, T0));
}

/**
 * @brief The state a subsonic stagnation inlet (T0, p0, direction d as in
 *        stagnation_state) settles at once the pressure p inside reaches it:
 *        on the isentrope through (T0, p0) at p, at rest when p >= p0.
 */
template <typename Gas>
KOKKOS_INLINE_FUNCTION void stagnation_state_at(const Gas & gas, const double T0, const double p0, const rtype * d,
                                                const rtype * n, const double p, rtype * W_g, double & T_b) {
    constexpr uint8_t E = N_DIM + 1;
    double dir[N_DIM], d2 = 0.0;
    FOR_I_DIM d2 += double(d[i]) * double(d[i]);
    FOR_I_DIM dir[i] = (d2 > 0.0) ? double(d[i]) : -double(n[i]);
    const double target = Kokkos::log(Kokkos::fmin(p / p0, 1.0));
    double lo = 1e-3 * T0, hi = T0, T = T0;
    if (target < 0.0) {
        for (int it = 0; it < 100; it++) {
            const double f = gas.log_p_ratio(T, T0) - target;
            if (f > 0.0) hi = T; else lo = T;
            double T_new = T - f * gas.R * T / gas.cp(T);
            if (!(T_new > lo && T_new < hi)) T_new = 0.5 * (lo + hi);
            const bool done = Kokkos::fabs(T_new - T) <= 1e-13 * T0;
            T = T_new;
            if (done) break;
        }
    }
    const double V = Kokkos::sqrt(Kokkos::fmax(2.0 * (gas.h(T0) - gas.h(T)), 0.0));
    const double p_b = p0 * Kokkos::exp(gas.log_p_ratio(T, T0));
    W_g[0] = static_cast<rtype>(p_b / (gas.R * T));
    FOR_I_DIM W_g[1 + i] = static_cast<rtype>(V * dir[i]);
    W_g[E] = static_cast<rtype>(p_b);
    T_b = T;
}

/**
 * @brief The state a subsonic mass-flow inlet (G, T, direction d as in
 *        mass_flow_state) settles at once the pressure p inside reaches it.
 */
KOKKOS_INLINE_FUNCTION void mass_flow_state_at(const double R, const double T, const double G, const rtype * d,
                                               const rtype * n, const double p, rtype * W_g) {
    constexpr uint8_t E = N_DIM + 1;
    double dir[N_DIM], d2 = 0.0, c_dn = 0.0;
    FOR_I_DIM d2 += double(d[i]) * double(d[i]);
    FOR_I_DIM dir[i] = (d2 > 0.0) ? double(d[i]) : -double(n[i]);
    FOR_I_DIM c_dn += dir[i] * double(n[i]);
    const double rho = p / (R * T);
    const double V = G / (rho * -c_dn);
    W_g[0] = static_cast<rtype>(rho);
    FOR_I_DIM W_g[1 + i] = static_cast<rtype>(V * dir[i]);
    W_g[E] = static_cast<rtype>(p);
}

/**
 * @brief Subsonic inflow state of mass flux G (rho u . -n, per unit area)
 *        at temperature T and gas constant R, flowing along the unit vector d
 *        (zero: along -n): the pressure follows from the outgoing acoustic
 *        wave p + rho_i c_i u_n of the interior state, with c_i^2 = gamma_c
 *        p_i / rho_i, so p - Z G R T / p = p_i + Z u_n,i.
 */
KOKKOS_INLINE_FUNCTION void mass_flow_state(const double gamma_c, const double R, const double T, const double G,
                                            const rtype * d, const rtype * W_i, const rtype * n, rtype * W_g) {
    constexpr uint8_t E = N_DIM + 1;
    double dir[N_DIM], d2 = 0.0;
    FOR_I_DIM d2 += double(d[i]) * double(d[i]);
    FOR_I_DIM dir[i] = (d2 > 0.0) ? double(d[i]) : -double(n[i]);
    double c_dn = 0.0, u_n = 0.0;
    FOR_I_DIM {
        c_dn += dir[i] * double(n[i]);
        u_n += double(W_i[1 + i]) * double(n[i]);
    }
    const double rho_i = double(W_i[0]), p_i = double(W_i[E]);
    const double Z = Kokkos::sqrt(gamma_c * p_i * rho_i);
    const double w_out = p_i + Z * u_n;
    const double p = 0.5 * (w_out + Kokkos::sqrt(w_out * w_out + 4.0 * Z * G * R * T));
    const double rho = p / (R * T);
    const double V = G / (rho * -c_dn);
    W_g[0] = static_cast<rtype>(rho);
    FOR_I_DIM W_g[1 + i] = static_cast<rtype>(V * dir[i]);
    W_g[E] = static_cast<rtype>(p);
}

/**
 * @brief Inflow along -n from a reservoir at stagnation temperature T0 and
 *        pressure p0 of the gas gas (PerfectGas or ThermallyPerfectGas)
 *        given the interior state W_i: pressure and normal velocity are
 *        continuous across the contact between the entering gas and the
 *        interior, so the outgoing acoustic wave p + Z_i u_n of W_i, with
 *        Z_i = sqrt(gamma_i p_i rho_i), fixes the speed V on the reservoir's
 *        isentrope, h(T) + V^2 / 2 = h(T0). Unlike stagnation_state it does
 *        not take the ghost's sound speed into the interior's Riemann
 *        invariant, so a reservoir much hotter or colder than the interior
 *        gives the same entering speed. At rest (V = 0) when the interior's
 *        wave already reaches p0.
 * @param T_b Temperature of the ghost (output).
 */
template <typename Gas>
KOKKOS_INLINE_FUNCTION void backflow_state(const Gas & gas, const double gamma_i, const double T0, const double p0,
                                           const rtype * W_i, const rtype * n, rtype * W_g, double & T_b) {
    constexpr uint8_t E = N_DIM + 1;
    double u_n = 0.0;
    FOR_I_DIM u_n += double(W_i[1 + i]) * double(n[i]);
    const double rho_i = double(W_i[0]), p_i = double(W_i[E]);
    const double Z = Kokkos::sqrt(gamma_i * p_i * rho_i);
    const double w_out = p_i + Z * u_n;
    double V = 0.0, T = T0, p = p0;
    // f(V) = p(V) - Z V - w_out falls from p0 - w_out at rest, with dp/dV = -rho V on the isentrope
    if (p0 > w_out) {
        const double V_max = Kokkos::sqrt(2.0 * (gas.h(T0) - gas.h(1e-3 * T0)));
        double lo = 0.0, hi = V_max;
        V = Kokkos::fmin((p0 - w_out) / Z, 0.5 * V_max);
        for (int it = 0; it < 100; it++) {
            isentrope_at_speed(gas, T0, p0, V * V, T, p);
            const double f = p - Z * V - w_out;
            if (f > 0.0) lo = V; else hi = V;
            double V_new = V - f / (-p / (gas.R * T) * V - Z);
            if (!(V_new > lo && V_new < hi)) V_new = 0.5 * (lo + hi);
            const bool done = Kokkos::fabs(V_new - V) <= 1e-14 * V_max;
            V = V_new;
            if (done) break;
        }
        isentrope_at_speed(gas, T0, p0, V * V, T, p);
    }
    T_b = T;
    W_g[0] = static_cast<rtype>(p / (gas.R * T));
    FOR_I_DIM W_g[1 + i] = static_cast<rtype>(-V * double(n[i]));
    W_g[E] = static_cast<rtype>(p);
}

/**
 * @brief Subsonic outflow of mass flux G (rho u . n out of the domain, per
 *        unit area) given the interior state W_i: entropy (at the frozen ratio
 *        gamma_c), composition and tangential velocity leave with the flow, and
 *        the outgoing acoustic wave w = p_i + Z u_n,i, with Z = rho_i c_i,
 *        fixes the pressure: rho_i (p / p_i)^(1 / gamma_c) (w - p) = Z G on the
 *        branch p > w / (1 + gamma_c), where the flux falls as the pressure
 *        rises (subsonic; a uniform interior carrying G is the root p = p_i up
 *        to Mach 1). A G beyond the largest flux the interior wave allows takes
 *        that largest flux's pressure, still at G. Supersonic outflow
 *        (u_n,i >= c_i) takes the interior state.
 */
KOKKOS_INLINE_FUNCTION void outflow_mass_state(const double gamma_c, const double G, const rtype * W_i,
                                               const rtype * n, rtype * W_g) {
    constexpr uint8_t E = N_DIM + 1;
    for (uint8_t i = 0; i < N_DIM + 2; i++) W_g[i] = W_i[i];
    double u_n = 0.0;
    FOR_I_DIM u_n += double(W_i[1 + i]) * double(n[i]);
    const double rho_i = double(W_i[0]), p_i = double(W_i[E]);
    const double Z = Kokkos::sqrt(gamma_c * p_i * rho_i);
    if (u_n >= Z / rho_i) return;
    const double w = p_i + Z * u_n;
    const double k = 1.0 / gamma_c;
    // f(p) = rho_i (p / p_i)^k (w - p) - Z G falls on [lo, hi]
    const double lo = Kokkos::fmax(w / (1.0 + gamma_c), 1e-3 * p_i), hi = Kokkos::fmax(w, lo);
    auto f = [&](const double p) { return rho_i * Kokkos::pow(p / p_i, k) * (w - p) - Z * G; };
    double p = lo;
    if (f(lo) > 0.0) {
        double a = lo, b = hi;
        p = Kokkos::fmin(Kokkos::fmax(p_i, a), b);
        for (int it = 0; it < 100; it++) {
            const double r = f(p);
            if (r > 0.0) a = p; else b = p;
            const double q = Kokkos::pow(p / p_i, k);
            const double slope = rho_i * q * (k * (w - p) / p - 1.0);
            double p_new = p - r / slope;
            if (!(p_new > a && p_new < b)) p_new = 0.5 * (a + b);
            const bool done = Kokkos::fabs(p_new - p) <= 1e-14 * p_i;
            p = p_new;
            if (done) break;
        }
    }
    const double rho = rho_i * Kokkos::pow(p / p_i, k);
    const double u_n_b = G / rho;
    W_g[0] = static_cast<rtype>(rho);
    FOR_I_DIM W_g[1 + i] = static_cast<rtype>(double(W_i[1 + i]) + (u_n_b - u_n) * double(n[i]));
    W_g[E] = static_cast<rtype>(p);
}

} // namespace inflow

#endif // INFLOW_H
