/**
 * @file mixture_entropy_flux.h
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Entropy-conservative two-point flux of a thermally perfect gas
 *        mixture (Gouasmi, Duraisamy & Murman, Comput. Methods Appl. Mech.
 *        Eng. 363, 2020) and its entropy-stable dissipation, for the
 *        hybrid flux's central part on the cells' values.
 * @version 0.1
 * @date 2026-12-09
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#ifndef MIXTURE_ENTROPY_FLUX_H
#define MIXTURE_ENTROPY_FLUX_H

#include <Kokkos_Core.hpp>

#include "boundary.h"
#include "common.h"
#include "flux_functor.h"
#include "mechanism.h"
#include "riemann_solver.h"

namespace riemann {

/**
 * @brief ln_mean(x, y), zero when either is not positive (a species absent
 *        from a side). Scaled by the larger, since the squares in
 *        inv_ln_mean's series test underflow for trace densities (to 0 / 0 in
 *        single precision below 1e-19).
 */
KOKKOS_INLINE_FUNCTION
rtype ln_mean_or_zero(const rtype x, const rtype y) {
    if (!(x > 0.0_r && y > 0.0_r)) return 0.0_r;
    const rtype m = Kokkos::fmax(x, y);
    return m * ln_mean(x / m, y / m);
}

/**
 * @brief The mean of a species' internal energy over 1 / T between two states,
 *        [G] / [beta], G = g0 / T + R ln T, whose derivative in beta = 1 / T
 *        is e: the energy that makes the flux entropy conservative exactly.
 *        Where [beta] vanishes to the precision of G the mean of the two e
 *        replaces it, within its O([beta]^2).
 */
KOKKOS_INLINE_FUNCTION
rtype entropy_mean_energy(const rtype e_0, const rtype e_1, const rtype G_0, const rtype G_1, const rtype beta_0,
                          const rtype beta_1) {
    constexpr rtype tol = sizeof(rtype) == 8 ? 1e-5_r : 1e-2_r;
    const rtype d_beta = beta_1 - beta_0;
    if (Kokkos::fabs(d_beta) <= tol * (beta_0 + beta_1)) return 0.5_r * (e_0 + e_1);
    return (G_1 - G_0) / d_beta;
}

} // namespace riemann

/**
 * @brief Each cell's thermodynamics for the mixture's entropy-conservative
 *        flux: data(c, :) = [e_1 .. e_Ns, G_1 .. G_Ns, T, cv], with the
 *        species' internal energies e_k(T) (formation included),
 *        G_k = g0_k(T) / T + R_k ln T and the mixture's cv. Empty unless
 *        two_point = "gouasmi".
 */
struct MixtureEntropyCells {
    Kokkos::View<rtype **, Kokkos::LayoutRight> data;
    Kokkos::View<rtype **, Kokkos::LayoutRight> scalars;  // (cell, [Y_1 .. Y_Ns, gamma, e0])
    Kokkos::View<double *> inv_W;                        // kmol/kg
    uint32_t n_species = 0;

    KOKKOS_INLINE_FUNCTION bool active() const { return data.extent(0) > 0; }
    KOKKOS_INLINE_FUNCTION rtype e(const int32_t c, const uint32_t k) const { return data(c, k); }
    KOKKOS_INLINE_FUNCTION rtype G(const int32_t c, const uint32_t k) const { return data(c, n_species + k); }
    KOKKOS_INLINE_FUNCTION rtype T(const int32_t c) const { return data(c, 2 * n_species); }
    KOKKOS_INLINE_FUNCTION rtype cv(const int32_t c) const { return data(c, 2 * n_species + 1); }
    KOKKOS_INLINE_FUNCTION rtype R(const uint32_t k) const {
        return static_cast<rtype>(chemistry::GAS_CONSTANT * inv_W(k));
    }
};

/**
 * @brief The entropy-conservative flux of a face between cells c0 and c1 of a
 *        gas mixture, and its entropy-stable dissipation.
 *
 * With beta = 1 / T, the species' log-mean densities r_k and their mean
 * energies e_k* (riemann::entropy_mean_energy), the flux through unit normal n
 * is F_k = r_k mean(u).n per species, F_rho = sum_k F_k,
 * F_m = F_rho mean(u) + p* n with p* = mean(p beta) / mean(beta), and
 * F_E = (sum_k r_k e_k*) mean(u).n + F_rho (|mean(u)|^2 - mean(|u|^2) / 2) + p* mean(u).n.
 * It satisfies Tadmor's condition [v] . F = [p beta u.n] exactly with the
 * entropy variables v_k = g_k / T - |u|^2 / (2 T), v_m = u / T, v_E = -1 / T
 * of the entropy -rho s, and preserves kinetic energy (Jameson's form).
 *
 * The dissipation is D = -1/2 lambda H [v], with lambda the faster cell's
 * |u.n| + a, [v] the cells' jump and H = dU/dv at parameters of the mean
 * state: [v] . H [v] = sum_k R_k drho_k^2 / r_k + rho beta |du|^2 +
 * rho cv dbeta^2 / beta^2 >= 0 for any positive parameters, so every face
 * dissipates entropy. Taking r_k for the species' densities in H turns its
 * term R_k r_k [ln rho_k] into [rho_k] exactly, finite where a species is
 * absent from a side, and the species part into local Lax-Friedrichs's.
 */
struct GouasmiFace {
    rtype u[N_DIM];          // mean(u)
    rtype p;                 // p*
    rtype ke;                // |mean(u)|^2 - mean(|u|^2) / 2
    rtype S1 = 0.0_r;        // sum_k r_k
    rtype S2 = 0.0_r;        // sum_k r_k e_k*
    rtype beta_0, beta_1, beta, d_beta;
    rtype du[N_DIM];         // H's du: ([beta u] - mean(u) d_beta) / mean(beta)
    rtype dv_ke;             // [beta |u|^2 / 2]
    rtype lambda = 0.0_r;
    rtype D_rho = 0.0_r, D_E = 0.0_r;  // sum_k drho_k, sum_k (e_k + |u|^2 / 2) drho_k

    KOKKOS_DEFAULTED_FUNCTION GouasmiFace() = default;

    /**
     * @brief The face of cells c0 and c1 with W = [rho, u, p] W_0 and W_1 (cell
     *        1's in the face's frame); with dissipation, through unit normal n.
     */
    KOKKOS_INLINE_FUNCTION
    GouasmiFace(const MixtureEntropyCells & cells, const int32_t c0, const int32_t c1, const rtype * W_0,
                const rtype * W_1, const rtype * n, const bool dissipation) {
        constexpr uint8_t E = N_DIM + 1;
        beta_0 = 1.0_r / cells.T(c0);
        beta_1 = 1.0_r / cells.T(c1);
        beta = 0.5_r * (beta_0 + beta_1);
        d_beta = beta_1 - beta_0;
        rtype u2_0 = 0.0_r, u2_1 = 0.0_r;
        FOR_I_DIM {
            u[i] = 0.5_r * (W_0[1 + i] + W_1[1 + i]);
            u2_0 = fmadd(W_0[1 + i], W_0[1 + i], u2_0);
            u2_1 = fmadd(W_1[1 + i], W_1[1 + i], u2_1);
        }
        const rtype u2 = fma_dot<N_DIM>(u, u);
        ke = fmadd(-0.25_r, u2_0 + u2_1, u2);
        p = fmadd(W_0[E], beta_0, W_1[E] * beta_1) / (beta_0 + beta_1);
        dv_ke = 0.5_r * (beta_1 * u2_1 - beta_0 * u2_0);
        FOR_I_DIM du[i] = (fmadd(beta_1, W_1[1 + i], -beta_0 * W_0[1 + i]) - u[i] * d_beta) / beta;
        if (dissipation) {
            const rtype gamma_0 = cells.scalars(c0, cells.n_species), gamma_1 = cells.scalars(c1, cells.n_species);
            const rtype a_0 = Kokkos::sqrt(gamma_0 * W_0[E] / W_0[0]), a_1 = Kokkos::sqrt(gamma_1 * W_1[E] / W_1[0]);
            lambda = Kokkos::fmax(Kokkos::fabs(fma_dot<N_DIM>(W_0 + 1, n)) + a_0,
                                  Kokkos::fabs(fma_dot<N_DIM>(W_1 + 1, n)) + a_1);
        }
        for (uint32_t k = 0; k < cells.n_species; k++) {
            rtype rho_0, rho_1;
            const rtype r = density(cells, c0, c1, W_0, W_1, k, rho_0, rho_1);
            S1 += r;
            S2 = fmadd(r, energy(cells, c0, c1, k), S2);
            if (dissipation) {
                const rtype e_k = 0.5_r * (cells.e(c0, k) + cells.e(c1, k));
                const rtype drho = d_rho(cells, c0, c1, k, r, rho_1 - rho_0, e_k);
                D_rho += drho;
                D_E = fmadd(fmadd(0.5_r, u2, e_k), drho, D_E);
            }
        }
    }

    /** @brief r_k, and the cells' densities of species k. */
    KOKKOS_INLINE_FUNCTION
    static rtype density(const MixtureEntropyCells & cells, const int32_t c0, const int32_t c1, const rtype * W_0,
                         const rtype * W_1, const uint32_t k, rtype & rho_0, rtype & rho_1) {
        rho_0 = W_0[0] * cells.scalars(c0, k);
        rho_1 = W_1[0] * cells.scalars(c1, k);
        return riemann::ln_mean_or_zero(rho_0, rho_1);
    }

    /** @brief e_k*. */
    KOKKOS_INLINE_FUNCTION
    rtype energy(const MixtureEntropyCells & cells, const int32_t c0, const int32_t c1, const uint32_t k) const {
        return riemann::entropy_mean_energy(cells.e(c0, k), cells.e(c1, k), cells.G(c0, k), cells.G(c1, k), beta_0,
                                            beta_1);
    }

    /** @brief The density component of H [v] of species k: r_k its log-mean density, d_rho_k its jump, e_k its H parameter. */
    KOKKOS_INLINE_FUNCTION
    rtype d_rho(const MixtureEntropyCells & cells, const int32_t c0, const int32_t c1, const uint32_t k, const rtype r,
                const rtype jump, const rtype e_k) const {
        // [v_k] without R_k [ln rho_k], whose product with r_k / R_k is the jump
        const rtype dv = cells.G(c1, k) - cells.G(c0, k) - dv_ke;
        const rtype x = fmadd(-fmadd(-0.5_r, fma_dot<N_DIM>(u, u), e_k), d_beta, fmadd(beta, fma_dot<N_DIM>(u, du), dv));
        return fmadd(r / cells.R(k), x, jump);
    }

    /** @brief The flow block's flux [rho, m, rho E] through unit normal n. */
    KOKKOS_INLINE_FUNCTION
    void flux(const rtype * n, rtype * F) const {
        constexpr uint8_t E = N_DIM + 1;
        const rtype u_n = fma_dot<N_DIM>(u, n);
        F[0] = S1 * u_n;
        FOR_I_DIM F[1 + i] = fmadd(F[0], u[i], p * n[i]);
        F[E] = fmadd(S2, u_n, fmadd(F[0], ke, p * u_n));
    }

    /**
     * @brief The flow block's dissipation D = -1/2 lambda H [v] of the cells'
     *        mean state: rho = sum_k r_k, the mean cv and mean(u).
     */
    KOKKOS_INLINE_FUNCTION
    void dissipation(const MixtureEntropyCells & cells, const int32_t c0, const int32_t c1, rtype * D) const {
        constexpr uint8_t E = N_DIM + 1;
        const rtype scale = -0.5_r * lambda;
        const rtype cv = 0.5_r * (cells.cv(c0) + cells.cv(c1));
        const rtype dT = -d_beta / (beta * beta);
        D[0] = scale * D_rho;
        FOR_I_DIM D[1 + i] = scale * fmadd(S1, du[i], u[i] * D_rho);
        D[E] = scale * fmadd(S1 * cv, dT, fmadd(S1, fma_dot<N_DIM>(u, du), D_E));
    }

    /** @brief The dissipation's density component of species k. */
    KOKKOS_INLINE_FUNCTION
    rtype species_dissipation(const MixtureEntropyCells & cells, const int32_t c0, const int32_t c1, const rtype * W_0,
                              const rtype * W_1, const uint32_t k) const {
        rtype rho_0, rho_1;
        const rtype r = density(cells, c0, c1, W_0, W_1, k, rho_0, rho_1);
        const rtype e_k = 0.5_r * (cells.e(c0, k) + cells.e(c1, k));
        return -0.5_r * lambda * d_rho(cells, c0, c1, k, r, rho_1 - rho_0, e_k);
    }
};

/**
 * @brief Adds the species fluxes of the mixture's entropy-conservative flux
 *        (and of its dissipation) to the slots of each interior face that
 *        takes the cells' values, once SpeciesSlotFunctor has written the
 *        upwind part: slot(f, 0, k) += r_k U_f + d_k A_f, with
 *        U_f = c A/2 sum_q w_q mean(u).n_q and A_f = phi A/2 sum_q w_q, which
 *        the flow flux stored in face_central(f, :).
 */
struct GouasmiSpeciesFunctor {
    Kokkos::View<rtype *[N_DIM]> normals;
    Kokkos::View<int32_t *[2]> cells_of_face;
    CentralStates central_states;
    MixtureEntropyCells cells;
    Kokkos::View<rtype *[2]> face_central;
    Kokkos::View<rtype ***, Kokkos::LayoutRight> slots;
    bool dissipation;

    KOKKOS_INLINE_FUNCTION
    void operator()(const uint32_t f) const {
        const int32_t c0 = cells_of_face(f, 0), c1 = cells_of_face(f, 1);
        if (c1 < 0 || !central_states.at(f)) return;
        rtype W_0[N_CONSERVATIVE], W_1[N_CONSERVATIVE], n_vec[N_DIM], n[N_DIM];
        central_states.load(f, c0, c1, W_0, W_1);
        FOR_I_DIM n_vec[i] = normals(f, i);
        unit<N_DIM>(n_vec, n);
        const rtype U = face_central(f, 0), A = face_central(f, 1);
        const bool dissipates = dissipation && A > 0.0_r;
        rtype rho_0, rho_1;
        if (!dissipates) {
            for (uint32_t k = 0; k < cells.n_species; k++) {
                slots(f, 0, k) += GouasmiFace::density(cells, c0, c1, W_0, W_1, k, rho_0, rho_1) * U;
            }
            return;
        }
        const GouasmiFace g(cells, c0, c1, W_0, W_1, n, true);
        for (uint32_t k = 0; k < cells.n_species; k++) {
            const rtype X = GouasmiFace::density(cells, c0, c1, W_0, W_1, k, rho_0, rho_1) * U;
            slots(f, 0, k) += fmadd(g.species_dissipation(cells, c0, c1, W_0, W_1, k), A, X);
        }
    }
};

#endif // MIXTURE_ENTROPY_FLUX_H
