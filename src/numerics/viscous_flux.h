/**
 * @file viscous_flux.h
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Viscous (diffusive) flux functor for the Navier-Stokes equations.
 * @version 0.1
 * @date 2026-10-02
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#ifndef VISCOUS_FLUX_H
#define VISCOUS_FLUX_H

#include <Kokkos_Core.hpp>

#include "common.h"
#include "boundary.h"
#include "physics.h"
#include "face_point_gradients.h"
#include "flux_functor.h"
#include "view_entries.h"
#include "wall_exchange.h"

/**
 * @brief Viscous traction tau . n of a Newtonian fluid under Stokes' hypothesis,
 *        tau = mu (grad u + grad u^T - 2/3 div u I), with g[k][i] = d u_k / d x_i.
 *        Axisymmetric flows add the hoop part u_r / r of the divergence.
 */
KOKKOS_INLINE_FUNCTION
void viscous_traction(const rtype mu, const rtype g[][N_DIM], const rtype * n, rtype * tau_n,
                      const rtype hoop_divergence = 0.0_r) {
    rtype div = 0.0;
    if constexpr (N_DIM == 2) {
        div = g[0][0] + g[1][1];
    } else {
        div = g[0][0] + g[1][1] + g[2][2];
    }
    if (hoop_divergence != 0.0_r) div += hoop_divergence;
    rtype tau[N_DIM][N_DIM];
    FOR_I_DIM {
        for (uint8_t j = 0; j < N_DIM; j++) tau[i][j] = mu * (g[i][j] + g[j][i]);
        tau[i][i] = mu * (2.0_r * g[i][i] - 2.0_r / 3.0_r * div);
    }
    FOR_I_DIM tau_n[i] = dot<N_DIM>(tau[i], n);
}

/**
 * @brief u_r / r at radius r for velocity u and gradient g (g[k][i] = d u_k /
 *        d x_i), with r = y: its limit d u_r / d r on the axis.
 */
KOKKOS_INLINE_FUNCTION
rtype hoop_divergence(const rtype r, const rtype * u, const rtype g[][N_DIM]) {
    return r > 0.0_r ? u[1] / r : g[1][1];
}

/**
 * @brief Axisymmetric meshes: jump from cell c0 to c1 of the cells' r-weighted
 *        variance along d (Mesh::cell_covariance), divided by |d|^2.
 */
KOKKOS_INLINE_FUNCTION
rtype variance_jump(const Kokkos::View<rtype *[3]> & covariance, const int32_t c0, const int32_t c1,
                    const rtype * d) {
    if constexpr (N_DIM == 2) {
        auto var = [&](const int32_t c) {
            return covariance(c, 0) * d[0] * d[0] + 2.0_r * covariance(c, 1) * d[0] * d[1] +
                   covariance(c, 2) * d[1] * d[1];
        };
        return (var(c1) - var(c0)) / dot<N_DIM>(d, d);
    } else {
        (void)covariance;
        (void)c0;
        (void)c1;
        (void)d;
        return 0.0_r;
    }
}

/**
 * @brief Part of the jump of two cell averages that comes from the cells'
 *        different spreads (variance jump dvar along d, see variance_jump): an
 *        average exceeds the value at the center by q_ss var / 2, with the
 *        second derivative q_ss along d from the cell gradients g0, g1.
 */
KOKKOS_INLINE_FUNCTION
rtype mean_offset(const rtype * g0, const rtype * g1, const rtype * d, const rtype dvar) {
    rtype dg[N_DIM];
    FOR_I_DIM dg[i] = g1[i] - g0[i];
    return 0.5_r * dot<N_DIM>(dg, d) / dot<N_DIM>(d, d) * dvar;
}

/**
 * @brief Fraction along d (from the center of cell c0 to that of its
 *        neighbor) of the projection of face f's center.
 */
KOKKOS_INLINE_FUNCTION
rtype face_fraction(const Kokkos::View<rtype *[N_DIM]> & face_coords, const Kokkos::View<rtype *[N_DIM]> & cell_coords,
                    const uint32_t f, const int32_t c0, const rtype * d) {
    rtype x_f[N_DIM];
    FOR_I_DIM x_f[i] = face_coords(f, i) - cell_coords(c0, i);
    return dot<N_DIM>(x_f, d) / dot<N_DIM>(d, d);
}

/**
 * @brief Integrates the viscous stress and heat flux over every face (one-point
 *        rule) and adds them to face_flux (see ConvectiveFluxFunctor).
 *
 * Face gradients of velocity and temperature average the two cell gradients
 * and correct them along the face normal so that their component along the
 * line between the cell centroids equals the direct difference, which
 * suppresses odd-even decoupling and stays accurate on non-orthogonal
 * (e.g. triangular) meshes where that line is not aligned with the normal. Walls
 * use a one-sided difference between the cell centroid and the wall with the
 * wall velocity and, for isothermal walls, the wall temperature; adiabatic
 * walls carry no heat flux and heat-flux walls carry the prescribed one.
 * Symmetry faces carry no shear stress and no heat flux. Transmissive faces
 * take the values and gradients of their image face (see
 * BoundaryData::exterior_W), which is what an interior face sees for a flow
 * that does not vary normal to the boundary; using the boundary cell's own
 * gradient instead is off by O(h) on triangles, whose centroids are offset
 * along the face. Transmissive faces without an image and outflow faces use
 * zero normal derivatives.
 */
struct ViscousFluxFunctor {
    Kokkos::View<rtype *[N_DIM]> normals;
    Kokkos::View<rtype *> face_area;
    Kokkos::View<rtype *[N_DIM]> face_coords;
    Kokkos::View<rtype *[N_DIM]> cell_coords;
    Kokkos::View<int32_t *[2]> cells_of_face;
    PeriodicMaps periodic;
    Kokkos::View<uint8_t *> face_shift;
    Kokkos::View<rtype *[N_CONSERVATIVE]> W;
    Kokkos::View<rtype *[N_CONSERVATIVE][N_DIM]> gradients;
    BoundaryData boundaries;
    Kokkos::View<rtype *[N_CONSERVATIVE]> face_flux;
    Euler physics;
    bool axisymmetric = false;            // face_area is then the revolved area
    Kokkos::View<rtype *[3]> covariance;  // axisymmetric: Mesh::cell_covariance
    Kokkos::View<rtype *[3]> sgs;         // LES: (cell, [mu_t, lambda_t, -]), else empty
    bool sgs_only = false;                // LES budget: the SGS stress and heat flux alone
    WallModelFlux wall_model = {};        // wall-modeled LES: the modeled walls' flux, else empty
    // viscous_gradients = "reconstruction": the values and gradients of the cells' polynomials at the face
    // points, and the face quadrature (ConvectiveFluxFunctor's); faces of smooth cells then integrate the flux
    // over the face points
    FacePointGradients point_gradients = {};
    Kokkos::View<uint8_t *> fitted_walls = {};  // (face): 1 on wall faces whose cell has a wall fit (TENO::wall_fits)
    Kokkos::View<rtype *> quad_weights = {};
    FaceWeights<> face_weights = {};
    Kokkos::View<rtype ***> quad_normals = {};
    Kokkos::View<rtype *> planar_area = {};  // axisymmetric: the faces' planar lengths, as face_weights carry r
    rtype jump_damping = 4.0_r / 3.0_r;

    static constexpr uint8_t NQ = N_DIM + 1;  // [u, T]

    /**
     * @brief Velocity and temperature q = [u, T] of cell c, and their
     *        gradients g[k][i] = d q_k / d x_i, from W = [rho, u, p] and its
     *        gradient.
     */
    KOKKOS_INLINE_FUNCTION
    void cell_state(const int32_t c, rtype * q, rtype g[NQ][N_DIM]) const {
        rtype W_c[N_CONSERVATIVE], grad[N_CONSERVATIVE][N_DIM];
        view_entries::load_row<N_CONSERVATIVE>(W, static_cast<uint32_t>(c), W_c);
        view_entries::load_row(gradients, static_cast<uint32_t>(c), grad);
        const rtype rho = W_c[0], p = W_c[N_DIM + 1];
        for (uint8_t k = 0; k < N_DIM; k++) q[k] = W_c[1 + k];
        q[N_DIM] = p / (rho * physics.R);
        FOR_I_DIM {
            for (uint8_t k = 0; k < N_DIM; k++) g[k][i] = grad[1 + k][i];
            g[N_DIM][i] = (grad[N_DIM + 1][i] - physics.R * q[N_DIM] * grad[0][i]) / (rho * physics.R);
        }
    }

    /**
     * @brief Values and gradients q_f, g_f on interior face i_face.
     */
    KOKKOS_INLINE_FUNCTION
    void interior_face(const uint32_t i_face, rtype * q_f, rtype g_f[NQ][N_DIM]) const {
        const int32_t c0 = cells_of_face(i_face, 0);
        const int32_t c1 = cells_of_face(i_face, 1);
        rtype n[N_DIM];
        rtype n_vec[N_DIM];
        FOR_I_DIM n_vec[i] = normals(i_face, i);
        unit<N_DIM>(n_vec, n);
        rtype q0[NQ], g0[NQ][N_DIM], q1[NQ], g1[NQ][N_DIM];
        cell_state(c0, q0, g0);
        cell_state(c1, q1, g1);
        const uint8_t s = face_shift(i_face);
        if (periodic.rotated()) {
            periodic.rotate(s, q1);
            periodic.rotate_gradients(s, g1, NQ, 0);
        }
        rtype x1[N_DIM], d[N_DIM];
        FOR_I_DIM x1[i] = cell_coords(c1, i);
        periodic.forward(s, x1, d);
        FOR_I_DIM d[i] = d[i] - cell_coords(c0, i);
        const rtype d_n = dot<N_DIM>(d, n);
        // Axisymmetric cell centers are not symmetric about the faces: interpolate
        // to the face, at fraction t along the line between them
        const rtype t = axisymmetric ? face_fraction(face_coords, cell_coords, i_face, c0, d) : 0.5_r;
        const rtype dvar = axisymmetric ? variance_jump(covariance, c0, c1, d) : 0.0_r;
        for (uint8_t k = 0; k < NQ; k++) {
            q_f[k] = 0.5_r * (q0[k] + q1[k]);
            FOR_I_DIM g_f[k][i] = 0.5_r * (g0[k][i] + g1[k][i]);
            rtype dq = q1[k] - q0[k];
            if (axisymmetric) dq -= mean_offset(g0[k], g1[k], d, dvar);
            const rtype correction = (dq - dot<N_DIM>(g_f[k], d)) / d_n;
            if (axisymmetric) {
                q_f[k] = q0[k] + t * (q1[k] - q0[k]);
                FOR_I_DIM g_f[k][i] = g0[k][i] + t * (g1[k][i] - g0[k][i]);
            }
            FOR_I_DIM g_f[k][i] += correction * n[i];
        }
    }


    /** @brief Flux of a modeled wall face: the model's traction, its work at the wall velocity, and q_w. */
    KOKKOS_INLINE_FUNCTION
    void modeled_flux(const uint32_t i_face, const BoundaryCondition & bc, rtype * out) const {
        const int32_t k = wall_model.face_index(i_face);
        if (k < 0 || sgs_only) return;
        const rtype A = face_area(i_face);
        rtype energy = wall_model.flux(k, N_DIM);
        FOR_I_DIM {
            out[1 + i] = A * wall_model.flux(k, i);
            energy += bc.data[1 + i] * wall_model.flux(k, i);
        }
        out[N_DIM + 1] = A * energy;
    }

    /**
     * @brief Integrates point_flux(q, n, total, r) over the quadrature points
     *        of face i_face (n the unit normal at point q, total the weighted
     *        sum it adds to, r its radius in axisymmetric runs, else 0) and
     *        adds the result times the face area to out.
     */
    template <typename PointFlux>
    KOKKOS_INLINE_FUNCTION void integrate_points(const uint32_t i_face, PointFlux && point_flux, rtype * out) const {
        rtype n_face[N_DIM], n_vec[N_DIM];
        FOR_I_DIM n_vec[i] = normals(i_face, i);
        unit<N_DIM>(n_vec, n_face);
        uint8_t n_quad;
        if constexpr (N_DIM == 2) {
            n_quad = static_cast<uint8_t>(quad_weights.extent(0));
        } else {
            n_quad = static_cast<uint8_t>(face_weights.extent(1));
        }
        rtype total[N_CONSERVATIVE] = {};
        for (uint8_t q = 0; q < n_quad; q++) {
            rtype w_q, r = 0.0_r;
            if constexpr (N_DIM == 2) {
                w_q = face_weights.extent(0) ? face_weights(i_face, q) : quad_weights(q);
                if (axisymmetric) {
                    // Weights r_q w_q (Solver::init_axisymmetric_weights), zero on the axis
                    if (w_q == 0.0_r) continue;
                    r = w_q / quad_weights(q);
                }
            } else {
                w_q = face_weights(i_face, q);
                if (w_q == 0.0_r) continue;
            }
            rtype n_q[N_DIM], point[N_CONSERVATIVE] = {};
            const rtype * n = quad_normal(quad_normals, i_face, q, n_face, n_q);
            point_flux(q, n, point, r);
            FOR_I_CONSERVATIVE total[i] += w_q * point[i];
        }
        // Weights sum to 2, on curved faces to twice their area over face_area
        const rtype scale = 0.5_r * (axisymmetric ? planar_area(i_face) : face_area(i_face));
        FOR_I_CONSERVATIVE out[i] += scale * total[i];
    }

    /**
     * @brief Flux of interior face i_face between two cells with polynomials:
     *        at each quadrature point the mean of the two polynomials'
     *        gradients plus the jump of their values over the distance of the
     *        cell centers along the normal, by jump_damping (Nishikawa 2010).
     */
    KOKKOS_INLINE_FUNCTION
    void polynomial_flux(const uint32_t i_face, rtype * out) const {
        const int32_t c0 = cells_of_face(i_face, 0), c1 = cells_of_face(i_face, 1);
        rtype n_face[N_DIM], n_vec[N_DIM];
        FOR_I_DIM n_vec[i] = normals(i_face, i);
        unit<N_DIM>(n_vec, n_face);
        const uint8_t s = face_shift(i_face);
        rtype x1[N_DIM], d[N_DIM];
        FOR_I_DIM x1[i] = cell_coords(c1, i);
        periodic.forward(s, x1, d);
        FOR_I_DIM d[i] = d[i] - cell_coords(c0, i);
        const rtype inv_d = jump_damping / Kokkos::fabs(dot<N_DIM>(d, n_face));
        rtype mu_t = 0.0_r, kappa_t = 0.0_r;
        const bool les = sgs.extent(0) > 0;
        if (les) {
            mu_t = 0.5_r * (sgs(c0, 0) + sgs(c1, 0));
            kappa_t = 0.5_r * (sgs(c0, 1) + sgs(c1, 1));
        }
        integrate_points(i_face, [&](const uint8_t q, const rtype * n, rtype * point, const rtype r) {
            rtype qa[NQ], ga[NQ][N_DIM], qb[NQ], gb[NQ][N_DIM], q_f[NQ], g_f[NQ][N_DIM];
            point_gradients.load(i_face, q, 0, qa, ga);
            point_gradients.load(i_face, q, 1, qb, gb);
            if (periodic.rotated()) {
                periodic.rotate(s, qb);
                periodic.rotate_gradients(s, gb, NQ, 0);
            }
            for (uint8_t k = 0; k < NQ; k++) {
                q_f[k] = 0.5_r * (qa[k] + qb[k]);
                const rtype jump = (qb[k] - qa[k]) * inv_d;
                FOR_I_DIM g_f[k][i] = 0.5_r * (ga[k][i] + gb[k][i]) + jump * n[i];
            }
            rtype mu = physics.viscosity(q_f[N_DIM]);
            rtype kappa = physics.conductivity(mu);
            if (les) {
                if (sgs_only) mu = kappa = 0.0_r;
                mu += mu_t;
                kappa += kappa_t;
            }
            rtype tau_n[N_DIM];
            viscous_traction(mu, g_f, n, tau_n, axisymmetric ? hoop_divergence(r, q_f, g_f) : 0.0_r);
            point[N_DIM + 1] = dot<N_DIM>(q_f, tau_n) + kappa * dot<N_DIM>(g_f[N_DIM], n);
            FOR_I_DIM point[1 + i] = tau_n[i];
        }, out);
    }

    /**
     * @brief Flux of wall face i_face (condition bc) whose cell has a wall fit
     *        (TENO::wall_fits): at each quadrature point the fit's gradients
     *        plus the jump from its values to the wall's (velocity, and the
     *        temperature of isothermal walls) over twice the distance of the
     *        cell center from the wall, by jump_damping, as an interior face
     *        to the cell's mirror image would see it.
     */
    KOKKOS_INLINE_FUNCTION
    void polynomial_wall_flux(const uint32_t i_face, const BoundaryCondition & bc, rtype * out) const {
        const int32_t c0 = cells_of_face(i_face, 0);
        rtype n_face[N_DIM], n_vec[N_DIM];
        FOR_I_DIM n_vec[i] = normals(i_face, i);
        unit<N_DIM>(n_vec, n_face);
        rtype dn = 0.0_r;
        FOR_I_DIM dn += (face_coords(i_face, i) - cell_coords(c0, i)) * n_face[i];
        const rtype inv_d = jump_damping / (2.0_r * Kokkos::fabs(dn));
        const bool isothermal = bc.type == BoundaryType::WALL_ISOTHERMAL;
        const uint8_t n_set = isothermal ? NQ : N_DIM;
        const rtype heat_flux = bc.type == BoundaryType::WALL_HEAT_FLUX ? bc.data[N_DIM + 1] : 0.0_r;
        integrate_points(i_face, [&](const uint8_t q, const rtype * n, rtype * point, const rtype r) {
            rtype qa[NQ], g_f[NQ][N_DIM], q_f[NQ];
            point_gradients.load(i_face, q, 0, qa, g_f);
            for (uint8_t k = 0; k < N_DIM; k++) q_f[k] = bc.data[1 + k];
            q_f[N_DIM] = isothermal ? bc.data[0] : qa[N_DIM];
            for (uint8_t k = 0; k < n_set; k++) {
                const rtype jump = (q_f[k] - qa[k]) * inv_d;
                FOR_I_DIM g_f[k][i] += jump * n[i];
            }
            rtype mu = physics.viscosity(q_f[N_DIM]);
            rtype kappa = physics.conductivity(mu);
            if (sgs_only) mu = kappa = 0.0_r;
            rtype tau_n[N_DIM];
            viscous_traction(mu, g_f, n, tau_n, axisymmetric ? hoop_divergence(r, q_f, g_f) : 0.0_r);
            point[N_DIM + 1] = dot<N_DIM>(q_f, tau_n) + (isothermal ? kappa * dot<N_DIM>(g_f[N_DIM], n) : heat_flux);
            FOR_I_DIM point[1 + i] = tau_n[i];
        }, out);
    }

    /**
     * @brief Flux of symmetry face i_face from its cell's polynomial: the
     *        normal stress alone at each quadrature point, which does no work.
     */
    KOKKOS_INLINE_FUNCTION
    void polynomial_symmetry_flux(const uint32_t i_face, rtype * out) const {
        integrate_points(i_face, [&](const uint8_t q, const rtype * n, rtype * point, const rtype r) {
            rtype qa[NQ], ga[NQ][N_DIM];
            point_gradients.load(i_face, q, 0, qa, ga);
            rtype mu = physics.viscosity(qa[N_DIM]);
            if (sgs_only) mu = 0.0_r;
            rtype tau_n[N_DIM];
            viscous_traction(mu, ga, n, tau_n, axisymmetric ? hoop_divergence(r, qa, ga) : 0.0_r);
            const rtype tau_nn = dot<N_DIM>(tau_n, n);
            FOR_I_DIM point[1 + i] = tau_nn * n[i];
        }, out);
    }

    /**
     * @brief Adds the polynomial flux of wall face i_face (polynomial_wall_flux) to out, if the face has one:
     *        a wall of a fitted cell whose point data are usable.
     */
    KOKKOS_INLINE_FUNCTION
    bool fitted_wall_flux(const uint32_t i_face, rtype * out) const {
        if (!point_gradients.on() || cells_of_face(i_face, 1) >= 0 || !point_gradients.usable(i_face, 0)) return false;
        if (fitted_walls.extent(0) == 0 || !fitted_walls(i_face)) return false;
        const BoundaryCondition & bc = boundaries.bcs(boundaries.face_bc(i_face));
        if (!bc.is_wall()) return false;
        polynomial_wall_flux(i_face, bc, out);
        return true;
    }

    KOKKOS_INLINE_FUNCTION
    void operator()(const uint32_t i_face) const {
        rtype out[N_CONSERVATIVE] = {};
        flux(i_face, out);
        FOR_I_CONSERVATIVE face_flux(i_face, i) += out[i];
    }

    /** @brief Adds the face's viscous flux (from cell 0 into cell 1, times its area) to out. */
    KOKKOS_INLINE_FUNCTION
    void flux(const uint32_t i_face, rtype * out) const {
        const int32_t c0 = cells_of_face(i_face, 0);
        const int32_t c1 = cells_of_face(i_face, 1);
        if (c1 < 0 && wall_model.active()) {
            const BoundaryCondition & bc = boundaries.bcs(boundaries.face_bc(i_face));
            if (bc.modeled) {
                modeled_flux(i_face, bc, out);
                return;
            }
        }
        if (point_gradients.on() && point_gradients.usable(i_face, 0)) {
            if (c1 >= 0) {
                if (point_gradients.usable(i_face, 1)) {
                    polynomial_flux(i_face, out);
                    return;
                }
            } else {
                if (fitted_wall_flux(i_face, out)) return;
                const BoundaryCondition & bc = boundaries.bcs(boundaries.face_bc(i_face));
                if (bc.type == BoundaryType::SYMMETRY) {
                    polynomial_symmetry_flux(i_face, out);
                    return;
                }
            }
        }
        rtype n[N_DIM];
        rtype n_vec[N_DIM];
        FOR_I_DIM n_vec[i] = normals(i_face, i);
        unit<N_DIM>(n_vec, n);

        rtype q0[NQ], g0[NQ][N_DIM];
        cell_state(c0, q0, g0);
        rtype q_f[NQ], g_f[NQ][N_DIM];
        bool heat_flux_given = false;
        rtype heat_flux = 0.0;   // Into the domain
        bool symmetry = false;
        bool wall = false;

        if (c1 >= 0) {
            interior_face(i_face, q_f, g_f);
        } else {
            const BoundaryCondition & bc = boundaries.bcs(boundaries.face_bc(i_face));
            for (uint8_t k = 0; k < NQ; k++) {
                q_f[k] = q0[k];
                FOR_I_DIM g_f[k][i] = g0[k][i];
            }
            if (bc.is_wall()) {
                wall = true;
                rtype dn = 0.0;
                FOR_I_DIM dn += (face_coords(i_face, i) - cell_coords(c0, i)) * n[i];
                for (uint8_t k = 0; k < N_DIM; k++) q_f[k] = bc.data[1 + k];
                const uint8_t n_set = (bc.type == BoundaryType::WALL_ISOTHERMAL) ? NQ : N_DIM;
                if (bc.type == BoundaryType::WALL_ISOTHERMAL) q_f[N_DIM] = bc.data[0];
                for (uint8_t k = 0; k < n_set; k++) {
                    const rtype correction = (q_f[k] - q0[k]) / dn - dot<N_DIM>(g_f[k], n);
                    FOR_I_DIM g_f[k][i] += correction * n[i];
                }
                if (bc.type != BoundaryType::WALL_ISOTHERMAL) {
                    heat_flux_given = true;
                    heat_flux = (bc.type == BoundaryType::WALL_HEAT_FLUX) ? bc.data[N_DIM + 1] : 0.0_r;
                }
            } else if (bc.type == BoundaryType::SYMMETRY) {
                symmetry = true;
            } else if (boundaries.face_image_face(i_face) >= 0) {
                interior_face(static_cast<uint32_t>(boundaries.face_image_face(i_face)), q_f, g_f);
            } else if (bc.type == BoundaryType::OUTLET_EXTRAPOLATION || bc.type == BoundaryType::OUTLET_PRESSURE ||
                       bc.type == BoundaryType::OUTLET_MASS_FLOW ||
                       bc.type == BoundaryType::FARFIELD ||
                       bc.type == BoundaryType::PARTITION || bc.is_characteristic()) {
                // Zero normal derivatives across transmissive and outflow boundaries
                for (uint8_t k = 0; k < NQ; k++) {
                    const rtype g_n = dot<N_DIM>(g_f[k], n);
                    FOR_I_DIM g_f[k][i] -= g_n * n[i];
                }
            }
        }

        rtype mu = physics.viscosity(q_f[N_DIM]);
        rtype kappa = physics.conductivity(mu);
        if (sgs.extent(0) > 0) {
            // The wall shear stress and heat flux are molecular
            rtype mu_t = 0.0_r, kappa_t = 0.0_r;
            if (c1 >= 0) {
                mu_t = 0.5_r * (sgs(c0, 0) + sgs(c1, 0));
                kappa_t = 0.5_r * (sgs(c0, 1) + sgs(c1, 1));
            } else if (!wall) {
                mu_t = sgs(c0, 0);
                kappa_t = sgs(c0, 1);
            }
            if (sgs_only) mu = kappa = 0.0_r;
            mu += mu_t;
            kappa += kappa_t;
        }
        rtype tau_n[N_DIM];
        viscous_traction(mu, g_f, n, tau_n, axisymmetric ? hoop_divergence(face_coords(i_face, 1), q_f, g_f) : 0.0_r);
        rtype q_n = kappa * dot<N_DIM>(g_f[N_DIM], n);
        if (symmetry) {
            // Keep only the normal stress; the normal velocity vanishes on the plane,
            // so the normal stress does no work
            const rtype tau_nn = dot<N_DIM>(tau_n, n);
            FOR_I_DIM tau_n[i] = tau_nn * n[i];
            const rtype u_n = dot<N_DIM>(q_f, n);
            FOR_I_DIM q_f[i] -= u_n * n[i];
            q_n = 0.0;
        }
        if (heat_flux_given) {
            q_n = heat_flux;
        }

        rtype face[N_CONSERVATIVE];
        face[0] = 0.0;
        FOR_I_DIM face[1 + i] = tau_n[i];
        face[N_DIM + 1] = dot<N_DIM>(q_f, tau_n) + q_n;

        const rtype A = face_area(i_face);
        FOR_I_CONSERVATIVE out[i] += A * face[i];
    }
};

#endif // VISCOUS_FLUX_H
