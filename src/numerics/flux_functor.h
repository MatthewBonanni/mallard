/**
 * @file flux_functor.h
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Convective flux functor.
 * @version 0.2
 * @date 2024-11-26
 *
 * @copyright Copyright (c) 2024 Matthew Bonanni
 *
 */

#ifndef FLUX_FUNCTOR_H
#define FLUX_FUNCTOR_H

#include <Kokkos_Core.hpp>

#include "common.h"
#include "face_weights.h"
#include "boundary.h"
#include "periodic_maps.h"
#include "riemann_solver.h"

/**
 * @brief Low-Mach correction of Thornber et al. (J. Comput. Phys. 227, 2008):
 *        scales the jump of the reconstructed velocity across a face by
 *        z = min(1, max(M_L, M_R, M_cut)), keeping its mean. Upwind fluxes
 *        otherwise damp velocity jumps at the sound speed, a dissipation that
 *        does not vanish as M -> 0; with the correction it scales with the flow
 *        speed. The cutoff M_cut keeps some acoustic damping in gas nearly at
 *        rest, like the cutoff Mach number of preconditioned all-speed schemes
 *        (Weiss & Smith, AIAA J. 33(11), 1995). Supersonic faces (z = 1) are
 *        untouched.
 */
KOKKOS_INLINE_FUNCTION
void low_mach_correction(rtype * W_l, rtype * W_r, const rtype gamma, const rtype M_cut) {
    const rtype M_l2 = fma_dot<N_DIM>(W_l + 1, W_l + 1) * W_l[0] / (gamma * W_l[N_DIM + 1]);
    const rtype M_r2 = fma_dot<N_DIM>(W_r + 1, W_r + 1) * W_r[0] / (gamma * W_r[N_DIM + 1]);
    const rtype z = Kokkos::fmin(1.0_r, Kokkos::fmax(M_cut, Kokkos::sqrt(Kokkos::fmax(M_l2, M_r2))));
    FOR_I_DIM {
        const rtype mean = 0.5_r * (W_l[1 + i] + W_r[1 + i]);
        const rtype half_jump = 0.5_r * (W_l[1 + i] - W_r[1 + i]);
        W_l[1 + i] = fmadd(z, half_jump, mean);
        W_r[1 + i] = fmadd(-z, half_jump, mean);
    }
}

/**
 * @brief Unit normal at quadrature point q of face f: the point's own on
 *        curved meshes (quad_normals, (face, q, dim)), else the face's n_face.
 */
KOKKOS_INLINE_FUNCTION
const rtype * quad_normal(const Kokkos::View<rtype ***> & quad_normals, const uint32_t f, const uint8_t q,
                          const rtype * n_face, rtype * n_q) {
    if (quad_normals.extent(0) == 0) return n_face;
    FOR_I_DIM n_q[i] = quad_normals(f, q, i);
    return n_q;
}

/**
 * @brief Upwind fraction of a face of the hybrid convective flux: the larger of
 *        its cells' (boundary faces other than walls and symmetry planes, whose
 *        mirror states make the central flux exact, take the Riemann flux).
 */
KOKKOS_INLINE_FUNCTION
rtype face_upwind_fraction(const Kokkos::View<rtype *> & upwind, const BoundaryData & boundaries,
                           const int32_t c0, const int32_t c1, const uint32_t i_face) {
    if (c1 >= 0) return Kokkos::fmax(upwind(c0), upwind(c1));
    const BoundaryCondition & bc = boundaries.bcs(boundaries.face_bc(i_face));
    return (bc.is_wall() || bc.type == BoundaryType::SYMMETRY) ? upwind(c0) : 1.0_r;
}

/**
 * @brief Smooth upwind fraction of an indicator E with threshold T: the
 *        logistic 1 / (1 + exp(-s (E / T - 1))) of Hennemann et al. (J.
 *        Comput. Phys. 426, 2021), s = ln((1 - a) / a) with a = 1e-4, so 1/2 at
 *        E = T and 1e-4 at E = 0; below 1e-3 it is 0 (smooth regions stay
 *        exactly central) and above 1 - 1e-3 it is 1.
 */
KOKKOS_INLINE_FUNCTION
rtype smooth_upwind_fraction(const rtype indicator, const rtype threshold) {
    if (!(threshold > 0.0_r)) return 1.0_r;
    constexpr rtype sharpness = 9.21024036697585_r;
    constexpr rtype snap = 1.0e-3_r;
    const rtype alpha = 1.0_r / (1.0_r + Kokkos::exp(sharpness * (1.0_r - indicator / threshold)));
    return alpha < snap ? 0.0_r : (alpha > 1.0_r - snap ? 1.0_r : alpha);
}

/**
 * @brief Upwind fraction of each cell for the hybrid convective flux: 1 where
 *        the Ducros sensor restricted to compressions (Ducros et al. 1999;
 *        Bhagatwala & Lele 2009), theta = (div u)^2 / ((div u)^2 + |omega|^2
 *        + eps) for div u < 0, exceeds the threshold (shocks), else the floor.
 *        eps = (dilatation_scale c / h)^2, with the cell's sound speed c and
 *        size h = V^(1/N_DIM), a rate squared in any units: round-off
 *        compressions of uniform flow, where omega is round-off too, are
 *        not shocks. With a contact threshold, also 1 where the contact
 *        indicator psi = h_s |s|, s = grad rho / rho - grad p / (gamma p),
 *        the relative change across the cell of the density at constant
 *        pressure (contacts, thermal and flame fronts; zero in acoustic
 *        waves), exceeds it. h_s = 2 V / sum_f |A_f . s| / |s| is the
 *        cell's mean width along s (volume over projected area): a box's
 *        side across the front. It is off where the thickened flame model
 *        thickens the flame (F > 1): it spans n_res cells by construction,
 *        and upwinding it slows it (docs/design/les.md, section 4.3). With
 *        smooth blending each indicator gives smooth_upwind_fraction
 *        instead of a switch.
 *        gradients(c, 0, i) = d rho / d x_i, gradients(c, 1 + k, i) =
 *        d u_k / d x_i, gradients(c, N_DIM + 1, i) = d p / d x_i.
 */
struct UpwindSensorFunctor {
    Kokkos::View<rtype *[N_CONSERVATIVE][N_DIM]> gradients;
    Kokkos::View<rtype *[N_CONSERVATIVE]> W;
    Kokkos::View<rtype *> volume;
    rtype gamma;
    Kokkos::View<rtype *, Kokkos::LayoutStride> cell_gamma;  // gas mixtures, else empty (gamma)
    Kokkos::View<rtype *> upwind;
    rtype threshold;
    rtype floor;
    rtype dilatation_scale;
    rtype contact_threshold = 0.0_r;  // 0: no contact indicator
    bool smooth = false;
    Kokkos::View<rtype *[3]> thickening = {};  // TFLES (F, E, Omega) of each cell, else empty
    Kokkos::View<uint32_t *> offsets_faces_of_cell = {};  // the contact indicator's cell widths
    Kokkos::View<uint32_t *> faces_of_cell = {};
    Kokkos::View<rtype *[N_DIM]> face_normals = {};  // area vectors

    KOKKOS_INLINE_FUNCTION
    void operator()(const uint32_t c) const {
        rtype div = 0.0_r;
        FOR_I_DIM div += gradients(c, 1 + i, i);
        rtype omega2;
        if constexpr (N_DIM == 2) {
            const rtype w = gradients(c, 2, 0) - gradients(c, 1, 1);
            omega2 = w * w;
        } else {
            omega2 = 0.0_r;
            for (uint8_t k = 0; k < 3; k++) {
                const uint8_t a = static_cast<uint8_t>((k + 1) % 3), b = static_cast<uint8_t>((k + 2) % 3);
                const rtype w = gradients(c, 1 + b, a) - gradients(c, 1 + a, b);
                omega2 += w * w;
            }
        }
        const rtype g = cell_gamma.extent(0) > 0 ? cell_gamma(c) : gamma;
        rtype h2;
        if constexpr (N_DIM == 2) {
            h2 = volume(c);
        } else {
            const rtype h = Kokkos::cbrt(volume(c));
            h2 = h * h;
        }
        const rtype eps = dilatation_scale * dilatation_scale * g * W(c, N_DIM + 1) / (W(c, 0) * h2);
        const rtype div2 = div * div;
        rtype phi = floor;
        if (smooth) {
            // threshold 1 disables the shock indicator, as it does the switch
            if (div < 0.0_r && threshold < 1.0_r) {
                phi = Kokkos::fmax(phi, smooth_upwind_fraction(div2 / (div2 + omega2 + eps), threshold));
            }
        } else if (div < 0.0_r && div2 > threshold * (div2 + omega2 + eps)) {
            phi = 1.0_r;
        }
        if (contact_threshold > 0.0_r && !(thickening.extent(0) > 0 && thickening(c, 0) > 1.0_r)) {
            const rtype rho = W(c, 0), gp = g * W(c, N_DIM + 1);
            rtype s[N_DIM];
            rtype s2 = 0.0_r;
            FOR_I_DIM {
                s[i] = gradients(c, 0, i) / rho - gradients(c, N_DIM + 1, i) / gp;
                s2 += s[i] * s[i];
            }
            // h |s| with h = 2 V / sum_f |A_f . s / |s||, the cell's mean width along s
            rtype projected = 0.0_r;
            for (uint32_t k = offsets_faces_of_cell(c); k < offsets_faces_of_cell(c + 1); k++) {
                const uint32_t f = faces_of_cell(k);
                rtype a = 0.0_r;
                FOR_I_DIM a += face_normals(f, i) * s[i];
                projected += Kokkos::fabs(a);
            }
            const rtype psi = projected > 0.0_r ? 2.0_r * volume(c) * s2 / projected : 0.0_r;
            phi = Kokkos::fmax(phi, smooth ? smooth_upwind_fraction(psi, contact_threshold)
                                           : (psi > contact_threshold ? 1.0_r : 0.0_r));
        }
        upwind(c) = phi;
    }
};

/**
 * @brief The two cells' W of an interior face for the hybrid flux's central
 *        part, cell 1's in the face's (cell 0's) frame: at every face with
 *        central = "cell_averages" (docs/design/les.md, section 4.4), and with
 *        "reconstructed" at the faces of cells next to open boundaries
 *        (section 4.5). Off (W_cells empty): the central part takes the
 *        reconstructed states.
 */
struct CentralStates {
    Kokkos::View<rtype *[N_CONSERVATIVE]> W_cells;
    PeriodicMaps periodic;
    Kokkos::View<uint8_t *> face_shift;
    Kokkos::View<uint8_t *> faces;  // nonzero at the faces that take the cells' values; empty: every face

    /** @brief Whether interior face i_face takes the cells' values. */
    KOKKOS_INLINE_FUNCTION
    bool at(const uint32_t i_face) const { return W_cells.extent(0) > 0 && (faces.extent(0) == 0 || faces(i_face)); }

    KOKKOS_INLINE_FUNCTION
    void load(const uint32_t i_face, const int32_t c0, const int32_t c1, rtype * W_0, rtype * W_1) const {
        FOR_I_CONSERVATIVE {
            W_0[i] = W_cells(c0, i);
            W_1[i] = W_cells(c1, i);
        }
        if (periodic.rotated()) periodic.rotate(face_shift(i_face), W_1 + 1);
    }
};

/**
 * @brief Integrates the convective flux over every face into face_flux, the
 *        rate of change it causes in cells_of_face(:, 0) (cells_of_face(:, 1)
 *        receives its negative). Boundary faces use the boundary ghost state
 *        as the right state. Characteristic boundaries take the low-Mach
 *        correction like interior faces: without it, the different
 *        dissipation of the boundary cell's two sides holds the outlet
 *        pressure of a steady shear flow away from its target.
 *
 * Face normals point from cells_of_face(:, 0) to cells_of_face(:, 1), i.e.
 * out of the domain on boundary faces.
 */
template <typename T_riemann_solver>
struct ConvectiveFluxFunctor {
    Kokkos::View<rtype *[N_DIM]> normals;
    Kokkos::View<rtype *> face_area;
    Kokkos::View<int32_t *[2]> cells_of_face;
    Kokkos::View<rtype *> quad_weights;
    FaceWeights<> face_weights;  // (face, q): 3D, zero on padding points; 2D axisymmetric, Gauss weight times r; else empty
    Kokkos::View<rtype **[2][N_CONSERVATIVE]> face_solution;
    BoundaryData boundaries;
    Kokkos::View<rtype *[N_CONSERVATIVE]> face_flux;
    rtype gamma;
    rtype low_mach_cutoff;  // 1 disables the low-Mach correction
    Kokkos::View<rtype *> upwind;  // hybrid flux: upwind fraction of each cell (UpwindSensorFunctor), else empty
    Kokkos::View<rtype ***> quad_normals;  // curved meshes: (face, q, dim) unit normals; else empty
    CentralStates central_states;  // hybrid flux: the cells' W where the central part takes them
    TwoPointFlux two_point = TwoPointFlux::KEEP;  // hybrid flux: the central part's two-point flux
    HybridDissipation dissipation = HybridDissipation::RIEMANN;  // hybrid flux: its dissipation on interior faces

    KOKKOS_INLINE_FUNCTION
    void operator()(const uint32_t i_face) const {
        rtype out[N_CONSERVATIVE];
        flux(i_face, out);
        FOR_I_CONSERVATIVE face_flux(i_face, i) = out[i];
    }

    /** @brief The face's flux from cell 0 into cell 1 (into the domain at boundary faces), times its area. */
    KOKKOS_INLINE_FUNCTION
    void flux(const uint32_t i_face, rtype * out) const {
        uint8_t n_quad;
        if constexpr (N_DIM == 2) {
            n_quad = static_cast<uint8_t>(quad_weights.extent(0));
        } else {
            n_quad = static_cast<uint8_t>(face_weights.extent(1));
        }
        const int32_t c1 = cells_of_face(i_face, 1);
        rtype n_unit[N_DIM];
        rtype n_vec[N_DIM];
        FOR_I_DIM n_vec[i] = normals(i_face, i);
        unit<N_DIM>(n_vec, n_unit);

        const bool hybrid = upwind.extent(0) > 0;
        const rtype phi =
            hybrid ? face_upwind_fraction(upwind, boundaries, cells_of_face(i_face, 0), c1, i_face) : 1.0_r;
        const bool cell_central = hybrid && c1 >= 0 && central_states.at(i_face);
        rtype W_0[N_CONSERVATIVE], W_1[N_CONSERVATIVE];
        if (cell_central) central_states.load(i_face, cells_of_face(i_face, 0), c1, W_0, W_1);
        const bool entropy_stable = cell_central && dissipation == HybridDissipation::ENTROPY_STABLE;
        rtype dv_cells[N_CONSERVATIVE];
        if (entropy_stable) {
            rtype v_0[N_CONSERVATIVE];
            riemann::entropy_variables(W_0, gamma, v_0);
            riemann::entropy_variables(W_1, gamma, dv_cells);
            FOR_I_CONSERVATIVE dv_cells[i] -= v_0[i];
        }

        rtype total[N_CONSERVATIVE] = {};
        for (uint8_t i_quad = 0; i_quad < n_quad; i_quad++) {
            rtype n_q[N_DIM];
            const rtype * n_point = quad_normal(quad_normals, i_face, i_quad, n_unit, n_q);
            rtype w_q;
            if constexpr (N_DIM == 2) {
                w_q = face_weights.extent(0) ? face_weights(i_face, i_quad) : quad_weights(i_quad);
            } else {
                w_q = face_weights(i_face, i_quad);
                if (w_q == 0.0_r) continue;
            }
            rtype W_l[N_CONSERVATIVE], W_r[N_CONSERVATIVE], flux_q[N_CONSERVATIVE];
            FOR_I_CONSERVATIVE W_l[i] = face_solution(i_face, i_quad, 0, i);
            if (c1 >= 0) {
                FOR_I_CONSERVATIVE W_r[i] = face_solution(i_face, i_quad, 1, i);
            } else {
                boundaries.exterior_W(i_face, i_quad, n_quad, W_l, n_point, face_solution, W_r);
                if (boundaries.bcs(boundaries.face_bc(i_face)).flux_of_ghost()) FOR_I_CONSERVATIVE W_l[i] = W_r[i];
            }
            rtype central[N_CONSERVATIVE] = {};
            if (hybrid) {
                riemann::two_point_flux(two_point, central, n_point, cell_central ? W_0 : W_l,
                                        cell_central ? W_1 : W_r, gamma);
            }
            if (entropy_stable) {
                FOR_I_CONSERVATIVE flux_q[i] = central[i];
                if (phi > 0.0_r) {
                    rtype v_l[N_CONSERVATIVE], dv_faces[N_CONSERVATIVE], D[N_CONSERVATIVE];
                    riemann::entropy_variables(W_l, gamma, v_l);
                    riemann::entropy_variables(W_r, gamma, dv_faces);
                    FOR_I_CONSERVATIVE dv_faces[i] -= v_l[i];
                    riemann::EntropyStableDissipation(W_0, W_1, gamma).flux(dv_cells, dv_faces, n_point, D);
                    FOR_I_CONSERVATIVE flux_q[i] = fmadd(phi, D[i], flux_q[i]);
                }
            } else if (phi > 0.0_r) {
                if (low_mach_cutoff < 1.0_r &&
                    (c1 >= 0 || boundaries.bcs(boundaries.face_bc(i_face)).is_characteristic())) {
                    low_mach_correction(W_l, W_r, gamma, low_mach_cutoff);
                }
                T_riemann_solver::calc_flux(flux_q, n_point, W_l, W_r, gamma);
                if (hybrid) FOR_I_CONSERVATIVE flux_q[i] = fmadd(phi, flux_q[i] - central[i], central[i]);
            } else {
                FOR_I_CONSERVATIVE flux_q[i] = central[i];
            }
            FOR_I_CONSERVATIVE total[i] = fmadd(w_q, flux_q[i], total[i]);
        }

        // Weights sum to 2 (Gauss-Legendre on [-1, 1] in 2D), on curved faces
        // to twice their area over face_area
        const rtype scale = 0.5_r * face_area(i_face);
        FOR_I_CONSERVATIVE out[i] = -scale * total[i];
    }
};

/**
 * @brief Sums the face fluxes of each cell into its RHS in faces_of_cell
 *        order, so that the result does not depend on thread scheduling.
 */
struct FaceFluxSumFunctor {
    Kokkos::View<uint32_t *> offsets_faces_of_cell;
    Kokkos::View<uint32_t *> faces_of_cell;
    Kokkos::View<int32_t *[2]> cells_of_face;
    Kokkos::View<rtype *[N_CONSERVATIVE]> face_flux;
    Kokkos::View<rtype *[N_CONSERVATIVE]> rhs;
    PeriodicMaps periodic;
    Kokkos::View<uint8_t *> face_shift;

    KOKKOS_INLINE_FUNCTION
    void operator()(const uint32_t i_cell) const {
        rtype sum[N_CONSERVATIVE] = {};
        const bool rotated = periodic.rotated();
        for (uint32_t k = offsets_faces_of_cell(i_cell); k < offsets_faces_of_cell(i_cell + 1); k++) {
            const uint32_t i_face = faces_of_cell(k);
            const rtype sign = (cells_of_face(i_face, 0) == static_cast<int32_t>(i_cell)) ? 1.0 : -1.0;
            if (rotated && sign < 0.0_r) {
                // The flux is in the face's (cell 0's) frame
                rtype F[N_CONSERVATIVE];
                FOR_I_CONSERVATIVE F[i] = face_flux(i_face, i);
                periodic.rotate_state(face_shift(i_face), F, true);
                FOR_I_CONSERVATIVE sum[i] -= F[i];
                continue;
            }
            FOR_I_CONSERVATIVE sum[i] += sign * face_flux(i_face, i);
        }
        FOR_I_CONSERVATIVE rhs(i_cell, i) = sum[i];
    }
};

#endif // FLUX_FUNCTOR_H
