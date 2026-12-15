/**
 * @file teno_scalars.h
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Face values of a gas mixture's cell scalars with the TENO stencils
 *        of the flow block.
 * @version 0.3
 * @date 2026-10-03
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#ifndef TENO_SCALARS_H
#define TENO_SCALARS_H

#include <Kokkos_Core.hpp>

#include "boundary.h"
#include "common.h"
#include "face_reconstruction.h"
#include "mesh.h"
#include "scalar_reconstruction.h"
#include "teno.h"

/**
 * @brief Linear reconstruction of the scalars [Y_1 .. Y_Ns, gamma, e0] with
 *        the weights the flow block already uses: the large central stencil
 *        in smooth cells, and in troubled cells, on each face, the stencils
 *        that TENO selected for the entropy (contact) field there, which the
 *        species share. The weights are the same for every scalar, so mass
 *        fractions summing to one sum to one at every face point. The cell's
 *        bound-preserving factor theta (ScalarReconstruction) scales the
 *        deviation from the cell value. With theta, a troubled cell bounds
 *        each mass fraction by its own factor b_k, the largest in [0, 1]
 *        keeping it within its bounds (species_bounds), and its most abundant species takes what the others give
 *        up, Y_m = Y_m,c - theta sum_k b_k (Y_k - Y_k,c), so that they still
 *        sum to one; theta then keeps that species within its own range.
 *
 * Implements the face-value interface of ScalarFaceValues.
 */
template <uint8_t DEG>
struct TENOScalarValues {
    static constexpr uint8_t NK = teno::n_dof(DEG);
    static constexpr uint8_t MAX_Q = teno::MAX_FACE_QUAD;

    Kokkos::View<uint32_t *> offsets_faces_of_cell;
    Kokkos::View<uint32_t *> faces_of_cell;
    Kokkos::View<int32_t *[2]> cells_of_face;
    FaceNodes face_nodes;
    NodeCoords node_coords;
    Kokkos::View<rtype *[N_DIM]> cell_coords;
    Kokkos::View<rtype *[N_DIM]> face_coords;
    PeriodicMaps periodic;
    Kokkos::View<uint8_t *> face_shift;
    Kokkos::View<rtype **> quad_points;
    Kokkos::View<rtype ***> face_quad_points;
    FaceWeights<> face_quad_weights;
    Kokkos::View<rtype *[4]> face_rule;
    Kokkos::View<rtype *> scale;
    Kokkos::View<uint32_t *> cell_shape;
    Kokkos::View<rtype **> basis_mean;
    Kokkos::View<uint16_t *> stencil_large_size;
    teno::PackedStencils stencil_large;
    Kokkos::View<uint16_t **> stencil_small_size;
    teno::PackedStencils stencil_small;
    Kokkos::View<rtype *> sigma;
    Kokkos::View<uint8_t **> selection;
    rtype sigma_threshold;
    BoundaryData boundaries;
    Kokkos::View<rtype **, Kokkos::LayoutRight> scalars;
    Kokkos::View<rtype *> theta;  // (cell); empty: no scaling
    uint32_t n_species;
    Kokkos::View<int32_t *> boundary_faces;  // TENO::boundary_faces
    // Output (ScalarPointValues): one choice per cell for all its faces (TENO::species_selection), else empty
    Kokkos::View<uint8_t *> cell_selection = {};
    bool independent = false;  // flamelet scalars: each bounded by its own factor, none takes up the others' cuts

    /** @brief The stencil choice of cell c on face f (side `side`). */
    KOKKOS_INLINE_FUNCTION
    uint8_t mask_of(const uint32_t c, const uint32_t f, const uint8_t side) const {
        return cell_selection.extent(0) ? cell_selection(c) : selection(f, side);
    }

    KOKKOS_INLINE_FUNCTION
    uint8_t n_quad() const {
        if constexpr (N_DIM == 2) {
            return static_cast<uint8_t>(quad_points.extent(0));
        } else {
            return static_cast<uint8_t>(face_quad_weights.extent(1));
        }
    }

    KOKKOS_INLINE_FUNCTION
    uint8_t n_faces(const uint32_t c) const {
        return static_cast<uint8_t>(offsets_faces_of_cell(c + 1) - offsets_faces_of_cell(c));
    }

    /** @brief Scalar j of a stencil entry: cell c, or its mirror across boundary face f. */
    KOKKOS_INLINE_FUNCTION
    rtype entry_value(const int32_t c, const int32_t code, const uint32_t j) const {
        int32_t row, rel_row;
        const int32_t f = teno::entry_face(code, boundary_faces, row, rel_row);
        if (f >= 0) {
            rtype value;
            if (boundaries.prescribed_scalar(boundaries.face_bc(f), j, n_species, value)) return value;
        }
        return scalars(c, j);
    }

    /** @brief 3D meshes without curved faces: the nodes of face f, which face_point places its points from. */
    KOKKOS_INLINE_FUNCTION
    PlanarFace planar_nodes(const uint32_t f) const {
        if constexpr (N_DIM == 2) {
            return {};
        } else {
            return face_quad_points.extent(0) > 0 ? PlanarFace() : planar_face(face_nodes, node_coords, f);
        }
    }

    /** @brief Point q of face f (nodes: planar_nodes(f)) in cell c's frame; false for padding points. */
    KOKKOS_INLINE_FUNCTION
    bool face_point(const uint32_t f, const uint8_t q, const uint32_t c, const PlanarFace & nodes, rtype * p) const {
        const uint8_t s = (cells_of_face(f, 1) == static_cast<int32_t>(c)) ? face_shift(f) : 0;
        rtype x[N_DIM];
        if constexpr (N_DIM == 2) {
            if (face_quad_points.extent(0) > 0) {
                // Curved meshes: the faces' own points
                FOR_I_DIM x[i] = face_quad_points(f, q, i);
            } else {
                const uint32_t node_0 = face_nodes(f, 0);
                const uint32_t node_1 = face_nodes(f, 1);
                const rtype s_q = 0.5_r * quad_points(q, 0);
                x[0] = face_coords(f, 0) + s_q * (node_coords(node_1, 0) - node_coords(node_0, 0));
                x[1] = face_coords(f, 1) + s_q * (node_coords(node_1, 1) - node_coords(node_0, 1));
            }
        } else {
            if (face_quad_weights(f, q) == 0.0_r) return false;
            if (face_quad_points.extent(0) > 0) {
                FOR_I_DIM x[i] = face_quad_points(f, q, i);
            } else {
                planar_face_point(nodes, face_rule, q, x);
            }
        }
        periodic.backward(s, x, p);
        return true;
    }

    /** @brief Monomials minus their cell means at point q of face f (nodes: planar_nodes(f)), in cell c's frame. */
    KOKKOS_INLINE_FUNCTION
    bool face_point_basis(const uint32_t f, const uint8_t q, const uint32_t c, const PlanarFace & nodes,
                          rtype * psi) const {
        rtype p[N_DIM];
        if (!face_point(f, q, c, nodes, p)) return false;
        const rtype h = scale(c);
        if constexpr (N_DIM == 2) {
            teno::monomials(DEG, (p[0] - cell_coords(c, 0)) / h, (p[1] - cell_coords(c, 1)) / h, psi);
        } else {
            rtype xi[N_DIM];
            FOR_I_DIM xi[i] = (p[i] - cell_coords(c, i)) / h;
            teno::monomials(DEG, xi, psi);
        }
        const uint32_t row = cell_shape(c);
        for (uint8_t l = 0; l < NK; l++) psi[l] -= basis_mean(row, l);
        return true;
    }

    KOKKOS_INLINE_FUNCTION
    void large_coefficients(const uint32_t c, const uint32_t j, rtype * a) const {
        const rtype S_c = scalars(c, j);
        for (uint8_t l = 0; l < NK; l++) a[l] = 0.0_r;
        const teno::PackedStencils::Row stencil = stencil_large.row(c);
        rtype spread = 0.0_r;
        for (uint16_t s = 0; s < stencil_large_size(c); s++) {
            const rtype d = entry_value(stencil.cell(s), stencil.face(s), j) - S_c;
            spread = Kokkos::fmax(spread, Kokkos::fabs(d));
            for (uint8_t l = 0; l < NK; l++) a[l] += stencil.pinv<NK>(s, l) * d;
        }
        if (j < n_species && spread <= SPECIES_NOISE) {
            for (uint8_t l = 0; l < NK; l++) a[l] = 0.0_r;
        }
    }

    KOKKOS_INLINE_FUNCTION
    void sector_coefficients(const uint32_t c, const uint8_t s, const uint32_t j, rtype * a) const {
        const rtype S_c = scalars(c, j);
        for (uint8_t l = 0; l < teno::NK_SMALL; l++) a[l] = 0.0_r;
        // The cell's sector stencils are stored one after another
        uint16_t start = 0;
        for (uint8_t t = 0; t < s; t++) start += stencil_small_size(c, t);
        const teno::PackedStencils::Row stencil = stencil_small.row(c);
        rtype spread = 0.0_r;
        for (uint16_t e = 0; e < stencil_small_size(c, s); e++) {
            const rtype d = entry_value(stencil.cell(start + e), stencil.face(start + e), j) - S_c;
            spread = Kokkos::fmax(spread, Kokkos::fabs(d));
            for (uint8_t l = 0; l < teno::NK_SMALL; l++) a[l] += stencil.pinv<teno::NK_SMALL>(start + e, l) * d;
        }
        if (j < n_species && spread <= SPECIES_NOISE) {
            for (uint8_t l = 0; l < teno::NK_SMALL; l++) a[l] = 0.0_r;
        }
    }

    /** @brief Whether cell c bounds each mass fraction by its own factor: troubled, with theta. */
    KOKKOS_INLINE_FUNCTION
    bool own_bounds(const uint32_t c) const { return theta.extent(0) > 0 && sigma(c) >= sigma_threshold; }

    /** @brief The most abundant species of cell c (the first, of equals). */
    KOKKOS_INLINE_FUNCTION
    uint32_t major(const uint32_t c) const {
        uint32_t m = 0;
        for (uint32_t k = 1; k < n_species; k++) {
            if (scalars(c, k) > scalars(c, m)) m = k;
        }
        return m;
    }

    /** @brief Smallest and largest scalar j of cell c and its face neighbors. */
    KOKKOS_INLINE_FUNCTION
    void neighbor_range(const uint32_t c, const uint32_t j, rtype & lo, rtype & hi) const {
        lo = hi = scalars(c, j);
        const uint32_t begin = offsets_faces_of_cell(c);
        for (uint8_t i = 0; i < n_faces(c); i++) {
            const uint32_t f = faces_of_cell(begin + i);
            const int32_t c0 = cells_of_face(f, 0), c1 = cells_of_face(f, 1);
            const int32_t nb = (c0 == static_cast<int32_t>(c)) ? c1 : c0;
            if (nb < 0) continue;
            lo = Kokkos::fmin(lo, scalars(nb, j));
            hi = Kokkos::fmax(hi, scalars(nb, j));
        }
    }

    /** @brief Largest b in [0, 1] keeping S_c + b (S - S_c) within [lo, hi] at every face point of cell c. */
    KOKKOS_INLINE_FUNCTION
    rtype fit_factor(const uint32_t c, const rtype S_c, const rtype S[][MAX_Q], const rtype lo, const rtype hi) const {
        rtype b = 1.0_r;
        for (uint8_t k = 0; k < n_faces(c); k++) {
            for (uint8_t q = 0; q < n_quad(); q++) {
                const rtype d = S[k][q] - S_c;
                if (d > 0.0_r) b = Kokkos::fmin(b, (hi - S_c) / d);
                if (d < 0.0_r) b = Kokkos::fmin(b, (lo - S_c) / d);
            }
        }
        return Kokkos::fmax(b, 0.0_r);
    }

    /**
     * @brief Troubled cell c: the bounds of mass fraction j at its face points, within [0, 1] and the range of
     *        the cell and its face neighbors, and no farther above the cell value than the lower bound is below
     *        it, nor below than the upper is above: so a species the cell holds none of (or nothing but) stays
     *        so at its faces, and cannot flow out of a cell that does not hold it.
     */
    KOKKOS_INLINE_FUNCTION
    void species_bounds(const uint32_t c, const uint32_t j, rtype & lo, rtype & hi) const {
        neighbor_range(c, j, lo, hi);
        lo = Kokkos::fmax(lo, 0.0_r);
        hi = Kokkos::fmin(hi, 1.0_r);
        const rtype S_c = scalars(c, j);
        const rtype room = Kokkos::fmin(S_c - lo, hi - S_c);
        lo = S_c - room;
        hi = S_c + room;
    }

    /** @brief Troubled cell c: the own factor b_j of mass fraction j, given its values S without any factor. */
    KOKKOS_INLINE_FUNCTION
    rtype own_factor(const uint32_t c, const uint32_t j, const rtype S[][MAX_Q]) const {
        rtype lo, hi;
        species_bounds(c, j, lo, hi);
        return fit_factor(c, scalars(c, j), S, lo, hi);
    }

    /**
     * @brief Scalar j of cell c at the points of its local face k, given the
     *        large-stencil coefficients aK and (troubled cells) the sector
     *        ones, its deviation from the cell value scaled by t.
     */
    KOKKOS_INLINE_FUNCTION
    void evaluate(const uint32_t c, const uint32_t j, const uint8_t k, const rtype * aK,
                  const rtype aS[][teno::NK_SMALL], const rtype t, rtype * out) const {
        const uint32_t f = faces_of_cell(offsets_faces_of_cell(c) + k);
        const uint8_t side = (cells_of_face(f, 0) == static_cast<int32_t>(c)) ? 0 : 1;
        const bool troubled = sigma(c) >= sigma_threshold;
        const uint8_t mask = troubled ? mask_of(c, f, side) : TENO::SELECT_LARGE;
        uint8_t n_kept = 0;
        for (uint8_t s = 0; s < teno::MAX_FACES; s++) n_kept += (mask != TENO::SELECT_LARGE && ((mask >> s) & 1u));
        const rtype S_c = scalars(c, j);
        const PlanarFace nodes = planar_nodes(f);
        for (uint8_t q = 0; q < n_quad(); q++) {
            rtype psi[NK];
            if (!face_point_basis(f, q, c, nodes, psi)) {
                out[q] = S_c;
                continue;
            }
            rtype d = 0.0_r;
            if (n_kept == 0) {
                for (uint8_t l = 0; l < NK; l++) d += aK[l] * psi[l];
            } else {
                for (uint8_t s = 0; s < teno::MAX_FACES; s++) {
                    if (!((mask >> s) & 1u)) continue;
                    rtype p = 0.0_r;
                    for (uint8_t l = 0; l < teno::NK_SMALL; l++) p += aS[s][l] * psi[l];
                    d += p / n_kept;
                }
            }
            out[q] = S_c + t * d;
        }
    }

    /** @brief Deviation of scalar j's polynomial in cell c from the cell value at offset r, as point_value. */
    KOKKOS_INLINE_FUNCTION
    rtype point_deviation(const uint32_t c, const rtype * r, const rtype * aK, const rtype aS[][teno::NK_SMALL]) const {
        const bool troubled = sigma(c) >= sigma_threshold;
        const uint8_t mask = troubled ? cell_selection(c) : TENO::SELECT_LARGE;
        uint8_t n_kept = 0;
        for (uint8_t s = 0; s < teno::MAX_FACES; s++) n_kept += (mask != TENO::SELECT_LARGE && ((mask >> s) & 1u));
        const rtype h = scale(c);
        rtype psi[NK];
        if constexpr (N_DIM == 2) {
            teno::monomials(DEG, r[0] / h, r[1] / h, psi);
        } else {
            rtype xi[N_DIM];
            FOR_I_DIM xi[i] = r[i] / h;
            teno::monomials(DEG, xi, psi);
        }
        const uint32_t row = cell_shape(c);
        for (uint8_t l = 0; l < NK; l++) psi[l] -= basis_mean(row, l);
        rtype d = 0.0_r;
        if (n_kept == 0) {
            for (uint8_t l = 0; l < NK; l++) d += aK[l] * psi[l];
        } else {
            for (uint8_t s = 0; s < teno::MAX_FACES; s++) {
                if (!((mask >> s) & 1u)) continue;
                rtype p = 0.0_r;
                for (uint8_t l = 0; l < teno::NK_SMALL; l++) p += aS[s][l] * psi[l];
                d += p / n_kept;
            }
        }
        return d;
    }

    /**
     * @brief Scalar j of cell c at offset r from its centroid, as evaluate() at a face point; with
     *        cell_selection, whose one choice holds anywhere in the cell.
     */
    KOKKOS_INLINE_FUNCTION
    rtype point_value(const uint32_t c, const uint32_t j, const rtype * r, const rtype * aK,
                      const rtype aS[][teno::NK_SMALL]) const {
        if (j < n_species && own_bounds(c)) {
            const uint32_t m = major(c);
            rtype S[teno::MAX_FACES][MAX_Q];
            if (independent || j != m) {
                scaled_cell_values(c, j, 1.0_r, S);
                return scalars(c, j) + theta(c) * own_factor(c, j, S) * point_deviation(c, r, aK, aS);
            }
            rtype given = 0.0_r;
            for (uint32_t k = 0; k < n_species; k++) {
                if (k == m) continue;
                rtype bK[NK];
                rtype bS[teno::MAX_FACES][teno::NK_SMALL];
                coefficients(c, k, bK, bS);
                for (uint8_t i = 0; i < n_faces(c); i++) evaluate(c, k, i, bK, bS, 1.0_r, S[i]);
                given += own_factor(c, k, S) * point_deviation(c, r, bK, bS);
            }
            return scalars(c, m) - theta(c) * given;
        }
        const rtype t = theta.extent(0) ? theta(c) : 1.0_r;
        return scalars(c, j) + t * point_deviation(c, r, aK, aS);
    }

    /** @brief Coefficients of cell c for scalar j: large, and the sectors its troubled faces use. */
    KOKKOS_INLINE_FUNCTION
    void coefficients(const uint32_t c, const uint32_t j, rtype * aK, rtype aS[][teno::NK_SMALL]) const {
        large_coefficients(c, j, aK);
        if (sigma(c) < sigma_threshold) return;
        uint8_t used = 0;
        for (uint8_t k = 0; k < n_faces(c); k++) {
            const uint32_t f = faces_of_cell(offsets_faces_of_cell(c) + k);
            const uint8_t side = (cells_of_face(f, 0) == static_cast<int32_t>(c)) ? 0 : 1;
            const uint8_t mask = mask_of(c, f, side);
            if (mask != TENO::SELECT_LARGE) used |= mask;
        }
        for (uint8_t s = 0; s < n_faces(c); s++) {
            if ((used >> s) & 1u) sector_coefficients(c, s, j, aS[s]);
        }
    }

    /** @brief Scalar j of cell c at the points of all its faces with factor t, out[k][q] for local face k. */
    KOKKOS_INLINE_FUNCTION
    void scaled_cell_values(const uint32_t c, const uint32_t j, const rtype t, rtype out[][MAX_Q]) const {
        rtype aK[NK];
        rtype aS[teno::MAX_FACES][teno::NK_SMALL];
        coefficients(c, j, aK, aS);
        for (uint8_t k = 0; k < n_faces(c); k++) evaluate(c, j, k, aK, aS, t, out[k]);
    }

    /**
     * @brief Troubled cell c with most abundant species m: what the other mass fractions give up at each face
     *        point, sum_k b_k (Y_k - Y_k,c) with their values without any factor.
     */
    KOKKOS_INLINE_FUNCTION
    void given_up(const uint32_t c, const uint32_t m, rtype out[][MAX_Q]) const {
        for (uint8_t k = 0; k < n_faces(c); k++) {
            for (uint8_t q = 0; q < n_quad(); q++) out[k][q] = 0.0_r;
        }
        for (uint32_t j = 0; j < n_species; j++) {
            if (j == m) continue;
            rtype S[teno::MAX_FACES][MAX_Q];
            scaled_cell_values(c, j, 1.0_r, S);
            const rtype b = own_factor(c, j, S);
            const rtype S_c = scalars(c, j);
            for (uint8_t k = 0; k < n_faces(c); k++) {
                for (uint8_t q = 0; q < n_quad(); q++) out[k][q] += b * (S[k][q] - S_c);
            }
        }
    }

    /** @brief Scalar j of cell c at the points of all its faces, out[k][q] for local face k. */
    KOKKOS_INLINE_FUNCTION
    void cell_values(const uint32_t c, const uint32_t j, rtype out[][MAX_Q]) const {
        if (j >= n_species || !own_bounds(c)) {
            scaled_cell_values(c, j, theta.extent(0) ? theta(c) : 1.0_r, out);
            return;
        }
        const rtype t = theta(c);
        const uint32_t m = major(c);
        if (!independent && j == m) {
            given_up(c, m, out);
            const rtype S_m = scalars(c, m);
            for (uint8_t k = 0; k < n_faces(c); k++) {
                for (uint8_t q = 0; q < n_quad(); q++) out[k][q] = S_m - t * out[k][q];
            }
            return;
        }
        scaled_cell_values(c, j, 1.0_r, out);
        const rtype tb = t * own_factor(c, j, out);
        const rtype S_c = scalars(c, j);
        for (uint8_t k = 0; k < n_faces(c); k++) {
            for (uint8_t q = 0; q < n_quad(); q++) out[k][q] = S_c + tb * (out[k][q] - S_c);
        }
    }

    /** @brief Scalar j of cell c at the points of its local face k. */
    KOKKOS_INLINE_FUNCTION
    void face_values(const uint32_t c, const uint32_t j, const uint8_t k, rtype * out) const {
        if (j < n_species && own_bounds(c)) {
            rtype S[teno::MAX_FACES][MAX_Q];
            cell_values(c, j, S);
            for (uint8_t q = 0; q < n_quad(); q++) out[q] = S[k][q];
            return;
        }
        rtype aK[NK];
        rtype aS[teno::MAX_FACES][teno::NK_SMALL];
        coefficients(c, j, aK, aS);
        evaluate(c, j, k, aK, aS, theta.extent(0) ? theta(c) : 1.0_r, out);
    }
};

/** @brief TENOScalarValues of degree DEG over a TENO reconstruction's stencils. */
template <uint8_t DEG>
TENOScalarValues<DEG> make_teno_scalar_values(const TENO & teno, const Mesh & mesh, const BoundaryData & boundaries,
                                              Kokkos::View<rtype **, Kokkos::LayoutRight> scalars,
                                              Kokkos::View<rtype *> theta, uint32_t n_species,
                                              bool independent = false) {
    return TENOScalarValues<DEG>{mesh.offsets_faces_of_cell, mesh.faces_of_cell, mesh.cells_of_face,
                                 teno.face_nodes, teno.node_coords,
                                 mesh.cell_coords, mesh.face_coords, mesh.periodic_maps(), mesh.face_shift,
                                 teno.quadrature_face.points, teno.face_quad_points, teno.face_quad_weights, teno.face_rule,
                                 teno.scale, teno.cell_shape, teno.basis_mean, teno.stencil_large_size, teno.stencil_large,
                                 teno.stencil_small_size, teno.stencil_small, teno.troubled,
                                 teno.selection, teno.sigma_threshold, boundaries, scalars, theta, n_species,
                                 teno.boundary_faces, {}, independent};
}

#endif // TENO_SCALARS_H
