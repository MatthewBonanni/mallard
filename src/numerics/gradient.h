/**
 * @file gradient.h
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Cell gradient reconstruction.
 * @version 0.1
 * @date 2026-10-02
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#ifndef GRADIENT_H
#define GRADIENT_H

#include <algorithm>
#include <limits>

#include <Kokkos_Core.hpp>

#include "common.h"
#include "boundary.h"
#include "gated.h"
#include "mesh.h"

/**
 * @brief Inverse-distance-squared weighted least-squares normal equations
 *        M g = b, with M stored as its upper triangle (row-major).
 */
struct LSQSystem {
    rtype M[N_DIM * (N_DIM + 1) / 2] = {};
    rtype b[N_CONSERVATIVE][N_DIM] = {};

    KOKKOS_INLINE_FUNCTION
    void add(const rtype * dx, const rtype * W_i, const rtype * W_j) {
        const rtype w = 1.0_r / dot<N_DIM>(dx, dx);
        if constexpr (N_DIM == 2) {
            M[0] += w * dx[0] * dx[0];
            M[1] += w * dx[0] * dx[1];
            M[2] += w * dx[1] * dx[1];
            FOR_I_CONSERVATIVE {
                const rtype dW = W_j[i] - W_i[i];
                b[i][0] += w * dx[0] * dW;
                b[i][1] += w * dx[1] * dW;
            }
        } else {
            uint8_t k = 0;
            for (uint8_t r = 0; r < N_DIM; r++) {
                for (uint8_t c = r; c < N_DIM; c++) M[k++] += w * dx[r] * dx[c];
            }
            FOR_I_CONSERVATIVE {
                const rtype dW = W_j[i] - W_i[i];
                for (uint8_t d = 0; d < N_DIM; d++) b[i][d] += w * dx[d] * dW;
            }
        }
    }

    /**
     * @brief Solve for the gradient of every variable: g[i][d] = d W_i / d x_d.
     */
    KOKKOS_INLINE_FUNCTION
    void solve(rtype g[N_CONSERVATIVE][N_DIM]) const {
        if constexpr (N_DIM == 2) {
            const rtype inv_det = 1.0_r / (M[0] * M[2] - M[1] * M[1]);
            FOR_I_CONSERVATIVE {
                g[i][0] = inv_det * ( M[2] * b[i][0] - M[1] * b[i][1]);
                g[i][1] = inv_det * (-M[1] * b[i][0] + M[0] * b[i][1]);
            }
        } else {
            const rtype A[9] = {M[0], M[1], M[2],
                                M[1], M[3], M[4],
                                M[2], M[4], M[5]};
            rtype A_inv[9];
            invert_matrix<3>(A, A_inv);
            FOR_I_CONSERVATIVE {
                gemv<3>(A_inv, b[i], g[i]);
            }
        }
    }
};

/**
 * @brief Weighted least-squares gradient of W = [rho, u, p] over
 *        face neighbors, with boundary ghost states placed at the mirror image
 *        of the cell centroid across the boundary face; across extrapolation
 *        boundaries with image faces, the image cell moved to the exterior
 *        neighbor's place (see BoundaryData::image_stencil).
 *
 * Exact for linear fields on any mesh where the neighbor offsets span N_DIM
 * dimensions. Build it with make_gradient.
 */
struct LSQGradientFunctor {
    Kokkos::View<uint32_t *> offsets_faces_of_cell;
    Kokkos::View<uint32_t *> faces_of_cell;
    Kokkos::View<int32_t *[2]> cells_of_face;
    Kokkos::View<rtype *[N_DIM]> cell_coords;
    Kokkos::View<rtype *[N_DIM]> face_coords;
    Kokkos::View<rtype *[N_DIM]> face_normals;
    PeriodicMaps periodic;
    Kokkos::View<uint8_t *> face_shift;
    BoundaryData boundaries;
    Kokkos::View<rtype *[N_CONSERVATIVE]> W;
    Kokkos::View<rtype *[N_CONSERVATIVE][N_DIM]> gradients;

    /**
     * @brief Whether vertex-neighbor gradients leave out the ghost of face
     *        i_face: the zero-gradient ghost of a characteristic boundary would
     *        halve the normal derivative of waves leaving the domain, and the
     *        jump this leaves at the boundary cell's inner face reflects them
     *        through the low-Mach correction.
     */
    KOKKOS_INLINE_FUNCTION
    bool one_sided(const uint32_t i_face) const {
        return cells_of_face(i_face, 1) < 0 && boundaries.bcs(boundaries.face_bc(i_face)).is_characteristic();
    }

    /**
     * @brief Offset from cell i_cell to its neighbor across face i_face: the
     *        neighbor, its periodic image, the boundary's image cell or the ghost.
     */
    KOKKOS_INLINE_FUNCTION
    void offset(const uint32_t i_cell, const uint32_t i_face, rtype * dx) const {
        const int32_t c0 = cells_of_face(i_face, 0);
        const int32_t c1 = cells_of_face(i_face, 1);
        if (c1 >= 0) {
            // Across a periodic face, cell 1 seen from cell 0 is its periodic image
            const uint8_t s = face_shift(i_face);
            const bool from_0 = c0 == static_cast<int32_t>(i_cell);
            rtype x_j[N_DIM], y[N_DIM];
            FOR_I_DIM x_j[i] = cell_coords(from_0 ? c1 : c0, i);
            if (from_0) {
                periodic.forward(s, x_j, y);
            } else {
                periodic.backward(s, x_j, y);
            }
            FOR_I_DIM dx[i] = y[i] - cell_coords(i_cell, i);
        } else if (boundaries.image_stencil(i_face)) {
            const int32_t image = boundaries.face_image(i_face);
            FOR_I_DIM dx[i] = cell_coords(image, i) + boundaries.face_image_offset(i_face, i) - cell_coords(i_cell, i);
        } else if (boundaries.bcs(boundaries.face_bc(i_face)).ghost_at_face()) {
            FOR_I_DIM dx[i] = face_coords(i_face, i) - cell_coords(i_cell, i);
        } else {
            rtype n[N_DIM];
            const rtype d = wall_distance(i_cell, i_face, n);
            FOR_I_DIM dx[i] = 2.0_r * d * n[i];
        }
    }

    /**
     * @brief Offset to and state of the neighbor across face i_face.
     */
    KOKKOS_INLINE_FUNCTION
    void neighbor(const uint32_t i_cell, const uint32_t i_face,
                  const rtype * W_i, rtype * dx, rtype * W_j) const {
        offset(i_cell, i_face, dx);
        const int32_t c0 = cells_of_face(i_face, 0);
        const int32_t c1 = cells_of_face(i_face, 1);
        if (c1 >= 0) {
            const bool from_0 = c0 == static_cast<int32_t>(i_cell);
            const int32_t j = from_0 ? c1 : c0;
            FOR_I_CONSERVATIVE W_j[i] = W(j, i);
            if (periodic.rotated()) periodic.rotate_state(face_shift(i_face), W_j, !from_0);
        } else {
            rtype n[N_DIM];
            const rtype d = wall_distance(i_cell, i_face, n);
            const BoundaryCondition & bc = boundaries.bcs(boundaries.face_bc(i_face));
            if (boundaries.image_stencil(i_face)) {
                // The image cell, moved to where the exterior neighbor stands
                FOR_I_CONSERVATIVE W_j[i] = W(boundaries.face_image(i_face), i);
            } else if (bc.ghost_at_face()) {
                boundaries.ghost_W(i_face, W_i, n, W_j);
            } else {
                rtype x[N_DIM];
                FOR_I_DIM x[i] = cell_coords(i_cell, i);
                boundaries.ghost_W_at(i_face, x, W_i, n, 2.0_r * d, W_j);
            }
            if (boundaries.viscous && !boundaries.mixture && bc.type == BoundaryType::WALL_HEAT_FLUX && !bc.modeled) {
                // Ghost temperature consistent with the prescribed heat flux into the
                // fluid: q = kappa dT/dn with n pointing out of the domain
                const rtype R = boundaries.R;
                const rtype T_i = W_i[N_DIM + 1] / (W_i[0] * R);
                const rtype kappa = boundaries.gas.conductivity(boundaries.gas.viscosity(T_i));
                const rtype T_g = Kokkos::fmax(T_i + 2.0_r * d * bc.data[N_DIM + 1] / kappa, 0.1_r * T_i);
                W_j[0] = W_i[N_DIM + 1] / (R * T_g);
            }
        }
    }

    /** @brief Unit outward normal n of boundary face i_face and the distance from cell i_cell's centroid to it. */
    KOKKOS_INLINE_FUNCTION
    rtype wall_distance(const uint32_t i_cell, const uint32_t i_face, rtype * n) const {
        rtype n_vec[N_DIM];
        FOR_I_DIM n_vec[i] = face_normals(i_face, i);
        unit<N_DIM>(n_vec, n);
        rtype d = 0.0;
        FOR_I_DIM d += (face_coords(i_face, i) - cell_coords(i_cell, i)) * n[i];
        return d;
    }

    KOKKOS_INLINE_FUNCTION
    void operator()(const uint32_t i_cell) const {
        rtype W_i[N_CONSERVATIVE];
        FOR_I_CONSERVATIVE W_i[i] = W(i_cell, i);
        LSQSystem lsq;
        for (uint32_t k = offsets_faces_of_cell(i_cell); k < offsets_faces_of_cell(i_cell + 1); k++) {
            rtype dx[N_DIM], W_j[N_CONSERVATIVE];
            neighbor(i_cell, faces_of_cell(k), W_i, dx, W_j);
            lsq.add(dx, W_i, W_j);
        }
        rtype g[N_CONSERVATIVE][N_DIM];
        lsq.solve(g);
        FOR_I_CONSERVATIVE for (uint8_t d = 0; d < N_DIM; d++) gradients(i_cell, i, d) = g[i][d];
    }

    /**
     * @brief The weights of operator()'s fit: its gradient is the sum over the
     *        cell's faces k of out(k) (W_k - W_i), W_k the state across face k
     *        (neighbor, image or ghost), aligned with faces_of_cell.
     */
    KOKKOS_INLINE_FUNCTION
    void weights(const uint32_t i_cell, const Kokkos::View<rtype *[N_DIM]> & out) const {
        rtype zero[N_CONSERVATIVE] = {}, unit[N_CONSERVATIVE] = {};
        unit[0] = 1.0_r;
        const uint32_t k0 = offsets_faces_of_cell(i_cell), k1 = offsets_faces_of_cell(i_cell + 1);
        for (uint32_t k = k0; k < k1; k++) {
            LSQSystem lsq;
            for (uint32_t j = k0; j < k1; j++) {
                rtype dx[N_DIM];
                offset(i_cell, faces_of_cell(j), dx);
                lsq.add(dx, zero, j == k ? unit : zero);
            }
            rtype g[N_CONSERVATIVE][N_DIM];
            lsq.solve(g);
            FOR_I_DIM out(k, i) = g[0][i];
        }
    }
};

/**
 * @brief Cholesky factorization A = L L^T of a symmetric positive definite
 *        matrix given by its upper triangle. Returns false if a pivot falls
 *        below 1e-10 of its diagonal entry, i.e. the matrix is (nearly) singular.
 */
template <uint8_t N, typename T>
KOKKOS_INLINE_FUNCTION
bool cholesky(const T A[N][N], T L[N][N]) {
    for (uint8_t p = 0; p < N; p++) {
        for (uint8_t q = 0; q <= p; q++) {
            T s = A[q][p];
            for (uint8_t k = 0; k < q; k++) s -= L[p][k] * L[q][k];
            if (q < p) {
                L[p][q] = s / L[q][q];
            } else if (s > T(1.0e-10) * A[p][p]) {
                L[p][p] = Kokkos::sqrt(s);
            } else {
                return false;
            }
        }
    }
    return true;
}

/**
 * @brief Solve L L^T x = b in place.
 */
template <uint8_t N, typename T>
KOKKOS_INLINE_FUNCTION
void cholesky_solve(const T L[N][N], T * x) {
    for (uint8_t p = 0; p < N; p++) {
        for (uint8_t k = 0; k < p; k++) x[p] -= L[p][k] * x[k];
        x[p] /= L[p][p];
    }
    for (int p = N - 1; p >= 0; p--) {
        for (int k = p + 1; k < N; k++) x[p] -= L[k][p] * x[k];
        x[p] /= L[p][p];
    }
}

/**
 * @brief Weights of LSQVertexGradientFunctor, aligned with cells_of_cell,
 *        ghost_faces and BoundaryData::image_neighbors.
 */
struct VertexGradientWeights {
    /** @brief Linear and quadratic monomials of the fit. */
    static constexpr uint8_t NB = N_DIM + N_DIM * (N_DIM + 1) / 2;
    /**
     * @brief Entries of a cell's fit: its scale (0 for the linear fit), then the first N_DIM rows of the inverse
     *        normal matrix of the quadratic fit, or the Cholesky factor (lower triangle) of the linear one.
     */
    static constexpr uint8_t N_FIT = 1 + N_DIM * NB;

    /** @brief The weights of the cells' vertex neighbors, or empty where fits holds the cells' fits instead. */
    Kokkos::View<rtype *[N_DIM]> cells;
    /** @brief Each cell's fit, from which cell_weight() recomputes the weights of its vertex neighbors. */
    Kokkos::View<double *[N_FIT]> fits;
    Kokkos::View<rtype *[N_DIM]> faces;
    Kokkos::View<rtype *[N_DIM]> images;
    /** @brief The boundary faces whose ghosts enter each cell's stencil, in faces_of_cell order (CSR). */
    Kokkos::View<uint32_t *> ghost_offsets;
    Kokkos::View<uint32_t *> ghost_faces;
};

/** @brief Kind of a point of a vertex-gradient stencil. */
enum class StencilPoint : uint8_t { CELL, FACE, IMAGE };

/**
 * @brief Gradient over all vertex neighbors plus the boundary ghost states of
 *        the cell's own boundary faces, as a fixed linear combination of the
 *        differences to the cell's state. Across extrapolation boundaries with
 *        image faces the vertex neighbors continue beyond the boundary
 *        (BoundaryData::image_neighbors) in place of the ghosts, so that the
 *        stencil is the one of an interior cell in a flow that does not vary
 *        normal to the boundary.
 *
 * The weights come from an inverse-distance-squared weighted least-squares fit
 * of a quadratic, so the gradient is second-order accurate on any stencil that
 * determines the fit: on triangles and on the one-sided stencils of boundary
 * cells, where a linear fit is only first-order accurate. Stencils with too few
 * or degenerate points, or quadratic = false, use the linear fit.
 */
struct LSQVertexGradientFunctor {
    LSQGradientFunctor faces;
    Kokkos::View<uint32_t *> offsets_cells_of_cell;
    Kokkos::View<uint32_t *> cells_of_cell;
    ShiftRows cells_of_cell_shift;
    VertexGradientWeights weights;
    bool quadratic = true;
    // Axisymmetric runs: r-weighted second moments of the cells (Mesh::cell_covariance),
    // so that the quadratic fits the cells' averages rather than point values
    Kokkos::View<rtype *[3]> covariance;

    static constexpr uint8_t NB = VertexGradientWeights::NB;
    static constexpr uint8_t N_FIT = VertexGradientWeights::N_FIT;

    /**
     * @brief Calls f(j, k) for every image neighbor j of cell i_cell, k
     *        indexing BoundaryData::image_neighbors and weights.images.
     */
    template <typename F>
    KOKKOS_INLINE_FUNCTION
    void for_each_image(const uint32_t i_cell, F && f) const {
        const BoundaryData & b = faces.boundaries;
        if (b.image_neighbor_offsets.extent(0) == 0) return;
        for (uint32_t k = b.image_neighbor_offsets(i_cell); k < b.image_neighbor_offsets(i_cell + 1); k++) {
            f(b.image_neighbors(k), k);
        }
    }

    /** @brief Whether boundary face i_face of the cell contributes a ghost state. */
    KOKKOS_INLINE_FUNCTION
    bool ghost_face(const uint32_t i_face) const {
        return faces.cells_of_face(i_face, 1) < 0 && !faces.one_sided(i_face) && !faces.boundaries.image_stencil(i_face);
    }

    /** @brief Calls f(i_face, k) for every ghost face of cell i_cell, k indexing weights.faces. */
    template <typename F>
    KOKKOS_INLINE_FUNCTION
    void for_each_ghost(const uint32_t i_cell, F && f) const {
        for (uint32_t k = weights.ghost_offsets(i_cell); k < weights.ghost_offsets(i_cell + 1); k++) {
            f(weights.ghost_faces(k), k);
        }
    }

    /** @brief Offset of vertex neighbor k (index into cells_of_cell) of cell i_cell from the cell. */
    KOKKOS_INLINE_FUNCTION
    void cell_offset(const uint32_t i_cell, const uint32_t k, rtype * dx) const {
        rtype x[N_DIM];
        FOR_I_DIM x[i] = faces.cell_coords(cells_of_cell(k), i);
        faces.periodic.forward(cells_of_cell_shift(k), x, dx);
        FOR_I_DIM dx[i] = dx[i] - faces.cell_coords(i_cell, i);
    }

    /**
     * @brief Offset of every stencil point of cell i_cell, passed to
     *        f(offset, kind, index into cells_of_cell, weights.ghost_faces or
     *        BoundaryData::image_neighbors).
     */
    template <typename F>
    KOKKOS_INLINE_FUNCTION
    void for_each_point(const uint32_t i_cell, F && f) const {
        for (uint32_t k = offsets_cells_of_cell(i_cell); k < offsets_cells_of_cell(i_cell + 1); k++) {
            rtype dx[N_DIM];
            cell_offset(i_cell, k, dx);
            f(dx, StencilPoint::CELL, k);
        }
        for_each_image(i_cell, [&](const uint32_t j, const uint32_t k) {
            rtype dx[N_DIM];
            FOR_I_DIM dx[i] = faces.cell_coords(j, i) + faces.boundaries.image_neighbor_shift(k, i) -
                              faces.cell_coords(i_cell, i);
            f(dx, StencilPoint::IMAGE, k);
        });
        // The ghost positions do not depend on the states
        rtype W_i[N_CONSERVATIVE], W_g[N_CONSERVATIVE];
        FOR_I_CONSERVATIVE W_i[i] = 1.0;
        for_each_ghost(i_cell, [&](const uint32_t i_face, const uint32_t k) {
            rtype dx[N_DIM];
            faces.neighbor(i_cell, i_face, W_i, dx, W_g);
            f(dx, StencilPoint::FACE, k);
        });
    }

    /** @brief The mean of (x - x_i)_a (x - x_i)_b over neighbor point k, minus that over cell i (2D). */
    KOKKOS_INLINE_FUNCTION
    double moment_offset(const uint32_t i_cell, const StencilPoint kind, const uint32_t k, const uint8_t m) const {
        if constexpr (N_DIM == 2) {
            if (covariance.extent(0) == 0) return 0.0;
            const double C_i = double(covariance(i_cell, m));
            if (kind == StencilPoint::CELL) return double(covariance(cells_of_cell(k), m)) - C_i;
            if (kind == StencilPoint::IMAGE) return double(covariance(faces.boundaries.image_neighbors(k), m)) - C_i;
            const uint32_t f = weights.ghost_faces(k);
            // A prescribed state is a point value at the face; other ghosts mirror cell i
            if (faces.boundaries.bcs(faces.boundaries.face_bc(f)).ghost_at_face()) {
                return -C_i;
            }
            double n[2] = {double(faces.face_normals(f, 0)), double(faces.face_normals(f, 1))};
            const double len = Kokkos::sqrt(n[0] * n[0] + n[1] * n[1]);
            n[0] /= len;
            n[1] /= len;
            const double R[2][2] = {{1.0 - 2.0 * n[0] * n[0], -2.0 * n[0] * n[1]},
                                    {-2.0 * n[0] * n[1], 1.0 - 2.0 * n[1] * n[1]}};
            const double C[2][2] = {{C_i, double(covariance(i_cell, 1))},
                                    {double(covariance(i_cell, 1)), double(covariance(i_cell, 2))}};
            const uint8_t a = (m == 2) ? 1 : 0, b = (m == 0) ? 0 : 1;
            double mirrored = 0.0;
            for (uint8_t p = 0; p < 2; p++) {
                for (uint8_t q = 0; q < 2; q++) mirrored += R[a][p] * C[p][q] * R[b][q];
            }
            return mirrored - double(covariance(i_cell, m));
        } else {
            (void)i_cell;
            (void)kind;
            (void)k;
            (void)m;
            return 0.0;
        }
    }

    /** @brief The fit's monomials of offset dx (in units of 1 / scale) of stencil point k of cell i_cell. */
    KOKKOS_INLINE_FUNCTION
    void monomials(const uint32_t i_cell, const double * dx, const double scale, double * phi, const StencilPoint kind,
                   const uint32_t k) const {
        FOR_I_DIM phi[i] = dx[i] * scale;
        uint8_t m = N_DIM;
        for (uint8_t r = 0; r < N_DIM; r++) {
            for (uint8_t c = r; c < N_DIM; c++) {
                phi[m] = phi[r] * phi[c];
                if (covariance.extent(0) > 0) phi[m] += moment_offset(i_cell, kind, k, m - N_DIM) * scale * scale;
                m++;
            }
        }
    }

    /** @brief dx_r in double, returning the inverse squared distance: the point's weight in the fit. */
    KOKKOS_INLINE_FUNCTION
    static double widen(const rtype * dx_r, double * dx) {
        FOR_I_DIM dx[i] = double(dx_r[i]);
        double d2 = 0.0;
        FOR_I_DIM d2 += dx[i] * dx[i];
        return 1.0 / d2;
    }

    /** @brief The weight of stencil point k of cell i_cell at offset dx_r, from the cell's fit (N_FIT entries). */
    KOKKOS_INLINE_FUNCTION
    void fit_weight(const uint32_t i_cell, const double * fit, const rtype * dx_r, const StencilPoint kind,
                    const uint32_t k, rtype * weight) const {
        double dx[N_DIM];
        const double w = widen(dx_r, dx);
        const double scale = fit[0];
        double c[N_DIM];
        if (scale > 0.0) {
            double phi[NB];
            monomials(i_cell, dx, scale, phi, kind, k);
            FOR_I_DIM {
                double g = 0.0;
                for (uint8_t p = 0; p < NB; p++) g += fit[1 + i * NB + p] * phi[p];
                c[i] = w * scale * g;
            }
        } else {
            double L[N_DIM][N_DIM];
            uint8_t e = 1;
            for (uint8_t p = 0; p < N_DIM; p++) {
                for (uint8_t q = 0; q <= p; q++) L[p][q] = fit[e++];
            }
            FOR_I_DIM c[i] = w * dx[i];
            cholesky_solve<N_DIM>(L, c);
        }
        FOR_I_DIM weight[i] = static_cast<rtype>(c[i]);
    }

    /** @brief A cell's row of weights.fits, loaded once for the cell_weight() of each of its neighbors. */
    struct Fit {
        double entries[N_FIT];
    };

    /** @brief Cell i_cell's fit; zeros, unread, where the weights are stored. */
    KOKKOS_INLINE_FUNCTION
    Fit cell_fit(const uint32_t i_cell) const {
        Fit fit{};
        if (weights.fits.extent(0) > 0) {
            for (uint8_t e = 0; e < N_FIT; e++) fit.entries[e] = weights.fits(i_cell, e);
        }
        return fit;
    }

    /** @brief The weight of vertex neighbor k (index into cells_of_cell) of cell i_cell, whose fit is fit. */
    KOKKOS_INLINE_FUNCTION
    void cell_weight(const uint32_t i_cell, const Fit & fit, const uint32_t k, rtype * weight) const {
        if (weights.fits.extent(0) == 0) {
            FOR_I_DIM weight[i] = weights.cells(k, i);
            return;
        }
        rtype dx[N_DIM];
        cell_offset(i_cell, k, dx);
        fit_weight(i_cell, fit.entries, dx, StencilPoint::CELL, k, weight);
    }

    /**
     * @brief Compute the fit of cell i_cell and the weights it stores, in double: the normal equations
     *        of the quadratic fit are too ill conditioned for single precision.
     */
    KOKKOS_INLINE_FUNCTION
    void compute_weights(const uint32_t i_cell) const {
        double A[NB][NB] = {}, M[N_DIM][N_DIM] = {};
        double scale = 0.0;  // Inverse length that keeps the monomials of order one
        uint16_t n_points = 0;
        for_each_point(i_cell, [&](const rtype * dx_r, StencilPoint kind, uint32_t k) {
            double dx[N_DIM];
            const double w = widen(dx_r, dx);
            if (n_points++ == 0) scale = Kokkos::sqrt(w);
            double phi[NB];
            monomials(i_cell, dx, scale, phi, kind, k);
            for (uint8_t p = 0; p < NB; p++) {
                for (uint8_t q = p; q < NB; q++) A[p][q] += w * phi[p] * phi[q];
            }
            for (uint8_t p = 0; p < N_DIM; p++) {
                for (uint8_t q = p; q < N_DIM; q++) M[p][q] += w * dx[p] * dx[q];
            }
        });
        double L[NB][NB], L_lin[N_DIM][N_DIM] = {};
        const bool fit_quadratic = quadratic && n_points >= NB && cholesky<NB>(A, L);
        if (!fit_quadratic) cholesky<N_DIM>(M, L_lin);
        double fit[N_FIT] = {};
        if (fit_quadratic) {
            // The gradient takes the first N_DIM rows of A^-1 alone: solved for once, not once per point
            fit[0] = scale;
            FOR_I_DIM {
                double * G = fit + 1 + i * NB;
                G[i] = 1.0;
                cholesky_solve<NB>(L, G);
            }
        } else {
            uint8_t e = 1;
            for (uint8_t p = 0; p < N_DIM; p++) {
                for (uint8_t q = 0; q <= p; q++) fit[e++] = L_lin[p][q];
            }
        }
        const bool fits = weights.fits.extent(0) > 0;
        if (fits) {
            for (uint8_t e = 0; e < N_FIT; e++) weights.fits(i_cell, e) = fit[e];
        }
        for_each_point(i_cell, [&](const rtype * dx_r, StencilPoint kind, uint32_t k) {
            if (fits && kind == StencilPoint::CELL) return;
            const auto & out = kind == StencilPoint::CELL ? weights.cells
                             : kind == StencilPoint::FACE ? weights.faces : weights.images;
            rtype weight[N_DIM];
            fit_weight(i_cell, fit, dx_r, kind, k, weight);
            FOR_I_DIM out(k, i) = weight[i];
        });
    }

    KOKKOS_INLINE_FUNCTION
    void operator()(const uint32_t i_cell) const {
        rtype W_i[N_CONSERVATIVE];
        FOR_I_CONSERVATIVE W_i[i] = faces.W(i_cell, i);
        rtype g[N_CONSERVATIVE][N_DIM] = {};
        const bool rotated = faces.periodic.rotated();
        const Fit fit = cell_fit(i_cell);
        for (uint32_t k = offsets_cells_of_cell(i_cell); k < offsets_cells_of_cell(i_cell + 1); k++) {
            const uint32_t j = cells_of_cell(k);
            rtype W_j[N_CONSERVATIVE], w[N_DIM];
            FOR_I_CONSERVATIVE W_j[i] = faces.W(j, i);
            if (rotated) faces.periodic.rotate_state(cells_of_cell_shift(k), W_j);
            cell_weight(i_cell, fit, k, w);
            FOR_I_CONSERVATIVE {
                const rtype dW = W_j[i] - W_i[i];
                for (uint8_t d = 0; d < N_DIM; d++) g[i][d] += w[d] * dW;
            }
        }
        for_each_image(i_cell, [&](const uint32_t j, const uint32_t k) {
            FOR_I_CONSERVATIVE {
                const rtype dW = faces.W(j, i) - W_i[i];
                for (uint8_t d = 0; d < N_DIM; d++) g[i][d] += weights.images(k, d) * dW;
            }
        });
        for_each_ghost(i_cell, [&](const uint32_t i_face, const uint32_t k) {
            rtype dx[N_DIM], W_j[N_CONSERVATIVE];
            faces.neighbor(i_cell, i_face, W_i, dx, W_j);
            FOR_I_CONSERVATIVE {
                const rtype dW = W_j[i] - W_i[i];
                for (uint8_t d = 0; d < N_DIM; d++) g[i][d] += weights.faces(k, d) * dW;
            }
        });
        FOR_I_CONSERVATIVE for (uint8_t d = 0; d < N_DIM; d++) faces.gradients(i_cell, i, d) = g[i][d];
    }
};

/**
 * @brief LSQGradientFunctor of the states W into gradients over a mesh.
 */
inline LSQGradientFunctor make_gradient(const Mesh & mesh, const BoundaryData & boundaries,
                                        Kokkos::View<rtype *[N_CONSERVATIVE]> W,
                                        Kokkos::View<rtype *[N_CONSERVATIVE][N_DIM]> gradients) {
    return LSQGradientFunctor{mesh.offsets_faces_of_cell, mesh.faces_of_cell, mesh.cells_of_face, mesh.cell_coords,
                              mesh.face_coords, mesh.face_normals, mesh.periodic_maps(), mesh.face_shift,
                              boundaries, W, gradients};
}

/** @brief How LSQVertexGradientFunctor keeps the weights of the cells' vertex neighbors. */
enum class VertexWeights : uint8_t {
    SMALLER,     ///< Whichever of the two takes less memory
    PER_POINT,   ///< The weights themselves
    PER_CELL,    ///< Each cell's fit, from which the kernels recompute them
};

/**
 * @brief LSQVertexGradientFunctor over the given gradient functor's mesh,
 *        boundaries, states and gradients, with its weights computed for a
 *        quadratic or a linear fit, for cells [0, n_cells) (all by default).
 */
inline LSQVertexGradientFunctor make_vertex_gradient(const LSQGradientFunctor & faces, const Mesh & mesh,
                                                     bool quadratic = true,
                                                     uint32_t n_cells = std::numeric_limits<uint32_t>::max(),
                                                     VertexWeights storage = VertexWeights::SMALLER) {
    n_cells = std::min(n_cells, mesh.n_cells);
    const VertexNeighbors & neighbors = mesh.vertex_neighbors();
    const size_t n_points = neighbors.h_offsets(n_cells);
    if (storage == VertexWeights::SMALLER) {
        const size_t per_point = n_points * N_DIM * sizeof(rtype);
        const size_t per_cell = size_t(n_cells) * VertexGradientWeights::N_FIT * sizeof(double);
        storage = per_cell < per_point ? VertexWeights::PER_CELL : VertexWeights::PER_POINT;
    }
    const bool per_cell = storage == VertexWeights::PER_CELL;
    LSQVertexGradientFunctor functor{faces, neighbors.offsets, neighbors.cells, neighbors.shift,
                                     {per_cell ? Kokkos::View<rtype *[N_DIM]>()
                                               : Kokkos::View<rtype *[N_DIM]>("vertex_gradient_weights_cells",
                                                                              n_points),
                                      per_cell ? Kokkos::View<double *[VertexGradientWeights::N_FIT]>(
                                                     "vertex_gradient_weights_fits", n_cells)
                                               : Kokkos::View<double *[VertexGradientWeights::N_FIT]>(),
                                      {},
                                      Kokkos::View<rtype *[N_DIM]>("vertex_gradient_weights_images",
                                                                   faces.boundaries.image_neighbors.extent(0)),
                                      Kokkos::View<uint32_t *>("vertex_gradient_weights_ghost_offsets", n_cells + 1),
                                      {}},
                                     quadratic, quadratic ? mesh.cell_covariance : Kokkos::View<rtype *[3]>()};
    // Only boundary faces have ghosts: the weights of a cell's faces are stored for those alone
    const Kokkos::View<uint32_t *> ghost_offsets = functor.weights.ghost_offsets;
    uint32_t n_ghosts = 0;
    gated::parallel_scan("vertex_gradient_ghost_offsets", n_cells + 1,
                          KOKKOS_LAMBDA(const uint32_t c, uint32_t & sum, const bool final) {
        if (final) ghost_offsets(c) = sum;
        if (c == n_cells) return;
        for (uint32_t k = faces.offsets_faces_of_cell(c); k < faces.offsets_faces_of_cell(c + 1); k++) {
            if (functor.ghost_face(faces.faces_of_cell(k))) sum++;
        }
    }, n_ghosts);
    functor.weights.ghost_faces = Kokkos::View<uint32_t *>("vertex_gradient_weights_ghost_faces", n_ghosts);
    functor.weights.faces = Kokkos::View<rtype *[N_DIM]>("vertex_gradient_weights_faces", n_ghosts);
    const Kokkos::View<uint32_t *> ghost_faces = functor.weights.ghost_faces;
    gated::parallel_for("vertex_gradient_ghost_faces", n_cells, KOKKOS_LAMBDA(const uint32_t c) {
        uint32_t g = ghost_offsets(c);
        for (uint32_t k = faces.offsets_faces_of_cell(c); k < faces.offsets_faces_of_cell(c + 1); k++) {
            const uint32_t i_face = faces.faces_of_cell(k);
            if (functor.ghost_face(i_face)) ghost_faces(g++) = i_face;
        }
    });
    gated::parallel_for("vertex_gradient_weights", n_cells,
                         KOKKOS_LAMBDA(const uint32_t i_cell) { functor.compute_weights(i_cell); });
    return functor;
}

/**
 * @brief The weights of the vertex neighbors of the gradient's cells, aligned with its cells_of_cell: the stored
 *        ones, or computed from the cells' fits into a new View.
 */
inline Kokkos::View<rtype *[N_DIM]> vertex_cell_weights(const LSQVertexGradientFunctor & gradient) {
    if (gradient.weights.fits.extent(0) == 0) return gradient.weights.cells;
    const LSQVertexGradientFunctor g = gradient;
    const uint32_t n_cells = static_cast<uint32_t>(g.weights.fits.extent(0));
    uint32_t n_points = 0;
    Kokkos::deep_copy(n_points, Kokkos::subview(g.offsets_cells_of_cell, n_cells));
    Kokkos::View<rtype *[N_DIM]> weights("vertex_gradient_weights_cells", n_points);
    gated::parallel_for("vertex_cell_weights", n_cells, KOKKOS_LAMBDA(const uint32_t c) {
        const LSQVertexGradientFunctor::Fit fit = g.cell_fit(c);
        for (uint32_t k = g.offsets_cells_of_cell(c); k < g.offsets_cells_of_cell(c + 1); k++) {
            rtype w[N_DIM];
            g.cell_weight(c, fit, k, w);
            FOR_I_DIM weights(k, i) = w[i];
        }
    });
    return weights;
}

#endif // GRADIENT_H
