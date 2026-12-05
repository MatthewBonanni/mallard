/**
 * @file teno_lebesgue.h
 * @brief Lebesgue constants of the central reconstructions that a TENO setup
 *        chose, recomputed from its stored tables (docs/design/lebesgue_stencils.md).
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 */

#ifndef TENO_LEBESGUE_H
#define TENO_LEBESGUE_H

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "face_reconstruction.h"
#include "mesh.h"
#include "teno.h"

/** @brief A cell's central reconstruction as weights of the cell averages at its face points. */
struct CentralWeights {
    uint32_t cell = 0;
    std::vector<int32_t> cells;           // the central stencil's entries (images: their cells)
    std::vector<bool> image;              // entry is a mirror image
    std::vector<std::vector<double>> c;   // (face point, entry): c_qs
    std::vector<std::array<uint32_t, 2>> points;  // (face, quadrature point) of each row of c
    double lebesgue = 0.0;                // max_q |1 - sum_s c_qs| + sum_s |c_qs|
};

/** @brief A face quadrature point of the reconstruction: its face, index and position. */
struct ReconstructionPoint {
    uint32_t face = 0, q = 0;
    std::array<double, 3> x{0.0, 0.0, 0.0};
};

/** @brief The face quadrature points of every face where the reconstruction evaluates (straight faces). */
inline std::vector<std::vector<ReconstructionPoint>> face_points(const TENO & teno, const Mesh & mesh) {
    std::vector<std::vector<ReconstructionPoint>> out(mesh.n_faces);
#if N_DIM == 2
    const auto t = teno.quadrature_face.h_points;
    for (uint32_t f = 0; f < mesh.n_faces; f++) {
        const uint32_t a = mesh.h_node_of_face(f, 0), b = mesh.h_node_of_face(f, 1);
        for (uint32_t q = 0; q < teno.n_face_quadrature_points(); q++) {
            ReconstructionPoint p{f, q, {0.0, 0.0, 0.0}};
            for (size_t d = 0; d < 2; d++) {
                p.x[d] = double(mesh.h_face_coords(f, d)) +
                         0.5 * double(t(q, 0)) * (double(mesh.h_node_coords(b, d)) - double(mesh.h_node_coords(a, d)));
            }
            out[f].push_back(p);
        }
    }
#else
    const auto points = teno.host_face_points();
    const auto weights = teno.face_quad_weights.host();
    for (uint32_t f = 0; f < mesh.n_faces; f++) {
        for (uint32_t q = 0; q < uint32_t(weights.extent(1)); q++) {
            if (double(weights(f, q)) == 0.0) continue;
            out[f].push_back({f, q, {double(points(f, q, 0)), double(points(f, q, 1)), double(points(f, q, 2))}});
        }
    }
#endif
    return out;
}

/**
 * @brief Calls visit(weights) for every cell of a TENO set up with
 *        share_tables = false on a mesh without periodic or curved faces:
 *        c_qs = sum_l psi_l(xi_q) P(s, l), with psi the zero-mean scaled
 *        monomials of the cell (basis_mean, scale) at its face quadrature points
 *        and P the stored pseudo-inverse, so that the face value is
 *        u_q = (1 - sum_s c_qs) u_i + sum_s c_qs u_s.
 */
template <typename F>
void for_each_central_weights(const TENO & teno, const Mesh & mesh, F && visit) {
    if (teno.share_tables) throw std::logic_error("for_each_central_weights needs share_tables = false");
    if (mesh.is_periodic()) throw std::logic_error("for_each_central_weights needs a mesh without periodic faces");
    const auto scale = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), teno.scale);
    const auto shape = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), teno.cell_shape);
    const auto mean = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), teno.basis_mean);
    const auto points = face_points(teno, mesh);
    const size_t nk = teno.n_dof_large;
    teno.for_each_stencil([&](const uint32_t c, const TENO::CellStencils & st) {
        const int64_t row = teno.row_of_cell(c);
        const double h = double(scale(row));
        CentralWeights w;
        w.cell = c;
        for (size_t s = 0; s < st.central; s++) {
            w.cells.push_back(st.cells[s]);
            w.image.push_back(st.faces[s] != -1);
        }
        for (uint32_t k = mesh.h_offsets_faces_of_cell(c); k < mesh.h_offsets_faces_of_cell(c + 1); k++) {
            for (const ReconstructionPoint & p : points[mesh.h_faces_of_cell(k)]) {
                double xi[3] = {0.0, 0.0, 0.0}, phi[teno::MAX_NK];
                for (size_t d = 0; d < N_DIM; d++) xi[d] = (p.x[d] - double(mesh.h_cell_coords(c, d))) / h;
                teno::monomials(teno.degree, xi, phi);
                std::vector<double> cq(st.central, 0.0);
                double sum = 0.0, abs_sum = 0.0;
                for (size_t s = 0; s < st.central; s++) {
                    for (size_t l = 0; l < nk; l++) cq[s] += (phi[l] - double(mean(shape(row), l))) * double(st.pinv[s * nk + l]);
                    sum += cq[s];
                    abs_sum += std::abs(cq[s]);
                }
                w.lebesgue = std::max(w.lebesgue, std::abs(1.0 - sum) + abs_sum);
                w.c.push_back(std::move(cq));
                w.points.push_back({p.face, p.q});
            }
        }
        visit(w);
    }, true);
}

#endif // TENO_LEBESGUE_H
