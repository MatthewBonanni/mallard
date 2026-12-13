/**
 * @file recycling_inflow.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Recycling inflow, plain or rescaled (Lund, Wu & Squires 1998).
 * @version 0.1
 * @date 2026-12-13
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include "recycling_inflow.h"
#include "gated.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <span>
#include <sstream>

#include "comm.h"
#include "log.h"
#include "mesh.h"

namespace {

const std::string DOCS = "docs/guide/boundary_conditions.md#recycling-inflow-recycling";

// Lund's weight between the inner and outer rescaled profiles
constexpr double ALPHA = 4.0, B = 0.2;

} // namespace

RecyclingInflow::Settings RecyclingInflow::read(const Input & boundary, const std::string & where) {
    Settings s;
    s.where = where + ".recycling";
    const Input & table = boundary.at("recycling");
    if (!table.is_table()) {
        throw InputError({.key = s.where, .line = line_of(boundary, "recycling"), .message = "must be a table",
                          .fix = "Write recycling = { distance = ... }", .docs = DOCS});
    }
    for (const char * key : {"u", "turbulence", "precursor"}) {
        if (!boundary.contains(key)) continue;
        throw InputError({.key = where + "." + key,
                          .line = line_of(boundary, key),
                          .message = std::string("is given together with recycling, whose plane gives the velocity"),
                          .fix = std::string("Remove ") + key,
                          .docs = DOCS});
    }
    s.distance = find_double(table, "distance", dim::length);
    if (!(s.distance > 0.0) || !std::isfinite(s.distance)) {
        throw InputError({.key = s.where + ".distance", .line = line_of(table, "distance"),
                          .message = "must be positive: the recycling plane lies this far into the domain",
                          .fix = "Give the distance from the inlet to the plane, e.g. 8 to 10 boundary-layer "
                                 "thicknesses",
                          .docs = DOCS});
    }
    if (contains_optional(table, "thickness")) {
        s.thickness = find_double(table, "thickness", dim::length);
        if (!(*s.thickness > 0.0) || !std::isfinite(*s.thickness)) {
            throw InputError({.key = s.where + ".thickness", .line = line_of(table, "thickness"),
                              .message = "must be positive: the boundary layer's thickness (99%) at the inlet",
                              .docs = DOCS});
        }
    }
    return s;
}

RecyclingInflow::RecyclingInflow(const Settings & settings, const Mesh & mesh, const std::vector<uint32_t> & faces,
                                 const std::vector<FacePoint> & points, const std::vector<int32_t> & char_index,
                                 const Locate & locate, const bool distributed_)
    : distributed(distributed_), rescale(settings.thickness.has_value()), delta_in(settings.thickness.value_or(0.0)) {
    const std::string & tw = settings.where;
    // The inlet's faces of owned cells on all ranks, ordered by their global keys
    auto key_of = [&](const uint32_t f) {
        const uint32_t c = static_cast<uint32_t>(mesh.h_cells_of_face(f, 0));
        uint32_t slot = 0;
        while (mesh.h_face_of_cell(c, slot) != f) slot++;
        return mesh.h_global_cell(c) * 8 + slot;  // No cell has 8 faces
    };
    constexpr size_t W = N_DIM + 2;  // center, wall distance, axis of the normal (signed, 1-based)
    std::vector<uint64_t> keys;
    std::vector<double> geometry;
    std::string error;
    for (size_t k = 0; k < faces.size(); k++) {
        const uint32_t f = faces[k];
        if (static_cast<uint32_t>(mesh.h_cells_of_face(f, 0)) >= mesh.n_owned()) continue;
        keys.push_back(key_of(f));
        for (size_t d = 0; d < N_DIM; d++) geometry.push_back(points[k][d]);
        geometry.push_back(rescale ? points[k][boundary_variable::N_M] : 0.0);
        const double area = double(mesh.h_face_area(f));
        double a = 0.0;
        for (size_t d = 0; d < N_DIM; d++) {
            const double n_in = -double(mesh.h_face_normals(f, d)) / area;
            if (std::abs(n_in) > 1.0 - 1e-6) a = (n_in > 0.0 ? 1.0 : -1.0) * double(d + 1);
        }
        geometry.push_back(a);
    }
    if (distributed) {
        keys = comm::allgatherv(keys);
        geometry = comm::allgatherv(geometry);
    }
    std::vector<size_t> order(keys.size());
    std::iota(order.begin(), order.end(), size_t(0));
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return keys[a] < keys[b]; });
    const size_t n_points = keys.size();
    std::vector<std::array<double, N_DIM>> x(n_points);
    std::vector<double> y(n_points);
    double signed_axis = 0.0;
    for (size_t i = 0; i < n_points; i++) {
        const double * g = geometry.data() + order[i] * W;
        for (size_t d = 0; d < N_DIM; d++) x[i][d] = g[d];
        y[i] = g[N_DIM];
        if (i == 0) signed_axis = g[N_DIM + 1];
        if (g[N_DIM + 1] == 0.0 || g[N_DIM + 1] != signed_axis) {
            throw InputError({.key = tw, .message = "needs a planar inlet normal to a coordinate axis",
                              .fix = "Recycle on an inlet that is a plane x, y or z = constant", .docs = DOCS});
        }
    }
    axis = static_cast<uint32_t>(std::abs(signed_axis)) - 1;
    inward = signed_axis > 0.0 ? 1.0 : -1.0;

    // The plane, and its points' cells
    std::vector<std::array<double, N_DIM>> moved = x;
    for (auto & p : moved) p[axis] += inward * settings.distance;
    std::vector<uint8_t> contained;
    const std::vector<int32_t> cells = locate(moved, contained);
    uint8_t outside = 0;
    for (size_t i = 0; i < n_points; i++) outside = outside || (cells[i] >= 0 && !contained[i]);
    if (comm::allreduce(static_cast<int>(outside), comm::Op::MAX) > 0) {
        throw InputError({.key = tw + ".distance", .message = "puts the recycling plane outside the domain",
                          .fix = "Give a distance shorter than the domain's extent from the inlet", .docs = DOCS});
    }

    // Rows of equal wall distance, columns across them, the same in every row
    std::vector<size_t> point_of(n_points);  // plane slot (row-major) of each point
    std::vector<double> h_row_y;
    if (rescale) {
        double y_max = 0.0;
        for (const double v : y) y_max = std::max(y_max, v);
        const double tol = 1e-6 * y_max;
        std::vector<size_t> by_y(n_points);
        std::iota(by_y.begin(), by_y.end(), size_t(0));
        std::stable_sort(by_y.begin(), by_y.end(), [&](size_t a, size_t b) { return y[a] < y[b]; });
        std::vector<std::vector<size_t>> rows;
        for (const size_t i : by_y) {
            if (rows.empty() || y[i] - y[rows.back().front()] > tol) {
                rows.emplace_back();
                h_row_y.push_back(y[i]);
            }
            rows.back().push_back(i);
        }
        // Across: the transverse axis that varies most along the first row
        uint32_t across = axis;
        double range = -1.0;
        for (uint32_t d = 0; d < N_DIM; d++) {
            if (d == axis) continue;
            double lo = 1e300, hi = -1e300;
            for (const size_t i : rows.front()) {
                lo = std::min(lo, x[i][d]);
                hi = std::max(hi, x[i][d]);
            }
            if (hi - lo > range) {
                range = hi - lo;
                across = d;
            }
        }
        n_rows = static_cast<uint32_t>(rows.size());
        n_columns = static_cast<uint32_t>(rows.front().size());
        std::vector<double> columns;
        for (const size_t i : rows.front()) columns.push_back(x[i][across]);
        std::sort(columns.begin(), columns.end());
        const double x_tol = 1e-6 * std::max(range, 1e-300) + 1e-12;
        for (size_t j = 0; j < rows.size(); j++) {
            std::vector<size_t> & row = rows[j];
            std::sort(row.begin(), row.end(), [&](size_t a, size_t b) { return x[a][across] < x[b][across]; });
            bool grid = row.size() == columns.size();
            for (size_t k = 0; grid && columns.size() > 1 && k < row.size(); k++) {
                grid = std::abs(x[row[k]][across] - columns[k]) <= x_tol;
            }
            if (!grid) {
                throw InputError({.key = tw + ".thickness",
                                  .message = "rescales a boundary layer on one wall, whose inlet faces lie in rows "
                                             "of equal wall distance, each with the same faces across; this inlet's "
                                             "do not (two walls, or an unstructured inlet)",
                                  .fix = "Mesh the inlet as a grid of rows along one wall (walls = [...] names "
                                         "it), or remove thickness to recycle without rescaling",
                                  .docs = DOCS});
            }
            for (size_t k = 0; k < row.size(); k++) point_of[row[k]] = j * n_columns + k;
        }
    } else {
        n_rows = static_cast<uint32_t>(n_points);
        for (size_t i = 0; i < n_points; i++) point_of[i] = i;
    }

    plane_cell = Kokkos::View<int32_t *>("recycling_plane_cell", n_points);
    plane_u = Kokkos::View<rtype *[N_DIM]>("recycling_plane_u", n_points);
    row_y = Kokkos::View<rtype *>("recycling_row_y", h_row_y.size());
    row_mean = Kokkos::View<rtype *[N_DIM]>("recycling_row_mean", h_row_y.size());
    scales = Kokkos::View<rtype[2]>("recycling_scales");
    auto h_cell = Kokkos::create_mirror_view(plane_cell);
    auto h_y = Kokkos::create_mirror_view(row_y);
    for (size_t i = 0; i < n_points; i++) h_cell(point_of[i]) = cells[i];
    for (size_t j = 0; j < h_row_y.size(); j++) h_y(j) = static_cast<rtype>(h_row_y[j]);
    Kokkos::deep_copy(plane_cell, h_cell);
    Kokkos::deep_copy(row_y, h_y);

    // This rank's faces (halo cells' too): the plane point at their center
    const uint32_t t0 = axis == 0 ? 1u : 0u;
    std::vector<size_t> by_t0(n_points);
    std::iota(by_t0.begin(), by_t0.end(), size_t(0));
    std::sort(by_t0.begin(), by_t0.end(), [&](size_t a, size_t b) { return x[a][t0] < x[b][t0]; });
    face_char = Kokkos::View<int32_t *>("recycling_face_char", faces.size());
    face_point = Kokkos::View<uint32_t *>("recycling_face_point", faces.size());
    auto h_char = Kokkos::create_mirror_view(face_char);
    auto h_point = Kokkos::create_mirror_view(face_point);
    for (size_t k = 0; k < faces.size(); k++) {
        const double tol = 1e-6 * std::sqrt(double(mesh.h_face_area(faces[k])));
        const double c0 = double(mesh.h_face_coords(faces[k], t0));
        auto it = std::lower_bound(by_t0.begin(), by_t0.end(), c0 - tol,
                                   [&](size_t i, double v) { return x[i][t0] < v; });
        size_t best = n_points;
        double best_d = tol * tol;
        for (; it != by_t0.end() && x[*it][t0] <= c0 + tol; ++it) {
            double d2 = 0.0;
            for (size_t d = 0; d < N_DIM; d++) {
                const double e = x[*it][d] - double(mesh.h_face_coords(faces[k], d));
                d2 += e * e;
            }
            if (d2 <= best_d) {
                best_d = d2;
                best = *it;
            }
        }
        if (best == n_points) throw std::logic_error("RecyclingInflow: a face of the inlet is not in its plane");
        h_char(k) = char_index[k];
        h_point(k) = static_cast<uint32_t>(point_of[best]);
    }
    Kokkos::deep_copy(face_char, h_char);
    Kokkos::deep_copy(face_point, h_point);

    std::ostringstream s;
    s << "recycling plane at " << logging::real(settings.distance) << " (" << n_points << " points)";
    if (rescale) {
        s << ", rescaled to thickness " << logging::real(delta_in) << " (" << n_rows << " rows of " << n_columns
          << ")";
    }
    summary_ = s.str();
}

void RecyclingInflow::fill(const StateView & solution, const Kokkos::View<rtype *[N_DIM]> & target,
                           const Kokkos::View<rtype *[N_DIM]> & target_next) const {
    const Kokkos::View<int32_t *> cell = plane_cell;
    const Kokkos::View<rtype *[N_DIM]> u = plane_u;
    gated::parallel_for("recycling_sample", cell.extent(0), KOKKOS_LAMBDA(const uint32_t p) {
        const int32_t c = cell(p);
        FOR_I_DIM u(p, i) = c >= 0 ? solution(c, 1 + i) / solution(c, 0) : 0.0_r;
    });
    if (distributed) {
        // Each point has one owner: the sum is its value on every rank
        auto h_u = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), u);
        comm::allreduce(std::span<rtype>(h_u.data(), h_u.size()), comm::Op::SUM);
        Kokkos::deep_copy(u, h_u);
    }
    const Kokkos::View<int32_t *> chars = face_char;
    const Kokkos::View<uint32_t *> point = face_point;
    if (!rescale) {
        gated::parallel_for("recycling_target", chars.extent(0), KOKKOS_LAMBDA(const uint32_t k) {
            FOR_I_DIM {
                target(chars(k), i) = u(point(k), i);
                target_next(chars(k), i) = u(point(k), i);
            }
        });
        return;
    }
    const uint32_t nr = n_rows, nc = n_columns;
    const Kokkos::View<rtype *> y = row_y;
    const Kokkos::View<rtype *[N_DIM]> mean = row_mean;
    const Kokkos::View<rtype[2]> sc = scales;
    gated::parallel_for("recycling_row_mean", nr, KOKKOS_LAMBDA(const uint32_t j) {
        FOR_I_DIM {
            rtype sum = 0.0_r;
            for (uint32_t k = 0; k < nc; k++) sum += u(j * nc + k, i);
            mean(j, i) = sum / static_cast<rtype>(nc);
        }
    });
    const uint32_t s = axis;
    const rtype sign = static_cast<rtype>(inward), d_in = static_cast<rtype>(delta_in);
    gated::parallel_for("recycling_scales", 1, KOKKOS_LAMBDA(const int) {
        // delta_99 of the plane: where its mean streamwise speed first reaches 0.99 of the outermost row's
        const rtype edge = 0.99_r * sign * mean(nr - 1, s);
        rtype delta = y(nr - 1);
        for (uint32_t j = 0; j < nr; j++) {
            if (sign * mean(j, s) < edge) continue;
            if (j == 0) {
                delta = y(0);
            } else {
                const rtype a = sign * mean(j - 1, s), b = sign * mean(j, s);
                delta = y(j - 1) + (edge - a) / (b - a) * (y(j) - y(j - 1));
            }
            break;
        }
        sc(0) = delta;
        sc(1) = Kokkos::pow(delta / d_in, 0.125_r);
    });
    gated::parallel_for("recycling_target", chars.extent(0), KOKKOS_LAMBDA(const uint32_t k) {
        const uint32_t p = point(k);
        const uint32_t j = p / nc, col = p % nc;
        const rtype y_in = y(j), delta = sc(0), gamma = sc(1);
        // Velocity of column col and the rows' mean at wall distance y_r of the plane: linear between rows, to
        // zero at the wall below the first, the outermost row's beyond it
        auto at = [&](const rtype y_r, rtype * v, rtype * m) {
            if (y_r <= y(0)) {
                const rtype w = Kokkos::fmax(y_r, 0.0_r) / y(0);
                FOR_I_DIM {
                    v[i] = w * u(col, i);
                    m[i] = w * mean(0, i);
                }
                return;
            }
            if (y_r >= y(nr - 1)) {
                FOR_I_DIM {
                    v[i] = u((nr - 1) * nc + col, i);
                    m[i] = mean(nr - 1, i);
                }
                return;
            }
            uint32_t r = 0;
            while (y(r + 1) < y_r) r++;
            const rtype w = (y_r - y(r)) / (y(r + 1) - y(r));
            FOR_I_DIM {
                v[i] = (1.0_r - w) * u(r * nc + col, i) + w * u((r + 1) * nc + col, i);
                m[i] = (1.0_r - w) * mean(r, i) + w * mean(r + 1, i);
            }
        };
        rtype v_inner[N_DIM], m_inner[N_DIM], v_outer[N_DIM], m_outer[N_DIM];
        at(gamma * y_in, v_inner, m_inner);         // the same y+ (u_tau,in / u_tau,recycle = gamma)
        at(y_in * delta / d_in, v_outer, m_outer);  // the same y / delta
        const rtype eta = y_in / d_in;
        const rtype weight = eta >= 1.0_r ? 1.0_r
                                          : 0.5_r * (1.0_r + Kokkos::tanh(rtype(ALPHA) * (eta - rtype(B)) /
                                                                          ((1.0_r - 2.0_r * rtype(B)) * eta + rtype(B))) /
                                                                 Kokkos::tanh(rtype(ALPHA)));
        FOR_I_DIM {
            // Lund's rescaling: the streamwise mean by gamma (and the defect in the outer layer), the
            // fluctuations by gamma
            const rtype free = mean(nr - 1, i);
            const rtype inner = (i == s ? gamma * m_inner[i] : m_inner[i]) + gamma * (v_inner[i] - m_inner[i]);
            const rtype outer = (i == s ? gamma * m_outer[i] + (1.0_r - gamma) * free : m_outer[i]) +
                                gamma * (v_outer[i] - m_outer[i]);
            const rtype value = (1.0_r - weight) * inner + weight * outer;
            target(chars(k), i) = value;
            target_next(chars(k), i) = value;
        }
    });
}
