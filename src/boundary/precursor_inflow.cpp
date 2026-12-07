/**
 * @file precursor_inflow.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Inflow from a precursor's planes.
 * @version 0.1
 * @date 2026-12-02
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include "precursor_inflow.h"
#include "gated.h"

#include <algorithm>
#include <cmath>
#include <sstream>

#include "comm.h"
#include "inflow_plane.h"
#include "log.h"
#include "mesh.h"

namespace {

const std::string DOCS = "docs/guide/boundary_conditions.md#precursor-inflow-precursor";

std::string point_string(const Point & x) {
    std::ostringstream s;
    s << "(";
    FOR_I_DIM s << (i ? ", " : "") << x[i];
    s << ")";
    return s.str();
}

/** @brief The plane m before record time r (at most last) and the fraction of the way to the next. */
KOKKOS_INLINE_FUNCTION rtype plane_before(const double r, const double dt, const int64_t last, int64_t & m) {
    const double x = r / dt;
    m = Kokkos::min(static_cast<int64_t>(Kokkos::floor(x)), last);
    return static_cast<rtype>(x - double(m));
}

/** @brief Plane m and m + 1 at fraction a in time, bilinear in space, of component j at a face. */
template <typename Planes>
KOKKOS_INLINE_FUNCTION rtype plane_value(const Planes & P, const int64_t m, const rtype a, const uint32_t j,
                                         const int32_t * corner, const rtype * fraction, const int32_t * n) {
    rtype sum = 0.0_r;
    for (uint32_t bits = 0; bits < (1u << (N_DIM - 1)); bits++) {
        int32_t p = 0;
        rtype w = 1.0_r;
        for (uint32_t d = 0; d < N_DIM - 1; d++) {
            const uint32_t up = (bits >> d) & 1u;
            p = p * n[d] + corner[d] + static_cast<int32_t>(up);
            w *= up ? fraction[d] : 1.0_r - fraction[d];
        }
        sum += w * ((1.0_r - a) * P(m, j, p) + a * P(m + 1, j, p));
    }
    return sum;
}

} // namespace

PrecursorInflow::Settings PrecursorInflow::read(const Input & boundary, const std::string & where) {
    Settings s;
    s.where = where + ".precursor";
    const Input & table = boundary.at("precursor");
    if (!table.is_table()) {
        throw InputError({.key = s.where, .line = line_of(boundary, "precursor"), .message = "must be a table",
                          .fix = "Write precursor = {planes = \"<directory of the plane files>\"}", .docs = DOCS});
    }
    if (boundary.contains("u")) {
        throw InputError({.key = where + ".u",
                          .line = line_of(boundary, "u"),
                          .message = "is given, but the precursor's planes give the velocity of this inlet",
                          .fix = "Remove u; scale the planes' mean with precursor.mean_scale",
                          .docs = DOCS});
    }
    if (boundary.contains("turbulence")) {
        throw InputError({.key = where + ".turbulence",
                          .line = line_of(boundary, "turbulence"),
                          .message = "is given together with precursor; the precursor's planes carry the turbulence",
                          .fix = "Remove one of turbulence and precursor",
                          .docs = DOCS});
    }
    s.planes = find_value<std::string>(table, "planes");
    if (contains_optional(table, "start_time")) s.start_time = find_double(table, "start_time", dim::time);
    if (contains_optional(table, "blend_time")) {
        s.blend_time = find_double(table, "blend_time", dim::time);
        if (!(*s.blend_time >= 0.0) || !std::isfinite(*s.blend_time)) {
            throw InputError(s.where + ".blend_time must be zero or positive.");
        }
    }
    s.mean_scale = find_double_or(table, "mean_scale", dim::none, 1.0);
    s.fluctuation_scale = find_double_or(table, "fluctuation_scale", dim::none, 1.0);
    if (!std::isfinite(s.mean_scale) || !(s.fluctuation_scale >= 0.0) || !std::isfinite(s.fluctuation_scale)) {
        throw InputError(s.where + ": mean_scale must be finite and fluctuation_scale zero or positive.");
    }
    if (contains_optional(table, "translate")) {
        const std::vector<rtype> v = find_real_vector(table, "translate", dim::length);
        if (v.size() != N_DIM) throw InputError(s.where + ".translate must have " + std::to_string(N_DIM) + " components.");
        FOR_I_DIM s.translate[i] = static_cast<double>(v[i]);
    }
    return s;
}

PrecursorInflow::PrecursorInflow(const Settings & settings, const Mesh & mesh, const std::vector<uint32_t> & faces,
                                 const std::vector<FacePoint> & points, const std::vector<int32_t> & char_index)
    : n_faces(static_cast<uint32_t>(faces.size())),
      mean_scale(settings.mean_scale),
      fluctuation_scale(settings.fluctuation_scale) {
    const std::string & where = settings.where;
    const bool distributed = mesh.n_global_cells > 0;
    auto agree = [&](std::string error) {
        if (distributed) error = comm::first_error(error);
        if (!error.empty()) throw InputError(error);
    };

    // The record: every rank reads every header, so that all agree on it
    const std::vector<std::string> files = inflow_plane::list(settings.planes);
    if (files.empty()) {
        throw InputError({.key = where + ".planes",
                          .message = "\"" + settings.planes + "\" holds no plane files (*" + inflow_plane::EXTENSION + ")",
                          .fix = "Run the precursor with a [[probes]] entry of type = \"plane\" and format = \"planes\", "
                                 "and give its directory (file, by default probe_<name>.planes)",
                          .docs = DOCS});
    }
    std::vector<inflow_plane::Plane> headers;
    std::vector<size_t> order(files.size());
    for (size_t k = 0; k < files.size(); k++) {
        order[k] = k;
        try {
            headers.push_back(inflow_plane::read(files[k], true));
        } catch (const std::runtime_error & e) {
            throw InputError(where + ".planes: " + e.what());
        }
    }
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return headers[a].time < headers[b].time; });
    // The record from start_time on: the planes before it (a precursor's spin-up) are not read
    std::vector<std::string> record_files;
    {
        const double first = headers[order.front()].time, last = headers[order.back()].time;
        const double tol = 1e-6 * (last - first) / double(std::max<size_t>(files.size() - 1, 1));
        std::vector<inflow_plane::Plane> sorted;
        for (const size_t k : order) {
            if (settings.start_time && headers[k].time < *settings.start_time - tol) continue;
            sorted.push_back(headers[k]);
            record_files.push_back(files[k]);
        }
        if (sorted.size() < 2) {
            throw InputError(where + ".start_time = " + logging::real(*settings.start_time) + " leaves " +
                             std::to_string(sorted.size()) + " of the planes, which span t = " + logging::real(first) +
                             " to " + logging::real(last) + "; a record needs two.");
        }
        headers = std::move(sorted);
    }
    const inflow_plane::Grid & grid = headers[0].grid;
    if (grid.dim != N_DIM) {
        throw InputError(where + ".planes: the planes are of a " + std::to_string(grid.dim) + "D run; this is " +
                         std::to_string(N_DIM) + "D.");
    }
    std::array<size_t, N_DIM> column{};
    const char * XYZ = "XYZ";
    FOR_I_DIM {
        const std::string name = std::string("U_") + XYZ[i];
        const auto it = std::find(headers[0].fields.begin(), headers[0].fields.end(), name);
        if (it == headers[0].fields.end()) {
            throw InputError({.key = where + ".planes",
                              .message = "the planes hold no " + name,
                              .fix = "Give the precursor's plane probe fields = [\"U\"] (or more)",
                              .docs = DOCS});
        }
        column[i] = static_cast<size_t>(it - headers[0].fields.begin());
    }
    for (size_t k = 1; k < headers.size(); k++) {
        if (!headers[k].grid.same(grid) || headers[k].fields != headers[0].fields) {
            throw InputError(where + ".planes: the planes at t = " + logging::real(headers[0].time) + " and " +
                             logging::real(headers[k].time) + " differ in their grid or fields; keep one probe's "
                             "planes in a directory.");
        }
    }
    n_planes_ = static_cast<uint32_t>(headers.size());
    if (n_planes_ < 2) throw InputError(where + ".planes: one plane is no record in time; write at least two.");
    const double t_first = headers.front().time, t_last = headers.back().time;
    dt_plane = (t_last - t_first) / double(n_planes_ - 1);
    for (uint32_t k = 0; k < n_planes_; k++) {
        const double expected = t_first + double(k) * dt_plane;
        if (!(std::abs(headers[k].time - expected) <= 1e-6 * dt_plane)) {
            throw InputError({.key = where + ".planes",
                              .message = "the planes are not evenly spaced in time: plane " + std::to_string(k) +
                                         " is at t = " + logging::real(headers[k].time) + ", not " +
                                         logging::real(expected) + " (a missing or extra file?)",
                              .fix = "Write the planes by time_interval, which lands every one on its time, and "
                                     "keep only one run's planes in the directory",
                              .docs = DOCS});
        }
    }
    const double record = t_last - t_first;
    blend = settings.blend_time.value_or(std::min(dt_plane, 0.5 * record));
    if (blend > 0.5 * record) {
        throw InputError(where + ".blend_time = " + logging::real(blend) + " is more than half the record (" +
                         logging::real(record) + "); shorten it or write more planes.");
    }
    period_ = record - blend;
    for (uint32_t d = 0; d < N_T; d++) n_grid[d] = static_cast<int32_t>(grid.n[d]);
    n_points = static_cast<uint32_t>(grid.points());

    // Faces: normal to the planes' axis, within their extent
    std::string error;
    face_char = Kokkos::View<int32_t *>("precursor_face_char", n_faces);
    face_corner = Kokkos::View<int32_t *[N_T]>("precursor_face_corner", n_faces);
    face_fraction = Kokkos::View<rtype *[N_T]>("precursor_face_fraction", n_faces);
    auto h_char = Kokkos::create_mirror_view(face_char);
    auto h_corner = Kokkos::create_mirror_view(face_corner);
    auto h_fraction = Kokkos::create_mirror_view(face_fraction);
    for (uint32_t i = 0; i < n_faces && error.empty(); i++) {
        const uint32_t f = faces[i];
        const Point x = points[i].point();
        if (!(std::abs(double(mesh.h_face_normals(f, grid.normal))) > (1.0 - 1e-6) * double(mesh.h_face_area(f)))) {
            error = where + ": the planes are normal to " + std::string(1, "xyz"[grid.normal]) +
                    ", and the inlet must be too; its face at " + point_string(x) + " is not.";
            break;
        }
        h_char(i) = char_index[i];
        for (uint32_t d = 0; d < N_T; d++) {
            const uint32_t a = grid.axes[d];
            const double h = (grid.hi[d] - grid.lo[d]) / double(grid.n[d] - 1);
            const double s = (x[a] - settings.translate[a] - grid.lo[d]) / h;
            if (s < -0.5 || s > double(grid.n[d] - 1) + 0.5) {
                error = where + ": the inlet's face at " + point_string(x) + " lies outside the planes, which span " +
                        std::string(1, "xyz"[a]) + " = " + logging::real(grid.lo[d]) + " to " +
                        logging::real(grid.hi[d]) + (settings.translate[a] != 0.0 ? " before translate" : "") +
                        "; extend the precursor's plane or move it with precursor.translate.";
                break;
            }
            const double c = std::clamp(s, 0.0, double(grid.n[d] - 1));
            const int32_t i0 = std::min(static_cast<int32_t>(std::floor(c)), n_grid[d] - 2);
            h_corner(i, d) = i0;
            h_fraction(i, d) = static_cast<rtype>(c - double(i0));
        }
    }
    agree(error);
    Kokkos::deep_copy(face_char, h_char);
    Kokkos::deep_copy(face_corner, h_corner);
    Kokkos::deep_copy(face_fraction, h_fraction);

    // The planes' velocities and their time mean, on ranks with faces of the inlet
    if (n_faces > 0) {
        planes = Kokkos::View<rtype ***>("precursor_planes", n_planes_, N_DIM, n_points);
        mean = Kokkos::View<rtype **>("precursor_mean", N_DIM, n_points);
        auto h_planes = Kokkos::create_mirror_view(planes);
        auto h_mean = Kokkos::create_mirror_view(mean);
        std::vector<double> sum(size_t(N_DIM) * n_points, 0.0);
        const size_t n_fields = headers[0].fields.size();
        for (uint32_t k = 0; k < n_planes_ && error.empty(); k++) {
            try {
                const inflow_plane::Plane plane = inflow_plane::read(record_files[k]);
                if (plane.time != headers[k].time) throw std::runtime_error(record_files[k] + " changed while read");
                for (uint32_t j = 0; j < N_DIM; j++) {
                    for (uint32_t p = 0; p < n_points; p++) {
                        const double v = plane.values[size_t(p) * n_fields + column[j]];
                        h_planes(k, j, p) = static_cast<rtype>(v);
                        sum[size_t(j) * n_points + p] += v;
                    }
                }
            } catch (const std::runtime_error & e) {
                error = where + ".planes: " + e.what();
            }
        }
        for (uint32_t j = 0; j < N_DIM; j++) {
            for (uint32_t p = 0; p < n_points; p++) {
                h_mean(j, p) = static_cast<rtype>(sum[size_t(j) * n_points + p] / double(n_planes_));
            }
        }
        Kokkos::deep_copy(planes, h_planes);
        Kokkos::deep_copy(mean, h_mean);
    }
    agree(error);

    std::ostringstream text;
    text << "precursor planes " << settings.planes << ": " << n_planes_ << " every " << logging::real(dt_plane)
         << " (t = " << logging::real(t_first) << " to " << logging::real(t_last) << "), grid ";
    for (uint32_t d = 0; d < N_T; d++) text << (d ? " x " : "") << grid.n[d];
    text << ", loop every " << logging::real(period_)
         << " with a blend of " << logging::real(blend);
    if (mean_scale != 1.0 || fluctuation_scale != 1.0) {
        text << ", mean x " << logging::real(mean_scale) << ", fluctuations x " << logging::real(fluctuation_scale);
    }
    summary_ = text.str();
}

void PrecursorInflow::fill(const double t, const Kokkos::View<rtype *[N_DIM]> & target) {
    if (n_faces == 0) return;
    if (!host_time.is_allocated()) host_time = Kokkos::View<rtype>("precursor_time");
    Kokkos::deep_copy(host_time, static_cast<rtype>(t));
    fill(host_time, target);
}

void PrecursorInflow::fill(const Kokkos::View<rtype> & time, const Kokkos::View<rtype *[N_DIM]> & target) {
    if (n_faces == 0) return;
    const Kokkos::View<rtype ***> P = planes;
    const Kokkos::View<rtype **> M = mean;
    const Kokkos::View<int32_t *> chars = face_char;
    const Kokkos::View<int32_t *[N_T]> corner = face_corner;
    const Kokkos::View<rtype *[N_T]> fraction = face_fraction;
    const double dt = dt_plane, B = blend, period = period_;
    const int64_t last = static_cast<int64_t>(n_planes_) - 2;
    const rtype ms = static_cast<rtype>(mean_scale), fs = static_cast<rtype>(fluctuation_scale);
    Kokkos::Array<int32_t, N_T> n;
    for (uint32_t d = 0; d < N_T; d++) n[d] = n_grid[d];
    gated::parallel_for("precursor_fill", n_faces, KOKKOS_LAMBDA(const uint32_t i) {
        // Record time: the loop's k-th pass at s; passes after the first start with a blend from the record's end
        const double r = Kokkos::fmax(static_cast<double>(time()), 0.0);
        const double k = Kokkos::floor(r / period);
        const double s = r - k * period;
        int64_t m0 = 0, m1 = 0;
        const rtype a0 = plane_before(s, dt, last, m0);
        const bool blending = k > 0.0 && s < B;
        const rtype a1 = blending ? plane_before(s + period, dt, last, m1) : 0.0_r;
        const rtype w = blending ? static_cast<rtype>(s / B) : 1.0_r;
        const rtype norm = blending ? 1.0_r / Kokkos::sqrt(w * w + (1.0_r - w) * (1.0_r - w)) : 1.0_r;
        int32_t c[N_T];
        rtype f[N_T];
        for (uint32_t d = 0; d < N_T; d++) {
            c[d] = corner(i, d);
            f[d] = fraction(i, d);
        }
        const int32_t k_char = chars(i);
        for (uint32_t j = 0; j < N_DIM; j++) {
            rtype mean_j = 0.0_r;
            for (uint32_t bits = 0; bits < (1u << N_T); bits++) {
                int32_t p = 0;
                rtype wb = 1.0_r;
                for (uint32_t d = 0; d < N_T; d++) {
                    const uint32_t up = (bits >> d) & 1u;
                    p = p * n[d] + c[d] + static_cast<int32_t>(up);
                    wb *= up ? f[d] : 1.0_r - f[d];
                }
                mean_j += wb * M(j, p);
            }
            rtype v = plane_value(P, m0, a0, j, c, f, n.data()) - mean_j;
            if (blending) v = norm * (w * v + (1.0_r - w) * (plane_value(P, m1, a1, j, c, f, n.data()) - mean_j));
            target(k_char, j) = ms * mean_j + fs * v;
        }
    });
}
