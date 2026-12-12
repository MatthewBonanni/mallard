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
#include "probe_geometry.h"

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

/** @brief Where a time falls in the record: planes and weights of the current pass and, while blending, the last. */
struct RecordTime {
    int64_t m0 = 0, m1 = 0;
    rtype a0 = 0.0_r, a1 = 0.0_r, w = 1.0_r, norm = 1.0_r;
    bool blending = false;
};

/** @brief The loop's k-th pass at s; passes after the first start with a blend from the record's end. */
KOKKOS_INLINE_FUNCTION RecordTime record_time(const rtype time, const double dt, const double B, const double period,
                                              const int64_t last) {
    RecordTime rt;
    const double r = Kokkos::fmax(static_cast<double>(time), 0.0);
    const double k = Kokkos::floor(r / period);
    const double s = r - k * period;
    rt.a0 = plane_before(s, dt, last, rt.m0);
    rt.blending = k > 0.0 && s < B;
    rt.a1 = rt.blending ? plane_before(s + period, dt, last, rt.m1) : 0.0_r;
    rt.w = rt.blending ? static_cast<rtype>(s / B) : 1.0_r;
    rt.norm = rt.blending ? 1.0_r / Kokkos::sqrt(rt.w * rt.w + (1.0_r - rt.w) * (1.0_r - rt.w)) : 1.0_r;
    return rt;
}

/** @brief The time mean of component j, bilinear in space at a face. */
template <typename Mean>
KOKKOS_INLINE_FUNCTION rtype mean_value(const Mean & M, const uint32_t j, const int32_t * corner,
                                        const rtype * fraction, const int32_t * n) {
    rtype mean_j = 0.0_r;
    for (uint32_t bits = 0; bits < (1u << (N_DIM - 1)); bits++) {
        int32_t p = 0;
        rtype wb = 1.0_r;
        for (uint32_t d = 0; d < N_DIM - 1; d++) {
            const uint32_t up = (bits >> d) & 1u;
            p = p * n[d] + corner[d] + static_cast<int32_t>(up);
            wb *= up ? fraction[d] : 1.0_r - fraction[d];
        }
        mean_j += wb * M(j, p);
    }
    return mean_j;
}

/** @brief The fluctuation of component j about mean_j at a face and record time, blended across the loop. */
template <typename Planes>
KOKKOS_INLINE_FUNCTION rtype fluctuation(const Planes & P, const RecordTime & rt, const uint32_t j, const rtype mean_j,
                                         const int32_t * corner, const rtype * fraction, const int32_t * n) {
    rtype v = plane_value(P, rt.m0, rt.a0, j, corner, fraction, n) - mean_j;
    if (rt.blending) {
        v = rt.norm * (rt.w * v + (1.0_r - rt.w) * (plane_value(P, rt.m1, rt.a1, j, corner, fraction, n) - mean_j));
    }
    return v;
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
    FOR_I_DIM s.rotation[i][i] = 1.0;
    if (contains_optional(table, "rotate")) {
        const std::array<probe::Vec3, 3> R = probe::read_rotation(table.at("rotate"), s.where + ".rotate");
        FOR_I_DIM {
            for (size_t j = 0; j < N_DIM; j++) s.rotation[i][j] = R[i][j];
        }
        s.rotated = true;
    }
    if (contains_optional(table, "pivot")) {
        if (!s.rotated) {
            throw InputError({.key = s.where + ".pivot", .line = line_of(table, "pivot"),
                              .message = "is the center of rotate, which is not given",
                              .fix = "Remove pivot, or give rotate", .docs = DOCS});
        }
        const std::vector<rtype> v = find_real_vector(table, "pivot", dim::length);
        if (v.size() != N_DIM) throw InputError(s.where + ".pivot must have " + std::to_string(N_DIM) + " components.");
        FOR_I_DIM s.pivot[i] = static_cast<double>(v[i]);
    }
    if (contains_optional(table, "fields")) {
        const std::vector<std::string> fields = find_value<std::vector<std::string>>(table, "fields");
        const std::vector<std::string> valid = {"U", "T", "RHO"};
        bool has_u = false;
        for (const std::string & f : fields) {
            if (std::find(valid.begin(), valid.end(), f) == valid.end()) {
                throw InputError({.key = s.where + ".fields", .line = line_of(table, "fields"),
                                  .message = "\"" + f + "\" is not a field the inlet takes from the planes",
                                  .valid = valid, .docs = DOCS});
            }
            has_u = has_u || f == "U";
            const Settings::Thermo t = f == "T" ? Settings::Thermo::T : f == "RHO" ? Settings::Thermo::RHO
                                                                                    : Settings::Thermo::NONE;
            if (t == Settings::Thermo::NONE) continue;
            if (s.thermo != Settings::Thermo::NONE && s.thermo != t) {
                throw InputError({.key = s.where + ".fields", .line = line_of(table, "fields"),
                                  .message = "gives both T and RHO, which the inlet's pressure ties to each other",
                                  .fix = "Keep one of T and RHO", .docs = DOCS});
            }
            s.thermo = t;
        }
        if (!has_u) {
            const std::string extra = s.thermo == Settings::Thermo::T     ? ", \"T\""
                                      : s.thermo == Settings::Thermo::RHO ? ", \"RHO\""
                                                                          : "";
            throw InputError({.key = s.where + ".fields", .line = line_of(table, "fields"),
                              .message = "has no \"U\"; the planes always give the inlet's velocity",
                              .fix = "Write fields = [\"U\"" + extra + "]", .docs = DOCS});
        }
    }
    return s;
}

PrecursorInflow::PrecursorInflow(const Settings & settings, const Mesh & mesh, const std::vector<uint32_t> & faces,
                                 const std::vector<FacePoint> & points, const std::vector<int32_t> & char_index)
    : n_faces(static_cast<uint32_t>(faces.size())),
      mean_scale(settings.mean_scale),
      fluctuation_scale(settings.fluctuation_scale),
      rotated(settings.rotated),
      thermo(settings.thermo != Settings::Thermo::NONE) {
    FOR_I_DIM {
        for (size_t j = 0; j < N_DIM; j++) rotation[i * N_DIM + j] = static_cast<rtype>(settings.rotation[i][j]);
    }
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
    const uint32_t n_components = N_DIM + (thermo ? 1u : 0u);
    std::array<size_t, N_DIM + 1> columns{};
    std::copy(column.begin(), column.end(), columns.begin());
    if (thermo) {
        const std::string name = settings.thermo == Settings::Thermo::T ? "T" : "RHO";
        const auto it = std::find(headers[0].fields.begin(), headers[0].fields.end(), name);
        if (it == headers[0].fields.end()) {
            throw InputError({.key = where + ".planes",
                              .message = "the planes hold no " + name + ", which fields asks for",
                              .fix = "Give the precursor's plane probe fields = [\"U\", \"" + name + "\"]",
                              .docs = DOCS});
        }
        columns[N_DIM] = static_cast<size_t>(it - headers[0].fields.begin());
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
        // The face's normal and center in the planes' frame: q = rotation^T (x - translate - pivot) + pivot
        double n_q = 0.0;
        for (uint32_t e = 0; e < N_DIM; e++) {
            n_q += settings.rotation[e][grid.normal] * double(mesh.h_face_normals(f, e));
        }
        if (!(std::abs(n_q) > (1.0 - 1e-6) * double(mesh.h_face_area(f)))) {
            error = where + ": the planes are normal to " + std::string(1, "xyz"[grid.normal]) +
                    (settings.rotated ? " and rotate turns that axis" : "") +
                    ", which the inlet's faces must be normal to; its face at " + point_string(x) +
                    " is not. Turn the planes onto the inlet with precursor.rotate.";
            break;
        }
        h_char(i) = char_index[i];
        for (uint32_t d = 0; d < N_T; d++) {
            const uint32_t a = grid.axes[d];
            const double h = (grid.hi[d] - grid.lo[d]) / double(grid.n[d] - 1);
            double q = 0.0;
            for (uint32_t e = 0; e < N_DIM; e++) {
                q += settings.rotation[e][a] * (x[e] - settings.translate[e] - settings.pivot[e]);
            }
            q += settings.pivot[a];
            const double s = (q - grid.lo[d]) / h;
            if (s < -0.5 || s > double(grid.n[d] - 1) + 0.5) {
                error = where + ": the inlet's face at " + point_string(x) + " lies outside the planes, which span " +
                        std::string(1, "xyz"[a]) + " = " + logging::real(grid.lo[d]) + " to " +
                        logging::real(grid.hi[d]) +
                        (settings.rotated                  ? " before rotate and translate"
                         : settings.translate[a] != 0.0 ? " before translate"
                                                        : "") +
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
        planes = Kokkos::View<rtype ***>("precursor_planes", n_planes_, n_components, n_points);
        mean = Kokkos::View<rtype **>("precursor_mean", n_components, n_points);
        auto h_planes = Kokkos::create_mirror_view(planes);
        auto h_mean = Kokkos::create_mirror_view(mean);
        std::vector<double> sum(size_t(n_components) * n_points, 0.0);
        const size_t n_fields = headers[0].fields.size();
        for (uint32_t k = 0; k < n_planes_ && error.empty(); k++) {
            try {
                const inflow_plane::Plane plane = inflow_plane::read(record_files[k]);
                if (plane.time != headers[k].time) throw std::runtime_error(record_files[k] + " changed while read");
                for (uint32_t j = 0; j < n_components; j++) {
                    for (uint32_t p = 0; p < n_points; p++) {
                        const double v = plane.values[size_t(p) * n_fields + columns[j]];
                        h_planes(k, j, p) = static_cast<rtype>(v);
                        sum[size_t(j) * n_points + p] += v;
                    }
                }
            } catch (const std::runtime_error & e) {
                error = where + ".planes: " + e.what();
            }
        }
        for (uint32_t j = 0; j < n_components; j++) {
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
    if (thermo) text << ", with " << (settings.thermo == Settings::Thermo::T ? "T" : "RHO");
    if (rotated) text << ", rotated";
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
    const bool turn = rotated;
    const Kokkos::Array<rtype, N_DIM * N_DIM> R = rotation;
    Kokkos::Array<int32_t, N_T> n;
    for (uint32_t d = 0; d < N_T; d++) n[d] = n_grid[d];
    gated::parallel_for("precursor_fill", n_faces, KOKKOS_LAMBDA(const uint32_t i) {
        const RecordTime rt = record_time(time(), dt, B, period, last);
        int32_t c[N_T];
        rtype f[N_T];
        for (uint32_t d = 0; d < N_T; d++) {
            c[d] = corner(i, d);
            f[d] = fraction(i, d);
        }
        const int32_t k_char = chars(i);
        rtype u[N_DIM];
        for (uint32_t j = 0; j < N_DIM; j++) {
            const rtype mean_j = mean_value(M, j, c, f, n.data());
            u[j] = ms * mean_j + fs * fluctuation(P, rt, j, mean_j, c, f, n.data());
        }
        for (uint32_t j = 0; j < N_DIM; j++) {
            rtype v = u[j];
            if (turn) {
                v = 0.0_r;
                for (uint32_t l = 0; l < N_DIM; l++) v += R[j * N_DIM + l] * u[l];
            }
            target(k_char, j) = v;
        }
    });
}

void PrecursorInflow::fill_thermo(const Kokkos::View<rtype> & time, const Kokkos::View<rtype *> & target) {
    if (n_faces == 0 || !thermo) return;
    const Kokkos::View<rtype ***> P = planes;
    const Kokkos::View<rtype **> M = mean;
    const Kokkos::View<int32_t *> chars = face_char;
    const Kokkos::View<int32_t *[N_T]> corner = face_corner;
    const Kokkos::View<rtype *[N_T]> fraction = face_fraction;
    const double dt = dt_plane, B = blend, period = period_;
    const int64_t last = static_cast<int64_t>(n_planes_) - 2;
    const rtype fs = static_cast<rtype>(fluctuation_scale);
    Kokkos::Array<int32_t, N_T> n;
    for (uint32_t d = 0; d < N_T; d++) n[d] = n_grid[d];
    gated::parallel_for("precursor_fill_thermo", n_faces, KOKKOS_LAMBDA(const uint32_t i) {
        const RecordTime rt = record_time(time(), dt, B, period, last);
        int32_t c[N_T];
        rtype f[N_T];
        for (uint32_t d = 0; d < N_T; d++) {
            c[d] = corner(i, d);
            f[d] = fraction(i, d);
        }
        const rtype mean_j = mean_value(M, N_DIM, c, f, n.data());
        target(chars(i)) = mean_j + fs * fluctuation(P, rt, N_DIM, mean_j, c, f, n.data());
    });
}
