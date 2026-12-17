/**
 * @file synthetic_inflow.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Mean velocity of characteristic inlets, and synthetic turbulence.
 * @version 0.1
 * @date 2026-10-05
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include "synthetic_inflow.h"
#include "gated.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <numeric>
#include <sstream>

#include "boundary_fields.h"
#include "comm.h"
#include "common_math.h"
#include "input.h"
#include "log.h"
#include "mesh.h"

namespace {

constexpr double PI = 3.14159265358979323846;

/** @brief Row and column of each N_STRESS component: the diagonal, then (0, 1), (0, 2), (1, 2). */
void stress_entry(uint8_t k, uint8_t & r, uint8_t & c) {
    if (k < N_DIM) {
        r = c = k;
        return;
    }
    const uint8_t pairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
    r = pairs[k - N_DIM][0];
    c = pairs[k - N_DIM][1];
}

/** @brief Index of the lower-triangle entry (r, c), c <= r, row by row. */
KOKKOS_INLINE_FUNCTION
constexpr uint32_t lower(uint32_t r, uint32_t c) { return r * (r + 1) / 2 + c; }

std::string point_string(const Point & x) {
    std::ostringstream s;
    s << "(";
    FOR_I_DIM s << (i ? ", " : "") << x[i];
    s << ")";
    return s.str();
}

/**
 * @brief Lower Cholesky factor of a Reynolds stress, row by row (Lund, Wu &
 *        Squires 1998). Pivots that round-off makes slightly negative
 *        (statistics of a precursor run next to a wall) become zero; a clearly
 *        negative one is an error.
 */
std::array<double, N_STRESS> cholesky(const std::array<double, N_STRESS> & s, const Point & x,
                                      const std::string & where) {
    double R[N_DIM][N_DIM];
    for (uint8_t k = 0; k < N_STRESS; k++) {
        uint8_t r, c;
        stress_entry(k, r, c);
        R[r][c] = R[c][r] = s[k];
    }
    double trace = 0.0;
    FOR_I_DIM trace += R[i][i];
    std::array<double, N_STRESS> L{};
    for (uint8_t r = 0; r < N_DIM; r++) {
        for (uint8_t c = 0; c <= r; c++) {
            double sum = R[r][c];
            for (uint8_t k = 0; k < c; k++) sum -= L[lower(r, k)] * L[lower(c, k)];
            if (r == c) {
                if (sum < -1e-6 * std::abs(trace) || !std::isfinite(sum)) {
                    throw InputError(where + ": the Reynolds stress at " + point_string(x) +
                                     " is not positive semidefinite.");
                }
                L[lower(r, r)] = std::sqrt(std::max(sum, 0.0));
            } else {
                const double d = L[lower(c, c)];
                L[lower(r, c)] = (d > 0.0) ? sum / d : 0.0;
            }
        }
    }
    return L;
}

/**
 * @brief Gaussian filter kernel of Klein et al. (2003) for an integral length
 *        of n grid spacings: b_k ~ exp(-pi k^2 / (2 n^2)), |k| <= N, scaled to
 *        sum b_k^2 = 1, so that filtered unit-variance noise has unit variance
 *        and the correlation exp(-pi r^2 / (4 n^2)), whose integral is n.
 */
std::vector<double> gaussian_kernel(double n, int32_t N) {
    std::vector<double> b(static_cast<size_t>(2 * N + 1));
    double sum2 = 0.0;
    for (int32_t k = -N; k <= N; k++) {
        double & b_k = b[static_cast<size_t>(k + N)];
        b_k = std::exp(-PI * double(k) * double(k) / (2.0 * n * n));
        sum2 += b_k * b_k;
    }
    for (double & v : b) v /= std::sqrt(sum2);
    return b;
}

/** @brief Variance of (1 - f) a + f b for unit-variance a, b of correlation rho. */
KOKKOS_INLINE_FUNCTION
double interpolated_variance(double f, double rho) { return (1.0 - f) * (1.0 - f) + f * f + 2.0 * f * (1.0 - f) * rho; }

/**
 * @brief Uniform random number of zero mean and unit variance, a hash of its
 *        key (SplitMix64 finalizer rounds): the same on every device and rank.
 */
KOKKOS_INLINE_FUNCTION
rtype unit_random(uint64_t seed, uint64_t stream, uint64_t component, int64_t i0, int64_t i1, int64_t m) {
    uint64_t h = mix64(seed);
    h = mix64(h ^ stream);
    h = mix64(h ^ component);
    h = mix64(h ^ static_cast<uint64_t>(i0));
    h = mix64(h ^ static_cast<uint64_t>(i1));
    h = mix64(h ^ static_cast<uint64_t>(m));
    const double u = static_cast<double>(h >> 11) * 0x1.0p-53;
    return static_cast<rtype>(1.7320508075688772 * (2.0 * u - 1.0));
}

KOKKOS_INLINE_FUNCTION
int64_t positive_mod(int64_t a, int64_t n) { return ((a % n) + n) % n; }

/** @brief Uniform cubic B-spline weights of the points -1, 0, 1, 2 at a fraction a of the cell [0, 1], and their derivatives. */
KOKKOS_INLINE_FUNCTION
void cubic_bspline(double a, double w[4], double dw[4]) {
    const double b = 1.0 - a;
    w[0] = b * b * b / 6.0;
    w[1] = (3.0 * a * a * a - 6.0 * a * a + 4.0) / 6.0;
    w[2] = (-3.0 * a * a * a + 3.0 * a * a + 3.0 * a + 1.0) / 6.0;
    w[3] = a * a * a / 6.0;
    dw[0] = -0.5 * b * b;
    dw[1] = 0.5 * (3.0 * a * a - 4.0 * a);
    dw[2] = 0.5 * (-3.0 * a * a + 2.0 * a + 1.0);
    dw[3] = 0.5 * a * a;
}

/**
 * @brief Variance of the cubic B-spline interpolant of unit-variance noise filtered by b, and of its
 *        derivative (per grid spacing squared), averaged over the position in a cell.
 * @param period Grid points of a periodic direction (its filtered field wraps), or 0.
 */
void spline_variances(const std::vector<double> & b, int64_t period, double & value, double & slope) {
    const int64_t width = static_cast<int64_t>(b.size());
    auto direct = [&](int64_t k) {
        k = std::abs(k);
        double sum = 0.0;
        for (int64_t i = 0; i + k < width; i++) sum += b[static_cast<size_t>(i)] * b[static_cast<size_t>(i + k)];
        return sum;
    };
    auto rho = [&](int64_t m) {
        if (period == 0) return direct(m);
        double sum = 0.0;
        const int64_t images = width / period + 1;
        for (int64_t j = -images; j <= images; j++) {
            if (std::abs(m + j * period) < width) sum += direct(m + j * period);
        }
        return sum;
    };
    double R[4][4];
    for (int64_t p = 0; p < 4; p++) {
        for (int64_t q = 0; q < 4; q++) R[p][q] = rho(p - q);
    }
    // 4-point Gauss-Legendre on [0, 1]: exact, the variances are polynomials of degree 6 in the fraction
    const double xi[4] = {-0.8611363115940526, -0.3399810435848563, 0.3399810435848563, 0.8611363115940526};
    const double wt[4] = {0.3478548451374538, 0.6521451548625461, 0.6521451548625461, 0.3478548451374538};
    value = slope = 0.0;
    for (int g = 0; g < 4; g++) {
        double w[4], dw[4];
        cubic_bspline(0.5 * (1.0 + xi[g]), w, dw);
        for (int p = 0; p < 4; p++) {
            for (int q = 0; q < 4; q++) {
                value += 0.5 * wt[g] * w[p] * w[q] * R[p][q];
                slope += 0.5 * wt[g] * dw[p] * dw[q] * R[p][q];
            }
        }
    }
}

std::string stress_names() {
    const char * XYZ = "xyz";
    std::string names;
    for (uint8_t k = 0; k < N_STRESS; k++) {
        uint8_t r, c;
        stress_entry(k, r, c);
        names += std::string(k ? ", " : "") + "R_" + XYZ[r] + XYZ[c];
    }
    return names;
}

} // namespace

InletProfile::InletProfile(const Input & boundary, const std::string & where) {
    if (boundary.contains("precursor")) return;  // the precursor's planes give the velocity
    const Input * turbulence = turbulent(boundary) ? &boundary.at("turbulence") : nullptr;
    if (turbulence && !turbulence->is_table()) throw InputError(where + ".turbulence must be a table.");
    const std::vector<std::string> variables = BoundaryValue::variables(boundary);
    auto field = [&](const Input & v, const std::string & name, const Dimension & dimension, bool & varies) {
        varies = varies || BoundaryValue::is_expression(v);
        return BoundaryValue(v, name, dimension, variables);
    };
    if (turbulence && contains_optional(*turbulence, "profile")) {
        if (boundary.contains("u") && TimedInletTargets::depends_on_time(boundary, where)) {
            throw InputError(where + ".u depends on t, but " + where + ".turbulence.profile gives the mean velocity "
                             "too: remove the profile and give reynolds_stress, or remove u to take the profile's mean.");
        }
        read_profile(boundary, where, variables);
        return;
    }
    if (!boundary.contains("u")) throw InputError(where + ": missing u.");
    const VectorKey u_in(boundary, "u", where);
    speed = u_in.speed;
    directed = u_in.directed;
    direction = u_in.direction;
    bool varies = speed && (!directed || !direction.constant());
    for (size_t i = 0; i < u_in.items.size(); i++) {
        u.push_back(field(u_in.items[i], where + ".u" + (speed ? "" : "[" + std::to_string(i) + "]"), dim::velocity,
                          varies));
    }
    uniform_ = !varies;
    if (!turbulence) return;
    if (!turbulence->contains("reynolds_stress")) {
        throw InputError(where + ".turbulence: missing reynolds_stress (or profile).");
    }
    const Input & r_in = turbulence->at("reynolds_stress");
    if (!r_in.is_array() || r_in.as_array().size() != N_STRESS) {
        throw InputError(where + ".turbulence.reynolds_stress must be [" + stress_names() + "].");
    }
    for (uint8_t k = 0; k < N_STRESS; k++) {
        const std::string key = where + ".turbulence.reynolds_stress[" + std::to_string(k) + "]";
        stress.push_back(field(r_in.as_array()[k], key, dim::velocity_squared, varies));
        if (stress.back().depends_on_time()) {
            throw InputError(key + " depends on t, but the Reynolds stress is fixed at setup: write it in x, y, z "
                             "and the local coordinates only (the mean velocity u may depend on t).");
        }
    }
}

std::vector<std::string> InletProfile::profile_columns(const std::vector<std::string> & header) {
    if (header.empty()) return {};
    const auto has = [&](const std::string & c) { return std::find(header.begin(), header.end(), c) != header.end(); };
    const char * XYZ = "XYZ";
    std::vector<std::string> columns;
    FOR_I_DIM columns.push_back(std::string("MEAN_U_") + XYZ[i]);
    for (uint8_t k = 0; k < N_STRESS; k++) {
        uint8_t r, c;
        stress_entry(k, r, c);
        const std::string name = std::string("COV_U_") + XYZ[r] + "_U_" + XYZ[c];
        const std::string swapped = std::string("COV_U_") + XYZ[c] + "_U_" + XYZ[r];
        if (r == c || has(name)) {
            columns.push_back(name);
        } else if (has(swapped)) {
            columns.push_back(swapped);
        }
    }
    return columns;
}

void InletProfile::read_profile(const Input & boundary, const std::string & where,
                                const std::vector<std::string> & variables) {
    const Input & turbulence = boundary.at("turbulence");
    const std::string key = where + ".turbulence.profile";
    record_alternatives(where + ".turbulence", {{"reynolds_stress"}, {"profile"}}, false);
    if (turbulence.contains("reynolds_stress")) {
        throw InputError(where + ".turbulence: give reynolds_stress or profile, not both.");
    }
    uniform_ = false;
    const std::string given = find_value<std::string>(turbulence, "profile");
    const std::string name = BoundaryValue::profile_data(boundary);
    const auto has = [&](const std::string & c) {
        return std::find(variables.begin(), variables.end(), name + "_" + c) != variables.end();
    };
    const auto value = [&](const std::string & c, const Dimension & dimension) {
        return BoundaryValue(Input(name + "_" + c), key, dimension, variables);
    };
    const auto missing = [&](const std::string & c) {
        return InputError({.key = key,
                           .line = line_of(turbulence, "profile"),
                           .message = "the data of \"" + given + "\" have no column " + c,
                           .fix = "Give the precursor's mean velocity MEAN_U_* and Reynolds stresses COV_U_*_U_*, as "
                                  "mallard post average --statistics writes them",
                           .docs = "docs/guide/boundary_conditions.md#synthetic-turbulence-turbulence"});
    };
    const char * XYZ = "XYZ";
    FOR_I_DIM {
        const std::string c = std::string("MEAN_U_") + XYZ[i];
        if (!has(c)) throw missing(c);
        u.push_back(value(c, dim::velocity));
    }
    for (uint8_t k = 0; k < N_STRESS; k++) {
        uint8_t r, c;
        stress_entry(k, r, c);
        const std::string column = std::string("COV_U_") + XYZ[r] + "_U_" + XYZ[c];
        const std::string swapped = std::string("COV_U_") + XYZ[c] + "_U_" + XYZ[r];
        if (has(column)) {
            stress.push_back(value(column, dim::velocity_squared));
        } else if (has(swapped)) {
            stress.push_back(value(swapped, dim::velocity_squared));
        } else if (r == c) {
            throw missing(column);
        } else {
            stress.push_back(BoundaryValue(Input(std::string("0")), key, dim::velocity_squared, variables));
        }
    }
}

std::array<double, N_DIM> InletProfile::velocity(const FacePoint & x, const Point & n_in) const {
    std::array<double, N_DIM> v{};
    if (u.empty()) return v;
    if (speed) {
        const double s = u[0].at(x, 0.0);
        const Point d = directed ? direction.at(x, 0.0) : n_in;
        FOR_I_DIM v[i] = s * d[i];
        return v;
    }
    FOR_I_DIM v[i] = u[i].at(x, 0.0);
    return v;
}

std::array<double, N_STRESS> InletProfile::stress_at(const FacePoint & x) const {
    std::array<double, N_STRESS> s{};
    for (uint8_t k = 0; k < N_STRESS && !stress.empty(); k++) s[k] = stress[k].at(x, 0.0);
    return s;
}

SyntheticInflow::Settings SyntheticInflow::read(const Input & boundary, const std::string & where) {
    Settings s;
    const std::string tw = where + ".turbulence";
    s.where = tw;
    const Input & turbulence = boundary.at("turbulence");
    static const std::vector<std::string> KEYS = {"reynolds_stress",     "profile",       "length_scale",
                                                  "seed",                "zero_net_flux", "points_per_length",
                                                  "convection_velocity", "solenoidal"};
    for (const auto & entry : turbulence.as_table().entries()) {
        if (std::find(KEYS.begin(), KEYS.end(), entry.first) == KEYS.end()) {
            std::string list;
            for (const auto & k : KEYS) list += (list.empty() ? "" : ", ") + k;
            throw InputError(tw + ": unknown key " + entry.first + " (keys: " + list + ").");
        }
    }
    s.timed_mean = boundary.contains("u") && TimedInletTargets::depends_on_time(boundary, where);
    if (turbulence.contains("seed")) {
        const int64_t seed = find_value<int64_t>(turbulence, "seed");
        if (seed < 0) throw InputError(tw + ".seed must be non-negative.");
        s.seed = static_cast<uint64_t>(seed);
    }
    s.zero_net_flux = find_value_or<bool>(turbulence, "zero_net_flux", true);
    s.solenoidal = find_value_or<bool>(turbulence, "solenoidal", false);
    s.points_per_length = find_double_or(turbulence, "points_per_length", dim::none, 6.0);
    if (!(s.points_per_length >= 2.0)) throw InputError(tw + ".points_per_length must be at least 2.");

    if (!turbulence.contains("length_scale")) throw InputError(tw + ": missing length_scale.");
    auto & L = s.L;
    {
        const Input & v = turbulence.at("length_scale");
        const std::string key = tw + ".length_scale";
        const std::string shape = "a number, [L_x, L_y" + std::string(N_DIM == 3 ? ", L_z" : "") +
                                  "] or one such list per velocity component";
        if (!v.is_array()) {
            const double l = as_double(v, key, dim::length);
            for (auto & row : L) FOR_I_DIM row[i] = l;
        } else if (v.as_array().size() == N_DIM && !v.as_array()[0].is_array()) {
            FOR_I_DIM {
                const double l = as_double(v.as_array()[i], key, dim::length);
                for (auto & row : L) row[i] = l;
            }
        } else if (v.as_array().size() == N_DIM) {
            if (s.solenoidal) {
                throw InputError(key + ": with solenoidal = true the components share their scales (the field is the "
                                 "curl of one potential): give a number or [L_x, L_y" +
                                 std::string(N_DIM == 3 ? ", L_z" : "") + "].");
            }
            for (uint8_t j = 0; j < N_DIM; j++) {
                const Input & row = v.as_array()[j];
                if (!row.is_array() || row.as_array().size() != N_DIM) throw InputError(key + " must be " + shape + ".");
                FOR_I_DIM L[j][i] = as_double(row.as_array()[i], key, dim::length);
            }
        } else {
            throw InputError(key + " must be " + shape + ".");
        }
        for (auto & row : L) {
            FOR_I_DIM {
                if (!(row[i] > 0.0) || !std::isfinite(row[i])) throw InputError(key + " must be positive.");
            }
        }
    }
    if (turbulence.contains("convection_velocity")) {
        s.convection_velocity = find_double(turbulence, "convection_velocity", dim::velocity);
        if (!(s.convection_velocity > 0.0) || !std::isfinite(s.convection_velocity)) {
            throw InputError(tw + ".convection_velocity must be positive.");
        }
    }
    return s;
}

SyntheticInflow::SyntheticInflow(const Settings & settings, const InletProfile & profile, uint64_t stream_,
                                 const Mesh & mesh, const std::vector<uint32_t> & faces,
                                 const std::vector<FacePoint> & points, const std::vector<int32_t> & char_index)
    : seed(settings.seed), stream(stream_), zero_net_flux(settings.zero_net_flux), timed_mean(settings.timed_mean),
      solenoidal(settings.solenoidal) {
    const std::string & tw = settings.where;
    const double points_per_length = settings.points_per_length;
    const auto & L = settings.L;

    // Geometry: a plane normal to a coordinate axis
    n_faces = static_cast<uint32_t>(faces.size());
    int axis_local = N_DIM;
    std::string error;
    for (uint32_t f : faces) {
        const double area_f = double(mesh.h_face_area(f));
        int a = -1;
        FOR_I_DIM {
            if (std::abs(double(mesh.h_face_normals(f, i))) > (1.0 - 1e-6) * area_f) a = i;
        }
        if (a < 0 || (axis_local < N_DIM && a != axis_local)) {
            Point x;
            FOR_I_DIM x[i] = double(mesh.h_face_coords(f, i));
            error = tw + ": synthetic turbulence needs a planar inlet normal to a coordinate axis; the face at " +
                    point_string(x) + " is not.";
            break;
        }
        axis_local = a;
    }
    // A mesh that is not distributed is whole on every rank (also in a serial run under MPI)
    const bool distributed = mesh.n_global_cells > 0;
    if (distributed) error = comm::first_error(error);
    if (!error.empty()) throw InputError(error);
    int32_t axis_min = axis_local, axis_max = faces.empty() ? -1 : axis_local;
    if (distributed) {
        axis_min = comm::allreduce(axis_min, comm::Op::MIN);
        axis_max = comm::allreduce(axis_max, comm::Op::MAX);
    }
    if (axis_min != axis_max) {
        throw InputError(tw + ": synthetic turbulence needs a planar inlet normal to a coordinate axis.");
    }
    normal_axis = static_cast<uint32_t>(axis_min);
    for (uint32_t d = 0, a = 0; a < N_DIM; a++) {
        if (a != normal_axis) axes[d++] = a;
    }
    if (solenoidal) {
        // Taylor's hypothesis turns time into distance along the inward normal, whose sign the curl needs
        int32_t outward_up = 0, outward_down = 0;
        for (uint32_t f : faces) (mesh.h_face_normals(f, normal_axis) > 0 ? outward_up : outward_down) = 1;
        if (distributed) {
            outward_up = comm::allreduce(outward_up, comm::Op::MAX);
            outward_down = comm::allreduce(outward_down, comm::Op::MAX);
        }
        if (outward_up && outward_down) {
            throw InputError(tw + ": solenoidal synthetic turbulence needs the inlet's faces to face one way.");
        }
        inward = outward_up ? -1.0 : 1.0;
        n_comp = (N_DIM == 2) ? 1 : 3;
        n_planes = 4;
        n_cache = 6;
    }

    // The inlet's faces of owned cells on all ranks, in the order of their global keys
    std::vector<uint64_t> keys;
    constexpr size_t W = boundary_variable::COUNT + 1;
    std::vector<double> geometry;  // point, area
    for (size_t k = 0; k < faces.size(); k++) {
        const uint32_t f = faces[k];
        const uint32_t c = static_cast<uint32_t>(mesh.h_cells_of_face(f, 0));
        if (c >= mesh.n_owned()) continue;
        uint32_t slot = 0;
        while (mesh.h_face_of_cell(c, slot) != f) slot++;
        keys.push_back(mesh.h_global_cell(c) * 8 + slot);  // No cell has 8 faces
        geometry.insert(geometry.end(), points[k].v.begin(), points[k].v.end());
        geometry.push_back(double(mesh.h_face_area(f)));
    }
    if (distributed) {
        keys = comm::allgatherv(keys);
        geometry = comm::allgatherv(geometry);
    }
    std::vector<size_t> order(keys.size());
    std::iota(order.begin(), order.end(), size_t(0));
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return keys[a] < keys[b]; });
    const size_t n_global = keys.size();
    std::vector<FacePoint> x_global(n_global);
    std::vector<double> area_global(n_global);
    for (size_t i = 0; i < n_global; i++) {
        const size_t g = order[i];
        for (size_t d = 0; d < boundary_variable::COUNT; d++) x_global[i][d] = geometry[g * W + d];
        area_global[i] = geometry[g * W + boundary_variable::COUNT];
    }

    // Every rank checks the stresses of every face, so that all throw on one that is not semidefinite
    for (const FacePoint & x : x_global) cholesky(profile.stress_at(x), x.point(), tw);

    // Mean flow and convection velocity
    area = 0.0;
    double flux = 0.0;
    for (size_t i = 0; i < n_global; i++) {
        area += area_global[i];
        Point n_axis{};
        n_axis[normal_axis] = 1.0;
        flux += area_global[i] * std::abs(profile.velocity(x_global[i], n_axis)[normal_axis]);
    }
    U_c = settings.convection_velocity > 0.0 ? settings.convection_velocity : flux / area;
    if (!(U_c > 0.0) || !std::isfinite(U_c)) {
        throw InputError(tw + ": the convection velocity, by default the area-averaged mean inflow speed" +
                         (timed_mean ? " at t = 0" : "") + ", is not positive: set " + tw +
                         ".convection_velocity to the flow's typical speed.");
    }

    // Auxiliary grid on the plane
    double lo[N_T], hi[N_T];
    for (int d = 0; d < N_T; d++) {
        lo[d] = std::numeric_limits<double>::infinity();
        hi[d] = -lo[d];
        for (const FacePoint & x : x_global) {
            lo[d] = std::min(lo[d], x[axes[d]]);
            hi[d] = std::max(hi[d], x[axes[d]]);
        }
        double L_min = std::numeric_limits<double>::infinity();
        for (uint8_t j = 0; j < N_DIM; j++) L_min = std::min(L_min, L[j][axes[d]]);
        const double target = L_min / points_per_length;
        double period = 0.0;
        for (const auto & T : mesh.periodic_translations) {
            double norm2 = 0.0;
            FOR_I_DIM norm2 += double(T[i]) * double(T[i]);
            const double along = std::abs(double(T[axes[d]]));
            if (along > 0.0 && along * along > (1.0 - 1e-12) * norm2) period = along;
        }
        periodic[d] = period > 0.0;
        if (periodic[d]) {
            n_grid[d] = std::max<int32_t>(4, static_cast<int32_t>(std::ceil(period / target - 1e-9)));
            spacing[d] = period / n_grid[d];
            origin[d] = lo[d];
        } else {
            // Points beyond the faces for the interpolation: one for linear, two for the cubic B-spline
            const int32_t beyond = solenoidal ? 2 : 1;
            spacing[d] = target;
            origin[d] = lo[d] - beyond * target;
            n_grid[d] = static_cast<int32_t>(std::floor((hi[d] - lo[d]) / target)) + 1 + 2 * beyond;
        }
    }
    double L_stream = std::numeric_limits<double>::infinity();
    for (uint8_t j = 0; j < N_DIM; j++) L_stream = std::min(L_stream, L[j][normal_axis]);
    dt_plane = L_stream / (points_per_length * U_c);
    h_stream = U_c * dt_plane;

    // Filters: half width N >= 2 n (Klein et al.), at most what fits in a period
    int32_t max_width = 0;
    std::vector<std::vector<double>> b(N_DIM * N_DIM);
    for (uint8_t j = 0; j < N_DIM; j++) {
        for (uint32_t d = 0; d < N_DIM; d++) {
            double n = (d < N_T) ? L[j][axes[d]] / spacing[d] : L[j][normal_axis] / (U_c * dt_plane);
            // The B-spline smooths over a variance of h^2 / 3, which lengthens the scale by pi h^2 / 3 in L^2
            if (solenoidal) n = std::sqrt(n * n - PI / 3.0);
            int32_t N = static_cast<int32_t>(std::ceil(2.0 * n));
            if (d < N_T && periodic[d]) N = std::min(N, (n_grid[d] - 2) / 2);
            half_width[j][d] = N;
            b[j * N_DIM + d] = gaussian_kernel(n, N);
            double r = 0.0;
            for (size_t k = 0; k < static_cast<size_t>(2 * N); k++) r += b[j * N_DIM + d][k] * b[j * N_DIM + d][k + 1];
            rho1[j][d] = r;
            max_width = std::max(max_width, N);
        }
    }
    n_time = 0;
    for (uint8_t j = 0; j < N_DIM; j++) n_time = std::max(n_time, half_width[j][N_T]);
    n_points = 1;
    for (int d = 0; d < N_T; d++) {
        pad[d] = 0;
        if (!periodic[d]) {
            for (uint8_t j = 0; j < N_DIM; j++) pad[d] = std::max(pad[d], half_width[j][d]);
        }
        n_padded[d] = n_grid[d] + 2 * pad[d];
        n_points *= n_grid[d];
    }
    kernels = Kokkos::View<rtype ***>("inflow_kernels", N_DIM, N_DIM, 2 * max_width + 1);
    auto h_kernels = Kokkos::create_mirror_view(kernels);
    for (uint8_t j = 0; j < N_DIM; j++) {
        for (uint32_t d = 0; d < N_DIM; d++) {
            for (size_t k = 0; k < b[j * N_DIM + d].size(); k++) h_kernels(j, d, k) = static_cast<rtype>(b[j * N_DIM + d][k]);
        }
    }
    Kokkos::deep_copy(kernels, h_kernels);

    if (solenoidal) {
        // Variances of the potential (S) and of its derivative (D) along each direction of the local frame
        // (0: the inward normal, by Taylor's hypothesis; then the transverse ones); the components share them
        double S[N_DIM], D[N_DIM];
        for (uint32_t d = 0; d < N_DIM; d++) {
            const uint32_t k = d == 0 ? N_T : d - 1;  // index of the direction among the kernels
            const double h = d == 0 ? h_stream : spacing[k];
            spline_variances(b[k], (d > 0 && periodic[k]) ? n_grid[k] : 0, S[d], D[d]);
            D[d] /= h * h;
        }
        double var[N_DIM];
        if constexpr (N_DIM == 2) {
            var[0] = S[0] * D[1];
            var[1] = D[0] * S[1];
        } else {
            var[0] = S[0] * (D[1] * S[2] + S[1] * D[2]);
            var[1] = S[1] * (D[2] * S[0] + S[2] * D[0]);
            var[2] = S[2] * (D[0] * S[1] + D[1] * S[0]);
        }
        FOR_I_DIM norm[i] = 1.0 / std::sqrt(var[i]);
    }

    // Interpolation from the grid to a point: corners and fractions per transverse direction
    auto locate = [&](const FacePoint & x, int32_t corner[N_T][2], double fraction[N_T]) {
        for (int d = 0; d < N_T; d++) {
            const double s = (x[axes[d]] - origin[d]) / spacing[d];
            const double i = std::floor(s);
            fraction[d] = s - i;
            if (periodic[d]) {
                corner[d][0] = static_cast<int32_t>(positive_mod(static_cast<int64_t>(i), n_grid[d]));
                corner[d][1] = static_cast<int32_t>(positive_mod(static_cast<int64_t>(i) + 1, n_grid[d]));
            } else {
                corner[d][0] = std::clamp(static_cast<int32_t>(i), 0, n_grid[d] - 1);
                corner[d][1] = std::clamp(static_cast<int32_t>(i) + 1, 0, n_grid[d] - 1);
            }
        }
    };
    // 1 / standard deviation of the interpolated filtered field of component j
    auto scale = [&](const double fraction[N_T], uint8_t j) {
        double var = 1.0;
        for (int d = 0; d < N_T; d++) var *= interpolated_variance(fraction[d], rho1[j][d]);
        return 1.0 / std::sqrt(var);
    };
    // Grid point and weight of corner bits
    auto corner_point = [&](const int32_t corner[N_T][2], const double fraction[N_T], uint32_t bits, double & w) {
        int32_t p = 0;
        w = 1.0;
        for (int d = 0; d < N_T; d++) {
            const uint32_t up = (bits >> d) & 1u;
            p = p * n_grid[d] + corner[d][up];
            w *= up ? fraction[d] : 1.0 - fraction[d];
        }
        return p;
    };
    // Cubic B-spline of a point: grid indices, weights and their derivatives per transverse direction
    auto spline = [&](const FacePoint & x, int32_t index[N_T][4], double w[N_T][4], double dw[N_T][4]) {
        for (int d = 0; d < N_T; d++) {
            const double s = (x[axes[d]] - origin[d]) / spacing[d];
            const double i = std::floor(s);
            cubic_bspline(s - i, w[d], dw[d]);
            for (int k = 0; k < 4; k++) {
                const int64_t g = static_cast<int64_t>(i) + k - 1;
                index[d][k] = static_cast<int32_t>(periodic[d] ? positive_mod(g, n_grid[d])
                                                               : std::clamp<int64_t>(g, 0, n_grid[d] - 1));
                dw[d][k] /= spacing[d];
            }
        }
    };
    // The Reynolds stress in the local frame (inward normal first), and its Cholesky factor
    auto local_cholesky = [&](const FacePoint & x) {
        const std::array<double, N_STRESS> global = profile.stress_at(x);
        double R[N_DIM][N_DIM];
        for (uint8_t k = 0; k < N_STRESS; k++) {
            uint8_t r, c;
            stress_entry(k, r, c);
            R[r][c] = R[c][r] = global[k];
        }
        uint32_t g[N_DIM];
        double sign[N_DIM];
        g[0] = normal_axis;
        sign[0] = inward;
        for (int d = 0; d < N_T; d++) {
            g[d + 1] = axes[d];
            sign[d + 1] = 1.0;
        }
        std::array<double, N_STRESS> local{};
        for (uint8_t k = 0; k < N_STRESS; k++) {
            uint8_t r, c;
            stress_entry(k, r, c);
            local[k] = sign[r] * sign[c] * R[g[r]][g[c]];
        }
        return cholesky(local, x.point(), tw);
    };

    // Weight of each grid point in the area integral of the normal fluctuation, from all faces of the inlet
    if (zero_net_flux && n_faces > 0 && solenoidal) {
        // The normal fluctuation is a_00 norm_0 times the curl's normal component, which has no streamwise
        // derivative: 2D d psi / dy, 3D dA_2 / dy_1 - dA_1 / dy_2
        flux_weight = Kokkos::View<rtype **>("inflow_flux_weight", n_comp, n_points);
        std::vector<double> weight(size_t(n_comp) * static_cast<size_t>(n_points), 0.0);
        auto at = [&](uint32_t k, int32_t p) -> double & {
            return weight[size_t(k) * static_cast<size_t>(n_points) + static_cast<size_t>(p)];
        };
        for (size_t i = 0; i < n_global; i++) {
            int32_t index[N_T][4];
            double w[N_T][4], dw[N_T][4];
            spline(x_global[i], index, w, dw);
            const double a = area_global[i] * local_cholesky(x_global[i])[0] * norm[0];
            for (int k0 = 0; k0 < 4; k0++) {
                if constexpr (N_T == 1) {
                    at(0, index[0][k0]) += a * dw[0][k0];
                } else {
                    for (int k1 = 0; k1 < 4; k1++) {
                        const int32_t p = index[0][k0] * n_grid[1] + index[N_T - 1][k1];
                        at(2, p) += a * dw[0][k0] * w[N_T - 1][k1];
                        at(1, p) -= a * w[0][k0] * dw[N_T - 1][k1];
                    }
                }
            }
        }
        auto h_weight = Kokkos::create_mirror_view(flux_weight);
        for (uint32_t k = 0; k < n_comp; k++) {
            for (int32_t p = 0; p < n_points; p++) h_weight(k, p) = static_cast<rtype>(at(k, p));
        }
        Kokkos::deep_copy(flux_weight, h_weight);
    } else if (zero_net_flux && n_faces > 0) {
        flux_weight = Kokkos::View<rtype **>("inflow_flux_weight", N_DIM, n_points);
        std::vector<double> weight(size_t(N_DIM) * static_cast<size_t>(n_points), 0.0);
        for (size_t i = 0; i < n_global; i++) {
            int32_t corner[N_T][2];
            double fraction[N_T];
            locate(x_global[i], corner, fraction);
            const std::array<double, N_STRESS> chol = cholesky(profile.stress_at(x_global[i]), x_global[i].point(), tw);
            for (uint8_t j = 0; j <= normal_axis; j++) {
                const double a = area_global[i] * chol[lower(normal_axis, j)] * scale(fraction, j);
                for (uint32_t bits = 0; bits < (1u << N_T); bits++) {
                    double w;
                    const int32_t p = corner_point(corner, fraction, bits, w);
                    weight[size_t(j) * static_cast<size_t>(n_points) + static_cast<size_t>(p)] += a * w;
                }
            }
        }
        auto h_weight = Kokkos::create_mirror_view(flux_weight);
        for (uint8_t j = 0; j < N_DIM; j++) {
            for (int32_t p = 0; p < n_points; p++) h_weight(j, p) = static_cast<rtype>(weight[size_t(j) * static_cast<size_t>(n_points) + static_cast<size_t>(p)]);
        }
        Kokkos::deep_copy(flux_weight, h_weight);
    }

    // Faces of this rank
    face_char = Kokkos::View<int32_t *>("inflow_face_char", n_faces);
    face_corner = Kokkos::View<int32_t *[N_T][2]>("inflow_face_corner", n_faces);
    face_fraction = Kokkos::View<rtype *[N_T]>("inflow_face_fraction", n_faces);
    face_scale = Kokkos::View<rtype *[N_DIM]>("inflow_face_scale", n_faces);
    face_mean = Kokkos::View<rtype *[N_DIM]>("inflow_face_mean", n_faces);
    face_cholesky = Kokkos::View<rtype *[N_STRESS]>("inflow_face_cholesky", n_faces);
    if (solenoidal) {
        face_spline = Kokkos::View<int32_t *[N_T][4]>("inflow_face_spline", n_faces);
        face_spline_value = Kokkos::View<rtype *[N_T][4]>("inflow_face_spline_value", n_faces);
        face_spline_slope = Kokkos::View<rtype *[N_T][4]>("inflow_face_spline_slope", n_faces);
    }
    auto h_spline = Kokkos::create_mirror_view(face_spline);
    auto h_spline_value = Kokkos::create_mirror_view(face_spline_value);
    auto h_spline_slope = Kokkos::create_mirror_view(face_spline_slope);
    auto h_char = Kokkos::create_mirror_view(face_char);
    auto h_corner = Kokkos::create_mirror_view(face_corner);
    auto h_fraction = Kokkos::create_mirror_view(face_fraction);
    auto h_scale = Kokkos::create_mirror_view(face_scale);
    auto h_mean = Kokkos::create_mirror_view(face_mean);
    auto h_cholesky = Kokkos::create_mirror_view(face_cholesky);
    for (uint32_t i = 0; i < n_faces; i++) {
        const uint32_t f = faces[i];
        const FacePoint & x = points[i];
        int32_t corner[N_T][2];
        double fraction[N_T];
        locate(x, corner, fraction);
        h_char(i) = char_index[i];
        for (int d = 0; d < N_T; d++) {
            h_corner(i, d, 0) = corner[d][0];
            h_corner(i, d, 1) = corner[d][1];
            h_fraction(i, d) = static_cast<rtype>(fraction[d]);
        }
        Point n_in;
        for (size_t d = 0; d < N_DIM; d++) n_in[d] = -double(mesh.h_face_normals(f, d)) / double(mesh.h_face_area(f));
        const std::array<double, N_DIM> mean = profile.velocity(x, n_in);
        const std::array<double, N_STRESS> chol =
            solenoidal ? local_cholesky(x) : cholesky(profile.stress_at(x), x.point(), tw);
        if (solenoidal) {
            int32_t index[N_T][4];
            double w[N_T][4], dw[N_T][4];
            spline(x, index, w, dw);
            for (int d = 0; d < N_T; d++) {
                for (int k = 0; k < 4; k++) {
                    h_spline(i, d, k) = index[d][k];
                    h_spline_value(i, d, k) = static_cast<rtype>(w[d][k]);
                    h_spline_slope(i, d, k) = static_cast<rtype>(dw[d][k]);
                }
            }
        }
        for (uint8_t j = 0; j < N_DIM; j++) {
            h_scale(i, j) = static_cast<rtype>(scale(fraction, j));
            h_mean(i, j) = static_cast<rtype>(mean[j]);
        }
        for (uint8_t k = 0; k < N_STRESS; k++) h_cholesky(i, k) = static_cast<rtype>(chol[k]);
    }
    Kokkos::deep_copy(face_char, h_char);
    Kokkos::deep_copy(face_corner, h_corner);
    Kokkos::deep_copy(face_fraction, h_fraction);
    Kokkos::deep_copy(face_scale, h_scale);
    Kokkos::deep_copy(face_mean, h_mean);
    Kokkos::deep_copy(face_cholesky, h_cholesky);
    Kokkos::deep_copy(face_spline, h_spline);
    Kokkos::deep_copy(face_spline_value, h_spline_value);
    Kokkos::deep_copy(face_spline_slope, h_spline_slope);

    // Planes: those filtered in space, kept for the window of the time filter, then those filtered in time
    if (n_faces > 0) {
        int32_t n_first = n_grid[0];
        for (int d = 1; d < N_T; d++) n_first *= n_padded[d];
        // The windows of the n_planes planes span 2 n_time + n_planes planes; one slot more, so that no plane of
        // one window evicts one of another
        n_filtered = 2 * int64_t(n_time) + n_planes + 1;
        if (N_T == 2) filter_work = Kokkos::View<rtype ***>("inflow_filter_work", n_filtered, n_comp, n_first);
        filtered = Kokkos::View<rtype ***>("inflow_filtered", n_filtered, n_comp, n_points);
        planes = Kokkos::View<rtype ***>("inflow_planes", n_cache, n_comp, n_points);
        cache = Kokkos::View<int64_t *>("inflow_cache", 2 * n_cache + 1 + static_cast<size_t>(n_filtered));
        auto h_cache = Kokkos::create_mirror_view(cache);
        for (size_t k = 0; k < h_cache.extent(0); k++) h_cache(k) = (k < n_cache || k > 2 * n_cache) ? NO_PLANE : 0;
        Kokkos::deep_copy(cache, h_cache);
        jobs = Kokkos::View<int64_t *>("inflow_jobs", static_cast<size_t>(n_filtered) + 2 * n_planes);
        time_fraction = Kokkos::View<double>("inflow_time_fraction");
        if (zero_net_flux) {
            chunk_sums = Kokkos::View<rtype ***>("inflow_chunk_sums", n_planes, (static_cast<uint32_t>(n_points) + CHUNK - 1) / CHUNK, n_comp);
            plane_flux = Kokkos::View<rtype **>("inflow_plane_flux", n_cache, n_comp);
        }
    }

    std::ostringstream text;
    text << (solenoidal ? "solenoidal digital filter, grid " : "digital filter, grid ");
    for (int d = 0; d < N_T; d++) text << (d ? " x " : "") << n_grid[d] << (periodic[d] ? " (periodic)" : "");
    text << ", spacing ";
    for (int d = 0; d < N_T; d++) text << (d ? " x " : "") << logging::real(spacing[d]);
    text << ", a plane every " << logging::real(dt_plane) << " (U_c = " << logging::real(U_c) << "), seed " << seed
         << (zero_net_flux ? ", zero net flux" : "") << (timed_mean ? ", on the mean of t" : "");
    summary_ = text.str();
}

void SyntheticInflow::plan(const Kokkos::View<rtype> & time) {
    const Kokkos::View<int64_t *> c = cache, job = jobs;
    const Kokkos::View<double> a = time_fraction;
    const double dt_p = dt_plane;
    const int64_t n_slots = n_filtered, nt = n_time, none = NO_PLANE;
    const int64_t n_slots_cached = n_cache, n_planes_ = n_planes;
    const int64_t first = solenoidal ? -1 : 0;
    gated::parallel_for("inflow_plan", 1, KOKKOS_LAMBDA(const int) {
        const double s = static_cast<double>(time()) / dt_p;
        const int64_t m = static_cast<int64_t>(Kokkos::floor(s));
        a() = s - double(m);
        for (int64_t q = 0; q < n_slots; q++) job(q) = none;
        // Planes m and m + 1 (m - 1 to m + 2 for the B-spline), filtered in time into the least recently used
        // cache slot unless cached; their windows span fewer planes than n_slots, so no plane of one evicts one
        // of another
        for (int64_t b = 0; b < n_planes_; b++) {
            const int64_t mb = m + first + b;
            job(n_slots + b) = none;
            int64_t hit = -1;
            for (int64_t k = 0; k < n_slots_cached; k++) {
                if (c(k) == mb) hit = k;
            }
            if (hit < 0) {
                for (int64_t q = mb - nt; q <= mb + nt; q++) {
                    const int64_t slot = positive_mod(q, n_slots);
                    if (c(2 * n_slots_cached + 1 + slot) != q) {
                        job(slot) = q;
                        c(2 * n_slots_cached + 1 + slot) = q;
                    }
                }
                hit = 0;
                for (int64_t k = 1; k < n_slots_cached; k++) {
                    if (c(n_slots_cached + k) < c(n_slots_cached + hit)) hit = k;
                }
                c(hit) = mb;
                job(n_slots + b) = mb;
            }
            c(2 * n_slots_cached) += 1;
            c(n_slots_cached + hit) = c(2 * n_slots_cached);
            job(n_slots + n_planes_ + b) = hit;
        }
    });
}

void SyntheticInflow::random_planes() {
    const Kokkos::View<int64_t *> job = jobs;
    const Kokkos::View<rtype ***> work = filter_work, out = filtered, b = kernels;
    const uint64_t seed_ = seed, stream_ = stream;
    const int64_t none = NO_PLANE;
    Kokkos::Array<int32_t, N_T> n, np, pd;
    Kokkos::Array<int32_t, N_T> wrap;
    Kokkos::Array<int32_t, N_DIM> N0, N1;
    for (uint32_t d = 0; d < N_T; d++) {
        n[d] = n_grid[d];
        np[d] = n_padded[d];
        pd[d] = pad[d];
        wrap[d] = periodic[d] ? 1 : 0;
    }
    for (uint32_t j = 0; j < N_DIM; j++) {
        N0[j] = half_width[j][0];
        N1[j] = half_width[j][N_T - 1];
    }
    const int n_slots = static_cast<int>(n_filtered);
    // Unit-variance noise on the padded grid, keyed by the global grid indices, filtered along each
    // transverse direction; slots without a pending plane do nothing
    if constexpr (N_T == 1) {
        gated::parallel_for("inflow_filter_0",
                             Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, 0, 0}, {n_slots, int(n_comp), n[0]}),
                             KOKKOS_LAMBDA(const int slot, const int j, const int i0) {
            const int64_t m = job(slot);
            if (m == none) return;
            const int32_t h = N0[static_cast<uint32_t>(j)];
            rtype sum = 0.0_r;
            for (int32_t k = -h; k <= h; k++) {
                const int64_t i = i0 + k;
                const int64_t g0 = wrap[0] ? positive_mod(i, n[0]) : i;
                sum += b(j, 0, k + h) * unit_random(seed_, stream_, static_cast<uint64_t>(j), g0, 0, m);
            }
            out(slot, j, i0) = sum;
        });
    } else {
        const int n_first = n[0] * np[N_T - 1];
        gated::parallel_for("inflow_filter_0",
                             Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, 0, 0}, {n_slots, int(n_comp), n_first}),
                             KOKKOS_LAMBDA(const int slot, const int j, const int q) {
            const int64_t m = job(slot);
            if (m == none) return;
            const int32_t i0 = q / np[N_T - 1], q1 = q % np[N_T - 1];
            const int32_t h = N0[static_cast<uint32_t>(j)];
            rtype sum = 0.0_r;
            for (int32_t k = -h; k <= h; k++) {
                const int64_t i = i0 + k;
                const int64_t g0 = wrap[0] ? positive_mod(i, n[0]) : i;
                sum += b(j, 0, k + h) * unit_random(seed_, stream_, static_cast<uint64_t>(j), g0, q1 - pd[N_T - 1], m);
            }
            work(slot, j, q) = sum;
        });
        const int n_out = n[0] * n[N_T - 1];
        gated::parallel_for("inflow_filter_1",
                             Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, 0, 0}, {n_slots, int(n_comp), n_out}),
                             KOKKOS_LAMBDA(const int slot, const int j, const int p) {
            if (job(slot) == none) return;
            const int32_t i0 = p / n[N_T - 1], i1 = p % n[N_T - 1];
            const int32_t h = N1[static_cast<uint32_t>(j)];
            rtype sum = 0.0_r;
            for (int32_t k = -h; k <= h; k++) {
                const int64_t i = i1 + k;
                const int64_t q1 = wrap[N_T - 1] ? positive_mod(i, n[N_T - 1]) : i + pd[N_T - 1];
                sum += b(j, 1, k + h) * work(slot, j, i0 * np[N_T - 1] + q1);
            }
            out(slot, j, p) = sum;
        });
    }
}

void SyntheticInflow::time_filter() {
    const Kokkos::View<int64_t *> job = jobs;
    const Kokkos::View<rtype ***> in = filtered, b = kernels, out = planes;
    const int64_t n_slots = n_filtered, none = NO_PLANE, n_p = n_planes;
    Kokkos::Array<int32_t, N_DIM> N;
    for (uint32_t j = 0; j < N_DIM; j++) N[j] = half_width[j][N_T];
    gated::parallel_for("inflow_filter_time",
                         Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, 0, 0}, {int(n_planes), int(n_comp), n_points}),
                         KOKKOS_LAMBDA(const int c, const int j, const int p) {
        const int64_t m = job(n_slots + c);
        if (m == none) return;
        const int32_t h = N[static_cast<uint32_t>(j)];
        rtype sum = 0.0_r;
        for (int32_t k = -h; k <= h; k++) sum += b(j, N_T, k + h) * in(positive_mod(m + k, n_slots), j, p);
        out(job(n_slots + n_p + c), j, p) = sum;
    });
}

void SyntheticInflow::net_flux() {
    // Partial sums over fixed chunks, then the chunks in order: the same sum on any device and rank
    const Kokkos::View<int64_t *> job = jobs;
    const Kokkos::View<rtype **> weight = flux_weight, total = plane_flux;
    const Kokkos::View<rtype ***> sums = chunk_sums, values = planes;
    const int64_t n_slots = n_filtered, none = NO_PLANE, n_p = n_planes;
    const int32_t n = n_points;
    const int n_chunks = static_cast<int>(sums.extent(1));
    constexpr int32_t chunk = CHUNK;
    gated::parallel_for("inflow_flux_chunks",
                         Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, 0, 0}, {int(n_planes), n_chunks, int(n_comp)}),
                         KOKKOS_LAMBDA(const int b, const int c, const int j) {
        if (job(n_slots + b) == none) return;
        const int64_t slot = job(n_slots + n_p + b);
        rtype sum = 0.0_r;
        const int32_t end = Kokkos::min((c + 1) * chunk, n);
        for (int32_t p = c * chunk; p < end; p++) sum += weight(j, p) * values(slot, j, p);
        sums(b, c, j) = sum;
    });
    gated::parallel_for("inflow_flux_total", Kokkos::MDRangePolicy<Kokkos::Rank<2>>({0, 0}, {int(n_planes), int(n_comp)}),
                         KOKKOS_LAMBDA(const int b, const int j) {
        if (job(n_slots + b) == none) return;
        rtype sum = 0.0_r;
        for (int c = 0; c < n_chunks; c++) sum += sums(b, c, j);
        total(job(n_slots + n_p + b), j) = sum;
    });
}

void SyntheticInflow::fill(const double t, const Kokkos::View<rtype *[N_DIM]> & target) {
    if (n_faces == 0) return;
    if (!host_time.is_allocated()) host_time = Kokkos::View<rtype>("inflow_time");
    Kokkos::deep_copy(host_time, static_cast<rtype>(t));
    fill(host_time, target);
}

void SyntheticInflow::fill(const Kokkos::View<rtype> & time, const Kokkos::View<rtype *[N_DIM]> & target) {
    if (n_faces == 0) return;
    plan(time);
    random_planes();
    time_filter();
    if (zero_net_flux) net_flux();
    if (solenoidal) {
        fill_solenoidal(target);
        return;
    }
    const Kokkos::View<int64_t *> job = jobs;
    const Kokkos::View<double> a_t = time_fraction;
    const int64_t n_slots = n_filtered;
    Kokkos::Array<double, N_DIM> rho;
    for (uint32_t j = 0; j < N_DIM; j++) rho[j] = rho1[j][N_T];
    const rtype inv_area = static_cast<rtype>(1.0 / area);
    const bool flux = zero_net_flux;
    const bool timed = timed_mean;
    const uint32_t axis = normal_axis;
    Kokkos::Array<int32_t, N_T> n;
    for (uint32_t d = 0; d < N_T; d++) n[d] = n_grid[d];
    const Kokkos::View<rtype ***> P = planes;
    const Kokkos::View<rtype **> total = plane_flux;
    const Kokkos::View<int32_t *> chars = face_char;
    const Kokkos::View<int32_t *[N_T][2]> corner = face_corner;
    const Kokkos::View<rtype *[N_T]> fraction = face_fraction;
    const Kokkos::View<rtype *[N_DIM]> scale = face_scale, mean = face_mean;
    const Kokkos::View<rtype *[N_STRESS]> chol = face_cholesky;
    gated::parallel_for("inflow_fill", n_faces, KOKKOS_LAMBDA(const uint32_t i) {
        const int64_t s0 = job(n_slots + 2), s1 = job(n_slots + 3);
        const double a = a_t();
        const rtype a_r = static_cast<rtype>(a);
        rtype tau[N_DIM];
        for (uint32_t j = 0; j < N_DIM; j++) tau[j] = static_cast<rtype>(1.0 / Kokkos::sqrt(interpolated_variance(a, rho[j])));
        // Unit-variance fluctuation of each component, interpolated from the grid
        rtype v[N_DIM];
        for (uint32_t j = 0; j < N_DIM; j++) {
            rtype sum = 0.0_r;
            for (uint32_t bits = 0; bits < (1u << N_T); bits++) {
                int32_t p = 0;
                rtype w = 1.0_r;
                for (uint32_t d = 0; d < N_T; d++) {
                    const uint32_t up = (bits >> d) & 1u;
                    p = p * n[d] + corner(i, d, up);
                    w *= up ? fraction(i, d) : 1.0_r - fraction(i, d);
                }
                sum += w * ((1.0_r - a_r) * P(s0, j, p) + a_r * P(s1, j, p));
            }
            v[j] = sum * scale(i, j) * tau[j];
        }
        const int32_t k = chars(i);
        rtype u[N_DIM];
        for (uint32_t r = 0; r < N_DIM; r++) {
            u[r] = timed ? target(k, r) : mean(i, r);
            for (uint32_t c = 0; c <= r; c++) u[r] += chol(i, lower(r, c)) * v[c];
        }
        if (flux) {
            // Area mean of the normal fluctuation over the whole inlet
            rtype q = 0.0_r;
            for (uint32_t j = 0; j < N_DIM; j++) q += tau[j] * ((1.0_r - a_r) * total(s0, j) + a_r * total(s1, j));
            u[axis] -= q * inv_area;
        }
        for (int r = 0; r < N_DIM; r++) target(k, r) = u[r];
    });
}

void SyntheticInflow::fill_solenoidal(const Kokkos::View<rtype *[N_DIM]> & target) {
    const Kokkos::View<int64_t *> job = jobs;
    const Kokkos::View<double> a_t = time_fraction;
    const int64_t first = n_filtered + n_planes;  // cache slots of the planes m - 1 to m + 2
    const uint32_t nc = n_comp;
    const rtype inv_area = static_cast<rtype>(1.0 / area);
    const rtype d_stream = static_cast<rtype>(-1.0 / h_stream);  // d/ds = -d/d(U_c t) = -(1 / h_stream) d/da
    const rtype sign = static_cast<rtype>(inward);
    const bool flux = zero_net_flux;
    const bool timed = timed_mean;
    Kokkos::Array<uint32_t, N_DIM> global;
    global[0] = normal_axis;
    for (int d = 0; d < N_T; d++) global[static_cast<uint32_t>(d + 1)] = axes[d];
    Kokkos::Array<rtype, N_DIM> c;
    for (uint32_t j = 0; j < N_DIM; j++) c[j] = static_cast<rtype>(norm[j]);
    const int32_t n1 = n_grid[N_T - 1];
    const Kokkos::View<rtype ***> P = planes;
    const Kokkos::View<rtype **> total = plane_flux;
    const Kokkos::View<int32_t *> chars = face_char;
    const Kokkos::View<int32_t *[N_T][4]> index = face_spline;
    const Kokkos::View<rtype *[N_T][4]> w = face_spline_value, dw = face_spline_slope;
    const Kokkos::View<rtype *[N_DIM]> mean = face_mean;
    const Kokkos::View<rtype *[N_STRESS]> chol = face_cholesky;
    gated::parallel_for("inflow_fill_solenoidal", n_faces, KOKKOS_LAMBDA(const uint32_t i) {
        double bt_d[4], dbt_d[4];
        cubic_bspline(a_t(), bt_d, dbt_d);
        // Gradient of each component of the potential in the local frame: (inward normal, transverse)
        rtype grad[N_DIM][N_DIM] = {};
        for (int64_t q = 0; q < 4; q++) {
            const int64_t slot = job(first + q);
            const rtype bt = static_cast<rtype>(bt_d[q]), dbt = static_cast<rtype>(dbt_d[q]);
            for (uint32_t k = 0; k < nc; k++) {
                rtype value = 0.0_r, slope[N_T] = {};
                for (int k0 = 0; k0 < 4; k0++) {
                    if (N_T == 1) {
                        const rtype p = P(slot, k, index(i, 0, k0));
                        value += w(i, 0, k0) * p;
                        slope[0] += dw(i, 0, k0) * p;
                    } else {
                        rtype row = 0.0_r, row_slope = 0.0_r;
                        for (int k1 = 0; k1 < 4; k1++) {
                            const rtype p = P(slot, k, index(i, 0, k0) * n1 + index(i, N_T - 1, k1));
                            row += w(i, N_T - 1, k1) * p;
                            row_slope += dw(i, N_T - 1, k1) * p;
                        }
                        value += w(i, 0, k0) * row;
                        slope[0] += dw(i, 0, k0) * row;
                        slope[N_T - 1] += w(i, 0, k0) * row_slope;
                    }
                }
                grad[k][0] += dbt * value;
                for (int d = 0; d < N_T; d++) grad[k][d + 1] += bt * slope[d];
            }
        }
        for (uint32_t k = 0; k < nc; k++) grad[k][0] *= d_stream;
        // The curl
        rtype v[N_DIM];
        if constexpr (N_DIM == 2) {
            v[0] = grad[0][1];
            v[1] = -grad[0][0];
        } else {
            v[0] = grad[2][1] - grad[1][2];
            v[1] = grad[0][2] - grad[2][0];
            v[2] = grad[1][0] - grad[0][1];
        }
        rtype u_local[N_DIM];
        for (uint32_t r = 0; r < N_DIM; r++) {
            u_local[r] = 0.0_r;
            for (uint32_t col = 0; col <= r; col++) u_local[r] += chol(i, lower(r, col)) * c[col] * v[col];
        }
        if (flux) {
            // Area mean of the normal fluctuation over the whole inlet
            rtype q = 0.0_r;
            for (int64_t b = 0; b < 4; b++) {
                for (uint32_t k = 0; k < nc; k++) q += static_cast<rtype>(bt_d[b]) * total(job(first + b), k);
            }
            u_local[0] -= q * inv_area;
        }
        const int32_t f = chars(i);
        for (uint32_t r = 0; r < N_DIM; r++) {
            const uint32_t g = global[r];
            const rtype base = timed ? target(f, g) : mean(i, g);
            target(f, g) = base + (r == 0 ? sign : 1.0_r) * u_local[r];
        }
    });
}
