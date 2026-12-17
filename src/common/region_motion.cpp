/**
 * @file region_motion.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief The cell fractions of moving regions, on the device.
 * @version 0.1
 * @date 2026-11-10
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include "region_motion.h"
#include "gated.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "common_math.h"
#include "curved.h"
#include "exact_sums.h"
#include "expression.h"
#include "region_cut.h"
#include "mesh.h"
#include "region_clip.h"
#include "region_sampler.h"
#include "units.h"

namespace region {

namespace {

constexpr int N_COEFFICIENTS = MovingFractions::DEGREE + 1;
constexpr int FACE_COEFFICIENTS = N_DIM == 2 ? N_COEFFICIENTS : N_COEFFICIENTS * N_COEFFICIENTS;
constexpr double PI_ = 3.14159265358979323846;
constexpr int TEAM = 64;  // threads per cell sampling a moving region's shapes on GPUs

template <typename T>
Kokkos::View<const T *> upload(const std::vector<T> & v, const std::string & label) {
    Kokkos::View<T *> d(label, v.size());
    Kokkos::deep_copy(d, Kokkos::View<const T *, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(v.data(), v.size()));
    return d;
}

/** @brief No implicit shapes: kernels of regions without them do not carry the evaluation of programs. */
struct NoImplicit {
    KOKKOS_INLINE_FUNCTION double operator()(uint32_t, const double *) const { return 0.0; }
};

/** @brief The signed distance of a run of nodes at time t, of a region with implicit shapes (IMPLICIT) or without. */
template <bool IMPLICIT = true>
struct Distance {
    const Node * nodes;
    uint32_t count;
    const double * vertices;
    kexpr::ProgramTable<> programs;
    double t;

    KOKKOS_INLINE_FUNCTION double operator()(const double * x) const {
        if constexpr (IMPLICIT) {
            return region::distance(nodes, count, vertices, implicit_programs(programs, t), x);
        } else {
            return region::distance(nodes, count, vertices, NoImplicit{}, x);
        }
    }
};

/** @brief Chebyshev polynomials T_n(s) and their derivatives, n < N_COEFFICIENTS. */
KOKKOS_INLINE_FUNCTION void chebyshev(const double s, double * T, double * dT) {
    T[0] = 1.0;
    dT[0] = 0.0;
    T[1] = s;
    dT[1] = 1.0;
    for (int n = 1; n + 1 < N_COEFFICIENTS; n++) {
        T[n + 1] = 2.0 * s * T[n] - T[n - 1];
        dT[n + 1] = 2.0 * T[n] + 2.0 * s * dT[n] - dT[n - 1];
    }
}

/** @brief The cones of a curved cell on the device: its faces' maps from their Chebyshev coefficients. */
struct Cones {
    const MovingFractions::CurvedFace * faces;
    Kokkos::View<const double *[3]> coefficients;

    KOKKOS_INLINE_FUNCTION double operator()(const uint32_t k, const double * p, double * x) const {
        const MovingFractions::CurvedFace & f = faces[k];
        double G[3] = {0.0, 0.0, 0.0}, dG[2][3] = {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
        double T[2][N_COEFFICIENTS], dT[2][N_COEFFICIENTS], half[2] = {1.0, 1.0};
        for (int j = 0; j + 1 < N_DIM; j++) {
            half[j] = 0.5 * (f.hi[j] - f.lo[j]);
            chebyshev((p[j] - 0.5 * (f.lo[j] + f.hi[j])) / half[j], T[j], dT[j]);
        }
        for (int n = 0; n < N_COEFFICIENTS; n++) {
            for (int m = 0; m < (N_DIM == 2 ? 1 : N_COEFFICIENTS); m++) {
                const uint32_t q = f.first + static_cast<uint32_t>(n * (N_DIM == 2 ? 1 : N_COEFFICIENTS) + m);
                const double a = N_DIM == 2 ? T[0][n] : T[0][n] * T[1][m];
                const double b0 = N_DIM == 2 ? dT[0][n] / half[0] : dT[0][n] * T[1][m] / half[0];
                const double b1 = N_DIM == 2 ? 0.0 : T[0][n] * dT[1][m] / half[1];
                for (int i = 0; i < 3; i++) {
                    G[i] += coefficients(q, i) * a;
                    dG[0][i] += coefficients(q, i) * b0;
                    dG[1][i] += coefficients(q, i) * b1;
                }
            }
        }
        const double t = p[N_DIM - 1];
        double d[3], N[3];
        for (int i = 0; i < 3; i++) {
            d[i] = G[i] - f.o[i];
            x[i] = f.o[i] + t * d[i];
        }
        if (N_DIM == 2) {
            N[0] = dG[0][1];
            N[1] = -dG[0][0];
            N[2] = 0.0;
        } else {
            N[0] = dG[0][1] * dG[1][2] - dG[0][2] * dG[1][1];
            N[1] = dG[0][2] * dG[1][0] - dG[0][0] * dG[1][2];
            N[2] = dG[0][0] * dG[1][1] - dG[0][1] * dG[1][0];
        }
        return f.sign * (d[0] * N[0] + d[1] * N[1] + d[2] * N[2]) * (N_DIM == 2 ? t : t * t);
    }
};

/** @brief Whether sampling runs on a GPU: there, a team per cell, whose threads classify its subdivisions together. */
constexpr bool GPU_SAMPLING = !Kokkos::SpaceAccessibility<Kokkos::DefaultExecutionSpace, Kokkos::HostSpace>::accessible;

/**
 * @brief The fractions of the shapes of the curved cells (CURVED) or of the
 *        straight ones, a team per cell: two kernels, so that the straight
 *        cells' does not carry the registers and stack of the cones. The
 *        straight cells' is split again: SMOOTH samples the shapes with a
 *        smooth edge, or all in an axisymmetric run, and the other the rest,
 *        so that sharp shapes do not carry the registers and stack of sums
 *        of smooth terms; CLIP cuts them along planar faces (region_clip.h),
 *        so that no kernel carries clipping where no shape clips.
 */
template <bool CURVED, bool IMPLICIT, bool SMOOTH = false, bool CLIP = false>
struct ShapeSampler {
    Kokkos::View<Node *> nodes;
    Kokkos::View<const double *> vertices;
    kexpr::ProgramTable<> implicit;
    Kokkos::View<const MovingFractions::Leaf *> leaves;
    Kokkos::View<const double *[4]> spheres;
    Kokkos::View<const int32_t *> curved;
    Kokkos::View<const uint32_t *> curved_offsets;
    Kokkos::View<const MovingFractions::CurvedFace *> faces;
    Kokkos::View<const double *[3]> coefficients;
    Kokkos::View<const rtype *[N_DIM]> coords;
    Kokkos::View<const uint32_t *> cell_nodes, cell_offsets;
    Kokkos::View<double **, Kokkos::LayoutLeft> sampled;
    Kokkos::View<const rtype> time;
    Kokkos::View<const uint8_t> current;
    bool bounded = true, axisymmetric = false;

    KOKKOS_INLINE_FUNCTION void operator()(const Kokkos::TeamPolicy<>::member_type & member) const {
        const uint32_t c = static_cast<uint32_t>(member.league_rank());
        if (current() || (curved(c) >= 0) != CURVED) return;
        const sampler::TeamScratch scratch = GPU_SAMPLING ? sampler::team_scratch(member) : sampler::TeamScratch{};
        const double t = static_cast<double>(time());
        for (uint32_t i = 0; i < leaves.extent(0); i++) {
            const MovingFractions::Leaf leaf = leaves(i);
            if (!CURVED && (axisymmetric || leaf.edge > 0.0) != SMOOTH) continue;
            const sampler::Shape<Distance<IMPLICIT>> shape{
                Distance<IMPLICIT>{nodes.data() + leaf.first, leaf.count, vertices.data(), implicit, t}, leaf.edge,
                bounded};
            const double center[3] = {spheres(c, 0), spheres(c, 1), spheres(c, 2)};
            const double phi = shape.distance(center);
            double value = 0.0;
            if (bounded && Kokkos::fabs(phi) >= spheres(c, 3) + 0.5 * leaf.edge) {
                value = indicator(phi, leaf.edge);
            } else {
                double inside = 0.0, total = 0.0;
                if constexpr (CURVED) {
                    const uint32_t a = curved_offsets(static_cast<uint32_t>(curved(c)));
                    const uint32_t b = curved_offsets(static_cast<uint32_t>(curved(c)) + 1);
                    const Cones cones{faces.data() + a, coefficients};
                    for (uint32_t k = 0; k < b - a; k++) {
                        const MovingFractions::CurvedFace & f = faces(a + k);
                        const double lo[3] = {f.lo[0], N_DIM == 2 ? 0.0 : f.lo[1], 0.0};
                        const double hi[3] = {f.hi[0], N_DIM == 2 ? 1.0 : f.hi[1], 1.0};
                        if constexpr (GPU_SAMPLING) {
                            sampler::team_cone(member, scratch, shape, axisymmetric, cones, k, lo, hi, inside, total);
                        } else {
                            sampler::cone(shape, axisymmetric, cones, k, lo, hi, inside, total);
                        }
                    }
                } else {
                    const uint32_t first = cell_offsets(c), n = cell_offsets(c + 1) - first;
                    auto node = [&](const uint32_t k, double * x) {
                        const uint32_t q = cell_nodes(first + k);
                        for (int d = 0; d < 3; d++) x[d] = d < N_DIM ? static_cast<double>(coords(q, d)) : 0.0;
                    };
                    if constexpr (CLIP) {
                        const sampler::Planes planes{nodes.data() + leaf.first, leaf.count, vertices.data()};
                        if constexpr (GPU_SAMPLING) {
                            sampler::team_clipped_cell<SMOOTH>(member, scratch, shape, planes, axisymmetric, n, node,
                                                               inside, total);
                        } else {
                            sampler::clipped_cell(shape, planes, axisymmetric, n, node, inside, total);
                        }
                    } else if constexpr (GPU_SAMPLING) {
                        sampler::team_straight_cell<SMOOTH>(member, scratch, shape, axisymmetric, n, node, inside, total);
                    } else {
                        sampler::straight_cell(shape, axisymmetric, n, node, inside, total);
                    }
                }
                value = total > 0.0 ? inside / total : 0.0;
            }
            Kokkos::single(Kokkos::PerTeam(member), [&]() { sampled(c, i) = value; });
        }
    }
};

/** @brief Launches a ShapeSampler: 8 teams per SM where its shared memory holds them, otherwise as many as it does. */
template <bool CURVED, bool IMPLICIT, bool SMOOTH, bool CLIP>
void launch(const ShapeSampler<CURVED, IMPLICIT, SMOOTH, CLIP> & sample, const uint32_t n_cells) {
    const char * name = CURVED ? "region_moving_shapes_curved"
                        : CLIP ? "region_moving_shapes_clipped"
                               : "region_moving_shapes";
    Kokkos::TeamPolicy<Kokkos::LaunchBounds<TEAM, 8>> tuned(static_cast<int>(n_cells), GPU_SAMPLING ? TEAM : 1);
    if (GPU_SAMPLING) tuned.set_scratch_size(0, Kokkos::PerTeam(sampler::team_bytes(TEAM)));
    if (!GPU_SAMPLING || gated::team_size_max(tuned, sample) >= TEAM) {
        gated::parallel_for(name, tuned, sample);
    } else {
        Kokkos::TeamPolicy<Kokkos::LaunchBounds<TEAM>> fitted(static_cast<int>(n_cells), TEAM);
        fitted.set_scratch_size(0, Kokkos::PerTeam(sampler::team_bytes(TEAM)));
        gated::parallel_for(name, fitted, sample);
    }
}

} // namespace

namespace {

/**
 * @brief The gradient of a least-squares fit with normal matrix M and
 *        right-hand side b, where the neighbors span every direction, else 0.
 */
KOKKOS_INLINE_FUNCTION void fit_gradient(const double (&M)[3][3], const double (&b)[3], double (&grad)[3]) {
    grad[0] = grad[1] = grad[2] = 0.0;
    if constexpr (N_DIM == 2) {
        const double det = M[0][0] * M[1][1] - M[0][1] * M[1][0];
        if (Kokkos::fabs(det) > 1e-12 * M[0][0] * M[1][1]) {
            grad[0] = (M[1][1] * b[0] - M[0][1] * b[1]) / det;
            grad[1] = (M[0][0] * b[1] - M[1][0] * b[0]) / det;
        }
    } else {
        const double A[3][3] = {{M[1][1] * M[2][2] - M[1][2] * M[2][1], M[0][2] * M[2][1] - M[0][1] * M[2][2],
                                 M[0][1] * M[1][2] - M[0][2] * M[1][1]},
                                {M[1][2] * M[2][0] - M[1][0] * M[2][2], M[0][0] * M[2][2] - M[0][2] * M[2][0],
                                 M[0][2] * M[1][0] - M[0][0] * M[1][2]},
                                {M[1][0] * M[2][1] - M[1][1] * M[2][0], M[0][1] * M[2][0] - M[0][0] * M[2][1],
                                 M[0][0] * M[1][1] - M[0][1] * M[1][0]}};
        const double det = M[0][0] * A[0][0] + M[0][1] * A[1][0] + M[0][2] * A[2][0];
        if (Kokkos::fabs(det) > 1e-12 * M[0][0] * M[1][1] * M[2][2]) {
            for (int a = 0; a < 3; a++) grad[a] = (A[a][0] * b[0] + A[a][1] * b[1] + A[a][2] * b[2]) / det;
        }
    }
}

/**
 * @brief The variables of conditions (condition_variables) at a point x of
 *        cell c, its state W and its velocity gradient a[k][i] = d u_k / d x_i given.
 */
struct LevelVariables {
    const double * x;
    double t;
    const double * W;
    const CellFields & f;
    uint32_t c;
    uint32_t n_species;
    const rtype (*a)[N_DIM];
    bool axisymmetric;

    KOKKOS_INLINE_FUNCTION double mixture_sum() const {
        double s = 0.0;
        for (uint32_t k = 0; k < n_species; k++) s += double(f.Y(c, k)) * f.inv_W(k);
        return s;
    }

    KOKKOS_INLINE_FUNCTION double operator()(const uint16_t i) const {
        constexpr int RHO = 4, P = 5 + N_DIM, T = 6 + N_DIM, Y0 = 7 + N_DIM;
        const int n_sp = static_cast<int>(n_species), MACH = Y0 + n_sp, H = MACH + 1, X0 = H + 1, G0 = X0 + n_sp;
        const int v = i;
        if (v < 3) return x[v];
        if (v == 3) return t;
        if (v == RHO) return W[0];
        if (v < P) return W[1 + (v - RHO - 1)];
        if (v == P) return W[N_DIM + 1];
        if (v == T) return W[N_DIM + 1] / (W[0] * (n_species > 0 ? f.R_universal * mixture_sum() : f.R));
        if (v < MACH) return double(f.Y(c, v - Y0));
        if (v < X0) {
            const double gamma = n_species > 0 ? double(f.Y(c, n_species)) : f.gamma;
            const double p_rho = W[N_DIM + 1] / W[0];
            if (v == H) return (n_species > 0 ? double(f.Y(c, n_species + 1)) : 0.0) + gamma / (gamma - 1.0) * p_rho;
            double u2 = 0.0;
            for (int d = 0; d < N_DIM; d++) u2 += W[1 + d] * W[1 + d];
            return Kokkos::sqrt(u2 / (gamma * p_rho));
        }
        if (v < G0) return double(f.Y(c, v - X0)) * f.inv_W(v - X0) / mixture_sum();
        double g[3][3] = {};
        for (int k = 0; k < N_DIM; k++) {
            for (int d = 0; d < N_DIM; d++) g[k][d] = double(a[k][d]);
        }
        if (axisymmetric) g[2][2] = W[2] / x[1];
        if constexpr (N_DIM == 2) {
            if (v == G0) return g[1][0] - g[0][1];
        } else {
            if (v == G0) return g[2][1] - g[1][2];
            if (v == G0 + 1) return g[0][2] - g[2][0];
            if (v == G0 + 2) return g[1][0] - g[0][1];
        }
        // Q = (|Omega|^2 - |S|^2) / 2
        double gg = 0.0;
        for (int k = 0; k < 3; k++) {
            for (int d = 0; d < 3; d++) gg += g[k][d] * g[d][k];
        }
        return -0.5 * gg;
    }
};

} // namespace

SolutionLevels::SolutionLevels(const Mesh & mesh, const std::vector<Condition> & conditions,
                               const std::vector<std::string> & species, const CellFields & fields_) :
    n_cells(mesh.n_cells), n_owned(mesh.n_owned()), n_complete(mesh.n_complete()),
    n_conditions(static_cast<uint32_t>(conditions.size())), n_species(static_cast<uint32_t>(species.size())),
    axisymmetric(mesh.axisymmetric), fields(fields_) {
    const std::vector<std::string> variables = condition_variables(species);
    for (const Condition & c : conditions) programs.push_back(compile_expression(c.key, c.line, c.level, variables));
    std::vector<const kexpr::Program *> all;
    for (const auto & p : programs) all.push_back(&p);
    table = kexpr::ProgramTable<>(all);
    bool gradients = false;
    for (const auto & p : programs) {
        for (size_t v = variables.size() - CONDITION_GRADIENT_FIELDS.size(); v < variables.size(); v++) {
            gradients = gradients || p.uses(static_cast<uint16_t>(v));
        }
    }
    if (gradients) {
        // The levels' fit reads the velocity gradients of the owned cells' vertex neighbors
        if (n_complete < mesh.n_reconstructed()) {
            throw std::logic_error("SolutionLevels: fields of the velocity gradient need two halo layers "
                                   "(conditions_read_gradients).");
        }
        velocity_gradients = Kokkos::View<rtype *[N_DIM][N_DIM]>("region_velocity_gradients", n_cells);
    }
    m_centroids = mesh.cell_coords;
    const VertexNeighbors & neighbors = mesh.vertex_neighbors();
    offsets_cells_of_cell = neighbors.offsets;
    cells_of_cell = neighbors.cells;
    cells_of_cell_shift = neighbors.shift;
    periodic = mesh.periodic_maps();
    host_time = Kokkos::View<rtype>("region_levels_time");
    m_levels = Kokkos::View<double **[N_DIM + 1]>("region_levels", n_cells, n_conditions);
}

void SolutionLevels::update(const Kokkos::View<const rtype> & time) const {
    const kexpr::ProgramTable<> programs_ = table;
    const CellFields f = fields;
    const auto x_c = m_centroids;
    const auto offsets = offsets_cells_of_cell;
    const auto neighbors = cells_of_cell;
    const auto shift = cells_of_cell_shift;
    const PeriodicMaps maps = periodic;
    const auto out = m_levels;
    const auto a = velocity_gradients;
    const bool gradients = a.is_allocated(), axi = axisymmetric;
    const uint32_t owned = n_owned, n_k = n_conditions, n_sp = n_species;
    if (gradients) {
        gated::parallel_for("region_velocity_gradients", n_complete, KOKKOS_LAMBDA(const uint32_t c) {
            double M[3][3] = {}, b[N_DIM][3] = {};
            for (uint32_t q = offsets(c); q < offsets(c + 1); q++) {
                const uint32_t j = neighbors(q);
                rtype x_j[N_DIM], y[N_DIM], W_j[N_CONSERVATIVE];
                for (int d = 0; d < N_DIM; d++) x_j[d] = x_c(j, d);
                for (int i = 0; i < N_CONSERVATIVE; i++) W_j[i] = f.W(j, i);
                maps.forward(shift(q), x_j, y);
                if (maps.rotated()) maps.rotate_state(shift(q), W_j);
                double dx[3] = {0.0, 0.0, 0.0};
                for (int d = 0; d < N_DIM; d++) dx[d] = static_cast<double>(y[d]) - static_cast<double>(x_c(c, d));
                const double w = 1.0 / (dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2]);
                for (int e = 0; e < N_DIM; e++) {
                    for (int d = 0; d < N_DIM; d++) M[e][d] += w * dx[e] * dx[d];
                }
                for (int k = 0; k < N_DIM; k++) {
                    const double du = static_cast<double>(W_j[1 + k]) - static_cast<double>(f.W(c, 1 + k));
                    for (int d = 0; d < N_DIM; d++) b[k][d] += w * dx[d] * du;
                }
            }
            for (int k = 0; k < N_DIM; k++) {
                double grad[3];
                fit_gradient(M, b[k], grad);
                for (int d = 0; d < N_DIM; d++) a(c, k, d) = static_cast<rtype>(grad[d]);
            }
        });
    }
    gated::parallel_for("region_levels", n_cells, KOKKOS_LAMBDA(const uint32_t c) {
        const double t = static_cast<double>(time());
        double x[3] = {0.0, 0.0, 0.0}, W[N_CONSERVATIVE];
        rtype a_c[N_DIM][N_DIM] = {};
        for (int d = 0; d < N_DIM; d++) x[d] = static_cast<double>(x_c(c, d));
        for (int i = 0; i < N_CONSERVATIVE; i++) W[i] = static_cast<double>(f.W(c, i));
        for (int k = 0; gradients && k < N_DIM; k++) {
            for (int d = 0; d < N_DIM; d++) a_c[k][d] = a(c, k, d);
        }
        for (uint32_t k = 0; k < n_k; k++) {
            const double g = programs_(k, LevelVariables{x, t, W, f, c, n_sp, a_c, axi});
            out(c, k, 0) = g;
            double M[3][3] = {}, b[3] = {};
            if (c < owned) {
                for (uint32_t q = offsets(c); q < offsets(c + 1); q++) {
                    const uint32_t j = neighbors(q);
                    rtype x_j[N_DIM], y[N_DIM], W_j[N_CONSERVATIVE], a_j[N_DIM][N_DIM] = {};
                    for (int d = 0; d < N_DIM; d++) x_j[d] = x_c(j, d);
                    for (int i = 0; i < N_CONSERVATIVE; i++) W_j[i] = f.W(j, i);
                    for (int e = 0; gradients && e < N_DIM; e++) {
                        for (int d = 0; d < N_DIM; d++) a_j[e][d] = a(j, e, d);
                    }
                    maps.forward(shift(q), x_j, y);
                    if (maps.rotated()) {
                        maps.rotate_state(shift(q), W_j);
                        if (gradients) maps.rotate_gradients(shift(q), a_j, N_DIM, 0);
                    }
                    double xn[3] = {0.0, 0.0, 0.0}, Wn[N_CONSERVATIVE], dx[3] = {0.0, 0.0, 0.0};
                    for (int d = 0; d < N_DIM; d++) {
                        xn[d] = static_cast<double>(y[d]);
                        dx[d] = xn[d] - x[d];
                    }
                    for (int i = 0; i < N_CONSERVATIVE; i++) Wn[i] = static_cast<double>(W_j[i]);
                    const double dg = programs_(k, LevelVariables{xn, t, Wn, f, j, n_sp, a_j, axi}) - g;
                    const double w = 1.0 / (dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2]);
                    for (int e = 0; e < N_DIM; e++) {
                        for (int d = 0; d < N_DIM; d++) M[e][d] += w * dx[e] * dx[d];
                        b[e] += w * dx[e] * dg;
                    }
                }
            }
            double grad[3];
            fit_gradient(M, b, grad);
            for (int d = 0; d < N_DIM; d++) out(c, k, 1 + d) = grad[d];
        }
    });
}

void SolutionLevels::update(const double t) const {
    Kokkos::deep_copy(host_time, static_cast<rtype>(t));
    update(Kokkos::View<const rtype>(host_time));
}

Levels field_levels(const Mesh & mesh, const std::vector<double> & values, const double value) {
    if (values.size() != mesh.n_cells) throw std::logic_error("field_levels: a value per local cell");
    const uint32_t n_owned = mesh.n_owned();
    Kokkos::View<double *> v("region_field_values", mesh.n_cells);
    const auto h_v = Kokkos::create_mirror_view(v);
    for (uint32_t c = 0; c < mesh.n_cells; c++) h_v(c) = values[c] - value;
    Kokkos::deep_copy(v, h_v);
    const VertexNeighbors & neighbors = mesh.vertex_neighbors();
    const auto offsets = neighbors.offsets;
    const auto cells = neighbors.cells;
    const auto shift = neighbors.shift;
    const PeriodicMaps maps = mesh.periodic_maps();
    const auto x_c = mesh.cell_coords;
    Kokkos::View<double **[N_DIM + 1], Kokkos::LayoutRight> out("region_field_levels", n_owned, 1);
    gated::parallel_for("region_field_levels", n_owned, KOKKOS_LAMBDA(const uint32_t c) {
        double M[3][3] = {}, b[3] = {};
        for (uint32_t q = offsets(c); q < offsets(c + 1); q++) {
            const uint32_t j = cells(q);
            rtype x_j[N_DIM], y[N_DIM];
            for (int d = 0; d < N_DIM; d++) x_j[d] = x_c(j, d);
            maps.forward(shift(q), x_j, y);
            double dx[3] = {0.0, 0.0, 0.0};
            for (int d = 0; d < N_DIM; d++) dx[d] = static_cast<double>(y[d]) - static_cast<double>(x_c(c, d));
            const double w = 1.0 / (dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2]);
            for (int e = 0; e < N_DIM; e++) {
                for (int d = 0; d < N_DIM; d++) M[e][d] += w * dx[e] * dx[d];
                b[e] += w * dx[e] * (v(j) - v(c));
            }
        }
        // A mesh one cell across (a strip along a flame) has no neighbors along that direction, but for the
        // round-off of their centroids: no gradient there
        double trace = 0.0;
        for (int d = 0; d < N_DIM; d++) trace += M[d][d];
        for (int d = 0; d < N_DIM; d++) {
            if (M[d][d] > 1e-12 * trace) continue;
            for (int e = 0; e < N_DIM; e++) M[d][e] = M[e][d] = 0.0;
            M[d][d] = 1.0;
            b[d] = 0.0;
        }
        double grad[3];
        fit_gradient(M, b, grad);
        out(c, 0, 0) = v(c);
        for (int d = 0; d < N_DIM; d++) out(c, 0, 1 + d) = grad[d];
    });
    Levels levels;
    levels.cells.resize(n_owned);
    for (uint32_t c = 0; c < n_owned; c++) levels.cells[c] = c;
    levels.values = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), out);
    return levels;
}

CrossedLevels::CrossedLevels(const Mesh & mesh, const Region & region, std::shared_ptr<const SolutionLevels> levels) :
    n_owned(mesh.n_owned()), m_levels(std::move(levels)) {
    const LevelCells reads = level_cells(mesh, region);
    every = reads.every;
    std::vector<uint32_t> h_offsets{0}, h_conditions;
    for (const auto & k : reads.conditions) {
        h_conditions.insert(h_conditions.end(), k.begin(), k.end());
        h_offsets.push_back(static_cast<uint32_t>(h_conditions.size()));
    }
    offsets = upload(h_offsets, "region_crossed_offsets");
    conditions = upload(h_conditions, "region_crossed_conditions");
    radii = upload(reads.radii, "region_crossed_radii");
    m_cells = Kokkos::View<uint32_t *>("region_crossed_cells", n_owned);
    m_count = Kokkos::View<uint32_t>("region_crossed_count");
    m_values = Kokkos::View<double **[N_DIM + 1], Kokkos::LayoutRight>("region_crossed_levels", n_owned, m_levels->size());
}

void CrossedLevels::select_cells() const {
    const auto L = m_levels->levels();
    const auto offsets_ = offsets;
    const auto conditions_ = conditions;
    const auto radii_ = radii;
    const auto cells_ = m_cells;
    const auto count_ = m_count;
    const bool all = every;
    const uint32_t n = n_owned;
    const uint32_t n_pieces = static_cast<uint32_t>(offsets.extent(0)) - 1;
    if (n == 0) gated::parallel_for("region_crossed_none", 1, KOKKOS_LAMBDA(const int) { count_() = 0; });
    // A cell the host keeps (|g| <= 1.01 |grad g| r for every condition of a piece) with a margin for round-off
    gated::parallel_scan("region_crossed_cells", n, KOKKOS_LAMBDA(const uint32_t c, uint32_t & i, const bool final) {
        bool keep = all;
        for (uint32_t p = 0; p < n_pieces && !keep; p++) {
            keep = true;
            for (uint32_t q = offsets_(p); q < offsets_(p + 1) && keep; q++) {
                const uint32_t k = conditions_(q);
                double slope = 0.0;
                for (int d = 0; d < N_DIM; d++) slope += L(c, k, 1 + d) * L(c, k, 1 + d);
                keep = !(Kokkos::fabs(L(c, k, 0)) > 1.02 * Kokkos::sqrt(slope) * radii_(c));
            }
        }
        if (keep && final) cells_(i) = c;
        if (keep) i++;
        if (final && c + 1 == n) count_() = i;
    });
    const auto values_ = m_values;
    const uint32_t n_k = m_levels->size();
    gated::parallel_for("region_crossed_levels", n, KOKKOS_LAMBDA(const uint32_t i) {
        if (i >= count_()) return;
        for (uint32_t k = 0; k < n_k; k++) {
            for (int d = 0; d <= N_DIM; d++) values_(i, k, d) = L(cells_(i), k, d);
        }
    });
}

void CrossedLevels::select(const Kokkos::View<const rtype> & time) const {
    m_levels->update(time);
    select_cells();
}

Levels CrossedLevels::update(const double t) const {
    m_levels->update(t);
    select_cells();
    uint32_t n = 0;
    Kokkos::deep_copy(Kokkos::View<uint32_t, Kokkos::HostSpace>(&n), m_count);
    const auto rows = Kokkos::make_pair(uint32_t(0), n);
    Levels out;
    const auto h_cells = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), Kokkos::subview(m_cells, rows));
    out.cells.assign(h_cells.data(), h_cells.data() + n);
    const Kokkos::View<double **[N_DIM + 1], Kokkos::LayoutRight, Kokkos::HostSpace> h_values(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "region_crossed_levels"), n, m_levels->size());
    Kokkos::deep_copy(h_values, Kokkos::subview(m_values, rows, Kokkos::ALL, Kokkos::ALL));
    out.values = h_values;
    return out;
}

LevelCut::LevelCut(const Mesh & mesh, const Region & region, const Extraction & extraction,
                   std::shared_ptr<const CrossedLevels> crossed, const uint32_t capacity) :
    m_crossed(std::move(crossed)) {
    mesh.require_no_polyhedra("A region of solution levels");
    if (!cuts_on_device(mesh, region)) throw std::logic_error("region::LevelCut: the region is not cut on the device.");
    const uint32_t n_owned = mesh.n_owned();
    std::vector<uint32_t> h_offsets{0}, h_nodes;
    for (uint32_t c = 0; c < n_owned; c++) {
        const uint32_t n = mesh.h_n_nodes_of_cell(c);
        if (n > cut::MAX_CELL_NODES) throw std::logic_error("region::LevelCut: a cell has more than 8 nodes.");
        for (uint32_t k = 0; k < n; k++) h_nodes.push_back(mesh.h_node_of_cell(c, k));
        h_offsets.push_back(static_cast<uint32_t>(h_nodes.size()));
    }
    Geometry & g = m_geometry;
    g.offsets_nodes = upload(h_offsets, "region_cut_offsets");
    g.nodes = upload(h_nodes, "region_cut_nodes");
    const Kokkos::View<double *[3]> x("region_cut_node_coords", mesh.n_nodes);
    const auto h_x = Kokkos::create_mirror_view(x);
    for (uint32_t n = 0; n < mesh.n_nodes; n++) {
        for (int d = 0; d < 3; d++) h_x(n, d) = d < N_DIM ? double(mesh.h_node_coords(n, d)) : 0.0;
    }
    Kokkos::deep_copy(x, h_x);
    g.node_coords = x;
    g.cell_coords = mesh.cell_coords;

    // The pieces, and their clipping regions as region_mesh.cpp's Builder::clipped takes them (inside, then outside)
    std::vector<cut::Piece> h_pieces;
    std::vector<cut::Clip> h_clips;
    std::vector<cut::ClipOp> h_ops;
    std::vector<uint32_t> columns;  // the filled region of each column of whole cells
    const auto column = [&](const uint32_t i) {
        const auto it = std::find(columns.begin(), columns.end(), i);
        if (it != columns.end()) return static_cast<uint32_t>(it - columns.begin());
        columns.push_back(i);
        return static_cast<uint32_t>(columns.size() - 1);
    };
    const auto walk = [&](auto && self, const uint32_t i) -> void {
        const Filled & f = region.filled()[i];
        if (f.kind == Filled::Kind::SHAPES) {
            h_ops.push_back({cut::ClipOp::SHAPES, f.first, f.count});
        } else if (f.kind == Filled::Kind::CONDITION) {
            h_ops.push_back({cut::ClipOp::CONDITION, f.first, 0});
        } else if (f.cells) {
            h_ops.push_back({cut::ClipOp::CELLS, column(i), 0});
        } else {
            const uint8_t kind = f.kind == Filled::Kind::UNION          ? cut::ClipOp::UNION
                                 : f.kind == Filled::Kind::INTERSECTION ? cut::ClipOp::INTERSECTION
                                                                        : cut::ClipOp::DIFFERENCE;
            for (size_t k = 0; k < f.parts.size(); k++) {
                self(self, f.parts[k]);
                if (k >= 1) h_ops.push_back({kind, 0, 0});
            }
        }
    };
    for (const Piece & p : region.pieces()) {
        cut::Piece piece;
        piece.carrier = region.filled()[p.carriers[0]].first;
        piece.first_clip = static_cast<uint32_t>(h_clips.size());
        piece.flip = p.flip;
        for (const bool in : {true, false}) {
            for (const uint32_t i : in ? p.inside : p.outside) {
                const Filled & f = region.filled()[i];
                cut::Clip clip;
                clip.kind = f.kind == Filled::Kind::SHAPES      ? cut::Clip::DISTANCE
                            : f.kind == Filled::Kind::CONDITION ? cut::Clip::LEVEL
                                                                : cut::Clip::INDICATOR;
                clip.sign = in ? 1.0 : -1.0;
                clip.first_op = static_cast<uint32_t>(h_ops.size());
                walk(walk, i);
                clip.n_ops = static_cast<uint32_t>(h_ops.size()) - clip.first_op;
                h_clips.push_back(clip);
            }
        }
        piece.n_clips = static_cast<uint32_t>(h_clips.size()) - piece.first_clip;
        h_pieces.push_back(piece);
    }
    g.pieces = upload(h_pieces, "region_cut_pieces");
    g.clips = upload(h_clips, "region_cut_clips");
    g.ops = upload(h_ops, "region_cut_ops");
    g.shapes = upload(region.nodes(), "region_cut_shapes");
    g.vertices = upload(region.vertices(), "region_cut_vertices");
    const Kokkos::View<double **, Kokkos::LayoutLeft> whole("region_cut_whole_cells", n_owned, columns.size());
    const auto h_whole = Kokkos::create_mirror_view(whole);
    for (size_t k = 0; k < columns.size(); k++) {
        const std::vector<double> & fractions = extraction.constants().cells[columns[k]];
        for (uint32_t c = 0; c < n_owned; c++) h_whole(c, k) = fractions[c];
    }
    Kokkos::deep_copy(whole, h_whole);
    g.whole_cells = whole;

    row_offsets = Kokkos::View<uint32_t *>("region_cut_row_offsets", h_pieces.size() * n_owned + 1);
    m_failed = Kokkos::View<uint32_t>("region_cut_failed");
    m_cells = Kokkos::View<uint32_t *>("region_cut_cells", capacity);
    m_points = Kokkos::View<double *[3]>("region_cut_points", capacity);
    m_normals = Kokkos::View<double *[3]>("region_cut_normals", capacity);
    m_weights = Kokkos::View<double *>("region_cut_weights", capacity);
    m_total = Kokkos::View<uint32_t>("region_cut_total");
}

namespace {

/** @brief The levels piece_cut reads in the crossed cell c of row i (region_mesh.cpp: Builder's levels). */
struct CellLevels {
    const LevelCut::Geometry & g;
    const Kokkos::View<double **[N_DIM + 1], Kokkos::LayoutRight> & values;
    uint32_t row, cell;
    cut::Vec xc;

    KOKKOS_INLINE_FUNCTION double value(const uint32_t k, const int d) const { return values(row, k, d); }

    KOKKOS_INLINE_FUNCTION double carrier(const uint32_t k, const cut::Vec & x) const {
        double l = values(row, k, 0);
        for (int d = 0; d < N_DIM; d++) l += values(row, k, 1 + d) * (x.x[d] - xc.x[d]);
        return l;
    }

    KOKKOS_INLINE_FUNCTION double distance(const cut::ClipOp & op, const cut::Vec & x) const {
        return region::distance(g.shapes.data() + op.a, op.b, g.vertices.data(), NoImplicit{}, x.x);
    }

    KOKKOS_INLINE_FUNCTION bool leaf_inside(const cut::ClipOp & op, const cut::Vec & x) const {
        if (op.kind == cut::ClipOp::SHAPES) return distance(op, x) < 0.0;
        if (op.kind == cut::ClipOp::CONDITION) return carrier(op.a, x) < 0.0;
        return g.whole_cells(cell, op.a) > 0.5;
    }

    KOKKOS_INLINE_FUNCTION double clip(const uint32_t j, const cut::Vec & x) const {
        const cut::Clip & c = g.clips(j);
        const cut::ClipOp & first = g.ops(c.first_op);
        if (c.kind == cut::Clip::DISTANCE) return c.sign * distance(first, x);
        if (c.kind == cut::Clip::LEVEL) return c.sign * carrier(first.a, x);
        constexpr int DEPTH = 32;
        bool stack[DEPTH] = {};
        int top = -1;
        for (uint32_t q = c.first_op; q < c.first_op + c.n_ops; q++) {
            const cut::ClipOp & op = g.ops(q);
            if (op.kind == cut::ClipOp::UNION || op.kind == cut::ClipOp::INTERSECTION || op.kind == cut::ClipOp::DIFFERENCE) {
                top--;
                const bool a = stack[top], b = stack[top + 1];
                stack[top] = op.kind == cut::ClipOp::UNION ? a || b : op.kind == cut::ClipOp::INTERSECTION ? a && b : a && !b;
            } else if (top + 1 < DEPTH) {
                stack[++top] = leaf_inside(op, x);
            }
        }
        return c.sign * (stack[0] ? -1.0 : 1.0);
    }
};

/** @brief piece_cut of piece p in the crossed cell of row i, emitting into emit(x, w, n). */
template <typename Emit>
KOKKOS_INLINE_FUNCTION uint32_t cut_row(const LevelCut::Geometry & g, const uint32_t p, const uint32_t i, const uint32_t c,
                                        const Kokkos::View<double **[N_DIM + 1], Kokkos::LayoutRight> & values,
                                        const Emit & emit, bool & ok) {
    cut::Vec v[cut::MAX_CELL_NODES], xc;
    const uint32_t first = g.offsets_nodes(c), n = g.offsets_nodes(c + 1) - first;
    for (uint32_t j = 0; j < n; j++) {
        for (int d = 0; d < 3; d++) v[j].x[d] = g.node_coords(g.nodes(first + j), d);
    }
    for (int d = 0; d < N_DIM; d++) xc.x[d] = double(g.cell_coords(c, d));
    const CellLevels levels{g, values, i, c, xc};
    return cut::piece_cut(v, n, xc, g.pieces(p), levels, emit, ok);
}

} // namespace

void LevelCut::select() const {
    const auto cells_ = m_crossed->cells();
    const auto count_ = m_crossed->count();
    const auto values_ = m_crossed->values();
    const Geometry g = m_geometry;
    const auto rows = row_offsets;
    const auto failed = m_failed;
    const auto out_cells = m_cells;
    const auto out_points = m_points;
    const auto out_normals = m_normals;
    const auto out_weights = m_weights;
    const auto total_ = m_total;
    const uint32_t n_slots = static_cast<uint32_t>(rows.extent(0)) - 1, cap = capacity();
    const uint32_t n_pieces = static_cast<uint32_t>(g.pieces.extent(0));
    const uint32_t n_rows = n_pieces > 0 ? n_slots / n_pieces : 0;
    gated::parallel_for("region_cut_reset", 1, KOKKOS_LAMBDA(const int) { failed() = 0; });
    // Piece by piece, then cell by cell, as region_mesh.cpp's Builder emits them
    gated::parallel_for("region_cut_count", n_slots, KOKKOS_LAMBDA(const uint32_t s) {
        const uint32_t p = s / n_rows, i = s % n_rows;
        const auto none = [](const cut::Vec &, double, const cut::Vec &) {};
        bool ok = true;
        rows(s) = i < count_() ? cut_row(g, p, i, cells_(i), values_, none, ok) : 0;
        if (!ok) Kokkos::atomic_store(&failed(), uint32_t(1));
    });
    gated::parallel_scan("region_cut_offsets", n_slots + 1, KOKKOS_LAMBDA(const uint32_t s, uint32_t & sum, const bool final) {
        const uint32_t n = s < n_slots ? rows(s) : 0;
        if (final) rows(s) = sum;
        sum += n;
    });
    gated::parallel_for("region_cut_points", n_slots + 1, KOKKOS_LAMBDA(const uint32_t s) {
        if (s == n_slots) {
            total_() = failed() ? cap + 1 : rows(n_slots);
            return;
        }
        const uint32_t p = s / n_rows, i = s % n_rows;
        if (i >= count_() || failed() || rows(n_slots) > cap) return;
        uint32_t at = rows(s);
        const uint32_t c = cells_(i);
        bool ok = true;
        cut_row(g, p, i, c, values_,
                [&](const cut::Vec & x, const double w, const cut::Vec & n) {
                    out_cells(at) = c;
                    for (int d = 0; d < 3; d++) {
                        out_points(at, d) = x.x[d];
                        out_normals(at, d) = n.x[d];
                    }
                    out_weights(at) = w;
                    at++;
                },
                ok);
    });
}

void LevelCut::cell_weights(const Kokkos::View<double *> & weights, const Kokkos::View<uint32_t *> & points) const {
    const auto count_ = m_crossed->count();
    const auto rows = row_offsets;
    const auto w = m_weights;
    const auto total_ = m_total;
    const uint32_t n_slots = static_cast<uint32_t>(rows.extent(0)) - 1, cap = capacity();
    const uint32_t n_pieces = static_cast<uint32_t>(m_geometry.pieces.extent(0));
    const uint32_t n_rows = n_pieces > 0 ? n_slots / n_pieces : 0;
    gated::parallel_for("region_cut_cell_weights", n_rows, KOKKOS_LAMBDA(const uint32_t i) {
        // A cut that outgrew its capacity kept no points
        if (i >= count_() || total_() > cap) return;
        double sum = 0.0;
        uint32_t n = 0;
        for (uint32_t p = 0; p < n_pieces; p++) {
            const uint32_t s = p * n_rows + i;
            for (uint32_t at = rows(s); at < rows(s + 1); at++) sum += w(at);
            n += rows(s + 1) - rows(s);
        }
        weights(i) = sum;
        points(i) = n;
    });
}

void LevelCut::cell_sums(const Kokkos::View<const rtype **, Kokkos::LayoutRight> & values,
                         const Kokkos::View<double *> & weights, const Kokkos::View<double **, Kokkos::LayoutRight> & sums,
                         const Kokkos::View<uint32_t *> & points) const {
    const auto count_ = m_crossed->count();
    const auto rows = row_offsets;
    const auto w = m_weights;
    const auto total_ = m_total;
    const uint32_t n_slots = static_cast<uint32_t>(rows.extent(0)) - 1, cap = capacity();
    const uint32_t n_pieces = static_cast<uint32_t>(m_geometry.pieces.extent(0));
    const uint32_t n_rows = n_pieces > 0 ? n_slots / n_pieces : 0;
    const uint32_t n_cols = static_cast<uint32_t>(sums.extent(1));
    gated::parallel_for("region_cut_cell_sums", n_rows, KOKKOS_LAMBDA(const uint32_t i) {
        if (i >= count_() || total_() > cap) return;
        int64_t acc[EXACT_SUMS_WIDTH] = {};
        uint32_t n = 0;
        for (uint32_t p = 0; p < n_pieces; p++) {
            const uint32_t s = p * n_rows + i;
            for (uint32_t at = rows(s); at < rows(s + 1); at++) exact_sums_add(acc, w(at));
            n += rows(s + 1) - rows(s);
        }
        weights(i) = exact_sums_total(acc);
        points(i) = n;
        for (uint32_t v = 0; v < n_cols; v++) {
            for (int64_t & a : acc) a = 0;
            for (uint32_t p = 0; p < n_pieces; p++) {
                const uint32_t s = p * n_rows + i;
                for (uint32_t at = rows(s); at < rows(s + 1); at++) {
                    exact_sums_add(acc, rounded_product(w(at), static_cast<double>(values(at, v))));
                }
            }
            sums(i, v) = exact_sums_total(acc);
        }
    });
}

MovingFractions::MovingFractions(const Mesh & mesh, const Region & region,
                                 std::shared_ptr<const SolutionLevels> levels) :
    MovingFractions(mesh, region, region.root(), std::move(levels)) {}

MovingFractions::MovingFractions(const Mesh & mesh, const Region & region, const uint32_t filled,
                                 std::shared_ptr<const SolutionLevels> levels) :
    n_cells(mesh.n_cells), bounded(region.bounded()), axisymmetric(mesh.axisymmetric), m_levels(std::move(levels)) {
    if (region.dimension() != N_DIM) throw std::logic_error("MovingFractions: the region is not filled.");
    mesh.require_no_polyhedra("A moving region of cells");
    if (region.solution() && !m_levels) throw std::logic_error("MovingFractions: the region's conditions need levels.");
    Kokkos::View<Node *> d_nodes("region_moving_nodes", region.nodes().size());
    Kokkos::deep_copy(d_nodes, Kokkos::View<const Node *, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(
                                   region.nodes().data(), region.nodes().size()));
    nodes = d_nodes;
    vertices = upload(region.vertices(), "region_moving_vertices");
    std::vector<const kexpr::Program *> implicit, of_t;
    for (const auto & program : region.programs()) implicit.push_back(&program);
    for (const auto & program : region.times()) of_t.push_back(&program);
    programs = kexpr::ProgramTable<>(implicit);
    implicit_shapes = !implicit.empty();
    times = kexpr::ProgramTable<>(of_t);
    motions = upload(region.motions(), "region_motions");
    steps = upload(region.steps(), "region_steps");

    // The filled parts, in postfix order: shapes sampled here, parts of the mesh fixed
    std::vector<Leaf> h_leaves;
    std::vector<Op> h_ops;
    std::vector<std::vector<double>> columns;
    auto walk = [&](auto && self, const uint32_t i) -> void {
        const Filled & f = region.filled()[i];
        if (f.kind == Filled::Kind::SHAPES) {
            h_ops.push_back({Op::Kind::SHAPES, static_cast<uint32_t>(h_leaves.size())});
            h_leaves.push_back({f.first, f.count, i == region.root() ? region.edge() : 0.0});
            const sampler::Planes planes{region.nodes().data() + f.first, f.count, region.vertices().data()};
            const sampler::Shape<NoImplicit> shape{{}, h_leaves.back().edge, bounded};
            clipping = clipping || sampler::clips(shape, planes);
            return;
        }
        if (f.kind == Filled::Kind::CONDITION) {
            h_ops.push_back({Op::Kind::CONDITION, f.first});
            return;
        }
        if (f.cells) {
            h_ops.push_back({Op::Kind::CELLS, static_cast<uint32_t>(columns.size())});
            columns.push_back(cell_fractions(mesh, region, i));
            return;
        }
        const Op::Kind kind = f.kind == Filled::Kind::UNION          ? Op::Kind::UNION
                              : f.kind == Filled::Kind::INTERSECTION ? Op::Kind::INTERSECTION
                                                                     : Op::Kind::DIFFERENCE;
        for (size_t k = 0; k < f.parts.size(); k++) {
            self(self, f.parts[k]);
            if (k >= 1) h_ops.push_back({kind, 0});
        }
    };
    walk(walk, filled);
    leaves = upload(h_leaves, "region_moving_leaves");
    for (const Leaf & leaf : h_leaves) (axisymmetric || leaf.edge > 0.0 ? smooth_leaves : sharp_leaves) = true;
    ops = upload(h_ops, "region_moving_ops");
    Kokkos::View<double **, Kokkos::LayoutLeft> d_fixed("region_moving_fixed", n_cells, columns.size());
    auto h_fixed = Kokkos::create_mirror_view(d_fixed);
    for (size_t k = 0; k < columns.size(); k++) {
        for (uint32_t c = 0; c < n_cells; c++) h_fixed(c, k) = columns[k][c];
    }
    Kokkos::deep_copy(d_fixed, h_fixed);
    fixed = d_fixed;

    // A sphere around each cell, its curved faces included, and the curved cells' faces
    const curved::Geometry * geometry = mesh.curved_geometry.get();
    Kokkos::View<double *[4]> d_spheres("region_moving_spheres", n_cells);
    auto h_spheres = Kokkos::create_mirror_view(d_spheres);
    std::vector<int32_t> h_curved(n_cells, -1);
    std::vector<uint32_t> h_offsets = {0};
    std::vector<CurvedFace> h_faces;
    std::vector<std::array<double, 3>> h_coefficients;
    for (uint32_t c = 0; c < n_cells; c++) {
        const uint32_t n = mesh.h_n_nodes_of_cell(c);
        std::array<double, 3> o = {0.0, 0.0, 0.0};
        for (uint32_t k = 0; k < n; k++) {
            for (size_t i = 0; i < N_DIM; i++) o[i] += double(mesh.h_node_coords(mesh.h_node_of_cell(c, k), i));
        }
        for (double & v : o) v /= static_cast<double>(n);
        std::array<double, 3> center = o;
        double radius = 0.0;
        const bool is_curved = geometry && geometry->cell_is_curved(c);
        if (is_curved) {
            curved::Vec3 lo, hi;
            geometry->bounds(c, lo, hi);
            for (size_t i = 0; i < 3; i++) center[i] = 0.5 * (lo[i] + hi[i]);
            for (size_t i = 0; i < N_DIM; i++) radius += 0.25 * (hi[i] - lo[i]) * (hi[i] - lo[i]);
            radius = std::sqrt(radius);
        } else {
            for (uint32_t k = 0; k < n; k++) {
                double r = 0.0;
                for (size_t i = 0; i < N_DIM; i++) {
                    const double d = double(mesh.h_node_coords(mesh.h_node_of_cell(c, k), i)) - center[i];
                    r += d * d;
                }
                radius = std::max(radius, std::sqrt(r));
            }
        }
        for (size_t i = 0; i < 3; i++) h_spheres(c, i) = center[i];
        h_spheres(c, 3) = radius * (1.0 + 1e-12);
        if (!is_curved) continue;
        h_curved[c] = static_cast<int32_t>(h_offsets.size() - 1);
        for (uint32_t k = 0; k < mesh.h_n_faces_of_cell(c); k++) {
            const uint32_t f = mesh.h_face_of_cell(c, k);
            CurvedFace face;
            std::array<double, 2> lo, hi;
            geometry->box_of(f, lo, hi);
            for (size_t j = 0; j < 2; j++) {
                face.lo[j] = lo[j];
                face.hi[j] = hi[j];
            }
            std::copy(o.begin(), o.end(), face.o);
            face.sign = mesh.h_cells_of_face(f, 0) == static_cast<int32_t>(c) ? 1.0 : -1.0;
            face.first = static_cast<uint32_t>(h_coefficients.size());
            // The face's map in the cell's frame at the Chebyshev points, and its coefficients
            double nodes_s[N_COEFFICIENTS];
            for (int a = 0; a < N_COEFFICIENTS; a++) nodes_s[a] = std::cos(PI_ * (a + 0.5) / N_COEFFICIENTS);
            std::vector<std::array<double, 3>> values(FACE_COEFFICIENTS);
            for (int a = 0; a < N_COEFFICIENTS; a++) {
                for (int b = 0; b < (N_DIM == 2 ? 1 : N_COEFFICIENTS); b++) {
                    double p[2] = {0.5 * (lo[0] + hi[0]) + 0.5 * (hi[0] - lo[0]) * nodes_s[a],
                                   0.5 * (lo[1] + hi[1]) + 0.5 * (hi[1] - lo[1]) * nodes_s[b]};
                    double xi[2] = {0.0, 0.0};
                    geometry->face_coordinates(f, p, xi);
                    curved::Vec3 x, dx[3];
                    geometry->cone_eval(c, k, xi, 1.0, x, dx);
                    values[static_cast<size_t>(a * (N_DIM == 2 ? 1 : N_COEFFICIENTS) + b)] = {x[0], x[1], x[2]};
                }
            }
            for (int n_ = 0; n_ < N_COEFFICIENTS; n_++) {
                for (int m = 0; m < (N_DIM == 2 ? 1 : N_COEFFICIENTS); m++) {
                    std::array<double, 3> sum = {0.0, 0.0, 0.0};
                    for (int a = 0; a < N_COEFFICIENTS; a++) {
                        for (int b = 0; b < (N_DIM == 2 ? 1 : N_COEFFICIENTS); b++) {
                            double w = std::cos(n_ * PI_ * (a + 0.5) / N_COEFFICIENTS);
                            if (N_DIM == 3) w *= std::cos(m * PI_ * (b + 0.5) / N_COEFFICIENTS);
                            const auto & v = values[static_cast<size_t>(a * (N_DIM == 2 ? 1 : N_COEFFICIENTS) + b)];
                            for (size_t i = 0; i < 3; i++) sum[i] += w * v[i];
                        }
                    }
                    double scale = (n_ == 0 ? 1.0 : 2.0) / N_COEFFICIENTS;
                    if (N_DIM == 3) scale *= (m == 0 ? 1.0 : 2.0) / N_COEFFICIENTS;
                    for (double & v : sum) v *= scale;
                    h_coefficients.push_back(sum);
                }
            }
            h_faces.push_back(face);
        }
        h_offsets.push_back(static_cast<uint32_t>(h_faces.size()));
    }
    Kokkos::deep_copy(d_spheres, h_spheres);
    spheres = d_spheres;
    curved = upload(h_curved, "region_moving_curved");
    curved_offsets = upload(h_offsets, "region_moving_curved_offsets");
    curved_faces = upload(h_faces, "region_moving_curved_faces");
    Kokkos::View<double *[3]> d_coefficients("region_moving_coefficients", h_coefficients.size());
    auto h_c = Kokkos::create_mirror_view(d_coefficients);
    for (size_t k = 0; k < h_coefficients.size(); k++) {
        for (size_t i = 0; i < 3; i++) h_c(k, i) = h_coefficients[k][i];
    }
    Kokkos::deep_copy(d_coefficients, h_c);
    coefficients = d_coefficients;
    // Its own: the mesh drops its device node lists after setup
    using DeviceMemory = Kokkos::DefaultExecutionSpace::memory_space;
    node_coords = Kokkos::create_mirror_view_and_copy(DeviceMemory(), mesh.h_node_coords);
    nodes_of_cell = Kokkos::create_mirror_view_and_copy(DeviceMemory(), mesh.h_nodes_of_cell);
    offsets_nodes_of_cell = Kokkos::create_mirror_view_and_copy(DeviceMemory(), mesh.h_offsets_nodes_of_cell);
    host_time = Kokkos::View<rtype>("region_moving_time");
    placed = Kokkos::View<rtype>("region_moving_placed");
    Kokkos::deep_copy(placed, std::numeric_limits<rtype>::quiet_NaN());
    current = Kokkos::View<uint8_t>("region_moving_current");
    m_fractions = Kokkos::View<double *>("region_moving_fractions", n_cells);
    shapes = Kokkos::View<double **, Kokkos::LayoutLeft>("region_moving_shapes", n_cells, h_leaves.size());
}

void MovingFractions::update(const Kokkos::View<const rtype> & time) const {
    Kokkos::View<const double **[N_DIM + 1]> level;
    Kokkos::View<const rtype *[N_DIM]> centroid;
    if (m_levels) {
        m_levels->update(time);
        level = m_levels->levels();
        centroid = m_levels->centroids();
    } else {
        const Kokkos::View<rtype> last = placed;
        const Kokkos::View<uint8_t> now = current;
        gated::parallel_for("region_moving_current", 1, KOKKOS_LAMBDA(const int) {
            now() = time() == last() ? 1 : 0;
            last() = time();
        });
    }
    const Kokkos::View<const uint8_t> skip = current;
    const Kokkos::View<Node *> n = nodes;
    const Kokkos::View<const Motion *> m = motions;
    const Kokkos::View<const Step *> s = steps;
    const kexpr::ProgramTable<> of_t = times;
    if (m.extent(0) > 0) {
        gated::parallel_for("region_motion", m.extent(0), KOKKOS_LAMBDA(const uint32_t k) {
            if (skip()) return;
            const double t = static_cast<double>(time());
            auto value = [&](const uint32_t p) { return of_t(p, kexpr::ArrayVariables{&t}); };
            move(m(k), s.data(), value, n(m(k).node));
        });
    }
    const Kokkos::View<const Op *> o = ops;
    const auto columns = fixed;
    const auto coords = node_coords;
    const auto cell_nodes = nodes_of_cell;
    const auto cell_offsets = offsets_nodes_of_cell;
    const auto sampled = shapes;
    const bool axi = axisymmetric;
    if (leaves.extent(0) > 0) {
        auto sample = [&](auto kernel) {
            kernel.nodes = n;
            kernel.vertices = vertices;
            kernel.implicit = programs;
            kernel.leaves = leaves;
            kernel.spheres = spheres;
            kernel.curved = curved;
            kernel.curved_offsets = curved_offsets;
            kernel.faces = curved_faces;
            kernel.coefficients = coefficients;
            kernel.coords = coords;
            kernel.cell_nodes = cell_nodes;
            kernel.cell_offsets = cell_offsets;
            kernel.sampled = sampled;
            kernel.time = time;
            kernel.current = skip;
            kernel.bounded = bounded;
            kernel.axisymmetric = axisymmetric;
            launch(kernel, n_cells);
        };
        const bool has_curved = curved_faces.extent(0) > 0;
        if (implicit_shapes) {
            if (sharp_leaves) sample(ShapeSampler<false, true, false>{});
            if (smooth_leaves) sample(ShapeSampler<false, true, true>{});
            if (has_curved) sample(ShapeSampler<true, true>{});
        } else {
            if (clipping) {
                if (sharp_leaves) sample(ShapeSampler<false, false, false, true>{});
                if (smooth_leaves) sample(ShapeSampler<false, false, true, true>{});
            } else {
                if (sharp_leaves) sample(ShapeSampler<false, false, false>{});
                if (smooth_leaves) sample(ShapeSampler<false, false, true>{});
            }
            if (has_curved) sample(ShapeSampler<true, false>{});
        }
    }
    const Kokkos::View<double *> out = m_fractions;
    gated::parallel_for("region_moving_fractions", n_cells, KOKKOS_LAMBDA(const uint32_t c) {
        if (skip()) return;
        double stack[MAX_STACK];
        int top = -1;
        for (uint32_t i = 0; i < o.extent(0); i++) {
            const Op op = o(i);
            switch (op.kind) {
                case Op::Kind::SHAPES:
                    stack[++top] = sampled(c, op.index);
                    break;
                case Op::Kind::CELLS:
                    stack[++top] = columns(c, op.index);
                    break;
                case Op::Kind::CONDITION: {
                    // Exact for the cell's linear level, on its straight simplices
                    double x0[N_DIM], g0 = level(c, op.index, 0), grad[N_DIM];
                    for (int d = 0; d < N_DIM; d++) {
                        x0[d] = static_cast<double>(centroid(c, d));
                        grad[d] = level(c, op.index, 1 + d);
                    }
                    const uint32_t first = cell_offsets(c);
                    auto node = [&](const uint32_t k, double * x) {
                        const uint32_t q = cell_nodes(first + k);
                        for (int d = 0; d < 3; d++) x[d] = d < N_DIM ? static_cast<double>(coords(q, d)) : 0.0;
                    };
                    double inside = 0.0, total = 0.0;
                    sampler::straight_simplices(cell_offsets(c + 1) - first, node,
                                                [&](const double s_[4][3], const double measure) {
                        double g[4] = {0.0, 0.0, 0.0, 0.0};
                        for (int k = 0; k <= N_DIM; k++) {
                            g[k] = g0;
                            for (int d = 0; d < N_DIM; d++) g[k] += grad[d] * (s_[k][d] - x0[d]);
                        }
                        sampler::linear_simplex(s_, g, measure, axi, inside, total);
                    });
                    stack[++top] = total > 0.0 ? region::detail::clamp(inside / total, 0.0, 1.0) : 0.0;
                    break;
                }
                case Op::Kind::UNION:
                    top--;
                    stack[top] = region::detail::max(stack[top], stack[top + 1]);
                    break;
                case Op::Kind::INTERSECTION:
                    top--;
                    stack[top] *= stack[top + 1];
                    break;
                case Op::Kind::DIFFERENCE:
                    top--;
                    stack[top] *= 1.0 - stack[top + 1];
                    break;
            }
        }
        out(c) = stack[0];
    });
}

void MovingFractions::update(const double t) const {
    Kokkos::deep_copy(host_time, static_cast<rtype>(t));
    update(Kokkos::View<const rtype>(host_time));
}

} // namespace region
