/**
 * @file viscous_order_test.cpp
 * @brief Order of accuracy of the viscous operator on a manufactured state:
 *        the viscous residual at the exact cell averages against the exact
 *        cell averages of the divergence of the viscous flux.
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include <gtest/gtest.h>
#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "data_paths.h"
#include "mpi_compare.h"
#include "solver.h"
#include "test_fixtures.h"
#include "teno.h"
#include "thermo.h"
#include "transport.h"
#include "verification.h"
#include "viscous_flux.h"

namespace {

constexpr double PI = 3.14159265358979323846;
constexpr double MU = 0.01, PR = 0.72, GAMMA = 1.4;  // R = 1

/** @brief A value and its gradient. */
struct Dual {
    double v = 0.0;
    std::array<double, N_DIM> d{};
};
Dual operator+(Dual a, const Dual & b) {
    a.v += b.v;
    for (size_t i = 0; i < N_DIM; i++) a.d[i] += b.d[i];
    return a;
}
Dual operator*(const Dual & a, const Dual & b) {
    Dual r;
    r.v = a.v * b.v;
    for (size_t i = 0; i < N_DIM; i++) r.d[i] = a.d[i] * b.v + a.v * b.d[i];
    return r;
}
Dual operator/(const Dual & a, const Dual & b) {
    Dual r;
    r.v = a.v / b.v;
    for (size_t i = 0; i < N_DIM; i++) r.d[i] = (a.d[i] * b.v - a.v * b.d[i]) / (b.v * b.v);
    return r;
}
Dual operator*(double c, Dual a) {
    a.v *= c;
    for (size_t i = 0; i < N_DIM; i++) a.d[i] *= c;
    return a;
}
Dual operator+(double c, Dual a) {
    a.v += c;
    return a;
}
Dual sin(const Dual & a) {
    Dual r;
    r.v = std::sin(a.v);
    for (size_t i = 0; i < N_DIM; i++) r.d[i] = std::cos(a.v) * a.d[i];
    return r;
}
Dual cos(const Dual & a) {
    Dual r;
    r.v = std::cos(a.v);
    for (size_t i = 0; i < N_DIM; i++) r.d[i] = -std::sin(a.v) * a.d[i];
    return r;
}

// The manufactured state, as expressions and as code; z terms in 3D only
const char * Z = N_DIM == 3 ? "z" : "0";
std::string expr(const std::string & s) {
    std::string out;
    for (const char c : s) out += c == 'z' ? std::string("(") + Z + ")" : std::string(1, c);
    return out;
}
const std::string RHO = "1 + 0.02 * sin(2 * pi * x) * cos(2 * pi * (y + z))";
const std::string U[3] = {"0.3 * sin(2 * pi * y) + 0.1 * cos(2 * pi * (x + y - z))",
                          "0.2 * cos(2 * pi * x) * sin(2 * pi * (y + z))",
                          "0.15 * sin(2 * pi * (x - z)) + 0.1 * cos(2 * pi * y)"};
const std::string P = "1 + 0.1 * cos(2 * pi * x) * cos(2 * pi * (y - z))";

/** @brief A manufactured state: u and T (R = 1) with their gradients at x. */
using ExactState = void (*)(const double * x, Dual * u, Dual & T);

/** @brief u and T (R = 1) with their gradients at x. */
void exact(const double * x, Dual * u, Dual & T) {
    Dual X[3];
    for (size_t i = 0; i < 3; i++) {
        X[i].v = i < N_DIM ? x[i] : 0.0;
        if (i < N_DIM) X[i].d[i] = 1.0;
    }
    const double k = 2.0 * PI;
    const Dual rho = 1.0 + 0.02 * sin(k * X[0]) * cos(k * (X[1] + X[2]));
    const Dual uu[3] = {0.3 * sin(k * X[1]) + 0.1 * cos(k * (X[0] + X[1] + (-1.0) * X[2])),
                        0.2 * cos(k * X[0]) * sin(k * (X[1] + X[2])),
                        0.15 * sin(k * (X[0] + (-1.0) * X[2])) + 0.1 * cos(k * X[1])};
    const Dual p = 1.0 + 0.1 * cos(k * X[0]) * cos(k * (X[1] + (-1.0) * X[2]));
    for (size_t i = 0; i < N_DIM; i++) u[i] = uu[i];
    T = p / rho;
}

/** @brief X = (x, y, z) as duals, z = 0 in 2D. */
void coordinates(const double * x, Dual * X) {
    for (size_t i = 0; i < 3; i++) {
        X[i].v = i < N_DIM ? x[i] : 0.0;
        if (i < N_DIM) X[i].d[i] = 1.0;
    }
}

/**
 * @brief A state between walls at y = 0 (isothermal, T = 1, at rest) and y = 1 (adiabatic, moving at u_x =
 *        0.1), periodic along x and z, with nonzero second normal derivatives of u and T at both walls: the
 *        odd reflection of TENO's mirror images is not smooth there.
 */
void exact_walls(const double * x, Dual * u, Dual & T) {
    Dual X[3];
    coordinates(x, X);
    const double k = 2.0 * PI;
    const Dual y = X[1], b = y * (1.0 + (-1.0) * y);  // y (1 - y)
    const Dual uu[3] = {0.1 * y + 0.3 * b * (1.0 + 0.2 * cos(k * (X[0] + X[2]))), 0.1 * b * b * sin(k * X[0]),
                        0.2 * b * sin(k * X[2])};
    for (size_t i = 0; i < N_DIM; i++) u[i] = uu[i];
    T = 1.0 + 0.1 * (y + (-0.5) * y * y) * (1.0 + 0.3 * sin(k * X[0]));
}

/** @brief A state symmetric about y = 0 (a symmetry plane) with an isothermal wall at rest at y = 1 (T = 1). */
void exact_symmetry(const double * x, Dual * u, Dual & T) {
    Dual X[3];
    coordinates(x, X);
    const double k = 2.0 * PI;
    const Dual b = 1.0 + (-1.0) * X[1] * X[1];  // 1 - y^2
    const Dual uu[3] = {0.3 * b * (1.0 + 0.2 * cos(k * (X[0] + X[2]))), 0.1 * X[1] * b * b * sin(k * X[0]),
                        0.2 * b * sin(k * X[2])};
    for (size_t i = 0; i < N_DIM; i++) u[i] = uu[i];
    T = 1.0 + 0.1 * b * (1.0 + 0.3 * sin(k * X[0]));
}

/** @brief A case of wall_residual_error: its boundaries at y = 0 and 1, and its exact state. */
struct WallCase {
    std::string boundaries;
    std::string u[3], T;
    ExactState state;
};

const WallCase WALLS = {"[[boundaries]]\nname = \"bottom\"\ntype = \"wall_isothermal\"\nT = 1.0\n"
                        "[[boundaries]]\nname = \"top\"\ntype = \"wall_adiabatic\"\nu = [0.1, 0.0" +
                            std::string(N_DIM == 3 ? ", 0.0" : "") + "]\n",
                        {"0.1 * y + 0.3 * y * (1 - y) * (1 + 0.2 * cos(2 * pi * (x + z)))",
                         "0.1 * (y * (1 - y))^2 * sin(2 * pi * x)", "0.2 * y * (1 - y) * sin(2 * pi * z)"},
                        "1 + 0.1 * (y - 0.5 * y^2) * (1 + 0.3 * sin(2 * pi * x))",
                        exact_walls};
const WallCase SYMMETRY = {"[[boundaries]]\nname = \"bottom\"\ntype = \"symmetry\"\n"
                           "[[boundaries]]\nname = \"top\"\ntype = \"wall_isothermal\"\nT = 1.0\n",
                           {"0.3 * (1 - y^2) * (1 + 0.2 * cos(2 * pi * (x + z)))",
                            "0.1 * y * (1 - y^2)^2 * sin(2 * pi * x)", "0.2 * (1 - y^2) * sin(2 * pi * z)"},
                           "1 + 0.1 * (1 - y^2) * (1 + 0.3 * sin(2 * pi * x))",
                           exact_symmetry};
const std::string RHO_WALLS = "1 + 0.05 * sin(2 * pi * x) * cos(pi * y)";

/** @brief Viscous flux (momentum, energy) through a surface of unit normal n at x. */
std::array<double, N_CONSERVATIVE> exact_flux(const double * x, const double * n, ExactState state = exact) {
    Dual u[N_DIM], T;
    state(x, u, T);
    const double kappa = MU * GAMMA / (GAMMA - 1.0) / PR;
    double div = 0.0;
    for (size_t i = 0; i < N_DIM; i++) div += u[i].d[i];
    std::array<double, N_CONSERVATIVE> F{};
    for (size_t i = 0; i < N_DIM; i++) {
        double t = 0.0;
        for (size_t j = 0; j < N_DIM; j++) t += MU * (u[i].d[j] + u[j].d[i] - (i == j ? 2.0 / 3.0 * div : 0.0)) * n[j];
        F[1 + i] = t;
        F[N_DIM + 1] += u[i].v * t + kappa * T.d[i] * n[i];
    }
    return F;
}

const double GX[6] = {-0.9324695142031521, -0.6612093864662645, -0.2386191860831969,
                      0.2386191860831969, 0.6612093864662645, 0.9324695142031521};
const double GW[6] = {0.1713244923791704, 0.3607615730481386, 0.4679139345726910,
                      0.4679139345726910, 0.3607615730481386, 0.1713244923791704};

/** @brief int flux(x, n) over face f of the mesh, n out of cell c. */
template <typename Flux>
std::array<double, N_CONSERVATIVE> face_integral_of(const Mesh & m, uint32_t f, uint32_t c, const Flux & flux) {
    double n[N_DIM];
    const double sign = m.h_cells_of_face(f, 0) == int32_t(c) ? 1.0 : -1.0;
    double norm = 0.0;
    for (size_t i = 0; i < N_DIM; i++) norm += double(m.h_face_normals(f, i)) * double(m.h_face_normals(f, i));
    for (size_t i = 0; i < N_DIM; i++) n[i] = sign * double(m.h_face_normals(f, i)) / std::sqrt(norm);
    // Face nodes, moved next to cell c across a periodic seam: its centroid lies on c's side
    const uint32_t k0 = m.h_offsets_nodes_of_face(f), k1 = m.h_offsets_nodes_of_face(f + 1);
    std::vector<std::array<double, 3>> nodes;
    double center[N_DIM] = {};
    for (uint32_t k = k0; k < k1; k++) {
        std::array<double, 3> p{};
        for (size_t i = 0; i < N_DIM; i++) p[i] = double(m.h_node_coords(m.h_nodes_of_face(k), i));
        nodes.push_back(p);
    }
    for (size_t i = 0; i < N_DIM; i++) {
        for (const auto & p : nodes) center[i] += p[i] / double(nodes.size());
    }
    for (size_t i = 0; i < N_DIM; i++) {
        const double offset = std::round(double(m.h_cell_coords(c, i)) - center[i]);  // unit box
        for (auto & p : nodes) p[i] += offset;
    }
    std::array<double, N_CONSERVATIVE> sum{};
    auto add = [&](const double * x, double w) {
        const auto F = flux(x, n);
        for (size_t v = 0; v < N_CONSERVATIVE; v++) sum[v] += w * F[v];
    };
    if constexpr (N_DIM == 2) {
        const double L = std::hypot(nodes[1][0] - nodes[0][0], nodes[1][1] - nodes[0][1]);
        for (size_t q = 0; q < 6; q++) {
            const double t = 0.5 * (GX[q] + 1.0);
            const double x[2] = {nodes[0][0] + t * (nodes[1][0] - nodes[0][0]), nodes[0][1] + t * (nodes[1][1] - nodes[0][1])};
            add(x, 0.5 * L * GW[q]);
        }
    } else {
        // Fan of triangles from node 0, each by a collapsed 6 x 6 Gauss rule
        for (size_t k = 1; k + 1 < nodes.size(); k++) {
            const auto &a = nodes[0], &b = nodes[k], &c2 = nodes[k + 1];
            double e1[3], e2[3];
            for (size_t i = 0; i < 3; i++) {
                e1[i] = b[i] - a[i];
                e2[i] = c2[i] - a[i];
            }
            const double cr[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};
            const double area2 = std::sqrt(cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]);
            for (size_t i = 0; i < 6; i++) {
                for (size_t j = 0; j < 6; j++) {
                    const double s = 0.5 * (GX[i] + 1.0), t = 0.5 * (GX[j] + 1.0);
                    const double r1 = s * (1.0 - t), r2 = s * t;
                    double x[3];
                    for (size_t d = 0; d < 3; d++) x[d] = a[d] + r1 * e1[d] + r2 * e2[d];
                    add(x, area2 * 0.25 * GW[i] * GW[j] * s);
                }
            }
        }
    }
    return sum;
}

/** @brief int F . n over face f of the mesh, n out of cell c. */
std::array<double, N_CONSERVATIVE> face_integral(const Mesh & m, uint32_t f, uint32_t c, ExactState state = exact) {
    return face_integral_of(m, f, c, [&](const double * x, const double * n) { return exact_flux(x, n, state); });
}

std::string box_input(const std::string & mesh, uint32_t n, uint32_t order, const std::string & physics,
                      const std::string & gradients, const std::string & numerics = "") {
    std::ostringstream s;
    s << "[run]\nn_steps = 1\ncfl = 0.5\n[mesh]\ntype = \"" << mesh << "\"\nNx = " << n << "\nNy = " << n
      << "\nLx = 1.0\nLy = 1.0\n";
    if (N_DIM == 3) s << "Nz = " << n << "\nLz = 1.0\n";
    s << "[[periodic]]\nzones = [\"left\", \"right\"]\n[[periodic]]\nzones = [\"bottom\", \"top\"]\n";
    if (N_DIM == 3) s << "[[periodic]]\nzones = [\"back\", \"front\"]\n";
    s << "[initialize]\ntype = \"analytical\"\nn_subdivisions = " << (N_DIM == 2 ? 8 : 2) << "\nrho = \"" << expr(RHO)
      << "\"\nu = [";
    for (size_t i = 0; i < N_DIM; i++) s << (i ? ", " : "") << "\"" << expr(U[i]) << "\"";
    s << "]\np = \"" << expr(P) << "\"\n"
      << "[physics]\ntype = \"" << physics << "\"\ngamma = 1.4\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\n";
    if (physics == "navier_stokes") s << "mu = " << MU << "\nPr = " << PR << "\n";
    s << "[numerics]\nriemann_solver = \"HLLC\"\ntime_integrator = \"SSPRK3\"\n" << numerics;
    if (!gradients.empty()) s << "viscous_gradients = \"" << gradients << "\"\n";
    s << "[numerics.face_reconstruction]\ntype = \"TENO\"\norder = " << order << "\n"
      << "[output]\ncheck_interval = 1000000\n";
    return s.str();
}

std::vector<std::array<double, N_CONSERVATIVE>> rhs_of(Solver & solver) {
    const uint32_t n = solver.get_mesh()->n_cells;
    State rhs("rhs", n, 0);
    solver.calc_rhs(solver.state(), rhs, 0.0_r);
    auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), rhs.flow);
    std::vector<std::array<double, N_CONSERVATIVE>> out(n);
    for (uint32_t c = 0; c < n; c++) FOR_I_CONSERVATIVE out[c][i] = double(h(c, i));
    return out;
}

/** @brief Mean error over cells and momentum and energy of the viscous residual at the exact cell averages. */
double viscous_residual_error(const std::string & mesh, uint32_t n, uint32_t order, const std::string & gradients,
                              const std::string & numerics = "") {
    Solver viscous, inviscid;
    viscous.set_distributed(false);
    inviscid.set_distributed(false);
    viscous.init(parse_toml(box_input(mesh, n, order, "navier_stokes", gradients, numerics)));
    inviscid.init(parse_toml(box_input(mesh, n, order, "euler", "", numerics)));
    const auto a = rhs_of(viscous), b = rhs_of(inviscid);
    const Mesh & m = *viscous.get_mesh();
    double sum = 0.0;
    for (uint32_t c = 0; c < m.n_owned(); c++) {
        std::array<double, N_CONSERVATIVE> total{};
        for (uint32_t k = m.h_offsets_faces_of_cell(c); k < m.h_offsets_faces_of_cell(c + 1); k++) {
            const auto F = face_integral(m, m.h_faces_of_cell(k), c);
            for (size_t v = 0; v < N_CONSERVATIVE; v++) total[v] += F[v];
        }
        const double V = double(m.h_cell_volume(c));
        for (size_t v = 1; v < N_CONSERVATIVE; v++) sum += std::abs(a[c][v] - b[c][v] - total[v] / V);
    }
    return sum / (m.n_owned() * (N_CONSERVATIVE - 1));
}

std::string walls_input(const WallCase & w, const std::string & mesh, uint32_t n, uint32_t order, double mu,
                        const std::string & gradients) {
    std::ostringstream s;
    s.precision(17);
    s << "[run]\nn_steps = 1\ncfl = 0.5\n[mesh]\ntype = \"" << mesh << "\"\nNx = " << n << "\nNy = " << n
      << "\nLx = 1.0\nLy = 1.0\n";
    if (N_DIM == 3) s << "Nz = " << n << "\nLz = 1.0\n[[periodic]]\nzones = [\"back\", \"front\"]\n";
    s << "[[periodic]]\nzones = [\"left\", \"right\"]\n" << w.boundaries
      << "[initialize]\ntype = \"analytical\"\nn_subdivisions = " << (N_DIM == 2 ? 8 : 2) << "\nrho = \""
      << expr(RHO_WALLS) << "\"\nu = [";
    for (size_t i = 0; i < N_DIM; i++) s << (i ? ", " : "") << "\"" << expr(w.u[i]) << "\"";
    s << "]\np = \"(" << expr(RHO_WALLS) << ") * (" << expr(w.T) << ")\"\n"
      << "[physics]\ntype = \"navier_stokes\"\ngamma = 1.4\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\nmu = " << mu
      << "\nPr = " << PR << "\n[numerics]\nriemann_solver = \"HLLC\"\ntime_integrator = \"SSPRK3\"\n";
    if (!gradients.empty()) s << "viscous_gradients = \"" << gradients << "\"\n";
    s << "[numerics.face_reconstruction]\ntype = \"TENO\"\norder = " << order << "\n"
      << "[output]\ncheck_interval = 1000000\n";
    return s.str();
}

/**
 * @brief Mean error over the cells at the boundaries of case w, and over momentum and energy, of the viscous
 *        residual at the exact cell averages: the residual at viscosity 2 MU minus that at MU, which cancels
 *        the convective terms, against the exact cell averages of the divergence of the viscous flux.
 */
double wall_residual_error(const WallCase & w, const std::string & mesh, uint32_t n, uint32_t order,
                           const std::string & gradients) {
    Solver once, twice;
    once.set_distributed(false);
    twice.set_distributed(false);
    once.init(parse_toml(walls_input(w, mesh, n, order, MU, gradients)));
    twice.init(parse_toml(walls_input(w, mesh, n, order, 2.0 * MU, gradients)));
    const auto a = rhs_of(twice), b = rhs_of(once);
    const Mesh & m = *once.get_mesh();
    double sum = 0.0;
    uint32_t n_wall = 0;
    for (uint32_t c = 0; c < m.n_owned(); c++) {
        std::array<double, N_CONSERVATIVE> total{};
        bool wall = false;
        for (uint32_t k = m.h_offsets_faces_of_cell(c); k < m.h_offsets_faces_of_cell(c + 1); k++) {
            const uint32_t f = m.h_faces_of_cell(k);
            wall = wall || m.h_cells_of_face(f, 1) < 0;
            const auto F = face_integral(m, f, c, w.state);
            for (size_t v = 0; v < N_CONSERVATIVE; v++) total[v] += F[v];
        }
        if (!wall) continue;
        n_wall++;
        const double V = double(m.h_cell_volume(c));
        for (size_t v = 1; v < N_CONSERVATIVE; v++) sum += std::abs(a[c][v] - b[c][v] - total[v] / V);
    }
    return sum / (n_wall * (N_CONSERVATIVE - 1));
}

/**
 * @brief Mean error of the momentum of a decaying shear wave at t = 0.025:
 *        u = A e sin(k . x) exp(-nu |k|^2 t) with k = 2 pi (1, 1), e
 *        normal to k, uniform density and pressure. The convective terms
 *        vanish and an energy source cancels the viscous heating, so the
 *        momentum's cell averages decay exactly as the mode. The source is
 *        taken at cell centers, a second-order error of size A^2 that A =
 *        0.001 keeps below TENO6's momentum error (A = 0.01 floored it near
 *        1e-9).
 */
double shear_wave_error(const std::string & mesh, uint32_t n, uint32_t order, const std::string & gradients) {
    const double A = 0.001, mu = 0.05, k2 = 8.0 * PI * PI;
    std::ostringstream s;
    s.precision(17);
    s << "[run]\nt_stop = 0.025\ncfl = 0.8\n[mesh]\ntype = \"" << mesh << "\"\nNx = " << n << "\nNy = " << n
      << "\nLx = 1.0\nLy = 1.0\n";
    if (N_DIM == 3) s << "Nz = " << std::max(4u, n / 4) << "\nLz = " << std::max(4.0, n / 4.0) / n << "\n";
    s << "[[periodic]]\nzones = [\"left\", \"right\"]\n[[periodic]]\nzones = [\"bottom\", \"top\"]\n";
    if (N_DIM == 3) s << "[[periodic]]\nzones = [\"back\", \"front\"]\n";
    std::ostringstream w;
    w.precision(17);
    w << A / std::sqrt(2.0) << " * sin(2 * pi * (x + y))";
    const std::string wave = w.str();
    s << "[initialize]\ntype = \"analytical\"\nn_subdivisions = " << (N_DIM == 2 ? 8 : 2) << "\nrho = \"1\"\nu = [\""
      << wave << "\", \"-" << wave << "\"" << (N_DIM == 3 ? ", \"0\"" : "") << "]\np = \"1\"\n"
      << "[physics]\ntype = \"navier_stokes\"\ngamma = 1.4\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\nmu = " << mu
      << "\nPr = 0.72\n"
      << "[[sources]]\nrhoE = \"-" << mu * A * A * k2 << " * cos(2 * pi * (x + y))^2 * exp(-" << 2.0 * mu * k2
      << " * t)\"\n"
      << "[numerics]\nriemann_solver = \"HLLC\"\ntime_integrator = \"RK4\"\n";
    if (!gradients.empty()) s << "viscous_gradients = \"" << gradients << "\"\n";
    s << "[numerics.face_reconstruction]\ntype = \"TENO\"\norder = " << order << "\n"
      << "[output]\ncheck_interval = 1000000\n";
    Solver solver;
    solver.set_distributed(false);
    solver.init(parse_toml(s.str()));
    solver.copy_device_to_host();
    const Mesh & m = *solver.get_mesh();
    std::vector<double> initial(m.n_owned() * N_DIM);
    for (uint32_t c = 0; c < m.n_owned(); c++) {
        for (uint32_t i = 0; i < N_DIM; i++) initial[c * N_DIM + i] = double(solver.h_conservatives(c, 1 + i));
    }
    solver.run();
    solver.copy_device_to_host();
    const double decay = std::exp(-mu * k2 * double(solver.get_time()));
    double sum = 0.0;
    for (uint32_t c = 0; c < m.n_owned(); c++) {
        for (uint32_t i = 0; i < N_DIM; i++) {
            sum += std::abs(double(solver.h_conservatives(c, 1 + i)) - initial[c * N_DIM + i] * decay);
        }
    }
    return sum / (m.n_owned() * N_DIM);
}

class ViscousOrder : public ::testing::TestWithParam<std::string> {};

} // namespace

TEST_P(ViscousOrder, ResidualOfReconstructionGradientsConvergesAtDesignOrder) {
    SKIP_IN_SINGLE_PRECISION("the residual errors reach round-off");
    const std::string mesh = GetParam();
    const std::vector<double> n = N_DIM == 2 ? std::vector<double>{16, 32} : std::vector<double>{8, 16};
    std::vector<double> e;
    for (const double k : n) e.push_back(viscous_residual_error(mesh, uint32_t(k), 5, "reconstruction"));
    // Face gradients of order 4; the residual divides their error by h
    verification::expect_order({"viscous", "TENO5, reconstruction gradients", verification::cells_of(mesh),
                                "mean viscous residual error, manufactured solution", n, e, 3.0,
                                N_DIM == 2 ? 2.75 : 2.5});
}

TEST_P(ViscousOrder, ResidualOfReconstructionGradientsWithTheHybridFluxConvergesAtDesignOrder) {
    // The two runs' sensors see the same field, so the convective fluxes cancel as with the Riemann flux
    SKIP_IN_SINGLE_PRECISION("the residual errors reach round-off");
    const std::string mesh = GetParam();
    const std::vector<double> n = N_DIM == 2 ? std::vector<double>{16, 32} : std::vector<double>{8, 16};
    std::vector<double> e;
    for (const double k : n) {
        e.push_back(viscous_residual_error(mesh, uint32_t(k), 5, "reconstruction", "convective_flux = \"hybrid\"\n"));
    }
    verification::expect_order({"viscous", "TENO5, reconstruction gradients, hybrid flux", verification::cells_of(mesh),
                                "mean viscous residual error, manufactured solution", n, e, 3.0,
                                N_DIM == 2 ? 2.75 : 2.5});
}

INSTANTIATE_TEST_SUITE_P(Viscous, ViscousOrder,
                         ::testing::Values(std::string("cartesian"), N_DIM == 2 ? "cartesian_tri" : "cartesian_tet"));

TEST(ViscousOrder, ShearWaveWithReconstructionGradientsConvergesAtDesignOrder) {
    SKIP_IN_SINGLE_PRECISION("the errors reach round-off");
    const std::string mesh = N_DIM == 2 ? "cartesian_tri" : "cartesian_tet";
    const std::vector<double> n{8, 16};
    std::vector<double> e;
    for (const double k : n) e.push_back(shear_wave_error(mesh, uint32_t(k), 4, "reconstruction"));
    verification::expect_order({"viscous", "TENO4, reconstruction gradients", verification::cells_of(mesh),
                                "mean momentum error, decaying shear wave", n, e, 4.0, 3.5});
}

TEST_P(ViscousOrder, ResidualAtWallsAndSymmetryPlanesOfReconstructionGradientsConverges) {
    // Curved profiles at an isothermal wall and a moving adiabatic one, and at a symmetry plane: face
    // gradients of order 4 (TENO5), whose error the residual divides by h, from the wall fits and the
    // symmetry cells' polynomials; least squares does not converge there. Quadrilaterals and hexahedra fit
    // the density of the first cell layer a degree lower, which the temperature gradients next to the
    // adiabatic wall lose
    SKIP_IN_SINGLE_PRECISION("the residual errors reach round-off");
    const std::string mesh = GetParam();
    const bool simplices = mesh != "cartesian";
    const std::vector<double> n = N_DIM == 2 ? std::vector<double>{16, 32} : std::vector<double>{8, 16};
    for (const auto & [w, name, design, min] :
         {std::tuple{WALLS, "walls", simplices ? 3.0 : 2.0, simplices ? 2.5 : 1.6},
          std::tuple{SYMMETRY, "a symmetry plane and a wall", 3.0, 2.3}}) {
        std::vector<double> e;
        for (const double k : n) e.push_back(wall_residual_error(w, mesh, uint32_t(k), 5, "reconstruction"));
        verification::expect_order({"viscous", "TENO5, reconstruction gradients", verification::cells_of(mesh),
                                    std::string("mean viscous residual error next to ") + name +
                                        ", manufactured solution",
                                    n, e, design, min});
    }
}

namespace {

/** @brief The composition of the binary mixture of mixture_input as a "temperature" with the velocity zero. */
void exact_composition(const double * x, Dual * u, Dual & Y) {
    Dual X[3];
    coordinates(x, X);
    const double k = 2.0 * PI;
    for (size_t i = 0; i < N_DIM; i++) u[i] = Dual{};
    Y = 0.5 + 0.3 * sin(k * X[0]) * cos(k * (X[1] + X[2]));
}

/**
 * @brief Two gases of equal molar masses and thermodynamics but different collision parameters at uniform T
 *        and p, at rest, with the composition of exact_composition: the mixture-averaged fluxes reduce to
 *        Fick's law with the binary coefficient, uniform here.
 */
std::string mixture_input(const std::string & mesh, uint32_t n, uint32_t order, const std::string & type,
                          const std::string & gradients) {
    std::ostringstream s;
    s << "[run]\nn_steps = 1\ncfl = 0.5\n[mesh]\ntype = \"" << mesh << "\"\nNx = " << n << "\nNy = " << n
      << "\nLx = 1.0\nLy = 1.0\n";
    if (N_DIM == 3) s << "Nz = " << n << "\nLz = 1.0\n[[periodic]]\nzones = [\"back\", \"front\"]\n";
    s << "[[periodic]]\nzones = [\"left\", \"right\"]\n[[periodic]]\nzones = [\"bottom\", \"top\"]\n"
      << "[initialize]\ntype = \"analytical\"\nn_subdivisions = " << (N_DIM == 2 ? 8 : 2)
      << "\np = \"1000\"\nT = \"300\"\nu = [\"0\", \"0\"" << (N_DIM == 3 ? ", \"0\"" : "") << "]\n"
      << "X = { N2 = \"" << expr("0.5 + 0.3 * sin(2 * pi * x) * cos(2 * pi * (y + z))") << "\", N2B = \""
      << expr("0.5 - 0.3 * sin(2 * pi * x) * cos(2 * pi * (y + z))") << "\" }\n"
      << "[physics]\ntype = \"" << type << "\"\ngas = \"mixture\"\nmechanism = \"" << source_dir()
      << "/test/data/chemistry/test_transport.yaml\"\n[numerics]\nriemann_solver = \"HLLC\"\n";
    if (!gradients.empty()) s << "viscous_gradients = \"" << gradients << "\"\n";
    s << "[numerics.face_reconstruction]\ntype = \"TENO\"\norder = " << order << "\n"
      << "[output]\ncheck_interval = 1000000\n";
    return s.str();
}

std::vector<double> species_rhs_of(Solver & solver) {
    const uint32_t n = solver.get_mesh()->n_cells;
    State rhs("rhs", n, uint32_t(solver.state().species.extent(1)));
    solver.calc_rhs(solver.state(), rhs, 0.0_r);
    auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), rhs.species);
    std::vector<double> out(n);
    for (uint32_t c = 0; c < n; c++) out[c] = double(h(c, 0));
    return out;
}

/**
 * @brief Mean error over the cells of the diffusion residual of the first species of mixture_input against the
 *        exact cell averages of div(rho D grad Y), relative to rho D.
 */
double mixture_residual_error(const std::string & mesh, uint32_t n, uint32_t order, const std::string & gradients) {
    Solver viscous, inviscid;
    viscous.set_distributed(false);
    inviscid.set_distributed(false);
    viscous.init(parse_toml(mixture_input(mesh, n, order, "navier_stokes", gradients)));
    inviscid.init(parse_toml(mixture_input(mesh, n, order, "euler", "")));
    const auto a = species_rhs_of(viscous), b = species_rhs_of(inviscid);
    const auto mech = chemistry::read_mechanism(source_dir() + "/test/data/chemistry/test_transport.yaml");
    const auto table = chemistry::make_transport_table<Kokkos::HostSpace>(mech, chemistry::TransportModel::MIXTURE_AVERAGED);
    const double T = 300.0, p = 1000.0;
    const double rho_D = p * mech.species[0].molecular_weight / (chemistry::GAS_CONSTANT * T) *
                         table.binary_diffusion(0, 1, T, p);
    // exact_flux's energy flux of exact_composition is kappa grad Y . n
    const double kappa = MU * GAMMA / (GAMMA - 1.0) / PR;
    const Mesh & m = *viscous.get_mesh();
    double sum = 0.0;
    for (uint32_t c = 0; c < m.n_owned(); c++) {
        double total = 0.0;
        for (uint32_t k = m.h_offsets_faces_of_cell(c); k < m.h_offsets_faces_of_cell(c + 1); k++) {
            total += face_integral(m, m.h_faces_of_cell(k), c, exact_composition)[N_DIM + 1] / kappa;
        }
        sum += std::abs(a[c] - b[c] - rho_D * total / double(m.h_cell_volume(c)));
    }
    return sum / (m.n_owned() * rho_D);
}

} // namespace

TEST_P(ViscousOrder, SpeciesDiffusionResidualOfReconstructionGradientsConvergesAtDesignOrder) {
    // Mole fraction gradients of order 4 (TENO5) from the mass fractions' polynomials, whose error the
    // residual divides by h
    SKIP_IN_SINGLE_PRECISION("the residual errors reach round-off");
    const std::string mesh = GetParam();
    const std::vector<double> n = N_DIM == 2 ? std::vector<double>{16, 32} : std::vector<double>{8, 16};
    std::vector<double> e;
    for (const double k : n) e.push_back(mixture_residual_error(mesh, uint32_t(k), 5, "reconstruction"));
    verification::expect_order({"viscous", "TENO5, reconstruction gradients", verification::cells_of(mesh),
                                "mean species diffusion residual error, manufactured binary mixture", n, e, 3.0,
                                N_DIM == 2 ? 2.75 : 2.5});
}

namespace {

/**
 * @brief The binary mixture of mixture_input at rest at p = 1000 between an isothermal wall at y = 0 (T = 300)
 *        and an adiabatic one at y = 1, periodic along x and z: T and the composition have zero normal
 *        derivatives where the walls ask for them, and nonzero third ones, which the even mirror images of
 *        TENO's stencils do not reproduce.
 */
void exact_mixture_walls(const double * x, Dual & T, Dual & Y) {
    Dual X[3];
    coordinates(x, X);
    const double k = 2.0 * PI;
    const Dual y = X[1];
    T = 300.0 + 3.0 * (y + (-0.5) * y * y) * (1.0 + 0.3 * sin(k * X[0]));
    Y = 0.5 + 0.3 * (y * y + (-2.0 / 3.0) * y * y * y) * (1.0 + 0.3 * sin(k * X[0]) * cos(k * X[2]));
}

/**
 * @brief Mean errors over the cells at the walls of exact_mixture_walls of the energy and first species'
 *        residuals at the exact cell averages, viscous minus inviscid (at rest and uniform pressure the
 *        convective fluxes are p n alone), against the exact cell averages of div(lambda grad T) and
 *        div(rho D grad Y), relative to lambda and rho D at 300 K and the mean composition.
 */
std::array<double, 2> mixture_wall_residual_errors(const std::string & mesh, uint32_t n, uint32_t order,
                                                   const std::string & gradients) {
    auto input = [&](const std::string & type, const std::string & g) {
        std::ostringstream s;
        s << "[run]\nn_steps = 1\ncfl = 0.5\n[mesh]\ntype = \"" << mesh << "\"\nNx = " << n << "\nNy = " << n
          << "\nLx = 1.0\nLy = 1.0\n";
        if (N_DIM == 3) s << "Nz = " << n << "\nLz = 1.0\n[[periodic]]\nzones = [\"back\", \"front\"]\n";
        const std::string Y = expr("0.5 + 0.3 * (y^2 - 2 / 3 * y^3) * (1 + 0.3 * sin(2 * pi * x) * cos(2 * pi * z))");
        s << "[[periodic]]\nzones = [\"left\", \"right\"]\n"
          << "[[boundaries]]\nname = \"bottom\"\ntype = \"wall_isothermal\"\nT = 300.0\n"
          << "[[boundaries]]\nname = \"top\"\ntype = \"wall_adiabatic\"\n"
          << "[initialize]\ntype = \"analytical\"\nn_subdivisions = " << (N_DIM == 2 ? 8 : 2)
          << "\np = \"1000\"\nT = \"300 + 3 * (y - 0.5 * y^2) * (1 + 0.3 * sin(2 * pi * x))\"\nu = [\"0\", \"0\""
          << (N_DIM == 3 ? ", \"0\"" : "") << "]\nX = { N2 = \"" << Y << "\", N2B = \"1 - (" << Y << ")\" }\n"
          << "[physics]\ntype = \"" << type << "\"\ngas = \"mixture\"\nmechanism = \"" << source_dir()
          << "/test/data/chemistry/test_transport.yaml\"\n[numerics]\nriemann_solver = \"HLLC\"\n";
        if (!g.empty()) s << "viscous_gradients = \"" << g << "\"\n";
        s << "[numerics.face_reconstruction]\ntype = \"TENO\"\norder = " << order << "\n"
          << "[output]\ncheck_interval = 1000000\n";
        return s.str();
    };
    Solver viscous, inviscid;
    viscous.set_distributed(false);
    inviscid.set_distributed(false);
    viscous.init(parse_toml(input("navier_stokes", gradients)));
    inviscid.init(parse_toml(input("euler", "")));
    auto residuals = [](Solver & solver) {
        const uint32_t n_cells = solver.get_mesh()->n_cells;
        State rhs("rhs", n_cells, uint32_t(solver.state().species.extent(1)));
        solver.calc_rhs(solver.state(), rhs, 0.0_r);
        auto flow = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), rhs.flow);
        auto species = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), rhs.species);
        std::vector<std::array<double, 2>> out(n_cells);
        for (uint32_t c = 0; c < n_cells; c++) out[c] = {double(flow(c, N_DIM + 1)), double(species(c, 0))};
        return out;
    };
    const auto a = residuals(viscous), b = residuals(inviscid);
    const auto mech = chemistry::read_mechanism(source_dir() + "/test/data/chemistry/test_transport.yaml");
    const auto table = chemistry::make_transport_table<Kokkos::HostSpace>(mech, chemistry::TransportModel::MIXTURE_AVERAGED);
    const double p = 1000.0, W = mech.species[0].molecular_weight;
    // The species' equal molar masses make X = Y, the binary coefficient their D_k, and their equal enthalpies
    // the enthalpy flux zero
    auto coefficients = [&](const double T, const double Y, double & lambda, double & rho_D) {
        const double y[2] = {Y, 1.0 - Y};
        lambda = table.conductivity(T, [&](const uint32_t k) { return y[k]; });
        rho_D = p * W / (chemistry::GAS_CONSTANT * T) * table.binary_diffusion(0, 1, T, p);
    };
    double lambda_ref, rho_D_ref;
    coefficients(300.0, 0.55, lambda_ref, rho_D_ref);
    // [energy, first species] fluxes into the cell's face: lambda grad T . n, rho D grad Y . n
    auto flux = [&](const double * x, const double * normal) {
        Dual T, Y;
        exact_mixture_walls(x, T, Y);
        double lambda, rho_D;
        coefficients(T.v, Y.v, lambda, rho_D);
        std::array<double, N_CONSERVATIVE> F{};
        for (size_t i = 0; i < N_DIM; i++) {
            F[0] += rho_D * Y.d[i] * normal[i];
            F[1] += lambda * T.d[i] * normal[i];
        }
        return F;
    };
    const Mesh & m = *viscous.get_mesh();
    std::array<double, 2> sum{};
    uint32_t n_wall = 0;
    for (uint32_t c = 0; c < m.n_owned(); c++) {
        std::array<double, N_CONSERVATIVE> total{};
        bool wall = false;
        for (uint32_t k = m.h_offsets_faces_of_cell(c); k < m.h_offsets_faces_of_cell(c + 1); k++) {
            const uint32_t f = m.h_faces_of_cell(k);
            wall = wall || m.h_cells_of_face(f, 1) < 0;
            const auto F = face_integral_of(m, f, c, flux);
            for (size_t v = 0; v < N_CONSERVATIVE; v++) total[v] += F[v];
        }
        if (!wall) continue;
        n_wall++;
        const double V = double(m.h_cell_volume(c));
        sum[0] += std::abs(a[c][0] - b[c][0] - total[1] / V) / lambda_ref;
        sum[1] += std::abs(a[c][1] - b[c][1] - total[0] / V) / rho_D_ref;
    }
    return {sum[0] / n_wall, sum[1] / n_wall};
}

} // namespace

TEST_P(ViscousOrder, ResidualAtWallsOfGasMixturesOfReconstructionGradientsConverges) {
    // Heat conduction and species diffusion next to an isothermal and an adiabatic wall of a binary mixture:
    // the wall fits of rho T (isothermal wall), of T and the mass fractions with their normal derivatives
    // vanishing (adiabatic, non-catalytic walls), and the walls' coefficients at their points' states. Least
    // squares, and the central polynomials' even mirror images, do not converge there. On tetrahedra the heat
    // conduction residual of the cells away from the walls converges no faster
    SKIP_IN_SINGLE_PRECISION("the residual errors reach round-off");
    const std::string mesh = GetParam();
    const bool simplices = mesh != "cartesian";
    const std::vector<double> n = N_DIM == 2 ? std::vector<double>{16, 32} : std::vector<double>{8, 16};
    std::vector<double> e_T, e_Y;
    for (const double k : n) {
        const auto e = mixture_wall_residual_errors(mesh, uint32_t(k), 5, "reconstruction");
        e_T.push_back(e[0]);
        e_Y.push_back(e[1]);
    }
    verification::expect_order({"viscous", "TENO5, reconstruction gradients", verification::cells_of(mesh),
                                "mean heat conduction residual error next to the walls of a binary mixture", n, e_T,
                                simplices ? 2.0 : 3.0, simplices ? 1.6 : 2.0});
    verification::expect_order({"viscous", "TENO5, reconstruction gradients", verification::cells_of(mesh),
                                "mean species diffusion residual error next to the walls of a binary mixture", n,
                                e_Y, 3.0, simplices ? 2.3 : 2.8});
}

namespace {

/** @brief (mesh, TENO order, viscous_gradients) of a study of tools/docs/viscous_gradients.py. */
using StudyParam = std::tuple<std::string, int, std::string>;

std::vector<StudyParam> study_matrix() {
    const std::vector<std::string> meshes = N_DIM == 2 ? std::vector<std::string>{"cartesian", "cartesian_tri"}
                                                       : std::vector<std::string>{"cartesian", "cartesian_prism",
                                                                                  "cartesian_tet"};
    std::vector<StudyParam> out;
    for (const std::string & m : meshes) {
        out.emplace_back(m, 5, "least_squares");
        for (const int order : {4, 5, 6}) out.emplace_back(m, order, "reconstruction");
    }
    return out;
}

/**
 * @brief A study against its design order: the reconstruction gradients' must hold it, the least-squares
 *        gradients' (the default path, for comparison) is recorded as measured.
 */
void expect_study(const std::string & method, const std::string & gradients, const std::string & mesh,
                  const std::string & error, const std::vector<double> & n, const std::vector<double> & e,
                  double design) {
    const verification::Study s{"viscous gradients", method, verification::cells_of(mesh), error, n, e, design,
                                design - 0.3};
    if (gradients == "reconstruction") {
        verification::expect_order(s);
    } else {
        verification::record(s, verification::observed_order(s), verification::observed_order(s) > s.min_order);
    }
}

std::string study_method(int order, const std::string & gradients) {
    return "TENO" + std::to_string(order) + ", " + (gradients == "reconstruction" ? "reconstruction" : "least squares");
}

class ViscousGradientsStudy : public ::testing::TestWithParam<StudyParam> {};

} // namespace

TEST_P(ViscousGradientsStudy, ViscousResidualOfAManufacturedSolution) {
    // Face gradients of order `order - 1` (reconstruction) or 2 (least squares); the residual divides their error by h
    SKIP_IN_SINGLE_PRECISION("the residual errors reach round-off");
    const auto [mesh, order, gradients] = GetParam();
    const std::vector<double> n = N_DIM == 2 ? std::vector<double>{8, 16, 32, 64} : std::vector<double>{8, 16, 24};
    std::vector<double> e;
    for (const double k : n) e.push_back(viscous_residual_error(mesh, uint32_t(k), uint32_t(order), gradients));
    expect_study(study_method(order, gradients), gradients, mesh, "mean viscous residual error, manufactured solution",
                 n, e, gradients == "reconstruction" ? order - 2.0 : 1.0);
}

TEST_P(ViscousGradientsStudy, MomentumOfADecayingShearWave) {
    // The exact solution: the error follows the face gradients' order, `order - 1` or 2
    SKIP_IN_SINGLE_PRECISION("the errors reach round-off");
    const auto [mesh, order, gradients] = GetParam();
    const std::vector<double> n = N_DIM == 2 ? std::vector<double>{8, 16, 32} : std::vector<double>{8, 16, 24};
    std::vector<double> e;
    for (const double k : n) e.push_back(shear_wave_error(mesh, uint32_t(k), uint32_t(order), gradients));
    expect_study(study_method(order, gradients), gradients, mesh, "mean momentum error, decaying shear wave", n, e,
                 gradients == "reconstruction" ? order - 1.0 : 2.0);
}

// Run by tools/docs/viscous_gradients.py, which draws the guide's convergence figures from them
INSTANTIATE_TEST_SUITE_P(DISABLED_Verification, ViscousGradientsStudy, ::testing::ValuesIn(study_matrix()));

TEST(ViscousReconstructionGradients, MatchSerialWithAndWithoutStepGraphs) {
    // A shear layer with a density jump, between isothermal walls: faces of smooth cells, of troubled ones
    // and of walls, with the halo sides' polynomials from their owners
    std::ostringstream s;
    s << "[run]\nn_steps = 6\ncfl = 0.5\n[mesh]\ntype = \"" << (N_DIM == 2 ? "cartesian_tri" : "cartesian_tet")
      << "\"\nNx = " << (N_DIM == 2 ? 16 : 6) << "\nNy = " << (N_DIM == 2 ? 16 : 6) << "\nLx = 1.0\nLy = 1.0\n";
    if (N_DIM == 3) s << "Nz = 4\nLz = 0.5\n[[periodic]]\nzones = [\"back\", \"front\"]\n";
    s << "[[periodic]]\nzones = [\"left\", \"right\"]\n"
      << "[[boundaries]]\nname = \"bottom\"\ntype = \"wall_isothermal\"\nT = 1.0\n"
      << "[[boundaries]]\nname = \"top\"\ntype = \"wall_isothermal\"\nT = 1.2\n"
      << "[initialize]\ntype = \"analytical\"\nrho = \"1 + 0.5 * (x > 0.5)\"\n"
      << "u = [\"0.3 * sin(pi * y)\", \"0.05 * sin(2 * pi * x)\"" << (N_DIM == 3 ? ", \"0\"" : "") << "]\np = \"1\"\n"
      << "[physics]\ntype = \"navier_stokes\"\ngamma = 1.4\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\nmu = 0.01\n"
      << "[numerics]\nviscous_gradients = \"reconstruction\"\n"
      << "[numerics.face_reconstruction]\ntype = \"TENO\"\norder = 5\n[output]\ncheck_interval = 1000000\n";
    expect_matches_serial_with_and_without_step_graphs(s.str());
    // The hybrid flux's sensor, from the polynomials in owned cells and their owners' in halo cells
    std::string hybrid = s.str();
    hybrid.insert(hybrid.find("[numerics]\n") + 11, "convective_flux = \"hybrid\"\n");
    expect_matches_serial_with_and_without_step_graphs(hybrid);
}

TEST(ViscousReconstructionGradients, WallsOfGasMixturesMatchSerialWithAndWithoutStepGraphs) {
    // A smooth shear layer of hydrogen into air between an isothermal and a moving adiabatic wall: the wall
    // fits of [rho, u, rho T] and of T and the mass fractions, of cells whose stencils reach across the partition
    std::ostringstream s;
    s << "[run]\nn_steps = 4\ncfl = 0.4\n[mesh]\ntype = \"" << (N_DIM == 2 ? "cartesian_tri" : "cartesian_tet")
      << "\"\nNx = " << (N_DIM == 2 ? 12 : 5) << "\nNy = " << (N_DIM == 2 ? 12 : 6) << "\nLx = 0.01\nLy = 0.01\n";
    if (N_DIM == 3) s << "Nz = 3\nLz = 0.004\n[[periodic]]\nzones = [\"back\", \"front\"]\n";
    s << "[[periodic]]\nzones = [\"left\", \"right\"]\n"
      << "[[boundaries]]\nname = \"bottom\"\ntype = \"wall_isothermal\"\nT = 400.0\n"
      << "[[boundaries]]\nname = \"top\"\ntype = \"wall_adiabatic\"\nu = [5.0, 0.0" << (N_DIM == 3 ? ", 0.0" : "")
      << "]\n[initialize]\ntype = \"analytical\"\np = \"101325\"\nT = \"400 + 30 * sin(314 * y)\"\n"
      << "u = [\"500 * y\", \"0.5 * sin(628 * x)\"" << (N_DIM == 3 ? ", \"0\"" : "") << "]\n"
      << "X = { H2 = \"1 + 0.2 * sin(628 * x) * y * 100\", O2 = \"1\", N2 = \"3.76\" }\n"
      << "[physics]\ntype = \"navier_stokes\"\ngas = \"mixture\"\nmechanism = \"" << source_dir()
      << "/mechanisms/h2o2.yaml\"\n[numerics]\nriemann_solver = \"HLLC\"\nviscous_gradients = \"reconstruction\"\n"
      << "[numerics.face_reconstruction]\ntype = \"TENO\"\norder = 5\n[output]\ncheck_interval = 1000000\n";
    expect_matches_serial_with_and_without_step_graphs(s.str(), [](const Solver & solver) {
        EXPECT_GT(dynamic_cast<const TENO &>(solver.get_face_reconstruction()).wall_fits.n_fits(), 0u);
    });
}

namespace {

/** @brief The flux of face 0 of f (into f.face_flux), on the device. */
std::array<double, N_CONSERVATIVE> flux_of_face_0(const ViscousFluxFunctor & f) {
    Kokkos::parallel_for("face_0_flux", 1, KOKKOS_LAMBDA(const int) { f(0u); });
    auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), f.face_flux);
    std::array<double, N_CONSERVATIVE> out{};
    FOR_I_CONSERVATIVE out[i] = double(h(0, i));
    return out;
}

/** @brief Both sides of face 0's point: velocity u[k] and temperature p[k] / rho[k], with zero gradients. */
void store_face_0_points(const FacePointGradients & points, const double p[2], const double rho[2], const double u[2][3]) {
    const rtype T[2] = {rtype(p[0] / rho[0]), rtype(p[1] / rho[1])};
    const rtype v[2][3] = {{rtype(u[0][0]), rtype(u[0][1]), rtype(u[0][2])}, {rtype(u[1][0]), rtype(u[1][1]), rtype(u[1][2])}};
    Kokkos::parallel_for("face_0_points", 1, KOKKOS_LAMBDA(const int) {
        for (uint8_t k = 0; k < 2; k++) {
            rtype q[FacePointGradients::NQ], g[FacePointGradients::NQ][N_DIM] = {};
            FOR_I_DIM q[i] = v[k][i];
            q[N_DIM] = T[k];
            points.store(0, 0, k, q, g);
        }
    });
}

} // namespace

TEST(ViscousReconstructionGradients, FluxBetweenConstantStatesIsTheJumpDampingAtNishikawasCoefficient) {
    // Two cells with flat polynomials (zero gradients at the face point) and different face values: the face gradient is the jump term alone,
    // 4/3 (q_1 - q_0) n / |d . n| (Nishikawa 2010)
    const double mu = 0.01, alpha = 4.0 / 3.0, area = 0.5;
    const double n[3] = {0.6, 0.8, 0.0}, d[3] = {0.9, 0.1, 0.2};
    const double rho[2] = {1.0, 0.8}, p[2] = {1.0, 1.2};
    const double u[2][3] = {{0.1, -0.2, 0.05}, {0.3, 0.1, -0.1}};
    ViscousFluxFunctor f{};
    f.physics = Euler::from_reference(1.4_r, 1.0_r, 1.0_r, 1.0_r);
    f.physics.viscosity_model = ViscosityModel::CONSTANT;
    f.physics.mu_ref = rtype(mu);
    f.normals = decltype(f.normals)("normals", 1);
    f.face_area = decltype(f.face_area)("face_area", 1);
    f.cell_coords = decltype(f.cell_coords)("cell_coords", 2);
    f.cells_of_face = decltype(f.cells_of_face)("cells_of_face", 1);
    f.face_shift = decltype(f.face_shift)("face_shift", 1);
    f.periodic.shifts = decltype(f.periodic.shifts)("shifts", 1);
    f.face_flux = decltype(f.face_flux)("face_flux", 1);
    f.quad_weights = decltype(f.quad_weights)("quad_weights", 1);
    f.face_weights = share_face_weights("face_weights", 1, 1, [](uint32_t, rtype * w) { w[0] = 2.0_r; });
    f.point_gradients.values = decltype(f.point_gradients.values)("point_gradients", 1, FacePointGradients::n_slots(1));
    auto h_normals = Kokkos::create_mirror_view(f.normals);
    auto h_area = Kokkos::create_mirror_view(f.face_area);
    auto h_coords = Kokkos::create_mirror_view(f.cell_coords);
    auto h_cells = Kokkos::create_mirror_view(f.cells_of_face);
    FOR_I_DIM {
        h_normals(0, i) = rtype(2.0 * n[i]);
        h_coords(0, i) = 0.0_r;
        h_coords(1, i) = rtype(d[i]);
    }
    h_area(0) = rtype(area);
    h_cells(0, 0) = 0;
    h_cells(0, 1) = 1;
    store_face_0_points(f.point_gradients, p, rho, u);
    Kokkos::deep_copy(f.normals, h_normals);
    Kokkos::deep_copy(f.face_area, h_area);
    Kokkos::deep_copy(f.cell_coords, h_coords);
    Kokkos::deep_copy(f.cells_of_face, h_cells);
    Kokkos::deep_copy(f.quad_weights, 2.0_r);
    const auto flux = flux_of_face_0(f);

    double d_n = 0.0, a[N_DIM], a_n = 0.0;
    FOR_I_DIM d_n += d[i] * n[i];
    FOR_I_DIM {
        a[i] = alpha * (u[1][i] - u[0][i]) / d_n;
        a_n += a[i] * n[i];
    }
    const double dT = p[1] / rho[1] - p[0] / rho[0];  // R = 1
    const double kappa = mu * double(f.physics.cp) / double(f.physics.Pr);
    std::array<double, N_CONSERVATIVE> expected{};
    FOR_I_DIM {
        // grad u = a n^T, so tau n = mu (a + (a . n) n / 3)
        const double tau_n = mu * (a[i] + a_n * n[i] / 3.0);
        expected[1 + i] = area * tau_n;
        expected[N_DIM + 1] += area * 0.5 * (u[0][i] + u[1][i]) * tau_n;
    }
    expected[N_DIM + 1] += area * kappa * alpha * dT / d_n;
    FOR_I_CONSERVATIVE {
        EXPECT_NEAR(flux[i], expected[i], precision_tol<double>(1e-14, 1e-6)) << "conservative " << int(i);
    }
}

TEST(ViscousReconstructionGradients, InputsItCannotServeAreRejectedWithTheReason) {
    auto error_of = [](const std::string & text) {
        Solver solver;
        solver.set_distributed(false);
        try {
            solver.init(parse_toml(text));
        } catch (const InputError & e) {
            return std::string(e.what());
        }
        return std::string("accepted");
    };
    auto replaced = [](std::string text, const std::string & from, const std::string & to) {
        const size_t k = text.find(from);
        EXPECT_NE(k, std::string::npos) << from;
        return k == std::string::npos ? text : text.replace(k, from.size(), to);
    };
    const std::string base = box_input("cartesian", 8, 5, "navier_stokes", "reconstruction");
    const std::string teno5 = "type = \"TENO\"\norder = 5\n";
    const std::vector<std::pair<std::string, std::string>> cases = {
        {box_input("cartesian", 8, 5, "navier_stokes", "polynomial"), "least_squares"},
        {box_input("cartesian", 8, 5, "euler", "reconstruction"), "without viscosity"},
        {replaced(base, teno5, "type = \"MUSCL\"\n"), "needs the TENO reconstruction"},
        {replaced(base, teno5, "type = \"TENO\"\norder = 3\n"), "order 3"},
    };
    for (const auto & [text, reason] : cases) {
        const std::string e = error_of(text);
        EXPECT_NE(e.find(reason), std::string::npos) << e;
        EXPECT_NE(e.find("viscous_gradients"), std::string::npos) << e;
    }
}

namespace {

/** @brief A box of n[i] x L[i] (stretched toward y = 0 and y = Ly by beta, between walls there if walls), at rest. */
std::string rest_box(const std::string & mesh, const std::array<int, 3> & n, const std::array<double, 3> & L,
                     double beta, bool walls) {
    std::ostringstream s;
    s << "[run]\nn_steps = 1\ncfl = 1\n[mesh]\ntype = \"" << mesh << "\"\n";
    for (size_t i = 0; i < N_DIM; i++) s << "N" << "xyz"[i] << " = " << n[i] << "\nL" << "xyz"[i] << " = " << L[i] << "\n";
    if (beta > 0.0) s << "stretching = [0.0, " << beta << (N_DIM == 3 ? ", 0.0]\n" : "]\n");
    s << "[[periodic]]\nzones = [\"left\", \"right\"]\n";
    if (N_DIM == 3) s << "[[periodic]]\nzones = [\"back\", \"front\"]\n";
    if (walls) {
        s << "[[boundaries]]\nname = \"bottom\"\ntype = \"wall_isothermal\"\nT = 1.0\n"
          << "[[boundaries]]\nname = \"top\"\ntype = \"wall_adiabatic\"\n";
    } else {
        s << "[[periodic]]\nzones = [\"bottom\", \"top\"]\n";
    }
    s << "[initialize]\ntype = \"analytical\"\nrho = \"1\"\nu = [\"0\", \"0\"" << (N_DIM == 3 ? ", \"0\"" : "")
      << "]\np = \"1\"\n[physics]\ntype = \"navier_stokes\"\ngamma = 1.4\np_ref = 1.0\nT_ref = 1.0\nrho_ref = 1.0\n"
      << "mu = 100.0\nPr = 0.72\n[numerics]\nriemann_solver = \"HLLC\"\ntime_integrator = \"SSPRK3\"\n"
      << "viscous_gradients = \"reconstruction\"\n[numerics.face_reconstruction]\ntype = \"TENO\"\norder = 5\n"
      << "[output]\ncheck_interval = 1000000\n";
    return s.str();
}

/**
 * @brief The largest growth per step of SSPRK3 at the given CFL (viscous's time step) on the viscous
 *        residual (viscous's less inviscid's) linearized about the initial state by finite differences, by
 *        power iteration over steps steps: the geometric mean of the growth over the second half.
 */
double linearized_step_growth(Solver & viscous, Solver & inviscid, double cfl, int steps) {
    const Mesh & m = *viscous.get_mesh();
    const uint32_t n_owned = m.n_owned();
    State u("u", m.n_cells, 0), rhs("rhs", m.n_cells, 0);
    Kokkos::deep_copy(u.flow, viscous.state().flow);
    auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), u.flow);
    const auto h_base = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), viscous.state().flow);
    using Vec = std::vector<std::array<double, N_CONSERVATIVE>>;
    auto residual = [&](Vec & out) {
        out.assign(n_owned, {});
        for (const auto & [solver, sign] : {std::pair{&viscous, 1.0}, std::pair{&inviscid, -1.0}}) {
            Kokkos::deep_copy(rhs.flow, 0.0_r);
            solver->calc_rhs(u, rhs, 0.0_r);
            auto r = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), rhs.flow);
            for (uint32_t c = 0; c < n_owned; c++) FOR_I_CONSERVATIVE out[c][i] += sign * double(r(c, i));
        }
    };
    Vec r0, r;
    residual(r0);
    const double dt = cfl * double(viscous.calc_dt_cfl1());
    // v + dt J v
    auto step = [&](const Vec & v) {
        double scale = 0.0;
        for (const auto & row : v) for (const double x : row) scale = std::max(scale, std::abs(x));
        const double eps = 1e-7 / scale;
        for (uint32_t c = 0; c < n_owned; c++) FOR_I_CONSERVATIVE h(c, i) = h_base(c, i) + rtype(eps * v[c][i]);
        Kokkos::deep_copy(u.flow, h);
        residual(r);
        Vec out(n_owned);
        for (uint32_t c = 0; c < n_owned; c++) FOR_I_CONSERVATIVE out[c][i] = v[c][i] + dt * (r[c][i] - r0[c][i]) / eps;
        return out;
    };
    Vec v(n_owned);
    uint64_t state = 12345;
    for (auto & row : v) {
        for (double & x : row) {
            state = state * 6364136223846793005ull + 1442695040888963407ull;
            x = double(state >> 11) / double(1ull << 53) - 0.5;
        }
    }
    auto norm = [](const Vec & a) {
        double s = 0.0;
        for (const auto & row : a) for (const double x : row) s += x * x;
        return std::sqrt(s);
    };
    double log_growth = 0.0;
    for (int k = 0; k < steps; k++) {
        const Vec w1 = step(v);
        Vec w2 = step(w1);
        for (uint32_t c = 0; c < n_owned; c++) FOR_I_CONSERVATIVE w2[c][i] = 0.75 * v[c][i] + 0.25 * w2[c][i];
        Vec g = step(w2);
        for (uint32_t c = 0; c < n_owned; c++) FOR_I_CONSERVATIVE g[c][i] = v[c][i] / 3.0 + 2.0 / 3.0 * g[c][i];
        const double ng = norm(g), nv = norm(v);
        if (2 * k >= steps) log_growth += std::log(ng / nv);
        for (auto & row : g) for (double & x : row) x /= ng;
        v = std::move(g);
    }
    Kokkos::deep_copy(u.flow, h_base);
    return std::exp(log_growth / (steps - steps / 2));
}

} // namespace

TEST(ViscousReconstructionGradients, LinearizedStepHasNoGrowingModesAndFitsTheViscousTimeStep) {
    // The jump damping of 4/3 (Nishikawa 2010) leaves the viscous operator of the polynomial gradients no
    // growing modes, and its spectral radius within the 2.05 of the time step's viscous term, so SSPRK3
    // amplifies no mode at CFL 2. Without damping (alpha = 0) the eigenvalues reach real parts of a quarter
    // of the spectral radius and these boxes grow by 1.005 to 1.024 per step; with a factor of 1.5 instead of
    // 2.05, triangles at a stretched wall grow by 1.4 and hexahedra of aspect ratio 10 by 1.3.
    // Viscosity-dominated, at rest, TENO5; the growth over 400 steps of power iteration
    SKIP_IN_SINGLE_PRECISION("the finite-difference Jacobian needs double precision");
    const std::vector<std::pair<std::string, std::string>> cases =
        N_DIM == 2 ? std::vector<std::pair<std::string, std::string>>{
                         {"triangles", rest_box("cartesian_tri", {8, 8, 0}, {1.0, 1.0, 0.0}, 0.0, false)},
                         {"quadrilaterals of aspect ratio 10", rest_box("cartesian", {8, 8, 0}, {1.0, 0.1, 0.0}, 0.0, false)},
                         {"stretched quadrilaterals", rest_box("cartesian", {8, 12, 0}, {1.0, 1.0, 0.0}, 3.0, false)},
                         {"triangles at stretched walls", rest_box("cartesian_tri", {8, 12, 0}, {1.0, 1.0, 0.0}, 2.5, true)}}
                   : std::vector<std::pair<std::string, std::string>>{
                         {"tetrahedra", rest_box("cartesian_tet", {4, 4, 4}, {1.0, 1.0, 1.0}, 0.0, false)},
                         {"hexahedra of aspect ratio 10", rest_box("cartesian", {6, 6, 6}, {1.0, 1.0, 0.1}, 0.0, false)}};
    for (const auto & [name, input] : cases) {
        Solver viscous, inviscid;
        viscous.set_distributed(false);
        inviscid.set_distributed(false);
        viscous.init(parse_toml(input));
        std::string euler = input;
        for (const std::string key : {"mu = 100.0\nPr = 0.72\n", "viscous_gradients = \"reconstruction\"\n"}) {
            euler.erase(euler.find(key), key.size());
        }
        euler.replace(euler.find("navier_stokes"), 13, "euler");
        inviscid.init(parse_toml(euler));
        EXPECT_LT(linearized_step_growth(viscous, inviscid, 2.0, 400), 1.001) << name;
    }
}
