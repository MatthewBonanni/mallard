/**
 * @file solver_les.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Large-eddy simulation parts of the Solver: filter width, eddy
 *        viscosity and the kinetic-energy budget (docs/design/les.md).
 * @version 0.1
 * @date 2026-10-05
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include "solver.h"
#include "plugins.h"
#include "gated.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

#include <Kokkos_Core.hpp>

#include "device_comm.h"
#include "exact_sums.h"
#include "input.h"
#include "launch_bounds.h"
#include "mixture_viscous_flux.h"
#include "tfles.h"

namespace {

/** @brief The 3x3 velocity gradient g[i][j] = d u_i / d x_j of a cell from grad(i, j) over N_DIM components. */
template <typename Gradient>
KOKKOS_INLINE_FUNCTION void velocity_gradient(const Gradient & grad, double g[3][3]) {
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) g[i][j] = 0.0;
    }
    FOR_I_DIM {
        for (uint8_t j = 0; j < N_DIM; j++) g[i][j] = static_cast<double>(grad(i, j));
    }
}

/** @brief SGS coefficients of a calorically perfect gas: mu_t and cp mu_t / Pr_t. */
struct EddyViscosityFunctor {
    LES les;
    rtype cp;
    Kokkos::View<rtype *[N_CONSERVATIVE]> W;
    Kokkos::View<rtype *[N_CONSERVATIVE][N_DIM]> gradients;
    Kokkos::View<rtype *[N_DIM][N_DIM]> velocity;  // the models' own (les.reconstruction_gradients), else empty
    Kokkos::View<rtype *> delta;
    Kokkos::View<rtype *[3]> sgs;
    Kokkos::View<double *> state;  // [C, ...] (Solver::les_state)
    Kokkos::View<double *> D;      // a plugin model's operator, else empty

    KOKKOS_INLINE_FUNCTION
    void operator()(const uint32_t c) const {
        double g[3][3];
        if (velocity.is_allocated()) {
            velocity_gradient([&](int i, int j) { return velocity(c, i, j); }, g);
        } else {
            velocity_gradient([&](int i, int j) { return gradients(c, 1 + i, j); }, g);
        }
        const rtype C = static_cast<rtype>(state(0));
        const rtype mu_t = W(c, 0) * (D.is_allocated() ? les.nu_t_of(D(c), delta(c), C) : les.nu_t(g, delta(c), C));
        sgs(c, 0) = mu_t;
        sgs(c, 1) = cp * mu_t / les.Pr_t;
        sgs(c, 2) = 0.0_r;
    }
};

/**
 * @brief SGS coefficients of a gas mixture, [mu_t, cp mu_t / Pr_t,
 *        mu_t / (Sc_t W)], from the transport gradients; the time-step
 *        diffusivity NU_EFF grows by max(4/3 nu_t, lambda_t / (rho cv),
 *        nu_t / Sc_t), a bound on the growth of the largest diffusivity.
 *        A flamelet gas conducts enthalpy and diffuses its scalars along
 *        their own gradients: [mu_t, mu_t / Pr_t, mu_t / Sc_t].
 */
struct MixtureEddyViscosityFunctor {
    LES les;
    Mixture gas;
    Kokkos::View<rtype *[N_CONSERVATIVE]> W;
    ScalarView scalars;
    Kokkos::View<rtype **, Kokkos::LayoutRight> values;
    Kokkos::View<rtype ***, Kokkos::LayoutRight> gradients;
    Kokkos::View<rtype *[N_DIM][N_DIM]> velocity;  // the models' own (les.reconstruction_gradients), else empty
    Kokkos::View<rtype *> delta;
    Kokkos::View<rtype *[3]> coefficients;
    Kokkos::View<rtype *[3]> sgs;
    Kokkos::View<double *> state;  // [C, ...] (Solver::les_state)
    Kokkos::View<double *> D;      // a plugin model's operator, else empty

    KOKKOS_INLINE_FUNCTION
    void operator()(const uint32_t c) const {
        double g[3][3];
        if (velocity.is_allocated()) {
            velocity_gradient([&](int i, int j) { return velocity(c, i, j); }, g);
        } else {
            velocity_gradient([&](int i, int j) { return gradients(c, i, j); }, g);
        }
        const double rho = static_cast<double>(W(c, 0));
        const rtype C = static_cast<rtype>(state(0));
        const double nu_t =
            static_cast<double>(D.is_allocated() ? les.nu_t_of(D(c), delta(c), C) : les.nu_t(g, delta(c), C));
        const ScalarMassFractions y{&scalars(c, 0)};
        const double mu_t = rho * nu_t;
        const double Pr_t = static_cast<double>(les.Pr_t), Sc_t = static_cast<double>(les.Sc_t);
        double R, cp, lambda_t;
        sgs(c, 0) = static_cast<rtype>(mu_t);
        if (gas.tabulated()) {
            // The transport values hold h, not T: the cell's T from its state
            const double Zvar = gas.flamelet.cell_variance(c);
            R = gas.gas_constant(y, Zvar);
            cp = gas.cp_mass(static_cast<double>(W(c, N_DIM + 1)) / (rho * R), y, Zvar);
            lambda_t = cp * mu_t / Pr_t;
            sgs(c, 1) = static_cast<rtype>(mu_t / Pr_t);
            sgs(c, 2) = static_cast<rtype>(mu_t / Sc_t);
        } else {
            R = gas.thermo.gas_constant(y);
            cp = gas.thermo.cp_mass(static_cast<double>(values(c, N_DIM)), y);
            lambda_t = cp * mu_t / Pr_t;
            sgs(c, 1) = static_cast<rtype>(lambda_t);
            sgs(c, 2) = static_cast<rtype>(mu_t / Sc_t * R / chemistry::GAS_CONSTANT);
        }
        const double growth = Kokkos::fmax(Kokkos::fmax(4.0 / 3.0 * nu_t, lambda_t / (rho * (cp - R))), nu_t / Sc_t);
        coefficients(c, NU_EFF) += static_cast<rtype>(growth);
    }
};

/** @brief u . R_m - |u|^2 / 2 R_rho per owned cell, R the face fluxes summed over the cell. */
struct KineticEnergyRateFunctor {
    Kokkos::View<uint32_t *> offsets_faces_of_cell;
    Kokkos::View<uint32_t *> faces_of_cell;
    Kokkos::View<int32_t *[2]> cells_of_face;
    Kokkos::View<rtype *[N_CONSERVATIVE]> face_flux;
    Kokkos::View<rtype *[N_CONSERVATIVE]> W;
    PeriodicMaps periodic;
    Kokkos::View<uint8_t *> face_shift;

    KOKKOS_INLINE_FUNCTION
    void operator()(const uint32_t c, rtype & sum) const {
        rtype R[N_DIM + 1] = {};
        for (uint32_t k = offsets_faces_of_cell(c); k < offsets_faces_of_cell(c + 1); k++) {
            const uint32_t f = faces_of_cell(k);
            const rtype sign = (cells_of_face(f, 0) == static_cast<int32_t>(c)) ? 1.0_r : -1.0_r;
            rtype F[N_DIM + 1];
            for (uint8_t i = 0; i <= N_DIM; i++) F[i] = face_flux(f, i);
            // The flux is in the face's (cell 0's) frame
            if (sign < 0.0_r && periodic.rotated()) periodic.unrotate(face_shift(f), F + 1);
            for (uint8_t i = 0; i <= N_DIM; i++) R[i] += sign * F[i];
        }
        rtype u2 = 0.0_r, work = 0.0_r;
        FOR_I_DIM {
            u2 += W(c, 1 + i) * W(c, 1 + i);
            work += W(c, 1 + i) * R[1 + i];
        }
        sum += work - 0.5_r * u2 * R[0];
    }
};

/**
 * @brief Pressure work of the convective operator per owned cell: interior faces by the cell values'
 *        mean(p) n A, boundary faces by their face_flux (their exact share).
 */
struct PressureWorkFunctor {
    Kokkos::View<uint32_t *> offsets_faces_of_cell;
    Kokkos::View<uint32_t *> faces_of_cell;
    Kokkos::View<int32_t *[2]> cells_of_face;
    Kokkos::View<rtype *[N_DIM]> face_normals;
    Kokkos::View<rtype *[N_CONSERVATIVE]> face_flux;
    Kokkos::View<rtype *[N_CONSERVATIVE]> W;
    PeriodicMaps periodic;
    Kokkos::View<uint8_t *> face_shift;

    KOKKOS_INLINE_FUNCTION
    void operator()(const uint32_t c, rtype & sum) const {
        rtype u2 = 0.0_r;
        FOR_I_DIM u2 += W(c, 1 + i) * W(c, 1 + i);
        for (uint32_t k = offsets_faces_of_cell(c); k < offsets_faces_of_cell(c + 1); k++) {
            const uint32_t f = faces_of_cell(k);
            const bool owner = cells_of_face(f, 0) == static_cast<int32_t>(c);
            const rtype sign = owner ? 1.0_r : -1.0_r;
            const int32_t other = cells_of_face(f, owner ? 1 : 0);
            if (other < 0) {
                rtype work = 0.0_r;
                FOR_I_DIM work += W(c, 1 + i) * face_flux(f, 1 + i);
                sum += sign * (work - 0.5_r * u2 * face_flux(f, 0));
            } else {
                // The normal in cell c's frame
                rtype n[N_DIM];
                FOR_I_DIM n[i] = face_normals(f, i);
                if (!owner && periodic.rotated()) periodic.unrotate(face_shift(f), n);
                rtype u_n = 0.0_r;
                FOR_I_DIM u_n += W(c, 1 + i) * n[i];
                sum -= sign * 0.5_r * (W(c, N_DIM + 1) + W(other, N_DIM + 1)) * u_n;
            }
        }
    }
};

/**
 * @brief Per owned cell, rho s V (total) or the entropy its interior faces' convective fluxes produce.
 *
 * With the mathematical entropy U = -rho s, its variables v = dU/dQ (Q the conserved variables) and
 * potential psi = p u / T, a face's production -([v] . F - [psi] . n) A is split between its two cells as
 * -(v . R + psi . n_out A) each, R the rate the face causes in the cell: the scheme's entropy production,
 * exactly the part of d/dt sum V rho s that is not the boundary faces' entropy flux. s is c_v ln(p rho^-gamma)
 * for a single gas, and for a thermally perfect mixture sum_k Y_k (s0_k(T) - R_k ln(rho_k T)), up to
 * constants of the species, whose masses the convective fluxes conserve; species absent from a cell
 * (rho_k <= 0) contribute nothing.
 */
struct EntropyFunctor {
    Kokkos::View<uint32_t *> offsets_faces_of_cell;
    Kokkos::View<uint32_t *> faces_of_cell;
    Kokkos::View<int32_t *[2]> cells_of_face;
    Kokkos::View<rtype *[N_DIM]> face_normals;
    Kokkos::View<rtype *[N_CONSERVATIVE]> face_flux;
    Kokkos::View<rtype ***, Kokkos::LayoutRight> slots;  // mixtures: species_slots
    Kokkos::View<rtype *[N_CONSERVATIVE]> W;
    SpeciesView species;                                 // mixtures: rho Y_k
    Kokkos::View<rtype *> volume;
    chemistry::ThermoTable<> thermo;                     // mixtures, else empty
    double gamma, R;                                     // single gas
    PeriodicMaps periodic;
    Kokkos::View<uint8_t *> face_shift;
    bool total;

    KOKKOS_INLINE_FUNCTION
    void operator()(const uint32_t c, rtype & sum) const {
        constexpr uint8_t E = N_DIM + 1;
        const double rho = double(W(c, 0)), p = double(W(c, E));
        double u2 = 0.0;
        FOR_I_DIM u2 += double(W(c, 1 + i)) * double(W(c, 1 + i));
        const uint32_t n_species = thermo.n_species;
        double rho_R = rho * R;
        if (n_species > 0) {
            rho_R = 0.0;
            for (uint32_t k = 0; k < n_species; k++) {
                rho_R += Kokkos::fmax(double(species(c, k)), 0.0) * chemistry::GAS_CONSTANT * thermo.inv_W(k);
            }
        }
        const double beta = rho_R / p;  // 1 / T
        if (total) {
            double rho_s = rho * R / (gamma - 1.0) * (Kokkos::log(p) - gamma * Kokkos::log(rho));
            if (n_species > 0) {
                const auto powers = thermo.powers(1.0 / beta);
                rho_s = 0.0;
                for (uint32_t k = 0; k < n_species; k++) {
                    const double rho_k = double(species(c, k));
                    if (rho_k <= 0.0) continue;
                    const double R_k = chemistry::GAS_CONSTANT * thermo.inv_W(k);
                    rho_s += rho_k * R_k * (thermo.s_R(k, powers) - Kokkos::log(rho_k / beta));
                }
            }
            sum += static_cast<rtype>(rho_s * double(volume(c)));
            return;
        }
        // v of the flow block: the mixture's has no density term, its species carry it
        double v[N_CONSERVATIVE];
        v[0] = 0.0;
        if (n_species == 0) {
            v[0] = R * (gamma - Kokkos::log(p) + gamma * Kokkos::log(rho)) / (gamma - 1.0) - 0.5 * beta * u2;
        }
        FOR_I_DIM v[1 + i] = beta * double(W(c, 1 + i));
        v[E] = -beta;
        double rate = 0.0;
        for (uint32_t j = offsets_faces_of_cell(c); j < offsets_faces_of_cell(c + 1); j++) {
            const uint32_t f = faces_of_cell(j);
            const bool owner = cells_of_face(f, 0) == static_cast<int32_t>(c);
            if (cells_of_face(f, owner ? 1 : 0) < 0) continue;
            // The flux and the normal in cell c's frame, as the rate and the outward normal of cell c
            rtype F[N_CONSERVATIVE], n[N_DIM];
            FOR_I_CONSERVATIVE F[i] = face_flux(f, i);
            FOR_I_DIM n[i] = face_normals(f, i);
            if (!owner && periodic.rotated()) {
                periodic.unrotate(face_shift(f), F + 1);
                periodic.unrotate(face_shift(f), n);
            }
            const double sign = owner ? 1.0 : -1.0;
            double face = 0.0;
            FOR_I_CONSERVATIVE face += v[i] * double(F[i]);
            double psi_n = 0.0;
            FOR_I_DIM psi_n += rho_R * double(W(c, 1 + i)) * double(n[i]);
            rate += sign * (face + psi_n);
        }
        if (n_species > 0) {
            const auto powers = thermo.powers(1.0 / beta);
            const uint32_t begin = offsets_faces_of_cell(c), end = offsets_faces_of_cell(c + 1);
            for (uint32_t k = 0; k < n_species; k++) {
                const double rho_k = double(species(c, k));
                if (rho_k <= 0.0) continue;
                const double R_k = chemistry::GAS_CONSTANT * thermo.inv_W(k);
                const double v_k = R_k * (thermo.h_RT(k, powers) - thermo.s_R(k, powers) + Kokkos::log(rho_k / beta)) -
                                   0.5 * beta * u2;
                double R_c = 0.0;
                for (uint32_t j = begin; j < end; j++) {
                    const uint32_t f = faces_of_cell(j);
                    const uint8_t side = cells_of_face(f, 0) == static_cast<int32_t>(c) ? 0 : 1;
                    if (cells_of_face(f, 1 - side) < 0) continue;
                    R_c += double(slots(f, 1 - side, k) - slots(f, side, k));
                }
                rate += v_k * R_c;
            }
        }
        sum -= static_cast<rtype>(rate);
    }
};

/**
 * @brief Vorticity of each cell from the mixture transport gradients, or the models' velocity gradients
 *        (les.reconstruction_gradients) (2D: its z component only).
 */
struct VorticityFunctor {
    Kokkos::View<rtype ***, Kokkos::LayoutRight> gradients;  // (cell, [u, T, X], dimension)
    Kokkos::View<rtype *[N_DIM][N_DIM]> velocity;            // the models' own, else empty
    Kokkos::View<rtype *[3]> vorticity;

    KOKKOS_INLINE_FUNCTION
    rtype du(const uint32_t c, const uint8_t i, const uint8_t j) const {
        return velocity.is_allocated() ? velocity(c, i, j) : gradients(c, i, j);
    }

    KOKKOS_INLINE_FUNCTION
    void operator()(const uint32_t c) const {
        if constexpr (N_DIM == 2) {
            vorticity(c, 0) = vorticity(c, 1) = 0.0_r;
            vorticity(c, 2) = du(c, 1, 0) - du(c, 0, 1);
        } else {
            for (uint8_t k = 0; k < 3; k++) {
                const uint8_t a = static_cast<uint8_t>((k + 1) % 3), b = static_cast<uint8_t>((k + 2) % 3);
                vorticity(c, k) = du(c, b, a) - du(c, a, b);
            }
        }
    }
};

/** @brief Least-squares gradient of the vorticity, on the stencil of the viscous gradients (zero-gradient ghosts). */
struct VorticityGradientFunctor {
    LSQVertexGradientFunctor stencil;
    Kokkos::View<rtype *[3]> vorticity;
    Kokkos::View<rtype *[3][N_DIM]> gradients;

    KOKKOS_INLINE_FUNCTION
    void operator()(const uint32_t c) const {
        rtype q_c[3], g[3][N_DIM] = {};
        for (uint8_t v = 0; v < 3; v++) q_c[v] = vorticity(c, v);
        const PeriodicMaps & periodic = stencil.faces.periodic;
        for (uint32_t k = stencil.offsets_cells_of_cell(c); k < stencil.offsets_cells_of_cell(c + 1); k++) {
            const uint32_t j = stencil.cells_of_cell(k);
            rtype w[N_DIM];
            FOR_I_DIM w[i] = stencil.weights.cells(k, i);
            rtype q_j[3];
            for (uint8_t v = 0; v < 3; v++) q_j[v] = vorticity(j, v);
            if (periodic.rotated()) periodic.rotate(stencil.cells_of_cell_shift(k), q_j);
            for (uint8_t v = 0; v < 3; v++) {
                const rtype dq = q_j[v] - q_c[v];
                FOR_I_DIM g[v][i] += w[i] * dq;
            }
        }
        stencil.for_each_image(c, [&](const uint32_t j, const uint32_t k) {
            for (uint8_t v = 0; v < 3; v++) {
                const rtype dq = vorticity(j, v) - q_c[v];
                FOR_I_DIM g[v][i] += stencil.weights.images(k, i) * dq;
            }
        });
        for (uint8_t v = 0; v < 3; v++) FOR_I_DIM gradients(c, v, i) = g[v][i];
    }
};

/**
 * @brief Thickened flame fields of an owned cell: [F, E, Omega] and the
 *        chemistry time scale E / F. The dynamic efficiency is F^beta. Charlette's SGS velocity is Colin et al.'s
 *        u' = 2 Delta^3 |lap(curl u)|, with the Laplacian of the vorticity the
 *        divergence of its face gradients (cell means corrected along the
 *        line of centroids, as the viscous fluxes); boundary faces carry none.
 *        With the reaction sensor, Omega is SENSOR_GAIN times the filtered sensor
 *        within the flame table's range of the cell's mixture fraction (0 outside),
 *        and s_L, delta_L those of the table there. With the progress sensor (gas = "flamelet"), Omega is the
 *        sensor of the table's normalized progress variable Lambda.
 */
struct ThickenedFlameFunctor {
    ThickenedFlame tf;
    Kokkos::View<uint32_t *> offsets_faces_of_cell;
    Kokkos::View<uint32_t *> faces_of_cell;
    Kokkos::View<int32_t *[2]> cells_of_face;
    Kokkos::View<rtype *[N_DIM]> normals;
    Kokkos::View<rtype *> face_area;
    Kokkos::View<rtype *> cell_volume;
    Kokkos::View<rtype *[N_DIM]> cell_coords;
    PeriodicMaps periodic;
    Kokkos::View<uint8_t *> face_shift;
    Kokkos::View<rtype *[3]> vorticity;
    Kokkos::View<rtype *[3][N_DIM]> gradients;
    Kokkos::View<rtype *[N_CONSERVATIVE]> W;
    Kokkos::View<rtype **, Kokkos::LayoutRight> values;  // (cell, [u, T, X])
    Kokkos::View<rtype *[3]> transport;
    Kokkos::View<rtype *> delta;
    Kokkos::View<rtype *[3]> fields;
    Kokkos::View<rtype *> time_scale;
    Kokkos::View<rtype *[3]> sgs;  // [mu_t, ...]
    Kokkos::View<double *> state;  // [..., beta] (Solver::les_state)
    Kokkos::View<rtype **, Kokkos::LayoutRight> scalars;  // sensor = "reaction": (cell, [Y, ...]); "progress": [Z, C]
    Kokkos::View<rtype *[3]> reaction;                     // sensor = "reaction": [filtered sensor, ., .]
    flamelet::Gas<> flamelet;                              // sensor = "progress"

    KOKKOS_INLINE_FUNCTION
    void operator()(const uint32_t c) const {
        double lap[3] = {};
        const bool colin = tf.efficiency == ThickenedFlame::Efficiency::CHARLETTE && !tf.eddy_viscosity_velocity;
        for (uint32_t k = offsets_faces_of_cell(c); colin && k < offsets_faces_of_cell(c + 1); k++) {
            const uint32_t f = faces_of_cell(k);
            const int32_t c0 = cells_of_face(f, 0), c1 = cells_of_face(f, 1);
            if (c1 < 0) continue;
            rtype n[N_DIM], n_vec[N_DIM], x1[N_DIM], d[N_DIM];
            FOR_I_DIM n_vec[i] = normals(f, i);
            unit<N_DIM>(n_vec, n);
            const uint8_t s = face_shift(f);
            FOR_I_DIM x1[i] = cell_coords(c1, i);
            periodic.forward(s, x1, d);
            FOR_I_DIM d[i] = d[i] - cell_coords(c0, i);
            const rtype d_n = dot<N_DIM>(d, n);
            const rtype sign = c0 == static_cast<int32_t>(c) ? 1.0_r : -1.0_r;
            // Cell 1's vorticity and its gradient in the face's (cell 0's) frame
            rtype q1[3], g1[3][N_DIM];
            for (uint8_t v = 0; v < 3; v++) {
                q1[v] = vorticity(c1, v);
                FOR_I_DIM g1[v][i] = gradients(c1, v, i);
            }
            const bool rotated = periodic.rotated();
            if (rotated) {
                periodic.rotate(s, q1);
                periodic.rotate_gradients(s, g1, 3, 0);
            }
            rtype g_n[3];
            for (uint8_t v = 0; v < 3; v++) {
                rtype g[N_DIM];
                FOR_I_DIM g[i] = 0.5_r * (gradients(c0, v, i) + g1[v][i]);
                const rtype dq = q1[v] - vorticity(c0, v);
                g_n[v] = dot<N_DIM>(g, n) + (dq - dot<N_DIM>(g, d)) / d_n;
            }
            if (rotated && sign < 0.0_r) periodic.unrotate(s, g_n);
            for (uint8_t v = 0; v < 3; v++) lap[v] += static_cast<double>(sign * face_area(f) * g_n[v]);
        }
        const double V = static_cast<double>(cell_volume(c)), D = static_cast<double>(delta(c));
        const double lap_norm = Kokkos::sqrt(lap[0] * lap[0] + lap[1] * lap[1] + lap[2] * lap[2]) / V;
        const double rho = static_cast<double>(W(c, 0));
        const double u_prime = tf.eddy_viscosity_velocity ? tf.C_u * static_cast<double>(sgs(c, 0)) / (rho * D)
                                                          : 2.0 * D * D * D * lap_norm;
        double omega, s_L = tf.s_L, delta_L = tf.delta_L;
        if (tf.sensor_type == ThickenedFlame::Sensor::REACTION) {
            double Z = tf.z_offset;
            for (uint32_t k = 0; k < tf.z_weights.extent(0); k++) Z += tf.z_weights(k) * static_cast<double>(scalars(c, k));
            const ThickenedFlame::Flame flame = tf.flame_of(Z);
            const double filtered = ThickenedFlame::SENSOR_GAIN * static_cast<double>(reaction(c, 0));
            omega = flame.flammable ? Kokkos::fmin(1.0, filtered) : 0.0;
            if (flame.flammable) {
                s_L = flame.s_L;
                delta_L = flame.delta_L;
            }
        } else if (tf.sensor_type == ThickenedFlame::Sensor::PROGRESS) {
            using G = flamelet::Gas<>;
            omega = ThickenedFlame::progress_sensor(flamelet.lambda(
                static_cast<double>(scalars(c, G::Z)), flamelet.cell_variance(c), static_cast<double>(scalars(c, G::C))));
        } else {
            omega = tf.sensor(static_cast<double>(values(c, N_DIM)));
        }
        const double F = tf.thickening(D, omega, delta_L);
        const double nu = static_cast<double>(transport(c, MU)) / rho;
        const double E = tf.capped(tf.efficiency == ThickenedFlame::Efficiency::DYNAMIC
                                       ? ThickenedFlame::dynamic_wrinkling(F, state(2))
                                       : tf.wrinkling(F, u_prime, nu, s_L, delta_L));
        fields(c, 0) = static_cast<rtype>(F);
        fields(c, 1) = static_cast<rtype>(E);
        fields(c, 2) = static_cast<rtype>(omega);
        time_scale(c) = static_cast<rtype>(E / F);
    }
};

/**
 * @brief Magnitude of the least-squares gradient of component `in` of an owned cell, written to component `out`,
 *        on the stencil of the viscous gradients with zero-gradient ghosts.
 */
struct GradientNormFunctor {
    LSQVertexGradientFunctor stencil;
    Kokkos::View<rtype *[3]> field;
    uint8_t in, out;

    KOKKOS_INLINE_FUNCTION
    void operator()(const uint32_t c) const {
        double g[N_DIM] = {};
        const double q_c = static_cast<double>(field(c, in));
        for (uint32_t k = stencil.offsets_cells_of_cell(c); k < stencil.offsets_cells_of_cell(c + 1); k++) {
            const double dq = static_cast<double>(field(stencil.cells_of_cell(k), in)) - q_c;
            FOR_I_DIM g[i] += static_cast<double>(stencil.weights.cells(k, i)) * dq;
        }
        stencil.for_each_image(c, [&](const uint32_t j, const uint32_t k) {
            const double dq = static_cast<double>(field(j, in)) - q_c;
            FOR_I_DIM g[i] += static_cast<double>(stencil.weights.images(k, i)) * dq;
        });
        double norm2 = 0.0;
        FOR_I_DIM norm2 += g[i] * g[i];
        field(c, out) = static_cast<rtype>(Kokkos::sqrt(norm2));
    }
};

/**
 * @brief The reaction sensor (component 0) of an owned cell zeroed where the flame is not premixed: where the
 *        least-squares gradients of the fuel (component 1) and oxidizer (component 2) mass fractions do not point
 *        the same way (Yamashita, Shimada & Takeno 1996).
 */
struct FlameIndexFunctor {
    LSQVertexGradientFunctor stencil;
    Kokkos::View<rtype *[3]> field;

    KOKKOS_INLINE_FUNCTION
    void operator()(const uint32_t c) const {
        double g[2][N_DIM] = {};
        for (uint32_t n = 0; n < 2; n++) {
            const double q_c = static_cast<double>(field(c, n + 1));
            for (uint32_t k = stencil.offsets_cells_of_cell(c); k < stencil.offsets_cells_of_cell(c + 1); k++) {
                const double dq = static_cast<double>(field(stencil.cells_of_cell(k), n + 1)) - q_c;
                FOR_I_DIM g[n][i] += static_cast<double>(stencil.weights.cells(k, i)) * dq;
            }
            stencil.for_each_image(c, [&](const uint32_t j, const uint32_t k) {
                const double dq = static_cast<double>(field(j, n + 1)) - q_c;
                FOR_I_DIM g[n][i] += static_cast<double>(stencil.weights.images(k, i)) * dq;
            });
        }
        double index = 0.0;
        FOR_I_DIM index += g[0][i] * g[1][i];
        if (!(index > 0.0)) field(c, 0) = 0.0_r;
    }
};

/**
 * @brief One pass of the dynamic efficiency's test filter on an owned cell: components 0 and 1 averaged over the
 *        cell and its vertex neighbors (in their canonical order), weighted by volume.
 */
struct TestFilterFunctor {
    Kokkos::View<uint32_t *> offsets;
    Kokkos::View<uint32_t *> neighbors;
    Kokkos::View<rtype *> volume;
    Kokkos::View<rtype *[3]> in, out;

    KOKKOS_INLINE_FUNCTION
    void operator()(const uint32_t c) const {
        double w = static_cast<double>(volume(c));
        double q[2] = {w * static_cast<double>(in(c, 0)), w * static_cast<double>(in(c, 1))};
        for (uint32_t k = offsets(c); k < offsets(c + 1); k++) {
            const uint32_t n = neighbors(k);
            const double v = static_cast<double>(volume(n));
            w += v;
            for (int i = 0; i < 2; i++) q[i] += v * static_cast<double>(in(n, i));
        }
        for (int i = 0; i < 2; i++) out(c, i) = static_cast<rtype>(q[i] / w);
        out(c, 2) = 0.0_r;
    }
};

/**
 * @brief Squared width 12 / d tr(cov) of one pass of the test filter at an owned cell, cov the volume-weighted
 *        covariance of the centroids of the cell and its vertex neighbors (8 h^2 on a uniform mesh of cubes of
 *        side h), as the test filter of the dynamic SGS procedure.
 */
struct TestFilterWidthFunctor {
    Kokkos::View<uint32_t *> offsets;
    Kokkos::View<uint32_t *> neighbors;
    ShiftRows neighbor_shift;
    Kokkos::View<rtype *[N_DIM]> shifts;
    Kokkos::View<rtype *[N_DIM]> cell_coords;
    Kokkos::View<rtype *> volume;
    Kokkos::View<rtype *> width2;

    KOKKOS_INLINE_FUNCTION
    void operator()(const uint32_t c) const {
        double w_sum = static_cast<double>(volume(c)), x1[N_DIM] = {}, x2[N_DIM] = {};
        for (uint32_t k = offsets(c); k < offsets(c + 1); k++) {
            const uint32_t n = neighbors(k);
            const double w = static_cast<double>(volume(n));
            const uint32_t s = neighbor_shift(k);
            w_sum += w;
            FOR_I_DIM {
                const double dx = static_cast<double>(cell_coords(n, i) - cell_coords(c, i)) +
                                  static_cast<double>(shifts(s, i));
                x1[i] += w * dx;
                x2[i] += w * dx * dx;
            }
        }
        double variance = 0.0;
        FOR_I_DIM variance += x2[i] / w_sum - (x1[i] / w_sum) * (x1[i] / w_sum);
        width2(c) = static_cast<rtype>(12.0 / N_DIM * variance);
    }
};

/**
 * @brief Terms [hat(|grad c|) V, |grad hat(c)| V, ln(gamma) |grad hat(c)| V, V / Delta_e] of an owned cell for the
 *        dynamic efficiency, gamma^2 = 1 + n_passes width^2 / Delta_e^2 the ratio of the test-filtered to the combustion
 *        filter width Delta_e = F_max delta_L; zero where the mesh needs no thickening (F_max = 1).
 */
struct DynamicEfficiencyFunctor {
    ThickenedFlame tf;
    Kokkos::View<rtype *> delta;
    Kokkos::View<rtype *> volume;
    Kokkos::View<rtype *> width2;
    Kokkos::View<rtype *[3]> filtered;  // [hat(c), hat(|grad c|), |grad hat(c)|]
    uint32_t n_passes;
    Kokkos::View<double *[4]> terms;

    KOKKOS_INLINE_FUNCTION
    void operator()(const uint32_t c) const {
        const double F_max = tf.thickening(static_cast<double>(delta(c)), 1.0);
        if (!(F_max > 1.0)) {
            for (int k = 0; k < 4; k++) terms(c, k) = 0.0;
            return;
        }
        const double V = static_cast<double>(volume(c)), delta_e = F_max * tf.delta_L;
        const double gamma2 = 1.0 + n_passes * static_cast<double>(width2(c)) / (delta_e * delta_e);
        terms(c, 0) = static_cast<double>(filtered(c, 1)) * V;
        terms(c, 1) = static_cast<double>(filtered(c, 2)) * V;
        terms(c, 2) = 0.5 * Kokkos::log(gamma2) * terms(c, 1);
        terms(c, 3) = V / delta_e;
    }
};

/**
 * @brief Thickened transport of each cell: conductivity and species
 *        diffusivities times E F; the SGS heat and species fluxes times
 *        1 - Omega (the thickened flame is resolved); the time step's
 *        diffusivity times E F.
 */
struct ThickenFunctor {
    Kokkos::View<rtype *[3]> fields;
    Kokkos::View<rtype *[3]> coefficients;
    Kokkos::View<double **, Kokkos::LayoutRight> diffusion;
    Kokkos::View<rtype *[3]> sgs;
    uint32_t n_species;

    KOKKOS_INLINE_FUNCTION
    void operator()(const uint32_t c) const {
        const rtype EF = fields(c, 0) * fields(c, 1), resolved = 1.0_r - fields(c, 2);
        coefficients(c, LAMBDA) *= EF;
        coefficients(c, NU_EFF) *= EF;
        // Species and thermal diffusion coefficients
        for (uint32_t k = 0; k < diffusion.extent(1); k++) diffusion(c, k) *= static_cast<double>(EF);
        if (sgs.extent(0) > 0) {
            sgs(c, 1) *= resolved;
            sgs(c, 2) *= resolved;
        }
    }
};

/** @brief The 3x3 velocity gradient d u_i / d x_j of a cell packed at 3 i + j (zero beyond N_DIM). */
KOKKOS_INLINE_FUNCTION
void packed_gradient(const SpeciesView & gradients, const uint32_t n, double g[3][3]) {
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) g[i][j] = 0.0;
    }
    for (uint8_t i = 0; i < N_DIM; i++) {
        for (uint8_t j = 0; j < N_DIM; j++) g[i][j] = static_cast<double>(gradients(n, 3 * i + j));
    }
}

KOKKOS_INLINE_FUNCTION
void deviatoric_strain(const double g[3][3], double s[3][3]) {
    const double third_trace = (g[0][0] + g[1][1] + g[2][2]) / 3.0;
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) s[i][j] = 0.5 * (g[i][j] + g[j][i]) - (i == j ? third_trace : 0.0);
    }
}

/** @brief rho Delta^2 D(g) S^d of every cell (owned and halo), filtered by DynamicProcedureFunctor. */
struct DynamicModelStressFunctor {
    SGSModel model;
    StateView flow;          // [rho, u, ...]
    SpeciesView gradients;   // d u_i / d x_j at 3 i + j
    Kokkos::View<rtype *> delta;
    Kokkos::View<double *[6]> model_stresses;  // xx, yy, zz, xy, xz, yz

    KOKKOS_INLINE_FUNCTION
    void operator()(const uint32_t n) const {
        double g[3][3], s[3][3];
        packed_gradient(gradients, n, g);
        deviatoric_strain(g, s);
        const double d = static_cast<double>(delta(n));
        const double q = static_cast<double>(flow(n, 0)) * d * d * LES::operator_of(model, g);
        model_stresses(n, 0) = q * s[0][0];
        model_stresses(n, 1) = q * s[1][1];
        model_stresses(n, 2) = q * s[2][2];
        model_stresses(n, 3) = q * s[0][1];
        model_stresses(n, 4) = q * s[0][2];
        model_stresses(n, 5) = q * s[1][2];
    }
};

/**
 * @brief Germano-identity terms [L^d : M, M : M] V of one owned cell for the global dynamic procedure
 *        (Germano et al. 1991, Lilly 1992; Favre-weighted as Moin et al. 1991), with the model's
 *        tau^d = -2 C^2 rho Delta^2 D(g) S^d. The test filter is the volume-weighted average over the cell
 *        and its vertex neighbors, of width Delta_hat^2 = Delta^2 + 12 / d tr(cov), cov the stencil's
 *        volume-weighted covariance of the centroids (Delta_hat = 3 Delta on uniform hexahedra);
 *        filtered gradients stand for the gradients of the filtered field.
 */
struct DynamicProcedureFunctor {
    SGSModel model;
    Kokkos::View<uint32_t *> offsets;
    Kokkos::View<uint32_t *> neighbors;
    ShiftRows neighbor_shift;
    PeriodicMaps periodic;
    Kokkos::View<rtype *[N_DIM]> cell_coords;
    Kokkos::View<rtype *> volume;
    Kokkos::View<rtype *> delta;
    StateView flow;
    SpeciesView gradients;
    Kokkos::View<double *[6]> model_stresses;
    Kokkos::View<double *[2]> terms;

    static constexpr uint32_t MAX_STENCIL = 160;  // cell + vertex neighbors (tetrahedra: up to about 100)

    /** @brief Component i of the position of stencil entry k (the cell itself for k == end) relative to cell c. */
    KOKKOS_INLINE_FUNCTION
    double relative(const uint32_t c, const uint32_t k, const uint32_t end, const uint8_t i) const {
        if (k == end) return 0.0;
        const uint32_t s = neighbor_shift(k);
        if (periodic.rotated()) {
            rtype x[N_DIM], y[N_DIM];
            for (uint8_t d = 0; d < N_DIM; d++) x[d] = cell_coords(neighbors(k), d);
            periodic.forward(s, x, y);
            return static_cast<double>(y[i] - cell_coords(c, i));
        }
        return static_cast<double>(cell_coords(neighbors(k), i) - cell_coords(c, i)) +
               static_cast<double>(periodic.shifts(s, i));
    }

    /** @brief A = Q A Q^T for the 3 x 3 tensor A, Q the rotation of shift row s in its first N_DIM rows and columns. */
    KOKKOS_INLINE_FUNCTION
    void turn(const uint8_t s, double A[3][3]) const {
        double B[3][3];
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                double sum = 0.0;
                for (int a = 0; a < 3; a++) {
                    for (int b = 0; b < 3; b++) sum += Q(s, i, a) * A[a][b] * Q(s, j, b);
                }
                B[i][j] = sum;
            }
        }
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) A[i][j] = B[i][j];
        }
    }

    KOKKOS_INLINE_FUNCTION
    double Q(const uint8_t s, const int i, const int j) const {
        if (i < N_DIM && j < N_DIM) return static_cast<double>(periodic.rotations(s, i, j));
        return i == j ? 1.0 : 0.0;
    }

    KOKKOS_INLINE_FUNCTION
    void operator()(const uint32_t c) const {
        double w_sum = 0.0, rho = 0.0, m[3] = {}, rho_uu[3][3] = {}, g[3][3] = {}, model_stress[3][3] = {};
        double x1[3] = {}, x2[3] = {};
        const uint32_t begin = offsets(c), end = offsets(c + 1);
        // The stencil in a canonical order (by relative position), so the sums do not depend on the local
        // numbering of the neighbors and the constant is bitwise independent of the rank count
        uint32_t order[MAX_STENCIL];
        const uint32_t size = Kokkos::min(end - begin + 1, static_cast<uint32_t>(MAX_STENCIL));
        for (uint32_t i = 0; i < size; i++) order[i] = begin + i;
        auto before = [&](const uint32_t ka, const uint32_t kb) {
            for (uint8_t i = 0; i < N_DIM; i++) {
                const double a = relative(c, ka, end, i), b = relative(c, kb, end, i);
                if (a != b) return a < b;
            }
            return false;
        };
        for (uint32_t i = 1; i < size; i++) {
            const uint32_t key = order[i];
            uint32_t j = i;
            while (j > 0 && before(key, order[j - 1])) {
                order[j] = order[j - 1];
                j--;
            }
            order[j] = key;
        }
        for (uint32_t o = 0; o < size; o++) {
            const uint32_t k = order[o];
            const uint32_t n = k < end ? neighbors(k) : c;
            const double w = static_cast<double>(volume(n));
            double u[3] = {}, gn[3][3], dx[3] = {};
            packed_gradient(gradients, n, gn);
            FOR_I_DIM {
                u[i] = static_cast<double>(flow(n, 1 + i));
                dx[i] = relative(c, k, end, i);
            }
            const double r = static_cast<double>(flow(n, 0));
            double q[3][3] = {{model_stresses(n, 0), model_stresses(n, 3), model_stresses(n, 4)},
                              {model_stresses(n, 3), model_stresses(n, 1), model_stresses(n, 5)},
                              {model_stresses(n, 4), model_stresses(n, 5), model_stresses(n, 2)}};
            if (k < end && periodic.rotated()) {
                // The neighbor's velocity and tensors in cell c's frame
                const uint8_t s = neighbor_shift(k);
                double v[3] = {u[0], u[1], u[2]};
                for (int i = 0; i < 3; i++) {
                    u[i] = 0.0;
                    for (int j = 0; j < 3; j++) u[i] += Q(s, i, j) * v[j];
                }
                turn(s, gn);
                turn(s, q);
            }
            w_sum += w;
            rho += w * r;
            for (int i = 0; i < 3; i++) {
                m[i] += w * r * u[i];
                x1[i] += w * dx[i];
                x2[i] += w * dx[i] * dx[i];
                for (int j = 0; j < 3; j++) {
                    rho_uu[i][j] += w * r * u[i] * u[j];
                    g[i][j] += w * gn[i][j];
                    model_stress[i][j] += w * q[i][j];
                }
            }
        }
        double variance = 0.0;
        for (int i = 0; i < 3; i++) {
            x1[i] /= w_sum;
            variance += x2[i] / w_sum - x1[i] * x1[i];
        }
        const double d = static_cast<double>(delta(c));
        const double delta_hat2 = d * d + 12.0 / N_DIM * variance;
        rho /= w_sum;
        for (int i = 0; i < 3; i++) {
            m[i] /= w_sum;
            for (int j = 0; j < 3; j++) {
                rho_uu[i][j] /= w_sum;
                g[i][j] /= w_sum;
                model_stress[i][j] /= w_sum;
            }
        }
        double s_hat[3][3];
        deviatoric_strain(g, s_hat);
        const double nu_hat = delta_hat2 * LES::operator_of(model, g);
        double L[3][3], M[3][3], trace = 0.0;
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                L[i][j] = rho_uu[i][j] - m[i] * m[j] / rho;
                M[i][j] = 2.0 * (model_stress[i][j] - rho * nu_hat * s_hat[i][j]);
            }
            trace += L[i][i];
        }
        double lm = 0.0, mm = 0.0;
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                lm += (L[i][j] - (i == j ? trace / 3.0 : 0.0)) * M[i][j];
                mm += M[i][j] * M[i][j];
            }
        }
        const double V = static_cast<double>(volume(c));
        terms(c, 0) = lm * V;
        terms(c, 1) = mm * V;
    }
};

/**
 * @brief Extents h_1 <= h_2 <= h_3 of a 3D cell: V over the eigenvalues of its projected-area tensor
 *        1/2 sum_f A_f A_f^T / |A_f| (exact for boxes; equal for regular tetrahedra). Faces only, so cells
 *        on periodic boundaries need no node unwrapping.
 */
std::array<double, 3> cell_extents(const Mesh & mesh, const uint32_t c) {
    // Faces summed in a canonical order, so the extents do not depend on the local face numbering
    std::vector<std::array<double, 3>> normals;
    for (uint32_t k = mesh.h_offsets_faces_of_cell(c); k < mesh.h_offsets_faces_of_cell(c + 1); k++) {
        const uint32_t f = mesh.h_faces_of_cell(k);
        std::array<double, 3> n = {};
        FOR_I_DIM n[i] = static_cast<double>(mesh.h_face_normals(f, i));
        // n n^T does not depend on the orientation: make the first nonzero component positive
        const double sign = n[0] != 0.0 ? n[0] : (n[1] != 0.0 ? n[1] : n[2]);
        if (sign < 0.0) {
            for (double & v : n) v = -v;
        }
        normals.push_back(n);
    }
    std::sort(normals.begin(), normals.end());
    double a[3][3] = {};
    for (const auto & n : normals) {
        const double norm = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        for (size_t i = 0; i < 3; i++) {
            for (size_t j = 0; j < 3; j++) a[i][j] += 0.5 * n[i] * n[j] / norm;
        }
    }
    // Cyclic Jacobi rotations of the symmetric tensor
    for (int sweep = 0; sweep < 50; sweep++) {
        const double off = a[0][1] * a[0][1] + a[0][2] * a[0][2] + a[1][2] * a[1][2];
        if (off < 1e-30 * (a[0][0] * a[0][0] + a[1][1] * a[1][1] + a[2][2] * a[2][2])) break;
        for (int p = 0; p < 2; p++) {
            for (int q = p + 1; q < 3; q++) {
                if (a[p][q] == 0.0) continue;
                const double theta = 0.5 * std::atan2(2.0 * a[p][q], a[q][q] - a[p][p]);
                const double cs = std::cos(theta), sn = std::sin(theta);
                for (int k = 0; k < 3; k++) {
                    const double akp = a[k][p], akq = a[k][q];
                    a[k][p] = cs * akp - sn * akq;
                    a[k][q] = sn * akp + cs * akq;
                }
                for (int k = 0; k < 3; k++) {
                    const double apk = a[p][k], aqk = a[q][k];
                    a[p][k] = cs * apk - sn * aqk;
                    a[q][k] = sn * apk + cs * aqk;
                }
            }
        }
    }
    const double V = static_cast<double>(mesh.h_cell_volume(c));
    std::array<double, 3> h = {V / a[0][0], V / a[1][1], V / a[2][2]};
    std::sort(h.begin(), h.end());
    return h;
}

} // namespace

void Solver::update_thickened_flame() {
    // calc_dt has filled the halo of the state
    eddy_viscosity_of_state(mesh->n_cells);
    if (thickened_flame.efficiency == ThickenedFlame::Efficiency::DYNAMIC) {
        update_dynamic_efficiency();
    } else {
        gated::parallel_for("tfles_vorticity", mesh->n_cells, VorticityFunctor{transport_gradients, les_velocity_gradients, tfles_vorticity});
        // The vorticity of outer halo cells misses neighbors: take the owners' before differentiating it again
        exchange_cell_vectors(tfles_vorticity);
        gated::parallel_for("tfles_vorticity_gradient", mesh->n_cells,
                             VorticityGradientFunctor{viscous_gradient(), tfles_vorticity, tfles_gradients});
    }
    const bool reaction = thickened_flame.sensor_type == ThickenedFlame::Sensor::REACTION;
    if (reaction) update_reaction_sensor();
    gated::parallel_for("tfles_fields", mesh->n_owned(),
                         ThickenedFlameFunctor{thickened_flame, mesh->offsets_faces_of_cell, mesh->faces_of_cell,
                                               mesh->cells_of_face, mesh->face_normals, mesh->face_area,
                                               mesh->cell_volume, mesh->cell_coords, mesh->periodic_maps(),
                                               mesh->face_shift,
                                               tfles_vorticity, tfles_gradients, W_cells, transport_values,
                                               cell_transport, les_delta, tfles_fields, chem_time_scale,
                                               les_coefficients, les_state, cell_scalars,
                                               reaction ? tfles_test[ThickenedFlame::SENSOR_PASSES % 2]
                                                        : Kokkos::View<rtype *[3]>(),
                                               mixture.flamelet});
    // Halo cells take their owners' fields: the face diffusivities need them
    exchange_cell_vectors(tfles_fields);
}

void Solver::update_reaction_sensor() {
    const uint32_t n_owned = mesh->n_owned();
    cell_chemistry.heat_release(conservatives, species, T_seed, hrr, production, n_owned);
    const ThickenedFlame tf = thickened_flame;
    Kokkos::View<rtype **, Kokkos::LayoutRight> Y = cell_scalars, w = production;
    Kokkos::View<rtype *[3]> sensor = tfles_test[0], filtered = tfles_test[1];
    gated::parallel_for("tfles_reaction_sensor", mesh->n_cells, KOKKOS_LAMBDA(const uint32_t c) {
        sensor(c, 0) = 0.0_r;
        sensor(c, 1) = Y(c, tf.sensor_species);
        sensor(c, 2) = Y(c, tf.oxidizer_species);
        if (c >= n_owned) return;
        double Z = tf.z_offset;
        for (uint32_t k = 0; k < tf.z_weights.extent(0); k++) Z += tf.z_weights(k) * static_cast<double>(Y(c, k));
        const ThickenedFlame::Flame flame = tf.flame_of(Z);
        const double rate = -static_cast<double>(w(c, tf.sensor_species));
        sensor(c, 0) = static_cast<rtype>(flame.flammable ? ThickenedFlame::reaction_sensor(rate, flame.omega_max) : 0.0);
    });
    gated::parallel_for("tfles_flame_index", n_owned, FlameIndexFunctor{viscous_gradient(), sensor});
    exchange_cell_vectors(sensor);
    for (uint32_t pass = 0; pass < ThickenedFlame::SENSOR_PASSES; pass++) {
        gated::parallel_for("tfles_sensor_filter", n_owned,
                            TestFilterFunctor{viscous_gradient().offsets_cells_of_cell, viscous_gradient().cells_of_cell,
                                              mesh->cell_volume, sensor, filtered});
        // The fields read the last pass on owned cells only
        if (pass + 1 < ThickenedFlame::SENSOR_PASSES) exchange_cell_vectors(filtered);
        std::swap(sensor, filtered);
    }
}

void Solver::update_dynamic_efficiency() {
    if (tfles_test_passes == 0) return;
    const uint32_t n_owned = mesh->n_owned();
    const ThickenedFlame tf = thickened_flame;
    Kokkos::View<rtype **, Kokkos::LayoutRight> values = transport_values, scalars = cell_scalars;
    const flamelet::Gas<> gas = mixture.flamelet;
    Kokkos::View<rtype *[3]> progress = tfles_test[0], filtered = tfles_test[1];
    gated::parallel_for("tfles_progress", mesh->n_cells, KOKKOS_LAMBDA(const uint32_t c) {
        using G = flamelet::Gas<>;
        progress(c, 0) = static_cast<rtype>(
            tf.sensor_type == ThickenedFlame::Sensor::PROGRESS
                ? gas.lambda(static_cast<double>(scalars(c, G::Z)), gas.cell_variance(c),
                             static_cast<double>(scalars(c, G::C)))
                : tf.progress(static_cast<double>(values(c, N_DIM))));
    });
    gated::parallel_for("tfles_progress_gradient", n_owned, GradientNormFunctor{viscous_gradient(), progress, 0, 1});
    exchange_cell_vectors(progress);
    for (uint32_t pass = 0; pass < tfles_test_passes; pass++) {
        gated::parallel_for("tfles_test_filter", n_owned,
                            TestFilterFunctor{viscous_gradient().offsets_cells_of_cell, viscous_gradient().cells_of_cell,
                                              mesh->cell_volume, progress, filtered});
        exchange_cell_vectors(filtered);
        std::swap(progress, filtered);
    }
    gated::parallel_for("tfles_filtered_gradient", n_owned, GradientNormFunctor{viscous_gradient(), progress, 0, 2});
    gated::parallel_for("tfles_dynamic_terms", n_owned,
                         DynamicEfficiencyFunctor{tf, les_delta, mesh->cell_volume, tfles_test_width2, progress,
                                                  tfles_test_passes, tfles_dynamic_terms});
    tfles_dynamic_sums.sum(tfles_dynamic_terms);
    const Kokkos::View<double *> sums = tfles_dynamic_sums.sums(), state = les_state;
    gated::parallel_for("tfles_dynamic_beta", 1, KOKKOS_LAMBDA(const int) {
        const double resolved = sums(0), test = sums(1), log_gamma = sums(2), scale = sums(3);
        // beta = ln(<hat(|grad c|)> / <|grad hat(c)|>) / <ln gamma>, a function of the state alone (restarts
        // reproduce). A resolved surface below 1e-6 of the thickened volume over Delta_e is round-off in a
        // uniform field: no flame
        const bool flame = test > 1e-6 * scale && log_gamma > 0.0;
        const double beta = Kokkos::log(resolved / test) / (log_gamma / test);
        state(2) = flame ? (beta < 0.0 ? 0.0 : (1.0 < beta ? 1.0 : beta)) : 0.0;
    });
}

void Solver::init_dynamic_efficiency() {
    const uint32_t n_owned = mesh->n_owned();
    tfles_test_width2 = Kokkos::View<rtype *>("tfles_test_width2", n_owned);
    gated::parallel_for("tfles_test_width", n_owned,
                        TestFilterWidthFunctor{viscous_gradient().offsets_cells_of_cell, viscous_gradient().cells_of_cell,
                                               viscous_gradient().cells_of_cell_shift, mesh->shifts, mesh->cell_coords,
                                               mesh->cell_volume, tfles_test_width2});
    tfles_dynamic_terms = Kokkos::View<double *[4]>("tfles_dynamic_terms", n_owned);
    tfles_dynamic_sums = ExactSums(4, n_owned, is_distributed(), halo.uses_nccl());
    // Passes of the test filter: enough for its width to reach the combustion filter width F_max delta_L on
    // average over the thickened cells (gamma >= sqrt(2); 4 passes on uniform hexahedra at n_res = 5)
    Kokkos::View<double *[2]> ratio("tfles_test_ratio", n_owned);
    const ThickenedFlame tf = thickened_flame;
    Kokkos::View<rtype *> delta = les_delta, volume = mesh->cell_volume, width2 = tfles_test_width2;
    gated::parallel_for("tfles_test_ratio", n_owned, KOKKOS_LAMBDA(const uint32_t c) {
        const double F_max = tf.thickening(static_cast<double>(delta(c)), 1.0);
        const double delta_e = F_max * tf.delta_L, V = static_cast<double>(volume(c));
        const bool thick = F_max > 1.0;
        ratio(c, 0) = thick ? delta_e * delta_e / static_cast<double>(width2(c)) * V : 0.0;
        ratio(c, 1) = thick ? V : 0.0;
    });
    const auto [weighted, thickened] = exact_sums(ratio, n_owned, is_distributed());
    tfles_test_passes = thickened > 0.0 ? static_cast<uint32_t>(std::clamp(std::ceil(weighted / thickened), 1.0, 64.0)) : 0;
    tfles_test[0] = Kokkos::View<rtype *[3]>("tfles_test_a", mesh->n_cells);
    tfles_test[1] = Kokkos::View<rtype *[3]>("tfles_test_b", mesh->n_cells);
}

void Solver::read_reaction_sensor(const Input & combustion) {
    const derived::MixtureFraction z = derived::mixture_fraction(
        input, combustion, "les.combustion", *mixture_model, "docs/guide/les.md#non-premixed-and-partially-premixed-flames");
    const std::string name = find_value_or<std::string>(
        combustion, "sensor_species",
        z.fuel_species >= 0 ? mixture_model->mechanism().species_names()[static_cast<uint32_t>(z.fuel_species)] : "");
    const int32_t k = mixture_model->mechanism().species_index(name);
    if (k < 0) throw mixture_model->unknown_species(combustion, "sensor_species", name);
    thickened_flame.sensor_species = static_cast<uint32_t>(k);
    if (z.oxidizer_species < 0)
        throw InputError(Diagnostic{.key = "les.combustion.oxidizer",
                                    .line = line_of(combustion, "oxidizer"),
                                    .message = "the oxidizer stream has no species with O and without C or H, "
                                               "whose gradient the flame index compares with the fuel's",
                                    .fix = "Give an oxidizer stream with O2 (or another oxidizer)",
                                    .docs = "docs/guide/les.md#non-premixed-and-partially-premixed-flames"});
    thickened_flame.oxidizer_species = static_cast<uint32_t>(z.oxidizer_species);
    thickened_flame.z_offset = z.offset;
    thickened_flame.z_weights = Kokkos::View<double *>("tfles_z_weights", z.weights.size());
    auto h = Kokkos::create_mirror_view(thickened_flame.z_weights);
    for (size_t i = 0; i < z.weights.size(); i++) h(i) = z.weights[i];
    Kokkos::deep_copy(thickened_flame.z_weights, h);
}

void Solver::update_partially_stirred_reactor() {
    const uint32_t n_owned = mesh->n_owned();
    cell_chemistry.heat_release(conservatives, species, T_seed, hrr, production, n_owned);
    const PartiallyStirredReactor model = pasr;
    const Mixture gas = mixture;
    Kokkos::View<rtype *[N_CONSERVATIVE]> W = W_cells;
    ScalarView scalars = cell_scalars;
    Kokkos::View<rtype **, Kokkos::LayoutRight> values = transport_values;
    Kokkos::View<rtype *[3]> transport = cell_transport, sgs = les_coefficients;
    Kokkos::View<rtype *> q = hrr, delta = les_delta, kappa = chem_time_scale;
    gated::parallel_for("pasr_fraction", n_owned, KOKKOS_LAMBDA(const uint32_t c) {
        const double rho = static_cast<double>(W(c, 0));
        const double T = static_cast<double>(values(c, N_DIM));
        const ScalarMassFractions y{&scalars(c, 0)};
        const double rho_cp_T = rho * gas.thermo.cp_mass(T, y) * T;
        kappa(c) = static_cast<rtype>(model.fraction(rho_cp_T, static_cast<double>(q(c)), static_cast<double>(delta(c)),
                                                     static_cast<double>(transport(c, 0)) / rho,
                                                     static_cast<double>(sgs(c, 0)) / rho));
    });
}

void Solver::update_dynamic_constant() {
    const uint32_t n_owned = mesh->n_owned();
    StateView flow = dynamic_halo.flow;
    SpeciesView g = dynamic_halo.species;
    Kokkos::View<rtype *[N_CONSERVATIVE]> W = W_cells;
    if (les.reconstruction_gradients) {
        Kokkos::View<rtype *[N_DIM][N_DIM]> lg = les_velocity_gradients;
        gated::parallel_for("dynamic_pack", n_owned, KOKKOS_LAMBDA(const uint32_t c) {
            FOR_I_CONSERVATIVE flow(c, i) = W(c, i);
            for (uint8_t i = 0; i < N_DIM; i++) {
                for (uint8_t j = 0; j < N_DIM; j++) g(c, 3 * i + j) = lg(c, i, j);
            }
        });
    } else if (is_mixture()) {
        Kokkos::View<rtype ***, Kokkos::LayoutRight> tg = transport_gradients;
        gated::parallel_for("dynamic_pack", n_owned, KOKKOS_LAMBDA(const uint32_t c) {
            FOR_I_CONSERVATIVE flow(c, i) = W(c, i);
            for (uint8_t i = 0; i < N_DIM; i++) {
                for (uint8_t j = 0; j < N_DIM; j++) g(c, 3 * i + j) = tg(c, i, j);
            }
        });
    } else {
        Kokkos::View<rtype *[N_CONSERVATIVE][N_DIM]> vg = viscous_gradients;
        gated::parallel_for("dynamic_pack", n_owned, KOKKOS_LAMBDA(const uint32_t c) {
            FOR_I_CONSERVATIVE flow(c, i) = W(c, i);
            for (uint8_t i = 0; i < N_DIM; i++) {
                for (uint8_t j = 0; j < N_DIM; j++) g(c, 3 * i + j) = vg(c, 1 + i, j);
            }
        });
    }
    if (halo.active()) halo.exchange(dynamic_halo);
    gated::parallel_for("dynamic_stresses", mesh->n_cells,
                         DynamicModelStressFunctor{les.model, flow, g, les_width, dynamic_stresses});
    gated::parallel_for("dynamic_terms", n_owned,
                        DynamicProcedureFunctor{les.model, viscous_gradient().offsets_cells_of_cell,
                                                viscous_gradient().cells_of_cell, viscous_gradient().cells_of_cell_shift,
                                                mesh->periodic_maps(), mesh->cell_coords,
                                                mesh->cell_volume, les_width, flow, g, dynamic_stresses,
                                                dynamic_terms});
    dynamic_sums.sum(dynamic_terms);
    const Kokkos::View<double *> sums = dynamic_sums.sums(), state = les_state;
    const bool vreman = les.model == SGSModel::VREMAN;
    gated::parallel_for("dynamic_constant", 1, KOKKOS_LAMBDA(const int) {
        // C^2 (Vreman: c) = <L:M> / <M:M>, clipped at zero; a field without resolved strain keeps the previous one
        if (!(sums(1) > 0.0)) return;
        const double ratio = sums(0) / sums(1);
        const double c2 = 0.0 < ratio ? ratio : 0.0;
        state(0) = static_cast<double>(static_cast<rtype>(vreman ? c2 : Kokkos::sqrt(c2)));
        state(1) = ratio;
    });
}

double Solver::les_value(const int k) const {
    if (!les_state.is_allocated()) return 0.0;
    double v = 0.0;
    Kokkos::deep_copy(v, Kokkos::subview(les_state, k));
    return v;
}

void Solver::exchange_cell_vectors(const Kokkos::View<rtype *[3]> & v) {
    if (!halo.active()) return;
    SpeciesView packed = tfles_halo.species;
    gated::parallel_for("halo_pack", mesh->n_cells, KOKKOS_LAMBDA(const uint32_t c) {
        for (int k = 0; k < 3; k++) packed(c, k) = v(c, k);
    });
    halo.exchange(tfles_halo);
    gated::parallel_for("halo_unpack", mesh->n_cells, KOKKOS_LAMBDA(const uint32_t c) {
        for (int k = 0; k < 3; k++) v(c, k) = packed(c, k);
    });
}

void Solver::thicken_transport() {
    gated::parallel_for("tfles_thicken", mesh->n_cells,
                         ThickenFunctor{tfles_fields, cell_transport, cell_diffusion, les_coefficients,
                                        mixture.n_species});
}

void Solver::read_les() {
    if (!les_on) return;
    les = LES::from_input(input, is_mixture());
    if (les.model == SGSModel::PLUGIN) {
        const Input & table = input.at("les");
        les_plugin = plugins::make(*plugins::subgrid_model(input, find_value<std::string>(table, "model")), table, "les",
                                   species_names);
    }
    if (axisymmetric) throw InputError("[les] is not available for axisymmetric runs.");
    if (les.reconstruction_gradients && face_reconstruction_type != FaceReconstructionType::TENO) {
        throw InputError("les.gradients = \"reconstruction\" takes the models' velocity gradients from the "
                         "central polynomials of a TENO reconstruction, but this run reconstructs with " +
                         FACE_RECONSTRUCTION_NAMES.at(face_reconstruction_type) +
                         ". Set [numerics.face_reconstruction] type = \"TENO\", or remove the key "
                         "(docs/guide/les.md).");
    }
    if (!(reacting || progress_source) || !is_viscous()) { // unread, so the key catalog leaves it out
        if (input.at("les").as_table().entries().contains("combustion")) {
            throw InputError("[les.combustion] needs a reacting viscous mixture (gas = \"mixture\", navier_stokes, "
                             "[chemistry]) or a reacting gas = \"flamelet\" with navier_stokes.");
        }
        return;
    }
    if (!input.at("les").contains("combustion")) return;
    const Input & combustion = input.at("les").at("combustion");
    const std::unordered_map<std::string, bool> models = {{"pasr", true}, {"tfles", false}};
    if (find_option(models, "les.combustion.model", find_value<std::string>(combustion, "model"),
                    line_of(combustion, "model"))
            ->second) {
        pasr = PartiallyStirredReactor::from_input(combustion);
        pasr_on = true;
        return;
    }
    thickened_flame = ThickenedFlame::from_input(
        combustion, mixture.tabulated(),
        mixture.tabulated() ? mixture_model->flamelet().laminar_flame() : std::optional<std::array<double, 2>>());
    tfles_on = true;
    if (thickened_flame.sensor_type == ThickenedFlame::Sensor::REACTION) read_reaction_sensor(combustion);
}

void Solver::init_les() {
    if (!les_on) return;
    // TFLES's setup reads the vertex neighbors
    init_vertex_gradient();
    les_delta = Kokkos::View<rtype *>("les_delta", mesh->n_cells);
    auto h_delta = Kokkos::create_mirror_view(les_delta);
    for (uint32_t c = 0; c < mesh->n_cells; c++) h_delta(c) = std::pow(mesh->h_cell_volume(c), 1.0_r / N_DIM);
    Kokkos::deep_copy(les_delta, h_delta);
    les_width = les_delta;
    if (les_plugin) les_operator = Kokkos::View<double *>("les_operator", mesh->n_cells);
    if (les.scotti) {
        les_width = Kokkos::View<rtype *>("les_width", mesh->n_cells);
        auto h_width = Kokkos::create_mirror_view(les_width);
        for (uint32_t c = 0; c < mesh->n_owned(); c++) {
            const std::array<double, 3> h = cell_extents(*mesh, c);
            h_width(c) = h_delta(c) * static_cast<rtype>(LES::scotti_factor(h[0], h[1], h[2]));
        }
        // Halo cells lack some of their faces here: take their owners' widths
        if (halo.active()) {
            State packed("les_width_halo", mesh->n_cells, 1);
            auto h_packed = Kokkos::create_mirror_view(packed.species);
            for (uint32_t c = 0; c < mesh->n_owned(); c++) h_packed(c, 0) = h_width(c);
            Kokkos::deep_copy(packed.species, h_packed);
            halo.exchange(packed);
            Kokkos::deep_copy(h_packed, packed.species);
            for (uint32_t c = mesh->n_owned(); c < mesh->n_cells; c++) h_width(c) = h_packed(c, 0);
        }
        Kokkos::deep_copy(les_width, h_width);
    }
    if (les.dynamic) {
        dynamic_halo = State("dynamic_halo", mesh->n_cells, 9);
        dynamic_terms = Kokkos::View<double *[2]>("dynamic_terms", mesh->n_owned());
        dynamic_sums = ExactSums(2, mesh->n_owned(), is_distributed(), halo.uses_nccl());
        dynamic_stresses = Kokkos::View<double *[6]>("dynamic_stresses", mesh->n_cells);
    }
    les_coefficients = Kokkos::View<rtype *[3]>("les_coefficients", mesh->n_cells);
    if (mixture.tabulated() && mixture_model->flamelet().variance() != flamelet::FlameletModel::Variance::NONE) {
        flamelet_variance = Kokkos::View<rtype *>("flamelet_variance", mesh->n_cells);
        h_flamelet_variance = pinned_mirrors(flamelet_variance);
        if (halo.active() && !mixture.flamelet.second_moment) {
            flamelet_halo = State("flamelet_variance_halo", mesh->n_cells, 1);
        }
        mixture.flamelet.variance = flamelet_variance;
    }
    les_state = Kokkos::View<double *>("les_state", 3);
    Kokkos::deep_copy(Kokkos::subview(les_state, 0), static_cast<double>(les.C));
    h_les_coefficients = pinned_mirrors(les_coefficients);
    if (find_value_or<std::string>(input, "numerics", "viscous_gradients", "least_squares") == "reconstruction") {
        if (!les.reconstruction_gradients && input.at("les").contains("gradients")) {
            throw InputError({.key = "les.gradients",
                              .line = line_of(input.at("les"), "gradients"),
                              .message = "\"least_squares\" contradicts numerics.viscous_gradients = "
                                         "\"reconstruction\": the models take the gradients the viscous fluxes take",
                              .fix = "Remove les.gradients",
                              .docs = "docs/guide/les.md#gradients-of-the-reconstruction"});
        }
        les.reconstruction_gradients = true;
    }
    if (les.reconstruction_gradients) {
        reconstruction_gradients.polynomial =
            Kokkos::View<rtype *[N_CONSERVATIVE][N_DIM]>("les_polynomial_gradients", mesh->n_cells);
        dynamic_cast<TENO &>(*face_reconstruction).smooth_gradients = reconstruction_gradients.polynomial;
        reconstruction_gradients.of_state =
            Kokkos::View<rtype *[N_CONSERVATIVE][N_DIM]>("les_state_polynomial_gradients", mesh->n_owned());
        if (halo.active()) {
            reconstruction_gradients.halo = State("les_gradients_halo", mesh->n_cells, N_DIM * N_DIM);
            reconstruction_gradients.troubled = Kokkos::View<rtype *>("les_troubled", mesh->n_owned());
        }
        les_velocity_gradients = Kokkos::View<rtype *[N_DIM][N_DIM]>("les_velocity_gradients", mesh->n_cells);
    }
    if (pasr_on) {
        chem_time_scale = Kokkos::View<rtype *>("chem_time_scale", mesh->n_cells);
        h_chem_time_scale = pinned_mirrors(chem_time_scale);
        Kokkos::deep_copy(chem_time_scale, 1.0_r);
        return;
    }
    if (!tfles_on) return;
    if (thickened_flame.sensor_type == ThickenedFlame::Sensor::REACTION) {
        tfles_test[0] = Kokkos::View<rtype *[3]>("tfles_sensor_a", mesh->n_cells);
        tfles_test[1] = Kokkos::View<rtype *[3]>("tfles_sensor_b", mesh->n_cells);
    }
    Kokkos::deep_copy(Kokkos::subview(les_state, 2), thickened_flame.beta);
    tfles_fields = Kokkos::View<rtype *[3]>("tfles_fields", mesh->n_cells);
    h_tfles_fields = pinned_mirrors(tfles_fields);
    chem_time_scale = Kokkos::View<rtype *>("chem_time_scale", mesh->n_cells);
    tfles_halo = State("tfles_halo", mesh->n_cells, 3);
    if (thickened_flame.efficiency == ThickenedFlame::Efficiency::DYNAMIC) {
        init_dynamic_efficiency();
        return;
    }
    tfles_vorticity = Kokkos::View<rtype *[3]>("tfles_vorticity", mesh->n_cells);
    tfles_gradients = Kokkos::View<rtype *[3][N_DIM]>("tfles_gradients", mesh->n_cells);
}

void Solver::update_eddy_viscosity(const uint32_t n, const bool of_state) {
    if (les.reconstruction_gradients) update_reconstruction_gradients(n, of_state);
    if (les_plugin) evaluate_les_plugin(n);
    if (is_mixture()) {
        gated::parallel_for("eddy_viscosity", n,
                             MixtureEddyViscosityFunctor{les, mixture, W_cells, cell_scalars, transport_values,
                                                         transport_gradients, les_velocity_gradients, les_width,
                                                         cell_transport, les_coefficients, les_state, les_operator});
    } else {
        gated::parallel_for("eddy_viscosity", n,
                             EddyViscosityFunctor{les, physics.cp, W_cells, viscous_gradients, les_velocity_gradients,
                                                  les_width, les_coefficients, les_state, les_operator});
    }
}

void Solver::evaluate_les_plugin(const uint32_t n) {
    mallard::plugin::SubgridLaunch l;
    l.n_cells = n;
    l.gate = gated::flag();
    if (les_velocity_gradients.is_allocated()) {
        const auto & g = les_velocity_gradients;
        l.gradient = {g.data(), g.stride(0), g.stride(1), g.stride(2)};
    } else if (is_mixture()) {
        const auto & g = transport_gradients;
        l.gradient = {g.data(), g.stride(0), g.stride(1), g.stride(2)};
    } else {
        const auto & g = viscous_gradients;
        l.gradient = {g.data() + g.stride(1), g.stride(0), g.stride(1), g.stride(2)};
    }
    l.W = {W_cells.data(), W_cells.stride(0), W_cells.stride(1)};
    const auto & x = mesh->cell_coords;
    l.x = {x.data(), x.stride(0), x.stride(1)};
    l.delta = les_width.data();
    l.D = les_operator.data();
    les_plugin->evaluate(l);
}

void Solver::update_reconstruction_gradients(const uint32_t n, const bool of_state) {
    const uint32_t n_owned = mesh->n_owned();
    ReconstructionGradients & r = reconstruction_gradients;
    const auto & teno = dynamic_cast<const TENO &>(*face_reconstruction);
    Kokkos::View<rtype *> sigma = of_state && reconstruction_started ? r.troubled : teno.troubled;
    const rtype threshold = teno.sigma_threshold;
    Kokkos::View<rtype *[N_CONSERVATIVE][N_DIM]> P = of_state ? r.of_state : r.polynomial, G = viscous_gradients;
    Kokkos::View<rtype ***, Kokkos::LayoutRight> T = transport_gradients;
    Kokkos::View<rtype *[N_DIM][N_DIM]> g = les_velocity_gradients;
    const bool mixture_gradients = is_mixture();
    gated::parallel_for("les_reconstruction_gradients", n_owned, KOKKOS_LAMBDA(const uint32_t c) {
        const bool smooth = sigma(c) < threshold;
        FOR_I_DIM for (uint8_t j = 0; j < N_DIM; j++) {
            g(c, i, j) = smooth ? P(c, 1 + i, j) : mixture_gradients ? T(c, i, j) : G(c, 1 + i, j);
        }
    });
    if (n <= n_owned) return;
    if (!halo.active()) {
        gated::parallel_for("les_gradients_rest", Kokkos::RangePolicy<>(n_owned, n), KOKKOS_LAMBDA(const uint32_t c) {
            FOR_I_DIM for (uint8_t j = 0; j < N_DIM; j++) g(c, i, j) = mixture_gradients ? T(c, i, j) : G(c, 1 + i, j);
        });
        return;
    }
    SpeciesView packed = r.halo.species;
    gated::parallel_for("les_gradients_pack", n_owned, KOKKOS_LAMBDA(const uint32_t c) {
        FOR_I_DIM for (uint8_t j = 0; j < N_DIM; j++) packed(c, i * N_DIM + j) = g(c, i, j);
    });
    halo.exchange(r.halo);
    gated::parallel_for("les_gradients_unpack", Kokkos::RangePolicy<>(n_owned, n), KOKKOS_LAMBDA(const uint32_t c) {
        FOR_I_DIM for (uint8_t j = 0; j < N_DIM; j++) g(c, i, j) = packed(c, i * N_DIM + j);
    });
}

void Solver::eddy_viscosity_of_state(const uint32_t n) {
    update_boundary_states(t);
    if (is_mixture()) {
        update_cell_states(state(), false);
        gated::parallel_for("mixture_transport", mesh->n_cells,
                             MixtureTransportFunctor{mixture, W_cells, cell_scalars, cell_transport, cell_diffusion,
                                                     transport_values});
        with_rotations(mesh->periodic_maps(), [&](auto rotations) {
            gated::parallel_for("mixture_gradients", n,
                                 MixtureGradientFunctor<decltype(rotations)::value>{
                                     viscous_gradient(), transport_values, transport_gradients, bc_transport_values,
                                     mixture.n_species, cell_transport, mixture.flamelet});
        });
    } else {
        const Euler phys = physics;
        StateView U = conservatives;
        Kokkos::View<rtype *[N_CONSERVATIVE]> W = W_cells;
        gated::parallel_for("les_W", mesh->n_cells, KOKKOS_LAMBDA(const uint32_t c) {
            rtype cons[N_CONSERVATIVE], W_c[N_CONSERVATIVE];
            FOR_I_CONSERVATIVE cons[i] = U(c, i);
            phys.compute_W_from_conservatives(W_c, cons);
            FOR_I_CONSERVATIVE W(c, i) = W_c[i];
        });
        gated::parallel_for("les_gradients", HeavyRange<>(0, n), viscous_gradient());
    }
    // The right-hand side's reconstruction writes the polynomials' gradients of its stage, and may be running;
    // here, those of this state
    if (les.reconstruction_gradients) {
        face_reconstruction->cell_gradients(W_cells, reconstruction_gradients.of_state, mesh->n_owned());
    }
    update_eddy_viscosity(n, true);
}


rtype Solver::kinetic_energy_rate() const {
    rtype sum = 0.0_r;
    gated::parallel_reduce("kinetic_energy_rate", mesh->n_owned(),
                            KineticEnergyRateFunctor{mesh->offsets_faces_of_cell, mesh->faces_of_cell,
                                                     mesh->cells_of_face, face_flux, W_cells, mesh->periodic_maps(),
                                                     mesh->face_shift},
                            sum);
    return sum;
}

rtype Solver::pressure_work_rate() const {
    rtype sum = 0.0_r;
    gated::parallel_reduce("pressure_work_rate", mesh->n_owned(),
                            PressureWorkFunctor{mesh->offsets_faces_of_cell, mesh->faces_of_cell, mesh->cells_of_face,
                                                mesh->face_normals, face_flux, W_cells, mesh->periodic_maps(),
                                                mesh->face_shift},
                            sum);
    return sum;
}

void Solver::kinetic_energy_rate(rtype * const out) const {
    gated::parallel_reduce("kinetic_energy_rate", mesh->n_owned(),
                            KineticEnergyRateFunctor{mesh->offsets_faces_of_cell, mesh->faces_of_cell,
                                                     mesh->cells_of_face, face_flux, W_cells, mesh->periodic_maps(),
                                                     mesh->face_shift},
                            Kokkos::View<rtype, Kokkos::DefaultExecutionSpace::memory_space>(out));
}

void Solver::budget_rates_of_fluxes(const int stage) {
    const Kokkos::View<rtype *> b = budget_rates;
    rtype * const rates = budget_rates.data();
    switch (stage) {
        case 0:
            // Before the viscous fluxes: the convective rate and the pressure work
            gated::fill(budget_rates, 0.0_r);
            kinetic_energy_rate(rates);
            gated::parallel_reduce("pressure_work_rate", mesh->n_owned(),
                                    PressureWorkFunctor{mesh->offsets_faces_of_cell, mesh->faces_of_cell,
                                                        mesh->cells_of_face, mesh->face_normals, face_flux, W_cells,
                                                        mesh->periodic_maps(), mesh->face_shift},
                                    Kokkos::View<rtype, Kokkos::DefaultExecutionSpace::memory_space>(rates + 3));
            if (integral_monitor.entropy) entropy_rates(rates + 4);
            break;
        case 1:
            // After them: the viscous rate is what they added
            kinetic_energy_rate(rates + 1);
            gated::parallel_for("budget_viscous", 1, KOKKOS_LAMBDA(const int) { b(1) = b(1) - b(0); });
            break;
        default:
            // The SGS fluxes alone: their rate, out of the viscous one
            kinetic_energy_rate(rates + 2);
            gated::parallel_for("budget_sgs", 1, KOKKOS_LAMBDA(const int) { b(1) -= b(2); });
            break;
    }
}

void Solver::entropy_rates(rtype * const out) const {
    EntropyFunctor functor{mesh->offsets_faces_of_cell, mesh->faces_of_cell, mesh->cells_of_face, mesh->face_normals,
                           face_flux, species_slots, W_cells, species, mesh->cell_measure,
                           is_mixture() ? mixture.thermo : chemistry::ThermoTable<>(),
                           static_cast<double>(physics.gamma), static_cast<double>(physics.R),
                           mesh->periodic_maps(), mesh->face_shift, false};
    using Result = Kokkos::View<rtype, Kokkos::DefaultExecutionSpace::memory_space>;
    gated::parallel_reduce("entropy_production", mesh->n_owned(), functor, Result(out));
    functor.total = true;
    gated::parallel_reduce("entropy", mesh->n_owned(), functor, Result(out + 1));
}

void Solver::allocate_budget() {
    if (budget_rates.is_allocated()) return;
    budget_rates = Kokkos::View<rtype *>("budget_rates", 6);
    budget_rhs = State("budget_rhs", mesh->n_cells, static_cast<uint32_t>(species_names.size()));
    if (double_flux) budget_T_seed = Kokkos::View<rtype *>("budget_T_seed", T_seed.extent(0));
}

void Solver::enqueue_kinetic_energy_budget() {
    const Kokkos::DefaultExecutionSpace exec;
    allocate_budget();
    // Freezing moves the temperature seeds: restored, so that output does not change the solution
    if (double_flux) {
        gated::copy(exec, budget_T_seed, T_seed);
        freeze_thermodynamics();
        cells_frozen = true;
    }
    budget_pass = true;
    calc_rhs(state(), budget_rhs, t);
    budget_pass = false;
    if (double_flux) {
        cells_frozen = false;
        gated::copy(exec, T_seed, budget_T_seed);
    }
    if (is_distributed()) comm::allreduce_device(budget_rates, comm::Op::SUM, halo.uses_nccl());
}

KineticEnergyBudget Solver::kinetic_energy_budget() {
    const comm::SelfScope scope = communication_scope();
    enqueue_kinetic_energy_budget();
    rtype total[4];
    Kokkos::deep_copy(Kokkos::View<rtype *, Kokkos::HostSpace>(total, 4),
                      Kokkos::subview(budget_rates, Kokkos::make_pair(0, 4)));
    return KineticEnergyBudget{total[0], total[1], total[2], total[3]};
}

EntropyBudget Solver::entropy_budget() {
    if (!integral_monitor.entropy) throw std::logic_error("entropy_budget needs integrals.entropy = true.");
    const comm::SelfScope scope = communication_scope();
    enqueue_kinetic_energy_budget();
    rtype total[2];
    Kokkos::deep_copy(Kokkos::View<rtype *, Kokkos::HostSpace>(total, 2),
                      Kokkos::subview(budget_rates, Kokkos::make_pair(4, 6)));
    return EntropyBudget{total[1], total[0]};
}
