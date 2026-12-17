/**
 * @file wall_exchange.h
 * @brief Wall-modeled LES on unstructured meshes: the exchange points of the
 *        modeled wall faces, the kernel that evaluates the wall models there,
 *        and the modeled flux read by the viscous flux. See
 *        docs/design/wall_model.md.
 * @version 0.1
 * @date 2026-10-15
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#ifndef WALL_EXCHANGE_H
#define WALL_EXCHANGE_H

#include <string>
#include <vector>

#include <Kokkos_Core.hpp>
#include "input.h"

#include "common.h"
#include "boundary.h"
#include "mixture.h"
#include "wall_model.h"

class Mesh;

/** @brief The wall_model table of a [[boundaries]] entry. */
struct WallModelSpec {
    WallModelParameters parameters;
    double exchange_distance = 0.0;  // absolute height of the exchange point, or
    double exchange_cells = 0.0;     // its height in heights of the wall cell
    double edge_distance = 0.0;      // GFM: height of the edge point

    /**
     * @brief Parse and check the table for a boundary of condition bc;
     *        where names the entry in messages.
     */
    static WallModelSpec from_input(const Input & table, const BoundaryCondition & bc, const std::string & where);

    std::string summary() const;
};

/**
 * @brief The modeled flux of each wall face, for the viscous flux and the
 *        force monitors: the traction on the fluid (tau . n with n out of the
 *        domain) and the heat flux into the fluid.
 */
struct WallModelFlux {
    Kokkos::View<int32_t *> face_index;     // (face): row of flux, -1 unless a modeled face of an owned cell
    Kokkos::View<rtype *[N_DIM + 1]> flux;  // (row, [tau . n, q_w])

    KOKKOS_INLINE_FUNCTION
    bool active() const { return face_index.extent(0) > 0; }
};

/** @brief Modeled wall faces of owned cells and their exchange and edge points. */
struct WallModelData {
    WallModelFlux out;
    Kokkos::View<uint32_t *> faces;
    Kokkos::View<int32_t *[2]> cells;            // (row, [exchange, edge]): cell containing the point, -1 for none
    Kokkos::View<rtype *[2][N_DIM]> offsets;     // (row, point, dim): point minus the cell's centroid, in its frame
    Kokkos::View<rtype *[2]> heights;            // (row, [h, edge distance])
    Kokkos::View<WallModelParameters *> params;  // (boundary condition)
    // viscous_gradients = "reconstruction": W at the points from the polynomials of the cells holding them, set by
    // Solver::update_wall_model; (row, point): the point's row of point_W, empty otherwise
    Kokkos::View<int32_t *[2]> point_row;
    Kokkos::View<rtype **[2][N_CONSERVATIVE]> point_W;  // (point row, 0, 0, var)

    bool active() const { return out.active(); }
};

/** @brief What the setup needs to know of the points of WallModelData (host). */
struct WallModelPoints {
    std::vector<uint32_t> cells;  // local cells holding points, sorted, unique
    std::vector<uint32_t> walked; // local cells the walks to them passed through, sorted, unique
    int needed_layers = 0;        // halo depth at which every point lies in a cell with a complete stencil
};

/**
 * @brief Locate the exchange (and edge) points of the modeled wall faces of
 *        owned cells by walking through the local mesh from the wall cell.
 *        A point outside the domain is an input error. A point beyond the
 *        halo, or in its outermost layer (whose gradients are incomplete),
 *        raises points.needed_layers above halo_layers.
 * @param layer Halo layer of each local cell (0 for owned cells); empty for
 *        an undistributed mesh.
 */
WallModelData make_wall_model_data(const Mesh & mesh, const std::vector<int32_t> & face_bc,
                                   const std::vector<BoundaryCondition> & bcs,
                                   const std::vector<WallModelSpec> & specs, const std::vector<uint8_t> & layer,
                                   int halo_layers, WallModelPoints & points);

/**
 * @brief Evaluates the wall model of every modeled face (one row of
 *        WallModelData) from the state at the exchange and edge points, and
 *        writes the modeled flux. The state there is WallModelData::point_W
 *        if set, else the cell's state and its viscous LSQ gradient
 *        reconstructed linearly. A gas mixture (mixture.n_species > 0)
 *        samples u and T from the gradient variables of its transport
 *        (values, mixture_gradients) and p from the cell, and freezes cp, R
 *        and Pr at the exchange cell's composition, with mu(T) the power law
 *        through the mixture viscosity at the exchange and wall temperatures.
 */
struct WallModelFunctor {
    WallModelData wm;
    Kokkos::View<rtype *[N_DIM]> normals;
    Kokkos::View<rtype *> face_area;
    Kokkos::View<rtype *[N_CONSERVATIVE]> W;
    Kokkos::View<rtype *[N_CONSERVATIVE][N_DIM]> gradients;
    BoundaryData boundaries;
    wall_model::Gas gas;
    Mixture mixture{};                                        // gas mixtures, else n_species = 0
    Kokkos::View<rtype **, Kokkos::LayoutRight> scalars;       // mixtures: (cell, species)
    Kokkos::View<rtype **, Kokkos::LayoutRight> values;        // mixtures: (cell, [u, T, ...])
    Kokkos::View<rtype ***, Kokkos::LayoutRight> mixture_gradients;  // mixtures: (cell, variable, dim)
    Kokkos::View<double **, Kokkos::LayoutRight> work;         // mixtures: (row, species)
    Kokkos::Array<double, N_DIM> gravity = {};                 // non-equilibrium walls: body force per unit mass
    Kokkos::View<double *> mass_flow;                          // non-equilibrium walls: [2] the mass flow force, else empty
    Kokkos::Array<double, N_DIM> mass_flow_direction = {};

    KOKKOS_INLINE_FUNCTION bool is_mixture() const { return mixture.n_species > 0; }

    /** @brief Mass fractions (flamelet scalars) of a cell. */
    struct CellComposition {
        const rtype * Y;
        KOKKOS_INLINE_FUNCTION double operator()(const uint32_t k) const { return static_cast<double>(Y[k]); }
    };

    /** @brief Gas constant of cell c. */
    KOKKOS_INLINE_FUNCTION
    double gas_constant(const int32_t c) const {
        if (!is_mixture()) return gas.R();
        const uint32_t cu = static_cast<uint32_t>(c);
        return mixture.gas_constant(CellComposition{&scalars(cu, 0)}, mixture.flamelet.cell_variance(cu));
    }

    /** @brief Tangential velocity relative to the wall (u_t) and T at point s of row k. */
    KOKKOS_INLINE_FUNCTION
    void sample(const uint32_t k, const uint8_t s, const rtype * n, const BoundaryCondition & bc, double * u_t,
                double & T, double & p) const {
        const int32_t c = wm.cells(k, s);
        double u[N_DIM];
        if (is_mixture()) {
            const uint32_t cu = static_cast<uint32_t>(c);
            p = static_cast<double>(W(c, N_DIM + 1));
            const double T_c = p / (static_cast<double>(W(c, 0)) * gas_constant(c));
            T = T_c;
            if (!mixture.tabulated()) {
                for (uint8_t d = 0; d < N_DIM; d++) {
                    T += static_cast<double>(mixture_gradients(cu, N_DIM, d) * wm.offsets(k, s, d));
                }
                if (!(T > 0.0)) T = T_c;
            }
            FOR_I_DIM {
                u[i] = static_cast<double>(values(cu, i));
                for (uint8_t d = 0; d < N_DIM; d++) u[i] += static_cast<double>(mixture_gradients(cu, i, d) * wm.offsets(k, s, d));
            }
        } else {
            double q[N_CONSERVATIVE];
            point_state(k, s, q);
            FOR_I_DIM u[i] = q[1 + i];
            p = q[N_DIM + 1];
            T = p / (q[0] * gas.R());
        }
        double u_n = 0.0;
        FOR_I_DIM {
            u_t[i] = u[i] - static_cast<double>(bc.data[1 + i]);
            u_n += u_t[i] * static_cast<double>(n[i]);
        }
        FOR_I_DIM u_t[i] -= u_n * static_cast<double>(n[i]);
    }

    /**
     * @brief The model's gas at row k of a mixture: cp, R and Pr of the
     *        exchange cell's composition at T, and the viscosity's power law
     *        through T and T_2 (the wall's temperature; T itself for a
     *        flamelet gas, whose viscosity depends on its table point alone).
     */
    KOKKOS_INLINE_FUNCTION
    wall_model::Gas local_gas(const uint32_t k, const double T, const double p, double T_2) const {
        const uint32_t c = static_cast<uint32_t>(wm.cells(k, 0));
        const CellComposition y{&scalars(c, 0)};
        const double Zvar = mixture.flamelet.cell_variance(c);
        wall_model::Gas g = gas;
        g.local = true;
        g.T_l = T;
        g.R_l = mixture.gas_constant(y, Zvar);
        g.cp_l = mixture.cp_mass(T, y, Zvar);
        if (mixture.tabulated()) {
            const flamelet::Transport tr =
                mixture.flamelet.transport(mixture.flamelet.locate(y(flamelet::Gas<>::Z), Zvar, y(flamelet::Gas<>::C)));
            g.mu_l = tr.mu;
            g.Pr_l = tr.cp * tr.mu / tr.kappa;
            return g;
        }
        double * D = &work(k, 0);
        double lambda = 0.0, mu_2 = 0.0, lambda_2 = 0.0;
        mixture.transport.properties(T, p, p / (g.R_l * T), g.cp_l, y, g.mu_l, lambda, D);
        g.Pr_l = g.cp_l * g.mu_l / lambda;
        if (Kokkos::fabs(Kokkos::log(T_2 / T)) < 1e-3) T_2 = 1.05 * T;
        mixture.transport.properties(T_2, p, p / (g.R_l * T_2), g.cp_l, y, mu_2, lambda_2, D);
        g.n_l = Kokkos::log(mu_2 / g.mu_l) / Kokkos::log(T_2 / T);
        return g;
    }

    /**
     * @brief The non-equilibrium terms along the flow direction t at the
     *        exchange point of row k (single gas): t . [grad p + rho (u . grad) u
     *        - rho g - f], with u relative to the wall and f the mass flow force
     *        (of the last stage) per unit volume; rho and u at the point as
     *        sample() takes them, the gradients the cell's.
     */
    KOKKOS_INLINE_FUNCTION
    double forcing(const uint32_t k, const BoundaryCondition & bc, const double * u_t, const double U) const {
        if (!(U > 0.0)) return 0.0;
        const int32_t c = wm.cells(k, 0);
        double q[N_CONSERVATIVE];
        if (wm.point_row.extent(0) > 0) {
            point_state(k, 0, q);
        } else {
            for (uint8_t i = 0; i <= N_DIM; i++) {
                q[i] = static_cast<double>(W(c, i));
                for (uint8_t d = 0; d < N_DIM; d++) q[i] += static_cast<double>(gradients(c, i, d) * wm.offsets(k, 0, d));
            }
        }
        const double rho = q[0] > 0.0 ? q[0] : static_cast<double>(W(c, 0));
        double u[N_DIM];
        FOR_I_DIM u[i] = q[1 + i] - static_cast<double>(bc.data[1 + i]);
        const double f = mass_flow.extent(0) > 0 ? mass_flow(2) : 0.0;
        double F = 0.0;
        FOR_I_DIM {
            double convection = 0.0;
            for (uint8_t d = 0; d < N_DIM; d++) convection += u[d] * static_cast<double>(gradients(c, 1 + i, d));
            const double term = static_cast<double>(gradients(c, N_DIM + 1, i)) + rho * (convection - gravity[i]) -
                                f * mass_flow_direction[i];
            F += term * u_t[i] / U;
        }
        return F;
    }

    /** @brief W at point s of row k (single gas): point_W if set, else linear(). */
    KOKKOS_INLINE_FUNCTION
    void point_state(const uint32_t k, const uint8_t s, double * q) const {
        if (wm.point_row.extent(0) > 0) {
            const int32_t r = wm.point_row(k, s);
            FOR_I_CONSERVATIVE q[i] = static_cast<double>(wm.point_W(r, 0, 0, i));
            return;
        }
        rtype r[N_DIM];
        FOR_I_DIM r[i] = wm.offsets(k, s, i);
        linear(W, gradients, wm.cells(k, s), r, q);
    }

    /** @brief W of cell c and its gradient at offset r from the centroid, or W(c) where that is not admissible. */
    KOKKOS_INLINE_FUNCTION
    static void linear(const Kokkos::View<rtype *[N_CONSERVATIVE]> & W,
                       const Kokkos::View<rtype *[N_CONSERVATIVE][N_DIM]> & gradients, const int32_t c, const rtype * r,
                       double * q) {
        FOR_I_CONSERVATIVE {
            q[i] = static_cast<double>(W(c, i));
            for (uint8_t d = 0; d < N_DIM; d++) q[i] += static_cast<double>(gradients(c, i, d) * r[d]);
        }
        if (!(q[0] > 0.0) || !(q[N_DIM + 1] > 0.0)) {
            FOR_I_CONSERVATIVE q[i] = static_cast<double>(W(c, i));
        }
    }

    KOKKOS_INLINE_FUNCTION
    static double norm(const double * v) {
        double s = 0.0;
        FOR_I_DIM s += v[i] * v[i];
        return Kokkos::sqrt(s);
    }

    KOKKOS_INLINE_FUNCTION
    void operator()(const uint32_t k) const {
        const uint32_t f = wm.faces(k);
        if (wm.cells(k, 0) < 0) return;
        const int32_t i_bc = boundaries.face_bc(f);
        const BoundaryCondition & bc = boundaries.bcs(i_bc);
        const WallModelParameters & P = wm.params(i_bc);
        rtype n[N_DIM];
        FOR_I_DIM n[i] = normals(f, i) / face_area(f);
        wall_model::Input in;
        double u_t[N_DIM];
        sample(k, 0, n, bc, u_t, in.T, in.p);
        in.h = static_cast<double>(wm.heights(k, 0));
        in.U = norm(u_t);
        if (wm.cells(k, 1) >= 0) {
            double u_e[N_DIM], p_e;
            sample(k, 1, n, bc, u_e, in.T_e, p_e);
            in.U_e = norm(u_e);
        }
        if (bc.type == BoundaryType::WALL_ISOTHERMAL) {
            in.thermal = WallThermal::ISOTHERMAL;
            in.T_w = static_cast<double>(bc.data[0]);
        } else {
            in.thermal = WallThermal::HEAT_FLUX;
            in.q = bc.type == BoundaryType::WALL_HEAT_FLUX ? static_cast<double>(bc.data[N_DIM + 1]) : 0.0;
        }
        if (P.type == WallModelType::NON_EQUILIBRIUM) in.F = forcing(k, bc, u_t, in.U);
        wall_model::Output out;
        if (is_mixture()) {
            // An adiabatic wall sits near the recovery temperature of the exchange point
            const double T_2 = in.thermal == WallThermal::ISOTHERMAL
                                   ? in.T_w
                                   : in.T + 0.5 * in.U * in.U / mixture.cp_mass(in.T, CellComposition{&scalars(
                                                                                    static_cast<uint32_t>(wm.cells(k, 0)), 0)});
            out = wall_model::evaluate(P, local_gas(k, in.T, in.p, T_2), in);
        } else {
            out = wall_model::evaluate(P, gas, in);
        }
        const double scale = in.U > 0.0 ? -out.tau_w / in.U : 0.0;
        FOR_I_DIM wm.out.flux(k, i) = static_cast<rtype>(scale * u_t[i]);
        wm.out.flux(k, N_DIM) = static_cast<rtype>(out.q_w);
    }
};

#endif // WALL_EXCHANGE_H
