/**
 * @file solid_conduction.h
 * @brief Heat conduction in solids: rho c dT/dt = div(k grad T) + q on an
 *        unstructured mesh, implicit in time (BDF1/BDF2), solved by
 *        Jacobi-preconditioned conjugate gradients on the compact two-point
 *        operator with the non-orthogonal part deferred. See
 *        docs/design/conjugate_heat_transfer.md.
 * @version 0.1
 * @date 2026-12-06
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#ifndef SOLID_CONDUCTION_H
#define SOLID_CONDUCTION_H

#include <array>
#include <memory>
#include <string>
#include <vector>

#include <Kokkos_Core.hpp>

#include "common.h"
#include "distribution.h"
#include "exact_sums.h"
#include "halo_exchange.h"

class Mesh;

/** @brief The properties of the cells given a material. */
struct SolidMaterial {
    std::string name;
    double density = 0.0;        // kg/m^3
    double specific_heat = 0.0;  // J/(kg K)
    double conductivity = 0.0;   // W/(m K), when conductivity_table is empty
    // [T (K), k (W/(m K))] in increasing T: k interpolated linearly, constant beyond the ends
    std::vector<std::array<double, 2>> conductivity_table{};
    double heat_source = 0.0;    // W/m^3
};

enum class SolidBoundaryType : uint8_t {
    FIXED_TEMPERATURE,
    HEAT_FLUX,    // q into the solid, W/m^2
    CONVECTIVE,   // q = h (T_inf - T_wall)
    ADIABATIC,
    INTERFACE,    // q of each face given (face_heat_flow), from the flow
};

/** @brief A condition on the faces of a boundary zone of the solid mesh. */
struct SolidBoundary {
    std::string zone;
    SolidBoundaryType type = SolidBoundaryType::ADIABATIC;
    double temperature = 0.0;               // FIXED_TEMPERATURE
    double heat_flux = 0.0;                 // HEAT_FLUX
    double heat_transfer_coefficient = 0.0; // CONVECTIVE
    double ambient_temperature = 0.0;       // CONVECTIVE
};

struct SolidSettings {
    uint8_t time_order = 2;          // BDF order, 1 or 2 (2 starts with a BDF1 step)
    double tolerance = 1e-10;        // conjugate gradients stop at |r| <= tolerance |b|
    uint32_t max_iterations = 2000;  // ... or after this many
    uint32_t fixed_iterations = 0;   // > 0: exactly this many, without reading the residual on the host
    double heat_capacity_scale = 1.0;
};

/** @brief Device form of a SolidBoundary: the data its faces read. */
struct SolidFaceCondition {
    SolidBoundaryType type;
    rtype value;    // T (FIXED_TEMPERATURE), q (HEAT_FLUX), T_inf (CONVECTIVE)
    rtype h;        // CONVECTIVE
};

/** @brief How the last step's linear solve went. */
struct SolidSolveStats {
    uint32_t iterations = 0;
    double residual = 0.0;  // |r| / |b| at the end (0 when not read: fixed iterations)
    bool converged = true;
};

/**
 * @brief The conduction problem on a solid mesh: temperature, materials per
 *        cell, the conditions of its boundary zones, and the time stepping.
 */
class SolidConduction {
    public:
        /**
         * @param mesh_ The solid mesh (owned cells, then one halo layer when distributed).
         * @param dist Its distribution (empty when undistributed).
         * @param nccl Exchange and reduce with NCCL.
         * @param materials The materials.
         * @param cell_material Material index of each local cell.
         * @param boundaries A condition for every boundary zone but SOLID_INTERFACE_ZONE (INTERFACE by default).
         */
        SolidConduction(std::shared_ptr<Mesh> mesh_, const Distribution & dist, bool nccl,
                        const std::vector<SolidMaterial> & materials, const std::vector<uint32_t> & cell_material,
                        const std::vector<SolidBoundary> & boundaries, const SolidSettings & settings_);

        /** @brief Advance the temperature by dt (BDF of settings.time_order, variable step). */
        void step(rtype dt);

        /**
         * @brief step() by the dt at dt_device, read on the device: with fixed
         *        iterations nothing waits for the host, so a step graph can
         *        capture it.
         */
        void step(const rtype * dt_device);

        /** @brief Set the temperature of every local cell and forget the history (the next step is BDF1). */
        void set_temperature(const Kokkos::View<rtype *> & T_cells);

        const Mesh & get_mesh() const { return *mesh; }
        const SolidSolveStats & stats() const { return last; }
        const SolidSettings & get_settings() const { return settings; }

        /**
         * @brief Of each boundary face of an owned cell: the temperature at the
         *        foot of the face's normal through its centroid (the cell's,
         *        moved along the face by its gradient) and the conductance k / d
         *        of the cell to the face (W/(m^2 K)), into out (face row, 2).
         */
        void face_values(const Kokkos::View<uint32_t *> & faces, const Kokkos::View<rtype *[2]> & out) const;

        /**
         * @brief The gradient of the temperature (local cell), which the next
         *        step's face temperatures lag on, and setting it (restarts).
         */
        const Kokkos::View<rtype *[N_DIM]> & temperature_gradient() const { return gradient; }
        void set_temperature_gradient(const Kokkos::View<rtype *[N_DIM]> & g);
        /** @brief After temperature was written directly (a restart): what depends on it, the conductivity. */
        void temperature_changed();

        /** @brief Heat stored in the owned cells, sum rho c V T (J; per radian when axisymmetric), exactly summed. */
        double heat_content() const;

        Kokkos::View<rtype *> temperature;      // (local cell)
        Kokkos::View<rtype *> temperature_old;  // (local cell): the previous step's, for BDF2
        // On the device: [dt, dt_old (0 before the first step), a0, a1, a2, omega] of the BDF step
        // a0 T^{n+1} + a1 T^n + a2 T^{n-1} = dt L(T^{n+1}), extrapolating with omega = dt / dt_old
        Kokkos::View<rtype[6]> steps;
        // (face): heat flow into the solid (W; per radian when axisymmetric) through INTERFACE faces, set by
        // the coupling; 0 elsewhere
        Kokkos::View<rtype *> face_heat_flow;

        // Public for device lambdas (nvcc rejects them in private members)
        void compute_gradient(const Kokkos::View<rtype *> & T);
        void assemble(const Kokkos::View<rtype *> & T_star);
        void apply(const Kokkos::View<rtype *> & x, const Kokkos::View<rtype *> & Ax);
        void solve();
        void advance();
        void exchange(const Kokkos::View<rtype *> & x);
        void update_coefficients();
        void update_conductivity(const Kokkos::View<rtype *> & T);

    private:
        std::shared_ptr<Mesh> mesh;
        SolidSettings settings;
        HaloExchange halo;
        bool distributed = false;
        uint32_t n_owned = 0;
        SolidSolveStats last;

        Kokkos::View<rtype *> conductivity;          // (local cell)
        Kokkos::View<rtype *> heat_capacity;         // (local cell): rho c scale V
        Kokkos::View<rtype *> heat_source;           // (owned cell): W
        // Temperature-dependent conductivity: each cell's [first, end) rows of conductivity_table
        bool variable_conductivity = false;
        Kokkos::View<uint32_t *[2]> table_rows;      // (local cell)
        Kokkos::View<rtype *[2]> conductivity_table; // (row): [T, k]
        Kokkos::View<int32_t *> face_condition;      // (face): row of conditions, -1 for interior faces
        Kokkos::View<SolidFaceCondition *> conditions;
        Kokkos::View<rtype *> face_coefficient;      // (face): implicit coefficient a_f (W/K)
        Kokkos::View<rtype *[N_DIM]> face_skew;      // (face): deferred flux = face_skew . gradient (W/K per K/m)
        Kokkos::View<rtype *[N_DIM]> gradient, gradient_previous;  // (local cell): of the last two steps
        Kokkos::View<rtype *> diagonal, rhs;         // (owned cell)
        Kokkos::View<rtype *> x, r, z, p, q;         // (local cell) CG vectors
        Kokkos::View<double *[2]> terms;             // (owned cell) CG dot product terms
        Kokkos::View<double[4]> scalars;             // r.z, alpha, beta, |b|^2 on the device
        ExactSums sums1, sums2;
};

#endif // SOLID_CONDUCTION_H
