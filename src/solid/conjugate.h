/**
 * @file conjugate.h
 * @brief Conjugate heat transfer: the solids' mesh and conduction, and their
 *        coupling to the flow at the faces of SOLID_INTERFACE_ZONE. See
 *        docs/design/conjugate_heat_transfer.md.
 * @version 0.1
 * @date 2026-12-06
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#ifndef CONJUGATE_H
#define CONJUGATE_H

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <Kokkos_Core.hpp>

#include "boundary.h"
#include "common.h"
#include "data.h"
#include "distribution.h"
#include "mesh_block.h"
#include "physics.h"
#include "solid_conduction.h"
#include "solid_input.h"
#include "state.h"

/**
 * @brief The solids of a run and their coupling. Each step the flow sees, on
 *        every interface face, an isothermal wall whose temperature follows
 *        from continuity of the two-point heat flux with the solid
 *        (set_wall_temperatures, each stage); the heat flow the flow's fluxes
 *        carry through those faces, weighted by the integrator's stage
 *        weights (accumulate), then drives one implicit solid step (end_step).
 */
class ConjugateHeatTransfer {
    public:
        explicit ConjugateHeatTransfer(SolidSetup setup_);

        /**
         * @brief Split the case's block (collective when distributed): builds the
         *        solids' mesh, partitioned on its own and curved where the case's
         *        curved boundaries (high-order elements, [[mesh.curved]]) bound it,
         *        and returns the flow's block.
         */
        MeshBlock split(const MeshBlock & block, bool distributed, bool nccl, const Input & input);

        /** @brief The flow's part of the case's whole block, as split builds it on one rank (no solids' mesh). */
        MeshBlock flow_block(const MeshBlock & block) const;

        /**
         * @brief Pair the flow's interface faces (of owned and halo cells) with the
         *        solids' (collective). Call once the flow's mesh is final.
         */
        void pair(const Mesh & fluid, bool distributed);

        /**
         * @brief Set the wall temperature of the flow's interface faces of owned cells, or of halo cells, from
         *        the state U of those cells. Every stage sets both before its reconstruction reads them: the
         *        owned ones from the owned cells alone, the halo ones once the halo is current.
         */
        void set_wall_temperatures(const Kokkos::DefaultExecutionSpace & exec, const StateView & U,
                                   const Euler & physics, const Mesh & fluid, const BoundaryData & boundaries,
                                   bool halo_cells) const;

        /** @brief Weights of the integrator's stages, from ConservationLedger::stage_weights. */
        void set_stage_weights(std::vector<double> weights) { stage_weights = std::move(weights); }

        /** @brief Start counting the stages of a step: the heat flows accumulate from zero. */
        void begin_step();

        /** @brief Add the heat flow of the stage's face fluxes (energy component) through the interface, in a step. */
        void accumulate(const Kokkos::View<rtype *[N_CONSERVATIVE]> & face_flux);

        /** @brief Hand the step's heat flows to the solids and advance them by dt (on the host or at dt_device). */
        void end_step(rtype dt);
        void end_step(const rtype * dt_device);

        /** @brief Why the steps cannot run on the device (nor in a graph), or empty. */
        std::string device_steps_unsupported() const;

        const SolidSetup & get_setup() const { return setup; }
        const SolidConduction & solid() const { return *conduction; }
        SolidConduction & solid() { return *conduction; }
        const std::shared_ptr<Mesh> & solid_mesh() const { return mesh; }

        /** @brief The solids' fields for snapshots (T), as of the last copy_to_host. */
        const std::vector<Data> & output_data() const { return h_fields; }
        void copy_to_host();

        /** @brief Heat that went into the solids through the interface in the steps the host took (J), all ranks. */
        double interface_heat() const { return total_interface_heat; }

        /**
         * @brief The restart arrays of the solids: their temperatures of the last two steps and the gradient,
         *        by global solid cell, and the last step.
         */
        std::vector<std::pair<std::string, std::vector<double>>> restart_arrays() const;

        /** @brief Restore the solids from restart arrays found by name (T null: none). */
        void restore(const std::vector<double> * T, const std::vector<double> * T_old,
                     const std::vector<double> * gradient, const std::vector<double> * steps);

        /** @brief Settings lines for the run's setup report. */
        std::vector<std::pair<std::string, std::string>> settings() const;

        // Public for device lambdas
        void send_solid_values();
        void send_heat_flows();

    private:
        /** @brief Per cell zone of the block: 1 for the solids' zones. */
        std::vector<uint8_t> solid_zones(const MeshBlock & block) const;

        SolidSetup setup;
        std::shared_ptr<Mesh> mesh;  // the solids'
        Distribution distribution;
        std::unique_ptr<SolidConduction> conduction;
        bool distributed = false;
        std::vector<double> stage_weights;
        uint32_t stage = 0;
        bool counting = false;  // between begin_step and end_step
        double total_interface_heat = 0.0;
        Kokkos::View<rtype *>::host_mirror_type h_temperature;
        std::vector<Data> h_fields;

        // The flow's interface faces (rows), and the solid's values each takes: T at the foot of the face's
        // normal and the conductance k / d of the solid cell
        Kokkos::View<uint32_t *> fluid_faces;
        Kokkos::View<rtype *[2]> solid_values;
        Kokkos::View<rtype *> heat_flow;           // (row): the step's weighted heat flow into the solid (W)
        Kokkos::View<uint8_t *> fluid_owned;       // (row): its cell is owned
        Kokkos::View<uint32_t *> owned_rows, halo_rows;
        // The solids' interface faces of owned cells, and their values
        Kokkos::View<uint32_t *> solid_faces;
        Kokkos::View<rtype *[2]> solid_face_values;
        // Undistributed: the row of each solid interface face, and the solid face of each row
        Kokkos::View<uint32_t *> solid_face_of_row;
        Kokkos::View<uint32_t *> row_of_solid_face;
        // Distributed: where each solid face's values go (rank, row), and where each owned row's heat flow goes
        std::vector<std::vector<std::pair<uint32_t, uint32_t>>> values_to;   // per rank: (solid face index, row)
        std::vector<std::vector<std::pair<uint32_t, uint32_t>>> flows_to;    // per rank: (row, solid face index)
};

#endif // CONJUGATE_H
