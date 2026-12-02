/**
 * @file high_order_output.h
 * @brief The high-order view of the snapshots: the reconstruction polynomials
 *        sampled at the nodes of VTK Lagrange cells (docs/design/high_order_output.md).
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 */

#ifndef HIGH_ORDER_OUTPUT_H
#define HIGH_ORDER_OUTPUT_H

#include <memory>
#include <optional>
#include <vector>

#include <Kokkos_Core.hpp>

#include "common.h"
#include "data_writer.h"
#include "face_reconstruction.h"
#include "mesh.h"
#include "physics.h"
#include "scalar_reconstruction.h"

class NodeProjection;
struct Distribution;

/**
 * @brief Fills the LagrangeView the writers write: every owned cell as
 *        Lagrange cells of the polynomials' degree, and at their nodes the
 *        requested fields from its polynomial, or from its average where the
 *        reconstruction has no admissible value there (troubled cells).
 */
class HighOrderOutput {
    public:
        /**
         * @brief Sets the view's degree (that of TENO's polynomials), method and fields;
         *        degree 0 for reconstructions without.
         */
        void init(std::shared_ptr<Mesh> mesh, const FaceReconstruction * reconstruction, bool mixture,
                  const std::vector<std::string> & species_names, LagrangeView & view);

        /**
         * @brief Once the writers requested their fields: the nodes, their geometry and the arrays of their values;
         *        the welded view's points, through the halo of dist (nccl: NCCL's; collective).
         */
        void setup(const Distribution * dist, bool nccl);

        /** @brief Whether any writer writes a view. */
        bool active() const { return built.has_value(); }
        /** @brief Whether the welded view writes mass fractions, which update then reads from ScalarPointValues. */
        bool species() const { return built && built->species; }

        /**
         * @brief Enqueues the requested fields at every node from the polynomials of
         *        W_cells, current in the halo too; the view's values hold them after a fence.
         *        With the welded view, enqueues their averages over the cells sharing each point,
         *        the halo's through its exchange (collective among neighbors; capturable).
         * @param species_points With species(): the mass fractions at the nodes, of the cell scalars.
         */
        void update(FaceReconstruction & reconstruction, Kokkos::View<rtype *[N_CONSERVATIVE]> W_cells,
                    const Euler & physics, const ScalarPointValues * species_points = nullptr, ScalarView scalars = {});

        /**
         * @brief Within update: the welded view's averages of the nodes' values (collective among neighbors).
         *        Public because nvcc rejects device lambdas in private member functions.
         */
        void average();

    private:
        /** @brief Lagrange cells of one shape, with the same nodes each, evaluated chunk by chunk. */
        struct Group {
            uint32_t m = 0;        // nodes per Lagrange cell
            uint32_t n_cells = 0;
            uint32_t chunk = 0;    // Lagrange cells per chunk
            uint32_t n_basis = 0;  // vertices
            bool exact = false;    // the nodes are given (curved cells), not the vertices
            Kokkos::View<uint32_t *> cells;        // their mesh cells, padded to whole chunks with the last
            Kokkos::View<uint32_t *> geometry;     // where their vertices, or (exact) nodes, start
            Kokkos::View<uint64_t *> first_node;   // in the view
            Kokkos::View<rtype **> basis;          // [node][vertex], but exact
            Kokkos::View<rtype *[N_DIM]> offsets;  // chunk work: nodes from the centroid
            Kokkos::View<rtype *[N_CONSERVATIVE]> W;
            Kokkos::View<rtype **, Kokkos::LayoutRight> Y;  // chunk work: the mass fractions, with species
        };
        /** @brief The view the writers write, and its device data. */
        struct Built {
            LagrangeView * view = nullptr;
            uint64_t n_nodes = 0;
            std::vector<Group> groups;
            Kokkos::View<rtype *[N_DIM]> geometry;  // the vertices and given nodes
            Kokkos::View<uint16_t *> codes;         // per requested field
            bool species = false;                   // a requested field is a mass fraction
            Kokkos::View<uint32_t *> owned;         // with species: the owned cells
            Kokkos::View<uint32_t *> columns;       // per requested field: its first column
            Kokkos::View<rtype *, Kokkos::SharedHostPinnedSpace> values;  // [field][node][component]
        };
        /**
         * @brief The welded view: each local cell's nodes on its boundary are slots, one per point, which
         *        the projection averages over the cells sharing the point; nodes inside a cell are its own.
         */
        struct Weld {
            std::shared_ptr<NodeProjection> projection;
            Kokkos::View<uint32_t *> sample_node, sample_slot;  // per owned cell's slot: a node of it, the slot
            std::vector<int64_t> point_group;                   // per point: its group, or -1 inside a cell
            std::vector<uint64_t> point_node;                   // per point: a node of it
            Kokkos::View<int64_t *> d_point_group;
            Kokkos::View<uint64_t *> d_point_node;
            Kokkos::View<uint32_t *> column_base, column_size;  // per column: its field's first, its components
            uint32_t n_columns = 0;
            Kokkos::View<rtype **, Kokkos::LayoutRight> rows;      // per sample, its columns
            Kokkos::View<double **, Kokkos::LayoutRight> averages;  // per group
            Kokkos::View<rtype *, Kokkos::SharedHostPinnedSpace> values;  // [field][point][component]
            // The global ids of the points owned by other cells, fetched from those cells at the first update
            std::shared_ptr<NodeProjection> owners;
            Kokkos::View<uint32_t *> own_slot;
            Kokkos::View<rtype **, Kokkos::LayoutRight> own_ids;
            std::vector<int64_t> fetched;  // per point: its row in the fetched ids, or -1
        };

        void build(Built & b);
        void weld(Built & b, const Distribution * dist, bool nccl);
        void fetch_ids();

        std::shared_ptr<Mesh> mesh;
        std::vector<std::string> species_names;  // mixtures
        LagrangeView * view = nullptr;
        std::optional<Built> built;
        std::optional<Weld> welded;
};

#endif // HIGH_ORDER_OUTPUT_H
