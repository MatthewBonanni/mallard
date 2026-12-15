/**
 * @file scalar_reconstruction.h
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Reconstruction of a gas mixture's cell scalars to faces.
 * @version 0.3
 * @date 2026-10-02
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#ifndef SCALAR_RECONSTRUCTION_H
#define SCALAR_RECONSTRUCTION_H

#include <memory>

#include <Kokkos_Core.hpp>

#include "boundary.h"
#include "common.h"
#include "face_point_gradients.h"
#include "face_reconstruction.h"
#include "mesh.h"
#include "teno.h"
#include "mixture.h"
#include "thermo.h"

/** @brief Cell scalars of a mixture: (cell, j) = Y_1 .. Y_Ns, gamma, e0. */
using ScalarView = Kokkos::View<rtype **, Kokkos::LayoutRight>;

/**
 * @brief Largest spread of a mass fraction over a cell's reconstruction
 *        stencil that is reconstructed as constant: such a species is
 *        round-off (e.g. 1e-34 next to 0), so it neither limits the other
 *        scalars nor moves away from its cell value, and stays non-negative.
 *        The slopes so dropped are not given to another species, so the face
 *        mass fractions sum to one within n_species * SPECIES_NOISE: about
 *        4e-15 per species in double precision, 2e-6 in single.
 */
constexpr rtype SPECIES_NOISE = 16.0_r * Kokkos::Experimental::epsilon_v<rtype>;

/**
 * @brief Changes of a mass fraction at a face (absolute, not relative to the
 *        species' value) between which its cut to stay in [0, 1] moves from
 *        its own slope to the shared limiter of all scalars: a cut of one
 *        species alone acts as numerical diffusion of that species only,
 *        harmless when it is small but a differential diffusion of order
 *        u dx when it is large. Cuts up to OWN_CUT_LO stay on the species'
 *        own slope, cuts from OWN_CUT_HI go to the shared limiter, and those
 *        in between are split by shared_cut_weight, so that the limiter is
 *        continuous in the data.
 */
constexpr rtype OWN_CUT_LO = 3.0e-5_r;
constexpr rtype OWN_CUT_HI = 3.0e-4_r;

/**
 * @brief Share of a species' bound cut that goes to the shared limiter: 0 up
 *        to OWN_CUT_LO, 1 from OWN_CUT_HI, and a smoothstep in log(cut) in
 *        between (C1, as smooth per decade at both ends).
 * @param cut Largest change of the mass fraction at a face that the cut makes.
 */
KOKKOS_INLINE_FUNCTION
rtype shared_cut_weight(const rtype cut) {
    if (cut <= OWN_CUT_LO) return 0.0_r;
    if (cut >= OWN_CUT_HI) return 1.0_r;
    const rtype t = Kokkos::log(cut / OWN_CUT_LO) / Kokkos::log(OWN_CUT_HI / OWN_CUT_LO);
    return t * t * (3.0_r - 2.0_r * t);
}

/** @brief Per-face storage of scalar values at a face's quadrature points. */
using FacePointValues = rtype[teno::MAX_FACE_QUAD];

/**
 * @brief Face values of the cell scalars: the cell value (first order) or the
 *        linear reconstruction S_c + phi_c grad S_c . r with one limiter value
 *        phi_c per cell shared by all scalars (MUSCL; the gradients of the
 *        mass fractions already scaled to their bounds); one point per face.
 *        Least-squares reconstruction reproduces constants, so mass fractions
 *        summing to one in every cell sum to one at every face point to
 *        round-off and SPECIES_NOISE.
 *
 * A plain aggregate of Views, captured by value in kernels. Face-value
 * evaluators (also TENOScalarValues) provide cell_values(c, j, out), the
 * values of scalar j at the points of each local face k of cell c in
 * out[k][q], and face_values(c, j, k, out) for one face.
 */
struct ScalarFaceValues {
    Kokkos::View<uint32_t *> offsets_faces_of_cell;
    Kokkos::View<uint32_t *> faces_of_cell;
    Kokkos::View<int32_t *[2]> cells_of_face;
    Kokkos::View<rtype *[N_DIM]> cell_coords;
    Kokkos::View<rtype *[N_DIM]> face_coords;
    PeriodicMaps periodic;
    Kokkos::View<uint8_t *> face_shift;
    ScalarView scalars;
    Kokkos::View<rtype ***, Kokkos::LayoutRight> gradients;  // (cell, j, d); empty for first order
    Kokkos::View<rtype *> limiter;                           // (cell)

    /** @brief Offset from the centroid of cell c, on side `side` of face f, to the face centroid. */
    KOKKOS_INLINE_FUNCTION
    void offset(const uint32_t c, const uint32_t f, const uint8_t side, rtype * r) const {
        const uint8_t s = side ? face_shift(f) : 0;
        rtype x_f[N_DIM];
        FOR_I_DIM x_f[i] = face_coords(f, i);
        periodic.backward(s, x_f, r);
        FOR_I_DIM r[i] = r[i] - cell_coords(c, i);
    }

    /** @brief Scalar j of cell c at offset r from its centroid. */
    KOKKOS_INLINE_FUNCTION
    rtype value(const uint32_t c, const uint32_t j, const rtype * r) const {
        if (gradients.extent(0) == 0) return scalars(c, j);
        rtype d = 0.0_r;
        FOR_I_DIM d += gradients(c, j, i) * r[i];
        return scalars(c, j) + limiter(c) * d;
    }

    KOKKOS_INLINE_FUNCTION
    void face_values(const uint32_t c, const uint32_t j, const uint8_t k, rtype * out) const {
        const uint32_t f = faces_of_cell(offsets_faces_of_cell(c) + k);
        const uint8_t side = (cells_of_face(f, 0) == static_cast<int32_t>(c)) ? 0 : 1;
        rtype r[N_DIM];
        offset(c, f, side, r);
        out[0] = value(c, j, r);
    }

    KOKKOS_INLINE_FUNCTION
    void cell_values(const uint32_t c, const uint32_t j, FacePointValues * out) const {
        const uint8_t n = static_cast<uint8_t>(offsets_faces_of_cell(c + 1) - offsets_faces_of_cell(c));
        for (uint8_t k = 0; k < n; k++) face_values(c, j, k, out[k]);
    }
};

/**
 * @brief Reconstructs a mixture's cell scalars (mass fractions and the
 *        thermodynamic surrogates gamma, e0) with the face reconstruction
 *        that the flow block uses:
 *        - first order;
 *        - MUSCL: least-squares gradients and one limiter value per cell, the
 *          minimum over all scalars of the flow block's limiter type. A mass
 *          fraction that would leave [0, 1] at a face by at most OWN_CUT_LO
 *          then scales its own slope to stay in, the cell's most abundant
 *          species taking what the others give up (the slopes still sum to
 *          zero); the slopes of gamma and e0, and the face density, change
 *          with that composition at the cell's p and T, so the face state
 *          stays that of its composition. A cut from OWN_CUT_HI reduces the
 *          limiter value of all scalars instead (one in between is split
 *          between the two, see shared_cut_weight), as does keeping the most
 *          abundant species in [0, 1] and gamma above 1;
 *        - TENO: the flow block's linear weights (TENOScalarValues) with one
 *          bound-preserving factor theta per cell (Zhang & Shu 2010), the
 *          largest in [0, 1] keeping every Y_k in [0, 1] and gamma above 1 at
 *          every face point. In troubled cells every scalar stays within the
 *          range of the cell and its face neighbors: each mass fraction by
 *          its own factor (TENOScalarValues::species_bounds), the most
 *          abundant species taking up what the others give up and theta
 *          keeping it in range, and gamma and e0 following the face
 *          composition at the cell's p and T, so that no scalar at a bound
 *          (a trace radical ahead of a shock, an inert diluent constant to
 *          round-off) drops the others to first order.
 *        A mass fraction within SPECIES_NOISE of its cell value over the whole
 *        stencil is constant in the cell and takes no part in the limiter.
 */
class ScalarPointValues;

class ScalarReconstruction {
    public:
        /**
         * @param gas The gas (the scalars are its n_species + 2; a flamelet gas's are bounded independently).
         * @param flow Face reconstruction of the flow block, whose stencils TENO shares.
         */
        void init(std::shared_ptr<Mesh> mesh, const BoundaryData & boundaries, const Mixture & gas,
                  const FaceReconstruction & flow);

        /**
         * @brief After the flow block's reconstruction: what the scalars need
         *        beyond it (MUSCL gradients and limiters, TENO factors theta),
         *        and the face values of [gamma, e0] on both sides of every
         *        face, written to face_thermo(face, q, side, 0/1).
         * @param W Cell states W = [rho, u, p], for the limiter thresholds and the cell temperatures.
         * @param face_W Face states of the flow block: MUSCL moves the face density with the
         *        composition where a mass fraction's slope was bounded.
         */
        void calc(ScalarView scalars, Kokkos::View<rtype *[N_CONSERVATIVE]> W,
                  Kokkos::View<rtype **[2][N_CONSERVATIVE]> face_W, Kokkos::View<rtype **[2][2]> face_thermo);

        /**
         * @brief Species fluxes per face side (SpeciesSlotFunctor) of every
         *        cell, from the mass flux at each face point, valid after calc().
         * @param quad_weights 2D: weights of the face points.
         * @param face_weights 3D: (face, q) weights of the face points.
         */
        void species_slots(ScalarView scalars, Kokkos::View<rtype **> face_mdot, Kokkos::View<rtype *> quad_weights,
                           FaceWeights<> face_weights, Kokkos::View<rtype ***, Kokkos::LayoutRight> slots);

        /**
         * @brief TENO, after calc(): turn the flow block's point_gradients of W into those of T and add the
         *        mole fractions (MixturePointGradientsFunctor).
         */
        void point_gradients(ScalarView scalars, const FacePointGradients & point_gradients) const;

        /**
         * @brief TENO, after calc(): the centroid gradients of the combinations sum_k combinations(v, k) Y_k from the
         *        species' central polynomials (scaled by theta, as their face values), into out(c, v, i), in
         *        the first n_cells cells that TENO finds smooth; the others keep what out holds.
         */
        void cell_gradients(ScalarView scalars, Kokkos::View<rtype **, Kokkos::LayoutRight> combinations,
                            Kokkos::View<rtype ***, Kokkos::LayoutRight> out, uint32_t n_cells) const;

        /** @brief Device evaluator of first-order and MUSCL face values, valid after calc(). */
        ScalarFaceValues face_values(ScalarView scalars) const;

        void set_boundaries(const BoundaryData & b) { boundaries = b; }

        /** @brief Bytes of the work memory needed only from calc() to species_slots(). */
        size_t scratch_bytes() const;

        /**
         * @brief Keep that work memory in storage that other work uses at other times (memory::ScratchArena),
         *        instead of its own allocation.
         * @param storage scratch_bytes() bytes, aligned for rtype, that outlive its use.
         */
        void place_scratch(void * storage);

        // false, set before init() by a caller that places the work memory (place_scratch): init() leaves it
        // without memory
        bool own_scratch = true;

        // Public because nvcc rejects device lambdas in non-public member functions
        template <typename Eval>
        void launch_slots(const Eval & values, Kokkos::View<rtype **> face_mdot, Kokkos::View<rtype *> quad_weights,
                          FaceWeights<> face_weights, Kokkos::View<rtype ***, Kokkos::LayoutRight> slots);
        template <uint8_t DEG>
        void calc_teno(ScalarView scalars, Kokkos::View<rtype *[N_CONSERVATIVE]> W,
                       Kokkos::View<rtype **[2][2]> face_thermo);
        template <uint8_t DEG>
        void launch_point_gradients(ScalarView scalars, const FacePointGradients & point_gradients) const;
        template <uint8_t DEG>
        void launch_cell_gradients(ScalarView scalars, Kokkos::View<rtype **, Kokkos::LayoutRight> combinations,
                                   Kokkos::View<rtype ***, Kokkos::LayoutRight> out, uint32_t n_cells) const;

    private:
        friend class ScalarPointValues;
        std::shared_ptr<Mesh> mesh;
        BoundaryData boundaries;
        const TENO * teno = nullptr;
        chemistry::ThermoTable<> thermo;
        uint32_t n_species = 0;
        bool independent = false;
        bool linear = false;
        LimiterType limiter_type = LimiterType::NONE;
        rtype venkat_K = 5.0;
        Kokkos::View<rtype ***, Kokkos::LayoutRight> gradients;
        Kokkos::View<rtype *[N_DIM]> density_slope;  // change of the face density with the bounded composition
        Kokkos::View<rtype *> limiter;
        Kokkos::View<rtype *> theta;  // TENO
};

/**
 * @brief For output (the C0 projection and the welded high-order view): the
 *        mass fractions at points inside cells, from the polynomials that
 *        ScalarReconstruction gives the faces, on views of its own, so that the
 *        step's work memory is never touched and its results stay the same:
 *        - first order: the cell values;
 *        - MUSCL: the linear reconstruction S_c + phi_c grad S_c . r with the
 *          step's limiter, run again on the current state;
 *        - TENO: the large central stencil in smooth cells and, in troubled
 *          cells, the sectors the entropy field keeps, chosen once for the whole
 *          cell (TENO::species_selection; the step chooses per face, so this is
 *          the step's polynomial wherever every face keeps the central one),
 *          scaled by the step's bound-preserving factor theta, which keeps the
 *          values in their bounds at the face points.
 *        The bounds hold where the step enforces them, at the face points, so
 *        mass fractions at other points can leave [0, 1] slightly; they sum to
 *        one to round-off and SPECIES_NOISE, as at the faces. Capturable.
 */
class ScalarPointValues {
    public:
        /** @brief Allocates its per-cell views (MUSCL: gradients and limiters of every scalar of every cell). */
        void init(const ScalarReconstruction & reconstruction);

        bool active() const { return owner != nullptr; }
        uint32_t n_species() const { return owner ? owner->n_species : 0; }

        /**
         * @brief The per-cell part for the listed cells (each once; the first *count, if count is given), from the
         *        current cell scalars and states W, halo included.
         */
        void prepare(ScalarView scalars, Kokkos::View<rtype *[N_CONSERVATIVE]> W, Kokkos::View<uint32_t *> cells,
                     const uint32_t * count) const;

        /**
         * @brief out(p, k) = Y_k at offset offsets(p) from the centroid of its cell, prepared: run r (the first
         *        *n_runs, if given) is cell cells(r) with the points first(r) to first(r + 1), or, with first
         *        empty, r * m to (r + 1) * m.
         */
        void evaluate(ScalarView scalars, Kokkos::View<uint32_t *> cells, Kokkos::View<uint32_t *> first, uint32_t m,
                      const uint32_t * n_runs, Kokkos::View<rtype *[N_DIM]> offsets,
                      Kokkos::View<rtype **, Kokkos::LayoutRight> out) const;

        // Public because nvcc rejects device lambdas in non-public member functions
        template <uint8_t DEG>
        void evaluate_teno(ScalarView scalars, Kokkos::View<uint32_t *> cells, Kokkos::View<uint32_t *> first,
                           uint32_t m, const uint32_t * n_runs, Kokkos::View<rtype *[N_DIM]> offsets,
                           Kokkos::View<rtype **, Kokkos::LayoutRight> out) const;
        template <uint8_t DEG>
        void prepare_teno(ScalarView scalars, Kokkos::View<uint32_t *> cells, const uint32_t * count) const;
        void evaluate_linear(ScalarView scalars, Kokkos::View<uint32_t *> cells, Kokkos::View<uint32_t *> first,
                             uint32_t m, const uint32_t * n_runs, Kokkos::View<rtype *[N_DIM]> offsets,
                             Kokkos::View<rtype **, Kokkos::LayoutRight> out) const;

    private:
        const ScalarReconstruction * owner = nullptr;
        Kokkos::View<rtype ***, Kokkos::LayoutRight> gradients;  // MUSCL
        Kokkos::View<rtype *[N_DIM]> density_slope;
        Kokkos::View<rtype *> limiter;
        Kokkos::View<rtype *> theta, sigma;  // TENO
        Kokkos::View<uint8_t *> selection;
};

#endif // SCALAR_RECONSTRUCTION_H
