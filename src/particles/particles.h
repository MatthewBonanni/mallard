/**
 * @file particles.h
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Lagrangian particles: device storage, location in the unstructured
 *        cells, the gas velocity from the reconstruction polynomials, and
 *        migration between ranks. Design: docs/design/particles.md.
 * @version 0.1
 * @date 2026-11-15
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#ifndef PARTICLES_H
#define PARTICLES_H

#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include <Kokkos_Core.hpp>

#include "boundary.h"
#include "common.h"
#include "gradient.h"
#include "input.h"
#include "particle_cloud.h"
#include "particle_breakup.h"
#include "particle_coupling.h"
#include "particle_crossings.h"
#include "particle_dispersion.h"
#include "particle_evaporation.h"
#include "particle_forces.h"
#include "particle_injection.h"
#include "particle_probes.h"
#include "particle_quantities.h"
#include "particle_sort.h"
#include "particle_trajectories.h"
#include "periodic_maps.h"
#include "pinned_mirrors.h"
#include "state.h"
#include "units.h"

struct CellSampler;
class FaceReconstruction;
class Mesh;
class MixtureModel;
using RestartArrays = std::vector<std::pair<std::string, std::vector<double>>>;
struct Distribution;

namespace particles {

/** @brief Id of an empty slot. */
inline constexpr uint64_t EMPTY = UINT64_MAX;

/**
 * @brief What a particle does on reaching a face: cross it, reflect off it
 *        (rebound, for solid particles), leave the domain, get lost, or stick to it.
 */
enum FaceAction : uint8_t { CROSS = 0, REFLECT = 1, EXIT = 2, LOST = 3, STICK = 4 };

/**
 * @brief Finds the cell holding a point by walking across faces from a cell
 *        near it: each step leaves through the face whose plane the point lies
 *        farthest outside of. Positions are in the frame of the cell that holds
 *        them, and move into the next cell's frame across periodic faces.
 */
struct Walker {
    Kokkos::View<uint32_t *> offsets_faces_of_cell;
    Kokkos::View<uint32_t *> faces_of_cell;
    Kokkos::View<int32_t *[2]> cells_of_face;
    Kokkos::View<rtype *[N_DIM]> face_normals;
    Kokkos::View<rtype *[N_DIM]> face_coords;
    Kokkos::View<rtype *> cell_volume;
    Kokkos::View<uint8_t *> face_shift;
    PeriodicMaps maps;
    Kokkos::View<uint8_t *> face_action;  // (face): FaceAction

    static constexpr uint32_t MAX_STEPS = 64;

    enum Outcome : uint8_t { INSIDE, BOUNDARY, STUCK };

    /**
     * @brief Signed distance of x (in the frame of cell c) outside the plane
     *        of face f of c, and in n the face's unit normal out of c, in c's frame.
     */
    KOKKOS_INLINE_FUNCTION
    rtype distance(const uint32_t c, const uint32_t f, const rtype * x, rtype * n) const {
        const bool side1 = cells_of_face(f, 0) != static_cast<int32_t>(c);
        const uint8_t s = face_shift(f);
        rtype y[N_DIM];
        if (side1 && s) {
            maps.forward(s, x, y);
        } else {
            FOR_I_DIM y[i] = x[i];
        }
        rtype norm2 = 0.0_r, d = 0.0_r;
        FOR_I_DIM {
            norm2 += face_normals(f, i) * face_normals(f, i);
            d += (y[i] - face_coords(f, i)) * face_normals(f, i);
        }
        const rtype sign = side1 ? -1.0_r : 1.0_r;
        const rtype inv = sign / Kokkos::sqrt(norm2);
        FOR_I_DIM n[i] = face_normals(f, i) * inv;
        if (side1 && s && maps.rotated()) maps.unrotate(s, n);
        return d * inv;
    }

    /**
     * @brief Move from cell c across interior face f into its other cell, with
     *        x, and the n_vectors vectors of v (N_DIM each) if not null, into
     *        that cell's frame.
     */
    KOKKOS_INLINE_FUNCTION
    void cross(uint32_t & c, const uint32_t f, rtype * x, rtype * v = nullptr, const uint32_t n_vectors = 1) const {
        const bool side1 = cells_of_face(f, 0) != static_cast<int32_t>(c);
        const uint8_t s = face_shift(f);
        if (s) {
            rtype y[N_DIM];
            if (side1) {
                maps.forward(s, x, y);
            } else {
                maps.backward(s, x, y);
            }
            FOR_I_DIM x[i] = y[i];
            if (v && maps.rotated()) {
                for (uint32_t k = 0; k < n_vectors; k++) {
                    if (side1) {
                        maps.rotate(s, v + N_DIM * k);
                    } else {
                        maps.unrotate(s, v + N_DIM * k);
                    }
                }
            }
        }
        c = static_cast<uint32_t>(cells_of_face(f, side1 ? 0 : 1));
    }

    /**
     * @brief Walk from cell c to the cell holding x (in c's frame), updating
     *        both, and the n_vectors vectors of v if not null. Stops at the
     *        first face whose action is not CROSS (BOUNDARY, face set), or
     *        after MAX_STEPS.
     */
    KOKKOS_INLINE_FUNCTION
    Outcome walk(uint32_t & c, rtype * x, int32_t & face, rtype * v = nullptr, const uint32_t n_vectors = 1) const {
        for (uint32_t step = 0; step < MAX_STEPS; step++) {
            const rtype h = Kokkos::pow(cell_volume(c), 1.0_r / static_cast<rtype>(N_DIM));
            rtype best = precision_tol(1e-10, 1e-5) * h;
            int32_t exit = -1;
            for (uint32_t k = offsets_faces_of_cell(c); k < offsets_faces_of_cell(c + 1); k++) {
                const uint32_t f = faces_of_cell(k);
                rtype n[N_DIM];
                const rtype d = distance(c, f, x, n);
                if (d > best) {
                    best = d;
                    exit = static_cast<int32_t>(f);
                }
            }
            if (exit < 0) return INSIDE;
            if (face_action(static_cast<uint32_t>(exit)) != CROSS) {
                face = exit;
                return BOUNDARY;
            }
            cross(c, static_cast<uint32_t>(exit), x, v, n_vectors);
        }
        return STUCK;
    }
};

/**
 * @brief A particle as output reports it: its id, position, velocity (solid
 *        particles and droplets, else 0), temperature (with heat transfer and
 *        for droplets, else NaN), diameter (NaN for tracers), particles per
 *        parcel (solid particles and droplets, else NaN), mass (droplets, else
 *        NaN) and quantities.
 */
struct Record {
    uint64_t id;
    std::array<double, N_DIM> x;
    std::array<double, N_DIM> v;
    double T;
    double d;
    double w;
    double m;
    std::vector<double> q;
};

/** @brief The diameter over cell size above which mallard check warns (W-PARTICLE-SIZE). */
inline constexpr double SIZE_LIMIT = 0.1;

/** @brief The volume fraction above which mallard check warns (W-PARTICLE-VOLUME-FRACTION). */
inline constexpr double VOLUME_FRACTION_LIMIT = 0.01;

/** @brief Where the point-particle model holds: particles larger than a limit, and their largest diameter over cell size. */
struct Validity {
    uint64_t n_large = 0;
    double size_ratio = 0.0;
};

/**
 * @brief Droplets above the boiling temperature at their cell's pressure: the droplets, those superheated, and the
 *        largest superheat T_p - T_b(p).
 */
struct Superheat {
    uint64_t droplets = 0;
    uint64_t superheated = 0;
    double largest = 0.0;
};

/** @brief A particle's own variable, which [[statistics.conditional]] entries with particles = true read. */
struct ConditionalVariable {
    std::string name;
    Dimension dimension;
};

/** @brief Their indices in conditional_variables(); the velocity's components follow COND_V. */
enum ConditionalIndex : uint32_t { COND_D = 0, COND_T = 1, COND_M = 2, COND_MDOT = 3, COND_V = 4 };

/** @brief D_P, T_P, M_P, MDOT_P, V_X, V_Y (and V_Z), by ConditionalIndex. */
const std::vector<ConditionalVariable> & conditional_variables();

} // namespace particles

/**
 * @brief The particles of a run ([particles]): massless tracers whose velocity
 *        is the gas velocity of the reconstruction polynomial at their
 *        position, or solid spheres that drag and gravity accelerate, with
 *        their quantities ([[particles.quantities]]) and probes
 *        ([[particles.probes]]). Their positions, velocities and integrated
 *        quantities are a block of the solver's State, so every time
 *        integrator advances them with the flow, at its order.
 *
 * Storage is a fixed number of slots per rank (structure of arrays on the
 * device); an empty slot has id particles::EMPTY. Kernels run over every slot.
 * Each slot has width() values in the block, its position first, then its
 * velocity (solid particles) and temperature (with heat transfer), and n_aux()
 * values outside it (extrema and first times).
 */
class Particles {
    public:
        /** @brief Whether the input configures particles. */
        static bool configured(const Input & input) { return input.contains("particles"); }

        /** @brief The seed points of [particles] (points, then the lattice), seeded when no restart file has particles. */
        static std::vector<std::array<double, N_DIM>> seed_points(const Input & input);

        /**
         * @brief Read [particles] and seed the particles of this rank, or take
         *        them from a restart file's arrays (collective).
         * @param distribution The distribution of a distributed run, else null.
         * @param restart The arrays of the restart file the run starts from, or
         *        null; the particles are seeded when it holds none.
         * @param relocate Whether the file was written on another mesh: each particle goes to the cell that
         *        contains its position, and particles outside the mesh are counted as lost.
         * @param regions The regions expressions and probes read.
         * @param gas The single gas (the temperature at a particle, the drag on solid particles), or null for a mixture.
         * @param mixture The gas mixture, or null for a single gas.
         * @param gas_scalars Per cell its mass fractions, then other columns (mixtures; the gas at droplets).
         * @param t_begin The run's start time, and t_end the latest it can stop (infinite if unknown): the
         *        default capacity holds every particle the injectors emit in between.
         */
        void init(const Input & input, std::shared_ptr<const Mesh> mesh, const BoundaryData & boundaries,
                  const Distribution * distribution, const RestartArrays * restart, bool relocate,
                  region::Regions & regions, const Euler * gas, const MixtureModel * mixture = nullptr,
                  Kokkos::View<rtype **, Kokkos::LayoutRight> gas_scalars = {}, double t_begin = 0.0,
                  double t_end = std::numeric_limits<double>::infinity());

        /** @brief Reads and checks [particles] without the mesh; init reads it again. */
        void read(const Input & input, region::Regions & regions, const Euler * gas, const MixtureModel * mixture);

        /** @brief Velocities are relative to the rotating frame f: inertial particles feel its Coriolis and centrifugal forces. */
        void set_frame(const RotatingFrame & f) {
            solid.frame = f;
            droplet.motion.frame = f;
        }

        /** @brief The values of the particle block of a State: width() per slot. */
        size_t n_values() const { return size_t(capacity) * width; }

        /**
         * @brief Values per slot in the block: the position, the velocity of
         *        solid particles and their temperature with heat transfer, the
         *        integrated quantities.
         */
        uint32_t get_width() const { return width; }

        /** @brief The particle block of the solver's state. */
        const ParticleView & values() const { return x; }

        /** @brief The names of the quantities, in the order of Record::q. */
        const std::vector<std::string> & quantity_names() const { return quantities.names(); }

        /** @brief Whether the right-hand side reads the stage time (set_stage_time before velocity()). */
        bool reads_time() const { return quantities.reads_time() || solid.history; }

        /** @brief Whether the particles are solid or droplets, with a velocity of their own. */
        bool inertial() const { return is_solid; }

        /** @brief Whether the particles are evaporating droplets (type = "droplet"). */
        bool droplets() const { return is_droplet; }

        /**
         * @brief After a step, before relocate(): break the droplets up (a parcel then holds more, smaller
         *        droplets of the same mass, momentum and energy, or sheds a child parcel of the mass Kelvin-Helmholtz
         *        waves stripped, into a free slot), remove the droplets below the minimum
         *        diameter, and with two-way coupling give the gas state their remaining mass (as vapor), momentum
         *        and energy, deposited as couple() deposits (capturable).
         * @param exchange Fills the halo cells of a State from their owners.
         * @param accepted On the device, 0 after a rejected step, whose droplets do not break up (nullptr:
         *        accepted).
         */
        void remove_evaporated(const State & state, const std::function<void(const State &)> & exchange,
                               const rtype * accepted = nullptr);

        /** @brief Whether the particles act on the gas (coupling = "two-way" or "four-way"): couple() after velocity(). */
        bool two_way() const { return coupled; }

        /** @brief Whether the particles also act on one another (coupling = "four-way"): the granular stress. */
        bool four_way() const { return solid.four_way; }

        /** @brief Whether some particles have subgrid dispersion (subgrid_dispersion): give set_subgrid() the LES's fields. */
        bool disperses() const { return dispersion_column > 0; }

        /**
         * @brief The LES's fields subgrid dispersion reads, of every cell: [mu_t, ...] (the solver's
         *        les_coefficients, current at each right-hand side) and the eddy viscosity's filter width.
         */
        void set_subgrid(Kokkos::View<rtype *[3]> coefficients, Kokkos::View<rtype *> filter_width);

        /**
         * @brief Add to the gas rates rhs (per volume, owned cells) what the particles gave the gas at the stage
         *        velocity() last evaluated: per particle the opposite of its momentum and energy change less
         *        gravity's, times the particles per parcel, summed into the particles' cells and spread over
         *        the deposition width (particles::Deposition); droplets also their mass, as vapor. Volume
         *        filtered, over the gas fraction, which holds the gas that receives them.
         * @param x_stage The stage positions velocity() evaluated.
         * @param exchange Fills the halo cells of a State from their owners.
         */
        void couple(const ParticleView & x_stage, const State & rhs, const std::function<void(const State &)> & exchange);

        /** @brief What couple() last added, per owned cell, times the cell's measure. */
        const State & coupling_sources() const { return deposition.result(); }

        /**
         * @brief Whether the gas equations are volume filtered (volume_filtered): the gas takes the fraction alpha
         *        = 1 - phi of each cell that the particles leave it (volume_filter.h).
         */
        bool volume_filtered() const { return filtered_gas; }

        /** @brief Whether the drag or the heat transfer is for dense suspensions (particles::Solid::dense()). */
        bool dense() const { return is_solid && !is_droplet && solid.dense(); }

        /**
         * @brief Whether the particles read the gas fraction that deposit_gas_fraction() deposits at each stage:
         *        volume filtered, dense() or four_way().
         */
        bool reads_gas_fraction() const { return filtered_gas || dense() || four_way(); }

        /**
         * @brief The granular stress's force per particle volume, -grad(tau) / phi, of each owned cell from
         *        gas_fraction(), limited to move a particle GRANULAR_STEP of its cell in a step dt (the device's
         *        when dt_device is set; dt = 0: unlimited).
         */
        void granular_field(rtype dt, const rtype * dt_device);

        /**
         * @brief The gas fraction alpha = 1 - phi of the particles at the stage positions x_stage, deposited as
         *        couple() deposits, into gas_fraction() (halo included).
         */
        void deposit_gas_fraction(const ParticleView & x_stage, const std::function<void(const State &)> & exchange);

        /**
         * @brief Before the particles change cells at a step's end (relocate(), migrate(), inject()): the gas
         *        fraction of their positions and cells, which keep_gas() keeps the gas's content of.
         */
        void hold_gas_fraction(const ParticleView & x, const std::function<void(const State &)> & exchange);

        /**
         * @brief After they change cells: the gas fraction of the new cells, whose deposit differs from the held
         *        one by its truncation error (and by the particles injected or lost), and the gas state of each
         *        owned cell times the held fraction over it, so that alpha U is unchanged.
         */
        void keep_gas(const State & state, const std::function<void(const State &)> & exchange);

        /** @brief (cell, 0): the gas fraction of the last deposit_gas_fraction(), halo included. */
        const StateView & gas_fraction() const { return gas_fractions.flow; }

        /**
         * @brief Add to the gas rates rhs (per volume, owned cells) the change of the gas fraction as the particles
         *        move at the stage rates dxdt: -(U + p e_E) (d alpha / dt) / alpha, which with the fluxes keeps
         *        alpha U conserved, and in the energy the work -p d alpha / dt of the gas on them.
         * @param W The stage's cell states [rho, u, p].
         */
        void add_gas_fraction_rate(const State & solution, const ParticleView & dxdt, const State & rhs,
                                   Kokkos::View<rtype *[N_CONSERVATIVE]> W,
                                   const std::function<void(const State &)> & exchange);

        /**
         * @brief The dispersed-phase cell fields a run with this input has, in the columns of fields():
         *        PARTICLE_VOLUME_FRACTION, PARTICLE_NUMBER_DENSITY, PARTICLE_U_<axis> (solid particles and
         *        droplets), then PARTICLE_SOURCE_<conservative> (two-way coupling) and for droplets
         *        PARTICLE_SOURCE_RHOY_<vapor>.
         */
        static std::vector<std::string> field_names(const Input & input);

        /**
         * @brief The dispersed-phase fields of the current state per owned cell (field_names()): the particles'
         *        volume and number per cell volume, their mass-weighted mean velocity, and what they give the gas
         *        per volume and time at their present state (explicit rates), deposited as couple() deposits.
         * @param out (cell, field), at least n_owned rows.
         */
        void fields(Kokkos::View<rtype *[N_CONSERVATIVE]> W, FaceReconstruction & reconstruction,
                    const LSQVertexGradientFunctor & gradient, Kokkos::View<rtype *[N_CONSERVATIVE][N_DIM]> gradients,
                    const std::function<void(const State &)> & exchange,
                    const Kokkos::View<rtype **, Kokkos::LayoutRight> & out);

        /**
         * @brief The solid particles whose diameter is above limit times their cell's size (its measure to the power
         *        1 / N_DIM), and the largest such ratio, on all ranks (collective).
         */
        particles::Validity validity(double limit) const;

        /** @brief The droplets' boiling temperature at pressure p (host). */
        double boiling_temperature(double p) const { return droplet.liquid.boiling_temperature_at(p); }

        /** @brief Whether droplets flash-boil when superheated (flash_boiling, not "none"). */
        bool flash_boiling() const { return is_droplet && droplet.flash != particles::FlashBoiling::NONE; }
        /** @brief Whether flashing droplets burst ([particles.breakup] flash, not "none"). */
        bool flash_breakup() const { return is_droplet && breakup.flash != particles::FlashBreakup::NONE; }
        /** @brief The diameter flashing droplets superheated by dT burst into: the spacing of their bubbles. */
        double flash_burst_diameter(const double dT) const {
            return 2.0 * particles::flash_bubble_radius(dT, breakup.void_fraction);
        }

        /**
         * @brief The droplets of this rank (all ranks with all_ranks: collective) and those above the boiling
         *        temperature at the pressure of their cell's state W = [rho, u, p], with their largest superheat.
         */
        particles::Superheat superheat(Kokkos::View<rtype *[N_CONSERVATIVE]> W, bool all_ranks) const;

        /** @brief Whether solid particles have yet to take the gas velocity or temperature (start_from_gas()). */
        bool starts_at_gas() const { return start_v_at_gas || start_T_at_gas; }

        /**
         * @brief Give solid particles the gas velocity, and with heat transfer
         *        the gas temperature, at their positions, where neither the
         *        input nor the restart file gives them, from the cell states W
         *        (halo included).
         */
        void start_from_gas(Kokkos::View<rtype *[N_CONSERVATIVE]> W, FaceReconstruction & reconstruction,
                            const LSQVertexGradientFunctor & gradient,
                            Kokkos::View<rtype *[N_CONSERVATIVE][N_DIM]> gradients);

        /**
         * @brief The rates of a stage. Tracers: dx/dt is the gas velocity at the stage positions x,
         *        from the reconstruction polynomial of the cell that held each
         *        particle at the start of the step
         *        (FaceReconstruction::point_values) where the scheme has one,
         *        else from that cell's least-squares gradient. Within a step
         *        the velocity is one smooth function of the position, so the
         *        integrator keeps its order. Solid particles: dx/dt, dv/dt
         *        and dT_p/dt from the forces and heat transfer at the same gas
         *        state and the gradient of the same polynomial at the particle
         *        (particles::Solid, which integrates exponentially the
         *        relaxations faster than the step).
         *        The rates of the integrated quantities follow from the same
         *        state, and at the first stage of a step (the step's start) the
         *        extrema and first times are updated.
         * @param W Cell states W = [rho, u, p] of the stage, halo included.
         * @param reconstruction The face reconstruction of the stage.
         * @param gradient Least-squares gradients of W, written to gradients(c).
         * @param gradients_current Whether gradients already holds those of W in the owned cells, so that
         *        gradient need not run.
         * @param time The stage time on the device, if reads_time().
         * @param dt The step's dt, or if dt_device is not null the device scalar holding it (captured steps).
         */
        void velocity(const ParticleView & x_stage, const ParticleView & dxdt, Kokkos::View<rtype *[N_CONSERVATIVE]> W,
                      FaceReconstruction & reconstruction, const LSQVertexGradientFunctor & gradient,
                      Kokkos::View<rtype *[N_CONSERVATIVE][N_DIM]> gradients, bool gradients_current,
                      bool first_stage, const Kokkos::View<rtype> & time, rtype dt, const rtype * dt_device);

        /**
         * @brief The gas state W = [rho, u, p] at the particles' positions, as
         *        velocity() evaluates it, from the cell states W (halo included).
         */
        void sample(Kokkos::View<rtype *[N_CONSERVATIVE]> W, FaceReconstruction & reconstruction,
                    const LSQVertexGradientFunctor & gradient, Kokkos::View<rtype *[N_CONSERVATIVE][N_DIM]> gradients);

        /** @brief Whether some probe samples after this step. */
        bool probes_due(uint64_t step) const { return probes.due(step); }

        /**
         * @brief Lower step_limit to the next step after step that some probe or [[particles.fluxes]] entry
         *        samples, or to the next step with [[particles.crossings]], which the host writes after every
         *        step, and step_limit or t_limit to the next output of [[particles.trajectories]].
         */
        void probe_limits(uint64_t step, uint64_t & step_limit, rtype & t_limit) const {
            probes.due_limits(step, step_limit);
            for (const auto & c : crossings) {
                step_limit = std::min(step_limit, c.interval > 0 ? (step / c.interval + 1) * c.interval : step + 1);
            }
            for (const auto & tr : trajectories) {
                if (tr.clock.interval > 0) {
                    step_limit = std::min(step_limit, (step / tr.clock.interval + 1) * tr.clock.interval);
                } else {
                    t_limit = std::min(t_limit, tr.clock.due_time());
                }
            }
        }

        /** @brief Evaluate and write the probes due at step, from the gas state sample() left (collective). */
        void write_probes(uint64_t step, double t);

        /** @brief The files of the probes. */
        std::vector<std::string> probe_files() const { return probes.files(); }

        /**
         * @brief The index of name in particles::conditional_variables(), or -1 if it is none of them; throws
         *        InputError naming key where these particles have no such value (D_P of tracers, T_P without
         *        heat transfer, MDOT_P but for droplets).
         */
        int32_t conditional_variable(const std::string & name, const std::string & key);

        /**
         * @brief For [[statistics.conditional]] with particles = true, per slot: its weight, the particles of
         *        its parcel (by_mass: their mass) times fraction (if not empty) of its cell, 0 in empty slots;
         *        and its values of codes, -1 - k for conditional variable k, else sampler's code of its
         *        cell. MDOT_P is the evaporation rate in the gas of its cell (capturable).
         */
        void conditional_values(const Kokkos::View<int32_t *> & codes, const CellSampler & sampler,
                                const Kokkos::View<double *> & fraction, bool by_mass,
                                const Kokkos::View<double **, Kokkos::LayoutRight> & values,
                                const Kokkos::View<double *> & weights) const;

        /**
         * @brief Write the crossings of the step that ended at t, of length dt, which relocate() recorded
         *        (collective); nothing without [[particles.crossings]].
         */
        void write_crossings(uint64_t step, double t, double dt);

        /** @brief The files of [[particles.crossings]]. */
        std::vector<std::string> crossing_files() const;

        /** @brief Whether some entry of [[particles.fluxes]] writes a row after this step. */
        bool fluxes_due(uint64_t step) const;

        /**
         * @brief Write the rows of [[particles.fluxes]] due at step, at t: the crossings counted since each entry's
         *        previous row (collective).
         */
        void write_fluxes(uint64_t step, double t);

        /** @brief A restart at t: the next rows of [[particles.fluxes]] count the crossings from t. */
        void resume_fluxes(double t);

        /** @brief The files of [[particles.fluxes]]. */
        std::vector<std::string> flux_files() const;

        /** @brief Whether some entry of [[particles.trajectories]] is due after step, at t. */
        bool trajectories_due(uint64_t step, rtype t) const;

        /** @brief Whether the trajectories due read the gas at the particles: sample() before write_trajectories(). */
        bool trajectories_read_gas(uint64_t step, rtype t) const;

        /** @brief Append the trajectories due at step, at t, from the gas sample() left (collective). */
        void write_trajectories(uint64_t step, rtype t);

        /** @brief A restart at t: the trajectories continue after their outputs up to t, which the file holds. */
        void resume_trajectories(rtype t);

        /** @brief The files of [[particles.trajectories]]. */
        std::vector<std::string> trajectory_files() const;

        /**
         * @brief After a step: the cell holding each particle, reflections off
         *        walls and symmetry planes (rebounds with the restitution
         *        coefficients of [[particles.walls]] for solid particles, from
         *        the time within the step at which they reached the wall),
         *        removal of those that left the domain or stuck to a wall. On
         *        the device only, capturable in a step graph.
         */
        void relocate();

        /** @brief Steps between sorts of the particles by cell ([particles] sort_interval), 0 for none. */
        uint64_t get_sort_interval() const { return sort_interval; }

        /** @brief Whether the particles are sorted after the step that ends at step. */
        bool sort_due(uint64_t step) const { return sort_interval > 0 && step % sort_interval == 0; }

        /**
         * @brief After relocate(), migrate() and inject(): move the particles into the first slots, by cell and then
         *        id (particles::CellSort), with everything a slot carries from one step to the next. Results do not
         *        depend on the slots, so they stay bitwise the same. On the device only, capturable in a step graph.
         */
        void sort();

        /** @brief Whether every rank's particles fill its first slots by cell and then id (collective). */
        bool in_cell_order() const;

        /** @brief Whether [[particles.injectors]] seed particles during the run. */
        bool injects() const { return !injectors.empty(); }

        /**
         * @brief The injectors emit from time t on, releasing the count of those that start by then (the first
         *        call only: the run's start, after start_from_gas()). flow is the conservative state, which
         *        weighs the faces of injectors weighted by mass flux (summed over the ranks with NCCL if use_nccl).
         */
        void start_injection(double t, const StateView & flow, bool use_nccl) {
            injectors.start(t, injection_target(), flow, use_nccl);
        }

        /** @brief Whether injected solid particles take the gas velocity or temperature where they enter. */
        bool injects_at_gas() const { return is_solid && injectors.at_gas(); }

        /**
         * @brief Give the particles just injected without a velocity or temperature those of the gas at their
         *        positions, from the cell states W (halo included); on the device, capturable.
         */
        void settle_injected(Kokkos::View<rtype *[N_CONSERVATIVE]> W, FaceReconstruction & reconstruction,
                             const LSQVertexGradientFunctor & gradient,
                             Kokkos::View<rtype *[N_CONSERVATIVE][N_DIM]> gradients);

        /**
         * @brief After an accepted step, add the particles the injectors emitted up to time t_now, into the
         *        cells of this rank that hold them (particles::Injectors). On the device only: the device-time
         *        overload is capturable in a step graph. flow and use_nccl as for start_injection().
         */
        void inject(rtype t_now, const StateView & flow, bool use_nccl);
        void inject(const rtype * t_now, const StateView & flow, bool use_nccl);

        /** @brief Throw if injected or shed particles found no free slot on some rank (collective). */
        void check_capacity() const;

        /** @brief The injectors, as mallard check reports them. */
        const std::vector<particles::InjectorInfo> & injector_info() const { return injectors.info(); }

        /** @brief Parcels rate injector j emits from t0 to t1. */
        double injector_parcels(uint32_t j, double t0, double t1) const { return injectors.emitted(j, t0, t1); }

        /** @brief Send the particles that moved into halo cells to their owners (collective). */
        void migrate();

        /** @brief Whether particles move between ranks (distributed runs). */
        bool migrates() const { return distributed; }

        /** @brief Live particles on all ranks (collective). */
        uint64_t count() const;

        /** @brief Live particles on this rank. */
        uint64_t local_count() const;

        /** @brief Particles that left the domain, that were lost, and that stuck to walls, on all ranks (collective). */
        std::array<uint64_t, 3> removed() const;

        /** @brief Droplets removed below the minimum diameter, on all ranks (collective). */
        uint64_t evaporated() const;

        /** @brief Every particle, by increasing id, on every rank (collective). */
        std::vector<particles::Record> gather() const;

        /** @brief Enqueue copies of the particles into the host mirrors restart_arrays() reads (capturable). */
        void stage_output();

        /**
         * @brief The particles as stage_output() last staged them, by
         *        increasing id, on every rank (collective): PARTICLE_ID,
         *        PARTICLE_CELL (global cell), PARTICLE_X (N_DIM per particle),
         *        PARTICLE_V (solid particles and droplets, likewise), PARTICLE_T (with heat
         *        transfer and droplets), PARTICLE_E (energies of two-way coupled solid particles and of
         *        droplets), PARTICLE_P and PARTICLE_M (momenta and masses of droplets), PARTICLE_Q_<name> (per
         *        quantity), PARTICLE_HISTORY (with the Basset force, Solid::History per particle) and
         *        PARTICLE_REMOVED (left the domain, lost, stuck, evaporated).
         */
        RestartArrays restart_arrays() const;

        /**
         * @brief Add a snapshot of the particles (write_data's particle_fields): of these particle variables and
         *        quantities, a vector by its name without _X (U, V), of the particles inside region if not null.
         * @return Its index.
         * @throws InputError for a name that is no particle variable or quantity, naming key and line.
         */
        uint32_t add_snapshot(const std::vector<std::string> & names, const region::RegionView<> * region,
                              const std::string & key, size_t line);

        /** @brief The fields of snapshot k. */
        const std::vector<ParticleField> & snapshot_fields(uint32_t k) const { return snapshots[k].fields; }

        /** @brief Whether snapshot k reads the gas at the particles: sample() before stage_snapshot(). */
        bool snapshot_reads_gas(uint32_t k) const { return snapshots[k].gas; }

        /**
         * @brief Enqueue the values of snapshot k into its pinned mirrors, from the particles and the gas sample()
         *        left (capturable).
         */
        void stage_snapshot(uint32_t k);

        /** @brief This rank's particles of snapshot k as stage_snapshot() last staged them, in slot order. */
        ParticleCloud snapshot(uint32_t k) const;

        /** @brief Setup lines for the log. */
        std::vector<std::pair<std::string, std::string>> settings() const;

        uint32_t get_capacity() const { return capacity; }

        // Public because nvcc rejects device lambdas in non-public member functions
        /** @brief W at the stage positions x_stage into W_point, and its gradients into G_point if allocated. */
        void evaluate_gas(const ParticleView & x_stage, Kokkos::View<rtype *[N_CONSERVATIVE]> W,
                          FaceReconstruction & reconstruction, const LSQVertexGradientFunctor & gradient,
                          Kokkos::View<rtype *[N_CONSERVATIVE][N_DIM]> gradients, bool gradients_current);

        /** @brief Record the crossings of surfaces between the step's start and the positions before relocation. */
        void detect_crossings();

        /** @brief The fields of the crossings of this step, from the particles' slots. */
        void evaluate_crossings();

        /** @brief Keep each slot's position and id, where the next step starts (crossings of surfaces). */
        void remember_positions();

    private:
        /** @brief The velocity of the particle in slot values y (from the velocity on) into v, on the host. */
        void host_velocity(const rtype * y, rtype * v) const;

        /**
         * @brief The values a restart file or migration carries per particle after its id and cell: block, aux, then
         *        the properties (diameter and weight of solid particles and droplets).
         */
        uint32_t persistent() const { return width + aux_width() + n_props; }

        /** @brief Values per slot in aux: those of the quantities, then the history of the Basset force (Solid::History). */
        uint32_t aux_width() const { return quantities.n_aux() + solid.n_history(); }

        /** @brief Where inject() puts new particles. */
        particles::InjectionTarget injection_target() const;

        /** @brief The velocity and temperature particles are seeded with, if given, and the first quantity column. */
        struct Start {
            std::array<rtype, N_DIM> v{};
            rtype T = 0.0_r;
            bool v_given = false, T_given = false;
            uint32_t first_quantity = N_DIM;
            rtype deposition_width = 0.0_r;
        };
        /** @brief Reads the type, the solid's or droplet's properties, the coupling, the quantities and the probes of [particles]. */
        Start read_settings(const Input & input, region::Regions & regions, const Euler * gas, const MixtureModel * mixture);

        /** @brief An entry of [[particles.walls]]. */
        struct Wall {
            std::string where;
            size_t line = 0;
            std::vector<std::string> zones;
            bool stick = false;
            rtype coefficients[2] = {1.0_r, 1.0_r};
        };
        std::vector<Wall> wall_entries(const Input & table) const;

        /** @brief Read [[particles.walls]] into the face actions and restitution coefficients. */
        void read_walls(const Input & table, Kokkos::View<uint8_t *>::host_mirror_type & action);

        std::shared_ptr<const Mesh> mesh;
        particles::Walker walker;
        uint32_t capacity = 0;
        uint32_t width = N_DIM;
        uint32_t n_owned = 0;
        double R = 0.0;
        bool is_solid = false;
        bool heated = false;
        bool start_v_at_gas = false;
        bool start_T_at_gas = false;
        bool coupled = false;
        bool filtered_gas = false;
        bool is_droplet = false;
        rtype weight = 1.0_r;  // particles per parcel
        particles::Solid solid;
        particles::Droplet droplet;
        particles::Breakup breakup;
        std::string vapor_name;
        std::string liquid_tables;  // the setup log's line of a library liquid's tables
        double minimum_diameter = 0.0;
        Kokkos::View<rtype **, Kokkos::LayoutRight> scalars;  // (cell, k): mass fractions of the gas (mixtures)
        Kokkos::View<double **, Kokkos::LayoutRight> work;    // (slot, species): droplets' work memory
        Kokkos::View<rtype **, Kokkos::LayoutRight> cell_fractions;  // (slot, species): their cells' Y, for MDOT_P
        // Child parcels of Kelvin-Helmholtz stripping
        Kokkos::View<double *[2]> shedding;  // (slot): Breakup::Split child and shed
        Kokkos::View<uint32_t *> shed_list, shed_free;  // (k): shedding slots, free slots
        Kokkos::View<uint32_t[2]> shed_counts;  // shedding slots, free slots
        Kokkos::View<uint64_t> shed_overflow;   // child parcels that found no free slot

        /** @brief Put the child parcels breakup marked in shedding into free slots (capturable). */
        void shed_children();
        particles::Deposition deposition;
        particles::Deposition volume_deposit;  // reads_gas_fraction(): the particles' volume
        State gas_fractions;           // reads_gas_fraction(): (cell, 0) the gas fraction alpha
        Kokkos::View<rtype *> held_fractions;  // volume_filtered: (owned cell) of hold_gas_fraction()
        particles::GranularStress granular;
        Kokkos::View<rtype *[N_DIM]> granular_forces;  // four_way(): (owned cell) of granular_field()

        particles::Quantities quantities;
        particles::ParticleProbes probes;
        particles::Injectors injectors;
        // Subgrid dispersion: the subgrid velocity at block columns [dispersion_column, + N_DIM), then 1 for the
        // particles that disperse (else 0); no columns (0) when no particle does
        particles::SubgridDispersion dispersion;
        bool seeds_dispersed = false;
        uint32_t dispersion_column = 0;
        Kokkos::View<rtype *[3]> sgs_coefficients;
        Kokkos::View<rtype *> sgs_width;
        Kokkos::View<rtype **, Kokkos::LayoutRight> dispersion_rates;  // (slot, k): the step's dx / h, then du' / h
        Kokkos::View<uint64_t> dispersion_draws;  // steps taken, the counter of the random numbers
        Kokkos::View<uint64_t>::host_mirror_type h_dispersion_draws;
        uint32_t n_props = 0;
        rtype default_diameter = 0.0_r;
        uint64_t n_seeded = 0;
        uint64_t n_restored = 0;
        bool distributed = false;
        uint64_t sort_interval = 0;
        particles::CellSort cell_sort;

        /** @brief Particle variables and quantities a list of names gives (snapshots, crossings). */
        struct Resolved {
            std::vector<ParticleField> fields;
            std::vector<uint32_t> columns;  // the particle variable of each column
            bool gas = false;               // some field reads the gas at the particle
        };
        Resolved resolve_fields(const std::vector<std::string> & names, const std::string & key, size_t line,
                                const std::string & docs) const;

        /** @brief Staging of particles (a snapshot, a trajectory's output) inside region if not null, members of bit if not NO_MEMBERSHIP. */
        static constexpr uint32_t NO_MEMBERSHIP = UINT32_MAX;
        uint32_t add_staging(const Resolved & resolved, const region::RegionView<> * region, uint32_t bit);

        /** @brief The header of a records file: step, t, id, the position, then extra and the fields. */
        static std::string record_header(const std::vector<ParticleField> & fields, const std::string & extra);

        /** @brief A [[particles.trajectories]] entry as read without the mesh. */
        struct TrajectoryEntry {
            Input input;
            std::string where;
            particles::Trajectory trajectory;
            const region::Region * region = nullptr;
            Resolved fields;
        };
        std::vector<TrajectoryEntry> trajectory_entries(const Input & table, region::Regions & regions) const;

        /**
         * @brief Read [[particles.trajectories]], the membership of each particle by its seed point (points in id
         *        order), and set up their files.
         */
        void init_trajectories(const Input & input, const Input & table, region::Regions & regions,
                               const std::vector<std::array<double, N_DIM>> & points);

        /** @brief Whether some entry of [[particles.crossings]] writes a row per crossing. */
        bool records_crossings() const;

        /** @brief The header of the files of [[particles.fluxes]]. */
        std::string flux_header() const;

        /** @brief A [[particles.crossings]] or [[particles.fluxes]] entry as read without the mesh. */
        struct CrossingEntry {
            Input input;
            std::string where, name, file;
            bool tally = false;  // [[particles.fluxes]]
            uint64_t interval = 0;
            Resolved fields;
        };
        std::vector<CrossingEntry> crossing_entries(const Input & table, region::Regions & regions) const;

        /** @brief Read [[particles.crossings]] and [[particles.fluxes]] and set up their files and device events. */
        void init_crossings(const Input & input, const Input & table, region::Regions & regions);

        // [[particles.crossings]], then [[particles.fluxes]]
        std::vector<particles::Crossing> crossings;
        bool uniform_parcels = false;  // every parcel has the seeds' weight and diameter: fluxes write particles and mass
        particles::CrossingEvents events;
        std::vector<particles::Surface> surfaces;
        Kokkos::View<uint32_t *> exit_mask;         // (face): bit e for entry e on its zone, empty without exits
        Kokkos::View<double *[3], Kokkos::LayoutLeft> crossing_start;  // (slot): position at the step's start
        Kokkos::View<uint64_t *> crossing_id;       // (slot): its particle then, EMPTY if none
        Kokkos::View<uint32_t **> crossing_columns; // (entry, j): particle variable of field column j
        Kokkos::View<uint32_t *> crossing_width;    // (entry): its columns
        Kokkos::View<double **, Kokkos::LayoutRight> crossing_values;  // (event, column)

        // [[particles.trajectories]]
        std::vector<particles::Trajectory> trajectories;
        Kokkos::View<uint32_t *> trajectory_members;  // (seed id): bit k for entry k

        struct Snapshot {
            std::vector<ParticleField> fields;
            uint32_t n_columns = 0;
            bool gas = false;
            bool filtered = false;
            uint32_t bit = NO_MEMBERSHIP;  // members of this trajectory only
            region::RegionView<> region;
            Kokkos::View<uint32_t *> variable;  // (column): its particle variable
            Kokkos::View<uint64_t *> id;        // (slot): EMPTY outside the region
            Kokkos::View<double **, Kokkos::LayoutRight> values;  // (slot, position then columns)
            Kokkos::View<uint64_t *>::host_mirror_type h_id;
            Kokkos::View<double **, Kokkos::LayoutRight>::host_mirror_type h_values;
        };
        std::vector<Snapshot> snapshots;

        ParticleView x;                     // (width slot + k): position, velocity (solid), temperature (heated), integrated quantities
        Kokkos::View<rtype **, Kokkos::LayoutRight> aux;  // (slot, k): extrema, first times, history of the Basset force
        Kokkos::View<rtype **, Kokkos::LayoutRight> props;  // (slot, k): diameter, particles per parcel (solid)
        Kokkos::View<rtype *> initial_aux;  // (k): aux of a new particle
        Kokkos::View<uint8_t *> at_gas;     // (slot): particles::SETTLE_* of injected particles awaiting the gas's values
        Kokkos::View<uint64_t *> id;        // (slot), EMPTY if free
        Kokkos::View<uint32_t *> cell;      // (slot): local cell at the start of the step
        Kokkos::View<uint64_t[4]> n_removed;  // left the domain, lost, stuck, evaporated
        Kokkos::View<rtype *[2]> restitution;  // (face): normal and tangential, at walls solid particles rebound off
        Kokkos::View<rtype **, Kokkos::LayoutRight> step_start;  // (slot, k): solid particles at the step's start (Solid::Start)

        // Stage scratch
        Kokkos::View<uint32_t *> point_cell;  // cell, 0 in empty slots
        Kokkos::View<rtype *[N_DIM]> offsets;
        Kokkos::View<rtype *[N_CONSERVATIVE]> W_point;
        Kokkos::View<rtype *[N_CONSERVATIVE][N_DIM]> G_point;  // dW/dx at the particles, for forces that read it
        Kokkos::View<uint8_t *> G_exact;  // (slot): 1 where G_point is the polynomial's (point_gradients)
        Kokkos::View<uint32_t *> marked;      // (cell): its gradient is needed

        // Staged for restart files
        PinnedMirrors mirrors;
        Kokkos::View<uint64_t *>::host_mirror_type h_id;
        Kokkos::View<uint32_t *>::host_mirror_type h_cell;
        ParticleView::host_mirror_type h_x;
        Kokkos::View<rtype **, Kokkos::LayoutRight>::host_mirror_type h_aux;
        Kokkos::View<rtype **, Kokkos::LayoutRight>::host_mirror_type h_props;
        Kokkos::View<uint64_t[4]>::host_mirror_type h_removed;

        // Migration (host)
        std::vector<int> halo_owner;        // (halo cell - n_owned): owner rank, -1 if unknown
        std::vector<uint64_t> global_cell;  // (local cell)
        std::unordered_map<uint64_t, uint32_t> local_of_global;  // owned cells
        Kokkos::View<uint32_t *> slots;     // (slot): emigrants, then free slots
};

#endif // PARTICLES_H
