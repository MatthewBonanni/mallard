/**
 * @file particle_lagrangian.h
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Lagrangian statistics of the particles ([[particles.autocorrelation]], [[particles.pairs]]): the
 *        velocity autocorrelation along their paths and the dispersion of pairs, bit for bit on any rank count.
 * @version 0.1
 * @date 2026-12-08
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#ifndef PARTICLE_LAGRANGIAN_H
#define PARTICLE_LAGRANGIAN_H

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "common.h"
#include "input.h"

using RestartArrays = std::vector<std::pair<std::string, std::vector<double>>>;

namespace particles {

/** @brief The particles of one rank at a sample: per particle its id, then its position and velocity in xv. */
struct LagrangianSample {
    std::vector<uint64_t> id;
    std::vector<double> xv;  // 2 N_DIM per particle
};

/**
 * @brief The shortest of the separations r + sum_j n_j T_j, n_j in {-1, 0, 1}, over the periodic translations
 *        T_j (the first in that enumeration on ties): the separation of two points across periodic sides.
 */
std::array<double, N_DIM> nearest_image(const std::array<double, N_DIM> & r,
                                        const std::vector<std::array<double, N_DIM>> & translations);

/**
 * @brief The entries of [[particles.autocorrelation]] and [[particles.pairs]]. Each takes its origin at its
 *        first sample at or after its start: the particles there are its members (an autocorrelation keeps their
 *        velocities, and their displacements since; pairs, the members closer than its separation band, and their
 *        separations). Every
 *        interval steps after it writes a row of statistics over the members still in the domain, summed on the
 *        host in the members' order, so the same on any rank count. Restart files carry each origin.
 */
class LagrangianStatistics {
    public:
        /** @brief Read the entries of [particles] (no mesh needed). */
        void read(const Input & table);

        /**
         * @brief The periodic translations of the mesh for the pairs' separations, and the origins a restart
         *        file holds, if any.
         */
        void start(const std::vector<std::array<rtype, N_DIM>> & translations, bool rotational,
                   const RestartArrays * restart);

        bool empty() const { return entries.empty(); }

        /** @brief Whether some entry samples after this step. */
        bool due(uint64_t step) const;

        /** @brief Lower step_limit to the next step after step that some entry samples. */
        void due_limits(uint64_t step, uint64_t & step_limit) const;

        /** @brief Take the origins due and write the rows of the entries due at step, at t (collective). */
        void sample(uint64_t step, double t, const LagrangianSample & local, bool distributed);

        /** @brief The origins of the entries that have one. */
        RestartArrays restart_arrays() const;

        std::vector<std::string> files() const;
        std::vector<std::string> summary() const;

    private:
        struct Entry {
            bool pairs = false;
            std::string name, file;
            uint64_t interval = 1;
            std::optional<double> start;
            double separation[2] = {0.0, 0.0};
            // The origin
            bool started = false, resumed = false, written = false;
            double t0 = 0.0;
            std::vector<uint64_t> members;  // ids, ascending
            std::vector<double> v0;         // autocorrelation: N_DIM per member
            double c0 = 0.0;                // autocorrelation: the trace of the velocity covariance at t0
            std::vector<double> x_last;     // autocorrelation: N_DIM per member, its position at the last row
            std::vector<double> dx;         // autocorrelation: N_DIM per member, its displacement since t0
            std::vector<std::array<uint32_t, 2>> pair;  // pairs: members a < b
            std::vector<double> r0;                     // pairs: N_DIM per pair
        };

        void take_origin(Entry & e, double t, const LagrangianSample & local, bool distributed) const;
        /** @brief Positions and velocities of e's members (2 N_DIM each), then whether each is in the domain. */
        std::vector<double> gather_members(const Entry & e, const LagrangianSample & local, bool distributed) const;
        /** @brief Add each member's displacement since the last row, across periodic sides, to e.dx. */
        void displace(Entry & e, const std::vector<double> & values) const;
        std::vector<double> row(const Entry & e, const std::vector<double> & values) const;
        void write(Entry & e, uint64_t step, double t, const std::vector<double> & values);
        static double covariance_trace(const Entry & e);

        std::vector<Entry> entries;
        std::vector<std::array<double, N_DIM>> m_translations;
        bool m_rotational = false;
};

} // namespace particles

#endif // PARTICLE_LAGRANGIAN_H
