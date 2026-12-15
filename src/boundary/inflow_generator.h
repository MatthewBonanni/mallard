/**
 * @file inflow_generator.h
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief What sets the target velocities of an `inlet_state` with `nscbc` at
 *        every stage: synthetic turbulence or a precursor's planes.
 * @version 0.1
 * @date 2026-12-02
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#ifndef INFLOW_GENERATOR_H
#define INFLOW_GENERATOR_H

#include <string>

#include <Kokkos_Core.hpp>

#include "common.h"

/**
 * @brief Writes the target velocity of an inlet's faces at a time into BoundaryData::char_target(_next), and
 *        for some their temperature or density into BoundaryData::char_thermo.
 */
class InflowGenerator {
    public:
        virtual ~InflowGenerator() = default;

        /** @brief The target velocities at time t (host time; tests and setup). */
        virtual void fill(double t, const Kokkos::View<rtype *[N_DIM]> & target) = 0;
        /** @brief The same at the time on the device (kernels only, capturable in a step graph). */
        virtual void fill(const Kokkos::View<rtype> & time, const Kokkos::View<rtype *[N_DIM]> & target) = 0;
        /**
         * @brief The target temperatures or densities of the faces at the time on the device, into
         *        BoundaryData::char_thermo, for generators that set them (BoundaryCondition::FACE_T, FACE_RHO).
         */
        virtual void fill_thermo(const Kokkos::View<rtype> & /*time*/, const Kokkos::View<rtype *> & /*thermo*/) {}
        /** @brief One-line description for the run log. */
        virtual std::string summary() const = 0;
};

#endif // INFLOW_GENERATOR_H
