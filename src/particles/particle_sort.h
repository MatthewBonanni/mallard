/**
 * @file particle_sort.h
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Reordering of the particle slots by the cell holding each particle
 *        ([particles] sort_interval), so that the particles of a cell, and of
 *        neighboring cells in the mesh's locality order, sit together in memory.
 *        Design: docs/design/particles.md.
 * @version 0.1
 * @date 2026-12-08
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#ifndef PARTICLE_SORT_H
#define PARTICLE_SORT_H

#include <cstddef>
#include <cstdint>

#include <Kokkos_Core.hpp>

#include "common.h"

namespace particles {

/**
 * @brief A counting sort of the occupied slots by local cell, then by id within a cell: order() finds the slot each
 *        new slot takes its particle from, the occupied slots first, and apply() moves an array accordingly, empty
 *        slots after the occupied ones. The order is a function of the cells and ids alone, not of the slots the
 *        particles held, and every kernel has a fixed size and reads nothing back to the host, so a step graph can
 *        capture it.
 */
class CellSort {
    public:
        /**
         * @brief Allocate for n_cells cells and n_slots slots, with room for an array of bytes_per_slot bytes per
         *        slot in apply().
         */
        void init(uint32_t n_cells, uint32_t n_slots, size_t bytes_per_slot);

        bool initialized() const { return slots.is_allocated(); }

        /** @brief The order of the slots whose ids are not EMPTY, by cells and then ids. */
        void order(const Kokkos::View<uint64_t *> & ids, const Kokkos::View<uint32_t *> & cells);

        /**
         * @brief Move the n values per slot of data (value j of slot s at data[s slot_stride + j value_stride]) in
         *        the last order(), with fill in the slots after the occupied ones. Instantiated for float, double,
         *        uint64_t, uint32_t and uint8_t.
         */
        template <class T>
        void apply(T * data, uint32_t n, size_t slot_stride, size_t value_stride, T fill) const;

        /**
         * @brief Whether the occupied slots come first, by cells and then ids, as order() and apply() leave them
         *        (on the host).
         */
        static bool in_order(const Kokkos::View<uint64_t *> & ids, const Kokkos::View<uint32_t *> & cells);

    private:
        uint32_t n_cells = 0;
        uint32_t n_slots = 0;
        size_t scratch_bytes = 0;
        Kokkos::View<uint32_t *> count;       // (cell): occupied slots, during order()
        Kokkos::View<uint32_t *> begin;       // (cell + 1): the first new slot of the cell's particles
        Kokkos::View<uint32_t *> slots;       // (new slot): the slot its particle comes from
        Kokkos::View<uint64_t *> scratch;     // apply()'s copy of an array in the new order
};

} // namespace particles

#endif // PARTICLE_SORT_H
