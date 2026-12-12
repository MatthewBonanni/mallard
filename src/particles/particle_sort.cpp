/**
 * @file particle_sort.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Counting sort of the particle slots by cell.
 * @version 0.1
 * @date 2026-12-08
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include "particle_sort.h"

#include <stdexcept>

#include "gated.h"
#include "particles.h"

namespace particles {

namespace {

/** @brief Sift the slot at root of the max-heap a[0, end) of slots by id down to its place. */
KOKKOS_INLINE_FUNCTION
void sift(uint32_t * a, uint32_t root, const uint32_t end, const Kokkos::View<uint64_t *> & ids) {
    while (2 * root + 1 < end) {
        uint32_t child = 2 * root + 1;
        if (child + 1 < end && ids(a[child]) < ids(a[child + 1])) child++;
        if (!(ids(a[root]) < ids(a[child]))) return;
        const uint32_t t = a[root];
        a[root] = a[child];
        a[child] = t;
        root = child;
    }
}

/** @brief Sort the n slots at a by their ids: insertion for short runs, else heapsort (no recursion, no memory). */
KOKKOS_INLINE_FUNCTION
void sort_by_id(uint32_t * a, const uint32_t n, const Kokkos::View<uint64_t *> & ids) {
    if (n <= 16) {
        for (uint32_t i = 1; i < n; i++) {
            const uint32_t s = a[i];
            const uint64_t key = ids(s);
            uint32_t j = i;
            for (; j > 0 && ids(a[j - 1]) > key; j--) a[j] = a[j - 1];
            a[j] = s;
        }
        return;
    }
    for (uint32_t k = n / 2; k-- > 0;) sift(a, k, n, ids);
    for (uint32_t end = n - 1; end > 0; end--) {
        const uint32_t t = a[0];
        a[0] = a[end];
        a[end] = t;
        sift(a, 0, end, ids);
    }
}

void count_cells(const Kokkos::View<uint64_t *> & ids, const Kokkos::View<uint32_t *> & cells,
                 const Kokkos::View<uint32_t *> & count, const Kokkos::View<uint32_t *> & begin,
                 const Kokkos::View<uint32_t *> & slots, const uint32_t n_cells, const uint32_t n_slots) {
    gated::fill(count, 0u);
    gated::parallel_for("particle_sort_count", n_slots, KOKKOS_LAMBDA(const uint32_t s) {
        if (ids(s) != EMPTY) Kokkos::atomic_inc(&count(cells(s)));
    });
    gated::parallel_scan("particle_sort_begin", n_cells, KOKKOS_LAMBDA(const uint32_t c, uint32_t & k, const bool last) {
        if (last) begin(c) = k;
        k += count(c);
        if (last && c + 1 == n_cells) begin(n_cells) = k;
    });
    // Into each cell's range in any order, which the sort by id then fixes
    gated::parallel_for("particle_sort_scatter", n_slots, KOKKOS_LAMBDA(const uint32_t s) {
        if (ids(s) == EMPTY) return;
        const uint32_t c = cells(s);
        slots(begin(c) + Kokkos::atomic_fetch_sub(&count(c), 1u) - 1u) = s;
    });
    gated::parallel_for("particle_sort_by_id", n_cells, KOKKOS_LAMBDA(const uint32_t c) {
        // An empty cell past the last particle begins at n_slots, outside slots
        const uint32_t n = begin(c + 1) - begin(c);
        if (n > 1) sort_by_id(&slots(begin(c)), n, ids);
    });
}

template <class T>
void move_slots(T * data, const uint32_t n, const size_t slot_stride, const size_t value_stride, const T fill,
                const Kokkos::View<uint32_t *> & begin, const Kokkos::View<uint32_t *> & slots, T * copy,
                const uint32_t n_cells, const uint32_t n_slots) {
    gated::parallel_for("particle_sort_gather", n_slots, KOKKOS_LAMBDA(const uint32_t k) {
        T * out = copy + size_t(n) * k;
        if (k < begin(n_cells)) {
            const T * in = data + slot_stride * slots(k);
            for (uint32_t j = 0; j < n; j++) out[j] = in[value_stride * j];
        } else {
            for (uint32_t j = 0; j < n; j++) out[j] = fill;
        }
    });
    gated::parallel_for("particle_sort_put", n_slots, KOKKOS_LAMBDA(const uint32_t k) {
        T * row = data + slot_stride * k;
        const T * in = copy + size_t(n) * k;
        for (uint32_t j = 0; j < n; j++) row[value_stride * j] = in[j];
    });
}

} // namespace

void CellSort::init(const uint32_t n_cells_in, const uint32_t n_slots_in, const size_t bytes_per_slot) {
    n_cells = n_cells_in;
    n_slots = n_slots_in;
    scratch_bytes = bytes_per_slot;
    count = Kokkos::View<uint32_t *>("particle_sort_count", n_cells);
    begin = Kokkos::View<uint32_t *>("particle_sort_begin", n_cells + 1);
    slots = Kokkos::View<uint32_t *>("particle_sort_slots", n_slots);
    scratch = Kokkos::View<uint64_t *>("particle_sort_scratch", (size_t(n_slots) * bytes_per_slot + 7) / 8);
}

void CellSort::order(const Kokkos::View<uint64_t *> & ids, const Kokkos::View<uint32_t *> & cells) {
    count_cells(ids, cells, count, begin, slots, n_cells, n_slots);
}

template <class T>
void CellSort::apply(T * data, const uint32_t n, const size_t slot_stride, const size_t value_stride,
                     const T fill) const {
    if (n == 0 || n_slots == 0) return;
    if (n * sizeof(T) > scratch_bytes) throw std::logic_error("CellSort::apply: more bytes per slot than allocated");
    move_slots(data, n, slot_stride, value_stride, fill, begin, slots, reinterpret_cast<T *>(scratch.data()), n_cells,
               n_slots);
}

template void CellSort::apply<float>(float *, uint32_t, size_t, size_t, float) const;
template void CellSort::apply<double>(double *, uint32_t, size_t, size_t, double) const;
template void CellSort::apply<uint64_t>(uint64_t *, uint32_t, size_t, size_t, uint64_t) const;
template void CellSort::apply<uint32_t>(uint32_t *, uint32_t, size_t, size_t, uint32_t) const;
template void CellSort::apply<uint8_t>(uint8_t *, uint32_t, size_t, size_t, uint8_t) const;

bool CellSort::in_order(const Kokkos::View<uint64_t *> & ids, const Kokkos::View<uint32_t *> & cells) {
    uint64_t misplaced = 0;
    gated::parallel_reduce("particle_sort_check", ids.extent(0), KOKKOS_LAMBDA(const size_t k, uint64_t & m) {
        if (k == 0 || ids(k) == EMPTY) return;
        const bool after = ids(k - 1) != EMPTY &&
                           (cells(k - 1) < cells(k) || (cells(k - 1) == cells(k) && ids(k - 1) < ids(k)));
        m += after ? 0u : 1u;
    }, misplaced);
    return misplaced == 0;
}

} // namespace particles
