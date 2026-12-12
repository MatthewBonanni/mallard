/**
 * @file halo_exchange.h
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Fills halo cells with their owners' values.
 * @version 0.3
 * @date 2026-10-02
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#ifndef HALO_EXCHANGE_H
#define HALO_EXCHANGE_H

#include <cstdint>
#include <vector>

#include <Kokkos_Core.hpp>

#include "comm.h"
#include "common_typedef.h"
#include "distribution.h"
#include "state.h"

/**
 * @brief Point-to-point exchange of per-cell state following a Distribution's
 *        plan. Buffers are packed on the device; they go to MPI directly when
 *        host-accessible or with Mallard_GPU_AWARE_MPI, else through host copies.
 */
class HaloExchange {
    public:
        HaloExchange() = default;
        /** @brief With nccl, messages are NCCL operations on the default execution space's stream. */
        HaloExchange(const Distribution & dist, bool nccl);

        /** @brief Overwrite the halo cells of U with the owners' values (collective among neighbors). */
        void exchange(const State & U) {
            start(U);
            finish(U);
        }

        /**
         * @brief Send the owned values of U that neighbors need and post the
         *        receives; the halo cells of U stay stale until finish(). Packs
         *        on exec; with MPI the host waits for exec's work so far, with
         *        NCCL nothing blocks the host: the messages are ordered after the
         *        work enqueued so far on exec.
         */
        void start(const State & U, const Kokkos::DefaultExecutionSpace & exec = Kokkos::DefaultExecutionSpace());

        /**
         * @brief Wait for the messages of start() and fill the halo cells of U
         *        on exec (with NCCL: enqueue the filling after the messages).
         */
        void finish(const State & U, const Kokkos::DefaultExecutionSpace & exec = Kokkos::DefaultExecutionSpace());

        /** @brief Overwrite the halo rows of values (cell, column) with the owners' rows (collective among neighbors). */
        void exchange(const Kokkos::View<rtype **> & values,
                      const Kokkos::DefaultExecutionSpace & exec = Kokkos::DefaultExecutionSpace());

        bool active() const { return !ranks.empty(); }

        bool uses_nccl() const { return nccl; }

    private:
        void allocate_buffers(uint32_t n_values_per_cell);
        /** @brief Post the messages of the packed send buffer, stride values per cell. */
        void post(uint32_t stride, const Kokkos::DefaultExecutionSpace & exec);
        /** @brief Wait for the messages of post() and leave them in the receive buffer. */
        void wait(const Kokkos::DefaultExecutionSpace & exec);

        std::vector<int> ranks;
        bool nccl = false;
        uint32_t n_values = 0;  // per cell the buffers hold; a state's cells take the flow block, then its species
        std::vector<uint32_t> send_offsets, recv_offsets;  // per neighbor, in cells
        Kokkos::View<uint32_t *> send_cells, recv_cells;
        Kokkos::View<rtype *> send_buffer, recv_buffer;
        Kokkos::View<rtype *>::host_mirror_type h_send_buffer, h_recv_buffer;
#ifdef Mallard_HAS_MPI
        std::vector<MPI_Request> requests;
#endif
};

#endif // HALO_EXCHANGE_H
