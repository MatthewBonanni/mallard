/**
 * @file halo_exchange.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Fills halo cells with their owners' values.
 * @version 0.3
 * @date 2026-10-02
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include "halo_exchange.h"
#include "gated.h"

#include <stdexcept>

#include "device_comm.h"

namespace {

Kokkos::View<uint32_t *> flatten(const std::vector<std::vector<uint32_t>> & lists, std::vector<uint32_t> & offsets,
                                 const char * label) {
    offsets.assign(1, 0);
    for (const auto & l : lists) offsets.push_back(offsets.back() + static_cast<uint32_t>(l.size()));
    Kokkos::View<uint32_t *> v(label, offsets.back());
    auto h = Kokkos::create_mirror_view(v);
    size_t k = 0;
    for (const auto & l : lists) {
        for (uint32_t c : l) h(k++) = c;
    }
    Kokkos::deep_copy(v, h);
    return v;
}

#ifdef Mallard_HAS_MPI
[[maybe_unused]] constexpr bool device_is_host_accessible =
    Kokkos::SpaceAccessibility<Kokkos::HostSpace, Kokkos::DefaultExecutionSpace::memory_space>::accessible;

#ifdef Mallard_GPU_AWARE_MPI
constexpr bool stage_through_host = false;
#else
constexpr bool stage_through_host = !device_is_host_accessible;
#endif
#endif

} // namespace

HaloExchange::HaloExchange(const Distribution & dist, const bool nccl_) : ranks(dist.neighbors), nccl(nccl_) {
    if (nccl && !comm::nccl_available()) throw std::logic_error("HaloExchange: built without NCCL");
    send_cells = flatten(dist.send_cells, send_offsets, "halo_send_cells");
    recv_cells = flatten(dist.recv_cells, recv_offsets, "halo_recv_cells");
    allocate_buffers(N_CONSERVATIVE);
    if (nccl) {
        // NCCL connects to each peer at its first message: do that during setup
        exchange(State("halo_warm_up", static_cast<uint32_t>(dist.global_cell.size()), 0));
        Kokkos::fence("halo_warm_up");
    }
}

void HaloExchange::allocate_buffers(const uint32_t n_values_per_cell) {
    n_values = n_values_per_cell;
    send_buffer = Kokkos::View<rtype *>("halo_send_buffer", send_offsets.back() * n_values);
    recv_buffer = Kokkos::View<rtype *>("halo_recv_buffer", recv_offsets.back() * n_values);
    h_send_buffer = Kokkos::create_mirror_view(send_buffer);
    h_recv_buffer = Kokkos::create_mirror_view(recv_buffer);
}

void HaloExchange::start(const State & U, const Kokkos::DefaultExecutionSpace & exec) {
    if (!active()) return;
    // States of different widths share the buffers, which grow to the widest: no allocation once it was exchanged
    const uint32_t stride = N_CONSERVATIVE + U.n_species();
    if (stride > n_values) allocate_buffers(stride);
    const uint32_t n_species = U.n_species();
    Kokkos::View<uint32_t *> s_cells = send_cells;
    Kokkos::View<rtype *> s_buf = send_buffer;
    StateView flow = U.flow;
    SpeciesView species = U.species;
    gated::parallel_for("halo_pack", Kokkos::RangePolicy<>(exec, 0, s_cells.extent(0)), KOKKOS_LAMBDA(const uint32_t k) {
        const uint32_t c = s_cells(k);
        FOR_I_CONSERVATIVE s_buf(k * stride + i) = flow(c, i);
        for (uint32_t j = 0; j < n_species; j++) s_buf(k * stride + N_CONSERVATIVE + j) = species(c, j);
    });
    post(stride, exec);
}

void HaloExchange::finish(const State & U, const Kokkos::DefaultExecutionSpace & exec) {
    if (!active()) return;
    wait(exec);
    const uint32_t n_species = U.n_species();
    const uint32_t stride = N_CONSERVATIVE + n_species;
    Kokkos::View<uint32_t *> r_cells = recv_cells;
    Kokkos::View<rtype *> r_buf = recv_buffer;
    StateView flow = U.flow;
    SpeciesView species = U.species;
    gated::parallel_for("halo_unpack", Kokkos::RangePolicy<>(exec, 0, r_cells.extent(0)), KOKKOS_LAMBDA(const uint32_t k) {
        const uint32_t c = r_cells(k);
        FOR_I_CONSERVATIVE flow(c, i) = r_buf(k * stride + i);
        for (uint32_t j = 0; j < n_species; j++) species(c, j) = r_buf(k * stride + N_CONSERVATIVE + j);
    });
}

void HaloExchange::exchange(const Kokkos::View<rtype **> & values, const Kokkos::DefaultExecutionSpace & exec) {
    if (!active()) return;
    const uint32_t stride = static_cast<uint32_t>(values.extent(1));
    if (stride > n_values) allocate_buffers(stride);
    Kokkos::View<uint32_t *> s_cells = send_cells, r_cells = recv_cells;
    Kokkos::View<rtype *> s_buf = send_buffer, r_buf = recv_buffer;
    gated::parallel_for("halo_pack_rows", Kokkos::RangePolicy<>(exec, 0, s_cells.extent(0)), KOKKOS_LAMBDA(const uint32_t k) {
        for (uint32_t i = 0; i < stride; i++) s_buf(k * stride + i) = values(s_cells(k), i);
    });
    post(stride, exec);
    wait(exec);
    gated::parallel_for("halo_unpack_rows", Kokkos::RangePolicy<>(exec, 0, r_cells.extent(0)), KOKKOS_LAMBDA(const uint32_t k) {
        for (uint32_t i = 0; i < stride; i++) values(r_cells(k), i) = r_buf(k * stride + i);
    });
}

void HaloExchange::post(const uint32_t stride, const Kokkos::DefaultExecutionSpace & exec) {
#ifdef Mallard_HAS_MPI
    rtype * const s_buf = send_buffer.data();
#ifdef Mallard_HAS_NCCL
    if (nccl) {
        const ncclDataType_t type = sizeof(rtype) == sizeof(double) ? ncclDouble : ncclFloat;
        const cudaStream_t stream = exec.cuda_stream();
        ncclComm_t c = comm::nccl();
        ncclGroupStart();
        for (size_t n = 0; n < ranks.size(); n++) {
            ncclRecv(recv_buffer.data() + size_t(recv_offsets[n]) * stride,
                     size_t(recv_offsets[n + 1] - recv_offsets[n]) * stride, type, ranks[n], c, stream);
            ncclSend(s_buf + size_t(send_offsets[n]) * stride, size_t(send_offsets[n + 1] - send_offsets[n]) * stride,
                     type, ranks[n], c, stream);
        }
        if (ncclGroupEnd() != ncclSuccess) throw std::runtime_error("HaloExchange: NCCL exchange failed");
        return;
    }
#endif
    const comm::HostStaged staged;
    exec.fence("halo_pack");
    rtype * send_ptr = s_buf;
    rtype * recv_ptr = recv_buffer.data();
    if constexpr (stage_through_host) {
        Kokkos::deep_copy(h_send_buffer, send_buffer);
        send_ptr = h_send_buffer.data();
        recv_ptr = h_recv_buffer.data();
    }
    const MPI_Datatype type = sizeof(rtype) == sizeof(double) ? MPI_DOUBLE : MPI_FLOAT;
    requests.clear();
    for (size_t n = 0; n < ranks.size(); n++) {
        comm::irecv(recv_ptr + size_t(recv_offsets[n]) * stride, uint64_t(recv_offsets[n + 1] - recv_offsets[n]) * stride,
                    type, ranks[n], 0, comm::communicator(), requests);
    }
    for (size_t n = 0; n < ranks.size(); n++) {
        comm::isend(send_ptr + size_t(send_offsets[n]) * stride, uint64_t(send_offsets[n + 1] - send_offsets[n]) * stride,
                    type, ranks[n], 0, comm::communicator(), requests);
    }
#else
    (void)stride;
    (void)exec;
    throw std::logic_error("HaloExchange: neighbors without MPI");
#endif
}

void HaloExchange::wait(const Kokkos::DefaultExecutionSpace & exec) {
#ifdef Mallard_HAS_MPI
    const comm::HostStaged staged;
    if (!nccl && MPI_Waitall(static_cast<int>(requests.size()), requests.data(), MPI_STATUSES_IGNORE) != MPI_SUCCESS) {
        throw std::runtime_error("HaloExchange: MPI_Waitall failed");
    }
    if (stage_through_host && !nccl) Kokkos::deep_copy(exec, recv_buffer, h_recv_buffer);
#else
    (void)exec;
    throw std::logic_error("HaloExchange: neighbors without MPI");
#endif
}
