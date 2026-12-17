/**
 * @file conjugate.cpp
 * @brief Conjugate heat transfer.
 * @version 0.1
 * @date 2026-12-06
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include "conjugate.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <map>
#include <stdexcept>

#include "comm.h"
#include "curved.h"
#include "distributed_mesh.h"
#include "gated.h"
#include "log.h"
#include "mesh.h"
#include "partition.h"
#include "zone_split.h"

namespace {

constexpr size_t KEY = 12;  // up to 4 nodes of 3 coordinates
using FaceKey = std::array<double, KEY>;

/** @brief A face's node coordinates, sorted node by node: the same on both sides of the interface, any numbering. */
FaceKey face_key(const Mesh & mesh, const uint32_t f) {
    std::vector<std::array<double, 3>> nodes;
    for (uint32_t k = mesh.h_offsets_nodes_of_face(f); k < mesh.h_offsets_nodes_of_face(f + 1); k++) {
        std::array<double, 3> x = {0.0, 0.0, 0.0};
        FOR_I_DIM x[i] = static_cast<double>(mesh.h_node_coords(mesh.h_nodes_of_face(k), i));
        nodes.push_back(x);
    }
    std::sort(nodes.begin(), nodes.end());
    FaceKey key;
    key.fill(0.0);
    for (size_t n = 0; n < nodes.size() && n < 4; n++) {
        for (size_t d = 0; d < 3; d++) key[3 * n + d] = nodes[n][d];
    }
    return key;
}

uint64_t hash_of(const FaceKey & key) {
    uint64_t h = 1469598103934665603ull;
    for (const double v : key) {
        uint64_t bits = 0;
        const double x = v == 0.0 ? 0.0 : v;  // -0 and 0 alike
        std::memcpy(&bits, &x, sizeof(bits));
        h = (h ^ bits) * 1099511628211ull;
    }
    return h;
}

/** @brief Faces of the interface zone of a mesh: all, or those of owned cells. */
std::vector<uint32_t> interface_faces(const Mesh & mesh, const bool owned_only) {
    std::vector<uint32_t> out;
    for (const FaceZone & zone : mesh.h_face_zones()) {
        if (zone.get_name() != SOLID_INTERFACE_ZONE) continue;
        for (uint32_t k = 0; k < zone.n_faces(); k++) {
            const uint32_t f = zone.h_faces(k);
            if (!owned_only || static_cast<uint32_t>(mesh.h_cells_of_face(f, 0)) < mesh.n_owned()) out.push_back(f);
        }
    }
    return out;
}

template <typename T>
Kokkos::View<T *> device_copy(const std::string & label, const std::vector<T> & values) {
    Kokkos::View<T *> v(label, values.size());
    auto h = Kokkos::create_mirror_view(v);
    for (size_t i = 0; i < values.size(); i++) h(i) = values[i];
    Kokkos::deep_copy(v, h);
    return v;
}

std::string at_text(const Mesh & mesh, const uint32_t f) {
    std::string at;
    FOR_I_DIM at += (i ? ", " : "(") + logging::real(double(mesh.h_face_coords(f, i)));
    return at + ")";
}

} // namespace

ConjugateHeatTransfer::ConjugateHeatTransfer(SolidSetup setup_) : setup(std::move(setup_)) {}

MeshBlock ConjugateHeatTransfer::flow_block(const MeshBlock & block, const bool whole) const {
    std::vector<uint8_t> solid(block.cell_zone_names.size(), 0);
    for (const SolidZone & z : setup.zones) {
        const auto it = std::find(block.cell_zone_names.begin(), block.cell_zone_names.end(), z.zone);
        if (it != block.cell_zone_names.end()) solid[static_cast<size_t>(it - block.cell_zone_names.begin())] = 1;
    }
    if (std::find(solid.begin(), solid.end(), 1) == solid.end()) return block;
    return split_block(block, solid, whole).fluid;
}

MeshBlock ConjugateHeatTransfer::split(const MeshBlock & block, const bool distributed_, const bool nccl,
                                       const Input & input) {
    distributed = distributed_;
    if (block.cell_zone_names.empty()) {
        throw InputError({.key = "solids",
                          .message = "the mesh has no cell zones, so no cells can be solid",
                          .fix = "Use a mesh file whose cells carry zones (Gmsh physical groups of cells, "
                                 "Fluent cell zones, CGNS families or OpenFOAM cellZones)",
                          .docs = "docs/guide/conjugate_heat_transfer.md"});
    }
    std::vector<uint8_t> solid(block.cell_zone_names.size(), 0);
    for (const SolidZone & z : setup.zones) {
        const auto it = std::find(block.cell_zone_names.begin(), block.cell_zone_names.end(), z.zone);
        if (it == block.cell_zone_names.end()) {
            throw InputError({.key = "solids[zone = \"" + z.zone + "\"].zone",
                              .message = "the mesh has no cell zone \"" + z.zone + "\"",
                              .valid = block.cell_zone_names,
                              .docs = "docs/guide/conjugate_heat_transfer.md"});
        }
        solid[static_cast<size_t>(it - block.cell_zone_names.begin())] = 1;
    }
    SplitBlocks blocks = split_block(block, solid, !distributed);
    if (comm::allreduce(uint64_t(blocks.fluid.n_cells()), comm::Op::SUM) == 0) {
        throw InputError({.key = "solids",
                          .message = "every cell is solid, so the flow has no cells",
                          .fix = "Leave at least one cell zone out of [[solids]]",
                          .docs = "docs/guide/conjugate_heat_transfer.md"});
    }
    curved::Surfaces surfaces;
    if (distributed) {
        DistributedMesh setup_mesh(std::move(blocks.solid));
        setup_mesh.distribute(partition_hilbert(setup_mesh, comm::size()));
        surfaces = curved::surfaces_of_block(setup_mesh.mesh_block(), input);
        mesh = std::move(setup_mesh).build_local_mesh(1, distribution);
    } else {
        surfaces = curved::surfaces_of_block(blocks.solid, input);
        mesh = std::make_shared<Mesh>();
        mesh->init_from_block(std::move(blocks.solid));
    }
    mesh->apply_curved(surfaces);
    if (distributed && mesh->curved_geometry) {
        // A halo cell may lack the curved face that curves it: halo cells take their owners' centroids and volumes
        Kokkos::View<rtype **> geometry("solid_halo_geometry", mesh->n_cells, N_DIM + 1);
        auto h = Kokkos::create_mirror_view(geometry);
        for (uint32_t c = 0; c < mesh->n_owned(); c++) {
            FOR_I_DIM h(c, i) = mesh->h_cell_coords(c, i);
            h(c, N_DIM) = mesh->h_cell_volume(c);
        }
        Kokkos::deep_copy(geometry, h);
        HaloExchange(distribution, nccl).exchange(geometry);
        Kokkos::deep_copy(h, geometry);
        for (uint32_t c = mesh->n_owned(); c < mesh->n_cells; c++) {
            FOR_I_DIM mesh->h_cell_coords(c, i) = h(c, i);
            mesh->h_cell_volume(c) = h(c, N_DIM);
        }
    }
    mesh->copy_host_to_device();

    std::vector<uint32_t> cell_material(mesh->n_cells, 0);
    Kokkos::View<rtype *> T0("solid_T0", mesh->n_cells);
    auto h_T0 = Kokkos::create_mirror_view(T0);
    for (uint32_t c = 0; c < mesh->n_cells; c++) {
        cell_material[c] = static_cast<uint32_t>(setup.zone_index(mesh->cell_zone_names[mesh->h_cell_zone[c]]));
        h_T0(c) = static_cast<rtype>(setup.zones[cell_material[c]].initial_temperature);
    }
    Kokkos::deep_copy(T0, h_T0);
    // Every condition names a zone of the solids
    for (const SolidBoundary & b : setup.boundaries) {
        const FaceZone * zone = mesh->get_face_zone(b.zone);
        const uint64_t n = comm::allreduce(uint64_t(zone ? zone->n_faces() : 0), comm::Op::SUM);
        if (n == 0) {
            throw InputError({.key = "solid_boundaries[name = \"" + b.zone + "\"].name",
                              .message = "the solids have no boundary zone \"" + b.zone + "\"",
                              .fix = "Name a boundary zone on the solids' outer faces",
                              .docs = "docs/guide/conjugate_heat_transfer.md"});
        }
    }
    try {
        // One entry per zone: its material with its heat source
        std::vector<SolidMaterial> zone_materials;
        for (const SolidZone & z : setup.zones) {
            zone_materials.push_back(setup.materials[z.material]);
            zone_materials.back().heat_source = z.heat_source;
        }
        conduction = std::make_unique<SolidConduction>(mesh, distribution, nccl, zone_materials, cell_material,
                                                       setup.boundaries, setup.settings);
    } catch (const std::invalid_argument & e) {
        throw InputError({.key = "solid_boundaries", .message = e.what(),
                          .fix = "Add a [[solid_boundaries]] entry for each outer zone of the solids",
                          .docs = "docs/guide/conjugate_heat_transfer.md"});
    }
    conduction->set_temperature(T0);
    h_temperature = Kokkos::create_mirror(conduction->temperature);
    h_fields = {Data("T", h_temperature)};
    return std::move(blocks.fluid);
}

void ConjugateHeatTransfer::pair(const Mesh & fluid, const bool distributed_) {
    distributed = distributed_;
    const std::vector<uint32_t> rows = interface_faces(fluid, false);
    const std::vector<uint32_t> s_faces = interface_faces(*mesh, true);
    std::vector<uint8_t> owned(rows.size());
    for (size_t r = 0; r < rows.size(); r++) {
        owned[r] = static_cast<uint32_t>(fluid.h_cells_of_face(rows[r], 0)) < fluid.n_owned();
    }
    fluid_faces = device_copy("cht_fluid_faces", rows);
    fluid_owned = device_copy("cht_fluid_owned", owned);
    std::vector<uint32_t> of_owned, of_halo;
    for (uint32_t r = 0; r < rows.size(); r++) (owned[r] ? of_owned : of_halo).push_back(r);
    owned_rows = device_copy("cht_owned_rows", of_owned);
    halo_rows = device_copy("cht_halo_rows", of_halo);
    solid_values = Kokkos::View<rtype *[2]>("cht_solid_values", rows.size());
    heat_flow = Kokkos::View<rtype *>("cht_heat_flow", rows.size());
    solid_faces = device_copy("cht_solid_faces", s_faces);
    solid_face_values = Kokkos::View<rtype *[2]>("cht_solid_face_values", s_faces.size());
    std::string unpaired;
    if (!distributed) {
        std::map<FaceKey, uint32_t> solid_of;
        for (uint32_t k = 0; k < s_faces.size(); k++) solid_of[face_key(*mesh, s_faces[k])] = k;
        std::vector<uint32_t> of_row(rows.size()), row_of(s_faces.size(), 0);
        std::vector<uint8_t> taken(s_faces.size(), 0);
        for (uint32_t r = 0; r < rows.size(); r++) {
            const auto it = solid_of.find(face_key(fluid, rows[r]));
            if (it == solid_of.end()) {
                if (unpaired.empty()) unpaired = at_text(fluid, rows[r]);
                continue;
            }
            of_row[r] = it->second;
            row_of[it->second] = r;
            taken[it->second] = 1;
        }
        for (uint32_t k = 0; k < s_faces.size() && unpaired.empty(); k++) {
            if (!taken[k]) unpaired = at_text(*mesh, s_faces[k]);
        }
        solid_face_of_row = device_copy("cht_solid_face_of_row", of_row);
        row_of_solid_face = device_copy("cht_row_of_solid_face", row_of);
    } else {
        // Each face's key goes to the rank it hashes to, as [key, side, rank, index]; the solid's answer each
        // flow face of its key with its own rank and index
        constexpr size_t WIDTH = KEY + 3;
        const size_t p = static_cast<size_t>(comm::size());
        const double me = static_cast<double>(comm::rank());
        std::vector<std::vector<double>> send(p);
        const auto post = [&](const FaceKey & key, const double side, const uint32_t index) {
            auto & out = send[hash_of(key) % p];
            out.insert(out.end(), key.begin(), key.end());
            out.insert(out.end(), {side, me, static_cast<double>(index)});
        };
        for (uint32_t k = 0; k < s_faces.size(); k++) post(face_key(*mesh, s_faces[k]), 0.0, k);
        for (uint32_t r = 0; r < rows.size(); r++) post(face_key(fluid, rows[r]), owned[r] ? 1.0 : 2.0, r);
        const comm::Received<double> got = comm::exchange(std::move(send));
        std::map<FaceKey, std::array<double, 2>> solid_of;
        const size_t n = got.data.size() / WIDTH;
        const auto key_at = [&](const size_t i) {
            FaceKey key;
            std::copy(got.data.begin() + static_cast<std::ptrdiff_t>(i * WIDTH),
                      got.data.begin() + static_cast<std::ptrdiff_t>(i * WIDTH + KEY), key.begin());
            return key;
        };
        for (size_t i = 0; i < n; i++) {
            if (got.data[i * WIDTH + KEY] == 0.0) solid_of[key_at(i)] = {got.data[i * WIDTH + KEY + 1], got.data[i * WIDTH + KEY + 2]};
        }
        // Answers, as [kind, index on the receiver, other rank, other index, owned]: kind 0 to a solid face,
        // 1 to a flow face, 2 to a flow face without a partner
        constexpr size_t ANSWER = 5;
        std::vector<std::vector<double>> answer(p);
        for (size_t i = 0; i < n; i++) {
            const double side = got.data[i * WIDTH + KEY];
            if (side == 0.0) continue;
            const double rank = got.data[i * WIDTH + KEY + 1], row = got.data[i * WIDTH + KEY + 2];
            auto & to_flow = answer[static_cast<size_t>(rank)];
            const auto it = solid_of.find(key_at(i));
            if (it == solid_of.end()) {
                to_flow.insert(to_flow.end(), {2.0, row, -1.0, -1.0, 0.0});
                continue;
            }
            const auto [s_rank, s_index] = it->second;
            const double is_owned = side == 1.0 ? 1.0 : 0.0;
            to_flow.insert(to_flow.end(), {1.0, row, s_rank, s_index, is_owned});
            auto & to_solid = answer[static_cast<size_t>(s_rank)];
            to_solid.insert(to_solid.end(), {0.0, s_index, rank, row, is_owned});
        }
        const comm::Received<double> told = comm::exchange(std::move(answer));
        values_to.assign(p, {});
        flows_to.assign(p, {});
        std::vector<uint8_t> has_owner(s_faces.size(), 0);
        for (size_t i = 0; i + ANSWER <= told.data.size(); i += ANSWER) {
            const double kind = told.data[i];
            const uint32_t index = static_cast<uint32_t>(told.data[i + 1]);
            const size_t other_rank = static_cast<size_t>(told.data[i + 2]);
            const uint32_t other = static_cast<uint32_t>(told.data[i + 3]);
            const bool is_owned = told.data[i + 4] != 0.0;
            if (kind == 2.0) {
                if (unpaired.empty()) unpaired = at_text(fluid, rows[index]);
            } else if (kind == 1.0) {
                if (is_owned) flows_to[other_rank].push_back({index, other});
            } else {
                values_to[other_rank].push_back({index, other});
                if (is_owned) has_owner[index] = 1;
            }
        }
        for (uint32_t k = 0; k < s_faces.size() && unpaired.empty(); k++) {
            if (!has_owner[k]) unpaired = at_text(*mesh, s_faces[k]);
        }
    }
    if (const std::string at = comm::first_error(unpaired); !at.empty()) {
        throw InputError({.key = "solids",
                          .message = "the face at " + at + " lies between the flow and no solid, or a solid and no "
                                     "flow: it is in no boundary zone of the mesh",
                          .fix = "Put every boundary face of the mesh file in a boundary zone",
                          .docs = "docs/guide/conjugate_heat_transfer.md"});
    }
    send_solid_values();
}

void ConjugateHeatTransfer::send_solid_values() {
    conduction->face_values(solid_faces, solid_face_values);
    if (!distributed) {
        const auto of_row = solid_face_of_row;
        const auto from = solid_face_values;
        const auto to = solid_values;
        gated::parallel_for("cht_solid_values", to.extent(0), KOKKOS_LAMBDA(const uint32_t r) {
            to(r, 0) = from(of_row(r), 0);
            to(r, 1) = from(of_row(r), 1);
        });
        return;
    }
    const auto h_from = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), solid_face_values);
    std::vector<std::vector<double>> send(values_to.size());
    for (size_t q = 0; q < values_to.size(); q++) {
        for (const auto & [k, row] : values_to[q]) {
            send[q].insert(send[q].end(), {static_cast<double>(row), double(h_from(k, 0)), double(h_from(k, 1))});
        }
    }
    const comm::Received<double> got = comm::exchange(std::move(send));
    auto h_to = Kokkos::create_mirror_view(solid_values);
    for (size_t i = 0; i + 2 < got.data.size(); i += 3) {
        const size_t r = static_cast<size_t>(got.data[i]);
        h_to(r, 0) = static_cast<rtype>(got.data[i + 1]);
        h_to(r, 1) = static_cast<rtype>(got.data[i + 2]);
    }
    Kokkos::deep_copy(solid_values, h_to);
}

void ConjugateHeatTransfer::send_heat_flows() {
    const auto q = conduction->face_heat_flow;
    if (!distributed) {
        const auto row_of = row_of_solid_face;
        const auto faces = solid_faces;
        const auto flow = heat_flow;
        gated::parallel_for("cht_heat_flows", faces.extent(0), KOKKOS_LAMBDA(const uint32_t k) {
            q(faces(k)) = flow(row_of(k));
        });
        return;
    }
    const auto h_flow = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), heat_flow);
    std::vector<std::vector<double>> send(flows_to.size());
    for (size_t p = 0; p < flows_to.size(); p++) {
        for (const auto & [row, k] : flows_to[p]) send[p].insert(send[p].end(), {static_cast<double>(k), double(h_flow(row))});
    }
    const comm::Received<double> got = comm::exchange(std::move(send));
    auto h_q = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), q);
    const auto h_faces = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), solid_faces);
    for (size_t i = 0; i + 1 < got.data.size(); i += 2) {
        h_q(h_faces(static_cast<size_t>(got.data[i]))) = static_cast<rtype>(got.data[i + 1]);
    }
    Kokkos::deep_copy(q, h_q);
}

void ConjugateHeatTransfer::set_wall_temperatures(const Kokkos::DefaultExecutionSpace & exec, const StateView & U,
                                                  const Euler & physics, const Mesh & fluid,
                                                  const BoundaryData & boundaries, const bool halo_cells) const {
    const auto rows = halo_cells ? halo_rows : owned_rows;
    const auto faces = fluid_faces;
    const auto values = solid_values;
    const auto cells_of_face = fluid.cells_of_face;
    const auto normals = fluid.face_normals;
    const auto area = fluid.face_area;
    const auto xf = fluid.face_coords;
    const auto xc = fluid.cell_coords;
    const auto face_bc = boundaries.face_bc;
    const auto bcs = boundaries.bcs;
    const Euler gas = physics;
    gated::parallel_for("cht_wall_temperature", Kokkos::RangePolicy<>(exec, 0, rows.extent(0)),
                        KOKKOS_LAMBDA(const uint32_t k) {
        const uint32_t r = rows(k);
        const uint32_t f = faces(r);
        const int32_t c = cells_of_face(f, 0);
        const rtype rho = U(c, 0);
        rtype kinetic = 0.0_r;
        FOR_I_DIM kinetic += U(c, 1 + i) * U(c, 1 + i);
        const rtype T = gas.get_temperature_from_energy((U(c, N_DIM + 1) - 0.5_r * kinetic / rho) / rho);
        rtype d = 0.0_r;
        FOR_I_DIM d += (xf(f, i) - xc(c, i)) * normals(f, i) / area(f);
        // The flow's wall flux takes k at the wall temperature: a few fixed-point passes
        const rtype k_s = values(r, 1);
        rtype T_w = T;
        for (int pass = 0; pass < 3; pass++) {
            const rtype k_f = gas.conductivity(gas.viscosity(T_w)) / d;
            T_w = (k_f * T + k_s * values(r, 0)) / (k_f + k_s);
        }
        bcs(face_bc(f)).data[0] = T_w;
    });
}

void ConjugateHeatTransfer::begin_step() {
    stage = 0;
    counting = true;
    gated::fill(heat_flow, 0.0_r);
}

void ConjugateHeatTransfer::accumulate(const Kokkos::View<rtype *[N_CONSERVATIVE]> & face_flux) {
    if (!counting) return;
    if (stage >= stage_weights.size()) throw std::logic_error("ConjugateHeatTransfer: more stages than weights");
    const rtype w = static_cast<rtype>(stage_weights[stage++]);
    const auto faces = fluid_faces;
    const auto owned = fluid_owned;
    const auto flow = heat_flow;
    gated::parallel_for("cht_accumulate", faces.extent(0), KOKKOS_LAMBDA(const uint32_t r) {
        // face_flux is what enters the flow's cell
        if (owned(r)) flow(r) -= w * face_flux(faces(r), N_DIM + 1);
    });
}

void ConjugateHeatTransfer::end_step(const rtype dt) {
    counting = false;
    send_heat_flows();
    {
        // The interface heat of the step, for the run's report: the energy the flow handed to the solids
        Kokkos::View<double *[1]> terms("cht_heat_terms", heat_flow.extent(0));
        const auto flow = heat_flow;
        const auto owned = fluid_owned;
        gated::parallel_for("cht_heat_terms", flow.extent(0), KOKKOS_LAMBDA(const uint32_t r) {
            terms(r, 0) = owned(r) ? static_cast<double>(flow(r)) : 0.0;
        });
        total_interface_heat += static_cast<double>(dt) * exact_sums<1>(terms, static_cast<uint32_t>(flow.extent(0)), distributed)[0];
    }
    conduction->step(dt);
    send_solid_values();
}

void ConjugateHeatTransfer::end_step(const rtype * dt_device) {
    counting = false;
    send_heat_flows();
    conduction->step(dt_device);
    send_solid_values();
}

std::string ConjugateHeatTransfer::device_steps_unsupported() const {
    if (distributed) return "the solids' interface values are exchanged through the host";
    if (conduction->get_settings().fixed_iterations == 0) {
        return "solid conduction stops on a residual it reads on the host ([solid] iterations = N steps on the device)";
    }
    return "";
}

std::vector<std::pair<std::string, std::vector<double>>> ConjugateHeatTransfer::restart_arrays() const {
    const auto T = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), conduction->temperature);
    const auto T_old = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), conduction->temperature_old);
    const auto steps = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), conduction->steps);
    const auto grad = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), conduction->temperature_gradient());
    constexpr size_t W = 3 + N_DIM;
    std::vector<double> local;  // per owned cell: global id, T, T_old, gradient
    for (uint32_t c = 0; c < mesh->n_owned(); c++) {
        local.insert(local.end(), {static_cast<double>(mesh->h_global_cell(c)), double(T(c)), double(T_old(c))});
        FOR_I_DIM local.push_back(double(grad(c, i)));
    }
    const std::vector<double> all = distributed ? comm::allgatherv(local) : local;
    const size_t n = all.size() / W;
    std::vector<double> by_id(n), old_by_id(n), grad_by_id(n * N_DIM);
    for (size_t k = 0; k < n; k++) {
        const size_t g = static_cast<size_t>(all[W * k]);
        by_id.at(g) = all[W * k + 1];
        old_by_id.at(g) = all[W * k + 2];
        FOR_I_DIM grad_by_id.at(g * N_DIM + i) = all[W * k + 3 + i];
    }
    return {{"solid_temperature", by_id},
            {"solid_temperature_old", old_by_id},
            {"solid_temperature_gradient", grad_by_id},
            {"solid_step", {double(steps(1)), interface_heat()}}};
}

void ConjugateHeatTransfer::restore(const std::vector<double> * T, const std::vector<double> * T_old,
                                    const std::vector<double> * gradient, const std::vector<double> * steps) {
    if (!T) return;
    const uint64_t n_global = comm::allreduce(uint64_t(mesh->n_owned()), comm::Op::SUM);
    if (T->size() != n_global || !T_old || T_old->size() != n_global || !gradient ||
        gradient->size() != n_global * N_DIM) {
        throw InputError({.key = "initialize",
                          .message = "the restart file's solids have " + std::to_string(T->size()) +
                                     " cells, and this run's " + std::to_string(n_global),
                          .fix = "Restart with the mesh and [[solids]] of the run that wrote the file",
                          .docs = "docs/guide/conjugate_heat_transfer.md"});
    }
    auto h_T = Kokkos::create_mirror_view(conduction->temperature);
    auto h_old = Kokkos::create_mirror_view(conduction->temperature_old);
    for (uint32_t c = 0; c < mesh->n_cells; c++) {
        h_T(c) = static_cast<rtype>((*T)[mesh->h_global_cell(c)]);
        h_old(c) = static_cast<rtype>((*T_old)[mesh->h_global_cell(c)]);
    }
    Kokkos::deep_copy(conduction->temperature, h_T);
    Kokkos::deep_copy(conduction->temperature_old, h_old);
    conduction->temperature_changed();
    Kokkos::View<rtype *[N_DIM]> g("solid_gradient_restart", mesh->n_cells);
    auto h_g = Kokkos::create_mirror_view(g);
    for (uint32_t c = 0; c < mesh->n_cells; c++) {
        FOR_I_DIM h_g(c, i) = static_cast<rtype>((*gradient)[mesh->h_global_cell(c) * N_DIM + i]);
    }
    Kokkos::deep_copy(g, h_g);
    conduction->set_temperature_gradient(g);
    auto h_steps = Kokkos::create_mirror_view(conduction->steps);
    Kokkos::deep_copy(h_steps, conduction->steps);
    if (steps && steps->size() >= 2) {
        h_steps(1) = static_cast<rtype>((*steps)[0]);
        total_interface_heat = (*steps)[1];
    }
    Kokkos::deep_copy(conduction->steps, h_steps);
    if (fluid_faces.is_allocated()) send_solid_values();
}

void ConjugateHeatTransfer::copy_to_host() { Kokkos::deep_copy(h_temperature, conduction->temperature); }

std::vector<std::pair<std::string, std::string>> ConjugateHeatTransfer::settings() const {
    const uint64_t n_cells = comm::allreduce(uint64_t(mesh->n_owned()), comm::Op::SUM);
    std::string zones;
    for (const SolidZone & z : setup.zones) {
        zones += (zones.empty() ? "" : ", ") + z.zone + " (" + setup.materials[z.material].name + ")";
    }
    const SolidSettings & s = setup.settings;
    std::string solver = std::string(s.time_order == 2 ? "BDF2" : "backward Euler") + ", conjugate gradients ";
    solver += s.fixed_iterations ? logging::count(s.fixed_iterations, "iteration") + " a step"
                                 : "to " + logging::real(s.tolerance) + " (at most " +
                                       logging::count(s.max_iterations, "iteration") + ")";
    if (s.heat_capacity_scale != 1.0) solver += ", heat capacity scaled by " + logging::real(s.heat_capacity_scale);
    return {{"Solids", logging::count(n_cells, "cell") + ": " + zones}, {"Solid conduction", solver}};
}
