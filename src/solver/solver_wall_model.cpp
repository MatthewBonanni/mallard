/**
 * @file solver_wall_model.cpp
 * @brief Wall-modeled LES in the solver (docs/design/wall_model.md).
 * @version 0.1
 * @date 2026-10-15
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include "solver.h"
#include "gated.h"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include "input.h"

void Solver::init_wall_model(const std::vector<int32_t> & face_bc, const std::vector<BoundaryCondition> & bcs) {
    wall_model_on = std::any_of(bcs.begin(), bcs.end(), [](const BoundaryCondition & bc) { return bc.modeled; });
    if (!wall_model_on) {
        wall_model = WallModelData();
        wall_model_points = WallModelPoints();
        return;
    }
    if (!is_viscous()) throw InputError("boundaries.wall_model needs [physics] type = \"navier_stokes\".");
    if (axisymmetric) throw InputError("boundaries.wall_model: axisymmetric runs are not supported.");
    wall_model_specs.resize(bcs.size());
    wall_model = make_wall_model_data(*mesh, face_bc, bcs, wall_model_specs,
                                      is_distributed() ? distribution.layer : std::vector<uint8_t>(), halo_layers,
                                      wall_model_points);
    wall_model_forcing = std::any_of(wall_model_specs.begin(), wall_model_specs.end(), [](const WallModelSpec & spec) {
        return spec.parameters.type == WallModelType::NON_EQUILIBRIUM;
    });
    if (wall_model_forcing && is_mixture()) {
        throw InputError("boundaries.wall_model: model \"non_equilibrium\" is not available with gas mixtures yet; use "
                         "\"equilibrium\" or \"gfm\".");
    }
    if (wall_model_forcing && frame.on) {
        throw InputError("boundaries.wall_model: model \"non_equilibrium\" is not available in a rotating [frame] "
                         "yet; use \"equilibrium\" or \"gfm\".");
    }
    wall_model_work = Kokkos::View<double **, Kokkos::LayoutRight>();
    if (is_mixture() && !mixture.tabulated()) {
        wall_model_work = Kokkos::View<double **, Kokkos::LayoutRight>("wall_model_work", wall_model.faces.extent(0),
                                                                       mixture.n_species);
    }
}

WallModelFunctor Solver::wall_model_functor() const {
    WallModelFunctor functor;
    functor.wm = wall_model;
    functor.normals = mesh->face_normals;
    functor.face_area = mesh->face_area;
    functor.W = W_cells;
    functor.gradients = viscous_gradients;
    functor.boundaries = boundary_data;
    functor.gas = wall_model::Gas{physics};
    if (is_mixture()) {
        functor.mixture = mixture;
        functor.scalars = cell_scalars;
        functor.values = transport_values;
        functor.mixture_gradients = transport_gradients;
        functor.work = wall_model_work;
    }
    if (wall_model_forcing) {
        if (has_gravity) FOR_I_DIM functor.gravity[i] = static_cast<double>(gravity[i]);
        if (hold_mass_flow) {
            functor.mass_flow = mass_flow_totals;
            FOR_I_DIM functor.mass_flow_direction[i] = static_cast<double>(mass_flow_direction[i]);
        }
    }
    return functor;
}

void Solver::init_wall_model_polynomials() {
    wall_model_evaluation = {};
    wall_model.point_row = {};
    wall_model.point_W = {};
    // Gas mixtures sample T with their composition from the transport variables' gradients
    if (!wall_model_on || !polynomial_viscous || is_mixture()) return;
    const auto & teno = dynamic_cast<const TENO &>(*face_reconstruction);
    const uint32_t n_owned = mesh->n_owned();
    const auto cells = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), wall_model.cells);
    const auto offsets = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), wall_model.offsets);
    // A wall fit asks for the wall's no-slip state, which the outer flow over a modeled wall does not have
    std::vector<int32_t> fit_of(n_owned, -1);
    if (teno.wall_fits.n_fits() > 0) {
        const auto fit_cells = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), teno.wall_fits.cells);
        const auto fit_bc = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), teno.wall_fits.bc);
        const auto bcs = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), boundary_data.bcs);
        for (uint32_t k = 0; k < fit_cells.extent(0); k++) {
            if (fit_cells(k) < n_owned && !bcs(static_cast<size_t>(fit_bc(k))).modeled) {
                fit_of[fit_cells(k)] = static_cast<int32_t>(k);
            }
        }
    }
    // Points in owned cells are evaluated here; the others by the owners of their cells, which this rank asks
    std::vector<uint32_t> e_cells;
    std::vector<std::array<rtype, N_DIM>> e_offsets;
    std::vector<int32_t> row(2 * cells.extent(0), -1);
    std::unordered_map<uint32_t, size_t> neighbor_of;
    for (size_t n = 0; n < distribution.neighbors.size(); n++) {
        for (const uint32_t c : distribution.recv_cells[n]) neighbor_of.emplace(c, n);
    }
    const size_t n_ranks = static_cast<size_t>(comm::size());
    std::vector<std::vector<uint64_t>> asked_cells(n_ranks);
    std::vector<std::vector<double>> asked_offsets(n_ranks);
    std::vector<std::vector<size_t>> asked_rows(distribution.neighbors.size());
    for (uint32_t k = 0; k < cells.extent(0); k++) {
        for (uint8_t s = 0; s < 2; s++) {
            const int32_t c = cells(k, s);
            if (c < 0) continue;
            if (static_cast<uint32_t>(c) < n_owned) {
                row[2 * k + s] = static_cast<int32_t>(e_cells.size());
                e_cells.push_back(static_cast<uint32_t>(c));
                std::array<rtype, N_DIM> r;
                FOR_I_DIM r[i] = offsets(k, s, i);
                e_offsets.push_back(r);
                continue;
            }
            const auto it = neighbor_of.find(static_cast<uint32_t>(c));
            if (it == neighbor_of.end()) throw std::logic_error("init_wall_model_polynomials: a point in an unreceived cell");
            const size_t rank = static_cast<size_t>(distribution.neighbors[it->second]);
            asked_cells[rank].push_back(mesh->h_global_cell(static_cast<uint32_t>(c)));
            FOR_I_DIM asked_offsets[rank].push_back(static_cast<double>(offsets(k, s, i)));
            asked_rows[it->second].push_back(2 * k + s);
        }
    }
    const auto ask_cells = is_distributed() ? comm::alltoallv(asked_cells) : asked_cells;
    const auto ask_offsets = is_distributed() ? comm::alltoallv(asked_offsets) : asked_offsets;
    std::unordered_map<uint64_t, uint32_t> owned_of;
    for (uint32_t c = 0; c < n_owned; c++) owned_of.emplace(mesh->h_global_cell(c), c);
    FacePlan plan;
    std::vector<std::vector<size_t>> recv_rows;
    for (size_t n = 0; n < distribution.neighbors.size(); n++) {
        const size_t rank = static_cast<size_t>(distribution.neighbors[n]);
        const auto & keys = ask_cells[rank];
        if (keys.empty() && asked_rows[n].empty()) continue;
        std::vector<uint32_t> sent;
        for (size_t j = 0; j < keys.size(); j++) {
            const auto it = owned_of.find(keys[j]);
            if (it == owned_of.end()) throw std::logic_error("init_wall_model_polynomials: a point in a cell not owned here");
            sent.push_back(static_cast<uint32_t>(e_cells.size()));
            e_cells.push_back(it->second);
            std::array<rtype, N_DIM> r;
            FOR_I_DIM r[i] = static_cast<rtype>(ask_offsets[rank][N_DIM * j + i]);
            e_offsets.push_back(r);
        }
        plan.neighbors.push_back(static_cast<int>(rank));
        plan.send_sides.emplace_back(sent.size(), uint8_t(0));
        plan.send_faces.push_back(std::move(sent));
        plan.recv_sides.emplace_back(asked_rows[n].size(), uint8_t(0));
        recv_rows.push_back(asked_rows[n]);
    }
    // The received values follow the evaluated ones
    const uint32_t n_evaluated = static_cast<uint32_t>(e_cells.size());
    uint32_t n_received = 0;
    for (const auto & rows : recv_rows) {
        plan.recv_faces.emplace_back();
        for (const size_t k : rows) {
            plan.recv_faces.back().push_back(n_evaluated + n_received);
            row[k] = static_cast<int32_t>(n_evaluated + n_received++);
        }
    }

    auto & e = wall_model_evaluation;
    e.cells = Kokkos::View<uint32_t *>("wall_model_point_cells", n_evaluated);
    e.offsets = Kokkos::View<rtype *[N_DIM]>("wall_model_point_offsets", n_evaluated);
    e.fits = Kokkos::View<int32_t *>("wall_model_point_fits", n_evaluated);
    e.W = Kokkos::View<rtype *[N_CONSERVATIVE]>("wall_model_point_W", n_evaluated);
    auto h_cells = Kokkos::create_mirror_view(e.cells);
    auto h_offsets = Kokkos::create_mirror_view(e.offsets);
    auto h_fits = Kokkos::create_mirror_view(e.fits);
    for (uint32_t j = 0; j < n_evaluated; j++) {
        h_cells(j) = e_cells[j];
        FOR_I_DIM h_offsets(j, i) = e_offsets[j][i];
        h_fits(j) = fit_of[e_cells[j]];
    }
    Kokkos::deep_copy(e.cells, h_cells);
    Kokkos::deep_copy(e.offsets, h_offsets);
    Kokkos::deep_copy(e.fits, h_fits);
    e.exchange = FaceExchange(plan, 1, halo.uses_nccl(), 3);
    e.on = true;
    wall_model.point_W =
        Kokkos::View<rtype **[2][N_CONSERVATIVE]>("wall_model_point_values", n_evaluated + n_received, 1);
    wall_model.point_row = Kokkos::View<int32_t *[2]>("wall_model_point_rows", cells.extent(0));
    auto h_row = Kokkos::create_mirror_view(wall_model.point_row);
    for (uint32_t k = 0; k < cells.extent(0); k++) {
        for (uint8_t s = 0; s < 2; s++) h_row(k, s) = row[2 * k + s];
    }
    Kokkos::deep_copy(wall_model.point_row, h_row);
}

void Solver::evaluate_wall_model_points() {
    const auto & e = wall_model_evaluation;
    const Kokkos::View<rtype *[N_CONSERVATIVE]> W = W_cells, out = e.W;
    const Kokkos::View<rtype *[N_CONSERVATIVE][N_DIM]> G = viscous_gradients;
    const Kokkos::View<uint32_t *> cells = e.cells;
    const Kokkos::View<rtype *[N_DIM]> offsets = e.offsets;
    // Troubled cells and inadmissible polynomial values keep least squares
    gated::parallel_for("wall_model_points_linear", cells.extent(0), KOKKOS_LAMBDA(const uint32_t j) {
        rtype r[N_DIM];
        FOR_I_DIM r[i] = offsets(j, i);
        double q[N_CONSERVATIVE];
        WallModelFunctor::linear(W, G, static_cast<int32_t>(cells(j)), r, q);
        FOR_I_CONSERVATIVE out(j, i) = static_cast<rtype>(q[i]);
    });
    dynamic_cast<TENO &>(*face_reconstruction).fitted_point_values(W_cells, cells, offsets, e.fits, out);
    const Kokkos::View<rtype **[2][N_CONSERVATIVE]> values = wall_model.point_W;
    gated::parallel_for("wall_model_points_copy", cells.extent(0), KOKKOS_LAMBDA(const uint32_t j) {
        FOR_I_CONSERVATIVE values(j, 0, 0, i) = out(j, i);
    });
    wall_model_evaluation.exchange.start(Kokkos::DefaultExecutionSpace(), values);
    wall_model_evaluation.exchange.finish(Kokkos::DefaultExecutionSpace(), values);
}

void Solver::update_wall_model() {
    if (wall_model_evaluation.on) evaluate_wall_model_points();
    gated::parallel_for("wall_model", wall_model.faces.extent(0), wall_model_functor());
}
