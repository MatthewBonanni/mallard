/**
 * @file solver_inflow.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Inlet target velocities: profiles, synthetic turbulence and precursor planes.
 * @version 0.1
 * @date 2026-10-05
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include "solver.h"

#include <limits>

#include <algorithm>
#include <iomanip>
#include <memory>
#include <numeric>
#include <sstream>
#include <vector>

#include "comm.h"
#include "expression.h"
#include "inflow_plane.h"
#include "statistics.h"
#include "input.h"

void Solver::init_inlets(const std::vector<Input> & input_boundaries,
                         const std::vector<std::pair<size_t, std::vector<uint32_t>>> & inlets) {
    inflows.clear();
    face_inflows.clear();
    recycling_inlets.clear();
    timed_inlets = TimedInletTargets();
    t_inflow = -1.0;
    auto h_face_char = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), boundary_data.face_char);
    auto h_target = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), boundary_data.char_target);
    bool profiled = false;
    // Without nscbc: every face of the inlet has a face state, and the generator writes into face_inflow_target
    std::vector<uint32_t> state_faces;
    for (const auto & [i_bc, all_faces] : inlets) {
        const BoundaryEntry & entry = boundary_entries[i_bc];
        if (!entry.bc.has(BoundaryCondition::FACE_STATE)) continue;
        std::vector<FacePoint> x(all_faces.size());
        std::vector<int32_t> rows(all_faces.size());
        for (size_t i = 0; i < all_faces.size(); i++) {
            x[i] = boundary_point(all_faces[i]);
            rows[i] = static_cast<int32_t>(state_faces.size());
            state_faces.push_back(all_faces[i]);
        }
        face_inflows.push_back(
            std::make_unique<SyntheticInflow>(*entry.turbulence, *entry.inlet, i_bc, *mesh, all_faces, x, rows));
        for (CheckBoundary & b : boundary_summary) {
            if (b.zone == entry.name) b.turbulence = face_inflows.back()->summary();
        }
    }
    face_inflow_target = Kokkos::View<rtype *[N_DIM]>("face_inflow_target", state_faces.size());
    face_inflow_faces = Kokkos::View<uint32_t *>("face_inflow_faces", state_faces.size());
    {
        auto h_faces = Kokkos::create_mirror_view(face_inflow_faces);
        for (size_t i = 0; i < state_faces.size(); i++) h_faces(i) = state_faces[i];
        Kokkos::deep_copy(face_inflow_faces, h_faces);
    }
    if (!face_inflows.empty()) fill_face_inflows(false);
    for (const auto & [i_bc, all_faces] : inlets) {
        if (boundary_entries[i_bc].bc.has(BoundaryCondition::FACE_STATE)) continue;
        // Faces of cells beyond Mesh::n_reconstructed have no face state, so no characteristic index
        std::vector<uint32_t> faces;
        for (uint32_t f : all_faces) {
            if (h_face_char(f) >= 0) faces.push_back(f);
        }
        const Input & bound = input_boundaries[i_bc];
        const BoundaryEntry & entry = boundary_entries[i_bc];
        const std::string & name = entry.name;
        const std::string & where = entry.where_name;
        const InletProfile & profile = *entry.inlet;
        std::vector<int32_t> chars;
        std::vector<FacePoint> x(faces.size());
        std::vector<Point> n_in(faces.size());
        for (size_t i = 0; i < faces.size(); i++) {
            chars.push_back(h_face_char(faces[i]));
            x[i] = boundary_point(faces[i]);
            for (size_t d = 0; d < N_DIM; d++) {
                n_in[i][d] = -double(mesh->h_face_normals(faces[i], d)) / double(mesh->h_face_area(faces[i]));
            }
        }
        if (bound.contains("u") && TimedInletTargets::depends_on_time(bound, where)) {
            timed_inlets.add(bound, where, chars, x, n_in);
        }
        if (!profile.uniform()) {
            for (size_t i = 0; i < faces.size(); i++) {
                const std::array<double, N_DIM> u = profile.velocity(x[i], n_in[i]);
                for (size_t d = 0; d < N_DIM; d++) h_target(chars[i], d) = static_cast<rtype>(u[d]);
            }
            profiled = true;
        }
        std::string summary;
        if (entry.recycling) {
            const RecyclingInflow::Locate locate = [&](const std::vector<std::array<double, N_DIM>> & points,
                                                       std::vector<uint8_t> & contained) {
                return locate_points(*mesh, points, &contained);
            };
            recycling_inlets.emplace_back(*entry.recycling, *mesh, faces, x, chars, locate, is_distributed());
            summary = recycling_inlets.back().summary();
        } else if (entry.turbulence) {
            inflows.push_back(std::make_unique<SyntheticInflow>(*entry.turbulence, profile, i_bc, *mesh, faces, x, chars));
            summary = inflows.back()->summary();
        } else if (entry.precursor && check_only && inflow_plane::list(entry.precursor->planes).empty()) {
            // A check before the precursor has run
            summary = "precursor planes " + entry.precursor->planes + ": none written yet, read by the run";
        } else if (entry.precursor) {
            inflows.push_back(std::make_unique<PrecursorInflow>(*entry.precursor, *mesh, faces, x, chars));
            summary = inflows.back()->summary();
        }
        for (CheckBoundary & b : boundary_summary) {
            if (b.zone == name && !summary.empty()) b.turbulence = summary;
        }
    }
    if (profiled) {
        Kokkos::deep_copy(boundary_data.char_target, h_target);
        Kokkos::deep_copy(boundary_data.char_target_next, h_target);
    }
    if (!timed_inlets.empty()) timed_inlets.finish();
}

MassFlowInput Solver::read_mass_flow(const Input & bound, const BoundaryCondition & bc, const std::string & where) {
    MassFlowInput m;
    // An expression for mass_flux is BoundaryFields'
    if ((bc.type != BoundaryType::INLET_MASS_FLOW && bc.type != BoundaryType::OUTLET_MASS_FLOW) ||
        !contains_optional(bound, "mdot")) {
        return m;
    }
    m.given = true;
    // mdot: a number, or an expression of t, a total over the inlet
    if (BoundaryValue::is_expression(bound.at("mdot"))) {
        if (const auto * table = input_detail::table_of(bound)) {
            table->record_use("mdot", input_detail::real_use("number", dim::mass_flow, "", true));
        }
        const BoundaryValue v(bound.at("mdot"), where + ".mdot", dim::mass_flow, BoundaryValue::variables(bound));
        for (uint16_t i = 0; i < boundary_variable::COUNT; i++) {
            if (i != boundary_variable::T && v.compiled()->uses(i)) {
                throw InputError(where + ".mdot is the total mass flow through the boundary, so it may depend on t but "
                                 "not on x, y, z, the local coordinates or data: give its shape across the inlet in "
                                 "profile, or the local flux in mass_flux.");
            }
        }
        m.mdot = v.at(Point{}, 0.0);
        if (v.depends_on_time()) m.mdot_of_t = v.compiled();
    } else {
        record_expression(where + ".mdot", BoundaryValue::variables(bound));
        m.mdot = find_double(bound, "mdot", dim::mass_flow);
    }
    if (m.mdot_of_t ? !(m.mdot >= 0.0) : !(m.mdot > 0.0)) {
        throw InputError(where + ".mdot must be " + (m.mdot_of_t ? "non-negative (at t = 0)" : "positive") + ".");
    }
    if (bound.contains("profile")) {
        m.shape = std::make_shared<const kexpr::Program>(compile_expression(
            where + ".profile", line_of(bound, "profile"),
            quantity_or_expression(bound.at("profile"), where + ".profile", dim::none), BoundaryValue::variables(bound),
            BoundaryValue::hint, boundary_variable::FIRST_LOCAL));
    }
    return m;
}

std::vector<double> Solver::mass_flow_inlet_fluxes(const BoundaryEntry & entry, const std::vector<uint32_t> & faces,
                                                   BoundaryCondition & bc, MassFlowProfile & timed) const {
    const MassFlowInput & m = entry.mass_flow;
    if (!m.given) return {};
    const std::string & where = entry.where_name;
    const double mdot = m.mdot;
    const std::shared_ptr<const kexpr::Program> & mdot_program = m.mdot_of_t;
    const std::shared_ptr<const kexpr::Program> & shape = m.shape;
    const bool profile_of_t = shape && shape->uses(boundary_variable::T);
    // Either of t: the faces' fluxes are recomputed on the device at every stage
    const bool of_t = profile_of_t || mdot_program;
    std::vector<double> value(faces.size(), 1.0);
    for (size_t k = 0; shape && k < faces.size(); k++) value[k] = (*shape)(boundary_point(faces[k]).at(0.0).data());
    std::string error;
    for (size_t k = 0; shape && k < faces.size(); k++) {
        if (!(value[k] >= 0.0)) {
            error = where + ".profile must be non-negative at every face" + (profile_of_t ? " and time" : "") +
                    ": it shapes the mass flux across the boundary; shift or clip it, e.g. max(..., 0).";
        }
    }
    if (const std::string first = comm::first_error(error); !first.empty()) throw InputError(first);
    // The faces' measures as the flux integral weighs them, owned faces only so that none counts twice,
    // summed in an order every rank count agrees on: by global cell, then the face's position in it
    std::vector<uint64_t> keys;
    std::vector<double> terms, x, measure;  // x: the faces' points (FacePoint::v)
    for (size_t k = 0; k < faces.size(); k++) {
        const uint32_t c = static_cast<uint32_t>(mesh->h_cells_of_face(faces[k], 0));
        if (c >= mesh->n_owned()) continue;
        uint32_t j = 0;
        while (mesh->h_face_of_cell(c, j) != faces[k]) j++;
        keys.push_back(mesh->h_global_cell(c) * 8 + j);  // No cell has 8 faces
        terms.push_back(value[k] * static_cast<double>(mesh->h_face_measure(faces[k])));
        if (of_t) {
            const FacePoint point = boundary_point(faces[k]);
            x.insert(x.end(), point.v.begin(), point.v.end());
            measure.push_back(static_cast<double>(mesh->h_face_measure(faces[k])));
        }
    }
    if (is_distributed()) {
        keys = comm::allgatherv(keys);
        terms = comm::allgatherv(terms);
        if (of_t) {
            x = comm::allgatherv(x);
            measure = comm::allgatherv(measure);
        }
    }
    std::vector<size_t> order(keys.size());
    std::iota(order.begin(), order.end(), size_t(0));
    std::sort(order.begin(), order.end(), [&](const size_t a, const size_t b) { return keys[a] < keys[b]; });
    double area = 0.0;
    for (const size_t i : order) area += terms[i];
    if (!(area > 0.0)) {
        throw InputError(where + ".profile integrates to zero over the boundary" + (profile_of_t ? " at t = 0" : "") +
                         ", so mdot has no faces to go through: make the profile positive somewhere.");
    }
    const double scale = mdot / area;
    if (of_t) {
        // Every rank keeps every face of the inlet, so that each integrates the profile alike at every stage
        std::ostringstream mdot_text;
        mdot_text << std::setprecision(17) << mdot;
        timed = MassFlowProfile{
            where,
            shape ? shape
                  : std::make_shared<const kexpr::Program>(where + ".profile", "1", BoundaryValue::variables(),
                                                           BoundaryValue::hint, boundary_variable::FIRST_LOCAL),
            mdot_program ? mdot_program
                         : std::make_shared<const kexpr::Program>(where + ".mdot", mdot_text.str(),
                                                                  BoundaryValue::variables()),
            std::vector<FacePoint>(order.size()), std::vector<double>(order.size())};
        for (size_t j = 0; j < order.size(); j++) {
            for (size_t d = 0; d < boundary_variable::COUNT; d++) timed.x[j][d] = x[order[j] * boundary_variable::COUNT + d];
            timed.measure[j] = measure[order[j]];
        }
    }
    if (!shape && !of_t) {
        bc.data[N_DIM + 1] = static_cast<rtype>(scale);
        return {};
    }
    for (double & v : value) v *= scale;
    return value;
}

void Solver::update_inflow(rtype t_eval, rtype c) {
    if ((inflows.empty() && timed_inlets.empty() && face_inflows.empty()) || t_eval == t_inflow) return;
    // Timed means first: the fluctuations of their inlets are superposed on them
    set_stage_time(t_eval, c);
    timed_inlets.fill(stage_time, boundary_data.char_target);
    for (auto & inflow : inflows) {
        inflow->fill(stage_time, boundary_data.char_target);
        inflow->fill_thermo(stage_time, boundary_data.char_thermo);
    }
    if (!face_inflows.empty()) fill_face_inflows(true);
    t_inflow = t_eval;
}

void Solver::fill_face_inflows(const bool turbulence) {
    const Kokkos::View<uint32_t *> faces = face_inflow_faces;
    const Kokkos::View<rtype *[N_DIM]> target = face_inflow_target;
    const BoundaryData bd = boundary_data;
    // The condition's velocity at this stage (timed fields have updated it): a mean of t, which the generators
    // superpose their fluctuations on
    gated::parallel_for("face_inflow_mean", faces.extent(0), KOKKOS_LAMBDA(const uint32_t k) {
        const BoundaryCondition & bc = bd.bcs(bd.face_bc(faces(k)));
        FOR_I_DIM target(k, i) = bc.data[1 + i];
    });
    if (turbulence) {
        for (auto & inflow : face_inflows) inflow->fill(stage_time, target);
    }
    gated::parallel_for("face_inflow_state", faces.extent(0), KOKKOS_LAMBDA(const uint32_t k) {
        const uint32_t f = faces(k);
        const BoundaryCondition & bc = bd.bcs(bd.face_bc(f));
        const int32_t s = bd.face_state_index(f);
        bd.face_state(s, 0) = bc.data[0];
        FOR_I_DIM bd.face_state(s, 1 + i) = target(k, i);
        bd.face_state(s, N_DIM + 1) = bc.data[N_DIM + 1];
    });
}

