/**
 * @file solver_conjugate.cpp
 * @brief The solver's side of conjugate heat transfer: the solids' input, and
 *        the restrictions of runs with them.
 * @version 0.1
 * @date 2026-12-06
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include "solver.h"

namespace {

const std::string DOCS = "docs/guide/conjugate_heat_transfer.md";

std::string name_of(const Input & entry) {
    if (!entry.is_table()) return "";
    const auto & e = entry.as_table().entries();
    const auto it = e.find("name");
    return it != e.end() && it->second.is_string() ? it->second.as_string() : "";
}

} // namespace

void Solver::add_solid_interface_entry() {
    auto & root = input.as_table().entries();
    if (root.find("boundaries") == root.end()) root.emplace("boundaries", Input(Input::array_type{}));
    Input & boundaries = root.at("boundaries");
    if (!boundaries.is_array()) return;  // reported by read_boundaries
    for (const Input & entry : boundaries.as_array()) {
        if (name_of(entry) != SOLID_INTERFACE_ZONE) continue;
        const auto & e = entry.as_table().entries();
        const auto type = e.find("type");
        if (type == e.end() || !type->second.is_string() || type->second.as_string() != "wall_isothermal") {
            throw InputError({.key = "boundaries[name = \"" + SOLID_INTERFACE_ZONE + "\"].type",
                              .line = line_of(entry, "type"),
                              .message = "the faces between the flow and the solids are isothermal walls at the "
                                         "temperature the coupling sets",
                              .fix = "Set type = \"wall_isothermal\", or leave the entry out",
                              .docs = DOCS});
        }
        return;
    }
    boundaries.as_array().push_back(Input(Input::table_type{
        {"name", SOLID_INTERFACE_ZONE},
        {"type", "wall_isothermal"},
        {"T", solid_setup->zones.empty() ? 300.0 : solid_setup->zones.front().initial_temperature}}));
}

void Solver::init_conjugate() {
    if (is_mixture()) {
        throw InputError({.key = "physics.gas",
                          .message = "[[solids]] are not available with gas mixtures yet",
                          .fix = "Use a single gas, or remove [[solids]]",
                          .docs = DOCS});
    }
    if (!physics.is_viscous()) {
        throw InputError({.key = "physics.type",
                          .message = "[[solids]] need physics.type = \"navier_stokes\": an inviscid flow carries no "
                                     "heat to walls",
                          .fix = "Set type = \"navier_stokes\" and mu in [physics]",
                          .docs = DOCS});
    }
    if (axisymmetric) {
        throw InputError({.key = "physics.axisymmetric",
                          .message = "[[solids]] are not available in axisymmetric runs yet",
                          .fix = "Run the case in planar 2D or in 3D",
                          .docs = DOCS});
    }
    if (!Mesh::periodic_pairs(input).empty()) {
        throw InputError({.key = "periodic",
                          .message = "[[solids]] are not available with [[periodic]] zones yet",
                          .fix = "Remove [[periodic]], or the [[solids]]",
                          .docs = DOCS});
    }
    conjugate = std::make_unique<ConjugateHeatTransfer>(*solid_setup);
}

void Solver::solid_wall_temperatures(const StateView & U, const bool halo_cells, const Kokkos::DefaultExecutionSpace & exec) {
    conjugate->set_wall_temperatures(exec, U, physics, *mesh, boundary_data, halo_cells);
}
