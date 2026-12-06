/**
 * @file solid_input.cpp
 * @brief The input of conjugate heat transfer.
 * @version 0.1
 * @date 2026-12-06
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include "solid_input.h"

#include <algorithm>
#include <array>
#include <unordered_map>

#include "units.h"

namespace {

constexpr Dimension CONDUCTIVITY = dim::of(1, 1, -3, -1);             // W/(m K)
constexpr Dimension HEAT_TRANSFER_COEFFICIENT = dim::of(1, 0, -3, -1); // W/(m^2 K)
constexpr Dimension HEAT_SOURCE = dim::of(1, -1, -3, 0);               // W/m^3
const std::string DOCS = "docs/guide/conjugate_heat_transfer.md";

const std::unordered_map<std::string, SolidBoundaryType> SOLID_BOUNDARY_TYPES = {
    {"fixed_temperature", SolidBoundaryType::FIXED_TEMPERATURE},
    {"heat_flux", SolidBoundaryType::HEAT_FLUX},
    {"convective", SolidBoundaryType::CONVECTIVE},
    {"adiabatic", SolidBoundaryType::ADIABATIC},
};

std::vector<Input> entries(const Input & input, const std::string & key) {
    return contains_optional(input, key) ? find_value<std::vector<Input>>(input, key) : std::vector<Input>{};
}

/** @brief A positive real, else an input error naming where. */
double positive(const Input & table, const std::string & key, const Dimension & dimension, const std::string & where) {
    const double value = find_double(table, key, dimension);
    if (!(value > 0.0)) {
        throw InputError({.key = where + "." + key,
                          .line = line_of(table, key),
                          .message = "must be positive",
                          .docs = DOCS});
    }
    return value;
}

/** @brief [T, k] rows of a conductivity_table: at least two, T increasing, k positive. */
std::vector<std::array<double, 2>> conductivity_table(const std::vector<std::vector<double>> & rows, const Input & m,
                                                      const std::string & where) {
    std::vector<std::array<double, 2>> out;
    std::string problem = rows.size() < 2 ? "needs at least two [T, k] rows" : "";
    for (const std::vector<double> & row : rows) {
        if (!problem.empty()) break;
        if (row.size() != 2) {
            problem = "has a row that is not [T, k]";
        } else if (!(row[0] > 0.0 && row[1] > 0.0)) {
            problem = "needs positive temperatures and conductivities";
        } else if (!out.empty() && !(row[0] > out.back()[0])) {
            problem = "needs increasing temperatures";
        } else {
            out.push_back({row[0], row[1]});
        }
    }
    if (!problem.empty()) {
        throw InputError({.key = where + ".conductivity_table", .line = line_of(m, "conductivity_table"),
                          .message = problem, .fix = "Write rows [T (K), k (W/(m K))], e.g. [[300, 15], [900, 25]]",
                          .docs = DOCS});
    }
    return out;
}

} // namespace

bool SolidSetup::present(const Input & input) { return contains_optional(input, "solids"); }

int32_t SolidSetup::zone_index(const std::string & name) const {
    for (size_t k = 0; k < zones.size(); k++) {
        if (zones[k].zone == name) return static_cast<int32_t>(k);
    }
    return -1;
}

SolidSetup SolidSetup::from_input(const Input & input) {
    SolidSetup out;
    for (const Input & m : entries(input, "materials")) {
        const std::string name = find_value<std::string>(m, "name");
        const std::string where = "materials[name = \"" + name + "\"]";
        for (const SolidMaterial & other : out.materials) {
            if (other.name == name) {
                throw InputError({.key = where, .line = line_of(m), .message = "a second material of this name",
                                  .fix = "Name each material once", .docs = DOCS});
            }
        }
        SolidMaterial material{.name = name,
                               .density = positive(m, "density", dim::density, where),
                               .specific_heat = positive(m, "specific_heat", dim::specific_heat, where)};
        const auto table = find_optional<std::vector<std::vector<double>>>(m, "conductivity_table",
                                                                           "conductivity is constant");
        if (table) {
            if (contains_optional(m, "conductivity")) {
                throw InputError({.key = where + ".conductivity_table", .line = line_of(m, "conductivity_table"),
                                  .message = "and conductivity both given",
                                  .fix = "Give either conductivity (constant) or conductivity_table", .docs = DOCS});
            }
            material.conductivity_table = conductivity_table(*table, m, where);
        } else {
            material.conductivity = positive(m, "conductivity", CONDUCTIVITY, where);
        }
        out.materials.push_back(std::move(material));
    }
    std::vector<std::string> names;
    for (const SolidMaterial & m : out.materials) names.push_back(m.name);
    for (const Input & s : entries(input, "solids")) {
        const std::string zone = find_value<std::string>(s, "zone");
        const std::string where = "solids[zone = \"" + zone + "\"]";
        if (out.zone_index(zone) >= 0) {
            throw InputError({.key = where, .line = line_of(s), .message = "a second entry for this cell zone",
                              .fix = "Give each cell zone one [[solids]] entry", .docs = DOCS});
        }
        const std::string material = find_value<std::string>(s, "material");
        const auto it = std::find(names.begin(), names.end(), material);
        if (it == names.end()) {
            throw InputError({.key = where + ".material",
                              .line = line_of(s, "material"),
                              .message = "no [[materials]] entry is named \"" + material + "\"",
                              .valid = names,
                              .fix = "Add a [[materials]] entry with this name, or use one of the others",
                              .docs = DOCS});
        }
        out.zones.push_back({.zone = zone,
                             .material = static_cast<uint32_t>(it - names.begin()),
                             .initial_temperature = positive(s, "initial_temperature", dim::temperature, where),
                             .heat_source = find_double_or(s, "heat_source", HEAT_SOURCE, 0.0)});
    }
    for (const Input & b : entries(input, "solid_boundaries")) {
        const std::string name = find_value<std::string>(b, "name");
        const std::string where = "solid_boundaries[name = \"" + name + "\"]";
        const std::string type = find_value<std::string>(b, "type");
        SolidBoundary bc{.zone = name, .type = find_option(SOLID_BOUNDARY_TYPES, where + ".type", type,
                                                           line_of(b, "type"))->second};
        switch (bc.type) {
            case SolidBoundaryType::FIXED_TEMPERATURE:
                bc.temperature = positive(b, "temperature", dim::temperature, where);
                break;
            case SolidBoundaryType::HEAT_FLUX: bc.heat_flux = find_double(b, "heat_flux", dim::heat_flux); break;
            case SolidBoundaryType::CONVECTIVE:
                bc.heat_transfer_coefficient =
                    positive(b, "heat_transfer_coefficient", HEAT_TRANSFER_COEFFICIENT, where);
                bc.ambient_temperature = positive(b, "ambient_temperature", dim::temperature, where);
                break;
            default: break;
        }
        for (const SolidBoundary & other : out.boundaries) {
            if (other.zone == name) {
                throw InputError({.key = where, .line = line_of(b), .message = "a second entry for this zone",
                                  .fix = "Give each boundary zone of the solids one entry", .docs = DOCS});
            }
        }
        out.boundaries.push_back(bc);
    }
    if (contains_optional(input, "solid")) {
        const Input & s = input.at("solid");
        const int64_t order = find_value_or<int64_t>(s, "time_order", 2);
        if (order != 1 && order != 2) {
            throw InputError({.key = "solid.time_order", .line = line_of(s, "time_order"),
                              .message = "must be 1 (backward Euler) or 2 (BDF2)", .valid = {"1", "2"}, .docs = DOCS});
        }
        out.settings.time_order = static_cast<uint8_t>(order);
        out.settings.tolerance = find_double_or(s, "tolerance", dim::none, out.settings.tolerance);
        if (!(out.settings.tolerance > 0.0)) {
            throw InputError({.key = "solid.tolerance", .line = line_of(s, "tolerance"), .message = "must be positive",
                              .docs = DOCS});
        }
        const int64_t max_iterations = find_value_or<int64_t>(s, "max_iterations", out.settings.max_iterations);
        const int64_t iterations = find_value_or<int64_t>(s, "iterations", 0);
        if (max_iterations < 1 || iterations < 0) {
            throw InputError({.key = iterations < 0 ? "solid.iterations" : "solid.max_iterations",
                              .line = line_of(s, iterations < 0 ? "iterations" : "max_iterations"),
                              .message = iterations < 0 ? "must not be negative" : "must be at least 1",
                              .docs = DOCS});
        }
        out.settings.max_iterations = static_cast<uint32_t>(max_iterations);
        out.settings.heat_capacity_scale = find_double_or(s, "heat_capacity_scale", dim::none, 1.0);
        if (!(out.settings.heat_capacity_scale > 0.0)) {
            throw InputError({.key = "solid.heat_capacity_scale", .line = line_of(s, "heat_capacity_scale"),
                              .message = "must be positive", .docs = DOCS});
        }
        out.settings.fixed_iterations = static_cast<uint32_t>(iterations);
    }
    return out;
}
