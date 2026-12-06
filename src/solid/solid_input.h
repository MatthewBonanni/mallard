/**
 * @file solid_input.h
 * @brief The input of conjugate heat transfer: [[materials]], [[solids]],
 *        [[solid_boundaries]] and [solid] (docs/guide/conjugate_heat_transfer.md).
 * @version 0.1
 * @date 2026-12-06
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#ifndef SOLID_INPUT_H
#define SOLID_INPUT_H

#include <string>
#include <vector>

#include "input.h"
#include "solid_conduction.h"

/** @brief One [[solids]] entry: a cell zone of the mesh, its material and its start. */
struct SolidZone {
    std::string zone;
    uint32_t material = 0;  // index into SolidSetup::materials
    double initial_temperature = 0.0;
    double heat_source = 0.0;  // W/m^3
};

/** @brief The solids of the input, read and checked without the mesh. */
struct SolidSetup {
    std::vector<SolidMaterial> materials;
    std::vector<SolidZone> zones;
    std::vector<SolidBoundary> boundaries;
    SolidSettings settings;

    /** @brief Whether the input has solids ([[solids]]). */
    static bool present(const Input & input);

    static SolidSetup from_input(const Input & input);

    /** @brief Index into zones of the [[solids]] entry of a cell zone, -1 for a zone of the flow. */
    int32_t zone_index(const std::string & name) const;
};

#endif // SOLID_INPUT_H
