/**
 * @file solver_internal.h
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Helpers shared by the Solver's source files, not part of its interface.
 * @version 0.1
 * @date 2026-11-24
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#ifndef SOLVER_INTERNAL_H
#define SOLVER_INTERNAL_H

#include <exception>
#include <string>
#include <vector>

#include "solver.h"

class Mesh;

std::vector<std::string> boundary_zone_names(Mesh & mesh, bool distributed);

template <typename F>
bool Solver::independently(const std::string & element, F && f) {
    if (!collect_errors) {
        f();
        return true;
    }
    try {
        f();
        return true;
    } catch (const SetupStopped &) {
        throw;
    } catch (const std::exception &) {
        setup_errors.push_back({std::current_exception(), element});
        return false;
    }
}

#endif // SOLVER_INTERNAL_H
