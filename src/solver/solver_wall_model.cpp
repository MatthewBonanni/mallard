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
    return functor;
}

void Solver::update_wall_model() {
    gated::parallel_for("wall_model", wall_model.faces.extent(0), wall_model_functor());
}
