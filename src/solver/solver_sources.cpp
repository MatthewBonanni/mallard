/**
 * @file solver_sources.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Source terms of the Solver: [[sources]] and the mass-flow forcing.
 * @version 0.1
 * @date 2026-11-24
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include "solver.h"
#include "gated.h"

#include "input.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <optional>
#include <tuple>
#include <vector>

#include <Kokkos_Core.hpp>

#include "comm.h"
#include "device_comm.h"
#include "log.h"
#include "region_input.h"
#include "region_motion.h"
#include "provenance.h"
#include "curved.h"
#include "face_reconstruction.h"
#include "teno.h"

region::CellFields Solver::cell_fields() const {
    region::CellFields fields;
    fields.coords = mesh->cell_coords;
    fields.W = W_cells;
    if (is_mixture()) {
        fields.Y = cell_scalars;
        fields.inv_W = mixture.thermo.inv_W;
        fields.R_universal = chemistry::GAS_CONSTANT;
    } else {
        fields.R = double(physics.R);
        fields.gamma = double(physics.get_gamma());
    }
    return fields;
}

void Solver::read_sources(region::Regions & regions) {
    sources::SourceTerms::read(input, species_names, regions);
    read_frame();
    if (!input.contains("source")) return;
    const Input & source = input.at("source");
    if (contains_optional(source, "gravity")) {
        std::vector<rtype> g = find_real_vector(input, "source", "gravity", dim::acceleration);
        if (g.size() != N_DIM) {
            throw InputError({.key = "source.gravity",
                              .line = line_of(source, "gravity"),
                              .message = "has " + logging::count(g.size(), "component") + ", but this build is " +
                                         std::to_string(N_DIM) + "D",
                              .fix = N_DIM == 3 ? "Write gravity = [gx, gy, gz]" : "Write gravity = [gx, gy]"});
        }
        has_gravity = true;
        FOR_I_DIM gravity[i] = g[i];
    }
    if (contains_optional(source, "mass_flow")) {
        const std::vector<rtype> m = find_real_vector(input, "source", "mass_flow", dim::mass_flux);
        if (m.size() != N_DIM) {
            throw InputError({.key = "source.mass_flow",
                              .line = line_of(source, "mass_flow"),
                              .message = "has " + logging::count(m.size(), "component") + ", but this build is " +
                                         std::to_string(N_DIM) + "D",
                              .fix = N_DIM == 3 ? "Write mass_flow = [mx, my, mz]" : "Write mass_flow = [mx, my]"});
        }
        rtype norm = 0.0_r;
        FOR_I_DIM norm += m[i] * m[i];
        norm = std::sqrt(norm);
        if (!(norm > 0.0_r) || !std::isfinite(norm)) {
            throw InputError({.key = "source.mass_flow",
                              .line = line_of(source, "mass_flow"),
                              .message = "must be a finite, nonzero vector: its direction is the flow's",
                              .fix = "Give the target mass flux per unit area along the flow, e.g. [1.0, 0.0]"});
        }
        hold_mass_flow = true;
        mass_flow_target = double(norm);
        FOR_I_DIM mass_flow_direction[i] = m[i] / norm;
    }
}

void Solver::read_frame() {
    frame = RotatingFrame();
    if (!contains_optional(input, "frame")) {
        for (const BoundaryEntry & e : boundary_entries) {
            if (!e.fields || !e.fields->is_absolute()) continue;
            throw InputError({.key = e.where_name + ".frame",
                              .message = "is \"absolute\", but the case has no [frame]: velocities are already "
                                         "those of the laboratory",
                              .fix = "Remove frame from the boundary, or add [frame] for a rotating frame",
                              .docs = "docs/guide/sources.md#rotating-frame"});
        }
        return;
    }
    const Input & table = input.at("frame");
    const std::string docs = "docs/guide/sources.md#rotating-frame";
#if N_DIM == 2
    frame.omega[2] = find_real(input, "frame", "angular_velocity", dim::rate);
#else
    const std::vector<rtype> w = find_real_vector(input, "frame", "angular_velocity", dim::rate);
    if (w.size() != 3) {
        throw InputError({.key = "frame.angular_velocity",
                          .line = line_of(table, "angular_velocity"),
                          .message = "has " + logging::count(w.size(), "component") + ", but needs 3: the angular "
                                     "velocity vector",
                          .fix = "Write angular_velocity = [wx, wy, wz] in rad/s, right-handed about the axis",
                          .docs = docs});
    }
    for (uint8_t i = 0; i < 3; i++) frame.omega[i] = w[i];
#endif
    if (contains_optional(table, "origin")) {
        const std::vector<rtype> x = find_real_vector(input, "frame", "origin", dim::length);
        if (x.size() != N_DIM) {
            throw InputError({.key = "frame.origin",
                              .line = line_of(table, "origin"),
                              .message = "has " + logging::count(x.size(), "component") + ", but this build is " +
                                         std::to_string(N_DIM) + "D",
                              .fix = N_DIM == 3 ? "Write origin = [x, y, z], a point of the axis"
                                                : "Write origin = [x, y], the center of rotation",
                              .docs = docs});
        }
        FOR_I_DIM frame.origin[i] = x[i];
    }
    bool finite = true;
    for (const rtype c : frame.omega) finite = finite && std::isfinite(c);
    for (const rtype c : frame.origin) finite = finite && std::isfinite(c);
    if (!finite) {
        throw InputError({.key = "frame.angular_velocity",
                          .line = line_of(table, "angular_velocity"),
                          .message = "and origin must be finite",
                          .docs = docs});
    }
    if (axisymmetric) {
        throw InputError({.key = "frame.angular_velocity",
                          .line = line_of(table, "angular_velocity"),
                          .message = "is not available in axisymmetric runs, which have no swirl",
                          .fix = "Remove [frame], or run the case in 3D (a sector with rotational periodicity)",
                          .docs = docs});
    }
    check_periodic_axis();
    frame.on = true;
    for (BoundaryEntry & e : boundary_entries) {
        if (e.fields) e.fields->set_frame(frame);
    }
}

void Solver::check_periodic_axis() const {
    const std::vector<Mesh::PeriodicPair> pairs = Mesh::periodic_pairs(input);
    const std::vector<Input> entries = contains_optional(input, "periodic")
                                           ? find_value<std::vector<Input>>(input, "periodic")
                                           : std::vector<Input>{};
    const double w = std::sqrt(double(frame.omega[0]) * double(frame.omega[0]) +
                               double(frame.omega[1]) * double(frame.omega[1]) +
                               double(frame.omega[2]) * double(frame.omega[2]));
    for (size_t e = 0; e < pairs.size() && e < entries.size(); e++) {
        const Mesh::PeriodicPair & pair = pairs[e];
        if (pair.angle == 0.0_r || !(w > 0.0)) continue;
        double a[3] = {0.0, 0.0, 1.0}, norm = 1.0;
        if constexpr (N_DIM == 3) {
            norm = 0.0;
            for (size_t i = 0; i < 3; i++) norm += double(pair.axis[i]) * double(pair.axis[i]);
            norm = std::sqrt(norm);
            for (size_t i = 0; i < 3; i++) a[i] = double(pair.axis[i]) / norm;
        }
        // The frame's axis direction and the offset of its origin from the pair's center, across the pair's axis
        double cross = 0.0, d[3] = {}, along = 0.0, offset = 0.0, scale = 0.0;
        for (size_t i = 0; i < 3; i++) {
            const size_t j = (i + 1) % 3, k = (i + 2) % 3;
            const double c = (a[j] * double(frame.omega[k]) - a[k] * double(frame.omega[j])) / w;
            cross += c * c;
        }
        FOR_I_DIM {
            d[i] = double(frame.origin[i]) - double(pair.center[i]);
            scale = std::max({scale, std::abs(double(frame.origin[i])), std::abs(double(pair.center[i]))});
        }
        for (size_t i = 0; i < 3; i++) along += d[i] * a[i];
        for (size_t i = 0; i < 3; i++) offset += (d[i] - along * a[i]) * (d[i] - along * a[i]);
        const double tol = precision_tol(1e-9, 1e-5);
        const std::string key = "periodic[" + std::to_string(e) + "]";
        const std::string fix = N_DIM == 3 ? "Give [frame] the axis of the periodic rotation: angular_velocity "
                                             "along the pair's axis and origin on it (or the pair's axis and center "
                                             "those of the frame)"
                                           : "Give [frame] origin the pair's center, or the pair's center the "
                                             "frame's origin";
        if (std::sqrt(cross) > tol) {
            throw InputError({.key = key + ".axis",
                              .line = line_of(entries[e], entries[e].contains("axis") ? "axis" : "zones"),
                              .message = "turns about another axis than [frame]: a periodic rotation maps the "
                                         "relative velocity of one zone onto the other only about the frame's axis",
                              .fix = fix,
                              .docs = "docs/guide/sources.md#rotating-frame"});
        }
        if (std::sqrt(offset) > tol * std::max(scale, 1e-300)) {
            throw InputError({.key = key + ".center",
                              .line = line_of(entries[e], entries[e].contains("center") ? "center" : "zones"),
                              .message = "is " + logging::real(std::sqrt(offset)) + " m from the axis of [frame]: "
                                         "a periodic rotation maps the flow of one zone onto the other only about "
                                         "the frame's axis",
                              .fix = fix,
                              .docs = "docs/guide/sources.md#rotating-frame"});
        }
    }
}

void Solver::init_frame_moments() {
    auto * teno = dynamic_cast<TENO *>(face_reconstruction.get());
    // Gas mixtures reconstruct the primitive variables, whose moments are not those of rho and rho u
    if (teno == nullptr || is_mixture()) return;
    if (teno->polynomials.extent(0) == 0) allocate_polynomials(mesh->n_reconstructed());
    const uint32_t n = mesh->n_owned(), nk = static_cast<uint32_t>(teno->polynomials.extent(1));
    const uint8_t degree = teno->degree;
    std::optional<curved::Geometry> flat;
    const curved::Geometry & geometry =
        mesh->curved_geometry ? *mesh->curved_geometry : flat.emplace(*mesh, curved::Surfaces{});
    frame_moments.geometry = Kokkos::View<rtype ***>("frame_moments_geometry", n, nk, N_DIM);
    frame_moments.h = Kokkos::View<rtype *>("frame_moments_h", n);
    frame_moments.coefficients = teno->polynomials;
    auto h_geometry = Kokkos::create_mirror_view(frame_moments.geometry);
    auto h_h = Kokkos::create_mirror_view(frame_moments.h);
    gated::parallel_for("frame_moments_geometry", Kokkos::RangePolicy<Kokkos::DefaultHostExecutionSpace>(0, n),
                         [&](const size_t k) {
        const uint32_t c = static_cast<uint32_t>(k);
        std::vector<curved::Vec3> x;
        std::vector<double> w;
        geometry.cell_rule(c, degree + 1, x, w);
        // Summed in an order of the points alone, not of the cell's faces, which partitions number apart
        std::vector<uint32_t> order(w.size());
        for (uint32_t q = 0; q < order.size(); q++) order[q] = q;
        std::sort(order.begin(), order.end(), [&](const uint32_t a, const uint32_t b) {
            return std::tie(x[a][0], x[a][1], x[a][2], w[a]) < std::tie(x[b][0], x[b][1], x[b][2], w[b]);
        });
        double V = 0.0;
        for (const uint32_t q : order) V += w[q];
        const double h = std::pow(V, 1.0 / N_DIM);
        std::vector<double> mean(nk, 0.0), first(size_t(nk) * N_DIM, 0.0), phi(nk);
        double centroid[N_DIM] = {};
        for (const uint32_t q : order) {
            double xi[N_DIM];
            FOR_I_DIM xi[i] = (x[q][i] - double(mesh->h_cell_coords(c, i))) / h;
            teno::monomials(degree, xi, phi.data());
            const double wq = w[q] / V;
            FOR_I_DIM centroid[i] += wq * xi[i];
            for (uint32_t l = 0; l < nk; l++) {
                mean[l] += wq * phi[l];
                FOR_I_DIM first[l * N_DIM + i] += wq * phi[l] * xi[i];
            }
        }
        for (uint32_t l = 0; l < nk; l++) {
            FOR_I_DIM h_geometry(c, l, i) = static_cast<rtype>(first[l * N_DIM + i] - mean[l] * centroid[i]);
        }
        h_h(c) = static_cast<rtype>(h);
    });
    Kokkos::deep_copy(frame_moments.geometry, h_geometry);
    Kokkos::deep_copy(frame_moments.h, h_h);
}

void Solver::init_sources(region::Regions & regions) {
    auto terms = std::make_unique<sources::SourceTerms>(input, mesh, species_names, cell_fields(), regions,
                                                         is_distributed() && halo.uses_nccl());
    if (!terms->empty()) {
        source_summary.add(terms->summary());
        source_terms = std::move(terms);
        stage_time = Kokkos::View<rtype>("stage_time");
    }
    if (has_gravity) {
        FOR_I_DIM boundary_data.gravity[i] = gravity[i];
        face_reconstruction->set_boundaries(boundary_data);
        FOR_I_DIM source_summary.quantity(std::string("gravity ") + "xyz"[i], logging::real(double(gravity[i])),
                                          units::column("m/s^2"), "");
    }
    if (frame.on) {
        boundary_data.frame = frame;
        face_reconstruction->set_boundaries(boundary_data);
        source_summary.setting("Rotating frame", "Coriolis and centrifugal forces on the velocity relative to it");
        for (uint8_t i = static_cast<uint8_t>(N_DIM == 2 ? 2 : 0); i < 3; i++) {
            source_summary.quantity(std::string("angular velocity ") + "xyz"[i], logging::real(double(frame.omega[i])),
                                    units::column("rad/s"), "");
        }
        FOR_I_DIM source_summary.quantity(std::string("frame origin ") + "xyz"[i],
                                          logging::real(double(frame.origin[i])), units::column("m"), "");
        if (!geometry_only) init_frame_moments();
    }
    if (hold_mass_flow) {
        const uint64_t n_global = is_distributed() ? n_cells_global : mesh->n_owned();
        const int bits = 62 - static_cast<int>(std::ceil(std::log2(static_cast<double>(n_global) + 1.0)));
        mass_flow_unit = std::ldexp(1.0, bits);
        mass_flow_terms = Kokkos::View<double *[2]>("mass_flow_terms", mesh->n_owned());
        mass_flow_largest = Kokkos::View<double *>("mass_flow_largest", 2);
        mass_flow_sums = Kokkos::View<int64_t *>("mass_flow_sums", 2);
        mass_flow_totals = Kokkos::View<double *>("mass_flow_totals", 3);
        init_mass_flow_volume();
        source_summary.setting("Mass flow", "volume average of rho u, held by a uniform body force");
        FOR_I_DIM source_summary.quantity(std::string("mass flow ") + "xyz"[i],
                                          logging::real(mass_flow_target * double(mass_flow_direction[i])),
                                          units::column("kg/(m^2 s)"), "volume average of rho u");
    }
}

void Solver::init_mass_flow_volume() {
    const Kokkos::View<double *[2]> terms = mass_flow_terms;
    const Kokkos::View<rtype *> vol = mesh->cell_volume;
    gated::parallel_for("mass_flow_volume", mesh->n_owned(), KOKKOS_LAMBDA(const uint32_t i_cell) {
        terms(i_cell, 0) = static_cast<double>(vol(i_cell));
        terms(i_cell, 1) = 0.0;
    });
    sum_mass_flow_terms();
    Kokkos::deep_copy(domain_volume, Kokkos::subview(mass_flow_totals, 0));
}

void Solver::sum_mass_flow_terms() {
    const uint32_t n_owned = mesh->n_owned();
    const Kokkos::View<double *[2]> terms = mass_flow_terms;
    using DeviceMemory = Kokkos::DefaultExecutionSpace::memory_space;
    for (int k = 0; k < 2; k++) {
        gated::parallel_reduce("mass_flow_largest", n_owned, KOKKOS_LAMBDA(const uint32_t c, double & m) {
            m = Kokkos::fmax(m, Kokkos::fabs(terms(c, k)));
        }, Kokkos::Max<double, DeviceMemory>(Kokkos::View<double, DeviceMemory>(mass_flow_largest.data() + k)));
    }
    if (is_distributed()) comm::allreduce_device(mass_flow_largest, comm::Op::MAX, halo.uses_nccl());
    const Kokkos::View<double *> largest = mass_flow_largest;
    const double unit = mass_flow_unit;
    for (int k = 0; k < 2; k++) {
        gated::parallel_reduce("mass_flow_sum", n_owned, KOKKOS_LAMBDA(const uint32_t c, int64_t & sum) {
            if (largest(k) > 0.0) sum += static_cast<int64_t>(Kokkos::round(terms(c, k) * (unit / largest(k))));
        }, Kokkos::Sum<int64_t, DeviceMemory>(Kokkos::View<int64_t, DeviceMemory>(mass_flow_sums.data() + k)));
    }
    if (is_distributed()) comm::allreduce_device(mass_flow_sums, comm::Op::SUM, halo.uses_nccl());
    const Kokkos::View<int64_t *> sums = mass_flow_sums;
    const Kokkos::View<double *> totals = mass_flow_totals;
    gated::parallel_for("mass_flow_totals", 1, KOKKOS_LAMBDA(const int) {
        for (int k = 0; k < 2; k++) totals(k) = largest(k) > 0.0 ? static_cast<double>(sums(k)) / (unit / largest(k)) : 0.0;
    });
}

void Solver::add_mass_flow_force(StateView solution, StateView rhs) {
    const uint32_t n_owned = mesh->n_owned();
    const Kokkos::View<rtype *> vol = mesh->cell_volume;
    Kokkos::Array<rtype, N_DIM> e;
    FOR_I_DIM e[i] = mass_flow_direction[i];
    // Along e: the volume integral of rho u and the rate of change of that integral from all other terms
    const Kokkos::View<double *[2]> terms = mass_flow_terms;
    gated::parallel_for("mass_flow_terms", n_owned, KOKKOS_LAMBDA(const uint32_t i_cell) {
        rtype m = 0.0_r, r = 0.0_r;
        FOR_I_DIM {
            m += solution(i_cell, 1 + i) * e[i];
            r += rhs(i_cell, 1 + i) * e[i];
        }
        terms(i_cell, 0) = static_cast<double>(m * vol(i_cell));
        terms(i_cell, 1) = static_cast<double>(r);
    });
    sum_mass_flow_terms();
    // Cancel the other terms, and close the gap to the target within the step, whose dt a captured step has only on the device
    const Kokkos::View<double *> totals = mass_flow_totals;
    const double target = mass_flow_target, volume = domain_volume;
    const rtype * dt_device = recording_step ? step_dt_device() : nullptr;
    const rtype dt_host = dt;
    gated::parallel_for("mass_flow_force", 1, KOKKOS_LAMBDA(const int) {
        const rtype dt_ = dt_device ? *dt_device : dt_host;
        double force = -totals(1) / volume;
        if (dt_ > 0.0_r) force += (target - totals(0) / volume) / static_cast<double>(dt_);
        totals(2) = force;
    });
    gated::parallel_for("rhs_mass_flow_force", n_owned, KOKKOS_LAMBDA(const uint32_t i_cell) {
        Kokkos::Array<rtype, N_DIM> f;
        FOR_I_DIM f[i] = static_cast<rtype>(totals(2)) * e[i];
        const rtype V = vol(i_cell);
        rtype work = 0.0_r;
        FOR_I_DIM {
            rhs(i_cell, 1 + i) += f[i] * V;
            work += f[i] * solution(i_cell, 1 + i);
        }
        rhs(i_cell, N_DIM + 1) += work / solution(i_cell, 0) * V;
    });
}

double Solver::get_mass_flow_force() const {
    const comm::SelfScope scope = communication_scope();
    if (!hold_mass_flow) return 0.0;
    double force = 0.0;
    Kokkos::deep_copy(force, Kokkos::subview(mass_flow_totals, 2));
    return force;
}
