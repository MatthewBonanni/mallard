/**
 * @file solid_conduction.cpp
 * @brief Heat conduction in solids.
 * @version 0.1
 * @date 2026-12-06
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include "solid_conduction.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "gated.h"
#include "mesh.h"
#include "mesh_block.h"

namespace {

/**
 * @brief The temperature of a boundary face, for the gradient, from T_t, the cell's temperature moved along the
 *        face to the foot of its normal through the face centroid: T_b, T_inf through h, or T_t + q dn / k.
 */
KOKKOS_INLINE_FUNCTION
rtype boundary_temperature(const SolidFaceCondition & bc, const rtype T_t, const rtype k, const rtype dn,
                           const rtype q_interface) {
    switch (bc.type) {
        case SolidBoundaryType::FIXED_TEMPERATURE: return bc.value;
        case SolidBoundaryType::CONVECTIVE: return (k / dn * T_t + bc.h * bc.value) / (k / dn + bc.h);
        case SolidBoundaryType::HEAT_FLUX: return T_t + bc.value * dn / k;
        case SolidBoundaryType::INTERFACE: return T_t + q_interface * dn / k;
        default: return T_t;
    }
}

} // namespace

SolidConduction::SolidConduction(std::shared_ptr<Mesh> mesh_, const Distribution & dist, const bool nccl,
                                 const std::vector<SolidMaterial> & materials,
                                 const std::vector<uint32_t> & cell_material,
                                 const std::vector<SolidBoundary> & boundaries, const SolidSettings & settings_)
    : mesh(std::move(mesh_)), settings(settings_) {
    if (settings.time_order != 1 && settings.time_order != 2) {
        throw std::invalid_argument("SolidConduction: time_order must be 1 or 2");
    }
    const uint32_t n_cells = mesh->n_cells;
    const uint32_t n_faces = mesh->n_faces;
    n_owned = mesh->n_owned();
    distributed = mesh->n_global_cells > 0;
    if (distributed) halo = HaloExchange(dist, nccl);
    if (cell_material.size() != n_cells) throw std::invalid_argument("SolidConduction: one material per cell");

    temperature = Kokkos::View<rtype *>("solid_T", n_cells);
    temperature_old = Kokkos::View<rtype *>("solid_T_old", n_cells);
    steps = Kokkos::View<rtype[6]>("solid_steps");
    face_heat_flow = Kokkos::View<rtype *>("solid_face_heat_flow", n_faces);
    conductivity = Kokkos::View<rtype *>("solid_k", n_cells);
    heat_capacity = Kokkos::View<rtype *>("solid_rho_c_V", n_cells);
    heat_source = Kokkos::View<rtype *>("solid_heat_source", n_owned);
    variable_conductivity = std::any_of(materials.begin(), materials.end(),
                                        [](const SolidMaterial & m) { return !m.conductivity_table.empty(); });
    {
        auto h_k = Kokkos::create_mirror_view(conductivity);
        auto h_C = Kokkos::create_mirror_view(heat_capacity);
        auto h_Q = Kokkos::create_mirror_view(heat_source);
        std::vector<std::pair<uint32_t, uint32_t>> material_rows;
        std::vector<std::array<double, 2>> rows;
        for (const SolidMaterial & m : materials) {
            const uint32_t first = static_cast<uint32_t>(rows.size());
            if (m.conductivity_table.empty()) {
                rows.push_back({0.0, m.conductivity});
            } else {
                rows.insert(rows.end(), m.conductivity_table.begin(), m.conductivity_table.end());
            }
            material_rows.push_back({first, static_cast<uint32_t>(rows.size())});
        }
        if (variable_conductivity) {
            table_rows = Kokkos::View<uint32_t *[2]>("solid_table_rows", n_cells);
            conductivity_table = Kokkos::View<rtype *[2]>("solid_conductivity_table", rows.size());
            auto h_rows = Kokkos::create_mirror_view(table_rows);
            auto h_table = Kokkos::create_mirror_view(conductivity_table);
            for (uint32_t c = 0; c < n_cells; c++) {
                h_rows(c, 0) = material_rows.at(cell_material[c]).first;
                h_rows(c, 1) = material_rows.at(cell_material[c]).second;
            }
            for (size_t i = 0; i < rows.size(); i++) {
                h_table(i, 0) = static_cast<rtype>(rows[i][0]);
                h_table(i, 1) = static_cast<rtype>(rows[i][1]);
            }
            Kokkos::deep_copy(table_rows, h_rows);
            Kokkos::deep_copy(conductivity_table, h_table);
        }
        for (uint32_t c = 0; c < n_cells; c++) {
            const SolidMaterial & m = materials.at(cell_material[c]);
            h_k(c) = static_cast<rtype>(m.conductivity_table.empty() ? m.conductivity : m.conductivity_table.front()[1]);
            const double V = static_cast<double>(mesh->h_cell_measure(c));
            h_C(c) = static_cast<rtype>(m.density * m.specific_heat * settings.heat_capacity_scale * V);
            if (c < n_owned) h_Q(c) = static_cast<rtype>(m.heat_source * V);
        }
        Kokkos::deep_copy(conductivity, h_k);
        Kokkos::deep_copy(heat_capacity, h_C);
        Kokkos::deep_copy(heat_source, h_Q);
    }

    // Conditions of the boundary faces
    std::vector<int32_t> h_condition(n_faces, -1);
    std::vector<SolidFaceCondition> h_conditions;
    std::vector<std::string> missing;
    for (const FaceZone & zone : mesh->h_face_zones()) {
        if (zone.get_type() != FaceZoneType::BOUNDARY || zone.get_name() == PARTITION_ZONE) continue;
        const auto it = std::find_if(boundaries.begin(), boundaries.end(),
                                     [&](const SolidBoundary & b) { return b.zone == zone.get_name(); });
        SolidFaceCondition fc{SolidBoundaryType::INTERFACE, 0.0_r, 0.0_r};
        if (it != boundaries.end()) {
            fc.type = it->type;
            if (fc.type == SolidBoundaryType::FIXED_TEMPERATURE) fc.value = static_cast<rtype>(it->temperature);
            if (fc.type == SolidBoundaryType::HEAT_FLUX) fc.value = static_cast<rtype>(it->heat_flux);
            if (fc.type == SolidBoundaryType::CONVECTIVE) {
                fc.value = static_cast<rtype>(it->ambient_temperature);
                fc.h = static_cast<rtype>(it->heat_transfer_coefficient);
            }
        } else if (zone.get_name() != SOLID_INTERFACE_ZONE) {
            if (zone.n_faces() > 0) missing.push_back(zone.get_name());
            continue;
        }
        const int32_t row = static_cast<int32_t>(h_conditions.size());
        h_conditions.push_back(fc);
        for (uint32_t k = 0; k < zone.n_faces(); k++) h_condition[zone.h_faces(k)] = row;
    }
    if (!missing.empty()) {
        std::string names;
        for (const std::string & n : missing) names += (names.empty() ? "" : ", ") + n;
        throw std::invalid_argument("Solid: no condition for the boundary zone(s) " + names);
    }
    face_condition = Kokkos::View<int32_t *>("solid_face_condition", n_faces);
    conditions = Kokkos::View<SolidFaceCondition *>("solid_conditions", std::max<size_t>(h_conditions.size(), 1));
    {
        auto h_fc = Kokkos::create_mirror_view(face_condition);
        for (uint32_t f = 0; f < n_faces; f++) h_fc(f) = h_condition[f];
        Kokkos::deep_copy(face_condition, h_fc);
        auto h_c = Kokkos::create_mirror_view(conditions);
        for (size_t i = 0; i < h_conditions.size(); i++) h_c(i) = h_conditions[i];
        Kokkos::deep_copy(conditions, h_c);
    }

    face_coefficient = Kokkos::View<rtype *>("solid_face_coefficient", n_faces);
    face_skew = Kokkos::View<rtype *[N_DIM]>("solid_face_skew", n_faces);
    update_coefficients();

    gradient = Kokkos::View<rtype *[N_DIM]>("solid_gradient", n_cells);
    gradient_previous = Kokkos::View<rtype *[N_DIM]>("solid_gradient_previous", n_cells);
    diagonal = Kokkos::View<rtype *>("solid_diagonal", n_owned);
    rhs = Kokkos::View<rtype *>("solid_rhs", n_owned);
    x = Kokkos::View<rtype *>("solid_cg_x", n_cells);
    r = Kokkos::View<rtype *>("solid_cg_r", n_owned);
    z = Kokkos::View<rtype *>("solid_cg_z", n_owned);
    p = Kokkos::View<rtype *>("solid_cg_p", n_cells);
    q = Kokkos::View<rtype *>("solid_cg_q", n_owned);
    terms = Kokkos::View<double *[2]>("solid_cg_terms", n_owned);
    scalars = Kokkos::View<double[4]>("solid_cg_scalars");
    sums1 = ExactSums(1, n_owned, distributed, nccl);
    sums2 = ExactSums(2, n_owned, distributed, nccl);
}

/** @brief Implicit coefficients and deferred (non-orthogonal) parts of the face fluxes, from the cells' conductivity. */
void SolidConduction::update_coefficients() {
    const uint32_t n_faces = mesh->n_faces;
    const auto cells_of_face = mesh->cells_of_face;
    const auto normals = mesh->face_normals;
    const auto area = mesh->face_area;
    const auto measure = mesh->face_measure;
    const auto xf = mesh->face_coords;
    const auto xc = mesh->cell_coords;
    const auto k = conductivity;
    const auto fcond = face_condition;
    const auto conds = conditions;
    const auto coef = face_coefficient;
    const auto skew = face_skew;
    gated::parallel_for("solid_face_coefficients", n_faces, KOKKOS_LAMBDA(const uint32_t f) {
        const int32_t c0 = cells_of_face(f, 0), c1 = cells_of_face(f, 1);
        rtype n[N_DIM];
        FOR_I_DIM n[i] = normals(f, i) / area(f);
        const rtype A = measure(f);
        coef(f) = 0.0_r;
        FOR_I_DIM skew(f, i) = 0.0_r;
        if (c0 < 0) return;
        if (c1 >= 0) {
            rtype d[N_DIM];
            rtype d0 = 0.0_r, d1 = 0.0_r;
            FOR_I_DIM {
                d[i] = xc(c1, i) - xc(c0, i);
                d0 += (xf(f, i) - xc(c0, i)) * n[i];
                d1 += (xc(c1, i) - xf(f, i)) * n[i];
            }
            const rtype d_n = d0 + d1;
            // Cells on either side of the face's plane: its share of d_n, clamped away from 0 and 1
            const rtype t = Kokkos::fmin(Kokkos::fmax(d0 / d_n, 0.05_r), 0.95_r);
            const rtype k_f = 1.0_r / ((t / k(c0)) + (1.0_r - t) / k(c1));
            coef(f) = k_f * A / d_n;
            FOR_I_DIM skew(f, i) = k_f * A * (n[i] - d[i] / d_n);
            return;
        }
        const int32_t row = fcond(f);
        if (row < 0) return;
        const SolidFaceCondition bc = conds(row);
        rtype r[N_DIM];
        rtype dn = 0.0_r;
        FOR_I_DIM {
            r[i] = xf(f, i) - xc(c0, i);
            dn += r[i] * n[i];
        }
        rtype a = 0.0_r;
        if (bc.type == SolidBoundaryType::FIXED_TEMPERATURE) a = k(c0) * A / dn;
        if (bc.type == SolidBoundaryType::CONVECTIVE) a = A / (1.0_r / bc.h + dn / k(c0));
        coef(f) = a;
        FOR_I_DIM skew(f, i) = a * dn * (n[i] - r[i] / dn);
    });
}

void SolidConduction::update_conductivity(const Kokkos::View<rtype *> & T) {
    const auto k = conductivity;
    const auto rows = table_rows;
    const auto table = conductivity_table;
    // Linear between the rows of the cell's material, constant beyond its first and last
    gated::parallel_for("solid_conductivity", mesh->n_cells, KOKKOS_LAMBDA(const uint32_t c) {
        const uint32_t first = rows(c, 0), end = rows(c, 1);
        const rtype t = T(c);
        rtype value = t <= table(first, 0) ? table(first, 1) : table(end - 1, 1);
        for (uint32_t i = first + 1; i < end && t > table(first, 0); i++) {
            if (t <= table(i, 0)) {
                value = table(i - 1, 1) + (t - table(i - 1, 0)) / (table(i, 0) - table(i - 1, 0)) * (table(i, 1) - table(i - 1, 1));
                break;
            }
        }
        k(c) = value;
    });
}

void SolidConduction::exchange(const Kokkos::View<rtype *> & v) {
    if (!distributed) return;
    halo.exchange(Kokkos::View<rtype **>(v.data(), v.extent(0), 1));
}

void SolidConduction::set_temperature(const Kokkos::View<rtype *> & T_cells) {
    Kokkos::deep_copy(temperature, T_cells);
    exchange(temperature);
    Kokkos::deep_copy(temperature_old, temperature);
    Kokkos::deep_copy(steps, 0.0_r);
    if (variable_conductivity) update_conductivity(temperature);
    compute_gradient(temperature);
}

void SolidConduction::temperature_changed() {
    if (variable_conductivity) update_conductivity(temperature);
}

void SolidConduction::set_temperature_gradient(const Kokkos::View<rtype *[N_DIM]> & g) { Kokkos::deep_copy(gradient, g); }

void SolidConduction::compute_gradient(const Kokkos::View<rtype *> & T) {
    const auto offsets = mesh->offsets_faces_of_cell;
    const auto faces = mesh->faces_of_cell;
    const auto cells_of_face = mesh->cells_of_face;
    const auto normals = mesh->face_normals;
    const auto area = mesh->face_area;
    const auto xf = mesh->face_coords;
    const auto xc = mesh->cell_coords;
    const auto k = conductivity;
    const auto fcond = face_condition;
    const auto conds = conditions;
    const auto qi = face_heat_flow;
    const auto measure = mesh->face_measure;
    // The faces' temperatures, where the gradient takes them, move along the faces by the previous gradient
    std::swap(gradient, gradient_previous);
    const auto g = gradient;
    const auto g_prev = gradient_previous;
    gated::parallel_for("solid_gradient", n_owned, KOKKOS_LAMBDA(const uint32_t c) {
        rtype M[N_DIM * (N_DIM + 1) / 2] = {};
        rtype b[N_DIM] = {};
        for (uint32_t j = offsets(c); j < offsets(c + 1); j++) {
            const uint32_t f = faces(j);
            const int32_t c0 = cells_of_face(f, 0), c1 = cells_of_face(f, 1);
            rtype dx[N_DIM];
            rtype dT;
            if (c1 >= 0 && k(c0) == k(c1)) {
                const int32_t o = c0 == static_cast<int32_t>(c) ? c1 : c0;
                FOR_I_DIM dx[i] = xc(o, i) - xc(c, i);
                dT = T(o) - T(c);
            } else if (c1 >= 0) {
                // Between two materials the gradient jumps: the face's temperature, from continuity of the
                // two-point flux, stands for the other cell
                const int32_t o = c0 == static_cast<int32_t>(c) ? c1 : c0;
                rtype n[N_DIM], d_c = 0.0_r, d_o = 0.0_r;
                FOR_I_DIM {
                    n[i] = normals(f, i) / area(f);
                    dx[i] = xf(f, i) - xc(c, i);
                    d_c += dx[i] * n[i];
                    d_o += (xc(o, i) - xf(f, i)) * n[i];
                }
                d_c = Kokkos::fabs(d_c);
                d_o = Kokkos::fabs(d_o);
                rtype T_c = T(c), T_o = T(o);
                FOR_I_DIM {
                    const rtype n_c = (c == static_cast<uint32_t>(c0) ? 1.0_r : -1.0_r) * n[i];
                    T_c += g_prev(c, i) * (dx[i] - d_c * n_c);
                    T_o += g_prev(o, i) * (xf(f, i) - xc(o, i) + d_o * n_c);
                }
                const rtype w_c = k(c) / d_c, w_o = k(o) / d_o;
                dT = (w_c * T_c + w_o * T_o) / (w_c + w_o) - T(c);
            } else {
                const int32_t row = fcond(f);
                if (row < 0) continue;
                rtype dn = 0.0_r;
                FOR_I_DIM {
                    dx[i] = xf(f, i) - xc(c, i);
                    dn += dx[i] * normals(f, i) / area(f);
                }
                rtype T_t = T(c);
                FOR_I_DIM T_t += g_prev(c, i) * (dx[i] - dn * normals(f, i) / area(f));
                dT = boundary_temperature(conds(row), T_t, k(c), dn, qi(f) / measure(f)) - T(c);
            }
            const rtype w = 1.0_r / dot<N_DIM>(dx, dx);
            uint8_t m = 0;
            for (uint8_t a = 0; a < N_DIM; a++) {
                for (uint8_t e = a; e < N_DIM; e++) M[m++] += w * dx[a] * dx[e];
                b[a] += w * dx[a] * dT;
            }
        }
        if constexpr (N_DIM == 2) {
            const rtype inv_det = 1.0_r / (M[0] * M[2] - M[1] * M[1]);
            g(c, 0) = inv_det * (M[2] * b[0] - M[1] * b[1]);
            g(c, 1) = inv_det * (-M[1] * b[0] + M[0] * b[1]);
        } else {
            const rtype A[9] = {M[0], M[1], M[2], M[1], M[3], M[4], M[2], M[4], M[5]};
            rtype A_inv[9];
            invert_matrix<3>(A, A_inv);
            rtype out[3];
            gemv<3>(A_inv, b, out);
            FOR_I_DIM g(c, i) = out[i];
        }
    });
    if (distributed) halo.exchange(Kokkos::View<rtype **>(gradient.data(), gradient.extent(0), N_DIM));
}

void SolidConduction::assemble(const Kokkos::View<rtype *> & T_star) {
    compute_gradient(T_star);
    const auto offsets = mesh->offsets_faces_of_cell;
    const auto faces = mesh->faces_of_cell;
    const auto cells_of_face = mesh->cells_of_face;
    const auto measure = mesh->face_measure;
    const auto fcond = face_condition;
    const auto conds = conditions;
    const auto coef = face_coefficient;
    const auto skew = face_skew;
    const auto g = gradient;
    const auto C = heat_capacity;
    const auto Qv = heat_source;
    const auto T = temperature, T_old = temperature_old;
    const auto qi = face_heat_flow;
    const auto diag = diagonal;
    const auto b = rhs;
    const auto st = steps;
    gated::parallel_for("solid_assemble", n_owned, KOKKOS_LAMBDA(const uint32_t c) {
        const rtype m = C(c) / st(0);
        rtype d = st(2) * m;
        rtype s = -m * (st(3) * T(c) + st(4) * T_old(c)) + Qv(c);
        for (uint32_t j = offsets(c); j < offsets(c + 1); j++) {
            const uint32_t f = faces(j);
            const int32_t c0 = cells_of_face(f, 0), c1 = cells_of_face(f, 1);
            if (c1 >= 0) {
                const rtype sign = c0 == static_cast<int32_t>(c) ? 1.0_r : -1.0_r;
                rtype deferred = 0.0_r;
                FOR_I_DIM deferred += skew(f, i) * 0.5_r * (g(c0, i) + g(c1, i));
                d += coef(f);
                s += sign * deferred;
                continue;
            }
            const int32_t row = fcond(f);
            if (row < 0) continue;
            const SolidFaceCondition bc = conds(row);
            rtype deferred = 0.0_r;
            FOR_I_DIM deferred += skew(f, i) * g(c, i);
            d += coef(f);
            switch (bc.type) {
                case SolidBoundaryType::FIXED_TEMPERATURE:
                case SolidBoundaryType::CONVECTIVE: s += coef(f) * bc.value + deferred; break;
                case SolidBoundaryType::HEAT_FLUX: s += bc.value * measure(f); break;
                case SolidBoundaryType::INTERFACE: s += qi(f); break;
                default: break;
            }
        }
        diag(c) = d;
        b(c) = s;
    });
}

void SolidConduction::apply(const Kokkos::View<rtype *> & v, const Kokkos::View<rtype *> & Av) {
    const auto offsets = mesh->offsets_faces_of_cell;
    const auto faces = mesh->faces_of_cell;
    const auto cells_of_face = mesh->cells_of_face;
    const auto coef = face_coefficient;
    const auto diag = diagonal;
    gated::parallel_for("solid_apply", n_owned, KOKKOS_LAMBDA(const uint32_t c) {
        rtype s = diag(c) * v(c);
        for (uint32_t j = offsets(c); j < offsets(c + 1); j++) {
            const uint32_t f = faces(j);
            const int32_t c0 = cells_of_face(f, 0), c1 = cells_of_face(f, 1);
            if (c1 < 0) continue;
            s -= coef(f) * v(c0 == static_cast<int32_t>(c) ? c1 : c0);
        }
        Av(c) = s;
    });
}

void SolidConduction::solve() {
    const auto X = x, R = r, Z = z, P = p, Q = q, B = rhs, D = diagonal;
    const auto t = terms;
    const auto s = scalars;
    // r = b - A x, z = D^-1 r, p = z; terms r.z and b.b
    exchange(X);
    apply(X, Q);
    gated::parallel_for("solid_cg_start", n_owned, KOKKOS_LAMBDA(const uint32_t c) {
        R(c) = B(c) - Q(c);
        Z(c) = R(c) / D(c);
        P(c) = Z(c);
        t(c, 0) = static_cast<double>(R(c)) * static_cast<double>(Z(c));
        t(c, 1) = static_cast<double>(B(c)) * static_cast<double>(B(c));
    });
    sums2.sum(t);
    {
        const auto S = sums2.sums();
        gated::parallel_for("solid_cg_init", 1, KOKKOS_LAMBDA(const int) {
            s(0) = S(0);
            s(3) = S(1);
        });
    }
    const bool fixed = settings.fixed_iterations > 0;
    const uint32_t n_iterations = fixed ? settings.fixed_iterations : settings.max_iterations;
    last = SolidSolveStats{};
    last.converged = fixed;
    double b_norm2 = 0.0;
    if (!fixed) {
        auto h_s = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), scalars);
        b_norm2 = h_s(3);
        if (b_norm2 == 0.0 || h_s(0) == 0.0) {
            last.converged = true;
            return;
        }
    }
    const double tol2 = settings.tolerance * settings.tolerance;
    for (uint32_t it = 0; it < n_iterations; it++) {
        exchange(P);
        apply(P, Q);
        const auto t1 = Kokkos::subview(t, Kokkos::ALL, std::pair<size_t, size_t>(0, 1));
        gated::parallel_for("solid_cg_pq", n_owned, KOKKOS_LAMBDA(const uint32_t c) {
            t(c, 0) = static_cast<double>(P(c)) * static_cast<double>(Q(c));
        });
        sums1.sum(t1);
        {
            const auto S = sums1.sums();
            gated::parallel_for("solid_cg_alpha", 1, KOKKOS_LAMBDA(const int) {
                s(1) = S(0) != 0.0 ? s(0) / S(0) : 0.0;
            });
        }
        gated::parallel_for("solid_cg_update", n_owned, KOKKOS_LAMBDA(const uint32_t c) {
            const rtype alpha = static_cast<rtype>(s(1));
            X(c) += alpha * P(c);
            R(c) -= alpha * Q(c);
            Z(c) = R(c) / D(c);
            t(c, 0) = static_cast<double>(R(c)) * static_cast<double>(Z(c));
            t(c, 1) = static_cast<double>(R(c)) * static_cast<double>(R(c));
        });
        sums2.sum(t);
        {
            const auto S = sums2.sums();
            gated::parallel_for("solid_cg_beta", 1, KOKKOS_LAMBDA(const int) {
                s(2) = s(0) != 0.0 ? S(0) / s(0) : 0.0;
                s(0) = S(0);
            });
        }
        gated::parallel_for("solid_cg_direction", n_owned, KOKKOS_LAMBDA(const uint32_t c) {
            P(c) = Z(c) + static_cast<rtype>(s(2)) * P(c);
        });
        last.iterations = it + 1;
        if (!fixed) {
            double rr = 0.0;
            Kokkos::deep_copy(rr, Kokkos::subview(sums2.sums(), 1));
            last.residual = std::sqrt(rr / b_norm2);
            if (rr <= tol2 * b_norm2) {
                last.converged = true;
                break;
            }
        }
    }
}

void SolidConduction::step(const rtype dt) {
    Kokkos::deep_copy(Kokkos::subview(steps, 0), dt);
    advance();
}

void SolidConduction::step(const rtype * dt_device) {
    const auto st = steps;
    gated::parallel_for("solid_dt", 1, KOKKOS_LAMBDA(const int) { st(0) = *dt_device; });
    advance();
}

void SolidConduction::advance() {
    const auto st = steps;
    const bool bdf2 = settings.time_order == 2;
    gated::parallel_for("solid_bdf", 1, KOKKOS_LAMBDA(const int) {
        st(2) = 1.0_r;
        st(3) = -1.0_r;
        st(4) = 0.0_r;
        st(5) = 0.0_r;
        if (bdf2 && st(1) > 0.0_r) {
            const rtype omega = st(0) / st(1);
            st(2) = (1.0_r + 2.0_r * omega) / (1.0_r + omega);
            st(3) = -(1.0_r + omega);
            st(4) = omega * omega / (1.0_r + omega);
            st(5) = omega;
        }
    });
    // The deferred parts and the first guess from T extrapolated to t^{n+1}
    const auto T = temperature, T_old = temperature_old, X = x;
    gated::parallel_for("solid_extrapolate", mesh->n_cells, KOKKOS_LAMBDA(const uint32_t c) {
        X(c) = T(c) + st(5) * (T(c) - T_old(c));
    });
    // A temperature-dependent conductivity at the extrapolated temperature: a linear step
    if (variable_conductivity) {
        update_conductivity(X);
        update_coefficients();
    }
    assemble(X);
    solve();
    gated::parallel_for("solid_advance", mesh->n_cells, KOKKOS_LAMBDA(const uint32_t c) {
        T_old(c) = T(c);
        T(c) = X(c);
    });
    exchange(temperature);
    if (variable_conductivity) update_conductivity(temperature);
    compute_gradient(temperature);
    gated::parallel_for("solid_dt_old", 1, KOKKOS_LAMBDA(const int) { st(1) = st(0); });
}

void SolidConduction::face_values(const Kokkos::View<uint32_t *> & faces, const Kokkos::View<rtype *[2]> & out) const {
    const auto cells_of_face = mesh->cells_of_face;
    const auto normals = mesh->face_normals;
    const auto area = mesh->face_area;
    const auto xf = mesh->face_coords;
    const auto xc = mesh->cell_coords;
    const auto k = conductivity;
    const auto T = temperature;
    const auto g = gradient;
    gated::parallel_for("solid_face_values", faces.extent(0), KOKKOS_LAMBDA(const uint32_t r) {
        const uint32_t f = faces(r);
        const int32_t c = cells_of_face(f, 0);
        rtype dn = 0.0_r;
        FOR_I_DIM dn += (xf(f, i) - xc(c, i)) * normals(f, i) / area(f);
        rtype T_t = T(c);
        FOR_I_DIM T_t += g(c, i) * (xf(f, i) - xc(c, i) - dn * normals(f, i) / area(f));
        out(r, 0) = T_t;
        out(r, 1) = k(c) / dn;
    });
}

double SolidConduction::heat_content() const {
    Kokkos::View<double *[1]> e("solid_heat_terms", n_owned);
    const auto C = heat_capacity;
    const auto T = temperature;
    const double scale = settings.heat_capacity_scale;
    gated::parallel_for("solid_heat_terms", n_owned, KOKKOS_LAMBDA(const uint32_t c) {
        e(c, 0) = static_cast<double>(C(c)) * static_cast<double>(T(c)) / scale;
    });
    return exact_sums<1>(e, n_owned, distributed)[0];
}
