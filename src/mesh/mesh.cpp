/**
 * @file mesh.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Mesh class implementation.
 * @version 0.1
 * @date 2023-12-17
 *
 * @copyright Copyright (c) 2023 Matthew Bonanni
 *
 */

#include "mesh.h"
#include "mesh_block.h"
#include "box_tree.h"

#include "input.h"
#include "log.h"

#include <string>
#include <cmath>
#include <algorithm>
#include <limits>
#include <numeric>
#include <numbers>
#include <optional>
#include <iomanip>
#include <sstream>

#include <Kokkos_Core.hpp>

#include "common.h"
#include "boundary.h"
#include "periodic.h"

Mesh::Mesh() {
    // Empty
}

Mesh::~Mesh() {
    // Empty
}

void Mesh::init(const Input & input) {
    std::string type_str = find_value_or<std::string>(input, "mesh", "type", "file");
    set_type(find_option(MESH_TYPES, "mesh.type", type_str,
                                input.contains("mesh") ? line_of(input.at("mesh"), "type") : size_t(0))->second);

    const std::vector<PeriodicPair> periodic = periodic_pairs(input);
    const MeshTransform transform = mesh_transform(input);
    cell_order = cell_numbering_of_input(input);
    h_global_cell_id.clear();
    if (get_type() == MeshType::FROM_FILE) {
        this->init_file(mesh_filename(input), periodic, transform);
        return;
    }
    if (get_type() == MeshType::ANNULUS) {
        init_from_block(annulus_block(input, 0, 1), periodic);
        return;
    }
    uint32_t Nx = find_value_or<uint32_t>(input, "mesh", "Nx", 100);
    uint32_t Ny = find_value_or<uint32_t>(input, "mesh", "Ny", 100);
    rtype Lx = find_real_or(input, "mesh", "Lx", dim::length, 1.0);
    rtype Ly = find_real_or(input, "mesh", "Ly", dim::length, 1.0);
    const Stretching stretching = mesh_stretching(input);
    if constexpr (N_DIM == 3) {
        const uint32_t Nz = find_value_or<uint32_t>(input, "mesh", "Nz", 100);
        const rtype Lz = find_real_or(input, "mesh", "Lz", dim::length, 1.0);
        if (get_type() == MeshType::CARTESIAN_TRI || get_type() == MeshType::WEDGE) {
            throw mesh_type_dimension_error(input, type_str);
        }
        this->init_cart_3d(Nx, Ny, Nz, Lx, Ly, Lz, get_type(), periodic, stretching);
        return;
    }
    if (!periodic.empty() || stretching != Stretching{}) {
        if (get_type() == MeshType::WEDGE && !periodic.empty()) {
            throw InputError({.key = "periodic",
                              .line = line_of(input, "periodic"),
                              .message = "the wedge mesh cannot be periodic",
                              .fix = "Remove [[periodic]], or use type = \"cartesian\"",
                              .docs = "docs/guide/meshes.md#generated-meshes"});
        }
        if (get_type() != MeshType::CARTESIAN && get_type() != MeshType::CARTESIAN_TRI &&
            get_type() != MeshType::WEDGE) {
            throw mesh_type_dimension_error(input, type_str);
        }
        init_from_block(cartesian_2d_block(Nx, Ny, Lx, Ly, get_type(), 0, 1, stretching), periodic);
        return;
    }
    if (get_type() == MeshType::CARTESIAN) {
        this->init_cart(Nx, Ny, Lx, Ly);
    } else if (get_type() == MeshType::CARTESIAN_TRI) {
        this->init_cart_tri(Nx, Ny, Lx, Ly);
    } else if (get_type() == MeshType::WEDGE) {
        this->init_wedge(Nx, Ny, Lx, Ly);
    } else {
        throw mesh_type_dimension_error(input, type_str);
    }
}

namespace {

/**
 * The pair a generated mesh's two opposite zones form, with the mesh's own
 * translation (its length) or angle (the annulus' sweep), or nullopt.
 */
std::optional<Mesh::PeriodicPair> generated_pair(const Input & input, const std::string & a, const std::string & b) {
    const std::string type = find_value_or<std::string>(input, "mesh", "type", "file");
    if (type == "file") return std::nullopt;
    struct Sides {
        const char * low;
        const char * high;
        const char * length;  // empty: the annulus' angle
        size_t axis;
    };
    std::vector<Sides> sides;
    if (type == "annulus") {
        sides = {{"start", "end", "", 0}};
    } else {
        sides = {{"left", "right", "Lx", 0}, {"bottom", "top", "Ly", 1}};
    }
    if constexpr (N_DIM == 3) sides.push_back({"back", "front", "Lz", 2});
    for (const Sides & s : sides) {
        const bool forward = a == s.low && b == s.high;
        if (!forward && !(a == s.high && b == s.low)) continue;
        const rtype sign = forward ? 1.0_r : -1.0_r;
        Mesh::PeriodicPair pair{a, b};
        if (std::string(s.length).empty()) {
            pair.angle = sign * find_real_or(input, "mesh", "angle", dim::angle_degrees, 360.0_r) *
                         rtype(std::numbers::pi / 180.0);
        } else {
            pair.translation[s.axis] = sign * find_real_or(input, "mesh", s.length, dim::length, 1.0_r);
        }
        return pair;
    }
    return std::nullopt;
}

std::string zones_text(const std::vector<std::string> & zones) { return input_detail::toml_text(zones); }

/** @brief A number as TOML writes it, to the precision of rtype. */
std::string number_text(rtype x) {
    std::ostringstream os;
    os << std::setprecision(std::numeric_limits<rtype>::digits10) << x;
    std::string t = os.str();
    if (t.find_first_of(".eEn") == std::string::npos) t += ".0";
    return t;
}

} // namespace

std::vector<Mesh::PeriodicPair> Mesh::periodic_pairs(const Input & input) {
    std::vector<PeriodicPair> pairs;
    if (!contains_optional(input, "periodic")) return pairs;
    const auto entries = find_value<std::vector<Input>>(input, "periodic");
    for (size_t e = 0; e < entries.size(); e++) {
        const Input & entry = entries[e];
        const std::string key = "periodic[" + std::to_string(e) + "]";
        record_reference("periodic.zones", "zones");
        const auto zones = find_value<std::vector<std::string>>(entry, "zones");
        if (zones.size() != 2) {
            throw InputError({.key = key + ".zones",
                              .line = line_of(entry, "zones"),
                              .message = "lists " + logging::count(zones.size(), "zone"),
                              .fix = "Name the two zones the pair joins: zones = [\"A\", \"B\"]",
                              .docs = "docs/guide/meshes.md#periodic-boundaries"});
        }
        const bool rotation = entry.contains("angle");
        const bool translation = entry.contains("translation");
        const std::optional<PeriodicPair> generated = generated_pair(input, zones[0], zones[1]);
        if (rotation && translation) {
            throw InputError({.key = key,
                              .line = line_of(entry, "angle"),
                              .message = "sets both a translation and an angle",
                              .fix = "Keep one: translation for a shift, angle for a rotation",
                              .docs = "docs/guide/meshes.md#periodic-boundaries"});
        }
        if (!rotation && !translation) {
            if (!generated) {
                throw InputError({.key = key,
                                  .line = line_of(entry, "zones"),
                                  .message = "joins " + zones_text(zones) + " by neither a translation nor an angle",
                                  .fix = "Set translation (zone B is zone A shifted by it) or angle (rotated by it); "
                                         "only the opposite sides of a generated mesh need neither",
                                  .docs = "docs/guide/meshes.md#periodic-boundaries"});
            }
            pairs.push_back(*generated);
            continue;
        }
        PeriodicPair pair{zones[0], zones[1]};
        if (translation) {
            const std::vector<rtype> t = find_real_vector(entry, "translation", dim::length);
            if (t.size() != N_DIM) {
                throw InputError({.key = key + ".translation",
                                  .line = line_of(entry, "translation"),
                                  .message = "has " + logging::count(t.size(), "component"),
                                  .fix = "Give " + std::to_string(N_DIM) + " components, one per direction",
                                  .docs = "docs/guide/meshes.md#periodic-boundaries"});
            }
            FOR_I_DIM pair.translation[i] = t[i];
        } else {
            pair.angle = find_real_or(entry, "angle", dim::angle_degrees, 0.0_r) * rtype(std::numbers::pi / 180.0);
            if (pair.angle == 0.0_r) throw InputError("[[periodic]] angle must be nonzero.");
            if (entry.contains("center")) {
                const std::vector<rtype> c = find_real_vector(entry, "center", dim::length);
                if (c.size() != N_DIM) {
                    throw InputError("[[periodic]] center needs " + std::to_string(N_DIM) + " components.");
                }
                FOR_I_DIM pair.center[i] = c[i];
            }
            if (entry.contains("axis")) {
                if constexpr (N_DIM == 2) {
                    throw InputError("[[periodic]] axis: 2D rotations turn about the point center.");
                } else {
                    const std::vector<rtype> a = find_real_vector(entry, "axis", dim::none);
                    if (a.size() != 3) throw InputError("[[periodic]] axis needs 3 components.");
                    for (size_t i = 0; i < 3; i++) pair.axis[i] = a[i];
                }
            }
        }
        if (generated) {
            // Checked against the mesh, then taken from it exactly, so that it
            // runs as if it were left out
            const bool rotates = generated->angle != 0.0_r;
            rtype error = 0.0_r, size = std::abs(generated->angle);
            if (!rotates) {
                size = 0.0_r;
                FOR_I_DIM {
                    error = std::max(error, std::abs(pair.translation[i] - generated->translation[i]));
                    size = std::max(size, std::abs(generated->translation[i]));
                }
            } else {
                error = std::abs(pair.angle - generated->angle);
            }
            if (rotates != rotation || error > periodic_tolerance(size)) {
                std::string value = "translation = [";
                FOR_I_DIM value += (i ? ", " : "") + number_text(generated->translation[i]);
                value += "]";
                if (rotates) {
                    value = "angle = " + number_text((generated->angle > 0.0_r ? 1.0_r : -1.0_r) *
                                                     find_real_or(input, "mesh", "angle", dim::angle_degrees, 360.0_r));
                }
                throw InputError({.key = key + (rotation ? ".angle" : ".translation"),
                                  .line = line_of(entry, rotation ? "angle" : "translation"),
                                  .message = "does not match the generated mesh, whose zones " + zones_text(zones) +
                                             " are joined by " + value,
                                  .fix = "Set " + value + ", or leave it out: the mesh gives it",
                                  .docs = "docs/guide/meshes.md#periodic-boundaries"});
            }
            pair.translation = generated->translation;
            pair.angle = generated->angle;
        }
        pairs.push_back(pair);
    }
    return pairs;
}

MeshType Mesh::get_type() const {
    return type;
}

void Mesh::set_type(MeshType type_in) {
    this->type = type_in;
}

uint32_t Mesh::n_face_zones() const {
    return static_cast<uint32_t>(m_face_zones.size());
}

std::vector<FaceZone> * Mesh::face_zones() {
    return &m_face_zones;
}

FaceZone * Mesh::get_face_zone(const std::string& name) {
    for (uint32_t i = 0; i < n_face_zones(); ++i) {
        if (m_face_zones[i].get_name() == name) {
            return &(m_face_zones[i]);
        }
    }
    return nullptr;
}

CellType Mesh::h_cell_type(uint32_t i_cell) const {
    if constexpr (N_DIM == 3) {
        switch (h_n_nodes_of_cell(i_cell)) {
            case 4: return CellType::TETRAHEDRON;
            case 5: return CellType::PYRAMID;
            case 6: return CellType::PRISM;
            case 8: return CellType::HEXAHEDRON;
            default: throw std::runtime_error("Unknown cell type.");
        }
    }
    if (h_n_nodes_of_cell(i_cell) == 4) {
        return CellType::QUAD;
    } else if (h_n_nodes_of_cell(i_cell) == 3) {
        return CellType::TRIANGLE;
    } else {
        throw std::runtime_error("Unknown cell type.");
    }
}

uint32_t Mesh::h_n_nodes_of_cell(uint32_t i_cell) const {
    return h_offsets_nodes_of_cell(i_cell + 1) - h_offsets_nodes_of_cell(i_cell);
}

uint32_t Mesh::h_n_faces_of_cell(uint32_t i_cell) const {
    return h_offsets_faces_of_cell(i_cell + 1) - h_offsets_faces_of_cell(i_cell);
}

uint32_t Mesh::h_n_nodes_of_face(uint32_t i_face) const {
    return h_offsets_nodes_of_face(i_face + 1) - h_offsets_nodes_of_face(i_face);
}

uint32_t Mesh::h_node_of_cell(uint32_t i_cell, uint32_t i_node_local) const {
    return h_nodes_of_cell(h_offsets_nodes_of_cell(i_cell) + i_node_local);
}

uint32_t Mesh::h_face_of_cell(uint32_t i_cell, uint32_t i_face_local) const {
    return h_faces_of_cell(h_offsets_faces_of_cell(i_cell) + i_face_local);
}

uint32_t Mesh::h_node_of_face(uint32_t i_face, uint32_t i_node_local) const {
    return h_nodes_of_face(h_offsets_nodes_of_face(i_face) + i_node_local);
}

void Mesh::h_neighbors_of_cell_helper(uint32_t i_cell, uint8_t n_order, std::vector<uint32_t> & neighbors) const {
    // Warning: results are not sorted and may contain duplicates
    // List will contain the current cv and its neighbors up to n_neighbors graph distance

    // Add the current cv to the list
    neighbors.push_back(i_cell);

    if (n_order == 0) {
        // Base case - no more neighbors to add
        return;
    } else {
        // Iterate over the neighbors of the current cv, and call the function recursively
        for (uint8_t i_face_local = 0; i_face_local < h_n_faces_of_cell(i_cell); ++i_face_local) {
            uint32_t i_face = h_face_of_cell(i_cell, i_face_local);
            int32_t i_cell_0 = h_cells_of_face(i_face, 0);
            int32_t i_cell_1 = h_cells_of_face(i_face, 1);
            if (i_cell_1 == -1) {
                // This is a boundary face, so skip it
                continue;
            } else {
                // Recursively call the function for the neighbor cv
                if (i_cell_0 == static_cast<int32_t>(i_cell)) {
                    h_neighbors_of_cell_helper(static_cast<uint32_t>(i_cell_1), n_order - 1, neighbors);
                } else {
                    h_neighbors_of_cell_helper(static_cast<uint32_t>(i_cell_0), n_order - 1, neighbors);
                }
            }
        }
    }
}

void Mesh::h_neighbors_of_cell(uint32_t i_cell, uint8_t n_order, std::vector<uint32_t> & neighbors) const {
    // Get the neighbors, unsorted and with duplicates
    h_neighbors_of_cell_helper(i_cell, n_order, neighbors);
    
    // Sort and remove duplicates
    std::sort(neighbors.begin(), neighbors.end());
    neighbors.erase(std::unique(neighbors.begin(), neighbors.end()), neighbors.end());
}

AxisymmetricCell axisymmetric_cell(const std::vector<std::array<rtype, N_DIM>> & nodes) {
    // Fan triangles from the first node; int y, int (x - x0) y and int y^2
    // are exact with the edge-midpoint rule for each triangle
    const size_t n = nodes.size();
    const double x0 = double(nodes[0][0]), y0 = double(nodes[0][1]);
    double I_y = 0.0, I_xy = 0.0, I_yy = 0.0;
    for (size_t k = 1; k + 1 < n; k++) {
        const double xa = double(nodes[k][0]) - x0, ya = double(nodes[k][1]);
        const double xb = double(nodes[k + 1][0]) - x0, yb = double(nodes[k + 1][1]);
        const double area = 0.5 * std::abs(xa * (yb - y0) - xb * (ya - y0));
        I_y += area * (y0 + ya + yb) / 3.0;
        const double mx[3] = {0.5 * xa, 0.5 * (xa + xb), 0.5 * xb};
        const double my[3] = {0.5 * (y0 + ya), 0.5 * (ya + yb), 0.5 * (yb + y0)};
        for (int m = 0; m < 3; m++) {
            I_xy += area / 3.0 * mx[m] * my[m];
            I_yy += area / 3.0 * my[m] * my[m];
        }
    }
    return {I_y, {x0 + I_xy / I_y, I_yy / I_y}};
}

void Mesh::make_axisymmetric() {
    if constexpr (N_DIM != 2) {
        throw std::runtime_error("Axisymmetric flows need the 2D solver.");
    } else {
        rtype y_extent = 0.0, y_min = std::numeric_limits<rtype>::max();
        for (uint32_t n = 0; n < n_nodes; n++) {
            y_extent = std::max(y_extent, std::abs(h_node_coords(n, 1)));
            y_min = std::min(y_min, h_node_coords(n, 1));
        }
        if (y_min < -precision_tol(1e-10, 1e-5) * y_extent) {
            throw std::runtime_error("physics.axisymmetric: the mesh must lie in y >= 0, as y is the radius, but a "
                                     "node is at y = " + logging::real(double(y_min)) +
                                     ". Move the mesh so the axis is at y = 0 ([mesh.transform] translate). See "
                                     "docs/input.md#axisymmetric-flows.");
        }
        cell_measure = Kokkos::View<rtype *>("cell_measure", n_cells);
        face_measure = Kokkos::View<rtype *>("face_measure", n_faces);
        h_cell_measure = Kokkos::create_mirror_view(cell_measure);
        h_face_measure = Kokkos::create_mirror_view(face_measure);
        cell_covariance = Kokkos::View<rtype *[3]>("cell_covariance", n_cells);
        h_cell_covariance = Kokkos::create_mirror_view(cell_covariance);
        std::vector<std::array<rtype, N_DIM>> nodes;
        for (uint32_t c = 0; c < n_cells; c++) {
            const uint32_t n = h_n_nodes_of_cell(c);
            nodes.resize(n);
            for (uint32_t k = 0; k < n; k++) FOR_I_DIM nodes[k][i] = h_node_coords(h_node_of_cell(c, k), i);
            const AxisymmetricCell cell = axisymmetric_cell(nodes);
            const double I_y = cell.measure, xc = cell.centroid[0], yc = cell.centroid[1];
            const double x0 = double(nodes[0][0]), y0 = double(nodes[0][1]);
            h_cell_measure(c) = rtype(I_y);
            h_cell_coords(c, 0) = rtype(xc);
            h_cell_coords(c, 1) = rtype(yc);
            // Second moments: cubic integrands, a 3 x 3 collapsed Gauss rule (exact to degree 4)
            const double g[3] = {0.5 - 0.5 * std::sqrt(0.6), 0.5, 0.5 + 0.5 * std::sqrt(0.6)};
            const double w[3] = {5.0 / 18.0, 8.0 / 18.0, 5.0 / 18.0};
            double C[3] = {0.0, 0.0, 0.0};
            for (uint32_t k = 1; k + 1 < n; k++) {
                const uint32_t a = h_node_of_cell(c, k), b = h_node_of_cell(c, k + 1);
                const double ax = double(h_node_coords(a, 0)) - x0, ay = double(h_node_coords(a, 1)) - y0;
                const double bx = double(h_node_coords(b, 0)) - x0, by = double(h_node_coords(b, 1)) - y0;
                const double det = std::abs(ax * by - ay * bx);
                for (int i = 0; i < 3; i++) {
                    for (int j = 0; j < 3; j++) {
                        const double s = g[i], t = g[j] * (1.0 - s);
                        const double weight = w[i] * w[j] * (1.0 - s) * det;
                        const double dx = x0 + s * ax + t * bx - xc, y = y0 + s * ay + t * by, dy = y - yc;
                        C[0] += weight * y * dx * dx;
                        C[1] += weight * y * dx * dy;
                        C[2] += weight * y * dy * dy;
                    }
                }
            }
            for (int m = 0; m < 3; m++) h_cell_covariance(c, m) = rtype(C[m] / I_y);
        }
        for (uint32_t f = 0; f < n_faces; f++) {
            h_face_measure(f) = h_face_area(f) * std::max(h_face_coords(f, 1), rtype(0));
        }
        if (curved_geometry) revolve_curved();
        axisymmetric = true;
    }
}

void Mesh::revolve_curved() {
    const curved::Geometry & geometry = *curved_geometry;
    std::vector<curved::Vec3> x;
    std::vector<double> w;
    for (uint32_t c = 0; c < n_cells; c++) {
        if (!geometry.cell_is_curved(c)) continue;
        // Second moments times r: cubic integrands
        geometry.cell_rule(c, 3, x, w);
        double I_y = 0.0, m[2] = {0.0, 0.0};
        for (size_t q = 0; q < w.size(); q++) {
            const double wr = w[q] * x[q][1];
            I_y += wr;
            m[0] += wr * x[q][0];
            m[1] += wr * x[q][1];
        }
        const double xc = m[0] / I_y, yc = m[1] / I_y;
        double C[3] = {0.0, 0.0, 0.0};
        for (size_t q = 0; q < w.size(); q++) {
            const double wr = w[q] * x[q][1], dx = x[q][0] - xc, dy = x[q][1] - yc;
            C[0] += wr * dx * dx;
            C[1] += wr * dx * dy;
            C[2] += wr * dy * dy;
        }
        h_cell_measure(c) = rtype(I_y);
        h_cell_coords(c, 0) = rtype(xc);
        h_cell_coords(c, 1) = rtype(yc);
        for (int k = 0; k < 3; k++) h_cell_covariance(c, k) = rtype(C[k] / I_y);
    }
    for (uint32_t f = 0; f < n_faces; f++) {
        if (geometry.face_is_curved(f)) h_face_measure(f) = rtype(geometry.revolved_area(f));
    }
}

void Mesh::compute_face_areas() {
    for (uint32_t i_face = 0; i_face < n_faces; ++i_face) {
        uint32_t i_node_0 = h_node_of_face(i_face, 0);
        uint32_t i_node_1 = h_node_of_face(i_face, 1);
        h_face_area(i_face) = static_cast<rtype>(std::sqrt(std::pow(h_node_coords(i_node_1, 0) -
                                                 h_node_coords(i_node_0, 0), 2) +
                                        std::pow(h_node_coords(i_node_1, 1) -
                                                 h_node_coords(i_node_0, 1), 2)));
    }
}

void Mesh::compute_face_normals() {
    for (uint32_t i_face = 0; i_face < n_faces; ++i_face) {
        // Compute normal with area magnitude
        uint32_t i_node_0 = h_node_of_face(i_face, 0);
        uint32_t i_node_1 = h_node_of_face(i_face, 1);
        rtype x0 = h_node_coords(i_node_0, 0);
        rtype y0 = h_node_coords(i_node_0, 1);
        rtype x1 = h_node_coords(i_node_1, 0);
        rtype y1 = h_node_coords(i_node_1, 1);
        rtype dx = x1 - x0;
        rtype dy = y1 - y0;
        rtype mag = std::sqrt(dx * dx + dy * dy);
        h_face_normals(i_face, 0) =  dy / mag * h_face_area(i_face);
        h_face_normals(i_face, 1) = -dx / mag * h_face_area(i_face);

        // Flip normal if it points into cell 0
        // (shouln't be necessary for meshes generated by this class,
        // but just in case, for example if the mesh is read from a file)
        int32_t i_cell_0 = h_cells_of_face(i_face, 0);
        rtype x_cell_0 = h_cell_coords(i_cell_0, 0);
        rtype y_cell_0 = h_cell_coords(i_cell_0, 1);
        rtype x_face_centroid = 0.5_r * (x0 + x1);
        rtype y_face_centroid = 0.5_r * (y0 + y1);
        rtype dx_cell_0 = x_face_centroid - x_cell_0;
        rtype dy_cell_0 = y_face_centroid - y_cell_0;
        rtype dot = dx_cell_0 * h_face_normals(i_face, 0) +
                    dy_cell_0 * h_face_normals(i_face, 1);
        if (dot < 0) {
            h_face_normals(i_face, 0) *= -1;
            h_face_normals(i_face, 1) *= -1;
        }
    }
}

void Mesh::compute_face_centroids() {
    for (uint32_t i_face = 0; i_face < n_faces; ++i_face) {
        uint32_t i_node_0 = h_node_of_face(i_face, 0);
        uint32_t i_node_1 = h_node_of_face(i_face, 1);
        FOR_I_DIM {
            h_face_coords(i_face, i) = 0.5_r * (h_node_coords(i_node_0, i) + h_node_coords(i_node_1, i));
        }
    }
}

std::vector<uint32_t> Mesh::cells_by_global_id() const {
    std::vector<uint32_t> order(n_cells);
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return h_global_cell(a) < h_global_cell(b); });
    return order;
}

uint8_t Mesh::shift_index(const std::array<int8_t, 3> & lattice) {
    for (size_t i = 0; i < shift_lattice.size(); i++) {
        if (shift_lattice[i] == lattice) return static_cast<uint8_t>(i);
    }
    if (shift_lattice.size() == 256) throw std::runtime_error("Mesh: too many periodic translations.");
    shift_lattice.push_back(lattice);
    return static_cast<uint8_t>(shift_lattice.size() - 1);
}

namespace {

/** @brief The cells of every node key and, if periodic, their node of that key (CSR, cells by global id). */
struct KeyCells {
    bool periodic;
    std::vector<uint32_t> by_global_id, offsets, cells, nodes;

    explicit KeyCells(const Mesh & m) : periodic(!m.h_node_key.empty()), by_global_id(m.cells_by_global_id()) {
        offsets.assign(m.n_nodes + 1, 0);
        for (uint32_t c = 0; c < m.n_cells; c++) {
            for (uint32_t k = 0; k < m.h_n_nodes_of_cell(c); k++) offsets[key(m, m.h_node_of_cell(c, k)) + 1]++;
        }
        for (uint32_t n = 0; n < m.n_nodes; n++) offsets[n + 1] += offsets[n];
        cells.resize(offsets[m.n_nodes]);
        if (periodic) nodes.resize(offsets[m.n_nodes]);
        std::vector<uint32_t> fill(offsets.begin(), offsets.end() - 1);
        for (uint32_t c : by_global_id) {
            for (uint32_t k = 0; k < m.h_n_nodes_of_cell(c); k++) {
                const uint32_t n = m.h_node_of_cell(c, k);
                const uint32_t i = fill[key(m, n)]++;
                cells[i] = c;
                if (periodic) nodes[i] = n;
            }
        }
    }
    uint32_t key(const Mesh & m, uint32_t n) const { return periodic ? m.h_node_key[n] : n; }
};

std::array<int8_t, 3> lattice_offset(const Mesh & m, uint32_t a, uint32_t b) {
    std::array<int8_t, 3> lattice;
    for (size_t j = 0; j < 3; j++) lattice[j] = m.h_node_lattice[a][j] - m.h_node_lattice[b][j];
    return lattice;
}

} // namespace

void Mesh::compute_periodic_shifts() {
    // Meshes built without periodic pairs
    if (shift_lattice.empty()) shift_lattice.assign(1, {0, 0, 0});
    if (h_face_shift.extent(0) != n_faces) {
        face_shift = Kokkos::View<uint8_t *>("face_shift", n_faces);
        h_face_shift = Kokkos::create_mirror_view(face_shift);
        Kokkos::deep_copy(h_face_shift, 0);
    }
    // Cells sharing a node key with each cell, with the translation that brings them next to it: L(a) - L(b) for
    // the cell's node a and the other's node b. Rows of new translations numbered visiting cells by global id, as
    // for the faces
    if (!h_node_key.empty()) {
        const KeyCells keys(*this);
        std::vector<uint64_t> seen(n_cells, ~uint64_t(0));  // the last (cell << 8 | shift) each cell was seen with
        for (uint32_t c : keys.by_global_id) {
            bool two_shifts = false;
            for (uint32_t k = 0; k < h_n_nodes_of_cell(c); k++) {
                const uint32_t a = h_node_of_cell(c, k);
                for (uint32_t i = keys.offsets[keys.key(*this, a)]; i < keys.offsets[keys.key(*this, a) + 1]; i++) {
                    const uint32_t other = keys.cells[i];
                    const uint8_t shift = shift_index(lattice_offset(*this, a, keys.nodes[i]));
                    if (other == c && shift == 0) continue;
                    if (other == c) {
                        throw std::runtime_error("Mesh: a cell touches itself across a periodic boundary; periodic "
                                                 "directions need at least 3 cells.");
                    }
                    const uint64_t entry = uint64_t(c) << 8 | shift;
                    if (seen[other] == entry) continue;
                    if (seen[other] >> 8 == c) two_shifts = true;
                    seen[other] = entry;
                }
            }
            if (two_shifts) {
                throw std::runtime_error("Mesh: two cells touch both directly and across a periodic boundary; "
                                         "periodic directions need at least 3 cells.");
            }
        }
    }
    shifts = Kokkos::View<rtype *[N_DIM]>("shifts", shift_lattice.size());
    h_shifts = Kokkos::create_mirror_view(shifts);
    shift_rotations = Kokkos::View<rtype *[N_DIM][N_DIM]>("shift_rotations", is_rotational() ? shift_lattice.size() : 0);
    h_shift_rotations = Kokkos::create_mirror_view(shift_rotations);
    for (size_t r = 0; r < shift_lattice.size(); r++) {
        const std::array<int, 3> L = {shift_lattice[r][0], shift_lattice[r][1], shift_lattice[r][2]};
        double Q[3][3], t[3];
        periodic_lattice_map(periodic_translations, periodic_rotation, L, Q, t);
        FOR_I_DIM {
            h_shifts(r, i) = static_cast<rtype>(t[i]);
            if (is_rotational()) {
                for (uint8_t j = 0; j < N_DIM; j++) h_shift_rotations(r, i, j) = static_cast<rtype>(Q[i][j]);
            }
        }
    }
    Kokkos::deep_copy(shifts, h_shifts);
    Kokkos::deep_copy(shift_rotations, h_shift_rotations);
    Kokkos::deep_copy(face_shift, h_face_shift);
}

const VertexNeighbors & Mesh::vertex_neighbors() const {
    if (!m_vertex_neighbors) m_vertex_neighbors = build_vertex_neighbors();
    return *m_vertex_neighbors;
}

const BoxTree & Mesh::cell_tree() const {
    if (!m_cell_tree) m_cell_tree = std::make_shared<const BoxTree>(cell_boxes(*this, n_cells));
    return *m_cell_tree;
}

VertexNeighbors Mesh::build_vertex_neighbors() const {
    const KeyCells keys(*this);
    auto row = [&](uint32_t a, uint32_t b) {
        const auto found = std::find(shift_lattice.begin(), shift_lattice.end(), lattice_offset(*this, a, b));
        if (found == shift_lattice.end()) throw std::logic_error("Mesh: a vertex neighbor's periodic shift has no row.");
        return static_cast<uint8_t>(found - shift_lattice.begin());
    };
    // Neighbors as (cell << 8 | shift row), counted, then written into the views
    std::vector<uint64_t> nb;
    std::vector<uint64_t> seen;  // the last (cell << 8 | shift) each neighbor entered for
    // Unsorted, each neighbor once (compute_periodic_shifts rejected cells seen with two shifts)
    auto neighbors = [&](uint32_t c) {
        nb.clear();
        for (uint32_t k = 0; k < h_n_nodes_of_cell(c); k++) {
            const uint32_t a = h_node_of_cell(c, k);
            for (uint32_t i = keys.offsets[keys.key(*this, a)]; i < keys.offsets[keys.key(*this, a) + 1]; i++) {
                const uint32_t other = keys.cells[i];
                const uint32_t b = keys.periodic ? keys.nodes[i] : a;
                const uint8_t shift = a != b ? row(a, b) : 0;
                if (other == c && shift == 0) continue;
                const uint64_t entry = uint64_t(c) << 8 | shift;
                if (seen[other] >> 8 == c) continue;
                seen[other] = entry;
                nb.push_back(uint64_t(other) << 8 | shift);
            }
        }
    };
    VertexNeighbors v;
    v.offsets = Kokkos::View<uint32_t *>("offsets_cells_of_cell", n_cells + 1);
    v.h_offsets = Kokkos::create_mirror_view(v.offsets);
    v.h_offsets(0) = 0;
    seen.assign(n_cells, ~uint64_t(0));
    bool shifted = false;
    for (uint32_t c = 0; c < n_cells; c++) {
        neighbors(c);
        v.h_offsets(c + 1) = v.h_offsets(c) + static_cast<uint32_t>(nb.size());
        for (const uint64_t e : nb) shifted = shifted || (e & 0xff) != 0;
    }
    v.cells = Kokkos::View<uint32_t *>("cells_of_cell", v.h_offsets(n_cells));
    v.shift.rows = Kokkos::View<uint8_t *>("cells_of_cell_shift", shifted ? v.h_offsets(n_cells) : 0);
    v.h_cells = Kokkos::create_mirror_view(v.cells);
    v.h_shift.rows = Kokkos::create_mirror_view(v.shift.rows);
    seen.assign(n_cells, ~uint64_t(0));
    for (uint32_t c = 0; c < n_cells; c++) {
        neighbors(c);
        // By global id, so that neighbor order does not depend on the local numbering
        if (!h_global_cell_id.empty()) {
            std::sort(nb.begin(), nb.end(), [&](uint64_t a, uint64_t b) {
                return std::make_pair(h_global_cell(static_cast<uint32_t>(a >> 8)), a & 0xff) <
                       std::make_pair(h_global_cell(static_cast<uint32_t>(b >> 8)), b & 0xff);
            });
        } else {
            std::sort(nb.begin(), nb.end());
        }
        for (size_t i = 0; i < nb.size(); i++) {
            v.h_cells(v.h_offsets(c) + i) = static_cast<uint32_t>(nb[i] >> 8);
            if (shifted) v.h_shift.rows(v.h_offsets(c) + i) = nb[i] & 0xff;
        }
    }
    Kokkos::deep_copy(v.offsets, v.h_offsets);
    Kokkos::deep_copy(v.cells, v.h_cells);
    Kokkos::deep_copy(v.shift.rows, v.h_shift.rows);
    return v;
}

void Mesh::h_forward(const uint32_t s, const rtype * x, rtype * y) const {
    FOR_I_DIM y[i] = x[i];
    if (is_rotational()) {
        rtype r[N_DIM];
        FOR_I_DIM {
            r[i] = 0.0_r;
            for (uint8_t j = 0; j < N_DIM; j++) r[i] += h_shift_rotations(s, i, j) * x[j];
        }
        FOR_I_DIM y[i] = r[i];
    }
    FOR_I_DIM y[i] = y[i] + h_shifts(s, i);
}

void Mesh::h_backward(const uint32_t s, const rtype * x, rtype * y) const {
    rtype d[N_DIM];
    FOR_I_DIM d[i] = x[i] - h_shifts(s, i);
    FOR_I_DIM y[i] = d[i];
    if (!is_rotational()) return;
    FOR_I_DIM {
        y[i] = 0.0_r;
        for (uint8_t j = 0; j < N_DIM; j++) y[i] += h_shift_rotations(s, j, i) * d[j];
    }
}

std::array<rtype, N_DIM> Mesh::h_face_point(const uint32_t f, const uint32_t c) const {
    std::array<rtype, N_DIM> x;
    FOR_I_DIM x[i] = h_face_coords(f, i);
    if (h_cells_of_face(f, 1) != int32_t(c)) return x;
    std::array<rtype, N_DIM> y;
    h_backward(h_face_shift(f), x.data(), y.data());
    return y;
}

std::array<rtype, N_DIM> Mesh::h_face_normal(const uint32_t f, const uint32_t c) const {
    std::array<rtype, N_DIM> n;
    FOR_I_DIM n[i] = h_face_normals(f, i);
    const uint32_t s = h_face_shift(f);
    if (h_cells_of_face(f, 1) != int32_t(c) || !h_rotated_row(s)) return n;
    std::array<rtype, N_DIM> m;
    FOR_I_DIM {
        m[i] = 0.0_r;
        for (uint8_t j = 0; j < N_DIM; j++) m[i] += h_shift_rotations(s, j, i) * n[j];
    }
    return m;
}

void Mesh::copy_host_to_device() {
    Kokkos::deep_copy(node_coords, h_node_coords);
    Kokkos::deep_copy(cell_coords, h_cell_coords);
    Kokkos::deep_copy(cell_volume, h_cell_volume);
    Kokkos::deep_copy(face_area, h_face_area);
    if (axisymmetric) {
        Kokkos::deep_copy(cell_measure, h_cell_measure);
        Kokkos::deep_copy(face_measure, h_face_measure);
        Kokkos::deep_copy(cell_covariance, h_cell_covariance);
    }
    Kokkos::deep_copy(face_normals, h_face_normals);
    Kokkos::deep_copy(face_coords, h_face_coords);
    Kokkos::deep_copy(nodes_of_cell, h_nodes_of_cell);
    Kokkos::deep_copy(offsets_nodes_of_cell, h_offsets_nodes_of_cell);
    Kokkos::deep_copy(faces_of_cell, h_faces_of_cell);
    Kokkos::deep_copy(offsets_faces_of_cell, h_offsets_faces_of_cell);
    Kokkos::deep_copy(nodes_of_face, h_nodes_of_face);
    Kokkos::deep_copy(offsets_nodes_of_face, h_offsets_nodes_of_face);
    Kokkos::deep_copy(cells_of_face, h_cells_of_face);
    Kokkos::deep_copy(shifts, h_shifts);
    Kokkos::deep_copy(shift_rotations, h_shift_rotations);
    Kokkos::deep_copy(face_shift, h_face_shift);
    for (auto & zone : m_face_zones) {
        zone.copy_host_to_device();
    }
    for (auto & zone : m_cell_zones) {
        zone.copy_host_to_device();
    }
}

namespace {

/**
 * @brief Bytes of v that a device build frees when the mesh drops it but a
 *        host build keeps: there its host mirror h is the same allocation, and
 *        no kernel holds a view of its own (the two handles are all there are).
 */
template <typename View, typename Mirror>
uint64_t kept_on_the_host(const View & v, const Mirror & h) {
    if (!v.is_allocated() || v.data() != h.data() || v.use_count() != 2) return 0;
    return uint64_t(v.span()) * sizeof(typename View::value_type);
}

} // namespace

void Mesh::release_setup_data() {
    released_on_devices = kept_on_the_host(node_coords, h_node_coords) +
                          kept_on_the_host(nodes_of_cell, h_nodes_of_cell) +
                          kept_on_the_host(offsets_nodes_of_cell, h_offsets_nodes_of_cell) +
                          kept_on_the_host(nodes_of_face, h_nodes_of_face) +
                          kept_on_the_host(offsets_nodes_of_face, h_offsets_nodes_of_face);
    for (const auto & zone : m_face_zones) released_on_devices += kept_on_the_host(zone.faces, zone.h_faces);
    node_coords = {};
    nodes_of_cell = {};
    offsets_nodes_of_cell = {};
    nodes_of_face = {};
    offsets_nodes_of_face = {};
    m_vertex_neighbors.reset();
    m_cell_tree.reset();
    for (auto & zone : m_face_zones) zone.faces = {};
}

void Mesh::copy_device_to_host() {
    Kokkos::deep_copy(h_node_coords, node_coords);
    Kokkos::deep_copy(h_cell_coords, cell_coords);
    Kokkos::deep_copy(h_cell_volume, cell_volume);
    Kokkos::deep_copy(h_face_area, face_area);
    if (axisymmetric) {
        Kokkos::deep_copy(h_cell_measure, cell_measure);
        Kokkos::deep_copy(h_face_measure, face_measure);
    }
    Kokkos::deep_copy(h_face_normals, face_normals);
    Kokkos::deep_copy(h_face_coords, face_coords);
    Kokkos::deep_copy(h_nodes_of_cell, nodes_of_cell);
    Kokkos::deep_copy(h_offsets_nodes_of_cell, offsets_nodes_of_cell);
    Kokkos::deep_copy(h_faces_of_cell, faces_of_cell);
    Kokkos::deep_copy(h_offsets_faces_of_cell, offsets_faces_of_cell);
    Kokkos::deep_copy(h_nodes_of_face, nodes_of_face);
    Kokkos::deep_copy(h_offsets_nodes_of_face, offsets_nodes_of_face);
    Kokkos::deep_copy(h_cells_of_face, cells_of_face);
    Kokkos::deep_copy(h_shifts, shifts);
    Kokkos::deep_copy(h_shift_rotations, shift_rotations);
    Kokkos::deep_copy(h_face_shift, face_shift);
    for (auto & zone : m_face_zones) {
        zone.copy_device_to_host();
    }
    for (auto & zone : m_cell_zones) {
        zone.copy_device_to_host();
    }
}

void Mesh::init_box(uint32_t nx, uint32_t ny, rtype Lx, rtype Ly, bool triangles, bool wedge) {
    const rtype dx = Lx / static_cast<rtype>(nx);
    const rtype dy = Ly / static_cast<rtype>(ny);
    std::vector<std::array<rtype, N_DIM>> nodes;
    nodes.reserve(size_t(nx + 1) * (ny + 1));
    for (uint32_t i = 0; i < nx + 1; ++i) {
        for (uint32_t j = 0; j < ny + 1; ++j) {
            std::array<rtype, 2> x = {static_cast<rtype>(i) * dx, static_cast<rtype>(j) * dy};
            if (wedge) x = wedge_node(x[0], x[1], Ly);
            std::array<rtype, N_DIM> p{};
            p[0] = x[0];
            p[1] = x[1];
            nodes.push_back(p);
        }
    }
    auto node = [&](uint32_t i, uint32_t j) { return i * (ny + 1) + j; };
    CellNodes cells;
    cells.offsets.reserve(size_t(nx) * ny * (triangles ? 2u : 1u) + 1);
    cells.nodes.reserve(size_t(nx) * ny * (triangles ? 6u : 4u));
    for (uint32_t ic = 0; ic < nx; ++ic) {
        for (uint32_t jc = 0; jc < ny; ++jc) {
            const uint32_t tr = node(ic + 1, jc + 1), tl = node(ic, jc + 1);
            const uint32_t bl = node(ic, jc), br = node(ic + 1, jc);
            if (triangles) {
                cells.add(std::array{br, tr, bl});
                cells.add(std::array{tl, bl, tr});
            } else {
                cells.add(std::array{tr, tl, bl, br});
            }
        }
    }
    std::vector<BoundaryFace> boundary_faces;
    for (uint32_t i = 0; i < nx; ++i) {
        boundary_faces.push_back({{node(i, 0), node(i + 1, 0)}, "bottom"});
        boundary_faces.push_back({{node(i + 1, ny), node(i, ny)}, "top"});
    }
    for (uint32_t j = 0; j < ny; ++j) {
        boundary_faces.push_back({{node(nx, j), node(nx, j + 1)}, "right"});
        boundary_faces.push_back({{node(0, j + 1), node(0, j)}, "left"});
    }
    init_from_connectivity(std::move(nodes), std::move(cells), boundary_faces, "unassigned", PeriodicNodes());
}

void Mesh::init_cart(uint32_t nx, uint32_t ny, rtype Lx, rtype Ly) {
    init_box(nx, ny, Lx, Ly, false, false);
}

void Mesh::init_cart_tri(uint32_t nx, uint32_t ny, rtype Lx, rtype Ly) {
    init_box(nx, ny, Lx, Ly, true, false);
}

void Mesh::init_wedge(uint32_t nx, uint32_t ny, rtype Lx, rtype Ly) {
    init_box(nx, ny, Lx, Ly, false, true);
}
