/**
 * @file probes.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief [[probes]]: samples of the solution on points and curves.
 * @version 0.2
 * @date 2026-10-15
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include "probes.h"
#include "data_writer.h"
#include "gated.h"
#include "probe_cells.h"
#include "probe_fluxes.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <exception>
#include <filesystem>
#include <iomanip>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <regex>
#include <sstream>
#include <unordered_map>

#include <Kokkos_BitManipulation.hpp>

#include "comm.h"
#include "device_comm.h"
#include "diagnostic_code.h"
#include "region_mesh.h"
#include "common_io.h"
#include "field_units.h"
#include "inflow_plane.h"
#include "file_format.h"
#include "input.h"
#include "log.h"
#include "provenance.h"
#include "json.h"
#include "lagrange.h"
#include "node_projection.h"
#include "region_input.h"
#include "region_motion.h"
#include "run_log.h"
#include "snapshot_block.h"
#include "viscous_flux.h"

#ifdef Mallard_HAS_HDF5
#include "hdf5_util.h"
#endif

namespace {

using Reduction = Probes::Reduction;

template <typename T>
Kokkos::View<T *> to_device(const std::vector<T> & v, const char * label) {
    Kokkos::View<T *> d(label, v.size());
    Kokkos::deep_copy(d, Kokkos::View<const T *, Kokkos::HostSpace>(v.data(), v.size()));
    return d;
}

void make_parent(const std::string & file) { create_parent_directories("the probe file", file); }

/** @brief A CSV file with a header of columns and their units, or the end of an existing one (resume). */
std::shared_ptr<std::ofstream> open_csv(const std::string & file, bool resume,
                                        const std::vector<std::pair<std::string, Dimension>> & columns) {
    if (!output_files_enabled()) return std::make_shared<std::ofstream>();
    make_parent(file);
    resume = resume && std::filesystem::exists(file) && std::filesystem::file_size(file) > 0;
    auto out = std::make_shared<std::ofstream>(file, resume ? std::ios::app : std::ios::trunc);
    if (!out->good()) throw cannot_write("the probe file", file);
    if (!resume) {
        std::vector<Dimension> units;
        for (size_t i = 0; i < columns.size(); i++) {
            *out << (i ? "," : "") << columns[i].first;
            units.push_back(columns[i].second);
        }
        *out << "\n" << field_units::csv_line(units) << "\n";
    }
    return out;
}

/**
 * @brief Runs f, the file work of rank 0, so that every rank throws if it
 *        throws and none waits in a later collective. Ranks that each run
 *        alone (not distributed) do not communicate.
 */
template <typename F>
void on_root(bool distributed, F && f) {
    std::exception_ptr error;
    if (comm::is_root()) {
        try {
            f();
        } catch (...) {
            error = std::current_exception();
        }
    }
    const uint32_t failed = distributed ? comm::allreduce(uint32_t(error != nullptr), comm::Op::MAX) : 0;
    if (error) std::rethrow_exception(error);
    if (failed) throw std::runtime_error("[[probes]]: rank 0 could not set up the probe files.");
}

const std::unordered_map<std::string, Reduction> REDUCTIONS = {
    {"integral", Reduction::INTEGRAL}, {"mean", Reduction::MEAN}, {"favre", Reduction::FAVRE},
    {"min", Reduction::MIN},           {"max", Reduction::MAX},   {"rms", Reduction::RMS},
    {"moment", Reduction::MOMENT}};

/** @brief A share of a region outside the domain small enough to be the cell fractions' error: no warning. */
constexpr double CLIPPED_SHARE = 1e-3;

/** @brief The units of a filled region's volume (2D: area; axisymmetric: volume per radian), for messages. */
const char * volume_units(const bool revolved) { return N_DIM == 3 ? "m^3" : revolved ? "m^3 rad^-1" : "m^2"; }

/** @brief The dimensions of a filled region's volume and of its surface. */
Dimension volume_dimension(const bool revolved) {
    return dim::of(0, N_DIM == 3 || revolved ? 3 : 2, 0, 0, 0, N_DIM == 2 && revolved ? -1 : 0);
}
Dimension surface_dimension(const bool revolved) {
    return dim::of(0, N_DIM == 3 || revolved ? 2 : 1, 0, 0, 0, N_DIM == 2 && revolved ? -1 : 0);
}

/** @brief The names of a filled region's measures: volume and surface_area, or in 2D area and perimeter. */
std::pair<const char *, const char *> measure_names(const bool revolved) {
    return N_DIM == 3 || revolved ? std::pair{"volume", "surface_area"} : std::pair{"area", "perimeter"};
}

/** @brief The name of the measure of g's elements: a revolved boundary's per radian is an area. */
const char * measure_name(const probe::Geometry & g) {
    static const char * const NAMES[] = {"COUNT", "LENGTH", "AREA", "VOLUME"};
    return NAMES[g.dim + (g.revolved ? 1 : 0)];
}

/** @brief The description of a sample array: a geometry one (arc_length, NORMAL, AREA) or a variable's. */
FieldDescription geometry_field(const std::string & name, const probe::Geometry & g) {
    if (name == "arc_length") return {dim::length, "arc length", "", ""};
    if (name == "NORMAL") return {dim::none, "unit normal", "", ""};
    if (name == "AREA") {
        const Dimension measure = g.revolved ? dim::of(0, g.dim + 1, 0, 0, 0, -1) : dim::none.times(dim::length, g.dim);
        std::string words = measure_name(g);
        for (char & c : words) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return {measure, words, "", ""};
    }
    return field_units::describe(name);
}

/** @brief How point values are evaluated: the face reconstruction's polynomials, or linear least squares. */
snapshot_block::Reconstruction point_reconstruction(const FaceReconstruction * r) {
    if (r && r->get_type() == FaceReconstructionType::TENO) {
        return {"TENO", static_cast<const TENO *>(r)->degree + 1, {"linear_least_squares", "cell_average"}};
    }
    return {"linear_least_squares", 2, {"cell_average"}};
}

std::string reduction_name(Reduction r) {
    for (const auto & [name, value] : REDUCTIONS) {
        if (value == r) return name;
    }
    return "";
}

/** @brief The prefix of a reduction's columns: MEAN_ for mean. */
std::string column_prefix(Reduction r) {
    std::string prefix = reduction_name(r) + "_";
    for (char & c : prefix) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    return prefix;
}

/**
 * @brief Codes of the variables of samples on faces, after CellSampler's:
 *        convective flux densities through the face along its normal, wall
 *        quantities, and the diffusive and total fluxes of boundary faces.
 *        Vector quantities take one code per component.
 */
namespace code {
constexpr int32_t FIRST = 1 << 20;
constexpr int32_t MASS_FLUX = FIRST;
constexpr int32_t MOMENTUM_FLUX = FIRST + 1;  // + component
constexpr int32_t ENTHALPY_FLUX = FIRST + 4;
constexpr int32_t TRACTION_PRESSURE = FIRST + 5;  // + component
constexpr int32_t TRACTION_VISCOUS = FIRST + 8;   // + component
constexpr int32_t TAU_W_VECTOR = FIRST + 11;      // + component
constexpr int32_t TAU_W = FIRST + 14;
constexpr int32_t CF = FIRST + 15;
constexpr int32_t CP = FIRST + 16;
constexpr int32_t Q_W = FIRST + 17;
constexpr int32_t U_TAU = FIRST + 18;
constexpr int32_t Y_PLUS = FIRST + 19;
constexpr int32_t ENERGY_DIFFUSIVE_FLUX = FIRST + 20;
constexpr int32_t ENERGY_TOTAL_FLUX = FIRST + 21;
constexpr int32_t EXCHANGE_U = FIRST + 22;
constexpr int32_t EXCHANGE_T = FIRST + 23;
constexpr int32_t EXCHANGE_H = FIRST + 24;
constexpr int32_t SPECIES_FLUX = FIRST + 32;                     // + species
constexpr int32_t SPECIES_DIFFUSIVE_FLUX = FIRST + (1 << 16);    // + species
constexpr int32_t SPECIES_TOTAL_FLUX = FIRST + (2 << 16);        // + species
// Snapshots of Lagrange elements: fields of the velocity gradient and the state at each node (+ PointField)
constexpr int32_t POINT_DERIVED = 1 << 28;
enum PointField : int32_t {
    VORTICITY,  // 2D: its z component
    VORTICITY_X,
    VORTICITY_Y,
    VORTICITY_Z,
    Q_CRITERION,
    LAMBDA2,
    SCHLIEREN,
    DILATATION,
    HELICITY,
    ENSTROPHY,
    STRAIN_RATE,
    MACH,
    SOUND_SPEED,
    N_POINT_FIELDS
};
const char * const POINT_FIELDS[N_POINT_FIELDS] = {"VORTICITY",  "VORTICITY_X", "VORTICITY_Y", "VORTICITY_Z", "Q_CRITERION",
                                                   "LAMBDA2",    "SCHLIEREN",   "DILATATION",  "HELICITY",    "ENSTROPHY",
                                                   "STRAIN_RATE", "MACH",       "SOUND_SPEED"};

KOKKOS_INLINE_FUNCTION constexpr bool flux_code(int32_t k) { return k >= FIRST && k < POINT_DERIVED; }
constexpr bool on_faces(int32_t k) {
    return (k >= TRACTION_PRESSURE && k < SPECIES_FLUX) || (k >= SPECIES_DIFFUSIVE_FLUX && flux_code(k));
}
constexpr bool normals(int32_t k) { return flux_code(k); }
KOKKOS_INLINE_FUNCTION constexpr bool diffusive(int32_t k) {
    return k == ENERGY_DIFFUSIVE_FLUX || k == ENERGY_TOTAL_FLUX || (k >= SPECIES_DIFFUSIVE_FLUX && flux_code(k));
}
/** @brief The code of a field a Lagrange snapshot evaluates at its nodes, or -1. */
int32_t point_code(const std::string & name) {
    for (int32_t f = 0; f < N_POINT_FIELDS; f++) {
        const bool exists = N_DIM == 2 ? f != VORTICITY_X && f != VORTICITY_Y && f != VORTICITY_Z && f != HELICITY
                                       : f != VORTICITY;
        if (exists && name == POINT_FIELDS[f]) return POINT_DERIVED + f;
    }
    return -1;
}
constexpr bool gradients(int32_t k) {
    return (k >= TRACTION_VISCOUS && k <= Q_W && k != CP) || k == U_TAU || k == Y_PLUS || diffusive(k) ||
           (k >= EXCHANGE_U && k <= EXCHANGE_H);
}
constexpr bool reference(int32_t k) { return k == CF || k == CP; }

const std::vector<std::pair<std::string, int32_t>> SCALARS = {
    {"MASS_FLUX", MASS_FLUX},
    {"ENTHALPY_FLUX", ENTHALPY_FLUX},
    {"TAU_W", TAU_W},
    {"CF", CF},
    {"CP", CP},
    {"Q_W", Q_W},
    {"U_TAU", U_TAU},
    {"Y_PLUS", Y_PLUS},
    {"ENERGY_DIFFUSIVE_FLUX", ENERGY_DIFFUSIVE_FLUX},
    {"ENERGY_TOTAL_FLUX", ENERGY_TOTAL_FLUX},
    {"WALL_MODEL_U", EXCHANGE_U},
    {"WALL_MODEL_T", EXCHANGE_T},
    {"WALL_MODEL_H", EXCHANGE_H}};
const std::vector<std::pair<std::string, int32_t>> PER_SPECIES = {{"SPECIES_FLUX_", SPECIES_FLUX},
                                                                  {"SPECIES_DIFFUSIVE_FLUX_", SPECIES_DIFFUSIVE_FLUX},
                                                                  {"SPECIES_TOTAL_FLUX_", SPECIES_TOTAL_FLUX}};
const std::vector<std::pair<std::string, int32_t>> VECTORS = {{"MOMENTUM_FLUX", MOMENTUM_FLUX},
                                                              {"TRACTION_PRESSURE", TRACTION_PRESSURE},
                                                              {"TRACTION_VISCOUS", TRACTION_VISCOUS},
                                                              {"TAU_W", TAU_W_VECTOR}};
} // namespace code

const char * const AXES = "XYZ";

/**
 * @brief The degree of a snapshot's Lagrange elements, the polynomials' own (0: one value per element):
 *        high_order, default on for surfaces and curves with a reconstruction of polynomials. Before the
 *        mesh (`known` false) there is no reconstruction yet: the key is only read.
 */
uint32_t lagrange_degree(const Input & entry, const std::string & key, const bool surface, const uint32_t max_degree,
                         const bool known) {
    const char * const docs = "docs/guide/output.md#surfaces-from-the-polynomials";
    const std::optional<bool> set = find_optional<bool>(entry, "high_order", DataWriter::HIGH_ORDER_UNSET);
    if (!known) return 0;
    const bool on = set.value_or(surface && max_degree > 0);
    if (on && !surface) {
        throw InputError(Diagnostic{.key = key + ".high_order",
                                    .line = line_of(entry, "high_order"),
                                    .message = "is for boundary zones, cut planes and surfaces and curves of [regions]; "
                                               "points, lines and resampled surfaces are point samples already",
                                    .fix = "Remove high_order",
                                    .docs = docs});
    }
    if (on && max_degree == 0) {
        throw InputError(Diagnostic{.key = key + ".high_order",
                                    .line = line_of(entry, "high_order"),
                                    .message = "needs the polynomials of a TENO reconstruction; this run's has none",
                                    .fix = "Set [numerics.face_reconstruction] type = \"TENO\", or remove high_order",
                                    .docs = docs});
    }
    return on ? max_degree : 0;
}

int32_t variable_code(const std::string & name, const std::vector<std::string> & species_names,
                      const std::string & key) {
    for (const auto & [base, k] : code::SCALARS) {
        if (name == base) return k;
    }
    for (const auto & [base, k] : code::VECTORS) {
        for (size_t d = 0; d < N_DIM; d++) {
            if (name == base + "_" + AXES[d]) return k + static_cast<int32_t>(d);
        }
    }
    for (const auto & [prefix, first] : code::PER_SPECIES) {
        for (size_t k = 0; k < species_names.size(); k++) {
            if (name == prefix + species_names[k]) return first + static_cast<int32_t>(k);
        }
    }
    try {
        return CellSampler::code(name, species_names, key);
    } catch (const InputError &) {
        throw InputError(key + ": unknown field \"" + name + "\" (the [statistics] fields and " +
                         "the averages it keeps, MEAN_<field> and COV_<a>_<b>, or on boundaries " +
                         "MASS_FLUX, MOMENTUM_FLUX, ENTHALPY_FLUX, SPECIES_FLUX_<species>, ENERGY_DIFFUSIVE_FLUX, " +
                         "ENERGY_TOTAL_FLUX, SPECIES_DIFFUSIVE_FLUX_<species>, SPECIES_TOTAL_FLUX_<species>, " +
                         "TRACTION_PRESSURE, TRACTION_VISCOUS, TAU_W, TAU_W_<axis>, CF, CP, Q_W, U_TAU, Y_PLUS, " +
                         "WALL_MODEL_U, WALL_MODEL_T, WALL_MODEL_H).");
    }
}

/**
 * @brief The variables a [[probes]] entry lists, with U, RHOU, MOMENTUM_FLUX,
 *        TRACTION_PRESSURE and TRACTION_VISCOUS for their components, Y_*,
 *        RHOY_*, SPECIES_FLUX_*, SPECIES_DIFFUSIVE_FLUX_* and SPECIES_TOTAL_FLUX_* for every species.
 */
std::vector<std::string> expand_variables(const std::vector<std::string> & listed,
                                          const std::vector<std::string> & species_names, const std::string & key) {
    std::vector<std::string> names;
    for (const auto & v : listed) {
        if (v == "U" || v == "RHOU" || v == "MOMENTUM_FLUX" || v == "TRACTION_PRESSURE" || v == "TRACTION_VISCOUS") {
            for (size_t d = 0; d < N_DIM; d++) names.push_back(v + "_" + AXES[d]);
        } else if (v == "Y_*" || v == "RHOY_*" || v == "SPECIES_FLUX_*" || v == "SPECIES_DIFFUSIVE_FLUX_*" ||
                   v == "SPECIES_TOTAL_FLUX_*") {
            if (species_names.empty()) throw InputError(key + ".fields: " + v + " needs a gas mixture.");
            for (const auto & s : species_names) names.push_back(v.substr(0, v.size() - 1) + s);
        } else {
            names.push_back(v);
        }
    }
    for (size_t i = 0; i < names.size(); i++) {
        if (std::find(names.begin(), names.begin() + static_cast<long>(i), names[i]) != names.begin() + static_cast<long>(i)) {
            throw InputError(key + ".fields: \"" + names[i] + "\" is listed twice.");
        }
    }
    return names;
}

/** @brief A probe's VTK PolyData, or UnstructuredGrid of Lagrange cells: its points, cells and whether the samples are the cells. */
struct PolyLayout {
    std::vector<double> xyz;  // 3 per point
    std::vector<int64_t> connectivity, offsets;  // offsets from 0
    std::vector<uint8_t> types;  // Lagrange cells: their VTK types (an UnstructuredGrid)
    const char * cells;  // Verts, Lines or Polys; Cells of an UnstructuredGrid
    bool cell_data;
    size_t n_points() const { return xyz.size() / 3; }
    bool grid() const { return cells == std::string("Cells"); }
};

/**
 * @brief Point sets (and grids in volumes) as vertices, curves as polylines over the samples; polygons
 *        (segments in 2D) over vertices each a sample (faces, cut planes), or
 *        over the samples (resampled surfaces).
 */
PolyLayout poly_layout(const probe::Geometry & g) {
    PolyLayout l;
    const bool polygons = !g.polygon_offsets.empty();
    const bool vertices = g.dim == 0 || g.polylines.empty();
    const bool lagrange = g.lagrange;
    l.cells = lagrange ? "Cells" : polygons ? (g.dim == 1 ? "Lines" : "Polys") : vertices ? "Verts" : "Lines";
    l.cell_data = !lagrange && polygons && (!g.vertices.empty() || g.nodes.empty());
    l.types = g.cell_types;
    const std::vector<probe::Point> & points = l.cell_data ? g.vertices : g.nodes;
    l.xyz.assign(3 * points.size(), 0.0);
    for (size_t p = 0; p < points.size(); p++) {
        for (size_t d = 0; d < N_DIM; d++) l.xyz[3 * p + d] = points[p][d];
    }
    l.offsets = {0};
    if (polygons) {
        l.connectivity.assign(g.polygon_vertices.begin(), g.polygon_vertices.end());
        l.offsets.assign(g.polygon_offsets.begin(), g.polygon_offsets.end());
    } else if (vertices) {
        for (size_t p = 0; p < g.nodes.size(); p++) {
            l.connectivity.push_back(static_cast<int64_t>(p));
            l.offsets.push_back(static_cast<int64_t>(p + 1));
        }
    } else {
        for (const auto & line : g.polylines) {
            for (uint32_t p : line) l.connectivity.push_back(p);
            l.offsets.push_back(static_cast<int64_t>(l.connectivity.size()));
        }
    }
    return l;
}

using probe::GeometryArray;

/** @brief The per-sample geometry a probe writes beside its variables: arc_length, NORMAL, AREA. */
std::vector<GeometryArray> geometry_arrays(const probe::Geometry & g) {
    std::vector<GeometryArray> arrays;
    if (!g.arc_length.empty()) arrays.push_back({"arc_length", 1, g.arc_length});
    if (!g.normals.empty()) {
        std::vector<double> normal(3 * g.normals.size(), 0.0);
        for (size_t p = 0; p < g.normals.size(); p++) {
            for (size_t d = 0; d < N_DIM; d++) normal[3 * p + d] = g.normals[p][d];
        }
        arrays.push_back({"NORMAL", 3, normal});
    }
    if (!g.node_weights.empty()) arrays.push_back({"AREA", 1, g.node_weights});
    return arrays;
}

/**
 * @brief A VTK XML PolyData file with its arrays appended raw: the samples as
 *        vertices (points), polyline points (curves) or polygons (3D
 *        surfaces of mesh faces), with one array per variable.
 */
void write_vtp_file(const std::string & file, const snapshot_block::Block & block, const std::string & sampling,
                    const probe::Geometry & g, const std::vector<std::string> & names,
                    const std::vector<double> & values, size_t n_columns,
                    const std::vector<GeometryArray> & point_arrays = {}) {
    struct Array {
        std::string name, type;
        int components;
        std::vector<char> bytes;
    };
    auto doubles = [](const std::string & name, int components, const std::vector<double> & v) {
        Array a{name, "Float64", components, std::vector<char>(v.size() * sizeof(double))};
        std::memcpy(a.bytes.data(), v.data(), a.bytes.size());
        return a;
    };
    auto integers = [](const std::string & name, const std::vector<int64_t> & v) {
        Array a{name, "Int64", 1, std::vector<char>(v.size() * sizeof(int64_t))};
        std::memcpy(a.bytes.data(), v.data(), a.bytes.size());
        return a;
    };
    const PolyLayout layout = poly_layout(g);
    const bool grid = layout.grid();
    const size_t n_mesh_arrays = grid ? 4 : 3;
    const size_t n = g.nodes.size();
    const std::vector<int64_t> offsets(layout.offsets.begin() + 1, layout.offsets.end());
    std::vector<Array> sample_data;
    for (size_t v = 0; v < names.size(); v++) {
        if (names[v].empty()) continue;
        std::vector<double> column(n);
        for (size_t p = 0; p < n; p++) column[p] = values[p * n_columns + v];
        sample_data.push_back(doubles(names[v], 1, column));
    }
    for (const auto & a : geometry_arrays(g)) sample_data.push_back(doubles(a.name, a.components, a.values));
    std::vector<Array> arrays = {doubles("Points", 3, layout.xyz), integers("connectivity", layout.connectivity),
                                 integers("offsets", offsets)};
    if (grid) arrays.push_back(Array{"types", "UInt8", 1, std::vector<char>(layout.types.begin(), layout.types.end())});
    const size_t n_sample_arrays = sample_data.size();
    for (auto & a : sample_data) arrays.push_back(std::move(a));
    for (const auto & a : point_arrays) arrays.push_back(doubles(a.name, a.components, a.values));

    make_parent(file);
    std::ofstream out(partial_name(file), std::ios::binary | std::ios::trunc);
    if (!out.good()) throw cannot_write("the probe file", file);
    uint64_t offset = 0;
    auto data_array = [&](const Array & a) {
        out << "        <DataArray type=\"" << a.type << "\" Name=\"" << a.name << "\" NumberOfComponents=\""
            << a.components << "\" format=\"appended\" offset=\"" << offset << "\"/>\n";
        offset += sizeof(uint64_t) + a.bytes.size();
    };
    const std::string cells = layout.cells;
    const char * data = layout.cell_data ? "CellData" : "PointData";
    const size_t n_cells = offsets.size();
    std::vector<std::string> sample_names;
    std::vector<FieldDescription> descriptions;
    for (size_t a = n_mesh_arrays; a < arrays.size(); a++) {
        sample_names.push_back(arrays[a].name);
        descriptions.push_back(geometry_field(arrays[a].name, g));
    }
    std::string continuity_text;
    if (!block.continuity.empty()) {
        // A string array: its characters' codes, then a terminating 0
        continuity_text = "      <Array type=\"String\" Name=\"CONTINUITY\" NumberOfTuples=\"1\" format=\"ascii\">";
        for (const char c : block.continuity) continuity_text += std::to_string(int(c)) + " ";
        continuity_text += "0</Array>\n";
    }
    const char * const kind = grid ? "UnstructuredGrid" : "PolyData";
    // Field data belongs to the data set, before the piece, for VTK to read it
    out << "<?xml version=\"1.0\"?>\n" << provenance::xml_comment() << "\n"
        << provenance::xml_comment(snapshot_block::NAME, block.json()) << "\n"
        << provenance::xml_comment(snapshot_block::PROBE_SAMPLING, sampling)
        << "\n<VTKFile type=\"" << kind << "\" version=\"1.0\" byte_order=\"LittleEndian\" "
           "header_type=\"UInt64\">\n  <" << kind << ">\n";
    out << "    <FieldData>\n      <DataArray type=\"Float64\" Name=\"TIME\" NumberOfTuples=\"1\" format=\"ascii\">"
        << std::setprecision(17) << block.time << "</DataArray>\n"
        << "      <DataArray type=\"Int64\" Name=\"STEP\" NumberOfTuples=\"1\" format=\"ascii\">" << block.step
        << "</DataArray>\n      <DataArray type=\"Int32\" Name=\"MALLARD_FORMAT_VERSION\" NumberOfTuples=\"1\" "
           "format=\"ascii\">"
        << file_format::PROBE_OUTPUT.version << "</DataArray>\n"
        << field_units::vtk_field_data(sample_names, descriptions, "      ") << continuity_text << "    </FieldData>\n";
    if (grid) {
        out << "    <Piece NumberOfPoints=\"" << layout.n_points() << "\" NumberOfCells=\"" << n_cells << "\">\n";
    } else {
        out << "    <Piece NumberOfPoints=\""
            << layout.n_points() << "\" NumberOfVerts=\"" << (cells == "Verts" ? n_cells : 0) << "\" NumberOfLines=\""
            << (cells == "Lines" ? n_cells : 0) << "\" NumberOfStrips=\"0\" NumberOfPolys=\""
            << (cells == "Polys" ? n_cells : 0) << "\">\n";
    }
    out << "      <Points>\n";
    data_array(arrays[0]);
    out << "      </Points>\n      <" << cells << ">\n";
    for (size_t a = 1; a < n_mesh_arrays; a++) data_array(arrays[a]);
    out << "      </" << cells << ">\n      <" << data << ">\n";
    for (size_t a = n_mesh_arrays; a < n_mesh_arrays + n_sample_arrays; a++) data_array(arrays[a]);
    out << "      </" << data << ">\n";
    if (!point_arrays.empty()) {
        out << "      <PointData>\n";
        for (size_t a = n_mesh_arrays + n_sample_arrays; a < arrays.size(); a++) data_array(arrays[a]);
        out << "      </PointData>\n";
    }
    out << "    </Piece>\n  </" << kind << ">\n  <AppendedData encoding=\"raw\">\n   _";
    for (const auto & a : arrays) {
        const uint64_t size = a.bytes.size();
        out.write(reinterpret_cast<const char *>(&size), sizeof(size));
        out.write(a.bytes.data(), static_cast<std::streamsize>(a.bytes.size()));
    }
    out << "\n  </AppendedData>\n</VTKFile>\n";
    out.close();
    if (!out) throw cannot_write("the probe file", file);
    publish_file("the probe file", file);
}

template <typename Series>
void write_pvd_file(const std::string & file, const Series & series) {
    make_parent(file);
    std::ofstream out(partial_name(file), std::ios::trunc);
    out << "<?xml version=\"1.0\"?>\n" << provenance::xml_comment() << "\n<VTKFile type=\"Collection\" version=\"1.0\">\n  <Collection>\n";
    out << std::setprecision(std::numeric_limits<double>::max_digits10);
    for (const auto & e : series) {
        out << "    <DataSet timestep=\"" << e.t << "\"";
        if (e.step >= 0) out << " step=\"" << e.step << "\"";
        out << " file=\"" << e.file << "\"/>\n";
    }
    out << "  </Collection>\n</VTKFile>\n";
    out.close();
    if (!out) throw cannot_write("the probe index", file);
    publish_file("the probe index", file);
}

} // namespace

void Probes::region_measures(Probe & p, const Mesh & mesh, const region::Region & r, const std::vector<double> & f,
                             const std::string & key, const double * quadrature_volume) {
    const region::Measures own = region::measures(r, mesh.axisymmetric);
    region::Measures in = region::measures_in_domain(mesh, r, f);
    if (quadrature_volume) in.volume = *quadrature_volume;
    const auto [volume, surface] = measure_names(mesh.axisymmetric);
    auto object = [&](const region::Measures & m, const bool tolerance) {
        json::Object o;
        o.add(volume, m.volume).add(surface, m.surface);
        if (tolerance) o.add("tolerance", m.tolerance);
        return o.str();
    };
    json::Object m;
    m.raw("region", std::isfinite(own.volume) ? object(own, true) : "null").raw("in_domain", object(in, false));
    p.measures = m.str();
    if (!(own.volume > 0.0)) return;
    // Its part outside the domain, beyond what the cell fractions and its own measure resolve
    const double share = std::max(0.0, 1.0 - in.volume / own.volume);
    if (share <= CLIPPED_SHARE + own.tolerance) return;
    p.clipped = json::Object().add(std::string(volume) + "_fraction", share).str();
    logging::warning(diagnostic_code::PROBE_OUTSIDE,
                     key + ": " + logging::real(100.0 * share) + "% of its " + volume +
                         " lies outside the domain, and the probe covers only its part inside (" +
                         units::with(logging::real(in.volume), volume_units(mesh.axisymmetric)) + " of " +
                         units::with(logging::real(own.volume), volume_units(mesh.axisymmetric)) + ").");
}

void Probes::select_region(Probe & p, const Mesh & mesh, const region::Region & r,
                           const std::vector<double> & cell_weights, uint32_t n_variables) {
    std::vector<uint32_t> cells;
    std::vector<uint64_t> global;
    std::vector<double> weights;
    for (uint32_t c = 0; c < mesh.n_owned(); c++) {
        if (cell_weights[c] == 0.0) continue;
        cells.push_back(c);
        global.push_back(mesh.h_global_cell(c));
        weights.push_back(cell_weights[c]);
    }
    p.quadrature.select(mesh, cells, n_variables);
    if (mesh.n_global_cells > 0) {
        global = comm::allgatherv(global);
        weights = comm::allgatherv(weights);
    }
    std::vector<size_t> by_id(global.size());
    for (size_t i = 0; i < by_id.size(); i++) by_id[i] = i;
    std::sort(by_id.begin(), by_id.end(), [&global](const size_t a, const size_t b) { return global[a] < global[b]; });
    p.geometry.dim = static_cast<uint8_t>(r.dimension());
    p.geometry.revolved = mesh.axisymmetric && r.dimension() == N_DIM;  // per radian
    p.geometry.type = "region " + r.summary();
    for (const size_t i : by_id) p.geometry.quad_weights.push_back(weights[i]);
}

namespace {

/**
 * @brief The diffusive fluxes of a face out of the domain, written to the
 *        columns of sample s whose codes take them (as the out argument of
 *        MixtureViscousFluxFunctor::flux, whose fluxes are into the fluid).
 */
struct DiffusiveColumns {
    Kokkos::View<rtype **, Kokkos::LayoutRight> out;
    Kokkos::View<int32_t *> codes;
    uint32_t s, n_vars;

    KOKKOS_INLINE_FUNCTION void clear() const {
        for (uint32_t v = 0; v < n_vars; v++) {
            if (code::diffusive(codes(v))) out(s, v) = 0.0_r;
        }
    }
    KOKKOS_INLINE_FUNCTION void momentum(uint8_t, rtype, rtype) const {}
    KOKKOS_INLINE_FUNCTION void species(const uint32_t k, rtype, const double j) const {
        const int32_t species = static_cast<int32_t>(k);
        for (uint32_t v = 0; v < n_vars; v++) {
            const int32_t c = codes(v);
            if (c == code::SPECIES_DIFFUSIVE_FLUX + species || c == code::SPECIES_TOTAL_FLUX + species) {
                out(s, v) = static_cast<rtype>(j);
            }
        }
    }
    KOKKOS_INLINE_FUNCTION void energy(rtype, const rtype e) const {
        for (uint32_t v = 0; v < n_vars; v++) {
            if (codes(v) == code::ENERGY_DIFFUSIVE_FLUX || codes(v) == code::ENERGY_TOTAL_FLUX) out(s, v) = -e;
        }
    }
};

/** @brief Device views of samples in cells (inside: index into cells of those with an offset). */
void allocate_samples(Probes::Samples & s, const std::vector<uint32_t> & h_cells, const std::vector<uint32_t> & h_inside,
                      const std::vector<rtype> & h_offsets, uint32_t n_variables) {
    // The inside samples by cell, for point_values' by_cell
    std::vector<size_t> by_cell(h_inside.size());
    std::iota(by_cell.begin(), by_cell.end(), size_t(0));
    std::stable_sort(by_cell.begin(), by_cell.end(),
                     [&](const size_t a, const size_t b) { return h_cells[h_inside[a]] < h_cells[h_inside[b]]; });
    std::vector<uint32_t> h_inside_cells, inside;
    for (const size_t j : by_cell) {
        inside.push_back(h_inside[j]);
        h_inside_cells.push_back(h_cells[h_inside[j]]);
    }
    s.cells = to_device(h_cells, "probe_cells");
    s.host_cells = h_cells;
    s.inside = to_device(inside, "probe_inside");
    s.inside_cells = to_device(h_inside_cells, "probe_inside_cells");
    s.inside_offsets = Kokkos::View<rtype *[N_DIM]>("probe_offsets", h_inside.size());
    auto h_off = Kokkos::create_mirror_view(s.inside_offsets);
    for (size_t i = 0; i < h_inside.size(); i++) {
        for (size_t d = 0; d < N_DIM; d++) h_off(i, d) = h_offsets[by_cell[i] * N_DIM + d];
    }
    Kokkos::deep_copy(s.inside_offsets, h_off);
    std::vector<uint32_t> unique = h_cells;
    std::sort(unique.begin(), unique.end());
    unique.erase(std::unique(unique.begin(), unique.end()), unique.end());
    s.unique_cells = to_device(unique, "probe_unique_cells");
    s.inside_W = Kokkos::View<rtype *[N_CONSERVATIVE]>("probe_inside_W", h_inside.size());
    s.W = Kokkos::View<rtype *[N_CONSERVATIVE]>("probe_W", h_cells.size());
    s.values = Kokkos::View<rtype **, Kokkos::LayoutRight>("probe_values", h_cells.size(), n_variables);
    if (s.polynomial_gradients) {
        s.inside_dW = Kokkos::View<rtype *[N_CONSERVATIVE][N_DIM]>("probe_inside_dW", h_inside.size());
        s.inside_exact = Kokkos::View<uint8_t *>("probe_inside_exact", h_inside.size());
        s.dW = Kokkos::View<rtype *[N_CONSERVATIVE][N_DIM]>("probe_dW", h_cells.size());
        s.exact = Kokkos::View<uint8_t *>("probe_exact", h_cells.size());
    }
}

} // namespace

namespace {

using lagrange::Shape;

/** @brief The position of node l of a Lagrange cell of degree q: its own, or on the cell's linear map. */
lagrange::Point piece_node(const lagrange::Piece & piece, const uint32_t q, const size_t l) {
    if (piece.exact) return piece.points[l];
    static std::map<std::pair<Shape, uint32_t>, std::vector<double>> cache;
    auto [it, fresh] = cache.try_emplace({piece.shape, q});
    if (fresh) it->second = lagrange::basis(piece.shape, 1, lagrange::reference_nodes(piece.shape, q));
    const size_t n = piece.points.size();
    lagrange::Point x{};
    for (size_t k = 0; k < n; k++) {
        for (size_t d = 0; d < 3; d++) x[d] += it->second[l * n + k] * piece.points[k][d];
    }
    return x;
}

/** @brief The point of a Lagrange cell of degree q at reference coordinates xi. */
lagrange::Point piece_point(const lagrange::Piece & piece, const uint32_t q, const lagrange::Point & xi) {
    const std::vector<double> b = lagrange::basis(piece.shape, piece.exact ? q : 1, std::span(&xi, 1));
    lagrange::Point x{};
    for (size_t k = 0; k < piece.points.size(); k++) {
        for (size_t d = 0; d < 3; d++) x[d] += b[k] * piece.points[k][d];
    }
    return x;
}

/** @brief How far xi lies inside the reference cell of shape: its least distance to a face's plane (< 0 outside). */
double inside(const Shape shape, const lagrange::Point & xi) {
    double m = std::numeric_limits<double>::infinity();
    const auto at_least = [&](const double v) { m = std::min(m, v); };
    switch (shape) {
        case Shape::TRIANGLE:
        case Shape::TETRAHEDRON: {
            double sum = 0.0;
            for (size_t d = 0; d < N_DIM; d++) {
                at_least(xi[d]);
                sum += xi[d];
            }
            at_least(1.0 - sum);
            break;
        }
        case Shape::WEDGE:
            at_least(xi[0]);
            at_least(xi[1]);
            at_least(1.0 - xi[0] - xi[1]);
            at_least(xi[2]);
            at_least(1.0 - xi[2]);
            break;
        default:
            for (size_t d = 0; d < N_DIM; d++) {
                at_least(xi[d]);
                at_least(1.0 - xi[d]);
            }
    }
    return m;
}

/** @brief Solves J x = r by Cramer's rule. */
template <size_t n>
void cramer(const double (&J)[n][n], const double (&r)[n], double (&x)[n]) {
    if constexpr (n == 2) {
        const double det = J[0][0] * J[1][1] - J[0][1] * J[1][0];
        x[0] = (r[0] * J[1][1] - r[1] * J[0][1]) / det;
        x[1] = (J[0][0] * r[1] - J[1][0] * r[0]) / det;
    } else {
        const auto det3 = [](const double (&m)[n][n]) {
            return m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
                   m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
        };
        const double det = det3(J);
        for (size_t j = 0; j < n; j++) {
            double m[n][n];
            for (size_t a = 0; a < n; a++) {
                for (size_t b = 0; b < n; b++) m[a][b] = b == j ? r[a] : J[a][b];
            }
            x[j] = det3(m) / det;
        }
    }
}

/**
 * @brief The reference coordinates of x in a Lagrange cell of degree q: Newton's method on its map from the
 *        reference cell's center, with a central-difference Jacobian.
 */
lagrange::Point reference_point(const lagrange::Piece & piece, const uint32_t q, const lagrange::Point & x) {
    lagrange::Point xi{};
    const std::vector<lagrange::Point> corners = lagrange::reference_nodes(piece.shape, 1);
    for (const auto & c : corners) {
        for (size_t d = 0; d < 3; d++) xi[d] += c[d] / static_cast<double>(corners.size());
    }
    double size = 0.0;
    for (const auto & p : piece.points) {
        for (size_t d = 0; d < N_DIM; d++) size = std::max(size, std::abs(p[d] - piece.points[0][d]));
    }
    constexpr double H = 1.0e-6;
    for (int iteration = 0; iteration < 50; iteration++) {
        const lagrange::Point f = piece_point(piece, q, xi);
        double r[N_DIM], J[N_DIM][N_DIM];
        for (size_t d = 0; d < N_DIM; d++) r[d] = x[d] - f[d];
        for (size_t j = 0; j < N_DIM; j++) {
            lagrange::Point a = xi, b = xi;
            a[j] += H;
            b[j] -= H;
            const lagrange::Point fa = piece_point(piece, q, a), fb = piece_point(piece, q, b);
            for (size_t d = 0; d < N_DIM; d++) J[d][j] = (fa[d] - fb[d]) / (2.0 * H);
        }
        double step[N_DIM];
        cramer(J, r, step);
        double change = 0.0;
        for (size_t d = 0; d < N_DIM; d++) {
            xi[d] += step[d];
            change = std::max(change, std::abs(step[d]));
        }
        double residual = 0.0;
        for (size_t d = 0; d < N_DIM; d++) residual = std::max(residual, std::abs(r[d]));
        if (change < 1.0e-14 || residual <= 1.0e-15 * size) break;
    }
    return xi;
}

} // namespace

/**
 * @brief The C0 projection on the device: codes evaluated at the slots of the owned cells the projection packs
 *        (the polynomial of each at a node of its Lagrange cells of the slot's key), a chunk of samples at a time,
 *        and averaged over each group into averages. Built once; update allocates nothing and waits for nothing.
 */
struct Probes::Projection {
    std::shared_ptr<NodeProjection> projection;
    uint32_t n_columns = 0, block = 0;
    Samples chunk;  // refilled from the arrays below
    std::vector<uint32_t> first = {0}, unique_first = {0};  // per chunk: its first sample, its first unique cell
    Kokkos::View<uint32_t *> cells, unique, slots;           // per sample, per chunk's cells once each, per sample
    Kokkos::View<uint32_t *> unique_start;                   // per unique cell: its first sample
    Kokkos::View<rtype *[N_DIM]> offsets;
    Kokkos::View<rtype *> radius;
    Kokkos::View<uint32_t> count, unique_count;
    Kokkos::View<double **, Kokkos::LayoutRight> averages;   // per group

    /** @brief Enqueues the codes' averages over each group (collective among neighbors; capturable). */
    void update(const Kokkos::View<int32_t *> & codes, const ProbeFields & fields, const ProbeReference & reference) {
        for (uint32_t j0 = 0; j0 < n_columns; j0 += block) {
            projection->begin(std::min(block, n_columns - j0));
            for (size_t k = 0; k + 1 < first.size(); k++) {
                load(k);
                chunk.evaluate(Sampling::POINT, codes, fields, reference, false);
                const auto rows = std::make_pair(size_t(0), size_t(first[k + 1] - first[k]));
                projection->pack(Kokkos::subview(chunk.values, rows, Kokkos::ALL), slots, first[k], j0);
            }
            projection->average(averages, j0);
        }
    }

    /** @brief Chunk k's samples into chunk. */
    void load(const size_t k) const {
        const uint32_t a = first[k], n = first[k + 1] - first[k], u = unique_first[k], n_unique = unique_first[k + 1] - u;
        const auto all_cells = cells, all_unique = unique, all_start = unique_start;
        const auto uf = chunk.unique_first;
        const bool runs = uf.extent(0) > 0;
        const auto all_offsets = offsets;
        const auto all_radius = radius;
        const auto c = chunk.cells, uc = chunk.unique_cells;
        const auto o = chunk.inside_offsets;
        const auto r = chunk.radius;
        const auto counted = count, unique_counted = unique_count;
        const bool radii = r.extent(0) > 0;
        gated::parallel_for("c0_projection_load", std::max(n, n_unique + 1), KOKKOS_LAMBDA(const uint32_t i) {
            if (i == 0) {
                counted() = n;
                unique_counted() = n_unique;
            }
            if (i < n_unique) uc(i) = all_unique(u + i);
            if (runs && i <= n_unique) uf(i) = i < n_unique ? all_start(u + i) - a : n;
            if (i >= n) return;
            c(i) = all_cells(a + i);
            for (int d = 0; d < N_DIM; d++) o(i, d) = all_offsets(a + i, d);
            if (radii) r(i) = all_radius(a + i);
        });
    }
};

/** @brief continuity = "C0" of a set of samples: each value the sum of weight times its groups' averages. */
struct Probes::C0Samples {
    std::shared_ptr<Projection> projection;
    Kokkos::View<uint32_t *> first, group;  // per sample: its terms; per term: its group
    Kokkos::View<double *> weight;

    void evaluate(const Kokkos::View<rtype **, Kokkos::LayoutRight> & values, const Kokkos::View<int32_t *> & codes,
                  const ProbeFields & fields, const ProbeReference & reference) const {
        projection->update(codes, fields, reference);
        const auto f = first, g = group;
        const auto w = weight;
        const auto averages = projection->averages;
        const uint32_t n_vars = static_cast<uint32_t>(values.extent(1));
        gated::parallel_for("probe_c0_values", static_cast<uint32_t>(values.extent(0)), KOKKOS_LAMBDA(const uint32_t s) {
            for (uint32_t v = 0; v < n_vars; v++) {
                double sum = 0.0;
                for (uint32_t i = f(s); i < f(s + 1); i++) sum += w(i) * averages(g(i), v);
                values(s, v) = static_cast<rtype>(sum);
            }
        });
    }
};

namespace {

bool mass_fraction(const int32_t code) {
    return code >= CellSampler::FIRST_SPECIES && code < CellSampler::FIRST_PARTIAL_DENSITY;
}

/**
 * @brief The C0 projection of degree q of the Lagrange nodes of the owned cells targets (in increasing order):
 *        groups of their slots' keys over the local cells sharing them (every local cell a candidate with all, else
 *        those sharing a node or periodic class with a target), each target's own slots inside it alone (interior).
 *        on_target(t, its slots, each slot's group) for each target in turn. Collective.
 */
std::shared_ptr<Probes::Projection> build_projection(
    const Mesh & mesh, const Distribution * dist, const bool nccl, const uint32_t q, const bool interior,
    const std::vector<uint32_t> & targets, const bool all, const uint32_t n_columns, const bool gradients,
    const uint32_t n_species,
    const std::function<void(uint32_t, const node_projection::LagrangeSlots &, const std::vector<int64_t> &)> & on_target) {
    using node_projection::LagrangeKey;
    const curved::Geometry * curves = mesh.curved_geometry.get();
    const bool classes = !mesh.h_node_key.empty() && !mesh.is_rotational();
    const uint32_t width = node_projection::lagrange_width(mesh, q, interior);
    const auto node_class = [&](const uint32_t n) { return classes ? mesh.h_node_key[n] : uint64_t(n); };
    const auto group_key = [&](const node_projection::LagrangeSlots & cs, const size_t i) {
        return classes ? node_projection::class_key(mesh, cs.keys[i], cs.local[i]) : cs.keys[i];
    };
    using Members = std::vector<std::pair<uint64_t, uint32_t>>;  // (global cell, slot), summed in this order
    std::map<LagrangeKey, int64_t> by_key;
    std::vector<Members> members;
    std::unordered_map<uint64_t, uint8_t> target_classes;
    std::vector<uint8_t> is_target(mesh.n_cells, 0);
    for (const uint32_t t : targets) {
        is_target[t] = 1;
        const node_projection::LagrangeSlots cs = node_projection::lagrange_slots(mesh, curves, t, q, interior);
        std::vector<int64_t> group(cs.n_slots, -1);
        for (uint32_t i = 0; i < cs.n_slots; i++) {
            if (i >= cs.keys.size()) {
                group[i] = static_cast<int64_t>(members.size());
                members.push_back({{mesh.h_global_cell(t), t * width + i}});
                continue;
            }
            const auto [it, fresh] = by_key.try_emplace(group_key(cs, i), static_cast<int64_t>(members.size()));
            if (fresh) members.emplace_back();
            group[i] = it->second;
        }
        if (!all) {
            for (uint32_t k = 0; k < mesh.h_n_nodes_of_cell(t); k++) target_classes[node_class(mesh.h_node_of_cell(t, k))] = 1;
        }
        on_target(t, cs, group);
    }
    for (uint32_t c = 0; c < mesh.n_cells; c++) {
        bool candidate = all;
        for (uint32_t k = 0; k < mesh.h_n_nodes_of_cell(c) && !candidate; k++) {
            candidate = target_classes.count(node_class(mesh.h_node_of_cell(c, k))) > 0;
        }
        if (!candidate) continue;
        const node_projection::LagrangeSlots cs = node_projection::lagrange_slots(mesh, curves, c, q, false);
        for (size_t i = 0; i < cs.keys.size(); i++) {
            const auto it = by_key.find(group_key(cs, i));
            if (it != by_key.end()) members[size_t(it->second)].emplace_back(mesh.h_global_cell(c), c * width + uint32_t(i));
        }
    }
    std::vector<uint32_t> offsets = {0}, group_slots;
    for (Members & m : members) {
        std::sort(m.begin(), m.end());
        for (const auto & [g, slot] : m) group_slots.push_back(slot);
        offsets.push_back(static_cast<uint32_t>(group_slots.size()));
    }
    auto out = std::make_shared<Probes::Projection>();
    out->projection = std::make_shared<NodeProjection>(mesh, dist, nccl, width, offsets, group_slots);

    // The samples: every slot of the cells packed, at a node of it, by cell then slot
    std::vector<uint32_t> h_cells, h_slots;
    std::vector<rtype> h_offsets, h_radius;
    for (const uint32_t c : out->projection->packed_cells()) {
        const node_projection::LagrangeSlots cs = node_projection::lagrange_slots(mesh, curves, c, q, interior);
        std::vector<lagrange::Point> at(cs.n_slots);
        std::vector<uint8_t> found(cs.n_slots, 0);
        size_t l = 0;
        for (const lagrange::Piece & piece : cs.pieces) {
            const size_t m = lagrange::n_nodes(piece.shape, q);
            for (size_t j = 0; j < m; j++, l++) {
                const int32_t s = cs.slot[l];
                if (s < 0 || found[size_t(s)]) continue;
                found[size_t(s)] = 1;
                at[size_t(s)] = piece_node(piece, q, j);
            }
        }
        for (uint32_t i = 0; i < cs.n_slots; i++) {
            // Inside a cell its own: only its samples read it
            if (!found[i] || (i >= cs.keys.size() && !is_target[c])) continue;
            h_cells.push_back(c);
            h_slots.push_back(c * width + i);
            for (size_t d = 0; d < N_DIM; d++) {
                h_offsets.push_back(static_cast<rtype>(at[i][d] - static_cast<double>(mesh.h_cell_coords(c, d))));
            }
            if (mesh.axisymmetric) h_radius.push_back(static_cast<rtype>(at[i][1]));
        }
    }
    Probes::Projection & p = *out;
    constexpr size_t CHUNK = size_t(1) << 20;
    const size_t n = h_cells.size();
    std::vector<uint32_t> h_unique, h_unique_start;
    for (size_t a = 0; a < n; a += CHUNK) {
        const size_t b = std::min(n, a + CHUNK);
        for (size_t i = a; i < b; i++) {
            if (i == a || h_cells[i] != h_cells[i - 1]) {
                h_unique.push_back(h_cells[i]);
                h_unique_start.push_back(static_cast<uint32_t>(i));
            }
        }
        p.first.push_back(static_cast<uint32_t>(b));
        p.unique_first.push_back(static_cast<uint32_t>(h_unique.size()));
    }
    p.cells = to_device(h_cells, "c0_projection_cells");
    p.unique = to_device(h_unique, "c0_projection_unique");
    p.unique_start = to_device(h_unique_start, "c0_projection_unique_start");
    p.slots = to_device(h_slots, "c0_projection_slots");
    p.offsets = Kokkos::View<rtype *[N_DIM]>("c0_projection_offsets", n);
    const auto h_offsets_view = Kokkos::create_mirror_view(p.offsets);
    for (size_t i = 0; i < n; i++) {
        for (size_t d = 0; d < N_DIM; d++) h_offsets_view(i, d) = h_offsets[i * N_DIM + d];
    }
    Kokkos::deep_copy(p.offsets, h_offsets_view);
    if (mesh.axisymmetric) p.radius = to_device(h_radius, "c0_projection_radius");
    p.count = Kokkos::View<uint32_t>("c0_projection_count");
    p.unique_count = Kokkos::View<uint32_t>("c0_projection_unique_count");

    const size_t m = std::max<size_t>(std::min(n, CHUNK), 1);
    Probes::Samples & s = p.chunk;
    s.polynomial_gradients = gradients;
    std::vector<uint32_t> iota(m);
    std::iota(iota.begin(), iota.end(), 0u);
    s.cells = Kokkos::View<uint32_t *>("c0_chunk_cells", m);
    s.count = p.count;
    s.inside = to_device(iota, "c0_chunk_inside");
    s.inside_cells = s.cells;
    s.inside_offsets = Kokkos::View<rtype *[N_DIM]>("c0_chunk_offsets", m);
    s.unique_cells = Kokkos::View<uint32_t *>("c0_chunk_unique", m);
    s.unique_count = p.unique_count;
    if (n_species > 0) {
        s.unique_first = Kokkos::View<uint32_t *>("c0_chunk_unique_first", m + 1);
        s.species_points = Kokkos::View<rtype **, Kokkos::LayoutRight>("c0_chunk_species", m, n_species);
    }
    s.inside_W = Kokkos::View<rtype *[N_CONSERVATIVE]>("c0_chunk_inside_W", m);
    s.W = Kokkos::View<rtype *[N_CONSERVATIVE]>("c0_chunk_W", m);
    s.values = Kokkos::View<rtype **, Kokkos::LayoutRight>("c0_chunk_values", m, n_columns);
    if (gradients) {
        s.inside_dW = Kokkos::View<rtype *[N_CONSERVATIVE][N_DIM]>("c0_chunk_inside_dW", m);
        s.inside_exact = Kokkos::View<uint8_t *>("c0_chunk_inside_exact", m);
        s.dW = Kokkos::View<rtype *[N_CONSERVATIVE][N_DIM]>("c0_chunk_dW", m);
        s.exact = Kokkos::View<uint8_t *>("c0_chunk_exact", m);
    }
    if (mesh.axisymmetric) s.radius = Kokkos::View<rtype *>("c0_chunk_radius", m);
    p.n_columns = n_columns;
    p.block = out->projection->columns_per_pass(n_columns);
    p.averages = Kokkos::View<double **, Kokkos::LayoutRight>("c0_projection_averages", out->projection->n_groups(), n_columns);
    out->projection->reserve(p.block);
    return out;
}

} // namespace

void Probes::attach_c0(Samples & s, const Mesh & mesh, const std::vector<int32_t> & codes, const bool gradients,
                       const uint32_t n_species) const {
    const uint32_t q = std::max<uint32_t>(polynomial_degree, 1);
    const size_t n = s.cells.extent(0);
    // Each sample's point: its cell's centroid moved by its offset (its centroid where it is the cell's average)
    std::vector<lagrange::Point> x(n);
    for (size_t i = 0; i < n; i++) {
        for (size_t d = 0; d < N_DIM; d++) x[i][d] = static_cast<double>(mesh.h_cell_coords(s.host_cells[i], d));
    }
    const auto h_inside = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), s.inside);
    const auto h_offsets = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), s.inside_offsets);
    for (size_t j = 0; j < h_inside.extent(0); j++) {
        for (size_t d = 0; d < N_DIM; d++) x[h_inside(j)][d] += static_cast<double>(h_offsets(j, d));
    }
    std::vector<uint32_t> targets = s.host_cells;
    std::sort(targets.begin(), targets.end());
    targets.erase(std::unique(targets.begin(), targets.end()), targets.end());
    struct Target {
        std::vector<lagrange::Piece> pieces;
        std::vector<int64_t> node_group;  // per node of its pieces in turn
    };
    std::map<uint32_t, Target> of;
    auto c0 = std::make_shared<C0Samples>();
    c0->projection = build_projection(
        mesh, distribution_c0, nccl_c0, q, true, targets, false, static_cast<uint32_t>(codes.size()), gradients,
        std::ranges::any_of(codes, mass_fraction) ? n_species : 0,
        [&](const uint32_t t, const node_projection::LagrangeSlots & cs, const std::vector<int64_t> & group) {
            Target & target = of[t];
            target.pieces = cs.pieces;
            for (const int32_t slot : cs.slot) target.node_group.push_back(group[size_t(slot)]);
        });
    // Each sample: the Lagrange basis of the piece of its cell it lies deepest in, at its reference coordinates
    std::vector<uint32_t> h_first = {0}, h_group;
    std::vector<double> h_weight;
    for (size_t i = 0; i < n; i++) {
        const Target & t = of.at(s.host_cells[i]);
        size_t best = 0, first_node = 0, best_first = 0;
        lagrange::Point best_xi{};
        double depth = -std::numeric_limits<double>::infinity();
        for (size_t pi = 0; pi < t.pieces.size(); pi++) {
            const lagrange::Point xi = reference_point(t.pieces[pi], q, x[i]);
            const double d = inside(t.pieces[pi].shape, xi);
            if (d > depth) {
                depth = d;
                best = pi;
                best_xi = xi;
                best_first = first_node;
            }
            first_node += lagrange::n_nodes(t.pieces[pi].shape, q);
        }
        const std::vector<double> b = lagrange::basis(t.pieces[best].shape, q, std::span(&best_xi, 1));
        for (size_t l = 0; l < b.size(); l++) {
            h_group.push_back(static_cast<uint32_t>(t.node_group[best_first + l]));
            h_weight.push_back(b[l]);
        }
        h_first.push_back(static_cast<uint32_t>(h_group.size()));
    }
    c0->first = to_device(h_first, "probe_c0_first");
    c0->group = to_device(h_group, "probe_c0_group");
    c0->weight = to_device(h_weight, "probe_c0_weight");
    s.c0 = std::move(c0);
}

/**
 * @brief Rank 0: a C0 surface's vertices, one per position (each crossing is the same bit for bit in every element
 *        it bounds), with the point variables' values there and the unit normals, the sums of the elements' area
 *        vectors (2D: length times normal) in element order; the elements' normals are dropped.
 */
void Probes::weld(Probe & p, const std::vector<double> & corners, const std::vector<size_t> & first,
                  const std::vector<uint64_t> & order, const size_t width) {
    probe::Geometry & g = p.geometry;
    Probe::Continuous & k = *p.continuous;
    const size_t m = width - 3;
    std::map<std::array<double, 3>, uint32_t> index;
    std::vector<probe::Point> vertices;
    k.point_values.clear();
    k.point_normals.clear();
    std::vector<uint32_t> polygon_vertices;
    for (const uint64_t i : order) {
        for (size_t v = first[i]; v < first[i + 1]; v++) {
            const double * row = &corners[width * v];
            const std::array<double, 3> x = {row[0], row[1], row[2]};
            const auto [it, added] = index.try_emplace(x, static_cast<uint32_t>(vertices.size()));
            if (added) {
                probe::Point y{};
                for (size_t d = 0; d < N_DIM; d++) y[d] = row[d];
                vertices.push_back(y);
                k.point_values.insert(k.point_values.end(), row + 3, row + 3 + m);
                k.point_normals.insert(k.point_normals.end(), {0.0, 0.0, 0.0});
            }
            polygon_vertices.push_back(it->second);
        }
    }
    for (size_t e = 0; e + 1 < g.polygon_offsets.size(); e++) {
        const uint64_t a = g.polygon_offsets[e], b = g.polygon_offsets[e + 1];
        const probe::Point & x0 = vertices[polygon_vertices[a]];
        const probe::Point & x1 = vertices[polygon_vertices[a + 1]];
        std::array<double, 3> n{};
        if constexpr (N_DIM == 2) {
            n = {x1[1] - x0[1], x0[0] - x1[0], 0.0};
        } else {
            const probe::Point & x2 = vertices[polygon_vertices[a + 2]];
            const double t[3] = {x1[0] - x0[0], x1[1] - x0[1], x1[2] - x0[2]};
            const double u[3] = {x2[0] - x0[0], x2[1] - x0[1], x2[2] - x0[2]};
            n = {0.5 * (t[1] * u[2] - t[2] * u[1]), 0.5 * (t[2] * u[0] - t[0] * u[2]), 0.5 * (t[0] * u[1] - t[1] * u[0])};
        }
        for (uint64_t v = a; v < b; v++) {
            for (size_t d = 0; d < 3; d++) k.point_normals[3 * polygon_vertices[v] + d] += n[d];
        }
    }
    for (size_t v = 0; v < vertices.size(); v++) {
        double * n = &k.point_normals[3 * v];
        const double norm = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        if (norm > 0.0) {
            for (size_t d = 0; d < 3; d++) n[d] /= norm;
        }
    }
    g.vertices = std::move(vertices);
    g.polygon_vertices = std::move(polygon_vertices);
    g.normals.clear();
}

void Probes::select_snapshot_elements(Probe & p, const Mesh & mesh, const region::Region & r, uint32_t n_variables) {
    select_snapshot_elements(p, mesh, region::elements(mesh, r), r.dimension(), r.summary(), n_variables);
}

void Probes::select_snapshot_elements(Probe & p, const Mesh & mesh, const region::Elements & e, const int dimension,
                                      const std::string & summary, uint32_t n_variables,
                                      const std::vector<double> * vertex_values) {
    // One sample per element, at its center, in the order of the elements' cells' global ids, then position;
    // rank 0 keeps the elements' polygons (segments; nothing for points), normals and measures
    constexpr size_t W = 9;  // global cell, center, direction, measure, vertex count
    probe::CellPoints set;
    std::vector<double> local, corners;
    // From the columns, not the local vertices: a rank the surface misses sends none
    const size_t m = vertex_values ? p.continuous->codes.extent(0) - 1 : 0;
    for (size_t k = 0; k < e.size(); k++) {
        probe::Point x;
        for (size_t d = 0; d < N_DIM; d++) x[d] = e.center[k][d];
        set.cells.push_back(e.cell[k]);
        set.points.push_back(x);
        local.push_back(double(mesh.h_global_cell(e.cell[k])));
        local.insert(local.end(), e.center[k].begin(), e.center[k].end());
        local.insert(local.end(), e.direction[k].begin(), e.direction[k].end());
        local.push_back(e.measure[k]);
        local.push_back(double(e.offsets[k + 1] - e.offsets[k]));
        for (uint32_t v = e.offsets[k]; v < e.offsets[k + 1]; v++) {
            corners.insert(corners.end(), e.vertices[v].begin(), e.vertices[v].end());
            if (m > 0) {
                corners.insert(corners.end(), vertex_values->begin() + std::ptrdiff_t(v * m),
                               vertex_values->begin() + std::ptrdiff_t((v + 1) * m));
            }
        }
    }
    const size_t corner_width = 3 + m;
    const bool distributed = mesh.n_global_cells > 0;
    const std::vector<double> all = distributed ? comm::gatherv(local) : local;
    const std::vector<double> all_corners = distributed ? comm::gatherv(corners) : corners;
    set.n_global = distributed ? comm::allreduce(uint64_t(set.cells.size()), comm::Op::SUM) : set.cells.size();
    probe::Geometry & g = p.geometry;
    g.dim = static_cast<uint8_t>(dimension);
    g.type = "region " + summary;
    for (auto * points : {&g.nodes, &g.normals, &g.vertices}) points->clear();
    g.node_weights.clear();
    g.polygon_offsets.clear();
    g.polygon_vertices.clear();
    if (!distributed || comm::is_root()) {
        const size_t n = all.size() / W;
        std::vector<size_t> first(n + 1, 0);
        for (size_t i = 0; i < n; i++) first[i + 1] = first[i] + static_cast<size_t>(all[W * i + 8]);
        std::vector<uint64_t> order(n);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](uint64_t a, uint64_t b) {
            if (vertex_values && std::equal(&all[W * a], &all[W * a] + 4, &all[W * b])) {
                // Slivers of C0 surfaces can share their cell and center: their corners order them
                const double * c = all_corners.data();
                return std::lexicographical_compare(c + corner_width * first[a], c + corner_width * first[a + 1],
                                                    c + corner_width * first[b], c + corner_width * first[b + 1]);
            }
            return std::lexicographical_compare(&all[W * a], &all[W * a] + 4, &all[W * b], &all[W * b] + 4);
        });
        set.gathered_row = order;
        g.polygon_offsets = {0};
        for (const uint64_t i : order) {
            probe::Point x, d;
            for (size_t c = 0; c < N_DIM; c++) {
                x[c] = all[W * i + 1 + c];
                d[c] = all[W * i + 4 + c];
            }
            g.nodes.push_back(x);
            if (g.dim == N_DIM - 1) g.normals.push_back(d);
            g.node_weights.push_back(all[W * i + 7]);
            for (size_t v = first[i]; v < first[i + 1]; v++) {
                probe::Point y;
                for (size_t c = 0; c < N_DIM; c++) y[c] = all_corners[corner_width * v + c];
                g.polygon_vertices.push_back(static_cast<uint32_t>(g.vertices.size()));
                g.vertices.push_back(y);
            }
            g.polygon_offsets.push_back(g.polygon_vertices.size());
        }
        if (g.dim == 0) {
            g.vertices.clear();
            g.polygon_offsets.clear();
            g.polygon_vertices.clear();
        }
        if (vertex_values) weld(p, all_corners, first, order, corner_width);
    }
    p.nodes.in_cells(mesh, set, {}, n_variables);
    if (dimension == N_DIM - 1) {
        std::vector<probe::Point> normals;
        for (size_t k = 0; k < e.size(); k++) {
            probe::Point d;
            for (size_t c = 0; c < N_DIM; c++) d[c] = e.direction[k][c];
            normals.push_back(d);
        }
        p.nodes.set_normals(normals);
    }
    if (p.lagrange_degree > 0 && dimension >= 1) lagrange_elements(p, mesh);
}

void Probes::lagrange_elements(Probe & p, const Mesh & mesh) {
    // Rank 0 cuts each element into Lagrange cells and places their nodes, in sample order; each sample's rank
    // takes its nodes, so the nodes and their values do not depend on the ranks
    probe::Geometry & g = p.geometry;
    Samples & s = p.nodes;
    const uint32_t q = p.lagrange_degree;
    const bool root = !s.distributed || comm::is_root();
    std::vector<std::vector<double>> element_nodes;
    probe::Geometry out;
    if (root) {
        out.dim = g.dim;
        out.type = g.type;
        out.revolved = g.revolved;
        out.lagrange = true;
        out.polygon_offsets = {0};
        struct Rule {
            std::vector<lagrange::Point> reference;
            std::vector<double> linear;
        };
        std::map<lagrange::Shape, Rule> rules;
        const auto rule = [&](lagrange::Shape shape) -> const Rule & {
            Rule & r = rules[shape];
            if (r.reference.empty()) {
                r.reference = lagrange::reference_nodes(shape, q);
                r.linear = lagrange::basis(shape, 1, r.reference);
            }
            return r;
        };
        const uint64_t n = s.n_global;
        const bool segments = !g.segments.empty();
        if ((segments ? g.segments.size() / 2 : std::max<size_t>(g.polygon_offsets.size(), 1) - 1) != n) {
            throw std::logic_error("probe " + p.name + ": its elements are not its samples");
        }
        element_nodes.resize(n);
        std::vector<probe::Point> corners;
        for (uint64_t k = 0; k < n; k++) {
            corners.clear();
            if (segments) {
                corners = {g.segments[2 * k], g.segments[2 * k + 1]};
            } else {
                for (uint64_t v = g.polygon_offsets[k]; v < g.polygon_offsets[k + 1]; v++) {
                    corners.push_back(g.vertices[g.polygon_vertices[v]]);
                }
            }
            // Its pieces, by their corners
            std::vector<std::pair<lagrange::Shape, std::vector<size_t>>> pieces;
            if (g.dim == 1) {
                pieces.push_back({lagrange::Shape::CURVE, {0, 1}});
            } else if (corners.size() == 4) {
                pieces.push_back({lagrange::Shape::QUADRILATERAL, {0, 1, 2, 3}});
            } else {
                for (size_t j = 1; j + 1 < corners.size(); j++) pieces.push_back({lagrange::Shape::TRIANGLE, {0, j, j + 1}});
            }
            const double length = segments ? std::hypot(corners[1][0] - corners[0][0], corners[1][1] - corners[0][1]) : 0.0;
            for (const auto & [shape, idx] : pieces) {
                const Rule & r = rule(shape);
                for (size_t l = 0; l < r.reference.size(); l++) {
                    probe::Point x{};
                    for (size_t d = 0; d < N_DIM; d++) {
                        double v = 0.0;
                        for (size_t c = 0; c < idx.size(); c++) v += r.linear[l * idx.size() + c] * corners[idx[c]][d];
                        x[d] = v;
                    }
                    out.polygon_vertices.push_back(static_cast<uint32_t>(out.nodes.size()));
                    out.nodes.push_back(x);
                    element_nodes[k].insert(element_nodes[k].end(), x.begin(), x.end());
                    if (!g.normals.empty()) out.normals.push_back(g.normals[k]);
                    if (!g.arc_length.empty()) out.arc_length.push_back(g.arc_length[k] + (r.reference[l][0] - 0.5) * length);
                }
                out.polygon_offsets.push_back(out.polygon_vertices.size());
                out.cell_types.push_back(lagrange::vtk_type(shape));
            }
        }
    }
    // Each sample's nodes on its rank: rows of their count then their coordinates
    size_t width = 1;
    for (const auto & e : element_nodes) width = std::max(width, 1 + e.size());
    if (s.distributed) width = static_cast<size_t>(comm::allreduce(uint64_t(width), comm::Op::MAX));
    std::vector<double> rows;
    if (root) {
        rows.assign(element_nodes.size() * width, 0.0);
        for (size_t k = 0; k < element_nodes.size(); k++) {
            rows[k * width] = double(element_nodes[k].size() / N_DIM);
            std::copy(element_nodes[k].begin(), element_nodes[k].end(), rows.begin() + std::ptrdiff_t(k * width + 1));
        }
    }
    const std::vector<double> local = s.scatter(rows, width);
    std::vector<size_t> first = {0};
    std::vector<probe::Point> points;
    for (size_t i = 0; i < s.host_cells.size(); i++) {
        const size_t m = static_cast<size_t>(local[i * width]);
        for (size_t j = 0; j < m; j++) {
            probe::Point x;
            for (size_t d = 0; d < N_DIM; d++) x[d] = local[i * width + 1 + j * N_DIM + d];
            points.push_back(x);
        }
        first.push_back(points.size());
    }
    // Rank 0's row of each node: the nodes of the samples before its sample's row, then its place
    std::vector<uint64_t> row;
    if (root) {
        std::vector<uint64_t> count_of_row(element_nodes.size() + 1, 0);
        for (size_t k = 0; k < element_nodes.size(); k++) count_of_row[s.gathered_row[k] + 1] = element_nodes[k].size() / N_DIM;
        std::partial_sum(count_of_row.begin(), count_of_row.end(), count_of_row.begin());
        row.reserve(out.nodes.size());
        for (size_t k = 0; k < element_nodes.size(); k++) {
            for (uint64_t j = 0; j < element_nodes[k].size() / N_DIM; j++) row.push_back(count_of_row[s.gathered_row[k]] + j);
        }
    }
    const uint64_t n_global = s.distributed ? comm::allreduce(uint64_t(points.size()), comm::Op::SUM) : points.size();
    s.expand(mesh, first, points, n_global, std::move(row), static_cast<uint32_t>(p.codes.extent(0)));
    if (root) {
        g = std::move(out);
    } else {
        g.nodes.clear();
        g.normals.clear();
        g.vertices.clear();
        g.polygon_offsets.clear();
        g.polygon_vertices.clear();
        g.node_weights.clear();
        g.arc_length.clear();
        g.segments.clear();
        g.cell_types.clear();
        g.lagrange = true;
    }
}

void Probes::Samples::expand(const Mesh & mesh, const std::vector<size_t> & first,
                             const std::vector<probe::Point> & points, const uint64_t n_global_nodes,
                             std::vector<uint64_t> row, const uint32_t n_variables) {
    const auto h_inside = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), inside);
    const auto h_faces = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), faces);
    const auto h_normals = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), normals);
    std::vector<uint8_t> is_inside(host_cells.size(), 0);
    for (size_t j = 0; j < h_inside.extent(0); j++) is_inside[h_inside(j)] = 1;
    const bool on_face = h_faces.extent(0) > 0, oriented = h_normals.extent(0) > 0;
    std::vector<uint32_t> cells_out, inside_out, faces_out;
    std::vector<rtype> offsets, distances, radii;
    std::vector<probe::Point> normals_out;
    for (size_t i = 0; i + 1 < first.size(); i++) {
        const uint32_t c = host_cells[i];
        for (size_t k = first[i]; k < first[i + 1]; k++) {
            const uint32_t sample = static_cast<uint32_t>(cells_out.size());
            cells_out.push_back(c);
            probe::Point n{};
            if (oriented) {
                for (size_t d = 0; d < N_DIM; d++) n[d] = static_cast<double>(h_normals(i, d));
                normals_out.push_back(n);
            }
            double dn = 0.0;
            if (is_inside[i]) {
                inside_out.push_back(sample);
                for (size_t d = 0; d < N_DIM; d++) {
                    const double r = points[k][d] - static_cast<double>(mesh.h_cell_coords(c, d));
                    offsets.push_back(static_cast<rtype>(r));
                    dn += r * n[d];
                }
            }
            if (on_face) {
                faces_out.push_back(h_faces(i));
                distances.push_back(static_cast<rtype>(dn));
            }
            if (mesh.axisymmetric) radii.push_back(static_cast<rtype>(points[k][1]));
        }
    }
    n_global = n_global_nodes;
    gathered_row = std::move(row);
    allocate_samples(*this, cells_out, inside_out, offsets, n_variables);
    if (on_face) {
        faces = to_device(faces_out, "probe_faces");
        distance = to_device(distances, "probe_distance");
    }
    if (oriented) set_normals(normals_out);
    if (mesh.axisymmetric) radius = to_device(radii, "probe_radius");
}

void Probes::select_elements(Probe & p, const Mesh & mesh, const region::Region & r, uint32_t n_variables,
                             const bool per_cell) {
    select_elements(p, mesh, region::elements(mesh, r), r.dimension(), r.summary(), n_variables, per_cell);
}

void Probes::select_elements(Probe & p, const Mesh & mesh, region::Elements e, const int dimension,
                             const std::string & summary, uint32_t n_variables, const bool per_cell) {
    std::vector<probe::Point> normals;
    const probe::CellPoints set = element_samples(p, mesh, std::move(e), per_cell, normals);
    p.quadrature.in_cells(mesh, set, {}, n_variables);
    if (!per_cell) p.quadrature.set_normals(normals);
    p.geometry.dim = static_cast<uint8_t>(dimension);
    p.geometry.type = "region " + summary;
}

probe::CellPoints Probes::element_samples(Probe & p, const Mesh & mesh, region::Elements e, const bool per_cell,
                                          std::vector<probe::Point> & normals) {
    // The quadrature points of the region's elements, in the order of their cells' global ids, then position;
    // cell averages without normals are the same summed per cell: one sample each
    p.geometry.quad_weights.clear();
    if (per_cell) {
        std::map<uint32_t, std::pair<double, std::array<double, 3>>> cells;
        for (size_t k = 0; k < e.size(); k++) {
            auto & [w, x] = cells[e.cell[k]];
            for (uint32_t q = e.quad_offsets[k]; q < e.quad_offsets[k + 1]; q++) {
                w += e.quad_weights[q];
                for (size_t d = 0; d < 3; d++) x[d] += e.quad_weights[q] * e.quad_points[q][d];
            }
        }
        region::Elements merged;
        for (const auto & [c, wx] : cells) {
            merged.cell.push_back(c);
            std::array<double, 3> x = wx.second;
            for (double & v : x) v /= wx.first;
            merged.quad_points.push_back(x);
            merged.quad_weights.push_back(wx.first);
            merged.quad_normals.push_back({0.0, 0.0, 0.0});
            merged.quad_offsets.push_back(static_cast<uint32_t>(merged.quad_points.size()));
        }
        e = std::move(merged);
    }
    probe::CellPoints set;
    normals.clear();
    std::vector<double> local;  // global cell, x, y, z, weight
    for (size_t k = 0; k < e.size(); k++) {
        for (uint32_t q = e.quad_offsets[k]; q < e.quad_offsets[k + 1]; q++) {
            probe::Point x, n;
            for (size_t d = 0; d < N_DIM; d++) {
                x[d] = e.quad_points[q][d];
                n[d] = e.quad_normals[q][d];
            }
            set.cells.push_back(e.cell[k]);
            set.points.push_back(x);
            normals.push_back(n);
            local.push_back(double(mesh.h_global_cell(e.cell[k])));
            local.insert(local.end(), e.quad_points[q].begin(), e.quad_points[q].end());
            local.push_back(e.quad_weights[q]);
        }
    }
    const bool distributed = mesh.n_global_cells > 0;
    const std::vector<double> all = distributed ? comm::gatherv(local) : local;
    set.n_global = distributed ? comm::allreduce(uint64_t(set.cells.size()), comm::Op::SUM) : set.cells.size();
    constexpr size_t W = 5;
    if (!distributed || comm::is_root()) {
        std::vector<uint64_t> order(all.size() / W);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](uint64_t a, uint64_t b) {
            return std::lexicographical_compare(&all[W * a], &all[W * a] + 4, &all[W * b], &all[W * b] + 4);
        });
        set.gathered_row = order;
        for (const uint64_t i : order) p.geometry.quad_weights.push_back(all[W * i + 4]);
        if (p.isosurface) {
            p.isosurface->quad_cells.clear();
            for (const uint64_t i : order) p.isosurface->quad_cells.push_back(static_cast<uint64_t>(all[W * i]));
        }
    }
    return set;
}

namespace {

using probe::Vec3;

Vec3 vec3(const auto & x) {
    Vec3 v{0.0, 0.0, 0.0};
    for (size_t d = 0; d < N_DIM; d++) v[d] = static_cast<double>(x[d]);
    return v;
}

Vec3 minus(const Vec3 & a, const Vec3 & b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }

double dot3(const Vec3 & a, const Vec3 & b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

Vec3 cross3(const Vec3 & a, const Vec3 & b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}

double segment_distance(const Vec3 & x, const Vec3 & a, const Vec3 & b) {
    const Vec3 ab = minus(b, a);
    const double l2 = dot3(ab, ab);
    const double t = l2 > 0.0 ? std::clamp(dot3(minus(x, a), ab) / l2, 0.0, 1.0) : 0.0;
    const Vec3 e = minus(x, {a[0] + t * ab[0], a[1] + t * ab[1], a[2] + t * ab[2]});
    return std::sqrt(dot3(e, e));
}

double triangle_distance(const Vec3 & x, const Vec3 & a, const Vec3 & b, const Vec3 & c) {
    const Vec3 n = cross3(minus(b, a), minus(c, a));
    const double n2 = dot3(n, n);
    if (n2 > 0.0) {
        const Vec3 ax = minus(x, a);
        const bool inside = dot3(cross3(minus(b, a), ax), n) >= 0.0 && dot3(cross3(minus(c, b), minus(x, b)), n) >= 0.0 &&
                            dot3(cross3(minus(a, c), minus(x, c)), n) >= 0.0;
        if (inside) return std::fabs(dot3(ax, n)) / std::sqrt(n2);
    }
    return std::min({segment_distance(x, a, b), segment_distance(x, b, c), segment_distance(x, c, a)});
}

/** @brief Distance from each point to the nearest boundary face of the mesh, with that face's zone (collective). */
std::vector<std::pair<double, std::string>> boundary_distances(const Mesh & mesh, const std::vector<probe::Point> & points) {
    std::vector<double> best(points.size(), std::numeric_limits<double>::infinity());
    std::vector<std::string> zone(points.size());
    for (const FaceZone & z : mesh.h_face_zones()) {
        if (z.get_type() != FaceZoneType::BOUNDARY) continue;
        for (uint32_t i = 0; i < z.n_faces(); i++) {
            const uint32_t f = z.h_faces(i);
            const uint32_t n = mesh.h_n_nodes_of_face(f);
            std::vector<Vec3> nodes;
            for (uint32_t k = 0; k < n; k++) {
                const uint32_t v = mesh.h_node_of_face(f, k);
                Vec3 y{0.0, 0.0, 0.0};
                for (size_t d = 0; d < N_DIM; d++) y[d] = static_cast<double>(mesh.h_node_coords(v, d));
                nodes.push_back(y);
            }
            Vec3 center{0.0, 0.0, 0.0};
            for (size_t d = 0; d < N_DIM; d++) center[d] = static_cast<double>(mesh.h_face_coords(f, d));
            for (size_t p = 0; p < points.size(); p++) {
                const Vec3 x = vec3(points[p]);
                double r = std::numeric_limits<double>::infinity();
                if (N_DIM == 2 || n == 2) {
                    r = segment_distance(x, nodes[0], nodes[n - 1]);
                } else {
                    for (uint32_t k = 0; k < n; k++) r = std::min(r, triangle_distance(x, center, nodes[k], nodes[(k + 1) % n]));
                }
                if (r < best[p]) {
                    best[p] = r;
                    zone[p] = z.get_name();
                }
            }
        }
    }
    if (mesh.n_global_cells > 0) {
        const std::vector<double> all = comm::allgatherv(best);
        std::string names;
        for (const auto & z : zone) names += z + "\n";
        const std::vector<std::string> all_names = comm::allgather(names);
        for (size_t r = 0; r < all_names.size(); r++) {
            std::istringstream in(all_names[r]);
            for (size_t p = 0; p < points.size(); p++) {
                std::string name;
                std::getline(in, name);
                if (all[r * points.size() + p] < best[p]) {
                    best[p] = all[r * points.size() + p];
                    zone[p] = name;
                }
            }
        }
    }
    std::vector<std::pair<double, std::string>> out;
    for (size_t p = 0; p < points.size(); p++) out.emplace_back(best[p], zone[p]);
    return out;
}

/** @brief ", 0.3 m from boundary zone right" for a boundary_distances entry. */
std::string nearest_text(const std::pair<double, std::string> & nearest) {
    if (!std::isfinite(nearest.first)) return ", in a mesh without boundary faces";
    return ", " + units::with(logging::real(nearest.first), "m") + " from boundary zone " + nearest.second;
}

std::string point_text(const probe::Point & x) {
    std::string out = "(";
    for (size_t d = 0; d < N_DIM; d++) out += (d ? ", " : "") + logging::real(x[d]);
    return out + ")";
}

} // namespace

namespace {

/** @brief A curve sampled on its cells: its share outside the mesh, with a warning, as JSON ("" if none). */
std::string clip_curves(const probe::Geometry & g, const double length, const std::string & key) {
    double kept = 0.0;
    for (const double w : g.node_weights) kept += w;
    const double share = length > 0.0 ? 1.0 - kept / length : 0.0;
    if (!(share > CLIPPED_SHARE)) return "";
    logging::warning(diagnostic_code::PROBE_OUTSIDE,
                     key + ": " + logging::real(100.0 * share) + "% of its length lies outside the mesh and is not sampled.");
    return json::Object().add("length_fraction", share).str();
}

} // namespace

std::string Probes::clip_to_mesh(probe::Geometry & g, const Mesh & mesh, const std::string & key, size_t line) {
    constexpr size_t SHOWN = 3;
    std::vector<uint8_t> keep, keep_quad(g.quad_points.size(), 1);
    locate_points(mesh, g.nodes, &keep);
    if (!g.quad_points.empty()) locate_points(mesh, g.quad_points, &keep_quad);
    std::vector<uint64_t> out;
    for (uint64_t i = 0; i < keep.size(); i++) {
        if (!keep[i]) out.push_back(i);
    }
    const size_t kept_quad = static_cast<size_t>(std::count(keep_quad.begin(), keep_quad.end(), uint8_t(1)));
    if (out.empty() && kept_quad == keep_quad.size()) return "";
    const std::string docs = "docs/guide/probes.md#samples-outside-the-domain";
    const size_t n = g.nodes.size();
    if (g.dim == 0) {
        std::vector<probe::Point> shown;
        for (size_t k = 0; k < std::min(SHOWN, out.size()); k++) shown.push_back(g.nodes[out[k]]);
        const auto nearest = boundary_distances(mesh, shown);
        std::string message = n == 1 ? "the point " : logging::count(out.size()) + " of " + logging::count(n) + " points lie outside the mesh: ";
        for (size_t k = 0; k < shown.size(); k++) {
            if (n > 1) message += std::string(k ? "; " : "") + "point " + std::to_string(out[k]) + " ";
            message += units::with(point_text(shown[k]), "m") + (n == 1 ? " lies outside the mesh" : "") + nearest_text(nearest[k]);
        }
        if (out.size() > shown.size()) message += "; and " + logging::count(out.size() - shown.size()) + " more";
        throw InputError(Diagnostic{.key = key,
                                    .line = line,
                                    .message = message,
                                    .fix = "Move the points inside the domain; a point on a boundary face counts as inside",
                                    .docs = docs});
    }
    if (out.size() == n || kept_quad == 0) {
        const auto nearest = boundary_distances(mesh, {g.nodes[0]});
        throw InputError(Diagnostic{.key = key,
                                    .line = line,
                                    .message = "lies entirely outside the mesh: its first sample is " +
                                               units::with(point_text(g.nodes[0]), "m") + nearest_text(nearest[0]),
                                    .fix = "Move or resize it so that it crosses the domain",
                                    .docs = docs});
    }
    // The dropped part: its share of the length (area) the quadrature weighs, and its runs of samples
    const std::vector<double> & weights = g.quad_points.empty() ? g.node_weights : g.quad_weights;
    const std::vector<uint8_t> & kept = g.quad_points.empty() ? keep : keep_quad;
    double total = 0.0, dropped = 0.0;
    for (size_t i = 0; i < weights.size(); i++) {
        total += weights[i];
        dropped += kept[i] ? 0.0 : weights[i];
    }
    const char * measure = g.dim == 1 ? "length" : g.dim == 2 ? "area" : "volume";
    json::Object clipped;
    clipped.add("dropped", out.size()).add("of", n);
    std::string share;
    if (total > 0.0) {
        clipped.raw(std::string(measure) + "_fraction", json::number(dropped / total));
        share = " (" + logging::real(100.0 * dropped / total) + "% of its " + measure + ")";
    }
    std::string runs;
    size_t n_runs = 0;
    for (size_t k = 0; k < out.size();) {
        size_t e = k;
        while (e + 1 < out.size() && out[e + 1] == out[e] + 1) e++;
        if (n_runs++ < SHOWN) {
            runs += std::string(runs.empty() ? "" : ", ") +
                    (e == k ? "sample " + std::to_string(out[k]) + " at " + point_text(g.nodes[out[k]])
                            : "samples " + std::to_string(out[k]) + " to " + std::to_string(out[e]) + " from " +
                                  point_text(g.nodes[out[k]]) + " to " + point_text(g.nodes[out[e]]));
        }
        k = e + 1;
    }
    if (n_runs > SHOWN) runs += " and " + logging::count(n_runs - SHOWN, "more run");
    logging::warning(diagnostic_code::PROBE_OUTSIDE,
                     key + ": " + logging::count(out.size()) + " of " + logging::count(n, "sample") + share +
                         " lie outside the mesh and are not sampled: " + units::with(runs, "m") + ".");
    g = probe::clip(g, keep, keep_quad);
    return clipped.str();
}

void Probes::Samples::locate(const Mesh & mesh, const std::vector<probe::Point> & points, uint32_t n_variables,
                             const std::vector<probe::Point> & point_normals, const PointLocator * locator,
                             std::vector<uint8_t> * in_cell) {
    n_global = points.size();
    std::vector<uint8_t> contained;
    const std::vector<int32_t> cell_of = locator ? locator->locate(points, &contained) : locate_points(mesh, points, &contained);
    if (in_cell) *in_cell = contained;
    ids.clear();
    located = true;
    std::vector<uint32_t> h_cells, h_inside;
    std::vector<rtype> h_offsets;
    for (uint64_t p = 0; p < points.size(); p++) {
        if (cell_of[p] < 0) continue;
        const uint32_t c = static_cast<uint32_t>(cell_of[p]);
        if (contained[p]) {
            h_inside.push_back(static_cast<uint32_t>(ids.size()));
            for (size_t d = 0; d < N_DIM; d++) {
                h_offsets.push_back(static_cast<rtype>(points[p][d] - static_cast<double>(mesh.h_cell_coords(c, d))));
            }
        }
        ids.push_back(p);
        h_cells.push_back(c);
    }
    allocate_samples(*this, h_cells, h_inside, h_offsets, n_variables);
    if (!point_normals.empty()) {
        std::vector<probe::Point> local;
        for (uint64_t id : ids) local.push_back(point_normals[id]);
        set_normals(local);
    }
    order(mesh);
}

void Probes::set_reconstruction(const FaceReconstruction * r) {
    reconstruction = point_reconstruction(r);
    polynomial_degree = r && r->get_type() == FaceReconstructionType::TENO ? static_cast<const TENO *>(r)->degree : 0;
}

std::string Probes::Probe::sampling_json() const {
    const bool point = sampling == Sampling::POINT;
    json::Object b;
    b.add("schema", snapshot_block::PROBE_SAMPLING).add("version", snapshot_block::PROBE_SAMPLING_VERSION);
    b.add("probe", name).add("sampling", point ? "point" : "cell");
    b.raw("reconstruction", point ? reconstruction.json() : "null");
    if (!continuity.empty()) b.add("continuity", continuity);
    std::string list = "[";
    const double window_start = average_t_last - average_weight;
    for (size_t v = 0; v < variables.size(); v++) {
        json::Object o;
        o.add("name", variables[v]).add("value", value_kinds[v]);
        if (average) {
            o.raw("average", json::Object()
                                 .add("kind", "reynolds")
                                 .raw("of", "[" + json::quote(variables[v].substr(5)) + "]")
                                 .add("weighting", "time")
                                 .raw("start", json::number(window_start))
                                 .str());
        }
        list += (list.size() > 1 ? "," : "") + o.str();
    }
    b.raw("variables", list + "]");
    if (locations.empty()) {
        b.raw("points", "null");
    } else {
        std::string requested = "[", cell = "[", centroid = "[", distance = "[";
        auto point_json = [](const probe::Point & x) {
            std::string s = "[";
            for (size_t d = 0; d < N_DIM; d++) s += (d ? "," : "") + json::number(x[d]);
            return s + "]";
        };
        double max_distance = 0.0, sum = 0.0;
        for (size_t i = 0; i < locations.size(); i++) {
            const Location & l = locations[i];
            const probe::Point & x = geometry.nodes[i];
            double d2 = 0.0;
            for (size_t d = 0; d < N_DIM; d++) d2 += (x[d] - l.centroid[d]) * (x[d] - l.centroid[d]);
            const double r = point ? 0.0 : std::sqrt(d2);
            const char * sep = i ? "," : "";
            requested += sep + point_json(x);
            cell += sep + std::to_string(l.cell);
            centroid += sep + point_json(l.centroid);
            distance += sep + json::number(r);
            max_distance = std::max(max_distance, r);
            sum += r;
        }
        b.raw("points", json::Object()
                            .add("n", locations.size())
                            .add("max_distance", max_distance)
                            .add("mean_distance", sum / static_cast<double>(locations.size()))
                            .raw("requested", requested + "]")
                            .raw("cell", cell + "]")
                            .raw("centroid", centroid + "]")
                            .raw("distance", distance + "]")
                            .str());
    }
    b.raw("clipped", clipped.empty() ? "null" : clipped);
    b.raw("measures", measures.empty() ? "null" : measures);
    json::Object units;
    if (!locations.empty()) {
        for (const char * k : {"points.requested", "points.centroid", "points.distance", "points.max_distance",
                               "points.mean_distance"}) {
            units.add(k, units::of(dim::length));
        }
    }
    if (average) units.add("variables.average.start", units::of(dim::time));
    if (!measures.empty()) {
        const auto [volume, surface] = measure_names(geometry.revolved);
        for (const char * part : {"region", "in_domain"}) {
            units.add(std::string("measures.") + part + "." + volume, units::of(volume_dimension(geometry.revolved)));
            units.add(std::string("measures.") + part + "." + surface, units::of(surface_dimension(geometry.revolved)));
        }
    }
    b.raw("units", units.str());
    return b.str();
}

std::vector<Probes::Location> Probes::Samples::locations(const Mesh & mesh) const {
    // Per local sample: global cell, centroid
    constexpr size_t WIDTH = N_DIM + 1;
    std::vector<double> local;
    for (size_t i = 0; i < host_cells.size(); i++) {
        local.push_back(static_cast<double>(mesh.h_global_cell(host_cells[i])));
        for (size_t d = 0; d < N_DIM; d++) local.push_back(static_cast<double>(mesh.h_cell_coords(host_cells[i], d)));
    }
    const std::vector<double> all = distributed ? comm::gatherv(local) : local;
    if (distributed && !comm::is_root()) return {};
    std::vector<Location> out(n_global);
    for (uint64_t p = 0; p < n_global; p++) {
        const double * row = all.data() + gathered_row[p] * WIDTH;
        out[p].cell = static_cast<uint64_t>(row[0]);
        for (size_t d = 0; d < N_DIM; d++) out[p].centroid[d] = row[1 + d];
    }
    return out;
}

void Probes::Samples::select(const Mesh & mesh, const std::vector<uint32_t> & owned_cells, uint32_t n_variables) {
    std::vector<uint64_t> global(owned_cells.size());
    for (size_t i = 0; i < owned_cells.size(); i++) global[i] = mesh.h_global_cell(owned_cells[i]);
    std::vector<uint64_t> all = mesh.n_global_cells > 0 ? comm::allgatherv(global) : global;
    std::sort(all.begin(), all.end());
    n_global = all.size();
    for (const uint64_t g : global) {
        ids.push_back(static_cast<uint64_t>(std::lower_bound(all.begin(), all.end(), g) - all.begin()));
    }
    cells = to_device(owned_cells, "probe_cells");
    host_cells = owned_cells;
    W = Kokkos::View<rtype *[N_CONSERVATIVE]>("probe_W", owned_cells.size());
    values = Kokkos::View<rtype **, Kokkos::LayoutRight>("probe_values", owned_cells.size(), n_variables);
    order(mesh);
}

void Probes::Samples::order(const Mesh & mesh) {
    distributed = mesh.n_global_cells > 0;
    const std::vector<uint64_t> all = distributed ? comm::gatherv(ids) : ids;
    if (comm::is_root() || !distributed) {
        if (all.size() != n_global) throw std::logic_error("probe samples held by no rank or by several");
        gathered_row.assign(n_global, 0);
        for (uint64_t r = 0; r < all.size(); r++) gathered_row[all[r]] = r;
    }
}

void Probes::Samples::on_faces(const Mesh & mesh, const probe::FaceSet & set, uint32_t n_variables) {
    n_global = set.n_global;
    distributed = mesh.n_global_cells > 0;
    gathered_row = set.gathered_row;
    const size_t n = set.faces.size();
    std::vector<uint32_t> h_cells, h_inside;
    std::vector<rtype> h_offsets;
    faces = to_device(set.faces, "probe_faces");
    normals = Kokkos::View<rtype *[N_DIM]>("probe_normals", n);
    distance = Kokkos::View<rtype *>("probe_distance", n);
    auto h_normals = Kokkos::create_mirror_view(normals);
    auto h_distance = Kokkos::create_mirror_view(distance);
    for (size_t i = 0; i < n; i++) {
        const uint32_t f = set.faces[i];
        const uint32_t c = static_cast<uint32_t>(mesh.h_cells_of_face(f, 0));
        h_cells.push_back(c);
        h_inside.push_back(static_cast<uint32_t>(i));
        double area = 0.0, dn = 0.0;
        for (size_t d = 0; d < N_DIM; d++) area += std::pow(static_cast<double>(mesh.h_face_normals(f, d)), 2);
        area = std::sqrt(area);
        for (size_t d = 0; d < N_DIM; d++) {
            const double r = static_cast<double>(mesh.h_face_coords(f, d)) - static_cast<double>(mesh.h_cell_coords(c, d));
            const double nd = static_cast<double>(mesh.h_face_normals(f, d)) / area;
            h_offsets.push_back(static_cast<rtype>(r));
            h_normals(i, d) = static_cast<rtype>(nd);
            dn += r * nd;
        }
        h_distance(i) = static_cast<rtype>(dn);
    }
    Kokkos::deep_copy(normals, h_normals);
    Kokkos::deep_copy(distance, h_distance);
    allocate_samples(*this, h_cells, h_inside, h_offsets, n_variables);
}

void Probes::Samples::in_cells(const Mesh & mesh, const probe::CellPoints & set, const std::vector<probe::Point> & n,
                               uint32_t n_variables) {
    n_global = set.n_global;
    distributed = mesh.n_global_cells > 0;
    gathered_row = set.gathered_row;
    std::vector<uint32_t> h_inside;
    std::vector<rtype> h_offsets;
    for (size_t i = 0; i < set.cells.size(); i++) {
        if (!set.averages.empty() && set.averages[i]) continue;
        h_inside.push_back(static_cast<uint32_t>(i));
        for (size_t d = 0; d < N_DIM; d++) {
            h_offsets.push_back(static_cast<rtype>(set.points[i][d] - static_cast<double>(mesh.h_cell_coords(set.cells[i], d))));
        }
    }
    allocate_samples(*this, set.cells, h_inside, h_offsets, n_variables);
    set_normals(std::vector<probe::Point>(set.cells.size(), n.empty() ? probe::Point{} : n[0]));
}

void Probes::Samples::set_normals(const std::vector<probe::Point> & n) {
    normals = Kokkos::View<rtype *[N_DIM]>("probe_normals", n.size());
    auto h = Kokkos::create_mirror_view(normals);
    for (size_t i = 0; i < n.size(); i++) {
        for (size_t d = 0; d < N_DIM; d++) h(i, d) = static_cast<rtype>(n[i][d]);
    }
    Kokkos::deep_copy(normals, h);
}

void Probes::Samples::evaluate(Sampling sampling, Kokkos::View<int32_t *> codes, const ProbeFields & fields,
                               const ProbeReference & reference, bool need_gradients, bool diffusive) {
    if (c0) {
        c0->evaluate(values, codes, fields, reference);
        return;
    }
    const uint32_t n = static_cast<uint32_t>(cells.extent(0));
    const uint32_t n_vars = static_cast<uint32_t>(codes.extent(0));
    const uint32_t * counted = count.data();
    const auto cell = cells;
    const auto code = codes;
    const auto out = values;
    const CellSampler sampler = fields.cells;
    const bool on_faces = faces.extent(0) > 0;
    const bool has_normals = normals.extent(0) > 0;
    if (sampling == Sampling::CELL && !has_normals) {
        gated::parallel_for("probe_cell_values", n, KOKKOS_LAMBDA(const uint32_t i) {
            if (counted && i >= *counted) return;
            for (uint32_t v = 0; v < n_vars; v++) out(i, v) = sampler(cell(i), code(v));
        });
        return;
    }
    constexpr uint8_t E = N_DIM + 1;
    const auto G = fields.gradients;
    if (sampling == Sampling::POINT || need_gradients) {
        const auto gradient = fields.gradient;
        const auto unique = unique_cells;
        const uint32_t * n_unique = unique_count.data();
        gated::parallel_for("probe_gradients", unique.extent(0), KOKKOS_LAMBDA(const uint32_t i) {
            if (n_unique && i >= *n_unique) return;
            gradient(unique(i));
        });
    }
    // The trace: the cell average (from the current conservatives), or the reconstruction at the sample
    const auto Ws = W;
    gated::parallel_for("probe_cell_W", n, KOKKOS_LAMBDA(const uint32_t s) {
        if (counted && s >= *counted) return;
        const uint32_t c = cell(s);
        Ws(s, 0) = sampler.U(c, 0);
        for (uint8_t i = 0; i <= N_DIM; i++) Ws(s, 1 + i) = sampler.P(c, i);
    });
    if (sampling == Sampling::POINT) {
        const auto Wc = fields.W;
        const auto in_cells = inside_cells;
        const auto in_offsets = inside_offsets;
        const auto in_W = inside_W;
        // Linear least squares, kept where the reconstruction has no admissible polynomial value
        gated::parallel_for("probe_linear_values", in_cells.extent(0), KOKKOS_LAMBDA(const uint32_t j) {
            if (counted && j >= *counted) return;
            const uint32_t c = in_cells(j);
            rtype Wq[N_CONSERVATIVE];
            FOR_I_CONSERVATIVE {
                Wq[i] = Wc(c, i);
                for (uint8_t d = 0; d < N_DIM; d++) Wq[i] += G(c, i, d) * in_offsets(j, d);
            }
            const bool admissible = Wq[0] > 0.0_r && Wq[E] > 0.0_r;
            FOR_I_CONSERVATIVE in_W(j, i) = admissible ? Wq[i] : Wc(c, i);
        });
        const bool exact_gradients = polynomial_gradients && fields.reconstruction;
        if (exact_gradients) {
            gated::fill(inside_exact, uint8_t(0));
            fields.reconstruction->point_gradients(Wc, in_cells, in_offsets, in_W, inside_dW, inside_exact, true);
        } else if (fields.reconstruction) {
            fields.reconstruction->point_values(Wc, in_cells, in_offsets, in_W, true, true);
        }
        const auto in = inside;
        gated::parallel_for("probe_point_W", in.extent(0), KOKKOS_LAMBDA(const uint32_t j) {
            if (counted && j >= *counted) return;
            FOR_I_CONSERVATIVE Ws(in(j), i) = in_W(j, i);
        });
        if (species_points.extent(0) > 0) {
            // C0 projections' samples: all inside their cells, in order, in runs of one cell each (unique_first)
            if (!fields.species) throw std::logic_error("Probes: mass fractions at points without ScalarPointValues");
            fields.species->prepare(fields.scalars, Wc, unique_cells, unique_count.data());
            fields.species->evaluate(fields.scalars, unique_cells, unique_first, 0, unique_count.data(), in_offsets,
                                     species_points);
        }
        if (polynomial_gradients) {
            // The polynomial's gradients where it has them, the cell's elsewhere
            const auto dWs = dW;
            const auto ex = exact;
            gated::parallel_for("probe_cell_dW", n, KOKKOS_LAMBDA(const uint32_t s) {
                const uint32_t c = cell(s);
                ex(s) = 0;
                FOR_I_CONSERVATIVE for (uint8_t d = 0; d < N_DIM; d++) dWs(s, i, d) = G(c, i, d);
            });
            if (exact_gradients) {
                const auto in_dW = inside_dW;
                const auto in_exact = inside_exact;
                // The last slot: the gradient of p / rho, which the temperature's follows at the cell's composition
                gated::parallel_for("probe_point_dW", in.extent(0), KOKKOS_LAMBDA(const uint32_t j) {
                    if (!in_exact(j)) return;
                    const uint32_t s = in(j);
                    ex(s) = 1;
                    const rtype pv = in_W(j, E) / in_W(j, 0);
                    for (uint8_t d = 0; d < N_DIM; d++) {
                        for (uint8_t i = 0; i < E; i++) dWs(s, i, d) = in_dW(j, i, d);
                        dWs(s, E, d) = (in_dW(j, E, d) - pv * in_dW(j, 0, d)) / in_W(j, 0);
                    }
                });
            }
        }
    }

    const Euler physics = fields.physics;
    const auto cell_gamma = fields.cell_gamma;
    const bool mixture = cell_gamma.extent(0) > 0;
    const auto face = faces;
    const auto normal = normals;
    const auto dist = distance;
    const BoundaryData boundaries = fields.boundaries;
    const bool viscous = fields.viscous;
    if (on_faces) {
        // The state the boundary condition sets on the face
        gated::parallel_for("probe_face_state", n, KOKKOS_LAMBDA(const uint32_t s) {
            const uint32_t c = cell(s), f = face(s);
            const BoundaryCondition & bc = boundaries.bcs(boundaries.face_bc(f));
            rtype Wf[N_CONSERVATIVE], nv[N_DIM];
            FOR_I_CONSERVATIVE Wf[i] = Ws(s, i);
            FOR_I_DIM nv[i] = normal(s, i);
            const rtype R_c = mixture ? sampler.P(c, N_DIM) / (sampler.U(c, 0) * sampler.P(c, N_DIM + 1)) : physics.R;
            const rtype g = mixture ? cell_gamma(c) : physics.gamma;
            const rtype u_n = dot<N_DIM>(Wf + 1, nv);
            if (bc.is_wall() && viscous) {
                FOR_I_DIM Wf[1 + i] = bc.data[1 + i];
                if (bc.type == BoundaryType::WALL_ISOTHERMAL) Wf[0] = Wf[E] / (R_c * bc.data[0]);
            } else if (bc.is_wall() || bc.type == BoundaryType::SYMMETRY) {
                FOR_I_DIM Wf[1 + i] -= u_n * nv[i];
            } else if (((bc.type == BoundaryType::INLET_STATE || bc.type == BoundaryType::OUTLET_PRESSURE) &&
                        !bc.is_characteristic()) ||
                       bc.type == BoundaryType::FARFIELD) {
                rtype Wg[N_CONSERVATIVE];
                bc.ghost_W(Wf, nv, g, R_c, viscous, Wg);
                FOR_I_CONSERVATIVE Wf[i] = Wg[i];
            } else if (bc.type == BoundaryType::DIRICHLET) {
                const int32_t k = boundaries.face_state_index(f);
                if (k >= 0) FOR_I_CONSERVATIVE Wf[i] = boundaries.face_state(k, i);
            }
            FOR_I_CONSERVATIVE Ws(s, i) = Wf[i];
        });
    }

    if (diffusive && on_faces) {
        // The scheme's diffusive fluxes of each face, out of the domain
        if (mixture) {
            const MixtureViscousFluxFunctor<true> mixture_flux = fields.fluxes->mixture;
            gated::parallel_for("probe_diffusive_fluxes", n, KOKKOS_LAMBDA(const uint32_t s) {
                const DiffusiveColumns columns{out, code, s, n_vars};
                columns.clear();
                mixture_flux.flux(face(s), columns);
            });
        } else {
            const ViscousFluxFunctor viscous_flux = fields.fluxes->viscous;
            gated::parallel_for("probe_diffusive_fluxes", n, KOKKOS_LAMBDA(const uint32_t s) {
                const DiffusiveColumns columns{out, code, s, n_vars};
                const uint32_t f = face(s);
                rtype F[N_CONSERVATIVE] = {};
                viscous_flux.flux(f, F);
                columns.energy(0.0_r, F[E] / viscous_flux.face_area(f));
            });
        }
    }

    const auto transport = fields.transport;
    const auto face_coords = fields.face_coords;
    const bool axisymmetric = fields.axisymmetric;
    const ProbeReference ref = reference;
    const WallModelFunctor wall_model = fields.wall_model;
    const bool modeled = wall_model.wm.active();
    // With viscous_gradients = "reconstruction", fitted walls take the scheme's polynomial wall flux
    const ViscousFluxFunctor wall_flux = need_gradients && on_faces && fields.fluxes ? fields.fluxes->viscous : ViscousFluxFunctor{};
    const bool point_gradients = polynomial_gradients && sampling == Sampling::POINT;
    const auto dWs = dW;
    const auto ex = exact;
    const auto radii = radius;
    const auto Y_points = species_points;
    const bool point_species = sampling == Sampling::POINT && species_points.extent(0) > 0;
    gated::parallel_for("probe_values", n, KOKKOS_LAMBDA(const uint32_t s) {
        if (counted && s >= *counted) return;
        const uint32_t c = cell(s);
        const rtype g = mixture ? cell_gamma(c) : physics.gamma;
        const rtype rho_c = sampler.U(c, 0), p_c = sampler.P(c, N_DIM), T_c = sampler.P(c, N_DIM + 1);
        rtype Wf[N_CONSERVATIVE];
        FOR_I_CONSERVATIVE Wf[i] = Ws(s, i);
        // Temperature and enthalpy follow p / rho at the cell's composition
        const rtype pv = Wf[E] / Wf[0], pv_c = p_c / rho_c;
        const rtype T = T_c * (pv / pv_c);
        const rtype h = sampler.P(c, N_DIM + 2) + g / (g - 1.0_r) * (pv - pv_c);
        rtype nv[N_DIM] = {}, u_n = 0.0_r;
        int32_t ibc = -1;
        if (has_normals) {
            FOR_I_DIM nv[i] = normal(s, i);
            u_n = dot<N_DIM>(Wf + 1, nv);
        }
        if (on_faces) ibc = boundaries.face_bc(face(s));
        // Viscous traction tau . n and heat flux into the fluid, with the
        // viscous flux's wall treatment: the gradients normal to walls from
        // the wall values
        rtype tau_n[N_DIM] = {}, q_n = 0.0_r, mu = 0.0_r;
        if (need_gradients && on_faces) {
            const BoundaryCondition & bc = boundaries.bcs(ibc);
            const rtype R_c = mixture ? p_c / (rho_c * T_c) : physics.R;
            rtype gu[N_DIM][N_DIM], gT[N_DIM];
            // The polynomial's gradients at the sample, but normal to walls (below): its central polynomial
            // there fits the walls' mirrored ghost states, and its normal derivative is less accurate there
            // than the wall difference the viscous flux takes
            const bool exact_here = point_gradients && ex(s);
            FOR_I_DIM {
                if (exact_here) {
                    for (uint8_t k = 0; k < N_DIM; k++) gu[k][i] = dWs(s, 1 + k, i);
                    gT[i] = dWs(s, E, i) / R_c;
                } else {
                    for (uint8_t k = 0; k < N_DIM; k++) gu[k][i] = G(c, 1 + k, i);
                    gT[i] = (G(c, E, i) - R_c * T_c * G(c, 0, i)) / (rho_c * R_c);
                }
            }
            if (bc.is_wall()) {
                const rtype dn = dist(s);
                for (uint8_t k = 0; k < N_DIM; k++) {
                    const rtype correction = (Wf[1 + k] - sampler.P(c, k)) / dn - dot<N_DIM>(gu[k], nv);
                    FOR_I_DIM gu[k][i] += correction * nv[i];
                }
                if (bc.type == BoundaryType::WALL_ISOTHERMAL) {
                    const rtype correction = (bc.data[0] - T_c) / dn - dot<N_DIM>(gT, nv);
                    FOR_I_DIM gT[i] += correction * nv[i];
                }
            }
            mu = transport.extent(0) > 0 ? transport(c, 0) : physics.viscosity(T);
            rtype kappa = transport.extent(0) > 0 ? transport(c, 1) : physics.conductivity(mu);
            // A flamelet gas's column is kappa / cp, the conductivity of enthalpy
            if (boundaries.mixture_gas.tabulated()) kappa *= g / (g - 1.0_r) * R_c;
            viscous_traction(mu, gu, nv, tau_n,
                             axisymmetric ? hoop_divergence(face_coords(face(s), 1), Wf + 1, gu) : 0.0_r);
            q_n = kappa * dot<N_DIM>(gT, nv);
            if (bc.type == BoundaryType::WALL_ADIABATIC) q_n = 0.0_r;
            if (bc.type == BoundaryType::WALL_HEAT_FLUX) q_n = bc.data[N_DIM + 1];
            rtype F[N_CONSERVATIVE] = {};
            if (wall_flux.fitted_wall_flux(face(s), F)) {
                const rtype A = wall_flux.face_area(face(s));
                rtype work = 0.0_r;
                FOR_I_DIM {
                    tau_n[i] = F[1 + i] / A;
                    work += bc.data[1 + i] * F[1 + i];
                }
                q_n = (F[E] - work) / A;
            }
        }
        // Modeled walls: the model's traction and heat flux, and its exchange point's state
        int32_t row = -1;
        if (on_faces && modeled && boundaries.bcs(ibc).modeled) row = wall_model.wm.out.face_index(face(s));
        rtype exchange[3] = {};  // tangential speed, T and height of the exchange point
        if (row >= 0) {
            FOR_I_DIM tau_n[i] = wall_model.wm.out.flux(row, i);
            q_n = wall_model.wm.out.flux(row, N_DIM);
            if (wall_model.wm.cells(row, 0) >= 0) {
                const uint32_t f = face(s);
                rtype n_w[N_DIM];
                FOR_I_DIM n_w[i] = wall_model.normals(f, i) / wall_model.face_area(f);
                double u_t[N_DIM], T_x, p_x;
                wall_model.sample(static_cast<uint32_t>(row), 0, n_w, boundaries.bcs(ibc), u_t, T_x, p_x);
                exchange[0] = static_cast<rtype>(WallModelFunctor::norm(u_t));
                exchange[1] = static_cast<rtype>(T_x);
                exchange[2] = wall_model.wm.heights(row, 0);
            }
        }
        // Wall shear stress: the tangential part of the fluid's viscous traction on the wall
        rtype tau_w[N_DIM];
        FOR_I_DIM tau_w[i] = -tau_n[i];
        const rtype tau_nn = dot<N_DIM>(tau_w, nv);
        FOR_I_DIM tau_w[i] -= tau_nn * nv[i];
        const rtype tau_mag = Kokkos::sqrt(dot<N_DIM>(tau_w, tau_w));
        const rtype u_tau = Kokkos::sqrt(tau_mag / Wf[0]);
        for (uint32_t v = 0; v < n_vars; v++) {
            const int32_t k = code(v);
            rtype value = 0.0_r;
            if (k >= code::POINT_DERIVED) {
                // From the gradients at the sample (the polynomial's, or the cell's) and its point values
                derived::Tensor a{};
                if (point_gradients) {
                    for (uint8_t q = 0; q < N_DIM; q++) {
                        FOR_I_DIM a.a[q][i] = dWs(s, 1 + q, i);
                    }
                } else {
                    for (uint8_t q = 0; q < N_DIM; q++) {
                        FOR_I_DIM a.a[q][i] = G(c, 1 + q, i);
                    }
                }
                if (radii.extent(0) > 0) a.a[2][2] = Wf[2] / radii(s);
                rtype w[3];
                derived::vorticity(a, w);
                const int32_t f = k - code::POINT_DERIVED;
                if (f == code::VORTICITY) {
                    value = w[2];
                } else if (f <= code::VORTICITY_Z) {
                    value = w[f - code::VORTICITY_X];
                } else if (f == code::Q_CRITERION) {
                    value = derived::q_criterion(a);
                } else if (f == code::LAMBDA2) {
                    value = derived::lambda2(a);
                } else if (f == code::SCHLIEREN) {
                    rtype g2 = 0.0_r;
                    FOR_I_DIM {
                        const rtype d = point_gradients ? dWs(s, 0, i) : G(c, 0, i);
                        g2 += d * d;
                    }
                    value = Kokkos::sqrt(g2);
                } else if (f == code::DILATATION) {
                    value = derived::dilatation(a);
                } else if (f == code::HELICITY) {
                    value = dot<N_DIM>(Wf + 1, w);
                } else if (f == code::ENSTROPHY) {
                    value = derived::enstrophy(a);
                } else if (f == code::STRAIN_RATE) {
                    value = derived::strain_rate(a);
                } else if (f == code::MACH) {
                    value = Kokkos::sqrt(dot<N_DIM>(Wf + 1, Wf + 1) * Wf[0] / (g * Wf[E]));
                } else {
                    value = Kokkos::sqrt(g * Wf[E] / Wf[0]);
                }
            } else if (k == CellSampler::RHO) {
                value = Wf[0];
            } else if (k < CellSampler::FIRST_PRIMITIVE + N_DIM + 1) {
                value = Wf[1 + (k - CellSampler::FIRST_PRIMITIVE)];
            } else if (k == CellSampler::FIRST_PRIMITIVE + N_DIM + 1) {
                value = T;
            } else if (k == CellSampler::FIRST_PRIMITIVE + N_DIM + 2) {
                value = h;
            } else if (point_species && k >= CellSampler::FIRST_SPECIES && k < CellSampler::FIRST_PARTIAL_DENSITY) {
                value = Y_points(s, k - CellSampler::FIRST_SPECIES);
            } else if (k < code::FIRST) {
                value = sampler(c, k);
            } else if (k == code::MASS_FLUX) {
                value = Wf[0] * u_n;
            } else if (k < code::MOMENTUM_FLUX + 3) {
                const int32_t d = k - code::MOMENTUM_FLUX;
                value = Wf[0] * Wf[1 + d] * u_n + Wf[E] * nv[d];
            } else if (k == code::ENTHALPY_FLUX) {
                value = Wf[0] * u_n * (h + 0.5_r * dot<N_DIM>(Wf + 1, Wf + 1));
            } else if (k < code::TRACTION_PRESSURE + 3) {
                value = Wf[E] * nv[k - code::TRACTION_PRESSURE];
            } else if (k < code::TRACTION_VISCOUS + 3) {
                value = -tau_n[k - code::TRACTION_VISCOUS];
            } else if (k < code::TAU_W_VECTOR + 3) {
                value = tau_w[k - code::TAU_W_VECTOR];
            } else if (k == code::TAU_W) {
                value = tau_mag;
            } else if (k == code::CF) {
                value = dot<N_DIM>(tau_w, ref.e) / ref.q;
            } else if (k == code::CP) {
                value = (Wf[E] - ref.p) / ref.q;
            } else if (k == code::Q_W) {
                value = q_n;
            } else if (k == code::U_TAU) {
                value = u_tau;
            } else if (k == code::Y_PLUS) {
                value = Wf[0] * u_tau * dist(s) / mu;
            } else if (k == code::ENERGY_DIFFUSIVE_FLUX) {
                value = out(s, v);
            } else if (k == code::ENERGY_TOTAL_FLUX) {
                value = Wf[0] * u_n * (h + 0.5_r * dot<N_DIM>(Wf + 1, Wf + 1)) + out(s, v);
            } else if (k >= code::EXCHANGE_U && k <= code::EXCHANGE_H) {
                value = exchange[k - code::EXCHANGE_U];
            } else if (k >= code::SPECIES_DIFFUSIVE_FLUX && k < code::SPECIES_TOTAL_FLUX) {
                value = out(s, v);
            } else {
                const bool total = k >= code::SPECIES_TOTAL_FLUX;
                const int32_t species = k - (total ? code::SPECIES_TOTAL_FLUX : code::SPECIES_FLUX);
                const bool prescribed = ibc >= 0 && boundaries.bcs(ibc).type == BoundaryType::INLET_STATE &&
                                        !boundaries.bcs(ibc).is_characteristic() &&
                                        boundaries.bc_Y.extent(0) > 0;
                const rtype Y = prescribed ? boundaries.bc_Y(ibc, species)
                                           : sampler(c, CellSampler::FIRST_SPECIES + species);
                value = Wf[0] * Y * u_n + (total ? out(s, v) : 0.0_r);
            }
            out(s, v) = value;
        }
    });
}

void Probes::Samples::gather(std::vector<double> & out, const CellColumns & columns, const rtype * staged) const {
    const rtype * h = staged;
    if (!staged) {
        if (host_values.extent(0) != values.extent(0) || host_values.extent(1) != values.extent(1)) {
            pinned = PinnedMirrors();
            host_values = pinned(values);
        }
        // The first rows: the samples (a moving region's covered cells, of all its owned ones)
        const auto rows = Kokkos::make_pair(size_t(0), this->rows());
        copy_to_pinned(pinned, Kokkos::subview(host_values, rows, Kokkos::ALL), Kokkos::subview(values, rows, Kokkos::ALL));
        Kokkos::fence("probe_values");
        for (const auto & [column, data] : columns) {
            for (size_t i = 0; i < host_cells.size(); i++) host_values(i, column) = (*data)[host_cells[i]];
        }
        h = host_values.data();
    }
    const size_t n_vars = values.extent(1);
    const size_t n_local = rows() * n_vars;
    std::vector<double> all;
    if (distributed) {
        std::vector<double> local(n_local);
        for (size_t i = 0; i < local.size(); i++) local[i] = static_cast<double>(h[i]);
        all = comm::gatherv(local);
        if (!comm::is_root()) {
            out.clear();
            return;
        }
    }
    out.resize(distributed ? all.size() : n_local);
    for (uint64_t p = 0; p < n_global; p++) {
        const size_t row = gathered_row[p] * n_vars;
        for (size_t v = 0; v < n_vars; v++) {
            out[p * n_vars + v] = distributed ? all[row + v] : static_cast<double>(h[row + v]);
        }
    }
}

std::vector<double> Probes::Samples::scatter(const std::vector<double> & global, const size_t width) const {
    std::vector<double> rows;
    if (!distributed || comm::is_root()) {
        rows.resize(n_global * width);
        for (uint64_t p = 0; p < n_global; p++) {
            for (size_t j = 0; j < width; j++) rows[gathered_row[p] * width + j] = global[p * width + j];
        }
    }
    if (!distributed) return rows;
    const uint64_t n_local = cells.extent(0);
    const std::vector<uint64_t> counts = comm::allgatherv(std::vector<uint64_t>{n_local});
    uint64_t first = 0;
    for (int r = 0; r < comm::rank(); r++) first += counts[static_cast<size_t>(r)];
    rows = comm::allgatherv(rows);
    return std::vector<double>(rows.begin() + static_cast<std::ptrdiff_t>(first * width),
                               rows.begin() + static_cast<std::ptrdiff_t>((first + n_local) * width));
}

void Probes::Samples::allocate_staging(const uint64_t n_records, const size_t n_rows) {
    staging = Kokkos::View<rtype **, Kokkos::LayoutRight, Kokkos::SharedHostPinnedSpace>(
        "probe_staging", n_records, n_rows * values.extent(1));
}

void Probes::Samples::fill_columns(const std::vector<std::pair<uint32_t, Statistics::DeviceColumn>> & columns) const {
    const auto v = values;
    const auto c = cells;
    const uint32_t * counted = count.data();
    for (const auto & entry : columns) {
        const uint32_t column = entry.first;
        const auto field = entry.second;
        gated::parallel_for("probe_cell_field", c.extent(0), KOKKOS_LAMBDA(const size_t i) {
            if (counted && i >= *counted) return;
            v(i, column) = field(c(i));
        });
    }
}

void Probes::Samples::copy_to_staging(const uint64_t * seq) const {
    const auto v = values;
    const auto st = staging;
    const uint64_t n_records = staging.extent(0);
    const uint32_t n_vars = static_cast<uint32_t>(values.extent(1));
    const uint32_t * counted = count.data();
    const size_t n_rows = n_vars > 0 ? staging.extent(1) / n_vars : 0;
    gated::parallel_for("probe_staged", n_rows, KOKKOS_LAMBDA(const size_t i) {
        if (counted && i >= *counted) return;
        const uint64_t slot = (*seq - 1) % n_records;
        for (uint32_t k = 0; k < n_vars; k++) st(slot, i * n_vars + k) = v(i, k);
    });
}

namespace probe {

ProbeReference read_reference(const Input & ref, const std::string & key) {
    if (!ref.is_table() || !ref.contains("rho") || !ref.contains("u") || !ref.contains("p")) {
        throw InputError(key + " must be a table {rho, u = [...], p}.");
    }
    const std::vector<rtype> u = find_real_vector(ref, "u", dim::velocity);
    if (u.size() != N_DIM) throw InputError(key + ".u must have " + std::to_string(N_DIM) + " components.");
    double speed = 0.0;
    for (rtype x : u) speed += static_cast<double>(x) * static_cast<double>(x);
    speed = std::sqrt(speed);
    if (!(speed > 0.0)) throw InputError(key + ".u must not be zero.");
    ProbeReference out;
    for (size_t d = 0; d < N_DIM; d++) out.e[d] = static_cast<rtype>(static_cast<double>(u[d]) / speed);
    out.q = static_cast<rtype>(0.5 * static_cast<double>(find_real(ref, "rho", dim::density)) * speed * speed);
    out.p = find_real(ref, "p", dim::pressure);
    return out;
}

bool samples(const std::string & name, const std::vector<std::string> & species_names) {
    try {
        variable_code(name, species_names, "");
        return true;
    } catch (const InputError &) {
        return false;
    }
}

namespace {

// Probe types that are regions too: points, curves and cut planes with the probe keys
const std::vector<std::string> SAMPLED_TYPES = {"point", "points", "line", "polyline", "arc", "curve", "cut_plane", "surface"};

} // namespace

bool sampled(const Input & table) {
    if (!table.is_table() || !table.contains("type") || !table.at("type").is_string()) return false;
    const std::string type = table.at("type").as_string();
    return std::find(SAMPLED_TYPES.begin(), SAMPLED_TYPES.end(), type) != SAMPLED_TYPES.end();
}

RegionValue classify_region(const Input & input, region::Regions & regions, const Input & value,
                            const std::string & where) {
    RegionValue r;
    const Input * names = region::named_regions(input);
    const bool named = value.is_string() && names && names->as_table().entries().contains(value.as_string());
    if (value.is_string()) r.name = value.as_string();
    const Input & table = named ? names->at(value.as_string()) : value;
    if (sampled(table)) {
        r.kind = RegionValue::Kind::SAMPLED;
        r.table = &table;
        return r;
    }
    const region::Region & region = regions.get(value, where);
    r.region = &region;
    if (region.dimension() == N_DIM) {
        r.kind = region.filled()[region.root()].kind == region::Filled::Kind::ALL ? RegionValue::Kind::WHOLE_MESH
                                                                                  : RegionValue::Kind::VOLUME;
        return r;
    }
    const auto & pieces = region.pieces();
    const bool zones = pieces.size() == 1 && !pieces[0].zones.empty() && !pieces[0].edges &&
                       pieces[0].inside.empty() && pieces[0].outside.empty() && !pieces[0].flip;
    r.kind = zones ? RegionValue::Kind::ZONE : RegionValue::Kind::ELEMENTS;
    if (zones) r.zones = pieces[0].zones;
    return r;
}

} // namespace probe

void Probes::init(const Input & input, const Mesh & mesh, region::Regions & regions,
                  const std::vector<std::string> & species_names, bool resume, bool viscous,
                  const std::vector<Data> & cell_data, const Statistics & statistics) {
    resumed = resume;
    distributed = mesh.n_global_cells > 0;
    statistics_variables = statistics.variables();
    average_interval = statistics.sampling_interval();
    average_start = statistics.sampling_start();
    add_entries(input, &mesh, regions, species_names, resume, viscous, &cell_data);
}

void Probes::read(const Input & input, region::Regions & regions, const std::vector<std::string> & species_names,
                  bool viscous) {
    add_entries(input, nullptr, regions, species_names, false, viscous, nullptr);
}

void Probes::read_snapshot(const Input & input, region::Regions & regions,
                           const std::vector<std::string> & species_names, bool viscous, const Input & entry,
                           const Snapshot & snapshot) {
    add(input, nullptr, regions, species_names, false, viscous, entry, &snapshot, nullptr);
}

void Probes::add_entries(const Input & input, const Mesh * mesh, region::Regions & regions,
                         const std::vector<std::string> & species_names, bool resume, bool viscous,
                         const std::vector<Data> * cell_data) {
    if (!contains_optional(input, "probes")) return;
    for (const auto & entry : find_value<std::vector<Input>>(input, "probes")) {
        const std::string copies = find_value_or<std::string>(entry, "copies", "combined");
        record_options("probes.copies", {"combined", "each"});
        if (copies == "combined") {
            add(input, mesh, regions, species_names, resume, viscous, entry, nullptr, cell_data);
            continue;
        }
        const std::string key = "probes[name = \"" + find_value_or<std::string>(entry, "name", "") + "\"].copies";
        if (copies != "each") throw not_accepted(entry, key, copies, {"combined", "each"});
        const size_t n = entry.contains("region") ? regions.get(entry.at("region"), key).copies().size() : 0;
        if (n == 0) {
            throw InputError(Diagnostic{.key = key,
                                        .line = line_of(entry, "copies"),
                                        .message = "= \"each\" needs a region with copies (a repeat)",
                                        .fix = "Give the probe a region with repeat, or remove copies",
                                        .docs = "docs/guide/geometry.md#arrays-of-copies"});
        }
        for (size_t k = 0; k < n; k++) {
            add(input, mesh, regions, species_names, resume, viscous, entry, nullptr, cell_data, static_cast<int32_t>(k));
        }
    }
}

void Probes::add_snapshot(const Input & input, const Mesh & mesh, region::Regions & regions,
                          const std::vector<std::string> & species_names, bool resume, bool viscous,
                          const Input & entry, const Snapshot & snapshot, const std::vector<Data> & cell_data) {
    resumed = resume;
    distributed = mesh.n_global_cells > 0;
    add(input, &mesh, regions, species_names, resume, viscous, entry, &snapshot, &cell_data);
}

namespace {

/** @brief The zones of a boundary probe: those of its region, boundary and boundary_type. */
std::vector<std::string> boundary_zones(const Input & input, const Input & entry, const std::string & key,
                                        std::vector<std::string> zones) {
    for (const char * k : {"type", "point", "start", "end"}) {
        if (entry.contains(k)) throw InputError(key + ": boundary probes take no " + k + ".");
    }
    if (entry.contains("boundary")) {
        const Input & b = entry.at("boundary");
        if (b.is_string()) {
            zones.push_back(b.as_string());
        } else {
            zones = find_value<std::vector<std::string>>(entry, "boundary");
        }
    }
    if (entry.contains("boundary_type")) {
        const std::string zone_type = find_value<std::string>(entry, "boundary_type");
        if (zone_type != "wall" && BOUNDARY_TYPES.find(zone_type) == BOUNDARY_TYPES.end()) {
            throw InputError(key + ".boundary_type = \"" + zone_type + "\" is not wall or a boundary type.");
        }
        for (const auto & b : find_value_or<std::vector<Input>>(input, "boundaries", {})) {
            const std::string t = find_value_or<std::string>(b, "type", "");
            const auto it = BOUNDARY_TYPES.find(t);
            const bool wall = it != BOUNDARY_TYPES.end() && BoundaryCondition{it->second}.is_wall();
            if (t == zone_type || (zone_type == "wall" && wall)) zones.push_back(find_value<std::string>(b, "name"));
        }
    }
    if (zones.empty()) throw InputError(key + ": no boundary zone selected.");
    return zones;
}

/**
 * @brief The carrier of a surface cut from one analytic filled region's distance alone: one piece of one
 *        carrier of shapes, unclipped, unflipped, unrepeated and fixed; else nothing.
 */
std::optional<uint32_t> analytic_carrier(const region::Region & r) {
    if (r.dimension() != N_DIM - 1 || r.moving() || r.pieces().size() != 1 || !r.copies().empty()) return std::nullopt;
    const region::Piece & p = r.pieces()[0];
    if (p.carriers.size() != 1 || !p.inside.empty() || !p.outside.empty() || p.flip || !p.zones.empty() || p.cells >= 0) {
        return std::nullopt;
    }
    if (r.filled()[p.carriers[0]].kind != region::Filled::Kind::SHAPES) return std::nullopt;
    return p.carriers[0];
}

struct CutPlane {
    probe::Vec3 x = {0.0, 0.0, 0.0}, n = {0.0, 0.0, 0.0};
    bool bounded = false;
    std::array<probe::Vec3, 2> bounds{};
};

CutPlane read_cut_plane(const Input & g, const std::string & gkey) {
    CutPlane c;
    const std::vector<rtype> xv = find_real_vector(g, "point", dim::length), nv = find_real_vector(g, "normal", dim::none);
    if (xv.size() != N_DIM || nv.size() != N_DIM) {
        throw InputError(gkey + ": point and normal must have " + std::to_string(N_DIM) + " components.");
    }
    for (size_t d = 0; d < N_DIM; d++) {
        c.x[d] = static_cast<double>(xv[d]);
        c.n[d] = static_cast<double>(nv[d]);
    }
    if (!(c.n[0] * c.n[0] + c.n[1] * c.n[1] + c.n[2] * c.n[2] > 0.0)) throw InputError(gkey + ".normal must not be zero.");
    c.bounded = g.contains("bounds");
    if (c.bounded) {
        const Input & b = g.at("bounds");
        if (!b.is_array() || b.as_array().size() != 2) throw InputError(gkey + ".bounds must be [[lo...], [hi...]].");
        for (size_t k = 0; k < 2; k++) {
            const Input & corner = b.as_array()[k];
            if (!corner.is_array() || corner.as_array().size() != N_DIM) {
                throw InputError(gkey + ".bounds corners must have " + std::to_string(N_DIM) + " components.");
            }
            for (size_t d = 0; d < N_DIM; d++) c.bounds[k][d] = as_double(corner.as_array()[d], gkey + ".bounds", dim::length);
        }
    }
    return c;
}

/** @brief The n_points of a filled region's grid. */
std::array<uint32_t, N_DIM> volume_grid_counts(const Input & entry, const std::string & key) {
    const Input & n = entry.at("n_points");
    std::array<uint32_t, N_DIM> counts{};
    bool valid = n.is_array() && n.as_array().size() == N_DIM;
    for (size_t d = 0; valid && d < N_DIM; d++) {
        valid = n.as_array()[d].is_integer() && n.as_array()[d].as_integer() >= 2;
        if (valid) counts[d] = static_cast<uint32_t>(n.as_array()[d].as_integer());
    }
    if (!valid) {
        throw InputError(Diagnostic{.key = key + ".n_points",
                                    .line = line_of(entry, "n_points"),
                                    .message = N_DIM == 3 ? "must be [n_x, n_y, n_z], each at least 2, "
                                                            "for a filled region's grid"
                                                          : "must be [n_x, n_y], each at least 2, for "
                                                            "a filled region's grid",
                                    .fix = N_DIM == 3 ? "e.g. n_points = [32, 32, 16]" : "e.g. n_points = [64, 32]",
                                    .docs = "docs/guide/probes.md#grids-in-regions"});
    }
    return counts;
}

/** @brief The geometry of a surface region resampled on its n_points grid. */
probe::Geometry surface_grid(const Input & entry, const region::Region & r, const std::string & key) {
    const Input & n = entry.at("n_points");
    const int64_t nu = n.is_array() && n.as_array().size() == 2 ? n.as_array()[0].as_integer() : 0;
    const int64_t nv = nu ? n.as_array()[1].as_integer() : 0;
    if (nu < 2 || nv < 2) {
        throw InputError(Diagnostic{.key = key + ".n_points",
                                    .line = line_of(entry, "n_points"),
                                    .message = "must be [n_u, n_v], at least [2, 2], for a resampled surface",
                                    .fix = "e.g. n_points = [32, 16]",
                                    .docs = "docs/guide/probes.md#region-probes"});
    }
    probe::Geometry g = probe::grid_geometry(region::sample_grid(region::surface_patches(r, key + ".region"),
                                                                 static_cast<uint32_t>(nu), static_cast<uint32_t>(nv)));
    g.type = "region " + r.summary();
    return g;
}

} // namespace

void Probes::add_internal(const Input & input, const Mesh & mesh, region::Regions & regions,
                          const std::vector<std::string> & species_names, bool viscous, const Input & entry,
                          const std::vector<Data> & cell_data) {
    add(input, &mesh, regions, species_names, resumed, viscous, entry, nullptr, &cell_data, -1, true);
}

void Probes::add(const Input & input, const Mesh * mesh_in, region::Regions & regions,
                 const std::vector<std::string> & species_names, bool resume, bool viscous, const Input & entry,
                 const Snapshot * snapshot, const std::vector<Data> * cell_data, const int32_t copy,
                 const bool internal) {
    const bool axisymmetric = mesh_in ? mesh_in->axisymmetric : find_value_or<bool>(input, "physics", "axisymmetric", false);
    auto probe_ptr = std::make_unique<Probe>();
    Probe & p = *probe_ptr;
    p.internal = internal;
    std::string key;
    if (snapshot) {
        p.name = snapshot->name;
        p.snapshot = true;
        key = snapshot->key;
    } else {
        if (!entry.contains("name")) throw InputError("probes: every probe needs a name.");
        p.name = find_value<std::string>(entry, "name");
        key = "probes[name = \"" + p.name + "\"]";
        if (copy >= 0) p.name += "_copy" + std::to_string(copy);
    }
    for (const auto & other : probes) {
        if (other->name == p.name && other->snapshot == p.snapshot) throw InputError(key + ": name is used twice.");
    }

    const bool steps = entry.contains("interval"), times = contains_optional(entry, "time_interval");
    if (steps && times) throw InputError(key + ": give interval or time_interval, not both.");
    if (snapshot && !steps && !times) throw InputError(key + ": give interval or time_interval.");
    if (times) {
        p.time_interval = find_real(entry, "time_interval", dim::time);
        if (!(p.time_interval > 0.0_r)) throw InputError(key + ".time_interval must be positive.");
    } else {
        p.interval = find_value_or<uint64_t>(entry, "interval", 1);
        if (p.interval == 0) throw InputError(key + ".interval must be positive.");
    }

    // Where it samples: its own keys, a probe type given as a region, boundary zones, or a region's elements
    const Input * where = &entry;
    std::string gkey = key;
    std::vector<std::string> region_zones;
    const region::Region * elements = nullptr;
    if (snapshot || entry.contains("region")) {
        const Input & value = snapshot ? *snapshot->region : entry.at("region");
        const std::string rkey = snapshot ? snapshot->region_key : key + ".region";
        const probe::RegionValue r = probe::classify_region(input, regions, value, rkey);
        if (r.kind == probe::RegionValue::Kind::SAMPLED) {
            where = r.table;
            gkey = rkey;
            for (const char * k : {"type", "point", "start", "end", "boundary", "boundary_type"}) {
                if (!snapshot && entry.contains(k)) throw InputError(key + ": give region or " + k + ", not both.");
            }
        } else if (snapshot) {
            if (r.kind == probe::RegionValue::Kind::ZONE) region_zones = r.zones;
            if (r.kind == probe::RegionValue::Kind::ELEMENTS) {
                elements = r.region;
                p.solution = elements->solution();
            }
        }
    }
    p.from_region = !snapshot && where == &entry && entry.contains("region");
    const region::Region * region = p.from_region ? &regions.get(entry.at("region"), key + ".region") : nullptr;
    if (copy >= 0) {
        p.copy = std::make_shared<region::Region>(region->copy(static_cast<uint32_t>(copy)));
        region = p.copy.get();
    }
    // A surface region with n_points is resampled on a grid of samples, written like a curve's; a filled
    // region with n_points writes samples at the nodes of a grid inside it besides its reductions
    p.resampled = region && entry.contains("n_points") &&
                  ((region->dimension() == N_DIM - 1 && N_DIM == 3) || region->dimension() == N_DIM);
    p.solution = p.solution || (region && region->solution());
    if ((p.solution || (region && region->moving())) && region && region->dimension() < N_DIM &&
        entry.contains("n_points")) {
        throw InputError(Diagnostic{.key = key + ".n_points",
                                    .line = line_of(entry, "n_points"),
                                    .message = std::string("places a fixed grid of samples on a surface or curve by "
                                                           "its parameters, and this one ") +
                                               (p.solution ? "follows the solution: its elements are extracted anew "
                                                             "at each write and have no parameters"
                                                           : "moves: its elements are extracted anew at each write"),
                                    .fix = "Remove n_points; for values on the surface at each write, give it to a "
                                           "[[write_data]] entry as its region",
                                    .docs = p.solution ? "docs/guide/geometry.md#regions-defined-by-the-solution"
                                                       : "docs/guide/geometry.md#moving-regions"});
    }
    for (const char * k : {"type", "boundary", "boundary_type", "format", "file", "samples"}) {
        const std::string name = k;
        const bool allowed = p.resampled && name != "type" && !name.starts_with("boundary");
        if (region && entry.contains(k) && !allowed) {
            throw InputError(Diagnostic{.key = key + "." + k,
                                        .line = line_of(entry, k),
                                        .message = "applies to probes of points, curves and regions resampled on "
                                                   "a grid (n_points), but this region probe writes only its "
                                                   "reductions, to reductions_file",
                                        .fix = "Remove " + name + ", give the region n_points, or give the probe a "
                                               "type instead of a region",
                                        .docs = "docs/guide/probes.md#region-probes"});
        }
    }
    if (region && region->dimension() == N_DIM && (region->moving() || region->solution())) {
        for (const char * k : {"sampling", "n_points"}) {
            if (!entry.contains(k) || (std::string(k) == "sampling" && entry.at(k).is_string() &&
                                       entry.at(k).as_string() == "cell")) {
                continue;
            }
            throw InputError(Diagnostic{.key = key + "." + k,
                                        .line = line_of(entry, k),
                                        .message = std::string(k == std::string("sampling") ? "= \"point\"" : "") +
                                                   (region->moving() ? " is not supported for a moving region"
                                                                     : " is not supported for a region defined by the "
                                                                       "solution") +
                                                   ", whose cells change at every write",
                                        .fix = std::string("Remove ") + k + ", or give a fixed region",
                                        .docs = region->moving() ? "docs/guide/probes.md#region-probes"
                                                                 : "docs/guide/geometry.md#regions-defined-by-the-solution"});
        }
    }
    bool c0 = false, probe_c0 = false;
    const auto c0_unsupported = [&](const std::string & what) {
        throw InputError(Diagnostic{.key = key + "." + continuity::KEY,
                                    .line = line_of(entry, continuity::KEY),
                                    .message = "= \"" + continuity::C0 + "\" is written for isosurfaces, cut planes, "
                                               "surfaces of shapes and boundary zones of [[write_data]] so far, not " + what,
                                    .fix = "Remove " + continuity::KEY,
                                    .docs = "docs/guide/output.md#continuous-surfaces"});
    };
    if (snapshot) {
        p.sampling = Sampling::POINT;
        p.format = snapshot->format;
        p.file = snapshot->file;
        const bool surface = elements ? elements->dimension() >= 1
                                      : !region_zones.empty() ||
                                            (where != &entry && find_value_or<std::string>(*where, "type", "") == "cut_plane");
        p.lagrange_degree = lagrange_degree(entry, key, surface, polynomial_degree, mesh_in != nullptr);
        c0 = continuity::read_c0(entry, key);
        if (c0 && find_value_or<bool>(entry, "high_order", false)) c0_unsupported("with high_order = true");
        if (c0) p.lagrange_degree = 0;
    } else {
    // Keys that do not apply to a region probe are not read, so its resolved input does not set them
    const bool reductions_only = region && !p.resampled;
    probe_c0 = continuity::read_c0(entry, key);
    const std::string sampling = find_value_or<std::string>(entry, "sampling", probe_c0 ? "point" : "cell");
    record_options(key + ".sampling", {"cell", "point"});
    if (sampling == "point") {
        p.sampling = Sampling::POINT;
    } else if (sampling != "cell") {
        throw InputError(key + ".sampling = \"" + sampling + "\" is not one of: cell, point.");
    }
    if (probe_c0 && p.sampling == Sampling::CELL) {
        throw InputError(Diagnostic{.key = key + ".sampling",
                                    .line = line_of(entry, "sampling"),
                                    .message = "= \"cell\" reads cell averages, and continuity = \"C0\" the C0 "
                                               "projection at points",
                                    .fix = "Remove sampling, or remove continuity",
                                    .docs = "docs/guide/probes.md#continuous-values"});
    }
    const std::string format = reductions_only ? "csv" : find_value_or<std::string>(entry, "format", "csv");
    record_options(key + ".format", {"csv", "hdf5", "vtkhdf", "vtp", "planes"});
    if (format == "planes") {
        if (find_value_or<std::string>(*where, "type", "") != "plane") {
            throw InputError(Diagnostic{.key = key + ".format",
                                        .line = line_of(entry, "format"),
                                        .message = "= \"planes\" writes the grid of a plane probe, and this probe "
                                                   "is not one",
                                        .fix = "Give type = \"plane\" with start, end and n_points, or another format",
                                        .docs = "docs/guide/probes.md#planes-for-precursor-inflows"});
        }
        p.format = Format::PLANES;
    } else if (format == "hdf5" || format == "vtkhdf") {
#ifndef Mallard_HAS_HDF5
        throw InputError(key + ".format = \"" + format + "\" needs a build with -DMallard_ENABLE_HDF5=ON.");
#endif
        p.format = format == "hdf5" ? Format::HDF5 : Format::VTKHDF;
    } else if (format == "vtp") {
        p.format = Format::VTP;
    } else if (format != "csv") {
        throw not_accepted(entry, key + ".format", format, {"csv", "hdf5", "vtkhdf", "vtp", "planes"});
    }
    const char * extension = p.format == Format::CSV      ? ".csv"
                             : p.format == Format::HDF5   ? ".h5"
                             : p.format == Format::VTKHDF ? ".vtkhdf"
                             : p.format == Format::PLANES ? ".planes"
                                                          : ".pvd";
    p.file = reductions_only ? "" : find_value_or<std::string>(entry, "file", "probe_" + p.name + extension);
    p.write_samples = (!p.from_region || p.resampled) && find_value_or<bool>(entry, "samples", true);
    std::vector<std::string> reductions = find_value_or<std::vector<std::string>>(entry, "reductions", {});
    if (p.from_region && reductions.empty()) reductions = {"integral", "mean", "min", "max"};
    for (const auto & r : reductions) {
        const auto it = find_option(REDUCTIONS, key + ".reductions", r, line_of(entry, "reductions"));
        if (std::find(p.reductions.begin(), p.reductions.end(), it->second) != p.reductions.end()) {
            throw InputError(key + ".reductions: \"" + r + "\" is listed twice.");
        }
        p.reductions.push_back(it->second);
    }
    if (!p.write_samples && p.reductions.empty()) throw InputError(key + ": samples = false needs reductions.");
    p.reductions_file = find_value_or<std::string>(entry, "reductions_file", "probe_" + p.name + "_reductions.csv");
    if (copy >= 0 && entry.contains("reductions_file")) {
        const std::filesystem::path f(p.reductions_file);
        p.reductions_file = (f.parent_path() / (f.stem().string() + "_copy" + std::to_string(copy) + f.extension().string())).string();
    }
    }

    if (!entry.contains("fields")) throw InputError(key + ": fields not specified.");
    // Snapshots also write cell fields, and probes the [statistics] outputs, as the value of each sample's cell
    auto cell_field = [&](const std::string & name) -> const Data * {
        if (!cell_data) return nullptr;
        if (!snapshot &&
            std::find(statistics_variables.begin(), statistics_variables.end(), name) == statistics_variables.end()) {
            return nullptr;
        }
        for (const Data & d : *cell_data) {
            if (d.name() == name) return &d;
        }
        return nullptr;
    };
    std::vector<std::string> listed;
    for (const auto & v : find_value<std::vector<std::string>>(entry, "fields")) {
        const bool probe_name = v == "U" || v == "RHOU" || v == "MOMENTUM_FLUX" || v == "TRACTION_PRESSURE" ||
                                v == "TRACTION_VISCOUS" || v == "Y_*" || v == "RHOY_*" || v == "SPECIES_FLUX_*" ||
                                v == "SPECIES_DIFFUSIVE_FLUX_*" || v == "SPECIES_TOTAL_FLUX_*";
        if (snapshot && cell_data && !probe_name && !v.empty() && v.back() == '*') {
            const size_t before = listed.size();
            for (const Data & d : *cell_data) {
                if (d.name().rfind(v.substr(0, v.size() - 1), 0) == 0) listed.push_back(d.name());
            }
            if (listed.size() == before) throw InputError(key + ".fields: no field matches \"" + v + "\".");
        } else if (!probe_name && !cell_field(v) && cell_field(v + "_X")) {
            for (size_t d = 0; d < N_DIM; d++) listed.push_back(v + "_" + AXES[d]);
        } else {
            listed.push_back(v);
        }
    }
    p.variables = expand_variables(listed, species_names, key);
    if (p.variables.empty()) throw InputError(key + ".fields is empty.");
    std::vector<int32_t> h_codes;
    for (const auto & v : p.variables) {
        if ((p.lagrange_degree > 0 || c0 || probe_c0) && code::point_code(v) >= 0) {
            h_codes.push_back(code::point_code(v));
            continue;
        }
        try {
            h_codes.push_back(variable_code(v, species_names, key + ".fields"));
        } catch (const InputError &) {
            const Data * data = cell_field(v);
            // Fields registered with the mesh are checked then
            if (!mesh_in) {
                h_codes.push_back(CellSampler::RHO);
                continue;
            }
            if (!data) throw;
            p.cell_columns.emplace_back(static_cast<uint32_t>(h_codes.size()), data);
            h_codes.push_back(CellSampler::RHO);
        }
    }
    const auto rho = std::find(h_codes.begin(), h_codes.end(), CellSampler::RHO);
    p.rho_column = static_cast<uint32_t>(rho - h_codes.begin());
    if (rho == h_codes.end() &&
        std::find(p.reductions.begin(), p.reductions.end(), Reduction::FAVRE) != p.reductions.end()) {
        h_codes.push_back(CellSampler::RHO);
    }
    p.codes = to_device(h_codes, "probe_codes");
    p.average = !snapshot && find_value_or<bool>(entry, "average", false);
    if (p.average && !p.cell_columns.empty()) {
        throw InputError(Diagnostic{.key = key + ".fields",
                                    .line = line_of(entry, "fields"),
                                    .message = "with average = true lists [statistics] averages, which are averaged "
                                               "already",
                                    .fix = "List the instantaneous variables (P, not MEAN_P), or drop average",
                                    .docs = "docs/guide/probes.md#time-averages"});
    }

    // A [[write_data]] entry takes none of a probe's geometry keys: its region says where it samples
    const bool own_geometry = where == &entry && !p.from_region && !snapshot;
    const bool geometry_keys = own_geometry || where != &entry;
    const bool boundary = !region_zones.empty() ||
                          (own_geometry && (entry.contains("boundary") || entry.contains("boundary_type")));
    const std::string type =
        !geometry_keys || !contains_optional(*where, "type") ? "" : find_value<std::string>(*where, "type");
    const bool cut = type == "cut_plane";
    const bool oriented = (region && region->dimension() == N_DIM - 1) ||
                          (elements && elements->dimension() == N_DIM - 1) ||
                          (geometry_keys && !elements &&
                           (cut || (N_DIM == 2 && where->contains("type") && type != "point" && type != "points" &&
                                    type != "plane") ||
                            (N_DIM == 2 && !where->contains("type") && !where->contains("point")) ||
                            (N_DIM == 3 && (type == "rectangle" || type == "disk" || type == "sphere" ||
                                            type == "cylinder" || type == "cone" || type == "surface"))));
    if (cut && axisymmetric && !p.reductions.empty()) {
        throw InputError(key + ".reductions: cut planes take no reductions with physics.axisymmetric.");
    }
    const bool output_reference = input.contains("output") && input.at("output").is_table() &&
                                  input.at("output").contains("reference");
    const bool own_reference = !snapshot && entry.contains("reference");
    const Input * reference_table = own_reference      ? &entry.at("reference")
                                    : output_reference ? &input.at("output").at("reference")
                                                       : nullptr;
    for (size_t v = 0; v < p.variables.size(); v++) {
        const int32_t k = h_codes[v];
        if (code::on_faces(k) && !boundary) {
            throw InputError(key + ".fields: " + p.variables[v] + " is for boundary probes.");
        }
        if (code::normals(k) && !boundary && !oriented) {
            throw InputError(key + ".fields: " + p.variables[v] + " needs a surface (" +
                             (N_DIM == 2 ? "a curve, boundary or cut plane)." : "a boundary, cut plane or surface)."));
        }
        if (code::normals(k) && !boundary && axisymmetric) {
            throw InputError(key + ".fields: " + p.variables[v] +
                             " through a cut plane or curve is not supported with physics.axisymmetric; boundary "
                             "probes give fluxes per radian.");
        }
        if (code::gradients(k) && !viscous) {
            throw InputError(key + ".fields: " + p.variables[v] + " needs a viscous run.");
        }
        p.gradients = p.gradients || code::gradients(k);
        if (code::reference(k) && !reference_table) {
            throw InputError(key + ".fields: " + p.variables[v] +
                             " needs a reference = {rho, u, p}, in the probe or in [output].");
        }
    }
    if (probe_c0) {
        const auto unsupported = [&](const std::string & what) {
            throw InputError(Diagnostic{.key = key + "." + continuity::KEY,
                                        .line = line_of(entry, continuity::KEY),
                                        .message = "= \"" + continuity::C0 + "\" is for probes of points, curves, cut "
                                                   "planes, surfaces and fixed regions, not " + what,
                                        .fix = "Remove " + continuity::KEY,
                                        .docs = "docs/guide/probes.md#continuous-values"});
        };
        if (boundary) unsupported("boundary probes");
        if (p.solution || (region && region->moving())) unsupported("regions that move or follow the solution");
        for (size_t v = 0; v < p.variables.size(); v++) {
            const int32_t k = h_codes[v];
            const bool cell_column = std::any_of(p.cell_columns.begin(), p.cell_columns.end(),
                                                 [&](const auto & c) { return c.first == v; });
            if (!cell_column && (k >= code::POINT_DERIVED || k < CellSampler::FIRST_PARTIAL_DENSITY)) continue;
            throw InputError(Diagnostic{.key = key + ".fields",
                                        .line = line_of(entry, "fields"),
                                        .message = "lists " + p.variables[v] + ", which has no value at a point to "
                                                   "project, with continuity = \"" + continuity::C0 + "\"",
                                        .fix = "Remove " + p.variables[v] + ", or write it from a probe without continuity",
                                        .docs = "docs/guide/probes.md#continuous-values"});
        }
    }
    p.transport = p.gradients && !species_names.empty();
    p.nodes.polynomial_gradients =
        (p.lagrange_degree > 0 || probe_c0) && (p.gradients || std::any_of(h_codes.begin(), h_codes.end(), [](int32_t k) {
            return k >= code::POINT_DERIVED && k < code::POINT_DERIVED + code::MACH;
        }));
    p.diffusive = std::any_of(h_codes.begin(), h_codes.end(), [](int32_t k) { return code::diffusive(k); });
    if (std::find(p.reductions.begin(), p.reductions.end(), Reduction::MOMENT) != p.reductions.end()) {
        const std::string rkey = key + ".reductions";
        if (!boundary) throw InputError(rkey + ": moment is for boundary probes, whose faces carry the tractions.");
        if (axisymmetric) throw InputError(rkey + ": moment is not supported with physics.axisymmetric.");
        for (const auto & [base, first] : code::VECTORS) {
            std::array<uint32_t, N_DIM> columns{};
            bool complete = true;
            for (size_t d = 0; d < N_DIM; d++) {
                const auto it = std::find(p.variables.begin(), p.variables.end(), base + "_" + AXES[d]);
                complete = complete && it != p.variables.end();
                if (complete) columns[d] = static_cast<uint32_t>(it - p.variables.begin());
            }
            if (complete) p.moment_vectors.emplace_back(base, columns);
        }
        if (p.moment_vectors.empty()) {
            throw InputError(Diagnostic{.key = rkey,
                                        .line = line_of(entry, "reductions"),
                                        .message = "moment needs a vector variable with all its components",
                                        .fix = "Add TRACTION_PRESSURE or TRACTION_VISCOUS (or MOMENTUM_FLUX) to fields",
                                        .docs = "docs/guide/probes.md#boundary-data"});
        }
        const std::vector<rtype> center = contains_optional(entry, "moment_center")
                                              ? find_real_vector(entry, "moment_center", dim::length)
                                              : std::vector<rtype>(N_DIM, 0.0_r);
        if (center.size() != N_DIM) {
            throw InputError(key + ".moment_center must have " + std::to_string(N_DIM) + " components.");
        }
        for (size_t d = 0; d < N_DIM; d++) p.moment_center[d] = static_cast<double>(center[d]);
    }
    if (reference_table) {
        p.reference = probe::read_reference(*reference_table,
                                            own_reference ? key + ".reference" : "output.reference");
    }

    // Points and curves that move: written to CSV at each write where they are then
    const auto reject_motion = [&](const probe::Geometry & g) {
        std::string what, at;
        if (p.snapshot) {
            what = "[[write_data]] snapshots";
        } else if (p.average) {
            what = "average = true";
            at = "average";
        } else if (p.format != Format::CSV) {
            what = "format = \"" + find_value<std::string>(entry, "format") + "\"";
            at = "format";
        } else if (probe_c0) {
            what = "continuity = \"" + continuity::C0 + "\"";
            at = continuity::KEY;
        } else if (entry.contains("spectra")) {
            what = "spectra";
            at = "spectra";
        } else if (!g.curves.empty()) {
            what = "n_points = \"cells\"";
            at = "n_points";
        } else {
            return;
        }
        throw InputError(Diagnostic{.key = at.empty() ? key : key + "." + at,
                                    .line = at.empty() ? line_of(entry) : line_of(entry, at),
                                    .message = "moves (translate or rotate is an expression of t), and " + what +
                                               " of points and curves that move are not supported so far",
                                    .fix = at.empty() ? "Give translate and rotate as numbers"
                                                      : "Remove " + at + ", or give translate and rotate as numbers",
                                    .docs = "docs/guide/probes.md#moving-probes"});
    };
    if (!mesh_in) {
        if (elements) {
        } else if (p.from_region) {
            if (p.resampled && region->dimension() == N_DIM) {
                volume_grid_counts(entry, key);
            } else if (p.resampled) {
                p.geometry = surface_grid(entry, *region, key);
            }
        } else if (boundary) {
            if (!snapshot) boundary_zones(input, entry, key, region_zones);
        } else if (cut) {
            read_cut_plane(*where, gkey);
        } else {
            p.geometry = probe::make_geometry(*where, gkey);
            if (p.geometry.placement) reject_motion(p.geometry);
        }
    } else {
        const Mesh & mesh = *mesh_in;
        if (elements && (elements->solution() || elements->moving())) {
            // Extracted at each write from the solution, or where it is, then
            auto iso = std::make_shared<Probe::Isosurface>();
            iso->mesh = &mesh;
            iso->region = std::make_shared<region::Region>(elements->with_root(elements->root(), elements->copies()));
            if (elements->solution()) {
                iso->levels = std::make_shared<region::CrossedLevels>(
                    mesh, *iso->region,
                    std::make_shared<region::SolutionLevels>(mesh, elements->conditions(), species_names, cell_fields));
                iso->extraction = std::make_shared<region::Extraction>(mesh, *iso->region);
            }
            iso->n_evaluated = static_cast<uint32_t>(h_codes.size());
            p.isosurface = std::move(iso);
            p.geometry.dim = static_cast<uint8_t>(elements->dimension());
            p.geometry.type = "region " + elements->summary();
        } else if (elements) {
            select_snapshot_elements(p, mesh, *elements, static_cast<uint32_t>(h_codes.size()));
            if (p.nodes.n_global == 0) throw InputError(gkey + " covers no part of any cell of the mesh.");
        } else if (p.from_region) {
            const region::Region & r = *region;
            const uint32_t n_evaluated = static_cast<uint32_t>(h_codes.size());
            if (r.dimension() == N_DIM && (r.moving() || r.solution())) {
                // The owned cells it covers, with their f V, selected at each write
                std::vector<double> weights(mesh.n_owned(), 0.0);
                auto motion = std::make_shared<Probe::Motion>();
                motion->mesh = &mesh;
                motion->fractions = regions.moving(mesh, r, species_names, cell_fields);
                motion->distributed = mesh.n_global_cells > 0;
                motion->n_cells = mesh.n_global_cells > 0 ? mesh.n_global_cells : mesh.n_owned();
                for (uint32_t c = 0; c < mesh.n_owned(); c++) weights[c] = double(mesh.h_cell_measure(c));
                motion->volumes = to_device(weights, "probe_motion_volumes");
                motion->covered = Kokkos::View<uint32_t *>("probe_motion_cells", mesh.n_owned());
                motion->weights = Kokkos::View<double *>("probe_motion_weights", mesh.n_owned());
                motion->h_covered = motion->pinned(motion->covered);
                motion->h_weights = motion->pinned(motion->weights);
                motion->count = Kokkos::View<uint32_t>("probe_motion_count");
                select_region(p, mesh, r, weights, n_evaluated);
                p.quadrature.cells = motion->covered;
                p.quadrature.count = motion->count;
                p.motion = std::move(motion);
                // Its own measures hold while it keeps its shape; the part in the domain is the measure of each write
                const auto [volume, surface] = measure_names(mesh.axisymmetric);
                const region::Measures own = r.rigid() ? region::measures(r.at(0.0), mesh.axisymmetric) : region::Measures{};
                json::Object o;
                o.add(volume, own.volume).add(surface, own.surface).add("tolerance", own.tolerance);
                p.measures = json::Object().raw("region", std::isfinite(own.volume) ? o.str() : "null").raw("in_domain", "null").str();
            } else if (r.dimension() == N_DIM) {
                const std::vector<double> & f = copy >= 0 ? region::cell_fractions(mesh, r)
                                                          : regions.fractions(entry.at("region"), key + ".region");
                if (p.sampling == Sampling::POINT) {
                    // The reconstruction integrated over each cell's part inside
                    const uint32_t degree = static_cast<uint32_t>(std::max(reconstruction.order - 1, 0));
                    probe::VolumeQuadrature q = probe::volume_quadrature(mesh, r, degree, mesh.n_global_cells > 0);
                    p.quadrature.in_cells(mesh, q.points, {}, n_evaluated);
                    p.geometry.dim = static_cast<uint8_t>(r.dimension());
                    p.geometry.revolved = mesh.axisymmetric;
                    p.geometry.type = "region " + r.summary();
                    p.geometry.quad_weights = std::move(q.weights);
                    double volume = 0.0;
                    for (const double w : p.geometry.quad_weights) volume += w;
                    region_measures(p, mesh, r, f, key + ".region", &volume);
                } else {
                    // Filled regions weigh each cell by f V
                    std::vector<double> weights(mesh.n_owned(), 0.0);
                    for (uint32_t c = 0; c < mesh.n_owned(); c++) weights[c] = f[c] * double(mesh.h_cell_measure(c));
                    select_region(p, mesh, r, weights, n_evaluated);
                    region_measures(p, mesh, r, f, key + ".region");
                }
                if (p.resampled) {
                    const std::array<uint32_t, N_DIM> counts = volume_grid_counts(entry, key);
                    p.geometry.nodes = probe::volume_grid(mesh, r, counts, mesh.n_global_cells > 0);
                    if (p.geometry.nodes.empty()) {
                        throw InputError(Diagnostic{.key = key + ".n_points",
                                                    .line = line_of(entry, "n_points"),
                                                    .message = "places no node of its grid inside both the region and "
                                                               "the mesh",
                                                    .fix = "Give more points, or a region that overlaps the domain",
                                                    .docs = "docs/guide/probes.md#grids-in-regions"});
                    }
                    p.nodes.locate(mesh, p.geometry.nodes, n_evaluated);
                }
            } else if (p.resampled) {
                p.geometry = surface_grid(entry, r, key);
                p.clipped = clip_to_mesh(p.geometry, mesh, key + ".region", line_of(entry, "region"));
                p.nodes.locate(mesh, p.geometry.nodes, n_evaluated, p.geometry.normals);
                if (!p.reductions.empty()) {
                    p.quadrature.locate(mesh, p.geometry.quad_points, n_evaluated, p.geometry.quad_normals);
                }
            } else if (r.solution() || r.moving()) {
                // Extracted at each write from the solution, or where it is, then
                const bool normals = std::any_of(h_codes.begin(), h_codes.end(), [](int32_t k) { return code::normals(k); });
                auto iso = std::make_shared<Probe::Isosurface>();
                iso->mesh = &mesh;
                iso->region = std::make_shared<region::Region>(r.with_root(r.root(), r.copies()));
                if (r.solution()) {
                    iso->levels = std::make_shared<region::CrossedLevels>(
                        mesh, *iso->region,
                        std::make_shared<region::SolutionLevels>(mesh, r.conditions(), species_names, cell_fields));
                    iso->extraction = std::make_shared<region::Extraction>(mesh, *iso->region);
                }
                iso->n_evaluated = n_evaluated;
                iso->per_cell = p.sampling == Sampling::CELL && !normals && !p.gradients;
                iso->n_cells = mesh.n_global_cells > 0 ? mesh.n_global_cells : mesh.n_owned();
                p.isosurface = std::move(iso);
                p.geometry.dim = static_cast<uint8_t>(r.dimension());
                p.geometry.type = "region " + r.summary();
                p.measures = json::Object().raw("region", "null").raw("in_domain", "null").str();
            } else {
                const bool normals = std::any_of(h_codes.begin(), h_codes.end(), [](int32_t k) { return code::normals(k); });
                select_elements(p, mesh, r, n_evaluated, p.sampling == Sampling::CELL && !normals && !p.gradients);
            }
            if (p.quadrature.n_global == 0 && !p.isosurface) {
                throw InputError(Diagnostic{.key = key + ".region",
                                            .line = line_of(entry, "region"),
                                            .message = "covers no part of any cell of the mesh",
                                            .fix = "Move or enlarge the region so that it overlaps the domain",
                                            .docs = "docs/guide/probes.md#region-probes"});
            }
        } else if (boundary) {
            const std::vector<std::string> zones = snapshot ? region_zones : boundary_zones(input, entry, key, region_zones);
            for (const auto & z : zones) {
                const auto & all = mesh.h_face_zones();
                const bool here = std::any_of(all.begin(), all.end(), [&](const FaceZone & fz) {
                    return fz.get_name() == z && fz.get_type() == FaceZoneType::BOUNDARY;
                });
                if ((distributed ? comm::allreduce(uint32_t(here), comm::Op::SUM) : uint32_t(here)) == 0) {
                    throw InputError(key + ": unknown boundary zone " + z + ".");
                }
            }
            probe::FaceSet set = probe::boundary_faces(mesh, zones, distributed);
            p.nodes.on_faces(mesh, set, static_cast<uint32_t>(h_codes.size()));
            p.geometry = std::move(set.geometry);
            p.geometry.type = zones.size() == 1 ? "boundary " + zones[0] : "boundaries";
            if (p.lagrange_degree > 0) lagrange_elements(p, mesh);
        } else if (cut) {
            const auto [x, n, bounded, bounds] = read_cut_plane(*where, gkey);
            probe::CutSet set = probe::cut_plane(mesh, x, n, mesh.n_global_cells > 0, bounded ? &bounds : nullptr);
            const double l = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
            probe::Point unit_n;
            for (size_t d = 0; d < N_DIM; d++) unit_n[d] = n[d] / l;
            p.nodes.in_cells(mesh, set.nodes, {unit_n}, static_cast<uint32_t>(h_codes.size()));
            if (!p.reductions.empty()) p.quadrature.in_cells(mesh, set.quadrature, {unit_n}, static_cast<uint32_t>(h_codes.size()));
            p.geometry = std::move(set.geometry);
            if (p.nodes.n_global == 0) throw InputError(gkey + ": the plane misses the mesh.");
            if (p.lagrange_degree > 0) lagrange_elements(p, mesh);
        } else if (probe::Geometry g = probe::make_geometry(*where, gkey); g.placement) {
            reject_motion(g);
            auto track = std::make_shared<Probe::Track>();
            if (!point_locator) point_locator = std::make_shared<const PointLocator>(mesh);
            track->mesh = &mesh;
            track->locator = point_locator;
            track->start = g;
            track->n_evaluated = static_cast<uint32_t>(h_codes.size());
            track->quadrature = !p.reductions.empty() && g.dim > 0;
            p.geometry = std::move(g);
            p.track = std::move(track);
            p.track_to(0.0);
        } else if (!g.curves.empty()) {
            // One sample per cell each curve crosses
            probe::CurveCells set = probe::curve_cells(mesh, g, mesh.n_global_cells > 0);
            const uint32_t n_evaluated = static_cast<uint32_t>(h_codes.size());
            p.nodes.in_cells(mesh, set.nodes, {}, n_evaluated);
            if (!p.reductions.empty()) p.quadrature.in_cells(mesh, set.quadrature, {}, n_evaluated);
            if (N_DIM == 2) {
                p.nodes.set_normals(set.node_normals);
                if (!p.reductions.empty()) p.quadrature.set_normals(set.quad_normals);
            }
            p.geometry = std::move(set.geometry);
            if (p.nodes.n_global == 0) {
                throw InputError(Diagnostic{.key = gkey,
                                            .line = line_of(*where),
                                            .message = "crosses no cell of the mesh",
                                            .fix = "Move or resize it so that it crosses the domain",
                                            .docs = "docs/guide/probes.md#samples-outside-the-domain"});
            }
            p.clipped = clip_curves(p.geometry, set.length, gkey);
        } else {
            p.geometry = std::move(g);
            p.clipped = clip_to_mesh(p.geometry, mesh, gkey, line_of(*where));
            p.nodes.locate(mesh, p.geometry.nodes, static_cast<uint32_t>(h_codes.size()), p.geometry.normals);
            if (!p.reductions.empty() && p.geometry.dim > 0) {
                p.quadrature.locate(mesh, p.geometry.quad_points, static_cast<uint32_t>(h_codes.size()),
                                    p.geometry.quad_normals);
            }
        }
    }

    if (probe_c0 && mesh_in) {
        for (Samples * set : {&p.nodes, &p.quadrature}) {
            if (set->n_global > 0) {
                attach_c0(*set, *mesh_in, h_codes, p.nodes.polynomial_gradients,
                          static_cast<uint32_t>(species_names.size()));
            }
        }
        p.continuity = continuity::C0;
        point_species_wanted = point_species_wanted || std::ranges::any_of(h_codes, mass_fraction);
    }
    for (size_t v = 0; v < p.variables.size(); v++) {
        const int32_t k = h_codes[v];
        const bool cell_column = std::any_of(p.cell_columns.begin(), p.cell_columns.end(),
                                             [&](const auto & c) { return c.first == v; });
        const bool species = k >= CellSampler::FIRST_SPECIES && k < code::FIRST && !(probe_c0 && mass_fraction(k));
        if (cell_column || species || (p.sampling == Sampling::CELL && !boundary)) {
            p.value_kinds.push_back(snapshot_block::value_kind(p.variables[v]));
        } else {
            p.value_kinds.push_back(p.sampling == Sampling::POINT ? snapshot_block::value::POINT_VALUE
                                                             : snapshot_block::value::CELL_STATE);
        }
    }
    if (c0) {
        const bool iso = elements && elements->solution();
        const std::optional<uint32_t> carrier = elements && !iso ? analytic_carrier(*elements) : std::nullopt;
        if (!iso && !cut && !carrier && !boundary) c0_unsupported(elements && elements->moving() ? "a moving surface" : "this region");
        auto k = std::make_shared<Probe::Continuous>();
        std::vector<int32_t> codes;
        if (cut) {
            const auto [x, n, bounded, bounds] = read_cut_plane(*where, gkey);
            k->plane = true;
            k->bounded = bounded;
            for (size_t d = 0; d < N_DIM; d++) {
                k->x[d] = static_cast<double>(x[d]);
                k->n[d] = static_cast<double>(n[d]);
                k->lo[d] = std::min(bounds[0][d], bounds[1][d]);
                k->hi[d] = std::max(bounds[0][d], bounds[1][d]);
            }
            codes.push_back(CellSampler::RHO);
        } else if (carrier) {
            k->surface = std::make_shared<const region::Region>(elements->with_root(elements->root(), elements->copies()));
            k->carrier = *carrier;
            codes.push_back(CellSampler::RHO);
        } else if (boundary) {
            k->zone = true;
        } else {
            const region::Condition & c = elements->conditions().at(0);
            const int32_t point = code::point_code(c.field);
            try {
                codes.push_back(point >= 0 ? point : variable_code(c.field, species_names, key));
            } catch (const InputError &) {
                c0_unsupported("an isosurface of " + c.field);
            }
            k->value = c.value;
        }
        for (size_t v = 0; v < p.variables.size(); v++) {
            const bool point = p.value_kinds[v] == snapshot_block::value::POINT_VALUE;
            k->is_point.push_back(point ? 1 : 0);
            if (!point) continue;
            k->point_variables.push_back(static_cast<uint32_t>(v));
            const int32_t pc = code::point_code(p.variables[v]);
            codes.push_back(pc >= 0 ? pc : h_codes[v]);
        }
        k->gradients = std::any_of(codes.begin(), codes.end(), [](int32_t c) {
            return c >= code::POINT_DERIVED && c < code::POINT_DERIVED + code::MACH;
        });
        p.continuous = k;
        if (mesh_in && k->zone) {
            if (comm::is_root() || !distributed) p.weld_zone();
        } else if (mesh_in) {
            if (iso && !region::single_level(*p.isosurface->region)) c0_unsupported("an isosurface clipped or flipped");
            k->mesh = mesh_in;
            k->degree = std::max<uint32_t>(polynomial_degree, 1);
            k->summary = iso ? p.isosurface->region->summary() : carrier ? elements->summary() : "cut plane";
            k->codes = to_device(codes, "probe_c0_codes");
        }
    }
    if (p.average) {
        for (auto & v : p.variables) v = "MEAN_" + v;
    }
    const Dimension measure = geometry_field("AREA", p.geometry).dimension;
    std::vector<std::pair<std::string, Dimension>> reduction_columns;
    for (const Reduction r : p.reductions) {
        if (r == Reduction::MOMENT) {
            // About moment_center: the z component in 2D
            for (const auto & vector : p.moment_vectors) {
                const Dimension d = field_units::describe(vector.first).dimension.times(measure).times(dim::length);
                for (size_t a = N_DIM == 2 ? 2 : 0; a < 3; a++) {
                    reduction_columns.emplace_back("MOMENT_" + vector.first + "_" + AXES[a], d);
                }
            }
            continue;
        }
        for (const auto & v : p.variables) {
            const Dimension d = field_units::describe(v).dimension;
            // Integrals take the units of the measure (sums over points)
            reduction_columns.emplace_back(column_prefix(r) + v, r == Reduction::INTEGRAL ? d.times(measure) : d);
        }
    }
    const char * point_label = boundary ? "face" : cut ? "cell" : "point";
    if (!snapshot && entry.contains("spectra")) {
        if (p.average) {
            throw InputError(Diagnostic{.key = key + ".spectra",
                                        .line = line_of(entry, "spectra"),
                                        .message = "is for the instantaneous samples, but average = true writes "
                                                   "their time averages",
                                        .fix = "Give the spectra to a probe without average",
                                        .docs = "docs/guide/probes.md#time-spectra"});
        }
        std::vector<std::pair<std::string, Dimension>> sampled;
        if (!p.from_region || p.resampled) {
            for (const auto & v : p.variables) sampled.emplace_back(v, field_units::describe(v).dimension);
        }
        p.spectra = std::make_unique<ProbeSpectra>(entry.at("spectra"), key + ".spectra", p.name,
                                                   static_cast<double>(p.time_interval), sampled, reduction_columns,
                                                   p.geometry.nodes.size(), point_label);
    }
    if (!mesh_in) {
        probes.push_back(std::move(probe_ptr));
        return;
    }
    p.reconstruction = reconstruction;
    if (p.nodes.located && !p.track) p.locations = p.nodes.locations(*mesh_in);
    if (!p.measures.empty() && !p.internal) {
        run_log::write(json::Object().add("type", "probe").add("probe", p.name).raw("sampling", p.sampling_json()), true);
    }
    on_root(distributed, [&] {
        if (p.write_samples && p.format == Format::PLANES && !resume && output_files_enabled()) {
            // A fresh run starts the directory afresh, as it does a CSV file: it holds one history
            for (const std::string & f : inflow_plane::list(p.file)) std::filesystem::remove(f);
        }
        if (p.write_samples && p.format == Format::CSV) {
            std::vector<std::pair<std::string, Dimension>> columns = {
                {"step", dim::none}, {"t", dim::time}, {point_label, dim::none}};
            for (size_t d = 0; d < N_DIM; d++) columns.emplace_back(std::string(1, "xyz"[d]), dim::length);
            if (!p.geometry.node_weights.empty()) {
                if (!p.geometry.arc_length.empty()) columns.emplace_back("s", dim::length);
                for (size_t d = 0; d < N_DIM && !p.geometry.normals.empty(); d++) {
                    columns.emplace_back(std::string("N_") + "XYZ"[d], dim::none);
                }
                columns.emplace_back("AREA", geometry_field("AREA", p.geometry).dimension);
            }
            for (const auto & v : p.variables) columns.emplace_back(v, field_units::describe(v).dimension);
            p.out = open_csv(p.file, resume, columns);
        }
        if (!p.reductions.empty()) {
            std::vector<std::pair<std::string, Dimension>> columns = {
                {"step", dim::none}, {"t", dim::time}, {measure_name(p.geometry), measure}};
            columns.insert(columns.end(), reduction_columns.begin(), reduction_columns.end());
            p.out_reductions = p.internal ? std::make_shared<std::ofstream>() : open_csv(p.reductions_file, resume, columns);
        }
        if (p.spectra && p.spectra->needs_samples()) {
            p.out_spectra = open_csv(p.spectra->samples_file(), resume, p.spectra->sample_columns());
        }
        if (p.spectra && p.spectra->needs_reductions()) {
            p.out_reduction_spectra = open_csv(p.spectra->reductions_file(), resume, p.spectra->reduction_columns());
        }
#ifdef Mallard_HAS_HDF5
        if (p.write_samples && p.format == Format::HDF5 && output_files_enabled() &&
            !(resume && std::filesystem::exists(p.file))) {
            make_parent(p.file);
            const std::lock_guard<std::mutex> lock(h5::mutex());
            // Room for a provenance attribute of any size (annotate)
            h5::Handle fapl(H5Pcreate(H5P_FILE_ACCESS), H5Pclose, "H5Pcreate");
            h5::Handle fcpl(h5::file_creation(fapl, std::numeric_limits<size_t>::max()), H5Pclose, "H5Pcreate");
            h5::Handle file(H5Fcreate(p.file.c_str(), H5F_ACC_TRUNC, fcpl, fapl), H5Fclose, "creating " + p.file);
            {
                h5::Handle root(H5Gopen2(file, "/", H5P_DEFAULT), H5Gclose, "opening /");
                h5::write_int_attribute(root, "version", static_cast<int>(file_format::PROBE_OUTPUT.version));
            }
            const uint64_t n = p.geometry.nodes.size();
            std::vector<double> xyz;
            for (const auto & x : p.geometry.nodes) xyz.insert(xyz.end(), x.begin(), x.end());
            h5::write_rows(file, "coordinates", n, N_DIM, 0, n, xyz.data(), H5P_DEFAULT);
            h5::annotate(file, "coordinates", FieldDescription{dim::length, "sample coordinates", "", ""});
            if (!p.geometry.arc_length.empty()) {
                h5::write_rows(file, "arc_length", n, 1, 0, n, p.geometry.arc_length.data(), H5P_DEFAULT);
                h5::annotate(file, "arc_length", FieldDescription{dim::length, "arc length", "", ""});
                std::vector<uint64_t> nodes, offsets = {0};
                for (const auto & line : p.geometry.polylines) {
                    nodes.insert(nodes.end(), line.begin(), line.end());
                    offsets.push_back(nodes.size());
                }
                h5::Handle group(H5Gcreate2(file, "polylines", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Gclose,
                                 "creating polylines");
                h5::write_rows(file, "polylines/nodes", nodes.size(), 1, 0, nodes.size(), nodes.data(),
                               H5P_DEFAULT);
                h5::write_rows(file, "polylines/offsets", offsets.size(), 1, 0, offsets.size(), offsets.data(),
                               H5P_DEFAULT);
            }
            if (!p.geometry.normals.empty()) {
                std::vector<double> normals;
                for (const auto & x : p.geometry.normals) normals.insert(normals.end(), x.begin(), x.end());
                h5::write_rows(file, "NORMAL", n, N_DIM, 0, n, normals.data(), H5P_DEFAULT);
                h5::annotate(file, "NORMAL", geometry_field("NORMAL", p.geometry));
            }
            if (!p.geometry.node_weights.empty()) {
                h5::write_rows(file, "AREA", n, 1, 0, n, p.geometry.node_weights.data(), H5P_DEFAULT);
                h5::annotate(file, "AREA", geometry_field("AREA", p.geometry));
            }
            if (!p.geometry.polygon_offsets.empty()) {
                const auto & g = p.geometry;
                std::vector<double> xyz_v;
                for (const auto & x : g.vertices) xyz_v.insert(xyz_v.end(), x.begin(), x.end());
                std::vector<uint64_t> vertices(g.polygon_vertices.begin(), g.polygon_vertices.end());
                h5::Handle group(H5Gcreate2(file, "polygons", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Gclose,
                                 "creating polygons");
                if (!g.vertices.empty()) {
                    h5::write_rows(file, "vertices", g.vertices.size(), N_DIM, 0, g.vertices.size(), xyz_v.data(),
                                   H5P_DEFAULT);
                    h5::annotate(file, "vertices", FieldDescription{dim::length, "polygon vertex coordinates", "", ""});
                }
                h5::write_rows(file, "polygons/vertices", vertices.size(), 1, 0, vertices.size(), vertices.data(),
                               H5P_DEFAULT);
                h5::write_rows(file, "polygons/offsets", g.polygon_offsets.size(), 1, 0, g.polygon_offsets.size(),
                               g.polygon_offsets.data(), H5P_DEFAULT);
            }
            auto extensible = [&](const std::string & name, hid_t dtype, uint64_t cols) {
                const int rank = cols > 0 ? 2 : 1;
                const hsize_t dims[2] = {0, cols}, max[2] = {H5S_UNLIMITED, cols};
                const hsize_t chunk[2] = {cols > 0 ? hsize_t(1) : hsize_t(256), std::max<hsize_t>(cols, 1)};
                h5::Handle space(H5Screate_simple(rank, dims, max), H5Sclose, "H5Screate_simple");
                h5::Handle plist(H5Pcreate(H5P_DATASET_CREATE), H5Pclose, "H5Pcreate");
                h5::check(H5Pset_chunk(plist, rank, chunk), "H5Pset_chunk");
                h5::Handle lcpl(H5Pcreate(H5P_LINK_CREATE), H5Pclose, "H5Pcreate");
                h5::check(H5Pset_create_intermediate_group(lcpl, 1), "H5Pset_create_intermediate_group");
                h5::Handle dset(H5Dcreate2(file, name.c_str(), dtype, space, lcpl, plist, H5P_DEFAULT), H5Dclose,
                                "creating " + name);
            };
            extensible("step", H5T_STD_U64LE, 0);
            extensible("time", H5T_IEEE_F64LE, 0);
            h5::annotate(file, "step", FieldDescription{dim::none, "time step", "", ""});
            h5::annotate(file, "time", FieldDescription{dim::time, "time", "", ""});
            for (const auto & v : p.variables) {
                extensible("fields/" + v, H5T_IEEE_F64LE, n);
                h5::annotate(file, "fields/" + v, field_units::describe(v));
            }
            for (size_t v = 0; v < p.variables.size(); v++) {
                h5::cell_methods(file, "fields/" + p.variables[v], snapshot_block::cell_methods(p.field_of(v)));
            }
        }
#endif
    });
    const bool extrema = std::any_of(p.reductions.begin(), p.reductions.end(),
                                     [](Reduction r) { return r == Reduction::MIN || r == Reduction::MAX; });
    p.point_value = !p.snapshot && (!p.from_region || p.resampled) && p.nodes.n_global == 1 &&
                    (p.write_samples || extrema || p.quadrature.n_global == 0);
    p.monitored = reduction_columns;
    if (p.point_value) {
        for (const auto & v : p.variables) p.monitored.emplace_back(v, field_units::describe(v).dimension);
    }
    probes.push_back(std::move(probe_ptr));
}

std::string Probes::set_interval(const std::string & name, uint64_t steps, bool snapshot, const bool apply) {
    for (auto & p : probes) {
        if (p->name != name || p->snapshot != snapshot || p->internal) continue;
        if (p->interval == 0) return "is written every time_interval; set that instead";
        if (steps == 0) return "interval must be positive";
        if (!apply) return "";
        p->interval = steps;
        return "";
    }
    return snapshot ? "no [[write_data]] with prefix " + name : "no [[probes]] named " + name;
}

std::string Probes::set_time_interval(const std::string & name, rtype value, rtype t, bool snapshot, const bool apply) {
    for (auto & p : probes) {
        if (p->name != name || p->snapshot != snapshot || p->internal) continue;
        if (p->interval > 0) return "is written every interval steps; set that instead";
        if (!(value > 0.0_r)) return "time_interval must be positive";
        if (p->spectra) return "keeps its time_interval: its spectra need equally spaced samples";
        if (!apply) return "";
        p->time_interval = value;
        p->n_written = static_cast<uint64_t>(std::floor(t / value + precision_tol(1e-9, 1e-5))) + 1;
        return "";
    }
    return snapshot ? "no [[write_data]] with prefix " + name : "no [[probes]] named " + name;
}

void Probes::resume([[maybe_unused]] uint64_t step, rtype t) {
    const rtype tol = precision_tol(1e-9, 1e-5);
    for (auto & pp : probes) {
        Probe & p = *pp;
        if (p.time_interval > 0.0_r) {
            p.n_written = static_cast<uint64_t>(std::floor(t / p.time_interval + tol)) + 1;
        }
    }
    if (!output_files_enabled()) return;
    // A file a rewind cuts back keeps a copy of what it held
    [[maybe_unused]] const auto set_aside = [](const std::string & file) {
        const std::string to = run_log::rewound_path(file, provenance::run_id());
        std::error_code error;
        std::filesystem::create_directories(std::filesystem::path(to).parent_path(), error);
        if (!error) std::filesystem::copy_file(file, to, std::filesystem::copy_options::overwrite_existing, error);
        if (error) throw std::runtime_error("Could not copy " + file + ", which the rewind cuts back, to " + to + ": " + error.message());
    };
    on_root(distributed, [&] {
        for (auto & pp : probes) {
            Probe & p = *pp;
            if (!p.write_samples) continue;
            if (p.format == Format::PLANES) {
                // Planes after the restart belong to the run it supersedes
                const double t_end = static_cast<double>(t) + double(tol) * double(p.time_interval);
                for (const std::string & f : inflow_plane::list(p.file)) {
                    if (!(inflow_plane::read(f, true).time > t_end)) continue;
                    const std::string to = run_log::rewound_path(f, provenance::run_id());
                    std::error_code error;
                    std::filesystem::create_directories(std::filesystem::path(to).parent_path(), error);
                    if (!error) std::filesystem::rename(f, to, error);
                    if (error) {
                        throw std::runtime_error("Could not move " + f + ", which the rewind supersedes, to " + to +
                                                 ": " + error.message());
                    }
                }
            }
            if (p.format == Format::VTP && std::filesystem::exists(p.file)) {
                // Keep the series up to the restart time
                std::ifstream in(p.file);
                std::stringstream ss;
                ss << in.rdbuf();
                const std::string text = ss.str();
                const std::regex entry_re("timestep=\"([^\"]+)\"(?: step=\"([^\"]+)\")? file=\"([^\"]+)\"");
                for (auto it = std::sregex_iterator(text.begin(), text.end(), entry_re); it != std::sregex_iterator();
                     ++it) {
                    const double t_entry = std::stod((*it)[1].str());
                    const int64_t step_entry = (*it)[2].matched ? std::stoll((*it)[2].str()) : -1;
                    if (t_entry <= static_cast<double>(t) * (1.0 + 1e-12)) {
                        p.series.push_back({t_entry, step_entry, (*it)[3].str()});
                    }
                }
            }
#ifdef Mallard_HAS_HDF5
            if (p.format == Format::VTKHDF && p.snapshot) {
                p.vtkhdf_mesh_checked = false;
                const std::filesystem::path f(p.file);
                p.index_steps = vtkhdf_series::resume(
                    p.file, static_cast<double>(t), (f.parent_path() / (f.stem().string() + "_legacy.vtkhdf")).string());
            } else if (p.format == Format::VTKHDF && std::filesystem::exists(p.file)) {
                // Continue after the snapshots up to the restart time
                const std::lock_guard<std::mutex> lock(h5::mutex());
                h5::Handle file(H5Fopen(p.file.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Fclose, "opening " + p.file);
                h5::Handle steps(H5Gopen2(file, "VTKHDF/Steps", H5P_DEFAULT), H5Gclose, "opening VTKHDF/Steps");
                const std::vector<double> times =
                    h5::read_rows<double>(steps, "Values", 0, h5::n_rows(steps, "Values"), 1, H5P_DEFAULT);
                while (p.vtkhdf_steps < times.size() && times[p.vtkhdf_steps] <= static_cast<double>(t) * (1.0 + 1e-12)) {
                    p.vtkhdf_steps++;
                }
                if (p.vtkhdf_steps < times.size()) set_aside(p.file);
            }
            if (p.format == Format::HDF5 && std::filesystem::exists(p.file)) {
                // Drop the rows after the restart step
                const std::lock_guard<std::mutex> lock(h5::mutex());
                h5::Handle file(H5Fopen(p.file.c_str(), H5F_ACC_RDWR, H5P_DEFAULT), H5Fclose, "opening " + p.file);
                {
                    h5::Handle root(H5Gopen2(file, "/", H5P_DEFAULT), H5Gclose, "opening /");
                    file_format::check_version(file_format::PROBE_OUTPUT, p.file,
                                               h5::read_int_attribute(root, "version"));
                }
                const uint64_t n_rows = h5::n_rows(file, "step");
                const std::vector<uint64_t> steps = h5::read_rows<uint64_t>(file, "step", 0, n_rows, 1, H5P_DEFAULT);
                uint64_t keep = 0;
                while (keep < steps.size() && steps[keep] <= step) keep++;
                if (keep < steps.size()) set_aside(p.file);
                std::vector<std::string> names = {"step", "time"};
                for (const auto & v : p.variables) names.push_back("fields/" + v);
                for (const auto & name : names) {
                    h5::Handle dset(H5Dopen2(file, name.c_str(), H5P_DEFAULT), H5Dclose, "opening " + name);
                    hsize_t dims[2] = {keep, p.geometry.nodes.size()};
                    h5::check(H5Dset_extent(dset, dims), "H5Dset_extent");
                }
            }
#endif
        }
    });
}

bool Probes::Probe::due(uint64_t step, rtype t) const {
    if (step == step_last) return false;
    if (interval > 0) return step % interval == 0;
    return t >= due_time();
}

rtype Probes::Probe::due_time() const { return probe_clock::due_time(n_written, time_interval, time_tol()); }

void Probes::due_limits(const uint64_t step, uint64_t & step_limit, rtype & t_limit) const {
    bool average = false;
    for (const auto & p : probes) {
        if (p->staged) continue;
        if (p->interval > 0) {
            step_limit = std::min(step_limit, (step / p->interval + 1) * p->interval);
        } else {
            t_limit = std::min(t_limit, p->due_time());
        }
        average = average || p->average;
    }
    if (average) step_limit = std::min(step_limit, (step / average_interval + 1) * average_interval);
}

bool Probes::due(uint64_t step, rtype t) const {
    return std::any_of(probes.begin(), probes.end(), [&](const auto & p) { return p->due(step, t); });
}

bool Probes::probes_due(uint64_t step, rtype t) const {
    return std::any_of(probes.begin(), probes.end(), [&](const auto & p) { return !p->snapshot && p->due(step, t); });
}

bool Probes::snapshots_due(uint64_t step, rtype t) const {
    return std::any_of(probes.begin(), probes.end(), [&](const auto & p) { return p->snapshot && p->due(step, t); });
}

bool Probes::snapshots_need_transport() const {
    return std::any_of(probes.begin(), probes.end(), [](const auto & p) { return p->snapshot && p->transport; });
}

bool Probes::point_values_due(uint64_t step, rtype t) const {
    return std::any_of(probes.begin(), probes.end(), [&](const auto & p) {
        return !p->snapshot && (p->sampling == Sampling::POINT || p->solution) && p->due(step, t);
    });
}

bool Probes::gradients_due(uint64_t step, rtype t) const {
    return std::any_of(probes.begin(), probes.end(),
                       [&](const auto & p) { return !p->snapshot && p->gradients && p->due(step, t); });
}

bool Probes::transport_due(uint64_t step, rtype t) const {
    return std::any_of(probes.begin(), probes.end(),
                       [&](const auto & p) { return !p->snapshot && p->transport && p->due(step, t); });
}

bool Probes::all_gradients_due(uint64_t step, rtype t, bool wall_state, bool snapshots, bool force) const {
    return std::any_of(probes.begin(), probes.end(), [&](const auto & p) {
        return p->snapshot == snapshots && (p->diffusive || (wall_state && p->gradients)) &&
               p->due_or_forced(step, t, force);
    });
}

struct Probes::NodeOutput {
    NodeValues * nodes = nullptr;
    const Mesh * mesh = nullptr;
    std::vector<std::string> species_names;
    std::shared_ptr<Projection> projection;
    std::vector<std::string> names;  // the requested fields, in the order of codes
    Kokkos::View<int32_t *> codes;
    Kokkos::View<uint32_t *> node_group;  // per local node: its group, or UINT32_MAX (of no owned cell)
    Kokkos::View<rtype *, Kokkos::SharedHostPinnedSpace> values;  // [field][local node]
};

bool Probes::any_gradients() const {
    if (node_output && !node_output->nodes->requested.empty()) return true;
    return std::any_of(probes.begin(), probes.end(),
                       [](const auto & p) { return p->gradients || p->sampling == Sampling::POINT; });
}

bool Probes::reads(const Data & data) const {
    return std::any_of(probes.begin(), probes.end(), [&](const auto & p) {
        return std::any_of(p->cell_columns.begin(), p->cell_columns.end(),
                           [&](const auto & column) { return column.second == &data; });
    });
}

bool Probes::any_solution() const {
    return std::any_of(probes.begin(), probes.end(), [](const auto & p) { return p->solution; });
}

bool Probes::any_point_values() const {
    return std::any_of(probes.begin(), probes.end(), [](const auto & p) { return p->sampling == Sampling::POINT; });
}

rtype Probes::next_time(const bool unstaged) const {
    rtype t = std::numeric_limits<rtype>::infinity();
    for (const auto & p : probes) {
        if (unstaged && p->staged) continue;
        if (p->time_interval > 0.0_r) t = std::min(t, probe_clock::next_time(p->n_written, p->time_interval));
    }
    return t;
}

bool Probes::any_snapshots() const {
    return std::any_of(probes.begin(), probes.end(), [](const auto & p) { return p->snapshot; });
}

void Probes::write(uint64_t step, rtype t, const ProbeFields & fields, bool snapshots, bool force) {
    for (auto & pp : probes) {
        if (pp->snapshot == snapshots) write_probe(*pp, step, t, &fields, force, -1);
    }
}

bool Probes::can_stage(const size_t k, const Statistics & statistics) const {
    const Probe & p = *probes[k];
    const bool device_columns = std::all_of(p.cell_columns.begin(), p.cell_columns.end(), [&](const auto & c) {
        return statistics.device_column(c.second->name()).exists();
    });
    const bool cut = !p.isosurface || (p.isosurface->levels && (p.isosurface->per_cell ||
                     region::cuts_on_device(*p.isosurface->mesh, *p.isosurface->region)));
    return !p.snapshot && !p.track && cut && device_columns &&
           (p.interval > 0 || p.time_interval > 0.0_r);
}

bool Probes::reads_intervals(const size_t k) const {
    const auto & columns = probes[k]->device_columns;
    return std::any_of(columns.begin(), columns.end(), [](const auto & c) { return c.second.interval(); });
}

bool Probes::moves(const size_t k) const { return probes[k]->motion != nullptr || probes[k]->isosurface != nullptr; }

bool Probes::reduces_staged(const size_t k) const {
    const Probe & p = *probes[k];
    if (!p.isosurface) return true;
    return p.isosurface->levels && region::cuts_on_device(*p.isosurface->mesh, *p.isosurface->region);
}

bool Probes::follows_solution(const size_t k) const { return probes[k]->solution; }

void Probes::stage(const size_t k, const uint64_t n_records, const Statistics & statistics, const double t,
                   const bool reduce, const bool use_nccl) {
    Probe & p = *probes[k];
    p.staged = true;
    p.device_columns.clear();
    for (const auto & [column, data] : p.cell_columns) {
        p.device_columns.emplace_back(column, statistics.device_column(data->name()));
    }
    if (p.motion) {
        // Twice the cells it covers at t (a write it outgrows stops the device, which stages it anew)
        Probe::Motion & m = *p.motion;
        const size_t n_owned = m.covered.extent(0);
        m.capacity = static_cast<uint32_t>(std::min<size_t>(n_owned, std::max<size_t>(2 * size_t(p.cover(t)), 64)));
        using Pinned = Kokkos::SharedHostPinnedSpace;
        m.staged_cells =
            Kokkos::View<uint32_t **, Kokkos::LayoutRight, Pinned>("probe_staged_cells", n_records, m.capacity);
        m.staged_weights =
            Kokkos::View<double **, Kokkos::LayoutRight, Pinned>("probe_staged_weights", n_records, m.capacity);
        m.staged_count = Kokkos::View<uint32_t *, Pinned>("probe_staged_count", n_records);
    }
    if (p.isosurface) {
        // Twice the cells its levels are selected in at t, as a moving region's
        Probe::Isosurface & iso = *p.isosurface;
        const size_t n_owned = iso.mesh->n_owned();
        const region::Levels levels = iso.levels->update(t);
        const size_t n_crossed = levels.cells.size();
        iso.capacity = static_cast<uint32_t>(std::min<size_t>(n_owned, std::max<size_t>(2 * n_crossed, 64)));
        using Pinned = Kokkos::SharedHostPinnedSpace;
        iso.cut = nullptr;
        if (!iso.per_cell || reduce) {
            // Twice the quadrature points of the surface at t, and as many per staged cell as it has per crossed
            // cell over the ranks, cut where they lie (per cell: for the cells' weights alone)
            const uint64_t n_points = iso.extraction->elements(levels).quad_points.size();
            uint64_t all_points = n_points, all_crossed = n_crossed;
            if (iso.mesh->n_global_cells > 0) {
                all_points = comm::allreduce(all_points, comm::Op::SUM);
                all_crossed = comm::allreduce(all_crossed, comm::Op::SUM);
            }
            const uint64_t per_cell = all_crossed > 0 ? (all_points + all_crossed - 1) / all_crossed : 1;
            const uint32_t capacity = static_cast<uint32_t>(
                std::max<uint64_t>({2 * n_points, per_cell * iso.capacity, 256}));
            iso.cut = std::make_shared<region::LevelCut>(*iso.mesh, *iso.region, *iso.extraction, iso.levels, capacity);
        }
        if (iso.per_cell) {
            Samples & c = iso.crossed;
            c.cells = iso.levels->cells();
            c.count = iso.levels->count();
            c.normals = Kokkos::View<rtype *[N_DIM]>("probe_crossed_normals", n_owned);
            c.W = Kokkos::View<rtype *[N_CONSERVATIVE]>("probe_crossed_W", n_owned);
            c.values = Kokkos::View<rtype **, Kokkos::LayoutRight>("probe_crossed_values", n_owned, p.n_evaluated());
            c.allocate_staging(n_records, iso.capacity);
        } else {
            const uint32_t capacity = iso.cut->capacity();
            Samples & q = iso.points;
            q.cells = iso.cut->cells();
            q.count = iso.cut->total();
            q.inside = Kokkos::View<uint32_t *>("probe_cut_inside", capacity);
            const auto inside = q.inside;
            gated::parallel_for("probe_cut_inside", capacity, KOKKOS_LAMBDA(const uint32_t i) { inside(i) = i; });
            q.inside_cells = q.cells;
            q.inside_offsets = Kokkos::View<rtype *[N_DIM]>("probe_cut_offsets", capacity);
            q.inside_W = Kokkos::View<rtype *[N_CONSERVATIVE]>("probe_cut_inside_W", capacity);
            q.unique_cells = iso.levels->cells();
            q.unique_count = iso.levels->count();
            q.normals = Kokkos::View<rtype *[N_DIM]>("probe_cut_normals", capacity);
            q.W = Kokkos::View<rtype *[N_CONSERVATIVE]>("probe_cut_W", capacity);
            q.values = Kokkos::View<rtype **, Kokkos::LayoutRight>("probe_cut_values", capacity, p.n_evaluated());
            q.allocate_staging(n_records, capacity);
            iso.staged_points = Kokkos::View<uint32_t *, Pinned>("probe_staged_points", n_records);
        }
        iso.staged_cells =
            Kokkos::View<uint32_t **, Kokkos::LayoutRight, Pinned>("probe_staged_crossed", n_records, iso.capacity);
        iso.staged_levels = Kokkos::View<double **, Kokkos::LayoutRight, Pinned>(
            "probe_staged_levels", n_records, size_t(iso.capacity) * iso.levels->size() * (N_DIM + 1));
        iso.staged_count = Kokkos::View<uint32_t *, Pinned>("probe_staged_crossed_count", n_records);
        p.device_reduction = nullptr;
        if (!reduce) return;
        // Probe::reduce's samples: the crossed cells that hold points, each weighing their sum (per cell), or the
        // cut's points with their weights, the first count() of either; averaged, the cells the means hold
        auto r = std::make_shared<Probe::DeviceReduction>();
        std::vector<ProbeTerm> terms;
        std::vector<ProbeOutput> outputs;
        p.reduction_plan(terms, outputs);
        const Samples & S = iso.per_cell ? iso.crossed : iso.points;
        const uint32_t n_local = static_cast<uint32_t>(p.average ? n_owned : S.cells.extent(0));
        r->use_nccl = use_nccl;
        if (p.average) {
            const uint32_t n_cols = static_cast<uint32_t>(p.n_evaluated());
            r->crossed_weights = Kokkos::View<double *>("probe_crossed_weights", n_owned);
            r->crossed_sums = Kokkos::View<double **, Kokkos::LayoutRight>("probe_crossed_sums", n_owned, n_cols);
            r->crossed_points = Kokkos::View<uint32_t *>("probe_crossed_points", n_owned);
            r->mean_weights = Kokkos::View<double *>("probe_mean_cell_weights", n_owned);
            r->mean_quadrature = Kokkos::View<double **, Kokkos::LayoutRight>("probe_mean_quadrature", n_owned, n_cols);
            r->held = Kokkos::View<uint32_t *>("probe_mean_held", n_owned);
            r->sample_of = Kokkos::View<int32_t *>("probe_mean_sample_of", n_owned);
            r->held_cells = Kokkos::View<uint32_t *>("probe_mean_held_cells", n_owned);
            r->held_count = Kokkos::View<uint32_t>("probe_mean_held_count");
            r->held_values = Kokkos::View<double **, Kokkos::LayoutRight>("probe_mean_held_values", n_owned, n_cols);
            r->weights = Kokkos::View<double *>("probe_mean_held_weights", n_owned);
            r->count = r->held_count;
        } else if (iso.per_cell) {
            r->count = iso.levels->count();
            r->weights = Kokkos::View<double *>("probe_reduction_weights", n_local);
            r->points = Kokkos::View<uint32_t *>("probe_reduction_points", n_local);
        } else {
            r->count = iso.cut->total();
            r->weights = iso.cut->weights();
        }
        r->summed = std::any_of(outputs.begin(), outputs.end(), [](const ProbeOutput & o) {
            return o.kind != ProbeOutput::MIN && o.kind != ProbeOutput::MAX;
        });
        r->outputs = to_device(outputs, "probe_reduction_outputs");
        if (r->summed) {
            r->terms = to_device(terms, "probe_reduction_terms");
            r->values = Kokkos::View<double **, Kokkos::LayoutRight>("probe_reduction_values", n_local, terms.size());
            r->sums = ExactSums(static_cast<uint32_t>(terms.size()), n_local, iso.mesh->n_global_cells > 0, use_nccl);
        }
        if (std::any_of(outputs.begin(), outputs.end(), [](const ProbeOutput & o) {
                return o.kind == ProbeOutput::MIN || o.kind == ProbeOutput::MAX;
            })) {
            r->lo = Kokkos::View<double *>("probe_reduction_lo", p.variables.size());
            r->hi = Kokkos::View<double *>("probe_reduction_hi", p.variables.size());
        }
        p.device_reduction = r;
        return;
    }
    // Writes that need only the reductions take them from the device, and the samples' values stay there
    const bool on_device = p.reduces_on_device();
    p.reduced_for_triggers = reduce;
    p.staged_reductions = {};
    if (p.samples_nodes() && !on_device) p.nodes.allocate_staging(n_records, p.nodes.values.extent(0));
    if (p.samples_quadrature() && !on_device) {
        p.quadrature.allocate_staging(n_records, p.motion ? p.motion->capacity : p.quadrature.values.extent(0));
    }
    if (!reduce && !on_device) return;
    // The samples Probe::reduce sums: of point sets and boundaries, the nodes; of curves and regions, the quadrature
    // (moving regions: the cells covered at each write, weighed by their f V, or the cells their averages hold)
    auto r = std::make_shared<Probe::DeviceReduction>();
    std::vector<ProbeTerm> terms;
    std::vector<ProbeOutput> outputs;
    p.reduction_plan(terms, outputs);
    const bool moving = p.motion != nullptr;
    const bool points = !moving && p.quadrature.n_global == 0;
    const Samples & S = points ? p.nodes : p.quadrature;
    const uint32_t n_local = static_cast<uint32_t>(S.cells.extent(0));
    const bool holds = !S.distributed || comm::is_root();  // the geometry
    if (!moving && holds && (points ? p.geometry.nodes.size() : p.geometry.quad_weights.size()) != S.n_global) {
        throw std::logic_error("probe " + p.name + ": samples and geometry differ");
    }
    r->use_nccl = use_nccl;
    // Writes reduced on the device also take the measure, sums[0]
    r->summed = on_device || std::any_of(outputs.begin(), outputs.end(), [](const ProbeOutput & o) {
        return o.kind != ProbeOutput::MIN && o.kind != ProbeOutput::MAX;
    });
    const bool moments = std::any_of(terms.begin(), terms.end(), [](const ProbeTerm & term) { return term.kind == ProbeTerm::MOMENT; });
    int weighted = r->summed && holds && (!points || !p.geometry.node_weights.empty()) ? 1 : 0;
    if (S.distributed && !moving) weighted = comm::allreduce(weighted, comm::Op::MAX);
    if (moving && p.average) {
        const uint32_t n_cols = static_cast<uint32_t>(p.n_evaluated());
        r->mean_weights = Kokkos::View<double *>("probe_mean_cell_weights", n_local);
        r->held = Kokkos::View<uint32_t *>("probe_mean_held", n_local);
        r->sample_of = Kokkos::View<int32_t *>("probe_mean_sample_of", n_local);
        r->held_cells = Kokkos::View<uint32_t *>("probe_mean_held_cells", n_local);
        r->held_count = Kokkos::View<uint32_t>("probe_mean_held_count");
        r->held_values = Kokkos::View<double **, Kokkos::LayoutRight>("probe_mean_held_values", n_local, n_cols);
        r->weights = Kokkos::View<double *>("probe_mean_held_weights", n_local);
        r->count = r->held_count;
    } else if (moving) {
        r->weights = p.motion->weights;
        r->count = p.motion->count;
    } else if (weighted) {
        const std::vector<double> & global = points ? p.geometry.node_weights : p.geometry.quad_weights;
        r->weights = to_device(S.scatter(holds ? global : std::vector<double>{}, 1), "probe_reduction_weights");
    }
    if (moving && moments) throw std::logic_error("probe " + p.name + ": moments of a moving region");
    if (r->summed && moments) {
        std::vector<double> global;
        for (size_t i = 0; holds && i < S.n_global; i++) {
            for (size_t d = 0; d < 3; d++) global.push_back(d < N_DIM ? p.geometry.nodes[i][d] - p.moment_center[d] : 0.0);
        }
        const std::vector<double> local = S.scatter(global, 3);
        r->positions = Kokkos::View<double *[3]>("probe_reduction_positions", n_local);
        const auto h = Kokkos::create_mirror_view(r->positions);
        for (uint32_t i = 0; i < n_local; i++) {
            for (size_t d = 0; d < 3; d++) h(i, d) = local[i * 3 + d];
        }
        Kokkos::deep_copy(r->positions, h);
    }
    r->outputs = to_device(outputs, "probe_reduction_outputs");
    if (r->summed) {
        r->terms = to_device(terms, "probe_reduction_terms");
        r->values = Kokkos::View<double **, Kokkos::LayoutRight>("probe_reduction_values", n_local, terms.size());
        r->sums = ExactSums(static_cast<uint32_t>(terms.size()), n_local, S.distributed, use_nccl);
    }
    const bool extrema = std::any_of(outputs.begin(), outputs.end(), [](const ProbeOutput & o) {
        return o.kind == ProbeOutput::MIN || o.kind == ProbeOutput::MAX;
    });
    if (extrema) {
        r->lo = Kokkos::View<double *>("probe_reduction_lo", p.variables.size());
        r->hi = Kokkos::View<double *>("probe_reduction_hi", p.variables.size());
    }
    if (p.point_value) r->point = Kokkos::View<int64_t *>("probe_reduction_point", p.variables.size());
    if (on_device) {
        p.staged_reductions = Kokkos::View<double **, Kokkos::LayoutRight, Kokkos::SharedHostPinnedSpace>(
            "probe_staged_reductions", n_records, 1 + outputs.size() + r->point.extent(0));
    }
    if (p.average) {
        using Means = Kokkos::View<double **, Kokkos::LayoutRight>;
        const uint32_t n_cols = static_cast<uint32_t>(p.n_evaluated());
        if (p.samples_nodes()) r->mean_nodes = Means("probe_mean_nodes", p.nodes.cells.extent(0), n_cols);
        if (p.samples_quadrature()) r->mean_quadrature = Means("probe_mean_quadrature", p.quadrature.cells.extent(0), n_cols);
    }
    p.device_reduction = r;
}

namespace {

/**
 * @brief accumulate_cells on the device, of a sample (the first count() of covered, with their weights w and either
 *        values q or, if sums is allocated, sums of w q; with points, only those that hold points) into the means per
 *        owned cell of w and of w q, if *sampled: every cell held or covered takes mean += a (x - mean), x zero where
 *        it is not covered, and is held from then on.
 */
void average_cells(const Kokkos::View<const uint32_t *> & covered, const Kokkos::View<const uint32_t> & count,
                   const Kokkos::View<const uint32_t *> & points, const Kokkos::View<const double *> & weights,
                   const Kokkos::View<const rtype **, Kokkos::LayoutRight> & q,
                   const Kokkos::View<const double **, Kokkos::LayoutRight> & sums,
                   const Kokkos::View<int32_t *> & sample_of, const Kokkos::View<uint32_t *> & held,
                   const Kokkos::View<double *> & mean_weights, const Kokkos::View<double **, Kokkos::LayoutRight> & mean,
                   const uint32_t * sampled, const double * a) {
    const uint32_t n = static_cast<uint32_t>(held.extent(0)), n_cols = static_cast<uint32_t>(mean.extent(1));
    const bool summed = sums.is_allocated(), sparse = points.is_allocated();
    gated::parallel_for("probe_mean_cells_clear", n, KOKKOS_LAMBDA(const uint32_t c) { sample_of(c) = -1; });
    gated::parallel_for("probe_mean_cells_covered", n, KOKKOS_LAMBDA(const uint32_t i) {
        if (i < count() && (!sparse || points(i) > 0)) sample_of(covered(i)) = static_cast<int32_t>(i);
    });
    gated::parallel_for("probe_mean_cells", n, KOKKOS_LAMBDA(const uint32_t c) {
        const int32_t s = sample_of(c);
        if (*sampled == 0 || (s < 0 && held(c) == 0)) return;
        const double w = s >= 0 ? weights(s) : 0.0;
        mean_weights(c) += rounded_product(*a, w - mean_weights(c));
        for (uint32_t v = 0; v < n_cols; v++) {
            const double x = s < 0 ? 0.0 : summed ? sums(s, v) : rounded_product(static_cast<double>(q(s, v)), w);
            mean(c, v) += rounded_product(*a, x - mean(c, v));
        }
        held(c) = 1;
    });
}

/**
 * @brief Probe::mean_fields on the device: the cells held (into the first count() of cells), with their mean f V
 *        and mean values mean (f V q) / mean f V (zero where the weight is not positive).
 */
void held_means(const Kokkos::View<const uint32_t *> & held, const Kokkos::View<const double *> & mean_weights,
                const Kokkos::View<const double **, Kokkos::LayoutRight> & mean, const Kokkos::View<uint32_t *> & cells,
                const Kokkos::View<uint32_t> & count, const Kokkos::View<double **, Kokkos::LayoutRight> & values,
                const Kokkos::View<double *> & weights) {
    const uint32_t n = static_cast<uint32_t>(held.extent(0)), n_cols = static_cast<uint32_t>(mean.extent(1));
    gated::parallel_scan("probe_mean_held", n, KOKKOS_LAMBDA(const uint32_t c, uint32_t & k, const bool final) {
        if (final && held(c) != 0) cells(k) = c;
        k += held(c) != 0 ? 1u : 0u;
        if (final && c + 1 == n) count() = k;
    });
    gated::parallel_for("probe_mean_held_values", n, KOKKOS_LAMBDA(const uint32_t i) {
        if (i >= count()) return;
        const uint32_t c = cells(i);
        const double w = mean_weights(c);
        weights(i) = w;
        for (uint32_t v = 0; v < n_cols; v++) values(i, v) = w > 0.0 ? mean(c, v) / w : 0.0;
    });
}

} // namespace

void Probes::reduce_staged(const size_t k, const uint32_t * due, double * out, const uint64_t * seq) const {
    using DeviceMemory = Kokkos::DefaultExecutionSpace::memory_space;
    const Probe & p = *probes[k];
    const Probe::DeviceReduction & r = *p.device_reduction;
    const Probe::Isosurface * const iso = p.isosurface.get();
    const bool points = !p.motion && !iso && p.quadrature.n_global == 0;
    const Samples & S = iso ? (iso->per_cell ? iso->crossed : iso->points) : points ? p.nodes : p.quadrature;
    const uint32_t n_local = static_cast<uint32_t>(r.held.is_allocated() ? r.held.extent(0) : S.cells.extent(0));
    const bool spread = iso ? iso->mesh->n_global_cells > 0 : S.distributed;
    if (iso && iso->per_cell && !p.average) iso->cut->cell_weights(r.weights, r.points);
    // The samples' values, or an averaging probe's means of them (moving regions: of the cells they hold, as
    // Probe::mean_fields gives them)
    const auto q = S.values;
    if (r.held.is_allocated()) {
        held_means(r.held, r.mean_weights, r.mean_quadrature, r.held_cells, r.held_count, r.held_values, r.weights);
    }
    const auto mq = r.held.is_allocated() ? r.held_values : points ? r.mean_nodes : r.mean_quadrature;
    const auto mn = r.mean_nodes;
    const bool averaged = p.average;
    // Moving regions reduce the first count() samples, those of positive weight (Probe::reduce's extrema)
    const auto count = r.count;
    const bool counted = count.is_allocated();
    const auto weights = r.weights;
    // Isosurfaces per cell reduce the crossed cells that hold points; extrema are of the samples of positive weight
    // in moving regions, of every sample in isosurfaces
    const auto present = r.points;
    const bool sparse = present.is_allocated(), positive = p.motion != nullptr || r.held.is_allocated();
    if (r.summed) {
        const auto terms = r.terms;
        const auto positions = r.positions;
        const auto values = r.values;
        const bool weighted = weights.extent(0) > 0, moments = positions.extent(0) > 0;
        const uint32_t n_terms = static_cast<uint32_t>(terms.extent(0));
        gated::parallel_for("probe_reduction_terms", n_local, KOKKOS_LAMBDA(const uint32_t i) {
            if (counted && i >= count()) return;
            if (sparse && present(i) == 0) {
                for (uint32_t t = 0; t < n_terms; t++) values(i, t) = 0.0;
                return;
            }
            double x[3] = {0.0, 0.0, 0.0};
            if (moments) {
                for (int d = 0; d < 3; d++) x[d] = positions(i, d);
            }
            const double w = weighted ? weights(i) : 1.0;
            for (uint32_t t = 0; t < n_terms; t++) {
                values(i, t) = averaged ? probe_term(terms(t), w, &mq(i, 0), x) : probe_term(terms(t), w, &q(i, 0), x);
            }
        });
        if (counted) {
            r.sums.sum(values, count);
        } else {
            r.sums.sum(values);
        }
    }
    const auto lo = r.lo, hi = r.hi;
    if (lo.extent(0) > 0) {
        // Probe::reduce's extrema: over the reduced samples, then the nodes
        const auto nodes = p.nodes.values;
        const uint32_t n_nodes = points || !p.samples_nodes() ? 0 : static_cast<uint32_t>(p.nodes.cells.extent(0));
        for (uint32_t v = 0; v < lo.extent(0); v++) {
            gated::parallel_reduce("probe_reduction_min", n_local + n_nodes, KOKKOS_LAMBDA(const uint32_t i, double & m) {
                if (counted && i < n_local &&
                    (i >= count() || (positive && !(weights(i) > 0.0)) || (sparse && present(i) == 0))) {
                    return;
                }
                const double x = averaged ? (i < n_local ? mq(i, v) : mn(i - n_local, v))
                                          : static_cast<double>(i < n_local ? q(i, v) : nodes(i - n_local, v));
                if (x < m) m = x;
            }, Kokkos::Min<double, DeviceMemory>(Kokkos::View<double, DeviceMemory>(lo.data() + v)));
            gated::parallel_reduce("probe_reduction_max", n_local + n_nodes, KOKKOS_LAMBDA(const uint32_t i, double & m) {
                if (counted && i < n_local &&
                    (i >= count() || (positive && !(weights(i) > 0.0)) || (sparse && present(i) == 0))) {
                    return;
                }
                const double x = averaged ? (i < n_local ? mq(i, v) : mn(i - n_local, v))
                                          : static_cast<double>(i < n_local ? q(i, v) : nodes(i - n_local, v));
                if (x > m) m = x;
            }, Kokkos::Max<double, DeviceMemory>(Kokkos::View<double, DeviceMemory>(hi.data() + v)));
        }
        if (spread) {
            comm::allreduce_device(lo, comm::Op::MIN, r.use_nccl);
            comm::allreduce_device(hi, comm::Op::MAX, r.use_nccl);
        }
    }
    const auto point = r.point;
    if (point.extent(0) > 0) {
        // Its one sample's values, from the rank that holds it
        const auto nodes = p.nodes.values;
        const bool held = p.nodes.cells.extent(0) == 1;
        gated::parallel_for("probe_reduction_point", static_cast<uint32_t>(point.extent(0)), KOKKOS_LAMBDA(const uint32_t v) {
            point(v) = held ? Kokkos::bit_cast<int64_t>(averaged ? mn(0, v) : static_cast<double>(nodes(0, v))) : 0;
        });
        if (p.nodes.distributed) comm::allreduce_device(point, comm::Op::SUM, r.use_nccl);
    }
    const auto outputs = r.outputs;
    const auto sums = r.sums.sums();
    const auto staged = seq ? p.staged_reductions : decltype(p.staged_reductions)();
    gated::parallel_for("probe_reduction_values", 1, KOKKOS_LAMBDA(const int) {
        double * const to = out && *due != 0 ? out : nullptr;
        // The slot: the measure, then the values
        double * const slot = staged.extent(0) > 0 ? &staged((*seq - 1) % staged.extent(0), 0) : nullptr;
        if (slot) slot[0] = sums(0);
        const uint32_t n_outputs = static_cast<uint32_t>(outputs.extent(0));
        for (uint32_t j = 0; j < n_outputs + point.extent(0); j++) {
            const double x = j < n_outputs ? probe_output(outputs(j), sums.data(), lo.data(), hi.data())
                                           : Kokkos::bit_cast<double>(point(j - n_outputs));
            if (to) to[j] = x;
            if (slot) slot[1 + j] = x;
        }
    });
}

Probes::StagedClock Probes::staged_clock(const size_t k) const {
    const Probe & p = *probes[k];
    return {p.interval,       p.time_interval,    p.time_tol(), p.n_written, p.average ? 1u : 0u,
            p.average_weight, p.average_t_last, 0.0,          p.average_samples};
}

void Probes::average_staged(const size_t k, const uint32_t * sampled, const double * a) {
    const Probe & p = *probes[k];
    const Probe::DeviceReduction & r = *p.device_reduction;
    if (p.isosurface) {
        // Each crossed cell's sums over its points (per cell: its one sample, weighing its points' weights)
        const Probe::Isosurface & iso = *p.isosurface;
        if (iso.per_cell) {
            iso.cut->cell_weights(r.crossed_weights, r.crossed_points);
            const auto q = iso.crossed.values;
            const auto w = r.crossed_weights;
            const auto sums = r.crossed_sums;
            const auto count = iso.levels->count();
            const uint32_t n_cols = static_cast<uint32_t>(sums.extent(1));
            gated::parallel_for("probe_crossed_sums", static_cast<uint32_t>(sums.extent(0)), KOKKOS_LAMBDA(const uint32_t i) {
                if (i >= count()) return;
                for (uint32_t v = 0; v < n_cols; v++) sums(i, v) = rounded_product(w(i), static_cast<double>(q(i, v)));
            });
        } else {
            iso.cut->cell_sums(iso.points.values, r.crossed_weights, r.crossed_sums, r.crossed_points);
        }
        average_cells(iso.levels->cells(), iso.levels->count(), r.crossed_points, r.crossed_weights, {}, r.crossed_sums,
                      r.sample_of, r.held, r.mean_weights, r.mean_quadrature, sampled, a);
        return;
    }
    if (r.held.is_allocated()) {
        average_cells(p.motion->covered, p.motion->count, {}, p.motion->weights, p.quadrature.values, {}, r.sample_of,
                      r.held, r.mean_weights, r.mean_quadrature, sampled, a);
        return;
    }
    for (const auto & [S, mean] : {std::pair(&p.nodes, r.mean_nodes), std::pair(&p.quadrature, r.mean_quadrature)}) {
        const auto q = S->values;
        const auto m = mean;
        const uint32_t n_cols = static_cast<uint32_t>(m.extent(1));
        gated::parallel_for("probe_mean", m.extent(0) * n_cols, KOKKOS_LAMBDA(const size_t j) {
            if (*sampled == 0) return;
            const size_t i = j / n_cols, v = j % n_cols;
            m(i, v) += rounded_product(*a, static_cast<double>(q(i, v)) - m(i, v));
        });
    }
}

void Probes::resume_staged(const size_t k) {
    Probe & p = *probes[k];
    if (!p.average || !p.device_reduction || p.device_reduction->means_current) return;
    Probe::DeviceReduction & r = *p.device_reduction;
    using HostRows = Kokkos::View<const double **, Kokkos::LayoutRight, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>;
    const auto copy = [&](const Samples & S, const std::vector<double> & host,
                          const Kokkos::View<double **, Kokkos::LayoutRight> & mean) {
        // Rank 0's means in sample order (zero before the first sample), or each rank's undistributed
        const size_t width = p.n_evaluated();
        const bool holds = !S.distributed || comm::is_root();
        const std::vector<double> local =
            S.scatter(holds && host.empty() ? std::vector<double>(S.n_global * width, 0.0) : host, width);
        Kokkos::deep_copy(mean, HostRows(local.data(), mean.extent(0), mean.extent(1)));
    };
    if (p.samples_nodes()) copy(p.nodes, p.mean_nodes, r.mean_nodes);
    if (r.held.is_allocated()) {
        // Rank 0's means per cell, by global cell, to the ranks owning the cells
        const Mesh & mesh = p.motion ? *p.motion->mesh : *p.isosurface->mesh;
        const bool spread = p.motion ? p.motion->distributed : mesh.n_global_cells > 0;
        const bool holds = !spread || comm::is_root();
        const std::vector<uint64_t> cells = spread ? comm::allgatherv(holds ? p.mean_cells : std::vector<uint64_t>{})
                                                        : p.mean_cells;
        const std::vector<double> weights = spread ? comm::allgatherv(holds ? p.mean_weights : std::vector<double>{})
                                                        : p.mean_weights;
        const std::vector<double> means =
            spread ? comm::allgatherv(holds ? p.mean_quadrature : std::vector<double>{}) : p.mean_quadrature;
        const auto h_held = Kokkos::create_mirror_view(r.held);
        const auto h_weights = Kokkos::create_mirror_view(r.mean_weights);
        const auto h_means = Kokkos::create_mirror_view(r.mean_quadrature);
        const size_t n_cols = h_means.extent(1);
        for (uint32_t c = 0; c < h_held.extent(0); c++) {
            const uint64_t g = mesh.h_global_cell(c);
            const auto at = std::lower_bound(cells.begin(), cells.end(), g);
            const bool held = at != cells.end() && *at == g;
            const size_t i = static_cast<size_t>(at - cells.begin());
            h_held(c) = held ? 1 : 0;
            h_weights(c) = held ? weights[i] : 0.0;
            for (size_t v = 0; v < n_cols; v++) h_means(c, v) = held ? means[i * n_cols + v] : 0.0;
        }
        Kokkos::deep_copy(r.held, h_held);
        Kokkos::deep_copy(r.mean_weights, h_weights);
        Kokkos::deep_copy(r.mean_quadrature, h_means);
    } else if (p.samples_quadrature()) {
        copy(p.quadrature, p.mean_quadrature, r.mean_quadrature);
    }
    r.means_current = true;
}

void Probes::sample_staged_average(const size_t k, const uint64_t step, const rtype t, const uint64_t slot) {
    if (!averages_due(step, t)) return;
    sample_average(*probes[k], t, nullptr, static_cast<int64_t>(slot));
}

std::tuple<bool, bool, bool> Probes::staged_needs(bool wall_state) const {
    bool cell_W = false, transport = false, all_gradients = false;
    for (const auto & p : probes) {
        if (!p->staged) continue;
        cell_W = cell_W || p->sampling == Sampling::POINT || p->gradients;
        transport = transport || p->transport;
        all_gradients = all_gradients || p->diffusive || (wall_state && p->gradients);
    }
    return {cell_W, transport, all_gradients};
}

void Probes::select_staged(const size_t k, const Kokkos::View<const rtype> & time, int64_t * const overflow) const {
    const Probe & p = *probes[k];
    if (p.isosurface) {
        p.isosurface->levels->select(time);
    } else {
        p.select_covered(time);
    }
    const Kokkos::View<const uint32_t> count = p.isosurface ? p.isosurface->levels->count() : p.motion->count;
    const uint32_t capacity = p.isosurface ? p.isosurface->capacity : p.motion->capacity;
    Kokkos::View<const uint32_t> points;
    uint32_t point_capacity = 0;
    if (p.isosurface && p.isosurface->cut) {
        p.isosurface->cut->select();
        points = p.isosurface->cut->total();
        point_capacity = p.isosurface->cut->capacity();
    }
    const bool cut = points.is_allocated();
    gated::parallel_for("probe_staged_capacity", 1, KOKKOS_LAMBDA(const int) {
        *overflow = count() > capacity || (cut && points() > point_capacity) ? 1 : 0;
    });
}

void Probes::evaluate_staged(const size_t k, const ProbeFields & fields, const uint64_t * seq) {
    Probe & p = *probes[k];
    if (p.isosurface && !p.isosurface->per_cell) {
        // The values at the quadrature points cut on the device, and the levels the host cuts them from again
        Samples & q = p.isosurface->points;
        p.sample_cut();
        q.evaluate(p.sampling, p.codes, fields, p.reference, p.gradients);
        q.fill_columns(p.device_columns);
        q.copy_to_staging(seq);
        p.stage_crossed(seq);
        return;
    }
    if (p.isosurface) {
        // Each crossed cell's values, which are those of its samples (per_cell), and its levels
        Samples & c = p.isosurface->crossed;
        c.evaluate(p.sampling, p.codes, fields, p.reference, false);
        c.fill_columns(p.device_columns);
        c.copy_to_staging(seq);
        p.stage_crossed(seq);
        return;
    }
    const bool on_device = p.staged_reductions.is_allocated();
    if (p.samples_nodes()) {
        p.nodes.evaluate(p.sampling, p.codes, fields, p.reference, p.gradients, p.diffusive);
        p.nodes.fill_columns(p.device_columns);
        if (!on_device) p.nodes.copy_to_staging(seq);
    }
    if (p.samples_quadrature()) {
        p.quadrature.evaluate(p.sampling, p.codes, fields, p.reference, p.gradients);
        p.quadrature.fill_columns(p.device_columns);
        if (!on_device) p.quadrature.copy_to_staging(seq);
    }
    if (p.motion) p.stage_covered(seq);
    if (on_device && !p.reduced_for_triggers) reduce_staged(k, nullptr, nullptr, seq);
}

void Probes::write_staged(const size_t k, const uint64_t step, const rtype t, const uint64_t slot) {
    write_probe(*probes[k], step, t, nullptr, false, static_cast<int64_t>(slot));
}

void Probes::write_probe(Probe & p, const uint64_t step, const rtype t, const ProbeFields * fields, const bool force,
                         const int64_t slot) {
    {
        if (!p.due_or_forced(step, t, force)) return;
        // Staged and reduced on the device: the slot's reductions
        const bool reduced = slot >= 0 && p.staged_reductions.is_allocated();
        p.step_last = step;
        if (p.time_interval > 0.0_r) p.n_written = probe_clock::written_after(p.n_written, p.time_interval, p.time_tol(), t);
        // Averages are written once they hold a sample
        if (p.average && p.average_samples == 0) return;
        p.step_last_value = step;
        std::vector<double> & sampled_nodes = p.gathered_nodes;
        std::vector<double> & sampled_quad = p.gathered_quad;
        sampled_nodes.clear();
        sampled_quad.clear();
        if (p.cell_means()) {
            p.mean_fields(sampled_quad);
        } else {
            Kokkos::Timer timer;
            if (p.motion) slot < 0 ? p.move(double(t)) : p.moved(static_cast<uint64_t>(slot));
            if (p.track) p.track_to(double(t));
            if (p.continuous && !p.continuous->zone) {
                p.extract_continuous(*fields);
            } else if (p.isosurface) {
                slot < 0 ? p.extract(double(t)) : p.extracted(static_cast<uint64_t>(slot));
            }
            if (p.solution) m_region_seconds += timer.seconds();
            if (!p.average && !reduced) p.sample(fields, sampled_nodes, sampled_quad, slot);
            if (p.track && !sampled_nodes.empty()) {
                const size_t n_cols = p.n_evaluated();
                for (size_t i = 0; i < p.track->nodes_inside.size(); i++) {
                    if (p.track->nodes_inside[i]) continue;
                    std::fill_n(sampled_nodes.begin() + std::ptrdiff_t(i * n_cols), n_cols,
                                std::numeric_limits<double>::quiet_NaN());
                }
            }
        }
        const std::vector<double> & nodes = p.average ? p.mean_nodes : sampled_nodes;
        const std::vector<double> & quad = p.average && !p.cell_means() ? p.mean_quadrature : sampled_quad;
        // Rank 0 writes; spectra histories are kept like the averages, on every rank that runs alone
        const bool keep = comm::is_root() || !distributed;
        if (keep) {
            p.last_step = step;
            p.last_t = double(t);
            p.last.clear();
            if (reduced) {
                const double * const row = &p.staged_reductions(static_cast<size_t>(slot), 0);
                p.measure = row[0];
                p.last.assign(row + 1, row + p.staged_reductions.extent(1));
            } else {
                if (!p.reductions.empty()) p.reduce(nodes, quad);
                if (p.point_value) {
                    for (size_t v = 0; v < p.variables.size(); v++) p.last.push_back(nodes[v]);
                }
            }
        }
        if (p.spectra && p.spectra->takes(double(t))) {
            const auto reduced_end = p.last.begin() + static_cast<std::ptrdiff_t>(keep ? p.reduction_names().size() : 0);
            if (p.spectra->add(double(t), keep, nodes, p.n_evaluated(), std::vector<double>(p.last.begin(), reduced_end))) {
                p.write_spectra(step, t);
            }
        }
        if (!comm::is_root()) return;
        if (p.continuous && p.continuous->zone) p.average_zone(nodes);
        if (p.write_samples) {
            if (p.format == Format::CSV) {
                std::ostream & out = *p.out;
                const size_t n_cols = p.n_evaluated();
                for (size_t i = 0; i < p.geometry.nodes.size(); i++) {
                    out << step << "," << std::setprecision(std::numeric_limits<double>::max_digits10) << double(t)
                        << "," << i;
                    for (size_t d = 0; d < N_DIM; d++) out << "," << p.geometry.nodes[i][d];
                    if (!p.geometry.node_weights.empty()) {
                        if (!p.geometry.arc_length.empty()) out << "," << p.geometry.arc_length[i];
                        for (size_t d = 0; d < N_DIM && !p.geometry.normals.empty(); d++) out << "," << p.geometry.normals[i][d];
                        out << "," << p.geometry.node_weights[i];
                    }
                    out << std::setprecision(std::numeric_limits<rtype>::max_digits10);
                    for (size_t v = 0; v < p.variables.size(); v++) {
                        out << "," << static_cast<rtype>(nodes[i * n_cols + v]);
                    }
                    out << "\n";
                }
                out.flush();
            } else if (p.format == Format::HDF5) {
                p.write_hdf5(step, t, nodes);
            } else if (p.format == Format::PLANES) {
                p.write_plane(step, t, nodes);
            } else {
                const snapshot_block::Block block =
                    p.snapshot_of(step, t, p.snapshot ? snapshot_block::current_reason(force) : snapshot_block::reason::INTERVAL,
                                  average_interval);
                if (p.format == Format::VTKHDF) {
                    p.write_vtkhdf(block, nodes);
                    if (p.snapshot) {
                        publish_file("the boundary snapshot", p.last_file);
                        p.index_steps.push_back(vtkhdf_series::describe(p.last_file).at(0));
                        vtkhdf_series::write_index(p.file, p.index_steps);
                    }
                } else {
                    p.write_vtp(block, nodes);
                }
                if (p.snapshot && !p.vtkhdf_mesh_written.empty()) {
                    logging::written(step, double(t), "vtkhdf", p.last_file, block.reason, p.file,
                                     {written_file(p.vtkhdf_mesh_written), written_file(p.last_file)});
                } else if (p.snapshot) {
                    logging::written(step, double(t), p.format == Format::VTKHDF ? "vtkhdf" : "vtp", p.last_file,
                                    block.reason, p.file);
                }
            }
        }
        if (!p.reductions.empty() && !p.internal) p.write_reductions(step, t);
    }
}

std::vector<uint64_t> Probes::value_steps() const {
    std::vector<uint64_t> steps;
    for (const auto & pp : probes) {
        const Probe & p = *pp;
        if (p.snapshot) continue;
        steps.insert(steps.end(), p.reduction_names().size() + (p.point_value ? p.variables.size() : 0),
                     p.step_last_value);
    }
    return steps;
}

std::vector<size_t> Probes::value_probes() const {
    std::vector<size_t> from;
    for (size_t k = 0; k < probes.size(); k++) {
        const Probe & p = *probes[k];
        if (p.snapshot) continue;
        from.insert(from.end(), p.reduction_names().size() + (p.point_value ? p.variables.size() : 0), k);
    }
    return from;
}

bool Probes::wrote_values(uint64_t step) const {
    return std::any_of(probes.begin(), probes.end(), [&](const auto & p) {
        return !p->snapshot && p->step_last_value == step;
    });
}

std::vector<Dimension> Probes::value_dimensions() const {
    std::vector<Dimension> dimensions;
    for (const auto & pp : probes) {
        const Probe & p = *pp;
        if (p.snapshot) continue;
        for (const auto & [name, dimension] : p.monitored) dimensions.push_back(dimension);
    }
    return dimensions;
}

std::vector<std::string> Probes::value_names() const {
    std::vector<std::string> names;
    for (const auto & pp : probes) {
        const Probe & p = *pp;
        if (p.snapshot) continue;
        for (const auto & n : p.reduction_names()) names.push_back(p.name + "_" + n);
        if (p.point_value) {
            for (const auto & v : p.variables) names.push_back(p.name + "_" + v);
        }
    }
    return names;
}

std::vector<double> Probes::values() const {
    std::vector<double> values;
    for (const auto & pp : probes) {
        const Probe & p = *pp;
        if (p.snapshot) continue;
        const size_t n = p.reduction_names().size() + (p.point_value ? p.variables.size() : 0);
        if (p.last.size() == n) {
            values.insert(values.end(), p.last.begin(), p.last.end());
        } else {
            values.insert(values.end(), n, std::numeric_limits<double>::quiet_NaN());
        }
    }
    return values;

}

std::vector<std::pair<std::string, std::vector<std::pair<std::string, Dimension>>>> Probes::recorded_columns() const {
    std::vector<std::pair<std::string, std::vector<std::pair<std::string, Dimension>>>> all;
    size_t left = RECORDED;
    for (const auto & p : probes) {
        if (p->snapshot || p->internal || p->monitored.empty() || left == 0) continue;
        const size_t n = std::min(left, p->monitored.size());
        all.emplace_back(p->name, std::vector<std::pair<std::string, Dimension>>(p->monitored.begin(),
                                                                                 p->monitored.begin() + long(n)));
        left -= n;
    }
    return all;
}

std::vector<MonitorValues> Probes::recorded() const {
    std::vector<MonitorValues> all;
    size_t left = RECORDED;
    for (const auto & p : probes) {
        if (p->snapshot || p->internal || p->monitored.empty() || left == 0) continue;
        const size_t n = std::min(left, p->monitored.size());
        left -= n;
        if (p->last.size() != p->monitored.size()) continue;
        MonitorValues m{p->name, p->last_step, p->last_t, {}};
        for (size_t i = 0; i < n; i++) m.values.emplace_back(p->monitored[i].first, p->last[i]);
        all.push_back(std::move(m));
    }
    return all;
}

void Probes::Probe::write_spectra(uint64_t step, rtype t) {
    const std::string report = spectra->write(step, double(t), out_spectra.get(), out_reduction_spectra.get());
    if (!report.empty()) logging::event(step, double(t), "spectra", report);
}

void Probes::finish(uint64_t step, rtype t) {
    for (auto & p : probes) {
        if (p->spectra && p->spectra->unwritten()) p->write_spectra(step, t);
    }
}

std::vector<MonitorValues> Probes::spectra_peaks() const {
    std::vector<MonitorValues> all;
    for (const auto & p : probes) {
        if (p->spectra && !p->spectra->peaks().name.empty()) all.push_back(p->spectra->peaks());
    }
    return all;
}

bool Probes::Probe::samples_nodes() const {
    const bool extrema = std::any_of(reductions.begin(), reductions.end(),
                                     [](Reduction r) { return r == Reduction::MIN || r == Reduction::MAX; });
    return (!from_region || resampled) &&
           (write_samples || extrema || quadrature.n_global == 0 || (spectra && spectra->needs_samples()));
}

bool Probes::Probe::samples_quadrature() const { return !reductions.empty() && (motion || quadrature.n_global > 0); }

bool Probes::Probe::reduces_on_device() const {
    return !reductions.empty() && !write_samples && !average && !spectra && !motion && !isosurface;
}

void Probes::Probe::sample(const ProbeFields * fields, std::vector<double> & node_values,
                           std::vector<double> & quad_values, const int64_t slot) {
    // Collective on every rank (the geometry lives on rank 0 for some shapes)
    const uint64_t s = static_cast<uint64_t>(slot);
    if (samples_nodes()) {
        if (slot < 0) nodes.evaluate(sampling, codes, *fields, reference, gradients, diffusive);
        nodes.gather(node_values, cell_columns, slot < 0 ? nullptr : nodes.staged(s));
    }
    if (samples_quadrature()) {
        if (isosurface && slot >= 0) {
            quad_values = isosurface->gathered;
            return;
        }
        if (slot < 0) quadrature.evaluate(sampling, codes, *fields, reference, gradients);
        quadrature.gather(quad_values, cell_columns, slot < 0 ? nullptr : quadrature.staged(s));
    }
}

namespace {

const std::string AVERAGE_PREFIX = "PROBE_AVERAGE_";

/** @brief West's running mean: mean += a (x - mean), from zero at the first sample. */
void accumulate(std::vector<double> & mean, const std::vector<double> & x, double a) {
    if (mean.empty()) mean.assign(x.size(), 0.0);
    for (size_t i = 0; i < x.size(); i++) mean[i] += rounded_product(a, x[i] - mean[i]);
}

/**
 * @brief accumulate over the union of the cells covered so far and those of a sample (both sorted), each absent
 *        one counting as zero: the means of every cell of the mesh, without the cells never covered; with
 *        n_products, also of the products per cell.
 */
void accumulate_cells(std::vector<uint64_t> & cells, std::vector<double> & mean_weights, std::vector<double> & mean_values,
                      std::vector<double> & mean_products, const std::vector<uint64_t> & x_cells,
                      const std::vector<double> & x_weights, const std::vector<double> & x_values,
                      const std::vector<double> & x_products, size_t n_cols, size_t n_products, double a) {
    std::vector<uint64_t> all;
    std::vector<double> weights, values, products;
    all.reserve(cells.size() + x_cells.size());
    size_t i = 0, j = 0;
    while (i < cells.size() || j < x_cells.size()) {
        const bool old = i < cells.size() && (j == x_cells.size() || cells[i] <= x_cells[j]);
        const bool sampled = j < x_cells.size() && (i == cells.size() || x_cells[j] <= cells[i]);
        all.push_back(old ? cells[i] : x_cells[j]);
        auto mean = [&](double m, double x) { return m + rounded_product(a, x - m); };
        weights.push_back(mean(old ? mean_weights[i] : 0.0, sampled ? x_weights[j] : 0.0));
        for (size_t v = 0; v < n_cols; v++) {
            values.push_back(mean(old ? mean_values[i * n_cols + v] : 0.0, sampled ? x_values[j * n_cols + v] : 0.0));
        }
        for (size_t k = 0; k < n_products; k++) {
            products.push_back(mean(old ? mean_products[i * n_products + k] : 0.0,
                                    sampled ? x_products[j * n_products + k] : 0.0));
        }
        i += old ? 1 : 0;
        j += sampled ? 1 : 0;
    }
    cells = std::move(all);
    mean_weights = std::move(weights);
    mean_values = std::move(values);
    mean_products = std::move(products);
}

} // namespace

bool Probes::averages_due(uint64_t step, rtype t) const {
    return step % average_interval == 0 && t > average_start &&
           std::any_of(probes.begin(), probes.end(), [](const auto & p) { return p->average; });
}

std::tuple<bool, bool, bool> Probes::average_needs(bool wall_state) const {
    bool cell_W = false, transport = false, all_gradients = false;
    for (const auto & p : probes) {
        if (!p->average) continue;
        cell_W = cell_W || p->sampling == Sampling::POINT || p->gradients || p->solution;
        transport = transport || p->transport;
        all_gradients = all_gradients || p->diffusive || (wall_state && p->gradients);
    }
    return {cell_W, transport, all_gradients};
}

void Probes::sample_averages(uint64_t step, rtype t, const ProbeFields & fields) {
    if (!averages_due(step, t)) return;
    for (auto & pp : probes) {
        if (pp->average) sample_average(*pp, t, &fields, -1);
    }
}

void Probes::sample_average(Probe & p, const rtype t, const ProbeFields * fields, const int64_t slot) {
    const double w = static_cast<double>(t) - p.average_t_last;
    if (!(w > 0.0)) return;
    std::vector<double> nodes, quad;
    Kokkos::Timer timer;
    if (p.motion) slot < 0 ? p.move(static_cast<double>(t)) : p.moved(static_cast<uint64_t>(slot));
    if (p.isosurface) slot < 0 ? p.extract(static_cast<double>(t)) : p.extracted(static_cast<uint64_t>(slot));
    if (p.solution) m_region_seconds += timer.seconds();
    p.sample(fields, nodes, quad, slot);
    // The device means took the staged samples themselves
    if (slot < 0 && p.device_reduction) p.device_reduction->means_current = false;
    p.average_weight += w;
    p.average_t_last = static_cast<double>(t);
    p.average_samples++;
    if (distributed && !comm::is_root()) return;
    accumulate(p.mean_nodes, nodes, w / p.average_weight);
    if (p.cell_means()) {
        std::vector<uint64_t> cells;
        std::vector<double> sums, weights;
        p.cell_sums(quad, cells, sums, weights);
        accumulate_cells(p.mean_cells, p.mean_weights, p.mean_quadrature, p.mean_products, cells, weights, sums,
                         p.product_sums(quad, cells), p.n_evaluated(), p.products.size(), w / p.average_weight);
    } else {
        accumulate(p.mean_quadrature, quad, w / p.average_weight);
    }
}

void Probes::start_averages(rtype t) {
    for (auto & p : probes) {
        if (!p->average) continue;
        if (p->device_reduction) p->device_reduction->means_current = false;
        p->average_weight = 0.0;
        p->average_t_last = static_cast<double>(std::max(t, average_start));
        p->average_samples = 0;
        p->mean_nodes.clear();
        p->mean_quadrature.clear();
        p->mean_weights.clear();
        p->mean_cells.clear();
        p->mean_products.clear();
    }
}

void Probes::average_products(const std::string & name, const std::vector<std::vector<std::string>> & products) {
    for (auto & pp : probes) {
        Probe & p = *pp;
        if (p.name != name || p.snapshot) continue;
        if (!p.cell_means()) throw std::runtime_error("probe " + name + " keeps no time averages per cell");
        if (p.average_samples > 0) throw std::logic_error("probe " + name + ": products added after its first sample");
        p.products.clear();
        for (const auto & factors : products) {
            std::vector<uint32_t> columns;
            for (const std::string & f : factors) {
                const auto it = std::find(p.variables.begin(), p.variables.end(), "MEAN_" + f);
                if (it == p.variables.end()) throw std::runtime_error("probe " + name + " does not sample " + f);
                columns.push_back(static_cast<uint32_t>(it - p.variables.begin()));
            }
            p.products.push_back(std::move(columns));
        }
        p.mean_products.clear();
        return;
    }
    throw std::runtime_error("no [[probes]] named " + name);
}

Probes::CellAverages Probes::cell_averages(const std::string & name) const {
    for (const auto & pp : probes) {
        const Probe & p = *pp;
        if (p.name != name || p.snapshot) continue;
        if (!p.cell_means()) throw std::runtime_error("probe " + name + " keeps no time averages per cell");
        CellAverages out;
        out.measure = measure_name(p.geometry);
        out.measure_dimension = geometry_field("AREA", p.geometry).dimension;
        out.n_columns = p.n_evaluated();
        const size_t n_cells = p.n_mean_cells(), n_products = p.products.size();
        out.weights.assign(n_cells, 0.0);
        out.values.assign(n_cells * out.n_columns, 0.0);
        out.products.assign(n_cells * n_products, 0.0);
        for (size_t i = 0; i < p.mean_cells.size(); i++) {
            const size_t c = p.mean_cells[i];
            out.weights[c] = p.mean_weights[i];
            const size_t n = out.n_columns;
            for (size_t v = 0; v < n; v++) out.values[c * n + v] = p.mean_quadrature[i * n + v];
            for (size_t k = 0; k < n_products; k++) out.products[c * n_products + k] = p.mean_products[i * n_products + k];
        }
        return out;
    }
    throw std::runtime_error("no [[probes]] named " + name);
}

void Probes::restore_averages(const RestartData & restart, const std::string & file, rtype t, bool reset) {
    start_averages(t);
    if (reset) return;
    for (auto & pp : probes) {
        Probe & p = *pp;
        if (!p.average) continue;
        const std::string name = AVERAGE_PREFIX + p.name;
        const double * w = restart.attribute(name + "_WEIGHT");
        const double * t_last = restart.attribute(name + "_T_LAST");
        const double * n = restart.attribute(name + "_SAMPLES");
        if (!w || !t_last || !n || !(*w > 0.0)) continue;
        // Every rank reads them (arrays of no values are not written)
        const std::vector<double> * nodes = restart.array(name + "_NODES");
        const std::vector<double> * quad = restart.array(name + "_QUADRATURE");
        const std::vector<double> * weights = restart.array(name + "_WEIGHTS");
        const std::vector<double> * cells = restart.array(name + "_CELLS");
        std::vector<uint64_t> mean_cells;
        bool cells_valid = true;
        for (size_t i = 0; cells && i < cells->size() && cells_valid; i++) {
            const double c = (*cells)[i];
            cells_valid = c >= 0.0 && c < static_cast<double>(p.n_mean_cells()) && c == std::floor(c) &&
                          (mean_cells.empty() || static_cast<uint64_t>(c) > mean_cells.back());
            if (cells_valid) mean_cells.push_back(static_cast<uint64_t>(c));
        }
        const uint64_t n_nodes = p.samples_nodes() ? p.nodes.n_global * p.n_evaluated() : 0;
        const uint64_t n_quad = p.cell_means()           ? mean_cells.size() * p.n_evaluated()
                                : p.samples_quadrature() ? p.quadrature.n_global * p.n_evaluated()
                                                         : 0;
        const uint64_t n_weights = p.cell_means() ? mean_cells.size() : 0;
        if ((nodes ? nodes->size() : 0) != n_nodes || (quad ? quad->size() : 0) != n_quad ||
            (weights ? weights->size() : 0) != n_weights || !cells_valid || (!p.cell_means() && cells)) {
            throw InputError("probes[name = \"" + p.name + "\"]: restart file " + file +
                             " holds the averages of other samples or variables; set statistics.reset = true "
                             "to start them afresh.");
        }
        if (nodes) p.mean_nodes = *nodes;
        if (quad) p.mean_quadrature = *quad;
        if (weights) p.mean_weights = *weights;
        p.mean_cells = std::move(mean_cells);
        p.average_weight = *w;
        p.average_t_last = *t_last;
        p.average_samples = static_cast<uint64_t>(*n);
    }
}

void Probes::restore_spectra(const RestartData & restart, const std::string & file, bool reset) {
    for (auto & p : probes) {
        if (!p->spectra) continue;
        p->spectra->start();
        if (!reset) p->spectra->restore(restart, file, "probes[name = \"" + p->name + "\"].spectra");
    }
}

RestartAttributes Probes::attributes() const {
    RestartAttributes all;
    for (const auto & p : probes) {
        if (!p->spectra) continue;
        for (const auto & a : p->spectra->attributes()) all.push_back(a);
    }
    for (const auto & p : probes) {
        if (!p->average) continue;
        const std::string name = AVERAGE_PREFIX + p->name;
        all.emplace_back(name + "_WEIGHT", p->average_weight);
        all.emplace_back(name + "_T_LAST", p->average_t_last);
        all.emplace_back(name + "_SAMPLES", static_cast<double>(p->average_samples));
    }
    return all;
}

RestartArrays Probes::arrays() const {
    RestartArrays all;
    // Every rank's restart header holds them
    auto add = [&](const std::string & name, const std::vector<double> & values) {
        std::vector<double> all_values = distributed ? comm::allgatherv(comm::is_root() ? values : std::vector<double>{})
                                                     : values;
        if (!all_values.empty()) all.emplace_back(name, std::move(all_values));
    };
    for (const auto & p : probes) {
        if (!p->average) continue;
        add(AVERAGE_PREFIX + p->name + "_NODES", p->mean_nodes);
        add(AVERAGE_PREFIX + p->name + "_QUADRATURE", p->mean_quadrature);
        add(AVERAGE_PREFIX + p->name + "_WEIGHTS", p->mean_weights);
        add(AVERAGE_PREFIX + p->name + "_CELLS", std::vector<double>(p->mean_cells.begin(), p->mean_cells.end()));
    }
    for (const auto & p : probes) {
        if (!p->spectra) continue;
        for (auto && a : p->spectra->arrays(distributed)) all.push_back(std::move(a));
    }
    return all;
}

bool Probes::statistics_due(uint64_t step, rtype t) const {
    return std::any_of(probes.begin(), probes.end(), [&](const auto & p) {
        return !p->snapshot && !p->average && !p->cell_columns.empty() && p->due(step, t);
    });
}

void Probes::Probe::write_plane(const uint64_t step, const rtype t, const std::vector<double> & values) const {
    if (!output_files_enabled()) return;
    inflow_plane::Plane plane;
    plane.step = step;
    plane.time = double(t);
    plane.grid = *geometry.plane;
    plane.fields = variables;
    const size_t n_cols = n_evaluated(), n = geometry.nodes.size();
    plane.values.reserve(n * variables.size());
    for (size_t i = 0; i < n; i++) {
        for (size_t v = 0; v < variables.size(); v++) plane.values.push_back(values[i * n_cols + v]);
    }
    const uint64_t index =
        time_interval > 0.0_r ? static_cast<uint64_t>(std::llround(double(t) / double(time_interval))) : step;
    inflow_plane::write(inflow_plane::file_name(file, index), plane);
}

void Probes::Probe::write_hdf5([[maybe_unused]] uint64_t step, [[maybe_unused]] rtype t,
                               [[maybe_unused]] const std::vector<double> & values) const {
#ifdef Mallard_HAS_HDF5
    const std::lock_guard<std::mutex> lock(h5::mutex());
    h5::Handle h5file(H5Fopen(file.c_str(), H5F_ACC_RDWR, H5P_DEFAULT), H5Fclose, "opening " + file);
    const uint64_t n = geometry.nodes.size();
    const size_t n_cols = n_evaluated();
    auto append = [&](const std::string & dataset, hid_t type, const void * data, uint64_t cols) {
        h5::Handle dset(H5Dopen2(h5file, dataset.c_str(), H5P_DEFAULT), H5Dclose, "opening " + dataset);
        hsize_t dims[2] = {0, 0};
        {
            h5::Handle space(H5Dget_space(dset), H5Sclose, "H5Dget_space");
            H5Sget_simple_extent_dims(space, dims, nullptr);
        }
        const hsize_t row = dims[0];
        dims[0] = row + 1;
        h5::check(H5Dset_extent(dset, dims), "H5Dset_extent");
        h5::Handle space(H5Dget_space(dset), H5Sclose, "H5Dget_space");
        const int rank = cols > 0 ? 2 : 1;
        const hsize_t start[2] = {row, 0}, count[2] = {1, std::max<hsize_t>(cols, 1)};
        h5::check(H5Sselect_hyperslab(space, H5S_SELECT_SET, start, nullptr, count, nullptr), "H5Sselect_hyperslab");
        h5::Handle memory(H5Screate_simple(rank, count, nullptr), H5Sclose, "H5Screate_simple");
        h5::check(H5Dwrite(dset, type, memory, space, H5P_DEFAULT, data), "writing " + dataset);
    };
    const double time = static_cast<double>(t);
    append("step", H5T_NATIVE_UINT64, &step, 0);
    append("time", H5T_NATIVE_DOUBLE, &time, 0);
    std::vector<double> column(n);
    const auto point_variable = [&](const size_t v) { return continuous && continuous->is_point[v]; };
    for (size_t v = 0; v < variables.size(); v++) {
        if (point_variable(v)) continue;
        for (uint64_t i = 0; i < n; i++) column[i] = values[i * n_cols + v];
        append("fields/" + variables[v], H5T_NATIVE_DOUBLE, column.data(), n);
    }
#endif
}

snapshot_block::Block Probes::Probe::snapshot_of(uint64_t step, rtype t, const std::string & reason,
                                                 uint64_t sampled_every) const {
    std::vector<snapshot_block::Field> list;
    bool points = false;
    const double window_start = average_t_last - average_weight;
    for (size_t i = 0; i < variables.size(); i++) {
        const FieldDescription d = field_units::describe(variables[i]);
        list.push_back({variables[i], d.units(), d.long_name, "float64", 0.0, value_kinds[i], {}});
        points = points || value_kinds[i] == snapshot_block::value::POINT_VALUE;
        if (average) {
            snapshot_block::Average & a = list.back().average;
            a.kind = "reynolds";
            a.of = {variables[i].substr(5)};
            a.weighting = "time";
            a.start = window_start;
            a.end = average_t_last;
            a.samples = static_cast<int64_t>(average_samples);
            a.interval = static_cast<int64_t>(sampled_every);
        }
    }
    snapshot_block::Block block = snapshot_block::make(step, double(t), reason,
                                                       format == Format::VTKHDF ? "vtkhdf" : "vtp",
                                                       file_format::PROBE_OUTPUT.version, std::move(list));
    if (points) block.reconstruction = reconstruction;
    if (continuous) block.continuity = continuity::C0;
    if (average) {
        // The probe's own averages, not the [statistics] window
        block.averaged = true;
        block.average_start = window_start;
        block.average_end = average_t_last;
        block.samples = static_cast<int64_t>(average_samples);
    }
    return block;
}

void Probes::Probe::write_vtkhdf([[maybe_unused]] const snapshot_block::Block & block,
                                 [[maybe_unused]] const std::vector<double> & values) {
#ifdef Mallard_HAS_HDF5
    // A boundary snapshot: a file per snapshot, written once, and the series file an index of them
    if (snapshot) {
        const std::filesystem::path series_file(file);
        std::ostringstream piece;
        piece << series_file.stem().string() << "_" << std::setw(6) << std::setfill('0') << block.step << ".vtkhdf";
        last_file = (series_file.parent_path() / piece.str()).string();
    } else {
        last_file = file;
    }
    // A snapshot's files are written under another name, given theirs once complete
    const std::string target = snapshot ? partial_name(last_file) : last_file;
    const std::lock_guard<std::mutex> lock(h5::mutex());
    const uint64_t k = snapshot ? 0 : vtkhdf_steps, n = geometry.nodes.size();
    const size_t n_cols = n_evaluated();
    const PolyLayout layout = poly_layout(geometry);
    const bool grid = layout.grid();  // Lagrange cells: an UnstructuredGrid, its cells at the top
    const std::string data = layout.cell_data ? "CellData" : "PointData";
    const std::vector<GeometryArray> fixed = geometry_arrays(geometry);
    // Extracted at each write: each step's geometry follows the previous ones' in the file
    const bool changing = static_cast<bool>(isosurface) || static_cast<bool>(continuous);
    const char * const kinds[4] = {"Vertices", "Lines", "Polygons", "Strips"};
    const std::string mine = layout.cells == std::string("Verts")   ? "Vertices"
                             : layout.cells == std::string("Lines") ? "Lines"
                                                                    : "Polygons";
    // The fixed geometry, or links to it in the mesh file of a boundary snapshot's series
    const auto write_geometry = [&](hid_t top, const std::string & link) {
        const auto array = [&](hid_t group, const std::string & path, uint64_t rows, int cols, const auto * array_values) {
            const std::string leaf = path.substr(path.rfind('/') + 1);
            if (link.empty()) {
                h5::write_rows(group, leaf.c_str(), rows, cols, 0, rows, array_values, H5P_DEFAULT);
            } else {
                h5::check(H5Lcreate_external(link.c_str(), ("/VTKHDF/" + path).c_str(), group, leaf.c_str(), H5P_DEFAULT,
                                             H5P_DEFAULT),
                          "linking " + path);
            }
        };
        const int64_t n_points = static_cast<int64_t>(layout.n_points());
        h5::write_rows<int64_t>(top, "NumberOfPoints", 1, 1, 0, 1, &n_points, H5P_DEFAULT);
        array(top, "Points", layout.n_points(), 3, layout.xyz.data());
        if (grid) {
            const int64_t counts[2] = {static_cast<int64_t>(layout.types.size()),
                                       static_cast<int64_t>(layout.connectivity.size())};
            h5::write_rows<int64_t>(top, "NumberOfCells", 1, 1, 0, 1, &counts[0], H5P_DEFAULT);
            h5::write_rows<int64_t>(top, "NumberOfConnectivityIds", 1, 1, 0, 1, &counts[1], H5P_DEFAULT);
            array(top, "Offsets", layout.offsets.size(), 1, layout.offsets.data());
            array(top, "Connectivity", layout.connectivity.size(), 1, layout.connectivity.data());
            array(top, "Types", layout.types.size(), 1, layout.types.data());
        }
        for (const char * kind : kinds) {
            if (grid) break;
            h5::Handle group(H5Gopen2(top, kind, H5P_DEFAULT), H5Gclose, kind);
            const std::vector<int64_t> none, zero = {0};
            const auto & o = kind == mine ? layout.offsets : zero;
            const auto & c = kind == mine ? layout.connectivity : none;
            const int64_t counts[2] = {static_cast<int64_t>(o.size() - 1), static_cast<int64_t>(c.size())};
            h5::write_rows<int64_t>(group, "NumberOfCells", 1, 1, 0, 1, &counts[0], H5P_DEFAULT);
            h5::write_rows<int64_t>(group, "NumberOfConnectivityIds", 1, 1, 0, 1, &counts[1], H5P_DEFAULT);
            array(group, std::string(kind) + "/Offsets", o.size(), 1, o.data());
            array(group, std::string(kind) + "/Connectivity", c.size(), 1, c.data());
        }
        h5::Handle samples(H5Gopen2(top, data.c_str(), H5P_DEFAULT), H5Gclose, "opening " + data);
        for (const auto & a : fixed) {
            array(samples, data + "/" + a.name, a.values.size() / static_cast<size_t>(a.components), a.components,
                  a.values.data());
            if (link.empty()) h5::annotate(samples, a.name, geometry_field(a.name, geometry));
        }
        if (link.empty()) h5::annotate(top, "Points", FieldDescription{dim::length, "sample coordinates", "", ""});
    };
    const auto create = [&](const std::string & created_file) {
        make_parent(created_file);
        const std::string & provenance = provenance::json();
        const std::string located = sampling_json();
        h5::Handle fapl(H5Pcreate(H5P_FILE_ACCESS), H5Pclose, "H5Pcreate");
        h5::Handle fcpl(h5::file_creation(fapl, std::max(provenance.size(), located.size())), H5Pclose, "H5Pcreate");
        const hid_t created = H5Fcreate(created_file.c_str(), H5F_ACC_TRUNC, fcpl, fapl);
        if (created < 0) throw std::runtime_error("HDF5: creating " + created_file + " failed.");
        {
            h5::Handle root(H5Gopen2(created, "/", H5P_DEFAULT), H5Gclose, "opening /");
            h5::write_strings_attribute(root, provenance::ATTRIBUTE, {provenance});
            h5::write_strings_attribute(root, snapshot_block::PROBE_SAMPLING_ATTRIBUTE, {located});
            h5::write_int_attribute(root, "version", static_cast<int>(file_format::PROBE_OUTPUT.version));
            if (!block.continuity.empty()) h5::write_strings_attribute(root, continuity::KEY.c_str(), {block.continuity});
        }
        h5::Handle top(H5Gcreate2(created, "VTKHDF", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Gclose, "VTKHDF");
        h5::write_array_attribute(top, "Version", std::vector<int64_t>{2, 0});
        h5::write_string_scalar_attribute(top, "Type", grid ? "UnstructuredGrid" : "PolyData");
        for (const char * group_name : {"Vertices", "Lines", "Polygons", "Strips", "CellData", "PointData", "FieldData"}) {
            if (grid && std::string(group_name).find("Data") == std::string::npos) continue;
            h5::Handle group(H5Gcreate2(top, group_name, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Gclose, group_name);
        }
        return created;
    };
    const auto same_geometry = [&](const std::string & mesh) {
        h5::Handle opened(H5Fopen(mesh.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Fclose, "opening " + mesh);
        h5::Handle top(H5Gopen2(opened, "VTKHDF", H5P_DEFAULT), H5Gclose, "opening VTKHDF");
        if ((h5::read_strings_attribute(top, "Type").at(0) == "UnstructuredGrid") != grid) return false;
        if (grid) {
            return h5::n_rows(top, "Points") == layout.n_points() &&
                   h5::read_rows<double>(top, "Points", 0, layout.n_points(), 3, H5P_DEFAULT) == layout.xyz &&
                   h5::n_rows(top, "Offsets") == layout.offsets.size() &&
                   h5::read_rows<int64_t>(top, "Offsets", 0, layout.offsets.size(), 1, H5P_DEFAULT) == layout.offsets &&
                   h5::n_rows(top, "Connectivity") == layout.connectivity.size() &&
                   h5::read_rows<int64_t>(top, "Connectivity", 0, layout.connectivity.size(), 1, H5P_DEFAULT) ==
                       layout.connectivity &&
                   h5::read_rows<uint8_t>(top, "Types", 0, layout.types.size(), 1, H5P_DEFAULT) == layout.types;
        }
        h5::Handle group(H5Gopen2(top, mine.c_str(), H5P_DEFAULT), H5Gclose, "opening " + mine);
        return h5::n_rows(top, "Points") == layout.n_points() &&
               h5::read_rows<double>(top, "Points", 0, layout.n_points(), 3, H5P_DEFAULT) == layout.xyz &&
               h5::n_rows(group, "Offsets") == layout.offsets.size() &&
               h5::read_rows<int64_t>(group, "Offsets", 0, layout.offsets.size(), 1, H5P_DEFAULT) == layout.offsets &&
               h5::n_rows(group, "Connectivity") == layout.connectivity.size() &&
               h5::read_rows<int64_t>(group, "Connectivity", 0, layout.connectivity.size(), 1, H5P_DEFAULT) ==
                   layout.connectivity;
    };
    // A boundary snapshot's fixed geometry is in its series' mesh file, written once; one of another geometry is kept,
    // and the snapshots that differ from it hold their own
    vtkhdf_mesh_written.clear();
    std::string link;
    if (snapshot && !changing) {
        const std::filesystem::path series_file(file);
        const std::string mesh = (series_file.parent_path() / (series_file.stem().string() + "_mesh.vtkhdf")).string();
        if (!vtkhdf_mesh_checked) {
            vtkhdf_mesh_checked = true;
            if (std::filesystem::exists(mesh)) {
                vtkhdf_mesh_linked = same_geometry(mesh);
            } else {
                {
                    h5::Handle created(create(partial_name(mesh)), H5Fclose, "creating " + mesh);
                    h5::Handle top(H5Gopen2(created, "VTKHDF", H5P_DEFAULT), H5Gclose, "opening VTKHDF");
                    write_geometry(top, "");
                }
                publish_file("the boundary snapshot's mesh file", mesh);
                vtkhdf_mesh_written = mesh;
                vtkhdf_mesh_linked = true;
            }
        }
        if (vtkhdf_mesh_linked) link = std::filesystem::path(mesh).filename().string();
    }
    if (k == 0) {
        h5::Handle created(create(target), H5Fclose, "creating " + target);
        h5::Handle top(H5Gopen2(created, "VTKHDF", H5P_DEFAULT), H5Gclose, "opening VTKHDF");
        if (!changing) write_geometry(top, link);
        h5::Handle steps(H5Gcreate2(top, "Steps", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Gclose, "Steps");
        for (const char * group_name : {"CellDataOffsets", "PointDataOffsets", "FieldDataOffsets"}) {
            h5::Handle group(H5Gcreate2(steps, group_name, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Gclose, group_name);
        }
    }
    h5::Handle h5file(H5Fopen(target.c_str(), H5F_ACC_RDWR, H5P_DEFAULT), H5Fclose, "opening " + target);
    if (k > 0 && !vtkhdf_run_written) {
        // A file continued by another run carries that run's block; each step's snapshot block names its run
        h5::Handle root(H5Gopen2(h5file, "/", H5P_DEFAULT), H5Gclose, "opening /");
        for (const char * attribute : {provenance::ATTRIBUTE, provenance::LEGACY_ATTRIBUTE}) {
            if (H5Aexists(root, attribute) > 0) h5::check(H5Adelete(root, attribute), "H5Adelete");
        }
        h5::write_strings_attribute(root, provenance::ATTRIBUTE, {provenance::json()});
        if (H5Aexists(root, snapshot_block::PROBE_SAMPLING_ATTRIBUTE) > 0) {
            h5::check(H5Adelete(root, snapshot_block::PROBE_SAMPLING_ATTRIBUTE), "H5Adelete");
        }
        h5::write_strings_attribute(root, snapshot_block::PROBE_SAMPLING_ATTRIBUTE, {sampling_json()});
    }
    vtkhdf_run_written = true;
    {
        h5::Handle field_data(H5Gopen2(h5file, "VTKHDF/FieldData", H5P_DEFAULT), H5Gclose, "opening FieldData");
        h5::put_rows(field_data, "TIME", k + 1, 1, k, 1, &block.time, H5P_DEFAULT);
        h5::put_rows(field_data, "STEP", k + 1, 1, k, 1, &block.step, H5P_DEFAULT);
        if (k == 0) {
            h5::annotate(field_data, "TIME", FieldDescription{dim::time, "time", "time", ""});
            h5::annotate(field_data, "STEP", FieldDescription{dim::none, "time step number", "", ""});
        }
        const std::string text = block.json();
        h5::put_string_row(h5file, snapshot_block::DATASET, k + 1, k, true, text,
                           snapshot_block::dataset_width(text.size()), H5P_DEFAULT);
    }
    // The points, and the cells and connectivity ids of each kind, of the steps before this one
    uint64_t points_before = 0;
    std::array<int64_t, 4> cells_before = {0, 0, 0, 0}, ids_before = {0, 0, 0, 0};
    h5::Handle top(H5Gopen2(h5file, "VTKHDF", H5P_DEFAULT), H5Gclose, "opening VTKHDF");
    if (changing) {
        auto sum = [&](hid_t group, const char * dataset) {
            int64_t total = 0;
            if (k > 0) {
                for (const int64_t c : h5::read_rows<int64_t>(group, dataset, 0, k, 1, H5P_DEFAULT)) total += c;
            }
            return total;
        };
        points_before = static_cast<uint64_t>(sum(top, "NumberOfPoints"));
        const int64_t n_points = static_cast<int64_t>(layout.n_points());
        h5::put_rows<int64_t>(top, "NumberOfPoints", k + 1, 1, k, 1, &n_points, H5P_DEFAULT);
        h5::put_rows(top, "Points", points_before + layout.n_points(), 3, points_before, layout.n_points(),
                     layout.xyz.data(), H5P_DEFAULT);
        if (grid) {
            cells_before[0] = sum(top, "NumberOfCells");
            ids_before[0] = sum(top, "NumberOfConnectivityIds");
            const int64_t counts[2] = {static_cast<int64_t>(layout.types.size()),
                                       static_cast<int64_t>(layout.connectivity.size())};
            h5::put_rows<int64_t>(top, "NumberOfCells", k + 1, 1, k, 1, &counts[0], H5P_DEFAULT);
            h5::put_rows<int64_t>(top, "NumberOfConnectivityIds", k + 1, 1, k, 1, &counts[1], H5P_DEFAULT);
            const uint64_t at = static_cast<uint64_t>(cells_before[0]) + k, cells = static_cast<uint64_t>(cells_before[0]);
            const uint64_t ids = static_cast<uint64_t>(ids_before[0]);
            const std::vector<int64_t> & o = layout.offsets, & c = layout.connectivity;
            h5::put_rows(top, "Offsets", at + o.size(), 1, at, o.size(), o.data(), H5P_DEFAULT);
            h5::put_rows(top, "Connectivity", ids + c.size(), 1, ids, c.size(), c.data(), H5P_DEFAULT);
            h5::put_rows(top, "Types", cells + layout.types.size(), 1, cells, layout.types.size(), layout.types.data(),
                         H5P_DEFAULT);
        }
        for (size_t i = 0; i < 4 && !grid; i++) {
            h5::Handle group(H5Gopen2(top, kinds[i], H5P_DEFAULT), H5Gclose, kinds[i]);
            cells_before[i] = sum(group, "NumberOfCells");
            ids_before[i] = sum(group, "NumberOfConnectivityIds");
            const std::vector<int64_t> none, zero = {0};
            const auto & o = kinds[i] == mine ? layout.offsets : zero;
            const auto & c = kinds[i] == mine ? layout.connectivity : none;
            const int64_t counts[2] = {static_cast<int64_t>(o.size() - 1), static_cast<int64_t>(c.size())};
            h5::put_rows<int64_t>(group, "NumberOfCells", k + 1, 1, k, 1, &counts[0], H5P_DEFAULT);
            h5::put_rows<int64_t>(group, "NumberOfConnectivityIds", k + 1, 1, k, 1, &counts[1], H5P_DEFAULT);
            // Each step's offsets have one more row than its cells
            const uint64_t at = static_cast<uint64_t>(cells_before[i]) + k;
            h5::put_rows(group, "Offsets", at + o.size(), 1, at, o.size(), o.data(), H5P_DEFAULT);
            const uint64_t ids = static_cast<uint64_t>(ids_before[i]);
            h5::put_rows(group, "Connectivity", ids + c.size(), 1, ids, c.size(), c.data(), H5P_DEFAULT);
        }
        if (k == 0) h5::annotate(top, "Points", FieldDescription{dim::length, "sample coordinates", "", ""});
    }
    const size_t i_mine = mine == "Vertices" ? 0 : mine == "Lines" ? 1 : 2;
    const uint64_t data_before = !changing          ? k * n
                                 : layout.cell_data ? static_cast<uint64_t>(cells_before[i_mine])
                                                    : points_before;
    h5::Handle samples(H5Gopen2(h5file, ("VTKHDF/" + data).c_str(), H5P_DEFAULT), H5Gclose, "opening " + data);
    if (changing) {
        for (const auto & a : fixed) {
            const uint64_t rows = a.values.size() / static_cast<size_t>(a.components);
            h5::put_rows(samples, a.name.c_str(), data_before + rows, a.components, data_before, rows, a.values.data(),
                         H5P_DEFAULT);
            if (k == 0) h5::annotate(samples, a.name, geometry_field(a.name, geometry));
        }
    }
    std::vector<double> column(n);
    const auto point_variable = [&](const size_t v) { return continuous && continuous->is_point[v]; };
    for (size_t v = 0; v < variables.size(); v++) {
        if (point_variable(v)) continue;
        for (uint64_t i = 0; i < n; i++) column[i] = values[i * n_cols + v];
        h5::put_rows(samples, variables[v].c_str(), data_before + n, 1, data_before, n, column.data(), H5P_DEFAULT);
        if (k == 0) {
            h5::annotate(samples, variables[v], field_units::describe(variables[v]));
            h5::cell_methods(samples, variables[v], snapshot_block::cell_methods(field_of(v)));
        }
    }
    const std::vector<GeometryArray> point_arrays = continuous ? continuous_point_arrays() : std::vector<GeometryArray>{};
    if (!point_arrays.empty()) {
        h5::Handle points(H5Gopen2(h5file, "VTKHDF/PointData", H5P_DEFAULT), H5Gclose, "opening PointData");
        for (const auto & a : point_arrays) {
            const uint64_t rows = a.values.size() / static_cast<size_t>(a.components);
            h5::put_rows(points, a.name.c_str(), points_before + rows, a.components, points_before, rows,
                         a.values.data(), H5P_DEFAULT);
            if (k == 0) {
                h5::annotate(points, a.name, a.name == "NORMAL" ? geometry_field(a.name, geometry)
                                                                : field_units::describe(a.name));
            }
        }
    }
    // A geometry the same at every snapshot keeps its offsets 0
    h5::Handle steps(H5Gopen2(h5file, "VTKHDF/Steps", H5P_DEFAULT), H5Gclose, "opening Steps");
    h5::set_attribute<int64_t>(steps, "NSteps", static_cast<int64_t>(k + 1));
    const double time = block.time;
    const int64_t zeros[4] = {0, 0, 0, 0}, one = 1, offset = static_cast<int64_t>(data_before);
    const int64_t part = changing ? static_cast<int64_t>(k) : 0, point_offset = static_cast<int64_t>(points_before);
    {
        h5::Handle field_offsets(H5Gopen2(steps, "FieldDataOffsets", H5P_DEFAULT), H5Gclose, "opening FieldDataOffsets");
        const int64_t field_offset = static_cast<int64_t>(k);
        for (const char * entry : {"TIME", "STEP"}) h5::put_rows(field_offsets, entry, k + 1, 1, k, 1, &field_offset, H5P_DEFAULT);
    }
    h5::put_rows(steps, "Values", k + 1, 1, k, 1, &time, H5P_DEFAULT);
    if (k == 0) h5::annotate(steps, "Values", FieldDescription{dim::time, "time", "time", ""});
    h5::put_rows(steps, "PartOffsets", k + 1, 1, k, 1, &part, H5P_DEFAULT);
    h5::put_rows(steps, "NumberOfParts", k + 1, 1, k, 1, &one, H5P_DEFAULT);
    h5::put_rows(steps, "PointOffsets", k + 1, 1, k, 1, &point_offset, H5P_DEFAULT);
    const int kinds_written = grid ? 1 : 4;
    h5::put_rows(steps, "CellOffsets", k + 1, kinds_written, k, 1, cells_before.data(), H5P_DEFAULT);
    h5::put_rows(steps, "ConnectivityIdOffsets", k + 1, kinds_written, k, 1, ids_before.data(), H5P_DEFAULT);
    h5::Handle data_offsets(H5Gopen2(steps, (data + "Offsets").c_str(), H5P_DEFAULT), H5Gclose,
                            "opening " + data + "Offsets");
    for (size_t v = 0; v < variables.size(); v++) {
        if (!point_variable(v)) h5::put_rows(data_offsets, variables[v].c_str(), k + 1, 1, k, 1, &offset, H5P_DEFAULT);
    }
    if (!point_arrays.empty()) {
        h5::Handle point_offsets(H5Gopen2(steps, "PointDataOffsets", H5P_DEFAULT), H5Gclose, "opening PointDataOffsets");
        for (const auto & a : point_arrays) {
            h5::put_rows(point_offsets, a.name.c_str(), k + 1, 1, k, 1, &point_offset, H5P_DEFAULT);
        }
    }
    for (const auto & a : fixed) {
        h5::put_rows(data_offsets, a.name.c_str(), k + 1, 1, k, 1, changing ? &offset : zeros, H5P_DEFAULT);
    }
    vtkhdf_steps = k + 1;
#endif
}

void Probes::Probe::weld_zone() {
    probe::Geometry & g = geometry;
    Continuous & k = *continuous;
    if (!g.segments.empty()) {
        std::map<uint64_t, uint32_t> index;
        g.vertices.clear();
        g.polygon_offsets = {0};
        g.polygon_vertices.clear();
        for (size_t i = 0; i < g.segments.size(); i++) {
            const auto [it, added] = index.try_emplace(g.segment_nodes[i], static_cast<uint32_t>(g.vertices.size()));
            if (added) g.vertices.push_back(g.segments[i]);
            g.polygon_vertices.push_back(it->second);
            if (i % 2 == 1) g.polygon_offsets.push_back(g.polygon_vertices.size());
        }
    }
    // Each vertex's normal: the sum of its faces' area vectors, normalized
    k.point_normals.assign(3 * g.vertices.size(), 0.0);
    for (size_t s = 0; s + 1 < g.polygon_offsets.size(); s++) {
        for (uint64_t v = g.polygon_offsets[s]; v < g.polygon_offsets[s + 1]; v++) {
            for (size_t d = 0; d < N_DIM; d++) k.point_normals[3 * g.polygon_vertices[v] + d] += g.normals[s][d] * g.node_weights[s];
        }
    }
    for (size_t v = 0; v < g.vertices.size(); v++) {
        double * n = &k.point_normals[3 * v];
        const double norm = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        if (norm > 0.0) {
            for (size_t d = 0; d < 3; d++) n[d] /= norm;
        }
    }
    g.normals.clear();
}

void Probes::Probe::average_zone(const std::vector<double> & values) {
    const probe::Geometry & g = geometry;
    Continuous & k = *continuous;
    const size_t m = k.point_variables.size(), n_cols = n_evaluated();
    std::vector<uint32_t> count(g.vertices.size(), 0);
    k.point_values.assign(g.vertices.size() * m, 0.0);
    for (size_t s = 0; s + 1 < g.polygon_offsets.size(); s++) {
        for (uint64_t i = g.polygon_offsets[s]; i < g.polygon_offsets[s + 1]; i++) {
            const uint32_t v = g.polygon_vertices[i];
            count[v]++;
            for (size_t j = 0; j < m; j++) k.point_values[v * m + j] += values[s * n_cols + k.point_variables[j]];
        }
    }
    for (size_t v = 0; v < count.size(); v++) {
        for (size_t j = 0; j < m && count[v] > 0; j++) k.point_values[v * m + j] /= static_cast<double>(count[v]);
    }
}

std::vector<probe::GeometryArray> Probes::Probe::continuous_point_arrays() const {
    const Continuous & k = *continuous;
    const size_t m = k.point_variables.size(), n = m > 0 ? k.point_values.size() / m : 0;
    std::vector<GeometryArray> arrays;
    for (size_t j = 0; j < m; j++) {
        GeometryArray & a = arrays.emplace_back(GeometryArray{variables[k.point_variables[j]], 1, std::vector<double>(n)});
        for (size_t i = 0; i < n; i++) a.values[i] = k.point_values[i * m + j];
    }
    arrays.push_back({"NORMAL", 3, k.point_normals});
    return arrays;
}

void Probes::Probe::write_vtp(const snapshot_block::Block & block, const std::vector<double> & values) {
    const std::filesystem::path pvd(file);
    std::ostringstream piece;
    piece << pvd.stem().string() << "_" << std::setw(6) << std::setfill('0') << block.step
          << (geometry.lagrange ? ".vtu" : ".vtp");
    last_file = (pvd.parent_path() / piece.str()).string();
    if (continuous) {
        std::vector<std::string> cell_variables = variables;
        for (const uint32_t v : continuous->point_variables) cell_variables[v].clear();
        write_vtp_file(last_file, block, sampling_json(), geometry, cell_variables, values, n_evaluated(),
                       continuous_point_arrays());
    } else {
        write_vtp_file(last_file, block, sampling_json(), geometry, variables, values, n_evaluated());
    }
    series.push_back({block.time, block.step, piece.str()});
    write_pvd_file(file, series);
}

namespace {

/** @brief The cells c with w = f(c) V(c) > 0, in order, into the first count() of cells, with w into weights. */
void covered_cells(const Kokkos::View<const double *> & f, const Kokkos::View<const double *> & volumes,
                   const Kokkos::View<uint32_t *> & cells, const Kokkos::View<double *> & weights,
                   const Kokkos::View<uint32_t> & count) {
    const uint32_t n = static_cast<uint32_t>(volumes.extent(0));
    gated::parallel_scan("probe_covered_cells", n, KOKKOS_LAMBDA(const uint32_t c, uint32_t & k, const bool final) {
        const double w = f(c) * volumes(c);
        const bool covered = w > 0.0;
        if (final && covered) {
            cells(k) = c;
            weights(k) = w;
        }
        k += covered ? 1 : 0;
        if (final && c + 1 == n) count() = k;
    });
}

using PinnedCells = Kokkos::View<uint32_t **, Kokkos::LayoutRight, Kokkos::SharedHostPinnedSpace>;
using PinnedWeights = Kokkos::View<double **, Kokkos::LayoutRight, Kokkos::SharedHostPinnedSpace>;

/** @brief The first count() of cells and weights (at most the staging's), and count(), into record slot
 *         (*seq - 1) % n_records. */
void stage_cells(const Kokkos::View<const uint32_t *> & cells, const Kokkos::View<const double *> & weights,
                 const Kokkos::View<const uint32_t> & count, const PinnedCells & st_cells,
                 const PinnedWeights & st_weights, const Kokkos::View<uint32_t *, Kokkos::SharedHostPinnedSpace> & st_count,
                 const uint64_t * seq) {
    const uint64_t n_records = st_count.extent(0);
    gated::parallel_for("probe_staged_covered", st_cells.extent(1), KOKKOS_LAMBDA(const uint32_t i) {
        const uint64_t slot = (*seq - 1) % n_records;
        if (i == 0) st_count(slot) = count();
        if (i >= count()) return;
        st_cells(slot, i) = cells(i);
        st_weights(slot, i) = weights(i);
    });
}

} // namespace

void Probes::Probe::select_covered(const Kokkos::View<const rtype> & time) const {
    motion->fractions->update(time);
    covered_cells(motion->fractions->fractions(), motion->volumes, motion->covered, motion->weights, motion->count);
}

uint32_t Probes::Probe::cover(const double t) const {
    motion->fractions->update(t);
    covered_cells(motion->fractions->fractions(), motion->volumes, motion->covered, motion->weights, motion->count);
    uint32_t n = 0;
    Kokkos::deep_copy(Kokkos::View<uint32_t, Kokkos::HostSpace>(&n), motion->count);
    return n;
}

void Probes::Probe::move(const double t) {
    const uint32_t n = cover(t);
    const auto rows = Kokkos::make_pair(uint32_t(0), n);
    const auto h_cells = Kokkos::subview(motion->h_covered, rows);
    const auto h_weights = Kokkos::subview(motion->h_weights, rows);
    copy_to_pinned(motion->pinned, h_cells, Kokkos::subview(motion->covered, rows));
    copy_to_pinned(motion->pinned, h_weights, Kokkos::subview(motion->weights, rows));
    Kokkos::fence("probe_motion_cells");
    order_covered(n, h_cells.data(), h_weights.data());
}

void Probes::Probe::moved(const uint64_t slot) {
    const Motion & m = *motion;
    order_covered(m.staged_count(slot), m.staged_cells.data() + slot * m.staged_cells.extent(1),
                  m.staged_weights.data() + slot * m.staged_weights.extent(1));
}

void Probes::Probe::stage_covered(const uint64_t * seq) const {
    const Motion & m = *motion;
    stage_cells(m.covered, m.weights, m.count, m.staged_cells, m.staged_weights, m.staged_count, seq);
}

void Probes::Probe::order_covered(const uint32_t n, const uint32_t * cells, const double * weights) {
    quadrature.host_cells.assign(cells, cells + n);
    std::vector<double> local;  // global cell, f V
    local.reserve(2 * size_t(n));
    for (uint32_t i = 0; i < n; i++) {
        local.push_back(double(motion->mesh->h_global_cell(cells[i])));
        local.push_back(weights[i]);
    }
    const std::vector<double> all = motion->distributed ? comm::gatherv(local) : local;
    quadrature.n_global = motion->distributed ? comm::allreduce(uint64_t(n), comm::Op::SUM) : n;
    geometry.quad_weights.clear();
    motion->cells.clear();
    quadrature.gathered_row.clear();
    if (motion->distributed && !comm::is_root()) return;
    std::vector<uint64_t> order(all.size() / 2);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(),
              [&all](const uint64_t a, const uint64_t b) { return all[2 * a] < all[2 * b]; });
    for (const uint64_t i : order) {
        motion->cells.push_back(static_cast<uint64_t>(all[2 * i]));
        geometry.quad_weights.push_back(all[2 * i + 1]);
    }
    quadrature.gathered_row = std::move(order);
}

std::vector<double> Probes::project(const Mesh & mesh, const NodeProjection & projection,
                                    const std::vector<uint32_t> & cells, const Kokkos::View<uint32_t *> & slots,
                                    const std::vector<std::array<double, 3>> & points,
                                    const Kokkos::View<int32_t *> & codes, const bool gradients,
                                    const ProbeFields & fields, const ProbeReference & reference) {
    // Point samples a chunk at a time, in passes of columns the projection has room for
    constexpr size_t CHUNK = size_t(1) << 22;
    const uint32_t n_cols = static_cast<uint32_t>(codes.extent(0));
    Kokkos::View<double **, Kokkos::LayoutRight> averages("probe_c0_values", projection.n_groups(), n_cols);
    const uint32_t block = projection.columns_per_pass(n_cols);
    for (uint32_t j0 = 0; j0 < n_cols; j0 += block) {
        projection.begin(std::min(block, n_cols - j0));
        for (size_t first = 0; first < cells.size(); first += CHUNK) {
            probe::CellPoints set;
            for (size_t s = first; s < std::min(cells.size(), first + CHUNK); s++) {
                probe::Point x{};
                for (size_t d = 0; d < N_DIM; d++) x[d] = points[s][d];
                set.cells.push_back(cells[s]);
                set.points.push_back(x);
            }
            Samples samples;
            samples.polynomial_gradients = gradients;
            samples.in_cells(mesh, set, {}, n_cols);
            samples.evaluate(Sampling::POINT, codes, fields, reference, false, false);
            projection.pack(samples.values, slots, static_cast<uint32_t>(first), j0);
        }
        projection.average(averages, j0);
    }
    const auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), averages);
    return {h.data(), h.data() + h.size()};
}

void Probes::init_nodes(NodeValues & nodes, const Mesh & mesh, const std::vector<std::string> & species_names) {
    node_output = std::make_shared<NodeOutput>();
    NodeOutput & o = *node_output;
    o.nodes = &nodes;
    o.mesh = &mesh;
    o.species_names = species_names;
    nodes = NodeValues{};
    nodes.point_field = [species_names](const std::string & name) {
        if (code::point_code(name) >= 0) return true;
        try {
            return variable_code(name, species_names, "") < CellSampler::FIRST_PARTIAL_DENSITY;
        } catch (const InputError &) {
            return false;
        }
    };
    nodes.values = [&o](const std::string & name) {
        const size_t f = static_cast<size_t>(std::ranges::find(o.names, name) - o.names.begin());
        if (f == o.names.size()) throw std::logic_error("C0 projection: " + name + " was not requested");
        return static_cast<const rtype *>(o.values.data() + f * o.mesh->n_nodes);
    };
}

void Probes::setup_nodes() {
    NodeOutput & o = *node_output;
    if (o.projection || o.nodes->requested.empty()) return;
    const Mesh & mesh = *o.mesh;
    o.names = o.nodes->requested;
    std::vector<int32_t> codes;
    for (const std::string & name : o.names) {
        const int32_t pc = code::point_code(name);
        codes.push_back(pc >= 0 ? pc : variable_code(name, o.species_names, "write_data.fields"));
    }
    const bool gradients = std::ranges::any_of(codes, [](int32_t c) {
        return c >= code::POINT_DERIVED && c < code::POINT_DERIVED + code::MACH;
    });
    o.codes = to_device(codes, "c0_node_codes");
    std::vector<uint32_t> owned(mesh.n_owned()), node_group(mesh.n_nodes, UINT32_MAX);
    std::iota(owned.begin(), owned.end(), 0u);
    const bool species = std::ranges::any_of(codes, mass_fraction);
    point_species_wanted = point_species_wanted || species;
    o.projection = build_projection(
        mesh, distribution_c0, nccl_c0, 1, false, owned, true, static_cast<uint32_t>(codes.size()), gradients,
        species ? static_cast<uint32_t>(o.species_names.size()) : 0,
        [&](uint32_t, const node_projection::LagrangeSlots & cs, const std::vector<int64_t> & group) {
            for (size_t i = 0; i < cs.keys.size(); i++) node_group[cs.local[i][0]] = static_cast<uint32_t>(group[i]);
        });
    o.node_group = to_device(node_group, "c0_node_group");
    o.values = Kokkos::View<rtype *, Kokkos::SharedHostPinnedSpace>("c0_node_values", codes.size() * mesh.n_nodes);
}

void Probes::update_nodes(const ProbeFields & fields) {
    setup_nodes();
    NodeOutput & o = *node_output;
    o.projection->update(o.codes, fields, ProbeReference{});
    const auto group = o.node_group;
    const auto averages = o.projection->averages;
    const auto out = o.values;
    const uint32_t n_fields = static_cast<uint32_t>(o.codes.extent(0)), n_nodes = o.mesh->n_nodes;
    gated::parallel_for("c0_node_values", n_nodes, KOKKOS_LAMBDA(const uint32_t node) {
        const uint32_t g = group(node);
        for (uint32_t f = 0; f < n_fields; f++) out(size_t(f) * n_nodes + node) = g == UINT32_MAX ? rtype(0) : static_cast<rtype>(averages(g, f));
    });
}

void Probes::Probe::extract_continuous(const ProbeFields & fields) {
    Continuous & k = *continuous;
    const Mesh & mesh = *k.mesh;
    if (!k.layout) k.layout = std::make_shared<node_projection::Layout>(mesh, k.degree, fields.distribution, fields.nccl);
    const node_projection::Layout & layout = *k.layout;
    const uint32_t n_cols = static_cast<uint32_t>(k.codes.extent(0));
    node_projection::Field field;
    field.q = layout.q;
    field.m = n_cols - 1;
    field.plane = k.plane;
    field.x0 = k.x;
    field.n = k.n;
    field.value = k.value;
    if (k.surface) {
        field.analytic = [view = k.surface->host(k.surface->filled()[k.carrier])](const std::array<double, 3> & x) {
            return view.distance(x.data());
        };
    }
    field.first = layout.first;
    field.anchor_row = layout.anchor_row;
    field.rows = project(mesh, *layout.projection, layout.sample_cells, layout.sample_slots, layout.sample_points,
                         k.codes, k.gradients, fields, reference);
    if (field.q > 1) {
        const node_projection::EdgeSamples edges = node_projection::edges(mesh, layout, field);
        const std::vector<double> rows = project(mesh, *edges.projection, edges.cells, edges.slots, edges.points,
                                                 k.codes, k.gradients, fields, reference);
        field.rows.insert(field.rows.end(), rows.begin(), rows.end());
    }
    node_projection::Cut cut = node_projection::cut(mesh, field);
    if (k.bounded) cut = node_projection::clip(cut, field.m, k.lo, k.hi);
    select_snapshot_elements(*this, mesh, cut.elements, N_DIM - 1, k.summary, static_cast<uint32_t>(codes.extent(0)),
                             &cut.vertex_values);
}

void Probes::Probe::track_to(const double t) {
    const Track & k = *track;
    const probe::Transform M = geometry.placement->motion(t);
    const auto move = [&](const std::vector<probe::Point> & from, std::vector<probe::Point> & to, const bool vector) {
        to.resize(from.size());
        for (size_t i = 0; i < from.size(); i++) {
            probe::Vec3 x = {0.0, 0.0, 0.0};
            for (size_t d = 0; d < N_DIM; d++) x[d] = from[i][d];
            const probe::Vec3 y = vector ? M.vector(x) : M.point(x);
            for (size_t d = 0; d < N_DIM; d++) to[i][d] = y[d];
        }
    };
    move(k.start.nodes, geometry.nodes, false);
    move(k.start.normals, geometry.normals, true);
    move(k.start.quad_points, geometry.quad_points, false);
    move(k.start.quad_normals, geometry.quad_normals, true);
    nodes.locate(*k.mesh, geometry.nodes, k.n_evaluated, geometry.normals, k.locator.get(), &track->nodes_inside);
    if (k.quadrature) {
        quadrature.locate(*k.mesh, geometry.quad_points, k.n_evaluated, geometry.quad_normals, k.locator.get(),
                          &track->quadrature_inside);
    }
}

void Probes::Probe::extract(const double t) {
    const Isosurface & iso = *isosurface;
    region::Elements e = iso.levels ? iso.extraction->elements(iso.levels->update(t))
                                    : region::elements(*iso.mesh, iso.region->at(t));
    if (snapshot) {
        select_snapshot_elements(*this, *iso.mesh, e, iso.region->dimension(), iso.region->summary(), iso.n_evaluated);
        return;
    }
    select_elements(*this, *iso.mesh, std::move(e), iso.region->dimension(), iso.region->summary(), iso.n_evaluated,
                    iso.per_cell);
}

namespace {

/** @brief The first count() of crossed cells (at most the staging's), their levels and count(), into record slot
 *         (*seq - 1) % n_records. */
void stage_levels(const region::CrossedLevels & levels, const PinnedCells & st_cells, const PinnedWeights & st_levels,
                  const Kokkos::View<uint32_t *, Kokkos::SharedHostPinnedSpace> & st_count, const uint64_t * seq) {
    const Kokkos::View<const uint32_t *> cells = levels.cells();
    const Kokkos::View<const uint32_t> count = levels.count();
    const auto values = levels.values();
    const uint64_t n_records = st_count.extent(0);
    const uint32_t n_k = levels.size();
    gated::parallel_for("probe_staged_crossed", st_cells.extent(1), KOKKOS_LAMBDA(const uint32_t i) {
        const uint64_t slot = (*seq - 1) % n_records;
        if (i == 0) st_count(slot) = count();
        if (i >= count()) return;
        st_cells(slot, i) = cells(i);
        for (uint32_t k = 0; k < n_k; k++) {
            for (uint32_t d = 0; d <= N_DIM; d++) st_levels(slot, (size_t(i) * n_k + k) * (N_DIM + 1) + d) = values(i, k, d);
        }
    });
}

/** @brief The total of a cut's points into record slot (*seq - 1) % n_records. */
void stage_total(const Kokkos::View<const uint32_t> & total, const Kokkos::View<uint32_t *, Kokkos::SharedHostPinnedSpace> & st,
                 const uint64_t * seq) {
    const uint64_t n_records = st.extent(0);
    gated::parallel_for("probe_staged_points", 1, KOKKOS_LAMBDA(const int) { st((*seq - 1) % n_records) = total(); });
}

/** @brief As Samples::in_cells and set_normals: each point's offset from its cell's centroid, and its normal. */
void cut_samples(const region::LevelCut & cut, const Kokkos::View<const rtype *[N_DIM]> & centroids,
                 const Kokkos::View<rtype *[N_DIM]> & offsets, const Kokkos::View<rtype *[N_DIM]> & normals) {
    const auto cells = cut.cells();
    const auto points = cut.points();
    const auto n = cut.normals();
    const auto total = cut.total();
    gated::parallel_for("probe_cut_samples", cut.capacity(), KOKKOS_LAMBDA(const uint32_t s) {
        if (s >= total()) return;
        for (int d = 0; d < N_DIM; d++) {
            offsets(s, d) = static_cast<rtype>(points(s, d) - static_cast<double>(centroids(cells(s), d)));
            normals(s, d) = static_cast<rtype>(n(s, d));
        }
    });
}

} // namespace

void Probes::Probe::stage_crossed(const uint64_t * seq) const {
    const Isosurface & iso = *isosurface;
    stage_levels(*iso.levels, iso.staged_cells, iso.staged_levels, iso.staged_count, seq);
    if (!iso.per_cell) stage_total(iso.cut->total(), iso.staged_points, seq);
}

void Probes::Probe::sample_cut() const {
    const Isosurface & iso = *isosurface;
    cut_samples(*iso.cut, iso.mesh->cell_coords, iso.points.inside_offsets, iso.points.normals);
}

void Probes::Probe::extracted(const uint64_t slot) {
    Isosurface & iso = *isosurface;
    const uint32_t n = iso.staged_count(slot);
    region::Levels levels;
    const uint32_t * const cells = iso.staged_cells.data() + slot * iso.staged_cells.extent(1);
    levels.cells.assign(cells, cells + n);
    levels.values = Kokkos::View<const double **[N_DIM + 1], Kokkos::LayoutRight, Kokkos::HostSpace>(
        iso.staged_levels.data() + slot * iso.staged_levels.extent(1), n, iso.levels->size());
    // The host's samples of these levels, without their device views, taking the staged values: per cell, of
    // their cells; else the device's of its own cut of the levels, point by point in the same order
    std::vector<probe::Point> normals;
    const bool per_cell = iso.per_cell;
    const probe::CellPoints set = element_samples(*this, *iso.mesh, iso.extraction->elements(levels), per_cell, normals);
    if (!per_cell && set.cells.size() != iso.staged_points(slot)) {
        throw std::logic_error("probe " + name + ": the device cut the isosurface differently from the host");
    }
    quadrature.distributed = iso.mesh->n_global_cells > 0;
    quadrature.n_global = set.n_global;
    quadrature.gathered_row = set.gathered_row;
    const size_t n_vars = n_evaluated();
    const rtype * const rows = per_cell ? iso.crossed.staged(slot) : iso.points.staged(slot);
    std::vector<double> local(set.cells.size() * n_vars);
    for (size_t i = 0; i < set.cells.size(); i++) {
        const size_t row = per_cell ? static_cast<size_t>(std::lower_bound(levels.cells.begin(), levels.cells.end(),
                                                                           set.cells[i]) - levels.cells.begin())
                                    : i;
        for (size_t v = 0; v < n_vars; v++) local[i * n_vars + v] = static_cast<double>(rows[row * n_vars + v]);
    }
    const std::vector<double> all = quadrature.distributed ? comm::gatherv(local) : local;
    iso.gathered.clear();
    if (quadrature.distributed && !comm::is_root()) return;
    iso.gathered.resize(quadrature.n_global * n_vars);
    for (uint64_t q = 0; q < quadrature.n_global; q++) {
        for (size_t v = 0; v < n_vars; v++) iso.gathered[q * n_vars + v] = all[quadrature.gathered_row[q] * n_vars + v];
    }
}

void Probes::Probe::cell_sums(const std::vector<double> & quad, std::vector<uint64_t> & cells,
                              std::vector<double> & sums, std::vector<double> & weights) const {
    const size_t n_cols = n_evaluated();
    const size_t n_q = quad.empty() ? 0 : geometry.quad_weights.size();
    cells.clear();
    sums.clear();
    weights.clear();
    if (motion) {
        // One sample per covered cell, in global cell order
        for (size_t i = 0; i < n_q; i++) {
            const double w = geometry.quad_weights[i];
            cells.push_back(motion->cells[i]);
            weights.push_back(w);
            for (size_t v = 0; v < n_cols; v++) sums.push_back(quad[i * n_cols + v] * w);
        }
        return;
    }
    // The points come sorted by cell (element_samples); each cell's sums are exact, rounded once, so the device's
    // (LevelCut::cell_sums), which adds the points in another order
    const std::vector<uint64_t> & of = isosurface->quad_cells;
    for (size_t i = 0, end = 0; i < n_q; i = end) {
        while (end < n_q && of[end] == of[i]) end++;
        cells.push_back(of[i]);
        int64_t acc[EXACT_SUMS_WIDTH] = {};
        for (size_t j = i; j < end; j++) exact_sums_add(acc, geometry.quad_weights[j]);
        weights.push_back(exact_sums_total(acc));
        for (size_t v = 0; v < n_cols; v++) {
            std::fill(acc, acc + EXACT_SUMS_WIDTH, int64_t(0));
            for (size_t j = i; j < end; j++) {
                exact_sums_add(acc, rounded_product(geometry.quad_weights[j], quad[j * n_cols + v]));
            }
            sums.push_back(exact_sums_total(acc));
        }
    }
}

std::vector<double> Probes::Probe::product_sums(const std::vector<double> & quad, const std::vector<uint64_t> & cells) const {
    const size_t n_cols = n_evaluated(), n = products.size();
    std::vector<double> sums(cells.size() * n, 0.0);
    if (quad.empty() || n == 0) return sums;
    for (size_t i = 0; i < geometry.quad_weights.size(); i++) {
        const uint64_t cell = motion ? motion->cells[i] : isosurface->quad_cells[i];
        const size_t c = static_cast<size_t>(std::lower_bound(cells.begin(), cells.end(), cell) - cells.begin());
        for (size_t k = 0; k < n; k++) {
            double x = geometry.quad_weights[i];
            for (const uint32_t v : products[k]) x *= quad[i * n_cols + v];
            sums[c * n + k] += x;
        }
    }
    return sums;
}

void Probes::Probe::mean_fields(std::vector<double> & quad) {
    geometry.quad_weights = mean_weights;
    const size_t n_cols = n_evaluated();
    quad.assign(mean_quadrature.size(), 0.0);
    for (size_t i = 0; i < mean_weights.size(); i++) {
        if (!(mean_weights[i] > 0.0)) continue;
        for (size_t v = 0; v < n_cols; v++) quad[i * n_cols + v] = mean_quadrature[i * n_cols + v] / mean_weights[i];
    }
}

void Probes::Probe::reduction_plan(std::vector<ProbeTerm> & terms, std::vector<ProbeOutput> & outputs) const {
    terms.assign(1, ProbeTerm{});
    outputs.clear();
    auto term = [&](const ProbeTerm & t) {
        for (uint32_t k = 0; k < terms.size(); k++) {
            const ProbeTerm & u = terms[k];
            if (u.kind == t.kind && u.column == t.column && u.rho == t.rho && u.n_dim == t.n_dim &&
                std::equal(u.vector, u.vector + 3, t.vector)) {
                return k;
            }
        }
        terms.push_back(t);
        return static_cast<uint32_t>(terms.size() - 1);
    };
    for (const Reduction r : reductions) {
        if (r == Reduction::MOMENT) {
            for (const auto & [base, columns] : moment_vectors) {
                ProbeTerm t{.kind = ProbeTerm::MOMENT, .n_dim = N_DIM};
                for (size_t d = 0; d < N_DIM; d++) t.vector[d] = columns[d];
                for (uint32_t a = N_DIM == 2 ? 2 : 0; a < 3; a++) {
                    t.column = a;
                    outputs.push_back({ProbeOutput::SUM, term(t), 0});
                }
            }
            continue;
        }
        for (uint32_t v = 0; v < variables.size(); v++) {
            switch (r) {
                case Reduction::INTEGRAL:
                    outputs.push_back({ProbeOutput::SUM, term({.kind = ProbeTerm::WEIGHTED, .column = v}), 0});
                    break;
                case Reduction::MEAN:
                    outputs.push_back({ProbeOutput::RATIO, term({.kind = ProbeTerm::WEIGHTED, .column = v}), 0});
                    break;
                case Reduction::FAVRE:
                    outputs.push_back({ProbeOutput::RATIO,
                                       term({.kind = ProbeTerm::WEIGHTED_RHO, .column = v, .rho = rho_column}),
                                       term({.kind = ProbeTerm::RHO, .rho = rho_column})});
                    break;
                case Reduction::RMS:
                    outputs.push_back({ProbeOutput::ROOT_RATIO, term({.kind = ProbeTerm::WEIGHTED_SQUARE, .column = v}), 0});
                    break;
                case Reduction::MIN: outputs.push_back({ProbeOutput::MIN, v, 0}); break;
                case Reduction::MAX: outputs.push_back({ProbeOutput::MAX, v, 0}); break;
                case Reduction::MOMENT: break;
            }
        }
    }
}

void Probes::Probe::reduce(const std::vector<double> & node_values, const std::vector<double> & quad) {
    // Point sets and boundaries reduce their samples; curves their quadrature points
    const bool points = !cell_means() && quadrature.n_global == 0;
    const double * q = points ? node_values.data() : quad.data();
    const size_t n_cols = n_evaluated();
    const size_t n_q = points ? geometry.nodes.size() : geometry.quad_weights.size();
    const double * weights = points ? (geometry.node_weights.empty() ? nullptr : geometry.node_weights.data())
                                    : geometry.quad_weights.data();
    std::vector<ProbeTerm> terms;
    std::vector<ProbeOutput> outputs;
    reduction_plan(terms, outputs);
    const size_t n_terms = terms.size();
    const bool moments = std::any_of(terms.begin(), terms.end(), [](const ProbeTerm & t) { return t.kind == ProbeTerm::MOMENT; });
    // A track's samples outside the mesh are left out
    const std::vector<uint8_t> * inside = track ? (points ? &track->nodes_inside : &track->quadrature_inside) : nullptr;
    const auto outside = [&](const std::vector<uint8_t> * in, const size_t i) { return in && !(*in)[i]; };
    std::vector<double> & values = reduction_terms;
    values.resize(n_q * n_terms);
    for (size_t i = 0; i < n_q; i++) {
        if (outside(inside, i)) {
            std::fill_n(values.begin() + std::ptrdiff_t(i * n_terms), n_terms, 0.0);
            continue;
        }
        double x[3] = {0.0, 0.0, 0.0};
        // Moments: of boundary probes, which reduce their samples
        for (size_t d = 0; moments && d < N_DIM; d++) x[d] = geometry.nodes[i][d] - moment_center[d];
        const double w = weights ? weights[i] : 1.0;
        for (size_t t = 0; t < n_terms; t++) values[i * n_terms + t] = probe_term(terms[t], w, q + i * n_cols, x);
    }
    std::vector<double> sums(n_terms);
    for (size_t t = 0; t < n_terms; t++) sums[t] = exact_column_sum(values.data() + t, n_q, n_terms);
    measure = sums[0];
    std::vector<double> lo(variables.size(), std::numeric_limits<double>::infinity()), hi(variables.size(), -lo[0]);
    const bool extrema = std::any_of(outputs.begin(), outputs.end(), [](const ProbeOutput & o) {
        return o.kind == ProbeOutput::MIN || o.kind == ProbeOutput::MAX;
    });
    for (size_t v = 0; extrema && v < variables.size(); v++) {
        for (size_t i = 0; i < n_q; i++) {
            if (((motion || cell_means()) && !(weights[i] > 0.0)) || outside(inside, i)) continue;
            lo[v] = std::min(lo[v], q[i * n_cols + v]);
            hi[v] = std::max(hi[v], q[i * n_cols + v]);
        }
        for (size_t i = 0; i < geometry.nodes.size(); i++) {
            if (outside(track ? &track->nodes_inside : nullptr, i)) continue;
            lo[v] = std::min(lo[v], node_values[i * n_cols + v]);
            hi[v] = std::max(hi[v], node_values[i * n_cols + v]);
        }
    }
    last.clear();
    for (const ProbeOutput & o : outputs) last.push_back(probe_output(o, sums.data(), lo.data(), hi.data()));
}

std::vector<std::string> Probes::Probe::reduction_names() const {
    std::vector<std::string> names;
    for (const Reduction r : reductions) {
        if (r == Reduction::MOMENT) {
            for (const auto & vector : moment_vectors) {
                for (size_t a = N_DIM == 2 ? 2 : 0; a < 3; a++) names.push_back("MOMENT_" + vector.first + "_" + AXES[a]);
            }
            continue;
        }
        for (const auto & v : variables) names.push_back(column_prefix(r) + v);
    }
    return names;
}

void Probes::Probe::write_reductions(uint64_t step, rtype t) const {
    std::ostream & row = *out_reductions;
    row << step << "," << std::setprecision(std::numeric_limits<double>::max_digits10) << double(t) << "," << measure;
    for (size_t i = 0; i < reduction_names().size(); i++) row << "," << last[i];
    row << "\n";
    row.flush();
}

std::vector<OutputSummary> Probes::summary() const {
    std::vector<OutputSummary> items;
    for (const auto & pp : probes) {
        const Probe & p = *pp;
        if (p.internal) continue;
        std::string vars;
        for (const auto & v : p.variables) vars += (vars.empty() ? "" : ", ") + v;
        const size_t n = p.from_region && !p.resampled ? p.quadrature.n_global : p.geometry.nodes.size();
        const bool cells = p.from_region && p.geometry.dim == N_DIM;
        const std::string extent = p.solution ? std::string(" from the solution")
                                              : (p.from_region ? " over " : " of ") + logging::count(n, cells ? "cell" : "point");
        std::string text = p.geometry.type + extent +
                           (p.average ? ", time averages" : "") +
                           (p.sampling == Sampling::POINT ? " (point values): " : ": ") + vars;
        if (!p.reductions.empty()) {
            std::string reds;
            for (const Reduction r : p.reductions) reds += (reds.empty() ? "" : ", ") + reduction_name(r);
            text += "; " + reds + (p.write_samples ? " to " + p.reductions_file : "");
        }
        if (p.spectra) {
            text += "; " + p.spectra->summary() + " to ";
            const std::string & a = p.spectra->samples_file(), & b = p.spectra->reductions_file();
            text += a + (!a.empty() && !b.empty() ? " and " : "") + b;
        }
        items.push_back({.kind = p.snapshot ? (p.format == Format::VTKHDF ? "vtkhdf" : "vtu") : "probe " + p.name,
                         .file = p.write_samples ? p.file : p.reductions_file,
                         .steps = p.interval,
                         .seconds = p.interval > 0 ? 0.0 : double(p.time_interval),
                         .contents = text});
    }
    return items;
}

std::vector<case_view::Block> Probes::view_blocks() const {
    std::vector<case_view::Block> blocks;
    for (const auto & pp : probes) {
        const Probe & p = *pp;
        if (p.from_region || p.snapshot) continue;
        const probe::Geometry & g = p.geometry;
        case_view::Block b;
        b.name = "probes[name = \"" + p.name + "\"]";
        b.kind = case_view::Kind::PROBE;
        b.label = b.name + ": " + g.type + ", " + logging::count(g.nodes.size()) +
                  (g.nodes.size() == 1 ? " point" : " points");
        if (comm::is_root()) {
            auto at = [](const probe::Point & q) {
                std::array<double, 3> x = {0.0, 0.0, 0.0};
                for (size_t i = 0; i < N_DIM; i++) x[i] = q[i];
                return x;
            };
            const std::vector<probe::Point> & corners = g.vertices.empty() ? g.nodes : g.vertices;
            if (g.polygon_offsets.size() > 1) {
                for (size_t k = 0; k + 1 < g.polygon_offsets.size(); k++) {
                    std::vector<std::array<double, 3>> v;
                    for (uint64_t j = g.polygon_offsets[k]; j < g.polygon_offsets[k + 1]; j++) {
                        v.push_back(at(corners[g.polygon_vertices[j]]));
                    }
                    b.add_cell(v.size() == 2 ? case_view::LINE : case_view::POLYGON, v);
                }
            } else if (!g.polylines.empty()) {
                for (const auto & line : g.polylines) {
                    for (size_t k = 0; k + 1 < line.size(); k++) {
                        b.add_cell(case_view::LINE, {at(g.nodes[line[k]]), at(g.nodes[line[k + 1]])});
                    }
                }
            } else {
                for (const probe::Point & q : g.nodes) b.add_cell(case_view::VERTEX, {at(q)});
            }
        }
        blocks.push_back(std::move(b));
    }
    return blocks;
}

void Probes::annotate(const std::string & csv_line, [[maybe_unused]] uint64_t step) {
    if (!comm::is_root() || !output_files_enabled()) return;
    for (auto & p : probes) {
        if (p->internal) continue;
        if (p->out) {
            *p->out << csv_line << "# " << snapshot_block::PROBE_SAMPLING << " " << p->sampling_json() << "\n"
                    << std::flush;
        }
        if (p->out_reductions) {
            *p->out_reductions << csv_line;
            // Without a samples file, the reductions file carries the sampling block
            if (!p->write_samples) *p->out_reductions << "# " << snapshot_block::PROBE_SAMPLING << " " << p->sampling_json() << "\n";
            *p->out_reductions << std::flush;
        }
        if (p->out_spectra) *p->out_spectra << csv_line << std::flush;
        if (p->out_reduction_spectra) *p->out_reduction_spectra << csv_line << std::flush;
#ifdef Mallard_HAS_HDF5
        if (p->write_samples && p->format == Format::HDF5 && std::filesystem::exists(p->file)) {
            const std::lock_guard<std::mutex> lock(h5::mutex());
            h5::Handle file(H5Fopen(p->file.c_str(), H5F_ACC_RDWR, H5P_DEFAULT), H5Fclose, "opening " + p->file);
            h5::Handle root(H5Gopen2(file, "/", H5P_DEFAULT), H5Gclose, "opening /");
            for (const char * name : {provenance::ATTRIBUTE, provenance::LEGACY_ATTRIBUTE}) {
                if (H5Aexists(root, name) > 0) h5::check(H5Adelete(root, name), "H5Adelete");
            }
            h5::write_strings_attribute(root, provenance::ATTRIBUTE, {provenance::json()});
            if (H5Aexists(root, snapshot_block::PROBE_SAMPLING_ATTRIBUTE) > 0) {
                h5::check(H5Adelete(root, snapshot_block::PROBE_SAMPLING_ATTRIBUTE), "H5Adelete");
            }
            h5::write_strings_attribute(root, snapshot_block::PROBE_SAMPLING_ATTRIBUTE, {p->sampling_json()});
            // Each run that wrote the file, with its first row and step
            constexpr const char * RUNS = "mallard_runs";
            std::vector<std::string> runs;
            if (H5Aexists(root, RUNS) > 0) {
                runs = h5::read_strings_attribute(root, RUNS);
                h5::check(H5Adelete(root, RUNS), "H5Adelete");
            }
            runs.push_back(json::Object()
                               .add("run_id", provenance::run_id())
                               .raw("restart_of", provenance::restart_of())
                               .add("first_row", h5::n_rows(file, "step"))
                               .add("first_step", step)
                               .str());
            h5::write_strings_attribute(root, RUNS, runs);
        }
#endif
    }
}

std::vector<std::string> Probes::files() const {
    std::vector<std::string> files;
    for (const auto & p : probes) {
        if (p->internal) continue;
        if (p->write_samples) files.push_back(p->file);
        if (!p->reductions.empty()) files.push_back(p->reductions_file);
        if (p->spectra && p->spectra->needs_samples()) files.push_back(p->spectra->samples_file());
        if (p->spectra && p->spectra->needs_reductions()) files.push_back(p->spectra->reductions_file());
    }
    return files;
}
