/**
 * @file boundary_fields.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Boundary numbers given as expressions.
 * @version 0.1
 * @date 2026-10-16
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include "boundary_fields.h"
#include "gated.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>

#include "expression.h"
#include "input.h"
#include "json.h"
#include "synthetic_inflow.h"
#include "tabulated.h"

namespace {

/** @brief A constant program holding v exactly. */
std::shared_ptr<kexpr::Program> constant(const double v, const std::string & name) {
    std::ostringstream text;
    text << std::setprecision(17) << v;
    return std::make_shared<kexpr::Program>(name, text.str(), BoundaryValue::variables());
}

/** @brief turbulence.profile of a [[boundaries]] entry, if it is a string. */
const Input * profile_value(const Input & entry) {
    if (!entry.is_table() || !entry.contains("turbulence")) return nullptr;
    const Input & t = entry.at("turbulence");
    if (!t.is_table() || !t.contains("profile") || !t.at("profile").is_string()) return nullptr;
    return &t.at("profile");
}

/** @brief Whether a data entry of the list has this name. */
bool is_data_name(const std::vector<Input> & list, const std::string & name) {
    for (const Input & d : list) {
        if (d.is_table() && d.contains("name") && d.at("name").is_string() && d.at("name").as_string() == name) {
            return true;
        }
    }
    return false;
}

std::string real(const double v) {
    std::ostringstream s;
    s << std::setprecision(6) << v;
    return s.str();
}

} // namespace

const std::vector<std::string> & BoundaryValue::variables() {
#if N_DIM == 2
    static const std::vector<std::string> names = {"x", "y", "z", "t", "n", "n_m", "u", "u_m"};
#else
    static const std::vector<std::string> names = {"x", "y", "z", "t", "n",   "n_m", "u",
                                                   "u_m", "v", "v_m", "r", "r_m", "theta"};
#endif
    return names;
}

std::vector<Input> BoundaryValue::data_entries(const Input & entry) {
    std::vector<Input> list;
    if (!entry.is_table()) return list;
    if (entry.contains("data") && entry.at("data").is_array()) {
        for (const Input & d : entry.at("data").as_array()) list.push_back(d);
    }
    const Input * profile = profile_value(entry);
    if (!profile || is_data_name(list, profile->as_string())) return list;
    const std::string file = profile->as_string();
    std::string text = "name = \"profile\"\nfile = " + json::quote(file) + "\n";
    const std::vector<std::string> columns = InletProfile::profile_columns(tabulated::read_header(file));
    if (!columns.empty()) {
        text += "columns = [";
        for (size_t i = 0; i < columns.size(); i++) text += (i ? ", " : "") + json::quote(columns[i]);
        text += "]\n";
    }
    list.push_back(parse_input_string(text, "turbulence.profile"));
    return list;
}

std::string BoundaryValue::profile_data(const Input & entry) {
    const Input * profile = profile_value(entry);
    if (!profile) return "";
    std::vector<Input> list;
    if (entry.contains("data") && entry.at("data").is_array()) list = entry.at("data").as_array();
    return is_data_name(list, profile->as_string()) ? profile->as_string() : "profile";
}

std::vector<std::string> BoundaryValue::variables(const Input & entry) {
    std::vector<std::string> names = variables();
    for (const Input & d : data_entries(entry)) {
        for (const std::string & v : tabulated::entry_variables(d)) names.push_back(v);
    }
    if (names.size() > boundary_variable::COUNT) {
        throw InputError({.key = "boundaries[name = \"" + find_value_or<std::string>(entry, "name", "") + "\"].data",
                          .line = line_of(entry, "data"),
                          .message = "has " + std::to_string(names.size() - boundary_variable::FIRST_DATA) +
                                     " value columns, more than " + std::to_string(boundary_variable::MAX_DATA),
                          .fix = "Read only the columns the entry uses, with columns = [...] in each data entry",
                          .docs = "docs/guide/boundary_conditions.md#profiles-from-data"});
    }
    return names;
}

std::string BoundaryValue::hint(const std::string & symbol) {
#if N_DIM == 2
    for (const char * name : {"v", "v_m", "r", "r_m", "theta"}) {
        if (symbol == name) {
            return " (" + symbol + " is a local coordinate of 3D boundaries; a 2D boundary is a curve, with n and u "
                   "and their lengths n_m and u_m)";
        }
    }
#endif
    return expression_unit_hint(symbol);
}

BoundaryValue::BoundaryValue(const Input & v, const std::string & name, const Dimension & dimension,
                             const std::vector<std::string> & variables) {
    if (is_expression(v)) {
        program = std::make_shared<kexpr::Program>(compile_expression(name, line_of(v), v.as_string(), variables,
                                                                      BoundaryValue::hint, boundary_variable::FIRST_LOCAL));
    } else {
        record_expression(name, variables);
        program = constant(as_double(v, name, dimension), name);
    }
}

bool BoundaryValue::is_expression(const Input & v) { return v.is_string() && !has_unit(v.as_string()); }

double BoundaryValue::at(const FacePoint & x, const double t) const {
    for (uint16_t i = boundary_variable::FIRST_LOCAL; i < boundary_variable::FIRST_DATA; i++) {
        if (program->uses(i) && std::isnan(x[i])) {
            throw std::logic_error(variables()[i] + " was not computed for this face");
        }
    }
    return (*program)(x.at(t).data());
}

DirectionKey::DirectionKey(const Input & entry, const std::string & where_) : where(where_) {
    if (!is_expression(entry)) {
        record_expression(where + ".direction", BoundaryValue::variables(entry));
        const std::vector<rtype> d = find_real_vector(entry, "direction", dim::none);
        double norm = 0.0;
        for (const rtype c : d) norm += double(c) * double(c);
        norm = std::sqrt(norm);
        if (d.size() != N_DIM || !(norm > 0.0)) {
            throw InputError(where + ".direction must be a nonzero vector of " + std::to_string(N_DIM) + " components.");
        }
        FOR_I_DIM value[i] = double(d[i]) / norm;
        return;
    }
    if (const auto * t = input_detail::table_of(entry)) {
        t->record_use("direction", input_detail::real_use("array", dim::none, "", true));
    }
    const auto & items = entry.at("direction").as_array();
    if (items.size() != N_DIM) {
        throw InputError(where + ".direction must have " + std::to_string(N_DIM) +
                         " components, numbers or expressions of x, y, z, t.");
    }
    const std::vector<std::string> variables = BoundaryValue::variables(entry);
    for (size_t i = 0; i < N_DIM; i++) {
        components.emplace_back(items[i], where + ".direction[" + std::to_string(i) + "]", dim::none, variables);
    }
}

bool DirectionKey::is_expression(const Input & entry) {
    if (!entry.contains("direction") || !entry.at("direction").is_array()) return false;
    for (const Input & c : entry.at("direction").as_array()) {
        if (BoundaryValue::is_expression(c)) return true;
    }
    return false;
}

bool DirectionKey::depends_on_time() const {
    for (const BoundaryValue & c : components) {
        if (c.depends_on_time()) return true;
    }
    return false;
}

Point DirectionKey::at(const FacePoint & x, const double t) const {
    if (constant()) return value;
    Point d{};
    double norm = 0.0;
    FOR_I_DIM {
        d[i] = components[i].at(x, t);
        norm += d[i] * d[i];
    }
    norm = std::sqrt(norm);
    if (!(norm > 0.0)) {
        std::string at;
        for (size_t i = 0; i < N_DIM; i++) at += (i ? ", " : "") + real(x[i]);
        throw InputError(where + ".direction is zero at the face at (" + at + "), t = " + real(t) +
                         ": give a nonzero vector at every face and time.");
    }
    FOR_I_DIM d[i] /= norm;
    return d;
}

Point DirectionKey::inward(const FacePoint & x, const double t, const Point & n_in) const {
    const Point d = at(x, t);
    double into = 0.0;
    FOR_I_DIM into += d[i] * n_in[i];
    if (!(into > 0.0)) {
        std::string at_x;
        for (size_t i = 0; i < N_DIM; i++) at_x += (i ? ", " : "") + real(x[i]);
        throw InputError(where + ".direction points out of the domain at the face at (" + at_x + "), t = " + real(t) +
                         " (" + real(into) + " along the inward normal): make it point into the domain at every "
                         "face and time.");
    }
    return d;
}

VectorKey::VectorKey(const Input & entry, const std::string & key, const std::string & where) {
    if (!entry.contains(key)) return;
    const Input & v = entry.at(key);
    directed = entry.contains("direction");
    if (!v.is_array()) {
        items.push_back(v);
        speed = true;
    } else {
        if (v.as_array().size() != N_DIM) {
            throw InputError(where + "." + key + " must have " + std::to_string(N_DIM) +
                             " components (numbers or expressions), or be one number or expression along direction.");
        }
        if (directed) {
            throw InputError(where + ": " + key + " is a vector, so it has a direction already; remove direction, or "
                             "give " + key + " as a magnitude along it.");
        }
        for (const Input & c : v.as_array()) items.push_back(c);
    }
    if (directed) direction = DirectionKey(entry, where);
}

BoundaryFields::BoundaryFields(const Input & input, const BoundaryCondition & bc, const std::string & where_)
    : type(bc.type), where(where_) {
    const std::vector<std::string> variables = BoundaryValue::variables(input);
    auto read = [&](const char * key, const Dimension & dimension, BoundaryValue & v, bool & has, std::string & name) {
        name = key;
        if (const auto * t = input_detail::table_of(input)) {
            t->record_use(key, input_detail::real_use("number", dimension, "", true));
        }
        if (!input.contains(key)) return;
        v = BoundaryValue(input.at(key), where + "." + key, dimension, variables);
        has = true;
    };
    auto read_vector = [&](const char * key, const Dimension & dimension) {
        const VectorKey v(input, key, where);
        vector_key = key;
        if (v.items.empty()) return;
        vector = v.speed ? Vector::SPEED : Vector::COMPONENTS;
        directed = v.directed;
        direction = v.direction;
        for (size_t i = 0; i < v.items.size(); i++) {
            u.emplace_back(v.items[i], where + "." + key + (v.speed ? "" : "[" + std::to_string(i) + "]"), dimension,
                           variables);
        }
    };
    switch (type) {
        case BoundaryType::WALL_ADIABATIC:
        case BoundaryType::WALL_ISOTHERMAL:
        case BoundaryType::WALL_HEAT_FLUX:
            read_vector("u", dim::velocity);
            if (type == BoundaryType::WALL_ISOTHERMAL) read("T", dim::temperature, T, has_T, T_key);
            if (type == BoundaryType::WALL_HEAT_FLUX) read("q", dim::heat_flux, flux, has_flux, flux_key);
            break;
        case BoundaryType::INLET_STATE:
        case BoundaryType::FARFIELD:
            // With nscbc the velocity is the target's, InletProfile's
            if (!bc.is_characteristic()) read_vector("u", dim::velocity);
            read("p", dim::pressure, p, has_p, p_key);
            read("T", dim::temperature, T, has_T, T_key);
            break;
        case BoundaryType::INLET_STAGNATION:
            read("p0", dim::pressure, p, has_p, p_key);
            read("T0", dim::temperature, T, has_T, T_key);
            break;
        case BoundaryType::INLET_MASS_FLOW:
            read("T", dim::temperature, T, has_T, T_key);
            if (contains_optional(input, "mass_flux") && input.at("mass_flux").is_array()) {
                read_vector("mass_flux", dim::mass_flux);
            } else {
                read("mass_flux", dim::mass_flux, flux, has_flux, flux_key);
            }
            break;
        case BoundaryType::OUTLET_PRESSURE:
            read("p", dim::pressure, p, has_p, p_key);
            break;
        case BoundaryType::OUTLET_MASS_FLOW:
            read("mass_flux", dim::mass_flux, flux, has_flux, flux_key);
            break;
        default:
            break;
    }
    if (contains_optional(input, "frame")) {
        const std::string f = find_value<std::string>(input, "frame");
        record_options(where + ".frame", {"absolute", "relative"});
        if (f != "relative" && f != "absolute") {
            throw InputError({.key = where + ".frame",
                              .line = line_of(input, "frame"),
                              .message = "is \"" + f + "\"",
                              .valid = {"absolute", "relative"},
                              .fix = "Write frame = \"absolute\" for a velocity in the laboratory frame, or leave it "
                                     "out for one relative to [frame]",
                              .docs = "docs/guide/sources.md#rotating-frame"});
        }
        absolute = f == "absolute";
        if (absolute && bc.is_characteristic()) {
            throw InputError({.key = where + ".frame",
                              .line = line_of(input, "frame"),
                              .message = "\"absolute\" is not available with nscbc, whose target velocity is "
                                         "relative to [frame]",
                              .fix = "Give u relative to the frame, u_lab - Omega x r, or remove nscbc",
                              .docs = "docs/guide/sources.md#rotating-frame"});
        }
    }
    if ((type == BoundaryType::INLET_STAGNATION || type == BoundaryType::INLET_MASS_FLOW) &&
        vector != Vector::COMPONENTS && DirectionKey::is_expression(input)) {
        directed = true;
        direction = DirectionKey(input, where);
    }
}

std::vector<const BoundaryValue *> BoundaryFields::values() const {
    std::vector<const BoundaryValue *> all;
    for (const BoundaryValue & v : u) all.push_back(&v);
    for (const BoundaryValue * v : {&p, &T, &flux}) all.push_back(v);
    return all;
}

bool BoundaryFields::varies() const {
    if (absolute) return true;
    if (directed && !direction.constant()) return true;
    for (const BoundaryValue * v : values()) {
        if (v->varies()) return true;
    }
    return false;
}

bool BoundaryFields::depends_on_time() const {
    if (directed && direction.depends_on_time()) return true;
    for (const BoundaryValue * v : values()) {
        if (v->depends_on_time()) return true;
    }
    return false;
}

const BoundaryValue * BoundaryFields::slot(const int s) const {
    if (s < SLOT_P) return static_cast<size_t>(s) < u.size() ? &u[static_cast<size_t>(s)] : nullptr;
    if (s == SLOT_P) return has_p ? &p : nullptr;
    if (s == SLOT_T) return has_T ? &T : nullptr;
    return has_flux ? &flux : nullptr;
}

std::string BoundaryFields::slot_key(const int s) const {
    if (s < SLOT_P) return vector == Vector::SPEED ? vector_key : vector_key + "[" + std::to_string(s) + "]";
    if (s == SLOT_P) return p_key;
    if (s == SLOT_T) return T_key;
    return flux_key;
}

double BoundaryFields::temperature(const FacePoint & x, const double t) const { return has_T ? T.at(x, t) : 0.0; }

void BoundaryFields::apply(BoundaryCondition & bc, const FacePoint & x, const double t, const double R, const Point & n_in,
                           const bool numbers_only) const {
    constexpr uint8_t E = N_DIM + 1;
    auto use = [&](const BoundaryValue & v) { return !numbers_only || !v.varies(); };
    auto positive = [&](const BoundaryValue & v, const std::string & key) {
        const double value = v.at(x, t);
        if (!(value > 0.0)) {
            throw InputError(where + "." + key + " must be positive (" + real(value) + " at t = " + real(t) + ").");
        }
        return value;
    };
    const bool inlet = type == BoundaryType::INLET_STATE || type == BoundaryType::INLET_STAGNATION ||
                       type == BoundaryType::INLET_MASS_FLOW;
    // The flow direction of stagnation and mass-flow inlets, per face when it varies
    if (directed && !direction.constant() && !numbers_only && u.empty()) {
        const Point d = direction.inward(x, t, n_in);
        FOR_I_DIM bc.data[1 + i] = static_cast<rtype>(d[i]);
    }
    bool u_varies = false;
    for (const BoundaryValue & v : u) u_varies = u_varies || v.varies();
    // A speed along the normal differs by face: the condition before the split has none
    const bool u_now = !u.empty() && (!numbers_only || (!u_varies && !per_face()));
    if (u_now && type == BoundaryType::INLET_MASS_FLOW) {
        double m[N_DIM], norm = 0.0, G = 0.0;
        FOR_I_DIM {
            m[i] = u[i].at(x, t);
            norm += m[i] * m[i];
            G += m[i] * n_in[i];
        }
        norm = std::sqrt(norm);
        if (!(norm > 0.0) || (!numbers_only && !(G >= 0.0))) {
            throw InputError(where + ".mass_flux must point into the domain (" + real(G) + " into the face at t = " +
                             real(t) + ").");
        }
        FOR_I_DIM bc.data[1 + i] = static_cast<rtype>(m[i] / norm);
        if (!numbers_only) bc.data[E] = static_cast<rtype>(G);
    } else if (u_now || (absolute && !numbers_only)) {
        double v[N_DIM] = {};
        if (u_now && vector == Vector::SPEED) {
            const double speed = u[0].at(x, t);
            const Point d = !directed ? n_in : inlet && !direction.constant() ? direction.inward(x, t, n_in)
                                                                              : direction.at(x, t);
            FOR_I_DIM v[i] = speed * d[i];
        } else if (u_now) {
            FOR_I_DIM v[i] = u[i].at(x, t);
        }
        if (absolute && !numbers_only) {
            double w[N_DIM];
            frame.velocity(x.v.data(), w);
            FOR_I_DIM v[i] = u_now ? v[i] - w[i] : -w[i];
        }
        FOR_I_DIM bc.data[1 + i] = static_cast<rtype>(v[i]);
    }
    switch (type) {
        case BoundaryType::INLET_STATE:
            if (!has_p || !has_T || !use(p) || !use(T)) break;
            {
                const double p_v = positive(p, "p"), T_v = positive(T, "T");
                bc.data[0] = static_cast<rtype>(p_v / (R * T_v));
                bc.data[E] = static_cast<rtype>(p_v);
                bc.relax[BoundaryCondition::T_TARGET] = static_cast<rtype>(T_v);
            }
            break;
        case BoundaryType::FARFIELD:
            if (!has_p || !has_T || !use(p) || !use(T)) break;
            {
                // In rtype, as the free stream always was
                const rtype p_v = static_cast<rtype>(positive(p, "p")), T_v = static_cast<rtype>(positive(T, "T"));
                bc.data[0] = p_v / (static_cast<rtype>(R) * T_v);
                bc.data[E] = p_v;
            }
            break;
        case BoundaryType::INLET_STAGNATION:
            if (has_p && use(p)) bc.data[E] = static_cast<rtype>(positive(p, "p0"));
            if (has_T && use(T)) bc.data[0] = static_cast<rtype>(positive(T, "T0"));
            break;
        case BoundaryType::INLET_MASS_FLOW:
            if (has_T && use(T)) bc.data[0] = static_cast<rtype>(positive(T, "T"));
            if (has_flux && use(flux)) {
                const double G = flux.at(x, t);
                if (!(G >= 0.0) || (!flux.varies() && !(G > 0.0))) {
                    throw InputError(where + ".mass_flux must be positive (non-negative at faces of an expression).");
                }
                bc.data[E] = static_cast<rtype>(G);
            }
            break;
        case BoundaryType::WALL_ISOTHERMAL:
            if (has_T && use(T)) bc.data[0] = static_cast<rtype>(positive(T, "T"));
            break;
        case BoundaryType::WALL_HEAT_FLUX:
            if (has_flux && use(flux)) bc.data[E] = static_cast<rtype>(flux.at(x, t));
            break;
        case BoundaryType::OUTLET_PRESSURE:
            if (has_p && use(p)) bc.data[E] = static_cast<rtype>(positive(p, "p"));
            break;
        case BoundaryType::OUTLET_MASS_FLOW:
            if (has_flux && use(flux)) {
                const double G = flux.at(x, t);
                if (!(G >= 0.0)) {
                    throw InputError(where + ".mass_flux must be non-negative: it is the flux out of the domain (" +
                                     real(G) + " at t = " + real(t) + ").");
                }
                bc.data[E] = static_cast<rtype>(G);
            }
            break;
        default:
            break;
    }
}

bool CompositionPrograms::depends_on_time() const {
    for (const auto & f : fractions) {
        if (f->uses(boundary_variable::T)) return true;
    }
    return false;
}

void TimedBoundaryFields::add(const uint32_t i_bc, const FacePoint & x, const Point & n_in,
                              const std::shared_ptr<const BoundaryFields> & fields,
                              const std::shared_ptr<const CompositionPrograms> & composition, const bool at_face) {
    uint32_t set = 0;
    while (set < sets.size() && sets[set] != fields) set++;
    if (set == sets.size()) {
        sets.push_back(fields);
        compositions.push_back(composition);
    }
    faces_host.push_back({i_bc, set, x, n_in, at_face});
}

void TimedBoundaryFields::add(const MassFlowProfile & profile, const std::vector<uint32_t> & bcs,
                              const std::vector<FacePoint> & x) {
    const uint32_t p = static_cast<uint32_t>(profiles.size());
    profiles.push_back(profile);
    for (size_t k = 0; k < bcs.size(); k++) {
        profile_bc_host.push_back(bcs[k]);
        profile_x_host.push_back(x[k]);
        profile_of_host.push_back(p);
    }
}

void TimedBoundaryFields::finish() {
    const size_t n = faces_host.size(), n_sets = sets.size();
    face_bc = Kokkos::View<uint32_t *>("timed_face_bc", n);
    face_set = Kokkos::View<uint32_t *>("timed_face_set", n);
    face_x = Kokkos::View<double *[boundary_variable::COUNT]>("timed_face_x", n);
    face_direction = Kokkos::View<double *[N_DIM]>("timed_face_direction", n);
    auto h_bc = Kokkos::create_mirror_view(face_bc);
    auto h_set = Kokkos::create_mirror_view(face_set);
    auto h_x = Kokkos::create_mirror_view(face_x);
    auto h_direction = Kokkos::create_mirror_view(face_direction);
    for (size_t k = 0; k < n; k++) {
        h_bc(k) = faces_host[k].i_bc;
        h_set(k) = faces_host[k].set;
        for (size_t d = 0; d < boundary_variable::COUNT; d++) h_x(k, d) = faces_host[k].x[d];
        const BoundaryFields & fields = *sets[faces_host[k].set];
        const bool normal = fields.get_type() == BoundaryType::INLET_MASS_FLOW || !fields.is_directed() ||
                            fields.get_direction().depends_on_time();
        const Point d = normal ? faces_host[k].n_in : fields.speed_direction(faces_host[k].x, 0.0, faces_host[k].n_in);
        FOR_I_DIM h_direction(k, i) = d[i];
    }
    std::vector<const kexpr::Program *> all;
    set_type = Kokkos::View<uint8_t *[3]>("timed_set_type", n_sets);
    set_slot = Kokkos::View<int32_t *[BoundaryFields::N_SLOTS]>("timed_set_slot", n_sets);
    set_composition = Kokkos::View<int32_t *[4]>("timed_set_composition", n_sets);
    set_direction = Kokkos::View<int32_t *[N_DIM]>("timed_set_direction", n_sets);
    auto h_set_direction = Kokkos::create_mirror_view(set_direction);
    auto h_type = Kokkos::create_mirror_view(set_type);
    auto h_slot = Kokkos::create_mirror_view(set_slot);
    auto h_comp = Kokkos::create_mirror_view(set_composition);
    std::vector<uint32_t> species, program;
    for (size_t s = 0; s < n_sets; s++) {
        h_type(s, 0) = static_cast<uint8_t>(sets[s]->get_type());
        h_type(s, 1) = static_cast<uint8_t>(sets[s]->get_vector());
        h_type(s, 2) = sets[s]->is_absolute() ? 1 : 0;
        if (sets[s]->is_absolute()) frame = sets[s]->get_frame();
        for (int k = 0; k < BoundaryFields::N_SLOTS; k++) {
            const BoundaryValue * v = sets[s]->slot(k);
            h_slot(s, k) = v ? static_cast<int32_t>(all.size()) : -1;
            if (v) all.push_back(v->compiled().get());
        }
        const DirectionKey & direction = sets[s]->get_direction();
        const bool timed_direction = sets[s]->is_directed() && direction.depends_on_time();
        FOR_I_DIM {
            h_set_direction(s, i) = timed_direction ? static_cast<int32_t>(all.size()) : -1;
            if (timed_direction) all.push_back(direction.programs()[i].compiled().get());
        }
        const CompositionPrograms * c = compositions[s].get();
        h_comp(s, 0) = static_cast<int32_t>(species.size());
        h_comp(s, 1) = c ? static_cast<int32_t>(c->species.size()) : 0;
        h_comp(s, 2) = c ? c->balance : -1;
        h_comp(s, 3) = c && c->mole ? 1 : 0;
        for (size_t i = 0; c && i < c->species.size(); i++) {
            species.push_back(c->species[i]);
            program.push_back(static_cast<uint32_t>(all.size()));
            all.push_back(c->fractions[i].get());
        }
    }
    composition_species = Kokkos::View<uint32_t *>("timed_composition_species", species.size());
    composition_program = Kokkos::View<uint32_t *>("timed_composition_program", program.size());
    auto h_species = Kokkos::create_mirror_view(composition_species);
    auto h_program = Kokkos::create_mirror_view(composition_program);
    for (size_t i = 0; i < species.size(); i++) {
        h_species(i) = species[i];
        h_program(i) = program[i];
    }
    Kokkos::deep_copy(face_bc, h_bc);
    Kokkos::deep_copy(face_set, h_set);
    Kokkos::deep_copy(face_x, h_x);
    Kokkos::deep_copy(face_direction, h_direction);
    Kokkos::deep_copy(set_type, h_type);
    Kokkos::deep_copy(set_slot, h_slot);
    Kokkos::deep_copy(set_composition, h_comp);
    Kokkos::deep_copy(set_direction, h_set_direction);
    Kokkos::deep_copy(composition_species, h_species);
    Kokkos::deep_copy(composition_program, h_program);
    finish_profiles(all);
    programs = kexpr::ProgramTable<>(all);
    program_list = all;
    error_face = Kokkos::View<int32_t>("timed_error_face");
    error = Kokkos::View<double[3]>("timed_error");
    launch_error = Kokkos::View<LaunchError>("timed_launch_error");
}

void TimedBoundaryFields::finish_profiles(std::vector<const kexpr::Program *> & all) {
    const size_t n_p = profiles.size();
    first.assign(1, 0);
    for (const MassFlowProfile & p : profiles) first.push_back(first.back() + static_cast<uint32_t>(p.x.size()));
    std::vector<std::array<uint32_t, 3>> chunks;
    std::vector<uint32_t> chunks_of(1, 0);
    for (uint32_t p = 0; p < n_p; p++) {
        for (uint32_t b = first[p]; b < first[p + 1]; b += CHUNK) chunks.push_back({p, b, std::min(b + CHUNK, first[p + 1])});
        chunks_of.push_back(static_cast<uint32_t>(chunks.size()));
    }
    profile_program = Kokkos::View<uint32_t *>("profile_program", n_p);
    profile_mdot = Kokkos::View<uint32_t *>("profile_mdot", n_p);
    inlet_x = Kokkos::View<double *[boundary_variable::COUNT]>("profile_inlet_x", first.back());
    inlet_measure = Kokkos::View<double *>("profile_inlet_measure", first.back());
    chunk_range = Kokkos::View<uint32_t *[3]>("profile_chunk_range", chunks.size());
    profile_chunks = Kokkos::View<uint32_t *>("profile_chunks", n_p + 1);
    chunk_sum = Kokkos::View<double *>("profile_chunk_sum", chunks.size());
    profile_scale = Kokkos::View<double *>("profile_scale", n_p);
    profile_bc = Kokkos::View<uint32_t *>("profile_bc", profile_bc_host.size());
    profile_of = Kokkos::View<uint32_t *>("profile_of", profile_bc_host.size());
    profile_x = Kokkos::View<double *[boundary_variable::COUNT]>("profile_x", profile_bc_host.size());
    profile_error = Kokkos::View<int32_t>("profile_error");
    profile_error_value = Kokkos::View<double[3]>("profile_error_value");
    auto h_program = Kokkos::create_mirror_view(profile_program);
    auto h_mdot = Kokkos::create_mirror_view(profile_mdot);
    auto h_inlet_x = Kokkos::create_mirror_view(inlet_x);
    auto h_measure = Kokkos::create_mirror_view(inlet_measure);
    auto h_range = Kokkos::create_mirror_view(chunk_range);
    auto h_chunks = Kokkos::create_mirror_view(profile_chunks);
    auto h_bc = Kokkos::create_mirror_view(profile_bc);
    auto h_of = Kokkos::create_mirror_view(profile_of);
    auto h_x = Kokkos::create_mirror_view(profile_x);
    for (uint32_t p = 0; p < n_p; p++) {
        h_program(p) = static_cast<uint32_t>(all.size());
        all.push_back(profiles[p].shape.get());
        h_mdot(p) = static_cast<uint32_t>(all.size());
        all.push_back(profiles[p].mdot.get());
        for (uint32_t f = first[p]; f < first[p + 1]; f++) {
            for (size_t d = 0; d < boundary_variable::COUNT; d++) h_inlet_x(f, d) = profiles[p].x[f - first[p]][d];
            h_measure(f) = profiles[p].measure[f - first[p]];
        }
    }
    for (size_t c = 0; c < chunks.size(); c++) {
        for (size_t i = 0; i < 3; i++) h_range(c, i) = chunks[c][i];
    }
    for (size_t p = 0; p <= n_p; p++) h_chunks(p) = chunks_of[p];
    for (size_t k = 0; k < profile_bc_host.size(); k++) {
        h_bc(k) = profile_bc_host[k];
        h_of(k) = profile_of_host[k];
        for (size_t d = 0; d < boundary_variable::COUNT; d++) h_x(k, d) = profile_x_host[k][d];
    }
    Kokkos::deep_copy(profile_program, h_program);
    Kokkos::deep_copy(profile_mdot, h_mdot);
    Kokkos::deep_copy(inlet_x, h_inlet_x);
    Kokkos::deep_copy(inlet_measure, h_measure);
    Kokkos::deep_copy(chunk_range, h_range);
    Kokkos::deep_copy(profile_chunks, h_chunks);
    Kokkos::deep_copy(profile_bc, h_bc);
    Kokkos::deep_copy(profile_of, h_of);
    Kokkos::deep_copy(profile_x, h_x);
}

namespace {

/** @brief The variables of boundary expressions at face k of x (boundary_variable), at time t. */
struct FaceVariables {
    const Kokkos::View<double *[boundary_variable::COUNT]> & x;
    uint32_t k;
    double t;
    KOKKOS_INLINE_FUNCTION double operator()(const uint16_t i) const { return i == boundary_variable::T ? t : x(k, i); }
};

/**
 * @brief Reduces a launch's errors to the lowest index, the same on every schedule, and keeps it unless an earlier
 *        launch's is kept: 1 + index in `error`, its time, value and kind in `error_value`.
 */
struct FirstError {
    using value_type = LaunchError;
    Kokkos::View<int32_t> error;
    Kokkos::View<double[3]> error_value;

    KOKKOS_INLINE_FUNCTION void init(value_type & e) const { e.index = LaunchError::NONE; }
    KOKKOS_INLINE_FUNCTION void join(value_type & e, const value_type & other) const {
        if (other.index < e.index) e = other;
    }
    KOKKOS_INLINE_FUNCTION void final(value_type & e) const {
        if (e.index == LaunchError::NONE || error() != 0) return;
        error() = static_cast<int32_t>(e.index) + 1;
        error_value(0) = e.t;
        error_value(1) = e.v;
        error_value(2) = e.kind;
    }
    /** @brief The first error of an index stands. */
    static KOKKOS_INLINE_FUNCTION void fail(value_type & e, const uint32_t index, const int kind, const double t,
                                            const double v) {
        if (index < e.index) e = {index, kind, t, v};
    }
};

struct TimedFieldsFunctor : FirstError {
    Kokkos::View<uint32_t *> face_bc;
    Kokkos::View<uint32_t *> face_set;
    Kokkos::View<double *[boundary_variable::COUNT]> face_x;
    Kokkos::View<double *[N_DIM]> face_direction;
    Kokkos::View<uint8_t *[3]> set_type;
    Kokkos::View<int32_t *[BoundaryFields::N_SLOTS]> set_slot;
    Kokkos::View<int32_t *[4]> set_composition;
    Kokkos::View<int32_t *[N_DIM]> set_direction;
    Kokkos::View<uint32_t *> composition_species;
    Kokkos::View<uint32_t *> composition_program;
    kexpr::ProgramTable<> programs;
    Kokkos::View<rtype> time;
    Kokkos::View<BoundaryCondition *> bcs;
    TimedBoundaryFields::Gas gas;
    RotatingFrame frame;

    KOKKOS_INLINE_FUNCTION void operator()(const uint32_t k, LaunchError & found) const {
        constexpr uint8_t E = N_DIM + 1;
        const auto fail = [&](const uint32_t face, const int slot, const double t, const double v) {
            FirstError::fail(found, face, slot, t, v);
        };
        const uint32_t i_bc = face_bc(k), s = face_set(k);
        const double t = static_cast<double>(time());
        const FaceVariables variables{face_x, k, t};
        double value[BoundaryFields::N_SLOTS] = {};
        bool has[BoundaryFields::N_SLOTS] = {};
        for (int j = 0; j < BoundaryFields::N_SLOTS; j++) {
            const int32_t p = set_slot(s, j);
            has[j] = p >= 0;
            if (has[j]) value[j] = programs(static_cast<uint32_t>(p), variables);
        }
        BoundaryCondition & bc = bcs(i_bc);
        const BoundaryType type = static_cast<BoundaryType>(set_type(s, 0));
        const auto vector = static_cast<BoundaryFields::Vector>(set_type(s, 1));
        const bool inlet = type == BoundaryType::INLET_STATE || type == BoundaryType::INLET_STAGNATION ||
                           type == BoundaryType::INLET_MASS_FLOW;
        // A direction of t, normalized, into the domain at inlets (face_direction is then the inward normal)
        double direction[N_DIM];
        FOR_I_DIM direction[i] = face_direction(k, i);
        if (set_direction(s, 0) >= 0) {
            double norm = 0.0, into = 0.0;
            FOR_I_DIM {
                direction[i] = programs(static_cast<uint32_t>(set_direction(s, i)), variables);
                norm += direction[i] * direction[i];
            }
            norm = Kokkos::sqrt(norm);
            if (!(norm > 0.0)) fail(k, BoundaryFields::N_SLOTS + 1, t, norm);
            FOR_I_DIM {
                direction[i] = norm > 0.0 ? direction[i] / norm : 0.0;
                into += direction[i] * face_direction(k, i);
            }
            if (inlet && !(into > 0.0)) fail(k, BoundaryFields::N_SLOTS + 1, t, into);
            if (vector == BoundaryFields::Vector::NONE) FOR_I_DIM bc.data[1 + i] = static_cast<rtype>(direction[i]);
        }
        if (vector == BoundaryFields::Vector::COMPONENTS && type == BoundaryType::INLET_MASS_FLOW) {
            double norm = 0.0, G = 0.0;
            FOR_I_DIM {
                norm += value[i] * value[i];
                G += value[i] * face_direction(k, i);
            }
            norm = Kokkos::sqrt(norm);
            if (!(norm > 0.0) || !(G >= 0.0)) fail(k, BoundaryFields::SLOT_U, t, G);
            FOR_I_DIM bc.data[1 + i] = static_cast<rtype>(value[i] / norm);
            bc.data[E] = static_cast<rtype>(G);
        } else if (vector != BoundaryFields::Vector::NONE) {
            double v[N_DIM], w[N_DIM] = {};
            FOR_I_DIM v[i] = vector == BoundaryFields::Vector::SPEED ? value[BoundaryFields::SLOT_U] * direction[i]
                                                                     : value[BoundaryFields::SLOT_U + i];
            if (set_type(s, 2)) {
                double x[N_DIM];
                FOR_I_DIM x[i] = face_x(k, i);
                frame.velocity(x, w);
            }
            FOR_I_DIM bc.data[1 + i] = static_cast<rtype>(set_type(s, 2) ? v[i] - w[i] : v[i]);
        }
        double R = gas.R;
        if (gas.mixture) {
            const int32_t first = set_composition(s, 0), count = set_composition(s, 1);
            if (count > 0) {
                const int32_t balance = set_composition(s, 2);
                const uint32_t n_species = static_cast<uint32_t>(gas.bc_Y.extent(1));
                const auto Y = Kokkos::subview(gas.bc_Y, i_bc, Kokkos::ALL());
                for (uint32_t i = 0; i < n_species; i++) Y(i) = 0.0_r;
                double sum = 0.0;
                for (int32_t i = 0; i < count; i++) {
                    const uint32_t sp = composition_species(static_cast<uint32_t>(first + i));
                    const double v = programs(composition_program(static_cast<uint32_t>(first + i)), variables);
                    Y(sp) = static_cast<rtype>(v > 0.0 ? v : 0.0);
                    if (static_cast<int32_t>(sp) != balance) sum += v > 0.0 ? v : 0.0;
                }
                if (balance >= 0) {
                    const double rest = sum < 1.0 ? 1.0 - sum : 0.0;
                    Y(static_cast<uint32_t>(balance)) = static_cast<rtype>(rest);
                    sum += rest;
                }
                // A flamelet gas's Z and C are not fractions of a whole
                if (!gas.gas.tabulated()) {
                    if (!(sum > 0.0)) fail(k, BoundaryFields::N_SLOTS, t, sum);
                    double norm = sum;
                    if (set_composition(s, 3)) {
                        norm = 0.0;
                        for (uint32_t i = 0; i < n_species; i++) norm += double(Y(i)) / gas.gas.thermo.inv_W(i);
                        for (uint32_t i = 0; i < n_species; i++) {
                            Y(i) = static_cast<rtype>(double(Y(i)) / gas.gas.thermo.inv_W(i));
                        }
                    }
                    for (uint32_t i = 0; i < n_species; i++) Y(i) = static_cast<rtype>(double(Y(i)) / norm);
                } else if (gas.gas.flamelet.second_moment) {
                    using G = flamelet::Gas<>;
                    Y(G::Z2) = Y(G::Z) * Y(G::Z);
                }
            }
            R = gas.gas.gas_constant(BoundaryComposition{gas.bc_Y, static_cast<int32_t>(i_bc)});
        }
        auto positive = [&](const int j) {
            if (!(value[j] > 0.0)) fail(k, j, t, value[j]);
            return value[j];
        };
        if (type == BoundaryType::INLET_STATE) {
            if (has[BoundaryFields::SLOT_P] && has[BoundaryFields::SLOT_T]) {
                const double p = positive(BoundaryFields::SLOT_P), T = positive(BoundaryFields::SLOT_T);
                bc.data[0] = static_cast<rtype>(p / (R * T));
                bc.data[E] = static_cast<rtype>(p);
                bc.relax[BoundaryCondition::T_TARGET] = static_cast<rtype>(T);
            }
        } else if (type == BoundaryType::FARFIELD) {
            if (has[BoundaryFields::SLOT_P] && has[BoundaryFields::SLOT_T]) {
                const rtype p = static_cast<rtype>(positive(BoundaryFields::SLOT_P));
                const rtype T = static_cast<rtype>(positive(BoundaryFields::SLOT_T));
                bc.data[0] = p / (static_cast<rtype>(R) * T);
                bc.data[E] = p;
            }
        } else if (type == BoundaryType::WALL_ISOTHERMAL) {
            if (has[BoundaryFields::SLOT_T]) bc.data[0] = static_cast<rtype>(positive(BoundaryFields::SLOT_T));
        } else if (type == BoundaryType::WALL_HEAT_FLUX) {
            if (has[BoundaryFields::SLOT_FLUX]) bc.data[E] = static_cast<rtype>(value[BoundaryFields::SLOT_FLUX]);
        } else if (type == BoundaryType::OUTLET_PRESSURE) {
            if (has[BoundaryFields::SLOT_P]) bc.data[E] = static_cast<rtype>(positive(BoundaryFields::SLOT_P));
        } else if (type == BoundaryType::INLET_STAGNATION) {
            if (has[BoundaryFields::SLOT_P]) bc.data[E] = static_cast<rtype>(positive(BoundaryFields::SLOT_P));
            if (has[BoundaryFields::SLOT_T]) bc.data[0] = static_cast<rtype>(positive(BoundaryFields::SLOT_T));
        } else if (type == BoundaryType::OUTLET_MASS_FLOW) {
            if (has[BoundaryFields::SLOT_FLUX]) {
                if (!(value[BoundaryFields::SLOT_FLUX] >= 0.0)) fail(k, BoundaryFields::SLOT_FLUX, t, value[BoundaryFields::SLOT_FLUX]);
                bc.data[E] = static_cast<rtype>(value[BoundaryFields::SLOT_FLUX]);
            }
        } else if (type == BoundaryType::INLET_MASS_FLOW) {
            if (has[BoundaryFields::SLOT_T]) bc.data[0] = static_cast<rtype>(positive(BoundaryFields::SLOT_T));
            if (has[BoundaryFields::SLOT_FLUX]) {
                if (!(value[BoundaryFields::SLOT_FLUX] >= 0.0)) fail(k, BoundaryFields::SLOT_FLUX, t, value[BoundaryFields::SLOT_FLUX]);
                bc.data[E] = static_cast<rtype>(value[BoundaryFields::SLOT_FLUX]);
            }
        }
        if (!gas.mixture || !inlet || !has[BoundaryFields::SLOT_T]) return;
        const BoundaryComposition y{gas.bc_Y, static_cast<int32_t>(i_bc)};
        const double T = value[BoundaryFields::SLOT_T];
        double e, cv;
        gas.gas.e_cv(T, y, e, cv);
        gas.bc_thermo(i_bc, 0) = static_cast<rtype>((cv + R) / cv);
        gas.bc_thermo(i_bc, 1) = static_cast<rtype>(e - cv * T);
        if (gas.transport.extent(0) == 0) return;
        const uint32_t n_species = static_cast<uint32_t>(gas.bc_Y.extent(1));
        gas.transport(i_bc, 0) = static_cast<rtype>(gas.gas.conducted(T, y, 0.0));  // inflow: no subgrid variance
        if (gas.gas.tabulated()) {
            for (uint32_t i = 0; i < n_species; i++) gas.transport(i_bc, 1 + i) = static_cast<rtype>(y(i));
            return;
        }
        double moles = 0.0;
        for (uint32_t i = 0; i < n_species; i++) moles += y(i) * gas.gas.thermo.inv_W(i);
        for (uint32_t i = 0; i < n_species; i++) {
            gas.transport(i_bc, 1 + i) = static_cast<rtype>(y(i) * gas.gas.thermo.inv_W(i) / moles);
        }
    }
};

struct InletTargetsFunctor : FirstError {
    Kokkos::View<int32_t *> chars;
    Kokkos::View<double *[boundary_variable::COUNT]> x;
    Kokkos::View<uint32_t *[N_DIM]> slots;
    Kokkos::View<int32_t *[N_DIM]> direction;
    Kokkos::View<double *[N_DIM]> scale;
    kexpr::ProgramTable<> programs;
    Kokkos::View<rtype *[N_DIM]> target;
    Kokkos::View<rtype> time;

    KOKKOS_INLINE_FUNCTION void operator()(const uint32_t k, LaunchError & e) const {
        const double t = static_cast<double>(time());
        const FaceVariables variables{x, k, t};
        double factor[N_DIM];
        FOR_I_DIM factor[i] = scale(k, i);
        if (direction(k, 0) >= 0) {
            double norm = 0.0, into = 0.0;
            FOR_I_DIM {
                factor[i] = programs(static_cast<uint32_t>(direction(k, i)), variables);
                norm += factor[i] * factor[i];
            }
            norm = Kokkos::sqrt(norm);
            FOR_I_DIM {
                factor[i] = norm > 0.0 ? factor[i] / norm : 0.0;
                into += factor[i] * scale(k, i);
            }
            if (!(into > 0.0)) fail(e, k, 0, t, into);
        }
        for (uint8_t d = 0; d < N_DIM; d++) {
            target(chars(k), d) = static_cast<rtype>(programs(slots(k, d), variables) * factor[d]);
        }
    }
};

/** @brief Partial sums of profile x measure over a chunk of an inlet's faces, in order. */
struct ProfileChunkFunctor : FirstError {
    Kokkos::View<uint32_t *[3]> chunk_range;
    Kokkos::View<uint32_t *> program;
    Kokkos::View<double *[boundary_variable::COUNT]> x;
    Kokkos::View<double *> measure;
    kexpr::ProgramTable<> programs;
    Kokkos::View<rtype> time;
    Kokkos::View<double *> chunk_sum;

    KOKKOS_INLINE_FUNCTION void operator()(const uint32_t c, LaunchError & e) const {
        const double t = static_cast<double>(time());
        const uint32_t p = program(chunk_range(c, 0));
        double sum = 0.0;
        for (uint32_t f = chunk_range(c, 1); f < chunk_range(c, 2); f++) {
            const FaceVariables vars{x, f, t};
            const double v = programs(p, vars);
            if (!(v >= 0.0)) fail(e, f, TimedBoundaryFields::NEGATIVE_PROFILE, t, v);
            sum += v * measure(f);
        }
        chunk_sum(c) = sum;
    }
};

/** @brief mdot(t) over the integral of each profile, from its chunks in order. */
struct ProfileScaleFunctor : FirstError {
    Kokkos::View<uint32_t *> chunks;
    Kokkos::View<double *> chunk_sum;
    Kokkos::View<uint32_t *> mdot;
    kexpr::ProgramTable<> programs;
    Kokkos::View<rtype> time;
    Kokkos::View<double *> scale;

    KOKKOS_INLINE_FUNCTION void operator()(const uint32_t p, LaunchError & e) const {
        const double t = static_cast<double>(time());
        double area = 0.0;
        for (uint32_t c = chunks(p); c < chunks(p + 1); c++) area += chunk_sum(c);
        const double at_t[4] = {0.0, 0.0, 0.0, t};
        const kexpr::ArrayVariables vars{at_t};
        const double m = programs(mdot(p), vars);
        if (!(area > 0.0)) fail(e, p, TimedBoundaryFields::ZERO_INTEGRAL, t, area);
        if (!(m >= 0.0)) fail(e, p, TimedBoundaryFields::NEGATIVE_MDOT, t, m);
        scale(p) = area > 0.0 && m >= 0.0 ? m / area : 0.0;
    }
};

/** @brief The mass flux of this rank's faces: the scale times the profile. */
struct ProfileFluxFunctor {
    Kokkos::View<uint32_t *> face_bc;
    Kokkos::View<uint32_t *> face_profile;
    Kokkos::View<double *[boundary_variable::COUNT]> x;
    Kokkos::View<uint32_t *> program;
    kexpr::ProgramTable<> programs;
    Kokkos::View<rtype> time;
    Kokkos::View<double *> scale;
    Kokkos::View<BoundaryCondition *> bcs;

    KOKKOS_INLINE_FUNCTION void operator()(const uint32_t k) const {
        const uint32_t p = face_profile(k);
        const FaceVariables vars{x, k, static_cast<double>(time())};
        bcs(face_bc(k)).data[N_DIM + 1] =
            static_cast<rtype>(scale(p) * programs(program(p), vars));
    }
};

} // namespace

void TimedBoundaryFields::apply_profiles(const Kokkos::View<rtype> & time,
                                         const Kokkos::View<BoundaryCondition *> & bcs) const {
    if (profiles.empty()) return;
    const FirstError first_error{profile_error, profile_error_value};
    gated::parallel_reduce("mass_flow_profile_chunks", static_cast<uint32_t>(chunk_range.extent(0)),
                            ProfileChunkFunctor{first_error, chunk_range, profile_program, inlet_x, inlet_measure,
                                                programs, time, chunk_sum},
                            launch_error);
    gated::parallel_reduce("mass_flow_profile_scale", static_cast<uint32_t>(profiles.size()),
                            ProfileScaleFunctor{first_error, profile_chunks, chunk_sum, profile_mdot, programs, time,
                                                profile_scale},
                            launch_error);
    gated::parallel_for("mass_flow_profile_flux", static_cast<uint32_t>(profile_bc.extent(0)),
                         ProfileFluxFunctor{profile_bc, profile_of, profile_x, profile_program, programs, time,
                                            profile_scale, bcs});
}

namespace {

/** @brief failed(0) = 1 where any of the flags is nonzero (unallocated flags are none). */
void flag_nonzero(const Kokkos::View<double *> & failed, const Kokkos::View<uint32_t> & runaway,
                  const Kokkos::View<int32_t> & a, const Kokkos::View<int32_t> & b) {
    const bool has_runaway = runaway.is_allocated(), has_a = a.is_allocated(), has_b = b.is_allocated();
    if (!has_runaway && !has_a && !has_b) return;
    gated::parallel_for("boundary_error_flag", 1, KOKKOS_LAMBDA(const int) {
        if ((has_runaway && runaway() != 0) || (has_a && a() != 0) || (has_b && b() != 0)) failed(0) = 1.0;
    });
}

} // namespace

void TimedBoundaryFields::check_profiles() const {
    if (profiles.empty()) return;
    int32_t e = 0;
    Kokkos::deep_copy(e, profile_error);
    if (e == 0) return;
    const auto h_value = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), profile_error_value);
    const uint32_t index = static_cast<uint32_t>(e - 1);
    const std::string at = real(h_value(1)) + " at t = " + real(h_value(0));
    const int kind = static_cast<int>(h_value(2));
    if (kind == ZERO_INTEGRAL) {
        throw InputError(profiles[index].where + ".profile integrates to " + at +
                         " over the inlet, so mdot has no faces to go through: make the profile positive somewhere "
                         "at every t.");
    }
    if (kind == NEGATIVE_MDOT) {
        throw InputError(profiles[index].where + ".mdot must be non-negative (" + at +
                         "): it is the mass flow into the domain; shift or clip it, e.g. max(..., 0).");
    }
    const size_t p = static_cast<size_t>(std::upper_bound(first.begin(), first.end(), index) - first.begin()) - 1;
    std::string face;
    for (size_t d = 0; d < N_DIM; d++) face += (d ? ", " : "") + real(profiles[p].x[index - first[p]][d]);
    throw InputError(profiles[p].where + ".profile must be non-negative at every face and time (" + at + ", face (" +
                     face + ")): it shapes the mass flux into the domain; shift or clip it, e.g. max(..., 0).");
}

void TimedBoundaryFields::apply(const Kokkos::View<rtype> & time, const Kokkos::View<BoundaryCondition *> & bcs,
                                const Gas & gas) const {
    const TimedFieldsFunctor functor{{error_face, error}, face_bc, face_set, face_x, face_direction, set_type,
                                     set_slot, set_composition, set_direction, composition_species,
                                     composition_program, programs, time, bcs, gas, frame};
    if (!faces_host.empty()) {
        gated::parallel_reduce("timed_boundary_fields", static_cast<uint32_t>(faces_host.size()), functor,
                                launch_error);
    }
    apply_profiles(time, bcs);
}

void TimedBoundaryFields::flag_error(const Kokkos::View<double *> & failed) const {
    if (empty()) return;
    flag_nonzero(failed, programs.runaway, error_face, profile_error);
}

void TimedBoundaryFields::check() const {
    if (empty()) return;
    if (const uint32_t stopped = programs.stopped(); stopped > 0) {
        throw InputError(program_list[stopped - 1]->runaway_error());
    }
    check_profiles();
    if (faces_host.empty()) return;
    int32_t face = 0;
    Kokkos::deep_copy(face, error_face);
    if (face == 0) return;
    const auto h_error = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), error);
    const FaceHost & f = faces_host[static_cast<size_t>(face - 1)];
    const BoundaryFields & fields = *sets[f.set];
    const int slot = static_cast<int>(h_error(2));
    std::string at = " at t = " + real(h_error(0));
    if (f.at_face) {
        at += ", face (";
        for (size_t d = 0; d < N_DIM; d++) at += (d ? ", " : "") + real(f.x[d]);
        at += ")";
    }
    if (slot == BoundaryFields::N_SLOTS) {
        throw InputError(fields.get_where() + ": the composition is zero" + at + ".");
    }
    if (slot == BoundaryFields::N_SLOTS + 1) {
        throw InputError(fields.get_where() + ".direction is zero or points out of the domain (" + real(h_error(1)) +
                         " along the inward normal" + at + "): make it a nonzero vector into the domain at every "
                         "face and time.");
    }
    if (slot < BoundaryFields::SLOT_P) {
        throw InputError(fields.get_where() + ".mass_flux must point into the domain (" + real(h_error(1)) +
                         " into the face" + at + ").");
    }
    const std::string key = fields.slot_key(slot);
    throw InputError(fields.get_where() + "." + key + " must be " +
                     (slot == BoundaryFields::SLOT_FLUX ? "non-negative" : "positive") + " (" + real(h_error(1)) + at + ").");
}

void DirichletStates::add(const std::vector<std::shared_ptr<const kexpr::Program>> & W,
                          const std::vector<int32_t> & states, const std::vector<FacePoint> & x) {
    const uint32_t set = static_cast<uint32_t>(set_timed.size());
    const bool timed = std::any_of(W.begin(), W.end(), [](const auto & w) { return w->uses(3); });
    set_timed.push_back(timed);
    host_programs.insert(host_programs.end(), W.begin(), W.end());
    for (size_t k = 0; k < states.size(); k++) faces_host.push_back({states[k], set, x[k]});
    if (timed) n_timed += static_cast<uint32_t>(states.size());
}

namespace {

struct DirichletStatesFunctor {
    Kokkos::View<int32_t *> face_state_index;
    Kokkos::View<uint32_t *> face_set;
    Kokkos::View<double *[boundary_variable::COUNT]> face_x;
    kexpr::ProgramTable<> programs;
    Kokkos::View<rtype> time;
    Kokkos::View<rtype *[N_DIM + 2]> face_state;

    KOKKOS_INLINE_FUNCTION void operator()(const uint32_t k) const {
        constexpr uint32_t N_W = N_DIM + 2;
        const FaceVariables vars{face_x, k, static_cast<double>(time())};
        for (uint32_t i = 0; i < N_W; i++) {
            face_state(face_state_index(k), i) =
                static_cast<rtype>(programs(face_set(k) * N_W + i, vars));
        }
    }
};

} // namespace

void DirichletStates::finish(const Kokkos::View<rtype *[N_DIM + 2]> & face_state) {
    std::stable_partition(faces_host.begin(), faces_host.end(), [&](const FaceHost & f) { return set_timed[f.set]; });
    const size_t n = faces_host.size();
    face_state_index = Kokkos::View<int32_t *>("dirichlet_face_state_index", n);
    face_set = Kokkos::View<uint32_t *>("dirichlet_face_set", n);
    face_x = Kokkos::View<double *[boundary_variable::COUNT]>("dirichlet_face_x", n);
    auto h_index = Kokkos::create_mirror_view(face_state_index);
    auto h_set = Kokkos::create_mirror_view(face_set);
    auto h_x = Kokkos::create_mirror_view(face_x);
    for (size_t k = 0; k < n; k++) {
        h_index(k) = faces_host[k].state;
        h_set(k) = faces_host[k].set;
        for (size_t d = 0; d < boundary_variable::COUNT; d++) h_x(k, d) = faces_host[k].x[d];
    }
    Kokkos::deep_copy(face_state_index, h_index);
    Kokkos::deep_copy(face_set, h_set);
    Kokkos::deep_copy(face_x, h_x);
    std::vector<const kexpr::Program *> all;
    for (const auto & p : host_programs) all.push_back(p.get());
    programs = kexpr::ProgramTable<>(all);
    if (n == n_timed) return;
    gated::parallel_for("dirichlet_states", Kokkos::RangePolicy<>(n_timed, n),
                         DirichletStatesFunctor{face_state_index, face_set, face_x, programs,
                                                Kokkos::View<rtype>("dirichlet_time"), face_state});
}

void DirichletStates::apply(const Kokkos::View<rtype> & time, const Kokkos::View<rtype *[N_DIM + 2]> & face_state) const {
    if (n_timed == 0) return;
    gated::parallel_for("dirichlet_states", n_timed,
                         DirichletStatesFunctor{face_state_index, face_set, face_x, programs, time, face_state});
}

void DirichletStates::flag_error(const Kokkos::View<double *> & failed) const {
    if (faces_host.empty()) return;
    flag_nonzero(failed, programs.runaway, {}, {});
}

void DirichletStates::check() const {
    if (faces_host.empty()) return;
    if (const uint32_t stopped = programs.stopped(); stopped > 0) {
        throw InputError(host_programs[stopped - 1]->runaway_error());
    }
}

bool TimedInletTargets::depends_on_time(const Input & entry, const std::string & where) {
    const VectorKey u(entry, "u", where);
    if (u.speed && u.directed && u.direction.depends_on_time()) return true;
    const std::vector<std::string> variables = BoundaryValue::variables(entry);
    for (size_t d = 0; d < u.items.size(); d++) {
        const Input & v = u.items[d];
        if (!BoundaryValue::is_expression(v)) continue;
        const kexpr::Program p = compile_expression(where + ".u[" + std::to_string(d) + "]", line_of(v), v.as_string(),
                                                    variables, BoundaryValue::hint, boundary_variable::FIRST_LOCAL);
        if (p.uses(boundary_variable::T)) return true;
    }
    return false;
}

void TimedInletTargets::add(const Input & entry, const std::string & where, const std::vector<int32_t> & chars_in,
                            const std::vector<FacePoint> & x_in, const std::vector<Point> & n_in) {
    const VectorKey u(entry, "u", where);
    const std::vector<std::string> variables = BoundaryValue::variables(entry);
    std::array<uint32_t, N_DIM> slot{};
    for (size_t i = 0; i < u.items.size(); i++) {
        slot[i] = static_cast<uint32_t>(host_programs.size());
        const std::string key = where + ".u" + (u.speed ? "" : "[" + std::to_string(i) + "]");
        host_programs.push_back(BoundaryValue(u.items[i], key, dim::velocity, variables).compiled());
    }
    const bool timed_direction = u.speed && u.directed && u.direction.depends_on_time();
    std::array<int32_t, N_DIM> direction_slot{};
    FOR_I_DIM {
        direction_slot[i] = timed_direction ? static_cast<int32_t>(host_programs.size()) : -1;
        if (timed_direction) host_programs.push_back(u.direction.programs()[i].compiled());
    }
    if (u.speed) slot.fill(slot[0]);
    for (size_t k = 0; k < chars_in.size(); k++) {
        host_chars.push_back(chars_in[k]);
        host_x.push_back(x_in[k]);
        host_where.push_back(where);
        Point factor;
        factor.fill(1.0);
        if (u.speed) factor = timed_direction ? n_in[k] : u.direction_at(x_in[k], 0.0, n_in[k]);
        host_slots.push_back(slot);
        host_direction.push_back(direction_slot);
        host_scale.push_back(factor);
    }
}

void TimedInletTargets::finish() {
    const size_t n = host_chars.size();
    chars = Kokkos::View<int32_t *>("timed_inlet_chars", n);
    x = Kokkos::View<double *[boundary_variable::COUNT]>("timed_inlet_x", n);
    slots = Kokkos::View<uint32_t *[N_DIM]>("timed_inlet_slots", n);
    direction = Kokkos::View<int32_t *[N_DIM]>("timed_inlet_direction", n);
    scale = Kokkos::View<double *[N_DIM]>("timed_inlet_scale", n);
    error_face = Kokkos::View<int32_t>("timed_inlet_error_face");
    error = Kokkos::View<double[3]>("timed_inlet_error");
    launch_error = Kokkos::View<LaunchError>("timed_inlet_launch_error");
    auto h_scale = Kokkos::create_mirror_view(scale);
    auto h_direction = Kokkos::create_mirror_view(direction);
    auto h_chars = Kokkos::create_mirror_view(chars);
    auto h_x = Kokkos::create_mirror_view(x);
    auto h_slots = Kokkos::create_mirror_view(slots);
    for (size_t k = 0; k < n; k++) {
        h_chars(k) = host_chars[k];
        for (size_t d = 0; d < boundary_variable::COUNT; d++) h_x(k, d) = host_x[k][d];
        FOR_I_DIM {
            h_slots(k, i) = host_slots[k][i];
            h_direction(k, i) = host_direction[k][i];
            h_scale(k, i) = host_scale[k][i];
        }
    }
    Kokkos::deep_copy(chars, h_chars);
    Kokkos::deep_copy(x, h_x);
    Kokkos::deep_copy(slots, h_slots);
    Kokkos::deep_copy(direction, h_direction);
    Kokkos::deep_copy(scale, h_scale);
    std::vector<const kexpr::Program *> all;
    for (const auto & p : host_programs) all.push_back(p.get());
    programs = kexpr::ProgramTable<>(all);
}

void TimedInletTargets::flag_error(const Kokkos::View<double *> & failed) const {
    if (host_chars.empty()) return;
    flag_nonzero(failed, programs.runaway, error_face, {});
}

void TimedInletTargets::check() const {
    if (host_chars.empty()) return;
    if (const uint32_t stopped = programs.stopped(); stopped > 0) {
        throw InputError(host_programs[stopped - 1]->runaway_error());
    }
    int32_t face = 0;
    Kokkos::deep_copy(face, error_face);
    if (face == 0) return;
    auto h_error = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), error);
    const size_t k = static_cast<size_t>(face - 1);
    std::string at;
    for (size_t d = 0; d < N_DIM; d++) at += (d ? ", " : "") + real(host_x[k][d]);
    throw InputError(host_where[k] + ".direction is zero or points out of the domain at the face at (" + at +
                     "), t = " + real(h_error(0)) + " (" + real(h_error(1)) + " along the inward normal): make it a "
                     "nonzero vector into the domain at every face and time.");
}

void TimedInletTargets::fill(const Kokkos::View<rtype> & time, const Kokkos::View<rtype *[N_DIM]> & target) const {
    if (host_chars.empty()) return;
    gated::parallel_reduce("timed_inlet_targets", static_cast<uint32_t>(host_chars.size()),
                            InletTargetsFunctor{{error_face, error}, chars, x, slots, direction, scale, programs,
                                                target, time},
                            launch_error);
}
