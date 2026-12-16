/**
 * @file flamelet_table.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Reading and checking tables of tabulated chemistry.
 * @version 0.1
 * @date 2026-11-15
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include "flamelet_table.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <unordered_set>
#include <utility>

#include "common_io.h"
#include "input.h"

#ifdef Mallard_HAS_HDF5
#include "hdf5_util.h"
#endif

namespace flamelet {

namespace {

[[noreturn]] void fail(const std::string & where, const std::string & what) {
    throw std::runtime_error(where + ": " + what + " (Mallard's table format: docs/design/table_format.md)");
}

enum class Bound { ANY, NON_NEGATIVE, POSITIVE, ABOVE_ONE, FRACTION };

// A field's axes: the table's first `axes`, or all of them (ALL_AXES), or all but the last (BOUNDS_AXES, those
// of the bounds of the last axis)
constexpr uint32_t ALL_AXES = 0, BOUNDS_AXES = ~0u;

struct Need {
    std::string name;
    const char * units;
    Bound bound;
    uint32_t axes = ALL_AXES;
};

struct AxisNeed {
    const char * name;
    const char * quantity;
    const char * transform;
    const char * of;
    bool to_one;  // the last node is exactly 1, else in (0, 1]
};

struct Contract {
    const char * tag;
    std::vector<AxisNeed> axes;  // in order, each from 0, units "1"; empty: any
    std::vector<Need> fields;
    std::vector<Need> optional = {};  // read and checked when present
    bool heat_loss = false;           // takes the optional axis H_NORM before its last axis
};

const std::vector<AxisNeed> & progress_axes() {
    static const std::vector<AxisNeed> a = {{"Z", "Z", "identity", "", true},
                                            {"SZ", "ZVAR", "normalized-variance", "Z", false},
                                            {"LAMBDA", "C", "bounds", "", true}};
    return a;
}

const std::vector<Need> & progress_fields() {
    static const std::vector<Need> f = {{"C_MIN", "1", Bound::NON_NEGATIVE, BOUNDS_AXES},
                                        {"C_MAX", "1", Bound::NON_NEGATIVE, BOUNDS_AXES},
                                        {"OMEGA_C", "kg m-3 s-1", Bound::ANY},
                                        {"RHO0", "kg m-3", Bound::POSITIVE}};
    return f;
}

const std::vector<const Contract *> & model_contracts() {
    static const Contract fpv{"fpv", progress_axes(), progress_fields(), {}, true};
    static const Contract fpi{"fpi",
                              progress_axes(),
                              progress_fields(),
                              {{"SL", "m s-1", Bound::NON_NEGATIVE, 2}, {"DELTA_L", "m", Bound::POSITIVE, 2}},
                              true};
    static const std::vector<const Contract *> m = {&fpv, &fpi};
    return m;
}

// The heat-loss axis: the enthalpy between its bounds H_MIN and H_MAX on the axes before it
const AxisNeed & heat_loss_axis() {
    static const AxisNeed a = {"H_NORM", "H", "bounds", "", true};
    return a;
}

const std::vector<Need> & heat_loss_fields() {
    static const std::vector<Need> f = {{"H_MIN", "J kg-1", Bound::ANY, 2}, {"H_MAX", "J kg-1", Bound::ANY, 2}};
    return f;
}

bool has_axis(const std::vector<Table::Axis> & axes, const std::string & name) {
    return std::any_of(axes.begin(), axes.end(), [&](const Table::Axis & a) { return a.name == name; });
}

/** The axes with H_NORM before the last one. */
std::vector<AxisNeed> with_heat_loss(const std::vector<AxisNeed> & axes) {
    std::vector<AxisNeed> out;
    out.reserve(axes.size() + 1);
    for (size_t a = 0; a < axes.size(); a++) {
        if (a + 1 == axes.size()) out.push_back(heat_loss_axis());
        out.push_back(axes[a]);
    }
    return out;
}

/** The axes a model's map reads on a table: the model's, with H_NORM before the last if the table has it. */
std::vector<AxisNeed> model_axes(const Contract & model, const std::vector<Table::Axis> & axes) {
    return model.heat_loss && has_axis(axes, heat_loss_axis().name) ? with_heat_loss(model.axes) : model.axes;
}

const std::vector<const Contract *> & thermo_contracts() {
    static const Contract saghafian{"saghafian2015",
                                    {},
                                    {{"T0", "K", Bound::POSITIVE},
                                     {"E0", "J kg-1", Bound::ANY},
                                     {"R", "J kg-1 K-1", Bound::POSITIVE},
                                     {"GAMMA0", "1", Bound::ABOVE_ONE},
                                     {"A_GAMMA", "K-1", Bound::ANY}}};
    static const std::vector<const Contract *> t = {&saghafian};
    return t;
}

const std::vector<Need> & transport_fields() {
    static const std::vector<Need> t = {{"MU", "Pa s", Bound::POSITIVE},
                                        {"KAPPA", "W m-1 K-1", Bound::POSITIVE},
                                        {"CP", "J kg-1 K-1", Bound::POSITIVE}};
    return t;
}

const std::vector<Need> & optional_fields() {
    static const std::vector<Need> o = {{"HRR", "W m-3", Bound::ANY}};
    return o;
}

const std::vector<std::string> & transforms() {
    static const std::vector<std::string> t = {"identity", "normalized-variance", "bounds", "log"};
    return t;
}

const Contract * find_contract(const std::vector<const Contract *> & list, const std::string & tag) {
    for (const Contract * c : list) {
        if (tag == c->tag) return c;
    }
    return nullptr;
}

const Contract * supported(const std::vector<const Contract *> & list, const std::string & kind, const std::string & tag,
                           const std::string & where) {
    const Contract * c = find_contract(list, tag);
    if (c == nullptr) {
        std::string names;
        for (const Contract * s : list) names += (names.empty() ? "" : ", ") + std::string(s->tag);
        fail(where, "its " + kind + " \"" + tag + "\" is not supported by this version of Mallard (supported: " + names +
                        ")");
    }
    return c;
}

bool within(const double v, const Bound b) {
    switch (b) {
        case Bound::NON_NEGATIVE: return v >= 0.0;
        case Bound::POSITIVE: return v > 0.0;
        case Bound::ABOVE_ONE: return v > 1.0;
        case Bound::FRACTION: return v >= 0.0 && v <= 1.0;
        case Bound::ANY: break;
    }
    return true;
}

const char * bound_text(const Bound b) {
    switch (b) {
        case Bound::NON_NEGATIVE: return "negative";
        case Bound::POSITIVE: return "not positive";
        case Bound::ABOVE_ONE: return "not above 1";
        case Bound::FRACTION: return "outside [0, 1]";
        case Bound::ANY: break;
    }
    return "";
}

#ifdef Mallard_HAS_HDF5
bool is_sha256(const std::string & s) {
    if (s.size() != 64) return false;
    for (const char ch : s) {
        if (!((ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f'))) return false;
    }
    return true;
}

const std::vector<std::string> & transport_models() {
    static const std::vector<std::string> t = {"unity-lewis", "mixture-averaged", "multicomponent"};
    return t;
}

const std::vector<std::string> & premixed_flames() {
    static const std::vector<std::string> f = {"free", "burner"};
    return f;
}
#endif

bool is_name(const std::string & s) {
    if (s.empty() || !(s[0] >= 'A' && s[0] <= 'Z')) return false;
    for (const char ch : s) {
        if (!((ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') || ch == '_')) return false;
    }
    return true;
}

/** A field name: [A-Z][A-Z0-9_]*, or Y_<k> or OMEGA_Y_<k> (with an optional _PROD or _CONS) of a species k of the block. */
bool is_field_name(const std::string & s, const std::vector<std::string> & species) {
    if (is_name(s)) return true;
    auto of_species = [&](const std::string & k) {
        return std::find(species.begin(), species.end(), k) != species.end();
    };
    if (s.starts_with("Y_")) return of_species(s.substr(2));
    if (s.starts_with("OMEGA_Y_")) {
        const std::string k = s.substr(8);
        if (of_species(k)) return true;
        for (const char * suffix : {"_PROD", "_CONS"}) {
            if (k.ends_with(suffix)) return of_species(k.substr(0, k.size() - 5));
        }
    }
    return false;
}

std::string list(const std::vector<std::string> & names) {
    std::string s;
    for (const auto & n : names) s += (s.empty() ? "" : ", ") + n;
    return s;
}

/** The indices of a field's axes in the table's; they must be some of the table's, in its order. */
std::vector<uint32_t> field_axes(const std::string & where, const std::string & field,
                                 const std::vector<std::string> & axes, const std::vector<Table::Axis> & table) {
    std::vector<uint32_t> index;
    for (const auto & name : axes) {
        uint32_t a = 0;
        while (a < table.size() && table[a].name != name) a++;
        if (a == table.size()) fail(where, "the field \"" + field + "\" is on the axis \"" + name + "\", which the table does not have");
        if (!index.empty() && a <= index.back()) {
            fail(where, "the axes of the field \"" + field + "\" (" + list(axes) +
                            ") are not in the order of the table's");
        }
        index.push_back(a);
    }
    return index;
}

} // namespace

Table::Table(std::string model, std::string thermodynamics, std::vector<Axis> axes, std::vector<Field> fields,
             const std::string & where)
    : m_where(where), m_model(std::move(model)), m_thermodynamics(std::move(thermodynamics)), m_axes(std::move(axes)),
      m_fields(std::move(fields)) {
    finish();
}

void Table::finish() {
    const std::string & where = m_where;
    if (m_axes.empty()) fail(where, "no axes");
    if (m_fields.empty()) fail(where, "no fields");
    std::unordered_set<std::string> names;
    for (size_t i = 0; i < m_axes.size(); i++) {
        const Axis & a = m_axes[i];
        if (!is_name(a.name)) fail(where, "the axis name \"" + a.name + "\" is not of the form [A-Z][A-Z0-9_]*");
        if (!names.insert(a.name).second) fail(where, "the axis \"" + a.name + "\" appears twice");
        if (a.nodes.size() < 2) fail(where, "the axis \"" + a.name + "\" has fewer than 2 nodes");
        for (size_t k = 0; k < a.nodes.size(); k++) {
            if (!std::isfinite(a.nodes[k]) || (k > 0 && !(a.nodes[k] > a.nodes[k - 1]))) {
                fail(where, "the nodes of the axis \"" + a.name + "\" are not finite and strictly increasing");
            }
        }
        if (a.transform.empty()) continue;
        if (std::find(transforms().begin(), transforms().end(), a.transform) == transforms().end()) {
            fail(where, "the axis \"" + a.name + "\" has the transform \"" + a.transform + "\" (known: " +
                            list(transforms()) + ")");
        }
        if (a.transform == "normalized-variance") {
            bool before = false;
            for (size_t b = 0; b < i; b++) before = before || m_axes[b].name == a.of;
            if (!before) fail(where, "the axis \"" + a.name + "\" is a normalized variance of \"" + a.of +
                                         "\", which is not an axis before it");
        }
    }
    names.clear();
    for (const auto & f : m_fields) {
        if (!is_field_name(f.name, m_species)) {
            fail(where, "the field name \"" + f.name + "\" is not of the form [A-Z][A-Z0-9_]*, nor Y_<species> or "
                        "OMEGA_Y_<species> of a species of the block");
        }
        if (!names.insert(f.name).second) fail(where, "the field \"" + f.name + "\" appears twice");
        uint64_t nodes = 1;
        for (const uint32_t a : field_axes(where, f.name, f.axes, m_axes)) nodes *= m_axes[a].nodes.size();
        if (f.size() != nodes) {
            fail(where, "the field \"" + f.name + "\" holds " + std::to_string(f.size()) + " values, where its axes need " +
                            std::to_string(nodes));
        }
        for (uint64_t i = 0; i < f.size(); i++) {
            if (!std::isfinite(f.value(i))) {
                fail(where, "the value of field \"" + f.name + "\" at node " + std::to_string(i) + " is not finite");
            }
        }
    }
    // An axis normalized between bounds: Q_MIN <= Q_MAX on the axes before it
    for (size_t i = 0; i < m_axes.size(); i++) {
        if (m_axes[i].transform != "bounds") continue;
        const std::string q = m_axes[i].quantity;
        const Field * lo = field(q + "_MIN");
        const Field * hi = field(q + "_MAX");
        std::vector<std::string> before;
        for (size_t b = 0; b < i; b++) before.push_back(m_axes[b].name);
        for (const Field * f : {lo, hi}) {
            const std::string name = q + (f == lo ? "_MIN" : "_MAX");
            if (f == nullptr) {
                fail(where, "it has no field \"" + name + "\", a bound of \"" + q + "\" for the axis \"" + m_axes[i].name + "\"");
            }
            if (f->axes != before) {
                fail(where, "the field \"" + name + "\" is on the axes (" + list(f->axes) + "), where the bounds of the axis \"" +
                                m_axes[i].name + "\" are on the axes before it (" + list(before) + ")");
            }
        }
        for (uint64_t k = 0; k < lo->size(); k++) {
            if (hi->value(k) < lo->value(k)) {
                fail(where, q + "_MAX is below " + q + "_MIN at node " + std::to_string(k) + " of (" + list(before) + ")");
            }
        }
    }
}

void Table::check_contract() const {
    const std::string & where = m_where;
    const Contract & model = *supported(model_contracts(), "model", m_model, where);
    const Contract & thermo = *supported(thermo_contracts(), "thermodynamics", m_thermodynamics, where);
    const std::vector<AxisNeed> model_axes_needed = model_axes(model, m_axes);
    if (m_axes.size() != model_axes_needed.size()) {
        auto names = [](const std::vector<AxisNeed> & axes) {
            std::string s;
            for (const AxisNeed & a : axes) s += (s.empty() ? "" : ", ") + std::string(a.name);
            return s;
        };
        std::string expected = std::to_string(model.axes.size()) + " axes (" + names(model.axes) + ")";
        if (model.heat_loss) {
            const std::vector<AxisNeed> heated = with_heat_loss(model.axes);
            expected += ", or with heat loss " + std::to_string(heated.size()) + " (" + names(heated) + ")";
        }
        fail(where, "a table of model \"" + m_model + "\" has " + expected + ", where this one has " +
                        std::to_string(m_axes.size()));
    }
    for (size_t a = 0; a < model_axes_needed.size(); a++) {
        const Axis & axis = m_axes[a];
        const AxisNeed & need = model_axes_needed[a];
        const double last = axis.nodes.back();
        if (axis.name != need.name || axis.units != "1" || axis.nodes.front() != 0.0 ||
            (need.to_one ? last != 1.0 : !(last > 0.0 && last <= 1.0))) {
            fail(where, "axis " + std::to_string(a) + " of a table of model \"" + m_model + "\" is \"" + need.name +
                            "\", in units \"1\", from 0 to " + (need.to_one ? "1" : "at most 1"));
        }
        if (axis.quantity != need.quantity || axis.transform != need.transform || axis.of != need.of) {
            fail(where, "the axis \"" + axis.name + "\" maps \"" + axis.quantity + "\" by \"" + axis.transform + "\"" +
                            (axis.of.empty() ? "" : " of \"" + axis.of + "\"") + ", where Mallard's map for model \"" +
                            m_model + "\" takes \"" + need.quantity + "\" by \"" + need.transform + "\"" +
                            (std::string(need.of).empty() ? "" : " of \"" + std::string(need.of) + "\""));
        }
    }
    std::vector<Need> needs = model.fields;
    if (heat_loss()) needs.insert(needs.end(), heat_loss_fields().begin(), heat_loss_fields().end());
    needs.insert(needs.end(), thermo.fields.begin(), thermo.fields.end());
    needs.insert(needs.end(), transport_fields().begin(), transport_fields().end());
    for (const auto & s : m_species) needs.push_back({"Y_" + s, "1", Bound::FRACTION});
    for (const std::vector<Need> * optional : {&optional_fields(), &model.optional}) {
        for (const Need & need : *optional) {
            if (field(need.name) != nullptr) needs.push_back(need);
        }
    }
    for (const Need & need : needs) {
        const Field * f = field(need.name);
        if (f == nullptr) fail(where, "it has no field \"" + need.name + "\"");
        if (f->units != need.units) {
            fail(where, "the field \"" + need.name + "\" is in \"" + f->units + "\", where Mallard reads \"" + need.units + "\"");
        }
        std::vector<std::string> axes;
        const size_t n_axes =
            need.axes == ALL_AXES ? m_axes.size() : (need.axes == BOUNDS_AXES ? m_axes.size() - 1 : need.axes);
        for (size_t a = 0; a < n_axes; a++) axes.push_back(m_axes[a].name);
        if (f->axes != axes) {
            fail(where, "the field \"" + need.name + "\" is on the axes (" + list(f->axes) + "), where Mallard reads it on (" +
                            list(axes) + ")");
        }
        for (uint64_t i = 0; i < f->size(); i++) {
            if (!within(f->value(i), need.bound)) {
                fail(where, "the field \"" + need.name + "\" is " + bound_text(need.bound) + " at node " + std::to_string(i));
            }
        }
    }
}

#ifdef Mallard_HAS_HDF5

namespace {

using h5::Handle;

/** HDF5's own error printing off while the reader probes for objects and reports what is missing itself. */
class Quiet {
    public:
        Quiet() {
            H5Eget_auto2(H5E_DEFAULT, &func, &data);
            H5Eset_auto2(H5E_DEFAULT, nullptr, nullptr);
        }
        ~Quiet() { H5Eset_auto2(H5E_DEFAULT, func, data); }
        Quiet(const Quiet &) = delete;
        Quiet & operator=(const Quiet &) = delete;

    private:
        H5E_auto2_t func = nullptr;
        void * data = nullptr;
};

struct Reader {
    const std::string & file;

    [[noreturn]] void missing(const std::string & what) const { fail(file, "it has no valid " + what); }
    [[noreturn]] void missing(const std::string & name, const std::string & on) const {
        missing("attribute \"" + name + "\" on " + on);
    }

    Handle group(const hid_t parent, const std::string & path, const std::string & full) const {
        const hid_t id = H5Gopen2(parent, path.c_str(), H5P_DEFAULT);
        if (id < 0) missing("group " + full);
        return Handle(id, H5Gclose, full);
    }

    Handle dataset(const hid_t parent, const std::string & path, const std::string & full) const {
        const hid_t id = H5Dopen2(parent, path.c_str(), H5P_DEFAULT);
        if (id < 0) missing("dataset " + full);
        return Handle(id, H5Dclose, full);
    }

    Handle attribute(const hid_t object, const std::string & name, const std::string & on) const {
        if (H5Aexists(object, name.c_str()) <= 0) missing(name, on);
        return Handle(H5Aopen(object, name.c_str(), H5P_DEFAULT), H5Aclose, name);
    }

    /** The number of points of a dataspace; HDF5 reports a failure as a negative count. */
    size_t points(const hid_t space, const std::string & what) const {
        const hssize_t n = H5Sget_simple_extent_npoints(space);
        if (n < 0) throw InputError(file + ": the size of " + what + " cannot be read; the file may be damaged");
        return static_cast<size_t>(n);
    }

    /** A number: a scalar integer or floating-point attribute. */
    double number(const hid_t object, const std::string & name, const std::string & on) const {
        const Handle a = attribute(object, name, on);
        const Handle type(H5Aget_type(a), H5Tclose, "H5Aget_type");
        const Handle space(H5Aget_space(a), H5Sclose, "H5Aget_space");
        const H5T_class_t c = H5Tget_class(type);
        if ((c != H5T_INTEGER && c != H5T_FLOAT) || H5Sget_simple_extent_npoints(space) != 1) missing(name, on);
        double v = 0.0;
        if (H5Aread(a, H5T_NATIVE_DOUBLE, &v) < 0) missing(name, on);
        return v;
    }

    /** The numbers of a one-dimensional integer or floating-point attribute. */
    std::vector<double> numbers(const hid_t object, const std::string & name, const std::string & on) const {
        const Handle a = attribute(object, name, on);
        const Handle type(H5Aget_type(a), H5Tclose, "H5Aget_type");
        const Handle space(H5Aget_space(a), H5Sclose, "H5Aget_space");
        const H5T_class_t c = H5Tget_class(type);
        if ((c != H5T_INTEGER && c != H5T_FLOAT) || H5Sget_simple_extent_ndims(space) > 1) missing(name, on);
        std::vector<double> v(points(space, "attribute \"" + name + "\" on " + on));
        if (!v.empty() && H5Aread(a, H5T_NATIVE_DOUBLE, v.data()) < 0) missing(name, on);
        return v;
    }

    /** The strings of an attribute or dataset of strings, variable or fixed length (h5py writes the first, C often the second). */
    std::vector<std::string> strings(const hid_t object, const bool is_attribute, const std::string & what) const {
        const Handle type(is_attribute ? H5Aget_type(object) : H5Dget_type(object), H5Tclose, "H5Aget_type");
        const Handle space(is_attribute ? H5Aget_space(object) : H5Dget_space(object), H5Sclose, "H5Aget_space");
        if (H5Tget_class(type) != H5T_STRING || H5Sget_simple_extent_ndims(space) > 1) missing(what);
        const size_t n = points(space, what);
        auto read = [&](const hid_t memory, void * buffer) {
            const herr_t status = is_attribute ? H5Aread(object, memory, buffer)
                                               : H5Dread(object, memory, H5S_ALL, H5S_ALL, H5P_DEFAULT, buffer);
            if (status < 0) missing(what);
        };
        std::vector<std::string> out;
        if (n == 0) return out;
        if (H5Tis_variable_str(type) > 0) {
            const Handle memory(H5Tcopy(H5T_C_S1), H5Tclose, "H5Tcopy");
            h5::check(H5Tset_size(memory, H5T_VARIABLE), "H5Tset_size");
            h5::check(H5Tset_cset(memory, H5Tget_cset(type)), "H5Tset_cset");
            std::vector<char *> buffer(n, nullptr);
            read(memory, buffer.data());
            for (const char * p : buffer) out.emplace_back(p ? p : "");
#if H5_VERSION_GE(1, 12, 0)
            H5Treclaim(memory, space, H5P_DEFAULT, buffer.data());
#else
            H5Dvlen_reclaim(memory, space, H5P_DEFAULT, buffer.data());
#endif
        } else {
            const size_t width = H5Tget_size(type);
            const Handle memory(H5Tcopy(type), H5Tclose, "H5Tcopy");
            std::vector<char> buffer(n * width, '\0');
            read(memory, buffer.data());
            const bool spaces = H5Tget_strpad(type) == H5T_STR_SPACEPAD;
            for (size_t i = 0; i < n; i++) {
                const char * p = buffer.data() + i * width;
                std::string s(p, std::find(p, p + width, '\0'));
                while (spaces && !s.empty() && s.back() == ' ') s.pop_back();
                out.push_back(std::move(s));
            }
        }
        return out;
    }

    std::vector<std::string> texts(const hid_t object, const std::string & name, const std::string & on) const {
        const Handle a = attribute(object, name, on);
        return strings(a, true, "attribute \"" + name + "\" on " + on);
    }

    std::string text(const hid_t object, const std::string & name, const std::string & on) const {
        const std::vector<std::string> s = texts(object, name, on);
        if (s.size() != 1) missing(name, on);
        return s[0];
    }

    /** The names of an object's attributes, in name order. */
    static std::vector<std::string> attribute_names(const hid_t object) {
        std::vector<std::string> names;
        auto add = [](hid_t, const char * name, const H5A_info_t *, void * out) -> herr_t {
            static_cast<std::vector<std::string> *>(out)->emplace_back(name);
            return 0;
        };
        H5Aiterate2(object, H5_INDEX_NAME, H5_ITER_INC, nullptr, add, &names);
        return names;
    }
};


/** The names of a group's members, in name order. */
std::vector<std::string> member_names(const hid_t group) {
    H5G_info_t info{};
    h5::check(H5Gget_info(group, &info), "H5Gget_info");
    std::vector<std::string> names;
    for (hsize_t i = 0; i < info.nlinks; i++) {
        const ssize_t n = H5Lget_name_by_idx(group, ".", H5_INDEX_NAME, H5_ITER_INC, i, nullptr, 0, H5P_DEFAULT);
        if (n < 0) continue;
        std::string name(static_cast<size_t>(n), '\0');
        H5Lget_name_by_idx(group, ".", H5_INDEX_NAME, H5_ITER_INC, i, name.data(), static_cast<size_t>(n) + 1, H5P_DEFAULT);
        names.push_back(std::move(name));
    }
    return names;
}

} // namespace

#endif // Mallard_HAS_HDF5

Table Table::read(const std::string & file) {
#ifndef Mallard_HAS_HDF5
    throw InputError(file + ": tabulated chemistry reads tables from HDF5 files, and this build has no HDF5. Rebuild "
                            "with -DMallard_ENABLE_HDF5=ON (which builds HDF5 from source when none is installed). See "
                            "docs/design/table_format.md.");
#else
    if (!std::ifstream(file, std::ios::binary)) throw cannot_read("table file", file);
    Table t;
    t.m_where = file;
    {
        const std::lock_guard<std::mutex> lock(h5::mutex());
        const Quiet quiet;
        const hid_t id = H5Fopen(file.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
        if (id < 0) fail(file, "it is not an HDF5 file, or it is damaged");
        const Handle h5(id, H5Fclose, "opening " + file);
        const Reader r{file};
        if (H5Aexists(h5, "format") <= 0 || r.text(h5, "format", "/") != "mallard-table") {
            fail(file, "it is not a Mallard table: its attribute \"format\" on / is not \"mallard-table\"");
        }
        const double version = r.number(h5, "version", "/");
        if (version != 1.0) {
            std::ostringstream v;
            v << version;
            fail(file, "it is a Mallard table of version " + v.str() +
                           ", which this version of Mallard does not read (it reads version 1)");
        }
        if (H5Aexists(h5, "axes") <= 0 && H5Lexists(h5, "values", H5P_DEFAULT) > 0) {
            fail(file, "its layout (one packed dataset /values, no attribute \"axes\" on /) predates the revision of the "
                       "format before its first release, which stores each field as its own dataset /fields/<NAME>. "
                       "Regenerate the table with chemtab, or with a writer updated to the current format (the "
                       "generator's input is in its /provenance/input)");
        }
        t.m_model = r.text(h5, "model", "/");
        if (t.m_model == "fpv-h") {
            fail(file, "its model \"fpv-h\" is the retired tag of heat-loss tables, which are \"fpv\" tables with the "
                       "axis H_NORM: regenerate it with a generator that writes them so");
        }
        t.m_thermodynamics = r.text(h5, "thermodynamics", "/");
        const Contract & model = *supported(model_contracts(), "model", t.m_model, file);
        const Contract & thermo = *supported(thermo_contracts(), "thermodynamics", t.m_thermodynamics, file);
        {
            const Handle species = r.attribute(h5, "species", "/");
            const Handle type(H5Aget_type(species), H5Tclose, "H5Aget_type");
            const Handle space(H5Aget_space(species), H5Sclose, "H5Aget_space");
            if (H5Tget_class(type) != H5T_STRING && r.points(space, "the attribute \"species\" on /") == 0) {
                fail(file, "its attribute \"species\" on / is an empty array of numbers, not of strings: h5py writes an "
                           "empty Python list as float64. Write an empty array of strings, "
                           "numpy.array([], dtype=h5py.string_dtype())");
            }
            t.m_species = r.strings(species, true, "attribute \"species\" on /");
        }

        for (const std::string & name : r.texts(h5, "axes", "/")) {
            if (!is_name(name)) fail(file, "the axis name \"" + name + "\" is not of the form [A-Z][A-Z0-9_]*");
            Axis axis;
            axis.name = name;
            const std::string path = "/axes/" + name;
            const Handle nodes = r.dataset(h5, "axes/" + name, path);
            const Handle space(H5Dget_space(nodes), H5Sclose, "H5Dget_space");
            const Handle type(H5Dget_type(nodes), H5Tclose, "H5Dget_type");
            if (H5Tget_class(type) != H5T_FLOAT || H5Sget_simple_extent_ndims(space) != 1) {
                fail(file, "its dataset " + path + " is not one-dimensional floating point");
            }
            axis.nodes.resize(r.points(space, "the dataset " + path));
            if (!axis.nodes.empty() &&
                H5Dread(nodes, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, axis.nodes.data()) < 0) {
                fail(file, "its dataset " + path + " cannot be read");
            }
            axis.units = r.text(nodes, "units", path);
            axis.quantity = r.text(nodes, "quantity", path);
            axis.transform = r.text(nodes, "transform", path);
            if (axis.transform == "normalized-variance") axis.of = r.text(nodes, "of", path);
            t.m_axes.push_back(std::move(axis));
        }
        const bool pressure_axis =
            std::any_of(t.m_axes.begin(), t.m_axes.end(), [](const Axis & a) { return a.name == "P"; });
        if (!pressure_axis) {
            t.m_pressure = r.number(h5, "pressure", "/");
            if (!(t.m_pressure > 0.0)) r.missing("pressure", "/");
        }

        const Handle model_data = r.group(h5, "model_data", "/model_data");
        t.m_transport = r.text(model_data, "transport", "/model_data");
        if (std::find(transport_models().begin(), transport_models().end(), t.m_transport) == transport_models().end()) {
            fail(file, "its attribute \"transport\" on /model_data is \"" + t.m_transport + "\", which is not a transport "
                       "model of the format (" + list(transport_models()) + ")");
        }
        if (t.m_model == "fpi") {
            t.m_flame = r.text(model_data, "flame", "/model_data");
            if (std::find(premixed_flames().begin(), premixed_flames().end(), t.m_flame) == premixed_flames().end()) {
                fail(file, "its attribute \"flame\" on /model_data is \"" + t.m_flame + "\", which is not a premixed "
                           "flame of the format (" + list(premixed_flames()) + ")");
            }
            const std::vector<double> limits = r.numbers(model_data, "flammability", "/model_data");
            if (limits.size() != 2 || !(0.0 < limits[0] && limits[0] < limits[1] && limits[1] < 1.0)) {
                fail(file, "its attribute \"flammability\" on /model_data is not two increasing mixture fractions in "
                           "(0, 1)");
            }
            t.m_flammability = {limits[0], limits[1]};
        }
        if (t.m_model == "fpv" || t.m_model == "fpi") {
            const double Z_st = r.number(model_data, "stoichiometric_mixture_fraction", "/model_data");
            if (!(Z_st > 0.0 && Z_st < 1.0)) r.missing("stoichiometric_mixture_fraction", "/model_data");
            const Handle weights = r.group(model_data, "progress_variable", "/model_data/progress_variable");
            const std::vector<std::string> species = Reader::attribute_names(weights);
            if (species.empty()) fail(file, "its group /model_data/progress_variable has no weights");
            for (const auto & s : species) {
                t.m_definitions.progress_variable.emplace_back(s, r.number(weights, s, "/model_data/progress_variable"));
            }
            for (const char * s : {"fuel", "oxidizer"}) {
                const std::string path = "/model_data/streams/" + std::string(s);
                const Handle stream = r.group(model_data, "streams/" + std::string(s), path);
                if (!(r.number(stream, "T", path) > 0.0)) r.missing("T", path);
                const Handle Y = r.group(stream, "Y", path + "/Y");
                auto & composition = std::string(s) == "fuel" ? t.m_definitions.fuel : t.m_definitions.oxidizer;
                double sum = 0.0;
                for (const auto & k : Reader::attribute_names(Y)) {
                    const double y = r.number(Y, k, path + "/Y");
                    if (!within(y, Bound::FRACTION)) {
                        fail(file, "the mass fraction of " + k + " in " + path + "/Y is not in [0, 1]");
                    }
                    composition.emplace_back(k, y);
                    sum += y;
                }
                if (!(std::abs(sum - 1.0) <= 1e-6)) {
                    std::ostringstream o;
                    o << sum;
                    fail(file, "the mass fractions of " + path + "/Y sum to " + o.str() + ", not 1");
                }
            }
        }
        const Handle provenance = r.group(h5, "provenance", "/provenance");
        const Handle generator = r.group(provenance, "generator", "/provenance/generator");
        Provenance & p = t.m_provenance;
        p.generator = r.text(generator, "name", "/provenance/generator");
        p.generator_version = r.text(generator, "version", "/provenance/generator");
        t.m_generator = p.generator + " " + p.generator_version;
        p.created = r.text(provenance, "created", "/provenance");
        const Handle input = r.dataset(provenance, "input", "/provenance/input");
        if (r.strings(input, false, "dataset /provenance/input").size() != 1) r.missing("dataset /provenance/input");
        const Handle mechanism = r.group(provenance, "mechanism", "/provenance/mechanism");
        const std::string sha = r.text(mechanism, "sha256", "/provenance/mechanism");
        if (!is_sha256(sha)) {
            fail(file, "its attribute \"sha256\" on /provenance/mechanism is not 64 lowercase hexadecimal digits");
        }
        p.mechanism = r.text(mechanism, "name", "/provenance/mechanism");
        p.mechanism_sha256 = sha;
        t.m_mechanism = p.mechanism + " sha256:" + sha;
        const Handle dependencies = r.group(provenance, "dependencies", "/provenance/dependencies");
        for (const auto & name : Reader::attribute_names(dependencies)) {
            p.dependencies.emplace_back(name, r.text(dependencies, name, "/provenance/dependencies"));
        }

        // The fields Mallard reads: the contract's, the optional ones, the species block and the bounds of the axes
        std::unordered_set<std::string> wanted;
        for (const std::vector<Need> * needs :
             {&model.fields, &model.optional, &thermo.fields, &transport_fields(), &optional_fields()}) {
            for (const Need & n : *needs) wanted.insert(n.name);
        }
        for (const auto & s : t.m_species) wanted.insert("Y_" + s);
        for (const Axis & a : t.m_axes) {
            if (a.transform == "bounds") {
                wanted.insert(a.quantity + "_MIN");
                wanted.insert(a.quantity + "_MAX");
            }
        }
        const Handle fields = r.group(h5, "fields", "/fields");
        for (const std::string & name : member_names(fields)) {
            if (!is_field_name(name, t.m_species)) {
                fail(file, "the field name \"" + name + "\" is not of the form [A-Z][A-Z0-9_]*, nor Y_<species> or "
                           "OMEGA_Y_<species> of a species of the block");
            }
            if (name.starts_with("Y_") &&
                std::find(t.m_species.begin(), t.m_species.end(), name.substr(2)) == t.m_species.end()) {
                fail(file, "the field \"" + name + "\" is not of a species in the attribute \"species\" on /");
            }
            if (!wanted.contains(name)) continue;
            const std::string path = "/fields/" + name;
            Field f;
            f.name = name;
            const Handle data = r.dataset(fields, name, path);
            f.axes = r.texts(data, "axes", path);
            f.units = r.text(data, "units", path);
            const Handle type(H5Dget_type(data), H5Tclose, "H5Dget_type");
            const size_t size = H5Tget_size(type);
            if (H5Tget_class(type) != H5T_FLOAT || (size != 4 && size != 8)) {
                fail(file, "its field \"" + name + "\" is not float64 or float32");
            }
            const Handle dcpl(H5Dget_create_plist(data), H5Pclose, "H5Dget_create_plist");
            if (H5Pget_nfilters(dcpl) != 0) {
                fail(file, "its field \"" + name + "\" is stored with filters (compression), which the format does not "
                           "allow: a table must read in builds without the filter's library");
            }
            const Handle space(H5Dget_space(data), H5Sclose, "H5Dget_space");
            std::vector<hsize_t> dims(static_cast<size_t>(std::max(H5Sget_simple_extent_ndims(space), 0)));
            H5Sget_simple_extent_dims(space, dims.data(), nullptr);
            std::vector<hsize_t> need;
            for (const uint32_t a : field_axes(file, name, f.axes, t.m_axes)) need.push_back(t.m_axes[a].nodes.size());
            if (dims != need) {
                auto shape = [](const std::vector<hsize_t> & d) {
                    std::string s;
                    for (const hsize_t n : d) s += (s.empty() ? "" : ", ") + std::to_string(n);
                    return "(" + s + ")";
                };
                fail(file, "its field \"" + name + "\" has shape " + shape(dims) + ", where its axes (" + list(f.axes) +
                               ") need " + shape(need));
            }
            const size_t n = r.points(space, "the field \"" + name + "\"");
            herr_t status = 0;
            if (size == 4) {
                f.values32.resize(n);
                status = H5Dread(data, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, f.values32.data());
            } else {
                f.values.resize(n);
                status = H5Dread(data, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, f.values.data());
            }
            if (status < 0) fail(file, "its field \"" + name + "\" cannot be read");
            t.m_fields.push_back(std::move(f));
        }
    }
    t.finish();
    t.check_contract();
    if (t.m_model == "fpv" || t.m_model == "fpi") t.check_definitions();
    return t;
#endif
}

void Table::check_definitions() const {
    std::vector<const Field *> Y;
    std::vector<double> weights;
    const Field & lo = *field("C_MIN");
    const Field & hi = *field("C_MAX");
    bool single = lo.single() || hi.single();
    for (const auto & [species, w] : m_definitions.progress_variable) {
        const Field * f = std::find(m_species.begin(), m_species.end(), species) == m_species.end() ? nullptr
                                                                                                   : field("Y_" + species);
        if (f == nullptr) {
            fail(m_where, "its progress variable weighs " + species +
                              ", which is not in its species block: C = sum_k w_k Y_k needs every Y_k it weighs");
        }
        Y.push_back(f);
        weights.push_back(w);
        single = single || f->single();
    }
    // C = C_MIN + LAMBDA (C_MAX - C_MIN) is the weighted sum of the stored mass fractions, to the rounding of the values
    const std::vector<double> & Lambda = m_axes.back().nodes;
    const double tolerance = single ? 1e-6 : 1e-9;
    double scale = 0.0;
    for (uint64_t k = 0; k < hi.size(); k++) scale = std::max({scale, std::abs(lo.value(k)), std::abs(hi.value(k))});
    for (uint64_t node = 0; node < Y[0]->size(); node++) {
        const uint64_t column = node / Lambda.size();
        const double C = lo.value(column) + Lambda[node % Lambda.size()] * (hi.value(column) - lo.value(column));
        double sum = 0.0, magnitude = 0.0;
        for (size_t i = 0; i < Y.size(); i++) {
            sum += weights[i] * Y[i]->value(node);
            magnitude += std::abs(weights[i] * Y[i]->value(node));
        }
        if (std::abs(C - sum) > tolerance * std::max(scale, magnitude)) {
            std::ostringstream o;
            o << "its progress variable C = C_MIN + LAMBDA (C_MAX - C_MIN) (" << C << ") is not the weighted sum of its "
              << "mass fractions sum_k w_k Y_k (" << sum << ") of /model_data/progress_variable at node " << node;
            fail(m_where, o.str());
        }
    }
}

const Table::Field * Table::field(const std::string & name) const {
    for (const Field & f : m_fields) {
        if (f.name == name) return &f;
    }
    return nullptr;
}

bool Table::single(const std::vector<std::string> & names) const {
    for (const auto & name : names) {
        const Field * f = field(name);
        if (f == nullptr || !f->single()) return false;
    }
    return !names.empty();
}

std::vector<uint32_t> Table::record_axes(const std::vector<std::string> & names, const uint32_t d,
                                         const bool single) const {
    if (names.empty()) fail(m_where, "a lookup record needs at least one field");
    const Field * first = field(names[0]);
    for (const auto & name : names) {
        const Field * f = field(name);
        if (f == nullptr) fail(m_where, "it has no field \"" + name + "\"");
        if (f->axes != first->axes) {
            fail(m_where, "the fields \"" + names[0] + "\" and \"" + name + "\" are on different axes, where one lookup "
                          "record holds fields of the same axes");
        }
        if (single && !f->single()) fail(m_where, "the field \"" + name + "\" is float64, where this lookup reads float32");
    }
    if (first->axes.size() != d) {
        fail(m_where, "the field \"" + names[0] + "\" is on " + std::to_string(first->axes.size()) +
                          " axes, where this lookup reads " + std::to_string(d));
    }
    return field_axes(m_where, first->name, first->axes, m_axes);
}

std::string transport_warning(const Table & table, const std::string & file) {
    if (table.transport() == "unity-lewis") return "";
    return file + ": its flamelets were computed with \"" + table.transport() +
           "\" transport, while the flamelet gas diffuses Z, C and enthalpy at unity Lewis number. Generate the table "
           "with unity-lewis transport, unless differential diffusion in the flamelets is what is studied";
}

bool Table::heat_loss() const { return has_axis(m_axes, heat_loss_axis().name); }

void Table::require_fpv() const {
    check_contract();
    if (m_model != "fpv" && m_model != "fpi") {
        fail(m_where, "its model is \"" + m_model + "\", where the FPV map reads \"fpv\" and \"fpi\"");
    }
    if (heat_loss()) {
        fail(m_where, "it has the heat-loss axis H_NORM, where this map of (Z, Zvar, C) has no enthalpy to locate it");
    }
}

void Table::require_heat_loss() const {
    check_contract();
    if (!heat_loss()) fail(m_where, "it has no heat-loss axis H_NORM, which the map of (Z, Zvar, H, C) locates");
}

} // namespace flamelet
