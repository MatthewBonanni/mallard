/**
 * @file particles.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Lagrangian particles: seeding, location, velocity at the particles,
 *        and migration between ranks.
 * @version 0.1
 * @date 2026-11-15
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include "particles.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <type_traits>

#include "comm.h"
#include "diagnostic_code.h"
#include "distribution.h"
#include "face_reconstruction.h"
#include "gated.h"
#include "les.h"
#include "log.h"
#include "mesh.h"
#include "liquid_library.h"
#include "mixture.h"
#include "statistics.h"
#include "units.h"

using particles::EMPTY;
using particles::Walker;

namespace {

using Point = std::array<double, N_DIM>;

Point read_point(const Input & v, const std::string & key) {
    if (!v.is_array() || v.as_array().size() != N_DIM) {
        throw InputError(key + " must have " + std::to_string(N_DIM) + " components.");
    }
    Point x{};
    for (size_t d = 0; d < N_DIM; d++) x[d] = as_double(v.as_array()[d], key, dim::length);
    return x;
}

/** @brief The seed points of [particles], in id order: points, then the lattice with x varying fastest. */
std::vector<Point> seed_points(const Input & table, const bool injected) {
    std::vector<Point> points;
    if (table.contains("points")) {
        const auto list = find_value<std::vector<Input>>(table, "points");
        for (size_t p = 0; p < list.size(); p++) points.push_back(read_point(list[p], "particles.points[" + std::to_string(p) + "]"));
    }
    if (table.contains("lattice")) {
        const std::vector<rtype> lo = find_real_vector(table, "lattice", "lo", dim::length);
        const std::vector<rtype> hi = find_real_vector(table, "lattice", "hi", dim::length);
        const auto n = find_value<std::vector<uint64_t>>(table, "lattice", "n");
        if (lo.size() != N_DIM || hi.size() != N_DIM || n.size() != N_DIM) {
            throw InputError("particles.lattice: lo, hi and n must have " + std::to_string(N_DIM) + " components.");
        }
        uint64_t total = 1;
        for (size_t d = 0; d < N_DIM; d++) {
            if (n[d] == 0) throw InputError("particles.lattice.n must be positive.");
            total *= n[d];
        }
        for (uint64_t k = 0; k < total; k++) {
            Point x{};
            uint64_t rest = k;
            for (size_t d = 0; d < N_DIM; d++) {
                const uint64_t j = rest % n[d];
                rest /= n[d];
                const double a = static_cast<double>(lo[d]), b = static_cast<double>(hi[d]);
                x[d] = n[d] == 1 ? 0.5 * (a + b) : a + (b - a) * static_cast<double>(j) / static_cast<double>(n[d] - 1);
            }
            points.push_back(x);
        }
    }
    if (points.empty() && !injected) {
        throw InputError(Diagnostic{.key = "particles",
                                    .line = line_of(table),
                                    .message = "seeds no particles",
                                    .fix = "Give points = [[x, y, ...], ...], a [particles.lattice] or "
                                           "[[particles.injectors]]",
                                    .docs = "docs/guide/particles.md"});
    }
    return points;
}

/** @brief Unsigned integer of the width of rtype, to send positions bit for bit. */
using Bits = std::conditional_t<sizeof(rtype) == sizeof(uint64_t), uint64_t, uint32_t>;

constexpr int MAX_BOUNCES = 8;

const std::string SOLID_DOCS = "docs/guide/particles.md#solid-particles";
const std::string COUPLING_DOCS = "docs/guide/particles.md#two-way-coupling";
const std::string DISPERSION_DOCS = "docs/guide/particles.md#subgrid-dispersion";
const std::string COLLISION_DOCS = "docs/guide/particles.md#collisions-four-way-coupling";

/** @brief A vector of N_DIM components of [particles]. */
std::vector<rtype> read_vector(const Input & table, const std::string & key, const Dimension & dimension) {
    const std::vector<rtype> v = find_real_vector(table, key, dimension);
    if (v.size() != N_DIM) {
        throw InputError(Diagnostic{.key = "particles." + key,
                                    .line = line_of(table, key),
                                    .message = "has " + logging::count(v.size(), "component") + ", but this build is " +
                                               std::to_string(N_DIM) + "D",
                                    .docs = SOLID_DOCS});
    }
    return v;
}

rtype positive(const Input & table, const std::string & key, const Dimension & dimension) {
    const rtype value = find_real(table, key, dimension);
    if (!(value > 0.0_r) || !std::isfinite(value)) {
        throw InputError(Diagnostic{.key = "particles." + key, .line = line_of(table, key), .message = "must be positive",
                                    .docs = SOLID_DOCS});
    }
    return value;
}

/** @brief The drag, gravity (from [source] unless [particles] gives it) and further forces of [particles]. */
void read_motion(const Input & input, const Input & table, particles::Solid & solid) {
    const std::vector<std::string> drags = {"gidaspow", "khalloufi_capecelatro", "schiller_naumann", "singh", "stokes",
                                            "tenneti"};
    record_options("particles.drag", drags);
    const std::string drag = find_value_or<std::string>(table, "drag", "schiller_naumann");
    if (std::find(drags.begin(), drags.end(), drag) == drags.end()) throw not_accepted(table, "particles.drag", drag, drags);
    solid.drag = drag == "stokes"                  ? particles::Drag::STOKES
                 : drag == "singh"                 ? particles::Drag::SINGH
                 : drag == "tenneti"               ? particles::Drag::TENNETI
                 : drag == "gidaspow"              ? particles::Drag::GIDASPOW
                 : drag == "khalloufi_capecelatro" ? particles::Drag::KHALLOUFI_CAPECELATRO
                                                   : particles::Drag::SCHILLER_NAUMANN;
    if (input.contains("source") && contains_optional(input.at("source"), "gravity")) {
        // [source] reports a gravity of the wrong size
        const std::vector<rtype> g = find_real_vector(input, "source", "gravity", dim::acceleration);
        if (g.size() == N_DIM) FOR_I_DIM solid.gas_gravity[i] = solid.gravity[i] = g[i];
    }
    if (contains_optional(table, "gravity")) {
        const std::vector<rtype> g = read_vector(table, "gravity", dim::acceleration);
        FOR_I_DIM solid.gravity[i] = g[i];
    }
    const std::vector<std::string> forces = {"added_mass", "basset_history", "pressure_gradient", "saffman_lift", "thermophoresis"};
    record_options("particles.forces", forces);
    describe_options(
        "particles.forces",
        {{"added_mass",
          {"Half the displaced gas mass moves with the sphere (C_A = 1/2), with the gas's own acceleration",
           Cost::CHEAP, "reads the cell's gas gradient that the point value already computes; a few operations"}},
         {"basset_history",
          {"Basset history force of the slip's past in creeping flow, from 29 exponentials of the kernel",
           Cost::EXPENSIVE,
           "29 history vectors per particle (62 values in 2D, 92 in 3D), summed every stage: several times the "
           "particles' work and memory; order 3/2 in the step"}},
         {"pressure_gradient",
          {"Force of the gas pressure gradient over the sphere's volume, in place of plain buoyancy", Cost::CHEAP,
           "reads the cell's pressure gradient that the point value already computes; a few operations"}},
         {"saffman_lift",
          {"Saffman lift of a sphere slipping through a shear", Cost::CHEAP,
           "reads the cell's velocity gradient already computed: a curl, a square root and a cross product"}},
         {"thermophoresis",
          {"Talbot et al. force down the temperature gradient, from the particle's conductivity", Cost::CHEAP,
           "reads the cell's pressure and density gradients that the point value already computes; a few operations"}}});
    for (const std::string & force : find_value_or<std::vector<std::string>>(table, "forces", {})) {
        if (std::find(forces.begin(), forces.end(), force) == forces.end()) throw not_accepted(table, "particles.forces", force, forces);
        solid.added_mass = solid.added_mass || force == "added_mass";
        solid.pressure_gradient = solid.pressure_gradient || force == "pressure_gradient";
        solid.lift = solid.lift || force == "saffman_lift";
        if (force == "basset_history" && !solid.history) solid.enable_history();
        solid.thermophoresis = solid.thermophoresis || force == "thermophoresis";
    }
}

/** @brief The solid particles of [particles] in the gas, with gravity from [source] unless [particles] gives it. */
particles::Solid read_solid(const Input & input, const Input & table, const Euler * gas) {
    if (!gas || !gas->is_viscous()) {
        throw InputError(Diagnostic{.key = "particles.type",
                                    .line = line_of(table, "type"),
                                    .message = gas ? "\"solid\" needs the gas viscosity for the drag, but physics.type is \"euler\""
                                                   : "\"solid\" is for a single gas; the drag of mixtures is not available yet",
                                    .fix = gas ? "Set type = \"navier_stokes\" and mu in [physics]" : "",
                                    .docs = SOLID_DOCS});
    }
    particles::Solid solid;
    solid.gas = *gas;
    if (contains_optional(table, "diameter")) solid.diameter = positive(table, "diameter", dim::length);
    solid.density = positive(table, "density", dim::density);
    read_motion(input, table, solid);
    if (solid.thermophoresis) {
        if (!contains_optional(table, "conductivity")) {
            throw missing_key(table, "particles.conductivity",
                              "Give the thermal conductivity of the particle material, which \"thermophoresis\" needs");
        }
        solid.conductivity = positive(table, "conductivity", dim::of(1, 1, -3, -1));
    }
    if (contains_optional(table, "specific_heat")) solid.specific_heat = positive(table, "specific_heat", dim::specific_heat);
    record_options("particles.nusselt", {"gunn", "ranz_marshall"});
    if (contains_optional(table, "nusselt") && !solid.heated()) {
        throw InputError(Diagnostic{.key = "particles.nusselt",
                                    .line = line_of(table, "nusselt"),
                                    .message = "is the Nusselt number of particles with heat transfer",
                                    .fix = "Give specific_heat, or remove nusselt",
                                    .docs = SOLID_DOCS});
    }
    const std::string nusselt = find_value_or<std::string>(table, "nusselt", "ranz_marshall");
    if (nusselt != "gunn" && nusselt != "ranz_marshall") {
        throw not_accepted(table, "particles.nusselt", nusselt, {"gunn", "ranz_marshall"});
    }
    solid.nusselt = nusselt == "gunn" ? particles::Nusselt::GUNN : particles::Nusselt::RANZ_MARSHALL;
    return solid;
}

const std::string DROPLET_DOCS = "docs/guide/particles.md#evaporating-droplets";
const std::string FILTERED_DOCS = "docs/guide/particles.md#dense-suspensions";

/** @brief A positive number of [particles.liquid]. */
double liquid_value(const Input & liquid, const std::string & key, const Dimension & dimension) {
    if (!contains_optional(liquid, key)) throw missing_key(liquid, "particles.liquid." + key);
    const double value = static_cast<double>(find_real(liquid, key, dimension));
    if (!(value > 0.0) || !std::isfinite(value)) {
        throw InputError(Diagnostic{.key = "particles.liquid." + key, .line = line_of(liquid, key),
                                    .message = "must be positive", .docs = DROPLET_DOCS});
    }
    return value;
}

/**
 * @brief The tables of the library fluid of [particles.liquid] (fluid, tolerance), its enthalpy from its boiling
 *        temperature T_b at p_b (from its saturation curve if T_b is NaN), and the setup log's line of them.
 */
particles::LiquidTables library_tables(const Input & liquid, const double p_b, const double T_b, std::string & line) {
    std::vector<std::string> names;
    for (const particles::LibraryFluid & f : particles::library_fluids()) names.emplace_back(f.name);
    record_options("particles.liquid.fluid", names);
    const std::string name = find_value<std::string>(liquid, "fluid");
    const particles::LibraryFluid * fluid = particles::find_library_fluid(name);
    if (!fluid) throw not_accepted(liquid, "particles.liquid.fluid", name, names);
    const double tolerance = static_cast<double>(find_real_or(liquid, "tolerance", dim::none, 1e-6_r));
    if (!(tolerance >= 1e-10) || !(tolerance <= 1e-2)) {
        throw InputError(Diagnostic{.key = "particles.liquid.tolerance", .line = line_of(liquid, "tolerance"),
                                    .message = "must be between 1e-10 and 1e-2", .docs = DROPLET_DOCS});
    }
    if (!particles::coolprop_available()) {
        throw InputError(Diagnostic{.key = "particles.liquid.fluid", .line = line_of(liquid, "fluid"),
                                    .message = "names a fluid of the liquid library, whose properties come from "
                                               "CoolProp, but this build of Mallard has no CoolProp",
                                    .fix = "Build Mallard with -DMallard_ENABLE_COOLPROP=ON (docs/installation.md), or "
                                           "give the liquid's properties in place of fluid: density, specific_heat, "
                                           "latent_heat, boiling_temperature, critical_temperature, critical_pressure",
                                    .docs = DROPLET_DOCS});
    }
    try {
        const particles::PropertySource source = particles::coolprop_source(fluid->coolprop);
        const double T_ref = std::isnan(T_b) ? source.saturation_temperature(p_b) : T_b;
        const double T_max = particles::table_end(source);
        if (!(T_ref > source.T_triple && T_ref < T_max)) {
            throw InputError(Diagnostic{.key = "particles.liquid.boiling_pressure", .line = line_of(liquid, "boiling_pressure"),
                                        .message = "puts the boiling point of " + name + " at " + logging::real(T_ref) +
                                                   " K, outside its liquid range from its triple point " +
                                                   logging::real(source.T_triple) + " K to " + logging::real(T_max) + " K",
                                        .docs = DROPLET_DOCS});
        }
        particles::LiquidTables tables = particles::tabulate(source, T_ref, tolerance);
        line = name + " (CoolProp " + particles::coolprop_version() + "), " + logging::real(tables.T_min) + " to " +
               logging::real(tables.T_max) + " K to " + logging::real(tolerance) + ":";
        for (size_t i = 0; i < tables.report.size(); i++) {
            const particles::TableReport & r = tables.report[i];
            line += std::string(i ? "," : "") + " " + r.name + " " + logging::count(r.knots, "knot") + " (" +
                    logging::real(r.error) + ")";
        }
        return tables;
    } catch (const InputError &) {
        throw;
    } catch (const std::runtime_error & e) {
        throw InputError(Diagnostic{.key = "particles.liquid.fluid", .line = line_of(liquid, "fluid"),
                                    .message = std::string("cannot be tabulated: ") + e.what(), .docs = DROPLET_DOCS});
    }
}

/**
 * @brief The droplets of [particles] and their liquid ([particles.liquid]) in the gas mixture: the vapor
 *        species, the liquid's properties and their consistency up to the critical temperature, the
 *        evaporation model, and the drag and forces as for solid particles.
 */
particles::Droplet read_droplet(const Input & input, const Input & table, const MixtureModel * mixture,
                                std::string & vapor_name, std::string & tables_line) {
    if (!mixture || !mixture->viscous()) {
        throw InputError(Diagnostic{.key = "particles.type",
                                    .line = line_of(table, "type"),
                                    .message = mixture ? "\"droplet\" needs the gas's transport properties for the "
                                                         "evaporation and the drag, but physics.type is \"euler\""
                                                       : "\"droplet\" evaporates into a gas mixture, but [physics] is "
                                                         "a single gas",
                                    .fix = mixture ? "Set type = \"navier_stokes\" in [physics]"
                                                   : "Give [physics] gas = \"mixture\", a mechanism holding the "
                                                     "liquid's vapor, and type = \"navier_stokes\"",
                                    .docs = DROPLET_DOCS});
    }
    if (!contains_optional(table, "liquid")) throw missing_key(table, "particles.liquid");
    const Input & liquid = table.at("liquid");
    particles::Droplet drop;
    drop.gas = mixture->device();
    if (!contains_optional(liquid, "species")) throw missing_key(liquid, "particles.liquid.species");
    vapor_name = find_value<std::string>(liquid, "species");
    const std::vector<std::string> names = mixture->species_names();
    const auto found = std::find(names.begin(), names.end(), vapor_name);
    if (found == names.end()) throw mixture->unknown_species(liquid, "particles.liquid.species", vapor_name);
    particles::Liquid & l = drop.liquid;
    l.vapor = static_cast<uint32_t>(found - names.begin());
    // A library fluid's properties are its tables', unless a key gives them
    const bool library = contains_optional(liquid, "fluid");
    const auto given = [&](const char * key) { return !library || contains_optional(liquid, key); };
    particles::LiquidTables tables;
    if (library) {
        if (contains_optional(liquid, "boiling_pressure")) l.boiling_pressure = liquid_value(liquid, "boiling_pressure", dim::pressure);
        const double T_b = contains_optional(liquid, "boiling_temperature")
                               ? liquid_value(liquid, "boiling_temperature", dim::temperature)
                               : std::numeric_limits<double>::quiet_NaN();
        tables = library_tables(liquid, l.boiling_pressure, T_b, tables_line);
        l.boiling_temperature = tables.T_ref;
        Kokkos::View<double *, Kokkos::HostSpace> host("liquid_tables", tables.table.size());
        std::copy(tables.table.begin(), tables.table.end(), host.data());
        l.host_table = host;
        l.table = Kokkos::create_mirror_view_and_copy(Kokkos::DefaultExecutionSpace::memory_space(), host);
    }
    const auto at_boiling = [&](const particles::Curve & c) { return c.value(tables.table.data(), l.boiling_temperature); };
    if (given("density")) {
        l.density = liquid_value(liquid, "density", dim::density);
    } else {
        l.density_curve = tables.density;
        l.density = at_boiling(tables.density);
    }
    if (given("specific_heat")) {
        l.specific_heat = liquid_value(liquid, "specific_heat", dim::specific_heat);
    } else {
        l.enthalpy_curve = tables.enthalpy;
        l.temperature_curve = tables.temperature;
        l.specific_heat = l.specific_heat_at(l.boiling_temperature);
    }
    if (given("latent_heat")) {
        l.latent_heat = liquid_value(liquid, "latent_heat", dim::velocity_squared);
    } else {
        l.latent_curve = tables.latent;
        l.latent_heat = at_boiling(tables.latent);
    }
    if (!library) {
        l.boiling_temperature = liquid_value(liquid, "boiling_temperature", dim::temperature);
        if (contains_optional(liquid, "boiling_pressure")) l.boiling_pressure = liquid_value(liquid, "boiling_pressure", dim::pressure);
    }
    l.critical_temperature = given("critical_temperature") ? liquid_value(liquid, "critical_temperature", dim::temperature)
                                                           : tables.T_max;
    l.critical_pressure = given("critical_pressure")
                              ? liquid_value(liquid, "critical_pressure", dim::pressure)
                              : std::exp(tables.pressure.value(tables.table.data(), tables.T_max));
    if (!(l.critical_temperature > l.boiling_temperature) || !(l.critical_pressure > l.boiling_pressure)) {
        throw InputError(Diagnostic{.key = !(l.critical_temperature > l.boiling_temperature) ? "particles.liquid.critical_temperature"
                                                                                           : "particles.liquid.critical_pressure",
                                    .line = line_of(liquid, !(l.critical_temperature > l.boiling_temperature)
                                                                ? "critical_temperature" : "critical_pressure"),
                                    .message = "must be above the boiling point (boiling_temperature at boiling_pressure)",
                                    .docs = DROPLET_DOCS});
    }
    const chemistry::Mechanism & mech = mixture->mechanism();
    const auto thermo = chemistry::make_thermo_table<Kokkos::HostSpace>(mech);
    const double inv_W = thermo.inv_W(l.vapor);
    l.R_vapor = chemistry::GAS_CONSTANT * inv_W;
    const auto h_vapor = [&](const double T) {
        return chemistry::GAS_CONSTANT * T * inv_W * thermo.h_RT(l.vapor, chemistry::ThermoTable<Kokkos::HostSpace>::powers(T));
    };
    l.h_ref = h_vapor(l.boiling_temperature) - l.latent_heat;
    if (contains_optional(liquid, "antoine")) {
        const std::vector<rtype> c = find_real_vector(liquid, "antoine", dim::none);
        if (c.size() != 3) {
            throw InputError(Diagnostic{.key = "particles.liquid.antoine", .line = line_of(liquid, "antoine"),
                                        .message = "must be [A, B, C] of log10(p / Pa) = A - B / (T / K + C)",
                                        .docs = DROPLET_DOCS});
        }
        l.antoine = true;
        l.A = static_cast<double>(c[0]);
        l.B = static_cast<double>(c[1]);
        l.C = static_cast<double>(c[2]);
    } else if (library) {
        l.pressure_curve = tables.pressure;
        l.boiling_curve = tables.boiling;
    }
    const auto transport = [&](const char * key, const Dimension & dimension, double & value, particles::Curve & c,
                               const particles::Curve & table_curve) {
        if (contains_optional(liquid, key)) {
            value = liquid_value(liquid, key, dimension);
        } else if (library) {
            c = table_curve;
        }
    };
    transport("viscosity", dim::dynamic_viscosity, l.viscosity, l.viscosity_curve, tables.viscosity);
    transport("conductivity", dim::of(1, 1, -3, -1), l.conductivity, l.conductivity_curve, tables.conductivity);
    transport("surface_tension", dim::of(1, 0, -2), l.surface_tension, l.tension_curve, tables.tension);
    if (!l.latent_curve.given()) {
        // Kirchhoff's latent heat h_v(T) - h_l(T) must stay positive up to the critical temperature
        for (int k = 0; k <= 200; k++) {
            const double T = 0.5 * l.boiling_temperature + (l.critical_temperature - 0.5 * l.boiling_temperature) * static_cast<double>(k) / 200.0;
            const double L = h_vapor(T) - l.h_ref - l.sensible(T);
            if (!(L > 0.0)) {
                throw InputError(Diagnostic{.key = "particles.liquid.specific_heat",
                                            .line = line_of(liquid, "specific_heat"),
                                            .message = "makes the latent heat h_v(T) - h_l(T) vanish at T = " +
                                                       logging::real(T) + " K, below the critical temperature: the "
                                                       "liquid's enthalpy is h_v(T_b) - latent_heat + specific_heat (T - T_b)",
                                            .fix = "Check specific_heat and latent_heat against the vapor species " + vapor_name,
                                            .docs = DROPLET_DOCS});
            }
        }
    }
    const std::vector<std::string> models = {"abramzon_sirignano", "d2_law"};
    record_options("particles.evaporation", models);
    const std::string model = find_value_or<std::string>(table, "evaporation", "abramzon_sirignano");
    if (std::find(models.begin(), models.end(), model) == models.end()) {
        throw not_accepted(table, "particles.evaporation", model, models);
    }
    drop.model = model == "d2_law" ? particles::Evaporation::D2_LAW : particles::Evaporation::ABRAMZON_SIRIGNANO;
    const std::vector<std::string> flash_models = {"adachi", "none"};
    record_options("particles.flash_boiling", flash_models);
    const std::string flash = find_value_or<std::string>(table, "flash_boiling", "adachi");
    if (std::find(flash_models.begin(), flash_models.end(), flash) == flash_models.end()) {
        throw not_accepted(table, "particles.flash_boiling", flash, flash_models);
    }
    drop.flash = flash == "none" ? particles::FlashBoiling::NONE : particles::FlashBoiling::ADACHI;
    particles::Solid & motion = drop.motion;
    motion.density = static_cast<rtype>(l.density);
    motion.diameter = positive(table, "diameter", dim::length);
    read_motion(input, table, motion);
    if (motion.dense()) {
        throw InputError(Diagnostic{.key = "particles.drag",
                                    .line = line_of(table, "drag"),
                                    .message = "\"" + find_value<std::string>(table, "drag") +
                                               "\" reads the particles' volume fraction, which is not deposited for "
                                               "droplets yet",
                                    .fix = "Choose \"schiller_naumann\", \"singh\" or \"stokes\"",
                                    .docs = DROPLET_DOCS});
    }
    if (motion.history) {
        throw InputError(Diagnostic{.key = "particles.forces",
                                    .line = line_of(table, "forces"),
                                    .message = "\"basset_history\" is not available for droplets yet",
                                    .docs = DROPLET_DOCS});
    }
    if (motion.thermophoresis) {
        throw InputError(Diagnostic{.key = "particles.forces",
                                    .line = line_of(table, "forces"),
                                    .message = "\"thermophoresis\" is for solid particles; droplets do not have it yet",
                                    .fix = "Remove \"thermophoresis\" from forces",
                                    .docs = DROPLET_DOCS});
    }
    for (const char * key : {"density", "specific_heat"}) {
        if (contains_optional(table, key)) {
            throw InputError(Diagnostic{.key = std::string("particles.") + key,
                                        .line = line_of(table, key),
                                        .message = "is a property of the liquid for droplets",
                                        .fix = std::string("Give it in [particles.liquid]"),
                                        .docs = DROPLET_DOCS});
        }
    }
    return drop;
}

const std::string BREAKUP_DOCS = "docs/guide/particles.md#secondary-breakup";

/** @brief [particles.breakup] of droplets of the liquid of drop at temperature T. */
particles::Breakup read_breakup(const Input & table, const particles::Droplet & drop, const double T) {
    particles::Breakup b;
    if (!contains_optional(table, "breakup")) return b;
    const Input & t = table.at("breakup");
    const std::vector<std::string> flashes = {"none", "senda"};
    record_options("particles.breakup.flash", flashes);
    const std::string flash = find_value_or<std::string>(t, "flash", "none");
    if (std::find(flashes.begin(), flashes.end(), flash) == flashes.end()) {
        throw not_accepted(t, "particles.breakup.flash", flash, flashes);
    }
    b.flash = flash == "senda" ? particles::FlashBreakup::SENDA : particles::FlashBreakup::NONE;
    const std::vector<std::string> models = {"kh_rt", "none", "tab"};
    record_options("particles.breakup.model", models);
    if (!contains_optional(t, "model") && b.flash == particles::FlashBreakup::NONE) {
        throw missing_key(t, "particles.breakup.model");
    }
    const std::string model = find_value_or<std::string>(t, "model", "none");
    if (std::find(models.begin(), models.end(), model) == models.end()) {
        throw not_accepted(t, "particles.breakup.model", model, models);
    }
    b.model = model == "tab"     ? particles::BreakupModel::TAB
              : model == "kh_rt" ? particles::BreakupModel::KH_RT
                                 : particles::BreakupModel::NONE;
    const auto constant = [&](const char * key, double & value, const double below) {
        value = static_cast<double>(find_real_or(t, key, dim::none, static_cast<rtype>(value)));
        if (!(value > 0.0) || !(value < below)) {
            throw InputError(Diagnostic{.key = std::string("particles.breakup.") + key, .line = line_of(t, key),
                                        .message = std::isfinite(below) ? "must be between 0 and 1" : "must be positive",
                                        .docs = BREAKUP_DOCS});
        }
    };
    const double any = std::numeric_limits<double>::infinity();
    if (b.model == particles::BreakupModel::TAB) {
        b.seed = find_value_or<uint64_t>(t, "seed", 0);
    } else if (b.model == particles::BreakupModel::KH_RT) {
        constant("B0", b.B0, any);
        constant("B1", b.B1, any);
        constant("C_RT", b.C_RT, any);
        constant("C_tau", b.C_tau, any);
        constant("shed_fraction", b.shed_fraction, 1.0);
    }
    if (b.flash != particles::FlashBreakup::NONE) constant("void_fraction", b.void_fraction, 1.0);
    if (b.model == particles::BreakupModel::NONE) return b;
    const particles::Liquid & l = drop.liquid;
    for (const auto & [key, value] : {std::pair<const char *, double>{"surface_tension", l.surface_tension_at(T)},
                                      std::pair<const char *, double>{"viscosity", l.viscosity_at(T)}}) {
        if (!(value > 0.0)) {
            throw InputError(Diagnostic{.key = "particles.breakup",
                                        .line = line_of(t),
                                        .message = "needs the liquid's " + std::string(key),
                                        .fix = "Give " + std::string(key) + " in [particles.liquid], or a named fluid",
                                        .docs = BREAKUP_DOCS});
        }
    }
    return b;
}

/**
 * @brief The owned cell of mesh that contains each particle at positions x (N_DIM per particle), -1 where another
 *        rank owns it or no cell of the mesh does; outside lists the particles no cell contains (collective).
 */
std::vector<int32_t> relocated_cells(const Mesh & mesh, const std::vector<double> & x, std::vector<size_t> & outside) {
    std::vector<Point> points(x.size() / N_DIM);
    for (size_t k = 0; k < points.size(); k++) {
        for (size_t d = 0; d < N_DIM; d++) points[k][d] = x[N_DIM * k + d];
    }
    std::vector<uint8_t> contained;
    std::vector<int32_t> cells = locate_points(mesh, points, &contained);
    for (size_t k = 0; k < points.size(); k++) {
        if (contained[k]) continue;
        cells[k] = -1;
        outside.push_back(k);
    }
    return cells;
}

} // namespace

Particles::Start Particles::read_settings(const Input & input, region::Regions & regions, const Euler * gas,
                                          const MixtureModel * mixture) {
    const Input & table = input.at("particles");
    record_options("particles.type", {"droplet", "solid", "tracer"});
    const std::string type = find_value<std::string>(table, "type");
    if (type != "tracer" && type != "solid" && type != "droplet") {
        throw not_accepted(table, "particles.type", type, {"droplet", "solid", "tracer"});
    }
    is_droplet = type == "droplet";
    is_solid = type == "solid" || is_droplet;
    R = gas ? static_cast<double>(gas->R) : 0.0;
    Start start;
    if (is_droplet) {
        droplet = read_droplet(input, table, mixture, vapor_name, liquid_tables);
        solid = droplet.motion;
        if (contains_optional(table, "velocity")) {
            const std::vector<rtype> v = read_vector(table, "velocity", dim::velocity);
            FOR_I_DIM start.v[i] = v[i];
            start.v_given = true;
        }
        if (!contains_optional(table, "temperature")) throw missing_key(table, "particles.temperature");
        start.T = positive(table, "temperature", dim::temperature);
        start.T_given = true;
        if (!(static_cast<double>(start.T) < droplet.liquid.critical_temperature)) {
            throw InputError(Diagnostic{.key = "particles.temperature",
                                        .line = line_of(table, "temperature"),
                                        .message = "is at or above the liquid's critical temperature",
                                        .docs = DROPLET_DOCS});
        }
        const rtype d_min = find_real_or(table, "minimum_diameter", dim::length, 1e-2_r * solid.diameter);
        if (!(d_min > 0.0_r) || !(d_min < solid.diameter)) {
            throw InputError(Diagnostic{.key = "particles.minimum_diameter",
                                        .line = line_of(table, "minimum_diameter"),
                                        .message = "must be positive and below the diameter",
                                        .docs = DROPLET_DOCS});
        }
        minimum_diameter = static_cast<double>(d_min);
        droplet.minimum_mass = droplet.mass_of(static_cast<double>(d_min), static_cast<double>(start.T));
        breakup = read_breakup(table, droplet, static_cast<double>(start.T));
    } else if (is_solid) {
        solid = read_solid(input, table, gas);
        heated = solid.heated();
        if (contains_optional(table, "velocity")) {
            const std::vector<rtype> v = read_vector(table, "velocity", dim::velocity);
            FOR_I_DIM start.v[i] = v[i];
            start.v_given = true;
        }
        if (contains_optional(table, "temperature")) {
            if (!heated) {
                throw InputError(Diagnostic{.key = "particles.temperature",
                                            .line = line_of(table, "temperature"),
                                            .message = "is the temperature of particles with heat transfer",
                                            .fix = "Give specific_heat, or remove temperature",
                                            .docs = SOLID_DOCS});
            }
            start.T = positive(table, "temperature", dim::temperature);
            start.T_given = true;
        }
    }
    record_options("particles.coupling", {"one-way", "two-way", "four-way"});
    const std::string coupling = find_value_or<std::string>(table, "coupling", "one-way");
    if (coupling != "one-way" && coupling != "two-way" && coupling != "four-way") {
        throw not_accepted(table, "particles.coupling", coupling, {"one-way", "two-way", "four-way"});
    }
    coupled = coupling != "one-way";
    if (coupled && !is_solid) {
        throw InputError(Diagnostic{.key = "particles.coupling",
                                    .line = line_of(table, "coupling"),
                                    .message = "\"" + coupling + "\" is for solid particles; tracers are massless and do "
                                               "not act on the gas",
                                    .fix = "Set type = \"solid\", or remove coupling",
                                    .docs = COUPLING_DOCS});
    }
    if (coupling == "four-way") {
        if (is_droplet) {
            throw InputError(Diagnostic{.key = "particles.coupling",
                                        .line = line_of(table, "coupling"),
                                        .message = "\"four-way\" is for solid particles: the volume of evaporating "
                                                   "droplets is not deposited yet",
                                        .fix = "Set coupling = \"two-way\"",
                                        .docs = COLLISION_DOCS});
        }
        solid.four_way = true;
        granular.close_packing = find_real_or(table, "close_packing", dim::none, granular.close_packing);
        if (!(granular.close_packing > 0.0_r && granular.close_packing < 1.0_r)) {
            throw InputError(Diagnostic{.key = "particles.close_packing",
                                        .line = line_of(table, "close_packing"),
                                        .message = "must be between 0 and 1",
                                        .docs = COLLISION_DOCS});
        }
        granular.pressure = find_real_or(table, "granular_pressure", dim::pressure, granular.pressure);
        if (!(granular.pressure > 0.0_r) || !std::isfinite(granular.pressure)) {
            throw InputError(Diagnostic{.key = "particles.granular_pressure",
                                        .line = line_of(table, "granular_pressure"),
                                        .message = "must be positive",
                                        .docs = COLLISION_DOCS});
        }
        granular.exponent = find_real_or(table, "granular_exponent", dim::none, granular.exponent);
        if (!(granular.exponent >= 1.0_r) || !std::isfinite(granular.exponent)) {
            throw InputError(Diagnostic{.key = "particles.granular_exponent",
                                        .line = line_of(table, "granular_exponent"),
                                        .message = "must be at least 1",
                                        .docs = COLLISION_DOCS});
        }
    }
    if (is_solid) {
        // In 2D a parcel stands for particles per unit depth
        if (contains_optional(table, "weight")) {
            weight = positive(table, "weight", N_DIM == 3 ? dim::none : dim::of(0, -1, 0));
        }
        start.deposition_width = find_real_or(table, "deposition_width", dim::length, 0.0_r);
        if (!(start.deposition_width >= 0.0_r) || !std::isfinite(start.deposition_width)) {
            throw InputError(Diagnostic{.key = "particles.deposition_width",
                                        .line = line_of(table, "deposition_width"),
                                        .message = "must be 0 (each particle's own cell) or positive",
                                        .docs = COUPLING_DOCS});
        }
        solid.energy_state = coupled && heated;
        filtered_gas = find_value_or<bool>(table, "volume_filtered", false);
        if (filtered_gas) {
            const auto refuse = [&](const std::string & message, const std::string & fix) {
                return InputError(Diagnostic{.key = "particles.volume_filtered",
                                             .line = line_of(table, "volume_filtered"),
                                             .message = message,
                                             .fix = fix,
                                             .docs = FILTERED_DOCS});
            };
            if (!coupled) {
                throw refuse("needs two-way coupling: the particles' volume is taken from the gas",
                             "Set coupling = \"two-way\"");
            }
            if (is_droplet) {
                throw refuse("is for solid particles: the volume of evaporating droplets is not filtered yet",
                             "Remove volume_filtered");
            }
            if (!(start.deposition_width > 0.0_r)) {
                throw refuse("needs a deposition_width: the gas fraction must be smooth on the mesh, not jump as a "
                             "particle changes cell",
                             "Set deposition_width to a few cell sizes");
            }
            // The gas pushes on the particles' volume through its pressure gradient, and they on it through p grad alpha
            solid.pressure_gradient = true;
            solid.volume_filtered = true;
        }
    }
    start.first_quantity = is_droplet ? N_DIM + particles::Droplet::N_VALUES
                                    : is_solid ? 2 * N_DIM + (heated ? 1 : 0)
                                               : N_DIM;
    // Subgrid dispersion of the seeds, the injectors' default, and of each injector
    seeds_dispersed = find_value_or<bool>(table, "subgrid_dispersion", false);
    std::string dispersed_key = seeds_dispersed ? "particles.subgrid_dispersion" : "";
    size_t dispersed_line = line_of(table, "subgrid_dispersion");
    if (contains_optional(table, "injectors")) {
        const auto entries = find_value<std::vector<Input>>(table, "injectors");
        for (size_t j = 0; j < entries.size(); j++) {
            if (find_value_or<bool>(entries[j], "subgrid_dispersion", seeds_dispersed) && dispersed_key.empty()) {
                dispersed_key = "particles.injectors[" + std::to_string(j) + "].subgrid_dispersion";
                dispersed_line = line_of(entries[j], "subgrid_dispersion");
            }
        }
    }
    dispersion_column = 0;
    if (!dispersed_key.empty()) {
        if (is_solid) {
            throw InputError(Diagnostic{.key = dispersed_key,
                                        .line = dispersed_line,
                                        .message = "is for tracers in this version: inertial particles need the "
                                                   "subgrid velocity seen along their own paths",
                                        .fix = "Use type = \"tracer\", or remove subgrid_dispersion",
                                        .docs = DISPERSION_DOCS});
        }
        if (!input.contains("les")) {
            throw InputError(Diagnostic{.key = dispersed_key,
                                        .line = dispersed_line,
                                        .message = "needs an explicit subgrid model: it is driven by the eddy viscosity "
                                                   "of [les]",
                                        .fix = "Add [les], or remove subgrid_dispersion",
                                        .docs = DISPERSION_DOCS});
        }
        dispersion_column = start.first_quantity;
        start.first_quantity += N_DIM + 1;
        dispersion.seed = find_value_or<uint64_t>(table, "seed", 0);
        dispersion.Sc_t = static_cast<double>(LES::from_input(input, true).Sc_t);
    }
    sort_interval = find_value_or<uint64_t>(table, "sort_interval", 10);
    quantities.init(table, regions, start.first_quantity, R > 0.0 || is_droplet);
    probes.init(table, regions, quantities);
    return start;
}

void Particles::read(const Input & input, region::Regions & regions, const Euler * gas, const MixtureModel * mixture) {
    read_settings(input, regions, gas, mixture);
    const Input & table = input.at("particles");
    wall_entries(table);
    crossing_entries(table, regions);
    trajectory_entries(table, regions);
    ::seed_points(table, contains_optional(table, "injectors"));
    find_optional<uint64_t>(table, "capacity", "room for every particle on every rank");
}

void Particles::init(const Input & input, std::shared_ptr<const Mesh> mesh_in, const BoundaryData & boundaries,
                     const Distribution * distribution, const RestartArrays * restart, const bool relocate,
                     region::Regions & regions,
                     const Euler * gas, const MixtureModel * mixture, Kokkos::View<rtype **, Kokkos::LayoutRight> gas_scalars,
                     const double t_begin, const double t_end) {
    mesh = std::move(mesh_in);
    mesh->require_no_polyhedra("[particles]");
    const Input & table = input.at("particles");
    distributed = distribution != nullptr;
    const Start start = read_settings(input, regions, gas, mixture);
    if (is_droplet) scalars = gas_scalars;
    const std::array<rtype, N_DIM> v_seed = start.v;
    const rtype T_seed = start.T;
    const bool v_given = start.v_given, T_given = start.T_given;
    const uint32_t first_quantity = start.first_quantity;
    const rtype deposition_width = start.deposition_width;
    width = first_quantity + quantities.n_integrated();
    const uint32_t n_aux = aux_width(), n_quantity_aux = quantities.n_aux();
    n_owned = mesh->n_owned();

    // What a particle does at each face
    const uint32_t n_faces = mesh->n_faces;
    Kokkos::View<uint8_t *> action("particle_face_action", n_faces);
    {
        auto h_action = Kokkos::create_mirror_view(action);
        auto h_face_bc = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), boundaries.face_bc);
        auto h_bcs = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), boundaries.bcs);
        for (uint32_t f = 0; f < n_faces; f++) {
            if (mesh->h_cells_of_face(f, 1) >= 0) {
                h_action(f) = particles::CROSS;
                continue;
            }
            const int32_t b = f < h_face_bc.extent(0) ? h_face_bc(f) : -1;
            if (b < 0) {
                h_action(f) = particles::LOST;
                continue;
            }
            const BoundaryCondition & bc = h_bcs(static_cast<uint32_t>(b));
            if (bc.is_wall() || bc.type == BoundaryType::SYMMETRY) {
                h_action(f) = particles::REFLECT;
            } else if (bc.type == BoundaryType::PARTITION) {
                h_action(f) = particles::LOST;
            } else {
                h_action(f) = particles::EXIT;
            }
        }
        read_walls(table, h_action);
        Kokkos::deep_copy(action, h_action);
    }
    walker = Walker{mesh->offsets_faces_of_cell, mesh->faces_of_cell, mesh->cells_of_face, mesh->face_normals,
                    mesh->face_coords,           mesh->cell_volume,   mesh->face_shift,    mesh->periodic_maps(),
                    action};

    // Cells and owners
    global_cell.resize(mesh->n_cells);
    for (uint32_t c = 0; c < mesh->n_cells; c++) {
        global_cell[c] = distributed ? distribution->global_cell[c] : mesh->h_global_cell(c);
    }
    halo_owner.assign(mesh->n_cells - n_owned, -1);
    if (distributed) {
        for (size_t r = 0; r < distribution->neighbors.size(); r++) {
            for (const uint32_t c : distribution->recv_cells[r]) halo_owner[c - n_owned] = distribution->neighbors[r];
        }
    }
    for (uint32_t c = 0; c < n_owned; c++) local_of_global.emplace(global_cell[c], c);

    // Before the injectors read their keys, which would refuse those of droplets first
    if (is_droplet && table.contains("injectors")) {
        throw InputError(Diagnostic{.key = "particles.injectors",
                                    .line = line_of(table, "injectors"),
                                    .message = "are not available for droplets yet",
                                    .fix = "Seed the droplets with points or a lattice",
                                    .docs = DROPLET_DOCS});
    }
    n_props = is_solid ? 2 + breakup.n_state() : 0;
    default_diameter = solid.diameter;
    {
        particles::Injectors::Defaults defaults;
        particles::SizeDistribution diameter;
        defaults.solid = is_solid;
        defaults.heated = heated;
        if (is_solid && solid.diameter > 0.0_r) {
            diameter.log_d = {static_cast<double>(solid.diameter)};
            diameter.cdf = {1.0};
            diameter.mean_d = static_cast<double>(solid.diameter);
            diameter.mean_d2 = diameter.mean_d * diameter.mean_d;
            diameter.mean_d3 = diameter.mean_d2 * diameter.mean_d;
            diameter.summary = "diameter " + logging::real(diameter.mean_d);
            defaults.diameter = &diameter;
        }
        defaults.density = solid.density;
        defaults.weight = weight;
        defaults.temperature_given = T_given;
        defaults.temperature = T_seed;
        defaults.dispersed = seeds_dispersed;
        injectors.init(table, *mesh, regions, global_cell, distributed, defaults);
    }
    const std::vector<Point> points = ::seed_points(table, injects());
    if (is_solid && !points.empty() && !(solid.diameter > 0.0_r)) {
        throw missing_key(table, "diameter", "Give the diameter of the seeded particles");
    }
    n_seeded = points.size();
    std::vector<uint64_t> new_ids;
    std::vector<uint32_t> new_cells;
    std::vector<rtype> new_values;  // persistent() per particle
    const rtype seed_mass = is_droplet ? static_cast<rtype>(droplet.mass_of(static_cast<double>(solid.diameter), static_cast<double>(T_seed))) : 0.0_r;
    const auto fresh = [&](const Point & p) {
        for (size_t d = 0; d < N_DIM; d++) new_values.push_back(static_cast<rtype>(p[d]));
        if (is_droplet) {
            rtype y[particles::Droplet::N_VALUES];
            droplet.values(static_cast<double>(seed_mass), v_seed.data(), static_cast<double>(T_seed), y);
            for (const rtype value : y) new_values.push_back(value);
        } else if (is_solid) {
            FOR_I_DIM new_values.push_back(v_seed[i]);
        }
        if (heated) new_values.push_back(solid.thermal_value(v_seed.data(), T_seed));
        if (dispersion_column > 0) {
            FOR_I_DIM new_values.push_back(0.0_r);
            new_values.push_back(seeds_dispersed ? 1.0_r : 0.0_r);
        }
        for (uint32_t k = first_quantity; k < width; k++) new_values.push_back(0.0_r);
        for (uint32_t j = 0; j < n_quantity_aux; j++) new_values.push_back(static_cast<rtype>(quantities.initial_aux(j)));
        for (uint32_t j = n_quantity_aux; j < n_aux; j++) new_values.push_back(0.0_r);
        if (is_solid) {
            new_values.push_back(solid.diameter);
            new_values.push_back(weight);
            for (uint32_t k = 0; k < breakup.n_state(); k++) new_values.push_back(0.0_r);
        }
    };
    std::array<uint64_t, 4> removed_before{0, 0, 0, 0};
    uint64_t draws_before = 0;
    const auto find_array = [&](const char * name) -> const std::vector<double> * {
        if (!restart) return nullptr;
        for (const auto & [key, values] : *restart) {
            if (key == name) return &values;
        }
        return nullptr;
    };
    uint64_t n_global = n_seeded;
    if (const std::vector<double> * restored_id = find_array("PARTICLE_ID")) {
        // Each particle goes to the rank owning its cell, with its position bit for bit
        const std::vector<double> * restored_cell = find_array("PARTICLE_CELL");
        const std::vector<double> * restored_x = find_array("PARTICLE_X");
        const std::vector<double> * restored_removed = find_array("PARTICLE_REMOVED");
        n_restored = restored_id->size();
        if (!restored_cell || !restored_x || !restored_removed || restored_cell->size() != n_restored ||
            restored_x->size() != N_DIM * n_restored || restored_removed->size() < 2 || restored_removed->size() > 4) {
            throw std::runtime_error("particles: the restart file's particle arrays are inconsistent.");
        }
        // Tracers continuing as solid particles start at the gas velocity
        const std::vector<double> * restored_v = is_solid ? find_array("PARTICLE_V") : nullptr;
        if (restored_v && restored_v->size() != N_DIM * n_restored) {
            throw std::runtime_error("particles: the restart file's particle velocities are inconsistent.");
        }
        start_v_at_gas = is_solid && !restored_v && !v_given;
        // Likewise particles that start transferring heat take the gas temperature
        const std::vector<double> * restored_T = heated ? find_array("PARTICLE_T") : nullptr;
        if (restored_T && restored_T->size() != n_restored) {
            throw std::runtime_error("particles: the restart file's particle temperatures are inconsistent.");
        }
        start_T_at_gas = heated && !restored_T && !T_given;
        // Two-way coupled particles continue their energies bit for bit (the temperature alone would round them)
        const std::vector<double> * restored_E = solid.energy_state && restored_T ? find_array("PARTICLE_E") : nullptr;
        if (restored_E && restored_E->size() != n_restored) {
            throw std::runtime_error("particles: the restart file's particle energies are inconsistent.");
        }
        // Diameters and weights of files written before injectors are those of [particles]
        const std::vector<double> * restored_d = is_solid && !is_droplet ? find_array("PARTICLE_D") : nullptr;
        const std::vector<double> * restored_w = is_solid ? find_array("PARTICLE_W") : nullptr;
        // The breakup state of the same model continues; another model's, or none, starts at rest
        const uint32_t n_breakup = breakup.n_state();
        const std::vector<double> * restored_b = n_breakup > 0 ? find_array("PARTICLE_BREAKUP") : nullptr;
        if (restored_b && restored_b->size() != size_t(n_breakup) * n_restored) restored_b = nullptr;
        if ((restored_d && restored_d->size() != n_restored) || (restored_w && restored_w->size() != n_restored)) {
            throw std::runtime_error("particles: the restart file's particle diameters or weights are inconsistent.");
        }
        if (is_solid && !is_droplet && !restored_d && n_restored > 0 && !(solid.diameter > 0.0_r)) {
            throw missing_key(table, "diameter", "The restart file has no diameters: give that of its particles");
        }
        // Droplets continue their momenta, energies and masses bit for bit; other particles start as droplets
        const std::vector<double> * restored_M = is_droplet ? find_array("PARTICLE_M") : nullptr;
        const std::vector<double> * restored_P = restored_M ? find_array("PARTICLE_P") : nullptr;
        const std::vector<double> * restored_DE = restored_M ? find_array("PARTICLE_E") : nullptr;
        if (restored_M && (restored_M->size() != n_restored || !restored_P || restored_P->size() != N_DIM * n_restored ||
                           !restored_DE || restored_DE->size() != n_restored)) {
            throw std::runtime_error("particles: the restart file's droplet arrays are inconsistent.");
        }
        // Subgrid velocities continue; particles of a file without them start at rest, the seeds' setting
        const std::vector<double> * restored_usgs = dispersion_column > 0 ? find_array("PARTICLE_U_SGS") : nullptr;
        const std::vector<double> * restored_dispersed = restored_usgs ? find_array("PARTICLE_SGS") : nullptr;
        const std::vector<double> * restored_draws = restored_usgs ? find_array("PARTICLE_SGS_DRAWS") : nullptr;
        if (restored_usgs && (restored_usgs->size() != N_DIM * n_restored || !restored_dispersed ||
                              restored_dispersed->size() != n_restored || !restored_draws || restored_draws->size() != 1)) {
            throw std::runtime_error("particles: the restart file's subgrid velocities are inconsistent.");
        }
        if (restored_draws) draws_before = static_cast<uint64_t>((*restored_draws)[0]);
        // Quantities the file has continue; others start afresh
        std::vector<const std::vector<double> *> restored_q(quantities.size(), nullptr);
        for (uint32_t q = 0; q < quantities.size(); q++) {
            const std::string key = "PARTICLE_Q_" + quantities.names()[q];
            restored_q[q] = find_array(key.c_str());
            // Restart files from before quantity names were uppercase hold them as given
            for (const auto & [name, values] : *restart) {
                if (restored_q[q]) break;
                const auto same_upper = [](char a, char b) { return std::toupper(static_cast<unsigned char>(a)) == b; };
                if (std::equal(name.begin(), name.end(), key.begin(), key.end(), same_upper)) restored_q[q] = &values;
            }
            if (restored_q[q] && restored_q[q]->size() != n_restored) {
                throw std::runtime_error("particles: the restart file's quantity " + quantities.names()[q] +
                                         " is inconsistent.");
            }
        }
        // The history of the Basset force continues if the file has it, else starts at the first step
        const uint32_t n_history = solid.n_history();
        const std::vector<double> * restored_history = n_history > 0 ? find_array("PARTICLE_HISTORY") : nullptr;
        if (restored_history && restored_history->size() != size_t(n_history) * n_restored) {
            throw std::runtime_error("particles: the restart file's particle histories are inconsistent.");
        }
        // Particles of another mesh go to the cells of this one that contain them; those outside it are lost
        std::vector<size_t> outside;
        const std::vector<int32_t> relocated = relocate ? relocated_cells(*mesh, *restored_x, outside) : std::vector<int32_t>{};
        if (!outside.empty()) {
            std::string at;
            for (size_t d = 0; d < N_DIM; d++) at += (d ? ", " : "") + logging::real((*restored_x)[N_DIM * outside[0] + d]);
            logging::warning(diagnostic_code::PARTICLES_OUTSIDE,
                             logging::count(outside.size(), "particle") + " of the restart file's " +
                                 std::to_string(n_restored) + " are outside the mesh and counted as lost (the first, id " +
                                 std::to_string(static_cast<uint64_t>((*restored_id)[outside[0]])) + ", at (" + at + "))");
        }
        for (uint64_t k = 0; k < n_restored; k++) {
            uint32_t c = 0;
            if (relocate) {
                if (relocated[k] < 0) continue;
                c = static_cast<uint32_t>(relocated[k]);
            } else {
                const auto local = local_of_global.find(static_cast<uint64_t>((*restored_cell)[k]));
                if (local == local_of_global.end()) continue;
                c = local->second;
            }
            new_ids.push_back(static_cast<uint64_t>((*restored_id)[k]));
            new_cells.push_back(c);
            Point p{};
            for (size_t d = 0; d < N_DIM; d++) p[d] = (*restored_x)[N_DIM * k + d];
            const size_t at = new_values.size();
            fresh(p);
            if (is_droplet) {
                rtype * y = &new_values[at + N_DIM];
                if (restored_M) {
                    for (size_t d = 0; d < N_DIM; d++) y[particles::Droplet::MOMENTUM + d] = static_cast<rtype>((*restored_P)[N_DIM * k + d]);
                    y[particles::Droplet::ENERGY] = static_cast<rtype>((*restored_DE)[k]);
                    y[particles::Droplet::MASS] = static_cast<rtype>((*restored_M)[k]);
                } else if (restored_v) {
                    rtype v[N_DIM];
                    for (size_t d = 0; d < N_DIM; d++) v[d] = static_cast<rtype>((*restored_v)[N_DIM * k + d]);
                    droplet.values(static_cast<double>(seed_mass), v, static_cast<double>(T_seed), y);
                }
            } else if (restored_v) {
                for (size_t d = 0; d < N_DIM; d++) new_values[at + N_DIM + d] = static_cast<rtype>((*restored_v)[N_DIM * k + d]);
            }
            if (restored_E) {
                new_values[at + 2 * N_DIM] = static_cast<rtype>((*restored_E)[k]);
            } else if (restored_T) {
                new_values[at + 2 * N_DIM] = solid.thermal_value(&new_values[at + N_DIM], static_cast<rtype>((*restored_T)[k]));
            }
            if (restored_usgs) {
                for (size_t d = 0; d < N_DIM; d++) {
                    new_values[at + dispersion_column + d] = static_cast<rtype>((*restored_usgs)[N_DIM * k + d]);
                }
                new_values[at + dispersion_column + N_DIM] = static_cast<rtype>((*restored_dispersed)[k]);
            }
            if (restored_d) new_values[at + width + n_aux] = static_cast<rtype>((*restored_d)[k]);
            if (restored_w) new_values[at + width + n_aux + 1] = static_cast<rtype>((*restored_w)[k]);
            for (uint32_t j = 0; restored_b && j < n_breakup; j++) {
                new_values[at + width + n_aux + 2 + j] = static_cast<rtype>((*restored_b)[size_t(n_breakup) * k + j]);
            }
            for (uint32_t q = 0; q < quantities.size(); q++) {
                if (!restored_q[q]) continue;
                const particles::QuantitySpec & spec = quantities.spec(q);
                const bool integrated = spec.kind == particles::Accumulate::INTEGRAL ||
                                        spec.kind == particles::Accumulate::WINDING;
                new_values[at + (integrated ? spec.column : width + spec.column)] = static_cast<rtype>((*restored_q[q])[k]);
            }
            if (restored_history) {
                for (uint32_t j = 0; j < n_history; j++) {
                    new_values[at + width + n_quantity_aux + j] = static_cast<rtype>((*restored_history)[size_t(n_history) * k + j]);
                }
            }
        }
        if (!distributed || comm::is_root()) {
            for (size_t k = 0; k < restored_removed->size(); k++) removed_before[k] = static_cast<uint64_t>((*restored_removed)[k]);
            removed_before[1] += outside.size();  // lost
        }
        n_global = n_restored;
        uint64_t first_id = n_seeded;
        for (const double i : *restored_id) first_id = std::max(first_id, static_cast<uint64_t>(i) + 1);
        injectors.restore(restart, first_id);
    } else {
        injectors.restore(nullptr, n_seeded);
        // Seeds: each point goes to the rank owning the cell that holds it
        start_v_at_gas = is_solid && !v_given;
        start_T_at_gas = heated && !T_given;
        std::vector<uint8_t> contained;
        const std::vector<int32_t> located = locate_points(*mesh, points, &contained);
        for (size_t p = 0; p < points.size(); p++) {
            if (!contained[p]) {
                std::string at;
                for (size_t d = 0; d < N_DIM; d++) at += (d ? ", " : "") + logging::real(points[p][d]);
                throw InputError(Diagnostic{.key = "particles",
                                            .line = line_of(table),
                                            .message = "seed point " + std::to_string(p) + " (" + at +
                                                       ") is outside the mesh",
                                            .fix = "Move the point inside the domain",
                                            .docs = "docs/guide/particles.md"});
            }
        }
        for (size_t p = 0; p < points.size(); p++) {
            if (located[p] < 0) continue;
            new_ids.push_back(p);
            new_cells.push_back(static_cast<uint32_t>(located[p]));
            fresh(points[p]);
        }
    }
    const uint64_t n_local = new_ids.size();
    // Every rank can hold every particle unless told otherwise, the injected ones included: migration never runs out
    // of slots
    const std::optional<uint64_t> asked =
        find_optional<uint64_t>(table, "capacity", "room for every particle on every rank");
    if (asked == 0u) {
        throw InputError(Diagnostic{.key = "particles.capacity",
                                    .line = line_of(table, "capacity"),
                                    .message = "must be positive",
                                    .fix = "Leave capacity out for room for every particle on every rank (before "
                                           "0.12.0, 0 meant that)"});
    }
    if (!asked && injects() && !std::isfinite(t_end) && injectors.endless()) {
        throw InputError(Diagnostic{.key = "particles.capacity",
                                    .line = line_of(table),
                                    .message = "cannot be sized from the injectors: an injector has no end and the run "
                                               "no t_stop",
                                    .fix = "Give capacity (particles per rank), an end to the injectors, or [run] t_stop",
                                    .docs = "docs/guide/particles.md#injectors"});
    }
    const double expected = static_cast<double>(n_global) + injectors.parcels(t_begin, t_end);
    if (!asked && expected > double(std::numeric_limits<int32_t>::max())) {
        throw InputError(Diagnostic{.key = "particles.capacity",
                                    .line = line_of(table),
                                    .message = "would hold the " + logging::real(expected) +
                                               " particles the injectors emit over the run, more than a rank can",
                                    .fix = "Give capacity (particles per rank): with particles that leave the domain, "
                                           "the most that are in it at once",
                                    .docs = "docs/guide/particles.md#injectors"});
    }
    // Kelvin-Helmholtz stripping sheds at most 1 / shed_fraction child parcels per parcel
    const double per_parcel =
        breakup.model == particles::BreakupModel::KH_RT ? 1.0 + std::floor(1.0 / breakup.shed_fraction) : 1.0;
    const uint64_t n_slots = asked.value_or(std::max<uint64_t>(static_cast<uint64_t>(expected * per_parcel), 1));
    if (n_slots < n_local) {
        throw InputError(Diagnostic{.key = "particles.capacity",
                                    .line = line_of(table, "capacity"),
                                    .message = "is below the " + std::to_string(n_local) + " particles on rank " +
                                               std::to_string(comm::rank()),
                                    .fix = "Raise it, or leave it out (every rank then holds every particle)"});
    }
    if (n_slots * width > uint64_t(std::numeric_limits<int32_t>::max())) {
        throw InputError("particles.capacity: at most " + std::to_string(std::numeric_limits<int32_t>::max() / width) +
                         " particles per rank.");
    }
    capacity = static_cast<uint32_t>(n_slots);

    x = ParticleView("particle_x", n_values());
    id = Kokkos::View<uint64_t *>("particle_id", capacity);
    cell = Kokkos::View<uint32_t *>("particle_cell", capacity);
    n_removed = Kokkos::View<uint64_t[4]>("particle_removed");
    point_cell = Kokkos::View<uint32_t *>("particle_point_cell", capacity);
    offsets = Kokkos::View<rtype *[N_DIM]>("particle_offsets", capacity);
    W_point = Kokkos::View<rtype *[N_CONSERVATIVE]>("particle_W", capacity);
    if (is_solid && solid.reads_gradients()) {
        G_point = Kokkos::View<rtype *[N_CONSERVATIVE][N_DIM]>("particle_G", capacity);
        G_exact = Kokkos::View<uint8_t *>("particle_G_exact", capacity);
    }
    marked = Kokkos::View<uint32_t *>("particle_marked_cells", mesh->n_cells);
    aux = Kokkos::View<rtype **, Kokkos::LayoutRight>("particle_aux", capacity, n_aux);
    props = Kokkos::View<rtype **, Kokkos::LayoutRight>("particle_props", capacity, n_props);
    initial_aux = Kokkos::View<rtype *>("particle_initial_aux", n_aux);
    {
        auto h = Kokkos::create_mirror_view(initial_aux);
        for (uint32_t j = 0; j < n_aux; j++) h(j) = j < n_quantity_aux ? static_cast<rtype>(quantities.initial_aux(j)) : 0.0_r;
        Kokkos::deep_copy(initial_aux, h);
    }
    injectors.reserve(capacity);
    if (is_solid && injects()) at_gas = Kokkos::View<uint8_t *>("particle_at_gas", capacity);
    if (distributed) slots = Kokkos::View<uint32_t *>("particle_slots", capacity);
    if (is_solid) {
        const uint32_t n_start = is_droplet ? particles::Droplet::n_start() : solid.n_start();
        step_start = Kokkos::View<rtype **, Kokkos::LayoutRight>("particle_step_start", capacity, n_start);
        deposition.init(*mesh, walker, global_cell, capacity, 0, N_CONSERVATIVE, deposition_width, distributed);
        if (reads_gas_fraction()) {
            volume_deposit.init(*mesh, walker, global_cell, capacity, 0, 1, deposition_width, distributed);
            gas_fractions = State("particle_gas_fraction", mesh->n_cells, 0);
            gated::fill(gas_fractions.flow, 1.0_r);
        }
        if (four_way()) granular_forces = Kokkos::View<rtype *[N_DIM]>("particle_granular_forces", n_owned);
        if (filtered_gas) held_fractions = Kokkos::View<rtype *>("particle_held_gas_fraction", n_owned);
    }
    if (is_droplet) work = Kokkos::View<double **, Kokkos::LayoutRight>("particle_work", capacity, droplet.gas.n_species);
    if (breakup.model == particles::BreakupModel::KH_RT) {
        shedding = Kokkos::View<double *[2]>("particle_shedding", capacity);
        shed_list = Kokkos::View<uint32_t *>("particle_shed_list", capacity);
        shed_free = Kokkos::View<uint32_t *>("particle_shed_free", capacity);
        shed_counts = Kokkos::View<uint32_t[2]>("particle_shed_counts");
        shed_overflow = Kokkos::View<uint64_t>("particle_shed_overflow");
    }
    if (dispersion_column > 0) {
        dispersion_rates = Kokkos::View<rtype **, Kokkos::LayoutRight>("particle_dispersion_rates", capacity, 2 * N_DIM);
        dispersion_draws = Kokkos::View<uint64_t>("particle_dispersion_draws");
        h_dispersion_draws = mirrors(dispersion_draws);
        h_dispersion_draws() = draws_before;
        Kokkos::deep_copy(dispersion_draws, h_dispersion_draws);
    }
    h_id = mirrors(id);
    h_cell = mirrors(cell);
    h_x = mirrors(x);
    h_aux = mirrors(aux);
    h_props = mirrors(props);
    h_removed = mirrors(n_removed);

    Kokkos::deep_copy(h_id, EMPTY);
    Kokkos::deep_copy(h_cell, 0u);
    Kokkos::deep_copy(h_x, 0.0_r);
    for (uint32_t j = 0; j < n_quantity_aux; j++) {
        for (uint32_t s = 0; s < capacity; s++) h_aux(s, j) = static_cast<rtype>(quantities.initial_aux(j));
    }
    const uint32_t n_persistent = persistent();
    for (uint64_t k = 0; k < n_local; k++) {
        h_id(k) = new_ids[k];
        h_cell(k) = new_cells[k];
        const rtype * v = new_values.data() + n_persistent * k;
        for (uint32_t j = 0; j < width; j++) h_x(width * k + j) = v[j];
        for (uint32_t j = 0; j < n_aux; j++) h_aux(k, j) = v[width + j];
        for (uint32_t j = 0; j < n_props; j++) h_props(k, j) = v[width + n_aux + j];
    }
    for (uint32_t k = 0; k < 4; k++) h_removed(k) = removed_before[k];
    Kokkos::deep_copy(id, h_id);
    Kokkos::deep_copy(cell, h_cell);
    Kokkos::deep_copy(x, h_x);
    Kokkos::deep_copy(aux, h_aux);
    Kokkos::deep_copy(props, h_props);
    Kokkos::deep_copy(n_removed, h_removed);
    // Fluxes weigh parcels by one weight and mass, which injectors, droplets and restarts of them vary
    uniform_parcels = is_solid && !is_droplet && !injects();
    for (uint64_t k = 0; uniform_parcels && k < n_local; k++) {
        uniform_parcels = h_props(k, 0) == solid.diameter && h_props(k, 1) == weight;
    }
    if (distributed) uniform_parcels = comm::allreduce(uniform_parcels ? 1 : 0, comm::Op::MIN) == 1;
    init_crossings(input, table, regions);
    init_trajectories(input, table, regions, points);
    if (sort_interval > 0 && capacity > 0) {
        const size_t bytes = std::max({size_t(width) * sizeof(rtype), aux.extent(1) * sizeof(rtype),
                                       size_t(n_props) * sizeof(rtype), 3 * sizeof(double), sizeof(uint64_t)});
        cell_sort.init(mesh->n_cells, capacity, bytes);
        sort();
    }
}

void Particles::sort() {
    if (!cell_sort.initialized()) return;
    cell_sort.order(id, cell);
    cell_sort.apply(x.data(), width, width, 1, 0.0_r);
    const uint32_t n_aux = static_cast<uint32_t>(aux.extent(1));
    cell_sort.apply(aux.data(), n_aux, n_aux, 1, 0.0_r);
    cell_sort.apply(props.data(), n_props, n_props, 1, 0.0_r);
    if (at_gas.is_allocated()) cell_sort.apply(at_gas.data(), 1, 1, 1, uint8_t(0));
    if (crossing_id.is_allocated()) {
        cell_sort.apply(crossing_id.data(), 1, 1, 1, particles::EMPTY);
        cell_sort.apply(crossing_start.data(), 3, 1, crossing_start.stride(1), 0.0);
    }
    cell_sort.apply(cell.data(), 1, 1, 1, 0u);
    cell_sort.apply(id.data(), 1, 1, 1, particles::EMPTY);
}

bool Particles::in_cell_order() const {
    const bool ordered = particles::CellSort::in_order(id, cell);
    return distributed ? comm::allreduce(ordered ? 1 : 0, comm::Op::MIN) == 1 : ordered;
}

void Particles::evaluate_gas(const ParticleView & x_stage, Kokkos::View<rtype *[N_CONSERVATIVE]> W,
                             FaceReconstruction & reconstruction, const LSQVertexGradientFunctor & gradient,
                             Kokkos::View<rtype *[N_CONSERVATIVE][N_DIM]> gradients, const bool gradients_current) {
    const auto ids = id;
    const auto start = cell;
    const auto pc = point_cell;
    const auto off = offsets;
    const auto mark = marked;
    const auto xs = x_stage;
    const uint32_t w = width;
    const auto cell_coords = mesh->cell_coords;
    gated::parallel_for("particle_offsets", capacity, KOKKOS_LAMBDA(const uint32_t s) {
        if (ids(s) == EMPTY) {
            pc(s) = 0;
            FOR_I_DIM off(s, i) = 0.0_r;
            return;
        }
        const uint32_t c = start(s);
        pc(s) = c;
        FOR_I_DIM off(s, i) = xs(w * s + i) - cell_coords(c, i);
        if (!gradients_current) Kokkos::atomic_store(&mark(c), 1u);
    });
    if (!gradients_current) {
        const LSQVertexGradientFunctor grad = gradient;
        gated::parallel_for("particle_gradients", n_owned, KOKKOS_LAMBDA(const uint32_t c) {
            if (mark(c) == 0) return;
            mark(c) = 0;
            grad(c);
        });
    }
    // The cell's linear least-squares fit, or its W where that is inadmissible, and the fit's gradient
    const auto Wp = W_point;
    const auto Gp = G_point;
    const bool with_gradients = Gp.extent(0) > 0;
    gated::parallel_for("particle_linear_W", capacity, KOKKOS_LAMBDA(const uint32_t s) {
        const uint32_t c = pc(s);
        rtype Wq[N_CONSERVATIVE];
        FOR_I_CONSERVATIVE {
            Wq[i] = W(c, i);
            for (uint8_t d = 0; d < N_DIM; d++) Wq[i] += gradients(c, i, d) * off(s, d);
        }
        const bool admissible = Wq[0] > 0.0_r && Wq[N_DIM + 1] > 0.0_r;
        FOR_I_CONSERVATIVE Wp(s, i) = admissible ? Wq[i] : W(c, i);
        if (with_gradients) FOR_I_CONSERVATIVE for (uint8_t d = 0; d < N_DIM; d++) Gp(s, i, d) = gradients(c, i, d);
    });
    if (with_gradients) {
        reconstruction.point_gradients(W, pc, off, Wp, Gp, G_exact, false, false);
    } else {
        reconstruction.point_values(W, pc, off, Wp, false, false);
    }
}

void Particles::velocity(const ParticleView & x_stage, const ParticleView & dxdt, Kokkos::View<rtype *[N_CONSERVATIVE]> W,
                         FaceReconstruction & reconstruction, const LSQVertexGradientFunctor & gradient,
                         Kokkos::View<rtype *[N_CONSERVATIVE][N_DIM]> gradients, const bool gradients_current,
                         const bool first_stage, const Kokkos::View<rtype> & time, const rtype dt,
                         const rtype * dt_device) {
    if (capacity == 0) return;
    evaluate_gas(x_stage, W, reconstruction, gradient, gradients, gradients_current);
    const auto ids = id;
    const auto xs = x_stage;
    const auto a = aux;
    const auto Wp = W_point;
    const uint32_t w = width;
    const double gas_R = R;
    const bool timed = quantities.reads_time();
    const particles::QuantityFunctor q = quantities.functor();
    const bool observe = first_stage && q.size() > 0;
    const uint32_t n_aux = aux_width(), n_quantity_aux = quantities.n_aux();
    const bool inertia = is_solid, heat = heated, history = solid.history;
    const particles::Solid shared = solid;
    const auto Gp = G_point;
    const auto pc = point_cell;
    const auto start = step_start;
    const uint32_t n_start = static_cast<uint32_t>(step_start.extent(1));
    const bool two = coupled;
    const auto prop = props;
    const auto sources = deposition.slot_values();
    const bool drops = is_droplet;
    const particles::Droplet drop = droplet;
    const auto Y = scalars;
    const auto scratch = work;
    const double d_solid = is_solid ? static_cast<double>(solid.diameter) : Kokkos::Experimental::quiet_NaN_v<double>;
    const double rho_solid = is_solid ? static_cast<double>(solid.density) : Kokkos::Experimental::quiet_NaN_v<double>;
    const uint32_t dc = dispersion_column;
    const particles::SubgridDispersion sgs = dispersion;
    const auto sgs_rates = dispersion_rates;
    const auto draws = dispersion_draws;
    const auto mu_t = sgs_coefficients;
    const auto sgs_delta = sgs_width;
    const StateView alpha = gas_fractions.flow;
    const bool dense = this->dense();
    if (four_way()) granular_field(dt, dt_device);
    const auto f_s = granular_forces;
    gated::parallel_for("particle_rhs", capacity, KOKKOS_LAMBDA(const uint32_t s) {
        rtype * rate = dxdt.data() + size_t(w) * s;
        if (ids(s) == EMPTY) {
            for (uint32_t k = 0; k < w; k++) rate[k] = 0.0_r;
            return;
        }
        const rtype * values = xs.data() + size_t(w) * s;
        rtype Ws[N_CONSERVATIVE], v[N_DIM];
        double Tp = 0.0, T_gas = gas_R > 0.0 ? static_cast<double>(Wp(s, N_DIM + 1)) / (static_cast<double>(Wp(s, 0)) * gas_R)
                                             : Kokkos::Experimental::quiet_NaN_v<double>;
        double d = d_solid;
        FOR_I_CONSERVATIVE Ws[i] = Wp(s, i);
        if (inertia) {
            particles::Solid sphere = shared;
            sphere.diameter = prop(s, 0);
            const rtype parcel = prop(s, 1);
            rtype G[N_CONSERVATIVE * N_DIM] = {};
            if (Gp.extent(0) > 0) {
                FOR_I_CONSERVATIVE for (uint8_t k = 0; k < N_DIM; k++) G[i * N_DIM + k] = Gp(s, i, k);
            }
            const rtype step_dt = dt_device ? *dt_device : dt;
            rtype out[N_CONSERVATIVE];
            if (drops) {
                const rtype * Yc = &Y(pc(s), 0);
                drop.rates(Ws, G, Yc, values, values + N_DIM, step_dt, first_stage,
                           start.data() + size_t(n_start) * s, rate, &scratch(s, 0));
                drop.velocity(values + N_DIM, v);
                Tp = drop.temperature(values + N_DIM);
                T_gas = drop.gas_temperature(Ws, Yc);
                d = drop.diameter_of(static_cast<double>(values[N_DIM + particles::Droplet::MASS]), Tp);
                if (two) drop.exchange(values, values + N_DIM, rate, out);
            } else {
                if (dense) sphere.set_gas_fraction(alpha(pc(s), 0));
                if (sphere.four_way) FOR_I_DIM sphere.granular[i] = f_s(pc(s), i);
                sphere.rates(Ws, G, values, values + N_DIM, step_dt, first_stage, start.data() + size_t(n_start) * s,
                             rate, history ? a.data() + size_t(n_aux) * s + n_quantity_aux : nullptr,
                             history ? time() : 0.0_r);
                FOR_I_DIM v[i] = values[N_DIM + i];
                d = static_cast<double>(sphere.diameter);
                if (heat) Tp = static_cast<double>(sphere.temperature(values + N_DIM));
                if (two) sphere.exchange(values, values + N_DIM, rate, out, G);
            }
            if (two) FOR_I_CONSERVATIVE sources(s, i) = static_cast<double>(parcel * out[i]);
        } else {
            FOR_I_DIM v[i] = Ws[1 + i];
            if (dc > 0) {
                const bool dispersed = values[dc + N_DIM] != 0.0_r;
                // The subgrid velocity's and displacement's rates of the whole step, from its start
                if (dispersed && first_stage) {
                    const uint32_t c = pc(s);
                    const double h = static_cast<double>(dt_device ? *dt_device : dt);
                    double sigma2, T, z[2 * N_DIM], u0[N_DIM], u1[N_DIM], dx[N_DIM];
                    sgs.scales(static_cast<double>(mu_t(c, 0)) / static_cast<double>(W(c, 0)),
                               static_cast<double>(sgs_delta(c)), sigma2, T);
                    sgs.normals(ids(s), draws(), z);
                    FOR_I_DIM u0[i] = static_cast<double>(values[dc + i]);
                    particles::SubgridDispersion::advance(sigma2, T, h, u0, z, u1, dx);
                    FOR_I_DIM {
                        sgs_rates(s, i) = h > 0.0 ? static_cast<rtype>(dx[i] / h) : 0.0_r;
                        sgs_rates(s, N_DIM + i) = h > 0.0 ? static_cast<rtype>((u1[i] - u0[i]) / h) : 0.0_r;
                    }
                }
                FOR_I_DIM {
                    if (dispersed) v[i] += sgs_rates(s, i);
                    rate[dc + i] = dispersed ? sgs_rates(s, N_DIM + i) : 0.0_r;
                }
                rate[dc + N_DIM] = 0.0_r;
            }
            FOR_I_DIM rate[i] = v[i];
        }
        if (q.size() == 0) return;
        rtype * row = a.data() + size_t(n_aux) * s;
        const double t = timed ? static_cast<double>(time()) : 0.0;
        double vars[particles::MAX_VARIABLES];
        double material[particles::N_MATERIAL];
        drop.material(drops, rho_solid, Tp, material);
        particles::fill_base(vars, values, t, Ws, v, heat || drops ? &Tp : nullptr, T_gas, d, material);
        q.fill(vars, values, row, rate);
        if (observe) q.observe(vars, t, row);
    });
    if (first_stage && dc > 0) {
        gated::parallel_for("particle_dispersion_draw", 1, KOKKOS_LAMBDA(const int) { draws() += 1; });
    }
}

void Particles::set_subgrid(Kokkos::View<rtype *[3]> coefficients, Kokkos::View<rtype *> filter_width) {
    sgs_coefficients = coefficients;
    sgs_width = filter_width;
}

void Particles::couple(const ParticleView & x_stage, const State & rhs,
                       const std::function<void(const State &)> & exchange) {
    if (!coupled) return;
    deposition.deposit(id, cell, x_stage, width, exchange);
    const StateView q = deposition.result().flow;
    const StateView r = rhs.flow;
    const SpeciesView r_species = rhs.species;
    const auto V = mesh->cell_measure;
    const bool vapor = is_droplet;
    const uint32_t k_v = droplet.liquid.vapor;
    const StateView alpha = filtered_gas ? gas_fractions.flow : StateView();
    gated::parallel_for("particle_coupling", n_owned, KOKKOS_LAMBDA(const uint32_t c) {
        const rtype gas = alpha.extent(0) > 0 ? alpha(c, 0) * V(c) : V(c);
        FOR_I_CONSERVATIVE r(c, i) += q(c, i) / gas;
        if (vapor) r_species(c, k_v) += q(c, 0) / gas;
    });
}

namespace {

/** @brief The particles' volumes per slot into column 0 of a Deposition's values. */
void particle_volumes(const uint32_t capacity, const particles::Solid & solid,
                      const Kokkos::View<rtype **, Kokkos::LayoutRight> & prop,
                      const Kokkos::View<double **, Kokkos::LayoutRight> & values) {
    const particles::Solid shared = solid;
    gated::parallel_for("particle_volumes", capacity, KOKKOS_LAMBDA(const uint32_t s) {
        particles::Solid sphere = shared;
        sphere.diameter = prop(s, 0);
        values(s, 0) = static_cast<double>(prop(s, 1) * sphere.mass() / sphere.density);
    });
}

} // namespace

void Particles::deposit_gas_fraction(const ParticleView & x_stage, const std::function<void(const State &)> & exchange) {
    particle_volumes(capacity, solid, props, volume_deposit.slot_values());
    volume_deposit.deposit(id, cell, x_stage, width, exchange);
    const StateView q = volume_deposit.result().flow;
    const StateView alpha = gas_fractions.flow;
    const auto V = mesh->cell_measure;
    gated::parallel_for("particle_gas_fraction", n_owned, KOKKOS_LAMBDA(const uint32_t c) {
        alpha(c, 0) = 1.0_r - q(c, 0) / V(c);
    });
    exchange(gas_fractions);
}

void Particles::granular_field(const rtype dt, const rtype * dt_device) {
    const particles::GranularStress stress = granular;
    const rtype rho_p = solid.density;
    const StateView alpha = gas_fractions.flow;
    const auto out = granular_forces;
    const auto face_offsets = mesh->offsets_faces_of_cell;
    const auto cell_faces = mesh->faces_of_cell;
    const auto cells_of_face = mesh->cells_of_face;
    const auto normals = mesh->face_normals;
    const PeriodicMaps periodic = mesh->periodic_maps();
    const auto shift = mesh->face_shift;
    const auto V = mesh->cell_measure;
    gated::parallel_for("particle_granular_field", n_owned, KOKKOS_LAMBDA(const uint32_t c) {
        // Green-Gauss with the faces' harmonic mean stress, which vanishes beside a cell without particles, so that
        // the faces' forces cancel in pairs among the particles; the cell's own on a boundary: a wall holds them up
        rtype grad[N_DIM] = {};
        for (uint32_t k = face_offsets(c); k < face_offsets(c + 1); k++) {
            const uint32_t f = cell_faces(k);
            const int32_t c0 = cells_of_face(f, 0), c1 = cells_of_face(f, 1);
            const rtype tau0 = stress.stress(1.0_r - alpha(c0, 0));
            const rtype tau1 = c1 >= 0 ? stress.stress(1.0_r - alpha(c1, 0)) : tau0;
            const rtype tau = tau0 + tau1 > 0.0_r ? 2.0_r * tau0 * tau1 / (tau0 + tau1) : 0.0_r;
            const bool own = c0 == static_cast<int32_t>(c);
            rtype s[N_DIM];
            FOR_I_DIM s[i] = tau * normals(f, i);
            if (!own && periodic.rotated()) periodic.unrotate(shift(f), s);
            FOR_I_DIM grad[i] += own ? s[i] : -s[i];
        }
        // Over phi, floored where the stress is negligible, so that a stray particle is not flung
        const rtype phi = Kokkos::fmax(1.0_r - alpha(c, 0), 0.01_r);
        FOR_I_DIM out(c, i) = -grad[i] / (V(c) * phi);
        // The stress is explicit and stiff near close packing: within a step it moves a particle at most a
        // fraction of its cell, as an implicit stress would stop it there
        const rtype h = dt_device ? *dt_device : dt;
        if (h > 0.0_r) {
            const rtype size = N_DIM == 3 ? Kokkos::cbrt(V(c)) : Kokkos::sqrt(V(c));
            const rtype limit = particles::GRANULAR_STEP * size * rho_p / (h * h);
            rtype norm = 0.0_r;
            FOR_I_DIM norm += out(c, i) * out(c, i);
            norm = Kokkos::sqrt(norm);
            if (norm > limit) FOR_I_DIM out(c, i) *= limit / norm;
        }
    });
}

void Particles::hold_gas_fraction(const ParticleView & x_end, const std::function<void(const State &)> & exchange) {
    particle_volumes(capacity, solid, props, volume_deposit.slot_values());
    volume_deposit.deposit(id, cell, x_end, width, exchange);
    const StateView q = volume_deposit.result().flow;
    const auto held = held_fractions;
    const auto V = mesh->cell_measure;
    gated::parallel_for("particle_held_gas_fraction", n_owned, KOKKOS_LAMBDA(const uint32_t c) {
        held(c) = 1.0_r - q(c, 0) / V(c);
    });
}

void Particles::keep_gas(const State & state, const std::function<void(const State &)> & exchange) {
    deposit_gas_fraction(state.particles, exchange);
    const StateView alpha = gas_fractions.flow, U = state.flow;
    const auto held = held_fractions;
    gated::parallel_for("particle_keep_gas", n_owned, KOKKOS_LAMBDA(const uint32_t c) {
        const rtype scale = held(c) / alpha(c, 0);
        FOR_I_CONSERVATIVE U(c, i) *= scale;
    });
}

void Particles::add_gas_fraction_rate(const State & solution, const ParticleView & dxdt, const State & rhs,
                                      Kokkos::View<rtype *[N_CONSERVATIVE]> W,
                                      const std::function<void(const State &)> & exchange) {
    // The volume values are those deposit_gas_fraction() set at this stage
    volume_deposit.deposit(id, cell, solution.particles, width, exchange, dxdt);
    const StateView q = volume_deposit.result().flow;
    const StateView alpha = gas_fractions.flow;
    const StateView U = solution.flow, r = rhs.flow;
    const auto V = mesh->cell_measure;
    gated::parallel_for("particle_gas_fraction_rate", n_owned, KOKKOS_LAMBDA(const uint32_t c) {
        // d alpha / dt over alpha
        const rtype rate = -q(c, 0) / (V(c) * alpha(c, 0));
        FOR_I_CONSERVATIVE r(c, i) -= U(c, i) * rate;
        r(c, N_DIM + 1) -= W(c, N_DIM + 1) * rate;
    });
}

namespace {
using Rows = Kokkos::View<rtype **, Kokkos::LayoutRight>;

/** @brief Copy the child parcels breakup marked in shed into free slots; the parents keep the rest. */
void shed_into_free_slots(const uint32_t capacity, const uint32_t w, const uint32_t n_prop,
                          const Kokkos::View<uint64_t *> & ids, const Kokkos::View<uint32_t *> & cells,
                          const Kokkos::View<double *[2]> & shed, const Kokkos::View<uint32_t *> & list,
                          const Kokkos::View<uint32_t *> & free, const Kokkos::View<uint32_t[2]> & counts,
                          const Kokkos::View<uint64_t> & overflow, const ParticleView & xs, const Rows & ax,
                          const Rows & prop, const Rows & start) {
    const uint32_t last_slot = capacity - 1;
    gated::parallel_scan("particle_shed_list", capacity, KOKKOS_LAMBDA(const uint32_t s, uint32_t & m, const bool last) {
        const bool sheds = ids(s) != EMPTY && shed(s, 1) > 0.0;
        if (last && sheds) list(m) = s;
        m += sheds ? 1u : 0u;
        if (last && s == last_slot) counts(0) = m;
    });
    gated::parallel_scan("particle_shed_free", capacity, KOKKOS_LAMBDA(const uint32_t s, uint32_t & m, const bool last) {
        const bool empty = ids(s) == EMPTY;
        if (last && empty) free(m) = s;
        m += empty ? 1u : 0u;
        if (last && s == last_slot) counts(1) = m;
    });
    const uint32_t n_aux = static_cast<uint32_t>(ax.extent(1)), n_start = static_cast<uint32_t>(start.extent(1));
    gated::parallel_for("particle_shed", capacity, KOKKOS_LAMBDA(const uint32_t m) {
        if (m >= counts(0)) return;
        if (m >= counts(1)) {
            Kokkos::atomic_inc(&overflow());
            return;
        }
        const uint32_t s = list(m), c = free(m);
        const double child = shed(s, 0), part = shed(s, 1);
        rtype * parent = xs.data() + size_t(w) * s;
        rtype * kid = xs.data() + size_t(w) * c;
        for (uint32_t k = 0; k < w; k++) kid[k] = parent[k];
        for (uint32_t k = N_DIM; k < N_DIM + particles::Droplet::N_VALUES; k++) {
            const double value = static_cast<double>(parent[k]);
            kid[k] = static_cast<rtype>(child * value);
            parent[k] = static_cast<rtype>((1.0 - part) * value);
        }
        for (uint32_t k = 0; k < n_aux; k++) ax(c, k) = ax(s, k);
        for (uint32_t k = 0; k < n_start; k++) start(c, k) = start(s, k);
        prop(c, 0) = prop(s, 0);
        prop(c, 1) = static_cast<rtype>(static_cast<double>(prop(s, 1)) * part / child);
        for (uint32_t k = 2; k < n_prop; k++) prop(c, k) = 0.0_r;
        cells(c) = cells(s);
        ids(c) = particles::Breakup::child_id(ids(s), static_cast<double>(prop(s, 2 + particles::Breakup::CHILDREN)));
        particles::Breakup::shed(&prop(s, 2));
    });
}
} // namespace

void Particles::shed_children() {
    shed_into_free_slots(capacity, width, n_props, id, cell, shedding, shed_list, shed_free, shed_counts, shed_overflow,
                         x, aux, props, step_start);
}

void Particles::remove_evaporated(const State & state, const std::function<void(const State &)> & exchange,
                                  const rtype * accepted) {
    if (!is_droplet || capacity == 0) return;
    const auto ids = id;
    const auto xs = x;
    const uint32_t w = width;
    const double m_min = droplet.minimum_mass;
    const particles::Droplet drop = droplet;
    const auto prop = props;
    if (breakup.active()) {
        // In the gas of the step's last stage, decelerated as at its start, over the step's dt
        const particles::Breakup model = breakup;
        const auto Wp = W_point;
        const auto start = step_start;
        const auto shed = shedding;
        const bool sheds = shedding.is_allocated();
        gated::parallel_for("particle_breakup", capacity, KOKKOS_LAMBDA(const uint32_t s) {
            if (sheds) shed(s, 1) = 0.0;
            if (ids(s) == EMPTY || (accepted && *accepted == 0.0_r)) return;
            rtype * y = xs.data() + size_t(w) * s + N_DIM;
            rtype v[N_DIM];
            drop.velocity(y, v);
            double U2 = 0.0, g2 = 0.0;
            FOR_I_DIM {
                const double du = static_cast<double>(Wp(s, 1 + i)) - static_cast<double>(v[i]);
                const double a = static_cast<double>(start(s, particles::Droplet::U + i) - start(s, particles::Droplet::V + i));
                U2 += du * du;
                g2 += a * a;
            }
            const double tau = static_cast<double>(start(s, particles::Droplet::TAU));
            const double g = tau > 0.0 ? Kokkos::sqrt(g2) / tau : 0.0;
            const particles::Breakup::Split split =
                model.apply(drop, y, static_cast<double>(Wp(s, 0)), static_cast<double>(Wp(s, N_DIM + 1)),
                            Kokkos::sqrt(U2), g, static_cast<double>(start(s, particles::Droplet::DT)), ids(s),
                            &prop(s, 2));
            if (sheds) {
                shed(s, 0) = split.child;
                shed(s, 1) = split.shed;
            }
            const double f = split.scale;
            if (!(f < 1.0)) return;
            for (uint32_t k = 0; k < particles::Droplet::N_VALUES; k++) y[k] = static_cast<rtype>(f * static_cast<double>(y[k]));
            prop(s, 1) = static_cast<rtype>(static_cast<double>(prop(s, 1)) / f);
        });
        if (sheds) shed_children();
    }
    const bool two = coupled;
    const auto values = deposition.slot_values();
    const auto removed = n_removed;
    // What the gas receives from the droplets removed, 0 from the others; positions are in the start cells' frames
    gated::parallel_for("particle_evaporated", capacity, KOKKOS_LAMBDA(const uint32_t s) {
        if (ids(s) == EMPTY) return;
        const rtype * y = xs.data() + size_t(w) * s + N_DIM;
        const bool gone = !(static_cast<double>(y[particles::Droplet::MASS]) >= m_min);
        double out[N_CONSERVATIVE];
        drop.remains(y, out);
        if (two) FOR_I_CONSERVATIVE values(s, i) = gone ? static_cast<double>(prop(s, 1)) * out[i] : 0.0;
    });
    if (coupled) {
        deposition.deposit(id, cell, x, width, exchange);
        const StateView q = deposition.result().flow;
        const StateView U = state.flow;
        const SpeciesView rhoY = state.species;
        const auto V = mesh->cell_measure;
        const uint32_t k_v = droplet.liquid.vapor;
        gated::parallel_for("particle_evaporated_cells", n_owned, KOKKOS_LAMBDA(const uint32_t c) {
            FOR_I_CONSERVATIVE U(c, i) += q(c, i) / V(c);
            rhoY(c, k_v) += q(c, 0) / V(c);
        });
    }
    gated::parallel_for("particle_evaporated_remove", capacity, KOKKOS_LAMBDA(const uint32_t s) {
        if (ids(s) == EMPTY) return;
        if (static_cast<double>(xs(size_t(w) * s + N_DIM + particles::Droplet::MASS)) >= m_min) return;
        ids(s) = EMPTY;
        Kokkos::atomic_inc(&removed(3));
    });
}

std::vector<std::string> Particles::field_names(const Input & input) {
    if (!configured(input)) return {};
    const Input & table = input.at("particles");
    const std::string type = find_value<std::string>(table, "type");
    if (type != "solid" && type != "droplet") return {};
    std::vector<std::string> names = {"PARTICLE_VOLUME_FRACTION", "PARTICLE_NUMBER_DENSITY"};
    FOR_I_DIM names.push_back(std::string("PARTICLE_U_") + "XYZ"[i]);
    if (find_value_or<std::string>(table, "coupling", "one-way") != "one-way") {
        for (const auto & name : CONSERVATIVE_NAMES) names.push_back("PARTICLE_SOURCE_" + std::string(name));
        if (type == "droplet" && table.contains("liquid") && table.at("liquid").contains("species")) {
            names.push_back("PARTICLE_SOURCE_RHOY_" + find_value<std::string>(table.at("liquid"), "species"));
        }
    }
    return names;
}

void Particles::fields(Kokkos::View<rtype *[N_CONSERVATIVE]> W, FaceReconstruction & reconstruction,
                       const LSQVertexGradientFunctor & gradient, Kokkos::View<rtype *[N_CONSERVATIVE][N_DIM]> gradients,
                       const std::function<void(const State &)> & exchange,
                       const Kokkos::View<rtype **, Kokkos::LayoutRight> & out) {
    if (!is_solid) return;
    const auto ids = id;
    const auto xs = x;
    const uint32_t w = width;
    const auto prop = props;
    const particles::Solid shared = solid;
    const auto values = deposition.slot_values();
    const auto V = mesh->cell_measure;
    const bool drops = is_droplet;
    // Volume, number and momentum of the particles
    gated::parallel_for("particle_field_values", capacity, KOKKOS_LAMBDA(const uint32_t s) {
        const rtype * y = xs.data() + size_t(w) * s + N_DIM;
        particles::Solid sphere = shared;
        sphere.diameter = prop(s, 0);
        const rtype parcel = prop(s, 1);
        const rtype m = drops ? Kokkos::fmax(y[particles::Droplet::MASS], 0.0_r) : sphere.mass();
        values(s, 0) = static_cast<double>(parcel * m / sphere.density);
        values(s, 1) = static_cast<double>(parcel);
        FOR_I_DIM values(s, 2 + i) = static_cast<double>(parcel * (drops ? y[i] : m * y[i]));
    });
    deposition.deposit(ids, cell, xs, w, exchange);
    {
        const StateView q = deposition.result().flow;
        gated::parallel_for("particle_fields", n_owned, KOKKOS_LAMBDA(const uint32_t c) {
            out(c, 0) = q(c, 0) / V(c);
            out(c, 1) = q(c, 1) / V(c);
            FOR_I_DIM out(c, 2 + i) = q(c, 0) > 0.0_r ? q(c, 2 + i) / (shared.density * q(c, 0)) : 0.0_r;
        });
    }
    if (!coupled) return;
    // What they give the gas at their present state, from the rates of a step of zero length (explicit)
    sample(W, reconstruction, gradient, gradients);
    const bool dense = this->dense();
    if (dense || four_way()) deposit_gas_fraction(xs, exchange);
    if (four_way()) granular_field(0.0_r, nullptr);
    const auto f_s = granular_forces;
    const StateView alpha = gas_fractions.flow;
    const auto Wp = W_point;
    const auto pc = point_cell;
    const auto Gp = G_point;
    const particles::Droplet drop = droplet;
    const auto Y = scalars;
    const auto scratch = work;
    const auto a = aux;
    const bool history = solid.history;
    const uint32_t history_at = quantities.n_aux();
    constexpr uint32_t MAX_START = particles::Droplet::N_START;
    static_assert(particles::Solid::TAU_T + 1 <= MAX_START);
    gated::parallel_for("particle_field_sources", capacity, KOKKOS_LAMBDA(const uint32_t s) {
        if (ids(s) == EMPTY) return;
        particles::Solid sphere = shared;
        sphere.diameter = prop(s, 0);
        const rtype parcel = prop(s, 1);
        const rtype * position = xs.data() + size_t(w) * s;
        const rtype * y = position + N_DIM;
        rtype Ws[N_CONSERVATIVE], G[N_CONSERVATIVE * N_DIM] = {}, start[MAX_START], rate[2 * N_DIM + 2], o[N_CONSERVATIVE];
        FOR_I_CONSERVATIVE Ws[i] = Wp(s, i);
        if (Gp.extent(0) > 0) {
            FOR_I_CONSERVATIVE for (uint8_t d = 0; d < N_DIM; d++) G[i * N_DIM + d] = Gp(s, i, d);
        }
        if (drops) {
            drop.rates(Ws, G, &Y(pc(s), 0), position, y, 0.0_r, true, start, rate, &scratch(s, 0));
            drop.exchange(position, y, rate, o);
        } else {
            // The history force from the history as the last step's start left it (none before the first step),
            // on a copy, which the rates do not advance at that time
            rtype h[particles::Solid::T_REF + 1];
            const bool started = history && a(s, history_at + particles::Solid::T_REF) > 0.0_r;
            if (started) for (uint32_t j = 0; j <= particles::Solid::T_REF; j++) h[j] = a(s, history_at + j);
            if (dense) sphere.set_gas_fraction(alpha(pc(s), 0));
            if (sphere.four_way) FOR_I_DIM sphere.granular[i] = f_s(pc(s), i);
            sphere.rates(Ws, G, position, y, 0.0_r, true, start, rate, started ? h : nullptr,
                         started ? h[particles::Solid::T_LAST] : 0.0_r);
            sphere.exchange(position, y, rate, o, G);
        }
        FOR_I_CONSERVATIVE values(s, i) = static_cast<double>(parcel * o[i]);
    });
    deposition.deposit(ids, cell, xs, w, exchange);
    const StateView q = deposition.result().flow;
    gated::parallel_for("particle_field_source_cells", n_owned, KOKKOS_LAMBDA(const uint32_t c) {
        FOR_I_CONSERVATIVE out(c, N_DIM + 2 + i) = q(c, i) / V(c);
        if (drops) out(c, N_DIM + 2 + N_CONSERVATIVE) = q(c, 0) / V(c);
    });
}

void Particles::sample(Kokkos::View<rtype *[N_CONSERVATIVE]> W, FaceReconstruction & reconstruction,
                       const LSQVertexGradientFunctor & gradient, Kokkos::View<rtype *[N_CONSERVATIVE][N_DIM]> gradients) {
    if (capacity == 0) return;
    evaluate_gas(x, W, reconstruction, gradient, gradients, false);
}

void Particles::start_from_gas(Kokkos::View<rtype *[N_CONSERVATIVE]> W, FaceReconstruction & reconstruction,
                               const LSQVertexGradientFunctor & gradient,
                               Kokkos::View<rtype *[N_CONSERVATIVE][N_DIM]> gradients) {
    const bool velocity = start_v_at_gas, temperature = start_T_at_gas;
    start_v_at_gas = start_T_at_gas = false;
    if (capacity == 0) return;
    sample(W, reconstruction, gradient, gradients);
    const auto ids = id;
    const auto values = x;
    const auto Wp = W_point;
    const uint32_t w = width;
    const rtype gas_R = static_cast<rtype>(R);
    const bool heat = heated;
    const particles::Solid sphere = solid;
    const bool drops = is_droplet;
    const particles::Droplet drop = droplet;
    gated::parallel_for("particle_start_from_gas", capacity, KOKKOS_LAMBDA(const uint32_t s) {
        if (ids(s) == EMPTY) return;
        rtype * y = values.data() + size_t(w) * s + N_DIM;
        if (drops) {
            if (!velocity) return;
            rtype u[N_DIM];
            FOR_I_DIM u[i] = Wp(s, 1 + i);
            drop.values(static_cast<double>(y[particles::Droplet::MASS]), u, drop.temperature(y), y);
            return;
        }
        const rtype Tp = heat ? sphere.temperature(y) : 0.0_r;
        if (velocity) FOR_I_DIM y[i] = Wp(s, 1 + i);
        if (heat) y[N_DIM] = sphere.thermal_value(y, temperature ? Wp(s, N_DIM + 1) / (Wp(s, 0) * gas_R) : Tp);
    });
}

void Particles::settle_injected(Kokkos::View<rtype *[N_CONSERVATIVE]> W, FaceReconstruction & reconstruction,
                                const LSQVertexGradientFunctor & gradient,
                                Kokkos::View<rtype *[N_CONSERVATIVE][N_DIM]> gradients) {
    if (!injects_at_gas() || capacity == 0) return;
    sample(W, reconstruction, gradient, gradients);
    const auto settle = at_gas;
    const auto values = x;
    const auto Wp = W_point;
    const uint32_t w = width;
    const rtype gas_R = static_cast<rtype>(R);
    const bool heat = heated;
    const particles::Solid sphere = solid;
    gated::parallel_for("particle_settle_injected", capacity, KOKKOS_LAMBDA(const uint32_t s) {
        const uint8_t f = settle(s);
        if (f == 0) return;
        settle(s) = 0;
        rtype * y = values.data() + size_t(w) * s + N_DIM;
        const rtype Tp = heat ? sphere.temperature(y) : 0.0_r;
        if (f & particles::SETTLE_VELOCITY) FOR_I_DIM y[i] = Wp(s, 1 + i);
        if (heat) {
            y[N_DIM] = sphere.thermal_value(y, (f & particles::SETTLE_TEMPERATURE) ? Wp(s, N_DIM + 1) / (Wp(s, 0) * gas_R) : Tp);
        }
    });
}

std::vector<Particles::Wall> Particles::wall_entries(const Input & table) const {
    if (!is_solid) {
        if (contains_optional(table, "walls")) {
            throw InputError(Diagnostic{.key = "particles.walls",
                                        .line = line_of(table, "walls"),
                                        .message = "is for solid particles; tracers follow the gas, which walls turn",
                                        .fix = "Remove [[particles.walls]], or set type = \"solid\"",
                                        .docs = SOLID_DOCS});
        }
        return {};
    }
    std::vector<Wall> walls;
    if (!contains_optional(table, "walls")) return walls;
    const auto entries = find_value<std::vector<Input>>(table, "walls");
    record_options("particles.walls.interaction", {"rebound", "stick"});
    for (size_t k = 0; k < entries.size(); k++) {
        const Input & e = entries[k];
        Wall wall;
        wall.where = "particles.walls[" + std::to_string(k) + "]";
        wall.line = line_of(e, "zones");
        wall.zones = find_value<std::vector<std::string>>(e, "zones");
        const std::string interaction = find_value_or<std::string>(e, "interaction", "rebound");
        if (interaction != "rebound" && interaction != "stick") {
            throw not_accepted(e, wall.where + ".interaction", interaction, {"rebound", "stick"});
        }
        wall.stick = interaction == "stick";
        if (!wall.stick) {
            const char * keys[2] = {"restitution", "tangential_restitution"};
            for (size_t j = 0; j < 2; j++) {
                wall.coefficients[j] = find_real_or(e, keys[j], dim::none, 1.0_r);
                if (!(wall.coefficients[j] >= 0.0_r && wall.coefficients[j] <= 1.0_r)) {
                    throw InputError(Diagnostic{.key = wall.where + "." + keys[j], .line = line_of(e, keys[j]),
                                                .message = "must be in [0, 1]", .docs = SOLID_DOCS});
                }
            }
        }
        walls.push_back(wall);
    }
    return walls;
}

void Particles::read_walls(const Input & table, Kokkos::View<uint8_t *>::host_mirror_type & action) {
    const std::vector<Wall> walls = wall_entries(table);
    if (!is_solid) return;
    const uint32_t n_faces = mesh->n_faces;
    restitution = Kokkos::View<rtype *[2]>("particle_restitution", n_faces);
    auto h_restitution = Kokkos::create_mirror_view(restitution);
    Kokkos::deep_copy(h_restitution, 1.0_r);
    for (const Wall & wall : walls) {
        for (const std::string & name : wall.zones) {
            // [walls, other boundary faces] of the zone on all ranks
            std::array<uint64_t, 2> faces{0, 0};
            for (const FaceZone & zone : mesh->h_face_zones()) {
                if (zone.get_name() != name) continue;
                for (uint32_t i = 0; i < zone.n_faces(); i++) {
                    const uint32_t f = zone.h_faces(i);
                    if (action(f) == particles::REFLECT || action(f) == particles::STICK) {
                        faces[0]++;
                        action(f) = wall.stick ? particles::STICK : particles::REFLECT;
                        h_restitution(f, 0) = wall.coefficients[0];
                        h_restitution(f, 1) = wall.coefficients[1];
                    } else if (action(f) == particles::EXIT) {
                        faces[1]++;
                    }
                }
            }
            if (distributed) faces = comm::allreduce(faces, comm::Op::SUM);
            if (faces[0] == 0 || faces[1] > 0) {
                throw InputError(Diagnostic{.key = wall.where + ".zones",
                                            .line = wall.line,
                                            .message = "\"" + name + "\" " +
                                                       (faces[0] + faces[1] == 0
                                                            ? "is not a boundary of the mesh"
                                                            : "is not a wall or symmetry boundary"),
                                            .docs = SOLID_DOCS});
            }
        }
    }
    Kokkos::deep_copy(restitution, h_restitution);
}

const std::vector<particles::ConditionalVariable> & particles::conditional_variables() {
    static const std::vector<ConditionalVariable> variables = [] {
        std::vector<ConditionalVariable> v = {{"D_P", dim::length},
                                              {"T_P", dim::temperature},
                                              {"M_P", dim::of(1, 0, 0)},
                                              {"MDOT_P", dim::mass_flow}};
        for (uint32_t i = 0; i < N_DIM; i++) v.push_back({std::string("V_") + "XYZ"[i], dim::velocity});
        return v;
    }();
    return variables;
}

int32_t Particles::conditional_variable(const std::string & name, const std::string & key) {
    const auto & variables = particles::conditional_variables();
    const auto it = std::find_if(variables.begin(), variables.end(), [&](const auto & v) { return v.name == name; });
    if (it == variables.end()) return -1;
    const int32_t k = static_cast<int32_t>(it - variables.begin());
    const auto refuse = [&](const std::string & why) {
        throw InputError({.key = key, .message = name + " " + why, .docs = "docs/guide/statistics.md#droplets-and-sprays"});
    };
    if (!is_solid) refuse("is a property of solid particles and droplets; tracers have the gas's values (U_X, ...).");
    if (k == particles::COND_T && !heated && !is_droplet) refuse("needs heat transfer (a particle temperature).");
    if (k == particles::COND_MDOT) {
        if (!is_droplet) refuse("is the evaporation rate of droplets ([particles] type = \"droplet\").");
        if (!cell_fractions.is_allocated()) {
            cell_fractions = Kokkos::View<rtype **, Kokkos::LayoutRight>("particle_cell_fractions", capacity,
                                                                         droplet.gas.n_species);
        }
    }
    return k;
}

void Particles::conditional_values(const Kokkos::View<int32_t *> & codes, const CellSampler & sampler,
                                   const Kokkos::View<double *> & fraction, const bool by_mass,
                                   const Kokkos::View<double **, Kokkos::LayoutRight> & values,
                                   const Kokkos::View<double *> & weights) const {
    const auto ids = id;
    const auto xs = x;
    const auto cells = cell;
    const auto prop = props;
    const auto Y = cell_fractions;
    const auto scratch = work;
    const uint32_t w = width, n_columns = static_cast<uint32_t>(codes.extent(0));
    const uint32_t n_species = is_droplet ? droplet.gas.n_species : 0;
    const bool inertia = is_solid, heat = heated, drops = is_droplet, evaporation = cell_fractions.is_allocated();
    const bool fractions = fraction.extent(0) > 0;
    const particles::Solid sphere = solid;
    const particles::Droplet drop = droplet;
    const double rho_solid = is_solid ? static_cast<double>(solid.density) : 0.0;
    gated::parallel_for("particle_conditional_values", capacity, KOKKOS_LAMBDA(const uint32_t s) {
        if (ids(s) == EMPTY) {
            weights(s) = 0.0;
            for (uint32_t j = 0; j < n_columns; j++) values(s, j) = 0.0;
            return;
        }
        const double nan = Kokkos::Experimental::quiet_NaN_v<double>;
        const uint32_t c = cells(s);
        const rtype * y = xs.data() + size_t(w) * s;
        double own[particles::COND_V + N_DIM];
        rtype v[N_DIM];
        if (drops) {
            const double M = static_cast<double>(y[N_DIM + particles::Droplet::MASS]);
            const double Tp = drop.temperature(y + N_DIM);
            drop.velocity(y + N_DIM, v);
            own[particles::COND_D] = drop.diameter_of(M, Tp);
            own[particles::COND_T] = Tp;
            own[particles::COND_M] = M;
            own[particles::COND_MDOT] = 0.0;
            if (evaporation && M > 0.0 && M >= drop.minimum_mass) {
                rtype W[N_CONSERVATIVE], G[N_CONSERVATIVE * N_DIM] = {};
                W[0] = sampler(c, CellSampler::RHO);
                for (int32_t i = 0; i <= N_DIM; i++) W[1 + i] = sampler(c, CellSampler::FIRST_PRIMITIVE + i);
                rtype * Ys = &Y(s, 0);
                for (uint32_t k = 0; k < n_species; k++) Ys[k] = sampler.rhoY(c, k) / W[0];
                own[particles::COND_MDOT] =
                    drop.transfer(W, G, Ys, y, v, Kokkos::fmin(Tp, drop.liquid.critical_temperature), M, &scratch(s, 0)).mdot;
            }
        } else if (inertia) {
            const double d = static_cast<double>(prop(s, 0));
            FOR_I_DIM v[i] = y[N_DIM + i];
            own[particles::COND_D] = d;
            own[particles::COND_T] = heat ? static_cast<double>(sphere.temperature(y + N_DIM)) : nan;
            own[particles::COND_M] = rho_solid * Kokkos::numbers::pi_v<double> / 6.0 * d * d * d;
            own[particles::COND_MDOT] = nan;
        } else {
            // Tracers have none of their own (conditional_variable refuses them)
            for (uint32_t k = 0; k < particles::COND_V; k++) own[k] = nan;
            FOR_I_DIM v[i] = 0.0_r;
        }
        FOR_I_DIM own[particles::COND_V + i] = static_cast<double>(v[i]);
        double parcel_weight = inertia ? static_cast<double>(prop(s, 1)) : 1.0;
        if (by_mass) parcel_weight *= own[particles::COND_M];
        if (fractions) parcel_weight *= fraction(c);
        weights(s) = parcel_weight;
        for (uint32_t j = 0; j < n_columns; j++) {
            const int32_t code = codes(j);
            values(s, j) = code >= 0 ? static_cast<double>(sampler(c, code)) : own[-1 - code];
        }
    });
}

void Particles::write_probes(const uint64_t step, const double t) {
    if (probes.empty() || !probes.due(step)) return;
    const uint32_t n = probes.n_fields();
    Kokkos::View<double **, Kokkos::LayoutRight> fields("particle_probe_values", capacity, n);
    const auto ids = id;
    const auto xs = x;
    const auto a = aux;
    const auto Wp = W_point;
    const uint32_t w = width;
    const double gas_R = R;
    const bool inertia = is_solid, heat = heated, drops = is_droplet;
    const particles::Solid sphere = solid;
    const particles::Droplet drop = droplet;
    const auto Y = scalars;
    const auto pc = point_cell;
    const double rho_solid = is_solid ? static_cast<double>(solid.density) : Kokkos::Experimental::quiet_NaN_v<double>;
    const auto prop = props;
    const particles::QuantityFunctor q = quantities.functor();
    const uint32_t n_aux = aux_width();
    const kexpr::ProgramTable<> table = probes.table();
    const auto field_probe = probes.fields_of();
    const auto probe_region = probes.regions_of();
    region::RegionView<> regions[particles::MAX_REGIONS];
    const uint32_t n_regions = static_cast<uint32_t>(probes.regions().size());
    if (n_regions > particles::MAX_REGIONS) {
        throw InputError("particles.probes: at most " + std::to_string(particles::MAX_REGIONS) + " probes have regions.");
    }
    for (uint32_t r = 0; r < n_regions; r++) regions[r] = probes.regions()[r];
    gated::parallel_for("particle_probe_values", capacity, KOKKOS_LAMBDA(const uint32_t s) {
        const double nan = Kokkos::Experimental::quiet_NaN_v<double>;
        if (ids(s) == EMPTY) {
            for (uint32_t j = 0; j < n; j++) fields(s, j) = nan;
            return;
        }
        rtype Ws[N_CONSERVATIVE];
        FOR_I_CONSERVATIVE Ws[i] = Wp(s, i);
        const rtype * values = xs.data() + size_t(w) * s;
        double vars[particles::MAX_VARIABLES];
        rtype v[N_DIM];
        FOR_I_DIM v[i] = inertia ? values[N_DIM + i] : Ws[1 + i];
        double Tp = heat ? static_cast<double>(sphere.temperature(values + N_DIM)) : 0.0;
        double T_gas = gas_R > 0.0 ? static_cast<double>(Ws[N_DIM + 1]) / (static_cast<double>(Ws[0]) * gas_R)
                                   : Kokkos::Experimental::quiet_NaN_v<double>;
        double d = inertia ? static_cast<double>(prop(s, 0)) : Kokkos::Experimental::quiet_NaN_v<double>;
        if (drops) {
            drop.velocity(values + N_DIM, v);
            Tp = drop.temperature(values + N_DIM);
            T_gas = drop.gas_temperature(Ws, &Y(pc(s), 0));
            d = drop.diameter_of(static_cast<double>(values[N_DIM + particles::Droplet::MASS]), Tp);
        }
        double material[particles::N_MATERIAL];
        drop.material(drops, rho_solid, Tp, material);
        particles::fill_base(vars, values, t, Ws, v, heat || drops ? &Tp : nullptr, T_gas, d, material);
        q.fill(vars, values, a.data() + size_t(n_aux) * s, nullptr);
        const double p[3] = {vars[0], vars[1], N_DIM == 3 ? vars[N_DIM - 1] : 0.0};
        for (uint32_t j = 0; j < n; j++) {
            const int32_t r = probe_region(field_probe(j));
            const bool inside = r < 0 || regions[r].distance(p) < 0.0;
            fields(s, j) = inside ? table(j, kexpr::ArrayVariables{vars}) : nan;
        }
    });
    probes.write(step, t, probes.reduce(step, fields, distributed));
}

void Particles::relocate() {
    if (capacity == 0) return;
    detect_crossings();
    const auto exits = exit_mask;
    const auto recorded = events;
    const auto starts = crossing_start;
    const Walker w = walker;
    const auto ids = id;
    const auto start = cell;
    const auto pos = x;
    const auto removed = n_removed;
    const uint32_t wd = width;
    const bool inertia = is_solid, drops = is_droplet;
    const auto e = restitution;
    const auto step = step_start;
    const auto a = aux;
    // The history of the Basset force turns with the particle across rotational periodic sides
    const bool turn_history = solid.history && mesh->periodic_maps().rotated();
    const uint32_t history_at = quantities.n_aux();
    gated::parallel_for("particle_relocate", capacity, KOKKOS_LAMBDA(const uint32_t s) {
        if (ids(s) == EMPTY) return;
        uint32_t c = start(s);
        // The velocity, then the gas velocity and acceleration of the step's start, which turn with it, then
        // the axes, whose turn the history takes
        rtype p[N_DIM], v[(3 + N_DIM) * N_DIM];
        FOR_I_DIM p[i] = pos(wd * s + i);
        // A droplet's momentum in place of the velocity: it turns across periodic faces as the velocity does
        const rtype mass = drops ? pos(wd * s + N_DIM + particles::Droplet::MASS) : 1.0_r;
        FOR_I_DIM {
            v[i] = inertia ? pos(wd * s + N_DIM + i) : 0.0_r;
            v[N_DIM + i] = inertia ? step(s, particles::Solid::U + i) : 0.0_r;
            v[2 * N_DIM + i] = inertia ? step(s, particles::Solid::A + i) : 0.0_r;
            for (uint8_t j = 0; j < N_DIM; j++) v[(3 + j) * N_DIM + i] = i == j ? 1.0_r : 0.0_r;
        }
        for (int bounce = 0; bounce <= MAX_BOUNCES; bounce++) {
            int32_t face = -1;
            const Walker::Outcome outcome = w.walk(c, p, face, inertia ? v : nullptr, turn_history ? 3 + N_DIM : 3);
            if (outcome == Walker::INSIDE) break;
            if (outcome == Walker::STUCK || bounce == MAX_BOUNCES) {
                Kokkos::atomic_inc(&removed(1));
                ids(s) = EMPTY;
                return;
            }
            const uint8_t action = w.face_action(static_cast<uint32_t>(face));
            if (action == particles::REFLECT) {
                rtype n[N_DIM];
                const rtype d = w.distance(c, static_cast<uint32_t>(face), p, n);
                if (inertia) {
                    if (drops) FOR_I_DIM v[i] = mass > 0.0_r ? v[i] / mass : 0.0_r;
                    particles::rebound(v + N_DIM, v + 2 * N_DIM, step(s, particles::Solid::TAU), step(s, particles::Solid::DT),
                                       n, d, e(static_cast<uint32_t>(face), 0), e(static_cast<uint32_t>(face), 1), p, v);
                    if (drops) FOR_I_DIM v[i] *= mass;
                } else {
                    FOR_I_DIM p[i] -= 2.0_r * d * n[i];
                }
                continue;
            }
            if (exits.extent(0) > 0 && action != particles::LOST && exits(static_cast<uint32_t>(face))) {
                const double x0[3] = {starts(s, 0), starts(s, 1), starts(s, 2)};
                particles::record_exit(recorded, w, exits(static_cast<uint32_t>(face)), ids(s), s, c,
                                       static_cast<uint32_t>(face), p, x0);
            }
            Kokkos::atomic_inc(&removed(action == particles::EXIT ? 0 : action == particles::STICK ? 2 : 1));
            ids(s) = EMPTY;
            return;
        }
        FOR_I_DIM pos(wd * s + i) = p[i];
        if (inertia) FOR_I_DIM pos(wd * s + N_DIM + i) = v[i];
        start(s) = c;
        if (!turn_history) return;
        const rtype * axes = v + 3 * N_DIM;
        bool turned = false;
        FOR_I_DIM for (uint8_t j = 0; j < N_DIM; j++) turned = turned || axes[j * N_DIM + i] != (i == j ? 1.0_r : 0.0_r);
        if (!turned) return;
        for (uint32_t k = 0; k <= particles::BASSET_MODES; k++) {
            // The z_k, then the slip at the last step's start
            rtype * h = &a(s, history_at + N_DIM * k);
            rtype r[N_DIM] = {};
            for (uint8_t j = 0; j < N_DIM; j++) FOR_I_DIM r[i] += axes[j * N_DIM + i] * h[j];
            FOR_I_DIM h[i] = r[i];
        }
    });
    evaluate_crossings();
    remember_positions();
}

void Particles::migrate() {
    if (!distributed) return;
    const auto ids = id;
    const auto start = cell;
    const auto pos = x;
    const auto a = aux;
    const auto prop = props;
    const uint32_t owned = n_owned;
    const uint32_t w = width, n_aux = aux_width(), n_p = n_props;
    // Slots of the particles that left the owned cells, in slot order
    const auto slot = slots;
    uint32_t n_out = 0;
    gated::parallel_scan("particle_emigrants", capacity, KOKKOS_LAMBDA(const uint32_t s, uint32_t & k, const bool last) {
        const bool out = ids(s) != EMPTY && start(s) >= owned;
        if (last && out) slot(k) = s;
        k += out ? 1u : 0u;
    }, n_out);
    const size_t WIDTH = 2 + persistent();  // id, cell, bits of the block values and aux
    Kokkos::View<uint64_t **, Kokkos::LayoutRight> packed("particle_packed", n_out, WIDTH);
    gated::parallel_for("particle_pack", n_out, KOKKOS_LAMBDA(const uint32_t k) {
        const uint32_t s = slot(k);
        packed(k, 0) = ids(s);
        packed(k, 1) = start(s);
        for (uint32_t j = 0; j < w; j++) packed(k, 2 + j) = Kokkos::bit_cast<Bits>(pos(w * s + j));
        for (uint32_t j = 0; j < n_aux; j++) packed(k, 2 + w + j) = Kokkos::bit_cast<Bits>(a(s, j));
        for (uint32_t j = 0; j < n_p; j++) packed(k, 2 + w + n_aux + j) = Kokkos::bit_cast<Bits>(prop(s, j));
        ids(s) = EMPTY;
    });
    auto h_packed = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), packed);

    // To the owners, with the cells by global id
    std::vector<std::vector<uint64_t>> send(static_cast<size_t>(comm::size()));
    uint64_t lost = 0;
    for (uint32_t k = 0; k < n_out; k++) {
        const uint32_t c = static_cast<uint32_t>(h_packed(k, 1));
        const int owner = halo_owner[c - n_owned];
        if (owner < 0) {
            lost++;
            continue;
        }
        auto & message = send[static_cast<size_t>(owner)];
        message.push_back(h_packed(k, 0));
        message.push_back(global_cell[c]);
        for (size_t j = 2; j < WIDTH; j++) message.push_back(h_packed(k, j));
    }
    const std::vector<std::vector<uint64_t>> received = comm::alltoallv(send);
    std::vector<uint64_t> in;
    for (const auto & message : received) {
        for (size_t at = 0; at + WIDTH <= message.size(); at += WIDTH) {
            const auto local = local_of_global.find(message[at + 1]);
            if (local == local_of_global.end()) {
                lost++;
                continue;
            }
            in.push_back(message[at]);
            in.push_back(local->second);
            for (size_t j = 2; j < WIDTH; j++) in.push_back(message[at + j]);
        }
    }
    const uint32_t n_in = static_cast<uint32_t>(in.size() / WIDTH);

    // Into the free slots, in slot order
    uint32_t n_free = 0;
    gated::parallel_scan("particle_free_slots", capacity, KOKKOS_LAMBDA(const uint32_t s, uint32_t & k, const bool last) {
        const bool free = ids(s) == EMPTY;
        if (last && free) slot(k) = s;
        k += free ? 1u : 0u;
    }, n_free);
    if (n_in > n_free) {
        throw std::runtime_error("particles: rank " + std::to_string(comm::rank()) + " receives " + std::to_string(n_in) +
                                 " particles with " + std::to_string(n_free) +
                                 " free slots; raise [particles] capacity.");
    }
    Kokkos::View<uint64_t **, Kokkos::LayoutRight> incoming("particle_incoming", n_in, WIDTH);
    {
        auto h_in = Kokkos::create_mirror_view(incoming);
        for (uint32_t k = 0; k < n_in; k++) {
            for (size_t j = 0; j < WIDTH; j++) h_in(k, j) = in[k * WIDTH + j];
        }
        Kokkos::deep_copy(incoming, h_in);
    }
    gated::parallel_for("particle_unpack", n_in, KOKKOS_LAMBDA(const uint32_t k) {
        const uint32_t s = slot(k);
        ids(s) = incoming(k, 0);
        start(s) = static_cast<uint32_t>(incoming(k, 1));
        for (uint32_t j = 0; j < w; j++) pos(w * s + j) = Kokkos::bit_cast<rtype>(static_cast<Bits>(incoming(k, 2 + j)));
        for (uint32_t j = 0; j < n_aux; j++) a(s, j) = Kokkos::bit_cast<rtype>(static_cast<Bits>(incoming(k, 2 + w + j)));
        for (uint32_t j = 0; j < n_p; j++) {
            prop(s, j) = Kokkos::bit_cast<rtype>(static_cast<Bits>(incoming(k, 2 + w + n_aux + j)));
        }
    });
    if (lost > 0) {
        const auto removed = n_removed;
        gated::parallel_for("particle_lost", 1, KOKKOS_LAMBDA(const int) { removed(1) += lost; });
    }
    remember_positions();
}

particles::Validity Particles::validity(const double limit) const {
    particles::Validity v;
    if (!is_solid) return v;
    const auto ids = id;
    const auto start = cell;
    const auto V = mesh->cell_measure;
    const auto prop = props;
    const bool drops = is_droplet;
    const particles::Droplet drop = droplet;
    const auto xs = x;
    const uint32_t w = width;
    gated::parallel_reduce("particle_size_ratio", capacity, KOKKOS_LAMBDA(const uint32_t s, double & m, uint64_t & n) {
        if (ids(s) == EMPTY) return;
        const double d = drops ? drop.diameter_of(static_cast<double>(xs(size_t(w) * s + N_DIM + particles::Droplet::MASS)),
                                                  drop.temperature(&xs(size_t(w) * s + N_DIM)))
                               : static_cast<double>(prop(s, 0));
        const double ratio = d / Kokkos::pow(static_cast<double>(V(start(s))), 1.0 / N_DIM);
        m = Kokkos::fmax(m, ratio);
        n += ratio > limit ? 1u : 0u;
    }, Kokkos::Max<double>(v.size_ratio), Kokkos::Sum<uint64_t>(v.n_large));
    if (distributed) {
        v.size_ratio = comm::allreduce(v.size_ratio, comm::Op::MAX);
        v.n_large = comm::allreduce(v.n_large, comm::Op::SUM);
    }
    return v;
}

particles::Superheat Particles::superheat(Kokkos::View<rtype *[N_CONSERVATIVE]> W, const bool all_ranks) const {
    particles::Superheat h;
    if (!is_droplet) return h;
    const auto ids = id;
    const auto start = cell;
    const particles::Droplet drop = droplet;
    const auto xs = x;
    const uint32_t w = width;
    gated::parallel_reduce("droplet_superheat", capacity, KOKKOS_LAMBDA(const uint32_t s, uint64_t & n, uint64_t & hot, double & m) {
        if (ids(s) == EMPTY) return;
        n++;
        const double dT = drop.temperature(&xs(size_t(w) * s + N_DIM)) -
                          drop.liquid.boiling_temperature_at(static_cast<double>(W(start(s), N_DIM + 1)));
        if (dT > 0.0) hot++;
        m = Kokkos::fmax(m, dT);
    }, Kokkos::Sum<uint64_t>(h.droplets), Kokkos::Sum<uint64_t>(h.superheated), Kokkos::Max<double>(h.largest));
    h.largest = std::fmax(h.largest, 0.0);
    if (all_ranks && distributed) {
        const std::array<uint64_t, 2> counts = comm::allreduce(std::array<uint64_t, 2>{h.droplets, h.superheated}, comm::Op::SUM);
        h.droplets = counts[0];
        h.superheated = counts[1];
        h.largest = comm::allreduce(h.largest, comm::Op::MAX);
    }
    return h;
}

uint64_t Particles::local_count() const {
    const auto ids = id;
    uint64_t n = 0;
    gated::parallel_reduce("particle_count", capacity, KOKKOS_LAMBDA(const uint32_t i, uint64_t & s) {
        s += ids(i) != EMPTY ? 1u : 0u;
    }, n);
    return n;
}

uint64_t Particles::count() const {
    const uint64_t n = local_count();
    return distributed ? comm::allreduce(n, comm::Op::SUM) : n;
}

std::vector<std::array<double, N_DIM>> Particles::seed_points(const Input & input) {
    const Input & table = input.at("particles");
    return ::seed_points(table, contains_optional(table, "injectors"));
}

std::array<uint64_t, 3> Particles::removed() const {
    auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), n_removed);
    const std::array<uint64_t, 3> local{h(0), h(1), h(2)};
    return distributed ? comm::allreduce(local, comm::Op::SUM) : local;
}

uint64_t Particles::evaporated() const {
    auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), n_removed);
    return distributed ? comm::allreduce(h(3), comm::Op::SUM) : h(3);
}

void Particles::host_velocity(const rtype * y, rtype * v) const {
    if (is_droplet) {
        droplet.velocity(y, v);
    } else {
        FOR_I_DIM v[i] = is_solid ? y[i] : 0.0_r;
    }
}

std::vector<particles::Record> Particles::gather() const {
    auto g_id = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), id);
    auto g_x = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), x);
    auto g_aux = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), aux);
    auto g_props = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), props);
    const size_t n_q = quantities.size(), stride = 2 * N_DIM + 4 + n_q;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    std::vector<uint64_t> ids;
    std::vector<double> xs;  // position, velocity, temperature, diameter, weight, mass, quantities
    for (uint32_t i = 0; i < capacity; i++) {
        if (g_id(i) == EMPTY) continue;
        ids.push_back(g_id(i));
        const rtype * y = g_x.data() + size_t(width) * i + N_DIM;
        rtype v[N_DIM];
        host_velocity(y, v);
        for (size_t d = 0; d < N_DIM; d++) xs.push_back(static_cast<double>(g_x(width * i + d)));
        for (size_t d = 0; d < N_DIM; d++) xs.push_back(static_cast<double>(v[d]));
        if (is_droplet) {
            const double M = static_cast<double>(y[particles::Droplet::MASS]);
            const double T = droplet.temperature(y);
            xs.push_back(T);
            xs.push_back(droplet.diameter_of(M, T));
            xs.push_back(static_cast<double>(g_props(i, 1)));
            xs.push_back(M);
        } else {
            xs.push_back(heated ? static_cast<double>(solid.temperature(y)) : nan);
            xs.push_back(is_solid ? static_cast<double>(g_props(i, 0)) : nan);
            xs.push_back(is_solid ? static_cast<double>(g_props(i, 1)) : nan);
            xs.push_back(nan);
        }
        for (uint32_t q = 0; q < n_q; q++) {
            const particles::QuantitySpec & spec = quantities.spec(q);
            const bool integrated = spec.kind == particles::Accumulate::INTEGRAL ||
                                    spec.kind == particles::Accumulate::WINDING;
            xs.push_back(static_cast<double>(integrated ? g_x(width * i + spec.column) : g_aux(i, spec.column)));
        }
    }
    if (distributed) {
        ids = comm::allgatherv(ids);
        xs = comm::allgatherv(xs);
    }
    std::vector<particles::Record> records(ids.size());
    for (size_t k = 0; k < ids.size(); k++) {
        records[k].id = ids[k];
        for (size_t d = 0; d < N_DIM; d++) {
            records[k].x[d] = xs[stride * k + d];
            records[k].v[d] = xs[stride * k + N_DIM + d];
        }
        records[k].T = xs[stride * k + 2 * N_DIM];
        records[k].d = xs[stride * k + 2 * N_DIM + 1];
        records[k].w = xs[stride * k + 2 * N_DIM + 2];
        records[k].m = xs[stride * k + 2 * N_DIM + 3];
        records[k].q.assign(xs.begin() + static_cast<std::ptrdiff_t>(stride * k + 2 * N_DIM + 4),
                            xs.begin() + static_cast<std::ptrdiff_t>(stride * (k + 1)));
    }
    std::sort(records.begin(), records.end(), [](const auto & a, const auto & b) { return a.id < b.id; });
    return records;
}

void Particles::stage_output() {
    copy_to_pinned(mirrors, h_id, id);
    copy_to_pinned(mirrors, h_cell, cell);
    copy_to_pinned(mirrors, h_x, x);
    if (aux.span() > 0) copy_to_pinned(mirrors, h_aux, aux);
    if (props.span() > 0) copy_to_pinned(mirrors, h_props, props);
    copy_to_pinned(mirrors, h_removed, n_removed);
    if (dispersion_column > 0) copy_to_pinned(mirrors, h_dispersion_draws, dispersion_draws);
    injectors.stage_output(mirrors);
}

RestartArrays Particles::restart_arrays() const {
    const uint32_t n_aux = aux_width(), n_history = solid.n_history();
    std::vector<double> local;  // per particle: id, global cell, block values, aux
    for (uint32_t s = 0; s < capacity; s++) {
        if (h_id(s) == EMPTY) continue;
        local.push_back(static_cast<double>(h_id(s)));
        local.push_back(static_cast<double>(global_cell[h_cell(s)]));
        for (uint32_t j = 0; j < width; j++) local.push_back(static_cast<double>(h_x(width * s + j)));
        for (uint32_t j = 0; j < n_aux; j++) local.push_back(static_cast<double>(h_aux(s, j)));
        for (uint32_t j = 0; j < n_props; j++) local.push_back(static_cast<double>(h_props(s, j)));
    }
    std::array<uint64_t, 4> removed{h_removed(0), h_removed(1), h_removed(2), h_removed(3)};
    std::vector<double> all = local;
    if (distributed) {
        // Every rank lays out the file's header, arrays included
        all = comm::allgatherv(local);
        removed = comm::allreduce(removed, comm::Op::SUM);
    }
    const size_t WIDTH = 2 + persistent();
    const size_t n = all.size() / WIDTH;
    std::vector<size_t> order(n);
    for (size_t k = 0; k < n; k++) order[k] = k;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return all[WIDTH * a] < all[WIDTH * b]; });
    std::vector<double> ids(n), cells(n), xs(N_DIM * n), vs(is_solid ? N_DIM * n : 0), Ts(heated || is_droplet ? n : 0),
        Es(solid.energy_state || is_droplet ? n : 0), ds(is_solid ? n : 0), ws(is_solid ? n : 0), Ps(is_droplet ? N_DIM * n : 0),
        Ms(is_droplet ? n : 0), bs(size_t(breakup.n_state()) * n), us(dispersion_column > 0 ? N_DIM * n : 0),
        dispersed(dispersion_column > 0 ? n : 0);
    std::vector<std::vector<double>> qs(quantities.size(), std::vector<double>(n));
    std::vector<double> histories(size_t(n_history) * n);
    for (size_t k = 0; k < n; k++) {
        const double * p = all.data() + WIDTH * order[k];
        ids[k] = p[0];
        cells[k] = p[1];
        for (size_t d = 0; d < N_DIM; d++) xs[N_DIM * k + d] = p[2 + d];
        if (is_droplet) {
            rtype y[particles::Droplet::N_VALUES], v[N_DIM];
            for (uint32_t j = 0; j < particles::Droplet::N_VALUES; j++) y[j] = static_cast<rtype>(p[2 + N_DIM + j]);
            droplet.velocity(y, v);
            for (size_t d = 0; d < N_DIM; d++) {
                vs[N_DIM * k + d] = static_cast<double>(v[d]);
                Ps[N_DIM * k + d] = p[2 + N_DIM + particles::Droplet::MOMENTUM + d];
            }
            Ts[k] = droplet.temperature(y);
            Es[k] = p[2 + N_DIM + particles::Droplet::ENERGY];
            Ms[k] = p[2 + N_DIM + particles::Droplet::MASS];
            ws[k] = p[2 + width + n_aux + 1];
            for (uint32_t j = 0; j < breakup.n_state(); j++) bs[breakup.n_state() * k + j] = p[2 + width + n_aux + 2 + j];
        } else if (is_solid) {
            for (size_t d = 0; d < N_DIM; d++) vs[N_DIM * k + d] = p[2 + N_DIM + d];
            ds[k] = p[2 + width + n_aux];
            ws[k] = p[2 + width + n_aux + 1];
        }
        if (heated) {
            rtype y[N_DIM + 1];
            for (uint32_t j = 0; j <= N_DIM; j++) y[j] = static_cast<rtype>(p[2 + N_DIM + j]);
            Ts[k] = static_cast<double>(solid.temperature(y));
            if (solid.energy_state) Es[k] = p[2 + 2 * N_DIM];
        }
        if (dispersion_column > 0) {
            for (size_t d = 0; d < N_DIM; d++) us[N_DIM * k + d] = p[2 + dispersion_column + d];
            dispersed[k] = p[2 + dispersion_column + N_DIM];
        }
        for (uint32_t q = 0; q < quantities.size(); q++) {
            const particles::QuantitySpec & spec = quantities.spec(q);
            const bool integrated = spec.kind == particles::Accumulate::INTEGRAL ||
                                    spec.kind == particles::Accumulate::WINDING;
            qs[q][k] = p[2 + (integrated ? spec.column : width + spec.column)];
        }
        for (uint32_t j = 0; j < n_history; j++) histories[size_t(n_history) * k + j] = p[2 + width + n_aux - n_history + j];
    }
    RestartArrays arrays = {{"PARTICLE_ID", std::move(ids)},
                            {"PARTICLE_CELL", std::move(cells)},
                            {"PARTICLE_X", std::move(xs)},
                            {"PARTICLE_REMOVED",
                             {static_cast<double>(removed[0]), static_cast<double>(removed[1]),
                              static_cast<double>(removed[2]), static_cast<double>(removed[3])}}};
    if (is_solid) {
        arrays.emplace_back("PARTICLE_V", std::move(vs));
        if (!is_droplet) arrays.emplace_back("PARTICLE_D", std::move(ds));
        arrays.emplace_back("PARTICLE_W", std::move(ws));
    }
    if (heated || is_droplet) arrays.emplace_back("PARTICLE_T", std::move(Ts));
    if (solid.energy_state || is_droplet) arrays.emplace_back("PARTICLE_E", std::move(Es));
    if (is_droplet) {
        arrays.emplace_back("PARTICLE_P", std::move(Ps));
        arrays.emplace_back("PARTICLE_M", std::move(Ms));
        if (breakup.n_state() > 0) arrays.emplace_back("PARTICLE_BREAKUP", std::move(bs));
    }
    if (dispersion_column > 0) {
        arrays.emplace_back("PARTICLE_U_SGS", std::move(us));
        arrays.emplace_back("PARTICLE_SGS", std::move(dispersed));
        arrays.emplace_back("PARTICLE_SGS_DRAWS", std::vector<double>{static_cast<double>(h_dispersion_draws())});
    }
    for (uint32_t q = 0; q < quantities.size(); q++) {
        arrays.emplace_back("PARTICLE_Q_" + quantities.names()[q], std::move(qs[q]));
    }
    if (n_history > 0) arrays.emplace_back("PARTICLE_HISTORY", std::move(histories));
    for (auto && a : injectors.restart_arrays()) arrays.push_back(std::move(a));
    return arrays;
}

std::vector<std::pair<std::string, std::string>> Particles::settings() const {
    const char * noun = is_droplet ? "droplet" : is_solid ? "solid particle" : "tracer";
    std::string text = n_restored > 0 ? logging::count(n_restored, noun) + " from the restart file"
                                      : logging::count(n_seeded, noun);
    text += ", " + logging::count(capacity, "slot") + " per rank";
    text += sort_interval > 0 ? ", sorted by cell every " + logging::count(sort_interval, "step") : ", never sorted";
    std::vector<std::pair<std::string, std::string>> lines = {{"Particles", text}};
    if (is_solid) {
        std::string g;
        FOR_I_DIM g += (i ? ", " : "") + logging::real(static_cast<double>(solid.gravity[i]));
        const char * drag = solid.drag == particles::Drag::STOKES                  ? "Stokes"
                            : solid.drag == particles::Drag::SINGH                 ? "Singh et al."
                            : solid.drag == particles::Drag::TENNETI               ? "Tenneti et al. dense-suspension"
                            : solid.drag == particles::Drag::GIDASPOW              ? "Gidaspow dense-suspension"
                            : solid.drag == particles::Drag::KHALLOUFI_CAPECELATRO ? "Khalloufi-Capecelatro dense-suspension"
                                                                                   : "Schiller-Naumann";
        std::string solid_text = (solid.diameter > 0.0_r ? "diameter " + logging::real(static_cast<double>(solid.diameter))
                                                          : std::string("diameters of the injectors")) + ", density " +
                           logging::real(static_cast<double>(solid.density)) + ", " + drag + " drag, gravity (" + g + ")";
        if (solid.pressure_gradient) solid_text += ", pressure gradient";
        if (solid.added_mass) solid_text += ", added mass";
        if (solid.lift) solid_text += ", Saffman lift";
        if (solid.history) solid_text += ", Basset history";
        if (solid.thermophoresis) {
            solid_text += ", thermophoresis (conductivity " + logging::real(static_cast<double>(solid.conductivity)) + ")";
        }
        if (heated) solid_text += std::string(solid.nusselt == particles::Nusselt::GUNN ? ", Gunn" : ", Ranz-Marshall") + " heat transfer (specific heat " + logging::real(static_cast<double>(solid.specific_heat)) + ")";
        if (is_droplet) {
            const particles::Liquid & l = droplet.liquid;
            const char * saturation = l.pressure_curve.given() ? "tabulated" : l.antoine ? "Antoine" : "Clausius-Clapeyron";
            solid_text += ", liquid of vapor " + vapor_name + " (density " + logging::real(l.density) + ", specific heat " +
                          logging::real(l.specific_heat) + ", latent heat " + logging::real(l.latent_heat) + " at " +
                          logging::real(l.boiling_temperature) + " K, " + saturation + " saturation pressure), " +
                          (droplet.model == particles::Evaporation::D2_LAW ? "d^2-law" : "Abramzon-Sirignano") +
                          " evaporation" +
                          (droplet.flash == particles::FlashBoiling::ADACHI ? ", flash boiling (Adachi et al.)" : "") +
                          (breakup.model == particles::BreakupModel::TAB     ? ", TAB breakup (O'Rourke-Amsden)"
                           : breakup.model == particles::BreakupModel::KH_RT ? ", KH-RT breakup (B0 " + logging::real(breakup.B0) +
                                                                                   ", B1 " + logging::real(breakup.B1) + ")"
                                                                             : std::string()) +
                          (flash_breakup() ? ", flash breakup (Senda et al.)" : "") +
                          ", removed below a diameter of " + logging::real(minimum_diameter);
        }
        lines.emplace_back(is_droplet ? "Droplets" : "Solid particles", solid_text);
        if (!liquid_tables.empty()) lines.emplace_back("Liquid tables", liquid_tables);
    }
    if (dispersion_column > 0) {
        std::string who = seeds_dispersed ? "seeds" : "";
        for (const auto & info : injectors.info()) {
            if (info.dispersed) who += (who.empty() ? "" : ", ") + info.name;
        }
        lines.emplace_back("Subgrid dispersion", "Langevin subgrid velocity of the eddy viscosity's subgrid energy (C_k " +
                                                     logging::real(particles::SubgridDispersion::C_K) + ", Sc_t " +
                                                     logging::real(dispersion.Sc_t) + ") for " + who);
    }
    for (const auto & q : quantities.summary()) lines.emplace_back("Particle quantity", q);
    for (const auto & p : probes.summary()) lines.emplace_back("Particle probe", p);
    for (const auto & c : crossings) {
        std::string fields;
        for (const auto & f : c.fields) fields += ", " + f.name;
        const std::string what = (c.exits ? "leaving through " : "crossing ") + c.region;
        if (c.interval > 0) {
            lines.emplace_back("Particle fluxes", c.name + ": " + what + ", every " + std::to_string(c.interval) +
                                                      " steps -> " + c.file);
        } else {
            lines.emplace_back("Particle crossings", c.name + ": " + what + fields + " -> " + c.file);
        }
    }
    for (const auto & tr : trajectories) {
        std::string line = tr.name + ": ";
        line += tr.clock.interval > 0 ? "every " + std::to_string(tr.clock.interval) + " steps"
                                      : "every " + logging::real(static_cast<double>(tr.clock.time_interval));
        if (tr.fraction < 1.0) line += ", fraction " + logging::real(tr.fraction);
        if (!tr.region.empty()) line += ", seeded in " + tr.region;
        for (const auto & f : snapshots[tr.snapshot].fields) line += ", " + f.name;
        lines.emplace_back("Particle trajectories", line + " -> " + tr.file);
    }
    for (const auto & j : injectors.summary()) lines.emplace_back("Particle injector", j);
    return lines;
}

particles::InjectionTarget Particles::injection_target() const {
    particles::InjectionTarget target;
    target.id = id;
    target.cell = cell;
    target.x = x;
    target.width = width;
    target.aux = aux;
    target.initial_aux = initial_aux;
    target.props = props;
    target.solid = is_solid;
    target.heated = heated;
    target.sphere = solid;
    target.first_quantity = width - quantities.n_integrated();
    target.dispersion = dispersion_column;
    target.at_gas = at_gas;
    return target;
}

void Particles::inject(const rtype t_now, const StateView & flow, const bool use_nccl) {
    injectors.inject(t_now, injection_target(), flow, use_nccl);
}

void Particles::inject(const rtype * t_now, const StateView & flow, const bool use_nccl) {
    injectors.inject(t_now, injection_target(), flow, use_nccl);
}

void Particles::check_capacity() const {
    if (shed_overflow.is_allocated()) {
        uint64_t n = 0;
        Kokkos::deep_copy(n, shed_overflow);
        if (distributed) n = comm::allreduce(n, comm::Op::SUM);
        if (n > 0) {
            throw std::runtime_error("particles: " + logging::count(n, "child parcel") +
                                     " of breakup found no free slot; raise [particles] capacity (particles per rank).");
        }
    }
    injectors.check_values();
    const uint64_t n = injectors.overflowed();
    if (n == 0) return;
    throw std::runtime_error("particles: " + logging::count(n, "injected particle") +
                             " found no free slot; raise [particles] capacity (particles per rank).");
}
