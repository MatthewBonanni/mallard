/**
 * @file mixture.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Thermally perfect gas mixture: the gas model of runs with a mechanism.
 * @version 0.3
 * @date 2026-10-02
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include "mixture.h"

#include <stdexcept>

#include "input.h"

MixtureModel MixtureModel::from_input(const Input & input) {
    const Input & physics = input.at("physics");
    if (!physics.contains("mechanism")) {
        throw missing_key(physics, "physics.mechanism",
                          "Add mechanism = \"...\": a Cantera YAML file (convert Chemkin files with Cantera's "
                          "ck2yaml)");
    }
    MixtureModel model;
    record_path("physics.mechanism", {.extensions = {".yaml", ".yml"}});
    const std::string mechanism = find_value<std::string>(physics, "mechanism");
    const std::string phase = find_optional<std::string>(physics, "phase", "the mechanism's first phase").value_or("");
    try {
        model.mech = chemistry::read_mechanism(mechanism, phase);
    } catch (const std::runtime_error & e) {
        const bool no_phase = std::string(e.what()).find("has no phase") != std::string::npos;
        throw InputError({.key = no_phase ? "physics.phase" : "physics.mechanism",
                          .line = line_of(physics, no_phase ? "phase" : "mechanism"),
                          .message = e.what(),
                          .fix = no_phase ? "Set phase to one of the file's phases, or remove it to use the first" : "",
                          .docs = "docs/guide/thermochemistry.md#gas-mixtures"});
    }
    model.host_thermo = chemistry::make_thermo_table<Kokkos::HostSpace>(model.mech);
    model.gas.thermo = chemistry::make_thermo_table(model.mech);
    model.gas.n_species = model.mech.n_species();
    const std::string type = find_value_or<std::string>(physics, "type", "euler");
    if (type != "euler" && type != "navier_stokes") {
        throw not_accepted(physics, "physics.type", type, {"euler", "navier_stokes"});
    }
    if (type == "euler") {
        if (physics.contains("transport") || physics.contains("lewis") || physics.contains("soret")) {
            throw InputError("physics: transport, lewis and soret need type = \"navier_stokes\".");
        }
        return model;
    }
    record_options("physics.transport", {"constant_lewis", "mixture_averaged", "unity_lewis"});
    model.transport_name = find_value_or<std::string>(physics, "transport", "mixture_averaged");
    record_options("physics.transport", {"constant_lewis", "mixture_averaged", "unity_lewis"});
    record_models("physics.transport",
                  {{"mixture_averaged", "docs/theory/thermodynamics_transport.md#transport", "Monchick & Mason 1961"},
                   {"unity_lewis", "docs/theory/thermodynamics_transport.md#diffusion-coefficients", ""},
                   {"constant_lewis", "docs/theory/thermodynamics_transport.md#diffusion-coefficients", ""}});
    const std::map<std::string, chemistry::TransportModel> models = {
        {"mixture_averaged", chemistry::TransportModel::MIXTURE_AVERAGED},
        {"unity_lewis", chemistry::TransportModel::UNITY_LEWIS},
        {"constant_lewis", chemistry::TransportModel::CONSTANT_LEWIS}};
    const auto it = models.find(model.transport_name);
    if (it == models.end()) {
        throw not_accepted(physics, "physics.transport", model.transport_name,
                           {"constant_lewis", "mixture_averaged", "unity_lewis"});
    }
    std::vector<double> lewis;
    if (it->second == chemistry::TransportModel::CONSTANT_LEWIS) {
        lewis.assign(model.mech.n_species(), 1.0);
        if (physics.contains("lewis")) {
            const Input & entries = physics.at("lewis");
            if (!entries.is_table()) throw InputError("physics.lewis must be a table of species and Lewis numbers.");
            for (const auto & [name, value] : entries.as_table()) {
                const int32_t k = model.mech.species_index(name);
                if (k < 0) throw model.unknown_species(entries, "physics.lewis." + name, name);
                lewis[static_cast<size_t>(k)] = static_cast<double>(find_real(entries, name, dim::none));
                if (!(lewis[static_cast<size_t>(k)] > 0.0)) throw InputError("physics.lewis." + name + " must be positive.");
            }
        }
    } else if (physics.contains("lewis")) {
        throw InputError("physics.lewis needs transport = \"constant_lewis\".");
    }
    const bool soret = find_value_or<bool>(physics, "soret", false);
    if (soret && it->second != chemistry::TransportModel::MIXTURE_AVERAGED) {
        throw InputError("physics.soret needs transport = \"mixture_averaged\".");
    }
    try {
        model.gas.transport = chemistry::make_transport_table(model.mech, it->second, lewis, soret);
    } catch (const std::runtime_error & e) {
        throw InputError(std::string("physics: ") + e.what());
    }
    model.gas.viscous = true;
    return model;
}

MixtureModel MixtureModel::flamelet_from_input(const Input & input) {
    for (const char * key : {"mechanism", "phase", "transport", "lewis", "soret"}) {
        if (input.at("physics").contains(key)) {
            throw InputError({.key = std::string("physics.") + key,
                              .line = line_of(input.at("physics"), key),
                              .message = "is not read with gas = \"flamelet\": the table holds the thermodynamics, "
                                         "transport and species",
                              .fix = std::string("Remove ") + key,
                              .docs = "docs/guide/flamelet.md"});
        }
    }
    MixtureModel model;
    model.tabulated_gas = std::make_shared<const flamelet::FlameletModel>(flamelet::FlameletModel::from_input(input));
    model.gas.flamelet = model.tabulated_gas->device();
    model.gas.n_species = static_cast<uint32_t>(model.tabulated_gas->species_block().size());
    model.gas.viscous = model.tabulated_gas->viscous();
    model.transport_name = "flamelet table";
    return model;
}

InputError MixtureModel::unknown_species(const Input & table, const std::string & key, const std::string & name) const {
    std::vector<std::string> names = species_names();
    const std::string suggestion = suggest_value(name, names);
    if (names.size() > 30) names.clear();
    return InputError({.key = key,
                       .line = line_of(table, name),
                       .message = "the mechanism has no species " + name,
                       .valid = names,
                       .suggestion = suggestion,
                       .fix = "Use the species names of the mechanism file, which are case-sensitive",
                       .docs = "docs/guide/thermochemistry.md"});
}

std::vector<double> MixtureModel::mass_fractions(const Input & table, const std::string & where) const {
    if (tabulated()) {
        for (const char * key : {"X", "Y", "balance"}) {
            if (table.contains(key)) {
                throw InputError(where + "." + key + ": a flamelet gas takes its composition as Z and C, not species.");
            }
        }
        const double Z = static_cast<double>(find_real_or(table, "Z", dim::none, 0.0_r));
        if (!(Z >= 0.0 && Z <= 1.0)) throw InputError(where + ".Z must be in [0, 1].");
        double C = 0.0;
        if (table.contains("C") && table.at("C").is_string()) {
            const std::string text = find_value<std::string>(table, "C");
            if (text != "burnt") {
                throw InputError(where + ".C must be a number or \"burnt\" (the table's burnt state at Z).");
            }
            C = tabulated_gas->burnt_progress(Z);
        } else {
            C = static_cast<double>(find_real_or(table, "C", dim::none, 0.0_r));
            if (!(C >= 0.0)) throw InputError(where + ".C must not be negative.");
        }
        std::vector<double> Y(n_species(), 0.0);
        Y[flamelet::Gas<>::Z] = Z;
        Y[flamelet::Gas<>::C] = C;
        tabulated_gas->host().complete(Y);
        return Y;
    }
    record_composition(where, true);
    const bool has_X = table.contains("X"), has_Y = table.contains("Y");
    if (has_X == has_Y) {
        throw InputError(where + ": give the composition as exactly one of X and Y.");
    }
    const std::string key = has_X ? "X" : "Y";
    const Input & entries = table.at(key);
    if (!entries.is_table()) {
        throw InputError(where + "." + key + " must be a table of species and values, e.g. { O2 = 1.0, N2 = 3.76 }.");
    }
    std::vector<double> f(n_species(), 0.0);
    double sum = 0.0;
    for (const auto & [name, value] : entries.as_table()) {
        const int32_t k = mech.species_index(name);
        if (k < 0) {
            throw unknown_species(entries, where + "." + key + "." + name, name);
        }
        const double x = static_cast<double>(find_real(entries, name, dim::none));
        if (!(x >= 0.0)) throw InputError(where + "." + key + "." + name + " must not be negative.");
        f[static_cast<size_t>(k)] = x;
        sum += x;
    }
    if (!(sum > 0.0)) throw InputError(where + "." + key + " has no positive entry.");
    for (double & x : f) x /= sum;
    return has_X ? mass_fractions_from_mole(f) : f;
}

void MixtureModel::record_composition(const std::string & where, const bool required) {
    record_alternatives(where, {{"X"}, {"Y"}}, required);
    for (const char * key : {"X", "Y"}) record_names(where + "." + key, "species");
    record_reference(where + ".balance", "species");
}

bool MixtureModel::composition_varies(const Input & table) {
    if (table.contains("balance")) return true;
    for (const char * key : {"Z", "C"}) {
        if (table.contains("X") || table.contains("Y")) break;
        if (table.contains(key) && table.at(key).is_string() && table.at(key).as_string() != "burnt") return true;
    }
    for (const char * key : {"X", "Y"}) {
        if (!table.contains(key) || !table.at(key).is_table()) continue;
        for (const auto & [name, value] : table.at(key).as_table()) {
            if (value.is_string()) return true;
        }
    }
    return false;
}

std::vector<double> MixtureModel::mass_fractions_from_mole(const std::vector<double> & X) const {
    std::vector<double> Y(X.size());
    double sum = 0.0;
    for (size_t k = 0; k < X.size(); k++) {
        Y[k] = X[k] * mech.species[k].molecular_weight;
        sum += Y[k];
    }
    for (double & y : Y) y /= sum;
    return Y;
}

std::vector<double> MixtureModel::mole_fractions(const std::vector<double> & Y) const {
    if (tabulated()) return Y;
    std::vector<double> X(Y.size());
    double sum = 0.0;
    for (size_t k = 0; k < Y.size(); k++) {
        X[k] = Y[k] * host_thermo.inv_W(k);
        sum += X[k];
    }
    for (double & x : X) x /= sum;
    return X;
}

double MixtureModel::gas_constant(const std::vector<double> & Y) const {
    if (tabulated()) return tabulated_gas->thermo(Y[0], Y[1]).R;
    return host_thermo.gas_constant(chemistry::MassFractions{Y.data()});
}

double MixtureModel::energy(double T, const std::vector<double> & Y) const {
    if (tabulated()) return tabulated_gas->thermo(Y[0], Y[1]).energy(T);
    double e, cv;
    host_thermo.e_cv(T, chemistry::MassFractions{Y.data()}, e, cv);
    return e;
}

void MixtureModel::surrogates(double T, const std::vector<double> & Y, double & gamma, double & e0) const {
    if (tabulated()) {
        tabulated_gas->surrogates(T, Y[0], Y[1], gamma, e0);
        return;
    }
    const chemistry::MassFractions y{Y.data()};
    double e, cv;
    host_thermo.e_cv(T, y, e, cv);
    gamma = (cv + host_thermo.gas_constant(y)) / cv;
    e0 = e - cv * T;
}

void MixtureModel::conservatives(double p, double T, const rtype * u, const std::vector<double> & Y, rtype * U,
                                 rtype * rhoY) const {
    const double rho = p / (gas_constant(Y) * T);
    double u2 = 0.0;
    FOR_I_DIM u2 += static_cast<double>(u[i]) * static_cast<double>(u[i]);
    U[0] = static_cast<rtype>(rho);
    FOR_I_DIM U[1 + i] = static_cast<rtype>(rho * static_cast<double>(u[i]));
    U[N_DIM + 1] = static_cast<rtype>(rho * (energy(T, Y) + 0.5 * u2));
    for (uint32_t k = 0; k < n_species(); k++) rhoY[k] = static_cast<rtype>(rho * Y[k]);
}

report::Summary MixtureModel::summary() const {
    if (tabulated()) return tabulated_gas->summary();
    report::Summary s;
    s.setting("Gas", "thermally perfect mixture, " + std::to_string(n_species()) + " species");
    s.setting("Mechanism", mech.file + (mech.phase.empty() ? "" : ", phase " + mech.phase));
    if (viscous()) s.setting("Transport", transport_name + (gas.transport.thermal_diffusion ? ", Soret effect" : ""));
    return s;
}

chemistry::ReactorOptions reactor_options(const Input & input) {
    chemistry::ReactorOptions options;
    if (!input.contains("chemistry")) return options;
    const Input & table = input.at("chemistry");
    record_options("chemistry.integrator", {"bdf", "rosenbrock"});
    const std::string integrator = find_value_or<std::string>(table, "integrator", "rosenbrock");
    record_options("chemistry.integrator", {"bdf", "rosenbrock"});
    record_models("chemistry.integrator",
                  {{"bdf", "docs/theory/time_integration.md#stiff-integration-bdf", "Shampine & Reichelt 1997"},
                   {"rosenbrock", "docs/theory/time_integration.md#stiff-integration-rodas", "Hairer & Wanner 1996"}});
    if (integrator != "rosenbrock" && integrator != "bdf") {
        throw not_accepted(table, "chemistry.integrator", integrator, {"bdf", "rosenbrock"});
    }
    options.method = integrator == "bdf" ? chemistry::Integrator::BDF : chemistry::Integrator::RODAS;
    options.integrator.rtol = find_double_or(table, "rtol", dim::none, options.integrator.rtol);
    options.atol_Y = find_double_or(table, "atol", dim::none, options.atol_Y);
    if (!(options.integrator.rtol > 0.0)) throw InputError("chemistry.rtol must be positive.");
    if (!(options.atol_Y > 0.0)) throw InputError("chemistry.atol must be positive.");
    if (table.contains("sparse")) options.sparse = find_value<bool>(table, "sparse") ? 1 : 0;
    options.C_reg = find_double_or(table, "C_reg", dim::concentration_kmol, options.C_reg);
    if (!(options.C_reg > 0.0)) throw InputError("chemistry.C_reg must be positive.");
    if (table.contains("max_steps")) {
        const Input & v = table.at("max_steps");
        if (!v.is_integer() || v.as_integer() < 1) {
            throw InputError(toml::format_error("chemistry.max_steps must be a positive integer", v, "here"));
        }
        options.integrator.max_steps = static_cast<uint32_t>(v.as_integer());
    }
    return options;
}
