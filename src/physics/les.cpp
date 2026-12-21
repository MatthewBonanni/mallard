/**
 * @file les.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Input of the subgrid-scale models.
 * @version 0.1
 * @date 2026-10-05
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include "les.h"

#include <cmath>

#include "input.h"
#include "plugins.h"

namespace {

const std::unordered_map<SGSModel, std::string> SGS_MODEL_NAMES = {
    {SGSModel::SMAGORINSKY, "Smagorinsky"},
    {SGSModel::WALE, "WALE"},
    {SGSModel::VREMAN, "Vreman"},
    {SGSModel::SIGMA, "Sigma"},
    {SGSModel::PLUGIN, "a plugin's model"},
};

} // namespace

rtype LES::default_constant(const SGSModel model) {
    switch (model) {
        case SGSModel::SMAGORINSKY:
            return 0.17_r;
        case SGSModel::WALE:
            return 0.5_r;
        case SGSModel::VREMAN:
            return 0.07_r;
        case SGSModel::PLUGIN:
            return 1.0_r;
        default:
            return 1.35_r;
    }
}

LES LES::from_input(const Input & input, const bool species) {
    const Input & table = input.at("les");
    if (!table.is_table()) throw InputError("[les] must be a table.");
    if (find_value_or<std::string>(input, "physics", "type", "euler") != "navier_stokes") {
        throw InputError("[les] needs physics.type = \"navier_stokes\".");
    }
    LES les;
    const std::string name = find_value_or<std::string>(table, "model", N_DIM == 3 ? "sigma" : "wale");
    if (N_DIM == 2 && name == "sigma") {
        throw InputError("les.model = \"sigma\" vanishes for every two-dimensional flow; use \"wale\" or \"vreman\" in "
                         "2D builds.");
    }
    auto models = SGS_MODELS; // the key catalog lists the models this build accepts
    if (N_DIM == 2) models.erase("sigma");
    for (const std::string & plugin_model : plugins::subgrid_models(input)) models.emplace(plugin_model, SGSModel::PLUGIN);
    les.model = find_option(models, "les.model", name, line_of(table, "model"))->second;
    DefaultBy constants{.key = "les.model", .defaults = {}};
    for (const auto & [model_name, model] : models) {
        constants.defaults[model_name] = input_detail::toml_text(default_constant(model));
    }
    record_default_by("les.C", std::move(constants));
    les.C = find_real_or(table, "C", dim::none, default_constant(les.model));
    les.Pr_t = find_real_or(table, "Pr_t", dim::none, 0.9_r);
    record_when("les.Sc_t", "physics.gas = \"mixture\" or \"flamelet\", or particles.subgrid_dispersion");
    if (species) les.Sc_t = find_real_or(table, "Sc_t", dim::none, 0.9_r);
    const std::string width = find_value_or<std::string>(table, "filter_width", N_DIM == 3 ? "scotti" : "volume");
    if (N_DIM == 2 && width == "scotti") throw InputError("les.filter_width = \"scotti\" is for 3D builds.");
    std::unordered_map<std::string, bool> widths = {{"volume", false}};
    if (N_DIM == 3) widths.emplace("scotti", true);
    les.scotti = find_option(widths, "les.filter_width", width, line_of(table, "filter_width"))->second;
    les.dynamic = find_value_or<bool>(table, "dynamic", false);
    if (les.dynamic && les.model == SGSModel::PLUGIN) {
        throw InputError({.key = "les.dynamic", .line = line_of(table, "dynamic"),
                          .message = "a plugin's model has no dynamic procedure: the procedure test-filters the "
                                     "model's operator inside Mallard's own kernels",
                          .fix = "Remove dynamic, and give the model's constant as C",
                          .docs = "docs/guide/plugins.md#sgs-models"});
    }
    const std::string gradients = find_value_or<std::string>(table, "gradients", "least_squares");
    const std::unordered_map<std::string, bool> gradient_options = {{"least_squares", false},
                                                                    {"reconstruction", true}};
    les.reconstruction_gradients =
        find_option(gradient_options, "les.gradients", gradients, line_of(table, "gradients"))->second;
    for (const auto & [key, value] : std::initializer_list<std::pair<const char *, rtype>>{
             {"C", les.C}, {"Pr_t", les.Pr_t}, {"Sc_t", les.Sc_t}}) {
        if (!(value > 0.0_r)) throw InputError(std::string("les.") + key + " must be positive.");
    }
    return les;
}

double LES::scotti_factor(const double h1, const double h2, const double h3) {
    const double l1 = std::log(h1 / h3), l2 = std::log(h2 / h3);
    return std::cosh(std::sqrt(4.0 / 27.0 * (l1 * l1 - l1 * l2 + l2 * l2)));
}

report::Summary LES::summary() const {
    using logging::real;
    report::Summary s;
    s.setting("LES", SGS_MODEL_NAMES.at(model) + ", filter width V^(1/" + std::to_string(N_DIM) + ")" +
                         (scotti ? " times Scotti's f(a_1, a_2)" : "") +
                         (reconstruction_gradients ? ", gradients of the reconstruction polynomials" : "") +
                         (dynamic ? "; C from the global dynamic procedure" : ""));
    s.quantity("LES C", real(double(C)), "-", dynamic ? "model constant of the first step" : "model constant");
    s.quantity("LES Pr_t", real(double(Pr_t)), "-", "turbulent Prandtl number");
    s.quantity("LES Sc_t", real(double(Sc_t)), "-", "turbulent Schmidt number");
    return s;
}
