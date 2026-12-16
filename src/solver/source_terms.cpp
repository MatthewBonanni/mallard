/**
 * @file source_terms.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Source terms of [[sources]] and [source].
 * @version 0.1
 * @date 2026-10-15
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include "source_terms.h"
#include "gated.h"

#include <algorithm>
#include <array>
#include <sstream>

#include "comm.h"
#include "diagnostic_code.h"
#include "expression.h"
#include "input.h"
#include "plugins.h"
#include "region_input.h"
#include "region_motion.h"

namespace sources {

namespace {

const std::array<std::string, N_FIXED> FIXED_NAMES = {
    "x", "y", "z", "t", "rho", "u_x", "u_y", "u_z", "p", "T",
    "mean_rho", "mean_rhou_x", "mean_rhou_y", "mean_rhou_z", "mean_rhoE", "mean_ke", "copy"};

/** @brief A species name as an expression variable: other characters than letters, digits and _ become _. */
std::string identifier(const std::string & name) {
    std::string s = name;
    for (char & c : s) {
        if (!std::isalnum(static_cast<unsigned char>(c)) && c != '_') c = '_';
    }
    return s;
}

/**
 * @brief Sum of values over the owned cells of every rank (of this rank's
 *        cells if the mesh is not distributed) in global cell order, so that
 *        it is the same bit for bit on any number of ranks.
 */
double ordered_sum(const Mesh & mesh, const std::vector<double> & values) {
    const uint32_t n_owned = mesh.n_owned();
    std::vector<uint64_t> ids;
    std::vector<double> local;
    for (uint32_t c = 0; c < n_owned; c++) {
        if (values[c] == 0.0) continue;
        ids.push_back(mesh.h_global_cell(c));
        local.push_back(values[c]);
    }
    if (mesh.n_global_cells > 0) {
        ids = comm::allgatherv(ids);
        local = comm::allgatherv(local);
    }
    std::vector<size_t> order(ids.size());
    for (size_t i = 0; i < order.size(); i++) order[i] = i;
    std::sort(order.begin(), order.end(), [&ids](const size_t a, const size_t b) { return ids[a] < ids[b]; });
    double sum = 0.0;
    for (const size_t i : order) sum += local[i];
    return sum;
}

bool reads_solution(const kexpr::Program & p, const uint16_t n_variables) {
    for (uint16_t i = RHO; i < n_variables; i++) {
        if (i >= MEAN_RHO && i < N_FIXED) continue;
        if (p.uses(i)) return true;
    }
    return false;
}

bool reads_means(const kexpr::Program & p) {
    for (uint16_t i = MEAN_RHO; i < COPY; i++) {
        if (p.uses(i)) return true;
    }
    return false;
}

/**
 * @brief Adds the static field (if any) and the terms of every owned cell to
 *        a sink(c, column, value per unit volume); species terms also add
 *        their mass to column 0.
 */
template <typename Sink>
struct TermKernel {
    Kokkos::View<rtype **, Kokkos::LayoutRight> field;
    Kokkos::View<Term *> terms;
    kexpr::ProgramTable<> programs;
    Kokkos::View<double **, Kokkos::LayoutRight> weights;
    CellFields fields;
    Kokkos::View<double *> means;
    Kokkos::View<rtype> time;
    Kokkos::View<double *> integrals;
    uint32_t n_species;
    Sink sink;

    KOKKOS_INLINE_FUNCTION void operator()(const uint32_t c) const {
        for (uint32_t col = 0; col < field.extent(1); col++) sink(c, col, double(field(c, col)));
        CellVariables vars{fields, c, time.data() ? double(time()) : 0.0, means.data(), n_species};
        for (uint32_t j = 0; j < terms.extent(0); j++) {
            const Term & term = terms(j);
            const double w = term.weights < 0 ? 1.0 : weights(term.weights, c);
            if (w == 0.0) continue;
            vars.copy = term.copy;
            double scale = term.scale;
            if (term.integral >= 0) {
                const double integral = integrals(term.integral);
                scale = integral > 0.0 ? 1.0 / integral : 0.0;
            }
            const double v = programs(term.program, vars) * w * scale;
            sink(c, term.column, v);
            if (term.column >= N_CONSERVATIVE) sink(c, 0, v);
        }
    }
};

/** @brief Adds to the RHS: the flow block times the cell measure, species per unit volume. */
struct AddToRhs {
    StateView flow;
    SpeciesView rhoY;
    Kokkos::View<rtype *> measure;

    KOKKOS_INLINE_FUNCTION void operator()(const uint32_t c, const uint32_t col, const double v) const {
        if (col < N_CONSERVATIVE) {
            flow(c, col) += static_cast<rtype>(v) * measure(c);
        } else {
            rhoY(c, col - N_CONSERVATIVE) += static_cast<rtype>(v);
        }
    }
};

/** @brief Sums the values per unit volume into a (cell, column) field. */
struct Accumulate {
    Kokkos::View<rtype **, Kokkos::LayoutRight> out;

    KOKKOS_INLINE_FUNCTION void operator()(const uint32_t c, const uint32_t col, const double v) const {
        out(c, col) += static_cast<rtype>(v);
    }
};

} // namespace

namespace {

/** @brief A [[sources]] entry with a type: a plugin's source, made from the entry's keys. */
SourceTerms::PluginEntry read_plugin(const Input & input, const Input & entry, const std::string & where,
                                     const std::string & type_name, const std::vector<std::string> & species) {
    SourceTerms::PluginEntry p;
    p.where = where;
    p.type = type_name;
    p.label = contains_optional(entry, "name") ? find_value<std::string>(entry, "name") : where;
    const plugins::SourceType * type = plugins::source_type(input, p.type);
    if (!type) {
        Diagnostic d;
        d.key = where + ".type";
        d.line = line_of(entry, "type");
        d.valid = plugins::source_types(input);
        d.message = "\"" + p.type + "\" is no source type of the plugins this input loads";
        d.suggestion = suggest_value(p.type, d.valid);
        d.fix = "Load the plugin that defines it (plugins = [\"path/to/libplugin.so\"] at the top of the input), or "
                "leave type out for a source of expressions";
        d.docs = "docs/guide/plugins.md";
        throw InputError(d);
    }
    plugins::Keys keys(entry, species);
    try {
        p.source = type->make(keys, p.type);
    } catch (const InputError &) {
        throw;
    } catch (const std::exception & e) {
        throw InputError(where + ": the plugin's source " + p.type + " failed: " + e.what());
    }
    return p;
}

} // namespace

std::vector<std::pair<const Input *, std::string>> SourceTerms::tables_of(const Input & input) {
    std::vector<std::pair<const Input *, std::string>> out;
    if (input.contains("source")) {
        const Input & s = input.at("source");
        if (s.contains("rho") || s.contains("rhou") || s.contains("rhoE")) out.emplace_back(&s, "source");
    }
    if (input.contains("sources")) {
        if (!input.at("sources").is_array()) throw InputError("sources must be an array of tables: [[sources]].");
        const auto & list = input.at("sources").as_array();
        for (size_t i = 0; i < list.size(); i++) out.emplace_back(&list[i], "sources[" + std::to_string(i) + "]");
    }
    return out;
}

SourceTerms::Read SourceTerms::read(const Input & input, const std::vector<std::string> & species,
                                    region::Regions & regions) {
    Read out;
    std::vector<std::string> & names = out.variables;
    names.assign(FIXED_NAMES.begin(), FIXED_NAMES.end());
    if constexpr (N_DIM == 2) names[U_Z] = names[MEAN_RHOU_Z] = "";
    for (const auto & s : species) names.push_back("Y_" + identifier(s));
    for (const auto & s : species) names.push_back("X_" + identifier(s));
    record_case_variables(std::vector<std::string>(names.begin() + static_cast<std::ptrdiff_t>(N_FIXED), names.end()));
    for (size_t i = N_FIXED; i < names.size(); i++) {
        for (size_t j = N_FIXED; j < i; j++) {
            if (names[i] == names[j]) throw InputError("sources: species " + names[i] + " are ambiguous as variables.");
        }
    }
    const uint16_t n_variables = static_cast<uint16_t>(names.size());
    const bool mixture = !species.empty();
    for (const auto & [entry, where] : tables_of(input)) {
        const bool legacy = where == "source";
        if (!entry->is_table()) throw InputError(where + " must be a table.");
        if (!legacy) {
            if (const auto type = find_optional<std::string>(*entry, "type", "a source of expressions")) {
                out.plugins.push_back(read_plugin(input, *entry, where, *type, species));
                continue;
            }
        }
        Entry & e = out.entries.emplace_back();
        e.where = where;
        if (legacy && entry->contains("time_dependent") && !entry->at("time_dependent").is_boolean()) {
            throw InputError("source.time_dependent must be true or false.");
        }
        e.label = !legacy && contains_optional(*entry, "name") ? find_value<std::string>(*entry, "name") : where;
        e.total = !legacy && find_value_or<bool>(*entry, "total", false);
        const bool total = e.total;
        // A total is integrated over the region: per unit volume times a volume
        const auto per = [total](const Dimension & d) { return total ? d.times(dim::length, 3) : d; };
        auto & values = e.values;
        if (entry->contains("rho")) {
            if (mixture) {
                throw InputError(where + ".rho: in gas mixtures mass enters through rhoY (rho gains their sum).");
            }
            values.emplace_back(0u, quantity_or_expression(entry->at("rho"), where + ".rho", per(dim::mass_source)), "rho",
                                where + ".rho", line_of(entry->at("rho")));
        }
        if (entry->contains("rhou")) {
            const Input & v = entry->at("rhou");
            if (!v.is_array() || v.as_array().size() != N_DIM) {
                throw InputError(where + ".rhou must have " + std::to_string(N_DIM) + " components.");
            }
            FOR_I_DIM values.emplace_back(1u + i,
                                          quantity_or_expression(v.as_array()[i], where + ".rhou",
                                                                 per(dim::momentum_source)),
                                          "rhou_" + std::string(1, "xyz"[i]), where + ".rhou[" + std::to_string(i) + "]",
                                          line_of(v.as_array()[i]));
        }
        if (entry->contains("rhoE")) {
            values.emplace_back(uint32_t(N_DIM + 1),
                                quantity_or_expression(entry->at("rhoE"), where + ".rhoE", per(dim::power_density)),
                                "rhoE", where + ".rhoE", line_of(entry->at("rhoE")));
        }
        if (entry->contains("rhoY")) {
            if (!mixture) throw InputError(where + ".rhoY needs a gas mixture.");
            if (!entry->at("rhoY").is_table()) throw InputError(where + ".rhoY must be a table of species.");
            for (const auto & [name, value] : entry->at("rhoY").as_table()) {
                const auto k = std::find(species.begin(), species.end(), name);
                if (k == species.end()) throw InputError(where + ".rhoY: no species " + name + " in the mechanism.");
                values.emplace_back(uint32_t(N_CONSERVATIVE + (k - species.begin())),
                                    quantity_or_expression(value, where + ".rhoY." + name, per(dim::mass_source)),
                                    "rhoY_" + name, where + ".rhoY." + name, line_of(value));
            }
        }
        if (values.empty()) throw InputError(where + " sets none of rho, rhou, rhoE, rhoY.");

        for (const auto & [column, text, name, key, line] : values) {
            kexpr::Program p = compile_expression(key, line, text, names);
            if (total) {
                for (uint16_t i = 0; i < n_variables; i++) {
                    if (i != TIME && i != COPY && p.uses(i)) {
                        throw InputError(where + "." + name + ": with total = true, values may depend on t and copy only (got " +
                                         names[i] + "); the region gives the distribution.");
                    }
                }
            }
            e.per_copy = e.per_copy || p.uses(COPY);
            e.programs.push_back(std::move(p));
        }

        if (!legacy && entry->contains("region")) {
            const Input & value = entry->at("region");
            region::require_full_dimension(regions.get(value, where + ".region"), value, where + ".region");
            e.region = &value;
        } else if (e.per_copy) {
            throw InputError(where + ": copy is the index of a region's copy, but there is no region.");
        }
    }
    return out;
}

SourceTerms::SourceTerms(const Input & input, const std::shared_ptr<Mesh> & mesh_,
                         const std::vector<std::string> & species, const CellFields & fields_,
                         region::Regions & regions, const bool use_nccl) :
    mesh(mesh_), fields(fields_), n_species(static_cast<uint32_t>(species.size())) {
    Read read_terms = read(input, species, regions);
    const uint16_t n_variables = static_cast<uint16_t>(read_terms.variables.size());
    const uint32_t n_owned = mesh->n_owned();
    for (PluginEntry & p : read_terms.plugins) {
        m_summary.setting("Source " + p.label, "plugin type " + p.type + " (" + plugins::source_type(input, p.type)->description + ")");
        plugin_sources.push_back(std::move(p));
    }
    m_time = !plugin_sources.empty();
    m_expressions = !read_terms.entries.empty();
    m_empty = !m_expressions && plugin_sources.empty();
    if (!m_expressions) return;
    if (read_terms.entries.front().where == "source" && input.at("source").contains("time_dependent")) {
        logging::warning(diagnostic_code::KEY_IGNORED,
                         "source.time_dependent is ignored: expressions of t are re-evaluated at every stage.");
    }

    std::vector<double> measure(n_owned);
    for (uint32_t c = 0; c < n_owned; c++) measure[c] = double(mesh->h_cell_measure(c));
    const double volume = ordered_sum(*mesh, measure);

    std::vector<Term> static_terms, dyn_terms;
    std::vector<std::vector<double>> weight_rows;
    int32_t n_totals = 0;
    for (Entry & e : read_terms.entries) {
        const std::string & where = e.where;
        const std::string & label = e.label;
        const bool total = e.total, per_copy = e.per_copy;
        const auto & values = e.values;
        std::vector<kexpr::Program> & compiled = e.programs;

        // The parts the terms apply to: the region, or each of its copies if they read copy
        struct Part {
            int32_t row = -1, integral = -1;
            double scale = 1.0;
        };
        std::vector<Part> parts(1);
        std::string region_text = "everywhere";
        bool moves = false;
        if (e.region) {
            const Input & value = *e.region;
            const region::Region & r = regions.get(value, where + ".region");
            region::require_full_dimension(r, value, where + ".region");
            moves = r.moving() || r.solution();
            const uint32_t n_parts = per_copy ? std::max<uint32_t>(1, static_cast<uint32_t>(r.copies().size())) : 1;
            parts.assign(n_parts, Part{});
            double integral = 0.0;
            for (uint32_t k = 0; k < n_parts; k++) {
                std::vector<double> fractions = r.solution()  ? std::vector<double>(mesh->n_cells, 0.0)
                                                : n_parts > 1 ? region::cell_fractions(*mesh, r.copy(k))
                                                              : regions.fractions(value, where + ".region");
                std::vector<double> weighted(n_owned);
                for (uint32_t c = 0; c < n_owned; c++) weighted[c] = fractions[c] * measure[c];
                const double part = ordered_sum(*mesh, weighted);
                if (!moves && !(part > 0.0)) {
                    throw InputError(where + ".region " + (n_parts > 1 ? "copy " + std::to_string(k) + " " : "") +
                                     "contains no part of any cell.");
                }
                integral += part;
                parts[k].row = static_cast<int32_t>(weight_rows.size());
                parts[k].scale = total && part > 0.0 ? 1.0 / part : 1.0;
                if (moves) {
                    Moving m;
                    m.fractions = n_parts > 1 ? regions.moving(*mesh, r.copy(k), species, fields)
                                              : regions.moving(*mesh, r, species, fields);
                    m.row = static_cast<uint32_t>(parts[k].row);
                    if (total) m.integral = parts[k].integral = n_totals++;
                    moving.push_back(std::move(m));
                }
                weight_rows.push_back(std::move(fractions));
            }
            std::ostringstream text;
            text << r.summary();
            if (r.solution()) {
                text << ", from the solution";
            } else if (moves) {
                text << ", moving";
            } else {
                m_summary.quantity(label + " region " + (N_DIM == 2 ? "area" : "volume"), logging::real(integral),
                                   units::column(N_DIM == 2 ? "m^2" : "m^3"), "the region's part of the mesh");
            }
            if (n_parts > 1) text << ", each of " << n_parts << " copies";
            region_text = text.str();
        }

        std::string kinds;
        for (size_t v = 0; v < compiled.size(); v++) {
            kexpr::Program & p = compiled[v];
            const bool time = p.uses(TIME) || moves, solution = reads_solution(p, n_variables), mean = reads_means(p);
            m_time = m_time || time;
            m_means = m_means || mean;
            for (uint32_t k = 0; k < parts.size(); k++) {
                Term term;
                term.program = static_cast<uint32_t>(programs.size());
                term.column = std::get<0>(values[v]);
                term.weights = parts[k].row;
                term.scale = total ? (parts[k].row < 0 ? 1.0 / volume : parts[k].scale) : 1.0;
                term.integral = total ? parts[k].integral : -1;
                term.copy = static_cast<double>(k);
                (time || solution || mean ? dyn_terms : static_terms).push_back(term);
            }
            programs.push_back(std::move(p));
            const std::string kind = mean ? "domain averages" : (solution ? "solution" : (time ? "t" : ""));
            if (!kind.empty() && kinds.find(kind) == std::string::npos) kinds += (kinds.empty() ? "" : ", ") + kind;
        }
        std::string text;
        for (const auto & v : values) text += (text.empty() ? "" : ", ") + std::get<2>(v);
        text += total ? " (integrated totals)" : " (per unit volume)";
        text += kinds.empty() ? ", steady" : ", of " + kinds;
        m_summary.setting("Source " + label, text + "; " + region_text);
    }

    std::vector<const kexpr::Program *> pointers;
    for (const auto & p : programs) pointers.push_back(&p);
    table = kexpr::ProgramTable<>(pointers);
    const size_t n_rows = weight_rows.size();
    weights = Kokkos::View<double **, Kokkos::LayoutRight>("source_weights", n_rows, mesh->n_cells);
    auto h_weights = Kokkos::create_mirror_view(weights);
    for (size_t r = 0; r < n_rows; r++) {
        for (uint32_t c = 0; c < mesh->n_cells; c++) h_weights(r, c) = weight_rows[r][c];
    }
    Kokkos::deep_copy(weights, h_weights);
    if (n_totals > 0) {
        integral_sums = ExactSums(static_cast<uint32_t>(n_totals), n_owned, mesh->n_global_cells > 0, use_nccl);
        integrands = Kokkos::View<double **, Kokkos::LayoutLeft>("source_integrands", n_owned, size_t(n_totals));
    }
    means = Kokkos::View<double *>("source_means", N_MEANS);
    if (m_means) {
        mean_terms = Kokkos::View<double *[N_MEANS + 1]>("source_mean_terms", mesh->n_owned());
        mean_sums = ExactSums(N_MEANS + 1, mesh->n_owned(), mesh->n_global_cells > 0, use_nccl);
    }
    auto upload = [](const std::vector<Term> & terms, const std::string & label) {
        Kokkos::View<Term *> v(label, terms.size());
        Kokkos::deep_copy(v, Kokkos::View<const Term *, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(terms.data(),
                                                                                                    terms.size()));
        return v;
    };
    dynamic_terms = upload(dyn_terms, "source_dynamic_terms");
    if (!static_terms.empty()) {
        const Kokkos::View<Term *> terms = upload(static_terms, "source_static_terms");
        static_field = Kokkos::View<rtype **, Kokkos::LayoutRight>("source_static_field", mesh->n_cells,
                                                                   N_CONSERVATIVE + n_species);
        gated::parallel_for("source_static_field", n_owned,
                             TermKernel<Accumulate>{{}, terms, table, weights, fields, means, {}, {}, n_species,
                                                    Accumulate{static_field}});
    }
    check_loops();
}

void SourceTerms::update_means(const State & solution) {
    const StateView U = solution.flow;
    const Kokkos::View<rtype *> V = mesh->cell_measure;
    const Kokkos::View<double *[N_MEANS + 1]> terms = mean_terms;
    gated::parallel_for("source_mean_terms", mesh->n_owned(), KOKKOS_LAMBDA(const uint32_t c) {
        const double v = double(V(c)), rho = double(U(c, 0));
        double m[3] = {0.0, 0.0, 0.0};
        FOR_I_DIM m[i] = double(U(c, 1 + i));
        terms(c, 0) = v;
        terms(c, 1) = rho * v;
        for (int i = 0; i < 3; i++) terms(c, 2 + i) = m[i] * v;
        terms(c, 5) = double(U(c, N_DIM + 1)) * v;
        terms(c, 6) = 0.5 * (m[0] * m[0] + m[1] * m[1] + m[2] * m[2]) / rho * v;
    });
    mean_sums.sum(terms);
    const Kokkos::View<double *> sums = mean_sums.sums(), m = means;
    gated::parallel_for("source_means", 1, KOKKOS_LAMBDA(const int) {
        for (int i = 0; i < N_MEANS; i++) m(i) = sums(i + 1) / sums(0);
    });
}

SourceTerms::~SourceTerms() = default;

void SourceTerms::move(const Kokkos::View<rtype> & time) {
    const Kokkos::View<double **, Kokkos::LayoutRight> w = weights;
    const Kokkos::View<double **, Kokkos::LayoutLeft> terms = integrands;
    const Kokkos::View<rtype *> V = mesh->cell_measure;
    const uint32_t n_owned = mesh->n_owned();
    for (const Moving & m : moving) {
        m.fractions->update(time);
        const Kokkos::View<double *> f = m.fractions->fractions();
        const uint32_t row = m.row;
        const int32_t k = m.integral;
        gated::parallel_for("source_moving_weights", mesh->n_cells, KOKKOS_LAMBDA(const uint32_t c) {
            w(row, c) = f(c);
            if (k >= 0 && c < n_owned) terms(c, k) = f(c) * double(V(c));
        });
    }
    if (integrands.is_allocated()) integral_sums.sum(integrands);
}

void SourceTerms::add(const State & solution, const State & rhs, const Kokkos::View<rtype> & stage_time) {
    if (m_expressions) {
        if (m_means) update_means(solution);
        if (!moving.empty()) move(stage_time);
        gated::parallel_for("rhs_source_terms", mesh->n_owned(),
                             TermKernel<AddToRhs>{static_field, dynamic_terms, table, weights, fields, means, stage_time,
                                                  integral_sums.sums(), n_species,
                                                  AddToRhs{rhs.flow, rhs.species, mesh->cell_measure}});
    }
    if (plugin_sources.empty()) return;
    add_plugins(solution, stage_time, rhs.flow.data(), rhs.flow.stride(0), rhs.flow.stride(1), rhs.species.data(),
                rhs.species.stride(0), rhs.species.stride(1), mesh->cell_measure.data());
}

void SourceTerms::add_plugins(const State & solution, const Kokkos::View<rtype> & time, rtype * flow,
                              const size_t flow_stride, const size_t flow_column_stride, rtype * species,
                              const size_t species_stride, const size_t species_column_stride,
                              const rtype * measure) const {
    mallard::plugin::SourceLaunch l;
    l.n_cells = mesh->n_owned();
    l.n_species = n_species;
    l.gate = gated::flag();
    l.time = time.data();
    l.U = {solution.flow.data(), solution.flow.stride(0), solution.flow.stride(1)};
    l.W = {fields.W.data(), fields.W.stride(0), fields.W.stride(1)};
    l.x = {fields.coords.data(), fields.coords.stride(0), fields.coords.stride(1)};
    if (n_species > 0) l.Y = {fields.Y.data(), fields.Y.stride(0), fields.Y.stride(1)};
    l.inv_W = fields.inv_W.data();
    l.R = fields.R;
    l.R_universal = fields.R_universal;
    l.measure = measure;
    l.flow = {flow, flow_stride, flow_column_stride};
    l.species = {species, species_stride, species_column_stride};
    for (const PluginEntry & p : plugin_sources) p.source->add(l);
}

void SourceTerms::evaluate(const State & solution, const Kokkos::View<rtype> & time,
                           const Kokkos::View<rtype **, Kokkos::LayoutRight> & out) {
    gated::fill(out, 0.0_r);
    if (m_empty) return;
    if (m_expressions) {
        if (m_means) update_means(solution);
        if (!moving.empty()) move(time);
        gated::parallel_for("source_values", mesh->n_owned(),
                             TermKernel<Accumulate>{static_field, dynamic_terms, table, weights, fields, means, time,
                                                    integral_sums.sums(), n_species,
                                                    Accumulate{out}});
    }
    if (plugin_sources.empty()) return;
    add_plugins(solution, time, out.data(), out.stride(0), 1, out.data() + N_CONSERVATIVE, out.stride(0), 1, nullptr);
}

void SourceTerms::check_loops() const {
    if (!table.loops) return;
    const uint32_t stopped = comm::allreduce(table.stopped(), comm::Op::MAX);
    if (stopped > 0) throw InputError(programs[stopped - 1].runaway_error());
}

} // namespace sources
