/**
 * @file flamelet.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Tabulated chemistry in the solver: the flamelet/progress-variable gas.
 * @version 0.1
 * @date 2026-11-20
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include "flamelet.h"

#include <algorithm>
#include <stdexcept>

#include "common.h"
#include "diagnostic_code.h"
#include "log.h"

namespace flamelet {

namespace {

/**
 * @brief The device gas of a table that meets the fpv / saghafian2015 contract: its record of the
 *        solver's fields and the bounds of C, float32 when every one of them is float32 in the file.
 */
Gas<Kokkos::HostSpace> make_gas(const Table & table) {
    std::vector<std::string> fields = Gas<>::solver_fields();
    fields.insert(fields.end(), {"C_MIN", "C_MAX"});
    Gas<Kokkos::HostSpace> g;
    g.single = table.single(fields);
    if (g.single) {
        g.fpv32 = table.fpv_host<float>(Gas<>::solver_fields());
    } else {
        g.fpv64 = table.fpv_host<double>(Gas<>::solver_fields());
    }
    return g;
}

/** @brief The host gas in the default device's memory: copies of its records, or on host backends the records themselves. */
Gas<> to_device(const Gas<Kokkos::HostSpace> & h) {
    Gas<> g;
    g.single = h.single;
    if (h.single) {
        g.fpv32 = {on_device(h.fpv32.table), on_device(h.fpv32.bounds)};
    } else {
        g.fpv64 = {on_device(h.fpv64.table), on_device(h.fpv64.bounds)};
    }
    return g;
}

} // namespace

FlameletModel::FlameletModel(std::shared_ptr<const Table> table, const bool viscous) :
    m_table(std::move(table)), host_gas(make_gas(*m_table)), m_viscous(viscous) {
    gas = to_device(host_gas);
    auto output = [&](const std::string & field) {
        OutputField o;
        o.single = m_table->field(field)->single();
        if (o.single) o.f32 = m_table->view<3, float>(field);
        else o.f64 = m_table->view<3, double>(field);
        m_output_fields.push_back(o);
    };
    m_output_names.push_back("T_TABLE");
    m_heat_release = m_table->field("HRR") != nullptr;
    if (m_heat_release) {
        m_output_names.push_back("HRR");
        output("HRR");
    }
    const std::vector<std::string> scalars = scalar_names();
    for (const std::string & s : m_table->species()) {
        if (std::find(scalars.begin(), scalars.end(), s) != scalars.end()) continue;
        m_output_names.push_back("Y_" + s);
        output("Y_" + s);
    }
}

FlameletModel FlameletModel::from_input(const Input & input) {
    const Input & physics = input.at("physics");
    if (!physics.contains("table")) {
        throw missing_key(physics, "physics.table",
                          "Add table = \"...\": a flamelet table in Mallard's format (docs/design/table_format.md), "
                          "written by a table generator");
    }
    record_path("physics.table", {.extensions = {".h5"}});
    const std::string file = find_value<std::string>(physics, "table");
    const std::string type = find_value_or<std::string>(physics, "type", "euler");
    if (type != "euler" && type != "navier_stokes") {
        throw not_accepted(physics, "physics.type", type, {"euler", "navier_stokes"});
    }
    // The variance keys before the table, which a build without HDF5 cannot read
    const bool les = input.contains("les");
    for (const char * key : {"variance", "C_Z", "C_chi"}) {
        if (!les && physics.contains(key)) {
            throw InputError({.key = std::string("physics.") + key,
                              .line = line_of(physics, key),
                              .message = "closes the subgrid variance of Z, which exists only in LES",
                              .fix = "Remove it, or add [les]",
                              .docs = "docs/guide/flamelet.md"});
        }
    }
    Variance variance = Variance::NONE;
    double C_Z = 0.1, C_chi = 2.0;
    if (les) {
        // A thickened flame resolves the flame on the mesh: its lookups are at zero subgrid variance
        const bool thickened = input.at("les").contains("combustion");
        const std::string name = thickened && !physics.contains("variance")
                                     ? "none"
                                     : find_value_or<std::string>(physics, "variance", "algebraic");
        if (name != "none" && name != "algebraic" && name != "transported") {
            throw not_accepted(physics, "physics.variance", name, {"none", "algebraic", "transported"});
        }
        if (thickened && name != "none") {
            throw InputError({.key = "physics.variance",
                              .line = line_of(physics, "variance"),
                              .message = "variance = \"" + name + "\" does not combine with [les.combustion]: the "
                                         "thickened flame is resolved on the mesh, so the table is looked up at zero "
                                         "subgrid variance of Z",
                              .fix = "Remove variance (\"none\" is the default with [les.combustion]), or remove "
                                     "[les.combustion]",
                              .docs = "docs/guide/flamelet.md#thickened-flames"});
        }
        const bool transported = name == "transported";
        for (const char * key : {"C_Z", "C_chi"}) {
            const bool own = std::string(key) == (transported ? "C_chi" : "C_Z");
            if ((name == "none" || !own) && physics.contains(key)) {
                throw InputError({.key = std::string("physics.") + key,
                                  .line = line_of(physics, key),
                                  .message = std::string("is a constant of variance = \"") +
                                             (std::string(key) == "C_Z" ? "algebraic" : "transported") +
                                             "\", not of \"" + name + "\"",
                                  .fix = std::string("Remove ") + key,
                                  .docs = "docs/guide/flamelet.md"});
            }
        }
        if (name != "none") {
            variance = transported ? Variance::TRANSPORTED : Variance::ALGEBRAIC;
            const char * key = transported ? "C_chi" : "C_Z";
            double & constant = transported ? C_chi : C_Z;
            constant = static_cast<double>(find_real_or(physics, key, dim::none, static_cast<rtype>(constant)));
            if (!(transported ? constant > 0.0 : constant >= 0.0)) {
                throw InputError({.key = std::string("physics.") + key,
                                  .line = line_of(physics, key),
                                  .message = transported ? "must be positive" : "must not be negative",
                                  .docs = "docs/guide/flamelet.md"});
            }
        }
    }
    std::shared_ptr<const Table> table;
    try {
        table = std::make_shared<const Table>(Table::read(file));
        if (table->model() != "fpv") throw std::runtime_error(file + ": its model is \"" + table->model() + "\", not \"fpv\"");
    } catch (const InputError &) {
        throw;
    } catch (const std::runtime_error & e) {
        throw InputError({.key = "physics.table",
                          .line = line_of(physics, "table"),
                          .message = e.what(),
                          .docs = "docs/guide/flamelet.md"});
    }
    if (table->transport() != "unity-lewis") {
        logging::warning(diagnostic_code::TABLE_TRANSPORT,
                         file + ": its flamelets were computed with \"" + table->transport() +
                             "\" transport, while the flamelet gas diffuses Z, C and enthalpy at unity Lewis number. "
                             "Generate the table with unity-lewis transport, unless differential diffusion in the "
                             "flamelets is what is studied");
    }
    FlameletModel model(table, type == "navier_stokes");
    model.m_file = file;
    model.m_variance = variance;
    model.m_les = les;
    model.m_C_Z = C_Z;
    model.m_C_chi = C_chi;
    model.gas.second_moment = model.host_gas.second_moment = variance == Variance::TRANSPORTED;
    return model;
}

double FlameletModel::burnt_progress(const double Z) const {
    return host_gas.burnt(Z);
}

Thermo FlameletModel::thermo(const double Z, const double C, const double Zvar) const {
    return host_gas.thermo(host_gas.locate(Z, Zvar, C));
}

void FlameletModel::conservatives(const double p, const double T, const double * u, const double Z, const double C,
                                  double * U, double * rhoY) const {
    const Thermo th = thermo(Z, C);
    const double rho = p / (th.R * T);
    double u2 = 0.0;
    for (int i = 0; i < N_DIM; i++) u2 += u[i] * u[i];
    U[0] = rho;
    for (int i = 0; i < N_DIM; i++) U[1 + i] = rho * u[i];
    U[N_DIM + 1] = rho * (th.energy(T) + 0.5 * u2);
    rhoY[Gas<>::Z] = rho * Z;
    rhoY[Gas<>::C] = rho * C;
    if (gas.second_moment) rhoY[Gas<>::Z2] = rho * Z * Z;
}

void FlameletModel::surrogates(const double T, const double Z, const double C, double & gamma, double & e0) const {
    const Thermo th = thermo(Z, C);
    gamma = th.gamma(T);
    e0 = th.energy(T) - th.cv(T) * T;
}

void FlameletModel::outputs(const double rho, const double Z, const double C, const double Zvar, double * out) const {
    const Point<3> p = host_gas.locate(Z, Zvar, C);
    out[0] = host_gas.thermo(p).T0;
    for (size_t i = 0; i < m_output_fields.size(); i++) {
        const OutputField & o = m_output_fields[i];
        out[1 + i] = o.single ? o.f32(p, 0) : o.f64(p, 0);
    }
    if (m_heat_release) {
        double rho0 = 0.0;
        host_gas.evaluate(p, &host_gas.source_fields[1], 1, &rho0);
        const double r = rho / rho0;
        out[1] *= r * r;
    }
}

report::Summary FlameletModel::summary() const {
    report::Summary s;
    s.setting("Gas", "flamelet/progress variable (" + m_table->model() + ", " + m_table->thermodynamics() + ")");
    s.setting("Table", m_file + " (" + m_table->generator() + ", " + std::to_string(m_table->axes()[0].nodes.size()) +
                           " x " + std::to_string(m_table->axes()[1].nodes.size()) + " x " +
                           std::to_string(m_table->axes()[2].nodes.size()) + " nodes" +
                           (host_gas.single ? ", float32" : "") + ")");
    s.setting("Mechanism", m_table->mechanism());
    if (m_viscous) s.setting("Transport", "from the table, unity Lewis number");
    if (m_variance == Variance::ALGEBRAIC) {
        s.setting("Subgrid variance", "algebraic, C_Z Delta^2 |grad Z|^2 with C_Z = " + logging::real(m_C_Z));
    } else if (m_variance == Variance::TRANSPORTED) {
        s.setting("Subgrid variance", "transported second moment Z2, chi_sgs = C_chi (D + D_t) Zvar / Delta^2 with "
                                      "C_chi = " + logging::real(m_C_chi));
    } else if (m_les) {
        s.setting("Subgrid variance", "none: lookups at zero variance of Z (Sz = 0)");
    }
    return s;
}

} // namespace flamelet
