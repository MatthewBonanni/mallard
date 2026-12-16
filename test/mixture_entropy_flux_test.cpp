/**
 * @file mixture_entropy_flux_test.cpp
 * @author Matthew Bonanni (mbonanni001@gmail.com)
 * @brief Entropy-conservative flux of gas mixtures (two_point = "gouasmi")
 *        and its entropy-stable dissipation.
 * @version 0.1
 * @date 2026-12-09
 *
 * @copyright Copyright (c) 2026 Matthew Bonanni
 *
 */

#include <gtest/gtest.h>
#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "comm.h"
#include "data_paths.h"
#include "gmsh_fixtures.h"
#include "input.h"
#include "mechanism.h"
#include "mixture_entropy_flux.h"
#include "solver.h"
#include "test_fixtures.h"
#include "thermo.h"

namespace {

const std::string H2O2 = source_dir() + "/mechanisms/h2o2.yaml";

/** @brief A tolerance for double builds, or its counterpart for float builds. */
constexpr double tol(double in_double, double in_float) {
    return sizeof(rtype) == sizeof(double) ? in_double : in_float;
}

/**
 * @brief Periodic box [0, 1]^d of H2, O2 and N2 whose composition, T, p and u
 *        all vary: the jittered mixed mesh of quadrilaterals and triangles
 *        (2D) or hexahedra and prisms (3D), 10 steps.
 */
std::string mixture_box(const std::string & hybrid, const std::string & reconstruction = "type = \"MUSCL\"\nlimiter = \"none\"\n") {
    const std::string mesh = N_DIM == 2
                                 ? write_temp_shared("mallard_gouasmi_box.msh", jittered_mixed_mesh(10))
                                 : write_temp_shared("mallard_gouasmi_box.msh", jittered_periodic_mesh_3d(4, 0.2));
    const std::string pi2 = "6.283185307179586";
    std::ostringstream s;
    s << "[run]\nn_steps = 10\ncfl = 0.4\n[mesh]\ntype = \"file\"\nfilename = \"" << mesh << "\"\n";
    for (int d = 0; d < static_cast<int>(N_DIM); d++) {
        const char * zones[] = {"\"left\", \"right\"", "\"bottom\", \"top\"", "\"back\", \"front\""};
        s << "[[periodic]]\nzones = [" << zones[d] << "]\ntranslation = [";
        for (int i = 0; i < static_cast<int>(N_DIM); i++) s << (i ? ", " : "") << (i == d ? "1.0" : "0.0");
        s << "]\n";
    }
    s << "[initialize]\ntype = \"analytical\"\n"
      << "p = \"1.0e5 * (1 + 0.2 * cos(" << pi2 << " * x))\"\n"
      << "T = \"600 * (1 + 0.4 * sin(" << pi2 << " * (x + y)))\"\n"
      << "u = [\"80 * sin(" << pi2 << " * x) * cos(" << pi2 << " * y)\", \"-80 * cos(" << pi2 << " * x) * sin(" << pi2
      << " * y) + 30\"" << (N_DIM == 3 ? ", \"20 * sin(" + pi2 + " * x)\"" : "") << "]\n"
      << "X = { H2 = \"0.3 * (1 + sin(" << pi2 << " * y))\", O2 = \"0.2\", N2 = \"0.6 - 0.3 * sin(" << pi2 << " * y)\" }\n"
      << "[numerics]\nriemann_solver = \"HLLC\"\nconvective_flux = \"hybrid\"\n[numerics.hybrid]\n" << hybrid
      << "[numerics.face_reconstruction]\n" << reconstruction << "[output]\ncheck_interval = 1000000\n"
      << "[physics]\ntype = \"euler\"\ngas = \"mixture\"\nmechanism = \"" << H2O2 << "\"\n";
    return s.str();
}

// A threshold of 1 never selects the dissipation
const std::string CENTRAL = "sensor_threshold = 1.0\n";

std::unique_ptr<Solver> run(const std::string & input) {
    auto solver = std::make_unique<Solver>();
    solver->init(parse_toml(input));
    solver->run();
    return solver;
}

struct Rates {
    double entropy;   // sum_c V_c v(U_c) . dU_c/dt, the rate of the entropy -rho s
    double scale;     // sum_c V_c |v . dU/dt|
    double mass;      // max over cells of |sum_k d(rho Y_k)/dt - d rho/dt| ...
    double mass_scale;  // ... and of |d rho/dt|
};

/**
 * @brief The semi-discrete rates of the solver's state, with the entropy
 *        variables v_k = g_k / T - |u|^2 / (2 T), v_m = u / T, v_E = -1 / T
 *        from the mechanism's own thermodynamics (up to constants of each
 *        species, whose totals the scheme conserves).
 */
Rates rates(Solver & solver) {
    using namespace chemistry;
    const Mechanism mech = read_mechanism(H2O2, "");
    const auto thermo = make_thermo_table<Kokkos::HostSpace>(mech);
    const auto & names = solver.get_species_names();
    const uint32_t ns = static_cast<uint32_t>(names.size());
    std::vector<uint32_t> index(ns);
    for (uint32_t k = 0; k < ns; k++) index[k] = static_cast<uint32_t>(mech.species_index(names[k]));
    const auto mesh = solver.get_mesh();
    State rhs("rhs", mesh->n_cells, ns);
    solver.calc_rhs(solver.state(), rhs, 0.0_r);
    solver.update_primitives();
    solver.copy_device_to_host();
    auto h_flow = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), rhs.flow);
    auto h_species = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), rhs.species);
    Rates r{};
    for (uint32_t c = 0; c < mesh->n_owned(); c++) {
        const double rho = double(solver.h_conservatives(c, 0));
        const double T = double(solver.h_primitives(c, N_DIM + 1)), beta = 1.0 / T;
        double u[N_DIM], u2 = 0.0;
        FOR_I_DIM {
            u[i] = double(solver.h_conservatives(c, 1 + i)) / rho;
            u2 += u[i] * u[i];
        }
        const auto powers = thermo.powers(T);
        const double V = double(mesh->h_cell_measure(c));
        double rate = 0.0, scale = 0.0, species_mass = 0.0;
        for (uint32_t k = 0; k < ns; k++) {
            const double rho_k = double(solver.h_species(c, k));
            species_mass += double(h_species(c, k));
            // Species absent from the box (radicals, water) stay absent
            if (rho_k <= 0.0) continue;
            const double R_k = GAS_CONSTANT * thermo.inv_W(index[k]);
            const double v = R_k * (thermo.h_RT(index[k], powers) - thermo.s_R(index[k], powers) + std::log(T) +
                                    std::log(rho_k)) -
                             0.5 * beta * u2;
            const double term = v * double(h_species(c, k));
            rate += term;
            scale += std::abs(term);
        }
        FOR_I_DIM {
            rate += beta * u[i] * double(h_flow(c, 1 + i));
            scale += std::abs(beta * u[i] * double(h_flow(c, 1 + i)));
        }
        rate -= beta * double(h_flow(c, N_DIM + 1));
        scale += std::abs(beta * double(h_flow(c, N_DIM + 1)));
        r.entropy += V * rate;
        r.scale += V * scale;
        r.mass = std::max(r.mass, std::abs(species_mass - double(h_flow(c, 0))));
        r.mass_scale = std::max(r.mass_scale, std::abs(double(h_flow(c, 0))));
    }
    const auto sums = comm::allreduce(std::array<double, 2>{r.entropy, r.scale}, comm::Op::SUM);
    const auto maxes = comm::allreduce(std::array<double, 2>{r.mass, r.mass_scale}, comm::Op::MAX);
    return {sums[0], sums[1], maxes[0], maxes[1]};
}

} // namespace

TEST(GouasmiFlux, ConservesEntropyOnAJitteredMixedMeshWhereKeepAndApecDoNot) {
    // Every interior face satisfies Tadmor's condition with the cells' values,
    // so the semi-discrete entropy changes by round-off only, through faces of
    // several quadrature rules and non-orthogonal normals; the species fluxes
    // add up to the mass flux
    auto ec = run(mixture_box(CENTRAL + "two_point = \"gouasmi\"\n"));
    const Rates r = rates(*ec);
    EXPECT_GT(r.scale, 1.0);
    EXPECT_NEAR(r.entropy, 0.0, tol(1e-12, 1e-4) * r.scale);
    EXPECT_LT(r.mass, tol(1e-12, 1e-4) * r.mass_scale);
    for (const std::string other : {"central = \"cell_averages\"\n", "two_point = \"pep\"\ncentral = \"cell_averages\"\n"}) {
        auto solver = run(mixture_box(CENTRAL + other));
        const Rates o = rates(*solver);
        EXPECT_GT(std::abs(o.entropy), 1e-6 * o.scale) << other;
    }
}

TEST(GouasmiFlux, DissipationDissipatesEntropyAndBlendsWithTheRiemannSolver) {
    // Entropy-stable dissipation on every face: the entropy falls
    auto es = run(mixture_box("dissipation = \"entropy_stable\"\nupwind_floor = 1.0\n"));
    const Rates r = rates(*es);
    EXPECT_LT(r.entropy, -1e-4 * r.scale);
    EXPECT_LT(r.mass, tol(1e-12, 1e-4) * r.mass_scale);
    // Half the Riemann solver's flux, its upwinded species included, and half
    // the entropy-conservative one: the species still add up to the mass
    auto blended = run(mixture_box("two_point = \"gouasmi\"\nupwind_floor = 0.5\n"));
    const Rates h = rates(*blended);
    EXPECT_LT(h.mass, tol(1e-12, 1e-4) * h.mass_scale);
    EXPECT_GT(std::abs(h.entropy), 1e-6 * h.scale);
}

TEST(GouasmiFlux, IsForGasMixturesWithSpeciesThermodynamicsAndTheCellsValues) {
    const std::string ok = mixture_box("two_point = \"gouasmi\"\n");
    EXPECT_NO_THROW(Solver().init(parse_toml(ok)));
    auto replaced = [&](const std::string & from, const std::string & to) {
        std::string s = ok;
        s.replace(s.find(from), from.size(), to);
        return s;
    };
    EXPECT_THROW(Solver().init(parse_toml(replaced("two_point = \"gouasmi\"\n",
                                                   "two_point = \"gouasmi\"\ncentral = \"reconstructed\"\n"))),
                 InputError);
    EXPECT_THROW(Solver().init(parse_toml(replaced("convective_flux", "double_flux = true\nconvective_flux"))), InputError);
    EXPECT_THROW(Solver().init(parse_toml(replaced("two_point = \"gouasmi\"\n", "two_point = \"ranocha\"\n"))), InputError);
    // entropy_stable takes it by default with a mixture
    EXPECT_NO_THROW(Solver().init(parse_toml(replaced("two_point = \"gouasmi\"\n", "dissipation = \"entropy_stable\"\n"))));
}

namespace {

/** @brief L1 error of p, relative to its largest value, of the H2/O2/Ar-N2 shock tube at t = 0.2 ms on 200 cells. */
double shock_tube_error(const std::string & flux) {
    const uint32_t n = 200;
    std::ostringstream s;
    s << "[run]\nt_stop = 2.0e-4\ncfl = 0.25\n[mesh]\ntype = \"cartesian\"\nNx = " << n << "\nNy = 1\nLx = 1.0\nLy = "
      << 1.0 / n << "\n" << (N_DIM == 3 ? "Nz = 1\nLz = " + std::to_string(1.0 / n) + "\n" : "")
      << "[initialize]\ntype = \"analytical\"\np = \"x < 0.5 ? 1.0e5 : 1.0e4\"\nT = \"x < 0.5 ? 1000.0 : 300.0\"\n"
      << "u = " << (N_DIM == 2 ? "[\"0.0\", \"0.0\"]" : "[\"0.0\", \"0.0\", \"0.0\"]") << "\n"
      << "X = { H2 = \"x < 0.5 ? 2 : 0\", O2 = \"x < 0.5 ? 1 : 0\", AR = \"x < 0.5 ? 7 : 0\", N2 = \"x < 0.5 ? 0 : 1\" }\n";
    const char * zones[] = {"left", "right", "bottom", "top", "back", "front"};
    for (int k = 0; k < 2 * static_cast<int>(N_DIM); k++) {
        s << "[[boundaries]]\nname = \"" << zones[k] << "\"\ntype = \""
          << (k < 2 ? "outlet_extrapolation" : "symmetry") << "\"\n";
    }
    s << "[numerics]\nriemann_solver = \"HLLC\"\n" << flux
      << "[numerics.face_reconstruction]\ntype = \"MUSCL\"\n[output]\ncheck_interval = 1000000\n"
      << "[physics]\ntype = \"euler\"\ngas = \"mixture\"\nmechanism = \"" << H2O2 << "\"\n";
    Solver solver;
    solver.set_distributed(false);
    solver.init(parse_toml(s.str()));
    solver.run();
    solver.update_primitives();
    solver.copy_device_to_host();
    std::ifstream in(source_dir() + "/test/data/chemistry/shock_tube_" + std::to_string(n) + ".csv");
    std::vector<double> p_ref;
    std::string line;
    bool header = true;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        if (header) {
            header = false;
            continue;
        }
        std::stringstream fields(line);
        std::string field;
        for (int i = 0; i <= 3; i++) std::getline(fields, field, ',');
        p_ref.push_back(std::stod(field));
    }
    double err = 0.0, scale = 0.0;
    for (uint32_t c = 0; c < n; c++) {
        const auto i = static_cast<size_t>(double(solver.get_mesh()->h_cell_coords(c, 0)) * n);
        const double p = double(solver.h_primitives(c, N_DIM));
        err += std::isfinite(p) ? std::abs(p - p_ref[i]) / n : std::numeric_limits<double>::infinity();
        scale = std::max(scale, p_ref[i]);
    }
    return err / scale;
}

} // namespace

TEST(GouasmiFlux, CapturesTheShockTubeWithTheCompressionSensor) {
    // The Ducros sensor hands the shock to the dissipation; the rest of the
    // tube, the contact between the two gases included, takes the
    // entropy-conservative flux
    const double riemann = shock_tube_error("");
    const double keep = shock_tube_error("convective_flux = \"hybrid\"\n[numerics.hybrid]\ncentral = \"cell_averages\"\n");
    const double hybrid = shock_tube_error("convective_flux = \"hybrid\"\n[numerics.hybrid]\ntwo_point = \"gouasmi\"\n");
    const double es = shock_tube_error("convective_flux = \"hybrid\"\n[numerics.hybrid]\ndissipation = \"entropy_stable\"\n");
    std::cout << "L1 error of p: Riemann solver " << riemann << ", KEEP " << keep << ", gouasmi " << hybrid << ", entropy_stable " << es << "\n";
    // Measured: 1.09 times KEEP's on the same cell values, and 2.8 times the
    // Riemann solver's with the first-order entropy-stable dissipation
    EXPECT_LT(hybrid, 1.25 * keep);
    EXPECT_LT(es, 3.5 * riemann);
}

TEST(GouasmiFlux, LogMeanOfTraceDensitiesStaysFinite) {
    // Trace species reach densities whose squares underflow, which turned the
    // log mean's series test into 0 / 0 (single precision diverged)
    const rtype a = static_cast<rtype>(1e3) * std::numeric_limits<rtype>::min();
    EXPECT_NEAR(double(riemann::ln_mean_or_zero(a, 2.0_r * a) / a), 1.0 / std::log(2.0), tol(1e-12, 1e-5));
    EXPECT_NEAR(double(riemann::ln_mean_or_zero(a, a) / a), 1.0, tol(1e-12, 1e-5));
    EXPECT_EQ(riemann::ln_mean_or_zero(0.0_r, 1.0_r), 0.0_r);
}

namespace {

const std::string ENTROPY_INTEGRALS =
    "[integrals]\ninterval = 1000000\nentropy = true\nfile = \"mixture_entropy_budget.csv\"\n";

/** @brief sum_c V rho s = sum_k rho_k (s0_k(T) - R_k ln(rho_k T)), as rates() takes the entropy variables. */
double mixture_entropy(Solver & solver) {
    using namespace chemistry;
    const Mechanism mech = read_mechanism(H2O2, "");
    const auto thermo = make_thermo_table<Kokkos::HostSpace>(mech);
    const auto & names = solver.get_species_names();
    solver.update_primitives();
    solver.copy_device_to_host();
    const auto mesh = solver.get_mesh();
    double sum = 0.0;
    for (uint32_t c = 0; c < mesh->n_owned(); c++) {
        const double T = double(solver.h_primitives(c, N_DIM + 1));
        const auto powers = thermo.powers(T);
        for (uint32_t k = 0; k < names.size(); k++) {
            const double rho_k = double(solver.h_species(c, k));
            if (rho_k <= 0.0) continue;
            const uint32_t i = static_cast<uint32_t>(mech.species_index(names[k]));
            const double R_k = GAS_CONSTANT * thermo.inv_W(i);
            sum += rho_k * R_k * (thermo.s_R(i, powers) - std::log(rho_k * T)) * double(mesh->h_cell_measure(c));
        }
    }
    return comm::allreduce(sum, comm::Op::SUM);
}

} // namespace

TEST(EntropyBudget, MixtureProductionVanishesForGouasmisFluxAndIsTheRateOfItsDissipation) {
    auto ec = run(mixture_box(CENTRAL + "two_point = \"gouasmi\"\n") + ENTROPY_INTEGRALS);
    const Rates r = rates(*ec);
    const EntropyBudget b = ec->entropy_budget();
    EXPECT_NEAR(double(b.production), 0.0, tol(1e-12, 1e-4) * r.scale);
    const double s = mixture_entropy(*ec);
    EXPECT_NEAR(double(b.entropy), s, tol(1e-11, 1e-4) * std::abs(s));
    auto es = run(mixture_box("dissipation = \"entropy_stable\"\nupwind_floor = 1.0\n") + ENTROPY_INTEGRALS);
    const Rates e = rates(*es);
    const EntropyBudget d = es->entropy_budget();
    EXPECT_GT(double(d.production), 1e-4 * e.scale);
    EXPECT_NEAR(double(d.production), -e.entropy, tol(1e-12, 1e-4) * e.scale);
    std::filesystem::remove("mixture_entropy_budget.csv");
}

TEST(EntropyBudget, NeedsTheMixturesEnergyConserved) {
    std::string input = mixture_box("two_point = \"pep\"\n");
    input.replace(input.find("convective_flux"), 15, "double_flux = true\nconvective_flux");
    EXPECT_NO_THROW(Solver().init(parse_toml(input)));
    EXPECT_THROW(Solver().init(parse_toml(input + ENTROPY_INTEGRALS)), InputError);
}
