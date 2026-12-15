// A Mallard plugin: the source type heat_blob, a Gaussian heat release q = rate exp(-|x - center|^2 / radius^2),
// the boundary types ramped_inflow, a state entering normal to the boundary at speed (1 + ramp t), and
// zero_gradient, the state of the face's cell (at a back pressure if given), the SGS
// model strain, Smagorinsky's operator sqrt(2 S:S) (the start of a model of your own), and the output energy_log,
// a CSV of the kinetic and total energy in the domain.
// Build it against an installed Mallard (CMakeLists.txt), then name it in the input:
//   plugins = ["build/libheat_blob.so"]
//   [[sources]]
//   type = "heat_blob"
//   rate = "2 MW/m^3"
//   center = [0.5, 0.5]
//   [[boundaries]]
//   name = "left"
//   type = "ramped_inflow"
//   rho = 1.2
//   p = "1 atm"
//   speed = 10.0
//   ramp = 0.5
//   [les]
//   model = "strain"
//   C = 0.17
//   [[plugin_outputs]]
//   type = "energy_log"
//   interval = 10
//   file = "energy.csv"
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <mallard/plugin.h>

using mallard::plugin::Cell;
using mallard::plugin::Exterior;
using mallard::plugin::Face;
using mallard::plugin::ExecutionSpace;
using mallard::plugin::Keys;
using mallard::plugin::OutputContext;
using mallard::plugin::Rates;
using mallard::plugin::SubgridCell;
using mallard::plugin::Real;
using mallard::plugin::dim;

struct HeatBlob {
    double rate;         // W/m^3 at the center
    double radius;       // m
    double center[dim];  // m

    // Reads the entry's keys once, at setup; Mallard reports keys no read looks up
    explicit HeatBlob(Keys & keys) : rate(keys.real("rate", "W/m^3")), radius(keys.real_or("radius", "m", 0.1)) {
        const std::vector<double> c = keys.reals("center", "m");
        if (c.size() != dim) {
            keys.fail("center", "has " + std::to_string(c.size()) + " components, but this is a " +
                                    std::to_string(dim) + "D build", dim == 2 ? "Write center = [x, y]" : "Write center = [x, y, z]");
        }
        if (!(radius > 0.0)) keys.fail("radius", "must be positive", "Give the 1/e radius of the release in m");
        for (int d = 0; d < dim; d++) center[d] = c[static_cast<size_t>(d)];
    }

    // Runs in a kernel over the cells at every Runge-Kutta stage: rates per unit volume
    KOKKOS_FUNCTION void operator()(const Cell & cell, Rates & rates) const {
        double r2 = 0.0;
        for (int d = 0; d < dim; d++) {
            const double dx = static_cast<double>(cell.x(d)) - center[d];
            r2 += dx * dx;
        }
        rates.rhoE = static_cast<Real>(rate * Kokkos::exp(-r2 / (radius * radius)));
    }
};

struct RampedInflow {
    static constexpr int MAX_SPECIES = 64;
    double rho;    // kg/m^3
    double p;      // Pa
    double speed;  // m/s at t = 0
    double ramp;   // 1/s
    int n_species = 0;
    double Y[MAX_SPECIES] = {};  // gas mixtures: mass fractions, in the order of keys.species()

    explicit RampedInflow(Keys & keys)
        : rho(keys.real("rho", "kg/m^3")), p(keys.real("p", "Pa")), speed(keys.real("speed", "m/s")),
          ramp(keys.real_or("ramp", "1/s", 0.0)) {
        const std::vector<std::string> species = keys.species();
        if (species.empty()) return;
        const std::vector<double> y = keys.reals("Y", "1");
        if (y.size() != species.size() || species.size() > MAX_SPECIES) {
            throw std::invalid_argument("Y needs one mass fraction per species (" + std::to_string(species.size()) + ")");
        }
        n_species = static_cast<int>(y.size());
        for (int k = 0; k < n_species; k++) Y[k] = y[static_cast<std::size_t>(k)];
    }

    // Runs in a kernel over the entry's faces at every Runge-Kutta stage: the state outside each face
    KOKKOS_FUNCTION void operator()(const Face & face, Exterior & exterior) const {
        const double s = speed * (1.0 + ramp * static_cast<double>(face.t()));
        exterior.rho = static_cast<Real>(rho);
        for (int d = 0; d < dim; d++) exterior.u[d] = static_cast<Real>(s * -face.normal(d));
        exterior.p = static_cast<Real>(p);
        for (int k = 0; k < n_species; k++) exterior.Y(k) = static_cast<Real>(Y[k]);
    }
};

struct ZeroGradient {
    double p = -1.0;  // Pa, the back pressure; negative: none

    explicit ZeroGradient(Keys & keys) : p(keys.real_or("p", "Pa", -1.0)) {}

    // The state of the face's cell, at the back pressure if one is given; mixtures keep the cell's composition
    KOKKOS_FUNCTION void operator()(const Face & face, Exterior & exterior) const {
        const mallard::plugin::Interior w = face.interior();
        exterior.rho = w.rho;
        for (int d = 0; d < dim; d++) exterior.u[d] = w.u[d];
        exterior.p = w.p;
        if (p > 0.0) {
            exterior.rho = static_cast<Real>(w.rho * p / w.p);
            exterior.p = static_cast<Real>(p);
        }
    }
};

struct Strain {
    explicit Strain(Keys &) {}

    // Runs in a kernel over the cells wherever Mallard updates the eddy viscosity: the operator D, 1/s, of
    // nu_t = C^2 Delta^2 D
    KOKKOS_FUNCTION double operator()(const SubgridCell & cell) const {
        double g[3][3];
        cell.gradient(g);
        double s = 0.0;
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                const double s_ij = 0.5 * (g[i][j] + g[j][i]);
                s += s_ij * s_ij;
            }
        }
        return Kokkos::sqrt(2.0 * s);
    }
};

// Host code, called on every rank when due and at the run's end: may keep state and write files. Each rank writes
// its own cells' sums (file.r<rank> with several ranks); MPI_Allreduce on MPI_Comm_f2c(context.comm) would total them
struct EnergyLog {
    std::string file;
    std::ofstream out;
    uint64_t last_step = std::numeric_limits<uint64_t>::max();

    explicit EnergyLog(Keys & keys) : file(keys.string("file")) {}

    void operator()(const OutputContext & context) {
        if (context.last && context.step == last_step) return;  // written at this step already
        if (!out.is_open()) {
            out.open(context.n_ranks > 1 ? file + ".r" + std::to_string(context.rank) : file);
            out << "step,t,kinetic_energy,total_energy\n";
            out.precision(17);
        }
        const auto U = context.U;
        const Real * volume = context.volume;
        double kinetic = 0.0, total = 0.0;
        Kokkos::parallel_reduce(
            "energy_log", Kokkos::RangePolicy<ExecutionSpace, Kokkos::IndexType<uint32_t>>(0u, context.n_cells),
            KOKKOS_LAMBDA(const uint32_t c, double & k, double & e) {
                double m2 = 0.0;
                for (int d = 0; d < dim; d++) {
                    const double m = static_cast<double>(U(c, static_cast<size_t>(1 + d)));
                    m2 += m * m;
                }
                const double V = static_cast<double>(volume[c]);
                k += 0.5 * m2 / static_cast<double>(U(c, 0)) * V;
                e += static_cast<double>(U(c, dim + 1)) * V;
            },
            kinetic, total);
        out << context.step << ',' << context.t << ',' << kinetic << ',' << total << '\n';
        out.flush();
        last_step = context.step;
    }
};

MALLARD_PLUGIN("heat_blob", "1.0.0", registry) {
    registry.source<HeatBlob>("heat_blob", "Gaussian heat release: rate exp(-|x - center|^2 / radius^2)");
    registry.boundary<RampedInflow>("ramped_inflow", "inflow normal to the boundary at speed (1 + ramp t)");
    registry.boundary<ZeroGradient>("zero_gradient", "the state of the face's cell, at the back pressure p if given");
    registry.subgrid_model<Strain>("strain", "Smagorinsky's operator sqrt(2 S:S)");
    registry.output<EnergyLog>("energy_log", "kinetic and total energy in the domain, a CSV row per call");
}
