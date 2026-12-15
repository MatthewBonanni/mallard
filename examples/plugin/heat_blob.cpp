// A Mallard plugin: the source type heat_blob, a Gaussian heat release q = rate exp(-|x - center|^2 / radius^2),
// the boundary type ramped_inflow, a state entering normal to the boundary at speed (1 + ramp t), and the SGS
// model strain, Smagorinsky's operator sqrt(2 S:S) (the start of a model of your own).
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
#include <cmath>
#include <string>
#include <vector>

#include <mallard/plugin.h>

using mallard::plugin::Cell;
using mallard::plugin::Exterior;
using mallard::plugin::Face;
using mallard::plugin::Keys;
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
    double rho;    // kg/m^3
    double p;      // Pa
    double speed;  // m/s at t = 0
    double ramp;   // 1/s

    explicit RampedInflow(Keys & keys)
        : rho(keys.real("rho", "kg/m^3")), p(keys.real("p", "Pa")), speed(keys.real("speed", "m/s")),
          ramp(keys.real_or("ramp", "1/s", 0.0)) {}

    // Runs in a kernel over the entry's faces at every Runge-Kutta stage: the state outside each face
    KOKKOS_FUNCTION void operator()(const Face & face, Exterior & exterior) const {
        const double s = speed * (1.0 + ramp * static_cast<double>(face.t()));
        exterior.rho = static_cast<Real>(rho);
        for (int d = 0; d < dim; d++) exterior.u[d] = static_cast<Real>(s * -face.normal(d));
        exterior.p = static_cast<Real>(p);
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

MALLARD_PLUGIN("heat_blob", "1.0.0", registry) {
    registry.source<HeatBlob>("heat_blob", "Gaussian heat release: rate exp(-|x - center|^2 / radius^2)");
    registry.boundary<RampedInflow>("ramped_inflow", "inflow normal to the boundary at speed (1 + ramp t)");
    registry.subgrid_model<Strain>("strain", "Smagorinsky's operator sqrt(2 S:S)");
}
