// A Mallard plugin: the source type heat_blob, a Gaussian heat release q = rate exp(-|x - center|^2 / radius^2).
// Build it against an installed Mallard (CMakeLists.txt), then name it in the input:
//   plugins = ["build/libheat_blob.so"]
//   [[sources]]
//   type = "heat_blob"
//   rate = "2 MW/m^3"
//   center = [0.5, 0.5]
#include <cmath>
#include <string>
#include <vector>

#include <mallard/plugin.h>

using mallard::plugin::Cell;
using mallard::plugin::Keys;
using mallard::plugin::Rates;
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

MALLARD_PLUGIN("heat_blob", "1.0.0", registry) {
    registry.source<HeatBlob>("heat_blob", "Gaussian heat release: rate exp(-|x - center|^2 / radius^2)");
}
