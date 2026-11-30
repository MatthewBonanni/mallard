// The C++ tutorial (docs/guide/cpp_api.md#tutorial): a shock tube built in code with typed configs, checked, run
// with callbacks, its fields read at the end. The same program runs on several processes: mpirun -n 2 ./tutorial.
// <docs:includes>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

#include <mallard/config.h>
#include <mallard/mallard.h>

namespace config = mallard::config;
using config::Expression;
using mallard::Quantity;

/** @brief Element (i, j) of a field in host memory, whatever the build's precision. */
double at(const mallard::Field & f, int64_t i, int64_t j = 0) {
    const int64_t k = i * f.strides[0] + (f.shape.size() > 1 ? j * f.strides[1] : 0);
    if (f.type == mallard::ScalarType::float32) return static_cast<double>(static_cast<const float *>(f.data)[k]);
    return static_cast<const double *>(f.data)[k];
}
// </docs:includes>

// <docs:case>
mallard::Case shock_tube() {
    mallard::Case c = mallard::Case::from_toml("")
                          .set(config::Run().t_stop(Quantity(0.4, "ms")).cfl(0.8))
                          .set(config::Mesh().type("cartesian").Nx(64).Ny(4).Lx(Quantity(1.0, "m")).Ly(Quantity(62.5, "mm")))
                          .set(config::Physics().type("euler").gamma(1.4).p_ref(Quantity(1.0, "atm"))
                                   .T_ref(Quantity(288.15, "K")).rho_ref(1.225))
                          .set(config::Initialize().type("analytical").u({0.0, 0.0})
                                   .rho(Expression("x < 0.5 ? 1.0 : 0.125")).p(Expression("x < 0.5 ? 1e5 : 1e4")));
    const std::vector<std::string> zones = {"left", "right", "bottom", "top"};
    for (std::size_t i = 0; i < zones.size(); i++) c = c.set(config::Boundaries(i).name(zones[i]).type("symmetry"));
    return c.set(config::Probes(0).name("tube").region("domain").fields({"RHO", "P"}).reductions({"integral", "max"})
                     .interval(1).reductions_file("tube.csv"))
        .set(config::WriteData(0).prefix("solut/tube").format("vtu").fields({"RHO", "U_X", "P"})
                 .time_interval(Quantity(0.2, "ms")));
}
// </docs:case>

int main(int argc, char ** argv) {
    // <docs:session>
    mallard::Session session(argc, argv);  // MPI and Kokkos; takes --kokkos-num-threads=N out of argv
    const bool root = session.rank() == 0;  // print once, from rank 0
    // </docs:session>
    const mallard::Case c = shock_tube();

    // <docs:check>
    mallard::CheckOptions options;
    options.log = [](const mallard::LogMessage &) {};  // the report only, without the setup's console output
    const mallard::CheckReport report = c.check(options);
    for (const mallard::CheckDiagnostic & d : report.diagnostics) {
        if (root) std::cout << d.code << ": " << d.message << "\n";
    }
    if (!report.ok) return 1;
    if (root) std::cout << "dt " << report.time_step->dt << " s, " << report.cost->cells << " cells\n";
    // </docs:check>

    try {
        // <docs:run>
        mallard::Solver solver(c);
        solver.setup();
        const double mass0 = solver.monitor("tube_INTEGRAL_RHO")->value;
        double peak = 0.0;
        solver.on_step([&peak](mallard::Solver & s) { peak = std::max(peak, s.monitor("tube_MAX_P")->value); });
        solver.on_output([](const mallard::Output & o) {  // on rank 0, which writes the files
            std::cout << "wrote " << o.path << " at t = " << o.time << " s\n";
        });
        while (solver.step()) {
        }
        // </docs:run>

        // <docs:fields>
        const mallard::Field rho = solver.field("RHO", mallard::Memory::host);  // this rank's cells
        const mallard::Field centroid = solver.field("CENTROID", mallard::Memory::host);
        const mallard::Field volume = solver.field("VOLUME", mallard::Memory::host);  // cell areas in 2D, m^2
        double x_min = at(centroid, 0, 0), x_max = x_min, local_mass = 0.0;
        for (int64_t i = 0; i < rho.shape[0]; i++) {
            x_min = std::min(x_min, at(centroid, i, 0));
            x_max = std::max(x_max, at(centroid, i, 0));
            local_mass += at(rho, i) * at(volume, i);
        }
        const double mass = solver.monitor("tube_INTEGRAL_RHO")->value;  // a monitor: over every rank's cells
        if (root) {
            std::cout << solver.step_count() << " steps to t = " << solver.time() << " s; largest pressure " << peak
                      << " Pa\n"
                      << "mass " << mass << " kg/m, changed by " << std::abs(mass - mass0) / mass0 << "\n"
                      << "rank 0 of " << session.size() << " ranks holds " << rho.shape[0] << " cells, from x = "
                      << x_min << " to " << x_max << " m, and " << 100.0 * local_mass / mass << "% of the mass\n";
        }
        // </docs:fields>

        // <docs:finish>
        return solver.finish();
        // </docs:finish>
    } catch (const mallard::Error & e) {
        std::cerr << "error " << e.code() << ": " << e.what() << "\n";
        return 1;
    }
}
