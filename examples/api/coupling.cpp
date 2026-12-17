// Coupling through callbacks (docs/guide/api_cookbook.md#coupling-through-callbacks): a shock tube closed at its right
// end by a lumped model of a tank, which another code would compute. After every step the tank reads the mean
// pressure at the end of the tube from a probe, advances its own state, and pulls the gas of the last cells toward its
// pressure by setting the solver's state.
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

#include <mallard/config.h>
#include <mallard/mallard.h>

namespace config = mallard::config;
using config::Expression;
using mallard::Quantity;

mallard::Case shock_tube() {
    mallard::Case c = mallard::Case::from_toml("")
                          .set(config::Run().t_stop(Quantity(1.0, "ms")).cfl(0.8))
                          .set(config::Mesh().type("cartesian").Nx(64).Ny(4).Lx(Quantity(1.0, "m")).Ly(Quantity(62.5, "mm")))
                          .set(config::Physics().type("euler").gamma(1.4).p_ref(Quantity(1.0, "atm"))
                                   .T_ref(Quantity(288.15, "K")).rho_ref(1.225))
                          .set(config::Initialize().type("analytical").u({0.0, 0.0})
                                   .rho(Expression("x < 0.5 ? 1.0 : 0.125")).p(Expression("x < 0.5 ? 1e5 : 1e4")));
    const std::vector<std::string> zones = {"left", "right", "bottom", "top"};
    for (std::size_t i = 0; i < zones.size(); i++) c = c.set(config::Boundaries(i).name(zones[i]).type("symmetry"));
    return c;
}

/** @brief Scales the conservative variables of the cells with x > x_from by factor(cell): density and pressure
 * change together, velocity and temperature do not. */
template <typename T, typename Factor>
void scale_cells(mallard::Field & state, const mallard::Field & centroid, double x_from, Factor factor) {
    auto * q = static_cast<T *>(state.data);
    const auto * x = static_cast<const T *>(centroid.data);
    for (int64_t i = 0; i < state.shape[0]; i++) {
        if (static_cast<double>(x[i * centroid.strides[0]]) <= x_from) continue;
        const double f = factor(i);
        for (int64_t v = 0; v < state.shape[1]; v++) {
            T & value = q[i * state.strides[0] + v * state.strides[1]];
            value = static_cast<T>(static_cast<double>(value) * f);
        }
    }
}

template <typename T>
double value(const mallard::Field & f, int64_t i) {
    return static_cast<double>(static_cast<const T *>(f.data)[i * f.strides[0]]);
}

int main(int argc, char ** argv) {
    mallard::Session session(argc, argv);
    const bool root = session.rank() == 0;

    // <docs:coupling>
    const mallard::Case c = shock_tube().set(
        config::Probes(0).name("end").region(config::Region().type("half_space").point({0.9, 0.0}).normal({-1.0, 0.0}))
            .fields({"P"}).reductions({"mean"}).interval(1));
    mallard::Solver solver(c);
    solver.set_log([](const mallard::LogMessage &) {});

    struct Tank {
        double p = 1e4;               // Pa
        double time_constant = 2e-4;  // s
        double advance(double p_tube, double dt) { return p += (p_tube - p) * dt / time_constant; }
    } tank;
    double last_time = 0.0, last_print = -1.0;

    solver.on_step([&](mallard::Solver & s) {
        const double p_end = s.monitor("end_MEAN_P")->value;  // the same on every rank
        tank.advance(p_end, s.time() - last_time);
        last_time = s.time();

        const mallard::Field p = s.field("P", mallard::Memory::host);
        const mallard::Field centroid = s.field("CENTROID", mallard::Memory::host);
        mallard::Field state = s.writable_field("conservatives", mallard::Memory::host);
        const double relaxation = 0.1;  // of the gap to the tank's pressure, per step
        if (state.type == mallard::ScalarType::float64) {
            scale_cells<double>(state, centroid, 0.97, [&](int64_t i) {
                return 1.0 + relaxation * (tank.p / value<double>(p, i) - 1.0);
            });
        } else {
            scale_cells<float>(state, centroid, 0.97, [&](int64_t i) {
                return 1.0 + relaxation * (tank.p / value<float>(p, i) - 1.0);
            });
        }
        s.commit_state();

        if (root && s.time() - last_print >= 1e-4) {
            std::cout << "t = " << s.time() * 1e3 << " ms: tube end " << p_end << " Pa, tank " << tank.p << " Pa\n";
            last_print = s.time();
        }
    });
    const int status = solver.run();
    // </docs:coupling>
    if (root) std::cout << "the tank reached " << tank.p << " Pa\n";
    return tank.p > 2e4 ? status : 1;
}
