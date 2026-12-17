// The snippets of the C++ API guide (docs/guide/cpp_api.md) after its tutorial, as one program: a small shock tube,
// swept over the CFL number, configured with typed configs, checked, its state set, run with callbacks and a log
// sink, and an error caught.
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include <mallard/config.h>
#include <mallard/mallard.h>

namespace config = mallard::config;

const char * input = R"(
[run]
n_steps = 20
cfl = 0.8

[mesh]
type = "cartesian"
Nx = 32
Ny = 2
Lx = 1.0
Ly = 0.0625

[physics]
type = "euler"
gamma = 1.4
p_ref = "1 atm"
T_ref = "288.15 K"
rho_ref = 1.225

[initialize]
type = "analytical"
rho = "x < 0.5 ? 1.0 : 0.125"
u = [0.0, 0.0]
p = "x < 0.5 ? 1e5 : 1e4"

[integrals]
interval = 1

[[write_data]]
prefix = "solut/flow"
format = "vtu"
fields = ["RHO"]
interval = 10

[[boundaries]]
name = "left"
type = "symmetry"

[[boundaries]]
name = "right"
type = "symmetry"

[[boundaries]]
name = "bottom"
type = "symmetry"

[[boundaries]]
name = "top"
type = "symmetry"

[[probes]]
name = "tube"
region = "domain"
fields = ["P"]
reductions = ["max"]
interval = 1
reductions_file = "tube.csv"
)";

int main(int argc, char ** argv) {
    mallard::Session session(argc, argv);
    const bool root = session.rank() == 0;
    std::filesystem::create_directories("solut");
    const mallard::Case base = mallard::Case::from_toml(input);

    // <docs:sweep>
    for (const std::string cfl : {"0.3", "0.5", "0.7"}) {
        const std::string dir = "cfl_" + cfl;
        std::filesystem::create_directories(dir);
        const mallard::Case c = base.set("run.cfl", std::stod(cfl))
                                    .set("write_data[0].prefix", dir + "/flow")
                                    .set("output.run_log", dir + "/mallard.jsonl");
        mallard::Solver solver(c.save(dir + "/input.toml"));
        solver.run();
    }
    // </docs:sweep>

    // <docs:typed>
    const mallard::Case c = mallard::Case::from_toml(input)
        .set(config::Run().cfl(0.5).t_stop(mallard::Quantity(0.2, "ms")))
        .set(config::Numerics().face_reconstruction(config::NumericsFaceReconstruction().type("TENO").order(5)))
        .set(config::Probes(1).name("wall").fields({"P"}).point({0.95, 0.03}).file("wall.csv"));
    // </docs:typed>

    // <docs:check>
    const mallard::CheckReport r = c.check();
    for (const mallard::CheckUnusedKey & k : r.unused_keys) std::cerr << k.key << ": did you mean " << k.suggestion << "\n";
    if (r.ok && root) std::cout << "dt " << r.time_step->dt << " s, " << r.cost->wall_per_time << " wall s per s\n";
    for (const mallard::InputKey & k : r.keys) {
        if (root && !k.set && !k.type.empty()) std::cout << k.path << " = " << k.value << " " << k.unit << " (default)\n";
    }
    // </docs:check>

    mallard::Solver solver(c);

    // <docs:log>
    std::ofstream log("solver.log");
    solver.set_log([&](const mallard::LogMessage & m) { log << m.text << "\n"; });
    // </docs:log>

    // <docs:state>
    solver.setup();  // the initial state, set by the input
    mallard::Field rho = solver.writable_field("RHO", mallard::Memory::host);
    if (rho.type == mallard::ScalarType::float64) {  // a double-precision build
        auto * values = static_cast<double *>(rho.data);
        for (int64_t i = 0; i < rho.shape[0]; i++) values[i * rho.strides[0]] *= 1.01;
    }
    solver.commit_state();
    // </docs:state>

    // <docs:callbacks>
    solver.on_step([root](mallard::Solver & s) {
        if (auto p = s.monitor("tube_MAX_P"); p && p->value > 1.2e5 && root) std::cout << "high pressure at " << s.time() << "\n";
    });
    // </docs:callbacks>

    // <docs:progress>
    solver.on_progress([root](const mallard::Progress & p) {
        if (root) std::cout << p.step << " " << p.fraction << "\n";
    });
    solver.on_output([](const mallard::Output & o) { std::cout << "wrote " << o.path << "\n"; });
    // </docs:progress>

    // <docs:advance>
    while (solver.advance_to(solver.time() + 5e-5)) {
        if (auto p = solver.monitor("wall_P"); p && root) std::cout << solver.time() << " " << p->value << "\n";
    }
    // </docs:advance>
    const int status = solver.finish();

    // <docs:errors>
    try {
        mallard::Solver misspelled(c.set("run.cfll", 0.5));
        misspelled.setup();
    } catch (const mallard::Error & e) {
        std::cerr << "error " << e.code() << ": " << e.what() << "\n";
    }
    // </docs:errors>
    return status;
}
