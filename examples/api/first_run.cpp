// The first run of the C++ tutorial (docs/guide/cpp_api.md#tutorial): an input file, run as mallard -i runs it.
//
//     mallard new sod sod && cd sod && ../build/first_run input.toml
// <docs:all>
#include <iostream>
#include <mallard/mallard.h>

int main(int argc, char ** argv) {
    mallard::Session session(argc, argv);  // MPI and Kokkos; takes --kokkos-num-threads=N out of argv
    mallard::Solver solver(mallard::Case::from_toml_file(argc > 1 ? argv[1] : "input.toml"));
    const int status = solver.run();  // setup, every step to the case's stop condition, the final output
    std::cout << solver.step_count() << " steps to t = " << solver.time() << " s\n";
    return status;
}
// </docs:all>
