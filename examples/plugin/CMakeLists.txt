# A Mallard plugin, built against an installed Mallard:
#   cmake -S examples/plugin -B build-plugin -DCMAKE_PREFIX_PATH=<Mallard's install prefix>
# Use the C++ compiler Mallard was built with (for CUDA builds, Kokkos's nvcc_wrapper).
cmake_minimum_required(VERSION 3.27)
project(heat_blob LANGUAGES CXX)

set(MALLARD_DIM 2 CACHE STRING "The dimension of the solver the plugin is for: 2 or 3")
find_package(Mallard REQUIRED COMPONENTS plugin${MALLARD_DIM}d)

add_library(heat_blob MODULE heat_blob.cpp)
target_link_libraries(heat_blob PRIVATE Mallard::plugin${MALLARD_DIM}d)
