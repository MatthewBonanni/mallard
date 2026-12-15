cmake_minimum_required(VERSION 4.2)
project(Mallard VERSION 0.12.1 LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)

set(mallard_compiler_minimums GNU 15 Clang 22 AppleClang 21)
list(FIND mallard_compiler_minimums "${CMAKE_CXX_COMPILER_ID}" index)
if(index GREATER_EQUAL 0)
    math(EXPR index "${index} + 1")
    list(GET mallard_compiler_minimums ${index} minimum)
    if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS minimum)
        message(FATAL_ERROR
            "Mallard needs ${CMAKE_CXX_COMPILER_ID} ${minimum} or newer; this is "
            "${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION} (${CMAKE_CXX_COMPILER}). See "
            "https://github.com/MatthewBonanni/mallard/blob/main/docs/installation.md#if-your-compiler-is-too-old")
    endif()
endif()

find_package(Git QUIET)
include(GNUInstallDirs)
include(cmake/dependencies.cmake)
if(EXISTS ${PROJECT_SOURCE_DIR}/src/external)
    message(WARNING "src/external is left over from the submodules of Mallard 0.11 and older, and unused: delete it.")
endif()

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE "Release")
endif()

# Warnings for Mallard's own targets; third-party headers are included as SYSTEM
option(${PROJECT_NAME}_WARNINGS_AS_ERRORS "Treat warnings in Mallard's own code as errors" OFF)
function(mallard_target_warnings target)
    if(NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|IntelLLVM")
        return()
    endif()
    set(warnings
        -Wall -Wextra -Wpedantic -Wshadow -Wnon-virtual-dtor -Wcast-align -Wunused
        -Woverloaded-virtual -Wdouble-promotion -Wformat=2 -Wimplicit-fallthrough
        -Wconversion -Wsign-conversion)
    # nvcc rewrites functional casts such as T(x) into C-style casts before the host compiler sees them
    if(NOT mallard_nvcc)
        list(APPEND warnings -Wold-style-cast)
    endif()
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        list(APPEND warnings -Wduplicated-cond -Wlogical-op)
    else()
        # GCC's -Wnull-dereference flags code inlined from toml11, which SYSTEM cannot silence
        list(APPEND warnings -Wnull-dereference)
    endif()
    if(${PROJECT_NAME}_WARNINGS_AS_ERRORS)
        list(APPEND warnings -Werror)
        if(mallard_nvcc)
            list(APPEND warnings "SHELL:-Werror all-warnings")
        endif()
    endif()
    target_compile_options(${target} PRIVATE ${warnings})
endfunction()

# A plugin of this build (include/mallard/plugin.h), as Mallard::plugin<dim>d of an install makes one: Kokkos's
# compile options without its library, whose symbols the executable that loads the plugin gives it
function(mallard_plugin_target target dim)
    target_include_directories(${target} PRIVATE ${PROJECT_SOURCE_DIR}/include)
    if(${PROJECT_NAME}_USE_DOUBLE)
        target_compile_definitions(${target} PRIVATE MALLARD_PLUGIN_DIM=${dim} MALLARD_PLUGIN_REAL=double)
    else()
        target_compile_definitions(${target} PRIVATE MALLARD_PLUGIN_DIM=${dim} MALLARD_PLUGIN_REAL=float)
    endif()
    target_link_libraries(${target} PRIVATE $<COMPILE_ONLY:Kokkos::kokkos>)
    if(APPLE)
        target_link_options(${target} PRIVATE LINKER:-undefined,dynamic_lookup)
    endif()
endfunction()

# Intel's oneAPI compiler defaults to -fp-model=fast, which assumes no NaN or
# infinity; Mallard's NaN checks and IEEE results need the precise model
if(CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
    add_compile_options(-fp-model=precise)
endif()
# Where the CPU has FMA (arm64, or x86-64 with -march), GCC fuses multiplies and adds across
# statements and Clang within an expression, so equal expressions round differently by how
# they are written or inlined, and results differ from other CPUs'
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang" AND NOT Kokkos_ENABLE_CUDA AND NOT Kokkos_ENABLE_HIP)
    add_compile_options(-ffp-contract=off)
endif()


# libFuzzer harnesses of the input and mesh readers (test/fuzz), with every
# target built with the sanitizers of Mallard_FUZZ_SANITIZERS
option(${PROJECT_NAME}_ENABLE_FUZZING "Build the libFuzzer harnesses (Clang)" OFF)
set(${PROJECT_NAME}_FUZZ_SANITIZERS "address,undefined" CACHE STRING "Sanitizers of the fuzzing build")
if(${PROJECT_NAME}_ENABLE_FUZZING)
    if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        message(FATAL_ERROR "Mallard_ENABLE_FUZZING needs Clang (libFuzzer).")
    endif()
    add_compile_options(-fsanitize=fuzzer-no-link,${${PROJECT_NAME}_FUZZ_SANITIZERS}
                        -fno-sanitize-recover=all -fno-omit-frame-pointer)
    add_link_options(-fsanitize=${${PROJECT_NAME}_FUZZ_SANITIZERS})
endif()

# Compile-time options
option(${PROJECT_NAME}_USE_DOUBLE "Use double precision" ON)
message(STATUS "Mallard: Double precision: ${${PROJECT_NAME}_USE_DOUBLE}")
option(${PROJECT_NAME}_SPECIES_LAYOUT_LEFT "Species partial densities stored species-major (LayoutLeft)" OFF)
if(${PROJECT_NAME}_SPECIES_LAYOUT_LEFT)
    add_compile_definitions(${PROJECT_NAME}_SPECIES_LAYOUT_LEFT)
endif()
if(${PROJECT_NAME}_USE_DOUBLE)
    add_compile_definitions(${PROJECT_NAME}_USE_DOUBLE)
endif()

set(${PROJECT_NAME}_DIM 2 CACHE STRING "Spatial dimension (2 or 3)")
set_property(CACHE ${PROJECT_NAME}_DIM PROPERTY STRINGS 2 3)
if(NOT ${PROJECT_NAME}_DIM MATCHES "^[23]$")
    message(FATAL_ERROR "Mallard_DIM must be 2 or 3")
endif()
message(STATUS "Mallard: Dimension: ${${PROJECT_NAME}_DIM}")
add_compile_definitions(${PROJECT_NAME}_DIM=${${PROJECT_NAME}_DIM})

# libmallard2d/3d: the C++ library API (include/mallard, the CMake package Mallard) and the output
# reader as a C library for the Python package (tools/mallard), so every library it links is
# compiled position independent
option(${PROJECT_NAME}_ENABLE_LIBRARY "Build and install libmallard${${PROJECT_NAME}_DIM}d: the C++ library API and the reader the Python package loads" ON)
option(${PROJECT_NAME}_ENABLE_PYTHON "Check and install the Python package, which loads libmallard${${PROJECT_NAME}_DIM}d" ON)
set(${PROJECT_NAME}_PYTHON_INSTALL_DIR "" CACHE PATH
    "A site-packages directory to install the Python package into, besides share/mallard/tools")
if(${PROJECT_NAME}_ENABLE_PYTHON AND NOT ${PROJECT_NAME}_ENABLE_LIBRARY)
    message(FATAL_ERROR "Mallard_ENABLE_PYTHON needs Mallard_ENABLE_LIBRARY, the library the Python package loads: "
                        "turn both off, or Mallard_ENABLE_LIBRARY on.")
endif()
if(${PROJECT_NAME}_ENABLE_LIBRARY)
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
endif()
if(${PROJECT_NAME}_ENABLE_PYTHON)
    file(STRINGS ${CMAKE_SOURCE_DIR}/tools/mallard/_version.py python_version REGEX "^__version__ = ")
    if(NOT python_version STREQUAL "__version__ = \"${PROJECT_VERSION}\"")
        message(FATAL_ERROR "tools/mallard/_version.py has ${python_version}, not Mallard's version "
                            "${PROJECT_VERSION}: set it to \"${PROJECT_VERSION}\"")
    endif()
endif()

option(${PROJECT_NAME}_ENABLE_MPI "Distributed memory parallelism with MPI" OFF)
if(${PROJECT_NAME}_ENABLE_MPI)
    find_package(MPI REQUIRED COMPONENTS CXX)
    message(STATUS "Mallard: MPI ${MPI_CXX_VERSION}")
    option(${PROJECT_NAME}_GPU_AWARE_MPI "Pass device buffers to MPI directly (CUDA- or ROCm-aware MPI)" OFF)
    option(${PROJECT_NAME}_ENABLE_NCCL "Halo exchanges and reductions of device buffers with NCCL (CUDA)" OFF)
    if(${PROJECT_NAME}_ENABLE_NCCL)
        if(NOT Kokkos_ENABLE_CUDA)
            message(FATAL_ERROR "Mallard_ENABLE_NCCL needs Kokkos_ENABLE_CUDA.")
        endif()
        find_path(NCCL_INCLUDE_DIR nccl.h HINTS $ENV{NCCL_HOME} ENV NCCL_ROOT PATH_SUFFIXES include REQUIRED)
        find_library(NCCL_LIBRARY nccl HINTS $ENV{NCCL_HOME} ENV NCCL_ROOT PATH_SUFFIXES lib lib64 REQUIRED)
        message(STATUS "Mallard: NCCL ${NCCL_LIBRARY}")
    endif()
    option(${PROJECT_NAME}_ENABLE_KAMINPAR "Graph partitioning with dKaMinPar (needs oneTBB)" OFF)
    if(${PROJECT_NAME}_ENABLE_KAMINPAR)
        set(KAMINPAR_BUILD_DISTRIBUTED ON CACHE BOOL "" FORCE)
        set(KAMINPAR_BUILD_APPS OFF CACHE BOOL "" FORCE)
        set(KAMINPAR_BUILD_IO OFF CACHE BOOL "" FORCE)
        set(KAMINPAR_BUILD_WITH_SPARSEHASH OFF CACHE BOOL "" FORCE)
        set(KAMINPAR_BUILD_WITH_CCACHE OFF CACHE BOOL "" FORCE)
        set(KAMINPAR_BUILD_WITH_MTUNE_NATIVE OFF CACHE BOOL "" FORCE)
        set(KAMINPAR_64BIT_NODE_IDS ON CACHE BOOL "" FORCE)
        set(KAMINPAR_64BIT_EDGE_IDS ON CACHE BOOL "" FORCE)
        FetchContent_MakeAvailable(KaMinPar)
        get_target_property(kaminpar_definitions KaMinPar::KaMinParCommon INTERFACE_COMPILE_DEFINITIONS)
        if(NOT TARGET KaMinPar::dKaMinPar OR NOT "KAMINPAR_64BIT_NODE_IDS" IN_LIST kaminpar_definitions
           OR NOT "KAMINPAR_64BIT_EDGE_IDS" IN_LIST kaminpar_definitions)
            message(FATAL_ERROR "The KaMinPar in ${KaMinPar_DIR} needs dKaMinPar and 64-bit IDs: build it with "
                                "-DKAMINPAR_BUILD_DISTRIBUTED=ON -DKAMINPAR_64BIT_NODE_IDS=ON -DKAMINPAR_64BIT_EDGE_IDS=ON")
        endif()
    endif()
endif()

# HDF5 mesh files (parallel HDF5 when MPI is on and the library supports it)
option(${PROJECT_NAME}_ENABLE_HDF5 "HDF5 mesh files and mallard mesh convert" OFF)
if(${PROJECT_NAME}_ENABLE_HDF5)
    if(${PROJECT_NAME}_ENABLE_MPI)
        set(HDF5_PREFER_PARALLEL TRUE)
    endif()
    # A built HDF5: its static C library alone, without the options leaking into the other libraries
    block(PROPAGATE HDF5_FOUND HDF5_VERSION HDF5_IS_PARALLEL HDF5_C_LIBRARIES HDF5_C_INCLUDE_DIRS
                    HDF5_C_DEFINITIONS hdf5_SOURCE_DIR)
        set(HDF5_ENABLE_PARALLEL ${${PROJECT_NAME}_ENABLE_MPI})
        set(HDF5_ENABLE_ZLIB_SUPPORT ${${PROJECT_NAME}_ENABLE_ZLIB})
        set(BUILD_SHARED_LIBS OFF)
        set(BUILD_STATIC_LIBS ON)
        set(BUILD_TESTING OFF)
        foreach(part TOOLS EXAMPLES HL_LIB CPP_LIB FORTRAN JAVA UTILS DOC)
            set(HDF5_BUILD_${part} OFF)
        endforeach()
        FetchContent_MakeAvailable(HDF5)
    endblock()
    if(hdf5_SOURCE_DIR)
        set(HDF5_C_LIBRARIES hdf5-static)
        set(HDF5_C_INCLUDE_DIRS "")
        set(HDF5_C_DEFINITIONS "")
        set(HDF5_IS_PARALLEL ${${PROJECT_NAME}_ENABLE_MPI})
        message(STATUS "Mallard: HDF5 2.2.0 (built from source, parallel: ${HDF5_IS_PARALLEL})")
    else()
        message(STATUS "Mallard: HDF5 ${HDF5_VERSION} (parallel: ${HDF5_IS_PARALLEL})")
    endif()
endif()

# Compressed output and restart files
option(${PROJECT_NAME}_ENABLE_ZLIB "zlib compression of VTU and restart files (compression = \"zlib\")" OFF)
if(${PROJECT_NAME}_ENABLE_ZLIB)
    find_package(ZLIB REQUIRED)
    message(STATUS "Mallard: zlib ${ZLIB_VERSION_STRING}")
endif()
# Asynchronous output writes files on threads
find_package(Threads REQUIRED)

# CGNS mesh files (the CGNS library, HDF5-based)
option(${PROJECT_NAME}_ENABLE_CGNS "Read CGNS mesh files" OFF)
if(${PROJECT_NAME}_ENABLE_CGNS)
    set(CGNS_ENABLE_HDF5 ON CACHE BOOL "" FORCE)
    set(CGNS_ENABLE_FORTRAN OFF CACHE BOOL "" FORCE)
    set(CGNS_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
    set(CGNS_BUILD_CGNSTOOLS OFF CACHE BOOL "" FORCE)
    set(CGNS_BUILD_SHARED OFF CACHE BOOL "" FORCE)
    set(CGNS_BUILD_TESTING OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(cgns)
    if(cgns_SOURCE_DIR)
        # A parallel HDF5's headers include mpi.h
        if(${PROJECT_NAME}_ENABLE_MPI)
            target_link_libraries(cgns_static PUBLIC MPI::MPI_CXX)
        endif()
        set(MALLARD_CGNS_LIBRARY cgns_static)
        message(STATUS "Mallard: CGNS v4.5.0 (built from source)")
    else()
        if(TARGET CGNS::cgns_shared)
            set(MALLARD_CGNS_LIBRARY CGNS::cgns_shared)
        else()
            set(MALLARD_CGNS_LIBRARY CGNS::cgns_static)
        endif()
        # Ubuntu's CGNS package links HDF5's CMake target hdf5-shared, but its HDF5
        # package installs no CMake package that would define it
        if(NOT TARGET hdf5-shared)
            get_target_property(_cgns_links ${MALLARD_CGNS_LIBRARY} INTERFACE_LINK_LIBRARIES)
            if(_cgns_links MATCHES "hdf5-shared")
                find_package(HDF5 REQUIRED COMPONENTS C)
                add_library(hdf5-shared INTERFACE IMPORTED)
                target_link_libraries(hdf5-shared INTERFACE ${HDF5_C_LIBRARIES})
            endif()
        endif()
        message(STATUS "Mallard: CGNS ${MALLARD_CGNS_LIBRARY} ${CGNS_VERSION}")
    endif()
endif()

# Named liquids of droplets ([particles.liquid] fluid = "water", ...), tabulated from CoolProp at setup.
# CoolProp is host code: it is built as its own project with the host compiler, never by nvcc, hipcc
# or a SYCL compiler, and Mallard calls it through its C interface (CoolPropLib.h) at setup only.
option(${PROJECT_NAME}_ENABLE_COOLPROP "Named liquids for droplets (particles.liquid.fluid), from CoolProp" OFF)
set(${PROJECT_NAME}_COOLPROP_ROOT "" CACHE PATH
    "An installed static CoolProp (CoolPropLib.h and libCoolProp under it); empty: build CoolProp from source")
set(${PROJECT_NAME}_COOLPROP_CXX_COMPILER "" CACHE FILEPATH
    "The host C++ compiler that builds CoolProp; empty: the C++ compiler, or the host compiler of nvcc_wrapper or hipcc")
set(mallard_coolprop_version v8.0.0)
if(${PROJECT_NAME}_ENABLE_COOLPROP)
    add_library(mallard_coolprop INTERFACE)
    if(${PROJECT_NAME}_COOLPROP_ROOT)
        find_path(COOLPROP_INCLUDE_DIR CoolPropLib.h HINTS ${${PROJECT_NAME}_COOLPROP_ROOT}
                  PATH_SUFFIXES include/CoolProp static_library/include/CoolProp include static_library shared_library
                  NO_DEFAULT_PATH REQUIRED)
        # CoolProp installs its library under static_library/ or shared_library/<system>/<bits>...; a shared one
        # (Spack's default) exports the C interface with C linkage, which COOLPROP_LIB declares
        set(coolprop_root "${${PROJECT_NAME}_COOLPROP_ROOT}")
        set(coolprop_name ${CMAKE_STATIC_LIBRARY_PREFIX}CoolProp)
        file(GLOB_RECURSE coolprop_found "${coolprop_root}/*${coolprop_name}${CMAKE_STATIC_LIBRARY_SUFFIX}")
        set(COOLPROP_SHARED OFF)
        if(NOT coolprop_found)
            file(GLOB_RECURSE coolprop_found "${coolprop_root}/*${coolprop_name}${CMAKE_SHARED_LIBRARY_SUFFIX}")
            set(COOLPROP_SHARED ON)
        endif()
        if(NOT coolprop_found)
            message(FATAL_ERROR "Mallard_COOLPROP_ROOT=${coolprop_root} has no CoolProp library")
        endif()
        list(GET coolprop_found 0 COOLPROP_LIBRARY)
        message(STATUS "Mallard: CoolProp ${COOLPROP_LIBRARY}")
    else()
        set(coolprop_cxx "${${PROJECT_NAME}_COOLPROP_CXX_COMPILER}")
        get_filename_component(cxx_name "${CMAKE_CXX_COMPILER}" NAME)
        get_filename_component(cxx_dir "${CMAKE_CXX_COMPILER}" DIRECTORY)
        if(NOT coolprop_cxx)
            if(cxx_name STREQUAL "nvcc_wrapper")
                # nvcc_wrapper's own default host compiler
                if(DEFINED ENV{NVCC_WRAPPER_DEFAULT_COMPILER})
                    set(coolprop_cxx "$ENV{NVCC_WRAPPER_DEFAULT_COMPILER}")
                else()
                    set(coolprop_cxx g++)
                endif()
            elseif(cxx_name MATCHES "^hipcc")
                find_program(coolprop_cxx NAMES clang++ amdclang++ HINTS ${cxx_dir}/../llvm/bin ${cxx_dir}
                             NO_DEFAULT_PATH NO_CACHE)
                if(NOT coolprop_cxx)
                    set(coolprop_cxx c++)
                endif()
            else()
                set(coolprop_cxx "${CMAKE_CXX_COMPILER}")
            endif()
        endif()
        include(ExternalProject)
        set(coolprop_dir ${CMAKE_BINARY_DIR}/external/coolprop)
        set(COOLPROP_INCLUDE_DIR ${coolprop_dir}/source/include/CoolProp)
        set(COOLPROP_LIBRARY ${coolprop_dir}/build/${CMAKE_STATIC_LIBRARY_PREFIX}CoolProp${CMAKE_STATIC_LIBRARY_SUFFIX})
        set(coolprop_args -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=${coolprop_cxx}
                          -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DCOOLPROP_STATIC_LIBRARY=ON
                          -DCOOLPROP_NO_EXAMPLES=ON -DBUILD_TESTING=OFF
                          -DCOOLPROP_INSTALL_PREFIX=${coolprop_dir}/install)
        foreach(var CMAKE_CXX_COMPILER_LAUNCHER CMAKE_C_COMPILER_LAUNCHER CMAKE_OSX_ARCHITECTURES CMAKE_OSX_DEPLOYMENT_TARGET CMAKE_OSX_SYSROOT)
            if(${var})
                list(APPEND coolprop_args -D${var}=${${var}})
            endif()
        endforeach()
        ExternalProject_Add(coolprop_build
            GIT_REPOSITORY https://github.com/CoolProp/CoolProp.git
            GIT_TAG ${mallard_coolprop_version}
            GIT_SHALLOW TRUE
            GIT_PROGRESS FALSE
            UPDATE_DISCONNECTED TRUE
            PREFIX ${coolprop_dir}
            SOURCE_DIR ${coolprop_dir}/source
            BINARY_DIR ${coolprop_dir}/build
            CMAKE_ARGS ${coolprop_args}
            BUILD_COMMAND ${CMAKE_COMMAND} --build <BINARY_DIR> --target CoolProp --config Release
            INSTALL_COMMAND ""
            BUILD_BYPRODUCTS ${COOLPROP_LIBRARY})
        add_dependencies(mallard_coolprop coolprop_build)
        message(STATUS "Mallard: CoolProp ${mallard_coolprop_version} (built from source by ${coolprop_cxx})")
    endif()
    target_link_libraries(mallard_coolprop INTERFACE ${COOLPROP_LIBRARY} ${CMAKE_DL_LIBS})
endif()

# Kokkos: the pinned release, built with the backend options given here (Kokkos_ENABLE_*,
# Kokkos_ARCH_*), or an installed one with FETCHCONTENT_TRY_FIND_PACKAGE_MODE=ALWAYS
FetchContent_MakeAvailable(Kokkos)
if(NOT kokkos_SOURCE_DIR)
    if(Kokkos_VERSION VERSION_LESS 5)
        message(FATAL_ERROR "Mallard needs Kokkos 5; the one in ${Kokkos_DIR} is ${Kokkos_VERSION}.")
    endif()
    if(Kokkos_CXX_STANDARD LESS 20)
        message(FATAL_ERROR "Mallard needs a Kokkos built for C++20; the one in ${Kokkos_DIR} is C++${Kokkos_CXX_STANDARD}.")
    endif()
    # The backends and architectures asked for here must be the installed Kokkos's
    get_cmake_property(cached CACHE_VARIABLES)
    list(FILTER cached INCLUDE REGEX "^Kokkos_(ENABLE|ARCH)_[A-Z0-9_]+$")
    set(kokkos_backends CUDA HIP SYCL OPENMP OPENMPTARGET OPENACC THREADS HPX SERIAL)
    foreach(var IN LISTS cached)
        string(REGEX REPLACE "^Kokkos_(ENABLE|ARCH)_" "" item ${var})
        if(NOT $CACHE{${var}} OR (var MATCHES "^Kokkos_ENABLE_" AND NOT item IN_LIST kokkos_backends))
            continue()
        endif()
        if(var MATCHES "^Kokkos_ENABLE_" AND NOT item IN_LIST Kokkos_DEVICES)
            message(FATAL_ERROR "${var}=ON, but the Kokkos in ${Kokkos_DIR} has the backends ${Kokkos_DEVICES}: "
                                "build Kokkos with ${item}, or configure Mallard without ${var}.")
        elseif(var MATCHES "^Kokkos_ARCH_" AND NOT item IN_LIST Kokkos_ARCH)
            message(FATAL_ERROR "${var}=ON, but the Kokkos in ${Kokkos_DIR} is built for ${Kokkos_ARCH}: "
                                "build Kokkos for ${item}, or configure Mallard without ${var}.")
        endif()
    endforeach()
    message(STATUS "Mallard: Kokkos ${Kokkos_VERSION} in ${Kokkos_DIR} (${Kokkos_DEVICES})")
endif()
# Kokkos compiles device code with nvcc either through nvcc_wrapper as the compiler or
# through its launcher around the host compiler (-DCMAKE_CXX_COMPILER=g++), which CMake
# identifies as the host compiler either way; Kokkos' own compiler id tells nvcc apart
if(kokkos_SOURCE_DIR)
    get_directory_property(mallard_kokkos_compiler_id DIRECTORY ${kokkos_SOURCE_DIR}
                           DEFINITION KOKKOS_CXX_COMPILER_ID)
else()
    set(mallard_kokkos_compiler_id "${Kokkos_CXX_COMPILER_ID}")
endif()
if(Kokkos_ENABLE_CUDA AND mallard_kokkos_compiler_id STREQUAL "NVIDIA")
    set(mallard_nvcc TRUE)
else()
    set(mallard_nvcc FALSE)
endif()

# Sources whose floating-point operations must round alike on every backend, host and
# device: no multiply-add contraction (--fmad=false for nvcc; -ffp-contract=off reaches
# nvcc's host compiler, and Clang's CUDA, HIP and SYCL device compilations alike)
function(mallard_no_contraction)
    if(mallard_nvcc)
        set(options --fmad=false -ffp-contract=off)
    elseif(CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
        # -ffp-contract=off overrides the -fp-model=precise of every file, as intended
        set(options -ffp-contract=off -Wno-overriding-option)
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        set(options -ffp-contract=off)
    endif()
    set_source_files_properties(${ARGN} PROPERTIES COMPILE_OPTIONS "${options}")
    list(TRANSFORM ARGN PREPEND "${CMAKE_CURRENT_SOURCE_DIR}/")
    set_property(DIRECTORY APPEND PROPERTY mallard_no_contraction ${ARGN})
    set_property(GLOBAL APPEND PROPERTY mallard_no_contraction_dirs "${CMAKE_CURRENT_SOURCE_DIR}")
endfunction()

# Checks every mallard_no_contraction source against how its compile command actually
# runs, independently of mallard_nvcc: through nvcc when the compiler is nvcc_wrapper or
# Kokkos' launcher redirects to it
function(mallard_check_no_contraction)
    set(required)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|IntelLLVM")
        list(APPEND required -ffp-contract=off)
    endif()
    if(Kokkos_ENABLE_CUDA)
        execute_process(COMMAND ${CMAKE_CXX_COMPILER} --version OUTPUT_VARIABLE version ERROR_QUIET)
        get_property(launcher GLOBAL PROPERTY RULE_LAUNCH_COMPILE)
        if(version MATCHES "nvcc" OR launcher MATCHES "nvcc_wrapper")
            list(APPEND required --fmad=false)
        endif()
    endif()
    get_property(dirs GLOBAL PROPERTY mallard_no_contraction_dirs)
    list(REMOVE_DUPLICATES dirs)
    set(all_sources)
    foreach(dir IN LISTS dirs)
        get_property(sources DIRECTORY ${dir} PROPERTY mallard_no_contraction)
        list(APPEND all_sources ${sources})
        foreach(source IN LISTS sources)
            get_source_file_property(options ${source} DIRECTORY ${dir} COMPILE_OPTIONS)
            foreach(option IN LISTS required)
                if(NOT option IN_LIST options)
                    message(FATAL_ERROR "${source} must not contract multiplies and adds, but compiles "
                                        "without ${option} (its options: ${options})")
                endif()
            endforeach()
        endforeach()
    endforeach()
    # The Riemann solvers round alike in every kernel only if every source naming them is listed
    set(globs ${PROJECT_SOURCE_DIR}/src/*.cpp)
    if(${PROJECT_NAME}_ENABLE_TESTS)
        list(APPEND globs ${PROJECT_SOURCE_DIR}/test/*.cpp)
    endif()
    file(GLOB_RECURSE candidates ${globs})
    foreach(source IN LISTS candidates)
        file(STRINGS ${source} uses REGEX "riemann::")
        if(uses AND NOT source IN_LIST all_sources)
            message(FATAL_ERROR "${source} inlines the Riemann solvers: list it in mallard_no_contraction "
                                "with the others (src/CMakeLists.txt)")
        endif()
    endforeach()
endfunction()

# Cantera YAML mechanism files
set(YAML_CPP_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(YAML_CPP_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(YAML_CPP_BUILD_CONTRIB OFF CACHE BOOL "" FORCE)
set(YAML_CPP_INSTALL OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(yaml-cpp)
# yaml-cpp has no device code, and nvcc cannot compile its bundled dragonbox:
# Kokkos' nvcc_wrapper passes it to the host compiler
if(yaml-cpp_SOURCE_DIR AND Kokkos_ENABLE_CUDA AND CMAKE_CXX_COMPILER MATCHES "nvcc_wrapper")
    target_compile_options(yaml-cpp PRIVATE --host-only)
endif()

# TOML input files
FetchContent_MakeAvailable(toml11)

if(DEFINED ${PROJECT_NAME}_EXECUTABLE_SUFFIX)
    message(WARNING "Mallard_EXECUTABLE_SUFFIX is gone: the executables are mallard${Mallard_DIM}d and "
                    "mallard-test${Mallard_DIM}d, and mallard runs the one of a case's dimension.")
    unset(${PROJECT_NAME}_EXECUTABLE_SUFFIX CACHE)
endif()
option(${PROJECT_NAME}_ENABLE_TESTS "Build the test suite (fetches GoogleTest)" ON)
option(${PROJECT_NAME}_INSTALL_TESTS "Install mallard-test2d/3d and its data, for mallard test on an installed build" ON)

add_subdirectory(src)
if(${PROJECT_NAME}_ENABLE_TESTS)
    add_subdirectory(test)
endif()
if(${PROJECT_NAME}_ENABLE_FUZZING)
    add_subdirectory(test/fuzz)
endif()
mallard_check_no_contraction()

# Documentation setup
option(BUILD_DOCS "Build documentation" OFF)
if(BUILD_DOCS)
    find_package(Doxygen)
    if(Doxygen_FOUND)
        add_custom_target(docs
            COMMAND ${DOXYGEN_EXECUTABLE} ${CMAKE_SOURCE_DIR}/docs/Doxyfile
            WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/docs
            COMMENT "Generating documentation with Doxygen"
            VERBATIM
        )
        add_dependencies(mallard docs)
    else()
        message(WARNING "Doxygen not found. Documentation won't be generated.")
    endif()
endif()

# OPTIONAL: an install after building only some targets (e.g. --target mallard)
install(TARGETS mallard RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR} OPTIONAL)
if(${PROJECT_NAME}_ENABLE_LIBRARY)
    # The CMake package: find_package(Mallard [COMPONENTS 2d 3d]) in a prefix of either dimension or both
    include(CMakePackageConfigHelpers)
    set(package_dir ${CMAKE_INSTALL_LIBDIR}/cmake/Mallard)
    install(TARGETS MallardLibrary EXPORT MallardTargets${Mallard_DIM}d
            LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR} OPTIONAL RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR} OPTIONAL)
    install(EXPORT MallardTargets${Mallard_DIM}d NAMESPACE Mallard:: DESTINATION ${package_dir})
    install(DIRECTORY include/mallard DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
    configure_package_config_file(cmake/MallardConfig.cmake.in ${CMAKE_BINARY_DIR}/MallardConfig.cmake
                                  INSTALL_DESTINATION ${package_dir})
    write_basic_package_version_file(${CMAKE_BINARY_DIR}/MallardConfigVersion.cmake
                                     COMPATIBILITY SameMinorVersion)
    install(FILES ${CMAKE_BINARY_DIR}/MallardConfig.cmake ${CMAKE_BINARY_DIR}/MallardConfigVersion.cmake
            DESTINATION ${package_dir})
    # Mallard::plugin<dim>d: a bundled Kokkos installs into this prefix, an external one stays where it is
    set(mallard_kokkos_hint "")
    if(NOT kokkos_SOURCE_DIR)
        set(mallard_kokkos_hint "${Kokkos_DIR}")
    endif()
    if(${PROJECT_NAME}_USE_DOUBLE)
        set(mallard_plugin_real double)
    else()
        set(mallard_plugin_real float)
    endif()
    configure_file(cmake/MallardPlugin.cmake.in ${CMAKE_BINARY_DIR}/Mallardplugin${Mallard_DIM}d.cmake @ONLY)
    install(FILES ${CMAKE_BINARY_DIR}/Mallardplugin${Mallard_DIM}d.cmake DESTINATION ${package_dir})
endif()
if(${PROJECT_NAME}_ENABLE_PYTHON)
    if(${PROJECT_NAME}_PYTHON_INSTALL_DIR)
        install(DIRECTORY tools/mallard DESTINATION ${${PROJECT_NAME}_PYTHON_INSTALL_DIR} PATTERN __pycache__ EXCLUDE)
    endif()
endif()
# mallard links to either solver; installs of both dimensions share it
install(CODE "
    set(bin \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_BINDIR}\")
    if(EXISTS \"\${bin}/mallard${Mallard_DIM}d\" AND NOT (IS_SYMLINK \"\${bin}/mallard\" AND EXISTS \"\${bin}/mallard\"))
        message(STATUS \"Installing: \${bin}/mallard -> mallard${Mallard_DIM}d\")
        file(REMOVE \"\${bin}/mallard\")
        execute_process(COMMAND \${CMAKE_COMMAND} -E create_symlink mallard${Mallard_DIM}d \"\${bin}/mallard\")
    endif()")
option(${PROJECT_NAME}_INSTALL_COMPLETION "Install bash, zsh and fish completion, from mallard completion" ON)
if(${PROJECT_NAME}_INSTALL_COMPLETION AND NOT CMAKE_CROSSCOMPILING)
    # From the built executable, so completion knows exactly its commands; skipped, with a warning, where it cannot run
    install(CODE "
        get_filename_component(share \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_DATADIR}\" ABSOLUTE)
        foreach(script bash:bash-completion/completions/mallard zsh:zsh/site-functions/_mallard
                       fish:fish/vendor_completions.d/mallard.fish)
            string(REGEX MATCH \"^[a-z]+\" shell \"\${script}\")
            string(REGEX REPLACE \"^[a-z]+:\" \"\" path \"\${script}\")
            if(NOT EXISTS \"$<TARGET_FILE:mallard>\")
                break()
            endif()
            get_filename_component(dir \"\${share}/\${path}\" DIRECTORY)
            file(MAKE_DIRECTORY \"\${dir}\")
            message(STATUS \"Installing: \${share}/\${path}\")
            execute_process(COMMAND \"$<TARGET_FILE:mallard>\" completion \${shell}
                OUTPUT_FILE \"\${share}/\${path}\" RESULT_VARIABLE status ERROR_VARIABLE error)
            if(NOT status EQUAL 0)
                file(REMOVE \"\${share}/\${path}\")
                message(WARNING \"No \${shell} completion: $<TARGET_FILE_NAME:mallard> completion \${shell} failed \"
                                \"(\${status}): \${error}\")
            else()
                list(APPEND CMAKE_INSTALL_MANIFEST_FILES \"\${share}/\${path}\")
            endif()
        endforeach()")
endif()
if(${PROJECT_NAME}_ENABLE_TESTS AND ${PROJECT_NAME}_INSTALL_TESTS)
    install(TARGETS mallard-test RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR} OPTIONAL)
    install(DIRECTORY test/data DESTINATION ${CMAKE_INSTALL_DATADIR}/mallard/test)
endif()
# Case templates (mallard new), what they are made from, and the validation cases (mallard validate):
# bin/../share/mallard.
# Examples keep their relative paths to ../../mechanisms
install(DIRECTORY templates examples mechanisms tools tutorials validation
    DESTINATION ${CMAKE_INSTALL_DATADIR}/mallard
    USE_SOURCE_PERMISSIONS
    PATTERN __pycache__ EXCLUDE
    PATTERN solut EXCLUDE)
# The key catalog of mallard list keys
install(DIRECTORY docs/input-keys DESTINATION ${CMAKE_INSTALL_DATADIR}/mallard/docs)
install(DIRECTORY schemas DESTINATION ${CMAKE_INSTALL_DATADIR}/mallard)
install(FILES LICENSE NOTICE DESTINATION ${CMAKE_INSTALL_DOCDIR})
# Tcl, read by Lmod and Environment Modules; it finds the prefix from its own path, four levels up
configure_file(cmake/modulefile.in ${CMAKE_BINARY_DIR}/modulefile @ONLY)
install(FILES ${CMAKE_BINARY_DIR}/modulefile DESTINATION share/modulefiles/mallard RENAME ${PROJECT_VERSION})
install(DIRECTORY licenses DESTINATION ${CMAKE_INSTALL_DOCDIR})

if(${PROJECT_NAME}_ENABLE_TESTS)
    enable_testing()
    add_test(NAME mallard-test COMMAND mallard-test)
endif()
