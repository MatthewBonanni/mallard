# CMakeLists.txt for Mallard
add_library(MallardCore STATIC
    common/common_math.cpp
    common/kexpr.cpp
    common/expression.cpp
    common/region.cpp
    common/region_input.cpp
    common/region_mesh.cpp
    common/region_motion.cpp
    common/region_surface.cpp
    io/case_view.cpp
    io/case_image.cpp
    common/tabulated.cpp
    common/common_io.cpp
    common/input.cpp
    common/units.cpp
    common/memory_tracker.cpp
    common/view_entries.cpp
    common/build_info.cpp
    common/case_template.cpp
    common/growing_buffer.cpp
    common/json.cpp
    common/diagnostic_code.cpp
    common/log.cpp
    common/report.cpp
    common/convergence.cpp
    common/file_hash.cpp
    common/provenance.cpp
    common/sha256_hw.cpp
    common/snapshot_block.cpp
    common/run_control.cpp
    common/run_endpoint.cpp
    common/run_health.cpp
    common/run_log.cpp
    common/run_page.cpp
    common/run_status.cpp
    common/input_upgrade.cpp
    mesh/cell_order.cpp
    mesh/curved.cpp
    mesh/mesh.cpp
    mesh/mesh_io.cpp
    mesh/read_cgns.cpp
    mesh/read_fluent.cpp
    mesh/read_gmsh.cpp
    mesh/read_openfoam.cpp
    mesh/read_parallel.cpp
    mesh/cells_from_faces.cpp
    mesh/periodic.cpp
    mesh/structured_blocks.cpp
    mesh/mesh_3d.cpp
    mesh/mesh_block.cpp
    mesh/mesh_quality.cpp
    mesh/zone.cpp
    mesh/box_tree.cpp
    boundary/boundary.cpp
    boundary/boundary_coordinates.cpp
    boundary/boundary_profiles.cpp
    boundary/patch_coordinates.cpp
    boundary/boundary_fields.cpp
    boundary/synthetic_inflow.cpp
    boundary/precursor_inflow.cpp
    boundary/wall_exchange.cpp
    chemistry/flamelet_table.cpp
    chemistry/mechanism.cpp
    chemistry/transport.cpp
    chemistry/units.cpp
    numerics/face_reconstruction.cpp
    numerics/face_weights.cpp
    numerics/overlap.cpp
    numerics/cut_quadrature.cpp
    numerics/quadrature.cpp
    numerics/scalar_reconstruction.cpp
    numerics/teno.cpp
    numerics/teno_setup.cpp
    numerics/teno_shapes.cpp
    numerics/time_integrator.cpp
    numerics/step_control.cpp
    numerics/stencils.cpp
    physics/flamelet.cpp
    physics/gas_models.cpp
    physics/mixture.cpp
    physics/les.cpp
    physics/pasr.cpp
    physics/tfles.cpp
    physics/physics.cpp
    solver/cell_chemistry.cpp
    solver/chemistry_balance.cpp
    solver/conditional_statistics.cpp
    solver/chemistry_benchmark.cpp
    solver/conservation_ledger.cpp
    solver/statistical_convergence.cpp
    solver/derived_fields.cpp
    solver/numerics_preset.cpp
    solver/repair_audit.cpp
    solver/probe_cells.cpp
    solver/probe_geometry.cpp
    solver/probe_surface.cpp
    solver/probe_spectra.cpp
    solver/probes.cpp
    solver/solver.cpp
    solver/solver_boundaries.cpp
    solver/solver_boundary_values.cpp
    solver/solver_fields.cpp
    solver/solver_forces.cpp
    solver/solver_memory.cpp
    solver/solver_mesh.cpp
    solver/solver_output.cpp
    solver/solver_probes.cpp
    solver/solver_report.cpp
    solver/solver_run.cpp
    solver/solver_sources.cpp
    solver/solver_statistics.cpp
    solver/solver_time_step.cpp
    solver/solver_check.cpp
    solver/setup_cache.cpp
    solver/solver_mesh_fields.cpp
    solver/check_report.cpp
    solver/cost_model.cpp
    solver/restart_changes.cpp
    solver/run_report.cpp
    solver/solver_resolution.cpp
    solver/solver_chemistry.cpp
    solver/solver_control.cpp
    solver/solver_divergence.cpp
    solver/divergence_report.cpp
    solver/solver_graph.cpp
    solver/solver_health.cpp
    solver/health_events.cpp
    solver/solver_step_control.cpp
    solver/solver_triggers.cpp
    solver/triggers.cpp
    solver/initial_state.cpp
    solver/synthetic_turbulence.cpp
    solver/solver_initialize.cpp
    solver/solver_flamelet.cpp
    solver/solver_mixture.cpp
    solver/solver_les.cpp
    solver/solver_wall_model.cpp
    solver/solver_rhs.cpp
    solver/solver_convective_flux.cpp
    solver/solver_radiation.cpp
    solver/solver_sponge.cpp
    solver/solver_inflow.cpp
    solver/source_terms.cpp
    solver/remap.cpp
    solver/spectra.cpp
    solver/statistics.cpp
    solver/favre_average.cpp
    solver/high_order_output.cpp
    solver/node_projection.cpp
    common/homogeneous_average.cpp
    io/archive.cpp
    io/compression.cpp
    io/field_units.cpp
    io/file_format.cpp
    io/inflow_plane.cpp
    io/output_reader.cpp
    io/surface_decimate.cpp
    io/data_writer.cpp
    io/data_writer_hdf5.cpp
    io/data_writer_vtkhdf.cpp
    io/lagrange.cpp
    io/vtkhdf_series.cpp
    parallel/binding.cpp
    parallel/comm.cpp
    parallel/device_comm.cpp
    parallel/distribution.cpp
    parallel/distributed_mesh.cpp
    parallel/global_order.cpp
    parallel/face_exchange.cpp
    parallel/halo_exchange.cpp
    parallel/lock_arrays.cpp
    parallel/partition.cpp
    particles/liquid_library.cpp
    particles/particle_coupling.cpp
    particles/particle_injection.cpp
    particles/particle_probes.cpp
    particles/particle_quantities.cpp
    particles/particle_snapshots.cpp
    particles/particle_sort.cpp
    particles/particle_crossings.cpp
    particles/particle_trajectories.cpp
    particles/particles.cpp
)

target_include_directories(MallardCore PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/common
    ${CMAKE_CURRENT_SOURCE_DIR}/mesh
    ${CMAKE_CURRENT_SOURCE_DIR}/boundary
    ${CMAKE_CURRENT_SOURCE_DIR}/chemistry
    ${CMAKE_CURRENT_SOURCE_DIR}/numerics
    ${CMAKE_CURRENT_SOURCE_DIR}/physics
    ${CMAKE_CURRENT_SOURCE_DIR}/solver
    ${CMAKE_CURRENT_SOURCE_DIR}/io
    ${CMAKE_CURRENT_SOURCE_DIR}/parallel
    ${CMAKE_CURRENT_SOURCE_DIR}/particles
)
target_link_libraries(MallardCore PUBLIC Kokkos::kokkos Threads::Threads toml11::toml11)

# Kokkos computes a View's offset in the common type of its indices: all-int indices
# wrap it past 2^31 entries, and indices all narrower than int (uint8_t, uint16_t)
# much sooner, aliasing entries. Mallard compiles against a copy of Kokkos_View.hpp
# that computes a signed 32-bit offset as unsigned (the same offset for valid indices,
# at the same width), so offsets reach 2^32 entries (common/view_entries.h), and that
# rejects indices all narrower than int.
set(view_offset_patched FALSE)
if(kokkos_SOURCE_DIR)
    set(Mallard_KOKKOS_VIEW_HEADER ${kokkos_SOURCE_DIR}/core/src/Kokkos_View.hpp)
else()
    get_target_property(kokkos_includes Kokkos::kokkoscore INTERFACE_INCLUDE_DIRECTORIES)
    find_file(Mallard_KOKKOS_VIEW_HEADER Kokkos_View.hpp PATHS ${kokkos_includes} NO_DEFAULT_PATH NO_CACHE)
endif()
if(Mallard_KOKKOS_VIEW_HEADER)
    file(READ ${Mallard_KOKKOS_VIEW_HEADER} kokkos_view)
    string(CONCAT narrow "\"Kokkos computes this View offset in the common type of the indices, which wraps when all "
                         "of them are narrower than int: make one index at least 32 bits (see src/CMakeLists.txt)\"")
    set(offset_anchor "    using idx_type = std::common_type_t<IndexOffsets...>;\n")
    string(CONCAT offset_patch
        "    using common_idx_type = std::common_type_t<IndexOffsets...>;\n"
        "    static_assert(sizeof(common_idx_type) >= sizeof(int), ${narrow});\n"
        "    using idx_type = std::conditional_t<std::is_signed_v<common_idx_type> && sizeof(common_idx_type) == 4,\n"
        "                                        uint32_t, common_idx_type>;\n")
    set(stride_anchor "      return index_offset * static_cast<IndexOffset>(m_map.stride(0));\n")
    string(CONCAT stride_patch
        "    {\n"
        "      static_assert(sizeof(IndexOffset) >= sizeof(int), ${narrow});\n"
        "      using idx_type = std::conditional_t<std::is_signed_v<IndexOffset> && sizeof(IndexOffset) == 4, uint32_t,\n"
        "                                          IndexOffset>;\n"
        "      return static_cast<idx_type>(index_offset) * static_cast<idx_type>(m_map.stride(0));\n"
        "    }\n")
    string(FIND "${kokkos_view}" "${offset_anchor}" offset_found)
    string(FIND "${kokkos_view}" "${stride_anchor}" stride_found)
    if(offset_found GREATER_EQUAL 0 AND stride_found GREATER_EQUAL 0)
        string(REPLACE "${offset_anchor}" "${offset_patch}" kokkos_view "${kokkos_view}")
        string(REPLACE "${stride_anchor}" "${stride_patch}" kokkos_view "${kokkos_view}")
        file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/Kokkos_View.hpp.guarded "${kokkos_view}")
        configure_file(${CMAKE_CURRENT_BINARY_DIR}/Kokkos_View.hpp.guarded
                       ${CMAKE_CURRENT_BINARY_DIR}/kokkos_index_guard/Kokkos_View.hpp COPYONLY)
        target_include_directories(MallardCore SYSTEM BEFORE PUBLIC ${CMAKE_CURRENT_BINARY_DIR}/kokkos_index_guard)
        target_compile_definitions(MallardCore PUBLIC Mallard_UNSIGNED_VIEW_OFFSETS)
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${Mallard_KOKKOS_VIEW_HEADER})
        set(view_offset_patched TRUE)
    elseif(kokkos_SOURCE_DIR)
        message(FATAL_ERROR "src/CMakeLists.txt: the pinned Kokkos's Kokkos_View.hpp no longer computes View offsets as the "
                            "offset patch expects; update the patch for this Kokkos version.")
    endif()
endif()
if(NOT view_offset_patched)
    message(WARNING "Mallard: this Kokkos's Kokkos_View.hpp does not compute View offsets as src/CMakeLists.txt "
                    "expects, so multi-dimensional Views are limited to 2^31 entries.")
endif()

# Input (common/input.h) records the keys setup reads, and its accessors how it reads
# them (type, default); a toml::value copy, toml::find or toml::find_or would not
file(GLOB_RECURSE mallard_sources CONFIGURE_DEPENDS
    ${CMAKE_SOURCE_DIR}/src/*.h ${CMAKE_SOURCE_DIR}/src/*.cpp ${CMAKE_SOURCE_DIR}/test/*.h ${CMAKE_SOURCE_DIR}/test/*.cpp)
list(FILTER mallard_sources EXCLUDE REGEX "/src/common/input\\.")
foreach(source ${mallard_sources})
    file(STRINGS ${source} toml_values REGEX "toml::(value|table)([^_a-z]|$)|toml::find(_or)?<")
    if(toml_values)
        file(READ ${source} content)
        string(REGEX MATCH "toml::(value|table)[^_a-z]|toml::find(_or)?<" type "${content}")
        string(FIND "${content}" "${type}" offset)
        string(REGEX REPLACE ".$" "" type "${type}")
        string(SUBSTRING "${content}" 0 ${offset} before)
        string(REGEX MATCHALL "\n" newlines "${before}")
        list(LENGTH newlines line)
        math(EXPR line "${line} + 1")
        file(RELATIVE_PATH path ${CMAKE_SOURCE_DIR} ${source})
        message(FATAL_ERROR "${path}:${line} uses ${type}; Mallard reads input only as Input (src/common/input.h) so "
                            "that unused keys are detected: replace toml::value with Input, toml::table with "
                            "Input::table_type, find_value<T> with find_value<T> and find_value_or<T> with "
                            "find_value_or<T>.")
    endif()
endforeach()
# Top-level kernels launch through gated.h, so that a step graph's launches after a stop do nothing
foreach(source ${mallard_sources})
    file(RELATIVE_PATH path ${CMAKE_SOURCE_DIR} ${source})
    if(path MATCHES "^test/" OR path STREQUAL "src/common/gated.h")
        continue()
    endif()
    file(STRINGS ${source} launches REGEX "Kokkos::parallel_(for|reduce|scan)")
    if(NOT launches)
        continue()
    endif()
    file(READ ${source} content)
    if(content MATCHES "using[ \t\r\n]+Kokkos::parallel_(for|reduce|scan)")
        message(FATAL_ERROR "${path} names Kokkos::parallel_${CMAKE_MATCH_1} with using: launch kernels with "
                            "gated::parallel_${CMAKE_MATCH_1} (src/common/gated.h), whose kernels do nothing in a "
                            "step graph's launches after a stop.")
    endif()
    string(REGEX MATCHALL "Kokkos::parallel_(for|reduce|scan)[ \t\r\n]*(<[^;()]*>)?[ \t\r\n]*\\([ \t\r\n]*[A-Za-z_:]*"
           calls "${content}")
    foreach(call ${calls})
        if(NOT call MATCHES "(Team|Thread)[A-Za-z]*Range$")
            string(REGEX REPLACE "^Kokkos::([a-z_]*).*" "\\1" name "${call}")
            message(FATAL_ERROR "${path} launches a kernel with Kokkos::${name}: use gated::${name} (src/common/gated.h), "
                                "whose kernels do nothing in a step graph's launches after a stop.")
        endif()
    endforeach()
endforeach()
# The expression and geometry engines know nothing of inputs or of each other:
# what they need from them (unit hints, implicit shapes) is passed in
foreach(engine "kexpr.h;" "kexpr.cpp;kexpr.h" "geometry.h;common_typedef.h")
    list(POP_FRONT engine file)
    file(STRINGS ${CMAKE_CURRENT_SOURCE_DIR}/common/${file} includes REGEX "^#include \"")
    foreach(include ${includes})
        string(REGEX REPLACE "^#include \"([^\"]*)\".*" "\\1" header "${include}")
        if(NOT header IN_LIST engine)
            message(FATAL_ERROR "src/common/${file} includes ${header}; the engine includes only: ${engine}")
        endif()
    endforeach()
endforeach()
# The TENO setup computes every table with the same operations on the host
# and on the device, and the reconstruction stages its stencil loads on GPUs
# only; the Riemann solvers are inlined in several kernels. Contracting
# multiplies and adds into FMAs would round each differently by where the
# compiler fuses, so none of these files contracts and the hot loops write
# their FMAs explicitly (fmadd). Every source that inlines the Riemann solvers
# is listed, here and in test/CMakeLists.txt, so that they round alike in every
# kernel and whichever copy of an inline function the linker keeps. MUSCL's
# fused cell kernel inlines the functions of its separate gradient, limiter and
# face kernels, which nvcc would fuse differently in each, so that file does not
# contract either. [statistics.convergence] updates its estimate on the device
# as the host does, bit for bit, and the device cuts isosurfaces into the host's
# quadrature points (region_motion.cpp, as region_mesh.cpp cuts them on the host)
mallard_no_contraction(numerics/teno_setup.cpp numerics/teno_shapes.cpp numerics/teno.cpp numerics/face_reconstruction.cpp
                       solver/solver_convective_flux.cpp solver/statistical_convergence.cpp common/region_motion.cpp
                       common/region_mesh.cpp)
# CPU SHA intrinsics, which nvcc's front end need not parse
if(mallard_nvcc)
    set_source_files_properties(common/sha256_hw.cpp PROPERTIES COMPILE_OPTIONS "--host-only")
endif()
target_link_libraries(MallardCore PRIVATE yaml-cpp::yaml-cpp)
mallard_target_warnings(MallardCore)

# mallard new and the test suite find their data in the source tree when run from the build tree
set_source_files_properties(common/build_info.cpp PROPERTIES
    COMPILE_DEFINITIONS "MALLARD_SOURCE_DIR=\"${PROJECT_SOURCE_DIR}\"")

string(TOUPPER "${CMAKE_BUILD_TYPE}" build_type_upper)
set(Mallard_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${build_type_upper}}")
string(STRIP "${Mallard_CXX_FLAGS}" Mallard_CXX_FLAGS)
string(REPLACE "\\" "\\\\" Mallard_CXX_FLAGS "${Mallard_CXX_FLAGS}")
string(REPLACE "\"" "\\\"" Mallard_CXX_FLAGS "${Mallard_CXX_FLAGS}")
configure_file(common/version.h.in ${CMAKE_CURRENT_BINARY_DIR}/generated/version.h @ONLY)
# The run report's plotting script, inlined into every report.html
file(READ common/run_page_plot.js run_page_plot_js)
configure_file(common/run_page_plot.inc.in ${CMAKE_CURRENT_BINARY_DIR}/generated/run_page_plot.inc @ONLY)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS common/run_page_plot.js)
# The git state for provenance, refreshed at every build rather than at configure time
set(git_version_command ${CMAKE_COMMAND} -DSOURCE_DIR=${CMAKE_SOURCE_DIR} -DGIT_EXECUTABLE=${GIT_EXECUTABLE}
    -DOUTPUT=${CMAKE_CURRENT_BINARY_DIR}/generated/git_version.h -P ${CMAKE_SOURCE_DIR}/cmake/git_version.cmake)
execute_process(COMMAND ${git_version_command})
add_custom_target(mallard_git_version COMMAND ${git_version_command}
    BYPRODUCTS ${CMAKE_CURRENT_BINARY_DIR}/generated/git_version.h)
add_dependencies(MallardCore mallard_git_version)
target_include_directories(MallardCore PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated)

# A multi-dimensional View's offset is 32 bits (unsigned with the offset patch above,
# else possibly signed), so a View with more entries than common/view_entries.h
# allows would alias them. Mallard compiles against a copy of Kokkos_BasicView.hpp
# that checks every allocation against it.
if(kokkos_SOURCE_DIR)
    set(Mallard_KOKKOS_BASIC_VIEW_HEADER ${kokkos_SOURCE_DIR}/core/src/View/Kokkos_BasicView.hpp)
else()
    get_target_property(kokkos_includes Kokkos::kokkoscore INTERFACE_INCLUDE_DIRECTORIES)
    find_file(Mallard_KOKKOS_BASIC_VIEW_HEADER View/Kokkos_BasicView.hpp PATHS ${kokkos_includes}
              NO_DEFAULT_PATH NO_CACHE)
endif()
set(basic_view_patched FALSE)
if(Mallard_KOKKOS_BASIC_VIEW_HEADER)
    file(READ ${Mallard_KOKKOS_BASIC_VIEW_HEADER} basic_view)
    set(include_anchor "#include <optional>\n#include <type_traits>\n")
    set(alloc_anchor "        allocation_size_from_mapping_and_accessor(arg_mapping, arg_accessor);\n")
    string(CONCAT alloc_check
        "    if constexpr (extents_type::rank() > 1 || std::is_same_v<layout_type, Kokkos::layout_stride>)\n"
        "      ::view_entries::check(Impl::get_property<Impl::LabelTag>(prop_copy), arg_mapping.required_span_size());\n")
    string(FIND "${basic_view}" "${include_anchor}" include_found)
    string(FIND "${basic_view}" "${alloc_anchor}" alloc_found)
    if(include_found GREATER_EQUAL 0 AND alloc_found GREATER_EQUAL 0)
        string(REPLACE "${include_anchor}" "${include_anchor}#include \"view_entries.h\"\n" basic_view "${basic_view}")
        string(REPLACE "${alloc_anchor}" "${alloc_anchor}${alloc_check}" basic_view "${basic_view}")
        file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/Kokkos_BasicView.hpp.guarded "${basic_view}")
        configure_file(${CMAKE_CURRENT_BINARY_DIR}/Kokkos_BasicView.hpp.guarded
                       ${CMAKE_CURRENT_BINARY_DIR}/kokkos_entries_guard/View/Kokkos_BasicView.hpp COPYONLY)
        target_include_directories(MallardCore SYSTEM BEFORE PUBLIC ${CMAKE_CURRENT_BINARY_DIR}/kokkos_entries_guard)
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${Mallard_KOKKOS_BASIC_VIEW_HEADER})
        set(basic_view_patched TRUE)
    endif()
endif()
if(NOT basic_view_patched)
    if(NOT kokkos_SOURCE_DIR)
        message(WARNING "Mallard: this Kokkos's View/Kokkos_BasicView.hpp does not allocate as the View size check "
                        "in src/CMakeLists.txt expects, so oversized Views are not rejected.")
    else()
        message(FATAL_ERROR "src/CMakeLists.txt: the pinned Kokkos's Kokkos_BasicView.hpp no longer allocates as the View "
                            "size check expects; update the check for this Kokkos version.")
    endif()
endif()
if(Mallard_ENABLE_MPI)
    target_link_libraries(MallardCore PUBLIC MPI::MPI_CXX)
    target_compile_definitions(MallardCore PUBLIC Mallard_HAS_MPI)
    if(Mallard_ENABLE_KAMINPAR)
        target_link_libraries(MallardCore PUBLIC KaMinPar::dKaMinPar)
        target_compile_definitions(MallardCore PUBLIC Mallard_HAS_KAMINPAR)
    endif()
    if(Mallard_GPU_AWARE_MPI)
        target_compile_definitions(MallardCore PUBLIC Mallard_GPU_AWARE_MPI)
    endif()
    if(Mallard_ENABLE_NCCL)
        target_include_directories(MallardCore SYSTEM PUBLIC ${NCCL_INCLUDE_DIR})
        target_link_libraries(MallardCore PUBLIC ${NCCL_LIBRARY})
        target_compile_definitions(MallardCore PUBLIC Mallard_HAS_NCCL)
    endif()
endif()

if(Mallard_ENABLE_ZLIB)
    target_link_libraries(MallardCore PUBLIC ZLIB::ZLIB)
    target_compile_definitions(MallardCore PUBLIC Mallard_HAS_ZLIB)
endif()

if(Mallard_ENABLE_HDF5)
    target_include_directories(MallardCore SYSTEM PUBLIC ${HDF5_C_INCLUDE_DIRS})
    target_compile_definitions(MallardCore PUBLIC Mallard_HAS_HDF5 ${HDF5_C_DEFINITIONS})
    target_link_libraries(MallardCore PUBLIC ${HDF5_C_LIBRARIES})
endif()

if(Mallard_ENABLE_COOLPROP)
    target_compile_definitions(MallardCore PUBLIC Mallard_HAS_COOLPROP)
    target_sources(MallardCore PRIVATE particles/liquid_coolprop.cpp)
    set_source_files_properties(particles/liquid_coolprop.cpp PROPERTIES
                                COMPILE_OPTIONS "-isystem;${COOLPROP_INCLUDE_DIR}")
    if(COOLPROP_SHARED)
        set_property(SOURCE particles/liquid_coolprop.cpp APPEND PROPERTY COMPILE_DEFINITIONS COOLPROP_LIB)
    endif()
    target_link_libraries(MallardCore PUBLIC mallard_coolprop)
endif()

if(Mallard_ENABLE_CGNS)
    target_compile_definitions(MallardCore PUBLIC Mallard_HAS_CGNS)
    target_link_libraries(MallardCore PRIVATE ${MALLARD_CGNS_LIBRARY})
endif()

# The commands of the mallard executable (cli.h), which the test suite also runs
add_library(MallardCommands STATIC campaign_main.cpp check_environment.cpp cli.cpp commands.cpp completion.cpp front_end.cpp install_verify.cpp run_main.cpp reactor_main.cpp mesh_convert.cpp info_main.cpp list_main.cpp expression_main.cpp diff_main.cpp extract_main.cpp convergence_main.cpp pack_main.cpp table_main.cpp validate_main.cpp session/session.cpp session/methods.cpp session/run_ctl.cpp)
target_link_libraries(MallardCommands PUBLIC MallardCore)
mallard_target_warnings(MallardCommands)
target_sources(MallardCommands PRIVATE signal_main.cpp)

add_executable(mallard main.cpp)
target_link_libraries(mallard PRIVATE MallardCommands)
set_target_properties(mallard PROPERTIES OUTPUT_NAME mallard${Mallard_DIM}d)
mallard_target_warnings(mallard)
# The C++ library API (include/mallard), compiled once for libmallard2d/3d and the test suite
add_library(MallardApi OBJECT api/mallard_api.cpp)
target_include_directories(MallardApi PUBLIC $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>)
target_include_directories(MallardApi PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated)
target_link_libraries(MallardApi PUBLIC MallardCommands)
mallard_target_warnings(MallardApi)
# libmallard2d/3d: the C++ library API, and the C interface of the reader that the Python package loads
if(Mallard_ENABLE_LIBRARY)
    add_library(MallardLibrary SHARED io/reader_c_api.cpp)
    target_link_libraries(MallardLibrary PRIVATE MallardApi MallardCommands MallardCore)
    # Kokkos's CUDA backend calls the driver API (libcuda.so.1). Where only the toolkit's stub stands in for it
    # (machines without a GPU driver), a program links against the library only with the stub on its own link line.
    if(Kokkos_ENABLE_CUDA)
        find_package(CUDAToolkit REQUIRED)
        target_link_libraries(MallardLibrary INTERFACE CUDA::cuda_driver)
    endif()
    target_include_directories(MallardLibrary INTERFACE $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
                                                        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
    target_compile_features(MallardLibrary INTERFACE cxx_std_17)
    set_target_properties(MallardLibrary PROPERTIES OUTPUT_NAME mallard${Mallard_DIM}d EXPORT_NAME mallard${Mallard_DIM}d)
    add_library(Mallard::mallard${Mallard_DIM}d ALIAS MallardLibrary)
    mallard_target_warnings(MallardLibrary)
endif()
# mallard._core2d/3d: the Python package's extension module, over libmallard2d/3d (nanobind), next to the library
if(Mallard_ENABLE_PYTHON_BINDINGS)
    find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
    execute_process(COMMAND ${Python_EXECUTABLE} -m nanobind --cmake_dir OUTPUT_VARIABLE nanobind_cmake_dir
                    OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    find_package(nanobind CONFIG QUIET HINTS ${nanobind_cmake_dir})
    if(NOT nanobind_FOUND)
        message(STATUS "Mallard: nanobind not found in ${Python_EXECUTABLE}'s environment, fetching it")
        include(FetchContent)
        FetchContent_Declare(nanobind GIT_REPOSITORY https://github.com/wjakob/nanobind.git GIT_TAG v3.1.0
                             GIT_SHALLOW TRUE GIT_SUBMODULES ext/robin_map)
        FetchContent_MakeAvailable(nanobind)
    endif()
    nanobind_add_module(MallardPython NB_STATIC NOMINSIZE api/python_module.cpp)
    target_link_libraries(MallardPython PRIVATE MallardLibrary)
    set_target_properties(MallardPython PROPERTIES OUTPUT_NAME _core${Mallard_DIM}d
                          LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
    if(APPLE)
        set(origin @loader_path)
    else()
        set(origin $ORIGIN)
    endif()
    # share/mallard/tools/mallard/ -> lib/, and the install's lib/ for copies in site-packages
    set_target_properties(MallardPython PROPERTIES BUILD_RPATH ${origin}
                          INSTALL_RPATH "${origin}/../../../../${CMAKE_INSTALL_LIBDIR};${CMAKE_INSTALL_FULL_LIBDIR}")
endif()
# Run as mallard, either solver runs the one of the case's dimension (front_end.h)
add_custom_command(TARGET mallard POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E create_symlink mallard${Mallard_DIM}d $<TARGET_FILE_DIR:mallard>/mallard)
