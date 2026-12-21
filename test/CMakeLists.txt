# CMakeLists.txt for mallard-test2d/3d
# Tests shared by both dimensions, then those specific to one
set(MALLARD_TEST_SOURCES
    test_main.cpp
    divergence_report_test.cpp
    derived_fields_test.cpp
    scratch.cpp
    common_math_test.cpp
    surface_decimate_test.cpp
    json_test.cpp
    view_entries_test.cpp
    kexpr_test.cpp
    region_test.cpp
    region_mesh_test.cpp
    region_motion_test.cpp
    region_sampler_test.cpp
    region_surface_test.cpp
    initial_state_test.cpp
    point_cloud_test.cpp
    source_terms_test.cpp
    plugins_test.cpp
    rotating_frame_test.cpp
    case_template_test.cpp
    front_end_test.cpp
    cli_test.cpp
    session_test.cpp
    run_ctl_test.cpp
    json_schema.cpp
    cpp_api_test.cpp
    time_integrator_test.cpp
    binding_test.cpp
    comm_test.cpp
    chemistry_thermo_test.cpp
    chemistry_kinetics_test.cpp
    chemistry_reactor_test.cpp
    chemistry_benchmark_test.cpp
    chemistry_transport_test.cpp
    flamelet_table_test.cpp
    flamelet_gas_test.cpp
    flamelet_solver_test.cpp
    flamelet_les_test.cpp
    mixture_test.cpp
    radiation_test.cpp
    mixture_transport_test.cpp
    mesh_block_test.cpp
    mesh_file_formats_test.cpp
    mesh_import_test.cpp
    distributed_mesh_test.cpp
    structured_blocks_test.cpp
    face_weights_test.cpp
    statistics_test.cpp
    conditional_statistics_test.cpp
    probes_test.cpp
    region_snapshots_test.cpp
    probe_reference_test.cpp
    insitu_statistics_test.cpp
    remap_test.cpp
    les_test.cpp
    entropy_flux_test.cpp
    mixture_entropy_flux_test.cpp
    numerics_preset_test.cpp
    tfles_test.cpp
    check_test.cpp
    gas_models_test.cpp
    restart_changes_test.cpp
    stencils_test.cpp
    lebesgue_test.cpp
    run_report_test.cpp
    run_page_test.cpp
    error_messages_test.cpp
    boundary_coordinates_test.cpp
    boundary_profiles_test.cpp
    synthetic_inflow_test.cpp
    precursor_inflow_test.cpp
    provenance_test.cpp
    health_test.cpp
    input_upgrade_test.cpp
    field_units_test.cpp
    format_compat_test.cpp
    output_reader_test.cpp
    post_extract_test.cpp
    post_derive_test.cpp
    post_average_test.cpp
    post_flame_test.cpp
    post_convergence_test.cpp
    post_signal_test.cpp
    wall_model_test.cpp
    units_test.cpp
    periodic_pairs_test.cpp
    rotational_periodic_test.cpp
    invariance_test.cpp
    inlet_test.cpp
    step_queue_test.cpp
    gated_test.cpp
    statistical_convergence_test.cpp
    particle_output_test.cpp
    particle_crossings_test.cpp
    particle_trajectories_test.cpp
    particle_sort_test.cpp
    particles_breakup_test.cpp
    particles_coupling_test.cpp
    particles_dispersion_test.cpp
    particles_evaporation_test.cpp
    particles_injection_test.cpp
    liquid_library_test.cpp
    particles_test.cpp
    viscous_order_test.cpp
    high_order_output_test.cpp
    surface_high_order_test.cpp
)
if(Mallard_DIM EQUAL 2)
    list(APPEND MALLARD_TEST_SOURCES
    mesh_test.cpp
    curved_test.cpp
    physics_test.cpp
    riemann_solver_test.cpp
    reconstruction_test.cpp
    solver_test.cpp
    teno_test.cpp
    viscous_test.cpp
    restart_test.cpp
    run_control_test.cpp
    triggers_test.cpp
    step_control_test.cpp
    boundary_test.cpp
    boundary_types_test.cpp
    nscbc_test.cpp
    source_test.cpp
    axisymmetric_test.cpp
    io_test.cpp
    mesh_file_test.cpp
    mpi_test.cpp
    periodic_test.cpp
    preset_validation_test.cpp
    positivity_test.cpp
    )
else()
    list(APPEND MALLARD_TEST_SOURCES
    physics3d_test.cpp
    mesh3d_test.cpp
    curved3d_test.cpp
    teno3d_test.cpp
    riemann3d_test.cpp
    boundary3d_test.cpp
    patch_coordinates_test.cpp
    gradient3d_test.cpp
    solver3d_test.cpp
    io3d_test.cpp
    mpi3d_test.cpp
    periodic3d_test.cpp
    polyhedra_test.cpp
    )
endif()
add_executable(mallard-test ${MALLARD_TEST_SOURCES})
set_target_properties(mallard-test PROPERTIES OUTPUT_NAME mallard-test${Mallard_DIM}d)

# The compiled expressions round every operation on its own, and so must their hand-written references
mallard_no_contraction(kexpr_test.cpp)
# They inline the Riemann solvers, which src/CMakeLists.txt compiles without contraction
mallard_no_contraction(riemann_solver_test.cpp riemann3d_test.cpp mixture_test.cpp teno3d_test.cpp entropy_flux_test.cpp
                       mixture_entropy_flux_test.cpp)
# The point-cloud search must keep its ties where GPU kernels fuse multiplies and adds
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang" AND NOT mallard_nvcc)
    set_source_files_properties(point_cloud_test.cpp PROPERTIES COMPILE_OPTIONS -ffp-contract=fast)
endif()
target_include_directories(mallard-test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_definitions(mallard-test PRIVATE MALLARD_EXECUTABLE="$<TARGET_FILE:mallard>")
add_dependencies(mallard-test mallard)
# The example plugin, as a plugin of this build, and built for the other dimension, which loading must refuse;
# the plugins' Kokkos symbols resolve to the test executable's
set_target_properties(mallard-test PROPERTIES ENABLE_EXPORTS ON)
foreach(plugin_dim ${Mallard_DIM} other)
    if(plugin_dim STREQUAL "other")
        math(EXPR plugin_dim "5 - ${Mallard_DIM}")
        set(plugin_target mallard_test_plugin_other)
    else()
        set(plugin_target mallard_test_plugin)
    endif()
    add_library(${plugin_target} MODULE ${PROJECT_SOURCE_DIR}/examples/plugin/heat_blob.cpp)
    mallard_plugin_target(${plugin_target} ${plugin_dim})
    mallard_target_warnings(${plugin_target})
    add_dependencies(mallard-test ${plugin_target})
    string(TOUPPER ${plugin_target} plugin_macro)
    target_compile_definitions(mallard-test PRIVATE ${plugin_macro}="$<TARGET_FILE:${plugin_target}>")
endforeach()
# The run-control tests start runs on several ranks with the MPI launcher
if(Mallard_ENABLE_MPI AND MPIEXEC_EXECUTABLE)
    target_compile_definitions(mallard-test PRIVATE MALLARD_MPIEXEC="${MPIEXEC_EXECUTABLE}")
    execute_process(COMMAND ${MPIEXEC_EXECUTABLE} --version OUTPUT_VARIABLE mpiexec_version ERROR_QUIET)
    if(mpiexec_version MATCHES "Open MPI|OpenRTE|PRRTE")
        target_compile_definitions(mallard-test PRIVATE MALLARD_MPIEXEC_OPEN_MPI)
    endif()
endif()

# Test-only: `cmake --install` leaves GoogleTest out
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

target_link_libraries(mallard-test PRIVATE GTest::gtest)

target_link_libraries(mallard-test PRIVATE MallardCommands MallardApi)
# Malformed CGNS files written by the tests
if(Mallard_ENABLE_CGNS)
    target_link_libraries(mallard-test PRIVATE ${MALLARD_CGNS_LIBRARY})
endif()
mallard_target_warnings(mallard-test)
