# The libraries Mallard builds against, each pinned to the commit of a release. Included by CMakeLists.txt,
# this declares them for FetchContent_MakeAvailable: an installed package is used when one is found
# (FIND_PACKAGE_ARGS), else the pinned commit is downloaded at configure time, or taken from external/<name>
# when that holds its sources (release source archives). Kokkos is never searched for unless
# FETCHCONTENT_TRY_FIND_PACKAGE_MODE is ALWAYS (as in Spack), so that a default build compiles the pinned
# Kokkos with Mallard's options (docs/design/dependencies.md).
#
# Run as a script, it downloads the sources of every dependency (or of those NAMES lists) into
# DESTINATION/<name>, for offline builds:
#
#   cmake -DDESTINATION=external [-DNAMES="kokkos;hdf5"] -P cmake/dependencies.cmake
include(FetchContent)

# mallard_dependency(<name> <version> <repository> <commit> [FetchContent_Declare options...])
function(mallard_dependency name version repository commit)
    string(TOLOWER ${name} lower)
    get_filename_component(root ${CMAKE_CURRENT_FUNCTION_LIST_DIR} DIRECTORY)
    # A PATCH_COMMAND applies to the download; the sources in external/ carry it already
    cmake_parse_arguments(PARSE_ARGV 4 dep "" "" "PATCH_COMMAND;FIND_PACKAGE_ARGS")
    set(patch)
    if(dep_PATCH_COMMAND)
        set(patch PATCH_COMMAND ${dep_PATCH_COMMAND})
    endif()
    if(DEFINED dep_FIND_PACKAGE_ARGS OR "FIND_PACKAGE_ARGS" IN_LIST dep_KEYWORDS_MISSING_VALUES)
        list(APPEND dep_UNPARSED_ARGUMENTS FIND_PACKAGE_ARGS ${dep_FIND_PACKAGE_ARGS})
    endif()
    if(CMAKE_SCRIPT_MODE_FILE)
        # KaMinPar fetches dependencies of its own, which external/ cannot replace
        if((NAMES AND NOT lower IN_LIST NAMES) OR (NOT NAMES AND lower STREQUAL "kaminpar"))
            return()
        endif()
        set(scratch ${DESTINATION}/.fetch/${lower})
        FetchContent_Populate(${name} QUIET GIT_REPOSITORY ${repository} GIT_TAG ${commit} GIT_SUBMODULES "" ${patch}
                              SOURCE_DIR ${DESTINATION}/${lower}
                              BINARY_DIR ${scratch}/build SUBBUILD_DIR ${scratch}/subbuild)
        file(REMOVE_RECURSE ${DESTINATION}/${lower}/.git ${scratch})
        file(WRITE ${DESTINATION}/${lower}/.mallard-pin "${name} ${version} ${commit}\n")
        message(STATUS "${name} ${version} (${commit}): ${DESTINATION}/${lower}")
    elseif(EXISTS ${root}/external/${lower}/CMakeLists.txt)
        FetchContent_Declare(${name} SOURCE_DIR ${root}/external/${lower} ${dep_UNPARSED_ARGUMENTS})
    else()
        FetchContent_Declare(${name} GIT_REPOSITORY ${repository} GIT_TAG ${commit} GIT_SUBMODULES "" ${patch}
                             ${dep_UNPARSED_ARGUMENTS})
    endif()
endfunction()

if(CMAKE_SCRIPT_MODE_FILE)
    if(NOT DESTINATION)
        message(FATAL_ERROR "cmake -DDESTINATION=<directory> [-DNAMES=<name;...>] -P cmake/dependencies.cmake")
    endif()
    get_filename_component(DESTINATION ${DESTINATION} ABSOLUTE)
endif()

mallard_dependency(Kokkos 5.2.2 https://github.com/kokkos/kokkos.git 8e15454876298832f013ebcaf08d53825b5bda40
                   SYSTEM)
mallard_dependency(HDF5 2.2.0 https://github.com/HDFGroup/hdf5.git 49df1b4e5ca4108d56e80f06321a749da1535268
                   EXCLUDE_FROM_ALL SYSTEM FIND_PACKAGE_ARGS COMPONENTS C)
mallard_dependency(cgns 4.5.0 https://github.com/CGNS/CGNS.git c64b4abf7f5e9ca28c1afa3a4609efca961cee02
                   EXCLUDE_FROM_ALL SYSTEM FIND_PACKAGE_ARGS NAMES CGNS CONFIG)
mallard_dependency(yaml-cpp 0.9.0 https://github.com/jbeder/yaml-cpp.git 56e3bb550c91fd7005566f19c079cb7a503223cf
                   EXCLUDE_FROM_ALL SYSTEM FIND_PACKAGE_ARGS 0.8 CONFIG)
mallard_dependency(toml11 4.4.0 https://github.com/ToruNiina/toml11.git be08ba2be2a964edcdb3d3e3ea8d100abc26f286
                   EXCLUDE_FROM_ALL SYSTEM FIND_PACKAGE_ARGS 4 CONFIG)
mallard_dependency(googletest 1.18.0 https://github.com/google/googletest.git 063de7e9578f82b369302001269680b4b1553359
                   SYSTEM FIND_PACKAGE_ARGS 1.18 NAMES GTest CONFIG)
mallard_dependency(KaMinPar 3.7.3 https://github.com/KaHIP/KaMinPar.git 00fa1ef4150b558a1260918fe8dc49dae048ea62
                   EXCLUDE_FROM_ALL SYSTEM FIND_PACKAGE_ARGS 3.7.3 CONFIG)

if(CMAKE_SCRIPT_MODE_FILE)
    file(REMOVE_RECURSE ${DESTINATION}/.fetch)
endif()
