# The C++ programs of the API guides (docs/guide/cpp_api.md, docs/guide/api_cookbook.md), built against Mallard:
#   cmake -S examples/api -B build-api -DCMAKE_PREFIX_PATH=<Mallard's install prefix>
# A build of Mallard builds them too (Mallard_ENABLE_LIBRARY), so a guide's program that stops compiling fails it;
# test/python/test_api_examples.py runs them.
cmake_minimum_required(VERSION 3.21)
project(mallard_api_examples LANGUAGES CXX)

if(NOT TARGET Mallard::mallard2d AND NOT TARGET Mallard::mallard3d)
    find_package(Mallard REQUIRED COMPONENTS 2d)
endif()
if(TARGET Mallard::mallard2d)
    set(mallard_library Mallard::mallard2d)
else()
    set(mallard_library Mallard::mallard3d)
endif()

file(GLOB programs CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp)
foreach(source ${programs})
    get_filename_component(program ${source} NAME_WE)
    add_executable(mallard_api_${program} ${source})
    set_target_properties(mallard_api_${program} PROPERTIES OUTPUT_NAME ${program})
    target_link_libraries(mallard_api_${program} PRIVATE ${mallard_library})
    if(COMMAND mallard_target_warnings)
        mallard_target_warnings(mallard_api_${program})
    endif()
endforeach()
