# Imports CyNNL (>= 0.4.2) without modifying any file inside the CyNNL repository.
#
# Two supported ways, both exposing cynnl::core (and cynnl::vk + cynnl::volk when Vulkan is on):
#   - Default: add_subdirectory(${CYNNL_DIR}) builds CyNNL inside this build tree, with the same
#     generator, configuration and runtime library as CyNTC (incremental rebuilds, multi-config safe).
#   - -DCYNTC_FIND_CYNNL_PACKAGE=ON: find_package(CyNNL 0.4.2 CONFIG) uses an installed CyNNL
#     (pass -DCyNNL_DIR=<prefix>/lib/cmake/CyNNL or CMAKE_PREFIX_PATH).
#
# CyNNL also provides the Slang toolchain used for CyNTC shaders (cynnl_add_slang_shader,
# pinned and hash-checked slangc, public modules for `import cynnl;`).

# 0.4.2: order of the CPU sums (decodePixelCpu), cynnl/core/file_io.hpp.
set(CYNTC_CYNNL_MIN_VERSION 0.4.2)

option(CYNTC_FIND_CYNNL_PACKAGE "Use an installed CyNNL package (find_package) instead of add_subdirectory" OFF)
set(CYNNL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../CyNNL" CACHE PATH "Path to the CyNNL source repository (add_subdirectory mode)")

# Backward compatibility: CYNTC_SLANGC_PATH forwards to CyNNL's slangc resolution.
if(CYNTC_SLANGC_PATH AND NOT CYNNL_SLANGC_PATH)
    set(CYNNL_SLANGC_PATH "${CYNTC_SLANGC_PATH}" CACHE FILEPATH "Optional explicit path to slangc executable" FORCE)
endif()
if(DEFINED CYNTC_FETCH_SLANG)
    set(CYNNL_FETCH_SLANG ${CYNTC_FETCH_SLANG} CACHE BOOL "Fetch the pinned prebuilt slangc when none is found")
endif()

if(CYNTC_FIND_CYNNL_PACKAGE)
    if(CYNTC_ENABLE_VULKAN)
        find_package(CyNNL ${CYNTC_CYNNL_MIN_VERSION} CONFIG REQUIRED COMPONENTS vk)
    else()
        find_package(CyNNL ${CYNTC_CYNNL_MIN_VERSION} CONFIG REQUIRED)
    endif()
    message(STATUS "CyNTC: Using installed CyNNL ${CyNNL_VERSION} (${CyNNL_DIR})")
else()
    get_filename_component(CYNNL_DIR_ABS "${CYNNL_DIR}" ABSOLUTE)
    if(NOT EXISTS "${CYNNL_DIR_ABS}/CMakeLists.txt")
        message(FATAL_ERROR "CyNTC: CyNNL not found at '${CYNNL_DIR_ABS}'. Pass -DCYNNL_DIR=/path/to/CyNNL "
                            "or -DCYNTC_FIND_CYNNL_PACKAGE=ON.")
    endif()

    set(CYNNL_ENABLE_VULKAN ${CYNTC_ENABLE_VULKAN} CACHE BOOL "" FORCE)
    set(CYNNL_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(CYNNL_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
    set(CYNNL_INSTALL OFF CACHE BOOL "" FORCE)
    add_subdirectory("${CYNNL_DIR_ABS}" "${CMAKE_BINARY_DIR}/_cynnl" EXCLUDE_FROM_ALL)
    # A Cyngine tier (CyngineBuild.cmake) also applies to the CyNNL code compiled here: CyNNL only
    # accepts CYNNL_CYNGINE_TIER as a top-level project.
    foreach(_t cynnl_core cynnl_vk cynnl_volk cynnl_vk_headless)
        if(TARGET ${_t})
            get_target_property(_type ${_t} TYPE)
            if(NOT _type STREQUAL "INTERFACE_LIBRARY")
                cyntc_apply_cyngine_tier(${_t})
            endif()
        endif()
    endforeach()

    get_property(_cynnl_version DIRECTORY "${CYNNL_DIR_ABS}" PROPERTY VERSION)
    if(NOT _cynnl_version)
        get_directory_property(_cynnl_version DIRECTORY "${CYNNL_DIR_ABS}" DEFINITION PROJECT_VERSION)
    endif()
    if(_cynnl_version VERSION_LESS CYNTC_CYNNL_MIN_VERSION)
        message(FATAL_ERROR "CyNTC: CyNNL >= ${CYNTC_CYNNL_MIN_VERSION} is required (found '${_cynnl_version}' at ${CYNNL_DIR_ABS}).")
    endif()
    message(STATUS "CyNTC: Using CyNNL ${_cynnl_version} from ${CYNNL_DIR_ABS} (add_subdirectory)")
endif()

foreach(_t cynnl::core)
    if(NOT TARGET ${_t})
        message(FATAL_ERROR "CyNTC: CyNNL did not provide target ${_t}")
    endif()
endforeach()
if(CYNTC_ENABLE_VULKAN)
    foreach(_t cynnl::vk cynnl::volk)
        if(NOT TARGET ${_t})
            message(FATAL_ERROR "CyNTC: CyNNL did not provide target ${_t} (was it built with CYNNL_ENABLE_VULKAN=ON?)")
        endif()
    endforeach()
endif()
