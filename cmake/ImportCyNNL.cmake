# Consumes CyNNL without modifying any file inside the CyNNL repository.
#   - CPU-only mode (CYNTC_ENABLE_VULKAN=OFF): uses add_subdirectory directly
#     so cynnl::core is built in-tree with zero Vulkan dependency.
#   - Vulkan mode (CYNTC_ENABLE_VULKAN=ON): CyNNL/src/vk uses ${CMAKE_SOURCE_DIR},
#     so we configure & build CyNNL in an isolated sub-build (or reuse CYNNL_BUILD_DIR)
#     and expose IMPORTED targets cynnl::core, cynnl::vk, volk, volk_headers, Vulkan::Headers.

set(CYNNL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../CyNNL" CACHE PATH "Path to CyNNL repository")
set(CYNNL_BUILD_DIR "" CACHE PATH "Optional path to an existing CyNNL Vulkan build directory")

get_filename_component(CYNNL_DIR_ABS "${CYNNL_DIR}" ABSOLUTE)
if(NOT EXISTS "${CYNNL_DIR_ABS}/CMakeLists.txt")
    message(FATAL_ERROR "CyNTC: CyNNL not found at '${CYNNL_DIR_ABS}'. Pass -DCYNNL_DIR=/path/to/CyNNL.")
endif()

set(CYNNL_PUBLIC_SHADERS_DIR "${CYNNL_DIR_ABS}/shaders/public" CACHE INTERNAL "CyNNL public Slang modules directory")
message(STATUS "CyNTC: Using CyNNL at ${CYNNL_DIR_ABS}")

if(NOT CYNTC_ENABLE_VULKAN)
    # CPU-only path: CyNNL/CMakeLists.txt uses CMAKE_CURRENT_SOURCE_DIR for cynnl_core.
    set(CYNNL_ENABLE_VULKAN OFF CACHE BOOL "" FORCE)
    set(CYNNL_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(CYNNL_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
    add_subdirectory("${CYNNL_DIR_ABS}" "${CMAKE_BINARY_DIR}/_cynnl_cpu" EXCLUDE_FROM_ALL)
else()
    # Vulkan path: build or reuse an isolated CyNNL Vulkan build so its internal
    # ${CMAKE_SOURCE_DIR} references resolve strictly to CyNNL.
    if(CYNNL_BUILD_DIR AND EXISTS "${CYNNL_BUILD_DIR}")
        get_filename_component(_cynnl_bin "${CYNNL_BUILD_DIR}" ABSOLUTE)
    else()
        set(_cynnl_bin "${CMAKE_BINARY_DIR}/_cynnl_vk")
        set(_cynnl_cfg_args
            -S "${CYNNL_DIR_ABS}"
            -B "${_cynnl_bin}"
            -G "${CMAKE_GENERATOR}"
            "-DCYNNL_ENABLE_VULKAN=ON"
            "-DCYNNL_BUILD_TESTS=OFF"
            "-DCYNNL_BUILD_BENCHMARKS=OFF"
        )
        if(CMAKE_BUILD_TYPE)
            list(APPEND _cynnl_cfg_args "-DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}")
        endif()
        if(CYNTC_SLANGC_PATH)
            list(APPEND _cynnl_cfg_args "-DCYNNL_SLANGC_PATH=${CYNTC_SLANGC_PATH}")
        endif()
        message(STATUS "CyNTC: Configuring isolated CyNNL Vulkan sub-build in ${_cynnl_bin}")
        execute_process(
            COMMAND "${CMAKE_COMMAND}" ${_cynnl_cfg_args}
            RESULT_VARIABLE _cynnl_cfg_res
        )
        if(NOT _cynnl_cfg_res EQUAL 0)
            message(FATAL_ERROR "CyNTC: Failed to configure CyNNL Vulkan sub-build (exit ${_cynnl_cfg_res}).")
        endif()
    endif()

    set(_cynnl_build_cmd "${CMAKE_COMMAND}" --build "${_cynnl_bin}" --target cynnl_core cynnl_vk volk)
    if(CMAKE_BUILD_TYPE)
        list(APPEND _cynnl_build_cmd --config "${CMAKE_BUILD_TYPE}")
    endif()
    message(STATUS "CyNTC: Building CyNNL targets (cynnl_core, cynnl_vk, volk) in ${_cynnl_bin}")
    execute_process(
        COMMAND ${_cynnl_build_cmd}
        RESULT_VARIABLE _cynnl_bld_res
    )
    if(NOT _cynnl_bld_res EQUAL 0)
        message(FATAL_ERROR "CyNTC: Failed to build CyNNL Vulkan targets (exit ${_cynnl_bld_res}).")
    endif()

    find_library(CYNNL_CORE_LIB
        NAMES cynnl_core libcynnl_core
        PATHS "${_cynnl_bin}" "${_cynnl_bin}/Release" "${_cynnl_bin}/Debug"
        NO_DEFAULT_PATH REQUIRED
    )
    find_library(CYNNL_VK_LIB
        NAMES cynnl_vk libcynnl_vk
        PATHS "${_cynnl_bin}/src/vk" "${_cynnl_bin}/src/vk/Release" "${_cynnl_bin}/src/vk/Debug"
        NO_DEFAULT_PATH REQUIRED
    )
    find_library(CYNNL_VOLK_LIB
        NAMES volk libvolk
        PATHS "${_cynnl_bin}/_deps/volk-build" "${_cynnl_bin}/_deps/volk-build/Release" "${_cynnl_bin}/_deps/volk-build/Debug"
        NO_DEFAULT_PATH REQUIRED
    )

    set(_vk_headers_inc "${_cynnl_bin}/_deps/vulkan_headers-src/include")
    set(_volk_inc "${_cynnl_bin}/_deps/volk-src")
    if(NOT EXISTS "${_vk_headers_inc}/vulkan/vulkan.h")
        message(FATAL_ERROR "CyNTC: Vulkan-Headers not found in ${_vk_headers_inc}")
    endif()

    if(NOT TARGET Vulkan::Headers)
        add_library(Vulkan::Headers INTERFACE IMPORTED)
        target_include_directories(Vulkan::Headers INTERFACE "${_vk_headers_inc}")
    endif()

    if(NOT TARGET volk_headers)
        add_library(volk_headers INTERFACE IMPORTED)
        target_include_directories(volk_headers INTERFACE "${_volk_inc}")
        target_compile_definitions(volk_headers INTERFACE VK_NO_PROTOTYPES)
        target_link_libraries(volk_headers INTERFACE Vulkan::Headers)
    endif()

    if(NOT TARGET volk)
        add_library(volk STATIC IMPORTED)
        set_target_properties(volk PROPERTIES IMPORTED_LOCATION "${CYNNL_VOLK_LIB}")
        target_include_directories(volk INTERFACE "${_volk_inc}")
        target_compile_definitions(volk INTERFACE VK_NO_PROTOTYPES)
        target_link_libraries(volk INTERFACE Vulkan::Headers)
        if(UNIX AND NOT APPLE)
            target_link_libraries(volk INTERFACE dl)
        endif()
    endif()

    find_package(Threads REQUIRED)

    if(NOT TARGET cynnl::core)
        add_library(cynnl::core STATIC IMPORTED)
        set_target_properties(cynnl::core PROPERTIES IMPORTED_LOCATION "${CYNNL_CORE_LIB}")
        target_include_directories(cynnl::core INTERFACE "${CYNNL_DIR_ABS}/include")
        target_link_libraries(cynnl::core INTERFACE Threads::Threads)
    endif()

    if(NOT TARGET cynnl::vk)
        add_library(cynnl::vk STATIC IMPORTED)
        set_target_properties(cynnl::vk PROPERTIES IMPORTED_LOCATION "${CYNNL_VK_LIB}")
        target_include_directories(cynnl::vk INTERFACE "${CYNNL_DIR_ABS}/include")
        target_link_libraries(cynnl::vk INTERFACE cynnl::core volk)
    endif()

    # Reuse slangc fetched/detected by CyNNL if CYNTC_SLANGC_PATH was not explicitly set
    if(NOT CYNTC_SLANGC_PATH)
        file(GLOB _cynnl_slang_candidates
            "${_cynnl_bin}/_deps/slang_prebuilt-src/bin/slangc.exe"
            "${_cynnl_bin}/_deps/slang_prebuilt-src/bin/slangc"
        )
        list(LENGTH _cynnl_slang_candidates _slang_found)
        if(_slang_found GREATER 0)
            list(GET _cynnl_slang_candidates 0 _first_slang)
            set(CYNTC_SLANGC_PATH "${_first_slang}" CACHE FILEPATH "" FORCE)
        endif()
    endif()
endif()
