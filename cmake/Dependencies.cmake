include(FetchContent)

set(FETCHCONTENT_QUIET OFF)

# nlohmann/json (MIT)
FetchContent_Declare(
    nlohmann_json
    GIT_REPOSITORY https://github.com/nlohmann/json.git
    GIT_TAG v3.11.3
    GIT_SHALLOW TRUE
)

# stb (MIT / Public Domain)
FetchContent_Declare(
    stb
    GIT_REPOSITORY https://github.com/nothings/stb.git
    GIT_TAG master
    GIT_SHALLOW TRUE
)

# tinyexr (BSD-3-Clause)
FetchContent_Declare(
    tinyexr
    GIT_REPOSITORY https://github.com/syoyo/tinyexr.git
    GIT_TAG v1.0.9
    GIT_SHALLOW TRUE
)

# doctest (MIT)
if(CYNTC_BUILD_TESTS)
    FetchContent_Declare(
        doctest
        GIT_REPOSITORY https://github.com/doctest/doctest.git
        GIT_TAG v2.4.11
        GIT_SHALLOW TRUE
    )
endif()

set(JSON_BuildTests OFF CACHE INTERNAL "")
set(JSON_Install OFF CACHE INTERNAL "")
FetchContent_MakeAvailable(nlohmann_json)

FetchContent_Populate(stb)
add_library(cyntc_stb INTERFACE)
target_include_directories(cyntc_stb INTERFACE "${stb_SOURCE_DIR}")

FetchContent_Populate(tinyexr)
add_library(cyntc_tinyexr INTERFACE)
target_include_directories(cyntc_tinyexr INTERFACE "${tinyexr_SOURCE_DIR}" "${tinyexr_SOURCE_DIR}/deps/miniz")

if(CYNTC_BUILD_TESTS)
    set(DOCTEST_WITH_TESTS OFF CACHE INTERNAL "")
    set(DOCTEST_WITH_MAIN_IN_STATIC_LIB OFF CACHE INTERNAL "")
    FetchContent_MakeAvailable(doctest)
endif()

if(CYNTC_ENABLE_VULKAN)
    # Vulkan-Headers (Apache-2.0 / MIT)
    FetchContent_Declare(
        vulkan_headers
        GIT_REPOSITORY https://github.com/KhronosGroup/Vulkan-Headers.git
        GIT_TAG v1.4.309
        GIT_SHALLOW TRUE
    )
    set(VULKAN_HEADERS_ENABLE_TESTS OFF CACHE INTERNAL "")
    set(VULKAN_HEADERS_ENABLE_INSTALL OFF CACHE INTERNAL "")
    set(VULKAN_HEADERS_ENABLE_MODULE OFF CACHE INTERNAL "")
    FetchContent_MakeAvailable(vulkan_headers)

    # volk (MIT) - dynamic Vulkan loader, zero link dependency on vulkan-1.lib / libvulkan.so
    FetchContent_Declare(
        volk
        GIT_REPOSITORY https://github.com/zeux/volk.git
        GIT_TAG vulkan-sdk-1.4.309.0
        GIT_SHALLOW TRUE
    )
    set(VOLK_STATIC_DEFINES VK_NO_PROTOTYPES CACHE INTERNAL "")
    set(VOLK_INSTALL OFF CACHE INTERNAL "")
    set(VOLK_PULL_IN_VULKAN OFF CACHE INTERNAL "")
    FetchContent_MakeAvailable(volk)

    # Ensure volk sees Vulkan::Headers
    target_link_libraries(volk PUBLIC Vulkan::Headers)
    target_link_libraries(volk_headers INTERFACE Vulkan::Headers)
endif()
