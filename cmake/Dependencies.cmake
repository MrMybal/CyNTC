include(FetchContent)

set(FETCHCONTENT_QUIET OFF)

# nlohmann/json (MIT)
FetchContent_Declare(
    nlohmann_json
    GIT_REPOSITORY https://github.com/nlohmann/json.git
    GIT_TAG v3.11.3
    GIT_SHALLOW TRUE
)

# stb (MIT / Public Domain). stb has no release tags: pin an exact commit so every configure
# fetches the same sources (a commit hash cannot be fetched shallowly).
FetchContent_Declare(
    stb
    GIT_REPOSITORY https://github.com/nothings/stb.git
    GIT_TAG 6b5799bae8a1fe3792691ef4b72ae26434c3e799
    GIT_SHALLOW FALSE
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
