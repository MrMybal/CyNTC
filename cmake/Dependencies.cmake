# Third-party code lives in third_party/ with its licence (third_party/README.md): configuring
# downloads nothing, so FETCHCONTENT_FULLY_DISCONNECTED=ON works out of the box.
# Every directory can be pointed elsewhere (CYNTC_<NAME>_DIR); a target defined before CyNTC is
# configured (nlohmann_json::nlohmann_json, doctest::doctest) is used as it is.

set(CYNTC_THIRD_PARTY_DIR "${CMAKE_CURRENT_LIST_DIR}/../third_party")
get_filename_component(CYNTC_THIRD_PARTY_DIR "${CYNTC_THIRD_PARTY_DIR}" ABSOLUTE)

set(CYNTC_NLOHMANN_JSON_DIR "${CYNTC_THIRD_PARTY_DIR}/nlohmann_json/include" CACHE PATH
    "Directory containing nlohmann/json.hpp")
set(CYNTC_STB_DIR "${CYNTC_THIRD_PARTY_DIR}/stb" CACHE PATH
    "Directory containing stb_image.h and stb_image_write.h")
set(CYNTC_TINYEXR_DIR "${CYNTC_THIRD_PARTY_DIR}/tinyexr" CACHE PATH
    "Directory containing tinyexr.h")
set(CYNTC_DOCTEST_DIR "${CYNTC_THIRD_PARTY_DIR}/doctest" CACHE PATH
    "Directory containing doctest/doctest.h")

function(_cyntc_require_file path var)
    if(NOT EXISTS "${path}")
        message(FATAL_ERROR "CyNTC: ${path} not found (${var})")
    endif()
endfunction()

# nlohmann/json (MIT) - encoder configuration and reports
if(NOT TARGET nlohmann_json::nlohmann_json)
    _cyntc_require_file("${CYNTC_NLOHMANN_JSON_DIR}/nlohmann/json.hpp" CYNTC_NLOHMANN_JSON_DIR)
    add_library(cyntc_nlohmann_json INTERFACE)
    target_include_directories(cyntc_nlohmann_json SYSTEM INTERFACE "${CYNTC_NLOHMANN_JSON_DIR}")
    add_library(nlohmann_json::nlohmann_json ALIAS cyntc_nlohmann_json)
endif()

# stb_image / stb_image_write (MIT or public domain) - encoder image I/O
_cyntc_require_file("${CYNTC_STB_DIR}/stb_image.h" CYNTC_STB_DIR)
add_library(cyntc_stb INTERFACE)
target_include_directories(cyntc_stb SYSTEM INTERFACE "${CYNTC_STB_DIR}")

# tinyexr (BSD-3-Clause) - encoder EXR input; uses stb_image's zlib (no miniz)
_cyntc_require_file("${CYNTC_TINYEXR_DIR}/tinyexr.h" CYNTC_TINYEXR_DIR)
add_library(cyntc_tinyexr INTERFACE)
target_include_directories(cyntc_tinyexr SYSTEM INTERFACE "${CYNTC_TINYEXR_DIR}")

# doctest (MIT) - tests only
if(CYNTC_BUILD_TESTS AND NOT TARGET doctest::doctest)
    _cyntc_require_file("${CYNTC_DOCTEST_DIR}/doctest/doctest.h" CYNTC_DOCTEST_DIR)
    add_library(cyntc_doctest INTERFACE)
    target_include_directories(cyntc_doctest SYSTEM INTERFACE "${CYNTC_DOCTEST_DIR}")
    add_library(doctest::doctest ALIAS cyntc_doctest)
endif()
