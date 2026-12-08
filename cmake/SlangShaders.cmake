# CyNTC Slang shaders are compiled with CyNNL's cynnl_add_slang_shader():
#   - slangc is resolved once by CyNNL (CYNNL_SLANGC_PATH, system slangc, or the pinned prebuilt
#     release downloaded with a SHA256 check), so CyNNL and CyNTC use the same compiler;
#   - CyNNL's public modules (`import cynnl;`) are on the include path and tracked as dependencies;
#   - with Ninja / Makefiles a slangc depfile tracks every imported CyNTC module.
#
# The programs are listed once, in programs.inc files (src/runtime/programs.inc for the runtime,
# src/encode/gpu/programs.inc for the GPU encoder); docs/BuildManifest.md gives the same list to
# hosts that compile them themselves.

if(NOT COMMAND cynnl_add_slang_shader)
    message(FATAL_ERROR "CyNTC: cynnl_add_slang_shader() is not available; CyNNL >= 0.4 with Vulkan is required.")
endif()

cynnl_resolve_slangc()
cynnl_get_public_slang_deps(CYNTC_CYNNL_SLANG_DEPS)
# A strict build also makes slangc warnings (e.g. E41012, implicit profile upgrade) fatal.
if(CYNTC_CYNGINE_STRICT)
    set(CYNNL_SLANG_WARNINGS_AS_ERRORS ON)
endif()

file(GLOB CYNTC_SLANG_SOURCES CONFIGURE_DEPENDS
    "${PROJECT_SOURCE_DIR}/shaders/common/*.slang"
    "${PROJECT_SOURCE_DIR}/shaders/encoders/*.slang"
    "${PROJECT_SOURCE_DIR}/shaders/public/*.slang")

# Thin wrapper keeping CyNTC's NAME -> <name>_spv.hpp / cyntc::shaders::get<Name>Spv() contract.
function(cyntc_add_slang_shader)
    cmake_parse_arguments(PARSE_ARGV 0 ARG "" "NAME;SOURCE;ENTRY;STAGE;PROFILE;OUTPUT_DIR;OUTPUT_HEADER" "CAPABILITIES;DEFINES;DEPENDS")
    set(_out "")
    if(ARG_OUTPUT_HEADER)
        list(APPEND _out OUTPUT_HEADER "${ARG_OUTPUT_HEADER}")
    endif()
    cynnl_add_slang_shader(
        NAME "${ARG_NAME}"
        SOURCE "${ARG_SOURCE}"
        ENTRY "${ARG_ENTRY}"
        STAGE "${ARG_STAGE}"
        PROFILE "${ARG_PROFILE}"
        OUTPUT_DIR "${ARG_OUTPUT_DIR}"
        ${_out}
        NAMESPACE cyntc::shaders
        INCLUDE_DIRS
            "${PROJECT_SOURCE_DIR}/shaders"
            "${PROJECT_SOURCE_DIR}/shaders/common"
            "${PROJECT_SOURCE_DIR}/shaders/encoders"
            "${PROJECT_SOURCE_DIR}/shaders/public"
        CAPABILITIES ${ARG_CAPABILITIES}
        DEFINES ${ARG_DEFINES}
        DEPENDS ${ARG_DEPENDS} ${CYNTC_SLANG_SOURCES} ${CYNTC_CYNNL_SLANG_DEPS}
    )
endfunction()

# Compiles every program of a programs.inc file:
#   <SPV_DIR>/<name>.spv         the SPIR-V (always built)
#   <HEADER_DIR>/<name>_spv.hpp  the embedded copy (cyntc::shaders::get<Name>Spv())
#   <HEADER_DIR>/<TABLE>         table {name, words} of the list, for an embedded lookup by name
# Sets in the caller's scope: <PREFIX>_SPV_FILES, <PREFIX>_HEADERS, <PREFIX>_NAMES.
function(cyntc_compile_program_list)
    cmake_parse_arguments(PARSE_ARGV 0 ARG "" "LIST;SPV_DIR;HEADER_DIR;TABLE;TABLE_NAMESPACE;PREFIX" "")
    file(MAKE_DIRECTORY "${ARG_SPV_DIR}" "${ARG_HEADER_DIR}")
    # Editing the list re-runs the configuration.
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${ARG_LIST}")
    file(STRINGS "${ARG_LIST}" _lines REGEX "^CYNTC_PROGRAM[(]")
    set(_spv "")
    set(_hdr "")
    set(_names "")
    set(_includes "")
    set(_entries "")
    foreach(_line IN LISTS _lines)
        if(NOT _line MATCHES "^CYNTC_PROGRAM[(]([a-z0-9_]+), \"([^\"]+)\", \"([^\"]+)\", \"([^\"]+)\", \"([^\"]*)\", \"([^\"]*)\"[)]$")
            message(FATAL_ERROR "CyNTC: malformed line in ${ARG_LIST}: ${_line}")
        endif()
        set(_name "${CMAKE_MATCH_1}")
        set(_src "${CMAKE_MATCH_2}")
        set(_entry "${CMAKE_MATCH_3}")
        set(_profile "${CMAKE_MATCH_4}")
        separate_arguments(_caps UNIX_COMMAND "${CMAKE_MATCH_5}")
        separate_arguments(_defs UNIX_COMMAND "${CMAKE_MATCH_6}")
        set(_extra "")
        if(_caps)
            list(APPEND _extra CAPABILITIES ${_caps})
        endif()
        if(_defs)
            list(APPEND _extra DEFINES ${_defs})
        endif()
        cyntc_add_slang_shader(
            NAME ${_name}
            SOURCE "${PROJECT_SOURCE_DIR}/shaders/${_src}"
            ENTRY ${_entry}
            STAGE compute
            PROFILE ${_profile}
            ${_extra}
            OUTPUT_DIR "${ARG_SPV_DIR}"
            OUTPUT_HEADER "${ARG_HEADER_DIR}/${_name}_spv.hpp"
        )
        list(APPEND _spv "${ARG_SPV_DIR}/${_name}.spv")
        list(APPEND _hdr "${ARG_HEADER_DIR}/${_name}_spv.hpp")
        list(APPEND _names ${_name})
        # snake_case -> PascalCase (the symbol cynnl_add_slang_shader gives the embedded array)
        string(REPLACE "_" ";" _parts "${_name}")
        set(_sym "")
        foreach(_p IN LISTS _parts)
            string(SUBSTRING "${_p}" 0 1 _first)
            string(SUBSTRING "${_p}" 1 -1 _rest)
            string(TOUPPER "${_first}" _first)
            string(APPEND _sym "${_first}${_rest}")
        endforeach()
        string(APPEND _includes "#include \"${_name}_spv.hpp\"\n")
        string(APPEND _entries "    {\"${_name}\", ::cyntc::shaders::get${_sym}Spv()},\n")
    endforeach()
    if(ARG_TABLE)
        file(CONFIGURE OUTPUT "${ARG_HEADER_DIR}/${ARG_TABLE}" CONTENT
"// Generated by cmake/SlangShaders.cmake from ${ARG_LIST} -- DO NOT EDIT
#pragma once
#include <cstdint>
#include <span>
${_includes}
namespace ${ARG_TABLE_NAMESPACE} {
struct BuiltinSpirv { const char* name; std::span<const std::uint32_t> words; };
inline constexpr BuiltinSpirv kBuiltinSpirv[] = {
${_entries}};
} // namespace ${ARG_TABLE_NAMESPACE}
" @ONLY)
    endif()
    set(${ARG_PREFIX}_SPV_FILES "${_spv}" PARENT_SCOPE)
    set(${ARG_PREFIX}_HEADERS "${_hdr}" PARENT_SCOPE)
    set(${ARG_PREFIX}_NAMES "${_names}" PARENT_SCOPE)
endfunction()
