# CyNTC Slang shaders are compiled with CyNNL's cynnl_add_slang_shader():
#   - slangc is resolved once by CyNNL (CYNNL_SLANGC_PATH, system slangc, or the pinned prebuilt
#     release downloaded with a SHA256 check), so CyNNL and CyNTC use the same compiler;
#   - CyNNL's public modules (`import cynnl;`) are on the include path and tracked as dependencies;
#   - with Ninja / Makefiles a slangc depfile tracks every imported CyNTC module.

if(NOT COMMAND cynnl_add_slang_shader)
    message(FATAL_ERROR "CyNTC: cynnl_add_slang_shader() is not available; CyNNL >= 0.3 with Vulkan is required.")
endif()

cynnl_get_public_slang_deps(CYNTC_CYNNL_SLANG_DEPS)

# Thin wrapper keeping CyNTC's historical NAME -> <name>_spv.hpp / cyntc::shaders::get<Name>Spv() contract.
function(cyntc_add_slang_shader)
    cmake_parse_arguments(PARSE_ARGV 0 ARG "" "NAME;SOURCE;ENTRY;STAGE;PROFILE;OUTPUT_DIR" "CAPABILITIES;DEFINES;DEPENDS")
    cynnl_add_slang_shader(
        NAME "${ARG_NAME}"
        SOURCE "${ARG_SOURCE}"
        ENTRY "${ARG_ENTRY}"
        STAGE "${ARG_STAGE}"
        PROFILE "${ARG_PROFILE}"
        OUTPUT_DIR "${ARG_OUTPUT_DIR}"
        NAMESPACE cyntc::shaders
        INCLUDE_DIRS
            "${PROJECT_SOURCE_DIR}/shaders"
            "${PROJECT_SOURCE_DIR}/shaders/common"
            "${PROJECT_SOURCE_DIR}/shaders/encoders"
        CAPABILITIES ${ARG_CAPABILITIES}
        DEFINES ${ARG_DEFINES}
        DEPENDS ${ARG_DEPENDS} ${CYNTC_CYNNL_SLANG_DEPS}
    )
endfunction()
