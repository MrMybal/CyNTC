cmake_minimum_required(VERSION 3.24)
project(CyNTC VERSION 0.3.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(CYNTC_ENABLE_VULKAN "Enable the Vulkan GPU runtime and GPU encoder backend" ON)
option(CYNTC_FETCH_SLANG "Fetch CyNNL's pinned prebuilt slangc if none is found (CYNNL_SLANGC_PATH)" ON)
option(CYNTC_BUILD_CLI "Build cyntc-encode CLI tool" ON)
option(CYNTC_BUILD_TESTS "Build CPU and Vulkan test suites" ON)
option(CYNTC_BUILD_BENCH "Build Vulkan benchmark suite" ON)
option(CYNTC_BUILD_IMAGE_CODECS "Compile stb_image, stb_image_write and TinyEXR (OFF: the host provides them)" ON)

set(CYNTC_SLANGC_PATH "" CACHE FILEPATH "Optional explicit path to slangc executable")

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

include(CyngineBuild)
include(ImportCyNNL)
include(Dependencies)
if(CYNTC_ENABLE_VULKAN)
    include(SlangShaders)
endif()

# =============================================================================
# 1. libcyntc_core (100% C++20, zero Vulkan dependency)
# =============================================================================
add_library(cyntc_core STATIC
    src/core/format.cpp
    src/core/container.cpp
    src/core/decoder_cpu.cpp
    src/core/metrics.cpp
    src/core/bcn_astc_ref.cpp
    src/core/bc7_hints.cpp
)
add_library(CyNTC::core ALIAS cyntc_core)
target_include_directories(cyntc_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)
target_link_libraries(cyntc_core
    PUBLIC
        cynnl::core
)
cyntc_configure_target(cyntc_core)

# =============================================================================
# 2. Compiled Slang SPIR-V shaders (when Vulkan is enabled)
# =============================================================================
# The runtime programs (src/runtime/programs.inc) are always built as <name>.spv files in
# CYNTC_SPIRV_OUTPUT_DIR. CYNTC_EMBED_SPIRV=ON (default) also embeds them in cyntc_runtime;
# OFF builds cyntc_runtime without them and the host gives them at run time
# (RuntimeCreateInfo::shader_source, cyntc::runtime::ShaderLibrary::loadDirectory).
# The GPU encoder's programs (src/encode/gpu/programs.inc) are always embedded: it is a tool.
if(CYNTC_ENABLE_VULKAN)
    option(CYNTC_EMBED_SPIRV "Embed the SPIR-V of the runtime's compute programs in cyntc_runtime" ON)
    set(CYNTC_SPIRV_OUTPUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/spirv/CyNTC" CACHE PATH
        "Directory of the compiled SPIR-V programs of the runtime (<name>.spv)")
    set(CYNTC_SHADER_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated_shaders")

    cyntc_compile_program_list(
        LIST "${CMAKE_CURRENT_SOURCE_DIR}/src/runtime/programs.inc"
        SPV_DIR "${CYNTC_SPIRV_OUTPUT_DIR}"
        HEADER_DIR "${CYNTC_SHADER_GEN_DIR}/runtime"
        TABLE cyntc_runtime_builtin_spirv.hpp
        TABLE_NAMESPACE cyntc::runtime::detail
        PREFIX CYNTC_RUNTIME)
    cyntc_compile_program_list(
        LIST "${CMAKE_CURRENT_SOURCE_DIR}/src/encode/gpu/programs.inc"
        SPV_DIR "${CMAKE_CURRENT_BINARY_DIR}/spirv/CyNTC-encode"
        HEADER_DIR "${CYNTC_SHADER_GEN_DIR}/encode"
        PREFIX CYNTC_ENCODE)
    list(LENGTH CYNTC_RUNTIME_NAMES _cyntc_rt_count)
    message(STATUS "CyNTC: ${_cyntc_rt_count} runtime compute programs (embedded SPIR-V: ${CYNTC_EMBED_SPIRV}) in ${CYNTC_SPIRV_OUTPUT_DIR}")

    # Every runtime SPIR-V file, built even when nothing embeds it.
    add_custom_target(cyntc_spirv ALL DEPENDS ${CYNTC_RUNTIME_SPV_FILES})
    add_custom_target(cyntc_encode_shaders DEPENDS ${CYNTC_ENCODE_HEADERS})
    add_custom_target(cyntc_runtime_shader_headers DEPENDS ${CYNTC_RUNTIME_HEADERS})
endif()

# =============================================================================
# 3. libcyntc_runtime (Vulkan 1.3 engine-agnostic runtime)
# =============================================================================
if(CYNTC_ENABLE_VULKAN)
    add_library(cyntc_runtime STATIC
        src/runtime/runtime.cpp
        src/runtime/mode_a.cpp
        src/runtime/tile_decompressor.cpp
        src/runtime/svt_cache.cpp
        src/runtime/shader_source.cpp
    )
    add_library(CyNTC::runtime ALIAS cyntc_runtime)
    target_include_directories(cyntc_runtime
        PUBLIC
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
            $<INSTALL_INTERFACE:include>
    )
    target_link_libraries(cyntc_runtime
        PUBLIC
            cyntc_core
            cynnl::vk
    )
    add_dependencies(cyntc_runtime cyntc_spirv)
    if(CYNTC_EMBED_SPIRV)
        add_dependencies(cyntc_runtime cyntc_runtime_shader_headers)
        target_include_directories(cyntc_runtime PRIVATE "${CYNTC_SHADER_GEN_DIR}/runtime")
    endif()
    target_compile_definitions(cyntc_runtime
        PUBLIC CYNTC_HAS_VULKAN=1
        PRIVATE CYNTC_EMBEDDED_SPIRV=$<BOOL:${CYNTC_EMBED_SPIRV}>)
    cyntc_configure_target(cyntc_runtime)
endif()

# =============================================================================
# 4. libcyntc_encode (CPU multithreaded + optional Vulkan/Slang GPU backend)
# =============================================================================
set(CYNTC_ENCODE_SOURCES
    src/encode/common/config.cpp
    src/encode/common/image_io.cpp
    src/encode/common/encoder.cpp
    src/encode/common/cluster_encoder.cpp
    src/encode/cpu/cpu_trainer.cpp
)
if(CYNTC_ENABLE_VULKAN)
    list(APPEND CYNTC_ENCODE_SOURCES
        src/encode/gpu/gpu_device.cpp
        src/encode/gpu/gpu_trainer.cpp
        src/encode/gpu/gpu_bc7_hints.cpp
    )
endif()

# Implementation units of the header-only image codecs (stb_image, stb_image_write, tinyexr):
# third-party code, compiled without CyNTC's warning flags.
# CYNTC_BUILD_IMAGE_CODECS=OFF: the host program already defines them. It links its own, for instance
# with target_link_libraries(cyntc_image_codecs INTERFACE <its library>) after adding this folder.
if(CYNTC_BUILD_IMAGE_CODECS)
    add_library(cyntc_image_codecs STATIC src/encode/common/image_codecs.cpp)
    target_link_libraries(cyntc_image_codecs PUBLIC cyntc_stb cyntc_tinyexr)
    cyntc_configure_third_party_target(cyntc_image_codecs)
else()
    add_library(cyntc_image_codecs INTERFACE)
    target_link_libraries(cyntc_image_codecs INTERFACE cyntc_stb cyntc_tinyexr)
endif()

add_library(cyntc_encode STATIC ${CYNTC_ENCODE_SOURCES})
add_library(CyNTC::encode ALIAS cyntc_encode)
target_include_directories(cyntc_encode
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src/encode"
)
target_link_libraries(cyntc_encode
    PUBLIC
        cyntc_core
    PRIVATE
        nlohmann_json::nlohmann_json
        cyntc_image_codecs
)
if(CYNTC_ENABLE_VULKAN)
    add_dependencies(cyntc_encode cyntc_encode_shaders)
    target_include_directories(cyntc_encode PRIVATE "${CYNTC_SHADER_GEN_DIR}/encode")
    target_link_libraries(cyntc_encode PRIVATE cynnl::vk)
    target_compile_definitions(cyntc_encode PUBLIC CYNTC_HAS_VULKAN=1)
else()
    target_compile_definitions(cyntc_encode PUBLIC CYNTC_HAS_VULKAN=0)
endif()
cyntc_configure_target(cyntc_encode)

# =============================================================================
# 5. cyntc-encode CLI
# =============================================================================
if(CYNTC_BUILD_CLI)
    add_executable(cyntc-encode src/cli/main.cpp)
    target_link_libraries(cyntc-encode PRIVATE cyntc_encode)
    cyntc_configure_target(cyntc-encode)
endif()

# =============================================================================
# 6. Tests (CPU headless CI + Vulkan GPU / Lavapipe)
# =============================================================================
if(CYNTC_BUILD_TESTS)
    enable_testing()

    add_executable(cyntc-tests-cpu
        tests/cpu/test_main.cpp
        tests/cpu/test_container.cpp
        tests/cpu/test_encoder_cpu.cpp
        tests/cpu/test_grid_sampling.cpp
        tests/cpu/test_image_io.cpp
        tests/cpu/test_bcn_astc_ref.cpp
        tests/cpu/test_malformed.cpp
    )
    target_link_libraries(cyntc-tests-cpu PRIVATE cyntc_encode doctest::doctest)
    cyntc_configure_target(cyntc-tests-cpu)
    add_test(NAME cyntc_tests_cpu COMMAND cyntc-tests-cpu)

    if(CYNTC_ENABLE_VULKAN)
        add_executable(cyntc-tests-vulkan
            tests/vulkan/test_main.cpp
            tests/vulkan/vk_test_context.cpp
            tests/vulkan/test_mode_a_parity.cpp
            tests/vulkan/test_gpu_encoder.cpp
            tests/vulkan/test_mode_bc_bcn.cpp
            tests/vulkan/test_phase3_astc_coop.cpp
            tests/vulkan/test_bc7_hints_gpu.cpp
            tests/vulkan/test_runtime_robustness.cpp
            tests/vulkan/test_record_forms.cpp
            tests/vulkan/test_inline_parity.cpp
            tests/vulkan/test_block_encoders.cpp
            tests/vulkan/test_wrap.cpp
        )
        # Test-only program (hardware sampling of the transcoded blocks).
        cyntc_add_slang_shader(
            NAME hw_sample_verify
            SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/tests/vulkan/shaders/cyntc_hw_sample_verify.slang"
            ENTRY mainHwSampleVerify
            STAGE compute
            PROFILE spirv_1_5
            OUTPUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/spirv/CyNTC-tests"
            OUTPUT_HEADER "${CYNTC_SHADER_GEN_DIR}/tests/hw_sample_verify_spv.hpp"
        )
        # The block encoders (shaders/encoders) on blocks given by the test.
        cyntc_add_slang_shader(
            NAME block_encode
            SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/tests/vulkan/shaders/cyntc_block_encode.slang"
            ENTRY mainBlockEncode
            STAGE compute
            PROFILE spirv_1_5
            OUTPUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/spirv/CyNTC-tests"
            OUTPUT_HEADER "${CYNTC_SHADER_GEN_DIR}/tests/block_encode_spv.hpp"
        )
        # Inline sampling from a host shader (shaders/public/cyntc_inline*.slang): parity with Mode A,
        # and stochastic filtering.
        set(_cyntc_inline_test_headers "")
        foreach(_e IN ITEMS Addresses Buffers)
            string(TOLOWER "${_e}" _l)
            cyntc_add_slang_shader(
                NAME inline_parity_${_l}
                SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/tests/vulkan/shaders/cyntc_inline_parity.slang"
                ENTRY mainInline${_e}
                STAGE compute
                PROFILE spirv_1_5
                OUTPUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/spirv/CyNTC-tests"
                OUTPUT_HEADER "${CYNTC_SHADER_GEN_DIR}/tests/inline_parity_${_l}_spv.hpp"
            )
            cyntc_add_slang_shader(
                NAME inline_parity_coopvec_${_l}
                SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/tests/vulkan/shaders/cyntc_inline_parity_coopvec.slang"
                ENTRY mainInlineCoopVec${_e}
                STAGE compute
                PROFILE spirv_1_6
                CAPABILITIES spvCooperativeVectorNV
                OUTPUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/spirv/CyNTC-tests"
                OUTPUT_HEADER "${CYNTC_SHADER_GEN_DIR}/tests/inline_parity_coopvec_${_l}_spv.hpp"
            )
            cyntc_add_slang_shader(
                NAME inline_stochastic_${_l}
                SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/tests/vulkan/shaders/cyntc_inline_stochastic.slang"
                ENTRY mainStochastic${_e}
                STAGE compute
                PROFILE spirv_1_5
                OUTPUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/spirv/CyNTC-tests"
                OUTPUT_HEADER "${CYNTC_SHADER_GEN_DIR}/tests/inline_stochastic_${_l}_spv.hpp"
            )
            cyntc_add_slang_shader(
                NAME inline_stochastic_coopvec_${_l}
                SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/tests/vulkan/shaders/cyntc_inline_stochastic.slang"
                ENTRY mainStochastic${_e}
                STAGE compute
                PROFILE spirv_1_6
                CAPABILITIES spvCooperativeVectorNV
                DEFINES CYNTC_TEST_COOPVEC=1
                OUTPUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/spirv/CyNTC-tests"
                OUTPUT_HEADER "${CYNTC_SHADER_GEN_DIR}/tests/inline_stochastic_coopvec_${_l}_spv.hpp"
            )
            foreach(_t IN ITEMS inline_parity inline_parity_coopvec inline_stochastic inline_stochastic_coopvec)
                list(APPEND _cyntc_inline_test_headers "${CYNTC_SHADER_GEN_DIR}/tests/${_t}_${_l}_spv.hpp")
            endforeach()
        endforeach()
        add_custom_target(cyntc_test_shaders DEPENDS "${CYNTC_SHADER_GEN_DIR}/tests/hw_sample_verify_spv.hpp"
            "${CYNTC_SHADER_GEN_DIR}/tests/block_encode_spv.hpp"
            ${_cyntc_inline_test_headers})
        add_dependencies(cyntc-tests-vulkan cyntc_test_shaders cyntc_spirv)
        target_include_directories(cyntc-tests-vulkan PRIVATE "${CYNTC_SHADER_GEN_DIR}/tests")
        target_link_libraries(cyntc-tests-vulkan
            PRIVATE
                cyntc_runtime
                cyntc_encode
                cynnl::volk
                doctest::doctest
        )
        # The runtime programs are also loaded from this folder (ShaderLibrary), and must be when
        # CYNTC_EMBED_SPIRV=OFF.
        target_compile_definitions(cyntc-tests-vulkan PRIVATE CYNTC_TEST_SPIRV_DIR="${CYNTC_SPIRV_OUTPUT_DIR}")
        cyntc_configure_target(cyntc-tests-vulkan)
        add_test(NAME cyntc_tests_vulkan COMMAND cyntc-tests-vulkan)
    endif()
endif()

# =============================================================================
# 7. Benchmarks (Vulkan Timestamp Queries)
# =============================================================================
if(CYNTC_BUILD_BENCH AND CYNTC_ENABLE_VULKAN)
    add_executable(cyntc-bench
        benchmarks/bench_main.cpp
        tests/vulkan/vk_test_context.cpp
    )
    target_include_directories(cyntc-bench PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests/vulkan")
    target_link_libraries(cyntc-bench
        PRIVATE
            cyntc_runtime
            cyntc_encode
            cynnl::volk
    )
    target_compile_definitions(cyntc-bench PRIVATE CYNTC_TEST_SPIRV_DIR="${CYNTC_SPIRV_OUTPUT_DIR}")
    cyntc_configure_target(cyntc-bench)
endif()
