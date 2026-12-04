cmake_minimum_required(VERSION 3.24)
project(CyNTC VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(CYNTC_ENABLE_VULKAN "Enable Vulkan 1.3 GPU runtime and GPU encoder backend" ON)
option(CYNTC_FETCH_SLANG "Automatically fetch official prebuilt slangc if not found" ON)
option(CYNTC_BUILD_CLI "Build cyntc-encode CLI tool" ON)
option(CYNTC_BUILD_TESTS "Build CPU and Vulkan test suites" ON)
option(CYNTC_BUILD_BENCH "Build Vulkan benchmark suite" ON)

set(CYNTC_SLANGC_PATH "" CACHE FILEPATH "Optional explicit path to slangc executable")

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

include(ImportCyNNL)
include(Dependencies)
if(CYNTC_ENABLE_VULKAN)
    include(SlangShaders)
endif()

# Common compiler warnings
add_library(cyntc_warnings INTERFACE)
if(MSVC)
    target_compile_options(cyntc_warnings INTERFACE /W4 /permissive- /Zc:__cplusplus /MP /wd4324 /wd4100 /wd4201)
    target_compile_definitions(cyntc_warnings INTERFACE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
else()
    target_compile_options(cyntc_warnings INTERFACE -Wall -Wextra -Wpedantic -Wno-unused-parameter)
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
    PRIVATE
        cyntc_warnings
)

# =============================================================================
# 2. Compiled Slang SPIR-V shaders (when Vulkan is enabled)
# =============================================================================
if(CYNTC_ENABLE_VULKAN)
    set(CYNTC_SHADER_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated_shaders")
    file(MAKE_DIRECTORY "${CYNTC_SHADER_GEN_DIR}")

    set(CYNTC_COMMON_SLANG_DEPS
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/common/cyntc_types.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/common/cyntc_grid.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/encoders/cyntc_bcn.slang"
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders/encoders/cyntc_astc.slang"
    )

    cyntc_add_slang_shader(
        NAME mode_a_fp16
        SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/runtime/cyntc_sample.slang"
        ENTRY mainModeAFp16
        STAGE compute
        PROFILE spirv_1_5
        OUTPUT_DIR "${CYNTC_SHADER_GEN_DIR}"
        DEPENDS ${CYNTC_COMMON_SLANG_DEPS}
    )

    cyntc_add_slang_shader(
        NAME mode_a_dp4a
        SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/runtime/cyntc_sample.slang"
        ENTRY mainModeADp4a
        STAGE compute
        PROFILE spirv_1_5
        OUTPUT_DIR "${CYNTC_SHADER_GEN_DIR}"
        DEPENDS ${CYNTC_COMMON_SLANG_DEPS}
    )

    cyntc_add_slang_shader(
        NAME mode_a_coopvec
        SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/runtime/cyntc_sample_coopvec.slang"
        ENTRY mainModeACoopVec
        STAGE compute
        PROFILE spirv_1_6
        CAPABILITIES spvCooperativeVectorNV
        OUTPUT_DIR "${CYNTC_SHADER_GEN_DIR}"
        DEPENDS ${CYNTC_COMMON_SLANG_DEPS}
    )

    cyntc_add_slang_shader(
        NAME tile_bcn_fp16
        SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/runtime/cyntc_tile_decode_encode.slang"
        ENTRY mainTileBcnFp16
        STAGE compute
        PROFILE spirv_1_5
        OUTPUT_DIR "${CYNTC_SHADER_GEN_DIR}"
        DEPENDS ${CYNTC_COMMON_SLANG_DEPS}
    )

    cyntc_add_slang_shader(
        NAME tile_bcn_dp4a
        SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/runtime/cyntc_tile_decode_encode.slang"
        ENTRY mainTileBcnDp4a
        STAGE compute
        PROFILE spirv_1_5
        OUTPUT_DIR "${CYNTC_SHADER_GEN_DIR}"
        DEPENDS ${CYNTC_COMMON_SLANG_DEPS}
    )

    cyntc_add_slang_shader(
        NAME tile_bcn_coopmat
        SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/runtime/cyntc_tile_coopmat.slang"
        ENTRY mainTileBcnCoopMat
        STAGE compute
        PROFILE spirv_1_6
        CAPABILITIES spvCooperativeMatrixKHR
        OUTPUT_DIR "${CYNTC_SHADER_GEN_DIR}"
        DEPENDS ${CYNTC_COMMON_SLANG_DEPS}
    )

    cyntc_add_slang_shader(
        NAME tile_astc6x6_fp16
        SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/runtime/cyntc_tile_decode_encode.slang"
        ENTRY mainTileAstc6x6Fp16
        STAGE compute
        PROFILE spirv_1_5
        OUTPUT_DIR "${CYNTC_SHADER_GEN_DIR}"
        DEPENDS ${CYNTC_COMMON_SLANG_DEPS}
    )

    cyntc_add_slang_shader(
        NAME tile_astc6x6_dp4a
        SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/runtime/cyntc_tile_decode_encode.slang"
        ENTRY mainTileAstc6x6Dp4a
        STAGE compute
        PROFILE spirv_1_5
        OUTPUT_DIR "${CYNTC_SHADER_GEN_DIR}"
        DEPENDS ${CYNTC_COMMON_SLANG_DEPS}
    )

    cyntc_add_slang_shader(
        NAME tile_astc6x6_coopmat
        SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/runtime/cyntc_tile_coopmat.slang"
        ENTRY mainTileAstc6x6CoopMat
        STAGE compute
        PROFILE spirv_1_6
        CAPABILITIES spvCooperativeMatrixKHR
        OUTPUT_DIR "${CYNTC_SHADER_GEN_DIR}"
        DEPENDS ${CYNTC_COMMON_SLANG_DEPS}
    )

    cyntc_add_slang_shader(
        NAME bc7_hints
        SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/train/cyntc_bc7_hints.slang"
        ENTRY mainBc7Hints
        STAGE compute
        PROFILE spirv_1_5
        OUTPUT_DIR "${CYNTC_SHADER_GEN_DIR}"
        DEPENDS ${CYNTC_COMMON_SLANG_DEPS}
    )

    cyntc_add_slang_shader(
        NAME hw_sample_verify
        SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/runtime/cyntc_hw_sample_verify.slang"
        ENTRY mainHwSampleVerify
        STAGE compute
        PROFILE spirv_1_5
        OUTPUT_DIR "${CYNTC_SHADER_GEN_DIR}"
        DEPENDS ${CYNTC_COMMON_SLANG_DEPS}
    )

    cyntc_add_slang_shader(
        NAME train_step
        SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/train/cyntc_train_step.slang"
        ENTRY mainTrainStep
        STAGE compute
        PROFILE spirv_1_5
        OUTPUT_DIR "${CYNTC_SHADER_GEN_DIR}"
        DEPENDS ${CYNTC_COMMON_SLANG_DEPS}
    )

    cyntc_add_slang_shader(
        NAME train_step_atomicf32
        SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/train/cyntc_train_step.slang"
        ENTRY mainTrainStep
        STAGE compute
        PROFILE spirv_1_6
        CAPABILITIES spvAtomicFloat32AddEXT
        DEFINES CYNTC_USE_HW_FLOAT_ATOMIC=1
        OUTPUT_DIR "${CYNTC_SHADER_GEN_DIR}"
        DEPENDS ${CYNTC_COMMON_SLANG_DEPS}
    )

    # GPU optimizer built on CyNNL's public cynnl_optim module (cynnlAdamStep)
    foreach(_optim_entry check adam finalize)
        string(SUBSTRING "${_optim_entry}" 0 1 _first)
        string(SUBSTRING "${_optim_entry}" 1 -1 _rest)
        string(TOUPPER "${_first}" _first)
        cyntc_add_slang_shader(
            NAME train_optim_${_optim_entry}
            SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/shaders/train/cyntc_optim.slang"
            ENTRY mainOptim${_first}${_rest}
            STAGE compute
            PROFILE spirv_1_5
            OUTPUT_DIR "${CYNTC_SHADER_GEN_DIR}"
            DEPENDS ${CYNTC_COMMON_SLANG_DEPS}
        )
    endforeach()

    add_custom_target(cyntc_shaders_build DEPENDS
        "${CYNTC_SHADER_GEN_DIR}/mode_a_fp16_spv.hpp"
        "${CYNTC_SHADER_GEN_DIR}/mode_a_dp4a_spv.hpp"
        "${CYNTC_SHADER_GEN_DIR}/mode_a_coopvec_spv.hpp"
        "${CYNTC_SHADER_GEN_DIR}/tile_bcn_fp16_spv.hpp"
        "${CYNTC_SHADER_GEN_DIR}/tile_bcn_dp4a_spv.hpp"
        "${CYNTC_SHADER_GEN_DIR}/tile_bcn_coopmat_spv.hpp"
        "${CYNTC_SHADER_GEN_DIR}/tile_astc6x6_fp16_spv.hpp"
        "${CYNTC_SHADER_GEN_DIR}/tile_astc6x6_dp4a_spv.hpp"
        "${CYNTC_SHADER_GEN_DIR}/tile_astc6x6_coopmat_spv.hpp"
        "${CYNTC_SHADER_GEN_DIR}/bc7_hints_spv.hpp"
        "${CYNTC_SHADER_GEN_DIR}/hw_sample_verify_spv.hpp"
        "${CYNTC_SHADER_GEN_DIR}/train_step_spv.hpp"
        "${CYNTC_SHADER_GEN_DIR}/train_step_atomicf32_spv.hpp"
        "${CYNTC_SHADER_GEN_DIR}/train_optim_check_spv.hpp"
        "${CYNTC_SHADER_GEN_DIR}/train_optim_adam_spv.hpp"
        "${CYNTC_SHADER_GEN_DIR}/train_optim_finalize_spv.hpp"
    )

    add_library(cyntc_shaders INTERFACE)
    add_dependencies(cyntc_shaders cyntc_shaders_build)
    target_include_directories(cyntc_shaders INTERFACE "${CYNTC_SHADER_GEN_DIR}")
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
        PRIVATE
            cyntc_shaders
            cyntc_warnings
    )
    target_compile_definitions(cyntc_runtime PUBLIC CYNTC_HAS_VULKAN=1)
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
        nlohmann_json::nlohmann_json
    PRIVATE
        cyntc_stb
        cyntc_tinyexr
        cyntc_warnings
)
if(UNIX AND NOT APPLE)
    target_link_libraries(cyntc_encode PUBLIC pthread)
endif()
if(CYNTC_ENABLE_VULKAN)
    target_link_libraries(cyntc_encode
        PRIVATE
            cynnl::vk
            cyntc_shaders
    )
    target_compile_definitions(cyntc_encode PUBLIC CYNTC_HAS_VULKAN=1)
else()
    target_compile_definitions(cyntc_encode PUBLIC CYNTC_HAS_VULKAN=0)
endif()

# =============================================================================
# 5. cyntc-encode CLI
# =============================================================================
if(CYNTC_BUILD_CLI)
    add_executable(cyntc-encode src/cli/main.cpp)
    target_link_libraries(cyntc-encode PRIVATE cyntc_encode cyntc_warnings)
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
        tests/cpu/test_bcn_astc_ref.cpp
        tests/cpu/test_malformed.cpp
    )
    target_link_libraries(cyntc-tests-cpu PRIVATE cyntc_encode doctest::doctest cyntc_warnings)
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
        )
        target_link_libraries(cyntc-tests-vulkan
            PRIVATE
                cyntc_runtime
                cyntc_encode
                cyntc_shaders
                cynnl::volk
                doctest::doctest
                cyntc_warnings
        )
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
            cyntc_warnings
    )
endif()
