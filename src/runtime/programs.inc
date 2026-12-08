// Every compute program the CyNTC runtime (cyntc_runtime) loads: the one list. CMakeLists.txt reads it
// to compile the SPIR-V at build time, and cyntc::runtime::spirvPrograms() (shader_source.hpp)
// exposes it at run time. docs/BuildManifest.md explains how a host compiles them itself.
//
// CYNTC_PROGRAM(name, source, entry point, profile, capabilities, defines)
//   name          SPIR-V file <name>.spv and the key of cynnl::vk::IShaderBinarySource::spirv()
//   source        file under shaders/
//   entry point   compute entry point (-entry, kept in the SPIR-V by -fvk-use-entrypoint-name)
//   profile       -profile
//   capabilities  -capability, space separated
//   defines       -D, space separated
// Every program: -target spirv -stage compute -fvk-use-entrypoint-name -emit-spirv-directly -O2
// -I shaders -I shaders/common -I shaders/encoders -I shaders/public -I <CyNNL>/shaders/public.
// Keep one entry per line (CMake parses this file).

CYNTC_PROGRAM(mode_a_fp16, "runtime/cyntc_sample.slang", "mainModeAFp16", "spirv_1_5", "", "")
CYNTC_PROGRAM(mode_a_dp4a, "runtime/cyntc_sample.slang", "mainModeADp4a", "spirv_1_6", "sm_6_4", "")
CYNTC_PROGRAM(mode_a_coopvec, "runtime/cyntc_sample_coopvec.slang", "mainModeACoopVec", "spirv_1_6", "spvCooperativeVectorNV", "")
CYNTC_PROGRAM(tile_bcn_fp16, "runtime/cyntc_tile_decode_encode.slang", "mainTileBcnFp16", "spirv_1_5", "", "")
CYNTC_PROGRAM(tile_bcn_dp4a, "runtime/cyntc_tile_decode_encode.slang", "mainTileBcnDp4a", "spirv_1_6", "sm_6_4", "")
CYNTC_PROGRAM(tile_bcn_coopmat, "runtime/cyntc_tile_coopmat.slang", "mainTileBcnCoopMat", "spirv_1_6", "spvCooperativeMatrixKHR", "")
CYNTC_PROGRAM(tile_astc6x6_fp16, "runtime/cyntc_tile_decode_encode.slang", "mainTileAstc6x6Fp16", "spirv_1_5", "", "")
CYNTC_PROGRAM(tile_astc6x6_dp4a, "runtime/cyntc_tile_decode_encode.slang", "mainTileAstc6x6Dp4a", "spirv_1_6", "sm_6_4", "")
CYNTC_PROGRAM(tile_astc6x6_coopmat, "runtime/cyntc_tile_coopmat.slang", "mainTileAstc6x6CoopMat", "spirv_1_6", "spvCooperativeMatrixKHR", "")
