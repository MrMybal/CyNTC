#pragma once

#include <cyntc/core/container.hpp>

#include <array>
#include <cstdint>
#include <vector>

namespace cyntc {

enum class CpuDecodePrecision : uint8_t {
    Float32 = 0, // Dequantized float32 reference
    Float16 = 1, // Matches GPU FP16 backend (half weights & activations)
    Int8Dp4a = 2 // Matches GPU DP4a backend (exact int8 quantized dot products)
};

// Compute deterministic positional encoding features matching shaders/common/cyntc_grid.slang
void computePositionalEncoding(
    float fx, float fy, float lod_norm, uint32_t pos_dims, float* out_pos) noexcept;

// Sample latent grids G0 and G1 at mip level (pixel center uv in [0, 1))
void sampleLatentGrids(
    const CntcAsset& asset,
    uint32_t mip,
    float u,
    float v,
    float* out_input_vec) noexcept;

// Evaluate a single pixel through the NTC pipeline. With apply_denorm = false it returns the raw
// [0..1]-normalized network channels; with apply_denorm = true it applies each texture's
// channel_scale/channel_bias and, for HDR_Log textures, logToHdr() (linear HDR, like Modes A/B/C).
// The asset must have passed validateAsset() (deserializeAsset() and the encoders guarantee it).
void decodePixelCpu(
    const CntcAsset& asset,
    uint32_t mip,
    float u,
    float v,
    float* out_channels, // size >= asset.header.num_channels
    CpuDecodePrecision precision = CpuDecodePrecision::Float32,
    bool apply_denorm = true) noexcept;

// Decode an entire mip level into planar/interleaved float buffer [y * w + x][num_channels]
std::vector<float> decodeMipCpu(
    const CntcAsset& asset,
    uint32_t mip,
    CpuDecodePrecision precision = CpuDecodePrecision::Float32,
    bool apply_denorm = true);

// Color space transforms (shared by encoder and decoder)
float srgbToLinear(float c) noexcept;
float linearToSrgb(float c) noexcept;
float hdrToLog(float v) noexcept;
float logToHdr(float v) noexcept;

} // namespace cyntc
