#pragma once

#include <cyntc/core/format.hpp>

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace cyntc {

struct FloatImage {
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t channels = 0;
    std::vector<float> pixels; // Interleaved [y * width + x][c]
};

// Load PNG (8 or 16 bit), TGA, JPG, HDR (via stb_image) or EXR (via tinyexr) into interleaved float32
// [0..1] (or linear HDR). Paths are opened as std::filesystem::path, so non-ASCII names work on Windows.
// Fewer channels than the file has are its first ones (R, then R and G), never a luminance. More: a grey
// file repeats its grey in the colour channels, and a missing alpha is 1.
bool loadImageFile(
    const std::filesystem::path& path,
    uint32_t desired_channels,
    FloatImage& out_img,
    std::string& out_error);

// Same, with the channels of the file named one by one: swizzle has desired_channels letters among r, g, b,
// a ("rg", "ga", "b"...). Empty: the first channels, as above.
bool loadImageFile(
    const std::filesystem::path& path,
    uint32_t desired_channels,
    std::string_view swizzle,
    FloatImage& out_img,
    std::string& out_error);

// channel_count letters (1..4) among r, g, b, a.
bool isValidSwizzle(std::string_view swizzle, uint32_t channel_count) noexcept;

// Save float image [0..1] as 8-bit PNG (for visual debugging/validation)
bool saveImagePng(
    const std::filesystem::path& path,
    const FloatImage& img,
    std::string& out_error);

// Number of levels generateMipChain produces: halves until both sides are <= 4, capped by max_mips
// (0 = full chain) and kMaxMips.
uint32_t mipChainLength(uint32_t width, uint32_t height, uint32_t max_mips) noexcept;

// One box-filtered level of half the size: 2 texels per axis, 3 weighted ones when the size is odd
// (the whole image counts, and nothing shifts). Filtered according to the texture's colour space:
//  * SRGB: colour channels (all but a 4th alpha channel) are averaged in linear light;
//  * NormalXY: channels 0/1 (unit normal X/Y in [0,1]) are averaged as 3D normals and renormalized;
//  * Linear / HDR_Log (linear HDR input): plain average.
FloatImage downsampleMip(const FloatImage& prev, ColorSpace color_space);

// 2x box-filtered mip chain down to <= 4x4 or max_mips levels.
std::vector<FloatImage> generateMipChain(const FloatImage& base, uint32_t max_mips, ColorSpace color_space);
std::vector<FloatImage> generateMipChain(const FloatImage& base, uint32_t max_mips); // ColorSpace::Linear

} // namespace cyntc
