#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace cyntc {

struct FloatImage {
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t channels = 0;
    std::vector<float> pixels; // Interleaved [y * width + x][c]
};

// Load PNG, TGA, HDR (via stb_image) or EXR (via tinyexr) into interleaved float32 [0..1] (or HDR)
bool loadImageFile(
    const std::filesystem::path& path,
    uint32_t desired_channels,
    FloatImage& out_img,
    std::string& out_error);

// Save float image [0..1] as 8-bit PNG (for visual debugging/validation)
bool saveImagePng(
    const std::filesystem::path& path,
    const FloatImage& img,
    std::string& out_error);

// Generate 2x box-filtered mip chain down to min(4x4) or max_mips
std::vector<FloatImage> generateMipChain(const FloatImage& base, uint32_t max_mips);

} // namespace cyntc
