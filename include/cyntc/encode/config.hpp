#pragma once

#include <cyntc/core/format.hpp>

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace cyntc {

enum class EncodeBackend : uint8_t {
    Auto = 0, // Prefer GPU Vulkan if available, fallback to CPU
    Gpu  = 1, // Force Vulkan Compute + Slang backend
    Cpu  = 2, // Force pure C++20 multithreaded CPU backend
};

enum class QualityPreset : uint8_t {
    Fast         = 0, // Quick preview / CI tests
    Balanced     = 1, // Default production trade-off
    High         = 2, // Maximum PSNR / longer training
    Compact      = 3, // GameBalanced: 37-40 dB at 5x-10x ratio vs BC7/ASTC 4x4 on 2K/4K + lossless disk compression
};

struct InputTextureSpec {
    std::string name = "texture0";
    std::filesystem::path file_path; // Optional if passing raw float pixels in memory
    uint32_t channel_count = 4;      // 1..4 channels extracted from source image: its first ones, or `swizzle`
    ColorSpace color_space = ColorSpace::SRGB;
    DesktopFormat desktop_format = DesktopFormat::BC7;
    ArmFormat arm_format = ArmFormat::ASTC_4x4;
    float loss_weight = 1.0f;
    // Channels of the file at file_path to keep, channel_count letters among r, g, b, a ("rg", "b", "ga"...).
    // Empty: the first ones. Not used for pixels passed in memory.
    std::string swizzle{};
};

struct EncodeConfig {
    EncodeBackend backend = EncodeBackend::Auto;
    QualityPreset preset = QualityPreset::Balanced;
    MlpProfile profile = MlpProfile::Tiny32; // Auto-upgraded to Standard64 if channels > 4 unless custom
    LatentFormat latent_format = LatentFormat::Int8Snorm;
    WeightFormat weight_format = WeightFormat::Int8PerRow;
    ActivationType activation = ActivationType::HardSwish;

    uint32_t grid0_channels = 8;      // Must be multiple of 4 (4, 8, 12, 16)
    uint32_t grid1_channels = 8;      // Must be multiple of 4 (4, 8, 12, 16)
    uint32_t grid0_scale_log2 = 2;    // 2 => 1/4 res, 1 => 1/2 res
    uint32_t grid1_scale_log2 = 4;    // 4 => 1/16 res, 3 => 1/8 res
    uint32_t pos_encoding_dims = 16;  // 8 or 16
    uint32_t mlp_id = 0;

    // The texture is made to repeat along this axis (a floor, a wall): its opposite edges are trained as
    // neighbours and no seam shows. Leave false for a texture that is not tiled.
    bool wrap_x = false;
    bool wrap_y = false;

    bool generate_mipmaps = true;
    uint32_t max_mips = 1;            // 1 = mip 0 only; 0 = full mip chain down to 4x4
    bool generate_bc7_hints = false;  // Optional BCH7 chunk (1 byte/4x4 block) to accelerate GPU BC7 encoding
    bool compress_chunks = false;     // Optional clean-room MIT LZ77 lossless disk compression (auto-on in Compact preset)

    uint32_t num_steps = 0;           // 0 = derived from preset
    uint32_t batch_size = 0;          // 0 = derived from backend & preset
    float lr_latent = 0.015f;
    float lr_mlp = 0.005f;
    float qat_start_fraction = 0.75f; // Last 25% of steps run with STE QAT
    uint32_t seed = 1337u;
    uint32_t cpu_threads = 0;         // 0 = CyNNL's thread count (cynnl::threadCount(), the host executor's)
    bool verbose = false;

    std::vector<InputTextureSpec> textures;
};

// Apply preset defaults (steps, batch size, profile auto-selection) without overwriting explicit fields
void resolveEncodeConfigDefaults(EncodeConfig& cfg, uint32_t total_channels);

// Load/save EncodeConfig from/to JSON file
bool loadEncodeConfigJson(const std::filesystem::path& path, EncodeConfig& out_cfg, std::string& out_error);
std::string toJsonString(const EncodeConfig& cfg);

// String -> enum parsers shared by the JSON loader and the CLI (nullopt for an unknown value).
std::optional<EncodeBackend> parseEncodeBackend(std::string_view s);
std::optional<QualityPreset> parseQualityPreset(std::string_view s);
std::optional<MlpProfile> parseMlpProfile(std::string_view s);
std::optional<LatentFormat> parseLatentFormat(std::string_view s);
std::optional<WeightFormat> parseWeightFormat(std::string_view s);
std::optional<ActivationType> parseActivation(std::string_view s);
std::optional<ColorSpace> parseColorSpace(std::string_view s);
std::optional<DesktopFormat> parseDesktopFormat(std::string_view s);
std::optional<ArmFormat> parseArmFormat(std::string_view s);

std::string_view toString(EncodeBackend b) noexcept;
std::string_view toString(QualityPreset p) noexcept;

} // namespace cyntc
