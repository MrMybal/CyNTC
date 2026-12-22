#pragma once

#include <cyntc/core/bc7_hints.hpp>
#include <cyntc/core/container.hpp>
#include <cyntc/encode/config.hpp>
#include <cyntc/encode/encoder.hpp>
#include <cyntc/encode/image_io.hpp>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace cyntc::detail {

struct TrainerMipData {
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t target_float_offset = 0; // index into flat target_pixels
    uint32_t g0_width = 0;
    uint32_t g0_height = 0;
    uint32_t g0_float_offset = 0;     // index into flat latent_params
    uint32_t g1_width = 0;
    uint32_t g1_height = 0;
    uint32_t g1_float_offset = 0;
};

struct TrainerLayerDesc {
    uint32_t w_offset = 0; // float offset into mlp_params
    uint32_t b_offset = 0; // float offset into mlp_params
    uint32_t in_dim = 0;
    uint32_t out_dim = 0;
};

struct PreparedTrainingData {
    EncodeConfig config{};
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t num_channels = 0;
    uint32_t num_mips = 0;
    uint32_t num_layers = 0;
    std::array<uint32_t, 5> layer_dims{};

    std::vector<CntcTextureDesc> texture_descs;
    std::vector<float> channel_weights;
    std::vector<TrainerMipData> mips;
    std::vector<TrainerLayerDesc> layers;

    std::vector<float> target_pixels; // Normalized network target [0..1] for all mips concatenated
    uint32_t grid_flags = 0; // GridFlags of the asset being trained (finalizePreparedData)
    uint32_t total_latent_floats = 0;
    uint32_t total_mlp_floats = 0;
    bool is_cluster_mode = false; // Uniform sampling across entries + lod_norm = 0.0 for shared-MLP cluster training
};

struct TrainedParams {
    bool ok = false;
    std::string error;
    std::string device_name;
    double final_loss = 0.0;
    std::vector<float> latent_params;
    std::vector<float> mlp_params;
};

// Initialize latent and MLP master weights deterministically (same init for CPU & GPU!)
void initializeMasterParams(
    const PreparedTrainingData& prep,
    std::vector<float>& latent_params,
    std::vector<float>& mlp_params);

// Export trained FP32 master params into quantized .cntc CntcAsset
void packTrainedAsset(
    const PreparedTrainingData& prep,
    const TrainedParams& trained,
    CntcAsset& out_asset);

// Range checks of a resolved EncodeConfig (run before any buffer is sized from it).
bool validateEncodeConfig(const EncodeConfig& cfg, std::string& err);

// Validates one material's textures, fills its texture descriptors (per-channel normalization) and
// appends its colour-space aware, normalized mip levels to prep.mips / prep.target_pixels.
// prep.num_channels and prep.channel_weights must already be sized for the pack.
bool appendMaterial(const EncodeConfig& cfg, const std::vector<FloatImage>& textures, uint32_t max_mips,
                    PreparedTrainingData& prep, std::vector<CntcTextureDesc>& out_descs, std::string& err);

// Latent grid layout (with overflow checks) and MLP layer layout for every entry of prep.mips.
bool finalizePreparedData(PreparedTrainingData& prep, std::string& err);

// CPU BC7 hints for prep.mips[mip_begin, mip_end) (entries numbered from 0).
void appendBc7HintsCpu(const PreparedTrainingData& prep, const std::vector<CntcTextureDesc>& descs,
                       uint32_t mip_begin, uint32_t mip_end, Bc7HintsTable& table);

// Resolves EncodeBackend::Auto and checks a requested GPU backend is usable.
bool chooseBackend(EncodeConfig& cfg, std::string& err);

// Trains on prep.config.backend (Gpu or Cpu).
TrainedParams trainPrepared(const PreparedTrainingData& prep);

// Report helpers shared by the single-asset and cluster encoders.
void fillSizeReport(EncodeReport& r, const CntcAsset& asset, size_t bytes);
void fillQualityReport(EncodeReport& r, const CntcAsset& asset, const float* normalized_reference);

// CPU C++20 multithreaded trainer
TrainedParams trainOnCpu(const PreparedTrainingData& prep);

#if CYNTC_HAS_VULKAN
// GPU Vulkan 1.3 + Slang autodiff trainer
TrainedParams trainOnGpuVulkan(const PreparedTrainingData& prep);
bool probeGpuVulkanDevice(std::string* out_device_name);
bool computeBc7HintsGpuVulkan(const PreparedTrainingData& prep, cyntc::Bc7HintsTable& out_table);
#endif

} // namespace cyntc::detail
