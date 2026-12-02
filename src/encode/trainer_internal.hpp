#pragma once

#include <cyntc/core/bc7_hints.hpp>
#include <cyntc/core/container.hpp>
#include <cyntc/encode/config.hpp>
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
    std::array<float, kMaxLayers> layer_act_scales{};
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

// CPU C++20 multithreaded trainer
TrainedParams trainOnCpu(const PreparedTrainingData& prep);

#if CYNTC_HAS_VULKAN
// GPU Vulkan 1.3 + Slang autodiff trainer
TrainedParams trainOnGpuVulkan(const PreparedTrainingData& prep);
bool probeGpuVulkanDevice(std::string* out_device_name);
bool computeBc7HintsGpuVulkan(const PreparedTrainingData& prep, cyntc::Bc7HintsTable& out_table);
#endif

} // namespace cyntc::detail
