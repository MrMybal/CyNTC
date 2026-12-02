#pragma once

#include <cyntc/core/container.hpp>
#include <cyntc/core/metrics.hpp>
#include <cyntc/encode/config.hpp>
#include <cyntc/encode/image_io.hpp>

#include <string>
#include <vector>

namespace cyntc {

struct EncodeReport {
    bool ok = false;
    std::string error;

    EncodeBackend backend_used = EncodeBackend::Cpu;
    std::string device_name;

    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t num_channels = 0;
    uint32_t num_mips = 0;
    uint32_t steps_executed = 0;

    double encode_time_ms = 0.0;
    double final_loss = 0.0;
    double effective_bpp = 0.0;
    double equivalent_desktop_bpp = 0.0;
    double equivalent_arm_bpp = 0.0;
    double ratio_vs_desktop = 0.0;
    double ratio_vs_arm = 0.0;
    size_t cntc_size_bytes = 0;

    QualityMetrics mip0_metrics_fp32{};
    QualityMetrics mip0_metrics_dp4a{};

    std::string toJsonString() const;
    std::string toHumanSummary() const;
};

// Check whether the Vulkan GPU training backend is compiled in and has a usable Vulkan 1.3 device
bool isGpuEncoderAvailable(std::string* out_device_name = nullptr);

// Encode directly from in-memory multi-channel FloatImage(s) (one FloatImage per InputTextureSpec)
EncodeReport encodeTextures(
    const EncodeConfig& config,
    const std::vector<FloatImage>& input_textures,
    CntcAsset& out_asset);

// Convenience: load files specified in config.textures, encode, and optionally write .cntc to disk
EncodeReport encodeFromFiles(
    const EncodeConfig& config,
    CntcAsset& out_asset,
    const std::filesystem::path& output_cntc_path = {});

// Shared-MLP Cluster Mode (Phase 3): jointly trains ONE shared MLP (config.mlp_id) across M materials/textures
// while giving each material its own private latent grids (zero warp divergence in Mode A across the cluster).
struct ClusterEncodeReport {
    bool ok = false;
    std::string error;
    EncodeBackend backend_used = EncodeBackend::Cpu;
    std::string device_name;
    uint32_t shared_mlp_id = 0;
    double total_encode_time_ms = 0.0;
    std::vector<EncodeReport> asset_reports;
};

ClusterEncodeReport encodeTextureCluster(
    const EncodeConfig& config,
    const std::vector<std::vector<FloatImage>>& cluster_materials,
    std::vector<CntcAsset>& out_assets);

} // namespace cyntc
