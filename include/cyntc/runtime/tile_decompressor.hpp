#pragma once

#include <cyntc/runtime/mode_a.hpp>
#include <cyntc/runtime/runtime.hpp>

#include <cstdint>
#include <string>

namespace cyntc::runtime {

struct TileDecompressParams {
    uint32_t texture_index = 0;
    uint32_t mip_level = 0;
    int32_t  tile_origin_px_x = 0;
    int32_t  tile_origin_px_y = 0;
    uint32_t tile_blocks_x = 0;         // Number of blocks (4x4 or 6x6) along X
    uint32_t tile_blocks_y = 0;         // Number of blocks (4x4 or 6x6) along Y
    uint32_t dst_block_offset_x = 0;
    uint32_t dst_block_offset_y = 0;
    uint32_t dst_row_stride_blocks = 0; // 0 = tile_blocks_x
    DesktopFormat format_override = DesktopFormat::None;
    ArmFormat arm_format_override = ArmFormat::None; // If != None, encodes ASTC 4x4 or ASTC 6x6
    ModeABackend backend = ModeABackend::Auto;
    bool use_bc7_hints = true;
};

struct FullDecompressOptions {
    uint32_t texture_index = 0;
    uint32_t first_mip = 0;
    uint32_t mip_count = 0;             // 0 = all available mips
    DesktopFormat format_override = DesktopFormat::None;
    ArmFormat arm_format_override = ArmFormat::None;
    ModeABackend backend = ModeABackend::Auto;
    bool use_bc7_hints = true;
    bool force_unorm_view = false;
};

// Fused 1-pass compute pipeline for Modes B (SVT Tile) and C (Full VRAM / Inference on Load):
// Latent Grids -> MLP (FP16 / DP4a / VK_KHR_cooperative_matrix) -> BC1..BC7 or ASTC 4x4/6x6.
// Zero intermediate RGBA texture in VRAM.
class TileDecompressor {
public:
    TileDecompressor() = default;
    ~TileDecompressor();

    TileDecompressor(const TileDecompressor&) = delete;
    TileDecompressor& operator=(const TileDecompressor&) = delete;

    bool init(const VulkanRuntime& runtime, std::string* out_error = nullptr);
    void shutdown();

    bool supportsBackend(ModeABackend backend) const noexcept;
    ModeABackend resolveBackend(ModeABackend requested, bool is_astc_6x6 = false) const noexcept;

    VkDescriptorSet allocateAndUpdateSet(const GpuAsset& asset, VkBuffer out_blocks_ssbo, bool for_coopmat = false) const;
    void freeSet(VkDescriptorSet set) const;

    // Mode B primitive: record 1-pass fused Latent -> MLP -> BCn/ASTC into caller's Async Compute command buffer
    void cmdDecompressTileToBlocks(
        VkCommandBuffer cmd,
        VkDescriptorSet set,
        const GpuAsset& asset,
        const TileDecompressParams& params) const;

    // Mode C: Decompress entire texture (all or subset of mips) into native BCn or ASTC VkImage
    bool decompressFullTextureToImage(
        const GpuAsset& asset,
        const FullDecompressOptions& options,
        VkQueue async_compute_queue,
        VkCommandPool cmd_pool,
        GpuCompressedImage& out_image,
        double* out_gpu_time_ms = nullptr,
        std::string* out_error = nullptr) const;

    // Decompress a single mip directly to a host-readable block buffer (useful for ASTC validation on Desktop GPUs)
    bool decompressMipToBlockBuffer(
        const GpuAsset& asset,
        const TileDecompressParams& params,
        VkQueue async_compute_queue,
        VkCommandPool cmd_pool,
        std::vector<uint8_t>& out_blocks,
        double* out_gpu_us = nullptr,
        std::string* out_error = nullptr) const;

private:
    const VulkanRuntime* rt_ = nullptr;
    VkDescriptorSetLayout dsl_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl_coopmat_ = VK_NULL_HANDLE;
    VkPipelineLayout pipe_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout pipe_layout_coopmat_ = VK_NULL_HANDLE;
    VkDescriptorPool desc_pool_ = VK_NULL_HANDLE;

    VkPipeline pipe_fp16_ = VK_NULL_HANDLE;
    VkPipeline pipe_dp4a_ = VK_NULL_HANDLE;
    VkPipeline pipe_coopmat_ = VK_NULL_HANDLE;
    VkPipeline pipe_astc6x6_fp16_ = VK_NULL_HANDLE;
    VkPipeline pipe_astc6x6_dp4a_ = VK_NULL_HANDLE;
};

} // namespace cyntc::runtime
