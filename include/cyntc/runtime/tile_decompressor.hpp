#pragma once

#include <cyntc/runtime/mode_a.hpp>
#include <cyntc/runtime/runtime.hpp>

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace cyntc::runtime {

constexpr uint32_t kMaxFusedOutputs = 4u;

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
    uint32_t output_width = 0;          // 0 = native mip width; != native enables dynamic upscale (auto-disables BCH7 hints)
    uint32_t output_height = 0;         // 0 = native mip height
    DesktopFormat format_override = DesktopFormat::None;
    ArmFormat arm_format_override = ArmFormat::None; // If != None, encodes ASTC 4x4 or ASTC 6x6
    ModeABackend backend = ModeABackend::Auto;
    bool use_bc7_hints = true;
};

struct FullDecompressOptions {
    uint32_t texture_index = 0;
    uint32_t first_mip = 0;
    uint32_t mip_count = 0;             // 0 = all available mips
    uint32_t output_width = 0;          // 0 = native width of first_mip; != native enables dynamic upscale (1K->2K/4K)
    uint32_t output_height = 0;         // 0 = native height of first_mip
    DesktopFormat format_override = DesktopFormat::None;
    ArmFormat arm_format_override = ArmFormat::None;
    ModeABackend backend = ModeABackend::Auto;
    bool use_bc7_hints = true;
    bool force_unorm_view = false;
};

// Describes one logical texture output inside a fused 1-pass multi-output PBR dispatch (1..4 outputs)
struct TileOutputTarget {
    uint32_t texture_index = 0;
    uint32_t dst_block_offset_x = 0;
    uint32_t dst_block_offset_y = 0;
    uint32_t dst_row_stride_blocks = 0; // 0 = tile_blocks_x
    DesktopFormat format_override = DesktopFormat::None;
    ArmFormat arm_format_override = ArmFormat::None;
    bool use_bc7_hints = true;
};

struct TileMultiOutputParams {
    uint32_t mip_level = 0;
    int32_t  tile_origin_px_x = 0;
    int32_t  tile_origin_px_y = 0;
    uint32_t tile_blocks_x = 0;
    uint32_t tile_blocks_y = 0;
    uint32_t output_width = 0;          // 0 = native mip width; != native enables dynamic upscale (auto-disables BCH7 hints)
    uint32_t output_height = 0;         // 0 = native mip height
    ModeABackend backend = ModeABackend::Auto;
    std::vector<TileOutputTarget> outputs; // 1..4 outputs encoded in parallel from 1 MLP pass!
};

struct FullMultiDecompressOptions {
    uint32_t first_mip = 0;
    uint32_t mip_count = 0;             // 0 = all available mips
    uint32_t output_width = 0;          // 0 = native width of first_mip
    uint32_t output_height = 0;         // 0 = native height of first_mip
    ModeABackend backend = ModeABackend::Auto;
    bool use_bc7_hints = true;
    bool force_unorm_view = false;
    // Empty = all logical textures in asset (up to 4) using their metadata formats
    std::vector<TileOutputTarget> outputs;
};

// Fused 1-pass compute pipeline for Modes B (SVT Tile) and C (Full VRAM / Inference on Load):
// Latent Grids -> CyNNL MLP (FP16 / DP4a / VK_KHR_cooperative_matrix) -> 1..4 parallel BC1..BC7 or ASTC 4x4/6x6 outputs!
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
    VkDescriptorSet allocateAndUpdateMultiSet(
        const GpuAsset& asset,
        std::span<const VkBuffer> out_blocks_ssbos,
        bool for_coopmat = false) const;
    void freeSet(VkDescriptorSet set) const;

    // Mode B primitive (single output): record 1-pass fused Latent -> MLP -> BCn/ASTC into caller's Async Compute command buffer
    void cmdDecompressTileToBlocks(
        VkCommandBuffer cmd,
        VkDescriptorSet set,
        const GpuAsset& asset,
        const TileDecompressParams& params) const;

    // Mode B primitive (multi-output PBR): evaluate MLP ONCE, encode 1..4 logical textures in parallel in 1 dispatch!
    void cmdDecompressTileMultiOutput(
        VkCommandBuffer cmd,
        VkDescriptorSet set,
        const GpuAsset& asset,
        const TileMultiOutputParams& params) const;

    // Mode C (single output): Decompress entire texture (or dynamic upscale) into native BCn or ASTC VkImage
    bool decompressFullTextureToImage(
        const GpuAsset& asset,
        const FullDecompressOptions& options,
        VkQueue async_compute_queue,
        VkCommandPool cmd_pool,
        GpuCompressedImage& out_image,
        double* out_gpu_time_ms = nullptr,
        std::string* out_error = nullptr) const;

    // Mode C (multi-output PBR 1-pass): Decompress 1..4 logical textures in a single fused MLP pass per mip!
    bool decompressFullPackToImages(
        const GpuAsset& asset,
        const FullMultiDecompressOptions& options,
        VkQueue async_compute_queue,
        VkCommandPool cmd_pool,
        std::vector<GpuCompressedImage>& out_images,
        double* out_gpu_time_ms = nullptr,
        std::string* out_error = nullptr) const;

    // Decompress a single mip directly to a host-readable block buffer (useful for ASTC validation & Mode B benchmarks)
    bool decompressMipToBlockBuffer(
        const GpuAsset& asset,
        const TileDecompressParams& params,
        VkQueue async_compute_queue,
        VkCommandPool cmd_pool,
        std::vector<uint8_t>& out_blocks,
        double* out_gpu_us = nullptr,
        std::string* out_error = nullptr) const;

    // Decompress 1..4 logical textures for a tile/mip in 1 fused pass directly to host-readable block buffers
    bool decompressMultiMipToBlockBuffers(
        const GpuAsset& asset,
        const TileMultiOutputParams& params,
        VkQueue async_compute_queue,
        VkCommandPool cmd_pool,
        std::vector<std::vector<uint8_t>>& out_blocks_per_output,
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
    VkPipeline pipe_astc6x6_coopmat_ = VK_NULL_HANDLE;
};

} // namespace cyntc::runtime
