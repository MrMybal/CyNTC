#pragma once

#include <cyntc/runtime/mode_a.hpp>
#include <cyntc/runtime/runtime.hpp>

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace cyntc::runtime {

constexpr uint32_t kMaxFusedOutputs = 4u;

struct TileDecompressParams {
    uint32_t texture_index = 0;
    uint32_t mip_level = 0;
    // The tile may start before the texture or end after it (border). The pixels there are those of the edge,
    // or those of the opposite edge along an axis that repeats (kGridFlagWrapX / kGridFlagWrapY of the asset).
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
    uint32_t dst_row_stride_blocks = 0; // 0 = this output's block count along X
    DesktopFormat format_override = DesktopFormat::None;
    ArmFormat arm_format_override = ArmFormat::None;
    bool use_bc7_hints = true;
};

// Outputs may mix block sizes (ASTC 6x6 next to BCn / ASTC 4x4). The tile's pixel footprint is
// tile_blocks_x/y x the block size of outputs[0]; every output covers that footprint with blocks of
// its own size (ceil(footprint / block size) blocks). One MLP pass is recorded per block-size group,
// so a mixed request costs two passes instead of one.
struct TileMultiOutputParams {
    uint32_t mip_level = 0;
    int32_t  tile_origin_px_x = 0;
    int32_t  tile_origin_px_y = 0;
    uint32_t tile_blocks_x = 0;         // In blocks of outputs[0]'s size
    uint32_t tile_blocks_y = 0;
    uint32_t output_width = 0;          // 0 = native mip width; != native enables dynamic upscale (auto-disables BCH7 hints)
    uint32_t output_height = 0;         // 0 = native mip height
    ModeABackend backend = ModeABackend::Auto;
    std::vector<TileOutputTarget> outputs; // 1..4 outputs encoded in parallel from 1 MLP pass per block size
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

// What the commands of one Mode C decode (prepareFullPack / recordFullPack) use until the GPU has
// executed them: the output images, a block scratch buffer per output and a descriptor set of the
// decompressor. The host moves the images out (they are its own then: destroy them with
// VulkanRuntime::destroyCompressedImage), and calls TileDecompressor::releaseJob once the work
// completed (fence, timeline semaphore, frame index: CyNTC never waits here).
struct FullDecodeJob {
    std::vector<GpuCompressedImage> images;  // one per output, SHADER_READ_ONLY_OPTIMAL after the work
    FullMultiDecompressOptions options{};    // resolved: options.outputs is never empty
    uint32_t base_width = 0;
    uint32_t base_height = 0;
    uint32_t num_mips = 0;
    std::array<GpuBuffer, kMaxFusedOutputs> scratch{};
    VkDescriptorSet set = VK_NULL_HANDLE;
};

// Block size (4 or 6 px) and bytes per block of an output (0 when the format is invalid).
uint32_t tileOutputBlockDim(const TileOutputTarget& ot) noexcept;
uint32_t tileOutputBlockBytes(const GpuAsset& asset, const TileOutputTarget& ot) noexcept;

// Fused 1-pass compute pipeline for Modes B (SVT Tile) and C (Full VRAM / Inference on Load):
// Latent Grids -> CyNNL MLP (FP16 / DP4a / VK_KHR_cooperative_matrix) -> 1..4 parallel BC1..BC7 or ASTC 4x4/6x6 outputs!
// Zero intermediate RGBA texture in VRAM.
//
// In a frame, the host records everything: cmdDecompressTile* (Mode B) and, for Mode C,
// prepareFullPack (creates the images, scratch and descriptor set; no GPU work) + recordFullPack
// (records into the host's command buffer) + releaseJob (once the GPU is done). Nothing is
// submitted or waited on by CyNTC.
// The synchronous helpers (decompressFull*, decompress*ToBlockBuffer*: tools, tests, benchmarks)
// are built on the same code and give the same bits; they submit through a cached fence ring
// (cynnl::vk::SubmitContext) and wait only for their own submission. Not thread-safe.
// Destroy the decompressor before the command pools / queues passed to it.
class TileDecompressor {
public:
    TileDecompressor();
    ~TileDecompressor();

    TileDecompressor(const TileDecompressor&) = delete;
    TileDecompressor& operator=(const TileDecompressor&) = delete;

    bool init(const VulkanRuntime& runtime, std::string* out_error = nullptr);
    void shutdown();

    bool supportsBackend(ModeABackend backend) const noexcept;
    ModeABackend resolveBackend(ModeABackend requested, bool is_astc_6x6 = false) const noexcept;

    // The set remembers whether it was allocated with the CoopMat layout (for_coopmat=true and
    // CoopMat available); the cmd* functions resolve Auto accordingly and reject mismatches.
    VkDescriptorSet allocateAndUpdateSet(const GpuAsset& asset, VkBuffer out_blocks_ssbo, bool for_coopmat = false,
                                         std::string* out_error = nullptr) const;
    VkDescriptorSet allocateAndUpdateMultiSet(
        const GpuAsset& asset,
        std::span<const VkBuffer> out_blocks_ssbos,
        bool for_coopmat = false,
        std::string* out_error = nullptr) const;
    bool isCoopMatSet(VkDescriptorSet set) const noexcept;
    void freeSet(VkDescriptorSet set) const;

    // Mode B primitive (single output): record 1-pass fused Latent -> MLP -> BCn/ASTC into caller's Async Compute
    // command buffer. Returns false (nothing recorded) on invalid parameters or a backend / set-layout mismatch.
    bool cmdDecompressTileToBlocks(
        VkCommandBuffer cmd,
        VkDescriptorSet set,
        const GpuAsset& asset,
        const TileDecompressParams& params,
        std::string* out_error = nullptr) const;

    // Mode B primitive (multi-output PBR): evaluate MLP ONCE per block size, encode 1..4 logical textures in parallel.
    bool cmdDecompressTileMultiOutput(
        VkCommandBuffer cmd,
        VkDescriptorSet set,
        const GpuAsset& asset,
        const TileMultiOutputParams& params,
        std::string* out_error = nullptr) const;

    // Mode C recorded by the host (see FullDecodeJob). recordFullPack starts with a barrier from any
    // earlier write (an asset upload recorded before) and ends with the images in
    // SHADER_READ_ONLY_OPTIMAL, visible to every later shader stage of the same queue.
    bool prepareFullPack(
        const GpuAsset& asset,
        const FullMultiDecompressOptions& options,
        FullDecodeJob& out_job,
        std::string* out_error = nullptr) const;
    bool recordFullPack(
        VkCommandBuffer cmd,
        const GpuAsset& asset,
        const FullDecodeJob& job,
        std::string* out_error = nullptr) const;
    // Frees the job's scratch buffers, descriptor set and the images still in job.images.
    void releaseJob(FullDecodeJob& job) const;

    // Mode C (single output): Decompress entire texture (or dynamic upscale) into native BCn or ASTC VkImage
    bool decompressFullTextureToImage(
        const GpuAsset& asset,
        const FullDecompressOptions& options,
        VkQueue async_compute_queue,
        VkCommandPool cmd_pool,
        GpuCompressedImage& out_image,
        double* out_gpu_time_ms = nullptr,
        std::string* out_error = nullptr) const;

    // Mode C (multi-output PBR 1-pass): Decompress 1..4 logical textures in a single fused MLP pass per mip
    // (per mip and block size when ASTC 6x6 is mixed with 4x4-block formats). Images are left in
    // SHADER_READ_ONLY_OPTIMAL and are usable once this returns.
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

    // Decompress 1..4 logical textures for a tile/mip in 1 fused pass directly to host-readable block buffers.
    // out_blocks_per_output[i] holds ((dst_off_y + by_i - 1) * stride_i + dst_off_x + bx_i) blocks of output i,
    // where bx_i/by_i are the output's block counts (see TileMultiOutputParams for mixed block sizes).
    bool decompressMultiMipToBlockBuffers(
        const GpuAsset& asset,
        const TileMultiOutputParams& params,
        VkQueue async_compute_queue,
        VkCommandPool cmd_pool,
        std::vector<std::vector<uint8_t>>& out_blocks_per_output,
        double* out_gpu_us = nullptr,
        std::string* out_error = nullptr) const;

private:
    struct State;
    struct GroupDispatch;
    // Resolves the pipeline of one block-size group for `set` (no recording).
    bool prepareGroup(VkDescriptorSet set, ModeABackend requested, GroupDispatch& g, std::string* out_error) const;
    void recordGroup(VkCommandBuffer cmd, VkDescriptorSet set, const GpuAsset& asset,
                     const TileMultiOutputParams& params, const GroupDispatch& g) const;
    bool useCoopMatFor(ModeABackend requested, bool has_4x4, bool has_6x6) const noexcept;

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
    std::unique_ptr<State> st_;
};

} // namespace cyntc::runtime
