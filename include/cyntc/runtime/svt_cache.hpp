#pragma once

#include <cyntc/runtime/tile_decompressor.hpp>

#include <cynnl/vk/submit.hpp>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace cyntc::runtime {

struct SvtCacheCreateInfo {
    uint32_t logical_tile_size = 128; // 128 or 256 px
    uint32_t border_px = 4;           // Multiple of 4 px (e.g. 4 or 8 px border on each side for HW bilinear/aniso)
    uint32_t slots_x = 8;             // Physical cache width in tiles
    uint32_t slots_y = 8;             // Physical cache height in tiles
    DesktopFormat format = DesktopFormat::BC7;
    ColorSpace color_space = ColorSpace::Linear;
    uint32_t max_in_flight = 3;       // Tile streams that may be in flight on the GPU at once (>= 1)
};

struct SvtTileRequest {
    uint32_t texture_index = 0;
    uint32_t mip_level = 0;
    uint32_t virtual_tile_x = 0;      // Tile coordinate in logical_tile_size units
    uint32_t virtual_tile_y = 0;
    ModeABackend backend = ModeABackend::Auto;
    bool use_bc7_hints = true;
};

struct SvtPageSlot {
    uint32_t slot_x = 0;
    uint32_t slot_y = 0;
    uint32_t physical_px_x = 0;       // Top-left pixel (including border) in cache atlas
    uint32_t physical_px_y = 0;
    float uv_min_x = 0.0f;            // Interior UV [min..max] excluding border for HW sampling
    float uv_min_y = 0.0f;
    float uv_max_x = 0.0f;
    float uv_max_y = 0.0f;
    // Submission that writes this slot: poll with SvtPageCache::isComplete(), block with wait().
    cynnl::vk::SubmitTicket ticket{};
};

// Mode B Virtual Texture Physical Page Cache (native hardware BCn VkImage atlas + zero RGBA intermediate).
//
// streamTileAsync() records and submits the tile (decode + copy into the atlas) on the given queue
// with a fence and returns immediately (no vkQueueWaitIdle): up to max_in_flight streams overlap on
// the GPU. The atlas may only be sampled once the tickets of the tiles written since the last wait
// completed (isComplete / wait / waitIdle); while a stream is in flight the atlas is in
// TRANSFER_DST_OPTIMAL. Passing out_gpu_us makes that call wait for its own submission (the
// timestamps can only be read then). Not thread-safe; destroy the cache before the command pool.
class SvtPageCache {
public:
    SvtPageCache();
    ~SvtPageCache();

    SvtPageCache(const SvtPageCache&) = delete;
    SvtPageCache& operator=(const SvtPageCache&) = delete;

    bool init(const VulkanRuntime& runtime, const SvtCacheCreateInfo& info, std::string* out_error = nullptr);
    void shutdown(); // waits for the cache's submissions

    const GpuCompressedImage& physicalCacheImage() const noexcept { return cache_image_; }
    VkSampler linearSampler() const noexcept { return sampler_; }
    uint32_t physicalTileSize() const noexcept { return phys_tile_px_; }
    uint32_t atlasWidth() const noexcept { return cache_image_.width; }
    uint32_t atlasHeight() const noexcept { return cache_image_.height; }

    // Stream a single virtual texture tile (with border) into the next physical page slot via Async Compute.
    // Returns once the work is submitted; out_slot.ticket identifies the submission.
    bool streamTileAsync(
        const TileDecompressor& decompressor,
        const GpuAsset& asset,
        const SvtTileRequest& req,
        VkQueue async_compute_queue,
        VkCommandPool cmd_pool,
        SvtPageSlot& out_slot,
        double* out_gpu_us = nullptr,
        std::string* out_error = nullptr);

    // Non-blocking completion test (the null ticket is complete).
    bool isComplete(cynnl::vk::SubmitTicket ticket) const noexcept;
    // Blocks until `ticket` completed (false + out_error on device loss / invalid ticket).
    bool wait(cynnl::vk::SubmitTicket ticket, std::string* out_error = nullptr);
    // Blocks until every stream submitted by this cache completed.
    bool waitIdle(std::string* out_error = nullptr);
    cynnl::vk::SubmitTicket lastSubmitted() const noexcept;

private:
    struct State;
    void collectGarbage() noexcept;

    const VulkanRuntime* rt_ = nullptr;
    SvtCacheCreateInfo info_{};
    uint32_t phys_tile_px_ = 0;
    uint32_t phys_tile_blocks_ = 0;
    uint32_t next_slot_ = 0;
    bool image_initialized_ = false;

    GpuCompressedImage cache_image_{};
    GpuBuffer tile_block_scratch_{}; // max_in_flight regions of 1 physical tile of compressed blocks
    VkSampler sampler_ = VK_NULL_HANDLE;
    std::unique_ptr<State> st_;
};

} // namespace cyntc::runtime
