#pragma once

#include <cyntc/runtime/tile_decompressor.hpp>

#include <cstdint>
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
};

// Mode B Virtual Texture Physical Page Cache (native hardware BCn VkImage atlas + zero RGBA intermediate)
class SvtPageCache {
public:
    SvtPageCache() = default;
    ~SvtPageCache();

    SvtPageCache(const SvtPageCache&) = delete;
    SvtPageCache& operator=(const SvtPageCache&) = delete;

    bool init(const VulkanRuntime& runtime, const SvtCacheCreateInfo& info, std::string* out_error = nullptr);
    void shutdown();

    const GpuCompressedImage& physicalCacheImage() const noexcept { return cache_image_; }
    VkSampler linearSampler() const noexcept { return sampler_; }
    uint32_t physicalTileSize() const noexcept { return phys_tile_px_; }
    uint32_t atlasWidth() const noexcept { return cache_image_.width; }
    uint32_t atlasHeight() const noexcept { return cache_image_.height; }

    // Stream a single virtual texture tile (with border) into the next physical page slot via Async Compute
    bool streamTileAsync(
        const TileDecompressor& decompressor,
        const GpuAsset& asset,
        const SvtTileRequest& req,
        VkQueue async_compute_queue,
        VkCommandPool cmd_pool,
        SvtPageSlot& out_slot,
        double* out_gpu_us = nullptr,
        std::string* out_error = nullptr);

private:
    const VulkanRuntime* rt_ = nullptr;
    SvtCacheCreateInfo info_{};
    uint32_t phys_tile_px_ = 0;
    uint32_t phys_tile_blocks_ = 0;
    uint32_t next_slot_ = 0;
    bool image_initialized_ = false;

    GpuCompressedImage cache_image_{};
    GpuBuffer tile_block_scratch_{}; // Only 1 physical tile of compressed blocks (~18 KB for 136x136 BC7!)
    VkSampler sampler_ = VK_NULL_HANDLE;
};

} // namespace cyntc::runtime
