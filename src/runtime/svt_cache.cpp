#include <cyntc/runtime/svt_cache.hpp>

#include "runtime_internal.hpp"

#include <algorithm>
#include <deque>

namespace cyntc::runtime {

namespace {
using detail::fail;
using detail::vkFailMessage;
} // namespace

struct SvtPageCache::State {
    struct PendingSet {
        uint64_t ticket = 0;
        const TileDecompressor* decompressor = nullptr;
        VkDescriptorSet set = VK_NULL_HANDLE;
    };
    detail::SubmitCache submit;
    detail::TimestampPool timestamps; // one query pair per in-flight region
    std::deque<PendingSet> pending_sets; // descriptor sets freed once their ticket completed
    VkDeviceSize region_bytes = 0;
    uint32_t ring = 3;
};

SvtPageCache::SvtPageCache() = default;

SvtPageCache::~SvtPageCache() {
    shutdown();
}

bool SvtPageCache::init(const VulkanRuntime& runtime, const SvtCacheCreateInfo& info, std::string* out_error) {
    shutdown();
    if (!runtime.isInitialized()) {
        return fail(out_error, "VulkanRuntime not initialized");
    }
    if (info.logical_tile_size == 0u || (info.logical_tile_size % 4u) != 0u || (info.border_px % 4u) != 0u) {
        return fail(out_error, "logical_tile_size and border_px must be multiples of 4 (BCn block alignment)");
    }
    if (info.slots_x == 0u || info.slots_y == 0u) {
        return fail(out_error, "slots_x and slots_y must be >= 1");
    }
    if (info.max_in_flight == 0u || info.max_in_flight > 16u) {
        return fail(out_error, "max_in_flight must be in [1, 16]");
    }

    rt_ = &runtime;
    info_ = info;
    st_ = std::make_unique<State>();
    st_->ring = info.max_in_flight;
    phys_tile_px_ = info.logical_tile_size + 2u * info.border_px;
    phys_tile_blocks_ = phys_tile_px_ / 4u;
    next_slot_ = 0;
    image_initialized_ = false;

    const VkFormat vk_fmt = toVkFormat(info.format, info.color_space);
    const uint32_t blk_bytes = blockByteSize(info.format);
    if (vk_fmt == VK_FORMAT_UNDEFINED || blk_bytes == 0) {
        shutdown();
        return fail(out_error, "Unsupported BCn format for SVT cache");
    }
    if (static_cast<uint64_t>(phys_tile_blocks_) * info.max_in_flight > 0xFFFFu) {
        shutdown();
        return fail(out_error, "SVT tile too large for max_in_flight scratch regions");
    }

    const uint64_t atlas_w = static_cast<uint64_t>(phys_tile_px_) * info.slots_x;
    const uint64_t atlas_h = static_cast<uint64_t>(phys_tile_px_) * info.slots_y;
    if (atlas_w > 65536u || atlas_h > 65536u) {
        shutdown();
        return fail(out_error, "SVT atlas dimensions exceed 65536 px");
    }
    std::string err;
    if (!rt_->createCompressedImage(
            static_cast<uint32_t>(atlas_w), static_cast<uint32_t>(atlas_h), 1, vk_fmt,
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
            cache_image_, &err)) {
        shutdown();
        return fail(out_error, "Failed to allocate SVT Physical Page Cache BCn VkImage: " + err);
    }

    // One scratch region per in-flight stream, stacked vertically (region r = block rows [r*B, (r+1)*B)).
    st_->region_bytes = static_cast<VkDeviceSize>(phys_tile_blocks_) * phys_tile_blocks_ * blk_bytes;
    if (!rt_->createSuballocatedBuffer(
            st_->region_bytes * info.max_in_flight,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            tile_block_scratch_, &err)) {
        shutdown();
        return fail(out_error, "Failed to allocate SVT tile block scratch buffer: " + err);
    }

    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.magFilter = VK_FILTER_LINEAR;
    sci.minFilter = VK_FILTER_LINEAR;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.maxLod = 0.0f;
    if (const VkResult r = rt_->vk().vkCreateSampler(rt_->device(), &sci, nullptr, &sampler_); r != VK_SUCCESS) {
        sampler_ = VK_NULL_HANDLE;
        shutdown();
        return fail(out_error, vkFailMessage("vkCreateSampler (SVT)", r));
    }
    return true;
}

void SvtPageCache::shutdown() {
    if (!rt_ || !rt_->isInitialized()) {
        st_.reset();
        rt_ = nullptr;
        return;
    }
    if (st_) {
        st_->submit.reset(); // waits for every stream still in flight
        for (const auto& p : st_->pending_sets) p.decompressor->freeSet(p.set);
        st_->pending_sets.clear();
        st_->timestamps.destroy(*rt_);
        st_.reset();
    }
    if (sampler_ != VK_NULL_HANDLE) {
        rt_->vk().vkDestroySampler(rt_->device(), sampler_, nullptr);
        sampler_ = VK_NULL_HANDLE;
    }
    rt_->destroyBuffer(tile_block_scratch_);
    rt_->destroyCompressedImage(cache_image_);
    rt_ = nullptr;
    image_initialized_ = false;
}

void SvtPageCache::collectGarbage() noexcept {
    if (!st_) return;
    const uint64_t done = st_->submit.valid() ? st_->submit.get().completedValue() : UINT64_MAX;
    while (!st_->pending_sets.empty() && st_->pending_sets.front().ticket <= done) {
        const auto p = st_->pending_sets.front();
        st_->pending_sets.pop_front();
        p.decompressor->freeSet(p.set);
    }
}

bool SvtPageCache::isComplete(cynnl::vk::SubmitTicket ticket) const noexcept {
    return !st_ || !st_->submit.valid() || st_->submit.get().isComplete(ticket);
}

bool SvtPageCache::wait(cynnl::vk::SubmitTicket ticket, std::string* out_error) {
    if (!st_ || !st_->submit.valid()) return true;
    if (auto s = st_->submit.get().wait(ticket); !s.ok()) {
        return fail(out_error, detail::statusMessage("SvtPageCache::wait", s));
    }
    collectGarbage();
    return true;
}

bool SvtPageCache::waitIdle(std::string* out_error) {
    if (!st_ || !st_->submit.valid()) return true;
    if (auto s = st_->submit.get().waitIdle(); !s.ok()) {
        return fail(out_error, detail::statusMessage("SvtPageCache::waitIdle", s));
    }
    collectGarbage();
    return true;
}

cynnl::vk::SubmitTicket SvtPageCache::lastSubmitted() const noexcept {
    return (st_ && st_->submit.valid()) ? st_->submit.get().lastSubmitted() : cynnl::vk::SubmitTicket{};
}

bool SvtPageCache::streamTileAsync(
    const TileDecompressor& decompressor,
    const GpuAsset& asset,
    const SvtTileRequest& req,
    VkQueue async_compute_queue,
    VkCommandPool cmd_pool,
    SvtPageSlot& out_slot,
    double* out_gpu_us,
    std::string* out_error) {
    if (!rt_ || !st_ || cache_image_.image == VK_NULL_HANDLE) {
        return fail(out_error, "SvtPageCache not initialized");
    }
    if (asset.asset_info_ubo.buffer == VK_NULL_HANDLE || req.texture_index >= asset.textures.size() ||
        req.mip_level >= asset.num_mips) {
        return fail(out_error, "SVT tile request: asset not uploaded, or texture/mip out of range");
    }
    const uint64_t origin_x = static_cast<uint64_t>(req.virtual_tile_x) * info_.logical_tile_size;
    const uint64_t origin_y = static_cast<uint64_t>(req.virtual_tile_y) * info_.logical_tile_size;
    if (origin_x > 0x7FFFFFFFull || origin_y > 0x7FFFFFFFull) {
        return fail(out_error, "SVT tile request: virtual tile coordinate overflow");
    }

    std::string err;
    // Switching queue / pool: the new SubmitContext restarts ticket numbering, so drain the old one first.
    if (st_->submit.valid() && !st_->submit.matches(async_compute_queue, cmd_pool)) {
        if (!waitIdle(&err)) return fail(out_error, err);
        for (const auto& p : st_->pending_sets) p.decompressor->freeSet(p.set);
        st_->pending_sets.clear();
    }
    if (!st_->submit.ensure(rt_->cynnlContext(), async_compute_queue, cmd_pool, st_->ring, &err)) {
        return fail(out_error, err);
    }
    collectGarbage();

    const bool timed = (out_gpu_us != nullptr) && st_->timestamps.ensure(*rt_, 2u * st_->ring, nullptr);

    const uint32_t total_slots = info_.slots_x * info_.slots_y;
    const uint32_t slot_id = next_slot_ % total_slots;
    SvtPageSlot slot{};
    slot.slot_x = slot_id % info_.slots_x;
    slot.slot_y = slot_id / info_.slots_x;
    slot.physical_px_x = slot.slot_x * phys_tile_px_;
    slot.physical_px_y = slot.slot_y * phys_tile_px_;

    const float inv_w = 1.0f / static_cast<float>(cache_image_.width);
    const float inv_h = 1.0f / static_cast<float>(cache_image_.height);
    slot.uv_min_x = static_cast<float>(slot.physical_px_x + info_.border_px) * inv_w;
    slot.uv_min_y = static_cast<float>(slot.physical_px_y + info_.border_px) * inv_h;
    slot.uv_max_x = static_cast<float>(slot.physical_px_x + info_.border_px + info_.logical_tile_size) * inv_w;
    slot.uv_max_y = static_cast<float>(slot.physical_px_y + info_.border_px + info_.logical_tile_size) * inv_h;

    const ModeABackend resolved = decompressor.resolveBackend(req.backend, false);
    const bool use_cm = (resolved == ModeABackend::CoopMat);
    VkDescriptorSet ds = decompressor.allocateAndUpdateSet(asset, tile_block_scratch_.buffer, use_cm, &err);
    if (ds == VK_NULL_HANDLE) {
        return fail(out_error, "Failed to allocate descriptor set for SVT tile: " + err);
    }

    // The ticket this submission will receive selects its scratch region and query pair. Its ring slot
    // (ticket - 1) % ring is waited by submitAsync before recording, so the region ticket % ring last
    // used by ticket - ring is idle.
    const uint64_t ticket_value = st_->submit.get().lastSubmitted().value + 1u;
    const uint32_t region = static_cast<uint32_t>(ticket_value % st_->ring);
    const VkQueryPool qp = st_->timestamps.pool();
    const auto& vk = rt_->vk();

    bool decode_ok = true;
    std::string decode_err;
    auto record = [&](VkCommandBuffer cmd) {
        if (timed) {
            vk.vkCmdResetQueryPool(cmd, qp, region * 2u, 2u);
            vk.vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, region * 2u);
        }

        // 1. Fused 1-pass Latent -> MLP -> BCn into this stream's scratch region
        TileDecompressParams tp{};
        tp.texture_index = req.texture_index;
        tp.mip_level = req.mip_level;
        tp.tile_origin_px_x = static_cast<int32_t>(origin_x) - static_cast<int32_t>(info_.border_px);
        tp.tile_origin_px_y = static_cast<int32_t>(origin_y) - static_cast<int32_t>(info_.border_px);
        tp.tile_blocks_x = phys_tile_blocks_;
        tp.tile_blocks_y = phys_tile_blocks_;
        tp.dst_block_offset_x = 0;
        tp.dst_block_offset_y = region * phys_tile_blocks_;
        tp.dst_row_stride_blocks = phys_tile_blocks_;
        tp.format_override = info_.format;
        tp.backend = req.backend;
        tp.use_bc7_hints = req.use_bc7_hints;
        decode_ok = decompressor.cmdDecompressTileToBlocks(cmd, ds, asset, tp, &decode_err);
        if (!decode_ok) {
            return; // nothing else recorded: the atlas is left untouched
        }

        // 2. Barrier: scratch compute write -> transfer read, cache image -> TRANSFER_DST
        VkBufferMemoryBarrier bmb{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
        bmb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        bmb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        bmb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bmb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bmb.buffer = tile_block_scratch_.buffer;
        bmb.offset = st_->region_bytes * region;
        bmb.size = st_->region_bytes;

        VkImageMemoryBarrier to_dst{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        to_dst.oldLayout = image_initialized_ ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED;
        to_dst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        to_dst.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_dst.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_dst.image = cache_image_.image;
        to_dst.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        to_dst.srcAccessMask = image_initialized_ ? VK_ACCESS_SHADER_READ_BIT : 0;
        to_dst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;

        vk.vkCmdPipelineBarrier(
            cmd,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            0, 0, nullptr, 1, &bmb, 1, &to_dst);

        // 3. Copy compressed blocks directly into the physical page slot in the BCn VkImage atlas
        VkBufferImageCopy copy_region{};
        copy_region.bufferOffset = st_->region_bytes * region;
        copy_region.bufferRowLength = phys_tile_px_;
        copy_region.bufferImageHeight = phys_tile_px_;
        copy_region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy_region.imageOffset = {static_cast<int32_t>(slot.physical_px_x),
                                   static_cast<int32_t>(slot.physical_px_y), 0};
        copy_region.imageExtent = {phys_tile_px_, phys_tile_px_, 1};
        vk.vkCmdCopyBufferToImage(cmd, tile_block_scratch_.buffer, cache_image_.image,
                                  VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy_region);

        // 4. Transition cache image -> SHADER_READ_ONLY_OPTIMAL for HW bilinear/anisotropic sampling
        VkImageMemoryBarrier to_read{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        to_read.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        to_read.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        to_read.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_read.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_read.image = cache_image_.image;
        to_read.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        to_read.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        to_read.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;

        vk.vkCmdPipelineBarrier(
            cmd,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0, 0, nullptr, 0, nullptr, 1, &to_read);

        if (timed) {
            vk.vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, region * 2u + 1u);
        }
    };

    auto ticket = st_->submit.get().submitAsync(record);
    if (!ticket.ok()) {
        decompressor.freeSet(ds); // never submitted
        return fail(out_error, detail::statusMessage("SVT tile submit", ticket.status()));
    }
    st_->pending_sets.push_back({ticket.value().value, &decompressor, ds});
    if (!decode_ok) {
        return fail(out_error, "SVT tile decode: " + decode_err);
    }
    image_initialized_ = true;
    ++next_slot_;
    slot.ticket = ticket.value();
    out_slot = slot;

    if (out_gpu_us) {
        *out_gpu_us = 0.0;
        if (!wait(slot.ticket, out_error)) return false;
        uint64_t ts[2]{};
        if (timed && st_->timestamps.read(*rt_, region * 2u, 2u, ts, nullptr)) {
            *out_gpu_us = static_cast<double>(ts[1] - ts[0]) *
                          static_cast<double>(rt_->capabilities().timestamp_period_ns) * 1e-3;
        }
    }
    return true;
}

} // namespace cyntc::runtime
