#include <cyntc/runtime/svt_cache.hpp>

#include <algorithm>

namespace cyntc::runtime {

SvtPageCache::~SvtPageCache() {
    shutdown();
}

bool SvtPageCache::init(const VulkanRuntime& runtime, const SvtCacheCreateInfo& info, std::string* out_error) {
    shutdown();
    if (!runtime.isInitialized()) {
        if (out_error) *out_error = "VulkanRuntime not initialized";
        return false;
    }
    if ((info.logical_tile_size % 4u) != 0u || (info.border_px % 4u) != 0u) {
        if (out_error) *out_error = "logical_tile_size and border_px must be multiples of 4 (BCn block alignment)";
        return false;
    }

    rt_ = &runtime;
    info_ = info;
    phys_tile_px_ = info.logical_tile_size + 2u * info.border_px;
    phys_tile_blocks_ = phys_tile_px_ / 4u;
    next_slot_ = 0;
    image_initialized_ = false;

    const VkFormat vk_fmt = toVkFormat(info.format, info.color_space);
    const uint32_t blk_bytes = blockByteSize(info.format);
    if (vk_fmt == VK_FORMAT_UNDEFINED || blk_bytes == 0) {
        if (out_error) *out_error = "Unsupported BCn format for SVT cache";
        shutdown();
        return false;
    }

    const uint32_t atlas_w = phys_tile_px_ * info.slots_x;
    const uint32_t atlas_h = phys_tile_px_ * info.slots_y;
    if (!rt_->createCompressedImage(
            atlas_w, atlas_h, 1, vk_fmt,
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
            cache_image_)) {
        if (out_error) *out_error = "Failed to allocate SVT Physical Page Cache BCn VkImage";
        shutdown();
        return false;
    }

    const VkDeviceSize scratch_bytes =
        static_cast<VkDeviceSize>(phys_tile_blocks_) * phys_tile_blocks_ * blk_bytes;
    if (!rt_->createBuffer(
            scratch_bytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            tile_block_scratch_)) {
        if (out_error) *out_error = "Failed to allocate SVT tile block scratch buffer";
        shutdown();
        return false;
    }

    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.magFilter = VK_FILTER_LINEAR;
    sci.minFilter = VK_FILTER_LINEAR;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.maxLod = 0.0f;
    if (rt_->vk().vkCreateSampler(rt_->device(), &sci, nullptr, &sampler_) != VK_SUCCESS) {
        if (out_error) *out_error = "Failed to create SVT linear sampler";
        shutdown();
        return false;
    }
    return true;
}

void SvtPageCache::shutdown() {
    if (!rt_ || !rt_->isInitialized()) {
        rt_ = nullptr;
        return;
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

bool SvtPageCache::streamTileAsync(
    const TileDecompressor& decompressor,
    const GpuAsset& asset,
    const SvtTileRequest& req,
    VkQueue async_compute_queue,
    VkCommandPool cmd_pool,
    SvtPageSlot& out_slot,
    double* out_gpu_us,
    std::string* out_error) {
    if (!rt_ || cache_image_.image == VK_NULL_HANDLE) {
        if (out_error) *out_error = "SvtPageCache not initialized";
        return false;
    }

    const uint32_t total_slots = info_.slots_x * info_.slots_y;
    const uint32_t slot_id = next_slot_++ % total_slots;
    out_slot.slot_x = slot_id % info_.slots_x;
    out_slot.slot_y = slot_id / info_.slots_x;
    out_slot.physical_px_x = out_slot.slot_x * phys_tile_px_;
    out_slot.physical_px_y = out_slot.slot_y * phys_tile_px_;

    const float inv_w = 1.0f / static_cast<float>(cache_image_.width);
    const float inv_h = 1.0f / static_cast<float>(cache_image_.height);
    out_slot.uv_min_x = static_cast<float>(out_slot.physical_px_x + info_.border_px) * inv_w;
    out_slot.uv_min_y = static_cast<float>(out_slot.physical_px_y + info_.border_px) * inv_h;
    out_slot.uv_max_x = static_cast<float>(out_slot.physical_px_x + info_.border_px + info_.logical_tile_size) * inv_w;
    out_slot.uv_max_y = static_cast<float>(out_slot.physical_px_y + info_.border_px + info_.logical_tile_size) * inv_h;

    const ModeABackend resolved = decompressor.resolveBackend(req.backend, false);
    const bool use_cm = (resolved == ModeABackend::CoopMat);
    VkDescriptorSet ds = decompressor.allocateAndUpdateSet(asset, tile_block_scratch_.buffer, use_cm);
    if (ds == VK_NULL_HANDLE) {
        if (out_error) *out_error = "Failed to allocate descriptor set for SVT tile";
        return false;
    }

    const auto& vk = rt_->vk();
    VkDevice dev = rt_->device();

    VkQueryPool qp = VK_NULL_HANDLE;
    if (out_gpu_us) {
        VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qpci.queryCount = 2;
        vk.vkCreateQueryPool(dev, &qpci, nullptr, &qp);
    }

    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = cmd_pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    vk.vkAllocateCommandBuffers(dev, &cbai, &cmd);

    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vk.vkBeginCommandBuffer(cmd, &bi);

    if (qp) {
        vk.vkCmdResetQueryPool(cmd, qp, 0, 2);
        vk.vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
    }

    // 1. Fused 1-pass Latent -> MLP -> BCn into compact tile block scratch buffer
    TileDecompressParams tp{};
    tp.texture_index = req.texture_index;
    tp.mip_level = req.mip_level;
    tp.tile_origin_px_x = static_cast<int32_t>(req.virtual_tile_x * info_.logical_tile_size) - static_cast<int32_t>(info_.border_px);
    tp.tile_origin_px_y = static_cast<int32_t>(req.virtual_tile_y * info_.logical_tile_size) - static_cast<int32_t>(info_.border_px);
    tp.tile_blocks_x = phys_tile_blocks_;
    tp.tile_blocks_y = phys_tile_blocks_;
    tp.dst_block_offset_x = 0;
    tp.dst_block_offset_y = 0;
    tp.dst_row_stride_blocks = phys_tile_blocks_;
    tp.format_override = info_.format;
    tp.backend = resolved;
    tp.use_bc7_hints = req.use_bc7_hints;
    decompressor.cmdDecompressTileToBlocks(cmd, ds, asset, tp);

    // 2. Barrier: scratch buffer compute write -> transfer read, cache image -> TRANSFER_DST
    VkBufferMemoryBarrier bmb{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
    bmb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    bmb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    bmb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bmb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bmb.buffer = tile_block_scratch_.buffer;
    bmb.offset = 0;
    bmb.size = tile_block_scratch_.size;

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
    VkBufferImageCopy region{};
    region.bufferOffset = 0;
    region.bufferRowLength = phys_tile_px_;
    region.bufferImageHeight = phys_tile_px_;
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageOffset = {static_cast<int32_t>(out_slot.physical_px_x),
                          static_cast<int32_t>(out_slot.physical_px_y), 0};
    region.imageExtent = {phys_tile_px_, phys_tile_px_, 1};
    vk.vkCmdCopyBufferToImage(cmd, tile_block_scratch_.buffer, cache_image_.image,
                              VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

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

    if (qp) {
        vk.vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
    }
    vk.vkEndCommandBuffer(cmd);

    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    vk.vkQueueSubmit(async_compute_queue, 1, &si, VK_NULL_HANDLE);
    vk.vkQueueWaitIdle(async_compute_queue);
    image_initialized_ = true;

    if (qp && out_gpu_us) {
        uint64_t ts[2]{};
        vk.vkGetQueryPoolResults(dev, qp, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                                 VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        *out_gpu_us = static_cast<double>(ts[1] - ts[0]) *
                      static_cast<double>(rt_->capabilities().timestamp_period_ns) * 1e-3;
        vk.vkDestroyQueryPool(dev, qp, nullptr);
    }

    vk.vkFreeCommandBuffers(dev, cmd_pool, 1, &cmd);
    decompressor.freeSet(ds);
    return true;
}

} // namespace cyntc::runtime
