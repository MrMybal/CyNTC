#include "trainer_internal.hpp"
#include "gpu/gpu_device.hpp"
#include <cyntc/core/bc7_hints.hpp>

#include <cynnl/vk/allocator.hpp>
#include <cynnl/vk/buffer.hpp>
#include <cynnl/vk/compute_kernel.hpp>
#include <cynnl/vk/context.hpp>
#include <cynnl/vk/submit.hpp>

#include "bc7_hints_spv.hpp"

#include <algorithm>
#include <array>
#include <string>
#include <utility>
#include <vector>

namespace cyntc::detail {

namespace {

struct GpuBc7HintPC {
    uint32_t width;
    uint32_t height;
    uint32_t blocks_x;
    uint32_t blocks_y;
    uint32_t src_channels;
    uint32_t first_channel;
    uint32_t channel_count;
    uint32_t reserved;
};

} // namespace

bool computeBc7HintsGpuVulkan(
    const PreparedTrainingData& prep,
    cyntc::Bc7HintsTable& out_table) {
    using namespace cynnl::vk;

    DeviceRequirementsRequest request{};
    request.dp4a = false;
    request.coopMat = false;
    request.coopVec = false;
    request.floatAtomics = false;
    request.pushDescriptor = true;
    request.subgroupSizeControl = false;
    request.bufferDeviceAddress = false;
    std::string err;
    auto vkdev = EncoderVkDevice::create("CyNTC-Bc7Hints", request, err);
    if (!vkdev) return false;
    const VkContext& ctx = vkdev->ctx();

    // Scope: every CyNNL object is released before the device.
    bool ok = true;
    {
        auto submit_r = SubmitContext::create(ctx, vkdev->queue());
        if (!submit_r.ok()) return false;
        SubmitContext submit = std::move(submit_r.value());

        ComputeKernelDesc kd{};
        kd.spirv = cyntc::shaders::getBc7HintsSpv();
        kd.entryPoint = "mainBc7Hints";
        kd.storageBufferCount = 2;
        kd.pushConstantBytes = sizeof(GpuBc7HintPC);
        auto kernel_r = ComputeKernel::create(ctx, kd);
        if (!kernel_r.ok()) return false;
        ComputeKernel kernel = std::move(kernel_r.value());

        DescriptorArenaDesc ad{};
        ad.frameSlots = 1;
        auto arena_r = DescriptorArena::create(ctx, ad);
        if (!arena_r.ok()) return false;
        DescriptorArena arena = std::move(arena_r.value());

        auto alloc_r = DeviceAllocator::create(ctx);
        if (!alloc_r.ok()) return false;
        DeviceAllocator allocator = std::move(alloc_r.value());

        // Host-visible buffers: uploadHost/downloadHost go through the allocator's persistent mapping.
        const auto host_flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        out_table.entries.clear();
        out_table.payload.clear();

    for (uint32_t ti = 0; ok && ti < prep.texture_descs.size(); ++ti) {
        const auto& td = prep.texture_descs[ti];
        if (static_cast<DesktopFormat>(td.desktop_format) != DesktopFormat::BC7) continue;

        for (uint32_t m = 0; ok && m < prep.num_mips; ++m) {
            const auto& mi = prep.mips[m];
            const uint32_t bx = (mi.width + 3u) / 4u;
            const uint32_t by = (mi.height + 3u) / 4u;
            const uint32_t num_blocks = bx * by;

            const VkDeviceSize src_bytes = static_cast<VkDeviceSize>(mi.width) * mi.height * prep.num_channels * sizeof(float);
            // The shader writes one uint per block (mode/partition hint in the low byte).
            const VkDeviceSize dst_bytes = static_cast<VkDeviceSize>(num_blocks) * sizeof(uint32_t);

            auto src_r = GpuBuffer::createSuballocated(ctx, allocator, src_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_flags);
            auto dst_r = GpuBuffer::createSuballocated(ctx, allocator, dst_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_flags);
            if (!src_r.ok() || !dst_r.ok()) {
                ok = false;
                break;
            }
            auto src_buf = std::move(src_r.value());
            auto dst_buf = std::move(dst_r.value());

            if (!src_buf.uploadHost(prep.target_pixels.data() + mi.target_float_offset, src_bytes).ok()) {
                ok = false;
                break;
            }

            GpuBc7HintPC pc{};
            pc.width = mi.width;
            pc.height = mi.height;
            pc.blocks_x = bx;
            pc.blocks_y = by;
            pc.src_channels = prep.num_channels;
            pc.first_channel = td.first_channel;
            pc.channel_count = td.channel_count;

            const std::array<BufferSlice, 2> bufs = {src_buf.slice(), dst_buf.slice()};
            arena.beginFrame(0); // the previous dispatch has completed (waited below)
            cynnl::Status rec = cynnl::Status::success();
            auto ticket = submit.submitAsync([&](VkCommandBuffer cmd) {
                rec = kernel.bind(cmd, bufs, &pc, sizeof(pc), &arena, BindingHint::Transient);
                if (!rec.ok()) return;
                kernel.dispatch(cmd, (bx + 7u) / 8u, (by + 7u) / 8u, 1u);
                ctx.barrierToHost(cmd);
            });
            ok = ticket.ok() && rec.ok() && submit.wait(ticket.value()).ok();

            std::vector<uint32_t> raw(num_blocks);
            if (ok) {
                ok = dst_buf.downloadHost(raw.data(), dst_bytes).ok();
            }
            if (ok) {
                const uint32_t aligned_off = static_cast<uint32_t>((out_table.payload.size() + 3u) & ~3u);
                out_table.payload.resize(aligned_off, 0xFFu);

                CntcBc7HintEntry entry{};
                entry.texture_index = static_cast<uint16_t>(ti);
                entry.mip_level = static_cast<uint16_t>(m);
                entry.blocks_x = bx;
                entry.blocks_y = by;
                entry.byte_offset = aligned_off;
                out_table.entries.push_back(entry);

                for (uint32_t b = 0; b < num_blocks; ++b) {
                    out_table.payload.push_back(static_cast<uint8_t>(raw[b] & 0xFFu));
                }
            }
        }
    }
    }

    return ok;
}

} // namespace cyntc::detail
