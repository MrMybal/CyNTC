#include "vk_test_context.hpp"
#include <cyntc/core/container.hpp>
#include <cyntc/encode/encoder.hpp>
#include <cyntc/runtime/mode_a.hpp>
#include <cyntc/runtime/svt_cache.hpp>
#include <cyntc/runtime/tile_decompressor.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <string>
#include <tuple>
#include <vector>

namespace {

cyntc::FloatImage makeBenchTexture(uint32_t w, uint32_t h, float seed_phase, uint32_t channels = 4) {
    cyntc::FloatImage img{w, h, channels, std::vector<float>(static_cast<size_t>(w) * h * channels)};
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(w);
            const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(h);
            const float f1 = 0.5f + 0.5f * std::sin(24.0f * u + seed_phase) * std::cos(24.0f * v);
            const float f2 = 0.5f + 0.5f * std::sin(48.0f * std::hypot(u - 0.5f, v - 0.5f) + seed_phase);
            const size_t i = (static_cast<size_t>(y) * w + x) * channels;
            if (channels >= 1) img.pixels[i + 0] = 0.15f + 0.75f * f1;
            if (channels >= 2) img.pixels[i + 1] = 0.15f + 0.75f * f2;
            if (channels >= 3) img.pixels[i + 2] = 0.20f + 0.65f * (0.5f * u + 0.5f * v);
            if (channels >= 4) img.pixels[i + 3] = 1.0f;
        }
    }
    return img;
}

double benchmarkModeA(
    cyntc::test::VkTestContext& ctx,
    const cyntc::runtime::ModeAPipeline& pipe,
    const cyntc::runtime::GpuAsset& gpu_asset,
    uint32_t width,
    uint32_t height,
    uint32_t out_stride,
    cyntc::runtime::ModeABackend backend,
    bool use_optimal_layout,
    uint32_t warmup_iters,
    uint32_t timed_iters) {
    const VkDeviceSize out_bytes = static_cast<VkDeviceSize>(width) * height * out_stride * sizeof(float);
    cyntc::runtime::GpuBuffer out_buf{};
    if (!ctx.runtime.createBuffer(out_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, out_buf)) {
        return -1.0;
    }

    // For CoopVec RowMajor comparison when asset has optimal layout, temporarily construct a view with RowMajor
    cyntc::runtime::GpuAsset view_asset = gpu_asset;
    if (!use_optimal_layout) {
        view_asset.coopvec_optimal_layout = false;
    }

    const bool use_cv = (backend == cyntc::runtime::ModeABackend::CoopVec);
    VkDescriptorSet ds = pipe.allocateAndUpdateSet(view_asset, out_buf.buffer, use_cv);

    VkQueryPoolCreateInfo qpci{};
    qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpci.queryCount = 2;
    VkQueryPool qp = VK_NULL_HANDLE;
    vkCreateQueryPool(ctx.device, &qpci, nullptr, &qp);

    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = ctx.command_pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    vkAllocateCommandBuffers(ctx.device, &cbai, &cmd);

    cyntc::runtime::ModeADispatchParams dp{width, height, 0, out_stride, backend, use_optimal_layout};

    auto runOnce = [&](bool record_ts) {
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &bi);
        if (record_ts) {
            vkCmdResetQueryPool(cmd, qp, 0, 2);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
        }
        pipe.cmdDispatch(cmd, ds, dp);
        if (record_ts) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
        vkEndCommandBuffer(cmd);
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        vkQueueSubmit(ctx.compute_queue, 1, &si, VK_NULL_HANDLE);
        vkQueueWaitIdle(ctx.compute_queue);
    };

    for (uint32_t i = 0; i < warmup_iters; ++i) runOnce(false);
    double sum_ms = 0.0;
    const double period_ms = static_cast<double>(ctx.runtime.capabilities().timestamp_period_ns) * 1e-6;
    for (uint32_t i = 0; i < timed_iters; ++i) {
        runOnce(true);
        uint64_t ts[2]{};
        vkGetQueryPoolResults(ctx.device, qp, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                              VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        sum_ms += static_cast<double>(ts[1] - ts[0]) * period_ms;
    }

    vkFreeCommandBuffers(ctx.device, ctx.command_pool, 1, &cmd);
    vkDestroyQueryPool(ctx.device, qp, nullptr);
    pipe.freeSet(ds);
    ctx.runtime.destroyBuffer(out_buf);
    return sum_ms / static_cast<double>(timed_iters);
}

double benchmarkModeBTileUs(
    cyntc::test::VkTestContext& ctx,
    const cyntc::runtime::TileDecompressor& decomp,
    const cyntc::runtime::GpuAsset& gpu_asset,
    uint32_t tile_px,
    uint32_t border_px,
    cyntc::DesktopFormat fmt,
    cyntc::ArmFormat arm_fmt,
    cyntc::runtime::ModeABackend backend,
    bool use_hints,
    uint32_t iters) {
    const bool is_arm = (arm_fmt != cyntc::ArmFormat::None);
    const uint32_t blk_dim = (arm_fmt == cyntc::ArmFormat::ASTC_6x6) ? 6u : 4u;
    const uint32_t total_px = tile_px + 2u * border_px;
    const uint32_t bx = (total_px + blk_dim - 1u) / blk_dim;
    const uint32_t by = (total_px + blk_dim - 1u) / blk_dim;
    const uint32_t bsz = is_arm ? cyntc::runtime::blockByteSize(arm_fmt) : cyntc::runtime::blockByteSize(fmt);

    cyntc::runtime::GpuBuffer out_buf{};
    if (!ctx.runtime.createBuffer(static_cast<VkDeviceSize>(bx) * by * bsz,
                                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, out_buf)) {
        return -1.0;
    }

    const bool use_cm = (decomp.resolveBackend(backend, arm_fmt == cyntc::ArmFormat::ASTC_6x6) == cyntc::runtime::ModeABackend::CoopMat);
    VkDescriptorSet ds = decomp.allocateAndUpdateSet(gpu_asset, out_buf.buffer, use_cm);

    VkQueryPoolCreateInfo qpci{};
    qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpci.queryCount = 2;
    VkQueryPool qp = VK_NULL_HANDLE;
    vkCreateQueryPool(ctx.device, &qpci, nullptr, &qp);

    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = ctx.async_command_pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    vkAllocateCommandBuffers(ctx.device, &cbai, &cmd);

    cyntc::runtime::TileDecompressParams tp{};
    tp.tile_origin_px_x = -static_cast<int32_t>(border_px);
    tp.tile_origin_px_y = -static_cast<int32_t>(border_px);
    tp.tile_blocks_x = bx;
    tp.tile_blocks_y = by;
    tp.format_override = fmt;
    tp.arm_format_override = arm_fmt;
    tp.backend = backend;
    tp.use_bc7_hints = use_hints;

    auto runOnce = [&](bool record_ts) {
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &bi);
        if (record_ts) {
            vkCmdResetQueryPool(cmd, qp, 0, 2);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
        }
        decomp.cmdDecompressTileToBlocks(cmd, ds, gpu_asset, tp);
        if (record_ts) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
        vkEndCommandBuffer(cmd);
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        vkQueueSubmit(ctx.async_compute_queue, 1, &si, VK_NULL_HANDLE);
        vkQueueWaitIdle(ctx.async_compute_queue);
    };

    for (uint32_t i = 0; i < 4; ++i) runOnce(false);
    double sum_us = 0.0;
    const double period_us = static_cast<double>(ctx.runtime.capabilities().timestamp_period_ns) * 1e-3;
    for (uint32_t i = 0; i < iters; ++i) {
        runOnce(true);
        uint64_t ts[2]{};
        vkGetQueryPoolResults(ctx.device, qp, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                              VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        sum_us += static_cast<double>(ts[1] - ts[0]) * period_us;
    }

    vkFreeCommandBuffers(ctx.device, ctx.async_command_pool, 1, &cmd);
    vkDestroyQueryPool(ctx.device, qp, nullptr);
    decomp.freeSet(ds);
    ctx.runtime.destroyBuffer(out_buf);
    return sum_us / static_cast<double>(iters);
}

double benchmarkModeBMultiPbrUs(
    cyntc::test::VkTestContext& ctx,
    const cyntc::runtime::TileDecompressor& decomp,
    const cyntc::runtime::GpuAsset& gpu_asset,
    uint32_t tile_px,
    uint32_t border_px,
    cyntc::runtime::ModeABackend backend,
    uint32_t iters) {
    const uint32_t total_px = tile_px + 2u * border_px;
    const uint32_t bx = (total_px + 3u) / 4u;
    const uint32_t by = (total_px + 3u) / 4u;
    const uint32_t n = static_cast<uint32_t>(gpu_asset.textures.size());

    std::vector<cyntc::runtime::GpuBuffer> bufs(n);
    std::vector<VkBuffer> handles(n);
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t bsz = cyntc::runtime::blockByteSize(static_cast<cyntc::DesktopFormat>(gpu_asset.textures[i].desktop_format));
        ctx.runtime.createBuffer(static_cast<VkDeviceSize>(bx) * by * bsz,
                                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, bufs[i]);
        handles[i] = bufs[i].buffer;
    }

    const bool use_cm = (decomp.resolveBackend(backend, false) == cyntc::runtime::ModeABackend::CoopMat);
    VkDescriptorSet ds = decomp.allocateAndUpdateMultiSet(gpu_asset, handles, use_cm);

    VkQueryPoolCreateInfo qpci{};
    qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpci.queryCount = 2;
    VkQueryPool qp = VK_NULL_HANDLE;
    vkCreateQueryPool(ctx.device, &qpci, nullptr, &qp);

    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = ctx.async_command_pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    vkAllocateCommandBuffers(ctx.device, &cbai, &cmd);

    cyntc::runtime::TileMultiOutputParams mp{};
    mp.tile_origin_px_x = -static_cast<int32_t>(border_px);
    mp.tile_origin_px_y = -static_cast<int32_t>(border_px);
    mp.tile_blocks_x = bx;
    mp.tile_blocks_y = by;
    mp.backend = backend;
    mp.outputs.resize(n);
    for (uint32_t i = 0; i < n; ++i) {
        mp.outputs[i].texture_index = i;
        mp.outputs[i].use_bc7_hints = true;
    }

    auto runOnce = [&](bool record_ts) {
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &bi);
        if (record_ts) {
            vkCmdResetQueryPool(cmd, qp, 0, 2);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
        }
        decomp.cmdDecompressTileMultiOutput(cmd, ds, gpu_asset, mp);
        if (record_ts) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
        vkEndCommandBuffer(cmd);
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        vkQueueSubmit(ctx.async_compute_queue, 1, &si, VK_NULL_HANDLE);
        vkQueueWaitIdle(ctx.async_compute_queue);
    };

    for (uint32_t i = 0; i < 4; ++i) runOnce(false);
    double sum_us = 0.0;
    const double period_us = static_cast<double>(ctx.runtime.capabilities().timestamp_period_ns) * 1e-3;
    for (uint32_t i = 0; i < iters; ++i) {
        runOnce(true);
        uint64_t ts[2]{};
        vkGetQueryPoolResults(ctx.device, qp, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                              VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        sum_us += static_cast<double>(ts[1] - ts[0]) * period_us;
    }

    vkFreeCommandBuffers(ctx.device, ctx.async_command_pool, 1, &cmd);
    vkDestroyQueryPool(ctx.device, qp, nullptr);
    decomp.freeSet(ds);
    for (auto& b : bufs) ctx.runtime.destroyBuffer(b);
    return sum_us / static_cast<double>(iters);
}

double benchmarkModeCFullMs(
    cyntc::test::VkTestContext& ctx,
    const cyntc::runtime::TileDecompressor& decomp,
    const cyntc::runtime::GpuAsset& gpu_asset,
    cyntc::DesktopFormat fmt,
    cyntc::runtime::ModeABackend backend,
    bool use_hints,
    uint32_t out_w,
    uint32_t out_h,
    uint32_t iters) {
    cyntc::runtime::FullDecompressOptions opts{};
    opts.format_override = fmt;
    opts.backend = backend;
    opts.use_bc7_hints = use_hints;
    opts.output_width = out_w;
    opts.output_height = out_h;

    {
        cyntc::runtime::GpuCompressedImage img{};
        if (!decomp.decompressFullTextureToImage(gpu_asset, opts, ctx.async_compute_queue, ctx.async_command_pool, img)) return -1.0;
        ctx.runtime.destroyCompressedImage(img);
    }

    double sum_ms = 0.0;
    for (uint32_t i = 0; i < iters; ++i) {
        cyntc::runtime::GpuCompressedImage img{};
        double ms = 0.0;
        decomp.decompressFullTextureToImage(gpu_asset, opts, ctx.async_compute_queue, ctx.async_command_pool, img, &ms);
        sum_ms += ms;
        ctx.runtime.destroyCompressedImage(img);
    }
    return sum_ms / static_cast<double>(iters);
}

double benchmarkModeCPackMs(
    cyntc::test::VkTestContext& ctx,
    const cyntc::runtime::TileDecompressor& decomp,
    const cyntc::runtime::GpuAsset& gpu_asset,
    cyntc::runtime::ModeABackend backend,
    uint32_t out_w,
    uint32_t out_h,
    uint32_t iters) {
    cyntc::runtime::FullMultiDecompressOptions opts{};
    opts.backend = backend;
    opts.output_width = out_w;
    opts.output_height = out_h;
    opts.use_bc7_hints = false;

    {
        std::vector<cyntc::runtime::GpuCompressedImage> imgs;
        if (!decomp.decompressFullPackToImages(gpu_asset, opts, ctx.async_compute_queue, ctx.async_command_pool, imgs)) return -1.0;
        for (auto& img : imgs) ctx.runtime.destroyCompressedImage(img);
    }

    double sum_ms = 0.0;
    for (uint32_t i = 0; i < iters; ++i) {
        std::vector<cyntc::runtime::GpuCompressedImage> imgs;
        double ms = 0.0;
        decomp.decompressFullPackToImages(gpu_asset, opts, ctx.async_compute_queue, ctx.async_command_pool, imgs, &ms);
        sum_ms += ms;
        for (auto& img : imgs) ctx.runtime.destroyCompressedImage(img);
    }
    return sum_ms / static_cast<double>(iters);
}

} // namespace

int main(int argc, char** argv) {
    bool quick_mode = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--quick") == 0) quick_mode = true;
    }

    cyntc::test::VkTestContext ctx;
    std::string err;
    if (!ctx.init(&err)) {
        std::cerr << "Failed to initialize Vulkan context: " << err << "\n";
        return 1;
    }

    cyntc::runtime::ModeAPipeline mode_a;
    cyntc::runtime::TileDecompressor decomp;
    if (!mode_a.init(ctx.runtime, &err) || !decomp.init(ctx.runtime, &err)) {
        std::cerr << "Pipeline init failed: " << err << "\n";
        return 1;
    }

    const auto& caps = ctx.runtime.capabilities();
    const bool has_dp4a = mode_a.supportsBackend(cyntc::runtime::ModeABackend::Dp4a);
    const bool has_cv   = mode_a.supportsBackend(cyntc::runtime::ModeABackend::CoopVec);
    const bool has_cv_opt = caps.supports_coop_vec_optimal_layout;
    const bool has_cm   = decomp.supportsBackend(cyntc::runtime::ModeABackend::CoopMat);

    VkPhysicalDeviceProperties dev_props{};
    vkGetPhysicalDeviceProperties(ctx.physical_device, &dev_props);
    const bool is_igpu_or_cpu =
        (dev_props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) ||
        (dev_props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU);
    if (is_igpu_or_cpu) {
        quick_mode = true; // TDR-safe bounds (< 200 ms per dispatch on Windows WDDM)
    }

    const uint32_t ma_warm  = quick_mode ? 1u : 4u;
    const uint32_t ma_iters = quick_mode ? 2u : 15u;
    const uint32_t mb_iters = quick_mode ? 4u : 25u;
    const uint32_t mc_iters = quick_mode ? 1u : 4u;

    std::cout << std::unitbuf;
    std::cout << "============================================================================\n";
    std::cout << "  CyNTC (CyNNL-Powered) Full Benchmark Suite - Vulkan Timestamp Queries\n";
    std::cout << "  Device        : " << ctx.device_name << "\n";
    std::cout << "  Async Compute : " << (ctx.has_dedicated_async_compute ? "Dedicated Queue" : "Shared Queue") << "\n";
    std::cout << "  Backends      : FP16=YES | DP4a=" << (has_dp4a ? "YES" : "NO")
              << " | CoopMat=" << (has_cm ? "YES" : "NO")
              << " | CoopVec=" << (has_cv ? "YES" : "NO")
              << " (InferencingOptimal=" << (has_cv_opt ? "YES" : "NO") << ")\n";
    std::cout << "  Subgroup      : default=" << caps.subgroup_size
              << " [" << caps.min_subgroup_size << ".." << caps.max_subgroup_size
              << "] | HW-AtomicF32=" << (caps.supports_float32_atomic_add ? "YES" : "NO") << "\n";
    std::cout << "============================================================================\n\n";
    std::cout << std::fixed << std::setprecision(2);

    // =========================================================================
    // 1. Preset Compact / GameBalanced on 2K (2048x2048) RGBA & 3-Map PBR Pack
    // =========================================================================
    if (!quick_mode) {
    std::cout << "--- [1] Preset Compact (GameBalanced) on 2K (2048x2048) ---\n";
    {
        const uint32_t W = 2048, H = 2048;
        const auto alb_2k = makeBenchTexture(W, H, 0.0f, 4);
        const auto nrm_2k = makeBenchTexture(W, H, 1.7f, 2);
        const auto orm_2k = makeBenchTexture(W, H, 3.1f, 3);

        // 1A: Single 2K RGBA
        {
            cyntc::EncodeConfig c{};
            c.backend = quick_mode ? cyntc::EncodeBackend::Cpu : cyntc::EncodeBackend::Gpu;
            c.preset = cyntc::QualityPreset::Compact;
            c.profile = cyntc::MlpProfile::Tiny32;
            c.num_steps = quick_mode ? 400u : 1200u;
            c.max_mips = 1;
            c.textures = {{"albedo", {}, 4, cyntc::ColorSpace::Linear, cyntc::DesktopFormat::BC7, cyntc::ArmFormat::ASTC_4x4}};

            cyntc::CntcAsset asset{};
            const auto rep = cyntc::encodeTextures(c, {alb_2k}, asset);
            if (rep.ok) {
                std::vector<uint8_t> raw_bytes, comp_bytes;
                asset.header.flags &= ~cyntc::kFileFlagCompressedChunks;
                cyntc::serializeAsset(asset, raw_bytes);
                asset.header.flags |= cyntc::kFileFlagCompressedChunks;
                cyntc::serializeAsset(asset, comp_bytes);
                const double raw_bpp  = (raw_bytes.size() * 8.0) / (static_cast<double>(W) * H);
                const double disk_bpp = (comp_bytes.size() * 8.0) / (static_cast<double>(W) * H);
                std::cout << "  2K RGBA (Tiny32 Compact)     : PSNR FP32=" << rep.mip0_metrics_fp32.psnr_db
                          << " dB | DP4a=" << rep.mip0_metrics_dp4a.psnr_db << " dB | SSIM=" << rep.mip0_metrics_fp32.ssim
                          << "\n    Size: raw=" << (raw_bytes.size() / 1024.0) << " KB (" << raw_bpp << " bpp, "
                          << (8.0 / raw_bpp) << "x vs BC7/ASTC4) | LZ77 disk=" << (comp_bytes.size() / 1024.0)
                          << " KB (" << disk_bpp << " bpp, " << (8.0 / disk_bpp) << "x) | Enc=" << rep.encode_time_ms << " ms\n";
            }
        }

        // 1B: 2K 3-Map PBR Pack (Albedo BC7 + Normal BC5 + ORM BC1 = 9 channels, 20 bpp Desktop / 24 bpp ASTC4)
        {
            cyntc::EncodeConfig c{};
            c.backend = quick_mode ? cyntc::EncodeBackend::Cpu : cyntc::EncodeBackend::Gpu;
            c.preset = cyntc::QualityPreset::Compact;
            c.profile = cyntc::MlpProfile::Standard64;
            c.num_steps = quick_mode ? 400u : 1500u;
            c.max_mips = 1;
            c.textures = {
                {"albedo", {}, 4, cyntc::ColorSpace::Linear, cyntc::DesktopFormat::BC7, cyntc::ArmFormat::ASTC_4x4},
                {"normal", {}, 2, cyntc::ColorSpace::NormalXY, cyntc::DesktopFormat::BC5, cyntc::ArmFormat::ASTC_4x4},
                {"orm",    {}, 3, cyntc::ColorSpace::Linear, cyntc::DesktopFormat::BC1, cyntc::ArmFormat::ASTC_4x4},
            };

            cyntc::CntcAsset asset{};
            const auto rep = cyntc::encodeTextures(c, {alb_2k, nrm_2k, orm_2k}, asset);
            if (rep.ok) {
                std::vector<uint8_t> raw_bytes, comp_bytes;
                asset.header.flags &= ~cyntc::kFileFlagCompressedChunks;
                cyntc::serializeAsset(asset, raw_bytes);
                asset.header.flags |= cyntc::kFileFlagCompressedChunks;
                cyntc::serializeAsset(asset, comp_bytes);
                const double raw_bpp  = (raw_bytes.size() * 8.0) / (static_cast<double>(W) * H);
                const double disk_bpp = (comp_bytes.size() * 8.0) / (static_cast<double>(W) * H);
                std::cout << "  2K PBR 3-Map (Std64 Compact) : PSNR FP32=" << rep.mip0_metrics_fp32.psnr_db
                          << " dB | DP4a=" << rep.mip0_metrics_dp4a.psnr_db << " dB | SSIM=" << rep.mip0_metrics_fp32.ssim
                          << "\n    Size: raw=" << (raw_bytes.size() / 1024.0) << " KB (" << raw_bpp << " bpp, "
                          << (20.0 / raw_bpp) << "x vs BC7+BC5+BC1 | " << (24.0 / raw_bpp) << "x vs 3x ASTC4)"
                          << "\n    LZ77 disk=" << (comp_bytes.size() / 1024.0) << " KB (" << disk_bpp << " bpp, "
                          << (20.0 / disk_bpp) << "x Desktop | " << (24.0 / disk_bpp) << "x ARM) | Enc=" << rep.encode_time_ms << " ms\n\n";
            }
        }
    }
    }

    // =========================================================================
    // 2. Mode A & Mode B Benchmarks (Tiny32 RGBA & Standard64 3-Map PBR Pack)
    // =========================================================================
    const auto tex_albedo = makeBenchTexture(512, 512, 0.0f, 4);
    const auto tex_norm   = makeBenchTexture(512, 512, 1.7f, 2);
    const auto tex_orm    = makeBenchTexture(512, 512, 3.1f, 3);

    struct BenchCase {
        std::string label;
        cyntc::EncodeConfig cfg;
        std::vector<cyntc::FloatImage> inputs;
        bool is_pbr_pack;
    };

    std::vector<BenchCase> cases;
    {
        cyntc::EncodeConfig c{};
        c.backend = quick_mode ? cyntc::EncodeBackend::Cpu : cyntc::EncodeBackend::Gpu;
        c.profile = cyntc::MlpProfile::Tiny32;
        c.grid0_channels = 4; c.grid1_channels = 4; c.pos_encoding_dims = 8;
        c.num_steps = quick_mode ? 100u : 300u; c.batch_size = quick_mode ? 2048u : 8192u;
        c.max_mips = 4; c.generate_mipmaps = true; c.generate_bc7_hints = true;
        c.textures = {{"albedo", {}, 4, cyntc::ColorSpace::Linear, cyntc::DesktopFormat::BC7, cyntc::ArmFormat::ASTC_4x4}};
        cases.push_back({"RGBA-4ch / Tiny32 (512x512, 4 mips)", c, {tex_albedo}, false});
    }
    {
        cyntc::EncodeConfig c{};
        c.backend = quick_mode ? cyntc::EncodeBackend::Cpu : cyntc::EncodeBackend::Gpu;
        c.profile = cyntc::MlpProfile::Standard64;
        c.grid0_channels = 8; c.grid1_channels = 8; c.pos_encoding_dims = 16;
        c.num_steps = quick_mode ? 100u : 300u; c.batch_size = quick_mode ? 2048u : 8192u;
        c.max_mips = 4; c.generate_mipmaps = true; c.generate_bc7_hints = true;
        c.textures = {
            {"albedo", {}, 4, cyntc::ColorSpace::Linear, cyntc::DesktopFormat::BC7, cyntc::ArmFormat::ASTC_4x4},
            {"normal", {}, 2, cyntc::ColorSpace::NormalXY, cyntc::DesktopFormat::BC5, cyntc::ArmFormat::ASTC_4x4},
            {"orm",    {}, 3, cyntc::ColorSpace::Linear, cyntc::DesktopFormat::BC1, cyntc::ArmFormat::ASTC_4x4},
        };
        cases.push_back({"PBR 3-Map (9ch) / Standard64 (512x512, 4 mips)", c, {tex_albedo, tex_norm, tex_orm}, true});
    }

    for (const auto& bc : cases) {
        std::cout << "--- [2] Case: " << bc.label << " ---\n";
        cyntc::CntcAsset asset{};
        const auto rep = cyntc::encodeTextures(bc.cfg, bc.inputs, asset);
        if (!rep.ok) { std::cerr << "Encode failed: " << rep.error << "\n"; continue; }

        cyntc::runtime::GpuAsset gpu_asset{};
        if (!ctx.runtime.uploadAsset(asset, ctx.compute_queue, ctx.command_pool, gpu_asset, true, &err)) continue;

        // Mode A: FP16 vs DP4a vs CoopVec RowMajor vs CoopVec InferencingOptimal
        // (TDR-safe: cap resolution on iGPU/CPU so each dispatch stays well below the 2s Windows WDDM limit)
        std::vector<std::tuple<const char*, uint32_t, uint32_t>> mode_a_res;
        if (is_igpu_or_cpu) {
            mode_a_res = {{"512x512", 512u, 512u}};
        } else {
            mode_a_res = {{"1440p", 2560u, 1440u}, {"4K   ", 3840u, 2160u}};
        }
        for (const auto& res : mode_a_res) {
            const uint32_t rw = std::get<1>(res), rh = std::get<2>(res);
            const double t_fp16 = benchmarkModeA(ctx, mode_a, gpu_asset, rw, rh, 4, cyntc::runtime::ModeABackend::Fp16, false, ma_warm, ma_iters);
            std::cout << "  [Mode A " << std::get<0>(res) << "] FP16=" << t_fp16 << " ms";
            if (has_dp4a) {
                std::cout << " | DP4a=" << benchmarkModeA(ctx, mode_a, gpu_asset, rw, rh, 4, cyntc::runtime::ModeABackend::Dp4a, false, ma_warm, ma_iters) << " ms";
            }
            if (has_cv) {
                const double t_rm = benchmarkModeA(ctx, mode_a, gpu_asset, rw, rh, 4, cyntc::runtime::ModeABackend::CoopVec, false, ma_warm, ma_iters);
                std::cout << " | CoopVec(RowMaj)=" << t_rm << " ms";
                if (has_cv_opt) {
                    const double t_opt = benchmarkModeA(ctx, mode_a, gpu_asset, rw, rh, 4, cyntc::runtime::ModeABackend::CoopVec, true, ma_warm, ma_iters);
                    std::cout << " | CoopVec(InfOpt)=" << t_opt << " ms (" << (t_rm / std::max(t_opt, 1e-4)) << "x)";
                }
            }
            std::cout << "\n";
        }

        // Mode B SVT tiles (128x128+4px & 256x256+4px): DP4a vs CoopMat, including ASTC 6x6 CoopMat!
        const std::vector<uint32_t> tile_sizes = is_igpu_or_cpu ? std::vector<uint32_t>{128u} : std::vector<uint32_t>{128u, 256u};
        for (uint32_t ts : tile_sizes) {
            if (has_dp4a) {
                std::cout << "  [Mode B " << ts << "x" << ts << "+4px | DP4a   ] "
                          << "BC1=" << benchmarkModeBTileUs(ctx, decomp, gpu_asset, ts, 4, cyntc::DesktopFormat::BC1, cyntc::ArmFormat::None, cyntc::runtime::ModeABackend::Dp4a, false, mb_iters) << " us | "
                          << "BC5=" << benchmarkModeBTileUs(ctx, decomp, gpu_asset, ts, 4, cyntc::DesktopFormat::BC5, cyntc::ArmFormat::None, cyntc::runtime::ModeABackend::Dp4a, false, mb_iters) << " us | "
                          << "BC7(h)=" << benchmarkModeBTileUs(ctx, decomp, gpu_asset, ts, 4, cyntc::DesktopFormat::BC7, cyntc::ArmFormat::None, cyntc::runtime::ModeABackend::Dp4a, true, mb_iters) << " us | "
                          << "ASTC4=" << benchmarkModeBTileUs(ctx, decomp, gpu_asset, ts, 4, cyntc::DesktopFormat::None, cyntc::ArmFormat::ASTC_4x4, cyntc::runtime::ModeABackend::Dp4a, false, mb_iters) << " us | "
                          << "ASTC6=" << benchmarkModeBTileUs(ctx, decomp, gpu_asset, ts, 4, cyntc::DesktopFormat::None, cyntc::ArmFormat::ASTC_6x6, cyntc::runtime::ModeABackend::Dp4a, false, mb_iters) << " us\n";
            }
            if (has_cm) {
                std::cout << "  [Mode B " << ts << "x" << ts << "+4px | CoopMat] "
                          << "BC1=" << benchmarkModeBTileUs(ctx, decomp, gpu_asset, ts, 4, cyntc::DesktopFormat::BC1, cyntc::ArmFormat::None, cyntc::runtime::ModeABackend::CoopMat, false, mb_iters) << " us | "
                          << "BC5=" << benchmarkModeBTileUs(ctx, decomp, gpu_asset, ts, 4, cyntc::DesktopFormat::BC5, cyntc::ArmFormat::None, cyntc::runtime::ModeABackend::CoopMat, false, mb_iters) << " us | "
                          << "BC7(h)=" << benchmarkModeBTileUs(ctx, decomp, gpu_asset, ts, 4, cyntc::DesktopFormat::BC7, cyntc::ArmFormat::None, cyntc::runtime::ModeABackend::CoopMat, true, mb_iters) << " us | "
                          << "ASTC4=" << benchmarkModeBTileUs(ctx, decomp, gpu_asset, ts, 4, cyntc::DesktopFormat::None, cyntc::ArmFormat::ASTC_4x4, cyntc::runtime::ModeABackend::CoopMat, false, mb_iters) << " us | "
                          << "ASTC6=" << benchmarkModeBTileUs(ctx, decomp, gpu_asset, ts, 4, cyntc::DesktopFormat::None, cyntc::ArmFormat::ASTC_6x6, cyntc::runtime::ModeABackend::CoopMat, false, mb_iters) << " us\n";
            }
            if (bc.is_pbr_pack) {
                const auto b = has_cm ? cyntc::runtime::ModeABackend::CoopMat : cyntc::runtime::ModeABackend::Dp4a;
                const char* bname = has_cm ? "CoopMat" : "DP4a";
                const double us_fused = benchmarkModeBMultiPbrUs(ctx, decomp, gpu_asset, ts, 4, b, mb_iters);
                const double us_sep =
                    benchmarkModeBTileUs(ctx, decomp, gpu_asset, ts, 4, cyntc::DesktopFormat::BC7, cyntc::ArmFormat::None, b, true, mb_iters) +
                    benchmarkModeBTileUs(ctx, decomp, gpu_asset, ts, 4, cyntc::DesktopFormat::BC5, cyntc::ArmFormat::None, b, false, mb_iters) +
                    benchmarkModeBTileUs(ctx, decomp, gpu_asset, ts, 4, cyntc::DesktopFormat::BC1, cyntc::ArmFormat::None, b, false, mb_iters);
                std::cout << "  [Mode B PBR 3-Map " << ts << "x" << ts << "+4px | " << bname << "] "
                          << "1-Pass Fused=" << us_fused << " us vs 3-Pass=" << us_sep
                          << " us (" << (us_sep / std::max(us_fused, 1e-3)) << "x speedup!)\n";
            }
        }
        std::cout << "\n";
        ctx.runtime.destroyAsset(gpu_asset);
    }

    // =========================================================================
    // 3. Mode C: Full VRAM (4K on dGPU, 1K TDR-safe on iGPU/CPU) + 1-Pass PBR 3-Map + Dynamic Upscale
    // =========================================================================
    const uint32_t mc_w = is_igpu_or_cpu ? 1024u : 3840u;
    const uint32_t mc_h = is_igpu_or_cpu ? 1024u : 2160u;
    std::cout << "--- [3] Mode C Full VRAM (" << mc_w << "x" << mc_h << ", 6 mips) & Dynamic Upscale ---\n";
    {
        // 3A: Single Texture (Tiny32 & Standard64) + Dynamic Upscale
        for (const auto prof : {cyntc::MlpProfile::Tiny32, cyntc::MlpProfile::Standard64}) {
            cyntc::EncodeConfig c{};
            c.backend = cyntc::EncodeBackend::Cpu;
            c.profile = prof;
            c.grid0_channels = (prof == cyntc::MlpProfile::Tiny32) ? 4u : 8u;
            c.grid1_channels = (prof == cyntc::MlpProfile::Tiny32) ? 4u : 8u;
            c.pos_encoding_dims = (prof == cyntc::MlpProfile::Tiny32) ? 8u : 16u;
            c.num_steps = 40; c.batch_size = 1024;
            c.max_mips = 6; c.generate_mipmaps = true;
            c.textures = {{"albedo", {}, 4, cyntc::ColorSpace::Linear, cyntc::DesktopFormat::BC7, cyntc::ArmFormat::ASTC_4x4}};

            cyntc::CntcAsset asset{};
            if (!cyntc::encodeTextures(c, {tex_albedo}, asset).ok) continue;
            asset.header.width = 1024;
            asset.header.height = 1024;

            cyntc::runtime::GpuAsset gpu_1k{};
            if (!ctx.runtime.uploadAsset(asset, ctx.compute_queue, ctx.command_pool, gpu_1k, true, &err)) continue;

            double total_mpix = 0.0;
            for (uint32_t m = 0; m < gpu_1k.num_mips; ++m) {
                total_mpix += static_cast<double>(std::max(1u, mc_w >> m)) *
                              static_cast<double>(std::max(1u, mc_h >> m)) * 1e-6;
            }

            for (auto backend : {cyntc::runtime::ModeABackend::Dp4a, cyntc::runtime::ModeABackend::CoopMat}) {
                if (!decomp.supportsBackend(backend)) continue;
                if (quick_mode && backend == cyntc::runtime::ModeABackend::Dp4a && has_cm) continue;
                const char* btag = (backend == cyntc::runtime::ModeABackend::CoopMat) ? "CoopMat" : "DP4a   ";
                const double ms_bc1 = benchmarkModeCFullMs(ctx, decomp, gpu_1k, cyntc::DesktopFormat::BC1, backend, false, mc_w, mc_h, mc_iters);
                const double ms_bc5 = benchmarkModeCFullMs(ctx, decomp, gpu_1k, cyntc::DesktopFormat::BC5, backend, false, mc_w, mc_h, mc_iters);
                const double ms_bc7 = benchmarkModeCFullMs(ctx, decomp, gpu_1k, cyntc::DesktopFormat::BC7, backend, false, mc_w, mc_h, mc_iters);
                std::cout << "  [" << cyntc::toString(prof) << " | " << btag << "] "
                          << "BC1=" << ms_bc1 << " ms (" << (total_mpix / (ms_bc1 * 1e-3)) << " MPix/s) | "
                          << "BC5=" << ms_bc5 << " ms (" << (total_mpix / (ms_bc5 * 1e-3)) << " MPix/s) | "
                          << "BC7=" << ms_bc7 << " ms (" << (total_mpix / (ms_bc7 * 1e-3)) << " MPix/s)\n";
            }

            if (prof == cyntc::MlpProfile::Tiny32) {
                const auto b = has_cm ? cyntc::runtime::ModeABackend::CoopMat : cyntc::runtime::ModeABackend::Dp4a;
                if (is_igpu_or_cpu) {
                    const double ms_1k = benchmarkModeCFullMs(ctx, decomp, gpu_1k, cyntc::DesktopFormat::BC7, b, false, 1024, 1024, mc_iters);
                    std::cout << "  [Dynamic Upscale 512 -> 1K BC7] 1K(6 mips)=" << ms_1k << " ms\n";
                } else {
                    const double ms_2k = benchmarkModeCFullMs(ctx, decomp, gpu_1k, cyntc::DesktopFormat::BC7, b, false, 2048, 2048, mc_iters);
                    const double ms_4k = benchmarkModeCFullMs(ctx, decomp, gpu_1k, cyntc::DesktopFormat::BC7, b, false, 4096, 4096, mc_iters);
                    std::cout << "  [Dynamic Upscale 1K .cntc -> BC7] 2K(6 mips)=" << ms_2k << " ms | 4K(6 mips)=" << ms_4k << " ms\n";
                }
            }
            ctx.runtime.destroyAsset(gpu_1k);
        }

        // 3B: Full PBR 3-Map Pack (Albedo BC7 + Normal BC5 + ORM BC1): 1-Pass Fused vs 3-Pass Separate!
        {
            cyntc::EncodeConfig c{};
            c.backend = cyntc::EncodeBackend::Cpu;
            c.profile = cyntc::MlpProfile::Standard64;
            c.grid0_channels = 8; c.grid1_channels = 8; c.pos_encoding_dims = 16;
            c.num_steps = 40; c.batch_size = 1024;
            c.max_mips = 6; c.generate_mipmaps = true;
            c.textures = {
                {"albedo", {}, 4, cyntc::ColorSpace::Linear, cyntc::DesktopFormat::BC7, cyntc::ArmFormat::ASTC_4x4},
                {"normal", {}, 2, cyntc::ColorSpace::NormalXY, cyntc::DesktopFormat::BC5, cyntc::ArmFormat::ASTC_4x4},
                {"orm",    {}, 3, cyntc::ColorSpace::Linear, cyntc::DesktopFormat::BC1, cyntc::ArmFormat::ASTC_4x4},
            };
            cyntc::CntcAsset asset{};
            if (cyntc::encodeTextures(c, {tex_albedo, tex_norm, tex_orm}, asset).ok) {
                cyntc::runtime::GpuAsset gpu_pbr{};
                if (ctx.runtime.uploadAsset(asset, ctx.compute_queue, ctx.command_pool, gpu_pbr, true, &err)) {
                    const auto b = has_cm ? cyntc::runtime::ModeABackend::CoopMat : cyntc::runtime::ModeABackend::Dp4a;
                    const char* btag = has_cm ? "CoopMat" : "DP4a";
                    std::vector<std::tuple<const char*, uint32_t, uint32_t>> pack_res;
                    if (is_igpu_or_cpu) {
                        pack_res = {{"1K (1024x1024, 6 mips)", 1024u, 1024u}};
                    } else {
                        pack_res = {{"2K (2048x2048, 6 mips)", 2048u, 2048u},
                                    {"4K (3840x2160, 6 mips)", 3840u, 2160u}};
                    }
                    for (const auto& r : pack_res) {
                        const uint32_t rw = std::get<1>(r), rh = std::get<2>(r);
                        const double ms_fused = benchmarkModeCPackMs(ctx, decomp, gpu_pbr, b, rw, rh, mc_iters);
                        const double ms_sep =
                            benchmarkModeCFullMs(ctx, decomp, gpu_pbr, cyntc::DesktopFormat::BC7, b, false, rw, rh, mc_iters) +
                            benchmarkModeCFullMs(ctx, decomp, gpu_pbr, cyntc::DesktopFormat::BC5, b, false, rw, rh, mc_iters) +
                            benchmarkModeCFullMs(ctx, decomp, gpu_pbr, cyntc::DesktopFormat::BC1, b, false, rw, rh, mc_iters);
                        std::cout << "  [PBR 3-Map " << std::get<0>(r) << " | " << btag << "] "
                                  << "1-Pass Fused=" << ms_fused << " ms vs 3-Pass=" << ms_sep
                                  << " ms (" << (ms_sep / std::max(ms_fused, 1e-4)) << "x speedup!)\n";
                    }
                    ctx.runtime.destroyAsset(gpu_pbr);
                }
            }
        }
    }

    decomp.shutdown();
    mode_a.shutdown();
    return 0;
}
