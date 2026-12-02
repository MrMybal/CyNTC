#include "vk_test_context.hpp"
#include <cyntc/encode/encoder.hpp>
#include <cyntc/runtime/mode_a.hpp>
#include <cyntc/runtime/svt_cache.hpp>
#include <cyntc/runtime/tile_decompressor.hpp>

#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

namespace {

cyntc::FloatImage makeBenchTexture(uint32_t w, uint32_t h, float seed_phase) {
    cyntc::FloatImage img{w, h, 4, std::vector<float>(static_cast<size_t>(w) * h * 4)};
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(w);
            const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(h);
            const float f1 = 0.5f + 0.5f * std::sin(24.0f * u + seed_phase) * std::cos(24.0f * v);
            const float f2 = 0.5f + 0.5f * std::sin(48.0f * std::hypot(u - 0.5f, v - 0.5f));
            const size_t i = (static_cast<size_t>(y) * w + x) * 4;
            img.pixels[i + 0] = 0.1f + 0.8f * f1;
            img.pixels[i + 1] = 0.1f + 0.8f * f2;
            img.pixels[i + 2] = 0.2f + 0.7f * (0.5f * u + 0.5f * v);
            img.pixels[i + 3] = 1.0f;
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
    uint32_t warmup_iters = 5,
    uint32_t timed_iters = 20) {
    const VkDeviceSize out_bytes = static_cast<VkDeviceSize>(width) * height * out_stride * sizeof(float);
    cyntc::runtime::GpuBuffer out_buf{};
    if (!ctx.runtime.createBuffer(out_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, out_buf)) {
        return -1.0;
    }

    const bool use_cv = (backend == cyntc::runtime::ModeABackend::CoopVec);
    VkDescriptorSet ds = pipe.allocateAndUpdateSet(gpu_asset, out_buf.buffer, use_cv);

    VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpci.queryCount = 2;
    VkQueryPool qp = VK_NULL_HANDLE;
    vkCreateQueryPool(ctx.device, &qpci, nullptr, &qp);

    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = ctx.command_pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    vkAllocateCommandBuffers(ctx.device, &cbai, &cmd);

    cyntc::runtime::ModeADispatchParams dp{width, height, 0, out_stride, backend};

    auto runOnce = [&](bool record_ts) {
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &bi);
        if (record_ts) {
            vkCmdResetQueryPool(cmd, qp, 0, 2);
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
        }
        pipe.cmdDispatch(cmd, ds, dp);
        if (record_ts) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
        vkEndCommandBuffer(cmd);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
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
    uint32_t logical_tile_size,
    uint32_t border_px,
    cyntc::DesktopFormat fmt,
    cyntc::runtime::ModeABackend backend,
    bool use_hints,
    uint32_t warmup = 5,
    uint32_t iters = 30) {
    cyntc::runtime::SvtCacheCreateInfo cci{};
    cci.logical_tile_size = logical_tile_size;
    cci.border_px = border_px;
    cci.slots_x = 4;
    cci.slots_y = 4;
    cci.format = fmt;
    cci.color_space = cyntc::ColorSpace::Linear;

    cyntc::runtime::SvtPageCache cache;
    if (!cache.init(ctx.runtime, cci)) return -1.0;

    cyntc::runtime::SvtTileRequest req{};
    req.backend = backend;
    req.use_bc7_hints = use_hints;

    cyntc::runtime::SvtPageSlot slot{};
    for (uint32_t i = 0; i < warmup; ++i) {
        cache.streamTileAsync(decomp, gpu_asset, req, ctx.async_compute_queue, ctx.async_command_pool, slot);
    }
    double sum_us = 0.0;
    for (uint32_t i = 0; i < iters; ++i) {
        double us = 0.0;
        cache.streamTileAsync(decomp, gpu_asset, req, ctx.async_compute_queue, ctx.async_command_pool, slot, &us);
        sum_us += us;
    }
    cache.shutdown();
    return sum_us / static_cast<double>(iters);
}

double benchmarkModeBAstcTileUs(
    cyntc::test::VkTestContext& ctx,
    const cyntc::runtime::TileDecompressor& decomp,
    const cyntc::runtime::GpuAsset& gpu_asset,
    uint32_t tile_px,
    cyntc::ArmFormat fmt,
    cyntc::runtime::ModeABackend backend,
    uint32_t warmup = 5,
    uint32_t iters = 30) {
    const uint32_t blk_dim = (fmt == cyntc::ArmFormat::ASTC_6x6) ? 6u : 4u;
    const uint32_t bx = (tile_px + blk_dim - 1u) / blk_dim;
    const uint32_t by = bx;

    cyntc::runtime::GpuBuffer out_buf{};
    if (!ctx.runtime.createBuffer(static_cast<VkDeviceSize>(bx) * by * 16u,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, out_buf)) {
        return -1.0;
    }

    const bool is6 = (fmt == cyntc::ArmFormat::ASTC_6x6);
    const auto resolved = decomp.resolveBackend(backend, is6);
    VkDescriptorSet ds = decomp.allocateAndUpdateSet(gpu_asset, out_buf.buffer, resolved == cyntc::runtime::ModeABackend::CoopMat);

    VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpci.queryCount = 2;
    VkQueryPool qp = VK_NULL_HANDLE;
    vkCreateQueryPool(ctx.device, &qpci, nullptr, &qp);

    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = ctx.async_command_pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    vkAllocateCommandBuffers(ctx.device, &cbai, &cmd);

    cyntc::runtime::TileDecompressParams tp{};
    tp.tile_blocks_x = bx;
    tp.tile_blocks_y = by;
    tp.arm_format_override = fmt;
    tp.backend = resolved;

    auto runOnce = [&](bool ts) {
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &bi);
        if (ts) { vkCmdResetQueryPool(cmd, qp, 0, 2); vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0); }
        decomp.cmdDecompressTileToBlocks(cmd, ds, gpu_asset, tp);
        if (ts) vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
        vkEndCommandBuffer(cmd);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        vkQueueSubmit(ctx.async_compute_queue, 1, &si, VK_NULL_HANDLE);
        vkQueueWaitIdle(ctx.async_compute_queue);
    };

    for (uint32_t i = 0; i < warmup; ++i) runOnce(false);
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

double benchmarkModeCFull4KMs(
    cyntc::test::VkTestContext& ctx,
    const cyntc::runtime::TileDecompressor& decomp,
    const cyntc::runtime::GpuAsset& gpu_asset,
    cyntc::DesktopFormat fmt,
    cyntc::runtime::ModeABackend backend,
    bool use_hints,
    uint32_t iters = 5) {
    cyntc::runtime::FullDecompressOptions opts{};
    opts.format_override = fmt;
    opts.backend = backend;
    opts.use_bc7_hints = use_hints;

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

} // namespace

int main() {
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

    const bool has_dp4a = mode_a.supportsBackend(cyntc::runtime::ModeABackend::Dp4a);
    const bool has_cv   = mode_a.supportsBackend(cyntc::runtime::ModeABackend::CoopVec);
    const bool has_cm   = decomp.supportsBackend(cyntc::runtime::ModeABackend::CoopMat);

    std::cout << "====================================================================\n";
    std::cout << "  CyNTC Full Benchmark Suite (Phase 3 - Vulkan Timestamp Queries)\n";
    std::cout << "  Device        : " << ctx.device_name << "\n";
    std::cout << "  Async Compute : " << (ctx.has_dedicated_async_compute ? "Dedicated Queue" : "Shared Queue") << "\n";
    std::cout << "  Backends      : FP16=YES | DP4a=" << (has_dp4a ? "YES" : "NO")
              << " | CoopMat=" << (has_cm ? "YES" : "NO")
              << " | CoopVec=" << (has_cv ? "YES" : "NO") << "\n";
    std::cout << "====================================================================\n\n";

    const auto tex_albedo = makeBenchTexture(512, 512, 0.0f);
    const auto tex_norm   = makeBenchTexture(512, 512, 1.7f);

    struct BenchCase {
        std::string label;
        cyntc::EncodeConfig cfg;
        std::vector<cyntc::FloatImage> inputs;
    };

    std::vector<BenchCase> cases;
    {
        cyntc::EncodeConfig c{};
        c.backend = cyntc::EncodeBackend::Gpu;
        c.profile = cyntc::MlpProfile::Tiny32;
        c.grid0_channels = 4; c.grid1_channels = 4; c.pos_encoding_dims = 8;
        c.num_steps = 800; c.batch_size = 16384;
        c.max_mips = 4; c.generate_mipmaps = true; c.generate_bc7_hints = true;
        c.textures = {{"albedo", {}, 4, cyntc::ColorSpace::Linear, cyntc::DesktopFormat::BC7, cyntc::ArmFormat::ASTC_4x4}};
        cases.push_back({"RGBA-4ch / Tiny32 (512x512, 4 mips)", c, {tex_albedo}});
    }
    {
        cyntc::EncodeConfig c{};
        c.backend = cyntc::EncodeBackend::Gpu;
        c.profile = cyntc::MlpProfile::Standard64;
        c.grid0_channels = 8; c.grid1_channels = 8; c.pos_encoding_dims = 16;
        c.num_steps = 1000; c.batch_size = 16384;
        c.max_mips = 4; c.generate_mipmaps = true; c.generate_bc7_hints = true;
        c.textures = {
            {"albedo", {}, 4, cyntc::ColorSpace::Linear, cyntc::DesktopFormat::BC7, cyntc::ArmFormat::ASTC_4x4},
            {"normal_orm", {}, 4, cyntc::ColorSpace::Linear, cyntc::DesktopFormat::BC5, cyntc::ArmFormat::ASTC_4x4},
        };
        cases.push_back({"PBR-8ch / Standard64 (512x512, 4 mips)", c, {tex_albedo, tex_norm}});
    }

    std::cout << std::fixed << std::setprecision(2);

    for (const auto& bc : cases) {
        std::cout << "--- Case: " << bc.label << " ---\n";
        cyntc::CntcAsset asset{};
        const auto rep = cyntc::encodeTextures(bc.cfg, bc.inputs, asset);
        if (!rep.ok) { std::cerr << "Encode failed: " << rep.error << "\n"; continue; }
        std::cout << rep.toHumanSummary();

        cyntc::runtime::GpuAsset gpu_asset{};
        if (!ctx.runtime.uploadAsset(asset, ctx.compute_queue, ctx.command_pool, gpu_asset, true, &err)) continue;

        // Mode A
        for (const auto& res : {std::tuple{"1440p", 2560u, 1440u}, std::tuple{"4K   ", 3840u, 2160u}}) {
            const double t_fp16 = benchmarkModeA(ctx, mode_a, gpu_asset, std::get<1>(res), std::get<2>(res), 4, cyntc::runtime::ModeABackend::Fp16);
            std::cout << "  [Mode A " << std::get<0>(res) << "] FP16=" << t_fp16 << " ms";
            if (has_dp4a) std::cout << " | DP4a=" << benchmarkModeA(ctx, mode_a, gpu_asset, std::get<1>(res), std::get<2>(res), 4, cyntc::runtime::ModeABackend::Dp4a) << " ms";
            if (has_cv)   std::cout << " | CoopVec=" << benchmarkModeA(ctx, mode_a, gpu_asset, std::get<1>(res), std::get<2>(res), 4, cyntc::runtime::ModeABackend::CoopVec) << " ms";
            std::cout << "\n";
        }

        // Mode B (SVT tiles: DP4a & CoopMat, BCn & ASTC)
        for (uint32_t ts : {128u, 256u}) {
            if (has_dp4a) {
                std::cout << "  [Mode B " << ts << "x" << ts << "+4px | DP4a   ] "
                          << "BC1=" << benchmarkModeBTileUs(ctx, decomp, gpu_asset, ts, 4, cyntc::DesktopFormat::BC1, cyntc::runtime::ModeABackend::Dp4a, false) << " us | "
                          << "BC5=" << benchmarkModeBTileUs(ctx, decomp, gpu_asset, ts, 4, cyntc::DesktopFormat::BC5, cyntc::runtime::ModeABackend::Dp4a, false) << " us | "
                          << "BC7(h)=" << benchmarkModeBTileUs(ctx, decomp, gpu_asset, ts, 4, cyntc::DesktopFormat::BC7, cyntc::runtime::ModeABackend::Dp4a, true) << " us | "
                          << "ASTC4=" << benchmarkModeBAstcTileUs(ctx, decomp, gpu_asset, ts + 8u, cyntc::ArmFormat::ASTC_4x4, cyntc::runtime::ModeABackend::Dp4a) << " us | "
                          << "ASTC6=" << benchmarkModeBAstcTileUs(ctx, decomp, gpu_asset, ts + 8u, cyntc::ArmFormat::ASTC_6x6, cyntc::runtime::ModeABackend::Dp4a) << " us\n";
            }
            if (has_cm) {
                std::cout << "  [Mode B " << ts << "x" << ts << "+4px | CoopMat] "
                          << "BC1=" << benchmarkModeBTileUs(ctx, decomp, gpu_asset, ts, 4, cyntc::DesktopFormat::BC1, cyntc::runtime::ModeABackend::CoopMat, false) << " us | "
                          << "BC5=" << benchmarkModeBTileUs(ctx, decomp, gpu_asset, ts, 4, cyntc::DesktopFormat::BC5, cyntc::runtime::ModeABackend::CoopMat, false) << " us | "
                          << "BC7(h)=" << benchmarkModeBTileUs(ctx, decomp, gpu_asset, ts, 4, cyntc::DesktopFormat::BC7, cyntc::runtime::ModeABackend::CoopMat, true) << " us | "
                          << "ASTC4=" << benchmarkModeBAstcTileUs(ctx, decomp, gpu_asset, ts + 8u, cyntc::ArmFormat::ASTC_4x4, cyntc::runtime::ModeABackend::CoopMat) << " us\n";
            }
        }
        std::cout << "\n";
        ctx.runtime.destroyAsset(gpu_asset);
    }

    // Mode C: Full 4K (3840x2160, 6 mips = 11.06 MPixels) comparing DP4a vs CoopMat
    std::cout << "--- Mode C Full VRAM 4K (3840x2160, 6 mips = 11.06 MPixels) ---\n";
    {
        const auto base_512 = makeBenchTexture(512, 512, 0.3f);
        for (const auto prof : {cyntc::MlpProfile::Tiny32, cyntc::MlpProfile::Standard64}) {
            cyntc::EncodeConfig c{};
            c.backend = cyntc::EncodeBackend::Gpu;
            c.profile = prof;
            c.grid0_channels = (prof == cyntc::MlpProfile::Tiny32) ? 4u : 8u;
            c.grid1_channels = (prof == cyntc::MlpProfile::Tiny32) ? 4u : 8u;
            c.pos_encoding_dims = (prof == cyntc::MlpProfile::Tiny32) ? 8u : 16u;
            c.num_steps = 100; c.batch_size = 8192;
            c.max_mips = 6; c.generate_mipmaps = true;
            c.textures = {{"albedo", {}, 4, cyntc::ColorSpace::Linear, cyntc::DesktopFormat::BC7, cyntc::ArmFormat::ASTC_4x4}};

            cyntc::CntcAsset asset{};
            if (!cyntc::encodeTextures(c, {base_512}, asset).ok) continue;
            asset.header.width = 3840;
            asset.header.height = 2160;

            cyntc::runtime::GpuAsset gpu_4k{};
            if (!ctx.runtime.uploadAsset(asset, ctx.compute_queue, ctx.command_pool, gpu_4k, true, &err)) continue;

            double total_mpix = 0.0;
            for (uint32_t m = 0; m < gpu_4k.num_mips; ++m) {
                total_mpix += static_cast<double>(std::max(1u, 3840u >> m)) *
                              static_cast<double>(std::max(1u, 2160u >> m)) * 1e-6;
            }

            for (auto backend : {cyntc::runtime::ModeABackend::Dp4a, cyntc::runtime::ModeABackend::CoopMat}) {
                if (!decomp.supportsBackend(backend)) continue;
                const char* btag = (backend == cyntc::runtime::ModeABackend::CoopMat) ? "CoopMat" : "DP4a   ";
                const double ms_bc1 = benchmarkModeCFull4KMs(ctx, decomp, gpu_4k, cyntc::DesktopFormat::BC1, backend, false);
                const double ms_bc5 = benchmarkModeCFull4KMs(ctx, decomp, gpu_4k, cyntc::DesktopFormat::BC5, backend, false);
                const double ms_bc7 = benchmarkModeCFull4KMs(ctx, decomp, gpu_4k, cyntc::DesktopFormat::BC7, backend, false);
                std::cout << "  [" << cyntc::toString(prof) << " | " << btag << "] "
                          << "BC1=" << ms_bc1 << " ms (" << (total_mpix / (ms_bc1 * 1e-3)) << " MPix/s) | "
                          << "BC5=" << ms_bc5 << " ms (" << (total_mpix / (ms_bc5 * 1e-3)) << " MPix/s) | "
                          << "BC7=" << ms_bc7 << " ms (" << (total_mpix / (ms_bc7 * 1e-3)) << " MPix/s)\n";
            }
            ctx.runtime.destroyAsset(gpu_4k);
        }
    }

    decomp.shutdown();
    mode_a.shutdown();
    return 0;
}
