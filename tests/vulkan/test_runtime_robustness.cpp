#include <doctest/doctest.h>
#include "vk_test_context.hpp"

#include <cyntc/core/decoder_cpu.hpp>
#include <cyntc/core/metrics.hpp>
#include <cyntc/encode/encoder.hpp>
#include <cyntc/runtime/mode_a.hpp>
#include <cyntc/runtime/svt_cache.hpp>
#include <cyntc/runtime/tile_decompressor.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <vector>

// Runtime robustness: Mode A set/backend pitfalls, mixed block sizes, enabled-feature checks,
// malformed assets, asynchronous SVT streaming, Mode A HDR output and allocator sub-allocation.

namespace {

using cyntc::runtime::ModeABackend;

cyntc::FloatImage makeLdrTex(uint32_t w, uint32_t h) {
    cyntc::FloatImage img{w, h, 4, std::vector<float>(static_cast<size_t>(w) * h * 4)};
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(w);
            const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(h);
            const size_t i = (static_cast<size_t>(y) * w + x) * 4;
            img.pixels[i + 0] = 0.5f + 0.4f * std::sin(6.28318f * u);
            img.pixels[i + 1] = 0.5f + 0.4f * std::cos(6.28318f * v);
            img.pixels[i + 2] = 0.2f + 0.6f * u * v;
            img.pixels[i + 3] = 0.8f - 0.5f * std::fabs(u - v);
        }
    }
    return img;
}

cyntc::FloatImage makeHdrTex(uint32_t w, uint32_t h) {
    cyntc::FloatImage img{w, h, 3, std::vector<float>(static_cast<size_t>(w) * h * 3)};
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(w);
            const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(h);
            const float d = std::hypot(u - 0.5f, v - 0.5f);
            const float sun = std::exp(-d * d * 25.0f) * 8.0f;
            const size_t i = (static_cast<size_t>(y) * w + x) * 3;
            img.pixels[i + 0] = 0.2f + sun + 0.5f * u;
            img.pixels[i + 1] = 0.15f + sun * 0.7f + 0.4f * v;
            img.pixels[i + 2] = 0.3f + sun * 0.3f + 0.6f * (1.0f - v);
        }
    }
    return img;
}

cyntc::CntcAsset encodeLdr(uint32_t w, uint32_t h, cyntc::EncodeBackend backend = cyntc::EncodeBackend::Cpu,
                           uint32_t steps = 200) {
    cyntc::EncodeConfig cfg{};
    cfg.backend = backend;
    cfg.profile = cyntc::MlpProfile::Tiny32;
    cfg.latent_format = cyntc::LatentFormat::Int8Snorm;
    cfg.weight_format = cyntc::WeightFormat::Int8PerRow;
    cfg.num_steps = steps;
    cfg.batch_size = 1024;
    cfg.max_mips = 1;
    cfg.textures = {{"albedo", {}, 4, cyntc::ColorSpace::Linear, cyntc::DesktopFormat::BC7, cyntc::ArmFormat::ASTC_4x4}};
    cyntc::CntcAsset asset{};
    const auto rep = cyntc::encodeTextures(cfg, {makeLdrTex(w, h)}, asset);
    REQUIRE_MESSAGE(rep.ok, rep.error);
    return asset;
}

// Records `record` into a one-time command buffer of `pool`, submits it to `queue` with a fence and waits.
bool submitOnce(cyntc::test::VkTestContext& ctx, VkQueue queue, VkCommandPool pool,
                const std::function<bool(VkCommandBuffer)>& record) {
    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    if (vkAllocateCommandBuffers(ctx.device, &cbai, &cmd) != VK_SUCCESS) return false;

    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    bool ok = vkBeginCommandBuffer(cmd, &bi) == VK_SUCCESS;
    const bool recorded = ok && record(cmd);
    ok = (vkEndCommandBuffer(cmd) == VK_SUCCESS) && ok && recorded;

    if (ok) {
        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        VkFence fence = VK_NULL_HANDLE;
        ok = vkCreateFence(ctx.device, &fci, nullptr, &fence) == VK_SUCCESS;
        if (ok) {
            VkSubmitInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1;
            si.pCommandBuffers = &cmd;
            ok = vkQueueSubmit(queue, 1, &si, fence) == VK_SUCCESS &&
                 vkWaitForFences(ctx.device, 1, &fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS;
            vkDestroyFence(ctx.device, fence, nullptr);
        }
    }
    vkFreeCommandBuffers(ctx.device, pool, 1, &cmd);
    return ok;
}

struct ModeARun {
    bool dispatched = false;
    std::string error;
    std::vector<float> pixels;
};

// Runs a Mode A dispatch on `set` (output bound to `out_buf`, a dedicated host-visible buffer).
ModeARun runModeA(cyntc::test::VkTestContext& ctx, const cyntc::runtime::ModeAPipeline& pipe,
                  VkDescriptorSet set, const cyntc::runtime::GpuBuffer& out_buf,
                  uint32_t w, uint32_t h, uint32_t ch, ModeABackend backend) {
    ModeARun run;
    cyntc::runtime::ModeADispatchParams dp{};
    dp.out_width = w;
    dp.out_height = h;
    dp.mip_level = 0;
    dp.output_stride_floats = ch;
    dp.backend = backend;
    const bool submitted = submitOnce(ctx, ctx.compute_queue, ctx.command_pool, [&](VkCommandBuffer cmd) {
        run.dispatched = pipe.cmdDispatch(cmd, set, dp, &run.error);
        return true;
    });
    REQUIRE(submitted);
    if (!run.dispatched) return run;

    const size_t count = static_cast<size_t>(w) * h * ch;
    run.pixels.resize(count);
    void* mapped = nullptr;
    REQUIRE(vkMapMemory(ctx.device, out_buf.memory, 0, count * sizeof(float), 0, &mapped) == VK_SUCCESS);
    std::memcpy(run.pixels.data(), mapped, count * sizeof(float));
    vkUnmapMemory(ctx.device, out_buf.memory);
    return run;
}

} // namespace

TEST_CASE("Every backend the device supports has its pipelines") {
    // A driver that cannot compile an optional pipeline is not an error for the runtime, which takes a
    // slower backend without a word: only this test tells.
    cyntc::test::VkTestContext ctx;
    std::string err;
    REQUIRE_MESSAGE(ctx.init(&err), err);
    const auto& caps = ctx.runtime.capabilities();
    cyntc::runtime::TileDecompressor decomp;
    REQUIRE_MESSAGE(decomp.init(ctx.runtime, &err), err);
    cyntc::runtime::ModeAPipeline mode_a;
    REQUIRE_MESSAGE(mode_a.init(ctx.runtime, &err), err);
    for (const bool astc_6x6 : {false, true}) {
        CAPTURE(astc_6x6);
        if (caps.supports_dp4a) CHECK((decomp.resolveBackend(ModeABackend::Dp4a, astc_6x6) == ModeABackend::Dp4a));
        if (caps.supports_coop_matrix) {
            CHECK((decomp.resolveBackend(ModeABackend::CoopMat, astc_6x6) == ModeABackend::CoopMat));
        }
    }
    if (caps.supports_dp4a) CHECK(mode_a.supportsBackend(ModeABackend::Dp4a));
    if (caps.supports_coop_vector) CHECK(mode_a.supportsBackend(ModeABackend::CoopVec));
}

TEST_CASE("Mode A: descriptor set layout decides the backend (Auto never picks CoopVec on a regular set)") {
    cyntc::test::VkTestContext ctx;
    std::string err;
    REQUIRE_MESSAGE(ctx.init(&err), err);

    constexpr uint32_t W = 64, H = 64, CH = 4;
    const auto asset = encodeLdr(W, H);

    cyntc::runtime::GpuAsset gpu_asset{};
    REQUIRE_MESSAGE(ctx.runtime.uploadAsset(asset, ctx.compute_queue, ctx.command_pool, gpu_asset, true, &err), err);

    cyntc::runtime::ModeAPipeline pipe;
    REQUIRE_MESSAGE(pipe.init(ctx.runtime, &err), err);

    cyntc::runtime::GpuBuffer out_buf{};
    REQUIRE_MESSAGE(ctx.runtime.createBuffer(static_cast<VkDeviceSize>(W) * H * CH * sizeof(float),
                                             VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                             out_buf, &err), err);

    const auto cpu_ref = cyntc::decodeMipCpu(asset, 0, cyntc::CpuDecodePrecision::Float32, true);
    const bool coopvec = pipe.supportsBackend(ModeABackend::CoopVec);
    MESSAGE("Device: " << ctx.device_name << " | CoopVec=" << coopvec
            << " | asset coopvec_compatible=" << gpu_asset.coopvec_compatible);

    // 1. Default allocation (for_coopvec=false) + Auto: must run on FP16/DP4a, never CoopVec.
    VkDescriptorSet regular = pipe.allocateAndUpdateSet(gpu_asset, out_buf.buffer, false, &err);
    REQUIRE_MESSAGE(regular != VK_NULL_HANDLE, err);
    CHECK_FALSE(pipe.isCoopVecSet(regular));
    ModeABackend resolved = ModeABackend::CoopMat;
    REQUIRE_MESSAGE(pipe.resolveBackendForSet(regular, ModeABackend::Auto, resolved, &err), err);
    CHECK(resolved != ModeABackend::CoopVec);
    CHECK((resolved == ModeABackend::Fp16 || resolved == ModeABackend::Dp4a));
    {
        const auto run = runModeA(ctx, pipe, regular, out_buf, W, H, CH, ModeABackend::Auto);
        REQUIRE_MESSAGE(run.dispatched, run.error);
        const auto qm = cyntc::computeQualityMetrics(cpu_ref.data(), run.pixels.data(), W, H, CH);
        MESSAGE("Regular set + Auto -> " << static_cast<int>(resolved) << " | PSNR vs CPU FP32 = " << qm.psnr_db << " dB");
        CHECK(qm.psnr_db > 40.0);
    }
    // Explicit FP16 is always valid on a regular set.
    {
        const auto run = runModeA(ctx, pipe, regular, out_buf, W, H, CH, ModeABackend::Fp16);
        REQUIRE_MESSAGE(run.dispatched, run.error);
    }
    // CoopMat is a Mode B/C backend: rejected.
    {
        std::string e;
        CHECK_FALSE(pipe.resolveBackendForSet(regular, ModeABackend::CoopMat, resolved, &e));
        CHECK_FALSE(e.empty());
    }

    if (coopvec) {
        // 2. Explicit CoopVec with a set allocated for FP16/DP4a: layout mismatch -> nothing recorded.
        {
            const auto run = runModeA(ctx, pipe, regular, out_buf, W, H, CH, ModeABackend::CoopVec);
            CHECK_FALSE(run.dispatched);
            CHECK_FALSE(run.error.empty());
            MESSAGE("Regular set + CoopVec rejected: " << run.error);
        }

        if (gpu_asset.coopvec_compatible) {
            VkDescriptorSet cv = pipe.allocateAndUpdateSet(gpu_asset, out_buf.buffer, true, &err);
            REQUIRE_MESSAGE(cv != VK_NULL_HANDLE, err);
            CHECK(pipe.isCoopVecSet(cv));

            // 3. CoopVec set + FP16: mismatch -> rejected.
            const auto bad = runModeA(ctx, pipe, cv, out_buf, W, H, CH, ModeABackend::Fp16);
            CHECK_FALSE(bad.dispatched);
            CHECK_FALSE(bad.error.empty());

            // 4. CoopVec set + Auto -> CoopVec, and the result matches the CPU decoder.
            REQUIRE_MESSAGE(pipe.resolveBackendForSet(cv, ModeABackend::Auto, resolved, &err), err);
            CHECK(resolved == ModeABackend::CoopVec);
            const auto run = runModeA(ctx, pipe, cv, out_buf, W, H, CH, ModeABackend::Auto);
            REQUIRE_MESSAGE(run.dispatched, run.error);
            const auto qm = cyntc::computeQualityMetrics(cpu_ref.data(), run.pixels.data(), W, H, CH);
            MESSAGE("CoopVec set + Auto | PSNR vs CPU FP32 = " << qm.psnr_db << " dB");
            CHECK(qm.psnr_db > 40.0);
            pipe.freeSet(cv);
        }
    }

    pipe.freeSet(regular);
    // A freed set is unknown to the pipeline.
    {
        std::string e;
        CHECK_FALSE(pipe.resolveBackendForSet(regular, ModeABackend::Auto, resolved, &e));
    }
    ctx.runtime.destroyBuffer(out_buf);
    pipe.shutdown();
    ctx.runtime.destroyAsset(gpu_asset);
}

TEST_CASE("Mode A HDR_Log textures are converted back to linear HDR (logToHdr)") {
    cyntc::test::VkTestContext ctx;
    std::string err;
    REQUIRE_MESSAGE(ctx.init(&err), err);

    constexpr uint32_t W = 128, H = 128, CH = 3;
    const auto hdr = makeHdrTex(W, H);

    cyntc::EncodeConfig cfg{};
    cfg.backend = cyntc::EncodeBackend::Gpu;
    cfg.profile = cyntc::MlpProfile::Tiny32;
    cfg.max_mips = 1;
    cfg.num_steps = 400;
    cfg.batch_size = 4096;
    cfg.textures = {{"sky", {}, 3, cyntc::ColorSpace::HDR_Log, cyntc::DesktopFormat::BC6H, cyntc::ArmFormat::ASTC_4x4}};
    cyntc::CntcAsset asset{};
    const auto rep = cyntc::encodeTextures(cfg, {hdr}, asset);
    REQUIRE_MESSAGE(rep.ok, rep.error);

    cyntc::runtime::GpuAsset gpu_asset{};
    REQUIRE_MESSAGE(ctx.runtime.uploadAsset(asset, ctx.compute_queue, ctx.command_pool, gpu_asset, true, &err), err);
    cyntc::runtime::ModeAPipeline pipe;
    REQUIRE_MESSAGE(pipe.init(ctx.runtime, &err), err);

    cyntc::runtime::GpuBuffer out_buf{};
    REQUIRE_MESSAGE(ctx.runtime.createBuffer(static_cast<VkDeviceSize>(W) * H * CH * sizeof(float),
                                             VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                             out_buf, &err), err);
    VkDescriptorSet set = pipe.allocateAndUpdateSet(gpu_asset, out_buf.buffer, false, &err);
    REQUIRE_MESSAGE(set != VK_NULL_HANDLE, err);
    const auto run = runModeA(ctx, pipe, set, out_buf, W, H, CH, ModeABackend::Fp16);
    REQUIRE_MESSAGE(run.dispatched, run.error);

    // CPU reference in the log domain (decodeMipCpu output, converted if it already returns linear HDR).
    auto cpu = cyntc::decodeMipCpu(asset, 0, cyntc::CpuDecodePrecision::Float32, true);
    const float cpu_max = *std::max_element(cpu.begin(), cpu.end());
    const bool cpu_is_linear = cpu_max > 4.0f;

    std::vector<float> ref_log(cpu.size()), gpu_log(cpu.size()), cpu_log(cpu.size());
    float gpu_max = 0.0f;
    for (size_t i = 0; i < cpu.size(); ++i) {
        ref_log[i] = std::log2(hdr.pixels[i] + 1.0f);
        gpu_log[i] = std::log2(std::max(run.pixels[i], 0.0f) + 1.0f);
        cpu_log[i] = cpu_is_linear ? std::log2(std::max(cpu[i], 0.0f) + 1.0f) : cpu[i];
        gpu_max = std::max(gpu_max, run.pixels[i]);
    }
    const auto qm_orig = cyntc::computeQualityMetrics(ref_log.data(), gpu_log.data(), W, H, CH, 3.5);
    const auto qm_cpu = cyntc::computeQualityMetrics(cpu_log.data(), gpu_log.data(), W, H, CH, 3.5);
    MESSAGE("Mode A HDR | max=" << gpu_max << " | Log-PSNR vs original=" << qm_orig.psnr_db
            << " dB | vs CPU decoder=" << qm_cpu.psnr_db << " dB");
    CHECK(gpu_max > 4.0f);          // linear HDR, not log2(v + 1) (<= ~3.2)
    CHECK(qm_orig.psnr_db > 25.0);
    CHECK(qm_cpu.psnr_db > 45.0);

    // Values beyond the range of a float (2^300 here) saturate at 2^127: no infinity comes out.
    auto huge = asset;
    huge.textures[0].channel_bias[1] = 300.0f;
    cyntc::runtime::GpuAsset gpu_huge{};
    REQUIRE_MESSAGE(ctx.runtime.uploadAsset(huge, ctx.compute_queue, ctx.command_pool, gpu_huge, true, &err), err);
    VkDescriptorSet huge_set = pipe.allocateAndUpdateSet(gpu_huge, out_buf.buffer, false, &err);
    REQUIRE_MESSAGE(huge_set != VK_NULL_HANDLE, err);
    const auto huge_run = runModeA(ctx, pipe, huge_set, out_buf, W, H, CH, ModeABackend::Fp16);
    REQUIRE_MESSAGE(huge_run.dispatched, huge_run.error);
    const auto huge_cpu = cyntc::decodeMipCpu(huge, 0, cyntc::CpuDecodePrecision::Float32, true);
    size_t gpu_wrong = 0, cpu_wrong = 0;
    for (size_t i = 0; i < huge_cpu.size(); ++i) {
        auto wrong = [&](float v) {
            return !std::isfinite(v) || (i % CH == 1 && std::fabs(v / 0x1p127f - 1.0f) > 1e-3f);
        };
        gpu_wrong += wrong(huge_run.pixels[i]);
        cpu_wrong += wrong(huge_cpu[i]);
    }
    CHECK(gpu_wrong == 0);
    CHECK(cpu_wrong == 0);
    pipe.freeSet(huge_set);
    ctx.runtime.destroyAsset(gpu_huge);

    pipe.freeSet(set);
    ctx.runtime.destroyBuffer(out_buf);
    pipe.shutdown();
    ctx.runtime.destroyAsset(gpu_asset);
}

TEST_CASE("Modes B/C: one fused request mixing ASTC 6x6 and BC7 outputs") {
    cyntc::test::VkTestContext ctx;
    std::string err;
    REQUIRE_MESSAGE(ctx.init(&err), err);

    constexpr uint32_t W = 64, H = 64;
    const auto asset = encodeLdr(W, H);
    cyntc::runtime::GpuAsset gpu_asset{};
    REQUIRE_MESSAGE(ctx.runtime.uploadAsset(asset, ctx.compute_queue, ctx.command_pool, gpu_asset, true, &err), err);

    cyntc::runtime::TileDecompressor decomp;
    REQUIRE_MESSAGE(decomp.init(ctx.runtime, &err), err);

    // Single-output reference: `blocks` blocks of the given format starting at pixel (0, 0).
    auto single = [&](bool astc6, uint32_t blocks) {
        cyntc::runtime::TileDecompressParams p{};
        p.tile_blocks_x = blocks;
        p.tile_blocks_y = blocks;
        p.backend = ModeABackend::Fp16;
        p.use_bc7_hints = false;
        if (astc6) p.arm_format_override = cyntc::ArmFormat::ASTC_6x6;
        else p.format_override = cyntc::DesktopFormat::BC7;
        std::vector<uint8_t> out;
        std::string e;
        REQUIRE_MESSAGE(decomp.decompressMipToBlockBuffer(gpu_asset, p, ctx.async_compute_queue,
                                                          ctx.async_command_pool, out, nullptr, &e), e);
        return out;
    };
    cyntc::runtime::TileOutputTarget astc6{};
    astc6.arm_format_override = cyntc::ArmFormat::ASTC_6x6;
    astc6.use_bc7_hints = false;
    cyntc::runtime::TileOutputTarget bc7{};
    bc7.format_override = cyntc::DesktopFormat::BC7;
    bc7.use_bc7_hints = false;
    CHECK(cyntc::runtime::tileOutputBlockDim(astc6) == 6u);
    CHECK(cyntc::runtime::tileOutputBlockDim(bc7) == 4u);
    CHECK(cyntc::runtime::tileOutputBlockBytes(gpu_asset, astc6) == 16u);

    SUBCASE("ASTC 6x6 first: footprint 11 x 6 = 66 px -> 17 BC7 blocks") {
        const uint32_t b6 = (W + 5) / 6;           // 11
        const uint32_t b4 = (b6 * 6 + 3) / 4;      // 17
        cyntc::runtime::TileMultiOutputParams mp{};
        mp.tile_blocks_x = b6;
        mp.tile_blocks_y = b6;
        mp.backend = ModeABackend::Fp16;
        mp.outputs = {astc6, bc7};
        std::vector<std::vector<uint8_t>> outs;
        REQUIRE_MESSAGE(decomp.decompressMultiMipToBlockBuffers(gpu_asset, mp, ctx.async_compute_queue,
                                                                ctx.async_command_pool, outs, nullptr, &err), err);
        REQUIRE(outs.size() == 2);
        const auto ref6 = single(true, b6);
        const auto ref4 = single(false, b4);
        CHECK(outs[0].size() == static_cast<size_t>(b6) * b6 * 16);
        CHECK(outs[1].size() == static_cast<size_t>(b4) * b4 * 16);
        CHECK(outs[0] == ref6);
        CHECK(outs[1] == ref4);
    }

    SUBCASE("BC7 first with destination offsets / strides: footprint 64 px -> 11 ASTC 6x6 blocks") {
        const uint32_t b4 = W / 4;                 // 16
        const uint32_t b6 = (b4 * 4 + 5) / 6;      // 11
        auto bc7o = bc7;
        bc7o.dst_block_offset_x = 1;
        bc7o.dst_block_offset_y = 2;
        bc7o.dst_row_stride_blocks = 20;
        auto astc6o = astc6;
        astc6o.dst_block_offset_x = 2;
        astc6o.dst_block_offset_y = 1;
        astc6o.dst_row_stride_blocks = 14;
        cyntc::runtime::TileMultiOutputParams mp{};
        mp.tile_blocks_x = b4;
        mp.tile_blocks_y = b4;
        mp.backend = ModeABackend::Fp16;
        mp.outputs = {bc7o, astc6o};
        std::vector<std::vector<uint8_t>> outs;
        REQUIRE_MESSAGE(decomp.decompressMultiMipToBlockBuffers(gpu_asset, mp, ctx.async_compute_queue,
                                                                ctx.async_command_pool, outs, nullptr, &err), err);
        REQUIRE(outs.size() == 2);
        const auto ref4 = single(false, b4);
        const auto ref6 = single(true, b6);

        auto compareRect = [](const std::vector<uint8_t>& got, const std::vector<uint8_t>& ref,
                              uint32_t bx, uint32_t by, uint32_t offx, uint32_t offy, uint32_t stride) {
            REQUIRE(got.size() == (static_cast<size_t>(offy + by - 1) * stride + offx + bx) * 16);
            size_t mismatched_rows = 0;
            for (uint32_t y = 0; y < by; ++y) {
                const uint8_t* g = got.data() + (static_cast<size_t>(offy + y) * stride + offx) * 16;
                const uint8_t* r = ref.data() + static_cast<size_t>(y) * bx * 16;
                if (std::memcmp(g, r, static_cast<size_t>(bx) * 16) != 0) ++mismatched_rows;
            }
            CHECK(mismatched_rows == 0);
        };
        compareRect(outs[0], ref4, b4, b4, 1, 2, 20);
        compareRect(outs[1], ref6, b6, b6, 2, 1, 14);
    }

    SUBCASE("Invalid requests fail cleanly") {
        cyntc::runtime::TileMultiOutputParams mp{};
        mp.tile_blocks_x = 4;
        mp.tile_blocks_y = 4;
        std::vector<std::vector<uint8_t>> outs;
        std::string e;
        mp.outputs = {};
        CHECK_FALSE(decomp.decompressMultiMipToBlockBuffers(gpu_asset, mp, ctx.async_compute_queue,
                                                            ctx.async_command_pool, outs, nullptr, &e));
        CHECK_FALSE(e.empty());
        auto bad_tex = bc7;
        bad_tex.texture_index = 7;
        mp.outputs = {bad_tex};
        e.clear();
        CHECK_FALSE(decomp.decompressMultiMipToBlockBuffers(gpu_asset, mp, ctx.async_compute_queue,
                                                            ctx.async_command_pool, outs, nullptr, &e));
        CHECK_FALSE(e.empty());
        mp.outputs = {bc7};
        mp.mip_level = 5;
        e.clear();
        CHECK_FALSE(decomp.decompressMultiMipToBlockBuffers(gpu_asset, mp, ctx.async_compute_queue,
                                                            ctx.async_command_pool, outs, nullptr, &e));
        CHECK_FALSE(e.empty());
        auto narrow = bc7;
        narrow.dst_row_stride_blocks = 2; // < 4 blocks per row
        mp.mip_level = 0;
        mp.outputs = {narrow};
        e.clear();
        CHECK_FALSE(decomp.decompressMultiMipToBlockBuffers(gpu_asset, mp, ctx.async_compute_queue,
                                                            ctx.async_command_pool, outs, nullptr, &e));
        CHECK_FALSE(e.empty());
    }

    SUBCASE("Mode C ASTC images require textureCompressionASTC_LDR") {
        cyntc::runtime::FullMultiDecompressOptions opts{};
        opts.backend = ModeABackend::Fp16;
        opts.use_bc7_hints = false;
        opts.outputs = {astc6, bc7};
        std::vector<cyntc::runtime::GpuCompressedImage> images;
        std::string e;
        const bool ok = decomp.decompressFullPackToImages(gpu_asset, opts, ctx.async_compute_queue,
                                                          ctx.async_command_pool, images, nullptr, &e);
        const auto& caps = ctx.runtime.capabilities();
        MESSAGE("BC textures=" << caps.supports_bc_textures << " ASTC LDR textures=" << caps.supports_astc_ldr_textures
                << " | Mode C ASTC 6x6 + BC7: " << (ok ? "ok" : e));
        if (caps.supports_astc_ldr_textures && caps.supports_bc_textures) {
            CHECK(ok);
            CHECK(images.size() == 2);
        } else {
            CHECK_FALSE(ok);
            CHECK_FALSE(e.empty());
            CHECK(images.empty());
        }
        for (auto& img : images) ctx.runtime.destroyCompressedImage(img);
    }

    decomp.shutdown();
    ctx.runtime.destroyAsset(gpu_asset);
}

TEST_CASE("Runtime capabilities follow the ENABLED features (chain + opt-out flags)") {
    cyntc::test::VkTestContext ctx;
    std::string err;
    REQUIRE_MESSAGE(ctx.init(&err), err);

    const auto asset = encodeLdr(32, 32);

    // 1. Opt-out flag: same device, textureCompressionBC declared as not enabled.
    {
        auto rci = ctx.runtimeInfo();
        rci.enable_texture_compression_bc = false;
        cyntc::runtime::VulkanRuntime rt;
        REQUIRE_MESSAGE(rt.init(rci, &err), err);
        CHECK_FALSE(rt.capabilities().supports_bc_textures);

        cyntc::runtime::GpuCompressedImage img{};
        std::string e;
        CHECK_FALSE(rt.createCompressedImage(32, 32, 1, VK_FORMAT_BC7_UNORM_BLOCK,
                                             VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, img, &e));
        CHECK(img.image == VK_NULL_HANDLE);
        CHECK(e.find("textureCompressionBC") != std::string::npos);
        MESSAGE("BC7 image without textureCompressionBC: " << e);
        CHECK_FALSE(rt.isFormatUsable(VK_FORMAT_BC7_UNORM_BLOCK));
        CHECK(rt.isFormatUsable(VK_FORMAT_R8G8B8A8_UNORM));

        cyntc::runtime::GpuAsset ga{};
        REQUIRE_MESSAGE(rt.uploadAsset(asset, ctx.compute_queue, ctx.command_pool, ga, true, &err), err);
        cyntc::runtime::TileDecompressor d;
        REQUIRE_MESSAGE(d.init(rt, &err), err);
        cyntc::runtime::FullDecompressOptions opts{};
        opts.format_override = cyntc::DesktopFormat::BC7;
        cyntc::runtime::GpuCompressedImage out{};
        e.clear();
        CHECK_FALSE(d.decompressFullTextureToImage(ga, opts, ctx.async_compute_queue, ctx.async_command_pool,
                                                   out, nullptr, &e));
        CHECK_FALSE(e.empty());
        CHECK(out.image == VK_NULL_HANDLE);
        // Block-buffer paths do not need the sampling feature.
        cyntc::runtime::TileDecompressParams p{};
        p.tile_blocks_x = 8;
        p.tile_blocks_y = 8;
        p.format_override = cyntc::DesktopFormat::BC7;
        std::vector<uint8_t> blocks;
        CHECK(d.decompressMipToBlockBuffer(ga, p, ctx.async_compute_queue, ctx.async_command_pool, blocks, nullptr, &e));
        d.shutdown();
        rt.destroyAsset(ga);
        rt.shutdown();
    }

    // 2. Feature chain: a host that did not enable textureCompressionBC / shaderIntegerDotProduct.
    {
        auto req_res = cyntc::runtime::queryRuntimeDeviceRequirements(ctx.instance, ctx.physical_device, {},
                                                                      vkGetInstanceProcAddr);
        REQUIRE(req_res.ok());
        auto req = req_res.value();
        req.features2.features.textureCompressionBC = VK_FALSE;
        req.features2.features.textureCompressionASTC_LDR = VK_FALSE;
        req.features13.shaderIntegerDotProduct = VK_FALSE;
        // CyNNL reads the chain for its paths (DP4a), the runtime for the compression features.
        auto cynnl_res = ctx.createCynnlContext(req.featureChain(), ctx.force_common, ctx.force_common);
        REQUIRE_MESSAGE(cynnl_res.ok(), cynnl_res.status().message);
        auto rci = ctx.runtimeInfo(cynnl_res.value());
        rci.enabled_feature_chain = req.featureChain();
        cyntc::runtime::VulkanRuntime rt;
        REQUIRE_MESSAGE(rt.init(rci, &err), err);
        const auto& caps = rt.capabilities();
        CHECK(caps.enabled_features_known);
        CHECK_FALSE(caps.supports_bc_textures);
        CHECK_FALSE(caps.supports_astc_ldr_textures);
        CHECK_FALSE(caps.supports_astc_hw);
        CHECK_FALSE(caps.supports_dp4a);

        cyntc::runtime::ModeAPipeline pipe;
        REQUIRE_MESSAGE(pipe.init(rt, &err), err);
        CHECK_FALSE(pipe.supportsBackend(ModeABackend::Dp4a));
        CHECK(pipe.resolveBackend(ModeABackend::Dp4a) != ModeABackend::Dp4a);
        cyntc::runtime::TileDecompressor d;
        REQUIRE_MESSAGE(d.init(rt, &err), err);
        CHECK_FALSE(d.supportsBackend(ModeABackend::Dp4a));
        CHECK(d.resolveBackend(ModeABackend::Dp4a) == ModeABackend::Fp16);
        d.shutdown();
        pipe.shutdown();
        rt.shutdown();
    }

    // 3. Without a chain the opt-out flags are the only source.
    {
        auto rci = ctx.runtimeInfo();
        rci.enabled_feature_chain = nullptr;
        cyntc::runtime::VulkanRuntime rt;
        REQUIRE_MESSAGE(rt.init(rci, &err), err);
        CHECK(rt.capabilities().supports_bc_textures == ctx.runtime.capabilities().supports_bc_textures);
        CHECK(rt.capabilities().supports_dp4a == ctx.runtime.capabilities().supports_dp4a);
        rt.shutdown();
    }

    // 4. The host forces the common path (ExternalVkContext::disableCooperativeVector/Matrix).
    {
        auto cynnl_res = ctx.createCynnlContext(ctx.requirements.featureChain(), true, true);
        REQUIRE_MESSAGE(cynnl_res.ok(), cynnl_res.status().message);
        cyntc::runtime::VulkanRuntime rt;
        REQUIRE_MESSAGE(rt.init(ctx.runtimeInfo(cynnl_res.value()), &err), err);
        CHECK_FALSE(rt.capabilities().supports_coop_vector);
        CHECK_FALSE(rt.capabilities().supports_coop_matrix);
        cyntc::runtime::ModeAPipeline pipe;
        REQUIRE_MESSAGE(pipe.init(rt, &err), err);
        CHECK(pipe.resolveBackend(ModeABackend::Auto) != ModeABackend::CoopVec);
        cyntc::runtime::TileDecompressor d;
        REQUIRE_MESSAGE(d.init(rt, &err), err);
        CHECK(d.resolveBackend(ModeABackend::Auto) != ModeABackend::CoopMat);
        d.shutdown();
        pipe.shutdown();
        rt.shutdown();
    }

    // 5. Without the context the runtime does not start.
    {
        cyntc::runtime::RuntimeCreateInfo rci{};
        cyntc::runtime::VulkanRuntime rt;
        std::string e;
        CHECK_FALSE(rt.init(rci, &e));
        CHECK_FALSE(e.empty());
    }
}

TEST_CASE("Malformed assets are rejected by uploadAsset (no crash, no device access out of bounds)") {
    cyntc::test::VkTestContext ctx;
    std::string err;
    REQUIRE_MESSAGE(ctx.init(&err), err);

    const auto good = encodeLdr(32, 32);
    {
        cyntc::runtime::GpuAsset ga{};
        REQUIRE_MESSAGE(ctx.runtime.uploadAsset(good, ctx.compute_queue, ctx.command_pool, ga, true, &err), err);
        ctx.runtime.destroyAsset(ga);
    }
    REQUIRE(!good.mlp_headers.empty());
    REQUIRE(!good.mip_grids.empty());
    const uint32_t mlp_off = good.mlp_headers[0].data_offset;

    struct Corruption {
        const char* name;
        std::function<void(cyntc::CntcAsset&)> apply;
    };
    const std::vector<Corruption> corruptions = {
        {"layer 0 weights_offset", [&](cyntc::CntcAsset& a) {
             const uint32_t bad = 0x7FFFFFF0u;
             std::memcpy(a.mlp_payload.data() + mlp_off + offsetof(cyntc::CntcLayerMeta, weights_offset), &bad, 4);
         }},
        {"last layer biases_offset", [&](cyntc::CntcAsset& a) {
             const uint32_t last = a.mlp_headers[0].num_layers - 1u;
             const uint32_t bad = a.mlp_headers[0].data_size;
             std::memcpy(a.mlp_payload.data() + mlp_off + last * sizeof(cyntc::CntcLayerMeta) +
                             offsetof(cyntc::CntcLayerMeta, biases_offset), &bad, 4);
         }},
        {"mip grid g0 offset", [](cyntc::CntcAsset& a) {
             a.mip_grids[0].g0_byte_offset = static_cast<uint32_t>(a.latent_data.size());
         }},
        {"mip grid g1 size", [](cyntc::CntcAsset& a) { a.mip_grids[0].g1_width *= 64u; }},
        {"texture first_channel", [](cyntc::CntcAsset& a) { a.textures[0].first_channel = 200; }},
        {"texture channel_count", [](cyntc::CntcAsset& a) { a.textures[0].channel_count = 9; }},
        {"truncated latent data", [](cyntc::CntcAsset& a) { a.latent_data.resize(a.latent_data.size() / 2); }},
        {"MLP data_offset", [](cyntc::CntcAsset& a) {
             a.mlp_headers[0].data_offset = static_cast<uint32_t>(a.mlp_payload.size()) + 16u;
         }},
        {"MLP data_size", [](cyntc::CntcAsset& a) { a.mlp_headers[0].data_size = 0xFFFFFF00u; }},
        {"MLP num_layers", [](cyntc::CntcAsset& a) { a.mlp_headers[0].num_layers = 9; }},
        {"MLP hidden width", [](cyntc::CntcAsset& a) { a.mlp_headers[0].layer_dims[1] = 4096; }},
        {"missing MLP", [](cyntc::CntcAsset& a) { a.mlp_headers.clear(); }},
        {"huge dimensions", [](cyntc::CntcAsset& a) { a.header.width = 1u << 20; }},
        {"no mips", [](cyntc::CntcAsset& a) { a.mip_grids.clear(); }},
    };

    for (const auto& c : corruptions) {
        cyntc::CntcAsset bad = good;
        c.apply(bad);
        cyntc::runtime::GpuAsset ga{};
        std::string e;
        const bool ok = ctx.runtime.uploadAsset(bad, ctx.compute_queue, ctx.command_pool, ga, true, &e);
        INFO("corruption: " << c.name << " -> " << e);
        CHECK_FALSE(ok);
        CHECK_FALSE(e.empty());
        CHECK(ga.latent_ssbo.buffer == VK_NULL_HANDLE);
        if (ok) ctx.runtime.destroyAsset(ga);
    }

    // The runtime is still fully usable afterwards.
    cyntc::runtime::GpuAsset ga{};
    REQUIRE_MESSAGE(ctx.runtime.uploadAsset(good, ctx.compute_queue, ctx.command_pool, ga, true, &err), err);
    ctx.runtime.destroyAsset(ga);
}

TEST_CASE("Asset buffers are sub-allocated (repeated uploads do not grow vkAllocateMemory)") {
    cyntc::test::VkTestContext ctx;
    std::string err;
    REQUIRE_MESSAGE(ctx.init(&err), err);

    const auto asset = encodeLdr(32, 32);
    auto& alloc = ctx.runtime.deviceAllocator();
    const auto before = alloc.stats();

    std::vector<cyntc::runtime::GpuAsset> assets(64);
    for (auto& ga : assets) {
        REQUIRE_MESSAGE(ctx.runtime.uploadAsset(asset, ctx.compute_queue, ctx.command_pool, ga, true, &err), err);
    }
    const auto during = alloc.stats();
    MESSAGE("64 uploads: memory blocks " << before.blockCount << " -> " << during.blockCount
            << " | live sub-allocations " << before.allocationCount << " -> " << during.allocationCount);
    CHECK(during.allocationCount >= before.allocationCount + 64u * 5u);
    CHECK(during.blockCount <= before.blockCount + 8u);
    // Distinct buffers share device memory blocks.
    CHECK(assets[0].latent_ssbo.memory == assets[1].latent_ssbo.memory);
    CHECK(assets[0].latent_ssbo.allocation.valid());

    for (auto& ga : assets) ctx.runtime.destroyAsset(ga);
    const auto after = alloc.stats();
    // Only the runtime's reusable upload staging buffer (grow-on-demand, kept up to 16 MiB) remains.
    CHECK(after.allocationCount <= before.allocationCount + 1u);
}

TEST_CASE("Mode B SVT streaming is asynchronous (tickets, overlap, readback matches the block decoder)") {
    cyntc::test::VkTestContext ctx;
    std::string err;
    REQUIRE_MESSAGE(ctx.init(&err), err);
    if (!ctx.runtime.capabilities().supports_bc_textures) {
        MESSAGE("textureCompressionBC not enabled: SVT atlas unavailable, skipping");
        return;
    }

    constexpr uint32_t W = 256, H = 256;
    const auto asset = encodeLdr(W, H, cyntc::EncodeBackend::Gpu, 300);
    cyntc::runtime::GpuAsset gpu_asset{};
    REQUIRE_MESSAGE(ctx.runtime.uploadAsset(asset, ctx.compute_queue, ctx.command_pool, gpu_asset, true, &err), err);
    cyntc::runtime::TileDecompressor decomp;
    REQUIRE_MESSAGE(decomp.init(ctx.runtime, &err), err);

    cyntc::runtime::SvtCacheCreateInfo cci{};
    cci.logical_tile_size = 128;
    cci.border_px = 4;
    cci.slots_x = 4;
    cci.slots_y = 4;
    cci.max_in_flight = 2; // 4 streams > ring: the 3rd one reuses a completed region
    cyntc::runtime::SvtPageCache cache;
    REQUIRE_MESSAGE(cache.init(ctx.runtime, cci, &err), err);
    CHECK(cache.lastSubmitted().value == 0u);
    CHECK(cache.isComplete(cynnl::vk::SubmitTicket{}));

    const uint32_t tile_px = cache.physicalTileSize(); // 136
    const uint32_t tile_blocks = tile_px / 4;
    std::vector<cyntc::runtime::SvtPageSlot> slots;
    std::vector<cyntc::runtime::SvtTileRequest> reqs;
    for (uint32_t ty = 0; ty < 2; ++ty) {
        for (uint32_t tx = 0; tx < 2; ++tx) {
            cyntc::runtime::SvtTileRequest req{};
            req.virtual_tile_x = tx;
            req.virtual_tile_y = ty;
            req.backend = ModeABackend::Fp16;
            req.use_bc7_hints = false;
            cyntc::runtime::SvtPageSlot slot{};
            REQUIRE_MESSAGE(cache.streamTileAsync(decomp, gpu_asset, req, ctx.async_compute_queue,
                                                  ctx.async_command_pool, slot, nullptr, &err), err);
            CHECK(slot.ticket.value != 0u);
            if (!slots.empty()) CHECK(slot.ticket.value > slots.back().ticket.value);
            CHECK(cache.lastSubmitted().value == slot.ticket.value);
            slots.push_back(slot);
            reqs.push_back(req);
        }
    }
    // Invalid requests do not consume a slot nor submit anything.
    {
        cyntc::runtime::SvtTileRequest bad{};
        bad.mip_level = 9;
        cyntc::runtime::SvtPageSlot s{};
        std::string e;
        const auto last = cache.lastSubmitted().value;
        CHECK_FALSE(cache.streamTileAsync(decomp, gpu_asset, bad, ctx.async_compute_queue, ctx.async_command_pool,
                                          s, nullptr, &e));
        CHECK_FALSE(e.empty());
        CHECK(cache.lastSubmitted().value == last);
    }

    REQUIRE_MESSAGE(cache.wait(slots[1].ticket, &err), err);
    CHECK(cache.isComplete(slots[0].ticket));
    CHECK(cache.isComplete(slots[1].ticket));
    REQUIRE_MESSAGE(cache.waitIdle(&err), err);
    for (const auto& s : slots) CHECK(cache.isComplete(s.ticket));

    // Read the whole atlas back on the queue that wrote it (it stays owned by that queue family).
    const auto& atlas = cache.physicalCacheImage();
    const uint32_t atlas_bx = atlas.width / 4, atlas_by = atlas.height / 4;
    const VkDeviceSize atlas_bytes = static_cast<VkDeviceSize>(atlas_bx) * atlas_by * 16;
    cyntc::runtime::GpuBuffer rb{};
    REQUIRE_MESSAGE(ctx.runtime.createBuffer(atlas_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                             rb, &err), err);
    REQUIRE(submitOnce(ctx, ctx.async_compute_queue, ctx.async_command_pool, [&](VkCommandBuffer cmd) {
        VkImageMemoryBarrier b{};
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT;
        b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = atlas.image;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                             0, nullptr, 0, nullptr, 1, &b);
        VkBufferImageCopy region{};
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.imageExtent = {atlas.width, atlas.height, 1};
        vkCmdCopyImageToBuffer(cmd, atlas.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb.buffer, 1, &region);
        b.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0,
                             0, nullptr, 0, nullptr, 1, &b);
        VkBufferMemoryBarrier hb{};
        hb.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        hb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        hb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        hb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        hb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        hb.buffer = rb.buffer;
        hb.size = VK_WHOLE_SIZE;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0,
                             0, nullptr, 1, &hb, 0, nullptr);
        return true;
    }));
    std::vector<uint8_t> atlas_blocks(static_cast<size_t>(atlas_bytes));
    void* mapped = nullptr;
    REQUIRE(vkMapMemory(ctx.device, rb.memory, 0, atlas_bytes, 0, &mapped) == VK_SUCCESS);
    std::memcpy(atlas_blocks.data(), mapped, atlas_blocks.size());
    vkUnmapMemory(ctx.device, rb.memory);

    for (size_t i = 0; i < slots.size(); ++i) {
        cyntc::runtime::TileDecompressParams p{};
        p.tile_origin_px_x = static_cast<int32_t>(reqs[i].virtual_tile_x * cci.logical_tile_size) - 4;
        p.tile_origin_px_y = static_cast<int32_t>(reqs[i].virtual_tile_y * cci.logical_tile_size) - 4;
        p.tile_blocks_x = tile_blocks;
        p.tile_blocks_y = tile_blocks;
        p.format_override = cyntc::DesktopFormat::BC7;
        p.backend = ModeABackend::Fp16;
        p.use_bc7_hints = false;
        std::vector<uint8_t> ref;
        REQUIRE_MESSAGE(decomp.decompressMipToBlockBuffer(gpu_asset, p, ctx.async_compute_queue,
                                                          ctx.async_command_pool, ref, nullptr, &err), err);
        REQUIRE(ref.size() == static_cast<size_t>(tile_blocks) * tile_blocks * 16);
        size_t bad_rows = 0;
        const uint32_t sbx = slots[i].physical_px_x / 4, sby = slots[i].physical_px_y / 4;
        for (uint32_t y = 0; y < tile_blocks; ++y) {
            const uint8_t* a = atlas_blocks.data() + (static_cast<size_t>(sby + y) * atlas_bx + sbx) * 16;
            const uint8_t* r = ref.data() + static_cast<size_t>(y) * tile_blocks * 16;
            if (std::memcmp(a, r, static_cast<size_t>(tile_blocks) * 16) != 0) ++bad_rows;
        }
        INFO("tile " << i << " slot (" << slots[i].slot_x << "," << slots[i].slot_y << ")");
        CHECK(bad_rows == 0);
    }

    // Timed call: waits for its own submission and reports GPU time.
    {
        cyntc::runtime::SvtPageSlot s{};
        double us = -1.0;
        REQUIRE_MESSAGE(cache.streamTileAsync(decomp, gpu_asset, reqs[0], ctx.async_compute_queue,
                                              ctx.async_command_pool, s, &us, &err), err);
        CHECK(cache.isComplete(s.ticket));
        CHECK(us >= 0.0);
    }

    ctx.runtime.destroyBuffer(rb);
    cache.shutdown();
    decomp.shutdown();
    ctx.runtime.destroyAsset(gpu_asset);
}
