#include <doctest/doctest.h>
#include "vk_test_context.hpp"

#include <cyntc/core/bcn_astc_ref.hpp>
#include <cyntc/core/decoder_cpu.hpp>
#include <cyntc/core/metrics.hpp>
#include <cyntc/encode/encoder.hpp>
#include <cyntc/runtime/mode_a.hpp>
#include <cyntc/runtime/tile_decompressor.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <vector>

namespace {

cyntc::FloatImage makeAstcTestTex(uint32_t w, uint32_t h, bool with_alpha) {
    cyntc::FloatImage img{w, h, 4, std::vector<float>(static_cast<size_t>(w) * h * 4)};
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(w);
            const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(h);
            const float r = std::hypot(u - 0.5f, v - 0.5f);
            const size_t i = (static_cast<size_t>(y) * w + x) * 4;
            img.pixels[i + 0] = 0.2f + 0.7f * (0.5f + 0.5f * std::sin(10.0f * u + 4.0f * v));
            img.pixels[i + 1] = 0.15f + 0.75f * (0.5f + 0.5f * std::cos(12.0f * r));
            img.pixels[i + 2] = 0.25f + 0.65f * (0.5f * u + 0.5f * (1.0f - v));
            img.pixels[i + 3] = with_alpha ? (0.15f + 0.8f * (0.5f + 0.5f * std::sin(8.0f * v))) : 1.0f;
        }
    }
    return img;
}

std::vector<float> decodeAstcBufferToRgbaFloat(
    const std::vector<uint8_t>& blocks,
    uint32_t width,
    uint32_t height,
    uint32_t bw,
    uint32_t bh) {
    const uint32_t bx = (width + bw - 1u) / bw;
    const uint32_t by = (height + bh - 1u) / bh;
    std::vector<float> out(static_cast<size_t>(width) * height * 4u, 0.0f);
    std::vector<uint8_t> blk_rgba(bw * bh * 4u);

    for (uint32_t gy = 0; gy < by; ++gy) {
        for (uint32_t gx = 0; gx < bx; ++gx) {
            const uint8_t* ptr = blocks.data() + (static_cast<size_t>(gy) * bx + gx) * 16u;
            REQUIRE(cyntc::ref::decodeAstcLdrBlock(ptr, bw, bh, blk_rgba.data()));
            for (uint32_t dy = 0; dy < bh; ++dy) {
                const uint32_t py = gy * bh + dy;
                if (py >= height) continue;
                for (uint32_t dx = 0; dx < bw; ++dx) {
                    const uint32_t px = gx * bw + dx;
                    if (px >= width) continue;
                    for (uint32_t c = 0; c < 4u; ++c) {
                        out[(static_cast<size_t>(py) * width + px) * 4u + c] =
                            static_cast<float>(blk_rgba[(dy * bw + dx) * 4u + c]) * (1.0f / 255.0f);
                    }
                }
            }
        }
    }
    return out;
}

} // namespace

TEST_CASE("Phase 3: Fused 1-pass GPU ASTC 4x4 & ASTC 6x6 (Opaque + Alpha) verified against Khronos spec decoder") {
    cyntc::test::VkTestContext ctx;
    std::string err;
    REQUIRE_MESSAGE(ctx.init(&err), err);

    const uint32_t W = 128, H = 128;
    cyntc::runtime::TileDecompressor decomp;
    REQUIRE_MESSAGE(decomp.init(ctx.runtime, &err), err);

    std::cout << "\n[Phase 3 ASTC 4x4 & 6x6 Verification on " << ctx.device_name
              << " | CoopMat=" << (decomp.supportsBackend(cyntc::runtime::ModeABackend::CoopMat) ? "YES" : "NO")
              << " | HW-ASTC=" << (ctx.runtime.capabilities().supports_astc_hw ? "YES" : "NO") << "]\n";

    for (bool with_alpha : {false, true}) {
        const auto orig = makeAstcTestTex(W, H, with_alpha);
        cyntc::EncodeConfig cfg{};
        cfg.backend = cyntc::EncodeBackend::Gpu;
        cfg.profile = cyntc::MlpProfile::Tiny32;
        cfg.max_mips = 1;
        cfg.num_steps = 500;
        cfg.batch_size = 4096;
        cfg.textures = {{"albedo", {}, 4, cyntc::ColorSpace::Linear, cyntc::DesktopFormat::BC7, cyntc::ArmFormat::ASTC_4x4}};

        cyntc::CntcAsset asset{};
        const auto rep = cyntc::encodeTextures(cfg, {orig}, asset);
        REQUIRE_MESSAGE(rep.ok, rep.error);

        cyntc::runtime::GpuAsset gpu_asset{};
        REQUIRE(ctx.runtime.uploadAsset(asset, ctx.compute_queue, ctx.command_pool, gpu_asset, true, &err));

        // 1) ASTC 4x4
        {
            cyntc::runtime::TileDecompressParams tp{};
            tp.tile_blocks_x = W / 4u;
            tp.tile_blocks_y = H / 4u;
            tp.arm_format_override = cyntc::ArmFormat::ASTC_4x4;
            std::vector<uint8_t> blocks;
            double us = 0.0;
            REQUIRE_MESSAGE(decomp.decompressMipToBlockBuffer(
                gpu_asset, tp, ctx.async_compute_queue, ctx.async_command_pool, blocks, &us, &err), err);

            const auto dec = decodeAstcBufferToRgbaFloat(blocks, W, H, 4, 4);
            const auto qm = cyntc::computeQualityMetrics(orig.pixels.data(), dec.data(), W, H, 4, 1.0);
            std::cout << "  ASTC 4x4 (" << (with_alpha ? "RGBA" : "RGB ") << ") | PSNR=" << qm.psnr_db
                      << " dB | SSIM=" << qm.ssim << " | GPU=" << us << " us\n";
            CHECK(qm.psnr_db > (with_alpha ? 30.0 : 34.0));
            CHECK(qm.ssim > 0.90);
        }

        // 2) ASTC 6x6
        {
            cyntc::runtime::TileDecompressParams tp{};
            tp.tile_blocks_x = (W + 5u) / 6u;
            tp.tile_blocks_y = (H + 5u) / 6u;
            tp.arm_format_override = cyntc::ArmFormat::ASTC_6x6;
            std::vector<uint8_t> blocks;
            double us = 0.0;
            REQUIRE_MESSAGE(decomp.decompressMipToBlockBuffer(
                gpu_asset, tp, ctx.async_compute_queue, ctx.async_command_pool, blocks, &us, &err), err);

            const auto dec = decodeAstcBufferToRgbaFloat(blocks, W, H, 6, 6);
            const auto qm = cyntc::computeQualityMetrics(orig.pixels.data(), dec.data(), W, H, 4, 1.0);
            std::cout << "  ASTC 6x6 (" << (with_alpha ? "RGBA" : "RGB ") << ") | PSNR=" << qm.psnr_db
                      << " dB | SSIM=" << qm.ssim << " | GPU=" << us << " us\n";
            CHECK(qm.psnr_db > (with_alpha ? 28.0 : 31.0));
            CHECK(qm.ssim > 0.85);
        }

        ctx.runtime.destroyAsset(gpu_asset);
    }

    decomp.shutdown();
}

TEST_CASE("Phase 3: Hardware Accelerations parity (VK_KHR_cooperative_matrix & VK_NV_cooperative_vector)") {
    cyntc::test::VkTestContext ctx;
    std::string err;
    REQUIRE_MESSAGE(ctx.init(&err), err);

    const uint32_t W = 64, H = 64;
    const auto orig = makeAstcTestTex(W, H, false);

    cyntc::EncodeConfig cfg{};
    cfg.backend = cyntc::EncodeBackend::Gpu;
    cfg.profile = cyntc::MlpProfile::Standard64;
    cfg.grid0_channels = 8;
    cfg.grid1_channels = 8;
    cfg.pos_encoding_dims = 16;
    cfg.max_mips = 1;
    cfg.num_steps = 400;
    cfg.batch_size = 4096;
    cfg.textures = {{"albedo", {}, 4, cyntc::ColorSpace::Linear, cyntc::DesktopFormat::BC7, cyntc::ArmFormat::ASTC_4x4}};

    cyntc::CntcAsset asset{};
    REQUIRE(cyntc::encodeTextures(cfg, {orig}, asset).ok);

    cyntc::runtime::GpuAsset gpu_asset{};
    REQUIRE(ctx.runtime.uploadAsset(asset, ctx.compute_queue, ctx.command_pool, gpu_asset, true, &err));

    cyntc::runtime::ModeAPipeline mode_a;
    cyntc::runtime::TileDecompressor decomp;
    REQUIRE(mode_a.init(ctx.runtime, &err));
    REQUIRE(decomp.init(ctx.runtime, &err));

    std::cout << "\n[Phase 3 Hardware Acceleration Parity on " << ctx.device_name << "]\n"
              << "  VK_KHR_cooperative_matrix : " << (decomp.supportsBackend(cyntc::runtime::ModeABackend::CoopMat) ? "ENABLED" : "fallback") << "\n"
              << "  VK_NV_cooperative_vector  : " << (mode_a.supportsBackend(cyntc::runtime::ModeABackend::CoopVec) ? "ENABLED" : "fallback") << "\n";

    // 1. VK_KHR_cooperative_matrix vs FP16 reference on BC7 blocks
    if (decomp.supportsBackend(cyntc::runtime::ModeABackend::CoopMat)) {
        cyntc::runtime::TileDecompressParams tp{};
        tp.tile_blocks_x = W / 4u;
        tp.tile_blocks_y = H / 4u;
        tp.format_override = cyntc::DesktopFormat::BC7;
        tp.use_bc7_hints = false;

        std::vector<uint8_t> blk_fp16, blk_cm;
        double us_fp16 = 0.0, us_cm = 0.0;
        tp.backend = cyntc::runtime::ModeABackend::Fp16;
        REQUIRE(decomp.decompressMipToBlockBuffer(gpu_asset, tp, ctx.async_compute_queue, ctx.async_command_pool, blk_fp16, &us_fp16, &err));
        tp.backend = cyntc::runtime::ModeABackend::CoopMat;
        REQUIRE(decomp.decompressMipToBlockBuffer(gpu_asset, tp, ctx.async_compute_queue, ctx.async_command_pool, blk_cm, &us_cm, &err));

        // Decode both BC7 block buffers with CPU reference decoder and check PSNR parity
        auto decodeBc7Buf = [&](const std::vector<uint8_t>& b) {
            std::vector<float> out(W * H * 4, 0.0f);
            uint8_t px[16 * 4]{};
            for (uint32_t by = 0; by < H / 4u; ++by) {
                for (uint32_t bx = 0; bx < W / 4u; ++bx) {
                    cyntc::ref::decodeBc7Block(b.data() + (by * (W / 4u) + bx) * 16u, px);
                    for (uint32_t dy = 0; dy < 4u; ++dy)
                        for (uint32_t dx = 0; dx < 4u; ++dx)
                            for (uint32_t c = 0; c < 4u; ++c)
                                out[((by * 4u + dy) * W + (bx * 4u + dx)) * 4u + c] = px[(dy * 4u + dx) * 4u + c] / 255.0f;
                }
            }
            return out;
        };
        const auto img_fp16 = decodeBc7Buf(blk_fp16);
        const auto img_cm   = decodeBc7Buf(blk_cm);
        const auto qm_cm_vs_fp16 = cyntc::computeQualityMetrics(img_fp16.data(), img_cm.data(), W, H, 4, 1.0);
        const auto qm_cm_vs_orig = cyntc::computeQualityMetrics(orig.pixels.data(), img_cm.data(), W, H, 4, 1.0);
        std::cout << "  CoopMat vs FP16 BC7 parity : " << qm_cm_vs_fp16.psnr_db << " dB | CoopMat E2E=" << qm_cm_vs_orig.psnr_db
                  << " dB (CoopMat=" << us_cm << " us vs FP16=" << us_fp16 << " us)\n";
        CHECK(qm_cm_vs_fp16.psnr_db > 45.0);
        CHECK(qm_cm_vs_orig.psnr_db > 33.0);
    }

    // 2. VK_NV_cooperative_vector vs CPU reference in Mode A
    if (mode_a.supportsBackend(cyntc::runtime::ModeABackend::CoopVec)) {
        const VkDeviceSize out_bytes = static_cast<VkDeviceSize>(W) * H * 4u * sizeof(float);
        cyntc::runtime::GpuBuffer out_buf{};
        REQUIRE(ctx.runtime.createBuffer(
            out_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, out_buf));

        VkDescriptorSet ds = mode_a.allocateAndUpdateSet(gpu_asset, out_buf.buffer, true);
        REQUIRE(ds != VK_NULL_HANDLE);

        VkCommandBufferAllocateInfo cbai{};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = ctx.command_pool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        vkAllocateCommandBuffers(ctx.device, &cbai, &cmd);

        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &bi);
        cyntc::runtime::ModeADispatchParams dp{W, H, 0, 4, cyntc::runtime::ModeABackend::CoopVec};
        mode_a.cmdDispatch(cmd, ds, dp);
        vkEndCommandBuffer(cmd);

        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        vkQueueSubmit(ctx.compute_queue, 1, &si, VK_NULL_HANDLE);
        vkQueueWaitIdle(ctx.compute_queue);

        std::vector<float> gpu_cv(W * H * 4u);
        void* p = nullptr;
        vkMapMemory(ctx.device, out_buf.memory, 0, out_bytes, 0, &p);
        std::memcpy(gpu_cv.data(), p, static_cast<size_t>(out_bytes));
        vkUnmapMemory(ctx.device, out_buf.memory);

        const auto cpu_ref = cyntc::decodeMipCpu(asset, 0, cyntc::CpuDecodePrecision::Float32, true);
        const auto qm = cyntc::computeQualityMetrics(cpu_ref.data(), gpu_cv.data(), W, H, 4, 1.0);
        std::cout << "  CoopVec Mode A vs CPU FP32 : PSNR=" << qm.psnr_db << " dB (SSIM=" << qm.ssim << ")\n";
        CHECK(qm.psnr_db > 50.0);

        vkFreeCommandBuffers(ctx.device, ctx.command_pool, 1, &cmd);
        mode_a.freeSet(ds);
        ctx.runtime.destroyBuffer(out_buf);
    }

    mode_a.shutdown();
    decomp.shutdown();
    ctx.runtime.destroyAsset(gpu_asset);
}

TEST_CASE("Phase 3: GPU Shared-MLP Cluster Mode (3 materials sharing mlp_id=99)") {
    const auto m0 = makeAstcTestTex(64, 64, false);
    const auto m1 = makeAstcTestTex(64, 64, true);
    auto m2 = makeAstcTestTex(64, 64, false);
    for (size_t i = 0; i < m2.pixels.size(); i += 4) {
        std::swap(m2.pixels[i + 0], m2.pixels[i + 2]);
    }

    cyntc::EncodeConfig cfg{};
    cfg.backend = cyntc::EncodeBackend::Gpu;
    cfg.profile = cyntc::MlpProfile::Standard64;
    cfg.mlp_id = 99u;
    cfg.num_steps = 500;
    cfg.batch_size = 8192;
    cfg.textures = {{"albedo", {}, 4, cyntc::ColorSpace::Linear, cyntc::DesktopFormat::BC7, cyntc::ArmFormat::ASTC_4x4}};

    std::vector<cyntc::CntcAsset> assets;
    const auto crep = cyntc::encodeTextureCluster(cfg, {{m0}, {m1}, {m2}}, assets);
    REQUIRE_MESSAGE(crep.ok, crep.error);
    REQUIRE(assets.size() == 3);
    CHECK(assets[0].grid_header.mlp_id == 99u);
    CHECK(assets[0].mlp_payload == assets[1].mlp_payload);
    CHECK(assets[1].mlp_payload == assets[2].mlp_payload);

    std::cout << "\n[Phase 3 GPU Shared-MLP Cluster (mlp_id=99, 3 materials, " << crep.total_encode_time_ms << " ms)]\n";
    for (size_t i = 0; i < assets.size(); ++i) {
        std::cout << "  Material " << i << " | PSNR FP32=" << crep.asset_reports[i].mip0_metrics_fp32.psnr_db
                  << " dB | DP4a=" << crep.asset_reports[i].mip0_metrics_dp4a.psnr_db << " dB\n";
        CHECK(crep.asset_reports[i].mip0_metrics_fp32.psnr_db > 30.0);
    }
}

TEST_CASE("Step 2: Fused 1-pass Multi-Output PBR (Albedo BC7 + Normal BC5 + ORM BC1) vs 3 separate passes") {
    cyntc::test::VkTestContext ctx;
    std::string err;
    REQUIRE_MESSAGE(ctx.init(&err), err);

    const uint32_t W = 128, H = 128;
    cyntc::FloatImage albedo{W, H, 4, std::vector<float>(W * H * 4)};
    cyntc::FloatImage normal{W, H, 2, std::vector<float>(W * H * 2)};
    cyntc::FloatImage orm{W, H, 3, std::vector<float>(W * H * 3)};

    for (uint32_t y = 0; y < H; ++y) {
        for (uint32_t x = 0; x < W; ++x) {
            const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(W);
            const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(H);
            const size_t p = static_cast<size_t>(y) * W + x;
            albedo.pixels[p * 4 + 0] = 0.25f + 0.65f * (0.5f + 0.5f * std::sin(8.0f * u + 4.0f * v));
            albedo.pixels[p * 4 + 1] = 0.20f + 0.70f * (0.5f + 0.5f * std::cos(10.0f * v));
            albedo.pixels[p * 4 + 2] = 0.30f + 0.55f * (0.5f * u + 0.5f * v);
            albedo.pixels[p * 4 + 3] = 1.0f;
            normal.pixels[p * 2 + 0] = 0.5f + 0.35f * std::sin(12.0f * u);
            normal.pixels[p * 2 + 1] = 0.5f + 0.35f * std::cos(12.0f * v);
            orm.pixels[p * 3 + 0] = 0.75f + 0.20f * std::cos(6.0f * u * v);
            orm.pixels[p * 3 + 1] = 0.25f + 0.60f * u;
            orm.pixels[p * 3 + 2] = 0.10f + 0.70f * v;
        }
    }

    cyntc::EncodeConfig cfg{};
    cfg.backend = cyntc::EncodeBackend::Gpu;
    cfg.profile = cyntc::MlpProfile::Standard64;
    cfg.max_mips = 1;
    cfg.num_steps = 500;
    cfg.batch_size = 4096;
    cfg.textures = {
        {"albedo", {}, 4, cyntc::ColorSpace::Linear, cyntc::DesktopFormat::BC7, cyntc::ArmFormat::ASTC_4x4},
        {"normal", {}, 2, cyntc::ColorSpace::NormalXY, cyntc::DesktopFormat::BC5, cyntc::ArmFormat::ASTC_4x4},
        {"orm",    {}, 3, cyntc::ColorSpace::Linear, cyntc::DesktopFormat::BC1, cyntc::ArmFormat::ASTC_4x4},
    };

    cyntc::CntcAsset asset{};
    const auto rep = cyntc::encodeTextures(cfg, {albedo, normal, orm}, asset);
    REQUIRE_MESSAGE(rep.ok, rep.error);

    cyntc::runtime::GpuAsset gpu_asset{};
    REQUIRE(ctx.runtime.uploadAsset(asset, ctx.compute_queue, ctx.command_pool, gpu_asset, true, &err));

    cyntc::runtime::TileDecompressor decomp;
    REQUIRE_MESSAGE(decomp.init(ctx.runtime, &err), err);

    const uint32_t bx = W / 4u, by = H / 4u;

    // 1) Fused 1-pass multi-output dispatch (Albedo BC7 + Normal BC5 + ORM BC1)
    cyntc::runtime::TileMultiOutputParams mp{};
    mp.tile_blocks_x = bx;
    mp.tile_blocks_y = by;
    mp.outputs.resize(3);
    mp.outputs[0].texture_index = 0;
    mp.outputs[1].texture_index = 1;
    mp.outputs[2].texture_index = 2;

    std::vector<std::vector<uint8_t>> fused_blocks;
    double us_fused = 0.0;
    REQUIRE_MESSAGE(decomp.decompressMultiMipToBlockBuffers(
        gpu_asset, mp, ctx.async_compute_queue, ctx.async_command_pool, fused_blocks, &us_fused, &err), err);
    REQUIRE(fused_blocks.size() == 3);

    // 2) Reference 3 separate passes
    std::vector<std::vector<uint8_t>> sep_blocks(3);
    double us_sep_total = 0.0;
    for (uint32_t i = 0; i < 3; ++i) {
        cyntc::runtime::TileDecompressParams tp{};
        tp.texture_index = i;
        tp.tile_blocks_x = bx;
        tp.tile_blocks_y = by;
        double us_i = 0.0;
        REQUIRE_MESSAGE(decomp.decompressMipToBlockBuffer(
            gpu_asset, tp, ctx.async_compute_queue, ctx.async_command_pool, sep_blocks[i], &us_i, &err), err);
        us_sep_total += us_i;
    }

    // Exact bit-for-bit equality between 1-pass fused and 3 separate passes!
    CHECK(fused_blocks[0] == sep_blocks[0]);
    CHECK(fused_blocks[1] == sep_blocks[1]);
    CHECK(fused_blocks[2] == sep_blocks[2]);

    // Decode all 3 outputs on CPU reference decoders and verify visual quality vs originals
    auto decodeBc7 = [&](const std::vector<uint8_t>& blk) {
        std::vector<float> out(W * H * 4, 0.0f);
        uint8_t rgba[64]{};
        for (uint32_t gy = 0; gy < by; ++gy)
            for (uint32_t gx = 0; gx < bx; ++gx) {
                cyntc::ref::decodeBc7Block(blk.data() + (gy * bx + gx) * 16u, rgba);
                for (uint32_t dy = 0; dy < 4; ++dy)
                    for (uint32_t dx = 0; dx < 4; ++dx)
                        for (uint32_t c = 0; c < 4; ++c)
                            out[((gy * 4 + dy) * W + (gx * 4 + dx)) * 4 + c] = rgba[(dy * 4 + dx) * 4 + c] / 255.0f;
            }
        return out;
    };
    auto decodeBc5 = [&](const std::vector<uint8_t>& blk) {
        std::vector<float> out(W * H * 2, 0.0f);
        uint8_t rg[32]{};
        for (uint32_t gy = 0; gy < by; ++gy)
            for (uint32_t gx = 0; gx < bx; ++gx) {
                cyntc::ref::decodeBc5Block(blk.data() + (gy * bx + gx) * 16u, rg);
                for (uint32_t dy = 0; dy < 4; ++dy)
                    for (uint32_t dx = 0; dx < 4; ++dx)
                        for (uint32_t c = 0; c < 2; ++c)
                            out[((gy * 4 + dy) * W + (gx * 4 + dx)) * 2 + c] = rg[(dy * 4 + dx) * 2 + c] / 255.0f;
            }
        return out;
    };
    auto decodeBc1 = [&](const std::vector<uint8_t>& blk) {
        std::vector<float> out(W * H * 3, 0.0f);
        uint8_t rgba[64]{};
        for (uint32_t gy = 0; gy < by; ++gy)
            for (uint32_t gx = 0; gx < bx; ++gx) {
                cyntc::ref::decodeBc1Block(blk.data() + (gy * bx + gx) * 8u, rgba);
                for (uint32_t dy = 0; dy < 4; ++dy)
                    for (uint32_t dx = 0; dx < 4; ++dx)
                        for (uint32_t c = 0; c < 3; ++c)
                            out[((gy * 4 + dy) * W + (gx * 4 + dx)) * 3 + c] = rgba[(dy * 4 + dx) * 4 + c] / 255.0f;
            }
        return out;
    };

    const auto q_alb = cyntc::computeQualityMetrics(albedo.pixels.data(), decodeBc7(fused_blocks[0]).data(), W, H, 4, 1.0);
    const auto q_nrm = cyntc::computeQualityMetrics(normal.pixels.data(), decodeBc5(fused_blocks[1]).data(), W, H, 2, 1.0);
    const auto q_orm = cyntc::computeQualityMetrics(orm.pixels.data(), decodeBc1(fused_blocks[2]).data(), W, H, 3, 1.0);

    // Also test Mode C decompressFullPackToImages (1-pass -> 3 native VkImages!)
    std::vector<cyntc::runtime::GpuCompressedImage> pack_imgs;
    double ms_pack = 0.0;
    cyntc::runtime::FullMultiDecompressOptions fmo{};
    REQUIRE_MESSAGE(decomp.decompressFullPackToImages(
        gpu_asset, fmo, ctx.async_compute_queue, ctx.async_command_pool, pack_imgs, &ms_pack, &err), err);
    REQUIRE(pack_imgs.size() == 3);
    for (auto& img : pack_imgs) ctx.runtime.destroyCompressedImage(img);

    std::cout << "\n[Step 2 Fused 1-Pass PBR 3-Map on " << ctx.device_name << "]\n"
              << "  Albedo BC7=" << q_alb.psnr_db << " dB | Normal BC5=" << q_nrm.psnr_db
              << " dB | ORM BC1=" << q_orm.psnr_db << " dB\n"
              << "  1-Pass Fused=" << us_fused << " us vs 3-Pass=" << us_sep_total
              << " us (" << (us_sep_total / std::max(us_fused, 1e-3)) << "x speedup)\n";
    CHECK(q_alb.psnr_db > 33.0);
    CHECK(q_nrm.psnr_db > 34.0);
    CHECK(q_orm.psnr_db > 32.0);

    decomp.shutdown();
    ctx.runtime.destroyAsset(gpu_asset);
}

TEST_CASE("Step 2: ASTC 6x6 CoopMat 2x2 super-block parity & Dynamic Upscale (128x128 -> 256x256)") {
    cyntc::test::VkTestContext ctx;
    std::string err;
    REQUIRE_MESSAGE(ctx.init(&err), err);

    const uint32_t W = 128, H = 128;
    const auto orig = makeAstcTestTex(W, H, false);
    const auto orig_2x = makeAstcTestTex(W * 2u, H * 2u, false);

    cyntc::EncodeConfig cfg{};
    cfg.backend = cyntc::EncodeBackend::Gpu;
    cfg.profile = cyntc::MlpProfile::Tiny32;
    cfg.max_mips = 1;
    cfg.num_steps = 500;
    cfg.batch_size = 4096;
    cfg.generate_bc7_hints = true; // Must be auto-disabled during 2x upscale!
    cfg.textures = {{"albedo", {}, 4, cyntc::ColorSpace::Linear, cyntc::DesktopFormat::BC7, cyntc::ArmFormat::ASTC_6x6}};

    cyntc::CntcAsset asset{};
    REQUIRE_MESSAGE(cyntc::encodeTextures(cfg, {orig}, asset).ok, "encode failed");

    cyntc::runtime::GpuAsset gpu_asset{};
    REQUIRE(ctx.runtime.uploadAsset(asset, ctx.compute_queue, ctx.command_pool, gpu_asset, true, &err));
    REQUIRE(gpu_asset.has_bc7_hints);

    cyntc::runtime::TileDecompressor decomp;
    REQUIRE_MESSAGE(decomp.init(ctx.runtime, &err), err);

    // 1. ASTC 6x6 CoopMat vs FP16 parity & speedup
    if (decomp.supportsBackend(cyntc::runtime::ModeABackend::CoopMat)) {
        cyntc::runtime::TileDecompressParams tp{};
        tp.tile_blocks_x = (W + 5u) / 6u;
        tp.tile_blocks_y = (H + 5u) / 6u;
        tp.arm_format_override = cyntc::ArmFormat::ASTC_6x6;

        std::vector<uint8_t> blk_fp16, blk_cm;
        double us_fp16 = 0.0, us_cm = 0.0;
        tp.backend = cyntc::runtime::ModeABackend::Fp16;
        REQUIRE(decomp.decompressMipToBlockBuffer(gpu_asset, tp, ctx.async_compute_queue, ctx.async_command_pool, blk_fp16, &us_fp16, &err));
        tp.backend = cyntc::runtime::ModeABackend::CoopMat;
        REQUIRE(decomp.decompressMipToBlockBuffer(gpu_asset, tp, ctx.async_compute_queue, ctx.async_command_pool, blk_cm, &us_cm, &err));

        const auto dec_fp16 = decodeAstcBufferToRgbaFloat(blk_fp16, W, H, 6, 6);
        const auto dec_cm   = decodeAstcBufferToRgbaFloat(blk_cm, W, H, 6, 6);
        const auto q_par  = cyntc::computeQualityMetrics(dec_fp16.data(), dec_cm.data(), W, H, 4, 1.0);
        const auto q_orig = cyntc::computeQualityMetrics(orig.pixels.data(), dec_cm.data(), W, H, 4, 1.0);
        std::cout << "\n[Step 2 ASTC 6x6 CoopMat on " << ctx.device_name << "]\n"
                  << "  CoopMat vs FP16 parity=" << q_par.psnr_db << " dB | E2E=" << q_orig.psnr_db
                  << " dB | CoopMat=" << us_cm << " us vs FP16=" << us_fp16
                  << " us (" << (us_fp16 / std::max(us_cm, 1e-3)) << "x speedup)\n";
        CHECK(q_par.psnr_db > 42.0);
        CHECK(q_orig.psnr_db > 34.0);
    }

    // 2. Dynamic 2x Upscale (128x128 .cntc with BCH7 hints -> 256x256 BC7)
    {
        const uint32_t UW = W * 2u, UH = H * 2u;
        const uint32_t ubx = UW / 4u, uby = UH / 4u;
        cyntc::runtime::TileDecompressParams tp{};
        tp.tile_blocks_x = ubx;
        tp.tile_blocks_y = uby;
        tp.output_width = UW;
        tp.output_height = UH;
        tp.use_bc7_hints = true; // Should be auto-ignored because target != native mip!

        std::vector<uint8_t> up_blocks;
        double us_up = 0.0;
        REQUIRE(decomp.decompressMipToBlockBuffer(gpu_asset, tp, ctx.async_compute_queue, ctx.async_command_pool, up_blocks, &us_up, &err));

        std::vector<float> dec_up(UW * UH * 4, 0.0f);
        uint8_t rgba[64]{};
        for (uint32_t gy = 0; gy < uby; ++gy)
            for (uint32_t gx = 0; gx < ubx; ++gx) {
                cyntc::ref::decodeBc7Block(up_blocks.data() + (gy * ubx + gx) * 16u, rgba);
                for (uint32_t dy = 0; dy < 4; ++dy)
                    for (uint32_t dx = 0; dx < 4; ++dx)
                        for (uint32_t c = 0; c < 4; ++c)
                            dec_up[((gy * 4 + dy) * UW + (gx * 4 + dx)) * 4 + c] = rgba[(dy * 4 + dx) * 4 + c] / 255.0f;
            }
        const auto q_up = cyntc::computeQualityMetrics(orig_2x.pixels.data(), dec_up.data(), UW, UH, 4, 1.0);
        std::cout << "[Step 2 Dynamic Upscale 128x128 -> 256x256 BC7 on " << ctx.device_name << "]\n"
                  << "  Upscale PSNR vs analytic 256x256=" << q_up.psnr_db << " dB | SSIM=" << q_up.ssim
                  << " | GPU=" << us_up << " us\n";
        CHECK(q_up.psnr_db > 33.0);
        CHECK(q_up.ssim > 0.92);
    }

    decomp.shutdown();
    ctx.runtime.destroyAsset(gpu_asset);
}
