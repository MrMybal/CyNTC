// How the latent grids are read on the GPU (cyntc::GridFlags): files of format 1, of format 2, and
// textures that repeat, in every mode and on every path.
#include <doctest/doctest.h>
#include "vk_test_context.hpp"

#include "../common/tiling.hpp"

#include <cyntc/core/decoder_cpu.hpp>
#include <cyntc/encode/encoder.hpp>
#include <cyntc/runtime/mode_a.hpp>
#include <cyntc/runtime/tile_decompressor.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

using cyntc::runtime::ModeABackend;

namespace {

cyntc::CntcAsset encodeTiled(uint32_t w, uint32_t h, bool wrap, cyntc::EncodeBackend backend, uint32_t steps,
                             cyntc::EncodeReport* out_report = nullptr) {
    cyntc::EncodeConfig cfg{};
    cfg.backend = backend;
    cfg.num_steps = steps;
    cfg.batch_size = 2048;
    cfg.max_mips = 1;
    cfg.generate_bc7_hints = true;
    cfg.wrap_x = cfg.wrap_y = wrap;
    cfg.textures = {{"tiled", {}, 4, cyntc::ColorSpace::Linear}};
    cyntc::CntcAsset asset{};
    const auto rep = cyntc::encodeTextures(cfg, {cyntc::test::makeTiledTexture(w, h, 4)}, asset);
    REQUIRE_MESSAGE(rep.ok, rep.error);
    if (out_report) *out_report = rep;
    return asset;
}

std::vector<float> runModeA(cyntc::test::VkTestContext& ctx, const cyntc::runtime::ModeAPipeline& pipe,
                            const cyntc::runtime::GpuAsset& asset, ModeABackend backend) {
    const size_t count = static_cast<size_t>(asset.width) * asset.height * 4u;
    std::string err;
    cyntc::runtime::GpuBuffer out{};
    REQUIRE_MESSAGE(ctx.runtime.createBuffer(count * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                             out, &err), err);
    VkDescriptorSet set = pipe.allocateAndUpdateSet(asset, out.buffer, backend == ModeABackend::CoopVec, &err);
    REQUIRE_MESSAGE(set != VK_NULL_HANDLE, err);
    cyntc::runtime::ModeADispatchParams dp{};
    dp.out_width = asset.width;
    dp.out_height = asset.height;
    dp.output_stride_floats = 4;
    dp.backend = backend;
    bool recorded = false;
    REQUIRE(ctx.submitAndWait(ctx.compute_queue, ctx.command_pool, [&](VkCommandBuffer cmd) {
        recorded = pipe.cmdDispatch(cmd, set, dp, &err);
        return true;
    }));
    REQUIRE_MESSAGE(recorded, err);
    std::vector<float> pixels(count);
    void* mapped = nullptr;
    REQUIRE(vkMapMemory(ctx.device, out.memory, 0, count * sizeof(float), 0, &mapped) == VK_SUCCESS);
    std::memcpy(pixels.data(), mapped, count * sizeof(float));
    vkUnmapMemory(ctx.device, out.memory);
    pipe.freeSet(set);
    ctx.runtime.destroyBuffer(out);
    return pixels;
}

} // namespace

TEST_CASE("Mode A reads the latent grids like the CPU decoder, whatever the rules of the file") {
    cyntc::test::VkTestContext ctx;
    std::string err;
    REQUIRE_MESSAGE(ctx.init(&err), err);
    cyntc::runtime::ModeAPipeline pipe;
    REQUIRE_MESSAGE(pipe.init(ctx.runtime, &err), err);

    auto asset = encodeTiled(70, 36, true, cyntc::EncodeBackend::Cpu, 60);
    std::vector<float> previous;
    for (const uint32_t flags : {static_cast<uint32_t>(cyntc::kGridFlagNone), // a file of format 1
                                 static_cast<uint32_t>(cyntc::kGridFlagUnclampedNext),
                                 static_cast<uint32_t>(cyntc::kGridFlagUnclampedNext | cyntc::kGridFlagWrapX),
                                 static_cast<uint32_t>(cyntc::kGridFlagUnclampedNext | cyntc::kGridFlagWrapY),
                                 static_cast<uint32_t>(cyntc::kKnownGridFlags)}) {
        CAPTURE(flags);
        asset.grid_header.flags = flags;
        cyntc::runtime::GpuAsset gpu{};
        REQUIRE_MESSAGE(ctx.runtime.uploadAsset(asset, ctx.compute_queue, ctx.command_pool, gpu, true, &err), err);
        for (const auto backend : {ModeABackend::Fp16, ModeABackend::Dp4a, ModeABackend::CoopVec}) {
            if (!pipe.supportsBackend(backend)) continue;
            CAPTURE(static_cast<int>(backend));
            const auto precision = backend == ModeABackend::Dp4a ? cyntc::CpuDecodePrecision::Int8Dp4a
                                                                 : cyntc::CpuDecodePrecision::Float32;
            const auto cpu = cyntc::decodeMipCpu(asset, 0, precision, true);
            const auto got = runModeA(ctx, pipe, gpu, backend);
            REQUIRE(got.size() == cpu.size());
            // The left and top borders are where the rules differ.
            float worst = 0.0f;
            for (size_t i = 0; i < got.size(); ++i) worst = std::max(worst, std::fabs(got[i] - cpu[i]));
            CHECK(worst < 0.01f);
            if (backend == ModeABackend::Fp16) {
                float change = 1.0f;
                if (!previous.empty()) {
                    change = 0.0f;
                    for (size_t i = 0; i < got.size(); ++i) change = std::max(change, std::fabs(got[i] - previous[i]));
                }
                CHECK(change > 0.02f); // each rule gives other pixels: the flags are really read
                previous = got;
            }
        }
        ctx.runtime.destroyAsset(gpu);
    }
    pipe.shutdown();
}

TEST_CASE("Modes B/C: the border of a tile holds the blocks of the opposite edge when the texture repeats") {
    cyntc::test::VkTestContext ctx;
    std::string err;
    REQUIRE_MESSAGE(ctx.init(&err), err);
    cyntc::runtime::TileDecompressor decomp;
    REQUIRE_MESSAGE(decomp.init(ctx.runtime, &err), err);

    constexpr uint32_t W = 96, H = 48; // whole numbers of 4x4 and of 6x6 blocks
    for (const bool wrap : {false, true}) {
        CAPTURE(wrap);
        const auto asset = encodeTiled(W, H, wrap, cyntc::EncodeBackend::Cpu, 60);
        cyntc::runtime::GpuAsset gpu{};
        REQUIRE_MESSAGE(ctx.runtime.uploadAsset(asset, ctx.compute_queue, ctx.command_pool, gpu, true, &err), err);
        REQUIRE(gpu.has_bc7_hints);
        for (const auto backend : {ModeABackend::Fp16, ModeABackend::Dp4a, ModeABackend::CoopMat}) {
            for (const int kind : {0, 1, 2}) { // BC7, BC7 with hints, ASTC 6x6
                const bool astc = (kind == 2);
                if (!decomp.supportsBackend(backend)) continue;
                CAPTURE(static_cast<int>(backend));
                CAPTURE(kind);
                const uint32_t dim = astc ? 6u : 4u, bx = W / dim, by = H / dim;
                // One tile with the whole texture and a border of two blocks on each side.
                cyntc::runtime::TileDecompressParams p{};
                p.tile_origin_px_x = p.tile_origin_px_y = -2 * static_cast<int32_t>(dim);
                p.tile_blocks_x = bx + 4u;
                p.tile_blocks_y = by + 4u;
                p.backend = backend;
                p.use_bc7_hints = (kind == 1);
                if (astc) p.arm_format_override = cyntc::ArmFormat::ASTC_6x6;
                else p.format_override = cyntc::DesktopFormat::BC7;
                std::vector<uint8_t> blocks;
                REQUIRE_MESSAGE(decomp.decompressMipToBlockBuffer(gpu, p, ctx.async_compute_queue, ctx.async_command_pool,
                                                                  blocks, nullptr, &err), err);
                size_t border = 0, different = 0;
                for (uint32_t y = 0; y < by + 4u; ++y) {
                    for (uint32_t x = 0; x < bx + 4u; ++x) {
                        const uint32_t ix = (x + bx - 2u) % bx + 2u, iy = (y + by - 2u) % by + 2u; // same block, inside
                        if (ix == x && iy == y) continue;
                        ++border;
                        different += std::memcmp(&blocks[(static_cast<size_t>(y) * (bx + 4u) + x) * 16u],
                                                 &blocks[(static_cast<size_t>(iy) * (bx + 4u) + ix) * 16u], 16) != 0;
                    }
                }
                REQUIRE(border == static_cast<size_t>(bx + 4u) * (by + 4u) - static_cast<size_t>(bx) * by);
                if (wrap) CHECK(different == 0);
                else CHECK(different > border / 2u); // the edge pixels are held
            }
        }
        ctx.runtime.destroyAsset(gpu);
    }
    decomp.shutdown();
}

TEST_CASE("GPU encoder: a texture that repeats has no seam, for the same quality as the CPU encoder") {
    REQUIRE(cyntc::isGpuEncoderAvailable(nullptr));
    cyntc::EncodeReport cpu{}, gpu{};
    encodeTiled(64, 64, true, cyntc::EncodeBackend::Cpu, 400, &cpu);
    const auto asset = encodeTiled(64, 64, true, cyntc::EncodeBackend::Gpu, 400, &gpu);
    CHECK(asset.grid_header.flags == cyntc::kKnownGridFlags);
    const auto seam = cyntc::test::measureSeam(asset, 0);
    MESSAGE("step at the seam " << seam.along_x << " (x) " << seam.along_y << " (y), GPU " << gpu.mip0_metrics_fp32.psnr_db
            << " dB, CPU " << cpu.mip0_metrics_fp32.psnr_db << " dB");
    CHECK(seam.along_x < 2e-3f);
    CHECK(seam.along_y < 2e-3f);
    CHECK(gpu.mip0_metrics_fp32.psnr_db > cpu.mip0_metrics_fp32.psnr_db - 2.0);
}
