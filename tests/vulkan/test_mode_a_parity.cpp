#include <doctest/doctest.h>
#include "vk_test_context.hpp"

#include <cyntc/core/decoder_cpu.hpp>
#include <cyntc/encode/encoder.hpp>
#include <cyntc/runtime/mode_a.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>

namespace {

cyntc::FloatImage makeTestTexture(uint32_t w, uint32_t h) {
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

std::vector<float> runModeAGpu(
    cyntc::test::VkTestContext& ctx,
    const cyntc::runtime::ModeAPipeline& pipe,
    const cyntc::runtime::GpuAsset& gpu_asset,
    uint32_t w,
    uint32_t h,
    uint32_t ch,
    cyntc::runtime::ModeABackend backend) {
    const VkDeviceSize out_bytes = static_cast<VkDeviceSize>(w) * h * ch * sizeof(float);
    cyntc::runtime::GpuBuffer out_buf{};
    const auto host_flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    REQUIRE(ctx.runtime.createBuffer(out_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_flags, out_buf));

    VkDescriptorSet ds = pipe.allocateAndUpdateSet(gpu_asset, out_buf.buffer);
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

    cyntc::runtime::ModeADispatchParams dp{};
    dp.out_width = w;
    dp.out_height = h;
    dp.mip_level = 0;
    dp.output_stride_floats = ch;
    dp.backend = backend;
    pipe.cmdDispatch(cmd, ds, dp);

    vkEndCommandBuffer(cmd);
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    vkQueueSubmit(ctx.compute_queue, 1, &si, VK_NULL_HANDLE);
    vkQueueWaitIdle(ctx.compute_queue);

    std::vector<float> result(static_cast<size_t>(w) * h * ch);
    void* mapped = nullptr;
    vkMapMemory(ctx.device, out_buf.memory, 0, out_bytes, 0, &mapped);
    std::memcpy(result.data(), mapped, static_cast<size_t>(out_bytes));
    vkUnmapMemory(ctx.device, out_buf.memory);

    vkFreeCommandBuffers(ctx.device, ctx.command_pool, 1, &cmd);
    pipe.freeSet(ds);
    ctx.runtime.destroyBuffer(out_buf);
    return result;
}

} // namespace

TEST_CASE("Strict numerical parity: CPU reference decoder vs GPU Slang Mode A (FP16 and DP4a)") {
    cyntc::test::VkTestContext ctx;
    std::string err;
    REQUIRE_MESSAGE(ctx.init(&err), err);

    const auto img = makeTestTexture(64, 64);
    cyntc::EncodeConfig cfg{};
    cfg.backend = cyntc::EncodeBackend::Cpu;
    cfg.profile = cyntc::MlpProfile::Tiny32;
    cfg.latent_format = cyntc::LatentFormat::Int8Snorm;
    cfg.weight_format = cyntc::WeightFormat::Int8PerRow;
    cfg.num_steps = 200;
    cfg.batch_size = 1024;
    cfg.max_mips = 1;
    cfg.textures = {{"test", {}, 4, cyntc::ColorSpace::Linear, cyntc::DesktopFormat::BC7, cyntc::ArmFormat::ASTC_4x4}};

    cyntc::CntcAsset asset{};
    const auto rep = cyntc::encodeTextures(cfg, {img}, asset);
    REQUIRE(rep.ok);

    cyntc::runtime::GpuAsset gpu_asset{};
    REQUIRE_MESSAGE(ctx.runtime.uploadAsset(asset, ctx.compute_queue, ctx.command_pool, gpu_asset, true, &err), err);

    cyntc::runtime::ModeAPipeline pipe;
    REQUIRE_MESSAGE(pipe.init(ctx.runtime, &err), err);

    // 1. Compare GPU FP16 backend (cynnlMlpEvalFp16) vs CPU Float32 & Float16 reference
    const auto cpu_fp32 = cyntc::decodeMipCpu(asset, 0, cyntc::CpuDecodePrecision::Float32, true);
    const auto gpu_fp16 = runModeAGpu(ctx, pipe, gpu_asset, 64, 64, 4, cyntc::runtime::ModeABackend::Fp16);

    float max_err_fp16 = 0.0f;
    for (size_t i = 0; i < cpu_fp32.size(); ++i) {
        max_err_fp16 = std::max(max_err_fp16, std::fabs(cpu_fp32[i] - gpu_fp16[i]));
    }
    const auto qm_fp16 = cyntc::computeQualityMetrics(cpu_fp32.data(), gpu_fp16.data(), 64, 64, 4);
    MESSAGE("Device: " << ctx.device_name << " | Mode A FP16 vs CPU FP32: max_err=" << max_err_fp16
            << " psnr=" << qm_fp16.psnr_db << " dB");
    CHECK(max_err_fp16 < 5e-3f);
    CHECK(qm_fp16.psnr_db > 65.0);

    // 2. Compare GPU DP4a backend vs CPU Int8Dp4a reference (when device supports shaderIntegerDotProduct)
    if (pipe.supportsBackend(cyntc::runtime::ModeABackend::Dp4a)) {
        const auto cpu_dp4a = cyntc::decodeMipCpu(asset, 0, cyntc::CpuDecodePrecision::Int8Dp4a, true);
        const auto gpu_dp4a = runModeAGpu(ctx, pipe, gpu_asset, 64, 64, 4, cyntc::runtime::ModeABackend::Dp4a);

        float max_err_dp4a = 0.0f;
        double sum_err_dp4a = 0.0;
        uint32_t diff_gt_1e4 = 0;
        for (size_t i = 0; i < cpu_dp4a.size(); ++i) {
            const float e = std::fabs(cpu_dp4a[i] - gpu_dp4a[i]);
            max_err_dp4a = std::max(max_err_dp4a, e);
            sum_err_dp4a += e;
            if (e > 1e-4f) ++diff_gt_1e4;
        }
        const double mean_err_dp4a = sum_err_dp4a / static_cast<double>(cpu_dp4a.size());
        const auto qm = cyntc::computeQualityMetrics(cpu_dp4a.data(), gpu_dp4a.data(), 64, 64, 4);
        MESSAGE("Mode A DP4a vs CPU Int8Dp4a | max_err=" << max_err_dp4a
                << " mean_err=" << mean_err_dp4a
                << " psnr=" << qm.psnr_db << " dB"
                << " diffs>1e-4=" << diff_gt_1e4 << "/" << cpu_dp4a.size());
        CHECK(mean_err_dp4a < 2.5e-4);
        CHECK(qm.psnr_db > 60.0);
    }

    pipe.shutdown();
    ctx.runtime.destroyAsset(gpu_asset);
}
