#include <doctest/doctest.h>
#include "vk_test_context.hpp"

#include <cyntc/core/bcn_astc_ref.hpp>
#include <cyntc/core/decoder_cpu.hpp>
#include <cyntc/core/metrics.hpp>
#include <cyntc/encode/encoder.hpp>
#include <cyntc/runtime/svt_cache.hpp>
#include <cyntc/runtime/tile_decompressor.hpp>

#include "hw_sample_verify_spv.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

namespace {

struct HwSampleVerifyPC {
    uint32_t out_width;
    uint32_t out_height;
    float    uv_min_x;
    float    uv_min_y;
    float    uv_max_x;
    float    uv_max_y;
    float    mip_lod;
    uint32_t reserved;
};

// Sample a native hardware BCn VkImage via GPU texture unit (VK_FILTER_LINEAR) and read back float4 pixels
std::vector<float> sampleCompressedImageOnGpu(
    cyntc::test::VkTestContext& ctx,
    VkImageView view,
    VkSampler sampler,
    uint32_t out_w,
    uint32_t out_h,
    float uv_min_x = 0.0f,
    float uv_min_y = 0.0f,
    float uv_max_x = 1.0f,
    float uv_max_y = 1.0f,
    float mip_lod = 0.0f) {
    VkDevice dev = ctx.device;

    VkDescriptorSetLayoutBinding bindings[2]{};
    bindings[0].binding = 0;
    bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    bindings[0].descriptorCount = 1;
    bindings[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    bindings[1].binding = 1;
    bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[1].descriptorCount = 1;
    bindings[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = 2;
    dslci.pBindings = bindings;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    REQUIRE(vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &dsl) == VK_SUCCESS);

    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(HwSampleVerifyPC)};
    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &dsl;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    VkPipelineLayout pl = VK_NULL_HANDLE;
    REQUIRE(vkCreatePipelineLayout(dev, &plci, nullptr, &pl) == VK_SUCCESS);

    const auto spv = cyntc::shaders::getHwSampleVerifySpv();
    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = spv.size_bytes();
    smci.pCode = spv.data();
    VkShaderModule sm = VK_NULL_HANDLE;
    REQUIRE(vkCreateShaderModule(dev, &smci, nullptr, &sm) == VK_SUCCESS);

    VkComputePipelineCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = sm;
    cpci.stage.pName = "mainHwSampleVerify";
    cpci.layout = pl;
    VkPipeline pipe = VK_NULL_HANDLE;
    REQUIRE(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe) == VK_SUCCESS);

    VkDescriptorPoolSize dps[2] = {
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
    };
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 1;
    dpci.poolSizeCount = 2;
    dpci.pPoolSizes = dps;
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    REQUIRE(vkCreateDescriptorPool(dev, &dpci, nullptr, &dpool) == VK_SUCCESS);

    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = dpool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &dsl;
    VkDescriptorSet ds = VK_NULL_HANDLE;
    REQUIRE(vkAllocateDescriptorSets(dev, &dsai, &ds) == VK_SUCCESS);

    const VkDeviceSize out_bytes = static_cast<VkDeviceSize>(out_w) * out_h * 4u * sizeof(float);
    cyntc::runtime::GpuBuffer out_buf{};
    REQUIRE(ctx.runtime.createBuffer(
        out_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, out_buf));

    VkDescriptorImageInfo img_info{sampler, view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorBufferInfo buf_info{out_buf.buffer, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet writes[2]{};
    writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[0].dstSet = ds;
    writes[0].dstBinding = 0;
    writes[0].descriptorCount = 1;
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    writes[0].pImageInfo = &img_info;
    writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[1].dstSet = ds;
    writes[1].dstBinding = 1;
    writes[1].descriptorCount = 1;
    writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[1].pBufferInfo = &buf_info;
    vkUpdateDescriptorSets(dev, 2, writes, 0, nullptr);

    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = ctx.command_pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    vkAllocateCommandBuffers(dev, &cbai, &cmd);

    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &bi);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, nullptr);
    HwSampleVerifyPC pc{out_w, out_h, uv_min_x, uv_min_y, uv_max_x, uv_max_y, mip_lod, 0u};
    vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cmd, (out_w + 7u) / 8u, (out_h + 7u) / 8u, 1u);
    vkEndCommandBuffer(cmd);

    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    vkQueueSubmit(ctx.compute_queue, 1, &si, VK_NULL_HANDLE);
    vkQueueWaitIdle(ctx.compute_queue);

    std::vector<float> rgba(static_cast<size_t>(out_w) * out_h * 4u);
    void* mapped = nullptr;
    vkMapMemory(dev, out_buf.memory, 0, out_bytes, 0, &mapped);
    std::memcpy(rgba.data(), mapped, static_cast<size_t>(out_bytes));
    vkUnmapMemory(dev, out_buf.memory);

    vkFreeCommandBuffers(dev, ctx.command_pool, 1, &cmd);
    ctx.runtime.destroyBuffer(out_buf);
    vkDestroyPipeline(dev, pipe, nullptr);
    vkDestroyShaderModule(dev, sm, nullptr);
    vkDestroyPipelineLayout(dev, pl, nullptr);
    vkDestroyDescriptorPool(dev, dpool, nullptr);
    vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
    return rgba;
}

cyntc::FloatImage makeColorAndEdgeTex(uint32_t w, uint32_t h) {
    cyntc::FloatImage img{w, h, 4, std::vector<float>(static_cast<size_t>(w) * h * 4)};
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(w);
            const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(h);
            const float r = std::hypot(u - 0.5f, v - 0.5f);
            const bool checker = (((x >> 4) ^ (y >> 4)) & 1u) != 0;
            const size_t i = (static_cast<size_t>(y) * w + x) * 4;
            img.pixels[i + 0] = checker ? (0.75f + 0.2f * std::sin(12.0f * u)) : (0.15f + 0.25f * v);
            img.pixels[i + 1] = 0.2f + 0.65f * (0.5f + 0.5f * std::cos(10.0f * r));
            img.pixels[i + 2] = checker ? 0.25f : (0.65f + 0.25f * u);
            img.pixels[i + 3] = 1.0f;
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

} // namespace

TEST_CASE("The CPU reference BC7 decoder agrees with the texture unit on every mode") {
    cyntc::test::VkTestContext ctx;
    std::string err;
    REQUIRE_MESSAGE(ctx.init(&err), err);

    // Random blocks, 2048 of each mode: every partition and every bit of every field gets used.
    constexpr uint32_t kSize = 512, kBlocks = (kSize / 4u) * (kSize / 4u);
    if (!ctx.runtime.isFormatUsable(VK_FORMAT_BC7_UNORM_BLOCK, &err)) {
        MESSAGE("BC7 textures not available: " << err);
        return;
    }
    std::vector<uint8_t> blocks(static_cast<size_t>(kBlocks) * 16u);
    std::mt19937 rng(3);
    for (auto& b : blocks) b = static_cast<uint8_t>(rng() >> 24);
    for (uint32_t b = 0; b < kBlocks; ++b) {
        const uint32_t mode = b % 8u;
        blocks[b * 16u] = static_cast<uint8_t>((blocks[b * 16u] | 1u) << mode); // lowest set bit = the mode
    }

    cyntc::runtime::GpuBuffer staging{};
    REQUIRE_MESSAGE(ctx.runtime.createBuffer(blocks.size(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                             staging, &err), err);
    void* mapped = nullptr;
    REQUIRE(vkMapMemory(ctx.device, staging.memory, 0, blocks.size(), 0, &mapped) == VK_SUCCESS);
    std::memcpy(mapped, blocks.data(), blocks.size());
    vkUnmapMemory(ctx.device, staging.memory);
    cyntc::runtime::GpuCompressedImage img{};
    REQUIRE_MESSAGE(ctx.runtime.createCompressedImage(kSize, kSize, 1, VK_FORMAT_BC7_UNORM_BLOCK,
                                                      VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, img, &err), err);
    REQUIRE(ctx.submitAndWait(ctx.compute_queue, ctx.command_pool, [&](VkCommandBuffer cmd) {
        VkImageMemoryBarrier2 ib{};
        ib.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        ib.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        ib.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        ib.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        ib.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        ib.srcQueueFamilyIndex = ib.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        ib.image = img.image;
        ib.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkDependencyInfo di{};
        di.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        di.imageMemoryBarrierCount = 1;
        di.pImageMemoryBarriers = &ib;
        vkCmdPipelineBarrier2(cmd, &di);
        VkBufferImageCopy copy{};
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.imageExtent = {kSize, kSize, 1};
        vkCmdCopyBufferToImage(cmd, staging.buffer, img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
        ib.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        ib.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        ib.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        ib.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
        ib.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        ib.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        vkCmdPipelineBarrier2(cmd, &di);
        return true;
    }));

    VkSamplerCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sci.magFilter = VK_FILTER_NEAREST;
    sci.minFilter = VK_FILTER_NEAREST;
    VkSampler sampler = VK_NULL_HANDLE;
    REQUIRE(vkCreateSampler(ctx.device, &sci, nullptr, &sampler) == VK_SUCCESS);
    const auto hw = sampleCompressedImageOnGpu(ctx, img.view, sampler, kSize, kSize);

    std::array<uint32_t, 8> wrong{};
    for (uint32_t b = 0; b < kBlocks; ++b) {
        uint8_t rgba[64];
        cyntc::ref::decodeBc7Block(blocks.data() + b * 16u, rgba);
        const uint32_t bx = (b % (kSize / 4u)) * 4u, by = (b / (kSize / 4u)) * 4u;
        bool same = true;
        for (uint32_t i = 0; i < 16u; ++i) {
            const float* px = hw.data() + (static_cast<size_t>(by + i / 4u) * kSize + bx + i % 4u) * 4u;
            for (uint32_t c = 0; c < 4u; ++c) same = same && std::lround(px[c] * 255.0f) == rgba[i * 4u + c];
        }
        wrong[b % 8u] += !same;
    }
    for (uint32_t mode = 0; mode < 8u; ++mode) {
        CAPTURE(mode);
        CHECK(wrong[mode] == 0u);
    }
    vkDestroySampler(ctx.device, sampler, nullptr);
    ctx.runtime.destroyCompressedImage(img);
    ctx.runtime.destroyBuffer(staging);
}

TEST_CASE("Mode C Fused 1-pass Latent -> MLP -> BC1/BC3/BC4/BC5/BC7 (fast & BCH7 hints) + HW Sample verification") {
    cyntc::test::VkTestContext ctx;
    std::string err;
    REQUIRE_MESSAGE(ctx.init(&err), err);

    const uint32_t W = 128, H = 128;
    const auto orig = makeColorAndEdgeTex(W, H);

    cyntc::EncodeConfig cfg{};
    cfg.backend = cyntc::EncodeBackend::Gpu;
    cfg.profile = cyntc::MlpProfile::Tiny32;
    cfg.grid0_channels = 8;
    cfg.grid1_channels = 8;
    cfg.pos_encoding_dims = 16;
    cfg.max_mips = 3;
    cfg.generate_mipmaps = true;
    cfg.generate_bc7_hints = true;
    cfg.num_steps = 900;
    cfg.batch_size = 8192;
    cfg.textures = {{"albedo", {}, 4, cyntc::ColorSpace::Linear, cyntc::DesktopFormat::BC7, cyntc::ArmFormat::ASTC_4x4}};

    cyntc::CntcAsset asset{};
    const auto rep = cyntc::encodeTextures(cfg, {orig}, asset);
    REQUIRE_MESSAGE(rep.ok, rep.error);
    CHECK((asset.header.flags & cyntc::kFileFlagHasBc7Hints) != 0u);

    cyntc::runtime::GpuAsset gpu_asset{};
    REQUIRE_MESSAGE(ctx.runtime.uploadAsset(asset, ctx.compute_queue, ctx.command_pool, gpu_asset, true, &err), err);
    CHECK(gpu_asset.has_bc7_hints);

    cyntc::runtime::TileDecompressor decomp;
    REQUIRE_MESSAGE(decomp.init(ctx.runtime, &err), err);

    // CPU reference matching the backend the tile decoder resolves to: CoopMat -> float32, DP4a -> exact
    // int8, otherwise FP16 (e.g. lavapipe, which reports no accelerated packed 4x8-bit dot product).
    const auto backend = decomp.resolveBackend(cyntc::runtime::ModeABackend::Auto);
    const auto ntc_prec = backend == cyntc::runtime::ModeABackend::CoopMat ? cyntc::CpuDecodePrecision::Float32
                        : backend == cyntc::runtime::ModeABackend::Dp4a    ? cyntc::CpuDecodePrecision::Int8Dp4a
                                                                           : cyntc::CpuDecodePrecision::Float16;
    const auto ntc_ref = cyntc::decodeMipCpu(asset, 0, ntc_prec, true);

    VkSamplerCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sci.magFilter = VK_FILTER_NEAREST;
    sci.minFilter = VK_FILTER_NEAREST;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    VkSampler sampler = VK_NULL_HANDLE;
    REQUIRE(vkCreateSampler(ctx.device, &sci, nullptr, &sampler) == VK_SUCCESS);

    const struct {
        const char* name;
        cyntc::DesktopFormat fmt;
        bool hints;
        uint32_t cmp_ch;
        double min_bcn_vs_ntc_psnr;
        double min_e2e_psnr;
    } cases[] = {
        {"BC1",        cyntc::DesktopFormat::BC1, false, 3, 32.0, 29.0},
        {"BC3",        cyntc::DesktopFormat::BC3, false, 4, 33.0, 30.0},
        {"BC4",        cyntc::DesktopFormat::BC4, false, 1, 44.0, 28.0},
        {"BC5",        cyntc::DesktopFormat::BC5, false, 2, 44.0, 30.0},
        {"BC7 (fast)", cyntc::DesktopFormat::BC7, false, 4, 35.5, 31.0},
        {"BC7 (BCH7)", cyntc::DesktopFormat::BC7, true,  4, 35.0, 31.0},
    };

    std::cout << "\n[Mode C HW-Sampled BCn Verification on " << ctx.device_name
              << " | AsyncCompute=" << (ctx.has_dedicated_async_compute ? "Dedicated" : "Shared")
              << " | NTC DP4a baseline=" << rep.mip0_metrics_dp4a.psnr_db << " dB]\n";

    for (const auto& c : cases) {
        cyntc::runtime::FullDecompressOptions opts{};
        opts.texture_index = 0;
        opts.format_override = c.fmt;
        opts.use_bc7_hints = c.hints;
        opts.force_unorm_view = true;

        cyntc::runtime::GpuCompressedImage img{};
        double gpu_ms = 0.0;
        REQUIRE_MESSAGE(decomp.decompressFullTextureToImage(
            gpu_asset, opts, ctx.async_compute_queue, ctx.async_command_pool, img, &gpu_ms, &err), err);
        CHECK(img.mip_levels == 3);

        // Hardware GPU texture unit sample of the compressed VkImage
        const auto hw_rgba = sampleCompressedImageOnGpu(ctx, img.view, sampler, W, H);

        // Compare first cmp_ch channels against both original (end-to-end) and NTC DP4a (pure BCn encoder fidelity)
        std::vector<float> ref_slice(static_cast<size_t>(W) * H * c.cmp_ch);
        std::vector<float> ntc_slice(static_cast<size_t>(W) * H * c.cmp_ch);
        std::vector<float> hw_slice(static_cast<size_t>(W) * H * c.cmp_ch);
        for (size_t p = 0; p < static_cast<size_t>(W) * H; ++p) {
            for (uint32_t ch = 0; ch < c.cmp_ch; ++ch) {
                ref_slice[p * c.cmp_ch + ch] = orig.pixels[p * 4 + ch];
                ntc_slice[p * c.cmp_ch + ch] = std::clamp(ntc_ref[p * 4 + ch], 0.0f, 1.0f);
                hw_slice[p * c.cmp_ch + ch] = hw_rgba[p * 4 + ch];
            }
        }
        const auto qm_e2e = cyntc::computeQualityMetrics(ref_slice.data(), hw_slice.data(), W, H, c.cmp_ch, 1.0);
        const auto qm_bcn = cyntc::computeQualityMetrics(ntc_slice.data(), hw_slice.data(), W, H, c.cmp_ch, 1.0);
        std::cout << "  " << c.name
                  << " | BCn-vs-NTC=" << qm_bcn.psnr_db << " dB"
                  << " | E2E-vs-Orig=" << qm_e2e.psnr_db << " dB (SSIM=" << qm_e2e.ssim << ")"
                  << " | GPU=" << gpu_ms << " ms\n";
        CHECK(qm_bcn.psnr_db > c.min_bcn_vs_ntc_psnr);
        CHECK(qm_e2e.psnr_db > c.min_e2e_psnr);

        ctx.runtime.destroyCompressedImage(img);
    }

    vkDestroySampler(ctx.device, sampler, nullptr);
    decomp.shutdown();
    ctx.runtime.destroyAsset(gpu_asset);
}

TEST_CASE("Mode C Fused 1-pass HDR -> BC6H_UFLOAT + HW Sample verification") {
    cyntc::test::VkTestContext ctx;
    std::string err;
    REQUIRE_MESSAGE(ctx.init(&err), err);

    const uint32_t W = 128, H = 128;
    const auto hdr = makeHdrTex(W, H);

    cyntc::EncodeConfig cfg{};
    cfg.backend = cyntc::EncodeBackend::Gpu;
    cfg.profile = cyntc::MlpProfile::Tiny32;
    cfg.max_mips = 1;
    cfg.num_steps = 400;
    cfg.batch_size = 4096;
    cfg.textures = {{"skybox_hdr", {}, 3, cyntc::ColorSpace::HDR_Log, cyntc::DesktopFormat::BC6H, cyntc::ArmFormat::None}};

    cyntc::CntcAsset asset{};
    const auto rep = cyntc::encodeTextures(cfg, {hdr}, asset);
    REQUIRE_MESSAGE(rep.ok, rep.error);

    cyntc::runtime::GpuAsset gpu_asset{};
    REQUIRE_MESSAGE(ctx.runtime.uploadAsset(asset, ctx.compute_queue, ctx.command_pool, gpu_asset, true, &err), err);

    cyntc::runtime::TileDecompressor decomp;
    REQUIRE_MESSAGE(decomp.init(ctx.runtime, &err), err);

    // CPU reference matching the backend the tile decoder resolves to: CoopMat -> float32, DP4a -> exact
    // int8, otherwise FP16 (e.g. lavapipe, which reports no accelerated packed 4x8-bit dot product).
    const auto backend = decomp.resolveBackend(cyntc::runtime::ModeABackend::Auto);
    const auto ntc_prec = backend == cyntc::runtime::ModeABackend::CoopMat ? cyntc::CpuDecodePrecision::Float32
                        : backend == cyntc::runtime::ModeABackend::Dp4a    ? cyntc::CpuDecodePrecision::Int8Dp4a
                                                                           : cyntc::CpuDecodePrecision::Float16;
    const auto ntc_ref = cyntc::decodeMipCpu(asset, 0, ntc_prec, true);

    cyntc::runtime::FullDecompressOptions opts{};
    opts.format_override = cyntc::DesktopFormat::BC6H;
    cyntc::runtime::GpuCompressedImage img{};
    REQUIRE_MESSAGE(decomp.decompressFullTextureToImage(
        gpu_asset, opts, ctx.async_compute_queue, ctx.async_command_pool, img, nullptr, &err), err);

    VkSamplerCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sci.magFilter = VK_FILTER_NEAREST;
    sci.minFilter = VK_FILTER_NEAREST;
    VkSampler sampler = VK_NULL_HANDLE;
    REQUIRE(vkCreateSampler(ctx.device, &sci, nullptr, &sampler) == VK_SUCCESS);

    const auto hw_rgba = sampleCompressedImageOnGpu(ctx, img.view, sampler, W, H);

    // Evaluate log-domain PSNR for HDR values (range ~[0..9])
    std::vector<float> ref_log(W * H * 3), hw_log(W * H * 3);
    for (size_t p = 0; p < W * H; ++p) {
        for (uint32_t c = 0; c < 3; ++c) {
            ref_log[p * 3 + c] = std::log2(hdr.pixels[p * 3 + c] + 1.0f);
            hw_log[p * 3 + c] = std::log2(std::max(hw_rgba[p * 4 + c], 0.0f) + 1.0f);
        }
    }
    const auto qm = cyntc::computeQualityMetrics(ref_log.data(), hw_log.data(), W, H, 3, 3.5);
    std::cout << "  BC6H HDR   | Log-PSNR=" << qm.psnr_db << " dB | SSIM=" << qm.ssim << "\n";
    CHECK(qm.psnr_db > 28.0);
    ctx.runtime.destroyCompressedImage(img);

    // The other formats keep [0, 1]: refused in Mode C, in Mode B and in the page cache, not clamped in silence.
    const float brightest = *std::max_element(hdr.pixels.begin(), hdr.pixels.end());
    REQUIRE(brightest > 4.0f);
    const auto refused = [&](const cyntc::runtime::GpuAsset& a, cyntc::DesktopFormat desktop, cyntc::ArmFormat arm) {
        CAPTURE(std::string(cyntc::toString(desktop)));
        CAPTURE(std::string(cyntc::toString(arm)));
        std::string e;
        cyntc::runtime::FullDecompressOptions full{};
        full.format_override = desktop;
        full.arm_format_override = arm;
        cyntc::runtime::GpuCompressedImage lossy{};
        const bool done = decomp.decompressFullTextureToImage(a, full, ctx.async_compute_queue, ctx.async_command_pool,
                                                              lossy, nullptr, &e);
        if (done && arm == cyntc::ArmFormat::None) {
            const auto got = sampleCompressedImageOnGpu(ctx, lossy.view, sampler, W, H);
            float most = 0.0f;
            for (size_t p = 0; p < static_cast<size_t>(W) * H; ++p) most = std::max(most, got[p * 4]);
            MESSAGE("not refused: the largest red value is " << most << " in this format, " << brightest << " in the texture");
        }
        CHECK_FALSE(done);
        CHECK(e.find("BC6H") != std::string::npos);
        if (done) ctx.runtime.destroyCompressedImage(lossy);

        cyntc::runtime::TileDecompressParams tile{};
        tile.tile_blocks_x = tile.tile_blocks_y = 4;
        tile.format_override = desktop;
        tile.arm_format_override = arm;
        std::vector<uint8_t> blocks;
        e.clear();
        CHECK_FALSE(decomp.decompressMipToBlockBuffer(a, tile, ctx.async_compute_queue, ctx.async_command_pool, blocks,
                                                      nullptr, &e));
        CHECK(e.find("BC6H") != std::string::npos);
    };
    for (const auto f : {cyntc::DesktopFormat::BC1, cyntc::DesktopFormat::BC3, cyntc::DesktopFormat::BC4,
                         cyntc::DesktopFormat::BC5, cyntc::DesktopFormat::BC7}) {
        refused(gpu_asset, f, cyntc::ArmFormat::None);
    }
    refused(gpu_asset, cyntc::DesktopFormat::None, cyntc::ArmFormat::ASTC_4x4);
    refused(gpu_asset, cyntc::DesktopFormat::None, cyntc::ArmFormat::ASTC_6x6);
    CHECK(cyntc::runtime::toVkFormat(cyntc::DesktopFormat::BC6H, cyntc::ColorSpace::HDR_Log) == VK_FORMAT_BC6H_UFLOAT_BLOCK);
    CHECK(cyntc::runtime::toVkFormat(cyntc::DesktopFormat::BC7, cyntc::ColorSpace::HDR_Log) == VK_FORMAT_UNDEFINED);
    CHECK(cyntc::runtime::toVkFormat(cyntc::ArmFormat::ASTC_4x4, cyntc::ColorSpace::HDR_Log) == VK_FORMAT_UNDEFINED);
    cyntc::runtime::SvtCacheCreateInfo cache_info{};
    cache_info.slots_x = cache_info.slots_y = 1;
    cache_info.color_space = cyntc::ColorSpace::HDR_Log; // with the default format, BC7
    cyntc::runtime::SvtPageCache cache;
    std::string cache_error;
    CHECK_FALSE(cache.init(ctx.runtime, cache_info, &cache_error));
    CHECK(cache_error.find("BC6H") != std::string::npos);

    // A file made before the encoder refused it names BC7: it still loads, Mode C says why it stops, and the
    // caller can ask for BC6H.
    auto old = asset;
    old.textures[0].desktop_format = static_cast<uint8_t>(cyntc::DesktopFormat::BC7);
    old.textures[0].arm_format = static_cast<uint8_t>(cyntc::ArmFormat::ASTC_4x4);
    cyntc::runtime::GpuAsset gpu_old{};
    REQUIRE_MESSAGE(ctx.runtime.uploadAsset(old, ctx.compute_queue, ctx.command_pool, gpu_old, true, &err), err);
    refused(gpu_old, cyntc::DesktopFormat::None, cyntc::ArmFormat::None);
    REQUIRE_MESSAGE(decomp.decompressFullTextureToImage(
        gpu_old, opts, ctx.async_compute_queue, ctx.async_command_pool, img, nullptr, &err), err);
    ctx.runtime.destroyCompressedImage(img);
    ctx.runtime.destroyAsset(gpu_old);

    vkDestroySampler(ctx.device, sampler, nullptr);
    decomp.shutdown();
    ctx.runtime.destroyAsset(gpu_asset);
}

TEST_CASE("Mode B SVT Physical Page Cache (128x128 tiles + 4px border) on Async Compute") {
    cyntc::test::VkTestContext ctx;
    std::string err;
    REQUIRE_MESSAGE(ctx.init(&err), err);

    const uint32_t W = 256, H = 256;
    const auto orig = makeColorAndEdgeTex(W, H);

    cyntc::EncodeConfig cfg{};
    cfg.backend = cyntc::EncodeBackend::Gpu;
    cfg.profile = cyntc::MlpProfile::Tiny32;
    cfg.max_mips = 1;
    cfg.num_steps = 800;
    cfg.batch_size = 8192;
    cfg.generate_bc7_hints = true;
    cfg.textures = {{"albedo", {}, 4, cyntc::ColorSpace::Linear, cyntc::DesktopFormat::BC7, cyntc::ArmFormat::ASTC_4x4}};

    cyntc::CntcAsset asset{};
    const auto rep = cyntc::encodeTextures(cfg, {orig}, asset);
    REQUIRE_MESSAGE(rep.ok, rep.error);

    cyntc::runtime::GpuAsset gpu_asset{};
    REQUIRE(ctx.runtime.uploadAsset(asset, ctx.compute_queue, ctx.command_pool, gpu_asset, true, &err));

    cyntc::runtime::TileDecompressor decomp;
    REQUIRE(decomp.init(ctx.runtime, &err));

    cyntc::runtime::SvtCacheCreateInfo cci{};
    cci.logical_tile_size = 128;
    cci.border_px = 4; // 136x136 physical slot (34x34 BC7 blocks)
    cci.slots_x = 4;
    cci.slots_y = 4;
    cci.format = cyntc::DesktopFormat::BC7;
    cci.color_space = cyntc::ColorSpace::Linear;

    cyntc::runtime::SvtPageCache cache;
    REQUIRE_MESSAGE(cache.init(ctx.runtime, cci, &err), err);

    // Stream all 2x2 virtual tiles of the 256x256 texture into the SVT Physical Page Cache via Async Compute
    std::vector<float> reconstructed(static_cast<size_t>(W) * H * 4, 0.0f);
    double total_us = 0.0;
    for (uint32_t ty = 0; ty < 2; ++ty) {
        for (uint32_t tx = 0; tx < 2; ++tx) {
            cyntc::runtime::SvtTileRequest req{};
            req.virtual_tile_x = tx;
            req.virtual_tile_y = ty;
            req.use_bc7_hints = true;

            cyntc::runtime::SvtPageSlot slot{};
            double tile_us = 0.0;
            REQUIRE_MESSAGE(cache.streamTileAsync(
                decomp, gpu_asset, req, ctx.async_compute_queue, ctx.async_command_pool, slot, &tile_us, &err), err);
            total_us += tile_us;

            // Hardware bilinear sample inside the tile's interior UVs (excluding 4px border)
            const auto tile_px = sampleCompressedImageOnGpu(
                ctx, cache.physicalCacheImage().view, cache.linearSampler(),
                128, 128, slot.uv_min_x, slot.uv_min_y, slot.uv_max_x, slot.uv_max_y);

            for (uint32_t y = 0; y < 128; ++y) {
                std::memcpy(
                    reconstructed.data() + ((static_cast<size_t>(ty * 128 + y) * W) + tx * 128) * 4,
                    tile_px.data() + static_cast<size_t>(y) * 128 * 4,
                    128 * 4 * sizeof(float));
            }
        }
    }

    const auto ntc_svt = cyntc::decodeMipCpu(asset, 0, cyntc::CpuDecodePrecision::Int8Dp4a, true);
    std::vector<float> ntc_clamped(ntc_svt.size());
    for (size_t i = 0; i < ntc_svt.size(); ++i) ntc_clamped[i] = std::clamp(ntc_svt[i], 0.0f, 1.0f);

    const auto qm = cyntc::computeQualityMetrics(orig.pixels.data(), reconstructed.data(), W, H, 4, 1.0);
    const auto qm_svt_vs_ntc = cyntc::computeQualityMetrics(ntc_clamped.data(), reconstructed.data(), W, H, 4, 1.0);
    std::cout << "  Mode B SVT (4x 128x128+4px border BC7) | SVT-vs-NTC=" << qm_svt_vs_ntc.psnr_db
              << " dB (SSIM=" << qm_svt_vs_ntc.ssim << ") | E2E=" << qm.psnr_db
              << " dB | avg=" << (total_us / 4.0) << " us/tile\n";
    CHECK(qm_svt_vs_ntc.psnr_db > 36.0);
    CHECK(qm_svt_vs_ntc.ssim > 0.92);
    CHECK(qm.psnr_db > 29.0);

    cache.shutdown();
    decomp.shutdown();
    ctx.runtime.destroyAsset(gpu_asset);
}
