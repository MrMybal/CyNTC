#include <doctest/doctest.h>
#include "vk_test_context.hpp"

#include <cyntc/encode/encoder.hpp>
#include <cyntc/runtime/mode_a.hpp>

#include "inline_parity_addresses_spv.hpp"
#include "inline_parity_buffers_spv.hpp"
#include "inline_parity_coopvec_addresses_spv.hpp"
#include "inline_parity_coopvec_buffers_spv.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <span>
#include <vector>

// Inline sampling from a host shader (shaders/public/cyntc_inline*.slang), through device
// addresses and through bound buffers, against Mode A on the same path.

namespace {

using cyntc::runtime::ModeABackend;

constexpr uint32_t W = 64, H = 64, CH = 4;
constexpr VkMemoryPropertyFlags kHostMemory = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

struct InlineParityPC {
    cyntc::runtime::InlineAddresses asset;
    uint64_t output;
    uint32_t width;
    uint32_t height;
    uint32_t mip;
    uint32_t flags;
};
static_assert(sizeof(InlineParityPC) == 120);

cyntc::CntcAsset encodeAsset() {
    cyntc::FloatImage img{W, H, CH, std::vector<float>(static_cast<size_t>(W) * H * CH)};
    for (uint32_t y = 0; y < H; ++y) {
        for (uint32_t x = 0; x < W; ++x) {
            const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(W);
            const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(H);
            const size_t i = (static_cast<size_t>(y) * W + x) * CH;
            img.pixels[i + 0] = 0.5f + 0.4f * std::sin(6.28318f * u);
            img.pixels[i + 1] = 0.5f + 0.4f * std::cos(6.28318f * v);
            img.pixels[i + 2] = 0.2f + 0.6f * u * v;
            img.pixels[i + 3] = 0.8f - 0.5f * std::fabs(u - v);
        }
    }
    cyntc::EncodeConfig cfg{};
    cfg.backend = cyntc::EncodeBackend::Cpu;
    cfg.profile = cyntc::MlpProfile::Tiny32;
    cfg.latent_format = cyntc::LatentFormat::Int8Snorm;
    cfg.weight_format = cyntc::WeightFormat::Int8PerRow;
    cfg.num_steps = 150;
    cfg.batch_size = 1024;
    cfg.max_mips = 1;
    cfg.textures = {{"albedo", {}, CH, cyntc::ColorSpace::Linear, cyntc::DesktopFormat::BC7, cyntc::ArmFormat::ASTC_4x4}};
    cyntc::CntcAsset asset{};
    const auto rep = cyntc::encodeTextures(cfg, {img}, asset);
    REQUIRE_MESSAGE(rep.ok, rep.error);
    return asset;
}

void memoryBarrier2(VkCommandBuffer cmd, VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access,
                    VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access) {
    VkMemoryBarrier2 mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    mb.srcStageMask = src_stage;
    mb.srcAccessMask = src_access;
    mb.dstStageMask = dst_stage;
    mb.dstAccessMask = dst_access;
    VkDependencyInfo di{};
    di.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    di.memoryBarrierCount = 1;
    di.pMemoryBarriers = &mb;
    vkCmdPipelineBarrier2(cmd, &di);
}

void hostReadBarrier(VkCommandBuffer cmd) {
    memoryBarrier2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                   VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
}

std::vector<float> readFloats(cyntc::test::VkTestContext& ctx, const cyntc::runtime::GpuBuffer& buf, size_t count) {
    std::vector<float> out(count);
    void* mapped = nullptr;
    REQUIRE(vkMapMemory(ctx.device, buf.memory, 0, count * sizeof(float), 0, &mapped) == VK_SUCCESS);
    std::memcpy(out.data(), mapped, count * sizeof(float));
    vkUnmapMemory(ctx.device, buf.memory);
    return out;
}

// The host's pipelines: one descriptor set layout of 9 storage buffers (CyntcInlineBuffers) and
// the push constants above, for the four test entry points.
struct InlineHost {
    VkDevice dev = VK_NULL_HANDLE;
    const VkAllocationCallbacks* cb = nullptr;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    std::vector<VkPipeline> pipelines;

    void init(cyntc::test::VkTestContext& ctx) {
        dev = ctx.device;
        cb = ctx.allocator.callbacks();
        std::array<VkDescriptorSetLayoutBinding, 9> b{};
        for (uint32_t i = 0; i < b.size(); ++i) {
            b[i].binding = i;
            b[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            b[i].descriptorCount = 1;
            b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = static_cast<uint32_t>(b.size());
        dslci.pBindings = b.data();
        REQUIRE(vkCreateDescriptorSetLayout(dev, &dslci, cb, &dsl) == VK_SUCCESS);
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(InlineParityPC)};
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &dsl;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
        REQUIRE(vkCreatePipelineLayout(dev, &plci, cb, &layout) == VK_SUCCESS);
        VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 9};
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = 1;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes = &ps;
        REQUIRE(vkCreateDescriptorPool(dev, &dpci, cb, &pool) == VK_SUCCESS);
        VkDescriptorSetAllocateInfo dsai{};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = pool;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &dsl;
        REQUIRE(vkAllocateDescriptorSets(dev, &dsai, &set) == VK_SUCCESS);
    }

    VkPipeline create(std::span<const uint32_t> spv, const char* entry) {
        VkShaderModuleCreateInfo smci{};
        smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smci.codeSize = spv.size_bytes();
        smci.pCode = spv.data();
        VkShaderModule sm = VK_NULL_HANDLE;
        REQUIRE(vkCreateShaderModule(dev, &smci, cb, &sm) == VK_SUCCESS);
        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = sm;
        cpci.stage.pName = entry;
        cpci.layout = layout;
        VkPipeline p = VK_NULL_HANDLE;
        const VkResult r = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, cb, &p);
        vkDestroyShaderModule(dev, sm, cb);
        REQUIRE(r == VK_SUCCESS);
        pipelines.push_back(p);
        return p;
    }

    void bind(const std::array<VkBuffer, 9>& buffers) {
        std::array<VkDescriptorBufferInfo, 9> infos{};
        std::array<VkWriteDescriptorSet, 9> writes{};
        for (uint32_t i = 0; i < 9; ++i) {
            infos[i] = {buffers[i], 0, VK_WHOLE_SIZE};
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = set;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &infos[i];
        }
        vkUpdateDescriptorSets(dev, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
    }

    ~InlineHost() {
        if (dev == VK_NULL_HANDLE) return;
        for (VkPipeline p : pipelines) vkDestroyPipeline(dev, p, cb);
        if (pool) vkDestroyDescriptorPool(dev, pool, cb);
        if (layout) vkDestroyPipelineLayout(dev, layout, cb);
        if (dsl) vkDestroyDescriptorSetLayout(dev, dsl, cb);
    }
};

struct Diff {
    size_t mismatches = 0;
    float max_abs = 0.0f;
};

Diff compare(const std::vector<float>& a, const std::vector<float>& b) {
    Diff d;
    for (size_t i = 0; i < a.size(); ++i) {
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, &a[i], 4);
        std::memcpy(&ub, &b[i], 4);
        if (ua != ub) ++d.mismatches;
        d.max_abs = std::max(d.max_abs, std::fabs(a[i] - b[i]));
    }
    return d;
}

} // namespace

TEST_CASE("Inline sampling from a host shader (addresses and bound buffers) matches Mode A on each path") {
    cyntc::test::VkTestContext ctx;
    std::string err;
    REQUIRE_MESSAGE(ctx.init(&err), err);
    const auto& hc = ctx.cynnl.capabilities();
    if (!hc.supportsBufferDeviceAddress || !hc.supportsInt64) {
        MESSAGE("bufferDeviceAddress / shaderInt64 not enabled: inline sampling through addresses skipped");
        return;
    }
    auto rci = ctx.runtimeInfo();
    rci.device_address_buffers = true;
    cyntc::runtime::VulkanRuntime rt;
    REQUIRE_MESSAGE(rt.init(rci, &err), err);

    const auto asset = encodeAsset();
    cyntc::runtime::GpuAsset ga{};
    REQUIRE_MESSAGE(rt.uploadAsset(asset, ctx.compute_queue, ctx.command_pool, ga, true, &err), err);
    const uint32_t flags = rt.inlineFlags(ga);
    const bool coopvec = (flags & cyntc::runtime::kInlineFlagCoopVecReady) != 0u;
    MESSAGE("inline flags = " << flags << " (CoopVec " << std::string(coopvec ? "ready" : "not available") << ")");

    const size_t count = static_cast<size_t>(W) * H * CH;
    cyntc::runtime::GpuBuffer out{};
    REQUIRE_MESSAGE(rt.createBuffer(count * sizeof(float),
                                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                                        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                    kHostMemory, out, &err), err);
    REQUIRE(out.device_address != 0u);

    // Mode A references.
    cyntc::runtime::ModeAPipeline mode_a;
    REQUIRE_MESSAGE(mode_a.init(rt, &err), err);
    auto runModeA = [&](bool for_coopvec, ModeABackend backend) {
        VkDescriptorSet set = mode_a.allocateAndUpdateSet(ga, out.buffer, for_coopvec, &err);
        REQUIRE_MESSAGE(set != VK_NULL_HANDLE, err);
        cyntc::runtime::ModeADispatchParams dp{};
        dp.out_width = W;
        dp.out_height = H;
        dp.output_stride_floats = CH;
        dp.backend = backend;
        dp.use_optimal_layout = (flags & cyntc::runtime::kInlineFlagCoopVecOptimal) != 0u;
        REQUIRE(ctx.submitAndWait(ctx.compute_queue, ctx.command_pool, [&](VkCommandBuffer cmd) {
            if (!mode_a.cmdDispatch(cmd, set, dp, &err)) return false;
            hostReadBarrier(cmd);
            return true;
        }));
        mode_a.freeSet(set);
        return readFloats(ctx, out, count);
    };
    const auto ref_fp16 = runModeA(false, ModeABackend::Fp16);
    std::vector<float> ref_cv;
    if (coopvec) ref_cv = runModeA(true, ModeABackend::CoopVec);

    // The host's pipelines and set.
    InlineHost host;
    host.init(ctx);
    const VkPipeline p_addr = host.create(cyntc::shaders::getInlineParityAddressesSpv(), "mainInlineAddresses");
    const VkPipeline p_buf = host.create(cyntc::shaders::getInlineParityBuffersSpv(), "mainInlineBuffers");
    VkPipeline p_cv_addr = VK_NULL_HANDLE, p_cv_buf = VK_NULL_HANDLE;
    if (hc.supportsCoopVec) {
        p_cv_addr = host.create(cyntc::shaders::getInlineParityCoopvecAddressesSpv(), "mainInlineCoopVecAddresses");
        p_cv_buf = host.create(cyntc::shaders::getInlineParityCoopvecBuffersSpv(), "mainInlineCoopVecBuffers");
    }
    // Buffers absent from this asset are bound to a small dummy (not read by the path taken).
    cyntc::runtime::GpuBuffer dummy{};
    REQUIRE_MESSAGE(rt.createBuffer(256, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                    dummy, &err), err);
    auto orDummy = [&](const cyntc::runtime::GpuBuffer& b) { return b.buffer != VK_NULL_HANDLE ? b.buffer : dummy.buffer; };
    const bool optimal = (flags & cyntc::runtime::kInlineFlagCoopVecOptimal) != 0u;
    host.bind({ga.asset_info_ubo.buffer, ga.mip_grids_ssbo.buffer, ga.latent_ssbo.buffer, ga.channel_norms_ssbo.buffer,
               ga.cynnl_layers_ssbo.buffer, ga.cynnl_fp16_params_ssbo.buffer, orDummy(ga.coop_layers_ssbo),
               optimal ? orDummy(ga.coopvec_opt_weights_ssbo) : orDummy(ga.fp16_weights_ssbo),
               orDummy(ga.fp16_biases_ssbo)});

    auto runInline = [&](VkPipeline pipe, uint32_t run_flags) {
        InlineParityPC pc{};
        pc.asset = rt.inlineAddresses(ga);
        pc.output = out.device_address;
        pc.width = W;
        pc.height = H;
        pc.mip = 0;
        pc.flags = run_flags;
        REQUIRE(ctx.submitAndWait(ctx.compute_queue, ctx.command_pool, [&](VkCommandBuffer cmd) {
            vkCmdFillBuffer(cmd, out.buffer, 0, VK_WHOLE_SIZE, 0x7FC00000u); // NaN: every texel must be written
            memoryBarrier2(cmd, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                           VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_READ_BIT);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, host.layout, 0, 1, &host.set, 0, nullptr);
            vkCmdPushConstants(cmd, host.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(cmd, (W + 7u) / 8u, (H + 7u) / 8u, 1u);
            hostReadBarrier(cmd);
            return true;
        }));
        return readFloats(ctx, out, count);
    };

    struct Case {
        const char* name;
        VkPipeline pipe;
        uint32_t flags;
        const std::vector<float>* ref;
    };
    std::vector<Case> cases = {
        {"cyntc_inline, addresses", p_addr, flags, &ref_fp16},
        {"cyntc_inline, buffers", p_buf, flags, &ref_fp16},
    };
    if (p_cv_addr != VK_NULL_HANDLE) {
        // Without the ready flag the CoopVec module takes the FP16 path.
        cases.push_back({"cyntc_inline_coopvec, addresses, FP16 fallback", p_cv_addr, 0u, &ref_fp16});
        cases.push_back({"cyntc_inline_coopvec, buffers, FP16 fallback", p_cv_buf, 0u, &ref_fp16});
        if (coopvec) {
            cases.push_back({"cyntc_inline_coopvec, addresses, CoopVec", p_cv_addr, flags, &ref_cv});
            cases.push_back({"cyntc_inline_coopvec, buffers, CoopVec", p_cv_buf, flags, &ref_cv});
        }
    }
    for (const auto& c : cases) {
        const auto got = runInline(c.pipe, c.flags);
        const Diff d = compare(got, *c.ref);
        MESSAGE(std::string(c.name) << ": " << d.mismatches << " / " << count << " values differ from Mode A, max |diff| = "
                       << d.max_abs);
        INFO(std::string(c.name));
        CHECK(d.mismatches == 0u);
    }

    rt.destroyBuffer(dummy);
    rt.destroyBuffer(out);
    mode_a.shutdown();
    rt.destroyAsset(ga);
    rt.shutdown();
}
