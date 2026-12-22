#include <doctest/doctest.h>
#include "vk_test_context.hpp"

#include <cyntc/encode/encoder.hpp>
#include <cyntc/runtime/mode_a.hpp>

#include "inline_parity_addresses_spv.hpp"
#include "inline_parity_buffers_spv.hpp"
#include "inline_parity_coopvec_addresses_spv.hpp"
#include "inline_parity_coopvec_buffers_spv.hpp"
#include "inline_stochastic_addresses_spv.hpp"
#include "inline_stochastic_buffers_spv.hpp"
#include "inline_stochastic_coopvec_addresses_spv.hpp"
#include "inline_stochastic_coopvec_buffers_spv.hpp"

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

struct StochasticQuery {
    float uv[2];
    float duvdx[2];
    float duvdy[2];
    uint32_t address_mode; // CYNTC_ADDRESS_REPEAT (0) or CYNTC_ADDRESS_CLAMP (1)
    uint32_t pad0;
};
static_assert(sizeof(StochasticQuery) == 32);

struct InlineStochasticPC {
    cyntc::runtime::InlineAddresses asset;
    uint64_t output;
    uint64_t queries;
    uint32_t strata;
    uint32_t flags;
};
static_assert(sizeof(InlineStochasticPC) == sizeof(InlineParityPC)); // same pipeline layout

cyntc::CntcAsset encodeAsset(uint32_t width = W, uint32_t height = H, uint32_t max_mips = 1) {
    cyntc::FloatImage img{width, height, CH, std::vector<float>(static_cast<size_t>(width) * height * CH)};
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(width);
            const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(height);
            const size_t i = (static_cast<size_t>(y) * width + x) * CH;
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
    cfg.max_mips = max_mips;
    cfg.wrap_x = true; // inline and Mode A must agree on an axis that repeats and on one that does not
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

TEST_CASE("Stochastic inline sampling: the mip level, texels of Mode A, trilinear mean") {
    cyntc::test::VkTestContext ctx;
    std::string err;
    REQUIRE_MESSAGE(ctx.init(&err), err);
    const auto& hc = ctx.cynnl.capabilities();
    if (!hc.supportsBufferDeviceAddress || !hc.supportsInt64) {
        MESSAGE("bufferDeviceAddress / shaderInt64 not enabled: skipped");
        return;
    }
    auto rci = ctx.runtimeInfo();
    rci.device_address_buffers = true;
    cyntc::runtime::VulkanRuntime rt;
    REQUIRE_MESSAGE(rt.init(rci, &err), err);

    constexpr uint32_t kW = 64, kH = 32, kMips = 4; // 64x32, 32x16, 16x8, 8x4
    const auto asset = encodeAsset(kW, kH, kMips);
    REQUIRE(asset.header.num_mips == kMips);
    cyntc::runtime::GpuAsset ga{};
    REQUIRE_MESSAGE(rt.uploadAsset(asset, ctx.compute_queue, ctx.command_pool, ga, true, &err), err);
    const uint32_t flags = rt.inlineFlags(ga);
    const bool coopvec = (flags & cyntc::runtime::kInlineFlagCoopVecReady) != 0u;

    // Queries. Positions and levels are multiples of 1 / kStrata, so that the mean over the centres of
    // the strata is exactly the trilinear value.
    constexpr uint32_t kStrata = 8, kSamples = kStrata * kStrata * kStrata;
    struct Expected {
        uint32_t mip;    // the finer level
        uint32_t eighths; // fraction towards the next one
    };
    std::vector<StochasticQuery> queries;
    std::vector<Expected> expected;
    uint32_t lcg = 12345u;
    auto rnd = [&](uint32_t n) { lcg = lcg * 1664525u + 1013904223u; return (lcg >> 16u) % n; };
    for (uint32_t q = 0; q < 128u; ++q) {
        const uint32_t level = rnd(kMips * kStrata + 8u); // some beyond the last mip
        Expected e{std::min(level / kStrata, kMips - 1u), level % kStrata};
        if (e.mip == kMips - 1u) e.eighths = 0u;
        const uint32_t coarse = std::min(e.mip + 1u, kMips - 1u);
        StochasticQuery sq{};
        // Two turns before and after [0, 1), borders included.
        const float turns[2] = {static_cast<float>(rnd(5)) - 2.0f, static_cast<float>(rnd(5)) - 2.0f};
        const uint32_t sizes[2] = {kW >> coarse, kH >> coarse};
        for (uint32_t a = 0; a < 2u; ++a) {
            sq.uv[a] = turns[a] + (static_cast<float>(rnd(sizes[a] * kStrata)) / kStrata + 0.5f) / static_cast<float>(sizes[a]);
        }
        sq.address_mode = q & 1u;
        // The longer axis, in texels of mip 0, decides; the other one is half as long.
        const float rho = std::exp2(static_cast<float>(level) / kStrata);
        float* longer = (q & 2u) ? sq.duvdx : sq.duvdy;
        float* shorter = (q & 2u) ? sq.duvdy : sq.duvdx;
        longer[0] = 0.6f * rho / kW;
        longer[1] = -0.8f * rho / kH;
        shorter[0] = 0.5f * rho / kW;
        queries.push_back(sq);
        expected.push_back(e);
    }
    queries.push_back({{0.3f, 0.7f}, {0.0f, 0.0f}, {0.0f, 0.0f}, 0u, 0u}); // no derivative: mip 0
    queries.back().uv[0] = 0.5f / kW * 11.0f;
    queries.back().uv[1] = 0.5f / kH * 7.0f;
    expected.push_back({0u, 0u});

    const VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                                     VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    const uint32_t num_queries = static_cast<uint32_t>(queries.size());
    const size_t out_floats = static_cast<size_t>(num_queries) * kSamples * (CH + 1u);
    cyntc::runtime::GpuBuffer out{}, query_buf{}, dummy{};
    REQUIRE_MESSAGE(rt.createBuffer(out_floats * sizeof(float), usage, kHostMemory, out, &err), err);
    REQUIRE_MESSAGE(rt.createBuffer(queries.size() * sizeof(StochasticQuery), usage, kHostMemory, query_buf, &err), err);
    REQUIRE_MESSAGE(rt.createBuffer(256, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                    dummy, &err), err);
    void* mapped = nullptr;
    REQUIRE(vkMapMemory(ctx.device, query_buf.memory, 0, VK_WHOLE_SIZE, 0, &mapped) == VK_SUCCESS);
    std::memcpy(mapped, queries.data(), queries.size() * sizeof(StochasticQuery));
    vkUnmapMemory(ctx.device, query_buf.memory);

    // Every texel of every mip, by Mode A.
    using MipImages = std::array<std::vector<float>, kMips>;
    cyntc::runtime::ModeAPipeline mode_a;
    REQUIRE_MESSAGE(mode_a.init(rt, &err), err);
    auto decodeMips = [&](bool for_coopvec, ModeABackend backend) {
        MipImages images;
        VkDescriptorSet set = mode_a.allocateAndUpdateSet(ga, out.buffer, for_coopvec, &err);
        REQUIRE_MESSAGE(set != VK_NULL_HANDLE, err);
        for (uint32_t m = 0; m < kMips; ++m) {
            cyntc::runtime::ModeADispatchParams dp{};
            dp.out_width = kW >> m;
            dp.out_height = kH >> m;
            dp.mip_level = m;
            dp.output_stride_floats = CH;
            dp.backend = backend;
            dp.use_optimal_layout = (flags & cyntc::runtime::kInlineFlagCoopVecOptimal) != 0u;
            REQUIRE(ctx.submitAndWait(ctx.compute_queue, ctx.command_pool, [&](VkCommandBuffer cmd) {
                if (!mode_a.cmdDispatch(cmd, set, dp, &err)) return false;
                hostReadBarrier(cmd);
                return true;
            }));
            images[m] = readFloats(ctx, out, static_cast<size_t>(dp.out_width) * dp.out_height * CH);
        }
        mode_a.freeSet(set);
        return images;
    };
    const MipImages ref_fp16 = decodeMips(false, ModeABackend::Fp16);
    MipImages ref_cv;
    if (coopvec) ref_cv = decodeMips(true, ModeABackend::CoopVec);

    InlineHost host;
    host.init(ctx);
    auto orDummy = [&](const cyntc::runtime::GpuBuffer& b) { return b.buffer != VK_NULL_HANDLE ? b.buffer : dummy.buffer; };
    const bool optimal = (flags & cyntc::runtime::kInlineFlagCoopVecOptimal) != 0u;
    host.bind({ga.asset_info_ubo.buffer, ga.mip_grids_ssbo.buffer, ga.latent_ssbo.buffer, ga.channel_norms_ssbo.buffer,
               ga.cynnl_layers_ssbo.buffer, ga.cynnl_fp16_params_ssbo.buffer, orDummy(ga.coop_layers_ssbo),
               optimal ? orDummy(ga.coopvec_opt_weights_ssbo) : orDummy(ga.fp16_weights_ssbo),
               orDummy(ga.fp16_biases_ssbo)});

    struct Case {
        const char* name;
        VkPipeline pipe;
        const MipImages* ref;
    };
    std::vector<Case> cases = {
        {"cyntc_inline, addresses",
         host.create(cyntc::shaders::getInlineStochasticAddressesSpv(), "mainStochasticAddresses"), &ref_fp16},
        {"cyntc_inline, buffers",
         host.create(cyntc::shaders::getInlineStochasticBuffersSpv(), "mainStochasticBuffers"), &ref_fp16},
    };
    if (coopvec) {
        cases.push_back({"cyntc_inline_coopvec, addresses",
                         host.create(cyntc::shaders::getInlineStochasticCoopvecAddressesSpv(), "mainStochasticAddresses"),
                         &ref_cv});
        cases.push_back({"cyntc_inline_coopvec, buffers",
                         host.create(cyntc::shaders::getInlineStochasticCoopvecBuffersSpv(), "mainStochasticBuffers"),
                         &ref_cv});
    }

    for (const auto& c : cases) {
        INFO(std::string(c.name));
        InlineStochasticPC pc{};
        pc.asset = rt.inlineAddresses(ga);
        pc.output = out.device_address;
        pc.queries = query_buf.device_address;
        pc.strata = kStrata;
        pc.flags = flags;
        REQUIRE(ctx.submitAndWait(ctx.compute_queue, ctx.command_pool, [&](VkCommandBuffer cmd) {
            vkCmdFillBuffer(cmd, out.buffer, 0, VK_WHOLE_SIZE, 0x7FC00000u); // NaN: every value must be written
            memoryBarrier2(cmd, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                           VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_READ_BIT);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, c.pipe);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, host.layout, 0, 1, &host.set, 0, nullptr);
            vkCmdPushConstants(cmd, host.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(cmd, kSamples / 64u, num_queries, 1u);
            hostReadBarrier(cmd);
            return true;
        }));
        const auto got = readFloats(ctx, out, out_floats);

        size_t wrong_levels = 0, foreign_texels = 0;
        double max_mean_error = 0.0;
        for (uint32_t q = 0; q < num_queries; ++q) {
            const auto& sq = queries[q];
            const auto& e = expected[q];
            const bool clamp = sq.address_mode == 1u;
            // The eight texels of the trilinear footprint and their weights.
            std::vector<std::pair<const float*, double>> texels;
            for (uint32_t k = 0; k < 2u; ++k) {
                const uint32_t m = std::min(e.mip + k, kMips - 1u);
                const double mip_weight = (k == 1u) ? e.eighths / 8.0 : 1.0 - e.eighths / 8.0;
                if (mip_weight == 0.0) continue;
                const int32_t size[2] = {static_cast<int32_t>(kW >> m), static_cast<int32_t>(kH >> m)};
                int32_t cell[2];
                double f[2];
                for (uint32_t a = 0; a < 2u; ++a) {
                    const double uv = clamp ? std::clamp<double>(sq.uv[a], 0.0, 1.0) : static_cast<double>(sq.uv[a]);
                    const double pos = uv * size[a] - 0.5;
                    cell[a] = static_cast<int32_t>(std::floor(pos));
                    f[a] = pos - std::floor(pos);
                }
                auto wrap = [&](int32_t i, int32_t n) {
                    return clamp ? std::clamp(i, 0, n - 1) : ((i % n) + n) % n;
                };
                for (int32_t dy = 0; dy < 2; ++dy) {
                    for (int32_t dx = 0; dx < 2; ++dx) {
                        const double w = mip_weight * (dx ? f[0] : 1.0 - f[0]) * (dy ? f[1] : 1.0 - f[1]);
                        if (w == 0.0) continue;
                        const size_t t = static_cast<size_t>(wrap(cell[1] + dy, size[1])) * size[0] + wrap(cell[0] + dx, size[0]);
                        texels.emplace_back((*c.ref)[m].data() + t * CH, w);
                    }
                }
            }
            std::array<double, CH> mean{};
            for (uint32_t s = 0; s < kSamples; ++s) {
                const float* v = got.data() + (static_cast<size_t>(q) * kSamples + s) * (CH + 1u);
                wrong_levels += !(std::fabs(v[CH] - (e.mip + e.eighths / 8.0f)) < 1e-3f);
                foreign_texels += std::none_of(texels.begin(), texels.end(), [&](const auto& t) {
                    return std::memcmp(t.first, v, CH * sizeof(float)) == 0;
                });
                for (uint32_t ch = 0; ch < CH; ++ch) mean[ch] += v[ch] / static_cast<double>(kSamples);
            }
            for (uint32_t ch = 0; ch < CH; ++ch) {
                double want = 0.0;
                for (const auto& t : texels) want += t.second * t.first[ch];
                max_mean_error = std::max(max_mean_error, std::fabs(mean[ch] - want));
            }
        }
        MESSAGE(std::string(c.name) << ": " << foreign_texels << " / " << num_queries * kSamples
                                    << " samples outside the footprint, mean off trilinear by " << max_mean_error);
        CHECK(wrong_levels == 0u);
        CHECK(foreign_texels == 0u);
        CHECK(max_mean_error < 1e-6);
    }

    rt.destroyBuffer(dummy);
    rt.destroyBuffer(query_buf);
    rt.destroyBuffer(out);
    mode_a.shutdown();
    rt.destroyAsset(ga);
    rt.shutdown();
}
