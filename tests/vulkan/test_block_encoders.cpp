// The GPU block encoders alone (shaders/encoders), on blocks chosen for what they got wrong, decoded by
// the CPU reference. The other tests reach them through a trained texture, whose error hides theirs.
#include <doctest/doctest.h>
#include "vk_test_context.hpp"

#include <cyntc/core/bcn_astc_ref.hpp>

#include "block_encode_spv.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <functional>
#include <random>
#include <vector>

namespace {

using Texel = std::array<float, 4>;
using Block = std::array<uint8_t, 16>;
enum class Encoder : uint32_t { Bc6h = 0, Bc7 = 1, Bc7HintMode6 = 2 };

// texels: 16 per block.
std::vector<Block> encodeBlocks(cyntc::test::VkTestContext& ctx, Encoder encoder, const std::vector<Texel>& texels) {
    REQUIRE(texels.size() % 16u == 0u);
    const uint32_t count = static_cast<uint32_t>(texels.size() / 16u);
    VkDevice dev = ctx.device;
    std::string err;
    constexpr VkMemoryPropertyFlags kHost = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    cyntc::runtime::GpuBuffer in{}, out{};
    const VkDeviceSize in_bytes = texels.size() * sizeof(Texel), out_bytes = count * sizeof(Block);
    REQUIRE_MESSAGE(ctx.runtime.createBuffer(in_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, kHost, in, &err), err);
    REQUIRE_MESSAGE(ctx.runtime.createBuffer(out_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, kHost, out, &err), err);
    void* mapped = nullptr;
    REQUIRE(vkMapMemory(dev, in.memory, 0, in_bytes, 0, &mapped) == VK_SUCCESS);
    std::memcpy(mapped, texels.data(), static_cast<size_t>(in_bytes));
    vkUnmapMemory(dev, in.memory);

    std::array<VkDescriptorSetLayoutBinding, 2> bindings{};
    for (uint32_t i = 0; i < 2; ++i) {
        bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    }
    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = 2;
    dslci.pBindings = bindings.data();
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    REQUIRE(vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &dsl) == VK_SUCCESS);
    const VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, 2 * sizeof(uint32_t)};
    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &dsl;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &range;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    REQUIRE(vkCreatePipelineLayout(dev, &plci, nullptr, &layout) == VK_SUCCESS);

    const auto spv = cyntc::shaders::getBlockEncodeSpv();
    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = spv.size_bytes();
    smci.pCode = spv.data();
    VkShaderModule module = VK_NULL_HANDLE;
    REQUIRE(vkCreateShaderModule(dev, &smci, nullptr, &module) == VK_SUCCESS);
    VkComputePipelineCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = module;
    cpci.stage.pName = "mainBlockEncode";
    cpci.layout = layout;
    VkPipeline pipeline = VK_NULL_HANDLE;
    REQUIRE(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipeline) == VK_SUCCESS);

    const VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2};
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 1;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &pool_size;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    REQUIRE(vkCreateDescriptorPool(dev, &dpci, nullptr, &pool) == VK_SUCCESS);
    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = pool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &dsl;
    VkDescriptorSet set = VK_NULL_HANDLE;
    REQUIRE(vkAllocateDescriptorSets(dev, &dsai, &set) == VK_SUCCESS);
    const VkDescriptorBufferInfo infos[2] = {{in.buffer, 0, VK_WHOLE_SIZE}, {out.buffer, 0, VK_WHOLE_SIZE}};
    std::array<VkWriteDescriptorSet, 2> writes{};
    for (uint32_t i = 0; i < 2; ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = set;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &infos[i];
    }
    vkUpdateDescriptorSets(dev, 2, writes.data(), 0, nullptr);

    REQUIRE(ctx.submitAndWait(ctx.compute_queue, ctx.command_pool, [&](VkCommandBuffer cmd) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
        const uint32_t pc[2] = {count, static_cast<uint32_t>(encoder)};
        vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
        vkCmdDispatch(cmd, (count + 63u) / 64u, 1, 1);
        VkMemoryBarrier2 mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
        mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        mb.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
        mb.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
        mb.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
        VkDependencyInfo di{};
        di.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        di.memoryBarrierCount = 1;
        di.pMemoryBarriers = &mb;
        vkCmdPipelineBarrier2(cmd, &di);
        return true;
    }));

    std::vector<Block> blocks(count);
    REQUIRE(vkMapMemory(dev, out.memory, 0, out_bytes, 0, &mapped) == VK_SUCCESS);
    std::memcpy(blocks.data(), mapped, static_cast<size_t>(out_bytes));
    vkUnmapMemory(dev, out.memory);
    vkDestroyDescriptorPool(dev, pool, nullptr);
    vkDestroyPipeline(dev, pipeline, nullptr);
    vkDestroyShaderModule(dev, module, nullptr);
    vkDestroyPipelineLayout(dev, layout, nullptr);
    vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
    ctx.runtime.destroyBuffer(in);
    ctx.runtime.destroyBuffer(out);
    return blocks;
}

struct HdrError {
    double relative = 0.0; // mean |decoded - v| / v
    double bias = 0.0;     // mean (decoded - v) / v
    double log_rmse = 0.0; // of log2(1 + v)
};

using HdrPicture = std::function<std::array<float, 3>(uint32_t x, uint32_t y)>;

// A 256 x 256 picture through BC6H.
HdrError bc6hError(cyntc::test::VkTestContext& ctx, const HdrPicture& picture) {
    constexpr uint32_t kSize = 256;
    std::vector<std::array<float, 3>> image(kSize * kSize);
    for (uint32_t y = 0; y < kSize; ++y) {
        for (uint32_t x = 0; x < kSize; ++x) image[y * kSize + x] = picture(x, y);
    }
    std::vector<Texel> texels;
    texels.reserve(image.size());
    for (uint32_t by = 0; by < kSize; by += 4) {
        for (uint32_t bx = 0; bx < kSize; bx += 4) {
            for (uint32_t i = 0; i < 16; ++i) {
                const auto& c = image[(by + i / 4) * kSize + bx + i % 4];
                texels.push_back({c[0], c[1], c[2], 1.0f});
            }
        }
    }
    const auto blocks = encodeBlocks(ctx, Encoder::Bc6h, texels);
    HdrError e{};
    for (size_t b = 0; b < blocks.size(); ++b) {
        float rgb[48];
        cyntc::ref::decodeBc6hBlock(blocks[b].data(), rgb);
        for (size_t i = 0; i < 16; ++i) {
            for (size_t c = 0; c < 3; ++c) {
                const double want = texels[b * 16 + i][c], got = rgb[i * 3 + c];
                const double rel = (got - want) / std::max(want, 1e-2);
                const double lg = std::log2(1.0 + got) - std::log2(1.0 + want);
                e.relative += std::fabs(rel);
                e.bias += rel;
                e.log_rmse += lg * lg;
            }
        }
    }
    const double n = static_cast<double>(blocks.size()) * 48.0;
    e.relative /= n;
    e.bias /= n;
    e.log_rmse = std::sqrt(e.log_rmse / n);
    return e;
}

} // namespace

TEST_CASE("BC6H encoder: contrasted blocks keep their colours, flat ones their level") {
    cyntc::test::VkTestContext ctx;
    std::string err;
    REQUIRE_MESSAGE(ctx.init(&err), err);

    const float grey[4] = {0.1f, 0.5f, 2.0f, 10.0f};
    std::vector<Texel> texels;
    for (uint32_t i = 0; i < 16; ++i) texels.push_back({grey[i % 4], grey[i % 4], grey[i % 4], 1.0f});
    for (uint32_t i = 0; i < 16; ++i) {
        texels.push_back((i & 1u) ? Texel{0.05f, 0.05f, 4.0f, 1.0f} : Texel{4.0f, 0.05f, 0.05f, 1.0f});
    }
    for (uint32_t i = 0; i < 16; ++i) texels.push_back({0.0f, 0.0f, 0.0f, 1.0f});
    for (uint32_t i = 0; i < 16; ++i) texels.push_back({1.0e6f, 65504.0f, -3.0f, 1.0f}); // out of range: clamped
    const auto blocks = encodeBlocks(ctx, Encoder::Bc6h, texels);
    float rgb[48];

    // Grey steps from 0.1 to 10: 16 levels over 6.6 stops, so at most 0.26 stop away (2 gave 0.245).
    cyntc::ref::decodeBc6hBlock(blocks[0].data(), rgb);
    for (uint32_t i = 0; i < 16; ++i) {
        CAPTURE(i);
        CHECK(std::fabs(std::log2(rgb[i * 3] / grey[i % 4])) < 0.27f);
    }
    // Red against blue: (0.4, 0.05, 0.4) everywhere before.
    cyntc::ref::decodeBc6hBlock(blocks[1].data(), rgb);
    for (uint32_t i = 0; i < 16; ++i) {
        CAPTURE(i);
        CHECK(rgb[i * 3 + 0] == doctest::Approx(texels[16 + i][0]).epsilon(0.03));
        CHECK(rgb[i * 3 + 1] == doctest::Approx(texels[16 + i][1]).epsilon(0.03));
        CHECK(rgb[i * 3 + 2] == doctest::Approx(texels[16 + i][2]).epsilon(0.03));
    }
    cyntc::ref::decodeBc6hBlock(blocks[2].data(), rgb);
    CHECK(*std::max_element(rgb, rgb + 48) == 0.0f);
    cyntc::ref::decodeBc6hBlock(blocks[3].data(), rgb);
    CHECK(rgb[0] == 65504.0f);
    CHECK(rgb[1] == 65504.0f);
    CHECK(rgb[2] == 0.0f);
}

TEST_CASE("BC6H encoder: error on HDR pictures") {
    cyntc::test::VkTestContext ctx;
    std::string err;
    REQUIRE_MESSAGE(ctx.init(&err), err);
    auto report = [](const char* name, const HdrError& e) {
        MESSAGE(std::string(name) << ": relative error " << 100.0 * e.relative << " %, bias " << 100.0 * e.bias
                                  << " %, RMSE of log2(1 + v) " << e.log_rmse);
    };

    // 1.05 % and always too bright before.
    const auto sky = bc6hError(ctx, [](uint32_t, uint32_t y) {
        const float v = static_cast<float>(y) / 256.0f;
        return std::array<float, 3>{0.3f + 0.4f * v, 0.5f + 0.5f * v, 1.0f + 0.8f * v};
    });
    report("smooth sky", sky);
    CHECK(sky.relative < 0.005);
    CHECK(std::fabs(sky.bias) < 0.001);

    // 22.8 % before.
    const auto varied = bc6hError(ctx, [](uint32_t x, uint32_t y) {
        const float n = std::exp2(4.0f * std::sin(static_cast<float>(x) / 256.0f * 40.0f) *
                                  std::cos(static_cast<float>(y) / 256.0f * 35.0f));
        return std::array<float, 3>{n, n * 0.6f + 0.05f, 0.2f / (n + 0.1f)};
    });
    report("varied", varied);
    CHECK(varied.relative < 0.025);
    CHECK(std::fabs(varied.bias) < 0.005);

    // A blue four stops deep, far too dark to be seen, must not take the axis from the red: with every
    // channel counted alike in half-float bits the RMSE is 0.135, worse than the 0.030 of the old encoder.
    std::mt19937 rng(5);
    std::vector<std::array<float, 3>> noise(256u * 256u);
    auto uniform = [&]() { return static_cast<float>(rng() >> 8) / 16777216.0f; };
    for (auto& c : noise) c = {5.0f + 5.0f * uniform(), 1.0f, 1e-4f * std::exp2(4.0f * uniform())};
    const auto dark = bc6hError(ctx, [&](uint32_t x, uint32_t y) { return noise[y * 256u + x]; });
    report("bright red over dark blue noise", dark);
    CHECK(dark.log_rmse < 0.015);
}

TEST_CASE("BC7 encoder: an opaque block decodes to an alpha of 255, black stays black") {
    cyntc::test::VkTestContext ctx;
    std::string err;
    REQUIRE_MESSAGE(ctx.init(&err), err);

    // Every flat colour of a 52^3 grid (multiples of 5), then opaque gradients and noise.
    std::vector<std::array<int, 3>> flat;
    for (int r = 0; r <= 255; r += 5) {
        for (int g = 0; g <= 255; g += 5) {
            for (int b = 0; b <= 255; b += 5) flat.push_back({r, g, b});
        }
    }
    std::vector<Texel> texels;
    texels.reserve((flat.size() + 4096u) * 16u);
    for (const auto& c : flat) {
        texels.insert(texels.end(), 16u, Texel{c[0] / 255.0f, c[1] / 255.0f, c[2] / 255.0f, 1.0f});
    }
    std::mt19937 rng(11);
    auto uniform = [&]() { return static_cast<float>(rng() >> 8) / 16777216.0f; };
    for (uint32_t b = 0; b < 4096u; ++b) {
        const Texel from{uniform(), uniform(), uniform(), 1.0f}, to{uniform(), uniform(), uniform(), 1.0f};
        const float noise = (b & 1u) ? 0.1f : 0.0f;
        for (uint32_t i = 0; i < 16u; ++i) {
            Texel t{};
            for (size_t c = 0; c < 3; ++c) {
                t[c] = std::clamp(from[c] + (to[c] - from[c]) * (static_cast<float>(i) / 15.0f) + noise * (uniform() - 0.5f), 0.0f, 1.0f);
            }
            t[3] = 1.0f;
            texels.push_back(t);
        }
    }

    for (const Encoder encoder : {Encoder::Bc7, Encoder::Bc7HintMode6}) {
        const auto blocks = encodeBlocks(ctx, encoder, texels);
        size_t not_opaque = 0, off_by_more = 0, off = 0;
        double squares = 0.0; // of the errors on the gradients, RGB, in 1/255
        for (size_t b = 0; b < blocks.size(); ++b) {
            uint8_t rgba[64];
            cyntc::ref::decodeBc7Block(blocks[b].data(), rgba);
            bool opaque = true;
            int worst = 0;
            for (size_t i = 0; i < 16; ++i) {
                opaque = opaque && rgba[i * 4 + 3] == 255;
                if (b < flat.size()) {
                    for (size_t c = 0; c < 3; ++c) worst = std::max(worst, std::abs(rgba[i * 4 + c] - flat[b][c]));
                } else {
                    for (size_t c = 0; c < 3; ++c) {
                        const double d = rgba[i * 4 + c] - 255.0 * texels[b * 16 + i][c];
                        squares += d * d;
                    }
                }
            }
            not_opaque += !opaque;
            off += worst != 0;
            off_by_more += worst > 1;
        }
        const bool hint = encoder == Encoder::Bc7HintMode6;
        MESSAGE(std::string(hint ? "hint mode 6" : "no hint") << ": " << not_opaque << " / " << blocks.size()
                << " opaque blocks with an alpha below 255; flat colours not exact: " << off << " / " << flat.size()
                << "; RGB error of the gradients " << std::sqrt(squares / ((blocks.size() - flat.size()) * 48.0)) << " / 255");
        CHECK(not_opaque == 0u);
        CHECK(off_by_more == 0u);
        // Only a channel at 0 next to one that is not may be one step off.
        size_t with_zero = 0;
        for (const auto& c : flat) with_zero += (c[0] == 0 || c[1] == 0 || c[2] == 0) && (c[0] + c[1] + c[2] != 0);
        CHECK(off <= with_zero);
        uint8_t black[64];
        cyntc::ref::decodeBc7Block(blocks[0].data(), black);
        CHECK(black[0] + black[1] + black[2] == 0);
    }

    // Translucent blocks are free to use both values of the shared bit: 254 stays 254.
    texels.assign(16u, Texel{250 / 255.0f, 128 / 255.0f, 64 / 255.0f, 254 / 255.0f});
    uint8_t rgba[64];
    cyntc::ref::decodeBc7Block(encodeBlocks(ctx, Encoder::Bc7, texels)[0].data(), rgba);
    CHECK(rgba[0] == 250);
    CHECK(rgba[1] == 128);
    CHECK(rgba[2] == 64);
    CHECK(rgba[3] == 254);
}
