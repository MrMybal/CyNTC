#include <cyntc/runtime/tile_decompressor.hpp>

#include "tile_bcn_fp16_spv.hpp"
#include "tile_bcn_dp4a_spv.hpp"
#include "tile_bcn_coopmat_spv.hpp"
#include "tile_astc6x6_fp16_spv.hpp"
#include "tile_astc6x6_dp4a_spv.hpp"
#include "tile_astc6x6_coopmat_spv.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <vector>

namespace cyntc::runtime {

namespace {

constexpr uint32_t kShaderFmtAstc4x4 = 101u;
constexpr uint32_t kShaderFmtAstc6x6 = 102u;

struct TileOutputDescPC {
    uint32_t packed_meta;
    uint32_t hints_info;
    uint32_t dst_block_xy;
    uint32_t dst_row_stride_blocks;
};
static_assert(sizeof(TileOutputDescPC) == 16);

struct TileDecodeEncodePC {
    int32_t  tile_origin_px_x;
    int32_t  tile_origin_px_y;
    uint32_t tile_blocks_x;
    uint32_t tile_blocks_y;
    uint32_t mip_level;
    uint32_t target_width;
    uint32_t target_height;
    uint32_t mip_blocks_x;
    uint32_t output_count;
    uint32_t reserved0;
    uint32_t reserved1;
    uint32_t reserved2;
    TileOutputDescPC outputs[4];
};
static_assert(sizeof(TileDecodeEncodePC) == 112);

uint32_t resolveOutputBlockBytes(const GpuAsset& asset, const TileOutputTarget& ot) noexcept {
    if (ot.arm_format_override != ArmFormat::None) {
        return blockByteSize(ot.arm_format_override);
    }
    const uint32_t ti = std::min<uint32_t>(ot.texture_index, static_cast<uint32_t>(asset.textures.size()) - 1u);
    const DesktopFormat dfmt = (ot.format_override != DesktopFormat::None)
        ? ot.format_override
        : static_cast<DesktopFormat>(asset.textures[ti].desktop_format);
    return blockByteSize(dfmt);
}

} // namespace

TileDecompressor::~TileDecompressor() {
    shutdown();
}

bool TileDecompressor::init(const VulkanRuntime& runtime, std::string* out_error) {
    shutdown();
    if (!runtime.isInitialized()) {
        if (out_error) *out_error = "VulkanRuntime not initialized";
        return false;
    }
    rt_ = &runtime;
    const auto& vk = rt_->vk();
    VkDevice dev = rt_->device();

    auto makeLayout = [&](uint32_t count, VkDescriptorSetLayout& out_dsl, VkPipelineLayout& out_pl) -> bool {
        std::vector<VkDescriptorSetLayoutBinding> bindings(count);
        bindings[0].binding = 0;
        bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        bindings[0].descriptorCount = 1;
        bindings[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        for (uint32_t i = 1; i < count; ++i) {
            bindings[i].binding = i;
            bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[i].descriptorCount = 1;
            bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dslci.bindingCount = count;
        dslci.pBindings = bindings.data();
        if (vk.vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &out_dsl) != VK_SUCCESS) return false;

        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(TileDecodeEncodePC)};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &out_dsl;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
        return vk.vkCreatePipelineLayout(dev, &plci, nullptr, &out_pl) == VK_SUCCESS;
    };

    // FP16/DP4a multi-output uses 14 bindings (0..13)
    if (!makeLayout(14, dsl_, pipe_layout_)) {
        if (out_error) *out_error = "Failed to create TileDecompressor layout";
        shutdown();
        return false;
    }

    auto createPipe = [&](std::span<const uint32_t> spv, const char* entry, VkPipelineLayout pl, bool require_wave32 = false) -> VkPipeline {
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = spv.size_bytes();
        smci.pCode = spv.data();
        VkShaderModule sm = VK_NULL_HANDLE;
        if (vk.vkCreateShaderModule(dev, &smci, nullptr, &sm) != VK_SUCCESS) return VK_NULL_HANDLE;
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rss{
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
        rss.requiredSubgroupSize = 32u;
        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = sm;
        cpci.stage.pName = entry;
        if (require_wave32) {
            cpci.stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
            cpci.stage.pNext = &rss;
        }
        cpci.layout = pl;
        VkPipeline pipe = VK_NULL_HANDLE;
        vk.vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe);
        vk.vkDestroyShaderModule(dev, sm, nullptr);
        return pipe;
    };

    pipe_fp16_ = createPipe(cyntc::shaders::getTileBcnFp16Spv(), "mainTileBcnFp16", pipe_layout_);
    pipe_astc6x6_fp16_ = createPipe(cyntc::shaders::getTileAstc6x6Fp16Spv(), "mainTileAstc6x6Fp16", pipe_layout_);
    if (pipe_fp16_ == VK_NULL_HANDLE || pipe_astc6x6_fp16_ == VK_NULL_HANDLE) {
        if (out_error) *out_error = "Failed to create TileDecompressor FP16 pipelines";
        shutdown();
        return false;
    }

    if (rt_->capabilities().supports_dp4a) {
        pipe_dp4a_ = createPipe(cyntc::shaders::getTileBcnDp4aSpv(), "mainTileBcnDp4a", pipe_layout_);
        pipe_astc6x6_dp4a_ = createPipe(cyntc::shaders::getTileAstc6x6Dp4aSpv(), "mainTileAstc6x6Dp4a", pipe_layout_);
    }

    if (rt_->capabilities().supports_coop_matrix) {
        // CoopMat multi-output uses 12 bindings (0..11)
        if (makeLayout(12, dsl_coopmat_, pipe_layout_coopmat_)) {
            const bool req_w32 = rt_->capabilities().coop_matrix_use_wave32_control;
            pipe_coopmat_ = createPipe(
                cyntc::shaders::getTileBcnCoopmatSpv(),
                "mainTileBcnCoopMat",
                pipe_layout_coopmat_,
                req_w32);
            pipe_astc6x6_coopmat_ = createPipe(
                cyntc::shaders::getTileAstc6x6CoopmatSpv(),
                "mainTileAstc6x6CoopMat",
                pipe_layout_coopmat_,
                req_w32);
        }
    }

    std::array<VkDescriptorPoolSize, 2> pool_sizes{{
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 256},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 256 * 13},
    }};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    dpci.maxSets = 256;
    dpci.poolSizeCount = static_cast<uint32_t>(pool_sizes.size());
    dpci.pPoolSizes = pool_sizes.data();
    if (vk.vkCreateDescriptorPool(dev, &dpci, nullptr, &desc_pool_) != VK_SUCCESS) {
        if (out_error) *out_error = "Failed to create TileDecompressor descriptor pool";
        shutdown();
        return false;
    }

    return true;
}

void TileDecompressor::shutdown() {
    if (!rt_ || !rt_->isInitialized()) {
        rt_ = nullptr;
        return;
    }
    const auto& vk = rt_->vk();
    VkDevice dev = rt_->device();
    if (pipe_fp16_) vk.vkDestroyPipeline(dev, pipe_fp16_, nullptr);
    if (pipe_dp4a_) vk.vkDestroyPipeline(dev, pipe_dp4a_, nullptr);
    if (pipe_coopmat_) vk.vkDestroyPipeline(dev, pipe_coopmat_, nullptr);
    if (pipe_astc6x6_fp16_) vk.vkDestroyPipeline(dev, pipe_astc6x6_fp16_, nullptr);
    if (pipe_astc6x6_dp4a_) vk.vkDestroyPipeline(dev, pipe_astc6x6_dp4a_, nullptr);
    if (pipe_astc6x6_coopmat_) vk.vkDestroyPipeline(dev, pipe_astc6x6_coopmat_, nullptr);
    if (desc_pool_) vk.vkDestroyDescriptorPool(dev, desc_pool_, nullptr);
    if (pipe_layout_) vk.vkDestroyPipelineLayout(dev, pipe_layout_, nullptr);
    if (pipe_layout_coopmat_) vk.vkDestroyPipelineLayout(dev, pipe_layout_coopmat_, nullptr);
    if (dsl_) vk.vkDestroyDescriptorSetLayout(dev, dsl_, nullptr);
    if (dsl_coopmat_) vk.vkDestroyDescriptorSetLayout(dev, dsl_coopmat_, nullptr);

    pipe_fp16_ = pipe_dp4a_ = pipe_coopmat_ = VK_NULL_HANDLE;
    pipe_astc6x6_fp16_ = pipe_astc6x6_dp4a_ = pipe_astc6x6_coopmat_ = VK_NULL_HANDLE;
    desc_pool_ = VK_NULL_HANDLE;
    pipe_layout_ = pipe_layout_coopmat_ = VK_NULL_HANDLE;
    dsl_ = dsl_coopmat_ = VK_NULL_HANDLE;
    rt_ = nullptr;
}

bool TileDecompressor::supportsBackend(ModeABackend backend) const noexcept {
    if (backend == ModeABackend::CoopMat) return pipe_coopmat_ != VK_NULL_HANDLE;
    if (backend == ModeABackend::Dp4a)    return pipe_dp4a_ != VK_NULL_HANDLE;
    if (backend == ModeABackend::Fp16)    return pipe_fp16_ != VK_NULL_HANDLE;
    return pipe_fp16_ != VK_NULL_HANDLE || pipe_dp4a_ != VK_NULL_HANDLE || pipe_coopmat_ != VK_NULL_HANDLE;
}

ModeABackend TileDecompressor::resolveBackend(ModeABackend requested, bool is_astc_6x6) const noexcept {
    const bool has_cm = is_astc_6x6 ? (pipe_astc6x6_coopmat_ != VK_NULL_HANDLE) : (pipe_coopmat_ != VK_NULL_HANDLE);
    if (requested == ModeABackend::CoopMat && has_cm) return ModeABackend::CoopMat;
    if (requested == ModeABackend::Dp4a && pipe_dp4a_) return ModeABackend::Dp4a;
    if (requested == ModeABackend::Fp16) return ModeABackend::Fp16;
    if (has_cm) return ModeABackend::CoopMat;
    if (pipe_dp4a_) return ModeABackend::Dp4a;
    return ModeABackend::Fp16;
}

VkDescriptorSet TileDecompressor::allocateAndUpdateMultiSet(
    const GpuAsset& asset,
    std::span<const VkBuffer> out_blocks_ssbos,
    bool for_coopmat) const {
    if (out_blocks_ssbos.empty()) return VK_NULL_HANDLE;

    const auto& vk = rt_->vk();
    VkDevice dev = rt_->device();

    const bool use_cm = for_coopmat && (dsl_coopmat_ != VK_NULL_HANDLE);
    VkDescriptorSetLayout layout = use_cm ? dsl_coopmat_ : dsl_;

    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = desc_pool_;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &layout;
    VkDescriptorSet ds = VK_NULL_HANDLE;
    if (vk.vkAllocateDescriptorSets(dev, &dsai, &ds) != VK_SUCCESS) return VK_NULL_HANDLE;

    VkBuffer b0 = out_blocks_ssbos[0];
    VkBuffer b1 = (out_blocks_ssbos.size() > 1 && out_blocks_ssbos[1] != VK_NULL_HANDLE) ? out_blocks_ssbos[1] : b0;
    VkBuffer b2 = (out_blocks_ssbos.size() > 2 && out_blocks_ssbos[2] != VK_NULL_HANDLE) ? out_blocks_ssbos[2] : b0;
    VkBuffer b3 = (out_blocks_ssbos.size() > 3 && out_blocks_ssbos[3] != VK_NULL_HANDLE) ? out_blocks_ssbos[3] : b0;

    if (use_cm) {
        VkDescriptorBufferInfo infos[12] = {
            {asset.asset_info_ubo.buffer, 0, VK_WHOLE_SIZE},
            {asset.mip_grids_ssbo.buffer, 0, VK_WHOLE_SIZE},
            {asset.coop_layers_ssbo.buffer, 0, VK_WHOLE_SIZE},
            {asset.fp16_weights_ssbo.buffer, 0, VK_WHOLE_SIZE},
            {asset.latent_ssbo.buffer, 0, VK_WHOLE_SIZE},
            {asset.channel_norms_ssbo.buffer, 0, VK_WHOLE_SIZE},
            {asset.bc7_hints_ssbo.buffer, 0, VK_WHOLE_SIZE},
            {b0, 0, VK_WHOLE_SIZE},
            {asset.fp16_biases_ssbo.buffer, 0, VK_WHOLE_SIZE},
            {b1, 0, VK_WHOLE_SIZE},
            {b2, 0, VK_WHOLE_SIZE},
            {b3, 0, VK_WHOLE_SIZE},
        };
        VkWriteDescriptorSet writes[12]{};
        for (uint32_t i = 0; i < 12; ++i) {
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = ds;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = (i == 0) ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &infos[i];
        }
        vk.vkUpdateDescriptorSets(dev, 12, writes, 0, nullptr);
    } else {
        VkDescriptorBufferInfo infos[14] = {
            {asset.asset_info_ubo.buffer, 0, VK_WHOLE_SIZE},
            {asset.mip_grids_ssbo.buffer, 0, VK_WHOLE_SIZE},
            {asset.cynnl_layers_ssbo.buffer, 0, VK_WHOLE_SIZE},
            {asset.cynnl_fp16_params_ssbo.buffer, 0, VK_WHOLE_SIZE},
            {asset.latent_ssbo.buffer, 0, VK_WHOLE_SIZE},
            {asset.channel_norms_ssbo.buffer, 0, VK_WHOLE_SIZE},
            {asset.bc7_hints_ssbo.buffer, 0, VK_WHOLE_SIZE},
            {b0, 0, VK_WHOLE_SIZE},
            {asset.cynnl_int8_weights_ssbo.buffer, 0, VK_WHOLE_SIZE},
            {asset.cynnl_int8_scales_ssbo.buffer, 0, VK_WHOLE_SIZE},
            {asset.cynnl_float_params_ssbo.buffer, 0, VK_WHOLE_SIZE},
            {b1, 0, VK_WHOLE_SIZE},
            {b2, 0, VK_WHOLE_SIZE},
            {b3, 0, VK_WHOLE_SIZE},
        };
        VkWriteDescriptorSet writes[14]{};
        for (uint32_t i = 0; i < 14; ++i) {
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = ds;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = (i == 0) ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &infos[i];
        }
        vk.vkUpdateDescriptorSets(dev, 14, writes, 0, nullptr);
    }
    return ds;
}

VkDescriptorSet TileDecompressor::allocateAndUpdateSet(const GpuAsset& asset, VkBuffer out_blocks_ssbo, bool for_coopmat) const {
    const VkBuffer bufs[1] = {out_blocks_ssbo};
    return allocateAndUpdateMultiSet(asset, bufs, for_coopmat);
}

void TileDecompressor::freeSet(VkDescriptorSet set) const {
    if (rt_ && set != VK_NULL_HANDLE) {
        rt_->vk().vkFreeDescriptorSets(rt_->device(), desc_pool_, 1, &set);
    }
}

void TileDecompressor::cmdDecompressTileMultiOutput(
    VkCommandBuffer cmd,
    VkDescriptorSet set,
    const GpuAsset& asset,
    const TileMultiOutputParams& params) const {
    if (params.outputs.empty() || asset.textures.empty()) return;

    const auto& vk = rt_->vk();
    const uint32_t mip = std::min<uint32_t>(params.mip_level, asset.num_mips - 1u);
    const uint32_t native_w = std::max(1u, asset.width >> mip);
    const uint32_t native_h = std::max(1u, asset.height >> mip);
    const uint32_t target_w = (params.output_width > 0u) ? params.output_width : native_w;
    const uint32_t target_h = (params.output_height > 0u) ? params.output_height : native_h;
    const bool is_scaled = (target_w != native_w) || (target_h != native_h);

    const uint32_t out_count = std::min<uint32_t>(static_cast<uint32_t>(params.outputs.size()), kMaxFusedOutputs);
    const bool is_astc_6x6 = (params.outputs[0].arm_format_override == ArmFormat::ASTC_6x6);

    TileDecodeEncodePC pc{};
    pc.tile_origin_px_x = params.tile_origin_px_x;
    pc.tile_origin_px_y = params.tile_origin_px_y;
    pc.tile_blocks_x = params.tile_blocks_x;
    pc.tile_blocks_y = params.tile_blocks_y;
    pc.mip_level = mip;
    pc.target_width = target_w;
    pc.target_height = target_h;
    pc.mip_blocks_x = is_astc_6x6 ? ((native_w + 5u) / 6u) : ((native_w + 3u) / 4u);
    pc.output_count = out_count;

    for (uint32_t i = 0; i < out_count; ++i) {
        const auto& ot = params.outputs[i];
        const uint32_t ti = std::min<uint32_t>(ot.texture_index, static_cast<uint32_t>(asset.textures.size()) - 1u);
        const auto& td = asset.textures[ti];

        uint32_t shader_fmt = 0u;
        uint32_t hints_info = 0u;

        if (ot.arm_format_override == ArmFormat::ASTC_6x6) {
            shader_fmt = kShaderFmtAstc6x6;
        } else if (ot.arm_format_override == ArmFormat::ASTC_4x4) {
            shader_fmt = kShaderFmtAstc4x4;
        } else {
            const DesktopFormat fmt = (ot.format_override != DesktopFormat::None)
                ? ot.format_override
                : static_cast<DesktopFormat>(td.desktop_format);
            shader_fmt = static_cast<uint32_t>(fmt);
            // Automatically disable BCH7 hints whenever target resolution differs from native mip resolution!
            if (!is_scaled && ot.use_bc7_hints && fmt == DesktopFormat::BC7 && asset.has_bc7_hints) {
                if (const auto* he = asset.bc7_hints_table.find(static_cast<uint16_t>(ti), static_cast<uint16_t>(mip))) {
                    hints_info = 0x80000000u | (he->byte_offset & 0x7FFFFFFFu);
                }
            }
        }

        auto& od = pc.outputs[i];
        od.packed_meta =
            (static_cast<uint32_t>(td.first_channel) & 0xFFu) |
            ((static_cast<uint32_t>(td.channel_count) & 0xFFu) << 8u) |
            ((static_cast<uint32_t>(td.color_space) & 0xFFu) << 16u) |
            ((shader_fmt & 0xFFu) << 24u);
        od.hints_info = hints_info;
        od.dst_block_xy =
            (ot.dst_block_offset_x & 0xFFFFu) |
            ((ot.dst_block_offset_y & 0xFFFFu) << 16u);
        od.dst_row_stride_blocks =
            (ot.dst_row_stride_blocks > 0u) ? ot.dst_row_stride_blocks : params.tile_blocks_x;
    }

    const ModeABackend b = resolveBackend(params.backend, is_astc_6x6);

    if (is_astc_6x6) {
        if (b == ModeABackend::CoopMat && pipe_astc6x6_coopmat_) {
            vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_astc6x6_coopmat_);
            vk.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_coopmat_, 0, 1, &set, 0, nullptr);
            vk.vkCmdPushConstants(cmd, pipe_layout_coopmat_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            // 1 workgroup (Wave32) = 2x2 ASTC 6x6 blocks (144 pixels = 9 exact MatA 16x16 tiles!)
            vk.vkCmdDispatch(cmd, (params.tile_blocks_x + 1u) / 2u, (params.tile_blocks_y + 1u) / 2u, 1u);
            return;
        }
        VkPipeline pipe = (b == ModeABackend::Dp4a && pipe_astc6x6_dp4a_) ? pipe_astc6x6_dp4a_ : pipe_astc6x6_fp16_;
        vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vk.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &set, 0, nullptr);
        vk.vkCmdPushConstants(cmd, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vk.vkCmdDispatch(cmd, params.tile_blocks_x, params.tile_blocks_y, 1u);
        return;
    }

    if (b == ModeABackend::CoopMat && pipe_coopmat_) {
        vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_coopmat_);
        vk.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_coopmat_, 0, 1, &set, 0, nullptr);
        vk.vkCmdPushConstants(cmd, pipe_layout_coopmat_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        // 1 subgroup (Wave32) = 2 horizontal 4x4 blocks (32 pixels, 100% lane occupancy & 2x MatB reuse!)
        vk.vkCmdDispatch(cmd, (params.tile_blocks_x + 1u) / 2u, params.tile_blocks_y, 1u);
        return;
    }

    VkPipeline pipe = (b == ModeABackend::Dp4a && pipe_dp4a_) ? pipe_dp4a_ : pipe_fp16_;
    vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vk.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &set, 0, nullptr);
    vk.vkCmdPushConstants(cmd, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vk.vkCmdDispatch(cmd, (params.tile_blocks_x + 1u) / 2u, (params.tile_blocks_y + 1u) / 2u, 1u);
}

void TileDecompressor::cmdDecompressTileToBlocks(
    VkCommandBuffer cmd,
    VkDescriptorSet set,
    const GpuAsset& asset,
    const TileDecompressParams& params) const {
    TileMultiOutputParams mp{};
    mp.mip_level = params.mip_level;
    mp.tile_origin_px_x = params.tile_origin_px_x;
    mp.tile_origin_px_y = params.tile_origin_px_y;
    mp.tile_blocks_x = params.tile_blocks_x;
    mp.tile_blocks_y = params.tile_blocks_y;
    mp.output_width = params.output_width;
    mp.output_height = params.output_height;
    mp.backend = params.backend;

    TileOutputTarget ot{};
    ot.texture_index = params.texture_index;
    ot.dst_block_offset_x = params.dst_block_offset_x;
    ot.dst_block_offset_y = params.dst_block_offset_y;
    ot.dst_row_stride_blocks = params.dst_row_stride_blocks;
    ot.format_override = params.format_override;
    ot.arm_format_override = params.arm_format_override;
    ot.use_bc7_hints = params.use_bc7_hints;
    mp.outputs.push_back(ot);

    cmdDecompressTileMultiOutput(cmd, set, asset, mp);
}

bool TileDecompressor::decompressFullPackToImages(
    const GpuAsset& asset,
    const FullMultiDecompressOptions& options,
    VkQueue async_compute_queue,
    VkCommandPool cmd_pool,
    std::vector<GpuCompressedImage>& out_images,
    double* out_gpu_time_ms,
    std::string* out_error) const {
    if (!rt_ || asset.textures.empty()) {
        if (out_error) *out_error = "Invalid runtime or asset";
        return false;
    }

    std::vector<TileOutputTarget> targets = options.outputs;
    if (targets.empty()) {
        const uint32_t n = std::min<uint32_t>(static_cast<uint32_t>(asset.textures.size()), kMaxFusedOutputs);
        targets.resize(n);
        for (uint32_t i = 0; i < n; ++i) {
            targets[i].texture_index = i;
            targets[i].use_bc7_hints = options.use_bc7_hints;
        }
    }
    const uint32_t out_count = std::min<uint32_t>(static_cast<uint32_t>(targets.size()), kMaxFusedOutputs);
    targets.resize(out_count);

    const bool is_astc_6x6 = (targets[0].arm_format_override == ArmFormat::ASTC_6x6);
    const uint32_t blk_dim = is_astc_6x6 ? 6u : 4u;

    const uint32_t first_mip = std::min<uint32_t>(options.first_mip, asset.num_mips - 1u);
    const uint32_t avail_mips = asset.num_mips - first_mip;
    const uint32_t num_mips = (options.mip_count == 0u) ? avail_mips : std::min(options.mip_count, avail_mips);

    const uint32_t native_base_w = std::max(1u, asset.width >> first_mip);
    const uint32_t native_base_h = std::max(1u, asset.height >> first_mip);
    const uint32_t base_w = (options.output_width > 0u) ? options.output_width : native_base_w;
    const uint32_t base_h = (options.output_height > 0u) ? options.output_height : native_base_h;

    out_images.assign(out_count, GpuCompressedImage{});
    std::vector<GpuBuffer> scratches(out_count);
    std::vector<uint32_t> blk_bytes(out_count, 0u);
    std::vector<VkBuffer> scratch_handles(out_count, VK_NULL_HANDLE);

    auto cleanupOnFail = [&]() {
        for (auto& img : out_images) rt_->destroyCompressedImage(img);
        out_images.clear();
        for (auto& sb : scratches) rt_->destroyBuffer(sb);
    };

    const uint32_t max_bx = (base_w + blk_dim - 1u) / blk_dim;
    const uint32_t max_by = (base_h + blk_dim - 1u) / blk_dim;

    for (uint32_t i = 0; i < out_count; ++i) {
        const auto& ot = targets[i];
        const uint32_t ti = std::min<uint32_t>(ot.texture_index, static_cast<uint32_t>(asset.textures.size()) - 1u);
        const auto& td = asset.textures[ti];
        const ColorSpace cs = options.force_unorm_view ? ColorSpace::Linear : static_cast<ColorSpace>(td.color_space);

        VkFormat vk_fmt = VK_FORMAT_UNDEFINED;
        if (ot.arm_format_override != ArmFormat::None) {
            vk_fmt = toVkFormat(ot.arm_format_override, cs);
            blk_bytes[i] = blockByteSize(ot.arm_format_override);
        } else {
            const DesktopFormat dfmt = (ot.format_override != DesktopFormat::None)
                ? ot.format_override
                : static_cast<DesktopFormat>(td.desktop_format);
            vk_fmt = toVkFormat(dfmt, cs);
            blk_bytes[i] = blockByteSize(dfmt);
        }

        if (vk_fmt == VK_FORMAT_UNDEFINED || blk_bytes[i] == 0u) {
            cleanupOnFail();
            if (out_error) *out_error = "Unsupported format for Mode C decompression";
            return false;
        }

        if (!rt_->createCompressedImage(
                base_w, base_h, num_mips, vk_fmt,
                VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                out_images[i])) {
            cleanupOnFail();
            if (out_error) *out_error = "Failed to allocate native compressed VkImage";
            return false;
        }

        const VkDeviceSize sb_bytes = static_cast<VkDeviceSize>(max_bx) * max_by * blk_bytes[i];
        if (!rt_->createBuffer(
                sb_bytes,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                scratches[i])) {
            cleanupOnFail();
            if (out_error) *out_error = "Failed to allocate block scratch buffer";
            return false;
        }
        scratch_handles[i] = scratches[i].buffer;
    }

    const ModeABackend resolved = resolveBackend(options.backend, is_astc_6x6);
    const bool use_cm = (resolved == ModeABackend::CoopMat);
    VkDescriptorSet ds = allocateAndUpdateMultiSet(asset, scratch_handles, use_cm);

    const auto& vk = rt_->vk();
    VkDevice dev = rt_->device();

    VkQueryPool qp = VK_NULL_HANDLE;
    if (out_gpu_time_ms) {
        VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qpci.queryCount = 2;
        vk.vkCreateQueryPool(dev, &qpci, nullptr, &qp);
    }

    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = cmd_pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    vk.vkAllocateCommandBuffers(dev, &cbai, &cmd);

    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vk.vkBeginCommandBuffer(cmd, &bi);

    if (qp) {
        vk.vkCmdResetQueryPool(cmd, qp, 0, 2);
        vk.vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
    }

    std::vector<VkImageMemoryBarrier> to_dst(out_count);
    for (uint32_t i = 0; i < out_count; ++i) {
        to_dst[i] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        to_dst[i].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        to_dst[i].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        to_dst[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_dst[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_dst[i].image = out_images[i].image;
        to_dst[i].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, num_mips, 0, 1};
        to_dst[i].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    }
    vk.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                            0, 0, nullptr, 0, nullptr, out_count, to_dst.data());

    for (uint32_t m = 0; m < num_mips; ++m) {
        const uint32_t src_mip = first_mip + m;
        const uint32_t mw = std::max(1u, base_w >> m);
        const uint32_t mh = std::max(1u, base_h >> m);
        const uint32_t bx = (mw + blk_dim - 1u) / blk_dim;
        const uint32_t by = (mh + blk_dim - 1u) / blk_dim;

        TileMultiOutputParams mp{};
        mp.mip_level = src_mip;
        mp.tile_blocks_x = bx;
        mp.tile_blocks_y = by;
        mp.output_width = mw;
        mp.output_height = mh;
        mp.backend = resolved;
        mp.outputs = targets;
        for (auto& ot : mp.outputs) {
            ot.dst_row_stride_blocks = bx;
            ot.use_bc7_hints = ot.use_bc7_hints && options.use_bc7_hints;
        }
        cmdDecompressTileMultiOutput(cmd, ds, asset, mp);

        std::vector<VkBufferMemoryBarrier> bmbs(out_count);
        for (uint32_t i = 0; i < out_count; ++i) {
            bmbs[i] = {VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
            bmbs[i].srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            bmbs[i].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            bmbs[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bmbs[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bmbs[i].buffer = scratches[i].buffer;
            bmbs[i].offset = 0;
            bmbs[i].size = static_cast<VkDeviceSize>(bx) * by * blk_bytes[i];
        }
        vk.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                0, 0, nullptr, out_count, bmbs.data(), 0, nullptr);

        for (uint32_t i = 0; i < out_count; ++i) {
            VkBufferImageCopy region{};
            region.bufferOffset = 0;
            region.bufferRowLength = bx * blk_dim;
            region.bufferImageHeight = by * blk_dim;
            region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0, 1};
            region.imageExtent = {mw, mh, 1};
            vk.vkCmdCopyBufferToImage(cmd, scratches[i].buffer, out_images[i].image,
                                      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
        }

        if (m + 1u < num_mips) {
            for (uint32_t i = 0; i < out_count; ++i) {
                bmbs[i].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                bmbs[i].dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            }
            vk.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                    0, 0, nullptr, out_count, bmbs.data(), 0, nullptr);
        }
    }

    std::vector<VkImageMemoryBarrier> to_read(out_count);
    for (uint32_t i = 0; i < out_count; ++i) {
        to_read[i] = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        to_read[i].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        to_read[i].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        to_read[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_read[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_read[i].image = out_images[i].image;
        to_read[i].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, num_mips, 0, 1};
        to_read[i].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        to_read[i].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    }
    vk.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            0, 0, nullptr, 0, nullptr, out_count, to_read.data());

    if (qp) vk.vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
    vk.vkEndCommandBuffer(cmd);

    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    vk.vkQueueSubmit(async_compute_queue, 1, &si, VK_NULL_HANDLE);
    vk.vkQueueWaitIdle(async_compute_queue);

    if (qp && out_gpu_time_ms) {
        uint64_t ts[2]{};
        vk.vkGetQueryPoolResults(dev, qp, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                                 VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        *out_gpu_time_ms = static_cast<double>(ts[1] - ts[0]) *
                           static_cast<double>(rt_->capabilities().timestamp_period_ns) * 1e-6;
        vk.vkDestroyQueryPool(dev, qp, nullptr);
    }

    vk.vkFreeCommandBuffers(dev, cmd_pool, 1, &cmd);
    freeSet(ds);
    for (auto& sb : scratches) rt_->destroyBuffer(sb);
    return true;
}

bool TileDecompressor::decompressFullTextureToImage(
    const GpuAsset& asset,
    const FullDecompressOptions& options,
    VkQueue async_compute_queue,
    VkCommandPool cmd_pool,
    GpuCompressedImage& out_image,
    double* out_gpu_time_ms,
    std::string* out_error) const {
    FullMultiDecompressOptions mo{};
    mo.first_mip = options.first_mip;
    mo.mip_count = options.mip_count;
    mo.output_width = options.output_width;
    mo.output_height = options.output_height;
    mo.backend = options.backend;
    mo.use_bc7_hints = options.use_bc7_hints;
    mo.force_unorm_view = options.force_unorm_view;

    TileOutputTarget ot{};
    ot.texture_index = options.texture_index;
    ot.format_override = options.format_override;
    ot.arm_format_override = options.arm_format_override;
    ot.use_bc7_hints = options.use_bc7_hints;
    mo.outputs.push_back(ot);

    std::vector<GpuCompressedImage> imgs;
    if (!decompressFullPackToImages(asset, mo, async_compute_queue, cmd_pool, imgs, out_gpu_time_ms, out_error)) {
        return false;
    }
    out_image = imgs[0];
    return true;
}

bool TileDecompressor::decompressMultiMipToBlockBuffers(
    const GpuAsset& asset,
    const TileMultiOutputParams& params,
    VkQueue async_compute_queue,
    VkCommandPool cmd_pool,
    std::vector<std::vector<uint8_t>>& out_blocks_per_output,
    double* out_gpu_us,
    std::string* out_error) const {
    if (!rt_ || asset.textures.empty() || params.outputs.empty()) {
        if (out_error) *out_error = "Invalid runtime, asset, or empty outputs";
        return false;
    }

    const uint32_t out_count = std::min<uint32_t>(static_cast<uint32_t>(params.outputs.size()), kMaxFusedOutputs);
    const bool is_astc_6x6 = (params.outputs[0].arm_format_override == ArmFormat::ASTC_6x6);

    const auto host_flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    std::vector<GpuBuffer> out_bufs(out_count);
    std::vector<VkBuffer> handles(out_count, VK_NULL_HANDLE);
    std::vector<VkDeviceSize> byte_sizes(out_count, 0);

    for (uint32_t i = 0; i < out_count; ++i) {
        const uint32_t blk_bytes = resolveOutputBlockBytes(asset, params.outputs[i]);
        byte_sizes[i] = static_cast<VkDeviceSize>(params.tile_blocks_x) * params.tile_blocks_y * blk_bytes;
        if (!rt_->createBuffer(byte_sizes[i], VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_flags, out_bufs[i])) {
            for (auto& b : out_bufs) rt_->destroyBuffer(b);
            if (out_error) *out_error = "Failed to allocate host-visible block buffer";
            return false;
        }
        handles[i] = out_bufs[i].buffer;
    }

    const ModeABackend resolved = resolveBackend(params.backend, is_astc_6x6);
    const bool use_cm = (resolved == ModeABackend::CoopMat);
    VkDescriptorSet ds = allocateAndUpdateMultiSet(asset, handles, use_cm);

    const auto& vk = rt_->vk();
    VkDevice dev = rt_->device();

    VkQueryPool qp = VK_NULL_HANDLE;
    if (out_gpu_us) {
        VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qpci.queryCount = 2;
        vk.vkCreateQueryPool(dev, &qpci, nullptr, &qp);
    }

    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = cmd_pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    vk.vkAllocateCommandBuffers(dev, &cbai, &cmd);

    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vk.vkBeginCommandBuffer(cmd, &bi);
    if (qp) {
        vk.vkCmdResetQueryPool(cmd, qp, 0, 2);
        vk.vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
    }

    TileMultiOutputParams mp = params;
    mp.backend = resolved;
    cmdDecompressTileMultiOutput(cmd, ds, asset, mp);

    if (qp) vk.vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
    vk.vkEndCommandBuffer(cmd);

    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    vk.vkQueueSubmit(async_compute_queue, 1, &si, VK_NULL_HANDLE);
    vk.vkQueueWaitIdle(async_compute_queue);

    if (qp && out_gpu_us) {
        uint64_t ts[2]{};
        vk.vkGetQueryPoolResults(dev, qp, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                                 VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        *out_gpu_us = static_cast<double>(ts[1] - ts[0]) *
                      static_cast<double>(rt_->capabilities().timestamp_period_ns) * 1e-3;
        vk.vkDestroyQueryPool(dev, qp, nullptr);
    }

    out_blocks_per_output.resize(out_count);
    for (uint32_t i = 0; i < out_count; ++i) {
        out_blocks_per_output[i].resize(static_cast<size_t>(byte_sizes[i]));
        void* mapped = nullptr;
        vk.vkMapMemory(dev, out_bufs[i].memory, 0, byte_sizes[i], 0, &mapped);
        std::memcpy(out_blocks_per_output[i].data(), mapped, static_cast<size_t>(byte_sizes[i]));
        vk.vkUnmapMemory(dev, out_bufs[i].memory);
        rt_->destroyBuffer(out_bufs[i]);
    }

    vk.vkFreeCommandBuffers(dev, cmd_pool, 1, &cmd);
    freeSet(ds);
    return true;
}

bool TileDecompressor::decompressMipToBlockBuffer(
    const GpuAsset& asset,
    const TileDecompressParams& params,
    VkQueue async_compute_queue,
    VkCommandPool cmd_pool,
    std::vector<uint8_t>& out_blocks,
    double* out_gpu_us,
    std::string* out_error) const {
    TileMultiOutputParams mp{};
    mp.mip_level = params.mip_level;
    mp.tile_origin_px_x = params.tile_origin_px_x;
    mp.tile_origin_px_y = params.tile_origin_px_y;
    mp.tile_blocks_x = params.tile_blocks_x;
    mp.tile_blocks_y = params.tile_blocks_y;
    mp.output_width = params.output_width;
    mp.output_height = params.output_height;
    mp.backend = params.backend;

    TileOutputTarget ot{};
    ot.texture_index = params.texture_index;
    ot.dst_block_offset_x = params.dst_block_offset_x;
    ot.dst_block_offset_y = params.dst_block_offset_y;
    ot.dst_row_stride_blocks = params.dst_row_stride_blocks;
    ot.format_override = params.format_override;
    ot.arm_format_override = params.arm_format_override;
    ot.use_bc7_hints = params.use_bc7_hints;
    mp.outputs.push_back(ot);

    std::vector<std::vector<uint8_t>> multi;
    if (!decompressMultiMipToBlockBuffers(asset, mp, async_compute_queue, cmd_pool, multi, out_gpu_us, out_error)) {
        return false;
    }
    out_blocks = std::move(multi[0]);
    return true;
}

} // namespace cyntc::runtime
