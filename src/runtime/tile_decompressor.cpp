#include <cyntc/runtime/tile_decompressor.hpp>

#include "tile_bcn_fp16_spv.hpp"
#include "tile_bcn_dp4a_spv.hpp"
#include "tile_bcn_coopmat_spv.hpp"
#include "tile_astc6x6_fp16_spv.hpp"
#include "tile_astc6x6_dp4a_spv.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <vector>

namespace cyntc::runtime {

namespace {

constexpr uint32_t kShaderFmtAstc4x4 = 101u;
constexpr uint32_t kShaderFmtAstc6x6 = 102u;

struct TileDecodeEncodePC {
    int32_t  tile_origin_px_x;
    int32_t  tile_origin_px_y;
    uint32_t tile_blocks_x;
    uint32_t tile_blocks_y;
    uint32_t dst_block_offset_x;
    uint32_t dst_block_offset_y;
    uint32_t dst_row_stride_blocks;
    uint32_t mip_level;
    uint32_t mip_width;
    uint32_t mip_height;
    uint32_t first_channel;
    uint32_t channel_count;
    uint32_t color_space;
    uint32_t target_format;
    uint32_t use_bc7_hints;
    uint32_t hints_mip_byte_offset;
    uint32_t mip_blocks_x;
    uint32_t reserved;
};
static_assert(sizeof(TileDecodeEncodePC) == 72);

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

    if (!makeLayout(8, dsl_, pipe_layout_)) {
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
        if (makeLayout(10, dsl_coopmat_, pipe_layout_coopmat_)) {
            pipe_coopmat_ = createPipe(
                cyntc::shaders::getTileBcnCoopmatSpv(),
                "mainTileBcnCoopMat",
                pipe_layout_coopmat_,
                rt_->capabilities().coop_matrix_use_wave32_control);
        }
    }

    std::array<VkDescriptorPoolSize, 2> pool_sizes{{
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 256},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 256 * 9},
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
    if (desc_pool_) vk.vkDestroyDescriptorPool(dev, desc_pool_, nullptr);
    if (pipe_layout_) vk.vkDestroyPipelineLayout(dev, pipe_layout_, nullptr);
    if (pipe_layout_coopmat_) vk.vkDestroyPipelineLayout(dev, pipe_layout_coopmat_, nullptr);
    if (dsl_) vk.vkDestroyDescriptorSetLayout(dev, dsl_, nullptr);
    if (dsl_coopmat_) vk.vkDestroyDescriptorSetLayout(dev, dsl_coopmat_, nullptr);

    pipe_fp16_ = pipe_dp4a_ = pipe_coopmat_ = pipe_astc6x6_fp16_ = pipe_astc6x6_dp4a_ = VK_NULL_HANDLE;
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
    if (!is_astc_6x6 && requested == ModeABackend::CoopMat && pipe_coopmat_) return ModeABackend::CoopMat;
    if (requested == ModeABackend::Dp4a && pipe_dp4a_) return ModeABackend::Dp4a;
    if (requested == ModeABackend::Fp16) return ModeABackend::Fp16;
    if (!is_astc_6x6 && pipe_coopmat_) return ModeABackend::CoopMat;
    if (pipe_dp4a_) return ModeABackend::Dp4a;
    return ModeABackend::Fp16;
}

VkDescriptorSet TileDecompressor::allocateAndUpdateSet(const GpuAsset& asset, VkBuffer out_blocks_ssbo, bool for_coopmat) const {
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

    if (use_cm) {
        VkDescriptorBufferInfo infos[10] = {
            {asset.asset_info_ubo.buffer, 0, VK_WHOLE_SIZE},
            {asset.mip_grids_ssbo.buffer, 0, VK_WHOLE_SIZE},
            {asset.mlp_headers_ssbo.buffer, 0, VK_WHOLE_SIZE},
            {asset.fp16_layers_ssbo.buffer, 0, VK_WHOLE_SIZE},
            {asset.latent_ssbo.buffer, 0, VK_WHOLE_SIZE},
            {asset.channel_norms_ssbo.buffer, 0, VK_WHOLE_SIZE},
            {asset.bc7_hints_ssbo.buffer, 0, VK_WHOLE_SIZE},
            {out_blocks_ssbo, 0, VK_WHOLE_SIZE},
            {asset.fp16_weights_ssbo.buffer, 0, VK_WHOLE_SIZE},
            {asset.fp16_biases_ssbo.buffer, 0, VK_WHOLE_SIZE},
        };
        VkWriteDescriptorSet writes[10]{};
        for (uint32_t i = 0; i < 10; ++i) {
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = ds;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = (i == 0) ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &infos[i];
        }
        vk.vkUpdateDescriptorSets(dev, 10, writes, 0, nullptr);
    } else {
        VkDescriptorBufferInfo infos[8] = {
            {asset.asset_info_ubo.buffer, 0, VK_WHOLE_SIZE},
            {asset.mip_grids_ssbo.buffer, 0, VK_WHOLE_SIZE},
            {asset.mlp_headers_ssbo.buffer, 0, VK_WHOLE_SIZE},
            {asset.mlp_payload_ssbo.buffer, 0, VK_WHOLE_SIZE},
            {asset.latent_ssbo.buffer, 0, VK_WHOLE_SIZE},
            {asset.channel_norms_ssbo.buffer, 0, VK_WHOLE_SIZE},
            {asset.bc7_hints_ssbo.buffer, 0, VK_WHOLE_SIZE},
            {out_blocks_ssbo, 0, VK_WHOLE_SIZE},
        };
        VkWriteDescriptorSet writes[8]{};
        for (uint32_t i = 0; i < 8; ++i) {
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = ds;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = (i == 0) ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &infos[i];
        }
        vk.vkUpdateDescriptorSets(dev, 8, writes, 0, nullptr);
    }
    return ds;
}

void TileDecompressor::freeSet(VkDescriptorSet set) const {
    if (rt_ && set != VK_NULL_HANDLE) {
        rt_->vk().vkFreeDescriptorSets(rt_->device(), desc_pool_, 1, &set);
    }
}

void TileDecompressor::cmdDecompressTileToBlocks(
    VkCommandBuffer cmd,
    VkDescriptorSet set,
    const GpuAsset& asset,
    const TileDecompressParams& params) const {
    const auto& vk = rt_->vk();
    const uint32_t ti = std::min<uint32_t>(params.texture_index, static_cast<uint32_t>(asset.textures.size()) - 1u);
    const auto& td = asset.textures[ti];
    const uint32_t mip = std::min<uint32_t>(params.mip_level, asset.num_mips - 1u);
    const uint32_t mip_w = std::max(1u, asset.width >> mip);
    const uint32_t mip_h = std::max(1u, asset.height >> mip);

    const bool is_astc_6x6 = (params.arm_format_override == ArmFormat::ASTC_6x6);
    const bool is_astc_4x4 = (params.arm_format_override == ArmFormat::ASTC_4x4);

    uint32_t shader_fmt = 0;
    uint32_t use_hints = 0u;
    uint32_t hints_off = 0u;
    uint32_t mip_bx = (mip_w + 3u) / 4u;

    if (is_astc_6x6) {
        shader_fmt = kShaderFmtAstc6x6;
        mip_bx = (mip_w + 5u) / 6u;
    } else if (is_astc_4x4) {
        shader_fmt = kShaderFmtAstc4x4;
    } else {
        const DesktopFormat fmt = (params.format_override != DesktopFormat::None)
            ? params.format_override
            : static_cast<DesktopFormat>(td.desktop_format);
        shader_fmt = static_cast<uint32_t>(fmt);
        if (params.use_bc7_hints && fmt == DesktopFormat::BC7 && asset.has_bc7_hints) {
            if (const auto* he = asset.bc7_hints_table.find(static_cast<uint16_t>(ti), static_cast<uint16_t>(mip))) {
                use_hints = 1u;
                hints_off = he->byte_offset;
            }
        }
    }

    TileDecodeEncodePC pc{};
    pc.tile_origin_px_x = params.tile_origin_px_x;
    pc.tile_origin_px_y = params.tile_origin_px_y;
    pc.tile_blocks_x = params.tile_blocks_x;
    pc.tile_blocks_y = params.tile_blocks_y;
    pc.dst_block_offset_x = params.dst_block_offset_x;
    pc.dst_block_offset_y = params.dst_block_offset_y;
    pc.dst_row_stride_blocks = (params.dst_row_stride_blocks > 0) ? params.dst_row_stride_blocks : params.tile_blocks_x;
    pc.mip_level = mip;
    pc.mip_width = mip_w;
    pc.mip_height = mip_h;
    pc.first_channel = td.first_channel;
    pc.channel_count = td.channel_count;
    pc.color_space = td.color_space;
    pc.target_format = shader_fmt;
    pc.use_bc7_hints = use_hints;
    pc.hints_mip_byte_offset = hints_off;
    pc.mip_blocks_x = mip_bx;

    const ModeABackend b = resolveBackend(params.backend, is_astc_6x6);

    if (is_astc_6x6) {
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
        // 1 subgroup (32 threads) = 1 full 4x4 block (M=16)
        vk.vkCmdDispatch(cmd, params.tile_blocks_x, params.tile_blocks_y, 1u);
        return;
    }

    VkPipeline pipe = (b == ModeABackend::Dp4a && pipe_dp4a_) ? pipe_dp4a_ : pipe_fp16_;
    vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vk.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0, 1, &set, 0, nullptr);
    vk.vkCmdPushConstants(cmd, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vk.vkCmdDispatch(cmd, (params.tile_blocks_x + 1u) / 2u, (params.tile_blocks_y + 1u) / 2u, 1u);
}

bool TileDecompressor::decompressFullTextureToImage(
    const GpuAsset& asset,
    const FullDecompressOptions& options,
    VkQueue async_compute_queue,
    VkCommandPool cmd_pool,
    GpuCompressedImage& out_image,
    double* out_gpu_time_ms,
    std::string* out_error) const {
    if (!rt_ || asset.textures.empty()) {
        if (out_error) *out_error = "Invalid runtime or asset";
        return false;
    }

    const uint32_t ti = std::min<uint32_t>(options.texture_index, static_cast<uint32_t>(asset.textures.size()) - 1u);
    const auto& td = asset.textures[ti];
    const bool is_arm = (options.arm_format_override != ArmFormat::None);
    const bool is_astc_6x6 = (options.arm_format_override == ArmFormat::ASTC_6x6);
    const uint32_t blk_dim = is_astc_6x6 ? 6u : 4u;

    const ColorSpace cs = options.force_unorm_view ? ColorSpace::Linear : static_cast<ColorSpace>(td.color_space);
    VkFormat vk_fmt = VK_FORMAT_UNDEFINED;
    uint32_t blk_bytes = 0;
    DesktopFormat dfmt = DesktopFormat::None;
    if (is_arm) {
        vk_fmt = toVkFormat(options.arm_format_override, cs);
        blk_bytes = blockByteSize(options.arm_format_override);
    } else {
        dfmt = (options.format_override != DesktopFormat::None)
            ? options.format_override
            : static_cast<DesktopFormat>(td.desktop_format);
        vk_fmt = toVkFormat(dfmt, cs);
        blk_bytes = blockByteSize(dfmt);
    }
    if (vk_fmt == VK_FORMAT_UNDEFINED || blk_bytes == 0) {
        if (out_error) *out_error = "Unsupported format for Mode C decompression";
        return false;
    }

    const uint32_t first_mip = std::min<uint32_t>(options.first_mip, asset.num_mips - 1u);
    const uint32_t avail_mips = asset.num_mips - first_mip;
    const uint32_t num_mips = (options.mip_count == 0) ? avail_mips : std::min(options.mip_count, avail_mips);

    const uint32_t base_w = std::max(1u, asset.width >> first_mip);
    const uint32_t base_h = std::max(1u, asset.height >> first_mip);

    if (!rt_->createCompressedImage(
            base_w, base_h, num_mips, vk_fmt,
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
            out_image)) {
        if (out_error) *out_error = "Failed to allocate native compressed VkImage";
        return false;
    }

    const uint32_t max_bx = (base_w + blk_dim - 1u) / blk_dim;
    const uint32_t max_by = (base_h + blk_dim - 1u) / blk_dim;
    const VkDeviceSize scratch_bytes = static_cast<VkDeviceSize>(max_bx) * max_by * blk_bytes;

    GpuBuffer block_scratch{};
    if (!rt_->createBuffer(
            scratch_bytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            block_scratch)) {
        rt_->destroyCompressedImage(out_image);
        if (out_error) *out_error = "Failed to allocate block scratch buffer";
        return false;
    }

    const ModeABackend resolved = resolveBackend(options.backend, is_astc_6x6);
    const bool use_cm = (resolved == ModeABackend::CoopMat);
    VkDescriptorSet ds = allocateAndUpdateSet(asset, block_scratch.buffer, use_cm);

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

    VkImageMemoryBarrier to_dst{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    to_dst.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    to_dst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    to_dst.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    to_dst.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    to_dst.image = out_image.image;
    to_dst.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, num_mips, 0, 1};
    to_dst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    vk.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                            0, 0, nullptr, 0, nullptr, 1, &to_dst);

    for (uint32_t m = 0; m < num_mips; ++m) {
        const uint32_t src_mip = first_mip + m;
        const uint32_t mw = std::max(1u, base_w >> m);
        const uint32_t mh = std::max(1u, base_h >> m);
        const uint32_t bx = (mw + blk_dim - 1u) / blk_dim;
        const uint32_t by = (mh + blk_dim - 1u) / blk_dim;

        TileDecompressParams tp{};
        tp.texture_index = ti;
        tp.mip_level = src_mip;
        tp.tile_blocks_x = bx;
        tp.tile_blocks_y = by;
        tp.dst_row_stride_blocks = bx;
        tp.format_override = dfmt;
        tp.arm_format_override = options.arm_format_override;
        tp.backend = resolved;
        tp.use_bc7_hints = options.use_bc7_hints;
        cmdDecompressTileToBlocks(cmd, ds, asset, tp);

        VkBufferMemoryBarrier bmb{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
        bmb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        bmb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        bmb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bmb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bmb.buffer = block_scratch.buffer;
        bmb.offset = 0;
        bmb.size = static_cast<VkDeviceSize>(bx) * by * blk_bytes;
        vk.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                0, 0, nullptr, 1, &bmb, 0, nullptr);

        VkBufferImageCopy region{};
        region.bufferOffset = 0;
        region.bufferRowLength = bx * blk_dim;
        region.bufferImageHeight = by * blk_dim;
        region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0, 1};
        region.imageExtent = {mw, mh, 1};
        vk.vkCmdCopyBufferToImage(cmd, block_scratch.buffer, out_image.image,
                                  VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

        if (m + 1u < num_mips) {
            VkBufferMemoryBarrier reuse{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
            reuse.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            reuse.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            reuse.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            reuse.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            reuse.buffer = block_scratch.buffer;
            reuse.offset = 0;
            reuse.size = bmb.size;
            vk.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                    0, 0, nullptr, 1, &reuse, 0, nullptr);
        }
    }

    VkImageMemoryBarrier to_read{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    to_read.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    to_read.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    to_read.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    to_read.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    to_read.image = out_image.image;
    to_read.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, num_mips, 0, 1};
    to_read.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    to_read.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vk.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                            0, 0, nullptr, 0, nullptr, 1, &to_read);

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
    rt_->destroyBuffer(block_scratch);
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
    if (!rt_ || asset.textures.empty()) {
        if (out_error) *out_error = "Invalid runtime or asset";
        return false;
    }

    const bool is_arm = (params.arm_format_override != ArmFormat::None);
    const bool is_astc_6x6 = (params.arm_format_override == ArmFormat::ASTC_6x6);
    const uint32_t blk_bytes = is_arm
        ? blockByteSize(params.arm_format_override)
        : blockByteSize(params.format_override != DesktopFormat::None
            ? params.format_override
            : static_cast<DesktopFormat>(asset.textures[params.texture_index].desktop_format));

    const VkDeviceSize total_bytes =
        static_cast<VkDeviceSize>(params.tile_blocks_x) * params.tile_blocks_y * blk_bytes;

    GpuBuffer out_buf{};
    const auto host_flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    if (!rt_->createBuffer(total_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_flags, out_buf)) {
        if (out_error) *out_error = "Failed to allocate host-visible block buffer";
        return false;
    }

    const ModeABackend resolved = resolveBackend(params.backend, is_astc_6x6);
    const bool use_cm = (resolved == ModeABackend::CoopMat);
    VkDescriptorSet ds = allocateAndUpdateSet(asset, out_buf.buffer, use_cm);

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

    TileDecompressParams tp = params;
    tp.backend = resolved;
    cmdDecompressTileToBlocks(cmd, ds, asset, tp);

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

    out_blocks.resize(static_cast<size_t>(total_bytes));
    void* mapped = nullptr;
    vk.vkMapMemory(dev, out_buf.memory, 0, total_bytes, 0, &mapped);
    std::memcpy(out_blocks.data(), mapped, static_cast<size_t>(total_bytes));
    vk.vkUnmapMemory(dev, out_buf.memory);

    vk.vkFreeCommandBuffers(dev, cmd_pool, 1, &cmd);
    freeSet(ds);
    rt_->destroyBuffer(out_buf);
    return true;
}

} // namespace cyntc::runtime
