#include <cyntc/runtime/tile_decompressor.hpp>

#include "runtime_internal.hpp"


#include <algorithm>
#include <array>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace cyntc::runtime {

namespace {

using detail::fail;
using detail::vkFailMessage;

constexpr uint32_t kShaderFmtAstc4x4 = 101u;
constexpr uint32_t kShaderFmtAstc6x6 = 102u;
constexpr uint32_t kShaderFmtSkip = 0xFFu; // output not encoded by this dispatch (other block-size group)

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

uint32_t ceilDiv(uint32_t a, uint32_t b) noexcept {
    return (a + b - 1u) / b;
}

DesktopFormat resolveDesktopFormat(const GpuAsset& asset, const TileOutputTarget& ot) noexcept {
    if (ot.format_override != DesktopFormat::None) return ot.format_override;
    if (ot.texture_index >= asset.textures.size()) return DesktopFormat::None;
    return static_cast<DesktopFormat>(asset.textures[ot.texture_index].desktop_format);
}

// Validates everything the multi-output dispatch reads from the asset / params.
bool validateOutputs(const GpuAsset& asset, const std::vector<TileOutputTarget>& outputs, std::string* err) {
    if (asset.asset_info_ubo.buffer == VK_NULL_HANDLE || asset.textures.empty() || asset.num_mips == 0u) {
        return fail(err, "GpuAsset is not uploaded");
    }
    if (outputs.empty() || outputs.size() > kMaxFusedOutputs) {
        return fail(err, "1..4 outputs are required per fused dispatch");
    }
    for (size_t i = 0; i < outputs.size(); ++i) {
        const auto& ot = outputs[i];
        if (ot.texture_index >= asset.textures.size()) {
            return fail(err, "Output " + std::to_string(i) + ": texture_index out of range");
        }
        if (tileOutputBlockBytes(asset, ot) == 0u) {
            return fail(err, "Output " + std::to_string(i) + ": unsupported / invalid target format");
        }
        const auto& tex = asset.textures[ot.texture_index];
        const bool astc = (ot.arm_format_override != ArmFormat::None);
        if (static_cast<ColorSpace>(tex.color_space) == ColorSpace::HDR_Log &&
            !(astc ? keepsHdr(ot.arm_format_override) : keepsHdr(resolveDesktopFormat(asset, ot)))) {
            return fail(err, "Output " + std::to_string(i) + ": the texture is HDR_Log, but " +
                             std::string(astc ? toString(ot.arm_format_override) : toString(resolveDesktopFormat(asset, ot))) +
                             " keeps values in [0, 1] only (format_override = DesktopFormat::BC6H keeps them all)");
        }
        if (ot.dst_block_offset_x > 0xFFFFu || ot.dst_block_offset_y > 0xFFFFu) {
            return fail(err, "Output " + std::to_string(i) + ": dst block offset exceeds 65535");
        }
    }
    return true;
}

} // namespace

uint32_t tileOutputBlockDim(const TileOutputTarget& ot) noexcept {
    return (ot.arm_format_override == ArmFormat::ASTC_6x6) ? 6u : 4u;
}

uint32_t tileOutputBlockBytes(const GpuAsset& asset, const TileOutputTarget& ot) noexcept {
    if (ot.arm_format_override != ArmFormat::None) {
        return blockByteSize(ot.arm_format_override);
    }
    return blockByteSize(resolveDesktopFormat(asset, ot));
}

struct TileDecompressor::State {
    struct SetInfo {
        bool coopmat = false;
        bool coopmat_requested = false; // for_coopmat=true but CoopMat layout unavailable
    };
    std::unordered_map<VkDescriptorSet, SetInfo> sets;
    detail::SubmitCache submit;
    detail::TimestampPool timestamps;
    std::array<GpuBuffer, kMaxFusedOutputs> readback{}; // host-visible block readback, grow-on-demand
};

struct TileDecompressor::GroupDispatch {
    bool astc6x6 = false;
    uint32_t blocks_x = 0;
    uint32_t blocks_y = 0;
    uint32_t mip = 0;
    uint32_t native_w = 0;
    uint32_t native_h = 0;
    uint32_t target_w = 0;
    uint32_t target_h = 0;
    // Resolved by prepareGroup()
    VkPipeline pipe = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    uint32_t groups_x = 0;
    uint32_t groups_y = 0;
};

TileDecompressor::TileDecompressor() = default;

TileDecompressor::~TileDecompressor() {
    shutdown();
}

bool TileDecompressor::init(const VulkanRuntime& runtime, std::string* out_error) {
    shutdown();
    if (!runtime.isInitialized()) {
        return fail(out_error, "VulkanRuntime not initialized");
    }
    if (!runtime.capabilities().supports_fp16) {
        return fail(out_error, "TileDecompressor requires shaderFloat16 + shaderInt16 enabled on the VkDevice");
    }
    rt_ = &runtime;
    st_ = std::make_unique<State>();
    const auto& vk = rt_->vk();
    VkDevice dev = rt_->device();
    std::string err;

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
        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = count;
        dslci.pBindings = bindings.data();
        if (const VkResult r = vk.vkCreateDescriptorSetLayout(dev, &dslci, rt_->allocationCallbacks(), &out_dsl); r != VK_SUCCESS) {
            out_dsl = VK_NULL_HANDLE;
            err = vkFailMessage("vkCreateDescriptorSetLayout", r);
            return false;
        }

        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(TileDecodeEncodePC)};
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &out_dsl;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
        if (const VkResult r = vk.vkCreatePipelineLayout(dev, &plci, rt_->allocationCallbacks(), &out_pl); r != VK_SUCCESS) {
            out_pl = VK_NULL_HANDLE;
            err = vkFailMessage("vkCreatePipelineLayout", r);
            return false;
        }
        return true;
    };

    // FP16/DP4a multi-output uses 14 bindings (0..13)
    if (!makeLayout(14, dsl_, pipe_layout_)) {
        shutdown();
        return fail(out_error, "Failed to create TileDecompressor layout: " + err);
    }

    // SPIR-V from RuntimeCreateInfo::shader_source, else the embedded copy (shader_source.hpp).
    auto createPipe = [&](const char* program, const char* entry, VkPipelineLayout pl, bool require_wave32 = false) -> VkPipeline {
        const std::span<const uint32_t> spv = rt_->programSpirv(program);
        if (spv.empty()) {
            err = std::string("no SPIR-V for program '") + program +
                  "' (not in RuntimeCreateInfo::shader_source and not embedded: CYNTC_EMBED_SPIRV=OFF)";
            return VK_NULL_HANDLE;
        }
        VkShaderModuleCreateInfo smci{};
        smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smci.codeSize = spv.size_bytes();
        smci.pCode = spv.data();
        VkShaderModule sm = VK_NULL_HANDLE;
        if (const VkResult r = vk.vkCreateShaderModule(dev, &smci, rt_->allocationCallbacks(), &sm); r != VK_SUCCESS) {
            err = vkFailMessage("vkCreateShaderModule", r);
            return VK_NULL_HANDLE;
        }
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rss{};
        rss.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
        rss.requiredSubgroupSize = 32u;
        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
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
        const VkResult r = vk.vkCreateComputePipelines(dev, rt_->pipelineCache(), 1, &cpci, rt_->allocationCallbacks(), &pipe);
        vk.vkDestroyShaderModule(dev, sm, rt_->allocationCallbacks());
        if (r != VK_SUCCESS) {
            err = vkFailMessage("vkCreateComputePipelines", r);
            if (pipe != VK_NULL_HANDLE) vk.vkDestroyPipeline(dev, pipe, rt_->allocationCallbacks());
            return VK_NULL_HANDLE;
        }
        return pipe;
    };

    pipe_fp16_ = createPipe("tile_bcn_fp16", "mainTileBcnFp16", pipe_layout_);
    pipe_astc6x6_fp16_ = createPipe("tile_astc6x6_fp16", "mainTileAstc6x6Fp16", pipe_layout_);
    if (pipe_fp16_ == VK_NULL_HANDLE || pipe_astc6x6_fp16_ == VK_NULL_HANDLE) {
        shutdown();
        return fail(out_error, "Failed to create TileDecompressor FP16 pipelines: " + err);
    }

    // Optional accelerated backends: created only when enabled on the device; a failure leaves the
    // backend unavailable (Auto falls back).
    if (rt_->capabilities().supports_dp4a) {
        pipe_dp4a_ = createPipe("tile_bcn_dp4a", "mainTileBcnDp4a", pipe_layout_);
        pipe_astc6x6_dp4a_ = createPipe("tile_astc6x6_dp4a", "mainTileAstc6x6Dp4a", pipe_layout_);
    }

    if (rt_->capabilities().supports_coop_matrix) {
        // CoopMat multi-output uses 12 bindings (0..11)
        if (makeLayout(12, dsl_coopmat_, pipe_layout_coopmat_)) {
            const bool req_w32 = rt_->capabilities().coop_matrix_use_wave32_control;
            pipe_coopmat_ = createPipe(
                "tile_bcn_coopmat",
                "mainTileBcnCoopMat",
                pipe_layout_coopmat_,
                req_w32);
            pipe_astc6x6_coopmat_ = createPipe(
                "tile_astc6x6_coopmat",
                "mainTileAstc6x6CoopMat",
                pipe_layout_coopmat_,
                req_w32);
        }
    }

    std::array<VkDescriptorPoolSize, 2> pool_sizes{{
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 256},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 256 * 13},
    }};
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    dpci.maxSets = 256;
    dpci.poolSizeCount = static_cast<uint32_t>(pool_sizes.size());
    dpci.pPoolSizes = pool_sizes.data();
    if (const VkResult r = vk.vkCreateDescriptorPool(dev, &dpci, rt_->allocationCallbacks(), &desc_pool_); r != VK_SUCCESS) {
        desc_pool_ = VK_NULL_HANDLE;
        shutdown();
        return fail(out_error, vkFailMessage("vkCreateDescriptorPool (TileDecompressor)", r));
    }

    return true;
}

void TileDecompressor::shutdown() {
    if (!rt_ || !rt_->isInitialized()) {
        st_.reset();
        rt_ = nullptr;
        return;
    }
    if (st_) {
        st_->submit.reset(); // waits for this decompressor's submissions
        st_->timestamps.destroy(*rt_);
        for (auto& b : st_->readback) rt_->destroyBuffer(b);
        st_.reset();
    }
    const auto& vk = rt_->vk();
    VkDevice dev = rt_->device();
    if (pipe_fp16_) vk.vkDestroyPipeline(dev, pipe_fp16_, rt_->allocationCallbacks());
    if (pipe_dp4a_) vk.vkDestroyPipeline(dev, pipe_dp4a_, rt_->allocationCallbacks());
    if (pipe_coopmat_) vk.vkDestroyPipeline(dev, pipe_coopmat_, rt_->allocationCallbacks());
    if (pipe_astc6x6_fp16_) vk.vkDestroyPipeline(dev, pipe_astc6x6_fp16_, rt_->allocationCallbacks());
    if (pipe_astc6x6_dp4a_) vk.vkDestroyPipeline(dev, pipe_astc6x6_dp4a_, rt_->allocationCallbacks());
    if (pipe_astc6x6_coopmat_) vk.vkDestroyPipeline(dev, pipe_astc6x6_coopmat_, rt_->allocationCallbacks());
    if (desc_pool_) vk.vkDestroyDescriptorPool(dev, desc_pool_, rt_->allocationCallbacks());
    if (pipe_layout_) vk.vkDestroyPipelineLayout(dev, pipe_layout_, rt_->allocationCallbacks());
    if (pipe_layout_coopmat_) vk.vkDestroyPipelineLayout(dev, pipe_layout_coopmat_, rt_->allocationCallbacks());
    if (dsl_) vk.vkDestroyDescriptorSetLayout(dev, dsl_, rt_->allocationCallbacks());
    if (dsl_coopmat_) vk.vkDestroyDescriptorSetLayout(dev, dsl_coopmat_, rt_->allocationCallbacks());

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
    const bool has_dp = is_astc_6x6 ? (pipe_astc6x6_dp4a_ != VK_NULL_HANDLE) : (pipe_dp4a_ != VK_NULL_HANDLE);
    if (requested == ModeABackend::CoopMat && has_cm) return ModeABackend::CoopMat;
    if (requested == ModeABackend::Dp4a && has_dp) return ModeABackend::Dp4a;
    if (requested == ModeABackend::Fp16) return ModeABackend::Fp16;
    if (requested == ModeABackend::Dp4a) return ModeABackend::Fp16;
    if (has_cm) return ModeABackend::CoopMat;
    if (has_dp) return ModeABackend::Dp4a;
    return ModeABackend::Fp16;
}

bool TileDecompressor::useCoopMatFor(ModeABackend requested, bool has_4x4, bool has_6x6) const noexcept {
    // A CoopMat set must be usable by every block-size group of the request.
    if (dsl_coopmat_ == VK_NULL_HANDLE) return false;
    if (has_4x4 && resolveBackend(requested, false) != ModeABackend::CoopMat) return false;
    if (has_6x6 && resolveBackend(requested, true) != ModeABackend::CoopMat) return false;
    return has_4x4 || has_6x6;
}

bool TileDecompressor::isCoopMatSet(VkDescriptorSet set) const noexcept {
    if (!st_) return false;
    const auto it = st_->sets.find(set);
    return it != st_->sets.end() && it->second.coopmat;
}

VkDescriptorSet TileDecompressor::allocateAndUpdateMultiSet(
    const GpuAsset& asset,
    std::span<const VkBuffer> out_blocks_ssbos,
    bool for_coopmat,
    std::string* out_error) const {
    if (!rt_ || !st_ || desc_pool_ == VK_NULL_HANDLE) {
        fail(out_error, "TileDecompressor not initialized");
        return VK_NULL_HANDLE;
    }
    if (out_blocks_ssbos.empty() || out_blocks_ssbos.size() > kMaxFusedOutputs ||
        out_blocks_ssbos[0] == VK_NULL_HANDLE) {
        fail(out_error, "allocateAndUpdateMultiSet: 1..4 output buffers required (first one non-null)");
        return VK_NULL_HANDLE;
    }
    if (asset.asset_info_ubo.buffer == VK_NULL_HANDLE || asset.latent_ssbo.buffer == VK_NULL_HANDLE) {
        fail(out_error, "allocateAndUpdateMultiSet: asset not uploaded");
        return VK_NULL_HANDLE;
    }

    const auto& vk = rt_->vk();
    VkDevice dev = rt_->device();

    const bool use_cm = for_coopmat && (dsl_coopmat_ != VK_NULL_HANDLE) &&
                        (pipe_coopmat_ != VK_NULL_HANDLE || pipe_astc6x6_coopmat_ != VK_NULL_HANDLE);
    VkDescriptorSetLayout layout = use_cm ? dsl_coopmat_ : dsl_;

    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = desc_pool_;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &layout;
    VkDescriptorSet ds = VK_NULL_HANDLE;
    if (const VkResult r = vk.vkAllocateDescriptorSets(dev, &dsai, &ds); r != VK_SUCCESS) {
        fail(out_error, vkFailMessage("vkAllocateDescriptorSets (TileDecompressor)", r));
        return VK_NULL_HANDLE;
    }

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
    st_->sets[ds] = State::SetInfo{use_cm, for_coopmat && !use_cm};
    return ds;
}

VkDescriptorSet TileDecompressor::allocateAndUpdateSet(const GpuAsset& asset, VkBuffer out_blocks_ssbo, bool for_coopmat,
                                                       std::string* out_error) const {
    const VkBuffer bufs[1] = {out_blocks_ssbo};
    return allocateAndUpdateMultiSet(asset, bufs, for_coopmat, out_error);
}

void TileDecompressor::freeSet(VkDescriptorSet set) const {
    if (rt_ && set != VK_NULL_HANDLE && desc_pool_ != VK_NULL_HANDLE) {
        if (st_) st_->sets.erase(set);
        (void)rt_->vk().vkFreeDescriptorSets(rt_->device(), desc_pool_, 1, &set); // always VK_SUCCESS per spec
    }
}

bool TileDecompressor::prepareGroup(VkDescriptorSet set, ModeABackend requested, GroupDispatch& g,
                                    std::string* out_error) const {
    if (!st_) return fail(out_error, "TileDecompressor not initialized");
    const auto it = st_->sets.find(set);
    if (it == st_->sets.end()) {
        return fail(out_error, "Descriptor set was not allocated by this TileDecompressor (or was freed)");
    }
    const VkPipeline cm = g.astc6x6 ? pipe_astc6x6_coopmat_ : pipe_coopmat_;
    const VkPipeline dp = g.astc6x6 ? pipe_astc6x6_dp4a_ : pipe_dp4a_;
    const VkPipeline fp = g.astc6x6 ? pipe_astc6x6_fp16_ : pipe_fp16_;

    bool use_cm = false;
    if (it->second.coopmat) {
        if (requested != ModeABackend::Auto && requested != ModeABackend::CoopMat) {
            return fail(out_error, "Fp16/Dp4a backend requested with a CoopMat descriptor set (allocate it with for_coopmat=false)");
        }
        if (cm == VK_NULL_HANDLE) {
            return fail(out_error, std::string("CoopMat pipeline unavailable for ") +
                                       (g.astc6x6 ? "ASTC 6x6" : "4x4-block") + " outputs; use a for_coopmat=false set");
        }
        use_cm = true;
    } else if (requested == ModeABackend::CoopMat && cm != VK_NULL_HANDLE && !it->second.coopmat_requested) {
        return fail(out_error, "Backend CoopMat requested with an FP16/DP4a descriptor set (allocate it with for_coopmat=true)");
    }

    if (use_cm) {
        g.pipe = cm;
        g.layout = pipe_layout_coopmat_;
        if (g.astc6x6) {
            // 1 workgroup (Wave32) = 2x2 ASTC 6x6 blocks
            g.groups_x = ceilDiv(g.blocks_x, 2u);
            g.groups_y = ceilDiv(g.blocks_y, 2u);
        } else {
            // 1 subgroup (Wave32) = 2 horizontal 4x4 blocks
            g.groups_x = ceilDiv(g.blocks_x, 2u);
            g.groups_y = g.blocks_y;
        }
    } else {
        g.pipe = (requested == ModeABackend::Fp16 || dp == VK_NULL_HANDLE) ? fp : dp;
        g.layout = pipe_layout_;
        if (g.astc6x6) {
            g.groups_x = g.blocks_x;
            g.groups_y = g.blocks_y;
        } else {
            g.groups_x = ceilDiv(g.blocks_x, 2u);
            g.groups_y = ceilDiv(g.blocks_y, 2u);
        }
    }
    const auto& lim = rt_->cynnlContext().limits();
    if (g.groups_x == 0u || g.groups_y == 0u ||
        g.groups_x > lim.maxComputeWorkGroupCount[0] || g.groups_y > lim.maxComputeWorkGroupCount[1]) {
        return fail(out_error, "Tile dispatch is empty or exceeds maxComputeWorkGroupCount");
    }
    return true;
}

void TileDecompressor::recordGroup(VkCommandBuffer cmd, VkDescriptorSet set, const GpuAsset& asset,
                                   const TileMultiOutputParams& params, const GroupDispatch& g) const {
    const auto& vk = rt_->vk();
    const bool is_scaled = (g.target_w != g.native_w) || (g.target_h != g.native_h);
    const uint32_t out_count = static_cast<uint32_t>(params.outputs.size());

    TileDecodeEncodePC pc{};
    pc.tile_origin_px_x = params.tile_origin_px_x;
    pc.tile_origin_px_y = params.tile_origin_px_y;
    pc.tile_blocks_x = g.blocks_x;
    pc.tile_blocks_y = g.blocks_y;
    pc.mip_level = g.mip;
    pc.target_width = g.target_w;
    pc.target_height = g.target_h;
    pc.mip_blocks_x = g.astc6x6 ? ceilDiv(g.native_w, 6u) : ceilDiv(g.native_w, 4u);
    pc.output_count = out_count;

    for (uint32_t i = 0; i < out_count; ++i) {
        const auto& ot = params.outputs[i];
        const uint32_t ti = ot.texture_index; // validated
        const auto& td = asset.textures[ti];

        uint32_t shader_fmt = 0u;
        uint32_t hints_info = 0u;
        const bool out6x6 = (tileOutputBlockDim(ot) == 6u);
        if (out6x6 != g.astc6x6) {
            shader_fmt = kShaderFmtSkip; // encoded by the other block-size group's dispatch
        } else if (ot.arm_format_override == ArmFormat::ASTC_6x6) {
            shader_fmt = kShaderFmtAstc6x6;
        } else if (ot.arm_format_override == ArmFormat::ASTC_4x4) {
            shader_fmt = kShaderFmtAstc4x4;
        } else {
            const DesktopFormat fmt = resolveDesktopFormat(asset, ot);
            shader_fmt = static_cast<uint32_t>(fmt);
            // Automatically disable BCH7 hints whenever target resolution differs from native mip resolution!
            if (!is_scaled && ot.use_bc7_hints && fmt == DesktopFormat::BC7 && asset.has_bc7_hints) {
                if (const auto* he = asset.bc7_hints_table.find(static_cast<uint16_t>(ti), static_cast<uint16_t>(g.mip))) {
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
        od.dst_row_stride_blocks = (ot.dst_row_stride_blocks > 0u) ? ot.dst_row_stride_blocks : g.blocks_x;
    }

    vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g.pipe);
    vk.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g.layout, 0, 1, &set, 0, nullptr);
    vk.vkCmdPushConstants(cmd, g.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vk.vkCmdDispatch(cmd, g.groups_x, g.groups_y, 1u);
}

bool TileDecompressor::cmdDecompressTileMultiOutput(
    VkCommandBuffer cmd,
    VkDescriptorSet set,
    const GpuAsset& asset,
    const TileMultiOutputParams& params,
    std::string* out_error) const {
    if (!rt_ || !st_ || cmd == VK_NULL_HANDLE) return fail(out_error, "TileDecompressor not initialized or null command buffer");
    if (!validateOutputs(asset, params.outputs, out_error)) return false;
    if (params.mip_level >= asset.num_mips) return fail(out_error, "mip_level out of range");
    if (params.tile_blocks_x == 0u || params.tile_blocks_y == 0u ||
        params.tile_blocks_x > 0xFFFFu || params.tile_blocks_y > 0xFFFFu) {
        return fail(out_error, "tile_blocks_x/y must be in [1, 65535]");
    }

    const uint32_t mip = params.mip_level;
    const uint32_t native_w = std::max(1u, asset.width >> mip);
    const uint32_t native_h = std::max(1u, asset.height >> mip);
    const uint32_t target_w = (params.output_width > 0u) ? params.output_width : native_w;
    const uint32_t target_h = (params.output_height > 0u) ? params.output_height : native_h;

    // Pixel footprint defined by outputs[0]'s block size; each block-size group covers it.
    const uint32_t dim0 = tileOutputBlockDim(params.outputs[0]);
    const uint32_t foot_w = params.tile_blocks_x * dim0;
    const uint32_t foot_h = params.tile_blocks_y * dim0;

    GroupDispatch groups[2];
    bool present[2] = {false, false};
    for (const auto& ot : params.outputs) present[tileOutputBlockDim(ot) == 6u ? 1 : 0] = true;
    for (int gi = 0; gi < 2; ++gi) {
        if (!present[gi]) continue;
        auto& g = groups[gi];
        g.astc6x6 = (gi == 1);
        const uint32_t d = g.astc6x6 ? 6u : 4u;
        g.blocks_x = (d == dim0) ? params.tile_blocks_x : ceilDiv(foot_w, d);
        g.blocks_y = (d == dim0) ? params.tile_blocks_y : ceilDiv(foot_h, d);
        g.mip = mip;
        g.native_w = native_w;
        g.native_h = native_h;
        g.target_w = target_w;
        g.target_h = target_h;
        if (!prepareGroup(set, params.backend, g, out_error)) return false; // nothing recorded yet
    }
    for (int gi = 0; gi < 2; ++gi) {
        if (present[gi]) recordGroup(cmd, set, asset, params, groups[gi]);
    }
    return true;
}

bool TileDecompressor::cmdDecompressTileToBlocks(
    VkCommandBuffer cmd,
    VkDescriptorSet set,
    const GpuAsset& asset,
    const TileDecompressParams& params,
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

    return cmdDecompressTileMultiOutput(cmd, set, asset, mp, out_error);
}

bool TileDecompressor::prepareFullPack(
    const GpuAsset& asset,
    const FullMultiDecompressOptions& options,
    FullDecodeJob& out_job,
    std::string* out_error) const {
    if (out_job.set != VK_NULL_HANDLE || !out_job.images.empty()) {
        return fail(out_error, "prepareFullPack: the job is in use (releaseJob it first)");
    }
    out_job = {};
    if (!rt_ || !st_) return fail(out_error, "TileDecompressor not initialized");
    if (asset.textures.empty() || asset.num_mips == 0u) return fail(out_error, "Invalid or empty GpuAsset");

    std::vector<TileOutputTarget> targets = options.outputs;
    if (targets.empty()) {
        const uint32_t n = std::min<uint32_t>(static_cast<uint32_t>(asset.textures.size()), kMaxFusedOutputs);
        targets.resize(n);
        for (uint32_t i = 0; i < n; ++i) {
            targets[i].texture_index = i;
            targets[i].use_bc7_hints = options.use_bc7_hints;
        }
    }
    if (!validateOutputs(asset, targets, out_error)) return false;
    if (options.first_mip >= asset.num_mips) return fail(out_error, "first_mip out of range");
    const uint32_t out_count = static_cast<uint32_t>(targets.size());

    const uint32_t first_mip = options.first_mip;
    const uint32_t avail_mips = asset.num_mips - first_mip;
    const uint32_t req_mips = (options.mip_count == 0u) ? avail_mips : std::min(options.mip_count, avail_mips);

    const uint32_t native_base_w = std::max(1u, asset.width >> first_mip);
    const uint32_t native_base_h = std::max(1u, asset.height >> first_mip);
    const uint32_t base_w = (options.output_width > 0u) ? options.output_width : native_base_w;
    const uint32_t base_h = (options.output_height > 0u) ? options.output_height : native_base_h;
    uint32_t max_mips = 1u;
    for (uint32_t d = std::max(base_w, base_h); d > 1u; d >>= 1u) ++max_mips;
    const uint32_t num_mips = std::min(req_mips, max_mips);

    FullDecodeJob& job = out_job;
    job.options = options;
    job.options.outputs = targets;
    job.base_width = base_w;
    job.base_height = base_h;
    job.num_mips = num_mips;
    job.images.assign(out_count, GpuCompressedImage{});

    bool has4 = false, has6 = false;
    std::string err;
    for (uint32_t i = 0; i < out_count; ++i) {
        const auto& ot = targets[i];
        const auto& td = asset.textures[ot.texture_index];
        const ColorSpace cs = options.force_unorm_view ? ColorSpace::Linear : static_cast<ColorSpace>(td.color_space);
        const uint32_t dim = tileOutputBlockDim(ot);
        (dim == 6u ? has6 : has4) = true;
        const VkFormat vk_fmt = (ot.arm_format_override != ArmFormat::None)
            ? toVkFormat(ot.arm_format_override, cs)
            : toVkFormat(resolveDesktopFormat(asset, ot), cs);

        if (!rt_->createCompressedImage(
                base_w, base_h, num_mips, vk_fmt,
                VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                job.images[i], &err)) {
            releaseJob(job);
            return fail(out_error, "Mode C output " + std::to_string(i) + ": " + err);
        }
        // Block scratch of this job (mip 0 is the largest).
        const VkDeviceSize sb_bytes = static_cast<VkDeviceSize>(ceilDiv(base_w, dim)) * ceilDiv(base_h, dim) *
                                      tileOutputBlockBytes(asset, ot);
        if (!rt_->createSuballocatedBuffer(
                sb_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, job.scratch[i], &err)) {
            releaseJob(job);
            return fail(out_error, "Failed to allocate block scratch buffer: " + err);
        }
    }

    std::array<VkBuffer, kMaxFusedOutputs> handles{};
    for (uint32_t i = 0; i < out_count; ++i) handles[i] = job.scratch[i].buffer;
    const bool use_cm = useCoopMatFor(options.backend, has4, has6);
    job.set = allocateAndUpdateMultiSet(asset, std::span<const VkBuffer>(handles.data(), out_count), use_cm, &err);
    if (job.set == VK_NULL_HANDLE) {
        releaseJob(job);
        return fail(out_error, err);
    }
    // Resolve every dispatch now, so recordFullPack cannot fail half-way.
    for (uint32_t m = 0; m < num_mips; ++m) {
        for (int gi = 0; gi < 2; ++gi) {
            if (!(gi == 0 ? has4 : has6)) continue;
            GroupDispatch g{};
            g.astc6x6 = (gi == 1);
            const uint32_t d = g.astc6x6 ? 6u : 4u;
            g.blocks_x = ceilDiv(std::max(1u, base_w >> m), d);
            g.blocks_y = ceilDiv(std::max(1u, base_h >> m), d);
            if (!prepareGroup(job.set, options.backend, g, &err)) {
                releaseJob(job);
                return fail(out_error, err);
            }
        }
    }
    return true;
}

bool TileDecompressor::recordFullPack(
    VkCommandBuffer cmd,
    const GpuAsset& asset,
    const FullDecodeJob& job,
    std::string* out_error) const {
    if (!rt_ || !st_) return fail(out_error, "TileDecompressor not initialized");
    if (cmd == VK_NULL_HANDLE || job.set == VK_NULL_HANDLE || job.images.empty()) {
        return fail(out_error, "recordFullPack: needs a command buffer and a job made by prepareFullPack");
    }
    const auto& options = job.options;
    const auto& targets = options.outputs;
    const uint32_t out_count = static_cast<uint32_t>(targets.size());
    const uint32_t num_mips = job.num_mips;
    const uint32_t first_mip = options.first_mip;

    std::array<uint32_t, kMaxFusedOutputs> blk_dim{};
    bool has4 = false, has6 = false;
    for (uint32_t i = 0; i < out_count; ++i) {
        blk_dim[i] = tileOutputBlockDim(targets[i]);
        (blk_dim[i] == 6u ? has6 : has4) = true;
    }

    // Per mip: one dispatch per block-size group with exact per-group block counts.
    struct MipPlan {
        uint32_t mw, mh;
        GroupDispatch groups[2];
    };
    std::vector<MipPlan> plans(num_mips);
    TileMultiOutputParams mp{};
    mp.backend = options.backend;
    mp.outputs = targets;
    for (auto& ot : mp.outputs) {
        ot.dst_block_offset_x = 0;
        ot.dst_block_offset_y = 0;
        ot.use_bc7_hints = ot.use_bc7_hints && options.use_bc7_hints;
    }
    std::string err;
    for (uint32_t m = 0; m < num_mips; ++m) {
        auto& p = plans[m];
        p.mw = std::max(1u, job.base_width >> m);
        p.mh = std::max(1u, job.base_height >> m);
        const uint32_t src_mip = first_mip + m;
        for (int gi = 0; gi < 2; ++gi) {
            if (!(gi == 0 ? has4 : has6)) continue;
            auto& g = p.groups[gi];
            g.astc6x6 = (gi == 1);
            const uint32_t d = g.astc6x6 ? 6u : 4u;
            g.blocks_x = ceilDiv(p.mw, d);
            g.blocks_y = ceilDiv(p.mh, d);
            g.mip = src_mip;
            g.native_w = std::max(1u, asset.width >> src_mip);
            g.native_h = std::max(1u, asset.height >> src_mip);
            g.target_w = p.mw;
            g.target_h = p.mh;
            if (!prepareGroup(job.set, options.backend, g, &err)) {
                return fail(out_error, err);
            }
        }
    }

    const auto& vk = rt_->vk();
    // Any earlier write to the asset buffers (an upload recorded before) -> this decode.
    rt_->cynnlContext().barrierAllComputeTransfer(cmd);

    std::vector<VkImageMemoryBarrier> to_dst(out_count);
    for (uint32_t i = 0; i < out_count; ++i) {
        to_dst[i] = {};
        to_dst[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        to_dst[i].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        to_dst[i].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        to_dst[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_dst[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_dst[i].image = job.images[i].image;
        to_dst[i].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, num_mips, 0, 1};
        to_dst[i].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    }
    vk.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                            0, 0, nullptr, 0, nullptr, out_count, to_dst.data());

    std::vector<VkBufferMemoryBarrier> bmbs(out_count);
    for (uint32_t m = 0; m < num_mips; ++m) {
        const auto& p = plans[m];
        for (int gi = 0; gi < 2; ++gi) {
            if (!(gi == 0 ? has4 : has6)) continue;
            const auto& g = p.groups[gi];
            for (uint32_t i = 0; i < out_count; ++i) {
                if ((blk_dim[i] == 6u) == g.astc6x6) mp.outputs[i].dst_row_stride_blocks = g.blocks_x;
            }
            recordGroup(cmd, job.set, asset, mp, g);
        }

        for (uint32_t i = 0; i < out_count; ++i) {
            bmbs[i] = {};
            bmbs[i].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
            bmbs[i].srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            bmbs[i].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            bmbs[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bmbs[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            bmbs[i].buffer = job.scratch[i].buffer;
            bmbs[i].offset = 0;
            bmbs[i].size = VK_WHOLE_SIZE;
        }
        vk.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                0, 0, nullptr, out_count, bmbs.data(), 0, nullptr);

        for (uint32_t i = 0; i < out_count; ++i) {
            const uint32_t bx = ceilDiv(p.mw, blk_dim[i]);
            const uint32_t by = ceilDiv(p.mh, blk_dim[i]);
            VkBufferImageCopy region{};
            region.bufferOffset = 0;
            region.bufferRowLength = bx * blk_dim[i];
            region.bufferImageHeight = by * blk_dim[i];
            region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0, 1};
            region.imageExtent = {p.mw, p.mh, 1};
            vk.vkCmdCopyBufferToImage(cmd, job.scratch[i].buffer, job.images[i].image,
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

    // Images -> SHADER_READ_ONLY_OPTIMAL for any later shader stage on this queue.
    std::vector<VkImageMemoryBarrier> to_read(out_count);
    for (uint32_t i = 0; i < out_count; ++i) {
        to_read[i] = {};
        to_read[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        to_read[i].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        to_read[i].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        to_read[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_read[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        to_read[i].image = job.images[i].image;
        to_read[i].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, num_mips, 0, 1};
        to_read[i].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        to_read[i].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    }
    vk.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                            0, 0, nullptr, 0, nullptr, out_count, to_read.data());
    return true;
}

void TileDecompressor::releaseJob(FullDecodeJob& job) const {
    if (rt_) {
        if (job.set != VK_NULL_HANDLE) freeSet(job.set);
        for (auto& b : job.scratch) rt_->destroyBuffer(b);
        for (auto& img : job.images) rt_->destroyCompressedImage(img);
    }
    job = {};
}

bool TileDecompressor::decompressFullPackToImages(
    const GpuAsset& asset,
    const FullMultiDecompressOptions& options,
    VkQueue async_compute_queue,
    VkCommandPool cmd_pool,
    std::vector<GpuCompressedImage>& out_images,
    double* out_gpu_time_ms,
    std::string* out_error) const {
    out_images.clear();
    FullDecodeJob job;
    if (!prepareFullPack(asset, options, job, out_error)) return false;

    const bool timed = (out_gpu_time_ms != nullptr) && st_->timestamps.ensure(*rt_, 2u, nullptr);
    const auto& vk = rt_->vk();
    bool recorded = true;
    std::string err;
    auto record = [&](VkCommandBuffer cmd) {
        if (timed) {
            vk.vkCmdResetQueryPool(cmd, st_->timestamps.pool(), 0, 2);
            vk.vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, st_->timestamps.pool(), 0);
        }
        recorded = recordFullPack(cmd, asset, job, &err);
        if (timed) vk.vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, st_->timestamps.pool(), 1);
    };
    std::string submit_err;
    const bool submitted = st_->submit.submitAndWait(rt_->cynnlContext(), async_compute_queue, cmd_pool, record,
                                                     &submit_err, "Mode C decompress submit");
    if (!submitted || !recorded) {
        releaseJob(job); // the submission completed (or never ran)
        return fail(out_error, submitted ? err : submit_err);
    }
    out_images = std::move(job.images);
    job.images.clear();
    releaseJob(job);

    if (out_gpu_time_ms) {
        *out_gpu_time_ms = 0.0;
        uint64_t ts[2]{};
        if (timed && st_->timestamps.read(*rt_, 0, 2, ts, nullptr)) {
            *out_gpu_time_ms = static_cast<double>(ts[1] - ts[0]) *
                               static_cast<double>(rt_->capabilities().timestamp_period_ns) * 1e-6;
        }
    }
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
    if (!rt_ || !st_) return fail(out_error, "TileDecompressor not initialized");
    if (!validateOutputs(asset, params.outputs, out_error)) return false;
    if (params.tile_blocks_x == 0u || params.tile_blocks_y == 0u ||
        params.tile_blocks_x > 0xFFFFu || params.tile_blocks_y > 0xFFFFu) {
        return fail(out_error, "tile_blocks_x/y must be in [1, 65535]");
    }

    const uint32_t out_count = static_cast<uint32_t>(params.outputs.size());
    const uint32_t dim0 = tileOutputBlockDim(params.outputs[0]);
    const uint64_t foot_w = static_cast<uint64_t>(params.tile_blocks_x) * dim0;
    const uint64_t foot_h = static_cast<uint64_t>(params.tile_blocks_y) * dim0;

    std::array<VkBuffer, kMaxFusedOutputs> handles{};
    std::array<VkDeviceSize, kMaxFusedOutputs> byte_sizes{};
    bool has4 = false, has6 = false;
    std::string err;

    for (uint32_t i = 0; i < out_count; ++i) {
        const auto& ot = params.outputs[i];
        const uint32_t d = tileOutputBlockDim(ot);
        (d == 6u ? has6 : has4) = true;
        const uint64_t bx = (d == dim0) ? params.tile_blocks_x : (foot_w + d - 1u) / d;
        const uint64_t by = (d == dim0) ? params.tile_blocks_y : (foot_h + d - 1u) / d;
        const uint64_t stride = (ot.dst_row_stride_blocks > 0u) ? ot.dst_row_stride_blocks : bx;
        if (stride < bx) {
            return fail(out_error, "Output " + std::to_string(i) + ": dst_row_stride_blocks smaller than the block count");
        }
        const uint64_t blocks = (ot.dst_block_offset_y + by - 1u) * stride + ot.dst_block_offset_x + bx;
        byte_sizes[i] = static_cast<VkDeviceSize>(blocks * tileOutputBlockBytes(asset, ot));

        GpuBuffer& rb = st_->readback[i];
        if (rb.buffer == VK_NULL_HANDLE || rb.size < byte_sizes[i]) {
            rt_->destroyBuffer(rb);
            if (!rt_->createSuballocatedBuffer(
                    byte_sizes[i], VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, rb, &err, VK_MEMORY_PROPERTY_HOST_CACHED_BIT) ||
                rb.allocation.mapped == nullptr) {
                rt_->destroyBuffer(rb);
                return fail(out_error, "Failed to allocate host-visible block buffer: " + err);
            }
        }
        handles[i] = rb.buffer;
    }

    const bool use_cm = useCoopMatFor(params.backend, has4, has6);
    VkDescriptorSet ds = allocateAndUpdateMultiSet(asset, std::span<const VkBuffer>(handles.data(), out_count), use_cm, &err);
    if (ds == VK_NULL_HANDLE) return fail(out_error, err);

    const bool timed = (out_gpu_us != nullptr) && st_->timestamps.ensure(*rt_, 2u, nullptr);
    const auto& vk = rt_->vk();
    const auto& ctx = rt_->cynnlContext();

    // Validate + resolve before recording anything.
    std::string rec_err;
    bool rec_ok = true;
    auto record = [&](VkCommandBuffer cmd) {
        if (timed) {
            vk.vkCmdResetQueryPool(cmd, st_->timestamps.pool(), 0, 2);
            vk.vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, st_->timestamps.pool(), 0);
        }
        ctx.barrierAllComputeTransfer(cmd);
        // Deterministic content outside the written blocks (the readback buffers are reused).
        for (uint32_t i = 0; i < out_count; ++i) {
            vk.vkCmdFillBuffer(cmd, handles[i], 0, VK_WHOLE_SIZE, 0u);
        }
        ctx.barrierTransferToCompute(cmd);
        rec_ok = cmdDecompressTileMultiOutput(cmd, ds, asset, params, &rec_err);
        ctx.barrierToHost(cmd);
        if (timed) vk.vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, st_->timestamps.pool(), 1);
    };
    {
        // Dry validation (records nothing): avoids submitting a command buffer for invalid params.
        GroupDispatch probe{};
        probe.blocks_x = params.tile_blocks_x;
        probe.blocks_y = params.tile_blocks_y;
        if (params.mip_level >= asset.num_mips) {
            freeSet(ds);
            return fail(out_error, "mip_level out of range");
        }
        for (int gi = 0; gi < 2; ++gi) {
            if (!(gi == 0 ? has4 : has6)) continue;
            probe.astc6x6 = (gi == 1);
            if (!prepareGroup(ds, params.backend, probe, &err)) {
                freeSet(ds);
                return fail(out_error, err);
            }
        }
    }

    const bool submitted = st_->submit.submitAndWait(ctx, async_compute_queue, cmd_pool, record, &err,
                                                     "Tile decompress submit");
    freeSet(ds);
    if (!submitted) return fail(out_error, err);
    if (!rec_ok) return fail(out_error, rec_err);

    if (out_gpu_us) {
        *out_gpu_us = 0.0;
        uint64_t ts[2]{};
        if (timed && st_->timestamps.read(*rt_, 0, 2, ts, nullptr)) {
            *out_gpu_us = static_cast<double>(ts[1] - ts[0]) *
                          static_cast<double>(rt_->capabilities().timestamp_period_ns) * 1e-3;
        }
    }

    out_blocks_per_output.resize(out_count);
    for (uint32_t i = 0; i < out_count; ++i) {
        const GpuBuffer& rb = st_->readback[i];
        if (auto st = rt_->deviceAllocator().invalidate(rb.allocation, 0, byte_sizes[i]); !st.ok()) {
            return fail(out_error, detail::statusMessage("Invalidate readback", st));
        }
        out_blocks_per_output[i].resize(static_cast<size_t>(byte_sizes[i]));
        std::memcpy(out_blocks_per_output[i].data(), rb.allocation.mapped, static_cast<size_t>(byte_sizes[i]));
    }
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
