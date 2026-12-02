#include <cyntc/runtime/mode_a.hpp>

#include "mode_a_fp16_spv.hpp"
#include "mode_a_dp4a_spv.hpp"
#include "mode_a_coopvec_spv.hpp"

#include <array>
#include <vector>

namespace cyntc::runtime {

namespace {

struct ModeAPushConstants {
    uint32_t out_width;
    uint32_t out_height;
    uint32_t mip_level;
    uint32_t output_stride_floats;
    uint32_t use_optimal_layout;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};
static_assert(sizeof(ModeAPushConstants) == 32);

} // namespace

ModeAPipeline::~ModeAPipeline() {
    shutdown();
}

bool ModeAPipeline::init(const VulkanRuntime& runtime, std::string* out_error) {
    shutdown();
    if (!runtime.isInitialized()) {
        if (out_error) *out_error = "VulkanRuntime is not initialized";
        return false;
    }
    rt_ = &runtime;
    const auto& vk = rt_->vk();
    VkDevice dev = rt_->device();

    auto makeLayout = [&](uint32_t num_bindings, VkDescriptorSetLayout& out_dsl, VkPipelineLayout& out_pl) -> bool {
        std::vector<VkDescriptorSetLayoutBinding> bindings(num_bindings);
        bindings[0].binding = 0;
        bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        bindings[0].descriptorCount = 1;
        bindings[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        for (uint32_t i = 1; i < num_bindings; ++i) {
            bindings[i].binding = i;
            bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[i].descriptorCount = 1;
            bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dslci.bindingCount = num_bindings;
        dslci.pBindings = bindings.data();
        if (vk.vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &out_dsl) != VK_SUCCESS) return false;

        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ModeAPushConstants)};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &out_dsl;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
        return vk.vkCreatePipelineLayout(dev, &plci, nullptr, &out_pl) == VK_SUCCESS;
    };

    // CyNNL inline FP16/DP4a Mode A uses 10 bindings (0..9)
    if (!makeLayout(10, dsl_, pipe_layout_)) {
        if (out_error) *out_error = "Failed to create ModeA layout";
        shutdown();
        return false;
    }

    auto createPipe = [&](std::span<const uint32_t> spv, const char* entry, VkPipelineLayout pl) -> VkPipeline {
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = spv.size_bytes();
        smci.pCode = spv.data();
        VkShaderModule sm = VK_NULL_HANDLE;
        if (vk.vkCreateShaderModule(dev, &smci, nullptr, &sm) != VK_SUCCESS) return VK_NULL_HANDLE;
        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = sm;
        cpci.stage.pName = entry;
        cpci.layout = pl;
        VkPipeline pipe = VK_NULL_HANDLE;
        vk.vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe);
        vk.vkDestroyShaderModule(dev, sm, nullptr);
        return pipe;
    };

    pipe_fp16_ = createPipe(cyntc::shaders::getModeAFp16Spv(), "mainModeAFp16", pipe_layout_);
    if (pipe_fp16_ == VK_NULL_HANDLE) {
        if (out_error) *out_error = "Failed to create ModeA FP16 compute pipeline";
        shutdown();
        return false;
    }

    if (rt_->capabilities().supports_dp4a) {
        pipe_dp4a_ = createPipe(cyntc::shaders::getModeADp4aSpv(), "mainModeADp4a", pipe_layout_);
    }

    if (rt_->capabilities().supports_coop_vector) {
        // CyNNL CoopVec Mode A uses 8 bindings (0..7)
        if (makeLayout(8, dsl_coopvec_, pipe_layout_coopvec_)) {
            pipe_coopvec_ = createPipe(cyntc::shaders::getModeACoopvecSpv(), "mainModeACoopVec", pipe_layout_coopvec_);
        }
    }

    std::array<VkDescriptorPoolSize, 2> pool_sizes{{
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 128},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 128 * 10},
    }};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    dpci.maxSets = 128;
    dpci.poolSizeCount = static_cast<uint32_t>(pool_sizes.size());
    dpci.pPoolSizes = pool_sizes.data();
    if (vk.vkCreateDescriptorPool(dev, &dpci, nullptr, &desc_pool_) != VK_SUCCESS) {
        if (out_error) *out_error = "Failed to create ModeA descriptor pool";
        shutdown();
        return false;
    }

    return true;
}

void ModeAPipeline::shutdown() {
    if (!rt_ || !rt_->isInitialized()) {
        rt_ = nullptr;
        return;
    }
    const auto& vk = rt_->vk();
    VkDevice dev = rt_->device();
    if (pipe_fp16_) vk.vkDestroyPipeline(dev, pipe_fp16_, nullptr);
    if (pipe_dp4a_) vk.vkDestroyPipeline(dev, pipe_dp4a_, nullptr);
    if (pipe_coopvec_) vk.vkDestroyPipeline(dev, pipe_coopvec_, nullptr);
    if (desc_pool_) vk.vkDestroyDescriptorPool(dev, desc_pool_, nullptr);
    if (pipe_layout_) vk.vkDestroyPipelineLayout(dev, pipe_layout_, nullptr);
    if (pipe_layout_coopvec_) vk.vkDestroyPipelineLayout(dev, pipe_layout_coopvec_, nullptr);
    if (dsl_) vk.vkDestroyDescriptorSetLayout(dev, dsl_, nullptr);
    if (dsl_coopvec_) vk.vkDestroyDescriptorSetLayout(dev, dsl_coopvec_, nullptr);

    pipe_fp16_ = VK_NULL_HANDLE;
    pipe_dp4a_ = VK_NULL_HANDLE;
    pipe_coopvec_ = VK_NULL_HANDLE;
    desc_pool_ = VK_NULL_HANDLE;
    pipe_layout_ = VK_NULL_HANDLE;
    pipe_layout_coopvec_ = VK_NULL_HANDLE;
    dsl_ = VK_NULL_HANDLE;
    dsl_coopvec_ = VK_NULL_HANDLE;
    rt_ = nullptr;
}

bool ModeAPipeline::supportsBackend(ModeABackend backend) const noexcept {
    if (backend == ModeABackend::CoopVec) return pipe_coopvec_ != VK_NULL_HANDLE;
    if (backend == ModeABackend::Dp4a)    return pipe_dp4a_ != VK_NULL_HANDLE;
    if (backend == ModeABackend::Fp16)    return pipe_fp16_ != VK_NULL_HANDLE;
    return pipe_fp16_ != VK_NULL_HANDLE || pipe_dp4a_ != VK_NULL_HANDLE || pipe_coopvec_ != VK_NULL_HANDLE;
}

ModeABackend ModeAPipeline::resolveBackend(ModeABackend requested) const noexcept {
    if (requested == ModeABackend::CoopVec && pipe_coopvec_) return ModeABackend::CoopVec;
    if (requested == ModeABackend::Dp4a && pipe_dp4a_)       return ModeABackend::Dp4a;
    if (requested == ModeABackend::Fp16)                     return ModeABackend::Fp16;
    if (pipe_coopvec_) return ModeABackend::CoopVec;
    if (pipe_dp4a_)    return ModeABackend::Dp4a;
    return ModeABackend::Fp16;
}

VkDescriptorSet ModeAPipeline::allocateAndUpdateSet(const GpuAsset& asset, VkBuffer output_ssbo, bool for_coopvec) const {
    const auto& vk = rt_->vk();
    VkDevice dev = rt_->device();

    const bool use_cv = for_coopvec && (dsl_coopvec_ != VK_NULL_HANDLE);
    VkDescriptorSetLayout layout = use_cv ? dsl_coopvec_ : dsl_;

    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = desc_pool_;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &layout;
    VkDescriptorSet ds = VK_NULL_HANDLE;
    if (vk.vkAllocateDescriptorSets(dev, &dsai, &ds) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }

    if (use_cv) {
        VkBuffer weight_buf = (asset.coopvec_optimal_layout && asset.coopvec_opt_weights_ssbo.buffer != VK_NULL_HANDLE)
            ? asset.coopvec_opt_weights_ssbo.buffer
            : asset.fp16_weights_ssbo.buffer;
        VkDescriptorBufferInfo infos[8] = {
            {asset.asset_info_ubo.buffer, 0, VK_WHOLE_SIZE},
            {asset.mip_grids_ssbo.buffer, 0, VK_WHOLE_SIZE},
            {asset.coop_layers_ssbo.buffer, 0, VK_WHOLE_SIZE},
            {weight_buf, 0, VK_WHOLE_SIZE},
            {asset.latent_ssbo.buffer, 0, VK_WHOLE_SIZE},
            {asset.channel_norms_ssbo.buffer, 0, VK_WHOLE_SIZE},
            {output_ssbo, 0, VK_WHOLE_SIZE},
            {asset.fp16_biases_ssbo.buffer, 0, VK_WHOLE_SIZE},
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
    } else {
        VkDescriptorBufferInfo infos[10] = {
            {asset.asset_info_ubo.buffer, 0, VK_WHOLE_SIZE},
            {asset.mip_grids_ssbo.buffer, 0, VK_WHOLE_SIZE},
            {asset.cynnl_layers_ssbo.buffer, 0, VK_WHOLE_SIZE},
            {asset.cynnl_fp16_params_ssbo.buffer, 0, VK_WHOLE_SIZE},
            {asset.latent_ssbo.buffer, 0, VK_WHOLE_SIZE},
            {asset.channel_norms_ssbo.buffer, 0, VK_WHOLE_SIZE},
            {output_ssbo, 0, VK_WHOLE_SIZE},
            {asset.cynnl_int8_weights_ssbo.buffer, 0, VK_WHOLE_SIZE},
            {asset.cynnl_int8_scales_ssbo.buffer, 0, VK_WHOLE_SIZE},
            {asset.cynnl_float_params_ssbo.buffer, 0, VK_WHOLE_SIZE},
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
    }
    return ds;
}

void ModeAPipeline::freeSet(VkDescriptorSet set) const {
    if (rt_ && set != VK_NULL_HANDLE) {
        rt_->vk().vkFreeDescriptorSets(rt_->device(), desc_pool_, 1, &set);
    }
}

void ModeAPipeline::cmdDispatch(
    VkCommandBuffer cmd,
    VkDescriptorSet set,
    const ModeADispatchParams& params) const {
    const auto& vk = rt_->vk();
    const ModeABackend b = resolveBackend(params.backend);
    VkPipeline pipe = pipe_fp16_;
    VkPipelineLayout pl = pipe_layout_;
    uint32_t use_opt = 0u;
    if (b == ModeABackend::CoopVec && pipe_coopvec_) {
        pipe = pipe_coopvec_;
        pl = pipe_layout_coopvec_;
        use_opt = (params.use_optimal_layout && rt_->capabilities().supports_coop_vec_optimal_layout) ? 1u : 0u;
    } else if (b == ModeABackend::Dp4a && pipe_dp4a_) {
        pipe = pipe_dp4a_;
    }

    ModeAPushConstants pc{};
    pc.out_width = params.out_width;
    pc.out_height = params.out_height;
    pc.mip_level = params.mip_level;
    pc.output_stride_floats = params.output_stride_floats;
    pc.use_optimal_layout = use_opt;

    vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vk.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &set, 0, nullptr);
    vk.vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vk.vkCmdDispatch(cmd, (params.out_width + 7u) / 8u, (params.out_height + 7u) / 8u, 1u);
}

} // namespace cyntc::runtime
