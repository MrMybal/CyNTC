#include <cyntc/runtime/mode_a.hpp>

#include "runtime_internal.hpp"


#include <array>
#include <span>
#include <unordered_map>
#include <vector>

namespace cyntc::runtime {

namespace {

using detail::fail;
using detail::vkFailMessage;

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

const char* backendName(ModeABackend b) noexcept {
    switch (b) {
        case ModeABackend::Auto: return "Auto";
        case ModeABackend::Fp16: return "Fp16";
        case ModeABackend::Dp4a: return "Dp4a";
        case ModeABackend::CoopVec: return "CoopVec";
        case ModeABackend::CoopMat: return "CoopMat";
    }
    return "?";
}

} // namespace

struct ModeAPipeline::State {
    struct SetInfo {
        bool coopvec = false;        // allocated with the CoopVec layout
        bool optimal_weights = false;// binding 3 holds InferencingOptimal weights (else RowMajor FP16)
        bool coopvec_requested = false; // for_coopvec=true but downgraded (device/asset cannot run CoopVec)
    };
    // Layout kind of every live descriptor set allocated here.
    std::unordered_map<VkDescriptorSet, SetInfo> sets;
};

ModeAPipeline::ModeAPipeline() = default;

ModeAPipeline::~ModeAPipeline() {
    shutdown();
}

bool ModeAPipeline::init(const VulkanRuntime& runtime, std::string* out_error) {
    shutdown();
    if (!runtime.isInitialized()) {
        return fail(out_error, "VulkanRuntime is not initialized");
    }
    if (!runtime.capabilities().supports_fp16) {
        return fail(out_error, "Mode A requires shaderFloat16 + shaderInt16 enabled on the VkDevice");
    }
    rt_ = &runtime;
    st_ = std::make_unique<State>();
    const auto& vk = rt_->vk();
    VkDevice dev = rt_->device();
    std::string err;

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
        VkDescriptorSetLayoutCreateInfo dslci{};
        dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dslci.bindingCount = num_bindings;
        dslci.pBindings = bindings.data();
        if (const VkResult r = vk.vkCreateDescriptorSetLayout(dev, &dslci, rt_->allocationCallbacks(), &out_dsl); r != VK_SUCCESS) {
            out_dsl = VK_NULL_HANDLE;
            err = vkFailMessage("vkCreateDescriptorSetLayout", r);
            return false;
        }

        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ModeAPushConstants)};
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

    // CyNNL inline FP16/DP4a Mode A uses 10 bindings (0..9)
    if (!makeLayout(10, dsl_, pipe_layout_)) {
        shutdown();
        return fail(out_error, "Failed to create ModeA layout: " + err);
    }

    // SPIR-V from RuntimeCreateInfo::shader_source, else the embedded copy (shader_source.hpp).
    auto createPipe = [&](const char* program, const char* entry, VkPipelineLayout pl) -> VkPipeline {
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
        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = sm;
        cpci.stage.pName = entry;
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

    pipe_fp16_ = createPipe("mode_a_fp16", "mainModeAFp16", pipe_layout_);
    if (pipe_fp16_ == VK_NULL_HANDLE) {
        shutdown();
        return fail(out_error, "Failed to create ModeA FP16 compute pipeline: " + err);
    }

    // Optional backends: only when the feature is enabled on the device; a creation failure just
    // leaves the backend unavailable (Auto falls back).
    if (rt_->capabilities().supports_dp4a) {
        pipe_dp4a_ = createPipe("mode_a_dp4a", "mainModeADp4a", pipe_layout_);
    }

    if (rt_->capabilities().supports_coop_vector) {
        // CyNNL CoopVec Mode A uses 8 bindings (0..7)
        if (makeLayout(8, dsl_coopvec_, pipe_layout_coopvec_)) {
            pipe_coopvec_ = createPipe("mode_a_coopvec", "mainModeACoopVec", pipe_layout_coopvec_);
        }
    }

    std::array<VkDescriptorPoolSize, 2> pool_sizes{{
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 128},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 128 * 10},
    }};
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    dpci.maxSets = 128;
    dpci.poolSizeCount = static_cast<uint32_t>(pool_sizes.size());
    dpci.pPoolSizes = pool_sizes.data();
    if (const VkResult r = vk.vkCreateDescriptorPool(dev, &dpci, rt_->allocationCallbacks(), &desc_pool_); r != VK_SUCCESS) {
        desc_pool_ = VK_NULL_HANDLE;
        shutdown();
        return fail(out_error, vkFailMessage("vkCreateDescriptorPool (ModeA)", r));
    }

    return true;
}

void ModeAPipeline::shutdown() {
    st_.reset();
    if (!rt_ || !rt_->isInitialized()) {
        rt_ = nullptr;
        return;
    }
    const auto& vk = rt_->vk();
    VkDevice dev = rt_->device();
    if (pipe_fp16_) vk.vkDestroyPipeline(dev, pipe_fp16_, rt_->allocationCallbacks());
    if (pipe_dp4a_) vk.vkDestroyPipeline(dev, pipe_dp4a_, rt_->allocationCallbacks());
    if (pipe_coopvec_) vk.vkDestroyPipeline(dev, pipe_coopvec_, rt_->allocationCallbacks());
    if (desc_pool_) vk.vkDestroyDescriptorPool(dev, desc_pool_, rt_->allocationCallbacks());
    if (pipe_layout_) vk.vkDestroyPipelineLayout(dev, pipe_layout_, rt_->allocationCallbacks());
    if (pipe_layout_coopvec_) vk.vkDestroyPipelineLayout(dev, pipe_layout_coopvec_, rt_->allocationCallbacks());
    if (dsl_) vk.vkDestroyDescriptorSetLayout(dev, dsl_, rt_->allocationCallbacks());
    if (dsl_coopvec_) vk.vkDestroyDescriptorSetLayout(dev, dsl_coopvec_, rt_->allocationCallbacks());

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
    if (backend == ModeABackend::CoopMat) return false;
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

bool ModeAPipeline::isCoopVecSet(VkDescriptorSet set) const noexcept {
    if (!st_) return false;
    const auto it = st_->sets.find(set);
    return it != st_->sets.end() && it->second.coopvec;
}

bool ModeAPipeline::resolveBackendForSet(VkDescriptorSet set, ModeABackend requested, ModeABackend& out_backend,
                                         std::string* out_error) const {
    if (!rt_ || !st_) return fail(out_error, "ModeAPipeline not initialized");
    const auto it = st_->sets.find(set);
    if (it == st_->sets.end()) {
        return fail(out_error, "Descriptor set was not allocated by this ModeAPipeline (or was freed)");
    }
    if (it->second.coopvec) {
        // CoopVec layout: only the CoopVec pipeline can consume it.
        if (requested == ModeABackend::Auto || requested == ModeABackend::CoopVec) {
            out_backend = ModeABackend::CoopVec;
            return true;
        }
        return fail(out_error, std::string("Backend ") + backendName(requested) +
                                   " cannot use a descriptor set allocated with for_coopvec=true");
    }
    // FP16/DP4a layout.
    switch (requested) {
        case ModeABackend::CoopVec:
            // Explicit CoopVec on a set that cannot run it: fall back like resolveBackend() when CoopVec is
            // unavailable anyway (or the set was downgraded at allocation); otherwise it is a caller bug.
            if (pipe_coopvec_ != VK_NULL_HANDLE && !it->second.coopvec_requested) {
                return fail(out_error, "Backend CoopVec requested with an FP16/DP4a descriptor set "
                                       "(allocate it with for_coopvec=true)");
            }
            out_backend = pipe_dp4a_ ? ModeABackend::Dp4a : ModeABackend::Fp16;
            return true;
        case ModeABackend::CoopMat:
            return fail(out_error, "Backend CoopMat is a Mode B/C backend (TileDecompressor)");
        case ModeABackend::Fp16:
            out_backend = ModeABackend::Fp16;
            return true;
        case ModeABackend::Dp4a:
        case ModeABackend::Auto:
            out_backend = pipe_dp4a_ ? ModeABackend::Dp4a : ModeABackend::Fp16;
            return true;
    }
    return fail(out_error, "Unknown Mode A backend");
}

VkDescriptorSet ModeAPipeline::allocateAndUpdateSet(const GpuAsset& asset, VkBuffer output_ssbo, bool for_coopvec,
                                                    std::string* out_error) const {
    if (!rt_ || !st_ || desc_pool_ == VK_NULL_HANDLE) {
        fail(out_error, "ModeAPipeline not initialized");
        return VK_NULL_HANDLE;
    }
    if (output_ssbo == VK_NULL_HANDLE || asset.asset_info_ubo.buffer == VK_NULL_HANDLE ||
        asset.latent_ssbo.buffer == VK_NULL_HANDLE) {
        fail(out_error, "allocateAndUpdateSet: asset not uploaded or null output buffer");
        return VK_NULL_HANDLE;
    }
    const auto& vk = rt_->vk();
    VkDevice dev = rt_->device();

    // The CoopVec shader only covers hidden widths 16/32/64: other assets keep the FP16/DP4a layout.
    const bool use_cv = for_coopvec && (dsl_coopvec_ != VK_NULL_HANDLE) && (pipe_coopvec_ != VK_NULL_HANDLE) &&
                        asset.coopvec_compatible;
    const bool optimal = use_cv && asset.coopvec_optimal_layout &&
                         asset.coopvec_opt_weights_ssbo.buffer != VK_NULL_HANDLE;
    VkDescriptorSetLayout layout = use_cv ? dsl_coopvec_ : dsl_;

    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = desc_pool_;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &layout;
    VkDescriptorSet ds = VK_NULL_HANDLE;
    if (const VkResult r = vk.vkAllocateDescriptorSets(dev, &dsai, &ds); r != VK_SUCCESS) {
        fail(out_error, vkFailMessage("vkAllocateDescriptorSets (ModeA)", r));
        return VK_NULL_HANDLE;
    }

    if (use_cv) {
        VkBuffer weight_buf = optimal ? asset.coopvec_opt_weights_ssbo.buffer : asset.fp16_weights_ssbo.buffer;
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
    st_->sets[ds] = State::SetInfo{use_cv, optimal, for_coopvec && !use_cv};
    return ds;
}

void ModeAPipeline::freeSet(VkDescriptorSet set) const {
    if (rt_ && set != VK_NULL_HANDLE && desc_pool_ != VK_NULL_HANDLE) {
        if (st_) st_->sets.erase(set);
        (void)rt_->vk().vkFreeDescriptorSets(rt_->device(), desc_pool_, 1, &set); // always VK_SUCCESS per spec
    }
}

bool ModeAPipeline::cmdDispatch(
    VkCommandBuffer cmd,
    VkDescriptorSet set,
    const ModeADispatchParams& params,
    std::string* out_error) const {
    if (!rt_ || cmd == VK_NULL_HANDLE) return fail(out_error, "ModeAPipeline not initialized or null command buffer");
    ModeABackend b = ModeABackend::Fp16;
    if (!resolveBackendForSet(set, params.backend, b, out_error)) return false;

    const uint32_t gx = (params.out_width + 7u) / 8u;
    const uint32_t gy = (params.out_height + 7u) / 8u;
    const auto& lim = rt_->cynnlContext().limits();
    if (params.out_width == 0u || params.out_height == 0u || params.output_stride_floats == 0u) {
        return fail(out_error, "Mode A dispatch: zero output size or stride");
    }
    if (gx > lim.maxComputeWorkGroupCount[0] || gy > lim.maxComputeWorkGroupCount[1]) {
        return fail(out_error, "Mode A dispatch exceeds maxComputeWorkGroupCount");
    }

    const auto& vk = rt_->vk();
    VkPipeline pipe = pipe_fp16_;
    VkPipelineLayout pl = pipe_layout_;
    uint32_t use_opt = 0u;
    if (b == ModeABackend::CoopVec) {
        // The weight layout is a property of the bound buffer: never let the push constant disagree.
        const bool set_optimal = st_->sets.at(set).optimal_weights;
        if (set_optimal && !params.use_optimal_layout) {
            return fail(out_error, "use_optimal_layout=false with a set bound to InferencingOptimal weights "
                                   "(allocate the set from an asset view with coopvec_optimal_layout=false)");
        }
        pipe = pipe_coopvec_;
        pl = pipe_layout_coopvec_;
        use_opt = set_optimal ? 1u : 0u;
    } else if (b == ModeABackend::Dp4a) {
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
    vk.vkCmdDispatch(cmd, gx, gy, 1u);
    return true;
}

} // namespace cyntc::runtime
