#pragma once

#include <cyntc/runtime/runtime.hpp>

#include <cstdint>
#include <string>

namespace cyntc::runtime {

enum class ModeABackend : uint8_t {
    Auto    = 0, // CoopVec (Mode A) / CoopMat (Mode B/C) if supported, else DP4a, else FP16
    Fp16    = 1, // Universal FP16/FP32 compute backend
    Dp4a    = 2, // VK_KHR_shader_integer_dot_product INT8 backend
    CoopVec = 3, // VK_NV_cooperative_vector (Mode A per-pixel Tensor Cores)
    CoopMat = 4, // VK_KHR_cooperative_matrix (Modes B/C 16x16x16 block Tensor Cores / WMMA / DPAS)
};

struct ModeADispatchParams {
    uint32_t out_width = 0;
    uint32_t out_height = 0;
    uint32_t mip_level = 0;
    uint32_t output_stride_floats = 0;
    ModeABackend backend = ModeABackend::Auto;
    bool use_optimal_layout = true; // Use VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_INFERENCING_OPTIMAL_NV when available
};

// Manages Mode A compute pipelines (FP16, DP4a, and VK_NV_cooperative_vector)
class ModeAPipeline {
public:
    ModeAPipeline() = default;
    ~ModeAPipeline();

    ModeAPipeline(const ModeAPipeline&) = delete;
    ModeAPipeline& operator=(const ModeAPipeline&) = delete;

    bool init(const VulkanRuntime& runtime, std::string* out_error = nullptr);
    void shutdown();

    bool supportsBackend(ModeABackend backend) const noexcept;
    ModeABackend resolveBackend(ModeABackend requested) const noexcept;

    // Allocate & bind descriptor set for FP16/DP4a (or CoopVec when for_coopvec=true)
    VkDescriptorSet allocateAndUpdateSet(const GpuAsset& asset, VkBuffer output_ssbo, bool for_coopvec = false) const;
    void freeSet(VkDescriptorSet set) const;

    void cmdDispatch(
        VkCommandBuffer cmd,
        VkDescriptorSet set,
        const ModeADispatchParams& params) const;

private:
    const VulkanRuntime* rt_ = nullptr;
    VkDescriptorSetLayout dsl_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl_coopvec_ = VK_NULL_HANDLE;
    VkPipelineLayout pipe_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout pipe_layout_coopvec_ = VK_NULL_HANDLE;
    VkDescriptorPool desc_pool_ = VK_NULL_HANDLE;
    VkPipeline pipe_fp16_ = VK_NULL_HANDLE;
    VkPipeline pipe_dp4a_ = VK_NULL_HANDLE;
    VkPipeline pipe_coopvec_ = VK_NULL_HANDLE;
};

} // namespace cyntc::runtime
