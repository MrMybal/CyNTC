#pragma once

#include <cyntc/runtime/runtime.hpp>

#include <cstdint>
#include <memory>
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

// Manages Mode A compute pipelines (FP16, DP4a, and VK_NV_cooperative_vector).
// Output values are denormalized and, for HDR_Log textures, converted back to linear HDR
// (logToHdr), like Modes B/C and the CPU reference decoder.
class ModeAPipeline {
public:
    ModeAPipeline();
    ~ModeAPipeline();

    ModeAPipeline(const ModeAPipeline&) = delete;
    ModeAPipeline& operator=(const ModeAPipeline&) = delete;

    bool init(const VulkanRuntime& runtime, std::string* out_error = nullptr);
    void shutdown();

    bool supportsBackend(ModeABackend backend) const noexcept;
    ModeABackend resolveBackend(ModeABackend requested) const noexcept;
    // Backend cmdDispatch() will use for `set`, honouring the layout `set` was allocated with:
    //  - CoopVec set: Auto/CoopVec -> CoopVec; Fp16/Dp4a -> error (layout mismatch).
    //  - FP16/DP4a set: Auto/Dp4a -> Dp4a if enabled else Fp16 (never CoopVec); Fp16 -> Fp16;
    //    CoopVec -> error when CoopVec is available and the set was allocated with for_coopvec=false,
    //    else the same fallback as Auto.
    // Returns false (out_error) on mismatch or when `set` was not allocated by this pipeline.
    bool resolveBackendForSet(VkDescriptorSet set, ModeABackend requested, ModeABackend& out_backend,
                              std::string* out_error = nullptr) const;

    // Allocate & bind a descriptor set for FP16/DP4a (or CoopVec when for_coopvec=true and the device
    // and asset support it; otherwise the FP16/DP4a layout is used). The set remembers its layout.
    VkDescriptorSet allocateAndUpdateSet(const GpuAsset& asset, VkBuffer output_ssbo, bool for_coopvec = false,
                                         std::string* out_error = nullptr) const;
    bool isCoopVecSet(VkDescriptorSet set) const noexcept;
    void freeSet(VkDescriptorSet set) const;

    // Records the dispatch. Returns false (and records nothing) when the backend does not match the
    // set layout (see resolveBackendForSet) or the dispatch exceeds device limits.
    bool cmdDispatch(
        VkCommandBuffer cmd,
        VkDescriptorSet set,
        const ModeADispatchParams& params,
        std::string* out_error = nullptr) const;

private:
    struct State;
    const VulkanRuntime* rt_ = nullptr;
    VkDescriptorSetLayout dsl_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout dsl_coopvec_ = VK_NULL_HANDLE;
    VkPipelineLayout pipe_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout pipe_layout_coopvec_ = VK_NULL_HANDLE;
    VkDescriptorPool desc_pool_ = VK_NULL_HANDLE;
    VkPipeline pipe_fp16_ = VK_NULL_HANDLE;
    VkPipeline pipe_dp4a_ = VK_NULL_HANDLE;
    VkPipeline pipe_coopvec_ = VK_NULL_HANDLE;
    std::unique_ptr<State> st_;
};

} // namespace cyntc::runtime
