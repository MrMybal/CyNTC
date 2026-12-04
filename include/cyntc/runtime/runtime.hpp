#pragma once

#include <cyntc/core/bc7_hints.hpp>
#include <cyntc/core/container.hpp>

#include <cynnl/vk/allocator.hpp>
#include <cynnl/vk/context.hpp>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace cyntc::runtime {

// Every flag below is "supported by the device AND enabled on the VkDevice AND not opted out in
// RuntimeCreateInfo". Pipelines / images needing a feature that is not set here are never created.
struct DeviceCapabilities {
    bool supports_fp16 = false;
    bool supports_dp4a = false;                   // VK_KHR_shader_integer_dot_product
    bool supports_coop_matrix = false;            // VK_KHR_cooperative_matrix (16x16x16 FP16, Wave32)
    bool supports_coop_vector = false;            // VK_NV_cooperative_vector
    bool supports_coop_vec_optimal_layout = false;// VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_INFERENCING_OPTIMAL_NV
    bool supports_bc_textures = false;            // textureCompressionBC enabled: BC1..BC7 VkImages (Mode B/C)
    bool supports_astc_ldr_textures = false;      // textureCompressionASTC_LDR enabled: ASTC VkImages (Mode C)
    bool supports_astc_hw = false;                // ASTC LDR enabled AND sampleable (ARM64 Mali/Adreno/Apple)
    bool supports_subgroup_size_control = false;
    bool supports_float32_atomic_add = false;     // VK_EXT_shader_atomic_float
    bool coop_matrix_use_wave32_control = false;
    bool enabled_features_known = false;          // true when RuntimeCreateInfo::enabled_feature_chain was given
    uint32_t subgroup_size = 32;
    uint32_t min_subgroup_size = 32;
    uint32_t max_subgroup_size = 32;
    float timestamp_period_ns = 1.0f;
    std::string device_name;
};

struct RuntimeCreateInfo {
    VkPhysicalDevice physical_device = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    PFN_vkGetInstanceProcAddr get_instance_proc_addr = nullptr;
    PFN_vkGetDeviceProcAddr get_device_proc_addr = nullptr;
    VkInstance instance = VK_NULL_HANDLE;
    uint32_t compute_queue_family = 0;
    // What the host REALLY enabled on `device` (CyNNL >= 0.3): the feature chain exactly as passed to
    // VkDeviceCreateInfo::pNext and the enabled device extensions. When set, every capability
    // (DP4a, CoopMat, CoopVec, float atomics, FP16, textureCompressionBC / ASTC_LDR...) is the
    // intersection of supported AND enabled, so pipelines and images needing a feature that was not
    // enabled are never created. Only read during init().
    // queryRuntimeDeviceRequirements() lists what to enable.
    const void* enabled_feature_chain = nullptr;
    const char* const* enabled_extension_names = nullptr;
    uint32_t enabled_extension_count = 0;
    VkPipelineCache pipeline_cache = VK_NULL_HANDLE; // optional, not owned
    // Optional additional opt-outs (a backend is used only if enabled here AND on the device)
    bool enable_coop_matrix = false;
    bool enable_coop_vector = false;
    bool enable_subgroup_size_control = false;
    bool enable_buffer_device_address = false;
    // Opt-outs for hosts that do NOT pass enabled_feature_chain (the runtime then cannot know what was
    // enabled and assumes every supported feature was): clear the features that were not enabled on
    // the VkDevice. With a chain they are still ANDed with the chain (true = no opt-out).
    bool enable_dp4a = true;                          // shaderIntegerDotProduct
    bool enable_texture_compression_bc = true;        // VkPhysicalDeviceFeatures::textureCompressionBC
    bool enable_texture_compression_astc_ldr = true;  // VkPhysicalDeviceFeatures::textureCompressionASTC_LDR
};

struct GpuBuffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    // Dedicated buffers (createBuffer): the buffer's own memory, bound at offset 0 (vkMapMemory-able).
    // Sub-allocated buffers (createSuballocatedBuffer, every GpuAsset buffer): the SHARED
    // DeviceAllocator block; never vkFreeMemory / vkMapMemory it, use allocation.mapped instead.
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    VkDeviceAddress device_address = 0;
    cynnl::vk::DeviceAllocation allocation{}; // valid() only for sub-allocated buffers
};

struct GpuCompressedImage {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;   // shared DeviceAllocator block (see allocation)
    VkImageView view = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t mip_levels = 0;
    cynnl::vk::DeviceAllocation allocation{};
};

struct GpuAsset {
    GpuBuffer asset_info_ubo{};
    GpuBuffer mip_grids_ssbo{};
    GpuBuffer latent_ssbo{};
    GpuBuffer channel_norms_ssbo{};
    GpuBuffer bc7_hints_ssbo{};

    // CyNNL inline MLP buffers (shared by Mode A FP16/DP4a & Modes B/C FP16/DP4a)
    GpuBuffer cynnl_layers_ssbo{};       // CynnlLayerDesc[]
    GpuBuffer cynnl_fp16_params_ssbo{};  // Packed FP16 weights + biases
    GpuBuffer cynnl_int8_weights_ssbo{}; // 4-byte row-aligned INT8 weights
    GpuBuffer cynnl_int8_scales_ssbo{};  // Per-output-channel FP32 weight scales
    GpuBuffer cynnl_float_params_ssbo{}; // FP32 weights + biases (biases read by cynnlMlpEvalDp4a)

    // CyNNL cooperative weight/bias cache (shared by CoopMat 16x16x16 & CoopVec RowMajor/InferencingOptimal)
    GpuBuffer coop_layers_ssbo{};        // CynnlCoopLayerMeta[]
    GpuBuffer fp16_weights_ssbo{};       // 16x16-padded RowMajor FP16 weights (for CoopMat + CoopVec fallback)
    GpuBuffer fp16_biases_ssbo{};        // 16-padded FP16 biases
    GpuBuffer coopvec_opt_weights_ssbo{};// Hardware InferencingOptimal layout (vkCmdConvertCooperativeVectorMatrixNV)

    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t num_channels = 0;
    uint32_t num_mips = 0;
    bool has_bc7_hints = false;
    bool coopvec_optimal_layout = false;
    bool coopvec_compatible = false;     // every padded hidden width in {16, 32, 64} (Mode A CoopVec shader)
    std::vector<CntcTextureDesc> textures;
    Bc7HintsTable bc7_hints_table;
};

// Format helpers
VkFormat toVkFormat(DesktopFormat fmt, ColorSpace cs = ColorSpace::Linear) noexcept;
VkFormat toVkFormat(ArmFormat fmt, ColorSpace cs = ColorSpace::Linear) noexcept;
uint32_t blockByteSize(DesktopFormat fmt) noexcept;
uint32_t blockByteSize(ArmFormat fmt) noexcept;

// What to enable on the host's VkDevice for every CyNTC runtime path: CyNNL's requirements
// (cynnl::vk::queryDeviceRequirements: FP16, DP4a, CoopMat, CoopVec, push descriptors...) plus, when
// the device supports them, textureCompressionBC / textureCompressionASTC_LDR for sampling the
// transcoded blocks. Merge `extensions` and `featureChain()` into VkDeviceCreateInfo, then pass the
// same pointers as RuntimeCreateInfo::enabled_feature_chain / enabled_extension_names.
cynnl::Result<cynnl::vk::DeviceRequirements> queryRuntimeDeviceRequirements(
    VkInstance instance,
    VkPhysicalDevice physical_device,
    const cynnl::vk::DeviceRequirementsRequest& request = {},
    PFN_vkGetInstanceProcAddr get_instance_proc_addr = nullptr);

// Engine-agnostic Vulkan 1.3 runtime handle backed by cynnl::vk::VkContext (never owns VkDevice or VkInstance).
// Every function reporting `bool` checks each VkResult and writes a description to `out_error` on
// failure. Not thread-safe (the host queue / command pool passed in must be externally synchronized).
// Destroy every GpuAsset / buffer / image created here before shutdown().
class VulkanRuntime {
public:
    VulkanRuntime();
    ~VulkanRuntime();

    VulkanRuntime(const VulkanRuntime&) = delete;
    VulkanRuntime& operator=(const VulkanRuntime&) = delete;

    bool init(const RuntimeCreateInfo& info, std::string* out_error = nullptr);
    void shutdown();

    bool isInitialized() const noexcept { return cynnl_ctx_.has_value(); }
    VkDevice device() const noexcept { return cynnl_ctx_ ? cynnl_ctx_->device() : VK_NULL_HANDLE; }
    VkPhysicalDevice physicalDevice() const noexcept { return cynnl_ctx_ ? cynnl_ctx_->physicalDevice() : VK_NULL_HANDLE; }
    const VolkDeviceTable& vk() const noexcept { return cynnl_ctx_->table(); }
    const cynnl::vk::VkContext& cynnlContext() const noexcept { return *cynnl_ctx_; }
    const DeviceCapabilities& capabilities() const noexcept { return caps_; }
    // Block sub-allocator used for every GpuAsset buffer, compressed image and internal scratch buffer.
    cynnl::vk::DeviceAllocator& deviceAllocator() const noexcept;

    // Dedicated allocation (one vkAllocateMemory): `memory` can be mapped with vkMapMemory at offset 0.
    bool createBuffer(
        VkDeviceSize size,
        VkBufferUsageFlags usage,
        VkMemoryPropertyFlags mem_flags,
        GpuBuffer& out_buf,
        std::string* out_error = nullptr) const;
    // Sub-allocated from deviceAllocator() (no vkAllocateMemory per buffer). `required_flags` must be
    // present, `preferred_flags` are preferred. Host-visible buffers are persistently mapped:
    // allocation.mapped (flush/invalidate through deviceAllocator() for non-coherent memory).
    // Buffers with VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT are aligned to at least 64 bytes.
    bool createSuballocatedBuffer(
        VkDeviceSize size,
        VkBufferUsageFlags usage,
        VkMemoryPropertyFlags required_flags,
        GpuBuffer& out_buf,
        std::string* out_error = nullptr,
        VkMemoryPropertyFlags preferred_flags = 0) const;
    void destroyBuffer(GpuBuffer& buf) const; // handles both kinds

    // Fails cleanly (false + out_error) when `format` is a BCn / ASTC format whose
    // textureCompressionBC / textureCompressionASTC_LDR feature is not enabled (see isFormatUsable).
    bool createCompressedImage(
        uint32_t width,
        uint32_t height,
        uint32_t mip_levels,
        VkFormat format,
        VkImageUsageFlags usage,
        GpuCompressedImage& out_img,
        std::string* out_error = nullptr) const;
    void destroyCompressedImage(GpuCompressedImage& img) const;
    // True when images of `format` may be created on this device (feature enabled + format supported).
    bool isFormatUsable(VkFormat format, std::string* out_reason = nullptr) const;

    // Validates the asset (cyntc::validateAsset + bounds of every offset/size used for the GPU upload
    // and by the decode shaders), then uploads it with one staging copy; waits for this submission's
    // fence only (no vkQueueWaitIdle). Malformed assets return false + out_error.
    bool uploadAsset(
        const CntcAsset& asset,
        VkQueue transfer_queue,
        VkCommandPool cmd_pool,
        GpuAsset& out_gpu_asset,
        bool apply_denorm = true,
        std::string* out_error = nullptr) const;
    void destroyAsset(GpuAsset& gpu_asset) const;

private:
    struct Impl;
    std::optional<cynnl::vk::VkContext> cynnl_ctx_;
    DeviceCapabilities caps_{};
    std::unique_ptr<Impl> impl_;
};

} // namespace cyntc::runtime
