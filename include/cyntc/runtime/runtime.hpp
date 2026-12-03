#pragma once

#include <cyntc/core/bc7_hints.hpp>
#include <cyntc/core/container.hpp>

#include <cynnl/vk/context.hpp>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cyntc::runtime {

struct DeviceCapabilities {
    bool supports_fp16 = false;
    bool supports_dp4a = false;                   // VK_KHR_shader_integer_dot_product
    bool supports_coop_matrix = false;            // VK_KHR_cooperative_matrix (16x16x16 FP16, Wave32)
    bool supports_coop_vector = false;            // VK_NV_cooperative_vector
    bool supports_coop_vec_optimal_layout = false;// VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_INFERENCING_OPTIMAL_NV
    bool supports_astc_hw = false;                // Native hardware ASTC LDR sampling (ARM64 Mali/Adreno/Apple)
    bool supports_subgroup_size_control = false;
    bool supports_float32_atomic_add = false;     // VK_EXT_shader_atomic_float
    bool coop_matrix_use_wave32_control = false;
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
    // (DP4a, CoopMat, CoopVec, float atomics, FP16...) is the intersection of supported AND enabled,
    // so pipelines needing a feature that was not enabled are never created. Only read during init().
    // cynnl::vk::queryDeviceRequirements() lists what to enable (see queryRuntimeDeviceRequirements).
    const void* enabled_feature_chain = nullptr;
    const char* const* enabled_extension_names = nullptr;
    uint32_t enabled_extension_count = 0;
    VkPipelineCache pipeline_cache = VK_NULL_HANDLE; // optional, not owned
    // Optional additional opt-outs (a backend is used only if enabled here AND on the device)
    bool enable_coop_matrix = false;
    bool enable_coop_vector = false;
    bool enable_subgroup_size_control = false;
    bool enable_buffer_device_address = false;
};

struct GpuBuffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    VkDeviceAddress device_address = 0;
};

struct GpuCompressedImage {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t mip_levels = 0;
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

// Engine-agnostic Vulkan 1.3 runtime handle backed by cynnl::vk::VkContext (never owns VkDevice or VkInstance)
class VulkanRuntime {
public:
    VulkanRuntime() = default;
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

    bool createBuffer(
        VkDeviceSize size,
        VkBufferUsageFlags usage,
        VkMemoryPropertyFlags mem_flags,
        GpuBuffer& out_buf) const;
    void destroyBuffer(GpuBuffer& buf) const;

    bool createCompressedImage(
        uint32_t width,
        uint32_t height,
        uint32_t mip_levels,
        VkFormat format,
        VkImageUsageFlags usage,
        GpuCompressedImage& out_img) const;
    void destroyCompressedImage(GpuCompressedImage& img) const;

    bool uploadAsset(
        const CntcAsset& asset,
        VkQueue transfer_queue,
        VkCommandPool cmd_pool,
        GpuAsset& out_gpu_asset,
        bool apply_denorm = true,
        std::string* out_error = nullptr) const;
    void destroyAsset(GpuAsset& gpu_asset) const;

private:
    std::optional<cynnl::vk::VkContext> cynnl_ctx_;
    DeviceCapabilities caps_{};
};

} // namespace cyntc::runtime
