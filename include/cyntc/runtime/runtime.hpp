#pragma once

#include <cyntc/core/bc7_hints.hpp>
#include <cyntc/core/container.hpp>

#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include <volk.h>

#include <cstdint>
#include <string>
#include <vector>

namespace cyntc::runtime {

struct DeviceCapabilities {
    bool supports_fp16 = false;
    bool supports_dp4a = false;         // VK_KHR_shader_integer_dot_product
    bool supports_coop_matrix = false;  // VK_KHR_cooperative_matrix (16x16x16 FP16, Wave32)
    bool supports_coop_vector = false;  // VK_NV_cooperative_vector
    bool supports_astc_hw = false;      // Native hardware ASTC LDR sampling (ARM64 Mali/Adreno/Apple)
    bool supports_subgroup_size_control = false;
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
    // Caller indicates which optional device extensions/features were enabled on VkDevice
    bool enable_coop_matrix = false;
    bool enable_coop_vector = false;
    bool enable_subgroup_size_control = false;
};

struct GpuBuffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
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
    GpuBuffer mlp_headers_ssbo{};
    GpuBuffer mlp_payload_ssbo{};
    GpuBuffer latent_ssbo{};
    GpuBuffer channel_norms_ssbo{};
    GpuBuffer bc7_hints_ssbo{};

    // Contiguous FP16 weight/bias cache built on upload for VK_KHR_cooperative_matrix & VK_NV_cooperative_vector
    GpuBuffer fp16_layers_ssbo{};
    GpuBuffer fp16_weights_ssbo{};
    GpuBuffer fp16_biases_ssbo{};

    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t num_channels = 0;
    uint32_t num_mips = 0;
    bool has_bc7_hints = false;
    std::vector<CntcTextureDesc> textures;
    Bc7HintsTable bc7_hints_table;
};

// Format helpers
VkFormat toVkFormat(DesktopFormat fmt, ColorSpace cs = ColorSpace::Linear) noexcept;
VkFormat toVkFormat(ArmFormat fmt, ColorSpace cs = ColorSpace::Linear) noexcept;
uint32_t blockByteSize(DesktopFormat fmt) noexcept;
uint32_t blockByteSize(ArmFormat fmt) noexcept;

// Engine-agnostic Vulkan 1.3 runtime handle (never owns VkDevice or VkInstance)
class VulkanRuntime {
public:
    VulkanRuntime() = default;
    ~VulkanRuntime();

    VulkanRuntime(const VulkanRuntime&) = delete;
    VulkanRuntime& operator=(const VulkanRuntime&) = delete;

    bool init(const RuntimeCreateInfo& info, std::string* out_error = nullptr);
    void shutdown();

    bool isInitialized() const noexcept { return device_ != VK_NULL_HANDLE; }
    VkDevice device() const noexcept { return device_; }
    VkPhysicalDevice physicalDevice() const noexcept { return physical_device_; }
    const VolkDeviceTable& vk() const noexcept { return vk_table_; }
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
    VkPhysicalDevice physical_device_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VolkDeviceTable vk_table_{};
    VkPhysicalDeviceMemoryProperties mem_props_{};
    DeviceCapabilities caps_{};
};

} // namespace cyntc::runtime
