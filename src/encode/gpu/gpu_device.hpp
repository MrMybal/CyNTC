#pragma once

// Offline encoder Vulkan device (the encoder is a tool: it owns its instance and device).
// The device is created with what cynnl::vk::queryDeviceRequirements() reports for the requested
// CyNNL features, and the exact feature chain / extension list is handed to
// cynnl::vk::ExternalVkContext so HardwareCapabilities only reports features that are enabled.

#include <cynnl/vk/context.hpp>

#include <cstdint>
#include <memory>
#include <string>

namespace cyntc::detail {

class EncoderVkDevice {
public:
    ~EncoderVkDevice();
    EncoderVkDevice(const EncoderVkDevice&) = delete;
    EncoderVkDevice& operator=(const EncoderVkDevice&) = delete;

    // CYNTC_VK_DEVICE=<substring> picks the first Vulkan 1.3 device whose name contains it.
    static std::unique_ptr<EncoderVkDevice> create(
        const char* app_name,
        const cynnl::vk::DeviceRequirementsRequest& request,
        std::string& out_error);

    [[nodiscard]] const cynnl::vk::VkContext& ctx() const noexcept { return ctx_; }
    [[nodiscard]] VkQueue queue() const noexcept { return queue_; }
    [[nodiscard]] const std::string& deviceName() const noexcept { return name_; }

private:
    EncoderVkDevice() = default;

    VkInstance instance_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    std::string name_;
    cynnl::vk::VkContext ctx_{};
};

// Picks the best Vulkan 1.3 compute device (instance-level only, no VkDevice created).
bool pickComputeDevice(VkInstance instance, VkPhysicalDevice& out_pd, uint32_t& out_qfam, std::string& out_name);

} // namespace cyntc::detail

#include <cynnl/vk/buffer.hpp>
#include <cynnl/vk/staging.hpp>
#include <cynnl/vk/submit.hpp>

namespace cyntc::detail {

// Host <-> device copies of any size through a bounded StagingRing (chunks of at most
// ring.capacity() / 2 bytes, submitted asynchronously; download waits for each chunk).
cynnl::Status uploadThroughRing(const cynnl::vk::VkContext& ctx, cynnl::vk::SubmitContext& submit,
                                cynnl::vk::StagingRing& ring, cynnl::vk::BufferSlice dst,
                                const void* src, VkDeviceSize bytes);
cynnl::Status downloadThroughRing(const cynnl::vk::VkContext& ctx, cynnl::vk::SubmitContext& submit,
                                  cynnl::vk::StagingRing& ring, cynnl::vk::BufferSlice src,
                                  void* dst, VkDeviceSize bytes);

} // namespace cyntc::detail
