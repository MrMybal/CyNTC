#pragma once

#include <cyntc/runtime/runtime.hpp>

#include <cstdint>
#include <string>

namespace cyntc::test {

class VkTestContext {
public:
    VkTestContext() = default;
    ~VkTestContext();

    bool init(std::string* out_error = nullptr);
    void shutdown();

    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical_device = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;

    uint32_t compute_queue_family = 0;
    VkQueue compute_queue = VK_NULL_HANDLE;
    VkCommandPool command_pool = VK_NULL_HANDLE;

    // Dedicated Async Compute queue (compute-only family if hardware exposes one, else aliases compute_queue)
    uint32_t async_queue_family = 0;
    VkQueue async_compute_queue = VK_NULL_HANDLE;
    VkCommandPool async_command_pool = VK_NULL_HANDLE;
    bool has_dedicated_async_compute = false;

    cyntc::runtime::VulkanRuntime runtime;
    std::string device_name;
};

} // namespace cyntc::test
