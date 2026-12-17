#pragma once

#include <cyntc/runtime/runtime.hpp>
#include <cyntc/runtime/shader_source.hpp>

#include <cynnl/vk/context.hpp>

#include <atomic>
#include <cstdint>
#include <functional>
#include <string>

namespace cyntc::test {

// Vulkan allocation callbacks that count what is alive: the tests give them to the VkDevice and
// to CyNNL (ExternalVkContext::allocationCallbacks), so they can check that the runtime frees
// every host allocation it made through them.
class CountingAllocator {
public:
    CountingAllocator();
    const VkAllocationCallbacks* callbacks() const noexcept { return &callbacks_; }
    int64_t liveAllocations() const noexcept { return live_.load(); }
    int64_t liveBytes() const noexcept { return bytes_.load(); }
    uint64_t totalAllocations() const noexcept { return total_.load(); }
    // pfnFree / pfnReallocation calls on memory these callbacks never returned (a driver bug).
    uint64_t foreignFrees() const noexcept { return foreign_frees_.load(); }
    // Alive allocations of one VkSystemAllocationScope (COMMAND, OBJECT, CACHE, DEVICE, INSTANCE).
    int64_t liveAllocations(VkSystemAllocationScope scope) const noexcept {
        return static_cast<uint32_t>(scope) < 5u ? live_scope_[scope].load() : 0;
    }

private:
    static void* VKAPI_PTR allocate(void* user, size_t size, size_t alignment, VkSystemAllocationScope scope);
    static void* VKAPI_PTR reallocate(void* user, void* original, size_t size, size_t alignment,
                                      VkSystemAllocationScope scope);
    static void VKAPI_PTR release(void* user, void* memory);

    VkAllocationCallbacks callbacks_{};
    std::atomic<int64_t> live_{0};
    std::atomic<int64_t> bytes_{0};
    std::atomic<uint64_t> total_{0};
    std::atomic<uint64_t> foreign_frees_{0};
    std::atomic<int64_t> live_scope_[5]{};
};

// The host side of the tests: one VkInstance / VkDevice and one cynnl::vk::VkContext shared by
// every runtime object, as in an engine.
//
// Environment:
//   CYNTC_VK_DEVICE=<substring>     pick a device by name
//   CYNTC_TEST_FORCE_COMMON=1       ExternalVkContext::disableCooperativeVector/Matrix: the common
//                                   (FP16 / DP4a) path even on a device with the extensions
//   CYNTC_TEST_SHADER_LIBRARY=1     load the runtime's SPIR-V from CYNTC_TEST_SPIRV_DIR through a
//                                   ShaderLibrary (always done when nothing is embedded)
class VkTestContext {
public:
    VkTestContext() = default;
    ~VkTestContext();
    VkTestContext(const VkTestContext&) = delete;
    VkTestContext& operator=(const VkTestContext&) = delete;

    bool init(std::string* out_error = nullptr);
    void shutdown();

    // A further CyNNL context on the same device (e.g. another feature chain, forced paths).
    // `get_instance_proc_addr` (ExternalVkContext::getInstanceProcAddr): null for the loader's;
    // a test gives its own to wrap device functions (CyNNL loads its device table through it).
    cynnl::Result<cynnl::vk::VkContext> createCynnlContext(const void* enabled_feature_chain,
                                                           bool disable_coop_vector,
                                                           bool disable_coop_matrix,
                                                           PFN_vkGetInstanceProcAddr get_instance_proc_addr = nullptr) const;
    // RuntimeCreateInfo on `cynnl` (or on this context's), with this context's shader source.
    cyntc::runtime::RuntimeCreateInfo runtimeInfo() const;
    cyntc::runtime::RuntimeCreateInfo runtimeInfo(const cynnl::vk::VkContext& context) const;
    // The host's own submission ("a frame"): records `record` into a one-time command buffer of
    // `pool`, submits it to `queue` with a fence and waits for it.
    bool submitAndWait(VkQueue queue, VkCommandPool pool, const std::function<bool(VkCommandBuffer)>& record);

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

    // What the device was created with (requirements.featureChain() is the enabled chain).
    cynnl::vk::DeviceRequirements requirements;
    bool force_common = false;
    CountingAllocator allocator;
    cyntc::runtime::ShaderLibrary shader_library;
    bool uses_shader_library = false;

    cynnl::vk::VkContext cynnl;
    cyntc::runtime::VulkanRuntime runtime;
    std::string device_name;
};

} // namespace cyntc::test
