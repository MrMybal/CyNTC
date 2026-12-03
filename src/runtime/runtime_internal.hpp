#pragma once

// Internal helpers shared by the CyNTC Vulkan runtime translation units (not installed).

#include <cyntc/runtime/runtime.hpp>

#include <cynnl/vk/submit.hpp>

#include <cstdint>
#include <functional>
#include <string>

namespace cyntc::runtime::detail {

std::string vkResultName(VkResult r);

// "what failed (VK_ERROR_xxx / -n)"
std::string vkFailMessage(const char* what, VkResult r);

// Writes `msg` to *out_error (when non-null) and returns false.
inline bool fail(std::string* out_error, std::string msg) {
    if (out_error) *out_error = std::move(msg);
    return false;
}

// Formats a CyNNL Status, including the raw VkResult for StatusCode::DeviceError.
std::string statusMessage(const char* what, const cynnl::Status& st);

// Lazily created cynnl::vk::SubmitContext bound to the (queue, command pool) pair of the last call.
// Recreated (after waiting for its submissions) when the caller switches queue or pool. The host
// pool may or may not allow individual command buffer resets, so the conservative mode is used.
class SubmitCache {
public:
    SubmitCache() = default;
    SubmitCache(const SubmitCache&) = delete;
    SubmitCache& operator=(const SubmitCache&) = delete;

    bool ensure(const cynnl::vk::VkContext& ctx, VkQueue queue, VkCommandPool pool, uint32_t ring_size,
                std::string* out_error);
    cynnl::vk::SubmitContext& get() noexcept { return sc_; }
    const cynnl::vk::SubmitContext& get() const noexcept { return sc_; }
    bool valid() const noexcept { return sc_.valid(); }
    bool matches(VkQueue queue, VkCommandPool pool) const noexcept {
        return sc_.valid() && queue_ == queue && pool_ == pool;
    }
    // Records + submits, then blocks on the fence of this submission only (no vkQueueWaitIdle).
    bool submitAndWait(const cynnl::vk::VkContext& ctx, VkQueue queue, VkCommandPool pool,
                       const std::function<void(VkCommandBuffer)>& record, std::string* out_error,
                       const char* what);
    void reset() noexcept;

private:
    cynnl::vk::SubmitContext sc_;
    VkQueue queue_ = VK_NULL_HANDLE;
    VkCommandPool pool_ = VK_NULL_HANDLE;
};

// Reusable timestamp query pool (grow-on-demand; never recreated per call).
class TimestampPool {
public:
    bool ensure(const VulkanRuntime& rt, uint32_t query_count, std::string* out_error);
    // Reads `count` 64-bit timestamps starting at `first` (the submission must have completed).
    bool read(const VulkanRuntime& rt, uint32_t first, uint32_t count, uint64_t* out, std::string* out_error) const;
    void destroy(const VulkanRuntime& rt) noexcept;
    VkQueryPool pool() const noexcept { return pool_; }

private:
    VkQueryPool pool_ = VK_NULL_HANDLE;
    uint32_t count_ = 0;
};

} // namespace cyntc::runtime::detail
