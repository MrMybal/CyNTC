#include "gpu/gpu_device.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace cyntc::detail {

bool pickComputeDevice(VkInstance instance, VkPhysicalDevice& out_pd, uint32_t& out_qfam, std::string& out_name) {
    uint32_t count = 0;
    if (vkEnumeratePhysicalDevices(instance, &count, nullptr) != VK_SUCCESS || count == 0) {
        return false;
    }
    std::vector<VkPhysicalDevice> devices(count);
    if (vkEnumeratePhysicalDevices(instance, &count, devices.data()) != VK_SUCCESS) {
        return false;
    }

    const char* dev_filter = std::getenv("CYNTC_VK_DEVICE");
    int best_score = -1;
    for (auto pd : devices) {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(pd, &props);
        if (props.apiVersion < VK_API_VERSION_1_3) continue;

        if (dev_filter && dev_filter[0] != '\0') {
            std::string dname = props.deviceName;
            std::string filt = dev_filter;
            for (auto& c : dname) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            for (auto& c : filt)  c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (dname.find(filt) == std::string::npos) continue;
        }

        uint32_t qcount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &qcount, nullptr);
        std::vector<VkQueueFamilyProperties> qprops(qcount);
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &qcount, qprops.data());

        uint32_t compute_q = UINT32_MAX;
        for (uint32_t q = 0; q < qcount; ++q) {
            if (qprops[q].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                compute_q = q;
                break;
            }
        }
        if (compute_q == UINT32_MAX) continue;

        int score = 10;
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) score = 100;
        else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) score = 60;
        else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU) score = 40;
        else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) score = 20;

        if (score > best_score) {
            best_score = score;
            out_pd = pd;
            out_qfam = compute_q;
            out_name = props.deviceName;
        }
    }
    return best_score >= 0;
}

EncoderVkDevice::~EncoderVkDevice() {
    ctx_ = {};
    if (device_ != VK_NULL_HANDLE) {
        // Only instance-level entry points are loaded globally (volkLoadInstanceOnly).
        auto wait_idle = reinterpret_cast<PFN_vkDeviceWaitIdle>(vkGetDeviceProcAddr(device_, "vkDeviceWaitIdle"));
        auto destroy = reinterpret_cast<PFN_vkDestroyDevice>(vkGetDeviceProcAddr(device_, "vkDestroyDevice"));
        if (wait_idle) wait_idle(device_);
        if (destroy) destroy(device_, nullptr);
    }
    if (instance_ != VK_NULL_HANDLE) {
        vkDestroyInstance(instance_, nullptr);
    }
}

std::unique_ptr<EncoderVkDevice> EncoderVkDevice::create(
    const char* app_name,
    const cynnl::vk::DeviceRequirementsRequest& request,
    std::string& out_error) {
    if (volkInitialize() != VK_SUCCESS) {
        out_error = "Failed to initialize Vulkan loader (volk)";
        return nullptr;
    }

    std::unique_ptr<EncoderVkDevice> d(new EncoderVkDevice());

    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = app_name;
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    if (const VkResult r = vkCreateInstance(&ici, nullptr, &d->instance_); r != VK_SUCCESS) {
        out_error = "vkCreateInstance failed (VkResult " + std::to_string(static_cast<int>(r)) + ")";
        d->instance_ = VK_NULL_HANDLE;
        return nullptr;
    }
    volkLoadInstanceOnly(d->instance_);

    VkPhysicalDevice phys = VK_NULL_HANDLE;
    uint32_t qfam = 0;
    if (!pickComputeDevice(d->instance_, phys, qfam, d->name_)) {
        out_error = "No Vulkan 1.3+ compute device found";
        return nullptr;
    }

    auto req_res = cynnl::vk::queryDeviceRequirements(d->instance_, phys, request, vkGetInstanceProcAddr);
    if (!req_res.ok()) {
        out_error = "queryDeviceRequirements failed: " + req_res.status().message;
        return nullptr;
    }
    cynnl::vk::DeviceRequirements req = req_res.value();
    if (!req.usable()) {
        out_error = "Vulkan device '" + d->name_ + "' lacks features CyNNL requires:";
        for (const auto& m : req.missingRequired) out_error += " " + m;
        return nullptr;
    }
    void* chain = req.featureChain();

    const float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = qfam;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;

    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext = chain;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = static_cast<uint32_t>(req.extensions.size());
    dci.ppEnabledExtensionNames = req.extensions.data();
    if (const VkResult r = vkCreateDevice(phys, &dci, nullptr, &d->device_); r != VK_SUCCESS) {
        out_error = "vkCreateDevice failed (VkResult " + std::to_string(static_cast<int>(r)) + ")";
        d->device_ = VK_NULL_HANDLE;
        return nullptr;
    }

    cynnl::vk::ExternalVkContext ext{};
    ext.instance = d->instance_;
    ext.physicalDevice = phys;
    ext.device = d->device_;
    ext.computeQueueFamilyIndex = qfam;
    ext.getInstanceProcAddr = vkGetInstanceProcAddr;
    ext.enabledFeatureChain = chain;
    ext.enabledExtensionNames = req.extensions.data();
    ext.enabledExtensionCount = static_cast<uint32_t>(req.extensions.size());
    auto ctx_res = cynnl::vk::VkContext::create(ext);
    if (!ctx_res.ok()) {
        out_error = "CyNNL VkContext::create failed: " + ctx_res.status().message;
        return nullptr;
    }
    d->ctx_ = ctx_res.value();
    d->ctx_.table().vkGetDeviceQueue(d->device_, qfam, 0, &d->queue_);
    return d;
}

} // namespace cyntc::detail

namespace cyntc::detail {

cynnl::Status uploadThroughRing(const cynnl::vk::VkContext& ctx, cynnl::vk::SubmitContext& submit,
                                cynnl::vk::StagingRing& ring, cynnl::vk::BufferSlice dst,
                                const void* src, VkDeviceSize bytes) {
    const VkDeviceSize chunk = std::max<VkDeviceSize>(4, ring.capacity() / 2);
    const auto* src_bytes = static_cast<const uint8_t*>(src);
    for (VkDeviceSize off = 0; off < bytes; off += chunk) {
        const VkDeviceSize n = std::min(chunk, bytes - off);
        auto alloc = ring.allocate(n, 16);
        if (!alloc.ok()) return alloc.status();
        std::memcpy(alloc.value().mapped, src_bytes + off, static_cast<size_t>(n));
        cynnl::Status rec = cynnl::Status::success();
        auto ticket = submit.submitAsync([&](VkCommandBuffer cmd) {
            rec = ring.recordUpload(cmd, alloc.value(), {dst.buffer, dst.offset + off, n});
            ctx.barrierTransferToCompute(cmd);
        });
        if (!ticket.ok()) return ticket.status();
        ring.retire(ticket.value());
        if (!rec.ok()) return rec;
    }
    return cynnl::Status::success();
}

cynnl::Status downloadThroughRing(const cynnl::vk::VkContext& ctx, cynnl::vk::SubmitContext& submit,
                                  cynnl::vk::StagingRing& ring, cynnl::vk::BufferSlice src,
                                  void* dst, VkDeviceSize bytes) {
    const VkDeviceSize chunk = std::max<VkDeviceSize>(4, ring.capacity() / 2);
    auto* dst_bytes = static_cast<uint8_t*>(dst);
    for (VkDeviceSize off = 0; off < bytes; off += chunk) {
        const VkDeviceSize n = std::min(chunk, bytes - off);
        auto alloc = ring.allocate(n, 16);
        if (!alloc.ok()) return alloc.status();
        cynnl::Status rec = cynnl::Status::success();
        auto ticket = submit.submitAsync([&](VkCommandBuffer cmd) {
            ctx.barrierAllComputeTransfer(cmd);
            rec = ring.recordDownload(cmd, {src.buffer, src.offset + off, n}, alloc.value());
            ctx.barrierToHost(cmd);
        });
        if (!ticket.ok()) return ticket.status();
        ring.retire(ticket.value());
        if (!rec.ok()) return rec;
        if (auto st = submit.wait(ticket.value()); !st.ok()) return st;
        if (auto st = ring.invalidate(alloc.value()); !st.ok()) return st;
        std::memcpy(dst_bytes + off, alloc.value().mapped, static_cast<size_t>(n));
    }
    return cynnl::Status::success();
}

} // namespace cyntc::detail
