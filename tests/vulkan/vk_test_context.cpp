#include "vk_test_context.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>

namespace cyntc::test {

namespace {

constexpr uint64_t kAllocMagic = 0xC7A11C0C0DE5EEDull;

struct AllocHeader {
    uint64_t magic;
    void* raw;
    size_t size;
    uint32_t scope;
};

bool envFlag(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

} // namespace

CountingAllocator::CountingAllocator() {
    callbacks_.pUserData = this;
    callbacks_.pfnAllocation = &CountingAllocator::allocate;
    callbacks_.pfnReallocation = &CountingAllocator::reallocate;
    callbacks_.pfnFree = &CountingAllocator::release;
}

void* VKAPI_PTR CountingAllocator::allocate(void* user, size_t size, size_t alignment, VkSystemAllocationScope scope) {
    // A zero-size request still gets a valid block, as malloc(0) may: drivers treat NULL as
    // VK_ERROR_OUT_OF_HOST_MEMORY (lavapipe copies empty barrier arrays with a 0-byte allocation).
    alignment = std::max<size_t>(alignment, alignof(AllocHeader));
    auto* raw = static_cast<unsigned char*>(std::malloc(size + alignment + sizeof(AllocHeader)));
    if (!raw) return nullptr;
    uintptr_t p = reinterpret_cast<uintptr_t>(raw) + sizeof(AllocHeader);
    p = (p + alignment - 1u) & ~static_cast<uintptr_t>(alignment - 1u);
    const uint32_t sc = static_cast<uint32_t>(scope) < 5u ? static_cast<uint32_t>(scope) : 0u;
    const AllocHeader header{kAllocMagic, raw, size, sc};
    std::memcpy(reinterpret_cast<void*>(p - sizeof(AllocHeader)), &header, sizeof(AllocHeader));
    auto* self = static_cast<CountingAllocator*>(user);
    self->live_.fetch_add(1);
    self->live_scope_[sc].fetch_add(1);
    self->bytes_.fetch_add(static_cast<int64_t>(size));
    self->total_.fetch_add(1);
    return reinterpret_cast<void*>(p);
}

void* VKAPI_PTR CountingAllocator::reallocate(void* user, void* original, size_t size, size_t alignment,
                                              VkSystemAllocationScope scope) {
    if (!original) return allocate(user, size, alignment, scope);
    if (size == 0) {
        release(user, original);
        return nullptr;
    }
    AllocHeader h{};
    std::memcpy(&h, static_cast<unsigned char*>(original) - sizeof(AllocHeader), sizeof(AllocHeader));
    if (h.magic != kAllocMagic) {
        static_cast<CountingAllocator*>(user)->foreign_frees_.fetch_add(1);
        return nullptr;
    }
    void* p = allocate(user, size, alignment, scope);
    if (!p) return nullptr; // the original stays valid
    std::memcpy(p, original, std::min(size, h.size));
    release(user, original);
    return p;
}

void VKAPI_PTR CountingAllocator::release(void* user, void* memory) {
    if (!memory) return;
    AllocHeader h{};
    std::memcpy(&h, static_cast<unsigned char*>(memory) - sizeof(AllocHeader), sizeof(AllocHeader));
    auto* self = static_cast<CountingAllocator*>(user);
    if (h.magic != kAllocMagic) {
        // Not one of ours (a driver bug): counted, never freed.
        self->foreign_frees_.fetch_add(1);
        return;
    }
    std::memset(static_cast<unsigned char*>(memory) - sizeof(AllocHeader), 0, sizeof(uint64_t)); // magic
    self->live_.fetch_sub(1);
    self->live_scope_[h.scope].fetch_sub(1);
    self->bytes_.fetch_sub(static_cast<int64_t>(h.size));
    std::free(h.raw);
}

VkTestContext::~VkTestContext() {
    shutdown();
}

bool VkTestContext::init(std::string* out_error) {
    shutdown();
    force_common = envFlag("CYNTC_TEST_FORCE_COMMON");
    if (volkInitialize() != VK_SUCCESS) {
        if (out_error) *out_error = "volkInitialize failed (no Vulkan loader present)";
        return false;
    }

    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "CyNTC-VulkanTests";
    app.apiVersion = VK_API_VERSION_1_3;

    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    if (vkCreateInstance(&ici, allocator.callbacks(), &instance) != VK_SUCCESS) {
        if (out_error) *out_error = "vkCreateInstance failed";
        return false;
    }
    volkLoadInstance(instance);

    uint32_t count = 0;
    vkEnumeratePhysicalDevices(instance, &count, nullptr);
    if (count == 0) {
        if (out_error) *out_error = "No Vulkan physical devices found";
        shutdown();
        return false;
    }
    std::vector<VkPhysicalDevice> devices(count);
    vkEnumeratePhysicalDevices(instance, &count, devices.data());

    const char* dev_filter = std::getenv("CYNTC_VK_DEVICE");

    int best_score = -1;
    uint32_t best_async_q = UINT32_MAX;
    for (auto pd : devices) {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(pd, &props);
        if (props.apiVersion < VK_API_VERSION_1_2) continue;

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

        uint32_t main_q = UINT32_MAX;
        uint32_t async_q = UINT32_MAX;
        for (uint32_t i = 0; i < qcount; ++i) {
            const auto flags = qprops[i].queueFlags;
            if ((flags & VK_QUEUE_COMPUTE_BIT) && main_q == UINT32_MAX) {
                main_q = i;
            }
            if ((flags & VK_QUEUE_COMPUTE_BIT) && !(flags & VK_QUEUE_GRAPHICS_BIT) && async_q == UINT32_MAX) {
                async_q = i;
            }
        }
        if (main_q == UINT32_MAX) continue;

        int score = 10;
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) score = 100;
        else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) score = 60;
        else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) score = 20;

        if (score > best_score) {
            best_score = score;
            physical_device = pd;
            compute_queue_family = main_q;
            best_async_q = async_q;
            device_name = props.deviceName;
        }
    }

    if (physical_device == VK_NULL_HANDLE) {
        if (out_error) *out_error = "No suitable Vulkan 1.2+ compute device found";
        shutdown();
        return false;
    }

    has_dedicated_async_compute = (best_async_q != UINT32_MAX && best_async_q != compute_queue_family);
    async_queue_family = has_dedicated_async_compute ? best_async_q : compute_queue_family;

    // Enable exactly what CyNNL + the CyNTC runtime need (and the device supports), then tell
    // the runtime what was enabled so its capabilities match the device actually created.
    auto req_res = cyntc::runtime::queryRuntimeDeviceRequirements(instance, physical_device, {}, vkGetInstanceProcAddr);
    if (!req_res.ok()) {
        if (out_error) *out_error = "queryRuntimeDeviceRequirements failed: " + req_res.status().message;
        shutdown();
        return false;
    }
    requirements = req_res.value();
    cynnl::vk::DeviceRequirements& req = requirements;
    if (!req.usable()) {
        if (out_error) {
            *out_error = "Device lacks features required by CyNNL:";
            for (const auto& m : req.missingRequired) *out_error += " " + m;
        }
        shutdown();
        return false;
    }
    void* feature_chain = req.featureChain();

    const float prio = 1.0f;
    std::vector<VkDeviceQueueCreateInfo> qcis;
    {
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = compute_queue_family;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        qcis.push_back(qci);
    }
    if (has_dedicated_async_compute) {
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = async_queue_family;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        qcis.push_back(qci);
    }

    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext = feature_chain;
    dci.queueCreateInfoCount = static_cast<uint32_t>(qcis.size());
    dci.pQueueCreateInfos = qcis.data();
    dci.enabledExtensionCount = static_cast<uint32_t>(req.extensions.size());
    dci.ppEnabledExtensionNames = req.extensions.data();

    if (vkCreateDevice(physical_device, &dci, allocator.callbacks(), &device) != VK_SUCCESS) {
        if (out_error) *out_error = "vkCreateDevice failed";
        shutdown();
        return false;
    }
    volkLoadDevice(device);
    vkGetDeviceQueue(device, compute_queue_family, 0, &compute_queue);
    if (has_dedicated_async_compute) {
        vkGetDeviceQueue(device, async_queue_family, 0, &async_compute_queue);
    } else {
        async_compute_queue = compute_queue;
    }

    VkCommandPoolCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = compute_queue_family;
    if (vkCreateCommandPool(device, &cpci, allocator.callbacks(), &command_pool) != VK_SUCCESS) {
        if (out_error) *out_error = "vkCreateCommandPool failed";
        shutdown();
        return false;
    }

    if (has_dedicated_async_compute) {
        VkCommandPoolCreateInfo acpci{};
        acpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        acpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        acpci.queueFamilyIndex = async_queue_family;
        if (vkCreateCommandPool(device, &acpci, allocator.callbacks(), &async_command_pool) != VK_SUCCESS) {
            if (out_error) *out_error = "vkCreateCommandPool (async) failed";
            shutdown();
            return false;
        }
    } else {
        async_command_pool = command_pool;
    }

    // SPIR-V of the runtime: embedded, or read from the build's SPIR-V directory.
    uses_shader_library = !cyntc::runtime::hasEmbeddedSpirv() || envFlag("CYNTC_TEST_SHADER_LIBRARY");
    if (uses_shader_library) {
#ifdef CYNTC_TEST_SPIRV_DIR
        auto n = shader_library.loadDirectory(CYNTC_TEST_SPIRV_DIR, /*requireAll=*/true);
        if (!n.ok()) {
            if (out_error) *out_error = "ShaderLibrary::loadDirectory: " + n.status().message;
            shutdown();
            return false;
        }
#else
        if (out_error) *out_error = "no embedded SPIR-V and no CYNTC_TEST_SPIRV_DIR";
        shutdown();
        return false;
#endif
    }

    // The one CyNNL context of the "engine", shared by every runtime object.
    auto ctx_res = createCynnlContext(feature_chain, force_common, force_common);
    if (!ctx_res.ok()) {
        if (out_error) *out_error = "cynnl::vk::VkContext::create failed: " + ctx_res.status().message;
        shutdown();
        return false;
    }
    cynnl = ctx_res.value();
    if (!runtime.init(runtimeInfo(), out_error)) {
        shutdown();
        return false;
    }
    return true;
}

cynnl::Result<cynnl::vk::VkContext> VkTestContext::createCynnlContext(const void* enabled_feature_chain,
                                                                      bool disable_coop_vector,
                                                                      bool disable_coop_matrix,
                                                                      PFN_vkGetInstanceProcAddr get_instance_proc_addr) const {
    cynnl::vk::ExternalVkContext ext{};
    ext.instance = instance;
    ext.physicalDevice = physical_device;
    ext.device = device;
    ext.computeQueueFamilyIndex = compute_queue_family;
    ext.getInstanceProcAddr = get_instance_proc_addr != nullptr ? get_instance_proc_addr : vkGetInstanceProcAddr;
    ext.enabledFeatureChain = enabled_feature_chain;
    ext.enabledExtensionNames = requirements.extensions.data();
    ext.enabledExtensionCount = static_cast<uint32_t>(requirements.extensions.size());
    ext.allocationCallbacks = allocator.callbacks();
    ext.disableCooperativeVector = disable_coop_vector;
    ext.disableCooperativeMatrix = disable_coop_matrix;
    return cynnl::vk::VkContext::create(ext);
}

cyntc::runtime::RuntimeCreateInfo VkTestContext::runtimeInfo() const {
    return runtimeInfo(cynnl);
}

cyntc::runtime::RuntimeCreateInfo VkTestContext::runtimeInfo(const cynnl::vk::VkContext& context) const {
    cyntc::runtime::RuntimeCreateInfo rci{};
    rci.context = context;
    rci.shader_source = uses_shader_library ? &shader_library : nullptr;
    rci.enabled_feature_chain = const_cast<cynnl::vk::DeviceRequirements&>(requirements).featureChain();
    return rci;
}

bool VkTestContext::submitAndWait(VkQueue queue, VkCommandPool pool,
                                  const std::function<bool(VkCommandBuffer)>& record) {
    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    if (vkAllocateCommandBuffers(device, &cbai, &cmd) != VK_SUCCESS) return false;
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    bool ok = vkBeginCommandBuffer(cmd, &bi) == VK_SUCCESS;
    const bool recorded = ok && record(cmd);
    ok = (vkEndCommandBuffer(cmd) == VK_SUCCESS) && ok && recorded;
    if (ok) {
        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        VkFence fence = VK_NULL_HANDLE;
        ok = vkCreateFence(device, &fci, allocator.callbacks(), &fence) == VK_SUCCESS;
        if (ok) {
            VkSubmitInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1;
            si.pCommandBuffers = &cmd;
            ok = vkQueueSubmit(queue, 1, &si, fence) == VK_SUCCESS &&
                 vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS;
            vkDestroyFence(device, fence, allocator.callbacks());
        }
    }
    vkFreeCommandBuffers(device, pool, 1, &cmd);
    return ok;
}

void VkTestContext::shutdown() {
    if (allocator.foreignFrees() != 0u) {
        std::cerr << "[vk_test_context] the driver freed " << allocator.foreignFrees()
                  << " pointer(s) the allocation callbacks never returned\n";
    }
    runtime.shutdown();
    cynnl = {};
    shader_library.clear();
    uses_shader_library = false;
    if (device != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(device);
        if (has_dedicated_async_compute && async_command_pool != VK_NULL_HANDLE) {
            vkDestroyCommandPool(device, async_command_pool, allocator.callbacks());
        }
        async_command_pool = VK_NULL_HANDLE;
        if (command_pool != VK_NULL_HANDLE) {
            vkDestroyCommandPool(device, command_pool, allocator.callbacks());
            command_pool = VK_NULL_HANDLE;
        }
        vkDestroyDevice(device, allocator.callbacks());
        device = VK_NULL_HANDLE;
    }
    if (instance != VK_NULL_HANDLE) {
        vkDestroyInstance(instance, allocator.callbacks());
        instance = VK_NULL_HANDLE;
    }
    physical_device = VK_NULL_HANDLE;
    compute_queue = VK_NULL_HANDLE;
    async_compute_queue = VK_NULL_HANDLE;
    has_dedicated_async_compute = false;
}

} // namespace cyntc::test
