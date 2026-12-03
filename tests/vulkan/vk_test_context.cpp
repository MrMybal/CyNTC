#include "vk_test_context.hpp"

#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>

namespace cyntc::test {

VkTestContext::~VkTestContext() {
    shutdown();
}

bool VkTestContext::init(std::string* out_error) {
    shutdown();
    if (volkInitialize() != VK_SUCCESS) {
        if (out_error) *out_error = "volkInitialize failed (no Vulkan loader present)";
        return false;
    }

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "CyNTC-VulkanTests";
    app.apiVersion = VK_API_VERSION_1_3;

    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    if (vkCreateInstance(&ici, nullptr, &instance) != VK_SUCCESS) {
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

    // Enable exactly what CyNNL 0.3 + the CyNTC runtime need (and the device supports), then tell
    // the runtime what was enabled so its capabilities match the device actually created.
    auto req_res = cyntc::runtime::queryRuntimeDeviceRequirements(instance, physical_device, {}, vkGetInstanceProcAddr);
    if (!req_res.ok()) {
        if (out_error) *out_error = "queryRuntimeDeviceRequirements failed: " + req_res.status().message;
        shutdown();
        return false;
    }
    cynnl::vk::DeviceRequirements req = req_res.value();
    if (!req.usable()) {
        if (out_error) {
            *out_error = "Device lacks features required by CyNNL:";
            for (const auto& m : req.missingRequired) *out_error += " " + m;
        }
        shutdown();
        return false;
    }
    void* feature_chain = req.featureChain();
    const bool enable_cm = req.useCoopMat;
    const bool enable_cv = req.useCoopVec;
    const bool enable_bda = (req.features12.bufferDeviceAddress == VK_TRUE);
    const bool enable_sgsc = (req.features13.subgroupSizeControl == VK_TRUE) &&
                             (req.features13.computeFullSubgroups == VK_TRUE);

    const float prio = 1.0f;
    std::vector<VkDeviceQueueCreateInfo> qcis;
    {
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qci.queueFamilyIndex = compute_queue_family;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        qcis.push_back(qci);
    }
    if (has_dedicated_async_compute) {
        VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qci.queueFamilyIndex = async_queue_family;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        qcis.push_back(qci);
    }

    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = feature_chain;
    dci.queueCreateInfoCount = static_cast<uint32_t>(qcis.size());
    dci.pQueueCreateInfos = qcis.data();
    dci.enabledExtensionCount = static_cast<uint32_t>(req.extensions.size());
    dci.ppEnabledExtensionNames = req.extensions.data();

    if (vkCreateDevice(physical_device, &dci, nullptr, &device) != VK_SUCCESS) {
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

    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = compute_queue_family;
    if (vkCreateCommandPool(device, &cpci, nullptr, &command_pool) != VK_SUCCESS) {
        if (out_error) *out_error = "vkCreateCommandPool failed";
        shutdown();
        return false;
    }

    if (has_dedicated_async_compute) {
        VkCommandPoolCreateInfo acpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        acpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        acpci.queueFamilyIndex = async_queue_family;
        if (vkCreateCommandPool(device, &acpci, nullptr, &async_command_pool) != VK_SUCCESS) {
            if (out_error) *out_error = "vkCreateCommandPool (async) failed";
            shutdown();
            return false;
        }
    } else {
        async_command_pool = command_pool;
    }

    cyntc::runtime::RuntimeCreateInfo rci{};
    rci.instance = instance;
    rci.physical_device = physical_device;
    rci.device = device;
    rci.get_instance_proc_addr = vkGetInstanceProcAddr;
    rci.get_device_proc_addr = vkGetDeviceProcAddr;
    rci.compute_queue_family = compute_queue_family;
    rci.enabled_feature_chain = feature_chain;
    rci.enabled_extension_names = req.extensions.data();
    rci.enabled_extension_count = static_cast<uint32_t>(req.extensions.size());
    rci.enable_coop_matrix = enable_cm;
    rci.enable_coop_vector = enable_cv;
    rci.enable_subgroup_size_control = enable_sgsc;
    rci.enable_buffer_device_address = enable_bda;
    if (!runtime.init(rci, out_error)) {
        shutdown();
        return false;
    }
    return true;
}

void VkTestContext::shutdown() {
    runtime.shutdown();
    if (device != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(device);
        if (has_dedicated_async_compute && async_command_pool != VK_NULL_HANDLE) {
            vkDestroyCommandPool(device, async_command_pool, nullptr);
        }
        async_command_pool = VK_NULL_HANDLE;
        if (command_pool != VK_NULL_HANDLE) {
            vkDestroyCommandPool(device, command_pool, nullptr);
            command_pool = VK_NULL_HANDLE;
        }
        vkDestroyDevice(device, nullptr);
        device = VK_NULL_HANDLE;
    }
    if (instance != VK_NULL_HANDLE) {
        vkDestroyInstance(instance, nullptr);
        instance = VK_NULL_HANDLE;
    }
    physical_device = VK_NULL_HANDLE;
    compute_queue = VK_NULL_HANDLE;
    async_compute_queue = VK_NULL_HANDLE;
    has_dedicated_async_compute = false;
}

} // namespace cyntc::test
