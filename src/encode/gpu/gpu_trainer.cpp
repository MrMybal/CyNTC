#include "trainer_internal.hpp"
#include <cyntc/core/decoder_cpu.hpp>

#include <volk.h>
#include "train_step_spv.hpp"
#include "train_adam_spv.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <numbers>
#include <vector>

namespace cyntc::detail {

namespace {

struct GpuTrainPushConstants {
    uint32_t batch_size;
    uint32_t step_index;
    uint32_t seed;
    uint32_t qat_enabled;
    uint32_t num_mips;
    uint32_t num_channels;
    uint32_t grid0_channels;
    uint32_t grid1_channels;
    uint32_t pos_dims;
    uint32_t num_layers;
    uint32_t activation;
    uint32_t base_width;
    uint32_t base_height;
    uint32_t layer_dims_0;
    uint32_t layer_dims_1;
    uint32_t layer_dims_2;
    uint32_t layer_dims_3;
    uint32_t layer_dims_4;
    float    latent_quant_scale;
    float    act_quant_scale;
};

struct GpuTrainMipInfo {
    uint32_t width;
    uint32_t height;
    uint32_t target_float_offset;
    uint32_t g0_width;
    uint32_t g0_height;
    uint32_t g0_float_offset;
    uint32_t g1_width;
    uint32_t g1_height;
    uint32_t g1_float_offset;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

struct GpuTrainLayerOffsets {
    uint32_t w_offset;
    uint32_t b_offset;
    uint32_t in_dim;
    uint32_t out_dim;
};

struct GpuAdamPushConstants {
    uint32_t count;
    float    lr;
    float    beta1;
    float    beta2;
    float    eps;
    float    inv_bc1;
    float    inv_bc2;
    float    weight_decay;
    float    clamp_abs;
    uint32_t zero_grad;
};

struct VkBuf {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
};

uint32_t findMemoryType(
    const VkPhysicalDeviceMemoryProperties& mem_props,
    uint32_t type_bits,
    VkMemoryPropertyFlags required) {
    for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) && (mem_props.memoryTypes[i].propertyFlags & required) == required) {
            return i;
        }
    }
    return UINT32_MAX;
}

bool createBuffer(
    const VolkDeviceTable& dvk,
    VkDevice device,
    const VkPhysicalDeviceMemoryProperties& mem_props,
    VkDeviceSize size,
    VkBufferUsageFlags usage,
    VkMemoryPropertyFlags mem_flags,
    VkBuf& out_buf) {
    out_buf.size = std::max<VkDeviceSize>(size, 16);
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = out_buf.size;
    bi.usage = usage;
    bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (dvk.vkCreateBuffer(device, &bi, nullptr, &out_buf.buffer) != VK_SUCCESS) {
        return false;
    }

    VkMemoryRequirements req{};
    dvk.vkGetBufferMemoryRequirements(device, out_buf.buffer, &req);
    uint32_t mem_idx = findMemoryType(mem_props, req.memoryTypeBits, mem_flags);
    if (mem_idx == UINT32_MAX) {
        // Fallback to any host-visible memory if device-local not found
        mem_idx = findMemoryType(mem_props, req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
    }
    if (mem_idx == UINT32_MAX) {
        dvk.vkDestroyBuffer(device, out_buf.buffer, nullptr);
        out_buf.buffer = VK_NULL_HANDLE;
        return false;
    }

    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = mem_idx;
    if (dvk.vkAllocateMemory(device, &ai, nullptr, &out_buf.memory) != VK_SUCCESS) {
        dvk.vkDestroyBuffer(device, out_buf.buffer, nullptr);
        out_buf.buffer = VK_NULL_HANDLE;
        return false;
    }
    if (dvk.vkBindBufferMemory(device, out_buf.buffer, out_buf.memory, 0) != VK_SUCCESS) {
        dvk.vkFreeMemory(device, out_buf.memory, nullptr);
        dvk.vkDestroyBuffer(device, out_buf.buffer, nullptr);
        out_buf.memory = VK_NULL_HANDLE;
        out_buf.buffer = VK_NULL_HANDLE;
        return false;
    }
    return true;
}

void destroyBuffer(const VolkDeviceTable& dvk, VkDevice device, VkBuf& buf) {
    if (buf.buffer != VK_NULL_HANDLE) dvk.vkDestroyBuffer(device, buf.buffer, nullptr);
    if (buf.memory != VK_NULL_HANDLE) dvk.vkFreeMemory(device, buf.memory, nullptr);
    buf = {};
}

bool pickComputeDevice(VkInstance instance, VkPhysicalDevice& out_pd, uint32_t& out_qfam, std::string& out_name) {
    uint32_t count = 0;
    if (vkEnumeratePhysicalDevices(instance, &count, nullptr) != VK_SUCCESS || count == 0) {
        return false;
    }
    std::vector<VkPhysicalDevice> devices(count);
    vkEnumeratePhysicalDevices(instance, &count, devices.data());

    const char* dev_filter = std::getenv("CYNTC_VK_DEVICE");
    int best_score = -1;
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

} // namespace

bool probeGpuVulkanDevice(std::string* out_device_name) {
    if (volkInitialize() != VK_SUCCESS) {
        return false;
    }
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "CyNTC-Probe";
    app.apiVersion = VK_API_VERSION_1_3;

    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VkInstance instance = VK_NULL_HANDLE;
    if (vkCreateInstance(&ici, nullptr, &instance) != VK_SUCCESS) {
        return false;
    }
    volkLoadInstanceOnly(instance);

    VkPhysicalDevice pd = VK_NULL_HANDLE;
    uint32_t qfam = 0;
    std::string name;
    const bool found = pickComputeDevice(instance, pd, qfam, name);
    vkDestroyInstance(instance, nullptr);

    if (found && out_device_name) {
        *out_device_name = name;
    }
    return found;
}

TrainedParams trainOnGpuVulkan(const PreparedTrainingData& prep) {
    TrainedParams out{};

    if (volkInitialize() != VK_SUCCESS) {
        out.error = "Failed to initialize Vulkan loader (volk)";
        return out;
    }

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "CyNTC-GpuTrainer";
    app.apiVersion = VK_API_VERSION_1_3;

    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;

    VkInstance instance = VK_NULL_HANDLE;
    if (vkCreateInstance(&ici, nullptr, &instance) != VK_SUCCESS) {
        out.error = "vkCreateInstance failed";
        return out;
    }
    volkLoadInstanceOnly(instance);

    VkPhysicalDevice phys_dev = VK_NULL_HANDLE;
    uint32_t qfam = 0;
    if (!pickComputeDevice(instance, phys_dev, qfam, out.device_name)) {
        vkDestroyInstance(instance, nullptr);
        out.error = "No Vulkan 1.2+ compute device found";
        return out;
    }

    const float qprio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = qfam;
    qci.queueCount = 1;
    qci.pQueuePriorities = &qprio;

    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;

    VkDevice device = VK_NULL_HANDLE;
    if (vkCreateDevice(phys_dev, &dci, nullptr, &device) != VK_SUCCESS) {
        vkDestroyInstance(instance, nullptr);
        out.error = "vkCreateDevice failed";
        return out;
    }
    VolkDeviceTable dvk{};
    volkLoadDeviceTable(&dvk, device);

    VkQueue queue = VK_NULL_HANDLE;
    dvk.vkGetDeviceQueue(device, qfam, 0, &queue);

    VkPhysicalDeviceMemoryProperties mem_props{};
    vkGetPhysicalDeviceMemoryProperties(phys_dev, &mem_props);

    // Initialize master weights deterministically (identical to CPU backend)
    initializeMasterParams(prep, out.latent_params, out.mlp_params);

    std::vector<GpuTrainMipInfo> mip_infos(prep.num_mips);
    for (uint32_t m = 0; m < prep.num_mips; ++m) {
        mip_infos[m].width = prep.mips[m].width;
        mip_infos[m].height = prep.mips[m].height;
        mip_infos[m].target_float_offset = prep.mips[m].target_float_offset;
        mip_infos[m].g0_width = prep.mips[m].g0_width;
        mip_infos[m].g0_height = prep.mips[m].g0_height;
        mip_infos[m].g0_float_offset = prep.mips[m].g0_float_offset;
        mip_infos[m].g1_width = prep.mips[m].g1_width;
        mip_infos[m].g1_height = prep.mips[m].g1_height;
        mip_infos[m].g1_float_offset = prep.mips[m].g1_float_offset;
    }

    std::vector<GpuTrainLayerOffsets> layer_offs(prep.num_layers);
    for (uint32_t l = 0; l < prep.num_layers; ++l) {
        layer_offs[l].w_offset = prep.layers[l].w_offset;
        layer_offs[l].b_offset = prep.layers[l].b_offset;
        layer_offs[l].in_dim = prep.layers[l].in_dim;
        layer_offs[l].out_dim = prep.layers[l].out_dim;
    }

    // Create command pool
    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = qfam;
    VkCommandPool cmd_pool = VK_NULL_HANDLE;
    dvk.vkCreateCommandPool(device, &cpci, nullptr, &cmd_pool);

    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = cmd_pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    dvk.vkAllocateCommandBuffers(device, &cbai, &cmd);

    const auto dev_flags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    const auto host_flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const auto ssbo_usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;

    VkBuf b_mip_info{}, b_layer_off{}, b_targets{}, b_ch_weights{};
    VkBuf b_lat_params{}, b_mlp_params{}, b_lat_grads{}, b_mlp_grads{}, b_loss{};
    VkBuf b_lat_m{}, b_lat_v{}, b_mlp_m{}, b_mlp_v{};

    auto uploadToDevice = [&](VkBuf& dst, const void* src_data, VkDeviceSize sz) -> bool {
        if (!createBuffer(dvk, device, mem_props, sz, ssbo_usage, dev_flags, dst)) return false;
        VkBuf staging{};
        if (!createBuffer(dvk, device, mem_props, sz, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, host_flags, staging)) return false;
        void* mapped = nullptr;
        dvk.vkMapMemory(device, staging.memory, 0, sz, 0, &mapped);
        if (src_data) {
            std::memcpy(mapped, src_data, static_cast<size_t>(sz));
        } else {
            std::memset(mapped, 0, static_cast<size_t>(sz));
        }
        dvk.vkUnmapMemory(device, staging.memory);

        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        dvk.vkBeginCommandBuffer(cmd, &bi);
        VkBufferCopy copy{0, 0, sz};
        dvk.vkCmdCopyBuffer(cmd, staging.buffer, dst.buffer, 1, &copy);
        dvk.vkEndCommandBuffer(cmd);

        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        dvk.vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
        dvk.vkQueueWaitIdle(queue);
        destroyBuffer(dvk, device, staging);
        return true;
    };

    auto downloadFromDevice = [&](const VkBuf& src, void* dst_data, VkDeviceSize sz) -> bool {
        VkBuf staging{};
        if (!createBuffer(dvk, device, mem_props, sz, VK_BUFFER_USAGE_TRANSFER_DST_BIT, host_flags, staging)) return false;
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        dvk.vkBeginCommandBuffer(cmd, &bi);
        VkBufferCopy copy{0, 0, sz};
        dvk.vkCmdCopyBuffer(cmd, src.buffer, staging.buffer, 1, &copy);
        dvk.vkEndCommandBuffer(cmd);

        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        dvk.vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
        dvk.vkQueueWaitIdle(queue);

        void* mapped = nullptr;
        dvk.vkMapMemory(device, staging.memory, 0, sz, 0, &mapped);
        std::memcpy(dst_data, mapped, static_cast<size_t>(sz));
        dvk.vkUnmapMemory(device, staging.memory);
        destroyBuffer(dvk, device, staging);
        return true;
    };

    const VkDeviceSize lat_bytes = static_cast<VkDeviceSize>(prep.total_latent_floats) * sizeof(float);
    const VkDeviceSize mlp_bytes = static_cast<VkDeviceSize>(prep.total_mlp_floats) * sizeof(float);

    bool ok = true;
    ok = ok && uploadToDevice(b_mip_info, mip_infos.data(), mip_infos.size() * sizeof(GpuTrainMipInfo));
    ok = ok && uploadToDevice(b_layer_off, layer_offs.data(), layer_offs.size() * sizeof(GpuTrainLayerOffsets));
    ok = ok && uploadToDevice(b_targets, prep.target_pixels.data(), prep.target_pixels.size() * sizeof(float));
    ok = ok && uploadToDevice(b_ch_weights, prep.channel_weights.data(), prep.channel_weights.size() * sizeof(float));
    ok = ok && uploadToDevice(b_lat_params, out.latent_params.data(), lat_bytes);
    ok = ok && uploadToDevice(b_mlp_params, out.mlp_params.data(), mlp_bytes);
    ok = ok && uploadToDevice(b_lat_grads, nullptr, lat_bytes);
    ok = ok && uploadToDevice(b_mlp_grads, nullptr, mlp_bytes);
    ok = ok && uploadToDevice(b_loss, nullptr, 16);
    ok = ok && uploadToDevice(b_lat_m, nullptr, lat_bytes);
    ok = ok && uploadToDevice(b_lat_v, nullptr, lat_bytes);
    ok = ok && uploadToDevice(b_mlp_m, nullptr, mlp_bytes);
    ok = ok && uploadToDevice(b_mlp_v, nullptr, mlp_bytes);

    auto createShader = [&](std::span<const uint32_t> spv) -> VkShaderModule {
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = spv.size_bytes();
        smci.pCode = spv.data();
        VkShaderModule sm = VK_NULL_HANDLE;
        dvk.vkCreateShaderModule(device, &smci, nullptr, &sm);
        return sm;
    };

    VkShaderModule sm_train = createShader(cyntc::shaders::getTrainStepSpv());
    VkShaderModule sm_adam  = createShader(cyntc::shaders::getTrainAdamSpv());

    auto createStorageSetLayout = [&](uint32_t count) -> VkDescriptorSetLayout {
        std::vector<VkDescriptorSetLayoutBinding> b(count);
        for (uint32_t i = 0; i < count; ++i) {
            b[i].binding = i;
            b[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            b[i].descriptorCount = 1;
            b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        ci.bindingCount = count;
        ci.pBindings = b.data();
        VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
        dvk.vkCreateDescriptorSetLayout(device, &ci, nullptr, &dsl);
        return dsl;
    };

    VkDescriptorSetLayout dsl_train = createStorageSetLayout(9);
    VkDescriptorSetLayout dsl_adam  = createStorageSetLayout(4);

    auto createPipeLayout = [&](VkDescriptorSetLayout dsl, uint32_t pc_size) -> VkPipelineLayout {
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_size};
        VkPipelineLayoutCreateInfo ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        ci.setLayoutCount = 1;
        ci.pSetLayouts = &dsl;
        ci.pushConstantRangeCount = 1;
        ci.pPushConstantRanges = &pcr;
        VkPipelineLayout pl = VK_NULL_HANDLE;
        dvk.vkCreatePipelineLayout(device, &ci, nullptr, &pl);
        return pl;
    };

    VkPipelineLayout pl_train = createPipeLayout(dsl_train, sizeof(GpuTrainPushConstants));
    VkPipelineLayout pl_adam  = createPipeLayout(dsl_adam, sizeof(GpuAdamPushConstants));

    auto createComputePipe = [&](VkShaderModule sm, const char* entry, VkPipelineLayout pl) -> VkPipeline {
        VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.module = sm;
        ci.stage.pName = entry;
        ci.layout = pl;
        VkPipeline p = VK_NULL_HANDLE;
        dvk.vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &ci, nullptr, &p);
        return p;
    };

    VkPipeline pipe_train = createComputePipe(sm_train, "mainTrainStep", pl_train);
    VkPipeline pipe_adam  = createComputePipe(sm_adam, "mainAdamUpdate", pl_adam);

    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 9 + 4 + 4};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 3;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &dps;
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    dvk.vkCreateDescriptorPool(device, &dpci, nullptr, &dpool);

    VkDescriptorSetLayout layouts[3] = {dsl_train, dsl_adam, dsl_adam};
    VkDescriptorSet sets[3]{};
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = dpool;
    dsai.descriptorSetCount = 3;
    dsai.pSetLayouts = layouts;
    dvk.vkAllocateDescriptorSets(device, &dsai, sets);

    auto writeSet = [&](VkDescriptorSet ds, const std::vector<VkBuf*>& bufs) {
        std::vector<VkDescriptorBufferInfo> infos(bufs.size());
        std::vector<VkWriteDescriptorSet> writes(bufs.size());
        for (size_t i = 0; i < bufs.size(); ++i) {
            infos[i] = {bufs[i]->buffer, 0, VK_WHOLE_SIZE};
            writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            writes[i].dstSet = ds;
            writes[i].dstBinding = static_cast<uint32_t>(i);
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &infos[i];
        }
        dvk.vkUpdateDescriptorSets(device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
    };

    writeSet(sets[0], {&b_mip_info, &b_layer_off, &b_targets, &b_ch_weights,
                       &b_lat_params, &b_mlp_params, &b_lat_grads, &b_mlp_grads, &b_loss});
    writeSet(sets[1], {&b_lat_params, &b_lat_grads, &b_lat_m, &b_lat_v});
    writeSet(sets[2], {&b_mlp_params, &b_mlp_grads, &b_mlp_m, &b_mlp_v});

    if (ok && pipe_train != VK_NULL_HANDLE && pipe_adam != VK_NULL_HANDLE) {
        const uint32_t num_steps = prep.config.num_steps;
        const uint32_t batch_size = prep.config.batch_size;
        const uint32_t qat_start = static_cast<uint32_t>(static_cast<float>(num_steps) * prep.config.qat_start_fraction);
        const uint32_t train_groups = (batch_size + 31u) / 32u;
        const uint32_t lat_groups = (prep.total_latent_floats + 255u) / 256u;
        const uint32_t mlp_groups = (prep.total_mlp_floats + 255u) / 256u;

        const float beta1 = 0.9f;
        const float beta2 = 0.999f;
        const float eps = 1e-8f;
        const uint32_t chunk_steps = 64u;

        VkMemoryBarrier compute_barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        compute_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        compute_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;

        for (uint32_t s0 = 0; s0 < num_steps; s0 += chunk_steps) {
            const uint32_t s1 = std::min(num_steps, s0 + chunk_steps);
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            dvk.vkBeginCommandBuffer(cmd, &bi);

            for (uint32_t step = s0; step < s1; ++step) {
                if (step + 1u == num_steps) {
                    dvk.vkCmdFillBuffer(cmd, b_loss.buffer, 0, 16, 0);
                    dvk.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                             0, 1, &compute_barrier, 0, nullptr, 0, nullptr);
                }

                GpuTrainPushConstants tpc{};
                tpc.batch_size = batch_size;
                tpc.step_index = step;
                tpc.seed = prep.config.seed;
                tpc.qat_enabled = (step >= qat_start) ? 1u : 0u;
                tpc.num_mips = prep.num_mips;
                tpc.num_channels = prep.num_channels;
                tpc.grid0_channels = prep.config.grid0_channels;
                tpc.grid1_channels = prep.config.grid1_channels;
                tpc.pos_dims = prep.config.pos_encoding_dims;
                tpc.num_layers = prep.num_layers;
                tpc.activation = static_cast<uint32_t>(prep.config.activation) | (prep.is_cluster_mode ? 0x10000u : 0u);
                tpc.base_width = prep.width;
                tpc.base_height = prep.height;
                tpc.layer_dims_0 = prep.layer_dims[0];
                tpc.layer_dims_1 = prep.layer_dims[1];
                tpc.layer_dims_2 = prep.layer_dims[2];
                tpc.layer_dims_3 = prep.layer_dims[3];
                tpc.layer_dims_4 = prep.layer_dims[4];
                tpc.latent_quant_scale = 1.0f / 127.0f;
                tpc.act_quant_scale = 4.0f / 127.0f;

                dvk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_train);
                dvk.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_train, 0, 1, &sets[0], 0, nullptr);
                dvk.vkCmdPushConstants(cmd, pl_train, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(tpc), &tpc);
                dvk.vkCmdDispatch(cmd, train_groups, 1, 1);

                dvk.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                         0, 1, &compute_barrier, 0, nullptr, 0, nullptr);

                const float progress = static_cast<float>(step) / static_cast<float>(std::max(1u, num_steps - 1u));
                const float cos_mult = 0.05f + 0.95f * 0.5f * (1.0f + std::cos(std::numbers::pi_v<float> * progress));
                const float inv_bc1 = 1.0f / (1.0f - std::pow(beta1, static_cast<float>(step + 1u)));
                const float inv_bc2 = 1.0f / (1.0f - std::pow(beta2, static_cast<float>(step + 1u)));

                dvk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_adam);

                GpuAdamPushConstants apc_lat{};
                apc_lat.count = prep.total_latent_floats;
                apc_lat.lr = prep.config.lr_latent * cos_mult;
                apc_lat.beta1 = beta1;
                apc_lat.beta2 = beta2;
                apc_lat.eps = eps;
                apc_lat.inv_bc1 = inv_bc1;
                apc_lat.inv_bc2 = inv_bc2;
                apc_lat.weight_decay = 0.0f;
                apc_lat.clamp_abs = 1.0f;
                apc_lat.zero_grad = 1u;

                dvk.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_adam, 0, 1, &sets[1], 0, nullptr);
                dvk.vkCmdPushConstants(cmd, pl_adam, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(apc_lat), &apc_lat);
                dvk.vkCmdDispatch(cmd, lat_groups, 1, 1);

                GpuAdamPushConstants apc_mlp = apc_lat;
                apc_mlp.count = prep.total_mlp_floats;
                apc_mlp.lr = prep.config.lr_mlp * cos_mult;
                apc_mlp.clamp_abs = 0.0f;

                dvk.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl_adam, 0, 1, &sets[2], 0, nullptr);
                dvk.vkCmdPushConstants(cmd, pl_adam, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(apc_mlp), &apc_mlp);
                dvk.vkCmdDispatch(cmd, mlp_groups, 1, 1);

                dvk.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                         0, 1, &compute_barrier, 0, nullptr, 0, nullptr);
            }

            dvk.vkEndCommandBuffer(cmd);
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            si.commandBufferCount = 1;
            si.pCommandBuffers = &cmd;
            dvk.vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
            dvk.vkQueueWaitIdle(queue);
        }

        downloadFromDevice(b_lat_params, out.latent_params.data(), lat_bytes);
        downloadFromDevice(b_mlp_params, out.mlp_params.data(), mlp_bytes);
        float final_loss_f = 0.0f;
        downloadFromDevice(b_loss, &final_loss_f, sizeof(float));
        out.final_loss = static_cast<double>(final_loss_f);

        out.layer_act_scales[0] = 1.0f / 127.0f;
        for (uint32_t l = 1; l < prep.num_layers; ++l) {
            out.layer_act_scales[l] = 4.0f / 127.0f;
        }
        out.ok = true;
    } else {
        out.error = "Failed to initialize Vulkan GPU trainer resources or compute pipelines";
    }

    dvk.vkDestroyPipeline(device, pipe_train, nullptr);
    dvk.vkDestroyPipeline(device, pipe_adam, nullptr);
    dvk.vkDestroyPipelineLayout(device, pl_train, nullptr);
    dvk.vkDestroyPipelineLayout(device, pl_adam, nullptr);
    dvk.vkDestroyDescriptorPool(device, dpool, nullptr);
    dvk.vkDestroyDescriptorSetLayout(device, dsl_train, nullptr);
    dvk.vkDestroyDescriptorSetLayout(device, dsl_adam, nullptr);
    dvk.vkDestroyShaderModule(device, sm_train, nullptr);
    dvk.vkDestroyShaderModule(device, sm_adam, nullptr);

    destroyBuffer(dvk, device, b_mip_info);
    destroyBuffer(dvk, device, b_layer_off);
    destroyBuffer(dvk, device, b_targets);
    destroyBuffer(dvk, device, b_ch_weights);
    destroyBuffer(dvk, device, b_lat_params);
    destroyBuffer(dvk, device, b_mlp_params);
    destroyBuffer(dvk, device, b_lat_grads);
    destroyBuffer(dvk, device, b_mlp_grads);
    destroyBuffer(dvk, device, b_loss);
    destroyBuffer(dvk, device, b_lat_m);
    destroyBuffer(dvk, device, b_lat_v);
    destroyBuffer(dvk, device, b_mlp_m);
    destroyBuffer(dvk, device, b_mlp_v);

    dvk.vkDestroyCommandPool(device, cmd_pool, nullptr);
    dvk.vkDestroyDevice(device, nullptr);
    vkDestroyInstance(instance, nullptr);

    return out;
}

} // namespace cyntc::detail
