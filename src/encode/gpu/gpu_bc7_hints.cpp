#include "trainer_internal.hpp"
#include <cyntc/core/bc7_hints.hpp>

#include <volk.h>
#include "bc7_hints_spv.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace cyntc::detail {

namespace {

struct GpuBc7HintPC {
    uint32_t width;
    uint32_t height;
    uint32_t blocks_x;
    uint32_t blocks_y;
    uint32_t src_channels;
    uint32_t first_channel;
    uint32_t channel_count;
    uint32_t reserved;
};

struct VkBufSimple {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
};

uint32_t findMem(const VkPhysicalDeviceMemoryProperties& mp, uint32_t bits, VkMemoryPropertyFlags req) {
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & req) == req) return i;
    }
    return UINT32_MAX;
}

bool mkBuf(const VolkDeviceTable& dvk, VkDevice dev, const VkPhysicalDeviceMemoryProperties& mp, VkDeviceSize sz,
           VkBufferUsageFlags usage, VkMemoryPropertyFlags flags, VkBufSimple& out) {
    out.size = std::max<VkDeviceSize>(sz, 16);
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = out.size;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (dvk.vkCreateBuffer(dev, &bci, nullptr, &out.buffer) != VK_SUCCESS) return false;
    VkMemoryRequirements mr{};
    dvk.vkGetBufferMemoryRequirements(dev, out.buffer, &mr);
    uint32_t idx = findMem(mp, mr.memoryTypeBits, flags);
    if (idx == UINT32_MAX) idx = findMem(mp, mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
    if (idx == UINT32_MAX) { dvk.vkDestroyBuffer(dev, out.buffer, nullptr); out = {}; return false; }
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = idx;
    if (dvk.vkAllocateMemory(dev, &mai, nullptr, &out.memory) != VK_SUCCESS) {
        dvk.vkDestroyBuffer(dev, out.buffer, nullptr); out = {}; return false;
    }
    dvk.vkBindBufferMemory(dev, out.buffer, out.memory, 0);
    return true;
}

void rmBuf(const VolkDeviceTable& dvk, VkDevice dev, VkBufSimple& b) {
    if (b.buffer) dvk.vkDestroyBuffer(dev, b.buffer, nullptr);
    if (b.memory) dvk.vkFreeMemory(dev, b.memory, nullptr);
    b = {};
}

} // namespace

bool computeBc7HintsGpuVulkan(
    const PreparedTrainingData& prep,
    cyntc::Bc7HintsTable& out_table) {
    if (volkInitialize() != VK_SUCCESS) return false;

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "CyNTC-Bc7Hints";
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VkInstance instance = VK_NULL_HANDLE;
    if (vkCreateInstance(&ici, nullptr, &instance) != VK_SUCCESS) return false;
    volkLoadInstanceOnly(instance);

    uint32_t dc = 0;
    vkEnumeratePhysicalDevices(instance, &dc, nullptr);
    if (dc == 0) { vkDestroyInstance(instance, nullptr); return false; }
    std::vector<VkPhysicalDevice> pds(dc);
    vkEnumeratePhysicalDevices(instance, &dc, pds.data());

    const char* dev_filter = std::getenv("CYNTC_VK_DEVICE");
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    uint32_t qfam = 0;
    int best_score = -1;
    for (auto pd : pds) {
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
        uint32_t qc = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &qc, nullptr);
        std::vector<VkQueueFamilyProperties> qp(qc);
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &qc, qp.data());
        uint32_t cq = UINT32_MAX;
        for (uint32_t i = 0; i < qc; ++i) {
            if (qp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { cq = i; break; }
        }
        if (cq == UINT32_MAX) continue;
        int s = (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) ? 100 : 20;
        if (s > best_score) { best_score = s; phys = pd; qfam = cq; }
    }
    if (phys == VK_NULL_HANDLE) { vkDestroyInstance(instance, nullptr); return false; }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = qfam;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    VkDevice dev = VK_NULL_HANDLE;
    if (vkCreateDevice(phys, &dci, nullptr, &dev) != VK_SUCCESS) {
        vkDestroyInstance(instance, nullptr); return false;
    }
    VolkDeviceTable dvk{};
    volkLoadDeviceTable(&dvk, dev);

    VkQueue queue = VK_NULL_HANDLE;
    dvk.vkGetDeviceQueue(dev, qfam, 0, &queue);
    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);

    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = qfam;
    VkCommandPool pool = VK_NULL_HANDLE;
    dvk.vkCreateCommandPool(dev, &cpci, nullptr, &pool);

    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    dvk.vkAllocateCommandBuffers(dev, &cbai, &cmd);

    VkDescriptorSetLayoutBinding bindings[2]{};
    for (uint32_t i = 0; i < 2; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dslci.bindingCount = 2;
    dslci.pBindings = bindings;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    dvk.vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &dsl);

    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(GpuBc7HintPC)};
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &dsl;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    VkPipelineLayout pl = VK_NULL_HANDLE;
    dvk.vkCreatePipelineLayout(dev, &plci, nullptr, &pl);

    const auto spv = cyntc::shaders::getBc7HintsSpv();
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize = spv.size_bytes();
    smci.pCode = spv.data();
    VkShaderModule sm = VK_NULL_HANDLE;
    dvk.vkCreateShaderModule(dev, &smci, nullptr, &sm);

    VkComputePipelineCreateInfo cp{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cp.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cp.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cp.stage.module = sm;
    cp.stage.pName = "mainBc7Hints";
    cp.layout = pl;
    VkPipeline pipe = VK_NULL_HANDLE;
    dvk.vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cp, nullptr, &pipe);

    VkDescriptorPoolSize dps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 1;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &dps;
    VkDescriptorPool dpool = VK_NULL_HANDLE;
    dvk.vkCreateDescriptorPool(dev, &dpci, nullptr, &dpool);

    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = dpool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &dsl;
    VkDescriptorSet ds = VK_NULL_HANDLE;
    dvk.vkAllocateDescriptorSets(dev, &dsai, &ds);

    const auto host_flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const uint32_t max_blocks = ((prep.width + 3u) / 4u) * ((prep.height + 3u) / 4u);

    VkBufSimple b_src{}, b_out{};
    bool ok = mkBuf(dvk, dev, mp, prep.target_pixels.size() * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_flags, b_src) &&
              mkBuf(dvk, dev, mp, static_cast<VkDeviceSize>(max_blocks) * sizeof(uint32_t), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_flags, b_out);

    if (ok && pipe != VK_NULL_HANDLE) {
        out_table.entries.clear();
        out_table.payload.clear();

        for (size_t ti = 0; ti < prep.texture_descs.size(); ++ti) {
            const auto& td = prep.texture_descs[ti];
            if (static_cast<DesktopFormat>(td.desktop_format) != DesktopFormat::BC7) continue;
            for (uint32_t m = 0; m < prep.num_mips; ++m) {
                const auto& mi = prep.mips[m];
                const uint32_t bx = (mi.width + 3u) / 4u;
                const uint32_t by = (mi.height + 3u) / 4u;
                const size_t mip_floats = static_cast<size_t>(mi.width) * mi.height * prep.num_channels;

                void* p_src = nullptr;
                dvk.vkMapMemory(dev, b_src.memory, 0, mip_floats * sizeof(float), 0, &p_src);
                std::memcpy(p_src, prep.target_pixels.data() + mi.target_float_offset, mip_floats * sizeof(float));
                dvk.vkUnmapMemory(dev, b_src.memory);

                VkDescriptorBufferInfo dbis[2] = {
                    {b_src.buffer, 0, VK_WHOLE_SIZE},
                    {b_out.buffer, 0, VK_WHOLE_SIZE},
                };
                VkWriteDescriptorSet ws[2]{};
                for (uint32_t i = 0; i < 2; ++i) {
                    ws[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                    ws[i].dstSet = ds;
                    ws[i].dstBinding = i;
                    ws[i].descriptorCount = 1;
                    ws[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                    ws[i].pBufferInfo = &dbis[i];
                }
                dvk.vkUpdateDescriptorSets(dev, 2, ws, 0, nullptr);

                GpuBc7HintPC pc{};
                pc.width = mi.width;
                pc.height = mi.height;
                pc.blocks_x = bx;
                pc.blocks_y = by;
                pc.src_channels = prep.num_channels;
                pc.first_channel = td.first_channel;
                pc.channel_count = td.channel_count;

                VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                dvk.vkBeginCommandBuffer(cmd, &bi);
                dvk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
                dvk.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, nullptr);
                dvk.vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                dvk.vkCmdDispatch(cmd, (bx + 7u) / 8u, (by + 7u) / 8u, 1u);
                dvk.vkEndCommandBuffer(cmd);

                VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                si.commandBufferCount = 1;
                si.pCommandBuffers = &cmd;
                dvk.vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE);
                dvk.vkQueueWaitIdle(queue);

                const uint32_t num_blk = bx * by;
                std::vector<uint32_t> tmp(num_blk);
                void* p_out = nullptr;
                dvk.vkMapMemory(dev, b_out.memory, 0, num_blk * sizeof(uint32_t), 0, &p_out);
                std::memcpy(tmp.data(), p_out, num_blk * sizeof(uint32_t));
                dvk.vkUnmapMemory(dev, b_out.memory);

                const uint32_t aligned_off = alignUp(static_cast<uint32_t>(out_table.payload.size()), kSectionAlign);
                out_table.payload.resize(aligned_off + num_blk, 0u);
                for (uint32_t i = 0; i < num_blk; ++i) {
                    out_table.payload[aligned_off + i] = static_cast<uint8_t>(tmp[i] & 0xFFu);
                }

                CntcBc7HintEntry entry{};
                entry.texture_index = static_cast<uint16_t>(ti);
                entry.mip_level = static_cast<uint16_t>(m);
                entry.blocks_x = bx;
                entry.blocks_y = by;
                entry.byte_offset = aligned_off;
                out_table.entries.push_back(entry);
            }
        }
    } else {
        ok = false;
    }

    rmBuf(dvk, dev, b_src);
    rmBuf(dvk, dev, b_out);
    dvk.vkDestroyPipeline(dev, pipe, nullptr);
    dvk.vkDestroyShaderModule(dev, sm, nullptr);
    dvk.vkDestroyPipelineLayout(dev, pl, nullptr);
    dvk.vkDestroyDescriptorPool(dev, dpool, nullptr);
    dvk.vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
    dvk.vkDestroyCommandPool(dev, pool, nullptr);
    dvk.vkDestroyDevice(dev, nullptr);
    vkDestroyInstance(instance, nullptr);
    return ok;
}

} // namespace cyntc::detail
