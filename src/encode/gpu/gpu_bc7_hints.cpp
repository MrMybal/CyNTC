#include "trainer_internal.hpp"
#include <cyntc/core/bc7_hints.hpp>

#include <cynnl/vk/buffer.hpp>
#include <cynnl/vk/context.hpp>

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
        if (props.apiVersion < VK_API_VERSION_1_3) continue;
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

    VkPhysicalDeviceVulkan13Features feat13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    feat13.synchronization2 = VK_TRUE;

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = qfam;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &feat13;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    VkDevice dev = VK_NULL_HANDLE;
    if (vkCreateDevice(phys, &dci, nullptr, &dev) != VK_SUCCESS) {
        vkDestroyInstance(instance, nullptr); return false;
    }

    cynnl::vk::ExternalVkContext ext_ctx{instance, phys, dev, qfam, vkGetInstanceProcAddr};
    auto ctx_res = cynnl::vk::VkContext::create(ext_ctx);
    if (!ctx_res.ok()) {
        vkDestroyDevice(dev, nullptr);
        vkDestroyInstance(instance, nullptr);
        return false;
    }
    const cynnl::vk::VkContext& ctx = ctx_res.value();
    const auto& dvk = ctx.table();

    VkQueue queue = VK_NULL_HANDLE;
    dvk.vkGetDeviceQueue(dev, qfam, 0, &queue);

    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = qfam;
    VkCommandPool pool = VK_NULL_HANDLE;
    dvk.vkCreateCommandPool(dev, &cpci, nullptr, &pool);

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
    out_table.entries.clear();
    out_table.payload.clear();

    bool ok = (pipe != VK_NULL_HANDLE);
    for (uint32_t ti = 0; ok && ti < prep.texture_descs.size(); ++ti) {
        const auto& td = prep.texture_descs[ti];
        if (static_cast<DesktopFormat>(td.desktop_format) != DesktopFormat::BC7) continue;

        for (uint32_t m = 0; ok && m < prep.num_mips; ++m) {
            const auto& mi = prep.mips[m];
            const uint32_t bx = (mi.width + 3u) / 4u;
            const uint32_t by = (mi.height + 3u) / 4u;
            const uint32_t num_blocks = bx * by;
            const uint32_t words = (num_blocks + 3u) / 4u;

            const VkDeviceSize src_bytes = static_cast<VkDeviceSize>(mi.width) * mi.height * prep.num_channels * sizeof(float);
            const VkDeviceSize dst_bytes = static_cast<VkDeviceSize>(words) * sizeof(uint32_t);

            auto src_r = cynnl::vk::GpuBuffer::create(ctx, src_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_flags);
            auto dst_r = cynnl::vk::GpuBuffer::create(ctx, dst_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_flags);
            if (!src_r.ok() || !dst_r.ok()) {
                ok = false;
                break;
            }
            auto src_buf = std::move(src_r.value());
            auto dst_buf = std::move(dst_r.value());

            src_buf.uploadHost(prep.target_pixels.data() + mi.target_float_offset, src_bytes);

            VkDescriptorBufferInfo bis[2] = {
                {src_buf.handle(), 0, VK_WHOLE_SIZE},
                {dst_buf.handle(), 0, VK_WHOLE_SIZE},
            };
            VkWriteDescriptorSet ws[2]{};
            for (uint32_t i = 0; i < 2; ++i) {
                ws[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                ws[i].dstSet = ds;
                ws[i].dstBinding = i;
                ws[i].descriptorCount = 1;
                ws[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                ws[i].pBufferInfo = &bis[i];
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

            ok = cynnl::vk::submitOneShot(ctx, queue, pool, [&](VkCommandBuffer cmd) {
                dvk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
                dvk.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, nullptr);
                dvk.vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                dvk.vkCmdDispatch(cmd, (bx + 7u) / 8u, (by + 7u) / 8u, 1u);
            }).ok();

            if (ok) {
                std::vector<uint8_t> raw(static_cast<size_t>(dst_bytes));
                dst_buf.downloadHost(raw.data(), dst_bytes);

                const uint32_t aligned_off = static_cast<uint32_t>((out_table.payload.size() + 3u) & ~3u);
                out_table.payload.resize(aligned_off, 0xFFu);

                CntcBc7HintEntry entry{};
                entry.texture_index = static_cast<uint16_t>(ti);
                entry.mip_level = static_cast<uint16_t>(m);
                entry.blocks_x = bx;
                entry.blocks_y = by;
                entry.byte_offset = aligned_off;
                out_table.entries.push_back(entry);

                out_table.payload.insert(out_table.payload.end(), raw.begin(), raw.begin() + num_blocks);
            }
        }
    }

    dvk.vkDestroyPipeline(dev, pipe, nullptr);
    dvk.vkDestroyPipelineLayout(dev, pl, nullptr);
    dvk.vkDestroyDescriptorPool(dev, dpool, nullptr);
    dvk.vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
    dvk.vkDestroyShaderModule(dev, sm, nullptr);
    dvk.vkDestroyCommandPool(dev, pool, nullptr);
    dvk.vkDestroyDevice(dev, nullptr);
    vkDestroyInstance(instance, nullptr);
    return ok;
}

} // namespace cyntc::detail
