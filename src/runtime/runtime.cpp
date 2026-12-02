#include <cyntc/runtime/runtime.hpp>

#include <algorithm>
#include <cstring>
#include <vector>

namespace cyntc::runtime {

namespace {

struct GpuAssetInfoUbo {
    uint32_t width;
    uint32_t height;
    uint32_t num_channels;
    uint32_t num_mips;
    uint32_t mlp_id;
    uint32_t latent_format;
    uint32_t grid0_channels;
    uint32_t grid1_channels;
    uint32_t pos_encoding_dims;
    uint32_t apply_denorm;
    uint32_t reserved0;
    uint32_t reserved1;
};

struct GpuMlpHeader {
    uint32_t mlp_id;
    uint32_t weight_format;
    uint32_t activation;
    uint32_t num_layers;
    uint32_t layer_dims[5];
    uint32_t data_offset;
    uint32_t data_size;
    uint32_t reserved[5];
};
static_assert(sizeof(GpuMlpHeader) == 64);

struct GpuChannelNorm {
    float    scale;
    float    bias;
    uint32_t color_space;
    uint32_t reserved;
};
static_assert(sizeof(GpuChannelNorm) == 16);

struct GpuFp16LayerDesc {
    uint32_t w_half_offset;
    uint32_t b_half_offset;
    uint32_t in_dim;
    uint32_t out_dim;
};
static_assert(sizeof(GpuFp16LayerDesc) == 16);

uint32_t findMemType(
    const VkPhysicalDeviceMemoryProperties& props,
    uint32_t type_bits,
    VkMemoryPropertyFlags required) {
    for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) && (props.memoryTypes[i].propertyFlags & required) == required) {
            return i;
        }
    }
    return UINT32_MAX;
}

} // namespace

VkFormat toVkFormat(DesktopFormat fmt, ColorSpace cs) noexcept {
    const bool srgb = (cs == ColorSpace::SRGB);
    switch (fmt) {
        case DesktopFormat::BC1:  return srgb ? VK_FORMAT_BC1_RGB_SRGB_BLOCK : VK_FORMAT_BC1_RGB_UNORM_BLOCK;
        case DesktopFormat::BC3:  return srgb ? VK_FORMAT_BC3_SRGB_BLOCK : VK_FORMAT_BC3_UNORM_BLOCK;
        case DesktopFormat::BC4:  return VK_FORMAT_BC4_UNORM_BLOCK;
        case DesktopFormat::BC5:  return VK_FORMAT_BC5_UNORM_BLOCK;
        case DesktopFormat::BC6H: return VK_FORMAT_BC6H_UFLOAT_BLOCK;
        case DesktopFormat::BC7:  return srgb ? VK_FORMAT_BC7_SRGB_BLOCK : VK_FORMAT_BC7_UNORM_BLOCK;
        case DesktopFormat::None: return VK_FORMAT_UNDEFINED;
    }
    return VK_FORMAT_UNDEFINED;
}

VkFormat toVkFormat(ArmFormat fmt, ColorSpace cs) noexcept {
    const bool srgb = (cs == ColorSpace::SRGB);
    switch (fmt) {
        case ArmFormat::ASTC_4x4: return srgb ? VK_FORMAT_ASTC_4x4_SRGB_BLOCK : VK_FORMAT_ASTC_4x4_UNORM_BLOCK;
        case ArmFormat::ASTC_6x6: return srgb ? VK_FORMAT_ASTC_6x6_SRGB_BLOCK : VK_FORMAT_ASTC_6x6_UNORM_BLOCK;
        case ArmFormat::None:     return VK_FORMAT_UNDEFINED;
    }
    return VK_FORMAT_UNDEFINED;
}

uint32_t blockByteSize(DesktopFormat fmt) noexcept {
    switch (fmt) {
        case DesktopFormat::BC1:
        case DesktopFormat::BC4:  return 8u;
        case DesktopFormat::BC3:
        case DesktopFormat::BC5:
        case DesktopFormat::BC6H:
        case DesktopFormat::BC7:  return 16u;
        case DesktopFormat::None: return 0u;
    }
    return 0u;
}

uint32_t blockByteSize(ArmFormat fmt) noexcept {
    return (fmt == ArmFormat::ASTC_4x4 || fmt == ArmFormat::ASTC_6x6) ? 16u : 0u;
}

VulkanRuntime::~VulkanRuntime() {
    shutdown();
}

bool VulkanRuntime::init(const RuntimeCreateInfo& info, std::string* out_error) {
    shutdown();
    if (info.device == VK_NULL_HANDLE || info.physical_device == VK_NULL_HANDLE) {
        if (out_error) *out_error = "RuntimeCreateInfo requires non-null physical_device and device";
        return false;
    }

    physical_device_ = info.physical_device;
    device_ = info.device;

    PFN_vkGetDeviceProcAddr gdpa = info.get_device_proc_addr ? info.get_device_proc_addr : vkGetDeviceProcAddr;
    if (!gdpa) {
        if (out_error) *out_error = "Missing vkGetDeviceProcAddr";
        device_ = VK_NULL_HANDLE;
        return false;
    }
    volkLoadDeviceTable(&vk_table_, device_);

    PFN_vkGetPhysicalDeviceMemoryProperties pfn_mem = vkGetPhysicalDeviceMemoryProperties;
    PFN_vkGetPhysicalDeviceProperties2 pfn_props2 = vkGetPhysicalDeviceProperties2;
    PFN_vkGetPhysicalDeviceFeatures2 pfn_feat2 = vkGetPhysicalDeviceFeatures2;
    PFN_vkGetPhysicalDeviceFormatProperties pfn_fmt = vkGetPhysicalDeviceFormatProperties;
    PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR pfn_cm_props = vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR;
    if (info.instance && info.get_instance_proc_addr) {
        pfn_mem = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
            info.get_instance_proc_addr(info.instance, "vkGetPhysicalDeviceMemoryProperties"));
        pfn_props2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
            info.get_instance_proc_addr(info.instance, "vkGetPhysicalDeviceProperties2"));
        pfn_feat2 = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(
            info.get_instance_proc_addr(info.instance, "vkGetPhysicalDeviceFeatures2"));
        pfn_fmt = reinterpret_cast<PFN_vkGetPhysicalDeviceFormatProperties>(
            info.get_instance_proc_addr(info.instance, "vkGetPhysicalDeviceFormatProperties"));
        pfn_cm_props = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
            info.get_instance_proc_addr(info.instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
    }

    if (pfn_mem) pfn_mem(physical_device_, &mem_props_);
    bool compute_req_subgroup_ok = false;
    if (pfn_props2) {
        VkPhysicalDeviceSubgroupSizeControlProperties ssc_props{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES};
        VkPhysicalDeviceSubgroupProperties sg_props{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
        sg_props.pNext = &ssc_props;
        VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        props2.pNext = &sg_props;
        pfn_props2(physical_device_, &props2);

        caps_.device_name = props2.properties.deviceName;
        caps_.timestamp_period_ns = props2.properties.limits.timestampPeriod;
        caps_.subgroup_size = sg_props.subgroupSize;
        caps_.min_subgroup_size = ssc_props.minSubgroupSize > 0 ? ssc_props.minSubgroupSize : sg_props.subgroupSize;
        caps_.max_subgroup_size = ssc_props.maxSubgroupSize > 0 ? ssc_props.maxSubgroupSize : sg_props.subgroupSize;
        compute_req_subgroup_ok =
            (ssc_props.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0 &&
            caps_.min_subgroup_size <= 32u && caps_.max_subgroup_size >= 32u;
    }
    if (pfn_feat2) {
        VkPhysicalDeviceVulkan13Features feat13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
        VkPhysicalDeviceVulkan12Features feat12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        feat12.pNext = &feat13;
        VkPhysicalDeviceFeatures2 feat2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        feat2.pNext = &feat12;
        pfn_feat2(physical_device_, &feat2);

        caps_.supports_fp16 = (feat12.shaderFloat16 == VK_TRUE);
        caps_.supports_dp4a = (feat13.shaderIntegerDotProduct == VK_TRUE) && (feat12.shaderInt8 == VK_TRUE);
        caps_.supports_subgroup_size_control =
            info.enable_subgroup_size_control &&
            (feat13.subgroupSizeControl == VK_TRUE) &&
            (feat13.computeFullSubgroups == VK_TRUE) &&
            compute_req_subgroup_ok;

        bool has_cm_16x16x16_f16 = false;
        if (info.enable_coop_matrix && (feat12.shaderFloat16 == VK_TRUE) && pfn_cm_props) {
            uint32_t cm_count = 0;
            if (pfn_cm_props(physical_device_, &cm_count, nullptr) == VK_SUCCESS && cm_count > 0) {
                std::vector<VkCooperativeMatrixPropertiesKHR> cm_props(
                    cm_count, VkCooperativeMatrixPropertiesKHR{VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR});
                if (pfn_cm_props(physical_device_, &cm_count, cm_props.data()) == VK_SUCCESS) {
                    for (const auto& m : cm_props) {
                        if (m.MSize == 16u && m.NSize == 16u && m.KSize == 16u &&
                            m.AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                            m.BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                            m.CType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                            m.ResultType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                            m.scope == VK_SCOPE_SUBGROUP_KHR) {
                            has_cm_16x16x16_f16 = true;
                            break;
                        }
                    }
                }
            }
        }
        // Our CoopMat tile kernel uses [numthreads(32,1,1)] (1 full Wave32 subgroup per 4x4 block).
        // Require either explicit Wave32 subgroupSizeControl or native fixed subgroupSize == 32.
        const bool wave32_guaranteed =
            caps_.supports_subgroup_size_control ||
            (caps_.subgroup_size == 32u && caps_.min_subgroup_size == 32u && caps_.max_subgroup_size == 32u);
        caps_.coop_matrix_use_wave32_control = caps_.supports_subgroup_size_control;
        caps_.supports_coop_matrix = has_cm_16x16x16_f16 && wave32_guaranteed;
        caps_.supports_coop_vector = info.enable_coop_vector && (feat12.shaderFloat16 == VK_TRUE);
    }
    if (pfn_fmt) {
        VkFormatProperties fp{};
        pfn_fmt(physical_device_, VK_FORMAT_ASTC_4x4_UNORM_BLOCK, &fp);
        caps_.supports_astc_hw = (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) != 0;
    }

    return true;
}

void VulkanRuntime::shutdown() {
    device_ = VK_NULL_HANDLE;
    physical_device_ = VK_NULL_HANDLE;
    vk_table_ = {};
    caps_ = {};
}

bool VulkanRuntime::createBuffer(
    VkDeviceSize size,
    VkBufferUsageFlags usage,
    VkMemoryPropertyFlags mem_flags,
    GpuBuffer& out_buf) const {
    out_buf.size = std::max<VkDeviceSize>(size, 16);
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = out_buf.size;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vk_table_.vkCreateBuffer(device_, &bci, nullptr, &out_buf.buffer) != VK_SUCCESS) {
        return false;
    }

    VkMemoryRequirements req{};
    vk_table_.vkGetBufferMemoryRequirements(device_, out_buf.buffer, &req);
    uint32_t idx = findMemType(mem_props_, req.memoryTypeBits, mem_flags);
    if (idx == UINT32_MAX) {
        idx = findMemType(mem_props_, req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
    }
    if (idx == UINT32_MAX) {
        vk_table_.vkDestroyBuffer(device_, out_buf.buffer, nullptr);
        out_buf = {};
        return false;
    }

    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = idx;
    if (vk_table_.vkAllocateMemory(device_, &mai, nullptr, &out_buf.memory) != VK_SUCCESS) {
        vk_table_.vkDestroyBuffer(device_, out_buf.buffer, nullptr);
        out_buf = {};
        return false;
    }
    if (vk_table_.vkBindBufferMemory(device_, out_buf.buffer, out_buf.memory, 0) != VK_SUCCESS) {
        destroyBuffer(out_buf);
        return false;
    }
    return true;
}

void VulkanRuntime::destroyBuffer(GpuBuffer& buf) const {
    if (device_ == VK_NULL_HANDLE) return;
    if (buf.buffer != VK_NULL_HANDLE) vk_table_.vkDestroyBuffer(device_, buf.buffer, nullptr);
    if (buf.memory != VK_NULL_HANDLE) vk_table_.vkFreeMemory(device_, buf.memory, nullptr);
    buf = {};
}

bool VulkanRuntime::createCompressedImage(
    uint32_t width,
    uint32_t height,
    uint32_t mip_levels,
    VkFormat format,
    VkImageUsageFlags usage,
    GpuCompressedImage& out_img) const {
    out_img = {};
    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = format;
    ici.extent = {width, height, 1};
    ici.mipLevels = std::max(1u, mip_levels);
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = usage;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    if (vk_table_.vkCreateImage(device_, &ici, nullptr, &out_img.image) != VK_SUCCESS) {
        return false;
    }

    VkMemoryRequirements req{};
    vk_table_.vkGetImageMemoryRequirements(device_, out_img.image, &req);
    uint32_t idx = findMemType(mem_props_, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (idx == UINT32_MAX) {
        idx = findMemType(mem_props_, req.memoryTypeBits, 0);
    }
    if (idx == UINT32_MAX) {
        destroyCompressedImage(out_img);
        return false;
    }

    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = idx;
    if (vk_table_.vkAllocateMemory(device_, &mai, nullptr, &out_img.memory) != VK_SUCCESS) {
        destroyCompressedImage(out_img);
        return false;
    }
    if (vk_table_.vkBindImageMemory(device_, out_img.image, out_img.memory, 0) != VK_SUCCESS) {
        destroyCompressedImage(out_img);
        return false;
    }

    VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vci.image = out_img.image;
    vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vci.format = format;
    vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, ici.mipLevels, 0, 1};
    if (vk_table_.vkCreateImageView(device_, &vci, nullptr, &out_img.view) != VK_SUCCESS) {
        destroyCompressedImage(out_img);
        return false;
    }

    out_img.format = format;
    out_img.width = width;
    out_img.height = height;
    out_img.mip_levels = ici.mipLevels;
    return true;
}

void VulkanRuntime::destroyCompressedImage(GpuCompressedImage& img) const {
    if (device_ == VK_NULL_HANDLE) return;
    if (img.view != VK_NULL_HANDLE) vk_table_.vkDestroyImageView(device_, img.view, nullptr);
    if (img.image != VK_NULL_HANDLE) vk_table_.vkDestroyImage(device_, img.image, nullptr);
    if (img.memory != VK_NULL_HANDLE) vk_table_.vkFreeMemory(device_, img.memory, nullptr);
    img = {};
}

bool VulkanRuntime::uploadAsset(
    const CntcAsset& asset,
    VkQueue transfer_queue,
    VkCommandPool cmd_pool,
    GpuAsset& out_gpu_asset,
    bool apply_denorm,
    std::string* out_error) const {
    if (auto vr = validateAsset(asset); !vr) {
        if (out_error) *out_error = vr.error;
        return false;
    }

    GpuAssetInfoUbo info_ubo{};
    info_ubo.width = asset.header.width;
    info_ubo.height = asset.header.height;
    info_ubo.num_channels = asset.header.num_channels;
    info_ubo.num_mips = static_cast<uint32_t>(asset.mip_grids.size());
    uint32_t mlp_slot = 0;
    for (uint32_t i = 0; i < asset.mlp_headers.size(); ++i) {
        if (asset.mlp_headers[i].mlp_id == asset.grid_header.mlp_id) {
            mlp_slot = i;
            break;
        }
    }
    info_ubo.mlp_id = mlp_slot;
    info_ubo.latent_format = asset.grid_header.latent_format;
    info_ubo.grid0_channels = asset.grid_header.grid0_channels;
    info_ubo.grid1_channels = asset.grid_header.grid1_channels;
    info_ubo.pos_encoding_dims = asset.grid_header.pos_encoding_dims;
    info_ubo.apply_denorm = apply_denorm ? 1u : 0u;

    std::vector<GpuMlpHeader> gpu_mlps(asset.mlp_headers.size());
    std::vector<GpuFp16LayerDesc> fp16_layers(asset.mlp_headers.size() * kMaxLayers);
    std::vector<uint16_t> fp16_weights;
    std::vector<uint16_t> fp16_biases;

    for (size_t i = 0; i < asset.mlp_headers.size(); ++i) {
        const auto& src = asset.mlp_headers[i];
        auto& dst = gpu_mlps[i];
        dst.mlp_id = src.mlp_id;
        dst.weight_format = src.weight_format;
        dst.activation = src.activation;
        dst.num_layers = src.num_layers;
        for (int k = 0; k < 5; ++k) dst.layer_dims[k] = src.layer_dims[k];
        dst.data_offset = src.data_offset;
        dst.data_size = src.data_size;

        // Build contiguous dequantized FP16 weight & bias cache for CoopMat / CoopVec
        const uint8_t* mlp_base = asset.mlp_payload.data() + src.data_offset;
        CntcLayerMeta metas[kMaxLayers]{};
        std::memcpy(metas, mlp_base, sizeof(metas));
        const auto wfmt = static_cast<WeightFormat>(src.weight_format);

        for (uint32_t l = 0; l < src.num_layers && l < kMaxLayers; ++l) {
            const uint32_t in_dim = src.layer_dims[l];
            const uint32_t out_dim = src.layer_dims[l + 1];
            const auto& meta = metas[l];
            const uint8_t* w_ptr = mlp_base + meta.weights_offset;
            const float* scales = reinterpret_cast<const float*>(mlp_base + meta.scales_offset);
            const float* biases = reinterpret_cast<const float*>(mlp_base + meta.biases_offset);

            const uint32_t padded_in = (in_dim + 15u) & ~15u;
            const uint32_t padded_out = (out_dim + 15u) & ~15u;

            // Align weight/bias offsets to 8 halfs (16 bytes) for optimal CoopMat/CoopVec vector loads
            while ((fp16_weights.size() & 7u) != 0u) fp16_weights.push_back(0);
            while ((fp16_biases.size() & 7u) != 0u) fp16_biases.push_back(0);

            auto& fl = fp16_layers[i * kMaxLayers + l];
            fl.w_half_offset = static_cast<uint32_t>(fp16_weights.size());
            fl.b_half_offset = static_cast<uint32_t>(fp16_biases.size());
            fl.in_dim = padded_in;
            fl.out_dim = out_dim;

            fp16_weights.reserve(fp16_weights.size() + padded_out * padded_in);
            for (uint32_t o = 0; o < padded_out; ++o) {
                if (o < out_dim) {
                    const float ws = scales[o];
                    for (uint32_t k = 0; k < padded_in; ++k) {
                        if (k < in_dim) {
                            if (wfmt == WeightFormat::Float16) {
                                uint16_t hw = 0;
                                std::memcpy(&hw, w_ptr + (o * in_dim + k) * 2u, sizeof(uint16_t));
                                fp16_weights.push_back(hw);
                            } else {
                                const int8_t qi = static_cast<int8_t>(w_ptr[o * in_dim + k]);
                                fp16_weights.push_back(floatToHalf(static_cast<float>(qi) * ws));
                            }
                        } else {
                            fp16_weights.push_back(0);
                        }
                    }
                    fp16_biases.push_back(floatToHalf(biases[o]));
                } else {
                    for (uint32_t k = 0; k < padded_in; ++k) {
                        fp16_weights.push_back(0);
                    }
                    fp16_biases.push_back(0);
                }
            }
        }
    }
    if (fp16_weights.empty()) fp16_weights.resize(8, 0);
    if (fp16_biases.empty()) fp16_biases.resize(8, 0);

    std::vector<GpuChannelNorm> ch_norms(kMaxChannels);
    for (auto& cn : ch_norms) {
        cn.scale = 1.0f;
        cn.bias = 0.0f;
        cn.color_space = 0;
    }
    for (const auto& t : asset.textures) {
        for (uint32_t lc = 0; lc < t.channel_count && lc < 4; ++lc) {
            const uint32_t gc = t.first_channel + lc;
            if (gc < kMaxChannels) {
                ch_norms[gc].scale = t.channel_scale[lc];
                ch_norms[gc].bias = t.channel_bias[lc];
                ch_norms[gc].color_space = t.color_space;
            }
        }
    }

    Bc7HintsTable hints_tbl{};
    const bool has_hints = extractBc7HintsChunk(asset, hints_tbl) && !hints_tbl.payload.empty();
    static constexpr uint8_t kDummyHints[16] = {
        0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF,0xFF
    };

    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = cmd_pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    vk_table_.vkAllocateCommandBuffers(device_, &cbai, &cmd);

    const auto dev_flags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    const auto host_flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

    std::vector<GpuBuffer> stagings;
    auto stageUpload = [&](GpuBuffer& dst, VkBufferUsageFlags usage, const void* data, VkDeviceSize sz) -> bool {
        if (!createBuffer(sz, usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT, dev_flags, dst)) return false;
        GpuBuffer stg{};
        if (!createBuffer(sz, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, host_flags, stg)) return false;
        void* p = nullptr;
        vk_table_.vkMapMemory(device_, stg.memory, 0, sz, 0, &p);
        std::memcpy(p, data, static_cast<size_t>(sz));
        vk_table_.vkUnmapMemory(device_, stg.memory);
        stagings.push_back(stg);
        return true;
    };

    bool ok = true;
    ok = ok && stageUpload(out_gpu_asset.asset_info_ubo, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, &info_ubo, sizeof(info_ubo));
    ok = ok && stageUpload(out_gpu_asset.mip_grids_ssbo, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           asset.mip_grids.data(), asset.mip_grids.size() * sizeof(CntcMipGridDesc));
    ok = ok && stageUpload(out_gpu_asset.mlp_headers_ssbo, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           gpu_mlps.data(), gpu_mlps.size() * sizeof(GpuMlpHeader));
    ok = ok && stageUpload(out_gpu_asset.mlp_payload_ssbo, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           asset.mlp_payload.data(), asset.mlp_payload.size());
    ok = ok && stageUpload(out_gpu_asset.latent_ssbo, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           asset.latent_data.data(), asset.latent_data.size());
    ok = ok && stageUpload(out_gpu_asset.channel_norms_ssbo, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           ch_norms.data(), ch_norms.size() * sizeof(GpuChannelNorm));
    ok = ok && stageUpload(out_gpu_asset.bc7_hints_ssbo, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           has_hints ? hints_tbl.payload.data() : kDummyHints,
                           has_hints ? hints_tbl.payload.size() : sizeof(kDummyHints));
    ok = ok && stageUpload(out_gpu_asset.fp16_layers_ssbo, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           fp16_layers.data(), fp16_layers.size() * sizeof(GpuFp16LayerDesc));
    ok = ok && stageUpload(out_gpu_asset.fp16_weights_ssbo, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           fp16_weights.data(), fp16_weights.size() * sizeof(uint16_t));
    ok = ok && stageUpload(out_gpu_asset.fp16_biases_ssbo, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           fp16_biases.data(), fp16_biases.size() * sizeof(uint16_t));

    if (ok) {
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vk_table_.vkBeginCommandBuffer(cmd, &bi);

        GpuBuffer* dsts[10] = {
            &out_gpu_asset.asset_info_ubo, &out_gpu_asset.mip_grids_ssbo,
            &out_gpu_asset.mlp_headers_ssbo, &out_gpu_asset.mlp_payload_ssbo,
            &out_gpu_asset.latent_ssbo, &out_gpu_asset.channel_norms_ssbo,
            &out_gpu_asset.bc7_hints_ssbo, &out_gpu_asset.fp16_layers_ssbo,
            &out_gpu_asset.fp16_weights_ssbo, &out_gpu_asset.fp16_biases_ssbo
        };
        for (size_t i = 0; i < 10; ++i) {
            VkBufferCopy copy{0, 0, stagings[i].size};
            vk_table_.vkCmdCopyBuffer(cmd, stagings[i].buffer, dsts[i]->buffer, 1, &copy);
        }
        vk_table_.vkEndCommandBuffer(cmd);

        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        vk_table_.vkQueueSubmit(transfer_queue, 1, &si, VK_NULL_HANDLE);
        vk_table_.vkQueueWaitIdle(transfer_queue);

        out_gpu_asset.width = asset.header.width;
        out_gpu_asset.height = asset.header.height;
        out_gpu_asset.num_channels = asset.header.num_channels;
        out_gpu_asset.num_mips = static_cast<uint32_t>(asset.mip_grids.size());
        out_gpu_asset.has_bc7_hints = has_hints;
        out_gpu_asset.textures = asset.textures;
        out_gpu_asset.bc7_hints_table = std::move(hints_tbl);
    } else {
        destroyAsset(out_gpu_asset);
        if (out_error) *out_error = "Failed to allocate Vulkan GPU buffers for CntcAsset";
    }

    for (auto& stg : stagings) destroyBuffer(stg);
    vk_table_.vkFreeCommandBuffers(device_, cmd_pool, 1, &cmd);
    return ok;
}

void VulkanRuntime::destroyAsset(GpuAsset& gpu_asset) const {
    destroyBuffer(gpu_asset.asset_info_ubo);
    destroyBuffer(gpu_asset.mip_grids_ssbo);
    destroyBuffer(gpu_asset.mlp_headers_ssbo);
    destroyBuffer(gpu_asset.mlp_payload_ssbo);
    destroyBuffer(gpu_asset.latent_ssbo);
    destroyBuffer(gpu_asset.channel_norms_ssbo);
    destroyBuffer(gpu_asset.bc7_hints_ssbo);
    destroyBuffer(gpu_asset.fp16_layers_ssbo);
    destroyBuffer(gpu_asset.fp16_weights_ssbo);
    destroyBuffer(gpu_asset.fp16_biases_ssbo);
    gpu_asset = {};
}

} // namespace cyntc::runtime
