#include <cyntc/runtime/runtime.hpp>

#include <cynnl/core/config.hpp>
#include <cynnl/core/types.hpp>
#include <cynnl/vk/shader_types.hpp>

#include <algorithm>
#include <cstring>
#include <vector>

namespace cyntc::runtime {

namespace {

// Mirrors cyntc_types.slang CntcGpuAssetInfo (48 bytes)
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
    uint32_t num_layers;
    uint32_t weight_format;
};
static_assert(sizeof(GpuAssetInfoUbo) == 48);

// CyNNL's own C++ mirrors of its public Slang buffer structs (size/offset-checked by CyNNL):
//   cynnl_mlp_inline.slang CynnlLayerDesc      -> cynnl::vk::LayerDesc
//   cynnl_coopvec.slang   CynnlCoopLayerMeta  -> cynnl::vk::CoopLayerMeta (== cyntc_types.slang CntcCoopLayerMeta)
using GpuCynnlLayerDesc = cynnl::vk::LayerDesc;
using GpuCynnlCoopLayerMeta = cynnl::vk::CoopLayerMeta;
static_assert(sizeof(GpuCynnlCoopLayerMeta) == 48, "cyntc_types.slang CntcCoopLayerMeta mirrors this layout");

struct GpuChannelNorm {
    float    scale;
    float    bias;
    uint32_t color_space;
    uint32_t reserved;
};
static_assert(sizeof(GpuChannelNorm) == 16);

inline uint32_t toCynnlActivationId(uint32_t cyntc_act, bool is_last) noexcept {
    if (is_last) return static_cast<uint32_t>(cynnl::Activation::None);
    return (cyntc_act == static_cast<uint32_t>(ActivationType::LeakyReLU))
        ? static_cast<uint32_t>(cynnl::Activation::LeakyReLU)
        : static_cast<uint32_t>(cynnl::Activation::HardSwish);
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

cynnl::Result<cynnl::vk::DeviceRequirements> queryRuntimeDeviceRequirements(
    VkInstance instance,
    VkPhysicalDevice physical_device,
    const cynnl::vk::DeviceRequirementsRequest& request,
    PFN_vkGetInstanceProcAddr get_instance_proc_addr) {
    auto res = cynnl::vk::queryDeviceRequirements(instance, physical_device, request, get_instance_proc_addr);
    if (!res.ok()) {
        return res;
    }
    cynnl::vk::DeviceRequirements req = res.value();
    PFN_vkGetPhysicalDeviceFeatures pfn_feat = vkGetPhysicalDeviceFeatures;
    if (get_instance_proc_addr) {
        pfn_feat = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures>(
            get_instance_proc_addr(instance, "vkGetPhysicalDeviceFeatures"));
    }
    if (pfn_feat) {
        VkPhysicalDeviceFeatures supported{};
        pfn_feat(physical_device, &supported);
        req.features2.features.textureCompressionBC |= supported.textureCompressionBC;
        req.features2.features.textureCompressionASTC_LDR |= supported.textureCompressionASTC_LDR;
    }
    return req;
}

VulkanRuntime::~VulkanRuntime() {
    shutdown();
}

bool VulkanRuntime::init(const RuntimeCreateInfo& info, std::string* out_error) {
    shutdown();
    if (info.device == VK_NULL_HANDLE || info.physical_device == VK_NULL_HANDLE || info.instance == VK_NULL_HANDLE) {
        if (out_error) *out_error = "RuntimeCreateInfo requires non-null instance, physical_device, and device";
        return false;
    }

    cynnl::vk::ExternalVkContext ext{};
    ext.instance = info.instance;
    ext.physicalDevice = info.physical_device;
    ext.device = info.device;
    ext.computeQueueFamilyIndex = info.compute_queue_family;
    ext.getInstanceProcAddr = info.get_instance_proc_addr;
    ext.enabledFeatureChain = info.enabled_feature_chain;
    ext.enabledExtensionNames = info.enabled_extension_names;
    ext.enabledExtensionCount = info.enabled_extension_count;
    ext.pipelineCache = info.pipeline_cache;

    auto ctx_res = cynnl::vk::VkContext::create(ext);
    if (!ctx_res.ok()) {
        if (out_error) *out_error = ctx_res.status().message;
        return false;
    }
    cynnl_ctx_.emplace(std::move(ctx_res.value()));

    // Inherit full cross-vendor capability detection directly from CyNNL VkContext!
    const auto& hc = cynnl_ctx_->capabilities();
    caps_.device_name = hc.deviceName;
    caps_.timestamp_period_ns = hc.timestampPeriodNs;
    caps_.subgroup_size = hc.subgroupSize;
    caps_.min_subgroup_size = hc.minSubgroupSize;
    caps_.max_subgroup_size = hc.maxSubgroupSize;
    caps_.supports_fp16 = hc.supportsFp16;
    caps_.supports_dp4a = hc.supportsDp4a;
    caps_.supports_float32_atomic_add = hc.supportsFloat32AtomicAdd;
    caps_.supports_subgroup_size_control = info.enable_subgroup_size_control && hc.supportsSubgroupSizeControl;
    caps_.coop_matrix_use_wave32_control =
        caps_.supports_subgroup_size_control && hc.minSubgroupSize <= 32u && hc.maxSubgroupSize >= 32u;

    const bool wave32_guaranteed =
        caps_.coop_matrix_use_wave32_control ||
        (hc.subgroupSize == 32u && hc.minSubgroupSize == 32u && hc.maxSubgroupSize == 32u);

    caps_.supports_coop_matrix =
        info.enable_coop_matrix && hc.canUseCoopMat16x16x16 && hc.coopMatSupportsFp16Accum && wave32_guaranteed;
    caps_.supports_coop_vector = info.enable_coop_vector && hc.supportsCoopVec;
    caps_.supports_coop_vec_optimal_layout =
        caps_.supports_coop_vector && info.enable_buffer_device_address && hc.coopVecSupportsOptimalLayout;

    // Query hardware ASTC sampling support (ARM64 Mali/Adreno/Apple)
    PFN_vkGetPhysicalDeviceFormatProperties pfn_fmt = vkGetPhysicalDeviceFormatProperties;
    if (info.instance && info.get_instance_proc_addr) {
        pfn_fmt = reinterpret_cast<PFN_vkGetPhysicalDeviceFormatProperties>(
            info.get_instance_proc_addr(info.instance, "vkGetPhysicalDeviceFormatProperties"));
    }
    if (pfn_fmt) {
        VkFormatProperties fp{};
        pfn_fmt(info.physical_device, VK_FORMAT_ASTC_4x4_UNORM_BLOCK, &fp);
        caps_.supports_astc_hw = (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) != 0;
    }

    return true;
}

void VulkanRuntime::shutdown() {
    cynnl_ctx_.reset();
    caps_ = {};
}

bool VulkanRuntime::createBuffer(
    VkDeviceSize size,
    VkBufferUsageFlags usage,
    VkMemoryPropertyFlags mem_flags,
    GpuBuffer& out_buf) const {
    if (!cynnl_ctx_) return false;
    const auto& tbl = cynnl_ctx_->table();
    VkDevice dev = cynnl_ctx_->device();

    out_buf = {};
    out_buf.size = std::max<VkDeviceSize>(size, 16);
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = out_buf.size;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (tbl.vkCreateBuffer(dev, &bci, nullptr, &out_buf.buffer) != VK_SUCCESS) {
        out_buf = {};
        return false;
    }

    VkMemoryRequirements req{};
    tbl.vkGetBufferMemoryRequirements(dev, out_buf.buffer, &req);
    auto idx_res = cynnl_ctx_->findMemoryType(req.memoryTypeBits, mem_flags);
    if (!idx_res.ok()) {
        idx_res = cynnl_ctx_->findMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
    }
    if (!idx_res.ok()) {
        tbl.vkDestroyBuffer(dev, out_buf.buffer, nullptr);
        out_buf = {};
        return false;
    }

    const bool need_bda = (usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) != 0;
    VkMemoryAllocateFlagsInfo flags_info{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    flags_info.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;

    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = idx_res.value();
    if (need_bda) mai.pNext = &flags_info;

    if (tbl.vkAllocateMemory(dev, &mai, nullptr, &out_buf.memory) != VK_SUCCESS) {
        tbl.vkDestroyBuffer(dev, out_buf.buffer, nullptr);
        out_buf = {};
        return false;
    }
    if (tbl.vkBindBufferMemory(dev, out_buf.buffer, out_buf.memory, 0) != VK_SUCCESS) {
        destroyBuffer(out_buf);
        return false;
    }
    if (need_bda && tbl.vkGetBufferDeviceAddress != nullptr) {
        VkBufferDeviceAddressInfo bdai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        bdai.buffer = out_buf.buffer;
        out_buf.device_address = tbl.vkGetBufferDeviceAddress(dev, &bdai);
    }
    return true;
}

void VulkanRuntime::destroyBuffer(GpuBuffer& buf) const {
    if (!cynnl_ctx_) return;
    const auto& tbl = cynnl_ctx_->table();
    VkDevice dev = cynnl_ctx_->device();
    if (buf.buffer != VK_NULL_HANDLE) tbl.vkDestroyBuffer(dev, buf.buffer, nullptr);
    if (buf.memory != VK_NULL_HANDLE) tbl.vkFreeMemory(dev, buf.memory, nullptr);
    buf = {};
}

bool VulkanRuntime::createCompressedImage(
    uint32_t width,
    uint32_t height,
    uint32_t mip_levels,
    VkFormat format,
    VkImageUsageFlags usage,
    GpuCompressedImage& out_img) const {
    if (!cynnl_ctx_) return false;
    const auto& tbl = cynnl_ctx_->table();
    VkDevice dev = cynnl_ctx_->device();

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

    if (tbl.vkCreateImage(dev, &ici, nullptr, &out_img.image) != VK_SUCCESS) {
        return false;
    }

    VkMemoryRequirements req{};
    tbl.vkGetImageMemoryRequirements(dev, out_img.image, &req);
    auto idx_res = cynnl_ctx_->findMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (!idx_res.ok()) {
        idx_res = cynnl_ctx_->findMemoryType(req.memoryTypeBits, 0);
    }
    if (!idx_res.ok()) {
        destroyCompressedImage(out_img);
        return false;
    }

    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = idx_res.value();
    if (tbl.vkAllocateMemory(dev, &mai, nullptr, &out_img.memory) != VK_SUCCESS) {
        destroyCompressedImage(out_img);
        return false;
    }
    if (tbl.vkBindImageMemory(dev, out_img.image, out_img.memory, 0) != VK_SUCCESS) {
        destroyCompressedImage(out_img);
        return false;
    }

    VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vci.image = out_img.image;
    vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vci.format = format;
    vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, ici.mipLevels, 0, 1};
    if (tbl.vkCreateImageView(dev, &vci, nullptr, &out_img.view) != VK_SUCCESS) {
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
    if (!cynnl_ctx_) return;
    const auto& tbl = cynnl_ctx_->table();
    VkDevice dev = cynnl_ctx_->device();
    if (img.view != VK_NULL_HANDLE) tbl.vkDestroyImageView(dev, img.view, nullptr);
    if (img.image != VK_NULL_HANDLE) tbl.vkDestroyImage(dev, img.image, nullptr);
    if (img.memory != VK_NULL_HANDLE) tbl.vkFreeMemory(dev, img.memory, nullptr);
    img = {};
}

bool VulkanRuntime::uploadAsset(
    const CntcAsset& asset,
    VkQueue transfer_queue,
    VkCommandPool cmd_pool,
    GpuAsset& out_gpu_asset,
    bool apply_denorm,
    std::string* out_error) const {
    if (!cynnl_ctx_) {
        if (out_error) *out_error = "VulkanRuntime not initialized";
        return false;
    }
    if (auto vr = validateAsset(asset); !vr) {
        if (out_error) *out_error = vr.error;
        return false;
    }

    const CntcMlpHeader* active_mlp = asset.findMlp(asset.grid_header.mlp_id);
    if (!active_mlp) {
        active_mlp = &asset.mlp_headers[0];
    }

    GpuAssetInfoUbo info_ubo{};
    info_ubo.width = asset.header.width;
    info_ubo.height = asset.header.height;
    info_ubo.num_channels = asset.header.num_channels;
    info_ubo.num_mips = static_cast<uint32_t>(asset.mip_grids.size());
    info_ubo.mlp_id = 0u;
    info_ubo.latent_format = asset.grid_header.latent_format;
    info_ubo.grid0_channels = asset.grid_header.grid0_channels;
    info_ubo.grid1_channels = asset.grid_header.grid1_channels;
    info_ubo.pos_encoding_dims = asset.grid_header.pos_encoding_dims;
    info_ubo.apply_denorm = apply_denorm ? 1u : 0u;
    info_ubo.num_layers = active_mlp->num_layers;
    info_ubo.weight_format = active_mlp->weight_format;

    // Unpack active MLP directly into CyNNL's inline & cooperative parameter layouts
    const uint8_t* mlp_base = asset.mlp_payload.data() + active_mlp->data_offset;
    CntcLayerMeta metas[kMaxLayers]{};
    std::memcpy(metas, mlp_base, sizeof(metas));
    const auto wfmt = static_cast<WeightFormat>(active_mlp->weight_format);

    const uint32_t num_layers = active_mlp->num_layers;
    std::vector<GpuCynnlLayerDesc> cynnl_layers(num_layers);
    std::vector<uint16_t> cynnl_fp16_params;
    std::vector<float> cynnl_float_params;
    std::vector<uint8_t> cynnl_int8_weights;
    std::vector<float> cynnl_int8_scales;

    std::vector<GpuCynnlCoopLayerMeta> coop_layers(num_layers);
    std::vector<uint16_t> coop_fp16_weights;
    std::vector<uint16_t> coop_fp16_biases;
    std::vector<uint64_t> coop_opt_sizes(num_layers, 0);

    bool use_opt_layout = caps_.supports_coop_vec_optimal_layout;
    uint32_t opt_byte_cursor = 0;

    for (uint32_t l = 0; l < num_layers; ++l) {
        const uint32_t in_dim = active_mlp->layer_dims[l];
        const uint32_t out_dim = active_mlp->layer_dims[l + 1];
        const bool is_last = (l + 1u == num_layers);
        const uint32_t act_id = toCynnlActivationId(active_mlp->activation, is_last);

        const auto& meta = metas[l];
        const uint8_t* w_ptr = mlp_base + meta.weights_offset;
        const float* scales = reinterpret_cast<const float*>(mlp_base + meta.scales_offset);
        const float* biases = reinterpret_cast<const float*>(mlp_base + meta.biases_offset);

        // 1) CyNNL inline layout (FP16 + DP4a)
        while ((cynnl_float_params.size() & 1u) != 0u) {
            cynnl_float_params.push_back(0.0f);
            cynnl_fp16_params.push_back(0);
        }
        const uint32_t w_elem_off = static_cast<uint32_t>(cynnl_float_params.size());
        const uint32_t q_row_stride = (in_dim + 3u) & ~3u;
        const uint32_t q_byte_off = static_cast<uint32_t>(cynnl_int8_weights.size());
        const uint32_t q_scale_off = static_cast<uint32_t>(cynnl_int8_scales.size());

        for (uint32_t o = 0; o < out_dim; ++o) {
            const float ws = scales[o];
            cynnl_int8_scales.push_back(ws);
            for (uint32_t k = 0; k < in_dim; ++k) {
                float wf = 0.0f;
                uint16_t wh = 0;
                int8_t wi = 0;
                if (wfmt == WeightFormat::Float16) {
                    std::memcpy(&wh, w_ptr + (o * in_dim + k) * 2u, sizeof(uint16_t));
                    wf = cynnl::halfBitsToFloat(wh);
                } else {
                    wi = static_cast<int8_t>(w_ptr[o * in_dim + k]);
                    wf = static_cast<float>(wi) * ws;
                    wh = cynnl::floatToHalfBits(wf);
                }
                cynnl_float_params.push_back(wf);
                cynnl_fp16_params.push_back(wh);
                cynnl_int8_weights.push_back(static_cast<uint8_t>(wi));
            }
            for (uint32_t k = in_dim; k < q_row_stride; ++k) {
                cynnl_int8_weights.push_back(0);
            }
        }

        const uint32_t b_elem_off = static_cast<uint32_t>(cynnl_float_params.size());
        for (uint32_t o = 0; o < out_dim; ++o) {
            cynnl_float_params.push_back(biases[o]);
            cynnl_fp16_params.push_back(cynnl::floatToHalfBits(biases[o]));
        }

        auto& dl = cynnl_layers[l];
        dl.inDim = in_dim;
        dl.outDim = out_dim;
        dl.weightOffset = w_elem_off;
        dl.biasOffset = b_elem_off;
        dl.activation = act_id;
        dl.useBias = 1u;
        dl.quantWeightByteOff = q_byte_off;
        dl.quantScaleOffset = q_scale_off;
        dl.quantRowStride = q_row_stride;

        // 2) CyNNL cooperative 16x16-aligned layout (CoopMat + CoopVec RowMajor/InferencingOptimal)
        const uint32_t pad_in = cynnl::alignUp16(in_dim);
        const uint32_t pad_out = cynnl::alignUp16(out_dim);

        while ((coop_fp16_weights.size() & 7u) != 0u) coop_fp16_weights.push_back(0);
        while ((coop_fp16_biases.size() & 7u) != 0u) coop_fp16_biases.push_back(0);

        const uint32_t cw_off = static_cast<uint32_t>(coop_fp16_weights.size());
        const uint32_t cb_off = static_cast<uint32_t>(coop_fp16_biases.size());

        for (uint32_t o = 0; o < pad_out; ++o) {
            if (o < out_dim) {
                const float ws = scales[o];
                for (uint32_t k = 0; k < pad_in; ++k) {
                    if (k < in_dim) {
                        if (wfmt == WeightFormat::Float16) {
                            uint16_t hw = 0;
                            std::memcpy(&hw, w_ptr + (o * in_dim + k) * 2u, sizeof(uint16_t));
                            coop_fp16_weights.push_back(hw);
                        } else {
                            const int8_t qi = static_cast<int8_t>(w_ptr[o * in_dim + k]);
                            coop_fp16_weights.push_back(cynnl::floatToHalfBits(static_cast<float>(qi) * ws));
                        }
                    } else {
                        coop_fp16_weights.push_back(0);
                    }
                }
                coop_fp16_biases.push_back(cynnl::floatToHalfBits(biases[o]));
            } else {
                for (uint32_t k = 0; k < pad_in; ++k) coop_fp16_weights.push_back(0);
                coop_fp16_biases.push_back(0);
            }
        }

        uint64_t opt_sz = static_cast<uint64_t>(pad_out) * pad_in * sizeof(uint16_t);
#ifdef VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME
        if (use_opt_layout && cynnl_ctx_->table().vkConvertCooperativeVectorMatrixNV != nullptr) {
            size_t queried = 0;
            VkConvertCooperativeVectorMatrixInfoNV qi{
                VK_STRUCTURE_TYPE_CONVERT_COOPERATIVE_VECTOR_MATRIX_INFO_NV};
            qi.srcSize = static_cast<size_t>(pad_out) * pad_in * sizeof(uint16_t);
            qi.srcData.hostAddress = nullptr;
            qi.pDstSize = &queried;
            qi.dstData.hostAddress = nullptr;
            qi.srcComponentType = VK_COMPONENT_TYPE_FLOAT16_KHR;
            qi.dstComponentType = VK_COMPONENT_TYPE_FLOAT16_KHR;
            qi.numRows = pad_out;
            qi.numColumns = pad_in;
            qi.srcLayout = VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_ROW_MAJOR_NV;
            qi.srcStride = static_cast<size_t>(pad_in) * sizeof(uint16_t);
            qi.dstLayout = VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_INFERENCING_OPTIMAL_NV;
            qi.dstStride = 0;
            if (cynnl_ctx_->table().vkConvertCooperativeVectorMatrixNV(cynnl_ctx_->device(), &qi) == VK_SUCCESS &&
                queried > 0) {
                opt_sz = static_cast<uint64_t>(queried);
            } else {
                use_opt_layout = false;
            }
        }
#endif
        coop_opt_sizes[l] = opt_sz;

        auto& cl = coop_layers[l];
        cl.inDim = in_dim;
        cl.outDim = out_dim;
        cl.paddedIn = pad_in;
        cl.paddedOut = pad_out;
        cl.srcWeightOffset = w_elem_off;
        cl.srcBiasOffset = b_elem_off;
        cl.dstWeightHalfOff = cw_off;
        cl.dstBiasHalfOff = cb_off;
        cl.optWeightByteOff = opt_byte_cursor;
        cl.useBias = 1u;
        cl.activation = act_id;

        opt_byte_cursor = static_cast<uint32_t>(cynnl::alignUp64(opt_byte_cursor + opt_sz, 64ull));
    }

    if (cynnl_fp16_params.empty()) cynnl_fp16_params.resize(8, 0);
    if (cynnl_float_params.empty()) cynnl_float_params.resize(4, 0.0f);
    if (cynnl_int8_weights.empty()) cynnl_int8_weights.resize(16, 0);
    if (cynnl_int8_scales.empty()) cynnl_int8_scales.resize(4, 1.0f);
    if (coop_fp16_weights.empty()) coop_fp16_weights.resize(8, 0);
    if (coop_fp16_biases.empty()) coop_fp16_biases.resize(8, 0);
    // Ensure even byte count for 32-bit aligned ByteAddressBuffer reads
    if ((cynnl_fp16_params.size() & 1u) != 0u) cynnl_fp16_params.push_back(0);
    while ((cynnl_int8_weights.size() & 3u) != 0u) cynnl_int8_weights.push_back(0);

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

    const auto& tbl = cynnl_ctx_->table();
    VkDevice dev = cynnl_ctx_->device();

    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = cmd_pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    tbl.vkAllocateCommandBuffers(dev, &cbai, &cmd);

    const auto dev_flags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    const auto host_flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const VkBufferUsageFlags bda_flag = use_opt_layout ? VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT : 0u;

    struct PendingCopy {
        GpuBuffer staging;
        VkBuffer dst;
        VkDeviceSize size;
    };
    std::vector<PendingCopy> copies;
    auto stageUpload = [&](GpuBuffer& dst, VkBufferUsageFlags usage, const void* data, VkDeviceSize sz) -> bool {
        if (!createBuffer(sz, usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT, dev_flags, dst)) return false;
        GpuBuffer stg{};
        if (!createBuffer(sz, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, host_flags, stg)) return false;
        void* p = nullptr;
        tbl.vkMapMemory(dev, stg.memory, 0, sz, 0, &p);
        std::memcpy(p, data, static_cast<size_t>(sz));
        tbl.vkUnmapMemory(dev, stg.memory);
        copies.push_back({stg, dst.buffer, sz});
        return true;
    };

    bool ok = true;
    ok = ok && stageUpload(out_gpu_asset.asset_info_ubo, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, &info_ubo, sizeof(info_ubo));
    ok = ok && stageUpload(out_gpu_asset.mip_grids_ssbo, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           asset.mip_grids.data(), asset.mip_grids.size() * sizeof(CntcMipGridDesc));
    ok = ok && stageUpload(out_gpu_asset.latent_ssbo, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           asset.latent_data.data(), asset.latent_data.size());
    ok = ok && stageUpload(out_gpu_asset.channel_norms_ssbo, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           ch_norms.data(), ch_norms.size() * sizeof(GpuChannelNorm));
    ok = ok && stageUpload(out_gpu_asset.bc7_hints_ssbo, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           has_hints ? hints_tbl.payload.data() : kDummyHints,
                           has_hints ? hints_tbl.payload.size() : sizeof(kDummyHints));

    ok = ok && stageUpload(out_gpu_asset.cynnl_layers_ssbo, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           cynnl_layers.data(), cynnl_layers.size() * sizeof(GpuCynnlLayerDesc));
    ok = ok && stageUpload(out_gpu_asset.cynnl_fp16_params_ssbo, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           cynnl_fp16_params.data(), cynnl_fp16_params.size() * sizeof(uint16_t));
    ok = ok && stageUpload(out_gpu_asset.cynnl_int8_weights_ssbo, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           cynnl_int8_weights.data(), cynnl_int8_weights.size());
    ok = ok && stageUpload(out_gpu_asset.cynnl_int8_scales_ssbo, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           cynnl_int8_scales.data(), cynnl_int8_scales.size() * sizeof(float));
    ok = ok && stageUpload(out_gpu_asset.cynnl_float_params_ssbo, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           cynnl_float_params.data(), cynnl_float_params.size() * sizeof(float));

    ok = ok && stageUpload(out_gpu_asset.coop_layers_ssbo, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           coop_layers.data(), coop_layers.size() * sizeof(GpuCynnlCoopLayerMeta));
    ok = ok && stageUpload(out_gpu_asset.fp16_weights_ssbo, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | bda_flag,
                           coop_fp16_weights.data(), coop_fp16_weights.size() * sizeof(uint16_t));
    ok = ok && stageUpload(out_gpu_asset.fp16_biases_ssbo, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                           coop_fp16_biases.data(), coop_fp16_biases.size() * sizeof(uint16_t));

    if (ok && use_opt_layout && opt_byte_cursor > 0u) {
        if (!createBuffer(opt_byte_cursor,
                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                          dev_flags,
                          out_gpu_asset.coopvec_opt_weights_ssbo)) {
            use_opt_layout = false;
        }
    }

    if (ok) {
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        tbl.vkBeginCommandBuffer(cmd, &bi);

        for (const auto& c : copies) {
            VkBufferCopy copy{0, 0, c.size};
            tbl.vkCmdCopyBuffer(cmd, c.staging.buffer, c.dst, 1, &copy);
        }

#ifdef VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME
        // Convert RowMajor FP16 weights -> hardware InferencingOptimal layout directly on GPU!
        if (use_opt_layout &&
            tbl.vkCmdConvertCooperativeVectorMatrixNV != nullptr &&
            out_gpu_asset.fp16_weights_ssbo.device_address != 0 &&
            out_gpu_asset.coopvec_opt_weights_ssbo.device_address != 0) {
            cynnl_ctx_->barrierTransferToCompute(cmd);

            std::vector<VkConvertCooperativeVectorMatrixInfoNV> cinfos(num_layers);
            std::vector<size_t> dst_sizes(num_layers);
            for (uint32_t l = 0; l < num_layers; ++l) {
                const auto& cl = coop_layers[l];
                dst_sizes[l] = static_cast<size_t>(coop_opt_sizes[l]);
                VkConvertCooperativeVectorMatrixInfoNV ci{
                    VK_STRUCTURE_TYPE_CONVERT_COOPERATIVE_VECTOR_MATRIX_INFO_NV};
                ci.srcSize = static_cast<size_t>(cl.paddedOut) * cl.paddedIn * sizeof(uint16_t);
                ci.srcData.deviceAddress = out_gpu_asset.fp16_weights_ssbo.device_address +
                    static_cast<VkDeviceAddress>(cl.dstWeightHalfOff) * sizeof(uint16_t);
                ci.pDstSize = &dst_sizes[l];
                ci.dstData.deviceAddress = out_gpu_asset.coopvec_opt_weights_ssbo.device_address +
                    static_cast<VkDeviceAddress>(cl.optWeightByteOff);
                ci.srcComponentType = VK_COMPONENT_TYPE_FLOAT16_KHR;
                ci.dstComponentType = VK_COMPONENT_TYPE_FLOAT16_KHR;
                ci.numRows = cl.paddedOut;
                ci.numColumns = cl.paddedIn;
                ci.srcLayout = VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_ROW_MAJOR_NV;
                ci.srcStride = static_cast<size_t>(cl.paddedIn) * sizeof(uint16_t);
                ci.dstLayout = VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_INFERENCING_OPTIMAL_NV;
                ci.dstStride = 0;
                cinfos[l] = ci;
            }
            tbl.vkCmdConvertCooperativeVectorMatrixNV(cmd, num_layers, cinfos.data());
            cynnl_ctx_->barrierComputeToCompute(cmd);
        } else {
            use_opt_layout = false;
        }
#else
        use_opt_layout = false;
#endif

        tbl.vkEndCommandBuffer(cmd);

        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        tbl.vkQueueSubmit(transfer_queue, 1, &si, VK_NULL_HANDLE);
        tbl.vkQueueWaitIdle(transfer_queue);

        out_gpu_asset.width = asset.header.width;
        out_gpu_asset.height = asset.header.height;
        out_gpu_asset.num_channels = asset.header.num_channels;
        out_gpu_asset.num_mips = static_cast<uint32_t>(asset.mip_grids.size());
        out_gpu_asset.has_bc7_hints = has_hints;
        out_gpu_asset.coopvec_optimal_layout = use_opt_layout;
        out_gpu_asset.textures = asset.textures;
        out_gpu_asset.bc7_hints_table = std::move(hints_tbl);
    } else {
        destroyAsset(out_gpu_asset);
        if (out_error) *out_error = "Failed to allocate Vulkan GPU buffers for CntcAsset";
    }

    for (auto& c : copies) destroyBuffer(c.staging);
    tbl.vkFreeCommandBuffers(dev, cmd_pool, 1, &cmd);
    return ok;
}

void VulkanRuntime::destroyAsset(GpuAsset& gpu_asset) const {
    destroyBuffer(gpu_asset.asset_info_ubo);
    destroyBuffer(gpu_asset.mip_grids_ssbo);
    destroyBuffer(gpu_asset.latent_ssbo);
    destroyBuffer(gpu_asset.channel_norms_ssbo);
    destroyBuffer(gpu_asset.bc7_hints_ssbo);
    destroyBuffer(gpu_asset.cynnl_layers_ssbo);
    destroyBuffer(gpu_asset.cynnl_fp16_params_ssbo);
    destroyBuffer(gpu_asset.cynnl_int8_weights_ssbo);
    destroyBuffer(gpu_asset.cynnl_int8_scales_ssbo);
    destroyBuffer(gpu_asset.cynnl_float_params_ssbo);
    destroyBuffer(gpu_asset.coop_layers_ssbo);
    destroyBuffer(gpu_asset.fp16_weights_ssbo);
    destroyBuffer(gpu_asset.fp16_biases_ssbo);
    destroyBuffer(gpu_asset.coopvec_opt_weights_ssbo);
    gpu_asset = {};
}

} // namespace cyntc::runtime
