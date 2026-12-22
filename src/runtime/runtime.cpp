#include <cyntc/runtime/runtime.hpp>
#include <cyntc/runtime/shader_source.hpp>

#include "runtime_internal.hpp"

#include <cynnl/core/config.hpp>
#include <cynnl/core/types.hpp>
#include <cynnl/vk/shader_types.hpp>

#include <algorithm>
#include <cstring>
#include <vector>

namespace cyntc::runtime {

// =============================================================================================
// Internal helpers (runtime_internal.hpp)
// =============================================================================================
namespace detail {

std::string vkResultName(VkResult r) {
    switch (r) {
        case VK_SUCCESS: return "VK_SUCCESS";
        case VK_NOT_READY: return "VK_NOT_READY";
        case VK_TIMEOUT: return "VK_TIMEOUT";
        case VK_INCOMPLETE: return "VK_INCOMPLETE";
        case VK_ERROR_OUT_OF_HOST_MEMORY: return "VK_ERROR_OUT_OF_HOST_MEMORY";
        case VK_ERROR_OUT_OF_DEVICE_MEMORY: return "VK_ERROR_OUT_OF_DEVICE_MEMORY";
        case VK_ERROR_INITIALIZATION_FAILED: return "VK_ERROR_INITIALIZATION_FAILED";
        case VK_ERROR_DEVICE_LOST: return "VK_ERROR_DEVICE_LOST";
        case VK_ERROR_MEMORY_MAP_FAILED: return "VK_ERROR_MEMORY_MAP_FAILED";
        case VK_ERROR_FEATURE_NOT_PRESENT: return "VK_ERROR_FEATURE_NOT_PRESENT";
        case VK_ERROR_FORMAT_NOT_SUPPORTED: return "VK_ERROR_FORMAT_NOT_SUPPORTED";
        case VK_ERROR_TOO_MANY_OBJECTS: return "VK_ERROR_TOO_MANY_OBJECTS";
        case VK_ERROR_FRAGMENTED_POOL: return "VK_ERROR_FRAGMENTED_POOL";
        case VK_ERROR_OUT_OF_POOL_MEMORY: return "VK_ERROR_OUT_OF_POOL_MEMORY";
        case VK_ERROR_INVALID_SHADER_NV: return "VK_ERROR_INVALID_SHADER_NV";
        default: return "VkResult " + std::to_string(static_cast<int>(r));
    }
}

std::string vkFailMessage(const char* what, VkResult r) {
    return std::string(what) + " failed (" + vkResultName(r) + ")";
}

std::string statusMessage(const char* what, const cynnl::Status& st) {
    std::string msg = std::string(what) + ": " + st.message;
    if (st.code == cynnl::StatusCode::DeviceError && st.vkResult != 0) {
        msg += " [" + vkResultName(static_cast<VkResult>(st.vkResult)) + "]";
    }
    return msg;
}

bool SubmitCache::ensure(const cynnl::vk::VkContext& ctx, VkQueue queue, VkCommandPool pool, uint32_t ring_size,
                         std::string* out_error) {
    if (queue == VK_NULL_HANDLE || pool == VK_NULL_HANDLE) {
        return fail(out_error, "A valid VkQueue and VkCommandPool are required");
    }
    if (sc_.valid() && queue_ == queue && pool_ == pool) {
        return true;
    }
    sc_.destroy(); // waits for the previous queue/pool's submissions, frees its command buffers
    cynnl::vk::SubmitContextDesc desc{};
    desc.ringSize = std::max(1u, ring_size);
    desc.commandPool = pool;
    desc.poolAllowsCommandBufferReset = false; // unknown host pool flags: free + reallocate on reuse
    auto res = cynnl::vk::SubmitContext::create(ctx, queue, desc);
    if (!res.ok()) {
        queue_ = VK_NULL_HANDLE;
        pool_ = VK_NULL_HANDLE;
        return fail(out_error, statusMessage("SubmitContext::create", res.status()));
    }
    sc_ = std::move(res.value());
    queue_ = queue;
    pool_ = pool;
    return true;
}

bool SubmitCache::submitAndWait(const cynnl::vk::VkContext& ctx, VkQueue queue, VkCommandPool pool,
                                const std::function<void(VkCommandBuffer)>& record, std::string* out_error,
                                const char* what) {
    if (!ensure(ctx, queue, pool, 2u, out_error)) return false;
    auto ticket = sc_.submitAsync(record);
    if (!ticket.ok()) {
        return fail(out_error, statusMessage(what, ticket.status()));
    }
    if (auto st = sc_.wait(ticket.value()); !st.ok()) {
        return fail(out_error, statusMessage(what, st));
    }
    return true;
}

void SubmitCache::reset() noexcept {
    sc_.destroy();
    queue_ = VK_NULL_HANDLE;
    pool_ = VK_NULL_HANDLE;
}

bool TimestampPool::ensure(const VulkanRuntime& rt, uint32_t query_count, std::string* out_error) {
    if (pool_ != VK_NULL_HANDLE && count_ >= query_count) return true;
    destroy(rt);
    VkQueryPoolCreateInfo qpci{};
    qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpci.queryCount = query_count;
    if (const VkResult r = rt.vk().vkCreateQueryPool(rt.device(), &qpci, rt.allocationCallbacks(), &pool_); r != VK_SUCCESS) {
        pool_ = VK_NULL_HANDLE;
        return fail(out_error, vkFailMessage("vkCreateQueryPool", r));
    }
    count_ = query_count;
    return true;
}

bool TimestampPool::read(const VulkanRuntime& rt, uint32_t first, uint32_t count, uint64_t* out,
                         std::string* out_error) const {
    if (pool_ == VK_NULL_HANDLE || first + count > count_) {
        return fail(out_error, "Timestamp query pool not initialized");
    }
    const VkResult r = rt.vk().vkGetQueryPoolResults(
        rt.device(), pool_, first, count, sizeof(uint64_t) * count, out, sizeof(uint64_t),
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    if (r != VK_SUCCESS) {
        return fail(out_error, vkFailMessage("vkGetQueryPoolResults", r));
    }
    return true;
}

void TimestampPool::destroy(const VulkanRuntime& rt) noexcept {
    if (pool_ != VK_NULL_HANDLE && rt.isInitialized()) {
        rt.vk().vkDestroyQueryPool(rt.device(), pool_, rt.allocationCallbacks());
    }
    pool_ = VK_NULL_HANDLE;
    count_ = 0;
}

} // namespace detail

namespace {

using detail::fail;
using detail::vkFailMessage;

// Mirrors cyntc_types.slang CntcGpuAssetInfo (64 bytes)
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
    uint32_t grid_flags;
    uint32_t pad[3];
};
static_assert(sizeof(GpuAssetInfoUbo) == 64);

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

template <typename T>
T readUnaligned(const uint8_t* p) noexcept {
    T v{};
    std::memcpy(&v, p, sizeof(T));
    return v;
}

bool isBcFormat(VkFormat f) noexcept {
    return f >= VK_FORMAT_BC1_RGB_UNORM_BLOCK && f <= VK_FORMAT_BC7_SRGB_BLOCK;
}

bool isAstcLdrFormat(VkFormat f) noexcept {
    return f >= VK_FORMAT_ASTC_4x4_UNORM_BLOCK && f <= VK_FORMAT_ASTC_12x12_SRGB_BLOCK;
}

// Scans a VkDeviceCreateInfo::pNext chain for VkPhysicalDeviceFeatures2 (core 1.0 features).
const VkPhysicalDeviceFeatures* findCoreFeatures(const void* chain) noexcept {
    for (auto* base = static_cast<const VkBaseInStructure*>(chain); base != nullptr; base = base->pNext) {
        if (base->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2) {
            return &reinterpret_cast<const VkPhysicalDeviceFeatures2*>(base)->features;
        }
    }
    return nullptr;
}

// Bounds checks for everything uploadAsset() reads from the asset and everything the decode shaders
// address through the uploaded buffers. Complements cyntc::validateAsset (which is called first).
bool validateUploadBounds(const CntcAsset& a, std::string* err) {
    const auto& h = a.header;
    if (h.width > 65536u || h.height > 65536u) {
        return fail(err, "Asset dimensions exceed 65536");
    }
    if (h.num_channels == 0 || h.num_channels > kMaxChannels || h.num_channels > kMaxOutDim) {
        return fail(err, "Asset num_channels out of range");
    }
    if (a.textures.empty() || a.textures.size() > kMaxTextures) {
        return fail(err, "Asset texture count out of range");
    }
    for (size_t i = 0; i < a.textures.size(); ++i) {
        const auto& t = a.textures[i];
        if (t.channel_count == 0 || t.channel_count > 4u ||
            static_cast<uint32_t>(t.first_channel) + t.channel_count > h.num_channels) {
            return fail(err, "Texture " + std::to_string(i) + ": channel slice out of range (1..4 channels inside num_channels)");
        }
        if (t.color_space > static_cast<uint8_t>(ColorSpace::HDR_Log) ||
            t.desktop_format > static_cast<uint8_t>(DesktopFormat::BC7) ||
            t.arm_format > static_cast<uint8_t>(ArmFormat::ASTC_6x6)) {
            return fail(err, "Texture " + std::to_string(i) + ": invalid color space or format enum");
        }
    }
    if (a.mip_grids.empty() || a.mip_grids.size() > kMaxMips) {
        return fail(err, "Asset mip count out of range");
    }
    const auto& gh = a.grid_header;
    if (gh.latent_format > static_cast<uint8_t>(LatentFormat::Float16)) {
        return fail(err, "Invalid latent_format");
    }
    const uint64_t bpe = (gh.latent_format == static_cast<uint8_t>(LatentFormat::Float16)) ? 2u : 1u;
    const uint64_t latent_size = a.latent_data.size();
    for (size_t m = 0; m < a.mip_grids.size(); ++m) {
        const auto& mg = a.mip_grids[m];
        const struct { uint32_t w, h, off, size, ch; } grids[2] = {
            {mg.g0_width, mg.g0_height, mg.g0_byte_offset, mg.g0_byte_size, gh.grid0_channels},
            {mg.g1_width, mg.g1_height, mg.g1_byte_offset, mg.g1_byte_size, gh.grid1_channels},
        };
        for (const auto& g : grids) {
            if (g.ch == 0u) continue;
            const uint64_t need = static_cast<uint64_t>(g.w) * g.h * g.ch * bpe;
            if (g.w == 0u || g.h == 0u || (g.off & 3u) != 0u || need > g.size ||
                static_cast<uint64_t>(g.off) + g.size > latent_size) {
                return fail(err, "Mip " + std::to_string(m) + ": latent grid dimensions/offset out of latent_data bounds");
            }
        }
    }

    const CntcMlpHeader* mlp = a.findMlp(gh.mlp_id);
    if (!mlp) {
        return fail(err, "grid_header.mlp_id does not reference an MLP");
    }
    if (mlp->num_layers == 0 || mlp->num_layers > kMaxLayers) {
        return fail(err, "MLP num_layers out of range");
    }
    if (mlp->weight_format > static_cast<uint8_t>(WeightFormat::Float16) ||
        mlp->activation > static_cast<uint8_t>(ActivationType::LeakyReLU)) {
        return fail(err, "MLP weight_format / activation enum out of range");
    }
    for (uint32_t l = 0; l <= mlp->num_layers; ++l) {
        const uint32_t d = mlp->layer_dims[l];
        if (d == 0u || d > kMaxHiddenDim || (l == 0 && d > kMaxInDim)) {
            return fail(err, "MLP layer_dims[" + std::to_string(l) + "] out of range");
        }
    }
    if (mlp->layer_dims[mlp->num_layers] < h.num_channels) {
        return fail(err, "MLP output dim smaller than num_channels");
    }
    const uint64_t data_off = mlp->data_offset;
    const uint64_t data_size = mlp->data_size;
    if (data_off + data_size > a.mlp_payload.size()) {
        return fail(err, "MLP payload range exceeds mlp_payload");
    }
    if (static_cast<uint64_t>(mlp->num_layers) * sizeof(CntcLayerMeta) > data_size) {
        return fail(err, "MLP payload too small for its layer table");
    }
    const uint64_t w_bpe = (mlp->weight_format == static_cast<uint8_t>(WeightFormat::Float16)) ? 2u : 1u;
    for (uint32_t l = 0; l < mlp->num_layers; ++l) {
        const auto meta = readUnaligned<CntcLayerMeta>(a.mlp_payload.data() + data_off + l * sizeof(CntcLayerMeta));
        const uint64_t in = mlp->layer_dims[l];
        const uint64_t out = mlp->layer_dims[l + 1];
        if (static_cast<uint64_t>(meta.weights_offset) + in * out * w_bpe > data_size ||
            static_cast<uint64_t>(meta.scales_offset) + out * sizeof(float) > data_size ||
            static_cast<uint64_t>(meta.biases_offset) + out * sizeof(float) > data_size) {
            return fail(err, "MLP layer " + std::to_string(l) + ": weights/scales/biases out of payload bounds");
        }
    }
    return true;
}

bool validateHints(const CntcAsset& a, const Bc7HintsTable& t, std::string* err) {
    for (const auto& e : t.entries) {
        if (e.texture_index >= a.textures.size() || e.mip_level >= a.mip_grids.size()) {
            return fail(err, "BCH7 hint entry references a missing texture or mip");
        }
        const uint32_t mw = std::max(1u, a.header.width >> e.mip_level);
        const uint32_t mh = std::max(1u, a.header.height >> e.mip_level);
        const uint32_t bx = (mw + 3u) / 4u;
        const uint32_t by = (mh + 3u) / 4u;
        if (e.blocks_x != bx || e.blocks_y != by ||
            e.byte_offset > 0x7FFFFFFFu ||
            static_cast<uint64_t>(e.byte_offset) + static_cast<uint64_t>(bx) * by > t.payload.size()) {
            return fail(err, "BCH7 hint entry dimensions/offset out of payload bounds");
        }
    }
    return true;
}

} // namespace

VkFormat toVkFormat(DesktopFormat fmt, ColorSpace cs) noexcept {
    if (cs == ColorSpace::HDR_Log && !keepsHdr(fmt)) return VK_FORMAT_UNDEFINED;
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
    if (cs == ColorSpace::HDR_Log && !keepsHdr(fmt)) return VK_FORMAT_UNDEFINED;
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

// =============================================================================================
// VulkanRuntime
// =============================================================================================
struct VulkanRuntime::Impl {
    cynnl::vk::DeviceAllocator allocator;
    detail::SubmitCache upload_submit;
    GpuBuffer staging{}; // host-visible upload staging, grow-on-demand (kept when <= kKeepStagingBytes)
    PFN_vkGetPhysicalDeviceFormatProperties get_format_props = nullptr;
    const cynnl::vk::IShaderBinarySource* shader_source = nullptr;
    bool device_address_buffers = false;
};

namespace {
constexpr VkDeviceSize kKeepStagingBytes = 16ull << 20;
}

VulkanRuntime::VulkanRuntime() = default;

VulkanRuntime::~VulkanRuntime() {
    shutdown();
}

cynnl::vk::DeviceAllocator& VulkanRuntime::deviceAllocator() const noexcept {
    return impl_->allocator;
}

bool VulkanRuntime::init(const RuntimeCreateInfo& info, std::string* out_error) {
    shutdown();
    if (!info.context.valid() || info.context.device() == VK_NULL_HANDLE) {
        return fail(out_error, "RuntimeCreateInfo::context must be a valid cynnl::vk::VkContext created by the host");
    }
    const auto& hc = info.context.capabilities();
    if (info.device_address_buffers && !(hc.supportsBufferDeviceAddress && hc.supportsInt64)) {
        return fail(out_error,
                    "RuntimeCreateInfo::device_address_buffers needs bufferDeviceAddress and shaderInt64 "
                    "enabled on the VkDevice");
    }
    cynnl_ctx_.emplace(info.context);

    auto alloc_res = cynnl::vk::DeviceAllocator::create(*cynnl_ctx_);
    if (!alloc_res.ok()) {
        const std::string msg = detail::statusMessage("cynnl::vk::DeviceAllocator::create", alloc_res.status());
        cynnl_ctx_.reset();
        return fail(out_error, msg);
    }
    impl_ = std::make_unique<Impl>();
    impl_->allocator = std::move(alloc_res.value());
    impl_->shader_source = info.shader_source;
    impl_->device_address_buffers = info.device_address_buffers;

    // CyNNL capabilities are "supported AND enabled" (and honour the host's
    // disableCooperativeVector / disableCooperativeMatrix).
    caps_.device_name = hc.deviceName;
    caps_.enabled_features_known = hc.enabledFeaturesKnown;
    caps_.timestamp_period_ns = hc.timestampPeriodNs;
    caps_.subgroup_size = hc.subgroupSize;
    caps_.min_subgroup_size = hc.minSubgroupSize;
    caps_.max_subgroup_size = hc.maxSubgroupSize;
    caps_.supports_fp16 = hc.supportsFp16;
    caps_.supports_dp4a = hc.supportsDp4a;
    caps_.supports_float32_atomic_add = hc.supportsFloat32AtomicAdd;
    caps_.supports_subgroup_size_control = hc.supportsSubgroupSizeControl && hc.supportsComputeFullSubgroups;
    caps_.coop_matrix_use_wave32_control =
        caps_.supports_subgroup_size_control && hc.minSubgroupSize <= 32u && hc.maxSubgroupSize >= 32u;
    caps_.supports_device_addresses = info.device_address_buffers;

    const bool wave32_guaranteed =
        caps_.coop_matrix_use_wave32_control ||
        (hc.subgroupSize == 32u && hc.minSubgroupSize == 32u && hc.maxSubgroupSize == 32u);

    caps_.supports_coop_matrix = hc.canUseCoopMat16x16x16 && hc.coopMatSupportsFp16Accum && wave32_guaranteed;
    caps_.supports_coop_vector = hc.supportsCoopVec;
    caps_.supports_coop_vec_optimal_layout =
        caps_.supports_coop_vector && hc.supportsBufferDeviceAddress && hc.coopVecSupportsOptimalLayout;

    // Texture compression features: supported AND enabled (chain) AND not opted out. The instance
    // functions are the ones VkContext::create loaded into volk (volkLoadInstanceOnly).
    impl_->get_format_props = vkGetPhysicalDeviceFormatProperties;
    VkPhysicalDeviceFeatures supported{};
    if (vkGetPhysicalDeviceFeatures != nullptr) {
        vkGetPhysicalDeviceFeatures(cynnl_ctx_->physicalDevice(), &supported);
    }
    bool bc_enabled = true;
    bool astc_enabled = true;
    if (info.enabled_feature_chain != nullptr) {
        // VkPhysicalDeviceFeatures2 in pNext is the only way to enable core features alongside a
        // pNext feature chain; without it no core feature (BC/ASTC included) was enabled.
        const VkPhysicalDeviceFeatures* enabled = findCoreFeatures(info.enabled_feature_chain);
        bc_enabled = enabled && enabled->textureCompressionBC == VK_TRUE;
        astc_enabled = enabled && enabled->textureCompressionASTC_LDR == VK_TRUE;
    }
    caps_.supports_bc_textures =
        info.enable_texture_compression_bc && bc_enabled && supported.textureCompressionBC == VK_TRUE;
    caps_.supports_astc_ldr_textures =
        info.enable_texture_compression_astc_ldr && astc_enabled && supported.textureCompressionASTC_LDR == VK_TRUE;

    if (caps_.supports_astc_ldr_textures && impl_->get_format_props) {
        VkFormatProperties fp{};
        impl_->get_format_props(cynnl_ctx_->physicalDevice(), VK_FORMAT_ASTC_4x4_UNORM_BLOCK, &fp);
        caps_.supports_astc_hw = (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) != 0;
    }
    return true;
}

std::span<const uint32_t> VulkanRuntime::programSpirv(std::string_view name) const noexcept {
    if (impl_ && impl_->shader_source != nullptr) {
        const auto words = impl_->shader_source->spirv(name);
        if (!words.empty()) return words;
    }
    return embeddedSpirv(name);
}

void VulkanRuntime::shutdown() {
    if (impl_) {
        impl_->upload_submit.reset();
        destroyBuffer(impl_->staging);
        impl_.reset(); // releases the allocator (blocks are freed once no sub-allocation remains)
    }
    cynnl_ctx_.reset();
    caps_ = {};
}

bool VulkanRuntime::createBuffer(
    VkDeviceSize size,
    VkBufferUsageFlags usage,
    VkMemoryPropertyFlags mem_flags,
    GpuBuffer& out_buf,
    std::string* out_error) const {
    out_buf = {};
    if (!cynnl_ctx_) return fail(out_error, "VulkanRuntime not initialized");
    const auto& tbl = cynnl_ctx_->table();
    VkDevice dev = cynnl_ctx_->device();

    out_buf.size = std::max<VkDeviceSize>(size, 16);
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = out_buf.size;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (const VkResult r = tbl.vkCreateBuffer(dev, &bci, cynnl_ctx_->allocationCallbacks(), &out_buf.buffer); r != VK_SUCCESS) {
        out_buf = {};
        return fail(out_error, vkFailMessage("vkCreateBuffer", r));
    }

    VkMemoryRequirements req{};
    tbl.vkGetBufferMemoryRequirements(dev, out_buf.buffer, &req);
    auto idx_res = cynnl_ctx_->findMemoryType(req.memoryTypeBits, mem_flags);
    if (!idx_res.ok() && (mem_flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) == 0u) {
        idx_res = cynnl_ctx_->findMemoryType(req.memoryTypeBits, 0u, mem_flags);
    }
    if (!idx_res.ok()) {
        tbl.vkDestroyBuffer(dev, out_buf.buffer, cynnl_ctx_->allocationCallbacks());
        out_buf = {};
        return fail(out_error, "No Vulkan memory type matches the requested buffer properties");
    }

    const bool need_bda = (usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) != 0;
    VkMemoryAllocateFlagsInfo flags_info{};
    flags_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    flags_info.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;

    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = idx_res.value();
    if (need_bda) mai.pNext = &flags_info;

    if (const VkResult r = tbl.vkAllocateMemory(dev, &mai, cynnl_ctx_->allocationCallbacks(), &out_buf.memory); r != VK_SUCCESS) {
        tbl.vkDestroyBuffer(dev, out_buf.buffer, cynnl_ctx_->allocationCallbacks());
        out_buf = {};
        return fail(out_error, vkFailMessage("vkAllocateMemory", r));
    }
    out_buf.memory_size = req.size;
    cynnl_ctx_->noteDeviceMemoryAllocated(req.size); // CyNNL's per-context device memory statistics
    if (const VkResult r = tbl.vkBindBufferMemory(dev, out_buf.buffer, out_buf.memory, 0); r != VK_SUCCESS) {
        destroyBuffer(out_buf);
        return fail(out_error, vkFailMessage("vkBindBufferMemory", r));
    }
    if (need_bda && tbl.vkGetBufferDeviceAddress != nullptr) {
        VkBufferDeviceAddressInfo bdai{};
        bdai.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
        bdai.buffer = out_buf.buffer;
        out_buf.device_address = tbl.vkGetBufferDeviceAddress(dev, &bdai);
    }
    return true;
}

bool VulkanRuntime::createSuballocatedBuffer(
    VkDeviceSize size,
    VkBufferUsageFlags usage,
    VkMemoryPropertyFlags required_flags,
    GpuBuffer& out_buf,
    std::string* out_error,
    VkMemoryPropertyFlags preferred_flags) const {
    out_buf = {};
    if (!cynnl_ctx_ || !impl_) return fail(out_error, "VulkanRuntime not initialized");
    const auto& tbl = cynnl_ctx_->table();
    VkDevice dev = cynnl_ctx_->device();

    out_buf.size = std::max<VkDeviceSize>(size, 16);
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = out_buf.size;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (const VkResult r = tbl.vkCreateBuffer(dev, &bci, cynnl_ctx_->allocationCallbacks(), &out_buf.buffer); r != VK_SUCCESS) {
        out_buf = {};
        return fail(out_error, vkFailMessage("vkCreateBuffer", r));
    }
    VkMemoryRequirements req{};
    tbl.vkGetBufferMemoryRequirements(dev, out_buf.buffer, &req);
    if ((usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) != 0u) {
        // Device addresses handed to vkCmdConvertCooperativeVectorMatrixNV must be 64-byte aligned
        // (VUID-...-pInfo-10084/10085); a dedicated allocation used to guarantee it implicitly.
        req.alignment = std::max<VkDeviceSize>(req.alignment, 64);
    }

    auto alloc = impl_->allocator.allocate(req, required_flags, preferred_flags, cynnl::vk::AllocationTiling::Linear);
    if (!alloc.ok() && (required_flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0u &&
        (required_flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) == 0u) {
        // Device-local is a preference for GPU-only buffers (UMA / exotic heaps).
        alloc = impl_->allocator.allocate(req, required_flags & ~VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                          preferred_flags | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                          cynnl::vk::AllocationTiling::Linear);
    }
    if (!alloc.ok()) {
        tbl.vkDestroyBuffer(dev, out_buf.buffer, cynnl_ctx_->allocationCallbacks());
        out_buf = {};
        return fail(out_error, detail::statusMessage("DeviceAllocator::allocate", alloc.status()));
    }
    out_buf.allocation = alloc.value();
    out_buf.memory = out_buf.allocation.memory;
    if (const VkResult r = tbl.vkBindBufferMemory(dev, out_buf.buffer, out_buf.allocation.memory,
                                                  out_buf.allocation.offset);
        r != VK_SUCCESS) {
        destroyBuffer(out_buf);
        return fail(out_error, vkFailMessage("vkBindBufferMemory", r));
    }
    if ((usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) != 0 && tbl.vkGetBufferDeviceAddress != nullptr) {
        VkBufferDeviceAddressInfo bdai{};
        bdai.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
        bdai.buffer = out_buf.buffer;
        out_buf.device_address = tbl.vkGetBufferDeviceAddress(dev, &bdai);
    }
    return true;
}

void VulkanRuntime::destroyBuffer(GpuBuffer& buf) const {
    if (!cynnl_ctx_) {
        buf = {};
        return;
    }
    const auto& tbl = cynnl_ctx_->table();
    VkDevice dev = cynnl_ctx_->device();
    if (buf.buffer != VK_NULL_HANDLE) tbl.vkDestroyBuffer(dev, buf.buffer, cynnl_ctx_->allocationCallbacks());
    if (buf.allocation.valid()) {
        if (impl_) impl_->allocator.free(buf.allocation);
    } else if (buf.memory != VK_NULL_HANDLE) {
        tbl.vkFreeMemory(dev, buf.memory, cynnl_ctx_->allocationCallbacks());
        cynnl_ctx_->noteDeviceMemoryFreed(buf.memory_size);
    }
    buf = {};
}

bool VulkanRuntime::isFormatUsable(VkFormat format, std::string* out_reason) const {
    if (!cynnl_ctx_ || !impl_) return fail(out_reason, "VulkanRuntime not initialized");
    if (format == VK_FORMAT_UNDEFINED) return fail(out_reason, "VK_FORMAT_UNDEFINED");
    if (isBcFormat(format) && !caps_.supports_bc_textures) {
        return fail(out_reason,
                    "BCn image format requires VkPhysicalDeviceFeatures::textureCompressionBC, which is not "
                    "enabled on this VkDevice (or not supported)");
    }
    if (isAstcLdrFormat(format) && !caps_.supports_astc_ldr_textures) {
        return fail(out_reason,
                    "ASTC image format requires VkPhysicalDeviceFeatures::textureCompressionASTC_LDR, which is not "
                    "enabled on this VkDevice (or not supported); decode ASTC to block buffers instead");
    }
    if (impl_->get_format_props) {
        VkFormatProperties fp{};
        impl_->get_format_props(cynnl_ctx_->physicalDevice(), format, &fp);
        const VkFormatFeatureFlags need = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
        if ((fp.optimalTilingFeatures & need) != need) {
            return fail(out_reason, "Format " + std::to_string(static_cast<int>(format)) +
                                        " does not support optimal-tiling sampling + transfer on this device");
        }
    }
    return true;
}

bool VulkanRuntime::createCompressedImage(
    uint32_t width,
    uint32_t height,
    uint32_t mip_levels,
    VkFormat format,
    VkImageUsageFlags usage,
    GpuCompressedImage& out_img,
    std::string* out_error) const {
    out_img = {};
    if (!cynnl_ctx_ || !impl_) return fail(out_error, "VulkanRuntime not initialized");
    if (width == 0u || height == 0u) return fail(out_error, "Compressed image extent must be non-zero");
    if (!isFormatUsable(format, out_error)) return false;
    const auto& tbl = cynnl_ctx_->table();
    VkDevice dev = cynnl_ctx_->device();

    uint32_t max_mips = 1u;
    for (uint32_t d = std::max(width, height); d > 1u; d >>= 1u) ++max_mips;

    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = format;
    ici.extent = {width, height, 1};
    ici.mipLevels = std::clamp(mip_levels, 1u, max_mips);
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = usage;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    if (const VkResult r = tbl.vkCreateImage(dev, &ici, cynnl_ctx_->allocationCallbacks(), &out_img.image); r != VK_SUCCESS) {
        out_img = {};
        return fail(out_error, vkFailMessage("vkCreateImage", r));
    }

    VkMemoryRequirements req{};
    tbl.vkGetImageMemoryRequirements(dev, out_img.image, &req);
    auto alloc = impl_->allocator.allocate(req, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0,
                                           cynnl::vk::AllocationTiling::Optimal);
    if (!alloc.ok()) {
        alloc = impl_->allocator.allocate(req, 0, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                          cynnl::vk::AllocationTiling::Optimal);
    }
    if (!alloc.ok()) {
        destroyCompressedImage(out_img);
        return fail(out_error, detail::statusMessage("DeviceAllocator::allocate (image)", alloc.status()));
    }
    out_img.allocation = alloc.value();
    out_img.memory = out_img.allocation.memory;
    if (const VkResult r = tbl.vkBindImageMemory(dev, out_img.image, out_img.allocation.memory,
                                                 out_img.allocation.offset);
        r != VK_SUCCESS) {
        destroyCompressedImage(out_img);
        return fail(out_error, vkFailMessage("vkBindImageMemory", r));
    }

    VkImageViewCreateInfo vci{};
    vci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vci.image = out_img.image;
    vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vci.format = format;
    vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, ici.mipLevels, 0, 1};
    if (const VkResult r = tbl.vkCreateImageView(dev, &vci, cynnl_ctx_->allocationCallbacks(), &out_img.view); r != VK_SUCCESS) {
        out_img.view = VK_NULL_HANDLE;
        destroyCompressedImage(out_img);
        return fail(out_error, vkFailMessage("vkCreateImageView", r));
    }

    out_img.format = format;
    out_img.width = width;
    out_img.height = height;
    out_img.mip_levels = ici.mipLevels;
    return true;
}

void VulkanRuntime::destroyCompressedImage(GpuCompressedImage& img) const {
    if (!cynnl_ctx_) {
        img = {};
        return;
    }
    const auto& tbl = cynnl_ctx_->table();
    VkDevice dev = cynnl_ctx_->device();
    if (img.view != VK_NULL_HANDLE) tbl.vkDestroyImageView(dev, img.view, cynnl_ctx_->allocationCallbacks());
    if (img.image != VK_NULL_HANDLE) tbl.vkDestroyImage(dev, img.image, cynnl_ctx_->allocationCallbacks());
    if (img.allocation.valid()) {
        if (impl_) impl_->allocator.free(img.allocation);
    } else if (img.memory != VK_NULL_HANDLE) {
        tbl.vkFreeMemory(dev, img.memory, cynnl_ctx_->allocationCallbacks());
    }
    img = {};
}

namespace {

// CPU side of an asset upload: the packed buffers and their device destinations. Built twice for
// one upload (createAsset sizes the buffers, recordAssetUpload fills the staging) with the same
// inputs, so both see the same bytes. Not movable once built (sections point into it).
struct UploadPlan {
    struct Section {
        GpuBuffer GpuAsset::*dst;
        VkBufferUsageFlags usage;
        const void* data;
        VkDeviceSize size;
        VkDeviceSize staging_offset;
    };
    GpuAssetInfoUbo info_ubo{};
    std::vector<GpuCynnlLayerDesc> cynnl_layers;
    std::vector<uint16_t> cynnl_fp16_params;
    std::vector<float> cynnl_float_params;
    std::vector<uint8_t> cynnl_int8_weights;
    std::vector<float> cynnl_int8_scales;
    std::vector<GpuCynnlCoopLayerMeta> coop_layers;
    std::vector<uint16_t> coop_fp16_weights;
    std::vector<uint16_t> coop_fp16_biases;
    std::vector<uint64_t> coop_opt_sizes;
    std::vector<GpuChannelNorm> ch_norms;
    Bc7HintsTable hints;
    std::vector<Section> sections;
    VkDeviceSize staging_bytes = 0;
    uint64_t opt_bytes = 0;       // InferencingOptimal weights buffer (0: not used)
    uint32_t num_layers = 0;
    bool use_opt_layout = false;
    bool coopvec_compatible = false;
    bool has_hints = false;

    UploadPlan() = default;
    UploadPlan(const UploadPlan&) = delete;
    UploadPlan& operator=(const UploadPlan&) = delete;
};

constexpr uint8_t kDummyHints[16] = {
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};

// Validates `asset` and packs it. want_opt_layout: try the CoopVec InferencingOptimal layout (the
// size query is a host call); plan.use_opt_layout tells whether it is used.
bool buildUploadPlan(const cynnl::vk::VkContext& ctx, const CntcAsset& asset, bool apply_denorm,
                     bool want_opt_layout, UploadPlan& plan, std::string* out_error) {
    if (auto vr = validateAsset(asset); !vr) {
        return fail(out_error, "Invalid CntcAsset: " + vr.error);
    }
    if (std::string err; !validateUploadBounds(asset, &err)) {
        return fail(out_error, "Malformed CntcAsset: " + err);
    }

    const CntcMlpHeader* active_mlp = asset.findMlp(asset.grid_header.mlp_id); // non-null (validated)

    auto& info_ubo = plan.info_ubo;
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
    info_ubo.grid_flags = asset.grid_header.flags;

    // Unpack active MLP directly into CyNNL's inline & cooperative parameter layouts.
    // Every offset below was bounds-checked by validateUploadBounds(); reads are unaligned-safe.
    const uint8_t* mlp_base = asset.mlp_payload.data() + active_mlp->data_offset;
    const uint32_t num_layers = active_mlp->num_layers;
    CntcLayerMeta metas[kMaxLayers]{};
    std::memcpy(metas, mlp_base, num_layers * sizeof(CntcLayerMeta));
    const auto wfmt = static_cast<WeightFormat>(active_mlp->weight_format);

    auto& cynnl_layers = plan.cynnl_layers;
    cynnl_layers.assign(num_layers, GpuCynnlLayerDesc{});
    auto& cynnl_fp16_params = plan.cynnl_fp16_params;
    auto& cynnl_float_params = plan.cynnl_float_params;
    auto& cynnl_int8_weights = plan.cynnl_int8_weights;
    auto& cynnl_int8_scales = plan.cynnl_int8_scales;

    auto& coop_layers = plan.coop_layers;
    coop_layers.assign(num_layers, GpuCynnlCoopLayerMeta{});
    auto& coop_fp16_weights = plan.coop_fp16_weights;
    auto& coop_fp16_biases = plan.coop_fp16_biases;
    auto& coop_opt_sizes = plan.coop_opt_sizes;
    coop_opt_sizes.assign(num_layers, 0);

    bool use_opt_layout = want_opt_layout;
    uint64_t opt_byte_cursor = 0;

    // Mode A CoopVec shader instantiates cynnlMlpEvalCoopVec<16|32|64> from the first hidden width.
    const uint32_t first_hidden_pad = cynnl::alignUp16(active_mlp->layer_dims[1]);
    bool coopvec_compatible = num_layers >= 2u &&
        (first_hidden_pad == 16u || first_hidden_pad == 32u || first_hidden_pad == 64u);

    auto weightAt = [&](const uint8_t* w_ptr, uint32_t o, uint32_t k, uint32_t in_dim, float ws,
                        float& wf, uint16_t& wh, int8_t& wi) {
        if (wfmt == WeightFormat::Float16) {
            wh = readUnaligned<uint16_t>(w_ptr + (static_cast<size_t>(o) * in_dim + k) * 2u);
            wf = cynnl::halfBitsToFloat(wh);
            wi = 0;
        } else {
            wi = static_cast<int8_t>(w_ptr[static_cast<size_t>(o) * in_dim + k]);
            wf = static_cast<float>(wi) * ws;
            wh = cynnl::floatToHalfBits(wf);
        }
    };

    for (uint32_t l = 0; l < num_layers; ++l) {
        const uint32_t in_dim = active_mlp->layer_dims[l];
        const uint32_t out_dim = active_mlp->layer_dims[l + 1];
        const bool is_last = (l + 1u == num_layers);
        const uint32_t act_id = toCynnlActivationId(active_mlp->activation, is_last);
        if (!is_last && cynnl::alignUp16(out_dim) != first_hidden_pad) coopvec_compatible = false;

        const auto& meta = metas[l];
        const uint8_t* w_ptr = mlp_base + meta.weights_offset;
        const uint8_t* scales = mlp_base + meta.scales_offset;
        const uint8_t* biases = mlp_base + meta.biases_offset;
        auto scaleAt = [&](uint32_t o) { return readUnaligned<float>(scales + o * sizeof(float)); };
        auto biasAt = [&](uint32_t o) { return readUnaligned<float>(biases + o * sizeof(float)); };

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
            const float ws = scaleAt(o);
            cynnl_int8_scales.push_back(ws);
            for (uint32_t k = 0; k < in_dim; ++k) {
                float wf = 0.0f;
                uint16_t wh = 0;
                int8_t wi = 0;
                weightAt(w_ptr, o, k, in_dim, ws, wf, wh, wi);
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
            cynnl_float_params.push_back(biasAt(o));
            cynnl_fp16_params.push_back(cynnl::floatToHalfBits(biasAt(o)));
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
                const float ws = scaleAt(o);
                for (uint32_t k = 0; k < pad_in; ++k) {
                    if (k < in_dim) {
                        float wf = 0.0f;
                        uint16_t wh = 0;
                        int8_t wi = 0;
                        weightAt(w_ptr, o, k, in_dim, ws, wf, wh, wi);
                        coop_fp16_weights.push_back(wh);
                    } else {
                        coop_fp16_weights.push_back(0);
                    }
                }
                coop_fp16_biases.push_back(cynnl::floatToHalfBits(biasAt(o)));
            } else {
                for (uint32_t k = 0; k < pad_in; ++k) coop_fp16_weights.push_back(0);
                coop_fp16_biases.push_back(0);
            }
        }

        uint64_t opt_sz = static_cast<uint64_t>(pad_out) * pad_in * sizeof(uint16_t);
#ifdef VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME
        if (use_opt_layout && ctx.table().vkConvertCooperativeVectorMatrixNV != nullptr) {
            size_t queried = 0;
            VkConvertCooperativeVectorMatrixInfoNV qi{};
            qi.sType = VK_STRUCTURE_TYPE_CONVERT_COOPERATIVE_VECTOR_MATRIX_INFO_NV;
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
            if (ctx.table().vkConvertCooperativeVectorMatrixNV(ctx.device(), &qi) == VK_SUCCESS &&
                queried > 0) {
                opt_sz = static_cast<uint64_t>(queried);
            } else {
                use_opt_layout = false; // size query failed: RowMajor fallback
            }
        } else {
            use_opt_layout = false;
        }
#else
        use_opt_layout = false;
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
        cl.optWeightByteOff = static_cast<uint32_t>(opt_byte_cursor);
        cl.useBias = 1u;
        cl.activation = act_id;

        opt_byte_cursor = cynnl::alignUp64(opt_byte_cursor + opt_sz, 64ull);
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

    auto& ch_norms = plan.ch_norms;
    ch_norms.assign(kMaxChannels, GpuChannelNorm{});
    for (auto& cn : ch_norms) {
        cn.scale = 1.0f;
        cn.bias = 0.0f;
        cn.color_space = 0;
        cn.reserved = 0;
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

    Bc7HintsTable& hints_tbl = plan.hints;
    const bool has_hints = extractBc7HintsChunk(asset, hints_tbl) && !hints_tbl.payload.empty();
    if (has_hints) {
        if (std::string err; !validateHints(asset, hints_tbl, &err)) {
            return fail(out_error, "Malformed CntcAsset: " + err);
        }
    }


    plan.num_layers = num_layers;
    plan.use_opt_layout = use_opt_layout;
    plan.coopvec_compatible = coopvec_compatible;
    plan.has_hints = has_hints;
    plan.opt_bytes = use_opt_layout ? opt_byte_cursor : 0u;

    const VkBufferUsageFlags ssbo = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    const VkBufferUsageFlags bda_flag = use_opt_layout ? VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT : 0u;
    plan.sections = {
        {&GpuAsset::asset_info_ubo, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | ssbo, &plan.info_ubo, sizeof(plan.info_ubo), 0},
        {&GpuAsset::mip_grids_ssbo, ssbo, asset.mip_grids.data(), asset.mip_grids.size() * sizeof(CntcMipGridDesc), 0},
        {&GpuAsset::latent_ssbo, ssbo, asset.latent_data.data(), asset.latent_data.size(), 0},
        {&GpuAsset::channel_norms_ssbo, ssbo, ch_norms.data(), ch_norms.size() * sizeof(GpuChannelNorm), 0},
        {&GpuAsset::bc7_hints_ssbo, ssbo, has_hints ? hints_tbl.payload.data() : kDummyHints,
         has_hints ? hints_tbl.payload.size() : sizeof(kDummyHints), 0},
        {&GpuAsset::cynnl_layers_ssbo, ssbo, cynnl_layers.data(), cynnl_layers.size() * sizeof(GpuCynnlLayerDesc), 0},
        {&GpuAsset::cynnl_fp16_params_ssbo, ssbo, cynnl_fp16_params.data(), cynnl_fp16_params.size() * sizeof(uint16_t), 0},
        {&GpuAsset::cynnl_int8_weights_ssbo, ssbo, cynnl_int8_weights.data(), cynnl_int8_weights.size(), 0},
        {&GpuAsset::cynnl_int8_scales_ssbo, ssbo, cynnl_int8_scales.data(), cynnl_int8_scales.size() * sizeof(float), 0},
        {&GpuAsset::cynnl_float_params_ssbo, ssbo, cynnl_float_params.data(), cynnl_float_params.size() * sizeof(float), 0},
        {&GpuAsset::coop_layers_ssbo, ssbo, coop_layers.data(), coop_layers.size() * sizeof(GpuCynnlCoopLayerMeta), 0},
        {&GpuAsset::fp16_weights_ssbo, ssbo | bda_flag, coop_fp16_weights.data(), coop_fp16_weights.size() * sizeof(uint16_t), 0},
        {&GpuAsset::fp16_biases_ssbo, ssbo, coop_fp16_biases.data(), coop_fp16_biases.size() * sizeof(uint16_t), 0},
    };
    plan.staging_bytes = 0;
    for (auto& sec : plan.sections) {
        sec.staging_offset = plan.staging_bytes;
        plan.staging_bytes = cynnl::alignUp64(plan.staging_bytes + sec.size, 16ull);
    }
    return true;
}

// Rounded up to 16 bytes: ByteAddressBuffer loads read whole 32-bit words.
VkDeviceSize deviceBufferSize(VkDeviceSize data_size) noexcept {
    return cynnl::alignUp64(std::max<VkDeviceSize>(data_size, 16), 16ull);
}

} // namespace

bool VulkanRuntime::createAsset(
    const CntcAsset& asset,
    GpuAsset& out_gpu_asset,
    bool apply_denorm,
    std::string* out_error) const {
    out_gpu_asset = {};
    if (!cynnl_ctx_ || !impl_) {
        return fail(out_error, "VulkanRuntime not initialized");
    }
    UploadPlan plan;
    if (!buildUploadPlan(*cynnl_ctx_, asset, apply_denorm, caps_.supports_coop_vec_optimal_layout, plan, out_error)) {
        return false;
    }
#ifdef VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME
    const bool can_convert = cynnl_ctx_->table().vkCmdConvertCooperativeVectorMatrixNV != nullptr;
#else
    const bool can_convert = false;
#endif

    GpuAsset& g = out_gpu_asset;
    const VkBufferUsageFlags extra = impl_->device_address_buffers ? VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT : 0u;
    std::string err;
    for (const auto& sec : plan.sections) {
        if (!createSuballocatedBuffer(deviceBufferSize(sec.size), sec.usage | extra | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, g.*(sec.dst), &err)) {
            destroyAsset(out_gpu_asset);
            return fail(out_error, "Failed to allocate Vulkan GPU buffers for CntcAsset: " + err);
        }
    }
    bool optimal = false;
    if (plan.use_opt_layout && plan.opt_bytes > 0u && can_convert && g.fp16_weights_ssbo.device_address != 0u) {
        optimal = createSuballocatedBuffer(plan.opt_bytes,
                                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                                           VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, g.coopvec_opt_weights_ssbo, &err) &&
                  g.coopvec_opt_weights_ssbo.device_address != 0u;
        if (!optimal) destroyBuffer(g.coopvec_opt_weights_ssbo); // RowMajor fallback
    }

    g.width = asset.header.width;
    g.height = asset.header.height;
    g.num_channels = asset.header.num_channels;
    g.num_mips = static_cast<uint32_t>(asset.mip_grids.size());
    g.upload_staging_bytes = plan.staging_bytes;
    g.apply_denorm = apply_denorm;
    g.has_bc7_hints = plan.has_hints;
    g.coopvec_optimal_layout = optimal;
    g.coopvec_compatible = plan.coopvec_compatible;
    g.textures = asset.textures;
    g.bc7_hints_table = std::move(plan.hints);
    return true;
}

bool VulkanRuntime::recordAssetUpload(
    VkCommandBuffer cmd,
    const CntcAsset& asset,
    GpuAsset& gpu_asset,
    const cynnl::vk::StagingRange& staging,
    std::string* out_error) const {
    if (!cynnl_ctx_ || !impl_) {
        return fail(out_error, "VulkanRuntime not initialized");
    }
    if (cmd == VK_NULL_HANDLE || gpu_asset.asset_info_ubo.buffer == VK_NULL_HANDLE) {
        return fail(out_error, "recordAssetUpload: needs a command buffer and an asset made by createAsset");
    }
    if (staging.buffer.buffer == VK_NULL_HANDLE || staging.mapped == nullptr ||
        staging.buffer.size < gpu_asset.upload_staging_bytes) {
        return fail(out_error, "recordAssetUpload: staging must be mapped and hold at least upload_staging_bytes (" +
                                   std::to_string(gpu_asset.upload_staging_bytes) + ")");
    }
    UploadPlan plan;
    if (!buildUploadPlan(*cynnl_ctx_, asset, gpu_asset.apply_denorm, gpu_asset.coopvec_optimal_layout, plan, out_error)) {
        return false;
    }
    // The asset must be the one createAsset sized the buffers for.
    bool same = plan.staging_bytes == gpu_asset.upload_staging_bytes &&
                plan.use_opt_layout == gpu_asset.coopvec_optimal_layout;
    for (const auto& sec : plan.sections) {
        same = same && (gpu_asset.*(sec.dst)).size == deviceBufferSize(sec.size);
    }
    if (!same) {
        return fail(out_error, "recordAssetUpload: the CntcAsset differs from the one given to createAsset");
    }

    auto* staging_ptr = static_cast<uint8_t*>(staging.mapped);
    for (const auto& sec : plan.sections) {
        if (sec.size > 0) std::memcpy(staging_ptr + sec.staging_offset, sec.data, static_cast<size_t>(sec.size));
    }

    const auto& tbl = cynnl_ctx_->table();
    for (const auto& sec : plan.sections) {
        if (sec.size == 0) continue;
        VkBufferCopy copy{staging.buffer.offset + sec.staging_offset, 0, sec.size};
        tbl.vkCmdCopyBuffer(cmd, staging.buffer.buffer, (gpu_asset.*(sec.dst)).buffer, 1, &copy);
    }
#ifdef VK_NV_COOPERATIVE_VECTOR_EXTENSION_NAME
    // Convert RowMajor FP16 weights -> hardware InferencingOptimal layout directly on GPU
    if (gpu_asset.coopvec_optimal_layout) {
        GpuAsset& g = gpu_asset;
        // The conversion is neither a transfer nor a compute shader: it runs in a pipeline stage
        // of its own (CONVERT_COOPERATIVE_VECTOR_MATRIX_BIT_NV). A barrier towards the compute
        // stage did not order the copies above before it. Same barrier as CyNNL's own conversion
        // (network_vk.cpp): every stage, valid whatever the device enabled.
        cynnl_ctx_->memoryBarrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                                  VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                  VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
        std::vector<VkConvertCooperativeVectorMatrixInfoNV> cinfos(plan.num_layers);
        std::vector<size_t> dst_sizes(plan.num_layers);
        for (uint32_t l = 0; l < plan.num_layers; ++l) {
            const auto& cl = plan.coop_layers[l];
            dst_sizes[l] = static_cast<size_t>(plan.coop_opt_sizes[l]);
            VkConvertCooperativeVectorMatrixInfoNV ci{};
            ci.sType = VK_STRUCTURE_TYPE_CONVERT_COOPERATIVE_VECTOR_MATRIX_INFO_NV;
            ci.srcSize = static_cast<size_t>(cl.paddedOut) * cl.paddedIn * sizeof(uint16_t);
            ci.srcData.deviceAddress = g.fp16_weights_ssbo.device_address +
                static_cast<VkDeviceAddress>(cl.dstWeightHalfOff) * sizeof(uint16_t);
            ci.pDstSize = &dst_sizes[l];
            ci.dstData.deviceAddress = g.coopvec_opt_weights_ssbo.device_address +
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
        tbl.vkCmdConvertCooperativeVectorMatrixNV(cmd, plan.num_layers, cinfos.data());
    }
#endif
    // Uploaded data -> any later use (compute, transfer, or the host's own shaders through
    // cyntc_inline.slang) on this queue. The source is every stage, not transfer and compute
    // only: the weights in the device's layout are written by the conversion above, which is
    // neither.
    cynnl_ctx_->memoryBarrier(cmd,
                              VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                              VK_ACCESS_2_MEMORY_WRITE_BIT,
                              VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                              VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
    return true;
}

bool VulkanRuntime::uploadAsset(
    const CntcAsset& asset,
    VkQueue transfer_queue,
    VkCommandPool cmd_pool,
    GpuAsset& out_gpu_asset,
    bool apply_denorm,
    std::string* out_error) const {
    out_gpu_asset = {};
    if (!cynnl_ctx_ || !impl_) {
        return fail(out_error, "VulkanRuntime not initialized");
    }
    if (transfer_queue == VK_NULL_HANDLE || cmd_pool == VK_NULL_HANDLE) {
        return fail(out_error, "uploadAsset requires a valid VkQueue and VkCommandPool");
    }
    if (!createAsset(asset, out_gpu_asset, apply_denorm, out_error)) {
        return false;
    }
    std::string err;
    const VkDeviceSize staging_bytes = std::max<VkDeviceSize>(out_gpu_asset.upload_staging_bytes, 16);
    if (impl_->staging.size < staging_bytes) {
        destroyBuffer(impl_->staging);
        bool ok = createSuballocatedBuffer(staging_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, impl_->staging, &err,
                                           VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (ok && impl_->staging.allocation.mapped == nullptr) {
            ok = false;
            err = "Upload staging buffer is not host-mapped";
        }
        if (!ok) {
            destroyBuffer(impl_->staging);
            destroyAsset(out_gpu_asset);
            return fail(out_error, "Failed to allocate the upload staging buffer: " + err);
        }
    }
    cynnl::vk::StagingRange range{};
    range.buffer = {impl_->staging.buffer, 0, impl_->staging.size};
    range.mapped = impl_->staging.allocation.mapped;

    bool recorded = true;
    auto record = [&](VkCommandBuffer cmd) {
        recorded = recordAssetUpload(cmd, asset, out_gpu_asset, range, &err);
        if (recorded) {
            if (auto st = impl_->allocator.flush(impl_->staging.allocation, 0, staging_bytes); !st.ok()) {
                recorded = false;
                err = detail::statusMessage("Flush upload staging", st);
            }
        }
    };
    std::string submit_err;
    const bool submitted = impl_->upload_submit.submitAndWait(*cynnl_ctx_, transfer_queue, cmd_pool, record,
                                                              &submit_err, "uploadAsset submit");
    if (impl_->staging.size > kKeepStagingBytes) {
        destroyBuffer(impl_->staging); // do not keep large host-visible staging memory around
    }
    if (!recorded || !submitted) {
        destroyAsset(out_gpu_asset);
        return fail(out_error, recorded ? submit_err : err);
    }
    return true;
}

InlineAddresses VulkanRuntime::inlineAddresses(const GpuAsset& g) const noexcept {
    InlineAddresses a{};
    if (!impl_ || !impl_->device_address_buffers) return a;
    a.asset_info = g.asset_info_ubo.device_address;
    a.mip_grids = g.mip_grids_ssbo.device_address;
    a.latents = g.latent_ssbo.device_address;
    a.channel_norms = g.channel_norms_ssbo.device_address;
    a.layers = g.cynnl_layers_ssbo.device_address;
    a.fp16_params = g.cynnl_fp16_params_ssbo.device_address;
    a.int8_weights = g.cynnl_int8_weights_ssbo.device_address;
    a.int8_scales = g.cynnl_int8_scales_ssbo.device_address;
    a.float_params = g.cynnl_float_params_ssbo.device_address;
    a.coop_layers = g.coop_layers_ssbo.device_address;
    const bool optimal = g.coopvec_optimal_layout && g.coopvec_opt_weights_ssbo.buffer != VK_NULL_HANDLE;
    a.coop_weights = optimal ? g.coopvec_opt_weights_ssbo.device_address : g.fp16_weights_ssbo.device_address;
    a.coop_biases = g.fp16_biases_ssbo.device_address;
    return a;
}

uint32_t VulkanRuntime::inlineFlags(const GpuAsset& g) const noexcept {
    uint32_t flags = 0;
    if (caps_.supports_coop_vector && g.coopvec_compatible && g.coop_layers_ssbo.buffer != VK_NULL_HANDLE) {
        flags |= kInlineFlagCoopVecReady;
        if (g.coopvec_optimal_layout && g.coopvec_opt_weights_ssbo.buffer != VK_NULL_HANDLE) {
            flags |= kInlineFlagCoopVecOptimal;
        }
    }
    return flags;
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
