#pragma once

#include <cyntc/core/bc7_hints.hpp>
#include <cyntc/core/container.hpp>

#include <cynnl/vk/allocator.hpp>
#include <cynnl/vk/context.hpp>
#include <cynnl/vk/network.hpp>
#include <cynnl/vk/shader_source.hpp>

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace cyntc::runtime {

// Every flag below is "supported by the device AND enabled on the VkDevice AND not opted out in
// RuntimeCreateInfo". Pipelines / images needing a feature that is not set here are never created.
struct DeviceCapabilities {
    bool supports_fp16 = false;
    bool supports_dp4a = false;                   // VK_KHR_shader_integer_dot_product
    bool supports_coop_matrix = false;            // VK_KHR_cooperative_matrix (16x16x16 FP16, Wave32)
    bool supports_coop_vector = false;            // VK_NV_cooperative_vector
    bool supports_coop_vec_optimal_layout = false;// VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_INFERENCING_OPTIMAL_NV
    bool supports_bc_textures = false;            // textureCompressionBC enabled: BC1..BC7 VkImages (Mode B/C)
    bool supports_astc_ldr_textures = false;      // textureCompressionASTC_LDR enabled: ASTC VkImages (Mode C)
    bool supports_astc_hw = false;                // ASTC LDR enabled AND sampleable (ARM64 Mali/Adreno/Apple)
    bool supports_subgroup_size_control = false;
    bool supports_float32_atomic_add = false;     // VK_EXT_shader_atomic_float
    bool coop_matrix_use_wave32_control = false;
    bool enabled_features_known = false;          // true when the host passed its feature chain to CyNNL
    bool supports_device_addresses = false;       // RuntimeCreateInfo::device_address_buffers in use
    uint32_t subgroup_size = 32;
    uint32_t min_subgroup_size = 32;
    uint32_t max_subgroup_size = 32;
    float timestamp_period_ns = 1.0f;
    std::string device_name;
};

struct RuntimeCreateInfo {
    // The CyNNL context the host created once on its own VkDevice (cynnl::vk::VkContext::create with
    // cynnl::vk::ExternalVkContext), shared by every neural library: the runtime never creates one.
    // Its capabilities (what the device supports AND the host enabled) choose the paths: CoopVec,
    // CoopMat, DP4a, FP16. ExternalVkContext::disableCooperativeVector / disableCooperativeMatrix
    // force the paths without. Every Vulkan object the runtime creates uses the context's pipeline
    // cache and allocation callbacks. Required.
    cynnl::vk::VkContext context;
    // SPIR-V of the runtime's programs (shader_source.hpp: ShaderLibrary, names of spirvPrograms()).
    // nullptr: the copies embedded in cyntc_runtime (CYNTC_EMBED_SPIRV=ON). Not owned; must outlive
    // the runtime and every ModeAPipeline / TileDecompressor initialized from it.
    const cynnl::vk::IShaderBinarySource* shader_source = nullptr;
    // CyNNL does not track core features: the feature chain exactly as passed to
    // VkDeviceCreateInfo::pNext, read during init() only for textureCompressionBC /
    // textureCompressionASTC_LDR (VkPhysicalDeviceFeatures2 in the chain). nullptr: every supported
    // compression feature is assumed enabled, unless cleared below.
    const void* enabled_feature_chain = nullptr;
    // Opt-outs for hosts that do NOT pass enabled_feature_chain: clear the features that were not
    // enabled on the VkDevice. With a chain they are still ANDed with it (true = no opt-out).
    bool enable_texture_compression_bc = true;        // VkPhysicalDeviceFeatures::textureCompressionBC
    bool enable_texture_compression_astc_ldr = true;  // VkPhysicalDeviceFeatures::textureCompressionASTC_LDR
    // Create every GpuAsset buffer with VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT so the host's own
    // shaders can sample the asset through device addresses (inlineAddresses(), the
    // CyntcInlineAddresses form of shaders/public/cyntc_inline.slang). Needs bufferDeviceAddress
    // and shaderInt64 enabled (cynnl HardwareCapabilities::supportsBufferDeviceAddress /
    // supportsInt64); init() fails otherwise.
    bool device_address_buffers = false;
};

struct GpuBuffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    // Dedicated buffers (createBuffer): the buffer's own memory, bound at offset 0 (vkMapMemory-able).
    // Sub-allocated buffers (createSuballocatedBuffer, every GpuAsset buffer): the SHARED
    // DeviceAllocator block; never vkFreeMemory / vkMapMemory it, use allocation.mapped instead.
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    VkDeviceAddress device_address = 0;
    VkDeviceSize memory_size = 0;              // dedicated buffers: bytes of `memory`
    cynnl::vk::DeviceAllocation allocation{}; // valid() only for sub-allocated buffers
};

struct GpuCompressedImage {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;   // shared DeviceAllocator block (see allocation)
    VkImageView view = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t mip_levels = 0;
    cynnl::vk::DeviceAllocation allocation{};
};

struct GpuAsset {
    GpuBuffer asset_info_ubo{};
    GpuBuffer mip_grids_ssbo{};
    GpuBuffer latent_ssbo{};
    GpuBuffer channel_norms_ssbo{};
    GpuBuffer bc7_hints_ssbo{};

    // CyNNL inline MLP buffers (shared by Mode A FP16/DP4a & Modes B/C FP16/DP4a)
    GpuBuffer cynnl_layers_ssbo{};       // CynnlLayerDesc[]
    GpuBuffer cynnl_fp16_params_ssbo{};  // Packed FP16 weights + biases
    GpuBuffer cynnl_int8_weights_ssbo{}; // 4-byte row-aligned INT8 weights
    GpuBuffer cynnl_int8_scales_ssbo{};  // Per-output-channel FP32 weight scales
    GpuBuffer cynnl_float_params_ssbo{}; // FP32 weights + biases (biases read by cynnlMlpEvalDp4a)

    // CyNNL cooperative weight/bias cache (shared by CoopMat 16x16x16 & CoopVec RowMajor/InferencingOptimal)
    GpuBuffer coop_layers_ssbo{};        // CynnlCoopLayerMeta[]
    GpuBuffer fp16_weights_ssbo{};       // 16x16-padded RowMajor FP16 weights (for CoopMat + CoopVec fallback)
    GpuBuffer fp16_biases_ssbo{};        // 16-padded FP16 biases
    GpuBuffer coopvec_opt_weights_ssbo{};// Hardware InferencingOptimal layout (vkCmdConvertCooperativeVectorMatrixNV)

    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t num_channels = 0;
    uint32_t num_mips = 0;
    // Bytes of host staging recordAssetUpload() needs (set by createAsset()).
    uint64_t upload_staging_bytes = 0;
    bool apply_denorm = true;
    bool has_bc7_hints = false;
    bool coopvec_optimal_layout = false;
    bool coopvec_compatible = false;     // every padded hidden width in {16, 32, 64} (Mode A CoopVec shader)
    std::vector<CntcTextureDesc> textures;
    Bc7HintsTable bc7_hints_table;
};

// Device addresses of one GpuAsset, in the order of the Slang struct CyntcInlineAddresses
// (shaders/public/cyntc_inline.slang): the host copies this struct into its own buffers or push
// constants and samples the texture from any shader with cyntcSampleInline(). 0 when the runtime was
// created without RuntimeCreateInfo::device_address_buffers.
struct InlineAddresses {
    uint64_t asset_info = 0;      // CntcGpuAssetInfo (64 bytes)
    uint64_t mip_grids = 0;       // CntcMipGridDesc[num_mips]
    uint64_t latents = 0;         // latent grids (bytes)
    uint64_t channel_norms = 0;   // CntcChannelNorm[16]
    uint64_t layers = 0;          // CynnlLayerDesc[num_layers]
    uint64_t fp16_params = 0;     // FP16 weights + biases (bytes)
    uint64_t int8_weights = 0;    // INT8 weights (bytes, DP4a)
    uint64_t int8_scales = 0;     // float per output row (DP4a)
    uint64_t float_params = 0;    // FP32 weights + biases (DP4a biases)
    uint64_t coop_layers = 0;     // CynnlCoopLayerMeta[num_layers] (CoopVec)
    uint64_t coop_weights = 0;    // FP16 row-major or InferencingOptimal weights (CoopVec)
    uint64_t coop_biases = 0;     // FP16 biases (CoopVec)
};
static_assert(sizeof(InlineAddresses) == 96, "mirrors CyntcInlineAddresses");

// `flags` of cyntcSampleInline (shaders/public/cyntc_inline.slang), VulkanRuntime::inlineFlags().
inline constexpr uint32_t kInlineFlagCoopVecReady = 1u;   // CYNTC_INLINE_FLAG_COOPVEC_READY
inline constexpr uint32_t kInlineFlagCoopVecOptimal = 2u; // CYNTC_INLINE_FLAG_COOPVEC_OPTIMAL

// Format helpers
// VK_FORMAT_UNDEFINED for HDR_Log with a format that keeps [0, 1] only (all but BC6H).
VkFormat toVkFormat(DesktopFormat fmt, ColorSpace cs = ColorSpace::Linear) noexcept;
VkFormat toVkFormat(ArmFormat fmt, ColorSpace cs = ColorSpace::Linear) noexcept;
uint32_t blockByteSize(DesktopFormat fmt) noexcept;
uint32_t blockByteSize(ArmFormat fmt) noexcept;

// What to enable on the host's VkDevice for every CyNTC runtime path: CyNNL's requirements
// (cynnl::vk::queryDeviceRequirements: FP16, DP4a, CoopMat, CoopVec, push descriptors...) plus, when
// the device supports them, textureCompressionBC / textureCompressionASTC_LDR for sampling the
// transcoded blocks. Merge `extensions` and `featureChain()` into VkDeviceCreateInfo, then pass the
// same pointers as RuntimeCreateInfo::enabled_feature_chain / enabled_extension_names.
cynnl::Result<cynnl::vk::DeviceRequirements> queryRuntimeDeviceRequirements(
    VkInstance instance,
    VkPhysicalDevice physical_device,
    const cynnl::vk::DeviceRequirementsRequest& request = {},
    PFN_vkGetInstanceProcAddr get_instance_proc_addr = nullptr);

// Engine-agnostic Vulkan 1.3 runtime handle on the host's cynnl::vk::VkContext (never creates a
// VkInstance, VkDevice or CyNNL context).
// Every function reporting `bool` checks each VkResult and writes a description to `out_error` on
// failure. Not thread-safe (the host queue / command pool passed in must be externally synchronized).
// Destroy every GpuAsset / buffer / image created here before shutdown().
class VulkanRuntime {
public:
    VulkanRuntime();
    ~VulkanRuntime();

    VulkanRuntime(const VulkanRuntime&) = delete;
    VulkanRuntime& operator=(const VulkanRuntime&) = delete;

    bool init(const RuntimeCreateInfo& info, std::string* out_error = nullptr);
    void shutdown();

    bool isInitialized() const noexcept { return cynnl_ctx_.has_value(); }
    VkDevice device() const noexcept { return cynnl_ctx_ ? cynnl_ctx_->device() : VK_NULL_HANDLE; }
    VkPhysicalDevice physicalDevice() const noexcept { return cynnl_ctx_ ? cynnl_ctx_->physicalDevice() : VK_NULL_HANDLE; }
    const VolkDeviceTable& vk() const noexcept { return cynnl_ctx_->table(); }
    const cynnl::vk::VkContext& cynnlContext() const noexcept { return *cynnl_ctx_; }
    // Host allocation callbacks of the context (nullptr: the driver's), for every vkCreate* / vkDestroy*.
    const VkAllocationCallbacks* allocationCallbacks() const noexcept { return cynnl_ctx_->allocationCallbacks(); }
    VkPipelineCache pipelineCache() const noexcept { return cynnl_ctx_->pipelineCache(); }
    // SPIR-V of a runtime program: RuntimeCreateInfo::shader_source first, then the embedded copy;
    // empty when neither has it.
    std::span<const uint32_t> programSpirv(std::string_view name) const noexcept;
    const DeviceCapabilities& capabilities() const noexcept { return caps_; }
    // Block sub-allocator used for every GpuAsset buffer, compressed image and internal scratch buffer.
    cynnl::vk::DeviceAllocator& deviceAllocator() const noexcept;

    // Dedicated allocation (one vkAllocateMemory): `memory` can be mapped with vkMapMemory at offset 0.
    bool createBuffer(
        VkDeviceSize size,
        VkBufferUsageFlags usage,
        VkMemoryPropertyFlags mem_flags,
        GpuBuffer& out_buf,
        std::string* out_error = nullptr) const;
    // Sub-allocated from deviceAllocator() (no vkAllocateMemory per buffer). `required_flags` must be
    // present, `preferred_flags` are preferred. Host-visible buffers are persistently mapped:
    // allocation.mapped (flush/invalidate through deviceAllocator() for non-coherent memory).
    // Buffers with VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT are aligned to at least 64 bytes.
    bool createSuballocatedBuffer(
        VkDeviceSize size,
        VkBufferUsageFlags usage,
        VkMemoryPropertyFlags required_flags,
        GpuBuffer& out_buf,
        std::string* out_error = nullptr,
        VkMemoryPropertyFlags preferred_flags = 0) const;
    void destroyBuffer(GpuBuffer& buf) const; // handles both kinds

    // Fails cleanly (false + out_error) when `format` is a BCn / ASTC format whose
    // textureCompressionBC / textureCompressionASTC_LDR feature is not enabled (see isFormatUsable).
    bool createCompressedImage(
        uint32_t width,
        uint32_t height,
        uint32_t mip_levels,
        VkFormat format,
        VkImageUsageFlags usage,
        GpuCompressedImage& out_img,
        std::string* out_error = nullptr) const;
    void destroyCompressedImage(GpuCompressedImage& img) const;
    // True when images of `format` may be created on this device (feature enabled + format supported).
    bool isFormatUsable(VkFormat format, std::string* out_reason = nullptr) const;

    // ---- Asset upload, recorded by the host (nothing submitted or waited on) ---------------------
    // 1. createAsset: validates the asset (cyntc::validateAsset + bounds of every offset/size used by
    //    the GPU upload and the decode shaders) and creates its device buffers; no GPU work.
    //    gpu_asset.upload_staging_bytes gives the staging size of step 2.
    // 2. recordAssetUpload: writes the packed data into `staging` (HOST_VISIBLE, TRANSFER_SRC, at least
    //    upload_staging_bytes, not in use by the GPU) and records the copies (and the CoopVec layout
    //    conversion) into `cmd`, ending with a barrier to any later compute / transfer / shader read.
    //    The host flushes non-coherent staging before submitting and keeps it untouched until the
    //    work completed. `asset` must be the one given to createAsset.
    // Malformed assets return false + out_error.
    bool createAsset(
        const CntcAsset& asset,
        GpuAsset& out_gpu_asset,
        bool apply_denorm = true,
        std::string* out_error = nullptr) const;
    bool recordAssetUpload(
        VkCommandBuffer cmd,
        const CntcAsset& asset,
        GpuAsset& gpu_asset,
        const cynnl::vk::StagingRange& staging,
        std::string* out_error = nullptr) const;
    // Synchronous form (tools, tests): createAsset + recordAssetUpload on an internal staging buffer,
    // submitted on `transfer_queue` and waited for (this submission's fence only). Same bits.
    bool uploadAsset(
        const CntcAsset& asset,
        VkQueue transfer_queue,
        VkCommandPool cmd_pool,
        GpuAsset& out_gpu_asset,
        bool apply_denorm = true,
        std::string* out_error = nullptr) const;
    // Device addresses of the asset's buffers (see InlineAddresses); all 0 without
    // RuntimeCreateInfo::device_address_buffers.
    InlineAddresses inlineAddresses(const GpuAsset& gpu_asset) const noexcept;
    // `flags` of cyntcSampleInline for this asset: kInlineFlagCoopVecReady when the device has
    // CoopVec and the asset's hidden widths fit the CoopVec evaluator (Mode A CoopVec's condition),
    // kInlineFlagCoopVecOptimal when its CoopVec weights are in the InferencingOptimal layout.
    uint32_t inlineFlags(const GpuAsset& gpu_asset) const noexcept;
    void destroyAsset(GpuAsset& gpu_asset) const;

private:
    struct Impl;
    std::optional<cynnl::vk::VkContext> cynnl_ctx_;
    DeviceCapabilities caps_{};
    std::unique_ptr<Impl> impl_;
};

} // namespace cyntc::runtime
