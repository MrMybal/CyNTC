#include "trainer_internal.hpp"
#include "gpu/gpu_device.hpp"
#include <cyntc/core/decoder_cpu.hpp>

#include <cynnl/vk/allocator.hpp>
#include <cynnl/vk/buffer.hpp>
#include <cynnl/vk/compute_kernel.hpp>
#include <cynnl/vk/context.hpp>
#include <cynnl/vk/staging.hpp>
#include <cynnl/vk/submit.hpp>

#include "train_step_spv.hpp"
#include "train_step_atomicf32_spv.hpp"
#include "train_optim_check_spv.hpp"
#include "train_optim_adam_spv.hpp"
#include "train_optim_finalize_spv.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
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
    float    latent_quant_inv;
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

// Mirror of cynnl_optim.slang CynnlOptimParams (CyNNL 0.3 ships no C++ mirror for it).
struct CynnlOptimParamsMirror {
    float    learningRate;
    float    beta1;
    float    beta2;
    float    epsilon;
    float    momentum;
    float    weightDecay;
    float    emaDecay;
    uint32_t emaBiasWarmup;
};
static_assert(sizeof(CynnlOptimParamsMirror) == 32);

// Mirror of cyntc_optim.slang OptimPushConstants.
struct GpuOptimPushConstants {
    uint32_t count;
    uint32_t state_base;
    float    clamp_abs;
    uint32_t pad0;
    CynnlOptimParamsMirror params;
};
static_assert(sizeof(GpuOptimPushConstants) == 48);
static_assert(offsetof(GpuOptimPushConstants, params) == 16);

constexpr uint32_t kOptimGroupSize = 256u;
constexpr uint32_t kStateLatent = 0u; // gState[0..1]: latent set (flag, step count)
constexpr uint32_t kStateMlp = 2u;    // gState[2..3]: MLP set

#define CYNTC_TRY(expr)                                   \
    do {                                                  \
        if (auto _st = (expr); !_st.ok()) return _st;     \
    } while (0)

template <typename T>
cynnl::Status assign(cynnl::Result<T>&& r, T& out) {
    if (!r.ok()) return r.status();
    out = std::move(r.value());
    return cynnl::Status::success();
}

// Every resource lives in this scope, so all of it is released before the device is destroyed.
cynnl::Status runGpuTraining(const EncoderVkDevice& vkdev, const PreparedTrainingData& prep, TrainedParams& out) {
    using namespace cynnl::vk;
    const VkContext& ctx = vkdev.ctx();
    const bool use_hw_f32_atomic = ctx.capabilities().supportsFloat32AtomicAdd; // supported AND enabled

    const uint32_t batch_size = prep.config.batch_size;
    const uint32_t train_groups = (batch_size + 31u) / 32u;
    if (batch_size == 0u || train_groups > ctx.limits().maxComputeWorkGroupCount[0]) {
        return cynnl::Status::error(cynnl::StatusCode::InvalidArgument,
                                    "GPU trainer: batch_size exceeds maxComputeWorkGroupCount[0] * 32");
    }

    // ---- Submission, staging and memory (CyNNL 0.3 utilities) ----
    SubmitContext submit;
    {
        SubmitContextDesc sd{};
        sd.ringSize = 2;
        CYNTC_TRY(assign(SubmitContext::create(ctx, vkdev.queue(), sd), submit));
    }
    StagingRing ring;
    {
        StagingRingDesc rd{};
        rd.capacity = 32ull << 20;
        rd.preferredMemory = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        CYNTC_TRY(assign(StagingRing::create(ctx, submit, rd), ring));
    }
    DeviceAllocator allocator;
    CYNTC_TRY(assign(DeviceAllocator::create(ctx), allocator));

    const VkBufferUsageFlags ssbo_usage =
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    auto makeBuffer = [&](GpuBuffer& dst, VkDeviceSize bytes) -> cynnl::Status {
        return assign(GpuBuffer::createSuballocated(ctx, allocator, std::max<VkDeviceSize>(bytes, 16), ssbo_usage,
                                                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
                      dst);
    };
    auto makeUploaded = [&](GpuBuffer& dst, const void* data, VkDeviceSize bytes) -> cynnl::Status {
        CYNTC_TRY(makeBuffer(dst, bytes));
        return uploadThroughRing(ctx, submit, ring, dst.slice(0, bytes), data, bytes);
    };
    auto makeZeroed = [&](GpuBuffer& dst, VkDeviceSize bytes) -> cynnl::Status {
        CYNTC_TRY(makeBuffer(dst, bytes));
        const VkDeviceSize sz = std::max<VkDeviceSize>(bytes, 16);
        auto t = submit.submitAsync([&](VkCommandBuffer cmd) {
            ctx.table().vkCmdFillBuffer(cmd, dst.handle(), 0, (sz + 3) & ~VkDeviceSize(3), 0u);
            ctx.barrierTransferToCompute(cmd);
        });
        return t.ok() ? cynnl::Status::success() : t.status();
    };

    // ---- Static data ----
    std::vector<GpuTrainMipInfo> mip_infos(prep.num_mips);
    for (uint32_t m = 0; m < prep.num_mips; ++m) {
        const auto& pm = prep.mips[m];
        mip_infos[m] = {pm.width, pm.height, pm.target_float_offset,
                        pm.g0_width, pm.g0_height, pm.g0_float_offset,
                        pm.g1_width, pm.g1_height, pm.g1_float_offset, 0u, 0u, 0u};
    }
    std::vector<GpuTrainLayerOffsets> layer_offs(prep.num_layers);
    for (uint32_t l = 0; l < prep.num_layers; ++l) {
        layer_offs[l] = {prep.layers[l].w_offset, prep.layers[l].b_offset, prep.layers[l].in_dim, prep.layers[l].out_dim};
    }

    const VkDeviceSize lat_bytes = static_cast<VkDeviceSize>(prep.total_latent_floats) * sizeof(float);
    const VkDeviceSize mlp_bytes = static_cast<VkDeviceSize>(prep.total_mlp_floats) * sizeof(float);

    GpuBuffer b_mip_info, b_layer_off, b_targets, b_ch_weights;
    GpuBuffer b_lat_params, b_mlp_params, b_lat_grads, b_mlp_grads, b_loss;
    GpuBuffer b_lat_m, b_lat_v, b_mlp_m, b_mlp_v, b_opt_state;

    CYNTC_TRY(makeUploaded(b_mip_info, mip_infos.data(), mip_infos.size() * sizeof(GpuTrainMipInfo)));
    CYNTC_TRY(makeUploaded(b_layer_off, layer_offs.data(), layer_offs.size() * sizeof(GpuTrainLayerOffsets)));
    CYNTC_TRY(makeUploaded(b_targets, prep.target_pixels.data(), prep.target_pixels.size() * sizeof(float)));
    CYNTC_TRY(makeUploaded(b_ch_weights, prep.channel_weights.data(), prep.channel_weights.size() * sizeof(float)));
    CYNTC_TRY(makeUploaded(b_lat_params, out.latent_params.data(), lat_bytes));
    CYNTC_TRY(makeUploaded(b_mlp_params, out.mlp_params.data(), mlp_bytes));
    CYNTC_TRY(makeZeroed(b_lat_grads, lat_bytes));
    CYNTC_TRY(makeZeroed(b_mlp_grads, mlp_bytes));
    CYNTC_TRY(makeZeroed(b_loss, 16));
    CYNTC_TRY(makeZeroed(b_lat_m, lat_bytes));
    CYNTC_TRY(makeZeroed(b_lat_v, lat_bytes));
    CYNTC_TRY(makeZeroed(b_mlp_m, mlp_bytes));
    CYNTC_TRY(makeZeroed(b_mlp_v, mlp_bytes));
    CYNTC_TRY(makeZeroed(b_opt_state, 4 * sizeof(uint32_t)));

    // ---- Kernels (CyNNL ComputeKernel: push descriptors when enabled, else a cached static set) ----
    auto makeKernel = [&](ComputeKernel& k, std::span<const uint32_t> spv, const char* entry,
                          uint32_t buffers, uint32_t pc_bytes) -> cynnl::Status {
        ComputeKernelDesc kd{};
        kd.spirv = spv;
        kd.entryPoint = entry;
        kd.storageBufferCount = buffers;
        kd.pushConstantBytes = pc_bytes;
        return assign(ComputeKernel::create(ctx, kd), k);
    };
    ComputeKernel k_train, k_check, k_adam, k_finalize;
    CYNTC_TRY(makeKernel(k_train,
                         use_hw_f32_atomic ? cyntc::shaders::getTrainStepAtomicf32Spv() : cyntc::shaders::getTrainStepSpv(),
                         "mainTrainStep", 9, sizeof(GpuTrainPushConstants)));
    CYNTC_TRY(makeKernel(k_check, cyntc::shaders::getTrainOptimCheckSpv(), "mainOptimCheck", 5, sizeof(GpuOptimPushConstants)));
    CYNTC_TRY(makeKernel(k_adam, cyntc::shaders::getTrainOptimAdamSpv(), "mainOptimAdam", 5, sizeof(GpuOptimPushConstants)));
    CYNTC_TRY(makeKernel(k_finalize, cyntc::shaders::getTrainOptimFinalizeSpv(), "mainOptimFinalize", 5,
                         sizeof(GpuOptimPushConstants)));

    const std::array<BufferSlice, 9> train_bufs = {
        b_mip_info.slice(), b_layer_off.slice(), b_targets.slice(), b_ch_weights.slice(),
        b_lat_params.slice(), b_mlp_params.slice(), b_lat_grads.slice(), b_mlp_grads.slice(), b_loss.slice()};
    const std::array<BufferSlice, 5> lat_opt_bufs = {
        b_lat_params.slice(), b_lat_grads.slice(), b_lat_m.slice(), b_lat_v.slice(), b_opt_state.slice()};
    const std::array<BufferSlice, 5> mlp_opt_bufs = {
        b_mlp_params.slice(), b_mlp_grads.slice(), b_mlp_m.slice(), b_mlp_v.slice(), b_opt_state.slice()};

    // Same hyper-parameters as the CPU trainer (cynnl::OptimizerConfig there).
    CynnlOptimParamsMirror base_params{};
    base_params.beta1 = 0.9f;
    base_params.beta2 = 0.999f;
    base_params.epsilon = 1e-8f;
    base_params.weightDecay = 0.0f;
    base_params.emaDecay = 0.0f;

    const uint32_t num_steps = prep.config.num_steps;
    const uint32_t qat_start = static_cast<uint32_t>(static_cast<float>(num_steps) * prep.config.qat_start_fraction);
    const uint64_t lat_groups = (static_cast<uint64_t>(prep.total_latent_floats) + kOptimGroupSize - 1u) / kOptimGroupSize;
    const uint64_t mlp_groups = (static_cast<uint64_t>(prep.total_mlp_floats) + kOptimGroupSize - 1u) / kOptimGroupSize;
    const uint32_t chunk_steps = 64u;

    for (uint32_t s0 = 0; s0 < num_steps; s0 += chunk_steps) {
        const uint32_t s1 = std::min(num_steps, s0 + chunk_steps);
        cynnl::Status rec = cynnl::Status::success();
        auto ticket = submit.submitAsync([&](VkCommandBuffer cmd) {
            for (uint32_t step = s0; step < s1 && rec.ok(); ++step) {
                if (step + 1u == num_steps) {
                    ctx.barrierAllComputeTransfer(cmd);
                    ctx.table().vkCmdFillBuffer(cmd, b_loss.handle(), 0, 16, 0);
                    ctx.barrierTransferToCompute(cmd);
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
                tpc.latent_quant_inv = 127.0f;

                rec = k_train.bind(cmd, train_bufs, &tpc, sizeof(tpc), nullptr, BindingHint::Static);
                if (!rec.ok()) return;
                k_train.dispatch(cmd, train_groups);
                ctx.barrierComputeToCompute(cmd);

                const float progress = static_cast<float>(step) / static_cast<float>(std::max(1u, num_steps - 1u));
                const float cos_mult = 0.05f + 0.95f * 0.5f * (1.0f + std::cos(std::numbers::pi_v<float> * progress));

                GpuOptimPushConstants lat_pc{};
                lat_pc.count = prep.total_latent_floats;
                lat_pc.state_base = kStateLatent;
                lat_pc.clamp_abs = 1.0f;
                lat_pc.params = base_params;
                lat_pc.params.learningRate = prep.config.lr_latent * cos_mult;

                GpuOptimPushConstants mlp_pc = lat_pc;
                mlp_pc.count = prep.total_mlp_floats;
                mlp_pc.state_base = kStateMlp;
                mlp_pc.clamp_abs = 0.0f;
                mlp_pc.params.learningRate = prep.config.lr_mlp * cos_mult;

                // Finite check -> Adam (cynnlAdamStep) -> step counter, for both parameter sets.
                for (int phase = 0; phase < 3 && rec.ok(); ++phase) {
                    ComputeKernel& k = (phase == 0) ? k_check : (phase == 1 ? k_adam : k_finalize);
                    rec = k.bind(cmd, lat_opt_bufs, &lat_pc, sizeof(lat_pc), nullptr, BindingHint::Static);
                    if (!rec.ok()) return;
                    if (phase == 2) k.dispatch(cmd, 1); else k.dispatchLinear(cmd, lat_groups);
                    rec = k.bind(cmd, mlp_opt_bufs, &mlp_pc, sizeof(mlp_pc), nullptr, BindingHint::Static);
                    if (!rec.ok()) return;
                    if (phase == 2) k.dispatch(cmd, 1); else k.dispatchLinear(cmd, mlp_groups);
                    ctx.barrierComputeToCompute(cmd);
                }
            }
        });
        if (!ticket.ok()) return ticket.status();
        if (!rec.ok()) return rec;
    }

    CYNTC_TRY(downloadThroughRing(ctx, submit, ring, b_lat_params.slice(0, lat_bytes), out.latent_params.data(), lat_bytes));
    CYNTC_TRY(downloadThroughRing(ctx, submit, ring, b_mlp_params.slice(0, mlp_bytes), out.mlp_params.data(), mlp_bytes));
    float final_loss_f = 0.0f;
    CYNTC_TRY(downloadThroughRing(ctx, submit, ring, b_loss.slice(0, sizeof(float)), &final_loss_f, sizeof(float)));
    out.final_loss = static_cast<double>(final_loss_f);
    return submit.waitIdle();
}

#undef CYNTC_TRY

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

    // The trainer only needs optional float atomics (hardware atomicAdd for gradients) and push
    // descriptors from CyNNL's feature set.
    cynnl::vk::DeviceRequirementsRequest request{};
    request.dp4a = false;
    request.coopMat = false;
    request.coopVec = false;
    request.floatAtomics = true;
    request.pushDescriptor = true;
    request.subgroupSizeControl = false;
    request.bufferDeviceAddress = false;

    auto vkdev = EncoderVkDevice::create("CyNTC-GpuTrainer", request, out.error);
    if (!vkdev) {
        return out;
    }
    out.device_name = vkdev->deviceName();

    // Initialize master weights deterministically (identical to CPU backend)
    initializeMasterParams(prep, out.latent_params, out.mlp_params);

    const cynnl::Status st = runGpuTraining(*vkdev, prep, out);
    if (!st.ok()) {
        out.error = "GPU trainer: " + st.message;
        if (st.code == cynnl::StatusCode::DeviceError) {
            out.error += " (VkResult " + std::to_string(static_cast<int>(st.vkResult)) + ")";
        }
        return out;
    }
    out.ok = true;
    return out;
}

} // namespace cyntc::detail
