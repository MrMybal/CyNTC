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
#include <string>
#include <vector>

namespace cyntc::detail {

namespace {

// Mirror of cyntc_train_step.slang TrainPushConstants.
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
    uint32_t mode;
    uint32_t write_loss;
    uint32_t partial_slots;
    uint32_t partial_stride;
    uint32_t partial_exclusive;
    uint32_t latent_slots;
    uint32_t latent_stride;
    uint32_t grid_flags;
};
static_assert(sizeof(GpuTrainPushConstants) == 112);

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
    uint32_t partial_count;
    CynnlOptimParamsMirror params;
    uint32_t partial_stride;
    uint32_t partial_exclusive;
    uint32_t partial_has_loss;
    uint32_t pad2;
};
static_assert(sizeof(GpuOptimPushConstants) == 64);
static_assert(offsetof(GpuOptimPushConstants, params) == 16);

// cyntc_train_step.slang: 32 samples x 8 row groups per workgroup, groupshared sX + sG = 2 x 64 x 32 floats.
constexpr uint32_t kTrainSamplesPerGroup = 32u;
constexpr uint32_t kTrainGroupThreads = 256u;
constexpr uint32_t kTrainMaxHiddenDim = 64u; // CYNTC_MAX_HIDDEN_DIM
constexpr uint32_t kTrainSharedBytes = 2u * kTrainMaxHiddenDim * kTrainSamplesPerGroup * sizeof(float);
static_assert(kTrainSharedBytes == 16384u, "must stay within the Vulkan guaranteed maxComputeSharedMemorySize");
constexpr uint32_t kTrainModeStep = 0u;
constexpr uint32_t kTrainModePrepareFqWeights = 1u;
constexpr uint32_t kTrainFqRowsPerGroup = 8u; // fake-quant pass: one 32-thread row group per weight row

// cyntc_optim.slang: 256-thread groups; the check pass reduces 32 slotted parameters per group.
constexpr uint32_t kOptimGroupSize = 256u;
constexpr uint32_t kOptimReduceParamsPerGroup = 32u;
constexpr uint32_t kOptimSharedBytes = kOptimGroupSize * sizeof(float);
constexpr uint32_t kStateLatent = 0u; // gState[0..1]: latent set (flag, step count)
constexpr uint32_t kStateMlp = 2u;    // gState[2..3]: MLP set
constexpr uint32_t kStateLoss = 4u;   // gState[4]: batch loss (float bits), CYNTC_OPTIM_LOSS_STATE
constexpr uint32_t kStateWords = 8u;

// Upper bound of the per-workgroup MLP gradient slots buffer. Beyond it, workgroups share slots
// (accumulated with float atomics, i.e. no longer bit-deterministic).
constexpr VkDeviceSize kMaxPartialBytes = 64ull << 20;
// Latent gradient replicas: up to kMaxLatentSlots copies within kMaxLatentSlotBytes. Workgroup w adds
// into replica w % slots, dividing the atomic contention on coarse grids by the replica count.
constexpr uint32_t kMaxLatentSlots = 16u;
constexpr VkDeviceSize kMaxLatentSlotBytes = 16ull << 20;
// Steps recorded per command buffer; the SubmitContext ring keeps several of them in flight.
constexpr uint32_t kChunkSteps = 64u;
constexpr uint32_t kSubmitRingSize = 3u;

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

cynnl::Status checkDeviceLimits(const cynnl::vk::DeviceLimits& lim) {
    if (lim.maxComputeSharedMemorySize < kTrainSharedBytes) {
        return cynnl::Status::error(cynnl::StatusCode::Unsupported,
                                    "GPU trainer: the train step needs " + std::to_string(kTrainSharedBytes) +
                                        " bytes of shared memory, the device allows " +
                                        std::to_string(lim.maxComputeSharedMemorySize));
    }
    const uint32_t threads = std::max(kTrainGroupThreads, kOptimGroupSize);
    if (lim.maxComputeWorkGroupInvocations < threads || lim.maxComputeWorkGroupSize[0] < threads) {
        return cynnl::Status::error(cynnl::StatusCode::Unsupported,
                                    "GPU trainer: the device does not support " + std::to_string(threads) +
                                        "-thread compute workgroups");
    }
    static_assert(kOptimSharedBytes <= kTrainSharedBytes);
    return cynnl::Status::success();
}

// Every resource lives in this scope, so all of it is released before the device is destroyed.
cynnl::Status runGpuTraining(const EncoderVkDevice& vkdev, const PreparedTrainingData& prep, TrainedParams& out) {
    using namespace cynnl::vk;
    const VkContext& ctx = vkdev.ctx();
    const bool use_hw_f32_atomic = ctx.capabilities().supportsFloat32AtomicAdd; // supported AND enabled

    // Checked before any pipeline is created, so an unsuitable device fails with a clear message.
    CYNTC_TRY(checkDeviceLimits(ctx.limits()));

    const uint32_t batch_size = prep.config.batch_size;
    const uint32_t train_groups = (batch_size + kTrainSamplesPerGroup - 1u) / kTrainSamplesPerGroup;
    if (batch_size == 0u || train_groups > ctx.limits().maxComputeWorkGroupCount[0]) {
        return cynnl::Status::error(cynnl::StatusCode::InvalidArgument,
                                    "GPU trainer: batch_size exceeds maxComputeWorkGroupCount[0] * 32");
    }

    // ---- Submission, staging and memory (CyNNL 0.3 utilities) ----
    SubmitContext submit;
    {
        SubmitContextDesc sd{};
        sd.ringSize = kSubmitRingSize;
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
    uint32_t total_rows = 0; // weight rows of every layer (one thread each in the fake-quant pass)
    for (uint32_t l = 0; l < prep.num_layers; ++l) {
        layer_offs[l] = {prep.layers[l].w_offset, prep.layers[l].b_offset, prep.layers[l].in_dim, prep.layers[l].out_dim};
        total_rows += prep.layers[l].out_dim;
    }

    const VkDeviceSize lat_bytes = static_cast<VkDeviceSize>(prep.total_latent_floats) * sizeof(float);
    const VkDeviceSize mlp_bytes = static_cast<VkDeviceSize>(prep.total_mlp_floats) * sizeof(float);

    // Per-workgroup MLP gradient slots (+1 float: the workgroup's loss). One slot per train workgroup
    // when it fits (plain stores, deterministic fixed-order reduction in the optimizer check pass).
    const uint32_t partial_stride = prep.total_mlp_floats + 1u;
    const VkDeviceSize slot_bytes = static_cast<VkDeviceSize>(partial_stride) * sizeof(float);
    const VkDeviceSize max_partial_bytes =
        std::min<VkDeviceSize>(kMaxPartialBytes, ctx.limits().maxStorageBufferRange);
    const uint32_t max_slots = static_cast<uint32_t>(std::max<VkDeviceSize>(1, max_partial_bytes / slot_bytes));
    const uint32_t partial_slots = std::min(train_groups, max_slots);
    const uint32_t partial_exclusive = (partial_slots == train_groups) ? 1u : 0u;
    const VkDeviceSize partial_bytes = static_cast<VkDeviceSize>(partial_slots) * slot_bytes;

    // Latent gradient replicas (1 = atomics straight into the gradient buffer).
    const VkDeviceSize max_latent_slot_bytes =
        std::min<VkDeviceSize>(kMaxLatentSlotBytes, ctx.limits().maxStorageBufferRange);
    const uint32_t latent_slots = static_cast<uint32_t>(std::clamp<VkDeviceSize>(
        max_latent_slot_bytes / std::max<VkDeviceSize>(lat_bytes, 1), 1, std::min(kMaxLatentSlots, train_groups)));

    GpuBuffer b_mip_info, b_layer_off, b_targets, b_ch_weights;
    GpuBuffer b_lat_params, b_mlp_params, b_mlp_fq, b_lat_grads, b_lat_partials, b_mlp_grads, b_mlp_partials;
    GpuBuffer b_lat_m, b_lat_v, b_mlp_m, b_mlp_v, b_opt_state;

    CYNTC_TRY(makeUploaded(b_mip_info, mip_infos.data(), mip_infos.size() * sizeof(GpuTrainMipInfo)));
    CYNTC_TRY(makeUploaded(b_layer_off, layer_offs.data(), layer_offs.size() * sizeof(GpuTrainLayerOffsets)));
    CYNTC_TRY(makeUploaded(b_targets, prep.target_pixels.data(), prep.target_pixels.size() * sizeof(float)));
    CYNTC_TRY(makeUploaded(b_ch_weights, prep.channel_weights.data(), prep.channel_weights.size() * sizeof(float)));
    CYNTC_TRY(makeUploaded(b_lat_params, out.latent_params.data(), lat_bytes));
    CYNTC_TRY(makeUploaded(b_mlp_params, out.mlp_params.data(), mlp_bytes));
    CYNTC_TRY(makeZeroed(b_mlp_fq, mlp_bytes));
    CYNTC_TRY(makeZeroed(b_lat_grads, lat_bytes));
    if (latent_slots > 1u) {
        CYNTC_TRY(makeZeroed(b_lat_partials, lat_bytes * latent_slots));
    }
    CYNTC_TRY(makeZeroed(b_mlp_grads, mlp_bytes));
    CYNTC_TRY(makeZeroed(b_mlp_partials, partial_bytes));
    CYNTC_TRY(makeZeroed(b_lat_m, lat_bytes));
    CYNTC_TRY(makeZeroed(b_lat_v, lat_bytes));
    CYNTC_TRY(makeZeroed(b_mlp_m, mlp_bytes));
    CYNTC_TRY(makeZeroed(b_mlp_v, mlp_bytes));
    CYNTC_TRY(makeZeroed(b_opt_state, kStateWords * sizeof(uint32_t)));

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
    CYNTC_TRY(makeKernel(k_check, cyntc::shaders::getTrainOptimCheckSpv(), "mainOptimCheck", 6, sizeof(GpuOptimPushConstants)));
    CYNTC_TRY(makeKernel(k_adam, cyntc::shaders::getTrainOptimAdamSpv(), "mainOptimAdam", 6, sizeof(GpuOptimPushConstants)));
    CYNTC_TRY(makeKernel(k_finalize, cyntc::shaders::getTrainOptimFinalizeSpv(), "mainOptimFinalize", 6,
                         sizeof(GpuOptimPushConstants)));

    const BufferSlice lat_grad_target = (latent_slots > 1u) ? b_lat_partials.slice() : b_lat_grads.slice();
    const std::array<BufferSlice, 9> train_bufs = {
        b_mip_info.slice(), b_layer_off.slice(), b_targets.slice(), b_ch_weights.slice(),
        b_lat_params.slice(), b_mlp_params.slice(), b_mlp_fq.slice(), lat_grad_target, b_mlp_partials.slice()};
    const std::array<BufferSlice, 6> lat_opt_bufs = {
        b_lat_params.slice(), b_lat_grads.slice(), b_lat_m.slice(), b_lat_v.slice(), b_opt_state.slice(),
        lat_grad_target}; // binding 5 only read when latent_slots > 1
    const std::array<BufferSlice, 6> mlp_opt_bufs = {
        b_mlp_params.slice(), b_mlp_grads.slice(), b_mlp_m.slice(), b_mlp_v.slice(), b_opt_state.slice(),
        b_mlp_partials.slice()};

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
    const uint64_t mlp_reduce_groups =
        (static_cast<uint64_t>(partial_stride) + kOptimReduceParamsPerGroup - 1u) / kOptimReduceParamsPerGroup;
    const uint64_t lat_check_groups = (latent_slots > 1u)
        ? (static_cast<uint64_t>(prep.total_latent_floats) + kOptimReduceParamsPerGroup - 1u) / kOptimReduceParamsPerGroup
        : lat_groups;
    const uint32_t fq_groups = (total_rows + kTrainFqRowsPerGroup - 1u) / kTrainFqRowsPerGroup;

    GpuTrainPushConstants base_tpc{};
    base_tpc.batch_size = batch_size;
    base_tpc.seed = prep.config.seed;
    base_tpc.num_mips = prep.num_mips;
    base_tpc.num_channels = prep.num_channels;
    base_tpc.grid0_channels = prep.config.grid0_channels;
    base_tpc.grid1_channels = prep.config.grid1_channels;
    base_tpc.pos_dims = prep.config.pos_encoding_dims;
    base_tpc.num_layers = prep.num_layers;
    base_tpc.activation = static_cast<uint32_t>(prep.config.activation) | (prep.is_cluster_mode ? 0x10000u : 0u);
    base_tpc.base_width = prep.width;
    base_tpc.base_height = prep.height;
    base_tpc.layer_dims_0 = prep.layer_dims[0];
    base_tpc.layer_dims_1 = prep.layer_dims[1];
    base_tpc.layer_dims_2 = prep.layer_dims[2];
    base_tpc.layer_dims_3 = prep.layer_dims[3];
    base_tpc.layer_dims_4 = prep.layer_dims[4];
    base_tpc.latent_quant_scale = 1.0f / 127.0f;
    base_tpc.latent_quant_inv = 127.0f;
    base_tpc.partial_slots = partial_slots;
    base_tpc.partial_stride = partial_stride;
    base_tpc.partial_exclusive = partial_exclusive;
    base_tpc.latent_slots = latent_slots;
    base_tpc.latent_stride = prep.total_latent_floats;
    base_tpc.grid_flags = prep.grid_flags;

    auto recordStep = [&](VkCommandBuffer cmd, uint32_t step) -> cynnl::Status {
        GpuTrainPushConstants tpc = base_tpc;
        tpc.step_index = step;
        tpc.qat_enabled = (step >= qat_start) ? 1u : 0u;
        tpc.write_loss = (step + 1u == num_steps) ? 1u : 0u;

        // QAT: fake-quantize every weight row once (instead of once per sample and pass).
        if (tpc.qat_enabled != 0u) {
            tpc.mode = kTrainModePrepareFqWeights;
            CYNTC_TRY(k_train.bind(cmd, train_bufs, &tpc, sizeof(tpc), nullptr, BindingHint::Static));
            k_train.dispatch(cmd, fq_groups);
            ctx.barrierComputeToCompute(cmd);
        }
        tpc.mode = kTrainModeStep;
        CYNTC_TRY(k_train.bind(cmd, train_bufs, &tpc, sizeof(tpc), nullptr, BindingHint::Static));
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
        if (latent_slots > 1u) {
            lat_pc.partial_count = latent_slots;
            lat_pc.partial_stride = prep.total_latent_floats;
            lat_pc.partial_exclusive = 0u;
        }

        GpuOptimPushConstants mlp_pc = lat_pc;
        mlp_pc.count = prep.total_mlp_floats;
        mlp_pc.state_base = kStateMlp;
        mlp_pc.clamp_abs = 0.0f;
        mlp_pc.params.learningRate = prep.config.lr_mlp * cos_mult;
        mlp_pc.partial_count = partial_slots;
        mlp_pc.partial_stride = partial_stride;
        mlp_pc.partial_exclusive = partial_exclusive;
        mlp_pc.partial_has_loss = 1u;

        // Finite check (+ fixed-order slot reduction) -> Adam (cynnlAdamStep) -> step counter, both sets.
        for (int phase = 0; phase < 3; ++phase) {
            ComputeKernel& k = (phase == 0) ? k_check : (phase == 1 ? k_adam : k_finalize);
            CYNTC_TRY(k.bind(cmd, lat_opt_bufs, &lat_pc, sizeof(lat_pc), nullptr, BindingHint::Static));
            if (phase == 2) k.dispatch(cmd, 1); else k.dispatchLinear(cmd, phase == 0 ? lat_check_groups : lat_groups);
            CYNTC_TRY(k.bind(cmd, mlp_opt_bufs, &mlp_pc, sizeof(mlp_pc), nullptr, BindingHint::Static));
            if (phase == 2) k.dispatch(cmd, 1); else k.dispatchLinear(cmd, phase == 0 ? mlp_reduce_groups : mlp_groups);
            ctx.barrierComputeToCompute(cmd);
        }
        return cynnl::Status::success();
    };

    // Chunks of kChunkSteps steps per command buffer. submitAsync() only blocks when all
    // kSubmitRingSize ring slots are in flight, so the CPU records chunk N+1.. while the GPU executes
    // chunk N; nothing is read back until the end.
    for (uint32_t s0 = 0; s0 < num_steps; s0 += kChunkSteps) {
        const uint32_t s1 = std::min(num_steps, s0 + kChunkSteps);
        cynnl::Status rec = cynnl::Status::success();
        auto ticket = submit.submitAsync([&](VkCommandBuffer cmd) {
            for (uint32_t step = s0; step < s1 && rec.ok(); ++step) {
                rec = recordStep(cmd, step);
            }
        });
        if (!ticket.ok()) return ticket.status();
        if (!rec.ok()) return rec;
    }

    CYNTC_TRY(downloadThroughRing(ctx, submit, ring, b_lat_params.slice(0, lat_bytes), out.latent_params.data(), lat_bytes));
    CYNTC_TRY(downloadThroughRing(ctx, submit, ring, b_mlp_params.slice(0, mlp_bytes), out.mlp_params.data(), mlp_bytes));
    float final_loss_f = 0.0f;
    CYNTC_TRY(downloadThroughRing(ctx, submit, ring, b_opt_state.slice(kStateLoss * sizeof(uint32_t), sizeof(float)),
                                  &final_loss_f, sizeof(float)));
    out.final_loss = static_cast<double>(final_loss_f);
    return submit.waitIdle();
}

#undef CYNTC_TRY

} // namespace

bool probeGpuVulkanDevice(std::string* out_device_name) {
    if (volkInitialize() != VK_SUCCESS) {
        return false;
    }
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "CyNTC-Probe";
    app.apiVersion = VK_API_VERSION_1_3;

    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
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
