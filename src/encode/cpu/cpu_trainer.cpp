#include "trainer_internal.hpp"
#include <cyntc/core/decoder_cpu.hpp>

#include <cynnl/core/mlp.hpp>
#include <cynnl/core/numerics.hpp>
#include <cynnl/core/optimizer.hpp>
#include <cynnl/core/thread_pool.hpp>
#include <cynnl/core/types.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <numbers>
#include <span>
#include <vector>

namespace cyntc::detail {

namespace {

constexpr float kCyntcLeakyAlpha = 0.1f;

inline cynnl::Activation toCynnlAct(ActivationType act) noexcept {
    return (act == ActivationType::LeakyReLU)
        ? cynnl::Activation::LeakyReLU
        : cynnl::Activation::HardSwish;
}

inline uint32_t pcg32Hash(uint32_t v) noexcept {
    const uint32_t state = v * 747796405u + 2891336453u;
    const uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

// Int8Snorm latent storage: fixed scale 1/127 over [-1, 1], rounded with CyNNL's INT8 rule
// (round half away from zero, NaN -> 0) so training sees exactly the values packTrainedAsset writes.
// Same arithmetic as packTrainedAsset (q = quantizeToInt8(x * 127)) and the decoders (q * (1/127)).
constexpr float kLatentQScale = 1.0f / 127.0f;

inline float fakeQuantSte(float x, float scale) noexcept {
    return static_cast<float>(cynnl::quantizeToInt8(x * 127.0f)) * scale;
}

inline float fakeQuantSteGrad(float x, float scale, float d_out) noexcept {
    return (std::fabs(x) <= 127.0f * scale) ? d_out : 0.0f;
}

// Scoped override of CyNNL's thread pool size (0 = keep the current setting).
class ScopedThreadCount {
public:
    explicit ScopedThreadCount(uint32_t count) : active_(count > 0u) {
        if (active_) {
            previous_ = cynnl::threadCount();
            cynnl::setThreadCount(count);
        }
    }
    ~ScopedThreadCount() {
        if (active_) cynnl::setThreadCount(previous_);
    }
    ScopedThreadCount(const ScopedThreadCount&) = delete;
    ScopedThreadCount& operator=(const ScopedThreadCount&) = delete;

private:
    bool active_ = false;
    uint32_t previous_ = 0;
};

struct BilerpInfo {
    uint32_t base00, base10, base01, base11;
    float w00, w10, w01, w11;
};

inline BilerpInfo computeBilerp(uint32_t grid_off, uint32_t gw, uint32_t gh, uint32_t ch, float u, float v) noexcept {
    const float gx = u * static_cast<float>(gw) - 0.5f;
    const float gy = v * static_cast<float>(gh) - 0.5f;
    const float fx = std::floor(gx);
    const float fy = std::floor(gy);
    const float tx = gx - fx;
    const float ty = gy - fy;

    const int32_t ix0 = std::clamp(static_cast<int32_t>(fx), 0, static_cast<int32_t>(gw) - 1);
    const int32_t iy0 = std::clamp(static_cast<int32_t>(fy), 0, static_cast<int32_t>(gh) - 1);
    const int32_t ix1 = std::clamp(ix0 + 1, 0, static_cast<int32_t>(gw) - 1);
    const int32_t iy1 = std::clamp(iy0 + 1, 0, static_cast<int32_t>(gh) - 1);

    BilerpInfo bi{};
    bi.base00 = grid_off + (static_cast<uint32_t>(iy0) * gw + static_cast<uint32_t>(ix0)) * ch;
    bi.base10 = grid_off + (static_cast<uint32_t>(iy0) * gw + static_cast<uint32_t>(ix1)) * ch;
    bi.base01 = grid_off + (static_cast<uint32_t>(iy1) * gw + static_cast<uint32_t>(ix0)) * ch;
    bi.base11 = grid_off + (static_cast<uint32_t>(iy1) * gw + static_cast<uint32_t>(ix1)) * ch;
    bi.w00 = (1.0f - tx) * (1.0f - ty);
    bi.w10 = tx * (1.0f - ty);
    bi.w01 = (1.0f - tx) * ty;
    bi.w11 = tx * ty;
    return bi;
}

struct SampleMeta {
    BilerpInfo b0;
    BilerpInfo b1;
    uint32_t target_base;
};

// The latents of a large texture are far bigger than the processor caches, so a step goes through them
// once, block by block: 256 KiB with the gradients and the two Adam moments.
constexpr uint32_t kLatentBlock = 16384u;

// Threads that add gradients to the latents each own some cells: runs of kOwnerRun floats in turn.
// A cell always has the same owner, which takes the samples in order: the sums do not depend on the
// number of threads.
constexpr uint32_t kOwnerRun = 512u;
constexpr uint32_t kCorners = 8u; // 4 cells of G0, then 4 of G1

inline std::array<uint32_t, kCorners> cornerBases(const SampleMeta& sm) noexcept {
    return {sm.b0.base00, sm.b0.base10, sm.b0.base01, sm.b0.base11,
            sm.b1.base00, sm.b1.base10, sm.b1.base01, sm.b1.base11};
}

inline std::array<float, kCorners> cornerWeights(const SampleMeta& sm) noexcept {
    return {sm.b0.w00, sm.b0.w10, sm.b0.w01, sm.b0.w11,
            sm.b1.w00, sm.b1.w10, sm.b1.w01, sm.b1.w11};
}

} // namespace

TrainedParams trainOnCpu(const PreparedTrainingData& prep) {
    TrainedParams out{};
    // Every parallel section runs on CyNNL's persistent thread pool. cpu_threads > 0 overrides its
    // size for this call only (the previous effective size is restored afterwards).
    ScopedThreadCount thread_scope(prep.config.cpu_threads);
    out.device_name = "CPU C++20 / CyNNL (" + std::to_string(cynnl::threadCount()) + " threads)";

    initializeMasterParams(prep, out.latent_params, out.mlp_params);

    // Build CyNNL Adam optimizer configs & states (zero duplicated Adam math!)
    cynnl::OptimizerConfig opt_cfg{};
    opt_cfg.type = cynnl::OptimizerType::Adam;
    opt_cfg.beta1 = 0.9f;
    opt_cfg.beta2 = 0.999f;
    opt_cfg.epsilon = 1e-8f;
    opt_cfg.weightDecay = 0.0f;
    opt_cfg.lossScale = 1.0f;
    opt_cfg.dynamicLossScale = false;

    // One Adam state per block of latents (all of them take the same steps).
    const uint32_t num_latent_blocks =
        prep.total_latent_floats / kLatentBlock + ((prep.total_latent_floats % kLatentBlock != 0u) ? 1u : 0u);
    std::vector<cynnl::OptimizerState> lat_opt_states(num_latent_blocks);
    for (uint32_t b = 0; b < num_latent_blocks; ++b) {
        lat_opt_states[b].init(std::min(kLatentBlock, prep.total_latent_floats - b * kLatentBlock), opt_cfg);
    }
    cynnl::OptimizerState mlp_opt_state{};
    mlp_opt_state.init(prep.total_mlp_floats, opt_cfg);

    // CyNNL CpuMlp: every CyNTC profile (hidden width 32 / 48 / 64, uniform hidden layers) is
    // accepted since CyNNL 0.3 (any multiple of 16 in [16, 128]).
    cynnl::CpuMlp cynnl_mlp;
    {
        const uint32_t hid_w = (prep.num_layers >= 2u) ? prep.layer_dims[1] : 0u;
        for (uint32_t l = 1u; l + 1u < prep.num_layers; ++l) {
            if (prep.layer_dims[l + 1u] != hid_w) {
                out.error = "CPU trainer: non-uniform hidden widths are not supported by CyNNL CpuMlp";
                return out;
            }
        }
        cynnl::MlpConfig mcfg{};
        mcfg.hiddenWidth = hid_w;
        mcfg.hiddenLayers = prep.num_layers - 1u;
        mcfg.outputDim = prep.layer_dims[prep.num_layers];
        mcfg.hiddenActivation = toCynnlAct(prep.config.activation);
        mcfg.outputActivation = cynnl::Activation::None;
        mcfg.leakyReluAlpha = kCyntcLeakyAlpha;
        mcfg.useBias = true;
        auto r = cynnl::CpuMlp::create(prep.layer_dims[0], mcfg, 1u);
        if (!r.ok()) {
            out.error = "CPU trainer: CyNNL CpuMlp::create failed: " + r.status().message;
            return out;
        }
        if (r.value().paramsPerNetwork() != prep.total_mlp_floats) {
            out.error = "CPU trainer: CyNNL MLP parameter layout does not match the CyNTC layout";
            return out;
        }
        cynnl_mlp = std::move(r.value());
    }

    const uint32_t in_dim = prep.layer_dims[0];
    const uint32_t out_dim = prep.layer_dims[prep.num_layers];
    const uint32_t num_steps = prep.config.num_steps;
    const uint32_t batch_size = prep.config.batch_size;
    const uint32_t qat_start = static_cast<uint32_t>(static_cast<float>(num_steps) * prep.config.qat_start_fraction);

    std::vector<float> mlp_grad_sum(prep.total_mlp_floats, 0.0f);
    std::vector<float> lat_grad_sum(prep.total_latent_floats, 0.0f); // all zero between two steps

    // Buffers for CyNNL batched MLP training
    std::vector<SampleMeta> batch_meta(batch_size);
    std::vector<uint8_t> batch_owners(static_cast<size_t>(batch_size) * kCorners);
    const uint32_t num_owners = std::clamp(batch_size / 128u, 1u, std::min(cynnl::threadCount(), 256u));
    const auto cornerChannels = [&](uint32_t corner) {
        return (corner < kCorners / 2u) ? prep.config.grid0_channels : prep.config.grid1_channels;
    };
    std::vector<float> batch_inputs(static_cast<size_t>(batch_size) * in_dim, 0.0f);
    std::vector<float> batch_outputs(static_cast<size_t>(batch_size) * out_dim, 0.0f);
    std::vector<float> batch_d_outputs(static_cast<size_t>(batch_size) * out_dim, 0.0f);
    std::vector<float> batch_d_inputs(static_cast<size_t>(batch_size) * in_dim, 0.0f);
    cynnl::MlpForwardCache mlp_cache{};

    for (uint32_t step = 0; step < num_steps; ++step) {
        const bool qat = (step >= qat_start);
        const float inv_norm = 1.0f / static_cast<float>(batch_size * prep.num_channels);
        std::atomic<bool> latents_usable{true};

        {
            // 1. Sample latent grids + positional encoding in parallel (CyNNL parallelFor)
            cynnl::parallelFor(batch_size, [&](uint32_t begin, uint32_t end, uint32_t) {
                for (uint32_t idx = begin; idx < end; ++idx) {
                    const uint32_t h0 = pcg32Hash(prep.config.seed ^ (step * 1664525u) ^ (idx * 1013904223u));
                    const uint32_t h1 = pcg32Hash(h0 ^ 0x9E3779B9u);
                    const uint32_t h2 = pcg32Hash(h1 ^ 0x85EBCA6Bu);

                    uint32_t mip = 0;
                    if (prep.num_mips > 1u) {
                        if (prep.is_cluster_mode) {
                            mip = h2 % prep.num_mips;
                        } else {
                            const uint32_t r = h2 & 255u;
                            mip = (r < 166u) ? 0u : (1u + (r % (prep.num_mips - 1u)));
                        }
                    }

                    const auto& mi = prep.mips[mip];
                    const uint32_t px = h0 % mi.width;
                    const uint32_t py = h1 % mi.height;
                    const float u = (static_cast<float>(px) + 0.5f) / static_cast<float>(mi.width);
                    const float v = (static_cast<float>(py) + 0.5f) / static_cast<float>(mi.height);

                    const auto b0 = computeBilerp(mi.g0_float_offset, mi.g0_width, mi.g0_height, prep.config.grid0_channels, u, v);
                    const auto b1 = computeBilerp(mi.g1_float_offset, mi.g1_width, mi.g1_height, prep.config.grid1_channels, u, v);
                    batch_meta[idx] = {b0, b1, mi.target_float_offset + (py * mi.width + px) * prep.num_channels};
                    const auto bases = cornerBases(batch_meta[idx]);
                    for (uint32_t k = 0; k < kCorners; ++k) {
                        batch_owners[static_cast<size_t>(idx) * kCorners + k] =
                            static_cast<uint8_t>((bases[k] / kOwnerRun) % num_owners);
                    }

                    float* dst = batch_inputs.data() + static_cast<size_t>(idx) * in_dim;
                    auto sampleGrid = [&](const BilerpInfo& bi, uint32_t ch, uint32_t dst_off) {
                        for (uint32_t c = 0; c < ch; ++c) {
                            float v00 = out.latent_params[bi.base00 + c];
                            float v10 = out.latent_params[bi.base10 + c];
                            float v01 = out.latent_params[bi.base01 + c];
                            float v11 = out.latent_params[bi.base11 + c];
                            if (qat) {
                                v00 = fakeQuantSte(v00, kLatentQScale);
                                v10 = fakeQuantSte(v10, kLatentQScale);
                                v01 = fakeQuantSte(v01, kLatentQScale);
                                v11 = fakeQuantSte(v11, kLatentQScale);
                            }
                            dst[dst_off + c] = bi.w00 * v00 + bi.w10 * v10 + bi.w01 * v01 + bi.w11 * v11;
                        }
                    };
                    sampleGrid(b0, prep.config.grid0_channels, 0u);
                    sampleGrid(b1, prep.config.grid1_channels, prep.config.grid0_channels);

                    const float fx = u * static_cast<float>(mi.g0_width);
                    const float fy = v * static_cast<float>(mi.g0_height);
                    const float lod_norm = (!prep.is_cluster_mode && prep.num_mips > 1u)
                        ? (static_cast<float>(mip) / static_cast<float>(prep.num_mips - 1u))
                        : 0.0f;
                    computePositionalEncoding(
                        fx, fy, lod_norm, prep.config.pos_encoding_dims,
                        dst + prep.config.grid0_channels + prep.config.grid1_channels);
                }
            }, 256u);

            // 2. Forward MLP via CyNNL CpuMlp. QAT phase: CyNNL reference scheme (<cynnl/core/qat.hpp>),
            //    per-row INT8 weights + per-sample INT8 layer inputs = exactly the DP4a inference path.
            cynnl::QatConfig qcfg{};
            qcfg.enabled = qat;
            qcfg.quantizeHiddenActivations = qat;
            cynnl_mlp.forwardTrain(batch_inputs, out.mlp_params, batch_outputs, mlp_cache, batch_size, 0u, qcfg);

            // 3. Output gradients of the weighted MSE loss
            const auto sampleDiff = [&](uint32_t idx, uint32_t c) {
                return batch_outputs[static_cast<size_t>(idx) * out_dim + c] -
                       prep.target_pixels[batch_meta[idx].target_base + c];
            };
            cynnl::parallelFor(batch_size, [&](uint32_t begin, uint32_t end, uint32_t) {
                for (uint32_t idx = begin; idx < end; ++idx) {
                    float* dout = batch_d_outputs.data() + static_cast<size_t>(idx) * out_dim;
                    for (uint32_t c = 0; c < prep.num_channels; ++c) {
                        dout[c] = 2.0f * sampleDiff(idx, c) * prep.channel_weights[c] * inv_norm;
                    }
                }
            }, 256u);
            if (step + 1u == num_steps) { // the loss itself is only reported
                double step_loss = 0.0;
                for (uint32_t idx = 0; idx < batch_size; ++idx) {
                    for (uint32_t c = 0; c < prep.num_channels; ++c) {
                        const float diff = sampleDiff(idx, c);
                        step_loss += static_cast<double>(diff * diff * prep.channel_weights[c] * inv_norm);
                    }
                }
                out.final_loss = step_loss;
            }

            // 4. Backward MLP via CyNNL CpuMlp
            std::fill(mlp_grad_sum.begin(), mlp_grad_sum.end(), 0.0f);
            cynnl_mlp.backward(
                batch_inputs, out.mlp_params, mlp_cache,
                batch_d_outputs, mlp_grad_sum, batch_d_inputs, 0u, qcfg);

            // 5. Scatter gradients back into latent grids G0 & G1, then check the cells that received some
            cynnl::parallelForWorkers(num_owners, num_owners, [&](uint32_t begin, uint32_t end, uint32_t) {
                for (uint32_t owner = begin; owner < end; ++owner) {
                    // fn(cell, sample, corner) for every corner of the batch in a cell of this owner
                    const auto forEachCorner = [&](const auto& fn) {
                        for (uint32_t idx = 0; idx < batch_size; ++idx) {
                            const uint8_t* owners = batch_owners.data() + static_cast<size_t>(idx) * kCorners;
                            for (uint32_t k = 0; k < kCorners; ++k) {
                                if (owners[k] == owner) fn(cornerBases(batch_meta[idx])[k], idx, k);
                            }
                        }
                    };
                    forEachCorner([&](uint32_t base, uint32_t idx, uint32_t k) {
                        const float weight = cornerWeights(batch_meta[idx])[k];
                        const float* din = batch_d_inputs.data() + static_cast<size_t>(idx) * in_dim +
                                           ((k < kCorners / 2u) ? 0u : prep.config.grid0_channels);
                        for (uint32_t c = 0; c < cornerChannels(k); ++c) {
                            float g = din[c] * weight;
                            if (qat) g = fakeQuantSteGrad(out.latent_params[base + c], kLatentQScale, g);
                            lat_grad_sum[base + c] += g;
                        }
                    });
                    forEachCorner([&](uint32_t base, uint32_t, uint32_t k) {
                        const std::span<const float> cell(lat_grad_sum.data() + base, cornerChannels(k));
                        if (!cynnl::gradientsUsable(cell, opt_cfg.lossScale)) {
                            latents_usable.store(false, std::memory_order_relaxed);
                        }
                    });
                }
            });
        }

        // Cosine learning rate decay + CyNNL Adam optimizer step
        const float progress = static_cast<float>(step) / static_cast<float>(std::max(1u, num_steps - 1u));
        const float cos_mult = 0.05f + 0.95f * 0.5f * (1.0f + std::cos(std::numbers::pi_v<float> * progress));
        const float lr_lat = prep.config.lr_latent * cos_mult;
        const float lr_mlp = prep.config.lr_mlp * cos_mult;

        // Latents: the rule of cynnl::stepOptimizer (one unusable gradient and none of them moves), but
        // everything a block needs is done while it is in the cache.
        cynnl::parallelFor(num_latent_blocks, [&](uint32_t begin, uint32_t end, uint32_t) {
            for (uint32_t b = begin; b < end; ++b) {
                const size_t first = static_cast<size_t>(b) * kLatentBlock;
                const size_t count = lat_opt_states[b].m.size();
                const std::span<float> latents(out.latent_params.data() + first, count);
                const std::span<float> grads(lat_grad_sum.data() + first, count);
                if (latents_usable.load(std::memory_order_relaxed)) {
                    cynnl::applyOptimizerStep(latents, grads, lat_opt_states[b], opt_cfg, lr_lat, opt_cfg.lossScale);
                }
                for (float& p : latents) p = std::clamp(p, -1.0f, 1.0f);
                std::fill(grads.begin(), grads.end(), 0.0f);
            }
        }, 1u);
        cynnl::stepOptimizer(out.mlp_params, mlp_grad_sum, mlp_opt_state, opt_cfg, lr_mlp);
    }

    out.ok = true;
    return out;
}

} // namespace cyntc::detail
