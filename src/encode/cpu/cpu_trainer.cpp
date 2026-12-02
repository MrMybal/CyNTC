#include "trainer_internal.hpp"
#include <cyntc/core/decoder_cpu.hpp>

#include <cynnl/core/mlp.hpp>
#include <cynnl/core/optimizer.hpp>
#include <cynnl/core/types.hpp>

#include <algorithm>
#include <cmath>
#include <numbers>
#include <thread>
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

inline float fakeQuantSte(float x, float scale) noexcept {
    const float inv_s = 1.0f / std::max(scale, 1e-8f);
    return std::round(std::clamp(x * inv_s, -127.0f, 127.0f)) * scale;
}

inline float fakeQuantSteGrad(float x, float scale, float d_out) noexcept {
    return (std::fabs(x) <= 127.0f * scale) ? d_out : 0.0f;
}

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

} // namespace

TrainedParams trainOnCpu(const PreparedTrainingData& prep) {
    TrainedParams out{};
    const uint32_t hw_threads = std::max(1u, std::thread::hardware_concurrency());
    const uint32_t num_threads = (prep.config.cpu_threads > 0) ? prep.config.cpu_threads : hw_threads;
    out.device_name = "CPU C++20 / CyNNL (" + std::to_string(num_threads) + " threads)";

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

    cynnl::OptimizerState lat_opt_state{};
    cynnl::OptimizerState mlp_opt_state{};
    lat_opt_state.init(prep.total_latent_floats, opt_cfg);
    mlp_opt_state.init(prep.total_mlp_floats, opt_cfg);

    // Attempt to build a CyNNL CpuMlp (supported for hiddenWidth in {16, 32, 64, 128}, i.e. Tiny32/Standard64/Deep64)
    cynnl::CpuMlp cynnl_mlp;
    bool use_cynnl_mlp = false;
    if (prep.num_layers >= 2u) {
        const uint32_t hid_w = prep.layer_dims[1];
        bool uniform_hid = true;
        for (uint32_t l = 1u; l + 1u < prep.num_layers; ++l) {
            if (prep.layer_dims[l + 1u] != hid_w) uniform_hid = false;
        }
        if (uniform_hid) {
            cynnl::MlpConfig mcfg{};
            mcfg.hiddenWidth = hid_w;
            mcfg.hiddenLayers = prep.num_layers - 1u;
            mcfg.outputDim = prep.layer_dims[prep.num_layers];
            mcfg.hiddenActivation = toCynnlAct(prep.config.activation);
            mcfg.outputActivation = cynnl::Activation::None;
            mcfg.leakyReluAlpha = kCyntcLeakyAlpha;
            mcfg.useBias = true;
            if (auto r = cynnl::CpuMlp::create(prep.layer_dims[0], mcfg, 1u);
                r.ok() && r.value().paramsPerNetwork() == prep.total_mlp_floats) {
                cynnl_mlp = std::move(r.value());
                use_cynnl_mlp = true;
            }
        }
    }

    const uint32_t in_dim = prep.layer_dims[0];
    const uint32_t out_dim = prep.layer_dims[prep.num_layers];
    const uint32_t num_steps = prep.config.num_steps;
    const uint32_t batch_size = prep.config.batch_size;
    const uint32_t qat_start = static_cast<uint32_t>(static_cast<float>(num_steps) * prep.config.qat_start_fraction);
    const float latent_q_scale = 1.0f / 127.0f;
    const float act_q_scale = 4.0f / 127.0f;
    const auto cynnl_act = toCynnlAct(prep.config.activation);

    std::vector<float> mlp_grad_sum(prep.total_mlp_floats, 0.0f);
    std::vector<float> lat_grad_sum(prep.total_latent_floats, 0.0f);
    std::array<float, kMaxLayers> observed_act_max{};
    observed_act_max.fill(1.0f);

    // Buffers for CyNNL batched MLP training path
    std::vector<SampleMeta> batch_meta(batch_size);
    std::vector<float> batch_inputs(static_cast<size_t>(batch_size) * in_dim, 0.0f);
    std::vector<float> batch_outputs(static_cast<size_t>(batch_size) * out_dim, 0.0f);
    std::vector<float> batch_d_outputs(static_cast<size_t>(batch_size) * out_dim, 0.0f);
    std::vector<float> batch_d_inputs(static_cast<size_t>(batch_size) * in_dim, 0.0f);
    cynnl::MlpForwardCache mlp_cache{};

    // Fallback buffers for non-power-of-two widths (e.g. legacy Standard48)
    std::vector<std::vector<float>> t_mlp_grads;
    std::vector<std::vector<float>> t_lat_grads;
    std::vector<double> t_loss;
    std::vector<float> q_weights;
    if (!use_cynnl_mlp) {
        t_mlp_grads.assign(num_threads, std::vector<float>(prep.total_mlp_floats, 0.0f));
        t_lat_grads.assign(num_threads, std::vector<float>(prep.total_latent_floats, 0.0f));
        t_loss.assign(num_threads, 0.0);
        q_weights.resize(prep.total_mlp_floats, 0.0f);
    }

    for (uint32_t step = 0; step < num_steps; ++step) {
        const bool qat = (step >= qat_start);
        const float inv_norm = 1.0f / static_cast<float>(batch_size * prep.num_channels);

        if (use_cynnl_mlp) {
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

                    float* dst = batch_inputs.data() + static_cast<size_t>(idx) * in_dim;
                    auto sampleGrid = [&](const BilerpInfo& bi, uint32_t ch, uint32_t dst_off) {
                        for (uint32_t c = 0; c < ch; ++c) {
                            float v00 = out.latent_params[bi.base00 + c];
                            float v10 = out.latent_params[bi.base10 + c];
                            float v01 = out.latent_params[bi.base01 + c];
                            float v11 = out.latent_params[bi.base11 + c];
                            if (qat) {
                                v00 = fakeQuantSte(v00, latent_q_scale);
                                v10 = fakeQuantSte(v10, latent_q_scale);
                                v01 = fakeQuantSte(v01, latent_q_scale);
                                v11 = fakeQuantSte(v11, latent_q_scale);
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

            // 2. Forward MLP via CyNNL CpuMlp (with STE QAT in final phase)
            cynnl::QatConfig qcfg{};
            qcfg.enabled = qat;
            qcfg.quantizeHiddenActivations = qat;
            cynnl_mlp.forwardTrain(batch_inputs, out.mlp_params, batch_outputs, mlp_cache, batch_size, 0u, qcfg);

            // 3. Weighted MSE loss & output gradients
            double step_loss = 0.0;
            std::fill(batch_d_outputs.begin(), batch_d_outputs.end(), 0.0f);
            for (uint32_t idx = 0; idx < batch_size; ++idx) {
                const uint32_t t_base = batch_meta[idx].target_base;
                const float* pred = batch_outputs.data() + static_cast<size_t>(idx) * out_dim;
                float* dout = batch_d_outputs.data() + static_cast<size_t>(idx) * out_dim;
                for (uint32_t c = 0; c < prep.num_channels; ++c) {
                    const float diff = pred[c] - prep.target_pixels[t_base + c];
                    const float cw = prep.channel_weights[c];
                    step_loss += static_cast<double>(diff * diff * cw * inv_norm);
                    dout[c] = 2.0f * diff * cw * inv_norm;
                }
            }
            out.final_loss = step_loss;

            // 4. Backward MLP via CyNNL CpuMlp
            std::fill(mlp_grad_sum.begin(), mlp_grad_sum.end(), 0.0f);
            cynnl_mlp.backward(
                batch_inputs, out.mlp_params, mlp_cache,
                batch_d_outputs, mlp_grad_sum, batch_d_inputs, 0u, qcfg);

            // 5. Scatter gradients back into latent grids G0 & G1
            std::fill(lat_grad_sum.begin(), lat_grad_sum.end(), 0.0f);
            for (uint32_t idx = 0; idx < batch_size; ++idx) {
                const auto& sm = batch_meta[idx];
                const float* din = batch_d_inputs.data() + static_cast<size_t>(idx) * in_dim;
                auto scatterGrid = [&](const BilerpInfo& bi, uint32_t ch, uint32_t src_off) {
                    for (uint32_t c = 0; c < ch; ++c) {
                        const float g = din[src_off + c];
                        float g00 = g * bi.w00, g10 = g * bi.w10, g01 = g * bi.w01, g11 = g * bi.w11;
                        if (qat) {
                            g00 = fakeQuantSteGrad(out.latent_params[bi.base00 + c], latent_q_scale, g00);
                            g10 = fakeQuantSteGrad(out.latent_params[bi.base10 + c], latent_q_scale, g10);
                            g01 = fakeQuantSteGrad(out.latent_params[bi.base01 + c], latent_q_scale, g01);
                            g11 = fakeQuantSteGrad(out.latent_params[bi.base11 + c], latent_q_scale, g11);
                        }
                        lat_grad_sum[bi.base00 + c] += g00;
                        lat_grad_sum[bi.base10 + c] += g10;
                        lat_grad_sum[bi.base01 + c] += g01;
                        lat_grad_sum[bi.base11 + c] += g11;
                    }
                };
                scatterGrid(sm.b0, prep.config.grid0_channels, 0u);
                scatterGrid(sm.b1, prep.config.grid1_channels, prep.config.grid0_channels);
            }

            if (step + 10 >= num_steps) {
                for (uint32_t l = 1; l < prep.num_layers; ++l) {
                    const auto& pa = mlp_cache.postActs[l - 1];
                    for (float v : pa) {
                        observed_act_max[l] = std::max(observed_act_max[l], std::fabs(v));
                    }
                }
            }
        } else {
            // Legacy fallback for custom non-power-of-two hidden width (e.g. Standard48)
            if (qat) {
                q_weights = out.mlp_params;
                for (uint32_t l = 0; l < prep.num_layers; ++l) {
                    const auto& ld = prep.layers[l];
                    for (uint32_t o = 0; o < ld.out_dim; ++o) {
                        float max_abs = 0.0f;
                        for (uint32_t k = 0; k < ld.in_dim; ++k) {
                            max_abs = std::max(max_abs, std::fabs(out.mlp_params[ld.w_offset + o * ld.in_dim + k]));
                        }
                        const float ws = std::max(max_abs / 127.0f, 1e-6f);
                        for (uint32_t k = 0; k < ld.in_dim; ++k) {
                            q_weights[ld.w_offset + o * ld.in_dim + k] =
                                fakeQuantSte(out.mlp_params[ld.w_offset + o * ld.in_dim + k], ws);
                        }
                    }
                }
            }
            const float* active_mlp = qat ? q_weights.data() : out.mlp_params.data();

            auto worker = [&](uint32_t tid) {
                auto& lg = t_lat_grads[tid];
                auto& mg = t_mlp_grads[tid];
                std::fill(lg.begin(), lg.end(), 0.0f);
                std::fill(mg.begin(), mg.end(), 0.0f);
                t_loss[tid] = 0.0;

                const uint32_t begin = (batch_size * tid) / num_threads;
                const uint32_t end   = (batch_size * (tid + 1u)) / num_threads;

                float acts[kMaxLayers + 1][kMaxHiddenDim]{};
                float pre_acts[kMaxLayers][kMaxHiddenDim]{};
                float d_cur[kMaxHiddenDim]{};
                float d_next[kMaxHiddenDim]{};

                for (uint32_t idx = begin; idx < end; ++idx) {
                    const uint32_t h0 = pcg32Hash(prep.config.seed ^ (step * 1664525u) ^ (idx * 1013904223u));
                    const uint32_t h1 = pcg32Hash(h0 ^ 0x9E3779B9u);
                    const uint32_t h2 = pcg32Hash(h1 ^ 0x85EBCA6Bu);

                    uint32_t mip = 0;
                    if (prep.num_mips > 1u) {
                        mip = prep.is_cluster_mode ? (h2 % prep.num_mips)
                                                   : (((h2 & 255u) < 166u) ? 0u : (1u + ((h2 & 255u) % (prep.num_mips - 1u))));
                    }
                    const auto& mi = prep.mips[mip];
                    const uint32_t px = h0 % mi.width;
                    const uint32_t py = h1 % mi.height;
                    const float u = (static_cast<float>(px) + 0.5f) / static_cast<float>(mi.width);
                    const float v = (static_cast<float>(py) + 0.5f) / static_cast<float>(mi.height);

                    const auto b0 = computeBilerp(mi.g0_float_offset, mi.g0_width, mi.g0_height, prep.config.grid0_channels, u, v);
                    const auto b1 = computeBilerp(mi.g1_float_offset, mi.g1_width, mi.g1_height, prep.config.grid1_channels, u, v);
                    auto sampleGrid = [&](const BilerpInfo& bi, uint32_t ch, uint32_t dst_off) {
                        for (uint32_t c = 0; c < ch; ++c) {
                            float v00 = out.latent_params[bi.base00 + c];
                            float v10 = out.latent_params[bi.base10 + c];
                            float v01 = out.latent_params[bi.base01 + c];
                            float v11 = out.latent_params[bi.base11 + c];
                            if (qat) {
                                v00 = fakeQuantSte(v00, latent_q_scale);
                                v10 = fakeQuantSte(v10, latent_q_scale);
                                v01 = fakeQuantSte(v01, latent_q_scale);
                                v11 = fakeQuantSte(v11, latent_q_scale);
                            }
                            acts[0][dst_off + c] = bi.w00 * v00 + bi.w10 * v10 + bi.w01 * v01 + bi.w11 * v11;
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
                        acts[0] + prep.config.grid0_channels + prep.config.grid1_channels);

                    for (uint32_t l = 0; l < prep.num_layers; ++l) {
                        const auto& ld = prep.layers[l];
                        const bool is_last = (l + 1u == prep.num_layers);
                        for (uint32_t o = 0; o < ld.out_dim; ++o) {
                            float acc = active_mlp[ld.b_offset + o];
                            const float* row = active_mlp + ld.w_offset + o * ld.in_dim;
                            for (uint32_t k = 0; k < ld.in_dim; ++k) acc += row[k] * acts[l][k];
                            pre_acts[l][o] = acc;
                            if (is_last) {
                                acts[l + 1][o] = acc;
                            } else {
                                float a = cynnl::activateForward(cynnl_act, acc, kCyntcLeakyAlpha);
                                if (qat) a = fakeQuantSte(a, act_q_scale);
                                acts[l + 1][o] = a;
                            }
                        }
                    }

                    std::fill(d_cur, d_cur + kMaxOutDim, 0.0f);
                    const uint32_t t_base = mi.target_float_offset + (py * mi.width + px) * prep.num_channels;
                    for (uint32_t c = 0; c < prep.num_channels; ++c) {
                        const float diff = acts[prep.num_layers][c] - prep.target_pixels[t_base + c];
                        const float cw = prep.channel_weights[c];
                        t_loss[tid] += static_cast<double>(diff * diff * cw * inv_norm);
                        d_cur[c] = 2.0f * diff * cw * inv_norm;
                    }

                    for (int li = static_cast<int>(prep.num_layers) - 1; li >= 0; --li) {
                        const uint32_t l = static_cast<uint32_t>(li);
                        const auto& ld = prep.layers[l];
                        const bool is_last = (l + 1u == prep.num_layers);
                        std::fill(d_next, d_next + ld.in_dim, 0.0f);
                        for (uint32_t o = 0; o < ld.out_dim; ++o) {
                            float d_pre = d_cur[o];
                            if (!is_last) {
                                const float a_raw = cynnl::activateForward(cynnl_act, pre_acts[l][o], kCyntcLeakyAlpha);
                                if (qat) d_pre = fakeQuantSteGrad(a_raw, act_q_scale, d_pre);
                                d_pre = cynnl::activateBackward(cynnl_act, pre_acts[l][o], d_pre, kCyntcLeakyAlpha);
                            }
                            mg[ld.b_offset + o] += d_pre;
                            float* gw_row = mg.data() + ld.w_offset + o * ld.in_dim;
                            const float* w_row = out.mlp_params.data() + ld.w_offset + o * ld.in_dim;
                            for (uint32_t k = 0; k < ld.in_dim; ++k) {
                                gw_row[k] += d_pre * acts[l][k];
                                d_next[k] += w_row[k] * d_pre;
                            }
                        }
                        std::copy(d_next, d_next + ld.in_dim, d_cur);
                    }

                    auto scatterGrid = [&](const BilerpInfo& bi, uint32_t ch, uint32_t src_off) {
                        for (uint32_t c = 0; c < ch; ++c) {
                            const float g = d_cur[src_off + c];
                            float g00 = g * bi.w00, g10 = g * bi.w10, g01 = g * bi.w01, g11 = g * bi.w11;
                            if (qat) {
                                g00 = fakeQuantSteGrad(out.latent_params[bi.base00 + c], latent_q_scale, g00);
                                g10 = fakeQuantSteGrad(out.latent_params[bi.base10 + c], latent_q_scale, g10);
                                g01 = fakeQuantSteGrad(out.latent_params[bi.base01 + c], latent_q_scale, g01);
                                g11 = fakeQuantSteGrad(out.latent_params[bi.base11 + c], latent_q_scale, g11);
                            }
                            lg[bi.base00 + c] += g00;
                            lg[bi.base10 + c] += g10;
                            lg[bi.base01 + c] += g01;
                            lg[bi.base11 + c] += g11;
                        }
                    };
                    scatterGrid(b0, prep.config.grid0_channels, 0u);
                    scatterGrid(b1, prep.config.grid1_channels, prep.config.grid0_channels);
                }
            };

            if (num_threads == 1) {
                worker(0);
            } else {
                std::vector<std::thread> threads;
                threads.reserve(num_threads);
                for (uint32_t t = 0; t < num_threads; ++t) threads.emplace_back(worker, t);
                for (auto& th : threads) th.join();
            }

            std::fill(mlp_grad_sum.begin(), mlp_grad_sum.end(), 0.0f);
            std::fill(lat_grad_sum.begin(), lat_grad_sum.end(), 0.0f);
            double step_loss = 0.0;
            for (uint32_t t = 0; t < num_threads; ++t) {
                step_loss += t_loss[t];
                for (uint32_t i = 0; i < prep.total_mlp_floats; ++i) mlp_grad_sum[i] += t_mlp_grads[t][i];
                for (uint32_t i = 0; i < prep.total_latent_floats; ++i) lat_grad_sum[i] += t_lat_grads[t][i];
            }
            out.final_loss = step_loss;
        }

        // Cosine learning rate decay + CyNNL Adam optimizer step
        const float progress = static_cast<float>(step) / static_cast<float>(std::max(1u, num_steps - 1u));
        const float cos_mult = 0.05f + 0.95f * 0.5f * (1.0f + std::cos(std::numbers::pi_v<float> * progress));
        const float lr_lat = prep.config.lr_latent * cos_mult;
        const float lr_mlp = prep.config.lr_mlp * cos_mult;

        cynnl::stepOptimizer(out.latent_params, lat_grad_sum, lat_opt_state, opt_cfg, lr_lat);
        for (float& p : out.latent_params) {
            p = std::clamp(p, -1.0f, 1.0f);
        }
        cynnl::stepOptimizer(out.mlp_params, mlp_grad_sum, mlp_opt_state, opt_cfg, lr_mlp);
    }

    out.layer_act_scales[0] = 1.0f / 127.0f;
    for (uint32_t l = 1; l < prep.num_layers; ++l) {
        out.layer_act_scales[l] = std::max(std::min(observed_act_max[l], 4.0f), 0.25f) / 127.0f;
    }
    out.ok = true;
    return out;
}

} // namespace cyntc::detail
