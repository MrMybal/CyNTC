#include <cyntc/core/decoder_cpu.hpp>

#include <cynnl/core/mlp.hpp>
#include <cynnl/core/numerics.hpp>
#include <cynnl/core/qat.hpp>
#include <cynnl/core/thread_pool.hpp>
#include <cynnl/core/types.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <span>
#include <vector>

namespace cyntc {

namespace {

constexpr float kCyntcLeakyAlpha = 0.1f;

inline cynnl::Activation toCynnlActivation(ActivationType act) noexcept {
    return (act == ActivationType::LeakyReLU)
        ? cynnl::Activation::LeakyReLU
        : cynnl::Activation::HardSwish;
}

inline float triSigned(float x) noexcept {
    const float f = x - std::floor(x);
    return 1.0f - 4.0f * std::fabs(f - 0.5f);
}

inline int8_t quantizeInt8Sym(float x, float inv_scale) noexcept {
    return cynnl::quantizeToInt8(x * inv_scale); // CyNNL INT8 rule: half away from zero, NaN -> 0
}

inline float readLatentElem(const uint8_t* base, uint32_t idx, LatentFormat fmt) noexcept {
    if (fmt == LatentFormat::Float16) {
        uint16_t h = 0;
        std::memcpy(&h, base + idx * 2u, sizeof(uint16_t));
        return cynnl::halfBitsToFloat(h);
    }
    const int8_t q = static_cast<int8_t>(base[idx]);
    return static_cast<float>(q) * (1.0f / 127.0f);
}

// sum_k weight(k) * x[k] in the order of cynnl::CpuMlp (matVec, CyNNL 0.4.2): 8 lanes from 0, reduced
// in a fixed order. The bias is added last. decodePixelCpu and decodeMipCpu give the same bits.
template <typename WeightAt>
inline float rowSum(uint32_t count, const float* x, WeightAt&& weight) noexcept {
    float lane[8]{};
    for (uint32_t k = 0; k < count; ++k) {
        lane[k & 7u] += weight(k) * x[k];
    }
    return ((lane[0] + lane[4]) + (lane[2] + lane[6])) + ((lane[1] + lane[5]) + (lane[3] + lane[7]));
}

void sampleGridBilinear(
    const uint8_t* grid_base,
    uint32_t gw,
    uint32_t gh,
    uint32_t channels,
    LatentFormat fmt,
    float u,
    float v,
    float* out_vec) noexcept {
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

    const float w00 = (1.0f - tx) * (1.0f - ty);
    const float w10 = tx * (1.0f - ty);
    const float w01 = (1.0f - tx) * ty;
    const float w11 = tx * ty;

    const uint32_t idx00 = (static_cast<uint32_t>(iy0) * gw + static_cast<uint32_t>(ix0)) * channels;
    const uint32_t idx10 = (static_cast<uint32_t>(iy0) * gw + static_cast<uint32_t>(ix1)) * channels;
    const uint32_t idx01 = (static_cast<uint32_t>(iy1) * gw + static_cast<uint32_t>(ix0)) * channels;
    const uint32_t idx11 = (static_cast<uint32_t>(iy1) * gw + static_cast<uint32_t>(ix1)) * channels;

    for (uint32_t c = 0; c < channels; ++c) {
        const float v00 = readLatentElem(grid_base, idx00 + c, fmt);
        const float v10 = readLatentElem(grid_base, idx10 + c, fmt);
        const float v01 = readLatentElem(grid_base, idx01 + c, fmt);
        const float v11 = readLatentElem(grid_base, idx11 + c, fmt);
        out_vec[c] = w00 * v00 + w10 * v10 + w01 * v01 + w11 * v11;
    }
}

// Back from the normalized training domain: channel * scale + bias, then linear HDR for HDR_Log
// textures (same as Modes A/B/C on the GPU).
void applyChannelDenorm(const CntcAsset& asset, float* channels) noexcept {
    const uint32_t nc = asset.header.num_channels;
    for (const auto& t : asset.textures) {
        const bool hdr = (static_cast<ColorSpace>(t.color_space) == ColorSpace::HDR_Log);
        for (uint32_t lc = 0; lc < t.channel_count && lc < 4u; ++lc) {
            const uint32_t gc = t.first_channel + lc;
            if (gc < nc) {
                const float v = channels[gc] * t.channel_scale[lc] + t.channel_bias[lc];
                channels[gc] = hdr ? logToHdr(v) : v;
            }
        }
    }
}

// Build a CyNNL CpuMlp + unpacked float/INT8 parameter buffers from a CntcMlpHeader (when dims match CyNNL).
bool tryBuildCynnlMlp(
    const CntcAsset& asset,
    const CntcMlpHeader& mlp,
    cynnl::CpuMlp& out_mlp,
    std::vector<float>& out_params,
    cynnl::QuantizedMlpWeights& out_quant) {
    if (mlp.num_layers < 2u || mlp.num_layers > kMaxLayers) {
        return false;
    }
    const uint32_t hidden_w = mlp.layer_dims[1];
    for (uint32_t l = 1u; l + 1u < mlp.num_layers; ++l) {
        if (mlp.layer_dims[l + 1u] != hidden_w) {
            return false;
        }
    }

    cynnl::MlpConfig mcfg{};
    mcfg.hiddenWidth = hidden_w;
    mcfg.hiddenLayers = mlp.num_layers - 1u;
    mcfg.outputDim = mlp.layer_dims[mlp.num_layers];
    mcfg.hiddenActivation = toCynnlActivation(static_cast<ActivationType>(mlp.activation));
    mcfg.outputActivation = cynnl::Activation::None;
    mcfg.leakyReluAlpha = kCyntcLeakyAlpha;
    mcfg.useBias = true;

    auto res = cynnl::CpuMlp::create(mlp.layer_dims[0], mcfg, 1u);
    if (!res.ok()) {
        return false;
    }
    out_mlp = std::move(res.value());
    out_params.resize(out_mlp.paramsPerNetwork(), 0.0f);

    const uint8_t* mlp_base = asset.mlp_payload.data() + mlp.data_offset;
    const auto wfmt = static_cast<WeightFormat>(mlp.weight_format);
    CntcLayerMeta metas[kMaxLayers]{};
    std::memcpy(metas, mlp_base, sizeof(metas));

    out_quant.weights.clear();
    out_quant.scales.clear();
    out_quant.biases.clear();

    const auto layers = out_mlp.layers();
    for (uint32_t l = 0; l < mlp.num_layers; ++l) {
        const auto& lay = layers[l];
        const auto& meta = metas[l];
        const uint8_t* w_ptr = mlp_base + meta.weights_offset;
        const float* scales = reinterpret_cast<const float*>(mlp_base + meta.scales_offset);
        const float* biases = reinterpret_cast<const float*>(mlp_base + meta.biases_offset);

        for (uint32_t o = 0; o < lay.outDim; ++o) {
            const float ws = scales[o];
            for (uint32_t k = 0; k < lay.inDim; ++k) {
                float w = 0.0f;
                if (wfmt == WeightFormat::Float16) {
                    uint16_t hw = 0;
                    std::memcpy(&hw, w_ptr + (o * lay.inDim + k) * 2u, sizeof(uint16_t));
                    w = cynnl::halfBitsToFloat(hw);
                } else {
                    const int8_t qi = static_cast<int8_t>(w_ptr[o * lay.inDim + k]);
                    out_quant.weights.push_back(qi);
                    w = static_cast<float>(qi) * ws;
                }
                out_params[lay.weightOffset + o * lay.inDim + k] = w;
            }
            out_params[lay.biasOffset + o] = biases[o];
            if (wfmt == WeightFormat::Int8PerRow) {
                out_quant.scales.push_back(ws);
                out_quant.biases.push_back(biases[o]);
            }
        }
    }

    if (wfmt == WeightFormat::Int8PerRow) {
        out_quant.weightsPerNetwork = static_cast<uint32_t>(out_quant.weights.size());
        out_quant.scalesPerNetwork = static_cast<uint32_t>(out_quant.scales.size());
        out_quant.biasesPerNetwork = static_cast<uint32_t>(out_quant.biases.size());
    }
    return true;
}

} // namespace

void computePositionalEncoding(
    float fx, float fy, float lod_norm, uint32_t pos_dims, float* out_pos) noexcept {
    // Strictly sub-Nyquist multi-scale triangle waves (matches cyntc_grid.slang exactly)
    const float lod_s = 2.0f * lod_norm - 1.0f;
    if (pos_dims >= 8) {
        if (pos_dims == 8) {
            out_pos[0] = triSigned(fx * 0.5f);
            out_pos[1] = triSigned(fx * 0.5f + 0.25f);
            out_pos[2] = triSigned(fy * 0.5f);
            out_pos[3] = triSigned(fy * 0.5f + 0.25f);
            out_pos[4] = triSigned(fx);
            out_pos[5] = triSigned(fy);
            out_pos[6] = lod_s;
            out_pos[7] = lod_s * lod_s * 2.0f - 1.0f;
            return;
        }
        out_pos[0] = triSigned(fx * 0.25f);
        out_pos[1] = triSigned(fx * 0.25f + 0.25f);
        out_pos[2] = triSigned(fy * 0.25f);
        out_pos[3] = triSigned(fy * 0.25f + 0.25f);
        out_pos[4] = triSigned(fx * 0.5f);
        out_pos[5] = triSigned(fx * 0.5f + 0.25f);
        out_pos[6] = triSigned(fy * 0.5f);
        out_pos[7] = triSigned(fy * 0.5f + 0.25f);
    }
    if (pos_dims >= 16) {
        out_pos[8]  = triSigned(fx);
        out_pos[9]  = triSigned(fx + 0.25f);
        out_pos[10] = triSigned(fy);
        out_pos[11] = triSigned(fy + 0.25f);
        out_pos[12] = triSigned((fx + fy) * 0.5f);
        out_pos[13] = triSigned((fx - fy) * 0.5f);
        out_pos[14] = lod_s;
        out_pos[15] = lod_s * lod_s * 2.0f - 1.0f;
    }
    for (uint32_t i = 16; i < pos_dims; ++i) {
        out_pos[i] = 0.0f;
    }
}

void sampleLatentGrids(
    const CntcAsset& asset,
    uint32_t mip,
    float u,
    float v,
    float* out_input_vec) noexcept {
    const uint32_t safe_mip = std::min<uint32_t>(mip, static_cast<uint32_t>(asset.mip_grids.size()) - 1u);
    const auto& mg = asset.mip_grids[safe_mip];
    const auto& gh = asset.grid_header;
    const auto lfmt = static_cast<LatentFormat>(gh.latent_format);

    sampleGridBilinear(
        asset.latent_data.data() + mg.g0_byte_offset,
        mg.g0_width, mg.g0_height, gh.grid0_channels, lfmt,
        u, v, out_input_vec);

    sampleGridBilinear(
        asset.latent_data.data() + mg.g1_byte_offset,
        mg.g1_width, mg.g1_height, gh.grid1_channels, lfmt,
        u, v, out_input_vec + gh.grid0_channels);

    const float fx = u * static_cast<float>(mg.g0_width);
    const float fy = v * static_cast<float>(mg.g0_height);
    const float lod_norm = (asset.mip_grids.size() > 1)
        ? static_cast<float>(safe_mip) / static_cast<float>(asset.mip_grids.size() - 1u)
        : 0.0f;

    computePositionalEncoding(
        fx, fy, lod_norm, gh.pos_encoding_dims,
        out_input_vec + gh.grid0_channels + gh.grid1_channels);
}

void decodePixelCpu(
    const CntcAsset& asset,
    uint32_t mip,
    float u,
    float v,
    float* out_channels,
    CpuDecodePrecision precision,
    bool apply_denorm) noexcept {
    const CntcMlpHeader* mlp = asset.findMlp(asset.grid_header.mlp_id);
    if (!mlp) {
        return;
    }

    float buf_a[kMaxHiddenDim]{};
    float buf_b[kMaxHiddenDim]{};
    sampleLatentGrids(asset, mip, u, v, buf_a);

    const uint8_t* mlp_base = asset.mlp_payload.data() + mlp->data_offset;
    const auto wfmt = static_cast<WeightFormat>(mlp->weight_format);
    const auto act = toCynnlActivation(static_cast<ActivationType>(mlp->activation));

    CntcLayerMeta metas[kMaxLayers]{};
    std::memcpy(metas, mlp_base, sizeof(metas));

    float* src = buf_a;
    float* dst = buf_b;

    if (precision == CpuDecodePrecision::Float16) {
        for (uint32_t k = 0; k < mlp->layer_dims[0]; ++k) {
            src[k] = cynnl::roundToFp16(src[k]);
        }
    }

    for (uint32_t l = 0; l < mlp->num_layers; ++l) {
        const uint32_t in_dim = mlp->layer_dims[l];
        const uint32_t out_dim = mlp->layer_dims[l + 1];
        const auto& meta = metas[l];

        const uint8_t* w_ptr = mlp_base + meta.weights_offset;
        const float* scales = reinterpret_cast<const float*>(mlp_base + meta.scales_offset);
        const float* biases = reinterpret_cast<const float*>(mlp_base + meta.biases_offset);
        const bool is_last = (l + 1u == mlp->num_layers);

        if (precision == CpuDecodePrecision::Int8Dp4a && wfmt == WeightFormat::Int8PerRow) {
            // Exact match with cynnl::CpuMlp Int8Dp4aEmulated and cynnlMlpEvalDp4a (per-sample symmetric INT8)
            float max_act = 0.0f;
            for (uint32_t k = 0; k < in_dim; ++k) {
                max_act = std::max(max_act, std::fabs(src[k]));
            }
            const float act_scale = cynnl::int8SymmetricScale(max_act);
            const float inv_act_scale = 1.0f / act_scale;

            int8_t x_q[kMaxHiddenDim]{};
            for (uint32_t k = 0; k < in_dim; ++k) {
                x_q[k] = quantizeInt8Sym(src[k], inv_act_scale);
            }
            const int8_t* w_i8 = reinterpret_cast<const int8_t*>(w_ptr);
            for (uint32_t o = 0; o < out_dim; ++o) {
                int32_t acc = 0;
                const int8_t* row = w_i8 + o * in_dim;
                for (uint32_t k = 0; k < in_dim; ++k) {
                    acc += static_cast<int32_t>(row[k]) * static_cast<int32_t>(x_q[k]);
                }
                const float y = static_cast<float>(acc) * (scales[o] * act_scale) + biases[o];
                dst[o] = is_last ? y : cynnl::activateForward(act, y, kCyntcLeakyAlpha);
            }
        } else if (precision == CpuDecodePrecision::Float16) {
            // Exact match with cynnl::CpuMlp Fp16Emulated
            for (uint32_t o = 0; o < out_dim; ++o) {
                const float w_scale = scales[o];
                const float sum = rowSum(in_dim, src, [&](uint32_t k) {
                    if (wfmt == WeightFormat::Float16) {
                        uint16_t hw = 0;
                        std::memcpy(&hw, w_ptr + (o * in_dim + k) * 2u, sizeof(uint16_t));
                        return cynnl::halfBitsToFloat(hw);
                    }
                    const int8_t wi = static_cast<int8_t>(w_ptr[o * in_dim + k]);
                    return cynnl::roundToFp16(static_cast<float>(wi) * w_scale);
                });
                const float pre = cynnl::roundToFp16(cynnl::roundToFp16(biases[o]) + sum);
                const float post = is_last ? pre : cynnl::activateForward(act, pre, kCyntcLeakyAlpha);
                dst[o] = is_last ? post : cynnl::roundToFp16(post);
            }
        } else {
            // Float32 reference (exact match with cynnl::CpuMlp Fp32)
            for (uint32_t o = 0; o < out_dim; ++o) {
                const float w_scale = scales[o];
                const float acc = biases[o] + rowSum(in_dim, src, [&](uint32_t k) {
                    if (wfmt == WeightFormat::Float16) {
                        uint16_t hw = 0;
                        std::memcpy(&hw, w_ptr + (o * in_dim + k) * 2u, sizeof(uint16_t));
                        return cynnl::halfBitsToFloat(hw);
                    }
                    return static_cast<float>(static_cast<int8_t>(w_ptr[o * in_dim + k])) * w_scale;
                });
                dst[o] = is_last ? acc : cynnl::activateForward(act, acc, kCyntcLeakyAlpha);
            }
        }
        std::swap(src, dst);
    }

    const uint32_t nc = asset.header.num_channels;
    for (uint32_t c = 0; c < nc; ++c) {
        out_channels[c] = src[c];
    }
    if (apply_denorm) {
        applyChannelDenorm(asset, out_channels);
    }
}

std::vector<float> decodeMipCpu(
    const CntcAsset& asset,
    uint32_t mip,
    CpuDecodePrecision precision,
    bool apply_denorm) {
    const uint32_t w = std::max(1u, asset.header.width >> mip);
    const uint32_t h = std::max(1u, asset.header.height >> mip);
    const uint32_t nc = asset.header.num_channels;
    std::vector<float> out(static_cast<size_t>(w) * h * nc, 0.0f);

    const CntcMlpHeader* mlp_hdr = asset.findMlp(asset.grid_header.mlp_id);
    if (!mlp_hdr) {
        return out;
    }

    const float inv_w = 1.0f / static_cast<float>(w);
    const float inv_h = 1.0f / static_cast<float>(h);

    // Batched path backed by cynnl::CpuMlp (every CyNTC profile, hidden width 32/48/64), streamed in
    // fixed-size chunks so memory stays bounded (~kDecodeChunk * (in_dim + out_dim) floats per worker)
    // whatever the texture size. CpuMlp::forwardNetwork is reentrant and allocation-free.
    cynnl::CpuMlp cmlp;
    std::vector<float> params;
    cynnl::QuantizedMlpWeights qweights;
    if (tryBuildCynnlMlp(asset, *mlp_hdr, cmlp, params, qweights)) {
        const uint32_t in_dim = cmlp.inputDim();
        const uint32_t out_dim = cmlp.outputDim();

        cynnl::CpuPrecisionMode cmode = cynnl::CpuPrecisionMode::Fp32;
        const cynnl::QuantizedMlpWeights* qptr = nullptr;
        if (precision == CpuDecodePrecision::Float16) {
            cmode = cynnl::CpuPrecisionMode::Fp16Emulated;
            cmlp.roundParamsToFp16(params, params); // forwardNetwork expects pre-rounded FP16 params
        } else if (precision == CpuDecodePrecision::Int8Dp4a &&
                   static_cast<WeightFormat>(mlp_hdr->weight_format) == WeightFormat::Int8PerRow) {
            cmode = cynnl::CpuPrecisionMode::Int8Dp4aEmulated;
            qptr = &qweights;
        }

        constexpr uint32_t kDecodeChunk = 4096u;
        const uint64_t total_px = static_cast<uint64_t>(w) * h;
        const uint32_t num_chunks = static_cast<uint32_t>((total_px + kDecodeChunk - 1u) / kDecodeChunk);
        const uint32_t workers = cynnl::parallelWorkerCount(num_chunks, 1u);
        std::vector<std::vector<float>> ws_in(std::max(1u, workers));
        std::vector<std::vector<float>> ws_out(std::max(1u, workers));

        cynnl::parallelForWorkers(num_chunks, workers, [&](uint32_t c_begin, uint32_t c_end, uint32_t wi) {
            auto& in_buf = ws_in[wi];
            auto& out_buf = ws_out[wi];
            in_buf.resize(static_cast<size_t>(kDecodeChunk) * in_dim);
            out_buf.resize(static_cast<size_t>(kDecodeChunk) * out_dim);
            for (uint32_t ci = c_begin; ci < c_end; ++ci) {
                const uint64_t first = static_cast<uint64_t>(ci) * kDecodeChunk;
                const uint32_t count = static_cast<uint32_t>(std::min<uint64_t>(kDecodeChunk, total_px - first));
                for (uint32_t i = 0; i < count; ++i) {
                    const uint64_t p = first + i;
                    const uint32_t x = static_cast<uint32_t>(p % w);
                    const uint32_t y = static_cast<uint32_t>(p / w);
                    sampleLatentGrids(
                        asset, mip,
                        (static_cast<float>(x) + 0.5f) * inv_w,
                        (static_cast<float>(y) + 0.5f) * inv_h,
                        in_buf.data() + static_cast<size_t>(i) * in_dim);
                }
                cmlp.forwardNetwork(
                    std::span<const float>(in_buf.data(), static_cast<size_t>(count) * in_dim),
                    params,
                    std::span<float>(out_buf.data(), static_cast<size_t>(count) * out_dim),
                    count, cmode, qptr, 0u);
                for (uint32_t i = 0; i < count; ++i) {
                    float* dst = out.data() + static_cast<size_t>(first + i) * nc;
                    const float* src = out_buf.data() + static_cast<size_t>(i) * out_dim;
                    for (uint32_t c = 0; c < nc; ++c) {
                        dst[c] = src[c];
                    }
                    if (apply_denorm) {
                        applyChannelDenorm(asset, dst);
                    }
                }
            }
        });
        return out;
    }

    // Fallback when the MLP cannot be expressed as a cynnl::CpuMlp (non-uniform hidden widths)
    cynnl::parallelFor(h, [&](uint32_t y_begin, uint32_t y_end, uint32_t) {
        for (uint32_t y = y_begin; y < y_end; ++y) {
            const float v = (static_cast<float>(y) + 0.5f) * inv_h;
            for (uint32_t x = 0; x < w; ++x) {
                const float u = (static_cast<float>(x) + 0.5f) * inv_w;
                decodePixelCpu(
                    asset, mip, u, v,
                    out.data() + (static_cast<size_t>(y) * w + x) * nc,
                    precision, apply_denorm);
            }
        }
    }, 16u);
    return out;
}

float srgbToLinear(float c) noexcept {
    c = std::clamp(c, 0.0f, 1.0f);
    if (c <= 0.04045f) {
        return c / 12.92f;
    }
    return std::pow((c + 0.055f) / 1.055f, 2.4f);
}

float linearToSrgb(float c) noexcept {
    c = std::clamp(c, 0.0f, 1.0f);
    if (c <= 0.0031308f) {
        return c * 12.92f;
    }
    return 1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f;
}

float hdrToLog(float v) noexcept {
    return std::log2(std::max(v, 0.0f) + 1.0f);
}

float logToHdr(float v) noexcept {
    return std::max(std::exp2(std::min(v, 127.0f)) - 1.0f, 0.0f); // a float ends just below 2^128
}

} // namespace cyntc
