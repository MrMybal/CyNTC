#include <cyntc/core/decoder_cpu.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace cyntc {

namespace {

inline float triSigned(float x) noexcept {
    const float f = x - std::floor(x);
    return 1.0f - 4.0f * std::fabs(f - 0.5f);
}

inline float evalActivation(float x, ActivationType act) noexcept {
    if (act == ActivationType::LeakyReLU) {
        return (x >= 0.0f) ? x : (0.1f * x);
    }
    // Hard-Swish: x * clamp(x + 3, 0, 6) / 6
    const float t = std::clamp(x + 3.0f, 0.0f, 6.0f);
    return x * (t * (1.0f / 6.0f));
}

inline float roundHalf(float x) noexcept {
    return halfToFloat(floatToHalf(x));
}

inline int8_t quantizeInt8(float x, float inv_scale) noexcept {
    const float scaled = std::clamp(x * inv_scale, -127.0f, 127.0f);
    return static_cast<int8_t>(std::lrintf(scaled));
}

inline float readLatentElem(const uint8_t* base, uint32_t idx, LatentFormat fmt) noexcept {
    if (fmt == LatentFormat::Float16) {
        uint16_t h = 0;
        std::memcpy(&h, base + idx * 2u, sizeof(uint16_t));
        return halfToFloat(h);
    }
    const int8_t q = static_cast<int8_t>(base[idx]);
    return static_cast<float>(q) * (1.0f / 127.0f);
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

} // namespace

void computePositionalEncoding(
    float fx, float fy, float lod_norm, uint32_t pos_dims, float* out_pos) noexcept {
    const float lod_s = 2.0f * lod_norm - 1.0f;
    if (pos_dims >= 8) {
        out_pos[0] = triSigned(fx);
        out_pos[1] = triSigned(fx + 0.25f);
        out_pos[2] = triSigned(fy);
        out_pos[3] = triSigned(fy + 0.25f);
        if (pos_dims == 8) {
            out_pos[4] = triSigned(fx * 2.0f);
            out_pos[5] = triSigned(fy * 2.0f);
            out_pos[6] = lod_s;
            out_pos[7] = lod_s * lod_s * 2.0f - 1.0f;
            return;
        }
        out_pos[4] = triSigned(fx * 2.0f);
        out_pos[5] = triSigned(fx * 2.0f + 0.25f);
        out_pos[6] = triSigned(fy * 2.0f);
        out_pos[7] = triSigned(fy * 2.0f + 0.25f);
    }
    if (pos_dims >= 16) {
        out_pos[8]  = triSigned(fx * 4.0f);
        out_pos[9]  = triSigned(fx * 4.0f + 0.25f);
        out_pos[10] = triSigned(fy * 4.0f);
        out_pos[11] = triSigned(fy * 4.0f + 0.25f);
        out_pos[12] = triSigned(fx + fy);
        out_pos[13] = triSigned(fx - fy);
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
    const auto act = static_cast<ActivationType>(mlp->activation);

    CntcLayerMeta metas[kMaxLayers]{};
    std::memcpy(metas, mlp_base, sizeof(metas));

    float* src = buf_a;
    float* dst = buf_b;

    for (uint32_t l = 0; l < mlp->num_layers; ++l) {
        const uint32_t in_dim = mlp->layer_dims[l];
        const uint32_t out_dim = mlp->layer_dims[l + 1];
        const auto& meta = metas[l];

        const uint8_t* w_ptr = mlp_base + meta.weights_offset;
        const float* scales = reinterpret_cast<const float*>(mlp_base + meta.scales_offset);
        const float* biases = reinterpret_cast<const float*>(mlp_base + meta.biases_offset);

        const bool is_last = (l + 1u == mlp->num_layers);

        if (precision == CpuDecodePrecision::Int8Dp4a && wfmt == WeightFormat::Int8PerRow) {
            int8_t x_q[kMaxHiddenDim]{};
            const float inv_act_scale = (meta.input_act_scale > 0.0f) ? (1.0f / meta.input_act_scale) : 127.0f;
            for (uint32_t k = 0; k < in_dim; ++k) {
                x_q[k] = quantizeInt8(src[k], inv_act_scale);
            }
            const int8_t* w_i8 = reinterpret_cast<const int8_t*>(w_ptr);
            for (uint32_t o = 0; o < out_dim; ++o) {
                int32_t acc = 0;
                const int8_t* row = w_i8 + o * in_dim;
                for (uint32_t k = 0; k < in_dim; ++k) {
                    acc += static_cast<int32_t>(row[k]) * static_cast<int32_t>(x_q[k]);
                }
                float y = static_cast<float>(acc) * (scales[o] * meta.input_act_scale) + biases[o];
                dst[o] = is_last ? y : evalActivation(y, act);
            }
        } else if (precision == CpuDecodePrecision::Float16) {
            float x_h[kMaxHiddenDim]{};
            for (uint32_t k = 0; k < in_dim; ++k) {
                x_h[k] = roundHalf(src[k]);
            }
            for (uint32_t o = 0; o < out_dim; ++o) {
                float acc = 0.0f;
                const float w_scale = scales[o];
                for (uint32_t k = 0; k < in_dim; ++k) {
                    float w = 0.0f;
                    if (wfmt == WeightFormat::Float16) {
                        uint16_t hw = 0;
                        std::memcpy(&hw, w_ptr + (o * in_dim + k) * 2u, sizeof(uint16_t));
                        w = halfToFloat(hw);
                    } else {
                        const int8_t wi = static_cast<int8_t>(w_ptr[o * in_dim + k]);
                        w = roundHalf(static_cast<float>(wi) * w_scale);
                    }
                    acc = roundHalf(acc + roundHalf(w * x_h[k]));
                }
                const float y = roundHalf(acc + roundHalf(biases[o]));
                dst[o] = is_last ? y : roundHalf(evalActivation(y, act));
            }
        } else {
            // Float32 exact reference
            for (uint32_t o = 0; o < out_dim; ++o) {
                float acc = 0.0f;
                const float w_scale = scales[o];
                for (uint32_t k = 0; k < in_dim; ++k) {
                    float w = 0.0f;
                    if (wfmt == WeightFormat::Float16) {
                        uint16_t hw = 0;
                        std::memcpy(&hw, w_ptr + (o * in_dim + k) * 2u, sizeof(uint16_t));
                        w = halfToFloat(hw);
                    } else {
                        const int8_t wi = static_cast<int8_t>(w_ptr[o * in_dim + k]);
                        w = static_cast<float>(wi) * w_scale;
                    }
                    acc += w * src[k];
                }
                const float y = acc + biases[o];
                dst[o] = is_last ? y : evalActivation(y, act);
            }
        }
        std::swap(src, dst);
    }

    // src now holds final output channels
    const uint32_t nc = asset.header.num_channels;
    for (uint32_t c = 0; c < nc; ++c) {
        out_channels[c] = src[c];
    }

    if (apply_denorm) {
        for (const auto& t : asset.textures) {
            for (uint32_t lc = 0; lc < t.channel_count; ++lc) {
                const uint32_t gc = t.first_channel + lc;
                if (gc < nc && lc < 4) {
                    out_channels[gc] = out_channels[gc] * t.channel_scale[lc] + t.channel_bias[lc];
                }
            }
        }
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

    const float inv_w = 1.0f / static_cast<float>(w);
    const float inv_h = 1.0f / static_cast<float>(h);

    for (uint32_t y = 0; y < h; ++y) {
        const float v = (static_cast<float>(y) + 0.5f) * inv_h;
        for (uint32_t x = 0; x < w; ++x) {
            const float u = (static_cast<float>(x) + 0.5f) * inv_w;
            decodePixelCpu(
                asset, mip, u, v,
                out.data() + (static_cast<size_t>(y) * w + x) * nc,
                precision, apply_denorm);
        }
    }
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
    return std::max(std::exp2(v) - 1.0f, 0.0f);
}

} // namespace cyntc
