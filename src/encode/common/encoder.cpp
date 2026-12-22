#include <cyntc/encode/encoder.hpp>
#include <cyntc/core/bc7_hints.hpp>
#include <cyntc/core/decoder_cpu.hpp>
#include "trainer_internal.hpp"

#include <cynnl/core/numerics.hpp>
#include <cynnl/core/qat.hpp>

// Third-party header: compiled without CyNTC's (or the host's) warnings.
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Weverything"
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpedantic"
#endif
#include <nlohmann/json.hpp>
#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <new>
#include <sstream>

namespace cyntc {

namespace detail {

namespace {

inline uint32_t pcg32Hash(uint32_t v) noexcept {
    const uint32_t state = v * 747796405u + 2891336453u;
    const uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

inline float hashToSignedFloat(uint32_t v) noexcept {
    // Maps uint32 to [-1, 1]
    return static_cast<float>(pcg32Hash(v) & 0x00FFFFFFu) * (2.0f / 16777215.0f) - 1.0f;
}

} // namespace

void initializeMasterParams(
    const PreparedTrainingData& prep,
    std::vector<float>& latent_params,
    std::vector<float>& mlp_params) {
    latent_params.resize(prep.total_latent_floats);
    mlp_params.resize(prep.total_mlp_floats);

    // Small uniform initialization for latents in [-0.05, 0.05]
    for (uint32_t i = 0; i < prep.total_latent_floats; ++i) {
        latent_params[i] = 0.05f * hashToSignedFloat(prep.config.seed ^ (i * 2654435761u + 17u));
    }

    // He/Xavier uniform initialization for MLP weights, small bias (0.5 on final layer)
    for (uint32_t l = 0; l < prep.num_layers; ++l) {
        const auto& ld = prep.layers[l];
        const float limit = std::sqrt(6.0f / static_cast<float>(ld.in_dim + ld.out_dim));
        const uint32_t num_w = ld.out_dim * ld.in_dim;
        for (uint32_t i = 0; i < num_w; ++i) {
            const uint32_t h = prep.config.seed ^ ((l + 1u) * 0x9E3779B9u) ^ (i * 0x85EBCA6Bu);
            mlp_params[ld.w_offset + i] = limit * hashToSignedFloat(h);
        }
        const bool is_last = (l + 1u == prep.num_layers);
        for (uint32_t o = 0; o < ld.out_dim; ++o) {
            mlp_params[ld.b_offset + o] = is_last ? 0.5f : 0.0f;
        }
    }
}

void packTrainedAsset(
    const PreparedTrainingData& prep,
    const TrainedParams& trained,
    CntcAsset& out_asset) {
    out_asset = CntcAsset{};
    out_asset.header.width = prep.width;
    out_asset.header.height = prep.height;
    out_asset.header.num_channels = static_cast<uint16_t>(prep.num_channels);
    out_asset.header.num_textures = static_cast<uint16_t>(prep.texture_descs.size());
    out_asset.header.num_mips = static_cast<uint16_t>(prep.num_mips);
    out_asset.header.num_mlps = 1;
    if (prep.config.compress_chunks) {
        out_asset.header.flags |= kFileFlagCompressedChunks;
    }
    out_asset.textures = prep.texture_descs;

    out_asset.grid_header.mlp_id = prep.config.mlp_id;
    out_asset.grid_header.latent_format = static_cast<uint8_t>(prep.config.latent_format);
    out_asset.grid_header.grid0_channels = static_cast<uint8_t>(prep.config.grid0_channels);
    out_asset.grid_header.grid1_channels = static_cast<uint8_t>(prep.config.grid1_channels);
    out_asset.grid_header.grid0_scale_log2 = static_cast<uint8_t>(prep.config.grid0_scale_log2);
    out_asset.grid_header.grid1_scale_log2 = static_cast<uint8_t>(prep.config.grid1_scale_log2);
    out_asset.grid_header.pos_encoding_dims = static_cast<uint8_t>(prep.config.pos_encoding_dims);
    out_asset.grid_header.num_mips = static_cast<uint16_t>(prep.num_mips);
    out_asset.grid_header.flags = prep.grid_flags;

    // Pack latent grids (G0 and G1 for each mip, 16-byte aligned)
    const uint32_t latent_elem_bytes = (prep.config.latent_format == LatentFormat::Float16) ? 2u : 1u;
    out_asset.mip_grids.resize(prep.num_mips);
    out_asset.latent_data.clear();

    auto packLatentSlice = [&](uint32_t float_offset, uint32_t count, uint32_t& out_byte_off, uint32_t& out_byte_sz) {
        const uint32_t aligned_off = alignUp(static_cast<uint32_t>(out_asset.latent_data.size()), kSectionAlign);
        out_asset.latent_data.resize(aligned_off, 0);
        out_byte_off = aligned_off;
        out_byte_sz = count * latent_elem_bytes;
        out_asset.latent_data.resize(aligned_off + out_byte_sz, 0);

        uint8_t* dst = out_asset.latent_data.data() + out_byte_off;
        for (uint32_t i = 0; i < count; ++i) {
            const float val = std::clamp(trained.latent_params[float_offset + i], -1.0f, 1.0f);
            if (prep.config.latent_format == LatentFormat::Float16) {
                const uint16_t h = floatToHalf(val);
                std::memcpy(dst + i * 2u, &h, sizeof(uint16_t));
            } else {
                const int8_t q = cynnl::quantizeToInt8(val * 127.0f);
                dst[i] = static_cast<uint8_t>(q);
            }
        }
    };

    for (uint32_t m = 0; m < prep.num_mips; ++m) {
        const auto& tm = prep.mips[m];
        auto& mg = out_asset.mip_grids[m];
        mg.g0_width = tm.g0_width;
        mg.g0_height = tm.g0_height;
        mg.g1_width = tm.g1_width;
        mg.g1_height = tm.g1_height;
        packLatentSlice(tm.g0_float_offset, tm.g0_width * tm.g0_height * prep.config.grid0_channels,
                        mg.g0_byte_offset, mg.g0_byte_size);
        packLatentSlice(tm.g1_float_offset, tm.g1_width * tm.g1_height * prep.config.grid1_channels,
                        mg.g1_byte_offset, mg.g1_byte_size);
    }

    // Pack MLP weights & metadata
    CntcMlpHeader mlp_hdr{};
    mlp_hdr.mlp_id = prep.config.mlp_id;
    mlp_hdr.profile = static_cast<uint8_t>(prep.config.profile);
    mlp_hdr.weight_format = static_cast<uint8_t>(prep.config.weight_format);
    mlp_hdr.activation = static_cast<uint8_t>(prep.config.activation);
    mlp_hdr.num_layers = static_cast<uint8_t>(prep.num_layers);
    for (uint32_t i = 0; i <= prep.num_layers && i < 5; ++i) {
        mlp_hdr.layer_dims[i] = static_cast<uint16_t>(prep.layer_dims[i]);
    }
    const auto layout = computeMlpPayloadLayout(mlp_hdr);
    mlp_hdr.data_offset = 0;
    mlp_hdr.data_size = layout.total_size;
    out_asset.mlp_headers = {mlp_hdr};
    out_asset.mlp_payload.assign(layout.total_size, 0);

    // CntcLayerMeta::input_act_scale is informative only: every decoder (CPU Int8Dp4aEmulated,
    // cynnlMlpEvalDp4a) uses CyNNL's dynamic per-sample activation scale (<cynnl/core/qat.hpp>).
    std::array<CntcLayerMeta, kMaxLayers> metas = layout.layers;
    std::memcpy(out_asset.mlp_payload.data(), metas.data(), sizeof(metas));

    for (uint32_t l = 0; l < prep.num_layers; ++l) {
        const auto& ld = prep.layers[l];
        const auto& lm = metas[l];
        uint8_t* w_dst = out_asset.mlp_payload.data() + lm.weights_offset;
        float* s_dst = reinterpret_cast<float*>(out_asset.mlp_payload.data() + lm.scales_offset);
        float* b_dst = reinterpret_cast<float*>(out_asset.mlp_payload.data() + lm.biases_offset);

        for (uint32_t o = 0; o < ld.out_dim; ++o) {
            b_dst[o] = trained.mlp_params[ld.b_offset + o];

            if (prep.config.weight_format == WeightFormat::Float16) {
                s_dst[o] = 1.0f;
                for (uint32_t k = 0; k < ld.in_dim; ++k) {
                    const uint16_t hw = floatToHalf(trained.mlp_params[ld.w_offset + o * ld.in_dim + k]);
                    std::memcpy(w_dst + (o * ld.in_dim + k) * 2u, &hw, sizeof(uint16_t));
                }
            } else {
                float max_abs = 0.0f;
                for (uint32_t k = 0; k < ld.in_dim; ++k) {
                    max_abs = std::max(max_abs, std::fabs(trained.mlp_params[ld.w_offset + o * ld.in_dim + k]));
                }
                // CyNNL reference per-row INT8 scheme (identical to the QAT forward pass)
                const float scale = cynnl::int8SymmetricScale(max_abs);
                const float inv_scale = 1.0f / scale;
                s_dst[o] = scale;
                for (uint32_t k = 0; k < ld.in_dim; ++k) {
                    const float w = trained.mlp_params[ld.w_offset + o * ld.in_dim + k];
                    w_dst[o * ld.in_dim + k] = static_cast<uint8_t>(cynnl::quantizeToInt8(w * inv_scale));
                }
            }
        }
    }
}

namespace {

bool fail(std::string& err, std::string msg) {
    err = std::move(msg);
    return false;
}

constexpr uint64_t kMaxFlatFloats = UINT32_MAX; // trainer offsets are uint32

} // namespace

bool validateEncodeConfig(const EncodeConfig& cfg, std::string& err) {
    if (static_cast<uint8_t>(cfg.backend) > static_cast<uint8_t>(EncodeBackend::Cpu) ||
        static_cast<uint8_t>(cfg.preset) > static_cast<uint8_t>(QualityPreset::Compact) ||
        static_cast<uint8_t>(cfg.profile) > static_cast<uint8_t>(MlpProfile::Custom) ||
        static_cast<uint8_t>(cfg.latent_format) > static_cast<uint8_t>(LatentFormat::Float16) ||
        static_cast<uint8_t>(cfg.weight_format) > static_cast<uint8_t>(WeightFormat::Float16) ||
        static_cast<uint8_t>(cfg.activation) > static_cast<uint8_t>(ActivationType::LeakyReLU)) {
        return fail(err, "EncodeConfig contains an unknown enum value");
    }
    for (const uint32_t ch : {cfg.grid0_channels, cfg.grid1_channels}) {
        if (ch < 4u || ch > 32u || (ch % 4u) != 0u) {
            return fail(err, "grid0_channels / grid1_channels must be multiples of 4 in [4..32]");
        }
    }
    if (cfg.grid0_scale_log2 > kMaxGridScaleLog2 || cfg.grid1_scale_log2 > kMaxGridScaleLog2) {
        return fail(err, "grid0_scale_log2 / grid1_scale_log2 must be in [0..12]");
    }
    if (cfg.pos_encoding_dims != 8u && cfg.pos_encoding_dims != 16u) {
        return fail(err, "pos_encoding_dims must be 8 or 16");
    }
    const uint32_t in_dim = cfg.grid0_channels + cfg.grid1_channels + cfg.pos_encoding_dims;
    if (in_dim > kMaxInDim || (in_dim % 16u) != 0u) {
        return fail(err, "grid0_channels + grid1_channels + pos_encoding_dims must be a multiple of 16 in [16..48]");
    }
    if (cfg.max_mips > kMaxMips) {
        return fail(err, "max_mips must be in [0..16]");
    }
    if (cfg.num_steps == 0u || cfg.batch_size == 0u || cfg.batch_size > (1u << 24)) {
        return fail(err, "num_steps must be > 0 and batch_size in [1..16777216]");
    }
    if (!std::isfinite(cfg.lr_latent) || !std::isfinite(cfg.lr_mlp) || cfg.lr_latent <= 0.0f || cfg.lr_mlp <= 0.0f) {
        return fail(err, "lr_latent and lr_mlp must be finite and > 0");
    }
    if (!(cfg.qat_start_fraction >= 0.0f && cfg.qat_start_fraction <= 1.0f)) {
        return fail(err, "qat_start_fraction must be in [0..1]");
    }
    for (const auto& t : cfg.textures) {
        if (static_cast<uint8_t>(t.color_space) > static_cast<uint8_t>(ColorSpace::HDR_Log) ||
            static_cast<uint8_t>(t.desktop_format) > static_cast<uint8_t>(DesktopFormat::BC7) ||
            static_cast<uint8_t>(t.arm_format) > static_cast<uint8_t>(ArmFormat::ASTC_6x6)) {
            return fail(err, "Texture spec '" + t.name + "' has an unknown color space or block format");
        }
        const bool desktop_clamps = t.desktop_format != DesktopFormat::None && !keepsHdr(t.desktop_format);
        const bool arm_clamps = t.arm_format != ArmFormat::None && !keepsHdr(t.arm_format);
        if (t.color_space == ColorSpace::HDR_Log && (desktop_clamps || arm_clamps)) {
            return fail(err, "Texture spec '" + t.name + "' is HDR_Log, but " +
                             std::string(desktop_clamps ? toString(t.desktop_format) : toString(t.arm_format)) +
                             " keeps values in [0, 1] only: set desktop_format to BC6H and arm_format to None");
        }
        if (!std::isfinite(t.loss_weight) || t.loss_weight < 0.0f) {
            return fail(err, "Texture spec '" + t.name + "' has an invalid loss_weight");
        }
    }
    return true;
}

bool appendMaterial(
    const EncodeConfig& cfg,
    const std::vector<FloatImage>& textures,
    uint32_t max_mips,
    PreparedTrainingData& prep,
    std::vector<CntcTextureDesc>& out_descs,
    std::string& err) {
    if (textures.empty()) {
        return fail(err, "No input textures provided");
    }
    const uint32_t w = textures[0].width;
    const uint32_t h = textures[0].height;
    if (w == 0 || h == 0 || w > kMaxTextureDim || h > kMaxTextureDim) {
        return fail(err, "Input texture dimensions must be in [1..65536]");
    }
    uint32_t total_channels = 0;
    for (const auto& img : textures) {
        if (img.width != w || img.height != h) {
            return fail(err, "All input textures in a .cntc pack must have identical dimensions");
        }
        if (img.channels == 0 || img.channels > 4) {
            return fail(err, "Each input texture must have 1..4 channels");
        }
        if (img.pixels.size() != static_cast<size_t>(w) * h * img.channels) {
            return fail(err, "Input texture pixel buffer size does not match width x height x channels");
        }
        for (const float v : img.pixels) {
            if (!std::isfinite(v)) {
                return fail(err, "Input texture contains NaN or infinite values");
            }
        }
        total_channels += img.channels;
    }
    if (total_channels == 0 || total_channels > kMaxChannels) {
        return fail(err, "Total channel count must be in [1..16]");
    }
    if (prep.num_channels != total_channels) {
        return fail(err, "Material channel count does not match the pack's channel count");
    }

    // Reserve this material's mip levels in the flat target buffer (normalized, interleaved).
    const uint32_t first_mip = static_cast<uint32_t>(prep.mips.size());
    const uint32_t n_mips = mipChainLength(w, h, max_mips);
    if (first_mip + n_mips > kMaxMips) {
        return fail(err, "Too many mip levels / cluster materials (at most 16 in total)");
    }
    uint64_t cursor = prep.target_pixels.size();
    {
        uint32_t mw = w, mh = h;
        for (uint32_t m = 0; m < n_mips; ++m) {
            TrainerMipData tm{};
            tm.width = mw;
            tm.height = mh;
            tm.target_float_offset = static_cast<uint32_t>(cursor);
            cursor += static_cast<uint64_t>(mw) * mh * total_channels;
            if (cursor > kMaxFlatFloats) {
                return fail(err, "Texture too large: training targets exceed 2^32 floats");
            }
            prep.mips.push_back(tm);
            mw = std::max(1u, mw >> 1);
            mh = std::max(1u, mh >> 1);
        }
    }
    prep.target_pixels.resize(static_cast<size_t>(cursor));

    out_descs.clear();
    uint32_t ch_cursor = 0;
    for (size_t ti = 0; ti < textures.size(); ++ti) {
        const auto& img = textures[ti];
        InputTextureSpec spec{};
        if (ti < cfg.textures.size()) {
            spec = cfg.textures[ti];
        } else {
            spec.name = "tex" + std::to_string(ti);
            spec.channel_count = img.channels;
        }
        const bool hdr = (spec.color_space == ColorSpace::HDR_Log);

        CntcTextureDesc td{};
        std::strncpy(td.name, spec.name.c_str(), sizeof(td.name) - 1);
        td.first_channel = static_cast<uint8_t>(ch_cursor);
        td.channel_count = static_cast<uint8_t>(img.channels);
        td.color_space = static_cast<uint8_t>(spec.color_space);
        td.desktop_format = static_cast<uint8_t>(spec.desktop_format);
        td.arm_format = static_cast<uint8_t>(spec.arm_format);

        // Per-channel normalization: HDR channels are trained on log2(1 + v) mapped to [0, 1];
        // decoders return channel * scale + bias, then logToHdr() for HDR_Log textures.
        const size_t num_px = static_cast<size_t>(w) * h;
        float inv_scale[4]{1.0f, 1.0f, 1.0f, 1.0f};
        for (uint32_t lc = 0; lc < img.channels; ++lc) {
            float cmin = 0.0f, cmax = 1.0f;
            if (hdr) {
                cmin = 1e30f;
                cmax = -1e30f;
                for (size_t p = 0; p < num_px; ++p) {
                    const float lv = hdrToLog(img.pixels[p * img.channels + lc]);
                    cmin = std::min(cmin, lv);
                    cmax = std::max(cmax, lv);
                }
                if (cmax - cmin < 1e-5f) cmax = cmin + 1.0f;
            }
            td.channel_scale[lc] = cmax - cmin;
            td.channel_bias[lc] = cmin;
            inv_scale[lc] = 1.0f / td.channel_scale[lc];
            prep.channel_weights[ch_cursor + lc] = spec.loss_weight;
        }

        // Colour-space aware mip chain of this texture alone (linear HDR is box-filtered before the
        // log mapping), written straight into the combined normalized targets.
        FloatImage level{};
        const FloatImage* cur = &img;
        for (uint32_t m = 0; m < n_mips; ++m) {
            if (m > 0) {
                level = downsampleMip(*cur, spec.color_space);
                cur = &level;
            }
            const auto& tm = prep.mips[first_mip + m];
            float* dst = prep.target_pixels.data() + tm.target_float_offset;
            const size_t px = static_cast<size_t>(tm.width) * tm.height;
            for (size_t p = 0; p < px; ++p) {
                for (uint32_t lc = 0; lc < img.channels; ++lc) {
                    float v = cur->pixels[p * img.channels + lc];
                    if (hdr) v = hdrToLog(v);
                    dst[p * total_channels + ch_cursor + lc] = (v - td.channel_bias[lc]) * inv_scale[lc];
                }
            }
        }
        out_descs.push_back(td);
        ch_cursor += img.channels;
    }
    return true;
}

bool finalizePreparedData(PreparedTrainingData& prep, std::string& err) {
    const auto& cfg = prep.config;
    prep.num_mips = static_cast<uint32_t>(prep.mips.size());
    prep.grid_flags = kGridFlagUnclampedNext | (cfg.wrap_x ? kGridFlagWrapX : 0u) | (cfg.wrap_y ? kGridFlagWrapY : 0u);
    uint64_t latent_cursor = 0;
    for (auto& tm : prep.mips) {
        const uint32_t s0 = cfg.grid0_scale_log2;
        const uint32_t s1 = cfg.grid1_scale_log2;
        tm.g0_width = std::max(2u, static_cast<uint32_t>((static_cast<uint64_t>(tm.width) + (1ull << s0) - 1u) >> s0));
        tm.g0_height = std::max(2u, static_cast<uint32_t>((static_cast<uint64_t>(tm.height) + (1ull << s0) - 1u) >> s0));
        tm.g1_width = std::max(2u, static_cast<uint32_t>((static_cast<uint64_t>(tm.width) + (1ull << s1) - 1u) >> s1));
        tm.g1_height = std::max(2u, static_cast<uint32_t>((static_cast<uint64_t>(tm.height) + (1ull << s1) - 1u) >> s1));
        const uint64_t g0 = static_cast<uint64_t>(tm.g0_width) * tm.g0_height * cfg.grid0_channels;
        const uint64_t g1 = static_cast<uint64_t>(tm.g1_width) * tm.g1_height * cfg.grid1_channels;
        tm.g0_float_offset = static_cast<uint32_t>(latent_cursor);
        latent_cursor += g0;
        tm.g1_float_offset = static_cast<uint32_t>(std::min<uint64_t>(latent_cursor, kMaxFlatFloats));
        latent_cursor += g1;
        // Packed grids store their byte size in uint32 (2 bytes per FP16 latent).
        if (latent_cursor > kMaxFlatFloats / 2u) {
            return fail(err, "Latent grids too large: lower the grid resolution (increase grid*_scale_log2)");
        }
    }
    prep.total_latent_floats = static_cast<uint32_t>(latent_cursor);

    // MLP layer dimensions (all multiples of 16 for DP4a & CoopMat)
    const uint32_t in_dim = cfg.grid0_channels + cfg.grid1_channels + cfg.pos_encoding_dims;
    switch (cfg.profile) {
        case MlpProfile::Tiny32:     prep.num_layers = 3; prep.layer_dims = {in_dim, 32, 32, 16, 0}; break;
        case MlpProfile::Standard48: prep.num_layers = 3; prep.layer_dims = {in_dim, 48, 48, 16, 0}; break;
        case MlpProfile::Deep64:     prep.num_layers = 4; prep.layer_dims = {in_dim, 64, 64, 64, 16}; break;
        case MlpProfile::Standard64:
        case MlpProfile::Custom:
        default:                     prep.num_layers = 3; prep.layer_dims = {in_dim, 64, 64, 16, 0}; break;
    }
    uint32_t mlp_cursor = 0;
    prep.layers.assign(prep.num_layers, {});
    for (uint32_t l = 0; l < prep.num_layers; ++l) {
        auto& ld = prep.layers[l];
        ld.in_dim = prep.layer_dims[l];
        ld.out_dim = prep.layer_dims[l + 1];
        ld.w_offset = mlp_cursor;
        mlp_cursor += ld.out_dim * ld.in_dim;
        ld.b_offset = mlp_cursor;
        mlp_cursor += ld.out_dim;
    }
    prep.total_mlp_floats = mlp_cursor;
    return true;
}

void appendBc7HintsCpu(
    const PreparedTrainingData& prep,
    const std::vector<CntcTextureDesc>& descs,
    uint32_t mip_begin,
    uint32_t mip_end,
    Bc7HintsTable& table) {
    for (size_t ti = 0; ti < descs.size(); ++ti) {
        const auto& td = descs[ti];
        if (static_cast<DesktopFormat>(td.desktop_format) != DesktopFormat::BC7) continue;
        for (uint32_t m = mip_begin; m < mip_end; ++m) {
            const auto& mi = prep.mips[m];
            const auto hints = computeBc7HintsCpu(
                prep.target_pixels.data() + mi.target_float_offset,
                mi.width, mi.height, prep.num_channels, td.first_channel, td.channel_count);
            const uint32_t off = alignUp(static_cast<uint32_t>(table.payload.size()), kSectionAlign);
            table.payload.resize(off + hints.size(), 0u);
            std::memcpy(table.payload.data() + off, hints.data(), hints.size());
            table.entries.push_back({static_cast<uint16_t>(ti), static_cast<uint16_t>(m - mip_begin),
                                     (mi.width + 3u) / 4u, (mi.height + 3u) / 4u, off});
        }
    }
}

TrainedParams trainPrepared(const PreparedTrainingData& prep) {
    if (prep.config.backend == EncodeBackend::Gpu) {
#if CYNTC_HAS_VULKAN
        return trainOnGpuVulkan(prep);
#else
        TrainedParams t{};
        t.error = "Vulkan GPU backend not compiled in";
        return t;
#endif
    }
    return trainOnCpu(prep);
}

bool chooseBackend(EncodeConfig& cfg, std::string& err) {
    if (cfg.backend == EncodeBackend::Auto) {
        cfg.backend = isGpuEncoderAvailable(nullptr) ? EncodeBackend::Gpu : EncodeBackend::Cpu;
    } else if (cfg.backend == EncodeBackend::Gpu && !isGpuEncoderAvailable(nullptr)) {
        return fail(err, "GPU backend requested, but no Vulkan 1.3 compute device is available");
    }
    return true;
}

void fillSizeReport(EncodeReport& r, const CntcAsset& asset, size_t bytes) {
    r.cntc_size_bytes = bytes;
    r.effective_bpp = (static_cast<double>(bytes) * 8.0) / (static_cast<double>(asset.header.width) * asset.header.height);
    r.equivalent_desktop_bpp = asset.equivalentDesktopBpp();
    r.equivalent_arm_bpp = asset.equivalentArmBpp();
    r.ratio_vs_desktop = (r.effective_bpp > 0.0) ? (r.equivalent_desktop_bpp / r.effective_bpp) : 0.0;
    r.ratio_vs_arm = (r.effective_bpp > 0.0) ? (r.equivalent_arm_bpp / r.effective_bpp) : 0.0;
}

void fillQualityReport(EncodeReport& r, const CntcAsset& asset, const float* normalized_reference) {
    // Normalized (training-domain) comparison: decoders skip the per-channel denormalization.
    const auto dec_fp32 = decodeMipCpu(asset, 0, CpuDecodePrecision::Float32, false);
    const auto dec_dp4a = decodeMipCpu(asset, 0, CpuDecodePrecision::Int8Dp4a, false);
    const uint32_t w = asset.header.width, h = asset.header.height, c = asset.header.num_channels;
    r.mip0_metrics_fp32 = computeQualityMetrics(normalized_reference, dec_fp32.data(), w, h, c, 1.0);
    r.mip0_metrics_dp4a = computeQualityMetrics(normalized_reference, dec_dp4a.data(), w, h, c, 1.0);
}

} // namespace detail

bool isGpuEncoderAvailable(std::string* out_device_name) {
#if CYNTC_HAS_VULKAN
    return detail::probeGpuVulkanDevice(out_device_name);
#else
    if (out_device_name) *out_device_name = "Vulkan disabled at build time";
    return false;
#endif
}

namespace {

EncodeReport encodeTexturesImpl(
    const EncodeConfig& raw_config,
    const std::vector<FloatImage>& input_textures,
    CntcAsset& out_asset,
    std::vector<uint8_t>& serialized) {
    EncodeReport report{};
    const auto t_start = std::chrono::steady_clock::now();

    if (input_textures.empty()) {
        report.error = "No input textures provided";
        return report;
    }
    uint32_t total_channels = 0;
    for (const auto& img : input_textures) total_channels += img.channels;
    if (total_channels == 0 || total_channels > kMaxChannels) {
        report.error = "Total channel count must be in [1..16]";
        return report;
    }

    EncodeConfig cfg = raw_config;
    resolveEncodeConfigDefaults(cfg, total_channels);
    if (!detail::validateEncodeConfig(cfg, report.error) || !detail::chooseBackend(cfg, report.error)) {
        return report;
    }

    try {
        detail::PreparedTrainingData prep{};
        prep.config = cfg;
        prep.width = input_textures[0].width;
        prep.height = input_textures[0].height;
        prep.num_channels = total_channels;
        prep.channel_weights.assign(total_channels, 1.0f);
        const uint32_t req_mips = cfg.generate_mipmaps ? cfg.max_mips : 1u;
        if (!detail::appendMaterial(cfg, input_textures, req_mips, prep, prep.texture_descs, report.error) ||
            !detail::finalizePreparedData(prep, report.error)) {
            return report;
        }

        detail::TrainedParams trained = detail::trainPrepared(prep);
        if (!trained.ok) {
            report.error = trained.error;
            return report;
        }
        detail::packTrainedAsset(prep, trained, out_asset);
        trained.latent_params = {};
        trained.mlp_params = {};

        // Optional BCH7 build-time acceleration chunk (GPU when training ran there, else CPU).
        if (cfg.generate_bc7_hints) {
            Bc7HintsTable hints_table{};
            bool gpu_hints_ok = false;
#if CYNTC_HAS_VULKAN
            if (cfg.backend == EncodeBackend::Gpu) {
                gpu_hints_ok = detail::computeBc7HintsGpuVulkan(prep, hints_table);
            }
#endif
            if (!gpu_hints_ok) {
                hints_table = {}; // drop whatever a failed GPU attempt left behind
                detail::appendBc7HintsCpu(prep, prep.texture_descs, 0, prep.num_mips, hints_table);
            }
            if (!hints_table.entries.empty()) {
                attachBc7HintsChunk(out_asset, hints_table);
            }
        }

        if (auto sres = serializeAsset(out_asset, serialized); !sres) {
            report.error = sres.error;
            return report;
        }

        report.ok = true;
        report.backend_used = cfg.backend;
        report.device_name = trained.device_name;
        report.width = prep.width;
        report.height = prep.height;
        report.num_channels = total_channels;
        report.num_mips = prep.num_mips;
        report.steps_executed = cfg.num_steps;
        report.final_loss = trained.final_loss;
        detail::fillSizeReport(report, out_asset, serialized.size());
        detail::fillQualityReport(report, out_asset, prep.target_pixels.data());
    } catch (const std::bad_alloc&) {
        report = {};
        report.error = "Out of memory while encoding";
        return report;
    }
    const auto t_end = std::chrono::steady_clock::now();
    report.encode_time_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    return report;
}

} // namespace

EncodeReport encodeTextures(
    const EncodeConfig& config,
    const std::vector<FloatImage>& input_textures,
    CntcAsset& out_asset) {
    std::vector<uint8_t> serialized;
    return encodeTexturesImpl(config, input_textures, out_asset, serialized);
}

EncodeReport encodeFromFiles(
    const EncodeConfig& config,
    CntcAsset& out_asset,
    const std::filesystem::path& output_cntc_path) {
    EncodeReport report{};
    if (config.textures.empty()) {
        report.error = "EncodeConfig.textures is empty";
        return report;
    }

    std::vector<FloatImage> images;
    images.reserve(config.textures.size());
    for (const auto& spec : config.textures) {
        FloatImage img{};
        std::string err;
        if (!loadImageFile(spec.file_path, spec.channel_count, spec.swizzle, img, err)) {
            report.error = err;
            return report;
        }
        images.push_back(std::move(img));
    }

    std::vector<uint8_t> serialized;
    report = encodeTexturesImpl(config, images, out_asset, serialized);
    if (report.ok && !output_cntc_path.empty()) {
        if (auto io = writeFileBytes(output_cntc_path, serialized.data(), serialized.size()); !io) {
            report.ok = false;
            report.error = io.error;
        }
    }
    return report;
}

std::string EncodeReport::toJsonString() const {
    nlohmann::json j;
    j["ok"] = ok;
    if (!error.empty()) j["error"] = error;
    j["backend"] = std::string(toString(backend_used));
    j["device"] = device_name;
    j["width"] = width;
    j["height"] = height;
    j["channels"] = num_channels;
    j["mips"] = num_mips;
    j["steps"] = steps_executed;
    j["encode_time_ms"] = encode_time_ms;
    j["cntc_bytes"] = cntc_size_bytes;
    j["effective_bpp"] = effective_bpp;
    j["equivalent_desktop_bpp"] = equivalent_desktop_bpp;
    j["equivalent_arm_bpp"] = equivalent_arm_bpp;
    j["ratio_vs_desktop"] = ratio_vs_desktop;
    j["ratio_vs_arm"] = ratio_vs_arm;
    j["psnr_fp32_db"] = mip0_metrics_fp32.psnr_db;
    j["ssim_fp32"] = mip0_metrics_fp32.ssim;
    j["psnr_dp4a_db"] = mip0_metrics_dp4a.psnr_db;
    j["ssim_dp4a"] = mip0_metrics_dp4a.ssim;
    return j.dump(2);
}

std::string EncodeReport::toHumanSummary() const {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2);
    oss << "=== CyNTC Encode Report ===\n"
        << "  Backend          : " << toString(backend_used) << " (" << device_name << ")\n"
        << "  Dimensions       : " << width << "x" << height << " x " << num_channels << " ch (" << num_mips << " mips)\n"
        << "  Steps / Time     : " << steps_executed << " steps in " << encode_time_ms << " ms\n"
        << "  Size / bpp       : " << cntc_size_bytes << " bytes (" << effective_bpp << " bpp)\n"
        << "  Ratio vs Desktop : " << ratio_vs_desktop << "x (vs " << equivalent_desktop_bpp << " bpp)\n"
        << "  Ratio vs ARM     : " << ratio_vs_arm << "x (vs " << equivalent_arm_bpp << " bpp)\n"
        << "  PSNR / SSIM FP32 : " << mip0_metrics_fp32.psnr_db << " dB / " << std::setprecision(4) << mip0_metrics_fp32.ssim << "\n"
        << "  PSNR / SSIM DP4a : " << std::setprecision(2) << mip0_metrics_dp4a.psnr_db << " dB / " << std::setprecision(4) << mip0_metrics_dp4a.ssim << "\n";
    return oss.str();
}

} // namespace cyntc
