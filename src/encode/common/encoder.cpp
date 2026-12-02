#include <cyntc/encode/encoder.hpp>
#include <cyntc/core/bc7_hints.hpp>
#include <cyntc/core/decoder_cpu.hpp>
#include "trainer_internal.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iomanip>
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
                const int8_t q = static_cast<int8_t>(std::lrintf(val * 127.0f));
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

    // Calibrate layer_act_scales cleanly from actual activations over a deterministic 512-pixel grid
    // (guarantees identical optimal DP4a dynamic range for both CPU and GPU backends)
    std::array<float, kMaxLayers> calib_max{};
    calib_max.fill(0.25f);
    calib_max[0] = 1.0f;
    {
        const uint32_t sample_dim = 16u;
        float buf_a[kMaxHiddenDim]{};
        float buf_b[kMaxHiddenDim]{};
        for (uint32_t sy = 0; sy < sample_dim; ++sy) {
            const float v = (static_cast<float>(sy) + 0.5f) / static_cast<float>(sample_dim);
            for (uint32_t sx = 0; sx < sample_dim; ++sx) {
                const float u = (static_cast<float>(sx) + 0.5f) / static_cast<float>(sample_dim);
                sampleLatentGrids(out_asset, 0, u, v, buf_a);
                float* src = buf_a;
                float* dst = buf_b;
                for (uint32_t l = 0; l < prep.num_layers; ++l) {
                    const auto& ld = prep.layers[l];
                    const bool is_last = (l + 1u == prep.num_layers);
                    for (uint32_t k = 0; k < ld.in_dim; ++k) {
                        calib_max[l] = std::max(calib_max[l], std::fabs(src[k]));
                    }
                    if (!is_last) {
                        for (uint32_t o = 0; o < ld.out_dim; ++o) {
                            float acc = trained.mlp_params[ld.b_offset + o];
                            for (uint32_t k = 0; k < ld.in_dim; ++k) {
                                acc += trained.mlp_params[ld.w_offset + o * ld.in_dim + k] * src[k];
                            }
                            if (prep.config.activation == ActivationType::LeakyReLU) {
                                dst[o] = (acc >= 0.0f) ? acc : (0.1f * acc);
                            } else {
                                const float t = std::clamp(acc + 3.0f, 0.0f, 6.0f);
                                dst[o] = acc * (t * (1.0f / 6.0f));
                            }
                        }
                        std::swap(src, dst);
                    }
                }
            }
        }
    }

    std::array<CntcLayerMeta, kMaxLayers> metas = layout.layers;
    metas[0].input_act_scale = 1.0f / 127.0f;
    for (uint32_t l = 1; l < prep.num_layers; ++l) {
        const float max_v = std::min(calib_max[l] * 1.02f, 4.0f);
        metas[l].input_act_scale = std::max(max_v, 0.25f) / 127.0f;
    }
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
                const float scale = std::max(max_abs / 127.0f, 1e-6f);
                const float inv_scale = 1.0f / scale;
                s_dst[o] = scale;
                for (uint32_t k = 0; k < ld.in_dim; ++k) {
                    const float w = trained.mlp_params[ld.w_offset + o * ld.in_dim + k];
                    const int8_t q = static_cast<int8_t>(std::lrintf(std::clamp(w * inv_scale, -127.0f, 127.0f)));
                    w_dst[o * ld.in_dim + k] = static_cast<uint8_t>(q);
                }
            }
        }
    }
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

EncodeReport encodeTextures(
    const EncodeConfig& raw_config,
    const std::vector<FloatImage>& input_textures,
    CntcAsset& out_asset) {
    EncodeReport report{};
    const auto t_start = std::chrono::steady_clock::now();

    if (input_textures.empty()) {
        report.error = "No input textures provided";
        return report;
    }

    const uint32_t base_w = input_textures[0].width;
    const uint32_t base_h = input_textures[0].height;
    if (base_w == 0 || base_h == 0) {
        report.error = "Input texture has zero width or height";
        return report;
    }

    uint32_t total_channels = 0;
    for (const auto& img : input_textures) {
        if (img.width != base_w || img.height != base_h) {
            report.error = "All input textures in a .cntc pack must have identical dimensions";
            return report;
        }
        total_channels += img.channels;
    }
    if (total_channels == 0 || total_channels > kMaxChannels) {
        report.error = "Total channel count must be in [1..16]";
        return report;
    }

    EncodeConfig cfg = raw_config;
    resolveEncodeConfigDefaults(cfg, total_channels);

    // Choose backend
    EncodeBackend chosen = cfg.backend;
    std::string gpu_name;
    if (chosen == EncodeBackend::Auto) {
        chosen = isGpuEncoderAvailable(&gpu_name) ? EncodeBackend::Gpu : EncodeBackend::Cpu;
    } else if (chosen == EncodeBackend::Gpu && !isGpuEncoderAvailable(&gpu_name)) {
        report.error = "GPU backend requested, but no Vulkan 1.3 compute device is available";
        return report;
    }
    cfg.backend = chosen;

    // Build combined multi-channel base image and compute per-texture normalization ranges
    FloatImage combined_base{};
    combined_base.width = base_w;
    combined_base.height = base_h;
    combined_base.channels = total_channels;
    combined_base.pixels.resize(static_cast<size_t>(base_w) * base_h * total_channels, 0.0f);

    detail::PreparedTrainingData prep{};
    prep.config = cfg;
    prep.width = base_w;
    prep.height = base_h;
    prep.num_channels = total_channels;
    prep.channel_weights.assign(total_channels, 1.0f);

    uint32_t ch_cursor = 0;
    for (size_t ti = 0; ti < input_textures.size(); ++ti) {
        const auto& img = input_textures[ti];
        InputTextureSpec spec{};
        if (ti < cfg.textures.size()) {
            spec = cfg.textures[ti];
        } else {
            spec.name = "tex" + std::to_string(ti);
            spec.channel_count = img.channels;
        }

        CntcTextureDesc td{};
        std::strncpy(td.name, spec.name.c_str(), sizeof(td.name) - 1);
        td.first_channel = static_cast<uint8_t>(ch_cursor);
        td.channel_count = static_cast<uint8_t>(img.channels);
        td.color_space = static_cast<uint8_t>(spec.color_space);
        td.desktop_format = static_cast<uint8_t>(spec.desktop_format);
        td.arm_format = static_cast<uint8_t>(spec.arm_format);

        // Compute per-channel min/max in training domain (for HDR_Log or general ranges)
        const size_t num_px = static_cast<size_t>(base_w) * base_h;
        for (uint32_t lc = 0; lc < img.channels; ++lc) {
            float cmin = 0.0f, cmax = 1.0f;
            if (spec.color_space == ColorSpace::HDR_Log) {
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

            const float inv_scale = 1.0f / td.channel_scale[lc];
            for (size_t p = 0; p < num_px; ++p) {
                float v = img.pixels[p * img.channels + lc];
                if (spec.color_space == ColorSpace::HDR_Log) {
                    v = hdrToLog(v);
                }
                combined_base.pixels[p * total_channels + ch_cursor + lc] = (v - cmin) * inv_scale;
            }
            prep.channel_weights[ch_cursor + lc] = spec.loss_weight;
        }

        prep.texture_descs.push_back(td);
        ch_cursor += img.channels;
    }

    // Generate mip chain
    const uint32_t req_mips = cfg.generate_mipmaps ? cfg.max_mips : 1u;
    const auto mip_chain = generateMipChain(combined_base, req_mips);
    prep.num_mips = static_cast<uint32_t>(mip_chain.size());
    prep.mips.resize(prep.num_mips);

    uint32_t target_cursor = 0;
    uint32_t latent_cursor = 0;
    for (uint32_t m = 0; m < prep.num_mips; ++m) {
        const auto& mi_img = mip_chain[m];
        auto& tm = prep.mips[m];
        tm.width = mi_img.width;
        tm.height = mi_img.height;
        tm.target_float_offset = target_cursor;
        target_cursor += static_cast<uint32_t>(mi_img.pixels.size());

        tm.g0_width = std::max(2u, (mi_img.width + (1u << cfg.grid0_scale_log2) - 1u) >> cfg.grid0_scale_log2);
        tm.g0_height = std::max(2u, (mi_img.height + (1u << cfg.grid0_scale_log2) - 1u) >> cfg.grid0_scale_log2);
        tm.g0_float_offset = latent_cursor;
        latent_cursor += tm.g0_width * tm.g0_height * cfg.grid0_channels;

        tm.g1_width = std::max(2u, (mi_img.width + (1u << cfg.grid1_scale_log2) - 1u) >> cfg.grid1_scale_log2);
        tm.g1_height = std::max(2u, (mi_img.height + (1u << cfg.grid1_scale_log2) - 1u) >> cfg.grid1_scale_log2);
        tm.g1_float_offset = latent_cursor;
        latent_cursor += tm.g1_width * tm.g1_height * cfg.grid1_channels;
    }
    prep.total_latent_floats = latent_cursor;
    prep.target_pixels.reserve(target_cursor);
    for (const auto& mi_img : mip_chain) {
        prep.target_pixels.insert(prep.target_pixels.end(), mi_img.pixels.begin(), mi_img.pixels.end());
    }

    // Configure MLP layer dimensions (all multiples of 16 for DP4a & CoopMat)
    const uint32_t in_dim = cfg.grid0_channels + cfg.grid1_channels + cfg.pos_encoding_dims;
    switch (cfg.profile) {
        case MlpProfile::Tiny32:
            prep.num_layers = 3;
            prep.layer_dims = {in_dim, 32, 32, 16, 0};
            break;
        case MlpProfile::Standard48:
            prep.num_layers = 3;
            prep.layer_dims = {in_dim, 48, 48, 16, 0};
            break;
        case MlpProfile::Deep64:
            prep.num_layers = 4;
            prep.layer_dims = {in_dim, 64, 64, 64, 16};
            break;
        case MlpProfile::Standard64:
        default:
            prep.num_layers = 3;
            prep.layer_dims = {in_dim, 64, 64, 16, 0};
            break;
    }

    uint32_t mlp_cursor = 0;
    prep.layers.resize(prep.num_layers);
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

    // Dispatch to chosen backend
    detail::TrainedParams trained{};
    if (chosen == EncodeBackend::Gpu) {
#if CYNTC_HAS_VULKAN
        trained = detail::trainOnGpuVulkan(prep);
#else
        trained.error = "Vulkan GPU backend not compiled in";
#endif
    } else {
        trained = detail::trainOnCpu(prep);
    }

    if (!trained.ok) {
        report.error = trained.error;
        return report;
    }

    detail::packTrainedAsset(prep, trained, out_asset);

    // Optional BCH7 build-time acceleration chunk (computed on GPU or CPU matching selected backend)
    if (cfg.generate_bc7_hints) {
        Bc7HintsTable hints_table{};
        bool gpu_hints_ok = false;
#if CYNTC_HAS_VULKAN
        if (chosen == EncodeBackend::Gpu) {
            gpu_hints_ok = detail::computeBc7HintsGpuVulkan(prep, hints_table);
        }
#endif
        if (!gpu_hints_ok) {
            for (size_t ti = 0; ti < prep.texture_descs.size(); ++ti) {
                const auto& td = prep.texture_descs[ti];
                if (static_cast<DesktopFormat>(td.desktop_format) != DesktopFormat::BC7) continue;
                for (uint32_t m = 0; m < prep.num_mips; ++m) {
                    const auto& mi = prep.mips[m];
                    const auto h = computeBc7HintsCpu(
                        prep.target_pixels.data() + mi.target_float_offset,
                        mi.width, mi.height, prep.num_channels, td.first_channel, td.channel_count);
                    const uint32_t off = alignUp(static_cast<uint32_t>(hints_table.payload.size()), kSectionAlign);
                    hints_table.payload.resize(off + h.size(), 0u);
                    std::memcpy(hints_table.payload.data() + off, h.data(), h.size());
                    hints_table.entries.push_back({
                        static_cast<uint16_t>(ti), static_cast<uint16_t>(m),
                        (mi.width + 3u) / 4u, (mi.height + 3u) / 4u, off
                    });
                }
            }
        }
        if (!hints_table.entries.empty()) {
            attachBc7HintsChunk(out_asset, hints_table);
        }
    }

    std::vector<uint8_t> serialized;
    if (auto sres = serializeAsset(out_asset, serialized); !sres) {
        report.error = sres.error;
        return report;
    }

    const auto t_end = std::chrono::steady_clock::now();
    report.ok = true;
    report.backend_used = chosen;
    report.device_name = trained.device_name;
    report.width = base_w;
    report.height = base_h;
    report.num_channels = total_channels;
    report.num_mips = prep.num_mips;
    report.steps_executed = cfg.num_steps;
    report.encode_time_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    report.final_loss = trained.final_loss;
    report.cntc_size_bytes = serialized.size();
    report.effective_bpp = (static_cast<double>(serialized.size()) * 8.0) / (static_cast<double>(base_w) * base_h);
    report.equivalent_desktop_bpp = out_asset.equivalentDesktopBpp();
    report.equivalent_arm_bpp = out_asset.equivalentArmBpp();
    report.ratio_vs_desktop = (report.effective_bpp > 0.0) ? (report.equivalent_desktop_bpp / report.effective_bpp) : 0.0;
    report.ratio_vs_arm = (report.effective_bpp > 0.0) ? (report.equivalent_arm_bpp / report.effective_bpp) : 0.0;

    // Evaluate reconstructed mip 0 against normalized reference in both FP32 and DP4a INT8 modes
    const auto decoded_fp32 = decodeMipCpu(out_asset, 0, CpuDecodePrecision::Float32, false);
    const auto decoded_dp4a = decodeMipCpu(out_asset, 0, CpuDecodePrecision::Int8Dp4a, false);
    report.mip0_metrics_fp32 = computeQualityMetrics(
        mip_chain[0].pixels.data(), decoded_fp32.data(), base_w, base_h, total_channels, 1.0);
    report.mip0_metrics_dp4a = computeQualityMetrics(
        mip_chain[0].pixels.data(), decoded_dp4a.data(), base_w, base_h, total_channels, 1.0);

    return report;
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
        if (!loadImageFile(spec.file_path, spec.channel_count, img, err)) {
            report.error = err;
            return report;
        }
        images.push_back(std::move(img));
    }

    report = encodeTextures(config, images, out_asset);
    if (report.ok && !output_cntc_path.empty()) {
        if (auto io = saveAssetToFile(out_asset, output_cntc_path); !io) {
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
