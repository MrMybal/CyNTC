#include <cyntc/encode/config.hpp>

#include <cyntc/core/container.hpp>
#include <cyntc/encode/image_io.hpp>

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
#include <fstream>
#include <stdexcept>

namespace cyntc {

std::optional<ColorSpace> parseColorSpace(std::string_view s) {
    if (s == "Linear" || s == "linear") return ColorSpace::Linear;
    if (s == "sRGB" || s == "srgb" || s == "SRGB") return ColorSpace::SRGB;
    if (s == "NormalXY" || s == "normalxy" || s == "normal") return ColorSpace::NormalXY;
    if (s == "HDR_Log" || s == "hdr_log" || s == "hdr") return ColorSpace::HDR_Log;
    return std::nullopt;
}

std::optional<DesktopFormat> parseDesktopFormat(std::string_view s) {
    if (s == "None" || s == "none") return DesktopFormat::None;
    if (s == "BC1" || s == "bc1") return DesktopFormat::BC1;
    if (s == "BC3" || s == "bc3") return DesktopFormat::BC3;
    if (s == "BC4" || s == "bc4") return DesktopFormat::BC4;
    if (s == "BC5" || s == "bc5") return DesktopFormat::BC5;
    if (s == "BC6H" || s == "bc6h") return DesktopFormat::BC6H;
    if (s == "BC7" || s == "bc7") return DesktopFormat::BC7;
    return std::nullopt;
}

std::optional<ArmFormat> parseArmFormat(std::string_view s) {
    if (s == "None" || s == "none") return ArmFormat::None;
    if (s == "ASTC_4x4" || s == "astc_4x4") return ArmFormat::ASTC_4x4;
    if (s == "ASTC_6x6" || s == "astc_6x6") return ArmFormat::ASTC_6x6;
    return std::nullopt;
}

std::optional<MlpProfile> parseMlpProfile(std::string_view s) {
    if (s == "Tiny32" || s == "tiny32" || s == "tiny") return MlpProfile::Tiny32;
    if (s == "Standard48" || s == "standard48") return MlpProfile::Standard48;
    if (s == "Standard64" || s == "standard64" || s == "standard") return MlpProfile::Standard64;
    if (s == "Deep64" || s == "deep64" || s == "deep") return MlpProfile::Deep64;
    return std::nullopt;
}

std::optional<QualityPreset> parseQualityPreset(std::string_view s) {
    if (s == "fast") return QualityPreset::Fast;
    if (s == "balanced") return QualityPreset::Balanced;
    if (s == "high") return QualityPreset::High;
    if (s == "compact" || s == "game_balanced" || s == "gamebalanced") return QualityPreset::Compact;
    return std::nullopt;
}

std::optional<EncodeBackend> parseEncodeBackend(std::string_view s) {
    if (s == "auto") return EncodeBackend::Auto;
    if (s == "gpu") return EncodeBackend::Gpu;
    if (s == "cpu") return EncodeBackend::Cpu;
    return std::nullopt;
}

std::optional<LatentFormat> parseLatentFormat(std::string_view s) {
    if (s == "INT8" || s == "int8") return LatentFormat::Int8Snorm;
    if (s == "FP16" || s == "fp16") return LatentFormat::Float16;
    return std::nullopt;
}

std::optional<WeightFormat> parseWeightFormat(std::string_view s) {
    if (s == "INT8" || s == "int8") return WeightFormat::Int8PerRow;
    if (s == "FP16" || s == "fp16") return WeightFormat::Float16;
    return std::nullopt;
}

std::optional<ActivationType> parseActivation(std::string_view s) {
    if (s == "hardswish" || s == "HardSwish") return ActivationType::HardSwish;
    if (s == "leakyrelu" || s == "LeakyReLU") return ActivationType::LeakyReLU;
    return std::nullopt;
}

namespace {

// Unknown enum strings and negative/fractional numbers are errors, never silent defaults.
template <typename T>
T requireEnum(const nlohmann::json& j, const char* key, std::optional<T> (*parse)(std::string_view)) {
    const auto s = j.at(key).get<std::string>();
    const auto v = parse(s);
    if (!v) throw std::invalid_argument(std::string("unknown value '") + s + "' for \"" + key + "\"");
    return *v;
}

uint32_t requireUint(const nlohmann::json& j, const char* key) {
    const auto& v = j.at(key);
    if (!v.is_number_unsigned() || v.get<uint64_t>() > UINT32_MAX) {
        throw std::invalid_argument(std::string("\"") + key + "\" must be an unsigned 32-bit integer");
    }
    return v.get<uint32_t>();
}

float requireFloat(const nlohmann::json& j, const char* key) {
    const auto& v = j.at(key);
    if (!v.is_number()) throw std::invalid_argument(std::string("\"") + key + "\" must be a number");
    return v.get<float>();
}

} // namespace

void resolveEncodeConfigDefaults(EncodeConfig& cfg, uint32_t total_channels) {
    if (total_channels > 4 && cfg.profile == MlpProfile::Tiny32) {
        cfg.profile = MlpProfile::Standard64;
    }
    if (cfg.preset == QualityPreset::Compact) {
        cfg.compress_chunks = true;
        // Apply calibrated Compact/GameBalanced latent grid layout if user kept defaults:
        //  - 1..4 ch (single texture): ~1.06 bpp raw (~7.5x vs BC7/ASTC 4x4, ~8-10x compressed on disk)
        //  - 5..16 ch (3-map PBR pack): ~2.38 bpp raw (~8.4x vs BC7+BC5+BC1, ~10x vs 3x ASTC 4x4)
        const bool is_default_grid =
            (cfg.grid0_channels == 8u && cfg.grid1_channels == 8u &&
             cfg.grid0_scale_log2 == 2u && cfg.grid1_scale_log2 == 4u);
        if (is_default_grid) {
            if (total_channels <= 4u) {
                cfg.grid0_scale_log2 = 3u; // 1/8 res
                cfg.grid0_channels = 8u;
                cfg.grid1_scale_log2 = 5u; // 1/32 res
                cfg.grid1_channels = 8u;
            } else {
                cfg.grid0_scale_log2 = 2u; // 1/4 res
                cfg.grid0_channels = 4u;
                cfg.grid1_scale_log2 = 4u; // 1/16 res
                cfg.grid1_channels = 12u;
            }
            cfg.pos_encoding_dims = 16u;
        }
    }
    if (cfg.num_steps == 0) {
        switch (cfg.preset) {
            case QualityPreset::Fast:     cfg.num_steps = 400; break;
            case QualityPreset::Balanced: cfg.num_steps = 1200; break;
            case QualityPreset::Compact:  cfg.num_steps = 1600; break;
            case QualityPreset::High:     cfg.num_steps = 2500; break;
        }
    }
    if (cfg.batch_size == 0) {
        if (cfg.backend == EncodeBackend::Cpu) {
            cfg.batch_size = (cfg.preset == QualityPreset::Fast) ? 2048u : 4096u;
        } else {
            cfg.batch_size = (cfg.preset == QualityPreset::Fast) ? 8192u : 16384u;
        }
    }
    // Ensure grid channels are multiples of 4 and total input dim is a multiple of 16
    cfg.grid0_channels = std::max(4u, (cfg.grid0_channels + 3u) & ~3u);
    cfg.grid1_channels = std::max(4u, (cfg.grid1_channels + 3u) & ~3u);
    cfg.pos_encoding_dims = (cfg.pos_encoding_dims <= 8u) ? 8u : 16u;

    uint32_t total_in = cfg.grid0_channels + cfg.grid1_channels + cfg.pos_encoding_dims;
    while ((total_in % 16u) != 0u && cfg.grid1_channels < 16u) {
        cfg.grid1_channels += 4u;
        total_in = cfg.grid0_channels + cfg.grid1_channels + cfg.pos_encoding_dims;
    }
}

bool loadEncodeConfigJson(const std::filesystem::path& path, EncodeConfig& out_cfg, std::string& out_error) {
    std::ifstream ifs(path);
    if (!ifs) {
        out_error = "Failed to open config JSON: " + pathToUtf8(path);
        return false;
    }
    try {
        nlohmann::json j;
        ifs >> j;
        if (j.contains("backend")) out_cfg.backend = requireEnum(j, "backend", parseEncodeBackend);
        if (j.contains("preset")) out_cfg.preset = requireEnum(j, "preset", parseQualityPreset);
        if (j.contains("profile")) out_cfg.profile = requireEnum(j, "profile", parseMlpProfile);
        if (j.contains("latent_format")) out_cfg.latent_format = requireEnum(j, "latent_format", parseLatentFormat);
        if (j.contains("weight_format")) out_cfg.weight_format = requireEnum(j, "weight_format", parseWeightFormat);
        if (j.contains("activation")) out_cfg.activation = requireEnum(j, "activation", parseActivation);
        if (j.contains("grid0_channels")) out_cfg.grid0_channels = requireUint(j, "grid0_channels");
        if (j.contains("grid1_channels")) out_cfg.grid1_channels = requireUint(j, "grid1_channels");
        if (j.contains("grid0_scale_log2")) out_cfg.grid0_scale_log2 = requireUint(j, "grid0_scale_log2");
        if (j.contains("grid1_scale_log2")) out_cfg.grid1_scale_log2 = requireUint(j, "grid1_scale_log2");
        if (j.contains("pos_encoding_dims")) out_cfg.pos_encoding_dims = requireUint(j, "pos_encoding_dims");
        if (j.contains("mlp_id")) out_cfg.mlp_id = requireUint(j, "mlp_id");
        if (j.contains("wrap_x")) out_cfg.wrap_x = j["wrap_x"].get<bool>();
        if (j.contains("wrap_y")) out_cfg.wrap_y = j["wrap_y"].get<bool>();
        if (j.contains("generate_mipmaps")) out_cfg.generate_mipmaps = j["generate_mipmaps"].get<bool>();
        if (j.contains("max_mips")) out_cfg.max_mips = requireUint(j, "max_mips");
        if (j.contains("generate_bc7_hints")) out_cfg.generate_bc7_hints = j["generate_bc7_hints"].get<bool>();
        if (j.contains("compress_chunks")) out_cfg.compress_chunks = j["compress_chunks"].get<bool>();
        if (j.contains("num_steps")) out_cfg.num_steps = requireUint(j, "num_steps");
        if (j.contains("batch_size")) out_cfg.batch_size = requireUint(j, "batch_size");
        if (j.contains("lr_latent")) out_cfg.lr_latent = requireFloat(j, "lr_latent");
        if (j.contains("lr_mlp")) out_cfg.lr_mlp = requireFloat(j, "lr_mlp");
        if (j.contains("qat_start_fraction")) out_cfg.qat_start_fraction = requireFloat(j, "qat_start_fraction");
        if (j.contains("seed")) out_cfg.seed = requireUint(j, "seed");
        if (j.contains("cpu_threads")) out_cfg.cpu_threads = requireUint(j, "cpu_threads");

        if (j.contains("textures")) {
            if (!j["textures"].is_array()) throw std::invalid_argument("\"textures\" must be an array");
            out_cfg.textures.clear();
            for (const auto& tj : j["textures"]) {
                InputTextureSpec spec{};
                if (tj.contains("name")) spec.name = tj["name"].get<std::string>();
                if (tj.contains("path")) spec.file_path = pathFromUtf8(tj["path"].get<std::string>());
                if (tj.contains("swizzle")) {
                    spec.swizzle = tj["swizzle"].get<std::string>();
                    spec.channel_count = static_cast<uint32_t>(std::min<size_t>(spec.swizzle.size(), 5u));
                }
                if (tj.contains("channels")) spec.channel_count = requireUint(tj, "channels");
                if (tj.contains("color_space")) spec.color_space = requireEnum(tj, "color_space", parseColorSpace);
                if (tj.contains("desktop_format")) spec.desktop_format = requireEnum(tj, "desktop_format", parseDesktopFormat);
                if (tj.contains("arm_format")) spec.arm_format = requireEnum(tj, "arm_format", parseArmFormat);
                if (tj.contains("loss_weight")) spec.loss_weight = requireFloat(tj, "loss_weight");
                if (spec.channel_count == 0 || spec.channel_count > 4) {
                    throw std::invalid_argument("texture \"channels\" must be in [1..4]");
                }
                if (tj.contains("swizzle") && !isValidSwizzle(spec.swizzle, spec.channel_count)) {
                    throw std::invalid_argument("texture \"swizzle\" must hold one letter among r, g, b, a per channel");
                }
                out_cfg.textures.push_back(std::move(spec));
            }
        }
    } catch (const std::exception& e) {
        out_error = std::string("JSON parse error: ") + e.what();
        return false;
    }
    return true;
}

std::string toJsonString(const EncodeConfig& cfg) {
    nlohmann::json j;
    j["backend"] = std::string(toString(cfg.backend));
    j["preset"] = std::string(toString(cfg.preset));
    j["profile"] = std::string(toString(cfg.profile));
    j["latent_format"] = std::string(toString(cfg.latent_format));
    j["weight_format"] = std::string(toString(cfg.weight_format));
    j["grid0_channels"] = cfg.grid0_channels;
    j["grid1_channels"] = cfg.grid1_channels;
    j["grid0_scale_log2"] = cfg.grid0_scale_log2;
    j["grid1_scale_log2"] = cfg.grid1_scale_log2;
    j["pos_encoding_dims"] = cfg.pos_encoding_dims;
    j["mlp_id"] = cfg.mlp_id;
    j["wrap_x"] = cfg.wrap_x;
    j["wrap_y"] = cfg.wrap_y;
    j["max_mips"] = cfg.max_mips;
    j["num_steps"] = cfg.num_steps;
    j["batch_size"] = cfg.batch_size;
    return j.dump(2);
}

std::string_view toString(EncodeBackend b) noexcept {
    switch (b) {
        case EncodeBackend::Auto: return "auto";
        case EncodeBackend::Gpu:  return "gpu";
        case EncodeBackend::Cpu:  return "cpu";
    }
    return "unknown";
}

std::string_view toString(QualityPreset p) noexcept {
    switch (p) {
        case QualityPreset::Fast:     return "fast";
        case QualityPreset::Balanced: return "balanced";
        case QualityPreset::High:     return "high";
        case QualityPreset::Compact:  return "compact";
    }
    return "unknown";
}

} // namespace cyntc
