#include <cyntc/encode/config.hpp>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <fstream>

namespace cyntc {

namespace {

ColorSpace parseColorSpace(const std::string& s) {
    if (s == "sRGB" || s == "srgb") return ColorSpace::SRGB;
    if (s == "NormalXY" || s == "normalxy" || s == "normal") return ColorSpace::NormalXY;
    if (s == "HDR_Log" || s == "hdr_log" || s == "hdr") return ColorSpace::HDR_Log;
    return ColorSpace::Linear;
}

DesktopFormat parseDesktopFormat(const std::string& s) {
    if (s == "BC1" || s == "bc1") return DesktopFormat::BC1;
    if (s == "BC3" || s == "bc3") return DesktopFormat::BC3;
    if (s == "BC4" || s == "bc4") return DesktopFormat::BC4;
    if (s == "BC5" || s == "bc5") return DesktopFormat::BC5;
    if (s == "BC6H" || s == "bc6h") return DesktopFormat::BC6H;
    if (s == "BC7" || s == "bc7") return DesktopFormat::BC7;
    return DesktopFormat::None;
}

ArmFormat parseArmFormat(const std::string& s) {
    if (s == "ASTC_4x4" || s == "astc_4x4") return ArmFormat::ASTC_4x4;
    if (s == "ASTC_6x6" || s == "astc_6x6") return ArmFormat::ASTC_6x6;
    return ArmFormat::None;
}

MlpProfile parseProfile(const std::string& s) {
    if (s == "Tiny32" || s == "tiny32" || s == "tiny") return MlpProfile::Tiny32;
    if (s == "Standard48" || s == "standard48") return MlpProfile::Standard48;
    if (s == "Standard64" || s == "standard64" || s == "standard") return MlpProfile::Standard64;
    if (s == "Deep64" || s == "deep64" || s == "deep") return MlpProfile::Deep64;
    return MlpProfile::Tiny32;
}

QualityPreset parsePreset(const std::string& s) {
    if (s == "fast") return QualityPreset::Fast;
    if (s == "high") return QualityPreset::High;
    if (s == "compact" || s == "game_balanced" || s == "gamebalanced") return QualityPreset::Compact;
    return QualityPreset::Balanced;
}

EncodeBackend parseBackend(const std::string& s) {
    if (s == "gpu") return EncodeBackend::Gpu;
    if (s == "cpu") return EncodeBackend::Cpu;
    return EncodeBackend::Auto;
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
        out_error = "Failed to open config JSON: " + path.string();
        return false;
    }
    try {
        nlohmann::json j;
        ifs >> j;
        if (j.contains("backend")) out_cfg.backend = parseBackend(j["backend"].get<std::string>());
        if (j.contains("preset")) out_cfg.preset = parsePreset(j["preset"].get<std::string>());
        if (j.contains("profile")) out_cfg.profile = parseProfile(j["profile"].get<std::string>());
        if (j.contains("latent_format")) {
            const auto s = j["latent_format"].get<std::string>();
            out_cfg.latent_format = (s == "FP16" || s == "fp16") ? LatentFormat::Float16 : LatentFormat::Int8Snorm;
        }
        if (j.contains("weight_format")) {
            const auto s = j["weight_format"].get<std::string>();
            out_cfg.weight_format = (s == "FP16" || s == "fp16") ? WeightFormat::Float16 : WeightFormat::Int8PerRow;
        }
        if (j.contains("grid0_channels")) out_cfg.grid0_channels = j["grid0_channels"].get<uint32_t>();
        if (j.contains("grid1_channels")) out_cfg.grid1_channels = j["grid1_channels"].get<uint32_t>();
        if (j.contains("grid0_scale_log2")) out_cfg.grid0_scale_log2 = j["grid0_scale_log2"].get<uint32_t>();
        if (j.contains("grid1_scale_log2")) out_cfg.grid1_scale_log2 = j["grid1_scale_log2"].get<uint32_t>();
        if (j.contains("pos_encoding_dims")) out_cfg.pos_encoding_dims = j["pos_encoding_dims"].get<uint32_t>();
        if (j.contains("mlp_id")) out_cfg.mlp_id = j["mlp_id"].get<uint32_t>();
        if (j.contains("max_mips")) out_cfg.max_mips = j["max_mips"].get<uint32_t>();
        if (j.contains("generate_bc7_hints")) out_cfg.generate_bc7_hints = j["generate_bc7_hints"].get<bool>();
        if (j.contains("compress_chunks")) out_cfg.compress_chunks = j["compress_chunks"].get<bool>();
        if (j.contains("num_steps")) out_cfg.num_steps = j["num_steps"].get<uint32_t>();
        if (j.contains("batch_size")) out_cfg.batch_size = j["batch_size"].get<uint32_t>();
        if (j.contains("lr_latent")) out_cfg.lr_latent = j["lr_latent"].get<float>();
        if (j.contains("lr_mlp")) out_cfg.lr_mlp = j["lr_mlp"].get<float>();
        if (j.contains("seed")) out_cfg.seed = j["seed"].get<uint32_t>();

        if (j.contains("textures") && j["textures"].is_array()) {
            out_cfg.textures.clear();
            for (const auto& tj : j["textures"]) {
                InputTextureSpec spec{};
                if (tj.contains("name")) spec.name = tj["name"].get<std::string>();
                if (tj.contains("path")) spec.file_path = tj["path"].get<std::string>();
                if (tj.contains("channels")) spec.channel_count = tj["channels"].get<uint32_t>();
                if (tj.contains("color_space")) spec.color_space = parseColorSpace(tj["color_space"].get<std::string>());
                if (tj.contains("desktop_format")) spec.desktop_format = parseDesktopFormat(tj["desktop_format"].get<std::string>());
                if (tj.contains("arm_format")) spec.arm_format = parseArmFormat(tj["arm_format"].get<std::string>());
                if (tj.contains("loss_weight")) spec.loss_weight = tj["loss_weight"].get<float>();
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
