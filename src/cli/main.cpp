#include <cyntc/encode/encoder.hpp>
#include <cyntc/core/decoder_cpu.hpp>

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

void printUsage() {
    std::cout << "CyNTC Offline Neural Texture Encoder (MIT License)\n"
              << "Usage:\n"
              << "  cyntc-encode [options]\n\n"
              << "Options:\n"
              << "  --config <path.json>        Load encoding configuration & texture list from JSON\n"
              << "  --input <file>              Add an input texture (.png/.tga/.hdr/.exr); repeatable\n"
              << "  --channels <1..4>           Channel count for the last --input (default 4)\n"
              << "  --output <file.cntc>        Output .cntc path (required)\n"
              << "  --backend <auto|gpu|cpu>    Encoding backend (default: auto)\n"
              << "  --preset <fast|balanced|compact|high> Quality preset (default: balanced)\n"
              << "  --compress                  Enable lossless MIT LZ77 chunk compression on disk\n"
              << "  --profile <tiny32|standard48|standard64|deep64> MLP profile\n"
              << "  --steps <N>                 Override training step count\n"
              << "  --batch <N>                 Override mini-batch size\n"
              << "  --mips <N>                  Max mip count (1=base only, 0=full chain)\n"
              << "  --latent-format <int8|fp16> Latent grid storage format (default: int8)\n"
              << "  --weight-format <int8|fp16> MLP weight storage format (default: int8)\n"
              << "  --bc7-hints                 Precompute optional BCH7 mode/partition hints chunk\n"
              << "  --report-json <path.json>   Write JSON metrics report\n"
              << "  --decode-preview <out.png>  Decode mip 0 (first texture) as PNG preview\n"
              << "  --help                      Show this help\n";
}

} // namespace

int main(int argc, char** argv) {
    cyntc::EncodeConfig cfg{};
    std::filesystem::path output_path;
    std::filesystem::path report_json_path;
    std::filesystem::path preview_png_path;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto needVal = [&](const char* name) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << name << "\n";
                std::exit(1);
            }
            return argv[++i];
        };

        if (arg == "--help" || arg == "-h") {
            printUsage();
            return 0;
        } else if (arg == "--config") {
            std::string err;
            if (!cyntc::loadEncodeConfigJson(needVal("--config"), cfg, err)) {
                std::cerr << "Error: " << err << "\n";
                return 1;
            }
        } else if (arg == "--input" || arg == "-i") {
            cyntc::InputTextureSpec spec{};
            spec.file_path = needVal("--input");
            spec.name = spec.file_path.stem().string();
            spec.channel_count = 4;
            cfg.textures.push_back(std::move(spec));
        } else if (arg == "--channels") {
            const uint32_t ch = static_cast<uint32_t>(std::stoul(needVal("--channels")));
            if (!cfg.textures.empty()) cfg.textures.back().channel_count = ch;
        } else if (arg == "--output" || arg == "-o") {
            output_path = needVal("--output");
        } else if (arg == "--backend") {
            const auto b = needVal("--backend");
            if (b == "gpu") cfg.backend = cyntc::EncodeBackend::Gpu;
            else if (b == "cpu") cfg.backend = cyntc::EncodeBackend::Cpu;
            else cfg.backend = cyntc::EncodeBackend::Auto;
        } else if (arg == "--preset") {
            const auto p = needVal("--preset");
            if (p == "fast") cfg.preset = cyntc::QualityPreset::Fast;
            else if (p == "high") cfg.preset = cyntc::QualityPreset::High;
            else if (p == "compact" || p == "game_balanced") cfg.preset = cyntc::QualityPreset::Compact;
            else cfg.preset = cyntc::QualityPreset::Balanced;
        } else if (arg == "--compress") {
            cfg.compress_chunks = true;
        } else if (arg == "--profile") {
            const auto p = needVal("--profile");
            if (p == "tiny32") cfg.profile = cyntc::MlpProfile::Tiny32;
            else if (p == "standard48") cfg.profile = cyntc::MlpProfile::Standard48;
            else if (p == "standard64") cfg.profile = cyntc::MlpProfile::Standard64;
            else if (p == "deep64") cfg.profile = cyntc::MlpProfile::Deep64;
        } else if (arg == "--steps") {
            cfg.num_steps = static_cast<uint32_t>(std::stoul(needVal("--steps")));
        } else if (arg == "--batch") {
            cfg.batch_size = static_cast<uint32_t>(std::stoul(needVal("--batch")));
        } else if (arg == "--mips") {
            cfg.max_mips = static_cast<uint32_t>(std::stoul(needVal("--mips")));
            cfg.generate_mipmaps = (cfg.max_mips != 1);
        } else if (arg == "--latent-format") {
            cfg.latent_format = (needVal("--latent-format") == "fp16")
                ? cyntc::LatentFormat::Float16
                : cyntc::LatentFormat::Int8Snorm;
        } else if (arg == "--weight-format") {
            cfg.weight_format = (needVal("--weight-format") == "fp16")
                ? cyntc::WeightFormat::Float16
                : cyntc::WeightFormat::Int8PerRow;
        } else if (arg == "--bc7-hints") {
            cfg.generate_bc7_hints = true;
        } else if (arg == "--report-json") {
            report_json_path = needVal("--report-json");
        } else if (arg == "--decode-preview") {
            preview_png_path = needVal("--decode-preview");
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            printUsage();
            return 1;
        }
    }

    if (cfg.textures.empty() || output_path.empty()) {
        printUsage();
        return 1;
    }

    cyntc::CntcAsset asset{};
    const auto report = cyntc::encodeFromFiles(cfg, asset, output_path);
    if (!report.ok) {
        std::cerr << "Encoding failed: " << report.error << "\n";
        return 1;
    }

    std::cout << report.toHumanSummary();

    if (!report_json_path.empty()) {
        std::ofstream ofs(report_json_path);
        ofs << report.toJsonString() << "\n";
    }

    if (!preview_png_path.empty()) {
        const auto decoded = cyntc::decodeMipCpu(asset, 0, cyntc::CpuDecodePrecision::Float32, true);
        const auto& t0 = asset.textures[0];
        cyntc::FloatImage preview{};
        preview.width = asset.header.width;
        preview.height = asset.header.height;
        preview.channels = t0.channel_count;
        preview.pixels.resize(static_cast<size_t>(preview.width) * preview.height * preview.channels);
        for (size_t i = 0; i < static_cast<size_t>(preview.width) * preview.height; ++i) {
            for (uint32_t c = 0; c < t0.channel_count; ++c) {
                preview.pixels[i * t0.channel_count + c] =
                    decoded[i * asset.header.num_channels + t0.first_channel + c];
            }
        }
        std::string err;
        if (!cyntc::saveImagePng(preview_png_path, preview, err)) {
            std::cerr << "Warning: failed to write preview PNG: " << err << "\n";
        }
    }

    return 0;
}
