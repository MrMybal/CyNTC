#include <cyntc/encode/encoder.hpp>
#include <cyntc/encode/image_io.hpp>
#include <cyntc/core/decoder_cpu.hpp>

#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <system_error>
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
              << "  --channels <1..4>           Channel count for the last --input (default 4): its first channels\n"
              << "  --swizzle <rgba letters>    Channels of the last --input to keep, e.g. rg, b, ga (sets the count)\n"
              << "  --output <file.cntc>        Output .cntc path (required)\n"
              << "  --backend <auto|gpu|cpu>    Encoding backend (default: auto)\n"
              << "  --preset <fast|balanced|compact|high> Quality preset (default: balanced)\n"
              << "  --compress                  Enable lossless MIT LZ77 chunk compression on disk\n"
              << "  --profile <tiny32|standard48|standard64|deep64> MLP profile\n"
              << "  --steps <N>                 Override training step count\n"
              << "  --batch <N>                 Override mini-batch size\n"
              << "  --mips <N>                  Max mip count (1=base only, 0=full chain)\n"
              << "  --wrap <none|x|y|xy>        Axes along which the texture repeats: no seam when tiled (default: none)\n"
              << "  --latent-format <int8|fp16> Latent grid storage format (default: int8)\n"
              << "  --weight-format <int8|fp16> MLP weight storage format (default: int8)\n"
              << "  --bc7-hints                 Precompute optional BCH7 mode/partition hints chunk\n"
              << "  --report-json <path.json>   Write JSON metrics report\n"
              << "  --decode-preview <out.png>  Decode mip 0 (first texture) as PNG preview\n"
              << "  --help                      Show this help\n";
}

struct CliError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

int runCli(const std::vector<std::string>& args) {
    cyntc::EncodeConfig cfg{};
    std::filesystem::path output_path;
    std::filesystem::path report_json_path;
    std::filesystem::path preview_png_path;

    const size_t argc = args.size();
    for (size_t i = 1; i < argc; ++i) {
        const std::string& arg = args[i];
        auto needVal = [&](const char* name) -> std::string {
            if (i + 1 >= argc) {
                throw CliError(std::string("Missing value for ") + name);
            }
            return args[++i];
        };
        auto needUint = [&](const char* name) -> uint32_t {
            const std::string v = needVal(name);
            uint32_t out = 0;
            const auto [end, ec] = std::from_chars(v.data(), v.data() + v.size(), out);
            if (ec != std::errc{} || end != v.data() + v.size()) {
                throw CliError(std::string("Invalid unsigned integer for ") + name + ": '" + v + "'");
            }
            return out;
        };
        auto needEnum = [&](const char* name, auto parse) {
            const std::string v = needVal(name);
            const auto e = parse(v);
            if (!e) {
                throw CliError(std::string("Unknown value for ") + name + ": '" + v + "'");
            }
            return *e;
        };

        if (arg == "--help" || arg == "-h") {
            printUsage();
            return 0;
        } else if (arg == "--config") {
            std::string err;
            if (!cyntc::loadEncodeConfigJson(cyntc::pathFromUtf8(needVal("--config")), cfg, err)) {
                std::cerr << "Error: " << err << "\n";
                return 1;
            }
        } else if (arg == "--input" || arg == "-i") {
            cyntc::InputTextureSpec spec{};
            spec.file_path = cyntc::pathFromUtf8(needVal("--input"));
            spec.name = cyntc::pathToUtf8(spec.file_path.stem());
            spec.channel_count = 4;
            cfg.textures.push_back(std::move(spec));
        } else if (arg == "--channels") {
            const uint32_t ch = needUint("--channels");
            if (cfg.textures.empty()) throw CliError("--channels must follow an --input");
            if (ch == 0 || ch > 4) throw CliError("--channels must be in [1..4]");
            cfg.textures.back().channel_count = ch;
            cfg.textures.back().swizzle.clear();
        } else if (arg == "--swizzle") {
            const std::string sw = needVal("--swizzle");
            if (cfg.textures.empty()) throw CliError("--swizzle must follow an --input");
            if (sw.size() > 4 || !cyntc::isValidSwizzle(sw, static_cast<uint32_t>(sw.size()))) {
                throw CliError("--swizzle must be 1 to 4 letters among r, g, b, a");
            }
            cfg.textures.back().swizzle = sw;
            cfg.textures.back().channel_count = static_cast<uint32_t>(sw.size());
        } else if (arg == "--output" || arg == "-o") {
            output_path = cyntc::pathFromUtf8(needVal("--output"));
        } else if (arg == "--backend") {
            cfg.backend = needEnum("--backend", cyntc::parseEncodeBackend);
        } else if (arg == "--preset") {
            cfg.preset = needEnum("--preset", cyntc::parseQualityPreset);
        } else if (arg == "--compress") {
            cfg.compress_chunks = true;
        } else if (arg == "--profile") {
            cfg.profile = needEnum("--profile", cyntc::parseMlpProfile);
        } else if (arg == "--steps") {
            cfg.num_steps = needUint("--steps");
        } else if (arg == "--batch") {
            cfg.batch_size = needUint("--batch");
        } else if (arg == "--mips") {
            cfg.max_mips = needUint("--mips");
            cfg.generate_mipmaps = (cfg.max_mips != 1);
        } else if (arg == "--wrap") {
            const std::string axes = needVal("--wrap");
            if (axes != "none" && axes != "x" && axes != "y" && axes != "xy") {
                throw CliError("--wrap must be none, x, y or xy");
            }
            cfg.wrap_x = (axes == "x" || axes == "xy");
            cfg.wrap_y = (axes == "y" || axes == "xy");
        } else if (arg == "--latent-format") {
            cfg.latent_format = needEnum("--latent-format", cyntc::parseLatentFormat);
        } else if (arg == "--weight-format") {
            cfg.weight_format = needEnum("--weight-format", cyntc::parseWeightFormat);
        } else if (arg == "--bc7-hints") {
            cfg.generate_bc7_hints = true;
        } else if (arg == "--report-json") {
            report_json_path = cyntc::pathFromUtf8(needVal("--report-json"));
        } else if (arg == "--decode-preview") {
            preview_png_path = cyntc::pathFromUtf8(needVal("--decode-preview"));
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
        const std::string json = report.toJsonString() + "\n";
        if (auto io = cyntc::writeFileBytes(report_json_path, json.data(), json.size()); !io) {
            std::cerr << "Error: " << io.error << "\n";
            return 1;
        }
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

int runCliChecked(const std::vector<std::string>& args) {
    try {
        return runCli(args);
    } catch (const CliError& e) {
        std::cerr << "Error: " << e.what() << "\n";
        printUsage();
        return 1;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}

} // namespace

#if defined(_WIN32)
// Wide entry point: arguments (paths included) arrive as UTF-16 and are kept as UTF-8, so file
// names outside the ANSI code page work.
int wmain(int argc, wchar_t** argv) {
    std::vector<std::string> args;
    args.reserve(static_cast<size_t>(argc));
    for (int i = 0; i < argc; ++i) {
        args.push_back(cyntc::pathToUtf8(std::filesystem::path(argv[i])));
    }
    return runCliChecked(args);
}
#else
int main(int argc, char** argv) {
    return runCliChecked(std::vector<std::string>(argv, argv + argc));
}
#endif
