#include <cyntc/encode/image_io.hpp>
#include <cyntc/core/container.hpp>
#include <cyntc/core/decoder_cpu.hpp>
#include <cyntc/core/format.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <system_error>

// Third-party declarations only (the implementations are in image_codecs.cpp).
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Weverything"
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wpedantic"
#elif defined(_MSC_VER)
#pragma warning(push, 0)
#endif
#include <stb_image.h>
#include <stb_image_write.h>
#define TINYEXR_USE_MINIZ 0
#define TINYEXR_USE_STB_ZLIB 1
#include <tinyexr.h>
#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#elif defined(_MSC_VER)
#pragma warning(pop)
#endif

namespace cyntc {

namespace {

bool hasExtension(const std::filesystem::path& path, const char* ext) {
    std::string e = pathToUtf8(path.extension());
    std::transform(e.begin(), e.end(), e.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return e == ext;
}

bool checkDecodedSize(int w, int h, std::string& out_error) {
    if (w <= 0 || h <= 0 || static_cast<uint32_t>(w) > kMaxTextureDim || static_cast<uint32_t>(h) > kMaxTextureDim) {
        out_error = "Image dimensions out of range [1..65536]";
        return false;
    }
    return true;
}

} // namespace

bool loadImageFile(
    const std::filesystem::path& path,
    uint32_t desired_channels,
    FloatImage& out_img,
    std::string& out_error) {
    std::error_code ec;
    if (!std::filesystem::exists(path, ec)) {
        out_error = "Image file not found: " + pathToUtf8(path);
        return false;
    }
    // Read through std::filesystem::path (wide on Windows), then decode from memory: no narrow
    // file names are ever handed to stb/tinyexr.
    std::vector<uint8_t> file;
    if (auto res = readFileBytes(path, file); !res) {
        out_error = res.error;
        return false;
    }
    if (file.empty() || file.size() > static_cast<size_t>(INT32_MAX)) {
        out_error = "Image file is empty or larger than 2 GiB: " + pathToUtf8(path);
        return false;
    }
    const auto* mem = reinterpret_cast<const stbi_uc*>(file.data());
    const int mem_size = static_cast<int>(file.size());
    const uint32_t req_ch = std::clamp(desired_channels, 1u, 4u);

    try {
        if (hasExtension(path, ".exr")) {
            float* rgba = nullptr;
            int w = 0, h = 0;
            const char* err = nullptr;
            const int ret = LoadEXRFromMemory(&rgba, &w, &h, file.data(), file.size(), &err);
            if (ret != TINYEXR_SUCCESS || !rgba) {
                out_error = std::string("TinyEXR failed: ") + (err ? err : "unknown error");
                if (err) FreeEXRErrorMessage(err);
                return false;
            }
            if (!checkDecodedSize(w, h, out_error)) {
                std::free(rgba);
                return false;
            }
            out_img.width = static_cast<uint32_t>(w);
            out_img.height = static_cast<uint32_t>(h);
            out_img.channels = req_ch;
            out_img.pixels.resize(static_cast<size_t>(w) * h * req_ch);
            for (size_t i = 0; i < static_cast<size_t>(w) * h; ++i) {
                for (uint32_t c = 0; c < req_ch; ++c) {
                    out_img.pixels[i * req_ch + c] = rgba[i * 4 + c];
                }
            }
            std::free(rgba);
            return true;
        }

        int w = 0, h = 0, comp = 0;
        if (stbi_is_hdr_from_memory(mem, mem_size)) {
            float* data = stbi_loadf_from_memory(mem, mem_size, &w, &h, &comp, static_cast<int>(req_ch));
            if (!data) {
                out_error = std::string("stb_image HDR load failed: ") + (stbi_failure_reason() ? stbi_failure_reason() : "");
                return false;
            }
            if (!checkDecodedSize(w, h, out_error)) {
                stbi_image_free(data);
                return false;
            }
            out_img.width = static_cast<uint32_t>(w);
            out_img.height = static_cast<uint32_t>(h);
            out_img.channels = req_ch;
            out_img.pixels.assign(data, data + static_cast<size_t>(w) * h * req_ch);
            stbi_image_free(data);
            return true;
        }

        if (stbi_is_16_bit_from_memory(mem, mem_size)) {
            // 16-bit PNG/PSD: keep the full precision.
            stbi_us* data = stbi_load_16_from_memory(mem, mem_size, &w, &h, &comp, static_cast<int>(req_ch));
            if (!data) {
                out_error = std::string("stb_image 16-bit load failed: ") + (stbi_failure_reason() ? stbi_failure_reason() : "");
                return false;
            }
            if (!checkDecodedSize(w, h, out_error)) {
                stbi_image_free(data);
                return false;
            }
            out_img.width = static_cast<uint32_t>(w);
            out_img.height = static_cast<uint32_t>(h);
            out_img.channels = req_ch;
            out_img.pixels.resize(static_cast<size_t>(w) * h * req_ch);
            for (size_t i = 0; i < out_img.pixels.size(); ++i) {
                out_img.pixels[i] = static_cast<float>(data[i]) * (1.0f / 65535.0f);
            }
            stbi_image_free(data);
            return true;
        }

        stbi_uc* data = stbi_load_from_memory(mem, mem_size, &w, &h, &comp, static_cast<int>(req_ch));
        if (!data) {
            out_error = std::string("stb_image load failed: ") + (stbi_failure_reason() ? stbi_failure_reason() : "");
            return false;
        }
        if (!checkDecodedSize(w, h, out_error)) {
            stbi_image_free(data);
            return false;
        }
        out_img.width = static_cast<uint32_t>(w);
        out_img.height = static_cast<uint32_t>(h);
        out_img.channels = req_ch;
        out_img.pixels.resize(static_cast<size_t>(w) * h * req_ch);
        for (size_t i = 0; i < out_img.pixels.size(); ++i) {
            out_img.pixels[i] = static_cast<float>(data[i]) * (1.0f / 255.0f);
        }
        stbi_image_free(data);
        return true;
    } catch (const std::bad_alloc&) {
        out_error = "Out of memory while decoding image: " + pathToUtf8(path);
        return false;
    }
}

bool saveImagePng(
    const std::filesystem::path& path,
    const FloatImage& img,
    std::string& out_error) {
    if (img.width == 0 || img.height == 0 || img.channels == 0 || img.channels > 4 ||
        img.pixels.size() != static_cast<size_t>(img.width) * img.height * img.channels) {
        out_error = "Invalid image dimensions/channels for PNG output";
        return false;
    }
    std::vector<uint8_t> bytes(img.pixels.size());
    for (size_t i = 0; i < img.pixels.size(); ++i) {
        const float v = std::clamp(img.pixels[i], 0.0f, 1.0f);
        bytes[i] = static_cast<uint8_t>(std::lrintf(v * 255.0f));
    }
    std::vector<uint8_t> png;
    const int ok = stbi_write_png_to_func(
        [](void* ctx, void* data, int size) {
            auto* out = static_cast<std::vector<uint8_t>*>(ctx);
            const auto* p = static_cast<const uint8_t*>(data);
            out->insert(out->end(), p, p + size);
        },
        &png,
        static_cast<int>(img.width),
        static_cast<int>(img.height),
        static_cast<int>(img.channels),
        bytes.data(),
        static_cast<int>(img.width * img.channels));
    if (!ok) {
        out_error = "PNG encoding failed for: " + pathToUtf8(path);
        return false;
    }
    if (auto res = writeFileBytes(path, png.data(), png.size()); !res) {
        out_error = res.error;
        return false;
    }
    return true;
}

uint32_t mipChainLength(uint32_t width, uint32_t height, uint32_t max_mips) noexcept {
    const uint32_t limit = (max_mips == 0) ? kMaxMips : std::min<uint32_t>(max_mips, kMaxMips);
    uint32_t count = 1;
    while (count < limit && !(width <= 4 && height <= 4)) {
        width = std::max(1u, width >> 1);
        height = std::max(1u, height >> 1);
        ++count;
    }
    return count;
}

FloatImage downsampleMip(const FloatImage& prev, ColorSpace color_space) {
    FloatImage next{};
    next.width = std::max(1u, prev.width >> 1);
    next.height = std::max(1u, prev.height >> 1);
    next.channels = prev.channels;
    next.pixels.resize(static_cast<size_t>(next.width) * next.height * next.channels, 0.0f);
    const uint32_t nc = next.channels;

    // sRGB: colour channels (all but a 4th alpha channel) are averaged in linear light.
    const uint32_t srgb_channels = (color_space == ColorSpace::SRGB) ? std::min(nc, 3u) : 0u;
    // NormalXY: channels 0/1 hold a unit normal's X/Y in [0,1]; the 2x2 normals are averaged in 3D
    // (Z reconstructed) and renormalized.
    const bool normal_xy = (color_space == ColorSpace::NormalXY) && nc >= 2;

    for (uint32_t y = 0; y < next.height; ++y) {
        const uint32_t sy[2] = {std::min(y * 2u, prev.height - 1u), std::min(y * 2u + 1u, prev.height - 1u)};
        for (uint32_t x = 0; x < next.width; ++x) {
            const uint32_t sx[2] = {std::min(x * 2u, prev.width - 1u), std::min(x * 2u + 1u, prev.width - 1u)};
            const float* src[4];
            for (int j = 0; j < 4; ++j) {
                src[j] = prev.pixels.data() + (static_cast<size_t>(sy[j >> 1]) * prev.width + sx[j & 1]) * nc;
            }
            float* dst = next.pixels.data() + (static_cast<size_t>(y) * next.width + x) * nc;
            for (uint32_t c = 0; c < nc; ++c) {
                if (c < srgb_channels) {
                    float lin = 0.0f;
                    for (int j = 0; j < 4; ++j) lin += srgbToLinear(src[j][c]);
                    dst[c] = linearToSrgb(0.25f * lin);
                } else {
                    dst[c] = 0.25f * (src[0][c] + src[1][c] + src[2][c] + src[3][c]);
                }
            }
            if (normal_xy) {
                float n[3] = {0.0f, 0.0f, 0.0f};
                for (int j = 0; j < 4; ++j) {
                    const float nx = src[j][0] * 2.0f - 1.0f;
                    const float ny = src[j][1] * 2.0f - 1.0f;
                    n[0] += nx;
                    n[1] += ny;
                    n[2] += std::sqrt(std::max(0.0f, 1.0f - nx * nx - ny * ny));
                }
                const float len = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
                if (len > 1e-8f) {
                    dst[0] = std::clamp(n[0] / len * 0.5f + 0.5f, 0.0f, 1.0f);
                    dst[1] = std::clamp(n[1] / len * 0.5f + 0.5f, 0.0f, 1.0f);
                }
            }
        }
    }
    return next;
}

std::vector<FloatImage> generateMipChain(const FloatImage& base, uint32_t max_mips, ColorSpace color_space) {
    std::vector<FloatImage> chain;
    const uint32_t count = mipChainLength(base.width, base.height, max_mips);
    chain.reserve(count);
    chain.push_back(base);
    while (chain.size() < count) {
        chain.push_back(downsampleMip(chain.back(), color_space));
    }
    return chain;
}

std::vector<FloatImage> generateMipChain(const FloatImage& base, uint32_t max_mips) {
    return generateMipChain(base, max_mips, ColorSpace::Linear);
}

} // namespace cyntc
