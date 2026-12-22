#include <cyntc/encode/image_io.hpp>
#include <cyntc/core/container.hpp>
#include <cyntc/core/decoder_cpu.hpp>
#include <cyntc/core/format.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string_view>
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

// Which channel of the file each output channel takes: 0..3 = R, G, B, A.
struct ChannelPick {
    uint32_t count = 0;
    std::array<uint8_t, 4> source{};
    bool explicit_choice = false; // a swizzle was given
};

bool makeChannelPick(uint32_t desired_channels, std::string_view swizzle, ChannelPick& out, std::string& out_error) {
    out.count = std::clamp(desired_channels, 1u, 4u);
    out.source = {0, 1, 2, 3};
    out.explicit_choice = !swizzle.empty();
    if (swizzle.empty()) return true;
    if (!isValidSwizzle(swizzle, out.count)) {
        out_error = "Swizzle '" + std::string(swizzle) + "' must name " + std::to_string(out.count) +
                    " channel(s) among r, g, b, a";
        return false;
    }
    for (uint32_t c = 0; c < out.count; ++c) {
        out.source[c] = static_cast<uint8_t>(std::string_view("rgba").find(swizzle[c]));
    }
    return true;
}

// Copies the chosen channels of a decoded image with file_channels interleaved channels (grey,
// grey + alpha, RGB or RGBA), as they are in the file: never a luminance.
template <typename T>
void storeChannels(const T* src, uint32_t w, uint32_t h, uint32_t file_channels, const ChannelPick& pick, float scale,
                   FloatImage& out) {
    const bool grey = file_channels <= 2u;
    const bool has_alpha = (file_channels == 2u || file_channels == 4u);
    constexpr int kOpaque = -1;
    std::array<int, 4> from{};
    for (uint32_t c = 0; c < pick.count; ++c) {
        uint32_t s = pick.source[c];
        // Without a swizzle, two channels of a grey file are grey and alpha.
        if (!pick.explicit_choice && grey && pick.count == 2u && c == 1u) s = 3u;
        if (s == 3u) from[c] = has_alpha ? static_cast<int>(file_channels) - 1 : kOpaque;
        else from[c] = grey ? 0 : static_cast<int>(s);
    }
    out.width = w;
    out.height = h;
    out.channels = pick.count;
    const size_t texels = static_cast<size_t>(w) * h;
    out.pixels.resize(texels * pick.count);
    for (size_t i = 0; i < texels; ++i) {
        for (uint32_t c = 0; c < pick.count; ++c) {
            out.pixels[i * pick.count + c] =
                (from[c] == kOpaque) ? 1.0f : static_cast<float>(src[i * file_channels + static_cast<size_t>(from[c])]) * scale;
        }
    }
}

bool checkDecodedSize(int w, int h, std::string& out_error) {
    if (w <= 0 || h <= 0 || static_cast<uint32_t>(w) > kMaxTextureDim || static_cast<uint32_t>(h) > kMaxTextureDim) {
        out_error = "Image dimensions out of range [1..65536]";
        return false;
    }
    return true;
}

} // namespace

bool isValidSwizzle(std::string_view swizzle, uint32_t channel_count) noexcept {
    return swizzle.size() == channel_count && channel_count >= 1u && channel_count <= 4u &&
           swizzle.find_first_not_of("rgba") == std::string_view::npos;
}

bool loadImageFile(
    const std::filesystem::path& path,
    uint32_t desired_channels,
    FloatImage& out_img,
    std::string& out_error) {
    return loadImageFile(path, desired_channels, {}, out_img, out_error);
}

bool loadImageFile(
    const std::filesystem::path& path,
    uint32_t desired_channels,
    std::string_view swizzle,
    FloatImage& out_img,
    std::string& out_error) {
    ChannelPick pick{};
    if (!makeChannelPick(desired_channels, swizzle, pick, out_error)) {
        return false;
    }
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
            storeChannels(rgba, static_cast<uint32_t>(w), static_cast<uint32_t>(h), 4u, pick, 1.0f, out_img);
            std::free(rgba);
            return true;
        }

        // stb decodes the channels of the file (req_comp = 0): asked for fewer, it would convert, 1 to
        // the luminance and 2 to luminance + alpha.
        int w = 0, h = 0, comp = 0;
        if (stbi_is_hdr_from_memory(mem, mem_size)) {
            float* data = stbi_loadf_from_memory(mem, mem_size, &w, &h, &comp, 0);
            if (!data) {
                out_error = std::string("stb_image HDR load failed: ") + (stbi_failure_reason() ? stbi_failure_reason() : "");
                return false;
            }
            if (!checkDecodedSize(w, h, out_error)) {
                stbi_image_free(data);
                return false;
            }
            storeChannels(data, static_cast<uint32_t>(w), static_cast<uint32_t>(h), static_cast<uint32_t>(comp), pick,
                          1.0f, out_img);
            stbi_image_free(data);
            return true;
        }

        if (stbi_is_16_bit_from_memory(mem, mem_size)) {
            // 16-bit PNG/PSD: keep the full precision.
            stbi_us* data = stbi_load_16_from_memory(mem, mem_size, &w, &h, &comp, 0);
            if (!data) {
                out_error = std::string("stb_image 16-bit load failed: ") + (stbi_failure_reason() ? stbi_failure_reason() : "");
                return false;
            }
            if (!checkDecodedSize(w, h, out_error)) {
                stbi_image_free(data);
                return false;
            }
            storeChannels(data, static_cast<uint32_t>(w), static_cast<uint32_t>(h), static_cast<uint32_t>(comp), pick,
                          1.0f / 65535.0f, out_img);
            stbi_image_free(data);
            return true;
        }

        stbi_uc* data = stbi_load_from_memory(mem, mem_size, &w, &h, &comp, 0);
        if (!data) {
            out_error = std::string("stb_image load failed: ") + (stbi_failure_reason() ? stbi_failure_reason() : "");
            return false;
        }
        if (!checkDecodedSize(w, h, out_error)) {
            stbi_image_free(data);
            return false;
        }
        storeChannels(data, static_cast<uint32_t>(w), static_cast<uint32_t>(h), static_cast<uint32_t>(comp), pick,
                      1.0f / 255.0f, out_img);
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

namespace {

// The source texels one target texel covers along an axis, and how much of each (box filter).
struct AxisTaps {
    uint32_t index[3];
    float weight[3]; // their sum is the source size when it is odd, 2 otherwise
    uint32_t count;
};

AxisTaps axisTaps(uint32_t source_size, uint32_t target) noexcept {
    const uint32_t first = target * 2u;
    if (source_size <= 1u) return {{0u, 0u, 0u}, {1.0f, 1.0f, 0.0f}, 2u};
    if ((source_size & 1u) == 0u) return {{first, first + 1u, 0u}, {1.0f, 1.0f, 0.0f}, 2u};
    // 2m + 1 texels into m: a target texel covers 2 + 1/m of them, starting target/m further than an
    // even size would.
    const uint32_t m = source_size >> 1;
    return {{first, first + 1u, first + 2u},
            {static_cast<float>(m - target), static_cast<float>(m), static_cast<float>(target + 1u)}, 3u};
}

float axisScale(uint32_t source_size) noexcept {
    return (source_size > 1u && (source_size & 1u) != 0u) ? 1.0f / static_cast<float>(source_size) : 0.5f;
}

} // namespace

FloatImage downsampleMip(const FloatImage& prev, ColorSpace color_space) {
    FloatImage next{};
    next.width = std::max(1u, prev.width >> 1);
    next.height = std::max(1u, prev.height >> 1);
    next.channels = prev.channels;
    next.pixels.resize(static_cast<size_t>(next.width) * next.height * next.channels, 0.0f);
    const uint32_t nc = next.channels;

    // sRGB: colour channels (all but a 4th alpha channel) are averaged in linear light.
    const uint32_t srgb_channels = (color_space == ColorSpace::SRGB) ? std::min(nc, 3u) : 0u;
    // NormalXY: channels 0/1 hold a unit normal's X/Y in [0,1]; the normals are averaged in 3D
    // (Z reconstructed) and renormalized.
    const bool normal_xy = (color_space == ColorSpace::NormalXY) && nc >= 2;
    const float scale = axisScale(prev.width) * axisScale(prev.height); // 0.25 for even sizes

    for (uint32_t y = 0; y < next.height; ++y) {
        const AxisTaps ty = axisTaps(prev.height, y);
        for (uint32_t x = 0; x < next.width; ++x) {
            const AxisTaps tx = axisTaps(prev.width, x);
            const float* src[9];
            float weight[9];
            uint32_t taps = 0;
            for (uint32_t j = 0; j < ty.count; ++j) {
                for (uint32_t i = 0; i < tx.count; ++i, ++taps) {
                    src[taps] = prev.pixels.data() + (static_cast<size_t>(ty.index[j]) * prev.width + tx.index[i]) * nc;
                    weight[taps] = ty.weight[j] * tx.weight[i];
                }
            }
            float* dst = next.pixels.data() + (static_cast<size_t>(y) * next.width + x) * nc;
            for (uint32_t c = 0; c < nc; ++c) {
                const bool srgb = c < srgb_channels;
                float sum = 0.0f;
                for (uint32_t t = 0; t < taps; ++t) sum += weight[t] * (srgb ? srgbToLinear(src[t][c]) : src[t][c]);
                dst[c] = srgb ? linearToSrgb(scale * sum) : scale * sum;
            }
            if (normal_xy) {
                float n[3] = {0.0f, 0.0f, 0.0f};
                for (uint32_t t = 0; t < taps; ++t) {
                    const float nx = src[t][0] * 2.0f - 1.0f;
                    const float ny = src[t][1] * 2.0f - 1.0f;
                    n[0] += weight[t] * nx;
                    n[1] += weight[t] * ny;
                    n[2] += weight[t] * std::sqrt(std::max(0.0f, 1.0f - nx * nx - ny * ny));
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
