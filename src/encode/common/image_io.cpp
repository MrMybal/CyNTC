#include <cyntc/encode/image_io.hpp>
#include <cyntc/core/format.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>

#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4244 4267 4456 4457 4996)
#endif

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

#define TINYEXR_USE_MINIZ 0
#define TINYEXR_USE_STB_ZLIB 1
#define TINYEXR_IMPLEMENTATION
#include <tinyexr.h>

#if defined(_MSC_VER)
#pragma warning(pop)
#endif

namespace cyntc {

bool loadImageFile(
    const std::filesystem::path& path,
    uint32_t desired_channels,
    FloatImage& out_img,
    std::string& out_error) {
    if (!std::filesystem::exists(path)) {
        out_error = "Image file not found: " + path.string();
        return false;
    }

    std::string ext = path.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });

    const uint32_t req_ch = std::clamp(desired_channels, 1u, 4u);

    if (ext == ".exr") {
        float* rgba = nullptr;
        int w = 0, h = 0;
        const char* err = nullptr;
        const int ret = LoadEXR(&rgba, &w, &h, path.string().c_str(), &err);
        if (ret != TINYEXR_SUCCESS || !rgba) {
            out_error = std::string("TinyEXR failed: ") + (err ? err : "unknown error");
            if (err) FreeEXRErrorMessage(err);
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
    if (ext == ".hdr") {
        float* data = stbi_loadf(path.string().c_str(), &w, &h, &comp, static_cast<int>(req_ch));
        if (!data) {
            out_error = std::string("stb_image HDR load failed: ") + (stbi_failure_reason() ? stbi_failure_reason() : "");
            return false;
        }
        out_img.width = static_cast<uint32_t>(w);
        out_img.height = static_cast<uint32_t>(h);
        out_img.channels = req_ch;
        out_img.pixels.assign(data, data + static_cast<size_t>(w) * h * req_ch);
        stbi_image_free(data);
        return true;
    }

    stbi_uc* data = stbi_load(path.string().c_str(), &w, &h, &comp, static_cast<int>(req_ch));
    if (!data) {
        out_error = std::string("stb_image load failed: ") + (stbi_failure_reason() ? stbi_failure_reason() : "");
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
}

bool saveImagePng(
    const std::filesystem::path& path,
    const FloatImage& img,
    std::string& out_error) {
    if (img.width == 0 || img.height == 0 || img.channels == 0 || img.channels > 4) {
        out_error = "Invalid image dimensions/channels for PNG output";
        return false;
    }
    std::vector<uint8_t> bytes(img.pixels.size());
    for (size_t i = 0; i < img.pixels.size(); ++i) {
        const float v = std::clamp(img.pixels[i], 0.0f, 1.0f);
        bytes[i] = static_cast<uint8_t>(std::lrintf(v * 255.0f));
    }
    const int ok = stbi_write_png(
        path.string().c_str(),
        static_cast<int>(img.width),
        static_cast<int>(img.height),
        static_cast<int>(img.channels),
        bytes.data(),
        static_cast<int>(img.width * img.channels));
    if (!ok) {
        out_error = "stbi_write_png failed for: " + path.string();
        return false;
    }
    return true;
}

std::vector<FloatImage> generateMipChain(const FloatImage& base, uint32_t max_mips) {
    std::vector<FloatImage> chain;
    chain.push_back(base);

    const uint32_t limit = (max_mips == 0) ? kMaxMips : std::min<uint32_t>(max_mips, kMaxMips);
    while (chain.size() < limit) {
        const auto& prev = chain.back();
        if (prev.width <= 4 && prev.height <= 4) {
            break;
        }
        FloatImage next{};
        next.width = std::max(1u, prev.width >> 1);
        next.height = std::max(1u, prev.height >> 1);
        next.channels = prev.channels;
        next.pixels.resize(static_cast<size_t>(next.width) * next.height * next.channels, 0.0f);

        for (uint32_t y = 0; y < next.height; ++y) {
            const uint32_t sy0 = std::min(y * 2u, prev.height - 1u);
            const uint32_t sy1 = std::min(y * 2u + 1u, prev.height - 1u);
            for (uint32_t x = 0; x < next.width; ++x) {
                const uint32_t sx0 = std::min(x * 2u, prev.width - 1u);
                const uint32_t sx1 = std::min(x * 2u + 1u, prev.width - 1u);
                for (uint32_t c = 0; c < next.channels; ++c) {
                    const float p00 = prev.pixels[(static_cast<size_t>(sy0) * prev.width + sx0) * next.channels + c];
                    const float p10 = prev.pixels[(static_cast<size_t>(sy0) * prev.width + sx1) * next.channels + c];
                    const float p01 = prev.pixels[(static_cast<size_t>(sy1) * prev.width + sx0) * next.channels + c];
                    const float p11 = prev.pixels[(static_cast<size_t>(sy1) * prev.width + sx1) * next.channels + c];
                    next.pixels[(static_cast<size_t>(y) * next.width + x) * next.channels + c] =
                        0.25f * (p00 + p10 + p01 + p11);
                }
            }
        }
        chain.push_back(std::move(next));
    }
    return chain;
}

} // namespace cyntc
