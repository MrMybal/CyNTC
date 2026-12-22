#pragma once

#include <cyntc/core/decoder_cpu.hpp>
#include <cyntc/encode/encoder.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace cyntc::test {

// An image equal to its mirror images: the left and right borders are as hard to encode, and so are
// the top and bottom ones.
inline FloatImage makeMirroredTexture(uint32_t w, uint32_t h) {
    FloatImage img{w, h, 3, std::vector<float>(static_cast<size_t>(w) * h * 3)};
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            const float a = std::fabs((static_cast<float>(x) + 0.5f) / static_cast<float>(w) - 0.5f);
            const float b = std::fabs((static_cast<float>(y) + 0.5f) / static_cast<float>(h) - 0.5f);
            float* p = &img.pixels[(static_cast<size_t>(y) * w + x) * 3];
            p[0] = 0.5f + 0.4f * std::cos(40.0f * a) * std::cos(22.0f * b);
            p[1] = 0.5f + 0.4f * std::sin(25.0f * a + 30.0f * b);
            p[2] = 0.2f + 1.2f * a * (1.0f - b);
        }
    }
    return img;
}

struct EdgeQuality {
    double low_db = 0.0;  // the 2 columns at the left and the 2 rows at the top
    double high_db = 0.0; // the 2 columns at the right and the 2 rows at the bottom
};

inline EdgeQuality measureEdges(const CntcAsset& asset, const FloatImage& ref) {
    const auto dec = decodeMipCpu(asset, 0, CpuDecodePrecision::Float32, true);
    double se[2]{};
    size_t n[2]{};
    for (uint32_t y = 0; y < ref.height; ++y) {
        for (uint32_t x = 0; x < ref.width; ++x) {
            const bool low = x < 2u || y < 2u;
            const bool high = x + 2u >= ref.width || y + 2u >= ref.height;
            if (low == high) continue; // inside, or a corner of both bands
            for (uint32_t c = 0; c < ref.channels; ++c) {
                const size_t i = (static_cast<size_t>(y) * ref.width + x) * ref.channels + c;
                const double d = static_cast<double>(dec[i]) - ref.pixels[i];
                se[high ? 1 : 0] += d * d;
                ++n[high ? 1 : 0];
            }
        }
    }
    const auto db = [&](int k) { return -10.0 * std::log10(std::max(se[k] / static_cast<double>(n[k]), 1e-12)); };
    return {db(0), db(1)};
}

inline EncodeConfig edgeConfig(EncodeBackend backend) {
    EncodeConfig cfg{};
    cfg.backend = backend;
    cfg.num_steps = 600;
    cfg.batch_size = 2048;
    cfg.max_mips = 1;
    cfg.textures = {{"mirrored", {}, 3, ColorSpace::Linear}};
    return cfg;
}

} // namespace cyntc::test
