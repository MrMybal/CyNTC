#pragma once

#include <cyntc/core/decoder_cpu.hpp>
#include <cyntc/encode/encoder.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace cyntc::test {

// A texture made to be tiled: its left edge goes on from its right one, and its top edge from its bottom one.
inline FloatImage makeTiledTexture(uint32_t w, uint32_t h, uint32_t channels = 3) {
    constexpr float kTurn = 6.2831853f;
    FloatImage img{w, h, channels, std::vector<float>(static_cast<size_t>(w) * h * channels)};
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            const float a = kTurn * (static_cast<float>(x) + 0.5f) / static_cast<float>(w);
            const float b = kTurn * (static_cast<float>(y) + 0.5f) / static_cast<float>(h);
            const float value[4] = {0.5f + 0.4f * std::sin(3.0f * a + 0.6f) * std::cos(2.0f * b),
                                    0.5f + 0.4f * std::sin(2.0f * a + 3.0f * b),
                                    0.5f + 0.3f * std::sin(a) + 0.15f * std::sin(4.0f * b + 1.0f),
                                    0.5f + 0.4f * std::cos(2.0f * a) * std::sin(b)};
            for (uint32_t c = 0; c < channels; ++c) img.pixels[(static_cast<size_t>(y) * w + x) * channels + c] = value[c];
        }
    }
    return img;
}

struct Seam {
    float along_x = 0.0f; // largest step of a channel across the left | right edge
    float along_y = 0.0f; // and across the top | bottom edge
};

// What a viewer sees at the seam of a tiled surface magnified without limit: the step of the decoded
// channels between the two sides of the edge. A texture that repeats has none.
inline Seam measureSeam(const CntcAsset& asset, uint32_t mip) {
    constexpr float kEps = 1e-5f;
    Seam s{};
    const uint32_t channels = asset.header.num_channels;
    for (uint32_t i = 0; i < 64u; ++i) {
        const float t = (static_cast<float>(i) + 0.5f) / 64.0f;
        float p[kMaxChannels]{}, q[kMaxChannels]{};
        decodePixelCpu(asset, mip, kEps, t, p);
        decodePixelCpu(asset, mip, 1.0f - kEps, t, q);
        for (uint32_t c = 0; c < channels; ++c) s.along_x = std::max(s.along_x, std::fabs(p[c] - q[c]));
        decodePixelCpu(asset, mip, t, kEps, p);
        decodePixelCpu(asset, mip, t, 1.0f - kEps, q);
        for (uint32_t c = 0; c < channels; ++c) s.along_y = std::max(s.along_y, std::fabs(p[c] - q[c]));
    }
    return s;
}

} // namespace cyntc::test
