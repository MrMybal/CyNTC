#pragma once

#include <cyntc/core/format.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace cyntc {

// The cells of a latent grid read at a texture coordinate, for the CPU decoder and the CPU trainer.
// shaders/common/cyntc_grid.slang (cyntcGridFootprint) is the same for the GPU decoders and the GPU
// trainer: both must stay equal, or a file does not look the same on the CPU and on the GPU.

// Two cells next to each other along one axis, and the weight of the second one.
struct GridAxis {
    uint32_t first = 0;
    uint32_t second = 0;
    float    t = 0.0f;
};

inline GridAxis gridAxis(float coord, uint32_t cells, uint32_t grid_flags) noexcept {
    const float g = coord * static_cast<float>(cells) - 0.5f;
    const float f = std::floor(g);
    const int32_t last = static_cast<int32_t>(cells) - 1;
    const int32_t i = static_cast<int32_t>(f); // -1 before the centre of the first cell
    GridAxis a{};
    a.t = g - f;
    const int32_t first = std::clamp(i, 0, last);
    // Files of format 1.x were trained with a second cell counted from the clamped first one.
    const int32_t before_second = ((grid_flags & kGridFlagUnclampedNext) != 0u) ? std::min(i, last) : first;
    a.first = static_cast<uint32_t>(first);
    a.second = static_cast<uint32_t>(std::clamp(before_second + 1, 0, last));
    return a;
}

// Bilinear footprint: cells (y * width + x) and weights of (x0, y0), (x1, y0), (x0, y1), (x1, y1).
struct GridFootprint {
    uint32_t cell[4]{};
    float    weight[4]{};
};

inline GridFootprint gridFootprint(float u, float v, uint32_t width, uint32_t height, uint32_t grid_flags) noexcept {
    const GridAxis x = gridAxis(u, width, grid_flags);
    const GridAxis y = gridAxis(v, height, grid_flags);
    GridFootprint f{};
    f.cell[0] = y.first * width + x.first;
    f.cell[1] = y.first * width + x.second;
    f.cell[2] = y.second * width + x.first;
    f.cell[3] = y.second * width + x.second;
    f.weight[0] = (1.0f - x.t) * (1.0f - y.t);
    f.weight[1] = x.t * (1.0f - y.t);
    f.weight[2] = (1.0f - x.t) * y.t;
    f.weight[3] = x.t * y.t;
    return f;
}

} // namespace cyntc
