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

// Cell `i` of an axis when it can be outside: on an axis that repeats, the one of the next repetition, else
// the nearest one of the grid. wrap_flag: kGridFlagWrapX or kGridFlagWrapY, the flag of this axis.
inline int32_t edgeIndex(int32_t i, uint32_t size, uint32_t grid_flags, uint32_t wrap_flag) noexcept {
    const auto n = static_cast<int32_t>(size);
    if ((grid_flags & wrap_flag) != 0u) return (i < 0) ? n - 1 - (-(i + 1)) % n : i % n;
    return std::clamp(i, 0, n - 1);
}

inline GridAxis gridAxis(float coord, uint32_t cells, uint32_t grid_flags, uint32_t wrap_flag) noexcept {
    const float g = coord * static_cast<float>(cells) - 0.5f;
    const float f = std::floor(g);
    const int32_t last = static_cast<int32_t>(cells) - 1;
    const int32_t i = static_cast<int32_t>(f); // -1 before the centre of the first cell
    const int32_t first = edgeIndex(i, cells, grid_flags, wrap_flag);
    // Files of format 1.x were trained with a second cell counted from the clamped first one.
    const int32_t before_second = ((grid_flags & kGridFlagUnclampedNext) != 0u) ? std::min(i, last) : first;
    int32_t second = std::clamp(before_second + 1, 0, last);
    if ((grid_flags & wrap_flag) != 0u) second = (first == last) ? 0 : first + 1;
    GridAxis a{};
    a.first = static_cast<uint32_t>(first);
    a.second = static_cast<uint32_t>(second);
    a.t = g - f;
    return a;
}

// Position along an axis for the positional encoding, whose longest wave covers 4 cells of G0. On an axis
// that repeats, a whole number of these waves must fit: the length is the next multiple of 4.
inline float positionalCoord(float coord, uint32_t cells, uint32_t grid_flags, uint32_t wrap_flag) noexcept {
    return coord * static_cast<float>(((grid_flags & wrap_flag) != 0u) ? (cells + 3u) & ~3u : cells);
}

// Bilinear footprint: cells (y * width + x) and weights of (x0, y0), (x1, y0), (x0, y1), (x1, y1).
struct GridFootprint {
    uint32_t cell[4]{};
    float    weight[4]{};
};

inline GridFootprint gridFootprint(float u, float v, uint32_t width, uint32_t height, uint32_t grid_flags) noexcept {
    const GridAxis x = gridAxis(u, width, grid_flags, kGridFlagWrapX);
    const GridAxis y = gridAxis(v, height, grid_flags, kGridFlagWrapY);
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
