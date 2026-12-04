#pragma once

#include <array>
#include <cstdint>

namespace cyntc::ref {

// Clean-room MIT CPU reference block decoders for CI validation of GPU-encoded BCn and ASTC blocks.
// Output pixels are 4x4 (16 pixels) or 6x6 (36 pixels) RGBA8 / float blocks in row-major order.

void decodeBc1Block(const uint8_t block[8], uint8_t out_rgba[16 * 4]) noexcept;
void decodeBc3Block(const uint8_t block[16], uint8_t out_rgba[16 * 4]) noexcept;
void decodeBc4Block(const uint8_t block[8], uint8_t out_r[16]) noexcept;
void decodeBc5Block(const uint8_t block[16], uint8_t out_rg[16 * 2]) noexcept;
void decodeBc6hBlock(const uint8_t block[16], float out_rgb[16 * 3], bool is_signed = false) noexcept;
void decodeBc7Block(const uint8_t block[16], uint8_t out_rgba[16 * 4]) noexcept;

// Clean-room MIT ASTC LDR reference decoder. Supports the subset emitted by CyNTC's real-time GPU ASTC
// 4x4 and 6x6 encoders: LDR void-extent blocks, and single-partition, single-plane blocks with pure
// binary weight ranges and CEM 8 (RGB direct) / CEM 12 (RGBA direct) at the 0..255 endpoint range.
// Implements the spec endpoint ordering rule (swap + blue contraction when sum(e1.rgb) < sum(e0.rgb)).
// Output is RGBA8 as produced by the decode_unorm8 decode mode. Returns false for unsupported blocks.
bool decodeAstcLdrBlock(
    const uint8_t block[16],
    uint32_t block_w,
    uint32_t block_h,
    uint8_t* out_rgba) noexcept;

// CPU mirror of the GPU ASTC encoders in shaders/encoders/cyntc_astc.slang (same block modes, CEMs,
// endpoint search and endpoint ordering rule), for CPU-only validation. Not guaranteed bit-exact with the
// GPU encoder (float rounding may differ). `rgba` holds block_w * block_h RGBA float pixels in [0, 1],
// row-major. Supports 4x4 and 6x6. Returns false for unsupported footprints.
bool encodeAstcLdrBlock(
    const float* rgba,
    uint32_t block_w,
    uint32_t block_h,
    uint8_t out_block[16]) noexcept;

} // namespace cyntc::ref
