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

// Clean-room MIT ASTC LDR reference decoder (supports void-extent and single-partition CEM 0..15 blocks
// used by CyNTC's real-time GPU ASTC 4x4 and 6x6 encoders).
bool decodeAstcLdrBlock(
    const uint8_t block[16],
    uint32_t block_w,
    uint32_t block_h,
    uint8_t* out_rgba) noexcept;

} // namespace cyntc::ref
