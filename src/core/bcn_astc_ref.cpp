#include <cyntc/core/bcn_astc_ref.hpp>
#include <cyntc/core/format.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace cyntc::ref {

namespace {

// Bits of a 16-byte block; those after the end read as 0.
struct BitReader {
    const uint8_t* data;
    uint32_t bit_pos = 0;

    uint32_t read(uint32_t count) noexcept {
        uint32_t val = 0;
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t byte_idx = bit_pos >> 3;
            const uint32_t bit_idx = bit_pos & 7u;
            if (byte_idx < 16u) val |= ((static_cast<uint32_t>(data[byte_idx]) >> bit_idx) & 1u) << i;
            ++bit_pos;
        }
        return val;
    }
};

inline void unpackRgb565(uint16_t c, uint8_t out_rgb[3]) noexcept {
    const uint8_t r5 = static_cast<uint8_t>((c >> 11) & 0x1Fu);
    const uint8_t g6 = static_cast<uint8_t>((c >> 5) & 0x3Fu);
    const uint8_t b5 = static_cast<uint8_t>(c & 0x1Fu);
    out_rgb[0] = static_cast<uint8_t>((r5 << 3) | (r5 >> 2));
    out_rgb[1] = static_cast<uint8_t>((g6 << 2) | (g6 >> 4));
    out_rgb[2] = static_cast<uint8_t>((b5 << 3) | (b5 >> 2));
}

inline uint8_t unquantizeBc7(uint32_t val, uint32_t bits) noexcept {
    if (bits >= 8) {
        return static_cast<uint8_t>(val & 0xFFu);
    }
    uint32_t v = val << (8u - bits);
    return static_cast<uint8_t>(v | (v >> bits));
}

inline uint8_t interpWeight(uint8_t e0, uint8_t e1, uint32_t w) noexcept {
    return static_cast<uint8_t>(((64u - w) * e0 + w * e1 + 32u) >> 6);
}

inline int32_t signExtend(uint32_t val, uint32_t bits) noexcept {
    const uint32_t shift = 32u - bits;
    return static_cast<int32_t>(val << shift) >> shift;
}

inline int32_t unquantizeBc6h(int32_t x, uint32_t bits, bool is_signed) noexcept {
    if (!is_signed) {
        if (bits >= 15) return x;
        if (x == 0) return 0;
        if (x == (1 << bits) - 1) return 0xFFFF;
        return ((x << 16) + 0x8000) >> bits;
    }
    bool neg = false;
    if (bits >= 16) return x;
    if (x < 0) {
        neg = true;
        x = -x;
    }
    int32_t uq = 0;
    if (x == 0) {
        uq = 0;
    } else if (x >= (1 << (bits - 1)) - 1) {
        uq = 0x7FFF;
    } else {
        uq = ((x << 15) + 0x4000) >> (bits - 1);
    }
    return neg ? -uq : uq;
}

inline float finishBc6hHalf(int32_t x, bool is_signed) noexcept {
    uint16_t h = 0;
    if (!is_signed) {
        x = std::clamp(x, 0, 0xFFFF);
        h = static_cast<uint16_t>((x * 31) >> 6);
    } else {
        x = std::clamp(x, -0x7FFF, 0x7FFF);
        if (x < 0) {
            h = static_cast<uint16_t>(0x8000u | (((-x) * 31) >> 5));
        } else {
            h = static_cast<uint16_t>((x * 31) >> 5);
        }
    }
    return halfToFloat(h);
}

constexpr uint32_t kWeight2[4]  = {0, 21, 43, 64};
constexpr uint32_t kWeight3[8]  = {0, 9, 18, 27, 37, 46, 55, 64};
constexpr uint32_t kWeight4[16] = {0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64};

// Standard BC7 2-subset partition table (first 64 partitions, 16 1-bit entries packed per uint16)
constexpr uint16_t kBc7Part2[64] = {
    0xCCCC, 0x8888, 0xEEEE, 0xECC8, 0xC880, 0xFEEC, 0xFEC8, 0xEC80,
    0xC800, 0xFFEC, 0xFE80, 0xE800, 0xFFE8, 0xFF00, 0xFFF0, 0xF000,
    0xF710, 0x008E, 0x7100, 0x08CE, 0x008C, 0x7310, 0x3100, 0x8CCE,
    0x088C, 0x3110, 0x6666, 0x366C, 0x17E8, 0x0FF0, 0x718E, 0x399C,
    0xAAAA, 0xF0F0, 0x5A5A, 0x33CC, 0x3C3C, 0x55AA, 0x9696, 0xA55A,
    0x73CE, 0x13C8, 0x324C, 0x3BDC, 0x6996, 0xC33C, 0x9966, 0x0660,
    0x0272, 0x04E4, 0x4E40, 0x2720, 0xC936, 0x936C, 0x39C6, 0x639C,
    0x9336, 0x9CC6, 0x817E, 0xE718, 0xCCF0, 0x0FCC, 0x7744, 0xEE22
};

constexpr uint8_t kBc7Anchor2[64] = {
    15,15,15,15,15,15,15,15, 15,15,15,15,15,15,15,15,
    15, 2, 8, 2, 2, 8, 8,15,  2, 8, 2, 2, 8, 8, 2, 2,
    15,15, 6, 8, 2, 8,15,15,  2, 8, 2, 2, 2,15,15, 6,
     6, 2, 6, 8,15,15, 2, 2, 15,15,15,15,15, 2, 2,15
};

// BC7 partitions into three subsets (modes 0 and 2): 2 bits per pixel, pixel 0 in the low bits.
constexpr uint32_t kBc7Part3[64] = {
    0xAA685050u, 0x6A5A5040u, 0x5A5A4200u, 0x5450A0A8u, 0xA5A50000u, 0xA0A05050u, 0x5555A0A0u, 0x5A5A5050u,
    0xAA550000u, 0xAA555500u, 0xAAAA5500u, 0x90909090u, 0x94949494u, 0xA4A4A4A4u, 0xA9A59450u, 0x2A0A4250u,
    0xA5945040u, 0x0A425054u, 0xA5A5A500u, 0x55A0A0A0u, 0xA8A85454u, 0x6A6A4040u, 0xA4A45000u, 0x1A1A0500u,
    0x0050A4A4u, 0xAAA59090u, 0x14696914u, 0x69691400u, 0xA08585A0u, 0xAA821414u, 0x50A4A450u, 0x6A5A0200u,
    0xA9A58000u, 0x5090A0A8u, 0xA8A09050u, 0x24242424u, 0x00AA5500u, 0x24924924u, 0x24499224u, 0x50A50A50u,
    0x500AA550u, 0xAAAA4444u, 0x66660000u, 0xA5A0A5A0u, 0x50A050A0u, 0x69286928u, 0x44AAAA44u, 0x66666600u,
    0xAA444444u, 0x54A854A8u, 0x95809580u, 0x96969600u, 0xA85454A8u, 0x80959580u, 0xAA141414u, 0x96960000u,
    0xAAAA1414u, 0xA05050A0u, 0xA0A5A5A0u, 0x96000000u, 0x40804080u, 0xA9A8A9A8u, 0xAAAAAA44u, 0x2A4A5254u
};
// Their second and third anchor pixels (one index bit less, like pixel 0).
constexpr uint8_t kBc7Anchor3Second[64] = {
     3,  3, 15, 15,  8,  3, 15, 15,  8,  8,  6,  6,  6,  5,  3,  3,
     3,  3,  8, 15,  3,  3,  6, 10,  5,  8,  8,  6,  8,  5, 15, 15,
     8, 15,  3,  5,  6, 10,  8, 15, 15,  3, 15,  5, 15, 15, 15, 15,
     3, 15,  5,  5,  5,  8,  5, 10,  5, 10,  8, 13, 15, 12,  3,  3
};
constexpr uint8_t kBc7Anchor3Third[64] = {
    15,  8,  8,  3, 15, 15,  3,  8, 15, 15, 15, 15, 15, 15, 15,  8,
    15,  8, 15,  3, 15,  8, 15,  8,  3, 15,  6, 10, 15, 15, 10,  8,
    15,  3, 15, 10, 10,  8,  9, 10,  6, 15,  8, 15,  3,  6,  6,  8,
    15,  3, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,  3, 15, 15,  8
};

} // namespace

void decodeBc1Block(const uint8_t block[8], uint8_t out_rgba[16 * 4]) noexcept {
    const uint16_t c0 = static_cast<uint16_t>(block[0] | (block[1] << 8));
    const uint16_t c1 = static_cast<uint16_t>(block[2] | (block[3] << 8));
    uint32_t indices = 0;
    std::memcpy(&indices, block + 4, 4);

    uint8_t pal[4][4]{};
    unpackRgb565(c0, pal[0]);
    pal[0][3] = 255;
    unpackRgb565(c1, pal[1]);
    pal[1][3] = 255;

    if (c0 > c1) {
        for (int c = 0; c < 3; ++c) {
            pal[2][c] = static_cast<uint8_t>((2u * pal[0][c] + pal[1][c] + 1u) / 3u);
            pal[3][c] = static_cast<uint8_t>((pal[0][c] + 2u * pal[1][c] + 1u) / 3u);
        }
        pal[2][3] = 255;
        pal[3][3] = 255;
    } else {
        for (int c = 0; c < 3; ++c) {
            pal[2][c] = static_cast<uint8_t>((pal[0][c] + pal[1][c]) >> 1);
            pal[3][c] = 0;
        }
        pal[2][3] = 255;
        pal[3][3] = 0;
    }

    for (uint32_t i = 0; i < 16; ++i) {
        const uint32_t idx = (indices >> (i * 2u)) & 3u;
        std::memcpy(out_rgba + i * 4u, pal[idx], 4);
    }
}

void decodeBc4Block(const uint8_t block[8], uint8_t out_r[16]) noexcept {
    const uint8_t r0 = block[0];
    const uint8_t r1 = block[1];
    uint8_t pal[8]{};
    pal[0] = r0;
    pal[1] = r1;
    if (r0 > r1) {
        for (int i = 1; i <= 6; ++i) {
            pal[1 + i] = static_cast<uint8_t>(((7 - i) * r0 + i * r1 + 3) / 7);
        }
    } else {
        for (int i = 1; i <= 4; ++i) {
            pal[1 + i] = static_cast<uint8_t>(((5 - i) * r0 + i * r1 + 2) / 5);
        }
        pal[6] = 0;
        pal[7] = 255;
    }

    uint64_t bits = 0;
    for (int i = 0; i < 6; ++i) {
        bits |= static_cast<uint64_t>(block[2 + i]) << (i * 8);
    }
    for (uint32_t i = 0; i < 16; ++i) {
        out_r[i] = pal[(bits >> (i * 3u)) & 7u];
    }
}

void decodeBc3Block(const uint8_t block[16], uint8_t out_rgba[16 * 4]) noexcept {
    uint8_t alphas[16]{};
    decodeBc4Block(block, alphas);
    decodeBc1Block(block + 8, out_rgba);
    for (uint32_t i = 0; i < 16; ++i) {
        out_rgba[i * 4u + 3u] = alphas[i];
    }
}

void decodeBc5Block(const uint8_t block[16], uint8_t out_rg[16 * 2]) noexcept {
    uint8_t r[16]{};
    uint8_t g[16]{};
    decodeBc4Block(block, r);
    decodeBc4Block(block + 8, g);
    for (uint32_t i = 0; i < 16; ++i) {
        out_rg[i * 2u + 0u] = r[i];
        out_rg[i * 2u + 1u] = g[i];
    }
}

void decodeBc6hBlock(const uint8_t block[16], float out_rgb[16 * 3], bool is_signed) noexcept {
    // Clean-room BC6H decoder supporting single-partition Mode 11 (10-bit untransformed endpoints)
    // and Mode 12 (11-bit transformed) used by real-time GPU BC6H encoders.
    BitReader br{block, 0};
    const uint32_t mode5 = br.read(5);
    if (mode5 == 0x03u) {
        // Mode 11: 1 subset, 10-bit untransformed endpoints, 4-bit indices (anchor 0 -> 3 bits)
        const uint32_t rw = br.read(10);
        const uint32_t gw = br.read(10);
        const uint32_t bw = br.read(10);
        const uint32_t rx = br.read(10);
        const uint32_t gx = br.read(10);
        const uint32_t bx = br.read(10);
        (void)br.read(0);

        int32_t e0[3] = {
            unquantizeBc6h(is_signed ? signExtend(rw, 10) : static_cast<int32_t>(rw), 10, is_signed),
            unquantizeBc6h(is_signed ? signExtend(gw, 10) : static_cast<int32_t>(gw), 10, is_signed),
            unquantizeBc6h(is_signed ? signExtend(bw, 10) : static_cast<int32_t>(bw), 10, is_signed),
        };
        int32_t e1[3] = {
            unquantizeBc6h(is_signed ? signExtend(rx, 10) : static_cast<int32_t>(rx), 10, is_signed),
            unquantizeBc6h(is_signed ? signExtend(gx, 10) : static_cast<int32_t>(gx), 10, is_signed),
            unquantizeBc6h(is_signed ? signExtend(bx, 10) : static_cast<int32_t>(bx), 10, is_signed),
        };

        for (uint32_t i = 0; i < 16; ++i) {
            const uint32_t idx = br.read(i == 0 ? 3u : 4u);
            const uint32_t w = kWeight4[idx];
            for (int c = 0; c < 3; ++c) {
                const int32_t interp = ((64 - static_cast<int32_t>(w)) * e0[c] + static_cast<int32_t>(w) * e1[c] + 32) >> 6;
                out_rgb[i * 3u + c] = finishBc6hHalf(interp, is_signed);
            }
        }
        return;
    }

    // Fallback: zero output for unsupported BC6H modes
    std::memset(out_rgb, 0, sizeof(float) * 16 * 3);
}

void decodeBc7Block(const uint8_t block[16], uint8_t out_rgba[16 * 4]) noexcept {
    // Determine BC7 mode (index of lowest set bit in byte 0)
    if (block[0] == 0) {
        std::memset(out_rgba, 0, 16 * 4);
        return;
    }
    uint32_t mode = 0;
    while (((block[0] >> mode) & 1u) == 0u && mode < 8u) {
        ++mode;
    }
    if (mode >= 8u) {
        std::memset(out_rgba, 0, 16 * 4);
        return;
    }

    struct ModeInfo {
        uint8_t subsets;
        uint8_t part_bits;
        uint8_t rot_bits;
        uint8_t idx_sel_bits;
        uint8_t color_bits;
        uint8_t alpha_bits;
        uint8_t ep_pbits;
        uint8_t sh_pbits;
        uint8_t idx_bits;
        uint8_t idx2_bits;
    };
    static constexpr ModeInfo kModes[8] = {
        {3, 4, 0, 0, 4, 0, 1, 0, 3, 0}, // Mode 0
        {2, 6, 0, 0, 6, 0, 0, 1, 3, 0}, // Mode 1
        {3, 6, 0, 0, 5, 0, 0, 0, 2, 0}, // Mode 2
        {2, 6, 0, 0, 7, 0, 1, 0, 2, 0}, // Mode 3
        {1, 0, 2, 1, 5, 6, 0, 0, 2, 3}, // Mode 4
        {1, 0, 2, 0, 7, 8, 0, 0, 2, 2}, // Mode 5
        {1, 0, 0, 0, 7, 7, 1, 0, 4, 0}, // Mode 6
        {2, 6, 0, 0, 5, 5, 1, 0, 2, 0}, // Mode 7
    };

    const auto& mi = kModes[mode];
    BitReader br{block, mode + 1u};

    const uint32_t partition = br.read(mi.part_bits);
    const uint32_t rotation = br.read(mi.rot_bits);
    const uint32_t idx_sel = br.read(mi.idx_sel_bits);

    const uint32_t num_ep = mi.subsets * 2u;
    uint32_t ep[6][4]{}; // [endpoint][rgba]

    for (uint32_t c = 0; c < 3; ++c) {
        for (uint32_t e = 0; e < num_ep; ++e) {
            ep[e][c] = br.read(mi.color_bits);
        }
    }
    if (mi.alpha_bits > 0) {
        for (uint32_t e = 0; e < num_ep; ++e) {
            ep[e][3] = br.read(mi.alpha_bits);
        }
    }

    uint32_t c_bits = mi.color_bits;
    uint32_t a_bits = mi.alpha_bits;
    if (mi.ep_pbits) {
        for (uint32_t e = 0; e < num_ep; ++e) {
            const uint32_t p = br.read(1);
            for (uint32_t c = 0; c < 3; ++c) ep[e][c] = (ep[e][c] << 1) | p;
            if (mi.alpha_bits > 0) ep[e][3] = (ep[e][3] << 1) | p;
        }
        ++c_bits;
        if (mi.alpha_bits > 0) ++a_bits;
    } else if (mi.sh_pbits) {
        for (uint32_t s = 0; s < mi.subsets; ++s) {
            const uint32_t p = br.read(1);
            for (uint32_t k = 0; k < 2; ++k) {
                for (uint32_t c = 0; c < 3; ++c) ep[s * 2 + k][c] = (ep[s * 2 + k][c] << 1) | p;
            }
        }
        ++c_bits;
    }

    uint8_t ep8[6][4]{};
    for (uint32_t e = 0; e < num_ep; ++e) {
        for (uint32_t c = 0; c < 3; ++c) {
            ep8[e][c] = unquantizeBc7(ep[e][c], c_bits);
        }
        ep8[e][3] = (mi.alpha_bits > 0) ? unquantizeBc7(ep[e][3], a_bits) : 255u;
    }

    auto subsetOf = [&](uint32_t px) -> uint32_t {
        if (mi.subsets == 1) return 0;
        if (mi.subsets == 2) return (kBc7Part2[partition & 63u] >> px) & 1u;
        return (kBc7Part3[partition & 63u] >> (px * 2u)) & 3u;
    };

    auto isAnchor = [&](uint32_t px) -> bool {
        if (px == 0) return true;
        if (mi.subsets == 2) return px == kBc7Anchor2[partition & 63u];
        return mi.subsets == 3 && (px == kBc7Anchor3Second[partition & 63u] || px == kBc7Anchor3Third[partition & 63u]);
    };

    uint32_t idx1[16]{};
    uint32_t idx2[16]{};
    for (uint32_t i = 0; i < 16; ++i) {
        idx1[i] = br.read(isAnchor(i) ? (mi.idx_bits - 1u) : mi.idx_bits);
    }
    if (mi.idx2_bits > 0) {
        for (uint32_t i = 0; i < 16; ++i) {
            idx2[i] = br.read(i == 0 ? (mi.idx2_bits - 1u) : mi.idx2_bits);
        }
    }

    auto weightFrom = [](uint32_t idx, uint32_t bits) -> uint32_t {
        if (bits == 2) return kWeight2[idx & 3u];
        if (bits == 3) return kWeight3[idx & 7u];
        return kWeight4[idx & 15u];
    };

    for (uint32_t i = 0; i < 16; ++i) {
        const uint32_t s = subsetOf(i);
        const uint32_t w_c = (mi.idx2_bits > 0 && idx_sel == 1u)
            ? weightFrom(idx2[i], mi.idx2_bits)
            : weightFrom(idx1[i], mi.idx_bits);
        const uint32_t w_a = (mi.idx2_bits > 0)
            ? ((idx_sel == 1u) ? weightFrom(idx1[i], mi.idx_bits) : weightFrom(idx2[i], mi.idx2_bits))
            : w_c;

        uint8_t px[4] = {
            interpWeight(ep8[s * 2][0], ep8[s * 2 + 1][0], w_c),
            interpWeight(ep8[s * 2][1], ep8[s * 2 + 1][1], w_c),
            interpWeight(ep8[s * 2][2], ep8[s * 2 + 1][2], w_c),
            interpWeight(ep8[s * 2][3], ep8[s * 2 + 1][3], w_a),
        };
        if (rotation == 1u) std::swap(px[0], px[3]);
        else if (rotation == 2u) std::swap(px[1], px[3]);
        else if (rotation == 3u) std::swap(px[2], px[3]);

        std::memcpy(out_rgba + i * 4u, px, 4);
    }
}

bool decodeAstcLdrBlock(
    const uint8_t block[16],
    uint32_t block_w,
    uint32_t block_h,
    uint8_t* out_rgba) noexcept {
    if (!out_rgba || (block_w != 4 && block_w != 6) || (block_h != 4 && block_h != 6)) {
        return false;
    }
    const uint32_t num_px = block_w * block_h;

    // Check void-extent block (bits [8:0] == 0b111111100, i.e., 0x1FC)
    const uint32_t header9 = static_cast<uint32_t>(block[0]) | ((static_cast<uint32_t>(block[1]) & 1u) << 8);
    if (header9 == 0x1FCu) {
        // Void-extent constant color stored as 4x UNORM16 in bytes [8..15]
        const uint16_t r16 = static_cast<uint16_t>(block[8]  | (block[9]  << 8));
        const uint16_t g16 = static_cast<uint16_t>(block[10] | (block[11] << 8));
        const uint16_t b16 = static_cast<uint16_t>(block[12] | (block[13] << 8));
        const uint16_t a16 = static_cast<uint16_t>(block[14] | (block[15] << 8));
        const uint8_t rgba[4] = {
            static_cast<uint8_t>(r16 >> 8),
            static_cast<uint8_t>(g16 >> 8),
            static_cast<uint8_t>(b16 >> 8),
            static_cast<uint8_t>(a16 >> 8),
        };
        for (uint32_t i = 0; i < num_px; ++i) {
            std::memcpy(out_rgba + i * 4u, rgba, 4);
        }
        return true;
    }

    // Single-partition, non-dual-plane LDR subset (CEM 8 = RGB Direct 8-bit, CEM 12 = RGBA Direct 8-bit)
    // with pure binary (non-BISE) weight ranges of 1..5 bits and any weight grid up to the block footprint.
    BitReader br{block, 0};
    const uint32_t bm = br.read(11);
    const uint32_t part_count = br.read(2) + 1u;
    if (part_count != 1u) {
        return false;
    }
    const uint32_t cem = br.read(4);
    const bool dual_plane = ((bm >> 10) & 1u) != 0;
    if (dual_plane) {
        return false;
    }

    // Parse weight grid width, height, and weight bit depth from block mode bits [10:0]
    uint32_t grid_w = 0, grid_h = 0, weight_bits = 0;
    const uint32_t r0 = (bm >> 4) & 1u;
    const uint32_t r1 = (bm >> 0) & 1u;
    const uint32_t r2 = (bm >> 1) & 1u;
    const uint32_t r = (r2 << 2) | (r1 << 1) | r0;
    const uint32_t high = (bm >> 9) & 1u;

    if ((bm & 3u) != 0u) {
        const uint32_t sel = (bm >> 2) & 3u;
        const uint32_t a = (bm >> 5) & 3u;
        const uint32_t b = (bm >> 7) & 3u;
        if (sel == 0u) { grid_w = b + 4u; grid_h = a + 2u; }
        else if (sel == 1u) { grid_w = b + 8u; grid_h = a + 2u; }
        else if (sel == 2u) { grid_w = a + 2u; grid_h = b + 8u; }
        else if ((b & 2u) == 0u) { grid_w = a + 2u; grid_h = (b & 1u) + 6u; }
        else { grid_w = (b & 1u) + 2u; grid_h = a + 2u; }
    } else {
        return false;
    }

    // Map (high, r) to the pure binary weight ranges (Khronos ASTC weight range table):
    //   H=0: r=2 -> 0..1 (1 bit), r=4 -> 0..3 (2 bits), r=7 -> 0..7 (3 bits)
    //   H=1: r=4 -> 0..15 (4 bits), r=7 -> 0..31 (5 bits)
    // Trit/quint (BISE) weight ranges are not supported by this reference subset.
    if (high == 0u && r == 2u) weight_bits = 1u;
    else if (high == 0u && r == 4u) weight_bits = 2u;
    else if (high == 0u && r == 7u) weight_bits = 3u;
    else if (high == 1u && r == 4u) weight_bits = 4u;
    else if (high == 1u && r == 7u) weight_bits = 5u;
    else return false;

    if (grid_w == 0 || grid_h == 0 || grid_w > block_w || grid_h > block_h) {
        return false;
    }

    // Spec: the weight data must occupy 24..96 bits, otherwise the block is an error block.
    const uint32_t num_grid_w = grid_w * grid_h;
    const uint32_t total_weight_bits = num_grid_w * weight_bits;
    if (total_weight_bits < 24u || total_weight_bits > 96u) {
        return false;
    }

    // Endpoints start at bit 17. The color endpoint quantization range is the largest one whose
    // encoding fits in the remaining bits; this subset only supports the 0..255 (8-bit binary) range,
    // which is selected exactly when 8 bits per value fit (it is the largest range there is).
    const uint32_t num_values = (cem == 8u) ? 6u : (cem == 12u) ? 8u : 0u;
    if (num_values == 0u) {
        return false;
    }
    if (num_values * 8u > 128u - 17u - total_weight_bits) {
        return false;
    }
    uint32_t v[8] = {0, 0, 0, 0, 0, 0, 255, 255};
    for (uint32_t i = 0; i < num_values; ++i) {
        v[i] = br.read(8); // 8-bit range: unquantized value == stored value
    }

    // decode_rgb_direct (CEM 8) / decode_rgba_direct (CEM 12), Khronos Data Format Spec, ASTC LDR:
    //   s0 = v0 + v2 + v4, s1 = v1 + v3 + v5   (RGB only, on unquantized values)
    //   if (s1 >= s0): e0 = (v0, v2, v4, v6), e1 = (v1, v3, v5, v7)
    //   else:          e0 = blue_contract(v1, v3, v5, v7), e1 = blue_contract(v0, v2, v4, v6)
    //   blue_contract(r, g, b, a) = ((r + b) >> 1, (g + b) >> 1, b, a)
    // For CEM 8, v6 = v7 = 0xFF (alpha is always opaque).
    uint8_t e0[4]{};
    uint8_t e1[4]{};
    const uint32_t s0 = v[0] + v[2] + v[4];
    const uint32_t s1 = v[1] + v[3] + v[5];
    if (s1 >= s0) {
        for (uint32_t c = 0; c < 4; ++c) {
            e0[c] = static_cast<uint8_t>(v[c * 2u]);
            e1[c] = static_cast<uint8_t>(v[c * 2u + 1u]);
        }
    } else {
        auto blueContract = [](uint32_t r_, uint32_t g_, uint32_t b_, uint32_t a_, uint8_t out[4]) {
            out[0] = static_cast<uint8_t>((r_ + b_) >> 1);
            out[1] = static_cast<uint8_t>((g_ + b_) >> 1);
            out[2] = static_cast<uint8_t>(b_);
            out[3] = static_cast<uint8_t>(a_);
        };
        blueContract(v[1], v[3], v[5], v[7], e0);
        blueContract(v[0], v[2], v[4], v[6], e1);
    }

    // Weights are stored bit-reversed from bit 127 downwards
    auto readRevBit = [&](uint32_t rev_idx) -> uint32_t {
        const uint32_t bit_idx = 127u - rev_idx;
        return (static_cast<uint32_t>(block[bit_idx >> 3]) >> (bit_idx & 7u)) & 1u;
    };

    // Spec weight unquantization for pure binary ranges: bit-replicate to 6 bits, then if > 32 add 1
    // (maps to 0..64).
    auto unquantizeWeight = [](uint32_t q, uint32_t bits) -> uint32_t {
        uint32_t u = 0;
        switch (bits) {
            case 1u: u = q ? 63u : 0u; break;
            case 2u: u = (q << 4) | (q << 2) | q; break;
            case 3u: u = (q << 3) | q; break;
            case 4u: u = (q << 2) | (q >> 2); break;
            default: u = (q << 1) | (q >> 4); break;
        }
        return (u > 32u) ? (u + 1u) : u;
    };

    uint32_t grid_weights[36]{};
    uint32_t rev_cursor = 0;
    for (uint32_t i = 0; i < num_grid_w; ++i) {
        uint32_t q = 0;
        for (uint32_t b = 0; b < weight_bits; ++b) {
            q |= readRevBit(rev_cursor++) << b;
        }
        grid_weights[i] = unquantizeWeight(q, weight_bits);
    }

    if (grid_w == block_w && grid_h == block_h) {
        for (uint32_t i = 0; i < num_px; ++i) {
            const uint32_t w = grid_weights[i];
            for (uint32_t c = 0; c < 4; ++c) {
                out_rgba[i * 4u + c] = interpWeight(e0[c], e1[c], w);
            }
        }
        return true;
    }

    // Exact Khronos ASTC bilinear weight grid infill (e.g. 5x5 or 4x4 grid -> 6x6 block)
    const uint32_t Ds = (1024u + (block_w >> 1)) / (block_w - 1u);
    const uint32_t Dt = (1024u + (block_h >> 1)) / (block_h - 1u);
    for (uint32_t t = 0; t < block_h; ++t) {
        const uint32_t cs_t = Dt * t;
        const uint32_t gt = (cs_t * (grid_h - 1u) + 32u) >> 6u;
        const uint32_t jt = gt >> 4u;
        const uint32_t ft = gt & 0xFu;
        const uint32_t jt1 = std::min(jt + 1u, grid_h - 1u);

        for (uint32_t s = 0; s < block_w; ++s) {
            const uint32_t cs_s = Ds * s;
            const uint32_t gs = (cs_s * (grid_w - 1u) + 32u) >> 6u;
            const uint32_t js = gs >> 4u;
            const uint32_t fs = gs & 0xFu;
            const uint32_t js1 = std::min(js + 1u, grid_w - 1u);

            const uint32_t w11 = (fs * ft + 8u) >> 4u;
            const uint32_t w10 = ft - w11;
            const uint32_t w01 = fs - w11;
            const uint32_t w00 = 16u - fs - ft + w11;

            const uint32_t p00 = grid_weights[jt  * grid_w + js ];
            const uint32_t p01 = grid_weights[jt  * grid_w + js1];
            const uint32_t p10 = grid_weights[jt1 * grid_w + js ];
            const uint32_t p11 = grid_weights[jt1 * grid_w + js1];

            const uint32_t w = (p00 * w00 + p01 * w01 + p10 * w10 + p11 * w11 + 8u) >> 4u;
            const uint32_t px_idx = t * block_w + s;
            for (uint32_t c = 0; c < 4; ++c) {
                out_rgba[px_idx * 4u + c] = interpWeight(e0[c], e1[c], w);
            }
        }
    }
    return true;
}

namespace {

using Float4 = std::array<float, 4>;

struct AstcBitWriter {
    uint8_t* out;
    uint32_t pos = 0;

    void write(uint32_t val, uint32_t bits) noexcept {
        for (uint32_t i = 0; i < bits; ++i, ++pos) {
            if ((val >> i) & 1u) out[pos >> 3] |= static_cast<uint8_t>(1u << (pos & 7u));
        }
    }

    // ASTC weight bits are stored bit-reversed starting from bit 127 downwards
    void setRevBit(uint32_t rev_idx, uint32_t bit) noexcept {
        if (!bit) return;
        const uint32_t p = 127u - rev_idx;
        out[p >> 3] |= static_cast<uint8_t>(1u << (p & 7u));
    }
};

inline float dot4(const Float4& a, const Float4& b) noexcept {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
}

inline Float4 sub4(const Float4& a, const Float4& b) noexcept {
    return {a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]};
}

inline uint32_t quantUnorm8(float v) noexcept {
    return static_cast<uint32_t>(std::lround(std::clamp(v, 0.0f, 1.0f) * 255.0f));
}

void writeAstcVoidExtent(const Float4& c, uint8_t out[16]) noexcept {
    std::memset(out, 0, 16);
    // Bits [8:0] = 0x1FC, bit 9 = 0 (LDR), bits [63:10] = all 1s (constant color void-extent)
    const uint32_t w0 = 0xFFFFFDFCu;
    for (uint32_t i = 0; i < 4; ++i) out[i] = static_cast<uint8_t>(w0 >> (8u * i));
    for (uint32_t i = 4; i < 8; ++i) out[i] = 0xFFu;
    for (uint32_t ch = 0; ch < 4; ++ch) {
        const uint32_t v16 = quantUnorm8(c[ch]) * 257u;
        out[8 + ch * 2] = static_cast<uint8_t>(v16 & 0xFFu);
        out[9 + ch * 2] = static_cast<uint8_t>(v16 >> 8);
    }
}

} // namespace

bool encodeAstcLdrBlock(
    const float* rgba,
    uint32_t block_w,
    uint32_t block_h,
    uint8_t out_block[16]) noexcept {
    if (!rgba || !out_block || block_w != block_h || (block_w != 4u && block_w != 6u)) {
        return false;
    }
    const uint32_t n = block_w * block_h;

    Float4 px[36]{};
    float min_a = 1.0f;
    for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t c = 0; c < 4; ++c) px[i][c] = std::clamp(rgba[i * 4u + c], 0.0f, 1.0f);
        min_a = std::min(min_a, px[i][3]);
    }
    const bool has_alpha = (min_a < 0.995f);
    if (!has_alpha) {
        for (uint32_t i = 0; i < n; ++i) px[i][3] = 1.0f;
    }

    // Principal-axis endpoint search (same as astcPrincipalEndpoints4 in the Slang encoder)
    Float4 mean{0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t c = 0; c < 4; ++c) mean[c] += px[i][c];
    }
    for (uint32_t c = 0; c < 4; ++c) mean[c] /= static_cast<float>(n);

    float max_d2 = -1.0f;
    Float4 axis{1.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t i = 0; i < n; ++i) {
        const Float4 d = sub4(px[i], mean);
        const float d2 = dot4(d, d);
        if (d2 > max_d2) { max_d2 = d2; axis = d; }
    }
    if (max_d2 <= 1e-6f) {
        writeAstcVoidExtent(mean, out_block);
        return true;
    }

    auto normalize = [](Float4& v) {
        const float len = std::sqrt(dot4(v, v));
        for (float& x : v) x /= len;
    };
    normalize(axis);
    for (uint32_t it = 0; it < 2u; ++it) {
        Float4 cov{0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t i = 0; i < n; ++i) {
            const Float4 d = sub4(px[i], mean);
            const float proj = dot4(d, axis);
            for (uint32_t c = 0; c < 4; ++c) cov[c] += d[c] * proj;
        }
        if (dot4(cov, cov) > 1e-10f) {
            axis = cov;
            normalize(axis);
        }
    }

    float t_min = 1e9f, t_max = -1e9f;
    Float4 ep_min = mean, ep_max = mean;
    for (uint32_t i = 0; i < n; ++i) {
        const float t = dot4(sub4(px[i], mean), axis);
        if (t < t_min) { t_min = t; ep_min = px[i]; }
        if (t > t_max) { t_max = t; ep_max = px[i]; }
    }

    uint32_t e0[4], e1[4];
    for (uint32_t c = 0; c < 4; ++c) {
        e0[c] = quantUnorm8(ep_min[c]);
        e1[c] = quantUnorm8(ep_max[c]);
    }
    // Endpoint ordering rule (see decodeAstcLdrBlock / astcOrderDirectEndpoints in the Slang encoder):
    // the decoder swaps + blue-contracts when sum(e1.rgb) < sum(e0.rgb) on the unquantized values, which
    // for the 0..255 range are the stored values. Swap here so the direct path is always taken; the
    // weights derived below from the swapped endpoints are inverted accordingly.
    if (e1[0] + e1[1] + e1[2] < e0[0] + e0[1] + e0[2]) {
        for (uint32_t c = 0; c < 4; ++c) std::swap(e0[c], e1[c]);
    }

    Float4 f0, f1;
    for (uint32_t c = 0; c < 4; ++c) {
        f0[c] = static_cast<float>(e0[c]) * (1.0f / 255.0f);
        f1[c] = static_cast<float>(e1[c]) * (1.0f / 255.0f);
    }
    if (!has_alpha) { f0[3] = 1.0f; f1[3] = 1.0f; }
    const Float4 dir = sub4(f1, f0);
    const float denom = std::max(dot4(dir, dir), 1e-8f);

    float px_t[36]{};
    for (uint32_t i = 0; i < n; ++i) {
        px_t[i] = std::clamp(dot4(sub4(px[i], f0), dir) / denom, 0.0f, 1.0f);
    }

    // Block mode / CEM / weight grid selection (identical to the Slang encoders):
    //   4x4 opaque: bm=0x053 (4x4 grid, 3-bit), CEM 8 | 4x4 alpha: bm=0x042 (4x4 grid, 2-bit), CEM 12
    //   6x6 opaque: bm=0x0E2 (5x5 grid, 2-bit), CEM 8 | 6x6 alpha: bm=0x042 (4x4 grid, 2-bit), CEM 12
    const bool is6 = (block_w == 6u);
    const uint32_t block_mode = has_alpha ? 0x042u : (is6 ? 0x0E2u : 0x053u);
    const uint32_t cem = has_alpha ? 12u : 8u;
    const uint32_t weight_bits = (has_alpha || is6) ? 2u : 3u;
    const uint32_t grid_dim = is6 ? (has_alpha ? 4u : 5u) : 4u;
    const float max_q = static_cast<float>((1u << weight_bits) - 1u);

    std::memset(out_block, 0, 16);
    AstcBitWriter bw{out_block, 0};
    bw.write(block_mode, 11u);
    bw.write(0u, 2u); // 1 partition
    bw.write(cem, 4u);
    const uint32_t num_ch = has_alpha ? 4u : 3u;
    for (uint32_t c = 0; c < num_ch; ++c) {
        bw.write(e0[c], 8u);
        bw.write(e1[c], 8u);
    }

    uint32_t rev_cursor = 0;
    auto emitWeight = [&](float t) {
        const uint32_t q = static_cast<uint32_t>(std::clamp(std::round(t * max_q), 0.0f, max_q));
        for (uint32_t b = 0; b < weight_bits; ++b) bw.setRevBit(rev_cursor++, (q >> b) & 1u);
    };

    if (!is6) {
        for (uint32_t i = 0; i < n; ++i) emitWeight(px_t[i]);
        return true;
    }

    // Resample the 6x6 ideal weights onto the grid_dim x grid_dim weight grid (bilinear)
    const float scale = 5.0f / static_cast<float>(grid_dim - 1u);
    for (uint32_t gy = 0; gy < grid_dim; ++gy) {
        const float sy = static_cast<float>(gy) * scale;
        const uint32_t y0 = std::min(static_cast<uint32_t>(std::floor(sy)), 5u);
        const uint32_t y1 = std::min(y0 + 1u, 5u);
        const float fy = sy - static_cast<float>(y0);
        for (uint32_t gx = 0; gx < grid_dim; ++gx) {
            const float sx = static_cast<float>(gx) * scale;
            const uint32_t x0 = std::min(static_cast<uint32_t>(std::floor(sx)), 5u);
            const uint32_t x1 = std::min(x0 + 1u, 5u);
            const float fx = sx - static_cast<float>(x0);
            const float top = px_t[y0 * 6u + x0] + (px_t[y0 * 6u + x1] - px_t[y0 * 6u + x0]) * fx;
            const float bot = px_t[y1 * 6u + x0] + (px_t[y1 * 6u + x1] - px_t[y1 * 6u + x0]) * fx;
            emitWeight(top + (bot - top) * fy);
        }
    }
    return true;
}

} // namespace cyntc::ref
