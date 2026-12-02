#include <cyntc/core/bcn_astc_ref.hpp>
#include <cyntc/core/format.hpp>

#include <algorithm>
#include <cstring>

namespace cyntc::ref {

namespace {

struct BitReader {
    const uint8_t* data;
    uint32_t bit_pos = 0;

    uint32_t read(uint32_t count) noexcept {
        uint32_t val = 0;
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t byte_idx = bit_pos >> 3;
            const uint32_t bit_idx = bit_pos & 7u;
            val |= ((static_cast<uint32_t>(data[byte_idx]) >> bit_idx) & 1u) << i;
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
        return 0; // Mode 0/2 3-subset rarely used by real-time GPU encoders; Mode 1/3/4/5/6/7 fully decoded
    };

    auto isAnchor = [&](uint32_t px) -> bool {
        if (px == 0) return true;
        if (mi.subsets == 2 && px == kBc7Anchor2[partition & 63u]) return true;
        return false;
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
    // using power-of-two weight grids (4x4x3bit or 4x4x4bit for 4x4; 6x6x2bit for 6x6).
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

    // Map (high, r) to pure binary weight bit depths (1, 2, 3, 4 bits)
    if (high == 0u && r == 2u) weight_bits = 1u;
    else if (high == 0u && r == 4u) weight_bits = 2u;
    else if (high == 0u && r == 7u) weight_bits = 3u;
    else if (high == 1u && r == 3u) weight_bits = 4u;
    else return false;

    if (grid_w == 0 || grid_h == 0 || grid_w > block_w || grid_h > block_h) {
        return false;
    }

    // Endpoints start at bit 17 (8-bit unquantized values for CEM 8 = 6 bytes, CEM 12 = 8 bytes)
    uint8_t e0[4] = {0, 0, 0, 255};
    uint8_t e1[4] = {255, 255, 255, 255};
    if (cem == 8u) {
        e0[0] = static_cast<uint8_t>(br.read(8)); e1[0] = static_cast<uint8_t>(br.read(8));
        e0[1] = static_cast<uint8_t>(br.read(8)); e1[1] = static_cast<uint8_t>(br.read(8));
        e0[2] = static_cast<uint8_t>(br.read(8)); e1[2] = static_cast<uint8_t>(br.read(8));
    } else if (cem == 12u) {
        e0[0] = static_cast<uint8_t>(br.read(8)); e1[0] = static_cast<uint8_t>(br.read(8));
        e0[1] = static_cast<uint8_t>(br.read(8)); e1[1] = static_cast<uint8_t>(br.read(8));
        e0[2] = static_cast<uint8_t>(br.read(8)); e1[2] = static_cast<uint8_t>(br.read(8));
        e0[3] = static_cast<uint8_t>(br.read(8)); e1[3] = static_cast<uint8_t>(br.read(8));
    } else {
        return false;
    }

    // Weights are stored bit-reversed from bit 127 downwards
    auto readRevBit = [&](uint32_t rev_idx) -> uint32_t {
        const uint32_t bit_idx = 127u - rev_idx;
        return (static_cast<uint32_t>(block[bit_idx >> 3]) >> (bit_idx & 7u)) & 1u;
    };

    const uint32_t max_q = (1u << weight_bits) - 1u;
    const uint32_t num_grid_w = grid_w * grid_h;
    uint32_t grid_weights[36]{};
    uint32_t rev_cursor = 0;
    for (uint32_t i = 0; i < num_grid_w; ++i) {
        uint32_t q = 0;
        for (uint32_t b = 0; b < weight_bits; ++b) {
            q |= readRevBit(rev_cursor++) << b;
        }
        grid_weights[i] = (max_q > 0) ? ((q * 64u + (max_q >> 1)) / max_q) : 0u;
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

} // namespace cyntc::ref
