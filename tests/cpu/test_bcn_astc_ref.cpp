#include <doctest/doctest.h>
#include <cyntc/core/bc7_hints.hpp>
#include <cyntc/core/bcn_astc_ref.hpp>
#include <cyntc/encode/encoder.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

TEST_CASE("CPU reference BC1 / BC3 / BC4 / BC5 decoders") {
    // BC1: solid red (RGB565 = 0xF800) at c0 and solid blue (0x001F) at c1, alternating indices
    uint8_t bc1[8] = {0x00, 0xF8, 0x1F, 0x00, 0x00, 0x55, 0xAA, 0xFF};
    uint8_t rgba[16 * 4]{};
    cyntc::ref::decodeBc1Block(bc1, rgba);
    CHECK(rgba[0] == 255); // pixel 0 -> index 0 -> red
    CHECK(rgba[1] == 0);
    CHECK(rgba[2] == 0);
    CHECK(rgba[3] == 255);
    CHECK(rgba[4 * 4 + 0] == 0);   // pixel 4 -> index 1 -> blue
    CHECK(rgba[4 * 4 + 2] == 255);

    // BC4: r0=200, r1=60, all indices = 0 -> every pixel == 200
    uint8_t bc4[8] = {200, 60, 0, 0, 0, 0, 0, 0};
    uint8_t r[16]{};
    cyntc::ref::decodeBc4Block(bc4, r);
    for (int i = 0; i < 16; ++i) CHECK(r[i] == 200);

    // BC3: BC4 alpha (200) + BC1 RGB
    uint8_t bc3[16]{};
    std::memcpy(bc3, bc4, 8);
    std::memcpy(bc3 + 8, bc1, 8);
    cyntc::ref::decodeBc3Block(bc3, rgba);
    CHECK(rgba[0] == 255);
    CHECK(rgba[3] == 200);

    // BC5: R=200, G=100
    uint8_t bc5[16]{};
    std::memcpy(bc5, bc4, 8);
    uint8_t bc4_g[8] = {100, 20, 0, 0, 0, 0, 0, 0};
    std::memcpy(bc5 + 8, bc4_g, 8);
    uint8_t rg[16 * 2]{};
    cyntc::ref::decodeBc5Block(bc5, rg);
    CHECK(rg[0] == 200);
    CHECK(rg[1] == 100);
}

TEST_CASE("CPU reference BC7 Mode 6 decoder") {
    // Mode 6: bit 6 set (byte 0 = 0x40), 1 subset, 7-bit RGBA endpoints + 1 p-bit each -> 8-bit exact RGBA!
    // Construct a solid RGBA = (128, 64, 192, 255) block with all 4-bit indices = 0
    uint8_t bc7[16]{};
    auto writeBits = [&](uint32_t& pos, uint32_t val, uint32_t count) {
        for (uint32_t i = 0; i < count; ++i) {
            if ((val >> i) & 1u) {
                bc7[pos >> 3] |= static_cast<uint8_t>(1u << (pos & 7u));
            }
            ++pos;
        }
    };
    uint32_t pos = 0;
    writeBits(pos, 1u << 6, 7); // Mode 6
    writeBits(pos, 64, 7); writeBits(pos, 64, 7); // R0, R1 (<<1 | 0 = 128)
    writeBits(pos, 32, 7); writeBits(pos, 32, 7); // G0, G1 (<<1 | 0 = 64)
    writeBits(pos, 96, 7); writeBits(pos, 96, 7); // B0, B1 (<<1 | 0 = 192)
    writeBits(pos, 127, 7); writeBits(pos, 127, 7); // A0, A1 (<<1 | 1 -> with p=0 => 254)
    writeBits(pos, 0, 1); writeBits(pos, 0, 1); // p0, p1

    uint8_t rgba[16 * 4]{};
    cyntc::ref::decodeBc7Block(bc7, rgba);
    CHECK(rgba[0] == 128);
    CHECK(rgba[1] == 64);
    CHECK(rgba[2] == 192);
    CHECK(rgba[3] == 254);
}

TEST_CASE("CPU reference BC7 decoder: the modes with three subsets (0 and 2)") {
    // Both modes, partition 6 (rows 0022 0022 1111 1111): red, green and blue subsets, whose two endpoints
    // are the colour (index 0) and black (highest index). One pixel of each subset is black.
    const char subset[17] = "0022002211111111";
    for (const uint32_t mode : {0u, 2u}) {
        CAPTURE(mode);
        const uint32_t color_bits = (mode == 0u) ? 4u : 5u, index_bits = (mode == 0u) ? 3u : 2u;
        const uint32_t second = 15u, third = 3u; // anchor pixels of this partition
        const uint32_t black[3] = {5u, 9u, 6u};  // one pixel of subsets 0, 1 and 2
        std::vector<uint8_t> block(16, 0u);      // a heap block: one byte too far is seen by AddressSanitizer
        uint32_t pos = 0;
        auto writeBits = [&](uint32_t val, uint32_t count) {
            for (uint32_t i = 0; i < count; ++i, ++pos) {
                if ((val >> i) & 1u) block[pos >> 3] |= static_cast<uint8_t>(1u << (pos & 7u));
            }
        };
        writeBits(1u << mode, mode + 1u);
        writeBits(6u, (mode == 0u) ? 4u : 6u);
        for (uint32_t c = 0; c < 3u; ++c) {
            for (uint32_t s = 0; s < 3u; ++s) {
                writeBits(s == c ? (1u << color_bits) - 1u : 0u, color_bits); // first endpoint: the colour
                writeBits(0u, color_bits);                                    // second endpoint: black
            }
        }
        if (mode == 0u) {
            for (uint32_t e = 0; e < 6u; ++e) writeBits(0u, 1u);
        }
        for (uint32_t i = 0; i < 16u; ++i) {
            const bool anchor = i == 0u || i == second || i == third;
            const bool dark = i == black[0] || i == black[1] || i == black[2];
            writeBits(dark ? (1u << index_bits) - 1u : 0u, anchor ? index_bits - 1u : index_bits);
        }
        REQUIRE(pos == 128u);

        uint8_t rgba[16 * 4]{};
        cyntc::ref::decodeBc7Block(block.data(), rgba);
        const int full = (mode == 0u) ? 247 : 255; // mode 0: 4 bits and a p-bit of 0
        for (uint32_t i = 0; i < 16u; ++i) {
            CAPTURE(i);
            const bool dark = i == black[0] || i == black[1] || i == black[2];
            for (uint32_t c = 0; c < 3u; ++c) {
                CHECK(static_cast<int>(rgba[i * 4 + c]) == ((!dark && subset[i] - '0' == static_cast<int>(c)) ? full : 0));
            }
            CHECK(rgba[i * 4 + 3] == 255);
        }
    }
}

TEST_CASE("CPU reference ASTC LDR void-extent decoder (4x4 and 6x6)") {
    uint8_t astc[16]{};
    astc[0] = 0xFC; // void-extent marker [8:0] = 0x1FC
    astc[1] = 0xFD;
    astc[2] = 0xFF; astc[3] = 0xFF; astc[4] = 0xFF; astc[5] = 0xFF; astc[6] = 0xFF; astc[7] = 0xFF;
    // Constant color UNORM16: R=0x8080, G=0x4040, B=0xC0C0, A=0xFFFF
    astc[8]  = 0x80; astc[9]  = 0x80;
    astc[10] = 0x40; astc[11] = 0x40;
    astc[12] = 0xC0; astc[13] = 0xC0;
    astc[14] = 0xFF; astc[15] = 0xFF;

    uint8_t out4[16 * 4]{};
    REQUIRE(cyntc::ref::decodeAstcLdrBlock(astc, 4, 4, out4));
    CHECK(out4[0] == 0x80);
    CHECK(out4[1] == 0x40);
    CHECK(out4[2] == 0xC0);
    CHECK(out4[3] == 0xFF);

    uint8_t out6[36 * 4]{};
    REQUIRE(cyntc::ref::decodeAstcLdrBlock(astc, 6, 6, out6));
    CHECK(out6[35 * 4 + 0] == 0x80);
    CHECK(out6[35 * 4 + 2] == 0xC0);
}

namespace {

void astcWriteBits(uint8_t blk[16], uint32_t& pos, uint32_t val, uint32_t count) {
    for (uint32_t i = 0; i < count; ++i, ++pos) {
        if ((val >> i) & 1u) blk[pos >> 3] |= static_cast<uint8_t>(1u << (pos & 7u));
    }
}

uint32_t astcReadBits(const uint8_t blk[16], uint32_t pos, uint32_t count) {
    uint32_t v = 0;
    for (uint32_t i = 0; i < count; ++i, ++pos) v |= ((blk[pos >> 3] >> (pos & 7u)) & 1u) << i;
    return v;
}

// Single-partition 4x4 block, bm=0x042 (4x4 weight grid, 2-bit weights), CEM 8 or CEM 12 at 8-bit endpoints.
// `v` holds the endpoint values in storage order (v0 = R0, v1 = R1, v2 = G0, v3 = G1, ...).
void astcBuild4x4Direct(uint8_t blk[16], uint32_t cem, const uint32_t* v, const uint32_t q[16]) {
    std::memset(blk, 0, 16);
    uint32_t pos = 0;
    astcWriteBits(blk, pos, 0x042u, 11);
    astcWriteBits(blk, pos, 0u, 2);
    astcWriteBits(blk, pos, cem, 4);
    const uint32_t nv = (cem == 12u) ? 8u : 6u;
    for (uint32_t i = 0; i < nv; ++i) astcWriteBits(blk, pos, v[i], 8);
    for (uint32_t i = 0; i < 16; ++i) {
        for (uint32_t b = 0; b < 2; ++b) {
            if ((q[i] >> b) & 1u) {
                const uint32_t p = 127u - (i * 2u + b);
                blk[p >> 3] |= static_cast<uint8_t>(1u << (p & 7u));
            }
        }
    }
}

uint8_t astcLerp8(uint32_t a, uint32_t b, uint32_t w) {
    return static_cast<uint8_t>(((64u - w) * a + w * b + 32u) >> 6);
}

double psnrU8(const std::vector<float>& ref, const std::vector<uint8_t>& dec) {
    double mse = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = static_cast<double>(ref[i]) - static_cast<double>(dec[i]) / 255.0;
        mse += d * d;
    }
    mse /= static_cast<double>(ref.size());
    return (mse <= 1e-12) ? 99.0 : 10.0 * std::log10(1.0 / mse);
}

} // namespace

TEST_CASE("CPU reference ASTC decoder: CEM 8 / CEM 12 endpoint ordering and blue contraction") {
    // Weight per pixel: 0 -> e0, 3 -> e1 (w=64), 1 -> w=21, 2 -> w=43
    uint32_t q[16];
    for (uint32_t i = 0; i < 16; ++i) q[i] = i & 3u;
    const uint32_t wq[4] = {0, 21, 43, 64};

    SUBCASE("CEM 8: sum(e1) < sum(e0) -> swapped + blue-contracted endpoints") {
        // e0 = (200, 100, 60) sum 360, e1 = (40, 20, 80) sum 140 < 360
        const uint32_t v[6] = {200, 40, 100, 20, 60, 80};
        uint8_t blk[16];
        astcBuild4x4Direct(blk, 8u, v, q);
        uint8_t out[16 * 4]{};
        REQUIRE(cyntc::ref::decodeAstcLdrBlock(blk, 4, 4, out));
        // decoded e0 = blue_contract(v1, v3, v5) = ((40+80)>>1, (20+80)>>1, 80) = (60, 50, 80)
        // decoded e1 = blue_contract(v0, v2, v4) = ((200+60)>>1, (100+60)>>1, 60) = (130, 80, 60)
        const uint32_t de0[3] = {60, 50, 80};
        const uint32_t de1[3] = {130, 80, 60};
        for (uint32_t i = 0; i < 16; ++i) {
            for (uint32_t c = 0; c < 3; ++c) {
                CHECK(out[i * 4 + c] == astcLerp8(de0[c], de1[c], wq[q[i]]));
            }
            CHECK(out[i * 4 + 3] == 255);
        }
        CHECK(out[0] == 60);  CHECK(out[1] == 50);  CHECK(out[2] == 80);  // pixel 0: weight 0 -> e0
        CHECK(out[12] == 130); CHECK(out[13] == 80); CHECK(out[14] == 60); // pixel 3: weight 64 -> e1
    }

    SUBCASE("CEM 8: sum(e1) >= sum(e0) (including the tie) -> direct endpoints, no contraction") {
        const uint32_t v_ord[6] = {40, 200, 20, 100, 80, 60};   // sums 140 <= 360
        const uint32_t v_tie[6] = {10, 30, 20, 20, 30, 10};     // sums 60 == 60
        for (const uint32_t* v : {v_ord, v_tie}) {
            uint8_t blk[16];
            astcBuild4x4Direct(blk, 8u, v, q);
            uint8_t out[16 * 4]{};
            REQUIRE(cyntc::ref::decodeAstcLdrBlock(blk, 4, 4, out));
            for (uint32_t i = 0; i < 16; ++i) {
                for (uint32_t c = 0; c < 3; ++c) {
                    CHECK(out[i * 4 + c] == astcLerp8(v[c * 2], v[c * 2 + 1], wq[q[i]]));
                }
            }
        }
    }

    SUBCASE("CEM 12: alpha is swapped with the endpoints but not contracted") {
        // RGB sums 360 / 140 -> swap. A0 = 250, A1 = 30.
        const uint32_t v[8] = {200, 40, 100, 20, 60, 80, 250, 30};
        uint8_t blk[16];
        astcBuild4x4Direct(blk, 12u, v, q);
        uint8_t out[16 * 4]{};
        REQUIRE(cyntc::ref::decodeAstcLdrBlock(blk, 4, 4, out));
        // e0 = blue_contract(v1, v3, v5, v7) = (60, 50, 80, 30); e1 = blue_contract(v0, v2, v4, v6) = (130, 80, 60, 250)
        const uint32_t de0[4] = {60, 50, 80, 30};
        const uint32_t de1[4] = {130, 80, 60, 250};
        for (uint32_t i = 0; i < 16; ++i) {
            for (uint32_t c = 0; c < 4; ++c) {
                CHECK(out[i * 4 + c] == astcLerp8(de0[c], de1[c], wq[q[i]]));
            }
        }
        CHECK(out[3] == 30);
        CHECK(out[15] == 250);
    }
}

TEST_CASE("CPU ASTC encoder: bright-to-dark gradients round-trip through the spec decoder") {
    // 12x12 images (3x3 blocks of 4x4, 2x2 blocks of 6x6) with saturated colour gradients in many
    // directions, bright -> dark and dark -> bright. Blue contraction on these colours would be a large
    // error (R and G pulled towards B), so a wrong endpoint order cannot hide behind a loose threshold.
    const uint32_t W = 12, H = 12;
    struct Dir { float dx, dy; };
    const Dir dirs[] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}, {1, 1}, {-1, -1}, {1, -1}, {-1, 1}};
    const float bright[3] = {0.95f, 0.70f, 0.20f};
    const float dark[3]   = {0.15f, 0.05f, 0.45f};

    uint32_t naive_bad_blocks = 0;
    for (bool with_alpha : {false, true}) {
        for (uint32_t bdim : {4u, 6u}) {
            for (const Dir& d : dirs) {
                std::vector<float> img(W * H * 4);
                for (uint32_t y = 0; y < H; ++y) {
                    for (uint32_t x = 0; x < W; ++x) {
                        // t = 0 at the "bright" corner/edge, 1 at the opposite one
                        const float u = (static_cast<float>(x) + 0.5f) / W;
                        const float v = (static_cast<float>(y) + 0.5f) / H;
                        const float pu = (d.dx >= 0) ? u : 1.0f - u;
                        const float pv = (d.dy >= 0) ? v : 1.0f - v;
                        const float wsum = std::abs(d.dx) + std::abs(d.dy);
                        const float t = (std::abs(d.dx) * pu + std::abs(d.dy) * pv) / wsum;
                        float* p = &img[(y * W + x) * 4];
                        for (uint32_t c = 0; c < 3; ++c) p[c] = bright[c] + (dark[c] - bright[c]) * t;
                        p[3] = with_alpha ? (0.2f + 0.7f * t) : 1.0f; // alpha goes the opposite way
                    }
                }

                std::vector<uint8_t> dec(W * H * 4);
                std::vector<uint8_t> dec_naive(W * H * 4);
                for (uint32_t by = 0; by < H / bdim; ++by) {
                    for (uint32_t bx = 0; bx < W / bdim; ++bx) {
                        std::vector<float> blk_px(bdim * bdim * 4);
                        for (uint32_t py = 0; py < bdim; ++py)
                            for (uint32_t px = 0; px < bdim; ++px)
                                for (uint32_t c = 0; c < 4; ++c)
                                    blk_px[(py * bdim + px) * 4 + c] =
                                        img[((by * bdim + py) * W + bx * bdim + px) * 4 + c];

                        uint8_t blk[16];
                        REQUIRE(cyntc::ref::encodeAstcLdrBlock(blk_px.data(), bdim, bdim, blk));
                        const bool void_extent = (blk[0] == 0xFC && (blk[1] & 1u) == 1u);
                        REQUIRE_FALSE(void_extent);

                        // Encoder invariant: never emits an order that triggers blue contraction.
                        const uint32_t cem = astcReadBits(blk, 13, 4);
                        REQUIRE((cem == 8u || cem == 12u));
                        CHECK(cem == (with_alpha ? 12u : 8u));
                        uint32_t ev[8];
                        const uint32_t nv = (cem == 12u) ? 8u : 6u;
                        for (uint32_t i = 0; i < nv; ++i) ev[i] = astcReadBits(blk, 17 + 8 * i, 8);
                        CHECK(ev[1] + ev[3] + ev[5] >= ev[0] + ev[2] + ev[4]);

                        // "Naive" block = same block with the endpoints in the opposite order and inverted weights
                        // (for binary weights, inverting = flipping every weight bit). This is what an encoder that
                        // ignores the ordering rule emits whenever its endpoint search returns the brighter endpoint
                        // first (about half of the blocks with the pre-fix GPU encoder).
                        uint8_t naive[16];
                        std::memcpy(naive, blk, 16);
                        for (uint32_t i = 0; i < nv; i += 2) {
                            for (uint32_t b = 0; b < 8; ++b) {
                                const uint32_t p0 = 17 + 8 * i + b, p1 = p0 + 8;
                                const uint8_t m0 = static_cast<uint8_t>(1u << (p0 & 7u));
                                const uint8_t m1 = static_cast<uint8_t>(1u << (p1 & 7u));
                                naive[p0 >> 3] = static_cast<uint8_t>((naive[p0 >> 3] & ~m0) | (((ev[i + 1] >> b) & 1u) << (p0 & 7u)));
                                naive[p1 >> 3] = static_cast<uint8_t>((naive[p1 >> 3] & ~m1) | (((ev[i] >> b) & 1u) << (p1 & 7u)));
                            }
                        }
                        const uint32_t grid = (bdim == 6u) ? (with_alpha ? 4u : 5u) : 4u;
                        const uint32_t wbits = (bdim == 4u && !with_alpha) ? 3u : 2u;
                        for (uint32_t r = 0; r < grid * grid * wbits; ++r) {
                            const uint32_t p = 127u - r;
                            naive[p >> 3] ^= static_cast<uint8_t>(1u << (p & 7u));
                        }

                        std::vector<uint8_t> out(bdim * bdim * 4), out_naive(bdim * bdim * 4);
                        REQUIRE(cyntc::ref::decodeAstcLdrBlock(blk, bdim, bdim, out.data()));
                        REQUIRE(cyntc::ref::decodeAstcLdrBlock(naive, bdim, bdim, out_naive.data()));
                        uint32_t max_naive_err = 0;
                        for (uint32_t py = 0; py < bdim; ++py)
                            for (uint32_t px = 0; px < bdim; ++px)
                                for (uint32_t c = 0; c < 4; ++c) {
                                    const size_t di = ((by * bdim + py) * W + bx * bdim + px) * 4 + c;
                                    const size_t si = (py * bdim + px) * 4 + c;
                                    dec[di] = out[si];
                                    dec_naive[di] = out_naive[si];
                                    max_naive_err = std::max<uint32_t>(max_naive_err,
                                        static_cast<uint32_t>(std::abs(int(out[si]) - int(out_naive[si]))));
                                }
                        if (max_naive_err > 16u) ++naive_bad_blocks;
                    }
                }

                const double psnr = psnrU8(img, dec);
                const double psnr_naive = psnrU8(img, dec_naive);
                INFO("ASTC " << bdim << "x" << bdim << std::string(with_alpha ? " RGBA" : " RGB") << " dir=(" << d.dx << "," << d.dy
                     << ") PSNR=" << psnr << " dB, naive endpoint order PSNR=" << psnr_naive << " dB");
                // Thresholds sit ~2.5 dB under the measured values of this simple real-time encoder
                // (2-bit weights on diagonal gradients and the 5x5 / 4x4 grids of 6x6 blocks cost a few dB).
                const double min_psnr = (bdim == 4u) ? (with_alpha ? 32.0 : 40.0) : (with_alpha ? 30.0 : 33.0);
                CHECK(psnr > min_psnr);
                // The naive (pre-fix) ordering decodes through the blue-contract path for these colours.
                CHECK(psnr_naive < psnr - 6.0);
            }
        }
    }
    // The test does exercise the blue-contract path: reversed-order blocks decode to clearly wrong colours.
    CHECK(naive_bad_blocks > 0u);
}

TEST_CASE("CPU BC7 hint generator (BCH7 optional chunk) round-trip") {
    // 16x16 texture with 2 non-collinear RGB gradients split vertically (left: red->yellow, right: blue->cyan)
    // Cannot be represented by a single RGB line (Mode 6), ideal for BC7 Mode 1 partition 0!
    cyntc::FloatImage img{16, 16, 4, std::vector<float>(16 * 16 * 4, 1.0f)};
    for (uint32_t y = 0; y < 16; ++y) {
        const float gy = static_cast<float>(y % 4) / 3.0f;
        for (uint32_t x = 0; x < 16; ++x) {
            const bool right = ((x % 4) >= 2);
            const size_t i = (y * 16 + x) * 4;
            img.pixels[i + 0] = right ? 0.05f : 0.95f;
            img.pixels[i + 1] = right ? (0.1f + 0.85f * gy) : (0.05f + 0.9f * gy);
            img.pixels[i + 2] = right ? 0.95f : 0.05f;
            img.pixels[i + 3] = 1.0f;
        }
    }

    const auto hints = cyntc::computeBc7HintsCpu(img.pixels.data(), 16, 16, 4, 0, 4);
    REQUIRE(hints.size() == 16); // 4x4 blocks
    // Sharp opaque 2-color vertical split should pick Mode 1 (bit 7 set)
    CHECK((hints[0] & 0x80u) != 0u);

    cyntc::EncodeConfig cfg{};
    cfg.backend = cyntc::EncodeBackend::Cpu;
    cfg.profile = cyntc::MlpProfile::Tiny32;
    cfg.num_steps = 80;
    cfg.batch_size = 256;
    cfg.max_mips = 1;
    cfg.generate_bc7_hints = true;
    cfg.textures = {{"albedo", {}, 4, cyntc::ColorSpace::Linear, cyntc::DesktopFormat::BC7, cyntc::ArmFormat::ASTC_4x4}};

    cyntc::CntcAsset asset{};
    const auto rep = cyntc::encodeTextures(cfg, {img}, asset);
    REQUIRE(rep.ok);
    CHECK((asset.header.flags & cyntc::kFileFlagHasBc7Hints) != 0u);

    std::vector<uint8_t> bytes;
    REQUIRE(cyntc::serializeAsset(asset, bytes).ok);
    cyntc::CntcAsset loaded{};
    REQUIRE(cyntc::deserializeAsset(bytes.data(), bytes.size(), loaded).ok);

    cyntc::Bc7HintsTable tbl{};
    REQUIRE(cyntc::extractBc7HintsChunk(loaded, tbl));
    REQUIRE(tbl.find(0, 0) != nullptr);
    CHECK(tbl.find(0, 0)->blocks_x == 4);
    CHECK(tbl.find(0, 0)->blocks_y == 4);
}
