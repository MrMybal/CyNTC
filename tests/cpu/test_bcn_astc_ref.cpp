#include <doctest/doctest.h>
#include <cyntc/core/bc7_hints.hpp>
#include <cyntc/core/bcn_astc_ref.hpp>
#include <cyntc/encode/encoder.hpp>

#include <cstring>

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
