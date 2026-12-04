// The GPU BCH7 hint kernel must produce exactly the CPU reference hints (computeBc7HintsCpu).
#include <doctest/doctest.h>
#include <cyntc/core/bc7_hints.hpp>
#include <cyntc/encode/encoder.hpp>

#include <cmath>

TEST_CASE("GPU BC7 hints are byte-identical to the CPU reference for every mip") {
    std::string gpu_name;
    REQUIRE(cyntc::isGpuEncoderAvailable(&gpu_name));

    // Non-multiple-of-4 size exercises partial edge blocks.
    const uint32_t w = 90, h = 70;
    cyntc::FloatImage img{w, h, 4, std::vector<float>(static_cast<size_t>(w) * h * 4)};
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            const float u = (x + 0.5f) / w, v = (y + 0.5f) / h;
            const size_t i = (static_cast<size_t>(y) * w + x) * 4;
            img.pixels[i + 0] = 0.5f + 0.5f * std::sin(23.0f * u + 3.0f * v);
            img.pixels[i + 1] = ((x / 3 + y / 5) % 2) ? 0.9f : 0.1f; // hard edges -> partitioned blocks
            img.pixels[i + 2] = u * v;
            img.pixels[i + 3] = (u > 0.6f) ? 1.0f : 0.3f;
        }
    }

    cyntc::EncodeConfig cfg{};
    cfg.backend = cyntc::EncodeBackend::Gpu;
    cfg.num_steps = 50;
    cfg.max_mips = 3;
    cfg.generate_bc7_hints = true;
    // Linear colour space: the normalized training targets equal the input pixels.
    cfg.textures = {{"tex", {}, 4, cyntc::ColorSpace::Linear, cyntc::DesktopFormat::BC7, cyntc::ArmFormat::ASTC_4x4}};

    cyntc::CntcAsset asset{};
    const auto rep = cyntc::encodeTextures(cfg, {img}, asset);
    REQUIRE_MESSAGE(rep.ok, rep.error);
    REQUIRE((rep.backend_used == cyntc::EncodeBackend::Gpu));

    cyntc::Bc7HintsTable table{};
    REQUIRE(cyntc::extractBc7HintsChunk(asset, table));
    REQUIRE(table.entries.size() == 3);

    cyntc::FloatImage level = img;
    for (uint16_t m = 0; m < 3; ++m) {
        if (m > 0) level = cyntc::downsampleMip(level, cyntc::ColorSpace::Linear);
        const auto* e = table.find(0, m);
        REQUIRE(e != nullptr);
        const auto cpu = cyntc::computeBc7HintsCpu(level.pixels.data(), level.width, level.height, 4, 0, 4);
        REQUIRE(e->blocks_x * e->blocks_y == cpu.size());
        size_t mismatches = 0;
        for (size_t b = 0; b < cpu.size(); ++b) {
            mismatches += (table.payload[e->byte_offset + b] != cpu[b]) ? 1u : 0u;
        }
        CAPTURE(m);
        CHECK(mismatches == 0u);
    }
}
