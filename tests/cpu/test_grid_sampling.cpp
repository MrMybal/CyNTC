// How the latent grids are read: the cells used near the borders of the texture.
#include <doctest/doctest.h>

#include "../common/edge_quality.hpp"

#include <cyntc/core/container.hpp>
#include <cyntc/core/decoder_cpu.hpp>
#include <cyntc/encode/encoder.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <string>
#include <vector>

using namespace cyntc;

namespace {

using Input = std::array<float, kMaxInDim>;

Input inputAt(const CntcAsset& a, uint32_t mip, float u, float v) {
    Input in{};
    sampleLatentGrids(a, mip, u, v, in.data());
    return in;
}

float latentAt(const CntcAsset& a, uint32_t byte_offset, uint32_t index) {
    REQUIRE(a.grid_header.latent_format == static_cast<uint8_t>(LatentFormat::Int8Snorm));
    return static_cast<float>(static_cast<int8_t>(a.latent_data[byte_offset + index])) * (1.0f / 127.0f);
}

} // namespace

TEST_CASE("The latent grids are continuous up to the borders of the texture") {
    EncodeConfig cfg{};
    cfg.backend = EncodeBackend::Cpu;
    cfg.num_steps = 60;
    cfg.batch_size = 1024;
    cfg.max_mips = 0;
    cfg.textures = {{"t", {}, 3, ColorSpace::Linear}};
    CntcAsset a{};
    const auto rep = encodeTextures(cfg, {test::makeMirroredTexture(48, 80)}, a);
    REQUIRE_MESSAGE(rep.ok, rep.error);

    const uint32_t c0 = a.grid_header.grid0_channels, c1 = a.grid_header.grid1_channels;
    float jump = 0.0f, edge_error = 0.0f;
    for (uint32_t m = 0; m < a.mip_grids.size(); ++m) {
        const auto& mg = a.mip_grids[m];
        // Two points on each side of the centre of the first and of the last cell.
        const auto step = [&](uint32_t cells, bool last, bool along_x, uint32_t first, uint32_t count) {
            const float centre = (last ? static_cast<float>(cells) - 0.5f : 0.5f) / static_cast<float>(cells);
            const float eps = 1e-4f / static_cast<float>(cells);
            const auto p = along_x ? inputAt(a, m, centre - eps, 0.4f) : inputAt(a, m, 0.4f, centre - eps);
            const auto q = along_x ? inputAt(a, m, centre + eps, 0.4f) : inputAt(a, m, 0.4f, centre + eps);
            for (uint32_t c = first; c < first + count; ++c) jump = std::max(jump, std::fabs(p[c] - q[c]));
        };
        for (const bool last : {false, true}) {
            step(mg.g0_width, last, true, 0, c0);
            step(mg.g0_height, last, false, 0, c0);
            step(mg.g1_width, last, true, c0, c1);
            step(mg.g1_height, last, false, c0, c1);
        }
        // Before the centre of the first cell, and after the centre of the last one: the cell itself.
        const auto low = inputAt(a, m, 0.0f, 0.0f);
        const auto high = inputAt(a, m, 1.0f, 1.0f);
        for (uint32_t c = 0; c < c0; ++c) {
            edge_error = std::max(edge_error, std::fabs(low[c] - latentAt(a, mg.g0_byte_offset, c)));
            edge_error = std::max(edge_error, std::fabs(high[c] - latentAt(a, mg.g0_byte_offset,
                (mg.g0_width * mg.g0_height - 1u) * c0 + c)));
        }
    }
    CHECK(jump < 1e-3f);
    CHECK(edge_error < 1e-6f);
}

TEST_CASE("CPU encoder: the left and top borders are as good as the right and bottom ones") {
    const auto img = test::makeMirroredTexture(64, 64);
    CntcAsset a{};
    const auto rep = encodeTextures(test::edgeConfig(EncodeBackend::Cpu), {img}, a);
    REQUIRE_MESSAGE(rep.ok, rep.error);
    const auto q = test::measureEdges(a, img);
    MESSAGE("PSNR of the 2-pixel bands: left and top " << q.low_db << " dB, right and bottom " << q.high_db << " dB");
    CHECK(q.low_db > q.high_db - 2.0);
}

namespace {

// A 1-mip asset whose latents say in which cell they are.
CntcAsset makeCellAsset(uint32_t g0w, uint32_t g0h, uint32_t grid_flags) {
    CntcAsset a{};
    a.header.width = g0w * 4u;
    a.header.height = g0h * 4u;
    a.header.num_channels = 4;
    CntcTextureDesc t{};
    std::strcpy(t.name, "cells");
    t.channel_count = 4;
    a.textures = {t};
    a.grid_header.flags = grid_flags;
    const uint32_t g0 = g0w * g0h * 8u, g1_offset = alignUp(g0);
    a.mip_grids = {CntcMipGridDesc{g0w, g0h, 0, g0, 2, 2, g1_offset, 2 * 2 * 8}};
    a.latent_data.assign(g1_offset + 32u, 0);
    for (uint32_t i = 0; i < g0; ++i) a.latent_data[i] = static_cast<uint8_t>((i / 8u) * 37u + (i % 8u) * 11u);
    for (uint32_t i = 0; i < 32u; ++i) a.latent_data[g1_offset + i] = static_cast<uint8_t>(i * 29u);
    CntcMlpHeader h{};
    h.num_layers = 3;
    h.layer_dims[0] = 32;
    h.layer_dims[1] = 32;
    h.layer_dims[2] = 32;
    h.layer_dims[3] = 16;
    const auto lay = computeMlpPayloadLayout(h);
    h.data_size = lay.total_size;
    a.mlp_headers = {h};
    a.mlp_payload.assign(lay.total_size, 0);
    std::memcpy(a.mlp_payload.data(), lay.layers.data(), sizeof(lay.layers));
    return a;
}

std::vector<uint8_t> toBytes(const CntcAsset& a) {
    std::vector<uint8_t> b;
    const auto r = serializeAsset(a, b);
    REQUIRE_MESSAGE(r.ok, r.error);
    return b;
}

CntcFileHeader headerOf(const std::vector<uint8_t>& b) {
    CntcFileHeader h{};
    REQUIRE(b.size() >= sizeof h);
    std::memcpy(&h, b.data(), sizeof h);
    return h;
}

// Changes the version of a file, and the flags of its latent grids, and makes the CRCs right again.
void forge(std::vector<uint8_t>& b, uint32_t version, uint32_t grid_flags) {
    auto h = headerOf(b);
    for (uint32_t i = 0; i < h.num_chunks; ++i) {
        CntcChunkEntry e{};
        std::memcpy(&e, b.data() + h.chunk_table_offset + i * sizeof e, sizeof e);
        if (e.fourcc == kChunkGrid) {
            std::memcpy(b.data() + e.offset + offsetof(CntcGridHeader, flags), &grid_flags, sizeof grid_flags);
        }
    }
    const size_t table_end = static_cast<size_t>(h.chunk_table_offset) + h.num_chunks * sizeof(CntcChunkEntry);
    h.version = version;
    h.payload_crc32 = computeCrc32(b.data() + table_end, b.size() - table_end, 0);
    h.header_crc32 = 0;
    h.header_crc32 = computeCrc32(b.data() + h.chunk_table_offset, h.num_chunks * sizeof(CntcChunkEntry),
                                  computeCrc32(&h, sizeof h, 0));
    std::memcpy(b.data(), &h, sizeof h);
}

} // namespace

TEST_CASE("Files of format 1 keep their reading rules, new ones are format 2") {
    // The encoder writes format 2.
    EncodeConfig cfg{};
    cfg.backend = EncodeBackend::Cpu;
    cfg.num_steps = 2;
    cfg.batch_size = 64;
    cfg.textures = {{"t", {}, 3, ColorSpace::Linear}};
    CntcAsset encoded{};
    REQUIRE(encodeTextures(cfg, {test::makeMirroredTexture(16, 16)}, encoded).ok);
    CHECK((encoded.grid_header.flags & kGridFlagUnclampedNext) != 0u);
    const auto new_bytes = toBytes(encoded);
    CHECK(headerOf(new_bytes).version == 0x00020000u);
    CntcAsset back{};
    REQUIRE(deserializeAsset(new_bytes.data(), new_bytes.size(), back).ok);
    CHECK(back.grid_header.flags == encoded.grid_header.flags);

    // An asset of format 1: read with the old formula, and saved again byte for byte in format 1.1.
    const auto old_bytes = toBytes(makeCellAsset(6, 5, kGridFlagNone));
    CHECK(headerOf(old_bytes).version == 0x00010001u);
    CntcAsset old{};
    REQUIRE(deserializeAsset(old_bytes.data(), old_bytes.size(), old).ok);
    CHECK(toBytes(old) == old_bytes);
    for (const float u : {0.0f, 0.03f, 0.08f, 0.0834f, 0.4f, 0.93f, 0.99f}) {
        for (const float v : {0.01f, 0.5f, 0.98f}) {
            const float gx = u * 6.0f - 0.5f, gy = v * 5.0f - 0.5f;
            const float tx = gx - std::floor(gx), ty = gy - std::floor(gy);
            const uint32_t x0 = static_cast<uint32_t>(std::clamp(static_cast<int>(std::floor(gx)), 0, 5));
            const uint32_t y0 = static_cast<uint32_t>(std::clamp(static_cast<int>(std::floor(gy)), 0, 4));
            const uint32_t x1 = std::min(x0 + 1u, 5u), y1 = std::min(y0 + 1u, 4u);
            const auto in = inputAt(old, 0, u, v);
            for (uint32_t c = 0; c < 8; ++c) {
                const auto cell = [&](uint32_t x, uint32_t y) { return latentAt(old, 0, (y * 6u + x) * 8u + c); };
                const float want = (1.0f - tx) * (1.0f - ty) * cell(x0, y0) + tx * (1.0f - ty) * cell(x1, y0) +
                                   (1.0f - tx) * ty * cell(x0, y1) + tx * ty * cell(x1, y1);
                REQUIRE(in[c] == want);
            }
        }
    }

    // The field of the flags was reserved in format 1: whatever it holds there means nothing.
    auto forged = old_bytes;
    forge(forged, 0x00010001u, 0xFFFFFFFFu);
    REQUIRE(deserializeAsset(forged.data(), forged.size(), back).ok);
    CHECK(back.grid_header.flags == kGridFlagNone);

    // A flag this version does not know changes how the file must be read: refused, like format 3.
    forged = old_bytes;
    forge(forged, 0x00020000u, 0x80000000u);
    const auto unknown = deserializeAsset(forged.data(), forged.size(), back);
    CHECK_FALSE(unknown.ok);
    CHECK(unknown.error.find("flags") != std::string::npos);
    forged = old_bytes;
    forge(forged, 0x00030000u, kGridFlagNone);
    CHECK_FALSE(deserializeAsset(forged.data(), forged.size(), back).ok);
}
