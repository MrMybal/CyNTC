// Malformed .cntc files and out-of-range encoder inputs must be rejected with an error, never
// crash, read out of bounds or throw (regression tests for the audit's proof-of-concept files).
#include <doctest/doctest.h>
#include <cyntc/core/bc7_hints.hpp>
#include <cyntc/core/container.hpp>
#include <cyntc/core/decoder_cpu.hpp>
#include <cyntc/encode/encoder.hpp>

#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

using namespace cyntc;

namespace {

CntcAsset makeValidAsset() {
    CntcAsset a{};
    a.header.width = 64;
    a.header.height = 64;
    a.header.num_channels = 4;
    CntcTextureDesc t{};
    std::strcpy(t.name, "a");
    t.channel_count = 4;
    a.textures = {t};
    a.grid_header.mlp_id = 0;
    a.grid_header.grid0_channels = 8;
    a.grid_header.grid1_channels = 8;
    a.grid_header.pos_encoding_dims = 16;
    a.mip_grids = {CntcMipGridDesc{16, 16, 0, 16 * 16 * 8, 4, 4, 2048, 4 * 4 * 8}};
    a.latent_data.resize(2048 + 128);
    for (size_t i = 0; i < a.latent_data.size(); ++i) a.latent_data[i] = static_cast<uint8_t>((i / 8) % 16);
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

// Recomputes both CRCs so a forged file reaches the structural checks.
void refreshCrcs(std::vector<uint8_t>& b) {
    CntcFileHeader hdr{};
    std::memcpy(&hdr, b.data(), sizeof hdr);
    const uint64_t table_end = hdr.chunk_table_offset + static_cast<uint64_t>(hdr.num_chunks) * sizeof(CntcChunkEntry);
    if (table_end > b.size()) return;
    if ((hdr.flags & kFileFlagPayloadCrc32) != 0u && hdr.total_file_size <= b.size() && table_end <= hdr.total_file_size) {
        hdr.payload_crc32 = computeCrc32(b.data() + table_end, static_cast<size_t>(hdr.total_file_size - table_end), 0);
    }
    hdr.header_crc32 = 0;
    uint32_t c = computeCrc32(&hdr, sizeof hdr, 0);
    c = computeCrc32(b.data() + hdr.chunk_table_offset, static_cast<size_t>(hdr.num_chunks) * sizeof(CntcChunkEntry), c);
    hdr.header_crc32 = c;
    std::memcpy(b.data(), &hdr, sizeof hdr);
}

std::vector<uint8_t> serializeOk(const CntcAsset& a) {
    std::vector<uint8_t> b;
    REQUIRE(serializeAsset(a, b).ok);
    return b;
}

CntcChunkEntry readEntry(const std::vector<uint8_t>& b, uint32_t i) {
    CntcFileHeader hdr{};
    std::memcpy(&hdr, b.data(), sizeof hdr);
    CntcChunkEntry e{};
    std::memcpy(&e, b.data() + hdr.chunk_table_offset + i * sizeof e, sizeof e);
    return e;
}

void writeEntry(std::vector<uint8_t>& b, uint32_t i, const CntcChunkEntry& e) {
    CntcFileHeader hdr{};
    std::memcpy(&hdr, b.data(), sizeof hdr);
    std::memcpy(b.data() + hdr.chunk_table_offset + i * sizeof e, &e, sizeof e);
}

} // namespace

TEST_CASE("validateAsset rejects grids smaller than their declared dimensions") {
    auto a = makeValidAsset();
    a.mip_grids[0].g0_width = 4096;
    a.mip_grids[0].g0_height = 4096;
    CHECK_FALSE(validateAsset(a).ok);
}

TEST_CASE("validateAsset rejects hidden layers wider than kMaxHiddenDim") {
    auto a = makeValidAsset();
    auto& h = a.mlp_headers[0];
    h.layer_dims[1] = 200;
    h.layer_dims[2] = 200;
    const auto lay = computeMlpPayloadLayout(h);
    h.data_size = lay.total_size;
    a.mlp_payload.assign(lay.total_size, 1);
    std::memcpy(a.mlp_payload.data(), lay.layers.data(), sizeof(lay.layers));
    CHECK_FALSE(validateAsset(a).ok);
}

TEST_CASE("validateAsset rejects layer offsets outside the MLP block and bad texture slices") {
    {
        auto a = makeValidAsset();
        CntcLayerMeta meta{};
        std::memcpy(&meta, a.mlp_payload.data(), sizeof meta);
        meta.weights_offset = 0xFFFFFF00u;
        std::memcpy(a.mlp_payload.data(), &meta, sizeof meta);
        CHECK_FALSE(validateAsset(a).ok);
    }
    {
        auto a = makeValidAsset();
        a.header.num_channels = 8;
        a.textures[0].channel_count = 5; // channel_scale has 4 entries
        CHECK_FALSE(validateAsset(a).ok);
    }
    {
        auto a = makeValidAsset();
        a.grid_header.grid0_scale_log2 = 40;
        CHECK_FALSE(validateAsset(a).ok);
    }
}

TEST_CASE("deserializeAsset rejects a chunk offset that wraps around 2^64") {
    auto b = serializeOk(makeValidAsset());
    auto e = readEntry(b, 3); // LATN
    e.offset = ~0ull - 7ull;
    e.compressed_size = 64;
    e.uncompressed_size = 64;
    writeEntry(b, 3, e);
    refreshCrcs(b);
    CntcAsset l{};
    CHECK_FALSE(deserializeAsset(b.data(), b.size(), l).ok);
}

TEST_CASE("deserializeAsset rejects a compressed chunk declaring a huge uncompressed size") {
    auto a = makeValidAsset();
    a.header.flags |= kFileFlagCompressedChunks;
    auto b = serializeOk(a);
    CntcFileHeader hdr{};
    std::memcpy(&hdr, b.data(), sizeof hdr);
    bool forged = false;
    for (uint32_t i = 0; i < hdr.num_chunks; ++i) {
        auto e = readEntry(b, i);
        if (e.flags & kChunkFlagCompressed) {
            e.uncompressed_size = 1ull << 40;
            writeEntry(b, i, e);
            forged = true;
        }
    }
    REQUIRE(forged);
    refreshCrcs(b);
    CntcAsset l{};
    IoResult r{};
    CHECK_NOTHROW(r = deserializeAsset(b.data(), b.size(), l));
    CHECK_FALSE(r.ok);
}

TEST_CASE("BCH7 tables with a huge entry count or out-of-range entries are rejected") {
    auto a = makeValidAsset();
    OptionalChunk c{};
    c.fourcc = kChunkBch7;
    c.data.assign(64, 0);
    CntcBc7HintsHeader h{};
    h.version = 1;
    h.num_entries = 0x10000000u; // * 16 bytes = 2^32 (used to truncate to 0 in 32 bits)
    std::memcpy(c.data.data(), &h, sizeof h);
    a.extra_chunks.push_back(c);
    Bc7HintsTable t{};
    CHECK_FALSE(extractBc7HintsChunk(a, t));
    CHECK_FALSE(validateAsset(a).ok);

    auto a2 = makeValidAsset();
    Bc7HintsTable bad{};
    bad.entries.push_back({0, 0, 16, 16, 100}); // 256 bytes at offset 100 > 256-byte payload
    bad.payload.assign(256, 0);
    attachBc7HintsChunk(a2, bad);
    CHECK_FALSE(validateAsset(a2).ok);
}

// Same asset with FP16 latents and weights, and an HDR texture.
CntcAsset makeValidFp16Asset() {
    auto a = makeValidAsset();
    a.textures[0].color_space = static_cast<uint8_t>(ColorSpace::HDR_Log);
    a.grid_header.latent_format = static_cast<uint8_t>(LatentFormat::Float16);
    a.mip_grids = {CntcMipGridDesc{16, 16, 0, 16 * 16 * 8 * 2, 4, 4, 4096, 4 * 4 * 8 * 2}};
    const uint16_t half = floatToHalf(0.25f);
    a.latent_data.resize(4096 + 256);
    for (size_t i = 0; i < a.latent_data.size(); i += 2) std::memcpy(a.latent_data.data() + i, &half, 2);
    auto& h = a.mlp_headers[0];
    h.weight_format = static_cast<uint8_t>(WeightFormat::Float16);
    const auto lay = computeMlpPayloadLayout(h);
    h.data_size = lay.total_size;
    a.mlp_payload.assign(lay.total_size, 0);
    std::memcpy(a.mlp_payload.data(), lay.layers.data(), sizeof(lay.layers));
    return a;
}

TEST_CASE("validateAsset rejects values that are not finite or that half floats cannot hold") {
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    auto refused = [](const CntcAsset& a) {
        const auto r = validateAsset(a);
        std::vector<uint8_t> bytes;
        return !r.ok && !r.error.empty() && !serializeAsset(a, bytes).ok;
    };
    auto put = [](std::vector<uint8_t>& dst, size_t offset, auto value) {
        REQUIRE(offset + sizeof value <= dst.size());
        std::memcpy(dst.data() + offset, &value, sizeof value);
    };
    for (const bool fp16 : {false, true}) {
        CAPTURE(fp16);
        const auto good = fp16 ? makeValidFp16Asset() : makeValidAsset();
        REQUIRE(validateAsset(good).ok);
        CntcLayerMeta metas[3]{};
        std::memcpy(metas, good.mlp_payload.data(), sizeof metas);

        for (const float bad : {inf, -inf, nan}) {
            CAPTURE(bad);
            auto a = good; a.textures[0].channel_scale[3] = bad; CHECK(refused(a));
            a = good; a.textures[0].channel_bias[0] = bad;       CHECK(refused(a));
            for (const auto& m : metas) {
                a = good; put(a.mlp_payload, m.scales_offset, bad);     CHECK(refused(a));
                a = good; put(a.mlp_payload, m.biases_offset + 4, bad); CHECK(refused(a));
            }
        }
        // The runtime uploads weights and biases as half floats: beyond 65504 they would be infinite.
        auto a = good; put(a.mlp_payload, metas[1].biases_offset, 65504.0f); CHECK(validateAsset(a).ok);
        a = good; put(a.mlp_payload, metas[1].biases_offset, -70000.0f);     CHECK(refused(a));
        a = good; put(a.mlp_payload, metas[1].scales_offset, 511.0f);        CHECK(validateAsset(a).ok);
        a = good; put(a.mlp_payload, metas[1].scales_offset, 520.0f);        CHECK(refused(a));
        // Unused channels of a texture hold no value to check.
        a = good; a.textures[0].channel_count = 3; a.textures[0].channel_scale[3] = nan; CHECK(validateAsset(a).ok);

        if (fp16) {
            for (const uint16_t bad : {uint16_t{0x7C00}, uint16_t{0xFC00}, uint16_t{0x7E00}, uint16_t{0xFFFF}}) {
                CAPTURE(bad);
                a = good; put(a.mlp_payload, metas[2].weights_offset + 2u * (32u * 16u - 1u), bad); CHECK(refused(a));
                a = good; put(a.latent_data, 0, bad);                 CHECK(refused(a));
                a = good; put(a.latent_data, 4096 + 256 - 2, bad);    CHECK(refused(a));
            }
        }
    }
}

TEST_CASE("Grid offsets off a multiple of 4 and counts that disagree with the header are rejected; HDR saturates") {
    auto a = makeValidAsset(); // Int8 latents: one byte each, but the shaders read words of 4 bytes
    a.latent_data.resize(a.latent_data.size() + 16);
    a.mip_grids[0].g1_byte_offset += 4;
    CHECK(validateAsset(a).ok);
    a.mip_grids[0].g1_byte_offset -= 2;
    CHECK_FALSE(validateAsset(a).ok);

    // An HDR value beyond the range of a float saturates instead of becoming infinite.
    CHECK(std::isfinite(logToHdr(128.0f)));
    CHECK(std::isfinite(logToHdr(hdrToLog(std::numeric_limits<float>::max()))));
    CHECK(logToHdr(1e30f) == logToHdr(127.0f));
    CHECK(logToHdr(hdrToLog(65504.0f)) == doctest::Approx(65504.0f).epsilon(1e-5));

    const auto good = serializeOk(makeValidAsset());
    for (int field = 0; field < 2; ++field) {
        CAPTURE(field);
        auto b = good;
        CntcFileHeader hdr{};
        std::memcpy(&hdr, b.data(), sizeof hdr);
        (field == 0 ? hdr.num_mips : hdr.num_mlps) += 1;
        std::memcpy(b.data(), &hdr, sizeof hdr);
        refreshCrcs(b);
        CntcAsset l{};
        CHECK_FALSE(deserializeAsset(b.data(), b.size(), l).ok);
    }
}

TEST_CASE("Fuzzed .cntc files never crash the parser or the CPU decoder") {
    auto a = makeValidAsset();
    Bc7HintsTable hints{};
    hints.entries.push_back({0, 0, 16, 16, 0});
    hints.payload.assign(256, 3);
    attachBc7HintsChunk(a, hints);
    for (const bool compressed : {false, true}) {
        if (compressed) a.header.flags |= kFileFlagCompressedChunks;
        const auto good = serializeOk(a);
        uint32_t rng = compressed ? 0xC0FFEEu : 0x1234567u;
        auto next = [&]() { rng = rng * 1664525u + 1013904223u; return rng; };
        int accepted = 0, not_finite = 0;
        for (int iter = 0; iter < 3000; ++iter) {
            auto b = good;
            const int flips = 1 + static_cast<int>(next() % 4u);
            for (int f = 0; f < flips; ++f) {
                // Bias towards the header, chunk table and structural chunks.
                const size_t span = (next() % 2u) ? std::min<size_t>(b.size(), 512) : b.size();
                b[next() % span] ^= static_cast<uint8_t>(1u << (next() % 8u));
            }
            if (next() % 8u == 0u) b.resize(next() % b.size());
            if (b.size() >= sizeof(CntcFileHeader)) refreshCrcs(b);
            CntcAsset l{};
            IoResult r{};
            REQUIRE_NOTHROW(r = deserializeAsset(b.data(), b.size(), l));
            if (r.ok) {
                ++accepted;
                std::vector<float> px(l.header.num_channels);
                for (const float uv : {0.0f, 0.37f, 0.999f}) {
                    decodePixelCpu(l, 0, uv, 1.0f - uv, px.data(), CpuDecodePrecision::Int8Dp4a, true);
                    for (const float v : px) not_finite += !std::isfinite(v);
                    decodePixelCpu(l, 0, uv, uv, px.data(), CpuDecodePrecision::Float32, true);
                    for (const float v : px) not_finite += !std::isfinite(v);
                }
            }
        }
        CHECK(not_finite == 0);
        MESSAGE("fuzz (compressed=" << compressed << "): " << accepted << " / 3000 mutated files still valid");
    }
}

TEST_CASE("encodeTextures rejects out-of-range configs and inputs before touching buffers") {
    cyntc::FloatImage img{16, 16, 4, std::vector<float>(16 * 16 * 4, 0.5f)};
    cyntc::EncodeConfig base{};
    base.backend = cyntc::EncodeBackend::Cpu;
    base.num_steps = 2;
    base.batch_size = 64;
    cyntc::CntcAsset asset{};

    int case_id = 0;
    auto expectError = [&](const cyntc::EncodeConfig& cfg, const std::vector<cyntc::FloatImage>& imgs) {
        ++case_id;
        CAPTURE(case_id);
        cyntc::EncodeReport rep{};
        CHECK_NOTHROW(rep = cyntc::encodeTextures(cfg, imgs, asset));
        CHECK_FALSE(rep.ok);
        CHECK_FALSE(rep.error.empty());
    };

    auto c1 = base; c1.grid0_channels = 64;           expectError(c1, {img});
    auto c2 = base; c2.grid1_scale_log2 = 40;         expectError(c2, {img});
    auto c3 = base; c3.max_mips = 99;                 expectError(c3, {img}); // (pos dims are rounded to 8/16 by design)
    auto c4 = base; c4.lr_mlp = std::numeric_limits<float>::quiet_NaN(); expectError(c4, {img});
    auto c5 = base; c5.profile = static_cast<cyntc::MlpProfile>(77); expectError(c5, {img});

    cyntc::FloatImage five{16, 16, 5, std::vector<float>(16 * 16 * 5, 0.5f)};
    expectError(base, {five});
    cyntc::FloatImage short_buf{16, 16, 4, std::vector<float>(10, 0.5f)};
    expectError(base, {short_buf});
    cyntc::FloatImage nan_img = img;
    nan_img.pixels[7] = std::numeric_limits<float>::quiet_NaN();
    expectError(base, {nan_img});

    // Sanity: the base config itself encodes.
    const auto ok = cyntc::encodeTextures(base, {img}, asset);
    CHECK_MESSAGE(ok.ok, ok.error);
}
