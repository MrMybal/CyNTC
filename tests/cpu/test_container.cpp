#include <doctest/doctest.h>
#include <cyntc/core/bc7_hints.hpp>
#include <cyntc/core/container.hpp>
#include <cyntc/core/format.hpp>

#include "scratch_dir.hpp"

#include <cstring>
#include <fstream>
#include <iterator>
#include <vector>

TEST_CASE("FP16 deterministic conversion round-trip") {
    const float samples[] = {0.0f, -0.0f, 1.0f, -1.0f, 0.5f, 0.25f, 3.140625f, -12.5f, 0.0009765625f};
    for (float v : samples) {
        const uint16_t h = cyntc::floatToHalf(v);
        const float back = cyntc::halfToFloat(h);
        CHECK(back == doctest::Approx(v).epsilon(1e-3));
    }
}

TEST_CASE("Saving a file never damages the one it replaces") {
    const cyntc::test::ScratchDir dir;
    const auto path = dir.path / cyntc::pathFromUtf8("mat\xC3\xA9riau.cntc"); // "materiau" with an acute accent
    const std::vector<uint8_t> before(200000, uint8_t{0x11}), after(50000, uint8_t{0x22});
    REQUIRE(cyntc::writeFileBytes(path, before.data(), before.size()).ok);

    // A reader that opened the file before the save finds what it opened: the file is replaced, not
    // emptied and filled again. That is also what is left of it when the disk is full or the machine
    // stops during the save.
    std::ifstream reader(path, std::ios::binary);
    REQUIRE(reader.good());
    const auto during = cyntc::writeFileBytes(path, after.data(), after.size());
    const std::vector<char> seen((std::istreambuf_iterator<char>(reader)), std::istreambuf_iterator<char>());
    reader.close();
    REQUIRE(seen.size() == before.size());
    CHECK(std::memcmp(seen.data(), before.data(), before.size()) == 0);

    // Windows refuses to replace a file held open: the save says so and the old file stays.
    std::vector<uint8_t> now;
    REQUIRE(cyntc::readFileBytes(path, now).ok);
    CHECK(now == (during.ok ? after : before));
    if (!during.ok) CHECK(during.error.find(cyntc::pathToUtf8(path)) != std::string::npos);

    REQUIRE(cyntc::writeFileBytes(path, after.data(), after.size()).ok);
    REQUIRE(cyntc::readFileBytes(path, now).ok);
    CHECK(now == after);
    REQUIRE(cyntc::writeFileBytes(path, nullptr, 0).ok); // an empty file is a file
    REQUIRE(cyntc::readFileBytes(path, now).ok);
    CHECK(now.empty());

    // Nothing else is left behind, even after a failure (the target is a folder; the folder is missing).
    std::filesystem::create_directory(dir.path / "folder");
    CHECK_FALSE(cyntc::writeFileBytes(dir.path / "folder", after.data(), after.size()).ok);
    CHECK_FALSE(cyntc::writeFileBytes(dir.path / "missing" / "a.cntc", after.data(), after.size()).ok);
    CHECK(dir.entryCount() == 2u);
}

TEST_CASE("CNTC container binary round-trip, alignment, shared MLP bank, and CRC32 validation") {
    cyntc::CntcAsset asset{};
    asset.header.width = 64;
    asset.header.height = 64;
    asset.header.num_channels = 8;

    cyntc::CntcTextureDesc t0{};
    std::strcpy(t0.name, "albedo");
    t0.first_channel = 0;
    t0.channel_count = 4;
    t0.color_space = static_cast<uint8_t>(cyntc::ColorSpace::SRGB);
    t0.desktop_format = static_cast<uint8_t>(cyntc::DesktopFormat::BC7);
    t0.arm_format = static_cast<uint8_t>(cyntc::ArmFormat::ASTC_4x4);

    cyntc::CntcTextureDesc t1{};
    std::strcpy(t1.name, "normal_orm");
    t1.first_channel = 4;
    t1.channel_count = 4;
    t1.color_space = static_cast<uint8_t>(cyntc::ColorSpace::NormalXY);
    t1.desktop_format = static_cast<uint8_t>(cyntc::DesktopFormat::BC5);
    t1.arm_format = static_cast<uint8_t>(cyntc::ArmFormat::ASTC_6x6);
    asset.textures = {t0, t1};

    asset.grid_header.mlp_id = 7; // Non-zero mlp_id to test indirection
    asset.grid_header.latent_format = static_cast<uint8_t>(cyntc::LatentFormat::Int8Snorm);
    asset.grid_header.grid0_channels = 8;
    asset.grid_header.grid1_channels = 8;
    asset.grid_header.grid0_scale_log2 = 2;
    asset.grid_header.grid1_scale_log2 = 4;
    asset.grid_header.pos_encoding_dims = 16;
    asset.grid_header.num_mips = 2;

    cyntc::CntcMipGridDesc m0{16, 16, 0, 16 * 16 * 8, 4, 4, 2048, 4 * 4 * 8};
    cyntc::CntcMipGridDesc m1{8, 8, 2176, 8 * 8 * 8, 2, 2, 2688, 2 * 2 * 8};
    asset.mip_grids = {m0, m1};
    asset.latent_data.resize(2688 + 32, 0x2Au);

    // Two MLPs in MLPT bank (mlp_id = 0 and mlp_id = 7)
    cyntc::CntcMlpHeader mlp0{};
    mlp0.mlp_id = 0;
    mlp0.profile = static_cast<uint8_t>(cyntc::MlpProfile::Tiny32);
    mlp0.weight_format = static_cast<uint8_t>(cyntc::WeightFormat::Int8PerRow);
    mlp0.activation = static_cast<uint8_t>(cyntc::ActivationType::HardSwish);
    mlp0.num_layers = 3;
    mlp0.layer_dims[0] = 32;
    mlp0.layer_dims[1] = 32;
    mlp0.layer_dims[2] = 32;
    mlp0.layer_dims[3] = 16;
    const auto lay0 = cyntc::computeMlpPayloadLayout(mlp0);
    mlp0.data_offset = 0;
    mlp0.data_size = lay0.total_size;

    cyntc::CntcMlpHeader mlp7 = mlp0;
    mlp7.mlp_id = 7;
    mlp7.data_offset = lay0.total_size;
    mlp7.data_size = lay0.total_size;

    asset.mlp_headers = {mlp0, mlp7};
    asset.mlp_payload.resize(lay0.total_size * 2, 0x11u);
    // Each MLP data block starts with its layer table (validateAsset bounds-checks it)
    for (const uint32_t base : {0u, lay0.total_size}) {
        std::memcpy(asset.mlp_payload.data() + base, lay0.layers.data(), sizeof(lay0.layers));
    }

    // Optional chunks: a real BCH7 table (texture 0, mip 0 = 16 x 16 blocks) and an unknown chunk
    cyntc::Bc7HintsTable hints{};
    hints.entries.push_back({0, 0, 16, 16, 0});
    hints.payload.assign(16 * 16, 0x05u);
    cyntc::attachBc7HintsChunk(asset, hints);
    asset.extra_chunks.push_back({cyntc::makeFourCC('T', 'E', 'S', 'T'), 0, {1, 2, 3, 4, 5, 6, 7, 8}});

    std::vector<uint8_t> bytes;
    const auto ser = cyntc::serializeAsset(asset, bytes);
    REQUIRE(ser.ok);
    CHECK((bytes.size() % 16) == 0);

    cyntc::CntcAsset loaded{};
    const auto des = cyntc::deserializeAsset(bytes.data(), bytes.size(), loaded);
    REQUIRE(des.ok);
    CHECK(loaded.header.width == 64);
    CHECK(loaded.header.height == 64);
    CHECK(loaded.header.num_channels == 8);
    CHECK(loaded.textures.size() == 2);
    CHECK(std::string(loaded.textures[0].name) == "albedo");
    CHECK(loaded.grid_header.mlp_id == 7);
    CHECK(loaded.findMlp(7) != nullptr);
    CHECK(loaded.mip_grids.size() == 2);
    CHECK(loaded.extra_chunks.size() == 2);
    CHECK(loaded.extra_chunks[0].fourcc == cyntc::kChunkBch7);
    cyntc::Bc7HintsTable loaded_hints{};
    REQUIRE(cyntc::extractBc7HintsChunk(loaded, loaded_hints));
    CHECK(loaded_hints.entries.size() == 1);
    CHECK(loaded_hints.payload[0] == 0x05u);

    // Corrupt one latent byte -> payload CRC32 must fail
    {
        auto corrupt = bytes;
        corrupt[static_cast<size_t>(loaded.header.chunk_table_offset) + loaded.header.num_chunks * sizeof(cyntc::CntcChunkEntry) + 40] ^= 0x01u;
        cyntc::CntcAsset tmp{};
        const auto res = cyntc::deserializeAsset(corrupt.data(), corrupt.size(), tmp);
        CHECK_FALSE(res.ok);
    }

    // Corrupt a byte in header -> CRC32 must fail
    bytes[20] ^= 0xFFu;
    cyntc::CntcAsset bad{};
    const auto bad_des = cyntc::deserializeAsset(bytes.data(), bytes.size(), bad);
    CHECK_FALSE(bad_des.ok);

    // Test MIT LZ77 lossless per-chunk compression round-trip
    asset.header.flags |= cyntc::kFileFlagCompressedChunks;
    // Give latent_data a realistic compressible pattern
    for (size_t i = 0; i < asset.latent_data.size(); ++i) {
        asset.latent_data[i] = static_cast<uint8_t>((i / 8u) % 16u);
    }
    std::vector<uint8_t> raw_bytes, comp_bytes;
    asset.header.flags &= ~cyntc::kFileFlagCompressedChunks;
    REQUIRE(cyntc::serializeAsset(asset, raw_bytes).ok);
    asset.header.flags |= cyntc::kFileFlagCompressedChunks;
    REQUIRE(cyntc::serializeAsset(asset, comp_bytes).ok);
    CHECK(comp_bytes.size() < raw_bytes.size());

    cyntc::CntcAsset loaded_comp{};
    REQUIRE(cyntc::deserializeAsset(comp_bytes.data(), comp_bytes.size(), loaded_comp).ok);
    CHECK(loaded_comp.latent_data == asset.latent_data);
    CHECK(loaded_comp.mlp_payload == asset.mlp_payload);
    CHECK(loaded_comp.extra_chunks.size() == 2);
    CHECK(loaded_comp.extra_chunks[0].data == asset.extra_chunks[0].data);
}
