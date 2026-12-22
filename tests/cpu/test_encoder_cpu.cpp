#include <doctest/doctest.h>
#include <cyntc/core/bc7_hints.hpp>
#include <cyntc/core/decoder_cpu.hpp>
#include <cyntc/encode/encoder.hpp>

#include <algorithm>
#include <cmath>

namespace {

cyntc::FloatImage makeSyntheticRgba(uint32_t w, uint32_t h) {
    cyntc::FloatImage img{w, h, 4, std::vector<float>(static_cast<size_t>(w) * h * 4)};
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(w);
            const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(h);
            const float ring = 0.5f + 0.5f * std::sin(12.0f * std::hypot(u - 0.5f, v - 0.5f));
            const float wave = 0.5f + 0.5f * std::cos(10.0f * u) * std::sin(10.0f * v);
            const size_t idx = (static_cast<size_t>(y) * w + x) * 4;
            img.pixels[idx + 0] = 0.2f + 0.7f * u * ring;
            img.pixels[idx + 1] = 0.15f + 0.75f * v * wave;
            img.pixels[idx + 2] = 0.25f + 0.65f * (1.0f - u) * ring;
            img.pixels[idx + 3] = 0.5f + 0.5f * wave;
        }
    }
    return img;
}

cyntc::FloatImage makeSyntheticNormalOrm(uint32_t w, uint32_t h) {
    cyntc::FloatImage img{w, h, 4, std::vector<float>(static_cast<size_t>(w) * h * 4)};
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(w);
            const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(h);
            const size_t idx = (static_cast<size_t>(y) * w + x) * 4;
            img.pixels[idx + 0] = 0.5f + 0.35f * std::sin(8.0f * u);
            img.pixels[idx + 1] = 0.5f + 0.35f * std::cos(8.0f * v);
            img.pixels[idx + 2] = 0.2f + 0.6f * ((u + v) * 0.5f); // roughness
            img.pixels[idx + 3] = (u > 0.45f && u < 0.75f) ? 0.9f : 0.1f; // metallic
        }
    }
    return img;
}

} // namespace

TEST_CASE("CPU encoder converges on 4-channel RGBA texture with INT8 QAT") {
    const auto img = makeSyntheticRgba(64, 64);

    cyntc::EncodeConfig cfg{};
    cfg.backend = cyntc::EncodeBackend::Cpu;
    cfg.profile = cyntc::MlpProfile::Tiny32;
    cfg.latent_format = cyntc::LatentFormat::Int8Snorm;
    cfg.weight_format = cyntc::WeightFormat::Int8PerRow;
    cfg.grid0_channels = 8;
    cfg.grid1_channels = 8;
    cfg.grid0_scale_log2 = 2;
    cfg.grid1_scale_log2 = 4;
    cfg.pos_encoding_dims = 16;
    cfg.max_mips = 1;
    cfg.num_steps = 300;
    cfg.batch_size = 1024;
    cfg.textures = {{"albedo", {}, 4, cyntc::ColorSpace::SRGB, cyntc::DesktopFormat::BC7, cyntc::ArmFormat::ASTC_4x4}};

    cyntc::CntcAsset asset{};
    const auto rep = cyntc::encodeTextures(cfg, {img}, asset);
    REQUIRE(rep.ok);
    CHECK((rep.backend_used == cyntc::EncodeBackend::Cpu));
    CHECK(rep.mip0_metrics_fp32.psnr_db > 25.0);
    CHECK(rep.mip0_metrics_fp32.ssim > 0.85);
    // INT8 DP4a QAT should stay close to FP32 quality
    CHECK(rep.mip0_metrics_dp4a.psnr_db > 23.0);

    // FP16 CPU decode matches FP32 closely
    const auto dec_fp32 = cyntc::decodeMipCpu(asset, 0, cyntc::CpuDecodePrecision::Float32, false);
    const auto dec_fp16 = cyntc::decodeMipCpu(asset, 0, cyntc::CpuDecodePrecision::Float16, false);
    const auto fp16_parity = cyntc::computeQualityMetrics(dec_fp32.data(), dec_fp16.data(), 64, 64, 4);
    CHECK(fp16_parity.psnr_db > 50.0);
}

TEST_CASE("CPU encoder gives the same bytes whatever the number of threads") {
    // Below 1024 samples CyNNL sums the network gradients in one chunk: whatever changes with the
    // threads comes from the trainer. The small mips put many samples of a batch in the same cells.
    std::vector<uint8_t> reference;
    for (const uint32_t threads : {1u, 2u, 5u, 16u}) {
        cyntc::EncodeConfig cfg{};
        cfg.backend = cyntc::EncodeBackend::Cpu;
        cfg.num_steps = 60; // the quantized phase is in it
        cfg.batch_size = 1000;
        cfg.max_mips = 0;
        cfg.cpu_threads = threads;
        cfg.textures = {{"t", {}, 4, cyntc::ColorSpace::Linear}};
        cyntc::CntcAsset asset{};
        REQUIRE(cyntc::encodeTextures(cfg, {makeSyntheticRgba(150, 90)}, asset).ok);
        std::vector<uint8_t> bytes;
        REQUIRE(cyntc::serializeAsset(asset, bytes));
        if (reference.empty()) reference = bytes;
        CAPTURE(threads);
        CHECK(bytes == reference);
    }
}

TEST_CASE("CPU encoder handles 8-channel multi-texture PBR material pack with mipmaps") {
    const auto albedo = makeSyntheticRgba(64, 64);
    const auto norm_orm = makeSyntheticNormalOrm(64, 64);

    cyntc::EncodeConfig cfg{};
    cfg.backend = cyntc::EncodeBackend::Cpu;
    cfg.profile = cyntc::MlpProfile::Standard48;
    cfg.latent_format = cyntc::LatentFormat::Int8Snorm;
    cfg.weight_format = cyntc::WeightFormat::Int8PerRow;
    cfg.grid0_channels = 8;
    cfg.grid1_channels = 8;
    cfg.max_mips = 3;
    cfg.generate_mipmaps = true;
    cfg.num_steps = 300;
    cfg.batch_size = 1024;
    cfg.textures = {
        {"albedo", {}, 4, cyntc::ColorSpace::SRGB, cyntc::DesktopFormat::BC7, cyntc::ArmFormat::ASTC_4x4},
        {"normal_orm", {}, 4, cyntc::ColorSpace::Linear, cyntc::DesktopFormat::BC7, cyntc::ArmFormat::ASTC_4x4},
    };

    cyntc::CntcAsset asset{};
    const auto rep = cyntc::encodeTextures(cfg, {albedo, norm_orm}, asset);
    REQUIRE(rep.ok);
    CHECK(asset.header.num_channels == 8);
    CHECK(asset.header.num_textures == 2);
    CHECK(asset.mip_grids.size() == 3);
    CHECK(rep.mip0_metrics_fp32.psnr_db > 24.0);
}

TEST_CASE("Standard48 (hidden width 48) trains and decodes through CyNNL CpuMlp, chunked decode == per-pixel reference") {
    // 96 x 72 = 6912 pixels: more than one 4096-pixel decode chunk, last chunk partial.
    const auto img = makeSyntheticRgba(96, 72);

    cyntc::EncodeConfig cfg{};
    cfg.backend = cyntc::EncodeBackend::Cpu;
    cfg.profile = cyntc::MlpProfile::Standard48;
    cfg.max_mips = 1;
    cfg.num_steps = 200;
    cfg.batch_size = 1024;
    cfg.cpu_threads = 3; // exercises the scoped CyNNL thread pool override
    cfg.textures = {{"albedo", {}, 4, cyntc::ColorSpace::Linear, cyntc::DesktopFormat::BC7, cyntc::ArmFormat::ASTC_4x4}};

    cyntc::CntcAsset asset{};
    const auto rep = cyntc::encodeTextures(cfg, {img}, asset);
    REQUIRE_MESSAGE(rep.ok, rep.error);
    REQUIRE(asset.mlp_headers.size() == 1);
    CHECK(asset.mlp_headers[0].layer_dims[1] == 48);
    CHECK(rep.mip0_metrics_fp32.psnr_db > 24.0);
    CHECK(rep.mip0_metrics_dp4a.psnr_db > 22.0);

    const uint32_t w = asset.header.width;
    const uint32_t h = asset.header.height;
    const uint32_t nc = asset.header.num_channels;
    for (const auto prec : {cyntc::CpuDecodePrecision::Float32, cyntc::CpuDecodePrecision::Float16,
                            cyntc::CpuDecodePrecision::Int8Dp4a}) {
        const auto batched = cyntc::decodeMipCpu(asset, 0, prec, true);
        REQUIRE(batched.size() == static_cast<size_t>(w) * h * nc);
        float max_err = 0.0f;
        std::vector<float> px(nc);
        const float inv_w = 1.0f / static_cast<float>(w); // same UV arithmetic as decodeMipCpu
        const float inv_h = 1.0f / static_cast<float>(h);
        for (uint32_t y = 0; y < h; y += 7) {
            for (uint32_t x = 0; x < w; x += 5) {
                cyntc::decodePixelCpu(asset, 0, (static_cast<float>(x) + 0.5f) * inv_w,
                                      (static_cast<float>(y) + 0.5f) * inv_h, px.data(), prec, true);
                for (uint32_t c = 0; c < nc; ++c) {
                    max_err = std::max(max_err, std::fabs(px[c] - batched[(static_cast<size_t>(y) * w + x) * nc + c]));
                }
            }
        }
        CAPTURE(static_cast<int>(prec));
        CHECK(max_err == 0.0f); // same bits: same arithmetic, same order of the sums
    }
}

TEST_CASE("CPU shared MLP cluster mode trains 1 shared mlp_id across multiple textures") {
    const auto tex0 = makeSyntheticRgba(64, 64);
    const auto tex1 = makeSyntheticNormalOrm(64, 64);

    cyntc::EncodeConfig cfg{};
    cfg.backend = cyntc::EncodeBackend::Cpu;
    cfg.profile = cyntc::MlpProfile::Tiny32;
    cfg.mlp_id = 42u;
    cfg.num_steps = 300;
    cfg.batch_size = 1024;
    cfg.compress_chunks = true;
    cfg.generate_bc7_hints = true;
    cfg.textures = {{"mat", {}, 4, cyntc::ColorSpace::Linear, cyntc::DesktopFormat::BC7, cyntc::ArmFormat::ASTC_4x4}};

    std::vector<cyntc::CntcAsset> assets;
    const auto crep = cyntc::encodeTextureCluster(cfg, {{tex0}, {tex1}}, assets);
    REQUIRE_MESSAGE(crep.ok, crep.error);
    REQUIRE(assets.size() == 2);

    // Both assets must share mlp_id == 42 and have bit-identical MLP weights
    CHECK(assets[0].grid_header.mlp_id == 42u);
    CHECK(assets[1].grid_header.mlp_id == 42u);
    CHECK((assets[0].header.flags & cyntc::kFileFlagSharedMlpBank) != 0u);
    CHECK(assets[0].mlp_payload == assets[1].mlp_payload);
    CHECK(assets[0].latent_data != assets[1].latent_data);
    CHECK(crep.asset_reports[0].mip0_metrics_fp32.psnr_db > 24.0);
    CHECK(crep.asset_reports[1].mip0_metrics_fp32.psnr_db > 24.0);

    // compress_chunks and generate_bc7_hints apply to cluster assets too, and they round-trip.
    for (const auto& a : assets) {
        CHECK((a.header.flags & cyntc::kFileFlagCompressedChunks) != 0u);
        cyntc::Bc7HintsTable hints{};
        REQUIRE(cyntc::extractBc7HintsChunk(a, hints));
        CHECK(hints.entries.size() == 1);
        std::vector<uint8_t> bytes;
        REQUIRE(cyntc::serializeAsset(a, bytes).ok);
        cyntc::CntcAsset back{};
        REQUIRE(cyntc::deserializeAsset(bytes.data(), bytes.size(), back).ok);
        CHECK(back.latent_data == a.latent_data);
    }
}

TEST_CASE("Mip chain filters sRGB in linear light and renormalizes NormalXY normals") {
    // sRGB: a 2x2 checker of black/white must average to linear 0.5, not gamma 0.5.
    cyntc::FloatImage srgb{2, 2, 4, {0, 0, 0, 0,  1, 1, 1, 1,  1, 1, 1, 1,  0, 0, 0, 0}};
    const auto chain = cyntc::generateMipChain(srgb, 2, cyntc::ColorSpace::SRGB);
    REQUIRE(chain.size() == 1); // 2x2 is already <= 4x4
    const auto m1 = cyntc::downsampleMip(srgb, cyntc::ColorSpace::SRGB);
    CHECK(m1.pixels[0] == doctest::Approx(cyntc::linearToSrgb(0.5f)).epsilon(1e-4));
    CHECK(m1.pixels[3] == doctest::Approx(0.5f)); // alpha stays linear

    // NormalXY: two opposite tilted normals average to a unit normal pointing straight up.
    const float t = 0.5f + 0.5f * 0.6f; // X = +0.6
    const float u = 0.5f - 0.5f * 0.6f; // X = -0.6
    cyntc::FloatImage nrm{2, 2, 2, {t, 0.5f,  u, 0.5f,  t, 0.5f,  u, 0.5f}};
    const auto n1 = cyntc::downsampleMip(nrm, cyntc::ColorSpace::NormalXY);
    CHECK(n1.pixels[0] == doctest::Approx(0.5f).epsilon(1e-5));
    CHECK(n1.pixels[1] == doctest::Approx(0.5f).epsilon(1e-5));
    // Same tilt everywhere keeps unit length (a plain average would shrink it to 0.6 * 0.5 + 0.5 anyway,
    // so check a diagonal normal instead).
    const float dx = 0.5f + 0.5f * 0.7071f;
    cyntc::FloatImage diag{2, 2, 2, {dx, 0.5f,  0.5f, dx,  dx, 0.5f,  0.5f, dx}};
    const auto d1 = cyntc::downsampleMip(diag, cyntc::ColorSpace::NormalXY);
    const float x = d1.pixels[0] * 2.0f - 1.0f;
    const float y = d1.pixels[1] * 2.0f - 1.0f;
    const float z = std::sqrt(std::max(0.0f, 1.0f - x * x - y * y));
    CHECK(std::sqrt(x * x + y * y + z * z) == doctest::Approx(1.0f).epsilon(1e-4));
    CHECK(x == doctest::Approx(y).epsilon(1e-4));
}

TEST_CASE("Mips of odd sizes cover the whole image and do not shift") {
    using cyntc::ColorSpace;
    // A box filter: every source texel counts for the part of the target texel it covers.
    const cyntc::FloatImage last{3, 1, 1, {0.0f, 0.0f, 1.0f}};
    CHECK(cyntc::downsampleMip(last, ColorSpace::Linear).pixels[0] == doctest::Approx(1.0f / 3.0f));
    const cyntc::FloatImage column{1, 3, 1, {0.0f, 0.0f, 1.0f}};
    CHECK(cyntc::downsampleMip(column, ColorSpace::Linear).pixels[0] == doctest::Approx(1.0f / 3.0f));
    CHECK(cyntc::downsampleMip(last, ColorSpace::SRGB).pixels[0] == doctest::Approx(cyntc::linearToSrgb(1.0f / 3.0f)));

    // Corner of a 3x3 image, odd on both axes.
    cyntc::FloatImage corner{3, 3, 1, std::vector<float>(9, 0.0f)};
    corner.pixels[8] = 1.0f;
    CHECK(cyntc::downsampleMip(corner, ColorSpace::Linear).pixels[0] == doctest::Approx(1.0f / 9.0f));

    // Normals: the third column (tilted) weighs as much as the two others (straight up).
    const cyntc::FloatImage normals{3, 1, 2, {0.5f, 0.5f, 0.5f, 0.5f, 0.8f, 0.5f}};
    const auto n1 = cyntc::downsampleMip(normals, ColorSpace::NormalXY);
    const float nx = 0.6f, nz = 2.0f + 0.8f;
    CHECK(n1.pixels[0] == doctest::Approx(0.5f + 0.5f * nx / std::hypot(nx, nz)).epsilon(1e-5));

    // A gradient stays in place at every level: texel i of n holds the value at (i + 0.5) / n. The
    // texels cut in two leave a few hundredths of a texel, the same on both sides of the centre.
    for (const uint32_t size : {1023u, 1000u, 517u}) {
        cyntc::FloatImage level{size, 1, 1, std::vector<float>(size)};
        for (uint32_t x = 0; x < size; ++x) level.pixels[x] = (static_cast<float>(x) + 0.5f) / static_cast<float>(size);
        while (level.width > 4u) {
            level = cyntc::downsampleMip(level, ColorSpace::Linear);
            float worst = 0.0f; // in texels of the level
            for (uint32_t x = 0; x < level.width; ++x) {
                const float want = (static_cast<float>(x) + 0.5f) / static_cast<float>(level.width);
                worst = std::max(worst, std::fabs(level.pixels[x] - want) * static_cast<float>(level.width));
            }
            CAPTURE(size);
            CAPTURE(level.width);
            CHECK(worst < 0.05f);
        }
    }

    // A constant image keeps its value.
    const cyntc::FloatImage grey{255, 77, 1, std::vector<float>(255 * 77, 0.3f)};
    for (const float v : cyntc::downsampleMip(grey, ColorSpace::Linear).pixels) REQUIRE(v == doctest::Approx(0.3f).epsilon(1e-6));
}

TEST_CASE("HDR_Log textures are refused with a block format that keeps [0, 1] only") {
    using namespace cyntc;
    const FloatImage hdr{8, 8, 3, std::vector<float>(8 * 8 * 3, 5.0f)};
    EncodeConfig cfg{};
    cfg.backend = EncodeBackend::Cpu;
    cfg.num_steps = 1;
    cfg.batch_size = 64;
    const auto encode = [&](ColorSpace cs, DesktopFormat desktop, ArmFormat arm) {
        cfg.textures = {{"sky", {}, 3, cs, desktop, arm}};
        CntcAsset asset{};
        return encodeTextures(cfg, {hdr}, asset);
    };
    // What a configuration gives when it only says HDR_Log.
    CHECK_FALSE(encode(ColorSpace::HDR_Log, InputTextureSpec{}.desktop_format, InputTextureSpec{}.arm_format).ok);
    for (const auto f : {DesktopFormat::BC1, DesktopFormat::BC3, DesktopFormat::BC4, DesktopFormat::BC5, DesktopFormat::BC7}) {
        const auto rep = encode(ColorSpace::HDR_Log, f, ArmFormat::None);
        CAPTURE(std::string(toString(f)));
        CHECK_FALSE(rep.ok);
        // The message names the texture and the format, and says what to use.
        CHECK(rep.error.find("sky") != std::string::npos);
        CHECK(rep.error.find(std::string(toString(f))) != std::string::npos);
        CHECK(rep.error.find("BC6H") != std::string::npos);
    }
    for (const auto f : {ArmFormat::ASTC_4x4, ArmFormat::ASTC_6x6}) {
        const auto rep = encode(ColorSpace::HDR_Log, DesktopFormat::BC6H, f);
        CHECK_FALSE(rep.ok);
        CHECK(rep.error.find(std::string(toString(f))) != std::string::npos);
    }
    CHECK(encode(ColorSpace::HDR_Log, DesktopFormat::BC6H, ArmFormat::None).ok);
    CHECK(encode(ColorSpace::HDR_Log, DesktopFormat::None, ArmFormat::None).ok); // direct sampling only (Mode A)
    CHECK(encode(ColorSpace::Linear, DesktopFormat::BC7, ArmFormat::ASTC_4x4).ok);
}

TEST_CASE("HDR_Log textures train in log space and every decode path returns linear HDR") {
    const uint32_t w = 64, h = 64;
    cyntc::FloatImage hdr{w, h, 3, std::vector<float>(static_cast<size_t>(w) * h * 3)};
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            const float u = (x + 0.5f) / w, v = (y + 0.5f) / h;
            const size_t i = (static_cast<size_t>(y) * w + x) * 3;
            hdr.pixels[i + 0] = 40.0f * u * u;                 // 0 .. 40
            hdr.pixels[i + 1] = 2.0f + 6.0f * std::sin(6.0f * v) * std::sin(6.0f * v);
            hdr.pixels[i + 2] = 0.05f + 0.5f * u * v;
        }
    }
    cyntc::EncodeConfig cfg{};
    cfg.backend = cyntc::EncodeBackend::Cpu;
    cfg.max_mips = 3;
    cfg.num_steps = 300;
    cfg.batch_size = 1024;
    cfg.textures = {{"sky", {}, 3, cyntc::ColorSpace::HDR_Log, cyntc::DesktopFormat::BC6H, cyntc::ArmFormat::None}};

    cyntc::CntcAsset asset{};
    const auto rep = cyntc::encodeTextures(cfg, {hdr}, asset);
    REQUIRE_MESSAGE(rep.ok, rep.error);
    CHECK(rep.mip0_metrics_fp32.psnr_db > 25.0); // normalized log domain

    // decodeMipCpu (denormalized) returns linear HDR values, compared in the log domain.
    const auto dec = cyntc::decodeMipCpu(asset, 0, cyntc::CpuDecodePrecision::Float32, true);
    REQUIRE(dec.size() == hdr.pixels.size());
    double se = 0.0, max_ref = 0.0, max_dec = 0.0;
    for (size_t i = 0; i < dec.size(); ++i) {
        const double d = cyntc::hdrToLog(dec[i]) - cyntc::hdrToLog(hdr.pixels[i]);
        se += d * d;
        max_ref = std::max<double>(max_ref, hdr.pixels[i]);
        max_dec = std::max<double>(max_dec, dec[i]);
    }
    const double peak = cyntc::hdrToLog(40.0f);
    const double psnr_log = 10.0 * std::log10(peak * peak / (se / static_cast<double>(dec.size())));
    CHECK(psnr_log > 25.0);
    CHECK(max_dec > 0.6 * max_ref); // linear HDR, not the [0, ~5.4] log domain
    CHECK(max_dec < 1.6 * max_ref);

    // decodePixelCpu agrees with decodeMipCpu.
    float px[3];
    cyntc::decodePixelCpu(asset, 0, 0.5f / w, 0.5f / h, px);
    CHECK(px[0] == doctest::Approx(dec[0]).epsilon(1e-3));
}
