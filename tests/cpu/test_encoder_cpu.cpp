#include <doctest/doctest.h>
#include <cyntc/core/decoder_cpu.hpp>
#include <cyntc/encode/encoder.hpp>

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
        CHECK(max_err < 1e-4f);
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
}
