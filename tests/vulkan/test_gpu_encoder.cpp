#include <doctest/doctest.h>
#include "../common/edge_quality.hpp"
#include <cyntc/encode/encoder.hpp>

#include <cmath>
#include <iostream>

namespace {

cyntc::FloatImage makeRichMaterialTex(uint32_t w, uint32_t h, float phase) {
    cyntc::FloatImage img{w, h, 4, std::vector<float>(static_cast<size_t>(w) * h * 4)};
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(w);
            const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(h);
            const float r = std::hypot(u - 0.5f, v - 0.5f);
            const float rings = 0.5f + 0.5f * std::sin(18.0f * r + phase);
            const float grid = 0.5f + 0.5f * std::sin(16.0f * u) * std::cos(16.0f * v);
            const size_t idx = (static_cast<size_t>(y) * w + x) * 4;
            img.pixels[idx + 0] = 0.15f + 0.75f * rings * (0.5f + 0.5f * u);
            img.pixels[idx + 1] = 0.10f + 0.80f * grid * (0.5f + 0.5f * v);
            img.pixels[idx + 2] = 0.20f + 0.70f * (1.0f - rings * 0.5f);
            img.pixels[idx + 3] = 0.25f + 0.65f * ((u + v) * 0.5f);
        }
    }
    return img;
}

} // namespace

TEST_CASE("GPU Vulkan/Slang encoder convergence parity with CPU encoder") {
    std::string gpu_name;
    REQUIRE(cyntc::isGpuEncoderAvailable(&gpu_name));

    const auto tex = makeRichMaterialTex(128, 128, 0.0f);

    cyntc::EncodeConfig base_cfg{};
    base_cfg.profile = cyntc::MlpProfile::Tiny32;
    base_cfg.latent_format = cyntc::LatentFormat::Int8Snorm;
    base_cfg.weight_format = cyntc::WeightFormat::Int8PerRow;
    base_cfg.grid0_channels = 8;
    base_cfg.grid1_channels = 8;
    base_cfg.grid0_scale_log2 = 2;
    base_cfg.grid1_scale_log2 = 4;
    base_cfg.pos_encoding_dims = 16;
    base_cfg.max_mips = 2;
    base_cfg.generate_mipmaps = true;
    base_cfg.num_steps = 400;
    base_cfg.batch_size = 4096;
    base_cfg.seed = 42u;
    base_cfg.textures = {{"albedo", {}, 4, cyntc::ColorSpace::SRGB, cyntc::DesktopFormat::BC7, cyntc::ArmFormat::ASTC_4x4}};

    cyntc::EncodeConfig cpu_cfg = base_cfg;
    cpu_cfg.backend = cyntc::EncodeBackend::Cpu;
    cyntc::CntcAsset cpu_asset{};
    const auto cpu_rep = cyntc::encodeTextures(cpu_cfg, {tex}, cpu_asset);
    REQUIRE_MESSAGE(cpu_rep.ok, cpu_rep.error);

    cyntc::EncodeConfig gpu_cfg = base_cfg;
    gpu_cfg.backend = cyntc::EncodeBackend::Gpu;
    cyntc::CntcAsset gpu_asset{};
    const auto gpu_rep = cyntc::encodeTextures(gpu_cfg, {tex}, gpu_asset);
    REQUIRE_MESSAGE(gpu_rep.ok, gpu_rep.error);

    std::cout << "\n[CPU Encoder]\n" << cpu_rep.toHumanSummary();
    std::cout << "\n[GPU Encoder]\n" << gpu_rep.toHumanSummary() << std::endl;

    CHECK(cpu_rep.mip0_metrics_fp32.psnr_db > 25.0);
    CHECK(gpu_rep.mip0_metrics_fp32.psnr_db > 25.0);
    CHECK(gpu_rep.mip0_metrics_dp4a.psnr_db > 23.0);
    // CPU and GPU should converge within ~2.0 dB of each other on the exact same hyperparameters
    CHECK(std::fabs(cpu_rep.mip0_metrics_fp32.psnr_db - gpu_rep.mip0_metrics_fp32.psnr_db) < 2.5);
    CHECK(cpu_rep.cntc_size_bytes == gpu_rep.cntc_size_bytes);
    // Last-step batch loss (reduced on the GPU from the per-workgroup slots): same order as the CPU's.
    CHECK(std::isfinite(gpu_rep.final_loss));
    CHECK(gpu_rep.final_loss > 0.0);
    CHECK(gpu_rep.final_loss < 4.0 * cpu_rep.final_loss + 1e-6);
}

TEST_CASE("GPU Vulkan/Slang encoder with a partial last workgroup") {
    std::string gpu_name;
    REQUIRE(cyntc::isGpuEncoderAvailable(&gpu_name));

    const auto tex = makeRichMaterialTex(64, 64, 0.7f);

    cyntc::EncodeConfig cfg{};
    cfg.backend = cyntc::EncodeBackend::Gpu;
    cfg.profile = cyntc::MlpProfile::Tiny32;
    cfg.latent_format = cyntc::LatentFormat::Int8Snorm;
    cfg.weight_format = cyntc::WeightFormat::Int8PerRow;
    cfg.grid0_channels = 8;
    cfg.grid1_channels = 8;
    cfg.grid0_scale_log2 = 2;
    cfg.grid1_scale_log2 = 4;
    cfg.pos_encoding_dims = 16;
    cfg.max_mips = 1;
    cfg.generate_mipmaps = false;
    cfg.num_steps = 300;
    cfg.batch_size = 1000; // not a multiple of the 32-sample workgroup tile
    cfg.seed = 7u;
    cfg.textures = {{"albedo", {}, 4, cyntc::ColorSpace::SRGB, cyntc::DesktopFormat::BC7, cyntc::ArmFormat::ASTC_4x4}};

    cyntc::CntcAsset asset{};
    const auto rep = cyntc::encodeTextures(cfg, {tex}, asset);
    REQUIRE_MESSAGE(rep.ok, rep.error);
    std::cout << "\n[GPU Encoder, batch 1000]\n" << rep.toHumanSummary() << std::endl;

    CHECK(std::isfinite(rep.final_loss));
    CHECK(rep.final_loss > 0.0);
    CHECK(rep.mip0_metrics_fp32.psnr_db > 25.0);
    CHECK(rep.mip0_metrics_dp4a.psnr_db > 23.0);
}

TEST_CASE("GPU encoder: the left and top borders are as good as the right and bottom ones") {
    REQUIRE(cyntc::isGpuEncoderAvailable(nullptr));
    const auto img = cyntc::test::makeMirroredTexture(64, 64);
    cyntc::CntcAsset asset{};
    const auto rep = cyntc::encodeTextures(cyntc::test::edgeConfig(cyntc::EncodeBackend::Gpu), {img}, asset);
    REQUIRE_MESSAGE(rep.ok, rep.error);
    const auto q = cyntc::test::measureEdges(asset, img);
    MESSAGE("PSNR of the 2-pixel bands: left and top " << q.low_db << " dB, right and bottom " << q.high_db << " dB");
    CHECK(q.low_db > q.high_db - 2.0);
}
