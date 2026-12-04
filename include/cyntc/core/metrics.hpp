#pragma once

#include <cstdint>
#include <vector>

namespace cyntc {

struct QualityMetrics {
    double mse = 0.0;
    double rmse = 0.0;
    double psnr_db = 0.0;
    double ssim = 0.0;
    std::vector<double> channel_psnr_db;
};

// Compute MSE, RMSE, PSNR (peak = 1.0 by default) and SSIM over interleaved [W * H * C] float images.
// SSIM is the standard Wang et al. definition: 11x11 Gaussian window (sigma 1.5), K1 = 0.01, K2 = 0.03,
// valid region only, averaged over all window positions and channels.
QualityMetrics computeQualityMetrics(
    const float* reference,
    const float* test,
    uint32_t width,
    uint32_t height,
    uint32_t channels,
    double peak = 1.0);

} // namespace cyntc
