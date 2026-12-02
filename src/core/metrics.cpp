#include <cyntc/core/metrics.hpp>

#include <algorithm>
#include <cmath>

namespace cyntc {

QualityMetrics computeQualityMetrics(
    const float* reference,
    const float* test,
    uint32_t width,
    uint32_t height,
    uint32_t channels,
    double peak) {
    QualityMetrics qm{};
    if (!reference || !test || width == 0 || height == 0 || channels == 0) {
        return qm;
    }

    const size_t num_pixels = static_cast<size_t>(width) * height;
    qm.channel_psnr_db.assign(channels, 0.0);

    std::vector<double> ch_se(channels, 0.0);
    for (size_t i = 0; i < num_pixels; ++i) {
        for (uint32_t c = 0; c < channels; ++c) {
            const double d = static_cast<double>(reference[i * channels + c]) -
                             static_cast<double>(test[i * channels + c]);
            ch_se[c] += d * d;
        }
    }

    double total_se = 0.0;
    for (uint32_t c = 0; c < channels; ++c) {
        total_se += ch_se[c];
        const double ch_mse = ch_se[c] / static_cast<double>(num_pixels);
        qm.channel_psnr_db[c] = (ch_mse <= 1e-12)
            ? 99.99
            : (10.0 * std::log10((peak * peak) / ch_mse));
    }

    qm.mse = total_se / static_cast<double>(num_pixels * channels);
    qm.rmse = std::sqrt(qm.mse);
    qm.psnr_db = (qm.mse <= 1e-12)
        ? 99.99
        : (10.0 * std::log10((peak * peak) / qm.mse));

    // Block-window SSIM (8x8 non-overlapping windows averaged across channels)
    const double c1 = (0.01 * peak) * (0.01 * peak);
    const double c2 = (0.03 * peak) * (0.03 * peak);
    const uint32_t win = std::min<uint32_t>(8u, std::min(width, height));

    double ssim_sum = 0.0;
    uint64_t ssim_count = 0;

    for (uint32_t y0 = 0; y0 + win <= height; y0 += win) {
        for (uint32_t x0 = 0; x0 + win <= width; x0 += win) {
            const double inv_n = 1.0 / static_cast<double>(win * win);
            for (uint32_t c = 0; c < channels; ++c) {
                double mu_x = 0.0, mu_y = 0.0;
                for (uint32_t dy = 0; dy < win; ++dy) {
                    for (uint32_t dx = 0; dx < win; ++dx) {
                        const size_t idx = (static_cast<size_t>(y0 + dy) * width + (x0 + dx)) * channels + c;
                        mu_x += reference[idx];
                        mu_y += test[idx];
                    }
                }
                mu_x *= inv_n;
                mu_y *= inv_n;

                double var_x = 0.0, var_y = 0.0, cov_xy = 0.0;
                for (uint32_t dy = 0; dy < win; ++dy) {
                    for (uint32_t dx = 0; dx < win; ++dx) {
                        const size_t idx = (static_cast<size_t>(y0 + dy) * width + (x0 + dx)) * channels + c;
                        const double vx = reference[idx] - mu_x;
                        const double vy = test[idx] - mu_y;
                        var_x += vx * vx;
                        var_y += vy * vy;
                        cov_xy += vx * vy;
                    }
                }
                var_x *= inv_n;
                var_y *= inv_n;
                cov_xy *= inv_n;

                const double num = (2.0 * mu_x * mu_y + c1) * (2.0 * cov_xy + c2);
                const double den = (mu_x * mu_x + mu_y * mu_y + c1) * (var_x + var_y + c2);
                ssim_sum += num / std::max(den, 1e-12);
                ++ssim_count;
            }
        }
    }
    qm.ssim = (ssim_count > 0) ? (ssim_sum / static_cast<double>(ssim_count)) : 1.0;
    return qm;
}

} // namespace cyntc
