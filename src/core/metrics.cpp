#include <cyntc/core/metrics.hpp>

#include <cynnl/core/thread_pool.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace cyntc {

namespace {

// Standard SSIM (Wang et al. 2004): 11x11 Gaussian window (sigma 1.5), K1 = 0.01, K2 = 0.03,
// evaluated at every position where the window fits inside the image ("valid" region) and
// averaged over positions and channels. Images smaller than 11 pixels use the largest odd window
// that fits (with the same sigma).
double computeSsim(const float* ref, const float* tst, uint32_t width, uint32_t height,
                   uint32_t channels, double peak) {
    uint32_t k = std::min<uint32_t>(11u, std::min(width, height));
    if ((k % 2u) == 0u) --k;
    if (k == 0u) return 1.0;

    std::array<double, 11> g{};
    double gsum = 0.0;
    const int half = static_cast<int>(k / 2u);
    for (int i = -half; i <= half; ++i) {
        g[static_cast<size_t>(i + half)] = std::exp(-(i * i) / (2.0 * 1.5 * 1.5));
        gsum += g[static_cast<size_t>(i + half)];
    }
    for (uint32_t i = 0; i < k; ++i) g[i] /= gsum;

    const double c1 = (0.01 * peak) * (0.01 * peak);
    const double c2 = (0.03 * peak) * (0.03 * peak);
    const uint32_t out_w = width - k + 1u;
    const uint32_t out_h = height - k + 1u;

    double total = 0.0;
    for (uint32_t c = 0; c < channels; ++c) {
        // Horizontally filtered maps of one input row: mu_x, mu_y, E[x^2], E[y^2], E[xy].
        auto filterRow = [&](uint32_t y, double* dst /* 5 * out_w */) {
            const size_t row = static_cast<size_t>(y) * width;
            for (uint32_t x = 0; x < out_w; ++x) {
                double sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0;
                for (uint32_t t = 0; t < k; ++t) {
                    const size_t idx = (row + x + t) * channels + c;
                    const double a = ref[idx];
                    const double b = tst[idx];
                    const double w = g[t];
                    sx += w * a; sy += w * b;
                    sxx += w * a * a; syy += w * b * b; sxy += w * a * b;
                }
                dst[0 * out_w + x] = sx; dst[1 * out_w + x] = sy;
                dst[2 * out_w + x] = sxx; dst[3 * out_w + x] = syy; dst[4 * out_w + x] = sxy;
            }
        };
        total += cynnl::parallelReduce<double>(out_h, 0.0, [&](uint32_t begin, uint32_t end) {
            // Ring of k horizontally filtered rows, slid down the output rows of this chunk.
            std::vector<double> ring(static_cast<size_t>(k) * 5u * out_w);
            auto slot = [&](uint32_t y) { return ring.data() + static_cast<size_t>(y % k) * 5u * out_w; };
            for (uint32_t y = begin; y < begin + k - 1u; ++y) filterRow(y, slot(y));
            double sum = 0.0;
            for (uint32_t oy = begin; oy < end; ++oy) {
                filterRow(oy + k - 1u, slot(oy + k - 1u));
                for (uint32_t x = 0; x < out_w; ++x) {
                    double m[5] = {0, 0, 0, 0, 0};
                    for (uint32_t t = 0; t < k; ++t) {
                        const double* r = slot(oy + t);
                        for (int q = 0; q < 5; ++q) m[q] += g[t] * r[static_cast<size_t>(q) * out_w + x];
                    }
                    const double mx = m[0], my = m[1];
                    const double vx = m[2] - mx * mx, vy = m[3] - my * my, cxy = m[4] - mx * my;
                    sum += ((2.0 * mx * my + c1) * (2.0 * cxy + c2)) /
                           ((mx * mx + my * my + c1) * (vx + vy + c2));
                }
            }
            return sum;
        }, [](double a, double b) { return a + b; }, 8u);
    }
    return total / (static_cast<double>(out_w) * out_h * channels);
}

} // namespace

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

    qm.ssim = computeSsim(reference, test, width, height, channels, peak);
    return qm;
}

} // namespace cyntc
