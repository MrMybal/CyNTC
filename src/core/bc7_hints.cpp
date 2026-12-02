#include <cyntc/core/bc7_hints.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <thread>

namespace cyntc {

namespace {

constexpr uint16_t kBc7Part2Cpu[64] = {
    0xCCCC, 0x8888, 0xEEEE, 0xECC8, 0xC880, 0xFEEC, 0xFEC8, 0xEC80,
    0xC800, 0xFFEC, 0xFE80, 0xE800, 0xFFE8, 0xFF00, 0xFFF0, 0xF000,
    0xF710, 0x008E, 0x7100, 0x08CE, 0x008C, 0x7310, 0x3100, 0x8CCE,
    0x088C, 0x3110, 0x6666, 0x366C, 0x17E8, 0x0FF0, 0x718E, 0x399C,
    0xAAAA, 0xF0F0, 0x5A5A, 0x33CC, 0x3C3C, 0x55AA, 0x9696, 0xA55A,
    0x73CE, 0x13C8, 0x324C, 0x3BDC, 0x6996, 0xC33C, 0x9966, 0x0660,
    0x0272, 0x04E4, 0x4E40, 0x2720, 0xC936, 0x936C, 0x39C6, 0x639C,
    0x9336, 0x9CC6, 0x817E, 0xE718, 0xCCF0, 0x0FCC, 0x7744, 0xEE22
};

constexpr float kW4[16] = {
    0.0f/64.0f,  4.0f/64.0f,  9.0f/64.0f, 13.0f/64.0f,
   17.0f/64.0f, 21.0f/64.0f, 26.0f/64.0f, 30.0f/64.0f,
   34.0f/64.0f, 38.0f/64.0f, 43.0f/64.0f, 47.0f/64.0f,
   51.0f/64.0f, 55.0f/64.0f, 60.0f/64.0f, 64.0f/64.0f
};

constexpr float kW3[8] = {
    0.0f/64.0f,  9.0f/64.0f, 18.0f/64.0f, 27.0f/64.0f,
   37.0f/64.0f, 46.0f/64.0f, 55.0f/64.0f, 64.0f/64.0f
};

float evalMode6Mse(const float blk[16][4]) noexcept {
    float mean[4]{};
    for (int i = 0; i < 16; ++i)
        for (int c = 0; c < 4; ++c) mean[c] += std::clamp(blk[i][c], 0.0f, 1.0f);
    for (int c = 0; c < 4; ++c) mean[c] *= (1.0f / 16.0f);

    float axis[4] = {1, 0, 0, 0};
    float max_d2 = -1.0f;
    for (int i = 0; i < 16; ++i) {
        float d2 = 0.0f;
        float d[4]{};
        for (int c = 0; c < 4; ++c) { d[c] = std::clamp(blk[i][c], 0.0f, 1.0f) - mean[c]; d2 += d[c] * d[c]; }
        if (d2 > max_d2) { max_d2 = d2; for (int c = 0; c < 4; ++c) axis[c] = d[c]; }
    }
    float mn[4]{}, mx[4]{};
    for (int c = 0; c < 4; ++c) { mn[c] = mean[c]; mx[c] = mean[c]; }
    if (max_d2 > 1e-8f) {
        float tmin = 1e9f, tmax = -1e9f;
        for (int i = 0; i < 16; ++i) {
            float t = 0.0f;
            for (int c = 0; c < 4; ++c) t += (std::clamp(blk[i][c], 0.0f, 1.0f) - mean[c]) * axis[c];
            if (t < tmin) { tmin = t; for (int c = 0; c < 4; ++c) mn[c] = std::clamp(blk[i][c], 0.0f, 1.0f); }
            if (t > tmax) { tmax = t; for (int c = 0; c < 4; ++c) mx[c] = std::clamp(blk[i][c], 0.0f, 1.0f); }
        }
    }
    float dir[4]{};
    float denom = 0.0f;
    for (int c = 0; c < 4; ++c) {
        dir[c] = mx[c] - mn[c];
        denom += dir[c] * dir[c];
    }
    float mse = 0.0f;
    for (int i = 0; i < 16; ++i) {
        int k = 0;
        if (denom > 1e-8f) {
            float dotp = 0.0f;
            for (int c = 0; c < 4; ++c) dotp += (std::clamp(blk[i][c], 0.0f, 1.0f) - mn[c]) * dir[c];
            k = std::clamp(static_cast<int>(std::lrintf((dotp / denom) * 15.0f)), 0, 15);
        }
        const float w = kW4[k];
        for (int c = 0; c < 4; ++c) {
            const float rec = mn[c] + w * dir[c];
            const float d = std::clamp(blk[i][c], 0.0f, 1.0f) - rec;
            mse += d * d;
        }
    }
    return mse;
}

float evalMode1Mse(const float blk[16][4], uint32_t part) noexcept {
    const uint16_t mask = kBc7Part2Cpu[part & 63u];
    float mean[2][3]{};
    float cnt[2]{};
    for (int i = 0; i < 16; ++i) {
        const int s = (mask >> i) & 1;
        for (int c = 0; c < 3; ++c) mean[s][c] += std::clamp(blk[i][c], 0.0f, 1.0f);
        cnt[s] += 1.0f;
    }
    for (int s = 0; s < 2; ++s)
        for (int c = 0; c < 3; ++c) mean[s][c] /= std::max(cnt[s], 1.0f);

    float mn[2][3]{}, mx[2][3]{};
    for (int s = 0; s < 2; ++s) {
        for (int c = 0; c < 3; ++c) { mn[s][c] = mean[s][c]; mx[s][c] = mean[s][c]; }
        float axis[3] = {1, 0, 0};
        float max_d2 = -1.0f;
        for (int i = 0; i < 16; ++i) {
            if (((mask >> i) & 1) != s) continue;
            float d2 = 0.0f, d[3]{};
            for (int c = 0; c < 3; ++c) { d[c] = std::clamp(blk[i][c], 0.0f, 1.0f) - mean[s][c]; d2 += d[c] * d[c]; }
            if (d2 > max_d2) { max_d2 = d2; for (int c = 0; c < 3; ++c) axis[c] = d[c]; }
        }
        if (max_d2 > 1e-8f) {
            float tmin = 1e9f, tmax = -1e9f;
            for (int i = 0; i < 16; ++i) {
                if (((mask >> i) & 1) != s) continue;
                float t = 0.0f;
                for (int c = 0; c < 3; ++c) t += (std::clamp(blk[i][c], 0.0f, 1.0f) - mean[s][c]) * axis[c];
                if (t < tmin) { tmin = t; for (int c = 0; c < 3; ++c) mn[s][c] = std::clamp(blk[i][c], 0.0f, 1.0f); }
                if (t > tmax) { tmax = t; for (int c = 0; c < 3; ++c) mx[s][c] = std::clamp(blk[i][c], 0.0f, 1.0f); }
            }
        }
    }
    float dir[2][3]{};
    float denom[2]{};
    for (int s = 0; s < 2; ++s) {
        for (int c = 0; c < 3; ++c) {
            dir[s][c] = mx[s][c] - mn[s][c];
            denom[s] += dir[s][c] * dir[s][c];
        }
    }
    float mse = 0.0f;
    for (int i = 0; i < 16; ++i) {
        const int s = (mask >> i) & 1;
        int k = 0;
        if (denom[s] > 1e-8f) {
            float dotp = 0.0f;
            for (int c = 0; c < 3; ++c) dotp += (std::clamp(blk[i][c], 0.0f, 1.0f) - mn[s][c]) * dir[s][c];
            k = std::clamp(static_cast<int>(std::lrintf((dotp / denom[s]) * 7.0f)), 0, 7);
        }
        const float w = kW3[k];
        for (int c = 0; c < 3; ++c) {
            const float rec = mn[s][c] + w * dir[s][c];
            const float d = std::clamp(blk[i][c], 0.0f, 1.0f) - rec;
            mse += d * d;
        }
        const float da = std::clamp(blk[i][3], 0.0f, 1.0f) - 1.0f;
        mse += da * da;
    }
    return mse;
}

} // namespace

const CntcBc7HintEntry* Bc7HintsTable::find(uint16_t texture_index, uint16_t mip_level) const noexcept {
    for (const auto& e : entries) {
        if (e.texture_index == texture_index && e.mip_level == mip_level) {
            return &e;
        }
    }
    return nullptr;
}

void attachBc7HintsChunk(CntcAsset& asset, const Bc7HintsTable& table) {
    // Remove any existing BCH7 chunk
    asset.extra_chunks.erase(
        std::remove_if(asset.extra_chunks.begin(), asset.extra_chunks.end(),
                       [](const OptionalChunk& c) { return c.fourcc == kChunkBch7; }),
        asset.extra_chunks.end());

    CntcBc7HintsHeader hdr{};
    hdr.version = 1;
    hdr.num_entries = static_cast<uint32_t>(table.entries.size());

    const size_t entries_bytes = table.entries.size() * sizeof(CntcBc7HintEntry);
    const size_t payload_offset = alignUp(static_cast<uint32_t>(sizeof(hdr) + entries_bytes), kSectionAlign);

    OptionalChunk chunk{};
    chunk.fourcc = kChunkBch7;
    chunk.flags = 0;
    chunk.data.assign(alignUp(static_cast<uint32_t>(payload_offset + table.payload.size()), kSectionAlign), 0);

    std::memcpy(chunk.data.data(), &hdr, sizeof(hdr));
    if (entries_bytes > 0) {
        std::memcpy(chunk.data.data() + sizeof(hdr), table.entries.data(), entries_bytes);
    }
    if (!table.payload.empty()) {
        std::memcpy(chunk.data.data() + payload_offset, table.payload.data(), table.payload.size());
    }

    asset.extra_chunks.push_back(std::move(chunk));
    asset.header.flags |= kFileFlagHasBc7Hints;
}

bool extractBc7HintsChunk(const CntcAsset& asset, Bc7HintsTable& out_table) {
    for (const auto& c : asset.extra_chunks) {
        if (c.fourcc != kChunkBch7) continue;
        if (c.data.size() < sizeof(CntcBc7HintsHeader)) return false;

        CntcBc7HintsHeader hdr{};
        std::memcpy(&hdr, c.data.data(), sizeof(hdr));
        if (hdr.version != 1) return false;

        const size_t entries_bytes = static_cast<size_t>(hdr.num_entries) * sizeof(CntcBc7HintEntry);
        const size_t payload_offset = alignUp(static_cast<uint32_t>(sizeof(hdr) + entries_bytes), kSectionAlign);
        if (payload_offset > c.data.size()) return false;

        out_table.entries.resize(hdr.num_entries);
        if (entries_bytes > 0) {
            std::memcpy(out_table.entries.data(), c.data.data() + sizeof(hdr), entries_bytes);
        }
        out_table.payload.assign(c.data.begin() + static_cast<ptrdiff_t>(payload_offset), c.data.end());
        return true;
    }
    return false;
}

std::vector<uint8_t> computeBc7HintsCpu(
    const float* pixels,
    uint32_t width,
    uint32_t height,
    uint32_t src_channels,
    uint32_t first_channel,
    uint32_t channel_count) {
    const uint32_t bx = (width + 3u) / 4u;
    const uint32_t by = (height + 3u) / 4u;
    std::vector<uint8_t> hints(static_cast<size_t>(bx) * by, 0u);

    const uint32_t num_threads = std::min<uint32_t>(std::max(1u, std::thread::hardware_concurrency()), std::max(1u, by));

    auto worker = [&](uint32_t tid) {
        const uint32_t y0 = (by * tid) / num_threads;
        const uint32_t y1 = (by * (tid + 1u)) / num_threads;
        float blk[16][4]{};

        for (uint32_t gy = y0; gy < y1; ++gy) {
            for (uint32_t gx = 0; gx < bx; ++gx) {
                float min_a = 1.0f;
                for (uint32_t dy = 0; dy < 4u; ++dy) {
                    const uint32_t py = std::min(gy * 4u + dy, height - 1u);
                    for (uint32_t dx = 0; dx < 4u; ++dx) {
                        const uint32_t px = std::min(gx * 4u + dx, width - 1u);
                        const size_t base = (static_cast<size_t>(py) * width + px) * src_channels + first_channel;
                        const float r = pixels[base + 0u];
                        const float g = (channel_count > 1u) ? pixels[base + 1u] : r;
                        const float b = (channel_count > 2u) ? pixels[base + 2u] : r;
                        const float a = (channel_count > 3u) ? pixels[base + 3u] : 1.0f;
                        blk[dy * 4u + dx][0] = r;
                        blk[dy * 4u + dx][1] = g;
                        blk[dy * 4u + dx][2] = b;
                        blk[dy * 4u + dx][3] = a;
                        min_a = std::min(min_a, a);
                    }
                }

                float best_mse = evalMode6Mse(blk);
                uint8_t best_hint = 0u; // Mode 6
                if (min_a > 0.99f && best_mse > 1e-5f) {
                    for (uint32_t p = 0; p < 64u; ++p) {
                        const float m1 = evalMode1Mse(blk, p);
                        if (m1 < best_mse) {
                            best_mse = m1;
                            best_hint = static_cast<uint8_t>(0x80u | p);
                        }
                    }
                }
                hints[static_cast<size_t>(gy) * bx + gx] = best_hint;
            }
        }
    };

    if (num_threads <= 1) {
        worker(0);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(num_threads);
        for (uint32_t t = 0; t < num_threads; ++t) threads.emplace_back(worker, t);
        for (auto& th : threads) th.join();
    }
    return hints;
}

} // namespace cyntc
