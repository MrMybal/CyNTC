// CyNTC - GPU BC7 Mode/Partition Hint Precomputer (produces compact 1 byte / 4x4 block BCH7 chunk)
// Evaluates BC7 Mode 6 vs all 64 Mode 1 partitions per 4x4 block in parallel on GPU.
// License: MIT (Clean-Room)

module cyntc_bc7_hints;

import cyntc_bcn;

struct Bc7HintPC {
    uint width;
    uint height;
    uint blocks_x;
    uint blocks_y;
    uint src_channels;
    uint first_channel;
    uint channel_count;
    uint reserved;
};

[[vk::push_constant]]
ConstantBuffer<Bc7HintPC> pc;

[[vk::binding(0, 0)]] StructuredBuffer<float> gSrcPixels;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> gHintsOutU32; // 1 uint per block (packed to bytes on CPU)

[shader("compute")]
[numthreads(8, 8, 1)]
public void mainBc7Hints(uint3 gid : SV_DispatchThreadID) {
    if (gid.x >= pc.blocks_x || gid.y >= pc.blocks_y) {
        return;
    }

    float4 blk[16];
    float minA = 1.0;
    for (uint dy = 0; dy < 4u; ++dy) {
        uint py = min(gid.y * 4u + dy, pc.height - 1u);
        for (uint dx = 0; dx < 4u; ++dx) {
            uint px = min(gid.x * 4u + dx, pc.width - 1u);
            uint base = (py * pc.width + px) * pc.src_channels + pc.first_channel;
            float r = gSrcPixels[base + 0u];
            float g = (pc.channel_count > 1u) ? gSrcPixels[base + 1u] : r;
            float b = (pc.channel_count > 2u) ? gSrcPixels[base + 2u] : r;
            float a = (pc.channel_count > 3u) ? gSrcPixels[base + 3u] : 1.0;
            blk[dy * 4u + dx] = float4(r, g, b, a);
            minA = min(minA, a);
        }
    }

    // Evaluate Mode 6 baseline
    float bestMse = 1e9;
    encodeBc7Mode6(blk, bestMse);
    uint bestHint = 0u; // bit 7 == 0 -> Mode 6

    // If opaque, test all 64 Mode 1 partitions to find the best 2-subset split
    if (minA > 0.99 && bestMse > 1e-5) {
        for (uint p = 0; p < 64u; ++p) {
            float m1Mse;
            encodeBc7Mode1Partition(blk, p, m1Mse);
            if (m1Mse < bestMse) {
                bestMse = m1Mse;
                bestHint = 0x80u | p;
            }
        }
    }

    gHintsOutU32[gid.y * pc.blocks_x + gid.x] = bestHint;
}
