// CyNTC - Clean-Room MIT Real-Time GPU BC1 / BC3 / BC4 / BC5 / BC6H / BC7 Block Encoders
// Designed for 1-pass fused NTC decompression (registers/groupshared -> compressed block, zero intermediate RGBA).
// License: MIT (Clean-Room)

module cyntc_bcn;

public static const uint CYNTC_FMT_BC1  = 1;
public static const uint CYNTC_FMT_BC3  = 2;
public static const uint CYNTC_FMT_BC4  = 3;
public static const uint CYNTC_FMT_BC5  = 4;
public static const uint CYNTC_FMT_BC6H = 5;
public static const uint CYNTC_FMT_BC7  = 6;

// Standard BC7 2-subset 64-entry partition table (1 bit per pixel, 16 pixels)
static const uint kBc7Part2[64] = {
    0xCCCCu, 0x8888u, 0xEEEEu, 0xECC8u, 0xC880u, 0xFEECu, 0xFEC8u, 0xEC80u,
    0xC800u, 0xFFECu, 0xFE80u, 0xE800u, 0xFFE8u, 0xFF00u, 0xFFF0u, 0xF000u,
    0xF710u, 0x008Eu, 0x7100u, 0x08CEu, 0x008Cu, 0x7310u, 0x3100u, 0x8CCEu,
    0x088Cu, 0x3110u, 0x6666u, 0x366Cu, 0x17E8u, 0x0FF0u, 0x718Eu, 0x399Cu,
    0xAAAAu, 0xF0F0u, 0x5A5Au, 0x33CCu, 0x3C3Cu, 0x55AAu, 0x9696u, 0xA55Au,
    0x73CEu, 0x13C8u, 0x324Cu, 0x3BDCu, 0x6996u, 0xC33Cu, 0x9966u, 0x0660u,
    0x0272u, 0x04E4u, 0x4E40u, 0x2720u, 0xC936u, 0x936Cu, 0x39C6u, 0x639Cu,
    0x9336u, 0x9CC6u, 0x817Eu, 0xE718u, 0xCCF0u, 0x0FCCu, 0x7744u, 0xEE22u
};

static const uint kBc7Anchor2[64] = {
    15u,15u,15u,15u,15u,15u,15u,15u, 15u,15u,15u,15u,15u,15u,15u,15u,
    15u, 2u, 8u, 2u, 2u, 8u, 8u,15u,  2u, 8u, 2u, 2u, 8u, 8u, 2u, 2u,
    15u,15u, 6u, 8u, 2u, 8u,15u,15u,  2u, 8u, 2u, 2u, 2u,15u,15u, 6u,
     6u, 2u, 6u, 8u,15u,15u, 2u, 2u, 15u,15u,15u,15u,15u, 2u, 2u,15u
};

// Bitstream writer for 128-bit blocks (uint4)
struct BitWriter128 {
    uint4 words;
    uint  pos;

    [mutating]
    void init() {
        words = uint4(0u, 0u, 0u, 0u);
        pos = 0u;
    }

    [mutating]
    void write(uint val, uint bits) {
        uint masked = (bits >= 32u) ? val : (val & ((1u << bits) - 1u));
        uint wIdx = pos >> 5u;
        uint bOff = pos & 31u;
        if (wIdx == 0u) words.x |= (masked << bOff);
        else if (wIdx == 1u) words.y |= (masked << bOff);
        else if (wIdx == 2u) words.z |= (masked << bOff);
        else words.w |= (masked << bOff);

        if (bOff + bits > 32u) {
            uint hi = masked >> (32u - bOff);
            uint nIdx = wIdx + 1u;
            if (nIdx == 1u) words.y |= hi;
            else if (nIdx == 2u) words.z |= hi;
            else if (nIdx == 3u) words.w |= hi;
        }
        pos += bits;
    }
};

uint packRgb565(float3 rgb) {
    uint r = uint(round(clamp(rgb.x, 0.0, 1.0) * 31.0));
    uint g = uint(round(clamp(rgb.y, 0.0, 1.0) * 63.0));
    uint b = uint(round(clamp(rgb.z, 0.0, 1.0) * 31.0));
    return (r << 11u) | (g << 5u) | b;
}

float3 unpackRgb565(uint c) {
    uint r5 = (c >> 11u) & 31u;
    uint g6 = (c >> 5u)  & 63u;
    uint b5 = c & 31u;
    float r = float((r5 << 3u) | (r5 >> 2u)) * (1.0 / 255.0);
    float g = float((g6 << 2u) | (g6 >> 4u)) * (1.0 / 255.0);
    float b = float((b5 << 3u) | (b5 >> 2u)) * (1.0 / 255.0);
    return float3(r, g, b);
}

// Find true endpoints along principal color axis (initialized from pixel furthest from mean,
// never orthogonal to anti-correlated RGB distributions!)
void findPrincipalEndpoints3(float3 pixels[16], out float3 epMin, out float3 epMax) {
    float3 meanC = float3(0.0, 0.0, 0.0);
    for (uint i = 0; i < 16u; ++i) {
        meanC += clamp(pixels[i], 0.0, 1.0);
    }
    meanC *= (1.0 / 16.0);

    float maxDist2 = -1.0;
    float3 axis = float3(1.0, 0.0, 0.0);
    for (uint i = 0; i < 16u; ++i) {
        float3 d = clamp(pixels[i], 0.0, 1.0) - meanC;
        float d2 = dot(d, d);
        if (d2 > maxDist2) { maxDist2 = d2; axis = d; }
    }

    if (maxDist2 <= 1e-8) {
        epMin = meanC;
        epMax = meanC;
        return;
    }

    axis = normalize(axis);
    // 2 power-iteration steps on covariance matrix
    for (uint it = 0; it < 2u; ++it) {
        float3 cov = float3(0.0, 0.0, 0.0);
        for (uint i = 0; i < 16u; ++i) {
            float3 d = clamp(pixels[i], 0.0, 1.0) - meanC;
            cov += d * dot(d, axis);
        }
        if (dot(cov, cov) > 1e-10) {
            axis = normalize(cov);
        }
    }

    float tMin = 1e9, tMax = -1e9;
    epMin = meanC;
    epMax = meanC;
    for (uint i = 0; i < 16u; ++i) {
        float3 p = clamp(pixels[i], 0.0, 1.0);
        float t = dot(p - meanC, axis);
        if (t < tMin) { tMin = t; epMin = p; }
        if (t > tMax) { tMax = t; epMax = p; }
    }
}

void findPrincipalEndpoints4(float4 pixels[16], out float4 epMin, out float4 epMax) {
    float4 meanC = float4(0.0, 0.0, 0.0, 0.0);
    for (uint i = 0; i < 16u; ++i) {
        meanC += clamp(pixels[i], 0.0, 1.0);
    }
    meanC *= (1.0 / 16.0);

    float maxDist2 = -1.0;
    float4 axis = float4(1.0, 0.0, 0.0, 0.0);
    for (uint i = 0; i < 16u; ++i) {
        float4 d = clamp(pixels[i], 0.0, 1.0) - meanC;
        float d2 = dot(d, d);
        if (d2 > maxDist2) { maxDist2 = d2; axis = d; }
    }

    if (maxDist2 <= 1e-8) {
        epMin = meanC;
        epMax = meanC;
        return;
    }

    axis = normalize(axis);
    for (uint it = 0; it < 2u; ++it) {
        float4 cov = float4(0.0, 0.0, 0.0, 0.0);
        for (uint i = 0; i < 16u; ++i) {
            float4 d = clamp(pixels[i], 0.0, 1.0) - meanC;
            cov += d * dot(d, axis);
        }
        if (dot(cov, cov) > 1e-10) {
            axis = normalize(cov);
        }
    }

    float tMin = 1e9, tMax = -1e9;
    epMin = meanC;
    epMax = meanC;
    for (uint i = 0; i < 16u; ++i) {
        float4 p = clamp(pixels[i], 0.0, 1.0);
        float t = dot(p - meanC, axis);
        if (t < tMin) { tMin = t; epMin = p; }
        if (t > tMax) { tMax = t; epMax = p; }
    }
}

// =============================================================================
// BC1 (RGB, 64-bit / uint2): PCA-refined endpoints + 4-color mode
// =============================================================================
public uint2 encodeBc1Block(float3 pixels[16]) {
    float3 minC, maxC;
    findPrincipalEndpoints3(pixels, minC, maxC);

    uint c0 = packRgb565(maxC);
    uint c1 = packRgb565(minC);
    if (c0 < c1) {
        uint tmp = c0; c0 = c1; c1 = tmp;
    }
    if (c0 == c1) {
        // Constant block -> all indices = 0
        return uint2(c0 | (c1 << 16u), 0u);
    }

    float3 pal[4];
    pal[0] = unpackRgb565(c0);
    pal[1] = unpackRgb565(c1);
    pal[2] = (2.0 * pal[0] + pal[1]) * (1.0 / 3.0);
    pal[3] = (pal[0] + 2.0 * pal[1]) * (1.0 / 3.0);

    uint indices = 0u;
    for (uint i = 0; i < 16u; ++i) {
        float3 p = clamp(pixels[i], 0.0, 1.0);
        float bestD = 1e9;
        uint bestIdx = 0u;
        for (uint k = 0; k < 4u; ++k) {
            float3 diff = p - pal[k];
            float d = dot(diff, diff);
            if (d < bestD) { bestD = d; bestIdx = k; }
        }
        indices |= (bestIdx << (i * 2u));
    }

    return uint2(c0 | (c1 << 16u), indices);
}

// =============================================================================
// BC4 (1 channel, 64-bit / uint2): 8-value smooth interpolation
// =============================================================================
public uint2 encodeBc4Block(float values[16]) {
    float minV = 1.0;
    float maxV = 0.0;
    for (uint i = 0; i < 16u; ++i) {
        float v = clamp(values[i], 0.0, 1.0);
        minV = min(minV, v);
        maxV = max(maxV, v);
    }

    uint e0 = uint(round(maxV * 255.0));
    uint e1 = uint(round(minV * 255.0));
    if (e0 <= e1) {
        // Constant block -> all indices 0
        return uint2(e0 | (e1 << 8u), 0u);
    }

    float f0 = float(e0) * (1.0 / 255.0);
    float f1 = float(e1) * (1.0 / 255.0);
    float invSpan = 7.0 / max(f0 - f1, 1e-6);

    // Map linear ramp index [0..7] -> BC4 encoding order {0, 2, 3, 4, 5, 6, 7, 1}
    static const uint kRemap[8] = {0u, 2u, 3u, 4u, 5u, 6u, 7u, 1u};

    uint lo = e0 | (e1 << 8u);
    uint hi = 0u;
    uint bitPos = 16u;

    for (uint i = 0; i < 16u; ++i) {
        float v = clamp(values[i], 0.0, 1.0);
        uint q = uint(clamp(round((f0 - v) * invSpan), 0.0, 7.0));
        uint code = kRemap[q];

        if (bitPos < 32u) {
            lo |= (code << bitPos);
            if (bitPos + 3u > 32u) {
                hi |= (code >> (32u - bitPos));
            }
        } else {
            hi |= (code << (bitPos - 32u));
        }
        bitPos += 3u;
    }

    return uint2(lo, hi);
}

// =============================================================================
// BC3 (RGBA, 128-bit / uint4): BC4 alpha + BC1 RGB
// =============================================================================
public uint4 encodeBc3Block(float4 pixels[16]) {
    float alphas[16];
    float3 rgbs[16];
    for (uint i = 0; i < 16u; ++i) {
        rgbs[i] = pixels[i].xyz;
        alphas[i] = pixels[i].w;
    }
    uint2 aBlk = encodeBc4Block(alphas);
    uint2 cBlk = encodeBc1Block(rgbs);
    return uint4(aBlk.x, aBlk.y, cBlk.x, cBlk.y);
}

// =============================================================================
// BC5 (2 channels / NormalXY, 128-bit / uint4): Dual BC4
// =============================================================================
public uint4 encodeBc5Block(float2 pixels[16]) {
    float r[16];
    float g[16];
    for (uint i = 0; i < 16u; ++i) {
        r[i] = pixels[i].x;
        g[i] = pixels[i].y;
    }
    uint2 rBlk = encodeBc4Block(r);
    uint2 gBlk = encodeBc4Block(g);
    return uint4(rBlk.x, rBlk.y, gBlk.x, gBlk.y);
}

// =============================================================================
// BC6H (HDR unsigned float RGB, 128-bit / uint4): Mode 11 (1 subset, 10-bit endpoints, 4-bit indices)
//
// The hardware interpolates the BITS of the half floats, a nearly logarithmic scale: endpoints and
// indices are chosen in that space, never on linear values.
// =============================================================================

// Half-float bits [0, 0x7BFF] of a colour.
float3 bc6hHalfBits(float3 v) {
    uint3 h = f32tof16(clamp(v, 0.0, 65504.0)) & 0x7FFFu;
    return float3(min(h, uint3(0x7BFFu)));
}

// Half-float bits a 10-bit endpoint decodes to: 31 q + 15, and exactly 0 and 0x7BFF at both ends.
float3 bc6hEndpointBits(uint3 q) {
    float3 h = float3(q * 31u + 15u);
    h = select(q == uint3(0u), float3(0.0), h);
    return select(q == uint3(1023u), float3(31743.0), h);
}

uint3 bc6hQuantizeEndpoint(float3 bits) {
    return uint3(clamp(round((bits - 15.0) * (1.0 / 31.0)), 0.0, 1023.0));
}

public uint4 encodeBc6hBlock(float3 pixels[16]) {
    // A channel counts in full from 1/8 of the brightest one of the block, and less and less below:
    // on this scale, noise too dark to be seen would otherwise take the axis from the visible colours.
    float3 peak = float3(0.0);
    for (uint i = 0; i < 16u; ++i) peak = max(peak, clamp(pixels[i], 0.0, 65504.0));
    float brightest = max(max(peak.x, peak.y), max(peak.z, 1e-7));
    float3 weight = clamp(peak * (8.0 / brightest), 1.0 / 256.0, 1.0);

    float3 p[16];
    float3 meanP = float3(0.0);
    for (uint i = 0; i < 16u; ++i) {
        p[i] = bc6hHalfBits(pixels[i]) * weight;
        meanP += p[i] * (1.0 / 16.0);
    }

    // Principal axis: from the pixel furthest from the mean, then power iterations.
    float maxDist2 = 0.0;
    float3 axis = float3(0.0);
    for (uint i = 0; i < 16u; ++i) {
        float3 d = p[i] - meanP;
        float d2 = dot(d, d);
        if (d2 > maxDist2) { maxDist2 = d2; axis = d; }
    }
    float tMin = 0.0, tMax = 0.0;
    if (maxDist2 > 1.0) {
        axis = normalize(axis);
        for (uint it = 0; it < 3u; ++it) {
            float3 cov = float3(0.0);
            for (uint i = 0; i < 16u; ++i) {
                float3 d = p[i] - meanP;
                cov += d * dot(d, axis);
            }
            if (dot(cov, cov) > 1e-6) axis = normalize(cov);
        }
        for (uint i = 0; i < 16u; ++i) {
            float t = dot(p[i] - meanP, axis);
            tMin = min(tMin, t);
            tMax = max(tMax, t);
        }
    }
    uint3 e0 = bc6hQuantizeEndpoint((meanP + axis * tMin) / weight);
    uint3 e1 = bc6hQuantizeEndpoint((meanP + axis * tMax) / weight);

    // Nearest of the 16 real weights (BC6H and BC7 share them) on the segment the hardware decodes.
    float3 f0 = bc6hEndpointBits(e0) * weight;
    float3 dir = bc6hEndpointBits(e1) * weight - f0;
    float invLen2 = 1.0 / max(dot(dir, dir), 1e-8);
    uint idx[16];
    for (uint i = 0; i < 16u; ++i) {
        float t = clamp(dot(p[i] - f0, dir) * invLen2, 0.0, 1.0);
        uint k = uint(round(t * 15.0));
        uint lo = (k > 0u) ? k - 1u : 0u;
        uint hi = min(k + 1u, 15u);
        uint best = k;
        if (abs(kBc7W4[lo] - t) < abs(kBc7W4[best] - t)) best = lo;
        if (abs(kBc7W4[hi] - t) < abs(kBc7W4[best] - t)) best = hi;
        idx[i] = best;
    }

    // Anchor 0 requires MSB (bit 3) of idx[0] == 0; swap endpoints if idx[0] >= 8
    if (idx[0] >= 8u) {
        uint3 tmp = e0; e0 = e1; e1 = tmp;
        for (uint i = 0; i < 16u; ++i) idx[i] = 15u - idx[i];
    }

    BitWriter128 bw;
    bw.init();
    bw.write(0x03u, 5u); // Mode 11
    bw.write(e0.x, 10u);
    bw.write(e0.y, 10u);
    bw.write(e0.z, 10u);
    bw.write(e1.x, 10u);
    bw.write(e1.y, 10u);
    bw.write(e1.z, 10u);
    for (uint i = 0; i < 16u; ++i) {
        bw.write(idx[i], (i == 0u) ? 3u : 4u);
    }
    return bw.words;
}

// =============================================================================
// BC7 (RGBA, 128-bit / uint4):
//   - Mode 6 (1 subset, 7-bit RGBA + 1 p-bit = 8-bit endpoints, 4-bit indices)
//   - Mode 1 (2 subsets, 6-bit RGB + shared p-bit, 3-bit indices, opaque blocks)
//   Supports both fast GPU mode and hint-guided mode (BCH7 chunk).
// =============================================================================

static const float kBc7W4[16] = {
    0.0/64.0,  4.0/64.0,  9.0/64.0, 13.0/64.0,
   17.0/64.0, 21.0/64.0, 26.0/64.0, 30.0/64.0,
   34.0/64.0, 38.0/64.0, 43.0/64.0, 47.0/64.0,
   51.0/64.0, 55.0/64.0, 60.0/64.0, 64.0/64.0
};

static const float kBc7W3[8] = {
    0.0/64.0,  9.0/64.0, 18.0/64.0, 27.0/64.0,
   37.0/64.0, 46.0/64.0, 55.0/64.0, 64.0/64.0
};

public uint4 encodeBc7Mode6(float4 pixels[16], out float outMse) {
    float4 minC, maxC;
    findPrincipalEndpoints4(pixels, minC, maxC);

    uint4 q0 = uint4(round(clamp(minC, 0.0, 1.0) * 255.0));
    uint4 q1 = uint4(round(clamp(maxC, 0.0, 1.0) * 255.0));

    // The p-bit is the lowest bit of the four channels of an endpoint: the majority chooses it, but an
    // opaque endpoint needs it set (alpha 255 would become 254).
    uint p0 = (q0.w == 255u || (q0.x & 1u) + (q0.y & 1u) + (q0.z & 1u) + (q0.w & 1u) >= 2u) ? 1u : 0u;
    uint p1 = (q1.w == 255u || (q1.x & 1u) + (q1.y & 1u) + (q1.z & 1u) + (q1.w & 1u) >= 2u) ? 1u : 0u;

    // A flat opaque block is left with odd values only: an even one lies halfway between two of them.
    uint4 diff = q0 ^ q1;
    bool flatOpaque = q0.w == 255u && (diff.x | diff.y | diff.z | diff.w) == 0u;
    uint4 c0 = (flatOpaque ? q0 - min(q0, uint4(1u, 1u, 1u, 1u)) : q0) >> 1u;
    uint4 c1 = q1 >> 1u;

    float4 f0 = float4((c0 << 1u) | p0) * (1.0 / 255.0);
    float4 f1 = float4((c1 << 1u) | p1) * (1.0 / 255.0);

    float4 dir = f1 - f0;
    float denom = dot(dir, dir);

    uint idx[16];
    float mse = 0.0;
    for (uint i = 0; i < 16u; ++i) {
        float4 p = clamp(pixels[i], 0.0, 1.0);
        uint bestK = 0u;
        if (denom > 1e-8) {
            float t = clamp(dot(p - f0, dir) / denom, 0.0, 1.0);
            bestK = uint(round(t * 15.0));
        }
        idx[i] = bestK;
        float4 recon = lerp(f0, f1, kBc7W4[bestK]);
        float4 err = p - recon;
        mse += dot(err, err);
    }

    // Anchor 0 requires MSB of idx[0] == 0
    if (idx[0] >= 8u) {
        uint4 tc = c0; c0 = c1; c1 = tc;
        uint tp = p0; p0 = p1; p1 = tp;
        for (uint i = 0; i < 16u; ++i) idx[i] = 15u - idx[i];
    }

    BitWriter128 bw;
    bw.init();
    bw.write(1u << 6u, 7u); // Mode 6
    bw.write(c0.x, 7u); bw.write(c1.x, 7u);
    bw.write(c0.y, 7u); bw.write(c1.y, 7u);
    bw.write(c0.z, 7u); bw.write(c1.z, 7u);
    bw.write(c0.w, 7u); bw.write(c1.w, 7u);
    bw.write(p0, 1u);   bw.write(p1, 1u);
    for (uint i = 0; i < 16u; ++i) {
        bw.write(idx[i], (i == 0u) ? 3u : 4u);
    }
    outMse = mse;
    // Black has no odd neighbour below: Mode 1 (alpha always 255) with every endpoint and index at 0.
    bool black = flatOpaque && (q0.x | q0.y | q0.z) == 0u;
    return black ? uint4(2u, 0u, 0u, 0u) : bw.words;
}

public uint4 encodeBc7Mode1Partition(float4 pixels[16], uint partId, out float outMse) {
    uint mask = kBc7Part2[partId & 63u];
    uint anchor1 = kBc7Anchor2[partId & 63u];

    float3 meanC[2] = { float3(0.0, 0.0, 0.0), float3(0.0, 0.0, 0.0) };
    float  cnt[2]   = { 0.0, 0.0 };
    for (uint i = 0; i < 16u; ++i) {
        uint s = (mask >> i) & 1u;
        meanC[s] += clamp(pixels[i].xyz, 0.0, 1.0);
        cnt[s] += 1.0;
    }
    meanC[0] /= max(cnt[0], 1.0);
    meanC[1] /= max(cnt[1], 1.0);

    float3 minC[2] = { meanC[0], meanC[1] };
    float3 maxC[2] = { meanC[0], meanC[1] };

    for (uint s = 0; s < 2u; ++s) {
        float maxD2 = -1.0;
        float3 axis = float3(1.0, 0.0, 0.0);
        for (uint i = 0; i < 16u; ++i) {
            if (((mask >> i) & 1u) != s) continue;
            float3 d = clamp(pixels[i].xyz, 0.0, 1.0) - meanC[s];
            float d2 = dot(d, d);
            if (d2 > maxD2) { maxD2 = d2; axis = d; }
        }
        if (maxD2 > 1e-8) {
            axis = normalize(axis);
            float3 cov = float3(0.0, 0.0, 0.0);
            for (uint i = 0; i < 16u; ++i) {
                if (((mask >> i) & 1u) != s) continue;
                float3 d = clamp(pixels[i].xyz, 0.0, 1.0) - meanC[s];
                cov += d * dot(d, axis);
            }
            if (dot(cov, cov) > 1e-10) axis = normalize(cov);

            float tMin = 1e9, tMax = -1e9;
            for (uint i = 0; i < 16u; ++i) {
                if (((mask >> i) & 1u) != s) continue;
                float3 p = clamp(pixels[i].xyz, 0.0, 1.0);
                float t = dot(p - meanC[s], axis);
                if (t < tMin) { tMin = t; minC[s] = p; }
                if (t > tMax) { tMax = t; maxC[s] = p; }
            }
        }
    }

    uint3 c0[2], c1[2];
    uint pBit[2];
    float3 f0[2], f1[2];

    for (uint s = 0; s < 2u; ++s) {
        uint3 q0 = uint3(round(minC[s] * 127.0));
        uint3 q1 = uint3(round(maxC[s] * 127.0));
        uint ones = (q0.x & 1u) + (q0.y & 1u) + (q0.z & 1u) + (q1.x & 1u) + (q1.y & 1u) + (q1.z & 1u);
        pBit[s] = (ones >= 3u) ? 1u : 0u;
        c0[s] = q0 >> 1u;
        c1[s] = q1 >> 1u;

        // 7-bit unquantization (c<<1 | p) -> 8-bit: (v<<1) | (v>>6)
        uint3 v0 = (c0[s] << 1u) | pBit[s];
        uint3 v1 = (c1[s] << 1u) | pBit[s];
        f0[s] = float3((v0 << 1u) | (v0 >> 6u)) * (1.0 / 255.0);
        f1[s] = float3((v1 << 1u) | (v1 >> 6u)) * (1.0 / 255.0);
    }

    uint idx[16];
    float mse = 0.0;
    for (uint i = 0; i < 16u; ++i) {
        uint s = (mask >> i) & 1u;
        float3 p = clamp(pixels[i].xyz, 0.0, 1.0);
        float3 dir = f1[s] - f0[s];
        float denom = dot(dir, dir);
        uint bestK = 0u;
        if (denom > 1e-8) {
            float t = clamp(dot(p - f0[s], dir) / denom, 0.0, 1.0);
            bestK = uint(round(t * 7.0));
        }
        idx[i] = bestK;
        float3 recon = lerp(f0[s], f1[s], kBc7W3[bestK]);
        float3 err = p - recon;
        float errA = clamp(pixels[i].w, 0.0, 1.0) - 1.0;
        mse += dot(err, err) + errA * errA;
    }

    // Fix anchor MSBs for subset 0 (px 0) and subset 1 (anchor1)
    if (idx[0] >= 4u) {
        uint3 tc = c0[0]; c0[0] = c1[0]; c1[0] = tc;
        for (uint i = 0; i < 16u; ++i) {
            if (((mask >> i) & 1u) == 0u) idx[i] = 7u - idx[i];
        }
    }
    if (idx[anchor1] >= 4u) {
        uint3 tc = c0[1]; c0[1] = c1[1]; c1[1] = tc;
        for (uint i = 0; i < 16u; ++i) {
            if (((mask >> i) & 1u) == 1u) idx[i] = 7u - idx[i];
        }
    }

    BitWriter128 bw;
    bw.init();
    bw.write(1u << 1u, 2u); // Mode 1
    bw.write(partId & 63u, 6u);
    // R0..R3, G0..G3, B0..B3 (6 bits each)
    bw.write(c0[0].x, 6u); bw.write(c1[0].x, 6u); bw.write(c0[1].x, 6u); bw.write(c1[1].x, 6u);
    bw.write(c0[0].y, 6u); bw.write(c1[0].y, 6u); bw.write(c0[1].y, 6u); bw.write(c1[1].y, 6u);
    bw.write(c0[0].z, 6u); bw.write(c1[0].z, 6u); bw.write(c0[1].z, 6u); bw.write(c1[1].z, 6u);
    bw.write(pBit[0], 1u); bw.write(pBit[1], 1u);
    for (uint i = 0; i < 16u; ++i) {
        bool isAnchor = (i == 0u) || (i == anchor1);
        bw.write(idx[i], isAnchor ? 2u : 3u);
    }
    outMse = mse;
    return bw.words;
}

// Unified BC7 encoder:
// hintByte == 0xFF -> fast GPU mode (evaluates Mode 6; if opaque & high variance, tests 4 fast canonical partitions of Mode 1)
// hintByte != 0xFF -> hint-guided mode: bit 7 == 1 => Mode 1 with partition (hintByte & 63), bit 7 == 0 => Mode 6
public uint4 encodeBc7Block(float4 pixels[16], uint hintByte) {
    if (hintByte != 0xFFu) {
        float m6Mse;
        uint4 m6Blk = encodeBc7Mode6(pixels, m6Mse);
        if ((hintByte & 0x80u) != 0u) {
            float m1Mse;
            uint4 m1Blk = encodeBc7Mode1Partition(pixels, hintByte & 63u, m1Mse);
            return (m1Mse < m6Mse) ? m1Blk : m6Blk;
        }
        return m6Blk;
    }

    float bestMse = 1e9;
    uint4 bestBlk = encodeBc7Mode6(pixels, bestMse);

    // Check if block is opaque and has noticeable error; if so, quickly test 4 key Mode 1 orientations (V, H, diag1, diag2)
    if (bestMse > 0.002) {
        float minA = 1.0;
        for (uint i = 0; i < 16u; ++i) minA = min(minA, pixels[i].w);
        if (minA > 0.99) {
            static const uint kFastParts[4] = {0u, 13u, 17u, 22u};
            for (uint p = 0; p < 4u; ++p) {
                float m1Mse;
                uint4 m1Blk = encodeBc7Mode1Partition(pixels, kFastParts[p], m1Mse);
                if (m1Mse < bestMse) {
                    bestMse = m1Mse;
                    bestBlk = m1Blk;
                }
            }
        }
    }
    return bestBlk;
}
