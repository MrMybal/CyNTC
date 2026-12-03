// CyNTC - Clean-Room MIT Real-Time GPU ASTC 4x4 & 6x6 LDR Encoders (ARM64 Mali/Immortalis/Adreno/Apple)
// Produces 100% Khronos ASTC spec-compliant 128-bit blocks using pure binary (zero BISE trit/quint) modes:
//   - Solid blocks   : ASTC Void-Extent (exact UNORM16 constant color)
//   - ASTC 4x4 RGB   : 1 partition, 4x4x3-bit weight grid (bm=0x053), CEM 8  (RGB Direct 8-bit)
//   - ASTC 4x4 RGBA  : 1 partition, 4x4x2-bit weight grid (bm=0x042), CEM 12 (RGBA Direct 8-bit)
//   - ASTC 6x6 RGB   : 1 partition, 5x5x2-bit weight grid (bm=0x0E2), CEM 8  (RGB Direct 8-bit, HW bilinear infill)
//   - ASTC 6x6 RGBA  : 1 partition, 4x4x2-bit weight grid (bm=0x042), CEM 12 (RGBA Direct 8-bit, HW bilinear infill)
// Endpoint ordering: CEM 8 / CEM 12 decoders (decode_rgb_direct / decode_rgba_direct) swap the endpoints and
// apply blue contraction when sum(e1.rgb) < sum(e0.rgb). The encoders always emit endpoints ordered so that
// sum(e1.rgb) >= sum(e0.rgb) (see astcOrderDirectEndpoints), so the blue-contract path is never taken.
// License: MIT (Clean-Room)

module cyntc_astc;

public static const uint CYNTC_FMT_ASTC_4x4 = 101;
public static const uint CYNTC_FMT_ASTC_6x6 = 102;

struct AstcBitWriter128 {
    uint4 words;
    uint  pos;

    [mutating]
    void init() {
        words = uint4(0u, 0u, 0u, 0u);
        pos = 0u;
    }

    [mutating]
    void writeFwd(uint val, uint bits) {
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

    // ASTC weight bits are stored bit-reversed starting from bit 127 downwards
    [mutating]
    void setRevBit(uint revIdx, uint bitVal) {
        if (bitVal == 0u) return;
        uint bitPos = 127u - revIdx;
        uint wIdx = bitPos >> 5u;
        uint bOff = bitPos & 31u;
        uint mask = 1u << bOff;
        if (wIdx == 0u) words.x |= mask;
        else if (wIdx == 1u) words.y |= mask;
        else if (wIdx == 2u) words.z |= mask;
        else words.w |= mask;
    }
};

uint4 encodeAstcVoidExtent(float4 c) {
    uint r = uint(round(clamp(c.x, 0.0, 1.0) * 255.0)) * 257u;
    uint g = uint(round(clamp(c.y, 0.0, 1.0) * 255.0)) * 257u;
    uint b = uint(round(clamp(c.z, 0.0, 1.0) * 255.0)) * 257u;
    uint a = uint(round(clamp(c.w, 0.0, 1.0) * 255.0)) * 257u;
    // Bits [8:0] = 0x1FC, bits [63:9] = all 1s (constant color void-extent)
    uint w0 = 0xFFFFFDFCu;
    uint w1 = 0xFFFFFFFFu;
    uint w2 = (r & 0xFFFFu) | ((g & 0xFFFFu) << 16u);
    uint w3 = (b & 0xFFFFu) | ((a & 0xFFFFu) << 16u);
    return uint4(w0, w1, w2, w3);
}

// ASTC LDR direct endpoint ordering rule (Khronos Data Format Spec, decode_rgb_direct / decode_rgba_direct):
//   s0 = v0 + v2 + v4, s1 = v1 + v3 + v5 (unquantized RGB values of e0 / e1)
//   if (s1 < s0) the decoder SWAPS the endpoints and applies blue contraction
//   (r = (r + b) >> 1, g = (g + b) >> 1) to both of them.
// Our endpoints are stored in the 0..255 range, whose unquantized value equals the stored value, so the
// decision is taken here on exactly the values the decoder will compare. If the order would trigger the
// blue-contract path, swap e0/e1 (alpha included). Callers derive the weights from the swapped endpoints,
// which inverts them (w -> maxQ - w) and preserves the decoded colors. Ties (s1 == s0) decode directly.
void astcOrderDirectEndpoints(inout uint4 e0, inout uint4 e1) {
    uint s0 = e0.x + e0.y + e0.z;
    uint s1 = e1.x + e1.y + e1.z;
    if (s1 < s0) {
        uint4 t = e0;
        e0 = e1;
        e1 = t;
    }
}

// Principal-axis endpoint finder for 16-pixel (4x4) or 36-pixel (6x6) blocks
void astcPrincipalEndpoints4(
    float4 pixels[36],
    uint count,
    bool hasAlpha,
    out float4 epMin,
    out float4 epMax,
    out bool isSolid)
{
    float4 meanC = float4(0.0, 0.0, 0.0, 0.0);
    for (uint i = 0; i < count; ++i) {
        float4 p = clamp(pixels[i], 0.0, 1.0);
        if (!hasAlpha) p.w = 1.0;
        meanC += p;
    }
    meanC /= float(count);

    float maxD2 = -1.0;
    float4 axis = float4(1.0, 0.0, 0.0, 0.0);
    for (uint i = 0; i < count; ++i) {
        float4 p = clamp(pixels[i], 0.0, 1.0);
        if (!hasAlpha) p.w = 1.0;
        float4 d = p - meanC;
        float d2 = dot(d, d);
        if (d2 > maxD2) { maxD2 = d2; axis = d; }
    }

    if (maxD2 <= 1e-6) {
        epMin = meanC;
        epMax = meanC;
        isSolid = true;
        return;
    }
    isSolid = false;

    axis = normalize(axis);
    for (uint it = 0; it < 2u; ++it) {
        float4 cov = float4(0.0, 0.0, 0.0, 0.0);
        for (uint i = 0; i < count; ++i) {
            float4 p = clamp(pixels[i], 0.0, 1.0);
            if (!hasAlpha) p.w = 1.0;
            float4 d = p - meanC;
            cov += d * dot(d, axis);
        }
        if (dot(cov, cov) > 1e-10) axis = normalize(cov);
    }

    float tMin = 1e9, tMax = -1e9;
    epMin = meanC;
    epMax = meanC;
    for (uint i = 0; i < count; ++i) {
        float4 p = clamp(pixels[i], 0.0, 1.0);
        if (!hasAlpha) p.w = 1.0;
        float t = dot(p - meanC, axis);
        if (t < tMin) { tMin = t; epMin = p; }
        if (t > tMax) { tMax = t; epMax = p; }
    }
}

// =============================================================================
// ASTC 4x4 Real-Time Encoder (16 pixels -> 128-bit uint4)
// =============================================================================
public uint4 encodeAstc4x4Block(float4 pixels16[16]) {
    float4 tmp[36];
    float minA = 1.0;
    for (uint i = 0; i < 16u; ++i) {
        tmp[i] = clamp(pixels16[i], 0.0, 1.0);
        minA = min(minA, tmp[i].w);
    }
    for (uint i = 16u; i < 36u; ++i) tmp[i] = float4(0.0, 0.0, 0.0, 1.0);

    bool hasAlpha = (minA < 0.995);
    float4 epMin, epMax;
    bool isSolid;
    astcPrincipalEndpoints4(tmp, 16u, hasAlpha, epMin, epMax, isSolid);

    if (isSolid) {
        return encodeAstcVoidExtent(epMin);
    }

    uint4 e0 = uint4(round(epMin * 255.0));
    uint4 e1 = uint4(round(epMax * 255.0));
    // Must run on the quantized endpoints and BEFORE the weights are derived from f0 -> f1.
    astcOrderDirectEndpoints(e0, e1);
    float4 f0 = float4(e0) * (1.0 / 255.0);
    float4 f1 = float4(e1) * (1.0 / 255.0);
    if (!hasAlpha) { f0.w = 1.0; f1.w = 1.0; }

    float4 dir = f1 - f0;
    float denom = max(dot(dir, dir), 1e-8);

    AstcBitWriter128 bw;
    bw.init();

    // Opaque: 4x4x3-bit weights (bm=0x053) + CEM 8 (RGB Direct 8-bit)
    // Alpha : 4x4x2-bit weights (bm=0x042) + CEM 12 (RGBA Direct 8-bit)
    uint blockMode  = hasAlpha ? 0x042u : 0x053u;
    uint cem        = hasAlpha ? 12u    : 8u;
    uint weightBits = hasAlpha ? 2u     : 3u;
    float maxQ      = float((1u << weightBits) - 1u);

    bw.writeFwd(blockMode, 11u);
    bw.writeFwd(0u, 2u);    // 1 partition
    bw.writeFwd(cem, 4u);   // CEM 8 or CEM 12
    bw.writeFwd(e0.x, 8u); bw.writeFwd(e1.x, 8u);
    bw.writeFwd(e0.y, 8u); bw.writeFwd(e1.y, 8u);
    bw.writeFwd(e0.z, 8u); bw.writeFwd(e1.z, 8u);
    if (hasAlpha) {
        bw.writeFwd(e0.w, 8u); bw.writeFwd(e1.w, 8u);
    }

    uint revCursor = 0u;
    for (uint i = 0; i < 16u; ++i) {
        float4 p = tmp[i];
        if (!hasAlpha) p.w = 1.0;
        float t = clamp(dot(p - f0, dir) / denom, 0.0, 1.0);
        uint q = uint(round(t * maxQ));
        for (uint b = 0; b < weightBits; ++b) {
            bw.setRevBit(revCursor++, (q >> b) & 1u);
        }
    }
    return bw.words;
}

// =============================================================================
// ASTC 6x6 Real-Time Encoder (36 pixels -> 128-bit uint4)
//   Opaque: 5x5x2-bit weight grid (bm=0x0E2) + CEM 8  (RGB Direct 8-bit)
//   Alpha : 4x4x2-bit weight grid (bm=0x042) + CEM 12 (RGBA Direct 8-bit)
// =============================================================================
public uint4 encodeAstc6x6Block(float4 pixels36[36]) {
    float minA = 1.0;
    for (uint i = 0; i < 36u; ++i) {
        pixels36[i] = clamp(pixels36[i], 0.0, 1.0);
        minA = min(minA, pixels36[i].w);
    }

    bool hasAlpha = (minA < 0.995);
    float4 epMin, epMax;
    bool isSolid;
    astcPrincipalEndpoints4(pixels36, 36u, hasAlpha, epMin, epMax, isSolid);

    if (isSolid) {
        return encodeAstcVoidExtent(epMin);
    }

    uint4 e0 = uint4(round(epMin * 255.0));
    uint4 e1 = uint4(round(epMax * 255.0));
    // Must run on the quantized endpoints and BEFORE the weights are derived from f0 -> f1.
    astcOrderDirectEndpoints(e0, e1);
    float4 f0 = float4(e0) * (1.0 / 255.0);
    float4 f1 = float4(e1) * (1.0 / 255.0);
    if (!hasAlpha) { f0.w = 1.0; f1.w = 1.0; }

    float4 dir = f1 - f0;
    float denom = max(dot(dir, dir), 1e-8);

    // Compute per-pixel ideal continuous weight t[y*6+x] in [0..1]
    float pxT[36];
    for (uint i = 0; i < 36u; ++i) {
        float4 p = pixels36[i];
        if (!hasAlpha) p.w = 1.0;
        pxT[i] = clamp(dot(p - f0, dir) / denom, 0.0, 1.0);
    }

    uint gridDim    = hasAlpha ? 4u     : 5u;
    uint blockMode  = hasAlpha ? 0x042u : 0x0E2u;
    uint cem        = hasAlpha ? 12u    : 8u;
    uint weightBits = 2u;

    AstcBitWriter128 bw;
    bw.init();
    bw.writeFwd(blockMode, 11u);
    bw.writeFwd(0u, 2u);
    bw.writeFwd(cem, 4u);
    bw.writeFwd(e0.x, 8u); bw.writeFwd(e1.x, 8u);
    bw.writeFwd(e0.y, 8u); bw.writeFwd(e1.y, 8u);
    bw.writeFwd(e0.z, 8u); bw.writeFwd(e1.z, 8u);
    if (hasAlpha) {
        bw.writeFwd(e0.w, 8u); bw.writeFwd(e1.w, 8u);
    }

    // Resample 6x6 ideal weights onto gridDim x gridDim (5x5 or 4x4) with bilinear sample
    uint revCursor = 0u;
    float scale = 5.0 / float(gridDim - 1u);
    for (uint gy = 0; gy < gridDim; ++gy) {
        float sy = float(gy) * scale;
        uint y0 = min(uint(floor(sy)), 5u);
        uint y1 = min(y0 + 1u, 5u);
        float fy = sy - float(y0);
        for (uint gx = 0; gx < gridDim; ++gx) {
            float sx = float(gx) * scale;
            uint x0 = min(uint(floor(sx)), 5u);
            uint x1 = min(x0 + 1u, 5u);
            float fx = sx - float(x0);

            float t00 = pxT[y0 * 6u + x0];
            float t10 = pxT[y0 * 6u + x1];
            float t01 = pxT[y1 * 6u + x0];
            float t11 = pxT[y1 * 6u + x1];
            float t = lerp(lerp(t00, t10, fx), lerp(t01, t11, fx), fy);

            uint q = uint(clamp(round(t * 3.0), 0.0, 3.0));
            for (uint b = 0; b < weightBits; ++b) {
                bw.setRevBit(revCursor++, (q >> b) & 1u);
            }
        }
    }
    return bw.words;
}
