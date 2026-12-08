// Test-only: inline sampling, CoopVec module (shaders/public/cyntc_inline_coopvec.slang), from a host shader, through
// device addresses and through bound buffers. Writes one texel per thread through a device address.

import cyntc_inline_coopvec;

struct InlineParityPC {
    CyntcInlineAddresses asset;
    uint64_t output;
    uint width;
    uint height;
    uint mip;
    uint flags;
};

[[vk::push_constant]] ConstantBuffer<InlineParityPC> pc;

CyntcInlineBuffers gAsset; // set 0, bindings 0..8

void store(uint3 tid, uint n, float values[CYNTC_MAX_CHANNELS]) {
    float* out = (float*)pc.output;
    uint base = (tid.y * pc.width + tid.x) * n;
    for (uint c = 0u; c < n; ++c) out[base + c] = values[c];
}

float2 texelUv(uint3 tid) {
    return float2((float(tid.x) + 0.5) / float(pc.width), (float(tid.y) + 0.5) / float(pc.height));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void mainInlineCoopVecAddresses(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.width || tid.y >= pc.height) return;
    float values[CYNTC_MAX_CHANNELS];
    uint n = cyntcSampleInline(pc.asset, pc.flags, pc.mip, texelUv(tid), values);
    store(tid, n, values);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void mainInlineCoopVecBuffers(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.width || tid.y >= pc.height) return;
    float values[CYNTC_MAX_CHANNELS];
    uint n = cyntcSampleInline(gAsset, pc.flags, pc.mip, texelUv(tid), values);
    store(tid, n, values);
}
