// Test-only: stochastic filtering of the public inline modules. Each query is sampled with strata^3
// random triplets, the centres of a regular grid of [0, 1)^3. Built for cyntc_inline and, with
// CYNTC_TEST_COOPVEC, for cyntc_inline_coopvec.

#ifdef CYNTC_TEST_COOPVEC
import cyntc_inline_coopvec;
#else
import cyntc_inline;
#endif

struct StochasticQuery {
    float2 uv;
    float2 duvdx;
    float2 duvdy;
    uint addressMode;
    uint pad0;
};

struct InlineStochasticPC {
    CyntcInlineAddresses asset;
    uint64_t output;     // per sample: the channels, then the mip level
    uint64_t queries;
    uint strata;
    uint flags;
};

[[vk::push_constant]] ConstantBuffer<InlineStochasticPC> pc;

CyntcInlineBuffers gAsset; // set 0, bindings 0..8

StochasticQuery query(uint3 tid) {
    return ((StochasticQuery*)pc.queries)[tid.y];
}

float3 stratum(uint3 tid) {
    uint n = pc.strata;
    return (float3(float(tid.x % n), float((tid.x / n) % n), float(tid.x / (n * n))) + 0.5) / float(n);
}

void store(uint3 tid, uint n, float values[CYNTC_MAX_CHANNELS], float lod) {
    float* out = (float*)pc.output;
    uint base = (tid.y * pc.strata * pc.strata * pc.strata + tid.x) * (n + 1u);
    for (uint c = 0u; c < n; ++c) out[base + c] = values[c];
    out[base + n] = lod;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void mainStochasticAddresses(uint3 tid : SV_DispatchThreadID) {
    StochasticQuery q = query(tid);
    float lod = cyntcMipLevel(pc.asset, q.duvdx, q.duvdy);
    float values[CYNTC_MAX_CHANNELS];
    uint n = cyntcSampleInlineStochastic(pc.asset, pc.flags, q.addressMode, q.uv, lod, stratum(tid), values);
    store(tid, n, values, lod);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void mainStochasticBuffers(uint3 tid : SV_DispatchThreadID) {
    StochasticQuery q = query(tid);
    float lod = cyntcMipLevel(gAsset, q.duvdx, q.duvdy);
    float values[CYNTC_MAX_CHANNELS];
    uint n = cyntcSampleInlineStochastic(gAsset, pc.flags, q.addressMode, q.uv, lod, stratum(tid), values);
    store(tid, n, values, lod);
}
