// CyNTC - Mode A: Inference on Sample (direct shader sampling without BCn/ASTC)
// Powered by CyNNL public inline Slang evaluators (cynnlMlpEvalFp16 & cynnlMlpEvalDp4a).
// License: MIT (Clean-Room)

module cyntc_sample;

// Same functions as the public inline module (shaders/public/cyntc_inline.slang): a Mode A texel
// is bit-identical to an inline sample of the same path.
import cyntc_inline;

struct ModeAPushConstants {
    uint out_width;
    uint out_height;
    uint mip_level;
    uint output_stride_floats;
    uint use_optimal_layout; // Used by CoopVec variant; 0 for FP16/DP4a
    uint pad0;
    uint pad1;
    uint pad2;
};

[[vk::push_constant]]
ConstantBuffer<ModeAPushConstants> pc;

[[vk::binding(0, 0)]] ConstantBuffer<CntcGpuAssetInfo>      gAsset;
[[vk::binding(1, 0)]] StructuredBuffer<CntcMipGridDesc>     gMipGrids;
[[vk::binding(2, 0)]] StructuredBuffer<CynnlLayerDesc>      gLayers;
[[vk::binding(3, 0)]] ByteAddressBuffer                     gFp16Params;
[[vk::binding(4, 0)]] ByteAddressBuffer                     gLatentBuf;
[[vk::binding(5, 0)]] StructuredBuffer<CntcChannelNorm>     gChannelNorms;
[[vk::binding(6, 0)]] RWStructuredBuffer<float>             gOutputBuf;
[[vk::binding(7, 0)]] ByteAddressBuffer                     gInt8Weights;
[[vk::binding(8, 0)]] StructuredBuffer<float>               gInt8Scales;
[[vk::binding(9, 0)]] StructuredBuffer<float>               gMlpFloatParams;

void writeOutput(uint3 tid, uint n, float values[CYNTC_MAX_CHANNELS]) {
    uint pixelIdx = tid.y * pc.out_width + tid.x;
    uint baseOut = pixelIdx * pc.output_stride_floats;
    uint writeCount = min(n, pc.output_stride_floats);
    for (uint c = 0u; c < writeCount; ++c) {
        gOutputBuf[baseOut + c] = values[c];
    }
}

[shader("compute")]
[numthreads(8, 8, 1)]
public void mainModeAFp16(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.out_width || tid.y >= pc.out_height) return;
    float2 uv = float2(
        (float(tid.x) + 0.5) / float(pc.out_width),
        (float(tid.y) + 0.5) / float(pc.out_height));

    float values[CYNTC_MAX_CHANNELS];
    uint n = cyntcSampleInlineFp16(gAsset, gMipGrids, gLatentBuf, gChannelNorms, gLayers, gFp16Params,
                                   pc.mip_level, uv, values);
    writeOutput(tid, n, values);
}

[shader("compute")]
[numthreads(8, 8, 1)]
public void mainModeADp4a(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.out_width || tid.y >= pc.out_height) return;
    float2 uv = float2(
        (float(tid.x) + 0.5) / float(pc.out_width),
        (float(tid.y) + 0.5) / float(pc.out_height));

    float buf[CYNNL_MAX_HIDDEN];
    cyntcInlineInput(gAsset, gMipGrids, gLatentBuf, pc.mip_level, uv, buf);

    if (gAsset.weight_format == CYNTC_WEIGHT_FP16) {
        cynnlMlpEvalFp16(
            gAsset.num_layers, 0u, gLayers, gFp16Params, cyntcDefaultActParams(), buf);
    } else {
        cynnlMlpEvalDp4a(
            gAsset.num_layers,
            0u, 0u, 0u,
            gLayers,
            gInt8Weights,
            gInt8Scales,
            gMlpFloatParams,
            cyntcDefaultActParams(),
            buf);
    }

    float values[CYNTC_MAX_CHANNELS];
    uint n = cyntcInlineOutput(gAsset, gChannelNorms, buf, values);
    writeOutput(tid, n, values);
}
