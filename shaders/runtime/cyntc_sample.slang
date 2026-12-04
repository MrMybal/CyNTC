// CyNTC - Mode A: Inference on Sample (direct shader sampling without BCn/ASTC)
// Powered by CyNNL public inline Slang evaluators (cynnlMlpEvalFp16 & cynnlMlpEvalDp4a).
// License: MIT (Clean-Room)

module cyntc_sample;

import cynnl;
import cyntc_types;
import cyntc_grid;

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

static const uint CYNTC_CS_HDR_LOG = 3u;

// Inverse of hdrToLog (src/core/decoder_cpu.cpp logToHdr): max(exp2(v) - 1, 0)
float cyntcLogToHdr(float v) {
    return max(exp2(v) - 1.0, 0.0);
}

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

void buildCynnlInput(uint mip, float2 uv, out float buf[CYNNL_MAX_HIDDEN]) {
    float smallIn[CYNTC_MAX_HIDDEN_DIM];
    cyntcBuildMlpInput(gAsset, gMipGrids, gLatentBuf, mip, uv.x, uv.y, smallIn);
    for (uint i = 0u; i < CYNTC_MAX_HIDDEN_DIM; ++i) buf[i] = smallIn[i];
    for (uint i = CYNTC_MAX_HIDDEN_DIM; i < CYNNL_MAX_HIDDEN; ++i) buf[i] = 0.0;
}

void writeDenormOutput(uint3 tid, float buf[CYNNL_MAX_HIDDEN]) {
    uint pixelIdx = tid.y * pc.out_width + tid.x;
    uint baseOut = pixelIdx * pc.output_stride_floats;
    uint writeCount = min(gAsset.num_channels, pc.output_stride_floats);
    for (uint c = 0u; c < writeCount; ++c) {
        float v = buf[c];
        if (gAsset.apply_denorm != 0u) {
            CntcChannelNorm cn = gChannelNorms[c];
            v = v * cn.scale + cn.bias;
            // HDR_Log channels: back to linear HDR like Modes B/C and the CPU reference decoder
            if (cn.color_space == CYNTC_CS_HDR_LOG) v = cyntcLogToHdr(v);
        }
        gOutputBuf[baseOut + c] = v;
    }
}

[shader("compute")]
[numthreads(8, 8, 1)]
public void mainModeAFp16(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.out_width || tid.y >= pc.out_height) return;
    float2 uv = float2(
        (float(tid.x) + 0.5) / float(pc.out_width),
        (float(tid.y) + 0.5) / float(pc.out_height));

    float buf[CYNNL_MAX_HIDDEN];
    buildCynnlInput(pc.mip_level, uv, buf);

    cynnlMlpEvalFp16(
        gAsset.num_layers,
        0u,
        gLayers,
        gFp16Params,
        cyntcDefaultActParams(),
        buf);

    writeDenormOutput(tid, buf);
}

[shader("compute")]
[numthreads(8, 8, 1)]
public void mainModeADp4a(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.out_width || tid.y >= pc.out_height) return;
    float2 uv = float2(
        (float(tid.x) + 0.5) / float(pc.out_width),
        (float(tid.y) + 0.5) / float(pc.out_height));

    float buf[CYNNL_MAX_HIDDEN];
    buildCynnlInput(pc.mip_level, uv, buf);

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

    writeDenormOutput(tid, buf);
}
