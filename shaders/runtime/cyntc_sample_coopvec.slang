// CyNTC - Mode A Accelerated Path: VK_NV_cooperative_vector (Per-Pixel Tensor Core MLP)
// Powered directly by CyNNL's cynnlMlpEvalCoopVec<HidN> with InferencingOptimal layout support!
// License: MIT (Clean-Room)

module cyntc_sample_coopvec;

import cynnl;
import cynnl_coopvec;
import cyntc_types;
import cyntc_grid;

struct ModeAPushConstants {
    uint out_width;
    uint out_height;
    uint mip_level;
    uint output_stride_floats;
    uint use_optimal_layout; // 1 = VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_INFERENCING_OPTIMAL_NV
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
[[vk::binding(2, 0)]] StructuredBuffer<CynnlCoopLayerMeta>  gCoopLayers;
[[vk::binding(3, 0)]] ByteAddressBuffer                     gCoopWeightBytes; // InferencingOptimal or RowMajor FP16
[[vk::binding(4, 0)]] ByteAddressBuffer                     gLatentBuf;
[[vk::binding(5, 0)]] StructuredBuffer<CntcChannelNorm>     gChannelNorms;
[[vk::binding(6, 0)]] RWStructuredBuffer<float>             gOutputBuf;
[[vk::binding(7, 0)]] ByteAddressBuffer                     gCoopBiasBytes;

[shader("compute")]
[numthreads(8, 8, 1)]
public void mainModeACoopVec(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.out_width || tid.y >= pc.out_height) {
        return;
    }

    float2 uv = float2(
        (float(tid.x) + 0.5) / float(pc.out_width),
        (float(tid.y) + 0.5) / float(pc.out_height));

    float smallIn[CYNTC_MAX_HIDDEN_DIM];
    cyntcBuildMlpInput(gAsset, gMipGrids, gLatentBuf, pc.mip_level, uv.x, uv.y, smallIn);

    float inputVec[CYNNL_MAX_HIDDEN];
    for (uint i = 0u; i < CYNTC_MAX_HIDDEN_DIM; ++i) inputVec[i] = smallIn[i];
    for (uint i = CYNTC_MAX_HIDDEN_DIM; i < CYNNL_MAX_HIDDEN; ++i) inputVec[i] = 0.0;

    CynnlCoopLayerMeta l0 = gCoopLayers[0u];
    uint paddedIn = l0.paddedIn;
    uint hidDim   = l0.paddedOut;
    bool useOpt   = (pc.use_optimal_layout != 0u);
    CynnlActivationParams ap = cyntcDefaultActParams();

    CoopVec<half, 16> outVec;
    if (hidDim == 16u) {
        outVec = cynnlMlpEvalCoopVec<16>(
            inputVec, paddedIn, gAsset.num_layers, 0u, 0u, 0u, useOpt,
            gCoopLayers, gCoopWeightBytes, gCoopBiasBytes, ap);
    } else if (hidDim == 32u) {
        outVec = cynnlMlpEvalCoopVec<32>(
            inputVec, paddedIn, gAsset.num_layers, 0u, 0u, 0u, useOpt,
            gCoopLayers, gCoopWeightBytes, gCoopBiasBytes, ap);
    } else {
        outVec = cynnlMlpEvalCoopVec<64>(
            inputVec, paddedIn, gAsset.num_layers, 0u, 0u, 0u, useOpt,
            gCoopLayers, gCoopWeightBytes, gCoopBiasBytes, ap);
    }

    uint pixelIdx = tid.y * pc.out_width + tid.x;
    uint baseOut = pixelIdx * pc.output_stride_floats;
    uint writeCount = min(gAsset.num_channels, pc.output_stride_floats);
    for (uint c = 0u; c < writeCount; ++c) {
        float v = float(outVec[int(c)]);
        if (gAsset.apply_denorm != 0u) {
            CntcChannelNorm cn = gChannelNorms[c];
            v = v * cn.scale + cn.bias;
            // HDR_Log channels: back to linear HDR like Modes B/C and the CPU reference decoder
            if (cn.color_space == CYNTC_CS_HDR_LOG) v = cyntcLogToHdr(v);
        }
        gOutputBuf[baseOut + c] = v;
    }
}
