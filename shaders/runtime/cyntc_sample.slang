// CyNTC - Mode A: Inference on Sample (direct shader sampling without BCn/ASTC)
// Reusable function cyntcSample<TBackend> + precompiled compute entry points (FP16 & DP4a).
// License: MIT (Clean-Room)

module cyntc_sample;

import cyntc_types;
import cyntc_grid;
import cyntc_mlp_backend;

// Generic, engine-agnostic sampling function callable from any fragment or compute shader
public void cyntcSample<TBackend : ICyntcMlpBackend>(
    CntcGpuAssetInfo asset,
    StructuredBuffer<CntcMipGridDesc> mipGrids,
    StructuredBuffer<CntcGpuMlpHeader> mlpHeaders,
    ByteAddressBuffer mlpPayload,
    ByteAddressBuffer latentBuf,
    StructuredBuffer<CntcChannelNorm> channelNorms,
    float2 uv,
    uint mip,
    out float outChannels[CYNTC_MAX_OUT_DIM])
{
    float inputVec[CYNTC_MAX_HIDDEN_DIM];
    cyntcBuildMlpInput(asset, mipGrids, latentBuf, mip, uv.x, uv.y, inputVec);

    // Lookup MLP header by mlp_id (direct index when mlp_id matches table slot, linear fallback)
    CntcGpuMlpHeader mlp = mlpHeaders[asset.mlp_id];
    TBackend.evalPixel(mlp, mlpPayload, inputVec, outChannels);

    if (asset.apply_denorm != 0u) {
        for (uint c = 0; c < asset.num_channels; ++c) {
            CntcChannelNorm cn = channelNorms[c];
            outChannels[c] = outChannels[c] * cn.scale + cn.bias;
        }
    }
}

// =============================================================================
// Descriptor bindings for standalone Mode A compute evaluation & benchmarks
// =============================================================================

struct ModeAPushConstants {
    uint out_width;
    uint out_height;
    uint mip_level;
    uint output_stride_floats; // usually num_channels (or 4 for RGBA benchmark)
};

[[vk::push_constant]]
ConstantBuffer<ModeAPushConstants> pc;

[[vk::binding(0, 0)]] ConstantBuffer<CntcGpuAssetInfo>      gAsset;
[[vk::binding(1, 0)]] StructuredBuffer<CntcMipGridDesc>     gMipGrids;
[[vk::binding(2, 0)]] StructuredBuffer<CntcGpuMlpHeader>    gMlpHeaders;
[[vk::binding(3, 0)]] ByteAddressBuffer                     gMlpPayload;
[[vk::binding(4, 0)]] ByteAddressBuffer                     gLatentBuf;
[[vk::binding(5, 0)]] StructuredBuffer<CntcChannelNorm>     gChannelNorms;
[[vk::binding(6, 0)]] RWStructuredBuffer<float>             gOutputBuf;

void runModeA<TBackend : ICyntcMlpBackend>(uint3 tid) {
    if (tid.x >= pc.out_width || tid.y >= pc.out_height) {
        return;
    }

    float2 uv = float2(
        (float(tid.x) + 0.5) / float(pc.out_width),
        (float(tid.y) + 0.5) / float(pc.out_height));

    float channels[CYNTC_MAX_OUT_DIM];
    cyntcSample<TBackend>(
        gAsset, gMipGrids, gMlpHeaders, gMlpPayload, gLatentBuf, gChannelNorms,
        uv, pc.mip_level, channels);

    uint pixelIdx = tid.y * pc.out_width + tid.x;
    uint baseOut = pixelIdx * pc.output_stride_floats;
    uint writeCount = min(gAsset.num_channels, pc.output_stride_floats);
    for (uint c = 0; c < writeCount; ++c) {
        gOutputBuf[baseOut + c] = channels[c];
    }
}

[shader("compute")]
[numthreads(8, 8, 1)]
public void mainModeAFp16(uint3 tid : SV_DispatchThreadID) {
    runModeA<CyntcFp16Backend>(tid);
}

[shader("compute")]
[numthreads(8, 8, 1)]
public void mainModeADp4a(uint3 tid : SV_DispatchThreadID) {
    runModeA<CyntcDp4aBackend>(tid);
}
