// CyNTC - Mode A Accelerated Path: VK_NV_cooperative_vector (Per-Pixel Tensor Core MLP)
// Powered directly by CyNNL's cynnlMlpEvalCoopVec<HidN> with InferencingOptimal layout support!
// License: MIT (Clean-Room)

module cyntc_sample_coopvec;

// Same functions as the public inline module (shaders/public/cyntc_inline_coopvec.slang).
import cyntc_inline_coopvec;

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

    float values[CYNTC_MAX_CHANNELS];
    uint n = cyntcSampleInlineCoopVec(gAsset, gMipGrids, gLatentBuf, gChannelNorms, gCoopLayers, gCoopWeightBytes,
                                      gCoopBiasBytes, pc.use_optimal_layout != 0u, pc.mip_level, uv, values);

    uint pixelIdx = tid.y * pc.out_width + tid.x;
    uint baseOut = pixelIdx * pc.output_stride_floats;
    uint writeCount = min(n, pc.output_stride_floats);
    for (uint c = 0u; c < writeCount; ++c) {
        gOutputBuf[baseOut + c] = values[c];
    }
}
