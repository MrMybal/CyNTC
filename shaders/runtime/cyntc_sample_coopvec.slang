// CyNTC - Mode A Accelerated Path: VK_NV_cooperative_vector (Per-Pixel Tensor Core MLP)
// Evaluates Tiny32 (16/32->32->32->16) and Standard64 (32/48->64->64->16) directly in registers
// via coopVecMatMulAdd.
// License: MIT (Clean-Room)

module cyntc_sample_coopvec;

import cyntc_types;
import cyntc_grid;

struct ModeAPushConstants {
    uint out_width;
    uint out_height;
    uint mip_level;
    uint output_stride_floats;
};

struct Fp16LayerDesc {
    uint w_half_offset; // element index in halfs -> byte offset = w_half_offset * 2
    uint b_half_offset; // element index in halfs -> byte offset = b_half_offset * 2
    uint in_dim;
    uint out_dim;
};

[[vk::push_constant]]
ConstantBuffer<ModeAPushConstants> pc;

[[vk::binding(0, 0)]] ConstantBuffer<CntcGpuAssetInfo>      gAsset;
[[vk::binding(1, 0)]] StructuredBuffer<CntcMipGridDesc>     gMipGrids;
[[vk::binding(2, 0)]] StructuredBuffer<CntcGpuMlpHeader>    gMlpHeaders;
[[vk::binding(3, 0)]] StructuredBuffer<Fp16LayerDesc>       gFp16Layers;
[[vk::binding(4, 0)]] ByteAddressBuffer                     gLatentBuf;
[[vk::binding(5, 0)]] StructuredBuffer<CntcChannelNorm>     gChannelNorms;
[[vk::binding(6, 0)]] RWStructuredBuffer<float>             gOutputBuf;
[[vk::binding(7, 0)]] ByteAddressBuffer                     gFp16WeightsBytes;
[[vk::binding(8, 0)]] ByteAddressBuffer                     gFp16BiasesBytes;

CoopVec<half, N> applyActCoopVec<int N>(CoopVec<half, N> v, uint actType) {
    CoopVec<half, N> r;
    [ForceUnroll]
    for (int i = 0; i < N; ++i) {
        r[i] = half(cyntcActivation(float(v[i]), actType));
    }
    return r;
}

CoopVec<half, OutN> linearCoopVec<int InN, int OutN>(
    CoopVec<half, InN> x,
    Fp16LayerDesc ld)
{
    return coopVecMatMulAdd<half, OutN, InN>(
        x,
        CoopVecComponentType.Float16,
        gFp16WeightsBytes,
        ld.w_half_offset * 2u,
        CoopVecComponentType.Float16,
        gFp16BiasesBytes,
        ld.b_half_offset * 2u,
        CoopVecComponentType.Float16,
        CoopVecMatrixLayout.RowMajor,
        false,
        uint(InN) * 2u);
}

[shader("compute")]
[numthreads(8, 8, 1)]
public void mainModeACoopVec(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.out_width || tid.y >= pc.out_height) {
        return;
    }

    float2 uv = float2(
        (float(tid.x) + 0.5) / float(pc.out_width),
        (float(tid.y) + 0.5) / float(pc.out_height));

    float inputVec[CYNTC_MAX_HIDDEN_DIM];
    cyntcBuildMlpInput(gAsset, gMipGrids, gLatentBuf, pc.mip_level, uv.x, uv.y, inputVec);

    CntcGpuMlpHeader mlp = gMlpHeaders[gAsset.mlp_id];
    uint layerBase = gAsset.mlp_id * CYNTC_MAX_LAYERS;
    Fp16LayerDesc l0 = gFp16Layers[layerBase + 0u];
    Fp16LayerDesc l1 = gFp16Layers[layerBase + 1u];
    Fp16LayerDesc l2 = gFp16Layers[layerBase + 2u];

    CoopVec<half, 16> outVec;
    uint inDim = l0.in_dim;
    uint hidDim = l0.out_dim;

    if (hidDim == 32u && inDim == 16u) {
        CoopVec<half, 16> x0;
        [ForceUnroll] for (int i = 0; i < 16; ++i) x0[i] = half(inputVec[i]);
        let h0 = applyActCoopVec<32>(linearCoopVec<16, 32>(x0, l0), mlp.activation);
        let h1 = applyActCoopVec<32>(linearCoopVec<32, 32>(h0, l1), mlp.activation);
        outVec = linearCoopVec<32, 16>(h1, l2);
    } else if (hidDim == 32u && inDim == 32u) {
        CoopVec<half, 32> x0;
        [ForceUnroll] for (int i = 0; i < 32; ++i) x0[i] = half(inputVec[i]);
        let h0 = applyActCoopVec<32>(linearCoopVec<32, 32>(x0, l0), mlp.activation);
        let h1 = applyActCoopVec<32>(linearCoopVec<32, 32>(h0, l1), mlp.activation);
        outVec = linearCoopVec<32, 16>(h1, l2);
    } else if (hidDim == 64u && inDim == 32u) {
        CoopVec<half, 32> x0;
        [ForceUnroll] for (int i = 0; i < 32; ++i) x0[i] = half(inputVec[i]);
        let h0 = applyActCoopVec<64>(linearCoopVec<32, 64>(x0, l0), mlp.activation);
        let h1 = applyActCoopVec<64>(linearCoopVec<64, 64>(h0, l1), mlp.activation);
        outVec = linearCoopVec<64, 16>(h1, l2);
    } else {
        // Standard64 with inDim == 48 (padded to 48)
        CoopVec<half, 48> x0;
        [ForceUnroll] for (int i = 0; i < 48; ++i) x0[i] = half(inputVec[i]);
        let h0 = applyActCoopVec<64>(linearCoopVec<48, 64>(x0, l0), mlp.activation);
        let h1 = applyActCoopVec<64>(linearCoopVec<64, 64>(h0, l1), mlp.activation);
        outVec = linearCoopVec<64, 16>(h1, l2);
    }

    uint pixelIdx = tid.y * pc.out_width + tid.x;
    uint baseOut = pixelIdx * pc.output_stride_floats;
    uint writeCount = min(gAsset.num_channels, pc.output_stride_floats);
    for (uint c = 0; c < writeCount; ++c) {
        float v = float(outVec[int(c)]);
        if (gAsset.apply_denorm != 0u) {
            CntcChannelNorm cn = gChannelNorms[c];
            v = v * cn.scale + cn.bias;
        }
        gOutputBuf[baseOut + c] = v;
    }
}
