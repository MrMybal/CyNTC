// CyNTC - Inline sampling, VK_NV_cooperative_vector path (see cyntc_inline.slang).
// License: MIT (Clean-Room)
//
// Same functions as cyntc_inline: cyntcSampleInline(asset, flags, mip, uv, values) and
// cyntcSampleInlineStochastic(asset, flags, addressMode, uv, lod, rnd, values) take the CoopVec path when flags has CYNTC_INLINE_FLAG_COOPVEC_READY (VulkanRuntime::inlineFlags), the
// FP16 path otherwise. Needs a SPIR-V 1.6 profile with the spvCooperativeVectorNV capability.

module cyntc_inline_coopvec;

__exported import cyntc_inline;
__exported import cynnl_coopvec;

// One sample on the CoopVec path, from any storage (padded hidden width 16, 32 or 64).
public uint cyntcSampleInlineCoopVec<TMipGrids : ICynnlArray<CntcMipGridDesc>, TLatent : ICynnlBytes,
                                     TNorms : ICynnlArray<CntcChannelNorm>,
                                     TCoopLayers : ICynnlArray<CynnlCoopLayerMeta>, TCoopBytes : ICynnlCoopVecBytes>(
    CntcGpuAssetInfo info,
    TMipGrids mipGrids,
    TLatent latents,
    TNorms norms,
    TCoopLayers coopLayers,
    TCoopBytes coopWeights,
    TCoopBytes coopBiases,
    bool useOptimalLayout,
    uint mip,
    float2 uv,
    out float values[CYNTC_MAX_CHANNELS])
{
    float inputVec[CYNNL_MAX_HIDDEN];
    cyntcInlineInput(info, mipGrids, latents, mip, uv, inputVec);

    CynnlCoopLayerMeta l0 = coopLayers[0u];
    uint paddedIn = l0.paddedIn;
    uint hidDim = l0.paddedOut;
    CynnlActivationParams ap = cyntcDefaultActParams();

    CoopVec<half, 16> outVec;
    if (hidDim == 16u) {
        outVec = cynnlMlpEvalCoopVec<16>(inputVec, paddedIn, info.num_layers, 0u, 0u, 0u, useOptimalLayout,
                                         coopLayers, coopWeights, coopBiases, ap);
    } else if (hidDim == 32u) {
        outVec = cynnlMlpEvalCoopVec<32>(inputVec, paddedIn, info.num_layers, 0u, 0u, 0u, useOptimalLayout,
                                         coopLayers, coopWeights, coopBiases, ap);
    } else {
        outVec = cynnlMlpEvalCoopVec<64>(inputVec, paddedIn, info.num_layers, 0u, 0u, 0u, useOptimalLayout,
                                         coopLayers, coopWeights, coopBiases, ap);
    }

    float buf[CYNNL_MAX_HIDDEN];
    for (uint i = 0u; i < CYNNL_MAX_HIDDEN; ++i) buf[i] = (i < 16u) ? float(outVec[int(i)]) : 0.0;
    return cyntcInlineOutput(info, norms, buf, values);
}

public uint cyntcSampleInline(
    CyntcInlineBuffers asset,
    uint flags,
    uint mip,
    float2 uv,
    out float values[CYNTC_MAX_CHANNELS])
{
    if ((flags & CYNTC_INLINE_FLAG_COOPVEC_READY) != 0u) {
        return cyntcSampleInlineCoopVec(asset.assetInfo[0u], asset.mipGrids, asset.latents, asset.channelNorms,
                                        asset.coopLayers, asset.coopWeights, asset.coopBiases,
                                        (flags & CYNTC_INLINE_FLAG_COOPVEC_OPTIMAL) != 0u, mip, uv, values);
    }
    return asset.cyntcSampleFp16(mip, uv, values);
}

public uint cyntcSampleInline(
    CyntcInlineAddresses asset,
    uint flags,
    uint mip,
    float2 uv,
    out float values[CYNTC_MAX_CHANNELS])
{
    if ((flags & CYNTC_INLINE_FLAG_COOPVEC_READY) != 0u) {
        return cyntcSampleInlineCoopVec(CynnlArrayAt<CntcGpuAssetInfo>(asset.assetInfo)[0u],
                                        CynnlArrayAt<CntcMipGridDesc>(asset.mipGrids), CynnlBytesAt(asset.latents),
                                        CynnlArrayAt<CntcChannelNorm>(asset.channelNorms),
                                        CynnlArrayAt<CynnlCoopLayerMeta>(asset.coopLayers),
                                        CynnlBytesAt(asset.coopWeights), CynnlBytesAt(asset.coopBiases),
                                        (flags & CYNTC_INLINE_FLAG_COOPVEC_OPTIMAL) != 0u, mip, uv, values);
    }
    return asset.cyntcSampleFp16(mip, uv, values);
}

public uint cyntcSampleInlineStochastic(
    CyntcInlineBuffers asset,
    uint flags,
    uint addressMode,
    float2 uv,
    float lod,
    float3 rnd,
    out float values[CYNTC_MAX_CHANNELS])
{
    uint mip;
    float2 texelUv;
    cyntcStochasticTexel(asset.cyntcInfo(), addressMode, uv, lod, rnd, mip, texelUv);
    return cyntcSampleInline(asset, flags, mip, texelUv, values);
}

public uint cyntcSampleInlineStochastic(
    CyntcInlineAddresses asset,
    uint flags,
    uint addressMode,
    float2 uv,
    float lod,
    float3 rnd,
    out float values[CYNTC_MAX_CHANNELS])
{
    uint mip;
    float2 texelUv;
    cyntcStochasticTexel(asset.cyntcInfo(), addressMode, uv, lod, rnd, mip, texelUv);
    return cyntcSampleInline(asset, flags, mip, texelUv, values);
}
