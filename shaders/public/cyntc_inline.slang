// CyNTC - Inline sampling of a neural texture from the host's own shaders (Mode A in any stage).
// License: MIT (Clean-Room)
//
// A host shader evaluates a CyNTC asset where it needs it (material evaluation, path tracing hook,
// ray tracing hit shader...) instead of dispatching Mode A:
//
//     import cyntc_inline;          // FP16 path, any Vulkan 1.3 GPU
//     // or: import cyntc_inline_coopvec;  // + VK_NV_cooperative_vector when the asset is ready
//
//     float values[CYNTC_MAX_CHANNELS];
//     uint n = cyntcSampleInline(asset, flags, mip, uv, values);   // values[0, n): the texels
//
//     // Filtered: one random texel of the trilinear footprint, for a renderer that averages its frames.
//     float lod = cyntcMipLevel(asset, ddx(uv), ddy(uv));
//     n = cyntcSampleInlineStochastic(asset, flags, CYNTC_ADDRESS_REPEAT, uv, lod, rnd3, values);
//
// `asset` is either
//   - CyntcInlineBuffers: the asset's buffers bound by the host (GpuAsset::asset_info_ubo bound as
//     a storage buffer, mip_grids_ssbo, latent_ssbo, channel_norms_ssbo, cynnl_layers_ssbo,
//     cynnl_fp16_params_ssbo, coop_layers_ssbo, the CoopVec weights, fp16_biases_ssbo), or
//   - CyntcInlineAddresses: their device addresses, cyntc::runtime::VulkanRuntime::inlineAddresses()
//     (the C++ struct cyntc::runtime::InlineAddresses, 96 bytes, same order), for a runtime created
//     with RuntimeCreateInfo::device_address_buffers.
// `flags` is VulkanRuntime::inlineFlags(asset): the FP16 module ignores it; the CoopVec module
// takes the CoopVec path when CYNTC_INLINE_FLAG_COOPVEC_READY is set and FP16 otherwise. Both
// modules have the same functions, so a shader switches path by its import alone.
//
// The arithmetic is the one of Mode A (cyntc_sample.slang / cyntc_sample_coopvec.slang call the
// same functions): an inline sample is bit-identical to the Mode A texel of the same path, mip
// and uv. Weights are fixed (inference only): the result depends on nothing but the asset,
// mip, uv and path.

module cyntc_inline;

__exported import cynnl;
__exported import cyntc_types;
import cyntc_grid;

public static const uint CYNTC_INLINE_FLAG_COOPVEC_READY   = 1u; // CoopVec buffers usable on this device
public static const uint CYNTC_INLINE_FLAG_COOPVEC_OPTIMAL = 2u; // CoopVec weights in InferencingOptimal layout

static const uint CYNTC_CS_HDR_LOG = 3u;

// Inverse of hdrToLog (src/core/decoder_cpu.cpp logToHdr): max(exp2(v) - 1, 0), finite for any finite v
public float cyntcLogToHdr(float v) {
    return max(exp2(min(v, 127.0)) - 1.0, 0.0);
}

// Network input of one sample (latent grids + positional encoding), CYNNL_MAX_HIDDEN wide.
public void cyntcInlineInput<TMipGrids : ICynnlArray<CntcMipGridDesc>, TLatent : ICynnlBytes>(
    CntcGpuAssetInfo info,
    TMipGrids mipGrids,
    TLatent latents,
    uint mip,
    float2 uv,
    out float buf[CYNNL_MAX_HIDDEN])
{
    float smallIn[CYNTC_MAX_HIDDEN_DIM];
    cyntcBuildMlpInput(info, mipGrids, latents, mip, uv.x, uv.y, smallIn);
    for (uint i = 0u; i < CYNTC_MAX_HIDDEN_DIM; ++i) buf[i] = smallIn[i];
    for (uint i = CYNTC_MAX_HIDDEN_DIM; i < CYNNL_MAX_HIDDEN; ++i) buf[i] = 0.0;
}

// Network output -> texel values (denormalization, HDR_Log back to linear HDR). Returns the
// channel count; values[n, CYNTC_MAX_CHANNELS) are 0.
public uint cyntcInlineOutput<TNorms : ICynnlArray<CntcChannelNorm>>(
    CntcGpuAssetInfo info,
    TNorms norms,
    float buf[CYNNL_MAX_HIDDEN],
    out float values[CYNTC_MAX_CHANNELS])
{
    uint n = min(info.num_channels, CYNTC_MAX_CHANNELS);
    for (uint c = 0u; c < CYNTC_MAX_CHANNELS; ++c) {
        float v = 0.0;
        if (c < n) {
            v = buf[c];
            if (info.apply_denorm != 0u) {
                CntcChannelNorm cn = norms[c];
                v = v * cn.scale + cn.bias;
                if (cn.color_space == CYNTC_CS_HDR_LOG) v = cyntcLogToHdr(v);
            }
        }
        values[c] = v;
    }
    return n;
}

// One sample on the FP16 path, from any storage.
public uint cyntcSampleInlineFp16<TMipGrids : ICynnlArray<CntcMipGridDesc>, TLatent : ICynnlBytes,
                                  TNorms : ICynnlArray<CntcChannelNorm>, TLayers : ICynnlArray<CynnlLayerDesc>,
                                  TFp16 : ICynnlBytes>(
    CntcGpuAssetInfo info,
    TMipGrids mipGrids,
    TLatent latents,
    TNorms norms,
    TLayers layers,
    TFp16 fp16Params,
    uint mip,
    float2 uv,
    out float values[CYNTC_MAX_CHANNELS])
{
    float buf[CYNNL_MAX_HIDDEN];
    cyntcInlineInput(info, mipGrids, latents, mip, uv, buf);
    cynnlMlpEvalFp16(info.num_layers, 0u, layers, fp16Params, cyntcDefaultActParams(), buf);
    return cyntcInlineOutput(info, norms, buf, values);
}

// The asset's buffers, bound by the host (a variant that does not read a buffer leaves it out
// of its SPIR-V).
public struct CyntcInlineBuffers {
    public StructuredBuffer<CntcGpuAssetInfo> assetInfo;      // GpuAsset::asset_info_ubo (1 element)
    public StructuredBuffer<CntcMipGridDesc> mipGrids;        // mip_grids_ssbo
    public ByteAddressBuffer latents;                         // latent_ssbo
    public StructuredBuffer<CntcChannelNorm> channelNorms;    // channel_norms_ssbo
    public StructuredBuffer<CynnlLayerDesc> layers;           // cynnl_layers_ssbo
    public ByteAddressBuffer fp16Params;                      // cynnl_fp16_params_ssbo
    public StructuredBuffer<CynnlCoopLayerMeta> coopLayers;   // coop_layers_ssbo
    public ByteAddressBuffer coopWeights;                     // coopvec_opt_weights_ssbo (optimal) or fp16_weights_ssbo
    public ByteAddressBuffer coopBiases;                      // fp16_biases_ssbo
};

// Device addresses of the asset's buffers (cyntc::runtime::InlineAddresses).
public struct CyntcInlineAddresses {
    public uint64_t assetInfo;
    public uint64_t mipGrids;
    public uint64_t latents;
    public uint64_t channelNorms;
    public uint64_t layers;
    public uint64_t fp16Params;
    public uint64_t int8Weights;
    public uint64_t int8Scales;
    public uint64_t floatParams;
    public uint64_t coopLayers;
    public uint64_t coopWeights;
    public uint64_t coopBiases;
};

public interface ICyntcInlineAsset {
    public CntcGpuAssetInfo cyntcInfo();
    // One sample on the FP16 path.
    public uint cyntcSampleFp16(uint mip, float2 uv, out float values[CYNTC_MAX_CHANNELS]);
}

public extension CyntcInlineBuffers : ICyntcInlineAsset {
    public CntcGpuAssetInfo cyntcInfo() { return assetInfo[0u]; }
    public uint cyntcSampleFp16(uint mip, float2 uv, out float values[CYNTC_MAX_CHANNELS]) {
        return cyntcSampleInlineFp16(assetInfo[0u], mipGrids, latents, channelNorms, layers, fp16Params,
                                     mip, uv, values);
    }
}

public extension CyntcInlineAddresses : ICyntcInlineAsset {
    public CntcGpuAssetInfo cyntcInfo() { return CynnlArrayAt<CntcGpuAssetInfo>(assetInfo)[0u]; }
    public uint cyntcSampleFp16(uint mip, float2 uv, out float values[CYNTC_MAX_CHANNELS]) {
        return cyntcSampleInlineFp16(CynnlArrayAt<CntcGpuAssetInfo>(assetInfo)[0u],
                                     CynnlArrayAt<CntcMipGridDesc>(mipGrids), CynnlBytesAt(latents),
                                     CynnlArrayAt<CntcChannelNorm>(channelNorms),
                                     CynnlArrayAt<CynnlLayerDesc>(layers), CynnlBytesAt(fp16Params),
                                     mip, uv, values);
    }
}

// One sample of `asset` at (mip, uv): values[0, n) with n the asset's channel count.
public uint cyntcSampleInline<TAsset : ICyntcInlineAsset>(
    TAsset asset,
    uint flags,
    uint mip,
    float2 uv,
    out float values[CYNTC_MAX_CHANNELS])
{
    return asset.cyntcSampleFp16(mip, uv, values);
}

// ---- Filtering ----
//
// The network gives one texel per evaluation: trilinear filtering would take eight. Instead, one
// texel is drawn with its trilinear weight as probability (stochastic texture filtering): the mean
// over frames or paths is the filtered value, for a single evaluation per sample. The noise is
// removed by whatever averages the samples (temporal antialiasing, accumulation). sRGB textures give
// encoded values, as with cyntcSampleInline: decode each sample before it is averaged.

public static const uint CYNTC_ADDRESS_REPEAT = 0u;
public static const uint CYNTC_ADDRESS_CLAMP  = 1u;

// Mip level (with its fraction) a trilinear sampler takes for these derivatives of uv along the
// two axes of the screen: 0 is the full size, num_mips - 1 the smallest level of the asset.
public float cyntcMipLevel(CntcGpuAssetInfo info, float2 duvdx, float2 duvdy) {
    float2 size = float2(float(info.width), float(info.height));
    float2 dx = duvdx * size;
    float2 dy = duvdy * size;
    float level = 0.5 * log2(max(max(dot(dx, dx), dot(dy, dy)), 1.0));
    return min(level, float(info.num_mips - 1u));
}

public float cyntcMipLevel<TAsset : ICyntcInlineAsset>(TAsset asset, float2 duvdx, float2 duvdy) {
    return cyntcMipLevel(asset.cyntcInfo(), duvdx, duvdy);
}

// Draws one texel of the trilinear footprint of (uv, lod): its mip and the uv of its centre.
// rnd: three independent numbers in [0, 1) (x and y: neighbour, z: mip).
public void cyntcStochasticTexel(
    CntcGpuAssetInfo info,
    uint addressMode,
    float2 uv,
    float lod,
    float3 rnd,
    out uint mip,
    out float2 texelUv)
{
    float level = clamp(lod, 0.0, float(info.num_mips - 1u));
    float finer = floor(level);
    mip = uint(finer) + ((rnd.z < level - finer) ? 1u : 0u);

    uint2 size = max(uint2(info.width, info.height) >> mip, uint2(1u, 1u));
    bool repeat = (addressMode == CYNTC_ADDRESS_REPEAT);
    float2 pos = (repeat ? frac(uv) : saturate(uv)) * float2(size) - 0.5;
    float2 cell = floor(pos);
    int2 texel = int2(cell);                 // -1 .. size
    if (rnd.x < pos.x - cell.x) texel.x += 1;
    if (rnd.y < pos.y - cell.y) texel.y += 1;
    uint2 inside = repeat ? uint2(texel + int2(size)) % size
                          : uint2(clamp(texel, int2(0, 0), int2(size) - 1));
    // Same formula as Mode A for the centre of a texel: the value is the one of Mode A, bit for bit.
    texelUv = float2((float(inside.x) + 0.5) / float(size.x), (float(inside.y) + 0.5) / float(size.y));
}

// One texel of `asset` drawn from the trilinear footprint of (uv, lod), with a single evaluation of
// the network. lod: cyntcMipLevel(), or the level of the host's ray cone.
public uint cyntcSampleInlineStochastic<TAsset : ICyntcInlineAsset>(
    TAsset asset,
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
