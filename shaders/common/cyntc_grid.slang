// CyNTC - Latent grid bilinear sampling & positional encoding
// License: MIT (Clean-Room)
//
// Generic over where the asset lives (CyNNL 0.4 interfaces): bound buffers (ByteAddressBuffer,
// StructuredBuffer<T>) or device addresses (CynnlBytesAt, CynnlArrayAt<T>). Same arithmetic.

module cyntc_grid;

import cynnl;
import cyntc_types;

public void cyntcComputePositionalEncoding(
    float fx,
    float fy,
    float lod_norm,
    uint pos_dims,
    uint dst_offset,
    inout float out_vec[CYNTC_MAX_HIDDEN_DIM])
{
    // Strictly sub-Nyquist multi-scale triangle waves (periods 4..16 px for scale_log2>=2):
    // zero aliasing at native pixel centers AND smooth interpolation on arbitrary sub-pixel UVs / dynamic upscale!
    float lod_s = 2.0 * lod_norm - 1.0;
    if (pos_dims >= 8) {
        if (pos_dims == 8) {
            out_vec[dst_offset + 0] = triSigned(fx * 0.5);
            out_vec[dst_offset + 1] = triSigned(fx * 0.5 + 0.25);
            out_vec[dst_offset + 2] = triSigned(fy * 0.5);
            out_vec[dst_offset + 3] = triSigned(fy * 0.5 + 0.25);
            out_vec[dst_offset + 4] = triSigned(fx);
            out_vec[dst_offset + 5] = triSigned(fy);
            out_vec[dst_offset + 6] = lod_s;
            out_vec[dst_offset + 7] = lod_s * lod_s * 2.0 - 1.0;
            return;
        }
        out_vec[dst_offset + 0] = triSigned(fx * 0.25);
        out_vec[dst_offset + 1] = triSigned(fx * 0.25 + 0.25);
        out_vec[dst_offset + 2] = triSigned(fy * 0.25);
        out_vec[dst_offset + 3] = triSigned(fy * 0.25 + 0.25);
        out_vec[dst_offset + 4] = triSigned(fx * 0.5);
        out_vec[dst_offset + 5] = triSigned(fx * 0.5 + 0.25);
        out_vec[dst_offset + 6] = triSigned(fy * 0.5);
        out_vec[dst_offset + 7] = triSigned(fy * 0.5 + 0.25);
    }
    if (pos_dims >= 16) {
        out_vec[dst_offset + 8]  = triSigned(fx);
        out_vec[dst_offset + 9]  = triSigned(fx + 0.25);
        out_vec[dst_offset + 10] = triSigned(fy);
        out_vec[dst_offset + 11] = triSigned(fy + 0.25);
        out_vec[dst_offset + 12] = triSigned((fx + fy) * 0.5);
        out_vec[dst_offset + 13] = triSigned((fx - fy) * 0.5);
        out_vec[dst_offset + 14] = lod_s;
        out_vec[dst_offset + 15] = lod_s * lod_s * 2.0 - 1.0;
    }
}

void readLatentChunk4<TLatent : ICynnlBytes>(
    TLatent latentBuf,
    uint grid_byte_offset,
    uint texel_index,
    uint num_channels,
    uint c_base,
    uint latent_format,
    out float4 result)
{
    uint elem_idx = texel_index * num_channels + c_base;
    if (latent_format == CYNTC_LATENT_FP16) {
        uint byte_off = grid_byte_offset + elem_idx * 2u;
        float2 lo = unpackFp16x2(latentBuf.Load(byte_off));
        float2 hi = unpackFp16x2(latentBuf.Load(byte_off + 4u));
        result = float4(lo.x, lo.y, hi.x, hi.y);
    } else {
        uint byte_off = grid_byte_offset + elem_idx;
        result = unpackInt8x4(latentBuf.Load(byte_off)) * (1.0 / 127.0);
    }
}

public void cyntcSampleGridBilinear<TLatent : ICynnlBytes>(
    TLatent latentBuf,
    uint grid_byte_offset,
    uint gw,
    uint gh,
    uint channels,
    uint latent_format,
    float u,
    float v,
    uint dst_offset,
    inout float out_vec[CYNTC_MAX_HIDDEN_DIM])
{
    float gx = u * float(gw) - 0.5;
    float gy = v * float(gh) - 0.5;

    float fx = floor(gx);
    float fy = floor(gy);
    float tx = gx - fx;
    float ty = gy - fy;

    int ix0 = clamp(int(fx), 0, int(gw) - 1);
    int iy0 = clamp(int(fy), 0, int(gh) - 1);
    int ix1 = clamp(ix0 + 1, 0, int(gw) - 1);
    int iy1 = clamp(iy0 + 1, 0, int(gh) - 1);

    float w00 = (1.0 - tx) * (1.0 - ty);
    float w10 = tx * (1.0 - ty);
    float w01 = (1.0 - tx) * ty;
    float w11 = tx * ty;

    uint t00 = uint(iy0) * gw + uint(ix0);
    uint t10 = uint(iy0) * gw + uint(ix1);
    uint t01 = uint(iy1) * gw + uint(ix0);
    uint t11 = uint(iy1) * gw + uint(ix1);

    for (uint c = 0; c < channels; c += 4) {
        float4 v00, v10, v01, v11;
        readLatentChunk4(latentBuf, grid_byte_offset, t00, channels, c, latent_format, v00);
        readLatentChunk4(latentBuf, grid_byte_offset, t10, channels, c, latent_format, v10);
        readLatentChunk4(latentBuf, grid_byte_offset, t01, channels, c, latent_format, v01);
        readLatentChunk4(latentBuf, grid_byte_offset, t11, channels, c, latent_format, v11);

        float4 val = w00 * v00 + w10 * v10 + w01 * v01 + w11 * v11;
        out_vec[dst_offset + c + 0] = val.x;
        out_vec[dst_offset + c + 1] = val.y;
        out_vec[dst_offset + c + 2] = val.z;
        out_vec[dst_offset + c + 3] = val.w;
    }
}

public void cyntcBuildMlpInput<TMipGrids : ICynnlArray<CntcMipGridDesc>, TLatent : ICynnlBytes>(
    CntcGpuAssetInfo asset,
    TMipGrids mipGrids,
    TLatent latentBuf,
    uint mip,
    float u,
    float v,
    out float inputVec[CYNTC_MAX_HIDDEN_DIM])
{
    for (uint i = 0; i < CYNTC_MAX_HIDDEN_DIM; ++i) {
        inputVec[i] = 0.0;
    }

    uint safe_mip = min(mip, asset.num_mips - 1u);
    CntcMipGridDesc mg = mipGrids[safe_mip];

    cyntcSampleGridBilinear(
        latentBuf, mg.g0_byte_offset, mg.g0_width, mg.g0_height,
        asset.grid0_channels, asset.latent_format, u, v, 0u, inputVec);

    cyntcSampleGridBilinear(
        latentBuf, mg.g1_byte_offset, mg.g1_width, mg.g1_height,
        asset.grid1_channels, asset.latent_format, u, v, asset.grid0_channels, inputVec);

    float fx = u * float(mg.g0_width);
    float fy = v * float(mg.g0_height);
    float lod_norm = (asset.num_mips > 1u) ? (float(safe_mip) / float(asset.num_mips - 1u)) : 0.0;

    cyntcComputePositionalEncoding(
        fx, fy, lod_norm, asset.pos_encoding_dims,
        asset.grid0_channels + asset.grid1_channels, inputVec);
}

// Differentiable bilinear interpolation helper for GPU training (bwd_diff)
[Differentiable]
public float cyntcBilerp4(
    float v00, float v10, float v01, float v11,
    no_diff float w00, no_diff float w10, no_diff float w01, no_diff float w11)
{
    return w00 * v00 + w10 * v10 + w01 * v01 + w11 * v11;
}
