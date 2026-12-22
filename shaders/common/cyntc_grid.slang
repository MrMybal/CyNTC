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

// The cells of a latent grid read at a texture coordinate, for the decoders and for the trainer.
// include/cyntc/core/grid_sampling.hpp is the same for the CPU: both must stay equal, or a file does
// not look the same on the CPU and on the GPU.

// Two cells next to each other along one axis, and the weight of the second one.
struct GridAxis {
    uint first;
    uint second;
    float t;
};

GridAxis gridAxis(float coord, uint cells, uint gridFlags) {
    float g = coord * float(cells) - 0.5;
    float f = floor(g);
    int last = int(cells) - 1;
    int i = int(f); // -1 before the centre of the first cell
    int first = clamp(i, 0, last);
    // Files of format 1.x were trained with a second cell counted from the clamped first one.
    int beforeSecond = ((gridFlags & CYNTC_GRID_UNCLAMPED_NEXT) != 0u) ? min(i, last) : first;
    GridAxis a;
    a.first = uint(first);
    a.second = uint(clamp(beforeSecond + 1, 0, last));
    a.t = g - f;
    return a;
}

// Bilinear footprint: cells (y * width + x) and weights of (x0, y0), (x1, y0), (x0, y1), (x1, y1).
public struct CyntcGridFootprint {
    public uint cell00;
    public uint cell10;
    public uint cell01;
    public uint cell11;
    public float w00;
    public float w10;
    public float w01;
    public float w11;
};

public CyntcGridFootprint cyntcGridFootprint(float u, float v, uint width, uint height, uint gridFlags) {
    GridAxis x = gridAxis(u, width, gridFlags);
    GridAxis y = gridAxis(v, height, gridFlags);
    CyntcGridFootprint f;
    f.cell00 = y.first * width + x.first;
    f.cell10 = y.first * width + x.second;
    f.cell01 = y.second * width + x.first;
    f.cell11 = y.second * width + x.second;
    f.w00 = (1.0 - x.t) * (1.0 - y.t);
    f.w10 = x.t * (1.0 - y.t);
    f.w01 = (1.0 - x.t) * y.t;
    f.w11 = x.t * y.t;
    return f;
}

public void cyntcSampleGridBilinear<TLatent : ICynnlBytes>(
    TLatent latentBuf,
    uint grid_byte_offset,
    uint gw,
    uint gh,
    uint channels,
    uint latent_format,
    uint grid_flags,
    float u,
    float v,
    uint dst_offset,
    inout float out_vec[CYNTC_MAX_HIDDEN_DIM])
{
    CyntcGridFootprint f = cyntcGridFootprint(u, v, gw, gh, grid_flags);

    for (uint c = 0; c < channels; c += 4) {
        float4 v00, v10, v01, v11;
        readLatentChunk4(latentBuf, grid_byte_offset, f.cell00, channels, c, latent_format, v00);
        readLatentChunk4(latentBuf, grid_byte_offset, f.cell10, channels, c, latent_format, v10);
        readLatentChunk4(latentBuf, grid_byte_offset, f.cell01, channels, c, latent_format, v01);
        readLatentChunk4(latentBuf, grid_byte_offset, f.cell11, channels, c, latent_format, v11);

        float4 val = f.w00 * v00 + f.w10 * v10 + f.w01 * v01 + f.w11 * v11;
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
        asset.grid0_channels, asset.latent_format, asset.grid_flags, u, v, 0u, inputVec);

    cyntcSampleGridBilinear(
        latentBuf, mg.g1_byte_offset, mg.g1_width, mg.g1_height,
        asset.grid1_channels, asset.latent_format, asset.grid_flags, u, v, asset.grid0_channels, inputVec);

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
