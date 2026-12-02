// CyNTC - Modes B & C Accelerated Path: VK_KHR_cooperative_matrix (16x16x16 FP16 Tensor Cores / WMMA / DPAS)
// 1 subgroup (32 threads) processes 1 full 4x4 block (M=16 pixels) in 16x16x16 CoopMat tiles,
// then immediately encodes BC1..BC7 or ASTC 4x4 in a single fused pass (zero RGBA in VRAM).
// License: MIT (Clean-Room)

module cyntc_tile_coopmat;

import cyntc_types;
import cyntc_grid;
import cyntc_bcn;
import cyntc_astc;

using namespace linalg;

struct TileDecodeEncodePC {
    int  tile_origin_px_x;
    int  tile_origin_px_y;
    uint tile_blocks_x;
    uint tile_blocks_y;
    uint dst_block_offset_x;
    uint dst_block_offset_y;
    uint dst_row_stride_blocks;
    uint mip_level;
    uint mip_width;
    uint mip_height;
    uint first_channel;
    uint channel_count;
    uint color_space;
    uint target_format;
    uint use_bc7_hints;
    uint hints_mip_byte_offset;
    uint mip_blocks_x;
    uint reserved;
};

// Per-layer offsets into the contiguous FP16 weight & bias buffers (16 bytes per layer)
struct Fp16LayerDesc {
    uint w_half_offset; // element index into gFp16Weights (row-major [outDim x inDim])
    uint b_half_offset; // element index into gFp16Biases  ([outDim])
    uint in_dim;
    uint out_dim;
};

[[vk::push_constant]]
ConstantBuffer<TileDecodeEncodePC> pc;

[[vk::binding(0, 0)]] ConstantBuffer<CntcGpuAssetInfo>      gAsset;
[[vk::binding(1, 0)]] StructuredBuffer<CntcMipGridDesc>     gMipGrids;
[[vk::binding(2, 0)]] StructuredBuffer<CntcGpuMlpHeader>    gMlpHeaders;
[[vk::binding(3, 0)]] StructuredBuffer<Fp16LayerDesc>       gFp16Layers;
[[vk::binding(4, 0)]] ByteAddressBuffer                     gLatentBuf;
[[vk::binding(5, 0)]] StructuredBuffer<CntcChannelNorm>     gChannelNorms;
[[vk::binding(6, 0)]] ByteAddressBuffer                     gBc7Hints;
[[vk::binding(7, 0)]] RWByteAddressBuffer                   gOutBlocks;
[[vk::binding(8, 0)]] RWStructuredBuffer<half>              gFp16Weights;
[[vk::binding(9, 0)]] StructuredBuffer<half>                gFp16Biases;

typealias MatA = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixA>;
typealias MatB = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixB>;
typealias MatC = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixAccumulator>;

// Ping-pong 16 pixels x 64 features in FP16 groupshared (2 KB each = 4 KB total!)
groupshared half sPing[16 * 64];
groupshared half sPong[16 * 64];

float logToHdr(float v) {
    return max(exp2(v) - 1.0, 0.0);
}

uint readHintByte(int blockX, int blockY) {
    if (pc.use_bc7_hints == 0u) return 0xFFu;
    uint mipBlocksY = (pc.mip_height + 3u) >> 2u;
    uint bx = uint(clamp(blockX, 0, int(pc.mip_blocks_x) - 1));
    uint by = uint(clamp(blockY, 0, int(mipBlocksY) - 1));
    uint byteIdx = pc.hints_mip_byte_offset + by * pc.mip_blocks_x + bx;
    uint word = gBc7Hints.Load(byteIdx & ~3u);
    return (word >> ((byteIdx & 3u) * 8u)) & 0xFFu;
}

[shader("compute")]
[numthreads(32, 1, 1)]
public void mainTileBcnCoopMat(
    uint3 groupId : SV_GroupID,
    uint3 ltid    : SV_GroupThreadID)
{
    uint localBlkX = groupId.x;
    uint localBlkY = groupId.y;
    if (localBlkX >= pc.tile_blocks_x || localBlkY >= pc.tile_blocks_y) {
        return;
    }

    uint lane = ltid.x;
    CntcGpuMlpHeader mlp = gMlpHeaders[gAsset.mlp_id];
    uint inDim0 = mlp.layer_dims[0];

    // Step 1: Lanes 0..15 evaluate latent grids + positional encoding for the 16 pixels of this 4x4 block
    if (lane < 16u) {
        uint lx = lane & 3u;
        uint ly = lane >> 2u;
        int px = clamp(pc.tile_origin_px_x + int(localBlkX * 4u + lx), 0, int(pc.mip_width) - 1);
        int py = clamp(pc.tile_origin_px_y + int(localBlkY * 4u + ly), 0, int(pc.mip_height) - 1);
        float2 uv = float2(
            (float(px) + 0.5) / float(pc.mip_width),
            (float(py) + 0.5) / float(pc.mip_height));

        float inputVec[CYNTC_MAX_HIDDEN_DIM];
        cyntcBuildMlpInput(gAsset, gMipGrids, gLatentBuf, pc.mip_level, uv.x, uv.y, inputVec);
        uint paddedIn0 = (inDim0 + 15u) & ~15u;
        for (uint k = 0; k < paddedIn0; ++k) {
            sPing[lane * 64u + k] = (k < inDim0) ? half(inputVec[k]) : half(0.0);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // Step 2: Cooperative Matrix 16x16x16 FP16 MLP inference across the entire 4x4 block (M=16)
    bool pingIsSrc = true;
    uint layerBase = gAsset.mlp_id * CYNTC_MAX_LAYERS;

    for (uint l = 0; l < mlp.num_layers; ++l) {
        Fp16LayerDesc ld = gFp16Layers[layerBase + l];
        uint inDim  = ld.in_dim;
        uint outDim = ld.out_dim;
        bool isLast = (l + 1u == mlp.num_layers);

        for (uint nOff = 0; nOff < outDim; nOff += 16u) {
            MatC acc = MatC(half(0.0));
            for (uint kOff = 0; kOff < inDim; kOff += 16u) {
                MatA a = pingIsSrc
                    ? MatA.Load<CoopMatMatrixLayout.RowMajor>(sPing, kOff, 64u)
                    : MatA.Load<CoopMatMatrixLayout.RowMajor>(sPong, kOff, 64u);

                // W is row-major [outDim x inDim], so W^T [inDim x outDim] is ColumnMajor with stride inDim!
                MatB b = MatB.Load<CoopMatMatrixLayout.ColumnMajor>(
                    gFp16Weights, ld.w_half_offset + nOff * inDim + kOff, inDim);

                acc = coopMatMulAdd<half, false>(a, b, acc);
            }

            if (pingIsSrc) {
                acc.Store<CoopMatMatrixLayout.RowMajor>(sPong, nOff, 64u);
            } else {
                acc.Store<CoopMatMatrixLayout.RowMajor>(sPing, nOff, 64u);
            }
        }
        GroupMemoryBarrierWithGroupSync();

        // Add bias + apply HardSwish/LeakyReLU in parallel across all 32 threads
        uint totalElems = 16u * outDim;
        for (uint idx = lane; idx < totalElems; idx += 32u) {
            uint row = idx / outDim;
            uint col = idx % outDim;
            uint sIdx = row * 64u + col;
            float val = float(pingIsSrc ? sPong[sIdx] : sPing[sIdx]) + float(gFp16Biases[ld.b_half_offset + col]);
            if (!isLast) {
                val = cyntcActivation(val, mlp.activation);
            }
            if (pingIsSrc) sPong[sIdx] = half(val);
            else           sPing[sIdx] = half(val);
        }
        GroupMemoryBarrierWithGroupSync();
        pingIsSrc = !pingIsSrc;
    }

    // Step 3: Lane 0 packs the 16 decoded pixels directly into BC1..BC7 or ASTC 4x4 (zero RGBA in VRAM!)
    if (lane == 0u) {
        float4 blkPx[16];
        for (uint p = 0; p < 16u; ++p) {
            float vals[4] = { 0.0, 0.0, 0.0, 1.0 };
            for (uint lc = 0; lc < pc.channel_count && lc < 4u; ++lc) {
                uint gc = pc.first_channel + lc;
                float v = float(pingIsSrc ? sPing[p * 64u + gc] : sPong[p * 64u + gc]);
                if (gAsset.apply_denorm != 0u) {
                    CntcChannelNorm cn = gChannelNorms[gc];
                    v = v * cn.scale + cn.bias;
                }
                if (pc.color_space == 3u) v = logToHdr(v);
                vals[lc] = v;
            }
            blkPx[p] = float4(vals[0], vals[1], vals[2], vals[3]);
        }

        uint dstBlkX = pc.dst_block_offset_x + localBlkX;
        uint dstBlkY = pc.dst_block_offset_y + localBlkY;
        uint dstLinearBlk = dstBlkY * pc.dst_row_stride_blocks + dstBlkX;

        if (pc.target_format == CYNTC_FMT_BC1) {
            float3 rgb[16];
            for (uint i = 0; i < 16u; ++i) rgb[i] = blkPx[i].xyz;
            gOutBlocks.Store2(dstLinearBlk * 8u, encodeBc1Block(rgb));
        } else if (pc.target_format == CYNTC_FMT_BC4) {
            float r[16];
            for (uint i = 0; i < 16u; ++i) r[i] = blkPx[i].x;
            gOutBlocks.Store2(dstLinearBlk * 8u, encodeBc4Block(r));
        } else if (pc.target_format == CYNTC_FMT_BC3) {
            gOutBlocks.Store4(dstLinearBlk * 16u, encodeBc3Block(blkPx));
        } else if (pc.target_format == CYNTC_FMT_BC5) {
            float2 rg[16];
            for (uint i = 0; i < 16u; ++i) rg[i] = blkPx[i].xy;
            gOutBlocks.Store4(dstLinearBlk * 16u, encodeBc5Block(rg));
        } else if (pc.target_format == CYNTC_FMT_BC6H) {
            float3 rgb[16];
            for (uint i = 0; i < 16u; ++i) rgb[i] = blkPx[i].xyz;
            gOutBlocks.Store4(dstLinearBlk * 16u, encodeBc6hBlock(rgb));
        } else if (pc.target_format == CYNTC_FMT_ASTC_4x4) {
            gOutBlocks.Store4(dstLinearBlk * 16u, encodeAstc4x4Block(blkPx));
        } else {
            int mipBlkX = (pc.tile_origin_px_x + int(localBlkX * 4u)) >> 2;
            int mipBlkY = (pc.tile_origin_px_y + int(localBlkY * 4u)) >> 2;
            uint hint = readHintByte(mipBlkX, mipBlkY);
            gOutBlocks.Store4(dstLinearBlk * 16u, encodeBc7Block(blkPx, hint));
        }
    }
}
