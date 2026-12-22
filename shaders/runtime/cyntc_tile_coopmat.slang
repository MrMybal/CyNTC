// CyNTC - Modes B & C Accelerated Path: VK_KHR_cooperative_matrix (16x16x16 FP16 Tensor Cores / WMMA / DPAS)
// Optimizations:
//   1. Fused 1-pass Multi-Output PBR (1..4 logical textures encoded in parallel from 1 MLP pass!)
//   2. Full 32-lane occupancy in Step 1 (latents) & 2x MatB weight reuse in registers across 2x16-pixel tiles!
//   3. Native ASTC 6x6 CoopMat super-block (2x2 blocks = 144 pixels = 9 exact MatA 16x16 tiles, 0 waste,
//      4..16 parallel encoder lanes in Step 3!).
//   4. Dynamic output resolution upscaling (auto-disabling BCH7 hints when scaled).
// License: MIT (Clean-Room)

module cyntc_tile_coopmat;

import cynnl;
import cyntc_types;
import cyntc_grid;
import cyntc_bcn;
import cyntc_astc;

using namespace linalg;

struct TileOutputDesc {
    uint packed_meta;           // [0..7]=first_ch, [8..15]=ch_count, [16..23]=color_space, [24..31]=target_format
    uint hints_info;            // bit31=use_bc7_hints, [0..30]=hints_mip_byte_offset
    uint dst_block_xy;          // [0..15]=dst_block_offset_x, [16..31]=dst_block_offset_y
    uint dst_row_stride_blocks;
};

struct TileDecodeEncodePC {
    int  tile_origin_px_x;
    int  tile_origin_px_y;
    uint tile_blocks_x;
    uint tile_blocks_y;
    uint mip_level;
    uint target_width;
    uint target_height;
    uint mip_blocks_x;
    uint output_count;          // 1..4 simultaneous logical outputs
    uint reserved0;
    uint reserved1;
    uint reserved2;
    TileOutputDesc outputs[4];
};

[[vk::push_constant]]
ConstantBuffer<TileDecodeEncodePC> pc;

[[vk::binding(0, 0)]]  ConstantBuffer<CntcGpuAssetInfo>      gAsset;
[[vk::binding(1, 0)]]  StructuredBuffer<CntcMipGridDesc>     gMipGrids;
[[vk::binding(2, 0)]]  StructuredBuffer<CntcCoopLayerMeta>   gCoopLayers;
[[vk::binding(3, 0)]]  RWStructuredBuffer<half>              gFp16Weights;
[[vk::binding(4, 0)]]  ByteAddressBuffer                     gLatentBuf;
[[vk::binding(5, 0)]]  StructuredBuffer<CntcChannelNorm>     gChannelNorms;
[[vk::binding(6, 0)]]  ByteAddressBuffer                     gBc7Hints;
[[vk::binding(7, 0)]]  RWByteAddressBuffer                   gOutBlocks0;
[[vk::binding(8, 0)]]  StructuredBuffer<half>                gFp16Biases;
[[vk::binding(9, 0)]]  RWByteAddressBuffer                   gOutBlocks1;
[[vk::binding(10, 0)]] RWByteAddressBuffer                   gOutBlocks2;
[[vk::binding(11, 0)]] RWByteAddressBuffer                   gOutBlocks3;

typealias MatA = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixA>;
typealias MatB = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixB>;
typealias MatC = CoopMat<half, MemoryScope.Subgroup, 16, 16, CoopMatMatrixUse.MatrixAccumulator>;

// Ping-pong 32 pixels (2 x 16-pixel MatA tiles!) x 64 features in FP16 = 4 KB + 4 KB = 8 KB
groupshared half sPing[32 * 64];
groupshared half sPong[32 * 64];
// Output cache for ASTC 6x6 super-block (2x2 blocks = 144 pixels x 16 channels = 4608 B; total 12.5 KB < 16 KB)
groupshared half sAstcOut[144 * 16];

float logToHdr(float v) {
    return max(exp2(min(v, 127.0)) - 1.0, 0.0); // finite for any finite v
}

// Output not encoded by this dispatch (it belongs to the other block-size group of a mixed request)
static const uint CYNTC_FMT_SKIP = 0xFFu;

void storeOut2(uint outIdx, uint byteOff, uint2 val) {
    if (outIdx == 0u) gOutBlocks0.Store2(byteOff, val);
    else if (outIdx == 1u) gOutBlocks1.Store2(byteOff, val);
    else if (outIdx == 2u) gOutBlocks2.Store2(byteOff, val);
    else gOutBlocks3.Store2(byteOff, val);
}

void storeOut4(uint outIdx, uint byteOff, uint4 val) {
    if (outIdx == 0u) gOutBlocks0.Store4(byteOff, val);
    else if (outIdx == 1u) gOutBlocks1.Store4(byteOff, val);
    else if (outIdx == 2u) gOutBlocks2.Store4(byteOff, val);
    else gOutBlocks3.Store4(byteOff, val);
}

uint readHintByte(uint hintsInfo, int blockX, int blockY) {
    if ((hintsInfo & 0x80000000u) == 0u) return 0xFFu;
    uint hintsOff = hintsInfo & 0x7FFFFFFFu;
    uint mipBlocksY = (pc.target_height + 3u) >> 2u;
    // The border of a tile that repeats has the blocks of the opposite edge, unless the size is not a
    // multiple of 4: the blocks there are cut elsewhere and have no hint.
    bool outX = blockX < 0 || blockX >= int(pc.mip_blocks_x);
    bool outY = blockY < 0 || blockY >= int(mipBlocksY);
    if ((outX && (gAsset.grid_flags & CYNTC_GRID_WRAP_X) != 0u && (pc.target_width & 3u) != 0u) ||
        (outY && (gAsset.grid_flags & CYNTC_GRID_WRAP_Y) != 0u && (pc.target_height & 3u) != 0u)) {
        return 0xFFu;
    }
    uint bx = uint(cyntcEdgeIndex(blockX, pc.mip_blocks_x, gAsset.grid_flags, CYNTC_GRID_WRAP_X));
    uint by = uint(cyntcEdgeIndex(blockY, mipBlocksY, gAsset.grid_flags, CYNTC_GRID_WRAP_Y));
    uint byteIdx = hintsOff + by * pc.mip_blocks_x + bx;
    uint word = gBc7Hints.Load(byteIdx & ~3u);
    return (word >> ((byteIdx & 3u) * 8u)) & 0xFFu;
}

// Evaluates the full CyNNL MLP via CoopMat 16x16x16 on 32 pixels (2 x 16-pixel tiles) simultaneously,
// loading MatB weights ONCE per (nOff, kOff) and reusing them across both MatA tiles!
// Returns true if final decoded channels reside in sPing, false if in sPong.
bool runCoopMatMlp32(uint lane, bool twoTiles) {
    bool pingIsSrc = true;
    CynnlActivationParams ap = cyntcDefaultActParams();
    uint numRows = twoTiles ? 32u : 16u;

    for (uint l = 0u; l < gAsset.num_layers; ++l) {
        CntcCoopLayerMeta ld = gCoopLayers[l];
        uint paddedIn = ld.paddedIn;
        uint outDim   = ld.outDim;

        for (uint nOff = 0u; nOff < outDim; nOff += 16u) {
            MatC acc0 = MatC(half(0.0));
            MatC acc1 = MatC(half(0.0));
            for (uint kOff = 0u; kOff < paddedIn; kOff += 16u) {
                MatB b = MatB.Load<CoopMatMatrixLayout.ColumnMajor>(
                    gFp16Weights, ld.dstWeightHalfOff + nOff * paddedIn + kOff, paddedIn);

                MatA a0 = pingIsSrc
                    ? MatA.Load<CoopMatMatrixLayout.RowMajor>(sPing, kOff, 64u)
                    : MatA.Load<CoopMatMatrixLayout.RowMajor>(sPong, kOff, 64u);
                acc0 = coopMatMulAdd<half, false>(a0, b, acc0);

                if (twoTiles) {
                    MatA a1 = pingIsSrc
                        ? MatA.Load<CoopMatMatrixLayout.RowMajor>(sPing, 16u * 64u + kOff, 64u)
                        : MatA.Load<CoopMatMatrixLayout.RowMajor>(sPong, 16u * 64u + kOff, 64u);
                    acc1 = coopMatMulAdd<half, false>(a1, b, acc1);
                }
            }

            if (pingIsSrc) {
                acc0.Store<CoopMatMatrixLayout.RowMajor>(sPong, nOff, 64u);
                if (twoTiles) acc1.Store<CoopMatMatrixLayout.RowMajor>(sPong, 16u * 64u + nOff, 64u);
            } else {
                acc0.Store<CoopMatMatrixLayout.RowMajor>(sPing, nOff, 64u);
                if (twoTiles) acc1.Store<CoopMatMatrixLayout.RowMajor>(sPing, 16u * 64u + nOff, 64u);
            }
        }
        GroupMemoryBarrierWithGroupSync();

        // Add bias + CyNNL activation across all 32 lanes
        uint totalElems = numRows * outDim;
        for (uint idx = lane; idx < totalElems; idx += 32u) {
            uint row = idx / outDim;
            uint col = idx % outDim;
            uint sIdx = row * 64u + col;
            float val = float(pingIsSrc ? sPong[sIdx] : sPing[sIdx]) + float(gFp16Biases[ld.dstBiasHalfOff + col]);
            val = cynnlActivateForward(ld.activation, val, ap);
            if (pingIsSrc) sPong[sIdx] = half(val);
            else           sPing[sIdx] = half(val);
        }
        GroupMemoryBarrierWithGroupSync();
        pingIsSrc = !pingIsSrc;
    }
    return pingIsSrc;
}

// =============================================================================
// Entry 1: BC1..BC7 & ASTC 4x4 (2 horizontal 4x4 blocks = 32 pixels / workgroup)
//   - Step 1: 32/32 lanes active evaluating latents (100% occupancy!)
//   - Step 2: 2x MatB weight reuse in registers across both 4x4 blocks!
//   - Step 3: 2 * output_count lanes encode blocks & PBR maps in parallel!
// =============================================================================
[shader("compute")]
[numthreads(32, 1, 1)]
public void mainTileBcnCoopMat(
    uint3 groupId : SV_GroupID,
    uint3 ltid    : SV_GroupThreadID)
{
    uint baseBlkX = groupId.x * 2u;
    uint localBlkY = groupId.y;
    if (baseBlkX >= pc.tile_blocks_x || localBlkY >= pc.tile_blocks_y) {
        return;
    }

    uint lane = ltid.x;
    uint blkSub = lane >> 4u;    // 0 = left 4x4 block, 1 = right 4x4 block
    uint pxInBlk = lane & 15u;   // 0..15
    uint localBlkX = min(baseBlkX + blkSub, pc.tile_blocks_x - 1u);

    CntcCoopLayerMeta l0 = gCoopLayers[0u];
    uint inDim0 = l0.inDim;
    uint paddedIn0 = l0.paddedIn;

    // Step 1: ALL 32 lanes evaluate latent grids + positional encoding simultaneously!
    {
        uint lx = pxInBlk & 3u;
        uint ly = pxInBlk >> 2u;
        int px = cyntcEdgeIndex(pc.tile_origin_px_x + int(localBlkX * 4u + lx), pc.target_width, gAsset.grid_flags, CYNTC_GRID_WRAP_X);
        int py = cyntcEdgeIndex(pc.tile_origin_px_y + int(localBlkY * 4u + ly), pc.target_height, gAsset.grid_flags, CYNTC_GRID_WRAP_Y);
        float2 uv = float2(
            (float(px) + 0.5) / float(pc.target_width),
            (float(py) + 0.5) / float(pc.target_height));

        float inputVec[CYNTC_MAX_HIDDEN_DIM];
        cyntcBuildMlpInput(gAsset, gMipGrids, gLatentBuf, pc.mip_level, uv.x, uv.y, inputVec);
        for (uint k = 0u; k < paddedIn0; ++k) {
            sPing[lane * 64u + k] = (k < inDim0) ? half(inputVec[k]) : half(0.0);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // Step 2: CoopMat 16x16x16 MLP on both 4x4 blocks simultaneously (2x MatB weight reuse!)
    bool hasRightBlk = (baseBlkX + 1u) < pc.tile_blocks_x;
    bool resInPing = runCoopMatMlp32(lane, hasRightBlk);

    // Step 3: Up to 2 * output_count (2..8) lanes encode all blocks & PBR outputs IN PARALLEL!
    uint numBlocks = hasRightBlk ? 2u : 1u;
    uint totalJobs = numBlocks * pc.output_count;
    if (lane < totalJobs) {
        uint bIdx   = lane / pc.output_count;
        uint outIdx = lane % pc.output_count;
        uint curBlkX = baseBlkX + bIdx;

        TileOutputDesc od = pc.outputs[outIdx];
        uint firstCh = od.packed_meta & 0xFFu;
        uint chCount = (od.packed_meta >> 8u) & 0xFFu;
        uint cs      = (od.packed_meta >> 16u) & 0xFFu;
        uint fmt     = (od.packed_meta >> 24u) & 0xFFu;
        uint dstOffX = od.dst_block_xy & 0xFFFFu;
        uint dstOffY = (od.dst_block_xy >> 16u) & 0xFFFFu;
        if (fmt == CYNTC_FMT_SKIP) {
            return; // last step of the kernel: no barrier follows
        }

        uint pxBase = bIdx * 16u;
        float4 blkPx[16];
        for (uint p = 0u; p < 16u; ++p) {
            float vals[4] = { 0.0, 0.0, 0.0, 1.0 };
            for (uint lc = 0u; lc < chCount && lc < 4u; ++lc) {
                uint gc = firstCh + lc;
                float v = float(resInPing ? sPing[(pxBase + p) * 64u + gc] : sPong[(pxBase + p) * 64u + gc]);
                if (gAsset.apply_denorm != 0u) {
                    CntcChannelNorm cn = gChannelNorms[gc];
                    v = v * cn.scale + cn.bias;
                }
                if (cs == 3u) v = logToHdr(v);
                vals[lc] = v;
            }
            blkPx[p] = float4(vals[0], vals[1], vals[2], vals[3]);
        }

        uint dstBlkX = dstOffX + curBlkX;
        uint dstBlkY = dstOffY + localBlkY;
        uint dstLinearBlk = dstBlkY * od.dst_row_stride_blocks + dstBlkX;

        if (fmt == CYNTC_FMT_BC1) {
            float3 rgb[16];
            for (uint i = 0u; i < 16u; ++i) rgb[i] = blkPx[i].xyz;
            storeOut2(outIdx, dstLinearBlk * 8u, encodeBc1Block(rgb));
        } else if (fmt == CYNTC_FMT_BC4) {
            float r[16];
            for (uint i = 0u; i < 16u; ++i) r[i] = blkPx[i].x;
            storeOut2(outIdx, dstLinearBlk * 8u, encodeBc4Block(r));
        } else if (fmt == CYNTC_FMT_BC3) {
            storeOut4(outIdx, dstLinearBlk * 16u, encodeBc3Block(blkPx));
        } else if (fmt == CYNTC_FMT_BC5) {
            float2 rg[16];
            for (uint i = 0u; i < 16u; ++i) rg[i] = blkPx[i].xy;
            storeOut4(outIdx, dstLinearBlk * 16u, encodeBc5Block(rg));
        } else if (fmt == CYNTC_FMT_BC6H) {
            float3 rgb[16];
            for (uint i = 0u; i < 16u; ++i) rgb[i] = blkPx[i].xyz;
            storeOut4(outIdx, dstLinearBlk * 16u, encodeBc6hBlock(rgb));
        } else if (fmt == CYNTC_FMT_ASTC_4x4) {
            storeOut4(outIdx, dstLinearBlk * 16u, encodeAstc4x4Block(blkPx));
        } else {
            int mipBlkX = (pc.tile_origin_px_x + int(curBlkX * 4u)) >> 2;
            int mipBlkY = (pc.tile_origin_px_y + int(localBlkY * 4u)) >> 2;
            uint hint = readHintByte(od.hints_info, mipBlkX, mipBlkY);
            storeOut4(outIdx, dstLinearBlk * 16u, encodeBc7Block(blkPx, hint));
        }
    }
}

// =============================================================================
// Entry 2: ASTC 6x6 Accelerated via CoopMat 16x16x16!
//   2x2 ASTC 6x6 blocks = 12x12 = 144 pixels = EXACTLY 9 MatA 16x16 tiles (0 waste!)
//   Processed in 5 micro-batches (4 x 32px with 2x MatB reuse + 1 x 16px),
//   then 4 * output_count (4..16) lanes encode all 4 blocks x all outputs IN PARALLEL!
// =============================================================================
[shader("compute")]
[numthreads(32, 1, 1)]
public void mainTileAstc6x6CoopMat(
    uint3 groupId : SV_GroupID,
    uint3 ltid    : SV_GroupThreadID)
{
    uint baseBlkX = groupId.x * 2u;
    uint baseBlkY = groupId.y * 2u;
    if (baseBlkX >= pc.tile_blocks_x || baseBlkY >= pc.tile_blocks_y) {
        return;
    }

    uint lane = ltid.x;
    CntcCoopLayerMeta l0 = gCoopLayers[0u];
    uint inDim0 = l0.inDim;
    uint paddedIn0 = l0.paddedIn;
    uint numCh = gAsset.num_channels;

    // 144 pixels processed in 5 batches: [0..31], [32..63], [64..95], [96..127], [128..143]
    for (uint batchStart = 0u; batchStart < 144u; batchStart += 32u) {
        bool twoTiles = (batchStart + 32u) <= 144u;
        uint batchPx = twoTiles ? 32u : 16u;

        if (lane < batchPx) {
            uint pIdx = batchStart + lane; // 0..143 inside 12x12 super-block
            uint sx = pIdx % 12u;
            uint sy = pIdx / 12u;
            int px = cyntcEdgeIndex(pc.tile_origin_px_x + int(baseBlkX * 6u + sx), pc.target_width, gAsset.grid_flags, CYNTC_GRID_WRAP_X);
            int py = cyntcEdgeIndex(pc.tile_origin_px_y + int(baseBlkY * 6u + sy), pc.target_height, gAsset.grid_flags, CYNTC_GRID_WRAP_Y);
            float2 uv = float2(
                (float(px) + 0.5) / float(pc.target_width),
                (float(py) + 0.5) / float(pc.target_height));

            float inputVec[CYNTC_MAX_HIDDEN_DIM];
            cyntcBuildMlpInput(gAsset, gMipGrids, gLatentBuf, pc.mip_level, uv.x, uv.y, inputVec);
            for (uint k = 0u; k < paddedIn0; ++k) {
                sPing[lane * 64u + k] = (k < inDim0) ? half(inputVec[k]) : half(0.0);
            }
        }
        GroupMemoryBarrierWithGroupSync();

        bool resInPing = runCoopMatMlp32(lane, twoTiles);

        // Store decoded channels into sAstcOut[pIdx * 16 + c] across all 32 lanes
        uint totalStore = batchPx * numCh;
        for (uint idx = lane; idx < totalStore; idx += 32u) {
            uint lp = idx / numCh;
            uint gc = idx % numCh;
            float v = float(resInPing ? sPing[lp * 64u + gc] : sPong[lp * 64u + gc]);
            if (gAsset.apply_denorm != 0u) {
                CntcChannelNorm cn = gChannelNorms[gc];
                v = v * cn.scale + cn.bias;
            }
            sAstcOut[(batchStart + lp) * 16u + gc] = half(v);
        }
        GroupMemoryBarrierWithGroupSync();
    }

    // Step 3: 4 * output_count (4..16) lanes encode all 2x2 ASTC 6x6 blocks x 1..4 outputs IN PARALLEL!
    uint totalJobs = 4u * pc.output_count;
    if (lane < totalJobs) {
        uint bIdx   = lane / pc.output_count; // 0..3 -> (bx, by) in 2x2
        uint outIdx = lane % pc.output_count;
        uint bSubX  = bIdx & 1u;
        uint bSubY  = bIdx >> 1u;
        uint curBlkX = baseBlkX + bSubX;
        uint curBlkY = baseBlkY + bSubY;

        if (curBlkX < pc.tile_blocks_x && curBlkY < pc.tile_blocks_y &&
            ((pc.outputs[outIdx].packed_meta >> 24u) & 0xFFu) != CYNTC_FMT_SKIP) {
            TileOutputDesc od = pc.outputs[outIdx];
            uint firstCh = od.packed_meta & 0xFFu;
            uint chCount = (od.packed_meta >> 8u) & 0xFFu;
            uint cs      = (od.packed_meta >> 16u) & 0xFFu;
            uint dstOffX = od.dst_block_xy & 0xFFFFu;
            uint dstOffY = (od.dst_block_xy >> 16u) & 0xFFFFu;

            float4 blkPx[36];
            for (uint ly = 0u; ly < 6u; ++ly) {
                uint sy = bSubY * 6u + ly;
                for (uint lx = 0u; lx < 6u; ++lx) {
                    uint sx = bSubX * 6u + lx;
                    uint pIdx = sy * 12u + sx;
                    float vals[4] = { 0.0, 0.0, 0.0, 1.0 };
                    for (uint lc = 0u; lc < chCount && lc < 4u; ++lc) {
                        float v = float(sAstcOut[pIdx * 16u + firstCh + lc]);
                        if (cs == 3u) v = logToHdr(v);
                        vals[lc] = v;
                    }
                    blkPx[ly * 6u + lx] = float4(vals[0], vals[1], vals[2], vals[3]);
                }
            }

            uint dstBlkX = dstOffX + curBlkX;
            uint dstBlkY = dstOffY + curBlkY;
            uint dstLinearBlk = dstBlkY * od.dst_row_stride_blocks + dstBlkX;
            storeOut4(outIdx, dstLinearBlk * 16u, encodeAstc6x6Block(blkPx));
        }
    }
}
