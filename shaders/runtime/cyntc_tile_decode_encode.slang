// CyNTC - Modes B & C: Fused 1-Pass Multi-Output Async Tile/Mip Decompression (FP16 / DP4a)
//   Latent -> CyNNL MLP (evaluated ONCE for all 1..16 channels) -> 1..4 parallel BCn/ASTC outputs!
// Supports dynamic output resolution upscaling (auto-disabling BCH7 hints when scaled).
// Zero intermediate RGBA texture in VRAM.
// License: MIT (Clean-Room)

module cyntc_tile_decode_encode;

import cynnl;
import cyntc_types;
import cyntc_grid;
import cyntc_bcn;
import cyntc_astc;

// Compact per-output descriptor (16 bytes x 4 = 64 bytes)
struct TileOutputDesc {
    uint packed_meta;           // [0..7]=first_ch, [8..15]=ch_count, [16..23]=color_space, [24..31]=target_format
    uint hints_info;            // bit31=use_bc7_hints, [0..30]=hints_mip_byte_offset
    uint dst_block_xy;          // [0..15]=dst_block_offset_x, [16..31]=dst_block_offset_y
    uint dst_row_stride_blocks;
};

// Total 112 bytes <= 128-byte guaranteed Vulkan push constant limit
struct TileDecodeEncodePC {
    int  tile_origin_px_x;      // Signed pixel origin in target space (supports negative border offset)
    int  tile_origin_px_y;
    uint tile_blocks_x;         // Number of blocks (4x4 or 6x6) to produce along X
    uint tile_blocks_y;         // Number of blocks (4x4 or 6x6) to produce along Y
    uint mip_level;
    uint target_width;          // Target decode resolution (native mip or dynamic upscale)
    uint target_height;
    uint mip_blocks_x;          // Native mip width in blocks (for BCH7 hint lookup)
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
[[vk::binding(2, 0)]]  StructuredBuffer<CynnlLayerDesc>      gLayers;
[[vk::binding(3, 0)]]  ByteAddressBuffer                     gFp16Params;
[[vk::binding(4, 0)]]  ByteAddressBuffer                     gLatentBuf;
[[vk::binding(5, 0)]]  StructuredBuffer<CntcChannelNorm>     gChannelNorms;
[[vk::binding(6, 0)]]  ByteAddressBuffer                     gBc7Hints;
[[vk::binding(7, 0)]]  RWByteAddressBuffer                   gOutBlocks0;
[[vk::binding(8, 0)]]  ByteAddressBuffer                     gInt8Weights;
[[vk::binding(9, 0)]]  StructuredBuffer<float>               gInt8Scales;
[[vk::binding(10, 0)]] StructuredBuffer<float>               gMlpFloatParams;
[[vk::binding(11, 0)]] RWByteAddressBuffer                   gOutBlocks1;
[[vk::binding(12, 0)]] RWByteAddressBuffer                   gOutBlocks2;
[[vk::binding(13, 0)]] RWByteAddressBuffer                   gOutBlocks3;

// 4 blocks (2x2 of 4x4) x 16 pixels x 16 channels in FP16 = 2048 bytes groupshared
groupshared half sBlockCh[4][16][16];
// 1 block of 6x6 ASTC = 36 pixels x 16 channels in FP16 = 1152 bytes groupshared
groupshared half sAstc6x6Ch[36][16];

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
    if ((hintsInfo & 0x80000000u) == 0u) {
        return 0xFFu;
    }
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

// The MLP evaluator is a type parameter: the FP16 programs never reference the DP4a evaluator, so
// their SPIR-V contains no integer dot product (no shaderIntegerDotProduct needed).
interface ITileMlp {
    static void eval(inout float buf[CYNNL_MAX_HIDDEN]);
}

struct TileMlpFp16 : ITileMlp {
    static void eval(inout float buf[CYNNL_MAX_HIDDEN]) {
        cynnlMlpEvalFp16(
            gAsset.num_layers, 0u,
            gLayers, gFp16Params, cyntcDefaultActParams(), buf);
    }
};

struct TileMlpDp4a : ITileMlp {
    static void eval(inout float buf[CYNNL_MAX_HIDDEN]) {
        if (gAsset.weight_format != CYNTC_WEIGHT_FP16) {
            cynnlMlpEvalDp4a(
                gAsset.num_layers, 0u, 0u, 0u,
                gLayers, gInt8Weights, gInt8Scales, gMlpFloatParams,
                cyntcDefaultActParams(), buf);
        } else {
            TileMlpFp16.eval(buf);
        }
    }
};

void evalPixelAllChannels<TMlp : ITileMlp>(int pxSigned, int pySigned, out float outCh[CYNTC_MAX_OUT_DIM]) {
    int px = cyntcEdgeIndex(pxSigned, pc.target_width, gAsset.grid_flags, CYNTC_GRID_WRAP_X);
    int py = cyntcEdgeIndex(pySigned, pc.target_height, gAsset.grid_flags, CYNTC_GRID_WRAP_Y);
    float2 uv = float2(
        (float(px) + 0.5) / float(pc.target_width),
        (float(py) + 0.5) / float(pc.target_height));

    float smallIn[CYNTC_MAX_HIDDEN_DIM];
    cyntcBuildMlpInput(gAsset, gMipGrids, gLatentBuf, pc.mip_level, uv.x, uv.y, smallIn);

    float buf[CYNNL_MAX_HIDDEN];
    for (uint i = 0u; i < CYNTC_MAX_HIDDEN_DIM; ++i) buf[i] = smallIn[i];
    for (uint i = CYNTC_MAX_HIDDEN_DIM; i < CYNNL_MAX_HIDDEN; ++i) buf[i] = 0.0;

    TMlp.eval(buf);

    for (uint c = 0u; c < CYNTC_MAX_OUT_DIM; ++c) {
        float v = (c < gAsset.num_channels) ? buf[c] : 0.0;
        if (c < gAsset.num_channels && gAsset.apply_denorm != 0u) {
            CntcChannelNorm cn = gChannelNorms[c];
            v = v * cn.scale + cn.bias;
        }
        outCh[c] = v;
    }
}

void encodeBlock4x4Output(uint outIdx, uint subBlock, uint localBlkX, uint localBlkY) {
    TileOutputDesc od = pc.outputs[outIdx];
    uint firstCh  = od.packed_meta & 0xFFu;
    uint chCount  = (od.packed_meta >> 8u) & 0xFFu;
    uint cs       = (od.packed_meta >> 16u) & 0xFFu;
    uint fmt      = (od.packed_meta >> 24u) & 0xFFu;
    uint dstOffX  = od.dst_block_xy & 0xFFFFu;
    uint dstOffY  = (od.dst_block_xy >> 16u) & 0xFFFFu;
    if (fmt == CYNTC_FMT_SKIP) {
        return; // encoded by the dispatch of the other block-size group
    }

    float4 blkPx[16];
    for (uint i = 0u; i < 16u; ++i) {
        float vals[4] = { 0.0, 0.0, 0.0, 1.0 };
        for (uint lc = 0u; lc < chCount && lc < 4u; ++lc) {
            float v = float(sBlockCh[subBlock][i][firstCh + lc]);
            if (cs == 3u) v = logToHdr(v);
            vals[lc] = v;
        }
        blkPx[i] = float4(vals[0], vals[1], vals[2], vals[3]);
    }

    uint dstBlkX = dstOffX + localBlkX;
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
        int mipBlkX = (pc.tile_origin_px_x + int(localBlkX * 4u)) >> 2;
        int mipBlkY = (pc.tile_origin_px_y + int(localBlkY * 4u)) >> 2;
        uint hint = readHintByte(od.hints_info, mipBlkX, mipBlkY);
        storeOut4(outIdx, dstLinearBlk * 16u, encodeBc7Block(blkPx, hint));
    }
}

void runTile4x4<TMlp : ITileMlp>(uint3 gid, uint3 ltid) {
    uint tilePxW = pc.tile_blocks_x * 4u;
    uint tilePxH = pc.tile_blocks_y * 4u;

    uint subBlockX = ltid.x >> 2u;
    uint subBlockY = ltid.y >> 2u;
    uint subBlock  = subBlockY * 2u + subBlockX;
    uint lane16    = (ltid.y & 3u) * 4u + (ltid.x & 3u);

    float ch[CYNTC_MAX_OUT_DIM];
    if (gid.x < tilePxW && gid.y < tilePxH) {
        evalPixelAllChannels<TMlp>(pc.tile_origin_px_x + int(gid.x), pc.tile_origin_px_y + int(gid.y), ch);
    } else {
        for (uint c = 0u; c < CYNTC_MAX_OUT_DIM; ++c) ch[c] = 0.0;
    }
    for (uint c = 0u; c < gAsset.num_channels; ++c) {
        sBlockCh[subBlock][lane16][c] = half(ch[c]);
    }

    GroupMemoryBarrierWithGroupSync();

    // Parallel multi-output encoding: lanes 0..(output_count-1) encode all 1..4 PBR textures simultaneously!
    if (lane16 < pc.output_count) {
        uint localBlkX = gid.x >> 2u;
        uint localBlkY = gid.y >> 2u;
        if (localBlkX < pc.tile_blocks_x && localBlkY < pc.tile_blocks_y) {
            encodeBlock4x4Output(lane16, subBlock, localBlkX, localBlkY);
        }
    }
}

void runTileAstc6x6<TMlp : ITileMlp>(uint3 groupId, uint3 ltid) {
    uint localBlkX = groupId.x;
    uint localBlkY = groupId.y;
    if (localBlkX >= pc.tile_blocks_x || localBlkY >= pc.tile_blocks_y) {
        return;
    }

    uint lx = ltid.x;
    uint ly = ltid.y;
    uint flatLane = ly * 6u + lx;
    if (lx < 6u && ly < 6u) {
        int px = pc.tile_origin_px_x + int(localBlkX * 6u + lx);
        int py = pc.tile_origin_px_y + int(localBlkY * 6u + ly);
        float ch[CYNTC_MAX_OUT_DIM];
        evalPixelAllChannels<TMlp>(px, py, ch);
        for (uint c = 0u; c < gAsset.num_channels; ++c) {
            sAstc6x6Ch[flatLane][c] = half(ch[c]);
        }
    }

    GroupMemoryBarrierWithGroupSync();

    if (flatLane < pc.output_count &&
        ((pc.outputs[flatLane].packed_meta >> 24u) & 0xFFu) != CYNTC_FMT_SKIP) {
        TileOutputDesc od = pc.outputs[flatLane];
        uint firstCh = od.packed_meta & 0xFFu;
        uint chCount = (od.packed_meta >> 8u) & 0xFFu;
        uint cs      = (od.packed_meta >> 16u) & 0xFFu;
        uint dstOffX = od.dst_block_xy & 0xFFFFu;
        uint dstOffY = (od.dst_block_xy >> 16u) & 0xFFFFu;

        float4 blkPx[36];
        for (uint i = 0u; i < 36u; ++i) {
            float vals[4] = { 0.0, 0.0, 0.0, 1.0 };
            for (uint lc = 0u; lc < chCount && lc < 4u; ++lc) {
                float v = float(sAstc6x6Ch[i][firstCh + lc]);
                if (cs == 3u) v = logToHdr(v);
                vals[lc] = v;
            }
            blkPx[i] = float4(vals[0], vals[1], vals[2], vals[3]);
        }
        uint dstBlkX = dstOffX + localBlkX;
        uint dstBlkY = dstOffY + localBlkY;
        uint dstLinearBlk = dstBlkY * od.dst_row_stride_blocks + dstBlkX;
        storeOut4(flatLane, dstLinearBlk * 16u, encodeAstc6x6Block(blkPx));
    }
}

[shader("compute")]
[numthreads(8, 8, 1)]
public void mainTileBcnFp16(uint3 gid : SV_DispatchThreadID, uint3 ltid : SV_GroupThreadID) {
    runTile4x4<TileMlpFp16>(gid, ltid);
}

[shader("compute")]
[numthreads(8, 8, 1)]
public void mainTileBcnDp4a(uint3 gid : SV_DispatchThreadID, uint3 ltid : SV_GroupThreadID) {
    runTile4x4<TileMlpDp4a>(gid, ltid);
}

[shader("compute")]
[numthreads(6, 6, 1)]
public void mainTileAstc6x6Fp16(uint3 groupId : SV_GroupID, uint3 ltid : SV_GroupThreadID) {
    runTileAstc6x6<TileMlpFp16>(groupId, ltid);
}

[shader("compute")]
[numthreads(6, 6, 1)]
public void mainTileAstc6x6Dp4a(uint3 groupId : SV_GroupID, uint3 ltid : SV_GroupThreadID) {
    runTileAstc6x6<TileMlpDp4a>(groupId, ltid);
}
