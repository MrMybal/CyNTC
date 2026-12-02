// CyNTC - Modes B & C: Fused 1-Pass Async Tile/Mip Decompression
//   Latent -> MLP (registers/groupshared) -> BC1..BC7 or ASTC 4x4 / ASTC 6x6
// Zero intermediate RGBA texture in VRAM.
// License: MIT (Clean-Room)

module cyntc_tile_decode_encode;

import cyntc_types;
import cyntc_grid;
import cyntc_mlp_backend;
import cyntc_bcn;
import cyntc_astc;

struct TileDecodeEncodePC {
    int  tile_origin_px_x;     // Signed pixel origin in mip space (supports negative border offset)
    int  tile_origin_px_y;
    uint tile_blocks_x;        // Number of blocks (4x4 or 6x6) to produce along X
    uint tile_blocks_y;        // Number of blocks (4x4 or 6x6) to produce along Y
    uint dst_block_offset_x;   // Destination block offset in output cache/mip buffer
    uint dst_block_offset_y;
    uint dst_row_stride_blocks;// Row stride in blocks in gOutBlocks
    uint mip_level;
    uint mip_width;
    uint mip_height;
    uint first_channel;        // First channel of the logical texture inside the .cntc tensor
    uint channel_count;        // 1..4 channels
    uint color_space;          // 0=Linear, 1=sRGB, 2=NormalXY, 3=HDR_Log
    uint target_format;        // CYNTC_FMT_BC1..BC7 or CYNTC_FMT_ASTC_4x4 / CYNTC_FMT_ASTC_6x6
    uint use_bc7_hints;        // 0=fast GPU mode, 1=read 1-byte/block hint from gBc7Hints
    uint hints_mip_byte_offset;// Byte offset of this mip inside gBc7Hints
    uint mip_blocks_x;         // Width of this mip in blocks (for hint lookup)
    uint reserved;
};

[[vk::push_constant]]
ConstantBuffer<TileDecodeEncodePC> pc;

[[vk::binding(0, 0)]] ConstantBuffer<CntcGpuAssetInfo>      gAsset;
[[vk::binding(1, 0)]] StructuredBuffer<CntcMipGridDesc>     gMipGrids;
[[vk::binding(2, 0)]] StructuredBuffer<CntcGpuMlpHeader>    gMlpHeaders;
[[vk::binding(3, 0)]] ByteAddressBuffer                     gMlpPayload;
[[vk::binding(4, 0)]] ByteAddressBuffer                     gLatentBuf;
[[vk::binding(5, 0)]] StructuredBuffer<CntcChannelNorm>     gChannelNorms;
[[vk::binding(6, 0)]] ByteAddressBuffer                     gBc7Hints;
[[vk::binding(7, 0)]] RWByteAddressBuffer                   gOutBlocks;

// 4 blocks (2x2 of 4x4) x 16 pixels x float4 = 1024 bytes groupshared
groupshared float4 sBlockPixels[4][16];
// 1 block of 6x6 ASTC = 36 pixels x float4 = 576 bytes groupshared
groupshared float4 sAstc6x6Pixels[36];

float logToHdr(float v) {
    return max(exp2(v) - 1.0, 0.0);
}

uint readHintByte(int blockX, int blockY) {
    if (pc.use_bc7_hints == 0u) {
        return 0xFFu;
    }
    uint mipBlocksY = (pc.mip_height + 3u) >> 2u;
    uint bx = uint(clamp(blockX, 0, int(pc.mip_blocks_x) - 1));
    uint by = uint(clamp(blockY, 0, int(mipBlocksY) - 1));
    uint byteIdx = pc.hints_mip_byte_offset + by * pc.mip_blocks_x + bx;
    uint word = gBc7Hints.Load(byteIdx & ~3u);
    return (word >> ((byteIdx & 3u) * 8u)) & 0xFFu;
}

float4 evalPixelRgba<TBackend : ICyntcMlpBackend>(int pxSigned, int pySigned) {
    int px = clamp(pxSigned, 0, int(pc.mip_width) - 1);
    int py = clamp(pySigned, 0, int(pc.mip_height) - 1);
    float2 uv = float2(
        (float(px) + 0.5) / float(pc.mip_width),
        (float(py) + 0.5) / float(pc.mip_height));

    float inputVec[CYNTC_MAX_HIDDEN_DIM];
    cyntcBuildMlpInput(gAsset, gMipGrids, gLatentBuf, pc.mip_level, uv.x, uv.y, inputVec);

    float outCh[CYNTC_MAX_OUT_DIM];
    CntcGpuMlpHeader mlp = gMlpHeaders[gAsset.mlp_id];
    TBackend.evalPixel(mlp, gMlpPayload, inputVec, outCh);

    float vals[4] = { 0.0, 0.0, 0.0, 1.0 };
    for (uint lc = 0; lc < pc.channel_count && lc < 4u; ++lc) {
        uint gc = pc.first_channel + lc;
        float v = outCh[gc];
        if (gAsset.apply_denorm != 0u) {
            CntcChannelNorm cn = gChannelNorms[gc];
            v = v * cn.scale + cn.bias;
        }
        if (pc.color_space == 3u) {
            v = logToHdr(v);
        }
        vals[lc] = v;
    }
    return float4(vals[0], vals[1], vals[2], vals[3]);
}

void runTile4x4<TBackend : ICyntcMlpBackend>(uint3 gid, uint3 ltid) {
    uint tilePxW = pc.tile_blocks_x * 4u;
    uint tilePxH = pc.tile_blocks_y * 4u;

    uint subBlockX = ltid.x >> 2u;
    uint subBlockY = ltid.y >> 2u;
    uint subBlock  = subBlockY * 2u + subBlockX;
    uint lane16    = (ltid.y & 3u) * 4u + (ltid.x & 3u);

    float4 rgba = float4(0.0, 0.0, 0.0, 1.0);
    if (gid.x < tilePxW && gid.y < tilePxH) {
        rgba = evalPixelRgba<TBackend>(pc.tile_origin_px_x + int(gid.x), pc.tile_origin_px_y + int(gid.y));
    }
    sBlockPixels[subBlock][lane16] = rgba;

    GroupMemoryBarrierWithGroupSync();

    if (lane16 == 0u) {
        uint localBlkX = gid.x >> 2u;
        uint localBlkY = gid.y >> 2u;
        if (localBlkX >= pc.tile_blocks_x || localBlkY >= pc.tile_blocks_y) {
            return;
        }

        float4 blkPx[16];
        for (uint i = 0; i < 16u; ++i) {
            blkPx[i] = sBlockPixels[subBlock][i];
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

void runTileAstc6x6<TBackend : ICyntcMlpBackend>(uint3 groupId, uint3 ltid) {
    uint localBlkX = groupId.x;
    uint localBlkY = groupId.y;
    if (localBlkX >= pc.tile_blocks_x || localBlkY >= pc.tile_blocks_y) {
        return;
    }

    int px = pc.tile_origin_px_x + int(localBlkX * 6u + ltid.x);
    int py = pc.tile_origin_px_y + int(localBlkY * 6u + ltid.y);
    uint idx36 = ltid.y * 6u + ltid.x;
    sAstc6x6Pixels[idx36] = evalPixelRgba<TBackend>(px, py);

    GroupMemoryBarrierWithGroupSync();

    if (idx36 == 0u) {
        float4 blkPx[36];
        for (uint i = 0; i < 36u; ++i) {
            blkPx[i] = sAstc6x6Pixels[i];
        }
        uint dstBlkX = pc.dst_block_offset_x + localBlkX;
        uint dstBlkY = pc.dst_block_offset_y + localBlkY;
        uint dstLinearBlk = dstBlkY * pc.dst_row_stride_blocks + dstBlkX;
        gOutBlocks.Store4(dstLinearBlk * 16u, encodeAstc6x6Block(blkPx));
    }
}

[shader("compute")]
[numthreads(8, 8, 1)]
public void mainTileBcnFp16(uint3 gid : SV_DispatchThreadID, uint3 ltid : SV_GroupThreadID) {
    runTile4x4<CyntcFp16Backend>(gid, ltid);
}

[shader("compute")]
[numthreads(8, 8, 1)]
public void mainTileBcnDp4a(uint3 gid : SV_DispatchThreadID, uint3 ltid : SV_GroupThreadID) {
    runTile4x4<CyntcDp4aBackend>(gid, ltid);
}

[shader("compute")]
[numthreads(6, 6, 1)]
public void mainTileAstc6x6Fp16(uint3 groupId : SV_GroupID, uint3 ltid : SV_GroupThreadID) {
    runTileAstc6x6<CyntcFp16Backend>(groupId, ltid);
}

[shader("compute")]
[numthreads(6, 6, 1)]
public void mainTileAstc6x6Dp4a(uint3 groupId : SV_GroupID, uint3 ltid : SV_GroupThreadID) {
    runTileAstc6x6<CyntcDp4aBackend>(groupId, ltid);
}
