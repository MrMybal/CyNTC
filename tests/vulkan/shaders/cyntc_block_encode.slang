// CyNTC tests - the block encoders of shaders/encoders, called on blocks given by the host.
// License: MIT (Clean-Room)

module cyntc_block_encode;

import cyntc_bcn;

struct BlockEncodePC {
    uint block_count;
    uint mode; // 0: encodeBc6hBlock, 1: encodeBc7Block without a hint, 2: with the hint "mode 6"
};

[[vk::push_constant]]
ConstantBuffer<BlockEncodePC> pc;

[[vk::binding(0, 0)]] StructuredBuffer<float4> gPixels;   // 16 per block, row by row
[[vk::binding(1, 0)]] RWStructuredBuffer<uint4> gBlocks;

[shader("compute")]
[numthreads(64, 1, 1)]
public void mainBlockEncode(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.block_count) return;
    float4 px[16];
    float3 rgb[16];
    for (uint i = 0u; i < 16u; ++i) {
        px[i] = gPixels[tid.x * 16u + i];
        rgb[i] = px[i].xyz;
    }
    if (pc.mode == 0u) {
        gBlocks[tid.x] = encodeBc6hBlock(rgb);
    } else {
        gBlocks[tid.x] = encodeBc7Block(px, (pc.mode == 1u) ? 0xFFu : 0u);
    }
}
