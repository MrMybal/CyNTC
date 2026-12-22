// CyNTC - Hardware Texture Sampler Verification Compute Shader (samples native BCn/ASTC VkImage)
// License: MIT (Clean-Room)

module cyntc_hw_sample_verify;

struct SampleVerifyPC {
    uint  out_width;
    uint  out_height;
    float uv_min_x;
    float uv_min_y;
    float uv_max_x;
    float uv_max_y;
    float mip_lod;
    uint  reserved;
};

[[vk::push_constant]]
ConstantBuffer<SampleVerifyPC> pc;

[[vk::binding(0, 0)]] Sampler2D gCompressedTex;
[[vk::binding(1, 0)]] RWStructuredBuffer<float4> gOutRgba;

[shader("compute")]
[numthreads(8, 8, 1)]
public void mainHwSampleVerify(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= pc.out_width || tid.y >= pc.out_height) {
        return;
    }
    float u = lerp(pc.uv_min_x, pc.uv_max_x, (float(tid.x) + 0.5) / float(pc.out_width));
    float v = lerp(pc.uv_min_y, pc.uv_max_y, (float(tid.y) + 0.5) / float(pc.out_height));
    gOutRgba[tid.y * pc.out_width + tid.x] = gCompressedTex.SampleLevel(float2(u, v), pc.mip_lod);
}
