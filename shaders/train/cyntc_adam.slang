// CyNTC - GPU Adam Optimizer step (updates FP32 master params & resets gradients)
// License: MIT (Clean-Room)

module cyntc_adam;

struct AdamPushConstants {
    uint  count;
    float lr;
    float beta1;
    float beta2;
    float eps;
    float inv_bc1;     // 1.0 / (1.0 - beta1^t)
    float inv_bc2;     // 1.0 / (1.0 - beta2^t)
    float weight_decay;
    float clamp_abs;   // > 0 clamps params to [-clamp_abs, clamp_abs] (1.0 for latents, 0 for MLP)
    uint  zero_grad;   // 1 = zero gradient buffer in-place for next step
};

[[vk::push_constant]]
ConstantBuffer<AdamPushConstants> pc;

[[vk::binding(0, 0)]] RWStructuredBuffer<float> gParams;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint>  gGradsU32;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> gMoment1;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> gMoment2;

[shader("compute")]
[numthreads(256, 1, 1)]
public void mainAdamUpdate(uint3 gid : SV_DispatchThreadID) {
    uint i = gid.x;
    if (i >= pc.count) {
        return;
    }

    float g = asfloat(gGradsU32[i]);
    if (pc.zero_grad != 0u) {
        gGradsU32[i] = 0u;
    }

    float p = gParams[i];
    if (pc.weight_decay > 0.0) {
        g += pc.weight_decay * p;
    }

    float m = pc.beta1 * gMoment1[i] + (1.0 - pc.beta1) * g;
    float v = pc.beta2 * gMoment2[i] + (1.0 - pc.beta2) * (g * g);
    gMoment1[i] = m;
    gMoment2[i] = v;

    float mHat = m * pc.inv_bc1;
    float vHat = v * pc.inv_bc2;

    p -= pc.lr * mHat / (sqrt(max(vHat, 0.0)) + pc.eps);
    if (pc.clamp_abs > 0.0) {
        p = clamp(p, -pc.clamp_abs, pc.clamp_abs);
    }
    gParams[i] = p;
}
