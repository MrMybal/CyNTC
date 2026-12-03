// CyNTC - GPU optimizer step for the latent grids and the MLP, built on CyNNL's public optimizer module
// (import cynnl_optim: cynnlAdamStep = the arithmetic of cynnl::stepOptimizer on the CPU).
//
// One parameter set (latents or MLP) per dispatch. Its optimizer state lives on the GPU, so a step
// whose gradients contain a NaN/Inf is skipped as a whole, like cynnl::stepOptimizer:
//   gState[stateBase + 0] = non-finite flag of the current step (0 = finite)
//   gState[stateBase + 1] = optimizer step count t (steps actually applied)
// Per step and set: mainOptimCheck -> barrier -> mainOptimAdam -> barrier -> mainOptimFinalize.
// Gradients are reset to zero for the next step in every case.
// License: MIT (Clean-Room)

module cyntc_optim;

import cynnl;
import cynnl_optim;

struct OptimPushConstants {
    uint  count;
    uint  stateBase;
    float clampAbs;  // > 0 clamps params to [-clampAbs, clampAbs] (1.0 for latents, 0 for the MLP)
    uint  pad0;
    CynnlOptimParams params; // learningRate = this step's (cosine-scheduled) rate
};

[[vk::push_constant]]
ConstantBuffer<OptimPushConstants> pc;

[[vk::binding(0, 0)]] RWStructuredBuffer<float> gParams;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint>  gGradsU32;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> gMoment1;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> gMoment2;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint>  gState;

[shader("compute")]
[numthreads(256, 1, 1)]
public void mainOptimCheck(uint3 groupId : SV_GroupID, uint3 groupThreadId : SV_GroupThreadID) {
    uint i = cynnlLinearThreadIndex(groupId, groupThreadId, 256u);
    if (i >= pc.count) {
        return;
    }
    float g = asfloat(gGradsU32[i]);
    if (isnan(g) || isinf(g)) {
        InterlockedOr(gState[pc.stateBase + 0u], 1u);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
public void mainOptimAdam(uint3 groupId : SV_GroupID, uint3 groupThreadId : SV_GroupThreadID) {
    uint i = cynnlLinearThreadIndex(groupId, groupThreadId, 256u);
    if (i >= pc.count) {
        return;
    }
    float grad = asfloat(gGradsU32[i]);
    gGradsU32[i] = 0u;
    if (gState[pc.stateBase + 0u] != 0u) {
        return; // non-finite step: parameters and moments unchanged
    }

    uint step = gState[pc.stateBase + 1u] + 1u;
    CynnlOptimStepScalars k = cynnlOptimStepScalars(pc.params, step, cynnlInvLossScale(1.0));

    float p = gParams[i];
    float m = gMoment1[i];
    float v = gMoment2[i];
    cynnlAdamStep(p, m, v, grad, true, pc.params, k);
    if (pc.clampAbs > 0.0) {
        p = clamp(p, -pc.clampAbs, pc.clampAbs);
    }
    gParams[i] = p;
    gMoment1[i] = m;
    gMoment2[i] = v;
}

[shader("compute")]
[numthreads(1, 1, 1)]
public void mainOptimFinalize() {
    if (gState[pc.stateBase + 0u] == 0u) {
        gState[pc.stateBase + 1u] += 1u;
    }
    gState[pc.stateBase + 0u] = 0u;
}
