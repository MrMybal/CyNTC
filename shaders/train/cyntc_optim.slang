// CyNTC - GPU optimizer step for the latent grids and the MLP, built on CyNNL's public optimizer module
// (import cynnl_optim: cynnlAdamStep = the arithmetic of cynnl::stepOptimizer on the CPU).
//
// One parameter set (latents or MLP) per dispatch. Its optimizer state lives on the GPU, so a step
// whose gradients contain a NaN/Inf is skipped as a whole, like cynnl::stepOptimizer:
//   gState[stateBase + 0] = non-finite flag of the current step (0 = finite)
//   gState[stateBase + 1] = optimizer step count t (steps actually applied)
//   gState[CYNTC_OPTIM_LOSS_STATE] = batch loss of the last step whose train pass wrote it (float bits)
// Per step and set: mainOptimCheck -> barrier -> mainOptimAdam -> barrier -> mainOptimFinalize.
// Gradients are reset to zero for the next step in every case.
//
// partialCount > 0: the train step leaves the gradients in partialCount slots of gPartials instead of
// gGrads (MLP: one workgroup-reduced vector per slot, stride count + 1 with the loss last; latents:
// replicas of the gradient buffer accumulated with atomics, stride count). mainOptimCheck sums the
// slots in a fixed order, writes the gradients (and the loss), then runs the finite check.
// License: MIT (Clean-Room)

module cyntc_optim;

import cynnl;
import cynnl_optim;

static const uint CYNTC_OPTIM_LOSS_STATE = 4u;
static const uint OPTIM_REDUCE_WARPS = 8u; // 256 threads = 32 parameters x 8 slot strides

struct OptimPushConstants {
    uint  count;
    uint  stateBase;
    float clampAbs;      // > 0 clamps params to [-clampAbs, clampAbs] (1.0 for latents, 0 for the MLP)
    uint  partialCount;  // > 0: gradients are reduced from this many slots of gPartials (check pass)
    CynnlOptimParams params; // learningRate = this step's (cosine-scheduled) rate
    uint  partialStride;     // floats per slot (count + 1)
    uint  partialExclusive;  // 1: every slot was fully overwritten by the train pass (no reset needed)
    uint  partialHasLoss;    // 1: float `count` of every slot is the batch loss (MLP set)
    uint  pad2;
};

[[vk::push_constant]]
ConstantBuffer<OptimPushConstants> pc;

[[vk::binding(0, 0)]] RWStructuredBuffer<float> gParams;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint>  gGradsU32;
[[vk::binding(2, 0)]] RWStructuredBuffer<float> gMoment1;
[[vk::binding(3, 0)]] RWStructuredBuffer<float> gMoment2;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint>  gState;
[[vk::binding(5, 0)]] RWStructuredBuffer<uint>  gPartials;

groupshared float sReduce[OPTIM_REDUCE_WARPS * 32u];

[shader("compute")]
[numthreads(256, 1, 1)]
public void mainOptimCheck(uint3 groupId : SV_GroupID, uint3 groupThreadId : SV_GroupThreadID) {
    if (pc.partialCount == 0u) {
        uint i = cynnlLinearThreadIndex(groupId, groupThreadId, 256u);
        if (i >= pc.count) {
            return;
        }
        float g = asfloat(gGradsU32[i]);
        if (isnan(g) || isinf(g)) {
            InterlockedOr(gState[pc.stateBase + 0u], 1u);
        }
        return;
    }

    // Fixed-order reduction of the train workgroups' slots: 32 parameters per group, warp w sums
    // slots w, w + 8, w + 16, ... then the 8 partial sums are added in order.
    uint lane = groupThreadId.x & 31u;
    uint w = groupThreadId.x >> 5u;
    uint i = cynnlLinearGroupIndex(groupId) * 32u + lane; // i == count: the loss (partialHasLoss)
    bool valid = (i < pc.count + pc.partialHasLoss);
    float sum = 0.0;
    if (valid) {
        for (uint p = w; p < pc.partialCount; p += OPTIM_REDUCE_WARPS) {
            uint a = p * pc.partialStride + i;
            sum += asfloat(gPartials[a]);
            if (pc.partialExclusive == 0u) {
                gPartials[a] = 0u; // slots accumulated with atomics: reset for the next step
            }
        }
    }
    sReduce[w * 32u + lane] = sum;
    GroupMemoryBarrierWithGroupSync();
    if (w != 0u || !valid) {
        return;
    }
    float total = 0.0;
    for (uint r = 0; r < OPTIM_REDUCE_WARPS; ++r) {
        total += sReduce[r * 32u + lane];
    }
    if (i == pc.count) {
        gState[CYNTC_OPTIM_LOSS_STATE] = asuint(total);
        return;
    }
    gGradsU32[i] = asuint(total);
    if (isnan(total) || isinf(total)) {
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
