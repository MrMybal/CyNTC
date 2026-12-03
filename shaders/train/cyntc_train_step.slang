// CyNTC - GPU Training Forward + Backward pass (Slang [Differentiable] + bwd_diff + QAT STE)
// QAT follows CyNNL's reference scheme (<cynnl/core/qat.hpp>, cynnlFakeQuant): per-row INT8 weights and
// per-sample INT8 layer inputs (dynamic maxAbs/127 scales), straight-through gradients; dW uses the
// fake-quantized inputs and dIn the fake-quantized weights, exactly like cynnl::CpuMlp and DP4a inference.
// Uses 32-thread warp-sized workgroups with 16 KB groupshared reduction for 32x fewer global atomics.
// License: MIT (Clean-Room)

module cyntc_train_step;

import cynnl;
import cyntc_types;
import cyntc_grid;

struct TrainPushConstants {
    uint  batch_size;
    uint  step_index;
    uint  seed;
    uint  qat_enabled;       // 0 = FP32 warmup, 1 = QAT STE
    uint  num_mips;
    uint  num_channels;
    uint  grid0_channels;
    uint  grid1_channels;
    uint  pos_dims;
    uint  num_layers;
    uint  activation;
    uint  base_width;
    uint  base_height;
    uint  layer_dims_0;
    uint  layer_dims_1;
    uint  layer_dims_2;
    uint  layer_dims_3;
    uint  layer_dims_4;
    float latent_quant_scale; // 1.0 / 127.0
    float latent_quant_inv;   // 127.0
};

struct TrainMipInfo {
    uint width;
    uint height;
    uint target_float_offset;
    uint g0_width;
    uint g0_height;
    uint g0_float_offset;
    uint g1_width;
    uint g1_height;
    uint g1_float_offset;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct TrainLayerOffsets {
    uint w_offset; // float index into gMlpParams
    uint b_offset; // float index into gMlpParams
    uint in_dim;
    uint out_dim;
};

[[vk::push_constant]]
ConstantBuffer<TrainPushConstants> pc;

[[vk::binding(0, 0)]] StructuredBuffer<TrainMipInfo>       gMipInfo;
[[vk::binding(1, 0)]] StructuredBuffer<TrainLayerOffsets>  gLayerOffsets;
[[vk::binding(2, 0)]] StructuredBuffer<float>              gTargetPixels;
[[vk::binding(3, 0)]] StructuredBuffer<float>              gChannelWeights;
[[vk::binding(4, 0)]] StructuredBuffer<float>              gLatentParams;   // FP32 master latents
[[vk::binding(5, 0)]] StructuredBuffer<float>              gMlpParams;      // FP32 master weights + biases
#ifdef CYNTC_USE_HW_FLOAT_ATOMIC
[[vk::binding(6, 0)]] RWStructuredBuffer<float>            gLatentGradsF32; // Hardware VK_EXT_shader_atomic_float
[[vk::binding(7, 0)]] RWStructuredBuffer<float>            gMlpGradsF32;
[[vk::binding(8, 0)]] RWStructuredBuffer<float>            gLossAccumF32;

void atomicAddGradLatent(uint idx, float val) {
    if (val != 0.0) InterlockedAdd(gLatentGradsF32[idx], val);
}
void atomicAddGradMlp(uint idx, float val) {
    if (val != 0.0) InterlockedAdd(gMlpGradsF32[idx], val);
}
void atomicAddLoss(float val) {
    if (val != 0.0) InterlockedAdd(gLossAccumF32[0u], val);
}
#else
[[vk::binding(6, 0)]] RWStructuredBuffer<uint>             gLatentGradsU32; // CyNNL CAS fallback
[[vk::binding(7, 0)]] RWStructuredBuffer<uint>             gMlpGradsU32;
[[vk::binding(8, 0)]] RWStructuredBuffer<uint>             gLossAccumU32;

void atomicAddGradLatent(uint idx, float val) {
    cynnlAtomicAddFloat(gLatentGradsU32, idx, val);
}
void atomicAddGradMlp(uint idx, float val) {
    cynnlAtomicAddFloat(gMlpGradsU32, idx, val);
}
void atomicAddLoss(float val) {
    cynnlAtomicAddFloat(gLossAccumU32, 0u, val);
}
#endif

// Differentiable per-channel weighted MSE loss term (differentiated via Slang bwd_diff)
[Differentiable]
float channelMseLoss(float pred, no_diff float target, no_diff float weight, no_diff float inv_norm) {
    float diff = pred - target;
    return diff * diff * weight * inv_norm;
}

// Differentiable latent QAT + bilinear sample (differentiated via Slang bwd_diff)
[Differentiable]
float sampleLatentSte(
    float v00, float v10, float v01, float v11,
    no_diff float w00, no_diff float w10, no_diff float w01, no_diff float w11,
    no_diff uint qat_enabled, no_diff float q_scale, no_diff float q_inv)
{
    if (qat_enabled != 0u) {
        v00 = cyntcFakeQuantSte(v00, q_scale, q_inv);
        v10 = cyntcFakeQuantSte(v10, q_scale, q_inv);
        v01 = cyntcFakeQuantSte(v01, q_scale, q_inv);
        v11 = cyntcFakeQuantSte(v11, q_scale, q_inv);
    }
    return cyntcBilerp4(v00, v10, v01, v11, w00, w10, w01, w11);
}

// CyNNL reference per-vector INT8 scale (weights row / per-sample layer input)
float qatRowScale(uint w_offset, uint row, uint in_dim) {
    float m = 0.0;
    for (uint k = 0; k < in_dim; ++k) {
        m = cynnlMaxAbsAccumulate(m, gMlpParams[w_offset + row * in_dim + k]);
    }
    return cynnlInt8SymmetricScale(m);
}

// 16 KB groupshared tiles (guaranteed minimum on all Vulkan 1.3 devices, exact 32-thread warp!)
groupshared float sAct[32][CYNTC_MAX_HIDDEN_DIM];
groupshared float sGrad[32][CYNTC_MAX_HIDDEN_DIM];
groupshared float sLoss[32];

void scatterGridGrads(
    uint grid_float_offset,
    uint gw,
    uint gh,
    uint channels,
    float u,
    float v,
    uint src_grad_offset,
    float dInput[CYNTC_MAX_HIDDEN_DIM])
{
    float gx = u * float(gw) - 0.5;
    float gy = v * float(gh) - 0.5;
    float fx = floor(gx);
    float fy = floor(gy);
    float tx = gx - fx;
    float ty = gy - fy;

    int ix0 = clamp(int(fx), 0, int(gw) - 1);
    int iy0 = clamp(int(fy), 0, int(gh) - 1);
    int ix1 = clamp(ix0 + 1, 0, int(gw) - 1);
    int iy1 = clamp(iy0 + 1, 0, int(gh) - 1);

    float w00 = (1.0 - tx) * (1.0 - ty);
    float w10 = tx * (1.0 - ty);
    float w01 = (1.0 - tx) * ty;
    float w11 = tx * ty;

    uint base00 = grid_float_offset + (uint(iy0) * gw + uint(ix0)) * channels;
    uint base10 = grid_float_offset + (uint(iy0) * gw + uint(ix1)) * channels;
    uint base01 = grid_float_offset + (uint(iy1) * gw + uint(ix0)) * channels;
    uint base11 = grid_float_offset + (uint(iy1) * gw + uint(ix1)) * channels;

    for (uint c = 0; c < channels; ++c) {
        float g = dInput[src_grad_offset + c];
        if (g == 0.0) continue;

        DifferentialPair<float> dp00 = diffPair(gLatentParams[base00 + c]);
        DifferentialPair<float> dp10 = diffPair(gLatentParams[base10 + c]);
        DifferentialPair<float> dp01 = diffPair(gLatentParams[base01 + c]);
        DifferentialPair<float> dp11 = diffPair(gLatentParams[base11 + c]);

        bwd_diff(sampleLatentSte)(
            dp00, dp10, dp01, dp11,
            w00, w10, w01, w11,
            pc.qat_enabled, pc.latent_quant_scale, pc.latent_quant_inv,
            g);

        atomicAddGradLatent(base00 + c, dp00.d);
        atomicAddGradLatent(base10 + c, dp10.d);
        atomicAddGradLatent(base01 + c, dp01.d);
        atomicAddGradLatent(base11 + c, dp11.d);
    }
}

void sampleGridFwd(
    uint grid_float_offset,
    uint gw,
    uint gh,
    uint channels,
    float u,
    float v,
    uint dst_offset,
    inout float out_vec[CYNTC_MAX_HIDDEN_DIM])
{
    float gx = u * float(gw) - 0.5;
    float gy = v * float(gh) - 0.5;
    float fx = floor(gx);
    float fy = floor(gy);
    float tx = gx - fx;
    float ty = gy - fy;

    int ix0 = clamp(int(fx), 0, int(gw) - 1);
    int iy0 = clamp(int(fy), 0, int(gh) - 1);
    int ix1 = clamp(ix0 + 1, 0, int(gw) - 1);
    int iy1 = clamp(iy0 + 1, 0, int(gh) - 1);

    float w00 = (1.0 - tx) * (1.0 - ty);
    float w10 = tx * (1.0 - ty);
    float w01 = (1.0 - tx) * ty;
    float w11 = tx * ty;

    uint base00 = grid_float_offset + (uint(iy0) * gw + uint(ix0)) * channels;
    uint base10 = grid_float_offset + (uint(iy0) * gw + uint(ix1)) * channels;
    uint base01 = grid_float_offset + (uint(iy1) * gw + uint(ix0)) * channels;
    uint base11 = grid_float_offset + (uint(iy1) * gw + uint(ix1)) * channels;

    for (uint c = 0; c < channels; ++c) {
        out_vec[dst_offset + c] = sampleLatentSte(
            gLatentParams[base00 + c],
            gLatentParams[base10 + c],
            gLatentParams[base01 + c],
            gLatentParams[base11 + c],
            w00, w10, w01, w11,
            pc.qat_enabled, pc.latent_quant_scale, pc.latent_quant_inv);
    }
}

[shader("compute")]
[numthreads(32, 1, 1)]
public void mainTrainStep(
    uint3 gid : SV_DispatchThreadID,
    uint3 ltid : SV_GroupThreadID)
{
    uint idx = gid.x;
    uint lane = ltid.x;
    bool active = (idx < pc.batch_size);

    // Pick mip and pixel coordinate deterministically via PCG32
    uint h0 = pcg32Hash(pc.seed ^ (pc.step_index * 1664525u) ^ (idx * 1013904223u));
    uint h1 = pcg32Hash(h0 ^ 0x9E3779B9u);
    uint h2 = pcg32Hash(h1 ^ 0x85EBCA6Bu);

    bool isCluster = (pc.activation & 0x10000u) != 0u;
    uint actType   = pc.activation & 0xFFFFu;

    uint mip = 0;
    if (pc.num_mips > 1u) {
        if (isCluster) {
            mip = h2 % pc.num_mips;
        } else {
            uint r = h2 & 255u;
            if (r < 166u) {
                mip = 0u;
            } else {
                mip = 1u + (r % (pc.num_mips - 1u));
            }
        }
    }

    TrainMipInfo mi = gMipInfo[mip];
    uint px = h0 % mi.width;
    uint py = h1 % mi.height;
    float u = (float(px) + 0.5) / float(mi.width);
    float v = (float(py) + 0.5) / float(mi.height);

    // Stored activations per layer for backward pass
    float acts[CYNTC_MAX_LAYERS + 1][CYNTC_MAX_HIDDEN_DIM];
    float preActs[CYNTC_MAX_LAYERS][CYNTC_MAX_HIDDEN_DIM];

    for (uint i = 0; i < CYNTC_MAX_HIDDEN_DIM; ++i) {
        acts[0][i] = 0.0;
    }

    if (active) {
        sampleGridFwd(mi.g0_float_offset, mi.g0_width, mi.g0_height, pc.grid0_channels, u, v, 0u, acts[0]);
        sampleGridFwd(mi.g1_float_offset, mi.g1_width, mi.g1_height, pc.grid1_channels, u, v, pc.grid0_channels, acts[0]);

        float fx = u * float(mi.g0_width);
        float fy = v * float(mi.g0_height);
        float lod_norm = (!isCluster && pc.num_mips > 1u) ? (float(mip) / float(pc.num_mips - 1u)) : 0.0;
        cyntcComputePositionalEncoding(fx, fy, lod_norm, pc.pos_dims, pc.grid0_channels + pc.grid1_channels, acts[0]);
    }

    // Forward pass through MLP. QAT: the layer input is fake-quantized per sample in place (STE: the
    // gradient w.r.t. the raw input equals the gradient w.r.t. the quantized one, and dW must see the
    // quantized input), then every weight row is fake-quantized with its own scale.
    bool qat = (pc.qat_enabled != 0u);
    for (uint l = 0; l < pc.num_layers; ++l) {
        TrainLayerOffsets lo = gLayerOffsets[l];
        bool isLast = (l + 1u == pc.num_layers);

        if (qat && active) {
            float m = 0.0;
            for (uint k = 0; k < lo.in_dim; ++k) {
                m = cynnlMaxAbsAccumulate(m, acts[l][k]);
            }
            float aScale = cynnlInt8SymmetricScale(m);
            float aInv = 1.0 / aScale;
            for (uint k = 0; k < lo.in_dim; ++k) {
                acts[l][k] = cynnlFakeQuant(acts[l][k], aScale, aInv);
            }
        }

        for (uint o = 0; o < lo.out_dim; ++o) {
            float wScale = qat ? qatRowScale(lo.w_offset, o, lo.in_dim) : 1.0;
            float wInv = 1.0 / wScale;

            float acc = gMlpParams[lo.b_offset + o];
            if (active) {
                for (uint k = 0; k < lo.in_dim; ++k) {
                    float w = gMlpParams[lo.w_offset + o * lo.in_dim + k];
                    if (qat) {
                        w = cynnlFakeQuant(w, wScale, wInv);
                    }
                    acc += w * acts[l][k];
                }
            }
            preActs[l][o] = acc;
            acts[l + 1][o] = isLast ? acc : cyntcActivation(acc, actType);
        }
    }

    // Compute loss and output gradient via Slang bwd_diff
    float dCur[CYNTC_MAX_HIDDEN_DIM];
    for (uint i = 0; i < CYNTC_MAX_HIDDEN_DIM; ++i) {
        dCur[i] = 0.0;
    }

    float pixelLoss = 0.0;
    float invNorm = 1.0 / float(pc.batch_size * pc.num_channels);
    if (active) {
        uint targetBase = mi.target_float_offset + (py * mi.width + px) * pc.num_channels;
        for (uint c = 0; c < pc.num_channels; ++c) {
            float pred = acts[pc.num_layers][c];
            float tgt  = gTargetPixels[targetBase + c];
            float cw   = gChannelWeights[c];
            pixelLoss += channelMseLoss(pred, tgt, cw, invNorm);

            DifferentialPair<float> dpPred = diffPair(pred);
            bwd_diff(channelMseLoss)(dpPred, tgt, cw, invNorm, 1.0);
            dCur[c] = dpPred.d;
        }
    }

    // Reduce loss across warp
    sLoss[lane] = pixelLoss;
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0u) {
        float sumL = 0.0;
        for (uint p = 0; p < 32u; ++p) {
            sumL += sLoss[p];
        }
        atomicAddLoss(sumL);
    }

    // Backward pass through MLP layers (reverse order) with warp-level shared reduction
    for (int li = int(pc.num_layers) - 1; li >= 0; --li) {
        uint l = uint(li);
        TrainLayerOffsets lo = gLayerOffsets[l];
        bool isLast = (l + 1u == pc.num_layers);

        float dPre[CYNTC_MAX_HIDDEN_DIM];
        for (uint o = 0; o < lo.out_dim; ++o) {
            if (!active) {
                dPre[o] = 0.0;
            } else if (isLast) {
                dPre[o] = dCur[o];
            } else {
                DifferentialPair<float> dpPre = diffPair(preActs[l][o]);
                bwd_diff(cyntcActivation)(dpPre, actType, dCur[o]);
                dPre[o] = dpPre.d;
            }
            sGrad[lane][o] = dPre[o];
        }
        for (uint k = 0; k < lo.in_dim; ++k) {
            sAct[lane][k] = active ? acts[l][k] : 0.0;
        }
        GroupMemoryBarrierWithGroupSync();

        // Warp-reduced outer-product accumulation: 32x fewer global atomics
        for (uint o = lane; o < lo.out_dim; o += 32u) {
            float gb = 0.0;
            for (uint p = 0; p < 32u; ++p) {
                gb += sGrad[p][o];
            }
            atomicAddGradMlp(lo.b_offset + o, gb);

            for (uint k = 0; k < lo.in_dim; ++k) {
                float gw = 0.0;
                for (uint p = 0; p < 32u; ++p) {
                    gw += sGrad[p][o] * sAct[p][k];
                }
                atomicAddGradMlp(lo.w_offset + o * lo.in_dim + k, gw);
            }
        }
        GroupMemoryBarrierWithGroupSync();

        // Propagate gradient to previous layer input (dIn = W_fq^T * dPre under QAT)
        float dNext[CYNTC_MAX_HIDDEN_DIM];
        for (uint k = 0; k < lo.in_dim; ++k) {
            dNext[k] = 0.0;
        }
        if (active) {
            for (uint o = 0; o < lo.out_dim; ++o) {
                float wScale = qat ? qatRowScale(lo.w_offset, o, lo.in_dim) : 1.0;
                float wInv = 1.0 / wScale;
                for (uint k = 0; k < lo.in_dim; ++k) {
                    float w = gMlpParams[lo.w_offset + o * lo.in_dim + k];
                    if (qat) {
                        w = cynnlFakeQuant(w, wScale, wInv);
                    }
                    dNext[k] += w * dPre[o];
                }
            }
        }
        for (uint k = 0; k < lo.in_dim; ++k) {
            dCur[k] = dNext[k];
        }
    }

    // Scatter gradients into latent grids G0 and G1 (via bwd_diff of sampleLatentSte)
    if (active) {
        scatterGridGrads(mi.g0_float_offset, mi.g0_width, mi.g0_height, pc.grid0_channels, u, v, 0u, dCur);
        scatterGridGrads(mi.g1_float_offset, mi.g1_width, mi.g1_height, pc.grid1_channels, u, v, pc.grid0_channels, dCur);
    }
}
