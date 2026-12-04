// CyNTC - GPU Training Forward + Backward pass (Slang [Differentiable] + bwd_diff + QAT STE)
// QAT follows CyNNL's reference scheme (<cynnl/core/qat.hpp>, cynnlFakeQuant): per-row INT8 weights and
// per-sample INT8 layer inputs (dynamic maxAbs/127 scales), straight-through gradients; dW uses the
// fake-quantized inputs and dIn the fake-quantized weights, exactly like cynnl::CpuMlp and DP4a inference.
//
// Work decomposition (one workgroup = 32 samples x 8 row groups = 256 threads):
//   thread t: sample s = t & 31, row group q = t >> 5. Row group q owns rows q, q+8, q+16, ... of every
//   layer output (= the same rows of the next layer input), so a thread keeps at most 8 values per
//   layer (pre-activations for the backward) instead of whole activation vectors, and the serial work
//   of a thread is 1/8 of a sample.
// Groupshared memory: two 64 x 32 float tiles = 16384 bytes, the Vulkan guaranteed minimum of
// maxComputeSharedMemorySize:
//   sX = layer input of the 32 samples (fake-quantized) / staged weights during the dIn pass,
//   sG = dL/dpre of the 32 samples / staged weights during the forward pass / small reductions.
//   Weights are staged per chunk of rows (<= 2048 floats) so the matrix-vector products read them with
//   broadcast LDS loads instead of one global load per weight and thread.
// Gradients:
//   - MLP: every workgroup reduces its 32 samples in groupshared memory (fixed order) and stores the
//     result in its own slot of gMlpPartials (plain stores, no atomics). cyntc_optim's check pass sums
//     the slots in a fixed order: MLP gradients and the loss are run-to-run deterministic. Only when
//     there are more workgroups than slots are slots shared and accumulated with float atomics.
//   - Latents: scattered with float atomics (bilinear footprint of each sample). Workgroup w adds into
//     replica w % latent_slots of the latent gradient buffer, which divides the contention on coarse
//     grids by latent_slots; cyntc_optim's check pass sums the replicas in a fixed order.
// Modes (push constant `mode`):
//   0 = train step, 1 = fake-quantize every MLP weight row once into gMlpFq (QAT steps; 8 rows per group).
// License: MIT (Clean-Room)

module cyntc_train_step;

import cynnl;
import cyntc_types;
import cyntc_grid;

static const uint TS_SAMPLES      = 32u;                                  // samples per workgroup
static const uint TS_ROW_GROUPS   = 8u;                                   // threads per sample
static const uint TS_THREADS      = TS_SAMPLES * TS_ROW_GROUPS;           // 128
static const uint TS_ROWS         = CYNTC_MAX_HIDDEN_DIM / TS_ROW_GROUPS; // max rows owned per thread (16)
static const uint TS_OUT_ROWS     = CYNTC_MAX_OUT_DIM / TS_ROW_GROUPS;    // max output rows per thread (4)
static const uint TS_TILE_FLOATS  = CYNTC_MAX_HIDDEN_DIM * TS_SAMPLES;    // 2048 floats per tile
static const uint TS_MAX_POS_DIMS = 16u;                                  // cyntcComputePositionalEncoding writes <= 16

static const uint TS_MODE_TRAIN       = 0u;
static const uint TS_MODE_PREPARE_FQW = 1u;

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
    uint  mode;               // TS_MODE_*
    uint  write_loss;         // 1: reduce the batch loss into the slot's last float (last step only)
    uint  partial_slots;      // number of MLP gradient slots in gMlpPartials
    uint  partial_stride;     // floats per slot (MLP parameter count + 1 loss float)
    uint  partial_exclusive;  // 1: one workgroup per slot (plain stores), 0: shared slots (atomics)
    uint  latent_slots;       // replicas of the latent gradient buffer (workgroup w adds into w % slots)
    uint  latent_stride;      // floats per replica (latent parameter count)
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
[[vk::binding(6, 0)]] RWStructuredBuffer<float>            gMlpFq;          // per-row fake-quantized weights (QAT)
#ifdef CYNTC_USE_HW_FLOAT_ATOMIC
[[vk::binding(7, 0)]] RWStructuredBuffer<float>            gLatentGradsF32; // Hardware VK_EXT_shader_atomic_float, [slots][stride]
[[vk::binding(8, 0)]] RWStructuredBuffer<float>            gMlpPartialsF32;

void atomicAddGradLatent(uint idx, float val) {
    if (val != 0.0) InterlockedAdd(gLatentGradsF32[idx], val);
}
void storeMlpPartial(uint idx, float val) {
    gMlpPartialsF32[idx] = val;
}
void atomicAddMlpPartial(uint idx, float val) {
    if (val != 0.0) InterlockedAdd(gMlpPartialsF32[idx], val);
}
#else
[[vk::binding(7, 0)]] RWStructuredBuffer<uint>             gLatentGradsU32; // CyNNL CAS fallback, [slots][stride]
[[vk::binding(8, 0)]] RWStructuredBuffer<uint>             gMlpPartialsU32;

void atomicAddGradLatent(uint idx, float val) {
    cynnlAtomicAddFloat(gLatentGradsU32, idx, val);
}
void storeMlpPartial(uint idx, float val) {
    gMlpPartialsU32[idx] = asuint(val);
}
void atomicAddMlpPartial(uint idx, float val) {
    cynnlAtomicAddFloat(gMlpPartialsU32, idx, val);
}
#endif

// Writes one workgroup-reduced MLP gradient (or the loss) into this workgroup's slot.
void writeMlpPartial(uint group, uint idx, float val) {
    uint a = (group % pc.partial_slots) * pc.partial_stride + idx;
    if (pc.partial_exclusive != 0u) {
        storeMlpPartial(a, val);
    } else {
        atomicAddMlpPartial(a, val);
    }
}

// Weight used by the forward and dIn passes: fake-quantized per row under QAT, FP32 master otherwise.
float loadWeight(uint idx, bool qat) {
    return qat ? gMlpFq[idx] : gMlpParams[idx];
}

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

// Bilinear footprint of (u, v) in one latent grid (float offsets of the 4 texels + weights).
struct GridTap {
    uint  base00;
    uint  base10;
    uint  base01;
    uint  base11;
    float w00;
    float w10;
    float w01;
    float w11;
};

GridTap makeGridTap(uint grid_float_offset, uint gw, uint gh, uint channels, float u, float v) {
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

    GridTap tap;
    tap.w00 = (1.0 - tx) * (1.0 - ty);
    tap.w10 = tx * (1.0 - ty);
    tap.w01 = (1.0 - tx) * ty;
    tap.w11 = tx * ty;
    tap.base00 = grid_float_offset + (uint(iy0) * gw + uint(ix0)) * channels;
    tap.base10 = grid_float_offset + (uint(iy0) * gw + uint(ix1)) * channels;
    tap.base01 = grid_float_offset + (uint(iy1) * gw + uint(ix0)) * channels;
    tap.base11 = grid_float_offset + (uint(iy1) * gw + uint(ix1)) * channels;
    return tap;
}

float sampleGridChannel(GridTap tap, uint c) {
    return sampleLatentSte(
        gLatentParams[tap.base00 + c],
        gLatentParams[tap.base10 + c],
        gLatentParams[tap.base01 + c],
        gLatentParams[tap.base11 + c],
        tap.w00, tap.w10, tap.w01, tap.w11,
        pc.qat_enabled, pc.latent_quant_scale, pc.latent_quant_inv);
}

void scatterGridChannelGrad(GridTap tap, uint c, float g, uint slotBase) {
    if (g == 0.0) return;

    DifferentialPair<float> dp00 = diffPair(gLatentParams[tap.base00 + c]);
    DifferentialPair<float> dp10 = diffPair(gLatentParams[tap.base10 + c]);
    DifferentialPair<float> dp01 = diffPair(gLatentParams[tap.base01 + c]);
    DifferentialPair<float> dp11 = diffPair(gLatentParams[tap.base11 + c]);

    bwd_diff(sampleLatentSte)(
        dp00, dp10, dp01, dp11,
        tap.w00, tap.w10, tap.w01, tap.w11,
        pc.qat_enabled, pc.latent_quant_scale, pc.latent_quant_inv,
        g);

    atomicAddGradLatent(slotBase + tap.base00 + c, dp00.d);
    atomicAddGradLatent(slotBase + tap.base10 + c, dp10.d);
    atomicAddGradLatent(slotBase + tap.base01 + c, dp01.d);
    atomicAddGradLatent(slotBase + tap.base11 + c, dp11.d);
}

// Number of rows q, q + TS_ROW_GROUPS, q + 2 * TS_ROW_GROUPS, ... below `dim` (rows owned by row group q).
uint ownedRows(uint dim, uint q) {
    return (dim > q) ? ((dim - q + TS_ROW_GROUPS - 1u) / TS_ROW_GROUPS) : 0u;
}

// Groupshared tiles (2 x 2048 floats = 16384 bytes, see the header).
groupshared float sX[TS_TILE_FLOATS];
groupshared float sG[TS_TILE_FLOATS];

// sX[k][s], XOR-swizzled: conflict-free both for per-sample access (lanes walk s) and for the dW pass
// (lanes walk k).
uint xIdx(uint k, uint s) {
    return k * TS_SAMPLES + (s ^ (k & (TS_SAMPLES - 1u)));
}
// sG[o][s]
uint gIdx(uint o, uint s) {
    return o * TS_SAMPLES + s;
}

// Rows of one layer whose weights fit in one tile.
uint weightChunkRows(uint inDim) {
    return max(1u, TS_TILE_FLOATS / max(inDim, 1u));
}

// Mode 1: CyNNL reference per-row INT8 fake quantization of every weight row (TS_ROW_GROUPS rows per
// workgroup, 32 threads per row).
void prepareFakeQuantWeights(uint group, uint q, uint lane) {
    uint r = group * TS_ROW_GROUPS + q;
    bool found = false;
    uint rowBase = 0u;
    uint inDim = 0u;
    for (uint l = 0; l < pc.num_layers; ++l) {
        TrainLayerOffsets lo = gLayerOffsets[l];
        if (!found) {
            if (r < lo.out_dim) {
                found = true;
                rowBase = lo.w_offset + r * lo.in_dim;
                inDim = lo.in_dim;
            } else {
                r -= lo.out_dim;
            }
        }
    }

    float m = 0.0;
    for (uint k = lane; k < inDim; k += TS_SAMPLES) {
        m = cynnlMaxAbsAccumulate(m, gMlpParams[rowBase + k]);
    }
    sG[q * TS_SAMPLES + lane] = m;
    GroupMemoryBarrierWithGroupSync();
    m = 0.0;
    for (uint p = 0; p < TS_SAMPLES; ++p) {
        m = cynnlMaxAbsAccumulate(m, sG[q * TS_SAMPLES + p]); // max is exact in any order
    }
    float wScale = cynnlInt8SymmetricScale(m);
    float wInv = 1.0 / wScale;
    for (uint k = lane; k < inDim; k += TS_SAMPLES) {
        gMlpFq[rowBase + k] = cynnlFakeQuant(gMlpParams[rowBase + k], wScale, wInv);
    }
}

[shader("compute")]
[numthreads(TS_THREADS, 1, 1)]
public void mainTrainStep(
    uint3 groupId : SV_GroupID,
    uint3 ltid : SV_GroupThreadID)
{
    uint t = ltid.x;
    uint s = t & (TS_SAMPLES - 1u);
    uint q = t / TS_SAMPLES;
    uint group = groupId.x;

    if (pc.mode == TS_MODE_PREPARE_FQW) {
        prepareFakeQuantWeights(group, q, s);
        return; // uniform for the whole dispatch
    }

    uint idx = group * TS_SAMPLES + s;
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

    bool qat = (pc.qat_enabled != 0u);
    uint numLayers = pc.num_layers;
    uint featLatent = pc.grid0_channels + pc.grid1_channels;

    // Per-thread state, owned rows only.
    float x0[TS_ROWS];                              // layer-0 input after fake-quant (dW of layer 0)
    float gr[TS_ROWS];                              // dL/dpre of the current layer, then dL/dinput
    float pre[(CYNTC_MAX_LAYERS - 1u) * TS_ROWS];   // hidden pre-activations (needed by the backward)
    float aScale[CYNTC_MAX_LAYERS];                 // per-sample input scale of every layer

    // ---- Layer-0 input features (latent grids + positional encoding) -> sX, owned rows ----
    {
        float pe[CYNTC_MAX_HIDDEN_DIM];
        [ForceUnroll]
        for (uint i = 0; i < CYNTC_MAX_HIDDEN_DIM; ++i) {
            pe[i] = 0.0;
        }
        float fx = u * float(mi.g0_width);
        float fy = v * float(mi.g0_height);
        float lod_norm = (!isCluster && pc.num_mips > 1u) ? (float(mip) / float(pc.num_mips - 1u)) : 0.0;
        cyntcComputePositionalEncoding(fx, fy, lod_norm, pc.pos_dims, 0u, pe);

        GridTap tap0 = makeGridTap(mi.g0_float_offset, mi.g0_width, mi.g0_height, pc.grid0_channels, u, v);
        GridTap tap1 = makeGridTap(mi.g1_float_offset, mi.g1_width, mi.g1_height, pc.grid1_channels, u, v);
        uint nIn0 = ownedRows(gLayerOffsets[0].in_dim, q);
        for (uint j = 0; j < nIn0; ++j) {
            uint k = q + j * TS_ROW_GROUPS;
            float val = 0.0;
            if (active) {
                if (k < pc.grid0_channels) {
                    val = sampleGridChannel(tap0, k);
                } else if (k < featLatent) {
                    val = sampleGridChannel(tap1, k - pc.grid0_channels);
                } else {
                    // Constant indices only, so `pe` stays in registers (no local memory).
                    uint pd = k - featLatent;
                    [ForceUnroll]
                    for (uint i = 0; i < TS_MAX_POS_DIMS; ++i) {
                        if (pd == i) val = pe[i];
                    }
                }
            }
            sX[xIdx(k, s)] = val;
        }
    }

    // ---- Forward ----
    // QAT: the layer input is fake-quantized per sample (STE: the gradient w.r.t. the raw input equals
    // the gradient w.r.t. the quantized one, and dW must see the quantized input); the weights come
    // fake-quantized per row from gMlpFq. sX holds the raw input of the owned rows on entry.
    float pixelLoss = 0.0;
    for (uint l = 0; l < numLayers; ++l) {
        TrainLayerOffsets lo = gLayerOffsets[l];
        bool isLast = (l + 1u == numLayers);
        uint nIn = ownedRows(lo.in_dim, q);
        uint nOut = ownedRows(lo.out_dim, q);

        float sc = 1.0;
        if (qat) {
            float m = 0.0;
            for (uint j = 0; j < nIn; ++j) {
                m = cynnlMaxAbsAccumulate(m, sX[xIdx(q + j * TS_ROW_GROUPS, s)]);
            }
            sG[q * TS_SAMPLES + s] = m;
            GroupMemoryBarrierWithGroupSync();
            m = 0.0;
            [ForceUnroll]
            for (uint g = 0; g < TS_ROW_GROUPS; ++g) {
                m = cynnlMaxAbsAccumulate(m, sG[g * TS_SAMPLES + s]); // max is exact in any order
            }
            sc = cynnlInt8SymmetricScale(m);
        }
        aScale[l] = sc;
        float inv = 1.0 / sc;
        [ForceUnroll]
        for (uint j = 0; j < TS_ROWS; ++j) {
            if (j < nIn) {
                uint xi = xIdx(q + j * TS_ROW_GROUPS, s);
                float xv = 0.0;
                if (active) {
                    float raw = sX[xi];
                    xv = qat ? cynnlFakeQuant(raw, sc, inv) : raw;
                }
                if (l == 0u) x0[j] = xv;
                sX[xi] = xv;
            }
        }
        GroupMemoryBarrierWithGroupSync(); // sX complete, max partials consumed

        // pre[o] = b[o] + sum_k W[o][k] * x[k] for the owned rows; weights staged in sG per row chunk.
        float acc[TS_ROWS];
        [ForceUnroll]
        for (uint j = 0; j < TS_ROWS; ++j) {
            acc[j] = (j < nOut) ? gMlpParams[lo.b_offset + q + j * TS_ROW_GROUPS] : 0.0;
        }
        uint chunkRows = weightChunkRows(lo.in_dim);
        for (uint o0 = 0; o0 < lo.out_dim; o0 += chunkRows) {
            uint o1 = min(lo.out_dim, o0 + chunkRows);
            uint wBase = lo.w_offset + o0 * lo.in_dim;
            uint wCount = (o1 - o0) * lo.in_dim;
            for (uint e = t; e < wCount; e += TS_THREADS) {
                sG[e] = loadWeight(wBase + e, qat);
            }
            GroupMemoryBarrierWithGroupSync();
            for (uint k = 0; k < lo.in_dim; ++k) {
                float xv = sX[xIdx(k, s)];
                [ForceUnroll]
                for (uint j = 0; j < TS_ROWS; ++j) {
                    uint o = q + j * TS_ROW_GROUPS;
                    if (j < nOut && o >= o0 && o < o1) {
                        acc[j] += sG[(o - o0) * lo.in_dim + k] * xv;
                    }
                }
            }
            GroupMemoryBarrierWithGroupSync(); // sX/sG reads done before they are overwritten
        }

        if (!isLast) {
            // Raw input of the next layer (owned rows) -> sX
            [ForceUnroll]
            for (uint j = 0; j < TS_ROWS; ++j) {
                if (j < nOut) {
                    pre[l * TS_ROWS + j] = acc[j];
                    sX[xIdx(q + j * TS_ROW_GROUPS, s)] = cyntcActivation(acc[j], actType);
                }
            }
        } else {
            // Loss and output gradient via Slang bwd_diff (output rows: at most CYNTC_MAX_OUT_DIM)
            float invNorm = 1.0 / float(pc.batch_size * pc.num_channels);
            uint targetBase = mi.target_float_offset + (py * mi.width + px) * pc.num_channels;
            [ForceUnroll]
            for (uint j = 0; j < TS_ROWS; ++j) {
                gr[j] = 0.0;
            }
            [ForceUnroll]
            for (uint j = 0; j < TS_OUT_ROWS; ++j) {
                uint c = q + j * TS_ROW_GROUPS;
                if (active && j < nOut && c < pc.num_channels) {
                    float pred = acc[j];
                    float tgt  = gTargetPixels[targetBase + c];
                    float cw   = gChannelWeights[c];
                    pixelLoss += channelMseLoss(pred, tgt, cw, invNorm);

                    DifferentialPair<float> dpPred = diffPair(pred);
                    bwd_diff(channelMseLoss)(dpPred, tgt, cw, invNorm, 1.0);
                    gr[j] = dpPred.d;
                }
            }
        }
    }

    // Batch loss (last step only): fixed-order reduction of the per-thread partial sums.
    if (pc.write_loss != 0u) {
        sG[t] = pixelLoss;
        GroupMemoryBarrierWithGroupSync();
        if (t == 0u) {
            float sumL = 0.0;
            for (uint p = 0; p < TS_THREADS; ++p) {
                sumL += sG[p];
            }
            writeMlpPartial(group, pc.partial_stride - 1u, sumL);
        }
        GroupMemoryBarrierWithGroupSync();
    }

    // ---- Backward (reverse layer order); sX holds the input of layer l on entry ----
    for (int li = int(numLayers) - 1; li >= 0; --li) {
        uint l = uint(li);
        TrainLayerOffsets lo = gLayerOffsets[l];
        uint nIn = ownedRows(lo.in_dim, q);
        uint nOut = ownedRows(lo.out_dim, q);

        // dL/dpre of the 32 samples -> sG
        [ForceUnroll]
        for (uint j = 0; j < TS_ROWS; ++j) {
            if (j < nOut) sG[gIdx(q + j * TS_ROW_GROUPS, s)] = gr[j];
        }
        GroupMemoryBarrierWithGroupSync();

        // Workgroup-reduced outer products, sample order p = 0..31:
        //   dW[o][k] = sum_p dPre[p][o] * x[p][k], db[o] = sum_p dPre[p][o].
        // Thread (lane, q): columns k = lane, lane + 32 (< in_dim), owned rows o = q + j * TS_ROW_GROUPS; the bias
        // sums ride along with the first column (written by lane 0).
        for (uint k = s; k < lo.in_dim; k += TS_SAMPLES) {
            float gw[TS_ROWS];
            float gb[TS_ROWS];
            [ForceUnroll]
            for (uint j = 0; j < TS_ROWS; ++j) {
                gw[j] = 0.0;
                gb[j] = 0.0;
            }
            for (uint p = 0; p < TS_SAMPLES; ++p) {
                float xv = sX[xIdx(k, p)];
                [ForceUnroll]
                for (uint j = 0; j < TS_ROWS; ++j) {
                    if (j < nOut) {
                        float g = sG[gIdx(q + j * TS_ROW_GROUPS, p)];
                        gw[j] += g * xv;
                        gb[j] += g;
                    }
                }
            }
            [ForceUnroll]
            for (uint j = 0; j < TS_ROWS; ++j) {
                if (j < nOut) {
                    uint o = q + j * TS_ROW_GROUPS;
                    writeMlpPartial(group, lo.w_offset + o * lo.in_dim + k, gw[j]);
                    if (k == 0u) writeMlpPartial(group, lo.b_offset + o, gb[j]);
                }
            }
        }
        GroupMemoryBarrierWithGroupSync(); // dW reads of sX done: sX becomes the weight staging tile

        // Gradient w.r.t. the layer input, owned input rows (dIn = W_fq^T * dPre under QAT), o order.
        [ForceUnroll]
        for (uint j = 0; j < TS_ROWS; ++j) {
            gr[j] = 0.0;
        }
        uint chunkRows = weightChunkRows(lo.in_dim);
        for (uint o0 = 0; o0 < lo.out_dim; o0 += chunkRows) {
            uint o1 = min(lo.out_dim, o0 + chunkRows);
            uint wBase = lo.w_offset + o0 * lo.in_dim;
            uint wCount = (o1 - o0) * lo.in_dim;
            for (uint e = t; e < wCount; e += TS_THREADS) {
                sX[e] = loadWeight(wBase + e, qat);
            }
            GroupMemoryBarrierWithGroupSync();
            for (uint o = o0; o < o1; ++o) {
                float g = sG[gIdx(o, s)];
                uint rowBase = (o - o0) * lo.in_dim + q;
                [ForceUnroll]
                for (uint j = 0; j < TS_ROWS; ++j) {
                    if (j < nIn) gr[j] += sX[rowBase + j * TS_ROW_GROUPS] * g;
                }
            }
            GroupMemoryBarrierWithGroupSync(); // sX/sG reads done
        }

        if (l > 0u) {
            // dL/dpre of layer l-1 (owned rows), then its input recomputed into sX
            [ForceUnroll]
            for (uint j = 0; j < TS_ROWS; ++j) {
                float d = 0.0;
                if (active && j < nIn) {
                    DifferentialPair<float> dpPre = diffPair(pre[(l - 1u) * TS_ROWS + j]);
                    bwd_diff(cyntcActivation)(dpPre, actType, gr[j]);
                    d = dpPre.d;
                }
                gr[j] = d;
            }
            uint nInPrev = ownedRows(gLayerOffsets[l - 1u].in_dim, q);
            if (l == 1u) {
                [ForceUnroll]
                for (uint j = 0; j < TS_ROWS; ++j) {
                    if (j < nInPrev) sX[xIdx(q + j * TS_ROW_GROUPS, s)] = x0[j];
                }
            } else {
                float sc = aScale[l - 1u];
                float inv = 1.0 / sc;
                for (uint j = 0; j < nInPrev; ++j) {
                    float xv = 0.0;
                    if (active) {
                        float a = cyntcActivation(pre[(l - 2u) * TS_ROWS + j], actType);
                        xv = qat ? cynnlFakeQuant(a, sc, inv) : a;
                    }
                    sX[xIdx(q + j * TS_ROW_GROUPS, s)] = xv;
                }
            }
        }
    }

    // Scatter gradients into latent grids G0 and G1 (via bwd_diff of sampleLatentSte), owned channels.
    // gr goes through the thread's own sX entries so the loop below is not unrolled.
    [ForceUnroll]
    for (uint j = 0; j < TS_ROWS; ++j) {
        sX[xIdx(q + j * TS_ROW_GROUPS, s)] = gr[j];
    }
    if (active) {
        GridTap tap0 = makeGridTap(mi.g0_float_offset, mi.g0_width, mi.g0_height, pc.grid0_channels, u, v);
        GridTap tap1 = makeGridTap(mi.g1_float_offset, mi.g1_width, mi.g1_height, pc.grid1_channels, u, v);
        uint nLat = ownedRows(featLatent, q);
        uint slotBase = (group % pc.latent_slots) * pc.latent_stride;
        for (uint j = 0; j < nLat; ++j) {
            uint k = q + j * TS_ROW_GROUPS;
            float g = sX[xIdx(k, s)];
            if (k < pc.grid0_channels) {
                scatterGridChannelGrad(tap0, k, g, slotBase);
            } else {
                scatterGridChannelGrad(tap1, k - pc.grid0_channels, g, slotBase);
            }
        }
    }
}
