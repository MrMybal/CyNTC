// CyNTC - Modular MLP backend abstraction (Interfaces & Generics)
// Supports universal FP16/FP32 fallback, DP4a INT8, and future CoopMat / CoopVec drop-ins.
// License: MIT (Clean-Room)

module cyntc_mlp_backend;

import cyntc_types;

public interface ICyntcMlpBackend {
    static void evalPixel(
        CntcGpuMlpHeader mlp,
        ByteAddressBuffer mlpPayload,
        inout float bufA[CYNTC_MAX_HIDDEN_DIM],
        out float outChannels[CYNTC_MAX_OUT_DIM]);
};

CntcLayerMeta loadLayerMeta(ByteAddressBuffer mlpPayload, uint mlpBase, uint layerIdx) {
    uint off = mlpBase + layerIdx * 16u;
    CntcLayerMeta m;
    m.weights_offset  = mlpPayload.Load(off + 0u);
    m.scales_offset   = mlpPayload.Load(off + 4u);
    m.biases_offset   = mlpPayload.Load(off + 8u);
    m.input_act_scale = asfloat(mlpPayload.Load(off + 12u));
    return m;
}

// =============================================================================
// Backend 1: Universal FP16 / FP32 fallback (works on all Vulkan 1.3 + Lavapipe)
// =============================================================================
public struct CyntcFp16Backend : ICyntcMlpBackend {
    public static void evalPixel(
        CntcGpuMlpHeader mlp,
        ByteAddressBuffer mlpPayload,
        inout float bufA[CYNTC_MAX_HIDDEN_DIM],
        out float outChannels[CYNTC_MAX_OUT_DIM])
    {
        float bufB[CYNTC_MAX_HIDDEN_DIM];
        uint baseOff = mlp.data_offset;

        for (uint l = 0; l < mlp.num_layers; ++l) {
            uint inDim  = mlp.layer_dims[l];
            uint outDim = mlp.layer_dims[l + 1];
            bool isLast = (l + 1u == mlp.num_layers);

            CntcLayerMeta meta = loadLayerMeta(mlpPayload, baseOff, l);
            uint wBase = baseOff + meta.weights_offset;
            uint sBase = baseOff + meta.scales_offset;
            uint bBase = baseOff + meta.biases_offset;

            for (uint o = 0; o < outDim; ++o) {
                float acc = 0.0;
                float wScale = asfloat(mlpPayload.Load(sBase + o * 4u));
                float bias   = asfloat(mlpPayload.Load(bBase + o * 4u));

                if (mlp.weight_format == CYNTC_WEIGHT_FP16) {
                    uint rowOff = wBase + o * inDim * 2u;
                    for (uint k = 0; k < inDim; k += 2) {
                        float2 w2 = unpackFp16x2(mlpPayload.Load(rowOff + k * 2u));
                        acc += w2.x * bufA[k] + w2.y * bufA[k + 1];
                    }
                } else {
                    uint rowOff = wBase + o * inDim;
                    for (uint k = 0; k < inDim; k += 4) {
                        float4 w4 = unpackInt8x4(mlpPayload.Load(rowOff + k)) * wScale;
                        acc += w4.x * bufA[k + 0] +
                               w4.y * bufA[k + 1] +
                               w4.z * bufA[k + 2] +
                               w4.w * bufA[k + 3];
                    }
                }

                float y = acc + bias;
                bufB[o] = isLast ? y : cyntcActivation(y, mlp.activation);
            }

            for (uint o = 0; o < outDim; ++o) {
                bufA[o] = bufB[o];
            }
        }

        for (uint c = 0; c < CYNTC_MAX_OUT_DIM; ++c) {
            outChannels[c] = bufA[c];
        }
    }
};

// =============================================================================
// Backend 2: INT8 DP4a (VK_KHR_shader_integer_dot_product via dot4add_i8packed)
// =============================================================================
public struct CyntcDp4aBackend : ICyntcMlpBackend {
    public static void evalPixel(
        CntcGpuMlpHeader mlp,
        ByteAddressBuffer mlpPayload,
        inout float bufA[CYNTC_MAX_HIDDEN_DIM],
        out float outChannels[CYNTC_MAX_OUT_DIM])
    {
        // If weights are FP16, transparently fall back to FP16 evaluation
        if (mlp.weight_format == CYNTC_WEIGHT_FP16) {
            CyntcFp16Backend.evalPixel(mlp, mlpPayload, bufA, outChannels);
            return;
        }

        float bufB[CYNTC_MAX_HIDDEN_DIM];
        uint xPacked[CYNTC_MAX_HIDDEN_DIM / 4];
        uint baseOff = mlp.data_offset;

        for (uint l = 0; l < mlp.num_layers; ++l) {
            uint inDim  = mlp.layer_dims[l];
            uint outDim = mlp.layer_dims[l + 1];
            bool isLast = (l + 1u == mlp.num_layers);

            CntcLayerMeta meta = loadLayerMeta(mlpPayload, baseOff, l);
            uint wBase = baseOff + meta.weights_offset;
            uint sBase = baseOff + meta.scales_offset;
            uint bBase = baseOff + meta.biases_offset;

            float actScale = meta.input_act_scale;
            float invActScale = (actScale > 0.0) ? (1.0 / actScale) : 127.0;

            uint numVec4 = inDim >> 2;
            for (uint kv = 0; kv < numVec4; ++kv) {
                uint k = kv << 2;
                int q0 = quantizeToInt8(bufA[k + 0], invActScale);
                int q1 = quantizeToInt8(bufA[k + 1], invActScale);
                int q2 = quantizeToInt8(bufA[k + 2], invActScale);
                int q3 = quantizeToInt8(bufA[k + 3], invActScale);
                xPacked[kv] = packInt8x4(q0, q1, q2, q3);
            }

            for (uint o = 0; o < outDim; ++o) {
                int acc = 0;
                uint rowOff = wBase + o * inDim;
                for (uint kv = 0; kv < numVec4; ++kv) {
                    uint w4 = mlpPayload.Load(rowOff + (kv << 2));
                    acc = dot4add_i8packed(w4, xPacked[kv], acc);
                }
                float wScale = asfloat(mlpPayload.Load(sBase + o * 4u));
                float bias   = asfloat(mlpPayload.Load(bBase + o * 4u));
                float y = float(acc) * (wScale * actScale) + bias;
                bufB[o] = isLast ? y : cyntcActivation(y, mlp.activation);
            }

            for (uint o = 0; o < outDim; ++o) {
                bufA[o] = bufB[o];
            }
        }

        for (uint c = 0; c < CYNTC_MAX_OUT_DIM; ++c) {
            outChannels[c] = bufA[c];
        }
    }
};
