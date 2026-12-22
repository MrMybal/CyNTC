// CyNTC - Common GPU types, color spaces & differentiable training helpers (backed by CyNNL)
// License: MIT (Clean-Room)

module cyntc_types;

import cynnl;

public static const uint CYNTC_MAX_CHANNELS   = 16;
public static const uint CYNTC_MAX_LAYERS     = 4;
public static const uint CYNTC_MAX_IN_DIM     = 48;
public static const uint CYNTC_MAX_HIDDEN_DIM = 64;
public static const uint CYNTC_MAX_OUT_DIM    = 16;

public static const uint CYNTC_LATENT_INT8_SNORM = 0;
public static const uint CYNTC_LATENT_FP16       = 1;

public static const uint CYNTC_WEIGHT_INT8_PER_ROW = 0;
public static const uint CYNTC_WEIGHT_FP16         = 1;

// Mirrors cyntc::GridFlags (how the latent grids are read)
public static const uint CYNTC_GRID_UNCLAMPED_NEXT = 1u << 0;
public static const uint CYNTC_GRID_WRAP_X         = 1u << 1;
public static const uint CYNTC_GRID_WRAP_Y         = 1u << 2;

public static const uint CYNTC_ACT_HARDSWISH  = 0;
public static const uint CYNTC_ACT_LEAKY_RELU = 1;

public static const float CYNTC_LEAKY_RELU_ALPHA = 0.1;

public CynnlActivationParams cyntcDefaultActParams() {
    CynnlActivationParams p;
    p.leakyAlpha = CYNTC_LEAKY_RELU_ALPHA;
    p.softplusBeta = 1.0;
    p.safeExpMaxLog = 10.0;
    return p;
}

// Mirrors cyntc::CntcMipGridDesc (32 bytes)
public struct CntcMipGridDesc {
    public uint g0_width;
    public uint g0_height;
    public uint g0_byte_offset;
    public uint g0_byte_size;
    public uint g1_width;
    public uint g1_height;
    public uint g1_byte_offset;
    public uint g1_byte_size;
};

// Mirrors per-channel de-normalization parameters uploaded to GPU
public struct CntcChannelNorm {
    public float scale;
    public float bias;
    public uint  color_space;
    public uint  reserved;
};

// Mirrors asset grid & CyNNL MLP metadata for sampling (64 bytes)
public struct CntcGpuAssetInfo {
    public uint width;
    public uint height;
    public uint num_channels;
    public uint num_mips;
    public uint mlp_id;            // Selected MLP slot (0 for single-MLP assets)
    public uint latent_format;
    public uint grid0_channels;
    public uint grid1_channels;
    public uint pos_encoding_dims;
    public uint apply_denorm;
    public uint num_layers;        // Active MLP layer count
    public uint weight_format;     // 0=INT8_PER_ROW, 1=FP16
    public uint grid_flags;        // CYNTC_GRID_*
    public uint pad0;
    public uint pad1;
    public uint pad2;
};

// Matches cynnl_coopvec::CynnlCoopLayerMeta (48 bytes) without pulling spvCooperativeVectorNV
public struct CntcCoopLayerMeta {
    public uint inDim;
    public uint outDim;
    public uint paddedIn;
    public uint paddedOut;
    public uint srcWeightOffset;
    public uint srcBiasOffset;
    public uint dstWeightHalfOff;
    public uint dstBiasHalfOff;
    public uint optWeightByteOff;
    public uint useBias;
    public uint activation;        // CyNNL Activation enum ID
    public uint pad0;
};

// Unpack 4 signed int8 values from a 32-bit word into float4 (used for INT8 latent grids)
public float4 unpackInt8x4(uint packed) {
    int a = int(packed << 24) >> 24;
    int b = int(packed << 16) >> 24;
    int c = int(packed << 8)  >> 24;
    int d = int(packed)       >> 24;
    return float4(float(a), float(b), float(c), float(d));
}

// Unpack 2 IEEE-754 binary16 values from a 32-bit word (used for FP16 latent grids)
public float2 unpackFp16x2(uint packed) {
    return float2(f16tof32(packed & 0xFFFFu), f16tof32(packed >> 16));
}

// Differentiable wrapper over CyNNL activations for Slang bwd_diff in cyntc_train_step
[BackwardDerivative(cyntcActivationBwd)]
public float cyntcActivation(float x, no_diff uint act_type) {
    uint cynnlAct = (act_type == CYNTC_ACT_LEAKY_RELU) ? CYNNL_ACT_LEAKY_RELU : CYNNL_ACT_HARD_SWISH;
    return cynnlActivateForward(cynnlAct, x, cyntcDefaultActParams());
}

public void cyntcActivationBwd(inout DifferentialPair<float> x, uint act_type, float dOut) {
    uint cynnlAct = (act_type == CYNTC_ACT_LEAKY_RELU) ? CYNNL_ACT_LEAKY_RELU : CYNNL_ACT_HARD_SWISH;
    float grad = cynnlActivateBackward(cynnlAct, x.p, dOut, cyntcDefaultActParams());
    x = diffPair(x.p, grad);
}

// Latent Int8Snorm fake quantization (fixed scale 1/127 over [-1, 1]) with a clipped STE.
// Rounds with CyNNL's INT8 rule (cynnlQuantizeInt8: half away from zero, NaN -> 0), exactly like the
// CPU trainer and the exporter (q = quantizeToInt8(x * 127), value = q * (1/127)).
[BackwardDerivative(cyntcFakeQuantSteBwd)]
public float cyntcFakeQuantSte(float x, no_diff float scale, no_diff float invScale) {
    return float(cynnlQuantizeInt8(x, invScale)) * scale;
}

public void cyntcFakeQuantSteBwd(inout DifferentialPair<float> x, float scale, float invScale, float dOut) {
    float limit = 127.0 * scale;
    float grad = (abs(x.p) <= limit) ? dOut : 0.0;
    x = diffPair(x.p, grad);
}

// Deterministic PCG32 PRNG (identical to CPU backend)
public uint pcg32Hash(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

public float triSigned(float x) {
    float f = x - floor(x);
    return 1.0 - 4.0 * abs(f - 0.5);
}

public float srgbToLinear(float c) {
    c = clamp(c, 0.0, 1.0);
    return (c <= 0.04045) ? (c / 12.92) : pow((c + 0.055) / 1.055, 2.4);
}

public float linearToSrgb(float c) {
    c = clamp(c, 0.0, 1.0);
    return (c <= 0.0031308) ? (c * 12.92) : (1.055 * pow(c, 1.0 / 2.4) - 0.055);
}
