// CyNTC - Common GPU types, unpacking helpers, color spaces & differentiable activations
// License: MIT (Clean-Room)

module cyntc_types;

public static const uint CYNTC_MAX_CHANNELS   = 16;
public static const uint CYNTC_MAX_LAYERS     = 4;
public static const uint CYNTC_MAX_IN_DIM     = 48;
public static const uint CYNTC_MAX_HIDDEN_DIM = 64;
public static const uint CYNTC_MAX_OUT_DIM    = 16;

public static const uint CYNTC_LATENT_INT8_SNORM = 0;
public static const uint CYNTC_LATENT_FP16       = 1;

public static const uint CYNTC_WEIGHT_INT8_PER_ROW = 0;
public static const uint CYNTC_WEIGHT_FP16         = 1;

public static const uint CYNTC_ACT_HARDSWISH  = 0;
public static const uint CYNTC_ACT_LEAKY_RELU = 1;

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

// GPU-friendly unpacked MLP header (64 bytes, 32-bit aligned for 100% Vulkan 1.3 portability)
public struct CntcGpuMlpHeader {
    public uint mlp_id;
    public uint weight_format;
    public uint activation;
    public uint num_layers;
    public uint layer_dims[5];
    public uint data_offset;
    public uint data_size;
    public uint reserved[5];
};

// Mirrors cyntc::CntcLayerMeta (16 bytes)
public struct CntcLayerMeta {
    public uint  weights_offset;
    public uint  scales_offset;
    public uint  biases_offset;
    public float input_act_scale;
};

// Mirrors per-channel de-normalization parameters uploaded to GPU
public struct CntcChannelNorm {
    public float scale;
    public float bias;
    public uint  color_space;
    public uint  reserved;
};

// Mirrors asset grid metadata for sampling
public struct CntcGpuAssetInfo {
    public uint width;
    public uint height;
    public uint num_channels;
    public uint num_mips;
    public uint mlp_id;
    public uint latent_format;
    public uint grid0_channels;
    public uint grid1_channels;
    public uint pos_encoding_dims;
    public uint apply_denorm;
    public uint reserved0;
    public uint reserved1;
};

// Unpack 4 signed int8 values from a 32-bit word into float4
public float4 unpackInt8x4(uint packed) {
    int a = int(packed << 24) >> 24;
    int b = int(packed << 16) >> 24;
    int c = int(packed << 8)  >> 24;
    int d = int(packed)       >> 24;
    return float4(float(a), float(b), float(c), float(d));
}

// Pack 4 signed int8 values (clamped to [-127, 127]) into a 32-bit word for DP4a
public uint packInt8x4(int a, int b, int c, int d) {
    return (uint(a & 0xFF)) |
           (uint(b & 0xFF) << 8) |
           (uint(c & 0xFF) << 16) |
           (uint(d & 0xFF) << 24);
}

public int quantizeToInt8(float x, float inv_scale) {
    float s = clamp(x * inv_scale, -127.0, 127.0);
    return int(round(s));
}

// Unpack 2 IEEE-754 binary16 values from a 32-bit word
public float2 unpackFp16x2(uint packed) {
    return float2(f16tof32(packed & 0xFFFFu), f16tof32(packed >> 16));
}

// Differentiable activations (exact match with CPU decoder_cpu.cpp)
[Differentiable]
public float cyntcHardSwish(float x) {
    float t = clamp(x + 3.0, 0.0, 6.0);
    return x * (t * (1.0 / 6.0));
}

[Differentiable]
public float cyntcLeakyRelu(float x) {
    return (x >= 0.0) ? x : (0.1 * x);
}

[Differentiable]
public float cyntcActivation(float x, no_diff uint act_type) {
    if (act_type == CYNTC_ACT_LEAKY_RELU) {
        return cyntcLeakyRelu(x);
    }
    return cyntcHardSwish(x);
}

// Quantization-Aware Training (QAT) Straight-Through Estimator (STE)
// Forward: quantizes symmetrically to [-127, 127] * scale
// Backward: passes gradient straight through inside the clip range [-127*scale, 127*scale]
[BackwardDerivative(cyntcFakeQuantSteBwd)]
public float cyntcFakeQuantSte(float x, no_diff float scale) {
    float inv_s = 1.0 / max(scale, 1e-8);
    float q = round(clamp(x * inv_s, -127.0, 127.0));
    return q * scale;
}

public void cyntcFakeQuantSteBwd(inout DifferentialPair<float> x, float scale, float dOut) {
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
