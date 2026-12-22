#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace cyntc {

// 2.0: CntcGridHeader::flags says how the latent grids are read. A reader of format 1 would ignore them
// and decode something else, so it must refuse these files: hence the new major version.
// 1.1: payload CRC32 (kFileFlagPayloadCrc32). Still read, and still written for an asset without grid flags.
inline constexpr uint32_t kFormatVersionMajor = 2;
inline constexpr uint32_t kFormatVersionMinor = 0;
inline constexpr uint32_t kFormatVersion = (kFormatVersionMajor << 16) | kFormatVersionMinor;
inline constexpr uint32_t kFormatVersion1 = (1u << 16) | 1u;

inline constexpr std::array<uint8_t, 8> kFileMagic = {'C', 'Y', 'N', 'T', 'C', 0x00, 0x01, 0x00};

inline constexpr uint32_t kMaxChannels   = 16;
inline constexpr uint32_t kMaxTextures   = 16;
inline constexpr uint32_t kMaxMips       = 16;
inline constexpr uint32_t kMaxLayers     = 4;
inline constexpr uint32_t kMaxInDim      = 48;
inline constexpr uint32_t kMaxHiddenDim  = 64;
inline constexpr uint32_t kMaxOutDim     = 16;
inline constexpr uint32_t kMaxTextureDim = 65536; // largest accepted width/height (base image and latent grids)
inline constexpr uint32_t kMaxGridScaleLog2 = 12; // latent grid downscale factor at most 1/4096
inline constexpr uint32_t kSectionAlign  = 16;

constexpr uint32_t makeFourCC(char a, char b, char c, char d) noexcept {
    return static_cast<uint32_t>(static_cast<uint8_t>(a)) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b)) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(c)) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(d)) << 24);
}

inline constexpr uint32_t kChunkMeta = makeFourCC('M', 'E', 'T', 'A');
inline constexpr uint32_t kChunkGrid = makeFourCC('G', 'R', 'I', 'D');
inline constexpr uint32_t kChunkMlpt = makeFourCC('M', 'L', 'P', 'T');
inline constexpr uint32_t kChunkLatn = makeFourCC('L', 'A', 'T', 'N');
inline constexpr uint32_t kChunkBch7 = makeFourCC('B', 'C', 'H', '7'); // Phase 2 optional BC7 hints
inline constexpr uint32_t kChunkAsth = makeFourCC('A', 'S', 'T', 'H'); // Phase 3 optional ASTC hints

enum FileFlags : uint32_t {
    kFileFlagNone             = 0,
    kFileFlagHasMipmaps       = 1u << 0,
    kFileFlagSharedMlpBank    = 1u << 1,
    kFileFlagHasBc7Hints      = 1u << 2,
    kFileFlagHasAstcHints     = 1u << 3,
    kFileFlagCompressedChunks = 1u << 4, // Per-chunk MIT LZ77 lossless disk compression
    kFileFlagPayloadCrc32     = 1u << 5, // CntcFileHeader::payload_crc32 covers every stored chunk byte
};

// How the latent grids are read (CntcGridHeader::flags). The network was trained with these rules: they
// belong to the asset and never change afterwards.
enum GridFlags : uint32_t {
    kGridFlagNone          = 0,
    kGridFlagUnclampedNext = 1u << 0, // Second cell = first cell + 1 before any clamping: before the centre of
                                      // the first cell, both are that cell. Without it (format 1.x) the second
                                      // cell is counted from the clamped first one, and the left and top edges
                                      // of the texture lean towards the second cell.
    kGridFlagWrapX         = 1u << 1, // The texture repeats along X: beyond an edge, the grids go on with the
                                      // cells of the opposite edge and the positional encoding is periodic, so a
                                      // tiled surface shows no seam. Without it, the edge cells are held.
    kGridFlagWrapY         = 1u << 2, // Same along Y.
};
inline constexpr uint32_t kKnownGridFlags = kGridFlagUnclampedNext | kGridFlagWrapX | kGridFlagWrapY;

enum ChunkFlags : uint32_t {
    kChunkFlagNone       = 0,
    kChunkFlagCompressed = 1u << 0, // Chunk payload is compressed with CyNTC MIT LZ77 codec
};

enum class ColorSpace : uint8_t {
    Linear   = 0,
    SRGB     = 1,
    NormalXY = 2,
    HDR_Log  = 3,
};

enum class DesktopFormat : uint8_t {
    None = 0,
    BC1  = 1,
    BC3  = 2,
    BC4  = 3,
    BC5  = 4,
    BC6H = 5,
    BC7  = 6,
};

enum class ArmFormat : uint8_t {
    None     = 0,
    ASTC_4x4 = 1,
    ASTC_6x6 = 2,
};

enum class LatentFormat : uint8_t {
    Int8Snorm = 0, // [-127, 127] -> [-1.0, 1.0]
    Float16   = 1, // IEEE-754 binary16
};

enum class WeightFormat : uint8_t {
    Int8PerRow = 0, // int8 weights + fp32 per-output-row scale
    Float16    = 1, // IEEE-754 binary16 weights (scales = 1.0)
};

enum class MlpProfile : uint8_t {
    Tiny32     = 0, // 2 hidden layers x 32 (1-4 channels)
    Standard48 = 1, // 2 hidden layers x 48 (5-12 channels)
    Standard64 = 2, // 2 hidden layers x 64 (5-16 channels)
    Deep64     = 3, // 3 hidden layers x 64 (high capacity 8-16 channels)
    Custom     = 4,
};

enum class ActivationType : uint8_t {
    HardSwish = 0, // x * clamp(x + 3, 0, 6) / 6
    LeakyReLU = 1, // x >= 0 ? x : 0.1 * x
};

// =============================================================================
// Binary POD structures (little-endian, 16-byte aligned sections)
// =============================================================================

struct alignas(8) CntcFileHeader {
    uint8_t  magic[8]{};
    uint32_t version = kFormatVersion;
    uint32_t flags = kFileFlagNone;
    uint32_t width = 0;
    uint32_t height = 0;
    uint16_t num_channels = 0;
    uint16_t num_textures = 0;
    uint16_t num_mips = 0;
    uint16_t num_mlps = 0;
    uint32_t num_chunks = 0;
    uint32_t header_crc32 = 0;
    uint64_t chunk_table_offset = 0;
    uint64_t total_file_size = 0;
    uint32_t payload_crc32 = 0; // CRC32 of bytes [end of chunk table, total_file_size) when kFileFlagPayloadCrc32
    uint32_t reserved = 0;
};
static_assert(sizeof(CntcFileHeader) == 64, "CntcFileHeader must be 64 bytes");

struct alignas(8) CntcChunkEntry {
    uint32_t fourcc = 0;
    uint32_t flags = 0;
    uint64_t offset = 0;
    uint64_t compressed_size = 0;
    uint64_t uncompressed_size = 0;
};
static_assert(sizeof(CntcChunkEntry) == 32, "CntcChunkEntry must be 32 bytes");

struct alignas(4) CntcTextureDesc {
    char     name[32]{};
    uint8_t  first_channel = 0;
    uint8_t  channel_count = 0;
    uint8_t  color_space = static_cast<uint8_t>(ColorSpace::Linear);
    uint8_t  desktop_format = static_cast<uint8_t>(DesktopFormat::BC7);
    uint8_t  arm_format = static_cast<uint8_t>(ArmFormat::ASTC_4x4);
    uint8_t  flags = 0;
    uint16_t reserved = 0;
    float    channel_scale[4]{1.0f, 1.0f, 1.0f, 1.0f};
    float    channel_bias[4]{0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t pad[2]{};
};
static_assert(sizeof(CntcTextureDesc) == 80, "CntcTextureDesc must be 80 bytes");

struct alignas(4) CntcGridHeader {
    uint32_t mlp_id = 0;
    uint8_t  latent_format = static_cast<uint8_t>(LatentFormat::Int8Snorm);
    uint8_t  grid0_channels = 8;
    uint8_t  grid1_channels = 8;
    uint8_t  grid0_scale_log2 = 2; // 1/4 resolution
    uint8_t  grid1_scale_log2 = 4; // 1/16 resolution
    uint8_t  pos_encoding_dims = 16;
    uint16_t num_mips = 1;
    uint32_t flags = kGridFlagNone; // GridFlags (0 in format 1.x)
};
static_assert(sizeof(CntcGridHeader) == 16, "CntcGridHeader must be 16 bytes");

struct alignas(4) CntcMipGridDesc {
    uint32_t g0_width = 0;
    uint32_t g0_height = 0;
    uint32_t g0_byte_offset = 0;
    uint32_t g0_byte_size = 0;
    uint32_t g1_width = 0;
    uint32_t g1_height = 0;
    uint32_t g1_byte_offset = 0;
    uint32_t g1_byte_size = 0;
};
static_assert(sizeof(CntcMipGridDesc) == 32, "CntcMipGridDesc must be 32 bytes");

struct alignas(4) CntcMlpHeader {
    uint32_t mlp_id = 0;
    uint8_t  profile = static_cast<uint8_t>(MlpProfile::Tiny32);
    uint8_t  weight_format = static_cast<uint8_t>(WeightFormat::Int8PerRow);
    uint8_t  activation = static_cast<uint8_t>(ActivationType::HardSwish);
    uint8_t  num_layers = 3; // e.g., 2 hidden + 1 output
    uint16_t layer_dims[5]{}; // [D_in, H0, H1, D_out_padded, 0]
    uint16_t reserved = 0;
    uint32_t data_offset = 0; // byte offset inside MLPT payload buffer (16-byte aligned)
    uint32_t data_size = 0;
    uint32_t reserved2 = 0;
};
static_assert(sizeof(CntcMlpHeader) == 32, "CntcMlpHeader must be 32 bytes");

struct alignas(4) CntcLayerMeta {
    uint32_t weights_offset = 0; // relative to MLP data_offset
    uint32_t scales_offset = 0;  // relative to MLP data_offset (out_dim floats)
    uint32_t biases_offset = 0;  // relative to MLP data_offset (out_dim floats)
    float    input_act_scale = 1.0f / 127.0f;
};
static_assert(sizeof(CntcLayerMeta) == 16, "CntcLayerMeta must be 16 bytes");

// =============================================================================
// Utility helpers
// =============================================================================

constexpr uint32_t alignUp(uint32_t value, uint32_t align = kSectionAlign) noexcept {
    return (value + align - 1u) & ~(align - 1u);
}

constexpr uint64_t alignUp64(uint64_t value, uint64_t align = kSectionAlign) noexcept {
    return (value + align - 1ull) & ~(align - 1ull);
}

uint32_t computeCrc32(const void* data, size_t size, uint32_t seed = 0) noexcept;

// IEEE-754 binary16 conversions (deterministic, zero hardware instruction dependency)
uint16_t floatToHalf(float value) noexcept;
float    halfToFloat(uint16_t h) noexcept;

// An HDR_Log texture decodes to linear values above 1. BC6H stores them; the other block formats encoded here
// keep [0, 1] and would lose the rest, so the encoder and Modes B/C refuse them for such a texture.
constexpr bool keepsHdr(DesktopFormat fmt) noexcept { return fmt == DesktopFormat::BC6H; }
constexpr bool keepsHdr(ArmFormat) noexcept { return false; } // ASTC blocks are written in the LDR profile

std::string_view toString(ColorSpace cs) noexcept;
std::string_view toString(DesktopFormat fmt) noexcept;
std::string_view toString(ArmFormat fmt) noexcept;
std::string_view toString(MlpProfile profile) noexcept;
std::string_view toString(LatentFormat fmt) noexcept;
std::string_view toString(WeightFormat fmt) noexcept;

// Returns theoretical bits-per-pixel for a hardware block-compressed format
float formatBpp(DesktopFormat fmt) noexcept;
float formatBpp(ArmFormat fmt) noexcept;

} // namespace cyntc
