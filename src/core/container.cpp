#include <cyntc/core/container.hpp>
#include <cyntc/core/bc7_hints.hpp>

#include <cynnl/core/file_io.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <new>

namespace cyntc {

const CntcMlpHeader* CntcAsset::findMlp(uint32_t mlp_id) const noexcept {
    for (const auto& h : mlp_headers) {
        if (h.mlp_id == mlp_id) {
            return &h;
        }
    }
    return nullptr;
}

double CntcAsset::effectiveBpp() const noexcept {
    const double base_pixels = static_cast<double>(header.width) * static_cast<double>(header.height);
    if (base_pixels <= 0.0) {
        return 0.0;
    }
    const double total_bytes =
        static_cast<double>(sizeof(CntcFileHeader)) +
        static_cast<double>(textures.size() * sizeof(CntcTextureDesc)) +
        static_cast<double>(sizeof(CntcGridHeader) + mip_grids.size() * sizeof(CntcMipGridDesc)) +
        static_cast<double>(mlp_headers.size() * sizeof(CntcMlpHeader) + mlp_payload.size()) +
        static_cast<double>(latent_data.size());
    return (total_bytes * 8.0) / base_pixels;
}

double CntcAsset::equivalentDesktopBpp() const noexcept {
    double bpp = 0.0;
    for (const auto& t : textures) {
        bpp += static_cast<double>(formatBpp(static_cast<DesktopFormat>(t.desktop_format)));
    }
    if (header.num_mips > 1) {
        bpp *= (4.0 / 3.0);
    }
    return bpp;
}

double CntcAsset::equivalentArmBpp() const noexcept {
    double bpp = 0.0;
    for (const auto& t : textures) {
        bpp += static_cast<double>(formatBpp(static_cast<ArmFormat>(t.arm_format)));
    }
    if (header.num_mips > 1) {
        bpp *= (4.0 / 3.0);
    }
    return bpp;
}

MlpPayloadLayout computeMlpPayloadLayout(const CntcMlpHeader& mlp_header) noexcept {
    MlpPayloadLayout layout{};
    uint32_t cursor = static_cast<uint32_t>(kMaxLayers * sizeof(CntcLayerMeta));
    const uint32_t elem_size =
        (static_cast<WeightFormat>(mlp_header.weight_format) == WeightFormat::Float16) ? 2u : 1u;

    for (uint32_t l = 0; l < mlp_header.num_layers && l < kMaxLayers; ++l) {
        const uint32_t in_dim = mlp_header.layer_dims[l];
        const uint32_t out_dim = mlp_header.layer_dims[l + 1];

        cursor = alignUp(cursor, kSectionAlign);
        layout.layers[l].weights_offset = cursor;
        cursor += out_dim * in_dim * elem_size;

        cursor = alignUp(cursor, kSectionAlign);
        layout.layers[l].scales_offset = cursor;
        cursor += out_dim * sizeof(float);

        cursor = alignUp(cursor, kSectionAlign);
        layout.layers[l].biases_offset = cursor;
        cursor += out_dim * sizeof(float);
        layout.layers[l].input_act_scale = 1.0f / 127.0f;
    }
    layout.total_size = alignUp(cursor, kSectionAlign);
    return layout;
}

namespace {

// a + b <= limit without wrapping (all arithmetic in 64 bits).
constexpr uint32_t kMaxChunks = 4096;
constexpr uint64_t kMaxLzExpansion = 256;

constexpr bool rangeFits(uint64_t offset, uint64_t size, uint64_t limit) noexcept {
    return offset <= limit && size <= limit - offset;
}

// Largest finite half float. The GPU backends hold weights and biases in this format.
constexpr float kMaxHalf = 65504.0f;

// True when every value is in [-limit, limit]; NaN is not. `bytes` need not be aligned.
bool floatsWithin(const uint8_t* bytes, size_t count, float limit) noexcept {
    bool ok = true;
    for (size_t i = 0; i < count; ++i) {
        float v = 0.0f;
        std::memcpy(&v, bytes + i * sizeof(float), sizeof(float));
        ok &= std::fabs(v) <= limit;
    }
    return ok;
}

bool halvesFinite(const uint8_t* bytes, size_t count) noexcept {
    uint32_t bad = 0;
    for (size_t i = 0; i < count; ++i) {
        uint16_t h = 0;
        std::memcpy(&h, bytes + i * sizeof(uint16_t), sizeof(uint16_t));
        bad |= static_cast<uint32_t>((h & 0x7C00u) == 0x7C00u); // all exponent bits set: Inf or NaN
    }
    return bad == 0u;
}

IoResult validateBc7HintsChunk(const CntcAsset& asset, const OptionalChunk& chunk) {
    if (chunk.data.size() < sizeof(CntcBc7HintsHeader)) {
        return {false, "BCH7 chunk too small"};
    }
    CntcBc7HintsHeader hdr{};
    std::memcpy(&hdr, chunk.data.data(), sizeof(hdr));
    if (hdr.version != 1u) {
        return {false, "Unsupported BCH7 chunk version"};
    }
    const uint64_t entries_bytes = static_cast<uint64_t>(hdr.num_entries) * sizeof(CntcBc7HintEntry);
    if (!rangeFits(sizeof(hdr), entries_bytes, chunk.data.size())) {
        return {false, "BCH7 entry table exceeds chunk size"};
    }
    const uint64_t payload_offset = alignUp64(sizeof(hdr) + entries_bytes, kSectionAlign);
    if (payload_offset > chunk.data.size()) {
        return {false, "BCH7 payload offset exceeds chunk size"};
    }
    const uint64_t payload_size = chunk.data.size() - payload_offset;
    for (uint32_t i = 0; i < hdr.num_entries; ++i) {
        CntcBc7HintEntry e{};
        std::memcpy(&e, chunk.data.data() + sizeof(hdr) + static_cast<size_t>(i) * sizeof(e), sizeof(e));
        if (e.texture_index >= asset.textures.size() || e.mip_level >= asset.mip_grids.size()) {
            return {false, "BCH7 entry references a missing texture or mip"};
        }
        const uint32_t mw = std::max(1u, asset.header.width >> e.mip_level);
        const uint32_t mh = std::max(1u, asset.header.height >> e.mip_level);
        if (e.blocks_x != (mw + 3u) / 4u || e.blocks_y != (mh + 3u) / 4u) {
            return {false, "BCH7 entry block count does not match the mip size"};
        }
        if (!rangeFits(e.byte_offset, static_cast<uint64_t>(e.blocks_x) * e.blocks_y, payload_size)) {
            return {false, "BCH7 entry range exceeds the hint payload"};
        }
    }
    return {true, {}};
}

} // namespace

IoResult validateAsset(const CntcAsset& asset) {
    if (asset.header.width == 0 || asset.header.height == 0 ||
        asset.header.width > kMaxTextureDim || asset.header.height > kMaxTextureDim) {
        return {false, "Asset width and height must be in [1..65536]"};
    }
    if (asset.header.num_channels == 0 || asset.header.num_channels > kMaxChannels) {
        return {false, "num_channels out of range [1..16]"};
    }
    if (asset.textures.empty() || asset.textures.size() > kMaxTextures) {
        return {false, "textures count out of range [1..16]"};
    }
    if (asset.mip_grids.empty() || asset.mip_grids.size() > kMaxMips) {
        return {false, "mip_grids count out of range [1..16]"};
    }
    if (asset.mlp_headers.empty()) {
        return {false, "At least one MLP header is required"};
    }
    if (!asset.findMlp(asset.grid_header.mlp_id)) {
        return {false, "grid_header.mlp_id does not reference any entry in mlp_headers"};
    }
    const auto& gh = asset.grid_header;
    if (gh.latent_format > static_cast<uint8_t>(LatentFormat::Float16)) {
        return {false, "Unknown latent format"};
    }
    if ((gh.grid0_channels % 4) != 0 || (gh.grid1_channels % 4) != 0) {
        return {false, "grid0_channels and grid1_channels must be multiples of 4"};
    }
    if (gh.grid0_scale_log2 > kMaxGridScaleLog2 || gh.grid1_scale_log2 > kMaxGridScaleLog2) {
        return {false, "grid scale_log2 out of range [0..12]"};
    }
    if ((gh.flags & ~kKnownGridFlags) != 0u) {
        return {false, "Unknown latent grid flags (written by a newer version of CyNTC?)"};
    }
    const uint32_t in_dim = gh.grid0_channels + gh.grid1_channels + gh.pos_encoding_dims;
    if (in_dim == 0 || in_dim > kMaxInDim || (in_dim % 16) != 0) {
        return {false, "Total MLP input dim (G0+G1+Pos) must be a multiple of 16 in [16..48]"};
    }
    for (const auto& t : asset.textures) {
        if (t.channel_count == 0 || t.channel_count > 4 ||
            static_cast<uint32_t>(t.first_channel) + t.channel_count > asset.header.num_channels) {
            return {false, "Texture channel slice must hold 1..4 channels inside num_channels"};
        }
        if (t.color_space > static_cast<uint8_t>(ColorSpace::HDR_Log) ||
            t.desktop_format > static_cast<uint8_t>(DesktopFormat::BC7) ||
            t.arm_format > static_cast<uint8_t>(ArmFormat::ASTC_6x6)) {
            return {false, "Texture has an unknown color space or block format"};
        }
        for (uint32_t c = 0; c < t.channel_count; ++c) {
            if (!std::isfinite(t.channel_scale[c]) || !std::isfinite(t.channel_bias[c])) {
                return {false, "Texture channel scale and bias must be finite"};
            }
        }
    }
    const uint64_t latent_elem = (static_cast<LatentFormat>(gh.latent_format) == LatentFormat::Float16) ? 2u : 1u;
    for (const auto& m : asset.mip_grids) {
        if (m.g0_width == 0 || m.g0_height == 0 || m.g1_width == 0 || m.g1_height == 0 ||
            m.g0_width > kMaxTextureDim || m.g0_height > kMaxTextureDim ||
            m.g1_width > kMaxTextureDim || m.g1_height > kMaxTextureDim) {
            return {false, "Mip grid dimensions out of range [1..65536]"};
        }
        const uint64_t g0_need = static_cast<uint64_t>(m.g0_width) * m.g0_height * gh.grid0_channels * latent_elem;
        const uint64_t g1_need = static_cast<uint64_t>(m.g1_width) * m.g1_height * gh.grid1_channels * latent_elem;
        if (g0_need > m.g0_byte_size || g1_need > m.g1_byte_size) {
            return {false, "Mip grid byte size is smaller than width x height x channels"};
        }
        if (!rangeFits(m.g0_byte_offset, m.g0_byte_size, asset.latent_data.size()) ||
            !rangeFits(m.g1_byte_offset, m.g1_byte_size, asset.latent_data.size())) {
            return {false, "Mip grid byte range exceeds latent_data size"};
        }
        if ((m.g0_byte_offset % 4u) != 0 || (m.g1_byte_offset % 4u) != 0) {
            return {false, "Mip grid byte offset must be a multiple of 4 (the shaders read 32-bit words)"};
        }
        if (latent_elem == 2u &&
            (!halvesFinite(asset.latent_data.data() + m.g0_byte_offset, static_cast<size_t>(g0_need / 2u)) ||
             !halvesFinite(asset.latent_data.data() + m.g1_byte_offset, static_cast<size_t>(g1_need / 2u)))) {
            return {false, "FP16 latents must be finite"};
        }
    }
    for (const auto& mlp : asset.mlp_headers) {
        if (mlp.num_layers == 0 || mlp.num_layers > kMaxLayers) {
            return {false, "MLP num_layers out of range [1..4]"};
        }
        if (mlp.weight_format > static_cast<uint8_t>(WeightFormat::Float16) ||
            mlp.activation > static_cast<uint8_t>(ActivationType::LeakyReLU)) {
            return {false, "MLP has an unknown weight format or activation"};
        }
        if (mlp.layer_dims[0] != in_dim) {
            return {false, "MLP input layer dim mismatch with grid + pos dims"};
        }
        if (mlp.layer_dims[mlp.num_layers] != kMaxOutDim) {
            return {false, "MLP output layer dim must be padded to 16"};
        }
        for (uint32_t l = 1; l < mlp.num_layers; ++l) {
            if (mlp.layer_dims[l] == 0 || mlp.layer_dims[l] > kMaxHiddenDim) {
                return {false, "MLP hidden layer dim out of range [1..64]"};
            }
        }
        if (!rangeFits(mlp.data_offset, mlp.data_size, asset.mlp_payload.size())) {
            return {false, "MLP payload range exceeds mlp_payload buffer"};
        }
        if ((mlp.data_offset % 4u) != 0 || mlp.data_size < kMaxLayers * sizeof(CntcLayerMeta)) {
            return {false, "MLP data block is misaligned or too small for its layer table"};
        }
        CntcLayerMeta metas[kMaxLayers]{};
        std::memcpy(metas, asset.mlp_payload.data() + mlp.data_offset, sizeof(metas));
        const uint64_t w_elem = (static_cast<WeightFormat>(mlp.weight_format) == WeightFormat::Float16) ? 2u : 1u;
        for (uint32_t l = 0; l < mlp.num_layers; ++l) {
            const uint64_t in_d = mlp.layer_dims[l];
            const uint64_t out_d = mlp.layer_dims[l + 1];
            const auto& meta = metas[l];
            if (!rangeFits(meta.weights_offset, in_d * out_d * w_elem, mlp.data_size) ||
                !rangeFits(meta.scales_offset, out_d * sizeof(float), mlp.data_size) ||
                !rangeFits(meta.biases_offset, out_d * sizeof(float), mlp.data_size)) {
                return {false, "MLP layer weights/scales/biases exceed the MLP data block"};
            }
            if ((meta.weights_offset % w_elem) != 0 || (meta.scales_offset % 4u) != 0 ||
                (meta.biases_offset % 4u) != 0) {
                return {false, "MLP layer data is misaligned"};
            }
            // An INT8 weight is at most 128 x its row scale.
            const uint8_t* block = asset.mlp_payload.data() + mlp.data_offset;
            if (!floatsWithin(block + meta.scales_offset, static_cast<size_t>(out_d), kMaxHalf / 128.0f) ||
                !floatsWithin(block + meta.biases_offset, static_cast<size_t>(out_d), kMaxHalf) ||
                (w_elem == 2u && !halvesFinite(block + meta.weights_offset, static_cast<size_t>(in_d * out_d)))) {
                return {false, "MLP weights, scales and biases must be finite and fit in half floats"};
            }
        }
    }
    for (const auto& c : asset.extra_chunks) {
        if (c.fourcc == kChunkBch7) {
            if (auto res = validateBc7HintsChunk(asset, c); !res) {
                return res;
            }
        }
    }
    return {true, {}};
}

namespace {

void appendAligned(std::vector<uint8_t>& dst, const void* src, size_t size) {
    const size_t pad_target = static_cast<size_t>(alignUp64(dst.size(), kSectionAlign));
    if (pad_target > dst.size()) {
        dst.resize(pad_target, 0);
    }
    const size_t old_size = dst.size();
    dst.resize(old_size + size);
    if (size > 0) {
        std::memcpy(dst.data() + old_size, src, size);
    }
}

// =============================================================================
// Clean-room MIT fast bytewise LZ77 block codec (LZ4-style token format)
// Token byte: high nibble = literal length (0..14, 15 = extended),
//             low  nibble = match length - 4 (0..14, 15 = extended)
// Followed by: [lit_ext...] [literals...] [uint16_le match_offset (1..65535)] [match_ext...]
// =============================================================================
void writeExtLen(std::vector<uint8_t>& out, size_t extra) {
    while (extra >= 255u) {
        out.push_back(255u);
        extra -= 255u;
    }
    out.push_back(static_cast<uint8_t>(extra));
}

bool compressChunkLzMit(const uint8_t* src, size_t src_size, std::vector<uint8_t>& out) {
    out.clear();
    if (src_size < 32u) return false;
    out.reserve(src_size);

    constexpr uint32_t kHashBits = 14u;
    constexpr uint32_t kHashSize = 1u << kHashBits;
    std::vector<uint32_t> hash_table(kHashSize, UINT32_MAX);

    auto hash4 = [&](size_t pos) -> uint32_t {
        uint32_t v = 0;
        std::memcpy(&v, src + pos, 4u);
        return (v * 2654435761u) >> (32u - kHashBits);
    };

    size_t anchor = 0;
    size_t ip = 0;
    const size_t match_limit = (src_size > 12u) ? (src_size - 12u) : 0u;

    while (ip < match_limit) {
        const uint32_t h = hash4(ip);
        const uint32_t ref_u32 = hash_table[h];
        hash_table[h] = static_cast<uint32_t>(ip);

        if (ref_u32 != UINT32_MAX) {
            const size_t ref = static_cast<size_t>(ref_u32);
            const size_t dist = ip - ref;
            if (dist >= 1u && dist <= 65535u && std::memcmp(src + ref, src + ip, 4u) == 0) {
                size_t mlen = 4u;
                while (ip + mlen < src_size && src[ref + mlen] == src[ip + mlen]) {
                    ++mlen;
                }

                const size_t lit_len = ip - anchor;
                const size_t m_code = mlen - 4u;
                const uint8_t tok = static_cast<uint8_t>(
                    (std::min<size_t>(lit_len, 15u) << 4u) | std::min<size_t>(m_code, 15u));
                out.push_back(tok);
                if (lit_len >= 15u) writeExtLen(out, lit_len - 15u);
                if (lit_len > 0u) out.insert(out.end(), src + anchor, src + ip);

                out.push_back(static_cast<uint8_t>(dist & 0xFFu));
                out.push_back(static_cast<uint8_t>((dist >> 8u) & 0xFFu));
                if (m_code >= 15u) writeExtLen(out, m_code - 15u);

                ip += mlen;
                anchor = ip;
                if (out.size() >= src_size) {
                    return false;
                }
                continue;
            }
        }
        ++ip;
    }

    // Trailing literals (no match following)
    const size_t rem = src_size - anchor;
    const uint8_t tok = static_cast<uint8_t>(std::min<size_t>(rem, 15u) << 4u);
    out.push_back(tok);
    if (rem >= 15u) writeExtLen(out, rem - 15u);
    if (rem > 0u) out.insert(out.end(), src + anchor, src + src_size);

    return out.size() < src_size;
}

bool decompressChunkLzMit(
    const uint8_t* src,
    size_t src_size,
    size_t expected_uncompressed,
    std::vector<uint8_t>& dst) {
    dst.clear();
    dst.reserve(expected_uncompressed);

    size_t ip = 0;
    while (ip < src_size) {
        const uint8_t tok = src[ip++];
        size_t lit_len = tok >> 4u;
        if (lit_len == 15u) {
            uint8_t b = 0;
            do {
                if (ip >= src_size) return false;
                b = src[ip++];
                lit_len += b;
            } while (b == 255u);
        }
        if (ip + lit_len > src_size || dst.size() + lit_len > expected_uncompressed) {
            return false;
        }
        if (lit_len > 0u) {
            dst.insert(dst.end(), src + ip, src + ip + lit_len);
            ip += lit_len;
        }
        if (ip == src_size) {
            break;
        }
        if (ip + 2u > src_size) {
            return false;
        }
        const size_t dist = static_cast<size_t>(src[ip]) | (static_cast<size_t>(src[ip + 1u]) << 8u);
        ip += 2u;
        if (dist == 0u || dist > dst.size()) {
            return false;
        }

        size_t mlen = (tok & 0x0Fu) + 4u;
        if ((tok & 0x0Fu) == 15u) {
            uint8_t b = 0;
            do {
                if (ip >= src_size) return false;
                b = src[ip++];
                mlen += b;
            } while (b == 255u);
        }
        if (dst.size() + mlen > expected_uncompressed) {
            return false;
        }
        const size_t copy_start = dst.size() - dist;
        for (size_t i = 0; i < mlen; ++i) {
            dst.push_back(dst[copy_start + i]);
        }
    }
    return dst.size() == expected_uncompressed;
}

} // namespace

IoResult serializeAsset(const CntcAsset& asset, std::vector<uint8_t>& out_bytes) {
    if (auto res = validateAsset(asset); !res) {
        return res;
    }

    // Build chunk buffers
    struct RawChunk {
        uint32_t fourcc;
        uint32_t flags;
        std::vector<uint8_t> data;
    };
    std::vector<RawChunk> chunks;
    chunks.reserve(4 + asset.extra_chunks.size());

    // 1. META
    {
        RawChunk c{kChunkMeta, 0, {}};
        c.data.resize(asset.textures.size() * sizeof(CntcTextureDesc));
        std::memcpy(c.data.data(), asset.textures.data(), c.data.size());
        chunks.push_back(std::move(c));
    }

    // 2. GRID
    {
        RawChunk c{kChunkGrid, 0, {}};
        CntcGridHeader gh = asset.grid_header;
        gh.num_mips = static_cast<uint16_t>(asset.mip_grids.size());
        c.data.resize(sizeof(CntcGridHeader) + asset.mip_grids.size() * sizeof(CntcMipGridDesc));
        std::memcpy(c.data.data(), &gh, sizeof(CntcGridHeader));
        std::memcpy(c.data.data() + sizeof(CntcGridHeader),
                    asset.mip_grids.data(),
                    asset.mip_grids.size() * sizeof(CntcMipGridDesc));
        chunks.push_back(std::move(c));
    }

    // 3. MLPT: [uint32 count, uint32 pad[3]] [CntcMlpHeader[count]] [aligned mlp_payload]
    {
        RawChunk c{kChunkMlpt, 0, {}};
        const uint32_t count_hdr[4] = {static_cast<uint32_t>(asset.mlp_headers.size()), 0, 0, 0};
        appendAligned(c.data, count_hdr, sizeof(count_hdr));
        appendAligned(c.data, asset.mlp_headers.data(), asset.mlp_headers.size() * sizeof(CntcMlpHeader));
        appendAligned(c.data, asset.mlp_payload.data(), asset.mlp_payload.size());
        chunks.push_back(std::move(c));
    }

    // 4. LATN
    {
        RawChunk c{kChunkLatn, 0, asset.latent_data};
        chunks.push_back(std::move(c));
    }

    // 5. Optional chunks (BCH7, ASTH, ...)
    for (const auto& ec : asset.extra_chunks) {
        chunks.push_back({ec.fourcc, ec.flags, ec.data});
    }

    CntcFileHeader hdr = asset.header;
    std::memcpy(hdr.magic, kFileMagic.data(), sizeof(hdr.magic));
    // An asset read from a file of format 1 keeps its reading rules, and older readers still understand it.
    hdr.version = (asset.grid_header.flags != kGridFlagNone) ? kFormatVersion : kFormatVersion1;
    hdr.num_textures = static_cast<uint16_t>(asset.textures.size());
    hdr.num_mips = static_cast<uint16_t>(asset.mip_grids.size());
    hdr.num_mlps = static_cast<uint16_t>(asset.mlp_headers.size());
    hdr.num_chunks = static_cast<uint32_t>(chunks.size());
    if (hdr.num_mips > 1) {
        hdr.flags |= kFileFlagHasMipmaps;
    }
    if (hdr.num_mlps > 1) {
        hdr.flags |= kFileFlagSharedMlpBank;
    }
    hdr.chunk_table_offset = sizeof(CntcFileHeader);
    hdr.header_crc32 = 0;

    const bool try_compress = (hdr.flags & kFileFlagCompressedChunks) != 0u;
    std::vector<CntcChunkEntry> table(chunks.size());
    std::vector<std::vector<uint8_t>> stored_payloads(chunks.size());
    uint64_t cursor = alignUp64(hdr.chunk_table_offset + table.size() * sizeof(CntcChunkEntry), kSectionAlign);
    for (size_t i = 0; i < chunks.size(); ++i) {
        cursor = alignUp64(cursor, kSectionAlign);
        table[i].fourcc = chunks[i].fourcc;
        table[i].flags = chunks[i].flags & ~kChunkFlagCompressed;
        table[i].offset = cursor;
        table[i].uncompressed_size = chunks[i].data.size();

        std::vector<uint8_t> comp;
        if (try_compress && compressChunkLzMit(chunks[i].data.data(), chunks[i].data.size(), comp)) {
            table[i].flags |= kChunkFlagCompressed;
            table[i].compressed_size = comp.size();
            stored_payloads[i] = std::move(comp);
        } else {
            table[i].compressed_size = chunks[i].data.size();
            stored_payloads[i] = std::move(chunks[i].data);
        }
        cursor += table[i].compressed_size;
    }
    hdr.total_file_size = alignUp64(cursor, kSectionAlign);

    // Payload first (its CRC32 goes into the header), then header CRC32 over header + chunk table.
    out_bytes.assign(static_cast<size_t>(hdr.total_file_size), 0);
    for (size_t i = 0; i < chunks.size(); ++i) {
        if (!stored_payloads[i].empty()) {
            std::memcpy(out_bytes.data() + table[i].offset, stored_payloads[i].data(), stored_payloads[i].size());
        }
    }
    const size_t payload_begin = static_cast<size_t>(hdr.chunk_table_offset + table.size() * sizeof(CntcChunkEntry));
    hdr.flags |= kFileFlagPayloadCrc32;
    hdr.payload_crc32 = computeCrc32(out_bytes.data() + payload_begin, out_bytes.size() - payload_begin, 0);

    uint32_t crc = computeCrc32(&hdr, sizeof(hdr), 0);
    crc = computeCrc32(table.data(), table.size() * sizeof(CntcChunkEntry), crc);
    hdr.header_crc32 = crc;

    std::memcpy(out_bytes.data(), &hdr, sizeof(hdr));
    std::memcpy(out_bytes.data() + hdr.chunk_table_offset, table.data(), table.size() * sizeof(CntcChunkEntry));
    return {true, {}};
}

namespace {

IoResult deserializeAssetImpl(const uint8_t* data, size_t size, CntcAsset& out_asset) {
    if (!data || size < sizeof(CntcFileHeader)) {
        return {false, "Buffer too small for CntcFileHeader"};
    }

    CntcFileHeader hdr{};
    std::memcpy(&hdr, data, sizeof(hdr));
    if (std::memcmp(hdr.magic, kFileMagic.data(), sizeof(hdr.magic)) != 0) {
        return {false, "Invalid CNTC magic header"};
    }
    const uint32_t version_major = hdr.version >> 16;
    if (version_major == 0u || version_major > kFormatVersionMajor) {
        return {false, "Unsupported CNTC major version"};
    }
    if (hdr.total_file_size > size) {
        return {false, "Truncated CNTC buffer (total_file_size > buffer size)"};
    }

    if (hdr.num_chunks > kMaxChunks) {
        return {false, "Too many chunks in CNTC file"};
    }
    const uint64_t table_bytes = static_cast<uint64_t>(hdr.num_chunks) * sizeof(CntcChunkEntry);
    if (!rangeFits(hdr.chunk_table_offset, table_bytes, size)) {
        return {false, "Chunk table exceeds buffer size"};
    }

    std::vector<CntcChunkEntry> table(hdr.num_chunks);
    std::memcpy(table.data(), data + hdr.chunk_table_offset, static_cast<size_t>(table_bytes));

    // Verify CRC32
    CntcFileHeader hdr_zero_crc = hdr;
    hdr_zero_crc.header_crc32 = 0;
    uint32_t expected_crc = computeCrc32(&hdr_zero_crc, sizeof(hdr_zero_crc), 0);
    expected_crc = computeCrc32(table.data(), static_cast<size_t>(table_bytes), expected_crc);
    if (expected_crc != hdr.header_crc32) {
        return {false, "CNTC header CRC32 mismatch"};
    }
    if ((hdr.flags & kFileFlagPayloadCrc32) != 0u) {
        // Files written before format 1.1 carry no payload CRC and are still accepted.
        const uint64_t payload_begin = hdr.chunk_table_offset + table_bytes;
        if (payload_begin > hdr.total_file_size) {
            return {false, "CNTC payload range is invalid"};
        }
        const uint32_t payload_crc = computeCrc32(data + payload_begin,
                                                  static_cast<size_t>(hdr.total_file_size - payload_begin), 0);
        if (payload_crc != hdr.payload_crc32) {
            return {false, "CNTC payload CRC32 mismatch (latents, weights or optional chunks are corrupted)"};
        }
    }

    CntcAsset asset{};
    asset.header = hdr;

    bool has_meta = false, has_grid = false, has_mlpt = false, has_latn = false;
    std::vector<uint8_t> decomp_buf;
    for (const auto& entry : table) {
        if (!rangeFits(entry.offset, entry.compressed_size, size)) {
            return {false, "Chunk data out of bounds"};
        }
        const uint8_t* cptr = data + entry.offset;
        size_t csize = static_cast<size_t>(entry.compressed_size);

        if ((entry.flags & kChunkFlagCompressed) != 0u) {
            // The LZ77 format expands at most ~255x per input byte: anything larger is forged.
            if (entry.uncompressed_size > entry.compressed_size * kMaxLzExpansion + 64u) {
                return {false, "Compressed chunk declares an impossible uncompressed size"};
            }
            if (!decompressChunkLzMit(cptr, csize, static_cast<size_t>(entry.uncompressed_size), decomp_buf)) {
                return {false, "Failed to decompress CNTC LZ77 chunk"};
            }
            cptr = decomp_buf.data();
            csize = decomp_buf.size();
        }

        if (entry.fourcc == kChunkMeta) {
            if (csize != static_cast<size_t>(hdr.num_textures) * sizeof(CntcTextureDesc)) {
                return {false, "META chunk size mismatch"};
            }
            asset.textures.resize(hdr.num_textures);
            std::memcpy(asset.textures.data(), cptr, csize);
            has_meta = true;
        } else if (entry.fourcc == kChunkGrid) {
            if (csize < sizeof(CntcGridHeader)) {
                return {false, "GRID chunk too small"};
            }
            std::memcpy(&asset.grid_header, cptr, sizeof(CntcGridHeader));
            if (version_major < 2u) {
                asset.grid_header.flags = kGridFlagNone; // a reserved field in format 1, never read
            }
            const size_t mips_bytes = static_cast<size_t>(asset.grid_header.num_mips) * sizeof(CntcMipGridDesc);
            if (csize < sizeof(CntcGridHeader) + mips_bytes) {
                return {false, "GRID chunk mip table truncated"};
            }
            if (asset.grid_header.num_mips != hdr.num_mips) {
                return {false, "The file header and the GRID chunk disagree on the number of mips"};
            }
            asset.mip_grids.resize(asset.grid_header.num_mips);
            std::memcpy(asset.mip_grids.data(), cptr + sizeof(CntcGridHeader), mips_bytes);
            has_grid = true;
        } else if (entry.fourcc == kChunkMlpt) {
            if (csize < 16) {
                return {false, "MLPT chunk too small"};
            }
            uint32_t count = 0;
            std::memcpy(&count, cptr, sizeof(uint32_t));
            if (count != hdr.num_mlps) {
                return {false, "The file header and the MLPT chunk disagree on the number of MLPs"};
            }
            const size_t headers_offset = 16;
            const size_t headers_size = static_cast<size_t>(count) * sizeof(CntcMlpHeader);
            const size_t payload_offset = static_cast<size_t>(alignUp64(headers_offset + headers_size, kSectionAlign));
            if (payload_offset > csize) {
                return {false, "MLPT chunk headers truncated"};
            }
            asset.mlp_headers.resize(count);
            std::memcpy(asset.mlp_headers.data(), cptr + headers_offset, headers_size);
            asset.mlp_payload.assign(cptr + payload_offset, cptr + csize);
            has_mlpt = true;
        } else if (entry.fourcc == kChunkLatn) {
            asset.latent_data.assign(cptr, cptr + csize);
            has_latn = true;
        } else {
            OptionalChunk oc{};
            oc.fourcc = entry.fourcc;
            oc.flags = entry.flags;
            oc.data.assign(cptr, cptr + csize);
            asset.extra_chunks.push_back(std::move(oc));
        }
    }

    if (!has_meta || !has_grid || !has_mlpt || !has_latn) {
        return {false, "Missing one or more required CNTC chunks (META, GRID, MLPT, LATN)"};
    }

    if (auto res = validateAsset(asset); !res) {
        return res;
    }

    out_asset = std::move(asset);
    return {true, {}};
}

} // namespace

IoResult deserializeAsset(const uint8_t* data, size_t size, CntcAsset& out_asset) {
    try {
        return deserializeAssetImpl(data, size, out_asset);
    } catch (const std::bad_alloc&) {
        return {false, "Out of memory while reading CNTC data"};
    }
}

std::string pathToUtf8(const std::filesystem::path& path) {
    const auto u8 = path.u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

std::filesystem::path pathFromUtf8(std::string_view utf8) {
    return std::filesystem::path(std::u8string(utf8.begin(), utf8.end()));
}

IoResult readFileBytes(const std::filesystem::path& path, std::vector<uint8_t>& out_bytes) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        return {false, "Failed to open file: " + pathToUtf8(path)};
    }
    const auto sz = ifs.tellg();
    if (sz < 0) {
        return {false, "Failed to read the size of: " + pathToUtf8(path)};
    }
    try {
        out_bytes.resize(static_cast<size_t>(sz));
    } catch (const std::bad_alloc&) {
        return {false, "Out of memory while reading: " + pathToUtf8(path)};
    }
    ifs.seekg(0, std::ios::beg);
    if (sz > 0) {
        ifs.read(reinterpret_cast<char*>(out_bytes.data()), sz);
    }
    if (!ifs.good() && !(sz == 0 && ifs.eof())) {
        return {false, "Failed reading file: " + pathToUtf8(path)};
    }
    return {true, {}};
}

IoResult writeFileBytes(const std::filesystem::path& path, const void* data, size_t size) {
    const auto status = cynnl::writeFileAtomically(path, {static_cast<const uint8_t*>(data), size});
    if (!status.ok()) {
        return {false, "Failed to write " + pathToUtf8(path) + ": " + status.message};
    }
    return {true, {}};
}

IoResult saveAssetToFile(const CntcAsset& asset, const std::filesystem::path& path) {
    std::vector<uint8_t> bytes;
    if (auto res = serializeAsset(asset, bytes); !res) {
        return res;
    }
    return writeFileBytes(path, bytes.data(), bytes.size());
}

IoResult loadAssetFromFile(const std::filesystem::path& path, CntcAsset& out_asset) {
    std::vector<uint8_t> bytes;
    if (auto res = readFileBytes(path, bytes); !res) {
        return res;
    }
    if (bytes.empty()) {
        return {false, "Empty CNTC file: " + pathToUtf8(path)};
    }
    return deserializeAsset(bytes.data(), bytes.size(), out_asset);
}

} // namespace cyntc
