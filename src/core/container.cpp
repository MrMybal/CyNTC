#include <cyntc/core/container.hpp>

#include <algorithm>
#include <cstring>
#include <fstream>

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

IoResult validateAsset(const CntcAsset& asset) {
    if (asset.header.width == 0 || asset.header.height == 0) {
        return {false, "Asset width and height must be non-zero"};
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
    if ((asset.grid_header.grid0_channels % 4) != 0 || (asset.grid_header.grid1_channels % 4) != 0) {
        return {false, "grid0_channels and grid1_channels must be multiples of 4"};
    }
    const uint32_t in_dim = asset.grid_header.grid0_channels +
                            asset.grid_header.grid1_channels +
                            asset.grid_header.pos_encoding_dims;
    if (in_dim == 0 || in_dim > kMaxInDim || (in_dim % 16) != 0) {
        return {false, "Total MLP input dim (G0+G1+Pos) must be a multiple of 16 in [16..48]"};
    }
    for (const auto& t : asset.textures) {
        if (t.channel_count == 0 ||
            static_cast<uint32_t>(t.first_channel) + t.channel_count > asset.header.num_channels) {
            return {false, "Texture channel slice exceeds num_channels"};
        }
    }
    for (const auto& m : asset.mip_grids) {
        if (static_cast<size_t>(m.g0_byte_offset) + m.g0_byte_size > asset.latent_data.size() ||
            static_cast<size_t>(m.g1_byte_offset) + m.g1_byte_size > asset.latent_data.size()) {
            return {false, "Mip grid byte range exceeds latent_data size"};
        }
    }
    for (const auto& mlp : asset.mlp_headers) {
        if (mlp.num_layers == 0 || mlp.num_layers > kMaxLayers) {
            return {false, "MLP num_layers out of range [1..4]"};
        }
        if (mlp.layer_dims[0] != in_dim) {
            return {false, "MLP input layer dim mismatch with grid + pos dims"};
        }
        if (mlp.layer_dims[mlp.num_layers] != kMaxOutDim) {
            return {false, "MLP output layer dim must be padded to 16"};
        }
        if (static_cast<size_t>(mlp.data_offset) + mlp.data_size > asset.mlp_payload.size()) {
            return {false, "MLP payload range exceeds mlp_payload buffer"};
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
    hdr.version = kFormatVersion;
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

    // Compute CRC32 over header (with crc=0) + chunk table
    uint32_t crc = computeCrc32(&hdr, sizeof(hdr), 0);
    crc = computeCrc32(table.data(), table.size() * sizeof(CntcChunkEntry), crc);
    hdr.header_crc32 = crc;

    out_bytes.assign(static_cast<size_t>(hdr.total_file_size), 0);
    std::memcpy(out_bytes.data(), &hdr, sizeof(hdr));
    std::memcpy(out_bytes.data() + hdr.chunk_table_offset, table.data(), table.size() * sizeof(CntcChunkEntry));
    for (size_t i = 0; i < chunks.size(); ++i) {
        if (!stored_payloads[i].empty()) {
            std::memcpy(out_bytes.data() + table[i].offset, stored_payloads[i].data(), stored_payloads[i].size());
        }
    }
    return {true, {}};
}

IoResult deserializeAsset(const uint8_t* data, size_t size, CntcAsset& out_asset) {
    if (!data || size < sizeof(CntcFileHeader)) {
        return {false, "Buffer too small for CntcFileHeader"};
    }

    CntcFileHeader hdr{};
    std::memcpy(&hdr, data, sizeof(hdr));
    if (std::memcmp(hdr.magic, kFileMagic.data(), sizeof(hdr.magic)) != 0) {
        return {false, "Invalid CNTC magic header"};
    }
    if ((hdr.version >> 16) != kFormatVersionMajor) {
        return {false, "Unsupported CNTC major version"};
    }
    if (hdr.total_file_size > size) {
        return {false, "Truncated CNTC buffer (total_file_size > buffer size)"};
    }

    const uint64_t table_bytes = static_cast<uint64_t>(hdr.num_chunks) * sizeof(CntcChunkEntry);
    if (hdr.chunk_table_offset + table_bytes > size) {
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

    CntcAsset asset{};
    asset.header = hdr;

    bool has_meta = false, has_grid = false, has_mlpt = false, has_latn = false;
    std::vector<uint8_t> decomp_buf;
    for (const auto& entry : table) {
        if (entry.offset + entry.compressed_size > size) {
            return {false, "Chunk data out of bounds"};
        }
        const uint8_t* cptr = data + entry.offset;
        size_t csize = static_cast<size_t>(entry.compressed_size);

        if ((entry.flags & kChunkFlagCompressed) != 0u) {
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
            const size_t mips_bytes = static_cast<size_t>(asset.grid_header.num_mips) * sizeof(CntcMipGridDesc);
            if (csize < sizeof(CntcGridHeader) + mips_bytes) {
                return {false, "GRID chunk mip table truncated"};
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

IoResult saveAssetToFile(const CntcAsset& asset, const std::filesystem::path& path) {
    std::vector<uint8_t> bytes;
    if (auto res = serializeAsset(asset, bytes); !res) {
        return res;
    }
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        return {false, "Failed to open output file for writing: " + path.string()};
    }
    ofs.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!ofs.good()) {
        return {false, "Failed writing bytes to: " + path.string()};
    }
    return {true, {}};
}

IoResult loadAssetFromFile(const std::filesystem::path& path, CntcAsset& out_asset) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        return {false, "Failed to open CNTC file: " + path.string()};
    }
    const auto sz = ifs.tellg();
    if (sz <= 0) {
        return {false, "Empty CNTC file: " + path.string()};
    }
    std::vector<uint8_t> bytes(static_cast<size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    ifs.read(reinterpret_cast<char*>(bytes.data()), sz);
    if (!ifs.good()) {
        return {false, "Failed reading CNTC file: " + path.string()};
    }
    return deserializeAsset(bytes.data(), bytes.size(), out_asset);
}

} // namespace cyntc
