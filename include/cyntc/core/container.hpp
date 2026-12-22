#pragma once

#include <cyntc/core/format.hpp>

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace cyntc {

struct OptionalChunk {
    uint32_t fourcc = 0;
    uint32_t flags = 0;
    std::vector<uint8_t> data;
};

struct CntcAsset {
    CntcFileHeader header{};
    std::vector<CntcTextureDesc> textures;
    CntcGridHeader grid_header{};
    std::vector<CntcMipGridDesc> mip_grids;
    std::vector<CntcMlpHeader> mlp_headers;
    std::vector<uint8_t> mlp_payload;   // Concatenated 16-byte aligned payloads for all MLPs
    std::vector<uint8_t> latent_data;   // Concatenated 16-byte aligned latent grids G0 & G1
    std::vector<OptionalChunk> extra_chunks;

    const CntcMlpHeader* findMlp(uint32_t mlp_id) const noexcept;
    double effectiveBpp() const noexcept;
    double equivalentDesktopBpp() const noexcept;
    double equivalentArmBpp() const noexcept;
};

struct IoResult {
    bool ok = false;
    std::string error;

    explicit operator bool() const noexcept { return ok; }
};

// Serialize / deserialize .cntc containers (memory and disk)
IoResult validateAsset(const CntcAsset& asset);

// UTF-8 form of a path for messages (std::filesystem::path::string() throws or garbles on Windows
// for characters outside the active code page).
std::string pathToUtf8(const std::filesystem::path& path);
std::filesystem::path pathFromUtf8(std::string_view utf8);

// Reads/writes a whole file through std::filesystem::path (wide paths on Windows).
// A save is all or nothing: the bytes go to a temporary file beside `path`, which then takes its name.
// On failure the previous file is untouched. On Windows a file held open by another program cannot be
// replaced: the call tries for about half a second, then fails.
IoResult readFileBytes(const std::filesystem::path& path, std::vector<uint8_t>& out_bytes);
IoResult writeFileBytes(const std::filesystem::path& path, const void* data, size_t size);
IoResult serializeAsset(const CntcAsset& asset, std::vector<uint8_t>& out_bytes);
IoResult deserializeAsset(const uint8_t* data, size_t size, CntcAsset& out_asset);

IoResult saveAssetToFile(const CntcAsset& asset, const std::filesystem::path& path);
IoResult loadAssetFromFile(const std::filesystem::path& path, CntcAsset& out_asset);

// Helper to compute exact MLP payload layout and size for a given header
struct MlpPayloadLayout {
    std::array<CntcLayerMeta, kMaxLayers> layers{};
    uint32_t total_size = 0;
};
MlpPayloadLayout computeMlpPayloadLayout(const CntcMlpHeader& mlp_header) noexcept;

} // namespace cyntc
