#pragma once

#include <cyntc/core/container.hpp>

#include <cstdint>
#include <vector>

namespace cyntc {

struct alignas(4) CntcBc7HintsHeader {
    uint32_t version = 1;
    uint32_t num_entries = 0;
    uint32_t reserved[2]{};
};
static_assert(sizeof(CntcBc7HintsHeader) == 16);

struct alignas(4) CntcBc7HintEntry {
    uint16_t texture_index = 0;
    uint16_t mip_level = 0;
    uint32_t blocks_x = 0;
    uint32_t blocks_y = 0;
    uint32_t byte_offset = 0; // Offset inside the BCH7 hint payload array (after header + entries table)
};
static_assert(sizeof(CntcBc7HintEntry) == 16);

struct Bc7HintsTable {
    std::vector<CntcBc7HintEntry> entries;
    std::vector<uint8_t> payload; // Compact 1 byte / 4x4 block (bit 7: Mode 1 vs 6, bits [5:0]: partition)

    const CntcBc7HintEntry* find(uint16_t texture_index, uint16_t mip_level) const noexcept;
};

// Serialize/deserialize BCH7 optional chunk into/from a CntcAsset
void attachBc7HintsChunk(CntcAsset& asset, const Bc7HintsTable& table);
bool extractBc7HintsChunk(const CntcAsset& asset, Bc7HintsTable& out_table);

// Pure C++20 CPU multithreaded BC7 hint computation for one image slice
std::vector<uint8_t> computeBc7HintsCpu(
    const float* pixels,
    uint32_t width,
    uint32_t height,
    uint32_t src_channels,
    uint32_t first_channel,
    uint32_t channel_count);

} // namespace cyntc
