#include <cyntc/runtime/shader_source.hpp>

#include <cyntc/core/container.hpp>

#include <array>
#include <cstring>
#include <system_error>
#include <vector>

#ifndef CYNTC_EMBEDDED_SPIRV
#define CYNTC_EMBEDDED_SPIRV 0
#endif

#if CYNTC_EMBEDDED_SPIRV
#include "cyntc_runtime_builtin_spirv.hpp"
#endif

namespace cyntc::runtime {

namespace {

constexpr cynnl::vk::SpirvProgramInfo kPrograms[] = {
#define CYNTC_PROGRAM(name, source, entry, profile, caps, defines) {#name, source, entry, profile, caps, defines},
#include "programs.inc"
#undef CYNTC_PROGRAM
};
constexpr size_t kProgramCount = sizeof(kPrograms) / sizeof(kPrograms[0]);

#if CYNTC_EMBEDDED_SPIRV
static_assert(sizeof(detail::kBuiltinSpirv) / sizeof(detail::kBuiltinSpirv[0]) == kProgramCount,
              "the embedded table and programs.inc list the same programs");
#endif

} // namespace

std::span<const cynnl::vk::SpirvProgramInfo> spirvPrograms() noexcept {
    return {kPrograms, kProgramCount};
}

const cynnl::vk::SpirvProgramInfo* findSpirvProgram(std::string_view name) noexcept {
    for (const auto& p : kPrograms) {
        if (name == p.name) return &p;
    }
    return nullptr;
}

bool hasEmbeddedSpirv() noexcept {
    return CYNTC_EMBEDDED_SPIRV != 0;
}

std::span<const uint32_t> embeddedSpirv([[maybe_unused]] std::string_view name) noexcept {
#if CYNTC_EMBEDDED_SPIRV
    for (const auto& b : detail::kBuiltinSpirv) {
        if (name == b.name) return b.words;
    }
#endif
    return {};
}

cynnl::Status ShaderLibrary::add(std::string_view name, std::span<const uint32_t> words) {
    const cynnl::vk::SpirvProgramInfo* info = findSpirvProgram(name);
    if (!info) {
        return cynnl::Status::error(cynnl::StatusCode::InvalidArgument,
                                    "ShaderLibrary::add: '" + std::string(name) + "' is not a CyNTC runtime program");
    }
    if (cynnl::Status st = cynnl::vk::validateSpirv(words, name); !st.ok()) {
        return st;
    }
    cynnl::Vector<uint32_t> copy(words.begin(), words.end());
    for (auto& e : entries_) {
        if (e.name == info->name) {
            e.words = std::move(copy);
            return cynnl::Status::success();
        }
    }
    entries_.push_back({info->name, std::move(copy)});
    return cynnl::Status::success();
}

cynnl::Status ShaderLibrary::addBytes(std::string_view name, std::span<const std::byte> bytes) {
    if (bytes.empty() || bytes.size() % sizeof(uint32_t) != 0u) {
        return cynnl::Status::error(cynnl::StatusCode::InvalidFormat,
                                    std::string(name) + ": SPIR-V size is not a positive multiple of 4 bytes");
    }
    std::vector<uint32_t> words(bytes.size() / sizeof(uint32_t));
    std::memcpy(words.data(), bytes.data(), bytes.size());
    return add(name, words);
}

cynnl::Result<uint32_t> ShaderLibrary::loadDirectory(const std::filesystem::path& directory, bool requireAll) {
    std::array<std::vector<uint32_t>, kProgramCount> loaded;
    uint32_t count = 0;
    for (size_t i = 0; i < kProgramCount; ++i) {
        const std::filesystem::path file = directory / (std::string(kPrograms[i].name) + ".spv");
        std::error_code ec;
        if (!std::filesystem::is_regular_file(file, ec)) {
            if (requireAll) {
                return cynnl::Status::error(cynnl::StatusCode::IoError,
                                            "ShaderLibrary::loadDirectory: missing " + pathToUtf8(file));
            }
            continue;
        }
        std::vector<uint8_t> bytes;
        if (IoResult r = readFileBytes(file, bytes); !r) {
            return cynnl::Status::error(cynnl::StatusCode::IoError, "ShaderLibrary::loadDirectory: " + r.error);
        }
        if (bytes.empty() || bytes.size() % sizeof(uint32_t) != 0u) {
            return cynnl::Status::error(cynnl::StatusCode::InvalidFormat,
                                        pathToUtf8(file) + ": SPIR-V size is not a positive multiple of 4 bytes");
        }
        std::vector<uint32_t> words(bytes.size() / sizeof(uint32_t));
        std::memcpy(words.data(), bytes.data(), bytes.size());
        if (cynnl::Status st = cynnl::vk::validateSpirv(words, pathToUtf8(file)); !st.ok()) {
            return st;
        }
        loaded[i] = std::move(words);
        ++count;
    }
    for (size_t i = 0; i < kProgramCount; ++i) {
        if (!loaded[i].empty()) {
            (void)add(kPrograms[i].name, loaded[i]); // validated above
        }
    }
    return count;
}

std::span<const uint32_t> ShaderLibrary::spirv(std::string_view name) const {
    for (const auto& e : entries_) {
        if (e.name == name) return {e.words.data(), e.words.size()};
    }
    return {};
}

uint32_t ShaderLibrary::size() const noexcept {
    return static_cast<uint32_t>(entries_.size());
}

void ShaderLibrary::clear() noexcept {
    entries_.clear();
    entries_.shrink_to_fit();
}

} // namespace cyntc::runtime
