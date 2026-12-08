#pragma once

// Where the CyNTC runtime's compute programs come from.
//
// CyNTC compiles every runtime program to SPIR-V at build time (slangc, src/runtime/programs.inc)
// and never compiles a shader at run time. By default the SPIR-V is embedded in cyntc_runtime
// (CMake option CYNTC_EMBED_SPIRV=ON). A host that compiles the programs itself, or ships them as
// files, gives them through a cynnl::vk::IShaderBinarySource in RuntimeCreateInfo::shader_source:
//
//     cyntc::runtime::ShaderLibrary spirv;
//     if (auto n = spirv.loadDirectory("Shaders/CyNTC", /*requireAll=*/true); !n.ok()) { ... }
//     cyntc::runtime::RuntimeCreateInfo info{};
//     info.context = engineCynnlContext;  // the cynnl::vk::VkContext every library shares
//     info.shader_source = &spirv;        // must outlive the runtime and every pipeline object
//
// The names are those of spirvPrograms() (one source per library: CyNNL's programs go to
// cynnl::vk::ExternalVkContext::shaderSource). A program the source does not have falls back to the
// embedded copy; built without embedded SPIR-V, a missing FP16 program makes init() of the pipeline
// object fail, and a missing optional one (DP4a, CoopMat, CoopVec) disables that path.

#include <cynnl/core/host_allocator.hpp>
#include <cynnl/core/types.hpp>
#include <cynnl/vk/shader_source.hpp>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>

namespace cyntc::runtime {

// Every program the runtime may load, in the order of src/runtime/programs.inc. Same fields as
// CyNNL's list (name, source file under shaders/, entry point, profile, capabilities, defines).
[[nodiscard]] std::span<const cynnl::vk::SpirvProgramInfo> spirvPrograms() noexcept;
[[nodiscard]] const cynnl::vk::SpirvProgramInfo* findSpirvProgram(std::string_view name) noexcept;

// True when this build of cyntc_runtime embeds the SPIR-V of every program.
[[nodiscard]] bool hasEmbeddedSpirv() noexcept;
// The embedded SPIR-V of a program; empty when it is unknown or nothing is embedded.
[[nodiscard]] std::span<const uint32_t> embeddedSpirv(std::string_view name) noexcept;

// A cynnl::vk::IShaderBinarySource that owns copies of CyNTC's programs (memory or files). Its
// memory goes through CyNNL's host allocator (cynnl::setHostAllocator).
class ShaderLibrary final : public cynnl::vk::IShaderBinarySource {
public:
    ShaderLibrary() = default;
    ~ShaderLibrary() override = default;
    ShaderLibrary(ShaderLibrary&&) noexcept = default;
    ShaderLibrary& operator=(ShaderLibrary&&) noexcept = default;
    ShaderLibrary(const ShaderLibrary&) = delete;
    ShaderLibrary& operator=(const ShaderLibrary&) = delete;

    // Copies a program (replaces one of the same name). The name must be one of spirvPrograms().
    cynnl::Status add(std::string_view name, std::span<const uint32_t> words);
    // Same, from the bytes of a .spv file (size a multiple of 4, host byte order).
    cynnl::Status addBytes(std::string_view name, std::span<const std::byte> bytes);
    // Reads <directory>/<name>.spv for every program of spirvPrograms(); returns how many were
    // read. requireAll: a missing file is an error (nothing is kept from this call then).
    cynnl::Result<uint32_t> loadDirectory(const std::filesystem::path& directory, bool requireAll = false);

    [[nodiscard]] std::span<const uint32_t> spirv(std::string_view name) const override;
    [[nodiscard]] uint32_t size() const noexcept;
    void clear() noexcept;

private:
    struct Entry {
        std::string_view name; // static string of spirvPrograms()
        cynnl::Vector<uint32_t> words;
    };
    cynnl::Vector<Entry> entries_;
};

} // namespace cyntc::runtime
