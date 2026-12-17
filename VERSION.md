# CyNTC 0.2.1

This source snapshot uses the version declared in `CMakeLists.txt`. It is distributed as source; no binary release is linked from the README and no stability designation is established by this version number.

## Changes in 0.2.1

- **Barriers around the weight conversion** (`VulkanRuntime::recordAssetUpload`, devices with the cooperative-vector optimal layout): `vkCmdConvertCooperativeVectorMatrixNV` runs in a pipeline stage of its own, neither transfer nor compute. The barrier before it targeted the compute stage, and the one after it named only transfer and compute as sources; both now cover every stage, like the barriers around CyNNL's own conversion. Reported by Cyngine. Test: `test_record_forms.cpp`, "the barriers around the weight conversion cover its pipeline stage", which reads the recorded stage masks through a wrapped device table.
- Checked on **CyNNL 0.4.1** (CI pinned to `7f047a55`); CyNNL 0.4.0 or later is still accepted.

## Changes in 0.2.0

- **CyNNL 0.4.0 or later** is required (`cmake/ImportCyNNL.cmake`, CI pinned to CyNNL `4b3812b8`).
- **One Vulkan context, the host's**: `RuntimeCreateInfo` takes the `cynnl::vk::VkContext` the host created (`ExternalVkContext`) instead of raw handles; the runtime creates no instance, device or context. Its allocation callbacks and pipeline cache are used for every Vulkan object, and device memory is counted in `VkContext::deviceMemoryStats()`. `disableCooperativeVector` / `disableCooperativeMatrix` force the common path.
- **Record forms** for every per-frame operation, writing into the host's command buffer with host-owned staging (`cynnl::vk::StagingRange`), with no submission or wait: `createAsset` + `recordAssetUpload`; `prepareFullPack` + `recordFullPack` + `releaseJob` (Mode C); `SvtPageCache::beginFrame` + `recordStreamTile` with per-frame scratch regions (`SvtCacheCreateInfo::frames_in_flight`, `max_tiles_per_frame`). The synchronous helpers (`uploadAsset`, `decompressFull*`, `streamTileAsync`) remain for tools, tests and benchmarks and wait on their own fence only.
- **SPIR-V outside the binary**: every compute program is written to `CYNTC_SPIRV_OUTPUT_DIR`; with `CYNTC_EMBED_SPIRV=OFF` the runtime reads it through `cyntc::runtime::ShaderLibrary` (a directory or bytes given by the host, checked by name and content). The program list is in `docs/BuildManifest.md`.
- **Inline sampling** from the host's shaders: `shaders/public/cyntc_inline.slang` and `cyntc_inline_coopvec.slang` evaluate an asset from bound buffers or from device addresses (`VulkanRuntime::inlineAddresses`), with the same interface for both forms; `VulkanRuntime::inlineFlags` says whether the CoopVec weights are ready. Mode A itself runs through these functions, and tests check bit-for-bit parity.
- FP16 tile programs no longer declare the integer dot-product capability (the DP4a evaluator is selected by type, not by a run-time flag).
- BC7 hint generation and the CPU paths run their parallel work through `cynnl::parallelFor` (the host's executor when installed); CyNTC creates no thread.
- Third-party code (nlohmann/json, stb, TinyEXR, doctest) is vendored in `third_party/`; configuring downloads nothing (except `slangc` when `CYNTC_FETCH_SLANG=ON`).
- `CYNTC_CYNGINE_TIER=<Debug|Development|Test|Shipping>` reproduces the Cyngine build tiers with the engine's toolchain (clang-cl/clang, warnings as errors); `docs/BuildManifest.md` records sources, definitions, programs and the conditions the code follows.

## Included capabilities

- C++20 CPU encoder and reference decoder, with optional Vulkan 1.3/Slang GPU encoding.
- `.cntc` containers (format 1.1) with 1–16 combined channels, mipmaps, INT8/FP16 storage, header and payload CRC32, and optional BC7 hints.
- Vulkan Mode A inference, Mode B tile reconstruction and Mode C full-image reconstruction.
- BCn/ASTC reconstruction paths, optional cooperative vectors/matrices and shared MLP cluster training.
- CLI image encoding, reports/previews, CPU/Vulkan tests and GPU benchmarks.
- Complete English/French offline manual generated with CyDoc library 0.2.0.

## Robustness and behaviour

- Loading validates every size, offset and dimension of a `.cntc` file (grids, MLP layers, chunk ranges, decompressed sizes, BC7 hint tables) and returns an error for malformed or forged files. Format 1.1 adds a payload CRC32; 1.0 files without it are still read.
- `encodeTextures` and `encodeTextureCluster` validate the configuration and the input images (1–4 channels per texture, buffer sizes, finite values) before allocating anything.
- Decoders return linear HDR for `HDR_Log` textures on every path (CPU, Modes A/B/C); cluster encoding applies the same HDR normalization.
- Mipmaps are filtered per colour space: sRGB in linear light, NormalXY as renormalized normals.
- 16-bit PNG inputs keep their precision; file paths are handled as Unicode on Windows.
- SSIM is the standard 11×11 Gaussian-window SSIM.
- ASTC CEM 8/12 endpoints are ordered so hardware never applies blue contraction unintentionally; the reference decoder follows the specification rule.

## Limitations

- Cooperative operations and native compressed-format sampling depend on enabled device features and format support.
- ASTC 6×6 reconstruction uses the FP16/DP4a path; cooperative-matrix acceleration is not used for that format.
- The host owns the Vulkan device, the CyNNL context, synchronization and the lifetime of staging and command buffers given to the record forms.
- The GPU encoder is an offline tool: it still creates its own Vulkan device and context.
- Lavapipe (and other drivers without an accelerated packed 4×8-bit dot product) runs the FP16 path, not DP4a.
- CMake exposes build-tree aliases; there is no installed `find_package(CyNTC)` export.
- Cluster training is exposed through the C++ API, not a dedicated CLI command.
- The JSON loader accepts a subset of the full C++ configuration; see the manual for supported fields.

Recorded performance data is preserved in [benchmarks/RESULTS.md](benchmarks/RESULTS.md). It describes its listed workload and hardware, rather than a guarantee for other systems.

This snapshot does not contain a separate confirmed-bug list. Consult or report issues in the [issue tracker](https://github.com/MrMybal/CyNTC/issues).
