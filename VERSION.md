# CyNTC 0.3.0

This source snapshot uses the version declared in `CMakeLists.txt`. It is distributed as source; no binary release is linked from the README and no stability designation is established by this version number.

## Changes in 0.3.0

End of the audit of 2026-12-22 (numbers in brackets). **New file format, 2.0.** Files of format 1.x are read as before, bit for bit on every path (checked on the CPU and on an RTX 3090); versions before 0.3.0 refuse the new files.

**To re-encode, to benefit from it**

- Any texture whose left or top edge matters [B3]: old files keep the old formula, and its defect.
- Textures that are tiled (floors, walls), with `--wrap xy` [A1].

**File format**

- **Edges** [B3]: near the left and top edges, the latent grids were read with the wrong second cell, in the four places that read them. New files use the right formula; the CPU decoder and trainer now share one definition, and so do the GPU decoders and trainer. On a 64×64 image, the 2-pixel band at the left and the top goes from 24.8 to 29.0 dB, like the other two edges.
- **Textures that repeat** [A1]: one flag per axis (`kGridFlagWrapX`, `kGridFlagWrapY`). The grids and the positional encoding go on across the edges in both trainers, in the CPU decoder and in Modes A, B and C; the border of a tile holds the pixels of the opposite edge. Options `--wrap none|x|y|xy` (CLI), `wrap_x` / `wrap_y` (JSON and `EncodeConfig`). Default: no repetition, as before.
- The rules are in `CntcGridHeader::flags` (formerly `reserved`). An asset without flags is still written in format 1.1.

**HDR** [B4]

- `HDR_Log` with another block format than `BC6H` is refused, with a message, by the encoder and by Modes B and C: these formats keep [0, 1] and everything above was lost without a word. **The defaults of `InputTextureSpec` are concerned**: an `HDR_Log` texture needs `desktop_format` `BC6H` (or `None`) and `arm_format` `None`.
- `toVkFormat` gives `VK_FORMAT_UNDEFINED` for these pairs. Old files that name such a format still load, and decode with `format_override = BC6H`.

**API**

- `CntcGpuAssetInfo` goes from 48 to 64 bytes (`grid_flags`): recompile the host shaders that import CyNTC's modules. `cyntcSampleGridBilinear` takes the flags.
- New header `cyntc/core/grid_sampling.hpp`; `keepsHdr(format)` in `format.hpp`.

## Changes in 0.2.2

Fixes of the audit of 2026-12-22 (numbers in brackets). The `.cntc` format does not change: every file 0.2.1 wrote is read, with the same formula.

**To re-encode, if concerned**

- Textures read from PNG, TGA, JPG or HDR files with 1 or 2 channels [B1]: the file held the luminance (and the alpha), not the red (and green) channel.
- Textures with an odd size at some level, 100×100 or 1920×1080 for instance [B5]: their mips were shifted by up to 0.7 texel.

**Results that change**

- **Channels of an image** [B1]: `channels: 1` or `2` keeps the first channels of the file, whatever its format. New choice by name: `"swizzle": "rg"` (JSON), `--swizzle rg` (CLI), `InputTextureSpec::swizzle` and a `loadImageFile` overload (C++).
- **BC6H encoder** [B2]: end points and weights are chosen on the scale the hardware interpolates (the bits of a half float), along the main axis of the block. Mean error 1.05 % → 0.31 % on a sky, 22.8 % → 1.80 % on contrasted blocks; +5 % GPU time.
- **Mips of odd sizes** [B5]: each texel averages the three it covers, with their weights. Even sizes give the same bits.
- **Opaque BC7** [B6]: an alpha of 255 decodes to 255, no longer 254. Hints of newly encoded files may differ; old files need nothing.
- **Reference BC7 decoder** [B7]: modes 0 and 2 are right (three subsets), and nothing is read beyond the 16 bytes of a block.
- **`HDR_Log`** [B9]: values close to the largest float saturate at 2^127 instead of becoming infinite, on the CPU and the GPU.
- Per-pixel CPU decoding (`decodePixelCpu`) sums in the order of CyNNL 0.4.2 and matches `decodeMipCpu` bit for bit again.

**Speed**

- **CPU encoder** [O1]: the end of each step (gradients of the latents, Adam, loss) is shared between the threads. A 4096² step takes about half the time with 8 threads; the encoded bytes are the same whatever the number of threads.

**New**

- **Filtered inline sampling** [A2] (`shaders/public/cyntc_inline*.slang`): `cyntcMipLevel` and `cyntcSampleInlineStochastic` give trilinear filtering for one evaluation of the network per sample. A host that wrote its own `ICyntcInlineAsset` must add `cyntcInfo()`; the two types CyNTC provides have it.
- `CYNTC_BUILD_IMAGE_CODECS=OFF` leaves out stb and TinyEXR when the host already defines them.

**Files**

- **Saving** [B8] goes through a temporary file, renamed at the end: a full disk or a stop leaves the old file whole. On Windows, a file held open by another program cannot be replaced: the save fails with a message.
- **Loading** [B9] refuses values that are not finite, weights and biases beyond a half float, grid offsets that are not multiples of 4, and a header that disagrees with the tables. The encoder never wrote such files.

**Requirements**

- **CyNNL 0.4.2 or later** (CI pinned to `5efc128`): `cynnl/core/file_io.hpp` and the order of the CPU sums. An engine that compiles CyNNL itself adds `src/core/file_io.cpp`.
- `cyntc_hw_sample_verify.slang`, a test program, moved from `shaders/runtime` to `tests/vulkan/shaders`.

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

- Loading validates every size, offset and dimension of a `.cntc` file (grids, MLP layers, chunk ranges, decompressed sizes, BC7 hint tables), refuses values that are not finite, and returns an error for malformed or forged files. Format 1.1 adds a payload CRC32; 1.0 files without it are still read.
- `encodeTextures` and `encodeTextureCluster` validate the configuration and the input images (1–4 channels per texture, buffer sizes, finite values) before allocating anything.
- Decoders return linear HDR for `HDR_Log` textures on every path (CPU, Modes A/B/C); cluster encoding applies the same HDR normalization.
- Mipmaps are filtered per colour space: sRGB in linear light, NormalXY as renormalized normals.
- 16-bit PNG inputs keep their precision; file paths are handled as Unicode on Windows.
- SSIM is the standard 11×11 Gaussian-window SSIM.
- ASTC CEM 8/12 endpoints are ordered so hardware never applies blue contraction unintentionally; the reference decoder follows the specification rule.

## Limitations

- Cooperative operations and native compressed-format sampling depend on enabled device features and format support.
- The host owns the Vulkan device, the CyNNL context, synchronization and the lifetime of staging and command buffers given to the record forms.
- The GPU encoder is an offline tool: it still creates its own Vulkan device and context.
- Lavapipe (and other drivers without an accelerated packed 4×8-bit dot product) runs the FP16 path, not DP4a.
- CMake exposes build-tree aliases; there is no installed `find_package(CyNTC)` export.
- Cluster training is exposed through the C++ API, not a dedicated CLI command.
- The JSON loader accepts a subset of the full C++ configuration; see the manual for supported fields.

Recorded performance data is preserved in [benchmarks/RESULTS.md](benchmarks/RESULTS.md). It describes its listed workload and hardware, rather than a guarantee for other systems.

This snapshot does not contain a separate confirmed-bug list. Consult or report issues in the [issue tracker](https://github.com/MrMybal/CyNTC/issues).
