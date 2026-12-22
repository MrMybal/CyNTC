# CyNTC build manifest

What an engine that compiles CyNTC's sources itself (Cyngine does: it does not read CyNTC's CMake)
needs to know. Kept up to date with every release; this one describes **CyNTC 0.2.2**, checked on
**CyNNL 0.4.2** (or later).

## Libraries and sources

| Library | Sources | Needs |
|---|---|---|
| `cyntc_core` | `src/core/format.cpp`, `container.cpp`, `decoder_cpu.cpp`, `metrics.cpp`, `bcn_astc_ref.cpp`, `bc7_hints.cpp` | `cynnl_core` with its `file_io.cpp` (C++20 standard library only) |
| `cyntc_runtime` | `src/runtime/runtime.cpp`, `mode_a.cpp`, `tile_decompressor.cpp`, `svt_cache.cpp`, `shader_source.cpp` | `cyntc_core`, `cynnl_vk` (Vulkan headers, volk) |
| `cyntc_encode` (tool) | `src/encode/common/config.cpp`, `image_io.cpp`, `encoder.cpp`, `cluster_encoder.cpp`, `src/encode/cpu/cpu_trainer.cpp`; with Vulkan: `src/encode/gpu/gpu_device.cpp`, `gpu_trainer.cpp`, `gpu_bc7_hints.cpp` | `cyntc_core`, `cyntc_image_codecs`, nlohmann/json; with Vulkan `cynnl_vk`. The GPU encoder creates its own `VkInstance` / `VkDevice` / CyNNL context: keep it out of the runtime the engine ships |
| `cyntc_image_codecs` (tool) | `src/encode/common/image_codecs.cpp` | stb_image, stb_image_write, tinyexr (implementation units, see §1) |
| `cyntc-encode` (tool) | `src/cli/main.cpp` | `cyntc_encode` |

Include directory: `include/` (public), plus `src/encode/` for `cyntc_encode` (private). No file is
generated except the SPIR-V (§3) and, when the SPIR-V is embedded, its headers.

The engine's runtime needs `cyntc_core` + `cyntc_runtime` only.

Tests: `tests/cpu/*.cpp` (`cyntc-tests-cpu`, 31 cases, no GPU) and `tests/vulkan/*.cpp`
(`cyntc-tests-vulkan`, 32 cases; `CYNTC_TEST_FORCE_COMMON=1` forces the path without cooperative
operations, `CYNTC_TEST_SHADER_LIBRARY=1` reads the SPIR-V from the build's folder). Benchmark:
`benchmarks/bench_main.cpp` (optional).

## 1. Files compiled with options of their own

One: `src/encode/common/image_codecs.cpp` holds the implementations of the header-only image
codecs (`STB_IMAGE_IMPLEMENTATION`, `STB_IMAGE_WRITE_IMPLEMENTATION`, `TINYEXR_IMPLEMENTATION`,
defined in the file itself, with `TINYEXR_USE_MINIZ=0`, `TINYEXR_USE_STB_ZLIB=1`,
`TINYEXR_USE_THREAD=0`, `TINYEXR_USE_OPENMP=0`). It is third-party code: compile it without
CyNTC's warning flags (it also wraps the includes in `#pragma clang diagnostic push` /
`ignored "-Weverything"` / `pop`, so it builds cleanly with them). It belongs to the encoder (a tool),
not to the runtime. A host that already defines these functions leaves the file out
(`CYNTC_BUILD_IMAGE_CODECS=OFF` with CyNTC's CMake) and links its own: `image_io.cpp` only includes
the declarations. No SIMD kernel, no C source, nothing excluded per platform.

## 2. Definitions

| Definition | Where | Value |
|---|---|---|
| `CYNTC_EMBEDDED_SPIRV` | `src/runtime/shader_source.cpp` only | `0` (default when undefined): the host gives the SPIR-V (`cyntc::runtime::ShaderLibrary`, `RuntimeCreateInfo::shader_source`). `1`: the generated headers `<name>_spv.hpp` and `cyntc_runtime_builtin_spirv.hpp` are on the include path (CyNTC's CMake, `CYNTC_EMBED_SPIRV=ON`) |
| `CYNTC_HAS_VULKAN` | public (users of `cyntc_runtime` / `cyntc_encode`) | `1` with Vulkan, `0` for a CPU-only encoder |
| `NOMINMAX`, `WIN32_LEAN_AND_MEAN`, `_CRT_SECURE_NO_WARNINGS` | Windows, CyNTC's own sources | always (private) |
| `CYNGINE_BUILD_<TIER>`, `CYNGINE_ASSERTS`, `NDEBUG` | set by the engine | CyNTC reads none of them; `assert` follows `NDEBUG` |

CyNTC has no trace macro. `#pragma warning` appears only in branches taken by MSVC alone
(`#elif defined(_MSC_VER)` after the Clang and GCC branches). Third-party includes
(`nlohmann/json.hpp`, `stb_image*.h`, `tinyexr.h`) are wrapped in `#pragma clang diagnostic push` /
`pop`; no public header of CyNTC includes third-party code other than CyNNL's.

## 3. Shader programs

Compiled at build time by `slangc` 2026.23.1; nothing is compiled at run time. The runtime's list
lives in `src/runtime/programs.inc` (`cyntc::runtime::spirvPrograms()` gives it at run time).
Every program:

```
slangc shaders/<source> -target spirv -stage compute -entry <entry point>
       -profile <profile> [-capability <c>]... [-D<define>]...
       -fvk-use-entrypoint-name -emit-spirv-directly -O2
       -I shaders -I shaders/common -I shaders/encoders -I shaders/public
       -I <CyNNL>/shaders/public -o <name>.spv
```

CyNTC's strict build adds `-warnings-as-errors all`; every program compiles without warning.

Load them from a folder with `ShaderLibrary::loadDirectory(dir, /*requireAll=*/true)` or from
memory with `ShaderLibrary::add` / `addBytes`, then pass the library as
`RuntimeCreateInfo::shader_source` (CyNTC's programs; CyNNL's go to
`ExternalVkContext::shaderSource`). A program the source does not have falls back to the embedded
copy; built without embedded SPIR-V, a missing FP16 program makes the pipeline object's `init()`
fail and a missing optional one disables that path.

| SPIR-V | Source (`shaders/`) | Entry point | Profile | Options |
|---|---|---|---|---|
| `mode_a_fp16.spv` | `runtime/cyntc_sample.slang` | `mainModeAFp16` | `spirv_1_5` | — |
| `mode_a_dp4a.spv` | `runtime/cyntc_sample.slang` | `mainModeADp4a` | `spirv_1_6` | `-capability sm_6_4` |
| `mode_a_coopvec.spv` | `runtime/cyntc_sample_coopvec.slang` | `mainModeACoopVec` | `spirv_1_6` | `-capability spvCooperativeVectorNV` |
| `tile_bcn_fp16.spv` | `runtime/cyntc_tile_decode_encode.slang` | `mainTileBcnFp16` | `spirv_1_5` | — |
| `tile_bcn_dp4a.spv` | `runtime/cyntc_tile_decode_encode.slang` | `mainTileBcnDp4a` | `spirv_1_6` | `-capability sm_6_4` |
| `tile_bcn_coopmat.spv` | `runtime/cyntc_tile_coopmat.slang` | `mainTileBcnCoopMat` | `spirv_1_6` | `-capability spvCooperativeMatrixKHR` |
| `tile_astc6x6_fp16.spv` | `runtime/cyntc_tile_decode_encode.slang` | `mainTileAstc6x6Fp16` | `spirv_1_5` | — |
| `tile_astc6x6_dp4a.spv` | `runtime/cyntc_tile_decode_encode.slang` | `mainTileAstc6x6Dp4a` | `spirv_1_6` | `-capability sm_6_4` |
| `tile_astc6x6_coopmat.spv` | `runtime/cyntc_tile_coopmat.slang` | `mainTileAstc6x6CoopMat` | `spirv_1_6` | `-capability spvCooperativeMatrixKHR` |

The FP16 programs (`mode_a_fp16`, `tile_*_fp16`) declare only the `Shader`, `Int16` and `Float16`
SPIR-V capabilities: they run on any Vulkan 1.3 device with `shaderFloat16` / `shaderInt16`, without
`shaderIntegerDotProduct` (the DP4a programs need it; the CoopVec / CoopMat ones need their
extension).

The GPU encoder (a tool) has its own list, `src/encode/gpu/programs.inc` (always embedded):

| SPIR-V | Source (`shaders/`) | Entry point | Profile | Options |
|---|---|---|---|---|
| `bc7_hints.spv` | `train/cyntc_bc7_hints.slang` | `mainBc7Hints` | `spirv_1_5` | — |
| `train_step.spv` | `train/cyntc_train_step.slang` | `mainTrainStep` | `spirv_1_5` | — |
| `train_step_atomicf32.spv` | `train/cyntc_train_step.slang` | `mainTrainStep` | `spirv_1_6` | `-capability spvAtomicFloat32AddEXT` `-DCYNTC_USE_HW_FLOAT_ATOMIC=1` |
| `train_optim_check.spv` | `train/cyntc_optim.slang` | `mainOptimCheck` | `spirv_1_5` | — |
| `train_optim_adam.spv` | `train/cyntc_optim.slang` | `mainOptimAdam` | `spirv_1_5` | — |
| `train_optim_finalize.spv` | `train/cyntc_optim.slang` | `mainOptimFinalize` | `spirv_1_5` | — |

`mode_a_coopvec` is large and the NVIDIA driver compiles CoopVec pipelines slowly on a cache miss
(as CyNNL's): give `ExternalVkContext::pipelineCache` a cache the engine keeps between runs (the
runtime uses the context's cache for every pipeline) and initialize `ModeAPipeline` during loading.

### Public modules (imported by host shaders)

`shaders/public/`: `cyntc_inline` (FP16 path, any Vulkan 1.3 GPU) and `cyntc_inline_coopvec`
(+ VK_NV_cooperative_vector, needs `-profile spirv_1_6 -capability spvCooperativeVectorNV`). They
import `shaders/common/` (`cyntc_types`, `cyntc_grid`) and CyNNL's public modules: add
`shaders`, `shaders/common`, `shaders/public` and `<CyNNL>/shaders/public` to the host's `-I`.
They declare no global binding (every buffer is a parameter or a device address).

Both have the same function, `cyntcSampleInline(asset, flags, mip, uv, values)`, with `asset`
either `CyntcInlineBuffers` (the asset's buffers bound by the host) or `CyntcInlineAddresses`
(`VulkanRuntime::inlineAddresses()`, the 96-byte C++ `InlineAddresses`, for a runtime created with
`RuntimeCreateInfo::device_address_buffers`); `flags` is `VulkanRuntime::inlineFlags()`. A host
shader switches path by its import alone. Mode A calls the same functions, so an inline sample is
bit-identical to the Mode A texel of the same path (checked by `tests/vulkan/test_inline_parity.cpp`
with `tests/vulkan/shaders/cyntc_inline_parity*.slang`).

Filtering: `cyntcMipLevel(asset, duvdx, duvdy)` gives the level a trilinear sampler would take, and
`cyntcSampleInlineStochastic(asset, flags, addressMode, uv, lod, rnd, values)` draws one texel of the
trilinear footprint with its weight as probability, for a single evaluation of the network. The mean
of the samples is the trilinear value: the renderer must average them (temporal antialiasing,
accumulation). `rnd` is three independent numbers in [0, 1) that change every frame; `addressMode` is
`CYNTC_ADDRESS_REPEAT` or `CYNTC_ADDRESS_CLAMP`. The same test checks both functions
(`cyntc_inline_stochastic.slang`).

## 4. System libraries

| Platform | Libraries |
|---|---|
| Windows | none (volk, through CyNNL, loads `vulkan-1.dll` at run time) |
| Linux | those of CyNNL (`pthread`, `dl`) |

## 5. Dependencies

CyNNL **0.4.2** or later (`cynnl_core`, `cynnl_vk`; `find_package(CyNNL 0.4)` or `add_subdirectory` of a
CyNNL source tree, `CYNNL_DIR`). No other Cy* library.

Third-party code, all in `third_party/` with its licence (see `third_party/README.md`):
nlohmann/json 3.11.3 (encoder configuration and reports), stb_image / stb_image_write (commit
`6b5799b`) and tinyexr 1.0.9 (encoder image I/O), doctest 2.4.11 (tests only). The runtime uses
none of them. Configuring downloads nothing (`FETCHCONTENT_FULLY_DISCONNECTED=ON` works;
`CYNTC_FETCH_SLANG=OFF` with `CYNTC_SLANGC_PATH` set never downloads).

## 6. Unity (grouped) builds

See the end of this file for what was checked.

## Engine conditions (what the code follows)

- **One CyNNL context**: `RuntimeCreateInfo::context` is the `cynnl::vk::VkContext` the engine
  created once on its device; the runtime creates no `VkInstance`, `VkDevice` or CyNNL context.
  Its paths follow that context: `ExternalVkContext::disableCooperativeVector` /
  `disableCooperativeMatrix` force the common path.
- **No submission, no wait** in the per-frame path. Each operation has a record form, into the
  engine's command buffer, with staging owned by the engine:
  `VulkanRuntime::createAsset` + `recordAssetUpload(cmd, asset, gpu_asset, StagingRange)`;
  `ModeAPipeline::cmdDispatch`; `TileDecompressor::cmdDecompressTile*` and, for Mode C,
  `prepareFullPack` + `recordFullPack` + `releaseJob`; `SvtPageCache::beginFrame` +
  `recordStreamTile` (per-frame scratch regions, `SvtCacheCreateInfo::frames_in_flight` /
  `max_tiles_per_frame`). The synchronous helpers (`uploadAsset`, `decompressFull*`,
  `decompress*ToBlockBuffer*`, `streamTileAsync`) remain for tools, tests and benchmarks; they wait
  for their own fence only, never for a queue or a device.
- **Memory**: every Vulkan object and device allocation of the runtime goes through the context's
  allocation callbacks (`ExternalVkContext::allocationCallbacks`) and pipeline cache; device
  memory is counted in `VkContext::deviceMemoryStats()`. Nothing is kept after the last runtime
  object is destroyed: no singleton, no static container (checked by
  `tests/vulkan/test_record_forms.cpp` with counting callbacks). Host-side containers that live as
  long as an object (`ShaderLibrary`) go through CyNNL's host allocator (`cynnl::setHostAllocator`).
- **Threads**: CyNTC creates none. The CPU encoder and reference decoder run their parallel work
  through `cynnl::parallelFor`, that is on the engine's executor when it installed one
  (`cynnl::setParallelExecutor`).
- **Determinism**: inference only, with weights fixed by the asset; nothing is trained or
  re-initialized at run time (CyNNL's `setWeightsFrozen` / `recordReinitialize` do not apply). A
  given asset, path (FP16, DP4a, CoopVec, CoopMat), mip and uv always give the same bits; paths
  differ from each other within the tolerances the tests check. Units: Mode A and inline samples
  are linear values after denormalization (`HDR_Log` textures back to linear HDR); Modes B/C write
  BCn / ASTC blocks.
- **Vulkan**: Vulkan 1.3 minimum, `VK_NO_PROTOTYPES` (through CyNNL); the engine's headers and volk
  replace CyNNL's copies.

## Checking a build with the engine's toolchain

`-DCYNTC_CYNGINE_TIER=<Debug|Development|Test|Shipping>` with the engine's toolchain file builds
CyNTC and CyNNL with the engine's options (`CYNTC_CYNGINE_STRICT`: `/W4 /WX`, `/utf-8 /EHsc /Zi`,
`/clang:-ffp-contract=off /clang:-fno-fast-math`, `/MD`, `_ITERATOR_DEBUG_LEVEL=0`,
position-independent code; on Linux `-Wall -Wextra -Wpedantic -Werror`, `-fuse-ld=lld`, static
libstdc++), and makes slangc warnings fatal.
