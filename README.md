<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="Documentation/Documentation.html#/en/overview">Manual</a><br>
      <a href="https://github.com/MrMybal/CyNTC">GitHub</a><br><br>
      <sub>README</sub><br>
      <a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle">
      <strong>CyNTC</strong><br>
      <sub>Cy Neural Texture Compression</sub>
    </td>
    <td width="300" align="right" valign="top">
      <sub>Library license</sub><br>
      <a href="LICENSE"><strong>MIT</strong></a><br>
      <a href="VERSION.md"><strong>0.3.0</strong></a><br>
      <strong>SOURCE SNAPSHOT</strong><br>
      <sub>C++20 · CPU / optional Vulkan</sub>
    </td>
  </tr>
</table>

<h1 align="center">CyNTC</h1>

**CyNTC** is an engine-agnostic neural texture compression library for C++ applications and rendering engines. Encode images or PBR material packs into a `.cntc` asset, then reconstruct their channels with the CPU reference decoder or the Vulkan runtime.

> **0.3.0 · Source snapshot**
>
> Build from source using the instructions below. Read the [version notes and limitations](VERSION.md) and use the [issue tracker](https://github.com/MrMybal/CyNTC/issues) for feedback. Hardware support and reconstruction quality depend on the selected backend and workload.

## How it works

Each asset stores latent feature grids and a small multilayer perceptron (MLP) built on the shared **[CyNNL](https://github.com/MrMybal/CyNNL)** (`cynnl::core` + `cynnl::vk` + public Slang modules) library. One texture or several material textures can share a representation with **1–16 combined channels**, mipmaps, INT8/FP16 storage, optional clean-room MIT LZ77 per-chunk compression (`--compress` / `--preset compact`), and optional `BCH7` hints for BC7 reconstruction. The C++ API also supports joint training of a shared MLP across multiple materials.

Encoding uses a multithreaded C++20 CPU backend (`cynnl::CpuMlp` + `cynnl::stepOptimizer`) or optional Vulkan 1.3 compute (`cynnl::vk::VkContext` + Slang automatic differentiation + optional `VK_EXT_shader_atomic_float`). Python, PyTorch and CUDA are not required.

The Vulkan runtime offers three reconstruction workflows with cross-vendor hardware acceleration (`FP16`, `DP4a`, `VK_KHR_cooperative_matrix` with Wave32 subgroup control, and `VK_NV_cooperative_vector` with `InferencingOptimal` layout conversion):

- **Mode A:** neural evaluation into an output buffer using `cynnlMlpEvalFp16`, `cynnlMlpEvalDp4a`, or `cynnlMlpEvalCoopVec` (`VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_INFERENCING_OPTIMAL_NV`).
- **Mode B:** fused 1-pass neural decoding and BC1–BC7 / ASTC 4×4 & 6×6 block encoding for virtual-texture tiles, supporting **1–4 simultaneous PBR logical outputs in a single MLP pass** (`cmdDecompressTileMultiOutput`), **ASTC 6×6 `CoopMat`** (`2×2` super-blocks = 144 pixels = 9 exact `16×16` tiles), and **dynamic resolution upscaling** (`output_width`/`output_height` with automatic `BCH7` hint bypass).
- **Mode C:** full-texture and **multi-map PBR pack reconstruction** (`decompressFullPackToImages`) into native compressed Vulkan images, including selected mip levels or dynamic upscaling (e.g., `1K .cntc → 2K/4K BC7`).

The runtime borrows the engine's Vulkan device via `cynnl::vk::VkContext`. The host manages queue integration, synchronization and resource lifetimes. Optional cooperative operations and native ASTC sampling require compatible hardware features.

## Benchmarks (CyNNL-Powered — NVIDIA RTX 3090 & AMD Radeon)

Full timestamp-queried results (including `Compact` 2K compression ratios, 1-pass PBR multi-output speedups, `ASTC 6×6 CoopMat`, `InferencingOptimal`, dynamic upscale, and cross-vendor NVIDIA + AMD numbers) are recorded in [benchmarks/RESULTS.md](benchmarks/RESULTS.md):

| Highlight Benchmark | NVIDIA GeForce RTX 3090 | AMD Radeon(TM) Graphics (2 CU iGPU) |
| --- | --- | --- |
| **2K PBR 3-Map (`Compact`, 9 ch)** | **2.39 bpp** (**8.36×** vs BC7+BC5+BC1 · **10.03×** vs 3× ASTC 4×4) · `51.88 dB` FP32 / `50.45 dB` DP4a | Same `.cntc` bitstream |
| **2K RGBA (`Compact`, 4 ch)** | **1.07 bpp** (**7.48×** vs BC7/ASTC 4×4) · `49.88 dB` FP32 / `49.10 dB` DP4a | Same `.cntc` bitstream |
| **Mode A 1440p (`Tiny32` / `Std64`)** | `CoopVec(InfOpt)`: **1.94 ms** / **4.31 ms** *(1.09× vs RowMajor, up to 33× vs FP16)* | `512²` TDR-safe: `DP4a` **25.8 ms** / **56.4 ms** *(2.8×–4.8× vs FP16)* |
| **Mode B SVT PBR 3-Map 1-Pass vs 3-Pass (`CoopMat`)** | `128²+4px`: **117.7 µs** vs 301.8 µs (**2.57×**) · `256²+4px`: **326.3 µs** vs 858.0 µs (**2.63×**) | `128²+4px`: **3.58 ms** vs 9.83 ms (**2.75×**) |
| **Mode B SVT `ASTC 6×6 CoopMat` vs `DP4a`** | `256²+4px`: **209.8 µs** (`Tiny32`, **6.11×**) · **380.7 µs** (`Std64`, **10.03×**) | `128²+4px`: **2.72 ms** (`Tiny32`, **3.67×**) · **6.01 ms** (`Std64`, **3.87×**) |
| **Mode C Full VRAM PBR 3-Map 1-Pass vs 3-Pass (`CoopMat`)** | `2K` 6 mips: **29.2 ms** vs 74.0 ms (**2.54×**) · `4K` 6 mips: **53.6 ms** vs 142.1 ms (**2.65×**) | `1K` 6 mips: **307.9 ms** vs 704.8 ms (**2.29×**) |
| **Mode C Dynamic Upscale (`1K .cntc → BC7`)** | `2K` (6 mips): **13.74 ms** · `4K` (6 mips): **55.02 ms** | `512 → 1K` (6 mips): **161.3 ms** |

## Libraries and tools

| CMake target | Vulkan | Purpose |
| --- | --- | --- |
| `CyNTC::core` | No | Container I/O and CRC32, CPU reference decoding, PSNR/SSIM, BCn/ASTC reference routines |
| `CyNTC::encode` | Optional | CPU/GPU encoding, shared MLP training, PNG/TGA/HDR/EXR input and reports |
| `CyNTC::runtime` | Yes | Neural inference, tile/full-image reconstruction and virtual-texture cache helpers |
| `cyntc-encode` | Optional | Offline command-line encoder |
| `cyntc-tests-cpu`, `cyntc-tests-vulkan` | Depends on suite | CPU and Vulkan validation suites |
| `cyntc-bench` | Yes | GPU timestamp measurements for Modes A/B/C |

Recorded RTX 3090 measurements are available in [benchmark results](benchmarks/RESULTS.md), with workload dimensions, quality metrics and reconstruction timings.

---

## Installation

Build from source with **CMake 3.24+**, **Ninja**, **Git** and a **C++20 compiler**. On Windows, use an x64 Visual Studio developer shell. Third-party code (nlohmann/json, stb, TinyEXR, doctest) is in `third_party/`; configuring downloads nothing unless `CYNTC_FETCH_SLANG=ON` asks for `slangc`.

```sh
git clone https://github.com/MrMybal/CyNNL.git
git clone https://github.com/MrMybal/CyNTC.git
cd CyNTC
cmake -S . -B build-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DCYNTC_ENABLE_VULKAN=OFF -DCYNNL_DIR=../CyNNL
cmake --build build-cpu --parallel
ctest --test-dir build-cpu --output-on-failure
```

Encode your first image (use `--preset compact` for 5×–10× game-balanced bitrates with MIT LZ77 chunk compression):

```sh
build-cpu/cyntc-encode --input albedo.png --channels 4 --output albedo.cntc --backend cpu --preset compact --report-json report.json --decode-preview preview.png
```

On Windows, the executable is `build-cpu/cyntc-encode.exe`. Supply your own input image and create output directories first. Run `--help` for the complete option list.

The bilingual manual is included in the repository. Open [Documentation/Documentation.html](Documentation/Documentation.html#/en/overview) from your local checkout or extracted source archive and keep its complete `DocData/` directory alongside it. Reading requires no server or network connection.

## Vulkan build and integration

<details>
<summary>Build the GPU encoder, runtime, shaders and benchmarks</summary>

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCYNTC_ENABLE_VULKAN=ON -DCYNNL_DIR=../CyNNL
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

`cmake/ImportCyNNL.cmake` requires **CyNNL 0.4.2 or later**. By default it adds the checkout at `CYNNL_DIR` with `add_subdirectory`; set `-DCYNTC_FIND_CYNNL_PACKAGE=ON` to use an installed package through `find_package(CyNNL 0.4.2 CONFIG)` instead. CyNNL provides `cynnl::core`, `cynnl::vk`, `cynnl::volk`, Vulkan headers, the public Slang modules and `cynnl_add_slang_shader`, which compiles every CyNTC shader. `slangc` comes from CyNNL: `CYNTC_SLANGC_PATH` and `CYNTC_FETCH_SLANG` are forwarded to `CYNNL_SLANGC_PATH` and `CYNNL_FETCH_SLANG`. Set `CYNTC_VK_DEVICE=AMD` or `NVIDIA` to target a specific GPU in multi-GPU systems. A Vulkan 1.3 loader and compatible driver/device are needed at execution time.

The SPIR-V of every compute program is written to `CYNTC_SPIRV_OUTPUT_DIR` (`<build>/spirv/CyNTC`); `CYNTC_EMBED_SPIRV=OFF` leaves it out of `cyntc_runtime`, which then reads it through a `cyntc::runtime::ShaderLibrary` (a directory, or bytes given by the host). `CYNTC_CYNGINE_TIER=<Debug|Development|Test|Shipping>` with the engine's toolchain file reproduces a Cyngine build tier; [docs/BuildManifest.md](docs/BuildManifest.md) lists sources, definitions, programs and the conditions the code follows.

`CYNTC_BUILD_CLI`, `CYNTC_BUILD_TESTS` and `CYNTC_BUILD_BENCH` control optional targets; `CYNTC_BUILD_IMAGE_CODECS=OFF` leaves out stb and TinyEXR when the host already defines them. Use separate CPU and Vulkan build directories. The existing CI defines Windows/Linux CPU jobs and Linux Mesa Lavapipe Vulkan tests; actual extension availability depends on the device.

</details>

For embedding, add the source directory with `add_subdirectory(external/CyNTC)` and link `CyNTC::core`, `CyNTC::encode` or `CyNTC::runtime`. The runtime works on the host's device: `RuntimeCreateInfo::context` is the `cynnl::vk::VkContext` the host created, and every per-frame operation has a record form (`recordAssetUpload`, `recordFullPack`, `SvtPageCache::recordStreamTile`, `ModeAPipeline::cmdDispatch`) that writes into the host's command buffer with host-owned staging. Shaders can sample an asset inline through `shaders/public/cyntc_inline.slang` and `cyntc_inline_coopvec.slang`, from buffers or device addresses (`VulkanRuntime::inlineAddresses`, `inlineFlags`), and filter it at the cost of one network evaluation (`cyntcMipLevel`, `cyntcSampleInlineStochastic`). No installed `find_package(CyNTC)` package is currently defined. See the [C++ integration manual](Documentation/Documentation.html#/en/integration).

---

## License

CyNTC uses the [MIT license](LICENSE). Existing copyright and third-party attributions remain applicable.

| Library · source | License · terms | Use / scope |
| --- | --- | --- |
| [CyNNL](https://github.com/MrMybal/CyNNL) | MIT | Shared C++20/Slang/Vulkan neural network core (`cynnl::core`, `cynnl::vk`, inline MLP/CoopVec Slang modules) |
| [nlohmann/json 3.11.3](https://github.com/nlohmann/json/tree/v3.11.3) | [MIT](licenses/nlohmann-json.txt) | Encoder configuration and JSON reports |
| [stb](https://github.com/nothings/stb) | [MIT or public domain](licenses/stb.txt) | Image loading/writing; CMake pins commit `6b5799b` |
| [TinyEXR 1.0.9](https://github.com/syoyo/tinyexr/tree/v1.0.9) | [BSD-3-Clause and embedded OpenEXR notice](licenses/tinyexr-openexr.txt) | EXR I/O; uses stb zlib in this build |
| [Vulkan-Headers 1.4.309](https://github.com/KhronosGroup/Vulkan-Headers/tree/v1.4.309) | [Apache-2.0 / MIT, per file](licenses/vulkan-headers.txt) | Optional GPU API headers |
| [volk 1.4.309.0](https://github.com/zeux/volk/tree/vulkan-sdk-1.4.309.0) | [MIT](licenses/volk.txt) | Optional GPU function loading |
| [Slang 2026.23](https://github.com/shader-slang/slang/releases/tag/v2026.23) | [Apache-2.0 with LLVM exception](licenses/slang.txt) | GPU shader compiler at build time; [component notices](licenses/slang-components/) |
| [doctest 2.4.11](https://github.com/doctest/doctest/tree/v2.4.11) | [MIT](licenses/doctest.txt) | Tests only |
| [CyDoc library 0.2.0](https://github.com/MrMybal/CyDoc) | [MIT](Documentation/DocData/assets/notices/cydoc.txt) | Offline documentation reader and generation |
| [marked 17.0.6](https://github.com/markedjs/marked), [PrismJS 1.30.0](https://github.com/PrismJS/prism), [esbuild 0.25.12](https://github.com/evanw/esbuild) | MIT: [marked](Documentation/DocData/assets/notices/marked.txt), [PrismJS](Documentation/DocData/assets/notices/prismjs.txt), [esbuild](Documentation/DocData/assets/notices/esbuild.txt) | Documentation generation only |

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and retain the complete notices when distributing the relevant components. This table is an index of their terms.

## References

- [English manual](Documentation/Documentation.html#/en/overview) · [Manuel français](Documentation/Documentation.html#/fr/overview)
- [Version notes](VERSION.md) · [Recorded benchmarks](benchmarks/RESULTS.md)
- [Source repository](https://github.com/MrMybal/CyNTC) · [Issue tracker](https://github.com/MrMybal/CyNTC/issues)

<details>
<summary><strong>AI Usage</strong></summary>

- [Project integration guide](Documentation/DocAI.md) — public targets, encoding/decoding contracts and important source files.

</details>
