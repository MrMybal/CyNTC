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
      <a href="VERSION.md"><strong>0.1.0</strong></a><br>
      <strong>SOURCE SNAPSHOT</strong><br>
      <sub>C++20 · CPU / optional Vulkan</sub>
    </td>
  </tr>
</table>

<h1 align="center">CyNTC</h1>

**CyNTC** is an engine-agnostic neural texture compression library for C++ applications and rendering engines. Encode images or PBR material packs into a `.cntc` asset, then reconstruct their channels with the CPU reference decoder or the Vulkan runtime.

> **0.1.0 · Source snapshot**
>
> Build from source using the instructions below. Read the [version notes and limitations](VERSION.md) and use the [issue tracker](https://github.com/MrMybal/CyNTC/issues) for feedback. Hardware support and reconstruction quality depend on the selected backend and workload.

## How it works

Each asset stores latent feature grids and a small multilayer perceptron (MLP). One texture or several material textures can share a representation with **1–16 combined channels**, mipmaps, INT8/FP16 storage and optional `BCH7` hints for BC7 reconstruction. The C++ API also supports joint training of a shared MLP across multiple materials.

Encoding uses a multithreaded C++20 CPU backend or optional Vulkan 1.3 compute with Slang automatic differentiation and Adam optimization. Python, PyTorch and CUDA are not required.

The Vulkan runtime offers three reconstruction workflows:

- **Mode A:** neural evaluation into an output buffer using FP16, DP4a or optional `VK_NV_cooperative_vector`.
- **Mode B:** fused neural decoding and BCn/ASTC block encoding for virtual-texture tiles, with optional cooperative-matrix acceleration.
- **Mode C:** full-texture reconstruction into native compressed Vulkan images, including selected mip levels.

The runtime borrows the engine's Vulkan device. The host manages queue integration, synchronization and resource lifetimes. Optional cooperative operations and native ASTC sampling require compatible hardware features.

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

Build from source with **CMake 3.24+**, **Ninja**, **Git** and a **C++20 compiler**. On Windows, use an x64 Visual Studio developer shell. The first CMake configuration downloads its upstream dependencies.

```sh
git clone https://github.com/MrMybal/CyNTC.git
cd CyNTC
cmake -S . -B build-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DCYNTC_ENABLE_VULKAN=OFF
cmake --build build-cpu --parallel
ctest --test-dir build-cpu --output-on-failure
```

Encode your first image:

```sh
build-cpu/cyntc-encode --input albedo.png --channels 4 --output albedo.cntc --backend cpu --preset fast --report-json report.json --decode-preview preview.png
```

On Windows, the executable is `build-cpu/cyntc-encode.exe`. Supply your own input image and create output directories first. Run `--help` for the complete option list.

The bilingual manual is included in the repository. Open [Documentation/Documentation.html](Documentation/Documentation.html#/en/overview) from your local checkout or extracted source archive and keep its complete `DocData/` directory alongside it. Reading requires no server or network connection.

## Vulkan build and integration

<details>
<summary>Build the GPU encoder, runtime, shaders and benchmarks</summary>

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCYNTC_ENABLE_VULKAN=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

CMake fetches Vulkan headers and volk. It detects `slangc` or downloads the official Slang release **2026.23** by default. Override with `CYNTC_SLANGC_PATH` or `CYNTC_SLANG_VERSION`; disable automatic download with `CYNTC_FETCH_SLANG=OFF`. A Vulkan 1.3 loader and compatible driver/device are needed at execution time.

`CYNTC_BUILD_CLI`, `CYNTC_BUILD_TESTS` and `CYNTC_BUILD_BENCH` control optional targets. Use separate CPU and Vulkan build directories. The existing CI defines Windows/Linux CPU jobs and Linux Mesa Lavapipe Vulkan tests; actual extension availability depends on the device.

</details>

For embedding, add the source directory with `add_subdirectory(external/CyNTC)` and link `CyNTC::core`, `CyNTC::encode` or `CyNTC::runtime`. No installed `find_package(CyNTC)` package is currently defined. See the [C++ integration manual](Documentation/Documentation.html#/en/integration).

---

## License

CyNTC uses the [MIT license](LICENSE). Existing copyright and third-party attributions remain applicable.

| Library · source | License · terms | Use / scope |
| --- | --- | --- |
| [nlohmann/json 3.11.3](https://github.com/nlohmann/json/tree/v3.11.3) | [MIT](licenses/nlohmann-json.txt) | Encoder configuration and JSON reports |
| [stb](https://github.com/nothings/stb) | [MIT or public domain](licenses/stb.txt) | Image loading/writing; upstream `master` is selected by CMake |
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
