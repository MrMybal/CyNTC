# CyNTC 0.1.0

This source snapshot uses the version declared in `CMakeLists.txt`. It is distributed as source; no binary release is linked from the README and no stability designation is established by this version number.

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
- Integrations must manage Vulkan device ownership, synchronization and resource lifetimes.
- CMake exposes build-tree aliases; there is no installed `find_package(CyNTC)` export.
- Cluster training is exposed through the C++ API, not a dedicated CLI command.
- The JSON loader accepts a subset of the full C++ configuration; see the manual for supported fields.

Recorded performance data is preserved in [benchmarks/RESULTS.md](benchmarks/RESULTS.md). It describes its listed workload and hardware, rather than a guarantee for other systems.

This snapshot does not contain a separate confirmed-bug list. Consult or report issues in the [issue tracker](https://github.com/MrMybal/CyNTC/issues).
