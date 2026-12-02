# CyNTC 0.1.0

This source snapshot uses the version declared in `CMakeLists.txt`. It is distributed as source; no binary release is linked from the README and no stability designation is established by this version number.

## Included capabilities

- C++20 CPU encoder and reference decoder, with optional Vulkan 1.3/Slang GPU encoding.
- `.cntc` containers with 1–16 combined channels, mipmaps, INT8/FP16 storage, CRC32 and optional BC7 hints.
- Vulkan Mode A inference, Mode B tile reconstruction and Mode C full-image reconstruction.
- BCn/ASTC reconstruction paths, optional cooperative vectors/matrices and shared MLP cluster training.
- CLI image encoding, reports/previews, CPU/Vulkan tests and GPU benchmarks.
- Complete English/French offline manual generated with CyDoc library 0.2.0.

## Limitations

- Cooperative operations and native compressed-format sampling depend on enabled device features and format support.
- ASTC 6×6 reconstruction uses the FP16/DP4a path; cooperative-matrix acceleration is not used for that format.
- Integrations must manage Vulkan device ownership, synchronization and resource lifetimes.
- CMake exposes build-tree aliases; there is no installed `find_package(CyNTC)` export.
- Cluster training is exposed through the C++ API, not a dedicated CLI command.
- The JSON loader accepts a subset of the full C++ configuration; see the manual for supported fields.
- `stb` currently follows upstream `master`, so a new configure may fetch a different revision.

Recorded performance data is preserved in [benchmarks/RESULTS.md](benchmarks/RESULTS.md). It describes its listed workload and hardware, rather than a guarantee for other systems.

This snapshot does not contain a separate confirmed-bug list. Consult or report issues in the [issue tracker](https://github.com/MrMybal/CyNTC/issues).
