# CyNTC integration guide for coding assistants

CyNTC 0.1.0 is a C++20 neural texture compression library with an optional Vulkan 1.3 and Slang backend. Public headers live in `include/cyntc/`. Read `README.md`, `CMakeLists.txt` and the relevant headers before changing an integration. The human manual is `Documentation.html` beside this file; its routes are `#/en/<page-id>/<anchor>` and `#/fr/<page-id>/<anchor>`.

## Human documentation

- `overview`: library structure and execution modes.
- `build`: CPU-only and Vulkan builds and CMake options.
- `encode`: CLI encoding, reports and previews.
- `configuration`: JSON settings and texture packing.
- `integration`: CMake targets and in-memory encoding.
- `container`: container I/O, CPU decoding and shared MLPs.
- `vulkan`: device ownership, Mode A and tile/full-texture decoding.
- `troubleshooting`: common build and encoding failures.

## Build and validate the application

```sh
cmake -S . -B build-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DCYNTC_ENABLE_VULKAN=OFF
cmake --build build-cpu --parallel
ctest --test-dir build-cpu --output-on-failure
```

For GPU features, configure a separate `build` directory with `CYNTC_ENABLE_VULKAN=ON`; Slang is detected or downloaded by CMake. Use an x64 MSVC developer environment on Windows. Do not mix CPU-only and GPU build directories.

## Integration constraints

Link `CyNTC::core` for container/CPU decoding, `CyNTC::encode` for training, and `CyNTC::runtime` for GPU decoding. The aliases are provided by `add_subdirectory`; no installed `find_package(CyNTC)` export is currently defined. `VulkanRuntime` borrows the instance and device. Enable optional features on the actual device before setting their `RuntimeCreateInfo` flags. Keep the device alive until all runtime resources have been destroyed.

Inspect result objects (`IoResult`, `EncodeReport`, `ClusterEncodeReport`) before consuming output. Keep packed texture channel ranges, mip metadata and `mlp_id` references consistent. Queue synchronization, image layout transitions and resource lifetimes belong to the host application.

## Documentation sources

The repository's `.CyDocBuild/README.md` describes generation with the pinned CyDoc library 0.2.0. Edit bilingual Markdown inputs and regenerate. Keep maintenance records outside the human manual. Preserve third-party license notices.
