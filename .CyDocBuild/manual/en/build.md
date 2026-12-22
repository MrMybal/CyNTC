---
id: build
title: Build CyNTC
description: Build the CPU encoder or enable Vulkan and Slang.
section: Guides
parent: overview
order: 10
revision: 2
---

## Requirements {#requirements}

Use CMake 3.24+, Ninja, Git and a C++20 compiler. On Windows, run from an x64 Visual Studio developer shell. CMake downloads dependencies from their upstream repositories during the first configuration, so that step needs network access or a prepared dependency cache.

```sh
git clone https://github.com/MrMybal/CyNTC.git
cd CyNTC
```

## CPU-only build {#cpu}

```sh
cmake -S . -B build-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DCYNTC_ENABLE_VULKAN=OFF
cmake --build build-cpu --parallel
ctest --test-dir build-cpu --output-on-failure
```

This creates `cyntc-encode` and `cyntc-tests-cpu` in `build-cpu/` (`.exe` on Windows). Run `build-cpu/cyntc-encode --help` to display encoder options. No Vulkan loader, driver or Slang compiler is needed for this configuration.

## Vulkan build {#gpu}

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCYNTC_ENABLE_VULKAN=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

The GPU runtime requires a usable Vulkan 1.3 device and loader at execution time. CMake fetches Vulkan headers and volk. It finds `slangc` on the system or downloads the official Slang release selected by `CYNTC_SLANG_VERSION` (default `2026.23`). Shader compilation is part of the build. Optional cooperative operations require compatible extensions and enabled device features.

## CMake options {#options}

| Option | Default | Effect |
| --- | --- | --- |
| `CYNTC_ENABLE_VULKAN` | `ON` | Build GPU encoding, runtime and shaders |
| `CYNTC_FETCH_SLANG` | `ON` | Download Slang when not found |
| `CYNTC_SLANGC_PATH` | Empty | Explicit path to `slangc` |
| `CYNTC_SLANG_VERSION` | `2026.23` | Slang release used for automatic download |
| `CYNTC_BUILD_CLI` | `ON` | Build `cyntc-encode` |
| `CYNTC_BUILD_TESTS` | `ON` | Build CPU tests and optional Vulkan tests |
| `CYNTC_BUILD_BENCH` | `ON` | Build `cyntc-bench` when Vulkan is enabled |
| `CYNTC_BUILD_IMAGE_CODECS` | `ON` | Compile stb and TinyEXR; `OFF` when your program already defines them |

Use separate output directories for CPU and Vulkan builds. Applications embedding CyNTC can disable its CLI, tests and benchmarks before adding its CMake subdirectory. Continue with [library integration](doc:integration#cmake).
