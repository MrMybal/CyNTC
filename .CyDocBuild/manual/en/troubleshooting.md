---
id: troubleshooting
title: Troubleshooting
description: Diagnose compiler setup, missing GPU support, input errors and quality issues.
section: Guides
parent: overview
order: 70
revision: 1
---

## Configuration or compilation fails {#build-errors}

If Ninja cannot find a C++ compiler on Windows, open an x64 Visual Studio developer shell and configure a fresh build directory. Check that the selected compiler supports C++20 and CMake is at least 3.24.

If a dependency download fails, check access to the named upstream URL and retry configuration. For `slangc`, provide `-DCYNTC_SLANGC_PATH=/path/to/slangc` or leave automatic downloading enabled. CPU-only builds avoid the shader toolchain entirely.

Do not reuse one CMake cache for several generators or compiler environments. Keep [CPU and Vulkan directories](doc:build#cpu) distinct.

## Encoding fails or selects the CPU {#encoding}

Run with `--backend cpu` to isolate input/encoder problems from GPU initialization. With `auto`, CPU selection can mean that GPU encoding was not compiled or no usable Vulkan 1.3 device was found. An explicit `gpu` request should be used only with a GPU-enabled build and a compatible driver.

Check input paths relative to the working directory, image dimensions, per-input channel counts and the 16-channel combined limit. Create output folders first and read the encoder's error message. With JSON, place `--config` before command-line overrides.

If preview or report output is missing, verify those destination paths separately. Inspect both the exit code and requested output files; an encoded container alone does not prove that every optional output was written.

## Quality or speed is unexpected {#quality}

Compare the correct packed texture's channels and color space. A normal map should not be treated as ordinary sRGB color. Try a larger training budget, another profile or FP16 storage, then compare the reported quality and file size. For more than four channels, inspect the selected profile and loss weights.

Measure the backend and workload you intend to ship. Tile dimensions include borders, mip count changes total work, and GPU extensions affect available paths. Repository [benchmark results](https://github.com/MrMybal/CyNTC/blob/main/benchmarks/RESULTS.md) describe their own recorded workload; they are not performance promises for another device.

## Vulkan reconstruction fails {#runtime}

Check the result/error from initialization, asset upload and reconstruction. Verify that optional features were enabled on the logical device, the requested format is supported for its intended use, and resources remain alive until GPU work completes. Review buffer sizes, block dimensions and synchronization in the host integration.

For an unsupported cooperative path, use automatic selection or an available FP16/DP4a backend. ASTC generation can be checked using host-readable blocks even when the device cannot sample ASTC natively. See [Vulkan integration](doc:vulkan#tiles).
