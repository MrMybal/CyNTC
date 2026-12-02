---
id: integration
title: Integrate the C++ library
description: Link the public CMake targets and encode textures from memory.
section: API
kind: api
order: 40
revision: 1
---

## CMake integration {#cmake}

Add the CyNTC source tree to your project, then link the target matching your task:

```cmake
set(CYNTC_ENABLE_VULKAN OFF CACHE BOOL "" FORCE)
set(CYNTC_BUILD_CLI OFF CACHE BOOL "" FORCE)
set(CYNTC_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(CYNTC_BUILD_BENCH OFF CACHE BOOL "" FORCE)
add_subdirectory(external/CyNTC)
target_link_libraries(my_app PRIVATE CyNTC::encode)
target_compile_features(my_app PRIVATE cxx_std_20)
```

`CyNTC::core` provides container handling and reference decoding. `CyNTC::encode` links the core and adds encoding/image I/O. With Vulkan enabled, `CyNTC::runtime` provides GPU reconstruction. These are build-tree aliases; the current project does not define an installed `find_package(CyNTC)` package.

## Encode an in-memory image {#encode-memory}

Include `<cyntc/encode/encoder.hpp>`. `FloatImage` stores interleaved floats in `[y * width + x][channel]` order. Provide one `InputTextureSpec` for each corresponding image, with the desired channel count and color space.

```cpp
#include <cyntc/encode/encoder.hpp>
#include <stdexcept>

cyntc::FloatImage image;
image.width = image.height = 16;
image.channels = 4;
image.pixels.resize(16 * 16 * 4, 0.5f);

cyntc::EncodeConfig config;
config.backend = cyntc::EncodeBackend::Cpu;
config.preset = cyntc::QualityPreset::Fast;
config.textures.emplace_back();
config.textures[0].channel_count = 4;
config.textures[0].color_space = cyntc::ColorSpace::Linear;

cyntc::CntcAsset asset;
const auto report = cyntc::encodeTextures(config, {image}, asset);
if (!report.ok) throw std::runtime_error(report.error);
const auto saved = cyntc::saveAssetToFile(asset, "example.cntc");
if (!saved) throw std::runtime_error(saved.error);
```

To load files instead, fill `config.textures[i].file_path` and call `encodeFromFiles(config, asset, outputPath)`. An empty output path keeps the encoded result in memory.

## Public encoder API {#api}

| Function / type | Contract |
| --- | --- |
| `isGpuEncoderAvailable(std::string*)` | Reports whether a usable GPU training backend is available; optionally returns the device name |
| `encodeTextures(config, images, out_asset)` | Encodes in-memory inputs; inspect `EncodeReport::ok` and `error` |
| `encodeFromFiles(config, out_asset, output_path)` | Loads configured images, encodes, and optionally writes the asset |
| `EncodeReport` | Backend, timing, size and quality metrics; exposes `toJsonString()` and `toHumanSummary()` |
| `encodeTextureCluster(config, materials, out_assets)` | Jointly trains a shared MLP for several materials |

The definitions in `<cyntc/encode/config.hpp>` and `<cyntc/encode/encoder.hpp>` are the public contract. See [container decoding](doc:container#decode) and [Vulkan integration](doc:vulkan#device) for consuming the result.
