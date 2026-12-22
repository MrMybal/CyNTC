---
id: container
title: Containers and CPU decoding
description: Load neural assets, decode pixels and work with shared MLP references.
section: API
kind: api
parent: integration
order: 50
revision: 3
---

## Load and validate an asset {#load}

Use `<cyntc/core/container.hpp>` for disk and memory I/O. `IoResult` contains `ok` and an explanatory `error`, and converts explicitly to `bool`.

```cpp
#include <cyntc/core/container.hpp>
#include <cyntc/core/decoder_cpu.hpp>
#include <stdexcept>

cyntc::CntcAsset asset;
const auto loaded = cyntc::loadAssetFromFile("material.cntc", asset);
if (!loaded) throw std::runtime_error(loaded.error);
const auto pixels = cyntc::decodeMipCpu(
    asset, 0, cyntc::CpuDecodePrecision::Float32, true);
```

`serializeAsset(asset, bytes)` and `deserializeAsset(data, size, asset)` handle memory buffers. `validateAsset(asset)` checks an in-memory asset. Loading, saving and upload refuse sizes and offsets out of bounds and values that are not finite. The container loader checks its format and CRC32 integrity; CRC32 is an integrity checksum, not authentication for untrusted data.

`saveAssetToFile` writes a temporary file beside the target, then renames it: if the disk is full or the program stops, the previous file is still whole. On Windows, a file held open by another program cannot be replaced; the save then returns an error.

## Decode pixels and mip levels {#decode}

`decodeMipCpu` returns interleaved floats with `asset.header.num_channels` values per pixel. Use each texture's `first_channel` and `channel_count` to extract its range. Choose a valid mip index below `asset.header.num_mips`.

`decodePixelCpu(asset, mip, u, v, out, precision, apply_denorm)` evaluates one pixel. Allocate at least `num_channels` floats for `out`; use pixel-center normalized UV coordinates. `apply_denorm` restores the stored per-texture scale/bias.

`CpuDecodePrecision::Float32` is the dequantized reference; `Float16` models half-precision computation; `Int8Dp4a` models quantized dot products. They serve different precision comparisons and need not produce identical floats.

## Container contents {#layout}

`CntcAsset` contains the file header, packed texture descriptors, mip/grid metadata, MLP headers and payload, latent data and optional chunks. `findMlp(mlp_id)` looks up the model referenced by an asset. `effectiveBpp()`, `equivalentDesktopBpp()` and `equivalentArmBpp()` expose size comparisons.

Use the serializer instead of writing raw C++ object memory. Preserve optional chunks and the MLP/channel metadata when transforming assets. `BCH7` is an optional BC7 reconstruction hint chunk; it is not required for basic neural decoding.

## Format versions {#versions}

`grid_header.flags` (`cyntc::GridFlags`) records how the latent grids are read: the network was trained with these rules, so every decoder follows them. The encoder writes format 2.0. Files of format 1.x are still read, with the rules they were trained with, and `serializeAsset` saves such an asset in format 1.1 again. Readers older than CyNTC 0.3.0 refuse format 2.0 files.

`kGridFlagWrapX` and `kGridFlagWrapY` mark an axis along which the texture [repeats](doc:encode#repeat). Do not change the flags of an encoded asset: encode the texture again.

## Shared MLP clusters {#cluster}

`encodeTextureCluster` accepts a vector of materials, each containing its input `FloatImage` vector. It jointly trains one MLP identified by `config.mlp_id`, with private latent grids per material, and returns separate `CntcAsset` values.

Check `ClusterEncodeReport::ok`, `error` and the per-asset reports. The shared model relationship must be preserved during integration; joint training alone does not establish that a host has deduplicated model memory or storage. The CLI currently exposes individual texture-pack encoding; use the C++ API for cluster training.
