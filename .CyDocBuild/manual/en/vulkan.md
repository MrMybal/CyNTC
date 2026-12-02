---
id: vulkan
title: Integrate the Vulkan runtime
description: Manage borrowed devices, neural inference and compressed-image reconstruction.
section: API
kind: api
parent: integration
order: 60
revision: 1
---

## Device ownership and capabilities {#device}

Link `CyNTC::runtime` and include `<cyntc/runtime/runtime.hpp>`. Create your Vulkan instance, physical device, logical device, queues and command pools first. Fill `RuntimeCreateInfo` with these handles and the instance/device procedure-address functions, then call `VulkanRuntime::init(info, &error)`.

The runtime borrows `VkInstance` and `VkDevice`. It never owns them. Keep them alive until all GPU assets, pipelines, compressed images and runtime resources have been released. Optional flags (`enable_coop_matrix`, `enable_coop_vector`, `enable_subgroup_size_control`) describe features already enabled when creating the logical device; setting a flag does not enable a Vulkan extension.

Inspect `capabilities()` for FP16, DP4a, cooperative operations and native ASTC support. Pipeline `supportsBackend()` and `resolveBackend()` report usable paths. Use automatic selection unless a specific available path is required.

## Upload and Mode A {#mode-a}

`uploadAsset(asset, transferQueue, commandPool, gpuAsset, apply_denorm, &error)` creates the GPU representation. Check the returned boolean. Initialize `ModeAPipeline`, allocate a descriptor set with `allocateAndUpdateSet`, then record `cmdDispatch` with `ModeADispatchParams`.

Mode A writes into a caller-provided output storage buffer. Set output dimensions, mip level and output stride consistently with the buffer allocation and packed channel count. Cooperative-vector dispatch uses the corresponding descriptor-set variant (`for_coopvec = true`). Manage command-buffer submission and the barriers required before consuming the output.

## Tile and full-texture reconstruction {#tiles}

`TileDecompressor` fuses latent sampling, neural inference and block encoding. Its tile primitive, `cmdDecompressTileToBlocks`, records work into the caller's command buffer. `TileDecompressParams` selects texture/mip, pixel origin, block counts, destination offsets/stride, format override, backend and hint use. Block dimensions depend on the chosen format: 4×4 for BCn and ASTC 4×4, 6×6 for ASTC 6×6.

For Mode C, call `decompressFullTextureToImage(gpuAsset, options, queue, pool, image, &time_ms, &error)`. `FullDecompressOptions` selects a texture, mip range and format/backend overrides. `decompressMipToBlockBuffer` returns host-readable blocks for a selected region, useful when validating ASTC output on a device without ASTC sampling.

Cooperative matrices are optional; ASTC 6×6 uses its dedicated FP16/DP4a path. Format generation and native sampling support are separate capabilities.

## Resource lifetime and synchronization {#lifetime}

The host manages queue ownership, command-buffer use, barriers, destination image layouts and synchronization with rendering. A dedicated asynchronous compute queue is optional and must be integrated with the host's queue-family transfers when needed.

Wait for outstanding work before freeing descriptor sets or resources. Release pipeline/decompressor objects, call `destroyAsset`, `destroyCompressedImage` and `destroyBuffer` for owned runtime allocations, then shut down the runtime before destroying the borrowed device. The public headers and `tests/vulkan/` provide concrete call sequences.
