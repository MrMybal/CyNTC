---
id: overview
title: CyNTC
description: Neural texture compression for C++ applications and rendering engines.
section: Guides
order: 0
revision: 1
---

## What CyNTC does {#purpose}

CyNTC 0.1.0 encodes textures into a `.cntc` container containing latent grids and a small multilayer perceptron (MLP). It packs one or more textures, with a combined total of 1–16 channels, into a shared neural representation. Mipmaps, quantized weights and optional BC7 hints travel with the asset.

The encoder is written in C++20. CPU encoding and reference decoding work without Vulkan, Python, PyTorch or CUDA. The optional GPU encoder uses Vulkan 1.3 compute and Slang automatic differentiation.

## Choose a workflow {#workflows}

| Goal | Start here |
| --- | --- |
| Build the encoder without a GPU | [CPU-only build](doc:build#cpu) |
| Convert an image into a neural asset | [Encode a texture](doc:encode#first-asset) |
| Pack material textures and choose their formats | [Configuration](doc:configuration#textures) |
| Call the encoder from C++ | [Library integration](doc:integration#encode-memory) |
| Read a container or decode on the CPU | [Container and decoding](doc:container#load) |
| Decode in a Vulkan engine | [Vulkan integration](doc:vulkan#device) |

## GPU execution modes {#modes}

- **Mode A:** evaluates the neural representation into an output buffer. Backends include FP16, INT8 dot products (DP4a) and optional NVIDIA cooperative vectors.
- **Mode B:** reconstructs a virtual-texture tile and encodes its output blocks in one compute pass. The host integrates those blocks into its physical page cache.
- **Mode C:** reconstructs a complete texture, including selected mip levels, into a native compressed Vulkan image.

Modes B/C support BCn and ASTC paths. Cooperative matrices accelerate supported configurations. Hardware extensions and native ASTC sampling vary by device; query capabilities and select an available backend.

```diagram
{"type":"flow","title":"Texture workflow","description":"Encode source images once, then decode the neural asset using the CPU or Vulkan.","nodes":[{"id":"images","label":"Source textures","x":0,"y":0},{"id":"encode","label":"CPU / GPU encoder","x":240,"y":0},{"id":"asset","label":".cntc asset","x":480,"y":0},{"id":"decode","label":"CPU / Vulkan decoder","x":720,"y":0}],"edges":[{"from":"images","to":"encode"},{"from":"encode","to":"asset"},{"from":"asset","to":"decode"}]}
```

## Components and license {#components}

`CyNTC::core` provides container I/O, CPU decoding and metrics. `CyNTC::encode` adds training and image I/O. `CyNTC::runtime` adds the optional Vulkan runtime. The `cyntc-encode` executable exposes offline encoding.

CyNTC uses the MIT license. Third-party components retain their own licenses; see the repository's [license inventory](https://github.com/MrMybal/CyNTC/blob/main/THIRD_PARTY_NOTICES.md). This manual uses CyDoc library 0.2.0 under the [MIT license](https://github.com/MrMybal/CyDoc/blob/main/LICENSE). Its notice is included in the manual's `DocData/assets/notices/` folder.
