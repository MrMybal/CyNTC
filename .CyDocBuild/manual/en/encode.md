---
id: encode
title: Encode textures
description: Produce a .cntc asset, a quality report and a decoded preview.
section: Guides
parent: overview
order: 20
revision: 3
---

## Your first asset {#first-asset}

Build the [CPU encoder](doc:build#cpu), then supply a PNG, TGA, HDR or EXR image. From the repository root:

```sh
build-cpu/cyntc-encode --input albedo.png --channels 4 --output albedo.cntc --backend cpu --preset fast --report-json report.json --decode-preview preview.png
```

On Windows, the executable is `build-cpu/cyntc-encode.exe`. Replace `albedo.png` with your own input path. Create output directories beforehand. Successful encoding writes the `.cntc` asset, prints its summary, and optionally writes the JSON metrics and a PNG preview of the first packed texture at mip 0.

Check the process exit code and compare the preview with the source. Training is lossy; quality depends on the image, latent resolution, network profile, quantization and training budget.

## Backend and quality {#quality}

`--backend auto` prefers a usable GPU and falls back to CPU. `gpu` requests the Vulkan encoder; `cpu` explicitly selects the C++ encoder. A CPU-only build cannot provide GPU encoding.

`--preset fast`, `balanced` and `high` choose default budgets of 400, 1200 and 2500 training steps. Use `--steps N` and `--batch N` to override the step count and mini-batch size. The profile defaults to `tiny32`; configurations with more than four total channels automatically select `standard64` when the default tiny profile is used.

## Pack textures and mipmaps {#packing}

Repeat `--input`; place `--channels` immediately after its corresponding input. The combined channel count must stay within 16.

```sh
build/cyntc-encode --input albedo.png --channels 4 --input normal.png --channels 2 --output material.cntc --backend auto --mips 0 --bc7-hints
```

`--channels N` keeps the first N channels of the file, whatever its format: 1 reads red, 2 read red and green. To keep others, name them with `--swizzle` after the input: `--swizzle a` for the alpha, `--swizzle bg` for blue then green. It also sets the channel count.

Use [JSON configuration](doc:configuration#textures) to set per-texture color spaces, target formats and loss weights. `--mips 1` keeps the base level (default); `--mips 0` generates the full supported chain down to 4×4. A positive value limits the number of levels.

## Textures that repeat {#repeat}

Add `--wrap xy` for a texture made to be tiled, such as a floor or a wall; `--wrap x` or `--wrap y` when it repeats along one axis only. The opposite edges are then trained as neighbors: a tiled surface shows no seam, and the border of a virtual texture tile holds the pixels of the opposite edge. In JSON, use `wrap_x` and `wrap_y`; in C++, `EncodeConfig::wrap_x` and `wrap_y`.

Leave the default, `none`, for a texture that is not tiled: its opposite edges have nothing in common. The choice is stored in the file; sample the result with a repeating sampler, or with `CYNTC_ADDRESS_REPEAT` for filtered inline sampling.

## Storage and reports {#reports}

`--latent-format int8|fp16` and `--weight-format int8|fp16` choose latent and weight storage. INT8 is the default. `--bc7-hints` adds optional `BCH7` mode/partition hints, trading file size for BC7 reconstruction work.

The report includes the backend, dimensions, channel/mip counts, training time, container size, effective bits per pixel and quality metrics for FP32 and DP4a CPU decoding. Compression ratios use the configured equivalent target formats. Review those settings before comparing ratios between different material packs.

Run `cyntc-encode --help` for all CLI switches. For failures, follow [troubleshooting](doc:troubleshooting#encoding).
