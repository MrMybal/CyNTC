---
id: configuration
title: Configure a material pack
description: Choose per-texture channels, color spaces and encoding settings in JSON.
section: Guides
parent: encode
order: 30
revision: 3
---

## Texture configuration {#textures}

Save the following as `material.json`. Input paths are resolved from the process working directory, so run from the folder containing the referenced images or use absolute paths.

```json
{
  "backend": "auto",
  "preset": "balanced",
  "profile": "standard64",
  "max_mips": 0,
  "generate_bc7_hints": true,
  "textures": [
    { "name": "albedo", "path": "albedo.png", "channels": 4, "color_space": "sRGB", "desktop_format": "BC7", "arm_format": "ASTC_4x4", "loss_weight": 1.0 },
    { "name": "normal", "path": "normal.png", "channels": 2, "color_space": "NormalXY", "desktop_format": "BC5", "arm_format": "ASTC_4x4", "loss_weight": 1.0 }
  ]
}
```

```sh
build/cyntc-encode --config material.json --output material.cntc
```

Each source contributes 1–4 channels: the first `channels` of the file, or those named by `"swizzle"`, one letter among `r`, `g`, `b` and `a` per channel. For example `"channels": 1, "swizzle": "b"` reads the metalness of a packed ORM map. Packed inputs must have compatible dimensions and a combined total of 1–16 channels. The CLI processes arguments in order; a later `--config` can replace previously specified settings or textures. Put `--config` first, then apply command-line overrides.

## Color and target formats {#formats}

Use `sRGB` for color, `Linear` for linear data, `NormalXY` for two-channel normals and `HDR_Log` for the HDR transform. Desktop format names include `BC1`, `BC3`, `BC4`, `BC5`, `BC6H`, `BC7` and `None`. ARM targets include `ASTC_4x4`, `ASTC_6x6` and `None`.

`HDR_Log` textures hold values above 1, which only `BC6H` stores: set `desktop_format` to `BC6H` and `arm_format` to `None`, or both to `None` for direct sampling. The encoder refuses the other combinations, and so do Modes B and C at run time. The defaults, `BC7` and `ASTC_4x4`, are therefore refused for `HDR_Log`.

These settings describe the packed textures and intended reconstruction formats. They do not prove that the current GPU can sample every format. Query hardware support before creating or sampling a compressed image.

## Network and training settings {#training}

| JSON fields | Meaning |
| --- | --- |
| `latent_format`, `weight_format` | `int8` or `fp16` storage |
| `grid0_channels`, `grid1_channels` | Latent feature counts; use multiples of four within the supported 4–16 range |
| `grid0_scale_log2`, `grid1_scale_log2` | Latent grid downscale powers; defaults 2 and 4 |
| `pos_encoding_dims` | Positional features, 8 or 16 |
| `wrap_x`, `wrap_y` | `true` when the texture [repeats](doc:encode#repeat) along that axis; default `false` |
| `num_steps`, `batch_size` | Explicit budgets; zero selects preset defaults |
| `lr_latent`, `lr_mlp` | Latent and MLP learning rates |
| `seed` | Training seed; default 1337 |
| `mlp_id` | MLP reference stored in the container |

The C++ `EncodeConfig` additionally exposes `cpu_threads`, `verbose`, `generate_mipmaps`, `activation` and `qat_start_fraction`; the current JSON loader does not import these fields. Consult `include/cyntc/encode/config.hpp` for the complete public structure. Use the [cluster C++ API](doc:container#cluster) for jointly trained shared MLPs.
