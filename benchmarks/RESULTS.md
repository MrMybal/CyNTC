# Recorded CyNTC benchmarks

These measurements were retained from the project's initial README. They describe the listed RTX 3090 workloads and configurations; results vary with hardware, drivers, data and settings. Run `cyntc-bench` from a Vulkan build to measure your own device.

## Final Benchmark Report (NVIDIA GeForce RTX 3090, Dedicated Async Compute Queue)

### 1. Compression & Quality (512×512, 4 mips, with optional `BCH7` hints)

| Case | Size / bpp | Ratio vs BC7 / ASTC 4×4 | Encode Time (RTX 3090) | PSNR / SSIM (FP32) | PSNR / SSIM (DP4a INT8) |
|---|---:|---:|---:|---:|---:|
| **RGBA 4ch** (`Tiny32`) | 117.6 KB (**3.59 bpp**) | **2.97×** *(3.65× w/o hints)* | 1.18 s | **44.86 dB** / 0.9870 | **43.46 dB** / 0.9815 |
| **PBR 8ch** (`Standard64`) | 215.8 KB (**6.58 bpp**) | **3.24×** *(3.61× w/o hints)* | 2.68 s | **46.21 dB** / 0.9916 | **45.08 dB** / 0.9877 |

### 2. Mode A — Fullscreen `Inference on Sample` (ms/frame)

| Profile | Resolution | `FP16` | `DP4a` | **`VK_NV_cooperative_vector`** | Speedup (`CoopVec` vs `FP16`) |
|---|---|---:|---:|---:|---:|
| **`Tiny32`** (4ch) | **1440p** (2560×1440) | 9.82 ms | 7.99 ms | **0.70 ms** | **14.0×** |
| **`Tiny32`** (4ch) | **4K** (3840×2160) | 22.39 ms | 16.43 ms | **1.69 ms** | **13.2×** |
| **`Standard64`** (8ch) | **1440p** (2560×1440) | 125.98 ms | 21.02 ms | **1.74 ms** | **72.4×** |
| **`Standard64`** (8ch) | **4K** (3840×2160) | 282.93 ms | 47.34 ms | **4.13 ms** | **68.5×** |

### 3. Mode B — SVT Virtual Texture Tile Decompression (µs/tile, +4 px border, Dedicated Async Compute)

| Profile | Tile (Physical) | Backend | `BC1` | `BC5` | `BC7 (hints)` | `ASTC 4×4` | `ASTC 6×6` |
|---|---|---|---:|---:|---:|---:|---:|
| **`Tiny32`** | `128×128` (`136×136`) | `DP4a` | 104.6 µs | 102.1 µs | 127.2 µs | 110.8 µs | 172.7 µs |
| **`Tiny32`** | `128×128` (`136×136`) | **`CoopMat`** | **53.0 µs** | **46.5 µs** | **65.0 µs** | **60.7 µs** | — |
| **`Tiny32`** | `256×256` (`264×264`) | `DP4a` | 320.3 µs | 317.8 µs | 387.9 µs | 359.3 µs | 493.1 µs |
| **`Tiny32`** | `256×256` (`264×264`) | **`CoopMat`** | **134.5 µs** | **125.3 µs** | **168.0 µs** | **178.8 µs** | — |
| **`Standard64`** | `128×128` (`136×136`) | `DP4a` | 296.0 µs | 281.6 µs | 308.6 µs | 293.1 µs | 477.4 µs |
| **`Standard64`** | `128×128` (`136×136`) | **`CoopMat`** | **83.0 µs** | **77.1 µs** | **95.8 µs** | **91.3 µs** | — |
| **`Standard64`** | `256×256` (`264×264`) | `DP4a` | 936.7 µs | 928.4 µs | 1001.7 µs | 979.3 µs | 1707.7 µs |
| **`Standard64`** | `256×256` (`264×264`) | **`CoopMat`** | **233.1 µs** | **222.3 µs** | **253.7 µs** | **272.8 µs** | — |

### 4. Mode C — Full VRAM 4K (`3840×2160`, 6 mips = `11.06 MPixels`, Dedicated Async Compute)

| Profile | Backend | `NTC → BC1` | `NTC → BC5` | `NTC → BC7` |
|---|---|---:|---:|---:|
| **`Tiny32`** | `DP4a` | 58.52 ms (188.9 MPix/s) | 56.22 ms (196.7 MPix/s) | 76.60 ms (144.3 MPix/s) |
| **`Tiny32`** | **`CoopMat`** | **20.44 ms (541.0 MPix/s)** | **19.61 ms (563.8 MPix/s)** | **32.49 ms (340.3 MPix/s)** |
| **`Standard64`** | `DP4a` | 173.48 ms (63.7 MPix/s) | 169.02 ms (65.4 MPix/s) | 166.75 ms (66.3 MPix/s) |
| **`Standard64`** | **`CoopMat`** | **38.91 ms (284.2 MPix/s)** | **38.90 ms (284.2 MPix/s)** | **40.61 ms (272.3 MPix/s)** |
