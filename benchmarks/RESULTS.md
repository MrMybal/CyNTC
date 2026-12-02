# Recorded CyNTC Benchmarks (CyNNL-Powered)

All timings below are measured directly via Vulkan Timestamp Queries (`cyntc-bench`) on two real GPUs in the same system (`CYNTC_VK_DEVICE=NVIDIA` and `CYNTC_VK_DEVICE=AMD`), with both `cynnl::core` / `cynnl::vk` integration and all 4 optimizations active:
1. **1-Pass Fused Multi-Output PBR** (`1..4` logical textures encoded in parallel from 1 MLP evaluation)
2. **`ASTC 6×6 CoopMat`** (`2×2` super-blocks = 144 pixels = 9 exact `16×16` tiles, 32/32 Step-1 occupancy, 2× `MatB` weight reuse in registers)
3. **Dynamic Upscaling** (`1K .cntc → 2K/4K` with sub-Nyquist positional encoding & automatic `BCH7` hint bypass)
4. **Preset `Compact` (`GameBalanced`) + clean-room MIT LZ77 chunk compression**

---

## 1. Preset `Compact` (`GameBalanced`) — 2K (`2048×2048`) Bitrate & Quality (RTX 3090 GPU Encoder)

| Workload | Profile | Size (raw / LZ77) | Effective bpp | Ratio vs Desktop BCn | Ratio vs ARM ASTC 4×4 | Encode Time (RTX 3090) | PSNR FP32 / DP4a (SSIM) |
|---|---|---:|---:|---:|---:|---:|---:|
| **2K RGBA** (4 ch) | `Tiny32 Compact` | 547.6 KB / 547.5 KB | **1.07 bpp** | **7.48×** *(vs BC7 8 bpp)* | **7.48×** *(vs ASTC 4×4)* | **1.42 s** | **49.88 dB** / **49.10 dB** (`0.99`) |
| **2K PBR 3-Map** (9 ch: Albedo BC7 + Normal BC5 + ORM BC1) | `Standard64 Compact` | 1224.7 KB / 1224.5 KB | **2.39 bpp** | **8.36×** *(vs 20 bpp)* | **10.03×** *(vs 24 bpp)* | **3.56 s** | **51.88 dB** / **50.45 dB** (`1.00`) |

---

## 2. NVIDIA GeForce RTX 3090 (Dedicated Async Compute, `CoopMat` + `CoopVec InferencingOptimal` + `HW-AtomicF32`)

### Mode A — Fullscreen `Inference on Sample` (ms/frame, `cynnlMlpEvalFp16` / `Dp4a` / `CoopVec`)

| Profile | Resolution | `FP16` | `DP4a` | `CoopVec (RowMajor)` | **`CoopVec (InferencingOptimal)`** | Speedup (`InfOpt` vs `RowMajor` / `FP16`) |
|---|---|---:|---:|---:|---:|---:|
| **`Tiny32`** (4 ch) | **1440p** (2560×1440) | 20.58 ms | 17.96 ms | 2.11 ms | **1.94 ms** | **1.09×** / **10.6×** |
| **`Tiny32`** (4 ch) | **4K** (3840×2160) | 46.50 ms | 40.42 ms | 4.85 ms | **4.52 ms** | **1.07×** / **10.3×** |
| **`Standard64`** (9 ch) | **1440p** (2560×1440) | 143.22 ms | 38.17 ms | 4.48 ms | **4.31 ms** | **1.04×** / **33.2×** |
| **`Standard64`** (9 ch) | **4K** (3840×2160) | 322.00 ms | 86.37 ms | 10.20 ms | **9.75 ms** | **1.05×** / **33.0×** |

### Mode B — SVT Tile Decompression (µs/tile, +4 px border, Dedicated Async Compute)

| Profile | Tile (Physical) | Backend | `BC1` | `BC5` | `BC7 (hints)` | `ASTC 4×4` | **`ASTC 6×6`** |
|---|---|---|---:|---:|---:|---:|---:|
| **`Tiny32`** | `128×128` (`136×136`) | `DP4a` | 127.9 µs | 127.3 µs | 135.2 µs | 136.4 µs | 384.7 µs |
| **`Tiny32`** | `128×128` (`136×136`) | **`CoopMat`** | **59.7 µs** | **56.1 µs** | **65.5 µs** | **68.5 µs** | **105.0 µs** *(3.66×)* |
| **`Tiny32`** | `256×256` (`264×264`) | `DP4a` | 454.4 µs | 447.4 µs | 471.8 µs | 474.9 µs | 1282.0 µs |
| **`Tiny32`** | `256×256` (`264×264`) | **`CoopMat`** | **160.6 µs** | **154.8 µs** | **178.9 µs** | **189.7 µs** | **209.8 µs** *(6.11×)* |
| **`Standard64`** | `128×128` (`136×136`) | `DP4a` | 359.5 µs | 358.1 µs | 366.7 µs | 367.8 µs | 1099.9 µs |
| **`Standard64`** | `128×128` (`136×136`) | **`CoopMat`** | **100.7 µs** | **96.2 µs** | **105.0 µs** | **108.9 µs** | **187.1 µs** *(5.88×)* |
| **`Standard64`** | `256×256` (`264×264`) | `DP4a` | 1487.5 µs | 1490.3 µs | 1489.6 µs | 1509.7 µs | 3819.7 µs |
| **`Standard64`** | `256×256` (`264×264`) | **`CoopMat`** | **285.1 µs** | **280.9 µs** | **292.8 µs** | **306.4 µs** | **380.7 µs** *(10.03×)* |

#### Mode B — Fused 1-Pass PBR 3-Map (`Albedo BC7 + Normal BC5 + ORM BC1`, `Standard64 CoopMat`)

| Tile Size | 3 Separate Passes | **1-Pass Fused Multi-Output** | Speedup |
|---|---:|---:|---:|
| `128×128` (+4 px) | 301.84 µs | **117.65 µs** | **2.57×** |
| `256×256` (+4 px) | 857.99 µs | **326.25 µs** | **2.63×** |

### Mode C — Full VRAM 2K/4K (`6 mips`) & Dynamic Upscale (Dedicated Async Compute)

| Workload | Backend | Timing | Throughput / Speedup |
|---|---|---:|---:|
| **`Tiny32` 4K** (3840×2160, 6 mips = 11.06 MPix) | `CoopMat` | BC1 **26.05 ms** · BC5 **24.17 ms** · BC7 **26.79 ms** | **412.7 – 457.4 MPix/s** |
| **`Standard64` 4K** (3840×2160, 6 mips) | `CoopMat` | BC1 **46.92 ms** · BC5 **46.79 ms** · BC7 **49.68 ms** | **222.5 – 236.3 MPix/s** |
| **PBR 3-Map 2K** (2048², 6 mips, Albedo+Normal+ORM) | `CoopMat` | **29.19 ms** *(1-Pass)* vs 74.04 ms *(3-Pass)* | **2.54× speedup** |
| **PBR 3-Map 4K** (3840×2160, 6 mips, 33.2 MPix total) | `CoopMat` | **53.57 ms** *(1-Pass)* vs 142.07 ms *(3-Pass)* | **2.65× speedup** (**619 MPix/s**) |
| **Dynamic Upscale `1K .cntc → BC7`** (`Tiny32`) | `CoopMat` | `2K` (6 mips): **13.74 ms** · `4K` (6 mips): **55.02 ms** | Zero `BCH7` artifacts (`41.6 dB` 2×) |

---

## 3. AMD Radeon(TM) Graphics (Ryzen 9 7900X 2-CU iGPU, Dedicated Async Compute, `CoopMat` Wave32)

*Measured in automatic iGPU TDR-safe mode (`<= 512²` Mode A, `128²` SVT tiles, `1K` Mode C).*

| Benchmark | `FP16` / `DP4a` / 3-Pass | **`CoopMat` / 1-Pass Fused** | Speedup |
|---|---:|---:|---:|
| **Mode A `512×512`** (`Tiny32` / `Std64`) | `FP16`: 71.75 ms / 268.20 ms | `DP4a`: **25.79 ms** / **56.40 ms** | **2.78×** / **4.76×** |
| **Mode B `128²+4px` `Tiny32`** (`BC1 / BC5 / BC7 / ASTC4 / ASTC6`) | `DP4a`: 2.01 / 2.16 / 2.45 / 2.46 / 9.99 ms | `CoopMat`: **1.24 / 1.34 / 2.22 / 1.34 / 2.72 ms** | **1.6× – 3.67×** |
| **Mode B `128²+4px` `Std64`** (`BC1 / BC5 / BC7 / ASTC4 / ASTC6`) | `DP4a`: 5.41 / 5.07 / 5.78 / 5.20 / 23.24 ms | `CoopMat`: **3.52 / 2.70 / 3.80 / 2.51 / 6.01 ms** | **1.5× – 3.87×** |
| **Mode B PBR 3-Map `128²+4px`** (`Std64 CoopMat`) | 3-Pass: 9.83 ms | **1-Pass Fused: 3.58 ms** | **2.75×** |
| **Mode C Full VRAM `1K`** (`1024²`, 6 mips, `Tiny32` / `Std64`) | — | `BC1/BC5/BC7`: **106/104/154 ms** (`Tiny32`) · **205/201/282 ms** (`Std64`) | — |
| **Mode C PBR 3-Map `1K`** (`1024²`, 6 mips, `Std64 CoopMat`) | 3-Pass: 704.8 ms | **1-Pass Fused: 307.9 ms** | **2.29×** |
| **Dynamic Upscale `512 → 1K BC7`** (`Tiny32 CoopMat`) | — | **161.3 ms** (`6 mips`) | Verified `41.60 dB` (2×) |
