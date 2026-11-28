# `mxfp4_tc` — SM 7.5 Blackwell MXFP4 & NVFP4 (`E2M1`) Tensor Core Emulation

## Overview

`carbons_kernels.mxfp4_tc` brings **OCP / Blackwell MXFP4** (`E2M1` + per-32 `E8M0` power-of-two block scales) and **Blackwell NVFP4** (`E2M1` + per-16 `E4M3FN` block scales + FP32 `global_scale`) onto **NVIDIA Turing (`sm_75`)** GPUs via two head-to-head Tensor Core execution paths:

1. **Path A — Lossless FP16 Tensor Core (`mode="hmma"`, `HMMA.1688.F32`):**
   - Every 4-bit `E2M1` value (`±{0, 0.5, 1, 1.5, 2, 3, 4, 6}`) has an exact IEEE `FP16` representation whose low byte is `0x00` (`0x0000, 0x3800, 0x3C00, 0x3E00, 0x4000, 0x4200, 0x4400, 0x4600`).
   - Packed bytes unpack directly in registers via 1-cycle `prmt.b32` byte-crossbar lookups, feed `ldmatrix.sync.aligned.m8n8` (`LDSM`) + `mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32`, and apply `E8M0` / `E4M3FN` block scales in FP32 accumulation.
   - Supports `FP16` (`W4A16`) as well as fused exact-$2^E$ micro-scaled `BF16` / `FP32` activations (safe across `1e5+` LLM activation outliers without `FP16` overflow).

2. **Path B — 2×-Rate Exact-Integer INT8 Tensor Core (`mode="imma"`, `IMMA.8816`):**
   - Exploits the exact mathematical identity:
     $$\text{E2M1} \times 2 \in \pm\{0, 1, 2, 3, 4, 6, 8, 12\} \subset \text{signed INT8}$$
     preserving **100% of FP4 weight precision** in signed `INT8`.
   - Paired with dynamic per-block `INT8` activation quantization (`W4A8`, fused inline for `M ≤ 32` Split-K decode and vectorized `O(M·K)` pre-quantization for `M > 32` prefill), executing Turing's 2×-rate `mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32` (`IMMA.8816.S8.S8`) and rescaling the exact `INT32` block dot product by `scale_a * (scale_w * 0.5f)` in FP32.

## API Surface

```python
import torch
from carbons_kernels.mxfp4_tc import (
    pack_mxfp4,
    pack_nvfp4,
    dequant_mxfp4_ref,
    dequant_nvfp4_ref,
    turing_mxfp4_gemm,
    turing_nvfp4_gemm,
    TuringMXFP4Linear,
)

x = torch.randn(16, 4096, device="cuda", dtype=torch.float16)
w = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)

# OCP MXFP4 (E2M1 + per-32 E8M0)
w_fp4, scale_e8m0 = pack_mxfp4(w)
y_hmma = turing_mxfp4_gemm(x, w_fp4, scale_e8m0, mode="hmma")  # Lossless W4A16
y_imma = turing_mxfp4_gemm(x, w_fp4, scale_e8m0, mode="imma")  # 2x-rate W4A8

# Blackwell NVFP4 (E2M1 + per-16 E4M3FN + FP32 global_scale)
w_nv, scale_e4m3, global_scale = pack_nvfp4(w)
y_nv = turing_nvfp4_gemm(x, w_nv, scale_e4m3, global_scale, mode="hmma")

# Drop-in nn.Linear wrapper
lin = TuringMXFP4Linear.from_weight(w, fmt="mxfp4", mode="imma")
out = lin(x)
```

## Qualified SM 7.5 Measurements (200 W NVIDIA TITAN RTX)

### 1. Offline SASS & Register-Spill Audit (`sm_75`)
- **Instruction counts (`carbons_sm75_mxfp4_tc_ext.so`):** `672 HMMA.1688.F32`, `544 IMMA.8816.S8.S8`, `480 LDSM`, `156 LDG.E.128`, `280 STS.128`.
- **Spills & memory:** **`0` register spill stores (`STL=0`), `0` register spill loads (`LDL=0`), `0` bytes local stack frame** across all 50 kernel specializations; maximum dynamic shared memory is `26.0 KiB` (`< 64 KiB`). Supports `M, N, K <= 2^30` (`int64_t` indexing + `blockIdx.x` decode N-grid, verified on `(1, 80640, 1024)` wide `adaLN` and `(80000, 1024, 1024)` long video sequences).

### 2. Adversarial Numerical Parity vs IEEE FP32 Reference (`0` Non-Finite Outputs)

| Workload / Distribution (`512 × 4096 × 4096`) | MXFP4 `hmma` `rel_frob` | MXFP4 `imma` (W4A8) `rel_frob` | NVFP4 `hmma` `rel_frob` | NVFP4 `imma` (W4A8) `rel_frob` | Non-Finite |
|---|---:|---:|---:|---:|---:|
| `FP16` unit Gaussian | `1.92e-7` | `5.35e-3` | `1.14e-6` | `4.69e-3` | `0` |
| `BF16` heavy-tailed (`x³`) | `5.04e-7` | `8.75e-3` | `1.14e-6` | `6.72e-3` | `0` |
| `BF16` with `1e5` LLM outliers | `1.47e-6` | `5.39e-5` | `1.52e-6` | `3.77e-5` | `0` |
| `E8M0` scales `2^-127` & `2^-40..2^+40` | `< 2.0e-6` | `< 2.0e-2` | — | — | `0` |

### 3. MXFP4 Paired ABBA CUDA-Event Benchmarks (`n = 30`, `FP16` I/O)

| `M` | `N = K` | Dequant + cuBLAS (ms) | Pre-dequant FP16 cuBLAS (ms) | `hmma` (ms / TFLOPS) | `imma` (ms / TOPS) | `hmma` / `imma` vs Dequant | `hmma` / `imma` vs FP16 cuBLAS |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | `2880` | `1.0875` | `0.0622` | `0.0492` (`0.34`) | `0.0492` (`0.34`) | `22.1×` / `22.1×` | **`1.27×` / `1.27×`** |
| `4` | `2880` | `1.0855` | `0.0652` | `0.0492` (`1.35`) | `0.0492` (`1.35`) | `22.1×` / `22.1×` | **`1.33×` / `1.33×`** |
| `16` | `2880` | `1.0873` | `0.0678` | `0.0519` (`5.12`) | `0.0514` (`5.17`) | `21.0×` / `21.2×` | **`1.31×` / `1.32×`** |
| `32` | `2880` | `1.1011` | `0.0881` | `0.0528` (`10.05`) | `0.0524` (`10.13`) | `20.8×` / `21.0×` | **`1.67×` / `1.68×`** |
| `512` | `2880` | `1.1529` | `0.1450` | `0.3064` (`27.72`) | `0.2592` (`32.77`) | `3.76×` / `4.45×` | `0.47×` / `0.56×` |
| `2048` | `2880` | `1.4783` | `0.5007` | `1.0461` (`32.48`) | `0.9200` (`36.93`) | `1.41×` / `1.61×` | `0.48×` / `0.54×` |
| `4096` | `2880` | `1.9528` | `0.9902` | `1.9750` (`34.40`) | `1.7662` (`38.47`) | `0.99×` / `1.11×` | `0.50×` / `0.56×` |
| `1` | `4096` | `2.0503` | `0.0861` | `0.0691` (`0.49`) | `0.0616` (`0.54`) | `29.7×` / `33.3×` | **`1.25×` / `1.40×`** |
| `4` | `4096` | `2.0623` | `0.0964` | `0.0695` (`1.93`) | `0.0624` (`2.15`) | `29.7×` / `33.0×` | **`1.39×` / `1.54×`** |
| `16` | `4096` | `2.0622` | `0.1044` | `0.0755` (`7.11`) | `0.0676` (`7.94`) | `27.3×` / `30.5×` | **`1.38×` / `1.54×`** |
| `32` | `4096` | `2.0723` | `0.1027` | `0.0899` (`11.95`) | `0.0778` (`13.80`) | `23.1×` / `26.6×` | **`1.14×` / `1.32×`** |
| `512` | `4096` | `2.1706` | `0.2167` | `0.5896` (`29.14`) | `0.5242` (`32.77`) | `3.68×` / `4.14×` | `0.37×` / `0.41×` |
| `2048` | `4096` | `2.7665` | `0.8811` | `2.1423` (`32.08`) | `1.8790` (`36.57`) | `1.29×` / `1.47×` | `0.41×` / `0.47×` |
| `4096` | `4096` | `3.5983` | `1.7352` | `4.1173` (`33.38`) | `4.0717` (`33.75`) | `0.87×` / `0.88×` | `0.42×` / `0.43×` |
| `1` | `8192` | `8.3026` | `0.2541` | `0.2311` (`0.58`) | `0.2062` (`0.65`) | `35.9×` / `40.3×` | **`1.10×` / `1.23×`** |
| `4` | `8192` | `7.9121` | `0.2720` | `0.2285` (`2.35`) | `0.2069` (`2.59`) | `34.6×` / `38.2×` | **`1.19×` / `1.31×`** |
| `16` | `8192` | `8.3029` | `0.2703` | `0.2536` (`8.47`) | `0.2273` (`9.45`) | `32.7×` / `36.5×` | **`1.07×` / `1.19×`** |
| `32` | `8192` | `7.9149` | `0.2732` | `0.2976` (`14.43`) | `0.2562` (`16.76`) | `26.6×` / `30.9×` | `0.92×` / **`1.07×`** |
| `512` | `8192` | `8.6339` | `0.8820` | `2.2436` (`30.63`) | `1.8166` (`37.83`) | `3.85×` / `4.75×` | `0.39×` / `0.49×` |
| `2048` | `8192` | `11.7172` | `3.4179` | `8.8120` (`31.19`) | `7.2663` (`37.83`) | `1.33×` / `1.61×` | `0.39×` / `0.47×` |
| `4096` | `8192` | `14.9965` | `6.9018` | `17.9283` (`30.66`) | `14.9977` (`36.66`) | `0.84×` / `1.00×` | `0.38×` / `0.46×` |

### 4. NVFP4 & Micro-Scaled BF16 (`1e5` Outlier) Highlights
- **NVFP4 (`4096 × 4096`, ABBA `n=30`):**
  - Decode `M=1`: `0.0703 ms` (`hmma`, `1.36×` vs FP16 cuBLAS) / `0.0667 ms` (`imma`, `1.44×` vs FP16 cuBLAS).
  - Decode `M=16`: `0.0713 ms` (`hmma`, `1.30×` vs FP16 cuBLAS) / `0.0676 ms` (`imma`, `1.37×` vs FP16 cuBLAS).
  - Prefill `M=2048`: `27.95 TFLOPS` (`hmma`) vs `25.23 TOPS` (`imma` — per-16 rescaling doubles `I2F + FFMA` epilogue frequency relative to MXFP4's per-32 blocks).
- **BF16 `1e5`-Outlier GEMM vs Stock PyTorch BF16 (`4096 × 4096`, `3.76×` smaller weight VRAM):**
  - `M=16`: **`7.31×` (`hmma`, `0.0989 ms`) / `8.61×` (`imma`, `0.0840 ms`)** vs stock PyTorch BF16 (`0.7229 ms`).
  - `M=2048`: **`4.05×` (`hmma`, `28.09 TFLOPS`) / `5.20×` (`imma`, `36.11 TOPS`)** vs stock PyTorch BF16 (`6.94 TFLOPS`).
