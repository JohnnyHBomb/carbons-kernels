# `fp8_tc` — SM 7.5 Ada FP8 (`E4M3` / `E5M2`) Tensor Core GEMM & Linear

## Design

Every finite value in OFP8 `float8_e4m3fn` (`[-448, 448]`, 4-bit exponent bias 7, 3-bit mantissa) and IEEE-like `float8_e5m2` (`[-57344, 57344]`, 5-bit exponent bias 15, 2-bit mantissa) is an **exact mathematical subset of IEEE `float16`** (`[-65504, 65504]`, 5-bit exponent bias 15, 10-bit mantissa).

On Turing (`sm_75`), CUDA's `<cuda_fp8.h>` intrinsics (`__nv_cvt_fp8x2_to_halfraw2`) fall back to scalar branched sequences (~400 SASS instructions per 8 elements). `carbons_kernels.fp8_tc` replaces that fallback with branchless packed-register SWAR conversion feeding Turing's full-rate `mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32` (`HMMA.1688.F32`) + `LDSM` Tensor Cores with XOR-swizzled shared memory (`<= 33 KiB` per CTA):

- **`E5M2 -> FP16`:** 1 `PRMT` instruction per `half2` (`b << 8`, 0.5 instructions/element), bit-exact across all 256 byte patterns (`±0`, subnormals, normals, `±Inf`, `NaN`).
- **`E4M3FN -> FP16`:** `PRMT` + `SHF.R` + `LOP3` + bit-14 quiet-NaN carry (`mag == 0x7F -> 0x7F80`) + `HMUL2(256.0, 256.0)` (~3 instructions/element, 0 branches), bit-exact across all 256 byte patterns (`±0`, all 7 subnormals $2^{-9}\dots 7\cdot 2^{-9}$, normals up to `±448`, and quiet `NaN`).
- **Outlier-safe `BF16` activations (W8A16):** `1×32` exact power-of-two $2^E$ exponent micro-scaling maps all 7 BF16 mantissa bits losslessly into FP16 without overflow or subnormal flush across the full FP32 exponent range.

### Execution Modes & Measured Crossover Policy (`mode="auto"`)

1. **`mode="fused"` (Custom Register-Unpack `HMMA.1688.F32` + `LDSM` + Split-K):**
   Streams 1-byte FP8 weights once from global memory (`LDG.E.128`), unpacks to FP16 in registers, stages into bank-conflict-free XOR-swizzled shared memory, and accumulates in FP32 (`16×64` / `64×64` Split-K for decode, `128×64` / `128×128` double-buffered for prefill). Avoids materializing `2×` FP16 weight buffers (`5×` less weight DRAM traffic than unpack + GEMM).
2. **`mode="cublas"` (Fast Vectorized SWAR Unpack + `cublasGemmEx`):**
   Unpacks FP8 operands via vectorized `LDG.E.128 -> SWAR -> STG.E.128` (plus exact $2^E$ row normalization for BF16 or block-128 scales), executes `cublasGemmEx(CUDA_R_16F -> CUDA_R_32F, CUBLAS_COMPUTE_32F)`, and applies outer scales + bias in a fused epilogue.
3. **`mode="auto"` (Default):**
   Dispatches to **`fused`** in memory-bandwidth-bound decode / small-batch regimes (`M <= 64` for BF16 W8A16; `M <= 256` for FP16 W8A16 and FP8 W8A8; `M <= 128` or `out_dtype="fp32"` for block-128) and **`cublas`** for compute-bound large-batch prefill (`M >= 128` / `512`), where the one-pass SWAR unpack is amortized across `M` tokens.

## API Surface

```python
import torch
import torch.nn as nn
from carbons_kernels.fp8_tc import (
    TuringFP8Linear,
    quantize_fp8_block128,
    quantize_fp8_per_channel,
    turing_fp8_block128_gemm,
    turing_fp8_gemm,
)

# W8A16 per-channel GEMM (BF16 or FP16 activations x E4M3/E5M2 weights)
x = torch.randn(32, 4096, device="cuda", dtype=torch.bfloat16)
w_q, s_w = quantize_fp8_per_channel(torch.randn(4096, 4096, device="cuda"), dim=1)
y = turing_fp8_gemm(x, w_q, scale_a=None, scale_b=s_w, transpose_b=True, mode="auto", out_dtype="bf16")

# DeepSeek-style 1x128 x 128x128 block-scaled W8A8 GEMM
a_q, s_a = quantize_fp8_block128(x, block_m=1, block_k=128)
w_blk, s_blk = quantize_fp8_block128(torch.randn(4096, 4096, device="cuda"), block_m=128, block_k=128)
y_blk = turing_fp8_block128_gemm(a_q, w_blk, s_a, s_blk, transpose_b=True, mode="auto", out_dtype="bf16")

# Drop-in 2x-compressed nn.Module with LoRA dX + bias autograd support
base = nn.Linear(4096, 4096, device="cuda", dtype=torch.bfloat16)
fp8_linear = TuringFP8Linear.from_linear(base, scale_granularity="per_channel", act_quant="none")
out = fp8_linear(x.requires_grad_(True))
```

## Qualified SM 7.5 Measurements (200 W TITAN RTX)

- **SASS Audit (`carbons_sm75_fp8_tc_ext.so`):** `1,632 HMMA.1688.F32`, `784 LDSM`, `250 LDG.E.128`, `368 STS.128`, **`0` register spills (`STL=0, LDL=0`)** across all 52 device functions.
- **Adversarial Parity (`tests/test_fp8_tc.py`):** `11/11` test suites pass (`256/256` bit-exact `E4M3FN` & `E5M2` byte unpack, pure FP8 subnormal matrices with zero flushing, `1e14` / `1e-16` extreme scale products, `1e15` BF16 activation outliers, prime/unaligned `NT` & `NN` shapes, `>65,536` DiT shapes `(1, 80640, 1024)` & `(80000, 1024, 1024)` up to `2^30`, `1×128` & `128×128` block scales, `0` non-finite outputs, `< 1e-5` FP32 relative Frobenius error).
- **Decode vs Prefill Crossover (`N=K=4096` W8A16, ABBA `n=30`):**
  - `FP16 × E4M3`: **`fused` wins by `1.83×–2.60×` over `cublas` for `M=1..64`** (`0.074–0.110 ms`, up to `228 GB/s` effective FP8 weight bandwidth) and `1.22×–1.23×` at `M=128..256`; `cublas` edges ahead at `M >= 512` (`0.354 ms` vs `0.358 ms`).
  - `BF16 × E4M3`: **`fused` wins by `1.41×–2.57×` over `cublas` for `M=1..64`** (`0.077–0.145 ms`); `cublas` wins at `M >= 128` (`0.207 ms` vs `0.242 ms`).
- **Paired ABBA Throughput Summary (`n=30`, `N, K ∈ {2880, 4096, 8192}`):**

| Workload | Regime | PyTorch Naive Dequant | `fused` (`HMMA.1688.F32`) | `cublas` (SWAR Unpack + GemmEx) | `auto` Speedup vs PyTorch |
|---|---|---|---|---|---|
| **W8A16** (`BF16 × E4M3`, per-channel) | Decode `M=1,8,32` | `0.34–3.33 ms` | **`0.063–0.414 ms`** (`1.56×–2.81×` vs `cublas`) | `0.113–0.660 ms` | **`4.84×–14.03×`** |
| **W8A16** (`BF16 × E4M3`, per-channel) | Prefill `M=512..4096` | `5.4–6.8 TFLOPS` | `16.8–26.8 TFLOPS` | **`34.0–70.5 TFLOPS`** (peak `74.2`) | **`5.64×–10.78×`** |
| **W8A8** (`E4M3 × E4M3`, per-channel) | Decode `M=1,8,32` | `0.15–1.05 ms` | **`0.059–0.258 ms`** (`1.72×–2.76×` vs `cublas`) | `0.113–0.677 ms` | **`1.93×–4.28×`** |
| **W8A8** (`E4M3 × E4M3`, per-channel) | Prefill `M=512..4096` | `26.2–53.4 TFLOPS` | `40.6–51.9 TFLOPS` | **`37.1–65.9 TFLOPS`** | **`1.27×–1.49×`** |
| **W8A8 Block-128** (`1×128 × 128×128`) | Decode `M=1,8,32` | `0.35–2.07 ms` | **`0.057–0.358 ms`** (`2.25×–4.83×` vs `cublas`) | `0.156–1.155 ms` | **`4.58×–8.78×`** |
| **W8A8 Block-128** (`1×128 × 128×128`) | Prefill `M=512..4096` | `17.9–43.5 TFLOPS` | `18.7–28.1 TFLOPS` | **`27.0–60.8 TFLOPS`** | **`1.17×–1.58×`** |

- **Frozen-Weight LoRA Forward + Backward (`M=2048, K=4096, N=4096, r=32`):**
  - Stock PyTorch BF16: `22.67 ms` (`32 MiB` base weight)
  - `TuringFP8Linear` W8A16 per-channel (`mode="auto"`): **`4.28 ms` (`5.30×` speedup, `16 MiB` single-buffer FP8 weight)**
  - `TuringFP8Linear` W8A8 `128×128` block-128 (`mode="auto"`): **`5.84 ms` (`3.90×` speedup, `16 MiB` single-buffer FP8 weight)**
