# `fp8_tc` — SM 7.5 Ada FP8 (`E4M3` / `E5M2`), OCP `MXFP8`, & Zero-Sync Grouped MoE

## Design

Every finite value in OFP8 `float8_e4m3fn` (`[-448, 448]`, 4-bit exponent bias 7, 3-bit mantissa) and IEEE-like `float8_e5m2` (`[-57344, 57344]`, 5-bit exponent bias 15, 2-bit mantissa) is an **exact mathematical subset of IEEE `float16`** (`[-65504, 65504]`, 5-bit exponent bias 15, 10-bit mantissa).

On Turing (`sm_75`), CUDA's `<cuda_fp8.h>` intrinsics (`__nv_cvt_fp8x2_to_halfraw2`) fall back to scalar branched sequences (~400 SASS instructions per 8 elements). `carbons_kernels.fp8_tc` replaces that fallback with branchless packed-register SWAR conversion feeding Turing's full-rate `mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32` (`HMMA.1688.F32`) + `LDSM` Tensor Cores with XOR-swizzled shared memory (`<= 33 KiB` per CTA):

- **`E5M2 -> FP16`:** 1 `PRMT` instruction per `half2` (`b << 8`, 0.5 instructions/element), bit-exact across all 256 byte patterns (`±0`, subnormals, normals, `±Inf`, `NaN`).
- **`E4M3FN -> FP16`:** `PRMT` + `SHF.R` + `LOP3` + bit-14 quiet-NaN carry (`mag == 0x7F -> 0x7F80`) + `HMUL2(256.0, 256.0)` (~3 instructions/element, 0 branches), bit-exact across all 256 byte patterns (`±0`, all 7 subnormals $2^{-9}\dots 7\cdot 2^{-9}$, normals up to `±448`, and quiet `NaN`).
- **OCP `MXFP8` (`UE8M0` per-32 scales):** Branchless IEEE FP32 bit-assembly decodes `uint8` `UE8M0` scales in 3 integer instructions (`0 -> 2^-127`, `1..254 -> 2^(s - 127)`, `255 -> qNaN` per OCP MX v1.0) with coalesced 16-byte `UE8M0` tile prefetching in shared memory and **zero temporary unpacked weight HBM** across `M = 1..2^30`.
- **Outlier-safe `BF16` activations (W8A16):** `1×32` exact power-of-two $2^E$ exponent micro-scaling maps all 7 BF16 mantissa bits losslessly into FP16 without overflow or subnormal flush across the full FP32 exponent range (`±8e4` BF16 outliers -> `0` NaN).
- **Zero-CPU-Sync Top-K Grouped `MXFP8` & Block-128 `FP8` MoE:**
  - **Regime 1 (`M <= 8`, 2-launch decode):** 3D grid `(grid_N_inter, top_k, M)` `w13 + fused SwiGLU / softcapped SwiGLU` streaming `x[m]` from L1 with 8-lane (`128B`) coalesced sub-warps, followed by an 8-warp parallel-slot deterministic CTA reduction `(grid_K, M)` for `w2 + topk_weights`. Zero host syncs, zero `cudaMemsetAsync`, zero atomics.
  - **Regime 2 (`M > 8`, grouped Tensor Core prefill):** Pure-GPU histogram + single-CTA prefix-sum/tile builder + `1×32` $2^E$-micro-scaled token gather + grouped `HMMA.1688.F32` `w13 + fused activation + 2^E re-pack` + grouped `HMMA.1688.F32` `w2 + weighted FP32 scatter-add`. Passes `torch.cuda.set_sync_debug_mode("error")` with zero `.tolist()` / `nonzero` / `where`.

### Execution Modes & Measured Crossover Policy (`mode="auto"`)

1. **`mode="fused"` (Custom Register-Unpack `HMMA.1688.F32` + `LDSM` + Split-K):**
   Streams 1-byte FP8 weights once from global memory (`LDG.E.128`), unpacks to FP16 in registers, stages into bank-conflict-free XOR-swizzled shared memory, and accumulates in FP32 (`16×64` / `64×64` Split-K for decode, `128×64` / `128×128` double-buffered for prefill). Avoids materializing `2×` FP16 weight buffers (`5×` less weight DRAM traffic than unpack + GEMM). Preserves `1×32` K-tile micro-scaling on raw BF16 inputs.
2. **`mode="fused_rowscale"` (Single-Pass $2^E$ BF16->FP16 Row-Shift + `A_FP16` Fused TC Kernel):**
   Converts BF16 activations once per `[M, K]` matrix via `quantize_bf16_rowscale_kernel` (`< 4 us` at `M=32`) and dispatches the lighter `!NEEDS_STEP_SCALE` `A_FP16` fused Tensor Core kernel, eliminating redundant per-CTA / per-K-tile BF16 micro-scaling across wide `N` grids (`1.32×–2.09×` faster than raw `A_BF16` `fused` and `1.14×–2.90×` faster than `cublas` across `M=17..256`).
3. **`mode="cublas"` (Fast Vectorized SWAR Unpack + `cublasGemmEx`):**
   Unpacks FP8 operands via vectorized `LDG.E.128 -> SWAR -> STG.E.128` (plus exact $2^E$ row normalization for BF16 or block-128 scales), executes `cublasGemmEx(CUDA_R_16F -> CUDA_R_32F, CUBLAS_COMPUTE_32F)`, and applies outer scales + bias + optional `residual` in a fused vectorized epilogue.
4. **`mode="auto"` (Default):**
   - **BF16 W8A16:** `fused` for `M <= 16` (`N < 8192`), `fused_rowscale` for `17 <= M <= 256` (or `M <= 16` with `N >= 8192`, and `M <= 128` when `K >= 12288, N <= 3072`), and `cublas` above.
   - **FP16 W8A16 & FP8 W8A8:** `fused` up to `M <= 256` (`M <= 128` when `K >= 12288, N <= 3072`) and `cublas` above (`M <= 128` or `out_dtype="fp32"` for block-128).
5. **Pass #2B Pre-Packed Activation & Multi-Projection Entry Points:**
   `turing_fp8_linear_prepacked_x` / `TuringFP8Linear.forward_prepacked_x` (with optional fused `residual` across both `fused` and `cublas` paths), `concat_fp8_linear_weights`, `turing_fp8_qkv_prepacked_x` (single unpack + GEMM + fused 3-way split epilogue), and `turing_fp8_gate_up_swiglu_pack_prepacked_x` (single unpack + GEMM + fused rescale + SwiGLU + $2^E$ row-shift epilogue).

## API Surface

```python
import torch
import torch.nn as nn
from carbons_kernels.fp8_tc import (
    TuringFP8Linear,
    decode_ue8m0_to_f32,
    quantize_fp8_block128,
    quantize_fp8_per_channel,
    quantize_mxfp8,
    turing_fp8_block128_gemm,
    turing_fp8_block128_moe,
    turing_fp8_gemm,
    turing_mxfp8_gemm,
    turing_mxfp8_moe,
)

# W8A16 per-channel GEMM (BF16 or FP16 activations x E4M3/E5M2 weights)
x = torch.randn(32, 4096, device="cuda", dtype=torch.bfloat16)
w_q, s_w = quantize_fp8_per_channel(torch.randn(4096, 4096, device="cuda"), dim=1)
y = turing_fp8_gemm(x, w_q, scale_a=None, scale_b=s_w, transpose_b=True, mode="auto", out_dtype="bf16")

# OCP MXFP8 zero-dequant Tensor Core GEMM (E4M3FN + per-32 UE8M0 power-of-two scales)
w_mx, s_e8m0 = quantize_mxfp8(torch.randn(4096, 4096, device="cuda"))
y_mx = turing_mxfp8_gemm(x, w_mx, s_e8m0, mode="auto", out_dtype="bf16")

# Zero-CPU-sync Top-K Grouped MoE (OCP MXFP8 & DeepSeek/Qwen Block-128 FP8)
topk_ids = torch.randint(0, 128, (32, 8), device="cuda", dtype=torch.int32)
topk_weights = torch.softmax(torch.randn(32, 8, device="cuda"), dim=-1)
# y_moe = turing_mxfp8_moe(
#     x_ink, w13_mx, s13_e8m0, w2_mx, s2_e8m0, topk_ids, topk_weights,
#     gate_up_layout="interleaved", activation="softcapped_swiglu", gate_softcap=4.0, up_softcap=25.0,
# )
# y_qwen = turing_fp8_block128_moe(
#     x_qwen, w13_fp8, w13_scale_inv, w2_fp8, w2_scale_inv, topk_ids, topk_weights,
#     gate_up_layout="split", activation="swiglu",
# )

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

- **SASS Audit (`carbons_sm75_fp8_tc_ext.so`):** `2,048 HMMA.1688.F32`, `1,040 LDSM`, `8,851 PRMT`, `640 LDG.E.128`, `542 STS.128`, **`0` register spills (`STL=0, LDL=0, STACK=0, LOCAL=0`)** across all 98 device kernels.
- **Adversarial Parity (`tests/test_fp8_tc.py`):** `15/15` test suites pass (`256/256` bit-exact `E4M3FN` & `E5M2` byte unpack, OCP MX v1.0 `UE8M0` `0 -> 2^-127` & `255 -> qNaN` scales, pure FP8 subnormal matrices with zero flushing, `1e14` / `1e-16` extreme scale products, `1e15` BF16 activation outliers in `mode="fused"`, `±8e4` outliers in `turing_mxfp8_gemm` / `turing_mxfp8_moe` / `turing_fp8_block128_moe` / `fused_rowscale`, skipped `e < 0` / `e >= E` expert slots, zero host-device syncs under `torch.cuda.set_sync_debug_mode("error")`, prime/unaligned shapes, `>65,536` token shapes up to `2^30`, `0` non-finite outputs, `cos >= 0.9999985`).
- **Decode vs Prefill Crossover (`M=1..512` across 8 LLM & DiT W8A16 shapes, ABBA `n=25`):**
  - `FP16 (2^E pre-packed) × E4M3`: **`fused` wins by `1.72×–3.10×` over `cublas` for `M=1..64`** (`0.072–0.095 ms` on `4096²`, `0.161–0.199 ms` on `11008×4096`, `0.209–0.278 ms` on `16384×4096`) and through `M <= 256` (`M <= 128` on `3072×12288`); `cublas` wins at `M >= 512`.
  - `BF16 × E4M3`: **`fused_rowscale` cuts `M=32` latency by `1.32×–1.70×` vs raw `fused` and `1.89×–3.38×` vs `cublas`** (`4096²`: `0.108 ms` vs `0.157 ms` `fused` / `0.207 ms` `cublas`; `11008×4096`: `0.185 ms` vs `0.263 ms` / `0.457 ms`; `4096×11008`: `0.254 ms` vs `0.336 ms` / `0.555 ms`), eliminating the `M=32` `S5a` block `Lin` dip (`1.24 ms -> 0.92 ms` unfused `auto`, `0.86 ms` `shared_x`, `0.81 ms` `fused` vs `S4` `0.96 ms`).
- **Pass #2B End-to-End Block Inference (`S5a_fp8_w8a16` -> `S5a_pass2_shared_x` / `S5a_pass2_fused`, paired ABBA `n=25`):**
  - Video DiT (`H24_3072` & `H32_4096`, `S=2048..8192`, `0.50×` weight VRAM): **`1.042×–1.071×` faster vs `S5a` base** and **`1.029×–1.078×` faster vs `S4_woven_bf16`** at every sequence length, cutting peak activation VRAM by up to `704 MiB` (`1606 -> 902 MiB` on `H32 S=8192`).
  - LLM Causal Prefill (`S=2048, 4096`, `169 MiB` vs `338 MiB` weight VRAM): **`1.058×–1.063×` faster vs `S5a` base** (`1.032×–1.064×` faster vs `S4_woven_bf16`).
  - LLM Decode (`M=1, 8, 32, S_kv=2048`): **`0.868 ms` (`1.137×` vs `S4`) at `M=1`**, **`1.372 ms` (`1.110×` vs `S4`) at `M=8`**, and **`3.277–3.291 ms` (`1.098×–1.103×` vs legacy `S5a` `3.615 ms`, `1.027×–1.047×` vs `S4`) at `M=32`**.
- **Pass #4B Zero-Dequant `MXFP8` GEMM & Zero-Sync Top-K Grouped MoE (`n=25` paired ABBA):**

| Workload | `M=1` Decode | `M=4` Decode | `M=16..64` | `M=512` Prefill | `M=2048` Prefill | Cos vs FP32 |
|---|---|---|---|---|---|---|
| **`turing_mxfp8_gemm`** (`2304×2304` vs PyTorch Eager) | **`0.051 ms`** (`5.37×`, `0 MiB` unpack) | **`0.057 ms`** (`4.84×`) | **`0.057–0.064 ms`** (`4.45×–4.83×`) | **`0.188 ms`** (`1.81×`, `28.9 TFLOPS`) | `0.827 ms` (`0.74×`, `26.3 TFLOPS`, `9 MiB` vs `52 MiB`) | `0.9999986` |
| **`turing_mxfp8_gemm`** (`4096×4096` vs PyTorch Eager) | **`0.053 ms`** (`13.66×`, `329 GB/s`) | **`0.079 ms`** (`9.19×`, `220 GB/s`) | **`0.083–0.142 ms`** (`5.19×–8.75×`) | **`0.657 ms`** (`1.36×`, `26.1 TFLOPS`) | `2.522 ms` (`0.65×`, `27.3 TFLOPS`, `16 MiB` vs `164 MiB`) | `0.9999986` |
| **`turing_mxfp8_moe`** (Inkling-2-Mini `E=128, k=8, 2304×1152`) | **`0.160 ms`** (`20.09×`, `411.3 GB/s`) | **`0.527 ms`** (`30.25×`, `436.7 GB/s`) | **`2.365–3.682 ms`** (`19.63×–19.82×`) | **`4.169 ms`** (`18.33×`, `15.7 TFLOPS`) | **`10.122 ms`** (`7.62×`, `25.8 TFLOPS`) | `0.9999986` |
| **`turing_fp8_block128_moe`** (Qwen3-30B-A3B `E=128, k=8, 2048×768`) | **`0.111 ms`** (`11.10×`, `341.7 GB/s`) | **`0.315 ms`** (`27.44×`, `449.6 GB/s`) | **`1.078–1.582 ms`** (`22.78×–22.89×`) | **`2.183 ms`** (`16.70×`, `17.7 TFLOPS`) | **`5.382 ms`** (`6.86×`, `28.7 TFLOPS`) | `0.9999987` |
| **`turing_fp8_block128_moe`** (Wide `E=128, k=8, 4096×1536` vs `fp8_tc` loop) | **`0.322 ms`** (`3.83×`, **`469.8 GB/s`**) | **`1.112 ms`** (`8.33×`, **`543.2 GB/s`**) | **`4.637–7.303 ms`** (`5.00×–5.26×`) | **`9.423 ms`** (`3.98×`, `16.4 TFLOPS`) | **`24.349 ms`** (`3.31×`, `25.4 TFLOPS`) | `0.9999987` |

- **Paired ABBA Outer/Block-128 GEMM Throughput Summary (`n=30`, `N, K ∈ {2880, 4096, 8192}`):**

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
