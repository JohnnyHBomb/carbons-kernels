# `int8_tc` — SM 7.5 Direct Per-Row INT8 Weight Linear (`W8A8` `IMMA.8816` & Lossless `W8A16` `HMMA.1688`)

## Design

`carbons_kernels.int8_tc` executes per-output-channel quantized `torch.int8` weights `[N, K]` (such as `torchao` `int8_weight_only` / `AffineQuantizedTensor` `qdata` streamed via `diffusers` group offload) **directly on SM 7.5 (Turing) Tensor Cores** with **zero weight repacking**, **zero temporary BF16/FP16 weight buffers in HBM**, and **fused `s_x[m] * w_scale[n] + bias[n]` epilogues**:

1. **Single-Pass Outlier-Safe Dynamic Row Quantization (`quantize_to_int8_rowscale` / `quantize_bf16_to_int8_rowscale`):**
   - Converts `BF16` directly to `FP32` (`raw << 16`) before computing row `amax`, remaining completely immune to `FP16` overflow (`65,504`) under `±8e4` (and up to `±3.38e38`) BF16 activation outliers as well as subnormal rows (`< 1e-30`) and all-zero rows.
   - Uses a single-pass register-resident `LDG.E.128` path for aligned `K <= 16,384` (covering `3072..16384` LLM & Video DiT hidden sizes with `1×` HBM read + `1×` HBM write) and a streaming fallback for arbitrary `K` up to `2^30` (`int64_t` offsets).

2. **Mode 1 — `mode="w8a8_imma"` (2×-Rate `IMMA.8816.S8.S8` Compute Path):**
   - Quantizes activations dynamically per row into `(x_int8, s_x)` and dispatches between two spill-free SM 7.5 `IMMA.8816.S8.S8` backends settled by an 80-point paired ABBA sweep across `M ∈ [1, 62076]` and `N, K ∈ [3072, 16384]`:
     - **`w8a8_imma_fused`:** Custom `mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32` + `LDSM.x4` tiled GEMM (`16×64×64`, `64×64×64`, `128×64×64`, `128×128×64` with `32 KiB` double-buffered XOR-swizzled shared memory, 2 CTAs/SM occupancy, N-grouped L2 swizzle for `K >= 8192`, and Split-K `int32` overflow protection for `K > 65,536`) with fused shared-memory-staged `s_x[m] * w_scale[n] + bias[n]` epilogue (`0` bytes of `int32` HBM traffic). Wins on `N, K <= 4096` (`M <= 64`, or `N, K <= 3072` at large `M`), wide-`N` `M ~ 256`, `N > 65,536` (`M >= 64`), and all unaligned `N, K`.
     - **`w8a8_imma_cublas`:** Tiled-M (`m_tile = 4608`) and tiled-N (`n_tile = 32768`) `cublasGemmEx(CUDA_R_8I -> CUDA_R_32I, CUBLAS_COMPUTE_32I)` into a bounded `int32` tile buffer followed by a vectorized `int4` rescale + bias + cast epilogue. Sustains **`96–116 TOPS`** end-to-end (including dynamic activation quantization and epilogue) under a 200 W power cap on large `N * K > 4096²` Video DiT projections while avoiding multi-GiB untiled `int32` buffers.

3. **Mode 2 — `mode="w8a16_hmma"` (Lossless-Activation Register-Unpack `HMMA.1688.F32` Path):**
   - Unpacks signed `int8` weights to exact IEEE `float16` **in registers** via branchless SWAR `LOP3 + PRMT + HADD2`:
     for signed $b \in [-128, 127]$ (byte $u$), $(u \oplus \text{0x80}) = b + 128 \in [0, 255]$ placed into `0x6400` ($2^{10}$) yields exact FP16 $(1152.0 + b)$, and `HADD2(-1152.0)` recovers exact `FP16(b)` across all 256 byte values (`1.25` SASS instructions/element, `0` branches, `0` bytes unpacked weight HBM).
   - Preserves lossless BF16 activation precision via inline `1×32` exact $2^E$ micro-scaling at `M <= 16` (single kernel launch when `split_k == 1`) and single-pass $2^E$ row-shift + `HMMA.1688.F32` above, achieving `cos >= 0.999998` vs exact FP32 reference across both small-`M` memory-bound decode (`5.4×–7.6×` faster than BF16 weight dequant + GEMM) and precision-sensitive DiT modulation layers (`adaln_proj`).

4. **`mode="auto"` (Default) & Shared-`x_int8` Multi-Projection API:**
   - `mode="auto"` selects `w8a16_hmma` for `M <= 16` (fastest decode/AdaLN latency + lossless activation precision + `0 MiB` activation quant buffer) and `w8a8_imma` for `M > 16`.
   - `quantize_bf16_to_int8_rowscale(x)` + `turing_int8_rowwise_linear_prequant_x(...)` amortizes dynamic activation quantization once across Q/K/V or SwiGLU Gate/Up projections.

## API Surface

```python
import torch
from carbons_kernels.int8_tc import (
    TuringInt8RowwiseLinear,
    quantize_bf16_to_int8_rowscale,
    quantize_to_int8_rowscale,
    quantize_weight_int8_per_row,
    turing_int8_rowwise_linear,
    turing_int8_rowwise_linear_prequant_x,
)

# Direct drop-in on contiguous int8 [N, K] weights + per-row fp32/bf16/fp16 scales (zero prepack)
x = torch.randn(4300, 5376, device="cuda", dtype=torch.bfloat16)
w_int8, w_scale = quantize_weight_int8_per_row(
    torch.randn(14336, 5376, device="cuda"), scale_dtype=torch.bfloat16
)
bias = torch.randn(14336, device="cuda", dtype=torch.bfloat16)

y_auto = turing_int8_rowwise_linear(x, w_int8, w_scale, bias=bias, mode="auto", out_dtype="bf16")
y_lossless = turing_int8_rowwise_linear(x[:8], w_int8, w_scale, bias=bias, mode="w8a16_hmma")

# Shared activation quantization across Q / K / V projections
x_int8, s_x = quantize_bf16_to_int8_rowscale(x)
q = turing_int8_rowwise_linear_prequant_x(x_int8, s_x, w_int8[:5376], w_scale[:5376])
k = turing_int8_rowwise_linear_prequant_x(x_int8, s_x, w_int8[5376:10752], w_scale[5376:10752])
```

## Qualified SM 7.5 Measurements (200 W TITAN RTX)

- **SASS & Resource Audit (`carbons_sm75_int8_tc_ext.so`):** `544 IMMA.8816.S8.S8`, `320 HMMA.1688.F32`, `168 LDSM`, `173 LDG.E.128`, `128 STS.128`, `2,181 PRMT`, `757 HADD2`, and **`0` register spills (`STL=0, LDL=0, STACK=0`)** across all 33 device kernels (`120–127` registers and `32 KiB` shared memory on `128×128` 256-thread kernels for 2 CTAs/SM).
- **Adversarial Parity (`tests/test_int8_tc.py`):** `9/9` suites pass (`256/256` bit-exact `int8 -> fp16` SWAR unpack, `0` non-finite outputs under `±8e4` BF16 outliers / all-zero / `1e-30` subnormal rows, prime/unaligned `(M, N, K)`, `w_scale` & `bias` in `fp32/bf16/fp16`, `> 65,536` wide `(1, 80640, 1024)`, long `(80000, 1024, 1024)`, Video DiT `(62076, 5376, 5376)`, and deep-`K` `(16, 128, 66048)`, with `w8a16_hmma` `cos = 0.9999986` and `w8a8_imma` `cos = 0.99995–0.99997` vs exact FP32 reference).
- **Paired ABBA Throughput vs Streamed INT8->BF16 Wrapper Baseline (`w_int8.to(bf16) -> turing_bf16_gemm(rowcol_cublas) -> * w_scale + bias`):**

| Workload | Shape `(N×K)` | `M` | Baseline (ms) | `w8a16_hmma` (ms) | `w8a8_imma` (ms) | `prequant_x` (ms) | `auto` Speedup | `w8a8` TOPS | Peak VRAM Delta (Base -> `int8_tc`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Video DiT** | `5376×5376` | `62076` | `70.75` | `85.91` | **`36.71`** | **`35.08`** | **`1.94×`** (`2.02×` preq) | `97.8` (`102.3`) | `2659 -> 1050 MiB` (**`-1.57 GiB`**) |
| **Video DiT** | `14336×5376` | `62076` | `193.09` | `231.56` | **`94.35`** | **`95.85`** | **`1.99×`** (`2.05×` w8a8) | **`101.4`** | `6026 -> 2268 MiB` (**`-3.67 GiB`**) |
| **Video DiT** | `5376×14336` | `62076` | `184.70` | `256.34` | **`91.56`** | **`88.92`** | **`1.99×`** (`2.08×` preq) | **`104.5`** (`107.6`) | `3905 -> 1580 MiB` (**`-2.27 GiB`**) |
| **Video DiT** | `16384×4096` | `62076` | `176.28` | `195.48` | **`86.94`** | **`88.11`** | **`1.98×`** (`2.03×` w8a8) | `95.8` | `6561 -> 2471 MiB` (**`-3.99 GiB`**) |
| **Video DiT** | `5376×5376` | `4300` | `6.069` | `5.254` | **`2.566`** | **`2.406`** | **`2.42×`** (`2.52×` preq) | `96.9` (`103.3`) | `288 -> 154 MiB` (`88 MiB` a16) |
| **Video DiT** | `14336×5376` | `4300` | `14.862` | `15.188` | **`6.195`** | `6.275` | **`2.17×`** (`2.40×` w8a8) | **`107.0`** | `694 -> 376 MiB` (`162 MiB` a16) |
| **Video DiT** | `5376×14336` | `4300` | `14.449` | `18.503` | **`6.042`** | **`5.998`** | **`2.29×`** (`2.41×` preq) | **`109.7`** (`110.5`) | `546 -> 191 MiB` (`162 MiB` a16) |
| **Video DiT** | `80640×1024` | `4300` | `26.803` | `15.436` | **`8.669`** | `9.876` | **`2.71×`** (`3.09×` w8a8) | `81.9` | `2309 -> 666 MiB` (**`-1.60 GiB`**) |
| **DiT AdaLN** | `80640×1024` | `1` | `1.735` | **`0.229`** | `0.241` | `0.239` | **`7.63×`** | — | `317 -> 0.2 MiB` |
| **LLM Decode** | `4096×4096` | `1` | `0.368` | **`0.067`** | `0.079` | `0.080` | **`5.58×`** | — | `64 -> 0.1 MiB` |
| **LLM Decode** | `4096×4096` | `8` | `0.381` | **`0.069`** | `0.074` | `0.076` | **`5.61×`** | — | `64 -> 0.6 MiB` |
| **LLM Decode** | `4096×4096` | `32` | `0.385` | `0.090` | `0.086` | **`0.079`** | **`4.61×`** (`4.87×` preq) | `12.5` | `65 -> 2.0 MiB` |
| **LLM Decode** | `11008×4096` | `1` | `0.940` | **`0.157`** | **`0.132`** | **`0.128`** | **`6.12×`** (`7.34×` preq) | — | `172 -> 0.1 MiB` |
| **LLM Decode** | `11008×4096` | `8` | `0.941` | **`0.158`** | `0.170` | `0.174` | **`5.98×`** | — | `173 -> 0.2 MiB` |
| **LLM Decode** | `11008×4096` | `32` | `0.949` | `0.189` | `0.149` | **`0.137`** | **`6.76×`** (`6.93×` preq) | `19.4` | `174 -> 2.1 MiB` |

- **Shared-`x_int8` Multi-Projection & 50-Step Video DiT Impact:**
  - `M=62,076` Q/K/V (`3 × 5376×5376`): `230.71 ms -> 112.98 ms` (**`2.04×` speedup**, `-1.57 GiB` peak VRAM).
  - `M=62,076` Gate+Up (`2 × 14336×5376`): `413.69 ms -> 200.93 ms` (**`2.06×` speedup**, `-3.67 GiB` peak VRAM).
  - Full dual-stream DiT block linear workload (`M=62,076` + `M=4,300` + `M=1` lossless `w8a16_hmma` AdaLN): **`733.87 ms -> 358.12 ms` (`2.05×` speedup)**, projecting **`38.80 s -> 18.93 s` per denoising step (`-19.87 s/step` = `-993.3 s` / `16.6 min` saved across a 50-step render, `1.134×` end-to-end step speedup)**.
