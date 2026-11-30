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

3. **Fused Multi-Projection Decode (`FusedMXFP4Linear` / `prepack_mxfp4_fused_weights` / `fuse_swiglu=True`):**
   - Concatenates `[W_q, W_k, W_v]` or `[W_gate, W_up]` along `N` so decode launches **1** GEMV instead of 3 or 2, reading activation `x` once and returning zero-copy slice views `(q, k, v)` (`q.untyped_storage().data_ptr() == k.untyped_storage().data_ptr()`).
   - **Zero-Spill Register-Pair SwiGLU Epilogue (`fuse_swiglu=True`):** When packing `[W_gate, W_up]` with `fuse_swiglu=True`, rows are interleaved pairwise `[gate_0, up_0, gate_1, up_1, ...]`. Because every SM 7.5 `HMMA.1688` and `IMMA.8816` thread already holds adjacent column pairs `(2j, 2j+1)` in registers `(v0, v1)` at epilogue store (`store_pair_rt`), `silu(v0) * v1` executes directly in registers before writing `[M, N_inter]` — **eliminating the `[M, 2 * N_inter]` global intermediate tensor and separate SwiGLU kernel launch with `0` extra mainloop registers and `0` spills**.

4. **Fused Zero-Sync Top-K Grouped MoE (`turing_nvfp4_moe` & `turing_mxfp4_moe`):**
   - Replaces Python expert loops (`for e in expert_hit: turing_*fp4_gemm(...)`, `.tolist()`, `one_hot`, `nonzero`, `torch.where`) with a **strictly zero-CPU-sync** fused primitive verified under `torch.cuda.set_sync_debug_mode("error")`.
   - **Regime 1 — Decode / Small-Batch (`mode="gemv"`, default for `M ≤ 16`):**
     - `sm75_moe_fp4_w13_act_decode_kernel` caches `x[m]` in shared memory as exact-$2^E$ micro-scaled `half2` (safe across `±8e4` `BF16` outliers with zero inner-loop barriers up to `K = 4096`), streams both `gate` and `up` rows of `w13[e]` via 4-way unrolled `LDG.E.128` + concurrent `PRMT` + `HFMA2`, and fuses `"swiglu"`, `"softcapped_swiglu"`, or `"clamped_swiglu"` directly in FP32 registers.
     - `sm75_moe_fp4_w2_reduce_decode_opt_b_kernel` executes slot-parallel `(grid_K, top_k, M)` `w2[e]` dot products followed by deterministic FP32 reduction across `top_k`, sustaining **`305–423 GB/s`** effective GDDR6 bandwidth on 200 W NVIDIA TITAN RTX.
   - **Regime 2 — Batched / Prefill (`mode="hmma"` / `mode="imma"`, default `"hmma"` for `M > 16`):**
     - Single-CTA device-side expert histogram, warp prefix-sum, and tile schedule builder (`moe_build_schedule_smem_kernel`, zero host syncs) feeds adaptive `BM ∈ {16, 32, 64}` Grouped `HMMA.1688.F32` (`BK = 64` full 32-byte GDDR6 sector `LDG.E.128` loads on `BM ∈ {16, 32}`) and 2×-rate Grouped `IMMA.8816.S8.S8` kernels with zero-copy `"interleaved"` / `"split"` `gate_up_layout` interleaving in shared memory and coalesced FP32 scatter-add on `w2`.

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
    turing_mxfp4_moe,
    turing_nvfp4_moe,
    TuringMXFP4Linear,
    FusedMXFP4Linear,
    prepack_mxfp4_fused_weights,
    turing_mxfp4_fused_linear,
)

x = torch.randn(16, 4096, device="cuda", dtype=torch.bfloat16)
w = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)

# OCP MXFP4 (E2M1 + per-32 E8M0)
w_fp4, scale_e8m0 = pack_mxfp4(w)
y_hmma = turing_mxfp4_gemm(x, w_fp4, scale_e8m0, mode="hmma")  # Lossless W4A16
y_imma = turing_mxfp4_gemm(x, w_fp4, scale_e8m0, mode="imma")  # 2x-rate W4A8

# Blackwell NVFP4 (E2M1 + per-16 E4M3FN + FP32 global_scale)
w_nv, scale_e4m3, global_scale = pack_nvfp4(w)
y_nv = turing_nvfp4_gemm(x, w_nv, scale_e4m3, global_scale, mode="hmma")

# Drop-in nn.Linear & Fused QKV / Gate+Up+SwiGLU wrappers
lin = TuringMXFP4Linear.from_weight(w, fmt="mxfp4", mode="imma")
out = lin(x)

wq = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
wk = torch.randn(1024, 4096, device="cuda", dtype=torch.bfloat16)
wv = torch.randn(1024, 4096, device="cuda", dtype=torch.bfloat16)
qkv_proj = FusedMXFP4Linear.from_weights([wq, wk, wv], fmt="mxfp4", mode="imma")
q, k, v = qkv_proj(x)  # Single GEMM + zero-copy slice views

w_gate = torch.randn(11008, 4096, device="cuda", dtype=torch.bfloat16)
w_up = torch.randn(11008, 4096, device="cuda", dtype=torch.bfloat16)
gate_up_swiglu = FusedMXFP4Linear.from_weights(
    [w_gate, w_up], fmt="mxfp4", mode="imma", fuse_swiglu=True
)
mlp_hidden = gate_up_swiglu(x)  # [16, 11008], fused in-register silu(gate) * up

# Zero-sync Top-K Grouped NVFP4 / MXFP4 MoE (supports "interleaved"/"split" & 3 activations)
#   - activation="swiglu":            silu(gate) * up
#   - activation="softcapped_swiglu": silu(g_sc * tanh(gate / g_sc)) * (u_sc * tanh(up / u_sc))
#   - activation="clamped_swiglu":    min(gate, lim) * sigmoid(alpha * min(gate, lim)) * (clamp(up, -lim, lim) + 1)
e_cnt, top_k, k_dim, n_inter = 128, 8, 2304, 1152
x_moe = torch.randn(4, k_dim, device="cuda", dtype=torch.bfloat16)
w13_fp4 = torch.randint(0, 256, (e_cnt, 2 * n_inter, k_dim // 2), device="cuda", dtype=torch.uint8)
w13_scale = torch.randint(40, 72, (e_cnt, 2 * n_inter, k_dim // 16), device="cuda", dtype=torch.uint8).view(
    torch.float8_e4m3fn
)
w13_gs = torch.full((e_cnt,), 1.0 / 256.0, device="cuda", dtype=torch.float32)
w2_fp4 = torch.randint(0, 256, (e_cnt, k_dim, n_inter // 2), device="cuda", dtype=torch.uint8)
w2_scale = torch.randint(40, 72, (e_cnt, k_dim, n_inter // 16), device="cuda", dtype=torch.uint8).view(
    torch.float8_e4m3fn
)
w2_gs = torch.full((e_cnt,), 1.0 / 256.0, device="cuda", dtype=torch.float32)
topk_ids = torch.randint(0, e_cnt, (4, top_k), device="cuda", dtype=torch.int32)
topk_wts = torch.softmax(torch.randn(4, top_k, device="cuda", dtype=torch.float32), dim=-1)

moe_out = turing_nvfp4_moe(
    x_moe,
    w13_fp4,
    w13_scale,
    w13_gs,
    w2_fp4,
    w2_scale,
    w2_gs,
    topk_ids,
    topk_wts,
    gate_up_layout="interleaved",
    activation="softcapped_swiglu",
    gate_softcap=4.0,
    up_softcap=25.0,
    mode="auto",
)
```

## Qualified SM 7.5 Measurements (200 W NVIDIA TITAN RTX)

### 1. Offline SASS & Register-Spill Audit (`sm_75`)
- **Instruction counts (`carbons_sm75_mxfp4_tc_ext.so`):** `1152 HMMA.1688.F32`, `992 IMMA.8816.S8.S8`, `816 HFMA2`, `856 LDSM`, `363 LDG.E.128`, `530 STS.128`.
- **Spills & memory:** **`0` register spill stores (`STL=0`), `0` register spill loads (`LDL=0`), `0` bytes local stack frame (`STACK=0`), `0` bytes local memory (`LOCAL=0`)** across all 127 kernel specializations; maximum static shared memory is `16.0 KiB` and maximum dynamic shared memory is `30.5 KiB` (`< 64 KiB`). Supports `M, N, K <= 2^30` (`int64_t` indexing + `blockIdx.x` decode N-grid, verified on `(1, 80640, 1024)` wide `adaLN` and `(80000, 1024, 1024)` long video sequences).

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

### 5. Fused Decode Multi-Projections (`FusedMXFP4Linear`: `QKV` & `Gate+Up+SwiGLU`, Paired ABBA `n=25`)

Llama-7B / GQA-32/8 decode shapes (`hidden=4096, kv_out=1024, mlp=11008`, `BF16` I/O on 200 W NVIDIA TITAN RTX):

| Mode | Batch `M` | `Q + K + V` (3 ops) | **`FusedQKV` (1 op + slice views)** | `QKV` Speedup | `Gate + Up + SwiGLU` (3 ops) | `FusedGateUp + SwiGLU` (2 ops) | **`FusedSwiGLU` (`fuse_swiglu=True`, 1 op)** | `FusedSwi` vs 3-op / vs 2-op |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `imma` | `1` | `0.1083 ms` | **`0.0837 ms`** | **`1.29×`** | **`0.2662 ms`** | `0.2824 ms` | `0.2904 ms` | `0.96×` / `0.97×` |
| `imma` | `8` | `0.1185 ms` | **`0.0982 ms`** | **`1.21×`** | **`0.2949 ms`** | `0.3011 ms` | `0.3052 ms` | `0.97×` / `0.99×` |
| `imma` | `32` | `0.1463 ms` | **`0.1204 ms`** | **`1.22×`** | `0.3785 ms` | `0.3502 ms` | **`0.3416 ms`** | **`1.14×` / `1.03×`** |
| `hmma` | `1` | `0.1467 ms` | **`0.1329 ms`** | **`1.10×`** | `0.3339 ms` | `0.3095 ms` | **`0.3072 ms`** | **`1.06×` / `1.01×`** |
| `hmma` | `8` | `0.1358 ms` | **`0.1225 ms`** | **`1.11×`** | `0.3261 ms` | `0.3215 ms` | **`0.3095 ms`** | **`1.06×` / `1.04×`** |
| `hmma` | `32` | `0.1684 ms` | **`0.1526 ms`** | **`1.10×`** | `0.4309 ms` | `0.4116 ms` | **`0.3953 ms`** | **`1.13×` / `1.04×`** |

- **Regime Judgement:**
  - **Fused `QKV` (`N=6144`)** wins across **every** batch size and Tensor Core path (`1.21×–1.29×` on `imma`, `1.10×–1.11×` on `hmma`), eliminating two kernel launches and two redundant `x` reads with zero-copy slice views.
  - **Fused `Gate+Up -> SwiGLU` (`fuse_swiglu=True`, `N=22016 -> 11008`)** wins across **all `hmma` batch sizes** (`1.06×–1.13×`) and on **`imma` at `M=32`** (`1.14×` vs 3-op, saving `1.97 MiB` of `[32, 22016]` intermediate scratch). In isolated `imma` MLP microbenchmarks at `M=1, 8`, separate `N=11008` triggers `split_k=2` (`344` CTAs with `K_split=2048`) whereas fused `N=22016` already fills `344` CTAs at `split_k=1` (`0.96×–0.97×` standalone), while in full Transformer decode blocks (`Workload B`: `4` GEMMs vs `7` GEMMs + `SageKVCache` + RMSNorm/RoPE), `P2_fused_qkv_swiglu` delivers the lowest end-to-end block latency across all `M ∈ {1, 8, 32}` (`0.646 / 0.721 / 1.098 ms` at `S_kv=2048`, **`1.30× / 1.81× / 2.97×` vs `S5b_mxfp4_imma`**; `0.641 / 0.797 / 1.436 ms` at `S_kv=4096`, **`1.46× / 2.40× / 3.87×` vs `S5b_mxfp4_imma`**) while cutting `M=32` block scratch `ActMiB` from `201.36 MiB` to **`5.61 MiB`**.

### 6. Fused Zero-Sync Top-K Grouped MoE (`turing_nvfp4_moe` & `turing_mxfp4_moe`, Paired ABBA `n=25`)

#### 6.1 Decode `W2` Reduction & Regime Crossover Settlement (`Inkling-2-Mini` NVFP4: `E=128, top_k=8, K=2304, N_inter=1152`)

- **Decode `W2` Option A vs Option B (`n=25` ABBA on 200 W NVIDIA TITAN RTX):**
  - `opt_a` (single-pass loop across `top_k`, `144` CTAs at `M=1`): `0.1499 / 0.2097 / 0.3893 / 0.7522 ms` at `M ∈ {1, 2, 4, 8}`.
  - `opt_b_atomic` (slot-parallel `(grid_K, top_k, M)` + FP32 `atomicAdd` + cast): `0.1397 / 0.1905 / 0.3317 / 0.6431 ms`.
  - **`opt_b_split` (`mode="gemv"`, slot-parallel `(grid_K, top_k, M)` + deterministic L2 partial reduction, zero `memset`, zero `atomicAdd`):** **`0.1229 / 0.1904 / 0.3405 / 0.6578 ms`** — fastest at `M=1, 2` (`1.22×` faster than `opt_a` at `M=1` due to `8×` CTA parallelism across all 72 SMs and zero inner-loop slot barriers) while preserving 100% deterministic IEEE FP32 reduction order.
- **Regime Crossover (`gemv` vs Grouped `hmma` vs Grouped `imma`):**
  - `gemv` wins across **`M ∈ {1, 2, 4, 8, 16}`** (`0.1208 / 0.1884 / 0.3392 / 0.6391 / 1.2492 ms` vs `hmma` `0.2469..2.0616 ms` and `imma` `0.2184..1.6612 ms`), because at `M ≤ 16` (`≤ 1.5` tokens per active expert) `gemv` avoids zero-row Tensor Core padding.
  - Grouped Tensor Cores overtake `gemv` for **`M > 16`** (`M=64`: `hmma = 3.18 ms`, `imma = 2.48 ms` vs `gemv = 5.05 ms`). `mode="auto"` dispatches `M ≤ 16 -> "gemv"` and `M > 16 -> "hmma"` (preserving lossless/micro-scaled activation parity `cos >= 0.999997` even on adversarial `±8e4` `BF16` outliers; callers seeking maximum prefill throughput at `M >= 32` can select `mode="imma"`).

#### 6.2 Adversarial Grouped MoE Numerical Parity & Zero-Sync Verification
- Verified across `M ∈ {1, 2, 4, 8, 16, 33, 128, 512}`, both `gate_up_layout ∈ {"interleaved", "split"}`, all 3 activations (`"swiglu"`, `"softcapped_swiglu"` `(4.0, 25.0)`, `"clamped_swiglu"` `(1.702, 7.0)`), skipped `-1` and `E` slots, and injected `±8e4` `BF16` activation outliers:
  - **`0` non-finite outputs** across all configurations.
  - **`mode="auto"` / `"gemv"` / `"hmma"` vs FP32 reference:** `cos = 0.9999972 – 0.9999985` (`>= 0.9999` across all outlier tests).
  - **`mode="imma"` (dynamic W4A8) vs FP32 reference:** `cos = 0.999945 – 0.999957` on Gaussian inputs (`>= 0.998` across `±8e4` outlier tests).
  - **Zero host synchronizations:** passes `torch.cuda.set_sync_debug_mode("error")` across all modes (`"auto"`, `"gemv"`, `"hmma"`, `"imma"`).

#### 6.3 Production Top-K Grouped MoE Paired ABBA Benchmarks (`n=25`, `BF16` I/O on 200 W NVIDIA TITAN RTX)

| Workload | `M` | Active `E` | Eager Python Loop (ms) | **`mode="auto"` (ms)** | `hmma` / `imma` Sustained (ms)* | **`auto` Speedup** (`best` Speedup) | Effective GDDR6 BW (`GB/s`) | Useful `TFLOPS` | `cos` vs FP32 (`auto` / `imma`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Inkling-2-Mini NVFP4** (`E=128, k=8, 2304×1152`, `softcapped_swiglu`) | `1` | `8` | `1.8460` | **`0.1173`** | `0.2063` / `0.1969` | **`15.74×`** (`15.74×`) | **`305.6`** | `1.09` | `0.9999985` / `0.999957` |
| Inkling-2-Mini NVFP4 | `4` | `26` | `9.7710` | **`0.3172`** | `0.5975` / `0.5325` | **`30.81×`** (`30.81×`) | **`367.3`** | `1.61` | `0.9999984` / `0.999951` |
| Inkling-2-Mini NVFP4 | `16` | `83` | `30.0786` | **`1.0925`** | `2.0337` / `1.6220` | **`27.53×`** (`27.53×`) | **`340.4`** | `1.87` | `0.9999984` / `0.999951` |
| Inkling-2-Mini NVFP4 | `64` | `126` | `46.0430` | **`2.4464`** | `3.0938` / `2.4619` | **`18.82×`** (`18.82×`) | `230.9` | `3.33` | `0.9999973` / `0.999951` |
| Inkling-2-Mini NVFP4 | `512` | `128` | `47.4221` | **`4.7888`** | `6.3201` / **`3.9420`** | **`9.90×`** (**`12.03×`**) | `120.7` | `13.62` | `0.9999973` / `0.999952` |
| Inkling-2-Mini NVFP4 | `2048` | `128` | `49.5800` | **`14.1195`** | `16.4924` / **`12.7473`** | **`3.51×`** (**`3.89×`**) | `41.9` | `18.48` | `0.9999973` / `0.999951` |
| **128-Expert MXFP4 MoE** (`E=128, k=4, 2880×2880`, `clamped_swiglu`) | `1` | `4` | `0.9515` | **`0.1674`** | `0.3277` / `0.3154` | **`5.69×`** (`5.69×`) | **`316.0`** | `1.19` | `0.9999984` / `0.999943` |
| 128-Expert MXFP4 MoE | `4` | `15` | `5.4408` | **`0.5128`** | `0.9933` / `1.0056` | **`10.61×`** (`10.61×`) | **`386.8`** | `1.55` | `0.9999984` / `0.999946` |
| 128-Expert MXFP4 MoE | `16` | `52` | `18.5557` | **`1.8309`** | `3.3245` / `3.3055` | **`10.13×`** (`10.13×`) | **`375.5`** | `1.74` | `0.9999984` / `0.999947` |
| 128-Expert MXFP4 MoE | `64` | `112` | `39.9178` | **`6.7852`** | `7.4835` / `7.8254` | **`5.88×`** (`5.88×`) | `218.3` | `1.88` | `0.9999979` / `0.999945` |
| 128-Expert MXFP4 MoE | `512` | `128` | `46.2458` | **`10.3055`** | `13.0319` / **`9.7726`** | **`4.49×`** (**`4.73×`**) | `164.8` | `9.89` | `0.9999979` / `0.999946` |
| **Wide 128-Expert NVFP4 MoE** (`E=128, k=8, 4096×1536`, `swiglu`) | `1` | `8` | `1.3324` | **`0.2079`** | `0.4672` / `0.4239` | **`6.41×`** (`6.41×`) | **`408.6`** | `1.45` | `0.9999984` / `0.999947` |
| Wide 128-Expert NVFP4 MoE | `8` | `49` | `14.5838` | **`1.2301`** | `3.0310` / `2.1231` | **`11.86×`** (`11.86×`) | **`423.0`** | `1.96` | `0.9999984` / `0.999949` |
| Wide 128-Expert NVFP4 MoE | `64` | `126` | `36.6961` | **`5.7979`** | `7.5088` / `5.8031` | **`6.33×`** (`6.33×`) | `230.9` | `3.33` | `0.9999972` / `0.999949` |
| Wide 128-Expert NVFP4 MoE | `512` | `128` | `38.8922` | **`12.4109`** | `16.0748` / **`10.4817`** | **`3.13×`** (**`3.71×`**) | `110.2` | `12.46` | `0.9999973` / `0.999950` |

*\*Note (`measured` vs `inferred` clock-boost effect): `eager` vs `auto` ABBA alternates with CPU-sync-bound eager passes, allowing higher boost clocks during `auto`, whereas back-to-back `hmma` vs `imma` ABBA runs continuously against the 200 W board TDP limit.*

- **Projected 48-Pass Looped MoE Decode Impact (`Inkling-2-Mini`, `M=1`):** Replacing the eager Python loop (`1.8460 ms/pass` = **`88.61 ms/tok`** across 48 passes, or `73.84 ms/tok` across the 40 NVFP4 passes) with `turing_nvfp4_moe` (**`0.1173 ms/pass`**) projects cutting 48-pass FP4 MoE decode latency to **`5.63 ms/tok`** (`4.69 ms/tok` across 40 NVFP4 passes, **`15.74×` MoE speedup** and zero host syncs).

