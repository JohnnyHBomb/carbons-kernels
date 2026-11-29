# `sage_sm75` — SM 7.5 Turing SageAttention-1/2 (`IMMA.8816.S8.S8` `Q·Kᵀ` + `IMMA.8816.S8.S8` / `HMMA.1688.F32` `P·V`)

Status: **Qualified on SM 7.5 (200 W NVIDIA TITAN RTX).**

## Problem & Architecture

Upstream SageAttention-1/2 rejects Turing (`sm_75`) GPUs (`SM < 8.0`), yet Turing silicon natively features **2×-rate INT8 Tensor Cores (`IMMA.8816.S8.S8` / `mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32`)** alongside **full-rate FP16-in / FP32-accumulate Tensor Cores (`HMMA.1688.F32` / `mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32`)**. On long-sequence video / image Diffusion Transformers (e.g. `S = 62,076`, `B=1, H=56, D=128`, non-causal) and causal GQA LLMs, `Q @ Kᵀ` and `P @ V` each account for half of all attention FLOPs.

`carbons_kernels.sage_sm75` implements spill-free SM 7.5 **SageAttention-1 (`pv_quant="fp16"`, default)** and **Full-`IMMA` SageAttention-2 (`pv_quant="int8"`, `smooth_v=True`)** forward pipelines supporting `head_dim ∈ {64, 128}`, `is_causal ∈ {False, True}`, MHA & GQA (`H_q % H_kv == 0`), arbitrary unaligned `(S_q, S_kv)` (`S > 65,536`), strided `[B, S, H, D].transpose(1, 2)` views, and `BF16` / `FP16` inputs with `BF16` / `FP16` / `FP32` outputs:

1. **Vectorized $O(S \cdot D)$ Pre-Pass (`LDG.E.128`):**
   - **SageAttention K-Smoothing (`smooth_k=True`, default):** Deterministic split-$S$ FP32 reduction computes per-KV-head channel mean $\mu_K \in \mathbb{R}^{B \times H_{kv} \times D}$ over valid tokens $0 \le s < S_{kv}$ and centers $\tilde{K} = K - \mu_K$ prior to symmetric INT8 quantization. Because $\text{softmax}((Q \tilde{K}^\top) \cdot \text{scale}) = \text{softmax}(Q K^\top \cdot \text{scale} - c_i \mathbf{1}^\top)$, K-smoothing is mathematically invariant to softmax while eliminating DC channel biases that otherwise dominate INT8 dynamic range.
   - **Per-Block Symmetric INT8 `Q` and `K` Quantization:** Quantizes `Q` per 16-row warp tile (`BLK_Q = 16`) and `K` per 64-row tile (`BLK_K = 64`), zero-padding sequence tails to 64-row multiples so all downstream Tensor Core global loads execute unconditional 16-byte `LDG.E.128` instructions.
   - **`V` Pre-Pass (`pv_quant="fp16"` vs `pv_quant="int8"`):**
     - `pv_quant="fp16"` (backward-compatible default): Lossless per-KV-head $2^E$ `BF16 -> FP16` micro-scaling (bypassed zero-copy when `V` is already `float16`).
     - `pv_quant="int8"` (`smooth_v=True`, SageAttention-2): Single-pass split-$S$ channel statistics compute per-KV-head channel center $\mu_V \in \mathbb{R}^{B \times H_{kv} \times D}$ (with trimmed-split protection against single-token `±8e4` BF16 spikes) and per-channel range $w_V$, followed by per-64-row tile INT8 quantization into pre-transposed tile-contiguous `V_int8_T` (`[B, H_kv, S_pad64 / 64, D, 64]`, cutting `V` global memory traffic and temporary `V` workspace in half vs FP16). Because normalized softmax weights sum to 1 ($\sum_j \hat{P}_{ij} (V_j - \mu_V) + \mu_V = \sum_j \hat{P}_{ij} V_j$), adding $\mu_V$ back at the FP32 epilogue is shift-invariant.
2. **Fused Online-Softmax Forward Kernels (`sm75_sage_attn_fwd_kernel` & `sm75_sage_attn_imma_pv_kernel`, `Br=64, Bc=64, 128 threads`):**
   - **L2 KV-Head Locality & Boustrophedon ("Snake") Wave Scheduling:** Schedules all Q-blocks and GQA query heads sharing a single `(b, h_kv)` head consecutively (`blockIdx.x`) so all 144 resident CTAs share the same KV head inside Turing's 6 MiB L2 cache (recovering `47.3 -> 60.1 TFLOP/s` on `H=56, S=62,076` before changing a single Tensor Core instruction), and alternates forward/reverse KV traversal across 144-CTA waves when `S > 16,384` so each wave starts on the tail KV tiles left hot in L2 by the preceding wave.
   - **`Q @ Kᵀ` on 2×-rate `IMMA.8816.S8.S8`:** Stages 16-row INT8 `Q` fragments permanently in registers and streams `Bc=64` INT8 `K` tiles through bank-conflict-free XOR-swizzled shared memory (`LDSM` + `mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32`).
   - **Single-Instruction SFU Online Softmax (`ex2.approx.ftz.f32`) + Conditional `o_acc` Rescale:** Inline PTX `MUFU.EX2` eliminates IEEE `exp2f` subnormal branch divergence (`68` `BSSY`/`BSYNC` blocks/tile -> `0`), and `__any_sync` skips the 64-float `o_acc *= alpha` rescale on tiles where no warp row max increased (`>98%` of tiles at `S=62,076`).
   - **`P @ V` Modes:**
     - `pv_quant="fp16"`: `HMMA.1688.F32` + `LDSM.trans` on `V_fp16`.
     - **`pv_quant="int8"` (Full-`IMMA`):** Quantizes non-negative tile weights $P^{\text{local}}_{ij} = \exp_2(S_{ij} - m_{\text{blk},i}) \in [0, 1]$ per row per tile to `[0, 127]` `int8` via fused `FFMA` (`1.5 \times 2^{23}` magic-number rounding, `0` quarter-rate `F2I`/`I2F` XU instructions in the mainloop), permutes into `m8k16` layout via 2 subgroup shuffles + `PRMT`, and accumulates `P_int8 @ V_int8_Tᵀ` directly on **2×-rate `IMMA.8816.S8.S8` + `LDSM.x4`** while software-prefetching both `K[kt+1]` and `V[kt+1]` across dual `8 KiB + 8 KiB` swizzled shared-memory buffers.

3. **Incremental Pre-Quantized `SageKVCache` + GQA-Grouped Split-KV Decode (`sm75_sage_splitkv_decode_kernel`):**
   - **Zero Re-Quantization Decode (`SageKVCache`):** Stores pre-quantized `K_int8` (`[B, H_kv, max_seq_len, D]`, `int8` + per-token `scale_k` `float32`) and power-of-two micro-scaled `V_fp16` (`[B, H_kv, max_seq_len, D]`, `float16` + per-head `scale_v = 2^E`), reducing persistent KV cache footprint by **`24.2%`** vs BF16/FP16 (`194.1 MiB` vs `256.0 MiB` at `B=32, S_kv=2048`) and eliminating per-step $O(S_{kv} \cdot D)$ KV re-quantization scratch (`200.4 MiB -> 0.25 MiB` at `M=32, S_kv=2048`).
   - **Single-Launch Incremental `append()` with Lazy $2^E$ `V` Rescale:** Appending `S_new = 1` decode token executes a single fused kernel (`sage_kv_cache_append_one_kernel`) that centers `K_new - mean_k`, quantizes `K_new -> int8`, and packs `V_new -> fp16`. If a mid-decode BF16 `±8e4` activation outlier exceeds the current $2^E$ `V` head ceiling, the kernel atomically widens $E_{new} > E_{old}$ and rescales prior cached `V_fp16[0 : seq_len]` rows in-place by exact power-of-two `ldexp(2^{E_{old} - E_{new}})` (`0` non-finite outputs).
   - **GQA-Grouped `M=16` Tile + Intra/Inter-CTA Split-KV Decode:** Packs up to 16 query heads sharing `(b, h_kv)` (`G = H_q / H_kv` for `S_q=1`, or `S_q * G <= 16` for speculative/chunked decode) into one `M=16` Tensor Core tile with inline per-row `Q` INT8 quantization, reading `K_int8` and `V_fp16` from DRAM **once per KV head** instead of `G` times (`~549 GB/s` sustained = `88%` of `624 GB/s` GDDR6 peak). All 4 warps cooperate across distinct `Bc=16` KV slices (`64` KV tokens/iter) and split long `S_kv` across CTAs (`sm75_sage_splitkv_combine_kernel` exact base-2 LSE combine) to saturate all 72 Turing SMs at `M=1..4`.

## API Usage

```python
import torch
from carbons_kernels.sage_sm75 import SageKVCache, turing_sage_attention

# 1. Full-sequence forward (SageAttention-1 default: IMMA Q@K^T + FP16 HMMA P@V)
q = torch.randn(1, 24, 4096, 128, device="cuda", dtype=torch.bfloat16)
k = torch.randn(1, 24, 4096, 128, device="cuda", dtype=torch.bfloat16)
v = torch.randn(1, 24, 4096, 128, device="cuda", dtype=torch.bfloat16)
out = turing_sage_attention(q, k, v, is_causal=False, smooth_k=True)

# 2. Long-sequence Video DiT Full-IMMA SageAttention-2 (IMMA.8816.S8.S8 for both Q@K^T and P@V)
out_s2 = turing_sage_attention(q, k, v, is_causal=False, smooth_k=True, pv_quant="int8", smooth_v=True)

# 3. Autoregressive GQA decode with pre-quantized SageKVCache + Split-KV
k_pre = torch.randn(1, 8, 2047, 128, device="cuda", dtype=torch.bfloat16)
v_pre = torch.randn(1, 8, 2047, 128, device="cuda", dtype=torch.bfloat16)
cache = SageKVCache.from_prefill(k_pre, v_pre, max_seq_len=8192, smooth_k=True)

q_dec = torch.randn(1, 32, 1, 128, device="cuda", dtype=torch.bfloat16)
k_new = torch.randn(1, 8, 1, 128, device="cuda", dtype=torch.bfloat16)
v_new = torch.randn(1, 8, 1, 128, device="cuda", dtype=torch.bfloat16)
out_dec = cache.attention(q_dec, k_new, v_new)  # Fused append + Split-KV decode
```

## Offline SASS & Resource Audit (`sm_75`)

- **`IMMA.8816.S8.S8`:** `2,880` instructions (`256` per `sm75_sage_attn_imma_pv_kernel<128>` = `128 Q·Kᵀ + 128 P·V`, `128` per `sm75_sage_attn_imma_pv_kernel<64>` = `64 Q·Kᵀ + 64 P·V`, `0` `HMMA` inside `imma_pv_kernel`)
- **`HMMA.1688.F32`:** `1,344` instructions (`pv_quant="fp16"` & Split-KV decode kernels)
- **`MUFU.EX2` / `LDSM`:** `826` / `888` instructions
- **`LDG.E.128` / `STS.128`:** `750` / `552` instructions
- **Register Spills / Stack:** **`0` (`STL=0, LDL=0, STACK=0, LOCAL=0` across all 98 compiled kernels)**
  - `sm75_sage_attn_imma_pv_kernel<64, ...>`: `128` regs, `8,192 B` (`8.0 KiB`) smem (`4 CTAs / SM`, `50%` warp occupancy)
  - `sm75_sage_attn_imma_pv_kernel<128, ...>`: `255` regs, `16,384 B` (`16.0 KiB`) smem (`2 CTAs / SM`, dual-buffered `K_int8 + V_int8_T`)
  - `sm75_sage_splitkv_decode_kernel<64, ...>`: `104–116` regs, `9,152 B` (`8.9 KiB`) smem (`4 CTAs / SM`, `50%` warp occupancy)
  - `sm75_sage_splitkv_decode_kernel<128, ...>`: `166–168` regs, `17,344 B` (`16.9 KiB`) smem (`3 CTAs / SM`, `37.5%` warp occupancy)
  - `sm75_sage_attn_fwd_kernel<64, ...>`: `126–128` regs, `8,192–8,448 B` smem (`4 CTAs / SM`, `50%` warp occupancy)
  - `sm75_sage_attn_fwd_kernel<128, ...>`: `192–202` regs, `16,384–16,640 B` smem (`2 CTAs / SM`, `Bc=64`)
  - Cache & pre-pass kernels (`append_one`, `quant_k_chunk`, `pack_v_chunk`, `splitkv_combine`, `quant_q`, `quant_k`, `k_channel_mean`, `v_channel_stats`, `quant_v_int8_tiled`, `pack_v_pow2`): `24–64` regs, `0–10,276 B` smem

## Numerical Parity, K-Smoothing & Outlier Qualification (SM 7.5 TITAN RTX)

Validated against IEEE FP32 SDPA across unit normals (`MHA` & `GQA`), biased-$K$ channel distributions, `1e5` BF16 activation outliers, and arbitrary unaligned `(S_q, S_kv)` (`6/6` test suites pass, `0` non-finite outputs):

| Distribution & Shape | Non-Finite | Cosine Sim vs FP32 | Mean L1 Error | `rel_frob` vs FP32 |
|---|---:|---:|---:|---:|
| `N(0,1)` DiT `[1, 24, 2048, 128]` BF16 (`non-causal`) | `0` | **`0.999923`** | `3.58e-4` | `1.24e-2` |
| `N(0,1)` LLM `[2, 32/8, 512, 64]` BF16 (`causal` GQA) | `0` | **`0.999949`** | `1.12e-3` | `1.01e-2` |
| Biased-$K$ (`±15..18` ch bias) `[1, 24, 2048, 128]`, `smooth_k=False` | `0` | `0.998681` | `1.47e-3` | `5.14e-2` |
| **Biased-$K$ (`±15..18` ch bias) `[1, 24, 2048, 128]`, `smooth_k=True`** | **`0`** | **`0.999923`** | **`3.58e-4` (`4.1×` lower)** | **`1.24e-2` (`4.1×` lower)** |
| Naive FP16 cast on `1e5` BF16 outliers `[1, 32/8, 1024, 128]` (`causal`) | `4,194,304` (`NaN`) | `NaN` | `inf` | `inf` |
| **`turing_sage_attention` on `1e5` BF16 outliers (`V=1e5`, `Q/K=1e5/1e-5`)** | **`0`** | **`0.999997`** | **`6.39e-1`** | **`2.34e-3`** |
| `turing_sage_attention` on simultaneous unscaled `1e5 Q + 5e4 K + 1e5 V` (`~1e9` logits) | **`0`** | `0.9936–0.9961` | — | `8.79e-2–1.13e-1` |

## Paired ABBA CUDA-Event Benchmarks (`n=30`, 200 W NVIDIA TITAN RTX)

Telemetry: `200 W` board power cap (`1620 MHz` SM / `6500 MHz` Mem at load). `SageBF16` includes the full end-to-end pre-pass (`smooth_k=True` channel mean + `Q/K` INT8 quant + per-head $2^E$ `V` BF16$\to$FP16 micro-scaling + fused attention).

### 1. Long-Sequence Non-Causal DiT / Video Diffusion (`head_dim=128, is_causal=False`)

| Shape (`B, H, S, D`) | Stock BF16 (VRAM) | `bf16_sdpa(flash)` | `cutlass_2E` | **`SageBF16` (TFLOP/s / VRAM)** | vs `flash` | vs `cutlass_2E` | FP16 CUTLASS | **`SageFP16` (TFLOP/s)** | vs FP16 CUTLASS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1, 24, 2048, 128` | `11.64 ms` (`960M`) | `2.63 ms` | `2.14 ms` | **`0.93 ms` (`55.70 T` / `36M`)** | **`2.90×`** | **`2.31×`** | `1.71 ms` | **`0.96 ms` (`53.55 T`)** | **`1.77×`** |
| `1, 24, 4096, 128` | `43.35 ms` (`3648M`) | `10.20 ms` | `7.72 ms` | **`3.48 ms` (`59.23 T` / `72M`)** | **`2.99×`** | **`2.22×`** | `7.06 ms` | **`3.56 ms` (`57.90 T`)** | **`1.98×`** |
| `1, 24, 8192, 128` | `220.65 ms` (`14208M`) | `44.46 ms` | `30.66 ms` | **`17.24 ms` (`47.84 T` / `144M`)** | **`2.59×`** | **`1.78×`** | `30.25 ms` | **`15.04 ms` (`54.81 T`)** | **`2.01×`** |
| `1, 24, 16384, 128` | `OOM` (`>24 GiB`) | `175.36 ms` | `121.36 ms` | **`70.17 ms` (`47.01 T` / `288M`)** | **`2.50×`** | **`1.73×`** | `123.61 ms` | **`70.44 ms` (`46.83 T`)** | **`1.75×`** |
| `1, 32, 2048, 128` | `15.42 ms` (`1280M`) | `3.59 ms` | `2.89 ms` | **`1.27 ms` (`54.31 T` / `48M`)** | **`2.93×`** | **`2.29×`** | `2.43 ms` | **`1.38 ms` (`49.77 T`)** | **`1.76×`** |
| `1, 32, 4096, 128` | `60.42 ms` (`4864M`) | `14.94 ms` | `10.90 ms` | **`5.62 ms` (`48.88 T` / `96M`)** | **`2.77×`** | **`1.94×`** | `10.00 ms` | **`5.02 ms` (`54.79 T`)** | **`1.99×`** |
| `1, 32, 8192, 128` | `OOM` (`>24 GiB`) | `61.03 ms` | `42.57 ms` | **`23.30 ms` (`47.20 T` / `192M`)** | **`2.59×`** | **`1.83×`** | `42.69 ms` | **`22.33 ms` (`49.25 T`)** | **`1.91×`** |
| `1, 32, 16384, 128` | `OOM` (`>24 GiB`) | `238.71 ms` | `163.87 ms` | **`94.59 ms` (`46.50 T` / `384M`)** | **`2.53×`** | **`1.73×`** | `166.64 ms` | **`98.36 ms` (`44.71 T`)** | **`1.69×`** |

### 2. LLM Causal GQA (`head_dim ∈ {64, 128}, is_causal=True`)

| Shape (`B, H_q/H_kv, S, D`) | Stock BF16 (VRAM) | `bf16_sdpa(flash)` | `cutlass_2E` | **`SageBF16` (TFLOP/s / VRAM)** | vs `flash` | vs `cutlass_2E` | FP16 CUTLASS | **`SageFP16` (TFLOP/s)** | vs FP16 CUTLASS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1, 32/8, 64, 128` (short-$S$ crossover) | — | **`0.053 ms`** | `0.292 ms` | `0.094 ms` | `0.56×` | **`3.79×`** | — | — | — |
| `1, 32/8, 128, 128` (short-$S$ crossover) | — | **`0.055 ms`** | `0.285 ms` | `0.072 ms` | `0.76×` | **`3.52×`** | — | — | — |
| `1, 32/8, 256, 128` (crossover point) | — | `0.090 ms` | `0.288 ms` | **`0.083 ms`** | **`1.09×`** | **`3.27×`** | — | — | — |
| `2, 32/8, 512, 64` | `1.84 ms` (`181M`) | `0.14 ms` | `0.35 ms` | **`0.11 ms` (`19.41 T` / `8M`)** | **`1.31×`** | **`3.17×`** | `0.21 ms` | **`0.09 ms` (`24.42 T`)** | **`2.37×`** |
| `2, 32/8, 1024, 64` | `7.62 ms` (`652M`) | `0.41 ms` | `0.69 ms` | **`0.22 ms` (`38.33 T` / `15M`)** | **`1.91×`** | **`3.08×`** | `0.45 ms` | **`0.21 ms` (`40.96 T`)** | **`2.15×`** |
| `2, 32/8, 2048, 64` | `29.94 ms` (`2464M`) | `1.55 ms` | `1.80 ms` | **`0.65 ms` (`52.98 T` / `30M`)** | **`2.37×`** | **`2.78×`** | `1.50 ms` | **`0.68 ms` (`50.53 T`)** | **`2.21×`** |
| `1, 32/8, 4096, 64` | `58.12 ms` (`4816M`) | `2.99 ms` | `3.03 ms` | **`1.13 ms` (`60.58 T` / `30M`)** | **`2.62×`** | **`2.68×`** | `2.74 ms` | **`1.19 ms` (`57.71 T`)** | **`2.30×`** |
| `2, 32/8, 512, 128` | `2.40 ms` (`217M`) | `0.29 ms` | `0.53 ms` | **`0.16 ms` (`26.32 T` / `15M`)** | **`1.79×`** | **`3.23×`** | `0.29 ms` | **`0.15 ms` (`27.97 T`)** | **`1.91×`** |
| `2, 32/8, 1024, 128` | `9.57 ms` (`724M`) | `0.95 ms` | `1.20 ms` | **`0.40 ms` (`42.82 T` / `30M`)** | **`2.36×`** | **`3.00×`** | `0.81 ms` | **`0.41 ms` (`42.08 T`)** | **`1.98×`** |
| `2, 32/8, 2048, 128` | `36.32 ms` (`2608M`) | `3.43 ms` | `3.43 ms` | **`1.25 ms` (`54.91 T` / `60M`)** | **`2.83×`** | **`2.74×`** | `2.82 ms` | **`1.39 ms` (`49.37 T`)** | **`2.03×`** |
| `1, 32/8, 4096, 128` | `72.18 ms` (`4960M`) | `7.03 ms` | `5.81 ms` | **`2.21 ms` (`62.23 T` / `60M`)** | **`3.32×`** | **`2.63×`** | `5.58 ms` | **`2.49 ms` (`55.14 T`)** | **`2.24×`** |
| `1, 64/8, 512, 128` | `2.35 ms` (`213M`) | `0.30 ms` | `0.51 ms` | **`0.16 ms` (`27.14 T` / `14M`)** | **`1.89×`** | **`3.24×`** | `0.29 ms` | **`0.15 ms` (`29.33 T`)** | **`1.99×`** |
| `1, 64/8, 1024, 128` | `9.38 ms` (`716M`) | `0.94 ms` | `1.15 ms` | **`0.38 ms` (`45.59 T` / `27M`)** | **`2.48×`** | **`3.06×`** | `0.80 ms` | **`0.40 ms` (`43.10 T`)** | **`2.01×`** |
| `1, 64/8, 2048, 128` | `36.01 ms` (`2592M`) | `3.48 ms` | `3.38 ms` | **`1.22 ms` (`56.42 T` / `54M`)** | **`2.96×`** | **`2.77×`** | `2.80 ms` | **`1.37 ms` (`50.16 T`)** | **`2.04×`** |
| `1, 64/8, 4096, 128` | `148.58 ms` (`9824M`) | `14.55 ms` | `11.94 ms` | **`4.53 ms` (`60.63 T` / `108M`)** | **`3.53×`** | **`2.63×`** | `10.69 ms` | **`5.05 ms` (`54.46 T`)** | **`2.12×`** |

### 3. Autoregressive Decode (`SageKVCache` + Split-KV, `S_q=1, GQA 32/8`, Paired ABBA `n=25`)

Each step measures incremental `cache.append(k_new, v_new)` + `cache.attention(q_dec)` (`BF16` I/O) vs full-sequence `turing_sage_attention` re-quantization (`SageFull`) and `bf16_sdpa(mode="flash")`:

| Shape (`M, S_kv, D`) | `SageFull` Requant (Scratch) | `bf16_sdpa(flash)` | `SageKVCache` `SplitKV=1` | **`SageKVCache` `SplitAuto` (Scratch)** | vs `SageFull` | vs `flash` | `cos` vs FP32 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `M=1, S_kv=2048, D=128` | `0.158 ms` (`6.3 MiB`) | `0.369 ms` | `0.076 ms` | **`0.052 ms` (`0.26 MiB`)** | **`3.06×`** | **`7.25×`** | `0.99996` |
| `M=8, S_kv=2048, D=128` | `0.598 ms` (`50.1 MiB`) | `0.842 ms` | `0.115 ms` | **`0.117 ms` (`0.06 MiB`)** | **`5.12×`** | **`7.09×`** | `0.99995` |
| `M=32, S_kv=2048, D=128` | `2.424 ms` (`200.4 MiB`) | `3.225 ms` | `0.393 ms` | **`0.399 ms` (`0.25 MiB`)** | **`6.07×`** | **`8.08×`** | `0.99996` |
| `M=1, S_kv=4096, D=128` | `0.281 ms` (`12.3 MiB`) | `0.711 ms` | `0.132 ms` | **`0.061 ms` (`0.26 MiB`)** | **`4.63×`** | **`11.57×`** | `0.99995` |
| `M=8, S_kv=4096, D=128` | `1.180 ms` (`98.1 MiB`) | `1.695 ms` | `0.199 ms` | **`0.202 ms` (`0.06 MiB`)** | **`5.86×`** | **`8.40×`** | `0.99995` |
| `M=32, S_kv=4096, D=128` | `4.737 ms` (`392.5 MiB`) | `6.338 ms` | `0.748 ms` | **`0.755 ms` (`0.25 MiB`)** | **`6.27×`** | **`8.42×`** | `0.99996` |
| `M=1, S_kv=8192, D=128` | `0.557 ms` (`24.3 MiB`) | `1.395 ms` | `0.237 ms` | **`0.090 ms` (`0.26 MiB`)** | **`6.17×`** | **`16.93×`** | `0.99995` |
| `M=8, S_kv=8192, D=128` | `2.409 ms` (`194.1 MiB`) | `3.305 ms` | `0.367 ms` | **`0.371 ms` (`0.06 MiB`)** | **`6.49×`** | **`8.89×`** | `0.99995` |
| `M=1, S_kv=8192, D=64` | `0.348 ms` (`12.1 MiB`) | `0.811 ms` | `0.238 ms` | **`0.061 ms` (`0.21 MiB`)** | **`5.68×`** | **`13.20×`** | `0.99996` |
| `M=8, S_kv=8192, D=64` | `1.147 ms` (`97.1 MiB`) | `1.923 ms` | `0.270 ms` | **`0.210 ms` (`0.29 MiB`)** | **`5.46×`** | **`9.12×`** | `0.99996` |

### 4. Incremental `SageKVCache` K-Smoothing Trade-Off (`smooth_k` Frozen Mean vs Running Mean vs Unsmoothed)

To preserve **exact softmax shift invariance** ($Q \cdot (K_s - \mu_0) = Q \cdot K_s - Q \cdot \mu_0$) without re-quantizing prior cached keys, `SageKVCache(smooth_k=True)` freezes $\mu_0$ from the initial prefill chunk (`S >= 2`, or caller-supplied `mean_k`) and subtracts that constant $\mu_0$ from every appended decode key. Updating a running mean $\mu_t$ mid-stream without re-quantizing `K[0..t-1]` subtracts *different* vectors across token positions and **breaks softmax invariance** whenever channel means drift (`S_pre=1024 + 256` incremental decode steps, `GQA 32/8, D=128`):

| Key Distribution (`±18` Channel Bias) | `smooth_k=False` (`cos` / `rel_frob`) | Uncompensated Running-Mean (`cos` / `rel_frob`) | **`SageKVCache(smooth_k=True)` Frozen $\mu_0$** | Full-Recompute `sage_sm75` Oracle |
|---|---:|---:|---:|---:|
| Stationary biased-$K$ | `0.998967` / `4.553e-2` | `0.999969` / `7.878e-3` | **`0.999950` / `1.001e-2` (`4.55×` lower vs unsmooth)** | `0.999927` / `1.210e-2` |
| Drifting biased-$K$ (`+3σ` drift over decode) | `0.998832` / `4.833e-2` | `0.995865` / `9.493e-2` (**broken invariance**) | **`0.999907` / `1.365e-2` (`3.54×` lower vs unsmooth)** | `0.999870` / `1.612e-2` |

*(Note: `SageKVCache(smooth_k=True)` slightly beats full-recompute `turing_sage_attention` in `rel_frob` because `SageKVCache` stores exact **per-token** `scale_k` rather than `BLK_K=64` block scales. If initialized empty with `S_new=1` and no `mean_k`, `SageKVCache` leaves `mean_k` unset rather than freezing noisy single-token `K - K = 0`.)*

### 5. Pass #3A Full-`IMMA` Long-Sequence Video DiT (`B=1, H=56, D=128`, `S=4,096..62,076`, Non-Causal BF16)

Paired ABBA benchmarks (`benchmarks/bench_pass3_sage2.py`, 200 W NVIDIA TITAN RTX, `1560–1620 MHz` SM / `6500 MHz` Mem under sustained load) comparing `bf16_sdpa(mode="flash")`, prior Pass #2 `sage_sm75` (`eb501a8`), L2+`EX2`-upgraded `sage_sm75(pv_quant="fp16")`, and Full-`IMMA` **`sage_sm75(pv_quant="int8", smooth_v=True)`**:

| Sequence Length `S` (`B=1, H=56, D=128`) | `bf16_sdpa(flash)` (TFLOP/s) | Prior `sage_sm75` (`eb501a8`) | `sage_sm75(pv="fp16")` (VRAM) | **`sage_sm75(pv="int8")` (TFLOP/s / VRAM)** | vs `flash` | vs `eb501a8` | vs `pv="fp16"` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `S = 4,096` | `27.60 ms` (`17.43 T`) | `10.43 ms` (`46.14 T`) | `8.37 ms` (`57.45 T` / `168M`) | **`6.48 ms` (`74.21 T` / `140M`)** | **`4.26×`** | **`1.61×`** | **`1.29×`** |
| `S = 4,300` (unaligned) | `32.00 ms` (`16.57 T`) | — | `9.27 ms` (`57.17 T` / `179M`) | **`7.47 ms` (`70.96 T` / `149M`)** | **`4.28×`** | — | **`1.24×`** |
| `S = 8,192` | `105.79 ms` (`18.19 T`) | `41.41 ms` (`46.47 T`) | `32.44 ms` (`59.32 T` / `336M`) | **`24.55 ms` (`78.39 T` / `280M`)** | **`4.31×`** | **`1.69×`** | **`1.32×`** |
| `S = 16,384` | `408.36 ms` (`18.85 T`) | `164.17 ms` (`46.88 T`) | `122.73 ms` (`62.71 T` / `672M`) | **`97.18 ms` (`79.20 T` / `560M`)** | **`4.20×`** | **`1.69×`** | **`1.26×`** |
| `S = 32,768` | `1,598.88 ms` (`19.25 T`) | `649.46 ms` (`47.40 T`) | `480.81 ms` (`64.03 T` / `1345M`) | **`394.77 ms` (`77.99 T` / `1121M`)** | **`4.05×`** | **`1.65×`** | **`1.22×`** |
| **`S = 62,076` (Video DiT)** | `5,808.36 ms` (`19.02 T`) | `2,334.44 ms` (`47.33 T`) | `1,737.38 ms` (`63.59 T` / `2547M`) | **`1,554.81 ms` (`71.06 T` / `2123M`)** | **`3.74×`** | **`1.50×`** | **`1.12×`** |
| **50-Call Video DiT Step (`S=62,076`)** | `290.42 s/step` | `116.72 s/step` | `86.87 s/step` | **`77.74 s/step` (`-38.98 s` vs `eb501a8`)** | **`-212.68 s`** | **`-38.98 s`** | **`-9.13 s`** |

Additional Pass #3A Multi-Regime & Parity Highlights (`15/15` unit test suites pass, `0` non-finite outputs):
- **Causal GQA & `D=64` Speedups:** Reaches **`84.80 TFLOP/s`** (`0.81 ms`, `3.07×` vs `flash`) on `[1, 32/8, 4096, 64]` causal GQA and **`66.15 TFLOP/s`** (`2.08 ms`, `1.27×` vs `pv="fp16"`, `3.63×` vs `flash`) on `[1, 32/8, 4096, 128]` causal GQA.
- **Full-`IMMA` Numerical Quality (`pv_quant="int8", smooth_v=True` vs IEEE FP32 SDPA):**
  - `N(0, 1)` `[1, 56, 62076, 128]` non-causal BF16: **`cos = 0.999813`**, `rel_frob = 1.93e-2` (`0` non-finite; per-row local-max `P` scaling cuts `rel_frob` `3.16×` vs fixed `127.0` tile `P` scaling `cos = 0.998147`).
  - Channel-biased & skewed DiT `V` (`±50..55` channel bias): `cos = 0.999999` vs FP32, with `smooth_v=True` cutting isolated `P·V` L1 error by **`3.6×–6.6×`** and `rel_frob` by **`2.2×–3.0×`** vs `smooth_v=False`.
  - Adversarial `±8e4` BF16 `V` outliers (`[1, 32/8, 1029, 128]` causal + non-causal): **`0` non-finite**, **`cos = 0.999996–1.000000`**, `rel_frob = 2.97e-3`.

## Honest Regime Crossover Summary (`sage_sm75` vs `bf16_sdpa`)

- **Where `sage_sm75` wins (`S >= 256` forward inference across DiT/video & causal GQA):**
  - **`pv_quant="int8"` (Full-`IMMA` SageAttention-2):** Fastest path for long-sequence DiT / video diffusion and prefill (`71.1–84.8 TFLOP/s` on 200 W TITAN RTX), beating `bf16_sdpa(mode="flash")` by **`3.74×–4.31×`** on `H=56, D=128` Video DiT (`S=4,096..62,076`), cutting `S=62,076` 50-call step attention time by **`38.98 s`** vs Pass #2 `sage_sm75` (`1.50×`) while saving **`424 MiB`** of temporary `V` workspace (`1,274 MiB` vs `1,698 MiB` scratch).
  - **`pv_quant="fp16"` (SageAttention-1, default):** Preserves lossless $2^E$ FP16 `V` mantissa precision (`cos ≈ 0.99992` vs `0.99981` on zero-mean Gaussian) while still reaching **`57.5–64.0 TFLOP/s`** (`3.34×` faster than `flash` at `S=62,076`) thanks to L2 KV-head CTA grouping and single-instruction SFU `ex2.approx`.
  - Beats raw **FP16 CUTLASS `mem_efficient` SDPA** by **`1.69×–2.6×`** on non-causal MHA DiT and **`1.91×–3.0×`** on causal GQA.
  - **Autoregressive GQA Decode (`SageKVCache` + Split-KV, `S_q=1`):** Beats `bf16_sdpa(mode="flash")` by **`7.09×–16.93×`** (`0.052–0.399 ms` across `M=1..32, S_kv=2048..8192`) and full-recompute `sage_sm75` by **`3.06×–6.49×`**, cutting persistent KV cache VRAM by **`24.2%`** and per-step attention scratch to **`0.06–0.29 MiB`**.
- **Where `bf16_sdpa` still earns its place (do NOT blindly replace `bf16_sdpa` here):**
  1. **Autograd Backward / Training (`dQ, dK, dV`):** `sage_sm75` is a forward-only quantized inference kernel; training and LoRA fine-tuning require `bf16_sdpa` (`mode="flash"` for `D=64` / short `D=128`, `mode="cutlass_microscaled"` for `D=128, S >= 1024` `fwd+bwd`).
  2. **Very Short Sequences (`S <= 128`):** At `S=64` (`0.094 ms` vs `0.053 ms`, `0.56×`) and `S=128` (`0.072 ms` vs `0.055 ms`, `0.76×`), `bf16_sdpa(mode="flash")` is faster because single-kernel register $2^E$ micro-scaling avoids `sage_sm75`'s $O(S \cdot D)$ pre-pass kernel launch overhead (~`40 µs`); `sage_sm75` overtakes `flash` starting at **`S = 256` (`1.09×`)**.
  3. **Lossless Mantissa Precision & Zero-Scratch VRAM:** `sage_sm75` is an 8-bit quantized approximation (`cos ≈ 0.99992` for `pv_quant="fp16"` and `cos ≈ 0.99981` for `pv_quant="int8"`, `rel_frob ≈ 1.2e-2–1.9e-2`) and allocates $O(S \cdot D)$ temporary buffers (`q_int8`, `k_int8`, and `v_fp16` / `v_int8_t`), whereas `bf16_sdpa(mode="flash")` preserves all 7 BF16 mantissa bits losslessly (`rel_frob ≈ 5.3e-5`) with zero temporary global workspace.
