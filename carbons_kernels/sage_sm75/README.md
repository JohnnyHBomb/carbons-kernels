# `sage_sm75` — SM 7.5 Turing SageAttention-1 (`IMMA.8816.S8.S8` + `HMMA.1688.F32`)

Status: **Qualified on SM 7.5 (200 W NVIDIA TITAN RTX).**

## Problem & Architecture

Upstream SageAttention-1/2 rejects Turing (`sm_75`) GPUs (`SM < 8.0`), yet Turing silicon natively features **2×-rate INT8 Tensor Cores (`IMMA.8816.S8.S8` / `mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32`)** alongside **full-rate FP16-in / FP32-accumulate Tensor Cores (`HMMA.1688.F32` / `mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32`)**. On long-sequence video / image Diffusion Transformers (DiT: `S ∈ {2048, 4096, 8192, 16384}`, `D=128`, non-causal) and causal GQA LLMs, `Q @ Kᵀ` accounts for half of all attention FLOPs.

`carbons_kernels.sage_sm75` implements a spill-free SM 7.5 **SageAttention-1** forward pipeline supporting `head_dim ∈ {64, 128}`, `is_causal ∈ {False, True}`, MHA & GQA (`H_q % H_kv == 0`), arbitrary unaligned `(S_q, S_kv)`, strided `[B, S, H, D].transpose(1, 2)` views, and `BF16` / `FP16` inputs with `BF16` / `FP16` / `FP32` outputs:

1. **Vectorized $O(S \cdot D)$ Pre-Pass (`LDG.E.128`):**
   - **SageAttention K-Smoothing (`smooth_k=True`, default):** Deterministic split-$S$ FP32 reduction computes per-KV-head channel mean $\mu_K \in \mathbb{R}^{B \times H_{kv} \times D}$ over valid tokens $0 \le s < S_{kv}$ and centers $\tilde{K} = K - \mu_K$ prior to symmetric INT8 quantization. Because $\text{softmax}((Q \tilde{K}^\top) \cdot \text{scale}) = \text{softmax}(Q K^\top \cdot \text{scale} - c_i \mathbf{1}^\top)$, K-smoothing is mathematically invariant to softmax while eliminating DC channel biases that otherwise dominate INT8 dynamic range.
   - **Per-Block Symmetric INT8 `Q` and `K` Quantization:** Quantizes `Q` per 16-row warp tile (`BLK_Q = 16`) and `K` per 64-row tile (`BLK_K = 64`), zero-padding sequence tails to 64-row multiples so all downstream Tensor Core global loads execute unconditional 16-byte `LDG.E.128` instructions.
   - **Lossless Per-KV-Head $2^E$ `V` Micro-Scaling (`BF16 -> FP16`):** When `V` is `bfloat16`, shifts each `(b, h_kv)` head by an exact power of two $2^{-E}$ into `float16` (preserving all 7 BF16 mantissa bits while preventing `1e5+` BF16 outliers from overflowing FP16's `65,504` ceiling). When `V` is already `float16`, this pre-pass is bypassed completely (zero copy, zero extra VRAM).
2. **Fused Online-Softmax Kernel (`sm75_sage_attn_fwd_kernel`, `Br=64, Bc=64, 128 threads`):**
   - **`Q @ Kᵀ` on 2×-rate `IMMA.8816.S8.S8`:** Stages 16-row INT8 `Q` fragments permanently in registers (`16` regs/thread at `D=128`, half of FP16) and streams `Bc=64` INT8 `K` tiles through bank-conflict-free XOR-swizzled shared memory (`LDSM` + `mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32`) into exact `int32` accumulators, dequantizing per tile by `scale_q * scale_k * sm_scale * log2(e)` into `fp32`.
   - **Base-2 FP32 Online Softmax (`exp2f`):** Folds $\log_2(e)$ into the tile scale so online softmax executes single-instruction SFU `EX2.APPROX` without allocating $O(S^2)$ scores. Skips per-element bounds/mask predicates on interior causal tiles (`kv_start + 63 <= q_start`) and reverses causal CTA block order (longest KV loops scheduled first).
   - **`P @ V` on Full-Rate `HMMA.1688.F32` + `LDSM.trans`:** Accumulates `P_fp16 @ V_fp16` directly into FP32 output registers while prefetching `K_int8[kt + 1]` in parallel behind the `1,024`-cycle `HMMA` mainloop, rescaling by $2^{+E} / \ell_i$ on epilogue store.

## API Usage

```python
import torch
from carbons_kernels.sage_sm75 import turing_sage_attention

q = torch.randn(1, 24, 4096, 128, device="cuda", dtype=torch.bfloat16)
k = torch.randn(1, 24, 4096, 128, device="cuda", dtype=torch.bfloat16)
v = torch.randn(1, 24, 4096, 128, device="cuda", dtype=torch.bfloat16)

out = turing_sage_attention(q, k, v, is_causal=False, smooth_k=True)
```

## Offline SASS & Resource Audit (`sm_75`)

- **`IMMA.8816.S8.S8`:** `768` instructions
- **`HMMA.1688.F32`:** `768` instructions
- **`LDSM`:** `336` instructions
- **`LDG.E.128` / `STS.128`:** `208` / `152` instructions
- **Register Spills / Stack:** **`0` (`STL=0, LDL=0, STACK=0` across all 26 compiled kernels)**
  - `sm75_sage_attn_fwd_kernel<64, ...>`: `127–128` regs, `8,192 B` (`8 KiB`) smem (`4 CTAs / SM`, `50%` warp occupancy)
  - `sm75_sage_attn_fwd_kernel<128, ...>`: `196–212` regs, `16,384 B` (`16 KiB`) smem (`2 CTAs / SM`, `Bc=64`)
  - Pre-pass kernels (`quant_q`, `quant_k`, `k_channel_mean`, `pack_v_pow2`): `25–64` regs, `0–8,192 B` smem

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

## Honest Regime Crossover Summary (`sage_sm75` vs `bf16_sdpa`)

- **Where `sage_sm75` wins (`S >= 256` forward inference across DiT/video & causal GQA):**
  - Beats `bf16_sdpa(mode="cutlass_microscaled")` by **`1.73×–2.31×`** on long DiT non-causal shapes (`S=2048..16384, D=128`) and **`2.63×–3.79×`** on causal GQA (`S=64..4096`), closing the long-sequence `D=128` gap where `bf16_sdpa(mode="flash")` previously trailed CUTLASS (`0.78×–0.98×`) and turning it into a **`1.73×–2.31×` lead** (`46.5–62.2 TFLOP/s` on a 200 W TITAN RTX).
  - Beats raw **FP16 CUTLASS `mem_efficient` SDPA** by **`1.69×–2.01×`** on non-causal MHA DiT and **`1.91×–2.37×`** on causal GQA (combining 2×-rate `IMMA.8816.S8.S8` `Q·Kᵀ` with zero-copy native GQA indexing).
  - Beats Stock PyTorch BF16 math SDPA by **`12.5×–51.4×`** while cutting peak VRAM at `S=8192` from `14,208 MiB` to `144 MiB` (`98.7×` reduction) and running `S=16384` cleanly in `288–384 MiB` where Stock BF16 OOMs on 24 GiB.
- **Where `bf16_sdpa` still earns its place (do NOT blindly replace `bf16_sdpa` here):**
  1. **Autograd Backward / Training (`dQ, dK, dV`):** `sage_sm75` is a forward-only quantized inference kernel; training and LoRA fine-tuning require `bf16_sdpa` (`mode="flash"` for `D=64` / short `D=128`, `mode="cutlass_microscaled"` for `D=128, S >= 1024` `fwd+bwd`).
  2. **Very Short Sequences (`S <= 128`):** At `S=64` (`0.094 ms` vs `0.053 ms`, `0.56×`) and `S=128` (`0.072 ms` vs `0.055 ms`, `0.76×`), `bf16_sdpa(mode="flash")` is faster because single-kernel register $2^E$ micro-scaling avoids `sage_sm75`'s $O(S \cdot D)$ pre-pass kernel launch overhead (~`40 µs`); `sage_sm75` overtakes `flash` starting at **`S = 256` (`1.09×`)**.
  3. **Lossless Mantissa Precision & Zero-Scratch VRAM:** `sage_sm75` is an 8-bit `Q·Kᵀ` approximation (`cos ≈ 0.99992–0.99995`, `rel_frob ≈ 1.0e-2–1.2e-2`, dropping to `cos ≈ 0.994–0.996` under simultaneous unscaled `1e5 Q × 5e4 K` `~1e9` logit spikes) and allocates $O(S \cdot D)$ temporary buffers (`q_int8`, `k_int8`, and for BF16 `v_fp16`), whereas `bf16_sdpa(mode="flash")` preserves all 7 BF16 mantissa bits losslessly (`rel_frob ≈ 5.3e-5`) with zero temporary global workspace.
