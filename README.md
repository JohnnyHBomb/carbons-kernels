# Carbon's Kernels

A pack of custom CUDA C++20 / inline-PTX Tensor Core kernels engineered specifically for **NVIDIA Turing (`sm_75`)** GPUs (TITAN RTX, Quadro RTX 8000 / 6000 / 5000, Tesla T4, RTX 20-series).

Modern LLM training and inference stacks assume Ampere (`sm_80`), Ada (`sm_89`), or Blackwell (`sm_100` / `sm_120`) hardware extensions—native BF16 MMA, FP8 Tensor Cores, MXFP4/NVFP4 block-scaled Tensor Cores, and FlashAttention—and silently fall back to scalar FP32 CUDA cores or overflow-prone naive FP16 casts on Turing. **Carbon's Kernels** brings these modern numeric formats and fused attention primitives back onto Turing's full-rate **`HMMA.1688.F32`** (FP16-in / FP32-acc) and **`IMMA.8816.S32`** (2×-rate INT8) Tensor Cores with zero precision loss and strict SASS verification.

## Kernel Pack Roadmap & Qualification Status

| Kernel Module | Format / Primitive Emulated | Target Turing Pipe | Status | Measured SM 7.5 Gain (200 W TITAN RTX) |
|---|---|---|---|---|
| `carbons_kernels.bf16_tc` | **BF16** micro-scaled GEMM & LoRA autograd (`2^E` exact exponent shift, safe to `1e20` / `1e-20`) | `HMMA.1688.F32` + `LDSM` | **Qualified** (`190/190` parity, `0` spills) | **`5.0×–5.5×`** LoRA fwd+bwd; **`6.3×–9.0×`** cached-weight GEMM (`49–61 TFLOPS` vs `6.7–7.8` stock PyTorch BF16) |
| `carbons_kernels.fp8_tc` | **Ada FP8** (`E4M3` / `E5M2`, per-tensor / per-channel / block-128) W8A16 & W8A8 GEMM | `HMMA.1688.F32` (lossless FP8→FP16 register unpack) | In development (`feat/fp8-tc`) | Pending qualification |
| `carbons_kernels.mxfp4_tc` | **Blackwell MXFP4 / NVFP4** (`E2M1` + `E8M0` / `E4M3` block scales) W4A16 & W4A8 GEMM | `HMMA.1688.F32` **and** 2×-rate exact-integer `IMMA.8816.S32` (`E2M1 × 2 ∈ [-12, 12] ⊂ INT8`) | In development (`feat/mxfp4-tc`) | Pending qualification |
| `carbons_kernels.bf16_sdpa` | **BF16 Micro-Scaled Flash/Tiled SDPA** (GQA, causal, outlier-safe) + fused BF16 RMSNorm / RoPE / SwiGLU | `HMMA.1688.F32` online softmax (replaces unfused SM 7.5 math SDPA fallback) | In development (`feat/bf16-sdpa`) | Pending qualification |

## Qualification & Hill-Climbing Workflow

Every kernel in Carbon's Kernels follows a three-stage verification gate before merging to `main`:

1. **Offline SASS Audit (`carbons_kernels.common.sass_audit`):** Compiles cleanly for `sm_75` (`CUDA_VISIBLE_DEVICES=""`), confirms expected Tensor Core (`HMMA.1688.F32` / `IMMA.8816.S32`) and `LDSM` instruction emission, and checks for **zero register spills** (`STL=0, LDL=0`).
2. **Adversarial Numerical Parity:** Validated against IEEE FP32 (and FP64 on small shapes) across unit normals, unaligned shapes, extreme LLM outliers (`1e5–1e6`, `1e20`), and subnormal-adjacent values (`1e-20`) with `0` non-finite outputs.
3. **ABBA CUDA-Event Benchmarking & Stack Testing:** Paired ABBA CUDA-event timing with live GPU clock/power/thermal telemetry. Once individual kernels clear qualification, they are tested together in full Transformer block **stack tests** to measure which combinations genuinely compound end-to-end before systematic **hill climbing**.

## Quick Start

```bash
pip install -e .
```

```python
import torch
from carbons_kernels.bf16_tc import turing_bf16_gemm, prepack_bf16_weight, TuringBF16FrozenLinearFunction

x = torch.randn(2048, 2880, device="cuda", dtype=torch.bfloat16)
w = torch.randn(4096, 2880, device="cuda", dtype=torch.bfloat16)

# Dynamic micro-scaled BF16 GEMM on SM 7.5 Tensor Cores
y = turing_bf16_gemm(x, w, transpose_b=True, mode="rowcol_cublas", out_dtype="bf16")

# Frozen-weight LoRA base projection (prepacked once, fwd + dX backward)
packed = prepack_bf16_weight(w, mode="rowcol_cublas")
y_lora = TuringBF16FrozenLinearFunction.apply(x, packed)
```

## Requirements

- NVIDIA Turing GPU (`sm_75`: TITAN RTX, Quadro RTX 8000/6000/5000, Tesla T4, RTX 20-series)
- CUDA Toolkit (`nvcc`, `cuobjdump`) with `sm_75` support
- PyTorch with CUDA support

## License

MIT — see [LICENSE](LICENSE).
