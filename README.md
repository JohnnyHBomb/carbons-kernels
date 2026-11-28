# Carbon's Kernels

A pack of custom CUDA C++20 / inline-PTX Tensor Core kernels engineered specifically for **NVIDIA Turing (`sm_75`)** GPUs (TITAN RTX, Quadro RTX 8000 / 6000 / 5000, Tesla T4, RTX 20-series).

Modern LLM training and inference stacks assume Ampere (`sm_80`), Ada (`sm_89`), or Blackwell (`sm_100` / `sm_120`) hardware extensions—native BF16 MMA, FP8 Tensor Cores, MXFP4/NVFP4 block-scaled Tensor Cores, and FlashAttention—and silently fall back to scalar FP32 CUDA cores or overflow-prone naive FP16 casts on Turing. **Carbon's Kernels** brings these modern numeric formats and fused attention primitives back onto Turing's full-rate **`HMMA.1688.F32`** (FP16-in / FP32-acc) and **`IMMA.8816.S32`** (2×-rate INT8) Tensor Cores with zero precision loss and strict SASS verification.

## Kernel Pack Roadmap & Qualification Status

| Kernel Module | Format / Primitive Emulated | Target Turing Pipe | Status | Measured SM 7.5 Gain (200 W TITAN RTX) |
|---|---|---|---|---|
| `carbons_kernels.bf16_tc` | **BF16** micro-scaled GEMM & Shared-Scale Tensor Core LoRA (`2^E` exact exponent shift, `M, N, K <= 2^30`, `include_bwd=False` 2× inference VRAM cut) | `HMMA.1688.F32` + `LDSM` | **Qualified** (`190/190` + `>65k` DiT parity, `0` spills) | **`7.39×`** block LoRA `fwd+bwd` (`37.5 ms` vs `277.0 ms` stock BF16); **`6.3×–9.0×`** cached-weight GEMM (`49–61 TFLOPS`) |
| `carbons_kernels.fp8_tc` | **Ada FP8** (`E4M3` / `E5M2`, per-tensor / per-channel / DeepSeek block-128) W8A16 & W8A8 GEMM + LoRA | `HMMA.1688.F32` (branchless SWAR `PRMT` unpack) | **Qualified** (`10/10` suites, `256/256` bit-exact, `0` spills) | **`4.8×–14.0×`** decode & **`5.6×–10.8×`** prefill (**up to `74.2 TFLOPS`**) vs PyTorch BF16 W8A16; **`4.6×–8.8×`** block-128 decode; **`5.3×`** LoRA at 2× lower VRAM |
| `carbons_kernels.mxfp4_tc` | **Blackwell MXFP4 / NVFP4** (`E2M1` + `E8M0` / `E4M3` block scales) W4A16 & W4A8 GEMM | `HMMA.1688.F32` **and** 2×-rate exact-integer `IMMA.8816.S8.S8` (`E2M1 × 2 ∈ [-12, 12] ⊂ INT8`) | **Qualified** (`9/9` suites, `0` non-finite, `0` spills) | **`21×–40.3×`** decode vs dequant+cuBLAS (**`1.19×–1.68×` faster than raw FP16 cuBLAS**); **`5.2×`** vs BF16 prefill (`38.5 TOPS` on `imma`, `3.76×` smaller weights) |
| `carbons_kernels.bf16_sdpa` | **BF16 Micro-Scaled Flash/Tiled SDPA** (GQA, causal, fwd+bwd) + fused BF16 RMSNorm / SwiGLU / RoPE | `HMMA.1688.F32` online softmax + `LDG.E.128` fused primitives | **Qualified** (27 kernels, `0` spills) | **`10.5×–21.6×`** SDPA fwd (`9,824 → 64 MiB` VRAM at `S=4096`), **`5.5×–8.6×`** fwd+bwd (`D=64`); **RMSNorm `8.6×` (`518 GB/s`)**, **SwiGLU `1.67×` (`568 GB/s`)** |
| `carbons_kernels.sage_sm75` | **Turing SageAttention-1** (per-block INT8 `Q·Kᵀ` + K-smoothing + FP32 online softmax + `2^E` micro-scaled `P·V`) | 2×-rate `IMMA.8816.S8.S8` + `HMMA.1688.F32` | **Qualified** (26 kernels, `6/6` parity, `0` spills) | **`46.5–62.2 TFLOP/s`** (`1.7×–2.4×` faster than native FP16 CUTLASS, `12.5×–51.4×` over Stock BF16, `98.7×` less VRAM at `S=8192`, `S=16384` in `288–384 MiB`) |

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
from carbons_kernels.bf16_tc import (
    TuringBF16LoRALinear,
    prepack_bf16_weight,
    turing_bf16_gemm,
    turing_bf16_gemm_prepacked_b,
)

x = torch.randn(2048, 2880, device="cuda", dtype=torch.bfloat16)
w = torch.randn(4096, 2880, device="cuda", dtype=torch.bfloat16)

# Dynamic micro-scaled BF16 GEMM on SM 7.5 Tensor Cores (supports M, N, K > 65,536)
y = turing_bf16_gemm(x, w, transpose_b=True, mode="rowcol_cublas", out_dtype="bf16")

# Inference-only prepacked weight (include_bwd=False cuts static weight VRAM by 2.0x)
packed_inf = prepack_bf16_weight(w, mode="rowcol_cublas", include_bwd=False)
y_inf = turing_bf16_gemm_prepacked_b(x, packed_inf, forward_nt=True, out_dtype="bf16")

# Shared-scale Tensor Core LoRA (reuses 2^E-shifted x_fp16 & dy_fp16 across Base + LoRA)
packed_bwd = prepack_bf16_weight(w, mode="rowcol_cublas", include_bwd=True)
lora_proj = TuringBF16LoRALinear(packed_bwd, rank=32, alpha=64.0)
y_lora = lora_proj(x.requires_grad_(True))
```

## Requirements

- NVIDIA Turing GPU (`sm_75`: TITAN RTX, Quadro RTX 8000/6000/5000, Tesla T4, RTX 20-series)
- CUDA Toolkit (`nvcc`, `cuobjdump`) with `sm_75` support
- PyTorch with CUDA support

## License

MIT — see [LICENSE](LICENSE).
