# Carbon's Kernels

A pack of custom CUDA C++20 / inline-PTX Tensor Core kernels engineered specifically for **NVIDIA Turing (`sm_75`)** GPUs (TITAN RTX, Quadro RTX 8000 / 6000 / 5000, Tesla T4, RTX 20-series).

Modern LLM training and inference stacks assume Ampere (`sm_80`), Ada (`sm_89`), or Blackwell (`sm_100` / `sm_120`) hardware extensions—native BF16 MMA, FP8 Tensor Cores, MXFP4/NVFP4 block-scaled Tensor Cores, and FlashAttention—and silently fall back to scalar FP32 CUDA cores or overflow-prone naive FP16 casts on Turing. **Carbon's Kernels** brings these modern numeric formats and fused attention primitives back onto Turing's full-rate **`HMMA.1688.F32`** (FP16-in / FP32-acc) and **`IMMA.8816.S32`** (2×-rate INT8) Tensor Cores with zero precision loss and strict SASS verification.

## Kernel Pack Roadmap & Qualification Status

| Kernel Module | Format / Primitive Emulated | Target Turing Pipe | Status | Measured SM 7.5 Gain (200 W TITAN RTX) |
|---|---|---|---|---|
| `carbons_kernels.bf16_tc` | **BF16** micro-scaled GEMM, fused `RMSNorm`/`Residual+RMSNorm`/`SwiGLU`/`Transpose` + `2^E` pack, shared-`x` QKV/MLP & Shared-Scale Tensor Core LoRA (`M, N, K <= 2^30`, `include_bwd=False` 2× inference VRAM cut) | `HMMA.1688.F32` + `LDSM` | **Qualified** (57 kernels, `0` spills) | **`7.39×`** block LoRA `fwd+bwd` (`37.5 ms` vs `277.0 ms` stock BF16); **`+7%–13%`** fused DiT/Prefill block speedup over `S4` (`0-ULP` parity, **`-38% to -46%` ActMiB**); **`6.3×–9.0×`** cached GEMM (`49–61 TFLOPS`) |
| `carbons_kernels.fp8_tc` | **Ada FP8** (`E4M3` / `E5M2`, per-tensor / per-channel / DeepSeek block-128), **OCP MXFP8** (`UE8M0`), & **Zero-Sync Grouped MoE** (`turing_mxfp8_moe`, `turing_fp8_block128_moe`) + LoRA | `HMMA.1688.F32` (branchless SWAR `PRMT` unpack) | **Qualified** (98 kernels, `15/15` suites, `0` spills) | **`4.8×–14.0×`** dense decode & **`5.6×–10.8×`** prefill (**up to `74.2 TFLOPS`**); **`turing_mxfp8_gemm`** `5.4×–13.7×` (`0 MiB` unpack); **Grouped MoE `11.1×–30.25×`** (`Inkling-2-Mini` MXFP8 & `Qwen3-30B-A3B` Block-128, **`411–543 GB/s`** decode, `cos >= 0.9999985`) |
| `carbons_kernels.mxfp4_tc` | **Blackwell MXFP4 / NVFP4** (`E2M1` + `E8M0` / `E4M3` block scales) W4A16 & W4A8 GEMM, Fused QKV/SwiGLU, & **Zero-Sync Grouped MoE** (`turing_nvfp4_moe`, `turing_mxfp4_moe`) | `HMMA.1688.F32` **and** 2×-rate exact-integer `IMMA.8816.S8.S8` (`E2M1 × 2 ∈ [-12, 12] ⊂ INT8`) | **Qualified** (127 kernels, `15/15` suites, `0` spills) | **`21×–40.3×`** dense decode (**`1.19×–1.68×` faster than FP16 cuBLAS**); **Grouped MoE `15.7×–30.8×`** on `Inkling-2-Mini` NVFP4 (`0.117 ms` `M=1`, `367 GB/s` `M=4`, `12.0×` `imma` prefill) & **`5.7×–10.6×`** on 128-expert MXFP4 (`387–423 GB/s`, `0` host syncs) |
| `carbons_kernels.bf16_sdpa` | **BF16 Micro-Scaled Flash/Tiled SDPA** (GQA, causal, headroom-safe fwd+bwd) + fused BF16 RMSNorm / SwiGLU / RoPE | `HMMA.1688.F32` online softmax + `LDG.E.128` fused primitives | **Qualified** (36 kernels, `0` spills) | **`10.5×–21.6×`** SDPA fwd (`9,824 → 64 MiB` VRAM at `S=4096`), **`5.5×–8.6×`** fwd+bwd (`6.36 ms` at `S=2048`, `0` NaNs on `8e4` V-spikes); **RMSNorm `8.6×` (`518 GB/s`)**, **SwiGLU `1.67×` (`568 GB/s`)** |
| `carbons_kernels.sage_sm75` | **Turing SageAttention-1/2** (`pv_quant="fp16"` & Full-`IMMA` `pv_quant="int8", smooth_v=True`, L2 KV-head + boustrophedon wave scheduling, SFU `ex2.approx`) + incremental **`SageKVCache`** & **Split-KV decode** | 2×-rate `IMMA.8816.S8.S8` (`Q·Kᵀ` **and** `P·V`) + `HMMA.1688.F32` | **Qualified** (98 kernels, `15/15` suites, `0` spills) | **Up to `79.2 TFLOP/s` (`S=16k`) / `71.1 TFLOP/s` (`S=62,076` Video DiT, `1.50×` over Pass #2 & `3.74×–4.31×` vs `flash`, `cos=0.99981`, `-424 MiB` scratch)**; **`84.8 TFLOP/s`** causal `D=64`; Split-KV decode **`~544 GB/s` (`87%` peak)**, **`7.09×–16.93×`** vs flash |
| `carbons_kernels.int8_tc` | **Direct Per-Row INT8 Weight Linear** (`W8A8` `IMMA.8816` & lossless-activation SWAR `W8A16` `HMMA.1688`, zero weight prepack, fused `s_x * w_scale + bias`, shared-`x_int8` QKV/MLP) | 2×-rate `IMMA.8816.S8.S8` + `HMMA.1688.F32` (`PRMT+HADD2` unpack) | **Qualified** (33 kernels, `9/9` suites, `0` spills) | **`96–116 TOPS`** on large Video DiT projections (**`2.05×`** dual-stream block speedup, **`-1.57 to -3.99 GiB`** workspace VRAM); lossless `w8a16_hmma` (`cos=0.999999`) hits **`7.63×`** on `M=1` AdaLN (`80640×1024`) & **`5.58×–6.76×`** on LLM decode |

## Choosing a Stack (`Lossless` vs `Hybrid` vs `Max-Throughput`)

See **[docs/STACKS.md](docs/STACKS.md)** for ready-to-use Turing (`sm_75`) stack presets across **LLM Inference (Dense & MoE)**, **Long-Sequence Video DiT**, and **BF16/FP8 LoRA Training**, with measured parity, VRAM, and throughput trade-offs. Full paired ABBA benchmark tables live in [benchmarks/STACK_RESULTS.md](benchmarks/STACK_RESULTS.md).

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
