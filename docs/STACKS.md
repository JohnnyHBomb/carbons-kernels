# Turing (`sm_75`) Stack Guide: Lossless vs. Hybrid vs. Max-Throughput

Every workload on NVIDIA Turing (`sm_75` — TITAN RTX, Quadro RTX 8000/6000/5000, Tesla T10, Tesla T4, RTX 20-series) trades off three axes: **numeric fidelity**, **VRAM footprint**, and **wall-clock throughput**. Rather than forcing one default everywhere, Carbon's Kernels provides three clear stack tiers backed by paired ABBA measurements on `sm_75` silicon (see [benchmarks/STACK_RESULTS.md](../benchmarks/STACK_RESULTS.md) for raw tables).

---

## Quick Decision Matrix

| Tier | Accuracy Target (vs IEEE FP32) | Attention Kernel | Dense / MoE Linear Kernels | Best For |
|---|---|---|---|---|
| **1. Lossless (`BF16` Exact)** | Bit-faithful BF16 (`cos >= 0.99999`, `0` NaN on `±8e4` outliers, greedy token parity) | `bf16_sdpa` (`cutlass_microscaled` / `flash`) | `bf16_tc` (`prepack_bf16_weight(..., include_bwd=False)`, fused `RMSNorm`/`SwiGLU` + `2^E` pack) | Reference parity runs, BF16 LoRA training (`L2d_shared_lora`, **`7.39×`** vs stock), zero-drift chatbot inference (`8.8×–10.2×` prefill on T4) |
| **2. Hybrid (Lossless Activations / Quantized Weights or Hybrid Attn)** | Near-lossless (`cos >= 0.9998–0.99999`, Q8-like tiny drift) | `sage_sm75(pv_quant="fp16", smooth_k=True)` or `SageKVCache` | Native checkpoint weights zero-copy: `fp8_tc` (`mode="auto"`, `turing_mxfp8_moe`, `turing_fp8_block128_moe`), `mxfp4_tc` (`mode="auto"` / `"hmma"`, `turing_nvfp4_moe`, `turing_mxfp4_moe`), or `int8_tc(mode="w8a16_hmma")` | Native FP8 / MXFP8 / NVFP4 / MXFP4 MoE chatbots (`Inkling-2-Mini`, `Qwen3-FP8`, `Qwen3-30B-A3B`), FP8 LoRA (`L4b`, `0.25×` base weight VRAM), precision-sensitive DiT modulation layers |
| **3. Max-Throughput (Full `IMMA` 2×-Rate INT8 Pipe)** | Controlled low-bit quant (`cos ~ 0.9995–0.9998`) | `sage_sm75(pv_quant="int8", smooth_k=True, smooth_v=True)` (**`71–85 TFLOP/s`**) + Split-KV decode (**`544 GB/s`**) | `int8_tc(mode="w8a8_imma")` (**`96–116 TOPS`**) for large DiT projections; `mxfp4_tc(mode="imma")` for large-batch (`M >= 32`) W4A8 prefill | Long-sequence Video DiT (`S = 16k–62k`, **`1.34×` faster than Ampere RTX 3090** on RTX 8000), high-batch (`M >= 32`) MoE/dense prefill & decode |

---

## Preset 1 — Lossless Stack (Zero Quantization Drift)

**When to pick:** You have BF16 weights, want greedy-identical outputs vs PyTorch BF16 (or exact BF16 gradients for LoRA fine-tuning), and want to eliminate Turing's scalar FP32 BF16 fallback and `O(S²)` math-SDPA VRAM blowup.

- **Inference (`include_bwd=False`):**
  - Linears: `carbons_kernels.bf16_tc.prepack_bf16_weight(w, mode="rowcol_cublas", include_bwd=False)` + `turing_bf16_gemm_prepacked_b` (cuts prepacked static weight VRAM `2.0×`, exact `1.0×` raw BF16 footprint).
  - Attention: `carbons_kernels.bf16_sdpa.turing_bf16_sdpa` (`flash` / `cutlass_microscaled`, `9,824 -> 64 MiB` at `S=4096`).
  - Primitives: `turing_bf16_rmsnorm_pack`, `turing_bf16_residual_rmsnorm_pack`, `turing_bf16_swiglu_pack` (single-pass fused `2^E` packing, `0-ULP` parity, `-38% to -46%` activation VRAM).
  - **Measured gain:** `8.8×–10.2×` prefill (`S=512..2048`) on 70 W Tesla T4 (`Qwen3-4B`, avoids Stock `S=4096` OOM); `5.7×–6.5×` single-block speedup on TITAN RTX with `0` drift.
- **LoRA Training (`include_bwd=True`):**
  - Base + LoRA: `carbons_kernels.bf16_tc.TuringBF16LoRALinear` (`L2d_shared_lora`), sharing `2^E`-shifted `(x_fp16, s_x)` and `(dy_fp16, s_dy)` across frozen base and LoRA adapters.
  - Attention fwd+bwd: `turing_bf16_sdpa(..., backend="cutlass_microscaled")` (`0` NaNs even on un-normed `±8e4` V-spikes).
  - **Measured gain:** **`7.39×`** block LoRA `fwd+bwd` speedup vs Stock BF16 (`37.48 ms` vs `277.03 ms` at `S=2048`, `dLoRA_rf = 5.19e-3`).

---

## Preset 2 — Hybrid Stack (Native Quantized Weights + Lossless `HMMA` Activations)

**When to pick:** Your checkpoint ships natively in **Ada FP8** (per-channel or DeepSeek/Qwen Block-128), **OCP MXFP8** (`UE8M0`), **Blackwell NVFP4 / MXFP4**, or **INT8**, and you want maximum quality (`cos >= 0.99999`) with zero weight dequantization into HBM.

- **Dense & MoE LLM Inference:**
  - **NVFP4 / MXFP4 Experts:** `carbons_kernels.mxfp4_tc.turing_nvfp4_moe` / `turing_mxfp4_moe(..., mode="auto")` — zero-CPU-sync (`0` `.tolist()`/`nonzero`/`where`), `M <= 16` decode GEMV (`306–423 GB/s`, **`15.7×–30.8×`** on `Inkling-2-Mini`), `M > 16` grouped `HMMA` (`cos >= 0.999997`).
  - **MXFP8 / Block-128 FP8 Experts:** `carbons_kernels.fp8_tc.turing_mxfp8_moe` / `turing_fp8_block128_moe(..., mode="auto")` — zero-CPU-sync, `0` unpacked weight HBM, **`11.1×–30.25×`** speedup (**`411–543 GB/s`** decode, `cos >= 0.9999985`).
  - **Dense FP8 / MXFP8 Projections:** `turing_fp8_gemm(..., mode="auto")` / `turing_mxfp8_gemm(..., mode="auto")` (`fused_rowscale` automatically keeps `M=17..256` faster than BF16 at `0.5×` weight VRAM).
  - **KV Cache & Attention:** `carbons_kernels.sage_sm75.SageKVCache(smooth_k=True)` (`-24.2%` KV VRAM, frozen prefill mean for drift-free long decode, **`~544 GB/s`** Split-KV decode) with `sage_sm75(pv_quant="fp16")` for prefill (`60–64 TFLOP/s`).
  - **Precision-Critical Modulation / AdaLN Layers:** Keep on `bf16_tc` or `int8_tc(mode="w8a16_hmma")` (`cos = 0.999999`, `7.63×` vs streamed dequant on `M=1, 80640×1024`).
- **Low-VRAM LoRA Training (`L4b_fp8_shared_lora`):**
  - Frozen FP8 base weights (`0.25×` prepacked BF16 VRAM, `174 MiB` vs `681 MiB` per block) + shared-scale BF16 LoRA adapters + `cutlass_microscaled` SDPA: **`5.93×`** faster than Stock BF16 (`46.75 ms` vs `277.03 ms` at `S=2048`).

---

## Preset 3 — Max-Throughput Stack (2×-Rate `IMMA.8816.S8.S8` Everywhere)

**When to pick:** Compute-bound long-sequence **Video DiT** (`S = 8k–64k`) or **large-batch prefill (`M >= 32`)**, where Turing's `IMMA.8816` Tensor Core pipe delivers **2× the raw peak throughput** of `HMMA.1688`.

- **Long-Sequence Video DiT (`S = 16k–62k`):**
  - Attention: `carbons_kernels.sage_sm75.turing_sage_attention(..., pv_quant="int8", smooth_k=True, smooth_v=True)` — L2 KV-head + boustrophedon wave scheduling, SFU `ex2.approx`, per-row INT8 `P·V` on `IMMA.8816` (**`71.1–79.2 TFLOP/s`**, `3.74×–4.31×` vs `flash`, `-424 MiB` scratch at `S=62,076`, `cos = 0.99981`).
  - Large Token Projections (`M > 16`): `carbons_kernels.int8_tc.turing_int8_rowwise_linear(..., mode="auto")` (automatically selects `w8a8_imma` at **`96–116 TOPS`**, `2.05×` dual-stream DiT block speedup, `-1.57 to -3.99 GiB` workspace VRAM, and drops back to lossless `w8a16_hmma` for `M <= 16` AdaLN layers).
  - **Real-world validation:** On a 50-step 720p DiT render (`S=62,076`), combining `sage_sm75(pv_quant="int8", smooth_v=True)` + `int8_tc` cut Turing RTX 8000 step time from `168.1 s/step` to **`92.9 s/step`** (`1 h 29 m 36 s` total, **`1.34×` faster than Ampere RTX 3090** at `20.8 GB` peak VRAM).
- **High-Batch FP4 MoE / Dense Prefill (`M >= 32`):**
  - `turing_nvfp4_moe(..., mode="imma")` / `turing_mxfp4_moe(..., mode="imma")`: exploits exact `E2M1 × 2 ∈ [-12, 12] ⊂ INT8` mapping onto `IMMA.8816` (**`12.03×`** vs eager at `M=512` on `Inkling-2-Mini`, `cos >= 0.99994` on normal activations; stick to `mode="auto"` / `"hmma"` if inputs carry extreme `±8e4` outliers).
  - Dense `M=32` decode blocks: `FusedMXFP4Linear` + `SageKVCache` (`P2_fused_qkv_swiglu`, **`16.65×–24.40×`** vs Stock BF16 at `3.76×` smaller weights).

---

## Tuning Tips for Turing (`sm_75`)

1. **Avoid `M=1` CPU-GPU syncs:** Always use the Pass #4 grouped MoE entry points (`turing_nvfp4_moe`, `turing_mxfp4_moe`, `turing_mxfp8_moe`, `turing_fp8_block128_moe`) instead of Python expert loops (`F.one_hot`/`nonzero`/`tolist`), and verify zero host syncs with `torch.cuda.set_sync_debug_mode("error")`.
2. **Don't mix `include_bwd=True` into inference:** Always pass `include_bwd=False` to `prepack_bf16_weight` during inference to halve static weight VRAM.
3. **Multi-GPU 16 GB Turing splits (e.g., 2× T10 or T10 + T4):** For looped architectures (`Inkling-2-Mini`), pin the entire looped core on one GPU so zero PCIe hops occur during inner loop passes.
4. **Watch the `M=1..16` vs `M >= 32` regime boundary:** `mode="auto"` across `bf16_tc`, `fp8_tc`, `mxfp4_tc`, and `int8_tc` is calibrated by paired ABBA crossover sweeps on Turing — override only when you intentionally trade accuracy (`imma` at `M >= 32`) or need strict lossless (`w8a16_hmma` / `hmma`).
