# `bf16_tc` — SM 7.5 Micro-Scaled BF16 Tensor Core GEMM & LoRA

## Design & Numerical Contract
Because IEEE `bfloat16` carries **7 mantissa bits** and `float16` carries **10 mantissa bits** ($7 < 10$), shifting a BF16 block's exponent by an exact power of two $2^{-E}$ maps every value in that block **bit-for-bit** into normal `float16` **whenever all non-zero elements sharing one scale lie within $\le 2^{28}$ of the block maximum** (`~8.4` orders of magnitude — all 7 BF16 significand bits preserved with zero rounding error). Between $2^{-28}$ and $2^{-38}$ of the block maximum, values survive as FP16 subnormals (non-zero, with progressive mantissa truncation); values smaller than $\text{block\_max} \cdot 2^{-38}$ inside the same scaled group underflow to `0` in FP16 (e.g. $[2^{66}, 1]$ within a single 32-element block). Accumulator rescaling extracts the exact power-of-two exponents $e_a, e_b$ (with explicit `0.0f` zero-scale sentinel handling) and applies `ldexpf(raw, e_a + e_b)`, avoiding **both** intermediate scale-product FP32 underflow ($A = B = 2^{-62} \implies s_a = s_b = 2^{-76}$) **and** intermediate accumulator-times-large-scale FP32 overflow ($A = 2^{120}, B = 2^{-100} \implies \text{raw}=2^{28}, s_a=2^{106}, s_b=2^{-114}$) in either operand order.

### Modes
- **`rowcol_cublas`** (default for standard LLM/DiT shapes within $2^{28}$ intra-row/intra-col dynamic range): per-row $A$ and per-col $B$ exact $2^E$ shift + `cublasGemmEx` (`CUDA_R_16F -> CUDA_R_32F`) + fused rescale epilogue.
- **`prescaled_vec32`** (isolates extreme cross-block outliers such as `1e20` + `1.0` across distinct 32-element K-blocks, lossless whenever each 32-element group stays within FP16's $2^{28}$ dynamic-range contract): $1 \times 32$ K-micro-scaled `2^E` packing + custom `HMMA.1688.F32` + `LDSM` XOR-swizzled mainloop.
- **`vec32`** / **`tile`**: single-kernel fused `1×32` and online-exponent-tracked CTA-tile variants.

## API Highlights
- **Unbounded DiT / Long-Context Shapes (`M, N, K <= 2^30`):** Supports wide `adaLN` projections (`M=1, N=80640, K=1024`) and long video token sequences (`M=80000, N=1024, K=1024`) with `int64_t` stride indexing and `0` non-finite outputs (`rel_frob = 1.66e-3`, matching stock PyTorch BF16).
- **Inference-Only Weight Prepacking (`include_bwd=False`):** `prepack_bf16_weight(w, mode="rowcol_cublas", include_bwd=False)` omits backward `w_nn_fp16` / `s_w_nn` buffers, cutting static inference weight VRAM by **`2.00×`** (`64.03 -> 32.02 MiB` on `4096²`; `676 -> 338 MiB` per LLM block) while keeping `include_bwd=True` as the backward-compatible default.
- **Shared-Scale Tensor Core LoRA (`TuringBF16FrozenLoRAFunction`, `TuringBF16LoRALinear`, `turing_bf16_lora_adapter`):** Reuses the base projection's `2^E`-shifted `(x_fp16, s_x)` in forward (and saved for `dLoRA_A`) plus `(dy_fp16, s_dy)` in backward across Base `dX`, `dLoRA_B`, and `dLoRA_A` on `cublasGemmEx` with fused Base+LoRA epilogues (`BF16`/`FP16`/`FP32` LoRA weights, 8-aligned `r_pad` for arbitrary ranks `r >= 1`).
- **Pass #2B Fused Prologue / Activation Packing & Shared-`x` Linears:**
  - Single-pass CUDA prologue/MLP kernels (`0` HBM BF16 intermediate round-trips, `0-ULP` bit-exact vs unfused `bf16_sdpa` + `pack_bf16_rowscale`, `±8e4` outlier-safe, `int64_t` offsets above `65,536` rows/cols): `pack_bf16_rowscale`, `fused_rmsnorm_pack_bf16`, `fused_residual_rmsnorm_pack_bf16`, `fused_swiglu_pack_bf16`, and `fused_transpose_bhsd_pack_bf16`.
  - Pre-packed activation linears & multi-projection helpers: `turing_bf16_linear_prepacked_x` (with optional fused `bias` + `residual` epilogue), `concat_prepacked_bf16_weights`, `turing_bf16_qkv_prepacked_x` (single `cublasGemmEx` + fused 3-way split rescale epilogue), and `turing_bf16_gate_up_swiglu_pack_prepacked_x` (single `cublasGemmEx` + fused rescale + SwiGLU + `2^E` row-shift epilogue).

## Qualified SM 7.5 Measurements (200 W TITAN RTX)
- **SASS:** `2,112 HMMA.1688.F32`, `480 LDSM`, `375 LDG.E.128`, `268 STS.128`, **`0` register spills (`STL=0, LDL=0, STACK=0`)** across all 57 device kernels (`REG=16..64` on all Pass #2B prologue/epilogue kernels).
- **Parity:** `190/190` matrix checks + `6/6` boundary checks + `>65,536` DiT shapes (`(1, 80640, 1024)` & `(80000, 1024, 1024)`) + shared-scale LoRA + Pass #2B fused prologue/QKV/Gate-Up under `±8e4` outliers (`0` non-finite outputs; `0-ULP` `torch.equal` prefill parity vs unfused `S4_woven_bf16`).
- **Throughput (ABBA `n=25..30`):**
  - Stock PyTorch BF16 fallback: `6.74–7.85 TFLOPS`
  - `sm75_prescaled_vec32`: `26.5–30.9 TFLOPS` (`3.7×–4.5×`)
  - `sm75_rowcol_cublas` (dynamic): `36.4–56.9 TFLOPS` (`4.6×–8.0×`)
  - `sm75_rowcol_cublas` (prepacked weight): `49.4–61.1 TFLOPS` (`6.3×–9.0×`)
  - End-to-end Transformer block inference (`S4_woven_bf16` -> `S4_pass2_shared_x` / `S4_pass2_fused`, paired ABBA `n=25`):
    - Video DiT (`H24_3072` & `H32_4096`, `S=2048..8192`): **`1.072×–1.130×` faster** (`58.96 ms` vs `63.98 ms` on `H24 S=8192`; `80.60 ms` vs `86.44 ms` on `H32 S=8192`) with **`38%–46%` lower peak activation VRAM** (`1520 -> 816 MiB` `shared_x` / `988 MiB` `fused` at `H32 S=8192`).
    - LLM Causal Prefill (`GQA 32/8, 4096/11008`): **`1.125×` faster at `S=2048`** (`12.82 ms` vs `14.43 ms`) and **`1.113×` faster at `S=4096`** (`27.42 ms` vs `30.53 ms`, `ActMiB` `688 -> 408 MiB` `shared_x` / `494 MiB` `fused`).
    - LLM KV-Cached Decode (`M=1, 8, 32, S_kv=2048`): **`1.104×` (`M=1`, `0.886 ms`), `1.095×` (`M=8`, `1.384 ms`), `1.021×` (`M=32`, `3.285 ms`)**.
  - End-to-end Transformer block LoRA `fwd+bwd` (`S=2048, r=32`, `±8e4` outliers): **`37.48 ms` (`7.39×` vs stock BF16 `277.03 ms`, `1.26×` faster than scalar-adapter `L2a` `47.36 ms`, `dLoRA` `rel_frob = 5.19e-3`)**.
