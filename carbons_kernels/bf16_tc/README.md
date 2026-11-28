# `bf16_tc` — SM 7.5 Micro-Scaled BF16 Tensor Core GEMM & LoRA

## Design
Because IEEE `bfloat16` carries **7 mantissa bits** and `float16` carries **10 mantissa bits** ($7 < 10$), shifting a BF16 block's exponent by an exact power of two $2^{-E}$ maps every mantissa bit **losslessly** into `float16` for Turing's full-rate `mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32` (`HMMA.1688.F32`) Tensor Cores, rescaling the FP32 accumulator on output.

### Modes
- **`rowcol_cublas`** (default for standard LLM shapes up to $2^{28}$ intra-row dynamic range): per-row $A$ and per-col $B$ exact $2^E$ shift + `cublasGemmEx` (`CUDA_R_16F -> CUDA_R_32F`) + fused rescale epilogue.
- **`prescaled_vec32`** (safe even for adversarial intra-row `1e20` + `1.0` dynamic ranges): $1 \times 32$ K-micro-scaled `2^E` packing + custom `HMMA.1688.F32` + `LDSM` XOR-swizzled mainloop.
- **`vec32`** / **`tile`**: single-kernel fused `1×32` and online-exponent-tracked CTA-tile variants.

## API Highlights
- **Unbounded DiT / Long-Context Shapes (`M, N, K <= 2^30`):** Supports wide `adaLN` projections (`M=1, N=80640, K=1024`) and long video token sequences (`M=80000, N=1024, K=1024`) with `int64_t` stride indexing and `0` non-finite outputs (`rel_frob = 1.66e-3`, matching stock PyTorch BF16).
- **Inference-Only Weight Prepacking (`include_bwd=False`):** `prepack_bf16_weight(w, mode="rowcol_cublas", include_bwd=False)` omits backward `w_nn_fp16` / `s_w_nn` buffers, cutting static inference weight VRAM by **`2.00×`** (`64.03 -> 32.02 MiB` on `4096²`; `676 -> 338 MiB` per LLM block) while keeping `include_bwd=True` as the backward-compatible default.
- **Shared-Scale Tensor Core LoRA (`TuringBF16FrozenLoRAFunction`, `TuringBF16LoRALinear`, `turing_bf16_lora_adapter`):** Reuses the base projection's `2^E`-shifted `(x_fp16, s_x)` in forward (and saved for `dLoRA_A`) plus `(dy_fp16, s_dy)` in backward across Base `dX`, `dLoRA_B`, and `dLoRA_A` on `cublasGemmEx` with fused Base+LoRA epilogues (`BF16`/`FP16`/`FP32` LoRA weights, 8-aligned `r_pad` for arbitrary ranks `r >= 1`).

## Qualified SM 7.5 Measurements (200 W TITAN RTX)
- **SASS:** `2,112 HMMA.1688.F32`, `480 LDSM`, `266 LDG.E.128`, `268 STS.128`, **`0` register spills (`STL=0, LDL=0`)**.
- **Parity:** `190/190` matrix checks + `6/6` boundary checks + `>65,536` DiT shapes (`(1, 80640, 1024)` & `(80000, 1024, 1024)`) + shared-scale LoRA under `±8e4` outliers (`0` non-finite outputs; BF16 output matches stock PyTorch BF16 to 5–7 significant digits).
- **Throughput (ABBA `n=25..30`):**
  - Stock PyTorch BF16 fallback: `6.74–7.85 TFLOPS`
  - `sm75_prescaled_vec32`: `26.5–30.9 TFLOPS` (`3.7×–4.5×`)
  - `sm75_rowcol_cublas` (dynamic): `36.4–56.9 TFLOPS` (`4.6×–8.0×`)
  - `sm75_rowcol_cublas` (prepacked weight): `49.4–61.1 TFLOPS` (`6.3×–9.0×`)
  - End-to-end Transformer block LoRA `fwd+bwd` (`S=2048, r=32`, `±8e4` outliers): **`37.48 ms` (`7.39×` vs stock BF16 `277.03 ms`, `1.26×` faster than scalar-adapter `L2a` `47.36 ms`, `dLoRA` `rel_frob = 5.19e-3`)**.
