# `bf16_tc` — SM 7.5 Micro-Scaled BF16 Tensor Core GEMM & LoRA

## Design
Because IEEE `bfloat16` carries **7 mantissa bits** and `float16` carries **10 mantissa bits** ($7 < 10$), shifting a BF16 block's exponent by an exact power of two $2^{-E}$ maps every mantissa bit **losslessly** into `float16` for Turing's full-rate `mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32` (`HMMA.1688.F32`) Tensor Cores, rescaling the FP32 accumulator on output.

### Modes
- **`rowcol_cublas`** (default for standard LLM shapes up to $2^{28}$ intra-row dynamic range): per-row $A$ and per-col $B$ exact $2^E$ shift + `cublasGemmEx` (`CUDA_R_16F -> CUDA_R_32F`) + fused rescale epilogue.
- **`prescaled_vec32`** (safe even for adversarial intra-row `1e20` + `1.0` dynamic ranges): $1 \times 32$ K-micro-scaled `2^E` packing + custom `HMMA.1688.F32` + `LDSM` XOR-swizzled mainloop.
- **`vec32`** / **`tile`**: single-kernel fused `1×32` and online-exponent-tracked CTA-tile variants.

## Qualified SM 7.5 Measurements (200 W TITAN RTX)
- **SASS:** `2,112 HMMA.1688.F32`, `480 LDSM`, `266 LDG.E.128`, `268 STS.128`, **`0` register spills (`STL=0, LDL=0`)**.
- **Parity:** `190/190` matrix checks + `6/6` boundary checks (`0` non-finite outputs across `1e6` outliers and `1e-20` subnormals; BF16 output matches stock PyTorch BF16 to 5–6 significant digits).
- **Throughput (ABBA `n=30`):**
  - Stock PyTorch BF16 fallback: `6.74–7.85 TFLOPS`
  - `sm75_prescaled_vec32`: `26.5–30.9 TFLOPS` (`3.7×–4.5×`)
  - `sm75_rowcol_cublas` (dynamic): `36.4–56.9 TFLOPS` (`4.6×–8.0×`)
  - `sm75_rowcol_cublas` (prepacked weight): `49.4–61.1 TFLOPS` (`6.3×–9.0×`)
  - End-to-end LoRA fwd+bwd (`tokens=2048, r=32`, `8e4` outliers): **`4.99×–5.51×`** wall-clock speedup.
