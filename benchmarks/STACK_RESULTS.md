# Carbon's Kernels — End-to-End Stack Testing & Hill-Climbing Bottleneck Report

## 1. Methodology, Hardware & Cross-GPU Reproduction

All claims below separate **observed facts (`measured`)** from **mechanistic explanations (`inferred`)** and **forward projections (`estimate`)**.

### Test Environment (`measured`)
- **GPU:** NVIDIA TITAN RTX (`SM 7.5` / Turing, `24 GiB` GDDR6, `72` SMs, `200.00 W` board power cap)
- **Software:** PyTorch `2.14.1+cu130`, CUDA Toolkit `13.0` (`nvcc` `-O3 -std=c++20 -gencode=arch=compute_75,code=sm_75`, `0` register spills across all 5 extensions)
- **GPU Telemetry (`nvidia-smi`, `measured`):**
  - Pre-run: `1350 MHz` SM, `7000 MHz` Mem, `82.72 W` / `200.00 W`, `68 °C`
  - Post-run: `1845 MHz` SM, `6500 MHz` Mem, `118.81 W` / `200.00 W`, `86 °C`
- **Timing & Memory Protocol (`measured`):**
  - Wall-clock block latency is timed with **uninstrumented paired ABBA CUDA events** (`samples=25, warmup=8`; `samples=20, warmup=5` at `S=8192`) anchored against `S4_woven_bf16` (inference) and `L2a_bf16_sdpa_cutlass` (LoRA) to neutralize thermal clock drift across multi-rung ladders.
  - Per-component breakdowns (`Linears`, `Attention`, `Primitives`, `Glue` / `LoRA`) are collected in a **separate CUDA-event pass** (`samples=15`, single end-of-step `torch.cuda.synchronize()`) so event recording never perturbs end-to-end ABBA wall-clock latencies.
  - Every rung is checked against an **exact IEEE FP32 Transformer block reference** (`run_fp32_block_ref`, head-chunked for exact low-VRAM evaluation up to `S=8192`) for non-finite count (`NF`), cosine similarity (`cos`), and relative Frobenius error (`rel_frob`).
  - `WtMiB` reports persistent CUDA buffer storage (weights + quantization scales, plus pre-allocated KV cache in decode); `ActMiB` reports dynamic peak workspace/activation delta (`max_memory_allocated - base_allocated`).

### Reproducing Locally & Cross-GPU (`--stock-only`)
```bash
# Full 5-kernel SM 7.5 stack ablation suite (Workloads A, B, C)
python3 -B benchmarks/stack_bench.py --samples 25 --warmup 8 --json-out stack_results.json

# Portable stock PyTorch BF16 baseline (S0 / L0) on Ampere (e.g. RTX 3090), Ada, Blackwell, or CPU
# Runs the exact same H3 DiT, LLM Prefill/Decode, and LoRA blocks without compiling SM 7.5 extensions:
python3 -B benchmarks/stack_bench.py --stock-only --samples 25 --warmup 8 --json-out stock_baseline.json
```

---

## 2. Workload A — Video DiT Non-Causal Block Inference (`D=128`, `BF16`)

Pre-Norm RoPE + SwiGLU Diffusion Transformer block (`B=1, is_causal=False, D=128`, 7 linear projections: `q, k, v, o, gate, up, down`).

### A.1 H3-3072 (`H=24, hidden=3072, mlp=12288`, `S ∈ {2048, 4096, 8192}`) — `measured`

| `S` | Rung | Median (ms) | vs `S0` | `WtMiB` | `ActMiB` | `cos` vs FP32 | `rel_frob` | `NF` | `Lin` (ms) | `Attn` (ms) | `Prim` (ms) | `Glue` (ms) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `2048` | `S0_stock_bf16` | `110.135` | `1.00×` | `288` | `1032.0` | `0.99999` | `3.56e-3` | `0` | `96.34` | `12.09` | `1.96` | `0.20` |
| `2048` | `S1_bf16_tc` | `25.313` | `4.35×` | `576` | `1032.0` | `0.99999` | `3.56e-3` | `0` | `11.04` | `11.66` | `1.97` | `0.21` |
| `2048` | `S2a_bf16_sdpa_cutlass` | `16.075` | `6.85×` | `576` | `348.0` | `0.99999` | `3.56e-3` | `0` | `10.60` | `2.46` | `1.97` | `0.20` |
| `2048` | `S2b_bf16_sdpa_flash` | `16.617` | `6.63×` | `576` | `348.0` | `0.99999` | `3.56e-3` | `0` | `10.39` | `3.05` | `1.97` | `0.20` |
| `2048` | `S3_sage_sm75` | `14.767` | `7.46×` | `576` | `348.0` | `0.99999` | `3.60e-3` | `0` | `10.88` | `1.06` | `1.99` | `0.20` |
| `2048` | **`S4_woven_bf16`** | **`13.662`** | **`8.06×`** | `576` | `348.0` | **`0.99999`** | **`3.48e-3`** | `0` | `11.59` | `1.06` | **`0.82`** | `0.21` |
| `2048` | **`S5a_fp8_w8a16`** | **`14.547`** | **`7.57×`** | **`144`** | `420.0` | `0.99971` | `2.41e-2` | `0` | `12.16` | `1.03` | `0.81` | `0.20` |
| `2048` | `S5b_mxfp4_hmma` | `26.931` | `4.09×` | **`77`** | `288.0` | `0.99484` | `1.02e-1` | `0` | `23.96` | `1.01` | `0.80` | `0.20` |
| `2048` | `S5b_mxfp4_imma` | `20.261` | `5.44×` | **`77`** | `303.5` | `0.99482` | `1.02e-1` | `0` | `16.87` | `0.96` | `0.77` | `0.20` |
| `4096` | `S0_stock_bf16` | `247.202` | `1.00×` | `288` | `3792.1` | `0.99999` | `3.55e-3` | `0` | `197.27` | `45.71` | `4.23` | `0.39` |
| `4096` | `S1_bf16_tc` | `73.879` | `3.35×` | `576` | `3792.1` | `0.99999` | `3.55e-3` | `0` | `21.52` | `47.98` | `3.93` | `0.40` |
| `4096` | `S2a_bf16_sdpa_cutlass` | `36.630` | `6.75×` | `576` | `696.0` | `0.99999` | `3.55e-3` | `0` | `21.90` | `9.32` | `4.34` | `0.40` |
| `4096` | `S2b_bf16_sdpa_flash` | `40.155` | `6.16×` | `576` | `696.0` | `0.99999` | `3.55e-3` | `0` | `21.68` | `12.52` | `3.85` | `0.40` |
| `4096` | `S3_sage_sm75` | `32.254` | `7.66×` | `576` | `696.0` | `0.99999` | `3.57e-3` | `0` | `23.07` | `4.06` | `4.39` | `0.40` |
| `4096` | **`S4_woven_bf16`** | **`30.514`** | **`8.10×`** | `576` | `696.0` | **`0.99999`** | **`3.46e-3`** | `0` | `23.29` | `4.19` | **`1.64`** | `0.41` |
| `4096` | **`S5a_fp8_w8a16`** | **`30.723`** | **`8.05×`** | **`144`** | `768.0` | `0.99971` | `2.40e-2` | `0` | `23.93` | `4.10` | `1.61` | `0.40` |
| `4096` | `S5b_mxfp4_hmma` | `57.691` | `4.28×` | **`77`** | `576.0` | `0.99485` | `1.01e-1` | `0` | `49.45` | `3.90` | `1.57` | `0.39` |
| `4096` | `S5b_mxfp4_imma` | `44.790` | `5.52×` | **`77`** | `606.0` | `0.99484` | `1.02e-1` | `0` | `34.66` | `3.66` | `1.52` | `0.39` |
| `8192` | `S0_stock_bf16` | `649.012` | `1.00×` | `288` | `14496.2` | `0.99999` | `3.55e-3` | `0` | `411.78` | `232.36` | `8.14` | `0.78` |
| `8192` | `S1_bf16_tc` | `289.929` | `2.24×` | `576` | `14496.2` | `0.99999` | `3.55e-3` | `0` | `45.13` | `236.07` | `8.39` | `0.79` |
| `8192` | `S2a_bf16_sdpa_cutlass` | `91.355` | `7.10×` | `576` | `1392.0` | `0.99999` | `3.55e-3` | `0` | `45.37` | `37.97` | `8.46` | `0.79` |
| `8192` | `S2b_bf16_sdpa_flash` | `107.640` | `6.03×` | `576` | `1392.0` | `0.99999` | `3.55e-3` | `0` | `44.69` | `53.95` | `7.92` | `0.78` |
| `8192` | `S3_sage_sm75` | `77.507` | `8.37×` | `576` | `1392.0` | `0.99999` | `3.56e-3` | `0` | `49.99` | `18.51` | `8.82` | `0.81` |
| `8192` | **`S4_woven_bf16`** | **`73.394`** | **`8.84×`** | `576` | **`1392.0`** | **`0.99999`** | **`3.45e-3`** | `0` | `50.06` | `18.39` | **`3.46`** | `0.82` |
| `8192` | **`S5a_fp8_w8a16`** | **`74.152`** | **`8.75×`** | **`144`** | `1464.0` | `0.99971` | `2.40e-2` | `0` | `50.80` | `18.32` | `3.37` | `0.81` |
| `8192` | `S5b_mxfp4_hmma` | `130.106` | `4.99×` | **`77`** | `1152.0` | `0.99486` | `1.01e-1` | `0` | `106.92` | `17.94` | `3.24` | `0.79` |
| `8192` | `S5b_mxfp4_imma` | `99.696` | `6.51×` | **`77`** | `1212.0` | `0.99484` | `1.02e-1` | `0` | `76.13` | `17.68` | `3.10` | `0.78` |

### A.2 H3-4096 (`H=32, hidden=4096, mlp=11008`, `S ∈ {2048, 4096, 8192}`) — `measured`

| `S` | Rung | Median (ms) | vs `S0` | `WtMiB` | `ActMiB` | `cos` vs FP32 | `rel_frob` | `NF` | `Lin` (ms) | `Attn` (ms) | `Prim` (ms) | `Glue` (ms) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `2048` | `S0_stock_bf16` | `163.201` | `1.00×` | `386` | `1376.1` | `0.99999` | `3.56e-3` | `0` | `142.00` | `16.29` | `2.45` | `0.27` |
| `2048` | `S1_bf16_tc` | `35.609` | `4.58×` | `772` | `1376.1` | `0.99999` | `3.56e-3` | `0` | `15.12` | `16.87` | `2.48` | `0.28` |
| `2048` | `S2a_bf16_sdpa_cutlass` | `22.147` | `7.37×` | `772` | `380.0` | `0.99999` | `3.56e-3` | `0` | `15.01` | `3.58` | `2.47` | `0.28` |
| `2048` | `S2b_bf16_sdpa_flash` | `23.217` | `7.03×` | `772` | `380.0` | `0.99999` | `3.56e-3` | `0` | `14.91` | `4.34` | `2.46` | `0.27` |
| `2048` | `S3_sage_sm75` | `20.142` | `8.10×` | `772` | `380.0` | `0.99999` | `3.60e-3` | `0` | `15.55` | `1.56` | `2.53` | `0.28` |
| `2048` | **`S4_woven_bf16`** | **`18.775`** | **`8.69×`** | `772` | `380.0` | **`0.99999`** | **`3.48e-3`** | `0` | `15.85` | `1.56` | **`1.04`** | `0.28` |
| `2048` | **`S5a_fp8_w8a16`** | **`19.890`** | **`8.21×`** | **`193`** | `466.0` | `0.99971` | `2.41e-2` | `0` | `16.53` | `1.49` | `1.00` | `0.28` |
| `2048` | `S5b_mxfp4_hmma` | `40.279` | `4.05×` | **`103`** | `321.0` | `0.99472` | `1.03e-1` | `0` | `35.52` | `1.41` | `0.97` | `0.27` |
| `2048` | `S5b_mxfp4_imma` | `30.885` | `5.28×` | **`103`** | `329.2` | `0.99470` | `1.03e-1` | `0` | `24.97` | `1.31` | `0.92` | `0.26` |
| `4096` | `S0_stock_bf16` | `359.689` | `1.00×` | `386` | `5056.1` | `0.99999` | `3.56e-3` | `0` | `288.66` | `64.38` | `4.84` | `0.53` |
| `4096` | `S1_bf16_tc` | `103.975` | `3.46×` | `772` | `5056.1` | `0.99999` | `3.56e-3` | `0` | `30.66` | `68.50` | `5.54` | `0.53` |
| `4096` | `S2a_bf16_sdpa_cutlass` | `51.395` | `7.00×` | `772` | `760.0` | `0.99999` | `3.56e-3` | `0` | `30.63` | `14.03` | `4.91` | `0.55` |
| `4096` | `S2b_bf16_sdpa_flash` | `56.187` | `6.40×` | `772` | `760.0` | `0.99999` | `3.56e-3` | `0` | `30.20` | `19.39` | `5.36` | `0.54` |
| `4096` | `S3_sage_sm75` | `45.806` | `7.85×` | `772` | `760.0` | `0.99999` | `3.58e-3` | `0` | `32.50` | `6.70` | `5.53` | `0.55` |
| `4096` | **`S4_woven_bf16`** | **`42.676`** | **`8.43×`** | `772` | `760.0` | **`0.99999`** | **`3.46e-3`** | `0` | `32.75` | `6.17` | **`2.11`** | `0.56` |
| `4096` | **`S5a_fp8_w8a16`** | **`43.510`** | **`8.27×`** | **`193`** | `846.0` | `0.99971` | `2.40e-2` | `0` | `33.21` | `6.88` | `2.05` | `0.55` |
| `4096` | `S5b_mxfp4_hmma` | `85.304` | `4.22×` | **`103`** | `642.0` | `0.99473` | `1.03e-1` | `0` | `72.14` | `5.84` | `1.92` | `0.53` |
| `4096` | `S5b_mxfp4_imma` | `67.635` | `5.32×` | **`103`** | `658.4` | `0.99472` | `1.03e-1` | `0` | `51.61` | `5.70` | `1.82` | `0.52` |
| `8192` | `S0_stock_bf16` | `902.526` | `1.00×` | `386` | `19328.3` | `0.99999` | `3.55e-3` | `0` | `575.17` | `313.97` | `10.08` | `1.06` |
| `8192` | `S1_bf16_tc` | `390.723` | `2.31×` | `772` | `19328.3` | `0.99999` | `3.55e-3` | `0` | `62.33` | `317.37` | `11.10` | `1.07` |
| `8192` | `S2a_bf16_sdpa_cutlass` | `122.754` | `7.35×` | `772` | `1520.0` | `0.99999` | `3.55e-3` | `0` | `60.58` | `51.68` | `10.63` | `1.06` |
| `8192` | `S2b_bf16_sdpa_flash` | `143.378` | `6.29×` | `772` | `1520.0` | `0.99999` | `3.55e-3` | `0` | `59.92` | `71.87` | `10.67` | `1.05` |
| `8192` | `S3_sage_sm75` | `103.523` | `8.72×` | `772` | `1520.0` | `0.99999` | `3.56e-3` | `0` | `66.35` | `25.04` | `11.26` | `1.10` |
| `8192` | **`S4_woven_bf16`** | **`98.251`** | **`9.19×`** | `772` | **`1520.0`** | **`0.99999`** | **`3.45e-3`** | `0` | `67.14` | `26.11` | **`4.28`** | `1.12` |
| `8192` | **`S5a_fp8_w8a16`** | **`98.772`** | **`9.14×`** | **`193`** | `1606.0` | `0.99971` | `2.40e-2` | `0` | `66.59` | `24.85` | `4.76` | `1.11` |
| `8192` | `S5b_mxfp4_hmma` | `179.585` | `5.03×` | **`103`** | `1284.0` | `0.99475` | `1.03e-1` | `0` | `149.83` | `23.67` | `4.27` | `1.06` |
| `8192` | `S5b_mxfp4_imma` | `138.941` | `6.50×` | **`103`** | `1316.8` | `0.99473` | `1.03e-1` | `0` | `107.23` | `23.72` | `3.66` | `1.04` |

**Workload A Key Takeaways:**
1. **Clean Additive Compounding (`S0 -> S1 -> S2a -> S3 -> S4`, `measured`):** Every rung along the BF16 DiT stack compounds without regression, turning `902.53 ms` (`19.3 GiB` activation VRAM) at `H=32, S=8192` into **`98.25 ms` (`9.19×` faster, `1,520 MiB` = `12.7×` lower activation VRAM)** while slightly *improving* full-block `rel_frob` (`3.55e-3 -> 3.45e-3`) because fused RMSNorm and SwiGLU retain FP32 intermediates (`inferred` from `sm75_bf16_sdpa.cu`).
2. **`S5a (fp8_tc)` Matches `S4 (bf16_tc)` Speed at `4×` Lower Weight VRAM (`measured`):** On DiT `S=4096..8192`, `TuringFP8Linear` (`mode="auto"`, dispatching to vectorized SWAR unpack + `cublasGemmEx`) runs within **`0.5%–0.7%`** of `bf16_tc` (`98.77 ms` vs `98.25 ms`) with `cos = 0.99971` while cutting block weight storage from `772 MiB` (`S4`, or `386 MiB` raw BF16) down to **`193 MiB`** (`measured`) — making multi-billion-parameter DiT checkpoints fit on 24 GiB Turing cards without CPU offload.

---

## 3. Workload B — LLM Block Inference: Prefill vs. Decode Crossover (`GQA 32/8, D=128, 4096/11008`)

### B.1 Causal Prefill (`B=1, S ∈ {2048, 4096}`, `is_causal=True`) — `measured`

| `S` | Rung | Median (ms) | vs `S0` | `WtMiB` | `ActMiB` | `cos` vs FP32 | `rel_frob` | `NF` | `Lin` (ms) | `Attn` (ms) | `Prim` (ms) | `Glue` (ms) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `2048` | `S0_stock_bf16` | `147.933` | `1.00×` | `338` | `1372.1` | `0.99999` | `3.59e-3` | `0` | `124.28` | `19.28` | `2.15` | `0.27` |
| `2048` | `S1_bf16_tc` | `36.096` | `4.10×` | `676` | `1372.1` | `0.99999` | `3.59e-3` | `0` | `12.85` | `19.57` | `2.19` | `0.28` |
| `2048` | `S2a_bf16_sdpa_cutlass` | `18.592` | `7.96×` | `676` | `344.0` | `0.99999` | `3.59e-3` | `0` | `13.48` | `2.14` | `2.18` | `0.28` |
| `2048` | `S2b_bf16_sdpa_flash` | `18.645` | `7.93×` | `676` | `344.0` | `0.99999` | `3.59e-3` | `0` | `13.43` | `2.07` | `2.17` | `0.27` |
| `2048` | `S3_sage_sm75` | `17.330` | `8.54×` | `676` | `344.0` | `0.99999` | `3.76e-3` | `0` | `13.90` | `0.76` | `2.21` | `0.27` |
| `2048` | **`S4_woven_bf16`** | **`15.909`** | **`9.30×`** | `676` | `345.0` | **`0.99999`** | **`3.64e-3`** | `0` | `13.96` | `0.76` | **`0.81`** | `0.27` |
| `2048` | **`S5a_fp8_w8a16`** | **`16.988`** | **`8.71×`** | **`169`** | `431.0` | `0.99970` | `2.45e-2` | `0` | `14.81` | `0.76` | `0.79` | `0.27` |
| `2048` | `S5b_mxfp4_hmma` | `35.123` | `4.21×` | **`90`** | `285.0` | `0.99454` | `1.05e-1` | `0` | `30.87` | `0.69` | `0.73` | `0.26` |
| `2048` | `S5b_mxfp4_imma` | `26.867` | `5.51×` | **`90`** | `293.2` | `0.99452` | `1.05e-1` | `0` | `21.70` | `0.64` | `0.72` | `0.26` |
| `4096` | `S0_stock_bf16` | `334.907` | `1.00×` | `338` | `5080.1` | `0.99999` | `3.58e-3` | `0` | `251.62` | `75.33` | `4.23` | `0.51` |
| `4096` | `S1_bf16_tc` | `109.421` | `3.06×` | `676` | `5080.1` | `0.99999` | `3.58e-3` | `0` | `24.52` | `80.15` | `4.29` | `0.52` |
| `4096` | `S2a_bf16_sdpa_cutlass` | `40.500` | `8.27×` | `676` | `688.0` | `0.99999` | `3.58e-3` | `0` | `26.83` | `8.01` | `4.31` | `0.55` |
| `4096` | `S2b_bf16_sdpa_flash` | `41.239` | `8.12×` | `676` | `688.0` | `0.99999` | `3.58e-3` | `0` | `26.31` | `8.86` | `4.28` | `0.54` |
| `4096` | `S3_sage_sm75` | `36.280` | `9.23×` | `676` | `688.0` | `0.99999` | `3.68e-3` | `0` | `27.75` | `2.75` | `4.90` | `0.54` |
| `4096` | **`S4_woven_bf16`** | **`33.387`** | **`10.03×`** | `676` | `688.0` | **`0.99999`** | **`3.56e-3`** | `0` | `28.53` | `2.75` | **`1.56`** | `0.55` |
| `4096` | **`S5a_fp8_w8a16`** | **`34.338`** | **`9.75×`** | **`169`** | `774.0` | `0.99970` | `2.43e-2` | `0` | `28.69` | `2.68` | `1.53` | `0.54` |
| `4096` | `S5b_mxfp4_hmma` | `71.283` | `4.70×` | **`90`** | `570.0` | `0.99463` | `1.04e-1` | `0` | `62.63` | `2.52` | `1.48` | `0.52` |
| `4096` | `S5b_mxfp4_imma` | `55.050` | `6.08×` | **`90`** | `586.4` | `0.99462` | `1.04e-1` | `0` | `43.90` | `2.23` | `1.42` | `0.51` |

### B.2 KV-Cached Batch Decode (`B = M ∈ {1, 8, 32}, S_q = 1, S_kv = 2048`) — `measured`

Note: `WtMiB` includes persistent block weights + scales **plus** the pre-allocated `[M, 8, 2048, 128]` BF16 KV cache (`8 MiB` at `M=1`, `64 MiB` at `M=8`, `256 MiB` at `M=32`). `*_decode_flash` rungs substitute `bf16_sdpa(mode="flash")` in place of `sage_sm75` to isolate zero-scratch KV attention vs. `sage_sm75`'s per-KV-head INT8 pre-pass.

| `M` | Rung | Median (ms) | vs `S0` | `WtMiB` | `ActMiB` | `cos` vs FP32 | `rel_frob` | `NF` | `Lin` (ms) | `Attn` (ms) | `Prim` (ms) | `Glue` (ms) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | `S0_stock_bf16` | `1.517` | `1.00×` | `346` | `112.3` | `0.99999` | `3.51e-3` | `0` | `0.71` | `0.51` | `0.45` | `0.09` |
| `1` | `S1_bf16_tc` | `1.584` | `0.96×` | `684` | `112.3` | `0.99999` | `3.51e-3` | `0` | `0.78` | `0.51` | `0.47` | `0.08` |
| `1` | `S2a_bf16_sdpa_cutlass` | `1.565` | `0.97×` | `684` | `40.1` | `0.99999` | `3.45e-3` | `0` | `0.81` | `0.45` | `0.55` | `0.10` |
| `1` | `S2b_bf16_sdpa_flash` | `1.500` | `1.01×` | `684` | `0.2` | `0.99999` | `3.51e-3` | `0` | `0.74` | `0.42` | `0.43` | `0.08` |
| `1` | `S3_sage_sm75` | `1.274` | `1.19×` | `684` | `6.3` | `0.99999` | `3.58e-3` | `0` | `0.80` | `0.18` | `0.53` | `0.09` |
| `1` | `S4_woven_bf16` | `0.960` | `1.58×` | `684` | `6.3` | `0.99999` | `3.39e-3` | `0` | `0.79` | `0.18` | `0.15` | `0.09` |
| `1` | `S5a_fp8_w8a16` | `0.974` | `1.56×` | `177` | `6.3` | `0.99972` | `2.38e-2` | `0` | `0.78` | `0.17` | `0.15` | `0.10` |
| `1` | `S5b_mxfp4_hmma` | `0.908` | `1.67×` | **`98`** | `6.3` | `0.99475` | `1.03e-1` | `0` | `0.72` | `0.18` | `0.15` | `0.09` |
| `1` | **`S5b_mxfp4_imma`** | **`0.817`** | **`1.86×`** | **`98`** | `6.3` | `0.99471` | `1.03e-1` | `0` | **`0.65`** | `0.18` | `0.15` | `0.09` |
| `1` | `S4_decode_flash` | `1.237` | `1.23×` | `684` | **`0.2`** | `0.99999` | `3.31e-3` | `0` | `0.74` | `0.44` | `0.12` | `0.09` |
| `1` | `S5a_decode_flash` | `1.223` | `1.24×` | `177` | **`0.2`** | `0.99972` | `2.38e-2` | `0` | `0.75` | `0.43` | `0.12` | `0.09` |
| `1` | `S5b_hmma_decode_flash` | `1.146` | `1.32×` | `98` | **`0.2`** | `0.99476` | `1.03e-1` | `0` | `0.68` | `0.43` | `0.11` | `0.09` |
| `1` | `S5b_imma_decode_flash` | `1.106` | `1.37×` | `98` | **`0.2`** | `0.99474` | `1.03e-1` | `0` | `0.59` | `0.44` | `0.11` | `0.09` |
| `8` | `S0_stock_bf16` | `8.564` | `1.00×` | `402` | `898.5` | `0.99999` | `3.50e-3` | `0` | `4.73` | `3.88` | `0.22` | `0.02` |
| `8` | `S1_bf16_tc` | `4.688` | `1.83×` | `740` | `898.5` | `0.99999` | `3.51e-3` | `0` | `0.84` | `3.51` | `0.45` | `0.09` |
| `8` | `S2a_bf16_sdpa_cutlass` | `3.015` | `2.84×` | `740` | `320.4` | `0.99999` | `3.51e-3` | `0` | `0.83` | `1.80` | `0.44` | `0.09` |
| `8` | `S2b_bf16_sdpa_flash` | `2.104` | `4.07×` | `740` | `1.3` | `0.99999` | `3.51e-3` | `0` | `0.83` | `0.94` | `0.45` | `0.09` |
| `8` | `S3_sage_sm75` | `1.810` | `4.73×` | `740` | `50.3` | `0.99999` | `3.53e-3` | `0` | `0.83` | `0.62` | `0.44` | `0.09` |
| `8` | `S4_woven_bf16` | `1.460` | `5.86×` | `740` | `50.3` | `0.99999` | `3.42e-3` | `0` | `0.83` | `0.64` | `0.12` | `0.09` |
| `8` | `S5a_fp8_w8a16` | `1.498` | `5.72×` | `233` | `50.3` | `0.99971` | `2.40e-2` | `0` | `0.78` | `0.63` | `0.12` | `0.09` |
| `8` | `S5b_mxfp4_hmma` | `1.445` | `5.92×` | **`154`** | `50.3` | `0.99474` | `1.03e-1` | `0` | `0.74` | `0.64` | `0.12` | `0.09` |
| `8` | **`S5b_mxfp4_imma`** | **`1.358`** | **`6.31×`** | **`154`** | `50.3` | `0.99470` | `1.03e-1` | `0` | **`0.64`** | `0.65` | `0.12` | `0.09` |
| `8` | `S4_decode_flash` | `1.817` | `4.71×` | `740` | **`1.3`** | `0.99999` | `3.39e-3` | `0` | `0.83` | `0.93` | `0.12` | `0.09` |
| `8` | `S5b_imma_decode_flash` | `1.692` | `5.06×` | `154` | **`2.1`** | `0.99471` | `1.03e-1` | `0` | `0.63` | `0.96` | `0.12` | `0.09` |
| `32` | `S0_stock_bf16` | `19.843` | `1.00×` | `594` | `3593.9` | `0.99999` | `3.55e-3` | `0` | `4.78` | `14.92` | `0.23` | `0.02` |
| `32` | `S1_bf16_tc` | `16.268` | `1.22×` | `932` | `3593.9` | `0.99999` | `3.55e-3` | `0` | `0.97` | `14.96` | `0.46` | `0.09` |
| `32` | `S2a_bf16_sdpa_cutlass` | `8.759` | `2.27×` | `932` | `1281.7` | `0.99999` | `3.55e-3` | `0` | `0.97` | `6.98` | `0.46` | `0.09` |
| `32` | `S2b_bf16_sdpa_flash` | `4.936` | `4.02×` | `932` | `5.1` | `0.99999` | `3.56e-3` | `0` | `0.96` | `3.51` | `0.45` | `0.09` |
| `32` | `S3_sage_sm75` | `3.658` | `5.43×` | `932` | `201.4` | `0.99999` | `3.59e-3` | `0` | `0.97` | `2.33` | `0.45` | `0.09` |
| `32` | `S4_woven_bf16` | `3.392` | `5.85×` | `932` | `201.4` | `0.99999` | `3.48e-3` | `0` | `0.95` | `2.36` | `0.12` | `0.09` |
| `32` | `S5a_fp8_w8a16` | `3.685` | `5.38×` | `425` | `201.4` | `0.99971` | `2.39e-2` | `0` | `1.24` | `2.37` | `0.12` | `0.08` |
| `32` | `S5b_mxfp4_hmma` | `3.385` | `5.86×` | **`346`** | `201.4` | `0.99478` | `1.02e-1` | `0` | `0.95` | `2.36` | `0.12` | `0.09` |
| `32` | **`S5b_mxfp4_imma`** | **`3.250`** | **`6.11×`** | **`346`** | `201.4` | `0.99476` | `1.02e-1` | `0` | **`0.81`** | `2.38` | `0.12` | `0.09` |
| `32` | `S4_decode_flash` | `4.613` | `4.30×` | `932` | **`5.1`** | `0.99999` | `3.43e-3` | `0` | `0.96` | `3.56` | `0.12` | `0.09` |
| `32` | `S5b_imma_decode_flash` | `5.047` | `3.93×` | `346` | **`8.0`** | `0.99476` | `1.02e-1` | `0` | `0.76` | `3.62` | `0.12` | `0.09` |

**Workload B Key Takeaways:**
1. **Prefill vs. Decode Linear Crossover (`measured`):**
   - **Prefill (`S = 2048, 4096`):** `S4_woven_bf16` (`15.91 ms` / `33.39 ms`, **`9.30×` / `10.03×`**) and `S5a_fp8_w8a16` (`16.99 ms` / `34.34 ms`, **`8.71×` / `9.75×`**, `169 MiB` weights) win decisively because `M >= 2048` GEMMs are compute-bound (`55–70 TFLOP/s` on `cublasGemmEx`), outpacing `mxfp4_tc(imma)` (`26.87 ms` / `55.05 ms`).
   - **Decode (`M = 1, 8, 32`):** Weight DRAM bandwidth dominates, flipping the crown to **`S5b_mxfp4_imma`** at every batch size (`0.817 ms` [`1.86×`], `1.358 ms` [`6.31×`], `3.250 ms` [`6.11×`]; `Lin = 0.65 / 0.64 / 0.81 ms` vs `bf16_tc`'s `0.79 / 0.83 / 0.95 ms`) while compressing block weights `3.76×` (`90 MiB` vs `338 MiB` raw BF16).
2. **Unstacked `S1_bf16_tc` Regresses Slightly at `M=1` (`0.96×`, `measured`):** At `M=1`, `bf16_tc(rowcol_cublas)` reads 2-byte FP16 weights (same byte count as BF16) while launching 3 kernels per projection (`row_scale` + `cublasGemmEx` + `epilogue` = 21 launches, `Lin = 0.78 ms` vs `0.71 ms` stock GEMV, `inferred`). Once stacked with `sage_sm75` + fused RMSNorm/RoPE/SwiGLU (`S4`), `Prim` drops `3.5×` (`0.53 -> 0.15 ms`) and `Attn` drops `2.8×` (`0.51 -> 0.18 ms`), yielding `0.960 ms` (`1.58×`).
3. **Why `sage_sm75` Beats `bf16_sdpa(flash)` on GQA `32/8` Decode — and Its Scratch Cost (`measured` + `inferred`):** Even at `S_q=1, S_kv=2048`, `sage_sm75` beats `flash` (`0.18 ms` vs `0.42 ms` at `M=1`; `2.33 ms` vs `3.51 ms` at `M=32`, `measured`). Because GQA is `32/8`, `sage_sm75`'s split-$S$ pre-pass quantizes only `H_kv = 8` heads across all 72 SMs, halving KV traffic to INT8 (`inferred`), whereas `flash` (`grid=(32,1,1)` at `M=1`) uses `< 50%` of SMs and re-reads 2-byte BF16 KV `4×` across GQA groups. However, `sage_sm75` allocates **`201.4 MiB`** of temporary KV buffers per step at `M=32` vs **`5.1 MiB`** for `flash` (`measured`) because it re-quantizes all `2048` KV tokens on every decode token.
4. **`fp8_tc(mode="auto")` Crossover Dip at `M=32` (`measured`):** At `M=32`, `S5a` `Lin` (`1.24 ms`) is slower than `S4` (`0.95 ms`) because `_select_auto_outer_mode` keeps `BF16` `W8A16` on `fused` up to `M <= 64` even on large `11008 × 4096` MLP matrices where SWAR unpack + `cublasGemmEx` already overtakes `fused` (`inferred`).

---

## 4. Workload C — Transformer Block LoRA Fine-Tuning (`fwd + bwd`, `r=32`, `8e4` Outliers)

Single-block causal GQA `32/8` (`hidden=4096, mlp=11008, D=128`) forward + backward with `r=32, alpha=64` LoRA adapters on all 7 projections and `±8e4` input activation spikes (`> 65,504` FP16 max).

### C.1 Primary `S=2048` Ablation + `S=4096` Scaling Check — `measured`

| Shape | Rung | Median (ms) | vs `L0` | `WtMiB` | `ActMiB` | `out_cos` | `dX_cos` | `dLoRA_rf` | `NF` | `LinFB` | `AttF` | `AttB` | `Prims` | `LoRA` | `Glue` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `S=2048` | `L0_stock_bf16` | `322.404` | `1.00×` | `342` | `2223.2` | `1.00000` | `0.99999` | `6.39e-3` | `0` | `256.40` | `18.93` | `22.55` | `6.96` | `15.60` | `1.24` |
| `S=2048` | `L1_bf16_tc_stock_sdpa` | `89.854` | `3.59×` | `681` | `2223.2` | `1.00000` | `0.99999` | `6.39e-3` | `0` | `24.36` | `19.04` | `22.50` | `6.99` | `14.86` | `1.24` |
| `S=2048` | **`L2a_bf16_sdpa_cutlass`** | **`53.591`** | **`6.02×`** | `681` | `404.6` | `1.00000` | `0.99999` | **`6.12e-3`** | `0` | `24.56` | `2.20` | **`6.48`** | **`2.58`** | `14.61` | `1.24` |
| `S=2048` | `L2b_bf16_sdpa_flash` | `58.241` | `5.54×` | `681` | `375.5` | `1.00000` | `0.99999` | `6.12e-3` | `0` | `23.55` | `1.87` | `12.03` | `2.49` | `14.68` | `1.23` |
| `S=2048` | `L3_hybrid_sage_cutlass_bwd` | `54.876` | `5.88×` | `681` | **`359.3`** | `1.00000` | `0.99999` | `6.44e-3` | `0` | `24.13` | **`0.69`** | `9.58` | `2.86` | `14.76` | `1.26` |
| `S=2048` | **`L4_fp8_w8a16_cutlass`** | **`58.384`** | **`5.52×`** | **`174`** | `501.5` | `1.00000` | `0.99944` | `4.01e-2` | `0` | `29.22` | `2.26` | `6.86` | `2.76` | `14.09` | `1.25` |
| `S=2048` | `L2c_cutlass_tc_lora_probe` | `53.296` | `6.05×` | `681` | `404.6` | `1.00000` | `0.99999` | `6.12e-3` | `0` | `24.45` | `2.32` | `7.37` | `2.84` | `13.74` | `1.55` |
| `S=4096` | `L2a_bf16_sdpa_cutlass` | `119.616` | — | `681` | `813.6` | `1.00000` | `0.99999` | `6.04e-3` | `0` | `49.70` | `6.57` | `25.63` | `4.54` | `26.96` | `2.86` |
| `S=4096` | `L3_hybrid_sage_cutlass_bwd` | `123.202` | — | `681` | `722.1` | `1.00000` | `0.99999` | `6.22e-3` | `0` | `50.20` | `2.26` | `32.51` | `5.50` | `27.25` | `2.39` |
| `S=4096` | `L2c_cutlass_tc_lora_probe` | `120.523` | — | `681` | `813.6` | `1.00000` | `0.99999` | `6.04e-3` | `0` | `50.31` | `6.68` | `26.12` | `5.06` | `25.96` | `2.40` |

### C.2 Experimental Verdict: Does a Dedicated Turing `SageBwd` Kernel Earn Its Place?

**Judgement: NO — a dedicated Turing `SageBwd` kernel does NOT earn its place in hill climbing for `S <= 4096` LLM LoRA fine-tuning.**

1. **`L3` Hybrid (`Sage-Fwd + Cutlass-Bwd`) is `1.29 ms` slower than `L2a` as shipped (`54.88 ms` vs `53.59 ms`, `measured`):**
   - `sage_sm75` cuts `AttF` by `3.19×` (`2.20 ms -> 0.69 ms`, saving `-1.51 ms`), **but** `sm75_sage_attn_fwd` discards `(m_row, l_row)` instead of writing a `logsumexp` (`LSE`) tensor (`observed fact` in `sm75_sage_attn.cu:1248–1292`). Because `_scaled_dot_product_efficient_attention_backward` requires `(out, logsumexp)`, `L3` must rematerialize `cutlass_microscaled` forward inside `backward()`, inflating `AttB` from `6.48 ms` to `9.58 ms` (`+3.10 ms`, `measured`), though saving `45 MiB` of saved forward attention activations (`359.3` vs `404.6 MiB`).
   - Even if `sage_sm75` were extended to emit `LSE` for zero-rematerialization hybrid training (`estimate`), the maximum gain is bounded by `L2a.AttF - L3.AttF = 1.51 ms` at `S=2048` (**`2.8%`** of `53.59 ms`) and `4.31 ms` at `S=4096` (**`3.6%`** of `119.62 ms`), while degrading `dLoRA` `rel_frob` (`6.12e-3 -> 6.44e-3`, `measured`).
2. **Amdahl's Law Kills `SageBwd` ROI at `S = 2048..4096` (`measured` + `estimate`):**
   - In `L2a` at `S=2048`, `AttB` (`cutlass_microscaled` backward) is only **`6.48 ms` (`12.1%` of `53.59 ms`, `measured`)**. Even if a spill-free SM 7.5 `SageBwd` (`IMMA.8816` + `HMMA.1688`, 5 MMA gemms/tile under `64 KiB` Turing smem) achieved a optimistic `1.5×` speedup over CUTLASS FP16 Tensor Core backward (`6.48 -> 4.32 ms`), it would save **`2.16 ms` (`4.0%` block speedup, `estimate`)** while introducing INT8 gradient quantization bias into `dQ, dK`. Even at `S=4096`, `AttB` is `25.63 ms` (`21.4%`), where `1.5×` yields only `7.1%` (`estimate`).
3. **The Real Hidden Bottleneck Exposed by Breakdown: `r=32` LoRA Adapter Ops (`14.61 ms` = `27.3%` of `L2a`, `measured`!):**
   - Across 7 projections, the tiny `r=32` LoRA adapters (`28.3 GFLOPs` total fwd+bwd) take **`14.61 ms` at `S=2048` (`2.25×` larger than `AttB`!)** and **`26.96 ms` at `S=4096` (exceeding `AttB`'s `25.63 ms`!)** (`measured`).
   - Why? In `L0..L4`, `F.linear` on skinny `r=32` BF16 tensors hits PyTorch's scalar FP32 fallback (`~2 TFLOP/s` effective), and naively routing each skinny GEMM through dynamic `TuringBF16LinearFunction` (`L2c`, `13.74 ms`, `measured`) launches ~210 tiny scale/transpose/GEMM kernels. Reusing the base projection's already-shifted FP16 input activation `(x_fp16, s_x)` with FP16/FP32 LoRA weights on cuBLAS Tensor Cores can collapse `14.61 ms -> ~1.5 ms` (`estimate`), delivering **~6× more wall-clock speedup than `SageBwd`** with zero precision loss.

---

## 5. Summary of What Stacks, What Doesn't, & Integration Edge Cases

### What Genuinely Compounds (`measured`)
- **Prefill & Video DiT (`S4_woven_bf16` & `S5a_fp8_w8a16`):** `bf16_tc` / `fp8_tc` + `sage_sm75` + fused `rmsnorm/rope/swiglu` stack cleanly with zero interference, delivering **`8.06×–9.19×` on DiT (`S=2048..8192`)** and **`9.30×–10.03×` on LLM prefill (`S=2048..4096`)**, while cutting `S=8192` activation VRAM by **`10.4×–12.7×`** (`19,328 -> 1,520 MiB`). `S5a` matches `S4` within `0.5%–6.8%` at **`2×` lower weight VRAM vs raw BF16 (`4×` vs `PrepackedBF16Weight`)**.
- **Autoregressive Decode (`S5b_mxfp4_imma` + `sage_sm75` + fused primitives):** Stacks to **`1.86×` (`M=1`), `6.31×` (`M=8`), and `6.11×` (`M=32`)** over stock BF16 at **`3.76×` weight compression** (`90 MiB` block weights).
- **LoRA Fine-Tuning (`L2a` BF16 & `L4` FP8 W8A16):** Compounds to **`6.02×` (`L2a`, `53.59 ms`)** and **`5.52×` (`L4`, `58.38 ms` at `174 MiB` weights)** with `5.5×` lower activation VRAM (`2,223 -> 405 MiB`) and `0` non-finite elements under `±8e4` input outliers.

### What Doesn't Stack / Integration Findings (`measured` + `inferred`)
1. **`PrepackedBF16Weight` Doubles Static Inference Weight VRAM (`676 MiB` vs `338 MiB` raw BF16, `measured`):** `prepack_bf16_weight()` unconditionally allocates both `w_nt_fp16` (`[N, K]` for forward) and `w_nn_fp16` (`[K, N]` for LoRA `dX` backward) (`observed fact` in `turing_bf16_tc.py:91–100`). Inference callers (`S1..S4`) never touch `w_nn_fp16`, wasting `50%` of weight VRAM.
2. **Direct In-Attention `8e4` `V`-Head Spikes Overflow `bf16_sdpa(mode="cutlass_microscaled")` Backward (`measured`):** Pre-Norm Transformer blocks (`Workload C`) damp `8e4` residual outliers via `RMSNorm` before QKV so `cutlass_microscaled` runs cleanly (`0` `NaN`s). However, when an `8e4` spike enters `SDPA` directly on a single KV head (`V[:, 0, 5, :16] = 8e4`), `mode="flash"` backward produces **`0` non-finite gradients**, whereas `mode="cutlass_microscaled"` backward overflows `dq_fp16`/`dk_fp16` to `NaN` (`measured`, reproduced in `tests/test_stack_bench.py`). Root cause (`inferred` from `turing_bf16_sdpa.py:180–185` & `sm75_bf16_sdpa.cu:45`): `pack_bf16_tensor_pow2` uses `shift = e_unbiased - 14` (`[16384, 32768)`, leaving only `2×` headroom below FP16 max `65,504`) and packs `dO * s_v_heads` with a single global `s_do` even when `s_v_heads` varies by `16,384×` across heads.
3. **Unstacked `bf16_tc` at `M=1` Decode (`0.96×`, `measured`):** Without fused primitives and Tensor Core attention, 21 micro-scale/GEMM/epilogue kernel launches across 7 projections outweigh `cublasGemmEx` gains at `M=1`.
4. **`mxfp4_tc` on Large-Batch Prefill (`M >= 2048`, `measured`):** `1.65×–2.13×` slower than `bf16_tc` / `fp8_tc` and lower block cosine (`~0.9946` vs `0.9997` FP8).
5. **`L3` Hybrid Sage-Fwd + Cutlass-Bwd (`measured`):** Slower than `L2a` (`54.88` vs `53.59 ms`) until `sage_sm75` exports `LSE`.

---

## 6. Ranked Hill-Climbing Backlog (Evidence-Ordered)

| Rank | Target Module | Concrete Change | Bottleneck Addressed (`measured`) | Expected Block Gain (`estimate`) |
|---:|---|---|---|---|
| **1** | `bf16_tc` / `fp8_tc` LoRA | **Shared-Activation Tensor Core LoRA Adapter (`r <= 64`)**: keep `(lora_A, lora_B)` in FP32/FP16 (or prepack `A`) and reuse the base projection's `2^E`-shifted `x_fp16` buffer so `(x @ Aᵀ) @ Bᵀ` + `dA, dB` run directly on `cublasGemmEx` without 42 scalar BF16 fallbacks or 210 dynamic pack launches. | `LoRA` adapter ops = **`14.61 ms` (`28.3%`)** at `S=2048` and **`26.96 ms` (`22.5%`)** at `S=4096` in `L2a`/`L4`. | **`~20%–24%` faster LoRA `fwd+bwd`** (`53.6 -> ~41 ms` at `S=2048`; `119.6 -> ~96 ms` at `S=4096`). |
| **2** | `bf16_tc` | **`prepack_bf16_weight(..., include_bwd: bool = False)`**: omit `w_nn_fp16` / `s_w_nn` allocation when prepacking weights for inference. | `S1..S4` allocate `676–772 MiB` static weights vs `338–386 MiB` raw BF16 (`2.0×` bloat). | **`2.0×` lower static weight VRAM** across all `bf16_tc` inference models (`0` latency cost). |
| **3** | `sage_sm75` & `mxfp4_tc` | **Pre-Quantized KV Cache + Split-KV Decode + Fused QKV / Gate-Up**: cache `(K_int8, scale_K, V_fp16, scale_V)` incrementally per decode token, split `S_kv` across all 72 SMs for `M <= 8`, and fuse `qkv_proj` + `gate_up_proj` (7 -> 4 linear launches). | `M=32` `sage_sm75` allocates `201.4 MiB` scratch & `Attn = 2.38 ms` (`73%` of `3.25 ms` `S5b_imma` step); `M=1` launches 7 separate GEMVs (`0.65 ms`). | **`~35%–45%` faster decode** (`3.25 -> ~1.9 ms` at `M=32`, `0.82 -> ~0.55 ms` at `M=1`) + **`40×` less decode scratch VRAM**. |
| **4** | `bf16_tc` / `fp8_tc` + `bf16_sdpa` | **Fused Residual-Add + RMSNorm + `2^E` Row-Shift Epilogue/Prologue** & **`fp8_tc` `mode="auto"` BF16 Threshold Retune (`M <= 16` for large `N·K`)**: fuse `res = x + down` into `rmsnorm` + `x_fp16` row shift, and route `M=32, N >= 4096` BF16 `W8A16` to `cublas`. | `Linears` are **`76%–85%`** of `S4`/`S5a` prefill/DiT (`28.5 ms` of `33.4 ms` at `S=4096`); `S5a` `M=32` `Lin` dips to `1.24 ms` vs `0.95 ms`. | **`~8%–12%` prefill/DiT gain** + **`23%` faster `M=32` FP8 decode linears**. |
| **5** | `bf16_sdpa` | **Per-Head Headroom-Safe `dO` Packing in `_CutlassMicroscaledSDPAFunction.backward`**: pack `dO * s_v` per head with `shift = e_unbiased - 8` (`[256, 512)` instead of `[16384, 32768)`). | Direct `8e4` `V`-head spikes without Pre-Norm damping overflow CUTLASS FP16 `dq_fp16`/`dk_fp16` (`NaN`). | Eliminates `NaN` on QK-normless / post-projection `V` outliers while keeping `cutlass_microscaled` `1.86×` bwd lead over `flash`. |
| **—** | *(Deprioritized)* | **Dedicated Turing `SageBwd` Kernel (`S <= 4096` LLM LoRA)** | `AttB` is only `6.48 ms` (`12.1%`) at `S=2048`. | **Does not earn its place** (`<= 4%` block gain at `1.5×` kernel speedup + INT8 gradient bias; revisit only for `S >= 8192` DiT training). |

---

## 7. Hardening & Hill-Climbing Pass #1 — Before/After Results (200 W NVIDIA TITAN RTX, `SM 7.5`)

Pass #1 executes Backlog Ranks **#1**, **#2**, and **#5** above plus lifting the `65,536` dimension ceiling hit during live Video DiT integration (`0` register spills [`STL=0, LDL=0`] across all 5 extensions, `measured`).

### 7.1 Summary Before/After Table (`measured`)

| Item | Workload / Artefact | Pre-Pass #1 Baseline (`measured`) | Post-Pass #1 Result (`measured`) | Measured Delta / Outcome |
|---|---|---|---|---|
| **Hardening #1: Lift `65,536` Dimension Cap** (`bf16_tc`, `fp8_tc`, `mxfp4_tc`) | Wide DiT `adaLN` `(1, 80640, 1024)` & Long Video `(80000, 1024, 1024)` | `RuntimeError: M, N, K must be within [1, 65536]` (`sm75_bf16_tc.cu` / `sm75_fp8_tc.cu`) & `gridDim.y` / `int32` overflow traps (`sm75_mxfp4_tc.cu`) | **`0` non-finite** across all 4 `bf16_tc` modes + prepacked (`rel_frob = 1.659e-3` & `1.662e-3`, matching stock BF16 to 7 digits), `fp8_tc(auto)` (`2.65e-2`), and `mxfp4_tc(hmma/imma)` (`1.15e-1`) | Ceiling raised to `2^30` with `int64_t` offsets & 1D / swapped CTA grids |
| **Hill-Climb #2: `prepack_bf16_weight(..., include_bwd=False)`** | Static weight VRAM (`WtMiB`) on `S1..S4` (`4096²`, DiT H24/H32, LLM Prefill/Decode) | `4096²`: `64.03 MiB`; DiT H24: `576 MiB`; DiT H32: `772 MiB`; LLM Prefill: `676 MiB`; Decode `M=1`: `684 MiB` (`2.0×` raw BF16) | `4096²`: **`32.02 MiB`**; DiT H24: **`288 MiB`**; DiT H32: **`386 MiB`**; LLM Prefill: **`338 MiB`**; Decode `M=1`: **`346 MiB`** | **`2.00×` static weight VRAM cut** (`0` latency cost; clear `ValueError` guard if backward is invoked) |
| **Hill-Climb #1: Shared-Scale Tensor Core LoRA** (`L2d_shared_lora` & `L4b_fp8_shared_lora`) | Workload C LoRA `fwd+bwd` (`r=32`, `±8e4` outliers, `samples=25, warmup=8` paired ABBA; `1815–1890 MHz` SM, `54–71 °C`) | `S=2048`: `L0 = 277.03 ms`, `L2a = 47.360 ms` (`5.85×`, `dLoRA_rf = 6.12e-3`), `L4 = 52.161 ms` (`174 MiB`)<br>`S=4096`: `L2a = 105.048 ms`, `L4 = 111.846 ms` | `S=2048`: **`L2d = 37.482 ms` (`7.39×` vs `L0`)**, **`L4b = 46.748 ms` (`5.93×` vs `L0`, `174 MiB`)**<br>`S=4096`: **`L2d = 90.684 ms`**, **`L4b = 104.036 ms`** | **`1.264×` faster (`-9.88 ms`, `-20.9%`)** than `L2a` at `S=2048` & **`1.158×` (`-14.36 ms`)** at `S=4096`, while improving `dLoRA_rf` (`6.12e-3 -> 5.19e-3`) |
| **Hill-Climb #5: Per-Head Headroom-Safe `dO` Pack** (`bf16_sdpa` `cutlass_microscaled` bwd) | Direct un-normed `8e4` `V` + `Q` spikes (`B=1, GQA=32/8, D=128`, focused & unfocused `QK`) | `95,473`–`621,233` `NaN`/`Inf` elements in `dq`/`dk`; `S=2048` / `4096` `fwd+bwd` = `7.480` / `24.309 ms` | **`0` non-finite** across `(out, dq, dk, dv)` (`cos > 0.999` vs FP32); `S=2048` / `4096` `fwd+bwd` = **`6.363` / `21.798 ms`** (`1.63×` / `2.04×` vs `flash`) | Eliminates `NaN`s and speeds up `bwd` by fusing GQA `dK/dV` reduction & removing `.item()` syncs |

### 7.2 Workload C Pass #1 LoRA Ladder (`samples=25, warmup=8`, `1815 -> 1890 MHz` SM, `54 -> 71 °C`) — `measured`

| Shape | Rung | Median (ms) | vs `L0` | vs `L2a` | `WtMiB` | `ActMiB` | `out_cos` | `dX_cos` | `dLoRA_rf` | `NF` | `LinFB` | `AttF` | `AttB` | `Prims` | `LoRA` | `Glue` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `S=2048` | `L0_stock_bf16` | `277.026` | `1.00×` | `0.17×` | `342` | `2223.2` | `1.00000` | `0.99999` | `6.39e-3` | `0` | `217.50` | `17.95` | `19.94` | `6.70` | `13.48` | `1.22` |
| `S=2048` | `L1_bf16_tc_stock_sdpa` | `81.500` | `3.40×` | `0.58×` | `681` | `2223.2` | `1.00000` | `0.99999` | `6.39e-3` | `0` | `21.29` | `17.90` | `19.69` | `6.74` | `13.60` | `1.22` |
| `S=2048` | `L2a_bf16_sdpa_cutlass` | `47.360` | `5.85×` | `1.00×` | `681` | `404.6` | `1.00000` | `0.99999` | `6.12e-3` | `0` | `21.59` | `1.83` | `5.08` | `2.88` | `12.98` | `1.22` |
| `S=2048` | `L2b_bf16_sdpa_flash` | `51.784` | `5.35×` | `0.91×` | `681` | `375.5` | `1.00000` | `0.99999` | `6.12e-3` | `0` | `20.98` | `1.67` | `10.48` | `2.28` | `13.36` | `1.21` |
| `S=2048` | `L3_hybrid_sage_cutlass_bwd` | `48.112` | `5.76×` | `0.98×` | `681` | `359.3` | `1.00000` | `0.99999` | `6.44e-3` | `0` | `21.78` | `0.61` | `7.43` | `2.23` | `13.47` | `1.25` |
| `S=2048` | `L4_fp8_w8a16_cutlass` | `52.161` | `5.31×` | `0.91×` | **`174`** | `502.5` | `1.00000` | `0.99944` | `4.01e-2` | `0` | `26.51` | `1.79` | `5.08` | `2.43` | `13.31` | `1.22` |
| `S=2048` | `L2c_cutlass_tc_lora_probe` | `47.206` | `5.87×` | `1.00×` | `681` | `404.6` | `1.00000` | `0.99999` | `6.12e-3` | `0` | `22.15` | `1.88` | `5.21` | `2.51` | `12.37` | `1.22` |
| `S=2048` | **`L2d_shared_lora`** | **`37.482`** | **`7.39×`** | **`1.26×`** | `681` | `540.8` | `1.00000` | `0.99999` | **`5.19e-3`** | `0` | `22.44` | `1.90` | `5.63` | `2.37` | **`7.03`*** | `1.21` |
| `S=2048` | **`L4b_fp8_shared_lora`** | **`46.748`** | **`5.93×`** | **`1.01×`** | **`174`** | `589.4` | `1.00000` | `0.99944` | `4.00e-2` | `0` | `27.05` | `1.87` | `5.21` | `2.71` | **`7.02`** | `1.21` |
| `S=4096` | `L2a_bf16_sdpa_cutlass` | `105.048` | — | `1.00×` | `681` | `813.6` | `1.00000` | `0.99999` | `6.04e-3` | `0` | `45.01` | `6.03` | `20.56` | `4.57` | `23.60` | `2.38` |
| `S=4096` | `L3_hybrid_sage_cutlass_bwd` | `108.653` | — | `0.97×` | `681` | `722.1` | `1.00000` | `0.99999` | `6.22e-3` | `0` | `45.05` | `2.07` | `26.88` | `4.99` | `24.16` | `2.37` |
| `S=4096` | `L4_fp8_w8a16_cutlass` | `111.846` | — | `0.94×` | **`174`** | `920.6` | `1.00000` | `0.99946` | `3.93e-2` | `0` | `52.76` | `5.99` | `20.11` | `4.56` | `23.04` | `2.38` |
| `S=4096` | `L2c_cutlass_tc_lora_probe` | `106.732` | — | `0.98×` | `681` | `813.6` | `1.00000` | `0.99999` | `6.04e-3` | `0` | `45.69` | `6.11` | `20.90` | `4.97` | `24.10` | `2.38` |
| `S=4096` | **`L2d_shared_lora`** | **`90.684`** | — | **`1.16×`** | `681` | `1085.0` | `1.00000` | `0.99999` | **`5.13e-3`** | `0` | `46.16` | `6.33` | `21.75` | `5.14` | **`13.71`*** | `2.37` |
| `S=4096` | **`L4b_fp8_shared_lora`** | **`104.036`** | — | **`1.01×`** | **`174`** | `1093.2` | `1.00000` | `0.99946` | `3.92e-2` | `0` | `53.44` | `6.05` | `20.73` | `4.98` | **`13.33`** | `2.36` |

*\*Decomposition note (`measured` + `inferred`): When the separate breakdown pass (`recorder != None`) times base linears and LoRA separately, standalone `turing_bf16_lora_adapter` already cuts `LoRA` from `12.98 ms` to `7.03 ms` (`-5.95 ms` at `S=2048`, as seen in `L4b`, `measured`); when uninstrumented `L2d_shared_lora` runs fused `TuringBF16FrozenLoRAFunction`, sharing `(x_fp16, s_x)` and `(dy_fp16, s_dy)` plus fused Base+LoRA epilogues saves an additional **`-3.93 ms`** (`47.360 -> 37.482 ms` = **`-9.88 ms` total**, reducing effective LoRA overhead from `12.98 ms` to `3.10 ms` [`4.19×` faster], `inferred` from `L2d` vs `L2a`/`L4b` deltas), at the cost of `+136 MiB` (`404.6 -> 540.8 MiB` at `S=2048`, `measured`) to keep `(x_fp16, s_x)` live across backward for `dLoRA_A`.*

---

## 8. Hill-Climbing Pass #2A & #2B — Before/After Results (200 W NVIDIA TITAN RTX, `SM 7.5`)

Pass #2 executes Backlog Ranks **#3** (Pass #2A: `sage_sm75` incremental `SageKVCache` + GQA-grouped Split-KV decode + `mxfp4_tc` fused QKV & in-register SwiGLU, `benchmarks/bench_pass2_decode.py`) and **#4** (Pass #2B: `bf16_tc` / `fp8_tc` single-pass fused `RMSNorm`/`Residual+RMSNorm`/`Transpose`/`SwiGLU` + `2^E` packing, shared pre-packed `x` linears, and `fp8_tc(mode="auto")` `fused_rowscale` retune, `benchmarks/bench_pass2_prefill.py`). All modified extensions pass offline `cuobjdump --dump-sass` with **`STL=0, LDL=0, STACK=0`** (`measured`: `sage_sm75` 74 kernels, `mxfp4_tc` 77 kernels, `bf16_tc` 57 kernels, `fp8_tc` 57 kernels, `bf16_sdpa` 36 kernels) and `0` non-finite outputs across `±8e4` outliers and `>65,536` dimensions.

### 8.1 Pass #2A — Workload B Autoregressive Decode (`GQA 32/8`, `4096/11008`, `S_q=1`, paired ABBA `n=25`) — `measured`

| Shape (`M, S_kv`) | `S0_stock_bf16` (ms) | `S5b_mxfp4_imma` (ms / `ActMiB`) | **`P2_fused_qkv_swiglu` (ms / `ActMiB`)** | vs Paired `S5b` | vs `S0` | `Attn` (`S5b -> P2`, ms) | Persistent `KVMiB` (`BF16 -> Sage`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `M=1, S_kv=2048` | `1.546` | `0.841` (`6.29`) | **`0.646` (`0.29`)** | **`1.30×`** | **`2.39×`** | `0.192 -> 0.044` (`4.36×`) | `8.0 -> 6.1` (`-24.2%`) |
| `M=8, S_kv=2048` | `7.731` | `1.284` (`50.34`) | **`0.721` (`1.40`)** | **`1.81×`** | **`10.73×`** | `0.655 -> 0.112` (`5.85×`) | `64.0 -> 48.5` (`-24.2%`) |
| `M=32, S_kv=2048` | `18.269` | `3.383` (`201.36`) | **`1.098` (`5.61`)** | **`2.97×`** | **`16.65×`** | `2.411 -> 0.395` (`6.10×`) | `256.0 -> 194.1` (`-24.2%`) |
| `M=1, S_kv=4096` | `2.041` | `0.889` (`12.29`) | **`0.641` (`0.29`)** | **`1.46×`** | **`3.18×`** | `0.300 -> 0.054` (`5.56×`) | `16.0 -> 12.1` (`-24.2%`) |
| `M=8, S_kv=4096` | `11.899` | `1.921` (`98.35`) | **`0.797` (`1.40`)** | **`2.40×`** | **`14.93×`** | `1.239 -> 0.196` (`6.32×`) | `128.0 -> 97.0` (`-24.2%`) |
| `M=32, S_kv=4096` | `35.030` | `5.938` (`393.39`) | **`1.436` (`5.61`)** | **`3.87×`** | **`24.40×`** | `4.726 -> 0.750` (`6.30×`) | `512.0 -> 388.1` (`-24.2%`) |

- **Effective Memory Bandwidth (`measured`):** At `M=32, S_kv=4096, D=128`, GQA-grouped Split-KV decode reads `388.1 MiB` of cached KV in `0.748 ms` (**`~544 GB/s`**, `87.2%` of TITAN RTX's `624 GB/s` GDDR6 peak).
- **Frozen-Prefill `smooth_k` Invariance (`measured`):** `SageKVCache(smooth_k=True)` freezes the prefill channel mean `μ_0` so softmax shift invariance remains exact across arbitrary decode horizons (`cos = 0.999907`, `rel_frob = 1.365e-2` under `+3σ` drift on `±18` biased-$K$, `3.54×` lower error than `smooth_k=False` and `6.95×` lower than naive running-mean).

### 8.2 Pass #2B — Workload A Video DiT, Workload B Prefill, & `fp8_tc(auto)` Retune (`include_bwd=False`, paired ABBA) — `measured`

| Workload & Shape | `S4_woven_bf16` (ms / `ActMiB`) | **`S4_pass2_shared_x`** (ms / `ActMiB`) | **`S4_pass2_fused`** (ms / `ActMiB`) | `S5a_fp8_w8a16` (ms) | **`S5a_pass2_fused`** (ms, `WtMiB`) | `maxDiff` vs Base |
|---|---:|---:|---:|---:|---:|---:|
| DiT `H24_3072 S=2048` | `12.274` (`348`) | `11.370` (`216`, `1.082×`) | **`11.037`** (`264`, **`1.130×`**) | `12.633` | **`11.792`** (`1.071×`, `144`) | `0.00e+00` |
| DiT `H24_3072 S=4096` | `26.615` (`696`) | `24.907` (`432`, `1.080×`) | **`24.343`** (`528`, **`1.119×`**) | `26.828` | **`25.055`** (`1.071×`, `144`) | `0.00e+00` |
| DiT `H24_3072 S=8192` | `62.457` (`1392`) | `59.471` (**`864`**, `1.063×`) | **`58.963`** (`1056`, **`1.085×`**) | `62.105` | **`59.140`** (`1.050×`, `144`) | `0.00e+00` |
| DiT `H32_4096 S=2048` | `16.226` (`380`) | `15.172` (`206`, `1.080×`) | **`14.830`** (`247`, **`1.121×`**) | `16.840` | **`15.798`** (`1.066×`, `193`) | `0.00e+00` |
| DiT `H32_4096 S=4096` | `36.022` (`760`) | `34.275` (`408`, `1.068×`) | **`33.106`** (`494`, **`1.117×`**) | `36.385` | **`34.279`** (`1.061×`, `193`) | `0.00e+00` |
| DiT `H32_4096 S=8192` | `84.567` (`1520`) | `81.495` (**`816`**, `1.046×`) | **`80.598`** (`988`, **`1.072×`**) | `84.347` | **`80.977`** (`1.042×`, `193`) | `0.00e+00` |
| LLM Prefill `S=2048` | `14.113` (`344`) | `13.062` (`206`, `1.085×`) | **`12.822`** (`247`, **`1.125×`**) | `14.549` | **`13.689`** (`1.063×`, `169`) | `0.00e+00` |
| LLM Prefill `S=4096` | `29.872` (`688`) | `27.752` (`408`, `1.086×`) | **`27.421`** (`494`, **`1.113×`**) | `29.793` | **`28.154`** (`1.058×`, `169`) | `0.00e+00` |
| LLM Decode `M=1` (`2k`) | `0.960` | `0.946` (`1.039×`) | **`0.886`** (`1.104×`) | `0.942`* | **`0.868`** (`1.137×` vs `S4`) | `0.00e+00` |
| LLM Decode `M=32` (`2k`) | `3.373` (`Lin=0.96`) | `3.284` (`1.018×`) | **`3.285`** (`Lin=0.89`) | `3.615`* (`Lin=1.24`) | **`3.291`** (`Lin=0.81`, `1.098×` vs leg) | `1.56e-02` |

*\*Decode `S5a` baseline column shows `S5a_fp8_legacy_m64` (prior `mode="auto"` before `fused_rowscale` retune); paired speedups in parentheses use each rung's paired ABBA `AncS4` or `S5a` anchor (`benchmarks/bench_pass2_prefill.py`).*

- **`fp8_tc(mode="auto")` Root-Cause Finding (`measured`):** Sweeping `M = 1..512` across 8 LLM/DiT shapes refuted switching `M=32` to `cublas` (`cublas` was `1.75×–3.38×` slower due to `5×` weight DRAM traffic vs `fused`'s `1×` FP8 read). The actual `M=32` dip came from redundant `1×32` BF16→FP16 micro-scaling inside every `BM=64` CTA (`173` CTAs on `N=11008`). Adding single-pass `mode="fused_rowscale"` (`< 4 µs` pack + `A_FP16` fused kernel) cut `M=32` projection latency **`1.32×–1.70×`**, dropping `M=32` `S5a` linears from `1.24 ms` to **`0.81 ms`** (`0.92 ms` standalone `S5a_fp8_w8a16`), beating `S4` at half the weight VRAM. Eliminating a `scale.numel() == 1: scale.item()` sync at `M=1` saved an additional `87–150 µs` on `M=1` decode.

---

## 9. Hill-Climbing Pass #3A & #3B — Full-`IMMA` Long-Sequence Video DiT & Direct INT8 Linears (200 W NVIDIA TITAN RTX, `SM 7.5`)

Motivated by a live 50-step Video DiT inference profile (`168.1 s/step` on Turing RTX 8000 at Pass #2 `eb501a8`: `sage_sm75` at `B=1, H=56, S=62,076, D=128` = `119.8 s` [`70.2%`], streamed `int8 -> bf16` wrapper + `bf16_tc` linears = `38.8 s` [`22.8%`], `0.07 s` GPU idle), Pass #3 moves both remaining dominant stages onto Turing's 2×-rate **`IMMA.8816.S8.S8`** Tensor Core pipe with **`0` register spills (`STL=0, LDL=0, STACK=0`)** across all compiled kernels (`sage_sm75`: 98 kernels, `15/15` unit tests; `int8_tc`: 33 kernels, `9/9` unit tests).

### 9.1 Pass #3A — Full-`IMMA` SageAttention-2 (`sage_sm75(pv_quant="int8", smooth_v=True)`, `B=1, H=56, D=128`, paired ABBA) — `measured`

Key mechanisms: (1) L2 KV-head CTA grouping (`blockIdx.x` sweeps `Q`-blocks and GQA query heads per KV head before moving heads, recovering `47.3 -> 60.1 TFLOP/s` before touching MMA instructions) + boustrophedon ("snake") inter-wave KV traversal for `S > 16,384`; (2) single-instruction SFU `ex2.approx.ftz.f32` (`MUFU.EX2`) + `__any_sync` conditional `o_acc` rescale skipping (`>98%` of tiles at `S=62,076`); (3) per-KV-head `smooth_v` + tiled pre-transposed `V_int8_T` + per-row local-max INT8 `P` quantization via IEEE-754 `0x4B400000` full-rate `FFMA` (`0` quarter-rate `I2F`/`F2I` XU ops, `256 IMMA / 0 HMMA` in `D=128` mainloop).

| Sequence Length `S` (`B=1, H=56, D=128`) | `bf16_sdpa(flash)` | Prior `sage_sm75` (`eb501a8`) | Pass #3A `pv="fp16"` (L2+EX2) | **Pass #3A `pv="int8"` (Full-`IMMA`)** | vs `flash` | vs `eb501a8` | Scratch VRAM (`fp16 -> int8`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `S = 4,096` | `27.60 ms` (`17.43 T`) | `10.43 ms` (`46.14 T`) | `8.37 ms` (`57.45 T`) | **`6.48 ms` (`74.21 T`)** | **`4.26×`** | **`1.61×`** | `168 -> 140 MiB` |
| `S = 8,192` | `105.79 ms` (`18.19 T`) | `41.41 ms` (`46.47 T`) | `32.44 ms` (`59.32 T`) | **`24.55 ms` (`78.39 T`)** | **`4.31×`** | **`1.69×`** | `336 -> 280 MiB` |
| `S = 16,384` | `408.36 ms` (`18.85 T`) | `164.17 ms` (`46.88 T`) | `122.73 ms` (`62.71 T`) | **`97.18 ms` (`79.20 T`)** | **`4.20×`** | **`1.69×`** | `672 -> 560 MiB` |
| `S = 32,768` | `1,598.88 ms` (`19.25 T`) | `649.46 ms` (`47.40 T`) | `480.81 ms` (`64.03 T`) | **`394.77 ms` (`77.99 T`)** | **`4.05×`** | **`1.65×`** | `1,345 -> 1,121 MiB` |
| **`S = 62,076` (Video DiT)** | `5,808.36 ms` (`19.02 T`) | `2,334.44 ms` (`47.33 T`) | `1,737.38 ms` (`63.59 T`) | **`1,554.81 ms` (`71.06 T`)** | **`3.74×`** | **`1.50×`** | `2,547 -> 2,123 MiB` (`-424 MiB`) |
| **50-Call Video DiT Step (`S=62,076`)** | `290.42 s/step` | `116.72 s/step` | `86.87 s/step` | **`77.74 s/step`** | **`-212.68 s`** | **`-38.98 s`** | `-424 MiB` |

- **Numerical Quality (`measured` vs IEEE FP32 SDPA):** `N(0,1)` `S=62,076` `cos = 0.999813`, `rel_frob = 1.93e-2` (`3.16×` tighter than fixed `127.0` tile `P` scaling); biased DiT `V` (`±50..55`) `cos = 0.999999` (`smooth_v=True` cuts isolated `P·V` L1 error `3.6×–6.6×`); adversarial `±8e4` BF16 outliers `0` non-finite (`cos = 0.999996–1.000000`). Causal GQA reaches **`84.80 TFLOP/s`** (`D=64`, `S=4096`) and **`66.15 TFLOP/s`** (`D=128`, `S=4096`).

### 9.2 Pass #3B — Direct Per-Row INT8 Weight Linears (`carbons_kernels.int8_tc`, zero prepack, paired ABBA) — `measured`

Replaces streamed `w_int8.to(bf16) -> turing_bf16_gemm -> * w_scale + bias` with zero-prepack `carbons_kernels.int8_tc.turing_int8_rowwise_linear` (`mode="auto"`: lossless SWAR `LOP3+PRMT+HADD2` `w8a16_hmma` for `M <= 16` / precision-critical modulation; outlier-safe dynamic rowwise `w8a8_imma` on 2×-rate `IMMA.8816.S8.S8` for `M > 16`; shared `quantize_bf16_to_int8_rowscale` across Q/K/V and Gate/Up):

| Workload / Shape | Streamed `int8->bf16_tc` Baseline | **`int8_tc` (`mode="auto"` / `prequant_x`)** | Speedup | Effective TOPS | Peak Workspace VRAM Delta |
|---|---:|---:|---:|---:|---:|
| Video DiT `M=62,076`, `5376×5376` | `70.75 ms` | **`36.71 ms`** (`35.08 ms` preq) | **`1.94×` (`2.02×`)** | `97.8` (`102.3`) | `2,659 -> 1,050 MiB` (`-1.57 GiB`) |
| Video DiT `M=62,076`, `14336×5376` | `193.09 ms` | **`94.35 ms`** | **`2.05×`** | **`101.4`** | `6,026 -> 2,268 MiB` (`-3.67 GiB`) |
| Video DiT `M=62,076`, `5376×14336` | `184.70 ms` | **`91.56 ms`** (`88.92 ms` preq) | **`2.02×` (`2.08×`)** | **`104.5` (`107.6`)** | `3,905 -> 1,580 MiB` (`-2.27 GiB`) |
| Video DiT `M=62,076`, `16384×4096` | `176.28 ms` | **`86.94 ms`** | **`2.03×`** | `95.8` | `6,561 -> 2,471 MiB` (`-3.99 GiB`) |
| Video DiT `M=4,300`, `5376×14336` | `14.45 ms` | **`6.04 ms`** (`6.00 ms` preq) | **`2.39×` (`2.41×`)** | **`109.7` (`110.5`)** | `546 -> 191 MiB` |
| DiT AdaLN `M=1`, `80640×1024` (`w8a16_hmma`) | `1.735 ms` | **`0.229 ms`** (`cos = 0.999999`) | **`7.63×`** | — | `317 -> 0.2 MiB` |
| LLM Decode `M=1..32`, `4096²` / `11008×4096` | `0.368–0.949 ms` | **`0.067–0.149 ms`** | **`4.61×–6.76×`** | — | `64–174 -> 0.1–2.1 MiB` |
| **Dual-Stream DiT Block Linears (`M=62,076` + `M=4,300` + `AdaLN`)** | **`733.87 ms`** | **`358.12 ms`** | **`2.05×`** | — | **`-3.99 GiB` peak** |

- **Combined Pass #3A + #3B End-to-End Video DiT Step Projection (`estimate` from measured Pass #2 profile + measured Pass #3A/3B deltas):** Applying both `sage_sm75(pv_quant="int8", smooth_v=True)` (`-38.98 s/step` on 50× `S=62,076` calls) and `int8_tc` (`38.80 -> 18.93 s/step`, `-19.87 s/step`) projects cutting a `168.1 s/step` Turing RTX 8000 denoising step down to **`~109 s/step`** (**`~1.54×` end-to-end step speedup**, saving **`~49 min`** across a 50-step video render while reducing peak workspace VRAM by **`~4.4 GiB`**). *(Live 50-step RTX 8000 validation subsequently measured **`92.9 s/step`** / **`5,376 s` (`1 h 29 m 36 s`)** at `20.8 GB` peak VRAM, beating an Ampere RTX 3090 baseline at `7,214 s` by **`1.34×`**.)*

---

## 10. Hill-Climbing Pass #4A & #4B — Zero-CPU-Sync Top-K Grouped MoE & Native OCP `MXFP8` (200 W NVIDIA TITAN RTX, `SM 7.5`)

Running modern sparse MoE checkpoints (`Inkling-2-Mini` 26.4B looped NVFP4+MXFP8 MoE, `Qwen3-30B-A3B` Block-128 FP8 MoE, 128-expert OCP MXFP4 MoE) via per-expert Python loops (`F.one_hot`, `nonzero().tolist()`, `torch.where()`, and `8–128` separate kernel launches per layer) stalls Turing on CPU-GPU synchronization and kernel launch overhead. Pass #4 eliminates all host syncs (`torch.cuda.set_sync_debug_mode("error")` clean) with two-regime GPU-native Top-K Grouped MoE kernels and zero-dequant `MXFP8` GEMM — verified with **`STL=0, LDL=0, STACK=0, LOCAL=0`** across `127` kernels in `mxfp4_tc` (`15/15` test suites) and `98` kernels in `fp8_tc` (`15/15` test suites).

### 10.1 Pass #4A — Zero-Sync Grouped NVFP4 & MXFP4 MoE (`mxfp4_tc`, `benchmarks/bench_pass4_moefp4.py`, `n=25` ABBA) — `measured`

Two-regime dispatch (`mode="auto"`): `M <= 16` runs slot-parallel decode GEMV (`CHUNK_K=4096` exact-$2^E$ `half2` cache, 4-way unrolled `LDG.E.128`, `PRMT+HFMA2`, deterministic L2 partial reduction — `0` atomics, `0` `memset`); `M > 16` runs pure-GPU histogram + tile scheduler + grouped `BK=64` full-sector `HMMA.1688.F32` (or optional 2×-rate `mode="imma"` for `M >= 32` prefill), with fused `swiglu`, `softcapped_swiglu` (`Inkling-2-Mini`), and `clamped_swiglu` (`OCP MXFP4`).

| Workload | `M` | Active `E` | Eager Loop (ms) | `auto` (ms) | `imma` (ms) | `auto` Speedup (`best`) | Eff. GDDR6 (`GB/s`) | `cos` (`auto` / `imma`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Inkling-2-Mini` NVFP4 (`E=128, k=8, 2304×1152`) | `1` | `8` | `1.8460` | **`0.1173`** | `0.1969` | **`15.74×`** | `305.6` | `0.9999985` / `0.999957` |
| `Inkling-2-Mini` NVFP4 | `4` | `26` | `9.7710` | **`0.3172`** | `0.5325` | **`30.81×`** | **`367.3`** | `0.9999984` / `0.999951` |
| `Inkling-2-Mini` NVFP4 | `16` | `83` | `30.0786` | **`1.0925`** | `1.6220` | **`27.53×`** | `340.4` | `0.9999984` / `0.999951` |
| `Inkling-2-Mini` NVFP4 | `64` | `126` | `46.0430` | **`2.4464`** | `2.4619` | **`18.82×`** | `230.9` | `0.9999973` / `0.999951` |
| `Inkling-2-Mini` NVFP4 | `512` | `128` | `47.4221` | **`4.7888`** | **`3.9420`** | **`9.90×` (`12.03×`)** | `120.7` | `0.9999973` / `0.999952` |
| `128-Expert MXFP4` (`E=128, k=4, 2880×2880`) | `1` | `4` | `0.9515` | **`0.1674`** | `0.3154` | **`5.69×`** | `316.0` | `0.9999984` / `0.999943` |
| `128-Expert MXFP4` | `4` | `15` | `5.4408` | **`0.5128`** | `1.0056` | **`10.61×`** | **`386.8`** | `0.9999984` / `0.999946` |
| `128-Expert MXFP4` | `16` | `52` | `18.5557` | **`1.8309`** | `3.3055` | **`10.13×`** | `375.5` | `0.9999984` / `0.999947` |
| `128-Expert MXFP4` | `512` | `128` | `46.2458` | **`10.3055`** | **`9.7726`** | **`4.49×` (`4.73×`)** | `164.8` | `0.9999979` / `0.999946` |
| `Wide NVFP4` (`E=128, k=8, 4096×1536`) | `1` / `8` | `8` / `49` | `1.3324` / `14.5838` | **`0.2079` / `1.2301`** | `0.4239` / `2.1231` | **`6.41×` / `11.86×`** | **`408.6` / `423.0`** | `0.9999984` / `0.999949` |

### 10.2 Pass #4B — Native OCP `MXFP8` GEMM & Zero-Sync Grouped `MXFP8` / Block-128 `FP8` MoE (`fp8_tc`, `benchmarks/bench_pass4_moefp8.py`, `n=25` ABBA) — `measured`

Zero-dequant branchless OCP MX v1.0 `UE8M0` scale decode (`0 -> 2^-127`, `1..254 -> 2^(s-127)`, `255 -> qNaN`) with 8-lane (`128 B`) coalesced decode sub-warps, 8-warp parallel-slot deterministic `w2` reduction (`M <= 8`), and 2-CTA/SM (`<= 128` regs) grouped `HMMA.1688.F32` prefill (`M > 8`, coalesced 16-byte `UE8M0` scale cache):

| Workload | `M` | Active `E` | Eager Baseline (ms) | Fused (ms) | Speedup | Eff. GDDR6 (`GB/s`) | Temp VRAM Eager / Fused (`MiB`) | `cos` vs FP32 |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| `turing_mxfp8_gemm` (`4096×4096`) | `1` / `4` / `16` | — | `0.728` / `0.729` / `0.730` | **`0.053` / `0.079` / `0.083`** | **`13.66×` / `9.19×` / `8.75×`** | `329.0` (`M=1`) | `164.0` / **`0.06–1.1`** | `0.9999987` |
| `Inkling-2-Mini MXFP8` (`E=128, k=8, 2304×1152`) | `1` | `8` | `3.2093` | **`0.1597`** | **`20.09×`** | **`411.3`** | `67.1` / **`0.05`** | `0.9999986` |
| `Inkling-2-Mini MXFP8` | `4` | `28` | `15.9297` | **`0.5266`** | **`30.25×`** | **`436.7`** | `67.2` / **`0.19`** | `0.9999987` |
| `Inkling-2-Mini MXFP8` | `64` / `512` | `128` | `72.264` / `76.422` | **`3.682` / `4.169`** | **`19.63×` / `18.33×`** | `285.7` / `253.2` | `68.3–76.7` / **`4.5–31.6`** | `0.9999987` |
| `Qwen3-30B-A3B Block-128` (`E=128, k=8, 2048×768`)* | `1` / `4` | `8` / `30` | `1.2274` / `8.6426` | **`0.1105` / `0.3150`** | **`11.10×` / `27.44×`** | `341.7` / **`449.6`** | `0.08–0.25` / **`0.04–0.14`** | `0.9999987` |
| `Qwen3-30B-A3B Block-128`* | `64` / `512` | `125` / `128` | `36.043` / `36.462` | **`1.582` / `2.183`** | **`22.78×` / `16.70×`** | `373.2` / `278.7` | `1.56–11.8` / `3.2–26.3` | `0.9999986` |
| `Wide Block-128` (`E=128, k=8, 4096×1536`)* | `1` / `4` | `8` / `32` | `1.2307` / `9.2631` | **`0.3215` / `1.1124`** | **`3.83×` / `8.33×`** | **`469.8` / `543.2`** | `0.12–0.21` / **`0.07–0.28`** | `0.9999987` |

*\*`Qwen3-30B-A3B` and `Wide Block-128` eager baselines already invoke `turing_fp8_block128_gemm` per active expert rather than materializing FP16 weights; `3.83×–27.44×` therefore measures pure zero-sync grouped fusion + occupancy/L1 scheduling gains.*

- **Combined Pass #4A + #4B Projected 48-Pass `Inkling-2-Mini` MoE Decode (`estimate` from `measured` single-layer `M=1` medians):** Cuts 40 NVFP4 passes (`73.84 -> 4.69 ms`) + 8 MXFP8 passes (`25.67 -> 1.28 ms`) from **`~99.5 ms/tok` down to `~6.0 ms/tok`** (**`~16.6×` MoE decode speedup**).

### 10.3 Live End-to-End `Inkling-2-Mini` (26.4B Looped NVFP4+MXFP8 MoE) Dual Tesla T10 Validation — `measured`

Wired `turing_nvfp4_moe` (20 NVFP4 layers, 44 passes/token) and `turing_mxfp8_moe` (4 MXFP8 layers, 4 passes/token) into `benchmarks/bench_inkling2_turing.py` across 2× 150 W NVIDIA Tesla T10 GPUs (`8.82 GiB` static VRAM per GPU, looped core pinned on `cuda:0` with `0` inter-GPU hops during looping, `load_s = 3.44 s`, `29–32 °C`, `38–41 W`):

- **Real-Checkpoint Parity (`fused` vs legacy per-expert `loop`, exact `Inkling2LoopSoftcappedSwiGLU` raw-gate sigmoid):**
  - `nvfp4_layer0`: `M=1` **`cos = 0.9999933`** (`rel_frob = 3.65e-3`, `0` non-finite), `M=16` **`cos = 0.9999930`** (`0` non-finite).
  - `mxfp8_layer20`: `M=1` **`cos = 0.9999923`** (`rel_frob = 3.95e-3`, `0` non-finite), `M=16` **`cos = 0.9999930`** (`0` non-finite).
- **Paired End-to-End Speedup (`letter_count`, exact answer `17`, eager PyTorch):**
  - **TTFT (`49` prompt tokens):** `2,239.1 ms` (`loop`) $\to$ **`474.9 ms`** (`fused`, **`4.72×` faster**; `spinning_hexagon` `63` prompt tokens = **`339.9 ms`**).
  - **End-to-End Eager Decode:** `2.59 tok/s` (`loop`) $\to$ **`3.87–3.92 tok/s`** (`fused`, **`1.49×–1.51×` wall-clock speedup**).
- **Live Stage-by-Stage Decode Profile (`266.6 ms/tok` uninstrumented / `284.4 ms/tok` sync-instrumented, `10` decode steps):**

| Stage (48 Effective Passes / Token) | Calls / Token | Measured Time (`ms/tok`) | Share of Total | Takeaway |
|---|---:|---:|---:|---|
| **`nvfp4_moe` (Pass #4A `turing_nvfp4_moe`)** | `44` | **`9.79 ms`** (`0.22 ms/call`) | **`3.4%`** | **No longer a bottleneck** |
| **`mxfp8_moe` (Pass #4B `turing_mxfp8_moe`)** | `4` | **`1.14 ms`** (`0.29 ms/call`) | **`0.4%`** | **No longer a bottleneck** |
| `lm_head` (`bf16_tc` prepacked) | `1` | `3.03 ms` | `1.1%` | Fast (`HMMA.1688.F32`) |
| `sconv` (`post_attn` + `post_mlp` PyTorch `causal_conv1d_update` fallback) | `96` | `24.83 ms` | `8.7%` | Python/PyTorch fallback |
| `self_attn` (eager Python attention + `k/v` `sconv` + `bf16_tc` Python dispatch) | `48` | `112.49 ms` | `39.6%` | Launch/Python overhead |
| `other_glue` (router, RMSNorm, AttnRes, loop controllers in eager Python) | — | `133.12 ms` | `46.8%` | Launch/Python overhead |

**Key Insight (`measured`):** Pass #4A + #4B collapse **all 48 MoE passes combined** down to **`10.93 ms/tok`** (`3.8%` of decode time — a `~91 tok/s` MoE-only ceiling on Tesla T10). With both 150 W GPUs sitting at `38–41 W` (`26%` TDP, `29–32 °C`), **`96.2%`** of remaining eager latency is Python dispatch and uncaptured eager glue — making CUDA Graphs / C++ decode engine integration (plus native `causal_conv1d_update` + `SageKVCache`) the clear next lever for end-to-end Turing MoE serving.
