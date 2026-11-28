# Benchmarks, Stack Testing & Hill Climbing

## Stages
1. **Per-Kernel Qualification:** Each kernel module provides an offline SASS audit (`0` register spills), adversarial numerical parity suite (`0` non-finite outputs), and paired ABBA CUDA-event microbenchmark against stock PyTorch / naive dequant baselines on `sm_75`:
   - `benchmarks/fp8_tc_bench.py` — SM 7.5 Ada FP8 (`W8A16`, `W8A8`, `1×128 / 128×128` block-scaled)
   - `benchmarks/mxfp4_tc_bench.py` — SM 7.5 Blackwell MXFP4 / NVFP4 (`hmma` & 2×-rate `imma`)
   - `benchmarks/bf16_sdpa_bench.py` — SM 7.5 micro-scaled BF16 SDPA (`flash` & `cutlass_microscaled`) + fused RMSNorm / SwiGLU / RoPE
   - `benchmarks/sage_sm75_bench.py` — SM 7.5 Turing SageAttention-1 (`IMMA.8816.S8.S8` + `HMMA.1688.F32` + `smooth_k`)
2. **End-to-End Stack Testing (`benchmarks/stack_bench.py` & [STACK_RESULTS.md](STACK_RESULTS.md)):** Full single-block Transformer ablations with paired ABBA CUDA-event timing, static/dynamic VRAM tracking, IEEE FP32 block parity, and per-component CUDA-event breakdowns across:
   - **Workload A (Video DiT Non-Causal Inference):** `8.06×–9.19×` end-to-end speedup (`S4` / `S5a` FP8) and `10.4×–12.7×` lower peak activation VRAM at `S=8192`.
   - **Workload B (LLM Causal Prefill & KV-Cached Decode):** `9.30×–10.03×` prefill (`S4` / `S5a`) and `1.86×–6.31×` decode (`S5b` MXFP4 `imma` at `3.76×` weight compression).
   - **Workload C (LoRA Fine-Tuning `fwd+bwd`, `8e4` Outliers):** `6.02×` BF16 LoRA (`L2a`) and `5.52×` 2×-compressed FP8 LoRA (`L4`) with `5.5×` lower activation VRAM, settling the `SageBwd` vs. LoRA-adapter hill-climbing priority experimentally.
   - Pass `--stock-only` (`python3 -B benchmarks/stack_bench.py --stock-only`) to run the exact same `S0` / `L0` PyTorch BF16 blocks on Ampere / Ada / Blackwell GPUs for apples-to-apples cross-GPU comparison without compiling SM 7.5 extensions.
3. **Hill Climbing:** Systematic tuning of LoRA skinny-GEMM Tensor Core dispatch, `PrepackedBF16Weight` inference memory footprint, pre-quantized Split-KV decode, fused residual/RMSNorm/row-shift boundaries, and outlier headroom driven strictly by the ranked evidence in [STACK_RESULTS.md](STACK_RESULTS.md).
