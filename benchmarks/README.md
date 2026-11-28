# Benchmarks, Stack Testing & Hill Climbing

## Stages
1. **Per-Kernel Qualification:** Each kernel module provides a SASS audit (`0` spills), adversarial numerical parity suite (`0` non-finite outputs), and ABBA CUDA-event microbenchmark against stock PyTorch / naive dequant baselines on `sm_75`.
2. **Stack Testing (Planned once all 4 kernels merge to `main`):** End-to-end Transformer block forward, backward (LoRA), and autoregressive decode/prefill ablations measuring whether `bf16_tc`, `bf16_sdpa`, `fp8_tc`, `mxfp4_tc`, and fused norm/RoPE/SwiGLU genuinely compound in wall-clock throughput and VRAM footprint.
3. **Hill Climbing:** Systematic tuning of tile shapes, double-buffering/swizzle schedules, K-split thresholds, warp specializations, and fusion boundaries driven strictly by paired ABBA measurements on live SM 7.5 silicon.
