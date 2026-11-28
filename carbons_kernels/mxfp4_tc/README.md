# `mxfp4_tc` — SM 7.5 Blackwell MXFP4 / NVFP4 (`E2M1`) Tensor Core Emulation

Status: **In development on branch `feat/mxfp4-tc`.**

Target: dual-pipe SM 7.5 Tensor Core execution for `E2M1` FP4 weights with per-32 `E8M0` (MXFP4) and per-16 `E4M3` (NVFP4) block scales:
1. **Lossless FP16 Tensor Core path (`HMMA.1688.F32`)** for W4A16 / BF16-micro-scaled activations.
2. **Lossless 2×-rate INT8 Tensor Core path (`IMMA.8816.S32`)** exploiting the exact integer identity `E2M1 × 2 ∈ ±{0, 1, 2, 3, 4, 6, 8, 12} ⊂ INT8` for W4A8 high-throughput prefill and GEMM.
