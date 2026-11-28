# `fp8_tc` — SM 7.5 Ada FP8 (`E4M3` / `E5M2`) Tensor Core Emulation

Status: **In development on branch `feat/fp8-tc`.**

Target: lossless register-unpack of `float8_e4m3fn` and `float8_e5m2` directly into `float16` for Turing `HMMA.1688.F32` Tensor Cores (W8A16 and W8A8, supporting per-tensor, per-channel, and DeepSeek-style 1×128 / 128×128 block scaling) with zero register spills and full 2× weight/bandwidth compression.
