# `bf16_sdpa` — SM 7.5 Micro-Scaled BF16 Flash/Tiled Attention & Fused Epilogues

Status: **In development on branch `feat/bf16-sdpa`.**

Target: replace PyTorch's unfused SM 7.5 BF16 math-SDPA fallback (`sdp_utils.cpp` disables Flash/cuDNN/BF16 mem_efficient below `sm_80`) with a custom `HMMA.1688.F32` online-softmax tiled FlashAttention kernel using exact `2^E` micro-scaling on Q/K/V (causal + GQA + forward/backward), paired with fused BF16 RMSNorm, RoPE, and SwiGLU kernels for full-block stack testing.
