"""Python API for SM 7.5 (Turing) SageAttention-1 (`IMMA.8816.S8.S8` + `HMMA.1688.F32`)."""

from __future__ import annotations

import math
import os
import shutil
from pathlib import Path
from typing import Literal

import torch
from torch.utils.cpp_extension import load

OutDtypeArg = Literal["fp16", "bf16", "fp32"] | torch.dtype | None

_EXT = None
_ROOT = Path(__file__).resolve().parent
_CSRC = _ROOT / "csrc" / "sm75_sage_attn.cu"


def _default_cuda_home() -> str | None:
    if "CUDA_HOME" in os.environ:
        return os.environ["CUDA_HOME"]
    nvcc = shutil.which("nvcc")
    if nvcc:
        return str(Path(nvcc).resolve().parent.parent)
    for candidate in ("/opt/cuda", "/usr/local/cuda"):
        if Path(candidate).is_dir():
            return candidate
    return None


def load_extension(build_dir: Path | None = None, verbose: bool = False):
    """Compile or load the SM 7.5 SageAttention-1 CUDA extension."""
    global _EXT
    if _EXT is not None and build_dir is None:
        return _EXT
    cuda_home = _default_cuda_home()
    if cuda_home:
        os.environ.setdefault("CUDA_HOME", cuda_home)
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "7.5")
    target_build = build_dir or (_ROOT / "build-ext")
    target_build.mkdir(parents=True, exist_ok=True)
    ext = load(
        name="carbons_sm75_sage_attn_ext",
        sources=[str(_CSRC)],
        build_directory=str(target_build),
        extra_cflags=["-O3", "-std=c++20"],
        extra_cuda_cflags=[
            "-O3",
            "-std=c++20",
            "-gencode=arch=compute_75,code=sm_75",
            "--ptxas-options=-v",
        ],
        verbose=verbose,
    )
    if build_dir is None:
        _EXT = ext
    return ext


def _ensure_last_dim_contiguous(t: torch.Tensor) -> torch.Tensor:
    return t if t.stride(-1) == 1 else t.contiguous()


def _resolve_out_dtype_code(out_dtype: OutDtypeArg, default_dtype: torch.dtype) -> int:
    target = default_dtype if out_dtype is None else out_dtype
    if target in ("fp16", torch.float16):
        return 0
    if target in ("bf16", torch.bfloat16):
        return 1
    if target in ("fp32", torch.float32):
        return 2
    raise ValueError(
        f"Unsupported out_dtype={out_dtype!r}; expected None, 'fp16', 'bf16', 'fp32', "
        "torch.float16, torch.bfloat16, or torch.float32"
    )


def sage_quantize_q(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize Query [B, H_q, S_q, D] per 16-row warp block into padded INT8 + FP32 scales."""
    ext = load_extension()
    q_in = _ensure_last_dim_contiguous(q)
    return ext.sage_quant_q_int8(q_in)


def sage_quantize_k(
    k: torch.Tensor,
    smooth_k: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize Key [B, H_kv, S_kv, D] per 64-row tile into padded INT8 + FP32 scales (+ optional K mean)."""
    ext = load_extension()
    k_in = _ensure_last_dim_contiguous(k)
    return ext.sage_quant_k_int8(k_in, bool(smooth_k))


def turing_sage_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    is_causal: bool = False,
    sm_scale: float | None = None,
    smooth_k: bool = True,
    out_dtype: OutDtypeArg = None,
) -> torch.Tensor:
    """SM 7.5 (Turing) SageAttention-1 forward pass (`IMMA.8816.S8.S8` Q@K^T + `HMMA.1688.F32` P@V).

    Args:
        q: Query tensor [B, H_q, S_q, D] in torch.bfloat16 or torch.float16 (D in {64, 128}).
        k: Key tensor [B, H_kv, S_kv, D] in torch.bfloat16 or torch.float16 (H_q % H_kv == 0).
        v: Value tensor [B, H_kv, S_kv, D] in torch.bfloat16 or torch.float16.
        is_causal: Apply upper-left causal mask (`gk <= gq`). Default False (DiT / video diffusion).
        sm_scale: Softmax scale factor (defaults to 1 / sqrt(D)).
        smooth_k: Subtract per-KV-head channel mean `K - mean_s(K)` before INT8 quantization
                  (softmax-invariant; substantially reduces INT8 quantization error on biased K).
        out_dtype: Output dtype (`None` -> matches `q.dtype`, or `'bf16'`/`'fp16'`/`'fp32'`/`torch.dtype`).

    Returns:
        Attention output tensor [B, H_q, S_q, D] in the requested `out_dtype`.
    """
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(
            f"Expected 4D [B, H, S, D] tensors for q, k, v; got {tuple(q.shape)}, "
            f"{tuple(k.shape)}, {tuple(v.shape)}"
        )
    scale = float(sm_scale) if sm_scale is not None else (1.0 / math.sqrt(q.shape[-1]))
    out_code = _resolve_out_dtype_code(out_dtype, q.dtype)
    q_in = _ensure_last_dim_contiguous(q)
    k_in = _ensure_last_dim_contiguous(k)
    v_in = _ensure_last_dim_contiguous(v)
    ext = load_extension()
    return ext.sm75_sage_attn_fwd(q_in, k_in, v_in, bool(is_causal), scale, bool(smooth_k), out_code)
