"""Python wrapper, quantization helpers, and nn.Module/autograd for SM 7.5 Ada FP8 Tensor Core kernels."""

from __future__ import annotations

from collections.abc import Sequence
import os
import shutil
from pathlib import Path
from typing import Literal

import torch
import torch.nn as nn
from torch.utils.cpp_extension import load

Mode = Literal["auto", "fused", "fused_rowscale", "cublas"]
OutDtype = Literal["fp16", "bf16", "fp32"]
WeightScaleGranularity = Literal["per_tensor", "per_channel", "block128", "group128"]
ActQuantMode = Literal["none", "per_tensor", "per_token", "block128"]

FP8_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)

_EXT = None
_ROOT = Path(__file__).resolve().parent
_CSRC = _ROOT / "csrc" / "sm75_fp8_tc.cu"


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
    """Compile or load the SM 7.5 Ada FP8 Tensor Core CUDA extension."""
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
        name="carbons_sm75_fp8_tc_ext",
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


def _fp8_max_finite(fp8_dtype: torch.dtype) -> float:
    if fp8_dtype == torch.float8_e4m3fn:
        return 448.0
    if fp8_dtype == torch.float8_e5m2:
        return 57344.0
    raise ValueError(f"Unsupported FP8 dtype: {fp8_dtype}")


def quantize_fp8_per_tensor(
    x: torch.Tensor,
    fp8_dtype: torch.dtype = torch.float8_e4m3fn,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a floating-point tensor into FP8 with a single float32 per-tensor scale."""
    max_val = _fp8_max_finite(fp8_dtype)
    x_f32 = x.float()
    amax = x_f32.abs().amax()
    scale = torch.where(amax > 0.0, amax / max_val, torch.ones_like(amax))
    q = (x_f32 / scale).clamp(-max_val, max_val).to(fp8_dtype).contiguous()
    return q, scale.reshape(1).contiguous()


def quantize_fp8_per_channel(
    x: torch.Tensor,
    fp8_dtype: torch.dtype = torch.float8_e4m3fn,
    dim: int = -1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D tensor into FP8 reducing amax along `dim` (e.g. dim=1 for [N, K] weights or [M, K] tokens)."""
    if x.dim() != 2:
        raise ValueError(f"quantize_fp8_per_channel expects a 2D tensor, got shape {tuple(x.shape)}")
    max_val = _fp8_max_finite(fp8_dtype)
    x_f32 = x.float()
    amax = x_f32.abs().amax(dim=dim, keepdim=True)
    scale = torch.where(amax > 0.0, amax / max_val, torch.ones_like(amax))
    q = (x_f32 / scale).clamp(-max_val, max_val).to(fp8_dtype).contiguous()
    return q, scale.squeeze(dim).contiguous()


def quantize_fp8_block128(
    x: torch.Tensor,
    fp8_dtype: torch.dtype = torch.float8_e4m3fn,
    block_m: int = 1,
    block_k: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D tensor into FP8 with 1x128 (`block_m=1`) or 128x128 (`block_m=128`) block scales."""
    if x.dim() != 2:
        raise ValueError(f"quantize_fp8_block128 expects a 2D tensor, got shape {tuple(x.shape)}")
    if block_k != 128 or block_m not in (1, 128):
        raise ValueError("quantize_fp8_block128 supports (block_m=1, block_k=128) or (block_m=128, block_k=128)")
    max_val = _fp8_max_finite(fp8_dtype)
    rows, cols = x.shape
    pad_r = ((rows + block_m - 1) // block_m) * block_m - rows
    pad_c = ((cols + block_k - 1) // block_k) * block_k - cols
    x_f32 = x.float()
    if pad_r > 0 or pad_c > 0:
        x_pad = torch.nn.functional.pad(x_f32, (0, pad_c, 0, pad_r), value=0.0)
    else:
        x_pad = x_f32

    rb = x_pad.shape[0] // block_m
    cb = x_pad.shape[1] // block_k
    grouped = x_pad.reshape(rb, block_m, cb, block_k)
    amax = grouped.abs().amax(dim=(1, 3), keepdim=True)
    scale_4d = torch.where(amax > 0.0, amax / max_val, torch.ones_like(amax))
    q_pad = (grouped / scale_4d).clamp(-max_val, max_val).reshape(x_pad.shape)
    q = q_pad[:rows, :cols].to(fp8_dtype).contiguous()
    scale_2d = scale_4d.reshape(rb, cb).contiguous()
    return q, scale_2d


def unpack_fp8_to_fp16(x: torch.Tensor) -> torch.Tensor:
    """Losslessly unpack an `E4M3FN` or `E5M2` CUDA tensor into `torch.float16`."""
    ext = load_extension()
    x_contig = x if x.is_contiguous() else x.contiguous()
    return ext.unpack_fp8_to_fp16(x_contig)


def _normalize_bias(bias: torch.Tensor | None, n: int) -> torch.Tensor | None:
    if bias is None:
        return None
    if bias.numel() != n:
        raise ValueError(f"bias length {bias.numel()} does not match output dimension N={n}")
    b_f32 = bias.float()
    return b_f32 if b_f32.is_contiguous() else b_f32.contiguous()


def _is_block128_scale(scale: torch.Tensor | float | None, outer_dim: int, k_dim: int) -> bool:
    if not isinstance(scale, torch.Tensor) or scale.dim() != 2:
        return False
    if scale.numel() in (1, outer_dim):
        return False
    num_kb = (k_dim + 127) // 128
    ceil_outer = (outer_dim + 127) // 128
    s0, s1 = scale.shape
    return (s0 in (outer_dim, ceil_outer) and s1 == num_kb) or (s1 in (outer_dim, ceil_outer) and s0 == num_kb)


def _select_auto_outer_mode(m: int, a_dtype: torch.dtype, n: int = 0, k: int = 0) -> str:
    # Measured SM 7.5 TITAN RTX crossover across LLM (4096x4096, 11008x4096, 4096x11008)
    # and Video DiT (3072x3072, 12288x3072, 3072x12288, 16384x4096, 4096x16384) shapes:
    # - BF16 W8A16:
    #   * m <= 16 and n < 8192: BM=16 fused kernel wins in a single launch with zero intermediate buffer.
    #   * m <= max_fused_m (and either m >= 17 or n >= 8192): fused_rowscale (single-pass 2^E BF16->FP16
    #     row-shift + A_FP16 fused TC kernel) eliminates redundant per-CTA/per-K-tile BF16 micro-scaling
    #     across wide N grids and beats both raw BF16 fused (1.33x-2.09x) and cuBLAS (1.14x-2.90x).
    #   * m > max_fused_m: SWAR unpack + cublasGemmEx wins on high-M prefill/DiT shapes (m > 128 when
    #     K >= 12288 and N <= 3072 where weight unpack is small; m > 256 otherwise).
    # - FP16 W8A16 & FP8 W8A8: A_FP16/A_FP8 fused wins through max_fused_m; cublas wins above.
    max_fused_m = 128 if (k >= 12288 and 0 < n <= 3072) else 256
    if a_dtype == torch.bfloat16:
        if m <= 16 and (n == 0 or n < 8192):
            return "fused"
        return "fused_rowscale" if m <= max_fused_m else "cublas"
    return "fused" if m <= max_fused_m else "cublas"


def _select_auto_block128_mode(m: int, out_dtype: OutDtype) -> str:
    # Fused preserves exact FP32 per-block accumulation and wins by 2.3x-4.8x on decode (M <= 128).
    # For M > 128 with FP16/BF16 output, 2^E row-normalized unpack + cuBLAS wins (35-62 TFLOPS).
    if out_dtype == "fp32" or m <= 128:
        return "fused"
    return "cublas"


def _normalize_outer_scale(
    scale: torch.Tensor | float | None,
    expected_len: int,
    name: str,
) -> tuple[torch.Tensor | None, float]:
    if scale is None:
        return None, 1.0
    if isinstance(scale, (int, float)):
        return None, float(scale)
    if scale.numel() == expected_len:
        s_1d = scale.reshape(expected_len)
        if s_1d.dtype != torch.float32:
            s_1d = s_1d.float()
        return (s_1d if s_1d.is_contiguous() else s_1d.contiguous()), 1.0
    if scale.numel() == 1:
        return None, float(scale.item())
    raise ValueError(f"{name} shape {tuple(scale.shape)} is incompatible with outer dimension {expected_len}")


def turing_fp8_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    scale_a: torch.Tensor | float | None = None,
    scale_b: torch.Tensor | float | None = None,
    bias: torch.Tensor | None = None,
    transpose_b: bool = False,
    mode: Mode = "auto",
    out_dtype: OutDtype = "bf16",
    *,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute C = (A * scale_a) @ (B * scale_b) [+ bias] [+ residual] (or B.T if transpose_b=True) on SM 7.5.

    Supports:
    - W8A8 (`float8_e4m3fn` / `float8_e5m2` x `float8_e4m3fn` / `float8_e5m2`)
    - W8A16 (`float16` / `bfloat16` x `float8_e4m3fn` / `float8_e5m2`)
    - Unscaled, per-tensor, per-channel, and (via automatic delegation) 1x128 / 128x128 block scales.
    """
    if a.dim() < 2 or b.dim() != 2:
        raise ValueError(f"Expected a.dim() >= 2 and b.dim() == 2, got {a.dim()}D and {b.dim()}D")

    orig_a_shape = a.shape
    k_dim = orig_a_shape[-1]
    a_2d = a.reshape(-1, k_dim)
    if not a_2d.is_contiguous():
        a_2d = a_2d.contiguous()
    b_2d = b if b.is_contiguous() else b.contiguous()

    m_dim = a_2d.shape[0]
    n_dim = b_2d.shape[0] if transpose_b else b_2d.shape[1]

    res_2d = None
    if residual is not None:
        res_2d = residual.reshape(m_dim, n_dim)
        if not res_2d.is_contiguous():
            res_2d = res_2d.contiguous()

    if isinstance(scale_a, torch.Tensor) and a.dim() > 2 and scale_a.shape[:-1] == orig_a_shape[:-1]:
        scale_a = scale_a.reshape(m_dim, scale_a.shape[-1])
    elif isinstance(scale_a, torch.Tensor) and a.dim() > 2 and scale_a.shape == orig_a_shape[:-1]:
        scale_a = scale_a.reshape(m_dim)

    if _is_block128_scale(scale_b, n_dim, k_dim) or _is_block128_scale(scale_a, m_dim, k_dim):
        if scale_b is None or not _is_block128_scale(scale_b, n_dim, k_dim):
            # Expand scalar/per-channel scale_b to [ceil(N/128) or N, ceil(K/128)] for block128 kernel
            num_kb = (k_dim + 127) // 128
            sb_vec, sb_alpha = _normalize_outer_scale(scale_b, n_dim, "scale_b")
            if sb_vec is None:
                ceil_n = (n_dim + 127) // 128
                sb_shape = (ceil_n, num_kb) if transpose_b else (num_kb, ceil_n)
                scale_b_blk = torch.full(sb_shape, sb_alpha, device=b.device, dtype=torch.float32)
            else:
                if transpose_b:
                    scale_b_blk = sb_vec.unsqueeze(1).expand(n_dim, num_kb).contiguous()
                else:
                    scale_b_blk = sb_vec.unsqueeze(0).expand(num_kb, n_dim).contiguous()
        else:
            scale_b_blk = scale_b
        out_2d = turing_fp8_block128_gemm(
            a_2d,
            b_2d,
            scale_a=scale_a,
            scale_b=scale_b_blk,
            bias=bias,
            transpose_b=transpose_b,
            mode=mode,
            out_dtype=out_dtype,
            residual=res_2d,
        )
        return out_2d.reshape(*orig_a_shape[:-1], n_dim)

    sa_vec, alpha_a = _normalize_outer_scale(scale_a, m_dim, "scale_a")
    sb_vec, alpha_b = _normalize_outer_scale(scale_b, n_dim, "scale_b")
    bias_f32 = _normalize_bias(bias, n_dim)

    resolved_mode = _select_auto_outer_mode(m_dim, a_2d.dtype, n_dim, k_dim) if mode == "auto" else mode
    ext = load_extension()
    out_2d = ext.turing_fp8_gemm_ext(
        a_2d,
        b_2d,
        sa_vec,
        sb_vec,
        alpha_a,
        alpha_b,
        bias_f32,
        transpose_b,
        resolved_mode,
        out_dtype,
        res_2d,
    )
    return out_2d.reshape(*orig_a_shape[:-1], n_dim)


def turing_fp8_block128_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    scale_a: torch.Tensor | float | None,
    scale_b: torch.Tensor,
    bias: torch.Tensor | None = None,
    transpose_b: bool = False,
    mode: Mode = "auto",
    out_dtype: OutDtype = "bf16",
    *,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute DeepSeek/FP8-standard 1x128 / 128x128 block-scaled GEMM on SM 7.5 Tensor Cores."""
    if a.dim() < 2 or b.dim() != 2:
        raise ValueError(f"Expected a.dim() >= 2 and b.dim() == 2, got {a.dim()}D and {b.dim()}D")

    orig_a_shape = a.shape
    k_dim = orig_a_shape[-1]
    a_2d = a.reshape(-1, k_dim)
    if not a_2d.is_contiguous():
        a_2d = a_2d.contiguous()
    b_2d = b if b.is_contiguous() else b.contiguous()

    m_dim = a_2d.shape[0]
    n_dim = b_2d.shape[0] if transpose_b else b_2d.shape[1]
    num_kb = (k_dim + 127) // 128
    ceil_n128 = (n_dim + 127) // 128

    if isinstance(scale_a, torch.Tensor) and a.dim() > 2 and scale_a.shape[:-1] == orig_a_shape[:-1]:
        scale_a = scale_a.reshape(m_dim, scale_a.shape[-1])
    elif isinstance(scale_a, torch.Tensor) and a.dim() > 2 and scale_a.shape == orig_a_shape[:-1]:
        scale_a = scale_a.reshape(m_dim)

    # Parse scale_a: scalar/None (0), per-row [M] (1), or 1x128 [M, ceil(K/128)] (2)
    sa_tensor: torch.Tensor | None = None
    alpha_a = 1.0
    a_scale_mode = 0
    if scale_a is None:
        a_scale_mode = 0
        alpha_a = 1.0
    elif isinstance(scale_a, (int, float)):
        a_scale_mode = 0
        alpha_a = float(scale_a)
    elif scale_a.dim() == 2 and scale_a.shape == (m_dim, num_kb):
        a_scale_mode = 2
        sa_f32 = scale_a if scale_a.dtype == torch.float32 else scale_a.float()
        sa_tensor = sa_f32 if sa_f32.is_contiguous() else sa_f32.contiguous()
    elif scale_a.numel() == m_dim and (scale_a.dim() == 1 or scale_a.shape == (m_dim, 1)):
        a_scale_mode = 1
        sa_f32 = scale_a.reshape(m_dim)
        if sa_f32.dtype != torch.float32:
            sa_f32 = sa_f32.float()
        sa_tensor = sa_f32 if sa_f32.is_contiguous() else sa_f32.contiguous()
    elif scale_a.numel() == 1:
        a_scale_mode = 0
        alpha_a = float(scale_a.item())
    else:
        raise ValueError(
            f"scale_a shape {tuple(scale_a.shape)} must be scalar, ({m_dim},), or ({m_dim}, {num_kb})"
        )

    if scale_b.dim() != 2:
        raise ValueError(f"scale_b must be 2D for block128 GEMM, got shape {tuple(scale_b.shape)}")
    sb_f32 = scale_b.float()
    sb_contig = sb_f32 if sb_f32.is_contiguous() else sb_f32.contiguous()

    if transpose_b:
        if sb_contig.shape == (ceil_n128, num_kb):
            b_is_2d_128 = True
        elif sb_contig.shape == (n_dim, num_kb):
            b_is_2d_128 = False
        else:
            raise ValueError(
                f"For transpose_b=True, scale_b shape {tuple(sb_contig.shape)} must be "
                f"({ceil_n128}, {num_kb}) [128x128] or ({n_dim}, {num_kb}) [1x128]"
            )
    else:
        if sb_contig.shape == (num_kb, ceil_n128):
            b_is_2d_128 = True
        elif sb_contig.shape == (num_kb, n_dim):
            b_is_2d_128 = False
        else:
            raise ValueError(
                f"For transpose_b=False, scale_b shape {tuple(sb_contig.shape)} must be "
                f"({num_kb}, {ceil_n128}) [128x128] or ({num_kb}, {n_dim}) [1x128]"
            )

    res_2d = None
    if residual is not None:
        res_2d = residual.reshape(m_dim, n_dim)
        if not res_2d.is_contiguous():
            res_2d = res_2d.contiguous()

    bias_f32 = _normalize_bias(bias, n_dim)
    resolved_mode = _select_auto_block128_mode(m_dim, out_dtype) if mode == "auto" else mode
    ext = load_extension()
    out_2d = ext.turing_fp8_block128_gemm_ext(
        a_2d,
        b_2d,
        sa_tensor,
        alpha_a,
        a_scale_mode,
        sb_contig,
        b_is_2d_128,
        bias_f32,
        transpose_b,
        resolved_mode,
        out_dtype,
        res_2d,
    )
    return out_2d.reshape(*orig_a_shape[:-1], n_dim)


def turing_fp8_linear_prepacked_x(
    x_fp16: torch.Tensor,
    s_x: torch.Tensor,
    weight_fp8: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    scale_granularity: WeightScaleGranularity = "per_channel",
    mode: Mode = "auto",
    out_dtype: OutDtype = "bf16",
) -> torch.Tensor:
    """Execute FP8 W8A16 Linear directly from pre-packed 2^E `(x_fp16, s_x)` without input re-packing."""
    if x_fp16.dtype != torch.float16:
        raise ValueError(f"x_fp16 must be torch.float16, got {x_fp16.dtype}")
    if scale_granularity in ("block128", "group128"):
        return turing_fp8_block128_gemm(
            x_fp16,
            weight_fp8,
            scale_a=s_x,
            scale_b=weight_scale,
            bias=bias,
            transpose_b=True,
            mode=mode,
            out_dtype=out_dtype,
            residual=residual,
        )
    return turing_fp8_gemm(
        x_fp16,
        weight_fp8,
        scale_a=s_x,
        scale_b=weight_scale,
        bias=bias,
        transpose_b=True,
        mode=mode,
        out_dtype=out_dtype,
        residual=residual,
    )


def _quantize_activation(
    x_2d: torch.Tensor,
    act_quant: ActQuantMode,
    act_fp8_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if act_quant == "none":
        return x_2d, None
    if act_quant == "per_tensor":
        return quantize_fp8_per_tensor(x_2d, fp8_dtype=act_fp8_dtype)
    if act_quant == "per_token":
        return quantize_fp8_per_channel(x_2d, fp8_dtype=act_fp8_dtype, dim=1)
    if act_quant == "block128":
        return quantize_fp8_block128(x_2d, fp8_dtype=act_fp8_dtype, block_m=1, block_k=128)
    raise ValueError(f"Unsupported act_quant: {act_quant}")


def _resolve_out_dtype(x: torch.Tensor, out_dtype: OutDtype | None) -> OutDtype:
    if out_dtype is not None:
        return out_dtype
    if x.dtype == torch.float16:
        return "fp16"
    if x.dtype == torch.float32:
        return "fp32"
    return "bf16"


class TuringFP8FrozenLinearFunction(torch.autograd.Function):
    """Autograd Function for frozen FP8 Linear weights (supports LoRA dX & bias backward)."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight_fp8: torch.Tensor,
        weight_scale: torch.Tensor,
        bias: torch.Tensor | None,
        scale_granularity: WeightScaleGranularity,
        act_quant: ActQuantMode,
        act_fp8_dtype: torch.dtype,
        mode: Mode,
        out_dtype: OutDtype,
    ) -> torch.Tensor:
        orig_shape = x.shape
        n_out, k_in = weight_fp8.shape
        x_2d = x.reshape(-1, k_in)
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()

        ctx.orig_shape = orig_shape
        ctx.input_dtype = x.dtype
        ctx.scale_granularity = scale_granularity
        ctx.act_quant = act_quant
        ctx.act_fp8_dtype = act_fp8_dtype
        ctx.mode = mode
        ctx.has_bias = bias is not None
        ctx.bias_dtype = bias.dtype if bias is not None else None
        ctx.save_for_backward(weight_fp8, weight_scale)

        a_in, scale_a = _quantize_activation(x_2d, act_quant, act_fp8_dtype)
        if scale_granularity in ("block128", "group128"):
            out_2d = turing_fp8_block128_gemm(
                a_in,
                weight_fp8,
                scale_a=scale_a,
                scale_b=weight_scale,
                bias=bias,
                transpose_b=True,
                mode=mode,
                out_dtype=out_dtype,
            )
        else:
            out_2d = turing_fp8_gemm(
                a_in,
                weight_fp8,
                scale_a=scale_a,
                scale_b=weight_scale,
                bias=bias,
                transpose_b=True,
                mode=mode,
                out_dtype=out_dtype,
            )
        return out_2d.reshape(*orig_shape[:-1], n_out)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        weight_fp8, weight_scale = ctx.saved_tensors
        n_out, k_in = weight_fp8.shape
        dy_2d = grad_output.reshape(-1, n_out)
        if not dy_2d.is_contiguous():
            dy_2d = dy_2d.contiguous()

        grad_x = None
        if ctx.needs_input_grad[0]:
            dx_out_dtype = _resolve_out_dtype(grad_output, None)
            if ctx.input_dtype == torch.float16:
                dx_out_dtype = "fp16"
            elif ctx.input_dtype == torch.bfloat16:
                dx_out_dtype = "bf16"
            elif ctx.input_dtype == torch.float32:
                dx_out_dtype = "fp32"

            bwd_fp8_dtype = torch.float8_e5m2 if ctx.act_quant != "none" else ctx.act_fp8_dtype
            scale_gran = ctx.scale_granularity

            if scale_gran == "per_tensor":
                dy_in, s_dy = _quantize_activation(dy_2d, ctx.act_quant, bwd_fp8_dtype)
                dx_2d = turing_fp8_gemm(
                    dy_in,
                    weight_fp8,
                    scale_a=s_dy,
                    scale_b=weight_scale,
                    transpose_b=False,
                    mode=ctx.mode,
                    out_dtype=dx_out_dtype,
                )
            elif scale_gran == "per_channel":
                # In dX = dY @ W, per-output-channel weight_scale [N_out] scales the shared reduction axis N_out:
                # dX = (dY * weight_scale[None, :]) @ W_fp8
                dy_scaled = (dy_2d.float() * weight_scale.reshape(1, n_out)).to(
                    torch.bfloat16 if dy_2d.dtype == torch.bfloat16 else torch.float16
                )
                dy_in, s_dy = _quantize_activation(dy_scaled, ctx.act_quant, bwd_fp8_dtype)
                dx_2d = turing_fp8_gemm(
                    dy_in,
                    weight_fp8,
                    scale_a=s_dy,
                    scale_b=None,
                    transpose_b=False,
                    mode=ctx.mode,
                    out_dtype=dx_out_dtype,
                )
            elif scale_gran == "block128":
                # weight_scale has shape [ceil(N_out/128), ceil(K_in/128)], matching transpose_b=False [num_kb, ceil_n128]
                dy_in, s_dy = _quantize_activation(dy_2d, ctx.act_quant, bwd_fp8_dtype)
                dx_2d = turing_fp8_block128_gemm(
                    dy_in,
                    weight_fp8,
                    scale_a=s_dy,
                    scale_b=weight_scale,
                    transpose_b=False,
                    mode=ctx.mode,
                    out_dtype=dx_out_dtype,
                )
            else:
                # group128 [N_out, ceil(K_in/128)] varies along K_in in blocks of 128 and every row of N_out;
                # unpack frozen weight once for exact dX when group128 is used in backward.
                w_deq = unpack_fp8_to_fp16(weight_fp8).float() * (
                    weight_scale.repeat_interleave(128, dim=1)[:, :k_in]
                )
                dx_2d = (dy_2d.float() @ w_deq).to(
                    torch.float16
                    if dx_out_dtype == "fp16"
                    else (torch.bfloat16 if dx_out_dtype == "bf16" else torch.float32)
                )

            grad_x = dx_2d.reshape(*ctx.orig_shape)

        grad_bias = None
        if ctx.has_bias and ctx.needs_input_grad[3]:
            grad_bias = dy_2d.float().sum(dim=0).to(ctx.bias_dtype)

        return grad_x, None, None, grad_bias, None, None, None, None, None


class TuringFP8Linear(nn.Module):
    """Frozen-weight FP8 Linear layer for SM 7.5 inference and LoRA training (W8A16 & W8A8)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        weight_fp8: torch.Tensor,
        weight_scale: torch.Tensor,
        bias: torch.Tensor | None = None,
        scale_granularity: WeightScaleGranularity = "per_channel",
        act_quant: ActQuantMode = "none",
        act_fp8_dtype: torch.dtype = torch.float8_e4m3fn,
        mode: Mode = "auto",
        out_dtype: OutDtype | None = None,
    ) -> None:
        super().__init__()
        if weight_fp8.dtype not in FP8_DTYPES:
            raise ValueError(f"weight_fp8 must be float8_e4m3fn or float8_e5m2, got {weight_fp8.dtype}")
        if weight_fp8.shape != (out_features, in_features):
            raise ValueError(
                f"weight_fp8 shape {tuple(weight_fp8.shape)} != ({out_features}, {in_features})"
            )
        self.in_features = in_features
        self.out_features = out_features
        self.scale_granularity: WeightScaleGranularity = scale_granularity
        self.act_quant: ActQuantMode = act_quant
        self.act_fp8_dtype = act_fp8_dtype
        self.mode: Mode = mode
        self.out_dtype: OutDtype | None = out_dtype

        self.register_buffer("weight_fp8", weight_fp8.contiguous())
        self.register_buffer("weight_scale", weight_scale.float().contiguous())
        if bias is not None:
            self.bias = nn.Parameter(bias.detach().clone())
        else:
            self.register_parameter("bias", None)

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        fp8_dtype: torch.dtype = torch.float8_e4m3fn,
        scale_granularity: WeightScaleGranularity = "per_channel",
        act_quant: ActQuantMode = "none",
        act_fp8_dtype: torch.dtype = torch.float8_e4m3fn,
        mode: Mode = "auto",
        out_dtype: OutDtype | None = None,
    ) -> "TuringFP8Linear":
        """Quantize an existing `nn.Linear` into a 2x-compressed `TuringFP8Linear` module."""
        w = linear.weight.detach()
        if scale_granularity == "per_tensor":
            w_fp8, w_scale = quantize_fp8_per_tensor(w, fp8_dtype=fp8_dtype)
        elif scale_granularity == "per_channel":
            w_fp8, w_scale = quantize_fp8_per_channel(w, fp8_dtype=fp8_dtype, dim=1)
        elif scale_granularity == "block128":
            w_fp8, w_scale = quantize_fp8_block128(w, fp8_dtype=fp8_dtype, block_m=128, block_k=128)
        elif scale_granularity == "group128":
            w_fp8, w_scale = quantize_fp8_block128(w, fp8_dtype=fp8_dtype, block_m=1, block_k=128)
        else:
            raise ValueError(f"Unsupported scale_granularity: {scale_granularity}")

        return cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            weight_fp8=w_fp8,
            weight_scale=w_scale,
            bias=linear.bias,
            scale_granularity=scale_granularity,
            act_quant=act_quant,
            act_fp8_dtype=act_fp8_dtype,
            mode=mode,
            out_dtype=out_dtype,
        )

    def forward(self, x: torch.Tensor, *, residual: torch.Tensor | None = None) -> torch.Tensor:
        resolved_out = _resolve_out_dtype(x, self.out_dtype)
        if torch.is_grad_enabled() and (
            x.requires_grad or (self.bias is not None and self.bias.requires_grad)
        ):
            out = TuringFP8FrozenLinearFunction.apply(
                x,
                self.weight_fp8,
                self.weight_scale,
                self.bias,
                self.scale_granularity,
                self.act_quant,
                self.act_fp8_dtype,
                self.mode,
                resolved_out,
            )
            return (out + residual) if residual is not None else out

        orig_shape = x.shape
        x_2d = x.reshape(-1, self.in_features)
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()
        a_in, scale_a = _quantize_activation(x_2d, self.act_quant, self.act_fp8_dtype)
        if self.scale_granularity in ("block128", "group128"):
            out_2d = turing_fp8_block128_gemm(
                a_in,
                self.weight_fp8,
                scale_a=scale_a,
                scale_b=self.weight_scale,
                bias=self.bias,
                transpose_b=True,
                mode=self.mode,
                out_dtype=resolved_out,
                residual=residual,
            )
        else:
            out_2d = turing_fp8_gemm(
                a_in,
                self.weight_fp8,
                scale_a=scale_a,
                scale_b=self.weight_scale,
                bias=self.bias,
                transpose_b=True,
                mode=self.mode,
                out_dtype=resolved_out,
                residual=residual,
            )
        return out_2d.reshape(*orig_shape[:-1], self.out_features)

    def forward_prepacked_x(
        self,
        x_fp16: torch.Tensor,
        s_x: torch.Tensor,
        *,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass consuming a shared 2^E pre-packed `(x_fp16, s_x)` buffer (`act_quant='none'`)."""
        if self.act_quant != "none":
            raise ValueError(f"forward_prepacked_x requires act_quant='none', got {self.act_quant!r}")
        resolved_out: OutDtype = self.out_dtype if self.out_dtype is not None else "bf16"
        return turing_fp8_linear_prepacked_x(
            x_fp16,
            s_x,
            self.weight_fp8,
            self.weight_scale,
            bias=self.bias,
            residual=residual,
            scale_granularity=self.scale_granularity,
            mode=self.mode,
            out_dtype=resolved_out,
        )

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"weight_dtype={self.weight_fp8.dtype}, scale_granularity={self.scale_granularity!r}, "
            f"act_quant={self.act_quant!r}, mode={self.mode!r}, bias={self.bias is not None}"
        )


def concat_fp8_linear_weights(modules: Sequence[TuringFP8Linear]) -> TuringFP8Linear:
    """Concatenate `TuringFP8Linear` projections along `out_features` (e.g. Q+K+V or Gate+Up) at 1 byte/param."""
    if len(modules) < 1:
        raise ValueError("modules must be non-empty")
    first = modules[0]
    in_f = first.in_features
    gran = first.scale_granularity
    if gran not in ("per_channel", "group128", "block128"):
        raise ValueError(f"concat_fp8_linear_weights requires per_channel/group128/block128, got {gran!r}")
    for m in modules:
        if m.in_features != in_f or m.scale_granularity != gran or m.weight_fp8.dtype != first.weight_fp8.dtype:
            raise ValueError("Incompatible TuringFP8Linear modules in concat_fp8_linear_weights")
        if gran == "block128" and (m.out_features % 128) != 0 and m is not modules[-1]:
            raise ValueError("block128 concatenation requires non-final out_features to be multiples of 128")

    w_cat = torch.cat([m.weight_fp8 for m in modules], dim=0).contiguous()
    s_cat = torch.cat([m.weight_scale for m in modules], dim=0).contiguous()
    has_bias = any(m.bias is not None for m in modules)
    if has_bias:
        b_parts = [
            m.bias.detach()
            if m.bias is not None
            else torch.zeros(m.out_features, device=w_cat.device, dtype=torch.float32)
            for m in modules
        ]
        b_cat: torch.Tensor | None = torch.cat(b_parts, dim=0).contiguous()
    else:
        b_cat = None

    return TuringFP8Linear(
        in_features=in_f,
        out_features=int(w_cat.shape[0]),
        weight_fp8=w_cat,
        weight_scale=s_cat,
        bias=b_cat,
        scale_granularity=gran,
        act_quant=first.act_quant,
        act_fp8_dtype=first.act_fp8_dtype,
        mode=first.mode,
        out_dtype=first.out_dtype,
    )


def turing_fp8_qkv_prepacked_x(
    x_fp16: torch.Tensor,
    s_x: torch.Tensor,
    qkv_linear: TuringFP8Linear,
    qkv_sizes: tuple[int, int, int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run fused FP8 QKV projection from pre-packed `(x_fp16, s_x)`."""
    if x_fp16.dim() < 2:
        raise ValueError(f"Expected x_fp16.dim() >= 2, got {x_fp16.dim()}D")
    n0, n1, n2 = int(qkv_sizes[0]), int(qkv_sizes[1]), int(qkv_sizes[2])
    orig_shape = x_fp16.shape
    x_2d = x_fp16.reshape(-1, orig_shape[-1])
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    m_dim = x_2d.shape[0]
    n_tot = n0 + n1 + n2

    resolved_mode = (
        _select_auto_outer_mode(m_dim, torch.float16, n_tot, qkv_linear.in_features)
        if qkv_linear.mode == "auto"
        else qkv_linear.mode
    )
    if resolved_mode == "cublas" and qkv_linear.scale_granularity in ("per_channel", "per_tensor"):
        s_1d = s_x.reshape(-1)
        if not s_1d.is_contiguous():
            s_1d = s_1d.contiguous()
        sb_vec, alpha_b = _normalize_outer_scale(qkv_linear.weight_scale, n_tot, "weight_scale")
        bias_f32 = _normalize_bias(qkv_linear.bias, n_tot)
        ext = load_extension()
        q_2d, k_2d, v_2d = ext.turing_fp8_qkv_cublas_prepacked_x_ext(
            x_2d, s_1d, qkv_linear.weight_fp8, sb_vec, alpha_b, bias_f32, n0, n1, n2
        )
        prefix = orig_shape[:-1]
        return q_2d.view(*prefix, n0), k_2d.view(*prefix, n1), v_2d.view(*prefix, n2)

    qkv = qkv_linear.forward_prepacked_x(x_fp16, s_x)
    q, k, v = qkv.split((n0, n1, n2), dim=-1)
    return q.contiguous(), k.contiguous(), v.contiguous()


def turing_fp8_gate_up_swiglu_pack_prepacked_x(
    x_fp16: torch.Tensor,
    s_x: torch.Tensor,
    gate_up_linear: TuringFP8Linear,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run fused FP8 `[2*mlp, K]` Gate+Up + single-pass SwiGLU + 2^E row-shift returning `(mlp_fp16, s_mlp)`."""
    if x_fp16.dim() < 2:
        raise ValueError(f"Expected x_fp16.dim() >= 2, got {x_fp16.dim()}D")
    orig_shape = x_fp16.shape
    x_2d = x_fp16.reshape(-1, orig_shape[-1])
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    m_dim = x_2d.shape[0]
    n_gu = gate_up_linear.out_features
    mlp_dim = n_gu // 2

    resolved_mode = (
        _select_auto_outer_mode(m_dim, torch.float16, n_gu, gate_up_linear.in_features)
        if gate_up_linear.mode == "auto"
        else gate_up_linear.mode
    )
    if resolved_mode == "cublas" and gate_up_linear.scale_granularity in ("per_channel", "per_tensor"):
        s_1d = s_x.reshape(-1)
        if not s_1d.is_contiguous():
            s_1d = s_1d.contiguous()
        sb_vec, alpha_b = _normalize_outer_scale(gate_up_linear.weight_scale, n_gu, "weight_scale")
        bias_f32 = _normalize_bias(gate_up_linear.bias, n_gu)
        ext = load_extension()
        mlp_2d, s_mlp_1d = ext.turing_fp8_gate_up_swiglu_pack_cublas_prepacked_x_ext(
            x_2d, s_1d, gate_up_linear.weight_fp8, sb_vec, alpha_b, bias_f32
        )
        prefix = orig_shape[:-1]
        return mlp_2d.view(*prefix, mlp_dim), s_mlp_1d.view(*prefix)

    from carbons_kernels.bf16_tc import fused_swiglu_pack_bf16

    gu = gate_up_linear.forward_prepacked_x(x_fp16, s_x)
    gate, up = gu.split((mlp_dim, mlp_dim), dim=-1)
    return fused_swiglu_pack_bf16(gate.contiguous(), up.contiguous())


# ===========================================================================
# Pass #4B: Native SM 7.5 MXFP8 GEMM & Zero-Sync Grouped FP8 / MXFP8 MoE
# ===========================================================================

MXFP8GemmMode = Literal["auto", "gemv", "hmma", "fused"]
MoEMode = Literal["auto", "decode", "decode_det", "decode_atomic", "prefill"]
GateUpLayout = Literal["interleaved", "split"]
MoEActivation = Literal["swiglu", "softcapped_swiglu"]
OutDtypeArg = OutDtype | torch.dtype | None

_E8M0_DTYPES: tuple[torch.dtype, ...] = (
    (torch.uint8, torch.float8_e8m0fnu) if hasattr(torch, "float8_e8m0fnu") else (torch.uint8,)
)


def _normalize_out_dtype_arg(out_dtype: OutDtypeArg, default_dtype: torch.dtype) -> tuple[OutDtype, torch.dtype]:
    target = default_dtype if out_dtype is None else out_dtype
    if target in ("fp16", torch.float16):
        return "fp16", torch.float16
    if target in ("bf16", torch.bfloat16):
        return "bf16", torch.bfloat16
    if target in ("fp32", torch.float32):
        return "fp32", torch.float32
    raise ValueError(f"Unsupported out_dtype={out_dtype!r}; expected 'fp16', 'bf16', 'fp32', or torch.dtype")


def _as_contig_u8_e8m0(scale_e8m0: torch.Tensor, name: str) -> torch.Tensor:
    if scale_e8m0.dtype not in _E8M0_DTYPES:
        raise ValueError(f"{name} must have dtype uint8 or float8_e8m0fnu, got {scale_e8m0.dtype}")
    s_u8 = scale_e8m0.view(torch.uint8)
    return s_u8 if s_u8.is_contiguous() else s_u8.contiguous()


def decode_ue8m0_to_f32(scale_e8m0: torch.Tensor) -> torch.Tensor:
    """Decode an OCP MX v1.0 UE8M0 tensor (`uint8` or `float8_e8m0fnu`) into exact IEEE FP32 (`0->2^-127, 255->NaN`)."""
    raw = _as_contig_u8_e8m0(scale_e8m0, "scale_e8m0").to(torch.int32)
    bits = torch.where(
        raw == 0,
        torch.tensor(0x00400000, dtype=torch.int32, device=raw.device),
        torch.where(
            raw == 255,
            torch.tensor(0x7FC00000, dtype=torch.int32, device=raw.device),
            raw << 23,
        ),
    )
    return bits.view(torch.float32)


def quantize_mxfp8(
    x: torch.Tensor,
    fp8_dtype: torch.dtype = torch.float8_e4m3fn,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize `[..., K]` tensor into OCP MXFP8 (`float8_e4m3fn` + per-32 `UE8M0` `uint8` scales)."""
    if x.dim() < 2:
        raise ValueError(f"quantize_mxfp8 expects dim >= 2, got shape {tuple(x.shape)}")
    max_val = _fp8_max_finite(fp8_dtype)
    max_pow2_exp = 8 if fp8_dtype == torch.float8_e4m3fn else 15
    orig_shape = x.shape
    k_cols = orig_shape[-1]
    rows = x.numel() // k_cols
    num_blocks = (k_cols + 31) // 32
    k_pad = num_blocks * 32

    x_f32 = x.reshape(rows, k_cols).float()
    if k_pad > k_cols:
        x_f32 = torch.nn.functional.pad(x_f32, (0, k_pad - k_cols), value=0.0)
    blocks = x_f32.view(rows, num_blocks, 32)
    amax = blocks.abs().amax(dim=-1)

    _, frexp_exp = torch.frexp(amax)
    unbiased_exp = frexp_exp.to(torch.int32) - 1
    shared_exp = (unbiased_exp - max_pow2_exp).clamp(-127, 127)
    # Bump shared_exp by +1 if amax exceeds max_val * 2^shared_exp (e.g. mantissa > 1.75 for E4M3)
    raw_cand = (shared_exp + 127).clamp(0, 254).to(torch.uint8)
    cand_scale = decode_ue8m0_to_f32(raw_cand)
    shared_exp = torch.where(amax > max_val * cand_scale, (shared_exp + 1).clamp(-127, 127), shared_exp)

    raw_e8m0 = torch.where(
        amax > 0.0,
        (shared_exp + 127).to(torch.uint8),
        torch.tensor(127, dtype=torch.uint8, device=x.device),
    )
    raw_e8m0 = torch.where(
        torch.isfinite(amax),
        raw_e8m0,
        torch.tensor(255, dtype=torch.uint8, device=x.device),
    )

    scale_f32 = decode_ue8m0_to_f32(raw_e8m0)
    inv_scale = torch.where(amax > 0.0, 1.0 / scale_f32, torch.zeros_like(scale_f32))
    q_pad = (blocks * inv_scale.unsqueeze(-1)).clamp(-max_val, max_val).view(rows, k_pad)
    q = q_pad[:, :k_cols].to(fp8_dtype).reshape(orig_shape).contiguous()
    s = raw_e8m0.reshape(*orig_shape[:-1], num_blocks).contiguous()
    return q, s


def turing_mxfp8_gemm(
    a: torch.Tensor,
    w_fp8: torch.Tensor,
    scale_e8m0: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    mode: MXFP8GemmMode = "auto",
    out_dtype: OutDtypeArg = "bf16",
) -> torch.Tensor:
    """Compute `a @ (w_fp8 * 2^(scale_e8m0 - 127)).T [+ bias]` on SM 7.5 with zero unpacked weight HBM."""
    if a.dim() < 2 or w_fp8.dim() != 2 or scale_e8m0.dim() != 2:
        raise ValueError(
            f"Expected a.dim() >= 2, w_fp8.dim() == 2, scale_e8m0.dim() == 2; "
            f"got {a.dim()}D, {w_fp8.dim()}D, {scale_e8m0.dim()}D"
        )
    out_str, out_torch_dt = _normalize_out_dtype_arg(out_dtype, a.dtype)
    orig_a_shape = a.shape
    k_dim = orig_a_shape[-1]
    n_dim = w_fp8.shape[0]
    a_2d = a.reshape(-1, k_dim)
    if a_2d.shape[0] == 0:
        return torch.empty((*orig_a_shape[:-1], n_dim), device=a.device, dtype=out_torch_dt)

    if not a_2d.is_contiguous():
        a_2d = a_2d.contiguous()
    w_2d = w_fp8 if w_fp8.is_contiguous() else w_fp8.contiguous()
    s_2d = _as_contig_u8_e8m0(scale_e8m0, "scale_e8m0")
    bias_f32 = _normalize_bias(bias, n_dim)

    ext = load_extension()
    out_2d = ext.turing_mxfp8_gemm_ext(a_2d, w_2d, s_2d, bias_f32, mode, out_str)
    return out_2d.reshape(*orig_a_shape[:-1], n_dim)


def _validate_moe_common(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    gate_up_layout: str,
    activation: str,
    out_dtype: OutDtypeArg,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[int, ...], int, int, bool, bool, OutDtype, torch.dtype]:
    if x.dim() < 2:
        raise ValueError(f"Expected x.dim() >= 2, got {x.dim()}D")
    if gate_up_layout not in ("interleaved", "split"):
        raise ValueError(f"gate_up_layout must be 'interleaved' or 'split', got {gate_up_layout!r}")
    if activation not in ("swiglu", "softcapped_swiglu"):
        raise ValueError(f"activation must be 'swiglu' or 'softcapped_swiglu', got {activation!r}")

    orig_x_shape = tuple(x.shape)
    k_dim = orig_x_shape[-1]
    x_2d = x.reshape(-1, k_dim)
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    m_dim = x_2d.shape[0]

    if topk_ids.dim() < 2 or topk_weights.dim() < 2:
        raise ValueError("topk_ids and topk_weights must have dim >= 2")
    top_k = topk_ids.shape[-1]
    ids_2d = topk_ids.reshape(-1, top_k)
    weights_2d = topk_weights.reshape(-1, topk_weights.shape[-1])
    if ids_2d.shape != (m_dim, top_k) or weights_2d.shape != (m_dim, top_k):
        raise ValueError(
            f"topk_ids {tuple(topk_ids.shape)} and topk_weights {tuple(topk_weights.shape)} "
            f"must flatten to ({m_dim}, {top_k})"
        )
    if not ids_2d.is_contiguous():
        ids_2d = ids_2d.contiguous()
    if not weights_2d.is_contiguous():
        weights_2d = weights_2d.contiguous()

    out_str, out_torch_dt = _normalize_out_dtype_arg(out_dtype, x.dtype)
    interleaved = gate_up_layout == "interleaved"
    use_softcap = activation == "softcapped_swiglu"
    return (
        x_2d,
        ids_2d,
        weights_2d,
        orig_x_shape,
        m_dim,
        k_dim,
        interleaved,
        use_softcap,
        out_str,
        out_torch_dt,
    )


def turing_mxfp8_moe(
    x: torch.Tensor,
    w13_fp8: torch.Tensor,
    w13_scale_e8m0: torch.Tensor,
    w2_fp8: torch.Tensor,
    w2_scale_e8m0: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    gate_up_layout: GateUpLayout = "interleaved",
    activation: MoEActivation = "swiglu",
    gate_softcap: float = 0.0,
    up_softcap: float = 0.0,
    mode: MoEMode = "auto",
    out_dtype: OutDtypeArg = None,
) -> torch.Tensor:
    """Zero-CPU-sync Top-K Grouped OCP MXFP8 (`E4M3 + UE8M0`) MoE on SM 7.5."""
    (
        x_2d,
        ids_2d,
        weights_2d,
        orig_x_shape,
        m_dim,
        k_dim,
        interleaved,
        use_softcap,
        out_str,
        out_torch_dt,
    ) = _validate_moe_common(x, topk_ids, topk_weights, gate_up_layout, activation, out_dtype)

    if m_dim == 0:
        return torch.empty(orig_x_shape, device=x.device, dtype=out_torch_dt)

    w13_c = w13_fp8 if w13_fp8.is_contiguous() else w13_fp8.contiguous()
    w2_c = w2_fp8 if w2_fp8.is_contiguous() else w2_fp8.contiguous()
    s13_c = _as_contig_u8_e8m0(w13_scale_e8m0, "w13_scale_e8m0")
    s2_c = _as_contig_u8_e8m0(w2_scale_e8m0, "w2_scale_e8m0")

    ext = load_extension()
    out_2d = ext.turing_fp8_moe_ext(
        x_2d,
        w13_c,
        s13_c,
        w2_c,
        s2_c,
        ids_2d,
        weights_2d,
        True,
        interleaved,
        use_softcap,
        float(gate_softcap),
        float(up_softcap),
        mode,
        out_str,
    )
    return out_2d.reshape(*orig_x_shape[:-1], k_dim)


def turing_fp8_block128_moe(
    x: torch.Tensor,
    w13_fp8: torch.Tensor,
    w13_scale_inv: torch.Tensor,
    w2_fp8: torch.Tensor,
    w2_scale_inv: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    gate_up_layout: GateUpLayout = "split",
    activation: MoEActivation = "swiglu",
    gate_softcap: float = 0.0,
    up_softcap: float = 0.0,
    mode: MoEMode = "auto",
    out_dtype: OutDtypeArg = None,
) -> torch.Tensor:
    """Zero-CPU-sync Top-K Grouped DeepSeek/Qwen Block-128 (`E4M3 + 128x128 scale_inv`) MoE on SM 7.5."""
    (
        x_2d,
        ids_2d,
        weights_2d,
        orig_x_shape,
        m_dim,
        k_dim,
        interleaved,
        use_softcap,
        out_str,
        out_torch_dt,
    ) = _validate_moe_common(x, topk_ids, topk_weights, gate_up_layout, activation, out_dtype)

    if m_dim == 0:
        return torch.empty(orig_x_shape, device=x.device, dtype=out_torch_dt)

    w13_c = w13_fp8 if w13_fp8.is_contiguous() else w13_fp8.contiguous()
    w2_c = w2_fp8 if w2_fp8.is_contiguous() else w2_fp8.contiguous()
    s13_f = w13_scale_inv if w13_scale_inv.dtype == torch.float32 else w13_scale_inv.float()
    s2_f = w2_scale_inv if w2_scale_inv.dtype == torch.float32 else w2_scale_inv.float()
    s13_c = s13_f if s13_f.is_contiguous() else s13_f.contiguous()
    s2_c = s2_f if s2_f.is_contiguous() else s2_f.contiguous()

    ext = load_extension()
    out_2d = ext.turing_fp8_moe_ext(
        x_2d,
        w13_c,
        s13_c,
        w2_c,
        s2_c,
        ids_2d,
        weights_2d,
        False,
        interleaved,
        use_softcap,
        float(gate_softcap),
        float(up_softcap),
        mode,
        out_str,
    )
    return out_2d.reshape(*orig_x_shape[:-1], k_dim)

