"""Python wrapper & PyTorch autograd Functions for SM 7.5 micro-scaled BF16 Tensor Core kernels."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
from torch.utils.cpp_extension import load

Mode = Literal["vec32", "tile", "prescaled_vec32", "rowcol_cublas"]
PrepackMode = Literal["prescaled_vec32", "rowcol_cublas"]
OutDtype = Literal["bf16", "fp32"]

_EXT = None
_ROOT = Path(__file__).resolve().parent
_CSRC = _ROOT / "csrc" / "sm75_bf16_tc.cu"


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


@dataclass(frozen=True)
class PrepackedBF16Weight:
    """Frozen BF16 weight [N, K] losslessly micro-scaled into FP16 + power-of-two exponent tables."""

    n_out: int
    k_in: int
    mode: PrepackMode
    w_nt_fp16: torch.Tensor
    s_w_nt: torch.Tensor
    w_nn_fp16: torch.Tensor
    s_w_nn: torch.Tensor


def load_extension(build_dir: Path | None = None, verbose: bool = False):
    """Compile or load the SM 7.5 micro-scaled BF16 Tensor Core CUDA extension."""
    global _EXT
    if _EXT is not None:
        return _EXT
    cuda_home = _default_cuda_home()
    if cuda_home:
        os.environ.setdefault("CUDA_HOME", cuda_home)
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "7.5")
    target_build = build_dir or (_ROOT / "build-ext")
    target_build.mkdir(parents=True, exist_ok=True)
    _EXT = load(
        name="carbons_sm75_bf16_tc_ext",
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
    return _EXT


def turing_bf16_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    transpose_b: bool = False,
    mode: Mode = "prescaled_vec32",
    out_dtype: OutDtype = "bf16",
) -> torch.Tensor:
    """Compute C = A @ B (or A @ B.T when transpose_b=True) using SM 7.5 micro-scaled FP16 Tensor Cores."""
    ext = load_extension()
    return ext.turing_bf16_gemm(a, b, transpose_b, mode, out_dtype)


def prepack_bf16_weight(weight_nk: torch.Tensor, mode: PrepackMode = "prescaled_vec32") -> PrepackedBF16Weight:
    """Pre-scale a frozen BF16 Linear weight [N, K] once for zero-overhead inference and LoRA forward/dX."""
    ext = load_extension()
    w_contig = weight_nk if weight_nk.is_contiguous() else weight_nk.contiguous()
    w_nt_fp16, s_w_nt, w_nn_fp16, s_w_nn = ext.prepack_bf16_weight(w_contig, mode)
    return PrepackedBF16Weight(
        n_out=w_contig.shape[0],
        k_in=w_contig.shape[1],
        mode=mode,
        w_nt_fp16=w_nt_fp16,
        s_w_nt=s_w_nt,
        w_nn_fp16=w_nn_fp16,
        s_w_nn=s_w_nn,
    )


def turing_bf16_gemm_prepacked_b(
    a: torch.Tensor,
    packed: PrepackedBF16Weight,
    forward_nt: bool = True,
    out_dtype: OutDtype = "bf16",
) -> torch.Tensor:
    """Run A @ W.T (forward_nt=True) or dY @ W (forward_nt=False) against a prepacked frozen BF16 weight."""
    ext = load_extension()
    if forward_nt:
        return ext.turing_bf16_gemm_prepacked_b(
            a, packed.w_nt_fp16, packed.s_w_nt, packed.n_out, True, packed.mode, out_dtype
        )
    return ext.turing_bf16_gemm_prepacked_b(
        a, packed.w_nn_fp16, packed.s_w_nn, packed.k_in, False, packed.mode, out_dtype
    )


class TuringBF16FrozenLinearFunction(torch.autograd.Function):
    """Autograd Function for frozen BF16 base weights (LoRA) using prepacked lossless FP16 + 2^E micro-scales."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, packed: PrepackedBF16Weight) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1]).contiguous()
        ctx.packed = packed
        ctx.orig_shape = orig_shape
        out_2d = turing_bf16_gemm_prepacked_b(x_2d, packed, True, "bf16")
        return out_2d.reshape(*orig_shape[:-1], packed.n_out)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        packed: PrepackedBF16Weight = ctx.packed
        dy_2d = grad_output.reshape(-1, packed.n_out).contiguous()
        dx_2d = turing_bf16_gemm_prepacked_b(dy_2d, packed, False, "bf16")
        return dx_2d.reshape(*ctx.orig_shape), None


class TuringBF16LinearFunction(torch.autograd.Function):
    """Autograd Function executing dynamic BF16 Linear forward and backward on SM 7.5 Tensor Cores."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None, mode: str) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1]).contiguous()
        w_contig = weight if weight.is_contiguous() else weight.contiguous()
        ctx.save_for_backward(x_2d, w_contig)
        ctx.has_bias = bias is not None
        ctx.mode = mode
        out_2d = turing_bf16_gemm(x_2d, w_contig, True, mode, "bf16")
        if bias is not None:
            out_2d = out_2d + bias
        return out_2d.reshape(*orig_shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x_2d, w_contig = ctx.saved_tensors
        dy_2d = grad_output.reshape(-1, w_contig.shape[0]).contiguous()
        grad_x_2d = turing_bf16_gemm(dy_2d, w_contig, False, ctx.mode, "bf16")
        grad_x = grad_x_2d.reshape(*grad_output.shape[:-1], x_2d.shape[1])
        grad_w = None
        if ctx.needs_input_grad[1]:
            grad_w = turing_bf16_gemm(dy_2d.t().contiguous(), x_2d, False, ctx.mode, "bf16")
        grad_b = dy_2d.sum(dim=0) if (ctx.has_bias and ctx.needs_input_grad[2]) else None
        return grad_x, grad_w, grad_b, None
