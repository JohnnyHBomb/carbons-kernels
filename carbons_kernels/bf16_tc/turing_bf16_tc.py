"""Python wrapper, PyTorch autograd Functions, and LoRA modules for SM 7.5 micro-scaled BF16 Tensor Core kernels."""

from __future__ import annotations

import math
import os
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
import torch.nn as nn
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
    w_nn_fp16: torch.Tensor | None = None
    s_w_nn: torch.Tensor | None = None

    @property
    def include_bwd(self) -> bool:
        return self.w_nn_fp16 is not None and self.s_w_nn is not None


def load_extension(build_dir: Path | None = None, verbose: bool = False):
    """Compile or load the SM 7.5 micro-scaled BF16 Tensor Core CUDA extension."""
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
    if build_dir is None:
        _EXT = ext
    return ext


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


def prepack_bf16_weight(
    weight_nk: torch.Tensor,
    mode: PrepackMode = "prescaled_vec32",
    include_bwd: bool = True,
) -> PrepackedBF16Weight:
    """Pre-scale a frozen BF16 Linear weight [N, K] once for inference (`include_bwd=False`) or LoRA (`include_bwd=True`)."""
    ext = load_extension()
    w_contig = weight_nk if weight_nk.is_contiguous() else weight_nk.contiguous()
    w_nt_fp16, s_w_nt, w_nn_fp16, s_w_nn = ext.prepack_bf16_weight(w_contig, mode, bool(include_bwd))
    return PrepackedBF16Weight(
        n_out=w_contig.shape[0],
        k_in=w_contig.shape[1],
        mode=mode,
        w_nt_fp16=w_nt_fp16,
        s_w_nt=s_w_nt,
        w_nn_fp16=w_nn_fp16,
        s_w_nn=s_w_nn,
    )


def _require_bwd_weights(packed: PrepackedBF16Weight, caller: str) -> None:
    if packed.w_nn_fp16 is None or packed.s_w_nn is None:
        raise ValueError(
            f"{caller} requires backward weight buffers (`w_nn_fp16`, `s_w_nn`), "
            "but `packed` was created with `include_bwd=False`; re-pack with `prepack_bf16_weight(..., include_bwd=True)`."
        )


def turing_bf16_gemm_prepacked_b(
    a: torch.Tensor,
    packed: PrepackedBF16Weight,
    forward_nt: bool = True,
    out_dtype: OutDtype = "bf16",
    *,
    bias: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run A @ W.T (forward_nt=True) or dY @ W (forward_nt=False) against a prepacked frozen BF16 weight."""
    if bias is not None or residual is not None:
        if packed.mode != "rowcol_cublas":
            raise ValueError("bias/residual epilogue requires PrepackedBF16Weight(mode='rowcol_cublas')")
        a_c = a if a.is_contiguous() else a.contiguous()
        a_fp16, s_a = pack_bf16_rowscale(a_c)
        return turing_bf16_linear_prepacked_x(
            a_fp16,
            s_a,
            packed,
            bias=bias,
            residual=residual,
            forward_nt=forward_nt,
            out_dtype=out_dtype,
        )
    ext = load_extension()
    if forward_nt:
        return ext.turing_bf16_gemm_prepacked_b(
            a, packed.w_nt_fp16, packed.s_w_nt, packed.n_out, True, packed.mode, out_dtype
        )
    _require_bwd_weights(packed, "turing_bf16_gemm_prepacked_b(..., forward_nt=False)")
    return ext.turing_bf16_gemm_prepacked_b(
        a, packed.w_nn_fp16, packed.s_w_nn, packed.k_in, False, packed.mode, out_dtype
    )


def pack_bf16_rowscale(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Losslessly pack a BF16 tensor [..., K] into 2^E per-row-shifted `(x_fp16 [..., K], s_x [...])`."""
    ext = load_extension()
    x_c = x if x.is_contiguous() else x.contiguous()
    return ext.pack_bf16_rowscale_ext(x_c)


def fused_rmsnorm_pack_bf16(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass BF16 RMSNorm + exact 2^E per-row FP16 packing returning `(x_fp16, s_x)`."""
    ext = load_extension()
    x_c = x if x.is_contiguous() else x.contiguous()
    w_c = weight if weight.is_contiguous() else weight.contiguous()
    return ext.fused_rmsnorm_pack_bf16_ext(x_c, w_c, float(eps))


def fused_residual_rmsnorm_pack_bf16(
    x: torch.Tensor,
    residual_delta: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-pass `res = x + residual_delta` + BF16 RMSNorm + 2^E row-shift returning `(residual_out, x_fp16, s_x)`."""
    ext = load_extension()
    x_c = x if x.is_contiguous() else x.contiguous()
    d_c = residual_delta if residual_delta.is_contiguous() else residual_delta.contiguous()
    w_c = weight if weight.is_contiguous() else weight.contiguous()
    return ext.fused_residual_rmsnorm_pack_bf16_ext(x_c, d_c, w_c, float(eps))


def fused_swiglu_pack_bf16(
    gate: torch.Tensor,
    up: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass BF16 SwiGLU (`silu(gate) * up`) + exact 2^E per-row FP16 packing returning `(act_fp16, s_act)`."""
    ext = load_extension()
    g_c = gate if gate.is_contiguous() else gate.contiguous()
    u_c = up if up.is_contiguous() else up.contiguous()
    return ext.fused_swiglu_pack_bf16_ext(g_c, u_c)


def fused_transpose_bhsd_pack_bf16(
    x_bhsd: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass `[B, H, S, D] -> [B, S, H * D]` transpose + 2^E per-row FP16 packing returning `(x_fp16, s_x)`."""
    ext = load_extension()
    x_in = x_bhsd if x_bhsd.stride(-1) == 1 else x_bhsd.contiguous()
    return ext.fused_transpose_bhsd_pack_bf16_ext(x_in)


def turing_bf16_linear_prepacked_x(
    x_fp16: torch.Tensor,
    s_x: torch.Tensor,
    packed: PrepackedBF16Weight,
    *,
    bias: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    forward_nt: bool = True,
    out_dtype: OutDtype = "bf16",
) -> torch.Tensor:
    """Execute Linear GEMM directly from pre-packed `(x_fp16, s_x)` without re-packing activations."""
    if packed.mode != "rowcol_cublas":
        raise ValueError(
            f"turing_bf16_linear_prepacked_x requires PrepackedBF16Weight(mode='rowcol_cublas'), got {packed.mode!r}"
        )
    if x_fp16.dim() < 2:
        raise ValueError(f"Expected x_fp16.dim() >= 2, got {x_fp16.dim()}D")
    orig_shape = x_fp16.shape
    k_dim = orig_shape[-1]
    x_2d = x_fp16.reshape(-1, k_dim)
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    s_1d = s_x.reshape(-1)
    if not s_1d.is_contiguous():
        s_1d = s_1d.contiguous()
    bias_c = (bias if bias.is_contiguous() else bias.contiguous()) if bias is not None else None
    n_target = packed.n_out if forward_nt else packed.k_in
    res_2d = None
    if residual is not None:
        res_2d = residual.reshape(-1, n_target)
        if not res_2d.is_contiguous():
            res_2d = res_2d.contiguous()

    ext = load_extension()
    if forward_nt:
        out_2d = ext.turing_bf16_linear_prepacked_x_ext(
            x_2d, s_1d, packed.w_nt_fp16, packed.s_w_nt, bias_c, res_2d, True, out_dtype
        )
    else:
        _require_bwd_weights(packed, "turing_bf16_linear_prepacked_x(..., forward_nt=False)")
        assert packed.w_nn_fp16 is not None and packed.s_w_nn is not None
        out_2d = ext.turing_bf16_linear_prepacked_x_ext(
            x_2d, s_1d, packed.w_nn_fp16, packed.s_w_nn, bias_c, res_2d, False, out_dtype
        )
    return out_2d.view(*orig_shape[:-1], n_target)


def concat_prepacked_bf16_weights(weights: Sequence[PrepackedBF16Weight]) -> PrepackedBF16Weight:
    """Concatenate row-scaled `PrepackedBF16Weight` projections along `N_out` (e.g. Q+K+V or Gate+Up)."""
    if len(weights) < 1:
        raise ValueError("weights must be non-empty")
    k_in = weights[0].k_in
    for p in weights:
        if p.mode != "rowcol_cublas":
            raise ValueError(f"concat_prepacked_bf16_weights requires mode='rowcol_cublas', got {p.mode!r}")
        if p.k_in != k_in:
            raise ValueError(f"k_in mismatch: {p.k_in} != {k_in}")
    w_nt = torch.cat([p.w_nt_fp16 for p in weights], dim=0).contiguous()
    s_nt = torch.cat([p.s_w_nt for p in weights], dim=0).contiguous()
    return PrepackedBF16Weight(
        n_out=int(w_nt.shape[0]),
        k_in=k_in,
        mode="rowcol_cublas",
        w_nt_fp16=w_nt,
        s_w_nt=s_nt,
        w_nn_fp16=None,
        s_w_nn=None,
    )


def turing_bf16_qkv_prepacked_x(
    x_fp16: torch.Tensor,
    s_x: torch.Tensor,
    packed_qkv: PrepackedBF16Weight,
    qkv_sizes: tuple[int, int, int],
    *,
    bias_qkv: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run fused QKV GEMM + split rescale epilogue from pre-packed `(x_fp16, s_x)`."""
    if packed_qkv.mode != "rowcol_cublas":
        raise ValueError("turing_bf16_qkv_prepacked_x requires PrepackedBF16Weight(mode='rowcol_cublas')")
    if x_fp16.dim() < 2:
        raise ValueError(f"Expected x_fp16.dim() >= 2, got {x_fp16.dim()}D")
    n0, n1, n2 = int(qkv_sizes[0]), int(qkv_sizes[1]), int(qkv_sizes[2])
    orig_shape = x_fp16.shape
    x_2d = x_fp16.reshape(-1, orig_shape[-1])
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    s_1d = s_x.reshape(-1)
    if not s_1d.is_contiguous():
        s_1d = s_1d.contiguous()
    bias_c = (bias_qkv if bias_qkv.is_contiguous() else bias_qkv.contiguous()) if bias_qkv is not None else None
    ext = load_extension()
    q_2d, k_2d, v_2d = ext.turing_bf16_qkv_prepacked_x_ext(
        x_2d, s_1d, packed_qkv.w_nt_fp16, packed_qkv.s_w_nt, bias_c, n0, n1, n2
    )
    prefix = orig_shape[:-1]
    return q_2d.view(*prefix, n0), k_2d.view(*prefix, n1), v_2d.view(*prefix, n2)


def turing_bf16_gate_up_swiglu_pack_prepacked_x(
    x_fp16: torch.Tensor,
    s_x: torch.Tensor,
    packed_gate_up: PrepackedBF16Weight,
    *,
    bias_gate_up: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run fused `[2*mlp, K]` Gate+Up GEMM + single-pass SwiGLU + 2^E row-shift returning `(mlp_fp16, s_mlp)`."""
    if packed_gate_up.mode != "rowcol_cublas":
        raise ValueError("turing_bf16_gate_up_swiglu_pack_prepacked_x requires mode='rowcol_cublas'")
    if x_fp16.dim() < 2:
        raise ValueError(f"Expected x_fp16.dim() >= 2, got {x_fp16.dim()}D")
    orig_shape = x_fp16.shape
    x_2d = x_fp16.reshape(-1, orig_shape[-1])
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    s_1d = s_x.reshape(-1)
    if not s_1d.is_contiguous():
        s_1d = s_1d.contiguous()
    bias_c = (
        (bias_gate_up if bias_gate_up.is_contiguous() else bias_gate_up.contiguous())
        if bias_gate_up is not None
        else None
    )
    ext = load_extension()
    mlp_2d, s_mlp_1d = ext.turing_bf16_gate_up_swiglu_pack_prepacked_x_ext(
        x_2d, s_1d, packed_gate_up.w_nt_fp16, packed_gate_up.s_w_nt, bias_c
    )
    prefix = orig_shape[:-1]
    mlp_dim = packed_gate_up.n_out // 2
    return mlp_2d.view(*prefix, mlp_dim), s_mlp_1d.view(*prefix)


class TuringBF16FrozenLinearFunction(torch.autograd.Function):
    """Autograd Function for frozen BF16 base weights (LoRA) using prepacked lossless FP16 + 2^E micro-scales."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, packed: PrepackedBF16Weight) -> torch.Tensor:
        if ctx.needs_input_grad[0]:
            _require_bwd_weights(packed, "TuringBF16FrozenLinearFunction")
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


class TuringBF16FrozenLoRAFunction(torch.autograd.Function):
    """Shared-scale Tensor Core autograd Function fusing frozen BF16 base projection + low-rank LoRA adapter.

    Reuses the base projection's lossless 2^E-shifted FP16 activation `(x_fp16, s_x)` in forward (and saved
    for `dLoRA_A`) plus `(dy_fp16, s_dy)` in backward across Base `dX`, `dLoRA_B`, and `dLoRA_A` on `cublasGemmEx`.
    """

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        packed: PrepackedBF16Weight,
        lora_a: torch.Tensor,
        lora_b: torch.Tensor,
        scaling: float = 1.0,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if x.shape[-1] != packed.k_in:
            raise ValueError(f"Input K={x.shape[-1]} does not match packed.k_in={packed.k_in}")
        if lora_b.shape[0] != packed.n_out:
            raise ValueError(f"lora_b N={lora_b.shape[0]} does not match packed.n_out={packed.n_out}")
        if ctx.needs_input_grad[0]:
            _require_bwd_weights(packed, "TuringBF16FrozenLoRAFunction")

        ext = load_extension()
        orig_shape = x.shape
        x_2d = x.reshape(-1, packed.k_in).contiguous()
        a_c = lora_a if lora_a.is_contiguous() else lora_a.contiguous()
        b_c = lora_b if lora_b.is_contiguous() else lora_b.contiguous()
        bias_c = (bias if bias.is_contiguous() else bias.contiguous()) if bias is not None else None

        needs_bwd = any(ctx.needs_input_grad)
        out_2d, x_fp16, s_x, u_f32 = ext.turing_bf16_lora_linear_fwd(
            x_2d,
            packed.w_nt_fp16,
            packed.s_w_nt,
            a_c,
            b_c,
            bias_c,
            float(scaling),
            packed.mode,
            needs_bwd,
        )
        if needs_bwd:
            ctx.save_for_backward(x_fp16, s_x, u_f32, a_c, b_c)
            ctx.packed = packed
            ctx.scaling = float(scaling)
            ctx.orig_shape = orig_shape
            ctx.has_bias = bias is not None
            ctx.bias_dtype = bias.dtype if bias is not None else None
        return out_2d.reshape(*orig_shape[:-1], packed.n_out)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        ext = load_extension()
        x_fp16, s_x, u_f32, a_c, b_c = ctx.saved_tensors
        packed: PrepackedBF16Weight = ctx.packed
        dy_2d = grad_output.reshape(-1, packed.n_out).contiguous()

        need_dx = bool(ctx.needs_input_grad[0])
        need_da = bool(ctx.needs_input_grad[2])
        need_db = bool(ctx.needs_input_grad[3])
        need_dbias = bool(ctx.has_bias and ctx.needs_input_grad[5])

        dx_2d, grad_a, grad_b = ext.turing_bf16_lora_linear_bwd(
            dy_2d,
            x_fp16,
            s_x,
            u_f32,
            packed.w_nn_fp16,
            packed.s_w_nn,
            a_c,
            b_c,
            ctx.scaling,
            packed.mode,
            need_dx,
            need_da,
            need_db,
        )
        grad_x = dx_2d.reshape(*ctx.orig_shape) if dx_2d is not None else None
        grad_bias = dy_2d.float().sum(dim=0).to(ctx.bias_dtype) if need_dbias else None
        return grad_x, None, grad_a, grad_b, None, grad_bias


class TuringBF16LoRAAdapterFunction(torch.autograd.Function):
    """Standalone 2^E micro-scaled Tensor Core LoRA adapter (`scaling * (x @ A.T) @ B.T`) for FP8 or custom bases."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        lora_a: torch.Tensor,
        lora_b: torch.Tensor,
        scaling: float = 1.0,
    ) -> torch.Tensor:
        ext = load_extension()
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1]).contiguous()
        a_c = lora_a if lora_a.is_contiguous() else lora_a.contiguous()
        b_c = lora_b if lora_b.is_contiguous() else lora_b.contiguous()
        needs_bwd = any(ctx.needs_input_grad)

        out_2d, x_fp16, s_x, u_f32 = ext.turing_bf16_lora_linear_fwd(
            x_2d,
            None,
            None,
            a_c,
            b_c,
            None,
            float(scaling),
            "rowcol_cublas",
            needs_bwd,
        )
        if needs_bwd:
            ctx.save_for_backward(x_fp16, s_x, u_f32, a_c, b_c)
            ctx.scaling = float(scaling)
            ctx.orig_shape = orig_shape
            ctx.n_out = b_c.shape[0]
        return out_2d.reshape(*orig_shape[:-1], b_c.shape[0])

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        ext = load_extension()
        x_fp16, s_x, u_f32, a_c, b_c = ctx.saved_tensors
        dy_2d = grad_output.reshape(-1, ctx.n_out).contiguous()
        dx_2d, grad_a, grad_b = ext.turing_bf16_lora_linear_bwd(
            dy_2d,
            x_fp16,
            s_x,
            u_f32,
            None,
            None,
            a_c,
            b_c,
            ctx.scaling,
            "rowcol_cublas",
            bool(ctx.needs_input_grad[0]),
            bool(ctx.needs_input_grad[1]),
            bool(ctx.needs_input_grad[2]),
        )
        grad_x = dx_2d.reshape(*ctx.orig_shape) if dx_2d is not None else None
        return grad_x, grad_a, grad_b, None


def turing_bf16_lora_adapter(
    x: torch.Tensor,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    scaling: float = 1.0,
) -> torch.Tensor:
    """Compute `scaling * (x @ lora_a.T) @ lora_b.T` on SM 7.5 Tensor Cores with 2^E outlier safety."""
    return TuringBF16LoRAAdapterFunction.apply(x, lora_a, lora_b, float(scaling))


class TuringBF16LoRALinear(nn.Module):
    """Frozen-base + Tensor Core LoRA Linear module for SM 7.5 (`PrepackedBF16Weight` or `TuringFP8Linear` base)."""

    def __init__(
        self,
        base: PrepackedBF16Weight | nn.Module,
        rank: int = 32,
        alpha: float = 64.0,
        *,
        lora_a: torch.Tensor | None = None,
        lora_b: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
        lora_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        if rank < 1:
            raise ValueError(f"rank must be >= 1, got {rank}")

        if isinstance(base, PrepackedBF16Weight):
            _require_bwd_weights(base, "TuringBF16LoRALinear")
            self.packed: PrepackedBF16Weight | None = base
            self.base_module: nn.Module | None = None
            in_features = base.k_in
            out_features = base.n_out
            dev = base.w_nt_fp16.device
        elif isinstance(base, nn.Module):
            if not hasattr(base, "in_features") or not hasattr(base, "out_features"):
                raise ValueError("base nn.Module must expose in_features and out_features")
            self.packed = None
            self.base_module = base
            in_features = int(base.in_features)
            out_features = int(base.out_features)
            first_buf = next(iter(base.buffers()), None)
            first_param = next(iter(base.parameters()), None)
            ref_t = first_param if first_param is not None else first_buf
            dev = ref_t.device if ref_t is not None else torch.device("cuda")
        else:
            raise TypeError(f"Expected PrepackedBF16Weight or nn.Module for base, got {type(base)}")

        self.in_features = in_features
        self.out_features = out_features
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = float(alpha) / float(rank)

        if lora_a is not None:
            if lora_a.shape != (self.rank, self.in_features):
                raise ValueError(f"lora_a shape {tuple(lora_a.shape)} != ({self.rank}, {self.in_features})")
            self.lora_a = nn.Parameter(lora_a.detach().clone())
        else:
            init_a = torch.randn(self.rank, self.in_features, device=dev, dtype=torch.float32) * (
                1.0 / math.sqrt(self.in_features)
            )
            self.lora_a = nn.Parameter(init_a.to(dtype=lora_dtype))

        if lora_b is not None:
            if lora_b.shape != (self.out_features, self.rank):
                raise ValueError(f"lora_b shape {tuple(lora_b.shape)} != ({self.out_features}, {self.rank})")
            self.lora_b = nn.Parameter(lora_b.detach().clone())
        else:
            self.lora_b = nn.Parameter(torch.zeros(self.out_features, self.rank, device=dev, dtype=lora_dtype))

        if bias is not None:
            self.bias = nn.Parameter(bias.detach().clone())
        else:
            self.register_parameter("bias", None)

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        rank: int = 32,
        alpha: float = 64.0,
        *,
        mode: PrepackMode = "rowcol_cublas",
        lora_dtype: torch.dtype = torch.bfloat16,
    ) -> "TuringBF16LoRALinear":
        """Prepack an existing BF16 `nn.Linear` into a frozen-base shared-scale `TuringBF16LoRALinear`."""
        w_bf16 = linear.weight.detach()
        if w_bf16.dtype != torch.bfloat16:
            w_bf16 = w_bf16.to(torch.bfloat16)
        packed = prepack_bf16_weight(w_bf16, mode=mode, include_bwd=True)
        bias = linear.bias.detach() if linear.bias is not None else None
        return cls(packed, rank=rank, alpha=alpha, bias=bias, lora_dtype=lora_dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.packed is not None:
            return TuringBF16FrozenLoRAFunction.apply(
                x, self.packed, self.lora_a, self.lora_b, self.scaling, self.bias
            )
        assert self.base_module is not None
        y = self.base_module(x) + turing_bf16_lora_adapter(x, self.lora_a, self.lora_b, self.scaling)
        if self.bias is not None:
            y = y + self.bias
        return y

    def extra_repr(self) -> str:
        mode_s = self.packed.mode if self.packed is not None else type(self.base_module).__name__
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"rank={self.rank}, alpha={self.alpha}, base={mode_s!r}, bias={self.bias is not None}"
        )
