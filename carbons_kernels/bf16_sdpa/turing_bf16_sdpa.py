"""Python API & PyTorch autograd Functions for SM 7.5 micro-scaled BF16 SDPA and fused primitives."""

from __future__ import annotations

import math
import os
import shutil
from pathlib import Path
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.cpp_extension import load

SDPAMode = Literal["flash", "cutlass_microscaled"]
BwdMode = Literal["flash", "cutlass_microscaled"]

_EXT = None
_ROOT = Path(__file__).resolve().parent
_CSRC = _ROOT / "csrc" / "sm75_bf16_sdpa.cu"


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
    """Compile or load the SM 7.5 micro-scaled BF16 SDPA & fused primitives CUDA extension."""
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
        name="carbons_sm75_bf16_sdpa_ext",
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


class TuringBF16FlashSDPAFunction(torch.autograd.Function):
    """Autograd Function for SM 7.5 per-token 2^E micro-scaled BF16 FlashAttention-2."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        is_causal: bool,
        softmax_scale: float,
    ) -> torch.Tensor:
        ext = load_extension()
        q_in = _ensure_last_dim_contiguous(q)
        k_in = _ensure_last_dim_contiguous(k)
        v_in = _ensure_last_dim_contiguous(v)
        needs_bwd = q.requires_grad or k.requires_grad or v.requires_grad
        out, lse = ext.sm75_bf16_flash_fwd(q_in, k_in, v_in, is_causal, softmax_scale, needs_bwd)
        if needs_bwd:
            ctx.save_for_backward(q_in, k_in, v_in, out, lse)
            ctx.is_causal = is_causal
            ctx.softmax_scale = softmax_scale
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        ext = load_extension()
        q_in, k_in, v_in, out, lse = ctx.saved_tensors
        do_in = _ensure_last_dim_contiguous(grad_output)
        dq, dk, dv = ext.sm75_bf16_flash_bwd(
            do_in, q_in, k_in, v_in, out, lse, ctx.is_causal, ctx.softmax_scale
        )
        return (
            dq if ctx.needs_input_grad[0] else None,
            dk if ctx.needs_input_grad[1] else None,
            dv if ctx.needs_input_grad[2] else None,
            None,
            None,
        )


class _CutlassMicroscaledSDPAFunction(torch.autograd.Function):
    """2^E micro-scaled FP16 wrapper around PyTorch's SM 7.5 CUTLASS mem_efficient SDPA."""

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        is_causal: bool,
        softmax_scale: float,
    ) -> torch.Tensor:
        ext = load_extension()
        q_c = q if q.is_contiguous() else q.contiguous()
        k_c = k if k.is_contiguous() else k.contiguous()
        v_c = v if v.is_contiguous() else v.contiguous()

        q_fp16, s_q = ext.pack_bf16_tensor_pow2(q_c)
        k_fp16, s_k = ext.pack_bf16_tensor_pow2(k_c)
        v_fp16, s_v_heads = ext.pack_v_per_head_pow2(v_c)

        h_q = q_c.shape[1]
        h_kv = k_c.shape[1]
        gqa_ratio = h_q // h_kv
        if gqa_ratio > 1:
            k_run = k_fp16.repeat_interleave(gqa_ratio, dim=1)
            v_run = v_fp16.repeat_interleave(gqa_ratio, dim=1)
        else:
            k_run = k_fp16
            v_run = v_fp16

        eff_scale = float(softmax_scale * float((s_q * s_k).item()))
        needs_bwd = q.requires_grad or k.requires_grad or v.requires_grad

        if needs_bwd:
            with torch.enable_grad():
                q_req = q_fp16.detach().requires_grad_(True)
                k_req = k_run.detach().requires_grad_(True)
                v_req = v_run.detach().requires_grad_(True)
                with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                    out_fp16 = F.scaled_dot_product_attention(
                        q_req, k_req, v_req, is_causal=is_causal, scale=eff_scale
                    )
            ctx.q_req = q_req
            ctx.k_req = k_req
            ctx.v_req = v_req
            ctx.out_fp16 = out_fp16
            ctx.save_for_backward(s_q, s_k, s_v_heads)
            ctx.gqa_ratio = gqa_ratio
            ctx.h_kv = h_kv
        else:
            with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                out_fp16 = F.scaled_dot_product_attention(
                    q_fp16, k_run, v_run, is_causal=is_causal, scale=eff_scale
                )

        out_c = out_fp16 if out_fp16.is_contiguous() else out_fp16.contiguous()
        return ext.unpack_fp16_per_head_pow2(out_c, s_v_heads, h_kv)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        ext = load_extension()
        s_q, s_k, s_v_heads = ctx.saved_tensors
        gqa_ratio: int = ctx.gqa_ratio
        h_kv: int = ctx.h_kv

        # Scale grad_output by s_v_heads (chain rule through out = out_fp16 * s_v) then pack to FP16
        do_c = grad_output if grad_output.is_contiguous() else grad_output.contiguous()
        b_sz, h_q, s_len, d_dim = do_c.shape
        sv_view = s_v_heads.view(b_sz, h_kv, 1, 1)
        if gqa_ratio > 1:
            sv_view = sv_view.repeat_interleave(gqa_ratio, dim=1)
        do_scaled_bf16 = (do_c.float() * sv_view).to(torch.bfloat16).contiguous()
        do_fp16, s_do = ext.pack_bf16_tensor_pow2(do_scaled_bf16)

        dq_fp16, dk_run_fp16, dv_run_fp16 = torch.autograd.grad(
            outputs=ctx.out_fp16,
            inputs=(ctx.q_req, ctx.k_req, ctx.v_req),
            grad_outputs=do_fp16,
            retain_graph=False,
        )

        s_do_val = float(s_do.item())
        inv_sq = 1.0 / float(s_q.item())
        inv_sk = 1.0 / float(s_k.item())

        dq = ext.unpack_fp16_scalar_pow2(dq_fp16.contiguous(), s_do, inv_sq) if ctx.needs_input_grad[0] else None

        dk = None
        if ctx.needs_input_grad[1]:
            if gqa_ratio > 1:
                dk_fp32 = dk_run_fp16.float().view(b_sz, h_kv, gqa_ratio, s_len, d_dim).sum(dim=2)
                dk = (dk_fp32 * (s_do_val * inv_sk)).to(torch.bfloat16)
            else:
                dk = ext.unpack_fp16_scalar_pow2(dk_run_fp16.contiguous(), s_do, inv_sk)

        dv = None
        if ctx.needs_input_grad[2]:
            inv_sv = (1.0 / s_v_heads).view(b_sz, h_kv, 1, 1)
            if gqa_ratio > 1:
                dv_fp32 = dv_run_fp16.float().view(b_sz, h_kv, gqa_ratio, ctx.v_req.shape[2], d_dim).sum(dim=2)
            else:
                dv_fp32 = dv_run_fp16.float()
            dv = (dv_fp32 * (s_do_val * inv_sv)).to(torch.bfloat16)

        return dq, dk, dv, None, None


def turing_bf16_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    is_causal: bool = False,
    scale: float | None = None,
    mode: SDPAMode = "flash",
) -> torch.Tensor:
    """SM 7.5 micro-scaled BF16 Scaled Dot-Product Attention (causal + GQA + autograd).

    Args:
        q: Query tensor [B, H_q, S_q, D] in torch.bfloat16 (D in {64, 128}).
        k: Key tensor [B, H_kv, S_kv, D] in torch.bfloat16.
        v: Value tensor [B, H_kv, S_kv, D] in torch.bfloat16.
        is_causal: Apply upper-left causal attention mask.
        scale: Softmax scale (defaults to 1 / sqrt(D)).
        mode: "flash" (custom SM 7.5 HMMA.1688.F32 + LDSM per-token 2^E kernel, zero extra VRAM)
              or "cutlass_microscaled" (2^E FP16 wrapper over PyTorch CUTLASS mem_efficient SDPA).
    """
    softmax_scale = float(scale) if scale is not None else (1.0 / math.sqrt(q.shape[-1]))
    if mode == "flash":
        return TuringBF16FlashSDPAFunction.apply(q, k, v, is_causal, softmax_scale)
    if mode == "cutlass_microscaled":
        return _CutlassMicroscaledSDPAFunction.apply(q, k, v, is_causal, softmax_scale)
    raise ValueError(f"Unsupported mode {mode!r}; expected 'flash' or 'cutlass_microscaled'")


def cutlass_microscaled_bf16_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    is_causal: bool = False,
    scale: float | None = None,
) -> torch.Tensor:
    """Per-head/tensor 2^E micro-scaled FP16 CUTLASS mem_efficient SDPA baseline on SM 7.5."""
    return turing_bf16_sdpa(q, k, v, is_causal=is_causal, scale=scale, mode="cutlass_microscaled")


class TuringBF16RMSNormFunction(torch.autograd.Function):
    """Autograd Function for SM 7.5 vectorized BF16 RMSNorm (FP32 variance accumulation)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        ext = load_extension()
        x_c = x if x.is_contiguous() else x.contiguous()
        w_c = weight if weight.is_contiguous() else weight.contiguous()
        needs_bwd = x.requires_grad or weight.requires_grad
        y, rstd = ext.turing_bf16_rmsnorm_fwd(x_c, w_c, eps, needs_bwd)
        if needs_bwd:
            ctx.save_for_backward(x_c, w_c, rstd)
        return y

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        ext = load_extension()
        x_c, w_c, rstd = ctx.saved_tensors
        dy_c = grad_output if grad_output.is_contiguous() else grad_output.contiguous()
        dx, dw = ext.turing_bf16_rmsnorm_bwd(dy_c, x_c, w_c, rstd)
        return (
            dx if ctx.needs_input_grad[0] else None,
            dw if ctx.needs_input_grad[1] else None,
            None,
        )


def turing_bf16_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Compute fused BF16 RMSNorm with FP32 variance accumulation on SM 7.5."""
    return TuringBF16RMSNormFunction.apply(x, weight, float(eps))


class TuringBF16RMSNorm(nn.Module):
    """Drop-in BF16 RMSNorm module backed by the SM 7.5 vectorized CUDA kernel."""

    def __init__(self, hidden_size: int, eps: float = 1e-6, device=None, dtype=torch.bfloat16) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size, device=device, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return turing_bf16_rmsnorm(x, self.weight, self.eps)


class TuringBF16SwiGLUFunction(torch.autograd.Function):
    """Autograd Function for SM 7.5 vectorized BF16 SwiGLU (`silu(gate) * up`)."""

    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        ext = load_extension()
        g_c = gate if gate.is_contiguous() else gate.contiguous()
        u_c = up if up.is_contiguous() else up.contiguous()
        if gate.requires_grad or up.requires_grad:
            ctx.save_for_backward(g_c, u_c)
        return ext.turing_bf16_swiglu_fwd(g_c, u_c)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        ext = load_extension()
        g_c, u_c = ctx.saved_tensors
        dy_c = grad_output if grad_output.is_contiguous() else grad_output.contiguous()
        dgate, dup = ext.turing_bf16_swiglu_bwd(dy_c, g_c, u_c)
        return (
            dgate if ctx.needs_input_grad[0] else None,
            dup if ctx.needs_input_grad[1] else None,
        )


def turing_bf16_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Compute fused BF16 SwiGLU (`silu(gate) * up`) with FP32 intermediate math on SM 7.5."""
    return TuringBF16SwiGLUFunction.apply(gate, up)


class TuringBF16RoPEFunction(torch.autograd.Function):
    """Autograd Function for SM 7.5 vectorized BF16 half-rotated RoPE."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        ext = load_extension()
        x_in = _ensure_last_dim_contiguous(x)
        c_c = cos if cos.is_contiguous() else cos.contiguous()
        s_c = sin if sin.is_contiguous() else sin.contiguous()
        if x.requires_grad:
            ctx.save_for_backward(c_c, s_c)
        return ext.turing_bf16_rope_run(x_in, c_c, s_c, False)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        ext = load_extension()
        c_c, s_c = ctx.saved_tensors
        dy_in = _ensure_last_dim_contiguous(grad_output)
        dx = ext.turing_bf16_rope_run(dy_in, c_c, s_c, True)
        return dx, None, None


def turing_bf16_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply fused BF16 half-rotated RoPE on [B, H, S, D] tensors."""
    return TuringBF16RoPEFunction.apply(x, cos, sin)
