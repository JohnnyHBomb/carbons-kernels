"""Python API and drop-in modules for SM 7.5 direct per-row INT8 weight GEMM (`W8A8` `IMMA.8816` & `W8A16` `HMMA.1688`)."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Literal

import torch
import torch.nn as nn
from torch.utils.cpp_extension import load

Mode = Literal[
    "auto",
    "w8a8_imma",
    "w8a8_imma_fused",
    "w8a8_imma_cublas",
    "w8a16_hmma",
]
PrequantMode = Literal[
    "auto",
    "w8a8_imma",
    "w8a8_imma_fused",
    "w8a8_imma_cublas",
]
OutDtypeArg = Literal["bf16", "fp16", "fp32"] | torch.dtype | None

_EXT = None
_ROOT = Path(__file__).resolve().parent
_CSRC = _ROOT / "csrc" / "sm75_int8_tc.cu"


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
    """Compile or load the SM 7.5 direct per-row INT8 Tensor Core CUDA extension."""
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
        name="carbons_sm75_int8_tc_ext",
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


def _normalize_out_dtype(out_dtype: OutDtypeArg, fallback_dtype: torch.dtype = torch.bfloat16) -> str:
    target = fallback_dtype if out_dtype is None else out_dtype
    if target in ("bf16", torch.bfloat16):
        return "bf16"
    if target in ("fp16", torch.float16):
        return "fp16"
    if target in ("fp32", torch.float32):
        return "fp32"
    raise ValueError(
        f"Unsupported out_dtype={out_dtype!r}; expected 'bf16', 'fp16', 'fp32', "
        "torch.bfloat16, torch.float16, torch.float32, or None"
    )


def _prepare_w_scale(w_scale: torch.Tensor, n_out: int) -> torch.Tensor:
    if w_scale.dim() == 2 and w_scale.shape == (n_out, 1):
        w_s = w_scale.view(n_out)
    elif w_scale.dim() == 1 and w_scale.shape[0] == n_out:
        w_s = w_scale
    else:
        raise ValueError(
            f"Expected w_scale of shape ({n_out},) or ({n_out}, 1), got {tuple(w_scale.shape)}"
        )
    return w_s if w_s.is_contiguous() else w_s.contiguous()


def _prepare_bias(bias: torch.Tensor | None, n_out: int) -> torch.Tensor | None:
    if bias is None:
        return None
    if bias.dim() != 1 or bias.shape[0] != n_out:
        raise ValueError(f"Expected bias of shape ({n_out},), got {tuple(bias.shape)}")
    return bias if bias.is_contiguous() else bias.contiguous()


def _select_w8a8_backend(m: int, n: int, k: int) -> str:
    """Select fastest SM 7.5 W8A8 IMMA.8816 backend for `(M, N, K)` (settled by 80-point ABBA sweep)."""
    # Unaligned K/N, extreme K > 65536, or N > 65536 at M >= 64 (avoids 3x N-tile splits in cuBLAS)
    if (k % 16) != 0 or (n % 16) != 0 or k > 65536 or (n > 65536 and m >= 64):
        return "w8a8_imma_fused"
    # Small/medium matrices (N <= 4096, K <= 4096): custom fused IMMA avoids cuBLAS + epilogue overhead
    if n <= 4096 and k <= 4096:
        if m <= 64 or (n <= 3072 and k <= 3072 and m >= 2048):
            return "w8a8_imma_fused"
        return "w8a8_imma_cublas"
    # Wide-N medium batch sweet spot (M ~ 256, K <= 5376): fused IMMA wins by 1.10x-1.28x
    if 192 <= m <= 384 and n >= 14336 and k <= 5376:
        return "w8a8_imma_fused"
    # Large N*K (> 4096^2, e.g. 5376^2, 14336x5376, 5376x14336, 16384x4096):
    # tiled-M cublasGemmEx(8I->32I) + vectorized epilogue reaches 97-116 TOPS (1.11x-2.00x faster)
    return "w8a8_imma_cublas"


def _select_auto_backend(m: int, n: int, k: int) -> str:
    """Select optimal SM 7.5 INT8 Linear mode ('w8a16_hmma' for M <= 16 decode/AdaLN, 'w8a8_imma' above)."""
    if m <= 16:
        return "w8a16_hmma"
    return _select_w8a8_backend(m, n, k)


def unpack_int8_to_fp16(x_int8: torch.Tensor) -> torch.Tensor:
    """Unpack signed `torch.int8` tensor to exact `torch.float16` via SM 7.5 SWAR `PRMT + HADD2`."""
    ext = load_extension()
    x_c = x_int8 if x_int8.is_contiguous() else x_int8.contiguous()
    return ext.unpack_int8_to_fp16_ext(x_c)


def quantize_to_int8_rowscale(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass dynamic per-row `BF16/FP16 -> INT8` quantization returning `(x_int8 [..., K], s_x [...])`."""
    if x.dim() < 1:
        raise ValueError(f"Expected x.dim() >= 1, got {x.dim()}D")
    orig_shape = x.shape
    k_dim = orig_shape[-1]
    x_2d = x.reshape(-1, k_dim)
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    ext = load_extension()
    x_int8_2d, s_x_1d = ext.quantize_to_int8_rowscale_ext(x_2d)
    if len(orig_shape) == 1:
        return x_int8_2d.view(k_dim), s_x_1d.view(())
    return x_int8_2d.view(*orig_shape), s_x_1d.view(*orig_shape[:-1])


def quantize_bf16_to_int8_rowscale(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Alias for `quantize_to_int8_rowscale` supporting shared `x_int8` across Q/K/V and Gate/Up projections."""
    return quantize_to_int8_rowscale(x)


def quantize_weight_int8_per_row(
    weight_nk: torch.Tensor,
    *,
    scale_dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D weight `[N, K]` symmetrically per output row into `(w_int8 [N, K], w_scale [N])`."""
    if weight_nk.dim() != 2:
        raise ValueError(f"Expected 2D [N, K] weight, got {tuple(weight_nk.shape)}")
    if weight_nk.is_cuda and weight_nk.dtype in (torch.bfloat16, torch.float16):
        w_q, w_s = quantize_to_int8_rowscale(weight_nk)
        return w_q, w_s.to(dtype=scale_dtype)
    w_f = weight_nk.float()
    amax = w_f.abs().amax(dim=1)
    scale = amax / 127.0
    inv_scale = torch.where(amax > 0, 127.0 / amax.clamp_min(1e-30), torch.zeros_like(amax))
    w_q = torch.clamp(torch.round(w_f * inv_scale.unsqueeze(1)), -127, 127).to(torch.int8).contiguous()
    return w_q, scale.to(dtype=scale_dtype).contiguous()


def turing_int8_rowwise_linear_prequant_x(
    x_int8: torch.Tensor,
    s_x: torch.Tensor,
    w_int8: torch.Tensor,
    w_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    mode: PrequantMode = "w8a8_imma",
    out_dtype: OutDtypeArg = "bf16",
    cublas_m_tile: int = 4608,
) -> torch.Tensor:
    """Execute per-row INT8 Linear directly from pre-quantized `(x_int8 [..., K], s_x [...])`."""
    if x_int8.dim() < 1:
        raise ValueError(f"Expected x_int8.dim() >= 1, got {x_int8.dim()}D")
    if w_int8.dim() != 2:
        raise ValueError(f"Expected 2D w_int8 [N, K], got {tuple(w_int8.shape)}")

    orig_shape = x_int8.shape
    k_dim = orig_shape[-1]
    n_out, w_k = w_int8.shape
    if k_dim != w_k:
        raise ValueError(f"Inner K mismatch: x_int8 K={k_dim} vs w_int8 K={w_k}")

    x_2d = x_int8.reshape(-1, k_dim)
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    m_rows = x_2d.shape[0]

    s_1d = s_x.reshape(-1)
    if s_1d.numel() != m_rows:
        raise ValueError(f"Expected s_x with {m_rows} elements, got {s_1d.numel()}")
    if s_1d.dtype != torch.float32:
        s_1d = s_1d.float()
    if not s_1d.is_contiguous():
        s_1d = s_1d.contiguous()

    w_c = w_int8 if w_int8.is_contiguous() else w_int8.contiguous()
    ws_c = _prepare_w_scale(w_scale, n_out)
    b_c = _prepare_bias(bias, n_out)
    out_dt = _normalize_out_dtype(out_dtype, torch.bfloat16)

    if mode in ("auto", "w8a8_imma"):
        backend = _select_w8a8_backend(m_rows, n_out, k_dim)
    elif mode in ("w8a8_imma_fused", "w8a8_imma_cublas"):
        backend = mode
    else:
        raise ValueError(
            f"Unsupported prequant mode={mode!r}; expected 'auto', 'w8a8_imma', "
            "'w8a8_imma_fused', or 'w8a8_imma_cublas'"
        )

    ext = load_extension()
    out_2d = ext.turing_int8_rowwise_linear_prequant_x_ext(
        x_2d, s_1d, w_c, ws_c, b_c, backend, out_dt, int(cublas_m_tile)
    )
    if len(orig_shape) == 1:
        return out_2d.view(n_out)
    return out_2d.view(*orig_shape[:-1], n_out)


def turing_int8_rowwise_linear(
    x: torch.Tensor,
    w_int8: torch.Tensor,
    w_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    mode: Mode = "auto",
    out_dtype: OutDtypeArg = "bf16",
    *,
    cublas_m_tile: int = 4608,
) -> torch.Tensor:
    """Compute `(x @ w_int8.T) * w_scale + bias` directly on SM 7.5 Tensor Cores without weight dequant buffers.

    Args:
        x: Activation tensor `[..., K]` in `torch.bfloat16` or `torch.float16`.
        w_int8: Contiguous `torch.int8` weight `[N, K]` (e.g. `torchao` per-row INT8 `qdata` directly).
        w_scale: Per-output-channel scale `[N]` or `[N, 1]` in `fp32`, `bf16`, or `fp16`.
        bias: Optional bias `[N]` in `fp32`, `bf16`, or `fp16`.
        mode: `'auto'`, `'w8a8_imma'` (2x-rate `IMMA.8816.S8.S8`), `'w8a16_hmma'` (lossless-activation
              register-unpack `HMMA.1688.F32`), or explicit `'w8a8_imma_fused'` / `'w8a8_imma_cublas'`.
        out_dtype: Output dtype (`'bf16'`, `'fp16'`, `'fp32'`, `torch.dtype`, or `None` -> `x.dtype`).
    """
    if x.dim() < 1:
        raise ValueError(f"Expected x.dim() >= 1, got {x.dim()}D")
    if w_int8.dim() != 2:
        raise ValueError(f"Expected 2D w_int8 [N, K], got {tuple(w_int8.shape)}")

    orig_shape = x.shape
    k_dim = orig_shape[-1]
    n_out, w_k = w_int8.shape
    if k_dim != w_k:
        raise ValueError(f"Inner K mismatch: x K={k_dim} vs w_int8 K={w_k}")

    x_2d = x.reshape(-1, k_dim)
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    m_rows = x_2d.shape[0]

    w_c = w_int8 if w_int8.is_contiguous() else w_int8.contiguous()
    ws_c = _prepare_w_scale(w_scale, n_out)
    b_c = _prepare_bias(bias, n_out)
    out_dt = _normalize_out_dtype(out_dtype, x.dtype)

    if mode == "auto":
        backend = _select_auto_backend(m_rows, n_out, k_dim)
    elif mode == "w8a8_imma":
        backend = _select_w8a8_backend(m_rows, n_out, k_dim)
    elif mode in ("w8a16_hmma", "w8a8_imma_fused", "w8a8_imma_cublas"):
        backend = mode
    else:
        raise ValueError(
            f"Unsupported mode={mode!r}; expected 'auto', 'w8a8_imma', 'w8a16_hmma', "
            "'w8a8_imma_fused', or 'w8a8_imma_cublas'"
        )

    ext = load_extension()
    out_2d = ext.turing_int8_rowwise_linear_ext(
        x_2d, w_c, ws_c, b_c, backend, out_dt, int(cublas_m_tile)
    )
    if len(orig_shape) == 1:
        return out_2d.view(n_out)
    return out_2d.view(*orig_shape[:-1], n_out)


class TuringInt8RowwiseLinear(nn.Module):
    """Drop-in `2x`-compressed per-row INT8 Linear module for SM 7.5 (`torchao` weight-compatible)."""

    def __init__(
        self,
        w_int8: torch.Tensor,
        w_scale: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        mode: Mode = "auto",
        out_dtype: OutDtypeArg = None,
    ) -> None:
        super().__init__()
        if w_int8.dim() != 2 or w_int8.dtype != torch.int8:
            raise ValueError(f"Expected torch.int8 [N, K] w_int8, got {w_int8.dtype} {tuple(w_int8.shape)}")
        n_out, k_in = w_int8.shape
        ws = _prepare_w_scale(w_scale, n_out)
        b = _prepare_bias(bias, n_out)

        self.in_features = int(k_in)
        self.out_features = int(n_out)
        self.mode: Mode = mode
        self.out_dtype: OutDtypeArg = out_dtype

        self.register_buffer("w_int8", w_int8 if w_int8.is_contiguous() else w_int8.contiguous())
        self.register_buffer("w_scale", ws)
        if b is not None:
            self.register_buffer("bias", b)
        else:
            self.register_buffer("bias", None)

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        mode: Mode = "auto",
        scale_dtype: torch.dtype = torch.float32,
        out_dtype: OutDtypeArg = None,
    ) -> "TuringInt8RowwiseLinear":
        """Quantize an `nn.Linear` per output row into a `TuringInt8RowwiseLinear`."""
        w_q, w_s = quantize_weight_int8_per_row(linear.weight.detach(), scale_dtype=scale_dtype)
        b = linear.bias.detach().clone() if linear.bias is not None else None
        return cls(w_q, w_s, bias=b, mode=mode, out_dtype=out_dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        target_out = x.dtype if self.out_dtype is None else self.out_dtype
        return turing_int8_rowwise_linear(
            x, self.w_int8, self.w_scale, bias=self.bias, mode=self.mode, out_dtype=target_out
        )

    def forward_prequant_x(self, x_int8: torch.Tensor, s_x: torch.Tensor) -> torch.Tensor:
        target_out = "bf16" if self.out_dtype is None else self.out_dtype
        pq_mode: PrequantMode = "w8a8_imma" if self.mode in ("auto", "w8a16_hmma") else self.mode
        return turing_int8_rowwise_linear_prequant_x(
            x_int8, s_x, self.w_int8, self.w_scale, bias=self.bias, mode=pq_mode, out_dtype=target_out
        )

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"mode={self.mode!r}, bias={self.bias is not None}"
        )
