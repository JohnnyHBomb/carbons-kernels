"""Python wrapper, reference codecs, and nn.Linear module for SM 7.5 MXFP4 & NVFP4 Tensor Core GEMM."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Literal, NamedTuple

import torch
import torch.nn as nn
from torch.utils.cpp_extension import load

Mode = Literal["hmma", "imma"]
FormatKind = Literal["mxfp4", "nvfp4"]
OutDtypeArg = Literal["fp16", "bf16", "fp32"] | torch.dtype | None

# Exact 16-entry IEEE E2M1 lookup table indexed by 4-bit nibble 0x0..0xF
E2M1_VALUES: tuple[float, ...] = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)

_EXT = None
_ROOT = Path(__file__).resolve().parent
_CSRC = _ROOT / "csrc" / "sm75_mxfp4_tc.cu"


class PackedMXFP4(NamedTuple):
    """OCP MXFP4 packed weight [N, ceil(K/2)] (uint8) + per-32 E8M0 block scales [N, ceil(K/32)] (uint8)."""

    w_fp4: torch.Tensor
    scale_e8m0: torch.Tensor


class PackedNVFP4(NamedTuple):
    """NVFP4 packed weight [N, ceil(K/2)] (uint8) + per-16 E4M3FN scales [N, ceil(K/16)] + FP32 global_scale."""

    w_fp4: torch.Tensor
    scale_e4m3: torch.Tensor
    global_scale: torch.Tensor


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
    """Compile or load the SM 7.5 MXFP4 / NVFP4 Tensor Core CUDA extension."""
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
        name="carbons_sm75_mxfp4_tc_ext",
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


def _normalize_out_dtype(out_dtype: OutDtypeArg, act_dtype: torch.dtype) -> str:
    target = act_dtype if out_dtype is None else out_dtype
    if target in ("fp16", torch.float16):
        return "fp16"
    if target in ("bf16", torch.bfloat16):
        return "bf16"
    if target in ("fp32", torch.float32):
        return "fp32"
    raise ValueError(f"Unsupported out_dtype={out_dtype!r}; expected 'fp16', 'bf16', 'fp32', or torch.dtype")


def _quantize_e2m1_tensor_rne(x: torch.Tensor) -> torch.Tensor:
    """Vectorized IEEE round-to-nearest-even E2M1 nibble quantizer (CPU/CUDA)."""
    ax = x.abs()
    mag = torch.zeros_like(ax, dtype=torch.uint8)
    mag = torch.where(ax > 0.25, torch.tensor(1, dtype=torch.uint8, device=x.device), mag)
    mag = torch.where(ax >= 0.75, torch.tensor(2, dtype=torch.uint8, device=x.device), mag)
    mag = torch.where(ax > 1.25, torch.tensor(3, dtype=torch.uint8, device=x.device), mag)
    mag = torch.where(ax >= 1.75, torch.tensor(4, dtype=torch.uint8, device=x.device), mag)
    mag = torch.where(ax > 2.50, torch.tensor(5, dtype=torch.uint8, device=x.device), mag)
    mag = torch.where(ax >= 3.50, torch.tensor(6, dtype=torch.uint8, device=x.device), mag)
    mag = torch.where(ax > 5.00, torch.tensor(7, dtype=torch.uint8, device=x.device), mag)
    sign = torch.where((x < 0.0) & (mag > 0), torch.tensor(8, dtype=torch.uint8, device=x.device), 0)
    return mag | sign


def _decode_e8m0_to_f32(scale_e8m0: torch.Tensor) -> torch.Tensor:
    """Decode OCP E8M0 uint8 / float8_e8m0fnu tensor into exact IEEE FP32 powers of two."""
    raw = scale_e8m0.view(torch.uint8).to(torch.int32)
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


def _decode_e4m3fn_to_f32(scale_e4m3: torch.Tensor) -> torch.Tensor:
    """Decode FP8 E4M3FN (or raw uint8 view) into exact IEEE FP32."""
    if scale_e4m3.dtype == torch.float8_e4m3fn:
        return scale_e4m3.to(torch.float32)
    return scale_e4m3.view(torch.float8_e4m3fn).to(torch.float32)


def pack_mxfp4(weight: torch.Tensor) -> PackedMXFP4:
    """Quantize and pack a 2D weight tensor [N, K] into OCP MXFP4 (E2M1 + per-32 E8M0 scales)."""
    if weight.ndim != 2:
        raise ValueError(f"pack_mxfp4 expects a 2D [N, K] tensor, got shape {tuple(weight.shape)}")
    if weight.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError(f"pack_mxfp4 expects float16/bfloat16/float32 weight, got {weight.dtype}")
    w_contig = weight if weight.is_contiguous() else weight.contiguous()
    if w_contig.is_cuda:
        w_fp4, s_e8m0 = load_extension().pack_mxfp4_cuda(w_contig)
        return PackedMXFP4(w_fp4=w_fp4, scale_e8m0=s_e8m0)

    n_rows, k_cols = w_contig.shape
    num_blocks = (k_cols + 31) // 32
    k_pad32 = num_blocks * 32
    w_f32 = w_contig.float()
    if k_pad32 > k_cols:
        w_f32 = torch.nn.functional.pad(w_f32, (0, k_pad32 - k_cols), value=0.0)
    blocks = w_f32.view(n_rows, num_blocks, 32)
    amax = blocks.abs().amax(dim=-1)

    _, frexp_exp = torch.frexp(amax)
    unbiased_exp = frexp_exp.to(torch.int32) - 1
    shared_exp = (unbiased_exp - 2).clamp(-127, 127)
    raw_e8m0 = torch.where(amax > 0.0, (shared_exp + 127).to(torch.uint8), torch.tensor(127, dtype=torch.uint8))
    raw_e8m0 = torch.where(torch.isfinite(amax), raw_e8m0, torch.tensor(255, dtype=torch.uint8))

    scale_f32 = _decode_e8m0_to_f32(raw_e8m0)
    inv_scale = torch.where(amax > 0.0, 1.0 / scale_f32, torch.zeros_like(scale_f32))
    nibbles = _quantize_e2m1_tensor_rne(blocks * inv_scale.unsqueeze(-1)).view(n_rows, k_pad32)

    k_packed = (k_cols + 1) // 2
    nib_trim = nibbles[:, : k_packed * 2]
    if k_cols % 2 == 1:
        nib_trim = nib_trim.clone()
        nib_trim[:, -1] = 0
    lo = nib_trim[:, 0::2]
    hi = nib_trim[:, 1::2]
    w_fp4 = (lo | (hi << 4)).contiguous()
    return PackedMXFP4(w_fp4=w_fp4, scale_e8m0=raw_e8m0.contiguous())


def pack_nvfp4(
    weight: torch.Tensor,
    global_scale: float | torch.Tensor | None = None,
) -> PackedNVFP4:
    """Quantize and pack a 2D weight tensor [N, K] into Blackwell NVFP4 (E2M1 + per-16 E4M3FN + global_scale)."""
    if weight.ndim != 2:
        raise ValueError(f"pack_nvfp4 expects a 2D [N, K] tensor, got shape {tuple(weight.shape)}")
    if weight.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError(f"pack_nvfp4 expects float16/bfloat16/float32 weight, got {weight.dtype}")
    w_contig = weight if weight.is_contiguous() else weight.contiguous()
    if w_contig.is_cuda:
        gs_opt = None
        if global_scale is not None:
            gs_opt = (
                global_scale
                if isinstance(global_scale, torch.Tensor)
                else torch.tensor(float(global_scale), device=w_contig.device, dtype=torch.float32)
            )
        w_fp4, s_e4m3, gs_out = load_extension().pack_nvfp4_cuda(w_contig, gs_opt)
        return PackedNVFP4(w_fp4=w_fp4, scale_e4m3=s_e4m3, global_scale=gs_out)

    n_rows, k_cols = w_contig.shape
    w_f32 = w_contig.float()
    if global_scale is None:
        amax_all = w_f32.abs().max()
        gs_t = torch.where(amax_all > 0.0, amax_all / (6.0 * 448.0), torch.tensor(1.0, dtype=torch.float32)).reshape(())
    elif isinstance(global_scale, torch.Tensor):
        gs_t = global_scale.detach().to(device="cpu", dtype=torch.float32).reshape(())
    else:
        gs_t = torch.tensor(float(global_scale), dtype=torch.float32)

    num_blocks = (k_cols + 15) // 16
    k_pad16 = num_blocks * 16
    if k_pad16 > k_cols:
        w_f32 = torch.nn.functional.pad(w_f32, (0, k_pad16 - k_cols), value=0.0)
    blocks = w_f32.view(n_rows, num_blocks, 16)
    amax = blocks.abs().amax(dim=-1)

    gs_val = float(gs_t.item())
    target_sb = torch.where(
        (amax > 0.0) & (gs_val > 0.0),
        (amax / (6.0 * max(gs_val, 1e-45))).clamp(max=448.0),
        torch.zeros_like(amax),
    )
    s_e4m3 = target_sb.to(torch.float8_e4m3fn)
    # Ensure tiny positive blocks do not round down to 0.0 scale
    zero_mask = (amax > 0.0) & (gs_val > 0.0) & (s_e4m3.view(torch.uint8) == 0)
    if zero_mask.any():
        raw_u8 = s_e4m3.view(torch.uint8).clone()
        raw_u8[zero_mask] = 1
        s_e4m3 = raw_u8.view(torch.float8_e4m3fn)

    sb_deq = s_e4m3.to(torch.float32) * gs_t
    inv_total = torch.where(sb_deq > 0.0, 1.0 / sb_deq, torch.zeros_like(sb_deq))
    nibbles = _quantize_e2m1_tensor_rne(blocks * inv_total.unsqueeze(-1)).view(n_rows, k_pad16)

    k_packed = (k_cols + 1) // 2
    nib_trim = nibbles[:, : k_packed * 2]
    if k_cols % 2 == 1:
        nib_trim = nib_trim.clone()
        nib_trim[:, -1] = 0
    w_fp4 = (nib_trim[:, 0::2] | (nib_trim[:, 1::2] << 4)).contiguous()
    return PackedNVFP4(w_fp4=w_fp4, scale_e4m3=s_e4m3.contiguous(), global_scale=gs_t.contiguous())


def _unpack_fp4_nibbles_f32(w_fp4: torch.Tensor, k_dim: int) -> torch.Tensor:
    lut = torch.tensor(E2M1_VALUES, dtype=torch.float32, device=w_fp4.device)
    lo = (w_fp4 & 0x0F).to(torch.long)
    hi = ((w_fp4 >> 4) & 0x0F).to(torch.long)
    unpacked = torch.stack((lut[lo], lut[hi]), dim=-1).reshape(w_fp4.shape[0], -1)
    return unpacked[:, :k_dim]


def dequant_mxfp4_ref(
    w_fp4: torch.Tensor,
    scale_e8m0: torch.Tensor | None = None,
    *,
    k_dim: int | None = None,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Exact IEEE reference dequantizer for OCP MXFP4 (E2M1 + per-32 E8M0 block scales)."""
    if isinstance(w_fp4, PackedMXFP4):
        scale_e8m0 = w_fp4.scale_e8m0
        w_fp4 = w_fp4.w_fp4
    if scale_e8m0 is None:
        raise ValueError("scale_e8m0 must be provided when w_fp4 is not a PackedMXFP4")
    k_actual = (w_fp4.shape[1] * 2) if k_dim is None else k_dim
    vals = _unpack_fp4_nibbles_f32(w_fp4, k_actual)
    num_blocks = (k_actual + 31) // 32
    scales = _decode_e8m0_to_f32(scale_e8m0[:, :num_blocks])
    scales_exp = scales.repeat_interleave(32, dim=1)[:, :k_actual]
    return (vals * scales_exp).to(out_dtype)


def dequant_nvfp4_ref(
    w_fp4: torch.Tensor,
    scale_e4m3: torch.Tensor | None = None,
    global_scale: float | torch.Tensor = 1.0,
    *,
    k_dim: int | None = None,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Exact IEEE reference dequantizer for Blackwell NVFP4 (E2M1 + per-16 E4M3FN + global_scale)."""
    if isinstance(w_fp4, PackedNVFP4):
        scale_e4m3 = w_fp4.scale_e4m3
        global_scale = w_fp4.global_scale
        w_fp4 = w_fp4.w_fp4
    if scale_e4m3 is None:
        raise ValueError("scale_e4m3 must be provided when w_fp4 is not a PackedNVFP4")
    k_actual = (w_fp4.shape[1] * 2) if k_dim is None else k_dim
    vals = _unpack_fp4_nibbles_f32(w_fp4, k_actual)
    num_blocks = (k_actual + 15) // 16
    gs = (
        global_scale.to(device=w_fp4.device, dtype=torch.float32)
        if isinstance(global_scale, torch.Tensor)
        else float(global_scale)
    )
    scales = _decode_e4m3fn_to_f32(scale_e4m3[:, :num_blocks]) * gs
    scales_exp = scales.repeat_interleave(16, dim=1)[:, :k_actual]
    return (vals * scales_exp).to(out_dtype)


def turing_mxfp4_gemm(
    a: torch.Tensor,
    w_fp4: torch.Tensor | PackedMXFP4,
    scale_e8m0: torch.Tensor | None = None,
    *,
    mode: Mode = "hmma",
    bias: torch.Tensor | None = None,
    out_dtype: OutDtypeArg = None,
) -> torch.Tensor:
    """Compute A @ dequant(w_fp4, scale_e8m0).T on SM 7.5 Tensor Cores ('hmma' or 'imma')."""
    if isinstance(w_fp4, PackedMXFP4):
        scale_e8m0 = w_fp4.scale_e8m0
        w_fp4 = w_fp4.w_fp4
    if scale_e8m0 is None:
        raise ValueError("scale_e8m0 is required unless a PackedMXFP4 tuple is passed")
    if a.ndim < 2:
        raise ValueError(f"a must have at least 2 dimensions [..., K], got shape {tuple(a.shape)}")

    orig_shape = a.shape
    a_2d = a.reshape(-1, orig_shape[-1])
    if not a_2d.is_contiguous():
        a_2d = a_2d.contiguous()
    w_c = w_fp4 if w_fp4.is_contiguous() else w_fp4.contiguous()
    s_c = scale_e8m0 if scale_e8m0.is_contiguous() else scale_e8m0.contiguous()
    out_str = _normalize_out_dtype(out_dtype, a.dtype)

    out_2d = load_extension().turing_mxfp4_gemm_cuda(a_2d, w_c, s_c, bias, mode, out_str)
    return out_2d.reshape(*orig_shape[:-1], w_c.shape[0])


def turing_nvfp4_gemm(
    a: torch.Tensor,
    w_fp4: torch.Tensor | PackedNVFP4,
    scale_e4m3: torch.Tensor | None = None,
    global_scale: float | torch.Tensor = 1.0,
    *,
    mode: Mode = "hmma",
    bias: torch.Tensor | None = None,
    out_dtype: OutDtypeArg = None,
) -> torch.Tensor:
    """Compute A @ dequant_nvfp4(w_fp4, scale_e4m3, global_scale).T on SM 7.5 Tensor Cores ('hmma' or 'imma')."""
    if isinstance(w_fp4, PackedNVFP4):
        scale_e4m3 = w_fp4.scale_e4m3
        global_scale = w_fp4.global_scale
        w_fp4 = w_fp4.w_fp4
    if scale_e4m3 is None:
        raise ValueError("scale_e4m3 is required unless a PackedNVFP4 tuple is passed")
    if a.ndim < 2:
        raise ValueError(f"a must have at least 2 dimensions [..., K], got shape {tuple(a.shape)}")

    orig_shape = a.shape
    a_2d = a.reshape(-1, orig_shape[-1])
    if not a_2d.is_contiguous():
        a_2d = a_2d.contiguous()
    w_c = w_fp4 if w_fp4.is_contiguous() else w_fp4.contiguous()
    s_c = scale_e4m3 if scale_e4m3.is_contiguous() else scale_e4m3.contiguous()
    out_str = _normalize_out_dtype(out_dtype, a.dtype)

    if isinstance(global_scale, torch.Tensor):
        gs_t: torch.Tensor | None = global_scale
        gs_val = 1.0
    else:
        gs_t = None
        gs_val = float(global_scale)

    out_2d = load_extension().turing_nvfp4_gemm_cuda(a_2d, w_c, s_c, gs_t, gs_val, bias, mode, out_str)
    return out_2d.reshape(*orig_shape[:-1], w_c.shape[0])


class TuringMXFP4Linear(nn.Module):
    """Drop-in quantized Linear layer backed by SM 7.5 MXFP4 / NVFP4 Tensor Core GEMM ('hmma' or 'imma')."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = False,
        fmt: FormatKind = "mxfp4",
        mode: Mode = "hmma",
        device: torch.device | str | None = None,
        bias_dtype: torch.dtype = torch.float16,
    ) -> None:
        super().__init__()
        if fmt not in ("mxfp4", "nvfp4"):
            raise ValueError(f"fmt must be 'mxfp4' or 'nvfp4', got {fmt!r}")
        if mode not in ("hmma", "imma"):
            raise ValueError(f"mode must be 'hmma' or 'imma', got {mode!r}")

        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.fmt: FormatKind = fmt
        self.mode: Mode = mode

        k_packed = (self.in_features + 1) // 2
        self.register_buffer("w_fp4", torch.zeros((self.out_features, k_packed), dtype=torch.uint8, device=device))
        if fmt == "mxfp4":
            num_blocks = (self.in_features + 31) // 32
            self.register_buffer(
                "scale_w",
                torch.full((self.out_features, num_blocks), 127, dtype=torch.uint8, device=device),
            )
            self.register_buffer("global_scale", None)
        else:
            num_blocks = (self.in_features + 15) // 16
            self.register_buffer(
                "scale_w",
                torch.zeros((self.out_features, num_blocks), dtype=torch.float8_e4m3fn, device=device),
            )
            self.register_buffer("global_scale", torch.ones((), dtype=torch.float32, device=device))

        if bias:
            self.register_buffer("bias", torch.zeros((self.out_features,), dtype=bias_dtype, device=device))
        else:
            self.register_buffer("bias", None)

    @classmethod
    def from_weight(
        cls,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        fmt: FormatKind = "mxfp4",
        mode: Mode = "hmma",
    ) -> TuringMXFP4Linear:
        if weight.ndim != 2:
            raise ValueError(f"weight must be 2D [out_features, in_features], got {tuple(weight.shape)}")
        out_features, in_features = weight.shape
        mod = cls(
            in_features=in_features,
            out_features=out_features,
            bias=bias is not None,
            fmt=fmt,
            mode=mode,
            device=weight.device,
            bias_dtype=bias.dtype if bias is not None else weight.dtype,
        )
        if fmt == "mxfp4":
            w_fp4, scale_e8m0 = pack_mxfp4(weight)
            mod.w_fp4 = w_fp4
            mod.scale_w = scale_e8m0
        else:
            w_fp4, scale_e4m3, g_scale = pack_nvfp4(weight)
            mod.w_fp4 = w_fp4
            mod.scale_w = scale_e4m3
            mod.global_scale = g_scale
        if bias is not None:
            mod.bias = bias.detach().to(device=weight.device).contiguous()
        return mod

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        fmt: FormatKind = "mxfp4",
        mode: Mode = "hmma",
    ) -> TuringMXFP4Linear:
        return cls.from_weight(linear.weight.detach(), linear.bias.detach() if linear.bias is not None else None, fmt=fmt, mode=mode)

    def forward(self, x: torch.Tensor, out_dtype: OutDtypeArg = None) -> torch.Tensor:
        if self.fmt == "mxfp4":
            return turing_mxfp4_gemm(
                x,
                self.w_fp4,
                self.scale_w,
                mode=self.mode,
                bias=self.bias,
                out_dtype=out_dtype,
            )
        assert self.global_scale is not None
        return turing_nvfp4_gemm(
            x,
            self.w_fp4,
            self.scale_w,
            self.global_scale,
            mode=self.mode,
            bias=self.bias,
            out_dtype=out_dtype,
        )

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, fmt={self.fmt!r}, mode={self.mode!r}"
        )
