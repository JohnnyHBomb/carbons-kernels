"""Python wrapper, reference codecs, and Linear / Fused-Linear modules for SM 7.5 MXFP4 & NVFP4 Tensor Core GEMM."""

from __future__ import annotations

import os
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NamedTuple

import torch
import torch.nn as nn
from torch.utils.cpp_extension import load

Mode = Literal["hmma", "imma"]
MoeMode = Literal["auto", "gemv", "hmma", "imma"]
GateUpLayout = Literal["interleaved", "split"]
MoeActivation = Literal["swiglu", "softcapped_swiglu", "clamped_swiglu"]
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


@dataclass(frozen=True)
class FusedPackedMXFP4:
    """Prepacked multi-projection MXFP4 / NVFP4 weight bundle (e.g. [Q, K, V] or [Gate, Up] / SwiGLU)."""

    w_fp4: torch.Tensor
    scale_w: torch.Tensor
    global_scale: torch.Tensor | None
    bias: torch.Tensor | None
    in_features: int
    split_sizes: tuple[int, ...]
    fmt: FormatKind = "mxfp4"
    fuse_swiglu: bool = False

    @property
    def total_out_features(self) -> int:
        return int(self.w_fp4.shape[0])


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
    fuse_swiglu: bool = False,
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

    out_2d = load_extension().turing_mxfp4_gemm_cuda(a_2d, w_c, s_c, bias, mode, out_str, bool(fuse_swiglu))
    out_cols = (w_c.shape[0] // 2) if fuse_swiglu else w_c.shape[0]
    return out_2d.reshape(*orig_shape[:-1], out_cols)


def turing_nvfp4_gemm(
    a: torch.Tensor,
    w_fp4: torch.Tensor | PackedNVFP4,
    scale_e4m3: torch.Tensor | None = None,
    global_scale: float | torch.Tensor = 1.0,
    *,
    mode: Mode = "hmma",
    bias: torch.Tensor | None = None,
    out_dtype: OutDtypeArg = None,
    fuse_swiglu: bool = False,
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

    out_2d = load_extension().turing_nvfp4_gemm_cuda(
        a_2d, w_c, s_c, gs_t, gs_val, bias, mode, out_str, bool(fuse_swiglu)
    )
    out_cols = (w_c.shape[0] // 2) if fuse_swiglu else w_c.shape[0]
    return out_2d.reshape(*orig_shape[:-1], out_cols)


def prepack_mxfp4_fused_weights(
    weights: Sequence[torch.Tensor | PackedMXFP4],
    biases: Sequence[torch.Tensor | None] | None = None,
    *,
    fmt: FormatKind = "mxfp4",
    in_features: int | None = None,
    fuse_swiglu: bool = False,
) -> FusedPackedMXFP4:
    """Prepack multiple sibling projections sharing input `K` (e.g. `[w_q, w_k, w_v]` or `[w_gate, w_up]`).

    When `fuse_swiglu=False`, concatenates `[W_0; W_1; ...]` along `dim=0` so a single GEMM launch produces
    all projections as zero-copy slice views.
    When `fuse_swiglu=True`, expects exactly 2 equal-height weights `[w_gate, w_up]` (`[N_mlp, K]`), interleaves
    their output rows pairwise `[gate_0, up_0, gate_1, up_1, ...]`, and fuses `silu(gate) * up` directly inside
    the Tensor Core epilogue in FP32 without writing intermediate `[M, 2 * N_mlp]` buffers to DRAM.
    """
    if len(weights) == 0:
        raise ValueError("weights must be a non-empty sequence")
    if fmt not in ("mxfp4", "nvfp4"):
        raise ValueError(f"fmt must be 'mxfp4' or 'nvfp4', got {fmt!r}")
    if biases is not None and len(biases) != len(weights):
        raise ValueError(f"biases length ({len(biases)}) must match weights length ({len(weights)})")

    all_packed_mx = all(isinstance(w, PackedMXFP4) for w in weights)
    all_raw = all(isinstance(w, torch.Tensor) for w in weights)
    if not (all_packed_mx or all_raw):
        raise TypeError("weights must either all be 2D torch.Tensor objects or all be PackedMXFP4 tuples")
    if all_packed_mx and fmt != "mxfp4":
        raise ValueError("PackedMXFP4 inputs are only valid with fmt='mxfp4'")

    if all_packed_mx:
        p_list: list[PackedMXFP4] = [w for w in weights]  # type: ignore[misc]
        k_packed = int(p_list[0].w_fp4.shape[1])
        s_blocks = int(p_list[0].scale_e8m0.shape[1])
        dev = p_list[0].w_fp4.device
        for p in p_list:
            if p.w_fp4.shape[1] != k_packed or p.scale_e8m0.shape[1] != s_blocks:
                raise ValueError("All PackedMXFP4 weights in fused bundle must share the same K dimension")
        split_sizes = tuple(int(p.w_fp4.shape[0]) for p in p_list)
        k_dim = int(in_features) if in_features is not None else (k_packed * 2)
        if fuse_swiglu:
            if len(p_list) != 2 or split_sizes[0] != split_sizes[1]:
                raise ValueError("fuse_swiglu=True requires exactly 2 equal-height [gate, up] projections")
            n_mlp = split_sizes[0]
            w_fp4 = torch.stack((p_list[0].w_fp4, p_list[1].w_fp4), dim=1).reshape(2 * n_mlp, k_packed).contiguous()
            scale_w = (
                torch.stack((p_list[0].scale_e8m0, p_list[1].scale_e8m0), dim=1)
                .reshape(2 * n_mlp, s_blocks)
                .contiguous()
            )
        else:
            w_fp4 = torch.cat([p.w_fp4 for p in p_list], dim=0).contiguous()
            scale_w = torch.cat([p.scale_e8m0 for p in p_list], dim=0).contiguous()
        global_scale: torch.Tensor | None = None
    else:
        t_list: list[torch.Tensor] = [w for w in weights]  # type: ignore[misc]
        for w in t_list:
            if w.ndim != 2:
                raise ValueError(f"Expected 2D [N_i, K] weight tensors, got {tuple(w.shape)}")
        k_dim = int(t_list[0].shape[1])
        dev = t_list[0].device
        if in_features is not None and int(in_features) != k_dim:
            raise ValueError(f"in_features={in_features} does not match weight shape[1]={k_dim}")
        for w in t_list:
            if int(w.shape[1]) != k_dim:
                raise ValueError(f"All fused weights must share K={k_dim}, got {int(w.shape[1])}")
        split_sizes = tuple(int(w.shape[0]) for w in t_list)

        if fuse_swiglu:
            if len(t_list) != 2 or split_sizes[0] != split_sizes[1]:
                raise ValueError("fuse_swiglu=True requires exactly 2 equal-height [gate, up] projections")
            n_mlp = split_sizes[0]
            w_merged = torch.stack((t_list[0], t_list[1]), dim=1).reshape(2 * n_mlp, k_dim).contiguous()
        else:
            w_merged = torch.cat(t_list, dim=0).contiguous()

        if fmt == "mxfp4":
            w_fp4, scale_w = pack_mxfp4(w_merged)
            global_scale = None
        else:
            w_fp4, scale_w, global_scale = pack_nvfp4(w_merged)

    fused_bias: torch.Tensor | None = None
    if biases is not None and any(b is not None for b in biases):
        ref_b = next(b for b in biases if b is not None)
        assert ref_b is not None
        b_dtype = ref_b.dtype
        b_parts: list[torch.Tensor] = []
        for sz, b in zip(split_sizes, biases):
            if b is None:
                b_parts.append(torch.zeros((sz,), device=dev, dtype=b_dtype))
            else:
                if b.ndim != 1 or int(b.shape[0]) != sz:
                    raise ValueError(f"Expected 1D bias of length {sz}, got {tuple(b.shape)}")
                b_parts.append(b.detach().to(device=dev, dtype=b_dtype))
        if fuse_swiglu:
            fused_bias = torch.stack((b_parts[0], b_parts[1]), dim=1).reshape(2 * split_sizes[0]).contiguous()
        else:
            fused_bias = torch.cat(b_parts, dim=0).contiguous()

    return FusedPackedMXFP4(
        w_fp4=w_fp4,
        scale_w=scale_w,
        global_scale=global_scale,
        bias=fused_bias,
        in_features=k_dim,
        split_sizes=split_sizes,
        fmt=fmt,
        fuse_swiglu=bool(fuse_swiglu),
    )


def turing_mxfp4_fused_linear(
    x: torch.Tensor,
    fused: FusedPackedMXFP4,
    *,
    mode: Mode = "imma",
    out_dtype: OutDtypeArg = None,
) -> tuple[torch.Tensor, ...] | torch.Tensor:
    """Execute a fused multi-projection MXFP4 / NVFP4 linear op on SM 7.5 Tensor Cores.

    Returns:
      - `tuple[torch.Tensor, ...]` of zero-copy slice views when `fused.fuse_swiglu=False`
      - Single SwiGLU-activated `torch.Tensor` `[..., N_mlp]` when `fused.fuse_swiglu=True`
    """
    if fused.fmt == "mxfp4":
        y = turing_mxfp4_gemm(
            x,
            fused.w_fp4,
            fused.scale_w,
            mode=mode,
            bias=fused.bias,
            out_dtype=out_dtype,
            fuse_swiglu=fused.fuse_swiglu,
        )
    else:
        assert fused.global_scale is not None
        y = turing_nvfp4_gemm(
            x,
            fused.w_fp4,
            fused.scale_w,
            fused.global_scale,
            mode=mode,
            bias=fused.bias,
            out_dtype=out_dtype,
            fuse_swiglu=fused.fuse_swiglu,
        )
    if fused.fuse_swiglu:
        return y
    return tuple(torch.split(y, fused.split_sizes, dim=-1))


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
        return cls.from_weight(
            linear.weight.detach(),
            linear.bias.detach() if linear.bias is not None else None,
            fmt=fmt,
            mode=mode,
        )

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


class FusedMXFP4Linear(nn.Module):
    """Fused multi-projection quantized Linear module (e.g. QKV, Gate+Up, or fused Gate+Up -> SwiGLU)."""

    def __init__(
        self,
        in_features: int,
        split_sizes: Sequence[int],
        *,
        bias: bool = False,
        fmt: FormatKind = "mxfp4",
        mode: Mode = "imma",
        fuse_swiglu: bool = False,
        device: torch.device | str | None = None,
        bias_dtype: torch.dtype = torch.float16,
    ) -> None:
        super().__init__()
        if len(split_sizes) == 0 or any(int(s) < 1 for s in split_sizes):
            raise ValueError(f"split_sizes must be non-empty positive ints, got {tuple(split_sizes)}")
        if fmt not in ("mxfp4", "nvfp4"):
            raise ValueError(f"fmt must be 'mxfp4' or 'nvfp4', got {fmt!r}")
        if mode not in ("hmma", "imma"):
            raise ValueError(f"mode must be 'hmma' or 'imma', got {mode!r}")
        if fuse_swiglu and (len(split_sizes) != 2 or int(split_sizes[0]) != int(split_sizes[1])):
            raise ValueError("fuse_swiglu=True requires split_sizes=(N_mlp, N_mlp)")

        self.in_features = int(in_features)
        self.split_sizes: tuple[int, ...] = tuple(int(s) for s in split_sizes)
        self.total_out_features = sum(self.split_sizes)
        self.fmt: FormatKind = fmt
        self.mode: Mode = mode
        self.fuse_swiglu = bool(fuse_swiglu)

        k_packed = (self.in_features + 1) // 2
        self.register_buffer(
            "w_fp4",
            torch.zeros((self.total_out_features, k_packed), dtype=torch.uint8, device=device),
        )
        if fmt == "mxfp4":
            num_blocks = (self.in_features + 31) // 32
            self.register_buffer(
                "scale_w",
                torch.full((self.total_out_features, num_blocks), 127, dtype=torch.uint8, device=device),
            )
            self.register_buffer("global_scale", None)
        else:
            num_blocks = (self.in_features + 15) // 16
            self.register_buffer(
                "scale_w",
                torch.zeros((self.total_out_features, num_blocks), dtype=torch.float8_e4m3fn, device=device),
            )
            self.register_buffer("global_scale", torch.ones((), dtype=torch.float32, device=device))

        if bias:
            self.register_buffer("bias", torch.zeros((self.total_out_features,), dtype=bias_dtype, device=device))
        else:
            self.register_buffer("bias", None)

    @classmethod
    def from_weights(
        cls,
        weights: Sequence[torch.Tensor | PackedMXFP4],
        biases: Sequence[torch.Tensor | None] | None = None,
        *,
        fmt: FormatKind = "mxfp4",
        mode: Mode = "imma",
        in_features: int | None = None,
        fuse_swiglu: bool = False,
    ) -> "FusedMXFP4Linear":
        packed = prepack_mxfp4_fused_weights(
            weights,
            biases=biases,
            fmt=fmt,
            in_features=in_features,
            fuse_swiglu=fuse_swiglu,
        )
        mod = cls(
            in_features=packed.in_features,
            split_sizes=packed.split_sizes,
            bias=packed.bias is not None,
            fmt=fmt,
            mode=mode,
            fuse_swiglu=fuse_swiglu,
            device=packed.w_fp4.device,
            bias_dtype=packed.bias.dtype if packed.bias is not None else torch.float16,
        )
        mod.w_fp4 = packed.w_fp4
        mod.scale_w = packed.scale_w
        mod.global_scale = packed.global_scale
        mod.bias = packed.bias
        return mod

    @classmethod
    def from_linears(
        cls,
        linears: Sequence[nn.Linear],
        *,
        fmt: FormatKind = "mxfp4",
        mode: Mode = "imma",
        fuse_swiglu: bool = False,
    ) -> "FusedMXFP4Linear":
        weights = [lin.weight.detach() for lin in linears]
        biases = [lin.bias.detach() if lin.bias is not None else None for lin in linears]
        return cls.from_weights(weights, biases=biases, fmt=fmt, mode=mode, fuse_swiglu=fuse_swiglu)

    def forward(self, x: torch.Tensor, out_dtype: OutDtypeArg = None) -> tuple[torch.Tensor, ...] | torch.Tensor:
        if self.fmt == "mxfp4":
            y = turing_mxfp4_gemm(
                x,
                self.w_fp4,
                self.scale_w,
                mode=self.mode,
                bias=self.bias,
                out_dtype=out_dtype,
                fuse_swiglu=self.fuse_swiglu,
            )
        else:
            assert self.global_scale is not None
            y = turing_nvfp4_gemm(
                x,
                self.w_fp4,
                self.scale_w,
                self.global_scale,
                mode=self.mode,
                bias=self.bias,
                out_dtype=out_dtype,
                fuse_swiglu=self.fuse_swiglu,
            )
        if self.fuse_swiglu:
            return y
        return tuple(torch.split(y, self.split_sizes, dim=-1))

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, split_sizes={self.split_sizes}, "
            f"bias={self.bias is not None}, fmt={self.fmt!r}, mode={self.mode!r}, fuse_swiglu={self.fuse_swiglu}"
        )


def _prepare_moe_routing_inputs(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
) -> tuple[torch.Size, torch.Tensor, torch.Tensor, torch.Tensor]:
    if x.ndim < 2:
        raise ValueError(f"x must have at least 2 dimensions [..., K], got shape {tuple(x.shape)}")
    orig_shape = x.shape
    m_rows = x.numel() // orig_shape[-1]
    k_cols = orig_shape[-1]

    x_2d = x.reshape(m_rows, k_cols)
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()

    if topk_ids.ndim < 2:
        raise ValueError(f"topk_ids must have shape [M, top_k] (or [..., top_k]), got {tuple(topk_ids.shape)}")
    top_k = topk_ids.shape[-1]
    if topk_ids.numel() != m_rows * top_k:
        raise ValueError(
            f"topk_ids shape {tuple(topk_ids.shape)} does not match M={m_rows} from x shape {tuple(orig_shape)}"
        )
    if topk_weights.shape != topk_ids.shape:
        raise ValueError(
            f"topk_weights shape {tuple(topk_weights.shape)} must match topk_ids shape {tuple(topk_ids.shape)}"
        )

    ids_2d = topk_ids.reshape(m_rows, top_k)
    if not ids_2d.is_contiguous():
        ids_2d = ids_2d.contiguous()
    wts_2d = topk_weights.reshape(m_rows, top_k)
    if not wts_2d.is_contiguous():
        wts_2d = wts_2d.contiguous()
    return orig_shape, x_2d, ids_2d, wts_2d


def turing_nvfp4_moe(
    x: torch.Tensor,
    w13_fp4: torch.Tensor,
    w13_scale_e4m3: torch.Tensor,
    w13_global_scale: float | torch.Tensor,
    w2_fp4: torch.Tensor,
    w2_scale_e4m3: torch.Tensor,
    w2_global_scale: float | torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    w13_bias: torch.Tensor | None = None,
    w2_bias: torch.Tensor | None = None,
    apply_w2_bias: bool = True,
    gate_up_layout: GateUpLayout = "interleaved",
    activation: MoeActivation = "swiglu",
    gate_softcap: float = 0.0,
    up_softcap: float = 0.0,
    swiglu_alpha: float = 1.702,
    swiglu_limit: float = 7.0,
    mode: MoeMode | str = "auto",
    out_dtype: OutDtypeArg = None,
) -> torch.Tensor:
    """Zero-CPU-sync fused Top-K Grouped NVFP4 MoE on SM 7.5 (Turing).

    Executes `sum_{slot} topk_weights[:, slot] * (act(x @ W_gate[e].T + b_gate[e], x @ W_up[e].T + b_up[e]) @ W_2[e].T + b_2[e])`
    without `.tolist()`, `one_hot`, `nonzero`, or `torch.where` host synchronizations.
    Any expert index `e < 0` or `e >= E` in `topk_ids` is treated as a skipped/padded slot
    contributing `0.0` to the FP32 accumulator. When `apply_w2_bias=False` (e.g. `tp_rank != 0`),
    `w2_bias` is suppressed so Tensor-Parallel AllReduce sums `w2_bias` once rather than `TP` times.

    Gate/Up Weight Layouts (`w13_fp4` shape `[E, 2 * N_inter, ceil(K / 2)]`):
      - `"interleaved"` (default): even rows `[0, 2, 4, ...]` are `gate`, odd rows `[1, 3, 5, ...]` are `up`.
      - `"split"`: rows `[0 : N_inter]` are `gate`, rows `[N_inter : 2 * N_inter]` are `up`.

    Supported Fused FP32 Activations (`activation`):
      - `"swiglu"`: `silu(gate) * up = (gate / (1 + exp(-gate))) * up` in FP32.
      - `"softcapped_swiglu"` (Inkling-2-Mini `Inkling2LoopSoftcappedSwiGLU`):
        sigmoid sees raw `gate`; softcaps bound linear `gate` (`gate_softcap * tanh(gate / gate_softcap)`)
        and `up` (`up_softcap * tanh(up / up_softcap)`): `softcap(gate) * sigmoid(gate) * softcap(up)` in FP32.
      - `"clamped_swiglu"` (OCP MXFP4 MoE):
        `gate_c = min(gate, swiglu_limit)`,
        `up_c = clamp(up, -swiglu_limit, swiglu_limit)`,
        `gate_c * sigmoid(swiglu_alpha * gate_c) * (up_c + 1.0)` in FP32.
    """
    orig_shape, x_2d, ids_2d, wts_2d = _prepare_moe_routing_inputs(x, topk_ids, topk_weights)
    w13_c = w13_fp4 if w13_fp4.is_contiguous() else w13_fp4.contiguous()
    s13_c = w13_scale_e4m3 if w13_scale_e4m3.is_contiguous() else w13_scale_e4m3.contiguous()
    w2_c = w2_fp4 if w2_fp4.is_contiguous() else w2_fp4.contiguous()
    s2_c = w2_scale_e4m3 if w2_scale_e4m3.is_contiguous() else w2_scale_e4m3.contiguous()
    b13_c = None if w13_bias is None else (w13_bias if w13_bias.is_contiguous() else w13_bias.contiguous())
    b2_c = None if w2_bias is None else (w2_bias if w2_bias.is_contiguous() else w2_bias.contiguous())
    out_str = _normalize_out_dtype(out_dtype, x.dtype)

    if isinstance(w13_global_scale, torch.Tensor):
        gs13_t: torch.Tensor | None = w13_global_scale
        gs13_val = 1.0
    else:
        gs13_t = None
        gs13_val = float(w13_global_scale)

    if isinstance(w2_global_scale, torch.Tensor):
        gs2_t: torch.Tensor | None = w2_global_scale
        gs2_val = 1.0
    else:
        gs2_t = None
        gs2_val = float(w2_global_scale)

    out_2d = load_extension().turing_nvfp4_moe_cuda(
        x_2d,
        w13_c,
        s13_c,
        gs13_t,
        gs13_val,
        w2_c,
        s2_c,
        gs2_t,
        gs2_val,
        ids_2d,
        wts_2d,
        gate_up_layout,
        activation,
        float(gate_softcap),
        float(up_softcap),
        float(swiglu_alpha),
        float(swiglu_limit),
        str(mode),
        out_str,
        b13_c,
        b2_c,
        bool(apply_w2_bias),
    )
    return out_2d.reshape(*orig_shape)


def turing_mxfp4_moe(
    x: torch.Tensor,
    w13_fp4: torch.Tensor,
    w13_scale_e8m0: torch.Tensor,
    w2_fp4: torch.Tensor,
    w2_scale_e8m0: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    w13_bias: torch.Tensor | None = None,
    w2_bias: torch.Tensor | None = None,
    apply_w2_bias: bool = True,
    gate_up_layout: GateUpLayout = "interleaved",
    activation: MoeActivation = "swiglu",
    gate_softcap: float = 0.0,
    up_softcap: float = 0.0,
    swiglu_alpha: float = 1.702,
    swiglu_limit: float = 7.0,
    mode: MoeMode | str = "auto",
    out_dtype: OutDtypeArg = None,
) -> torch.Tensor:
    """Zero-CPU-sync fused Top-K Grouped OCP MXFP4 MoE on SM 7.5 (Turing).

    Executes `sum_{slot} topk_weights[:, slot] * (act(x @ W_gate[e].T + b_gate[e], x @ W_up[e].T + b_up[e]) @ W_2[e].T + b_2[e])`
    with packed `E2M1` nibbles + per-32 `E8M0` block scales (`uint8`), zero host synchronizations,
    and FP32 accumulation across `top_k`. Any expert index `e < 0` or `e >= E` is skipped (`0.0`).
    When `apply_w2_bias=False` (e.g. `tp_rank != 0`), `w2_bias` is suppressed to prevent TP bias doubling.

    Gate/Up Weight Layouts (`w13_fp4` shape `[E, 2 * N_inter, ceil(K / 2)]`):
      - `"interleaved"` (default): even rows `[0, 2, 4, ...]` are `gate`, odd rows `[1, 3, 5, ...]` are `up`.
      - `"split"`: rows `[0 : N_inter]` are `gate`, rows `[N_inter : 2 * N_inter]` are `up`.

    Supported Fused FP32 Activations (`activation`):
      - `"swiglu"`: `silu(gate) * up = (gate / (1 + exp(-gate))) * up` in FP32.
      - `"softcapped_swiglu"`:
        `softcap(gate) * sigmoid(raw_gate) * softcap(up)` in FP32 (matching `Inkling2LoopSoftcappedSwiGLU`).
      - `"clamped_swiglu"` (OCP MXFP4 MoE):
        `gate_c = min(gate, swiglu_limit)`,
        `up_c = clamp(up, -swiglu_limit, swiglu_limit)`,
        `gate_c * sigmoid(swiglu_alpha * gate_c) * (up_c + 1.0)` in FP32.
    """
    orig_shape, x_2d, ids_2d, wts_2d = _prepare_moe_routing_inputs(x, topk_ids, topk_weights)
    w13_c = w13_fp4 if w13_fp4.is_contiguous() else w13_fp4.contiguous()
    s13_c = w13_scale_e8m0 if w13_scale_e8m0.is_contiguous() else w13_scale_e8m0.contiguous()
    w2_c = w2_fp4 if w2_fp4.is_contiguous() else w2_fp4.contiguous()
    s2_c = w2_scale_e8m0 if w2_scale_e8m0.is_contiguous() else w2_scale_e8m0.contiguous()
    b13_c = None if w13_bias is None else (w13_bias if w13_bias.is_contiguous() else w13_bias.contiguous())
    b2_c = None if w2_bias is None else (w2_bias if w2_bias.is_contiguous() else w2_bias.contiguous())
    out_str = _normalize_out_dtype(out_dtype, x.dtype)

    out_2d = load_extension().turing_mxfp4_moe_cuda(
        x_2d,
        w13_c,
        s13_c,
        w2_c,
        s2_c,
        ids_2d,
        wts_2d,
        gate_up_layout,
        activation,
        float(gate_softcap),
        float(up_softcap),
        float(swiglu_alpha),
        float(swiglu_limit),
        str(mode),
        out_str,
        b13_c,
        b2_c,
        bool(apply_w2_bias),
    )
    return out_2d.reshape(*orig_shape)
