"""Python API for SM 7.5 (Turing) SageAttention-1, Incremental SageKVCache, and Split-KV Decode."""

from __future__ import annotations

import math
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
from torch.utils.cpp_extension import load

OutDtypeArg = Literal["fp16", "bf16", "fp32"] | torch.dtype | None
PVQuantArg = Literal["fp16", "int8"]

_EXT = None
_ROOT = Path(__file__).resolve().parent
_CSRC = _ROOT / "csrc" / "sm75_sage_attn.cu"
_UNINIT_SHIFT = -2147483648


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


def _resolve_pv_quant_code(pv_quant: PVQuantArg) -> int:
    if pv_quant == "fp16":
        return 0
    if pv_quant == "int8":
        return 1
    raise ValueError(f"Unsupported pv_quant={pv_quant!r}; expected 'fp16' or 'int8'")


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


def sage_quantize_v(
    v: torch.Tensor,
    smooth_v: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize Value [B, H_kv, S_kv, D] into transposed [B, H_kv, S_pad64/64, D, 64] INT8 + scales + V mean."""
    ext = load_extension()
    v_in = _ensure_last_dim_contiguous(v)
    return ext.sage_quant_v_int8(v_in, bool(smooth_v))


@dataclass
class SageKVCache:
    """Incremental pre-quantized INT8/FP16 KV cache for SM 7.5 SageAttention decode & prefill.

    Stores:
      - `k_int8`: `[B, H_kv, max_seq_pad64, D]` symmetric INT8 keys (centered by frozen `mean_k` when `smooth_k=True`)
      - `scale_k`: `[B, H_kv, max_seq_pad64]` per-token FP32 key scales (no cross-token outlier crushing)
      - `v_fp16`: `[B, H_kv, max_seq_pad64, D]` lossless 2^E micro-scaled FP16 values
      - `scale_v` / `shift_v`: `[B, H_kv]` per-KV-head 2^E FP32 scale & int32 exponent shift (lazy in-place
        power-of-two rescaling only if a later BF16 token exceeds the head's current FP16 range)
      - `mean_k`: `[B, H_kv, D]` stationary per-KV-head channel mean initialized on the first prefill/token
        chunk when `smooth_k=True`, preserving exact softmax invariance `Q·(K_s - mu) = Q·K_s - const` across
        all cached and newly appended tokens without re-quantizing past keys.
    """

    batch_size: int
    num_kv_heads: int
    max_seq_len: int
    head_dim: int
    smooth_k: bool
    k_int8: torch.Tensor
    scale_k: torch.Tensor
    v_fp16: torch.Tensor
    scale_v: torch.Tensor
    shift_v: torch.Tensor
    mean_k: torch.Tensor
    seq_len: int = 0
    has_mean_k: bool = False

    def __init__(
        self,
        batch_size: int,
        num_kv_heads: int,
        max_seq_len: int,
        head_dim: int,
        *,
        device: torch.device | str = "cuda",
        smooth_k: bool = True,
    ) -> None:
        if batch_size < 1 or num_kv_heads < 1 or max_seq_len < 1:
            raise ValueError(
                f"batch_size, num_kv_heads, and max_seq_len must be >= 1; got "
                f"({batch_size}, {num_kv_heads}, {max_seq_len})"
            )
        if head_dim not in (64, 128):
            raise ValueError(f"SageKVCache supports head_dim in {{64, 128}}, got {head_dim}")

        self.batch_size = int(batch_size)
        self.num_kv_heads = int(num_kv_heads)
        self.max_seq_len = int(max_seq_len)
        self.head_dim = int(head_dim)
        self.smooth_k = bool(smooth_k)

        max_seq_pad64 = ((self.max_seq_len + 63) // 64) * 64
        dev = torch.device(device)
        self.k_int8 = torch.zeros(
            (self.batch_size, self.num_kv_heads, max_seq_pad64, self.head_dim),
            device=dev,
            dtype=torch.int8,
        )
        self.scale_k = torch.zeros(
            (self.batch_size, self.num_kv_heads, max_seq_pad64),
            device=dev,
            dtype=torch.float32,
        )
        self.v_fp16 = torch.zeros(
            (self.batch_size, self.num_kv_heads, max_seq_pad64, self.head_dim),
            device=dev,
            dtype=torch.float16,
        )
        self.scale_v = torch.zeros((self.batch_size, self.num_kv_heads), device=dev, dtype=torch.float32)
        self.shift_v = torch.full(
            (self.batch_size, self.num_kv_heads),
            _UNINIT_SHIFT,
            device=dev,
            dtype=torch.int32,
        )
        self.mean_k = torch.zeros(
            (self.batch_size, self.num_kv_heads, self.head_dim) if self.smooth_k else (0,),
            device=dev,
            dtype=torch.float32,
        )
        self.seq_len = 0
        self.has_mean_k = False

    @classmethod
    def from_prefill(
        cls,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        max_seq_len: int | None = None,
        smooth_k: bool = True,
    ) -> "SageKVCache":
        """Allocate a `SageKVCache` and populate it from prefill `[B, H_kv, S_init, D]` tensors."""
        if k.ndim != 4 or v.ndim != 4:
            raise ValueError(f"Expected 4D [B, H_kv, S, D] k and v, got {tuple(k.shape)} and {tuple(v.shape)}")
        b, h_kv, s_init, d = k.shape
        cap = int(max_seq_len) if max_seq_len is not None else int(s_init)
        if cap < s_init:
            raise ValueError(f"max_seq_len ({cap}) must be >= initial sequence length ({s_init})")
        cache = cls(b, h_kv, cap, d, device=k.device, smooth_k=smooth_k)
        cache.append(k, v)
        return cache

    @property
    def max_seq_pad64(self) -> int:
        return int(self.k_int8.shape[2])

    @property
    def nbytes(self) -> int:
        return sum(
            int(t.untyped_storage().nbytes())
            for t in (self.k_int8, self.scale_k, self.v_fp16, self.scale_v, self.shift_v, self.mean_k)
            if t.numel() > 0
        )

    @property
    def memory_mib(self) -> float:
        return self.nbytes / (1024.0 * 1024.0)

    def reset(self) -> None:
        """Reset active sequence length and scaling metadata without reallocating GPU buffers."""
        self.seq_len = 0
        self.has_mean_k = False
        self.scale_v.zero_()
        self.shift_v.fill_(_UNINIT_SHIFT)

    def truncate(self, new_seq_len: int) -> None:
        """Rewind active `seq_len` (e.g. for rejected speculative tokens or prefix reuse)."""
        new_len = int(new_seq_len)
        if new_len < 0 or new_len > self.seq_len:
            raise ValueError(f"new_seq_len ({new_len}) must be in [0, {self.seq_len}]")
        if new_len == 0:
            self.reset()
        else:
            self.seq_len = new_len

    def set_mean_k(self, mean_k: torch.Tensor) -> None:
        """Explicitly set the frozen per-KV-head channel mean `[B, H_kv, D]` prior to populating tokens."""
        if not self.smooth_k:
            raise ValueError("Cannot set_mean_k when smooth_k=False")
        expected = (self.batch_size, self.num_kv_heads, self.head_dim)
        if tuple(mean_k.shape) != expected:
            raise ValueError(f"mean_k shape mismatch: expected {expected}, got {tuple(mean_k.shape)}")
        if self.seq_len > 0:
            raise RuntimeError("set_mean_k must be called on an empty cache (seq_len == 0) to preserve invariance")
        self.mean_k.copy_(mean_k.to(device=self.mean_k.device, dtype=torch.float32))
        self.has_mean_k = True

    def update(
        self,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        pos: int | None = None,
    ) -> int:
        """Quantize and write `k_new, v_new` `[B, H_kv, S_new, D]` at `pos` (defaults to `self.seq_len`)."""
        if k_new.ndim != 4 or v_new.ndim != 4:
            raise ValueError(
                f"Expected 4D [B, H_kv, S_new, D] k_new and v_new; got {tuple(k_new.shape)}, {tuple(v_new.shape)}"
            )
        s_new = int(k_new.shape[2])
        write_pos = self.seq_len if pos is None else int(pos)
        if write_pos < 0 or write_pos + s_new > self.max_seq_len:
            raise ValueError(
                f"Write slice [{write_pos}, {write_pos + s_new}) exceeds cache max_seq_len={self.max_seq_len}"
            )
        if write_pos > self.seq_len:
            raise ValueError(
                f"Contiguous SageKVCache cannot skip uninitialized positions: write_pos={write_pos} > seq_len={self.seq_len}"
            )

        k_in = _ensure_last_dim_contiguous(k_new)
        v_in = _ensure_last_dim_contiguous(v_new)
        compute_mean = self.smooth_k and (not self.has_mean_k)
        ext = load_extension()
        ext.sm75_sage_kv_cache_update(
            k_in,
            v_in,
            self.k_int8,
            self.scale_k,
            self.v_fp16,
            self.scale_v,
            self.shift_v,
            self.mean_k,
            int(write_pos),
            int(self.seq_len),
            bool(self.smooth_k),
            bool(compute_mean),
        )
        if compute_mean:
            self.has_mean_k = True
        self.seq_len = max(self.seq_len, write_pos + s_new)
        return self.seq_len

    def append(self, k_new: torch.Tensor, v_new: torch.Tensor) -> int:
        """Append `k_new, v_new` `[B, H_kv, S_new, D]` to the end of the cache and return new `seq_len`."""
        return self.update(k_new, v_new, pos=None)

    def attention(
        self,
        q: torch.Tensor,
        *,
        k_new: torch.Tensor | None = None,
        v_new: torch.Tensor | None = None,
        pos: int | None = None,
        is_causal: bool = False,
        causal_q_offset: int | None = None,
        sm_scale: float | None = None,
        out_dtype: OutDtypeArg = None,
        num_splits: int = 0,
    ) -> torch.Tensor:
        """Optionally update the cache with `(k_new, v_new)` and run Split-KV / cached SageAttention."""
        return turing_sage_attention_kvcache(
            q,
            self,
            k_new=k_new,
            v_new=v_new,
            pos=pos,
            is_causal=is_causal,
            causal_q_offset=causal_q_offset,
            sm_scale=sm_scale,
            out_dtype=out_dtype,
            num_splits=num_splits,
        )


def turing_sage_attention_kvcache(
    q: torch.Tensor,
    kv_cache: SageKVCache,
    *,
    k_new: torch.Tensor | None = None,
    v_new: torch.Tensor | None = None,
    pos: int | None = None,
    is_causal: bool = False,
    causal_q_offset: int | None = None,
    sm_scale: float | None = None,
    out_dtype: OutDtypeArg = None,
    num_splits: int = 0,
) -> torch.Tensor:
    """SM 7.5 SageAttention forward pass against an incremental `SageKVCache` (with Split-KV decode).

    When `S_q <= 16` (or `S_q * (H_q // H_kv) <= 64`), dispatches to the GQA-grouped Split-KV decode
    kernel (`sm75_sage_splitkv_decode_kernel` + `sm75_sage_splitkv_combine_kernel`), packing GQA query
    heads into a single `M=16` Tensor Core tile so each KV head is read once from DRAM while saturating
    all 72 Turing SMs across `S_kv`.
    """
    if (k_new is None) != (v_new is None):
        raise ValueError("k_new and v_new must either both be provided or both be None")
    if k_new is not None and v_new is not None:
        kv_cache.update(k_new, v_new, pos=pos)

    if q.ndim != 4:
        raise ValueError(f"Expected 4D [B, H_q, S_q, D] tensor for q; got {tuple(q.shape)}")
    if kv_cache.seq_len < 1:
        raise ValueError("kv_cache is empty (seq_len == 0); append/update tokens before running attention")

    s_q = int(q.shape[2])
    s_kv = int(kv_cache.seq_len)
    q_offset = (s_kv - s_q) if causal_q_offset is None else int(causal_q_offset)
    scale = float(sm_scale) if sm_scale is not None else (1.0 / math.sqrt(q.shape[-1]))
    out_code = _resolve_out_dtype_code(out_dtype, q.dtype)
    q_in = _ensure_last_dim_contiguous(q)
    ext = load_extension()
    return ext.sm75_sage_attn_kvcache_fwd(
        q_in,
        kv_cache.k_int8,
        kv_cache.scale_k,
        kv_cache.v_fp16,
        kv_cache.scale_v,
        s_kv,
        bool(is_causal),
        int(q_offset),
        scale,
        out_code,
        int(num_splits),
    )


def pack_sparge_block_mask(bool_mask: torch.Tensor) -> torch.Tensor:
    """Pack a 4D boolean `[B, H_q, num_q_blocks, num_k_tiles]` mask into bitpacked `int32` words.

    Returns `[B, H_q, num_q_blocks, ceil(num_k_tiles / 32)]` contiguous `torch.int32` where bit
    `(kt & 31)` of word `kt >> 5` is 1 iff 64-token KV tile `kt` is active for query block `qb`.
    """
    if bool_mask.ndim != 4:
        raise ValueError(f"Expected 4D [B, H_q, N_qb, N_kb] bool_mask, got {tuple(bool_mask.shape)}")
    b, h_q, n_qb, n_kb = bool_mask.shape
    num_k_words = (n_kb + 31) // 32
    pad_k = num_k_words * 32 - n_kb
    m = bool_mask.to(dtype=torch.bool)
    if pad_k > 0:
        m = torch.nn.functional.pad(m, (0, pad_k), value=False)
    m = m.reshape(b, h_q, n_qb, num_k_words, 32)
    shifts = torch.arange(32, device=m.device, dtype=torch.int64)
    packed_i64 = (m.to(torch.int64) << shifts).sum(dim=-1)
    return packed_i64.to(torch.int32).contiguous()


def _mean_pool_blocks64(x: torch.Tensor) -> torch.Tensor:
    """Mean-pool `[B, H, S, D]` along S into 64-token blocks `[B, H, ceil(S/64), D]` in FP16."""
    b, h, s, d = x.shape
    n_blk = (s + 63) // 64
    pad = n_blk * 64 - s
    if pad > 0:
        x_pad = torch.nn.functional.pad(x, (0, 0, 0, pad), value=0.0)
        pooled = x_pad.reshape(b, h, n_blk, 64, d).float().sum(dim=3)
        counts = torch.full((n_blk,), 64.0, device=x.device, dtype=torch.float32)
        counts[-1] = float(64 - pad)
        pooled = pooled / counts.view(1, 1, n_blk, 1)
        return pooled.to(torch.float16)
    return x.reshape(b, h, n_blk, 64, d).float().mean(dim=3).to(torch.float16)


@torch.no_grad()
def build_sparge_block_mask(
    q: torch.Tensor,
    k: torch.Tensor,
    *,
    keep_ratio: float = 0.30,
    sm_scale: float | None = None,
    is_causal: bool = False,
    local_window_blocks: int = 4,
    always_dense_k_blocks: torch.Tensor | None = None,
    always_dense_q_blocks: torch.Tensor | None = None,
    q_chunk_blocks: int = 256,
) -> torch.Tensor:
    """Build a bitpacked 64x64 SpargeAttn block mask `[B, H_q, N_qb, ceil(N_kb / 32)]` on GPU.

    Uses chunked 64-token mean-pooled `Q_pool @ K_pool^T` scoring (4096x fewer FLOPs than full
    attention, bounded scratch VRAM) to select the top-`keep_ratio` KV blocks per query block,
    unioned with mandatory dense local windows and protected conditioning/audio/text blocks.
    """
    if q.ndim != 4 or k.ndim != 4:
        raise ValueError(f"Expected 4D [B, H, S, D] tensors, got {tuple(q.shape)}, {tuple(k.shape)}")
    if not (0.0 < keep_ratio <= 1.0):
        raise ValueError(f"keep_ratio must be in (0, 1], got {keep_ratio}")

    b, h_q, s_q, d = q.shape
    _, h_kv, s_kv, _ = k.shape
    n_qb = (s_q + 63) // 64
    n_kb = (s_kv + 63) // 64
    num_k_words = (n_kb + 31) // 32
    dev = q.device

    q_pool = _mean_pool_blocks64(q)
    k_pool = _mean_pool_blocks64(k)
    if h_q != h_kv:
        k_pool = k_pool.repeat_interleave(h_q // h_kv, dim=1)
    k_pool_t = k_pool.transpose(-1, -2).contiguous()  # [B, H_q, D, N_kb]

    scale = float(sm_scale) if sm_scale is not None else (1.0 / math.sqrt(d))
    k_keep = max(1, min(n_kb, int(math.ceil(n_kb * keep_ratio))))

    dense_k = None
    if always_dense_k_blocks is not None:
        dense_k = always_dense_k_blocks.to(device=dev, dtype=torch.bool).reshape(1, 1, 1, n_kb)
    dense_q = None
    if always_dense_q_blocks is not None:
        dense_q = always_dense_q_blocks.to(device=dev, dtype=torch.bool).reshape(1, 1, n_qb, 1)

    shifts = torch.arange(32, device=dev, dtype=torch.int64)
    k_idx = torch.arange(n_kb, device=dev, dtype=torch.int32).view(1, 1, 1, n_kb)
    out_mask = torch.empty((b, h_q, n_qb, num_k_words), device=dev, dtype=torch.int32)
    pad_k = num_k_words * 32 - n_kb

    for q0 in range(0, n_qb, q_chunk_blocks):
        q1 = min(n_qb, q0 + q_chunk_blocks)
        chunk_len = q1 - q0
        scores = torch.matmul(q_pool[:, :, q0:q1, :], k_pool_t).float() * scale  # [B, H_q, chunk, N_kb]

        q_idx = torch.arange(q0, q1, device=dev, dtype=torch.int32).view(1, 1, chunk_len, 1)
        if is_causal:
            scores.masked_fill_(k_idx > q_idx, float("-inf"))

        if k_keep >= n_kb:
            active = torch.ones((b, h_q, chunk_len, n_kb), device=dev, dtype=torch.bool)
        else:
            top_idx = torch.topk(scores, k_keep, dim=-1, sorted=False).indices
            active = torch.zeros((b, h_q, chunk_len, n_kb), device=dev, dtype=torch.bool)
            active.scatter_(-1, top_idx, True)

        if local_window_blocks >= 0:
            local = (q_idx - k_idx).abs() <= local_window_blocks
            active |= local
        if dense_k is not None:
            active |= dense_k
        if dense_q is not None:
            active |= dense_q[:, :, q0:q1, :]
        if is_causal:
            active &= (k_idx <= q_idx)

        if pad_k > 0:
            active = torch.nn.functional.pad(active, (0, pad_k), value=False)
        active = active.reshape(b, h_q, chunk_len, num_k_words, 32)
        out_mask[:, :, q0:q1, :] = (active.to(torch.int64) << shifts).sum(dim=-1).to(torch.int32)

    return out_mask


def turing_sage_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    is_causal: bool = False,
    sm_scale: float | None = None,
    smooth_k: bool = True,
    out_dtype: OutDtypeArg = None,
    pv_quant: PVQuantArg = "fp16",
    smooth_v: bool = True,
    block_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """SM 7.5 (Turing) SageAttention-1/2 forward pass (`IMMA.8816.S8.S8` Q@K^T + FP16 HMMA or INT8 IMMA P@V).

    Args:
        q: Query tensor [B, H_q, S_q, D] in torch.bfloat16 or torch.float16 (D in {64, 128}).
        k: Key tensor [B, H_kv, S_kv, D] in torch.bfloat16 or torch.float16 (H_q % H_kv == 0).
        v: Value tensor [B, H_kv, S_kv, D] in torch.bfloat16 or torch.float16.
        is_causal: Apply upper-left causal mask (`gk <= gq`). Default False (DiT / video diffusion).
        sm_scale: Softmax scale factor (defaults to 1 / sqrt(D)).
        smooth_k: Subtract per-KV-head channel mean `K - mean_s(K)` before INT8 quantization
                  (softmax-invariant; substantially reduces INT8 quantization error on biased K).
        out_dtype: Output dtype (`None` -> matches `q.dtype`, or `'bf16'`/`'fp16'`/`'fp32'`/`torch.dtype`).
        pv_quant: `'fp16'` (default backward-compatible `HMMA.1688.F32` P@V) or `'int8'`
                  (SageAttention-2 `IMMA.8816.S8.S8` P@V with per-row local-max P scaling).
        smooth_v: When `pv_quant != 'fp16'`, subtract per-KV-head channel mean `V - mean_s(V)` before
                  INT8 quantization and add `mean_s(V)` back at the epilogue (exact shift invariance).
        block_mask: Optional bitpacked `int32` 64x64 SpargeAttn block mask
                    `[B, H_q, ceil(S_q/64), ceil(ceil(S_kv/64)/32)]` (requires `pv_quant='int8'`).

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
    pv_code = _resolve_pv_quant_code(pv_quant)
    q_in = _ensure_last_dim_contiguous(q)
    k_in = _ensure_last_dim_contiguous(k)
    v_in = _ensure_last_dim_contiguous(v)
    ext = load_extension()
    return ext.sm75_sage_attn_fwd(
        q_in,
        k_in,
        v_in,
        bool(is_causal),
        scale,
        bool(smooth_k),
        out_code,
        pv_code,
        bool(smooth_v),
        block_mask,
    )
