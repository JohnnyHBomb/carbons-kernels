"""End-to-end Transformer block stack testing & bottleneck breakdown for Carbon's Kernels.

Supports:
1. Workload A — Video DiT Non-Causal Block Inference (H3-shaped: D=128, H=24/3072/12288 & H=32/4096/11008, S in {2048, 4096, 8192})
2. Workload B — LLM Causal Prefill (S in {2048, 4096}) & KV-Cached Batch Decode (M in {1, 8, 32}, S_kv=2048, GQA 32/8, D=128)
3. Workload C — Transformer Block LoRA Fine-Tuning (fwd+bwd, S=2048, r=32, GQA 32/8, D=128, 8e4 activation outliers)

Pass `--stock-only` to benchmark only stock PyTorch BF16 (`S0` / `L0`) on any GPU (e.g. Ampere/Ada/Blackwell) or CPU
without compiling SM 7.5 CUDA extensions.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import statistics
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch
import torch.nn as nn
import torch.nn.functional as F

from carbons_kernels.common.bench_harness import time_cuda_abba


@dataclass(frozen=True)
class StackParity:
    non_finite: int
    cosine: float
    rel_frob: float
    max_abs: float


@dataclass(frozen=True)
class InferenceBreakdown:
    linears_ms: float
    attention_ms: float
    primitives_ms: float
    glue_ms: float
    sum_ms: float


@dataclass(frozen=True)
class LoRABreakdown:
    linear_fwd_bwd_ms: float
    attn_fwd_ms: float
    attn_bwd_ms: float
    norms_mlp_rope_ms: float
    lora_ops_ms: float
    glue_ms: float
    sum_ms: float


@dataclass(frozen=True)
class InferenceRow:
    workload: str
    shape_tag: str
    rung: str
    status: str
    median_ms: float
    anchor_ms: float
    speedup_vs_s0: float
    speedup_vs_prev: float
    weight_vram_mib: float
    act_peak_vram_mib: float
    total_peak_vram_mib: float
    non_finite: int
    cosine: float
    rel_frob: float
    max_abs: float
    breakdown: InferenceBreakdown | None


@dataclass(frozen=True)
class LoRARow:
    workload: str
    shape_tag: str
    rung: str
    status: str
    median_ms: float
    speedup_vs_l0: float
    weight_vram_mib: float
    act_peak_vram_mib: float
    total_peak_vram_mib: float
    out_non_finite: int
    grad_non_finite: int
    out_cosine: float
    out_rel_frob: float
    dx_cosine: float
    dx_rel_frob: float
    dlora_cosine: float
    dlora_rel_frob: float
    breakdown: LoRABreakdown | None


def query_gpu_telemetry() -> dict[str, str]:
    """Query public GPU model, clocks, power, and temperature via nvidia-smi (no hostnames)."""
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,compute_cap,clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu",
                "--format=csv,noheader",
                "-i",
                "0",
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        fields = [f.strip() for f in out.split(",")]
        keys = ("gpu_name", "compute_cap", "sm_clock", "mem_clock", "power_draw", "power_limit", "temp_c")
        return dict(zip(keys, fields))
    except Exception as exc:  # pragma: no cover
        return {"telemetry_error": str(exc)}


def compute_stack_parity(actual: torch.Tensor, ref: torch.Tensor) -> StackParity:
    """Compare actual tensor against FP32 reference tensor (non_finite, cosine, rel_frob, max_abs)."""
    act_f = actual.detach().float()
    ref_f = ref.detach().float()
    non_finite = int((~torch.isfinite(act_f)).sum().item())
    if non_finite > 0:
        return StackParity(non_finite=non_finite, cosine=float("nan"), rel_frob=float("inf"), max_abs=float("inf"))
    diff = act_f - ref_f
    max_abs = float(diff.abs().max().item()) if diff.numel() > 0 else 0.0
    ref_norm = float(torch.linalg.vector_norm(ref_f).item())
    act_norm = float(torch.linalg.vector_norm(act_f).item())
    rel_frob = (float(torch.linalg.vector_norm(diff).item()) / ref_norm) if ref_norm > 0.0 else 0.0
    if ref_norm > 0.0 and act_norm > 0.0:
        cosine = float(torch.dot(act_f.flatten(), ref_f.flatten()).item() / (act_norm * ref_norm))
    else:
        cosine = 1.0 if rel_frob == 0.0 else 0.0
    return StackParity(non_finite=0, cosine=cosine, rel_frob=rel_frob, max_abs=max_abs)


def eager_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * rstd).to(x.dtype) * weight


def eager_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1]
    half = d // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    s_len = x.shape[2]
    c1 = cos[..., :half].view(1, 1, s_len, half)
    c2 = cos[..., half:].view(1, 1, s_len, half)
    s1 = sin[..., :half].view(1, 1, s_len, half)
    s2 = sin[..., half:].view(1, 1, s_len, half)
    return torch.cat([x1 * c1 - x2 * s1, x2 * c2 + x1 * s2], dim=-1)


def eager_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return F.silu(gate) * up


def fp32_sdpa_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    is_causal: bool,
) -> torch.Tensor:
    qf = q.float()
    kf = k.float()
    vf = v.float()
    h_q = qf.shape[1]
    h_kv = kf.shape[1]
    ratio = h_q // h_kv
    s_q = qf.shape[2]
    s_kv = kf.shape[2]
    scale = 1.0 / math.sqrt(qf.shape[-1])
    causal_mask = (
        torch.ones((s_q, s_kv), device=q.device, dtype=torch.bool).tril(diagonal=0) if is_causal else None
    )

    def _head_fn(qh: torch.Tensor, kh: torch.Tensor, vh: torch.Tensor) -> torch.Tensor:
        scores = torch.matmul(qh, kh.transpose(-2, -1)) * scale
        if causal_mask is not None:
            scores = scores.masked_fill(~causal_mask, float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        probs = torch.nan_to_num(probs, nan=0.0)
        return torch.matmul(probs, vh)

    needs_grad = torch.is_grad_enabled() and (qf.requires_grad or kf.requires_grad or vf.requires_grad)
    use_ckpt = needs_grad and (s_q * s_kv >= 1024 * 1024)
    head_outs: list[torch.Tensor] = []
    for h in range(h_q):
        kv_h = h // ratio
        qh = qf[:, h : h + 1]
        kh = kf[:, kv_h : kv_h + 1]
        vh = vf[:, kv_h : kv_h + 1]
        if use_ckpt:
            from torch.utils.checkpoint import checkpoint

            head_outs.append(checkpoint(_head_fn, qh, kh, vh, use_reentrant=False))
        else:
            head_outs.append(_head_fn(qh, kh, vh))
    return torch.cat(head_outs, dim=1)


def _tensor_bytes(obj: Any) -> int:
    seen: set[int] = set()

    def _walk(item: Any) -> int:
        if isinstance(item, torch.Tensor):
            ptr = item.untyped_storage().data_ptr()
            if ptr in seen or item.numel() == 0:
                return 0
            seen.add(ptr)
            return int(item.untyped_storage().nbytes())
        if isinstance(item, nn.Module):
            total = 0
            for p in item.parameters(recurse=True):
                total += _walk(p)
            for b in item.buffers(recurse=True):
                total += _walk(b)
            return total
        if isinstance(item, dict):
            return sum(_walk(v) for v in item.values())
        if isinstance(item, (list, tuple)):
            return sum(_walk(v) for v in item)
        if hasattr(item, "__dataclass_fields__"):
            return sum(_walk(getattr(item, f)) for f in item.__dataclass_fields__)
        return 0

    return _walk(obj)


def _measure_peak_vram_mib(fn: Callable[[], Any]) -> float:
    if not torch.cuda.is_available():
        fn()
        return 0.0
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    out = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    del out
    return max(0.0, (peak - base) / (1024.0 * 1024.0))


def _time_single_cuda(fn: Callable[[], Any], warmup: int = 8, samples: int = 25) -> float:
    if not torch.cuda.is_available():
        import time

        for _ in range(max(1, warmup)):
            fn()
        times = []
        for _ in range(max(1, samples)):
            t0 = time.perf_counter()
            fn()
            times.append((time.perf_counter() - t0) * 1e3)
        return float(statistics.median(times))

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times_ms: list[float] = []
    for _ in range(samples):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        fn()
        ev1.record()
        torch.cuda.synchronize()
        times_ms.append(float(ev0.elapsed_time(ev1)))
    return float(statistics.median(times_ms))


@dataclass
class RawBlockWeights:
    """Canonical Transformer block weights stored on CPU or GPU in BF16."""

    hidden: int
    mlp: int
    h_q: int
    h_kv: int
    d: int
    w_norm1: torch.Tensor
    w_norm2: torch.Tensor
    w_q: torch.Tensor
    w_k: torch.Tensor
    w_v: torch.Tensor
    w_o: torch.Tensor
    w_gate: torch.Tensor
    w_up: torch.Tensor
    w_down: torch.Tensor

    @classmethod
    def create(
        cls,
        hidden: int,
        mlp: int,
        h_q: int,
        h_kv: int,
        d: int,
        device: torch.device,
        seed: int = 20261128,
    ) -> "RawBlockWeights":
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed)

        def _init_w(out_f: int, in_f: int) -> torch.Tensor:
            std = 1.0 / math.sqrt(in_f)
            return (torch.randn(out_f, in_f, generator=gen, dtype=torch.float32) * std).to(
                device=device, dtype=torch.bfloat16
            )

        w_norm1 = torch.ones(hidden, device=device, dtype=torch.bfloat16)
        w_norm2 = torch.ones(hidden, device=device, dtype=torch.bfloat16)
        w_q = _init_w(h_q * d, hidden)
        w_k = _init_w(h_kv * d, hidden)
        w_v = _init_w(h_kv * d, hidden)
        w_o = _init_w(hidden, h_q * d)
        w_gate = _init_w(mlp, hidden)
        w_up = _init_w(mlp, hidden)
        w_down = _init_w(hidden, mlp)

        return cls(
            hidden=hidden,
            mlp=mlp,
            h_q=h_q,
            h_kv=h_kv,
            d=d,
            w_norm1=w_norm1,
            w_norm2=w_norm2,
            w_q=w_q,
            w_k=w_k,
            w_v=w_v,
            w_o=w_o,
            w_gate=w_gate,
            w_up=w_up,
            w_down=w_down,
        )

    def to(self, device: torch.device) -> "RawBlockWeights":
        return RawBlockWeights(
            hidden=self.hidden,
            mlp=self.mlp,
            h_q=self.h_q,
            h_kv=self.h_kv,
            d=self.d,
            w_norm1=self.w_norm1.to(device),
            w_norm2=self.w_norm2.to(device),
            w_q=self.w_q.to(device),
            w_k=self.w_k.to(device),
            w_v=self.w_v.to(device),
            w_o=self.w_o.to(device),
            w_gate=self.w_gate.to(device),
            w_up=self.w_up.to(device),
            w_down=self.w_down.to(device),
        )


@dataclass
class RawLoRAAdapters:
    """Low-rank r=32 adapter weights for all 7 Transformer block projections."""

    rank: int
    alpha: float
    pairs: dict[str, tuple[torch.Tensor, torch.Tensor]]

    @property
    def scaling(self) -> float:
        return self.alpha / float(self.rank)

    @classmethod
    def create(cls, raw: RawBlockWeights, rank: int, alpha: float, device: torch.device, seed: int = 20261129) -> "RawLoRAAdapters":
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed)
        specs = {
            "q": (raw.h_q * raw.d, raw.hidden),
            "k": (raw.h_kv * raw.d, raw.hidden),
            "v": (raw.h_kv * raw.d, raw.hidden),
            "o": (raw.hidden, raw.h_q * raw.d),
            "gate": (raw.mlp, raw.hidden),
            "up": (raw.mlp, raw.hidden),
            "down": (raw.hidden, raw.mlp),
        }
        pairs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for name, (out_f, in_f) in specs.items():
            a = (torch.randn(rank, in_f, generator=gen, dtype=torch.float32) * (1.0 / math.sqrt(in_f))).to(
                device=device, dtype=torch.bfloat16
            )
            # Non-zero small B ensures dA and adapter dX are non-trivial on step 0 for strict parity checks
            b = (torch.randn(out_f, rank, generator=gen, dtype=torch.float32) * 0.02).to(
                device=device, dtype=torch.bfloat16
            )
            pairs[name] = (a, b)
        return cls(rank=rank, alpha=alpha, pairs=pairs)

    def clone_trainable(self) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        out: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for k, (a, b) in self.pairs.items():
            out[k] = (a.detach().clone().requires_grad_(True), b.detach().clone().requires_grad_(True))
        return out


def run_fp32_block_ref(
    x: torch.Tensor,
    raw: RawBlockWeights,
    cos: torch.Tensor,
    sin: torch.Tensor,
    is_causal: bool,
    kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    lora: RawLoRAAdapters | None = None,
) -> torch.Tensor:
    """Exact IEEE FP32 Transformer block reference (supports prefill, DiT, KV-decode, and LoRA)."""
    bsz, s_q, hidden = x.shape
    xf = x.float()
    wn1 = raw.w_norm1.float()
    wn2 = raw.w_norm2.float()

    def _lin(inp: torch.Tensor, w: torch.Tensor, tag: str) -> torch.Tensor:
        y = F.linear(inp, w.float())
        if lora is not None:
            a, b = lora.pairs[tag]
            y = y + F.linear(F.linear(inp, a.float()), b.float()) * lora.scaling
        return y

    rstd1 = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    h1 = xf * rstd1 * wn1

    q = _lin(h1, raw.w_q, "q").view(bsz, s_q, raw.h_q, raw.d).transpose(1, 2)
    k = _lin(h1, raw.w_k, "k").view(bsz, s_q, raw.h_kv, raw.d).transpose(1, 2)
    v = _lin(h1, raw.w_v, "v").view(bsz, s_q, raw.h_kv, raw.d).transpose(1, 2)

    q_rot = eager_rope(q, cos.float(), sin.float())
    k_rot = eager_rope(k, cos.float(), sin.float())

    if kv_cache is not None:
        k_Full = kv_cache[0].float().clone()
        v_Full = kv_cache[1].float().clone()
        s_kv = k_Full.shape[2]
        k_Full[:, :, s_kv - s_q : s_kv, :] = k_rot
        v_Full[:, :, s_kv - s_q : s_kv, :] = v
        attn = fp32_sdpa_reference(q_rot, k_Full, v_Full, is_causal=is_causal)
    else:
        attn = fp32_sdpa_reference(q_rot, k_rot, v, is_causal=is_causal)

    attn_flat = attn.transpose(1, 2).contiguous().view(bsz, s_q, hidden)
    res = xf + _lin(attn_flat, raw.w_o, "o")

    rstd2 = torch.rsqrt(res.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    h2 = res * rstd2 * wn2
    gate = _lin(h2, raw.w_gate, "gate")
    up = _lin(h2, raw.w_up, "up")
    mlp_act = F.silu(gate) * up
    out = res + _lin(mlp_act, raw.w_down, "down")
    return out


# ============================================================================
# Inference Block Runner (S0 .. S5b)
# ============================================================================

INFERENCE_RUNG_SPECS: dict[str, tuple[str, str, bool]] = {
    # rung_name: (linear_kind, attn_kind, fused_primitives)
    "S0_stock_bf16": ("stock", "stock", False),
    "S1_bf16_tc": ("bf16_tc", "stock", False),
    "S2a_bf16_sdpa_cutlass": ("bf16_tc", "cutlass_microscaled", False),
    "S2b_bf16_sdpa_flash": ("bf16_tc", "flash", False),
    "S3_sage_sm75": ("bf16_tc", "sage", False),
    "S4_woven_bf16": ("bf16_tc", "sage", True),
    "S5a_fp8_w8a16": ("fp8_w8a16", "sage", True),
    "S5b_mxfp4_hmma": ("mxfp4_hmma", "sage", True),
    "S5b_mxfp4_imma": ("mxfp4_imma", "sage", True),
    # Regime-routed decode variants (S_q <= 128 -> bf16_sdpa flash, avoiding full-KV Sage re-quantization)
    "S4_decode_flash": ("bf16_tc", "flash", True),
    "S5a_decode_flash": ("fp8_w8a16", "flash", True),
    "S5b_hmma_decode_flash": ("mxfp4_hmma", "flash", True),
    "S5b_imma_decode_flash": ("mxfp4_imma", "flash", True),
}


class InferenceBlockRunner:
    """Compiled/packed single-block runner for inference rungs S0..S5b."""

    def __init__(self, raw: RawBlockWeights, rung: str, device: torch.device) -> None:
        if rung not in INFERENCE_RUNG_SPECS:
            raise ValueError(f"Unknown inference rung: {rung}")
        lin_kind, attn_kind, fused_prims = INFERENCE_RUNG_SPECS[rung]
        self.rung = rung
        self.lin_kind = lin_kind
        self.attn_kind = attn_kind
        self.fused_prims = fused_prims
        self.hidden = raw.hidden
        self.mlp = raw.mlp
        self.h_q = raw.h_q
        self.h_kv = raw.h_kv
        self.d = raw.d

        self.w_norm1 = raw.w_norm1.to(device).contiguous()
        self.w_norm2 = raw.w_norm2.to(device).contiguous()

        weight_map = {
            "q": raw.w_q.to(device),
            "k": raw.w_k.to(device),
            "v": raw.w_v.to(device),
            "o": raw.w_o.to(device),
            "gate": raw.w_gate.to(device),
            "up": raw.w_up.to(device),
            "down": raw.w_down.to(device),
        }

        self._proj_objs: dict[str, Any] = {}
        self._proj_fns: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {}

        if lin_kind == "stock":
            for k, w in weight_map.items():
                wc = w.contiguous()
                self._proj_objs[k] = wc
                self._proj_fns[k] = lambda x, _w=wc: F.linear(x, _w)
        elif lin_kind == "bf16_tc":
            from carbons_kernels.bf16_tc import prepack_bf16_weight, turing_bf16_gemm_prepacked_b

            for k, w in weight_map.items():
                packed = prepack_bf16_weight(w, mode="rowcol_cublas", include_bwd=False)
                self._proj_objs[k] = packed

                def _make_bf16_fn(_p):
                    def _run(x: torch.Tensor) -> torch.Tensor:
                        orig = x.shape
                        y2d = turing_bf16_gemm_prepacked_b(x.reshape(-1, orig[-1]), _p, True, "bf16")
                        return y2d.view(*orig[:-1], _p.n_out)

                    return _run

                self._proj_fns[k] = _make_bf16_fn(packed)
        elif lin_kind == "fp8_w8a16":
            from carbons_kernels.fp8_tc import TuringFP8Linear, quantize_fp8_per_channel

            for k, w in weight_map.items():
                wq, sw = quantize_fp8_per_channel(w, fp8_dtype=torch.float8_e4m3fn, dim=1)
                mod = TuringFP8Linear(
                    in_features=w.shape[1],
                    out_features=w.shape[0],
                    weight_fp8=wq,
                    weight_scale=sw,
                    bias=None,
                    scale_granularity="per_channel",
                    act_quant="none",
                    mode="auto",
                    out_dtype="bf16",
                )
                self._proj_objs[k] = mod
                self._proj_fns[k] = mod
        elif lin_kind in ("mxfp4_hmma", "mxfp4_imma"):
            from carbons_kernels.mxfp4_tc import TuringMXFP4Linear

            mx_mode = "hmma" if lin_kind == "mxfp4_hmma" else "imma"
            for k, w in weight_map.items():
                mod = TuringMXFP4Linear.from_weight(w, fmt="mxfp4", mode=mx_mode)
                self._proj_objs[k] = mod
                self._proj_fns[k] = lambda x, _m=mod: _m(x, out_dtype="bf16")
        else:  # pragma: no cover
            raise ValueError(f"Unsupported linear_kind: {lin_kind}")

        if fused_prims:
            from carbons_kernels.bf16_sdpa import turing_bf16_rmsnorm, turing_bf16_rope, turing_bf16_swiglu

            self._rmsnorm = turing_bf16_rmsnorm
            self._rope = turing_bf16_rope
            self._swiglu = turing_bf16_swiglu
        else:
            self._rmsnorm = eager_rmsnorm
            self._rope = eager_rope
            self._swiglu = eager_swiglu

        if attn_kind == "stock":
            self._attn = lambda q, k, v, causal: F.scaled_dot_product_attention(
                q, k, v, is_causal=causal, enable_gqa=(q.shape[1] != k.shape[1])
            )
        elif attn_kind == "cutlass_microscaled":
            from carbons_kernels.bf16_sdpa import turing_bf16_sdpa

            self._attn = lambda q, k, v, causal: turing_bf16_sdpa(q, k, v, is_causal=causal, mode="cutlass_microscaled")
        elif attn_kind == "flash":
            from carbons_kernels.bf16_sdpa import turing_bf16_sdpa

            self._attn = lambda q, k, v, causal: turing_bf16_sdpa(q, k, v, is_causal=causal, mode="flash")
        elif attn_kind == "sage":
            from carbons_kernels.sage_sm75 import turing_sage_attention

            self._attn = lambda q, k, v, causal: turing_sage_attention(q, k, v, is_causal=causal, smooth_k=True)
        else:  # pragma: no cover
            raise ValueError(f"Unsupported attn_kind: {attn_kind}")

    @property
    def weight_vram_mib(self) -> float:
        nbytes = _tensor_bytes(self.w_norm1) + _tensor_bytes(self.w_norm2) + _tensor_bytes(self._proj_objs)
        return nbytes / (1024.0 * 1024.0)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        is_causal: bool,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        bsz, s_q, hidden = x.shape
        h1 = self._rmsnorm(x, self.w_norm1, 1e-6)

        q = self._proj_fns["q"](h1).view(bsz, s_q, self.h_q, self.d).transpose(1, 2)
        k = self._proj_fns["k"](h1).view(bsz, s_q, self.h_kv, self.d).transpose(1, 2)
        v = self._proj_fns["v"](h1).view(bsz, s_q, self.h_kv, self.d).transpose(1, 2)

        q_rot = self._rope(q, cos, sin)
        k_rot = self._rope(k, cos, sin)

        if kv_cache is not None:
            k_cache, v_cache = kv_cache
            s_kv = k_cache.shape[2]
            k_cache[:, :, s_kv - s_q : s_kv, :] = k_rot
            v_cache[:, :, s_kv - s_q : s_kv, :] = v
            attn_out = self._attn(q_rot, k_cache, v_cache, is_causal)
        else:
            attn_out = self._attn(q_rot, k_rot, v, is_causal)

        attn_flat = attn_out.transpose(1, 2).contiguous().view(bsz, s_q, hidden)
        res = x + self._proj_fns["o"](attn_flat)

        h2 = self._rmsnorm(res, self.w_norm2, 1e-6)
        gate = self._proj_fns["gate"](h2)
        up = self._proj_fns["up"](h2)
        mlp_act = self._swiglu(gate, up)
        return res + self._proj_fns["down"](mlp_act)

    def measure_breakdown(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        is_causal: bool,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        warmup: int = 5,
        samples: int = 15,
    ) -> InferenceBreakdown:
        if not torch.cuda.is_available():
            return InferenceBreakdown(0.0, 0.0, 0.0, 0.0, 0.0)

        bsz, s_q, hidden = x.shape

        def _run_instrumented() -> list[tuple[str, torch.cuda.Event, torch.cuda.Event]]:
            evs: list[tuple[str, torch.cuda.Event, torch.cuda.Event]] = []

            def _rec(bucket: str, fn: Callable[[], Any]) -> Any:
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e0.record()
                res_val = fn()
                e1.record()
                evs.append((bucket, e0, e1))
                return res_val

            h1 = _rec("prims", lambda: self._rmsnorm(x, self.w_norm1, 1e-6))
            q_lin = _rec("linears", lambda: self._proj_fns["q"](h1))
            k_lin = _rec("linears", lambda: self._proj_fns["k"](h1))
            v_lin = _rec("linears", lambda: self._proj_fns["v"](h1))

            def _prep_qkv():
                qv = q_lin.view(bsz, s_q, self.h_q, self.d).transpose(1, 2)
                kv = k_lin.view(bsz, s_q, self.h_kv, self.d).transpose(1, 2)
                vv = v_lin.view(bsz, s_q, self.h_kv, self.d).transpose(1, 2)
                return qv, kv, vv

            q, k, v = _rec("glue", _prep_qkv)
            q_rot = _rec("prims", lambda: self._rope(q, cos, sin))
            k_rot = _rec("prims", lambda: self._rope(k, cos, sin))

            if kv_cache is not None:
                k_cache, v_cache = kv_cache
                s_kv = k_cache.shape[2]

                def _write_kv():
                    k_cache[:, :, s_kv - s_q : s_kv, :] = k_rot
                    v_cache[:, :, s_kv - s_q : s_kv, :] = v

                _rec("glue", _write_kv)
                attn_out = _rec("attn", lambda: self._attn(q_rot, k_cache, v_cache, is_causal))
            else:
                attn_out = _rec("attn", lambda: self._attn(q_rot, k_rot, v, is_causal))

            attn_flat = _rec("glue", lambda: attn_out.transpose(1, 2).contiguous().view(bsz, s_q, hidden))
            o_out = _rec("linears", lambda: self._proj_fns["o"](attn_flat))
            res = _rec("glue", lambda: x + o_out)

            h2 = _rec("prims", lambda: self._rmsnorm(res, self.w_norm2, 1e-6))
            gate = _rec("linears", lambda: self._proj_fns["gate"](h2))
            up = _rec("linears", lambda: self._proj_fns["up"](h2))
            mlp_act = _rec("prims", lambda: self._swiglu(gate, up))
            down_out = _rec("linears", lambda: self._proj_fns["down"](mlp_act))
            _ = _rec("glue", lambda: res + down_out)
            return evs

        for _ in range(warmup):
            _run_instrumented()
        torch.cuda.synchronize()

        bucket_samples: dict[str, list[float]] = {"linears": [], "attn": [], "prims": [], "glue": []}
        for _ in range(samples):
            evs = _run_instrumented()
            torch.cuda.synchronize()
            totals = {"linears": 0.0, "attn": 0.0, "prims": 0.0, "glue": 0.0}
            for b_name, e0, e1 in evs:
                totals[b_name] += float(e0.elapsed_time(e1))
            for b_name, val in totals.items():
                bucket_samples[b_name].append(val)

        lin_ms = float(statistics.median(bucket_samples["linears"]))
        att_ms = float(statistics.median(bucket_samples["attn"]))
        prm_ms = float(statistics.median(bucket_samples["prims"]))
        glu_ms = float(statistics.median(bucket_samples["glue"]))
        return InferenceBreakdown(
            linears_ms=lin_ms,
            attention_ms=att_ms,
            primitives_ms=prm_ms,
            glue_ms=glu_ms,
            sum_ms=lin_ms + att_ms + prm_ms + glu_ms,
        )


# ============================================================================
# LoRA Fine-Tuning Block Runner (L0 .. L4 + Hybrid Sage-Fwd/Cutlass-Bwd)
# ============================================================================


class HybridSageCutlassBwdSDPAFunction(torch.autograd.Function):
    """L3 Hybrid SDPA: `sage_sm75` INT8/FP16 forward paired with exact `bf16_sdpa(cutlass_microscaled)` backward.

    Note: `sm75_sage_attn_fwd` is an inference kernel that discards `(m_row, l_row)` instead of writing `LSE`.
    Because PyTorch's `_scaled_dot_product_efficient_attention_backward` requires `(out_fp16, logsumexp)`,
    `backward()` rematerializes `cutlass_microscaled` forward on the saved `(q, k, v)` tensors to compute exact
    `2^E`-scaled `(dQ, dK, dV)`.
    """

    @staticmethod
    def forward(ctx, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, is_causal: bool) -> torch.Tensor:
        from carbons_kernels.sage_sm75 import turing_sage_attention

        ctx.save_for_backward(q, k, v)
        ctx.is_causal = is_causal
        return turing_sage_attention(q, k, v, is_causal=is_causal, smooth_k=True)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        from carbons_kernels.bf16_sdpa import cutlass_microscaled_bf16_sdpa

        q, k, v = ctx.saved_tensors
        with torch.enable_grad():
            q_req = q.detach().requires_grad_(ctx.needs_input_grad[0])
            k_req = k.detach().requires_grad_(ctx.needs_input_grad[1])
            v_req = v.detach().requires_grad_(ctx.needs_input_grad[2])
            out_exact = cutlass_microscaled_bf16_sdpa(q_req, k_req, v_req, is_causal=ctx.is_causal)
            req_list = [t for t in (q_req, k_req, v_req) if t.requires_grad]
            grads = torch.autograd.grad(
                outputs=out_exact,
                inputs=req_list,
                grad_outputs=grad_output,
                retain_graph=False,
            )
        it = iter(grads)
        dq = next(it) if ctx.needs_input_grad[0] else None
        dk = next(it) if ctx.needs_input_grad[1] else None
        dv = next(it) if ctx.needs_input_grad[2] else None
        return dq, dk, dv, None


class _AutogradOpTimer(torch.autograd.Function):
    """CUDA-event forward + backward op timer used strictly in the separate breakdown pass."""

    @staticmethod
    def forward(ctx, recorder: list, fwd_bucket: str, bwd_bucket: str, fn: Callable, *tensors: torch.Tensor):
        detached = tuple(t.detach().requires_grad_(t.requires_grad) for t in tensors)
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        with torch.enable_grad():
            out = fn(*detached)
        e1.record()
        recorder.append((fwd_bucket, e0, e1))
        ctx.recorder = recorder
        ctx.bwd_bucket = bwd_bucket
        ctx.detached = detached
        ctx.out = out
        ctx.num_tensors = len(detached)
        return out.detach()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        req_idx = [i for i, t in enumerate(ctx.detached) if t.requires_grad]
        req_tensors = tuple(ctx.detached[i] for i in req_idx)
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        if req_tensors:
            grads = torch.autograd.grad(
                outputs=ctx.out,
                inputs=req_tensors,
                grad_outputs=grad_output,
                retain_graph=False,
                allow_unused=True,
            )
        else:
            grads = ()
        e1.record()
        ctx.recorder.append((ctx.bwd_bucket, e0, e1))
        ctx.out = None
        ctx.detached = None
        full: list[torch.Tensor | None] = [None] * ctx.num_tensors
        for idx, g in zip(req_idx, grads):
            full[idx] = g
        return (None, None, None, None, *full)


LORA_RUNG_SPECS: dict[str, tuple[str, str, bool, str]] = {
    # rung_name: (base_linear_kind, attn_kind, fused_primitives, lora_kind)
    "L0_stock_bf16": ("stock", "stock", False, "eager"),
    "L1_bf16_tc_stock_sdpa": ("bf16_tc", "stock", False, "eager"),
    "L2a_bf16_sdpa_cutlass": ("bf16_tc", "cutlass_microscaled", True, "eager"),
    "L2b_bf16_sdpa_flash": ("bf16_tc", "flash", True, "eager"),
    "L3_hybrid_sage_cutlass_bwd": ("bf16_tc", "hybrid_sage_cutlass", True, "eager"),
    "L4_fp8_w8a16_cutlass": ("fp8_w8a16", "cutlass_microscaled", True, "eager"),
    "L2c_cutlass_tc_lora_probe": ("bf16_tc", "cutlass_microscaled", True, "dynamic_tc"),
    "L2d_shared_lora": ("bf16_tc", "cutlass_microscaled", True, "shared_tc"),
    "L4b_fp8_shared_lora": ("fp8_w8a16", "cutlass_microscaled", True, "shared_tc"),
}


class LoRABlockRunner:
    """Single-block LoRA forward + backward runner for L0..L4."""

    def __init__(
        self,
        raw: RawBlockWeights,
        lora_init: RawLoRAAdapters,
        rung: str,
        device: torch.device,
    ) -> None:
        if rung not in LORA_RUNG_SPECS:
            raise ValueError(f"Unknown LoRA rung: {rung}")
        lin_kind, attn_kind, fused_prims, lora_kind = LORA_RUNG_SPECS[rung]
        self.rung = rung
        self.lin_kind = lin_kind
        self.attn_kind = attn_kind
        self.fused_prims = fused_prims
        self.lora_kind = lora_kind
        self.hidden = raw.hidden
        self.mlp = raw.mlp
        self.h_q = raw.h_q
        self.h_kv = raw.h_kv
        self.d = raw.d
        self.lora_scaling = lora_init.scaling

        self.w_norm1 = raw.w_norm1.to(device).detach().clone().requires_grad_(True)
        self.w_norm2 = raw.w_norm2.to(device).detach().clone().requires_grad_(True)
        self.lora_params = lora_init.clone_trainable()

        weight_map = {
            "q": raw.w_q.to(device),
            "k": raw.w_k.to(device),
            "v": raw.w_v.to(device),
            "o": raw.w_o.to(device),
            "gate": raw.w_gate.to(device),
            "up": raw.w_up.to(device),
            "down": raw.w_down.to(device),
        }

        self._base_objs: dict[str, Any] = {}
        self._base_fns: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {}

        if lin_kind == "stock":
            for k, w in weight_map.items():
                wc = w.detach().contiguous()
                self._base_objs[k] = wc
                self._base_fns[k] = lambda x, _w=wc: F.linear(x, _w)
        elif lin_kind == "bf16_tc":
            from carbons_kernels.bf16_tc import TuringBF16FrozenLinearFunction, prepack_bf16_weight

            for k, w in weight_map.items():
                packed = prepack_bf16_weight(w.detach(), mode="rowcol_cublas")
                self._base_objs[k] = packed
                self._base_fns[k] = lambda x, _p=packed: TuringBF16FrozenLinearFunction.apply(x, _p)
        elif lin_kind == "fp8_w8a16":
            from carbons_kernels.fp8_tc import TuringFP8Linear, quantize_fp8_per_channel

            for k, w in weight_map.items():
                wq, sw = quantize_fp8_per_channel(w.detach(), fp8_dtype=torch.float8_e4m3fn, dim=1)
                mod = TuringFP8Linear(
                    in_features=w.shape[1],
                    out_features=w.shape[0],
                    weight_fp8=wq,
                    weight_scale=sw,
                    bias=None,
                    scale_granularity="per_channel",
                    act_quant="none",
                    mode="auto",
                    out_dtype="bf16",
                )
                self._base_objs[k] = mod
                self._base_fns[k] = mod
        else:  # pragma: no cover
            raise ValueError(f"Unsupported LoRA base linear kind: {lin_kind}")

        self._fused_shared_lora_fn = None
        if lora_kind == "dynamic_tc":
            from carbons_kernels.bf16_tc import TuringBF16LinearFunction

            def _lora_op(x: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
                mid = TuringBF16LinearFunction.apply(x, a, None, "rowcol_cublas")
                return TuringBF16LinearFunction.apply(mid, b, None, "rowcol_cublas") * self.lora_scaling

            self._lora_op = _lora_op
        elif lora_kind == "shared_tc":
            from carbons_kernels.bf16_tc import TuringBF16FrozenLoRAFunction, turing_bf16_lora_adapter

            self._lora_op = lambda x, a, b: turing_bf16_lora_adapter(x, a, b, self.lora_scaling)
            if lin_kind == "bf16_tc":
                self._fused_shared_lora_fn = TuringBF16FrozenLoRAFunction.apply
        elif lora_kind == "eager":
            self._lora_op = lambda x, a, b: F.linear(F.linear(x, a), b) * self.lora_scaling
        else:  # pragma: no cover
            raise ValueError(f"Unsupported lora_kind: {lora_kind}")

        if fused_prims:
            from carbons_kernels.bf16_sdpa import turing_bf16_rmsnorm, turing_bf16_rope, turing_bf16_swiglu

            self._rmsnorm = turing_bf16_rmsnorm
            self._rope = turing_bf16_rope
            self._swiglu = turing_bf16_swiglu
        else:
            self._rmsnorm = eager_rmsnorm
            self._rope = eager_rope
            self._swiglu = eager_swiglu

        if attn_kind == "stock":
            self._attn = lambda q, k, v, causal: F.scaled_dot_product_attention(
                q, k, v, is_causal=causal, enable_gqa=(q.shape[1] != k.shape[1])
            )
        elif attn_kind == "cutlass_microscaled":
            from carbons_kernels.bf16_sdpa import turing_bf16_sdpa

            self._attn = lambda q, k, v, causal: turing_bf16_sdpa(q, k, v, is_causal=causal, mode="cutlass_microscaled")
        elif attn_kind == "flash":
            from carbons_kernels.bf16_sdpa import turing_bf16_sdpa

            self._attn = lambda q, k, v, causal: turing_bf16_sdpa(q, k, v, is_causal=causal, mode="flash")
        elif attn_kind == "hybrid_sage_cutlass":
            self._attn = lambda q, k, v, causal: HybridSageCutlassBwdSDPAFunction.apply(q, k, v, causal)
        else:  # pragma: no cover
            raise ValueError(f"Unsupported LoRA attn_kind: {attn_kind}")

    @property
    def weight_vram_mib(self) -> float:
        nbytes = (
            _tensor_bytes(self.w_norm1)
            + _tensor_bytes(self.w_norm2)
            + _tensor_bytes(self._base_objs)
            + _tensor_bytes(self.lora_params)
        )
        return nbytes / (1024.0 * 1024.0)

    def zero_grads(self) -> None:
        self.w_norm1.grad = None
        self.w_norm2.grad = None
        for a, b in self.lora_params.values():
            a.grad = None
            b.grad = None

    def forward_block(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        is_causal: bool = True,
        recorder: list | None = None,
    ) -> torch.Tensor:
        bsz, s_q, hidden = x.shape

        def _op(fwd_b: str, bwd_b: str, fn: Callable, *tensors: torch.Tensor) -> torch.Tensor:
            if recorder is None:
                return fn(*tensors)
            return _AutogradOpTimer.apply(recorder, fwd_b, bwd_b, fn, *tensors)

        def _proj(tag: str, inp: torch.Tensor) -> torch.Tensor:
            a, b = self.lora_params[tag]
            if self._fused_shared_lora_fn is not None and recorder is None:
                return self._fused_shared_lora_fn(inp, self._base_objs[tag], a, b, self.lora_scaling)
            y_base = _op("linear", "linear", self._base_fns[tag], inp)
            y_lora = _op("lora", "lora", self._lora_op, inp, a, b)
            return _op("glue", "glue", lambda u, v: u + v, y_base, y_lora)

        h1 = _op("norms_mlp", "norms_mlp", lambda t, w: self._rmsnorm(t, w, 1e-6), x, self.w_norm1)

        q_lin = _proj("q", h1)
        k_lin = _proj("k", h1)
        v_lin = _proj("v", h1)

        q = _op("glue", "glue", lambda t: t.view(bsz, s_q, self.h_q, self.d).transpose(1, 2), q_lin)
        k = _op("glue", "glue", lambda t: t.view(bsz, s_q, self.h_kv, self.d).transpose(1, 2), k_lin)
        v = _op("glue", "glue", lambda t: t.view(bsz, s_q, self.h_kv, self.d).transpose(1, 2), v_lin)

        q_rot = _op("norms_mlp", "norms_mlp", lambda t: self._rope(t, cos, sin), q)
        k_rot = _op("norms_mlp", "norms_mlp", lambda t: self._rope(t, cos, sin), k)

        attn_out = _op("attn_fwd", "attn_bwd", lambda q_, k_, v_: self._attn(q_, k_, v_, is_causal), q_rot, k_rot, v)
        attn_flat = _op("glue", "glue", lambda t: t.transpose(1, 2).contiguous().view(bsz, s_q, hidden), attn_out)

        o_out = _proj("o", attn_flat)
        res = _op("glue", "glue", lambda u, v_: u + v_, x, o_out)

        h2 = _op("norms_mlp", "norms_mlp", lambda t, w: self._rmsnorm(t, w, 1e-6), res, self.w_norm2)
        gate = _proj("gate", h2)
        up = _proj("up", h2)
        mlp_act = _op("norms_mlp", "norms_mlp", self._swiglu, gate, up)
        down_out = _proj("down", mlp_act)
        return _op("glue", "glue", lambda u, v_: u + v_, res, down_out)

    def run_fwd_bwd(
        self,
        x_leaf: torch.Tensor,
        dy: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        is_causal: bool = True,
    ) -> torch.Tensor:
        self.zero_grads()
        x_leaf.grad = None
        out = self.forward_block(x_leaf, cos, sin, is_causal=is_causal, recorder=None)
        out.backward(dy)
        return out

    def measure_breakdown(
        self,
        x_leaf: torch.Tensor,
        dy: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        is_causal: bool = True,
        warmup: int = 5,
        samples: int = 15,
    ) -> LoRABreakdown:
        if not torch.cuda.is_available():
            return LoRABreakdown(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

        def _step() -> list[tuple[str, torch.cuda.Event, torch.cuda.Event]]:
            rec: list[tuple[str, torch.cuda.Event, torch.cuda.Event]] = []
            self.zero_grads()
            x_leaf.grad = None
            out = self.forward_block(x_leaf, cos, sin, is_causal=is_causal, recorder=rec)
            out.backward(dy)
            return rec

        for _ in range(warmup):
            _step()
        torch.cuda.synchronize()

        keys = ("linear", "attn_fwd", "attn_bwd", "norms_mlp", "lora", "glue")
        bucket_samples: dict[str, list[float]] = {k: [] for k in keys}
        for _ in range(samples):
            rec = _step()
            torch.cuda.synchronize()
            totals = {k: 0.0 for k in keys}
            for name, e0, e1 in rec:
                totals[name] += float(e0.elapsed_time(e1))
            for k in keys:
                bucket_samples[k].append(totals[k])

        lin_ms = float(statistics.median(bucket_samples["linear"]))
        af_ms = float(statistics.median(bucket_samples["attn_fwd"]))
        ab_ms = float(statistics.median(bucket_samples["attn_bwd"]))
        nm_ms = float(statistics.median(bucket_samples["norms_mlp"]))
        lo_ms = float(statistics.median(bucket_samples["lora"]))
        gl_ms = float(statistics.median(bucket_samples["glue"]))
        return LoRABreakdown(
            linear_fwd_bwd_ms=lin_ms,
            attn_fwd_ms=af_ms,
            attn_bwd_ms=ab_ms,
            norms_mlp_rope_ms=nm_ms,
            lora_ops_ms=lo_ms,
            glue_ms=gl_ms,
            sum_ms=lin_ms + af_ms + ab_ms + nm_ms + lo_ms + gl_ms,
        )


# ============================================================================
# Suite Orchestration
# ============================================================================


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_inference_shape(
    workload: str,
    shape_tag: str,
    raw_cpu: RawBlockWeights,
    bsz: int,
    s_q: int,
    s_kv: int,
    is_causal: bool,
    use_kv_cache: bool,
    rungs: list[str],
    device: torch.device,
    warmup: int,
    samples: int,
    run_breakdown: bool = True,
) -> list[InferenceRow]:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(20261130 + bsz * 31 + s_q * 7 + raw_cpu.hidden)
    x = torch.randn(bsz, s_q, raw_cpu.hidden, generator=gen, dtype=torch.bfloat16).to(device)
    angles = torch.randn(s_kv, raw_cpu.d, generator=gen, dtype=torch.float32).to(device)
    cos_all = torch.cos(angles).to(torch.bfloat16).contiguous()
    sin_all = torch.sin(angles).to(torch.bfloat16).contiguous()

    if use_kv_cache:
        cos_step = cos_all[s_kv - s_q : s_kv, :].contiguous()
        sin_step = sin_all[s_kv - s_q : s_kv, :].contiguous()
        k_cache_base = torch.randn(bsz, raw_cpu.h_kv, s_kv, raw_cpu.d, generator=gen, dtype=torch.bfloat16).to(device)
        v_cache_base = torch.randn(bsz, raw_cpu.h_kv, s_kv, raw_cpu.d, generator=gen, dtype=torch.bfloat16).to(device)
    else:
        cos_step = cos_all
        sin_step = sin_all
        k_cache_base = None
        v_cache_base = None

    with torch.no_grad():
        ref_kv = (k_cache_base.clone(), v_cache_base.clone()) if use_kv_cache else None
        ref_out = run_fp32_block_ref(x, raw_cpu.to(device), cos_step, sin_step, is_causal=is_causal, kv_cache=ref_kv)
        del ref_kv
    _cleanup_cuda()

    # Build fast low-VRAM anchor when multiple rungs are tested so even OOM-prone S=8192 shapes keep paired ABBA
    anchor_rung = "S4_woven_bf16" if ("S4_woven_bf16" in rungs and len(rungs) > 1) else None
    anchor_runner = InferenceBlockRunner(raw_cpu, anchor_rung, device) if anchor_rung is not None else None
    anchor_kv = (k_cache_base.clone(), v_cache_base.clone()) if (anchor_runner and use_kv_cache) else None

    rows: list[InferenceRow] = []
    s0_ms: float | None = None
    prev_ms: float | None = None

    for rung in rungs:
        _cleanup_cuda()
        try:
            runner = InferenceBlockRunner(raw_cpu, rung, device) if rung != anchor_rung else anchor_runner
            assert runner is not None
            kv_run = (k_cache_base.clone(), v_cache_base.clone()) if use_kv_cache else None

            with torch.no_grad():
                out = runner.forward(x, cos_step, sin_step, is_causal=is_causal, kv_cache=kv_run)
                parity = compute_stack_parity(out, ref_out)
                del out

                act_vram = _measure_peak_vram_mib(
                    lambda: runner.forward(x, cos_step, sin_step, is_causal=is_causal, kv_cache=kv_run)
                )
                w_vram = runner.weight_vram_mib
                # KV cache persistent footprint is included in weight/persistent state when active
                kv_vram = (_tensor_bytes(kv_run) / (1024.0 * 1024.0)) if kv_run is not None else 0.0
                total_vram = w_vram + kv_vram + act_vram

                if anchor_runner is not None and rung != anchor_rung and torch.cuda.is_available():
                    # Cap sample count only if single call is huge (>120ms) to keep runtime crisp while >=20 elsewhere
                    abba = time_cuda_abba(
                        lambda: anchor_runner.forward(x, cos_step, sin_step, is_causal=is_causal, kv_cache=anchor_kv),
                        lambda: runner.forward(x, cos_step, sin_step, is_causal=is_causal, kv_cache=kv_run),
                        warmup=warmup,
                        samples=samples,
                    )
                    med_ms = abba.b_median_ms
                    anc_ms = abba.a_median_ms
                else:
                    med_ms = _time_single_cuda(
                        lambda: runner.forward(x, cos_step, sin_step, is_causal=is_causal, kv_cache=kv_run),
                        warmup=warmup,
                        samples=samples,
                    )
                    anc_ms = med_ms

                bd = (
                    runner.measure_breakdown(
                        x,
                        cos_step,
                        sin_step,
                        is_causal=is_causal,
                        kv_cache=kv_run,
                        warmup=max(2, warmup // 2),
                        samples=max(5, min(15, samples)),
                    )
                    if run_breakdown
                    else None
                )

            if rung == "S0_stock_bf16":
                s0_ms = med_ms
            sp_s0 = (s0_ms / med_ms) if (s0_ms is not None and med_ms > 0.0) else float("nan")
            sp_prev = (prev_ms / med_ms) if (prev_ms is not None and med_ms > 0.0) else 1.0
            prev_ms = med_ms

            rows.append(
                InferenceRow(
                    workload=workload,
                    shape_tag=shape_tag,
                    rung=rung,
                    status="OK",
                    median_ms=med_ms,
                    anchor_ms=anc_ms,
                    speedup_vs_s0=sp_s0,
                    speedup_vs_prev=sp_prev,
                    weight_vram_mib=w_vram + kv_vram,
                    act_peak_vram_mib=act_vram,
                    total_peak_vram_mib=total_vram,
                    non_finite=parity.non_finite,
                    cosine=parity.cosine,
                    rel_frob=parity.rel_frob,
                    max_abs=parity.max_abs,
                    breakdown=bd,
                )
            )
            if rung != anchor_rung:
                del runner
            del kv_run
        except torch.cuda.OutOfMemoryError:
            _cleanup_cuda()
            rows.append(
                InferenceRow(
                    workload=workload,
                    shape_tag=shape_tag,
                    rung=rung,
                    status="OOM",
                    median_ms=float("nan"),
                    anchor_ms=float("nan"),
                    speedup_vs_s0=float("nan"),
                    speedup_vs_prev=float("nan"),
                    weight_vram_mib=float("nan"),
                    act_peak_vram_mib=float("nan"),
                    total_peak_vram_mib=float("nan"),
                    non_finite=0,
                    cosine=float("nan"),
                    rel_frob=float("nan"),
                    max_abs=float("nan"),
                    breakdown=None,
                )
            )

    del anchor_runner, anchor_kv, ref_out, x, cos_all, sin_all, k_cache_base, v_cache_base
    _cleanup_cuda()
    return rows


def run_lora_shape(
    workload: str,
    shape_tag: str,
    raw_cpu: RawBlockWeights,
    bsz: int,
    seq_len: int,
    rank: int,
    alpha: float,
    rungs: list[str],
    device: torch.device,
    warmup: int,
    samples: int,
    inject_8e4_outliers: bool = True,
    run_breakdown: bool = True,
) -> list[LoRARow]:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(20261201 + seq_len)
    x0 = torch.randn(bsz, seq_len, raw_cpu.hidden, generator=gen, dtype=torch.bfloat16).to(device)
    if inject_8e4_outliers and seq_len > 5:
        with torch.no_grad():
            n_out_ch = min(16, raw_cpu.hidden)
            x0[:, 5, :n_out_ch] = torch.tensor(8.0e4, device=device, dtype=torch.bfloat16)
            if seq_len > 37:
                x0[:, 37, :n_out_ch] = torch.tensor(-8.0e4, device=device, dtype=torch.bfloat16)

    dy = (torch.randn(bsz, seq_len, raw_cpu.hidden, generator=gen, dtype=torch.float32) * 0.1).to(
        device=device, dtype=torch.bfloat16
    )
    angles = torch.randn(seq_len, raw_cpu.d, generator=gen, dtype=torch.float32).to(device)
    cos = torch.cos(angles).to(torch.bfloat16).contiguous()
    sin = torch.sin(angles).to(torch.bfloat16).contiguous()

    lora_cpu = RawLoRAAdapters.create(raw_cpu, rank=rank, alpha=alpha, device=device)

    # Exact IEEE FP32 forward + backward reference
    raw_dev = raw_cpu.to(device)
    x_ref = x0.float().detach().requires_grad_(True)
    lora_ref_pairs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for k, (a, b) in lora_cpu.pairs.items():
        lora_ref_pairs[k] = (
            a.float().detach().requires_grad_(True),
            b.float().detach().requires_grad_(True),
        )
    lora_ref = RawLoRAAdapters(rank=rank, alpha=alpha, pairs=lora_ref_pairs)
    out_ref = run_fp32_block_ref(x_ref, raw_dev, cos, sin, is_causal=True, kv_cache=None, lora=lora_ref)
    out_ref.backward(dy.float())
    dx_ref = x_ref.grad.detach()
    dlora_ref_flat = torch.cat(
        [
            torch.cat([a.grad.detach().flatten(), b.grad.detach().flatten()])
            for _, (a, b) in sorted(lora_ref_pairs.items())
        ]
    )
    out_ref_det = out_ref.detach()
    del raw_dev, x_ref, lora_ref_pairs, lora_ref, out_ref
    _cleanup_cuda()

    anchor_rung = "L2a_bf16_sdpa_cutlass" if ("L2a_bf16_sdpa_cutlass" in rungs and len(rungs) > 1) else None
    anchor_runner = LoRABlockRunner(raw_cpu, lora_cpu, anchor_rung, device) if anchor_rung is not None else None
    x_anchor = x0.detach().clone().requires_grad_(True) if anchor_runner is not None else None

    rows: list[LoRARow] = []
    l0_ms: float | None = None

    for rung in rungs:
        _cleanup_cuda()
        runner = LoRABlockRunner(raw_cpu, lora_cpu, rung, device) if rung != anchor_rung else anchor_runner
        assert runner is not None
        x_leaf = x0.detach().clone().requires_grad_(True)

        out = runner.run_fwd_bwd(x_leaf, dy, cos, sin, is_causal=True)
        p_out = compute_stack_parity(out, out_ref_det)
        assert x_leaf.grad is not None
        p_dx = compute_stack_parity(x_leaf.grad, dx_ref)

        dlora_act_flat = torch.cat(
            [
                torch.cat([a.grad.detach().float().flatten(), b.grad.detach().float().flatten()])
                for _, (a, b) in sorted(runner.lora_params.items())
            ]
        )
        p_dlora = compute_stack_parity(dlora_act_flat, dlora_ref_flat)
        norm_grad_nf = int((~torch.isfinite(runner.w_norm1.grad.float())).sum().item()) + int(
            (~torch.isfinite(runner.w_norm2.grad.float())).sum().item()
        )
        grad_nf = p_dx.non_finite + p_dlora.non_finite + norm_grad_nf
        del out, dlora_act_flat

        act_vram = _measure_peak_vram_mib(lambda: runner.run_fwd_bwd(x_leaf, dy, cos, sin, is_causal=True))
        w_vram = runner.weight_vram_mib
        total_vram = w_vram + act_vram

        if anchor_runner is not None and rung != anchor_rung and torch.cuda.is_available():
            assert x_anchor is not None
            abba = time_cuda_abba(
                lambda: anchor_runner.run_fwd_bwd(x_anchor, dy, cos, sin, is_causal=True),
                lambda: runner.run_fwd_bwd(x_leaf, dy, cos, sin, is_causal=True),
                warmup=warmup,
                samples=samples,
            )
            med_ms = abba.b_median_ms
        else:
            med_ms = _time_single_cuda(
                lambda: runner.run_fwd_bwd(x_leaf, dy, cos, sin, is_causal=True),
                warmup=warmup,
                samples=samples,
            )

        bd = (
            runner.measure_breakdown(
                x_leaf,
                dy,
                cos,
                sin,
                is_causal=True,
                warmup=max(2, warmup // 2),
                samples=max(5, min(15, samples)),
            )
            if run_breakdown
            else None
        )

        if rung == "L0_stock_bf16":
            l0_ms = med_ms
        sp_l0 = (l0_ms / med_ms) if (l0_ms is not None and med_ms > 0.0) else float("nan")

        rows.append(
            LoRARow(
                workload=workload,
                shape_tag=shape_tag,
                rung=rung,
                status="OK",
                median_ms=med_ms,
                speedup_vs_l0=sp_l0,
                weight_vram_mib=w_vram,
                act_peak_vram_mib=act_vram,
                total_peak_vram_mib=total_vram,
                out_non_finite=p_out.non_finite,
                grad_non_finite=grad_nf,
                out_cosine=p_out.cosine,
                out_rel_frob=p_out.rel_frob,
                dx_cosine=p_dx.cosine,
                dx_rel_frob=p_dx.rel_frob,
                dlora_cosine=p_dlora.cosine,
                dlora_rel_frob=p_dlora.rel_frob,
                breakdown=bd,
            )
        )
        if rung != anchor_rung:
            del runner
        del x_leaf

    del anchor_runner, x_anchor, out_ref_det, dx_ref, dlora_ref_flat, lora_cpu, x0, dy, cos, sin
    _cleanup_cuda()
    return rows


def _print_inference_rows(title: str, rows: list[InferenceRow]) -> None:
    print(f"\n=== {title} ===")
    hdr = (
        f"{'Shape':22s} {'Rung':24s} | {'Med(ms)':>8s} {'vsS0':>6s} {'WtMiB':>6s} {'ActMiB':>7s} | "
        f"{'cos':>8s} {'rel_frob':>9s} {'NF':>2s} | {'Lin':>6s} {'Attn':>6s} {'Prim':>6s} {'Glue':>6s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        if r.status != "OK":
            print(f"{r.shape_tag:22s} {r.rung:24s} | {'OOM':>8s} {'--':>6s} {'--':>6s} {'OOM':>7s} |")
            continue
        sp = f"{r.speedup_vs_s0:5.2f}x" if math.isfinite(r.speedup_vs_s0) else "   n/a"
        if r.breakdown is not None:
            bd_s = (
                f"{r.breakdown.linears_ms:6.2f} {r.breakdown.attention_ms:6.2f} "
                f"{r.breakdown.primitives_ms:6.2f} {r.breakdown.glue_ms:6.2f}"
            )
        else:
            bd_s = f"{'--':>6s} {'--':>6s} {'--':>6s} {'--':>6s}"
        print(
            f"{r.shape_tag:22s} {r.rung:24s} | {r.median_ms:8.3f} {sp:>6s} "
            f"{r.weight_vram_mib:6.0f} {r.act_peak_vram_mib:7.1f} | "
            f"{r.cosine:8.5f} {r.rel_frob:9.2e} {r.non_finite:2d} | {bd_s}"
        )


def _print_lora_rows(title: str, rows: list[LoRARow]) -> None:
    print(f"\n=== {title} ===")
    hdr = (
        f"{'Shape':16s} {'Rung':26s} | {'Med(ms)':>8s} {'vsL0':>6s} {'WtMiB':>6s} {'ActMiB':>7s} | "
        f"{'out_cos':>8s} {'dX_cos':>8s} {'dLoRA_rf':>9s} {'NF':>2s} | "
        f"{'LinFB':>6s} {'AttF':>5s} {'AttB':>6s} {'Prims':>6s} {'LoRA':>5s} {'Glue':>5s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        sp = f"{r.speedup_vs_l0:5.2f}x" if math.isfinite(r.speedup_vs_l0) else "   n/a"
        nf_tot = r.out_non_finite + r.grad_non_finite
        if r.breakdown is not None:
            b = r.breakdown
            bd_s = (
                f"{b.linear_fwd_bwd_ms:6.2f} {b.attn_fwd_ms:5.2f} {b.attn_bwd_ms:6.2f} "
                f"{b.norms_mlp_rope_ms:6.2f} {b.lora_ops_ms:5.2f} {b.glue_ms:5.2f}"
            )
        else:
            bd_s = ""
        print(
            f"{r.shape_tag:16s} {r.rung:26s} | {r.median_ms:8.3f} {sp:>6s} "
            f"{r.weight_vram_mib:6.0f} {r.act_peak_vram_mib:7.1f} | "
            f"{r.out_cosine:8.5f} {r.dx_cosine:8.5f} {r.dlora_rel_frob:9.2e} {nf_tot:2d} | {bd_s}"
        )


def prewarm_extensions() -> None:
    """Compile/load all 5 SM 7.5 extensions upfront so JIT build never pollutes timing or VRAM stats."""
    from carbons_kernels.bf16_sdpa import load_extension as load_sdpa
    from carbons_kernels.bf16_tc import load_extension as load_bf16
    from carbons_kernels.fp8_tc import load_extension as load_fp8
    from carbons_kernels.mxfp4_tc import load_extension as load_mxfp4
    from carbons_kernels.sage_sm75 import load_extension as load_sage

    load_bf16()
    load_fp8()
    load_mxfp4()
    load_sdpa()
    load_sage()


def run_benchmark_suite(
    *,
    stock_only: bool = False,
    workloads: tuple[str, ...] = ("dit", "llm", "lora"),
    samples: int = 25,
    warmup: int = 8,
    run_breakdown: bool = True,
    json_out: Path | None = None,
) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not stock_only and device.type == "cuda":
        prewarm_extensions()

    telemetry_start = query_gpu_telemetry() if device.type == "cuda" else {"device": "cpu"}
    print("=== GPU Telemetry (Start) ===")
    print(json.dumps(telemetry_start, indent=2))

    std_inf_rungs = (
        ["S0_stock_bf16"]
        if stock_only
        else [
            "S0_stock_bf16",
            "S1_bf16_tc",
            "S2a_bf16_sdpa_cutlass",
            "S2b_bf16_sdpa_flash",
            "S3_sage_sm75",
            "S4_woven_bf16",
            "S5a_fp8_w8a16",
            "S5b_mxfp4_hmma",
            "S5b_mxfp4_imma",
        ]
    )
    decode_inf_rungs = (
        ["S0_stock_bf16"]
        if stock_only
        else [
            *std_inf_rungs,
            "S4_decode_flash",
            "S5a_decode_flash",
            "S5b_hmma_decode_flash",
            "S5b_imma_decode_flash",
        ]
    )
    lora_rungs = (
        ["L0_stock_bf16"]
        if stock_only
        else [
            "L0_stock_bf16",
            "L1_bf16_tc_stock_sdpa",
            "L2a_bf16_sdpa_cutlass",
            "L2b_bf16_sdpa_flash",
            "L3_hybrid_sage_cutlass_bwd",
            "L4_fp8_w8a16_cutlass",
            "L2c_cutlass_tc_lora_probe",
            "L2d_shared_lora",
            "L4b_fp8_shared_lora",
        ]
    )

    dit_rows: list[InferenceRow] = []
    llm_rows: list[InferenceRow] = []
    lora_rows: list[LoRARow] = []

    cpu_dev = torch.device("cpu")

    if "dit" in workloads:
        for h_cnt, hidden, mlp, label in (
            (24, 3072, 12288, "H24_3072"),
            (32, 4096, 11008, "H32_4096"),
        ):
            raw_dit = RawBlockWeights.create(hidden=hidden, mlp=mlp, h_q=h_cnt, h_kv=h_cnt, d=128, device=cpu_dev)
            for s_len in (2048, 4096, 8192):
                eff_samples = min(samples, 20) if s_len >= 8192 else samples
                eff_warmup = min(warmup, 5) if s_len >= 8192 else warmup
                sub_rows = run_inference_shape(
                    workload="Workload_A_DiT",
                    shape_tag=f"{label}_S{s_len}",
                    raw_cpu=raw_dit,
                    bsz=1,
                    s_q=s_len,
                    s_kv=s_len,
                    is_causal=False,
                    use_kv_cache=False,
                    rungs=std_inf_rungs,
                    device=device,
                    warmup=eff_warmup,
                    samples=eff_samples,
                    run_breakdown=run_breakdown,
                )
                dit_rows.extend(sub_rows)
                _print_inference_rows(f"Workload A (DiT Non-Causal): {label} S={s_len}", sub_rows)
            del raw_dit

    if "llm" in workloads:
        raw_llm = RawBlockWeights.create(hidden=4096, mlp=11008, h_q=32, h_kv=8, d=128, device=cpu_dev)
        for s_len in (2048, 4096):
            sub_rows = run_inference_shape(
                workload="Workload_B_LLM_Prefill",
                shape_tag=f"Prefill_S{s_len}",
                raw_cpu=raw_llm,
                bsz=1,
                s_q=s_len,
                s_kv=s_len,
                is_causal=True,
                use_kv_cache=False,
                rungs=std_inf_rungs,
                device=device,
                warmup=warmup,
                samples=samples,
                run_breakdown=run_breakdown,
            )
            llm_rows.extend(sub_rows)
            _print_inference_rows(f"Workload B (LLM Causal Prefill GQA 32/8): S={s_len}", sub_rows)

        for m_batch in (1, 8, 32):
            sub_rows = run_inference_shape(
                workload="Workload_B_LLM_Decode",
                shape_tag=f"Decode_M{m_batch}_Skv2048",
                raw_cpu=raw_llm,
                bsz=m_batch,
                s_q=1,
                s_kv=2048,
                is_causal=False,
                use_kv_cache=True,
                rungs=decode_inf_rungs,
                device=device,
                warmup=warmup,
                samples=samples,
                run_breakdown=run_breakdown,
            )
            llm_rows.extend(sub_rows)
            _print_inference_rows(f"Workload B (LLM KV-Cached Decode GQA 32/8): M={m_batch}, S_kv=2048", sub_rows)
        del raw_llm

    if "lora" in workloads:
        raw_lora = RawBlockWeights.create(
            hidden=4096,
            mlp=11008,
            h_q=32,
            h_kv=8,
            d=128,
            device=cpu_dev,
        )
        sub_lora_2k = run_lora_shape(
            workload="Workload_C_LoRA",
            shape_tag="LoRA_S2048_r32",
            raw_cpu=raw_lora,
            bsz=1,
            seq_len=2048,
            rank=32,
            alpha=64.0,
            rungs=lora_rungs,
            device=device,
            warmup=warmup,
            samples=samples,
            inject_8e4_outliers=True,
            run_breakdown=run_breakdown,
        )
        lora_rows.extend(sub_lora_2k)
        _print_lora_rows("Workload C (LoRA Fwd+Bwd, S=2048, r=32, 8e4 Outliers)", sub_lora_2k)

        # Secondary S=4096 scaling check on L2a vs L3 to verify whether SageBwd conclusion holds at 2x context
        if not stock_only:
            sub_lora_4k = run_lora_shape(
                workload="Workload_C_LoRA_S4096_Check",
                shape_tag="LoRA_S4096_r32",
                raw_cpu=raw_lora,
                bsz=1,
                seq_len=4096,
                rank=32,
                alpha=64.0,
                rungs=[
                    "L2a_bf16_sdpa_cutlass",
                    "L3_hybrid_sage_cutlass_bwd",
                    "L4_fp8_w8a16_cutlass",
                    "L2c_cutlass_tc_lora_probe",
                    "L2d_shared_lora",
                    "L4b_fp8_shared_lora",
                ],
                device=device,
                warmup=max(4, warmup // 2),
                samples=min(20, samples),
                inject_8e4_outliers=True,
                run_breakdown=run_breakdown,
            )
            lora_rows.extend(sub_lora_4k)
            _print_lora_rows("Workload C Scaling Check (LoRA Fwd+Bwd, S=4096, r=32, 8e4 Outliers)", sub_lora_4k)
        del raw_lora

    telemetry_end = query_gpu_telemetry() if device.type == "cuda" else {"device": "cpu"}
    print("\n=== GPU Telemetry (End) ===")
    print(json.dumps(telemetry_end, indent=2))

    payload = {
        "stock_only": stock_only,
        "samples": samples,
        "warmup": warmup,
        "telemetry_start": telemetry_start,
        "telemetry_end": telemetry_end,
        "dit": [asdict(r) for r in dit_rows],
        "llm": [asdict(r) for r in llm_rows],
        "lora": [asdict(r) for r in lora_rows],
    }
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Carbon's Kernels End-to-End Transformer Block Stack Benchmark")
    parser.add_argument(
        "--stock-only",
        action="store_true",
        help="Run only stock PyTorch BF16 (S0 / L0) for cross-GPU comparison without compiling SM 7.5 extensions",
    )
    parser.add_argument(
        "--workloads",
        type=str,
        default="dit,llm,lora",
        help="Comma-separated subset of workloads to run: dit,llm,lora (default: dit,llm,lora)",
    )
    parser.add_argument("--samples", type=int, default=25, help="Paired ABBA sample count (default: 25)")
    parser.add_argument("--warmup", type=int, default=8, help="Warmup iterations per ABBA pair (default: 8)")
    parser.add_argument("--skip-breakdown", action="store_true", help="Skip separate CUDA-event component breakdown")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional output path for JSON benchmark report")
    args = parser.parse_args()

    w_list = tuple(w.strip().lower() for w in args.workloads.split(",") if w.strip())
    run_benchmark_suite(
        stock_only=args.stock_only,
        workloads=w_list,
        samples=args.samples,
        warmup=args.warmup,
        run_breakdown=not args.skip_breakdown,
        json_out=args.json_out,
    )


if __name__ == "__main__":
    main()
