"""Pass #4B paired ABBA CUDA-event benchmark suite for SM 7.5 MXFP8 GEMM & Zero-Sync Grouped FP8/MXFP8 MoE.

Benchmarks (default n=25 paired ABBA samples):
1. Standing Order #4 Micro-Experiments:
   - Standalone `turing_mxfp8_gemm` `mode='gemv'` vs `mode='hmma'` crossover across M in {1, 2, 4, 8}.
   - MoE Decode Kernel 2 head-to-head: deterministic multi-slot CTA reduction (`mode='decode_det'`, 2 launches)
     vs parallel `(grid_K, top_k, M)` + FP32 `atomicAdd` (`mode='decode_atomic'`) across M in {1, 2, 4, 8},
     plus Regime 1 (`decode`) vs Regime 2 (`prefill`) crossover check at M in {4, 8, 16}.
2. Standalone `turing_mxfp8_gemm` Paired ABBA (`M in {1, 4, 16, 64, 512, 2048}`):
   - Eager PyTorch UE8M0 dequant + `F.linear` vs `turing_mxfp8_gemm(mode='auto')` (0 unpacked weight HBM).
3. Top-K Grouped MoE Paired ABBA (`M in {1, 4, 16, 64, 512, 2048}`):
   - Inkling-2-Mini MXFP8 (`E=128, top_k=8, K=2304, N_inter=1152`, interleaved, softcapped SwiGLU 4.0/25.0):
     eager Python dequant + `F.linear` loop vs `turing_mxfp8_moe`.
   - Qwen3-30B-A3B Block-128 FP8 (`E=128, top_k=8, K=2048, N_inter=768`, split, SwiGLU):
     eager `turing_fp8_block128_gemm` loop vs `turing_fp8_block128_moe`.
   - Wide Block-128 FP8 (`E=128, top_k=8, K=4096, N_inter=1536`, split, SwiGLU):
     eager `turing_fp8_block128_gemm` loop vs `turing_fp8_block128_moe`.
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch
import torch.nn.functional as F

from carbons_kernels.common.bench_harness import time_cuda_abba
from carbons_kernels.fp8_tc import (
    decode_ue8m0_to_f32,
    quantize_fp8_block128,
    quantize_mxfp8,
    turing_fp8_block128_gemm,
    turing_fp8_block128_moe,
    turing_mxfp8_gemm,
    turing_mxfp8_moe,
)


@dataclass(frozen=True)
class MicroCrossoverRow:
    experiment: str
    shape_tag: str
    m: int
    a_label: str
    b_label: str
    a_ms: float
    b_ms: float
    b_over_a_x: float
    winner: str


@dataclass(frozen=True)
class MXFP8GemmBenchRow:
    shape_tag: str
    m: int
    n: int
    k: int
    eager_ms: float
    mxfp8_ms: float
    speedup_x: float
    gbs: float
    tflops: float
    eager_vram_delta_mib: float
    mxfp8_vram_delta_mib: float
    cos_fp32: float


@dataclass(frozen=True)
class MoEBenchRow:
    workload: str
    m: int
    e: int
    top_k: int
    k: int
    n_inter: int
    active_experts: int
    eager_ms: float
    fused_ms: float
    speedup_x: float
    eff_gbs: float
    eff_tflops: float
    eager_vram_delta_mib: float
    fused_vram_delta_mib: float
    cos_fp32: float


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _query_gpu_telemetry() -> str:
    try:
        return subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu,memory.used",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        ).stdout.strip()
    except Exception:
        return "nvidia-smi telemetry unavailable"


def _cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    na = torch.linalg.vector_norm(af).item()
    nb = torch.linalg.vector_norm(bf).item()
    if na == 0.0 and nb == 0.0:
        return 1.0
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(torch.dot(af, bf).item() / (na * nb))


def _measure_peak_vram_delta_mib(fn) -> float:
    _ = fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    out = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    del out
    return float(max(0, peak - base)) / (1024.0 * 1024.0)


def _make_mxfp8_experts(e_cnt: int, n_inter: int, k: int, device: torch.device) -> tuple[torch.Tensor, ...]:
    w13 = torch.empty((e_cnt, 2 * n_inter, k), device=device, dtype=torch.float8_e4m3fn)
    s13 = torch.empty((e_cnt, 2 * n_inter, (k + 31) // 32), device=device, dtype=torch.uint8)
    w2 = torch.empty((e_cnt, k, n_inter), device=device, dtype=torch.float8_e4m3fn)
    s2 = torch.empty((e_cnt, k, (n_inter + 31) // 32), device=device, dtype=torch.uint8)
    step = 16
    for e0 in range(0, e_cnt, step):
        e1 = min(e_cnt, e0 + step)
        c = e1 - e0
        q13, sc13 = quantize_mxfp8(torch.randn((c, 2 * n_inter, k), device=device) * (1.0 / (k**0.5)))
        w13[e0:e1].copy_(q13)
        s13[e0:e1].copy_(sc13)
        q2, sc2 = quantize_mxfp8(torch.randn((c, k, n_inter), device=device) * (1.0 / (n_inter**0.5)))
        w2[e0:e1].copy_(q2)
        s2[e0:e1].copy_(sc2)
    return w13, s13, w2, s2


def _make_block128_experts(e_cnt: int, n_inter: int, k: int, device: torch.device) -> tuple[torch.Tensor, ...]:
    nb13 = (2 * n_inter + 127) // 128
    kb13 = (k + 127) // 128
    kb2 = (k + 127) // 128
    nb2 = (n_inter + 127) // 128
    w13 = torch.empty((e_cnt, 2 * n_inter, k), device=device, dtype=torch.float8_e4m3fn)
    s13 = torch.empty((e_cnt, nb13, kb13), device=device, dtype=torch.float32)
    w2 = torch.empty((e_cnt, k, n_inter), device=device, dtype=torch.float8_e4m3fn)
    s2 = torch.empty((e_cnt, kb2, nb2), device=device, dtype=torch.float32)
    for e in range(e_cnt):
        q13, sc13 = quantize_fp8_block128(
            torch.randn((2 * n_inter, k), device=device) * (1.0 / (k**0.5)), block_m=128, block_k=128
        )
        w13[e].copy_(q13)
        s13[e].copy_(sc13)
        q2, sc2 = quantize_fp8_block128(
            torch.randn((k, n_inter), device=device) * (1.0 / (n_inter**0.5)), block_m=128, block_k=128
        )
        w2[e].copy_(q2)
        s2[e].copy_(sc2)
    return w13, s13, w2, s2


def _make_distinct_topk_ids(m: int, e_cnt: int, top_k: int, device: torch.device) -> torch.Tensor:
    # Realistic router scores -> distinct top_k experts per token
    logits = torch.randn((m, e_cnt), device=device, dtype=torch.float32)
    _, topk_ids = torch.topk(logits, k=top_k, dim=-1)
    return topk_ids.contiguous()


def _dequant_mxfp8_2d_f16(w_fp8: torch.Tensor, scale_ue8m0: torch.Tensor) -> torch.Tensor:
    raw = scale_ue8m0.to(torch.int32)
    s_f32 = (raw << 23).view(torch.float32)
    w_f32 = w_fp8.to(torch.float32).view(w_fp8.shape[0], scale_ue8m0.shape[1], 32)
    return (w_f32 * s_f32.unsqueeze(-1)).reshape(w_fp8.shape[0], w_fp8.shape[1]).to(torch.float16)


def _eager_mxfp8_moe(
    x: torch.Tensor,
    w13_fp8: torch.Tensor,
    s13_e8: torch.Tensor,
    w2_fp8: torch.Tensor,
    s2_e8: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    gate_softcap: float = 4.0,
    up_softcap: float = 25.0,
) -> torch.Tensor:
    num_experts = w13_fp8.shape[0]

    def _softcap_swiglu(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        gf = g.float()
        raw_g = gf
        uf = u.float()
        if gate_softcap > 0.0:
            gf = gate_softcap * torch.tanh(gf / gate_softcap)
        if up_softcap > 0.0:
            uf = up_softcap * torch.tanh(uf / up_softcap)
        return gf * torch.sigmoid(raw_g) * uf

    if x.shape[0] == 1:
        e_ids = topk_ids[0].tolist()
        e_ws = topk_weights[0].to(torch.float32)
        cur_x = x.to(torch.float16)
        acc = torch.zeros_like(x, dtype=torch.float32)
        for slot, e in enumerate(e_ids):
            if e < 0 or e >= num_experts:
                continue
            w13_f16 = _dequant_mxfp8_active_safe(w13_fp8[e], s13_e8[e])
            w13_out = F.linear(cur_x, w13_f16)
            h = _softcap_swiglu(w13_out[..., 0::2], w13_out[..., 1::2]).to(torch.float16)
            w2_f16 = _dequant_mxfp8_active_safe(w2_fp8[e], s2_e8[e])
            out = F.linear(h, w2_f16).to(torch.float32)
            acc.add_(out * e_ws[slot])
        return acc.to(x.dtype)

    final_h = torch.zeros_like(x, dtype=torch.float32)
    expert_mask = F.one_hot(topk_ids.clamp(0, num_experts), num_classes=num_experts + 1).permute(2, 1, 0)
    expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero().squeeze(-1).tolist()
    for e in expert_hit:
        if e >= num_experts:
            continue
        top_k_pos, token_idx = torch.where(expert_mask[e])
        cur_x = x[token_idx].to(torch.float16)
        w13_f16 = _dequant_mxfp8_active_safe(w13_fp8[e], s13_e8[e])
        w13_out = F.linear(cur_x, w13_f16)
        h = _softcap_swiglu(w13_out[..., 0::2], w13_out[..., 1::2]).to(torch.float16)
        w2_f16 = _dequant_mxfp8_active_safe(w2_fp8[e], s2_e8[e])
        out = F.linear(h, w2_f16).to(torch.float32)
        out = out * topk_weights[token_idx, top_k_pos, None].to(torch.float32)
        final_h.index_add_(0, token_idx, out)
    return final_h.to(x.dtype)


def _dequant_mxfp8_active_safe(w_fp8: torch.Tensor, scale_ue8m0: torch.Tensor) -> torch.Tensor:
    return _dequant_mxfp8_2d_f16(w_fp8, scale_ue8m0)


def _eager_block128_moe(
    x: torch.Tensor,
    w13_fp8: torch.Tensor,
    s13_inv: torch.Tensor,
    w2_fp8: torch.Tensor,
    s2_inv: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
) -> torch.Tensor:
    num_experts = w13_fp8.shape[0]
    n_inter = w2_fp8.shape[2]

    if x.shape[0] == 1:
        e_ids = topk_ids[0].tolist()
        e_ws = topk_weights[0].to(torch.float32)
        acc = torch.zeros_like(x, dtype=torch.float32)
        for slot, e in enumerate(e_ids):
            if e < 0 or e >= num_experts:
                continue
            gu = turing_fp8_block128_gemm(
                x, w13_fp8[e], None, s13_inv[e], transpose_b=True, mode="auto", out_dtype="fp32"
            )
            h = (F.silu(gu[:, :n_inter]) * gu[:, n_inter:]).to(x.dtype)
            out = turing_fp8_block128_gemm(
                h, w2_fp8[e], None, s2_inv[e], transpose_b=True, mode="auto", out_dtype="fp32"
            )
            acc.add_(out * e_ws[slot])
        return acc.to(x.dtype)

    final_h = torch.zeros_like(x, dtype=torch.float32)
    expert_mask = F.one_hot(topk_ids.clamp(0, num_experts), num_classes=num_experts + 1).permute(2, 1, 0)
    expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero().squeeze(-1).tolist()
    for e in expert_hit:
        if e >= num_experts:
            continue
        top_k_pos, token_idx = torch.where(expert_mask[e])
        cur_x = x[token_idx]
        gu = turing_fp8_block128_gemm(
            cur_x, w13_fp8[e], None, s13_inv[e], transpose_b=True, mode="auto", out_dtype="fp32"
        )
        h = (F.silu(gu[:, :n_inter]) * gu[:, n_inter:]).to(x.dtype)
        out = turing_fp8_block128_gemm(
            h, w2_fp8[e], None, s2_inv[e], transpose_b=True, mode="auto", out_dtype="fp32"
        )
        out = out * topk_weights[token_idx, top_k_pos, None].to(torch.float32)
        final_h.index_add_(0, token_idx, out)
    return final_h.to(x.dtype)


def _ref_moe_fp32(
    x: torch.Tensor,
    w13_fp8: torch.Tensor,
    s13: torch.Tensor,
    w2_fp8: torch.Tensor,
    s2: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    is_mxfp8: bool,
    interleaved: bool,
    softcap: bool,
    gate_softcap: float = 0.0,
    up_softcap: float = 0.0,
) -> torch.Tensor:
    m, k = x.shape
    num_e, two_n_inter, _ = w13_fp8.shape
    n_inter = two_n_inter // 2
    x_f = x.float()
    ws = topk_weights.float()
    out = torch.zeros((m, k), device=x.device, dtype=torch.float32)
    active = torch.unique(topk_ids[(topk_ids >= 0) & (topk_ids < num_e)]).tolist()
    for e in active:
        tok_idx, slot_idx = torch.where(topk_ids == e)
        xe = x_f[tok_idx]
        if is_mxfp8:
            sc13 = decode_ue8m0_to_f32(s13[e]).repeat_interleave(32, dim=1)[:, :k]
            sc2 = decode_ue8m0_to_f32(s2[e]).repeat_interleave(32, dim=1)[:, :n_inter]
        else:
            sc13 = s13[e].float().repeat_interleave(128, dim=0)[:two_n_inter, :].repeat_interleave(128, dim=1)[:, :k]
            sc2 = s2[e].float().repeat_interleave(128, dim=0)[:k, :].repeat_interleave(128, dim=1)[:, :n_inter]
        gu = xe @ (w13_fp8[e].float() * sc13).t()
        if interleaved:
            g, u = gu[:, 0::2], gu[:, 1::2]
        else:
            g, u = gu[:, :n_inter], gu[:, n_inter:]
        raw_g = g
        if softcap:
            if gate_softcap > 0.0:
                g = gate_softcap * torch.tanh(g / gate_softcap)
            if up_softcap > 0.0:
                u = up_softcap * torch.tanh(u / up_softcap)
        h = g * torch.sigmoid(raw_g) * u
        ye = (h @ (w2_fp8[e].float() * sc2).t()) * ws[tok_idx, slot_idx].unsqueeze(-1)
        out.index_add_(0, tok_idx, ye)
    return out


def run_micro_experiments(warmup: int, samples: int) -> list[MicroCrossoverRow]:
    device = torch.device("cuda")
    rows: list[MicroCrossoverRow] = []

    # 1. turing_mxfp8_gemm: gemv vs hmma across M in {1, 2, 4, 8}
    for tag, n, k in (("Inkling_w13_2304x2304", 2304, 2304), ("Square_4096x4096", 4096, 4096)):
        w_q, s_e8 = quantize_mxfp8(torch.randn(n, k, device=device) * 0.04)
        for m in (1, 2, 4, 8):
            a = torch.randn(m, k, device=device, dtype=torch.bfloat16)
            abba = time_cuda_abba(
                lambda: turing_mxfp8_gemm(a, w_q, s_e8, mode="hmma", out_dtype="bf16"),
                lambda: turing_mxfp8_gemm(a, w_q, s_e8, mode="gemv", out_dtype="bf16"),
                warmup=warmup,
                samples=samples,
            )
            winner = "gemv" if abba.b_median_ms <= abba.a_median_ms else "hmma"
            rows.append(
                MicroCrossoverRow(
                    experiment="mxfp8_gemm_gemv_vs_hmma",
                    shape_tag=tag,
                    m=m,
                    a_label="hmma",
                    b_label="gemv",
                    a_ms=abba.a_median_ms,
                    b_ms=abba.b_median_ms,
                    b_over_a_x=abba.speedup_b_over_a,
                    winner=winner,
                )
            )
        del w_q, s_e8
        _cleanup_cuda()

    # 2. MoE Decode w2: decode_det (2 launches) vs decode_atomic (3D + atomicAdd) across M in {1, 2, 4, 8}
    moe_specs = [
        ("Inkling2_MXFP8_2304x1152", True, 128, 8, 2304, 1152, "interleaved", "softcapped_swiglu", 4.0, 25.0),
        ("Qwen3_Block128_2048x768", False, 128, 8, 2048, 768, "split", "swiglu", 0.0, 0.0),
        ("Wide_Block128_4096x1536", False, 128, 8, 4096, 1536, "split", "swiglu", 0.0, 0.0),
    ]
    for tag, is_mx, e_cnt, top_k, k, n_inter, layout, act, gc_v, uc_v in moe_specs:
        if is_mx:
            w13, s13, w2, s2 = _make_mxfp8_experts(e_cnt, n_inter, k, device)
            fn_moe = turing_mxfp8_moe
        else:
            w13, s13, w2, s2 = _make_block128_experts(e_cnt, n_inter, k, device)
            fn_moe = turing_fp8_block128_moe

        for m in (1, 2, 4, 8):
            x = torch.randn(m, k, device=device, dtype=torch.bfloat16)
            ids = _make_distinct_topk_ids(m, e_cnt, top_k, device)
            ws = torch.softmax(torch.randn(m, top_k, device=device, dtype=torch.float32), dim=-1)
            abba = time_cuda_abba(
                lambda: fn_moe(
                    x, w13, s13, w2, s2, ids, ws,
                    gate_up_layout=layout, activation=act, gate_softcap=gc_v, up_softcap=uc_v,
                    mode="decode_det",
                ),
                lambda: fn_moe(
                    x, w13, s13, w2, s2, ids, ws,
                    gate_up_layout=layout, activation=act, gate_softcap=gc_v, up_softcap=uc_v,
                    mode="decode_atomic",
                ),
                warmup=warmup,
                samples=samples,
            )
            winner = "decode_atomic" if abba.b_median_ms <= abba.a_median_ms else "decode_det"
            rows.append(
                MicroCrossoverRow(
                    experiment="moe_w2_det_vs_atomic",
                    shape_tag=tag,
                    m=m,
                    a_label="decode_det",
                    b_label="decode_atomic",
                    a_ms=abba.a_median_ms,
                    b_ms=abba.b_median_ms,
                    b_over_a_x=abba.speedup_b_over_a,
                    winner=winner,
                )
            )

        # Also check Regime 1 (decode) vs Regime 2 (prefill) around M in {4, 8, 16}
        for m in (4, 8, 16):
            x = torch.randn(m, k, device=device, dtype=torch.bfloat16)
            ids = _make_distinct_topk_ids(m, e_cnt, top_k, device)
            ws = torch.softmax(torch.randn(m, top_k, device=device, dtype=torch.float32), dim=-1)
            abba_reg = time_cuda_abba(
                lambda: fn_moe(
                    x, w13, s13, w2, s2, ids, ws,
                    gate_up_layout=layout, activation=act, gate_softcap=gc_v, up_softcap=uc_v,
                    mode="decode",
                ),
                lambda: fn_moe(
                    x, w13, s13, w2, s2, ids, ws,
                    gate_up_layout=layout, activation=act, gate_softcap=gc_v, up_softcap=uc_v,
                    mode="prefill",
                ),
                warmup=warmup,
                samples=samples,
            )
            winner_r = "prefill" if abba_reg.b_median_ms <= abba_reg.a_median_ms else "decode"
            rows.append(
                MicroCrossoverRow(
                    experiment="moe_regime1_vs_regime2",
                    shape_tag=tag,
                    m=m,
                    a_label="decode",
                    b_label="prefill",
                    a_ms=abba_reg.a_median_ms,
                    b_ms=abba_reg.b_median_ms,
                    b_over_a_x=abba_reg.speedup_b_over_a,
                    winner=winner_r,
                )
            )

        del w13, s13, w2, s2
        _cleanup_cuda()

    return rows


def run_mxfp8_gemm_benchmarks(warmup: int, samples: int) -> list[MXFP8GemmBenchRow]:
    device = torch.device("cuda")
    rows: list[MXFP8GemmBenchRow] = []
    m_list = (1, 4, 16, 64, 512, 2048)

    for tag, n, k in (("Inkling_2304x2304", 2304, 2304), ("LLM_4096x4096", 4096, 4096)):
        w_q, s_e8 = quantize_mxfp8(torch.randn(n, k, device=device) * (1.0 / (k**0.5)))
        w_bytes = w_q.numel() + s_e8.numel()
        for m in m_list:
            a = torch.randn(m, k, device=device, dtype=torch.bfloat16)

            def fn_eager() -> torch.Tensor:
                w_f16 = _dequant_mxfp8_2d_f16(w_q, s_e8)
                return F.linear(a.to(torch.float16), w_f16).to(torch.bfloat16)

            def fn_mxfp8() -> torch.Tensor:
                return turing_mxfp8_gemm(a, w_q, s_e8, mode="auto", out_dtype="bf16")

            ref_f32 = a.float() @ (w_q.float() * decode_ue8m0_to_f32(s_e8).repeat_interleave(32, dim=1)[:, :k]).t()
            cos = _cosine_sim(fn_mxfp8(), ref_f32)
            eager_vram = _measure_peak_vram_delta_mib(fn_eager)
            mxfp8_vram = _measure_peak_vram_delta_mib(fn_mxfp8)
            abba = time_cuda_abba(fn_eager, fn_mxfp8, warmup=warmup, samples=samples)

            total_bytes = w_bytes + (m * k * 2) + (m * n * 2)
            gbs = (total_bytes / (abba.b_median_ms * 1e-3)) / 1e9
            tflops = (2.0 * m * n * k) / (abba.b_median_ms * 1e-3) / 1e12
            rows.append(
                MXFP8GemmBenchRow(
                    shape_tag=tag,
                    m=m,
                    n=n,
                    k=k,
                    eager_ms=abba.a_median_ms,
                    mxfp8_ms=abba.b_median_ms,
                    speedup_x=abba.speedup_b_over_a,
                    gbs=gbs,
                    tflops=tflops,
                    eager_vram_delta_mib=eager_vram,
                    mxfp8_vram_delta_mib=mxfp8_vram,
                    cos_fp32=cos,
                )
            )
        del w_q, s_e8
        _cleanup_cuda()

    return rows


def run_moe_benchmarks(warmup: int, samples: int) -> list[MoEBenchRow]:
    device = torch.device("cuda")
    rows: list[MoEBenchRow] = []
    m_list = (1, 4, 16, 64, 512, 2048)

    configs = [
        ("Inkling2_MXFP8_E128_2304x1152", True, 128, 8, 2304, 1152),
        ("Qwen3_Block128_E128_2048x768", False, 128, 8, 2048, 768),
        ("Wide_Block128_E128_4096x1536", False, 128, 8, 4096, 1536),
    ]

    for name, is_mx, e_cnt, top_k, k, n_inter in configs:
        torch.manual_seed(2026)
        if is_mx:
            w13, s13, w2, s2 = _make_mxfp8_experts(e_cnt, n_inter, k, device)
            per_expert_bytes = (
                w13[0].numel() * w13.element_size()
                + s13[0].numel() * s13.element_size()
                + w2[0].numel() * w2.element_size()
                + s2[0].numel() * s2.element_size()
            )
        else:
            w13, s13, w2, s2 = _make_block128_experts(e_cnt, n_inter, k, device)
            per_expert_bytes = (
                w13[0].numel() * w13.element_size()
                + s13[0].numel() * s13.element_size()
                + w2[0].numel() * w2.element_size()
                + s2[0].numel() * s2.element_size()
            )

        for m in m_list:
            x = torch.randn(m, k, device=device, dtype=torch.bfloat16)
            ids = _make_distinct_topk_ids(m, e_cnt, top_k, device)
            ws = torch.softmax(torch.randn(m, top_k, device=device, dtype=torch.float32), dim=-1)
            active_e = int(torch.unique(ids).numel())

            if is_mx:
                fn_eager = lambda: _eager_mxfp8_moe(
                    x, w13, s13, w2, s2, ids, ws, gate_softcap=4.0, up_softcap=25.0
                )
                fn_fused = lambda: turing_mxfp8_moe(
                    x, w13, s13, w2, s2, ids, ws,
                    gate_up_layout="interleaved",
                    activation="softcapped_swiglu",
                    gate_softcap=4.0,
                    up_softcap=25.0,
                    mode="auto",
                    out_dtype="bf16",
                )
                ref = _ref_moe_fp32(
                    x, w13, s13, w2, s2, ids, ws,
                    is_mxfp8=True, interleaved=True, softcap=True, gate_softcap=4.0, up_softcap=25.0,
                )
            else:
                fn_eager = lambda: _eager_block128_moe(x, w13, s13, w2, s2, ids, ws)
                fn_fused = lambda: turing_fp8_block128_moe(
                    x, w13, s13, w2, s2, ids, ws,
                    gate_up_layout="split",
                    activation="swiglu",
                    mode="auto",
                    out_dtype="bf16",
                )
                ref = _ref_moe_fp32(
                    x, w13, s13, w2, s2, ids, ws,
                    is_mxfp8=False, interleaved=False, softcap=False,
                )

            cos = _cosine_sim(fn_fused(), ref)
            del ref
            eager_vram = _measure_peak_vram_delta_mib(fn_eager)
            fused_vram = _measure_peak_vram_delta_mib(fn_fused)
            abba = time_cuda_abba(fn_eager, fn_fused, warmup=warmup, samples=samples)

            # Effective GDDR6 bandwidth (active unique expert weights + scales + x + y) and MoE GEMM TFLOP/s
            total_bytes = active_e * per_expert_bytes + (m * k * 4) + (m * top_k * 8)
            eff_gbs = (total_bytes / (abba.b_median_ms * 1e-3)) / 1e9
            # Each (token, slot) performs Gate [N_inter, K] + Up [N_inter, K] + Down [K, N_inter] = 6 * N_inter * K FLOPs
            eff_tflops = (6.0 * m * top_k * n_inter * k) / (abba.b_median_ms * 1e-3) / 1e12

            rows.append(
                MoEBenchRow(
                    workload=name,
                    m=m,
                    e=e_cnt,
                    top_k=top_k,
                    k=k,
                    n_inter=n_inter,
                    active_experts=active_e,
                    eager_ms=abba.a_median_ms,
                    fused_ms=abba.b_median_ms,
                    speedup_x=abba.speedup_b_over_a,
                    eff_gbs=eff_gbs,
                    eff_tflops=eff_tflops,
                    eager_vram_delta_mib=eager_vram,
                    fused_vram_delta_mib=fused_vram,
                    cos_fp32=cos,
                )
            )
            _cleanup_cuda()

        del w13, s13, w2, s2
        _cleanup_cuda()

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Pass #4B SM 7.5 MXFP8 GEMM & Grouped FP8/MXFP8 MoE ABBA Benchmark")
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--samples", type=int, default=25)
    parser.add_argument("--section", choices=("all", "micro", "gemm", "moe"), default="all")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    telemetry_start = _query_gpu_telemetry()
    print(f"GPU Telemetry (start): {telemetry_start}")

    results: dict[str, Any] = {
        "telemetry_start": telemetry_start,
        "warmup": args.warmup,
        "samples": args.samples,
    }

    if args.section in ("all", "micro"):
        micro_rows = run_micro_experiments(args.warmup, args.samples)
        results["micro_experiments"] = [asdict(r) for r in micro_rows]
        print("\n=== Section 1: Standing Order #4 Kernel Crossover Micro-Experiments ===")
        print(f"{'Experiment':26s} {'Shape':28s} {'M':>4s} {'A':>13s} {'B':>13s} {'A_ms':>8s} {'B_ms':>8s} {'B/A':>7s} {'Winner':>14s}")
        for r in micro_rows:
            print(
                f"{r.experiment:26s} {r.shape_tag:28s} {r.m:4d} {r.a_label:>13s} {r.b_label:>13s} "
                f"{r.a_ms:8.4f} {r.b_ms:8.4f} {r.b_over_a_x:6.3f}x {r.winner:>14s}"
            )

    if args.section in ("all", "gemm"):
        gemm_rows = run_mxfp8_gemm_benchmarks(args.warmup, args.samples)
        results["mxfp8_gemm"] = [asdict(r) for r in gemm_rows]
        print("\n=== Section 2: Standalone turing_mxfp8_gemm Paired ABBA ===")
        print(f"{'Shape':20s} {'M':>5s} {'Eager_ms':>9s} {'MXFP8_ms':>9s} {'Speedup':>8s} {'GB/s':>7s} {'TFLOPS':>7s} {'VRAM_E/F_MiB':>14s} {'Cos':>10s}")
        for r in gemm_rows:
            print(
                f"{r.shape_tag:20s} {r.m:5d} {r.eager_ms:9.4f} {r.mxfp8_ms:9.4f} {r.speedup_x:7.2f}x "
                f"{r.gbs:7.1f} {r.tflops:7.2f} {r.eager_vram_delta_mib:6.1f}/{r.mxfp8_vram_delta_mib:<6.1f} {r.cos_fp32:10.7f}"
            )

    if args.section in ("all", "moe"):
        moe_rows = run_moe_benchmarks(args.warmup, args.samples)
        results["grouped_moe"] = [asdict(r) for r in moe_rows]
        print("\n=== Section 3: Zero-Sync Top-K Grouped MXFP8 & Block-128 FP8 MoE Paired ABBA ===")
        print(
            f"{'Workload':32s} {'M':>5s} {'ActE':>4s} {'Eager_ms':>9s} {'Fused_ms':>9s} "
            f"{'Speedup':>8s} {'GB/s':>7s} {'TFLOPS':>7s} {'VRAM_E/F_MiB':>14s} {'Cos':>10s}"
        )
        for r in moe_rows:
            print(
                f"{r.workload:32s} {r.m:5d} {r.active_experts:4d} {r.eager_ms:9.4f} {r.fused_ms:9.4f} "
                f"{r.speedup_x:7.2f}x {r.eff_gbs:7.1f} {r.eff_tflops:7.2f} "
                f"{r.eager_vram_delta_mib:6.1f}/{r.fused_vram_delta_mib:<6.1f} {r.cos_fp32:10.7f}"
            )

    telemetry_end = _query_gpu_telemetry()
    results["telemetry_end"] = telemetry_end
    print(f"\nGPU Telemetry (end):   {telemetry_end}")

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
