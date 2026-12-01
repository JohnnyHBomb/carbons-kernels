"""Pass #4A paired ABBA benchmark suite for fused zero-sync Top-K Grouped FP4 MoE (`mxfp4_tc`) on SM 7.5.

Benchmarks:
1. Standing Order #4 Decode & Regime Crossover Sweep:
   - Settles Decode `w2` Option A (`gemv_opt_a`: single-pass deterministic reduce, 2 launches)
     vs Option B-Atomic (`gemv_opt_b_atomic`: slot-parallel 3D grid + `atomicAdd`)
     vs Option B-Split (`gemv_opt_b_split`: slot-parallel 3D grid + deterministic L2 partial reduce)
     across `M in {1, 2, 4, 8}`.
   - Settles Regime 1 (`gemv`) vs Regime 2 (`hmma`, `imma`) crossover across `M in {1, 2, 4, 8, 16, 32, 64, 512, 2048}`.
2. Production Top-K Grouped MoE Paired ABBA Suite (`n=25` default):
   Compares eager Python expert loop (`for e in expert_hit: turing_*fp4_gemm(...)`) vs fused zero-sync
   `turing_nvfp4_moe` / `turing_mxfp4_moe` across:
   - `Inkling-2-Mini` NVFP4 (`E=128, top_k=8, K=2304, N_inter=1152`, `softcapped_swiglu`, `M in {1, 4, 16, 64, 512, 2048}`)
     with projected 48-pass decode `ms/tok` and effective GDDR6 bandwidth (`GB/s`).
   - `128-expert MXFP4 MoE` (`E=128, top_k=4, K=2880, N_inter=2880`, `clamped_swiglu`, `M in {1, 4, 16, 64, 512}`).
   - `Wide 128-expert NVFP4 MoE` (`E=128, top_k=8, K=4096, N_inter=1536`, `swiglu`, `M in {1, 8, 64, 512}`).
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
from carbons_kernels.mxfp4_tc import (
    dequant_mxfp4_ref,
    dequant_nvfp4_ref,
    turing_mxfp4_gemm,
    turing_mxfp4_moe,
    turing_nvfp4_gemm,
    turing_nvfp4_moe,
)


@dataclass(frozen=True)
class DecodeVariantRow:
    workload: str
    m: int
    opt_a_ms: float
    opt_b_atomic_ms: float
    opt_b_split_ms: float
    winner: str
    winner_ms: float
    eff_gbps: float


@dataclass(frozen=True)
class RegimeCrossoverRow:
    workload: str
    m: int
    gemv_ms: float
    hmma_ms: float
    imma_ms: float
    winner: str
    winner_ms: float


@dataclass(frozen=True)
class MoeAbbaRow:
    workload: str
    fmt: str
    e: int
    top_k: int
    k: int
    n_inter: int
    m: int
    active_experts: int
    eager_loop_ms: float
    fused_auto_ms: float
    fused_hmma_ms: float
    fused_imma_ms: float
    speedup_auto_vs_eager: float
    speedup_best_vs_eager: float
    eff_gddr6_gbps: float
    eff_tflops: float
    cos_auto_fp32: float
    cos_imma_fp32: float
    proj_48pass_eager_ms: float | None = None
    proj_48pass_fused_ms: float | None = None


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _query_gpu_telemetry() -> dict[str, str]:
    props = torch.cuda.get_device_properties(0)
    info = {
        "device_name": props.name,
        "sm_version": f"{props.major}.{props.minor}",
        "multi_processor_count": str(props.multi_processor_count),
        "total_vram_mib": f"{props.total_memory / (1024**2):.0f}",
    }
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu",
                "--format=csv,noheader",
                "-i",
                "0",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        ).stdout.strip()
        if out:
            info["nvidia_smi"] = out
    except Exception:
        pass
    return info


def _apply_act_eager(
    gate: torch.Tensor,
    up: torch.Tensor,
    activation: str,
    gate_softcap: float,
    up_softcap: float,
    swiglu_alpha: float,
    swiglu_limit: float,
) -> torch.Tensor:
    orig_dtype = gate.dtype
    g = gate.float()
    u = up.float()
    if activation == "swiglu":
        out = F.silu(g) * u
    elif activation == "softcapped_swiglu":
        raw_g = g
        if gate_softcap > 0.0:
            g = gate_softcap * torch.tanh(g / gate_softcap)
        if up_softcap > 0.0:
            u = up_softcap * torch.tanh(u / up_softcap)
        out = g * torch.sigmoid(raw_g) * u
    elif activation == "clamped_swiglu":
        g_c = torch.clamp(g, max=swiglu_limit)
        u_c = torch.clamp(u, min=-swiglu_limit, max=swiglu_limit)
        out = g_c * torch.sigmoid(swiglu_alpha * g_c) * (u_c + 1.0)
    else:
        raise ValueError(f"Unsupported activation {activation!r}")
    return out.to(orig_dtype)


def _eager_nvfp4_moe_loop(
    hidden_states: torch.Tensor,
    w13_fp4: torch.Tensor,
    w13_scale: torch.Tensor,
    w13_gs_list: list[float],
    w2_fp4: torch.Tensor,
    w2_scale: torch.Tensor,
    w2_gs_list: list[float],
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    num_experts: int,
    gate_up_layout: str,
    activation: str,
    gate_softcap: float,
    up_softcap: float,
    swiglu_alpha: float,
    swiglu_limit: float,
) -> torch.Tensor:
    """Exact eager Python loop baseline matching bench_inkling2_turing.py."""
    n_inter = w13_fp4.shape[1] // 2
    if hidden_states.shape[0] == 1:
        e_ids = topk_ids[0].tolist()
        e_ws = topk_weights[0].to(torch.float32)
        acc = torch.zeros_like(hidden_states, dtype=torch.float32)
        for slot, e in enumerate(e_ids):
            if e < 0 or e >= num_experts:
                continue
            w13_out = turing_nvfp4_gemm(
                hidden_states, w13_fp4[e], w13_scale[e], w13_gs_list[e], mode="hmma", out_dtype="bf16"
            )
            if gate_up_layout == "interleaved":
                g, u = w13_out[..., 0::2], w13_out[..., 1::2]
            else:
                g, u = w13_out[..., :n_inter], w13_out[..., n_inter:]
            h = _apply_act_eager(g, u, activation, gate_softcap, up_softcap, swiglu_alpha, swiglu_limit)
            out = turing_nvfp4_gemm(h, w2_fp4[e], w2_scale[e], w2_gs_list[e], mode="hmma", out_dtype="fp32")
            acc.add_(out * e_ws[slot])
        return acc.to(hidden_states.dtype)

    final_hidden = torch.zeros_like(hidden_states, dtype=torch.float32)
    ids_clamped = torch.where((topk_ids >= 0) & (topk_ids < num_experts), topk_ids, num_experts)
    expert_mask = F.one_hot(ids_clamped.long(), num_classes=num_experts + 1).permute(2, 1, 0)
    expert_hit = torch.greater(expert_mask[:num_experts].sum(dim=(-1, -2)), 0).nonzero().squeeze(-1).tolist()
    for e in expert_hit:
        top_k_pos, token_idx = torch.where(expert_mask[e])
        cur_x = hidden_states[token_idx]
        mode = "hmma" if cur_x.shape[0] <= 16 else "imma"
        w13_out = turing_nvfp4_gemm(cur_x, w13_fp4[e], w13_scale[e], w13_gs_list[e], mode=mode, out_dtype="bf16")
        if gate_up_layout == "interleaved":
            g, u = w13_out[..., 0::2], w13_out[..., 1::2]
        else:
            g, u = w13_out[..., :n_inter], w13_out[..., n_inter:]
        h = _apply_act_eager(g, u, activation, gate_softcap, up_softcap, swiglu_alpha, swiglu_limit)
        out = turing_nvfp4_gemm(h, w2_fp4[e], w2_scale[e], w2_gs_list[e], mode=mode, out_dtype="fp32")
        out = out * topk_weights[token_idx, top_k_pos, None].to(torch.float32)
        final_hidden.index_add_(0, token_idx, out)
    return final_hidden.to(hidden_states.dtype)


def _eager_mxfp4_moe_loop(
    hidden_states: torch.Tensor,
    w13_fp4: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_fp4: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    num_experts: int,
    gate_up_layout: str,
    activation: str,
    gate_softcap: float,
    up_softcap: float,
    swiglu_alpha: float,
    swiglu_limit: float,
) -> torch.Tensor:
    n_inter = w13_fp4.shape[1] // 2
    if hidden_states.shape[0] == 1:
        e_ids = topk_ids[0].tolist()
        e_ws = topk_weights[0].to(torch.float32)
        acc = torch.zeros_like(hidden_states, dtype=torch.float32)
        for slot, e in enumerate(e_ids):
            if e < 0 or e >= num_experts:
                continue
            w13_out = turing_mxfp4_gemm(hidden_states, w13_fp4[e], w13_scale[e], mode="hmma", out_dtype="bf16")
            if gate_up_layout == "interleaved":
                g, u = w13_out[..., 0::2], w13_out[..., 1::2]
            else:
                g, u = w13_out[..., :n_inter], w13_out[..., n_inter:]
            h = _apply_act_eager(g, u, activation, gate_softcap, up_softcap, swiglu_alpha, swiglu_limit)
            out = turing_mxfp4_gemm(h, w2_fp4[e], w2_scale[e], mode="hmma", out_dtype="fp32")
            acc.add_(out * e_ws[slot])
        return acc.to(hidden_states.dtype)

    final_hidden = torch.zeros_like(hidden_states, dtype=torch.float32)
    ids_clamped = torch.where((topk_ids >= 0) & (topk_ids < num_experts), topk_ids, num_experts)
    expert_mask = F.one_hot(ids_clamped.long(), num_classes=num_experts + 1).permute(2, 1, 0)
    expert_hit = torch.greater(expert_mask[:num_experts].sum(dim=(-1, -2)), 0).nonzero().squeeze(-1).tolist()
    for e in expert_hit:
        top_k_pos, token_idx = torch.where(expert_mask[e])
        cur_x = hidden_states[token_idx]
        mode = "hmma" if cur_x.shape[0] <= 16 else "imma"
        w13_out = turing_mxfp4_gemm(cur_x, w13_fp4[e], w13_scale[e], mode=mode, out_dtype="bf16")
        if gate_up_layout == "interleaved":
            g, u = w13_out[..., 0::2], w13_out[..., 1::2]
        else:
            g, u = w13_out[..., :n_inter], w13_out[..., n_inter:]
        h = _apply_act_eager(g, u, activation, gate_softcap, up_softcap, swiglu_alpha, swiglu_limit)
        out = turing_mxfp4_gemm(h, w2_fp4[e], w2_scale[e], mode=mode, out_dtype="fp32")
        out = out * topk_weights[token_idx, top_k_pos, None].to(torch.float32)
        final_hidden.index_add_(0, token_idx, out)
    return final_hidden.to(hidden_states.dtype)


def _fp32_sample_cosine(
    actual: torch.Tensor,
    x: torch.Tensor,
    w13_fp4: torch.Tensor,
    w13_scale: torch.Tensor,
    w13_gs: torch.Tensor | None,
    w2_fp4: torch.Tensor,
    w2_scale: torch.Tensor,
    w2_gs: torch.Tensor | None,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    fmt: str,
    gate_up_layout: str,
    activation: str,
    gate_softcap: float,
    up_softcap: float,
    swiglu_alpha: float,
    swiglu_limit: float,
    max_rows: int = 64,
) -> float:
    rows = min(max_rows, x.shape[0])
    xs = x[:rows].float()
    ids = topk_ids[:rows]
    wts = topk_weights[:rows].float()
    e_cnt = w13_fp4.shape[0]
    n_inter = w13_fp4.shape[1] // 2
    k_dim = x.shape[1]
    ref = torch.zeros((rows, k_dim), device=x.device, dtype=torch.float32)

    valid = (ids >= 0) & (ids < e_cnt)
    for e in torch.unique(ids[valid]).tolist():
        t_idx, s_idx = torch.where(ids == e)
        if fmt == "nvfp4":
            assert w13_gs is not None and w2_gs is not None
            w13_d = dequant_nvfp4_ref(w13_fp4[e], w13_scale[e], w13_gs[e], k_dim=k_dim)
            w2_d = dequant_nvfp4_ref(w2_fp4[e], w2_scale[e], w2_gs[e], k_dim=n_inter)
        else:
            w13_d = dequant_mxfp4_ref(w13_fp4[e], w13_scale[e], k_dim=k_dim)
            w2_d = dequant_mxfp4_ref(w2_fp4[e], w2_scale[e], k_dim=n_inter)
        w13_o = xs[t_idx] @ w13_d.t()
        if gate_up_layout == "interleaved":
            g, u = w13_o[:, 0::2], w13_o[:, 1::2]
        else:
            g, u = w13_o[:, :n_inter], w13_o[:, n_inter:]
        h = _apply_act_eager(
            g.float(), u.float(), activation, gate_softcap, up_softcap, swiglu_alpha, swiglu_limit
        ).float()
        y = (h @ w2_d.t()) * wts[t_idx, s_idx].unsqueeze(-1)
        ref.index_add_(0, t_idx, y)

    af = actual[:rows].reshape(-1).double()
    rf = ref.reshape(-1).double()
    na = float(torch.linalg.vector_norm(af).item())
    nr = float(torch.linalg.vector_norm(rf).item())
    den = na * nr
    if den > 0.0:
        return float(torch.dot(af, rf).item() / den)
    return 1.0 if (na == 0.0 and nr == 0.0) else 0.0


def _unique_active_moe_bytes(
    m: int,
    k: int,
    n_inter: int,
    active_experts: int,
    fmt: str,
    elem_bytes: int = 2,
) -> int:
    scale_block = 16 if fmt == "nvfp4" else 32
    per_expert_w13 = (2 * n_inter) * (k // 2) + (2 * n_inter) * (k // scale_block)
    per_expert_w2 = k * (n_inter // 2) + k * (n_inter // scale_block)
    io_bytes = 2 * m * k * elem_bytes
    return active_experts * (per_expert_w13 + per_expert_w2) + io_bytes


def _make_distinct_topk_ids(m: int, e: int, top_k: int, seed: int) -> torch.Tensor:
    gen = torch.Generator(device="cuda")
    gen.manual_seed(seed)
    scores = torch.randn((m, e), generator=gen, device="cuda", dtype=torch.float32)
    return torch.topk(scores, k=top_k, dim=-1).indices.to(torch.int32).contiguous()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=25, help="Paired ABBA timing samples (default: 25)")
    parser.add_argument("--warmup", type=int, default=8, help="Warmup iterations per pair")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON output path")
    parser.add_argument("--skip-sweep", action="store_true", help="Skip Standing Order #4 internal variant sweep")
    args = parser.parse_args()

    torch.manual_seed(20261130)
    telemetry = _query_gpu_telemetry()
    print(f"[GPU Telemetry] {json.dumps(telemetry)}", flush=True)

    decode_sweep_rows: list[DecodeVariantRow] = []
    crossover_rows: list[RegimeCrossoverRow] = []

    # -------------------------------------------------------------------------
    # Part 1: Standing Order #4 — Decode Option A vs Option B & Regime Crossover
    # -------------------------------------------------------------------------
    if not args.skip_sweep:
        print("\n=== Standing Order #4: Decode W2 Option A vs Option B & Regime Crossover ===", flush=True)
        e_s, topk_s, k_s, n_s = 128, 8, 2304, 1152
        w13_fp4 = torch.randint(0, 256, (e_s, 2 * n_s, k_s // 2), device="cuda", dtype=torch.uint8)
        s13 = torch.randint(40, 72, (e_s, 2 * n_s, k_s // 16), device="cuda", dtype=torch.uint8).view(
            torch.float8_e4m3fn
        )
        gs13 = torch.full((e_s,), 1.0 / 256.0, device="cuda", dtype=torch.float32)
        w2_fp4 = torch.randint(0, 256, (e_s, k_s, n_s // 2), device="cuda", dtype=torch.uint8)
        s2 = torch.randint(40, 72, (e_s, k_s, n_s // 16), device="cuda", dtype=torch.uint8).view(torch.float8_e4m3fn)
        gs2 = torch.full((e_s,), 1.0 / 256.0, device="cuda", dtype=torch.float32)

        for m in (1, 2, 4, 8):
            x = torch.randn(m, k_s, device="cuda", dtype=torch.bfloat16)
            ids = _make_distinct_topk_ids(m, e_s, topk_s, seed=100 + m)
            wts = torch.softmax(torch.randn(m, topk_s, device="cuda", dtype=torch.float32), dim=-1)
            active_e = int(torch.unique(ids).numel())

            fn_a = lambda: turing_nvfp4_moe(
                x, w13_fp4, s13, gs13, w2_fp4, s2, gs2, ids, wts,
                activation="softcapped_swiglu", gate_softcap=4.0, up_softcap=25.0, mode="gemv_opt_a",
            )
            fn_b_at = lambda: turing_nvfp4_moe(
                x, w13_fp4, s13, gs13, w2_fp4, s2, gs2, ids, wts,
                activation="softcapped_swiglu", gate_softcap=4.0, up_softcap=25.0, mode="gemv_opt_b_atomic",
            )
            fn_b_sp = lambda: turing_nvfp4_moe(
                x, w13_fp4, s13, gs13, w2_fp4, s2, gs2, ids, wts,
                activation="softcapped_swiglu", gate_softcap=4.0, up_softcap=25.0, mode="gemv_opt_b_split",
            )

            ab_at = time_cuda_abba(fn_a, fn_b_at, warmup=args.warmup, samples=args.samples)
            ab_sp = time_cuda_abba(fn_a, fn_b_sp, warmup=args.warmup, samples=args.samples)
            a_ms = 0.5 * (ab_at.a_median_ms + ab_sp.a_median_ms)
            cands = {
                "opt_a": a_ms,
                "opt_b_atomic": ab_at.b_median_ms,
                "opt_b_split": ab_sp.b_median_ms,
            }
            win_name = min(cands, key=cands.__getitem__)
            win_ms = cands[win_name]
            tot_bytes = _unique_active_moe_bytes(m, k_s, n_s, active_e, "nvfp4")
            gbps = (tot_bytes / (win_ms * 1e-3)) / 1e9
            row_d = DecodeVariantRow(
                workload="Inkling-2-Mini NVFP4",
                m=m,
                opt_a_ms=round(a_ms, 4),
                opt_b_atomic_ms=round(ab_at.b_median_ms, 4),
                opt_b_split_ms=round(ab_sp.b_median_ms, 4),
                winner=win_name,
                winner_ms=round(win_ms, 4),
                eff_gbps=round(gbps, 1),
            )
            decode_sweep_rows.append(row_d)
            print(
                f"  [Decode W2 M={m:2d}] opt_a={row_d.opt_a_ms:.4f}ms "
                f"opt_b_atomic={row_d.opt_b_atomic_ms:.4f}ms "
                f"opt_b_split={row_d.opt_b_split_ms:.4f}ms -> winner={win_name} ({gbps:.1f} GB/s)",
                flush=True,
            )

        for m in (1, 2, 4, 8, 16, 32, 64, 512, 2048):
            x = torch.randn(m, k_s, device="cuda", dtype=torch.bfloat16)
            ids = _make_distinct_topk_ids(m, e_s, topk_s, seed=300 + m)
            wts = torch.softmax(torch.randn(m, topk_s, device="cuda", dtype=torch.float32), dim=-1)

            fn_hmma = lambda: turing_nvfp4_moe(
                x, w13_fp4, s13, gs13, w2_fp4, s2, gs2, ids, wts,
                activation="softcapped_swiglu", gate_softcap=4.0, up_softcap=25.0, mode="hmma",
            )
            fn_imma = lambda: turing_nvfp4_moe(
                x, w13_fp4, s13, gs13, w2_fp4, s2, gs2, ids, wts,
                activation="softcapped_swiglu", gate_softcap=4.0, up_softcap=25.0, mode="imma",
            )
            t_hi = time_cuda_abba(fn_hmma, fn_imma, warmup=args.warmup, samples=args.samples)
            if m <= 64:
                fn_gemv = lambda: turing_nvfp4_moe(
                    x, w13_fp4, s13, gs13, w2_fp4, s2, gs2, ids, wts,
                    activation="softcapped_swiglu", gate_softcap=4.0, up_softcap=25.0, mode="gemv",
                )
                t_gh = time_cuda_abba(fn_gemv, fn_hmma, warmup=args.warmup, samples=args.samples)
                gemv_ms = t_gh.a_median_ms
                hmma_ms = 0.5 * (t_hi.a_median_ms + t_gh.b_median_ms)
            else:
                gemv_ms = float("inf")
                hmma_ms = t_hi.a_median_ms
            imma_ms = t_hi.b_median_ms
            cands = {"gemv": gemv_ms, "hmma": hmma_ms, "imma": imma_ms}
            win = min(cands, key=cands.__getitem__)
            row_c = RegimeCrossoverRow(
                workload="Inkling-2-Mini NVFP4",
                m=m,
                gemv_ms=round(gemv_ms, 4) if gemv_ms < 1e6 else -1.0,
                hmma_ms=round(hmma_ms, 4),
                imma_ms=round(imma_ms, 4),
                winner=win,
                winner_ms=round(cands[win], 4),
            )
            crossover_rows.append(row_c)
            print(
                f"  [Crossover M={m:4d}] gemv={row_c.gemv_ms:.4f}ms "
                f"hmma={row_c.hmma_ms:.4f}ms imma={row_c.imma_ms:.4f}ms -> winner={win}",
                flush=True,
            )

        del w13_fp4, s13, gs13, w2_fp4, s2, gs2
        _cleanup_cuda()

    # -------------------------------------------------------------------------
    # Part 2: Production Paired ABBA Benchmarks (n=25)
    # -------------------------------------------------------------------------
    workloads: list[dict[str, Any]] = [
        {
            "name": "Inkling-2-Mini NVFP4",
            "fmt": "nvfp4",
            "e": 128,
            "top_k": 8,
            "k": 2304,
            "n_inter": 1152,
            "layout": "interleaved",
            "act": "softcapped_swiglu",
            "g_sc": 4.0,
            "u_sc": 25.0,
            "alpha": 1.702,
            "limit": 7.0,
            "ms": [1, 4, 16, 64, 512, 2048],
            "report_48pass": True,
        },
        {
            "name": "128-expert MXFP4 MoE",
            "fmt": "mxfp4",
            "e": 128,
            "top_k": 4,
            "k": 2880,
            "n_inter": 2880,
            "layout": "split",
            "act": "clamped_swiglu",
            "g_sc": 0.0,
            "u_sc": 0.0,
            "alpha": 1.702,
            "limit": 7.0,
            "ms": [1, 4, 16, 64, 512],
            "report_48pass": False,
        },
        {
            "name": "Wide 128-expert NVFP4 MoE",
            "fmt": "nvfp4",
            "e": 128,
            "top_k": 8,
            "k": 4096,
            "n_inter": 1536,
            "layout": "interleaved",
            "act": "swiglu",
            "g_sc": 0.0,
            "u_sc": 0.0,
            "alpha": 1.702,
            "limit": 7.0,
            "ms": [1, 8, 64, 512],
            "report_48pass": False,
        },
    ]

    abba_rows: list[MoeAbbaRow] = []
    print(f"\n=== Paired ABBA Production MoE Benchmarks (samples={args.samples}) ===", flush=True)

    for wl in workloads:
        name = wl["name"]
        fmt = wl["fmt"]
        e_cnt = wl["e"]
        top_k = wl["top_k"]
        k_dim = wl["k"]
        n_inter = wl["n_inter"]
        layout = wl["layout"]
        act = wl["act"]
        g_sc = wl["g_sc"]
        u_sc = wl["u_sc"]
        alpha = wl["alpha"]
        limit = wl["limit"]

        w13_fp4 = torch.randint(0, 256, (e_cnt, 2 * n_inter, k_dim // 2), device="cuda", dtype=torch.uint8)
        w2_fp4 = torch.randint(0, 256, (e_cnt, k_dim, n_inter // 2), device="cuda", dtype=torch.uint8)
        if fmt == "nvfp4":
            s13 = torch.randint(40, 72, (e_cnt, 2 * n_inter, k_dim // 16), device="cuda", dtype=torch.uint8).view(
                torch.float8_e4m3fn
            )
            s2 = torch.randint(40, 72, (e_cnt, k_dim, n_inter // 16), device="cuda", dtype=torch.uint8).view(
                torch.float8_e4m3fn
            )
            gs13 = torch.full((e_cnt,), 1.0 / 256.0, device="cuda", dtype=torch.float32)
            gs2 = torch.full((e_cnt,), 1.0 / 256.0, device="cuda", dtype=torch.float32)
            gs13_list = [float(v) for v in gs13.cpu().tolist()]
            gs2_list = [float(v) for v in gs2.cpu().tolist()]
        else:
            s13 = torch.randint(118, 125, (e_cnt, 2 * n_inter, k_dim // 32), device="cuda", dtype=torch.uint8)
            s2 = torch.randint(118, 125, (e_cnt, k_dim, n_inter // 32), device="cuda", dtype=torch.uint8)
            gs13 = None
            gs2 = None
            gs13_list = []
            gs2_list = []

        print(f"\n--- {name} (E={e_cnt}, top_k={top_k}, K={k_dim}, N_inter={n_inter}, {act}) ---", flush=True)
        for m in wl["ms"]:
            x = torch.randn(m, k_dim, device="cuda", dtype=torch.bfloat16)
            ids = _make_distinct_topk_ids(m, e_cnt, top_k, seed=700 + m)
            wts = torch.softmax(torch.randn(m, top_k, device="cuda", dtype=torch.float32), dim=-1)
            active_e = int(torch.unique(ids).numel())

            if fmt == "nvfp4":
                assert gs13 is not None and gs2 is not None
                fn_eager = lambda: _eager_nvfp4_moe_loop(
                    x, w13_fp4, s13, gs13_list, w2_fp4, s2, gs2_list, ids, wts,
                    num_experts=e_cnt, gate_up_layout=layout, activation=act,
                    gate_softcap=g_sc, up_softcap=u_sc, swiglu_alpha=alpha, swiglu_limit=limit,
                )
                fn_auto = lambda: turing_nvfp4_moe(
                    x, w13_fp4, s13, gs13, w2_fp4, s2, gs2, ids, wts,
                    gate_up_layout=layout, activation=act,
                    gate_softcap=g_sc, up_softcap=u_sc, swiglu_alpha=alpha, swiglu_limit=limit, mode="auto",
                )
                fn_hmma = lambda: turing_nvfp4_moe(
                    x, w13_fp4, s13, gs13, w2_fp4, s2, gs2, ids, wts,
                    gate_up_layout=layout, activation=act,
                    gate_softcap=g_sc, up_softcap=u_sc, swiglu_alpha=alpha, swiglu_limit=limit, mode="hmma",
                )
                fn_imma = lambda: turing_nvfp4_moe(
                    x, w13_fp4, s13, gs13, w2_fp4, s2, gs2, ids, wts,
                    gate_up_layout=layout, activation=act,
                    gate_softcap=g_sc, up_softcap=u_sc, swiglu_alpha=alpha, swiglu_limit=limit, mode="imma",
                )
            else:
                fn_eager = lambda: _eager_mxfp4_moe_loop(
                    x, w13_fp4, s13, w2_fp4, s2, ids, wts,
                    num_experts=e_cnt, gate_up_layout=layout, activation=act,
                    gate_softcap=g_sc, up_softcap=u_sc, swiglu_alpha=alpha, swiglu_limit=limit,
                )
                fn_auto = lambda: turing_mxfp4_moe(
                    x, w13_fp4, s13, w2_fp4, s2, ids, wts,
                    gate_up_layout=layout, activation=act,
                    gate_softcap=g_sc, up_softcap=u_sc, swiglu_alpha=alpha, swiglu_limit=limit, mode="auto",
                )
                fn_hmma = lambda: turing_mxfp4_moe(
                    x, w13_fp4, s13, w2_fp4, s2, ids, wts,
                    gate_up_layout=layout, activation=act,
                    gate_softcap=g_sc, up_softcap=u_sc, swiglu_alpha=alpha, swiglu_limit=limit, mode="hmma",
                )
                fn_imma = lambda: turing_mxfp4_moe(
                    x, w13_fp4, s13, w2_fp4, s2, ids, wts,
                    gate_up_layout=layout, activation=act,
                    gate_softcap=g_sc, up_softcap=u_sc, swiglu_alpha=alpha, swiglu_limit=limit, mode="imma",
                )

            abba_main = time_cuda_abba(fn_eager, fn_auto, warmup=args.warmup, samples=args.samples)
            abba_tc = time_cuda_abba(fn_hmma, fn_imma, warmup=args.warmup, samples=args.samples)

            y_auto = fn_auto()
            y_imma = fn_imma()
            torch.cuda.synchronize()
            cos_auto = _fp32_sample_cosine(
                y_auto, x, w13_fp4, s13, gs13, w2_fp4, s2, gs2, ids, wts,
                fmt=fmt, gate_up_layout=layout, activation=act,
                gate_softcap=g_sc, up_softcap=u_sc, swiglu_alpha=alpha, swiglu_limit=limit,
            )
            cos_imma = _fp32_sample_cosine(
                y_imma, x, w13_fp4, s13, gs13, w2_fp4, s2, gs2, ids, wts,
                fmt=fmt, gate_up_layout=layout, activation=act,
                gate_softcap=g_sc, up_softcap=u_sc, swiglu_alpha=alpha, swiglu_limit=limit,
            )

            best_ms = min(abba_main.b_median_ms, abba_tc.a_median_ms, abba_tc.b_median_ms)
            tot_bytes = _unique_active_moe_bytes(m, k_dim, n_inter, active_e, fmt)
            eff_gbps = (tot_bytes / (abba_main.b_median_ms * 1e-3)) / 1e9
            # Exact useful FLOPs across M * top_k routed token-experts: 3 projections (gate, up, down) * 2 * K * N_inter
            flops = float(m * top_k) * 6.0 * float(k_dim) * float(n_inter)
            eff_tflops = (flops / (abba_main.b_median_ms * 1e-3)) / 1e12

            p48_eager = round(48.0 * abba_main.a_median_ms, 2) if (wl["report_48pass"] and m == 1) else None
            p48_fused = round(48.0 * abba_main.b_median_ms, 2) if (wl["report_48pass"] and m == 1) else None

            row = MoeAbbaRow(
                workload=name,
                fmt=fmt,
                e=e_cnt,
                top_k=top_k,
                k=k_dim,
                n_inter=n_inter,
                m=m,
                active_experts=active_e,
                eager_loop_ms=round(abba_main.a_median_ms, 4),
                fused_auto_ms=round(abba_main.b_median_ms, 4),
                fused_hmma_ms=round(abba_tc.a_median_ms, 4),
                fused_imma_ms=round(abba_tc.b_median_ms, 4),
                speedup_auto_vs_eager=round(abba_main.speedup_b_over_a, 2),
                speedup_best_vs_eager=round(abba_main.a_median_ms / best_ms, 2),
                eff_gddr6_gbps=round(eff_gbps, 1),
                eff_tflops=round(eff_tflops, 2),
                cos_auto_fp32=round(cos_auto, 7),
                cos_imma_fp32=round(cos_imma, 6),
                proj_48pass_eager_ms=p48_eager,
                proj_48pass_fused_ms=p48_fused,
            )
            abba_rows.append(row)
            extra = (
                f" | 48-pass proj: {p48_eager:.2f}ms -> {p48_fused:.2f}ms/tok"
                if p48_fused is not None and p48_eager is not None
                else ""
            )
            print(
                f"  M={m:4d} (active_E={active_e:3d}): eager={row.eager_loop_ms:8.4f}ms | "
                f"auto={row.fused_auto_ms:7.4f}ms ({row.speedup_auto_vs_eager:5.2f}x) | "
                f"hmma={row.fused_hmma_ms:7.4f}ms | imma={row.fused_imma_ms:7.4f}ms | "
                f"BW={row.eff_gddr6_gbps:5.1f} GB/s | TFLOPS={row.eff_tflops:5.2f} | "
                f"cos={row.cos_auto_fp32:.7f}{extra}",
                flush=True,
            )

        del w13_fp4, w2_fp4, s13, s2, gs13, gs2
        _cleanup_cuda()

    payload = {
        "telemetry": telemetry,
        "samples": args.samples,
        "decode_w2_sweep": [asdict(r) for r in decode_sweep_rows],
        "regime_crossover_sweep": [asdict(r) for r in crossover_rows],
        "production_abba": [asdict(r) for r in abba_rows],
    }
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"\n[Saved JSON report to {args.json_out}]", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
