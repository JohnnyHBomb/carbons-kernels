"""Pass #2B paired ABBA benchmark suite: Prefill & Video DiT Prologue/MLP Fusion + fp8_tc(auto) Retune.

Evaluates:
1. `fp8_tc` W8A16 `fused` vs `cublas` crossover across `M in {1, 4, 8, 16, 24, 32, 48, 64}` on LLM and DiT
   projection shapes (for both raw BF16 activations and shared 2^E pre-packed FP16 activations).
2. End-to-end Transformer block inference paired ABBA comparisons against baseline `S4_woven_bf16` and
   `S5a_fp8_w8a16` (`include_bwd=False`) across:
   - Workload A: Video DiT Non-Causal (`H24_3072` & `H32_4096`, `S in {2048, 4096, 8192}`)
   - Workload B: LLM Causal Prefill (`GQA 32/8, 4096/11008`, `S in {2048, 4096}`) & Decode (`M in {1, 8, 32}`)
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch

from benchmarks.stack_bench import (
    InferenceBlockRunner,
    InferenceBreakdown,
    RawBlockWeights,
    _measure_peak_vram_mib,
    _tensor_bytes,
    _time_single_cuda,
    compute_stack_parity,
    query_gpu_telemetry,
    run_fp32_block_ref,
)
from carbons_kernels.common.bench_harness import time_cuda_abba


@dataclass(frozen=True)
class CrossoverRow:
    act_kind: str
    shape_tag: str
    m: int
    n: int
    k: int
    fused_ms: float
    fused_rowscale_ms: float
    cublas_ms: float
    auto_ms: float
    selected_auto: str
    winner: str
    cublas_over_best_fused_x: float


@dataclass(frozen=True)
class Pass2BlockRow:
    workload: str
    shape_tag: str
    rung: str
    median_ms: float
    anchor_s4_ms: float
    speedup_vs_s4: float
    speedup_vs_base: float
    weight_vram_mib: float
    act_peak_vram_mib: float
    non_finite: int
    cosine_fp32: float
    rel_frob_fp32: float
    rel_frob_vs_base: float
    max_abs_vs_base: float
    breakdown: InferenceBreakdown | None


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_fp8_crossover_sweep(warmup: int = 8, samples: int = 25) -> list[CrossoverRow]:
    """Measure `fused` vs `cublas` on SM 7.5 across M=1..64 on LLM and DiT W8A16 shapes."""
    from carbons_kernels.bf16_tc import pack_bf16_rowscale
    from carbons_kernels.fp8_tc import (
        quantize_fp8_per_channel,
        turing_fp8_gemm,
        turing_fp8_linear_prepacked_x,
    )
    from carbons_kernels.fp8_tc.turing_fp8_tc import _select_auto_outer_mode

    device = torch.device("cuda")
    shapes = [
        ("LLM_4096x4096", 4096, 4096),
        ("LLM_11008x4096", 11008, 4096),
        ("LLM_4096x11008", 4096, 11008),
        ("DiT_3072x3072", 3072, 3072),
        ("DiT_12288x3072", 12288, 3072),
        ("DiT_3072x12288", 3072, 12288),
        ("DiT_16384x4096", 16384, 4096),
        ("DiT_4096x16384", 4096, 16384),
    ]
    m_values = (1, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 512)
    rows: list[CrossoverRow] = []

    print("\n=== Part 1: fp8_tc W8A16 Crossover Sweep (fused vs fused_rowscale vs cublas vs auto) ===")
    hdr = (
        f"{'ActKind':12s} {'Shape':16s} {'M':>3s} | "
        f"{'Fused(ms)':>9s} {'RowSc(ms)':>9s} {'cuBLAS(ms)':>10s} {'Auto(ms)':>9s} | "
        f"{'Winner':>8s} {'AutoSel':>14s} {'BestF/cuBL':>10s}"
    )
    print(hdr)
    print("-" * len(hdr))

    for tag, n, k in shapes:
        _cleanup_cuda()
        w_src = torch.randn(n, k, device=device, dtype=torch.float32) * (1.0 / (k**0.5))
        w_q, s_w = quantize_fp8_per_channel(w_src, fp8_dtype=torch.float8_e4m3fn, dim=1)
        del w_src

        for act_kind in ("bf16_raw", "fp16_prepack"):
            for m in m_values:
                x_bf16 = torch.randn(m, k, device=device, dtype=torch.bfloat16)
                if act_kind == "bf16_raw":
                    sel = _select_auto_outer_mode(m, torch.bfloat16, n, k)
                    fn_fused = lambda: turing_fp8_gemm(x_bf16, w_q, None, s_w, transpose_b=True, mode="fused", out_dtype="bf16")
                    fn_rowsc = lambda: turing_fp8_gemm(x_bf16, w_q, None, s_w, transpose_b=True, mode="fused_rowscale", out_dtype="bf16")
                    fn_cublas = lambda: turing_fp8_gemm(x_bf16, w_q, None, s_w, transpose_b=True, mode="cublas", out_dtype="bf16")
                    fn_auto = lambda: turing_fp8_gemm(x_bf16, w_q, None, s_w, transpose_b=True, mode="auto", out_dtype="bf16")
                    abba = time_cuda_abba(fn_fused, fn_cublas, warmup=warmup, samples=samples)
                    fused_ms = abba.a_median_ms
                    cublas_ms = abba.b_median_ms
                    abba_rs = time_cuda_abba(fn_rowsc, fn_auto, warmup=max(3, warmup // 2), samples=max(11, samples // 2))
                    rowsc_ms = abba_rs.a_median_ms
                    auto_ms = abba_rs.b_median_ms
                    best_f = min(fused_ms, rowsc_ms)
                    if cublas_ms < best_f:
                        winner = "cublas"
                    elif rowsc_ms < fused_ms:
                        winner = "rowscale"
                    else:
                        winner = "fused"
                else:
                    x_fp16, s_x = pack_bf16_rowscale(x_bf16)
                    sel = _select_auto_outer_mode(m, torch.float16, n, k)
                    fn_fused = lambda: turing_fp8_linear_prepacked_x(x_fp16, s_x, w_q, s_w, mode="fused", out_dtype="bf16")
                    fn_cublas = lambda: turing_fp8_linear_prepacked_x(x_fp16, s_x, w_q, s_w, mode="cublas", out_dtype="bf16")
                    fn_auto = lambda: turing_fp8_linear_prepacked_x(x_fp16, s_x, w_q, s_w, mode="auto", out_dtype="bf16")
                    abba = time_cuda_abba(fn_fused, fn_cublas, warmup=warmup, samples=samples)
                    fused_ms = abba.a_median_ms
                    rowsc_ms = fused_ms
                    cublas_ms = abba.b_median_ms
                    abba_auto = time_cuda_abba(fn_fused, fn_auto, warmup=max(3, warmup // 2), samples=max(11, samples // 2))
                    auto_ms = abba_auto.b_median_ms
                    best_f = fused_ms
                    winner = "fused" if fused_ms <= cublas_ms else "cublas"
                ratio = best_f / cublas_ms if cublas_ms > 0 else 1.0

                row = CrossoverRow(
                    act_kind=act_kind,
                    shape_tag=tag,
                    m=m,
                    n=n,
                    k=k,
                    fused_ms=fused_ms,
                    fused_rowscale_ms=rowsc_ms,
                    cublas_ms=cublas_ms,
                    auto_ms=auto_ms,
                    selected_auto=sel,
                    winner=winner,
                    cublas_over_best_fused_x=ratio,
                )
                rows.append(row)
                print(
                    f"{act_kind:12s} {tag:16s} {m:3d} | "
                    f"{fused_ms:9.4f} {rowsc_ms:9.4f} {cublas_ms:10.4f} {auto_ms:9.4f} | "
                    f"{winner:>8s} {sel:>14s} {ratio:9.2f}x"
                )
        del w_q, s_w
    _cleanup_cuda()
    return rows


class Pass2BlockRunner:
    """Pass #2B Transformer block runner supporting shared-x and multi-projection fused QKV + Gate-Up."""

    def __init__(self, raw: RawBlockWeights, rung: str, device: torch.device) -> None:
        from carbons_kernels.bf16_sdpa import turing_bf16_rmsnorm, turing_bf16_rope, turing_bf16_swiglu
        from carbons_kernels.bf16_tc import (
            concat_prepacked_bf16_weights,
            fused_residual_rmsnorm_pack_bf16,
            fused_rmsnorm_pack_bf16,
            fused_swiglu_pack_bf16,
            fused_transpose_bhsd_pack_bf16,
            prepack_bf16_weight,
            turing_bf16_gate_up_swiglu_pack_prepacked_x,
            turing_bf16_linear_prepacked_x,
            turing_bf16_qkv_prepacked_x,
        )
        from carbons_kernels.fp8_tc import (
            TuringFP8Linear,
            concat_fp8_linear_weights,
            quantize_fp8_per_channel,
            turing_fp8_gate_up_swiglu_pack_prepacked_x,
            turing_fp8_gemm,
            turing_fp8_qkv_prepacked_x,
        )
        from carbons_kernels.sage_sm75 import turing_sage_attention

        self.rung = rung
        self.hidden = raw.hidden
        self.mlp = raw.mlp
        self.h_q = raw.h_q
        self.h_kv = raw.h_kv
        self.d = raw.d
        self.qkv_sizes = (raw.h_q * raw.d, raw.h_kv * raw.d, raw.h_kv * raw.d)

        self.w_norm1 = raw.w_norm1.to(device).contiguous()
        self.w_norm2 = raw.w_norm2.to(device).contiguous()

        self._rope = turing_bf16_rope
        self._attn = lambda q, k, v, causal: turing_sage_attention(q, k, v, is_causal=causal, smooth_k=True)
        self._rmsnorm_unfused = turing_bf16_rmsnorm
        self._swiglu_unfused = turing_bf16_swiglu

        self._fused_rmsnorm_pack = fused_rmsnorm_pack_bf16
        self._fused_res_rmsnorm_pack = fused_residual_rmsnorm_pack_bf16
        self._fused_swiglu_pack = fused_swiglu_pack_bf16
        self._fused_trans_bhsd_pack = fused_transpose_bhsd_pack_bf16

        self._bf16_lin_px = turing_bf16_linear_prepacked_x
        self._bf16_qkv_px = turing_bf16_qkv_prepacked_x
        self._bf16_gu_px = turing_bf16_gate_up_swiglu_pack_prepacked_x
        self._fp8_qkv_px = turing_fp8_qkv_prepacked_x
        self._fp8_gu_px = turing_fp8_gate_up_swiglu_pack_prepacked_x
        self._fp8_gemm = turing_fp8_gemm

        self._weight_objs: dict[str, Any] = {}

        if rung == "S4_pass2_shared_x":
            for k_name, w in (
                ("q", raw.w_q),
                ("k", raw.w_k),
                ("v", raw.w_v),
                ("o", raw.w_o),
                ("gate", raw.w_gate),
                ("up", raw.w_up),
                ("down", raw.w_down),
            ):
                self._weight_objs[k_name] = prepack_bf16_weight(
                    w.to(device), mode="rowcol_cublas", include_bwd=False
                )
        elif rung == "S4_pass2_fused":
            p_q = prepack_bf16_weight(raw.w_q.to(device), mode="rowcol_cublas", include_bwd=False)
            p_k = prepack_bf16_weight(raw.w_k.to(device), mode="rowcol_cublas", include_bwd=False)
            p_v = prepack_bf16_weight(raw.w_v.to(device), mode="rowcol_cublas", include_bwd=False)
            self._weight_objs["qkv"] = concat_prepacked_bf16_weights([p_q, p_k, p_v])
            del p_q, p_k, p_v

            self._weight_objs["o"] = prepack_bf16_weight(raw.w_o.to(device), mode="rowcol_cublas", include_bwd=False)

            p_g = prepack_bf16_weight(raw.w_gate.to(device), mode="rowcol_cublas", include_bwd=False)
            p_u = prepack_bf16_weight(raw.w_up.to(device), mode="rowcol_cublas", include_bwd=False)
            self._weight_objs["gate_up"] = concat_prepacked_bf16_weights([p_g, p_u])
            del p_g, p_u

            self._weight_objs["down"] = prepack_bf16_weight(
                raw.w_down.to(device), mode="rowcol_cublas", include_bwd=False
            )
        elif rung in ("S5a_fp8_legacy_m64", "S5a_pass2_shared_x", "S5a_pass2_fused"):
            def _mk_fp8_mod(w_cpu: torch.Tensor) -> TuringFP8Linear:
                wd = w_cpu.to(device)
                wq, sw = quantize_fp8_per_channel(wd, fp8_dtype=torch.float8_e4m3fn, dim=1)
                return TuringFP8Linear(
                    in_features=wd.shape[1],
                    out_features=wd.shape[0],
                    weight_fp8=wq,
                    weight_scale=sw,
                    scale_granularity="per_channel",
                    act_quant="none",
                    mode="auto",
                    out_dtype="bf16",
                )

            if rung in ("S5a_fp8_legacy_m64", "S5a_pass2_shared_x"):
                for k_name, w in (
                    ("q", raw.w_q),
                    ("k", raw.w_k),
                    ("v", raw.w_v),
                    ("o", raw.w_o),
                    ("gate", raw.w_gate),
                    ("up", raw.w_up),
                    ("down", raw.w_down),
                ):
                    self._weight_objs[k_name] = _mk_fp8_mod(w)
            else:
                m_q, m_k, m_v = _mk_fp8_mod(raw.w_q), _mk_fp8_mod(raw.w_k), _mk_fp8_mod(raw.w_v)
                self._weight_objs["qkv"] = concat_fp8_linear_weights([m_q, m_k, m_v])
                del m_q, m_k, m_v
                self._weight_objs["o"] = _mk_fp8_mod(raw.w_o)
                m_g, m_u = _mk_fp8_mod(raw.w_gate), _mk_fp8_mod(raw.w_up)
                self._weight_objs["gate_up"] = concat_fp8_linear_weights([m_g, m_u])
                del m_g, m_u
                self._weight_objs["down"] = _mk_fp8_mod(raw.w_down)
        else:
            raise ValueError(f"Unsupported Pass2BlockRunner rung: {rung}")

    @property
    def weight_vram_mib(self) -> float:
        nbytes = _tensor_bytes(self.w_norm1) + _tensor_bytes(self.w_norm2) + _tensor_bytes(self._weight_objs)
        return nbytes / (1024.0 * 1024.0)

    def _run_attn_core(
        self,
        q_lin: torch.Tensor,
        k_lin: torch.Tensor,
        v_lin: torch.Tensor,
        bsz: int,
        s_q: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
        is_causal: bool,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> torch.Tensor:
        q = q_lin.view(bsz, s_q, self.h_q, self.d).transpose(1, 2)
        k = k_lin.view(bsz, s_q, self.h_kv, self.d).transpose(1, 2)
        v = v_lin.view(bsz, s_q, self.h_kv, self.d).transpose(1, 2)
        q_rot = self._rope(q, cos, sin)
        k_rot = self._rope(k, cos, sin)
        if kv_cache is not None:
            k_cache, v_cache = kv_cache
            s_kv = k_cache.shape[2]
            k_cache[:, :, s_kv - s_q : s_kv, :] = k_rot
            v_cache[:, :, s_kv - s_q : s_kv, :] = v
            return self._attn(q_rot, k_cache, v_cache, is_causal)
        return self._attn(q_rot, k_rot, v, is_causal)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        is_causal: bool,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        bsz, s_q, hidden = x.shape

        if self.rung == "S5a_fp8_legacy_m64":
            m_tok = bsz * s_q
            legacy_mode = "fused" if m_tok <= 64 else "cublas"
            w = self._weight_objs

            def _leg(inp: torch.Tensor, key: str) -> torch.Tensor:
                mod = w[key]
                return self._fp8_gemm(
                    inp, mod.weight_fp8, None, mod.weight_scale, transpose_b=True, mode=legacy_mode, out_dtype="bf16"
                )

            h1 = self._rmsnorm_unfused(x, self.w_norm1, 1e-6)
            attn_out = self._run_attn_core(_leg(h1, "q"), _leg(h1, "k"), _leg(h1, "v"), bsz, s_q, cos, sin, is_causal, kv_cache)
            attn_flat = attn_out.transpose(1, 2).contiguous().view(bsz, s_q, hidden)
            res = x + _leg(attn_flat, "o")
            h2 = self._rmsnorm_unfused(res, self.w_norm2, 1e-6)
            mlp_act = self._swiglu_unfused(_leg(h2, "gate"), _leg(h2, "up"))
            return res + _leg(mlp_act, "down")

        if self.rung == "S4_pass2_shared_x":
            w = self._weight_objs
            x1_fp16, s_x1 = self._fused_rmsnorm_pack(x, self.w_norm1, 1e-6)
            q_lin = self._bf16_lin_px(x1_fp16, s_x1, w["q"])
            k_lin = self._bf16_lin_px(x1_fp16, s_x1, w["k"])
            v_lin = self._bf16_lin_px(x1_fp16, s_x1, w["v"])
            del x1_fp16, s_x1
            attn_out = self._run_attn_core(q_lin, k_lin, v_lin, bsz, s_q, cos, sin, is_causal, kv_cache)
            del q_lin, k_lin, v_lin
            attn_fp16, s_attn = self._fused_trans_bhsd_pack(attn_out)
            del attn_out
            res = self._bf16_lin_px(attn_fp16, s_attn, w["o"], residual=x)
            del attn_fp16, s_attn
            x2_fp16, s_x2 = self._fused_rmsnorm_pack(res, self.w_norm2, 1e-6)
            gate = self._bf16_lin_px(x2_fp16, s_x2, w["gate"])
            up = self._bf16_lin_px(x2_fp16, s_x2, w["up"])
            del x2_fp16, s_x2
            mlp_fp16, s_mlp = self._fused_swiglu_pack(gate, up)
            del gate, up
            return self._bf16_lin_px(mlp_fp16, s_mlp, w["down"], residual=res)

        if self.rung == "S4_pass2_fused":
            w = self._weight_objs
            x1_fp16, s_x1 = self._fused_rmsnorm_pack(x, self.w_norm1, 1e-6)
            q_lin, k_lin, v_lin = self._bf16_qkv_px(x1_fp16, s_x1, w["qkv"], self.qkv_sizes)
            del x1_fp16, s_x1
            attn_out = self._run_attn_core(q_lin, k_lin, v_lin, bsz, s_q, cos, sin, is_causal, kv_cache)
            del q_lin, k_lin, v_lin
            attn_fp16, s_attn = self._fused_trans_bhsd_pack(attn_out)
            del attn_out
            o_out = self._bf16_lin_px(attn_fp16, s_attn, w["o"])
            del attn_fp16, s_attn
            res, x2_fp16, s_x2 = self._fused_res_rmsnorm_pack(x, o_out, self.w_norm2, 1e-6)
            del o_out
            mlp_fp16, s_mlp = self._bf16_gu_px(x2_fp16, s_x2, w["gate_up"])
            del x2_fp16, s_x2
            return self._bf16_lin_px(mlp_fp16, s_mlp, w["down"], residual=res)

        if self.rung == "S5a_pass2_shared_x":
            w = self._weight_objs
            x1_fp16, s_x1 = self._fused_rmsnorm_pack(x, self.w_norm1, 1e-6)
            q_lin = w["q"].forward_prepacked_x(x1_fp16, s_x1)
            k_lin = w["k"].forward_prepacked_x(x1_fp16, s_x1)
            v_lin = w["v"].forward_prepacked_x(x1_fp16, s_x1)
            del x1_fp16, s_x1
            attn_out = self._run_attn_core(q_lin, k_lin, v_lin, bsz, s_q, cos, sin, is_causal, kv_cache)
            del q_lin, k_lin, v_lin
            attn_fp16, s_attn = self._fused_trans_bhsd_pack(attn_out)
            del attn_out
            res = w["o"].forward_prepacked_x(attn_fp16, s_attn, residual=x)
            del attn_fp16, s_attn
            x2_fp16, s_x2 = self._fused_rmsnorm_pack(res, self.w_norm2, 1e-6)
            gate = w["gate"].forward_prepacked_x(x2_fp16, s_x2)
            up = w["up"].forward_prepacked_x(x2_fp16, s_x2)
            del x2_fp16, s_x2
            mlp_fp16, s_mlp = self._fused_swiglu_pack(gate, up)
            del gate, up
            return w["down"].forward_prepacked_x(mlp_fp16, s_mlp, residual=res)

        if self.rung == "S5a_pass2_fused":
            w = self._weight_objs
            x1_fp16, s_x1 = self._fused_rmsnorm_pack(x, self.w_norm1, 1e-6)
            q_lin, k_lin, v_lin = self._fp8_qkv_px(x1_fp16, s_x1, w["qkv"], self.qkv_sizes)
            del x1_fp16, s_x1
            attn_out = self._run_attn_core(q_lin, k_lin, v_lin, bsz, s_q, cos, sin, is_causal, kv_cache)
            del q_lin, k_lin, v_lin
            attn_fp16, s_attn = self._fused_trans_bhsd_pack(attn_out)
            del attn_out
            o_out = w["o"].forward_prepacked_x(attn_fp16, s_attn)
            del attn_fp16, s_attn
            res, x2_fp16, s_x2 = self._fused_res_rmsnorm_pack(x, o_out, self.w_norm2, 1e-6)
            del o_out
            mlp_fp16, s_mlp = self._fp8_gu_px(x2_fp16, s_x2, w["gate_up"])
            del x2_fp16, s_x2
            return w["down"].forward_prepacked_x(mlp_fp16, s_mlp, residual=res)

        raise AssertionError(f"Unhandled rung: {self.rung}")

    def measure_breakdown(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        is_causal: bool,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        warmup: int = 4,
        samples: int = 13,
    ) -> InferenceBreakdown:
        bsz, s_q, hidden = x.shape

        def _run_inst() -> list[tuple[str, torch.cuda.Event, torch.cuda.Event]]:
            evs: list[tuple[str, torch.cuda.Event, torch.cuda.Event]] = []

            def _rec(bucket: str, fn: Callable[[], Any]) -> Any:
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e0.record()
                val = fn()
                e1.record()
                evs.append((bucket, e0, e1))
                return val

            w = self._weight_objs
            if self.rung == "S5a_fp8_legacy_m64":
                m_tok = bsz * s_q
                lmode = "fused" if m_tok <= 64 else "cublas"
                h1 = _rec("prims", lambda: self._rmsnorm_unfused(x, self.w_norm1, 1e-6))
                q_lin = _rec("linears", lambda: self._fp8_gemm(h1, w["q"].weight_fp8, None, w["q"].weight_scale, transpose_b=True, mode=lmode, out_dtype="bf16"))
                k_lin = _rec("linears", lambda: self._fp8_gemm(h1, w["k"].weight_fp8, None, w["k"].weight_scale, transpose_b=True, mode=lmode, out_dtype="bf16"))
                v_lin = _rec("linears", lambda: self._fp8_gemm(h1, w["v"].weight_fp8, None, w["v"].weight_scale, transpose_b=True, mode=lmode, out_dtype="bf16"))
            else:
                x1_fp16, s_x1 = _rec("prims", lambda: self._fused_rmsnorm_pack(x, self.w_norm1, 1e-6))
                if self.rung == "S4_pass2_shared_x":
                    q_lin = _rec("linears", lambda: self._bf16_lin_px(x1_fp16, s_x1, w["q"]))
                    k_lin = _rec("linears", lambda: self._bf16_lin_px(x1_fp16, s_x1, w["k"]))
                    v_lin = _rec("linears", lambda: self._bf16_lin_px(x1_fp16, s_x1, w["v"]))
                elif self.rung == "S4_pass2_fused":
                    q_lin, k_lin, v_lin = _rec("linears", lambda: self._bf16_qkv_px(x1_fp16, s_x1, w["qkv"], self.qkv_sizes))
                elif self.rung == "S5a_pass2_shared_x":
                    q_lin = _rec("linears", lambda: w["q"].forward_prepacked_x(x1_fp16, s_x1))
                    k_lin = _rec("linears", lambda: w["k"].forward_prepacked_x(x1_fp16, s_x1))
                    v_lin = _rec("linears", lambda: w["v"].forward_prepacked_x(x1_fp16, s_x1))
                else:
                    q_lin, k_lin, v_lin = _rec("linears", lambda: self._fp8_qkv_px(x1_fp16, s_x1, w["qkv"], self.qkv_sizes))

            q, k, v = _rec(
                "glue",
                lambda: (
                    q_lin.view(bsz, s_q, self.h_q, self.d).transpose(1, 2),
                    k_lin.view(bsz, s_q, self.h_kv, self.d).transpose(1, 2),
                    v_lin.view(bsz, s_q, self.h_kv, self.d).transpose(1, 2),
                ),
            )
            q_rot = _rec("prims", lambda: self._rope(q, cos, sin))
            k_rot = _rec("prims", lambda: self._rope(k, cos, sin))

            if kv_cache is not None:
                k_cache, v_cache = kv_cache
                s_kv = k_cache.shape[2]

                def _wkv():
                    k_cache[:, :, s_kv - s_q : s_kv, :] = k_rot
                    v_cache[:, :, s_kv - s_q : s_kv, :] = v

                _rec("glue", _wkv)
                attn_out = _rec("attn", lambda: self._attn(q_rot, k_cache, v_cache, is_causal))
            else:
                attn_out = _rec("attn", lambda: self._attn(q_rot, k_rot, v, is_causal))

            if self.rung == "S5a_fp8_legacy_m64":
                m_tok = bsz * s_q
                lmode = "fused" if m_tok <= 64 else "cublas"
                attn_flat = _rec("glue", lambda: attn_out.transpose(1, 2).contiguous().view(bsz, s_q, hidden))
                o_out = _rec("linears", lambda: self._fp8_gemm(attn_flat, w["o"].weight_fp8, None, w["o"].weight_scale, transpose_b=True, mode=lmode, out_dtype="bf16"))
                res = _rec("glue", lambda: x + o_out)
                h2 = _rec("prims", lambda: self._rmsnorm_unfused(res, self.w_norm2, 1e-6))
                gate = _rec("linears", lambda: self._fp8_gemm(h2, w["gate"].weight_fp8, None, w["gate"].weight_scale, transpose_b=True, mode=lmode, out_dtype="bf16"))
                up = _rec("linears", lambda: self._fp8_gemm(h2, w["up"].weight_fp8, None, w["up"].weight_scale, transpose_b=True, mode=lmode, out_dtype="bf16"))
                mlp_act = _rec("prims", lambda: self._swiglu_unfused(gate, up))
                down_out = _rec("linears", lambda: self._fp8_gemm(mlp_act, w["down"].weight_fp8, None, w["down"].weight_scale, transpose_b=True, mode=lmode, out_dtype="bf16"))
                _ = _rec("glue", lambda: res + down_out)
            elif self.rung in ("S4_pass2_shared_x", "S5a_pass2_shared_x"):
                attn_fp16, s_attn = _rec("glue", lambda: self._fused_trans_bhsd_pack(attn_out))
                if self.rung == "S4_pass2_shared_x":
                    res = _rec("linears", lambda: self._bf16_lin_px(attn_fp16, s_attn, w["o"], residual=x))
                    x2_fp16, s_x2 = _rec("prims", lambda: self._fused_rmsnorm_pack(res, self.w_norm2, 1e-6))
                    gate = _rec("linears", lambda: self._bf16_lin_px(x2_fp16, s_x2, w["gate"]))
                    up = _rec("linears", lambda: self._bf16_lin_px(x2_fp16, s_x2, w["up"]))
                    mlp_fp16, s_mlp = _rec("prims", lambda: self._fused_swiglu_pack(gate, up))
                    _ = _rec("linears", lambda: self._bf16_lin_px(mlp_fp16, s_mlp, w["down"], residual=res))
                else:
                    res = _rec("linears", lambda: w["o"].forward_prepacked_x(attn_fp16, s_attn, residual=x))
                    x2_fp16, s_x2 = _rec("prims", lambda: self._fused_rmsnorm_pack(res, self.w_norm2, 1e-6))
                    gate = _rec("linears", lambda: w["gate"].forward_prepacked_x(x2_fp16, s_x2))
                    up = _rec("linears", lambda: w["up"].forward_prepacked_x(x2_fp16, s_x2))
                    mlp_fp16, s_mlp = _rec("prims", lambda: self._fused_swiglu_pack(gate, up))
                    _ = _rec("linears", lambda: w["down"].forward_prepacked_x(mlp_fp16, s_mlp, residual=res))
            else:
                attn_fp16, s_attn = _rec("glue", lambda: self._fused_trans_bhsd_pack(attn_out))
                if self.rung == "S4_pass2_fused":
                    o_out = _rec("linears", lambda: self._bf16_lin_px(attn_fp16, s_attn, w["o"]))
                    res, x2_fp16, s_x2 = _rec("prims", lambda: self._fused_res_rmsnorm_pack(x, o_out, self.w_norm2, 1e-6))
                    mlp_fp16, s_mlp = _rec("linears", lambda: self._bf16_gu_px(x2_fp16, s_x2, w["gate_up"]))
                    _ = _rec("linears", lambda: self._bf16_lin_px(mlp_fp16, s_mlp, w["down"], residual=res))
                else:
                    o_out = _rec("linears", lambda: w["o"].forward_prepacked_x(attn_fp16, s_attn))
                    res, x2_fp16, s_x2 = _rec("prims", lambda: self._fused_res_rmsnorm_pack(x, o_out, self.w_norm2, 1e-6))
                    mlp_fp16, s_mlp = _rec("linears", lambda: self._fp8_gu_px(x2_fp16, s_x2, w["gate_up"]))
                    _ = _rec("linears", lambda: w["down"].forward_prepacked_x(mlp_fp16, s_mlp, residual=res))
            return evs

        for _ in range(warmup):
            _run_inst()
        torch.cuda.synchronize()

        buckets: dict[str, list[float]] = {"linears": [], "attn": [], "prims": [], "glue": []}
        for _ in range(samples):
            evs = _run_inst()
            torch.cuda.synchronize()
            tots = {"linears": 0.0, "attn": 0.0, "prims": 0.0, "glue": 0.0}
            for b_name, e0, e1 in evs:
                tots[b_name] += float(e0.elapsed_time(e1))
            for b_name, val in tots.items():
                buckets[b_name].append(val)

        lin = float(statistics.median(buckets["linears"]))
        att = float(statistics.median(buckets["attn"]))
        prm = float(statistics.median(buckets["prims"]))
        glu = float(statistics.median(buckets["glue"]))
        return InferenceBreakdown(lin, att, prm, glu, lin + att + prm + glu)


def run_pass2_shape(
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
) -> list[Pass2BlockRow]:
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
        ref_fp32 = run_fp32_block_ref(x, raw_cpu.to(device), cos_step, sin_step, is_causal=is_causal, kv_cache=ref_kv)
        del ref_kv
    _cleanup_cuda()

    s4_anchor = InferenceBlockRunner(raw_cpu, "S4_woven_bf16", device)
    s4_kv = (k_cache_base.clone(), v_cache_base.clone()) if use_kv_cache else None
    with torch.no_grad():
        s4_out_ref = s4_anchor.forward(x, cos_step, sin_step, is_causal=is_causal, kv_cache=s4_kv)

    s5a_out_ref: torch.Tensor | None = None
    s5a_base_ms: float | None = None
    s4_base_ms: float | None = None

    rows: list[Pass2BlockRow] = []

    for rung in rungs:
        _cleanup_cuda()
        if rung in ("S4_woven_bf16", "S5a_fp8_w8a16"):
            runner: Any = s4_anchor if rung == "S4_woven_bf16" else InferenceBlockRunner(raw_cpu, rung, device)
        else:
            runner = Pass2BlockRunner(raw_cpu, rung, device)

        kv_run = (k_cache_base.clone(), v_cache_base.clone()) if use_kv_cache else None

        with torch.no_grad():
            out = runner.forward(x, cos_step, sin_step, is_causal=is_causal, kv_cache=kv_run)
            if rung == "S5a_fp8_w8a16" or (rung == "S5a_fp8_legacy_m64" and s5a_out_ref is None):
                if rung == "S5a_fp8_w8a16":
                    s5a_out_ref = out.detach().clone()

            p_fp32 = compute_stack_parity(out, ref_fp32)
            base_ref = s5a_out_ref if (rung.startswith("S5a") and s5a_out_ref is not None) else s4_out_ref
            p_base = compute_stack_parity(out, base_ref)
            del out

            act_vram = _measure_peak_vram_mib(
                lambda: runner.forward(x, cos_step, sin_step, is_causal=is_causal, kv_cache=kv_run)
            )
            kv_vram = (_tensor_bytes(kv_run) / (1024.0 * 1024.0)) if kv_run is not None else 0.0
            w_vram = runner.weight_vram_mib + kv_vram

            if rung == "S4_woven_bf16":
                med_ms = _time_single_cuda(
                    lambda: runner.forward(x, cos_step, sin_step, is_causal=is_causal, kv_cache=kv_run),
                    warmup=warmup,
                    samples=samples,
                )
                anc_ms = med_ms
                s4_base_ms = med_ms
            else:
                abba = time_cuda_abba(
                    lambda: s4_anchor.forward(x, cos_step, sin_step, is_causal=is_causal, kv_cache=s4_kv),
                    lambda: runner.forward(x, cos_step, sin_step, is_causal=is_causal, kv_cache=kv_run),
                    warmup=warmup,
                    samples=samples,
                )
                anc_ms = abba.a_median_ms
                med_ms = abba.b_median_ms

            if rung == "S5a_fp8_legacy_m64" and s5a_base_ms is None:
                s5a_base_ms = med_ms
            elif rung == "S5a_fp8_w8a16" and s5a_base_ms is None:
                s5a_base_ms = med_ms

            bd = (
                runner.measure_breakdown(
                    x,
                    cos_step,
                    sin_step,
                    is_causal=is_causal,
                    kv_cache=kv_run,
                    warmup=max(2, warmup // 2),
                    samples=max(7, min(15, samples)),
                )
                if run_breakdown
                else None
            )

        sp_s4 = anc_ms / med_ms if med_ms > 0 else 1.0
        if rung.startswith("S4"):
            base_ms = anc_ms if s4_base_ms is None else anc_ms
            sp_base = base_ms / med_ms if med_ms > 0 else 1.0
        else:
            ref_ms = s5a_base_ms if s5a_base_ms is not None else med_ms
            sp_base = ref_ms / med_ms if med_ms > 0 else 1.0

        rows.append(
            Pass2BlockRow(
                workload=workload,
                shape_tag=shape_tag,
                rung=rung,
                median_ms=med_ms,
                anchor_s4_ms=anc_ms,
                speedup_vs_s4=sp_s4,
                speedup_vs_base=sp_base,
                weight_vram_mib=w_vram,
                act_peak_vram_mib=act_vram,
                non_finite=p_fp32.non_finite,
                cosine_fp32=p_fp32.cosine,
                rel_frob_fp32=p_fp32.rel_frob,
                rel_frob_vs_base=p_base.rel_frob,
                max_abs_vs_base=p_base.max_abs,
                breakdown=bd,
            )
        )
        if rung != "S4_woven_bf16":
            del runner
        del kv_run

    del s4_anchor, s4_kv, s4_out_ref, s5a_out_ref, ref_fp32, x, cos_all, sin_all, k_cache_base, v_cache_base
    _cleanup_cuda()
    return rows


def _print_block_rows(title: str, rows: list[Pass2BlockRow]) -> None:
    print(f"\n=== {title} ===")
    hdr = (
        f"{'Shape':20s} {'Rung':22s} | {'Med(ms)':>8s} {'AncS4':>8s} {'vsS4':>6s} {'vsBase':>7s} | "
        f"{'WtMiB':>5s} {'ActMiB':>7s} | {'cos':>7s} {'rf_fp32':>8s} {'maxDiff':>8s} {'NF':>2s} | "
        f"{'Lin':>6s} {'Attn':>5s} {'Prim':>5s} {'Glue':>5s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        bd = r.breakdown
        bd_s = (
            f"{bd.linears_ms:6.2f} {bd.attention_ms:5.2f} {bd.primitives_ms:5.2f} {bd.glue_ms:5.2f}"
            if bd is not None
            else "   --    --    --    --"
        )
        print(
            f"{r.shape_tag:20s} {r.rung:22s} | {r.median_ms:8.3f} {r.anchor_s4_ms:8.3f} "
            f"{r.speedup_vs_s4:5.3f}x {r.speedup_vs_base:6.3f}x | "
            f"{r.weight_vram_mib:5.0f} {r.act_peak_vram_mib:7.1f} | "
            f"{r.cosine_fp32:7.5f} {r.rel_frob_fp32:8.2e} {r.max_abs_vs_base:8.2e} {r.non_finite:2d} | {bd_s}"
        )


def prewarm_pass2_extensions() -> None:
    from carbons_kernels.bf16_sdpa import load_extension as load_sdpa
    from carbons_kernels.bf16_tc import load_extension as load_bf16
    from carbons_kernels.fp8_tc import load_extension as load_fp8
    from carbons_kernels.sage_sm75 import load_extension as load_sage

    load_bf16()
    load_fp8()
    load_sdpa()
    load_sage()


def main() -> None:
    parser = argparse.ArgumentParser(description="Pass #2B Prefill/DiT Fusion & fp8_tc(auto) Retune Benchmark")
    parser.add_argument("--samples", type=int, default=25)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--mode-sweep-only", action="store_true")
    parser.add_argument("--block-only", action="store_true")
    parser.add_argument("--skip-breakdown", action="store_true")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device("cuda")
    prewarm_pass2_extensions()

    telemetry_start = query_gpu_telemetry()
    print("=== GPU Telemetry (Start) ===")
    print(json.dumps(telemetry_start, indent=2))

    crossover_rows: list[CrossoverRow] = []
    block_rows: list[Pass2BlockRow] = []

    if not args.block_only:
        crossover_rows = run_fp8_crossover_sweep(warmup=args.warmup, samples=args.samples)

    if not args.mode_sweep_only:
        cpu_dev = torch.device("cpu")
        prefill_rungs = [
            "S4_woven_bf16",
            "S4_pass2_shared_x",
            "S4_pass2_fused",
            "S5a_fp8_w8a16",
            "S5a_pass2_shared_x",
            "S5a_pass2_fused",
        ]
        decode_rungs = [
            "S4_woven_bf16",
            "S4_pass2_shared_x",
            "S4_pass2_fused",
            "S5a_fp8_legacy_m64",
            "S5a_fp8_w8a16",
            "S5a_pass2_shared_x",
            "S5a_pass2_fused",
        ]

        # Workload A: Video DiT Non-Causal
        for h_cnt, hidden, mlp, label in (
            (24, 3072, 12288, "H24_3072"),
            (32, 4096, 11008, "H32_4096"),
        ):
            raw_dit = RawBlockWeights.create(hidden=hidden, mlp=mlp, h_q=h_cnt, h_kv=h_cnt, d=128, device=cpu_dev)
            for s_len in (2048, 4096, 8192):
                eff_samples = min(args.samples, 20) if s_len >= 8192 else args.samples
                eff_warmup = min(args.warmup, 5) if s_len >= 8192 else args.warmup
                sub = run_pass2_shape(
                    workload="Workload_A_DiT",
                    shape_tag=f"{label}_S{s_len}",
                    raw_cpu=raw_dit,
                    bsz=1,
                    s_q=s_len,
                    s_kv=s_len,
                    is_causal=False,
                    use_kv_cache=False,
                    rungs=prefill_rungs,
                    device=device,
                    warmup=eff_warmup,
                    samples=eff_samples,
                    run_breakdown=not args.skip_breakdown,
                )
                block_rows.extend(sub)
                _print_block_rows(f"Workload A (Video DiT): {label} S={s_len}", sub)
            del raw_dit

        # Workload B: LLM Causal Prefill & Decode M=1, 8, 32
        raw_llm = RawBlockWeights.create(hidden=4096, mlp=11008, h_q=32, h_kv=8, d=128, device=cpu_dev)
        for s_len in (2048, 4096):
            sub = run_pass2_shape(
                workload="Workload_B_LLM_Prefill",
                shape_tag=f"Prefill_S{s_len}",
                raw_cpu=raw_llm,
                bsz=1,
                s_q=s_len,
                s_kv=s_len,
                is_causal=True,
                use_kv_cache=False,
                rungs=prefill_rungs,
                device=device,
                warmup=args.warmup,
                samples=args.samples,
                run_breakdown=not args.skip_breakdown,
            )
            block_rows.extend(sub)
            _print_block_rows(f"Workload B (LLM Causal Prefill GQA 32/8): S={s_len}", sub)

        for m_batch in (1, 8, 32):
            sub = run_pass2_shape(
                workload="Workload_B_LLM_Decode",
                shape_tag=f"Decode_M{m_batch}_Skv2048",
                raw_cpu=raw_llm,
                bsz=m_batch,
                s_q=1,
                s_kv=2048,
                is_causal=False,
                use_kv_cache=True,
                rungs=decode_rungs,
                device=device,
                warmup=args.warmup,
                samples=args.samples,
                run_breakdown=not args.skip_breakdown,
            )
            block_rows.extend(sub)
            _print_block_rows(f"Workload B (LLM KV-Cached Decode GQA 32/8): M={m_batch}, S_kv=2048", sub)
        del raw_llm

    telemetry_end = query_gpu_telemetry()
    print("\n=== GPU Telemetry (End) ===")
    print(json.dumps(telemetry_end, indent=2))

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "samples": args.samples,
            "warmup": args.warmup,
            "telemetry_start": telemetry_start,
            "telemetry_end": telemetry_end,
            "crossover": [asdict(r) for r in crossover_rows],
            "blocks": [asdict(r) for r in block_rows],
        }
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
