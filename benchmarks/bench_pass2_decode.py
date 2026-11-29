"""Pass #2A Decode Crown Jewel ABBA Benchmark & Ablation Suite (`sage_sm75` + `mxfp4_tc`).

Evaluates Workload B autoregressive LLM decode (`GQA 32/8`, `hidden=4096, mlp=11008, D=128`)
across `M in {1, 8, 32}` and `S_kv in {2048, 4096}` (plus `S_kv = 8192` scaling & `D = 64/128`
attention / projection micro-ablations and `smooth_k` channel-mean trade-off measurements):

Rungs compared via uninstrumented paired ABBA CUDA events anchored against `S5b_mxfp4_imma`:
  - `S0_stock_bf16`: Stock PyTorch BF16 baseline
  - `S5b_mxfp4_imma`: Pass #1 decode baseline (7 MXFP4 projections + full-KV Sage re-quantization)
  - `P2_sage_kvcache`: + Incremental `SageKVCache` + GQA-grouped Split-KV decode (7 linears)
  - `P2_fused_qkv_gateup`: + Fused `QKV` & Fused `Gate+Up` (4 linears + separate `turing_bf16_swiglu`)
  - `P2_fused_qkv_swiglu`: + Fused `QKV` & Fused `Gate+Up -> SwiGLU` epilogue (4 linears, 0 SwiGLU launch)
  - `P2_hmma_fused_swiglu`: Lossless `hmma` counterpart with `SageKVCache` + Split-KV + Fused QKV/SwiGLU
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import statistics
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch
import torch.nn.functional as F

from benchmarks.stack_bench import (
    InferenceBlockRunner,
    InferenceBreakdown,
    RawBlockWeights,
    _measure_peak_vram_mib,
    _tensor_bytes,
    _time_single_cuda,
    compute_stack_parity,
    fp32_sdpa_reference,
    query_gpu_telemetry,
    run_fp32_block_ref,
)
from carbons_kernels.bf16_sdpa import (
    load_extension as load_sdpa_ext,
    turing_bf16_rmsnorm,
    turing_bf16_rope,
    turing_bf16_sdpa,
    turing_bf16_swiglu,
)
from carbons_kernels.common.bench_harness import time_cuda_abba
from carbons_kernels.mxfp4_tc import FusedMXFP4Linear, TuringMXFP4Linear, load_extension as load_mxfp4_ext
from carbons_kernels.sage_sm75 import (
    SageKVCache,
    load_extension as load_sage_ext,
    turing_sage_attention,
    turing_sage_attention_kvcache,
)


@dataclass(frozen=True)
class DecodeAblationRow:
    shape_tag: str
    m_batch: int
    s_kv: int
    rung: str
    median_ms: float
    anchor_s5b_ms: float
    speedup_vs_s0: float
    speedup_vs_s5b: float
    weight_vram_mib: float
    kv_vram_mib: float
    act_peak_vram_mib: float
    non_finite: int
    cosine: float
    rel_frob: float
    max_abs: float
    breakdown: InferenceBreakdown | None


class Pass2DecodeBlockRunner:
    """Single-block LLM decode runner supporting incremental `SageKVCache` + fused `mxfp4_tc` projections."""

    def __init__(
        self,
        raw: RawBlockWeights,
        *,
        mode: str = "imma",
        fused_linears: bool = True,
        fuse_swiglu_epilogue: bool = True,
        device: torch.device,
    ) -> None:
        self.mode = mode
        self.fused_linears = fused_linears
        self.fuse_swiglu_epilogue = fuse_swiglu_epilogue and fused_linears
        self.hidden = raw.hidden
        self.mlp = raw.mlp
        self.h_q = raw.h_q
        self.h_kv = raw.h_kv
        self.d = raw.d

        self.w_norm1 = raw.w_norm1.to(device).contiguous()
        self.w_norm2 = raw.w_norm2.to(device).contiguous()

        w_q = raw.w_q.to(device)
        w_k = raw.w_k.to(device)
        w_v = raw.w_v.to(device)
        w_o = raw.w_o.to(device)
        w_gate = raw.w_gate.to(device)
        w_up = raw.w_up.to(device)
        w_down = raw.w_down.to(device)

        self._proj_objs: dict[str, Any] = {}
        if fused_linears:
            self.qkv_proj = FusedMXFP4Linear.from_weights([w_q, w_k, w_v], fmt="mxfp4", mode=mode)
            self.o_proj = TuringMXFP4Linear.from_weight(w_o, fmt="mxfp4", mode=mode)
            self.gate_up_proj = FusedMXFP4Linear.from_weights(
                [w_gate, w_up],
                fmt="mxfp4",
                mode=mode,
                fuse_swiglu=self.fuse_swiglu_epilogue,
            )
            self.down_proj = TuringMXFP4Linear.from_weight(w_down, fmt="mxfp4", mode=mode)
            self._proj_objs = {
                "qkv": self.qkv_proj,
                "o": self.o_proj,
                "gate_up": self.gate_up_proj,
                "down": self.down_proj,
            }
        else:
            self.q_proj = TuringMXFP4Linear.from_weight(w_q, fmt="mxfp4", mode=mode)
            self.k_proj = TuringMXFP4Linear.from_weight(w_k, fmt="mxfp4", mode=mode)
            self.v_proj = TuringMXFP4Linear.from_weight(w_v, fmt="mxfp4", mode=mode)
            self.o_proj = TuringMXFP4Linear.from_weight(w_o, fmt="mxfp4", mode=mode)
            self.gate_proj = TuringMXFP4Linear.from_weight(w_gate, fmt="mxfp4", mode=mode)
            self.up_proj = TuringMXFP4Linear.from_weight(w_up, fmt="mxfp4", mode=mode)
            self.down_proj = TuringMXFP4Linear.from_weight(w_down, fmt="mxfp4", mode=mode)
            self._proj_objs = {
                "q": self.q_proj,
                "k": self.k_proj,
                "v": self.v_proj,
                "o": self.o_proj,
                "gate": self.gate_proj,
                "up": self.up_proj,
                "down": self.down_proj,
            }

    @property
    def weight_vram_mib(self) -> float:
        nbytes = _tensor_bytes(self.w_norm1) + _tensor_bytes(self.w_norm2) + _tensor_bytes(self._proj_objs)
        return nbytes / (1024.0 * 1024.0)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        sage_cache: SageKVCache,
        write_pos: int,
        is_causal: bool = False,
    ) -> torch.Tensor:
        bsz, s_q, hidden = x.shape
        h1 = turing_bf16_rmsnorm(x, self.w_norm1, 1e-6)

        if self.fused_linears:
            q_lin, k_lin, v_lin = self.qkv_proj(h1, out_dtype="bf16")  # type: ignore[misc]
        else:
            q_lin = self.q_proj(h1, out_dtype="bf16")
            k_lin = self.k_proj(h1, out_dtype="bf16")
            v_lin = self.v_proj(h1, out_dtype="bf16")

        q = q_lin.view(bsz, s_q, self.h_q, self.d).transpose(1, 2)
        k = k_lin.view(bsz, s_q, self.h_kv, self.d).transpose(1, 2)
        v = v_lin.view(bsz, s_q, self.h_kv, self.d).transpose(1, 2)

        q_rot = turing_bf16_rope(q, cos, sin)
        k_rot = turing_bf16_rope(k, cos, sin)

        attn_out = turing_sage_attention_kvcache(
            q_rot,
            sage_cache,
            k_new=k_rot,
            v_new=v,
            pos=write_pos,
            is_causal=is_causal,
        )
        attn_flat = attn_out.transpose(1, 2).contiguous().view(bsz, s_q, hidden)
        res = x + self.o_proj(attn_flat, out_dtype="bf16")

        h2 = turing_bf16_rmsnorm(res, self.w_norm2, 1e-6)
        if self.fused_linears:
            if self.fuse_swiglu_epilogue:
                mlp_act = self.gate_up_proj(h2, out_dtype="bf16")  # type: ignore[assignment]
            else:
                gate, up = self.gate_up_proj(h2, out_dtype="bf16")  # type: ignore[misc]
                mlp_act = turing_bf16_swiglu(gate, up)
        else:
            gate = self.gate_proj(h2, out_dtype="bf16")
            up = self.up_proj(h2, out_dtype="bf16")
            mlp_act = turing_bf16_swiglu(gate, up)

        return res + self.down_proj(mlp_act, out_dtype="bf16")

    def measure_breakdown(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        sage_cache: SageKVCache,
        write_pos: int,
        is_causal: bool = False,
        warmup: int = 5,
        samples: int = 15,
    ) -> InferenceBreakdown:
        bsz, s_q, hidden = x.shape

        def _run_instrumented() -> list[tuple[str, torch.cuda.Event, torch.cuda.Event]]:
            evs: list[tuple[str, torch.cuda.Event, torch.cuda.Event]] = []

            def _rec(bucket: str, fn: Callable[[], Any]) -> Any:
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e0.record()
                val = fn()
                e1.record()
                evs.append((bucket, e0, e1))
                return val

            h1 = _rec("prims", lambda: turing_bf16_rmsnorm(x, self.w_norm1, 1e-6))
            if self.fused_linears:
                q_lin, k_lin, v_lin = _rec("linears", lambda: self.qkv_proj(h1, out_dtype="bf16"))
            else:
                q_lin = _rec("linears", lambda: self.q_proj(h1, out_dtype="bf16"))
                k_lin = _rec("linears", lambda: self.k_proj(h1, out_dtype="bf16"))
                v_lin = _rec("linears", lambda: self.v_proj(h1, out_dtype="bf16"))

            def _prep_qkv():
                return (
                    q_lin.view(bsz, s_q, self.h_q, self.d).transpose(1, 2),
                    k_lin.view(bsz, s_q, self.h_kv, self.d).transpose(1, 2),
                    v_lin.view(bsz, s_q, self.h_kv, self.d).transpose(1, 2),
                )

            q, k, v = _rec("glue", _prep_qkv)
            q_rot = _rec("prims", lambda: turing_bf16_rope(q, cos, sin))
            k_rot = _rec("prims", lambda: turing_bf16_rope(k, cos, sin))

            _rec("glue", lambda: sage_cache.update(k_rot, v, pos=write_pos))
            attn_out = _rec(
                "attn",
                lambda: turing_sage_attention_kvcache(q_rot, sage_cache, is_causal=is_causal),
            )
            attn_flat = _rec("glue", lambda: attn_out.transpose(1, 2).contiguous().view(bsz, s_q, hidden))
            o_out = _rec("linears", lambda: self.o_proj(attn_flat, out_dtype="bf16"))
            res = _rec("glue", lambda: x + o_out)

            h2 = _rec("prims", lambda: turing_bf16_rmsnorm(res, self.w_norm2, 1e-6))
            if self.fused_linears:
                if self.fuse_swiglu_epilogue:
                    mlp_act = _rec("linears", lambda: self.gate_up_proj(h2, out_dtype="bf16"))
                else:
                    gate, up = _rec("linears", lambda: self.gate_up_proj(h2, out_dtype="bf16"))
                    mlp_act = _rec("prims", lambda: turing_bf16_swiglu(gate, up))
            else:
                gate = _rec("linears", lambda: self.gate_proj(h2, out_dtype="bf16"))
                up = _rec("linears", lambda: self.up_proj(h2, out_dtype="bf16"))
                mlp_act = _rec("prims", lambda: turing_bf16_swiglu(gate, up))

            down_out = _rec("linears", lambda: self.down_proj(mlp_act, out_dtype="bf16"))
            _ = _rec("glue", lambda: res + down_out)
            return evs

        for _ in range(warmup):
            _run_instrumented()
        torch.cuda.synchronize()

        buckets: dict[str, list[float]] = {"linears": [], "attn": [], "prims": [], "glue": []}
        for _ in range(samples):
            evs = _run_instrumented()
            torch.cuda.synchronize()
            totals = {"linears": 0.0, "attn": 0.0, "prims": 0.0, "glue": 0.0}
            for name, e0, e1 in evs:
                totals[name] += float(e0.elapsed_time(e1))
            for name, val in totals.items():
                buckets[name].append(val)

        lin_ms = float(statistics.median(buckets["linears"]))
        att_ms = float(statistics.median(buckets["attn"]))
        prm_ms = float(statistics.median(buckets["prims"]))
        glu_ms = float(statistics.median(buckets["glue"]))
        return InferenceBreakdown(
            linears_ms=lin_ms,
            attention_ms=att_ms,
            primitives_ms=prm_ms,
            glue_ms=glu_ms,
            sum_ms=lin_ms + att_ms + prm_ms + glu_ms,
        )


def _cleanup() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_decode_block_ablation(
    raw_cpu: RawBlockWeights,
    m_batch: int,
    s_kv: int,
    device: torch.device,
    warmup: int,
    samples: int,
) -> list[DecodeAblationRow]:
    s_q = 1
    shape_tag = f"M{m_batch}_Skv{s_kv}"
    gen = torch.Generator(device="cpu")
    gen.manual_seed(20261130 + m_batch * 31 + s_q * 7 + raw_cpu.hidden + s_kv)

    x = torch.randn(m_batch, s_q, raw_cpu.hidden, generator=gen, dtype=torch.bfloat16).to(device)
    angles = torch.randn(s_kv, raw_cpu.d, generator=gen, dtype=torch.float32).to(device)
    cos_step = torch.cos(angles[s_kv - s_q : s_kv, :]).to(torch.bfloat16).contiguous()
    sin_step = torch.sin(angles[s_kv - s_q : s_kv, :]).to(torch.bfloat16).contiguous()
    k_cache_base = torch.randn(m_batch, raw_cpu.h_kv, s_kv, raw_cpu.d, generator=gen, dtype=torch.bfloat16).to(device)
    v_cache_base = torch.randn(m_batch, raw_cpu.h_kv, s_kv, raw_cpu.d, generator=gen, dtype=torch.bfloat16).to(device)

    with torch.no_grad():
        ref_kv = (k_cache_base.clone(), v_cache_base.clone())
        ref_out = run_fp32_block_ref(x, raw_cpu.to(device), cos_step, sin_step, is_causal=False, kv_cache=ref_kv)
        del ref_kv
    _cleanup()

    # Anchor rung: Baseline S5b_mxfp4_imma from stack_bench.py
    s5b_runner = InferenceBlockRunner(raw_cpu, "S5b_mxfp4_imma", device)
    s5b_kv = (k_cache_base.clone(), v_cache_base.clone())

    # Stock S0 rung
    s0_runner = InferenceBlockRunner(raw_cpu, "S0_stock_bf16", device)
    s0_kv = (k_cache_base.clone(), v_cache_base.clone())

    rows: list[DecodeAblationRow] = []

    with torch.no_grad():
        # 1. Measure S0_stock_bf16 vs S5b anchor
        out_s0 = s0_runner.forward(x, cos_step, sin_step, is_causal=False, kv_cache=s0_kv)
        p_s0 = compute_stack_parity(out_s0, ref_out)
        del out_s0
        act_s0 = _measure_peak_vram_mib(
            lambda: s0_runner.forward(x, cos_step, sin_step, is_causal=False, kv_cache=s0_kv)
        )
        abba_s0 = time_cuda_abba(
            lambda: s5b_runner.forward(x, cos_step, sin_step, is_causal=False, kv_cache=s5b_kv),
            lambda: s0_runner.forward(x, cos_step, sin_step, is_causal=False, kv_cache=s0_kv),
            warmup=warmup,
            samples=samples,
        )
        bd_s0 = s0_runner.measure_breakdown(
            x, cos_step, sin_step, is_causal=False, kv_cache=s0_kv, warmup=max(2, warmup // 2), samples=min(15, samples)
        )
        s0_ms = abba_s0.b_median_ms
        kv_bf16_mib = _tensor_bytes(s0_kv) / (1024.0 * 1024.0)
        rows.append(
            DecodeAblationRow(
                shape_tag=shape_tag,
                m_batch=m_batch,
                s_kv=s_kv,
                rung="S0_stock_bf16",
                median_ms=s0_ms,
                anchor_s5b_ms=abba_s0.a_median_ms,
                speedup_vs_s0=1.0,
                speedup_vs_s5b=abba_s0.a_median_ms / s0_ms,
                weight_vram_mib=s0_runner.weight_vram_mib,
                kv_vram_mib=kv_bf16_mib,
                act_peak_vram_mib=act_s0,
                non_finite=p_s0.non_finite,
                cosine=p_s0.cosine,
                rel_frob=p_s0.rel_frob,
                max_abs=p_s0.max_abs,
                breakdown=bd_s0,
            )
        )
        del s0_runner, s0_kv
        _cleanup()

        # 2. Measure S5b_mxfp4_imma baseline
        out_s5b = s5b_runner.forward(x, cos_step, sin_step, is_causal=False, kv_cache=s5b_kv)
        p_s5b = compute_stack_parity(out_s5b, ref_out)
        del out_s5b
        act_s5b = _measure_peak_vram_mib(
            lambda: s5b_runner.forward(x, cos_step, sin_step, is_causal=False, kv_cache=s5b_kv)
        )
        s5b_ms = _time_single_cuda(
            lambda: s5b_runner.forward(x, cos_step, sin_step, is_causal=False, kv_cache=s5b_kv),
            warmup=warmup,
            samples=samples,
        )
        bd_s5b = s5b_runner.measure_breakdown(
            x,
            cos_step,
            sin_step,
            is_causal=False,
            kv_cache=s5b_kv,
            warmup=max(2, warmup // 2),
            samples=min(15, samples),
        )
        rows.append(
            DecodeAblationRow(
                shape_tag=shape_tag,
                m_batch=m_batch,
                s_kv=s_kv,
                rung="S5b_mxfp4_imma",
                median_ms=s5b_ms,
                anchor_s5b_ms=s5b_ms,
                speedup_vs_s0=s0_ms / s5b_ms,
                speedup_vs_s5b=1.0,
                weight_vram_mib=s5b_runner.weight_vram_mib,
                kv_vram_mib=kv_bf16_mib,
                act_peak_vram_mib=act_s5b,
                non_finite=p_s5b.non_finite,
                cosine=p_s5b.cosine,
                rel_frob=p_s5b.rel_frob,
                max_abs=p_s5b.max_abs,
                breakdown=bd_s5b,
            )
        )

        # Build shared pre-quantized SageKVCache initialized from prefix [0 .. s_kv - 1)
        sage_cache = SageKVCache.from_prefill(
            k_cache_base[:, :, : s_kv - s_q, :],
            v_cache_base[:, :, : s_kv - s_q, :],
            max_seq_len=s_kv,
            smooth_k=True,
        )
        write_pos = s_kv - s_q

        pass2_specs = [
            ("P2_sage_kvcache", "imma", False, False),
            ("P2_fused_qkv_gateup", "imma", True, False),
            ("P2_fused_qkv_swiglu", "imma", True, True),
            ("P2_hmma_fused_swiglu", "hmma", True, True),
        ]

        for rung_name, mx_mode, fused_lin, fuse_sw in pass2_specs:
            _cleanup()
            p2_runner = Pass2DecodeBlockRunner(
                raw_cpu,
                mode=mx_mode,
                fused_linears=fused_lin,
                fuse_swiglu_epilogue=fuse_sw,
                device=device,
            )
            out_p2 = p2_runner.forward(x, cos_step, sin_step, sage_cache, write_pos, is_causal=False)
            parity_p2 = compute_stack_parity(out_p2, ref_out)
            del out_p2

            act_p2 = _measure_peak_vram_mib(
                lambda: p2_runner.forward(x, cos_step, sin_step, sage_cache, write_pos, is_causal=False)
            )
            abba = time_cuda_abba(
                lambda: s5b_runner.forward(x, cos_step, sin_step, is_causal=False, kv_cache=s5b_kv),
                lambda: p2_runner.forward(x, cos_step, sin_step, sage_cache, write_pos, is_causal=False),
                warmup=warmup,
                samples=samples,
            )
            bd_p2 = p2_runner.measure_breakdown(
                x,
                cos_step,
                sin_step,
                sage_cache,
                write_pos,
                is_causal=False,
                warmup=max(2, warmup // 2),
                samples=min(15, samples),
            )

            rows.append(
                DecodeAblationRow(
                    shape_tag=shape_tag,
                    m_batch=m_batch,
                    s_kv=s_kv,
                    rung=rung_name,
                    median_ms=abba.b_median_ms,
                    anchor_s5b_ms=abba.a_median_ms,
                    speedup_vs_s0=s0_ms / abba.b_median_ms,
                    speedup_vs_s5b=abba.speedup_b_over_a,
                    weight_vram_mib=p2_runner.weight_vram_mib,
                    kv_vram_mib=sage_cache.memory_mib,
                    act_peak_vram_mib=act_p2,
                    non_finite=parity_p2.non_finite,
                    cosine=parity_p2.cosine,
                    rel_frob=parity_p2.rel_frob,
                    max_abs=parity_p2.max_abs,
                    breakdown=bd_p2,
                )
            )
            del p2_runner

    del s5b_runner, s5b_kv, sage_cache, ref_out, x, angles, cos_step, sin_step, k_cache_base, v_cache_base
    _cleanup()
    return rows


def run_attention_micro_ablation(device: torch.device, warmup: int, samples: int) -> list[dict[str, Any]]:
    print("\n=== Micro-Ablation 1: Standalone Decode Attention (`S_q=1, GQA 32/8`) ===")
    hdr = (
        f"{'Shape (M, Skv, D)':22s} | {'SageFull':>9s} {'Scratch':>8s} | {'FlashBF16':>9s} | "
        f"{'SplitKV=1':>9s} {'SplitAuto':>9s} {'Scratch':>8s} {'vsFull':>7s} {'vsFlsh':>7s} | {'cos':>8s}"
    )
    print(hdr)
    print("-" * len(hdr))

    results: list[dict[str, Any]] = []
    configs = [
        (1, 2048, 128),
        (8, 2048, 128),
        (32, 2048, 128),
        (1, 4096, 128),
        (8, 4096, 128),
        (32, 4096, 128),
        (1, 8192, 128),
        (8, 8192, 128),
        (1, 8192, 64),
        (8, 8192, 64),
    ]
    torch.manual_seed(20261128)
    for m, s_kv, d in configs:
        _cleanup()
        q = torch.randn(m, 32, 1, d, device=device, dtype=torch.bfloat16)
        k_full = torch.randn(m, 8, s_kv, d, device=device, dtype=torch.bfloat16)
        v_full = torch.randn(m, 8, s_kv, d, device=device, dtype=torch.bfloat16)
        k_new = k_full[:, :, s_kv - 1 : s_kv, :].contiguous()
        v_new = v_full[:, :, s_kv - 1 : s_kv, :].contiguous()

        with torch.no_grad():
            ref = fp32_sdpa_reference(q, k_full, v_full, is_causal=False)
            cache = SageKVCache.from_prefill(
                k_full[:, :, : s_kv - 1, :],
                v_full[:, :, : s_kv - 1, :],
                max_seq_len=s_kv,
                smooth_k=True,
            )
            out_auto = turing_sage_attention_kvcache(q, cache, k_new=k_new, v_new=v_new, pos=s_kv - 1, num_splits=0)
            par = compute_stack_parity(out_auto, ref)
            del ref, out_auto

            fn_full = lambda: turing_sage_attention(q, k_full, v_full, is_causal=False, smooth_k=True)
            fn_flash = lambda: turing_bf16_sdpa(q, k_full, v_full, is_causal=False, mode="flash")
            fn_sp1 = lambda: turing_sage_attention_kvcache(
                q, cache, k_new=k_new, v_new=v_new, pos=s_kv - 1, num_splits=1
            )
            fn_auto = lambda: turing_sage_attention_kvcache(
                q, cache, k_new=k_new, v_new=v_new, pos=s_kv - 1, num_splits=0
            )

            scr_full = _measure_peak_vram_mib(fn_full)
            scr_auto = _measure_peak_vram_mib(fn_auto)

            abba_full = time_cuda_abba(fn_full, fn_auto, warmup=warmup, samples=samples)
            abba_flsh = time_cuda_abba(fn_flash, fn_auto, warmup=warmup, samples=samples)
            abba_sp1 = time_cuda_abba(fn_sp1, fn_auto, warmup=warmup, samples=samples)

            tag = f"M={m:2d} Skv={s_kv:4d} D={d:3d}"
            print(
                f"{tag:22s} | {abba_full.a_median_ms:7.3f}ms {scr_full:7.1f}M | {abba_flsh.a_median_ms:7.3f}ms | "
                f"{abba_sp1.a_median_ms:7.3f}ms {abba_full.b_median_ms:7.3f}ms {scr_auto:7.2f}M "
                f"{abba_full.speedup_b_over_a:6.2f}x {abba_flsh.speedup_b_over_a:6.2f}x | {par.cosine:8.5f}"
            )
            results.append(
                {
                    "m_batch": m,
                    "s_kv": s_kv,
                    "head_dim": d,
                    "sage_full_requant_ms": abba_full.a_median_ms,
                    "sage_full_scratch_mib": scr_full,
                    "flash_bf16_ms": abba_flsh.a_median_ms,
                    "sage_kvcache_split1_ms": abba_sp1.a_median_ms,
                    "sage_kvcache_split_auto_ms": abba_full.b_median_ms,
                    "sage_kvcache_scratch_mib": scr_auto,
                    "speedup_vs_full": abba_full.speedup_b_over_a,
                    "speedup_vs_flash": abba_flsh.speedup_b_over_a,
                    "cosine": par.cosine,
                    "rel_frob": par.rel_frob,
                }
            )
        del q, k_full, v_full, k_new, v_new, cache
    _cleanup()
    return results


def run_mxfp4_fusion_micro_ablation(device: torch.device, warmup: int, samples: int) -> list[dict[str, Any]]:
    print("\n=== Micro-Ablation 2: `mxfp4_tc` Fused QKV & Gate+Up / SwiGLU Projections (`4096 / 11008`) ===")
    hdr = (
        f"{'Mode':5s} {'M':>3s} | {'Q+K+V(3)':>9s} {'FusedQKV':>9s} {'Speedup':>8s} | "
        f"{'G+U+Sw(3)':>10s} {'FG+U+Sw(2)':>10s} {'FusedSwi(1)':>11s} {'Swi_vs_3':>8s} {'Swi_vs_2':>8s}"
    )
    print(hdr)
    print("-" * len(hdr))

    torch.manual_seed(20261128)
    w_q = torch.randn(4096, 4096, device=device, dtype=torch.bfloat16) * (1.0 / 64.0)
    w_k = torch.randn(1024, 4096, device=device, dtype=torch.bfloat16) * (1.0 / 64.0)
    w_v = torch.randn(1024, 4096, device=device, dtype=torch.bfloat16) * (1.0 / 64.0)
    w_gate = torch.randn(11008, 4096, device=device, dtype=torch.bfloat16) * (1.0 / 64.0)
    w_up = torch.randn(11008, 4096, device=device, dtype=torch.bfloat16) * (1.0 / 64.0)

    out_rows: list[dict[str, Any]] = []
    for mode in ("imma", "hmma"):
        q_m = TuringMXFP4Linear.from_weight(w_q, fmt="mxfp4", mode=mode)
        k_m = TuringMXFP4Linear.from_weight(w_k, fmt="mxfp4", mode=mode)
        v_m = TuringMXFP4Linear.from_weight(w_v, fmt="mxfp4", mode=mode)
        qkv_m = FusedMXFP4Linear.from_weights([w_q, w_k, w_v], fmt="mxfp4", mode=mode)

        g_m = TuringMXFP4Linear.from_weight(w_gate, fmt="mxfp4", mode=mode)
        u_m = TuringMXFP4Linear.from_weight(w_up, fmt="mxfp4", mode=mode)
        gu_m = FusedMXFP4Linear.from_weights([w_gate, w_up], fmt="mxfp4", mode=mode, fuse_swiglu=False)
        gusw_m = FusedMXFP4Linear.from_weights([w_gate, w_up], fmt="mxfp4", mode=mode, fuse_swiglu=True)

        for m_batch in (1, 8, 32):
            x = torch.randn(m_batch, 1, 4096, device=device, dtype=torch.bfloat16)
            with torch.no_grad():
                fn_qkv_sep = lambda: (q_m(x, out_dtype="bf16"), k_m(x, out_dtype="bf16"), v_m(x, out_dtype="bf16"))
                fn_qkv_fus = lambda: qkv_m(x, out_dtype="bf16")
                abba_qkv = time_cuda_abba(fn_qkv_sep, fn_qkv_fus, warmup=warmup, samples=samples)

                fn_mlp_3 = lambda: turing_bf16_swiglu(g_m(x, out_dtype="bf16"), u_m(x, out_dtype="bf16"))

                def _fn_mlp_2():
                    g, u = gu_m(x, out_dtype="bf16")
                    return turing_bf16_swiglu(g, u)

                fn_mlp_1 = lambda: gusw_m(x, out_dtype="bf16")

                abba_3_1 = time_cuda_abba(fn_mlp_3, fn_mlp_1, warmup=warmup, samples=samples)
                abba_2_1 = time_cuda_abba(_fn_mlp_2, fn_mlp_1, warmup=warmup, samples=samples)

                print(
                    f"{mode:5s} {m_batch:3d} | {abba_qkv.a_median_ms:7.4f}ms {abba_qkv.b_median_ms:7.4f}ms "
                    f"{abba_qkv.speedup_b_over_a:7.2f}x | "
                    f"{abba_3_1.a_median_ms:8.4f}ms {abba_2_1.a_median_ms:8.4f}ms {abba_2_1.b_median_ms:9.4f}ms "
                    f"{abba_3_1.speedup_b_over_a:7.2f}x {abba_2_1.speedup_b_over_a:7.2f}x"
                )
                out_rows.append(
                    {
                        "mode": mode,
                        "m_batch": m_batch,
                        "qkv_sep_ms": abba_qkv.a_median_ms,
                        "qkv_fused_ms": abba_qkv.b_median_ms,
                        "qkv_speedup": abba_qkv.speedup_b_over_a,
                        "mlp_sep3_ms": abba_3_1.a_median_ms,
                        "mlp_fused_gu2_ms": abba_2_1.a_median_ms,
                        "mlp_fused_swiglu1_ms": abba_2_1.b_median_ms,
                        "swiglu_vs_sep3": abba_3_1.speedup_b_over_a,
                        "swiglu_vs_gu2": abba_2_1.speedup_b_over_a,
                    }
                )
        del q_m, k_m, v_m, qkv_m, g_m, u_m, gu_m, gusw_m
    del w_q, w_k, w_v, w_gate, w_up
    _cleanup()
    return out_rows


def run_smooth_k_tradeoff_study(device: torch.device) -> list[dict[str, Any]]:
    print("\n=== Study 3: `SageKVCache` K-Smoothing (`smooth_k` Frozen Prefill Mean vs Unsmoothed vs Running Mean) ===")
    torch.manual_seed(20261128)
    b, h_q, h_kv, s_prefill, gen_steps, d = 1, 32, 8, 1024, 256, 128
    s_total = s_prefill + gen_steps

    q = torch.randn(b, h_q, 1, d, device=device, dtype=torch.bfloat16)
    v = torch.randn(b, h_kv, s_total, d, device=device, dtype=torch.bfloat16)

    # Case 1: Stationary RoPE/LLM per-head channel bias (+18 / -15 DC channel offset)
    k_bias = torch.randn(b, h_kv, 1, d, device=device, dtype=torch.float32) * 6.0
    k_bias[..., :4] = 18.0
    k_bias[..., 4:8] = -15.0
    k_stat = (torch.randn(b, h_kv, s_total, d, device=device, dtype=torch.float32) + k_bias).to(torch.bfloat16)

    # Case 2: Stationary bias + gradual linear channel mean drift across generation steps
    drift = torch.linspace(0.0, 1.0, s_total, device=device, dtype=torch.float32).view(1, 1, s_total, 1)
    k_drift_vec = torch.randn(b, h_kv, 1, d, device=device, dtype=torch.float32) * 3.0
    k_drift = (k_stat.float() + drift * k_drift_vec).to(torch.bfloat16)

    study_rows: list[dict[str, Any]] = []
    for label, k_seq in (("stationary_biased_K", k_stat), ("drifting_biased_K", k_drift)):
        with torch.no_grad():
            ref = fp32_sdpa_reference(q, k_seq, v, is_causal=False)

            # A. Full-sequence oracle smooth_k (re-quantizes all S_total tokens)
            out_oracle = turing_sage_attention(q, k_seq, v, is_causal=False, smooth_k=True)
            p_oracle = compute_stack_parity(out_oracle, ref)

            # B. SageKVCache smooth_k=False (unsmoothed)
            c_un = SageKVCache.from_prefill(
                k_seq[:, :, :s_prefill, :], v[:, :, :s_prefill, :], max_seq_len=s_total, smooth_k=False
            )
            for t in range(s_prefill, s_total):
                c_un.append(k_seq[:, :, t : t + 1, :], v[:, :, t : t + 1, :])
            out_un = turing_sage_attention_kvcache(q, c_un)
            p_un = compute_stack_parity(out_un, ref)

            # C. SageKVCache smooth_k=True (frozen prefill mean_k -> exact softmax invariance!)
            c_sm = SageKVCache.from_prefill(
                k_seq[:, :, :s_prefill, :], v[:, :, :s_prefill, :], max_seq_len=s_total, smooth_k=True
            )
            for t in range(s_prefill, s_total):
                c_sm.append(k_seq[:, :, t : t + 1, :], v[:, :, t : t + 1, :])
            out_sm = turing_sage_attention_kvcache(q, c_sm)
            p_sm = compute_stack_parity(out_sm, ref)

            # D. Naive uncompensated running-mean simulation (subtracting step-varying mu_t without logit correction)
            kf = k_seq.float()
            cumsum = kf.cumsum(dim=2)
            counts = torch.arange(1, s_total + 1, device=device, dtype=torch.float32).view(1, 1, s_total, 1)
            mu_running = cumsum / counts
            # Prefill uses mu at s_prefill, decode tokens use changing mu_t -> breaks softmax invariance!
            mu_used = mu_running.clone()
            mu_used[:, :, :s_prefill, :] = kf[:, :, :s_prefill, :].mean(dim=2, keepdim=True)
            k_centered_naive = kf - mu_used
            amax_k = k_centered_naive.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
            k_q_naive = torch.clamp(torch.round(k_centered_naive / (amax_k / 127.0)), -127, 127) * (amax_k / 127.0)
            out_running = fp32_sdpa_reference(q, k_q_naive, v, is_causal=False)
            p_running = compute_stack_parity(out_running, ref)

            print(
                f"  [{label:20s}] "
                f"unsmooth: cos={p_un.cosine:.6f} rf={p_un.rel_frob:.3e} | "
                f"naive_running_mu: cos={p_running.cosine:.6f} rf={p_running.rel_frob:.3e} | "
                f"SageKVCache(smooth_k=True): cos={p_sm.cosine:.6f} rf={p_sm.rel_frob:.3e} | "
                f"full_oracle: cos={p_oracle.cosine:.6f} rf={p_oracle.rel_frob:.3e}"
            )
            study_rows.append(
                {
                    "distribution": label,
                    "unsmoothed_cos": p_un.cosine,
                    "unsmoothed_rel_frob": p_un.rel_frob,
                    "naive_running_mean_cos": p_running.cosine,
                    "naive_running_mean_rel_frob": p_running.rel_frob,
                    "sage_kvcache_frozen_mean_cos": p_sm.cosine,
                    "sage_kvcache_frozen_mean_rel_frob": p_sm.rel_frob,
                    "full_recompute_oracle_cos": p_oracle.cosine,
                    "full_recompute_oracle_rel_frob": p_oracle.rel_frob,
                }
            )
    _cleanup()
    return study_rows


def _print_decode_rows(title: str, rows: list[DecodeAblationRow]) -> None:
    print(f"\n=== {title} ===")
    hdr = (
        f"{'Shape':12s} {'Rung':22s} | {'Med(ms)':>8s} {'vsS0':>6s} {'vsS5b':>6s} "
        f"{'WtMiB':>6s} {'KVMiB':>6s} {'ActMiB':>7s} | "
        f"{'cos':>8s} {'rel_frob':>9s} {'NF':>2s} | {'Lin':>6s} {'Attn':>6s} {'Prim':>6s} {'Glue':>6s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        bd = r.breakdown
        bd_s = (
            f"{bd.linears_ms:6.3f} {bd.attention_ms:6.3f} {bd.primitives_ms:6.3f} {bd.glue_ms:6.3f}"
            if bd is not None
            else f"{'--':>6s} {'--':>6s} {'--':>6s} {'--':>6s}"
        )
        print(
            f"{r.shape_tag:12s} {r.rung:22s} | {r.median_ms:8.3f} {r.speedup_vs_s0:5.2f}x {r.speedup_vs_s5b:5.2f}x "
            f"{r.weight_vram_mib:6.1f} {r.kv_vram_mib:6.1f} {r.act_peak_vram_mib:7.2f} | "
            f"{r.cosine:8.5f} {r.rel_frob:9.2e} {r.non_finite:2d} | {bd_s}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Pass #2A Decode Crown Jewel Benchmark Suite")
    parser.add_argument("--samples", type=int, default=25, help="Paired ABBA sample count (default: 25)")
    parser.add_argument("--warmup", type=int, default=8, help="Warmup iterations per ABBA pair (default: 8)")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON report path")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required to run bench_pass2_decode.py")

    device = torch.device("cuda")
    load_mxfp4_ext()
    load_sage_ext()
    load_sdpa_ext()

    telemetry_start = query_gpu_telemetry()
    print("=== GPU Telemetry (Start) ===")
    print(json.dumps(telemetry_start, indent=2))

    raw_llm = RawBlockWeights.create(hidden=4096, mlp=11008, h_q=32, h_kv=8, d=128, device=torch.device("cpu"))

    block_rows: list[DecodeAblationRow] = []
    for s_kv in (2048, 4096):
        for m_batch in (1, 8, 32):
            sub = run_decode_block_ablation(
                raw_cpu=raw_llm,
                m_batch=m_batch,
                s_kv=s_kv,
                device=device,
                warmup=args.warmup,
                samples=args.samples,
            )
            block_rows.extend(sub)
            _print_decode_rows(f"Workload B Decode Ablation: M={m_batch}, S_kv={s_kv} (GQA 32/8, D=128)", sub)

    attn_micro = run_attention_micro_ablation(device=device, warmup=args.warmup, samples=args.samples)
    mxfp4_micro = run_mxfp4_fusion_micro_ablation(device=device, warmup=args.warmup, samples=args.samples)
    smooth_study = run_smooth_k_tradeoff_study(device=device)

    telemetry_end = query_gpu_telemetry()
    print("\n=== GPU Telemetry (End) ===")
    print(json.dumps(telemetry_end, indent=2))

    payload = {
        "samples": args.samples,
        "warmup": args.warmup,
        "telemetry_start": telemetry_start,
        "telemetry_end": telemetry_end,
        "decode_block_ablation": [asdict(r) for r in block_rows],
        "attention_micro_ablation": attn_micro,
        "mxfp4_fusion_micro_ablation": mxfp4_micro,
        "smooth_k_tradeoff": smooth_study,
    }
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
