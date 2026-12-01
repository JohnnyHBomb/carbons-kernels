"""Pass #3B paired ABBA benchmark suite for `carbons_kernels.int8_tc` on SM 7.5 (Turing).

Benchmarks:
1. Standing Order 4 Crossover Sweep:
   Custom fused-epilogue `IMMA.8816.S8.S8` (`w8a8_imma_fused`) vs tiled-M
   `cublasGemmEx(CUDA_R_8I, CUDA_R_32I)` + fused rescale epilogue (`w8a8_imma_cublas`)
   and lossless-activation `w8a16_hmma` across `M in {1, 8, 32, 64, 128, 256, 2048, 4300, 8192, 62076}`
   and `N, K in {3072, 4096, 5376, 12288, 14336, 16384}`.
2. Production Linear Paired ABBA Comparison vs H3 Streamed INT8 Wrapper Baseline:
   - Baseline (`h3_bf16_wrapper`): `w_int8.to(bf16) -> turing_bf16_gemm(rowcol_cublas) -> * w_scale + bias`
   - `w8a16_hmma`: Direct register-unpack `int8 -> fp16` + `HMMA.1688.F32` + fused epilogue
   - `w8a8_imma`: Direct `BF16 -> INT8` rowquant + `IMMA.8816.S8.S8` + fused epilogue
   - `w8a8_imma_prequant_x`: Shared `(x_int8, s_x)` amortized across multi-projection QKV / MLP
   across Video DiT (`M=62076` & `M=4300`, `5376x5376`, `14336x5376`, `5376x14336`, `16384x4096`,
   plus `M=1` & `M=4300` `80640x1024`) and LLM decode (`M=1, 8, 32`, `4096x4096`, `11008x4096`).
3. Multi-Projection QKV (`3x`) & MLP Gate+Up (`2x`) Shared-`x_int8` ABBA + Projected 50-Step DiT Savings.
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch

from carbons_kernels.bf16_tc import turing_bf16_gemm
from carbons_kernels.common.bench_harness import time_cuda_abba
from carbons_kernels.int8_tc import (
    quantize_bf16_to_int8_rowscale,
    quantize_weight_int8_per_row,
    turing_int8_rowwise_linear,
    turing_int8_rowwise_linear_prequant_x,
)


@dataclass(frozen=True)
class ImmaBackendSweepRow:
    shape_tag: str
    m: int
    n: int
    k: int
    imma_fused_ms: float
    imma_cublas_ms: float
    hmma_w8a16_ms: float
    fused_tops: float
    cublas_tops: float
    hmma_tflops: float
    fused_vs_cublas_x: float
    imma_vs_hmma_x: float
    imma_winner: str
    overall_winner: str


@dataclass(frozen=True)
class ProductionLinearRow:
    workload: str
    shape_tag: str
    m: int
    n: int
    k: int
    h3_base_ms: float
    w8a16_hmma_ms: float
    w8a8_imma_ms: float
    w8a8_prequant_ms: float
    auto_ms: float
    h3_eff_tflops: float
    w8a16_eff_tflops: float
    w8a8_eff_tops: float
    w8a8_preq_eff_tops: float
    speedup_w8a16_vs_h3: float
    speedup_w8a8_vs_h3: float
    speedup_preq_vs_h3: float
    speedup_auto_vs_h3: float
    h3_peak_vram_delta_mib: float
    w8a16_peak_vram_delta_mib: float
    w8a8_peak_vram_delta_mib: float
    cos_w8a16_fp32: float
    cos_w8a8_fp32: float


@dataclass(frozen=True)
class MultiProjRow:
    tag: str
    m: int
    k: int
    proj_ns: list[int]
    h3_base_ms: float
    w8a8_separate_ms: float
    w8a8_shared_x_ms: float
    speedup_sep_vs_h3: float
    speedup_shared_vs_h3: float
    speedup_shared_vs_sep: float
    h3_peak_delta_mib: float
    shared_peak_delta_mib: float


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


def _measure_peak_vram_delta_mib(fn: Callable[[], object]) -> float:
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    out = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    del out
    return max(0.0, float(peak - base) / (1024.0 * 1024.0))


def _cosine_sample_fp32(
    actual: torch.Tensor,
    x: torch.Tensor,
    w_int8: torch.Tensor,
    w_scale: torch.Tensor,
    bias: torch.Tensor | None,
    max_rows: int = 2048,
) -> float:
    rows = min(max_rows, x.shape[0])
    a_f = actual[:rows].float()
    w_deq = w_int8.float() * w_scale.reshape(-1).float().unsqueeze(1)
    r_f = x[:rows].float() @ w_deq.t()
    if bias is not None:
        r_f = r_f + bias.reshape(-1).float().unsqueeze(0)
    num = float((a_f * r_f).sum(dtype=torch.float64).item())
    na = float((a_f * a_f).sum(dtype=torch.float64).item() ** 0.5)
    nr = float((r_f * r_f).sum(dtype=torch.float64).item() ** 0.5)
    den = na * nr
    if den > 0.0:
        return num / den
    return 1.0 if (na == 0.0 and nr == 0.0) else 0.0


def _h3_wrapper_linear(
    x: torch.Tensor,
    w_int8: torch.Tensor,
    w_scale_bf16: torch.Tensor,
    bias_bf16: torch.Tensor | None,
) -> torch.Tensor:
    w_bf16 = w_int8.to(torch.bfloat16)
    y = turing_bf16_gemm(x, w_bf16, transpose_b=True, mode="rowcol_cublas", out_dtype="bf16")
    y = y * w_scale_bf16
    if bias_bf16 is not None:
        y = y + bias_bf16
    return y


def _adaptive_samples(m: int, base_warmup: int, base_samples: int) -> tuple[int, int]:
    if m >= 32768:
        return max(3, base_warmup // 2), max(10, base_samples // 3)
    if m >= 8192:
        return max(4, base_warmup // 2), max(14, base_samples // 2)
    return base_warmup, base_samples


def run_imma_vs_cublas_sweep(warmup: int = 6, samples: int = 20) -> list[ImmaBackendSweepRow]:
    """Standing Order 4: Settle custom fused IMMA.8816 vs tiled-M cublasGemmEx(8I->32I) + W8A16 crossover."""
    device = torch.device("cuda")
    shapes = [
        ("DiT_3072x3072", 3072, 3072),
        ("DiT_12288x3072", 12288, 3072),
        ("DiT_3072x12288", 3072, 12288),
        ("LLM_4096x4096", 4096, 4096),
        ("DiT_16384x4096", 16384, 4096),
        ("DiT_5376x5376", 5376, 5376),
        ("DiT_14336x5376", 14336, 5376),
        ("DiT_5376x14336", 5376, 14336),
    ]
    m_values = (1, 8, 32, 64, 128, 256, 2048, 4300, 8192, 62076)
    rows: list[ImmaBackendSweepRow] = []

    print("\n=== Part 1: Standing Order 4 — Custom Fused IMMA.8816 vs Tiled-M cuBLAS(8I->32I) & W8A16 Crossover ===")
    hdr = (
        f"{'Shape':16s} {'M':>5s} | {'FusedIMMA':>9s} {'cuBL_IMMA':>9s} {'W8A16_HM':>9s} | "
        f"{'FusedTOPS':>9s} {'cuBLTOPS':>8s} {'FusedWin':>8s} {'Overall':>9s}"
    )
    print(hdr)
    print("-" * len(hdr))

    for tag, n, k in shapes:
        _cleanup_cuda()
        w_int8 = torch.randint(-127, 128, (n, k), device=device, dtype=torch.int8)
        w_scale = (torch.rand(n, device=device, dtype=torch.bfloat16) * 0.02 + 0.002)
        bias = torch.randn(n, device=device, dtype=torch.bfloat16) * 0.05

        for m in m_values:
            _cleanup_cuda()
            x = torch.randn(m, k, device=device, dtype=torch.bfloat16)
            wu, sa = _adaptive_samples(m, warmup, samples)

            fn_fused = lambda: turing_int8_rowwise_linear(
                x, w_int8, w_scale, bias=bias, mode="w8a8_imma_fused", out_dtype="bf16"
            )
            fn_cublas = lambda: turing_int8_rowwise_linear(
                x, w_int8, w_scale, bias=bias, mode="w8a8_imma_cublas", out_dtype="bf16"
            )
            fn_hmma = lambda: turing_int8_rowwise_linear(
                x, w_int8, w_scale, bias=bias, mode="w8a16_hmma", out_dtype="bf16"
            )

            abba_ic = time_cuda_abba(fn_fused, fn_cublas, warmup=wu, samples=sa)
            fused_ms = abba_ic.a_median_ms
            cublas_ms = abba_ic.b_median_ms

            best_imma_fn = fn_fused if fused_ms <= cublas_ms else fn_cublas
            abba_ih = time_cuda_abba(best_imma_fn, fn_hmma, warmup=wu, samples=sa)
            hmma_ms = abba_ih.b_median_ms

            ops = 2.0 * float(m) * float(n) * float(k)
            fused_tops = (ops / (fused_ms * 1.0e-3)) / 1.0e12
            cublas_tops = (ops / (cublas_ms * 1.0e-3)) / 1.0e12
            hmma_tflops = (ops / (hmma_ms * 1.0e-3)) / 1.0e12

            imma_win = "fused" if fused_ms <= cublas_ms else "cublas"
            best_imma_ms = min(fused_ms, cublas_ms)
            overall = f"imma_{imma_win}" if best_imma_ms <= hmma_ms else "w8a16_hmma"
            ratio_fc = cublas_ms / fused_ms if fused_ms > 0 else 1.0
            ratio_ih = hmma_ms / best_imma_ms if best_imma_ms > 0 else 1.0

            row = ImmaBackendSweepRow(
                shape_tag=tag,
                m=m,
                n=n,
                k=k,
                imma_fused_ms=fused_ms,
                imma_cublas_ms=cublas_ms,
                hmma_w8a16_ms=hmma_ms,
                fused_tops=fused_tops,
                cublas_tops=cublas_tops,
                hmma_tflops=hmma_tflops,
                fused_vs_cublas_x=ratio_fc,
                imma_vs_hmma_x=ratio_ih,
                imma_winner=imma_win,
                overall_winner=overall,
            )
            rows.append(row)
            print(
                f"{tag:16s} {m:5d} | {fused_ms:9.4f} {cublas_ms:9.4f} {hmma_ms:9.4f} | "
                f"{fused_tops:9.2f} {cublas_tops:8.2f} {ratio_fc:7.2f}x {overall:>9s}"
            )
            del x
        del w_int8, w_scale, bias
    return rows


def run_production_abba_suite(warmup: int = 8, samples: int = 24) -> list[ProductionLinearRow]:
    """Paired ABBA benchmark directly against the H3 streamed per-row INT8 wrapper baseline."""
    device = torch.device("cuda")
    cases = [
        # Video DiT full sequence M = 62,076
        ("VideoDiT_M62076", "5376x5376", 62076, 5376, 5376),
        ("VideoDiT_M62076", "14336x5376", 62076, 14336, 5376),
        ("VideoDiT_M62076", "5376x14336", 62076, 5376, 14336),
        ("VideoDiT_M62076", "16384x4096", 62076, 16384, 4096),
        # Video DiT text / cond / medium sequence M = 4,300
        ("VideoDiT_M4300", "5376x5376", 4300, 5376, 5376),
        ("VideoDiT_M4300", "14336x5376", 4300, 14336, 5376),
        ("VideoDiT_M4300", "5376x14336", 4300, 5376, 14336),
        ("VideoDiT_M4300", "16384x4096", 4300, 16384, 4096),
        ("VideoDiT_M4300", "80640x1024", 4300, 80640, 1024),
        # Video DiT AdaLN / modulation M = 1 (wide N > 65,536)
        ("VideoDiT_AdaLN", "80640x1024", 1, 80640, 1024),
        # LLM Decode M = 1, 8, 32
        ("LLM_Decode", "4096x4096", 1, 4096, 4096),
        ("LLM_Decode", "4096x4096", 8, 4096, 4096),
        ("LLM_Decode", "4096x4096", 32, 4096, 4096),
        ("LLM_Decode", "11008x4096", 1, 11008, 4096),
        ("LLM_Decode", "11008x4096", 8, 11008, 4096),
        ("LLM_Decode", "11008x4096", 32, 11008, 4096),
    ]

    rows: list[ProductionLinearRow] = []
    print("\n=== Part 2: Production Paired ABBA vs H3 Wrapper Baseline (TITAN RTX) ===")
    hdr = (
        f"{'Workload':15s} {'Shape':11s} {'M':>5s} | "
        f"{'H3Base(ms)':>10s} {'W8A16(ms)':>9s} {'W8A8(ms)':>9s} {'PreqX(ms)':>9s} {'Auto(ms)':>9s} | "
        f"{'W8A16x':>7s} {'W8A8x':>7s} {'Autox':>7s} | {'W8A8TOPS':>8s} {'VRAM(H3/A8)':>13s}"
    )
    print(hdr)
    print("-" * len(hdr))

    for workload, shape_tag, m, n, k in cases:
        _cleanup_cuda()
        x = torch.randn(m, k, device=device, dtype=torch.bfloat16)
        w_f = torch.randn(min(n, 256), k, device=device, dtype=torch.float32) * (1.0 / (k**0.5))
        w_sub_q, w_sub_s = quantize_weight_int8_per_row(w_f, scale_dtype=torch.bfloat16)
        del w_f
        reps = (n + w_sub_q.shape[0] - 1) // w_sub_q.shape[0]
        w_int8 = w_sub_q.repeat(reps, 1)[:n, :].contiguous()
        w_scale_bf16 = w_sub_s.repeat(reps)[:n].contiguous()
        bias_bf16 = (torch.randn(n, device=device, dtype=torch.bfloat16) * 0.05).contiguous()
        del w_sub_q, w_sub_s

        x_int8, s_x = quantize_bf16_to_int8_rowscale(x)

        fn_h3 = lambda: _h3_wrapper_linear(x, w_int8, w_scale_bf16, bias_bf16)
        fn_w8a16 = lambda: turing_int8_rowwise_linear(
            x, w_int8, w_scale_bf16, bias=bias_bf16, mode="w8a16_hmma", out_dtype="bf16"
        )
        fn_w8a8 = lambda: turing_int8_rowwise_linear(
            x, w_int8, w_scale_bf16, bias=bias_bf16, mode="w8a8_imma", out_dtype="bf16"
        )
        fn_preq = lambda: turing_int8_rowwise_linear_prequant_x(
            x_int8, s_x, w_int8, w_scale_bf16, bias=bias_bf16, mode="w8a8_imma", out_dtype="bf16"
        )
        fn_auto = lambda: turing_int8_rowwise_linear(
            x, w_int8, w_scale_bf16, bias=bias_bf16, mode="auto", out_dtype="bf16"
        )

        # Measure parity & peak VRAM delta before timed ABBA loops
        y_w8a16 = fn_w8a16()
        cos_w8a16 = _cosine_sample_fp32(y_w8a16, x, w_int8, w_scale_bf16, bias_bf16)
        del y_w8a16
        y_w8a8 = fn_w8a8()
        cos_w8a8 = _cosine_sample_fp32(y_w8a8, x, w_int8, w_scale_bf16, bias_bf16)
        del y_w8a8

        h3_vram = _measure_peak_vram_delta_mib(fn_h3)
        w8a16_vram = _measure_peak_vram_delta_mib(fn_w8a16)
        w8a8_vram = _measure_peak_vram_delta_mib(fn_w8a8)

        wu, sa = _adaptive_samples(m, warmup, samples)
        abba_a8 = time_cuda_abba(fn_h3, fn_w8a8, warmup=wu, samples=sa)
        h3_ms = abba_a8.a_median_ms
        w8a8_ms = abba_a8.b_median_ms

        abba_a16 = time_cuda_abba(fn_h3, fn_w8a16, warmup=wu, samples=sa)
        w8a16_ms = abba_a16.b_median_ms

        abba_pq = time_cuda_abba(fn_auto, fn_preq, warmup=wu, samples=sa)
        auto_ms = abba_pq.a_median_ms
        preq_ms = abba_pq.b_median_ms

        ops = 2.0 * float(m) * float(n) * float(k)
        h3_tflops = (ops / (h3_ms * 1.0e-3)) / 1.0e12
        w8a16_tflops = (ops / (w8a16_ms * 1.0e-3)) / 1.0e12
        w8a8_tops = (ops / (w8a8_ms * 1.0e-3)) / 1.0e12
        preq_tops = (ops / (preq_ms * 1.0e-3)) / 1.0e12

        row = ProductionLinearRow(
            workload=workload,
            shape_tag=shape_tag,
            m=m,
            n=n,
            k=k,
            h3_base_ms=h3_ms,
            w8a16_hmma_ms=w8a16_ms,
            w8a8_imma_ms=w8a8_ms,
            w8a8_prequant_ms=preq_ms,
            auto_ms=auto_ms,
            h3_eff_tflops=h3_tflops,
            w8a16_eff_tflops=w8a16_tflops,
            w8a8_eff_tops=w8a8_tops,
            w8a8_preq_eff_tops=preq_tops,
            speedup_w8a16_vs_h3=h3_ms / w8a16_ms,
            speedup_w8a8_vs_h3=h3_ms / w8a8_ms,
            speedup_preq_vs_h3=h3_ms / preq_ms,
            speedup_auto_vs_h3=h3_ms / auto_ms,
            h3_peak_vram_delta_mib=h3_vram,
            w8a16_peak_vram_delta_mib=w8a16_vram,
            w8a8_peak_vram_delta_mib=w8a8_vram,
            cos_w8a16_fp32=cos_w8a16,
            cos_w8a8_fp32=cos_w8a8,
        )
        rows.append(row)
        print(
            f"{workload:15s} {shape_tag:11s} {m:5d} | "
            f"{h3_ms:10.3f} {w8a16_ms:9.3f} {w8a8_ms:9.3f} {preq_ms:9.3f} {auto_ms:9.3f} | "
            f"{row.speedup_w8a16_vs_h3:6.2f}x {row.speedup_w8a8_vs_h3:6.2f}x {row.speedup_auto_vs_h3:6.2f}x | "
            f"{w8a8_tops:8.2f} {h3_vram:5.0f}/{w8a8_vram:<5.0f}M"
        )
        del x, x_int8, s_x, w_int8, w_scale_bf16, bias_bf16
    return rows


def run_multiproj_shared_x_suite(warmup: int = 6, samples: int = 16) -> list[MultiProjRow]:
    """Benchmark shared-`x_int8` QKV (3 projections) and SwiGLU Gate+Up (2 projections) vs H3 baseline."""
    device = torch.device("cuda")
    specs = [
        ("DiT_QKV_M62076", 62076, 5376, [5376, 5376, 5376]),
        ("DiT_GateUp_M62076", 62076, 5376, [14336, 14336]),
        ("DiT_QKV_M4300", 4300, 5376, [5376, 5376, 5376]),
        ("LLM_QKV_M32", 32, 4096, [4096, 1024, 1024]),
        ("LLM_GateUp_M32", 32, 4096, [11008, 11008]),
    ]

    rows: list[MultiProjRow] = []
    print("\n=== Part 3: Shared-x_int8 Multi-Projection Q/K/V & Gate/Up Suite ===")
    hdr = (
        f"{'Suite':18s} {'M':>5s} | {'H3Base(ms)':>10s} {'W8A8_Sep':>10s} {'W8A8_ShrX':>10s} | "
        f"{'Shr/H3':>8s} {'Shr/Sep':>8s} {'VRAM(H3/Shr)':>14s}"
    )
    print(hdr)
    print("-" * len(hdr))

    for tag, m, k, ns in specs:
        _cleanup_cuda()
        x = torch.randn(m, k, device=device, dtype=torch.bfloat16)
        ws_int8 = [torch.randint(-127, 128, (n, k), device=device, dtype=torch.int8) for n in ns]
        ws_scale = [(torch.rand(n, device=device, dtype=torch.bfloat16) * 0.01 + 0.002) for n in ns]
        biases = [(torch.randn(n, device=device, dtype=torch.bfloat16) * 0.05) for n in ns]

        def fn_h3():
            return [_h3_wrapper_linear(x, w, s, b) for w, s, b in zip(ws_int8, ws_scale, biases)]

        def fn_sep():
            return [
                turing_int8_rowwise_linear(x, w, s, bias=b, mode="w8a8_imma", out_dtype="bf16")
                for w, s, b in zip(ws_int8, ws_scale, biases)
            ]

        def fn_shared():
            x_q, s_x = quantize_bf16_to_int8_rowscale(x)
            return [
                turing_int8_rowwise_linear_prequant_x(
                    x_q, s_x, w, s, bias=b, mode="w8a8_imma", out_dtype="bf16"
                )
                for w, s, b in zip(ws_int8, ws_scale, biases)
            ]

        h3_vram = _measure_peak_vram_delta_mib(fn_h3)
        shr_vram = _measure_peak_vram_delta_mib(fn_shared)

        wu, sa = _adaptive_samples(m, warmup, samples)
        abba_hs = time_cuda_abba(fn_h3, fn_shared, warmup=wu, samples=sa)
        h3_ms = abba_hs.a_median_ms
        shr_ms = abba_hs.b_median_ms

        abba_ss = time_cuda_abba(fn_sep, fn_shared, warmup=wu, samples=sa)
        sep_ms = abba_ss.a_median_ms

        row = MultiProjRow(
            tag=tag,
            m=m,
            k=k,
            proj_ns=ns,
            h3_base_ms=h3_ms,
            w8a8_separate_ms=sep_ms,
            w8a8_shared_x_ms=shr_ms,
            speedup_sep_vs_h3=h3_ms / sep_ms,
            speedup_shared_vs_h3=h3_ms / shr_ms,
            speedup_shared_vs_sep=sep_ms / shr_ms,
            h3_peak_delta_mib=h3_vram,
            shared_peak_delta_mib=shr_vram,
        )
        rows.append(row)
        print(
            f"{tag:18s} {m:5d} | {h3_ms:10.3f} {sep_ms:10.3f} {shr_ms:10.3f} | "
            f"{row.speedup_shared_vs_h3:7.2f}x {row.speedup_shared_vs_sep:7.3f}x "
            f"{h3_vram:6.0f}/{shr_vram:<6.0f}M"
        )
        del x, ws_int8, ws_scale, biases
    return rows


def compute_projected_dit_step_savings(
    prod_rows: list[ProductionLinearRow],
    mp_rows: list[MultiProjRow],
) -> dict[str, float]:
    """Project per-step Video DiT linear savings anchored to the 38.8 s / 168.1 s 50-step trace."""
    by_key = {(r.workload, r.shape_tag, r.m): r for r in prod_rows}
    mp_by_tag = {r.tag: r for r in mp_rows}

    # Representative Video DiT block linear workload (video M=62076 + cond M=4300 + AdaLN M=1):
    #   Video stream: QKV (3x 5376x5376) + Out (5376x5376) + MLP Up (14336x5376) + MLP Down (5376x14336)
    #   Cond stream:  QKV (3x 5376x5376) + Out (5376x5376) + MLP Up (14336x5376) + MLP Down (5376x14336)
    #   Modulation:   AdaLN (1x 80640x1024, run in lossless w8a16_hmma)
    v_5376 = by_key[("VideoDiT_M62076", "5376x5376", 62076)]
    v_up = by_key[("VideoDiT_M62076", "14336x5376", 62076)]
    v_dn = by_key[("VideoDiT_M62076", "5376x14336", 62076)]
    c_5376 = by_key[("VideoDiT_M4300", "5376x5376", 4300)]
    c_up = by_key[("VideoDiT_M4300", "14336x5376", 4300)]
    c_dn = by_key[("VideoDiT_M4300", "5376x14336", 4300)]
    adaln = by_key[("VideoDiT_AdaLN", "80640x1024", 1)]

    qkv_v = mp_by_tag["DiT_QKV_M62076"]
    qkv_c = mp_by_tag["DiT_QKV_M4300"]

    h3_block_ms = (
        qkv_v.h3_base_ms + v_5376.h3_base_ms + v_up.h3_base_ms + v_dn.h3_base_ms
        + qkv_c.h3_base_ms + c_5376.h3_base_ms + c_up.h3_base_ms + c_dn.h3_base_ms
        + adaln.h3_base_ms
    )
    w8a16_block_ms = (
        4.0 * v_5376.w8a16_hmma_ms + v_up.w8a16_hmma_ms + v_dn.w8a16_hmma_ms
        + 4.0 * c_5376.w8a16_hmma_ms + c_up.w8a16_hmma_ms + c_dn.w8a16_hmma_ms
        + adaln.w8a16_hmma_ms
    )
    w8a8_block_ms = (
        qkv_v.w8a8_separate_ms + v_5376.w8a8_imma_ms + v_up.w8a8_imma_ms + v_dn.w8a8_imma_ms
        + qkv_c.w8a8_separate_ms + c_5376.w8a8_imma_ms + c_up.w8a8_imma_ms + c_dn.w8a8_imma_ms
        + adaln.w8a16_hmma_ms
    )
    w8a8_shared_block_ms = (
        qkv_v.w8a8_shared_x_ms + v_5376.w8a8_imma_ms + v_up.w8a8_imma_ms + v_dn.w8a8_imma_ms
        + qkv_c.w8a8_shared_x_ms + c_5376.w8a8_imma_ms + c_up.w8a8_imma_ms + c_dn.w8a8_imma_ms
        + adaln.w8a16_hmma_ms
    )

    trace_linear_s = 38.8
    trace_total_s = 168.1
    non_linear_s = trace_total_s - trace_linear_s

    proj_w8a16_s = trace_linear_s * (w8a16_block_ms / h3_block_ms)
    proj_w8a8_s = trace_linear_s * (w8a8_block_ms / h3_block_ms)
    proj_shared_s = trace_linear_s * (w8a8_shared_block_ms / h3_block_ms)

    summary = {
        "h3_block_linear_ms": h3_block_ms,
        "w8a16_block_linear_ms": w8a16_block_ms,
        "w8a8_block_linear_ms": w8a8_block_ms,
        "w8a8_shared_block_linear_ms": w8a8_shared_block_ms,
        "block_linear_speedup_w8a16_x": h3_block_ms / w8a16_block_ms,
        "block_linear_speedup_w8a8_x": h3_block_ms / w8a8_block_ms,
        "block_linear_speedup_w8a8_shared_x": h3_block_ms / w8a8_shared_block_ms,
        "trace_baseline_linear_s": trace_linear_s,
        "projected_w8a16_linear_s": proj_w8a16_s,
        "projected_w8a8_linear_s": proj_w8a8_s,
        "projected_w8a8_shared_linear_s": proj_shared_s,
        "saved_per_step_w8a16_s": trace_linear_s - proj_w8a16_s,
        "saved_per_step_w8a8_s": trace_linear_s - proj_w8a8_s,
        "saved_per_step_w8a8_shared_s": trace_linear_s - proj_shared_s,
        "saved_50_steps_w8a8_shared_s": 50.0 * (trace_linear_s - proj_shared_s),
        "projected_step_total_w8a8_shared_s": non_linear_s + proj_shared_s,
        "projected_end_to_end_step_speedup_x": trace_total_s / (non_linear_s + proj_shared_s),
    }

    print("\n=== Part 4: Projected Video DiT Per-Step & 50-Step Savings (Anchored to 38.8s / 168.1s Trace) ===")
    print(f"  Representative DiT dual-stream block linear latency:")
    print(f"    H3 BF16-dequant wrapper baseline : {h3_block_ms:8.2f} ms")
    print(f"    Pass #3B w8a16_hmma (lossless)   : {w8a16_block_ms:8.2f} ms ({summary['block_linear_speedup_w8a16_x']:.2f}x)")
    print(f"    Pass #3B w8a8_imma               : {w8a8_block_ms:8.2f} ms ({summary['block_linear_speedup_w8a8_x']:.2f}x)")
    print(f"    Pass #3B w8a8_imma + shared QKV  : {w8a8_shared_block_ms:8.2f} ms ({summary['block_linear_speedup_w8a8_shared_x']:.2f}x)")
    print(
        f"  Projected linear time / step: 38.80 s -> {proj_shared_s:.2f} s "
        f"(saves {summary['saved_per_step_w8a8_shared_s']:.2f} s/step = "
        f"{summary['saved_50_steps_w8a8_shared_s']:.1f} s across 50 steps; "
        f"168.1 s -> {summary['projected_step_total_w8a8_shared_s']:.2f} s/step, "
        f"{summary['projected_end_to_end_step_speedup_x']:.3f}x end-to-end!)"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Pass #3B int8_tc paired ABBA benchmark suite")
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--samples", type=int, default=24)
    parser.add_argument("--skip-sweep", action="store_true", help="Skip Part 1 crossover sweep")
    parser.add_argument("--json-out", type=str, default="", help="Optional path to save JSON results")
    args = parser.parse_args()

    telemetry = _query_gpu_telemetry()
    print("=== GPU Telemetry ===")
    for k, v in telemetry.items():
        print(f"  {k}: {v}")

    sweep_rows = [] if args.skip_sweep else run_imma_vs_cublas_sweep(
        warmup=max(4, args.warmup - 2), samples=max(14, args.samples - 4)
    )
    prod_rows = run_production_abba_suite(warmup=args.warmup, samples=args.samples)
    mp_rows = run_multiproj_shared_x_suite(warmup=max(4, args.warmup - 2), samples=max(14, args.samples - 6))
    projection = compute_projected_dit_step_savings(prod_rows, mp_rows)

    if args.json_out:
        payload = {
            "telemetry": telemetry,
            "imma_vs_cublas_sweep": [asdict(r) for r in sweep_rows],
            "production_abba": [asdict(r) for r in prod_rows],
            "multiproj_shared_x": [asdict(r) for r in mp_rows],
            "dit_step_projection": projection,
        }
        Path(args.json_out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved JSON benchmark results to {args.json_out}")


if __name__ == "__main__":
    main()
