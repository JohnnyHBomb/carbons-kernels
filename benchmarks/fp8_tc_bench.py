"""Paired ABBA CUDA-event benchmark suite for SM 7.5 Ada FP8 (`carbons_kernels.fp8_tc`)."""

from __future__ import annotations

import argparse
import json
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from carbons_kernels.common.bench_harness import compute_parity, time_cuda_abba
from carbons_kernels.fp8_tc import (
    quantize_fp8_block128,
    quantize_fp8_per_channel,
    turing_fp8_block128_gemm,
    turing_fp8_gemm,
)


@dataclass(frozen=True)
class BenchRow:
    workload: str
    m: int
    n: int
    k: int
    pytorch_ms: float
    cublas_ms: float
    fused_ms: float
    auto_ms: float
    pytorch_tflops: float
    cublas_tflops: float
    fused_tflops: float
    auto_tflops: float
    fused_vs_pytorch_x: float
    cublas_vs_pytorch_x: float
    auto_vs_pytorch_x: float
    fused_vs_cublas_x: float
    winner_mode: str
    fused_rel_frob: float
    cublas_rel_frob: float


def _query_gpu_telemetry() -> str:
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,clocks.sm,power.draw,power.limit,temperature.gpu",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return out
    except Exception:
        return "nvidia-smi telemetry unavailable"


def _tflops(m: int, n: int, k: int, ms: float) -> float:
    return (2.0 * m * n * k) / (ms * 1e-3) / 1e12


def _bench_w8a16_per_channel(m: int, n: int, k: int, warmup: int, samples: int) -> BenchRow:
    device = torch.device("cuda")
    x = torch.randn(m, k, device=device, dtype=torch.bfloat16)
    w_q, s_w = quantize_fp8_per_channel(torch.randn(n, k, device=device), fp8_dtype=torch.float8_e4m3fn, dim=1)
    s_w_2d = s_w.reshape(n, 1)

    def fn_pytorch():
        w_deq = (w_q.to(torch.float16) * s_w_2d.to(torch.float16)).to(torch.bfloat16)
        return F.linear(x, w_deq)

    def fn_cublas():
        return turing_fp8_gemm(x, w_q, None, s_w, transpose_b=True, mode="cublas", out_dtype="bf16")

    def fn_fused():
        return turing_fp8_gemm(x, w_q, None, s_w, transpose_b=True, mode="fused", out_dtype="bf16")

    def fn_auto():
        return turing_fp8_gemm(x, w_q, None, s_w, transpose_b=True, mode="auto", out_dtype="bf16")

    ref_f32 = x.float() @ (w_q.float() * s_w_2d).t()
    fused_rel = compute_parity(fn_fused(), ref_f32).rel_frob
    cublas_rel = compute_parity(fn_cublas(), ref_f32).rel_frob

    abba_fused_pt = time_cuda_abba(fn_pytorch, fn_fused, warmup=warmup, samples=samples)
    abba_cublas_pt = time_cuda_abba(fn_pytorch, fn_cublas, warmup=warmup, samples=samples)
    abba_cublas_fused = time_cuda_abba(fn_cublas, fn_fused, warmup=warmup, samples=samples)
    abba_auto_pt = time_cuda_abba(fn_pytorch, fn_auto, warmup=warmup, samples=samples)

    pt_ms = abba_auto_pt.a_median_ms
    cublas_ms = abba_cublas_fused.a_median_ms
    fused_ms = abba_cublas_fused.b_median_ms
    auto_ms = abba_auto_pt.b_median_ms

    return BenchRow(
        workload="W8A16_BF16xE4M3_per_channel",
        m=m,
        n=n,
        k=k,
        pytorch_ms=pt_ms,
        cublas_ms=cublas_ms,
        fused_ms=fused_ms,
        auto_ms=auto_ms,
        pytorch_tflops=_tflops(m, n, k, pt_ms),
        cublas_tflops=_tflops(m, n, k, cublas_ms),
        fused_tflops=_tflops(m, n, k, fused_ms),
        auto_tflops=_tflops(m, n, k, auto_ms),
        fused_vs_pytorch_x=abba_fused_pt.speedup_b_over_a,
        cublas_vs_pytorch_x=abba_cublas_pt.speedup_b_over_a,
        auto_vs_pytorch_x=abba_auto_pt.speedup_b_over_a,
        fused_vs_cublas_x=abba_cublas_fused.speedup_b_over_a,
        winner_mode="fused" if fused_ms <= cublas_ms else "cublas",
        fused_rel_frob=fused_rel,
        cublas_rel_frob=cublas_rel,
    )


def _bench_w8a8_per_channel(m: int, n: int, k: int, warmup: int, samples: int) -> BenchRow:
    device = torch.device("cuda")
    a_q, s_a = quantize_fp8_per_channel(torch.randn(m, k, device=device), fp8_dtype=torch.float8_e4m3fn, dim=1)
    w_q, s_w = quantize_fp8_per_channel(torch.randn(n, k, device=device), fp8_dtype=torch.float8_e4m3fn, dim=1)
    s_a_col = s_a.reshape(m, 1)
    s_w_row = s_w.reshape(1, n)

    def fn_pytorch():
        c_fp16 = torch.matmul(a_q.to(torch.float16), w_q.to(torch.float16).t())
        return (c_fp16.float() * (s_a_col * s_w_row)).to(torch.bfloat16)

    def fn_cublas():
        return turing_fp8_gemm(a_q, w_q, s_a, s_w, transpose_b=True, mode="cublas", out_dtype="bf16")

    def fn_fused():
        return turing_fp8_gemm(a_q, w_q, s_a, s_w, transpose_b=True, mode="fused", out_dtype="bf16")

    def fn_auto():
        return turing_fp8_gemm(a_q, w_q, s_a, s_w, transpose_b=True, mode="auto", out_dtype="bf16")

    ref_f32 = (a_q.float() * s_a_col) @ (w_q.float() * s_w.reshape(n, 1)).t()
    fused_rel = compute_parity(fn_fused(), ref_f32).rel_frob
    cublas_rel = compute_parity(fn_cublas(), ref_f32).rel_frob

    abba_fused_pt = time_cuda_abba(fn_pytorch, fn_fused, warmup=warmup, samples=samples)
    abba_cublas_pt = time_cuda_abba(fn_pytorch, fn_cublas, warmup=warmup, samples=samples)
    abba_cublas_fused = time_cuda_abba(fn_cublas, fn_fused, warmup=warmup, samples=samples)
    abba_auto_pt = time_cuda_abba(fn_pytorch, fn_auto, warmup=warmup, samples=samples)

    pt_ms = abba_auto_pt.a_median_ms
    cublas_ms = abba_cublas_fused.a_median_ms
    fused_ms = abba_cublas_fused.b_median_ms
    auto_ms = abba_auto_pt.b_median_ms

    return BenchRow(
        workload="W8A8_E4M3xE4M3_per_channel",
        m=m,
        n=n,
        k=k,
        pytorch_ms=pt_ms,
        cublas_ms=cublas_ms,
        fused_ms=fused_ms,
        auto_ms=auto_ms,
        pytorch_tflops=_tflops(m, n, k, pt_ms),
        cublas_tflops=_tflops(m, n, k, cublas_ms),
        fused_tflops=_tflops(m, n, k, fused_ms),
        auto_tflops=_tflops(m, n, k, auto_ms),
        fused_vs_pytorch_x=abba_fused_pt.speedup_b_over_a,
        cublas_vs_pytorch_x=abba_cublas_pt.speedup_b_over_a,
        auto_vs_pytorch_x=abba_auto_pt.speedup_b_over_a,
        fused_vs_cublas_x=abba_cublas_fused.speedup_b_over_a,
        winner_mode="fused" if fused_ms <= cublas_ms else "cublas",
        fused_rel_frob=fused_rel,
        cublas_rel_frob=cublas_rel,
    )


def _bench_w8a8_block128(m: int, n: int, k: int, warmup: int, samples: int) -> BenchRow:
    device = torch.device("cuda")
    a_q, s_a = quantize_fp8_block128(torch.randn(m, k, device=device), block_m=1, block_k=128)
    w_q, s_w = quantize_fp8_block128(torch.randn(n, k, device=device), block_m=128, block_k=128)

    def fn_pytorch():
        a_deq = (a_q.to(torch.float16) * s_a.to(torch.float16).repeat_interleave(128, dim=1)[:, :k])
        w_deq = (
            w_q.to(torch.float16)
            * s_w.to(torch.float16).repeat_interleave(128, dim=0)[:n, :].repeat_interleave(128, dim=1)[:, :k]
        )
        return F.linear(a_deq, w_deq).to(torch.bfloat16)

    def fn_cublas():
        return turing_fp8_block128_gemm(a_q, w_q, s_a, s_w, transpose_b=True, mode="cublas", out_dtype="bf16")

    def fn_fused():
        return turing_fp8_block128_gemm(a_q, w_q, s_a, s_w, transpose_b=True, mode="fused", out_dtype="bf16")

    def fn_auto():
        return turing_fp8_block128_gemm(a_q, w_q, s_a, s_w, transpose_b=True, mode="auto", out_dtype="bf16")

    ref_f32 = (a_q.float() * s_a.repeat_interleave(128, dim=1)[:, :k]) @ (
        w_q.float() * s_w.repeat_interleave(128, dim=0)[:n, :].repeat_interleave(128, dim=1)[:, :k]
    ).t()
    fused_rel = compute_parity(fn_fused(), ref_f32).rel_frob
    cublas_rel = compute_parity(fn_cublas(), ref_f32).rel_frob

    abba_fused_pt = time_cuda_abba(fn_pytorch, fn_fused, warmup=warmup, samples=samples)
    abba_cublas_pt = time_cuda_abba(fn_pytorch, fn_cublas, warmup=warmup, samples=samples)
    abba_cublas_fused = time_cuda_abba(fn_cublas, fn_fused, warmup=warmup, samples=samples)
    abba_auto_pt = time_cuda_abba(fn_pytorch, fn_auto, warmup=warmup, samples=samples)

    pt_ms = abba_auto_pt.a_median_ms
    cublas_ms = abba_cublas_fused.a_median_ms
    fused_ms = abba_cublas_fused.b_median_ms
    auto_ms = abba_auto_pt.b_median_ms

    return BenchRow(
        workload="W8A8_E4M3_block128_1x128_128x128",
        m=m,
        n=n,
        k=k,
        pytorch_ms=pt_ms,
        cublas_ms=cublas_ms,
        fused_ms=fused_ms,
        auto_ms=auto_ms,
        pytorch_tflops=_tflops(m, n, k, pt_ms),
        cublas_tflops=_tflops(m, n, k, cublas_ms),
        fused_tflops=_tflops(m, n, k, fused_ms),
        auto_tflops=_tflops(m, n, k, auto_ms),
        fused_vs_pytorch_x=abba_fused_pt.speedup_b_over_a,
        cublas_vs_pytorch_x=abba_cublas_pt.speedup_b_over_a,
        auto_vs_pytorch_x=abba_auto_pt.speedup_b_over_a,
        fused_vs_cublas_x=abba_cublas_fused.speedup_b_over_a,
        winner_mode="fused" if fused_ms <= cublas_ms else "cublas",
        fused_rel_frob=fused_rel,
        cublas_rel_frob=cublas_rel,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="SM 7.5 Ada FP8 ABBA CUDA-event benchmark")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    print(f"GPU Telemetry (start): {_query_gpu_telemetry()}")
    m_list = [1, 8, 32, 512, 2048, 4096]
    nk_list = [(2880, 2880), (4096, 4096), (8192, 8192)]

    rows: list[BenchRow] = []
    header = (
        f"{'Workload':34s} {'M':>5s} {'N':>5s} {'K':>5s} | "
        f"{'PyTorch(ms)':>11s} {'cuBLAS(ms)':>10s} {'Fused(ms)':>10s} | "
        f"{'Fused TF':>8s} {'cuBLAS TF':>9s} | "
        f"{'Fused/PT':>8s} {'cuBL/PT':>8s} {'Fused/cuBL':>10s} {'Winner':>7s}"
    )
    print(header)
    print("-" * len(header))

    for bench_fn in (_bench_w8a16_per_channel, _bench_w8a8_per_channel, _bench_w8a8_block128):
        for n, k in nk_list:
            for m in m_list:
                r = bench_fn(m, n, k, warmup=args.warmup, samples=args.samples)
                rows.append(r)
                print(
                    f"{r.workload:34s} {r.m:5d} {r.n:5d} {r.k:5d} | "
                    f"{r.pytorch_ms:11.3f} {r.cublas_ms:10.3f} {r.fused_ms:10.3f} | "
                    f"{r.fused_tflops:8.2f} {r.cublas_tflops:9.2f} | "
                    f"{r.fused_vs_pytorch_x:7.2f}x {r.cublas_vs_pytorch_x:7.2f}x "
                    f"{r.fused_vs_cublas_x:9.2f}x {r.winner_mode:>7s}"
                )

    print(f"GPU Telemetry (end):   {_query_gpu_telemetry()}")

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "telemetry_end": _query_gpu_telemetry(),
            "samples": args.samples,
            "warmup": args.warmup,
            "results": [asdict(r) for r in rows],
        }
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
