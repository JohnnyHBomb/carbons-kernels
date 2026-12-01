"""Shared CUDA-event ABBA timing and numerical parity helpers."""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class ParityMetrics:
    non_finite: int
    rel_frob: float
    max_abs: float


@dataclass(frozen=True)
class AbbaTiming:
    a_median_ms: float
    b_median_ms: float
    speedup_b_over_a: float
    samples: int


def compute_parity(actual, ref) -> ParityMetrics:
    """Compare actual tensor against FP32/FP64 reference tensor."""
    import torch

    actual_f = actual.float()
    ref_f = ref.float()
    non_finite = int((~torch.isfinite(actual_f)).sum().item())
    if non_finite > 0:
        return ParityMetrics(non_finite=non_finite, rel_frob=float("inf"), max_abs=float("inf"))
    diff = actual_f - ref_f
    diff_norm = float(torch.linalg.vector_norm(diff).item())
    denom = float(torch.linalg.vector_norm(ref_f).item())
    if denom > 0.0:
        rel_frob = diff_norm / denom
    else:
        rel_frob = 0.0 if diff_norm == 0.0 else float("inf")
    max_abs = float(diff.abs().max().item()) if diff.numel() > 0 else 0.0
    return ParityMetrics(non_finite=0, rel_frob=rel_frob, max_abs=max_abs)


def time_cuda_abba(
    fn_a: Callable[[], object],
    fn_b: Callable[[], object],
    warmup: int = 10,
    samples: int = 30,
) -> AbbaTiming:
    """Measure paired ABBA CUDA-event median latencies for fn_a vs fn_b."""
    import torch

    for _ in range(warmup):
        fn_a()
        fn_b()
    torch.cuda.synchronize()

    def _measure(fn: Callable[[], object]) -> float:
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        return float(start.elapsed_time(end))

    a_times: list[float] = []
    b_times: list[float] = []
    for i in range(samples):
        if i % 2 == 0:
            a_times.append(_measure(fn_a))
            b_times.append(_measure(fn_b))
        else:
            b_times.append(_measure(fn_b))
            a_times.append(_measure(fn_a))

    a_med = statistics.median(a_times)
    b_med = statistics.median(b_times)
    speedup = (a_med / b_med) if b_med > 0.0 else float("inf")
    return AbbaTiming(
        a_median_ms=a_med,
        b_median_ms=b_med,
        speedup_b_over_a=speedup,
        samples=samples,
    )
