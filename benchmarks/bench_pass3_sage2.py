"""Pass #3A paired ABBA CUDA-event benchmark & quality suite for SM 7.5 Full-IMMA SageAttention-2.

Evaluates:
1. Offline SM 7.5 SASS audit (`STL=0, LDL=0, STACK=0`, `IMMA.8816.S8.S8` + `HMMA.1688.F32` counts).
2. Numerical quality gate against IEEE FP32 SDPA (`cos`, `L1`, `rel_frob`, `non_finite`):
   - Unit-normal DiT & GQA shapes across `D in {64, 128}`, causal & non-causal, plus `S=62,076` exact row-slice parity.
   - Channel-biased & variance-skewed DiT `V` distributions (`pv_quant="int8"`, `smooth_v=False` vs `smooth_v=True`).
   - Adversarial `+/-8e4` BF16 `V` outliers (persistent channel bias + single-token causal tail spike).
3. Paired ABBA latency, effective TFLOP/s, peak VRAM, and 50-call Video DiT step projections across
   `B=1, H=56, D=128` non-causal at `S in {4096, 4300, 8192, 16384, 32768, 62076}` comparing:
   - `bf16_sdpa(mode="flash")`
   - `sage_sm75(pv_quant="fp16")`
   - `sage_sm75(pv_quant="int8", smooth_v=True)`
"""

from __future__ import annotations

import argparse
import gc
import math
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch
import torch.nn.functional as F

from carbons_kernels.bf16_sdpa import turing_bf16_sdpa
from carbons_kernels.common.bench_harness import time_cuda_abba
from carbons_kernels.common.sass_audit import audit_so_file, find_cuobjdump
from carbons_kernels.sage_sm75 import load_extension, turing_sage_attention


@dataclass(frozen=True)
class QualityRow:
    label: str
    non_finite: int
    cosine: float
    l1: float
    rel_frob: float


@dataclass(frozen=True)
class BenchRow:
    b: int
    h_q: int
    h_kv: int
    s: int
    d: int
    is_causal: bool
    flash_ms: float
    flash_tflops: float
    fp16_pv_ms: float
    fp16_pv_tflops: float
    fp16_pv_vram_mib: float
    int8_pv_ms: float
    int8_pv_tflops: float
    int8_pv_vram_mib: float
    speedup_int8_vs_flash: float
    speedup_int8_vs_fp16_pv: float


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _query_gpu_telemetry() -> str:
    try:
        return subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except Exception as exc:  # pragma: no cover
        return f"telemetry_unavailable ({exc})"


def _sdpa_flops(b: int, h_q: int, s_q: int, s_kv: int, d: int, is_causal: bool) -> float:
    fwd = 4.0 * b * h_q * s_q * s_kv * d
    if is_causal and s_q == s_kv:
        fwd *= 0.5
    return fwd


def _measure_peak_vram_mib(fn) -> float:
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    out = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    del out
    return max(0.0, (peak - base) / (1024.0 * 1024.0))


def _compute_quality(label: str, actual: torch.Tensor, ref: torch.Tensor) -> QualityRow:
    act_f = actual.float()
    ref_f = ref.float()
    non_finite = int((~torch.isfinite(act_f)).sum().item())
    if non_finite > 0:
        return QualityRow(label=label, non_finite=non_finite, cosine=float("nan"), l1=float("inf"), rel_frob=float("inf"))
    diff = act_f - ref_f
    l1 = float(diff.abs().mean().item())
    ref_norm = float(torch.linalg.vector_norm(ref_f).item())
    act_norm = float(torch.linalg.vector_norm(act_f).item())
    rel_frob = (float(torch.linalg.vector_norm(diff).item()) / ref_norm) if ref_norm > 0.0 else 0.0
    cos = float(torch.dot(act_f.flatten(), ref_f.flatten()).item() / (act_norm * ref_norm)) if (ref_norm > 0 and act_norm > 0) else 1.0
    return QualityRow(label=label, non_finite=0, cosine=cos, l1=l1, rel_frob=rel_frob)


def _fp32_ref_rows(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    row_idx: torch.Tensor,
    is_causal: bool = False,
) -> torch.Tensor:
    qf = q[:, :, row_idx, :].float()
    kf = k.float()
    vf = v.float()
    h_q, h_kv = qf.shape[1], kf.shape[1]
    if h_q != h_kv:
        ratio = h_q // h_kv
        kf = kf.repeat_interleave(ratio, dim=1)
        vf = vf.repeat_interleave(ratio, dim=1)
    sc = 1.0 / math.sqrt(qf.shape[-1])
    scores = torch.matmul(qf, kf.transpose(-2, -1)) * sc
    if is_causal:
        k_idx = torch.arange(kf.shape[2], device=q.device).unsqueeze(0)
        mask = k_idx <= row_idx.unsqueeze(1)
        scores = scores.masked_fill(~mask, float("-inf"))
    probs = torch.nan_to_num(torch.softmax(scores, dim=-1), nan=0.0)
    return torch.matmul(probs, vf)


def run_quality_gate(device: torch.device) -> list[QualityRow]:
    print("=== 1. Numerical Quality Gate vs IEEE FP32 SDPA ===")
    rows: list[QualityRow] = []
    torch.manual_seed(20261129)

    with torch.no_grad():
        # A. Gaussian N(0, 1) DiT [1, 24, 2048, 128] BF16
        q = torch.randn(1, 24, 2048, 128, device=device, dtype=torch.bfloat16)
        k = torch.randn(1, 24, 2048, 128, device=device, dtype=torch.bfloat16)
        v = torch.randn(1, 24, 2048, 128, device=device, dtype=torch.bfloat16)
        ref = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), is_causal=False)
        rows.append(_compute_quality("N(0,1) [1,24,2048,128] pv=fp16", turing_sage_attention(q, k, v, pv_quant="fp16"), ref))
        rows.append(_compute_quality("N(0,1) [1,24,2048,128] pv=int8(smooth_v=False)", turing_sage_attention(q, k, v, pv_quant="int8", smooth_v=False), ref))
        rows.append(_compute_quality("N(0,1) [1,24,2048,128] pv=int8(smooth_v=True)", turing_sage_attention(q, k, v, pv_quant="int8", smooth_v=True), ref))
        del q, k, v, ref
        _cleanup_cuda()

        # B. Channel-biased & skewed DiT V distribution [1, 24, 2048, 128] BF16
        q = torch.randn(1, 24, 2048, 128, device=device, dtype=torch.bfloat16)
        k_bias = torch.randn(1, 24, 1, 128, device=device, dtype=torch.float32) * 8.0
        k = (torch.randn(1, 24, 2048, 128, device=device, dtype=torch.float32) + k_bias).to(torch.bfloat16)
        v_bias = torch.randn(1, 24, 1, 128, device=device, dtype=torch.float32) * 25.0
        v_bias[..., :8] = 55.0
        v_bias[..., 8:16] = -50.0
        v_std = torch.exp(torch.linspace(-1.0, 1.5, 128, device=device, dtype=torch.float32)).view(1, 1, 1, 128)
        v = (torch.randn(1, 24, 2048, 128, device=device, dtype=torch.float32) * v_std + v_bias).to(torch.bfloat16)
        ref = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), is_causal=False)
        out_fp16_b = turing_sage_attention(q, k, v, pv_quant="fp16")
        out_un_b = turing_sage_attention(q, k, v, pv_quant="int8", smooth_v=False)
        out_sm_b = turing_sage_attention(q, k, v, pv_quant="int8", smooth_v=True)
        rows.append(_compute_quality("BiasedSkewV [1,24,2048,128] pv=fp16", out_fp16_b, ref))
        rows.append(_compute_quality("BiasedSkewV [1,24,2048,128] pv=int8(smooth_v=False)", out_un_b, ref))
        rows.append(_compute_quality("BiasedSkewV [1,24,2048,128] pv=int8(smooth_v=True)", out_sm_b, ref))
        rows.append(_compute_quality("BiasedSkewV vs fp16-PV: pv=int8(smooth_v=False)", out_un_b, out_fp16_b))
        rows.append(_compute_quality("BiasedSkewV vs fp16-PV: pv=int8(smooth_v=True)", out_sm_b, out_fp16_b))
        del q, k, v, ref, out_fp16_b, out_un_b, out_sm_b
        _cleanup_cuda()

        # C. Adversarial +/-8e4 BF16 V outliers (channel bias + causal tail spike, unaligned S=1029)
        q = torch.randn(1, 32, 1029, 128, device=device, dtype=torch.bfloat16)
        k = torch.randn(1, 8, 1029, 128, device=device, dtype=torch.bfloat16)
        v = torch.randn(1, 8, 1029, 128, device=device, dtype=torch.bfloat16)
        v[:, 0, 1028, :16] = 8.0e4
        v[:, 1, 3, :] = -8.0e4
        v[:, 2, :, 0] = 8.0e4
        ref = F.scaled_dot_product_attention(q.float(), k.float(), v.float(), is_causal=True, enable_gqa=True)
        rows.append(_compute_quality("8e4 Outliers [1,32/8,1029,128] causal pv=fp16", turing_sage_attention(q, k, v, is_causal=True, pv_quant="fp16"), ref))
        rows.append(_compute_quality("8e4 Outliers [1,32/8,1029,128] causal pv=int8(smooth_v=True)", turing_sage_attention(q, k, v, is_causal=True, pv_quant="int8", smooth_v=True), ref))
        del q, k, v, ref
        _cleanup_cuda()

        # D. Production 62,076-token Video DiT shape [1, 56, 62076, 128] (head+mid+tail 192 rows vs exact FP32)
        s62 = 62076
        q62 = torch.randn(1, 56, s62, 128, device=device, dtype=torch.bfloat16)
        k62 = torch.randn(1, 56, s62, 128, device=device, dtype=torch.bfloat16)
        v62_bias = torch.randn(1, 56, 1, 128, device=device, dtype=torch.float32) * 8.0
        v62 = (torch.randn(1, 56, s62, 128, device=device, dtype=torch.float32) + v62_bias).to(torch.bfloat16)
        r_idx = torch.cat([
            torch.arange(0, 64, device=device),
            torch.arange(s62 // 2, s62 // 2 + 64, device=device),
            torch.arange(s62 - 64, s62, device=device),
        ])
        ref62 = _fp32_ref_rows(q62, k62, v62, r_idx, is_causal=False)
        out62_fp16 = turing_sage_attention(q62, k62, v62, is_causal=False, pv_quant="fp16")
        rows.append(_compute_quality("62k VideoDiT [1,56,62076,128] pv=fp16", out62_fp16[:, :, r_idx, :], ref62))
        del out62_fp16
        out62_un = turing_sage_attention(q62, k62, v62, is_causal=False, pv_quant="int8", smooth_v=False)
        rows.append(_compute_quality("62k VideoDiT [1,56,62076,128] pv=int8(smooth_v=False)", out62_un[:, :, r_idx, :], ref62))
        del out62_un
        out62_sm = turing_sage_attention(q62, k62, v62, is_causal=False, pv_quant="int8", smooth_v=True)
        rows.append(_compute_quality("62k VideoDiT [1,56,62076,128] pv=int8(smooth_v=True)", out62_sm[:, :, r_idx, :], ref62))
        del out62_sm, q62, k62, v62, ref62
        _cleanup_cuda()

    hdr = f"{'Case':54s} | {'NF':>2s} | {'Cosine':>9s} | {'Mean L1':>10s} | {'rel_frob':>10s}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(f"{r.label:54s} | {r.non_finite:2d} | {r.cosine:9.6f} | {r.l1:10.4e} | {r.rel_frob:10.4e}")
    print()
    return rows


def run_abba_table(
    title: str,
    shapes: list[tuple[int, int, int, int, int, bool]],
    device: torch.device,
    base_samples: int,
    base_warmup: int,
) -> list[BenchRow]:
    print(f"=== {title} ===")
    hdr = (
        f"{'Shape (B,Hq/Hkv,S,D,mode)':29s} | {'FlashBF16':>10s} {'TFLOP/s':>7s} | "
        f"{'SageFP16PV':>10s} {'TFLOP/s':>7s} {'VRAM':>6s} | "
        f"{'SageINT8PV':>10s} {'TFLOP/s':>7s} {'VRAM':>6s} | "
        f"{'vsFlsh':>6s} {'vsFP16PV':>8s}"
    )
    print(hdr)
    print("-" * len(hdr))

    results: list[BenchRow] = []
    for b, h_q, h_kv, s, d, causal in shapes:
        _cleanup_cuda()
        flops = _sdpa_flops(b, h_q, s, s, d, causal)

        if s <= 4300:
            warmup, samples = base_warmup, base_samples
        elif s <= 8192:
            warmup, samples = max(3, base_warmup // 2), max(11, base_samples // 2)
        elif s <= 16384:
            warmup, samples = 2, max(7, base_samples // 4)
        else:
            warmup, samples = 1, 5

        flash_samples = samples if s <= 8192 else (5 if s <= 16384 else 3)
        flash_warmup = warmup if s <= 8192 else 1

        with torch.no_grad():
            q = torch.randn(b, h_q, s, d, device=device, dtype=torch.bfloat16)
            k = torch.randn(b, h_kv, s, d, device=device, dtype=torch.bfloat16)
            v = torch.randn(b, h_kv, s, d, device=device, dtype=torch.bfloat16)

            fn_flash = lambda: turing_bf16_sdpa(q, k, v, is_causal=causal, mode="flash")
            fn_fp16_pv = lambda: turing_sage_attention(q, k, v, is_causal=causal, smooth_k=True, pv_quant="fp16")
            fn_int8_pv = lambda: turing_sage_attention(
                q, k, v, is_causal=causal, smooth_k=True, pv_quant="int8", smooth_v=True
            )

            vram_fp16 = _measure_peak_vram_mib(fn_fp16_pv)
            vram_int8 = _measure_peak_vram_mib(fn_int8_pv)

            abba_pv = time_cuda_abba(fn_fp16_pv, fn_int8_pv, warmup=warmup, samples=samples)
            mid_telem = _query_gpu_telemetry() if s == 62076 else None
            abba_fl = time_cuda_abba(fn_flash, fn_int8_pv, warmup=flash_warmup, samples=flash_samples)

            del q, k, v
            _cleanup_cuda()

        fp16_ms = abba_pv.a_median_ms
        int8_ms = abba_pv.b_median_ms
        # Anchor flash_ms to int8_ms via paired ABBA ratio so thermal clock drift cancels cleanly
        flash_ms = int8_ms * abba_fl.speedup_b_over_a

        tf_fl = (flops / (flash_ms * 1e-3)) / 1e12
        tf_fp16 = (flops / (fp16_ms * 1e-3)) / 1e12
        tf_int8 = (flops / (int8_ms * 1e-3)) / 1e12

        row = BenchRow(
            b=b,
            h_q=h_q,
            h_kv=h_kv,
            s=s,
            d=d,
            is_causal=causal,
            flash_ms=flash_ms,
            flash_tflops=tf_fl,
            fp16_pv_ms=fp16_ms,
            fp16_pv_tflops=tf_fp16,
            fp16_pv_vram_mib=vram_fp16,
            int8_pv_ms=int8_ms,
            int8_pv_tflops=tf_int8,
            int8_pv_vram_mib=vram_int8,
            speedup_int8_vs_flash=flash_ms / int8_ms,
            speedup_int8_vs_fp16_pv=abba_pv.speedup_b_over_a,
        )
        results.append(row)

        cfg = f"B={b} H={h_q}/{h_kv} S={s} D={d} {'caus' if causal else 'full'}"
        print(
            f"{cfg:29s} | {flash_ms:8.2f}ms {tf_fl:6.2f}T | "
            f"{fp16_ms:8.2f}ms {tf_fp16:6.2f}T {vram_fp16:5.0f}M | "
            f"{int8_ms:8.2f}ms {tf_int8:6.2f}T {vram_int8:5.0f}M | "
            f"{row.speedup_int8_vs_flash:5.2f}x {row.speedup_int8_vs_fp16_pv:7.2f}x"
        )
        if mid_telem is not None:
            print(f"  [mid-62k telemetry]: {mid_telem.splitlines()[0]}")
    print()
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Pass #3A SM 7.5 Full-IMMA SageAttention-2 Benchmark Suite")
    parser.add_argument("--samples", type=int, default=21, help="Base ABBA sample count for S <= 4300")
    parser.add_argument("--warmup", type=int, default=6, help="Base warmup count for S <= 4300")
    args = parser.parse_args()

    ext = load_extension()
    so_path = Path(ext.__file__).resolve()
    audit = audit_so_file(so_path)
    sass_raw = subprocess.run(
        [find_cuobjdump(), "-sass", str(so_path)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    imma_s8_count = sass_raw.count("IMMA.8816.S8.S8")
    print("=== Offline SM 7.5 SASS Audit ===")
    print(
        f"so_file: {audit.so_name}\n"
        f"IMMA.8816.S8.S8_count: {imma_s8_count}\n"
        f"HMMA.1688.F32_count:   {audit.hmma_1688_f32}\n"
        f"LDSM_count:            {audit.ldsm}\n"
        f"LDG.E.128_count:       {audit.ldg_128}\n"
        f"STS.128_count:         {audit.sts_128}\n"
        f"STL_spill_stores:      {audit.stl_spills}\n"
        f"LDL_spill_loads:       {audit.ldl_spills}\n"
    )

    if not torch.cuda.is_available():
        print("CUDA unavailable; skipping GPU benchmarks.")
        return

    device = torch.device("cuda")
    prop = torch.cuda.get_device_properties(device)
    print(f"=== GPU Device: {prop.name} (SM {prop.major}.{prop.minor}) ===")
    print(f"Telemetry (pre):  {_query_gpu_telemetry()}\n")

    # Pre-warm bf16_sdpa compilation
    _ = turing_bf16_sdpa(
        torch.randn(1, 4, 64, 128, device=device, dtype=torch.bfloat16),
        torch.randn(1, 4, 64, 128, device=device, dtype=torch.bfloat16),
        torch.randn(1, 4, 64, 128, device=device, dtype=torch.bfloat16),
        is_causal=False,
        mode="flash",
    )
    torch.cuda.synchronize()

    run_quality_gate(device)

    dit_56_shapes = [
        (1, 56, 56, 4096, 128, False),
        (1, 56, 56, 4300, 128, False),
        (1, 56, 56, 8192, 128, False),
        (1, 56, 56, 16384, 128, False),
        (1, 56, 56, 32768, 128, False),
        (1, 56, 56, 62076, 128, False),
    ]
    dit_rows = run_abba_table(
        "2. Video DiT Long-Sequence Sweep (B=1, H=56, D=128, Non-Causal, BF16)",
        dit_56_shapes,
        device,
        base_samples=args.samples,
        base_warmup=args.warmup,
    )

    # Projected 50-call Video DiT denoising step summary at S=62,076
    r62 = dit_rows[-1]
    step_flash_s = 50.0 * r62.flash_ms * 1e-3
    step_fp16_s = 50.0 * r62.fp16_pv_ms * 1e-3
    step_int8_s = 50.0 * r62.int8_pv_ms * 1e-3
    print("=== 3. Projected 50-Call Video DiT Denoising Step Summary (B=1, H=56, S=62076, D=128) ===")
    print(f"  bf16_sdpa(flash):          {r62.flash_ms:7.2f} ms/call -> {step_flash_s:6.2f} s / 50-call step")
    print(f"  sage_sm75(pv_quant='fp16'): {r62.fp16_pv_ms:7.2f} ms/call -> {step_fp16_s:6.2f} s / 50-call step")
    print(
        f"  sage_sm75(pv_quant='int8'): {r62.int8_pv_ms:7.2f} ms/call -> {step_int8_s:6.2f} s / 50-call step "
        f"(saves {step_fp16_s - step_int8_s:.2f} s/step vs fp16-PV, {step_flash_s - step_int8_s:.2f} s/step vs flash!)\n"
    )

    extra_shapes = [
        (1, 24, 24, 4096, 128, False),
        (1, 32, 8, 4096, 64, True),
        (1, 32, 8, 4096, 128, True),
        (1, 56, 56, 8192, 64, False),
    ]
    run_abba_table(
        "4. Multi-Regime Coverage (D=64 & D=128, Causal GQA & Non-Causal MHA, BF16)",
        extra_shapes,
        device,
        base_samples=args.samples,
        base_warmup=args.warmup,
    )

    print(f"Telemetry (post): {_query_gpu_telemetry()}")


if __name__ == "__main__":
    main()
