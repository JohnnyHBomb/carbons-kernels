"""ABBA CUDA-event benchmark & outlier parity suite for carbons_kernels.bf16_sdpa on SM 7.5."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import torch
import torch.nn.functional as F

from carbons_kernels.bf16_sdpa import (
    cutlass_microscaled_bf16_sdpa,
    load_extension,
    turing_bf16_rmsnorm,
    turing_bf16_rope,
    turing_bf16_sdpa,
    turing_bf16_swiglu,
)
from carbons_kernels.common.bench_harness import compute_parity, time_cuda_abba
from carbons_kernels.common.sass_audit import audit_so_file


def _query_gpu_telemetry() -> str:
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return out
    except Exception as exc:  # pragma: no cover
        return f"telemetry_unavailable ({exc})"


def _sdpa_flops(b: int, h_q: int, s_q: int, s_kv: int, d: int, is_causal: bool, include_bwd: bool = False) -> float:
    # Forward attention FLOPs: 2 * B * H_q * S_q * S_kv * D (Q@K^T) + 2 * B * H_q * S_q * S_kv * D (P@V)
    fwd = 4.0 * b * h_q * s_q * s_kv * d
    if is_causal and s_q == s_kv:
        fwd *= 0.5
    return fwd * (3.5 if include_bwd else 1.0)


def _measure_peak_vram_mib(fn) -> float:
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    out = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    del out
    return max(0.0, (peak - base) / (1024.0 * 1024.0))


def _eager_rmsnorm_bf16(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * rstd).to(torch.bfloat16) * weight


def _eager_rope_bf16(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1]
    half = d // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    c1 = cos[..., :half].view(1, 1, x.shape[2], half)
    c2 = cos[..., half:].view(1, 1, x.shape[2], half)
    s1 = sin[..., :half].view(1, 1, x.shape[2], half)
    s2 = sin[..., half:].view(1, 1, x.shape[2], half)
    return torch.cat([x1 * c1 - x2 * s1, x2 * c2 + x1 * s2], dim=-1)


def main() -> None:
    parser = argparse.ArgumentParser(description="SM 7.5 BF16 SDPA & Fused Primitives ABBA Benchmark")
    parser.add_argument("--samples", type=int, default=30, help="Paired ABBA sample count")
    parser.add_argument("--warmup", type=int, default=10, help="Warmup iterations per pair")
    args = parser.parse_args()

    ext = load_extension()
    audit = audit_so_file(Path(ext.__file__).resolve())
    print("=== Offline SASS Audit ===")
    print(audit.format_report())

    if not torch.cuda.is_available():
        print("CUDA unavailable; skipping GPU timing.")
        return

    device = torch.device("cuda")
    prop = torch.cuda.get_device_properties(device)
    print(f"=== GPU Device: {prop.name} (SM {prop.major}.{prop.minor}) ===")
    print(f"Telemetry (pre):  {_query_gpu_telemetry()}\n")

    torch.manual_seed(20261128)

    # 1. Outlier Safety Check
    print("=== 1. Adversarial Outlier Verification (B=1, H=32/8, S=1024, D=128, causal=True, 1e5 & 1e8 spikes) ===")
    q_out = torch.randn(1, 32, 1024, 128, device=device, dtype=torch.bfloat16)
    k_out = torch.randn(1, 8, 1024, 128, device=device, dtype=torch.bfloat16)
    v_out = torch.randn(1, 8, 1024, 128, device=device, dtype=torch.bfloat16)
    q_out[:, 0, 12, :16] = 1e5
    k_out[:, 0, 4, :16] = 1e5
    v_out[:, 0, 4, :] = 1e5

    with torch.no_grad():
        ref_f32 = F.scaled_dot_product_attention(
            q_out.float(), k_out.float(), v_out.float(), is_causal=True, enable_gqa=True
        )
        naive_fp16 = F.scaled_dot_product_attention(
            q_out.half(), k_out.half(), v_out.half(), is_causal=True, enable_gqa=True
        )
        stock_bf16 = F.scaled_dot_product_attention(q_out, k_out, v_out, is_causal=True, enable_gqa=True)
        cutlass_ms = cutlass_microscaled_bf16_sdpa(q_out, k_out, v_out, is_causal=True)
        flash_ms = turing_bf16_sdpa(q_out, k_out, v_out, is_causal=True, mode="flash")

    for label, tensor in (
        ("naive_fp16_cast", naive_fp16),
        ("stock_bf16_math", stock_bf16),
        ("cutlass_2E_fp16", cutlass_ms),
        ("sm75_flash_2E", flash_ms),
    ):
        pm = compute_parity(tensor, ref_f32)
        print(f"  {label:18s}: non_finite={pm.non_finite:6d}  rel_frob={pm.rel_frob:.6e}  max_abs={pm.max_abs:.6e}")

    # Intra-head dynamic range stress: token 0 in V has 1e8 while tokens 1..1023 have O(1) values
    v_intra = torch.randn(1, 8, 1024, 128, device=device, dtype=torch.bfloat16)
    v_intra[:, 0, 0, :] = 1e8
    q_intra = torch.randn(1, 32, 1024, 128, device=device, dtype=torch.bfloat16)
    k_intra = torch.randn(1, 8, 1024, 128, device=device, dtype=torch.bfloat16)
    # Zero out attention from tokens >= 1 onto token 0 by setting K[:, 0, 0] negative against Q[:, :4, 1:]
    q_intra[:, :4, 1:, 0] = 8.0
    k_intra[:, 0, 0, 0] = -8.0
    with torch.no_grad():
        ref_intra = F.scaled_dot_product_attention(
            q_intra.float(), k_intra.float(), v_intra.float(), is_causal=True, enable_gqa=True
        )[:, :4, 1:, :]
        cutlass_intra = cutlass_microscaled_bf16_sdpa(q_intra, k_intra, v_intra, is_causal=True)[:, :4, 1:, :]
        flash_intra = turing_bf16_sdpa(q_intra, k_intra, v_intra, is_causal=True, mode="flash")[:, :4, 1:, :]
    pm_c_intra = compute_parity(cutlass_intra, ref_intra)
    pm_f_intra = compute_parity(flash_intra, ref_intra)
    print(
        f"  intra-head 1e8+1.0 (head 0 non-outlier tokens): "
        f"cutlass_2E rel_frob={pm_c_intra.rel_frob:.6e} vs sm75_flash_2E rel_frob={pm_f_intra.rel_frob:.6e}\n"
    )
    del q_out, k_out, v_out, ref_f32, naive_fp16, stock_bf16, cutlass_ms, flash_ms

    # 2. Forward SDPA ABBA Benchmarks
    print(f"=== 2. Forward SDPA ABBA Benchmarks (samples={args.samples}, warmup={args.warmup}) ===")
    header = (
        f"{'Config (B,Hq/Hkv,S,D,causal)':34s} | {'Stock ms':>9s} {'TFLOP/s':>7s} {'VRAM':>7s} | "
        f"{'CUTLASS ms':>10s} {'vsStk':>6s} | {'Flash ms':>9s} {'TFLOP/s':>7s} {'VRAM':>6s} {'vsStk':>6s} {'vsCUT':>6s}"
    )
    print(header)
    print("-" * len(header))

    fwd_shapes = [
        # (B, H_q, H_kv, S, D, causal)
        (2, 32, 8, 512, 64, True),
        (2, 32, 8, 1024, 64, True),
        (2, 32, 8, 2048, 64, True),
        (1, 32, 8, 4096, 64, True),
        (2, 32, 8, 512, 128, True),
        (2, 32, 8, 1024, 128, True),
        (2, 32, 8, 2048, 128, True),
        (1, 32, 8, 4096, 128, True),
        (1, 64, 8, 512, 64, True),
        (1, 64, 8, 1024, 64, True),
        (1, 64, 8, 2048, 64, True),
        (1, 64, 8, 4096, 64, True),
        (1, 64, 8, 512, 128, True),
        (1, 64, 8, 1024, 128, True),
        (1, 64, 8, 2048, 128, True),
        (1, 64, 8, 4096, 128, True),
        # Non-causal comparisons
        (2, 32, 8, 1024, 64, False),
        (2, 32, 8, 1024, 128, False),
        (1, 32, 8, 2048, 128, False),
    ]

    for b, h_q, h_kv, s, d, causal in fwd_shapes:
        q = torch.randn(b, h_q, s, d, device=device, dtype=torch.bfloat16)
        k = torch.randn(b, h_kv, s, d, device=device, dtype=torch.bfloat16)
        v = torch.randn(b, h_kv, s, d, device=device, dtype=torch.bfloat16)
        flops = _sdpa_flops(b, h_q, s, s, d, causal, include_bwd=False)

        with torch.no_grad():
            fn_stock = lambda: F.scaled_dot_product_attention(q, k, v, is_causal=causal, enable_gqa=True)
            fn_cutlass = lambda: cutlass_microscaled_bf16_sdpa(q, k, v, is_causal=causal)
            fn_flash = lambda: turing_bf16_sdpa(q, k, v, is_causal=causal, mode="flash")

            vram_stock = _measure_peak_vram_mib(fn_stock)
            vram_flash = _measure_peak_vram_mib(fn_flash)

            abba_sf = time_cuda_abba(fn_stock, fn_flash, warmup=args.warmup, samples=args.samples)
            abba_cf = time_cuda_abba(fn_cutlass, fn_flash, warmup=args.warmup, samples=args.samples)

        stock_ms = abba_sf.a_median_ms
        flash_ms = abba_sf.b_median_ms
        cutlass_ms = abba_cf.a_median_ms
        stock_tflops = (flops / (stock_ms * 1e-3)) / 1e12
        flash_tflops = (flops / (flash_ms * 1e-3)) / 1e12
        cut_vs_stock = stock_ms / cutlass_ms

        cfg_str = f"B={b} GQA={h_q}/{h_kv} S={s} D={d} {'caus' if causal else 'full'}"
        print(
            f"{cfg_str:34s} | {stock_ms:8.3f}ms {stock_tflops:6.2f}T {vram_stock:5.0f}M | "
            f"{cutlass_ms:8.3f}ms {cut_vs_stock:5.2f}x | "
            f"{flash_ms:7.3f}ms {flash_tflops:6.2f}T {vram_flash:4.0f}M "
            f"{abba_sf.speedup_b_over_a:5.2f}x {abba_cf.speedup_b_over_a:5.2f}x"
        )
        del q, k, v

    # 3. Forward + Backward SDPA ABBA Benchmarks
    print(f"\n=== 3. Forward + Backward SDPA ABBA Benchmarks (samples={args.samples}, warmup={args.warmup}) ===")
    bwd_header = (
        f"{'Config (B,Hq/Hkv,S,D,causal)':34s} | {'Stock fwd+bwd':>13s} | "
        f"{'CUTLASS fwd+bwd':>15s} {'vsStk':>6s} | {'Flash fwd+bwd':>13s} {'TFLOP/s':>7s} {'vsStk':>6s} {'vsCUT':>6s}"
    )
    print(bwd_header)
    print("-" * len(bwd_header))

    bwd_shapes = [
        (2, 32, 8, 512, 64, True),
        (2, 32, 8, 1024, 64, True),
        (1, 32, 8, 2048, 64, True),
        (1, 32, 8, 4096, 64, True),
        (2, 32, 8, 512, 128, True),
        (2, 32, 8, 1024, 128, True),
        (1, 32, 8, 2048, 128, True),
        (1, 32, 8, 4096, 128, True),
        (1, 64, 8, 1024, 128, True),
        (1, 64, 8, 2048, 128, True),
    ]

    for b, h_q, h_kv, s, d, causal in bwd_shapes:
        q = torch.randn(b, h_q, s, d, device=device, dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn(b, h_kv, s, d, device=device, dtype=torch.bfloat16, requires_grad=True)
        v = torch.randn(b, h_kv, s, d, device=device, dtype=torch.bfloat16, requires_grad=True)
        dy = torch.randn(b, h_q, s, d, device=device, dtype=torch.bfloat16)
        flops = _sdpa_flops(b, h_q, s, s, d, causal, include_bwd=True)

        def run_stock():
            q.grad = k.grad = v.grad = None
            out = F.scaled_dot_product_attention(q, k, v, is_causal=causal, enable_gqa=True)
            out.backward(dy)

        def run_cutlass():
            q.grad = k.grad = v.grad = None
            out = cutlass_microscaled_bf16_sdpa(q, k, v, is_causal=causal)
            out.backward(dy)

        def run_flash():
            q.grad = k.grad = v.grad = None
            out = turing_bf16_sdpa(q, k, v, is_causal=causal, mode="flash")
            out.backward(dy)

        abba_sf = time_cuda_abba(run_stock, run_flash, warmup=args.warmup, samples=args.samples)
        abba_cf = time_cuda_abba(run_cutlass, run_flash, warmup=args.warmup, samples=args.samples)
        flash_tflops = (flops / (abba_sf.b_median_ms * 1e-3)) / 1e12
        cut_vs_stk = abba_sf.a_median_ms / abba_cf.a_median_ms

        cfg_str = f"B={b} GQA={h_q}/{h_kv} S={s} D={d} caus"
        print(
            f"{cfg_str:34s} | {abba_sf.a_median_ms:11.3f}ms | "
            f"{abba_cf.a_median_ms:13.3f}ms {cut_vs_stk:5.2f}x | "
            f"{abba_sf.b_median_ms:11.3f}ms {flash_tflops:6.2f}T "
            f"{abba_sf.speedup_b_over_a:5.2f}x {abba_cf.speedup_b_over_a:5.2f}x"
        )
        del q, k, v, dy

    # 4. Fused BF16 Primitives ABBA Benchmarks
    print(f"\n=== 4. Fused BF16 Transformer Primitives ABBA Benchmarks (samples={args.samples}) ===")
    for s in (512, 1024, 2048, 4096):
        x = torch.randn(2, s, 4096, device=device, dtype=torch.bfloat16)
        w = torch.ones(4096, device=device, dtype=torch.bfloat16)
        bytes_moved = (2 * x.numel() + w.numel()) * 2
        abba_rms = time_cuda_abba(
            lambda: _eager_rmsnorm_bf16(x, w, 1e-6),
            lambda: turing_bf16_rmsnorm(x, w, 1e-6),
            warmup=args.warmup,
            samples=args.samples,
        )
        gbps = (bytes_moved / (abba_rms.b_median_ms * 1e-3)) / 1e9
        print(
            f"  RMSNorm fwd  [2, {s:4d}, 4096]: eager={abba_rms.a_median_ms:6.3f}ms  "
            f"fused={abba_rms.b_median_ms:6.3f}ms  speedup={abba_rms.speedup_b_over_a:5.2f}x  ({gbps:6.1f} GB/s)"
        )
        del x, w

    for s in (512, 1024, 2048, 4096):
        gate = torch.randn(2, s, 11008, device=device, dtype=torch.bfloat16)
        up = torch.randn(2, s, 11008, device=device, dtype=torch.bfloat16)
        bytes_moved = 3 * gate.numel() * 2
        abba_swi = time_cuda_abba(
            lambda: F.silu(gate) * up,
            lambda: turing_bf16_swiglu(gate, up),
            warmup=args.warmup,
            samples=args.samples,
        )
        gbps = (bytes_moved / (abba_swi.b_median_ms * 1e-3)) / 1e9
        print(
            f"  SwiGLU  fwd  [2, {s:4d},11008]: eager={abba_swi.a_median_ms:6.3f}ms  "
            f"fused={abba_swi.b_median_ms:6.3f}ms  speedup={abba_swi.speedup_b_over_a:5.2f}x  ({gbps:6.1f} GB/s)"
        )
        del gate, up

    for s in (512, 1024, 2048, 4096):
        x = torch.randn(2, 32, s, 128, device=device, dtype=torch.bfloat16)
        cos = torch.randn(s, 128, device=device, dtype=torch.bfloat16)
        sin = torch.randn(s, 128, device=device, dtype=torch.bfloat16)
        bytes_moved = (2 * x.numel() + 2 * cos.numel()) * 2
        abba_rope = time_cuda_abba(
            lambda: _eager_rope_bf16(x, cos, sin),
            lambda: turing_bf16_rope(x, cos, sin),
            warmup=args.warmup,
            samples=args.samples,
        )
        gbps = (bytes_moved / (abba_rope.b_median_ms * 1e-3)) / 1e9
        print(
            f"  RoPE    fwd  [2,32,{s:4d}, 128]: eager={abba_rope.a_median_ms:6.3f}ms  "
            f"fused={abba_rope.b_median_ms:6.3f}ms  speedup={abba_rope.speedup_b_over_a:5.2f}x  ({gbps:6.1f} GB/s)"
        )
        del x, cos, sin

    print(f"\nTelemetry (post): {_query_gpu_telemetry()}")


if __name__ == "__main__":
    main()
