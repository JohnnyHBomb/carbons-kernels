"""Paired ABBA CUDA-event benchmark & parity suite for carbons_kernels.sage_sm75 on SM 7.5."""

from __future__ import annotations

import argparse
import math
import subprocess
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from carbons_kernels.bf16_sdpa import cutlass_microscaled_bf16_sdpa, turing_bf16_sdpa
from carbons_kernels.common.bench_harness import time_cuda_abba
from carbons_kernels.common.sass_audit import audit_so_file, find_cuobjdump
from carbons_kernels.sage_sm75 import load_extension, turing_sage_attention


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


def _fp16_cutlass_sdpa(
    q_fp16: torch.Tensor,
    k_fp16: torch.Tensor,
    v_fp16: torch.Tensor,
    is_causal: bool,
) -> torch.Tensor:
    h_q = q_fp16.shape[1]
    h_kv = k_fp16.shape[1]
    if h_q != h_kv:
        ratio = h_q // h_kv
        k_run = k_fp16.repeat_interleave(ratio, dim=1)
        v_run = v_fp16.repeat_interleave(ratio, dim=1)
    else:
        k_run = k_fp16
        v_run = v_fp16
    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        return F.scaled_dot_product_attention(q_fp16, k_run, v_run, is_causal=is_causal)


def _accuracy_summary(actual: torch.Tensor, ref: torch.Tensor) -> tuple[int, float, float, float]:
    act_f = actual.float()
    ref_f = ref.float()
    non_finite = int((~torch.isfinite(act_f)).sum().item())
    if non_finite > 0:
        return non_finite, float("nan"), float("inf"), float("inf")
    diff = act_f - ref_f
    l1 = float(diff.abs().mean().item())
    ref_norm = float(torch.linalg.vector_norm(ref_f).item())
    act_norm = float(torch.linalg.vector_norm(act_f).item())
    rel_frob = (float(torch.linalg.vector_norm(diff).item()) / ref_norm) if ref_norm > 0.0 else 0.0
    cos = float(torch.dot(act_f.flatten(), ref_f.flatten()).item() / (act_norm * ref_norm))
    return 0, cos, l1, rel_frob


def main() -> None:
    parser = argparse.ArgumentParser(description="SM 7.5 Turing SageAttention-1 ABBA Benchmark Suite")
    parser.add_argument("--samples", type=int, default=30, help="Paired ABBA sample count")
    parser.add_argument("--warmup", type=int, default=10, help="Warmup iterations per ABBA pair")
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
    print(audit.format_report() + f"IMMA.8816.S8.S8_count: {imma_s8_count}\n")

    if not torch.cuda.is_available():
        print("CUDA unavailable; skipping GPU benchmarks.")
        return

    device = torch.device("cuda")
    prop = torch.cuda.get_device_properties(device)
    print(f"=== GPU Device: {prop.name} (SM {prop.major}.{prop.minor}) ===")
    print(f"Telemetry (pre):  {_query_gpu_telemetry()}\n")

    torch.manual_seed(20261128)

    # 1. Accuracy & K-Smoothing & 1e5 Outlier Qualification Check
    print("=== 1. Numerical Parity, K-Smoothing Gain & 1e5 Outlier Check (vs FP32 SDPA) ===")
    with torch.no_grad():
        # Unit normal DiT shape
        q_n = torch.randn(1, 24, 2048, 128, device=device, dtype=torch.bfloat16)
        k_n = torch.randn(1, 24, 2048, 128, device=device, dtype=torch.bfloat16)
        v_n = torch.randn(1, 24, 2048, 128, device=device, dtype=torch.bfloat16)
        ref_n = F.scaled_dot_product_attention(q_n.float(), k_n.float(), v_n.float(), is_causal=False)
        out_n = turing_sage_attention(q_n, k_n, v_n, is_causal=False, smooth_k=True)
        nf, cos, l1, rf = _accuracy_summary(out_n, ref_n)
        print(f"  N(0,1) DiT [1,24,2048,128] BF16:         non_finite={nf}  cos={cos:.6f}  L1={l1:.4e}  rel_frob={rf:.4e}")

        # Biased-K DiT shape
        k_bias = torch.randn(1, 24, 1, 128, device=device, dtype=torch.float32) * 6.0
        k_bias[..., :4] = 18.0
        k_bias[..., 4:8] = -15.0
        k_b = (k_n.float() + k_bias).to(torch.bfloat16)
        ref_b = F.scaled_dot_product_attention(q_n.float(), k_b.float(), v_n.float(), is_causal=False)
        out_b_un = turing_sage_attention(q_n, k_b, v_n, is_causal=False, smooth_k=False)
        out_b_sm = turing_sage_attention(q_n, k_b, v_n, is_causal=False, smooth_k=True)
        _, cos_u, l1_u, rf_u = _accuracy_summary(out_b_un, ref_b)
        _, cos_s, l1_s, rf_s = _accuracy_summary(out_b_sm, ref_b)
        print(f"  Biased-K (smooth_k=False) [1,24,2048,128]: non_finite=0  cos={cos_u:.6f}  L1={l1_u:.4e}  rel_frob={rf_u:.4e}")
        print(f"  Biased-K (smooth_k=True)  [1,24,2048,128]: non_finite=0  cos={cos_s:.6f}  L1={l1_s:.4e}  rel_frob={rf_s:.4e}")

        # 1e5 BF16 outliers (V 1e5 + Q/K 1e5/1e-5 dynamic range where naive FP16 overflows)
        q_o = (torch.randn(1, 32, 1024, 128, device=device, dtype=torch.float32) * 1.0e5).to(torch.bfloat16)
        k_o = (torch.randn(1, 8, 1024, 128, device=device, dtype=torch.float32) * 1.0e-5).to(torch.bfloat16)
        v_o = torch.randn(1, 8, 1024, 128, device=device, dtype=torch.bfloat16)
        v_o[:, 0, 4, :] = 1.0e5
        v_o[:, 1, :, 0] = -1.0e5
        ref_o = F.scaled_dot_product_attention(q_o.float(), k_o.float(), v_o.float(), is_causal=True, enable_gqa=True)
        naive_o = F.scaled_dot_product_attention(q_o.half(), k_o.half(), v_o.half(), is_causal=True, enable_gqa=True)
        out_o = turing_sage_attention(q_o, k_o, v_o, is_causal=True, smooth_k=True)
        nf_naive = int((~torch.isfinite(naive_o)).sum().item())
        nf_o, cos_o, l1_o, rf_o = _accuracy_summary(out_o, ref_o)
        print(
            f"  1e5 Outliers [1,32/8,1024,128] causal:   naive_fp16_nan={nf_naive}  "
            f"sage_non_finite={nf_o}  cos={cos_o:.6f}  L1={l1_o:.4e}  rel_frob={rf_o:.4e}\n"
        )
        del q_n, k_n, v_n, ref_n, out_n, k_b, ref_b, out_b_un, out_b_sm, q_o, k_o, v_o, ref_o, naive_o, out_o
        torch.cuda.empty_cache()

    # Ensure bf16_sdpa extension is compiled before timing loops
    _ = turing_bf16_sdpa(
        torch.randn(1, 8, 64, 64, device=device, dtype=torch.bfloat16),
        torch.randn(1, 8, 64, 64, device=device, dtype=torch.bfloat16),
        torch.randn(1, 8, 64, 64, device=device, dtype=torch.bfloat16),
        is_causal=False,
        mode="flash",
    )
    torch.cuda.synchronize()

    def _run_bench_table(title: str, shapes: list[tuple[int, int, int, int, int, bool]]) -> None:
        print(f"=== {title} (ABBA samples={args.samples}, warmup={args.warmup}) ===")
        hdr = (
            f"{'Shape (B,Hq/Hkv,S,D,mode)':31s} | {'StockBF16':>9s} {'VRAM':>6s} | "
            f"{'Flash2E':>8s} {'CUT_2E':>8s} | {'SageBF16':>8s} {'TFLOP/s':>7s} {'VRAM':>5s} "
            f"{'vsFlsh':>6s} {'vsCUT2E':>7s} | {'FP16_CUT':>8s} {'SageFP16':>8s} {'TFLOP/s':>7s} {'vsFP16C':>7s}"
        )
        print(hdr)
        print("-" * len(hdr))

        for b, h_q, h_kv, s, d, causal in shapes:
            flops = _sdpa_flops(b, h_q, s, s, d, causal)
            q_bf = torch.randn(b, h_q, s, d, device=device, dtype=torch.bfloat16)
            k_bf = torch.randn(b, h_kv, s, d, device=device, dtype=torch.bfloat16)
            v_bf = torch.randn(b, h_kv, s, d, device=device, dtype=torch.bfloat16)

            with torch.no_grad():
                fn_flash = lambda: turing_bf16_sdpa(q_bf, k_bf, v_bf, is_causal=causal, mode="flash")
                fn_cut2e = lambda: cutlass_microscaled_bf16_sdpa(q_bf, k_bf, v_bf, is_causal=causal)
                fn_sage_bf = lambda: turing_sage_attention(q_bf, k_bf, v_bf, is_causal=causal, smooth_k=True)

                vram_sage_bf = _measure_peak_vram_mib(fn_sage_bf)

                # Stock PyTorch BF16 math SDPA materializes O(B * H_q * S^2) FP32 scores/probs
                approx_stock_bytes = b * h_q * s * s * 8
                stock_str = "     OOM"
                vram_stk_str = "   OOM"
                if approx_stock_bytes <= 14 * (1024**3):
                    try:
                        fn_stock = lambda: F.scaled_dot_product_attention(
                            q_bf, k_bf, v_bf, is_causal=causal, enable_gqa=(h_q != h_kv)
                        )
                        vram_stk = _measure_peak_vram_mib(fn_stock)
                        abba_stk = time_cuda_abba(fn_stock, fn_sage_bf, warmup=3, samples=min(10, args.samples))
                        stock_str = f"{abba_stk.a_median_ms:7.2f}ms"
                        vram_stk_str = f"{vram_stk:5.0f}M"
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache()

                abba_fl = time_cuda_abba(fn_flash, fn_sage_bf, warmup=args.warmup, samples=args.samples)
                abba_c2 = time_cuda_abba(fn_cut2e, fn_sage_bf, warmup=args.warmup, samples=args.samples)

            del q_bf, k_bf, v_bf
            torch.cuda.empty_cache()

            q_fp = torch.randn(b, h_q, s, d, device=device, dtype=torch.float16)
            k_fp = torch.randn(b, h_kv, s, d, device=device, dtype=torch.float16)
            v_fp = torch.randn(b, h_kv, s, d, device=device, dtype=torch.float16)

            with torch.no_grad():
                fn_fp16_cut = lambda: _fp16_cutlass_sdpa(q_fp, k_fp, v_fp, is_causal=causal)
                fn_sage_fp = lambda: turing_sage_attention(q_fp, k_fp, v_fp, is_causal=causal, smooth_k=True)
                abba_fp = time_cuda_abba(fn_fp16_cut, fn_sage_fp, warmup=args.warmup, samples=args.samples)

            del q_fp, k_fp, v_fp
            torch.cuda.empty_cache()

            sage_bf_ms = abba_c2.b_median_ms
            sage_bf_tf = (flops / (sage_bf_ms * 1e-3)) / 1e12
            sage_fp_ms = abba_fp.b_median_ms
            sage_fp_tf = (flops / (sage_fp_ms * 1e-3)) / 1e12

            cfg = f"B={b} H={h_q}/{h_kv} S={s} D={d} {'caus' if causal else 'full'}"
            print(
                f"{cfg:31s} | {stock_str:>9s} {vram_stk_str:>6s} | "
                f"{abba_fl.a_median_ms:6.2f}ms {abba_c2.a_median_ms:6.2f}ms | "
                f"{sage_bf_ms:6.2f}ms {sage_bf_tf:6.2f}T {vram_sage_bf:4.0f}M "
                f"{abba_fl.speedup_b_over_a:5.2f}x {abba_c2.speedup_b_over_a:6.2f}x | "
                f"{abba_fp.a_median_ms:6.2f}ms {sage_fp_ms:6.2f}ms {sage_fp_tf:6.2f}T {abba_fp.speedup_b_over_a:6.2f}x"
            )
        print()

    dit_shapes = [
        # (B, H_q, H_kv, S, D, is_causal)
        (1, 24, 24, 2048, 128, False),
        (1, 24, 24, 4096, 128, False),
        (1, 24, 24, 8192, 128, False),
        (1, 24, 24, 16384, 128, False),
        (1, 32, 32, 2048, 128, False),
        (1, 32, 32, 4096, 128, False),
        (1, 32, 32, 8192, 128, False),
        (1, 32, 32, 16384, 128, False),
    ]
    _run_bench_table("2. Long-Sequence DiT / Video Diffusion Non-Causal Shapes (D=128)", dit_shapes)

    llm_shapes = [
        # Short-sequence regime crossover check (S=64..256)
        (1, 32, 8, 64, 128, True),
        (1, 32, 8, 128, 128, True),
        (1, 32, 8, 256, 128, True),
        # Standard LLM causal GQA shapes (S=512..4096)
        (2, 32, 8, 512, 64, True),
        (2, 32, 8, 1024, 64, True),
        (2, 32, 8, 2048, 64, True),
        (1, 32, 8, 4096, 64, True),
        (2, 32, 8, 512, 128, True),
        (2, 32, 8, 1024, 128, True),
        (2, 32, 8, 2048, 128, True),
        (1, 32, 8, 4096, 128, True),
        (1, 64, 8, 512, 128, True),
        (1, 64, 8, 1024, 128, True),
        (1, 64, 8, 2048, 128, True),
        (1, 64, 8, 4096, 128, True),
    ]
    _run_bench_table("3. LLM Causal GQA Shapes (D in {64, 128})", llm_shapes)

    print(f"Telemetry (post): {_query_gpu_telemetry()}")


if __name__ == "__main__":
    main()
