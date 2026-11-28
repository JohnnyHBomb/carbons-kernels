"""Paired ABBA CUDA-event benchmark & numerical parity qualification for carbons_kernels.mxfp4_tc."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch
import torch.nn.functional as F

from carbons_kernels.common.bench_harness import compute_parity, time_cuda_abba
from carbons_kernels.common.sass_audit import audit_so_file, find_cuobjdump
from carbons_kernels.mxfp4_tc import (
    dequant_mxfp4_ref,
    dequant_nvfp4_ref,
    load_extension,
    pack_mxfp4,
    pack_nvfp4,
    turing_mxfp4_gemm,
    turing_nvfp4_gemm,
)

DECODE_M = (1, 4, 16, 32)
PREFILL_M = (512, 2048, 4096)
NK_SHAPES = ((2880, 2880), (4096, 4096), (8192, 8192))


def query_gpu_telemetry() -> dict[str, str]:
    """Query public GPU model, clocks, power, and temperature via nvidia-smi (no hostnames)."""
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,compute_cap,clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu",
                "--format=csv,noheader",
                "-i",
                "0",
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        fields = [f.strip() for f in out.split(",")]
        keys = ("gpu_name", "compute_cap", "sm_clock", "mem_clock", "power_draw", "power_limit", "temp_c")
        return dict(zip(keys, fields))
    except Exception as exc:  # pragma: no cover
        return {"telemetry_error": str(exc)}


def naive_dequant_mxfp4_cublas(
    a_fp16: torch.Tensor,
    w_fp4: torch.Tensor,
    s_e8m0: torch.Tensor,
    lut_fp16: torch.Tensor,
) -> torch.Tensor:
    """Baseline: runtime unpack E2M1 + E8M0 scale into FP16 weight buffer followed by FP16 cuBLAS."""
    k_actual = a_fp16.shape[1]
    lo = (w_fp4 & 0x0F).to(torch.long)
    hi = ((w_fp4 >> 4) & 0x0F).to(torch.long)
    vals_fp16 = torch.stack((lut_fp16[lo], lut_fp16[hi]), dim=-1).reshape(w_fp4.shape[0], -1)[:, :k_actual]
    raw = s_e8m0.to(torch.int32)
    scale_f32 = torch.where(raw == 0, torch.tensor(0x00400000, dtype=torch.int32, device=raw.device), raw << 23).view(
        torch.float32
    )
    w_deq_fp16 = (vals_fp16.float() * scale_f32.repeat_interleave(32, dim=1)[:, :k_actual]).half()
    return F.linear(a_fp16, w_deq_fp16)


def effective_tflops(m: int, n: int, k: int, ms: float) -> float:
    return (2.0 * m * n * k) / (ms * 1.0e9)


def effective_gbps_fp4(m: int, n: int, k: int, ms: float, scale_block: int = 32) -> float:
    bytes_a = m * k * 2
    bytes_w = n * ((k + 1) // 2) + n * ((k + scale_block - 1) // scale_block)
    bytes_c = m * n * 2
    return (bytes_a + bytes_w + bytes_c) / (ms * 1.0e6)


def run_suite(samples: int = 30, warmup: int = 10, json_out: Path | None = None) -> dict:
    ext = load_extension()
    so_path = Path(ext.__file__).resolve()
    sass = audit_so_file(so_path)
    sass_text = subprocess.run(
        [find_cuobjdump(), "-sass", str(so_path)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    imma_8816_s8_s8 = sass_text.count("IMMA.8816.S8.S8")
    print("=== Stage A: Offline SASS & Spill Audit ===")
    print(sass.format_report().rstrip())
    print(f"IMMA.8816.S8.S8_count (sm_75 cuobjdump mnemonic): {imma_8816_s8_s8}\n")

    telemetry_start = query_gpu_telemetry()
    print("=== GPU Telemetry (Start) ===")
    print(json.dumps(telemetry_start, indent=2))

    lut_fp16 = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        device="cuda",
        dtype=torch.float16,
    )

    mxfp4_rows: list[dict] = []
    nvfp4_rows: list[dict] = []

    print("\n=== Stage B: MXFP4 Paired ABBA Benchmarks (samples=%d, warmup=%d) ===" % (samples, warmup))
    header = (
        f"{'M':>5} {'N':>5} {'K':>5} | "
        f"{'Deq+cuBLAS':>10} {'FP16cuBLAS':>10} {'HMMA(ms)':>9} {'IMMA(ms)':>9} | "
        f"{'HMMA TFLOP':>10} {'IMMA TOPS':>10} {'vsDeq(H/I)':>13} {'vsFP16(H/I)':>13} | "
        f"{'Err(H / I)':>19}"
    )
    print(header)
    print("-" * len(header))

    torch.manual_seed(20261128)
    for n_cols, k_cols in NK_SHAPES:
        w_src = torch.randn(n_cols, k_cols, device="cuda", dtype=torch.float16) * 0.5
        packed_mx = pack_mxfp4(w_src)
        w_ref_f32 = dequant_mxfp4_ref(packed_mx, out_dtype=torch.float32)
        w_cached_fp16 = w_ref_f32.half().contiguous()

        for m_rows in (*DECODE_M, *PREFILL_M):
            a_fp16 = torch.randn(m_rows, k_cols, device="cuda", dtype=torch.float16)
            ref_f32 = a_fp16.float() @ w_ref_f32.t()

            y_hmma_f32 = turing_mxfp4_gemm(a_fp16, packed_mx, mode="hmma", out_dtype="fp32")
            y_imma_f32 = turing_mxfp4_gemm(a_fp16, packed_mx, mode="imma", out_dtype="fp32")
            par_hmma = compute_parity(y_hmma_f32, ref_f32)
            par_imma = compute_parity(y_imma_f32, ref_f32)
            del ref_f32, y_hmma_f32, y_imma_f32

            fn_deq = lambda: naive_dequant_mxfp4_cublas(a_fp16, packed_mx.w_fp4, packed_mx.scale_e8m0, lut_fp16)
            fn_cublas = lambda: F.linear(a_fp16, w_cached_fp16)
            fn_hmma = lambda: turing_mxfp4_gemm(a_fp16, packed_mx, mode="hmma", out_dtype="fp16")
            fn_imma = lambda: turing_mxfp4_gemm(a_fp16, packed_mx, mode="imma", out_dtype="fp16")

            abba_deq_hmma = time_cuda_abba(fn_deq, fn_hmma, warmup=warmup, samples=samples)
            abba_cublas_hmma = time_cuda_abba(fn_cublas, fn_hmma, warmup=warmup, samples=samples)
            abba_hmma_imma = time_cuda_abba(fn_hmma, fn_imma, warmup=warmup, samples=samples)

            deq_ms = abba_deq_hmma.a_median_ms
            cublas_ms = abba_cublas_hmma.a_median_ms
            hmma_ms = abba_hmma_imma.a_median_ms
            imma_ms = abba_hmma_imma.b_median_ms

            hmma_tflops = effective_tflops(m_rows, n_cols, k_cols, hmma_ms)
            imma_tops = effective_tflops(m_rows, n_cols, k_cols, imma_ms)
            hmma_gbps = effective_gbps_fp4(m_rows, n_cols, k_cols, hmma_ms, 32)
            imma_gbps = effective_gbps_fp4(m_rows, n_cols, k_cols, imma_ms, 32)

            sp_deq_h = deq_ms / hmma_ms
            sp_deq_i = deq_ms / imma_ms
            sp_fp16_h = cublas_ms / hmma_ms
            sp_fp16_i = cublas_ms / imma_ms

            print(
                f"{m_rows:5d} {n_cols:5d} {k_cols:5d} | "
                f"{deq_ms:10.4f} {cublas_ms:10.4f} {hmma_ms:9.4f} {imma_ms:9.4f} | "
                f"{hmma_tflops:10.2f} {imma_tops:10.2f} "
                f"{sp_deq_h:5.2f}x/{sp_deq_i:5.2f}x "
                f"{sp_fp16_h:5.2f}x/{sp_fp16_i:5.2f}x | "
                f"{par_hmma.rel_frob:.2e} / {par_imma.rel_frob:.2e}"
            )

            mxfp4_rows.append(
                {
                    "M": m_rows,
                    "N": n_cols,
                    "K": k_cols,
                    "dequant_cublas_ms": deq_ms,
                    "fp16_cublas_ms": cublas_ms,
                    "hmma_ms": hmma_ms,
                    "imma_ms": imma_ms,
                    "hmma_tflops": hmma_tflops,
                    "imma_tops": imma_tops,
                    "hmma_gbps": hmma_gbps,
                    "imma_gbps": imma_gbps,
                    "speedup_hmma_vs_dequant": sp_deq_h,
                    "speedup_imma_vs_dequant": sp_deq_i,
                    "speedup_hmma_vs_fp16_cublas": sp_fp16_h,
                    "speedup_imma_vs_fp16_cublas": sp_fp16_i,
                    "speedup_imma_vs_hmma": abba_hmma_imma.speedup_b_over_a,
                    "hmma_rel_frob": par_hmma.rel_frob,
                    "hmma_non_finite": par_hmma.non_finite,
                    "imma_rel_frob": par_imma.rel_frob,
                    "imma_non_finite": par_imma.non_finite,
                }
            )
        del w_src, packed_mx, w_ref_f32, w_cached_fp16
        torch.cuda.empty_cache()

    print("\n=== Stage B: NVFP4 (E2M1 + per-16 E4M3FN + global_scale) Spot Benchmarks ===")
    for m_rows, n_cols, k_cols in ((1, 4096, 4096), (16, 4096, 4096), (2048, 4096, 4096), (4096, 4096, 4096)):
        w_src = torch.randn(n_cols, k_cols, device="cuda", dtype=torch.float16) * 0.5
        packed_nv = pack_nvfp4(w_src)
        w_ref_nv = dequant_nvfp4_ref(packed_nv, out_dtype=torch.float32)
        w_fp16_nv = w_ref_nv.half().contiguous()
        a_fp16 = torch.randn(m_rows, k_cols, device="cuda", dtype=torch.float16)
        ref_nv = a_fp16.float() @ w_ref_nv.t()

        par_nv_h = compute_parity(turing_nvfp4_gemm(a_fp16, packed_nv, mode="hmma", out_dtype="fp32"), ref_nv)
        par_nv_i = compute_parity(turing_nvfp4_gemm(a_fp16, packed_nv, mode="imma", out_dtype="fp32"), ref_nv)
        del ref_nv, w_ref_nv

        abba_c_h = time_cuda_abba(
            lambda: F.linear(a_fp16, w_fp16_nv),
            lambda: turing_nvfp4_gemm(a_fp16, packed_nv, mode="hmma", out_dtype="fp16"),
            warmup=warmup,
            samples=samples,
        )
        abba_h_i = time_cuda_abba(
            lambda: turing_nvfp4_gemm(a_fp16, packed_nv, mode="hmma", out_dtype="fp16"),
            lambda: turing_nvfp4_gemm(a_fp16, packed_nv, mode="imma", out_dtype="fp16"),
            warmup=warmup,
            samples=samples,
        )
        h_ms = abba_h_i.a_median_ms
        i_ms = abba_h_i.b_median_ms
        c_ms = abba_c_h.a_median_ms
        print(
            f"NVFP4 M={m_rows:4d} N={n_cols} K={k_cols}: "
            f"FP16cuBLAS={c_ms:.4f}ms | HMMA={h_ms:.4f}ms ({effective_tflops(m_rows, n_cols, k_cols, h_ms):.2f} TFLOPS, err={par_nv_h.rel_frob:.2e}) | "
            f"IMMA={i_ms:.4f}ms ({effective_tflops(m_rows, n_cols, k_cols, i_ms):.2f} TOPS, err={par_nv_i.rel_frob:.2e})"
        )
        nvfp4_rows.append(
            {
                "M": m_rows,
                "N": n_cols,
                "K": k_cols,
                "fp16_cublas_ms": c_ms,
                "hmma_ms": h_ms,
                "imma_ms": i_ms,
                "hmma_tflops": effective_tflops(m_rows, n_cols, k_cols, h_ms),
                "imma_tops": effective_tflops(m_rows, n_cols, k_cols, i_ms),
                "hmma_rel_frob": par_nv_h.rel_frob,
                "imma_rel_frob": par_nv_i.rel_frob,
            }
        )

    telemetry_end = query_gpu_telemetry()
    print("\n=== GPU Telemetry (End) ===")
    print(json.dumps(telemetry_end, indent=2))

    summary = {
        "sass_audit": {
            "so_name": sass.so_name,
            "hmma_1688_f32": sass.hmma_1688_f32,
            "imma_8816_s32": sass.imma_8816_s32,
            "imma_8816_s8_s8": imma_8816_s8_s8,
            "ldsm": sass.ldsm,
            "ldg_128": sass.ldg_128,
            "sts_128": sass.sts_128,
            "stl_spills": sass.stl_spills,
            "ldl_spills": sass.ldl_spills,
            "resource_usage": sass.resource_usage,
        },
        "telemetry_start": telemetry_start,
        "telemetry_end": telemetry_end,
        "samples": samples,
        "warmup": warmup,
        "mxfp4": mxfp4_rows,
        "nvfp4": nvfp4_rows,
    }
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="SM 7.5 MXFP4 / NVFP4 Tensor Core ABBA benchmark")
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()
    run_suite(samples=args.samples, warmup=args.warmup, json_out=args.json_out)


if __name__ == "__main__":
    main()
