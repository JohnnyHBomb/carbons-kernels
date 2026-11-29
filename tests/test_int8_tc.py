"""SASS audit, quantization, and adversarial SM 7.5 parity tests for carbons_kernels.int8_tc."""

from __future__ import annotations

import re
import shutil
import unittest
from pathlib import Path

import torch
import torch.nn as nn

from carbons_kernels.common.sass_audit import audit_so_file, find_cuobjdump
from carbons_kernels.int8_tc import (
    TuringInt8RowwiseLinear,
    load_extension,
    quantize_bf16_to_int8_rowscale,
    quantize_to_int8_rowscale,
    quantize_weight_int8_per_row,
    turing_int8_rowwise_linear,
    turing_int8_rowwise_linear_prequant_x,
    unpack_int8_to_fp16,
)


def _has_nvcc_and_cuobjdump() -> bool:
    has_nvcc = shutil.which("nvcc") is not None or Path("/opt/cuda/bin/nvcc").is_file()
    try:
        find_cuobjdump()
        has_objdump = True
    except FileNotFoundError:
        has_objdump = False
    return has_nvcc and has_objdump


def _cosine_and_nonfinite_chunked(
    actual: torch.Tensor,
    x: torch.Tensor,
    w_int8: torch.Tensor,
    w_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    chunk_m: int = 4096,
) -> tuple[int, float, float]:
    """Compute exact FP32 reference `(x @ (w_int8 * w_scale).T) + bias` in M-chunks without huge peak VRAM."""
    act_2d = actual.reshape(-1, actual.shape[-1])
    x_2d = x.reshape(-1, x.shape[-1])
    m_total = x_2d.shape[0]
    ws_1d = w_scale.reshape(-1).float()
    b_1d = bias.reshape(-1).float() if bias is not None else None

    # Dequantize weight [N, K] in FP32 once (e.g. 5376x5376 = 110 MiB, 80640x1024 = 315 MiB)
    w_deq = w_int8.float() * ws_1d.unsqueeze(1)

    non_finite = 0
    dot_ar = 0.0
    norm_a_sq = 0.0
    norm_r_sq = 0.0
    diff_sq = 0.0

    for m0 in range(0, m_total, chunk_m):
        m1 = min(m_total, m0 + chunk_m)
        a_blk = act_2d[m0:m1].float()
        nf = int((~torch.isfinite(a_blk)).sum().item())
        non_finite += nf
        if nf > 0:
            return non_finite, 0.0, float("inf")

        r_blk = x_2d[m0:m1].float() @ w_deq.t()
        if b_1d is not None:
            r_blk = r_blk + b_1d.unsqueeze(0)

        dot_ar += float((a_blk * r_blk).sum(dtype=torch.float64).item())
        norm_a_sq += float((a_blk * a_blk).sum(dtype=torch.float64).item())
        norm_r_sq += float((r_blk * r_blk).sum(dtype=torch.float64).item())
        d_blk = a_blk - r_blk
        diff_sq += float((d_blk * d_blk).sum(dtype=torch.float64).item())

    denom = (norm_a_sq**0.5) * (norm_r_sq**0.5)
    cos = (dot_ar / denom) if denom > 0.0 else 1.0
    rel_frob = ((diff_sq**0.5) / (norm_r_sq**0.5)) if norm_r_sq > 0.0 else 0.0
    return non_finite, cos, rel_frob


class TestInt8CpuAndSass(unittest.TestCase):
    def test_public_exports(self) -> None:
        self.assertTrue(callable(load_extension))
        self.assertTrue(callable(turing_int8_rowwise_linear))
        self.assertTrue(callable(turing_int8_rowwise_linear_prequant_x))
        self.assertTrue(callable(quantize_to_int8_rowscale))
        self.assertTrue(callable(quantize_bf16_to_int8_rowscale))
        self.assertTrue(callable(quantize_weight_int8_per_row))
        self.assertTrue(callable(unpack_int8_to_fp16))
        self.assertTrue(issubclass(TuringInt8RowwiseLinear, nn.Module))

    def test_cpu_weight_quantization_helper(self) -> None:
        torch.manual_seed(0)
        w = torch.randn(37, 259, dtype=torch.float32) * 3.5
        w[5].zero_()
        for s_dt in (torch.float32, torch.bfloat16, torch.float16):
            w_q, w_s = quantize_weight_int8_per_row(w, scale_dtype=s_dt)
            self.assertEqual(w_q.dtype, torch.int8)
            self.assertEqual(w_q.shape, (37, 259))
            self.assertEqual(w_s.dtype, s_dt)
            self.assertEqual(w_s.shape, (37,))
            self.assertEqual(int((~torch.isfinite(w_s.float())).sum().item()), 0)
            self.assertTrue(torch.all(w_q[5] == 0))
            self.assertEqual(float(w_s[5].float().item()), 0.0)

    @unittest.skipUnless(_has_nvcc_and_cuobjdump(), "nvcc and cuobjdump required for SASS audit")
    def test_sm75_sass_audit_zero_spills_and_zero_stack(self) -> None:
        import subprocess

        ext = load_extension()
        import carbons_kernels.int8_tc.turing_int8_tc as mod

        so_candidates = sorted((Path(mod.__file__).resolve().parent / "build-ext").glob("*.so"))
        self.assertEqual(len(so_candidates), 1, f"Expected compiled .so for {ext}")
        so_path = so_candidates[0]
        audit = audit_so_file(so_path)
        sass_raw = subprocess.run(
            [find_cuobjdump(), "-sass", str(so_path)],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        imma_8816_total = audit.imma_8816_s32 + sass_raw.count("IMMA.8816.S8.S8")
        self.assertGreater(imma_8816_total, 0, f"Expected IMMA.8816.S8.S8 > 0:\n{audit.format_report()}")
        self.assertGreater(audit.hmma_1688_f32, 0, audit.format_report())
        self.assertGreater(audit.ldsm, 0, audit.format_report())
        self.assertGreater(audit.ldg_128, 0, audit.format_report())
        self.assertGreater(audit.sts_128, 0, audit.format_report())
        self.assertEqual(audit.stl_spills, 0, f"Unexpected STL spills:\n{audit.format_report()}")
        self.assertEqual(audit.ldl_spills, 0, f"Unexpected LDL spills:\n{audit.format_report()}")

        stack_frames = [int(s) for s in re.findall(r"STACK:(\d+)", audit.resource_usage)]
        self.assertTrue(len(stack_frames) > 0, "Expected cuobjdump resource usage lines")
        self.assertEqual(max(stack_frames), 0, f"Non-zero stack frame:\n{audit.format_report()}")


@unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU required for live SM 7.5 parity tests")
class TestInt8GpuParity(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)
        self.device = torch.device("cuda")

    def test_exhaustive_256_byte_swar_int8_to_fp16_unpack(self) -> None:
        for length in (256, 259, 13):
            vals = ((torch.arange(length, device=self.device, dtype=torch.int32) % 256) - 128).to(torch.int8)
            ref_fp16 = vals.to(torch.float16)
            got_fp16 = unpack_int8_to_fp16(vals)
            self.assertEqual(got_fp16.dtype, torch.float16)
            self.assertTrue(
                torch.equal(got_fp16.view(torch.int16), ref_fp16.view(torch.int16)),
                f"Bit mismatch in SWAR int8->fp16 unpack for length={length}",
            )

    def test_outlier_safety_8e4_zeros_and_subnormals(self) -> None:
        m, n, k = 64, 512, 1024
        x = torch.randn(m, k, device=self.device, dtype=torch.bfloat16)
        # Inject +-8e4 BF16 outliers (exceeds FP16 max 65504!), all-zero row, and tiny subnormal row
        x[0, 0] = torch.tensor(8.0e4, device=self.device, dtype=torch.bfloat16)
        x[1, 17] = torch.tensor(-8.0e4, device=self.device, dtype=torch.bfloat16)
        x[2] = torch.randn(k, device=self.device, dtype=torch.bfloat16) * 8.0e4
        x[3].zero_()
        x[4] = torch.full((k,), 1.0e-30, device=self.device, dtype=torch.bfloat16)

        w_f = torch.randn(n, k, device=self.device, dtype=torch.float32) * (1.0 / (k**0.5))
        w_int8, w_scale = quantize_weight_int8_per_row(w_f)
        bias = torch.randn(n, device=self.device, dtype=torch.bfloat16) * 0.1

        x_q, s_x = quantize_to_int8_rowscale(x)
        self.assertEqual(int((~torch.isfinite(s_x)).sum().item()), 0)
        self.assertTrue(torch.all(x_q[3] == 0))
        self.assertEqual(float(s_x[3].item()), 0.0)

        for mode, min_cos in (
            ("w8a16_hmma", 0.99998),
            ("w8a8_imma", 0.9990),
            ("w8a8_imma_fused", 0.9990),
            ("w8a8_imma_cublas", 0.9990),
            ("auto", 0.9990),
        ):
            for b_arg in (None, bias):
                out = turing_int8_rowwise_linear(x, w_int8, w_scale, bias=b_arg, mode=mode, out_dtype="bf16")
                nf, cos, _ = _cosine_and_nonfinite_chunked(out, x, w_int8, w_scale, b_arg)
                self.assertEqual(nf, 0, f"Non-finite output in mode={mode}, bias={b_arg is not None}")
                self.assertGreaterEqual(
                    cos, min_cos, f"Low cosine {cos:.6f} < {min_cos} in mode={mode}"
                )

        # Also test M <= 16 inline BF16 micro-scaling under +-8e4 outliers
        x_small = x[:8].contiguous()
        out_small = turing_int8_rowwise_linear(
            x_small, w_int8, w_scale, bias=bias, mode="w8a16_hmma", out_dtype="fp32"
        )
        nf_s, cos_s, _ = _cosine_and_nonfinite_chunked(out_small, x_small, w_int8, w_scale, bias)
        self.assertEqual(nf_s, 0)
        self.assertGreaterEqual(cos_s, 0.99999)

    def test_dtypes_scale_shapes_leading_dims_and_bias(self) -> None:
        w_f = torch.randn(384, 512, device=self.device, dtype=torch.float32) * 0.05
        w_int8, w_scale_f32 = quantize_weight_int8_per_row(w_f)

        for x_dtype in (torch.bfloat16, torch.float16):
            x_3d = torch.randn(3, 19, 512, device=self.device, dtype=x_dtype)
            for ws_dtype in (torch.float32, torch.bfloat16, torch.float16):
                ws_1d = w_scale_f32.to(dtype=ws_dtype)
                ws_2d = ws_1d.unsqueeze(1)
                bias = torch.randn(384, device=self.device, dtype=ws_dtype) * 0.2
                for ws in (ws_1d, ws_2d):
                    for out_dt, expected_dt in (
                        ("bf16", torch.bfloat16),
                        ("fp16", torch.float16),
                        ("fp32", torch.float32),
                    ):
                        for mode, min_cos in (("w8a16_hmma", 0.99998), ("w8a8_imma", 0.9990)):
                            y = turing_int8_rowwise_linear(
                                x_3d, w_int8, ws, bias=bias, mode=mode, out_dtype=out_dt
                            )
                            self.assertEqual(y.shape, (3, 19, 384))
                            self.assertEqual(y.dtype, expected_dt)
                            nf, cos, _ = _cosine_and_nonfinite_chunked(y, x_3d, w_int8, ws, bias)
                            self.assertEqual(nf, 0)
                            self.assertGreaterEqual(cos, min_cos)

        # 1D input [K] -> [N]
        x_1d = torch.randn(512, device=self.device, dtype=torch.bfloat16)
        y_1d = turing_int8_rowwise_linear(x_1d, w_int8, w_scale_f32, mode="auto", out_dtype="bf16")
        self.assertEqual(y_1d.shape, (384,))

    def test_unaligned_prime_shapes(self) -> None:
        prime_shapes = [
            (1, 259, 131),
            (7, 513, 263),
            (19, 387, 509),
            (67, 257, 389),
            (131, 515, 261),
        ]
        for m, n, k in prime_shapes:
            x = torch.randn(m, k, device=self.device, dtype=torch.bfloat16)
            w_int8, w_scale = quantize_weight_int8_per_row(
                torch.randn(n, k, device=self.device, dtype=torch.float32) * (1.0 / (k**0.5))
            )
            bias = torch.randn(n, device=self.device, dtype=torch.float32) * 0.1
            for mode, min_cos in (
                ("w8a16_hmma", 0.99998),
                ("w8a8_imma_fused", 0.9990),
                ("w8a8_imma_cublas", 0.9990),
                ("auto", 0.9990),
            ):
                for b_arg in (None, bias):
                    out = turing_int8_rowwise_linear(
                        x, w_int8, w_scale, bias=b_arg, mode=mode, out_dtype="bf16"
                    )
                    self.assertEqual(out.shape, (m, n))
                    nf, cos, _ = _cosine_and_nonfinite_chunked(out, x, w_int8, w_scale, b_arg)
                    self.assertEqual(nf, 0, f"Non-finite on shape={(m, n, k)} mode={mode}")
                    self.assertGreaterEqual(
                        cos, min_cos, f"Cosine {cos:.6f} < {min_cos} on {(m, n, k)} mode={mode}"
                    )

    def test_prequant_shared_x_qkv_and_module(self) -> None:
        m, k, n = 256, 1024, 1024
        x = torch.randn(2, 128, k, device=self.device, dtype=torch.bfloat16)
        x_int8, s_x = quantize_bf16_to_int8_rowscale(x)
        self.assertEqual(x_int8.shape, (2, 128, k))
        self.assertEqual(s_x.shape, (2, 128))

        for proj_idx in range(3):
            lin = nn.Linear(k, n, bias=(proj_idx != 1), device=self.device, dtype=torch.bfloat16)
            q_mod = TuringInt8RowwiseLinear.from_linear(lin, mode="w8a8_imma")
            y_direct = q_mod(x)
            y_shared = q_mod.forward_prequant_x(x_int8, s_x)
            self.assertTrue(torch.equal(y_direct, y_shared))
            nf, cos, _ = _cosine_and_nonfinite_chunked(
                y_shared, x, q_mod.w_int8, q_mod.w_scale, q_mod.bias
            )
            self.assertEqual(nf, 0)
            self.assertGreaterEqual(cos, 0.9990)

    def test_gt_65536_wide_and_long_dit_shapes(self) -> None:
        # 1. Wide N > 65,536: (1, 80640, 1024)
        m, n, k = 1, 80640, 1024
        x = torch.randn(m, k, device=self.device, dtype=torch.bfloat16)
        w_int8 = torch.randint(-127, 128, (n, k), device=self.device, dtype=torch.int8)
        w_scale = (torch.rand(n, device=self.device, dtype=torch.float32) * 0.02 + 0.005)
        bias = torch.randn(n, device=self.device, dtype=torch.bfloat16) * 0.05

        for mode, min_cos in (
            ("w8a16_hmma", 0.99998),
            ("w8a8_imma_fused", 0.9990),
            ("w8a8_imma_cublas", 0.9990),
            ("auto", 0.9990),
        ):
            y = turing_int8_rowwise_linear(x, w_int8, w_scale, bias=bias, mode=mode, out_dtype="bf16")
            self.assertEqual(y.shape, (m, n))
            nf, cos, _ = _cosine_and_nonfinite_chunked(y, x, w_int8, w_scale, bias)
            self.assertEqual(nf, 0, f"Non-finite on (1, 80640, 1024) mode={mode}")
            self.assertGreaterEqual(cos, min_cos, f"Low cos {cos:.6f} on (1, 80640, 1024) mode={mode}")
        del x, w_int8, w_scale, bias, y
        torch.cuda.empty_cache()

        # 2. Long M > 65,536: (80000, 1024, 1024)
        m, n, k = 80000, 1024, 1024
        x = torch.randn(m, k, device=self.device, dtype=torch.bfloat16)
        x[79999, 0] = torch.tensor(8.0e4, device=self.device, dtype=torch.bfloat16)
        w_int8 = torch.randint(-127, 128, (n, k), device=self.device, dtype=torch.int8)
        w_scale = (torch.rand(n, device=self.device, dtype=torch.bfloat16) * 0.02 + 0.005)
        bias = torch.randn(n, device=self.device, dtype=torch.bfloat16) * 0.05

        for mode, min_cos in (
            ("w8a16_hmma", 0.99998),
            ("w8a8_imma_fused", 0.9990),
            ("w8a8_imma_cublas", 0.9990),
            ("auto", 0.9990),
        ):
            y = turing_int8_rowwise_linear(x, w_int8, w_scale, bias=bias, mode=mode, out_dtype="bf16")
            self.assertEqual(y.shape, (m, n))
            nf, cos, _ = _cosine_and_nonfinite_chunked(y, x, w_int8, w_scale, bias)
            self.assertEqual(nf, 0, f"Non-finite on (80000, 1024, 1024) mode={mode}")
            self.assertGreaterEqual(cos, min_cos, f"Low cos {cos:.6f} on (80000, 1024, 1024) mode={mode}")
        del x, w_int8, w_scale, bias, y
        torch.cuda.empty_cache()

        # 3. Video DiT full token length: (62076, 5376, 5376)
        m, n, k = 62076, 5376, 5376
        x = torch.randn(m, k, device=self.device, dtype=torch.bfloat16)
        w_int8 = torch.randint(-127, 128, (n, k), device=self.device, dtype=torch.int8)
        w_scale = (torch.rand(n, device=self.device, dtype=torch.float32) * 0.01 + 0.002)
        bias = torch.randn(n, device=self.device, dtype=torch.bfloat16) * 0.05

        for mode, min_cos in (("w8a16_hmma", 0.99998), ("w8a8_imma", 0.9990)):
            y = turing_int8_rowwise_linear(x, w_int8, w_scale, bias=bias, mode=mode, out_dtype="bf16")
            self.assertEqual(y.shape, (m, n))
            nf, cos, _ = _cosine_and_nonfinite_chunked(y, x, w_int8, w_scale, bias, chunk_m=4096)
            self.assertEqual(nf, 0, f"Non-finite on (62076, 5376, 5376) mode={mode}")
            self.assertGreaterEqual(cos, min_cos, f"Low cos {cos:.6f} on (62076, 5376, 5376) mode={mode}")
        del x, w_int8, w_scale, bias, y
        torch.cuda.empty_cache()

        # 4. Extreme K > 65,536 (verifies zero int32 accumulator overflow via Split-K)
        m, n, k = 16, 128, 66048
        x = torch.full((m, k), 1.0, device=self.device, dtype=torch.bfloat16)
        w_int8 = torch.full((n, k), -127, device=self.device, dtype=torch.int8)
        w_scale = torch.full((n,), 1.0 / 127.0, device=self.device, dtype=torch.float32)
        for mode, min_cos in (("w8a16_hmma", 0.99999), ("w8a8_imma", 0.9999)):
            y = turing_int8_rowwise_linear(x, w_int8, w_scale, mode=mode, out_dtype="fp32")
            nf, cos, _ = _cosine_and_nonfinite_chunked(y, x, w_int8, w_scale, None)
            self.assertEqual(nf, 0)
            self.assertGreaterEqual(cos, min_cos)
            self.assertTrue(torch.allclose(y, torch.full_like(y, -float(k)), rtol=1e-4, atol=2.0))


if __name__ == "__main__":
    unittest.main()
