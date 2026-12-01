"""Regression tests for zero-reference parity reporting and bf16_tc extreme-scale numerical contract."""

from __future__ import annotations

import math
from pathlib import Path
import struct
import unittest

import torch

from carbons_kernels.bf16_tc import load_extension as load_bf16_ext, turing_bf16_gemm
from carbons_kernels.common.bench_harness import compute_parity
from carbons_kernels.common.sass_audit import audit_so_file


def _f32_pow2_exp(scale: float) -> int:
    bits = struct.unpack("<I", struct.pack("<f", scale))[0]
    return ((bits >> 23) & 0xFF) - 127


def _rescale_pow2_pair_ref(raw: float, sa: float, sb: float) -> float:
    if sa == 0.0 or sb == 0.0:
        return 0.0
    ea = _f32_pow2_exp(sa)
    eb = _f32_pow2_exp(sb)
    return float(torch.tensor(math.ldexp(raw, ea + eb), dtype=torch.float32).item())


class TestParityAndBF16Contract(unittest.TestCase):
    def test_compute_parity_zero_reference_nonzero_actual(self):
        actual = torch.tensor([1.0], dtype=torch.float32)
        ref = torch.tensor([0.0], dtype=torch.float32)
        p = compute_parity(actual, ref)
        self.assertEqual(p.non_finite, 0)
        self.assertTrue(math.isinf(p.rel_frob), f"Expected inf rel_frob for [1] vs [0], got {p.rel_frob}")
        self.assertEqual(p.max_abs, 1.0)

    def test_compute_parity_exact_zero_match(self):
        z = torch.zeros(16, dtype=torch.float32)
        p = compute_parity(z, z)
        self.assertEqual(p.non_finite, 0)
        self.assertEqual(p.rel_frob, 0.0)
        self.assertEqual(p.max_abs, 0.0)

    def test_combined_exponent_rescale_handles_underflow_overflow_and_zero_sentinels(self):
        raw = float(2.0**28)

        # Case 1: tiny * tiny (A = B = 2^-62 -> sa = sb = 2^-76 -> exact 2^-124)
        sa_tiny = float(2.0**-76)
        naive_tiny = (torch.tensor(raw, dtype=torch.float32) * (torch.tensor(sa_tiny, dtype=torch.float32) * torch.tensor(sa_tiny, dtype=torch.float32))).item()
        self.assertEqual(naive_tiny, 0.0)
        self.assertEqual(_rescale_pow2_pair_ref(raw, sa_tiny, sa_tiny), 2.0**-124)

        # Case 2: large * small (A = 2^120, B = 2^-100 -> sa = 2^106, sb = 2^-114 -> exact 2^20)
        # Sequential (raw * sa) * sb overflows 2^28 * 2^106 = 2^134 -> inf in FP32!
        sa_big = float(2.0**106)
        sb_small = float(2.0**-114)
        seq_overflow = ((torch.tensor(raw, dtype=torch.float32) * torch.tensor(sa_big, dtype=torch.float32)) * torch.tensor(sb_small, dtype=torch.float32)).item()
        self.assertTrue(math.isinf(seq_overflow), f"Expected sequential FP32 overflow, got {seq_overflow}")
        self.assertEqual(_rescale_pow2_pair_ref(raw, sa_big, sb_small), float(2.0**20))

        # Case 3: reversed operand order (small * large -> exact 2^20)
        self.assertEqual(_rescale_pow2_pair_ref(raw, sb_small, sa_big), float(2.0**20))

        # Case 4: explicit zero-scale sentinels (0 * large and large * 0 -> 0.0)
        self.assertEqual(_rescale_pow2_pair_ref(raw, 0.0, sa_big), 0.0)
        self.assertEqual(_rescale_pow2_pair_ref(raw, sa_big, 0.0), 0.0)

    def test_bf16_pack_and_reconstruct_dynamic_range_boundaries(self):
        # 1) Normal-range contract (<= 2^28 dynamic range): bit-exact BF16 -> FP16 -> BF16 round-trip
        small_val = torch.tensor(2.0**-14 * (1.0 + 127.0 / 128.0), dtype=torch.bfloat16)  # all 7 mantissa bits set
        big_val = torch.tensor(2.0**14, dtype=torch.bfloat16)
        # Shift = 0 (max_abs = 2^14 -> shift = 14 - 14 = 0)
        blk = torch.stack([big_val, small_val])
        reconstructed = blk.to(torch.float16).to(torch.bfloat16)
        self.assertTrue(torch.equal(blk, reconstructed), f"Normal-range 2^28 block lost bits: {blk} vs {reconstructed}")

        # 2) Subnormal tail (~2^35 below max): nonzero retained, but mantissa bits truncate
        sub_val = torch.tensor(2.0**-21 * (1.0 + 127.0 / 128.0), dtype=torch.bfloat16)
        sub_fp16 = sub_val.to(torch.float16)
        self.assertGreater(sub_fp16.item(), 0.0)
        self.assertNotEqual(sub_fp16.to(torch.bfloat16).item(), sub_val.item())

        # 3) Beyond 2^38 ([2^66, 1] scaled by 2^-52 -> [2^14, 2^-52]): underflows to 0 in FP16
        tiny_shifted = torch.tensor(2.0**-52, dtype=torch.float32).to(torch.float16)
        self.assertEqual(tiny_shifted.item(), 0.0)

    def test_bf16_gemm_extreme_scales_sm75(self):
        if not (torch.cuda.is_available() and torch.cuda.get_device_capability(0) == (7, 5)):
            self.skipTest("Requires live SM 7.5 GPU")

        # Exercise actual compiled CUDA GEMM entry points across all affected rescaling paths
        cases = [
            ("tiny_x_tiny", 2.0**-62, 2.0**-62, 2.0**-124),
            ("large_x_small", 2.0**120, 2.0**-100, 2.0**20),
            ("small_x_large", 2.0**-100, 2.0**120, 2.0**20),
            ("zero_x_large", 0.0, 2.0**120, 0.0),
            ("large_x_zero", 2.0**120, 0.0, 0.0),
        ]
        M, N, K = 32, 32, 64
        for mode in ("rowcol_cublas", "vec32", "prescaled_vec32"):
            for name, a_val, b_val, expected in cases:
                a = torch.zeros((M, K), device="cuda", dtype=torch.bfloat16)
                b = torch.zeros((N, K), device="cuda", dtype=torch.bfloat16)
                a[0, 0] = a_val
                b[0, 0] = b_val
                out = turing_bf16_gemm(a, b, transpose_b=True, mode=mode, out_dtype="fp32")
                got = out[0, 0].item()
                self.assertTrue(math.isfinite(got), f"mode={mode} case={name} produced non-finite {got}")
                if expected == 0.0:
                    self.assertEqual(got, 0.0, f"mode={mode} case={name}: expected 0.0, got {got}")
                else:
                    rel = abs(got - expected) / abs(expected)
                    self.assertLessEqual(rel, 1e-5, f"mode={mode} case={name}: expected {expected}, got {got} (rel={rel})")

    def test_bf16_tc_sass_zero_spills(self):
        ext = load_bf16_ext()
        report = audit_so_file(Path(ext.__file__))
        self.assertEqual(report.stl_spills, 0, f"STL spills:\n{report}")
        self.assertEqual(report.ldl_spills, 0, f"LDL spills:\n{report}")
        self.assertNotIn("STACK:", report.resource_usage.replace("STACK:0", ""), f"Non-zero stack:\n{report.resource_usage}")


if __name__ == "__main__":
    unittest.main()
