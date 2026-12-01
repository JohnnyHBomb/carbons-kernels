"""Regression tests for zero-reference parity reporting and bf16_tc extreme-scale numerical contract."""

from __future__ import annotations

import math
from pathlib import Path
import unittest

import torch

from carbons_kernels.bf16_tc import load_extension as load_bf16_ext
from carbons_kernels.common.bench_harness import compute_parity
from carbons_kernels.common.sass_audit import audit_so_file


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

    def test_sequential_rescale_avoids_scale_product_underflow_arithmetic(self):
        # A = B = 2^-62 -> sa = sb = 2^-76; naive (sa * sb) underflows FP32 to 0.0,
        # whereas sequential (raw * sa) * sb preserves exact 2^-124!
        raw = torch.tensor(float(2.0**28), dtype=torch.float32)
        sa = torch.tensor(float(2.0**-76), dtype=torch.float32)
        sb = torch.tensor(float(2.0**-76), dtype=torch.float32)
        naive = (raw * (sa * sb)).item()
        seq = ((raw * sa) * sb).item()
        self.assertEqual(naive, 0.0)
        self.assertAlmostEqual(seq, 2.0**-124, delta=0.0)

    def test_bf16_tc_sass_zero_spills(self):
        ext = load_bf16_ext()
        report = audit_so_file(Path(ext.__file__))
        self.assertEqual(report.stl_spills, 0, f"STL spills:\n{report}")
        self.assertEqual(report.ldl_spills, 0, f"LDL spills:\n{report}")
        self.assertNotIn("STACK:", report.resource_usage.replace("STACK:0", ""), f"Non-zero stack:\n{report.resource_usage}")


if __name__ == "__main__":
    unittest.main()
