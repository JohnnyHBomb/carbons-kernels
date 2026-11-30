"""Stage A (CPU/SASS) and Stage B (SM 7.5 GPU parity & speedup) tests for SpargeAttn (64x64 block-sparse SageAttention-2)."""

from __future__ import annotations

import math
from pathlib import Path
import time
import unittest

import torch

from carbons_kernels.common.sass_audit import audit_so_file
from carbons_kernels.sage_sm75 import (
    build_sparge_block_mask,
    load_extension,
    pack_sparge_block_mask,
    turing_sage_attention,
)


def _unpack_block_mask(packed: torch.Tensor, n_kb: int) -> torch.Tensor:
    shifts = torch.arange(32, device=packed.device, dtype=torch.int64)
    bits = ((packed.to(torch.int64).unsqueeze(-1) >> shifts) & 1).to(torch.bool)
    return bits.reshape(*packed.shape[:-1], packed.shape[-1] * 32)[..., :n_kb]


class TestSpargeAttnStageA(unittest.TestCase):
    def test_pack_sparge_block_mask_roundtrip_cpu(self):
        torch.manual_seed(0)
        for n_kb in (1, 15, 31, 32, 33, 63, 64, 65, 129):
            raw = torch.rand(2, 4, 7, n_kb) > 0.6
            if n_kb >= 32:
                raw[..., 31] = True
            if n_kb >= 64:
                raw[..., 63] = True
            packed = pack_sparge_block_mask(raw)
            self.assertEqual(packed.dtype, torch.int32)
            self.assertEqual(packed.shape, (2, 4, 7, (n_kb + 31) // 32))
            unpacked = _unpack_block_mask(packed, n_kb)
            self.assertTrue(torch.equal(unpacked, raw), f"Mismatch for n_kb={n_kb}")

    def test_build_sparge_block_mask_protected_ranges_cpu(self):
        torch.manual_seed(1)
        b, h_q, h_kv, s_q, s_kv, d = 1, 8, 4, 512, 640, 128
        q = torch.randn(b, h_q, s_q, d, dtype=torch.bfloat16)
        k = torch.randn(b, h_kv, s_kv, d, dtype=torch.bfloat16)
        n_qb = (s_q + 63) // 64
        n_kb = (s_kv + 63) // 64
        dense_k = torch.zeros(n_kb, dtype=torch.bool)
        dense_k[:2] = True
        dense_k[-1] = True
        dense_q = torch.zeros(n_qb, dtype=torch.bool)
        dense_q[0] = True

        packed = build_sparge_block_mask(
            q,
            k,
            keep_ratio=0.20,
            local_window_blocks=1,
            always_dense_k_blocks=dense_k,
            always_dense_q_blocks=dense_q,
            q_chunk_blocks=3,
        )
        unpacked = _unpack_block_mask(packed, n_kb)
        self.assertTrue(bool(unpacked[..., :2].all()))
        self.assertTrue(bool(unpacked[..., -1].all()))
        self.assertTrue(bool(unpacked[:, :, 0, :].all()))
        for qb in range(n_qb):
            for kb in range(max(0, qb - 1), min(n_kb, qb + 2)):
                self.assertTrue(bool(unpacked[:, :, qb, kb].all()))

    def test_sass_zero_spills(self):
        ext = load_extension()
        report = audit_so_file(Path(ext.__file__))
        self.assertEqual(report.stl_spills, 0, f"STL spills detected:\n{report}")
        self.assertEqual(report.ldl_spills, 0, f"LDL spills detected:\n{report}")
        self.assertNotIn("STACK:", report.resource_usage.replace("STACK:0", ""), f"Non-zero stack:\n{report.resource_usage}")


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for Stage B parity tests")
class TestSpargeAttnStageB(unittest.TestCase):
    def test_sparge_full_mask_parity_vs_dense(self):
        torch.manual_seed(42)
        for d in (64, 128):
            for s_q, s_kv, causal in ((512, 512, False), (530, 717, False), (512, 512, True)):
                q = torch.randn(1, 8, s_q, d, device="cuda", dtype=torch.bfloat16)
                k = torch.randn(1, 4, s_kv, d, device="cuda", dtype=torch.bfloat16)
                v = torch.randn(1, 4, s_kv, d, device="cuda", dtype=torch.bfloat16)
                n_qb = (s_q + 63) // 64
                n_kb = (s_kv + 63) // 64
                full_mask = pack_sparge_block_mask(torch.ones(1, 8, n_qb, n_kb, device="cuda", dtype=torch.bool))
                ref = turing_sage_attention(q, k, v, is_causal=causal, pv_quant="int8", smooth_v=True)
                got = turing_sage_attention(
                    q, k, v, is_causal=causal, pv_quant="int8", smooth_v=True, block_mask=full_mask
                )
                self.assertTrue(bool(torch.isfinite(got).all()))
                cos = torch.nn.functional.cosine_similarity(got.float().flatten(), ref.float().flatten(), dim=0).item()
                self.assertGreaterEqual(cos, 0.99999, f"d={d} s=({s_q},{s_kv}) causal={causal}: cos={cos}")

    def test_sparge_random_mask_parity_vs_fp32(self):
        torch.manual_seed(7)
        for d in (64, 128):
            s_q, s_kv = 390, 520
            b, h_q, h_kv = 1, 8, 4
            q = torch.randn(b, h_q, s_q, d, device="cuda", dtype=torch.bfloat16)
            k = torch.randn(b, h_kv, s_kv, d, device="cuda", dtype=torch.bfloat16)
            v = torch.randn(b, h_kv, s_kv, d, device="cuda", dtype=torch.bfloat16)
            n_qb = (s_q + 63) // 64
            n_kb = (s_kv + 63) // 64

            bool_mask = torch.rand(b, h_q, n_qb, n_kb, device="cuda") > 0.55
            bool_mask[:, :, :, 0] = True
            bool_mask[0, 0, n_qb - 1, :] = False
            packed = pack_sparge_block_mask(bool_mask)

            got = turing_sage_attention(q, k, v, is_causal=False, pv_quant="int8", smooth_v=True, block_mask=packed)
            self.assertTrue(bool(torch.isfinite(got).all()))
            self.assertTrue(bool((got[0, 0, (n_qb - 1) * 64 :, :] == 0).all()))

            k_exp = k.repeat_interleave(h_q // h_kv, dim=1).float()
            v_exp = v.repeat_interleave(h_q // h_kv, dim=1).float()
            scores = torch.matmul(q.float(), k_exp.transpose(-1, -2)) / math.sqrt(d)
            tok_mask = bool_mask.repeat_interleave(64, dim=2).repeat_interleave(64, dim=3)[:, :, :s_q, :s_kv]
            scores = scores.masked_fill(~tok_mask, float("-inf"))
            probs = torch.nan_to_num(torch.softmax(scores, dim=-1), nan=0.0)
            ref = torch.matmul(probs, v_exp)

            cos = torch.nn.functional.cosine_similarity(got.float().flatten(), ref.flatten(), dim=0).item()
            self.assertGreaterEqual(cos, 0.996, f"d={d}: cos={cos}")

    def test_sparge_speedup_d128(self):
        torch.manual_seed(11)
        q = torch.randn(1, 28, 4096, 128, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(1, 28, 4096, 128, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(1, 28, 4096, 128, device="cuda", dtype=torch.bfloat16)
        mask = build_sparge_block_mask(q, k, keep_ratio=0.25, local_window_blocks=2)
        for _ in range(3):
            turing_sage_attention(q, k, v, pv_quant="int8", smooth_v=True)
            turing_sage_attention(q, k, v, pv_quant="int8", smooth_v=True, block_mask=mask)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(10):
            turing_sage_attention(q, k, v, pv_quant="int8", smooth_v=True)
        torch.cuda.synchronize()
        dt_dense = (time.perf_counter() - t0) / 10.0

        t0 = time.perf_counter()
        for _ in range(10):
            turing_sage_attention(q, k, v, pv_quant="int8", smooth_v=True, block_mask=mask)
        torch.cuda.synchronize()
        dt_sparse = (time.perf_counter() - t0) / 10.0
        speedup = dt_dense / dt_sparse
        print(f"SpargeAttn D=128 S=4096 H=28 keep=0.25: dense={dt_dense*1e3:.2f}ms sparse={dt_sparse*1e3:.2f}ms ({speedup:.2f}x)")
        self.assertGreater(speedup, 1.8)


if __name__ == "__main__":
    unittest.main()
