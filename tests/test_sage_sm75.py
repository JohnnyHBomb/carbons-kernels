"""Stage A (CPU/SASS) and Stage B (SM 7.5 GPU parity) suite for carbons_kernels.sage_sm75."""

from __future__ import annotations

import math
import re
import subprocess
import unittest
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from carbons_kernels.common.sass_audit import audit_so_file, find_cuobjdump
from carbons_kernels.sage_sm75 import (
    SageKVCache,
    load_extension,
    sage_quantize_k,
    sage_quantize_q,
    sage_quantize_v,
    turing_sage_attention,
    turing_sage_attention_kvcache,
)


@dataclass(frozen=True)
class SageAccuracyMetrics:
    non_finite: int
    cosine: float
    l1: float
    rel_frob: float
    max_abs: float


def _fp32_sdpa_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    is_causal: bool = False,
    sm_scale: float | None = None,
    causal_q_offset: int = 0,
) -> torch.Tensor:
    qf = q.float()
    kf = k.float()
    vf = v.float()
    h_q = qf.shape[1]
    h_kv = kf.shape[1]
    if h_q != h_kv:
        ratio = h_q // h_kv
        kf = kf.repeat_interleave(ratio, dim=1)
        vf = vf.repeat_interleave(ratio, dim=1)
    s_q = qf.shape[2]
    s_kv = kf.shape[2]
    sc = float(sm_scale) if sm_scale is not None else (1.0 / math.sqrt(qf.shape[-1]))
    scores = torch.matmul(qf, kf.transpose(-2, -1)) * sc
    if is_causal:
        q_idx = torch.arange(s_q, device=q.device).unsqueeze(1) + causal_q_offset
        k_idx = torch.arange(s_kv, device=q.device).unsqueeze(0)
        mask = k_idx <= q_idx
        scores = scores.masked_fill(~mask, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    probs = torch.nan_to_num(probs, nan=0.0)
    return torch.matmul(probs, vf)


def _compute_sage_metrics(actual: torch.Tensor, ref: torch.Tensor) -> SageAccuracyMetrics:
    act_f = actual.float()
    ref_f = ref.float()
    non_finite = int((~torch.isfinite(act_f)).sum().item())
    if non_finite > 0:
        return SageAccuracyMetrics(
            non_finite=non_finite,
            cosine=float("nan"),
            l1=float("inf"),
            rel_frob=float("inf"),
            max_abs=float("inf"),
        )
    diff = act_f - ref_f
    l1 = float(diff.abs().mean().item())
    max_abs = float(diff.abs().max().item()) if diff.numel() > 0 else 0.0
    ref_norm = float(torch.linalg.vector_norm(ref_f).item())
    act_norm = float(torch.linalg.vector_norm(act_f).item())
    rel_frob = (float(torch.linalg.vector_norm(diff).item()) / ref_norm) if ref_norm > 0.0 else 0.0
    if ref_norm > 0.0 and act_norm > 0.0:
        cosine = float(torch.dot(act_f.flatten(), ref_f.flatten()).item() / (act_norm * ref_norm))
    else:
        cosine = 1.0 if rel_frob == 0.0 else 0.0
    return SageAccuracyMetrics(
        non_finite=0,
        cosine=cosine,
        l1=l1,
        rel_frob=rel_frob,
        max_abs=max_abs,
    )


class TestSageSM75SassAudit(unittest.TestCase):
    """Offline Stage A verification: compiles cleanly on CPU (CUDA_VISIBLE_DEVICES='') with 0 spills."""

    def test_cpu_kvcache_metadata_and_validation(self) -> None:
        cache = SageKVCache(2, 8, 2050, 128, device="cpu", smooth_k=True)
        self.assertEqual(cache.max_seq_pad64, 2112)
        self.assertEqual(cache.k_int8.shape, (2, 8, 2112, 128))
        self.assertEqual(cache.scale_k.shape, (2, 8, 2112))
        self.assertEqual(cache.v_fp16.shape, (2, 8, 2112, 128))
        self.assertEqual(cache.seq_len, 0)
        self.assertFalse(cache.has_mean_k)
        self.assertGreater(cache.nbytes, 0)

        custom_mk = torch.ones((2, 8, 128), dtype=torch.float32) * 3.0
        cache.set_mean_k(custom_mk)
        self.assertTrue(cache.has_mean_k)
        self.assertTrue(torch.equal(cache.mean_k, custom_mk))
        cache.reset()
        self.assertEqual(cache.seq_len, 0)
        self.assertFalse(cache.has_mean_k)

        with self.assertRaises(ValueError):
            SageKVCache(1, 8, 128, 96, device="cpu")

    def test_sm75_compile_and_sass_audit(self) -> None:
        ext = load_extension()
        so_path = Path(ext.__file__).resolve()
        self.assertTrue(so_path.is_file())

        audit = audit_so_file(so_path)
        sass_raw = subprocess.run(
            [find_cuobjdump(), "-sass", str(so_path)],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        imma_8816_s8 = sass_raw.count("IMMA.8816.S8.S8")
        imma_total = audit.imma_8816_s32 + imma_8816_s8

        print("\n" + audit.format_report() + f"IMMA.8816.S8.S8_count: {imma_8816_s8}\n")

        self.assertGreater(imma_total, 0, "Expected IMMA.8816.S8.S8 instructions in SM 7.5 SASS")
        self.assertGreater(audit.hmma_1688_f32, 0, "Expected HMMA.1688.F32 instructions in SM 7.5 SASS")
        self.assertGreater(audit.ldsm, 0, "Expected LDSM instructions in SM 7.5 SASS")
        self.assertGreater(audit.ldg_128, 0, "Expected LDG.E.128 vectorized global loads in SASS")
        self.assertGreater(audit.sts_128, 0, "Expected STS.128 vectorized shared stores in SASS")
        self.assertEqual(audit.stl_spills, 0, f"Expected 0 STL spill stores, got {audit.stl_spills}")
        self.assertEqual(audit.ldl_spills, 0, f"Expected 0 LDL spill loads, got {audit.ldl_spills}")

        for stack_str in re.findall(r"STACK:(\d+)", audit.resource_usage):
            self.assertEqual(int(stack_str), 0, f"Non-zero stack frame:\n{audit.resource_usage}")
        for local_str in re.findall(r"LOCAL:(\d+)", audit.resource_usage):
            self.assertEqual(int(local_str), 0, f"Non-zero local memory:\n{audit.resource_usage}")
        for smem_str in re.findall(r"SHARED:(\d+)", audit.resource_usage):
            self.assertLess(int(smem_str), 65536, f"Shared memory >= 64 KiB:\n{audit.resource_usage}")

        # Verify Full-IMMA P@V kernels emit IMMA.8816.S8.S8 for BOTH Q@K^T and P@V (and 0 HMMA)
        imma_pv_d128_blocks = [
            blk for blk in sass_raw.split("Function ") if "sm75_sage_attn_imma_pv_kernelILi128E" in blk
        ]
        imma_pv_d64_blocks = [
            blk for blk in sass_raw.split("Function ") if "sm75_sage_attn_imma_pv_kernelILi64E" in blk
        ]
        self.assertEqual(len(imma_pv_d128_blocks), 4)
        self.assertEqual(len(imma_pv_d64_blocks), 4)
        for blk in imma_pv_d128_blocks:
            self.assertEqual(blk.count("IMMA.8816.S8.S8"), 256)
            self.assertEqual(blk.count("HMMA.1688.F32"), 0)
        for blk in imma_pv_d64_blocks:
            self.assertEqual(blk.count("IMMA.8816.S8.S8"), 128)
            self.assertEqual(blk.count("HMMA.1688.F32"), 0)

        # Invalid pv_quant validation (CPU check before CUDA touch)
        q_cpu = torch.zeros((1, 2, 16, 64), dtype=torch.float16)
        with self.assertRaises(ValueError):
            turing_sage_attention(q_cpu, q_cpu, q_cpu, pv_quant="int4")  # type: ignore[arg-type]


@unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU required for Stage B live silicon parity tests")
class TestSageSM75NumericalParity(unittest.TestCase):
    """Stage B GPU qualification: accuracy, K-smoothing gain, 1e5 outliers, GQA, Split-KV & SageKVCache."""

    def setUp(self) -> None:
        torch.manual_seed(20261128)
        self.device = torch.device("cuda")

    def test_unit_normal_mha_and_gqa_causal_noncausal_bf16_fp16(self) -> None:
        configs = [
            (1, 24, 24, 2048, 2048, 128, False, torch.bfloat16),
            (1, 24, 24, 2048, 2048, 128, False, torch.float16),
            (2, 16, 16, 512, 512, 64, False, torch.bfloat16),
            (2, 16, 16, 512, 512, 64, True, torch.float16),
            (2, 32, 8, 512, 512, 64, True, torch.bfloat16),
            (1, 64, 8, 1024, 1024, 64, False, torch.bfloat16),
            (2, 32, 8, 512, 512, 128, False, torch.float16),
            (2, 32, 8, 512, 512, 128, True, torch.bfloat16),
            (1, 32, 8, 1024, 1024, 128, True, torch.float16),
            (1, 64, 8, 1024, 1024, 128, True, torch.bfloat16),
        ]
        print("\n=== Unit-Normal Parity Summary ===")
        for b, h_q, h_kv, s_q, s_kv, d, causal, dtype in configs:
            with self.subTest(B=b, H_q=h_q, H_kv=h_kv, S=s_q, D=d, causal=causal, dtype=str(dtype)):
                q = torch.randn(b, h_q, s_q, d, device=self.device, dtype=dtype)
                k = torch.randn(b, h_kv, s_kv, d, device=self.device, dtype=dtype)
                v = torch.randn(b, h_kv, s_kv, d, device=self.device, dtype=dtype)

                ref = _fp32_sdpa_ref(q, k, v, is_causal=causal)
                out = turing_sage_attention(q, k, v, is_causal=causal, smooth_k=True)
                self.assertEqual(out.dtype, dtype)
                m = _compute_sage_metrics(out, ref)
                print(
                    f"  B={b} H={h_q}/{h_kv} S={s_q} D={d:3d} {'caus' if causal else 'full'} "
                    f"{'bf16' if dtype == torch.bfloat16 else 'fp16'}: "
                    f"cos={m.cosine:.6f}  L1={m.l1:.6e}  rel_frob={m.rel_frob:.6e}"
                )
                self.assertEqual(m.non_finite, 0)
                self.assertGreater(m.cosine, 0.999, f"Expected cosine > 0.999, got {m.cosine}")
                self.assertLess(m.rel_frob, 0.025, f"Unexpectedly high rel_frob={m.rel_frob}")

    def test_biased_k_smooth_k_cuts_quantization_error(self) -> None:
        print("\n=== Biased-K Distribution: smooth_k=False vs smooth_k=True ===")
        for dtype in (torch.bfloat16, torch.float16):
            for d in (64, 128):
                for causal in (False, True):
                    with self.subTest(dtype=str(dtype), D=d, causal=causal):
                        b, h_q, h_kv, s = 1, 24, 8, 1024
                        q = torch.randn(b, h_q, s, d, device=self.device, dtype=torch.float32)
                        k_ac = torch.randn(b, h_kv, s, d, device=self.device, dtype=torch.float32)
                        k_bias = torch.randn(b, h_kv, 1, d, device=self.device, dtype=torch.float32) * 6.0
                        k_bias[..., :4] = 18.0
                        k_bias[..., 4:8] = -15.0
                        k = (k_ac + k_bias).to(dtype)
                        q = q.to(dtype)
                        v = torch.randn(b, h_kv, s, d, device=self.device, dtype=dtype)

                        ref = _fp32_sdpa_ref(q, k, v, is_causal=causal)
                        out_unsmooth = turing_sage_attention(q, k, v, is_causal=causal, smooth_k=False)
                        out_smooth = turing_sage_attention(q, k, v, is_causal=causal, smooth_k=True)

                        m_un = _compute_sage_metrics(out_unsmooth, ref)
                        m_sm = _compute_sage_metrics(out_smooth, ref)
                        print(
                            f"  D={d:3d} {'caus' if causal else 'full'} {'bf16' if dtype == torch.bfloat16 else 'fp16'} | "
                            f"unsmooth: cos={m_un.cosine:.6f} L1={m_un.l1:.5e} rel_frob={m_un.rel_frob:.5e} -> "
                            f"smooth_k: cos={m_sm.cosine:.6f} L1={m_sm.l1:.5e} rel_frob={m_sm.rel_frob:.5e}"
                        )
                        self.assertEqual(m_un.non_finite, 0)
                        self.assertEqual(m_sm.non_finite, 0)
                        self.assertGreater(m_sm.cosine, 0.9995)
                        self.assertLess(m_sm.l1, m_un.l1 * 0.45, "smooth_k=True must substantially cut L1 error")
                        self.assertLess(
                            m_sm.rel_frob, m_un.rel_frob * 0.45, "smooth_k=True must substantially cut rel_frob"
                        )
                        self.assertLess(1.0 - m_sm.cosine, (1.0 - m_un.cosine) * 0.25)

    def test_bf16_1e5_outliers_zero_nonfinite_where_naive_fp16_nans(self) -> None:
        print("\n=== Adversarial 1e5 BF16 Outliers ===")
        for d in (64, 128):
            for causal in (False, True):
                with self.subTest(D=d, causal=causal):
                    b, h_q, h_kv, s = 1, 32, 8, 512
                    q = (torch.randn(b, h_q, s, d, device=self.device, dtype=torch.float32) * 1.0e5).to(torch.bfloat16)
                    k = (torch.randn(b, h_kv, s, d, device=self.device, dtype=torch.float32) * 1.0e-5).to(torch.bfloat16)
                    v = torch.randn(b, h_kv, s, d, device=self.device, dtype=torch.bfloat16)
                    v[:, 0, 3, :] = 1.0e5
                    v[:, 1, :, 0] = -1.0e5

                    naive_fp16 = F.scaled_dot_product_attention(
                        q.half(),
                        k.half().repeat_interleave(h_q // h_kv, dim=1),
                        v.half().repeat_interleave(h_q // h_kv, dim=1),
                        is_causal=causal,
                    )
                    naive_non_finite = int((~torch.isfinite(naive_fp16)).sum().item())
                    self.assertGreater(naive_non_finite, 0, "Naive FP16 cast SDPA should overflow on 1e5 outliers")

                    ref = _fp32_sdpa_ref(q, k, v, is_causal=causal)
                    out_sage = turing_sage_attention(q, k, v, is_causal=causal, smooth_k=True)
                    m = _compute_sage_metrics(out_sage, ref)
                    print(
                        f"  D={d:3d} {'caus' if causal else 'full'} 1e5 V+QK-range: "
                        f"naive_fp16_nan={naive_non_finite}  sage_non_finite={m.non_finite}  "
                        f"cos={m.cosine:.6f}  L1={m.l1:.5e}  rel_frob={m.rel_frob:.6e}"
                    )
                    self.assertEqual(m.non_finite, 0)
                    self.assertGreater(m.cosine, 0.999)
                    self.assertLess(m.rel_frob, 0.025)

                    q_s = torch.randn(b, h_q, s, d, device=self.device, dtype=torch.bfloat16)
                    k_s = torch.randn(b, h_kv, s, d, device=self.device, dtype=torch.bfloat16)
                    q_s[:, 0, 7, :8] = 1.0e5
                    k_s[:, 0, 3, :8] = 5.0e4
                    ref_s = _fp32_sdpa_ref(q_s, k_s, v, is_causal=causal)
                    out_s = turing_sage_attention(q_s, k_s, v, is_causal=causal, smooth_k=True)
                    m_s = _compute_sage_metrics(out_s, ref_s)
                    print(
                        f"  D={d:3d} {'caus' if causal else 'full'} 1e9 logit spike: "
                        f"sage_non_finite={m_s.non_finite}  cos={m_s.cosine:.6f}  rel_frob={m_s.rel_frob:.6e}"
                    )
                    self.assertEqual(m_s.non_finite, 0)
                    self.assertGreater(m_s.cosine, 0.99)

    def test_unaligned_sequence_lengths_transposed_views_and_out_dtypes(self) -> None:
        unaligned_cases = [
            (2, 32, 8, 513, 513, 64, True, torch.bfloat16),
            (1, 24, 24, 777, 777, 128, False, torch.bfloat16),
            (1, 32, 8, 777, 777, 128, True, torch.float16),
            (2, 32, 8, 257, 519, 128, False, torch.bfloat16),
            (2, 32, 8, 300, 519, 64, True, torch.float16),
            (1, 16, 4, 17, 65, 64, False, torch.bfloat16),
            (1, 16, 4, 65, 19, 128, True, torch.bfloat16),
        ]
        for b, h_q, h_kv, s_q, s_kv, d, causal, dtype in unaligned_cases:
            with self.subTest(S_q=s_q, S_kv=s_kv, D=d, causal=causal, dtype=str(dtype)):
                q = torch.randn(b, h_q, s_q, d, device=self.device, dtype=dtype)
                k = torch.randn(b, h_kv, s_kv, d, device=self.device, dtype=dtype)
                v = torch.randn(b, h_kv, s_kv, d, device=self.device, dtype=dtype)
                ref = _fp32_sdpa_ref(q, k, v, is_causal=causal)
                out = turing_sage_attention(q, k, v, is_causal=causal, smooth_k=True)
                m = _compute_sage_metrics(out, ref)
                self.assertEqual(m.non_finite, 0)
                self.assertGreater(m.cosine, 0.999, f"Low cosine={m.cosine} on S=({s_q},{s_kv})")

        b, s, h_q, h_kv, d = 2, 643, 32, 8, 128
        q_bshd = torch.randn(b, s, h_q, d, device=self.device, dtype=torch.bfloat16)
        k_bshd = torch.randn(b, s, h_kv, d, device=self.device, dtype=torch.bfloat16)
        v_bshd = torch.randn(b, s, h_kv, d, device=self.device, dtype=torch.bfloat16)
        q_t = q_bshd.transpose(1, 2)
        k_t = k_bshd.transpose(1, 2)
        v_t = v_bshd.transpose(1, 2)
        self.assertFalse(q_t.is_contiguous())
        self.assertEqual(q_t.stride(-1), 1)

        ref_t = _fp32_sdpa_ref(q_t, k_t, v_t, is_causal=False)
        for req_dtype, exp_torch_dtype in (
            (None, torch.bfloat16),
            ("fp16", torch.float16),
            ("fp32", torch.float32),
            (torch.float32, torch.float32),
        ):
            out_t = turing_sage_attention(q_t, k_t, v_t, is_causal=False, out_dtype=req_dtype)
            self.assertEqual(out_t.dtype, exp_torch_dtype)
            mt = _compute_sage_metrics(out_t, ref_t)
            self.assertEqual(mt.non_finite, 0)
            self.assertGreater(mt.cosine, 0.999)

    def test_prepass_quantizers_padding_and_mean_k(self) -> None:
        b, h_q, h_kv, s_q, s_kv, d = 2, 16, 4, 131, 519, 128
        q = torch.randn(b, h_q, s_q, d, device=self.device, dtype=torch.bfloat16)
        k = torch.randn(b, h_kv, s_kv, d, device=self.device, dtype=torch.bfloat16) + 7.5

        q_i8, sq = sage_quantize_q(q)
        k_i8, sk, mean_k = sage_quantize_k(k, smooth_k=True)

        self.assertEqual(q_i8.shape, (b, h_q, 192, d))
        self.assertEqual(sq.shape, (b, h_q, 12))
        self.assertTrue(torch.all(q_i8[:, :, s_q:, :] == 0).item())

        self.assertEqual(k_i8.shape, (b, h_kv, 576, d))
        self.assertEqual(sk.shape, (b, h_kv, 9))
        self.assertTrue(torch.all(k_i8[:, :, s_kv:, :] == 0).item())

        ref_mean_k = k.float().mean(dim=2)
        mean_err = float((mean_k - ref_mean_k).abs().max().item())
        self.assertLess(mean_err, 1e-4)

    def test_sage_kvcache_prefill_and_incremental_decode_parity_and_scratch(self) -> None:
        print("\n=== SageKVCache + Split-KV Decode Parity & Scratch Check ===")
        configs = [
            # (M, H_q, H_kv, S_kv, D, dtype)
            (1, 32, 8, 2048, 64, torch.bfloat16),
            (1, 32, 8, 2048, 128, torch.bfloat16),
            (8, 32, 8, 2048, 128, torch.bfloat16),
            (32, 32, 8, 2048, 128, torch.bfloat16),
            (1, 32, 8, 4096, 128, torch.bfloat16),
            (8, 32, 8, 4096, 128, torch.float16),
            (32, 32, 8, 4096, 64, torch.bfloat16),
            (1, 32, 8, 8192, 64, torch.bfloat16),
            (1, 32, 8, 8192, 128, torch.bfloat16),
            (8, 32, 8, 8192, 128, torch.bfloat16),
        ]
        for m_batch, h_q, h_kv, s_kv, d, dtype in configs:
            with self.subTest(M=m_batch, S_kv=s_kv, D=d, dtype=str(dtype)):
                q = torch.randn(m_batch, h_q, 1, d, device=self.device, dtype=dtype)
                k_all = torch.randn(m_batch, h_kv, s_kv, d, device=self.device, dtype=dtype)
                v_all = torch.randn(m_batch, h_kv, s_kv, d, device=self.device, dtype=dtype)

                # Prefill S_kv - 4, then append 4 sequential decode steps
                s_init = s_kv - 4
                cache = SageKVCache.from_prefill(
                    k_all[:, :, :s_init, :],
                    v_all[:, :, :s_init, :],
                    max_seq_len=s_kv,
                    smooth_k=True,
                )
                for step in range(s_init, s_kv):
                    cache.append(k_all[:, :, step : step + 1, :], v_all[:, :, step : step + 1, :])
                self.assertEqual(cache.seq_len, s_kv)

                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                base_mem = torch.cuda.memory_allocated()
                out = turing_sage_attention_kvcache(
                    q,
                    cache,
                    k_new=k_all[:, :, s_kv - 1 : s_kv, :],
                    v_new=v_all[:, :, s_kv - 1 : s_kv, :],
                    pos=s_kv - 1,
                    is_causal=True,
                )
                torch.cuda.synchronize()
                scratch_mib = max(0.0, (torch.cuda.max_memory_allocated() - base_mem) / (1024.0 * 1024.0))

                ref = _fp32_sdpa_ref(q, k_all, v_all, is_causal=False)
                met = _compute_sage_metrics(out, ref)
                print(
                    f"  M={m_batch:2d} S_kv={s_kv:4d} D={d:3d} {'bf16' if dtype == torch.bfloat16 else 'fp16'}: "
                    f"cos={met.cosine:.6f}  rel_frob={met.rel_frob:.5e}  scratch={scratch_mib:.2f} MiB"
                )
                self.assertEqual(met.non_finite, 0)
                self.assertGreater(met.cosine, 0.999)
                self.assertLess(met.rel_frob, 0.025)
                if m_batch == 32:
                    self.assertLessEqual(scratch_mib, 5.0, f"Decode scratch {scratch_mib} MiB exceeded 5 MiB")
                del q, k_all, v_all, cache, out, ref
                torch.cuda.empty_cache()

    def test_split_kv_explicit_splits_and_chunked_causal_decode(self) -> None:
        for d in (64, 128):
            for s_kv in (19, 65, 519, 2051):
                q = torch.randn(2, 32, 1, d, device=self.device, dtype=torch.bfloat16)
                k = torch.randn(2, 8, s_kv, d, device=self.device, dtype=torch.bfloat16)
                v = torch.randn(2, 8, s_kv, d, device=self.device, dtype=torch.bfloat16)
                cache = SageKVCache.from_prefill(k, v, max_seq_len=s_kv, smooth_k=True)
                ref = _fp32_sdpa_ref(q, k, v, is_causal=False)

                out_s1 = turing_sage_attention_kvcache(q, cache, num_splits=1, out_dtype="fp32")
                for n_sp in (2, 4, 8, 16, 32):
                    out_sp = turing_sage_attention_kvcache(q, cache, num_splits=n_sp, out_dtype="fp32")
                    m_vs_ref = _compute_sage_metrics(out_sp, ref)
                    m_vs_s1 = _compute_sage_metrics(out_sp, out_s1)
                    self.assertEqual(m_vs_ref.non_finite, 0)
                    self.assertGreater(m_vs_ref.cosine, 0.999)
                    self.assertLess(
                        m_vs_s1.rel_frob, 1e-3, f"Split-KV={n_sp} diverged from Split-KV=1: {m_vs_s1.rel_frob}"
                    )

            # Multi-token speculative / chunked causal decode (S_q in {5, 16, 128})
            for s_q in (5, 16, 128):
                s_kv_c = 600
                q_c = torch.randn(2, 32, s_q, d, device=self.device, dtype=torch.bfloat16)
                k_c = torch.randn(2, 8, s_kv_c, d, device=self.device, dtype=torch.bfloat16)
                v_c = torch.randn(2, 8, s_kv_c, d, device=self.device, dtype=torch.bfloat16)
                cache_c = SageKVCache.from_prefill(
                    k_c[:, :, : s_kv_c - s_q, :],
                    v_c[:, :, : s_kv_c - s_q, :],
                    max_seq_len=s_kv_c,
                    smooth_k=True,
                )
                out_c = cache_c.attention(
                    q_c,
                    k_new=k_c[:, :, s_kv_c - s_q :, :],
                    v_new=v_c[:, :, s_kv_c - s_q :, :],
                    is_causal=True,
                )
                ref_c = _fp32_sdpa_ref(q_c, k_c, v_c, is_causal=True, causal_q_offset=s_kv_c - s_q)
                mc = _compute_sage_metrics(out_c, ref_c)
                self.assertEqual(mc.non_finite, 0)
                self.assertGreater(mc.cosine, 0.999)

    def test_sage_kvcache_smooth_k_frozen_mean_and_cold_start_invariance(self) -> None:
        b, h_q, h_kv, s_prefill, s_total, d = 1, 32, 8, 512, 640, 128
        q = torch.randn(b, h_q, 1, d, device=self.device, dtype=torch.bfloat16)
        k_bias = torch.randn(b, h_kv, 1, d, device=self.device, dtype=torch.float32) * 6.0
        k_bias[..., :4] = 18.0
        k_bias[..., 4:8] = -15.0
        k = (torch.randn(b, h_kv, s_total, d, device=self.device, dtype=torch.float32) + k_bias).to(torch.bfloat16)
        v = torch.randn(b, h_kv, s_total, d, device=self.device, dtype=torch.bfloat16)
        ref = _fp32_sdpa_reference_all = _fp32_sdpa_ref(q, k, v, is_causal=False)

        c_un = SageKVCache.from_prefill(k[:, :, :s_prefill, :], v[:, :, :s_prefill, :], max_seq_len=s_total, smooth_k=False)
        c_sm = SageKVCache.from_prefill(k[:, :, :s_prefill, :], v[:, :, :s_prefill, :], max_seq_len=s_total, smooth_k=True)
        for t in range(s_prefill, s_total):
            c_un.append(k[:, :, t : t + 1, :], v[:, :, t : t + 1, :])
            c_sm.append(k[:, :, t : t + 1, :], v[:, :, t : t + 1, :])

        m_un = _compute_sage_metrics(c_un.attention(q), ref)
        m_sm = _compute_sage_metrics(c_sm.attention(q), ref)
        self.assertEqual(m_sm.non_finite, 0)
        self.assertGreater(m_sm.cosine, 0.9995)
        self.assertLess(m_sm.rel_frob, m_un.rel_frob * 0.45)

        # Cold token-by-token start from seq_len=0 (S_new=1 on step 0)
        c_cold = SageKVCache(b, h_kv, 128, d, device=self.device, smooth_k=True)
        for t in range(128):
            c_cold.append(k[:, :, t : t + 1, :], v[:, :, t : t + 1, :])
        ref_cold = _fp32_sdpa_ref(q, k[:, :, :128, :], v[:, :, :128, :], is_causal=False)
        m_cold = _compute_sage_metrics(c_cold.attention(q), ref_cold)
        self.assertEqual(m_cold.non_finite, 0)
        self.assertGreater(m_cold.cosine, 0.999)

    def test_sage_kvcache_8e4_outliers_lazy_pow2_v_rescale(self) -> None:
        print("\n=== SageKVCache Mid-Decode +/-8e4 Outlier Spike (Lazy 2^E V Rescale) ===")
        for m_batch in (1, 8, 32):
            for d in (64, 128):
                s_kv = 2048
                q = torch.randn(m_batch, 32, 1, d, device=self.device, dtype=torch.bfloat16)
                k = torch.randn(m_batch, 8, s_kv, d, device=self.device, dtype=torch.bfloat16)
                v = torch.randn(m_batch, 8, s_kv, d, device=self.device, dtype=torch.bfloat16)

                # Normal O(1) prefill in [0 .. 2046]
                cache = SageKVCache.from_prefill(
                    k[:, :, : s_kv - 1, :],
                    v[:, :, : s_kv - 1, :],
                    max_seq_len=s_kv,
                    smooth_k=True,
                )
                shift_before = cache.shift_v.clone()

                # Inject +/-8e4 outlier spike on step 2047 (> 65504 FP16 ceiling!)
                q[:, 0, 0, :8] = 8.0e4
                k[:, 2, s_kv - 1, :8] = -8.0e4
                v[:, 0, s_kv - 1, :16] = 8.0e4
                v[:, 3, s_kv - 1, :16] = -8.0e4

                out = cache.attention(
                    q,
                    k_new=k[:, :, s_kv - 1 : s_kv, :],
                    v_new=v[:, :, s_kv - 1 : s_kv, :],
                    pos=s_kv - 1,
                )
                self.assertTrue(torch.all(cache.shift_v[:, 0] > shift_before[:, 0]).item())

                ref = _fp32_sdpa_ref(q, k, v, is_causal=False)
                met = _compute_sage_metrics(out, ref)
                self.assertEqual(met.non_finite, 0)
                self.assertGreater(met.cosine, 0.999)
                self.assertLess(met.rel_frob, 0.025)

    def test_prepass_quantize_v_transpose_padding_and_mean_v(self) -> None:
        b, h_kv, s_kv, d = 2, 6, 519, 128
        v_bias = torch.randn(b, h_kv, 1, d, device=self.device, dtype=torch.float32) * 9.0
        v = (torch.randn(b, h_kv, s_kv, d, device=self.device, dtype=torch.float32) + v_bias).to(torch.bfloat16)

        v_i8_t, sv_tile, sv_chan, mean_v = sage_quantize_v(v, smooth_v=True)
        self.assertEqual(v_i8_t.shape, (b, h_kv, 9, d, 64))
        self.assertEqual(sv_tile.shape, (b, h_kv, 9))
        self.assertEqual(sv_chan.shape, (b, h_kv, d))
        self.assertEqual(mean_v.shape, (b, h_kv, d))
        # Tail positions 519..575 in block 8 (local indices 7..63) must be zero-padded
        self.assertTrue(torch.all(v_i8_t[:, :, 8, :, 7:] == 0).item())

        ref_mean_v = v.float().mean(dim=2)
        self.assertLess(float((mean_v - ref_mean_v).abs().max().item()), 1e-4)

    def test_imma_pv_unit_normal_mha_gqa_causal_noncausal_d64_d128(self) -> None:
        configs = [
            (1, 24, 24, 2048, 2048, 128, False, torch.bfloat16),
            (1, 24, 24, 2048, 2048, 128, False, torch.float16),
            (2, 16, 16, 512, 512, 64, False, torch.bfloat16),
            (2, 16, 16, 512, 512, 64, True, torch.float16),
            (2, 32, 8, 512, 512, 64, True, torch.bfloat16),
            (1, 32, 8, 1024, 1024, 128, False, torch.bfloat16),
            (1, 32, 8, 1024, 1024, 128, True, torch.bfloat16),
            (1, 16, 4, 257, 519, 128, False, torch.bfloat16),
            (1, 16, 4, 300, 519, 64, True, torch.float16),
        ]
        print("\n=== Full-IMMA P@V (`pv_quant='int8'`) Unit-Normal Parity ===")
        for b, h_q, h_kv, s_q, s_kv, d, causal, dtype in configs:
            with self.subTest(B=b, H_q=h_q, H_kv=h_kv, S_q=s_q, S_kv=s_kv, D=d, causal=causal, dtype=str(dtype)):
                q = torch.randn(b, h_q, s_q, d, device=self.device, dtype=dtype)
                k = torch.randn(b, h_kv, s_kv, d, device=self.device, dtype=dtype)
                v = torch.randn(b, h_kv, s_kv, d, device=self.device, dtype=dtype)
                ref = _fp32_sdpa_ref(q, k, v, is_causal=causal)
                out = turing_sage_attention(
                    q, k, v, is_causal=causal, smooth_k=True, pv_quant="int8", smooth_v=True
                )
                self.assertEqual(out.dtype, dtype)
                m = _compute_sage_metrics(out, ref)
                self.assertEqual(m.non_finite, 0)
                self.assertGreater(m.cosine, 0.999, f"Expected cosine > 0.999, got {m.cosine}")
                self.assertLess(m.rel_frob, 0.035, f"Unexpectedly high rel_frob={m.rel_frob}")

        # Transposed non-contiguous [B, S, H, D].transpose(1, 2) + out_dtype checks
        q_t = torch.randn(1, 517, 16, 128, device=self.device, dtype=torch.bfloat16).transpose(1, 2)
        k_t = torch.randn(1, 517, 4, 128, device=self.device, dtype=torch.bfloat16).transpose(1, 2)
        v_t = torch.randn(1, 517, 4, 128, device=self.device, dtype=torch.bfloat16).transpose(1, 2)
        ref_t = _fp32_sdpa_ref(q_t, k_t, v_t, is_causal=False)
        for req_dt, exp_dt in ((None, torch.bfloat16), ("fp16", torch.float16), ("fp32", torch.float32)):
            out_t = turing_sage_attention(q_t, k_t, v_t, pv_quant="int8", smooth_v=True, out_dtype=req_dt)
            self.assertEqual(out_t.dtype, exp_dt)
            mt = _compute_sage_metrics(out_t, ref_t)
            self.assertEqual(mt.non_finite, 0)
            self.assertGreater(mt.cosine, 0.999)

    def test_imma_pv_biased_v_smooth_v_cuts_quantization_error(self) -> None:
        print("\n=== Biased-V DiT Distribution: smooth_v=False vs smooth_v=True (`pv_quant='int8'`) ===")
        for d in (64, 128):
            for causal in (False, True):
                with self.subTest(D=d, causal=causal):
                    b, h_q, h_kv, s = 1, 24, 8, 1024
                    q = torch.randn(b, h_q, s, d, device=self.device, dtype=torch.bfloat16)
                    k = torch.randn(b, h_kv, s, d, device=self.device, dtype=torch.bfloat16)
                    v_ac = torch.randn(b, h_kv, s, d, device=self.device, dtype=torch.float32)
                    v_bias = torch.randn(b, h_kv, 1, d, device=self.device, dtype=torch.float32) * 25.0
                    v_bias[..., :8] = 55.0
                    v_bias[..., 8:16] = -50.0
                    v = (v_ac + v_bias).to(torch.bfloat16)

                    ref = _fp32_sdpa_ref(q, k, v, is_causal=causal)
                    out_fp16 = turing_sage_attention(q, k, v, is_causal=causal, pv_quant="fp16")
                    out_un = turing_sage_attention(q, k, v, is_causal=causal, pv_quant="int8", smooth_v=False)
                    out_sm = turing_sage_attention(q, k, v, is_causal=causal, pv_quant="int8", smooth_v=True)

                    m_un = _compute_sage_metrics(out_un, ref)
                    m_sm = _compute_sage_metrics(out_sm, ref)
                    pv_un = _compute_sage_metrics(out_un, out_fp16)
                    pv_sm = _compute_sage_metrics(out_sm, out_fp16)
                    print(
                        f"  D={d:3d} {'caus' if causal else 'full'} | "
                        f"unsmooth: cos={m_un.cosine:.6f} pv_L1={pv_un.l1:.4e} pv_rf={pv_un.rel_frob:.4e} -> "
                        f"smooth_v: cos={m_sm.cosine:.6f} pv_L1={pv_sm.l1:.4e} pv_rf={pv_sm.rel_frob:.4e}"
                    )
                    self.assertEqual(m_un.non_finite, 0)
                    self.assertEqual(m_sm.non_finite, 0)
                    self.assertGreater(m_sm.cosine, 0.9998)
                    self.assertLess(pv_sm.l1, pv_un.l1 * 0.45, "smooth_v=True must substantially cut P@V L1 error")
                    self.assertLess(pv_sm.rel_frob, pv_un.rel_frob * 0.45, "smooth_v=True must substantially cut P@V rel_frob")

    def test_imma_pv_8e4_outliers_and_62076_video_dit_tails(self) -> None:
        print("\n=== Full-IMMA P@V +/-8e4 Outliers & S=62,076 Video DiT Non-Aligned Tail Check ===")
        for d in (64, 128):
            for causal in (False, True):
                s = 1029
                q = torch.randn(1, 32, s, d, device=self.device, dtype=torch.bfloat16)
                k = torch.randn(1, 8, s, d, device=self.device, dtype=torch.bfloat16)
                v = torch.randn(1, 8, s, d, device=self.device, dtype=torch.bfloat16)
                v[:, 0, s - 1, :16] = 8.0e4
                v[:, 1, 3, :] = -8.0e4
                v[:, 2, :, 0] = 8.0e4
                ref = _fp32_sdpa_ref(q, k, v, is_causal=causal)
                out = turing_sage_attention(q, k, v, is_causal=causal, pv_quant="int8", smooth_v=True)
                m = _compute_sage_metrics(out, ref)
                self.assertEqual(m.non_finite, 0)
                self.assertGreater(m.cosine, 0.999)
                self.assertLess(m.rel_frob, 0.025)

        # Production 62,076-token Video DiT shape (B=1, H=56, S=62076, D=128) + >65,536 sequence check
        with torch.no_grad():
            s_dit = 62076
            q62 = torch.randn(1, 56, s_dit, 128, device=self.device, dtype=torch.bfloat16)
            k62 = torch.randn(1, 56, s_dit, 128, device=self.device, dtype=torch.bfloat16)
            v62 = torch.randn(1, 56, s_dit, 128, device=self.device, dtype=torch.bfloat16)
            out62 = turing_sage_attention(q62, k62, v62, is_causal=False, pv_quant="int8", smooth_v=True)
            self.assertEqual(tuple(out62.shape), (1, 56, s_dit, 128))
            self.assertEqual(int((~torch.isfinite(out62)).sum().item()), 0)

            rows = torch.cat([
                torch.arange(0, 32, device=self.device),
                torch.arange(s_dit - 32, s_dit, device=self.device),
            ])
            qf = q62[:, :8, rows, :].float()
            kf = k62[:, :8, :, :].float()
            vf = v62[:, :8, :, :].float()
            scores = torch.matmul(qf, kf.transpose(-2, -1)) * (1.0 / math.sqrt(128.0))
            ref_slice = torch.matmul(torch.softmax(scores, dim=-1), vf)
            m62 = _compute_sage_metrics(out62[:, :8, rows, :], ref_slice)
            print(f"  [1,56,62076,128] pv=int8 head+tail slice: nf={m62.non_finite} cos={m62.cosine:.6f} rel_frob={m62.rel_frob:.5e}")
            self.assertEqual(m62.non_finite, 0)
            self.assertGreater(m62.cosine, 0.999)
            del q62, k62, v62, out62, qf, kf, vf, scores, ref_slice
            torch.cuda.empty_cache()

            # S > 65,536 non-aligned check (S=65,540)
            s_65k = 65540
            q65 = torch.randn(1, 4, s_65k, 128, device=self.device, dtype=torch.bfloat16)
            k65 = torch.randn(1, 4, s_65k, 128, device=self.device, dtype=torch.bfloat16)
            v65 = torch.randn(1, 4, s_65k, 128, device=self.device, dtype=torch.bfloat16)
            out65 = turing_sage_attention(q65, k65, v65, is_causal=True, pv_quant="int8", smooth_v=True)
            self.assertEqual(int((~torch.isfinite(out65)).sum().item()), 0)
            r65 = torch.arange(s_65k - 16, s_65k, device=self.device)
            sc65 = torch.matmul(q65[:, :, r65, :].float(), k65.float().transpose(-2, -1)) * (1.0 / math.sqrt(128.0))
            k_idx = torch.arange(s_65k, device=self.device).unsqueeze(0)
            sc65 = sc65.masked_fill(~(k_idx <= r65.unsqueeze(1)), float("-inf"))
            ref65 = torch.matmul(torch.softmax(sc65, dim=-1), v65.float())
            m65 = _compute_sage_metrics(out65[:, :, r65, :], ref65)
            self.assertGreater(m65.cosine, 0.999)
            del q65, k65, v65, out65, sc65, ref65
            torch.cuda.empty_cache()


if __name__ == "__main__":
    unittest.main()
