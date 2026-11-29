"""Stage A (CPU/SASS) and Stage B (SM 7.5 GPU) tests for carbons_kernels.bf16_tc."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from carbons_kernels.bf16_tc import (
    PrepackedBF16Weight,
    TuringBF16FrozenLinearFunction,
    TuringBF16FrozenLoRAFunction,
    TuringBF16LinearFunction,
    TuringBF16LoRAAdapterFunction,
    TuringBF16LoRALinear,
    concat_prepacked_bf16_weights,
    fused_residual_rmsnorm_pack_bf16,
    fused_rmsnorm_pack_bf16,
    fused_swiglu_pack_bf16,
    fused_transpose_bhsd_pack_bf16,
    load_extension,
    pack_bf16_rowscale,
    prepack_bf16_weight,
    turing_bf16_gate_up_swiglu_pack_prepacked_x,
    turing_bf16_gemm,
    turing_bf16_gemm_prepacked_b,
    turing_bf16_linear_prepacked_x,
    turing_bf16_lora_adapter,
    turing_bf16_qkv_prepacked_x,
)
from carbons_kernels.common.bench_harness import compute_parity
from carbons_kernels.common.sass_audit import audit_so_file


def _packed_bytes(packed: PrepackedBF16Weight) -> int:
    total = 0
    for t in (packed.w_nt_fp16, packed.s_w_nt, packed.w_nn_fp16, packed.s_w_nn):
        if t is not None:
            total += t.numel() * t.element_size()
    return total


class TestBF16TCCpuAndSass(unittest.TestCase):
    """Offline Stage A verification: public exports + sm_75 SASS zero-spill audit."""

    def test_public_exports(self) -> None:
        self.assertTrue(callable(turing_bf16_gemm))
        self.assertTrue(callable(prepack_bf16_weight))
        self.assertTrue(callable(turing_bf16_gemm_prepacked_b))
        self.assertTrue(callable(turing_bf16_lora_adapter))
        self.assertTrue(callable(pack_bf16_rowscale))
        self.assertTrue(callable(fused_rmsnorm_pack_bf16))
        self.assertTrue(callable(fused_residual_rmsnorm_pack_bf16))
        self.assertTrue(callable(fused_swiglu_pack_bf16))
        self.assertTrue(callable(fused_transpose_bhsd_pack_bf16))
        self.assertTrue(callable(turing_bf16_linear_prepacked_x))
        self.assertTrue(callable(concat_prepacked_bf16_weights))
        self.assertTrue(callable(turing_bf16_qkv_prepacked_x))
        self.assertTrue(callable(turing_bf16_gate_up_swiglu_pack_prepacked_x))
        self.assertTrue(issubclass(TuringBF16FrozenLinearFunction, torch.autograd.Function))
        self.assertTrue(issubclass(TuringBF16LinearFunction, torch.autograd.Function))
        self.assertTrue(issubclass(TuringBF16FrozenLoRAFunction, torch.autograd.Function))
        self.assertTrue(issubclass(TuringBF16LoRAAdapterFunction, torch.autograd.Function))
        self.assertTrue(issubclass(TuringBF16LoRALinear, nn.Module))

    def test_sm75_compile_and_sass_audit(self) -> None:
        ext = load_extension()
        so_path = Path(ext.__file__).resolve()
        self.assertTrue(so_path.is_file())
        audit = audit_so_file(so_path)
        print("\n" + audit.format_report())
        self.assertGreater(audit.hmma_1688_f32, 0, "Expected HMMA.1688.F32 instructions in SASS")
        self.assertGreater(audit.ldsm, 0, "Expected LDSM instructions in SASS")
        self.assertGreater(audit.ldg_128, 0, "Expected LDG.E.128 vectorized loads in SASS")
        self.assertGreater(audit.sts_128, 0, "Expected STS.128 vectorized shared stores in SASS")
        self.assertEqual(audit.stl_spills, 0, f"Expected 0 STL spill stores, got {audit.stl_spills}")
        self.assertEqual(audit.ldl_spills, 0, f"Expected 0 LDL spill loads, got {audit.ldl_spills}")
        for stack_str in re.findall(r"STACK:(\d+)", audit.resource_usage):
            self.assertEqual(int(stack_str), 0, f"Non-zero stack frame in resource usage:\n{audit.resource_usage}")


@unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU required for Stage B live SM 7.5 parity tests")
class TestBF16TCGpuQualification(unittest.TestCase):
    """Stage B GPU qualification: >65,536 DiT shapes, include_bwd=False 2x VRAM cut, and shared-scale LoRA."""

    def setUp(self) -> None:
        torch.manual_seed(20261128)
        self.device = torch.device("cuda")

    def test_wide_adaln_n80640_and_long_video_m80000_above_65536_cap(self) -> None:
        # 1. Wide adaLN projection: M=1, N=80640, K=1024
        x_wide = torch.randn(1, 1024, device=self.device, dtype=torch.bfloat16)
        w_wide = torch.randn(80640, 1024, device=self.device, dtype=torch.bfloat16) * (1.0 / 32.0)
        ref_wide = x_wide.float() @ w_wide.float().t()
        stock_wide = F.linear(x_wide, w_wide)
        stock_wide_rf = compute_parity(stock_wide, ref_wide).rel_frob

        for mode in ("rowcol_cublas", "prescaled_vec32", "vec32", "tile"):
            with self.subTest(case="wide_adaln", mode=mode):
                out = turing_bf16_gemm(x_wide, w_wide, transpose_b=True, mode=mode, out_dtype="bf16")
                self.assertEqual(out.shape, (1, 80640))
                pm = compute_parity(out, ref_wide)
                self.assertEqual(pm.non_finite, 0)
                self.assertLessEqual(pm.rel_frob, stock_wide_rf * 1.05 + 1e-5)

        for p_mode in ("rowcol_cublas", "prescaled_vec32"):
            with self.subTest(case="wide_adaln_prepacked", mode=p_mode):
                packed = prepack_bf16_weight(w_wide, mode=p_mode, include_bwd=False)
                out_p = turing_bf16_gemm_prepacked_b(x_wide, packed, forward_nt=True, out_dtype="bf16")
                pm_p = compute_parity(out_p, ref_wide)
                self.assertEqual(pm_p.non_finite, 0)
                self.assertLessEqual(pm_p.rel_frob, stock_wide_rf * 1.05 + 1e-5)

        del x_wide, w_wide, ref_wide, stock_wide
        torch.cuda.empty_cache()

        # 2. Long video token sequence: M=80000, N=1024, K=1024
        x_long = torch.randn(80000, 1024, device=self.device, dtype=torch.bfloat16)
        w_long = torch.randn(1024, 1024, device=self.device, dtype=torch.bfloat16) * (1.0 / 32.0)
        ref_long = x_long.float() @ w_long.float().t()
        stock_long = F.linear(x_long, w_long)
        stock_long_rf = compute_parity(stock_long, ref_long).rel_frob

        for mode in ("rowcol_cublas", "prescaled_vec32", "vec32", "tile"):
            with self.subTest(case="long_video_m80000", mode=mode):
                out = turing_bf16_gemm(x_long, w_long, transpose_b=True, mode=mode, out_dtype="bf16")
                self.assertEqual(out.shape, (80000, 1024))
                pm = compute_parity(out, ref_long)
                self.assertEqual(pm.non_finite, 0)
                self.assertLessEqual(pm.rel_frob, stock_long_rf * 1.05 + 1e-5)

        for p_mode in ("rowcol_cublas", "prescaled_vec32"):
            with self.subTest(case="long_video_m80000_prepacked", mode=p_mode):
                packed = prepack_bf16_weight(w_long, mode=p_mode, include_bwd=False)
                out_p = turing_bf16_gemm_prepacked_b(x_long, packed, forward_nt=True, out_dtype="bf16")
                pm_p = compute_parity(out_p, ref_long)
                self.assertEqual(pm_p.non_finite, 0)
                self.assertLessEqual(pm_p.rel_frob, stock_long_rf * 1.05 + 1e-5)

    def test_prepack_include_bwd_false_halves_vram_and_guards_backward(self) -> None:
        w = torch.randn(4096, 4096, device=self.device, dtype=torch.bfloat16)
        x = torch.randn(32, 4096, device=self.device, dtype=torch.bfloat16)

        for mode in ("rowcol_cublas", "prescaled_vec32"):
            with self.subTest(mode=mode):
                p_bwd = prepack_bf16_weight(w, mode=mode)  # default include_bwd=True
                p_inf = prepack_bf16_weight(w, mode=mode, include_bwd=False)

                self.assertTrue(p_bwd.include_bwd)
                self.assertFalse(p_inf.include_bwd)
                self.assertIsNone(p_inf.w_nn_fp16)
                self.assertIsNone(p_inf.s_w_nn)

                ratio = _packed_bytes(p_bwd) / _packed_bytes(p_inf)
                self.assertAlmostEqual(ratio, 2.0, places=2)

                y_bwd = turing_bf16_gemm_prepacked_b(x, p_bwd, forward_nt=True, out_dtype="bf16")
                y_inf = turing_bf16_gemm_prepacked_b(x, p_inf, forward_nt=True, out_dtype="bf16")
                self.assertTrue(torch.equal(y_bwd, y_inf))

                with self.assertRaisesRegex(ValueError, "include_bwd=True"):
                    turing_bf16_gemm_prepacked_b(x, p_inf, forward_nt=False)

                x_req = x.detach().clone().requires_grad_(True)
                with self.assertRaisesRegex(ValueError, "include_bwd=True"):
                    TuringBF16FrozenLinearFunction.apply(x_req, p_inf)

                with self.assertRaisesRegex(ValueError, "include_bwd=True"):
                    TuringBF16LoRALinear(p_inf, rank=16, alpha=32.0)

    def test_shared_scale_lora_fwd_bwd_parity_with_8e4_outliers(self) -> None:
        m_tok, k_in, n_out = 256, 1024, 1536
        w_base = (torch.randn(n_out, k_in, device=self.device, dtype=torch.float32) * (1.0 / 32.0)).to(torch.bfloat16)
        x0 = torch.randn(2, m_tok // 2, k_in, device=self.device, dtype=torch.bfloat16)
        x0[0, 5, :16] = 8.0e4
        x0[1, 13, :16] = -8.0e4
        dy_clean = (torch.randn(2, m_tok // 2, n_out, device=self.device, dtype=torch.float32) * 0.2).to(torch.bfloat16)
        dy_spike = dy_clean.clone()
        dy_spike[0, 9, :8] = 8.0e4
        bias0 = (torch.randn(n_out, device=self.device, dtype=torch.float32) * 0.1).to(torch.bfloat16)

        for p_mode in ("rowcol_cublas", "prescaled_vec32"):
            packed = prepack_bf16_weight(w_base, mode=p_mode, include_bwd=True)
            for rank in (4, 12, 32, 64):
                for lora_dt in (torch.bfloat16, torch.float16, torch.float32):
                    if p_mode == "prescaled_vec32" and (rank != 32 or lora_dt != torch.bfloat16):
                        continue
                    with self.subTest(mode=p_mode, rank=rank, lora_dtype=lora_dt):
                        # When parameter grad itself is stored in IEEE float16 (max 65,504), keep dY GradScaled
                        # so true dA/dB stay within float16 range while X still carries ±8e4 (>65,504) outliers.
                        dy_use = dy_clean * (float(rank) / 64.0) if lora_dt == torch.float16 else dy_spike
                        scaling = 64.0 / float(rank)
                        a0 = (torch.randn(rank, k_in, device=self.device, dtype=torch.float32) * (1.0 / 32.0)).to(
                            lora_dt
                        )
                        b0 = (torch.randn(n_out, rank, device=self.device, dtype=torch.float32) * 0.02).to(lora_dt)

                        x_ref = x0.float().detach().requires_grad_(True)
                        a_ref = a0.float().detach().requires_grad_(True)
                        b_ref = b0.float().detach().requires_grad_(True)
                        bias_ref = bias0.float().detach().requires_grad_(True)
                        y_ref = F.linear(x_ref, w_base.float(), bias_ref) + F.linear(F.linear(x_ref, a_ref), b_ref) * scaling
                        y_ref.backward(dy_use.float())

                        mod = TuringBF16LoRALinear(
                            packed,
                            rank=rank,
                            alpha=64.0,
                            lora_a=a0,
                            lora_b=b0,
                            bias=bias0,
                        )
                        x_act = x0.detach().clone().requires_grad_(True)
                        y_act = mod(x_act)
                        y_act.backward(dy_use)

                        for name, act, ref in (
                            ("out", y_act, y_ref),
                            ("dX", x_act.grad, x_ref.grad),
                            ("dLoRA_A", mod.lora_a.grad, a_ref.grad),
                            ("dLoRA_B", mod.lora_b.grad, b_ref.grad),
                            ("dBias", mod.bias.grad, bias_ref.grad),
                        ):
                            pm = compute_parity(act, ref)
                            self.assertEqual(pm.non_finite, 0, f"{name} produced non-finite elements")
                            self.assertLess(pm.rel_frob, 8e-3, f"{name} rel_frob={pm.rel_frob} too high")

    def test_lora_linear_wrapping_fp8_base_module(self) -> None:
        from carbons_kernels.fp8_tc import TuringFP8Linear

        lin = nn.Linear(512, 768, bias=False, device=self.device, dtype=torch.bfloat16)
        fp8_base = TuringFP8Linear.from_linear(lin, scale_granularity="per_channel", act_quant="none")
        lora_mod = TuringBF16LoRALinear(
            fp8_base,
            rank=16,
            alpha=32.0,
            lora_b=torch.randn(768, 16, device=self.device, dtype=torch.bfloat16) * 0.02,
        )
        x = torch.randn(2, 64, 512, device=self.device, dtype=torch.bfloat16)
        x[:, 3, :8] = 8.0e4
        x.requires_grad_(True)
        dy = torch.randn(2, 64, 768, device=self.device, dtype=torch.bfloat16) * 0.1
        y = lora_mod(x)
        y.backward(dy)
        for t in (y, x.grad, lora_mod.lora_a.grad, lora_mod.lora_b.grad):
            self.assertIsNotNone(t)
            self.assertEqual(int((~torch.isfinite(t.float())).sum().item()), 0)

    def test_fused_rmsnorm_and_residual_rmsnorm_pack_bit_exact_and_outliers(self) -> None:
        from carbons_kernels.bf16_sdpa import turing_bf16_rmsnorm

        shapes = [
            (2, 256, 3072),
            (1, 512, 4096),
            (2, 64, 12288),
            (3, 37, 1540),
            (1, 1, 80640),
            (80000, 1024),
        ]
        for shape in shapes:
            with self.subTest(shape=shape):
                cols = shape[-1]
                x = torch.randn(*shape, device=self.device, dtype=torch.bfloat16)
                delta = torch.randn(*shape, device=self.device, dtype=torch.bfloat16)
                w = torch.randn(cols, device=self.device, dtype=torch.bfloat16)
                # Inject ±8e4 outliers exceeding FP16 max 65,504
                x.reshape(-1, cols)[0, : min(8, cols)] = 8.0e4
                delta.reshape(-1, cols)[-1, : min(8, cols)] = -8.0e4
                w[: min(4, cols)] = 2.5e4

                h_unfused = turing_bf16_rmsnorm(x, w, 1e-6)
                ref_fp16, ref_sx = pack_bf16_rowscale(h_unfused)
                got_fp16, got_sx = fused_rmsnorm_pack_bf16(x, w, 1e-6)

                self.assertEqual(int((~torch.isfinite(got_fp16.float())).sum().item()), 0)
                self.assertEqual(int((~torch.isfinite(got_sx)).sum().item()), 0)
                self.assertTrue(torch.equal(got_fp16, ref_fp16))
                self.assertTrue(torch.equal(got_sx, ref_sx))

                res_unfused = x + delta
                h2_unfused = turing_bf16_rmsnorm(res_unfused, w, 1e-6)
                ref2_fp16, ref2_sx = pack_bf16_rowscale(h2_unfused)
                got_res, got2_fp16, got2_sx = fused_residual_rmsnorm_pack_bf16(x, delta, w, 1e-6)

                self.assertEqual(int((~torch.isfinite(got_res.float())).sum().item()), 0)
                self.assertEqual(int((~torch.isfinite(got2_fp16.float())).sum().item()), 0)
                self.assertTrue(torch.equal(got_res, res_unfused))
                self.assertTrue(torch.equal(got2_fp16, ref2_fp16))
                self.assertTrue(torch.equal(got2_sx, ref2_sx))

                del x, delta, w, h_unfused, ref_fp16, got_fp16, res_unfused, h2_unfused, ref2_fp16, got_res, got2_fp16
            torch.cuda.empty_cache()

        # All-zero row safety
        x_zero = torch.zeros(4, 1024, device=self.device, dtype=torch.bfloat16)
        w_one = torch.ones(1024, device=self.device, dtype=torch.bfloat16)
        zf, zs = fused_rmsnorm_pack_bf16(x_zero, w_one, 1e-6)
        self.assertEqual(int((~torch.isfinite(zf.float())).sum().item()), 0)
        self.assertTrue(torch.all(zs == 0.0))

    def test_fused_swiglu_and_transpose_bhsd_pack_bit_exact_and_outliers(self) -> None:
        from carbons_kernels.bf16_sdpa import turing_bf16_swiglu

        for shape in ((1, 256, 3072), (1, 256, 11008), (1, 128, 12288), (1, 64, 16384), (2, 33, 1027), (1, 80640), (80000, 1024)):
            with self.subTest(swiglu_shape=shape):
                cols = shape[-1]
                g = torch.randn(*shape, device=self.device, dtype=torch.bfloat16)
                u = torch.randn(*shape, device=self.device, dtype=torch.bfloat16)
                g.reshape(-1, cols)[0, : min(8, cols)] = 12.0
                u.reshape(-1, cols)[0, : min(8, cols)] = 8.0e4
                g.reshape(-1, cols)[-1, : min(8, cols)] = -8.0e4
                u.reshape(-1, cols)[-1, : min(8, cols)] = 8.0e4

                act_unfused = turing_bf16_swiglu(g, u)
                ref_fp16, ref_s = pack_bf16_rowscale(act_unfused)
                got_fp16, got_s = fused_swiglu_pack_bf16(g, u)

                self.assertEqual(int((~torch.isfinite(got_fp16.float())).sum().item()), 0)
                self.assertEqual(int((~torch.isfinite(got_s)).sum().item()), 0)
                self.assertTrue(torch.equal(got_fp16, ref_fp16))
                self.assertTrue(torch.equal(got_s, ref_s))
                del g, u, act_unfused, ref_fp16, got_fp16
            torch.cuda.empty_cache()

        for b, h, s, d in ((1, 32, 512, 128), (2, 24, 257, 128), (2, 16, 129, 64)):
            with self.subTest(bhsd=(b, h, s, d)):
                x_bhsd = torch.randn(b, h, s, d, device=self.device, dtype=torch.bfloat16)
                x_bhsd[0, 0, 3, :8] = 8.0e4
                flat_ref = x_bhsd.transpose(1, 2).contiguous().view(b, s, h * d)
                ref_fp16, ref_s = pack_bf16_rowscale(flat_ref)
                got_fp16, got_s = fused_transpose_bhsd_pack_bf16(x_bhsd)
                self.assertTrue(torch.equal(got_fp16, ref_fp16))
                self.assertTrue(torch.equal(got_s, ref_s))

    def test_prepacked_x_linear_qkv_gate_up_and_s4_block_parity(self) -> None:
        from carbons_kernels.bf16_sdpa import turing_bf16_rmsnorm, turing_bf16_rope, turing_bf16_swiglu
        from carbons_kernels.sage_sm75 import turing_sage_attention

        bsz, s_len, h_q, h_kv, d, mlp = 1, 256, 32, 8, 128, 11008
        hidden = h_q * d
        x = torch.randn(bsz, s_len, hidden, device=self.device, dtype=torch.bfloat16)
        x[:, 5, :16] = 8.0e4
        x[:, 19, :16] = -8.0e4
        w_n1 = torch.ones(hidden, device=self.device, dtype=torch.bfloat16)
        w_n2 = torch.ones(hidden, device=self.device, dtype=torch.bfloat16)
        angles = torch.randn(s_len, d, device=self.device, dtype=torch.float32)
        cos = torch.cos(angles).to(torch.bfloat16).contiguous()
        sin = torch.sin(angles).to(torch.bfloat16).contiguous()

        def _mk_w(n_out: int, k_in: int) -> PrepackedBF16Weight:
            w = (torch.randn(n_out, k_in, device=self.device, dtype=torch.float32) * (1.0 / (k_in**0.5))).to(
                torch.bfloat16
            )
            return prepack_bf16_weight(w, mode="rowcol_cublas", include_bwd=False)

        p_q = _mk_w(h_q * d, hidden)
        p_k = _mk_w(h_kv * d, hidden)
        p_v = _mk_w(h_kv * d, hidden)
        p_o = _mk_w(hidden, h_q * d)
        p_gate = _mk_w(mlp, hidden)
        p_up = _mk_w(mlp, hidden)
        p_down = _mk_w(hidden, mlp)

        # Unfused S4_woven_bf16 reference
        h1 = turing_bf16_rmsnorm(x, w_n1, 1e-6)
        q0 = turing_bf16_gemm_prepacked_b(h1.view(-1, hidden), p_q, True, "bf16").view(bsz, s_len, h_q, d).transpose(1, 2)
        k0 = turing_bf16_gemm_prepacked_b(h1.view(-1, hidden), p_k, True, "bf16").view(bsz, s_len, h_kv, d).transpose(1, 2)
        v0 = turing_bf16_gemm_prepacked_b(h1.view(-1, hidden), p_v, True, "bf16").view(bsz, s_len, h_kv, d).transpose(1, 2)
        attn0 = turing_sage_attention(turing_bf16_rope(q0, cos, sin), turing_bf16_rope(k0, cos, sin), v0, is_causal=True, smooth_k=True)
        attn_flat0 = attn0.transpose(1, 2).contiguous().view(bsz, s_len, hidden)
        res0 = x + turing_bf16_gemm_prepacked_b(attn_flat0.view(-1, hidden), p_o, True, "bf16").view(bsz, s_len, hidden)
        h2 = turing_bf16_rmsnorm(res0, w_n2, 1e-6)
        g0 = turing_bf16_gemm_prepacked_b(h2.view(-1, hidden), p_gate, True, "bf16").view(bsz, s_len, mlp)
        u0 = turing_bf16_gemm_prepacked_b(h2.view(-1, hidden), p_up, True, "bf16").view(bsz, s_len, mlp)
        act0 = turing_bf16_swiglu(g0, u0)
        out_s4 = res0 + turing_bf16_gemm_prepacked_b(act0.view(-1, mlp), p_down, True, "bf16").view(bsz, s_len, hidden)

        # Fused shared-x path (individual weights -> bit-for-bit identical to S4!)
        x1_fp16, s_x1 = fused_rmsnorm_pack_bf16(x, w_n1, 1e-6)
        q1 = turing_bf16_linear_prepacked_x(x1_fp16, s_x1, p_q).view(bsz, s_len, h_q, d).transpose(1, 2)
        k1 = turing_bf16_linear_prepacked_x(x1_fp16, s_x1, p_k).view(bsz, s_len, h_kv, d).transpose(1, 2)
        v1 = turing_bf16_linear_prepacked_x(x1_fp16, s_x1, p_v).view(bsz, s_len, h_kv, d).transpose(1, 2)
        attn1 = turing_sage_attention(turing_bf16_rope(q1, cos, sin), turing_bf16_rope(k1, cos, sin), v1, is_causal=True, smooth_k=True)
        attn_fp16, s_attn = fused_transpose_bhsd_pack_bf16(attn1)
        res1 = turing_bf16_linear_prepacked_x(attn_fp16, s_attn, p_o, residual=x)
        x2_fp16, s_x2 = fused_rmsnorm_pack_bf16(res1, w_n2, 1e-6)
        g1 = turing_bf16_linear_prepacked_x(x2_fp16, s_x2, p_gate)
        u1 = turing_bf16_linear_prepacked_x(x2_fp16, s_x2, p_up)
        mlp_fp16, s_mlp = fused_swiglu_pack_bf16(g1, u1)
        out_shared = turing_bf16_linear_prepacked_x(mlp_fp16, s_mlp, p_down, residual=res1)

        self.assertEqual(int((~torch.isfinite(out_shared.float())).sum().item()), 0)
        self.assertTrue(torch.equal(out_shared, out_s4))

        # Fused multi-projection QKV + Gate-Up-SwiGLU-Pack path
        p_qkv = concat_prepacked_bf16_weights([p_q, p_k, p_v])
        p_gu = concat_prepacked_bf16_weights([p_gate, p_up])
        qf, kf, vf = turing_bf16_qkv_prepacked_x(x1_fp16, s_x1, p_qkv, (h_q * d, h_kv * d, h_kv * d))
        attn2 = turing_sage_attention(
            turing_bf16_rope(qf.view(bsz, s_len, h_q, d).transpose(1, 2), cos, sin),
            turing_bf16_rope(kf.view(bsz, s_len, h_kv, d).transpose(1, 2), cos, sin),
            vf.view(bsz, s_len, h_kv, d).transpose(1, 2),
            is_causal=True,
            smooth_k=True,
        )
        attn2_fp16, s_attn2 = fused_transpose_bhsd_pack_bf16(attn2)
        o2 = turing_bf16_linear_prepacked_x(attn2_fp16, s_attn2, p_o)
        res2, x2b_fp16, s_x2b = fused_residual_rmsnorm_pack_bf16(x, o2, w_n2, 1e-6)
        mlp2_fp16, s_mlp2 = turing_bf16_gate_up_swiglu_pack_prepacked_x(x2b_fp16, s_x2b, p_gu)
        out_fused = turing_bf16_linear_prepacked_x(mlp2_fp16, s_mlp2, p_down, residual=res2)

        pm_fused = compute_parity(out_fused, out_s4)
        self.assertEqual(pm_fused.non_finite, 0)
        self.assertLess(pm_fused.rel_frob, 5e-4)


if __name__ == "__main__":
    unittest.main()
