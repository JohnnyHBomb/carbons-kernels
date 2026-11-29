"""SASS audit (CPU-safe) and SM 7.5 GPU numerical parity suite for carbons_kernels.bf16_sdpa."""

from __future__ import annotations

import math
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

from carbons_kernels.bf16_sdpa import (
    TuringBF16RMSNorm,
    cutlass_microscaled_bf16_sdpa,
    load_extension,
    turing_bf16_rmsnorm,
    turing_bf16_rope,
    turing_bf16_sdpa,
    turing_bf16_swiglu,
)
from carbons_kernels.common.bench_harness import compute_parity
from carbons_kernels.common.sass_audit import audit_so_file


def _fp32_sdpa_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    is_causal: bool = False,
    scale: float | None = None,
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
    sc = float(scale) if scale is not None else (1.0 / math.sqrt(qf.shape[-1]))
    scores = torch.matmul(qf, kf.transpose(-2, -1)) * sc
    if is_causal:
        mask = torch.ones((s_q, s_kv), device=q.device, dtype=torch.bool).tril(diagonal=0)
        scores = scores.masked_fill(~mask, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    probs = torch.nan_to_num(probs, nan=0.0)
    return torch.matmul(probs, vf)


def _eager_rope_ref(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    d = xf.shape[-1]
    half_d = d // 2
    x1 = xf[..., :half_d]
    x2 = xf[..., half_d:]
    cf = cos.float()
    sf = sin.float()
    if cf.shape[-1] == d:
        c1, c2 = cf[..., :half_d], cf[..., half_d:]
        s1, s2 = sf[..., :half_d], sf[..., half_d:]
    else:
        c1 = c2 = cf
        s1 = s2 = sf
    c1 = c1.view(1, 1, x.shape[2], half_d)
    c2 = c2.view(1, 1, x.shape[2], half_d)
    s1 = s1.view(1, 1, x.shape[2], half_d)
    s2 = s2.view(1, 1, x.shape[2], half_d)
    y1 = x1 * c1 - x2 * s1
    y2 = x2 * c2 + x1 * s2
    return torch.cat([y1, y2], dim=-1)


class TestBF16SDPASassAudit(unittest.TestCase):
    """Offline Stage A verification: compiles cleanly on CPU (CUDA_VISIBLE_DEVICES='') with 0 spills."""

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


@unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU required for numerical parity tests")
class TestBF16SDPANumericalParity(unittest.TestCase):
    """Stage B GPU qualification: adversarial numerical parity across SDPA & fused primitives."""

    def setUp(self) -> None:
        torch.manual_seed(20261128)
        self.device = torch.device("cuda")

    def test_sdpa_forward_mha_and_gqa_causal_noncausal(self) -> None:
        configs = [
            # (B, H_q, H_kv, S_q, S_kv, D, is_causal)
            (2, 16, 16, 512, 512, 64, False),
            (2, 16, 16, 512, 512, 64, True),
            (2, 32, 8, 512, 512, 64, True),
            (1, 64, 8, 512, 512, 64, True),
            (1, 64, 8, 1024, 1024, 64, False),
            (2, 32, 8, 512, 512, 128, False),
            (2, 32, 8, 512, 512, 128, True),
            (1, 64, 8, 1024, 1024, 128, True),
            (1, 32, 8, 2048, 2048, 128, True),
            # Unaligned sequence lengths & S_q != S_kv
            (2, 32, 8, 513, 513, 64, True),
            (1, 64, 8, 777, 777, 128, True),
            (2, 32, 8, 257, 519, 128, False),
            (2, 32, 8, 300, 519, 64, True),
        ]
        for b, h_q, h_kv, s_q, s_kv, d, causal in configs:
            with self.subTest(B=b, H_q=h_q, H_kv=h_kv, S_q=s_q, S_kv=s_kv, D=d, causal=causal):
                q = torch.randn(b, h_q, s_q, d, device=self.device, dtype=torch.bfloat16)
                k = torch.randn(b, h_kv, s_kv, d, device=self.device, dtype=torch.bfloat16)
                v = torch.randn(b, h_kv, s_kv, d, device=self.device, dtype=torch.bfloat16)

                ref = _fp32_sdpa_ref(q, k, v, is_causal=causal)
                out_flash = turing_bf16_sdpa(q, k, v, is_causal=causal, mode="flash")
                m_flash = compute_parity(out_flash, ref)
                self.assertEqual(m_flash.non_finite, 0)
                self.assertLess(m_flash.rel_frob, 6e-3, f"High rel_frob={m_flash.rel_frob}")
                self.assertLess(m_flash.max_abs, 3e-2, f"High max_abs={m_flash.max_abs}")

                if s_q == s_kv:
                    out_cutlass = cutlass_microscaled_bf16_sdpa(q, k, v, is_causal=causal)
                    m_cutlass = compute_parity(out_cutlass, ref)
                    self.assertEqual(m_cutlass.non_finite, 0)
                    self.assertLess(m_cutlass.rel_frob, 6e-3)

    def test_sdpa_transposed_noncontiguous_views(self) -> None:
        b, s, h_q, h_kv, d = 2, 640, 32, 8, 128
        q_bshd = torch.randn(b, s, h_q, d, device=self.device, dtype=torch.bfloat16)
        k_bshd = torch.randn(b, s, h_kv, d, device=self.device, dtype=torch.bfloat16)
        v_bshd = torch.randn(b, s, h_kv, d, device=self.device, dtype=torch.bfloat16)

        q = q_bshd.transpose(1, 2)
        k = k_bshd.transpose(1, 2)
        v = v_bshd.transpose(1, 2)
        self.assertFalse(q.is_contiguous())
        self.assertEqual(q.stride(-1), 1)

        out = turing_bf16_sdpa(q, k, v, is_causal=True, mode="flash")
        ref = _fp32_sdpa_ref(q, k, v, is_causal=True)
        metrics = compute_parity(out, ref)
        self.assertEqual(metrics.non_finite, 0)
        self.assertLess(metrics.rel_frob, 5e-3)

    def test_sdpa_extreme_outliers_1e5_to_1e6_where_naive_fp16_nans(self) -> None:
        for d in (64, 128):
            for mag in (1e5, 1e6):
                with self.subTest(D=d, outlier=mag):
                    b, h_q, h_kv, s = 1, 32, 8, 512
                    q = torch.randn(b, h_q, s, d, device=self.device, dtype=torch.bfloat16)
                    k = torch.randn(b, h_kv, s, d, device=self.device, dtype=torch.bfloat16)
                    v = torch.randn(b, h_kv, s, d, device=self.device, dtype=torch.bfloat16)

                    # Inject LLM-style massive activation spikes across specific tokens/channels
                    q[:, 0, 7, :8] = mag
                    k[:, 0, 3, :8] = mag * 0.5
                    v[:, 0, 3, :] = mag
                    v[:, 1, 19, 0] = -mag

                    # Verify naive FP16 cast overflows / produces non-finite values
                    q_fp16 = q.to(torch.float16)
                    v_fp16 = v.to(torch.float16)
                    naive_out = F.scaled_dot_product_attention(
                        q_fp16,
                        k.to(torch.float16).repeat_interleave(h_q // h_kv, dim=1),
                        v_fp16.repeat_interleave(h_q // h_kv, dim=1),
                        is_causal=True,
                    )
                    naive_non_finite = int((~torch.isfinite(naive_out)).sum().item())
                    self.assertGreater(naive_non_finite, 0, "Naive FP16 SDPA should overflow on 1e5-1e6 outliers")

                    # Custom SM 7.5 micro-scaled BF16 FlashAttention stays 100% finite and accurate
                    ref = _fp32_sdpa_ref(q, k, v, is_causal=True)
                    out_flash = turing_bf16_sdpa(q, k, v, is_causal=True, mode="flash")
                    m_flash = compute_parity(out_flash, ref)
                    self.assertEqual(m_flash.non_finite, 0)
                    self.assertLess(m_flash.rel_frob, 8e-3)

    def test_sdpa_intra_head_extreme_dynamic_range_1e10_and_subnormals(self) -> None:
        b, h_q, h_kv, s, d = 1, 16, 4, 256, 128
        q = torch.randn(b, h_q, s, d, device=self.device, dtype=torch.bfloat16) * 1e-6
        k = torch.randn(b, h_kv, s, d, device=self.device, dtype=torch.bfloat16) * 1e6
        v = torch.randn(b, h_kv, s, d, device=self.device, dtype=torch.bfloat16)
        # Token 0 of V has 1e10 while remaining tokens have O(1) values
        v[:, 0, 0, :] = 1e10

        ref = _fp32_sdpa_ref(q, k, v, is_causal=True)
        out_flash = turing_bf16_sdpa(q, k, v, is_causal=True, mode="flash")
        m_flash = compute_parity(out_flash, ref)
        self.assertEqual(m_flash.non_finite, 0)
        self.assertLess(m_flash.rel_frob, 8e-3)

    def test_sdpa_backward_gradients_parity(self) -> None:
        configs = [
            (2, 16, 16, 256, 64, False),
            (2, 32, 8, 512, 64, True),
            (1, 64, 8, 512, 64, True),
            (2, 32, 8, 256, 128, False),
            (1, 32, 8, 512, 128, True),
            (1, 64, 8, 513, 128, True),
        ]
        for b, h_q, h_kv, s, d, causal in configs:
            for mode in ("flash", "cutlass_microscaled"):
                if mode == "cutlass_microscaled" and (s % 8 != 0):
                    continue
                with self.subTest(B=b, H_q=h_q, H_kv=h_kv, S=s, D=d, causal=causal, mode=mode):
                    q0 = torch.randn(b, h_q, s, d, device=self.device, dtype=torch.bfloat16)
                    k0 = torch.randn(b, h_kv, s, d, device=self.device, dtype=torch.bfloat16)
                    v0 = torch.randn(b, h_kv, s, d, device=self.device, dtype=torch.bfloat16)
                    dy = torch.randn(b, h_q, s, d, device=self.device, dtype=torch.bfloat16)

                    q_ref = q0.float().detach().requires_grad_(True)
                    k_ref = k0.float().detach().requires_grad_(True)
                    v_ref = v0.float().detach().requires_grad_(True)
                    out_ref = _fp32_sdpa_ref(q_ref, k_ref, v_ref, is_causal=causal)
                    out_ref.backward(dy.float())

                    q_act = q0.clone().detach().requires_grad_(True)
                    k_act = k0.clone().detach().requires_grad_(True)
                    v_act = v0.clone().detach().requires_grad_(True)
                    out_act = turing_bf16_sdpa(q_act, k_act, v_act, is_causal=causal, mode=mode)
                    out_act.backward(dy)

                    for name, actual, ref in (
                        ("out", out_act, out_ref),
                        ("dq", q_act.grad, q_ref.grad),
                        ("dk", k_act.grad, k_ref.grad),
                        ("dv", v_act.grad, v_ref.grad),
                    ):
                        m = compute_parity(actual, ref)
                        self.assertEqual(m.non_finite, 0, f"{name} had non-finite elements")
                        self.assertLess(m.rel_frob, 1.2e-2, f"{name} rel_frob={m.rel_frob} too high")

    def test_sdpa_backward_with_1e4_outliers(self) -> None:
        b, h_q, h_kv, s, d = 1, 32, 8, 256, 128
        q0 = torch.randn(b, h_q, s, d, device=self.device, dtype=torch.bfloat16)
        k0 = torch.randn(b, h_kv, s, d, device=self.device, dtype=torch.bfloat16)
        v0 = torch.randn(b, h_kv, s, d, device=self.device, dtype=torch.bfloat16)
        v0[:, 0, 5, :16] = 8e4
        dy = torch.randn(b, h_q, s, d, device=self.device, dtype=torch.bfloat16)

        q_ref = q0.float().detach().requires_grad_(True)
        k_ref = k0.float().detach().requires_grad_(True)
        v_ref = v0.float().detach().requires_grad_(True)
        out_ref = _fp32_sdpa_ref(q_ref, k_ref, v_ref, is_causal=True)
        out_ref.backward(dy.float())

        for mode in ("flash", "cutlass_microscaled"):
            with self.subTest(mode=mode):
                q_act = q0.clone().detach().requires_grad_(True)
                k_act = k0.clone().detach().requires_grad_(True)
                v_act = v0.clone().detach().requires_grad_(True)
                out_act = turing_bf16_sdpa(q_act, k_act, v_act, is_causal=True, mode=mode)
                out_act.backward(dy)

                for name, actual, ref in (
                    ("out", out_act, out_ref),
                    ("dq", q_act.grad, q_ref.grad),
                    ("dk", k_act.grad, k_ref.grad),
                    ("dv", v_act.grad, v_ref.grad),
                ):
                    m = compute_parity(actual, ref)
                    self.assertEqual(m.non_finite, 0, f"{mode} {name} non-finite={m.non_finite}")
                    self.assertLess(m.rel_frob, 1.5e-2, f"{mode} {name} rel_frob={m.rel_frob}")

    def test_fused_rmsnorm_fwd_and_bwd_parity(self) -> None:
        for shape in ((2, 512, 2880), (1, 1024, 4096), (3, 129, 1540)):
            with self.subTest(shape=shape):
                c = shape[-1]
                x0 = torch.randn(*shape, device=self.device, dtype=torch.bfloat16)
                w0 = torch.randn(c, device=self.device, dtype=torch.bfloat16)
                dy = torch.randn(*shape, device=self.device, dtype=torch.bfloat16)

                x_ref = x0.float().detach().requires_grad_(True)
                w_ref = w0.float().detach().requires_grad_(True)
                rstd_ref = torch.rsqrt(x_ref.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                y_ref = x_ref * rstd_ref * w_ref
                y_ref.backward(dy.float())

                mod = TuringBF16RMSNorm(c, eps=1e-6, device=self.device, dtype=torch.bfloat16)
                with torch.no_grad():
                    mod.weight.copy_(w0)
                x_act = x0.clone().detach().requires_grad_(True)
                y_act = mod(x_act)
                y_act.backward(dy)

                for name, act, ref in (("y", y_act, y_ref), ("dx", x_act.grad, x_ref.grad), ("dw", mod.weight.grad, w_ref.grad)):
                    m = compute_parity(act, ref)
                    self.assertEqual(m.non_finite, 0)
                    self.assertLess(m.rel_frob, 6e-3, f"RMSNorm {name} rel_frob={m.rel_frob}")

    def test_fused_swiglu_fwd_and_bwd_parity(self) -> None:
        for shape in ((2, 512, 7680), (1, 1024, 11008), (2, 257, 1027)):
            with self.subTest(shape=shape):
                g0 = torch.randn(*shape, device=self.device, dtype=torch.bfloat16)
                u0 = torch.randn(*shape, device=self.device, dtype=torch.bfloat16)
                dy = torch.randn(*shape, device=self.device, dtype=torch.bfloat16)

                g_ref = g0.float().detach().requires_grad_(True)
                u_ref = u0.float().detach().requires_grad_(True)
                y_ref = F.silu(g_ref) * u_ref
                y_ref.backward(dy.float())

                g_act = g0.clone().detach().requires_grad_(True)
                u_act = u0.clone().detach().requires_grad_(True)
                y_act = turing_bf16_swiglu(g_act, u_act)
                y_act.backward(dy)

                for name, act, ref in (("y", y_act, y_ref), ("dgate", g_act.grad, g_ref.grad), ("dup", u_act.grad, u_ref.grad)):
                    m = compute_parity(act, ref)
                    self.assertEqual(m.non_finite, 0)
                    self.assertLess(m.rel_frob, 6e-3, f"SwiGLU {name} rel_frob={m.rel_frob}")

    def test_fused_rope_fwd_and_bwd_parity(self) -> None:
        for d in (64, 128):
            for cos_dim in (d // 2, d):
                with self.subTest(D=d, cos_dim=cos_dim):
                    b, h, s = 2, 32, 513
                    x_bshd = torch.randn(b, s, h, d, device=self.device, dtype=torch.bfloat16)
                    x0 = x_bshd.transpose(1, 2)  # non-contiguous [B, H, S, D] view
                    angles = torch.randn(s, d // 2, device=self.device, dtype=torch.float32)
                    if cos_dim == d:
                        angles_full = torch.cat([angles, angles], dim=-1)
                    else:
                        angles_full = angles
                    cos = torch.cos(angles_full).to(torch.bfloat16)
                    sin = torch.sin(angles_full).to(torch.bfloat16)
                    dy = torch.randn(b, h, s, d, device=self.device, dtype=torch.bfloat16)

                    x_ref = x0.float().detach().requires_grad_(True)
                    y_ref = _eager_rope_ref(x_ref, cos, sin)
                    y_ref.backward(dy.float())

                    x_act = x0.clone().detach().requires_grad_(True)
                    y_act = turing_bf16_rope(x_act, cos, sin)
                    y_act.backward(dy)

                    m_y = compute_parity(y_act, y_ref)
                    m_dx = compute_parity(x_act.grad, x_ref.grad)
                    self.assertEqual(m_y.non_finite, 0)
                    self.assertEqual(m_dx.non_finite, 0)
                    self.assertLess(m_y.rel_frob, 5e-3)
                    self.assertLess(m_dx.rel_frob, 5e-3)

    def test_end_to_end_transformer_block_stack_fwd_bwd(self) -> None:
        """Verify RMSNorm + RoPE + GQA FlashSDPA + SwiGLU compose cleanly in autograd."""
        b, s, h_q, h_kv, d = 1, 512, 32, 8, 128
        hidden = h_q * d
        x0 = torch.randn(b, s, hidden, device=self.device, dtype=torch.bfloat16, requires_grad=True)
        w_norm1 = torch.ones(hidden, device=self.device, dtype=torch.bfloat16, requires_grad=True)
        w_norm2 = torch.ones(hidden, device=self.device, dtype=torch.bfloat16, requires_grad=True)

        angles = torch.randn(s, d, device=self.device)
        cos = torch.cos(angles).to(torch.bfloat16)
        sin = torch.sin(angles).to(torch.bfloat16)

        h1 = turing_bf16_rmsnorm(x0, w_norm1, 1e-6)
        q = h1.view(b, s, h_q, d).transpose(1, 2)
        k = h1[..., : h_kv * d].contiguous().view(b, s, h_kv, d).transpose(1, 2)
        v = h1[..., h_kv * d : 2 * h_kv * d].contiguous().view(b, s, h_kv, d).transpose(1, 2)

        q_rot = turing_bf16_rope(q, cos, sin)
        k_rot = turing_bf16_rope(k, cos, sin)
        attn_out = turing_bf16_sdpa(q_rot, k_rot, v, is_causal=True, mode="flash")
        attn_flat = attn_out.transpose(1, 2).contiguous().view(b, s, hidden)

        res = x0 + attn_flat
        h2 = turing_bf16_rmsnorm(res, w_norm2, 1e-6)
        mlp = turing_bf16_swiglu(h2, res)
        loss = mlp.float().pow(2).mean()
        loss.backward()

        self.assertTrue(torch.isfinite(loss).item())
        self.assertEqual(int((~torch.isfinite(x0.grad)).sum().item()), 0)
        self.assertEqual(int((~torch.isfinite(w_norm1.grad)).sum().item()), 0)
        self.assertEqual(int((~torch.isfinite(w_norm2.grad)).sum().item()), 0)

    def test_rmsnorm_and_swiglu_align_bit_exact_with_bf16_tc_fused_pack(self) -> None:
        from carbons_kernels.bf16_tc import (
            fused_residual_rmsnorm_pack_bf16,
            fused_rmsnorm_pack_bf16,
            fused_swiglu_pack_bf16,
            pack_bf16_rowscale,
        )

        x = torch.randn(2, 128, 4096, device=self.device, dtype=torch.bfloat16)
        d = torch.randn(2, 128, 4096, device=self.device, dtype=torch.bfloat16)
        w = torch.randn(4096, device=self.device, dtype=torch.bfloat16)
        x[0, 3, :8] = 8.0e4
        d[1, 7, :8] = -8.0e4

        ref_x1, ref_s1 = pack_bf16_rowscale(turing_bf16_rmsnorm(x, w, 1e-6))
        got_x1, got_s1 = fused_rmsnorm_pack_bf16(x, w, 1e-6)
        self.assertTrue(torch.equal(got_x1, ref_x1))
        self.assertTrue(torch.equal(got_s1, ref_s1))

        res_ref = x + d
        ref_x2, ref_s2 = pack_bf16_rowscale(turing_bf16_rmsnorm(res_ref, w, 1e-6))
        got_res, got_x2, got_s2 = fused_residual_rmsnorm_pack_bf16(x, d, w, 1e-6)
        self.assertTrue(torch.equal(got_res, res_ref))
        self.assertTrue(torch.equal(got_x2, ref_x2))
        self.assertTrue(torch.equal(got_s2, ref_s2))

        g = torch.randn(1, 128, 11008, device=self.device, dtype=torch.bfloat16)
        u = torch.randn(1, 128, 11008, device=self.device, dtype=torch.bfloat16)
        g[0, 5, :8] = 10.0
        u[0, 5, :8] = 8.0e4
        ref_act, ref_sa = pack_bf16_rowscale(turing_bf16_swiglu(g, u))
        got_act, got_sa = fused_swiglu_pack_bf16(g, u)
        self.assertTrue(torch.equal(got_act, ref_act))
        self.assertTrue(torch.equal(got_sa, ref_sa))


if __name__ == "__main__":
    unittest.main()
