"""Stage A (CPU/SASS) and Stage B (SM 7.5 GPU adversarial parity) tests for carbons_kernels.mxfp4_tc."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

from carbons_kernels.common.bench_harness import compute_parity
from carbons_kernels.common.sass_audit import audit_so_file, find_cuobjdump
from carbons_kernels.mxfp4_tc import (
    E2M1_VALUES,
    FusedMXFP4Linear,
    TuringMXFP4Linear,
    dequant_mxfp4_ref,
    dequant_nvfp4_ref,
    load_extension,
    pack_mxfp4,
    pack_nvfp4,
    prepack_mxfp4_fused_weights,
    turing_mxfp4_fused_linear,
    turing_mxfp4_gemm,
    turing_mxfp4_moe,
    turing_nvfp4_gemm,
    turing_nvfp4_moe,
)


def _moe_activation_ref(
    gate: torch.Tensor,
    up: torch.Tensor,
    activation: str,
    gate_softcap: float = 0.0,
    up_softcap: float = 0.0,
    swiglu_alpha: float = 1.702,
    swiglu_limit: float = 7.0,
) -> torch.Tensor:
    g = gate.float()
    u = up.float()
    if activation == "swiglu":
        return F.silu(g) * u
    if activation == "softcapped_swiglu":
        raw_g = g
        if gate_softcap > 0.0:
            g = gate_softcap * torch.tanh(g / gate_softcap)
        if up_softcap > 0.0:
            u = up_softcap * torch.tanh(u / up_softcap)
        return g * torch.sigmoid(raw_g) * u
    if activation == "clamped_swiglu":
        g_c = torch.clamp(g, max=swiglu_limit)
        u_c = torch.clamp(u, min=-swiglu_limit, max=swiglu_limit)
        return g_c * torch.sigmoid(swiglu_alpha * g_c) * (u_c + 1.0)
    raise ValueError(f"Unknown activation {activation!r}")


def _fp32_moe_ref(
    x: torch.Tensor,
    w13_fp4: torch.Tensor,
    w13_scale: torch.Tensor,
    w13_gs: float | torch.Tensor | None,
    w2_fp4: torch.Tensor,
    w2_scale: torch.Tensor,
    w2_gs: float | torch.Tensor | None,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    fmt: str,
    gate_up_layout: str = "interleaved",
    activation: str = "swiglu",
    gate_softcap: float = 0.0,
    up_softcap: float = 0.0,
    swiglu_alpha: float = 1.702,
    swiglu_limit: float = 7.0,
) -> torch.Tensor:
    """Exact streaming FP32 reference MoE (dequantizes only hit experts one at a time)."""
    orig_shape = x.shape
    k_dim = orig_shape[-1]
    x_f = x.reshape(-1, k_dim).float()
    m_rows = x_f.shape[0]
    num_experts = w13_fp4.shape[0]
    n_inter = w13_fp4.shape[1] // 2
    ids = topk_ids.reshape(m_rows, -1)
    wts = topk_weights.reshape(m_rows, -1).float()
    acc = torch.zeros((m_rows, k_dim), device=x.device, dtype=torch.float32)

    valid_mask = (ids >= 0) & (ids < num_experts)
    if not valid_mask.any():
        return acc.reshape(*orig_shape)

    active_experts = torch.unique(ids[valid_mask]).tolist()
    for e in active_experts:
        tok_idx, slot_idx = torch.where(ids == e)
        xe = x_f[tok_idx]
        if fmt == "nvfp4":
            gs13_e = (
                w13_gs[e] if isinstance(w13_gs, torch.Tensor) and w13_gs.numel() == num_experts else (w13_gs or 1.0)
            )
            gs2_e = w2_gs[e] if isinstance(w2_gs, torch.Tensor) and w2_gs.numel() == num_experts else (w2_gs or 1.0)
            w13_deq = dequant_nvfp4_ref(w13_fp4[e], w13_scale[e], gs13_e, k_dim=k_dim, out_dtype=torch.float32)
            w2_deq = dequant_nvfp4_ref(w2_fp4[e], w2_scale[e], gs2_e, k_dim=n_inter, out_dtype=torch.float32)
        else:
            w13_deq = dequant_mxfp4_ref(w13_fp4[e], w13_scale[e], k_dim=k_dim, out_dtype=torch.float32)
            w2_deq = dequant_mxfp4_ref(w2_fp4[e], w2_scale[e], k_dim=n_inter, out_dtype=torch.float32)

        w13_out = xe @ w13_deq.t()
        if gate_up_layout == "interleaved":
            gate, up = w13_out[:, 0::2], w13_out[:, 1::2]
        else:
            gate, up = w13_out[:, :n_inter], w13_out[:, n_inter:]
        h = _moe_activation_ref(
            gate,
            up,
            activation=activation,
            gate_softcap=gate_softcap,
            up_softcap=up_softcap,
            swiglu_alpha=swiglu_alpha,
            swiglu_limit=swiglu_limit,
        )
        y = (h @ w2_deq.t()) * wts[tok_idx, slot_idx].unsqueeze(-1)
        acc.index_add_(0, tok_idx, y)

    return acc.reshape(*orig_shape)


def _cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.reshape(-1).double()
    bf = b.reshape(-1).double()
    denom = float(torch.linalg.vector_norm(af).item() * torch.linalg.vector_norm(bf).item())
    if denom == 0.0:
        return 1.0 if float(torch.linalg.vector_norm(af - bf).item()) == 0.0 else 0.0
    return float(torch.dot(af, bf).item() / denom)


class TestMXFP4CpuAndSass(unittest.TestCase):
    """Stage A tests: pure-CPU reference codecs + offline sm_75 SASS & spill audit."""

    def test_cpu_e2m1_exact_table_and_extreme_e8m0_roundtrip(self) -> None:
        base_vals = torch.tensor(
            [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0, 0.0],
            dtype=torch.float32,
        )
        block32 = base_vals.repeat(2)
        exponents = [-40, -20, -7, -1, 0, 1, 7, 20, 40]
        rows = torch.stack([block32 * (2.0**e) for e in exponents], dim=0)
        w_fp4, s_e8m0 = pack_mxfp4(rows)
        self.assertEqual(w_fp4.shape, (len(exponents), 16))
        self.assertEqual(s_e8m0.shape, (len(exponents), 1))
        deq = dequant_mxfp4_ref(w_fp4, s_e8m0)
        self.assertTrue(torch.equal(deq, rows))

    def test_cpu_nvfp4_roundtrip_and_unaligned_odd_k(self) -> None:
        torch.manual_seed(1234)
        w = torch.randn(19, 51, dtype=torch.float32) * 3.5
        packed = pack_nvfp4(w)
        self.assertEqual(packed.w_fp4.shape, (19, 26))
        self.assertEqual(packed.scale_e4m3.shape, (19, 4))
        self.assertEqual(packed.scale_e4m3.dtype, torch.float8_e4m3fn)
        deq = dequant_nvfp4_ref(packed, k_dim=51)
        self.assertEqual(deq.shape, (19, 51))
        self.assertEqual(int((~torch.isfinite(deq)).sum().item()), 0)
        parity = compute_parity(deq, w)
        self.assertLess(parity.rel_frob, 0.16)

    def test_cpu_prepack_fused_qkv_and_gate_up_swiglu_interleaving(self) -> None:
        torch.manual_seed(2026)
        wq = torch.randn(64, 96, dtype=torch.float32)
        wk = torch.randn(16, 96, dtype=torch.float32)
        wv = torch.randn(16, 96, dtype=torch.float32)
        bq = torch.randn(64, dtype=torch.float16)
        bv = torch.randn(16, dtype=torch.float16)

        fused_raw = prepack_mxfp4_fused_weights([wq, wk, wv], biases=[bq, None, bv], fmt="mxfp4")
        fused_from_packed = prepack_mxfp4_fused_weights(
            [pack_mxfp4(wq), pack_mxfp4(wk), pack_mxfp4(wv)],
            biases=[bq, None, bv],
            fmt="mxfp4",
            in_features=96,
        )
        self.assertEqual(fused_raw.split_sizes, (64, 16, 16))
        self.assertEqual(fused_raw.total_out_features, 96)
        self.assertTrue(torch.equal(fused_raw.w_fp4, fused_from_packed.w_fp4))
        self.assertTrue(torch.equal(fused_raw.scale_w, fused_from_packed.scale_w))
        assert fused_raw.bias is not None
        self.assertTrue(torch.equal(fused_raw.bias[:64], bq))
        self.assertTrue(torch.all(fused_raw.bias[64:80] == 0).item())
        self.assertTrue(torch.equal(fused_raw.bias[80:], bv))

        # Verify pairwise [gate_0, up_0, gate_1, up_1, ...] row interleaving for fuse_swiglu=True
        wg = torch.randn(37, 64, dtype=torch.float32)
        wu = torch.randn(37, 64, dtype=torch.float32)
        bg = torch.randn(37, dtype=torch.float32)
        bu = torch.randn(37, dtype=torch.float32)
        f_sw = prepack_mxfp4_fused_weights([wg, wu], biases=[bg, bu], fmt="mxfp4", fuse_swiglu=True)
        self.assertTrue(f_sw.fuse_swiglu)
        self.assertEqual(f_sw.w_fp4.shape, (74, 32))
        deq_sw = dequant_mxfp4_ref(f_sw.w_fp4, f_sw.scale_w, k_dim=64)
        self.assertTrue(torch.equal(deq_sw[0::2], dequant_mxfp4_ref(pack_mxfp4(wg), k_dim=64)))
        self.assertTrue(torch.equal(deq_sw[1::2], dequant_mxfp4_ref(pack_mxfp4(wu), k_dim=64)))
        assert f_sw.bias is not None
        self.assertTrue(torch.equal(f_sw.bias[0::2], bg))
        self.assertTrue(torch.equal(f_sw.bias[1::2], bu))

    def test_sm75_extension_compile_and_sass_audit(self) -> None:
        import subprocess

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
        imma_8816_total = audit.imma_8816_s32 + sass_raw.count("IMMA.8816.S8.S8")
        self.assertGreater(audit.hmma_1688_f32, 0, "Expected HMMA.1688.F32 instructions in SASS")
        self.assertGreater(imma_8816_total, 0, "Expected IMMA.8816.S8.S8 instructions in SASS")
        self.assertGreater(audit.ldsm, 0, "Expected LDSM instructions in SASS")
        self.assertEqual(audit.stl_spills, 0, f"Unexpected STL register spills:\n{audit.format_report()}")
        self.assertEqual(audit.ldl_spills, 0, f"Unexpected LDL register spills:\n{audit.format_report()}")

        for stack_str in re.findall(r"STACK:(\d+)", audit.resource_usage):
            self.assertEqual(int(stack_str), 0, f"Non-zero stack frame in resource usage:\n{audit.resource_usage}")
        for local_str in re.findall(r"LOCAL:(\d+)", audit.resource_usage):
            self.assertEqual(int(local_str), 0, f"Non-zero local memory in resource usage:\n{audit.resource_usage}")
        for smem_str in re.findall(r"SHARED:(\d+)", audit.resource_usage):
            self.assertLess(int(smem_str), 65536)

        # Verify Pass #4A Grouped MoE Tensor Core & Decode GEMV kernels are present with expected instructions
        self.assertIn("sm75_moe_fp4_w13_act_decode_kernel", sass_raw)
        self.assertIn("sm75_moe_hmma_small_kernel", sass_raw)
        self.assertIn("sm75_moe_hmma_large_kernel", sass_raw)
        self.assertIn("sm75_moe_imma_small_kernel", sass_raw)
        self.assertIn("sm75_moe_imma_large_kernel", sass_raw)
        self.assertGreater(audit.ldg_128, 0, "Expected LDG.E.128 instructions in SASS")


@unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU required for Stage B live silicon parity tests")
class TestMXFP4GpuParity(unittest.TestCase):
    """Stage B adversarial numerical parity tests on live SM 7.5 silicon."""

    def test_pack_cuda_matches_cpu_exact(self) -> None:
        torch.manual_seed(7)
        for k_dim in (32, 50, 95, 256):
            w_cpu = torch.randn(37, k_dim, dtype=torch.float32) * 12.0
            w_cpu[0] = 0.0
            p_cpu = pack_mxfp4(w_cpu)
            p_gpu = pack_mxfp4(w_cpu.cuda())
            self.assertTrue(torch.equal(p_cpu.w_fp4, p_gpu.w_fp4.cpu()))
            self.assertTrue(torch.equal(p_cpu.scale_e8m0, p_gpu.scale_e8m0.cpu()))

            nv_cpu = pack_nvfp4(w_cpu)
            nv_gpu = pack_nvfp4(w_cpu.cuda())
            deq_cpu = dequant_nvfp4_ref(nv_cpu, k_dim=k_dim)
            deq_gpu = dequant_nvfp4_ref(nv_gpu, k_dim=k_dim).cpu()
            self.assertLess(compute_parity(deq_gpu, deq_cpu).rel_frob, 1e-5)

    def test_exact_all_16_e2m1_nibbles_including_neg_zero(self) -> None:
        nibbles = torch.arange(16, dtype=torch.uint8, device="cuda").repeat(4)
        lo = nibbles[0::2]
        hi = nibbles[1::2]
        packed_row = lo | (hi << 4)
        w_fp4 = torch.stack([packed_row.roll(shifts=i, dims=0) for i in range(32)], dim=0).contiguous()
        s_e8m0 = torch.full((32, 2), 127, dtype=torch.uint8, device="cuda")

        w_ref = dequant_mxfp4_ref(w_fp4, s_e8m0, k_dim=64, out_dtype=torch.float32)
        self.assertEqual(len(E2M1_VALUES), 16)

        torch.manual_seed(11)
        a_fp16 = torch.randn(24, 64, device="cuda", dtype=torch.float16)
        ref = a_fp16.float() @ w_ref.t()

        out_hmma = turing_mxfp4_gemm(a_fp16, w_fp4, s_e8m0, mode="hmma", out_dtype="fp32")
        p_hmma = compute_parity(out_hmma, ref)
        self.assertEqual(p_hmma.non_finite, 0)
        self.assertLess(p_hmma.rel_frob, 2e-6)

        out_imma = turing_mxfp4_gemm(a_fp16, w_fp4, s_e8m0, mode="imma", out_dtype="fp32")
        p_imma = compute_parity(out_imma, ref)
        self.assertEqual(p_imma.non_finite, 0)
        self.assertLess(p_imma.rel_frob, 0.015)

        a_exact = torch.where(
            torch.randn(16, 64, device="cuda") > 0,
            torch.ones(16, 64, device="cuda", dtype=torch.float16),
            -torch.ones(16, 64, device="cuda", dtype=torch.float16),
        )
        ref_exact = a_exact.float() @ w_ref.t()
        out_imma_exact = turing_mxfp4_gemm(a_exact, w_fp4, s_e8m0, mode="imma", out_dtype="fp32")
        p_imma_exact = compute_parity(out_imma_exact, ref_exact)
        self.assertEqual(p_imma_exact.non_finite, 0)
        self.assertLess(p_imma_exact.rel_frob, 1e-6)

    def test_extreme_e8m0_scales_pow2_neg40_to_pos40(self) -> None:
        torch.manual_seed(29)
        n_rows, k_cols = 96, 288
        num_blocks = k_cols // 32
        w_base = torch.randn(n_rows, k_cols, device="cuda", dtype=torch.float32)
        w_fp4, _ = pack_mxfp4(w_base)

        exps = torch.tensor([-127, -40, -30, -15, 0, 15, 30, 35, 40], device="cuda", dtype=torch.int32)
        raw_scales = (exps + 127).to(torch.uint8).unsqueeze(0).expand(n_rows, num_blocks).contiguous()
        w_ref = dequant_mxfp4_ref(w_fp4, raw_scales, k_dim=k_cols, out_dtype=torch.float32)

        for m_rows in (1, 16, 160):
            a = torch.randn(m_rows, k_cols, device="cuda", dtype=torch.bfloat16)
            ref = a.float() @ w_ref.t()

            y_hmma = turing_mxfp4_gemm(a, w_fp4, raw_scales, mode="hmma", out_dtype="fp32")
            pm_hmma = compute_parity(y_hmma, ref)
            self.assertEqual(pm_hmma.non_finite, 0)
            self.assertLess(pm_hmma.rel_frob, 2e-6)

            y_imma = turing_mxfp4_gemm(a, w_fp4, raw_scales, mode="imma", out_dtype="fp32")
            pm_imma = compute_parity(y_imma, ref)
            self.assertEqual(pm_imma.non_finite, 0)
            self.assertLess(pm_imma.rel_frob, 0.02)

    def test_llm_1e5_activation_outliers_zero_nonfinite(self) -> None:
        torch.manual_seed(42)
        for m_rows in (4, 32, 256):
            a_bf16 = torch.randn(m_rows, 512, device="cuda", dtype=torch.float32)
            a_bf16[:, 13] = 1.0e5
            a_bf16[:, 277] = -1.0e5
            a_bf16[0, 0:32] = 1.0e5
            a_bf16 = a_bf16.to(torch.bfloat16)

            w = torch.randn(384, 512, device="cuda", dtype=torch.bfloat16)
            packed_mx = pack_mxfp4(w)
            ref_mx = a_bf16.float() @ dequant_mxfp4_ref(packed_mx, out_dtype=torch.float32).t()

            y_mx_hmma = turing_mxfp4_gemm(a_bf16, packed_mx, mode="hmma", out_dtype="fp32")
            p_mx_hmma = compute_parity(y_mx_hmma, ref_mx)
            self.assertEqual(p_mx_hmma.non_finite, 0)
            self.assertLess(p_mx_hmma.rel_frob, 2e-6)

            y_mx_imma = turing_mxfp4_gemm(a_bf16, packed_mx, mode="imma", out_dtype="fp32")
            p_mx_imma = compute_parity(y_mx_imma, ref_mx)
            self.assertEqual(p_mx_imma.non_finite, 0)
            self.assertLess(p_mx_imma.rel_frob, 0.02)

            packed_nv = pack_nvfp4(w)
            ref_nv = a_bf16.float() @ dequant_nvfp4_ref(packed_nv, out_dtype=torch.float32).t()

            y_nv_hmma = turing_nvfp4_gemm(a_bf16, packed_nv, mode="hmma", out_dtype="fp32")
            p_nv_hmma = compute_parity(y_nv_hmma, ref_nv)
            self.assertEqual(p_nv_hmma.non_finite, 0)
            self.assertLess(p_nv_hmma.rel_frob, 2e-6)

            y_nv_imma = turing_nvfp4_gemm(a_bf16, packed_nv, mode="imma", out_dtype="fp32")
            p_nv_imma = compute_parity(y_nv_imma, ref_nv)
            self.assertEqual(p_nv_imma.non_finite, 0)
            self.assertLess(p_nv_imma.rel_frob, 0.02)

    def test_unaligned_shapes_bias_and_linear_wrapper(self) -> None:
        torch.manual_seed(99)
        shapes = [
            (1, 37, 33),
            (3, 129, 50),
            (17, 257, 95),
            (33, 193, 130),
            (77, 290, 194),
            (131, 300, 258),
        ]
        for m_rows, n_cols, k_cols in shapes:
            for act_dtype in (torch.float16, torch.bfloat16, torch.float32):
                a = torch.randn(m_rows, k_cols, device="cuda", dtype=act_dtype)
                w = torch.randn(n_cols, k_cols, device="cuda", dtype=torch.float32)
                bias = torch.randn(n_cols, device="cuda", dtype=act_dtype)

                pmx = pack_mxfp4(w)
                ref_mx = a.float() @ dequant_mxfp4_ref(pmx, k_dim=k_cols).t() + bias.float()

                y_hmma = turing_mxfp4_gemm(a, pmx, mode="hmma", bias=bias, out_dtype="fp32")
                p_hmma = compute_parity(y_hmma, ref_mx)
                self.assertEqual(p_hmma.non_finite, 0)
                tol_hmma = 5e-4 if act_dtype == torch.float32 else 3e-6
                self.assertLess(p_hmma.rel_frob, tol_hmma, f"Failed MXFP4 hmma on {(m_rows, n_cols, k_cols, act_dtype)}")

                y_imma = turing_mxfp4_gemm(a, pmx, mode="imma", bias=bias, out_dtype="fp32")
                p_imma = compute_parity(y_imma, ref_mx)
                self.assertEqual(p_imma.non_finite, 0)
                self.assertLess(p_imma.rel_frob, 0.025, f"Failed MXFP4 imma on {(m_rows, n_cols, k_cols, act_dtype)}")

                pnv = pack_nvfp4(w)
                ref_nv = a.float() @ dequant_nvfp4_ref(pnv, k_dim=k_cols).t() + bias.float()

                ynv_hmma = turing_nvfp4_gemm(a, pnv, mode="hmma", bias=bias, out_dtype="fp32")
                pnv_hmma = compute_parity(ynv_hmma, ref_nv)
                self.assertEqual(pnv_hmma.non_finite, 0)
                self.assertLess(pnv_hmma.rel_frob, tol_hmma)

                ynv_imma = turing_nvfp4_gemm(a, pnv, mode="imma", bias=bias, out_dtype="fp32")
                pnv_imma = compute_parity(ynv_imma, ref_nv)
                self.assertEqual(pnv_imma.non_finite, 0)
                self.assertLess(pnv_imma.rel_frob, 0.025)

        lin_fp16 = torch.nn.Linear(130, 194, bias=True, device="cuda", dtype=torch.float16)
        x_3d = torch.randn(2, 19, 130, device="cuda", dtype=torch.float16)
        for fmt in ("mxfp4", "nvfp4"):
            for mode in ("hmma", "imma"):
                q_lin = TuringMXFP4Linear.from_linear(lin_fp16, fmt=fmt, mode=mode)
                y_3d = q_lin(x_3d)
                self.assertEqual(y_3d.shape, (2, 19, 194))
                self.assertEqual(y_3d.dtype, torch.float16)
                self.assertEqual(int((~torch.isfinite(y_3d.float())).sum().item()), 0)

    def test_decode_splitk_and_prefill_production_shapes(self) -> None:
        torch.manual_seed(2026)
        for n_cols, k_cols in ((2880, 2880), (4096, 4096)):
            w = torch.randn(n_cols, k_cols, device="cuda", dtype=torch.float16)
            pmx = pack_mxfp4(w)
            w_ref = dequant_mxfp4_ref(pmx, out_dtype=torch.float32)
            for m_rows in (1, 4, 16, 32, 512):
                a = torch.randn(m_rows, k_cols, device="cuda", dtype=torch.float16)
                ref = a.float() @ w_ref.t()
                y_hmma = turing_mxfp4_gemm(a, pmx, mode="hmma", out_dtype="fp32")
                p_hmma = compute_parity(y_hmma, ref)
                self.assertEqual(p_hmma.non_finite, 0)
                self.assertLess(p_hmma.rel_frob, 2e-6)

                y_imma = turing_mxfp4_gemm(a, pmx, mode="imma", out_dtype="fp32")
                p_imma = compute_parity(y_imma, ref)
                self.assertEqual(p_imma.non_finite, 0)
                self.assertLess(p_imma.rel_frob, 0.015)

    def test_above_65536_wide_adaln_and_long_video_shapes(self) -> None:
        x_wide = torch.randn(1, 1024, device="cuda", dtype=torch.bfloat16)
        w_wide = torch.randn(80640, 1024, device="cuda", dtype=torch.bfloat16) * (1.0 / 32.0)
        pmx_w = pack_mxfp4(w_wide)
        ref_w = x_wide.float() @ dequant_mxfp4_ref(pmx_w, out_dtype=torch.float32).t()
        for mode, tol in (("hmma", 5e-3), ("imma", 0.02)):
            out_w = turing_mxfp4_gemm(x_wide, pmx_w, mode=mode, out_dtype="bf16")
            pm_w = compute_parity(out_w, ref_w)
            self.assertEqual(pm_w.non_finite, 0)
            self.assertLess(pm_w.rel_frob, tol)
        del x_wide, w_wide, pmx_w, ref_w
        torch.cuda.empty_cache()

        x_long = torch.randn(80000, 1024, device="cuda", dtype=torch.bfloat16)
        w_long = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16) * (1.0 / 32.0)
        pmx_l = pack_mxfp4(w_long)
        ref_l = x_long.float() @ dequant_mxfp4_ref(pmx_l, out_dtype=torch.float32).t()
        for mode, tol in (("hmma", 5e-3), ("imma", 0.02)):
            out_l = turing_mxfp4_gemm(x_long, pmx_l, mode=mode, out_dtype="bf16")
            pm_l = compute_parity(out_l, ref_l)
            self.assertEqual(pm_l.non_finite, 0)
            self.assertLess(pm_l.rel_frob, tol)

    def test_fused_qkv_zero_copy_views_and_exact_parity(self) -> None:
        torch.manual_seed(20261128)
        hidden, h_q, h_kv, d = 4096, 32, 8, 128
        wq = torch.randn(h_q * d, hidden, device="cuda", dtype=torch.bfloat16) * (1.0 / 64.0)
        wk = torch.randn(h_kv * d, hidden, device="cuda", dtype=torch.bfloat16) * (1.0 / 64.0)
        wv = torch.randn(h_kv * d, hidden, device="cuda", dtype=torch.bfloat16) * (1.0 / 64.0)
        bq = torch.randn(h_q * d, device="cuda", dtype=torch.bfloat16) * 0.1
        bv = torch.randn(h_kv * d, device="cuda", dtype=torch.bfloat16) * 0.1

        for fmt in ("mxfp4", "nvfp4"):
            for mode in ("hmma", "imma"):
                fused_mod = FusedMXFP4Linear.from_weights(
                    [wq, wk, wv], biases=[bq, None, bv], fmt=fmt, mode=mode
                )
                for m_batch in (1, 8, 32, 96):
                    x = torch.randn(m_batch, 1, hidden, device="cuda", dtype=torch.bfloat16)
                    if m_batch == 8:
                        x[:, 0, :16] = 8.0e4
                    q, k, v = fused_mod(x, out_dtype="bf16")  # type: ignore[misc]
                    self.assertEqual(q.shape, (m_batch, 1, h_q * d))
                    self.assertEqual(k.shape, (m_batch, 1, h_kv * d))
                    self.assertEqual(v.shape, (m_batch, 1, h_kv * d))

                    # Zero-copy slice check: all three views share identical underlying storage
                    base_ptr = q.untyped_storage().data_ptr()
                    self.assertEqual(k.untyped_storage().data_ptr(), base_ptr)
                    self.assertEqual(v.untyped_storage().data_ptr(), base_ptr)

                    # Zero-copy head reshape + transpose check
                    q_bhsd = q.view(m_batch, 1, h_q, d).transpose(1, 2)
                    self.assertEqual(q_bhsd.untyped_storage().data_ptr(), base_ptr)
                    self.assertEqual(q_bhsd.stride(-1), 1)

                    if fmt == "mxfp4":
                        wq_ref = dequant_mxfp4_ref(pack_mxfp4(wq), out_dtype=torch.float32)
                        wk_ref = dequant_mxfp4_ref(pack_mxfp4(wk), out_dtype=torch.float32)
                        wv_ref = dequant_mxfp4_ref(pack_mxfp4(wv), out_dtype=torch.float32)
                    else:
                        w_cat = torch.cat([wq, wk, wv], dim=0)
                        w_cat_ref = dequant_nvfp4_ref(pack_nvfp4(w_cat), out_dtype=torch.float32)
                        wq_ref, wk_ref, wv_ref = torch.split(w_cat_ref, [h_q * d, h_kv * d, h_kv * d], dim=0)

                    xf = x.float()
                    ref_q = F.linear(xf, wq_ref, bq.float())
                    ref_k = F.linear(xf, wk_ref)
                    ref_v = F.linear(xf, wv_ref, bv.float())
                    tol = 5e-3 if mode == "hmma" else 0.025
                    for out_t, ref_t in ((q, ref_q), (k, ref_k), (v, ref_v)):
                        par = compute_parity(out_t, ref_t)
                        self.assertEqual(par.non_finite, 0)
                        self.assertLess(par.rel_frob, tol)

    def test_fused_gate_up_and_swiglu_epilogue_across_regimes_and_8e4_outliers(self) -> None:
        torch.manual_seed(20261129)
        configs = [
            # (M, N_mlp, K, with_bias, inject_8e4) — covers Split-K>1 (N_mlp=512), Split-K=1 (N_mlp=11008), odd N_mlp=37, prefill M=96/256
            (1, 37, 128, True, False),
            (1, 512, 4096, True, True),
            (8, 11008, 4096, False, True),
            (32, 11008, 4096, True, True),
            (96, 512, 1024, False, False),
            (256, 512, 1024, True, True),
        ]
        for m_rows, n_mlp, k_cols, use_bias, inject_8e4 in configs:
            wg = torch.randn(n_mlp, k_cols, device="cuda", dtype=torch.bfloat16) * (1.0 / math.sqrt(k_cols) if False else 1.0 / 64.0)
            wu = torch.randn(n_mlp, k_cols, device="cuda", dtype=torch.bfloat16) * (1.0 / 64.0)
            bg = torch.randn(n_mlp, device="cuda", dtype=torch.bfloat16) * 0.05 if use_bias else None
            bu = torch.randn(n_mlp, device="cuda", dtype=torch.bfloat16) * 0.05 if use_bias else None

            x = torch.randn(m_rows, k_cols, device="cuda", dtype=torch.bfloat16)
            if inject_8e4:
                x[:, :8] = 8.0e4
                if k_cols > 64:
                    x[:, 32:40] = -8.0e4

            for fmt in ("mxfp4", "nvfp4"):
                packed_sw = prepack_mxfp4_fused_weights(
                    [wg, wu], biases=[bg, bu] if use_bias else None, fmt=fmt, fuse_swiglu=True
                )
                if fmt == "mxfp4":
                    w_inter_ref = dequant_mxfp4_ref(packed_sw.w_fp4, packed_sw.scale_w, k_dim=k_cols)
                else:
                    assert packed_sw.global_scale is not None
                    w_inter_ref = dequant_nvfp4_ref(
                        packed_sw.w_fp4, packed_sw.scale_w, packed_sw.global_scale, k_dim=k_cols
                    )
                wg_ref = w_inter_ref[0::2]
                wu_ref = w_inter_ref[1::2]
                g_ref = F.linear(x.float(), wg_ref, bg.float() if bg is not None else None)
                u_ref = F.linear(x.float(), wu_ref, bu.float() if bu is not None else None)
                swiglu_ref = F.silu(g_ref) * u_ref

                for mode, tol in (("hmma", 5e-3), ("imma", 0.035)):
                    y_sw = turing_mxfp4_fused_linear(x, packed_sw, mode=mode, out_dtype="bf16")
                    assert isinstance(y_sw, torch.Tensor)
                    self.assertEqual(y_sw.shape, (m_rows, n_mlp))
                    par = compute_parity(y_sw, swiglu_ref)
                    self.assertEqual(par.non_finite, 0, f"Non-finite in SwiGLU {(m_rows, n_mlp, k_cols, fmt, mode)}")
                    self.assertLess(
                        par.rel_frob, tol, f"High rel_frob={par.rel_frob} on {(m_rows, n_mlp, k_cols, fmt, mode)}"
                    )

        # Wide >65,536 total rows check on fuse_swiglu=True: N_mlp = 40320 -> N_total = 80640
        x_w = torch.randn(1, 512, device="cuda", dtype=torch.bfloat16)
        wg_w = torch.randn(40320, 512, device="cuda", dtype=torch.bfloat16) * (1.0 / 32.0)
        wu_w = torch.randn(40320, 512, device="cuda", dtype=torch.bfloat16) * (1.0 / 32.0)
        mod_w = FusedMXFP4Linear.from_weights([wg_w, wu_w], fmt="mxfp4", mode="imma", fuse_swiglu=True)
        out_w = mod_w(x_w, out_dtype="bf16")
        assert isinstance(out_w, torch.Tensor)
        self.assertEqual(out_w.shape, (1, 40320))
        self.assertEqual(int((~torch.isfinite(out_w.float())).sum().item()), 0)

    def test_moe_layouts_activations_skipped_slots_and_outliers(self) -> None:
        torch.manual_seed(20261130)
        e_cnt, top_k, k_dim, n_inter = 16, 4, 128, 96
        w_gate = torch.randn(e_cnt, n_inter, k_dim, device="cuda", dtype=torch.bfloat16) * (1.0 / 16.0)
        w_up = torch.randn(e_cnt, n_inter, k_dim, device="cuda", dtype=torch.bfloat16) * (1.0 / 16.0)
        w2_raw = torch.randn(e_cnt, k_dim, n_inter, device="cuda", dtype=torch.bfloat16) * (1.0 / 16.0)

        w13_inter = torch.stack((w_gate, w_up), dim=2).reshape(e_cnt, 2 * n_inter, k_dim).contiguous()
        w13_split = torch.cat((w_gate, w_up), dim=1).contiguous()

        def pack_3d_nv(w3: torch.Tensor):
            fp4s, scs, gss = [], [], []
            for e in range(w3.shape[0]):
                p = pack_nvfp4(w3[e])
                fp4s.append(p.w_fp4)
                scs.append(p.scale_e4m3)
                gss.append(p.global_scale)
            return torch.stack(fp4s), torch.stack(scs), torch.stack(gss)

        def pack_3d_mx(w3: torch.Tensor):
            fp4s, scs = [], []
            for e in range(w3.shape[0]):
                p = pack_mxfp4(w3[e])
                fp4s.append(p.w_fp4)
                scs.append(p.scale_e8m0)
            return torch.stack(fp4s), torch.stack(scs)

        nv_w13_inter, nv_s13_inter, nv_gs13 = pack_3d_nv(w13_inter)
        nv_w13_split, nv_s13_split, _ = pack_3d_nv(w13_split)
        # Note: pack_nvfp4 computes per-expert global_scale, which is identical between row permutations!
        nv_w2, nv_s2, nv_gs2 = pack_3d_nv(w2_raw)

        mx_w13_inter, mx_s13_inter = pack_3d_mx(w13_inter)
        mx_w13_split, mx_s13_split = pack_3d_mx(w13_split)
        mx_w2, mx_s2 = pack_3d_mx(w2_raw)

        act_cases = [
            ("swiglu", 0.0, 0.0, 1.702, 7.0),
            ("softcapped_swiglu", 4.0, 25.0, 1.702, 7.0),
            ("clamped_swiglu", 0.0, 0.0, 1.702, 7.0),
        ]

        for m_rows in (1, 2, 4, 8, 16, 33, 128, 512):
            x = torch.randn(m_rows, k_dim, device="cuda", dtype=torch.bfloat16)
            if m_rows in (4, 33, 128):
                # Inject +-8e4 BF16 adversarial outliers
                x[:, :8] = 8.0e4
                x[:, 16:24] = -8.0e4

            topk_ids = torch.randint(0, e_cnt, (m_rows, top_k), device="cuda", dtype=torch.int64)
            # Inject skipped slots (-1 and E)
            topk_ids[0, -1] = -1
            if m_rows > 1:
                topk_ids[1, 0] = e_cnt
            if m_rows == 33:
                topk_ids[17, :] = -1  # Entire token skipped -> exact 0.0 row

            topk_weights = torch.softmax(torch.randn(m_rows, top_k, device="cuda", dtype=torch.float32), dim=-1)

            for layout in ("interleaved", "split"):
                nv_w13 = nv_w13_inter if layout == "interleaved" else nv_w13_split
                nv_s13 = nv_s13_inter if layout == "interleaved" else nv_s13_split
                mx_w13 = mx_w13_inter if layout == "interleaved" else mx_w13_split
                mx_s13 = mx_s13_inter if layout == "interleaved" else mx_s13_split

                for act_name, g_sc, u_sc, alpha, limit in act_cases:
                    ref_nv = _fp32_moe_ref(
                        x,
                        nv_w13,
                        nv_s13,
                        nv_gs13,
                        nv_w2,
                        nv_s2,
                        nv_gs2,
                        topk_ids,
                        topk_weights,
                        fmt="nvfp4",
                        gate_up_layout=layout,
                        activation=act_name,
                        gate_softcap=g_sc,
                        up_softcap=u_sc,
                        swiglu_alpha=alpha,
                        swiglu_limit=limit,
                    )
                    ref_mx = _fp32_moe_ref(
                        x,
                        mx_w13,
                        mx_s13,
                        None,
                        mx_w2,
                        mx_s2,
                        None,
                        topk_ids,
                        topk_weights,
                        fmt="mxfp4",
                        gate_up_layout=layout,
                        activation=act_name,
                        gate_softcap=g_sc,
                        up_softcap=u_sc,
                        swiglu_alpha=alpha,
                        swiglu_limit=limit,
                    )

                    modes_to_test = ("auto", "gemv", "hmma", "imma") if m_rows <= 33 else ("auto", "hmma", "imma")
                    for mode in modes_to_test:
                        min_cos = 0.998 if mode == "imma" else 0.9999
                        ids_arg = topk_ids.to(torch.int32) if mode == "hmma" else topk_ids
                        wts_arg = topk_weights.to(torch.bfloat16) if mode == "gemv" and m_rows == 2 else topk_weights
                        ref_nv_cur = (
                            ref_nv
                            if wts_arg.dtype == torch.float32
                            else _fp32_moe_ref(
                                x,
                                nv_w13,
                                nv_s13,
                                nv_gs13,
                                nv_w2,
                                nv_s2,
                                nv_gs2,
                                ids_arg,
                                wts_arg,
                                fmt="nvfp4",
                                gate_up_layout=layout,
                                activation=act_name,
                                gate_softcap=g_sc,
                                up_softcap=u_sc,
                                swiglu_alpha=alpha,
                                swiglu_limit=limit,
                            )
                        )
                        y_nv = turing_nvfp4_moe(
                            x,
                            nv_w13,
                            nv_s13,
                            nv_gs13,
                            nv_w2,
                            nv_s2,
                            nv_gs2,
                            ids_arg,
                            wts_arg,
                            gate_up_layout=layout,
                            activation=act_name,
                            gate_softcap=g_sc,
                            up_softcap=u_sc,
                            swiglu_alpha=alpha,
                            swiglu_limit=limit,
                            mode=mode,
                        )
                        self.assertEqual(y_nv.shape, (m_rows, k_dim))
                        self.assertEqual(y_nv.dtype, x.dtype)
                        self.assertEqual(int((~torch.isfinite(y_nv.float())).sum().item()), 0)
                        cos_nv = _cosine_sim(y_nv, ref_nv_cur)
                        self.assertGreaterEqual(
                            cos_nv,
                            min_cos,
                            f"NVFP4 MoE cos={cos_nv:.6f} < {min_cos} on M={m_rows} {layout} {act_name} {mode}",
                        )
                        if m_rows == 33:
                            self.assertEqual(float(y_nv[17].float().abs().max().item()), 0.0)

                        y_mx = turing_mxfp4_moe(
                            x,
                            mx_w13,
                            mx_s13,
                            mx_w2,
                            mx_s2,
                            ids_arg,
                            topk_weights,
                            gate_up_layout=layout,
                            activation=act_name,
                            gate_softcap=g_sc,
                            up_softcap=u_sc,
                            swiglu_alpha=alpha,
                            swiglu_limit=limit,
                            mode=mode,
                        )
                        self.assertEqual(int((~torch.isfinite(y_mx.float())).sum().item()), 0)
                        cos_mx = _cosine_sim(y_mx, ref_mx)
                        self.assertGreaterEqual(
                            cos_mx,
                            min_cos,
                            f"MXFP4 MoE cos={cos_mx:.6f} < {min_cos} on M={m_rows} {layout} {act_name} {mode}",
                        )

    def test_moe_production_inkling2_and_128expert_mxfp4_and_zero_sync(self) -> None:
        torch.manual_seed(404)
        # 1. Exact Inkling-2-Mini NVFP4 MoE shape: (E=128, top_k=8, K=2304, N_inter=1152)
        e_ink, topk_ink, k_ink, n_ink = 128, 8, 2304, 1152
        w13_fp4_ink = torch.randint(0, 256, (e_ink, 2 * n_ink, k_ink // 2), device="cuda", dtype=torch.uint8)
        s13_u8_ink = torch.randint(40, 72, (e_ink, 2 * n_ink, k_ink // 16), device="cuda", dtype=torch.uint8)
        s13_ink = s13_u8_ink.view(torch.float8_e4m3fn)
        gs13_ink = torch.full((e_ink,), 1.0 / 256.0, device="cuda", dtype=torch.float32)

        w2_fp4_ink = torch.randint(0, 256, (e_ink, k_ink, n_ink // 2), device="cuda", dtype=torch.uint8)
        s2_u8_ink = torch.randint(40, 72, (e_ink, k_ink, n_ink // 16), device="cuda", dtype=torch.uint8)
        s2_ink = s2_u8_ink.view(torch.float8_e4m3fn)
        gs2_ink = torch.full((e_ink,), 1.0 / 256.0, device="cuda", dtype=torch.float32)

        for m_rows in (1, 2, 4, 8, 16, 33, 128, 512):
            x = torch.randn(m_rows, k_ink, device="cuda", dtype=torch.bfloat16)
            if m_rows in (1, 33):
                x[:, :16] = 8.0e4
                x[:, 32:48] = -8.0e4
            ids = torch.randint(0, e_ink, (m_rows, topk_ink), device="cuda", dtype=torch.int32)
            ids[0, -1] = e_ink  # Inkling-2-Mini skipped expert convention (e == num_experts)
            wts = torch.softmax(torch.randn(m_rows, topk_ink, device="cuda", dtype=torch.float32), dim=-1)

            ref = _fp32_moe_ref(
                x,
                w13_fp4_ink,
                s13_ink,
                gs13_ink,
                w2_fp4_ink,
                s2_ink,
                gs2_ink,
                ids,
                wts,
                fmt="nvfp4",
                gate_up_layout="interleaved",
                activation="softcapped_swiglu",
                gate_softcap=4.0,
                up_softcap=25.0,
            )
            modes = ("auto", "gemv", "hmma", "imma") if m_rows <= 16 else ("auto", "hmma", "imma")
            for mode in modes:
                y = turing_nvfp4_moe(
                    x,
                    w13_fp4_ink,
                    s13_ink,
                    gs13_ink,
                    w2_fp4_ink,
                    s2_ink,
                    gs2_ink,
                    ids,
                    wts,
                    gate_up_layout="interleaved",
                    activation="softcapped_swiglu",
                    gate_softcap=4.0,
                    up_softcap=25.0,
                    mode=mode,
                )
                self.assertEqual(int((~torch.isfinite(y.float())).sum().item()), 0)
                min_cos = 0.998 if mode == "imma" else 0.9999
                cos = _cosine_sim(y, ref)
                self.assertGreaterEqual(cos, min_cos, f"Inkling-2-Mini M={m_rows} mode={mode} cos={cos:.6f}")

        # Verify strict zero CPU-GPU synchronization under sync_debug_mode("error")
        _ = load_extension()
        x_sync = torch.randn(2, 16, k_ink, device="cuda", dtype=torch.bfloat16)
        ids_sync = torch.randint(0, e_ink, (2, 16, topk_ink), device="cuda", dtype=torch.int64)
        wts_sync = torch.softmax(torch.randn(2, 16, topk_ink, device="cuda", dtype=torch.float32), dim=-1)
        prev_sync_mode = torch.cuda.get_sync_debug_mode()
        torch.cuda.synchronize()
        try:
            torch.cuda.set_sync_debug_mode("error")
            for mode in ("auto", "gemv", "hmma", "imma"):
                y_s = turing_nvfp4_moe(
                    x_sync,
                    w13_fp4_ink,
                    s13_ink,
                    gs13_ink,
                    w2_fp4_ink,
                    s2_ink,
                    gs2_ink,
                    ids_sync,
                    wts_sync,
                    activation="softcapped_swiglu",
                    gate_softcap=4.0,
                    up_softcap=25.0,
                    mode=mode,
                )
                self.assertEqual(y_s.shape, (2, 16, k_ink))
        finally:
            torch.cuda.set_sync_debug_mode(prev_sync_mode)

        del w13_fp4_ink, s13_u8_ink, s13_ink, w2_fp4_ink, s2_u8_ink, s2_ink
        torch.cuda.empty_cache()

        # 2. Exact 128-expert OCP MXFP4 MoE shape: (E=128, top_k=4, K=2880, N_inter=2880)
        e_mx, topk_mx, k_mx, n_mx = 128, 4, 2880, 2880
        w13_fp4_mx = torch.randint(0, 256, (e_mx, 2 * n_mx, k_mx // 2), device="cuda", dtype=torch.uint8)
        s13_mx = torch.randint(118, 125, (e_mx, 2 * n_mx, k_mx // 32), device="cuda", dtype=torch.uint8)
        w2_fp4_mx = torch.randint(0, 256, (e_mx, k_mx, n_mx // 2), device="cuda", dtype=torch.uint8)
        s2_mx = torch.randint(118, 125, (e_mx, k_mx, n_mx // 32), device="cuda", dtype=torch.uint8)

        for m_rows in (1, 2, 4, 8, 16, 33, 128, 512):
            x = torch.randn(m_rows, k_mx, device="cuda", dtype=torch.bfloat16)
            if m_rows in (4, 128):
                x[:, :16] = 8.0e4
                x[:, 32:48] = -8.0e4
            ids = torch.randint(0, e_mx, (m_rows, topk_mx), device="cuda", dtype=torch.int32)
            ids[0, -1] = -1
            wts = torch.softmax(torch.randn(m_rows, topk_mx, device="cuda", dtype=torch.float32), dim=-1)

            ref = _fp32_moe_ref(
                x,
                w13_fp4_mx,
                s13_mx,
                None,
                w2_fp4_mx,
                s2_mx,
                None,
                ids,
                wts,
                fmt="mxfp4",
                gate_up_layout="split",
                activation="clamped_swiglu",
                swiglu_alpha=1.702,
                swiglu_limit=7.0,
            )
            modes = ("auto", "gemv", "hmma", "imma") if m_rows <= 16 else ("auto", "hmma", "imma")
            for mode in modes:
                prev_mode = torch.cuda.get_sync_debug_mode()
                torch.cuda.synchronize()
                try:
                    if m_rows in (1, 128):
                        torch.cuda.set_sync_debug_mode("error")
                    y = turing_mxfp4_moe(
                        x,
                        w13_fp4_mx,
                        s13_mx,
                        w2_fp4_mx,
                        s2_mx,
                        ids,
                        wts,
                        gate_up_layout="split",
                        activation="clamped_swiglu",
                        swiglu_alpha=1.702,
                        swiglu_limit=7.0,
                        mode=mode,
                    )
                finally:
                    torch.cuda.set_sync_debug_mode(prev_mode)
                self.assertEqual(int((~torch.isfinite(y.float())).sum().item()), 0)
                min_cos = 0.998 if mode == "imma" else 0.9999
                cos = _cosine_sim(y, ref)
                self.assertGreaterEqual(cos, min_cos, f"128-expert MXFP4 M={m_rows} mode={mode} cos={cos:.6f}")

        del w13_fp4_mx, s13_mx, w2_fp4_mx, s2_mx
        torch.cuda.empty_cache()

    def test_mxfp4_moe_expert_biases_and_tp2_gating(self) -> None:
        torch.manual_seed(20261130)
        num_experts, k_dim, n_inter, top_k = 16, 256, 128, 4
        w13_raw = torch.randn(num_experts, 2 * n_inter, k_dim, device="cuda", dtype=torch.bfloat16) * 0.25
        w2_raw = torch.randn(num_experts, k_dim, n_inter, device="cuda", dtype=torch.bfloat16) * 0.25
        b13 = torch.randn(num_experts, 2 * n_inter, device="cuda", dtype=torch.bfloat16) * 0.8
        b2 = torch.randn(num_experts, k_dim, device="cuda", dtype=torch.bfloat16) * 0.8

        w13_fp4, s13 = pack_mxfp4(w13_raw.reshape(-1, k_dim))
        w13_fp4 = w13_fp4.view(num_experts, 2 * n_inter, -1)
        s13 = s13.view(num_experts, 2 * n_inter, -1)

        w2_fp4, s2 = pack_mxfp4(w2_raw.reshape(-1, n_inter))
        w2_fp4 = w2_fp4.view(num_experts, k_dim, -1)
        s2 = s2.view(num_experts, k_dim, -1)

        for m_rows in (1, 4, 48):
            x = torch.randn(m_rows, k_dim, device="cuda", dtype=torch.bfloat16)
            logits = torch.randn(m_rows, num_experts, device="cuda", dtype=torch.float32)
            top_v, ids = torch.topk(logits, top_k, dim=-1)
            wts = torch.softmax(top_v, dim=-1).to(torch.bfloat16)

            # Exact FP32 reference with w13_bias & w2_bias
            ref = torch.zeros((m_rows, k_dim), device="cuda", dtype=torch.float32)
            for e in range(num_experts):
                tok_i, slot_i = torch.where(ids == e)
                if tok_i.numel() == 0:
                    continue
                w13_deq = dequant_mxfp4_ref(w13_fp4[e], s13[e], k_dim=k_dim, out_dtype=torch.float32)
                w2_deq = dequant_mxfp4_ref(w2_fp4[e], s2[e], k_dim=n_inter, out_dtype=torch.float32)
                pre = x[tok_i].float() @ w13_deq.t() + b13[e].float()
                h = _moe_activation_ref(pre[:, 0::2], pre[:, 1::2], "clamped_swiglu", swiglu_alpha=1.702, swiglu_limit=7.0)
                out_e = (h @ w2_deq.t() + b2[e].float()) * wts[tok_i, slot_i].float().unsqueeze(-1)
                ref.index_add_(0, tok_i, out_e)

            modes = ("gemv", "gemv_opt_a", "gemv_opt_b_atomic", "hmma", "imma") if m_rows <= 16 else ("hmma", "imma")
            for mode in modes:
                y = turing_mxfp4_moe(
                    x, w13_fp4, s13, w2_fp4, s2, ids, wts,
                    w13_bias=b13, w2_bias=b2, apply_w2_bias=True,
                    gate_up_layout="interleaved", activation="clamped_swiglu",
                    swiglu_alpha=1.702, swiglu_limit=7.0, mode=mode, out_dtype="fp32",
                )
                min_cos = 0.9985 if mode == "imma" else 0.99999
                self.assertGreaterEqual(_cosine_sim(y, ref), min_cos, f"M={m_rows} mode={mode}")

            # Verify TP=2 sharding (N_inter split in half, apply_w2_bias=(rank == 0))
            half_n = n_inter // 2
            y0 = turing_mxfp4_moe(
                x, w13_fp4[:, : 2 * half_n, :], s13[:, : 2 * half_n, :],
                w2_fp4[:, :, : half_n // 2].contiguous(), s2[:, :, : half_n // 32].contiguous(),
                ids, wts,
                w13_bias=b13[:, : 2 * half_n], w2_bias=b2, apply_w2_bias=True,
                gate_up_layout="interleaved", activation="clamped_swiglu",
                swiglu_alpha=1.702, swiglu_limit=7.0, mode="auto", out_dtype="fp32",
            )
            y1 = turing_mxfp4_moe(
                x, w13_fp4[:, 2 * half_n :, :], s13[:, 2 * half_n :, :],
                w2_fp4[:, :, half_n // 2 :].contiguous(), s2[:, :, half_n // 32 :].contiguous(),
                ids, wts,
                w13_bias=b13[:, 2 * half_n :], w2_bias=b2, apply_w2_bias=False,
                gate_up_layout="interleaved", activation="clamped_swiglu",
                swiglu_alpha=1.702, swiglu_limit=7.0, mode="auto", out_dtype="fp32",
            )
            self.assertGreaterEqual(_cosine_sim(y0 + y1, ref), 0.99999, f"TP=2 sum M={m_rows}")


if __name__ == "__main__":
    unittest.main()
