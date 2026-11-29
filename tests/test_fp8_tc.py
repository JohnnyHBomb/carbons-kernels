"""SASS audit, quantization, and adversarial SM 7.5 parity tests for carbons_kernels.fp8_tc."""

from __future__ import annotations

import shutil
import unittest

import torch
import torch.nn as nn

from carbons_kernels.common.bench_harness import compute_parity
from carbons_kernels.common.sass_audit import audit_so_file, find_cuobjdump
from carbons_kernels.fp8_tc import (
    TuringFP8FrozenLinearFunction,
    TuringFP8Linear,
    concat_fp8_linear_weights,
    load_extension,
    quantize_fp8_block128,
    quantize_fp8_per_channel,
    quantize_fp8_per_tensor,
    turing_fp8_block128_gemm,
    turing_fp8_gate_up_swiglu_pack_prepacked_x,
    turing_fp8_gemm,
    turing_fp8_linear_prepacked_x,
    turing_fp8_qkv_prepacked_x,
    unpack_fp8_to_fp16,
)


def _has_nvcc_and_cuobjdump() -> bool:
    has_nvcc = shutil.which("nvcc") is not None or shutil.which("/opt/cuda/bin/nvcc") is not None
    try:
        find_cuobjdump()
        has_objdump = True
    except FileNotFoundError:
        has_objdump = False
    return has_nvcc and has_objdump


def _ref_fp8_outer_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    scale_a: torch.Tensor | float | None = None,
    scale_b: torch.Tensor | float | None = None,
    bias: torch.Tensor | None = None,
    transpose_b: bool = False,
) -> torch.Tensor:
    a_f = a.float()
    b_f = b.float()
    if transpose_b:
        b_f = b_f.t()
    if scale_a is not None:
        if isinstance(scale_a, (int, float)):
            a_f = a_f * float(scale_a)
        elif scale_a.numel() == 1:
            a_f = a_f * scale_a.float().reshape(1, 1)
        else:
            a_f = a_f * scale_a.float().reshape(-1, 1)
    if scale_b is not None:
        if isinstance(scale_b, (int, float)):
            b_f = b_f * float(scale_b)
        elif scale_b.numel() == 1:
            b_f = b_f * scale_b.float().reshape(1, 1)
        else:
            b_f = b_f * scale_b.float().reshape(1, -1)
    out = a_f @ b_f
    if bias is not None:
        out = out + bias.float().reshape(1, -1)
    return out


def _expand_block128_2d(scale: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    s = scale.float()
    if s.shape[0] < rows:
        s = s.repeat_interleave(128, dim=0)[:rows, :]
    if s.shape[1] < cols:
        s = s.repeat_interleave(128, dim=1)[:, :cols]
    return s


def _ref_fp8_block128_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    scale_a: torch.Tensor | float | None,
    scale_b: torch.Tensor,
    bias: torch.Tensor | None = None,
    transpose_b: bool = False,
) -> torch.Tensor:
    m, k = a.shape
    a_f = a.float()
    if scale_a is not None:
        if isinstance(scale_a, (int, float)):
            a_f = a_f * float(scale_a)
        elif scale_a.numel() == 1 and not (m == 1 and ((k + 127) // 128) == 1 and scale_a.dim() == 2):
            a_f = a_f * scale_a.float().reshape(1, 1)
        elif scale_a.dim() == 1 or scale_a.shape == (m, 1):
            a_f = a_f * scale_a.float().reshape(m, 1)
        else:
            a_f = a_f * _expand_block128_2d(scale_a, m, k)

    if transpose_b:
        n = b.shape[0]
        b_deq_nk = b.float() * _expand_block128_2d(scale_b, n, k)
        out = a_f @ b_deq_nk.t()
    else:
        n = b.shape[1]
        b_deq_kn = b.float() * _expand_block128_2d(scale_b, k, n)
        out = a_f @ b_deq_kn

    if bias is not None:
        out = out + bias.float().reshape(1, n)
    return out


class TestFP8CpuAndSass(unittest.TestCase):
    def test_public_exports(self) -> None:
        self.assertTrue(callable(load_extension))
        self.assertTrue(callable(turing_fp8_gemm))
        self.assertTrue(callable(turing_fp8_block128_gemm))
        self.assertTrue(callable(turing_fp8_linear_prepacked_x))
        self.assertTrue(callable(concat_fp8_linear_weights))
        self.assertTrue(callable(turing_fp8_qkv_prepacked_x))
        self.assertTrue(callable(turing_fp8_gate_up_swiglu_pack_prepacked_x))
        self.assertTrue(issubclass(TuringFP8Linear, nn.Module))
        self.assertTrue(issubclass(TuringFP8FrozenLinearFunction, torch.autograd.Function))

    def test_cpu_quantization_helpers(self) -> None:
        torch.manual_seed(0)
        for dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            x = torch.randn(37, 259, dtype=torch.float32) * 12.5
            q_t, s_t = quantize_fp8_per_tensor(x, fp8_dtype=dtype)
            self.assertEqual(q_t.dtype, dtype)
            self.assertEqual(q_t.shape, (37, 259))
            self.assertEqual(s_t.shape, (1,))
            self.assertEqual(int((~torch.isfinite(q_t.float())).sum().item()), 0)

            q_c, s_c = quantize_fp8_per_channel(x, fp8_dtype=dtype, dim=1)
            self.assertEqual(q_c.shape, (37, 259))
            self.assertEqual(s_c.shape, (37,))

            q_b1, s_b1 = quantize_fp8_block128(x, fp8_dtype=dtype, block_m=1, block_k=128)
            self.assertEqual(q_b1.shape, (37, 259))
            self.assertEqual(s_b1.shape, (37, 3))

            q_b2, s_b2 = quantize_fp8_block128(x, fp8_dtype=dtype, block_m=128, block_k=128)
            self.assertEqual(q_b2.shape, (37, 259))
            self.assertEqual(s_b2.shape, (1, 3))

            # Zero-tensor safety (must produce finite non-NaN zeros)
            zeros = torch.zeros(16, 130, dtype=torch.float32)
            qz, sz = quantize_fp8_block128(zeros, fp8_dtype=dtype, block_m=128, block_k=128)
            self.assertEqual(int((~torch.isfinite(qz.float())).sum().item()), 0)
            self.assertEqual(float(qz.float().abs().max().item()), 0.0)
            self.assertTrue(torch.all(sz > 0))

    @unittest.skipUnless(_has_nvcc_and_cuobjdump(), "nvcc and cuobjdump required for SASS audit")
    def test_sm75_sass_audit_zero_spills(self) -> None:
        ext = load_extension()
        so_path = None
        from pathlib import Path
        import carbons_kernels.fp8_tc.turing_fp8_tc as mod

        so_candidates = sorted((Path(mod.__file__).resolve().parent / "build-ext").glob("*.so"))
        self.assertEqual(len(so_candidates), 1, f"Expected compiled .so for {ext}")
        so_path = so_candidates[0]
        audit = audit_so_file(so_path)
        self.assertGreater(audit.hmma_1688_f32, 0, audit.format_report())
        self.assertGreater(audit.ldsm, 0, audit.format_report())
        self.assertGreater(audit.ldg_128, 0, audit.format_report())
        self.assertGreater(audit.sts_128, 0, audit.format_report())
        self.assertEqual(audit.stl_spills, 0, f"Unexpected STL spills:\n{audit.format_report()}")
        self.assertEqual(audit.ldl_spills, 0, f"Unexpected LDL spills:\n{audit.format_report()}")


@unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU required for live SM 7.5 parity tests")
class TestFP8GpuParity(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)
        self.device = torch.device("cuda")

    def test_exhaustive_256_byte_unpack_e4m3_and_e5m2(self) -> None:
        for length in (256, 259):
            raw = (torch.arange(length, device=self.device, dtype=torch.int32) & 0xFF).to(torch.uint8)
            for fp8_dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
                x_fp8 = raw.view(fp8_dtype)
                ref_fp16 = x_fp8.to(torch.float16)
                got_fp16 = unpack_fp8_to_fp16(x_fp8)
                self.assertEqual(got_fp16.dtype, torch.float16)
                self.assertTrue(torch.equal(torch.isnan(got_fp16), torch.isnan(ref_fp16)))
                non_nan = ~torch.isnan(ref_fp16)
                self.assertTrue(
                    torch.equal(got_fp16[non_nan].view(torch.int16), ref_fp16[non_nan].view(torch.int16)),
                    f"Bit mismatch in {fp8_dtype} unpack for length={length}",
                )

    def test_w8a8_outer_modes_e4m3_and_e5m2(self) -> None:
        shapes = [(1, 256, 256), (8, 512, 512), (32, 384, 512), (128, 256, 384), (256, 512, 256)]
        dtype_pairs = [
            (torch.float8_e4m3fn, torch.float8_e4m3fn),
            (torch.float8_e5m2, torch.float8_e5m2),
            (torch.float8_e4m3fn, torch.float8_e5m2),
            (torch.float8_e5m2, torch.float8_e4m3fn),
        ]
        for m, n, k in shapes:
            for a_dt, b_dt in dtype_pairs:
                a_src = torch.randn(m, k, device=self.device)
                b_nt_src = torch.randn(n, k, device=self.device)
                a_q, s_a = quantize_fp8_per_channel(a_src, fp8_dtype=a_dt, dim=1)
                b_nt_q, s_b = quantize_fp8_per_channel(b_nt_src, fp8_dtype=b_dt, dim=1)
                bias = torch.randn(n, device=self.device, dtype=torch.float32) * 0.25

                ref_nt = _ref_fp8_outer_gemm(a_q, b_nt_q, s_a, s_b, bias=bias, transpose_b=True)
                for mode in ("fused", "cublas", "auto"):
                    out_f32 = turing_fp8_gemm(
                        a_q, b_nt_q, s_a, s_b, bias=bias, transpose_b=True, mode=mode, out_dtype="fp32"
                    )
                    pm = compute_parity(out_f32, ref_nt)
                    self.assertEqual(pm.non_finite, 0)
                    self.assertLess(pm.rel_frob, 1e-5, f"shape={(m,n,k)} {a_dt}x{b_dt} mode={mode} {pm}")

                # Also verify transpose_b=False (NN) and BF16/FP16 outputs
                b_nn_q = b_nt_q.t().contiguous()
                ref_nn = _ref_fp8_outer_gemm(a_q, b_nn_q, s_a, s_b, bias=bias, transpose_b=False)
                for mode in ("fused", "cublas"):
                    out_nn = turing_fp8_gemm(
                        a_q, b_nn_q, s_a, s_b, bias=bias, transpose_b=False, mode=mode, out_dtype="fp32"
                    )
                    pm_nn = compute_parity(out_nn, ref_nn)
                    self.assertEqual(pm_nn.non_finite, 0)
                    self.assertLess(pm_nn.rel_frob, 1e-5, f"NN shape={(m,n,k)} mode={mode} {pm_nn}")

                out_bf16 = turing_fp8_gemm(
                    a_q, b_nt_q, s_a, s_b, bias=bias, transpose_b=True, mode="fused", out_dtype="bf16"
                )
                self.assertEqual(out_bf16.dtype, torch.bfloat16)
                self.assertLess(compute_parity(out_bf16, ref_nt).rel_frob, 5e-3)

                out_fp16 = turing_fp8_gemm(
                    a_q, b_nt_q, s_a, s_b, bias=bias, transpose_b=True, mode="fused", out_dtype="fp16"
                )
                self.assertEqual(out_fp16.dtype, torch.float16)
                self.assertLess(compute_parity(out_fp16, ref_nt).rel_frob, 2e-3)

    def test_w8a16_fp16_and_bf16_decode_and_prefill(self) -> None:
        shapes = [(1, 2880, 2880), (4, 1024, 2048), (16, 1536, 1536), (32, 2048, 2048), (256, 1024, 1024)]
        for m, n, k in shapes:
            for a_dt in (torch.float16, torch.bfloat16):
                for b_dt in (torch.float8_e4m3fn, torch.float8_e5m2):
                    a = torch.randn(m, k, device=self.device, dtype=a_dt)
                    b_q, s_b = quantize_fp8_per_channel(torch.randn(n, k, device=self.device), fp8_dtype=b_dt, dim=1)
                    ref = _ref_fp8_outer_gemm(a, b_q, None, s_b, transpose_b=True)
                    for mode in ("fused", "cublas"):
                        out = turing_fp8_gemm(a, b_q, None, s_b, transpose_b=True, mode=mode, out_dtype="fp32")
                        pm = compute_parity(out, ref)
                        self.assertEqual(pm.non_finite, 0)
                        self.assertLess(pm.rel_frob, 1e-5, f"W8A16 {(m,n,k)} {a_dt}x{b_dt} {mode}: {pm}")

    def test_adversarial_subnormals_outliers_and_extreme_scales(self) -> None:
        # 1. Pure FP8 subnormal matrices (must NOT flush to zero!)
        for fp8_dtype, max_sub in ((torch.float8_e4m3fn, 7), (torch.float8_e5m2, 3)):
            a_bytes = torch.randint(1, max_sub + 1, (33, 129), device=self.device, dtype=torch.uint8)
            b_bytes = torch.randint(1, max_sub + 1, (65, 129), device=self.device, dtype=torch.uint8)
            # Flip random signs
            a_bytes = a_bytes | (torch.randint(0, 2, a_bytes.shape, device=self.device, dtype=torch.uint8) << 7)
            b_bytes = b_bytes | (torch.randint(0, 2, b_bytes.shape, device=self.device, dtype=torch.uint8) << 7)
            a_sub = a_bytes.view(fp8_dtype)
            b_sub = b_bytes.view(fp8_dtype)
            ref = _ref_fp8_outer_gemm(a_sub, b_sub, 1.0, 1.0, transpose_b=True)
            self.assertGreater(float(ref.abs().max().item()), 0.0)
            for mode in ("fused", "cublas"):
                out = turing_fp8_gemm(a_sub, b_sub, 1.0, 1.0, transpose_b=True, mode=mode, out_dtype="fp32")
                pm = compute_parity(out, ref)
                self.assertEqual(pm.non_finite, 0)
                self.assertLess(pm.rel_frob, 1e-6, f"Subnormal {fp8_dtype} {mode}: {pm}")

        # 2. Extreme large & tiny scales (1e14 product exceeds FP16 max 65504 by >1e9x; 1e-16 underflows FP16!)
        a_q, _ = quantize_fp8_per_tensor(torch.randn(29, 193, device=self.device))
        b_q, _ = quantize_fp8_per_tensor(torch.randn(67, 193, device=self.device))
        for sa_val, sb_val in ((1e8, 1e6), (1e-8, 1e-8)):
            sa = torch.full((29,), sa_val, device=self.device, dtype=torch.float32)
            sb = torch.full((67,), sb_val, device=self.device, dtype=torch.float32)
            ref = _ref_fp8_outer_gemm(a_q, b_q, sa, sb, transpose_b=True)
            for mode in ("fused", "cublas"):
                out = turing_fp8_gemm(a_q, b_q, sa, sb, transpose_b=True, mode=mode, out_dtype="fp32")
                pm = compute_parity(out, ref)
                self.assertEqual(pm.non_finite, 0)
                self.assertLess(pm.rel_frob, 1e-5, f"Extreme scale {(sa_val, sb_val)} {mode}: {pm}")

        # 3. BF16 extreme activation outliers (1e15 + 1.0 + 1e-15 in same row) x FP8 weights
        x_bf16 = torch.randn(37, 259, device=self.device, dtype=torch.bfloat16)
        x_bf16[:, 0] = torch.tensor(1e15, dtype=torch.bfloat16)
        x_bf16[:, 64] = torch.tensor(1e-15, dtype=torch.bfloat16)
        w_q, s_w = quantize_fp8_per_channel(torch.randn(71, 259, device=self.device), dim=1)
        ref_outlier = _ref_fp8_outer_gemm(x_bf16, w_q, None, s_w, transpose_b=True)
        out_outlier = turing_fp8_gemm(x_bf16, w_q, None, s_w, transpose_b=True, mode="fused", out_dtype="bf16")
        pm_out = compute_parity(out_outlier, ref_outlier)
        self.assertEqual(pm_out.non_finite, 0)
        self.assertLess(pm_out.rel_frob, 5e-3, f"BF16 1e15 outlier W8A16: {pm_out}")

    def test_unaligned_shapes_matrix(self) -> None:
        unaligned = [
            (1, 19, 17),
            (7, 129, 63),
            (13, 255, 127),
            (17, 131, 129),
            (33, 257, 255),
            (65, 193, 300),
            (129, 259, 513),
        ]
        for m, n, k in unaligned:
            for transpose_b in (True, False):
                a_q, s_a = quantize_fp8_per_channel(torch.randn(m, k, device=self.device), dim=1)
                if transpose_b:
                    b_q, s_b = quantize_fp8_per_channel(torch.randn(n, k, device=self.device), dim=1)
                else:
                    b_q, s_b = quantize_fp8_per_channel(torch.randn(k, n, device=self.device), dim=0)
                ref = _ref_fp8_outer_gemm(a_q, b_q, s_a, s_b, transpose_b=transpose_b)
                out = turing_fp8_gemm(a_q, b_q, s_a, s_b, transpose_b=transpose_b, mode="fused", out_dtype="fp32")
                pm = compute_parity(out, ref)
                self.assertEqual(pm.non_finite, 0)
                self.assertLess(pm.rel_frob, 1e-5, f"Unaligned {(m,n,k)} trans_b={transpose_b}: {pm}")

    def test_block128_w8a8_and_w8a16_modes(self) -> None:
        shapes = [(1, 256, 256), (19, 259, 387), (32, 2880, 2880), (140, 384, 512)]
        for m, n, k in shapes:
            for b_block_m in (128, 1):
                for transpose_b in (True, False):
                    # W8A8 1x128 x (128x128 or 1x128)
                    a_raw = torch.randn(m, k, device=self.device)
                    # Inject wide inter-block dynamic range along K
                    if k > 128:
                        a_raw[:, :128] *= 1e4
                        a_raw[:, 128:] *= 1e-3
                    a_q, s_a = quantize_fp8_block128(a_raw, block_m=1, block_k=128)

                    b_nk_raw = torch.randn(n, k, device=self.device)
                    if k > 128:
                        b_nk_raw[:, :128] *= 5e3
                    b_nk_q, s_b_nk = quantize_fp8_block128(b_nk_raw, block_m=b_block_m, block_k=128)
                    b_in = b_nk_q if transpose_b else b_nk_q.t().contiguous()
                    sb_in = s_b_nk if transpose_b else s_b_nk.t().contiguous()
                    bias = torch.randn(n, device=self.device, dtype=torch.float32)

                    ref = _ref_fp8_block128_gemm(a_q, b_in, s_a, sb_in, bias=bias, transpose_b=transpose_b)
                    for mode in ("fused", "cublas"):
                        out = turing_fp8_block128_gemm(
                            a_q, b_in, s_a, sb_in, bias=bias, transpose_b=transpose_b, mode=mode, out_dtype="fp32"
                        )
                        pm = compute_parity(out, ref)
                        self.assertEqual(pm.non_finite, 0)
                        tol = 1e-5 if mode == "fused" else 2e-3
                        self.assertLess(
                            pm.rel_frob,
                            tol,
                            f"block128 W8A8 {(m,n,k)} bm={b_block_m} tb={transpose_b} {mode}: {pm}",
                        )

                    # Also test auto-delegation through turing_fp8_gemm and W8A16 BF16 x block128
                    out_auto = turing_fp8_gemm(
                        a_q, b_in, s_a, sb_in, bias=bias, transpose_b=transpose_b, mode="auto", out_dtype="fp32"
                    )
                    self.assertLess(compute_parity(out_auto, ref).rel_frob, 1e-5)

                    x_bf16 = torch.randn(m, k, device=self.device, dtype=torch.bfloat16)
                    ref_w8a16 = _ref_fp8_block128_gemm(x_bf16, b_in, None, sb_in, transpose_b=transpose_b)
                    out_w8a16 = turing_fp8_block128_gemm(
                        x_bf16, b_in, None, sb_in, transpose_b=transpose_b, mode="fused", out_dtype="fp32"
                    )
                    self.assertLess(compute_parity(out_w8a16, ref_w8a16).rel_frob, 1e-5)

    def test_turing_fp8_linear_module_and_autograd(self) -> None:
        in_f, out_f = 384, 256
        base = nn.Linear(in_f, out_f, bias=True, device=self.device, dtype=torch.bfloat16)

        for gran in ("per_tensor", "per_channel", "block128", "group128"):
            for act_quant in ("none", "per_token", "block128"):
                if act_quant == "block128" and gran not in ("block128", "group128", "per_channel"):
                    continue
                layer = TuringFP8Linear.from_linear(
                    base,
                    fp8_dtype=torch.float8_e4m3fn,
                    scale_granularity=gran,  # type: ignore[arg-type]
                    act_quant=act_quant,  # type: ignore[arg-type]
                    mode="fused",
                )
                # Confirm 1-byte FP8 storage
                self.assertEqual(layer.weight_fp8.element_size(), 1)

                x = torch.randn(2, 17, in_f, device=self.device, dtype=torch.bfloat16, requires_grad=True)
                y = layer(x)
                self.assertEqual(y.shape, (2, 17, out_f))
                self.assertEqual(y.dtype, torch.bfloat16)

                y_ref = torch.nn.functional.linear(x.detach().float(), base.weight.detach().float(), base.bias.detach().float())
                pm_fwd = compute_parity(y, y_ref)
                self.assertEqual(pm_fwd.non_finite, 0)
                # E4M3 quantization has 3 mantissa bits (~3-6% quantization noise vs unquantized BF16)
                self.assertLess(pm_fwd.rel_frob, 0.08, f"Linear fwd gran={gran} act={act_quant}: {pm_fwd}")

                grad_out = torch.randn_like(y)
                y.backward(grad_out)
                self.assertIsNotNone(x.grad)
                self.assertIsNotNone(layer.bias.grad)
                dx_ref = grad_out.float().reshape(-1, out_f) @ base.weight.detach().float()
                pm_bwd = compute_parity(x.grad.reshape(-1, in_f), dx_ref)
                self.assertEqual(pm_bwd.non_finite, 0)
                self.assertLess(pm_bwd.rel_frob, 0.12, f"Linear bwd gran={gran} act={act_quant}: {pm_bwd}")

    def test_above_65536_wide_adaln_and_long_video_shapes(self) -> None:
        # Wide adaLN: M=1, N=80640, K=1024
        x_wide = torch.randn(1, 1024, device=self.device, dtype=torch.bfloat16)
        w_wide_q, sw_wide = quantize_fp8_per_channel(
            torch.randn(80640, 1024, device=self.device, dtype=torch.float32) * (1.0 / 32.0), dim=1
        )
        ref_wide = _ref_fp8_outer_gemm(x_wide, w_wide_q, None, sw_wide, transpose_b=True)
        for mode in ("fused", "cublas"):
            out_w = turing_fp8_gemm(x_wide, w_wide_q, None, sw_wide, transpose_b=True, mode=mode, out_dtype="bf16")
            pm_w = compute_parity(out_w, ref_wide)
            self.assertEqual(pm_w.non_finite, 0)
            self.assertLess(pm_w.rel_frob, 5e-3)
        del x_wide, w_wide_q, sw_wide, ref_wide
        torch.cuda.empty_cache()

        # Long video sequence: M=80000, N=1024, K=1024
        x_long = torch.randn(80000, 1024, device=self.device, dtype=torch.bfloat16)
        w_long_q, sw_long = quantize_fp8_per_channel(
            torch.randn(1024, 1024, device=self.device, dtype=torch.float32) * (1.0 / 32.0), dim=1
        )
        ref_long = _ref_fp8_outer_gemm(x_long, w_long_q, None, sw_long, transpose_b=True)
        for mode in ("fused", "cublas"):
            out_l = turing_fp8_gemm(x_long, w_long_q, None, sw_long, transpose_b=True, mode=mode, out_dtype="bf16")
            pm_l = compute_parity(out_l, ref_long)
            self.assertEqual(pm_l.non_finite, 0)
            self.assertLess(pm_l.rel_frob, 5e-3)

    def test_prepacked_x_linear_qkv_gate_up_and_s5a_block_parity(self) -> None:
        from carbons_kernels.bf16_sdpa import turing_bf16_rmsnorm, turing_bf16_rope, turing_bf16_swiglu
        from carbons_kernels.bf16_tc import (
            fused_residual_rmsnorm_pack_bf16,
            fused_rmsnorm_pack_bf16,
            fused_swiglu_pack_bf16,
            fused_transpose_bhsd_pack_bf16,
            pack_bf16_rowscale,
        )
        from carbons_kernels.sage_sm75 import turing_sage_attention

        # 1. Granularity + bias + residual + ±8e4 outliers + >65,536 dims on turing_fp8_linear_prepacked_x
        x_spike = torch.randn(2, 64, 512, device=self.device, dtype=torch.bfloat16)
        x_spike[0, 3, :8] = 8.0e4
        x_spike[1, 11, :8] = -8.0e4
        x_fp16, s_x = pack_bf16_rowscale(x_spike)
        base = nn.Linear(512, 768, bias=True, device=self.device, dtype=torch.bfloat16)
        res = torch.randn(2, 64, 768, device=self.device, dtype=torch.bfloat16)

        for gran in ("per_tensor", "per_channel", "group128", "block128"):
            for mode in ("fused", "fused_rowscale", "cublas", "auto"):
                if mode == "fused_rowscale" and gran in ("group128", "block128"):
                    continue
                with self.subTest(gran=gran, mode=mode):
                    mod = TuringFP8Linear.from_linear(
                        base, scale_granularity=gran, act_quant="none", mode=mode, out_dtype="bf16"
                    )
                    ref_y = mod(x_spike) + res
                    got_y = mod.forward_prepacked_x(x_fp16, s_x, residual=res)
                    pm = compute_parity(got_y, ref_y)
                    self.assertEqual(pm.non_finite, 0)
                    self.assertLess(pm.rel_frob, 5e-4)
                    if mode in ("cublas", "fused_rowscale", "auto") and gran in ("per_tensor", "per_channel"):
                        self.assertTrue(torch.equal(got_y, ref_y))

        # 1b. Decode M in (1, 16, 32) fused_rowscale + residual parity (covers split_k > 1 and BM=64)
        for m_dec in (1, 16, 32):
            xd = torch.randn(m_dec, 512, device=self.device, dtype=torch.bfloat16)
            xd[0, :8] = 8.0e4
            rd = torch.randn(m_dec, 768, device=self.device, dtype=torch.bfloat16)
            xd_fp16, sd_x = pack_bf16_rowscale(xd)
            mod_auto = TuringFP8Linear.from_linear(
                base, scale_granularity="per_channel", act_quant="none", mode="auto", out_dtype="bf16"
            )
            y_unfused = mod_auto(xd) + rd
            y_res_bf16 = mod_auto(xd, residual=rd)
            self.assertTrue(torch.equal(y_res_bf16, y_unfused))
            y_px = mod_auto.forward_prepacked_x(xd_fp16, sd_x, residual=rd)
            pm_d = compute_parity(y_px, y_unfused)
            self.assertEqual(pm_d.non_finite, 0)
            self.assertLess(pm_d.rel_frob, 5e-4)
            if m_dec == 32:
                self.assertTrue(torch.equal(y_px, y_unfused))

        # 2. >65,536 wide & long prepacked_x checks
        xw_fp16, sw_x = pack_bf16_rowscale(torch.randn(1, 1024, device=self.device, dtype=torch.bfloat16))
        ww_q, sww = quantize_fp8_per_channel(torch.randn(80640, 1024, device=self.device) * (1.0 / 32.0), dim=1)
        yw = turing_fp8_linear_prepacked_x(xw_fp16, sw_x, ww_q, sww, mode="auto", out_dtype="bf16")
        self.assertEqual(yw.shape, (1, 80640))
        self.assertEqual(int((~torch.isfinite(yw.float())).sum().item()), 0)
        del xw_fp16, ww_q, yw
        torch.cuda.empty_cache()

        xl_fp16, sl_x = pack_bf16_rowscale(torch.randn(80000, 1024, device=self.device, dtype=torch.bfloat16))
        wl_q, swl = quantize_fp8_per_channel(torch.randn(1024, 1024, device=self.device) * (1.0 / 32.0), dim=1)
        yl = turing_fp8_linear_prepacked_x(xl_fp16, sl_x, wl_q, swl, mode="cublas", out_dtype="bf16")
        self.assertEqual(yl.shape, (80000, 1024))
        self.assertEqual(int((~torch.isfinite(yl.float())).sum().item()), 0)
        del xl_fp16, wl_q, yl
        torch.cuda.empty_cache()

        # 3. Full S5a_fp8_w8a16 block parity (unfused S5a vs shared-x vs fused QKV + GateUp)
        bsz, s_len, h_q, h_kv, d, mlp = 1, 512, 32, 8, 128, 11008
        hidden = h_q * d
        x = torch.randn(bsz, s_len, hidden, device=self.device, dtype=torch.bfloat16)
        x[:, 5, :16] = 8.0e4
        w_n1 = torch.ones(hidden, device=self.device, dtype=torch.bfloat16)
        w_n2 = torch.ones(hidden, device=self.device, dtype=torch.bfloat16)
        angles = torch.randn(s_len, d, device=self.device, dtype=torch.float32)
        cos = torch.cos(angles).to(torch.bfloat16).contiguous()
        sin = torch.sin(angles).to(torch.bfloat16).contiguous()

        def _mk_fp8(n_out: int, k_in: int) -> TuringFP8Linear:
            w = (torch.randn(n_out, k_in, device=self.device, dtype=torch.float32) * (1.0 / (k_in**0.5))).to(
                torch.bfloat16
            )
            wq, sw = quantize_fp8_per_channel(w, fp8_dtype=torch.float8_e4m3fn, dim=1)
            return TuringFP8Linear(k_in, n_out, wq, sw, scale_granularity="per_channel", act_quant="none", mode="auto", out_dtype="bf16")

        m_q = _mk_fp8(h_q * d, hidden)
        m_k = _mk_fp8(h_kv * d, hidden)
        m_v = _mk_fp8(h_kv * d, hidden)
        m_o = _mk_fp8(hidden, h_q * d)
        m_gate = _mk_fp8(mlp, hidden)
        m_up = _mk_fp8(mlp, hidden)
        m_down = _mk_fp8(hidden, mlp)

        h1 = turing_bf16_rmsnorm(x, w_n1, 1e-6)
        q0 = m_q(h1).view(bsz, s_len, h_q, d).transpose(1, 2)
        k0 = m_k(h1).view(bsz, s_len, h_kv, d).transpose(1, 2)
        v0 = m_v(h1).view(bsz, s_len, h_kv, d).transpose(1, 2)
        attn0 = turing_sage_attention(turing_bf16_rope(q0, cos, sin), turing_bf16_rope(k0, cos, sin), v0, is_causal=True, smooth_k=True)
        res0 = x + m_o(attn0.transpose(1, 2).contiguous().view(bsz, s_len, hidden))
        h2 = turing_bf16_rmsnorm(res0, w_n2, 1e-6)
        out_s5a = res0 + m_down(turing_bf16_swiglu(m_gate(h2), m_up(h2)))

        # Shared-x (bit-exact with cublas S5a at S=512!)
        x1_fp16, s_x1 = fused_rmsnorm_pack_bf16(x, w_n1, 1e-6)
        q1 = m_q.forward_prepacked_x(x1_fp16, s_x1).view(bsz, s_len, h_q, d).transpose(1, 2)
        k1 = m_k.forward_prepacked_x(x1_fp16, s_x1).view(bsz, s_len, h_kv, d).transpose(1, 2)
        v1 = m_v.forward_prepacked_x(x1_fp16, s_x1).view(bsz, s_len, h_kv, d).transpose(1, 2)
        attn1 = turing_sage_attention(turing_bf16_rope(q1, cos, sin), turing_bf16_rope(k1, cos, sin), v1, is_causal=True, smooth_k=True)
        attn_fp16, s_attn = fused_transpose_bhsd_pack_bf16(attn1)
        res1 = m_o.forward_prepacked_x(attn_fp16, s_attn, residual=x)
        x2_fp16, s_x2 = fused_rmsnorm_pack_bf16(res1, w_n2, 1e-6)
        mlp_fp16, s_mlp = fused_swiglu_pack_bf16(
            m_gate.forward_prepacked_x(x2_fp16, s_x2),
            m_up.forward_prepacked_x(x2_fp16, s_x2),
        )
        out_shared = m_down.forward_prepacked_x(mlp_fp16, s_mlp, residual=res1)
        self.assertTrue(torch.equal(out_shared, out_s5a))

        # Fused QKV + Gate-Up-SwiGLU-Pack
        m_qkv = concat_fp8_linear_weights([m_q, m_k, m_v])
        m_gu = concat_fp8_linear_weights([m_gate, m_up])
        qf, kf, vf = turing_fp8_qkv_prepacked_x(x1_fp16, s_x1, m_qkv, (h_q * d, h_kv * d, h_kv * d))
        attn2 = turing_sage_attention(
            turing_bf16_rope(qf.view(bsz, s_len, h_q, d).transpose(1, 2), cos, sin),
            turing_bf16_rope(kf.view(bsz, s_len, h_kv, d).transpose(1, 2), cos, sin),
            vf.view(bsz, s_len, h_kv, d).transpose(1, 2),
            is_causal=True,
            smooth_k=True,
        )
        attn2_fp16, s_attn2 = fused_transpose_bhsd_pack_bf16(attn2)
        o2 = m_o.forward_prepacked_x(attn2_fp16, s_attn2)
        res2, x2b_fp16, s_x2b = fused_residual_rmsnorm_pack_bf16(x, o2, w_n2, 1e-6)
        mlp2_fp16, s_mlp2 = turing_fp8_gate_up_swiglu_pack_prepacked_x(x2b_fp16, s_x2b, m_gu)
        out_fused = m_down.forward_prepacked_x(mlp2_fp16, s_mlp2, residual=res2)

        pm_fused = compute_parity(out_fused, out_s5a)
        self.assertEqual(pm_fused.non_finite, 0)
        self.assertLess(pm_fused.rel_frob, 5e-4)


if __name__ == "__main__":
    unittest.main()
