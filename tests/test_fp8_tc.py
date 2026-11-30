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
    decode_ue8m0_to_f32,
    load_extension,
    quantize_fp8_block128,
    quantize_fp8_per_channel,
    quantize_fp8_per_tensor,
    quantize_mxfp8,
    turing_fp8_block128_gemm,
    turing_fp8_block128_moe,
    turing_fp8_gate_up_swiglu_pack_prepacked_x,
    turing_fp8_gemm,
    turing_fp8_linear_prepacked_x,
    turing_fp8_qkv_prepacked_x,
    turing_mxfp8_gemm,
    turing_mxfp8_moe,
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
        self.assertTrue(callable(turing_mxfp8_gemm))
        self.assertTrue(callable(turing_mxfp8_moe))
        self.assertTrue(callable(turing_fp8_block128_moe))
        self.assertTrue(callable(quantize_mxfp8))
        self.assertTrue(callable(decode_ue8m0_to_f32))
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

            q_mx, s_mx = quantize_mxfp8(x, fp8_dtype=dtype)
            self.assertEqual(q_mx.dtype, dtype)
            self.assertEqual(q_mx.shape, (37, 259))
            self.assertEqual(s_mx.dtype, torch.uint8)
            self.assertEqual(s_mx.shape, (37, 9))
            self.assertEqual(int((~torch.isfinite(q_mx.float())).sum().item()), 0)

            # Zero-tensor safety (must produce finite non-NaN zeros)
            zeros = torch.zeros(16, 130, dtype=torch.float32)
            qz, sz = quantize_fp8_block128(zeros, fp8_dtype=dtype, block_m=128, block_k=128)
            self.assertEqual(int((~torch.isfinite(qz.float())).sum().item()), 0)
            self.assertEqual(float(qz.float().abs().max().item()), 0.0)
            self.assertTrue(torch.all(sz > 0))

        # OCP MX v1.0 UE8M0 special byte values: 0 -> 2^-127, 127 -> 1.0, 255 -> NaN
        raw_special = torch.tensor([0, 127, 137, 255], dtype=torch.uint8)
        dec = decode_ue8m0_to_f32(raw_special)
        self.assertEqual(int(dec[0].view(torch.int32).item()), 0x00400000)
        self.assertEqual(float(dec[1].item()), 1.0)
        self.assertEqual(float(dec[2].item()), 1024.0)
        self.assertTrue(bool(torch.isnan(dec[3]).item()))

    @unittest.skipUnless(_has_nvcc_and_cuobjdump(), "nvcc and cuobjdump required for SASS audit")
    def test_sm75_sass_audit_zero_spills(self) -> None:
        import re
        import subprocess
        from pathlib import Path
        import carbons_kernels.fp8_tc.turing_fp8_tc as mod

        ext = load_extension()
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

        cuobjdump = find_cuobjdump()
        sass = subprocess.run([cuobjdump, "-sass", str(so_path)], capture_output=True, text=True, check=True).stdout
        self.assertGreater(sass.count("PRMT"), 0, "Expected PRMT emission in SASS")
        for m_stack in re.finditer(r"\bSTACK:(\d+)\b", audit.resource_usage):
            self.assertEqual(int(m_stack.group(1)), 0, f"Non-zero STACK:\n{audit.resource_usage}")
        for m_local in re.finditer(r"\bLOCAL:(\d+)\b", audit.resource_usage):
            self.assertEqual(int(m_local.group(1)), 0, f"Non-zero LOCAL:\n{audit.resource_usage}")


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

    @staticmethod
    def _cosine_sim(actual: torch.Tensor, ref: torch.Tensor) -> float:
        a = actual.float().reshape(-1)
        b = ref.float().reshape(-1)
        na = torch.linalg.vector_norm(a).item()
        nb = torch.linalg.vector_norm(b).item()
        if na == 0.0 and nb == 0.0:
            return 1.0
        if na == 0.0 or nb == 0.0:
            return 0.0
        return float(torch.dot(a, b).item() / (na * nb))

    @staticmethod
    def _ref_mxfp8_gemm_fp32(
        a: torch.Tensor,
        w_fp8: torch.Tensor,
        scale_e8m0: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        orig_shape = a.shape
        k = orig_shape[-1]
        n = w_fp8.shape[0]
        a_f = a.reshape(-1, k).float()
        s_f = decode_ue8m0_to_f32(scale_e8m0).repeat_interleave(32, dim=1)[:, :k]
        w_deq = w_fp8.float() * s_f
        out = a_f @ w_deq.t()
        if bias is not None:
            out = out + bias.float().reshape(1, n)
        return out.reshape(*orig_shape[:-1], n)

    @staticmethod
    def _ref_moe_fp32(
        x: torch.Tensor,
        w13_fp8: torch.Tensor,
        w13_scale: torch.Tensor,
        w2_fp8: torch.Tensor,
        w2_scale: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        is_mxfp8: bool,
        gate_up_layout: str,
        activation: str,
        gate_softcap: float,
        up_softcap: float,
    ) -> torch.Tensor:
        orig_shape = x.shape
        k = orig_shape[-1]
        x_f = x.reshape(-1, k).float()
        m = x_f.shape[0]
        top_k = topk_ids.shape[-1]
        ids = topk_ids.reshape(m, top_k)
        ws = topk_weights.reshape(m, top_k).float()
        num_e, two_n_inter, _ = w13_fp8.shape
        n_inter = two_n_inter // 2

        out = torch.zeros((m, k), device=x.device, dtype=torch.float32)
        valid_mask = (ids >= 0) & (ids < num_e)
        active_experts = torch.unique(ids[valid_mask]).tolist()

        for e in active_experts:
            hit = ids == e
            tok_idx, slot_idx = torch.where(hit)
            xe = x_f[tok_idx]
            if is_mxfp8:
                s13 = decode_ue8m0_to_f32(w13_scale[e]).repeat_interleave(32, dim=1)[:, :k]
                s2 = decode_ue8m0_to_f32(w2_scale[e]).repeat_interleave(32, dim=1)[:, :n_inter]
            else:
                s13 = _expand_block128_2d(w13_scale[e], two_n_inter, k)
                s2 = _expand_block128_2d(w2_scale[e], k, n_inter)
            w13_deq = w13_fp8[e].float() * s13
            gu = xe @ w13_deq.t()
            if gate_up_layout == "interleaved":
                gate = gu[:, 0::2]
                up = gu[:, 1::2]
            else:
                gate = gu[:, :n_inter]
                up = gu[:, n_inter:]
            raw_gate = gate
            if activation == "softcapped_swiglu":
                if gate_softcap > 0.0:
                    gate = gate_softcap * torch.tanh(gate / gate_softcap)
                if up_softcap > 0.0:
                    up = up_softcap * torch.tanh(up / up_softcap)
            h = gate * torch.sigmoid(raw_gate) * up
            w2_deq = w2_fp8[e].float() * s2
            ye = (h @ w2_deq.t()) * ws[tok_idx, slot_idx].unsqueeze(-1)
            out.index_add_(0, tok_idx, ye)

        return out.reshape(*orig_shape[:-1], k)

    @staticmethod
    def _make_mxfp8_experts(e_cnt: int, n_inter: int, k: int, device: torch.device) -> tuple[torch.Tensor, ...]:
        w13 = torch.empty((e_cnt, 2 * n_inter, k), device=device, dtype=torch.float8_e4m3fn)
        s13 = torch.empty((e_cnt, 2 * n_inter, (k + 31) // 32), device=device, dtype=torch.uint8)
        w2 = torch.empty((e_cnt, k, n_inter), device=device, dtype=torch.float8_e4m3fn)
        s2 = torch.empty((e_cnt, k, (n_inter + 31) // 32), device=device, dtype=torch.uint8)
        step = 16
        for e0 in range(0, e_cnt, step):
            e1 = min(e_cnt, e0 + step)
            c = e1 - e0
            raw13 = torch.randn((c, 2 * n_inter, k), device=device, dtype=torch.float32) * (1.0 / (k**0.5))
            q13, sc13 = quantize_mxfp8(raw13)
            w13[e0:e1].copy_(q13)
            s13[e0:e1].copy_(sc13)
            raw2 = torch.randn((c, k, n_inter), device=device, dtype=torch.float32) * (1.0 / (n_inter**0.5))
            q2, sc2 = quantize_mxfp8(raw2)
            w2[e0:e1].copy_(q2)
            s2[e0:e1].copy_(sc2)
        return w13, s13, w2, s2

    @staticmethod
    def _make_block128_experts(e_cnt: int, n_inter: int, k: int, device: torch.device) -> tuple[torch.Tensor, ...]:
        nb13 = (2 * n_inter + 127) // 128
        kb13 = (k + 127) // 128
        kb2 = (k + 127) // 128
        nb2 = (n_inter + 127) // 128
        w13 = torch.empty((e_cnt, 2 * n_inter, k), device=device, dtype=torch.float8_e4m3fn)
        s13 = torch.empty((e_cnt, nb13, kb13), device=device, dtype=torch.float32)
        w2 = torch.empty((e_cnt, k, n_inter), device=device, dtype=torch.float8_e4m3fn)
        s2 = torch.empty((e_cnt, kb2, nb2), device=device, dtype=torch.float32)
        for e in range(e_cnt):
            raw13 = torch.randn((2 * n_inter, k), device=device, dtype=torch.float32) * (1.0 / (k**0.5))
            q13, sc13 = quantize_fp8_block128(raw13, block_m=128, block_k=128)
            w13[e].copy_(q13)
            s13[e].copy_(sc13)
            raw2 = torch.randn((k, n_inter), device=device, dtype=torch.float32) * (1.0 / (n_inter**0.5))
            q2, sc2 = quantize_fp8_block128(raw2, block_m=128, block_k=128)
            w2[e].copy_(q2)
            s2[e].copy_(sc2)
        return w13, s13, w2, s2

    def test_turing_mxfp8_gemm_parity_outliers_scales_and_zero_weight_hbm(self) -> None:
        # 1. Exact parity across M in {1, 2, 4, 8, 16, 33, 128, 512}, dtypes, modes, and unaligned shapes
        w_src = torch.randn(1152, 2304, device=self.device, dtype=torch.float32) * 0.05
        w_q, s_e8 = quantize_mxfp8(w_src)
        bias = torch.randn(1152, device=self.device, dtype=torch.float32) * 0.1

        for m in (1, 2, 4, 8, 16, 33, 128, 512):
            for a_dt in (torch.bfloat16, torch.float16):
                a = torch.randn(m, 2304, device=self.device, dtype=a_dt)
                ref = self._ref_mxfp8_gemm_fp32(a, w_q, s_e8, bias=bias)
                modes = ("gemv", "hmma", "auto") if m <= 8 else ("hmma", "auto")
                for mode in modes:
                    out_f32 = turing_mxfp8_gemm(a, w_q, s_e8, bias=bias, mode=mode, out_dtype="fp32")
                    pm = compute_parity(out_f32, ref)
                    self.assertEqual(pm.non_finite, 0)
                    self.assertGreaterEqual(self._cosine_sim(out_f32, ref), 0.999999)
                    self.assertLess(pm.rel_frob, 1e-5, f"m={m} dt={a_dt} mode={mode}: {pm}")

                out_bf16 = turing_mxfp8_gemm(a, w_q, s_e8, bias=bias, mode="auto", out_dtype="bf16")
                self.assertEqual(out_bf16.dtype, torch.bfloat16)
                self.assertGreaterEqual(self._cosine_sim(out_bf16, ref), 0.99999)

        # Unaligned shape + 3D leading dims + float8_e8m0fnu view
        a_3d = torch.randn(3, 5, 131, device=self.device, dtype=torch.bfloat16)
        w_un, s_un = quantize_mxfp8(torch.randn(77, 131, device=self.device))
        s_un_f8 = s_un.view(torch.float8_e8m0fnu) if hasattr(torch, "float8_e8m0fnu") else s_un
        ref_un = self._ref_mxfp8_gemm_fp32(a_3d, w_un, s_un)
        for mode in ("hmma", "auto"):
            out_un = turing_mxfp8_gemm(a_3d, w_un, s_un_f8, mode=mode, out_dtype="fp32")
            self.assertEqual(out_un.shape, (3, 5, 77))
            self.assertGreaterEqual(self._cosine_sim(out_un, ref_un), 0.999999)

        # 2. OCP MX v1.0 special scales: scale==0 -> 2^-127 (non-zero!) and scale==255 -> NaN, plus +-8e4 BF16 outliers
        a_out = torch.randn(8, 128, device=self.device, dtype=torch.bfloat16)
        a_out[0, :8] = 8.0e4
        a_out[1, 32:40] = -8.0e4
        w_sp, s_sp = quantize_mxfp8(torch.ones(16, 128, device=self.device, dtype=torch.float32) * 4.0)
        s_sp[0, :] = 0    # 2^-127 across entire row 0
        s_sp[1, 0] = 107  # 2^-20
        s_sp[2, 0] = 137  # 2^+10
        ref_sp = self._ref_mxfp8_gemm_fp32(a_out, w_sp, s_sp)
        self.assertGreater(float(ref_sp[:, 0].abs().max().item()), 0.0)
        for mode in ("gemv", "hmma"):
            got_sp = turing_mxfp8_gemm(a_out, w_sp, s_sp, mode=mode, out_dtype="fp32")
            self.assertEqual(int((~torch.isfinite(got_sp)).sum().item()), 0)
            self.assertTrue(torch.allclose(got_sp[:, 0], ref_sp[:, 0], rtol=1e-4, atol=0.0))
            self.assertGreaterEqual(self._cosine_sim(got_sp, ref_sp), 0.999999)

        # scale==255 -> NaN exactly on row 3 only
        s_nan = s_sp.clone()
        s_nan[3, 2] = 255
        for mode in ("gemv", "hmma"):
            got_nan = turing_mxfp8_gemm(a_out, w_sp, s_nan, mode=mode, out_dtype="fp32")
            self.assertTrue(torch.all(torch.isnan(got_nan[:, 3])))
            self.assertEqual(int(torch.isnan(got_nan[:, :3]).sum().item()), 0)
            self.assertEqual(int(torch.isnan(got_nan[:, 4:]).sum().item()), 0)

        # 3. M > 65536 + zero temporary unpacked weight HBM verification
        w_big, s_big = quantize_mxfp8(torch.randn(4096, 4096, device=self.device) * 0.02)
        a_mid = torch.randn(512, 4096, device=self.device, dtype=torch.bfloat16)
        _ = turing_mxfp8_gemm(a_mid, w_big, s_big, mode="auto", out_dtype="bf16")
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base_mem = torch.cuda.memory_allocated()
        out_mid = turing_mxfp8_gemm(a_mid, w_big, s_big, mode="auto", out_dtype="bf16")
        torch.cuda.synchronize()
        peak_delta = torch.cuda.max_memory_allocated() - base_mem
        # Output [512, 4096] BF16 is 4 MiB; an unpacked [4096, 4096] FP16 weight would add 32 MiB!
        self.assertLess(peak_delta, 8 * 1024 * 1024, f"Unexpected temporary weight HBM allocation: {peak_delta} B")
        del w_big, s_big, a_mid, out_mid
        torch.cuda.empty_cache()

        a_66k = torch.randn(66000, 256, device=self.device, dtype=torch.bfloat16)
        w_66k, s_66k = quantize_mxfp8(torch.randn(256, 256, device=self.device) * 0.05)
        ref_66k = self._ref_mxfp8_gemm_fp32(a_66k, w_66k, s_66k)
        out_66k = turing_mxfp8_gemm(a_66k, w_66k, s_66k, mode="auto", out_dtype="bf16")
        self.assertEqual(out_66k.shape, (66000, 256))
        self.assertEqual(int((~torch.isfinite(out_66k.float())).sum().item()), 0)
        self.assertGreaterEqual(self._cosine_sim(out_66k, ref_66k), 0.99999)
        del a_66k, w_66k, s_66k, ref_66k, out_66k
        torch.cuda.empty_cache()

    def test_moe_production_shapes_layouts_activations_and_zero_sync(self) -> None:
        m_list = (1, 2, 4, 8, 16, 33, 128, 512)

        # 1. Inkling-2-Mini MXFP8 (E=128, top_k=8, K=2304, N_inter=1152) across layouts & activations
        e_cnt, top_k, k_ink, n_ink = 128, 8, 2304, 1152
        w13_mx, s13_mx, w2_mx, s2_mx = self._make_mxfp8_experts(e_cnt, n_ink, k_ink, self.device)

        for layout in ("interleaved", "split"):
            for act, g_cap, u_cap in (("swiglu", 0.0, 0.0), ("softcapped_swiglu", 4.0, 25.0)):
                for m in m_list:
                    x = torch.randn(m, k_ink, device=self.device, dtype=torch.bfloat16)
                    topk_ids = torch.randint(0, e_cnt, (m, top_k), device=self.device, dtype=torch.int64)
                    topk_w = torch.softmax(torch.randn(m, top_k, device=self.device, dtype=torch.float32), dim=-1)
                    ref = self._ref_moe_fp32(
                        x, w13_mx, s13_mx, w2_mx, s2_mx, topk_ids, topk_w,
                        is_mxfp8=True, gate_up_layout=layout, activation=act,
                        gate_softcap=g_cap, up_softcap=u_cap,
                    )
                    out = turing_mxfp8_moe(
                        x, w13_mx, s13_mx, w2_mx, s2_mx, topk_ids, topk_w,
                        gate_up_layout=layout, activation=act,
                        gate_softcap=g_cap, up_softcap=u_cap,
                        mode="auto", out_dtype="fp32",
                    )
                    pm = compute_parity(out, ref)
                    cos = self._cosine_sim(out, ref)
                    self.assertEqual(pm.non_finite, 0)
                    self.assertGreaterEqual(
                        cos, 0.99999, f"MXFP8 MoE m={m} layout={layout} act={act}: cos={cos} {pm}"
                    )
                    if m <= 8 and layout == "interleaved" and act == "softcapped_swiglu":
                        for dec_mode in ("decode_det", "decode_atomic"):
                            out_d = turing_mxfp8_moe(
                                x, w13_mx, s13_mx, w2_mx, s2_mx, topk_ids.to(torch.int32), topk_w.to(torch.bfloat16),
                                gate_up_layout=layout, activation=act,
                                gate_softcap=g_cap, up_softcap=u_cap,
                                mode=dec_mode, out_dtype="bf16",
                            )
                            ref_b = self._ref_moe_fp32(
                                x, w13_mx, s13_mx, w2_mx, s2_mx, topk_ids, topk_w.to(torch.bfloat16),
                                is_mxfp8=True, gate_up_layout=layout, activation=act,
                                gate_softcap=g_cap, up_softcap=u_cap,
                            )
                            self.assertEqual(int((~torch.isfinite(out_d.float())).sum().item()), 0)
                            self.assertGreaterEqual(self._cosine_sim(out_d, ref_b), 0.99999)

        # Verify ZERO CPU-GPU syncs under torch.cuda.set_sync_debug_mode("error") on MXFP8 GEMM & MoE
        x_s1 = torch.randn(4, k_ink, device=self.device, dtype=torch.bfloat16)
        ids_s1 = torch.randint(0, e_cnt, (4, top_k), device=self.device, dtype=torch.int64)
        ws_s1 = torch.softmax(torch.randn(4, top_k, device=self.device), dim=-1)
        x_s2 = torch.randn(64, k_ink, device=self.device, dtype=torch.bfloat16)
        ids_s2 = torch.randint(0, e_cnt, (64, top_k), device=self.device, dtype=torch.int64)
        ws_s2 = torch.softmax(torch.randn(64, top_k, device=self.device), dim=-1)
        # Warm extension load before enabling sync error mode
        _ = turing_mxfp8_moe(x_s1, w13_mx, s13_mx, w2_mx, s2_mx, ids_s1, ws_s1)
        torch.cuda.synchronize()
        prev_sync_mode = torch.cuda.get_sync_debug_mode()
        try:
            torch.cuda.set_sync_debug_mode("error")
            _ = turing_mxfp8_gemm(x_s1, w13_mx[0], s13_mx[0], mode="auto", out_dtype="bf16")
            _ = turing_mxfp8_gemm(x_s2, w13_mx[0], s13_mx[0], mode="auto", out_dtype="bf16")
            _ = turing_mxfp8_moe(
                x_s1, w13_mx, s13_mx, w2_mx, s2_mx, ids_s1, ws_s1,
                gate_up_layout="interleaved", activation="softcapped_swiglu", gate_softcap=4.0, up_softcap=25.0,
            )
            _ = turing_mxfp8_moe(
                x_s2, w13_mx, s13_mx, w2_mx, s2_mx, ids_s2, ws_s2,
                gate_up_layout="interleaved", activation="softcapped_swiglu", gate_softcap=4.0, up_softcap=25.0,
            )
        finally:
            torch.cuda.set_sync_debug_mode(prev_sync_mode)
        torch.cuda.synchronize()

        del w13_mx, s13_mx, w2_mx, s2_mx
        torch.cuda.empty_cache()

        # 2. Qwen3-30B-A3B Block-128 FP8 (E=128, top_k=8, K=2048, N_inter=768) across layouts & activations
        k_qw, n_qw = 2048, 768
        w13_qw, s13_qw, w2_qw, s2_qw = self._make_block128_experts(e_cnt, n_qw, k_qw, self.device)
        for layout in ("split", "interleaved"):
            for act, g_cap, u_cap in (("swiglu", 0.0, 0.0), ("softcapped_swiglu", 4.0, 25.0)):
                for m in m_list:
                    x = torch.randn(m, k_qw, device=self.device, dtype=torch.bfloat16)
                    topk_ids = torch.randint(0, e_cnt, (m, top_k), device=self.device, dtype=torch.int32)
                    topk_w = torch.softmax(torch.randn(m, top_k, device=self.device, dtype=torch.float32), dim=-1)
                    ref = self._ref_moe_fp32(
                        x, w13_qw, s13_qw, w2_qw, s2_qw, topk_ids, topk_w,
                        is_mxfp8=False, gate_up_layout=layout, activation=act,
                        gate_softcap=g_cap, up_softcap=u_cap,
                    )
                    out = turing_fp8_block128_moe(
                        x, w13_qw, s13_qw, w2_qw, s2_qw, topk_ids, topk_w,
                        gate_up_layout=layout, activation=act,
                        gate_softcap=g_cap, up_softcap=u_cap,
                        mode="auto", out_dtype="fp32",
                    )
                    pm = compute_parity(out, ref)
                    cos = self._cosine_sim(out, ref)
                    self.assertEqual(pm.non_finite, 0)
                    self.assertGreaterEqual(
                        cos, 0.99999, f"Qwen3 Block128 MoE m={m} layout={layout} act={act}: cos={cos} {pm}"
                    )

        # Verify ZERO CPU-GPU syncs on Block-128 MoE
        x_b1 = torch.randn(2, k_qw, device=self.device, dtype=torch.float16)
        ids_b1 = torch.randint(0, e_cnt, (2, top_k), device=self.device, dtype=torch.int32)
        ws_b1 = torch.softmax(torch.randn(2, top_k, device=self.device), dim=-1)
        x_b2 = torch.randn(64, k_qw, device=self.device, dtype=torch.bfloat16)
        ids_b2 = torch.randint(0, e_cnt, (64, top_k), device=self.device, dtype=torch.int32)
        ws_b2 = torch.softmax(torch.randn(64, top_k, device=self.device), dim=-1)
        torch.cuda.synchronize()
        prev_sync_mode = torch.cuda.get_sync_debug_mode()
        try:
            torch.cuda.set_sync_debug_mode("error")
            _ = turing_fp8_block128_moe(x_b1, w13_qw, s13_qw, w2_qw, s2_qw, ids_b1, ws_b1, mode="decode_det")
            _ = turing_fp8_block128_moe(x_b1, w13_qw, s13_qw, w2_qw, s2_qw, ids_b1, ws_b1, mode="decode_atomic")
            _ = turing_fp8_block128_moe(x_b2, w13_qw, s13_qw, w2_qw, s2_qw, ids_b2, ws_b2, mode="prefill")
        finally:
            torch.cuda.set_sync_debug_mode(prev_sync_mode)
        torch.cuda.synchronize()

        del w13_qw, s13_qw, w2_qw, s2_qw
        torch.cuda.empty_cache()

        # 3. Wide FP8 MoE (E=128, top_k=8, K=4096, N_inter=1536) across all M in m_list
        k_wd, n_wd = 4096, 1536
        w13_wd, s13_wd, w2_wd, s2_wd = self._make_block128_experts(e_cnt, n_wd, k_wd, self.device)
        for m in m_list:
            x = torch.randn(m, k_wd, device=self.device, dtype=torch.bfloat16)
            topk_ids = torch.randint(0, e_cnt, (m, top_k), device=self.device, dtype=torch.int64)
            topk_w = torch.softmax(torch.randn(m, top_k, device=self.device, dtype=torch.float32), dim=-1)
            ref = self._ref_moe_fp32(
                x, w13_wd, s13_wd, w2_wd, s2_wd, topk_ids, topk_w,
                is_mxfp8=False, gate_up_layout="split", activation="swiglu",
                gate_softcap=0.0, up_softcap=0.0,
            )
            out = turing_fp8_block128_moe(
                x, w13_wd, s13_wd, w2_wd, s2_wd, topk_ids, topk_w,
                gate_up_layout="split", activation="swiglu", mode="auto", out_dtype="bf16",
            )
            self.assertEqual(out.dtype, torch.bfloat16)
            self.assertEqual(int((~torch.isfinite(out.float())).sum().item()), 0)
            self.assertGreaterEqual(self._cosine_sim(out, ref), 0.99999)

        del w13_wd, s13_wd, w2_wd, s2_wd
        torch.cuda.empty_cache()

    def test_moe_adversarial_outliers_subnormals_extreme_scales_and_skipped_slots(self) -> None:
        e_cnt, top_k, k, n_inter = 32, 8, 512, 256
        # Pure FP8 subnormal bytes (1..7) + extreme UE8M0 scales (107 -> 2^-20 to 137 -> 2^+10, plus 0 -> 2^-127)
        w13_bytes = torch.randint(1, 8, (e_cnt, 2 * n_inter, k), device=self.device, dtype=torch.uint8)
        w13_bytes |= torch.randint(0, 2, w13_bytes.shape, device=self.device, dtype=torch.uint8) << 7
        w2_bytes = torch.randint(1, 8, (e_cnt, k, n_inter), device=self.device, dtype=torch.uint8)
        w2_bytes |= torch.randint(0, 2, w2_bytes.shape, device=self.device, dtype=torch.uint8) << 7
        w13_sub = w13_bytes.view(torch.float8_e4m3fn)
        w2_sub = w2_bytes.view(torch.float8_e4m3fn)

        s13_ext = torch.randint(107, 138, (e_cnt, 2 * n_inter, k // 32), device=self.device, dtype=torch.uint8)
        s2_ext = torch.randint(107, 138, (e_cnt, k, n_inter // 32), device=self.device, dtype=torch.uint8)
        s13_ext[:, 0, 0] = 0

        s13_blk = (2.0 ** torch.randint(-20, 11, (e_cnt, (2 * n_inter) // 128, k // 128), device=self.device).float())
        s2_blk = (2.0 ** torch.randint(-20, 11, (e_cnt, k // 128, n_inter // 128), device=self.device).float())

        for m in (1, 4, 8, 16, 33, 128):
            x = torch.randn(m, k, device=self.device, dtype=torch.bfloat16)
            # Inject +-8e4 BF16 activation outliers
            x[0, :8] = 8.0e4
            x[-1, 8:16] = -8.0e4

            ids = torch.randint(0, e_cnt, (m, top_k), device=self.device, dtype=torch.int64)
            # Inject skipped -1 and E slots (and if m >= 4, make token m//2 skip ALL slots!)
            ids[:, 1] = -1
            ids[:, 5] = e_cnt
            if m >= 4:
                ids[m // 2, :] = -1
                ids[-1, :] = e_cnt

            ws = torch.softmax(torch.randn(m, top_k, device=self.device, dtype=torch.float32), dim=-1)

            ref_mx = self._ref_moe_fp32(
                x, w13_sub, s13_ext, w2_sub, s2_ext, ids, ws,
                is_mxfp8=True, gate_up_layout="interleaved", activation="softcapped_swiglu",
                gate_softcap=4.0, up_softcap=25.0,
            )
            modes_to_check = ("decode_det", "decode_atomic", "auto") if m <= 8 else ("prefill", "auto")
            for mode in modes_to_check:
                got_mx = turing_mxfp8_moe(
                    x, w13_sub, s13_ext, w2_sub, s2_ext, ids, ws,
                    gate_up_layout="interleaved", activation="softcapped_swiglu",
                    gate_softcap=4.0, up_softcap=25.0, mode=mode, out_dtype="fp32",
                )
                self.assertEqual(int((~torch.isfinite(got_mx)).sum().item()), 0)
                if m >= 4:
                    self.assertEqual(float(got_mx[m // 2].abs().max().item()), 0.0)
                    self.assertEqual(float(got_mx[-1].abs().max().item()), 0.0)
                self.assertGreaterEqual(
                    self._cosine_sim(got_mx, ref_mx), 0.99999, f"Adversarial MXFP8 m={m} mode={mode}"
                )

            ref_blk = self._ref_moe_fp32(
                x, w13_sub, s13_blk, w2_sub, s2_blk, ids, ws,
                is_mxfp8=False, gate_up_layout="split", activation="swiglu",
                gate_softcap=0.0, up_softcap=0.0,
            )
            for mode in modes_to_check:
                got_blk = turing_fp8_block128_moe(
                    x, w13_sub, s13_blk, w2_sub, s2_blk, ids, ws,
                    gate_up_layout="split", activation="swiglu", mode=mode, out_dtype="fp32",
                )
                self.assertEqual(int((~torch.isfinite(got_blk)).sum().item()), 0)
                if m >= 4:
                    self.assertEqual(float(got_blk[m // 2].abs().max().item()), 0.0)
                    self.assertEqual(float(got_blk[-1].abs().max().item()), 0.0)
                self.assertGreaterEqual(
                    self._cosine_sim(got_blk, ref_blk), 0.99999, f"Adversarial Block128 m={m} mode={mode}"
                )


if __name__ == "__main__":
    unittest.main()
