"""Stage A (CPU/SASS) and Stage B (SM 7.5 GPU adversarial parity) tests for carbons_kernels.mxfp4_tc."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

import torch

from carbons_kernels.common.bench_harness import compute_parity
from carbons_kernels.common.sass_audit import audit_so_file, find_cuobjdump
from carbons_kernels.mxfp4_tc import (
    E2M1_VALUES,
    TuringMXFP4Linear,
    dequant_mxfp4_ref,
    dequant_nvfp4_ref,
    load_extension,
    pack_mxfp4,
    pack_nvfp4,
    turing_mxfp4_gemm,
    turing_nvfp4_gemm,
)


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
        # Note: on SM 7.5, cuobjdump disassembles mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32
        # as 'IMMA.8816.S8.S8' (whereas common.sass_audit searches 'IMMA.8816.S32').
        imma_8816_total = audit.imma_8816_s32 + sass_raw.count("IMMA.8816.S8.S8")
        self.assertGreater(audit.hmma_1688_f32, 0, "Expected HMMA.1688.F32 instructions in SASS")
        self.assertGreater(imma_8816_total, 0, "Expected IMMA.8816.S8.S8 instructions in SASS")
        self.assertGreater(audit.ldsm, 0, "Expected LDSM instructions in SASS")
        self.assertEqual(audit.stl_spills, 0, f"Unexpected STL register spills:\n{audit.format_report()}")
        self.assertEqual(audit.ldl_spills, 0, f"Unexpected LDL register spills:\n{audit.format_report()}")

        for stack_str in re.findall(r"STACK:(\d+)", audit.resource_usage):
            self.assertEqual(int(stack_str), 0, f"Non-zero stack frame in resource usage:\n{audit.resource_usage}")
        for smem_str in re.findall(r"SHARED:(\d+)", audit.resource_usage):
            self.assertLess(int(smem_str), 65536)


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
        # Exhaustively test all 16 raw 4-bit nibbles (0x0..0xF including 0x8 = -0.0)
        nibbles = torch.arange(16, dtype=torch.uint8, device="cuda").repeat(4)  # 64 elems = 32 packed bytes
        lo = nibbles[0::2]
        hi = nibbles[1::2]
        packed_row = lo | (hi << 4)
        w_fp4 = torch.stack([packed_row.roll(shifts=i, dims=0) for i in range(32)], dim=0).contiguous()
        s_e8m0 = torch.full((32, 2), 127, dtype=torch.uint8, device="cuda")

        w_ref = dequant_mxfp4_ref(w_fp4, s_e8m0, k_dim=64, out_dtype=torch.float32)
        self.assertEqual(len(E2M1_VALUES), 16)

        # Integer-valued activations in [-64, 64] where even W4A8 dynamic INT8 can be tested cleanly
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

        # When activations are exact multiples of amax/127 (e.g. uniform +/-1.0), IMMA is also exact!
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

        # Assign E8M0 exponents spanning 2^-40 (87) to 2^+40 (167), plus extreme 2^-127 (0)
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
            # Inject severe 1e5 LLM activation outlier channels & tokens (exceeds FP16 max 65504!)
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

        # Verify 3D [B, S, K] input through TuringMXFP4Linear for both mxfp4 & nvfp4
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
        # Wide adaLN: M=1, N=80640, K=1024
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

        # Long video sequence: M=80000, N=1024, K=1024
        x_long = torch.randn(80000, 1024, device="cuda", dtype=torch.bfloat16)
        w_long = torch.randn(1024, 1024, device="cuda", dtype=torch.bfloat16) * (1.0 / 32.0)
        pmx_l = pack_mxfp4(w_long)
        ref_l = x_long.float() @ dequant_mxfp4_ref(pmx_l, out_dtype=torch.float32).t()
        for mode, tol in (("hmma", 5e-3), ("imma", 0.02)):
            out_l = turing_mxfp4_gemm(x_long, pmx_l, mode=mode, out_dtype="bf16")
            pm_l = compute_parity(out_l, ref_l)
            self.assertEqual(pm_l.non_finite, 0)
            self.assertLess(pm_l.rel_frob, tol)


if __name__ == "__main__":
    unittest.main()
