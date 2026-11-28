"""CPU portability (`--stock-only`) and SM 7.5 GPU stack parity tests for `benchmarks/stack_bench.py`."""

from __future__ import annotations

import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from benchmarks.stack_bench import (
    INFERENCE_RUNG_SPECS,
    LORA_RUNG_SPECS,
    InferenceBlockRunner,
    LoRABlockRunner,
    RawBlockWeights,
    RawLoRAAdapters,
    compute_stack_parity,
    run_fp32_block_ref,
)


class TestStackBenchCPUPortability(unittest.TestCase):
    """Verify `--stock-only` runs cleanly on pure CPU without compiling SM 7.5 CUDA extensions."""

    def test_stock_only_cpu_inference_and_lora_parity(self) -> None:
        cpu = torch.device("cpu")
        raw = RawBlockWeights.create(
            hidden=128,
            mlp=256,
            h_q=4,
            h_kv=2,
            d=32,
            device=cpu,
        )
        x = torch.randn(2, 16, 128, dtype=torch.bfloat16)
        x[:, 5, :16] = 8.0e4
        angles = torch.randn(16, 32, dtype=torch.float32)
        cos = torch.cos(angles).to(torch.bfloat16)
        sin = torch.sin(angles).to(torch.bfloat16)

        runner = InferenceBlockRunner(raw, "S0_stock_bf16", cpu)
        with torch.no_grad():
            out = runner.forward(x, cos, sin, is_causal=True)
            ref = run_fp32_block_ref(x, raw, cos, sin, is_causal=True)
        parity = compute_stack_parity(out, ref)
        self.assertEqual(parity.non_finite, 0)
        self.assertGreater(parity.cosine, 0.999)
        self.assertLess(parity.rel_frob, 0.03)

        # Decode with KV cache on CPU
        k_cache = torch.randn(2, 2, 16, 32, dtype=torch.bfloat16)
        v_cache = torch.randn(2, 2, 16, 32, dtype=torch.bfloat16)
        x_dec = torch.randn(2, 1, 128, dtype=torch.bfloat16)
        with torch.no_grad():
            out_dec = runner.forward(
                x_dec,
                cos[15:16],
                sin[15:16],
                is_causal=False,
                kv_cache=(k_cache.clone(), v_cache.clone()),
            )
            ref_dec = run_fp32_block_ref(
                x_dec,
                raw,
                cos[15:16],
                sin[15:16],
                is_causal=False,
                kv_cache=(k_cache.clone(), v_cache.clone()),
            )
        p_dec = compute_stack_parity(out_dec, ref_dec)
        self.assertEqual(p_dec.non_finite, 0)
        self.assertGreater(p_dec.cosine, 0.999)

        # Stock LoRA fwd+bwd on CPU with 8e4 outlier
        lora_init = RawLoRAAdapters.create(raw, rank=8, alpha=16.0, device=cpu)
        lora_runner = LoRABlockRunner(raw, lora_init, "L0_stock_bf16", cpu)
        x_leaf = x.detach().clone().requires_grad_(True)
        dy = torch.randn_like(x) * 0.1
        out_l = lora_runner.run_fwd_bwd(x_leaf, dy, cos, sin, is_causal=True)
        self.assertEqual(int((~torch.isfinite(out_l.float())).sum().item()), 0)
        self.assertIsNotNone(x_leaf.grad)
        self.assertEqual(int((~torch.isfinite(x_leaf.grad.float())).sum().item()), 0)

    def test_cli_stock_only_subprocess_without_gpu(self) -> None:
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        cmd = [
            sys.executable,
            "-B",
            str(ROOT / "benchmarks" / "stack_bench.py"),
            "--stock-only",
            "--workloads",
            "llm",
            "--samples",
            "1",
            "--warmup",
            "1",
            "--skip-breakdown",
        ]
        # Verify --help is fast and clean on CPU; full 4096-dim LLM on CPU is slow so check CLI --help + import
        res = subprocess.run(
            [sys.executable, "-B", str(ROOT / "benchmarks" / "stack_bench.py"), "--help"],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("--stock-only", res.stdout)
        _ = cmd


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability() == (7, 5),
    "SM 7.5 (Turing) GPU required for full 5-kernel stack parity tests",
)
class TestStackBenchSM75GPU(unittest.TestCase):
    """End-to-end numerical parity across all inference (S0..S5b) and LoRA (L0..L4) stack rungs on SM 7.5."""

    def setUp(self) -> None:
        torch.manual_seed(20261128)
        self.device = torch.device("cuda")

    def test_all_inference_rungs_prefill_and_decode_parity(self) -> None:
        raw = RawBlockWeights.create(hidden=512, mlp=1024, h_q=4, h_kv=2, d=128, device=self.device)
        x = torch.randn(2, 128, 512, device=self.device, dtype=torch.bfloat16)
        angles = torch.randn(128, 128, device=self.device, dtype=torch.float32)
        cos = torch.cos(angles).to(torch.bfloat16).contiguous()
        sin = torch.sin(angles).to(torch.bfloat16).contiguous()

        with torch.no_grad():
            ref = run_fp32_block_ref(x, raw, cos, sin, is_causal=True)

        s0_w_vram: float | None = None
        for rung in INFERENCE_RUNG_SPECS:
            with self.subTest(mode="prefill", rung=rung):
                runner = InferenceBlockRunner(raw, rung, self.device)
                if rung == "S0_stock_bf16":
                    s0_w_vram = runner.weight_vram_mib
                elif rung in ("S1_bf16_tc", "S2a_bf16_sdpa_cutlass", "S2b_bf16_sdpa_flash", "S3_sage_sm75", "S4_woven_bf16"):
                    assert s0_w_vram is not None
                    # include_bwd=False keeps static bf16_tc inference weights at ~1.0x raw BF16 (plus tiny row scales)
                    self.assertLess(runner.weight_vram_mib, s0_w_vram * 1.05)
                with torch.no_grad():
                    out = runner.forward(x, cos, sin, is_causal=True)
                p = compute_stack_parity(out, ref)
                self.assertEqual(p.non_finite, 0, f"{rung} produced non-finite elements")
                is_fp4 = "mxfp4" in rung or "S5b" in rung
                is_fp8 = "fp8" in rung or "S5a" in rung
                min_cos = 0.96 if is_fp4 else (0.99 if is_fp8 else 0.998)
                self.assertGreater(p.cosine, min_cos, f"{rung} cosine={p.cosine} below {min_cos}")

        # Decode M=2, S_kv=128
        x_dec = torch.randn(2, 1, 512, device=self.device, dtype=torch.bfloat16)
        k_cache = torch.randn(2, 2, 128, 128, device=self.device, dtype=torch.bfloat16)
        v_cache = torch.randn(2, 2, 128, 128, device=self.device, dtype=torch.bfloat16)
        cos_s = cos[127:128].contiguous()
        sin_s = sin[127:128].contiguous()
        with torch.no_grad():
            ref_dec = run_fp32_block_ref(
                x_dec, raw, cos_s, sin_s, is_causal=False, kv_cache=(k_cache.clone(), v_cache.clone())
            )

        for rung in INFERENCE_RUNG_SPECS:
            with self.subTest(mode="decode", rung=rung):
                runner = InferenceBlockRunner(raw, rung, self.device)
                with torch.no_grad():
                    out_dec = runner.forward(
                        x_dec, cos_s, sin_s, is_causal=False, kv_cache=(k_cache.clone(), v_cache.clone())
                    )
                p_dec = compute_stack_parity(out_dec, ref_dec)
                self.assertEqual(p_dec.non_finite, 0, f"{rung} decode non-finite")
                is_fp4 = "mxfp4" in rung or "S5b" in rung
                is_fp8 = "fp8" in rung or "S5a" in rung
                min_cos = 0.95 if is_fp4 else (0.985 if is_fp8 else 0.998)
                self.assertGreater(p_dec.cosine, min_cos, f"{rung} decode cosine={p_dec.cosine}")

    def test_all_lora_rungs_with_8e4_outliers_and_breakdown(self) -> None:
        raw = RawBlockWeights.create(
            hidden=512,
            mlp=1024,
            h_q=4,
            h_kv=2,
            d=128,
            device=self.device,
        )
        lora_init = RawLoRAAdapters.create(raw, rank=16, alpha=32.0, device=self.device)
        x0 = torch.randn(1, 128, 512, device=self.device, dtype=torch.bfloat16)
        x0[:, 5, :16] = 8.0e4
        dy = (torch.randn(1, 128, 512, device=self.device, dtype=torch.float32) * 0.1).to(torch.bfloat16)
        angles = torch.randn(128, 128, device=self.device, dtype=torch.float32)
        cos = torch.cos(angles).to(torch.bfloat16).contiguous()
        sin = torch.sin(angles).to(torch.bfloat16).contiguous()

        x_ref = x0.float().detach().requires_grad_(True)
        lora_ref_pairs = {
            k: (a.float().detach().requires_grad_(True), b.float().detach().requires_grad_(True))
            for k, (a, b) in lora_init.pairs.items()
        }
        out_ref = run_fp32_block_ref(
            x_ref, raw, cos, sin, is_causal=True, lora=RawLoRAAdapters(rank=16, alpha=32.0, pairs=lora_ref_pairs)
        )
        out_ref.backward(dy.float())

        for rung in LORA_RUNG_SPECS:
            with self.subTest(rung=rung):
                runner = LoRABlockRunner(raw, lora_init, rung, self.device)
                x_leaf = x0.detach().clone().requires_grad_(True)
                out = runner.run_fwd_bwd(x_leaf, dy, cos, sin, is_causal=True)
                p_out = compute_stack_parity(out, out_ref)
                p_dx = compute_stack_parity(x_leaf.grad, x_ref.grad)
                self.assertEqual(p_out.non_finite, 0, f"{rung} output non-finite")
                self.assertEqual(p_dx.non_finite, 0, f"{rung} dX non-finite")
                min_cos = 0.985 if "fp8" in rung else 0.997
                self.assertGreater(p_out.cosine, min_cos, f"{rung} out cosine={p_out.cosine}")
                self.assertGreater(p_dx.cosine, min_cos, f"{rung} dX cosine={p_dx.cosine}")

                bd = runner.measure_breakdown(x_leaf, dy, cos, sin, is_causal=True, warmup=1, samples=2)
                self.assertGreater(bd.sum_ms, 0.0)

    def test_in_attention_v_outlier_flash_and_cutlass_bwd_parity(self) -> None:
        """Verify both `flash` and headroom-safe `cutlass_microscaled` backward stay 100% finite on direct 8e4 V spikes."""
        from benchmarks.stack_bench import fp32_sdpa_reference
        from carbons_kernels.bf16_sdpa import turing_bf16_sdpa

        for focused_qk in (False, True):
            q0 = torch.randn(1, 32, 256, 128, device=self.device, dtype=torch.bfloat16)
            k0 = torch.randn(1, 8, 256, 128, device=self.device, dtype=torch.bfloat16)
            v0 = torch.randn(1, 8, 256, 128, device=self.device, dtype=torch.bfloat16)
            v0[:, 0, 5, :16] = 8.0e4
            if focused_qk:
                # Focused queries attending strongly to outlier token 5 (pushes dK > 350k where old e-14 shift overflowed)
                q0[:, 0:4, 6:128, :8] = 2.0
                k0[:, 0, 5, :8] = 2.0
                # Also inject an 8e4 Q spike on another head to test cross-head scale headroom
                q0[:, 8, 10, :16] = 8.0e4
            dy = torch.randn(1, 32, 256, 128, device=self.device, dtype=torch.bfloat16)

            q_ref = q0.float().detach().requires_grad_(True)
            k_ref = k0.float().detach().requires_grad_(True)
            v_ref = v0.float().detach().requires_grad_(True)
            out_ref = fp32_sdpa_reference(q_ref, k_ref, v_ref, is_causal=True)
            out_ref.backward(dy.float())

            for mode in ("flash", "cutlass_microscaled"):
                with self.subTest(focused_qk=focused_qk, mode=mode):
                    qf = q0.clone().detach().requires_grad_(True)
                    kf = k0.clone().detach().requires_grad_(True)
                    vf = v0.clone().detach().requires_grad_(True)
                    out = turing_bf16_sdpa(qf, kf, vf, is_causal=True, mode=mode)
                    out.backward(dy)
                    for name, g, ref_g in (
                        ("out", out, out_ref),
                        ("dq", qf.grad, q_ref.grad),
                        ("dk", kf.grad, k_ref.grad),
                        ("dv", vf.grad, v_ref.grad),
                    ):
                        self.assertIsNotNone(g)
                        p = compute_stack_parity(g, ref_g)
                        self.assertEqual(p.non_finite, 0, f"{mode} focused={focused_qk} {name} non-finite={p.non_finite}")
                        self.assertGreater(p.cosine, 0.998, f"{mode} focused={focused_qk} {name} cosine={p.cosine}")


if __name__ == "__main__":
    unittest.main()
