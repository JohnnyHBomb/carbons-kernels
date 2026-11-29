"""Pure-CPU packaging and public-repo hygiene checks for carbons-kernels."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

FORBIDDEN_PATTERNS = (
    re.compile(r"\b100\.\d+\.\d+\.\d+\b"),
    re.compile(r"/home/johnho"),
    re.compile(r"\bpegasus-rtx8000\b|\bcaprica-titans\b|\badama-3090\b|\bstarbuck-t4s\b"),
)


class TestPackagingAndHygiene(unittest.TestCase):
    def test_public_metadata_import(self) -> None:
        import carbons_kernels

        self.assertEqual(carbons_kernels.__version__, "0.1.0")
        self.assertIn("bf16_tc", carbons_kernels.KERNEL_MODULES)
        self.assertIn("fp8_tc", carbons_kernels.KERNEL_MODULES)
        self.assertIn("mxfp4_tc", carbons_kernels.KERNEL_MODULES)
        self.assertIn("bf16_sdpa", carbons_kernels.KERNEL_MODULES)
        self.assertIn("sage_sm75", carbons_kernels.KERNEL_MODULES)
        self.assertIn("int8_tc", carbons_kernels.KERNEL_MODULES)

    def test_bf16_cuda_source_present(self) -> None:
        cu_path = ROOT / "carbons_kernels" / "bf16_tc" / "csrc" / "sm75_bf16_tc.cu"
        self.assertTrue(cu_path.is_file())
        text = cu_path.read_text(encoding="utf-8")
        self.assertIn("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32", text)

    def test_no_private_hostnames_or_paths_in_tracked_files(self) -> None:
        for path in ROOT.rglob("*"):
            if not path.is_file():
                continue
            if any(part in {".git", "build-ext", "__pycache__", ".venv"} for part in path.parts):
                continue
            if path == Path(__file__).resolve():
                continue
            if path.suffix in {".so", ".o", ".cubin", ".pyc"}:
                continue
            content = path.read_text(encoding="utf-8", errors="ignore")
            for pat in FORBIDDEN_PATTERNS:
                match = pat.search(content)
                self.assertIsNone(
                    match,
                    f"Forbidden private pattern {pat.pattern!r} found in {path.relative_to(ROOT)}",
                )


if __name__ == "__main__":
    unittest.main()
