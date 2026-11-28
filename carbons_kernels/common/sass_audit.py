"""Portable cuobjdump SASS / Tensor Core / register-spill auditor for SM 7.5 extensions."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SassAuditResult:
    so_name: str
    hmma_1688_f32: int
    imma_8816_s32: int
    imma_8832_s32: int
    ldsm: int
    ldg_128: int
    sts_128: int
    stl_spills: int
    ldl_spills: int
    resource_usage: str

    def format_report(self) -> str:
        lines = [
            f"so_file: {self.so_name}",
            f"HMMA.1688.F32_count: {self.hmma_1688_f32}",
            f"IMMA.8816.S32_count: {self.imma_8816_s32}",
            f"IMMA.8832.S32_count: {self.imma_8832_s32}",
            f"LDSM_count: {self.ldsm}",
            f"LDG.E.128_count: {self.ldg_128}",
            f"STS.128_count: {self.sts_128}",
            f"STL_spill_stores: {self.stl_spills}",
            f"LDL_spill_loads: {self.ldl_spills}",
            "--- resource usage ---",
            self.resource_usage.strip(),
        ]
        return "\n".join(lines) + "\n"


def find_cuobjdump() -> str:
    found = shutil.which("cuobjdump")
    if found:
        return found
    for candidate in ("/opt/cuda/bin/cuobjdump", "/usr/local/cuda/bin/cuobjdump"):
        if Path(candidate).is_file():
            return candidate
    raise FileNotFoundError("cuobjdump not found in PATH or standard CUDA bin directories")


def audit_so_file(so_path: Path) -> SassAuditResult:
    cuobjdump = find_cuobjdump()
    sass = subprocess.run(
        [cuobjdump, "-sass", str(so_path)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    res = subprocess.run(
        [cuobjdump, "-res-usage", str(so_path)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return SassAuditResult(
        so_name=so_path.name,
        hmma_1688_f32=sass.count("HMMA.1688.F32"),
        imma_8816_s32=sass.count("IMMA.8816.S32"),
        imma_8832_s32=sass.count("IMMA.8832.S32"),
        ldsm=sass.count("LDSM"),
        ldg_128=sass.count("LDG.E.128"),
        sts_128=sass.count("STS.128"),
        stl_spills=sass.count("STL"),
        ldl_spills=sass.count("LDL"),
        resource_usage=res,
    )
