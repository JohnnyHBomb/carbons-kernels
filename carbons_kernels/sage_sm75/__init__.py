"""SM 7.5 (Turing) SageAttention-1 (`IMMA.8816.S8.S8` + `HMMA.1688.F32` + K-smoothing + 2^E V micro-scaling)."""

from .turing_sage_sm75 import (
    OutDtypeArg,
    load_extension,
    sage_quantize_k,
    sage_quantize_q,
    turing_sage_attention,
)

__all__ = [
    "OutDtypeArg",
    "load_extension",
    "sage_quantize_k",
    "sage_quantize_q",
    "turing_sage_attention",
]
