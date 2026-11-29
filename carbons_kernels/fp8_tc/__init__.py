"""SM 7.5 (Turing) lossless register-unpack Ada FP8 (`E4M3` / `E5M2`) Tensor Core GEMM & Linear."""

from .turing_fp8_tc import (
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

__all__ = [
    "TuringFP8FrozenLinearFunction",
    "TuringFP8Linear",
    "concat_fp8_linear_weights",
    "load_extension",
    "quantize_fp8_block128",
    "quantize_fp8_per_channel",
    "quantize_fp8_per_tensor",
    "turing_fp8_block128_gemm",
    "turing_fp8_gate_up_swiglu_pack_prepacked_x",
    "turing_fp8_gemm",
    "turing_fp8_linear_prepacked_x",
    "turing_fp8_qkv_prepacked_x",
    "unpack_fp8_to_fp16",
]
