"""Carbon's Kernels — SM 7.5 (Turing) CUDA Tensor Core kernel pack."""

__version__ = "0.1.0"

KERNEL_MODULES = (
    "bf16_tc",
    "fp8_tc",
    "mxfp4_tc",
    "bf16_sdpa",
    "sage_sm75",
    "int8_tc",
)

__all__ = ["__version__", "KERNEL_MODULES"]
