// SM 7.5 (Turing) Direct Per-Row INT8 Weight Linear / GEMM Kernels:
//   1. Single-pass outlier-safe dynamic BF16/FP16 -> INT8 row-wise activation quantization
//      (quantize_to_int8_rowscale: +-8e4 and full FP32/BF16 exponent range safe).
//   2. Mode 1 ("w8a8_imma"):
//      - "w8a8_imma_fused": Spill-free SM 7.5 2x-rate IMMA.8816.S8.S8 + LDSM.x4 tiled GEMM
//        with double-buffered 32 KiB XOR-swizzled shared memory and fused
//        (acc_i32 * (s_x[m] * w_scale[n]) + bias[n] -> BF16/FP16/FP32) epilogue (0 bytes int32 HBM).
//      - "w8a8_imma_cublas": Tiled-M/N cublasGemmEx(CUDA_R_8I -> CUDA_R_32I, CUBLAS_COMPUTE_32I)
//        into bounded int32 workspace + vectorized int4 rescale/bias epilogue.
//   3. Mode 2 ("w8a16_hmma"):
//      - Branchless bit-exact SWAR int8 -> fp16 register unpack ((0x6400 | (u ^ 0x80)) - 1152.0
//        via LOP3 + PRMT + HADD2, 0 bytes unpacked weight buffer in HBM) + HMMA.1688.F32 + LDSM
//        + exact 2^E BF16 micro-scaling + fused (s_x[m] * w_scale[n] + bias[n]) epilogue.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <tuple>

namespace {

constexpr int64_t MAX_DIM = 1LL << 30;
constexpr int BK_IMMA = 64;   // 64 int8 bytes = 32 b16s per row
constexpr int BK_HMMA = 32;   // 32 fp16 elements = 32 b16s per row

// Scalar / output dtype codes
constexpr int DTYPE_FP16 = 0;
constexpr int DTYPE_BF16 = 1;
constexpr int DTYPE_FP32 = 2;

struct alignas(16) RawVec8U16 {
    uint16_t u[8];
};

// ============================================================================
// Bit-Exact Numeric & SWAR Conversion Helpers
// ============================================================================

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t raw) {
    return __uint_as_float(static_cast<uint32_t>(raw) << 16);
}

__device__ __forceinline__ float fp16_bits_to_f32(uint16_t raw) {
    half h = *reinterpret_cast<const half*>(&raw);
    return __half2float(h);
}

template <bool IS_BF16>
__device__ __forceinline__ float bits16_to_f32(uint16_t raw) {
    if constexpr (IS_BF16) {
        return bf16_bits_to_f32(raw);
    } else {
        return fp16_bits_to_f32(raw);
    }
}

__device__ __forceinline__ float exp2_clamped(int exp_unbiased) {
    int e = exp_unbiased < -126 ? -126 : (exp_unbiased > 126 ? 126 : exp_unbiased);
    uint32_t bits = static_cast<uint32_t>(127 + e) << 23;
    return __uint_as_float(bits);
}

__device__ __forceinline__ int compute_bf16_pow2_shift(uint16_t max_abs_bits) {
    if (max_abs_bits == 0u) {
        return 0;
    }
    int biased = static_cast<int>(max_abs_bits >> 7);
    int e_unbiased = (biased == 0) ? -126 : (biased - 127);
    int shift = e_unbiased - 14;
    return shift < -126 ? -126 : (shift > 113 ? 113 : shift);
}

__device__ __forceinline__ uint16_t vec8_bf16_max_abs(const RawVec8U16& v) {
    uint16_t m0 = max(static_cast<uint16_t>(v.u[0] & 0x7FFFu), static_cast<uint16_t>(v.u[1] & 0x7FFFu));
    uint16_t m1 = max(static_cast<uint16_t>(v.u[2] & 0x7FFFu), static_cast<uint16_t>(v.u[3] & 0x7FFFu));
    uint16_t m2 = max(static_cast<uint16_t>(v.u[4] & 0x7FFFu), static_cast<uint16_t>(v.u[5] & 0x7FFFu));
    uint16_t m3 = max(static_cast<uint16_t>(v.u[6] & 0x7FFFu), static_cast<uint16_t>(v.u[7] & 0x7FFFu));
    return max(max(m0, m1), max(m2, m3));
}

__device__ __forceinline__ uint4 convert_bf16_vec8_scaled(const RawVec8U16& v, float inv_scale) {
    __half2 h0 = __floats2half2_rn(bf16_bits_to_f32(v.u[0]) * inv_scale, bf16_bits_to_f32(v.u[1]) * inv_scale);
    __half2 h1 = __floats2half2_rn(bf16_bits_to_f32(v.u[2]) * inv_scale, bf16_bits_to_f32(v.u[3]) * inv_scale);
    __half2 h2 = __floats2half2_rn(bf16_bits_to_f32(v.u[4]) * inv_scale, bf16_bits_to_f32(v.u[5]) * inv_scale);
    __half2 h3 = __floats2half2_rn(bf16_bits_to_f32(v.u[6]) * inv_scale, bf16_bits_to_f32(v.u[7]) * inv_scale);
    uint4 out;
    out.x = *reinterpret_cast<uint32_t*>(&h0);
    out.y = *reinterpret_cast<uint32_t*>(&h1);
    out.z = *reinterpret_cast<uint32_t*>(&h2);
    out.w = *reinterpret_cast<uint32_t*>(&h3);
    return out;
}

// Branchless bit-exact SWAR signed int8 -> IEEE float16 register unpack on SM 7.5:
// For signed b in [-128, 127] (two's complement byte u), (u ^ 0x80) == b + 128 in [0, 255].
// Placing (u ^ 0x80) into the low 8 mantissa bits of 0x6400 (2^10 = 1024.0) constructs
// exact FP16 (1152.0 + b); adding -1152.0 (0xE480) via HADD2 yields exact FP16(b) across
// all 256 byte values [-128, +127] (including b=0 -> +0.0) in 1.25 instructions/element!
__device__ __forceinline__ void unpack_s8x4_to_h2x2(
    uint32_t p4, uint32_t& h01, uint32_t& h23) {
    const uint32_t x4 = p4 ^ 0x80808080u;
    uint32_t u01, u23;
    asm("prmt.b32 %0, %1, %2, 0x4140;" : "=r"(u01) : "r"(x4), "r"(0x00000064u));
    asm("prmt.b32 %0, %1, %2, 0x4342;" : "=r"(u23) : "r"(x4), "r"(0x00000064u));
    const uint32_t kNeg1152 = 0xE480E480u;
    __half2 r01 = __hadd2(
        *reinterpret_cast<const __half2*>(&u01),
        *reinterpret_cast<const __half2*>(&kNeg1152));
    __half2 r23 = __hadd2(
        *reinterpret_cast<const __half2*>(&u23),
        *reinterpret_cast<const __half2*>(&kNeg1152));
    h01 = *reinterpret_cast<uint32_t*>(&r01);
    h23 = *reinterpret_cast<uint32_t*>(&r23);
}

__device__ __forceinline__ void unpack_s8x16_to_fp16x16(
    const uint4& raw16, uint4& out_lo, uint4& out_hi) {
    unpack_s8x4_to_h2x2(raw16.x, out_lo.x, out_lo.y);
    unpack_s8x4_to_h2x2(raw16.y, out_lo.z, out_lo.w);
    unpack_s8x4_to_h2x2(raw16.z, out_hi.x, out_hi.y);
    unpack_s8x4_to_h2x2(raw16.w, out_hi.z, out_hi.w);
}

__device__ __forceinline__ float compute_s8_inv_scale(float amax) {
    if (!(amax > 0.0f)) {
        return 0.0f;
    }
    if (amax < 1.0e-30f) {
        return 127.0f / (amax * 1.0e30f);
    }
    return 127.0f / amax;
}

__device__ __forceinline__ uint8_t quant_s8_elem(float x, float amax, float inv_s) {
    if (!(amax > 0.0f)) {
        return 0u;
    }
    float scaled = (amax < 1.0e-30f) ? ((x * 1.0e30f) * inv_s) : (x * inv_s);
    int q = __float2int_rn(scaled);
    q = q < -127 ? -127 : (q > 127 ? 127 : q);
    return static_cast<uint8_t>(static_cast<int8_t>(q));
}

template <bool IS_BF16>
__device__ __forceinline__ uint2 quant_vec8_u16_to_s8x8(
    const RawVec8U16& v, float amax, float inv_s) {
    uint32_t lo =
        static_cast<uint32_t>(quant_s8_elem(bits16_to_f32<IS_BF16>(v.u[0]), amax, inv_s)) |
        (static_cast<uint32_t>(quant_s8_elem(bits16_to_f32<IS_BF16>(v.u[1]), amax, inv_s)) << 8) |
        (static_cast<uint32_t>(quant_s8_elem(bits16_to_f32<IS_BF16>(v.u[2]), amax, inv_s)) << 16) |
        (static_cast<uint32_t>(quant_s8_elem(bits16_to_f32<IS_BF16>(v.u[3]), amax, inv_s)) << 24);
    uint32_t hi =
        static_cast<uint32_t>(quant_s8_elem(bits16_to_f32<IS_BF16>(v.u[4]), amax, inv_s)) |
        (static_cast<uint32_t>(quant_s8_elem(bits16_to_f32<IS_BF16>(v.u[5]), amax, inv_s)) << 8) |
        (static_cast<uint32_t>(quant_s8_elem(bits16_to_f32<IS_BF16>(v.u[6]), amax, inv_s)) << 16) |
        (static_cast<uint32_t>(quant_s8_elem(bits16_to_f32<IS_BF16>(v.u[7]), amax, inv_s)) << 24);
    return make_uint2(lo, hi);
}

__device__ __forceinline__ float load_typed_elem(const void* ptr, int dtype_code, int64_t idx) {
    if (ptr == nullptr) {
        return 0.0f;
    }
    if (dtype_code == DTYPE_FP32) {
        return __ldg(static_cast<const float*>(ptr) + idx);
    }
    if (dtype_code == DTYPE_BF16) {
        return bf16_bits_to_f32(__ldg(static_cast<const uint16_t*>(ptr) + idx));
    }
    return fp16_bits_to_f32(__ldg(static_cast<const uint16_t*>(ptr) + idx));
}

__device__ __forceinline__ void store_out_pair(
    void* C, int out_dtype_code, int r, int c0, int N, float v0, float v1) {
    const int64_t base = static_cast<int64_t>(r) * N + c0;
    if (out_dtype_code == DTYPE_FP32) {
        float* dst = static_cast<float*>(C);
        if ((N & 1) == 0 && c0 + 1 < N) {
            *reinterpret_cast<float2*>(dst + base) = make_float2(v0, v1);
        } else {
            if (c0 < N) dst[base] = v0;
            if (c0 + 1 < N) dst[base + 1] = v1;
        }
    } else if (out_dtype_code == DTYPE_BF16) {
        __nv_bfloat16* dst = static_cast<__nv_bfloat16*>(C);
        if ((N & 1) == 0 && c0 + 1 < N) {
            *reinterpret_cast<__nv_bfloat162*>(dst + base) = __floats2bfloat162_rn(v0, v1);
        } else {
            if (c0 < N) dst[base] = __float2bfloat16_rn(v0);
            if (c0 + 1 < N) dst[base + 1] = __float2bfloat16_rn(v1);
        }
    } else {
        half* dst = static_cast<half*>(C);
        if ((N & 1) == 0 && c0 + 1 < N) {
            *reinterpret_cast<__half2*>(dst + base) = __floats2half2_rn(v0, v1);
        } else {
            if (c0 < N) dst[base] = __float2half_rn(v0);
            if (c0 + 1 < N) dst[base + 1] = __float2half_rn(v1);
        }
    }
}

// ============================================================================
// Shared Memory XOR Swizzle & SM 7.5 PTX Tensor Core / LDSM Helpers
// ============================================================================

// 32-b16 row stride (64 bytes/row: 64x int8 for IMMA or 32x fp16 for HMMA).
// XORs 8-b16 (16-byte) sector index with ((row >> 1) & 3), giving 0 bank conflicts
// on both STS.128 global-to-shared stores and LDSM.x2 / LDSM.x4 shared-to-register loads!
__device__ __forceinline__ int swiz32_b16_offset(int row, int col_b16) {
    return row * 32 + (col_b16 ^ (((row >> 1) & 3) << 3));
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t (&r)[2], const void* smem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r[0]), "=r"(r[1])
        : "r"(smem_addr)
    );
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* smem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(smem_addr)
    );
}

__device__ __forceinline__ void mma_m8n8k16_s32(
    int32_t (&d)[2], uint32_t a0, uint32_t b0, const int32_t (&c)[2]) {
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1}, {%2}, {%3}, {%4, %5};\n"
        : "=r"(d[0]), "=r"(d[1])
        : "r"(a0), "r"(b0), "r"(c[0]), "r"(c[1])
    );
}

__device__ __forceinline__ void mma_m16n8k8_f32(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0, const float (&c)[4]) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a0), "r"(a1), "r"(b0), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3])
    );
}

__device__ __forceinline__ uint4 load_s8_vec16_generic(
    const int8_t* base, int row, int col, int max_rows, int max_cols, bool aligned16) {
    uint4 v{0u, 0u, 0u, 0u};
    if (row < max_rows) {
        const uint8_t* row_ptr = reinterpret_cast<const uint8_t*>(base) +
                                 static_cast<int64_t>(row) * max_cols + col;
        if (aligned16 && (col + 16 <= max_cols)) {
            v = __ldg(reinterpret_cast<const uint4*>(row_ptr));
        } else {
            uint8_t* dst = reinterpret_cast<uint8_t*>(&v);
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                dst[i] = (col + i < max_cols) ? __ldg(row_ptr + i) : 0u;
            }
        }
    }
    return v;
}

__device__ __forceinline__ RawVec8U16 load_u16_vec8_generic(
    const uint16_t* base, int row, int col, int max_rows, int max_cols, bool aligned16) {
    RawVec8U16 v{};
    if (row < max_rows) {
        const uint16_t* row_ptr = base + static_cast<int64_t>(row) * max_cols + col;
        if (aligned16 && (col + 8 <= max_cols)) {
            *reinterpret_cast<uint4*>(&v) = __ldg(reinterpret_cast<const uint4*>(row_ptr));
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                v.u[i] = (col + i < max_cols) ? __ldg(row_ptr + i) : 0u;
            }
        }
    }
    return v;
}

// ============================================================================
// 1. Dynamic Per-Row BF16/FP16 -> INT8 Activation Quantization & 2^E BF16 Pack
// ============================================================================

// Single-pass register-resident row quantizer for aligned K <= 2048 * PASSES (up to 16,384).
// Reads X from HBM ONCE (LDG.E.128) and writes X_int8 ONCE, cutting quantization HBM traffic by 40%.
template <bool IS_BF16, int PASSES>
__global__ __launch_bounds__(256) void quantize_rowwise_int8_reg_kernel(
    const uint16_t* __restrict__ in_u16,
    int8_t* __restrict__ out_s8,
    float* __restrict__ out_scales,
    int64_t rows,
    int64_t cols) {

    __shared__ float warp_max[8];
    __shared__ float s_amax;
    __shared__ float s_inv;

    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const int tid = threadIdx.x;
    const uint16_t* r_in = in_u16 + row * cols;
    uint8_t* r_out = reinterpret_cast<uint8_t*>(out_s8) + row * cols;

    RawVec8U16 regs[PASSES];
    float amax = 0.0f;

    #pragma unroll
    for (int p = 0; p < PASSES; ++p) {
        const int64_t c = static_cast<int64_t>(p * 256 + tid) * 8;
        if (c < cols) {
            RawVec8U16 v;
            *reinterpret_cast<uint4*>(&v) = __ldg(reinterpret_cast<const uint4*>(r_in + c));
            regs[p] = v;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                amax = fmaxf(amax, fabsf(bits16_to_f32<IS_BF16>(v.u[i])));
            }
        }
    }

    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
    }
    if ((tid & 31) == 0) {
        warp_max[tid >> 5] = amax;
    }
    __syncthreads();

    if (tid == 0) {
        float gm = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            gm = fmaxf(gm, warp_max[w]);
        }
        out_scales[row] = (gm > 0.0f) ? (gm * (1.0f / 127.0f)) : 0.0f;
        s_amax = gm;
        s_inv = compute_s8_inv_scale(gm);
    }
    __syncthreads();

    const float gm = s_amax;
    const float inv_s = s_inv;

    #pragma unroll
    for (int p = 0; p < PASSES; ++p) {
        const int64_t c = static_cast<int64_t>(p * 256 + tid) * 8;
        if (c < cols) {
            *reinterpret_cast<uint2*>(r_out + c) = quant_vec8_u16_to_s8x8<IS_BF16>(regs[p], gm, inv_s);
        }
    }
}

// Streaming row quantizer fallback for arbitrary K (unaligned K, odd K, or K > 16,384).
template <bool IS_BF16>
__global__ __launch_bounds__(256) void quantize_rowwise_int8_stream_kernel(
    const uint16_t* __restrict__ in_u16,
    int8_t* __restrict__ out_s8,
    float* __restrict__ out_scales,
    int64_t rows,
    int64_t cols,
    bool aligned8) {

    __shared__ float warp_max[8];
    __shared__ float s_amax;
    __shared__ float s_inv;

    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const int tid = threadIdx.x;
    const uint16_t* r_in = in_u16 + row * cols;
    uint8_t* r_out = reinterpret_cast<uint8_t*>(out_s8) + row * cols;

    float amax = 0.0f;
    if (aligned8) {
        for (int64_t c = static_cast<int64_t>(tid) * 8; c < cols; c += 256 * 8) {
            RawVec8U16 v;
            *reinterpret_cast<uint4*>(&v) = __ldg(reinterpret_cast<const uint4*>(r_in + c));
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                amax = fmaxf(amax, fabsf(bits16_to_f32<IS_BF16>(v.u[i])));
            }
        }
    } else {
        for (int64_t c = tid; c < cols; c += 256) {
            amax = fmaxf(amax, fabsf(bits16_to_f32<IS_BF16>(__ldg(r_in + c))));
        }
    }

    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
    }
    if ((tid & 31) == 0) {
        warp_max[tid >> 5] = amax;
    }
    __syncthreads();

    if (tid == 0) {
        float gm = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            gm = fmaxf(gm, warp_max[w]);
        }
        out_scales[row] = (gm > 0.0f) ? (gm * (1.0f / 127.0f)) : 0.0f;
        s_amax = gm;
        s_inv = compute_s8_inv_scale(gm);
    }
    __syncthreads();

    const float gm = s_amax;
    const float inv_s = s_inv;
    if (aligned8) {
        for (int64_t c = static_cast<int64_t>(tid) * 8; c < cols; c += 256 * 8) {
            RawVec8U16 v;
            *reinterpret_cast<uint4*>(&v) = __ldg(reinterpret_cast<const uint4*>(r_in + c));
            *reinterpret_cast<uint2*>(r_out + c) = quant_vec8_u16_to_s8x8<IS_BF16>(v, gm, inv_s);
        }
    } else {
        for (int64_t c = tid; c < cols; c += 256) {
            r_out[c] = quant_s8_elem(bits16_to_f32<IS_BF16>(__ldg(r_in + c)), gm, inv_s);
        }
    }
}

// Single-pass exact 2^E BF16 -> FP16 row-shift packer for lossless W8A16 HMMA (M > 16).
template <int PASSES>
__global__ __launch_bounds__(256) void pack_bf16_rowscale_reg_kernel(
    const uint16_t* __restrict__ in_bf16,
    half* __restrict__ out_fp16,
    float* __restrict__ out_scales,
    int64_t rows,
    int64_t cols) {

    __shared__ uint16_t warp_max[8];
    __shared__ float s_inv;

    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const int tid = threadIdx.x;
    const uint16_t* r_in = in_bf16 + row * cols;
    half* r_out = out_fp16 + row * cols;

    RawVec8U16 regs[PASSES];
    uint16_t m = 0u;

    #pragma unroll
    for (int p = 0; p < PASSES; ++p) {
        const int64_t c = static_cast<int64_t>(p * 256 + tid) * 8;
        if (c < cols) {
            RawVec8U16 v;
            *reinterpret_cast<uint4*>(&v) = __ldg(reinterpret_cast<const uint4*>(r_in + c));
            regs[p] = v;
            m = max(m, vec8_bf16_max_abs(v));
        }
    }

    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        m = max(m, __shfl_xor_sync(0xffffffffu, m, mask));
    }
    if ((tid & 31) == 0) {
        warp_max[tid >> 5] = m;
    }
    __syncthreads();

    if (tid == 0) {
        uint16_t gm = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            gm = max(gm, warp_max[w]);
        }
        int shift = compute_bf16_pow2_shift(gm);
        out_scales[row] = (gm == 0u) ? 0.0f : exp2_clamped(shift);
        s_inv = exp2_clamped(-shift);
    }
    __syncthreads();

    const float inv_s = s_inv;
    #pragma unroll
    for (int p = 0; p < PASSES; ++p) {
        const int64_t c = static_cast<int64_t>(p * 256 + tid) * 8;
        if (c < cols) {
            *reinterpret_cast<uint4*>(r_out + c) = convert_bf16_vec8_scaled(regs[p], inv_s);
        }
    }
}

__global__ __launch_bounds__(256) void pack_bf16_rowscale_stream_kernel(
    const uint16_t* __restrict__ in_bf16,
    half* __restrict__ out_fp16,
    float* __restrict__ out_scales,
    int64_t rows,
    int64_t cols,
    bool aligned8) {

    __shared__ uint16_t warp_max[8];
    __shared__ float s_inv;

    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const int tid = threadIdx.x;
    const uint16_t* r_in = in_bf16 + row * cols;
    half* r_out = out_fp16 + row * cols;

    uint16_t m = 0u;
    if (aligned8) {
        for (int64_t c = static_cast<int64_t>(tid) * 8; c < cols; c += 256 * 8) {
            RawVec8U16 v;
            *reinterpret_cast<uint4*>(&v) = __ldg(reinterpret_cast<const uint4*>(r_in + c));
            m = max(m, vec8_bf16_max_abs(v));
        }
    } else {
        for (int64_t c = tid; c < cols; c += 256) {
            m = max(m, static_cast<uint16_t>(__ldg(r_in + c) & 0x7FFFu));
        }
    }

    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        m = max(m, __shfl_xor_sync(0xffffffffu, m, mask));
    }
    if ((tid & 31) == 0) {
        warp_max[tid >> 5] = m;
    }
    __syncthreads();

    if (tid == 0) {
        uint16_t gm = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            gm = max(gm, warp_max[w]);
        }
        int shift = compute_bf16_pow2_shift(gm);
        out_scales[row] = (gm == 0u) ? 0.0f : exp2_clamped(shift);
        s_inv = exp2_clamped(-shift);
    }
    __syncthreads();

    const float inv_s = s_inv;
    if (aligned8) {
        for (int64_t c = static_cast<int64_t>(tid) * 8; c < cols; c += 256 * 8) {
            RawVec8U16 v;
            *reinterpret_cast<uint4*>(&v) = __ldg(reinterpret_cast<const uint4*>(r_in + c));
            *reinterpret_cast<uint4*>(r_out + c) = convert_bf16_vec8_scaled(v, inv_s);
        }
    } else {
        for (int64_t c = tid; c < cols; c += 256) {
            r_out[c] = __float2half_rn(bf16_bits_to_f32(__ldg(r_in + c)) * inv_s);
        }
    }
}

__device__ __forceinline__ half unpack_s8x1_to_h1(int8_t b) {
    uint16_t u16 = static_cast<uint16_t>(0x6400u | (static_cast<uint32_t>(static_cast<uint8_t>(b)) ^ 0x80u));
    const uint16_t kNeg1152 = 0xE480u;
    return __hadd(*reinterpret_cast<const half*>(&u16), *reinterpret_cast<const half*>(&kNeg1152));
}

// Standalone vectorized int8 -> fp16 SWAR unpack kernel for exhaustive 256-byte parity tests
__global__ __launch_bounds__(256) void unpack_int8_to_fp16_kernel(
    const int8_t* __restrict__ in_s8,
    half* __restrict__ out_fp16,
    int64_t numel,
    bool aligned16) {

    const int64_t vec_idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    const int64_t base = vec_idx * 16;
    if (base >= numel) {
        return;
    }
    if (aligned16 && base + 16 <= numel) {
        uint4 raw16 = __ldg(reinterpret_cast<const uint4*>(in_s8 + base));
        uint4 lo, hi;
        unpack_s8x16_to_fp16x16(raw16, lo, hi);
        *reinterpret_cast<uint4*>(out_fp16 + base) = lo;
        *reinterpret_cast<uint4*>(out_fp16 + base + 8) = hi;
    } else {
        const int64_t end = min(base + 16, numel);
        for (int64_t i = base; i < end; ++i) {
            out_fp16[i] = unpack_s8x1_to_h1(__ldg(in_s8 + i));
        }
    }
}

// ============================================================================
// 2. Split-K & Tiled-M cuBLAS Int32 Rescale + Bias Epilogue Kernels
// ============================================================================

__global__ __launch_bounds__(256) void reduce_splitk_epilogue_kernel(
    const float* __restrict__ ws_f32,
    const float* __restrict__ scale_a,
    const void* __restrict__ scale_w,
    int w_scale_dtype,
    const void* __restrict__ bias,
    int bias_dtype,
    void* __restrict__ out_c,
    int M, int N, int split_k,
    int out_dtype_code) {

    const int64_t total = static_cast<int64_t>(M) * N;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
         idx < total;
         idx += static_cast<int64_t>(gridDim.x) * 256) {
        float sum = 0.0f;
        for (int s = 0; s < split_k; ++s) {
            sum += ws_f32[static_cast<int64_t>(s) * total + idx];
        }
        const int r = static_cast<int>(idx / N);
        const int c = static_cast<int>(idx % N);
        const float sa = (scale_a != nullptr) ? __ldg(scale_a + r) : 1.0f;
        const float sw = load_typed_elem(scale_w, w_scale_dtype, c);
        float v = sum * (sa * sw);
        if (bias != nullptr) {
            v += load_typed_elem(bias, bias_dtype, c);
        }
        if (out_dtype_code == DTYPE_FP32) {
            static_cast<float*>(out_c)[idx] = v;
        } else if (out_dtype_code == DTYPE_BF16) {
            static_cast<__nv_bfloat16*>(out_c)[idx] = __float2bfloat16_rn(v);
        } else {
            static_cast<half*>(out_c)[idx] = __float2half_rn(v);
        }
    }
}

// Vectorized int4 epilogue for tiled-M/N cublasGemmEx(CUDA_R_8I -> CUDA_R_32I)
__global__ __launch_bounds__(256) void epilogue_cublas_i32_tile_kernel(
    const int32_t* __restrict__ in_i32,
    const float* __restrict__ scale_a,
    const void* __restrict__ scale_w,
    int w_scale_dtype,
    const void* __restrict__ bias,
    int bias_dtype,
    void* __restrict__ out_c,
    int m0, int n0,
    int m_cur, int n_cur,
    int N_full,
    int out_dtype_code) {

    if ((n_cur & 3) == 0 && (N_full & 3) == 0 && ((n0 & 3) == 0)) {
        const int vecs_per_row = n_cur >> 2;
        const int64_t total_vecs = static_cast<int64_t>(m_cur) * vecs_per_row;
        for (int64_t vidx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
             vidx < total_vecs;
             vidx += static_cast<int64_t>(gridDim.x) * 256) {
            const int r_loc = static_cast<int>(vidx / vecs_per_row);
            const int c_loc = static_cast<int>(vidx % vecs_per_row) << 2;
            const int r = m0 + r_loc;
            const int c = n0 + c_loc;
            const float sa = __ldg(scale_a + r);
            const int4 q4 = __ldg(reinterpret_cast<const int4*>(
                in_i32 + static_cast<int64_t>(r_loc) * n_cur + c_loc));

            float sw0 = load_typed_elem(scale_w, w_scale_dtype, c + 0);
            float sw1 = load_typed_elem(scale_w, w_scale_dtype, c + 1);
            float sw2 = load_typed_elem(scale_w, w_scale_dtype, c + 2);
            float sw3 = load_typed_elem(scale_w, w_scale_dtype, c + 3);

            float b0 = (bias != nullptr) ? load_typed_elem(bias, bias_dtype, c + 0) : 0.0f;
            float b1 = (bias != nullptr) ? load_typed_elem(bias, bias_dtype, c + 1) : 0.0f;
            float b2 = (bias != nullptr) ? load_typed_elem(bias, bias_dtype, c + 2) : 0.0f;
            float b3 = (bias != nullptr) ? load_typed_elem(bias, bias_dtype, c + 3) : 0.0f;

            float v0 = fmaf(__int2float_rn(q4.x), sa * sw0, b0);
            float v1 = fmaf(__int2float_rn(q4.y), sa * sw1, b1);
            float v2 = fmaf(__int2float_rn(q4.z), sa * sw2, b2);
            float v3 = fmaf(__int2float_rn(q4.w), sa * sw3, b3);

            const int64_t out_off = static_cast<int64_t>(r) * N_full + c;
            if (out_dtype_code == DTYPE_FP32) {
                *reinterpret_cast<float4*>(static_cast<float*>(out_c) + out_off) =
                    make_float4(v0, v1, v2, v3);
            } else if (out_dtype_code == DTYPE_BF16) {
                __nv_bfloat162 o01 = __floats2bfloat162_rn(v0, v1);
                __nv_bfloat162 o23 = __floats2bfloat162_rn(v2, v3);
                uint2 packed = make_uint2(
                    *reinterpret_cast<uint32_t*>(&o01),
                    *reinterpret_cast<uint32_t*>(&o23));
                *reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(out_c) + out_off) = packed;
            } else {
                __half2 o01 = __floats2half2_rn(v0, v1);
                __half2 o23 = __floats2half2_rn(v2, v3);
                uint2 packed = make_uint2(
                    *reinterpret_cast<uint32_t*>(&o01),
                    *reinterpret_cast<uint32_t*>(&o23));
                *reinterpret_cast<uint2*>(static_cast<half*>(out_c) + out_off) = packed;
            }
        }
    } else {
        const int64_t total = static_cast<int64_t>(m_cur) * n_cur;
        for (int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
             idx < total;
             idx += static_cast<int64_t>(gridDim.x) * 256) {
            const int r_loc = static_cast<int>(idx / n_cur);
            const int c_loc = static_cast<int>(idx % n_cur);
            const int r = m0 + r_loc;
            const int c = n0 + c_loc;
            const float sa = __ldg(scale_a + r);
            const float sw = load_typed_elem(scale_w, w_scale_dtype, c);
            const float b = (bias != nullptr) ? load_typed_elem(bias, bias_dtype, c) : 0.0f;
            const float v = fmaf(__int2float_rn(in_i32[idx]), sa * sw, b);
            const int64_t out_off = static_cast<int64_t>(r) * N_full + c;
            if (out_dtype_code == DTYPE_FP32) {
                static_cast<float*>(out_c)[out_off] = v;
            } else if (out_dtype_code == DTYPE_BF16) {
                static_cast<__nv_bfloat16*>(out_c)[out_off] = __float2bfloat16_rn(v);
            } else {
                static_cast<half*>(out_c)[out_off] = __float2half_rn(v);
            }
        }
    }
}

// ============================================================================
// 3. Mode 1 ("w8a8_imma_fused") — Spill-Free SM 7.5 2x-Rate IMMA.8816.S8.S8
// ============================================================================

template <int BM, int BN, int WM, int WN, int THREADS, int MIN_BLOCKS, bool K_ALIGNED>
__global__ __launch_bounds__(THREADS, MIN_BLOCKS) void sm75_int8_w8a8_imma_kernel(
    const int8_t* __restrict__ A_s8,
    const int8_t* __restrict__ W_s8,
    const float* __restrict__ scale_a,
    const void* __restrict__ scale_w,
    int w_scale_dtype,
    const void* __restrict__ bias,
    int bias_dtype,
    void* __restrict__ C_or_ws,
    int M, int N, int K,
    int grid_m, int grid_n,
    int kt_per_split,
    bool aligned_a,
    bool aligned_w,
    int out_dtype_code) {

    constexpr int WARPS_M = BM / WM;
    constexpr int WARPS_N = BN / WN;
    static_assert(WARPS_M * WARPS_N == THREADS / 32, "Warp tile must partition CTA");

    constexpr int M8_TILES = WM / 8;
    constexpr int N8_TILES = WN / 8;
    constexpr int ROWS_PER_PASS = THREADS / 4;  // 4 threads * 16 bytes = 64 bytes/row
    constexpr int A_PASSES = (BM + ROWS_PER_PASS - 1) / ROWS_PER_PASS;
    constexpr int B_PASSES = (BN + ROWS_PER_PASS - 1) / ROWS_PER_PASS;

    __shared__ alignas(16) uint16_t smem_buf[2 * (BM + BN) * 32];
    uint16_t* const smem_A = smem_buf;
    uint16_t* const smem_B = smem_buf + 2 * BM * 32;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = (warp_id / WARPS_N) * WM;
    const int warp_n = (warp_id % WARPS_N) * WN;

    const int pid = blockIdx.x;
    const int split_id = blockIdx.y;
    const int split_k = gridDim.y;

    int cta_m, cta_n;
    if (K >= 8192 && grid_m > grid_n) {
        // Large-K L2 swizzle: hold 4 N-tiles of W_s8 (~3.5-7 MiB) resident in 6 MiB L2 across M
        constexpr int GROUP_N = 4;
        const int num_pid_in_group = GROUP_N * grid_m;
        const int group_id_cta = pid / num_pid_in_group;
        const int first_pid_n = group_id_cta * GROUP_N;
        const int group_size_n = min(grid_n - first_pid_n, GROUP_N);
        cta_n = (first_pid_n + (pid % group_size_n)) * BN;
        cta_m = ((pid % num_pid_in_group) / group_size_n) * BM;
    } else {
        constexpr int GROUP_M = 8;
        const int num_pid_in_group = GROUP_M * grid_n;
        const int group_id_cta = pid / num_pid_in_group;
        const int first_pid_m = group_id_cta * GROUP_M;
        const int group_size_m = min(grid_m - first_pid_m, GROUP_M);
        cta_m = (first_pid_m + (pid % group_size_m)) * BM;
        cta_n = ((pid % num_pid_in_group) / group_size_m) * BN;
    }

    int32_t acc[M8_TILES][N8_TILES][2];
    #pragma unroll
    for (int mi = 0; mi < M8_TILES; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < N8_TILES; ++ni) {
            acc[mi][ni][0] = 0;
            acc[mi][ni][1] = 0;
        }
    }

    const int num_k_tiles = (K + BK_IMMA - 1) / BK_IMMA;
    const int kt_start = split_id * kt_per_split;
    const int kt_end = min(num_k_tiles, kt_start + kt_per_split);

    const int col_vec = tid & 3;
    const int col_bytes = col_vec * 16;
    const int col_b16 = col_vec * 8;
    const int row_in_pass = tid >> 2;

    uint4 ldg_a[A_PASSES];
    uint4 ldg_b[B_PASSES];

    const uint4* ptr_a[A_PASSES];
    const uint4* ptr_b[B_PASSES];
    bool valid_a[A_PASSES];
    bool valid_b[B_PASSES];

    if constexpr (K_ALIGNED) {
        const int64_t k_off0 = static_cast<int64_t>(kt_start) * BK_IMMA + col_bytes;
        #pragma unroll
        for (int p = 0; p < A_PASSES; ++p) {
            const int r_loc = p * ROWS_PER_PASS + row_in_pass;
            const int g_r = cta_m + r_loc;
            const bool v = (BM >= ROWS_PER_PASS || r_loc < BM) && (g_r < M);
            valid_a[p] = v;
            ptr_a[p] = reinterpret_cast<const uint4*>(
                A_s8 + static_cast<int64_t>(v ? g_r : 0) * K + k_off0);
        }
        #pragma unroll
        for (int p = 0; p < B_PASSES; ++p) {
            const int r_loc = p * ROWS_PER_PASS + row_in_pass;
            const int g_r = cta_n + r_loc;
            const bool v = (BN >= ROWS_PER_PASS || r_loc < BN) && (g_r < N);
            valid_b[p] = v;
            ptr_b[p] = reinterpret_cast<const uint4*>(
                W_s8 + static_cast<int64_t>(v ? g_r : 0) * K + k_off0);
        }
    }

    auto issue_loads = [&](int kt) {
        if constexpr (K_ALIGNED) {
            (void)kt;
            #pragma unroll
            for (int p = 0; p < A_PASSES; ++p) {
                ldg_a[p] = valid_a[p] ? __ldg(ptr_a[p]) : make_uint4(0u, 0u, 0u, 0u);
                ptr_a[p] += 4;
            }
            #pragma unroll
            for (int p = 0; p < B_PASSES; ++p) {
                ldg_b[p] = valid_b[p] ? __ldg(ptr_b[p]) : make_uint4(0u, 0u, 0u, 0u);
                ptr_b[p] += 4;
            }
        } else {
            const int k_base = kt * BK_IMMA;
            #pragma unroll
            for (int p = 0; p < A_PASSES; ++p) {
                const int r_loc = p * ROWS_PER_PASS + row_in_pass;
                if (BM >= ROWS_PER_PASS || r_loc < BM) {
                    ldg_a[p] = load_s8_vec16_generic(A_s8, cta_m + r_loc, k_base + col_bytes, M, K, aligned_a);
                }
            }
            #pragma unroll
            for (int p = 0; p < B_PASSES; ++p) {
                const int r_loc = p * ROWS_PER_PASS + row_in_pass;
                if (BN >= ROWS_PER_PASS || r_loc < BN) {
                    ldg_b[p] = load_s8_vec16_generic(W_s8, cta_n + r_loc, k_base + col_bytes, N, K, aligned_w);
                }
            }
        }
    };

    auto commit_stage = [&](int stage) {
        uint16_t* sA = smem_A + stage * BM * 32;
        uint16_t* sB = smem_B + stage * BN * 32;
        #pragma unroll
        for (int p = 0; p < A_PASSES; ++p) {
            const int r_loc = p * ROWS_PER_PASS + row_in_pass;
            if (BM >= ROWS_PER_PASS || r_loc < BM) {
                *reinterpret_cast<uint4*>(sA + swiz32_b16_offset(r_loc, col_b16)) = ldg_a[p];
            }
        }
        #pragma unroll
        for (int p = 0; p < B_PASSES; ++p) {
            const int r_loc = p * ROWS_PER_PASS + row_in_pass;
            if (BN >= ROWS_PER_PASS || r_loc < BN) {
                *reinterpret_cast<uint4*>(sB + swiz32_b16_offset(r_loc, col_b16)) = ldg_b[p];
            }
        }
    };

    auto load_frags = [&](const uint16_t* sA_cur, const uint16_t* sB_cur, int kk,
                          uint32_t (&af)[M8_TILES], uint32_t (&bf)[N8_TILES]) {
        if constexpr (M8_TILES == 2) {
            uint32_t r[2];
            ldmatrix_x2(r, sA_cur + swiz32_b16_offset(warp_m + (lane & 15), kk * 8));
            af[0] = r[0];
            af[1] = r[1];
        } else {
            #pragma unroll
            for (int mg = 0; mg < M8_TILES / 4; ++mg) {
                uint32_t r[4];
                ldmatrix_x4(r, sA_cur + swiz32_b16_offset(warp_m + mg * 32 + lane, kk * 8));
                af[mg * 4 + 0] = r[0];
                af[mg * 4 + 1] = r[1];
                af[mg * 4 + 2] = r[2];
                af[mg * 4 + 3] = r[3];
            }
        }

        if constexpr (N8_TILES == 2) {
            uint32_t r[2];
            ldmatrix_x2(r, sB_cur + swiz32_b16_offset(warp_n + (lane & 15), kk * 8));
            bf[0] = r[0];
            bf[1] = r[1];
        } else {
            #pragma unroll
            for (int ng = 0; ng < N8_TILES / 4; ++ng) {
                uint32_t r[4];
                ldmatrix_x4(r, sB_cur + swiz32_b16_offset(warp_n + ng * 32 + lane, kk * 8));
                bf[ng * 4 + 0] = r[0];
                bf[ng * 4 + 1] = r[1];
                bf[ng * 4 + 2] = r[2];
                bf[ng * 4 + 3] = r[3];
            }
        }
    };

    if (kt_start < kt_end) {
        issue_loads(kt_start);
        commit_stage(0);
        __syncthreads();

        for (int kt = kt_start; kt < kt_end; ++kt) {
            const int cur_stage = (kt - kt_start) & 1;
            if (kt + 1 < kt_end) {
                issue_loads(kt + 1);
            }

            const uint16_t* sA_cur = smem_A + cur_stage * BM * 32;
            const uint16_t* sB_cur = smem_B + cur_stage * BN * 32;

            uint32_t a_frag[2][M8_TILES];
            uint32_t b_frag[2][N8_TILES];
            load_frags(sA_cur, sB_cur, 0, a_frag[0], b_frag[0]);

            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                if (kk < 3) {
                    load_frags(sA_cur, sB_cur, kk + 1, a_frag[(kk + 1) & 1], b_frag[(kk + 1) & 1]);
                }
                const int cur_k = kk & 1;
                #pragma unroll
                for (int mi = 0; mi < M8_TILES; ++mi) {
                    #pragma unroll
                    for (int ni = 0; ni < N8_TILES; ++ni) {
                        mma_m8n8k16_s32(acc[mi][ni], a_frag[cur_k][mi], b_frag[cur_k][ni], acc[mi][ni]);
                    }
                }
            }

            if (kt + 1 < kt_end) {
                commit_stage(cur_stage ^ 1);
                __syncthreads();
            }
        }
    }

    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;

    if (split_k > 1) {
        float* ws = static_cast<float*>(C_or_ws) + static_cast<int64_t>(split_id) * M * N;
        #pragma unroll
        for (int mi = 0; mi < M8_TILES; ++mi) {
            const int out_r = cta_m + warp_m + mi * 8 + group_id;
            if (out_r < M) {
                #pragma unroll
                for (int ni = 0; ni < N8_TILES; ++ni) {
                    const int out_c0 = cta_n + warp_n + ni * 8 + tid_in_grp * 2;
                    store_out_pair(
                        ws, DTYPE_FP32, out_r, out_c0, N,
                        __int2float_rn(acc[mi][ni][0]),
                        __int2float_rn(acc[mi][ni][1]));
                }
            }
        }
        return;
    }

    // Stage BN column scales + biases once into dead shared memory for LDS.64 epilogue
    __syncthreads();
    float* smem_sw = reinterpret_cast<float*>(smem_buf);
    float* smem_bias = smem_sw + BN;
    for (int i = tid; i < BN; i += THREADS) {
        const int gc = cta_n + i;
        smem_sw[i] = (gc < N) ? load_typed_elem(scale_w, w_scale_dtype, gc) : 0.0f;
        smem_bias[i] = (bias != nullptr && gc < N) ? load_typed_elem(bias, bias_dtype, gc) : 0.0f;
    }
    __syncthreads();

    #pragma unroll
    for (int mi = 0; mi < M8_TILES; ++mi) {
        const int out_r = cta_m + warp_m + mi * 8 + group_id;
        if (out_r < M) {
            const float sa = __ldg(scale_a + out_r);
            #pragma unroll
            for (int ni = 0; ni < N8_TILES; ++ni) {
                const int local_c0 = warp_n + ni * 8 + tid_in_grp * 2;
                const int out_c0 = cta_n + local_c0;
                const float2 sw01 = *reinterpret_cast<const float2*>(smem_sw + local_c0);
                const float2 b01 = *reinterpret_cast<const float2*>(smem_bias + local_c0);
                const float v0 = fmaf(__int2float_rn(acc[mi][ni][0]), sa * sw01.x, b01.x);
                const float v1 = fmaf(__int2float_rn(acc[mi][ni][1]), sa * sw01.y, b01.y);
                store_out_pair(C_or_ws, out_dtype_code, out_r, out_c0, N, v0, v1);
            }
        }
    }
}

// ============================================================================
// 4. Mode 2 ("w8a16_hmma") — Lossless Register-Unpack INT8->FP16 + HMMA.1688.F32
// ============================================================================

template <int BM, int BN, int WM, int WN, int THREADS, int MIN_BLOCKS, bool A_BF16_INLINE, bool K_ALIGNED>
__global__ __launch_bounds__(THREADS, MIN_BLOCKS) void sm75_int8_w8a16_hmma_kernel(
    const uint16_t* __restrict__ A_u16,
    const int8_t* __restrict__ W_s8,
    const float* __restrict__ scale_a,
    const void* __restrict__ scale_w,
    int w_scale_dtype,
    const void* __restrict__ bias,
    int bias_dtype,
    void* __restrict__ C_or_ws,
    int M, int N, int K,
    int grid_m, int grid_n,
    int kt_per_split,
    bool aligned_a,
    bool aligned_w,
    int out_dtype_code) {

    constexpr int WARPS_M = BM / WM;
    constexpr int WARPS_N = BN / WN;
    static_assert(WARPS_M * WARPS_N == THREADS / 32, "Warp tile must partition CTA");

    constexpr int M16_TILES = WM / 16;
    constexpr int N8_TILES = WN / 8;
    constexpr int N16_GROUPS = WN / 16;

    constexpr int A_ROWS_PER_PASS = THREADS / 4;  // 4 threads * 8 u16 = 32 u16/row
    constexpr int A_PASSES = (BM + A_ROWS_PER_PASS - 1) / A_ROWS_PER_PASS;
    constexpr int B_ROWS_PER_PASS = THREADS / 2;  // 2 threads * 16 s8 = 32 s8/row
    constexpr int B_PASSES = (BN + B_ROWS_PER_PASS - 1) / B_ROWS_PER_PASS;

    __shared__ alignas(16) half smem_fp16[2 * (BM + BN) * BK_HMMA];
    __shared__ float smem_sA_inline[A_BF16_INLINE ? (2 * BM) : 1];
    half* const smem_A = smem_fp16;
    half* const smem_B = smem_fp16 + 2 * BM * BK_HMMA;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = (warp_id / WARPS_N) * WM;
    const int warp_n = (warp_id % WARPS_N) * WN;

    const int pid = blockIdx.x;
    const int split_id = blockIdx.y;
    const int split_k = gridDim.y;

    int cta_m, cta_n;
    if (K >= 8192 && grid_m > grid_n) {
        // Large-K L2 swizzle: hold 4 N-tiles of W_s8 (~3.5-7 MiB) resident in 6 MiB L2 across M
        constexpr int GROUP_N = 4;
        const int num_pid_in_group = GROUP_N * grid_m;
        const int group_id_cta = pid / num_pid_in_group;
        const int first_pid_n = group_id_cta * GROUP_N;
        const int group_size_n = min(grid_n - first_pid_n, GROUP_N);
        cta_n = (first_pid_n + (pid % group_size_n)) * BN;
        cta_m = ((pid % num_pid_in_group) / group_size_n) * BM;
    } else {
        constexpr int GROUP_M = 8;
        const int num_pid_in_group = GROUP_M * grid_n;
        const int group_id_cta = pid / num_pid_in_group;
        const int first_pid_m = group_id_cta * GROUP_M;
        const int group_size_m = min(grid_m - first_pid_m, GROUP_M);
        cta_m = (first_pid_m + (pid % group_size_m)) * BM;
        cta_n = ((pid % num_pid_in_group) / group_size_m) * BN;
    }

    float acc[M16_TILES][N8_TILES][4];
    #pragma unroll
    for (int mi = 0; mi < M16_TILES; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < N8_TILES; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }

    const int num_k_tiles = (K + BK_HMMA - 1) / BK_HMMA;
    const int kt_start = split_id * kt_per_split;
    const int kt_end = min(num_k_tiles, kt_start + kt_per_split);

    const int col_a = (tid & 3) * 8;
    const int row_a_in_pass = tid >> 2;
    const int col_b = (tid & 1) * 16;
    const int row_b_in_pass = tid >> 1;

    RawVec8U16 ldg_a[A_PASSES];
    uint4 ldg_b[B_PASSES];

    const uint4* ptr_a[A_PASSES];
    const uint4* ptr_b[B_PASSES];
    bool valid_a[A_PASSES];
    bool valid_b[B_PASSES];

    if constexpr (K_ALIGNED) {
        const int64_t k_off_a = static_cast<int64_t>(kt_start) * BK_HMMA + col_a;
        const int64_t k_off_b = static_cast<int64_t>(kt_start) * BK_HMMA + col_b;
        #pragma unroll
        for (int p = 0; p < A_PASSES; ++p) {
            const int r_loc = p * A_ROWS_PER_PASS + row_a_in_pass;
            const int g_r = cta_m + r_loc;
            const bool v = (BM >= A_ROWS_PER_PASS || r_loc < BM) && (g_r < M);
            valid_a[p] = v;
            ptr_a[p] = reinterpret_cast<const uint4*>(
                A_u16 + static_cast<int64_t>(v ? g_r : 0) * K + k_off_a);
        }
        #pragma unroll
        for (int p = 0; p < B_PASSES; ++p) {
            const int r_loc = p * B_ROWS_PER_PASS + row_b_in_pass;
            const int g_r = cta_n + r_loc;
            const bool v = (BN >= B_ROWS_PER_PASS || r_loc < BN) && (g_r < N);
            valid_b[p] = v;
            ptr_b[p] = reinterpret_cast<const uint4*>(
                W_s8 + static_cast<int64_t>(v ? g_r : 0) * K + k_off_b);
        }
    }

    auto issue_loads = [&](int kt) {
        if constexpr (K_ALIGNED) {
            (void)kt;
            #pragma unroll
            for (int p = 0; p < A_PASSES; ++p) {
                uint4 u = valid_a[p] ? __ldg(ptr_a[p]) : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&ldg_a[p]) = u;
                ptr_a[p] += 4;
            }
            #pragma unroll
            for (int p = 0; p < B_PASSES; ++p) {
                ldg_b[p] = valid_b[p] ? __ldg(ptr_b[p]) : make_uint4(0u, 0u, 0u, 0u);
                ptr_b[p] += 2;
            }
        } else {
            const int k_base = kt * BK_HMMA;
            #pragma unroll
            for (int p = 0; p < A_PASSES; ++p) {
                const int r_loc = p * A_ROWS_PER_PASS + row_a_in_pass;
                if (BM >= A_ROWS_PER_PASS || r_loc < BM) {
                    ldg_a[p] = load_u16_vec8_generic(A_u16, cta_m + r_loc, k_base + col_a, M, K, aligned_a);
                }
            }
            #pragma unroll
            for (int p = 0; p < B_PASSES; ++p) {
                const int r_loc = p * B_ROWS_PER_PASS + row_b_in_pass;
                if (BN >= B_ROWS_PER_PASS || r_loc < BN) {
                    ldg_b[p] = load_s8_vec16_generic(W_s8, cta_n + r_loc, k_base + col_b, N, K, aligned_w);
                }
            }
        }
    };

    auto commit_stage = [&](int stage) {
        half* sA = smem_A + stage * BM * BK_HMMA;
        half* sB = smem_B + stage * BN * BK_HMMA;

        if constexpr (!A_BF16_INLINE) {
            #pragma unroll
            for (int p = 0; p < A_PASSES; ++p) {
                const int r_loc = p * A_ROWS_PER_PASS + row_a_in_pass;
                if (BM >= A_ROWS_PER_PASS || r_loc < BM) {
                    *reinterpret_cast<uint4*>(sA + swiz32_b16_offset(r_loc, col_a)) =
                        *reinterpret_cast<const uint4*>(&ldg_a[p]);
                }
            }
        } else {
            float* scA = smem_sA_inline + stage * BM;
            #pragma unroll
            for (int p = 0; p < A_PASSES; ++p) {
                const int r_loc = p * A_ROWS_PER_PASS + row_a_in_pass;
                if (BM >= A_ROWS_PER_PASS || r_loc < BM) {
                    uint16_t m = vec8_bf16_max_abs(ldg_a[p]);
                    m = max(m, __shfl_xor_sync(0xffffffffu, m, 1));
                    m = max(m, __shfl_xor_sync(0xffffffffu, m, 2));
                    int shift = compute_bf16_pow2_shift(m);
                    float inv_s = exp2_clamped(-shift);
                    *reinterpret_cast<uint4*>(sA + swiz32_b16_offset(r_loc, col_a)) =
                        convert_bf16_vec8_scaled(ldg_a[p], inv_s);
                    if ((tid & 3) == 0) {
                        scA[r_loc] = (m == 0u) ? 0.0f : exp2_clamped(shift);
                    }
                }
            }
        }

        #pragma unroll
        for (int p = 0; p < B_PASSES; ++p) {
            const int r_loc = p * B_ROWS_PER_PASS + row_b_in_pass;
            if (BN >= B_ROWS_PER_PASS || r_loc < BN) {
                uint4 lo, hi;
                unpack_s8x16_to_fp16x16(ldg_b[p], lo, hi);
                *reinterpret_cast<uint4*>(sB + swiz32_b16_offset(r_loc, col_b)) = lo;
                *reinterpret_cast<uint4*>(sB + swiz32_b16_offset(r_loc, col_b + 8)) = hi;
            }
        }
    };

    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;
    const int lane16 = lane & 15;

    if (kt_start < kt_end) {
        issue_loads(kt_start);
        commit_stage(0);
        __syncthreads();

        for (int kt = kt_start; kt < kt_end; ++kt) {
            const int cur_stage = (kt - kt_start) & 1;
            if (kt + 1 < kt_end) {
                issue_loads(kt + 1);
            }

            const half* sA_cur = smem_A + cur_stage * BM * BK_HMMA;
            const half* sB_cur = smem_B + cur_stage * BN * BK_HMMA;

            if constexpr (!A_BF16_INLINE) {
                uint32_t a_frag[2][M16_TILES][2];
                uint32_t b_frag[2][N8_TILES];

                auto load_hmma_frags = [&](int kk, uint32_t (&af)[M16_TILES][2], uint32_t (&bf)[N8_TILES]) {
                    if constexpr (M16_TILES == 1) {
                        ldmatrix_x2(af[0], sA_cur + swiz32_b16_offset(warp_m + lane16, kk * 8));
                    } else {
                        #pragma unroll
                        for (int mg = 0; mg < M16_TILES / 2; ++mg) {
                            uint32_t r[4];
                            ldmatrix_x4(r, sA_cur + swiz32_b16_offset(warp_m + mg * 32 + lane, kk * 8));
                            af[mg * 2 + 0][0] = r[0];
                            af[mg * 2 + 0][1] = r[1];
                            af[mg * 2 + 1][0] = r[2];
                            af[mg * 2 + 1][1] = r[3];
                        }
                    }
                    if constexpr (N16_GROUPS == 1) {
                        uint32_t r[2];
                        ldmatrix_x2(r, sB_cur + swiz32_b16_offset(warp_n + lane16, kk * 8));
                        bf[0] = r[0];
                        bf[1] = r[1];
                    } else {
                        #pragma unroll
                        for (int ng = 0; ng < N16_GROUPS / 2; ++ng) {
                            uint32_t r[4];
                            ldmatrix_x4(r, sB_cur + swiz32_b16_offset(warp_n + ng * 32 + lane, kk * 8));
                            bf[ng * 4 + 0] = r[0];
                            bf[ng * 4 + 1] = r[1];
                            bf[ng * 4 + 2] = r[2];
                            bf[ng * 4 + 3] = r[3];
                        }
                    }
                };

                load_hmma_frags(0, a_frag[0], b_frag[0]);
                #pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    if (kk < 3) {
                        load_hmma_frags(kk + 1, a_frag[(kk + 1) & 1], b_frag[(kk + 1) & 1]);
                    }
                    const int cur_k = kk & 1;
                    #pragma unroll
                    for (int mi = 0; mi < M16_TILES; ++mi) {
                        #pragma unroll
                        for (int ni = 0; ni < N8_TILES; ++ni) {
                            mma_m16n8k8_f32(
                                acc[mi][ni],
                                a_frag[cur_k][mi][0],
                                a_frag[cur_k][mi][1],
                                b_frag[cur_k][ni],
                                acc[mi][ni]);
                        }
                    }
                }
            } else {
                const float* scA_cur = smem_sA_inline + cur_stage * BM;
                float sa_step[M16_TILES][2];
                #pragma unroll
                for (int mi = 0; mi < M16_TILES; ++mi) {
                    sa_step[mi][0] = scA_cur[warp_m + mi * 16 + group_id];
                    sa_step[mi][1] = scA_cur[warp_m + mi * 16 + group_id + 8];
                }

                float tmp[M16_TILES][N8_TILES][4];
                #pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    uint32_t af[M16_TILES][2];
                    ldmatrix_x2(af[0], sA_cur + swiz32_b16_offset(warp_m + lane16, kk * 8));
                    uint32_t bf[2];
                    ldmatrix_x2(bf, sB_cur + swiz32_b16_offset(warp_n + lane16, kk * 8));
                    #pragma unroll
                    for (int ni = 0; ni < 2; ++ni) {
                        if (kk == 0) {
                            const float z[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                            mma_m16n8k8_f32(tmp[0][ni], af[0][0], af[0][1], bf[ni], z);
                        } else {
                            mma_m16n8k8_f32(tmp[0][ni], af[0][0], af[0][1], bf[ni], tmp[0][ni]);
                        }
                    }
                }
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    acc[0][ni][0] = fmaf(tmp[0][ni][0], sa_step[0][0], acc[0][ni][0]);
                    acc[0][ni][1] = fmaf(tmp[0][ni][1], sa_step[0][0], acc[0][ni][1]);
                    acc[0][ni][2] = fmaf(tmp[0][ni][2], sa_step[0][1], acc[0][ni][2]);
                    acc[0][ni][3] = fmaf(tmp[0][ni][3], sa_step[0][1], acc[0][ni][3]);
                }
            }

            if (kt + 1 < kt_end) {
                commit_stage(cur_stage ^ 1);
                __syncthreads();
            }
        }
    }

    if (split_k > 1) {
        float* ws = static_cast<float*>(C_or_ws) + static_cast<int64_t>(split_id) * M * N;
        #pragma unroll
        for (int mi = 0; mi < M16_TILES; ++mi) {
            const int out_r0 = cta_m + warp_m + mi * 16 + group_id;
            const int out_r1 = out_r0 + 8;
            #pragma unroll
            for (int ni = 0; ni < N8_TILES; ++ni) {
                const int out_c0 = cta_n + warp_n + ni * 8 + tid_in_grp * 2;
                if (out_r0 < M) {
                    store_out_pair(ws, DTYPE_FP32, out_r0, out_c0, N, acc[mi][ni][0], acc[mi][ni][1]);
                }
                if (out_r1 < M) {
                    store_out_pair(ws, DTYPE_FP32, out_r1, out_c0, N, acc[mi][ni][2], acc[mi][ni][3]);
                }
            }
        }
        return;
    }

    __syncthreads();
    float* smem_sw = reinterpret_cast<float*>(smem_fp16);
    float* smem_bias = smem_sw + BN;
    for (int i = tid; i < BN; i += THREADS) {
        const int gc = cta_n + i;
        smem_sw[i] = (gc < N) ? load_typed_elem(scale_w, w_scale_dtype, gc) : 0.0f;
        smem_bias[i] = (bias != nullptr && gc < N) ? load_typed_elem(bias, bias_dtype, gc) : 0.0f;
    }
    __syncthreads();

    #pragma unroll
    for (int mi = 0; mi < M16_TILES; ++mi) {
        const int out_r0 = cta_m + warp_m + mi * 16 + group_id;
        const int out_r1 = out_r0 + 8;
        const float sa0 = (!A_BF16_INLINE && scale_a != nullptr)
            ? ((out_r0 < M) ? __ldg(scale_a + out_r0) : 0.0f)
            : 1.0f;
        const float sa1 = (!A_BF16_INLINE && scale_a != nullptr)
            ? ((out_r1 < M) ? __ldg(scale_a + out_r1) : 0.0f)
            : 1.0f;

        #pragma unroll
        for (int ni = 0; ni < N8_TILES; ++ni) {
            const int local_c0 = warp_n + ni * 8 + tid_in_grp * 2;
            const int out_c0 = cta_n + local_c0;
            const float2 sw01 = *reinterpret_cast<const float2*>(smem_sw + local_c0);
            const float2 b01 = *reinterpret_cast<const float2*>(smem_bias + local_c0);

            if (out_r0 < M) {
                float v0 = fmaf(acc[mi][ni][0], sa0 * sw01.x, b01.x);
                float v1 = fmaf(acc[mi][ni][1], sa0 * sw01.y, b01.y);
                store_out_pair(C_or_ws, out_dtype_code, out_r0, out_c0, N, v0, v1);
            }
            if (out_r1 < M) {
                float v2 = fmaf(acc[mi][ni][2], sa1 * sw01.x, b01.x);
                float v3 = fmaf(acc[mi][ni][3], sa1 * sw01.y, b01.y);
                store_out_pair(C_or_ws, out_dtype_code, out_r1, out_c0, N, v2, v3);
            }
        }
    }
}

// ============================================================================
// Host Launchers & Dispatch Logic
// ============================================================================

int parse_dtype_code(at::ScalarType st, const char* name) {
    if (st == at::kHalf) return DTYPE_FP16;
    if (st == at::kBFloat16) return DTYPE_BF16;
    if (st == at::kFloat) return DTYPE_FP32;
    TORCH_CHECK(false, name, " must have dtype float16, bfloat16, or float32");
}

int parse_out_dtype(const std::string& out_dtype, at::ScalarType& out_st) {
    if (out_dtype == "fp16") {
        out_st = at::kHalf;
        return DTYPE_FP16;
    }
    if (out_dtype == "bf16") {
        out_st = at::kBFloat16;
        return DTYPE_BF16;
    }
    if (out_dtype == "fp32") {
        out_st = at::kFloat;
        return DTYPE_FP32;
    }
    TORCH_CHECK(false, "out_dtype must be 'fp16', 'bf16', or 'fp32'");
}

void launch_quantize_rowwise_int8(
    const torch::Tensor& x,
    torch::Tensor& x_int8,
    torch::Tensor& s_x,
    cudaStream_t stream) {

    const int64_t M = x.size(0);
    const int64_t K = x.size(1);
    if (M == 0) {
        return;
    }
    TORCH_CHECK(M <= 2147483647LL, "M exceeds CUDA gridDim.x limit");
    const uint16_t* in_ptr = static_cast<const uint16_t*>(x.data_ptr());
    int8_t* out_ptr = x_int8.data_ptr<int8_t>();
    float* s_ptr = s_x.data_ptr<float>();

    const bool aligned16_in = (reinterpret_cast<uintptr_t>(in_ptr) % 16) == 0;
    const bool aligned8_out = (reinterpret_cast<uintptr_t>(out_ptr) % 8) == 0;
    const bool fast_reg = aligned16_in && aligned8_out && ((K % 8) == 0) && (K <= 16384);
    const bool aligned8 = aligned16_in && aligned8_out && ((K % 8) == 0);
    const unsigned int blocks = static_cast<unsigned int>(M);

    if (x.scalar_type() == at::kBFloat16) {
        if (fast_reg) {
            if (K <= 4096) {
                quantize_rowwise_int8_reg_kernel<true, 2><<<blocks, 256, 0, stream>>>(in_ptr, out_ptr, s_ptr, M, K);
            } else if (K <= 8192) {
                quantize_rowwise_int8_reg_kernel<true, 4><<<blocks, 256, 0, stream>>>(in_ptr, out_ptr, s_ptr, M, K);
            } else {
                quantize_rowwise_int8_reg_kernel<true, 8><<<blocks, 256, 0, stream>>>(in_ptr, out_ptr, s_ptr, M, K);
            }
        } else {
            quantize_rowwise_int8_stream_kernel<true><<<blocks, 256, 0, stream>>>(in_ptr, out_ptr, s_ptr, M, K, aligned8);
        }
    } else {
        if (fast_reg) {
            if (K <= 4096) {
                quantize_rowwise_int8_reg_kernel<false, 2><<<blocks, 256, 0, stream>>>(in_ptr, out_ptr, s_ptr, M, K);
            } else if (K <= 8192) {
                quantize_rowwise_int8_reg_kernel<false, 4><<<blocks, 256, 0, stream>>>(in_ptr, out_ptr, s_ptr, M, K);
            } else {
                quantize_rowwise_int8_reg_kernel<false, 8><<<blocks, 256, 0, stream>>>(in_ptr, out_ptr, s_ptr, M, K);
            }
        } else {
            quantize_rowwise_int8_stream_kernel<false><<<blocks, 256, 0, stream>>>(in_ptr, out_ptr, s_ptr, M, K, aligned8);
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_pack_bf16_rowscale(
    const torch::Tensor& x_bf16,
    torch::Tensor& x_fp16,
    torch::Tensor& s_x,
    cudaStream_t stream) {

    const int64_t M = x_bf16.size(0);
    const int64_t K = x_bf16.size(1);
    if (M == 0) {
        return;
    }
    const uint16_t* in_ptr = static_cast<const uint16_t*>(x_bf16.data_ptr());
    half* out_ptr = reinterpret_cast<half*>(x_fp16.data_ptr<at::Half>());
    float* s_ptr = s_x.data_ptr<float>();

    const bool aligned8 = ((reinterpret_cast<uintptr_t>(in_ptr) % 16) == 0) &&
                          ((reinterpret_cast<uintptr_t>(out_ptr) % 16) == 0) &&
                          ((K % 8) == 0);
    const unsigned int blocks = static_cast<unsigned int>(M);

    if (aligned8 && K <= 16384) {
        if (K <= 4096) {
            pack_bf16_rowscale_reg_kernel<2><<<blocks, 256, 0, stream>>>(in_ptr, out_ptr, s_ptr, M, K);
        } else if (K <= 8192) {
            pack_bf16_rowscale_reg_kernel<4><<<blocks, 256, 0, stream>>>(in_ptr, out_ptr, s_ptr, M, K);
        } else {
            pack_bf16_rowscale_reg_kernel<8><<<blocks, 256, 0, stream>>>(in_ptr, out_ptr, s_ptr, M, K);
        }
    } else {
        pack_bf16_rowscale_stream_kernel<<<blocks, 256, 0, stream>>>(in_ptr, out_ptr, s_ptr, M, K, aligned8);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int BM, int BN, int WM, int WN, int THREADS, int MIN_BLOCKS>
void launch_w8a8_imma_config(
    const int8_t* A_s8,
    const int8_t* W_s8,
    const float* scale_a,
    const void* scale_w,
    int w_scale_dtype,
    const void* bias,
    int bias_dtype,
    void* C_out,
    int M, int N, int K,
    bool aligned_a,
    bool aligned_w,
    int out_dtype_code,
    const torch::TensorOptions& f32_opts,
    cudaStream_t stream) {

    const int grid_m = (M + BM - 1) / BM;
    const int grid_n = (N + BN - 1) / BN;
    const int64_t num_ctas64 = static_cast<int64_t>(grid_m) * grid_n;
    TORCH_CHECK(num_ctas64 <= 2147483647LL, "int8_tc CTA grid exceeds CUDA maxGridSize.x");
    const int num_ctas = static_cast<int>(num_ctas64);
    const int num_k_tiles = (K + BK_IMMA - 1) / BK_IMMA;

    int split_k = 1;
    if (M <= 64 && num_ctas < 144 && num_k_tiles >= 8) {
        int target = (216 + num_ctas - 1) / num_ctas;
        target = std::min(target, 8);
        target = std::min(target, num_k_tiles / 2);
        if (target >= 2) {
            split_k = target;
        }
    }
    // Guarantee zero int32 accumulator overflow even for extreme K > 65,536 (1024 * 64)
    if (num_k_tiles > 1024) {
        int min_splits = (num_k_tiles + 1023) / 1024;
        split_k = std::max(split_k, min_splits);
    }
    TORCH_CHECK(split_k <= 65535, "split_k exceeds CUDA gridDim.y limit");

    const int kt_per_split = (num_k_tiles + split_k - 1) / split_k;
    split_k = (num_k_tiles + kt_per_split - 1) / kt_per_split;

    const bool k_aligned = aligned_a && aligned_w && ((K % BK_IMMA) == 0);

    auto run_kernel = [&](void* dst_ptr) {
        dim3 grid(static_cast<unsigned int>(num_ctas), static_cast<unsigned int>(split_k));
        if (k_aligned) {
            auto kfn = sm75_int8_w8a8_imma_kernel<BM, BN, WM, WN, THREADS, MIN_BLOCKS, true>;
            if constexpr (BM == 128 && BN == 128) {
                static bool carveout_set_t = false;
                if (!carveout_set_t) {
                    cudaFuncSetAttribute(
                        kfn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                    carveout_set_t = true;
                }
            }
            kfn<<<grid, THREADS, 0, stream>>>(
                A_s8, W_s8, scale_a, scale_w, w_scale_dtype, bias, bias_dtype, dst_ptr,
                M, N, K, grid_m, grid_n, kt_per_split, aligned_a, aligned_w, out_dtype_code);
        } else {
            auto kfn = sm75_int8_w8a8_imma_kernel<BM, BN, WM, WN, THREADS, MIN_BLOCKS, false>;
            if constexpr (BM == 128 && BN == 128) {
                static bool carveout_set_f = false;
                if (!carveout_set_f) {
                    cudaFuncSetAttribute(
                        kfn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                    carveout_set_f = true;
                }
            }
            kfn<<<grid, THREADS, 0, stream>>>(
                A_s8, W_s8, scale_a, scale_w, w_scale_dtype, bias, bias_dtype, dst_ptr,
                M, N, K, grid_m, grid_n, kt_per_split, aligned_a, aligned_w, out_dtype_code);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    };

    if (split_k == 1) {
        run_kernel(C_out);
    } else {
        auto ws = torch::empty(
            {static_cast<int64_t>(split_k), static_cast<int64_t>(M), static_cast<int64_t>(N)}, f32_opts);
        run_kernel(ws.data_ptr<float>());
        const int64_t total = static_cast<int64_t>(M) * N;
        const unsigned int rblocks = static_cast<unsigned int>(
            std::min<int64_t>((total + 255) / 256, 1048576LL));
        reduce_splitk_epilogue_kernel<<<rblocks, 256, 0, stream>>>(
            ws.data_ptr<float>(), scale_a, scale_w, w_scale_dtype, bias, bias_dtype,
            C_out, M, N, split_k, out_dtype_code);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

void dispatch_w8a8_imma_fused(
    const torch::Tensor& x_int8,
    const torch::Tensor& s_x,
    const torch::Tensor& w_int8,
    const torch::Tensor& w_scale,
    int w_scale_dtype,
    const void* bias_ptr,
    int bias_dtype,
    torch::Tensor& out_c,
    int out_dtype_code,
    cudaStream_t stream) {

    const int M = static_cast<int>(x_int8.size(0));
    const int K = static_cast<int>(x_int8.size(1));
    const int N = static_cast<int>(w_int8.size(0));

    const int8_t* a_ptr = x_int8.data_ptr<int8_t>();
    const int8_t* w_ptr = w_int8.data_ptr<int8_t>();
    const float* sa_ptr = s_x.data_ptr<float>();
    const void* sw_ptr = w_scale.data_ptr();

    const bool aligned_a = ((reinterpret_cast<uintptr_t>(a_ptr) % 16) == 0) && ((K % 16) == 0);
    const bool aligned_w = ((reinterpret_cast<uintptr_t>(w_ptr) % 16) == 0) && ((K % 16) == 0);
    const auto f32_opts = x_int8.options().dtype(at::kFloat);

    if (M <= 16) {
        launch_w8a8_imma_config<16, 64, 16, 16, 128, 4>(
            a_ptr, w_ptr, sa_ptr, sw_ptr, w_scale_dtype, bias_ptr, bias_dtype,
            out_c.data_ptr(), M, N, K, aligned_a, aligned_w, out_dtype_code, f32_opts, stream);
    } else if (M <= 64) {
        launch_w8a8_imma_config<64, 64, 32, 32, 128, 2>(
            a_ptr, w_ptr, sa_ptr, sw_ptr, w_scale_dtype, bias_ptr, bias_dtype,
            out_c.data_ptr(), M, N, K, aligned_a, aligned_w, out_dtype_code, f32_opts, stream);
    } else if (((M + 127) / 128) * ((N + 127) / 128) < 144) {
        launch_w8a8_imma_config<128, 64, 32, 32, 256, 2>(
            a_ptr, w_ptr, sa_ptr, sw_ptr, w_scale_dtype, bias_ptr, bias_dtype,
            out_c.data_ptr(), M, N, K, aligned_a, aligned_w, out_dtype_code, f32_opts, stream);
    } else {
        launch_w8a8_imma_config<128, 128, 32, 64, 256, 2>(
            a_ptr, w_ptr, sa_ptr, sw_ptr, w_scale_dtype, bias_ptr, bias_dtype,
            out_c.data_ptr(), M, N, K, aligned_a, aligned_w, out_dtype_code, f32_opts, stream);
    }
}

void run_w8a8_imma_cublas(
    const torch::Tensor& x_int8_in,
    const torch::Tensor& s_x,
    const torch::Tensor& w_int8_in,
    const torch::Tensor& w_scale_in,
    int w_scale_dtype,
    const c10::optional<torch::Tensor>& bias_opt,
    int bias_dtype,
    torch::Tensor& out_c,
    int out_dtype_code,
    int m_tile_override,
    cudaStream_t stream) {

    const int M = static_cast<int>(x_int8_in.size(0));
    const int K = static_cast<int>(x_int8_in.size(1));
    const int N = static_cast<int>(w_int8_in.size(0));

    // If K > 65536, fall back to Split-K fused IMMA to avoid int32 accumulator overflow in cuBLAS
    if (K > 65536) {
        const void* b_ptr = (bias_opt.has_value() && bias_opt->defined()) ? bias_opt->data_ptr() : nullptr;
        dispatch_w8a8_imma_fused(
            x_int8_in, s_x, w_int8_in, w_scale_in, w_scale_dtype,
            b_ptr, bias_dtype, out_c, out_dtype_code, stream);
        return;
    }

    // Pad K and N to multiples of 16 ONLY if unaligned (zero-copy on all standard LLM/DiT shapes)
    const int K_pad = (K + 15) & ~15;
    const int N_pad = (N + 15) & ~15;

    torch::Tensor x_use = x_int8_in;
    torch::Tensor w_use = w_int8_in;
    if (K_pad != K) {
        x_use = torch::zeros({M, K_pad}, x_int8_in.options());
        x_use.slice(1, 0, K).copy_(x_int8_in);
    }
    if (K_pad != K || N_pad != N) {
        w_use = torch::zeros({N_pad, K_pad}, w_int8_in.options());
        w_use.slice(0, 0, N).slice(1, 0, K).copy_(w_int8_in);
    }

    const int m_tile = (m_tile_override > 0) ? m_tile_override : 4608;
    const int n_tile = 32768;  // Keeps cuBLAS m_cublas <= 32768 (< 65535 grid limit) even at N=80640!

    const int ws_m = std::min(M, m_tile);
    const int ws_n = std::min(N_pad, n_tile);
    auto c_i32 = torch::empty({ws_m, ws_n}, x_int8_in.options().dtype(at::kInt));

    cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
    const int32_t alpha = 1;
    const int32_t beta = 0;

    const int8_t* x_ptr = x_use.data_ptr<int8_t>();
    const int8_t* w_ptr = w_use.data_ptr<int8_t>();
    const float* sa_ptr = s_x.data_ptr<float>();
    const void* sw_ptr = w_scale_in.data_ptr();
    const void* b_ptr = (bias_opt.has_value() && bias_opt->defined()) ? bias_opt->data_ptr() : nullptr;
    int32_t* c_i32_ptr = c_i32.data_ptr<int32_t>();

    for (int m0 = 0; m0 < M; m0 += m_tile) {
        const int m_cur = std::min(m_tile, M - m0);
        for (int n0 = 0; n0 < N; n0 += n_tile) {
            const int n_cur_valid = std::min(n_tile, N - n0);
            const int n_cur_pad = (n_cur_valid + 15) & ~15;

            cublasStatus_t status = cublasGemmEx(
                handle,
                CUBLAS_OP_T, CUBLAS_OP_N,
                n_cur_pad, m_cur, K_pad,
                &alpha,
                w_ptr + static_cast<int64_t>(n0) * K_pad, CUDA_R_8I, K_pad,
                x_ptr + static_cast<int64_t>(m0) * K_pad, CUDA_R_8I, K_pad,
                &beta,
                c_i32_ptr, CUDA_R_32I, n_cur_pad,
                CUBLAS_COMPUTE_32I,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS,
                        "cublasGemmEx(CUDA_R_8I -> CUDA_R_32I) failed in int8_tc");

            if (n_cur_pad == n_cur_valid) {
                const int64_t work = ((n_cur_valid & 3) == 0 && (N & 3) == 0 && ((n0 & 3) == 0))
                    ? (static_cast<int64_t>(m_cur) * (n_cur_valid >> 2))
                    : (static_cast<int64_t>(m_cur) * n_cur_valid);
                const unsigned int eblocks = static_cast<unsigned int>(
                    std::min<int64_t>((work + 255) / 256, 1048576LL));
                epilogue_cublas_i32_tile_kernel<<<eblocks, 256, 0, stream>>>(
                    c_i32_ptr, sa_ptr, sw_ptr, w_scale_dtype, b_ptr, bias_dtype,
                    out_c.data_ptr(), m0, n0, m_cur, n_cur_valid, N, out_dtype_code);
                C10_CUDA_KERNEL_LAUNCH_CHECK();
            } else {
                // Unaligned N tail: slice valid columns and run scalar epilogue
                auto c_valid = c_i32.slice(0, 0, m_cur).slice(1, 0, n_cur_valid).contiguous();
                const int64_t work = static_cast<int64_t>(m_cur) * n_cur_valid;
                const unsigned int eblocks = static_cast<unsigned int>(
                    std::min<int64_t>((work + 255) / 256, 1048576LL));
                epilogue_cublas_i32_tile_kernel<<<eblocks, 256, 0, stream>>>(
                    c_valid.data_ptr<int32_t>(), sa_ptr, sw_ptr, w_scale_dtype, b_ptr, bias_dtype,
                    out_c.data_ptr(), m0, n0, m_cur, n_cur_valid, N, out_dtype_code);
                C10_CUDA_KERNEL_LAUNCH_CHECK();
            }
        }
    }
}

template <int BM, int BN, int WM, int WN, int THREADS, int MIN_BLOCKS, bool A_BF16_INLINE>
void launch_w8a16_hmma_config(
    const uint16_t* A_u16,
    const int8_t* W_s8,
    const float* scale_a,
    const void* scale_w,
    int w_scale_dtype,
    const void* bias,
    int bias_dtype,
    void* C_out,
    int M, int N, int K,
    bool aligned_a,
    bool aligned_w,
    int out_dtype_code,
    const torch::TensorOptions& f32_opts,
    cudaStream_t stream) {

    const int grid_m = (M + BM - 1) / BM;
    const int grid_n = (N + BN - 1) / BN;
    const int64_t num_ctas64 = static_cast<int64_t>(grid_m) * grid_n;
    TORCH_CHECK(num_ctas64 <= 2147483647LL, "int8_tc CTA grid exceeds CUDA maxGridSize.x");
    const int num_ctas = static_cast<int>(num_ctas64);
    const int num_k_tiles = (K + BK_HMMA - 1) / BK_HMMA;

    int split_k = 1;
    if (M <= 64 && num_ctas < 144 && num_k_tiles >= 8) {
        int target = (216 + num_ctas - 1) / num_ctas;
        target = std::min(target, 8);
        target = std::min(target, num_k_tiles / 2);
        if (target >= 2) {
            split_k = target;
        }
    }

    const int kt_per_split = (num_k_tiles + split_k - 1) / split_k;
    split_k = (num_k_tiles + kt_per_split - 1) / kt_per_split;
    const bool k_aligned = aligned_a && aligned_w && ((K % BK_HMMA) == 0);

    auto run_kernel = [&](void* dst_ptr) {
        dim3 grid(static_cast<unsigned int>(num_ctas), static_cast<unsigned int>(split_k));
        if (k_aligned) {
            auto kfn = sm75_int8_w8a16_hmma_kernel<BM, BN, WM, WN, THREADS, MIN_BLOCKS, A_BF16_INLINE, true>;
            if constexpr (BM == 128 && BN == 128) {
                static bool carveout_set_t = false;
                if (!carveout_set_t) {
                    cudaFuncSetAttribute(
                        kfn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                    carveout_set_t = true;
                }
            }
            kfn<<<grid, THREADS, 0, stream>>>(
                A_u16, W_s8, scale_a, scale_w, w_scale_dtype, bias, bias_dtype, dst_ptr,
                M, N, K, grid_m, grid_n, kt_per_split, aligned_a, aligned_w, out_dtype_code);
        } else {
            auto kfn = sm75_int8_w8a16_hmma_kernel<BM, BN, WM, WN, THREADS, MIN_BLOCKS, A_BF16_INLINE, false>;
            if constexpr (BM == 128 && BN == 128) {
                static bool carveout_set_f = false;
                if (!carveout_set_f) {
                    cudaFuncSetAttribute(
                        kfn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
                    carveout_set_f = true;
                }
            }
            kfn<<<grid, THREADS, 0, stream>>>(
                A_u16, W_s8, scale_a, scale_w, w_scale_dtype, bias, bias_dtype, dst_ptr,
                M, N, K, grid_m, grid_n, kt_per_split, aligned_a, aligned_w, out_dtype_code);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    };

    if (split_k == 1) {
        run_kernel(C_out);
    } else {
        auto ws = torch::empty(
            {static_cast<int64_t>(split_k), static_cast<int64_t>(M), static_cast<int64_t>(N)}, f32_opts);
        run_kernel(ws.data_ptr<float>());
        const int64_t total = static_cast<int64_t>(M) * N;
        const unsigned int rblocks = static_cast<unsigned int>(
            std::min<int64_t>((total + 255) / 256, 1048576LL));
        reduce_splitk_epilogue_kernel<<<rblocks, 256, 0, stream>>>(
            ws.data_ptr<float>(), A_BF16_INLINE ? nullptr : scale_a,
            scale_w, w_scale_dtype, bias, bias_dtype,
            C_out, M, N, split_k, out_dtype_code);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

void dispatch_w8a16_hmma(
    const torch::Tensor& x,
    const torch::Tensor& w_int8,
    const torch::Tensor& w_scale,
    int w_scale_dtype,
    const void* bias_ptr,
    int bias_dtype,
    torch::Tensor& out_c,
    int out_dtype_code,
    cudaStream_t stream) {

    const int64_t M64 = x.size(0);
    const int64_t K64 = x.size(1);
    const int64_t N64 = w_int8.size(0);
    const int M = static_cast<int>(M64);
    const int K = static_cast<int>(K64);
    const int N = static_cast<int>(N64);

    const int8_t* w_ptr = w_int8.data_ptr<int8_t>();
    const bool aligned_w = ((reinterpret_cast<uintptr_t>(w_ptr) % 16) == 0) && ((K % 16) == 0);
    const void* sw_ptr = w_scale.data_ptr();
    const auto f32_opts = x.options().dtype(at::kFloat);

    // Inline 1x32 BF16 micro-scaling at M <= 16 when N < 8192 avoids extra rowscale launch
    if (x.scalar_type() == at::kBFloat16 && M <= 16 && N < 8192) {
        const uint16_t* a_ptr = static_cast<const uint16_t*>(x.data_ptr());
        const bool aligned_a = ((reinterpret_cast<uintptr_t>(a_ptr) % 16) == 0) && ((K % 8) == 0);
        launch_w8a16_hmma_config<16, 64, 16, 16, 128, 4, true>(
            a_ptr, w_ptr, nullptr, sw_ptr, w_scale_dtype, bias_ptr, bias_dtype,
            out_c.data_ptr(), M, N, K, aligned_a, aligned_w, out_dtype_code, f32_opts, stream);
        return;
    }

    torch::Tensor x_fp16;
    torch::Tensor s_x;
    const float* sa_ptr = nullptr;
    if (x.scalar_type() == at::kHalf) {
        x_fp16 = x;
    } else {
        x_fp16 = torch::empty({M64, K64}, x.options().dtype(at::kHalf));
        s_x = torch::empty({M64}, f32_opts);
        launch_pack_bf16_rowscale(x, x_fp16, s_x, stream);
        sa_ptr = s_x.data_ptr<float>();
    }

    const uint16_t* a_ptr = static_cast<const uint16_t*>(x_fp16.data_ptr());
    const bool aligned_a = ((reinterpret_cast<uintptr_t>(a_ptr) % 16) == 0) && ((K % 8) == 0);

    if (M <= 16) {
        launch_w8a16_hmma_config<16, 64, 16, 16, 128, 4, false>(
            a_ptr, w_ptr, sa_ptr, sw_ptr, w_scale_dtype, bias_ptr, bias_dtype,
            out_c.data_ptr(), M, N, K, aligned_a, aligned_w, out_dtype_code, f32_opts, stream);
    } else if (M <= 64) {
        launch_w8a16_hmma_config<64, 64, 32, 32, 128, 2, false>(
            a_ptr, w_ptr, sa_ptr, sw_ptr, w_scale_dtype, bias_ptr, bias_dtype,
            out_c.data_ptr(), M, N, K, aligned_a, aligned_w, out_dtype_code, f32_opts, stream);
    } else if (((M + 127) / 128) * ((N + 127) / 128) < 144) {
        launch_w8a16_hmma_config<128, 64, 32, 32, 256, 2, false>(
            a_ptr, w_ptr, sa_ptr, sw_ptr, w_scale_dtype, bias_ptr, bias_dtype,
            out_c.data_ptr(), M, N, K, aligned_a, aligned_w, out_dtype_code, f32_opts, stream);
    } else {
        launch_w8a16_hmma_config<128, 128, 32, 64, 256, 2, false>(
            a_ptr, w_ptr, sa_ptr, sw_ptr, w_scale_dtype, bias_ptr, bias_dtype,
            out_c.data_ptr(), M, N, K, aligned_a, aligned_w, out_dtype_code, f32_opts, stream);
    }
}

void check_sm75_device(const torch::Tensor& ref) {
    cudaDeviceProp* prop = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(prop->major > 7 || (prop->major == 7 && prop->minor >= 5),
                "carbons_kernels.int8_tc requires SM 7.5 (Turing) or newer");
    (void)ref;
}

}  // namespace

// ============================================================================
// PyBind11 Extension Entry Points
// ============================================================================

torch::Tensor unpack_int8_to_fp16_ext(const torch::Tensor& x_int8) {
    TORCH_CHECK(x_int8.is_cuda() && x_int8.is_contiguous() && x_int8.scalar_type() == at::kChar,
                "x_int8 must be a contiguous CUDA torch.int8 tensor");
    c10::cuda::CUDAGuard device_guard(x_int8.device());
    check_sm75_device(x_int8);
    auto out = torch::empty(x_int8.sizes(), x_int8.options().dtype(at::kHalf));
    const int64_t numel = x_int8.numel();
    if (numel == 0) {
        return out;
    }
    const int8_t* in_ptr = x_int8.data_ptr<int8_t>();
    half* out_ptr = reinterpret_cast<half*>(out.data_ptr<at::Half>());
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(in_ptr) % 16) == 0) &&
                           ((reinterpret_cast<uintptr_t>(out_ptr) % 16) == 0);
    const unsigned int blocks = static_cast<unsigned int>(((numel + 15) / 16 + 255) / 256);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    unpack_int8_to_fp16_kernel<<<blocks, 256, 0, stream>>>(in_ptr, out_ptr, numel, aligned16);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::tuple<torch::Tensor, torch::Tensor> quantize_to_int8_rowscale_ext(const torch::Tensor& x) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous(), "x must be a contiguous CUDA tensor");
    TORCH_CHECK(x.dim() == 2, "x must be reshaped to 2D [M, K] before quantize_to_int8_rowscale_ext");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kHalf,
                "x must have dtype torch.bfloat16 or torch.float16");
    const int64_t M = x.size(0);
    const int64_t K = x.size(1);
    TORCH_CHECK(M >= 0 && M <= MAX_DIM && K >= 1 && K <= MAX_DIM, "M, K out of supported range");

    c10::cuda::CUDAGuard device_guard(x.device());
    check_sm75_device(x);
    auto x_int8 = torch::empty({M, K}, x.options().dtype(at::kChar));
    auto s_x = torch::empty({M}, x.options().dtype(at::kFloat));
    if (M > 0) {
        cudaStream_t stream = at::cuda::getCurrentCUDAStream();
        launch_quantize_rowwise_int8(x, x_int8, s_x, stream);
    }
    return std::make_tuple(x_int8, s_x);
}

torch::Tensor turing_int8_rowwise_linear_prequant_x_ext(
    const torch::Tensor& x_int8,
    const torch::Tensor& s_x,
    const torch::Tensor& w_int8,
    const torch::Tensor& w_scale,
    const c10::optional<torch::Tensor>& bias_opt,
    const std::string& backend,
    const std::string& out_dtype,
    int64_t cublas_m_tile) {

    TORCH_CHECK(x_int8.is_cuda() && s_x.is_cuda() && w_int8.is_cuda() && w_scale.is_cuda(),
                "x_int8, s_x, w_int8, and w_scale must be CUDA tensors");
    TORCH_CHECK(x_int8.device() == w_int8.device() && x_int8.device() == s_x.device() &&
                x_int8.device() == w_scale.device(),
                "All input tensors must be on the same CUDA device");
    TORCH_CHECK(x_int8.dim() == 2 && w_int8.dim() == 2, "x_int8 and w_int8 must be 2D tensors");
    TORCH_CHECK(x_int8.is_contiguous() && s_x.is_contiguous() &&
                w_int8.is_contiguous() && w_scale.is_contiguous(),
                "x_int8, s_x, w_int8, and w_scale must be contiguous");
    TORCH_CHECK(x_int8.scalar_type() == at::kChar && w_int8.scalar_type() == at::kChar,
                "x_int8 and w_int8 must have dtype torch.int8");
    TORCH_CHECK(s_x.scalar_type() == at::kFloat, "s_x must have dtype torch.float32");

    const int64_t M64 = x_int8.size(0);
    const int64_t K64 = x_int8.size(1);
    const int64_t N64 = w_int8.size(0);
    TORCH_CHECK(w_int8.size(1) == K64, "K dimension mismatch between x_int8 and w_int8");
    TORCH_CHECK(M64 >= 0 && M64 <= MAX_DIM && N64 >= 1 && N64 <= MAX_DIM && K64 >= 1 && K64 <= MAX_DIM,
                "M, N, K must be within [1, 2^30]");
    TORCH_CHECK(s_x.numel() == M64, "s_x must have M elements");
    TORCH_CHECK(w_scale.numel() == N64, "w_scale must have N elements");

    const int w_scale_dtype = parse_dtype_code(w_scale.scalar_type(), "w_scale");
    int bias_dtype = DTYPE_FP32;
    const void* bias_ptr = nullptr;
    if (bias_opt.has_value() && bias_opt->defined()) {
        TORCH_CHECK(bias_opt->is_cuda() && bias_opt->device() == x_int8.device() &&
                    bias_opt->is_contiguous() && bias_opt->numel() == N64,
                    "bias must be a contiguous CUDA tensor of length N on the same device");
        bias_dtype = parse_dtype_code(bias_opt->scalar_type(), "bias");
        bias_ptr = bias_opt->data_ptr();
    }

    at::ScalarType out_st = at::kBFloat16;
    const int out_dtype_code = parse_out_dtype(out_dtype, out_st);

    c10::cuda::CUDAGuard device_guard(x_int8.device());
    check_sm75_device(x_int8);
    auto out_c = torch::empty({M64, N64}, x_int8.options().dtype(out_st));
    if (M64 == 0) {
        return out_c;
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (backend == "w8a8_imma_fused") {
        dispatch_w8a8_imma_fused(
            x_int8, s_x, w_int8, w_scale, w_scale_dtype,
            bias_ptr, bias_dtype, out_c, out_dtype_code, stream);
    } else if (backend == "w8a8_imma_cublas") {
        run_w8a8_imma_cublas(
            x_int8, s_x, w_int8, w_scale, w_scale_dtype,
            bias_opt, bias_dtype, out_c, out_dtype_code,
            static_cast<int>(cublas_m_tile), stream);
    } else {
        TORCH_CHECK(false, "Unsupported prequant backend: ", backend);
    }
    return out_c;
}

torch::Tensor turing_int8_rowwise_linear_ext(
    const torch::Tensor& x,
    const torch::Tensor& w_int8,
    const torch::Tensor& w_scale,
    const c10::optional<torch::Tensor>& bias_opt,
    const std::string& backend,
    const std::string& out_dtype,
    int64_t cublas_m_tile) {

    TORCH_CHECK(x.is_cuda() && w_int8.is_cuda() && w_scale.is_cuda(),
                "x, w_int8, and w_scale must be CUDA tensors");
    TORCH_CHECK(x.device() == w_int8.device() && x.device() == w_scale.device(),
                "x, w_int8, and w_scale must be on the same CUDA device");
    TORCH_CHECK(x.dim() == 2 && w_int8.dim() == 2, "x and w_int8 must be 2D tensors");
    TORCH_CHECK(x.is_contiguous() && w_int8.is_contiguous() && w_scale.is_contiguous(),
                "x, w_int8, and w_scale must be contiguous");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kHalf,
                "x must have dtype torch.bfloat16 or torch.float16");
    TORCH_CHECK(w_int8.scalar_type() == at::kChar, "w_int8 must have dtype torch.int8");

    const int64_t M64 = x.size(0);
    const int64_t K64 = x.size(1);
    const int64_t N64 = w_int8.size(0);
    TORCH_CHECK(w_int8.size(1) == K64, "K dimension mismatch between x and w_int8");
    TORCH_CHECK(M64 >= 0 && M64 <= MAX_DIM && N64 >= 1 && N64 <= MAX_DIM && K64 >= 1 && K64 <= MAX_DIM,
                "M, N, K must be within [1, 2^30]");
    TORCH_CHECK(w_scale.numel() == N64, "w_scale must have N elements");

    const int w_scale_dtype = parse_dtype_code(w_scale.scalar_type(), "w_scale");
    int bias_dtype = DTYPE_FP32;
    const void* bias_ptr = nullptr;
    if (bias_opt.has_value() && bias_opt->defined()) {
        TORCH_CHECK(bias_opt->is_cuda() && bias_opt->device() == x.device() &&
                    bias_opt->is_contiguous() && bias_opt->numel() == N64,
                    "bias must be a contiguous CUDA tensor of length N on the same device");
        bias_dtype = parse_dtype_code(bias_opt->scalar_type(), "bias");
        bias_ptr = bias_opt->data_ptr();
    }

    at::ScalarType out_st = at::kBFloat16;
    const int out_dtype_code = parse_out_dtype(out_dtype, out_st);

    c10::cuda::CUDAGuard device_guard(x.device());
    check_sm75_device(x);
    auto out_c = torch::empty({M64, N64}, x.options().dtype(out_st));
    if (M64 == 0) {
        return out_c;
    }

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (backend == "w8a16_hmma") {
        dispatch_w8a16_hmma(
            x, w_int8, w_scale, w_scale_dtype,
            bias_ptr, bias_dtype, out_c, out_dtype_code, stream);
        return out_c;
    }

    auto x_int8 = torch::empty({M64, K64}, x.options().dtype(at::kChar));
    auto s_x = torch::empty({M64}, x.options().dtype(at::kFloat));
    launch_quantize_rowwise_int8(x, x_int8, s_x, stream);

    if (backend == "w8a8_imma_fused") {
        dispatch_w8a8_imma_fused(
            x_int8, s_x, w_int8, w_scale, w_scale_dtype,
            bias_ptr, bias_dtype, out_c, out_dtype_code, stream);
    } else if (backend == "w8a8_imma_cublas") {
        run_w8a8_imma_cublas(
            x_int8, s_x, w_int8, w_scale, w_scale_dtype,
            bias_opt, bias_dtype, out_c, out_dtype_code,
            static_cast<int>(cublas_m_tile), stream);
    } else {
        TORCH_CHECK(false, "Unsupported backend: ", backend);
    }
    return out_c;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("unpack_int8_to_fp16_ext", &unpack_int8_to_fp16_ext,
          "Branchless SWAR signed int8 -> IEEE float16 unpack on SM 7.5");
    m.def("quantize_to_int8_rowscale_ext", &quantize_to_int8_rowscale_ext,
          "Single-pass outlier-safe dynamic BF16/FP16 -> INT8 row-wise quantization");
    m.def("turing_int8_rowwise_linear_prequant_x_ext", &turing_int8_rowwise_linear_prequant_x_ext,
          "SM 7.5 per-row INT8 Linear from pre-quantized (x_int8, s_x)");
    m.def("turing_int8_rowwise_linear_ext", &turing_int8_rowwise_linear_ext,
          "SM 7.5 direct per-row INT8 weight Linear (W8A8 IMMA.8816 & W8A16 HMMA.1688)");
}
