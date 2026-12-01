// SM 7.5 (Turing) Blackwell MXFP4 (E2M1 + E8M0) & NVFP4 (E2M1 + E4M3 + global) Tensor Core kernels
// Dual Turing Tensor Core pipes:
//   Path A ("hmma"): Lossless E2M1 -> FP16 register unpack + mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32
//   Path B ("imma"): Exact-integer E2M1*2 -> INT8 register unpack + dynamic W4A8 + mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <tuple>
#include <string>
#include "sm75_mxfp4_moe_raw.cuh"

namespace {

constexpr int64_t MAX_DIM = 1LL << 30;

enum class ActType : int {
    FP16 = 0,
    BF16 = 1,
    FP32 = 2,
};

enum class OutType : int {
    FP16 = 0,
    BF16 = 1,
    FP32 = 2,
};

// ---------------------------------------------------------------------------
// Exact E8M0 / E4M3FN / E2M1 numeric helpers
// ---------------------------------------------------------------------------

__device__ __host__ __forceinline__ float e8m0_to_f32(uint8_t raw) {
    uint32_t bits = (raw == 0u)
        ? 0x00400000u  // 2^-127 exact IEEE FP32 subnormal per OCP MX v1.0
        : ((raw == 255u) ? 0x7FC00000u : (static_cast<uint32_t>(raw) << 23));
#ifdef __CUDA_ARCH__
    return __uint_as_float(bits);
#else
    float out;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
#endif
}

__device__ __host__ __forceinline__ float e4m3fn_to_f32(uint8_t raw) {
    uint32_t s = static_cast<uint32_t>(raw & 0x80u) << 24;
    uint32_t e = (raw >> 3) & 0x0Fu;
    uint32_t m = raw & 0x07u;
    if (e == 0u) {
        if (m == 0u) {
#ifdef __CUDA_ARCH__
            return __uint_as_float(s);
#else
            float z;
            std::memcpy(&z, &s, sizeof(float));
            return z;
#endif
        }
        float val = static_cast<float>(m) * (1.0f / 512.0f);
        return (s != 0u) ? -val : val;
    }
    if (e == 15u && m == 7u) {
        uint32_t nan_bits = 0x7FC00000u;
#ifdef __CUDA_ARCH__
        return __uint_as_float(nan_bits);
#else
        float nan_v;
        std::memcpy(&nan_v, &nan_bits, sizeof(float));
        return nan_v;
#endif
    }
    uint32_t bits = s | ((e + 120u) << 23) | (m << 20);
#ifdef __CUDA_ARCH__
    return __uint_as_float(bits);
#else
    float out;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
#endif
}

__device__ __forceinline__ uint8_t f32_to_e4m3fn_nonneg(float val) {
    if (!(val > 0.0f)) {
        return 0u;
    }
    if (val >= 448.0f) {
        return 0x7Eu;  // max finite E4M3FN = 448.0
    }
    if (val < (1.0f / 64.0f)) {
        int m = __float2int_rn(val * 512.0f);
        if (m <= 0) return 0u;
        if (m >= 8) return 0x08u;
        return static_cast<uint8_t>(m);
    }
    uint32_t bits = __float_as_uint(val);
    int exp_unbiased = static_cast<int>((bits >> 23) & 0xFFu) - 127;
    uint32_t mant23 = bits & 0x7FFFFFu;
    uint32_t m3 = mant23 >> 20;
    uint32_t rem = mant23 & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (m3 & 1u))) {
        ++m3;
        if (m3 == 8u) {
            m3 = 0u;
            ++exp_unbiased;
        }
    }
    int e_biased = exp_unbiased + 7;
    if (e_biased > 15 || (e_biased == 15 && m3 >= 7u)) {
        return 0x7Eu;
    }
    if (e_biased <= 0) {
        return 0u;
    }
    return static_cast<uint8_t>((static_cast<uint32_t>(e_biased) << 3) | m3);
}

__device__ __forceinline__ uint8_t quantize_e2m1_rne(float x) {
    uint8_t sign = (x < 0.0f) ? 0x08u : 0x00u;
    float ax = fabsf(x);
    uint8_t mag;
    if (ax <= 0.25f) {
        mag = 0u;
    } else if (ax < 0.75f) {
        mag = 1u;
    } else if (ax <= 1.25f) {
        mag = 2u;
    } else if (ax < 1.75f) {
        mag = 3u;
    } else if (ax <= 2.50f) {
        mag = 4u;
    } else if (ax < 3.50f) {
        mag = 5u;
    } else if (ax <= 5.00f) {
        mag = 6u;
    } else {
        mag = 7u;
    }
    return (mag == 0u) ? 0u : (sign | mag);
}

__device__ __forceinline__ float exp2_clamped(int exp_unbiased) {
    int e = exp_unbiased < -126 ? -126 : (exp_unbiased > 126 ? 126 : exp_unbiased);
    uint32_t bits = static_cast<uint32_t>(127 + e) << 23;
    return __uint_as_float(bits);
}

__device__ __forceinline__ int compute_act_fp16_shift(float max_abs) {
    if (!(max_abs > 0.0f)) {
        return 0;
    }
    uint32_t bits = __float_as_uint(max_abs);
    int biased = static_cast<int>((bits >> 23) & 0xFFu);
    int e_unbiased = (biased == 0) ? -126 : (biased - 127);
    if (e_unbiased >= -14 && e_unbiased <= 14) {
        return 0;
    }
    int shift = e_unbiased - 14;
    return shift < -126 ? -126 : (shift > 126 ? 126 : shift);
}

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t raw) {
    return __uint_as_float(static_cast<uint32_t>(raw) << 16);
}

// ---------------------------------------------------------------------------
// Register-level PRMT unpackers for packed 4-bit E2M1 weights
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t unpack_e2m1x2_to_half2_bits(uint32_t packed_byte) {
    constexpr uint32_t LUT_LO = 0x3E3C3800u;  // +0.0, +0.5, +1.0, +1.5 FP16 high bytes
    constexpr uint32_t LUT_HI = 0x46444240u;  // +2.0, +3.0, +4.0, +6.0 FP16 high bytes
    uint32_t sel = ((packed_byte & 0x07u) << 4) | ((packed_byte & 0x70u) << 8);
    uint32_t mag_h2;
    asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(mag_h2) : "r"(LUT_LO), "r"(LUT_HI), "r"(sel));
    uint32_t signs = ((packed_byte & 0x08u) << 12) | ((packed_byte & 0x80u) << 24);
    return mag_h2 | signs;
}

__device__ __forceinline__ uint4 unpack_e2m1x8_to_half8(uint32_t p4) {
    uint4 out;
    out.x = unpack_e2m1x2_to_half2_bits(p4 & 0xFFu);
    out.y = unpack_e2m1x2_to_half2_bits((p4 >> 8) & 0xFFu);
    out.z = unpack_e2m1x2_to_half2_bits((p4 >> 16) & 0xFFu);
    out.w = unpack_e2m1x2_to_half2_bits((p4 >> 24) & 0xFFu);
    return out;
}

__device__ __forceinline__ uint32_t unpack_e2m1x4_to_s8x4(uint32_t p2) {
    constexpr uint32_t POS_LO = 0x03020100u;  //  0,  1,  2,  3
    constexpr uint32_t POS_HI = 0x0C080604u;  //  4,  6,  8, 12
    constexpr uint32_t NEG_LO = 0xFDFEFF00u;  //  0, -1, -2, -3 (two's complement, -0 -> 0)
    constexpr uint32_t NEG_HI = 0xF4F8FAFCu;  // -4, -6, -8,-12
    uint32_t mag_sel = p2 & 0x7777u;
    uint32_t sign_sel = (p2 >> 3) & 0x1111u;
    uint32_t pos4, neg4, mask4;
    asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(pos4) : "r"(POS_LO), "r"(POS_HI), "r"(mag_sel));
    asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(neg4) : "r"(NEG_LO), "r"(NEG_HI), "r"(mag_sel));
    asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(mask4) : "r"(0x0000FF00u), "r"(0u), "r"(sign_sel));
    return (pos4 & ~mask4) | (neg4 & mask4);
}

__device__ __forceinline__ uint4 unpack_e2m1x16_to_s8x16(uint2 p8) {
    uint4 out;
    out.x = unpack_e2m1x4_to_s8x4(p8.x & 0xFFFFu);
    out.y = unpack_e2m1x4_to_s8x4(p8.x >> 16);
    out.z = unpack_e2m1x4_to_s8x4(p8.y & 0xFFFFu);
    out.w = unpack_e2m1x4_to_s8x4(p8.y >> 16);
    return out;
}

// ---------------------------------------------------------------------------
// Shared memory swizzles & SM 7.5 PTX Tensor Core / LDSM instructions
// ---------------------------------------------------------------------------

__device__ __forceinline__ int swiz32_b16_offset(int row, int col_b16) {
    return row * 32 + (col_b16 ^ (((row >> 1) & 3) << 3));
}

__device__ __forceinline__ int swiz16_b16_offset(int row, int col_b16) {
    return row * 16 + (col_b16 ^ (((row >> 2) & 1) << 3));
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

__device__ __forceinline__ void mma_m16n8k8_f32(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0, const float (&c)[4]) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a0), "r"(a1), "r"(b0), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3])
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

// ---------------------------------------------------------------------------
// Compact Global Load & Epilogue Helpers (minimizes live registers across MMA!)
// ---------------------------------------------------------------------------

__device__ __forceinline__ float load_bias_val(const void* bias, int bias_type, int col) {
    if (bias == nullptr) {
        return 0.0f;
    }
    if (bias_type == 0) {
        return __half2float(__ldg(static_cast<const half*>(bias) + col));
    } else if (bias_type == 1) {
        return bf16_bits_to_f32(__ldg(static_cast<const uint16_t*>(bias) + col));
    } else {
        return __ldg(static_cast<const float*>(bias) + col);
    }
}

__device__ __forceinline__ void store_pair_rt(
    void* C, OutType out_t, int row, int col0, int M, int N, float v0, float v1,
    const void* bias, int bias_type, bool fuse_swiglu = false) {
    if (row >= M) {
        return;
    }
    if (bias != nullptr) {
        if (col0 < N) v0 += load_bias_val(bias, bias_type, col0);
        if (col0 + 1 < N) v1 += load_bias_val(bias, bias_type, col0 + 1);
    }
    if (fuse_swiglu) {
        if (col0 + 1 >= N) {
            return;
        }
        const float silu_v0 = (v0 < -88.0f) ? 0.0f : (v0 / (1.0f + __expf(-v0)));
        const float swiglu = silu_v0 * v1;
        const int n_half = N >> 1;
        const size_t idx = static_cast<size_t>(row) * n_half + (col0 >> 1);
        if (out_t == OutType::FP32) {
            static_cast<float*>(C)[idx] = swiglu;
        } else if (out_t == OutType::FP16) {
            static_cast<half*>(C)[idx] = __float2half_rn(swiglu);
        } else {
            static_cast<__nv_bfloat16*>(C)[idx] = __float2bfloat16_rn(swiglu);
        }
        return;
    }
    if (out_t == OutType::FP32) {
        float* ptr = static_cast<float*>(C) + static_cast<size_t>(row) * N;
        if ((N & 1) == 0 && col0 + 1 < N) {
            *reinterpret_cast<float2*>(ptr + col0) = make_float2(v0, v1);
        } else {
            if (col0 < N) ptr[col0] = v0;
            if (col0 + 1 < N) ptr[col0 + 1] = v1;
        }
    } else if (out_t == OutType::FP16) {
        half* ptr = static_cast<half*>(C) + static_cast<size_t>(row) * N;
        if ((N & 1) == 0 && col0 + 1 < N) {
            *reinterpret_cast<__half2*>(ptr + col0) = __floats2half2_rn(v0, v1);
        } else {
            if (col0 < N) ptr[col0] = __float2half_rn(v0);
            if (col0 + 1 < N) ptr[col0 + 1] = __float2half_rn(v1);
        }
    } else {
        __nv_bfloat16* ptr = static_cast<__nv_bfloat16*>(C) + static_cast<size_t>(row) * N;
        if ((N & 1) == 0 && col0 + 1 < N) {
            *reinterpret_cast<__nv_bfloat162*>(ptr + col0) = __floats2bfloat162_rn(v0, v1);
        } else {
            if (col0 < N) ptr[col0] = __float2bfloat16_rn(v0);
            if (col0 + 1 < N) ptr[col0 + 1] = __float2bfloat16_rn(v1);
        }
    }
}

__device__ __forceinline__ uint32_t load_w_packed_u32(
    const uint8_t* W, int row, int k_elem, int N, int K, int K_packed, bool aligned_u32) {
    if (row >= N || k_elem >= K) {
        return 0u;
    }
    const int byte_col = k_elem >> 1;
    const uint8_t* row_ptr = W + static_cast<size_t>(row) * K_packed;
    if (aligned_u32 && (k_elem + 8 <= K)) {
        return __ldg(reinterpret_cast<const uint32_t*>(row_ptr + byte_col));
    }
    uint32_t out = 0u;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        int ke = k_elem + b * 2;
        if (ke < K) {
            uint8_t raw = __ldg(row_ptr + byte_col + b);
            if (ke + 1 >= K) {
                raw &= 0x0Fu;
            }
            out |= (static_cast<uint32_t>(raw) << (b * 8));
        }
    }
    return out;
}

__device__ __forceinline__ uint2 load_w_packed_u64(
    const uint8_t* W, int row, int k_elem, int N, int K, int K_packed, bool aligned_u64) {
    if (row >= N || k_elem >= K) {
        return make_uint2(0u, 0u);
    }
    const int byte_col = k_elem >> 1;
    const uint8_t* row_ptr = W + static_cast<size_t>(row) * K_packed;
    if (aligned_u64 && (k_elem + 16 <= K)) {
        return __ldg(reinterpret_cast<const uint2*>(row_ptr + byte_col));
    }
    uint32_t lo = load_w_packed_u32(W, row, k_elem, N, K, K_packed, false);
    uint32_t hi = load_w_packed_u32(W, row, k_elem + 8, N, K, K_packed, false);
    return make_uint2(lo, hi);
}

__device__ __forceinline__ uint4 load_w_packed_u128(
    const uint8_t* W, int row, int k_elem, int N, int K, int K_packed, bool aligned_u128) {
    if (row >= N || k_elem >= K) {
        return make_uint4(0u, 0u, 0u, 0u);
    }
    const int byte_col = k_elem >> 1;
    const uint8_t* row_ptr = W + static_cast<size_t>(row) * K_packed;
    if (aligned_u128 && (k_elem + 32 <= K)) {
        return __ldg(reinterpret_cast<const uint4*>(row_ptr + byte_col));
    }
    uint2 lo = load_w_packed_u64(W, row, k_elem, N, K, K_packed, false);
    uint2 hi = load_w_packed_u64(W, row, k_elem + 16, N, K, K_packed, false);
    return make_uint4(lo.x, lo.y, hi.x, hi.y);
}

// Compact raw 8-element activation buffer (16B = 4 regs for FP16/BF16, 32B = 8 regs for FP32)
template <ActType ACT_T>
struct RawAct8 {
    uint4 u;
};

template <>
struct RawAct8<ActType::FP32> {
    float4 lo;
    float4 hi;
};

struct ActVec8F32 {
    float v[8];
};

struct ActVec4F32 {
    float v[4];
};

template <ActType ACT_T>
__device__ __forceinline__ RawAct8<ACT_T> load_raw_act8(
    const void* A, int row, int col, int M, int K, bool aligned16) {
    RawAct8<ACT_T> out{};
    if (row >= M || col >= K) {
        return out;
    }
    if constexpr (ACT_T == ActType::FP16 || ACT_T == ActType::BF16) {
        const uint16_t* ptr = static_cast<const uint16_t*>(A) + static_cast<size_t>(row) * K + col;
        if (aligned16 && (col + 8 <= K)) {
            out.u = __ldg(reinterpret_cast<const uint4*>(ptr));
        } else {
            uint16_t tmp[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                tmp[i] = (col + i < K) ? __ldg(ptr + i) : 0u;
            }
            out.u = *reinterpret_cast<const uint4*>(tmp);
        }
    } else {
        const float* ptr = static_cast<const float*>(A) + static_cast<size_t>(row) * K + col;
        if (aligned16 && (col + 8 <= K)) {
            out.lo = __ldg(reinterpret_cast<const float4*>(ptr));
            out.hi = __ldg(reinterpret_cast<const float4*>(ptr + 4));
        } else {
            float tmp[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                tmp[i] = (col + i < K) ? __ldg(ptr + i) : 0.0f;
            }
            out.lo = make_float4(tmp[0], tmp[1], tmp[2], tmp[3]);
            out.hi = make_float4(tmp[4], tmp[5], tmp[6], tmp[7]);
        }
    }
    return out;
}

template <ActType ACT_T>
__device__ __forceinline__ ActVec8F32 decode_raw_act8(const RawAct8<ACT_T>& raw) {
    ActVec8F32 out;
    if constexpr (ACT_T == ActType::FP16) {
        __half2 h0 = *reinterpret_cast<const __half2*>(&raw.u.x);
        __half2 h1 = *reinterpret_cast<const __half2*>(&raw.u.y);
        __half2 h2 = *reinterpret_cast<const __half2*>(&raw.u.z);
        __half2 h3 = *reinterpret_cast<const __half2*>(&raw.u.w);
        out.v[0] = __low2float(h0);  out.v[1] = __high2float(h0);
        out.v[2] = __low2float(h1);  out.v[3] = __high2float(h1);
        out.v[4] = __low2float(h2);  out.v[5] = __high2float(h2);
        out.v[6] = __low2float(h3);  out.v[7] = __high2float(h3);
    } else if constexpr (ACT_T == ActType::BF16) {
        const uint16_t* u = reinterpret_cast<const uint16_t*>(&raw.u);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            out.v[i] = bf16_bits_to_f32(u[i]);
        }
    } else {
        out.v[0] = raw.lo.x; out.v[1] = raw.lo.y; out.v[2] = raw.lo.z; out.v[3] = raw.lo.w;
        out.v[4] = raw.hi.x; out.v[5] = raw.hi.y; out.v[6] = raw.hi.z; out.v[7] = raw.hi.w;
    }
    return out;
}

template <ActType ACT_T>
__device__ __forceinline__ ActVec8F32 load_act_vec8_f32(
    const void* A, int row, int col, int M, int K, bool aligned16) {
    return decode_raw_act8<ACT_T>(load_raw_act8<ACT_T>(A, row, col, M, K, aligned16));
}

template <ActType ACT_T>
__device__ __forceinline__ ActVec4F32 load_act_vec4_f32(
    const void* A, int row, int col, int M, int K, bool aligned8) {
    ActVec4F32 out{};
    if (row >= M || col >= K) {
        return out;
    }
    if constexpr (ACT_T == ActType::FP16) {
        const half* ptr = static_cast<const half*>(A) + static_cast<size_t>(row) * K + col;
        if (aligned8 && (col + 4 <= K)) {
            uint2 raw = __ldg(reinterpret_cast<const uint2*>(ptr));
            __half2 h0 = *reinterpret_cast<const __half2*>(&raw.x);
            __half2 h1 = *reinterpret_cast<const __half2*>(&raw.y);
            out.v[0] = __low2float(h0); out.v[1] = __high2float(h0);
            out.v[2] = __low2float(h1); out.v[3] = __high2float(h1);
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                out.v[i] = (col + i < K) ? __half2float(__ldg(ptr + i)) : 0.0f;
            }
        }
    } else if constexpr (ACT_T == ActType::BF16) {
        const uint16_t* ptr = static_cast<const uint16_t*>(A) + static_cast<size_t>(row) * K + col;
        if (aligned8 && (col + 4 <= K)) {
            uint2 raw = __ldg(reinterpret_cast<const uint2*>(ptr));
            const uint16_t* u = reinterpret_cast<const uint16_t*>(&raw);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                out.v[i] = bf16_bits_to_f32(u[i]);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                out.v[i] = (col + i < K) ? bf16_bits_to_f32(__ldg(ptr + i)) : 0.0f;
            }
        }
    } else {
        const float* ptr = static_cast<const float*>(A) + static_cast<size_t>(row) * K + col;
        if (aligned8 && (col + 4 <= K)) {
            float4 f0 = __ldg(reinterpret_cast<const float4*>(ptr));
            out.v[0] = f0.x; out.v[1] = f0.y; out.v[2] = f0.z; out.v[3] = f0.w;
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                out.v[i] = (col + i < K) ? __ldg(ptr + i) : 0.0f;
            }
        }
    }
    return out;
}

__device__ __forceinline__ uint2 load_fp16_vec4_raw(
    const half* A, int row, int col, int M, int K, bool aligned8) {
    uint2 out = make_uint2(0u, 0u);
    if (row >= M || col >= K) {
        return out;
    }
    const half* ptr = A + static_cast<size_t>(row) * K + col;
    if (aligned8 && (col + 4 <= K)) {
        return __ldg(reinterpret_cast<const uint2*>(ptr));
    }
    half tmp[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        tmp[i] = (col + i < K) ? __ldg(ptr + i) : __float2half(0.0f);
    }
    return *reinterpret_cast<const uint2*>(tmp);
}

__device__ __forceinline__ uint4 pack_f32x8_to_half8(const ActVec8F32& v, float inv_s) {
    __half2 h0 = __floats2half2_rn(v.v[0] * inv_s, v.v[1] * inv_s);
    __half2 h1 = __floats2half2_rn(v.v[2] * inv_s, v.v[3] * inv_s);
    __half2 h2 = __floats2half2_rn(v.v[4] * inv_s, v.v[5] * inv_s);
    __half2 h3 = __floats2half2_rn(v.v[6] * inv_s, v.v[7] * inv_s);
    uint4 out;
    out.x = *reinterpret_cast<uint32_t*>(&h0);
    out.y = *reinterpret_cast<uint32_t*>(&h1);
    out.z = *reinterpret_cast<uint32_t*>(&h2);
    out.w = *reinterpret_cast<uint32_t*>(&h3);
    return out;
}

__device__ __forceinline__ uint2 pack_f32x4_to_half4(const ActVec4F32& v, float inv_s) {
    __half2 h0 = __floats2half2_rn(v.v[0] * inv_s, v.v[1] * inv_s);
    __half2 h1 = __floats2half2_rn(v.v[2] * inv_s, v.v[3] * inv_s);
    uint2 out;
    out.x = *reinterpret_cast<uint32_t*>(&h0);
    out.y = *reinterpret_cast<uint32_t*>(&h1);
    return out;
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

__device__ __forceinline__ uint8_t quant_s8_with_inv(float x, float amax, float inv_s) {
    if (!(amax > 0.0f)) {
        return 0u;
    }
    float scaled = (amax < 1.0e-30f) ? ((x * 1.0e30f) * inv_s) : (x * inv_s);
    int q = __float2int_rn(scaled);
    q = q < -127 ? -127 : (q > 127 ? 127 : q);
    return static_cast<uint8_t>(static_cast<int8_t>(q));
}

__device__ __forceinline__ uint2 pack_f32x8_to_s8x8(const ActVec8F32& v, float amax) {
    float inv_s = compute_s8_inv_scale(amax);
    uint32_t lo =
        static_cast<uint32_t>(quant_s8_with_inv(v.v[0], amax, inv_s)) |
        (static_cast<uint32_t>(quant_s8_with_inv(v.v[1], amax, inv_s)) << 8) |
        (static_cast<uint32_t>(quant_s8_with_inv(v.v[2], amax, inv_s)) << 16) |
        (static_cast<uint32_t>(quant_s8_with_inv(v.v[3], amax, inv_s)) << 24);
    uint32_t hi =
        static_cast<uint32_t>(quant_s8_with_inv(v.v[4], amax, inv_s)) |
        (static_cast<uint32_t>(quant_s8_with_inv(v.v[5], amax, inv_s)) << 8) |
        (static_cast<uint32_t>(quant_s8_with_inv(v.v[6], amax, inv_s)) << 16) |
        (static_cast<uint32_t>(quant_s8_with_inv(v.v[7], amax, inv_s)) << 24);
    return make_uint2(lo, hi);
}

__device__ __forceinline__ uint32_t pack_f32x4_to_s8x4(const ActVec4F32& v, float amax) {
    float inv_s = compute_s8_inv_scale(amax);
    return
        static_cast<uint32_t>(quant_s8_with_inv(v.v[0], amax, inv_s)) |
        (static_cast<uint32_t>(quant_s8_with_inv(v.v[1], amax, inv_s)) << 8) |
        (static_cast<uint32_t>(quant_s8_with_inv(v.v[2], amax, inv_s)) << 16) |
        (static_cast<uint32_t>(quant_s8_with_inv(v.v[3], amax, inv_s)) << 24);
}

// ---------------------------------------------------------------------------
// Split-K deterministic reduction epilogue kernel
// ---------------------------------------------------------------------------

__global__ __launch_bounds__(256) void splitk_reduce_epilogue_kernel(
    const float* __restrict__ partial,
    void* __restrict__ C,
    OutType out_t,
    const void* __restrict__ bias,
    int bias_type,
    int split_k,
    int M,
    int N,
    bool fuse_swiglu) {
    const size_t total_pairs = static_cast<size_t>(M) * ((N + 1) / 2);
    const size_t pair_idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    if (pair_idx >= total_pairs) {
        return;
    }
    const int pairs_per_row = (N + 1) / 2;
    const int row = static_cast<int>(pair_idx / pairs_per_row);
    const int col0 = static_cast<int>(pair_idx % pairs_per_row) * 2;
    const size_t stride_split = static_cast<size_t>(M) * N;
    const size_t base = static_cast<size_t>(row) * N + col0;

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    if ((N & 1) == 0 && col0 + 1 < N) {
        for (int s = 0; s < split_k; ++s) {
            float2 v = *reinterpret_cast<const float2*>(partial + s * stride_split + base);
            sum0 += v.x;
            sum1 += v.y;
        }
    } else {
        for (int s = 0; s < split_k; ++s) {
            if (col0 < N) sum0 += partial[s * stride_split + base];
            if (col0 + 1 < N) sum1 += partial[s * stride_split + base + 1];
        }
    }
    store_pair_rt(C, out_t, row, col0, M, N, sum0, sum1, bias, bias_type, fuse_swiglu);
}

// ---------------------------------------------------------------------------
// PATH A ("hmma") — Decode Kernel (BM=16 or 32, BN=64, BK=32, 128 threads, Split-K)
// ---------------------------------------------------------------------------

template <int BM, bool IS_NVFP4, ActType ACT_T, bool WRITE_PARTIAL>
__global__ __launch_bounds__(128) void sm75_mxfp4_hmma_decode_kernel(
    const void* __restrict__ A,
    const uint8_t* __restrict__ W_fp4,
    const uint8_t* __restrict__ scale_W,
    const float* __restrict__ global_scale_ptr,
    float global_scale_val,
    void* __restrict__ C,
    OutType out_t,
    const void* __restrict__ bias,
    int bias_type,
    int M, int N, int K, int K_packed, int scale_stride,
    int tiles_per_split,
    bool aligned_a, bool aligned_w, bool fuse_swiglu) {

    static_assert(BM == 16 || BM == 32);
    constexpr int BN = 64;
    constexpr int BK = 32;
    constexpr int M_TILES = BM / 16;
    constexpr int SCALE_BLOCKS = IS_NVFP4 ? 2 : 1;

    extern __shared__ char smem_raw[];
    half* smem_A = reinterpret_cast<half*>(smem_raw);
    half* smem_B = smem_A + 2 * BM * BK;
    float* smem_sB = reinterpret_cast<float*>(smem_B + 2 * BN * BK);
    float* smem_sA = smem_sB + 2 * SCALE_BLOCKS * BN;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_n = warp_id * 16;

    const int cta_n = blockIdx.x * BN;
    const int cta_m = blockIdx.y * BM;
    const int split_id = blockIdx.z;

    const int num_k_tiles = (K + BK - 1) / BK;
    const int k_start = split_id * tiles_per_split;
    const int k_end = min(num_k_tiles, k_start + tiles_per_split);
    if (k_start >= k_end) {
        if constexpr (WRITE_PARTIAL) {
            const int group_id = lane >> 2;
            const int tid_in_grp = lane & 3;
            float* C_part = static_cast<float*>(C) + static_cast<size_t>(split_id) * M * N;
            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) {
                int out_r0 = cta_m + mi * 16 + group_id;
                int out_r1 = out_r0 + 8;
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    int out_c0 = cta_n + warp_n + ni * 8 + tid_in_grp * 2;
                    store_pair_rt(C_part, OutType::FP32, out_r0, out_c0, M, N, 0.0f, 0.0f, nullptr, 0);
                    store_pair_rt(C_part, OutType::FP32, out_r1, out_c0, M, N, 0.0f, 0.0f, nullptr, 0);
                }
            }
        }
        return;
    }

    const float g_scale = IS_NVFP4
        ? ((global_scale_ptr != nullptr) ? __ldg(global_scale_ptr) : global_scale_val)
        : 1.0f;

    float acc[M_TILES][2][4];
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }

    constexpr int A_THREADS_PER_ROW = (BM == 16) ? 8 : 4;
    const int row_a = tid / A_THREADS_PER_ROW;
    const int col_a = (tid % A_THREADS_PER_ROW) * (32 / A_THREADS_PER_ROW);
    const int row_b = tid >> 1;
    const int col_b16 = (tid & 1) * 16;

    uint2 ldg_a_fp16_4;
    ActVec4F32 ldg_a_f32_4;
    RawAct8<ACT_T> ldg_a_raw_8;
    uint2 ldg_b_packed;
    uint8_t ldg_sb_raw;

    auto issue_loads = [&](int kt) {
        const int k_base = kt * BK;
        if constexpr (BM == 16) {
            if constexpr (ACT_T == ActType::FP16) {
                ldg_a_fp16_4 = load_fp16_vec4_raw(
                    static_cast<const half*>(A), cta_m + row_a, k_base + col_a, M, K, aligned_a);
            } else {
                ldg_a_f32_4 = load_act_vec4_f32<ACT_T>(A, cta_m + row_a, k_base + col_a, M, K, aligned_a);
            }
        } else {
            ldg_a_raw_8 = load_raw_act8<ACT_T>(A, cta_m + row_a, k_base + col_a, M, K, aligned_a);
        }
        ldg_b_packed = load_w_packed_u64(W_fp4, cta_n + row_b, k_base + col_b16, N, K, K_packed, aligned_w);
        if (cta_n + row_b < N) {
            if constexpr (IS_NVFP4) {
                int sb_idx = kt * 2 + (tid & 1);
                int max_sb = (K + 15) / 16;
                ldg_sb_raw = (sb_idx < max_sb)
                    ? __ldg(scale_W + static_cast<size_t>(cta_n + row_b) * scale_stride + sb_idx)
                    : 0u;
            } else {
                ldg_sb_raw = ((tid & 1) == 0)
                    ? __ldg(scale_W + static_cast<size_t>(cta_n + row_b) * scale_stride + kt)
                    : 0u;
            }
        } else {
            ldg_sb_raw = 0u;
        }
    };

    auto commit_stage = [&](int stage) {
        half* sA_ptr = smem_A + stage * BM * BK;
        half* sB_ptr = smem_B + stage * BN * BK;
        float* scB_ptr = smem_sB + stage * SCALE_BLOCKS * BN;
        float* scA_ptr = smem_sA + stage * SCALE_BLOCKS * BM;

        int swiz_a = swiz32_b16_offset(row_a, col_a);
        if constexpr (BM == 16) {
            if constexpr (ACT_T == ActType::FP16) {
                *reinterpret_cast<uint2*>(sA_ptr + swiz_a) = ldg_a_fp16_4;
            } else {
                float m = fmaxf(
                    fmaxf(fabsf(ldg_a_f32_4.v[0]), fabsf(ldg_a_f32_4.v[1])),
                    fmaxf(fabsf(ldg_a_f32_4.v[2]), fabsf(ldg_a_f32_4.v[3])));
                m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
                m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
                if constexpr (IS_NVFP4) {
                    int sub16 = (tid >> 2) & 1;
                    int shift = compute_act_fp16_shift(m);
                    float inv_s = exp2_clamped(-shift);
                    *reinterpret_cast<uint2*>(sA_ptr + swiz_a) = pack_f32x4_to_half4(ldg_a_f32_4, inv_s);
                    if ((tid & 3) == 0) {
                        scA_ptr[sub16 * BM + row_a] = (m > 0.0f) ? exp2_clamped(shift) : 0.0f;
                    }
                } else {
                    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 4));
                    int shift = compute_act_fp16_shift(m);
                    float inv_s = exp2_clamped(-shift);
                    *reinterpret_cast<uint2*>(sA_ptr + swiz_a) = pack_f32x4_to_half4(ldg_a_f32_4, inv_s);
                    if ((tid & 7) == 0) {
                        scA_ptr[row_a] = (m > 0.0f) ? exp2_clamped(shift) : 0.0f;
                    }
                }
            }
        } else {
            if constexpr (ACT_T == ActType::FP16) {
                *reinterpret_cast<uint4*>(sA_ptr + swiz_a) = ldg_a_raw_8.u;
            } else {
                ActVec8F32 vf = decode_raw_act8<ACT_T>(ldg_a_raw_8);
                float m0 = fmaxf(fmaxf(fabsf(vf.v[0]), fabsf(vf.v[1])), fmaxf(fabsf(vf.v[2]), fabsf(vf.v[3])));
                float m1 = fmaxf(fmaxf(fabsf(vf.v[4]), fabsf(vf.v[5])), fmaxf(fabsf(vf.v[6]), fabsf(vf.v[7])));
                float m = fmaxf(m0, m1);
                m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
                if constexpr (IS_NVFP4) {
                    int sub16 = (tid >> 1) & 1;
                    int shift = compute_act_fp16_shift(m);
                    float inv_s = exp2_clamped(-shift);
                    *reinterpret_cast<uint4*>(sA_ptr + swiz_a) = pack_f32x8_to_half8(vf, inv_s);
                    if ((tid & 1) == 0) {
                        scA_ptr[sub16 * BM + row_a] = (m > 0.0f) ? exp2_clamped(shift) : 0.0f;
                    }
                } else {
                    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
                    int shift = compute_act_fp16_shift(m);
                    float inv_s = exp2_clamped(-shift);
                    *reinterpret_cast<uint4*>(sA_ptr + swiz_a) = pack_f32x8_to_half8(vf, inv_s);
                    if ((tid & 3) == 0) {
                        scA_ptr[row_a] = (m > 0.0f) ? exp2_clamped(shift) : 0.0f;
                    }
                }
            }
        }

        uint4 b_h0 = unpack_e2m1x8_to_half8(ldg_b_packed.x);
        uint4 b_h1 = unpack_e2m1x8_to_half8(ldg_b_packed.y);
        *reinterpret_cast<uint4*>(sB_ptr + swiz32_b16_offset(row_b, col_b16)) = b_h0;
        *reinterpret_cast<uint4*>(sB_ptr + swiz32_b16_offset(row_b, col_b16 + 8)) = b_h1;

        if constexpr (IS_NVFP4) {
            scB_ptr[(tid & 1) * BN + row_b] = e4m3fn_to_f32(ldg_sb_raw) * g_scale;
        } else {
            if ((tid & 1) == 0) {
                scB_ptr[row_b] = (cta_n + row_b < N) ? e8m0_to_f32(ldg_sb_raw) : 0.0f;
            }
        }
    };

    issue_loads(k_start);
    commit_stage(0);
    __syncthreads();

    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;

    for (int kt = k_start; kt < k_end; ++kt) {
        const int step = kt - k_start;
        const int cur_stage = step & 1;
        if (kt + 1 < k_end) {
            issue_loads(kt + 1);
        }

        const half* sA_cur = smem_A + cur_stage * BM * BK;
        const half* sB_cur = smem_B + cur_stage * BN * BK;
        const float* scB_cur = smem_sB + cur_stage * SCALE_BLOCKS * BN;
        const float* scA_cur = smem_sA + cur_stage * SCALE_BLOCKS * BM;

        if constexpr (IS_NVFP4) {
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                float tmp[M_TILES][2][4];
                #pragma unroll
                for (int k_sub = 0; k_sub < 2; ++k_sub) {
                    int kk = sub * 2 + k_sub;
                    uint32_t a_frag[M_TILES][2];
                    if constexpr (BM == 16) {
                        ldmatrix_x2(a_frag[0], sA_cur + swiz32_b16_offset(lane & 15, kk * 8));
                    } else {
                        uint32_t r[4];
                        ldmatrix_x4(r, sA_cur + swiz32_b16_offset(lane, kk * 8));
                        a_frag[0][0] = r[0]; a_frag[0][1] = r[1];
                        a_frag[1][0] = r[2]; a_frag[1][1] = r[3];
                    }
                    uint32_t b_frag[2];
                    ldmatrix_x2(b_frag, sB_cur + swiz32_b16_offset(warp_n + (lane & 15), kk * 8));
                    #pragma unroll
                    for (int mi = 0; mi < M_TILES; ++mi) {
                        #pragma unroll
                        for (int ni = 0; ni < 2; ++ni) {
                            if (k_sub == 0) {
                                const float zero_c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                                mma_m16n8k8_f32(tmp[mi][ni], a_frag[mi][0], a_frag[mi][1], b_frag[ni], zero_c);
                            } else {
                                mma_m16n8k8_f32(tmp[mi][ni], a_frag[mi][0], a_frag[mi][1], b_frag[ni], tmp[mi][ni]);
                            }
                        }
                    }
                }
                #pragma unroll
                for (int mi = 0; mi < M_TILES; ++mi) {
                    float sa0 = (ACT_T == ActType::FP16) ? 1.0f : scA_cur[sub * BM + mi * 16 + group_id];
                    float sa1 = (ACT_T == ActType::FP16) ? 1.0f : scA_cur[sub * BM + mi * 16 + group_id + 8];
                    #pragma unroll
                    for (int ni = 0; ni < 2; ++ni) {
                        int col0 = warp_n + ni * 8 + tid_in_grp * 2;
                        float sb0 = scB_cur[sub * BN + col0];
                        float sb1 = scB_cur[sub * BN + col0 + 1];
                        acc[mi][ni][0] = fmaf(tmp[mi][ni][0] * sa0, sb0, acc[mi][ni][0]);
                        acc[mi][ni][1] = fmaf(tmp[mi][ni][1] * sa0, sb1, acc[mi][ni][1]);
                        acc[mi][ni][2] = fmaf(tmp[mi][ni][2] * sa1, sb0, acc[mi][ni][2]);
                        acc[mi][ni][3] = fmaf(tmp[mi][ni][3] * sa1, sb1, acc[mi][ni][3]);
                    }
                }
            }
        } else {
            float tmp[M_TILES][2][4];
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                uint32_t a_frag[M_TILES][2];
                if constexpr (BM == 16) {
                    ldmatrix_x2(a_frag[0], sA_cur + swiz32_b16_offset(lane & 15, kk * 8));
                } else {
                    uint32_t r[4];
                    ldmatrix_x4(r, sA_cur + swiz32_b16_offset(lane, kk * 8));
                    a_frag[0][0] = r[0]; a_frag[0][1] = r[1];
                    a_frag[1][0] = r[2]; a_frag[1][1] = r[3];
                }
                uint32_t b_frag[2];
                ldmatrix_x2(b_frag, sB_cur + swiz32_b16_offset(warp_n + (lane & 15), kk * 8));
                #pragma unroll
                for (int mi = 0; mi < M_TILES; ++mi) {
                    #pragma unroll
                    for (int ni = 0; ni < 2; ++ni) {
                        if (kk == 0) {
                            const float zero_c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                            mma_m16n8k8_f32(tmp[mi][ni], a_frag[mi][0], a_frag[mi][1], b_frag[ni], zero_c);
                        } else {
                            mma_m16n8k8_f32(tmp[mi][ni], a_frag[mi][0], a_frag[mi][1], b_frag[ni], tmp[mi][ni]);
                        }
                    }
                }
            }
            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) {
                float sa0 = (ACT_T == ActType::FP16) ? 1.0f : scA_cur[mi * 16 + group_id];
                float sa1 = (ACT_T == ActType::FP16) ? 1.0f : scA_cur[mi * 16 + group_id + 8];
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    int col0 = warp_n + ni * 8 + tid_in_grp * 2;
                    float sb0 = scB_cur[col0];
                    float sb1 = scB_cur[col0 + 1];
                    acc[mi][ni][0] = fmaf(tmp[mi][ni][0] * sa0, sb0, acc[mi][ni][0]);
                    acc[mi][ni][1] = fmaf(tmp[mi][ni][1] * sa0, sb1, acc[mi][ni][1]);
                    acc[mi][ni][2] = fmaf(tmp[mi][ni][2] * sa1, sb0, acc[mi][ni][2]);
                    acc[mi][ni][3] = fmaf(tmp[mi][ni][3] * sa1, sb1, acc[mi][ni][3]);
                }
            }
        }

        if (kt + 1 < k_end) {
            commit_stage(cur_stage ^ 1);
            __syncthreads();
        }
    }

    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        int out_r0 = cta_m + mi * 16 + group_id;
        int out_r1 = out_r0 + 8;
        if constexpr (WRITE_PARTIAL) {
            float* C_part = static_cast<float*>(C) + static_cast<size_t>(split_id) * M * N;
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int out_c0 = cta_n + warp_n + ni * 8 + tid_in_grp * 2;
                store_pair_rt(C_part, OutType::FP32, out_r0, out_c0, M, N, acc[mi][ni][0], acc[mi][ni][1], nullptr, 0);
                store_pair_rt(C_part, OutType::FP32, out_r1, out_c0, M, N, acc[mi][ni][2], acc[mi][ni][3], nullptr, 0);
            }
        } else {
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int out_c0 = cta_n + warp_n + ni * 8 + tid_in_grp * 2;
                store_pair_rt(C, out_t, out_r0, out_c0, M, N, acc[mi][ni][0], acc[mi][ni][1], bias, bias_type, fuse_swiglu);
                store_pair_rt(C, out_t, out_r1, out_c0, M, N, acc[mi][ni][2], acc[mi][ni][3], bias, bias_type, fuse_swiglu);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// PATH A ("hmma") — Spill-Free Tiled Prefill Kernel (WM=32, WN=32, BK=32)
// ---------------------------------------------------------------------------

template <int BM, int BN, int WM, int WN, int THREADS, bool IS_NVFP4, ActType ACT_T>
__global__ __launch_bounds__(THREADS, 1) void sm75_mxfp4_hmma_prefill_kernel(
    const void* __restrict__ A,
    const uint8_t* __restrict__ W_fp4,
    const uint8_t* __restrict__ scale_W,
    const float* __restrict__ global_scale_ptr,
    float global_scale_val,
    void* __restrict__ C,
    OutType out_t,
    const void* __restrict__ bias,
    int bias_type,
    int M, int N, int K, int K_packed, int scale_stride,
    int grid_m, int grid_n,
    bool aligned_a, bool aligned_w, bool fuse_swiglu) {

    constexpr int BK = 32;
    constexpr int WARPS_N = BN / WN;
    constexpr int M_TILES = WM / 16;
    constexpr int N_SUBGROUPS = WN / 16;
    constexpr int A_PASSES = (BM * BK) / (THREADS * 8);
    constexpr int B_PASSES = (BN * BK) / (THREADS * 16);
    constexpr int SCALE_BLOCKS = IS_NVFP4 ? 2 : 1;

    extern __shared__ char smem_raw[];
    half* smem_A = reinterpret_cast<half*>(smem_raw);
    half* smem_B = smem_A + 2 * BM * BK;
    float* smem_sB = reinterpret_cast<float*>(smem_B + 2 * BN * BK);
    float* smem_sA = smem_sB + 2 * SCALE_BLOCKS * BN;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = (warp_id / WARPS_N) * WM;
    const int warp_n = (warp_id % WARPS_N) * WN;

    const int pid = blockIdx.x;
    constexpr int GROUP_M = 8;
    const int num_pid_in_group = GROUP_M * grid_n;
    const int group_id_cta = pid / num_pid_in_group;
    const int first_pid_m = group_id_cta * GROUP_M;
    const int group_size_m = min(grid_m - first_pid_m, GROUP_M);
    const int cta_m = (first_pid_m + (pid % group_size_m)) * BM;
    const int cta_n = ((pid % num_pid_in_group) / group_size_m) * BN;

    const float g_scale = IS_NVFP4
        ? ((global_scale_ptr != nullptr) ? __ldg(global_scale_ptr) : global_scale_val)
        : 1.0f;

    float acc[M_TILES][N_SUBGROUPS * 2][4];
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < N_SUBGROUPS * 2; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }

    const int num_k_tiles = (K + BK - 1) / BK;
    RawAct8<ACT_T> ldg_a_raw[A_PASSES];
    uint2 ldg_b_packed[B_PASSES];
    uint8_t ldg_sb_raw[B_PASSES];

    auto issue_loads = [&](int kt) {
        const int k_base = kt * BK;
        const int col_a = (tid & 3) * 8;
        #pragma unroll
        for (int p = 0; p < A_PASSES; ++p) {
            int row_a = p * (THREADS / 4) + (tid >> 2);
            ldg_a_raw[p] = load_raw_act8<ACT_T>(A, cta_m + row_a, k_base + col_a, M, K, aligned_a);
        }

        const int col_b = (tid & 1) * 16;
        #pragma unroll
        for (int p = 0; p < B_PASSES; ++p) {
            int row_b = p * (THREADS / 2) + (tid >> 1);
            ldg_b_packed[p] = load_w_packed_u64(W_fp4, cta_n + row_b, k_base + col_b, N, K, K_packed, aligned_w);
            if (cta_n + row_b < N) {
                if constexpr (IS_NVFP4) {
                    int sb_idx = kt * 2 + (tid & 1);
                    int max_sb = (K + 15) / 16;
                    ldg_sb_raw[p] = (sb_idx < max_sb)
                        ? __ldg(scale_W + static_cast<size_t>(cta_n + row_b) * scale_stride + sb_idx)
                        : 0u;
                } else {
                    ldg_sb_raw[p] = ((tid & 1) == 0)
                        ? __ldg(scale_W + static_cast<size_t>(cta_n + row_b) * scale_stride + kt)
                        : 0u;
                }
            } else {
                ldg_sb_raw[p] = 0u;
            }
        }
    };

    auto commit_stage = [&](int stage) {
        half* sA_ptr = smem_A + stage * BM * BK;
        half* sB_ptr = smem_B + stage * BN * BK;
        float* scB_ptr = smem_sB + stage * SCALE_BLOCKS * BN;
        float* scA_ptr = smem_sA + stage * SCALE_BLOCKS * BM;

        const int col_a = (tid & 3) * 8;
        #pragma unroll
        for (int p = 0; p < A_PASSES; ++p) {
            int row_a = p * (THREADS / 4) + (tid >> 2);
            if constexpr (ACT_T == ActType::FP16) {
                *reinterpret_cast<uint4*>(sA_ptr + swiz32_b16_offset(row_a, col_a)) = ldg_a_raw[p].u;
            } else {
                ActVec8F32 vf = decode_raw_act8<ACT_T>(ldg_a_raw[p]);
                float m0 = fmaxf(fmaxf(fabsf(vf.v[0]), fabsf(vf.v[1])),
                                 fmaxf(fabsf(vf.v[2]), fabsf(vf.v[3])));
                float m1 = fmaxf(fmaxf(fabsf(vf.v[4]), fabsf(vf.v[5])),
                                 fmaxf(fabsf(vf.v[6]), fabsf(vf.v[7])));
                float m = fmaxf(m0, m1);
                m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
                if constexpr (IS_NVFP4) {
                    int sub16 = (tid >> 1) & 1;
                    int shift = compute_act_fp16_shift(m);
                    float inv_s = exp2_clamped(-shift);
                    *reinterpret_cast<uint4*>(sA_ptr + swiz32_b16_offset(row_a, col_a)) =
                        pack_f32x8_to_half8(vf, inv_s);
                    if ((tid & 1) == 0) {
                        scA_ptr[sub16 * BM + row_a] = (m > 0.0f) ? exp2_clamped(shift) : 0.0f;
                    }
                } else {
                    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
                    int shift = compute_act_fp16_shift(m);
                    float inv_s = exp2_clamped(-shift);
                    *reinterpret_cast<uint4*>(sA_ptr + swiz32_b16_offset(row_a, col_a)) =
                        pack_f32x8_to_half8(vf, inv_s);
                    if ((tid & 3) == 0) {
                        scA_ptr[row_a] = (m > 0.0f) ? exp2_clamped(shift) : 0.0f;
                    }
                }
            }
        }

        const int col_b = (tid & 1) * 16;
        #pragma unroll
        for (int p = 0; p < B_PASSES; ++p) {
            int row_b = p * (THREADS / 2) + (tid >> 1);
            *reinterpret_cast<uint4*>(sB_ptr + swiz32_b16_offset(row_b, col_b)) =
                unpack_e2m1x8_to_half8(ldg_b_packed[p].x);
            *reinterpret_cast<uint4*>(sB_ptr + swiz32_b16_offset(row_b, col_b + 8)) =
                unpack_e2m1x8_to_half8(ldg_b_packed[p].y);
            if constexpr (IS_NVFP4) {
                scB_ptr[(tid & 1) * BN + row_b] = e4m3fn_to_f32(ldg_sb_raw[p]) * g_scale;
            } else {
                if ((tid & 1) == 0) {
                    scB_ptr[row_b] = (cta_n + row_b < N) ? e8m0_to_f32(ldg_sb_raw[p]) : 0.0f;
                }
            }
        }
    };

    issue_loads(0);
    commit_stage(0);
    __syncthreads();

    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;

    for (int kt = 0; kt < num_k_tiles; ++kt) {
        const int cur_stage = kt & 1;
        if (kt + 1 < num_k_tiles) {
            issue_loads(kt + 1);
        }

        const half* sA_cur = smem_A + cur_stage * BM * BK;
        const half* sB_cur = smem_B + cur_stage * BN * BK;
        const float* scB_cur = smem_sB + cur_stage * SCALE_BLOCKS * BN;
        const float* scA_cur = smem_sA + cur_stage * SCALE_BLOCKS * BM;

        uint32_t a_frag[4][M_TILES][2];
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            #pragma unroll
            for (int mg = 0; mg < M_TILES / 2; ++mg) {
                uint32_t r[4];
                ldmatrix_x4(r, sA_cur + swiz32_b16_offset(warp_m + mg * 32 + lane, kk * 8));
                a_frag[kk][mg * 2 + 0][0] = r[0];
                a_frag[kk][mg * 2 + 0][1] = r[1];
                a_frag[kk][mg * 2 + 1][0] = r[2];
                a_frag[kk][mg * 2 + 1][1] = r[3];
            }
        }

        if constexpr (IS_NVFP4) {
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                float sa_vals[M_TILES][2];
                #pragma unroll
                for (int mi = 0; mi < M_TILES; ++mi) {
                    sa_vals[mi][0] = (ACT_T == ActType::FP16) ? 1.0f : scA_cur[sub * BM + warp_m + mi * 16 + group_id];
                    sa_vals[mi][1] = (ACT_T == ActType::FP16) ? 1.0f : scA_cur[sub * BM + warp_m + mi * 16 + group_id + 8];
                }
                #pragma unroll
                for (int nsg = 0; nsg < N_SUBGROUPS; ++nsg) {
                    float tmp[M_TILES][2][4];
                    #pragma unroll
                    for (int k_sub = 0; k_sub < 2; ++k_sub) {
                        int kk = sub * 2 + k_sub;
                        uint32_t b_frag[2];
                        ldmatrix_x2(b_frag, sB_cur + swiz32_b16_offset(warp_n + nsg * 16 + (lane & 15), kk * 8));
                        #pragma unroll
                        for (int mi = 0; mi < M_TILES; ++mi) {
                            #pragma unroll
                            for (int ni = 0; ni < 2; ++ni) {
                                if (k_sub == 0) {
                                    const float zero_c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                                    mma_m16n8k8_f32(tmp[mi][ni], a_frag[kk][mi][0], a_frag[kk][mi][1], b_frag[ni], zero_c);
                                } else {
                                    mma_m16n8k8_f32(tmp[mi][ni], a_frag[kk][mi][0], a_frag[kk][mi][1], b_frag[ni], tmp[mi][ni]);
                                }
                            }
                        }
                    }
                    #pragma unroll
                    for (int ni = 0; ni < 2; ++ni) {
                        int col0 = warp_n + nsg * 16 + ni * 8 + tid_in_grp * 2;
                        float sb0 = scB_cur[sub * BN + col0];
                        float sb1 = scB_cur[sub * BN + col0 + 1];
                        #pragma unroll
                        for (int mi = 0; mi < M_TILES; ++mi) {
                            acc[mi][nsg * 2 + ni][0] = fmaf(tmp[mi][ni][0] * sa_vals[mi][0], sb0, acc[mi][nsg * 2 + ni][0]);
                            acc[mi][nsg * 2 + ni][1] = fmaf(tmp[mi][ni][1] * sa_vals[mi][0], sb1, acc[mi][nsg * 2 + ni][1]);
                            acc[mi][nsg * 2 + ni][2] = fmaf(tmp[mi][ni][2] * sa_vals[mi][1], sb0, acc[mi][nsg * 2 + ni][2]);
                            acc[mi][nsg * 2 + ni][3] = fmaf(tmp[mi][ni][3] * sa_vals[mi][1], sb1, acc[mi][nsg * 2 + ni][3]);
                        }
                    }
                }
            }
        } else {
            float sa_vals[M_TILES][2];
            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) {
                sa_vals[mi][0] = (ACT_T == ActType::FP16) ? 1.0f : scA_cur[warp_m + mi * 16 + group_id];
                sa_vals[mi][1] = (ACT_T == ActType::FP16) ? 1.0f : scA_cur[warp_m + mi * 16 + group_id + 8];
            }
            #pragma unroll
            for (int nsg = 0; nsg < N_SUBGROUPS; ++nsg) {
                float tmp[M_TILES][2][4];
                #pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    uint32_t b_frag[2];
                    ldmatrix_x2(b_frag, sB_cur + swiz32_b16_offset(warp_n + nsg * 16 + (lane & 15), kk * 8));
                    #pragma unroll
                    for (int mi = 0; mi < M_TILES; ++mi) {
                        #pragma unroll
                        for (int ni = 0; ni < 2; ++ni) {
                            if (kk == 0) {
                                const float zero_c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                                mma_m16n8k8_f32(tmp[mi][ni], a_frag[kk][mi][0], a_frag[kk][mi][1], b_frag[ni], zero_c);
                            } else {
                                mma_m16n8k8_f32(tmp[mi][ni], a_frag[kk][mi][0], a_frag[kk][mi][1], b_frag[ni], tmp[mi][ni]);
                            }
                        }
                    }
                }
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    int col0 = warp_n + nsg * 16 + ni * 8 + tid_in_grp * 2;
                    float sb0 = scB_cur[col0];
                    float sb1 = scB_cur[col0 + 1];
                    #pragma unroll
                    for (int mi = 0; mi < M_TILES; ++mi) {
                        acc[mi][nsg * 2 + ni][0] = fmaf(tmp[mi][ni][0] * sa_vals[mi][0], sb0, acc[mi][nsg * 2 + ni][0]);
                        acc[mi][nsg * 2 + ni][1] = fmaf(tmp[mi][ni][1] * sa_vals[mi][0], sb1, acc[mi][nsg * 2 + ni][1]);
                        acc[mi][nsg * 2 + ni][2] = fmaf(tmp[mi][ni][2] * sa_vals[mi][1], sb0, acc[mi][nsg * 2 + ni][2]);
                        acc[mi][nsg * 2 + ni][3] = fmaf(tmp[mi][ni][3] * sa_vals[mi][1], sb1, acc[mi][nsg * 2 + ni][3]);
                    }
                }
            }
        }

        if (kt + 1 < num_k_tiles) {
            commit_stage(cur_stage ^ 1);
            __syncthreads();
        }
    }

    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        int out_r0 = cta_m + warp_m + mi * 16 + group_id;
        int out_r1 = out_r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < N_SUBGROUPS * 2; ++ni) {
            int out_c0 = cta_n + warp_n + ni * 8 + tid_in_grp * 2;
            store_pair_rt(
                C, out_t, out_r0, out_c0, M, N,
                acc[mi][ni][0], acc[mi][ni][1], bias, bias_type, fuse_swiglu);
            store_pair_rt(
                C, out_t, out_r1, out_c0, M, N,
                acc[mi][ni][2], acc[mi][ni][3], bias, bias_type, fuse_swiglu);
        }
    }
}

// ---------------------------------------------------------------------------
// PATH B ("imma") — Decode Kernel (BM=16 or 32, BN=64, BK=32, 128 threads, Split-K)
// ---------------------------------------------------------------------------

template <int BM, bool IS_NVFP4, ActType ACT_T, bool WRITE_PARTIAL>
__global__ __launch_bounds__(128) void sm75_mxfp4_imma_decode_kernel(
    const void* __restrict__ A,
    const uint8_t* __restrict__ W_fp4,
    const uint8_t* __restrict__ scale_W,
    const float* __restrict__ global_scale_ptr,
    float global_scale_val,
    void* __restrict__ C,
    OutType out_t,
    const void* __restrict__ bias,
    int bias_type,
    int M, int N, int K, int K_packed, int scale_stride,
    int tiles_per_split,
    bool aligned_a, bool aligned_w, bool fuse_swiglu) {

    static_assert(BM == 16 || BM == 32);
    constexpr int BN = 64;
    constexpr int BK = 32;
    constexpr int M_TILES = BM / 16;
    constexpr int SCALE_BLOCKS = IS_NVFP4 ? 2 : 1;

    extern __shared__ char smem_raw[];
    uint16_t* smem_A_b16 = reinterpret_cast<uint16_t*>(smem_raw);
    uint16_t* smem_B_b16 = smem_A_b16 + 2 * BM * (BK / 2);
    float* smem_sB = reinterpret_cast<float*>(smem_B_b16 + 2 * BN * (BK / 2));
    float* smem_sA = smem_sB + 2 * SCALE_BLOCKS * BN;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_n = warp_id * 16;

    const int cta_n = blockIdx.x * BN;
    const int cta_m = blockIdx.y * BM;
    const int split_id = blockIdx.z;

    const int num_k_tiles = (K + BK - 1) / BK;
    const int k_start = split_id * tiles_per_split;
    const int k_end = min(num_k_tiles, k_start + tiles_per_split);
    if (k_start >= k_end) {
        if constexpr (WRITE_PARTIAL) {
            const int group_id = lane >> 2;
            const int tid_in_grp = lane & 3;
            float* C_part = static_cast<float*>(C) + static_cast<size_t>(split_id) * M * N;
            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) {
                int out_r0 = cta_m + mi * 16 + group_id;
                int out_r1 = out_r0 + 8;
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    int out_c0 = cta_n + warp_n + ni * 8 + tid_in_grp * 2;
                    store_pair_rt(C_part, OutType::FP32, out_r0, out_c0, M, N, 0.0f, 0.0f, nullptr, 0);
                    store_pair_rt(C_part, OutType::FP32, out_r1, out_c0, M, N, 0.0f, 0.0f, nullptr, 0);
                }
            }
        }
        return;
    }

    const float g_scale_half = IS_NVFP4
        ? (((global_scale_ptr != nullptr) ? __ldg(global_scale_ptr) : global_scale_val) * 0.5f)
        : 0.5f;

    float acc[M_TILES][2][4];
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }

    constexpr int A_THREADS_PER_ROW = (BM == 16) ? 8 : 4;
    const int row_a = tid / A_THREADS_PER_ROW;
    const int col_a = (tid % A_THREADS_PER_ROW) * (32 / A_THREADS_PER_ROW);
    const int row_b = tid >> 1;
    const int col_b16 = (tid & 1) * 16;

    ActVec4F32 ldg_a_f32_4;
    RawAct8<ACT_T> ldg_a_raw_8;
    uint2 ldg_b_packed;
    uint8_t ldg_sb_raw;

    auto issue_loads = [&](int kt) {
        const int k_base = kt * BK;
        if constexpr (BM == 16) {
            ldg_a_f32_4 = load_act_vec4_f32<ACT_T>(A, cta_m + row_a, k_base + col_a, M, K, aligned_a);
        } else {
            ldg_a_raw_8 = load_raw_act8<ACT_T>(A, cta_m + row_a, k_base + col_a, M, K, aligned_a);
        }
        ldg_b_packed = load_w_packed_u64(W_fp4, cta_n + row_b, k_base + col_b16, N, K, K_packed, aligned_w);
        if (cta_n + row_b < N) {
            if constexpr (IS_NVFP4) {
                int sb_idx = kt * 2 + (tid & 1);
                int max_sb = (K + 15) / 16;
                ldg_sb_raw = (sb_idx < max_sb)
                    ? __ldg(scale_W + static_cast<size_t>(cta_n + row_b) * scale_stride + sb_idx)
                    : 0u;
            } else {
                ldg_sb_raw = ((tid & 1) == 0)
                    ? __ldg(scale_W + static_cast<size_t>(cta_n + row_b) * scale_stride + kt)
                    : 0u;
            }
        } else {
            ldg_sb_raw = 0u;
        }
    };

    auto commit_stage = [&](int stage) {
        uint16_t* sA_ptr = smem_A_b16 + stage * BM * (BK / 2);
        uint16_t* sB_ptr = smem_B_b16 + stage * BN * (BK / 2);
        float* scB_ptr = smem_sB + stage * SCALE_BLOCKS * BN;
        float* scA_ptr = smem_sA + stage * SCALE_BLOCKS * BM;

        int col_b16_a = col_a >> 1;
        int swiz_a = swiz16_b16_offset(row_a, col_b16_a);
        if constexpr (BM == 16) {
            float amax = fmaxf(
                fmaxf(fabsf(ldg_a_f32_4.v[0]), fabsf(ldg_a_f32_4.v[1])),
                fmaxf(fabsf(ldg_a_f32_4.v[2]), fabsf(ldg_a_f32_4.v[3])));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            if constexpr (!IS_NVFP4) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
            }
            *reinterpret_cast<uint32_t*>(sA_ptr + swiz_a) = pack_f32x4_to_s8x4(ldg_a_f32_4, amax);
            if constexpr (IS_NVFP4) {
                int sub16 = (tid >> 2) & 1;
                if ((tid & 3) == 0) scA_ptr[sub16 * BM + row_a] = amax * (1.0f / 127.0f);
            } else {
                if ((tid & 7) == 0) scA_ptr[row_a] = amax * (1.0f / 127.0f);
            }
        } else {
            ActVec8F32 vf = decode_raw_act8<ACT_T>(ldg_a_raw_8);
            float m0 = fmaxf(fmaxf(fabsf(vf.v[0]), fabsf(vf.v[1])), fmaxf(fabsf(vf.v[2]), fabsf(vf.v[3])));
            float m1 = fmaxf(fmaxf(fabsf(vf.v[4]), fabsf(vf.v[5])), fmaxf(fabsf(vf.v[6]), fabsf(vf.v[7])));
            float amax = fmaxf(m0, m1);
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            if constexpr (!IS_NVFP4) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            }
            *reinterpret_cast<uint2*>(sA_ptr + swiz_a) = pack_f32x8_to_s8x8(vf, amax);
            if constexpr (IS_NVFP4) {
                int sub16 = (tid >> 1) & 1;
                if ((tid & 1) == 0) scA_ptr[sub16 * BM + row_a] = amax * (1.0f / 127.0f);
            } else {
                if ((tid & 3) == 0) scA_ptr[row_a] = amax * (1.0f / 127.0f);
            }
        }

        uint4 b_s8 = unpack_e2m1x16_to_s8x16(ldg_b_packed);
        *reinterpret_cast<uint4*>(sB_ptr + swiz16_b16_offset(row_b, col_b16 >> 1)) = b_s8;

        if constexpr (IS_NVFP4) {
            scB_ptr[(tid & 1) * BN + row_b] = e4m3fn_to_f32(ldg_sb_raw) * g_scale_half;
        } else {
            if ((tid & 1) == 0) {
                scB_ptr[row_b] = (cta_n + row_b < N) ? (e8m0_to_f32(ldg_sb_raw) * 0.5f) : 0.0f;
            }
        }
    };

    issue_loads(k_start);
    commit_stage(0);
    __syncthreads();

    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;

    for (int kt = k_start; kt < k_end; ++kt) {
        const int step = kt - k_start;
        const int cur_stage = step & 1;
        if (kt + 1 < k_end) {
            issue_loads(kt + 1);
        }

        const uint16_t* sA_cur = smem_A_b16 + cur_stage * BM * (BK / 2);
        const uint16_t* sB_cur = smem_B_b16 + cur_stage * BN * (BK / 2);
        const float* scB_cur = smem_sB + cur_stage * SCALE_BLOCKS * BN;
        const float* scA_cur = smem_sA + cur_stage * SCALE_BLOCKS * BM;

        if constexpr (IS_NVFP4) {
            #pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                uint32_t a_frag[M_TILES][2];
                if constexpr (BM == 16) {
                    ldmatrix_x2(a_frag[0], sA_cur + swiz16_b16_offset(lane & 15, kk * 8));
                } else {
                    uint32_t r[4];
                    ldmatrix_x4(r, sA_cur + swiz16_b16_offset(lane, kk * 8));
                    a_frag[0][0] = r[0]; a_frag[0][1] = r[1];
                    a_frag[1][0] = r[2]; a_frag[1][1] = r[3];
                }
                uint32_t b_frag[2];
                ldmatrix_x2(b_frag, sB_cur + swiz16_b16_offset(warp_n + (lane & 15), kk * 8));

                #pragma unroll
                for (int mi = 0; mi < M_TILES; ++mi) {
                    float sa0 = scA_cur[kk * BM + mi * 16 + group_id];
                    float sa1 = scA_cur[kk * BM + mi * 16 + group_id + 8];
                    #pragma unroll
                    for (int ni = 0; ni < 2; ++ni) {
                        const int32_t zero_i[2] = {0, 0};
                        int32_t d_lo[2], d_hi[2];
                        mma_m8n8k16_s32(d_lo, a_frag[mi][0], b_frag[ni], zero_i);
                        mma_m8n8k16_s32(d_hi, a_frag[mi][1], b_frag[ni], zero_i);
                        int col0 = warp_n + ni * 8 + tid_in_grp * 2;
                        float sb0 = scB_cur[kk * BN + col0];
                        float sb1 = scB_cur[kk * BN + col0 + 1];
                        acc[mi][ni][0] = fmaf(__int2float_rn(d_lo[0]) * sa0, sb0, acc[mi][ni][0]);
                        acc[mi][ni][1] = fmaf(__int2float_rn(d_lo[1]) * sa0, sb1, acc[mi][ni][1]);
                        acc[mi][ni][2] = fmaf(__int2float_rn(d_hi[0]) * sa1, sb0, acc[mi][ni][2]);
                        acc[mi][ni][3] = fmaf(__int2float_rn(d_hi[1]) * sa1, sb1, acc[mi][ni][3]);
                    }
                }
            }
        } else {
            int32_t tmp_lo[M_TILES][2][2];
            int32_t tmp_hi[M_TILES][2][2];
            #pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                uint32_t a_frag[M_TILES][2];
                if constexpr (BM == 16) {
                    ldmatrix_x2(a_frag[0], sA_cur + swiz16_b16_offset(lane & 15, kk * 8));
                } else {
                    uint32_t r[4];
                    ldmatrix_x4(r, sA_cur + swiz16_b16_offset(lane, kk * 8));
                    a_frag[0][0] = r[0]; a_frag[0][1] = r[1];
                    a_frag[1][0] = r[2]; a_frag[1][1] = r[3];
                }
                uint32_t b_frag[2];
                ldmatrix_x2(b_frag, sB_cur + swiz16_b16_offset(warp_n + (lane & 15), kk * 8));
                #pragma unroll
                for (int mi = 0; mi < M_TILES; ++mi) {
                    #pragma unroll
                    for (int ni = 0; ni < 2; ++ni) {
                        if (kk == 0) {
                            const int32_t zero_i[2] = {0, 0};
                            mma_m8n8k16_s32(tmp_lo[mi][ni], a_frag[mi][0], b_frag[ni], zero_i);
                            mma_m8n8k16_s32(tmp_hi[mi][ni], a_frag[mi][1], b_frag[ni], zero_i);
                        } else {
                            mma_m8n8k16_s32(tmp_lo[mi][ni], a_frag[mi][0], b_frag[ni], tmp_lo[mi][ni]);
                            mma_m8n8k16_s32(tmp_hi[mi][ni], a_frag[mi][1], b_frag[ni], tmp_hi[mi][ni]);
                        }
                    }
                }
            }
            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) {
                float sa0 = scA_cur[mi * 16 + group_id];
                float sa1 = scA_cur[mi * 16 + group_id + 8];
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    int col0 = warp_n + ni * 8 + tid_in_grp * 2;
                    float sb0 = scB_cur[col0];
                    float sb1 = scB_cur[col0 + 1];
                    acc[mi][ni][0] = fmaf(__int2float_rn(tmp_lo[mi][ni][0]) * sa0, sb0, acc[mi][ni][0]);
                    acc[mi][ni][1] = fmaf(__int2float_rn(tmp_lo[mi][ni][1]) * sa0, sb1, acc[mi][ni][1]);
                    acc[mi][ni][2] = fmaf(__int2float_rn(tmp_hi[mi][ni][0]) * sa1, sb0, acc[mi][ni][2]);
                    acc[mi][ni][3] = fmaf(__int2float_rn(tmp_hi[mi][ni][1]) * sa1, sb1, acc[mi][ni][3]);
                }
            }
        }

        if (kt + 1 < k_end) {
            commit_stage(cur_stage ^ 1);
            __syncthreads();
        }
    }

    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        int out_r0 = cta_m + mi * 16 + group_id;
        int out_r1 = out_r0 + 8;
        if constexpr (WRITE_PARTIAL) {
            float* C_part = static_cast<float*>(C) + static_cast<size_t>(split_id) * M * N;
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int out_c0 = cta_n + warp_n + ni * 8 + tid_in_grp * 2;
                store_pair_rt(C_part, OutType::FP32, out_r0, out_c0, M, N, acc[mi][ni][0], acc[mi][ni][1], nullptr, 0);
                store_pair_rt(C_part, OutType::FP32, out_r1, out_c0, M, N, acc[mi][ni][2], acc[mi][ni][3], nullptr, 0);
            }
        } else {
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int out_c0 = cta_n + warp_n + ni * 8 + tid_in_grp * 2;
                store_pair_rt(C, out_t, out_r0, out_c0, M, N, acc[mi][ni][0], acc[mi][ni][1], bias, bias_type, fuse_swiglu);
                store_pair_rt(C, out_t, out_r1, out_c0, M, N, acc[mi][ni][2], acc[mi][ni][3], bias, bias_type, fuse_swiglu);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// PATH B ("imma") — Vectorized O(M*K) Dynamic Activation INT8 Pre-Quantizer
// Eliminates redundant grid_n re-quantization across N-tiles on Prefill!
// ---------------------------------------------------------------------------

template <bool IS_NVFP4, ActType ACT_T>
__global__ __launch_bounds__(256) void quantize_act_s8_padded_kernel(
    const void* __restrict__ A,
    uint8_t* __restrict__ A_s8,
    float* __restrict__ scale_A,
    int M, int K, int M_pad, int K_pad, bool aligned_a) {

    constexpr int THREADS_PER_BLK = IS_NVFP4 ? 2 : 4;  // 16 or 32 elems per block
    constexpr int BLKS_PER_CTA = 256 / THREADS_PER_BLK;
    const int num_a_blks = K_pad / (IS_NVFP4 ? 16 : 32);
    const int64_t linear_blk = static_cast<int64_t>(blockIdx.x) * BLKS_PER_CTA + (threadIdx.x / THREADS_PER_BLK);
    const int64_t total_blks = static_cast<int64_t>(M_pad) * num_a_blks;
    if (linear_blk >= total_blks) {
        return;
    }

    const int row = static_cast<int>(linear_blk / num_a_blks);
    const int blk = static_cast<int>(linear_blk % num_a_blks);
    const int lane_in_blk = threadIdx.x % THREADS_PER_BLK;
    const int col = blk * (IS_NVFP4 ? 16 : 32) + lane_in_blk * 8;

    if (row >= M) {
        *reinterpret_cast<uint2*>(A_s8 + static_cast<size_t>(row) * K_pad + col) = make_uint2(0u, 0u);
        if (lane_in_blk == 0) {
            scale_A[static_cast<size_t>(blk) * M_pad + row] = 0.0f;
        }
        return;
    }

    ActVec8F32 vf = load_act_vec8_f32<ACT_T>(A, row, col, M, K, aligned_a);
    float m0 = fmaxf(fmaxf(fabsf(vf.v[0]), fabsf(vf.v[1])), fmaxf(fabsf(vf.v[2]), fabsf(vf.v[3])));
    float m1 = fmaxf(fmaxf(fabsf(vf.v[4]), fabsf(vf.v[5])), fmaxf(fabsf(vf.v[6]), fabsf(vf.v[7])));
    float amax = fmaxf(m0, m1);
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    if constexpr (!IS_NVFP4) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    }

    *reinterpret_cast<uint2*>(A_s8 + static_cast<size_t>(row) * K_pad + col) = pack_f32x8_to_s8x8(vf, amax);
    if (lane_in_blk == 0) {
        scale_A[static_cast<size_t>(blk) * M_pad + row] = amax * (1.0f / 127.0f);
    }
}

// ---------------------------------------------------------------------------
// PATH B ("imma") — High-Throughput 2x-Rate Prefill Kernel (WM=32, WN=32, BK=64)
// Streams pre-quantized INT8 activations + register-unpacked E2M1*2 INT8 weights
// ---------------------------------------------------------------------------

template <int BM, int BN, int WM, int WN, int THREADS, bool IS_NVFP4>
__global__ __launch_bounds__(THREADS, 1) void sm75_mxfp4_imma_prefill_kernel(
    const uint8_t* __restrict__ A_s8,
    const float* __restrict__ scale_A,
    const uint8_t* __restrict__ W_fp4,
    const uint8_t* __restrict__ scale_W,
    const float* __restrict__ global_scale_ptr,
    float global_scale_val,
    void* __restrict__ C,
    OutType out_t,
    const void* __restrict__ bias,
    int bias_type,
    int M, int N, int K, int M_pad, int K_pad, int K_packed, int scale_stride,
    int grid_m, int grid_n,
    bool aligned_w, bool fuse_swiglu) {

    constexpr int BK = 64;   // 64 int8 elements = 32 b16s per row
    constexpr int WARPS_N = BN / WN;
    constexpr int M_TILES = WM / 16;
    constexpr int N_SUBGROUPS = WN / 16;
    constexpr int A_PASSES = (BM * BK) / (THREADS * 16);  // 16 int8s (1 LDG.E.128) per pass!
    constexpr int B_PASSES = (BN * BK) / (THREADS * 32);  // 32 FP4 weights (1 LDG.E.128) per pass!
    constexpr int SCALE_BLOCKS = IS_NVFP4 ? 4 : 2;

    extern __shared__ char smem_raw[];
    uint16_t* smem_A_b16 = reinterpret_cast<uint16_t*>(smem_raw);
    uint16_t* smem_B_b16 = smem_A_b16 + 2 * BM * (BK / 2);
    float* smem_sB = reinterpret_cast<float*>(smem_B_b16 + 2 * BN * (BK / 2));

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = (warp_id / WARPS_N) * WM;
    const int warp_n = (warp_id % WARPS_N) * WN;

    const int pid = blockIdx.x;
    constexpr int GROUP_M = 8;
    const int num_pid_in_group = GROUP_M * grid_n;
    const int group_id_cta = pid / num_pid_in_group;
    const int first_pid_m = group_id_cta * GROUP_M;
    const int group_size_m = min(grid_m - first_pid_m, GROUP_M);
    const int cta_m = (first_pid_m + (pid % group_size_m)) * BM;
    const int cta_n = ((pid % num_pid_in_group) / group_size_m) * BN;

    const float g_scale_half = IS_NVFP4
        ? (((global_scale_ptr != nullptr) ? __ldg(global_scale_ptr) : global_scale_val) * 0.5f)
        : 0.5f;

    float acc[M_TILES][N_SUBGROUPS * 2][4];
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < N_SUBGROUPS * 2; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }

    const int num_k_tiles = K_pad / BK;
    uint4 ldg_a_s8[A_PASSES];
    uint4 ldg_b_packed[B_PASSES];
    uint16_t ldg_sb_raw[B_PASSES];

    auto issue_loads = [&](int kt) {
        const int k_base = kt * BK;
        const int col_a_byte = (tid & 3) * 16;
        #pragma unroll
        for (int p = 0; p < A_PASSES; ++p) {
            int row_a = p * (THREADS / 4) + (tid >> 2);
            ldg_a_s8[p] = __ldg(reinterpret_cast<const uint4*>(
                A_s8 + static_cast<size_t>(cta_m + row_a) * K_pad + k_base + col_a_byte));
        }

        const int sub32_b = tid & 1;
        const int col_b = sub32_b * 32;
        #pragma unroll
        for (int p = 0; p < B_PASSES; ++p) {
            int row_b = p * (THREADS / 2) + (tid >> 1);
            ldg_b_packed[p] = load_w_packed_u128(W_fp4, cta_n + row_b, k_base + col_b, N, K, K_packed, aligned_w);
            if (cta_n + row_b < N) {
                if constexpr (IS_NVFP4) {
                    int sb_idx0 = kt * 4 + sub32_b * 2;
                    int max_sb = (K + 15) / 16;
                    const uint8_t* sp = scale_W + static_cast<size_t>(cta_n + row_b) * scale_stride;
                    uint8_t s0 = (sb_idx0 < max_sb) ? __ldg(sp + sb_idx0) : 0u;
                    uint8_t s1 = (sb_idx0 + 1 < max_sb) ? __ldg(sp + sb_idx0 + 1) : 0u;
                    ldg_sb_raw[p] = static_cast<uint16_t>(s0) | (static_cast<uint16_t>(s1) << 8);
                } else {
                    int sb_idx = kt * 2 + sub32_b;
                    int max_sb = (K + 31) / 32;
                    ldg_sb_raw[p] = (sb_idx < max_sb)
                        ? static_cast<uint16_t>(__ldg(scale_W + static_cast<size_t>(cta_n + row_b) * scale_stride + sb_idx))
                        : 0u;
                }
            } else {
                ldg_sb_raw[p] = 0u;
            }
        }
    };

    auto commit_stage = [&](int stage) {
        uint16_t* sA_ptr = smem_A_b16 + stage * BM * (BK / 2);
        uint16_t* sB_ptr = smem_B_b16 + stage * BN * (BK / 2);
        float* scB_ptr = smem_sB + stage * SCALE_BLOCKS * BN;

        const int col_a_b16 = (tid & 3) * 8;  // 16 int8s = 8 b16s
        #pragma unroll
        for (int p = 0; p < A_PASSES; ++p) {
            int row_a = p * (THREADS / 4) + (tid >> 2);
            *reinterpret_cast<uint4*>(sA_ptr + swiz32_b16_offset(row_a, col_a_b16)) = ldg_a_s8[p];
        }

        const int sub32_b = tid & 1;
        const int col_b_b16 = sub32_b * 16;
        #pragma unroll
        for (int p = 0; p < B_PASSES; ++p) {
            int row_b = p * (THREADS / 2) + (tid >> 1);
            uint2 p_lo = make_uint2(ldg_b_packed[p].x, ldg_b_packed[p].y);
            uint2 p_hi = make_uint2(ldg_b_packed[p].z, ldg_b_packed[p].w);
            *reinterpret_cast<uint4*>(sB_ptr + swiz32_b16_offset(row_b, col_b_b16)) =
                unpack_e2m1x16_to_s8x16(p_lo);
            *reinterpret_cast<uint4*>(sB_ptr + swiz32_b16_offset(row_b, col_b_b16 + 8)) =
                unpack_e2m1x16_to_s8x16(p_hi);

            if constexpr (IS_NVFP4) {
                scB_ptr[(sub32_b * 2 + 0) * BN + row_b] =
                    e4m3fn_to_f32(static_cast<uint8_t>(ldg_sb_raw[p] & 0xFFu)) * g_scale_half;
                scB_ptr[(sub32_b * 2 + 1) * BN + row_b] =
                    e4m3fn_to_f32(static_cast<uint8_t>(ldg_sb_raw[p] >> 8)) * g_scale_half;
            } else {
                scB_ptr[sub32_b * BN + row_b] =
                    (cta_n + row_b < N) ? (e8m0_to_f32(static_cast<uint8_t>(ldg_sb_raw[p])) * 0.5f) : 0.0f;
            }
        }
    };

    issue_loads(0);
    commit_stage(0);
    __syncthreads();

    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;

    for (int kt = 0; kt < num_k_tiles; ++kt) {
        const int cur_stage = kt & 1;
        if (kt + 1 < num_k_tiles) {
            issue_loads(kt + 1);
        }

        const uint16_t* sA_cur = smem_A_b16 + cur_stage * BM * (BK / 2);
        const uint16_t* sB_cur = smem_B_b16 + cur_stage * BN * (BK / 2);
        const float* scB_cur = smem_sB + cur_stage * SCALE_BLOCKS * BN;

        if constexpr (IS_NVFP4) {
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                uint32_t a_frag[M_TILES][2];
                #pragma unroll
                for (int mg = 0; mg < M_TILES / 2; ++mg) {
                    uint32_t r[4];
                    ldmatrix_x4(r, sA_cur + swiz32_b16_offset(warp_m + mg * 32 + lane, kk * 8));
                    a_frag[mg * 2 + 0][0] = r[0];
                    a_frag[mg * 2 + 0][1] = r[1];
                    a_frag[mg * 2 + 1][0] = r[2];
                    a_frag[mg * 2 + 1][1] = r[3];
                }
                const float* scA_blk = scale_A + static_cast<size_t>(kt * 4 + kk) * M_pad + cta_m;
                float sa_vals[M_TILES][2];
                #pragma unroll
                for (int mi = 0; mi < M_TILES; ++mi) {
                    sa_vals[mi][0] = __ldg(scA_blk + warp_m + mi * 16 + group_id);
                    sa_vals[mi][1] = __ldg(scA_blk + warp_m + mi * 16 + group_id + 8);
                }
                #pragma unroll
                for (int nsg = 0; nsg < N_SUBGROUPS; ++nsg) {
                    uint32_t b_frag[2];
                    ldmatrix_x2(b_frag, sB_cur + swiz32_b16_offset(warp_n + nsg * 16 + (lane & 15), kk * 8));
                    #pragma unroll
                    for (int ni = 0; ni < 2; ++ni) {
                        int col0 = warp_n + nsg * 16 + ni * 8 + tid_in_grp * 2;
                        float sb0 = scB_cur[kk * BN + col0];
                        float sb1 = scB_cur[kk * BN + col0 + 1];
                        #pragma unroll
                        for (int mi = 0; mi < M_TILES; ++mi) {
                            const int32_t zero_i[2] = {0, 0};
                            int32_t d_lo[2], d_hi[2];
                            mma_m8n8k16_s32(d_lo, a_frag[mi][0], b_frag[ni], zero_i);
                            mma_m8n8k16_s32(d_hi, a_frag[mi][1], b_frag[ni], zero_i);
                            acc[mi][nsg * 2 + ni][0] = fmaf(__int2float_rn(d_lo[0]) * sa_vals[mi][0], sb0, acc[mi][nsg * 2 + ni][0]);
                            acc[mi][nsg * 2 + ni][1] = fmaf(__int2float_rn(d_lo[1]) * sa_vals[mi][0], sb1, acc[mi][nsg * 2 + ni][1]);
                            acc[mi][nsg * 2 + ni][2] = fmaf(__int2float_rn(d_hi[0]) * sa_vals[mi][1], sb0, acc[mi][nsg * 2 + ni][2]);
                            acc[mi][nsg * 2 + ni][3] = fmaf(__int2float_rn(d_hi[1]) * sa_vals[mi][1], sb1, acc[mi][nsg * 2 + ni][3]);
                        }
                    }
                }
            }
        } else {
            #pragma unroll
            for (int sub32 = 0; sub32 < 2; ++sub32) {
                uint32_t a_frag[2][M_TILES][2];
                #pragma unroll
                for (int k_sub = 0; k_sub < 2; ++k_sub) {
                    int kk = sub32 * 2 + k_sub;
                    #pragma unroll
                    for (int mg = 0; mg < M_TILES / 2; ++mg) {
                        uint32_t r[4];
                        ldmatrix_x4(r, sA_cur + swiz32_b16_offset(warp_m + mg * 32 + lane, kk * 8));
                        a_frag[k_sub][mg * 2 + 0][0] = r[0];
                        a_frag[k_sub][mg * 2 + 0][1] = r[1];
                        a_frag[k_sub][mg * 2 + 1][0] = r[2];
                        a_frag[k_sub][mg * 2 + 1][1] = r[3];
                    }
                }
                const float* scA_blk = scale_A + static_cast<size_t>(kt * 2 + sub32) * M_pad + cta_m;
                float sa_vals[M_TILES][2];
                #pragma unroll
                for (int mi = 0; mi < M_TILES; ++mi) {
                    sa_vals[mi][0] = __ldg(scA_blk + warp_m + mi * 16 + group_id);
                    sa_vals[mi][1] = __ldg(scA_blk + warp_m + mi * 16 + group_id + 8);
                }
                #pragma unroll
                for (int nsg = 0; nsg < N_SUBGROUPS; ++nsg) {
                    int32_t tmp_lo[M_TILES][2][2];
                    int32_t tmp_hi[M_TILES][2][2];
                    #pragma unroll
                    for (int k_sub = 0; k_sub < 2; ++k_sub) {
                        int kk = sub32 * 2 + k_sub;
                        uint32_t b_frag[2];
                        ldmatrix_x2(b_frag, sB_cur + swiz32_b16_offset(warp_n + nsg * 16 + (lane & 15), kk * 8));
                        #pragma unroll
                        for (int mi = 0; mi < M_TILES; ++mi) {
                            #pragma unroll
                            for (int ni = 0; ni < 2; ++ni) {
                                if (k_sub == 0) {
                                    const int32_t zero_i[2] = {0, 0};
                                    mma_m8n8k16_s32(tmp_lo[mi][ni], a_frag[0][mi][0], b_frag[ni], zero_i);
                                    mma_m8n8k16_s32(tmp_hi[mi][ni], a_frag[0][mi][1], b_frag[ni], zero_i);
                                } else {
                                    mma_m8n8k16_s32(tmp_lo[mi][ni], a_frag[1][mi][0], b_frag[ni], tmp_lo[mi][ni]);
                                    mma_m8n8k16_s32(tmp_hi[mi][ni], a_frag[1][mi][1], b_frag[ni], tmp_hi[mi][ni]);
                                }
                            }
                        }
                    }
                    #pragma unroll
                    for (int ni = 0; ni < 2; ++ni) {
                        int col0 = warp_n + nsg * 16 + ni * 8 + tid_in_grp * 2;
                        float sb0 = scB_cur[sub32 * BN + col0];
                        float sb1 = scB_cur[sub32 * BN + col0 + 1];
                        #pragma unroll
                        for (int mi = 0; mi < M_TILES; ++mi) {
                            acc[mi][nsg * 2 + ni][0] = fmaf(__int2float_rn(tmp_lo[mi][ni][0]) * sa_vals[mi][0], sb0, acc[mi][nsg * 2 + ni][0]);
                            acc[mi][nsg * 2 + ni][1] = fmaf(__int2float_rn(tmp_lo[mi][ni][1]) * sa_vals[mi][0], sb1, acc[mi][nsg * 2 + ni][1]);
                            acc[mi][nsg * 2 + ni][2] = fmaf(__int2float_rn(tmp_hi[mi][ni][0]) * sa_vals[mi][1], sb0, acc[mi][nsg * 2 + ni][2]);
                            acc[mi][nsg * 2 + ni][3] = fmaf(__int2float_rn(tmp_hi[mi][ni][1]) * sa_vals[mi][1], sb1, acc[mi][nsg * 2 + ni][3]);
                        }
                    }
                }
            }
        }

        if (kt + 1 < num_k_tiles) {
            commit_stage(cur_stage ^ 1);
            __syncthreads();
        }
    }

    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        int out_r0 = cta_m + warp_m + mi * 16 + group_id;
        int out_r1 = out_r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < N_SUBGROUPS * 2; ++ni) {
            int out_c0 = cta_n + warp_n + ni * 8 + tid_in_grp * 2;
            store_pair_rt(
                C, out_t, out_r0, out_c0, M, N,
                acc[mi][ni][0], acc[mi][ni][1], bias, bias_type, fuse_swiglu);
            store_pair_rt(
                C, out_t, out_r1, out_c0, M, N,
                acc[mi][ni][2], acc[mi][ni][3], bias, bias_type, fuse_swiglu);
        }
    }
}

// ---------------------------------------------------------------------------
// Fast GPU MXFP4 & NVFP4 packing kernels
// ---------------------------------------------------------------------------

template <ActType IN_T>
__global__ __launch_bounds__(256) void pack_mxfp4_cuda_kernel(
    const void* __restrict__ W_in,
    uint8_t* __restrict__ W_fp4,
    uint8_t* __restrict__ scale_e8m0,
    int N, int K, int K_packed, int num_blocks) {

    const int64_t block_linear = static_cast<int64_t>(blockIdx.x) * 64 + (threadIdx.x >> 2);
    const int64_t total_blocks = static_cast<int64_t>(N) * num_blocks;
    if (block_linear >= total_blocks) {
        return;
    }
    const int row = static_cast<int>(block_linear / num_blocks);
    const int blk = static_cast<int>(block_linear % num_blocks);
    const int lane4 = threadIdx.x & 3;
    const int col = blk * 32 + lane4 * 8;

    ActVec8F32 v = load_act_vec8_f32<IN_T>(W_in, row, col, N, K, false);
    float m0 = fmaxf(fmaxf(fabsf(v.v[0]), fabsf(v.v[1])), fmaxf(fabsf(v.v[2]), fabsf(v.v[3])));
    float m1 = fmaxf(fmaxf(fabsf(v.v[4]), fabsf(v.v[5])), fmaxf(fabsf(v.v[6]), fabsf(v.v[7])));
    float amax = fmaxf(m0, m1);
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));

    uint8_t raw_e8m0 = 127u;
    float inv_scale = 1.0f;
    if (amax > 0.0f) {
        if (!isfinite(amax)) {
            raw_e8m0 = 255u;
            inv_scale = 0.0f;
        } else {
            uint32_t bits = __float_as_uint(amax);
            int biased = static_cast<int>((bits >> 23) & 0xFFu);
            int unbiased_exp;
            if (biased == 0) {
                uint32_t norm_bits = __float_as_uint(amax * 16777216.0f);
                unbiased_exp = static_cast<int>((norm_bits >> 23) & 0xFFu) - 127 - 24;
            } else {
                unbiased_exp = biased - 127;
            }
            int shared_exp = unbiased_exp - 2;
            int e_clamped = shared_exp < -127 ? -127 : (shared_exp > 127 ? 127 : shared_exp);
            raw_e8m0 = static_cast<uint8_t>(e_clamped + 127);
            float scale_f32 = e8m0_to_f32(raw_e8m0);
            inv_scale = 1.0f / scale_f32;
        }
    }

    if (lane4 == 0) {
        scale_e8m0[static_cast<size_t>(row) * num_blocks + blk] = raw_e8m0;
    }

    uint8_t* out_row = W_fp4 + static_cast<size_t>(row) * K_packed;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        int k0 = col + b * 2;
        if (k0 < K) {
            uint8_t n0 = quantize_e2m1_rne(v.v[b * 2] * inv_scale);
            uint8_t n1 = (k0 + 1 < K) ? quantize_e2m1_rne(v.v[b * 2 + 1] * inv_scale) : 0u;
            out_row[k0 >> 1] = static_cast<uint8_t>(n0 | (n1 << 4));
        }
    }
}

template <ActType IN_T>
__global__ __launch_bounds__(256) void pack_nvfp4_cuda_kernel(
    const void* __restrict__ W_in,
    const float* __restrict__ global_scale_ptr,
    uint8_t* __restrict__ W_fp4,
    uint8_t* __restrict__ scale_e4m3,
    int N, int K, int K_packed, int num_blocks) {

    const int64_t block_linear = static_cast<int64_t>(blockIdx.x) * 128 + (threadIdx.x >> 1);
    const int64_t total_blocks = static_cast<int64_t>(N) * num_blocks;
    if (block_linear >= total_blocks) {
        return;
    }
    const int row = static_cast<int>(block_linear / num_blocks);
    const int blk = static_cast<int>(block_linear % num_blocks);
    const int lane2 = threadIdx.x & 1;
    const int col = blk * 16 + lane2 * 8;

    const float g_scale = __ldg(global_scale_ptr);
    ActVec8F32 v = load_act_vec8_f32<IN_T>(W_in, row, col, N, K, false);
    float m0 = fmaxf(fmaxf(fabsf(v.v[0]), fabsf(v.v[1])), fmaxf(fabsf(v.v[2]), fabsf(v.v[3])));
    float m1 = fmaxf(fmaxf(fabsf(v.v[4]), fabsf(v.v[5])), fmaxf(fabsf(v.v[6]), fabsf(v.v[7])));
    float amax = fmaxf(m0, m1);
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));

    uint8_t raw_e4m3 = 0u;
    float inv_total = 0.0f;
    if (amax > 0.0f && g_scale > 0.0f) {
        float target_sb = amax / (6.0f * g_scale);
        raw_e4m3 = f32_to_e4m3fn_nonneg(target_sb);
        if (raw_e4m3 == 0u) {
            raw_e4m3 = 1u;
        }
        float sb_deq = e4m3fn_to_f32(raw_e4m3) * g_scale;
        inv_total = (sb_deq > 0.0f) ? (1.0f / sb_deq) : 0.0f;
    }

    if (lane2 == 0) {
        scale_e4m3[static_cast<size_t>(row) * num_blocks + blk] = raw_e4m3;
    }

    uint8_t* out_row = W_fp4 + static_cast<size_t>(row) * K_packed;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        int k0 = col + b * 2;
        if (k0 < K) {
            uint8_t n0 = quantize_e2m1_rne(v.v[b * 2] * inv_total);
            uint8_t n1 = (k0 + 1 < K) ? quantize_e2m1_rne(v.v[b * 2 + 1] * inv_total) : 0u;
            out_row[k0 >> 1] = static_cast<uint8_t>(n0 | (n1 << 4));
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel Launchers & Dispatchers
// ---------------------------------------------------------------------------

template <bool IS_NVFP4, ActType ACT_T>
void launch_hmma_path(
    const void* a_ptr,
    const uint8_t* w_ptr,
    const uint8_t* sw_ptr,
    const float* gs_ptr,
    float gs_val,
    torch::Tensor& c,
    OutType out_t,
    const void* bias_ptr,
    int bias_type,
    int M, int N, int K, int K_packed, int scale_stride,
    bool aligned_a, bool aligned_w, bool fuse_swiglu,
    cudaStream_t stream) {

    constexpr int SCALE_BLOCKS = IS_NVFP4 ? 2 : 1;

    if (M <= 32) {
        auto launch_dec = [&]<int BM_DEC>() {
            constexpr int BN = 64;
            constexpr int BK = 32;
            int grid_m = (M + BM_DEC - 1) / BM_DEC;
            int grid_n = (N + BN - 1) / BN;
            int num_k_tiles = (K + BK - 1) / BK;
            int64_t base_ctas = static_cast<int64_t>(grid_m) * grid_n;
            int split_k = 1;
            if (base_ctas < 288 && num_k_tiles >= 8) {
                split_k = std::min({8, num_k_tiles / 4, std::max(1, static_cast<int>((360 + base_ctas - 1) / base_ctas))});
            }
            constexpr size_t smem_bytes =
                sizeof(half) * (2 * BM_DEC * BK + 2 * BN * BK) +
                sizeof(float) * (2 * SCALE_BLOCKS * (BN + BM_DEC));

            if (split_k == 1) {
                dim3 grid(static_cast<unsigned int>(grid_n), static_cast<unsigned int>(grid_m), 1);
                sm75_mxfp4_hmma_decode_kernel<BM_DEC, IS_NVFP4, ACT_T, false>
                    <<<grid, 128, smem_bytes, stream>>>(
                        a_ptr, w_ptr, sw_ptr, gs_ptr, gs_val, c.data_ptr(), out_t, bias_ptr, bias_type,
                        M, N, K, K_packed, scale_stride, num_k_tiles, aligned_a, aligned_w, fuse_swiglu);
                C10_CUDA_KERNEL_LAUNCH_CHECK();
            } else {
                int tiles_per_split = (num_k_tiles + split_k - 1) / split_k;
                auto partial = torch::empty(
                    {static_cast<int64_t>(split_k), static_cast<int64_t>(M), static_cast<int64_t>(N)},
                    c.options().dtype(at::kFloat));
                dim3 grid(static_cast<unsigned int>(grid_n), static_cast<unsigned int>(grid_m), static_cast<unsigned int>(split_k));
                sm75_mxfp4_hmma_decode_kernel<BM_DEC, IS_NVFP4, ACT_T, true>
                    <<<grid, 128, smem_bytes, stream>>>(
                        a_ptr, w_ptr, sw_ptr, gs_ptr, gs_val, partial.data_ptr<float>(), OutType::FP32, nullptr, 0,
                        M, N, K, K_packed, scale_stride, tiles_per_split, aligned_a, aligned_w, false);
                size_t total_pairs = static_cast<size_t>(M) * ((N + 1) / 2);
                unsigned int red_blocks = static_cast<unsigned int>((total_pairs + 255) / 256);
                splitk_reduce_epilogue_kernel<<<red_blocks, 256, 0, stream>>>(
                    partial.data_ptr<float>(), c.data_ptr(), out_t, bias_ptr, bias_type, split_k, M, N, fuse_swiglu);
                C10_CUDA_KERNEL_LAUNCH_CHECK();
            }
        };
        if (M <= 16) {
            launch_dec.template operator()<16>();
        } else {
            launch_dec.template operator()<32>();
        }
        return;
    }

    if (M <= 128) {
        constexpr int BM = 64, BN = 64, WM = 32, WN = 32, THREADS = 128, BK = 32;
        constexpr size_t smem_bytes =
            sizeof(half) * (2 * BM * BK + 2 * BN * BK) +
            sizeof(float) * (2 * SCALE_BLOCKS * (BN + BM));
        int grid_m = (M + BM - 1) / BM;
        int grid_n = (N + BN - 1) / BN;
        int64_t grid_ctas = static_cast<int64_t>(grid_m) * grid_n;
        TORCH_CHECK(grid_ctas <= 2147483647LL, "mxfp4_tc CTA grid exceeds CUDA maxGridSize.x");
        sm75_mxfp4_hmma_prefill_kernel<BM, BN, WM, WN, THREADS, IS_NVFP4, ACT_T>
            <<<static_cast<unsigned int>(grid_ctas), THREADS, smem_bytes, stream>>>(
                a_ptr, w_ptr, sw_ptr, gs_ptr, gs_val, c.data_ptr(), out_t, bias_ptr, bias_type,
                M, N, K, K_packed, scale_stride, grid_m, grid_n, aligned_a, aligned_w, fuse_swiglu);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
        constexpr int BM = 64, BN = 128, WM = 32, WN = 32, THREADS = 256, BK = 32;
        constexpr size_t smem_bytes =
            sizeof(half) * (2 * BM * BK + 2 * BN * BK) +
            sizeof(float) * (2 * SCALE_BLOCKS * (BN + BM));
        int grid_m = (M + BM - 1) / BM;
        int grid_n = (N + BN - 1) / BN;
        int64_t grid_ctas = static_cast<int64_t>(grid_m) * grid_n;
        TORCH_CHECK(grid_ctas <= 2147483647LL, "mxfp4_tc CTA grid exceeds CUDA maxGridSize.x");
        sm75_mxfp4_hmma_prefill_kernel<BM, BN, WM, WN, THREADS, IS_NVFP4, ACT_T>
            <<<static_cast<unsigned int>(grid_ctas), THREADS, smem_bytes, stream>>>(
                a_ptr, w_ptr, sw_ptr, gs_ptr, gs_val, c.data_ptr(), out_t, bias_ptr, bias_type,
                M, N, K, K_packed, scale_stride, grid_m, grid_n, aligned_a, aligned_w, fuse_swiglu);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

template <bool IS_NVFP4, ActType ACT_T>
void launch_imma_path(
    const void* a_ptr,
    const uint8_t* w_ptr,
    const uint8_t* sw_ptr,
    const float* gs_ptr,
    float gs_val,
    torch::Tensor& c,
    OutType out_t,
    const void* bias_ptr,
    int bias_type,
    int M, int N, int K, int K_packed, int scale_stride,
    bool aligned_a, bool aligned_w_prefill, bool aligned_w_decode, bool fuse_swiglu,
    cudaStream_t stream) {

    if (M <= 32) {
        auto launch_dec = [&]<int BM_DEC>() {
            constexpr int BN = 64;
            constexpr int BK = 32;
            constexpr int SCALE_BLOCKS = IS_NVFP4 ? 2 : 1;
            int grid_m = (M + BM_DEC - 1) / BM_DEC;
            int grid_n = (N + BN - 1) / BN;
            int num_k_tiles = (K + BK - 1) / BK;
            int64_t base_ctas = static_cast<int64_t>(grid_m) * grid_n;
            int split_k = 1;
            if (base_ctas < 288 && num_k_tiles >= 8) {
                split_k = std::min({8, num_k_tiles / 4, std::max(1, static_cast<int>((360 + base_ctas - 1) / base_ctas))});
            }
            constexpr size_t smem_bytes =
                sizeof(uint8_t) * (2 * BM_DEC * BK + 2 * BN * BK) +
                sizeof(float) * (2 * SCALE_BLOCKS * (BN + BM_DEC));

            if (split_k == 1) {
                dim3 grid(static_cast<unsigned int>(grid_n), static_cast<unsigned int>(grid_m), 1);
                sm75_mxfp4_imma_decode_kernel<BM_DEC, IS_NVFP4, ACT_T, false>
                    <<<grid, 128, smem_bytes, stream>>>(
                        a_ptr, w_ptr, sw_ptr, gs_ptr, gs_val, c.data_ptr(), out_t, bias_ptr, bias_type,
                        M, N, K, K_packed, scale_stride, num_k_tiles, aligned_a, aligned_w_decode, fuse_swiglu);
                C10_CUDA_KERNEL_LAUNCH_CHECK();
            } else {
                int tiles_per_split = (num_k_tiles + split_k - 1) / split_k;
                auto partial = torch::empty(
                    {static_cast<int64_t>(split_k), static_cast<int64_t>(M), static_cast<int64_t>(N)},
                    c.options().dtype(at::kFloat));
                dim3 grid(static_cast<unsigned int>(grid_n), static_cast<unsigned int>(grid_m), static_cast<unsigned int>(split_k));
                sm75_mxfp4_imma_decode_kernel<BM_DEC, IS_NVFP4, ACT_T, true>
                    <<<grid, 128, smem_bytes, stream>>>(
                        a_ptr, w_ptr, sw_ptr, gs_ptr, gs_val, partial.data_ptr<float>(), OutType::FP32, nullptr, 0,
                        M, N, K, K_packed, scale_stride, tiles_per_split, aligned_a, aligned_w_decode, false);
                size_t total_pairs = static_cast<size_t>(M) * ((N + 1) / 2);
                unsigned int red_blocks = static_cast<unsigned int>((total_pairs + 255) / 256);
                splitk_reduce_epilogue_kernel<<<red_blocks, 256, 0, stream>>>(
                    partial.data_ptr<float>(), c.data_ptr(), out_t, bias_ptr, bias_type, split_k, M, N, fuse_swiglu);
                C10_CUDA_KERNEL_LAUNCH_CHECK();
            }
        };
        if (M <= 16) {
            launch_dec.template operator()<16>();
        } else {
            launch_dec.template operator()<32>();
        }
        return;
    }

    constexpr int BM = 64;
    constexpr int BK = 64;
    constexpr int SCALE_BLOCKS = IS_NVFP4 ? 4 : 2;
    const int M_pad = ((M + BM - 1) / BM) * BM;
    const int K_pad = ((K + BK - 1) / BK) * BK;
    const int block_size_a = IS_NVFP4 ? 16 : 32;
    const int num_a_blks = K_pad / block_size_a;
    auto a_s8 = torch::empty({M_pad, K_pad}, c.options().dtype(at::kByte));
    auto scale_a = torch::empty({num_a_blks, M_pad}, c.options().dtype(at::kFloat));

    constexpr int BLKS_PER_CTA = IS_NVFP4 ? 128 : 64;
    const int64_t q_grid64 = (static_cast<int64_t>(M_pad) * num_a_blks + BLKS_PER_CTA - 1) / BLKS_PER_CTA;
    TORCH_CHECK(q_grid64 <= 2147483647LL, "mxfp4_tc activation quantize grid exceeds CUDA maxGridSize.x");
    const unsigned int q_grid = static_cast<unsigned int>(q_grid64);
    quantize_act_s8_padded_kernel<IS_NVFP4, ACT_T><<<q_grid, 256, 0, stream>>>(
        a_ptr, a_s8.data_ptr<uint8_t>(), scale_a.data_ptr<float>(),
        M, K, M_pad, K_pad, aligned_a);

    if (M <= 128) {
        constexpr int BN = 64, WM = 32, WN = 32, THREADS = 128;
        constexpr size_t smem_bytes =
            sizeof(uint8_t) * (2 * BM * BK + 2 * BN * BK) +
            sizeof(float) * (2 * SCALE_BLOCKS * BN);
        int grid_m = M_pad / BM;
        int grid_n = (N + BN - 1) / BN;
        int64_t grid_ctas = static_cast<int64_t>(grid_m) * grid_n;
        TORCH_CHECK(grid_ctas <= 2147483647LL, "mxfp4_tc CTA grid exceeds CUDA maxGridSize.x");
        sm75_mxfp4_imma_prefill_kernel<BM, BN, WM, WN, THREADS, IS_NVFP4>
            <<<static_cast<unsigned int>(grid_ctas), THREADS, smem_bytes, stream>>>(
                a_s8.data_ptr<uint8_t>(), scale_a.data_ptr<float>(),
                w_ptr, sw_ptr, gs_ptr, gs_val, c.data_ptr(), out_t, bias_ptr, bias_type,
                M, N, K, M_pad, K_pad, K_packed, scale_stride, grid_m, grid_n, aligned_w_prefill, fuse_swiglu);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    } else {
        constexpr int BN = 128, WM = 32, WN = 32, THREADS = 256;
        constexpr size_t smem_bytes =
            sizeof(uint8_t) * (2 * BM * BK + 2 * BN * BK) +
            sizeof(float) * (2 * SCALE_BLOCKS * BN);
        int grid_m = M_pad / BM;
        int grid_n = (N + BN - 1) / BN;
        int64_t grid_ctas = static_cast<int64_t>(grid_m) * grid_n;
        TORCH_CHECK(grid_ctas <= 2147483647LL, "mxfp4_tc CTA grid exceeds CUDA maxGridSize.x");
        sm75_mxfp4_imma_prefill_kernel<BM, BN, WM, WN, THREADS, IS_NVFP4>
            <<<static_cast<unsigned int>(grid_ctas), THREADS, smem_bytes, stream>>>(
                a_s8.data_ptr<uint8_t>(), scale_a.data_ptr<float>(),
                w_ptr, sw_ptr, gs_ptr, gs_val, c.data_ptr(), out_t, bias_ptr, bias_type,
                M, N, K, M_pad, K_pad, K_packed, scale_stride, grid_m, grid_n, aligned_w_prefill, fuse_swiglu);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}

template <bool IS_NVFP4>
torch::Tensor run_fp4_gemm_common(
    const torch::Tensor& a,
    const torch::Tensor& w_fp4,
    const torch::Tensor& scale_w,
    const c10::optional<torch::Tensor>& global_scale_t,
    double global_scale_val,
    const c10::optional<torch::Tensor>& bias_opt,
    const std::string& mode,
    const std::string& out_dtype,
    bool fuse_swiglu = false) {

    TORCH_CHECK(a.is_cuda() && w_fp4.is_cuda() && scale_w.is_cuda(),
                "a, w_fp4, and scale_w must be CUDA tensors");
    TORCH_CHECK(a.device() == w_fp4.device() && a.device() == scale_w.device(),
                "all input tensors must be on the same CUDA device");
    TORCH_CHECK(a.dim() == 2 && a.is_contiguous(), "a must be 2D contiguous [M, K]");
    TORCH_CHECK(w_fp4.dim() == 2 && w_fp4.is_contiguous() && w_fp4.scalar_type() == at::kByte,
                "w_fp4 must be 2D contiguous uint8 [N, ceil(K/2)]");
    TORCH_CHECK(scale_w.dim() == 2 && scale_w.is_contiguous(),
                "scale_w must be 2D contiguous");
    TORCH_CHECK(scale_w.element_size() == 1,
                "scale_w must be a 1-byte dtype (uint8 / float8_e8m0fnu / float8_e4m3fn)");

    const int64_t M64 = a.size(0);
    const int64_t K64 = a.size(1);
    const int64_t N64 = w_fp4.size(0);
    const int64_t expected_k_packed = (K64 + 1) / 2;
    const int64_t block_k = IS_NVFP4 ? 16 : 32;
    const int64_t expected_scales = (K64 + block_k - 1) / block_k;

    TORCH_CHECK(w_fp4.size(1) == expected_k_packed,
                "w_fp4 shape[1] must equal ceil(K / 2)");
    TORCH_CHECK(scale_w.size(0) == N64 && scale_w.size(1) >= expected_scales,
                "scale_w shape mismatch against [N, ceil(K / block_size)]");
    TORCH_CHECK(M64 >= 1 && M64 <= MAX_DIM && N64 >= 1 && N64 <= MAX_DIM && K64 >= 1 && K64 <= MAX_DIM,
                "M, N, K out of supported bounds");
    TORCH_CHECK(!fuse_swiglu || ((N64 & 1) == 0 && N64 >= 2),
                "fuse_swiglu requires even N >= 2 (interleaved [gate, up] rows)");
    TORCH_CHECK(mode == "hmma" || mode == "imma", "mode must be 'hmma' or 'imma'");

    ActType act_type;
    if (a.scalar_type() == at::kHalf) {
        act_type = ActType::FP16;
    } else if (a.scalar_type() == at::kBFloat16) {
        act_type = ActType::BF16;
    } else if (a.scalar_type() == at::kFloat) {
        act_type = ActType::FP32;
    } else {
        TORCH_CHECK(false, "a must have dtype float16, bfloat16, or float32");
    }

    OutType out_type;
    at::ScalarType out_st;
    if (out_dtype == "fp16") {
        out_type = OutType::FP16;
        out_st = at::kHalf;
    } else if (out_dtype == "bf16") {
        out_type = OutType::BF16;
        out_st = at::kBFloat16;
    } else if (out_dtype == "fp32") {
        out_type = OutType::FP32;
        out_st = at::kFloat;
    } else {
        TORCH_CHECK(false, "out_dtype must be 'fp16', 'bf16', or 'fp32'");
    }

    const void* bias_ptr = nullptr;
    int bias_type = 0;
    torch::Tensor bias_contig;
    if (bias_opt.has_value() && bias_opt->defined()) {
        const auto& b = *bias_opt;
        TORCH_CHECK(b.is_cuda() && b.device() == a.device() && b.dim() == 1 && b.size(0) == N64,
                    "bias must be 1D CUDA tensor of shape [N] on the same device");
        bias_contig = b.is_contiguous() ? b : b.contiguous();
        if (bias_contig.scalar_type() == at::kHalf) {
            bias_type = 0;
        } else if (bias_contig.scalar_type() == at::kBFloat16) {
            bias_type = 1;
        } else if (bias_contig.scalar_type() == at::kFloat) {
            bias_type = 2;
        } else {
            TORCH_CHECK(false, "bias must be float16, bfloat16, or float32");
        }
        bias_ptr = bias_contig.data_ptr();
    }

    const float* gs_ptr = nullptr;
    torch::Tensor gs_f32;
    if (IS_NVFP4 && global_scale_t.has_value() && global_scale_t->defined()) {
        const auto& gs = *global_scale_t;
        TORCH_CHECK(gs.numel() == 1, "global_scale tensor must have numel == 1");
        if (gs.is_cuda()) {
            TORCH_CHECK(gs.device() == a.device(), "global_scale tensor must be on the same CUDA device");
            gs_f32 = (gs.scalar_type() == at::kFloat && gs.is_contiguous()) ? gs : gs.to(at::kFloat).contiguous();
            gs_ptr = gs_f32.data_ptr<float>();
        } else {
            global_scale_val = gs.item<double>();
        }
    }

    c10::cuda::CUDAGuard device_guard(a.device());
    cudaDeviceProp* prop = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(prop->major > 7 || (prop->major == 7 && prop->minor >= 5),
                "carbons_kernels.mxfp4_tc requires SM 7.5 (Turing) or newer");
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const int64_t out_n64 = fuse_swiglu ? (N64 / 2) : N64;
    auto c = torch::empty({M64, out_n64}, a.options().dtype(out_st));
    const int M = static_cast<int>(M64);
    const int N = static_cast<int>(N64);
    const int K = static_cast<int>(K64);
    const int K_packed = static_cast<int>(expected_k_packed);
    const int scale_stride = static_cast<int>(scale_w.size(1));

    const void* a_ptr = a.data_ptr();
    const uint8_t* w_ptr = w_fp4.data_ptr<uint8_t>();
    const uint8_t* sw_ptr = static_cast<const uint8_t*>(scale_w.data_ptr());
    const float gs_f = static_cast<float>(global_scale_val);

    const bool aligned_a = ((reinterpret_cast<uintptr_t>(a_ptr) % 16) == 0) && ((K % 8) == 0);
    const bool aligned_w_decode = ((reinterpret_cast<uintptr_t>(w_ptr) % 8) == 0) && ((K_packed % 8) == 0) && ((K % 16) == 0);
    const bool aligned_w_prefill = ((reinterpret_cast<uintptr_t>(w_ptr) % 16) == 0) && ((K_packed % 16) == 0) && ((K % 32) == 0);

    const bool is_hmma = (mode == "hmma");

    auto dispatch_act = [&]<ActType AT>() {
        if (is_hmma) {
            launch_hmma_path<IS_NVFP4, AT>(
                a_ptr, w_ptr, sw_ptr, gs_ptr, gs_f, c, out_type, bias_ptr, bias_type,
                M, N, K, K_packed, scale_stride, aligned_a, aligned_w_decode, fuse_swiglu, stream);
        } else {
            launch_imma_path<IS_NVFP4, AT>(
                a_ptr, w_ptr, sw_ptr, gs_ptr, gs_f, c, out_type, bias_ptr, bias_type,
                M, N, K, K_packed, scale_stride, aligned_a, aligned_w_prefill, aligned_w_decode, fuse_swiglu, stream);
        }
    };

    if (act_type == ActType::FP16) {
        dispatch_act.template operator()<ActType::FP16>();
    } else if (act_type == ActType::BF16) {
        dispatch_act.template operator()<ActType::BF16>();
    } else {
        dispatch_act.template operator()<ActType::FP32>();
    }

    return c;
}

// ===========================================================================
// PASS #4A / #5: Zero-Sync Fused Top-K Grouped MoE via ATen-Free Graph ABI
// ===========================================================================

inline void parse_moe_global_scale(
    bool is_nvfp4,
    const c10::optional<torch::Tensor>& gs_opt,
    double gs_scalar,
    int64_t E,
    const c10::Device& dev,
    torch::Tensor& gs_holder,
    const float*& gs_ptr,
    int& gs_stride,
    float& gs_val) {
    gs_ptr = nullptr;
    gs_stride = 0;
    gs_val = static_cast<float>(gs_scalar);
    if (!is_nvfp4 || !gs_opt.has_value() || !gs_opt->defined()) {
        return;
    }
    const auto& gs = *gs_opt;
    TORCH_CHECK(gs.is_cuda() && gs.device() == dev,
                "global_scale tensor must be on the same CUDA device as x (no CPU sync allowed)");
    const int64_t n = gs.numel();
    TORCH_CHECK(n == 1 || n == E, "global_scale tensor must have numel() == 1 or E");
    gs_holder = (gs.scalar_type() == at::kFloat && gs.is_contiguous()) ? gs : gs.to(at::kFloat).contiguous();
    gs_ptr = gs_holder.data_ptr<float>();
    gs_stride = (n == E) ? 1 : 0;
}

inline void parse_moe_expert_bias(
    const c10::optional<torch::Tensor>& bias_opt,
    int64_t E,
    int64_t cols,
    const c10::Device& dev,
    torch::Tensor& bias_holder,
    const void*& bias_ptr,
    int& bias_dtype,
    const char* name) {
    bias_ptr = nullptr;
    bias_dtype = 1;
    if (!bias_opt.has_value() || !bias_opt->defined()) {
        return;
    }
    const auto& b = *bias_opt;
    TORCH_CHECK(b.is_cuda() && b.device() == dev, name, " must reside on the same CUDA device as x");
    TORCH_CHECK(b.dim() == 2 && b.size(0) == E && b.size(1) == cols,
                name, " must have 2D shape [E, out_cols]");
    bias_holder = b.is_contiguous() ? b : b.contiguous();
    if (bias_holder.scalar_type() == at::kHalf) {
        bias_dtype = 0;
    } else if (bias_holder.scalar_type() == at::kBFloat16) {
        bias_dtype = 1;
    } else if (bias_holder.scalar_type() == at::kFloat) {
        bias_dtype = 2;
    } else {
        TORCH_CHECK(false, name, " must have dtype float16, bfloat16, or float32");
    }
    bias_ptr = bias_holder.data_ptr();
}

template <bool IS_NVFP4>
torch::Tensor run_fp4_moe_common(
    const torch::Tensor& x,
    const torch::Tensor& w13_fp4,
    const torch::Tensor& w13_scale,
    const c10::optional<torch::Tensor>& w13_gs_opt,
    double w13_gs_scalar,
    const torch::Tensor& w2_fp4,
    const torch::Tensor& w2_scale,
    const c10::optional<torch::Tensor>& w2_gs_opt,
    double w2_gs_scalar,
    const torch::Tensor& topk_ids,
    const torch::Tensor& topk_weights,
    const std::string& gate_up_layout,
    const std::string& activation,
    double gate_softcap,
    double up_softcap,
    double swiglu_alpha,
    double swiglu_limit,
    const std::string& mode,
    const std::string& out_dtype,
    const c10::optional<torch::Tensor>& w13_bias_opt,
    const c10::optional<torch::Tensor>& w2_bias_opt,
    bool apply_w2_bias) {

    TORCH_CHECK(x.is_cuda() && w13_fp4.is_cuda() && w13_scale.is_cuda() &&
                w2_fp4.is_cuda() && w2_scale.is_cuda() && topk_ids.is_cuda() && topk_weights.is_cuda(),
                "All MoE input tensors must reside on CUDA");
    const auto dev = x.device();
    TORCH_CHECK(w13_fp4.device() == dev && w13_scale.device() == dev &&
                w2_fp4.device() == dev && w2_scale.device() == dev &&
                topk_ids.device() == dev && topk_weights.device() == dev,
                "All MoE input tensors must reside on the same CUDA device");

    TORCH_CHECK(x.dim() == 2 && x.is_contiguous(), "x must be 2D contiguous [M, K]");
    TORCH_CHECK(topk_ids.dim() == 2 && topk_ids.is_contiguous(), "topk_ids must be 2D contiguous [M, top_k]");
    TORCH_CHECK(topk_weights.dim() == 2 && topk_weights.is_contiguous(), "topk_weights must be 2D contiguous [M, top_k]");
    TORCH_CHECK(w13_fp4.dim() == 3 && w13_fp4.is_contiguous() && w13_fp4.scalar_type() == at::kByte,
                "w13_fp4 must be 3D contiguous uint8 [E, 2*N_inter, ceil(K/2)]");
    TORCH_CHECK(w2_fp4.dim() == 3 && w2_fp4.is_contiguous() && w2_fp4.scalar_type() == at::kByte,
                "w2_fp4 must be 3D contiguous uint8 [E, K, ceil(N_inter/2)]");
    TORCH_CHECK(w13_scale.dim() == 3 && w13_scale.is_contiguous() && w13_scale.element_size() == 1,
                "w13_scale must be 3D contiguous 1-byte tensor");
    TORCH_CHECK(w2_scale.dim() == 3 && w2_scale.is_contiguous() && w2_scale.element_size() == 1,
                "w2_scale must be 3D contiguous 1-byte tensor");

    const int64_t M64 = x.size(0);
    const int64_t K64 = x.size(1);
    const int64_t E64 = w13_fp4.size(0);
    const int64_t N_w13_64 = w13_fp4.size(1);
    TORCH_CHECK((N_w13_64 & 1) == 0 && N_w13_64 >= 2, "w13_fp4.size(1) must be even 2 * N_inter >= 2");
    const int64_t N_inter64 = N_w13_64 / 2;
    const int64_t top_k64 = topk_ids.size(1);

    const int64_t block_k = IS_NVFP4 ? 16 : 32;
    const int64_t expected_k_packed = (K64 + 1) / 2;
    const int64_t expected_n_packed = (N_inter64 + 1) / 2;
    const int64_t expected_s13 = (K64 + block_k - 1) / block_k;
    const int64_t expected_s2 = (N_inter64 + block_k - 1) / block_k;

    TORCH_CHECK(topk_ids.size(0) == M64 && topk_weights.size(0) == M64 && topk_weights.size(1) == top_k64,
                "topk_ids and topk_weights shapes must match [M, top_k]");
    TORCH_CHECK(w13_fp4.size(2) == expected_k_packed, "w13_fp4.size(2) must equal ceil(K / 2)");
    TORCH_CHECK(w2_fp4.size(0) == E64 && w2_fp4.size(1) == K64 && w2_fp4.size(2) == expected_n_packed,
                "w2_fp4 shape must equal [E, K, ceil(N_inter / 2)]");
    TORCH_CHECK(w13_scale.size(0) == E64 && w13_scale.size(1) == N_w13_64 && w13_scale.size(2) >= expected_s13,
                "w13_scale shape mismatch");
    TORCH_CHECK(w2_scale.size(0) == E64 && w2_scale.size(1) == K64 && w2_scale.size(2) >= expected_s2,
                "w2_scale shape mismatch");
    TORCH_CHECK(E64 >= 1 && E64 <= MAX_DIM && K64 >= 1 && K64 <= MAX_DIM && N_inter64 >= 1 && N_inter64 <= MAX_DIM,
                "E, K, N_inter out of bounds");
    TORCH_CHECK(M64 >= 0 && M64 <= MAX_DIM && top_k64 >= 0 && top_k64 <= E64 + 64,
                "M or top_k out of bounds");

    bool split_gate_up = false;
    if (gate_up_layout == "interleaved") {
        split_gate_up = false;
    } else if (gate_up_layout == "split") {
        split_gate_up = true;
    } else {
        TORCH_CHECK(false, "gate_up_layout must be 'interleaved' or 'split'");
    }

    int act_kind = 0;
    if (activation == "swiglu") {
        act_kind = static_cast<int>(carbons_moe_raw::MoeActKind::SWIGLU);
    } else if (activation == "softcapped_swiglu") {
        act_kind = static_cast<int>(carbons_moe_raw::MoeActKind::SOFTCAPPED_SWIGLU);
    } else if (activation == "clamped_swiglu") {
        act_kind = static_cast<int>(carbons_moe_raw::MoeActKind::CLAMPED_SWIGLU);
    } else {
        TORCH_CHECK(false, "activation must be 'swiglu', 'softcapped_swiglu', or 'clamped_swiglu'");
    }

    carbons_graph_abi::RawDtype act_type;
    if (x.scalar_type() == at::kHalf) {
        act_type = carbons_graph_abi::RawDtype::FP16;
    } else if (x.scalar_type() == at::kBFloat16) {
        act_type = carbons_graph_abi::RawDtype::BF16;
    } else {
        TORCH_CHECK(false, "x must have dtype float16 or bfloat16");
    }

    bool ids_i64 = false;
    if (topk_ids.scalar_type() == at::kInt) {
        ids_i64 = false;
    } else if (topk_ids.scalar_type() == at::kLong) {
        ids_i64 = true;
    } else {
        TORCH_CHECK(false, "topk_ids must have dtype int32 or int64");
    }

    int wt_type = 2;
    if (topk_weights.scalar_type() == at::kHalf) {
        wt_type = 0;
    } else if (topk_weights.scalar_type() == at::kBFloat16) {
        wt_type = 1;
    } else if (topk_weights.scalar_type() == at::kFloat) {
        wt_type = 2;
    } else {
        TORCH_CHECK(false, "topk_weights must have dtype float16, bfloat16, or float32");
    }

    carbons_graph_abi::RawDtype out_type;
    at::ScalarType out_st;
    if (out_dtype == "fp16") {
        out_type = carbons_graph_abi::RawDtype::FP16;
        out_st = at::kHalf;
    } else if (out_dtype == "bf16") {
        out_type = carbons_graph_abi::RawDtype::BF16;
        out_st = at::kBFloat16;
    } else if (out_dtype == "fp32") {
        out_type = carbons_graph_abi::RawDtype::FP32;
        out_st = at::kFloat;
    } else {
        TORCH_CHECK(false, "out_dtype must be 'fp16', 'bf16', or 'fp32'");
    }

    carbons_moe_raw::MoeExecMode exec_mode;
    if (mode == "auto") {
        exec_mode = carbons_moe_raw::MoeExecMode::AUTO;
    } else if (mode == "gemv" || mode == "gemv_opt_b_split") {
        exec_mode = carbons_moe_raw::MoeExecMode::GEMV_SPLIT;
    } else if (mode == "gemv_opt_b_atomic") {
        exec_mode = carbons_moe_raw::MoeExecMode::GEMV_ATOMIC;
    } else if (mode == "gemv_opt_a") {
        exec_mode = carbons_moe_raw::MoeExecMode::GEMV_OPT_A;
    } else if (mode == "hmma") {
        exec_mode = carbons_moe_raw::MoeExecMode::HMMA;
    } else if (mode == "imma") {
        exec_mode = carbons_moe_raw::MoeExecMode::IMMA;
    } else {
        TORCH_CHECK(false, "mode must be 'auto', 'gemv', 'hmma', or 'imma'");
    }

    if (M64 == 0 || top_k64 == 0) {
        return torch::zeros({M64, K64}, x.options().dtype(out_st));
    }

    torch::Tensor gs13_holder, gs2_holder, b13_holder, b2_holder;
    const float* gs13_ptr = nullptr;
    const float* gs2_ptr = nullptr;
    int gs13_stride = 0, gs2_stride = 0;
    float gs13_val = 1.0f, gs2_val = 1.0f;
    const void* b13_ptr = nullptr;
    const void* b2_ptr = nullptr;
    int b13_dtype = 1, b2_dtype = 1;

    parse_moe_global_scale(IS_NVFP4, w13_gs_opt, w13_gs_scalar, E64, dev, gs13_holder, gs13_ptr, gs13_stride, gs13_val);
    parse_moe_global_scale(IS_NVFP4, w2_gs_opt, w2_gs_scalar, E64, dev, gs2_holder, gs2_ptr, gs2_stride, gs2_val);
    parse_moe_expert_bias(w13_bias_opt, E64, N_w13_64, dev, b13_holder, b13_ptr, b13_dtype, "w13_bias");
    parse_moe_expert_bias(w2_bias_opt, E64, K64, dev, b2_holder, b2_ptr, b2_dtype, "w2_bias");

    c10::cuda::CUDAGuard device_guard(dev);
    cudaDeviceProp* prop = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(prop->major > 7 || (prop->major == 7 && prop->minor >= 5),
                "carbons_kernels.mxfp4_tc requires SM 7.5 (Turing) or newer");
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const int M = static_cast<int>(M64);
    const int K = static_cast<int>(K64);
    const int E = static_cast<int>(E64);
    const int N_inter = static_cast<int>(N_inter64);
    const int top_k = static_cast<int>(top_k64);

    size_t ws_bytes = carbons_moe_raw::sm75_fp4_moe_workspace_bytes(M, K, E, N_inter, top_k, IS_NVFP4, exec_mode);
    auto ws_buf = torch::empty({static_cast<int64_t>(ws_bytes)}, x.options().dtype(at::kByte));
    auto out = torch::empty({M64, K64}, x.options().dtype(out_st));

    carbons_graph_abi::BumpWorkspace ws;
    ws.init(ws_buf.data_ptr(), ws_bytes);

    cudaError_t err = carbons_moe_raw::launch_sm75_fp4_moe_into<IS_NVFP4>(
        x.data_ptr(),
        act_type,
        w13_fp4.data_ptr<uint8_t>(),
        static_cast<const uint8_t*>(w13_scale.data_ptr()),
        static_cast<int>(w13_scale.size(2)),
        gs13_ptr,
        gs13_stride,
        gs13_val,
        b13_ptr,
        b13_dtype,
        w2_fp4.data_ptr<uint8_t>(),
        static_cast<const uint8_t*>(w2_scale.data_ptr()),
        static_cast<int>(w2_scale.size(2)),
        gs2_ptr,
        gs2_stride,
        gs2_val,
        b2_ptr,
        b2_dtype,
        apply_w2_bias,
        topk_ids.data_ptr(),
        ids_i64,
        topk_weights.data_ptr(),
        wt_type,
        out.data_ptr(),
        out_type,
        M,
        K,
        E,
        N_inter,
        top_k,
        split_gate_up,
        act_kind,
        static_cast<float>(gate_softcap),
        static_cast<float>(up_softcap),
        static_cast<float>(swiglu_alpha),
        static_cast<float>(swiglu_limit),
        exec_mode,
        ws,
        stream);
    TORCH_CHECK(err == cudaSuccess, "launch_sm75_fp4_moe_into failed: ", cudaGetErrorString(err));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

}  // namespace

// ---------------------------------------------------------------------------
// Public PyBind11 Entrypoints
// ---------------------------------------------------------------------------

std::tuple<torch::Tensor, torch::Tensor> pack_mxfp4_cuda(const torch::Tensor& weight) {
    TORCH_CHECK(weight.is_cuda() && weight.dim() == 2 && weight.is_contiguous(),
                "weight must be 2D contiguous CUDA tensor [N, K]");
    const int64_t N64 = weight.size(0);
    const int64_t K64 = weight.size(1);
    TORCH_CHECK(N64 >= 1 && N64 <= MAX_DIM && K64 >= 1 && K64 <= MAX_DIM, "N and K must be within [1, 2^30]");
    const int N = static_cast<int>(N64);
    const int K = static_cast<int>(K64);

    c10::cuda::CUDAGuard device_guard(weight.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const int K_packed = (K + 1) / 2;
    const int num_blocks = (K + 31) / 32;
    auto w_fp4 = torch::empty({N64, static_cast<int64_t>(K_packed)}, weight.options().dtype(at::kByte));
    auto scale_e8m0 = torch::empty({N64, static_cast<int64_t>(num_blocks)}, weight.options().dtype(at::kByte));

    const int64_t total_blocks = N64 * num_blocks;
    const int64_t grid64 = (total_blocks + 63) / 64;
    TORCH_CHECK(grid64 <= 2147483647LL, "pack_mxfp4_cuda grid exceeds CUDA maxGridSize.x");
    const unsigned int grid = static_cast<unsigned int>(grid64);

    if (weight.scalar_type() == at::kHalf) {
        pack_mxfp4_cuda_kernel<ActType::FP16><<<grid, 256, 0, stream>>>(
            weight.data_ptr(), w_fp4.data_ptr<uint8_t>(), scale_e8m0.data_ptr<uint8_t>(),
            N, K, K_packed, num_blocks);
    } else if (weight.scalar_type() == at::kBFloat16) {
        pack_mxfp4_cuda_kernel<ActType::BF16><<<grid, 256, 0, stream>>>(
            weight.data_ptr(), w_fp4.data_ptr<uint8_t>(), scale_e8m0.data_ptr<uint8_t>(),
            N, K, K_packed, num_blocks);
    } else if (weight.scalar_type() == at::kFloat) {
        pack_mxfp4_cuda_kernel<ActType::FP32><<<grid, 256, 0, stream>>>(
            weight.data_ptr(), w_fp4.data_ptr<uint8_t>(), scale_e8m0.data_ptr<uint8_t>(),
            N, K, K_packed, num_blocks);
    } else {
        TORCH_CHECK(false, "weight must have dtype float16, bfloat16, or float32");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {w_fp4, scale_e8m0};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> pack_nvfp4_cuda(
    const torch::Tensor& weight,
    const c10::optional<torch::Tensor>& global_scale_opt) {
    TORCH_CHECK(weight.is_cuda() && weight.dim() == 2 && weight.is_contiguous(),
                "weight must be 2D contiguous CUDA tensor [N, K]");
    const int64_t N64 = weight.size(0);
    const int64_t K64 = weight.size(1);
    TORCH_CHECK(N64 >= 1 && N64 <= MAX_DIM && K64 >= 1 && K64 <= MAX_DIM, "N and K must be within [1, 2^30]");
    const int N = static_cast<int>(N64);
    const int K = static_cast<int>(K64);

    c10::cuda::CUDAGuard device_guard(weight.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    torch::Tensor g_scale;
    if (global_scale_opt.has_value() && global_scale_opt->defined()) {
        g_scale = global_scale_opt->to(weight.device(), at::kFloat).reshape({}).contiguous();
    } else {
        auto amax = weight.abs().max().to(at::kFloat);
        auto raw_gs = amax / (6.0f * 448.0f);
        g_scale = torch::where(amax > 0.0f, raw_gs, torch::ones_like(raw_gs)).reshape({}).contiguous();
    }

    const int K_packed = (K + 1) / 2;
    const int num_blocks = (K + 15) / 16;
    auto w_fp4 = torch::empty({N64, static_cast<int64_t>(K_packed)}, weight.options().dtype(at::kByte));
    auto scale_u8 = torch::empty({N64, static_cast<int64_t>(num_blocks)}, weight.options().dtype(at::kByte));

    const int64_t total_blocks = N64 * num_blocks;
    const int64_t grid64 = (total_blocks + 127) / 128;
    TORCH_CHECK(grid64 <= 2147483647LL, "pack_nvfp4_cuda grid exceeds CUDA maxGridSize.x");
    const unsigned int grid = static_cast<unsigned int>(grid64);

    if (weight.scalar_type() == at::kHalf) {
        pack_nvfp4_cuda_kernel<ActType::FP16><<<grid, 256, 0, stream>>>(
            weight.data_ptr(), g_scale.data_ptr<float>(),
            w_fp4.data_ptr<uint8_t>(), scale_u8.data_ptr<uint8_t>(),
            N, K, K_packed, num_blocks);
    } else if (weight.scalar_type() == at::kBFloat16) {
        pack_nvfp4_cuda_kernel<ActType::BF16><<<grid, 256, 0, stream>>>(
            weight.data_ptr(), g_scale.data_ptr<float>(),
            w_fp4.data_ptr<uint8_t>(), scale_u8.data_ptr<uint8_t>(),
            N, K, K_packed, num_blocks);
    } else if (weight.scalar_type() == at::kFloat) {
        pack_nvfp4_cuda_kernel<ActType::FP32><<<grid, 256, 0, stream>>>(
            weight.data_ptr(), g_scale.data_ptr<float>(),
            w_fp4.data_ptr<uint8_t>(), scale_u8.data_ptr<uint8_t>(),
            N, K, K_packed, num_blocks);
    } else {
        TORCH_CHECK(false, "weight must have dtype float16, bfloat16, or float32");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {w_fp4, scale_u8.view(at::kFloat8_e4m3fn), g_scale};
}

torch::Tensor turing_mxfp4_gemm_cuda(
    const torch::Tensor& a,
    const torch::Tensor& w_fp4,
    const torch::Tensor& scale_e8m0,
    const c10::optional<torch::Tensor>& bias,
    const std::string& mode,
    const std::string& out_dtype,
    bool fuse_swiglu = false) {
    return run_fp4_gemm_common<false>(a, w_fp4, scale_e8m0, c10::nullopt, 1.0, bias, mode, out_dtype, fuse_swiglu);
}

torch::Tensor turing_nvfp4_gemm_cuda(
    const torch::Tensor& a,
    const torch::Tensor& w_fp4,
    const torch::Tensor& scale_e4m3,
    const c10::optional<torch::Tensor>& global_scale_t,
    double global_scale_val,
    const c10::optional<torch::Tensor>& bias,
    const std::string& mode,
    const std::string& out_dtype,
    bool fuse_swiglu = false) {
    return run_fp4_gemm_common<true>(
        a, w_fp4, scale_e4m3, global_scale_t, global_scale_val, bias, mode, out_dtype, fuse_swiglu);
}

torch::Tensor turing_mxfp4_moe_cuda(
    const torch::Tensor& x,
    const torch::Tensor& w13_fp4,
    const torch::Tensor& w13_scale_e8m0,
    const torch::Tensor& w2_fp4,
    const torch::Tensor& w2_scale_e8m0,
    const torch::Tensor& topk_ids,
    const torch::Tensor& topk_weights,
    const std::string& gate_up_layout,
    const std::string& activation,
    double gate_softcap,
    double up_softcap,
    double swiglu_alpha,
    double swiglu_limit,
    const std::string& mode,
    const std::string& out_dtype,
    const c10::optional<torch::Tensor>& w13_bias,
    const c10::optional<torch::Tensor>& w2_bias,
    bool apply_w2_bias) {
    return run_fp4_moe_common<false>(
        x, w13_fp4, w13_scale_e8m0, c10::nullopt, 1.0,
        w2_fp4, w2_scale_e8m0, c10::nullopt, 1.0,
        topk_ids, topk_weights, gate_up_layout, activation,
        gate_softcap, up_softcap, swiglu_alpha, swiglu_limit, mode, out_dtype,
        w13_bias, w2_bias, apply_w2_bias);
}

torch::Tensor turing_nvfp4_moe_cuda(
    const torch::Tensor& x,
    const torch::Tensor& w13_fp4,
    const torch::Tensor& w13_scale_e4m3,
    const c10::optional<torch::Tensor>& w13_gs_t,
    double w13_gs_val,
    const torch::Tensor& w2_fp4,
    const torch::Tensor& w2_scale_e4m3,
    const c10::optional<torch::Tensor>& w2_gs_t,
    double w2_gs_val,
    const torch::Tensor& topk_ids,
    const torch::Tensor& topk_weights,
    const std::string& gate_up_layout,
    const std::string& activation,
    double gate_softcap,
    double up_softcap,
    double swiglu_alpha,
    double swiglu_limit,
    const std::string& mode,
    const std::string& out_dtype,
    const c10::optional<torch::Tensor>& w13_bias,
    const c10::optional<torch::Tensor>& w2_bias,
    bool apply_w2_bias) {
    return run_fp4_moe_common<true>(
        x, w13_fp4, w13_scale_e4m3, w13_gs_t, w13_gs_val,
        w2_fp4, w2_scale_e4m3, w2_gs_t, w2_gs_val,
        topk_ids, topk_weights, gate_up_layout, activation,
        gate_softcap, up_softcap, swiglu_alpha, swiglu_limit, mode, out_dtype,
        w13_bias, w2_bias, apply_w2_bias);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("pack_mxfp4_cuda", &pack_mxfp4_cuda, "Pack 2D weight tensor into OCP MXFP4 (E2M1 + per-32 E8M0)");
    m.def("pack_nvfp4_cuda", &pack_nvfp4_cuda, "Pack 2D weight tensor into NVFP4 (E2M1 + per-16 E4M3FN + global_scale)");
    m.def(
        "turing_mxfp4_gemm_cuda",
        &turing_mxfp4_gemm_cuda,
        py::arg("a"),
        py::arg("w_fp4"),
        py::arg("scale_e8m0"),
        py::arg("bias"),
        py::arg("mode"),
        py::arg("out_dtype"),
        py::arg("fuse_swiglu") = false,
        "SM 7.5 MXFP4 Tensor Core GEMM (HMMA.1688.F32 & IMMA.8816.S32)");
    m.def(
        "turing_nvfp4_gemm_cuda",
        &turing_nvfp4_gemm_cuda,
        py::arg("a"),
        py::arg("w_fp4"),
        py::arg("scale_e4m3"),
        py::arg("global_scale_t"),
        py::arg("global_scale_val"),
        py::arg("bias"),
        py::arg("mode"),
        py::arg("out_dtype"),
        py::arg("fuse_swiglu") = false,
        "SM 7.5 NVFP4 Tensor Core GEMM (HMMA.1688.F32 & IMMA.8816.S32)");
    m.def(
        "turing_mxfp4_moe_cuda",
        &turing_mxfp4_moe_cuda,
        py::arg("x"),
        py::arg("w13_fp4"),
        py::arg("w13_scale_e8m0"),
        py::arg("w2_fp4"),
        py::arg("w2_scale_e8m0"),
        py::arg("topk_ids"),
        py::arg("topk_weights"),
        py::arg("gate_up_layout"),
        py::arg("activation"),
        py::arg("gate_softcap"),
        py::arg("up_softcap"),
        py::arg("swiglu_alpha"),
        py::arg("swiglu_limit"),
        py::arg("mode"),
        py::arg("out_dtype"),
        py::arg("w13_bias") = py::none(),
        py::arg("w2_bias") = py::none(),
        py::arg("apply_w2_bias") = true,
        "SM 7.5 Fused Zero-Sync Top-K Grouped MXFP4 MoE");
    m.def(
        "turing_nvfp4_moe_cuda",
        &turing_nvfp4_moe_cuda,
        py::arg("x"),
        py::arg("w13_fp4"),
        py::arg("w13_scale_e4m3"),
        py::arg("w13_gs_t"),
        py::arg("w13_gs_val"),
        py::arg("w2_fp4"),
        py::arg("w2_scale_e4m3"),
        py::arg("w2_gs_t"),
        py::arg("w2_gs_val"),
        py::arg("topk_ids"),
        py::arg("topk_weights"),
        py::arg("gate_up_layout"),
        py::arg("activation"),
        py::arg("gate_softcap"),
        py::arg("up_softcap"),
        py::arg("swiglu_alpha"),
        py::arg("swiglu_limit"),
        py::arg("mode"),
        py::arg("out_dtype"),
        py::arg("w13_bias") = py::none(),
        py::arg("w2_bias") = py::none(),
        py::arg("apply_w2_bias") = true,
        "SM 7.5 Fused Zero-Sync Top-K Grouped NVFP4 MoE");
}
