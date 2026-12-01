#pragma once
// SM 7.5 (Turing) ATen-Free Raw-Pointer MXFP4 & NVFP4 Grouped MoE Launchers
//   - Zero torch::Tensor / ATen / dynamic allocation / host synchronization
//   - CUDA Graph capture safe via BumpWorkspace
//   - Optional per-expert w13_bias [E, 2 * N_inter] and w2_bias [E, K]
//     with explicit apply_w2_bias (tp_rank == 0) gating to prevent TP bias doubling

#include "../../common/csrc/sm75_graph_abi.cuh"
#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace carbons_moe_raw {

using carbons_graph_abi::BumpWorkspace;
using carbons_graph_abi::RawDtype;
using carbons_graph_abi::bf16_bits_to_f32;
using carbons_graph_abi::exp2_clamped;
using carbons_graph_abi::ldmatrix_x2;
using carbons_graph_abi::ldmatrix_x4;
using carbons_graph_abi::load_typed_elem_f32;
using carbons_graph_abi::mma_m16n8k8_f32;
using carbons_graph_abi::mma_m8n8k16_s32;

enum class MoeActKind : int {
    SWIGLU = 0,
    SOFTCAPPED_SWIGLU = 1,
    CLAMPED_SWIGLU = 2,
};

enum class MoeExecMode : int {
    AUTO = 0,
    GEMV_SPLIT = 1,
    GEMV_ATOMIC = 2,
    GEMV_OPT_A = 3,
    HMMA = 4,
    IMMA = 5,
};

// ---------------------------------------------------------------------------
// Exact E8M0 / E4M3FN / E2M1 PRMT Unpackers & Tile Helpers
// ---------------------------------------------------------------------------

__device__ __host__ __forceinline__ float e8m0_to_f32(uint8_t raw) {
    uint32_t bits = (raw == 0u)
        ? 0x00400000u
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

__device__ __forceinline__ int compute_hfma2_fp16_shift(float max_abs) {
    if (!(max_abs > 0.0f)) {
        return 0;
    }
    uint32_t bits = __float_as_uint(max_abs);
    int biased = static_cast<int>((bits >> 23) & 0xFFu);
    int e_unbiased = (biased == 0) ? -126 : (biased - 127);
    if (e_unbiased >= -10 && e_unbiased <= 7) {
        return 0;
    }
    int shift = e_unbiased - 7;
    return shift < -126 ? -126 : (shift > 126 ? 126 : shift);
}

__device__ __forceinline__ uint32_t unpack_e2m1x2_to_half2_bits(uint32_t packed_byte) {
    constexpr uint32_t LUT_LO = 0x3E3C3800u;
    constexpr uint32_t LUT_HI = 0x46444240u;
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
    constexpr uint32_t POS_LO = 0x03020100u;
    constexpr uint32_t POS_HI = 0x0C080604u;
    constexpr uint32_t NEG_LO = 0xFDFEFF00u;
    constexpr uint32_t NEG_HI = 0xF4F8FAFCu;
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

__device__ __forceinline__ int swiz32_b16_offset(int row, int col_b16) {
    return row * 32 + (col_b16 ^ (((row >> 1) & 3) << 3));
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

template <RawDtype ACT_T>
struct RawAct8 {
    uint4 u;
};

template <>
struct RawAct8<RawDtype::FP32> {
    float4 lo;
    float4 hi;
};

struct ActVec8F32 {
    float v[8];
};

template <RawDtype ACT_T>
__device__ __forceinline__ RawAct8<ACT_T> load_raw_act8(
    const void* A, int row, int col, int M, int K, bool aligned16) {
    RawAct8<ACT_T> out{};
    if (row >= M || col >= K) {
        return out;
    }
    if constexpr (ACT_T == RawDtype::FP16 || ACT_T == RawDtype::BF16) {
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

template <RawDtype ACT_T>
__device__ __forceinline__ ActVec8F32 decode_raw_act8(const RawAct8<ACT_T>& raw) {
    ActVec8F32 out;
    if constexpr (ACT_T == RawDtype::FP16) {
        __half2 h0 = *reinterpret_cast<const __half2*>(&raw.u.x);
        __half2 h1 = *reinterpret_cast<const __half2*>(&raw.u.y);
        __half2 h2 = *reinterpret_cast<const __half2*>(&raw.u.z);
        __half2 h3 = *reinterpret_cast<const __half2*>(&raw.u.w);
        out.v[0] = __low2float(h0);  out.v[1] = __high2float(h0);
        out.v[2] = __low2float(h1);  out.v[3] = __high2float(h1);
        out.v[4] = __low2float(h2);  out.v[5] = __high2float(h2);
        out.v[6] = __low2float(h3);  out.v[7] = __high2float(h3);
    } else if constexpr (ACT_T == RawDtype::BF16) {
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

template <RawDtype ACT_T>
__device__ __forceinline__ ActVec8F32 load_act_vec8_f32(
    const void* A, int row, int col, int M, int K, bool aligned16) {
    return decode_raw_act8<ACT_T>(load_raw_act8<ACT_T>(A, row, col, M, K, aligned16));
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

__device__ __forceinline__ float apply_moe_act_f32(
    float gate,
    float up,
    int act_kind,
    float gate_softcap,
    float up_softcap,
    float swiglu_alpha,
    float swiglu_limit) {
    float alpha = 1.0f;
    float sig_in = gate;
    if (act_kind == static_cast<int>(MoeActKind::SOFTCAPPED_SWIGLU)) {
        if (gate_softcap > 0.0f) {
            gate = gate_softcap * tanhf(gate / gate_softcap);
        }
        if (up_softcap > 0.0f) {
            up = up_softcap * tanhf(up / up_softcap);
        }
    } else if (act_kind == static_cast<int>(MoeActKind::CLAMPED_SWIGLU)) {
        gate = fminf(gate, swiglu_limit);
        sig_in = gate;
        up = fminf(fmaxf(up, -swiglu_limit), swiglu_limit) + 1.0f;
        alpha = swiglu_alpha;
    }
    const float z = alpha * sig_in;
    const float sig = (z < -88.0f) ? 0.0f : (1.0f / (1.0f + expf(-z)));
    return (gate * sig) * up;
}

__device__ __forceinline__ int64_t load_topk_id_rt(const void* ptr, int64_t idx, bool ids_i64) {
    if (ids_i64) {
        return __ldg(static_cast<const int64_t*>(ptr) + idx);
    }
    return static_cast<int64_t>(__ldg(static_cast<const int32_t*>(ptr) + idx));
}

__device__ __forceinline__ float load_topk_weight_rt(const void* ptr, int64_t idx, int wt_type) {
    return load_typed_elem_f32(ptr, wt_type, static_cast<size_t>(idx));
}

__device__ __forceinline__ float dot16_e2m1_hfma2_unscaled(
    uint32_t p_lo,
    uint32_t p_hi,
    const uint4& x_lo,
    const uint4& x_hi) {
    uint32_t w0 = unpack_e2m1x2_to_half2_bits(p_lo & 0xFFu);
    uint32_t w1 = unpack_e2m1x2_to_half2_bits((p_lo >> 8) & 0xFFu);
    uint32_t w2 = unpack_e2m1x2_to_half2_bits((p_lo >> 16) & 0xFFu);
    uint32_t w3 = unpack_e2m1x2_to_half2_bits((p_lo >> 24) & 0xFFu);
    __half2 acc0 = __hmul2(*reinterpret_cast<const __half2*>(&w0), *reinterpret_cast<const __half2*>(&x_lo.x));
    __half2 acc1 = __hmul2(*reinterpret_cast<const __half2*>(&w1), *reinterpret_cast<const __half2*>(&x_lo.y));
    acc0 = __hfma2(*reinterpret_cast<const __half2*>(&w2), *reinterpret_cast<const __half2*>(&x_lo.z), acc0);
    acc1 = __hfma2(*reinterpret_cast<const __half2*>(&w3), *reinterpret_cast<const __half2*>(&x_lo.w), acc1);

    uint32_t w4 = unpack_e2m1x2_to_half2_bits(p_hi & 0xFFu);
    uint32_t w5 = unpack_e2m1x2_to_half2_bits((p_hi >> 8) & 0xFFu);
    uint32_t w6 = unpack_e2m1x2_to_half2_bits((p_hi >> 16) & 0xFFu);
    uint32_t w7 = unpack_e2m1x2_to_half2_bits((p_hi >> 24) & 0xFFu);
    acc0 = __hfma2(*reinterpret_cast<const __half2*>(&w4), *reinterpret_cast<const __half2*>(&x_hi.x), acc0);
    acc1 = __hfma2(*reinterpret_cast<const __half2*>(&w5), *reinterpret_cast<const __half2*>(&x_hi.y), acc1);
    acc0 = __hfma2(*reinterpret_cast<const __half2*>(&w6), *reinterpret_cast<const __half2*>(&x_hi.z), acc0);
    acc1 = __hfma2(*reinterpret_cast<const __half2*>(&w7), *reinterpret_cast<const __half2*>(&x_hi.w), acc1);

    __half2 sum2 = __hadd2(acc0, acc1);
    return __low2float(sum2) + __high2float(sum2);
}

template <bool IS_NVFP4>
__device__ __forceinline__ void accum_pair_dot32_hfma2(
    const uint4& wg,
    const uint4& wu,
    const uint8_t* S_e,
    int row_gate,
    int row_up,
    int k_elem,
    int K,
    int scale_stride,
    bool aligned_s_u16,
    const uint32_t* smem_xh2_ptr,
    const float* smem_sx_ptr,
    float& acc_gate,
    float& acc_up) {
    const uint4 x0 = *reinterpret_cast<const uint4*>(smem_xh2_ptr);
    const uint4 x1 = *reinterpret_cast<const uint4*>(smem_xh2_ptr + 4);
    const uint4 x2 = *reinterpret_cast<const uint4*>(smem_xh2_ptr + 8);
    const uint4 x3 = *reinterpret_cast<const uint4*>(smem_xh2_ptr + 12);
    const float sx0 = smem_sx_ptr[0];
    const float sx1 = smem_sx_ptr[1];

    const float dg0 = dot16_e2m1_hfma2_unscaled(wg.x, wg.y, x0, x1) * sx0;
    const float dg1 = dot16_e2m1_hfma2_unscaled(wg.z, wg.w, x2, x3) * sx1;
    const float du0 = dot16_e2m1_hfma2_unscaled(wu.x, wu.y, x0, x1) * sx0;
    const float du1 = dot16_e2m1_hfma2_unscaled(wu.z, wu.w, x2, x3) * sx1;

    if constexpr (IS_NVFP4) {
        const int sb_idx = k_elem >> 4;
        const int max_sb = (K + 15) >> 4;
        const uint8_t* sp_g = S_e + static_cast<size_t>(row_gate) * scale_stride;
        const uint8_t* sp_u = S_e + static_cast<size_t>(row_up) * scale_stride;
        uint8_t sg0 = 0u, sg1 = 0u, su0 = 0u, su1 = 0u;
        if (aligned_s_u16 && (sb_idx + 1 < max_sb)) {
            uint16_t rg16 = __ldg(reinterpret_cast<const uint16_t*>(sp_g + sb_idx));
            uint16_t ru16 = __ldg(reinterpret_cast<const uint16_t*>(sp_u + sb_idx));
            sg0 = static_cast<uint8_t>(rg16 & 0xFFu);
            sg1 = static_cast<uint8_t>(rg16 >> 8);
            su0 = static_cast<uint8_t>(ru16 & 0xFFu);
            su1 = static_cast<uint8_t>(ru16 >> 8);
        } else {
            if (sb_idx < max_sb) {
                sg0 = __ldg(sp_g + sb_idx);
                su0 = __ldg(sp_u + sb_idx);
            }
            if (sb_idx + 1 < max_sb) {
                sg1 = __ldg(sp_g + sb_idx + 1);
                su1 = __ldg(sp_u + sb_idx + 1);
            }
        }
        acc_gate = fmaf(dg0, e4m3fn_to_f32(sg0), fmaf(dg1, e4m3fn_to_f32(sg1), acc_gate));
        acc_up = fmaf(du0, e4m3fn_to_f32(su0), fmaf(du1, e4m3fn_to_f32(su1), acc_up));
    } else {
        const int sb_idx = k_elem >> 5;
        const int max_sb = (K + 31) >> 5;
        uint8_t sg0 = (sb_idx < max_sb) ? __ldg(S_e + static_cast<size_t>(row_gate) * scale_stride + sb_idx) : 0u;
        uint8_t su0 = (sb_idx < max_sb) ? __ldg(S_e + static_cast<size_t>(row_up) * scale_stride + sb_idx) : 0u;
        acc_gate = fmaf(dg0 + dg1, e8m0_to_f32(sg0), acc_gate);
        acc_up = fmaf(du0 + du1, e8m0_to_f32(su0), acc_up);
    }
}

template <bool IS_NVFP4>
__device__ __forceinline__ float eval_row_dot32_hfma2(
    const uint4& w_q,
    const uint8_t* S_e,
    int row,
    int k_elem,
    int K,
    int scale_stride,
    bool aligned_s_u16,
    const uint32_t* smem_xh2_ptr,
    const float* smem_sx_ptr) {
    const uint4 x0 = *reinterpret_cast<const uint4*>(smem_xh2_ptr);
    const uint4 x1 = *reinterpret_cast<const uint4*>(smem_xh2_ptr + 4);
    const uint4 x2 = *reinterpret_cast<const uint4*>(smem_xh2_ptr + 8);
    const uint4 x3 = *reinterpret_cast<const uint4*>(smem_xh2_ptr + 12);
    const float d0 = dot16_e2m1_hfma2_unscaled(w_q.x, w_q.y, x0, x1) * smem_sx_ptr[0];
    const float d1 = dot16_e2m1_hfma2_unscaled(w_q.z, w_q.w, x2, x3) * smem_sx_ptr[1];
    if constexpr (IS_NVFP4) {
        const int sb_idx = k_elem >> 4;
        const int max_sb = (K + 15) >> 4;
        const uint8_t* sp = S_e + static_cast<size_t>(row) * scale_stride;
        uint8_t s0 = 0u, s1 = 0u;
        if (aligned_s_u16 && (sb_idx + 1 < max_sb)) {
            uint16_t raw16 = __ldg(reinterpret_cast<const uint16_t*>(sp + sb_idx));
            s0 = static_cast<uint8_t>(raw16 & 0xFFu);
            s1 = static_cast<uint8_t>(raw16 >> 8);
        } else {
            if (sb_idx < max_sb) s0 = __ldg(sp + sb_idx);
            if (sb_idx + 1 < max_sb) s1 = __ldg(sp + sb_idx + 1);
        }
        return fmaf(d0, e4m3fn_to_f32(s0), d1 * e4m3fn_to_f32(s1));
    } else {
        const int sb_idx = k_elem >> 5;
        const int max_sb = (K + 31) >> 5;
        uint8_t s0 = (sb_idx < max_sb) ? __ldg(S_e + static_cast<size_t>(row) * scale_stride + sb_idx) : 0u;
        return (d0 + d1) * e8m0_to_f32(s0);
    }
}

static __global__ __launch_bounds__(256) void zero_f32_buffer_raw_kernel(
    float* __restrict__ buf,
    size_t count) {
    const size_t base = (static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x) * 4;
    if (base >= count) return;
    if (base + 4 <= count) {
        *reinterpret_cast<float4*>(buf + base) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    } else {
        for (size_t i = base; i < count; ++i) buf[i] = 0.0f;
    }
}

static __global__ __launch_bounds__(256) void zero_i32_buffer_raw_kernel(
    int32_t* __restrict__ buf,
    size_t count) {
    const size_t base = (static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x) * 4;
    if (base >= count) return;
    if (base + 4 <= count) {
        *reinterpret_cast<int4*>(buf + base) = make_int4(0, 0, 0, 0);
    } else {
        for (size_t i = base; i < count; ++i) buf[i] = 0;
    }
}

// ---------------------------------------------------------------------------
// Regime 1 (Decode GEMV): Kernel 1 — Fused W13 (Gate + Up + Bias) + Activation
// ---------------------------------------------------------------------------

template <bool IS_NVFP4, RawDtype ACT_T>
__global__ __launch_bounds__(128, 4) void sm75_moe_fp4_w13_act_decode_kernel(
    const void* __restrict__ X,
    const uint8_t* __restrict__ W13_fp4,
    const uint8_t* __restrict__ S13,
    const float* __restrict__ gs13_ptr,
    int gs13_stride,
    float gs13_val,
    const void* __restrict__ w13_bias,
    int w13_bias_dtype,
    const void* __restrict__ topk_ids,
    bool ids_i64,
    float* __restrict__ H_f32,
    int E,
    int M_total,
    int m_base,
    int top_k,
    int K,
    int N_inter,
    int K_packed,
    int scale_stride,
    bool aligned_x,
    bool aligned_w,
    bool aligned_s_u16,
    bool split_gate_up,
    int act_kind,
    float gate_softcap,
    float up_softcap,
    float swiglu_alpha,
    float swiglu_limit) {

    __shared__ uint32_t smem_xh2[2048];
    __shared__ float smem_sx[256];

    const int m = m_base + static_cast<int>(blockIdx.z);
    const int slot = static_cast<int>(blockIdx.y);
    if (m >= M_total) {
        return;
    }
    const int64_t e64 = load_topk_id_rt(topk_ids, static_cast<int64_t>(m) * top_k + slot, ids_i64);
    if (e64 < 0 || e64 >= E) {
        return;
    }
    const int e = static_cast<int>(e64);

    const int tid = threadIdx.x;
    const int subwarp_id = tid >> 3;
    const int sub_lane = tid & 7;
    const int n_inter_idx = static_cast<int>(blockIdx.x) * 16 + subwarp_id;
    const bool valid_n = (n_inter_idx < N_inter);

    const int N_w13 = 2 * N_inter;
    const uint8_t* W_e = W13_fp4 + static_cast<size_t>(e) * N_w13 * K_packed;
    const uint8_t* S_e = S13 + static_cast<size_t>(e) * N_w13 * scale_stride;
    const int row_gate = split_gate_up ? n_inter_idx : (n_inter_idx * 2);
    const int row_up = split_gate_up ? (N_inter + n_inter_idx) : (n_inter_idx * 2 + 1);

    float acc_gate = 0.0f;
    float acc_up = 0.0f;

    for (int k_chunk = 0; k_chunk < K; k_chunk += 4096) {
        const int chunk_len = min(4096, K - k_chunk);
        const int chunk_pad32 = ((chunk_len + 31) >> 5) << 5;
        for (int base = 0; base < chunk_pad32; base += 1024) {
            const int col = base + tid * 8;
            ActVec8F32 xv = (col < chunk_pad32)
                ? load_act_vec8_f32<ACT_T>(X, m, k_chunk + col, M_total, K, aligned_x)
                : ActVec8F32{};
            float m0 = fmaxf(fmaxf(fabsf(xv.v[0]), fabsf(xv.v[1])), fmaxf(fabsf(xv.v[2]), fabsf(xv.v[3])));
            float m1 = fmaxf(fmaxf(fabsf(xv.v[4]), fabsf(xv.v[5])), fmaxf(fabsf(xv.v[6]), fabsf(xv.v[7])));
            float amax = fmaxf(m0, m1);
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            if (col < chunk_pad32) {
                int shift = compute_hfma2_fp16_shift(amax);
                float inv_s = exp2_clamped(-shift);
                *reinterpret_cast<uint4*>(smem_xh2 + (col >> 1)) = pack_f32x8_to_half8(xv, inv_s);
                if ((tid & 1) == 0) {
                    smem_sx[col >> 4] = (amax > 0.0f) ? exp2_clamped(shift) : 0.0f;
                }
            }
        }
        __syncthreads();

        if (valid_n) {
            const uint8_t* wg_row = W_e + static_cast<size_t>(row_gate) * K_packed + (k_chunk >> 1);
            const uint8_t* wu_row = W_e + static_cast<size_t>(row_up) * K_packed + (k_chunk >> 1);
            const int aligned_len = aligned_w ? (chunk_len & ~31) : 0;
            int k_off = sub_lane * 32;
            for (; k_off + 256 < aligned_len; k_off += 512) {
                uint4 wg0 = __ldg(reinterpret_cast<const uint4*>(wg_row + (k_off >> 1)));
                uint4 wu0 = __ldg(reinterpret_cast<const uint4*>(wu_row + (k_off >> 1)));
                uint4 wg1 = __ldg(reinterpret_cast<const uint4*>(wg_row + ((k_off + 256) >> 1)));
                uint4 wu1 = __ldg(reinterpret_cast<const uint4*>(wu_row + ((k_off + 256) >> 1)));
                accum_pair_dot32_hfma2<IS_NVFP4>(
                    wg0, wu0, S_e, row_gate, row_up, k_chunk + k_off, K, scale_stride, aligned_s_u16,
                    smem_xh2 + (k_off >> 1), smem_sx + (k_off >> 4), acc_gate, acc_up);
                accum_pair_dot32_hfma2<IS_NVFP4>(
                    wg1, wu1, S_e, row_gate, row_up, k_chunk + k_off + 256, K, scale_stride, aligned_s_u16,
                    smem_xh2 + ((k_off + 256) >> 1), smem_sx + ((k_off + 256) >> 4), acc_gate, acc_up);
            }
            for (; k_off < aligned_len; k_off += 256) {
                uint4 wg0 = __ldg(reinterpret_cast<const uint4*>(wg_row + (k_off >> 1)));
                uint4 wu0 = __ldg(reinterpret_cast<const uint4*>(wu_row + (k_off >> 1)));
                accum_pair_dot32_hfma2<IS_NVFP4>(
                    wg0, wu0, S_e, row_gate, row_up, k_chunk + k_off, K, scale_stride, aligned_s_u16,
                    smem_xh2 + (k_off >> 1), smem_sx + (k_off >> 4), acc_gate, acc_up);
            }
            for (; k_off < chunk_len; k_off += 256) {
                uint4 wg0 = load_w_packed_u128(W_e, row_gate, k_chunk + k_off, N_w13, K, K_packed, false);
                uint4 wu0 = load_w_packed_u128(W_e, row_up,   k_chunk + k_off, N_w13, K, K_packed, false);
                accum_pair_dot32_hfma2<IS_NVFP4>(
                    wg0, wu0, S_e, row_gate, row_up, k_chunk + k_off, K, scale_stride, aligned_s_u16,
                    smem_xh2 + (k_off >> 1), smem_sx + (k_off >> 4), acc_gate, acc_up);
            }
        }

        if (k_chunk + 4096 < K) {
            __syncthreads();
        }
    }

    #pragma unroll
    for (int off = 4; off >= 1; off >>= 1) {
        acc_gate += __shfl_down_sync(0xffffffffu, acc_gate, off, 8);
        acc_up += __shfl_down_sync(0xffffffffu, acc_up, off, 8);
    }

    if (sub_lane == 0 && valid_n) {
        if constexpr (IS_NVFP4) {
            float gs = (gs13_ptr != nullptr) ? __ldg(gs13_ptr + static_cast<int64_t>(e) * gs13_stride) : gs13_val;
            acc_gate *= gs;
            acc_up *= gs;
        }
        if (w13_bias != nullptr) {
            const size_t b_base = static_cast<size_t>(e) * N_w13;
            acc_gate += load_typed_elem_f32(w13_bias, w13_bias_dtype, b_base + row_gate);
            acc_up += load_typed_elem_f32(w13_bias, w13_bias_dtype, b_base + row_up);
        }
        float h_val = apply_moe_act_f32(
            acc_gate, acc_up, act_kind, gate_softcap, up_softcap, swiglu_alpha, swiglu_limit);
        H_f32[(static_cast<size_t>(m) * top_k + slot) * N_inter + n_inter_idx] = h_val;
    }
}

// ---------------------------------------------------------------------------
// Regime 1 (Decode GEMV): Kernel 2 Option A & Option B (+ Optional W2 Bias)
// ---------------------------------------------------------------------------

template <bool IS_NVFP4>
__global__ __launch_bounds__(128, 4) void sm75_moe_fp4_w2_reduce_decode_opt_a_raw_kernel(
    const float* __restrict__ H_f32,
    const uint8_t* __restrict__ W2_fp4,
    const uint8_t* __restrict__ S2,
    const float* __restrict__ gs2_ptr,
    int gs2_stride,
    float gs2_val,
    const void* __restrict__ w2_bias,
    int w2_bias_dtype,
    bool apply_w2_bias,
    const void* __restrict__ topk_ids,
    bool ids_i64,
    const void* __restrict__ topk_weights,
    int wt_type,
    void* __restrict__ Out,
    RawDtype out_t,
    int E,
    int M_total,
    int m_base,
    int top_k,
    int K,
    int N_inter,
    int N_packed,
    int scale_stride,
    bool aligned_w,
    bool aligned_s_u16) {

    __shared__ uint32_t smem_hh2[2048];
    __shared__ float smem_sh[256];

    const int m = m_base + static_cast<int>(blockIdx.y);
    if (m >= M_total) {
        return;
    }

    const int tid = threadIdx.x;
    const int subwarp_id = tid >> 3;
    const int sub_lane = tid & 7;
    const int k_out_idx = static_cast<int>(blockIdx.x) * 16 + subwarp_id;
    const bool valid_k = (k_out_idx < K);

    float total_acc = 0.0f;
    float bias_acc = 0.0f;
    const bool aligned_h = ((N_inter % 8) == 0);

    for (int slot = 0; slot < top_k; ++slot) {
        const int64_t pair_idx = static_cast<int64_t>(m) * top_k + slot;
        const int64_t e64 = load_topk_id_rt(topk_ids, pair_idx, ids_i64);
        if (e64 >= 0 && e64 < E) {
            const int e = static_cast<int>(e64);
            const float wt = load_topk_weight_rt(topk_weights, pair_idx, wt_type);
            const float gs = IS_NVFP4
                ? ((gs2_ptr != nullptr) ? __ldg(gs2_ptr + static_cast<int64_t>(e) * gs2_stride) : gs2_val)
                : 1.0f;
            const float scale_slot = wt * gs;

            const uint8_t* W_e = W2_fp4 + static_cast<size_t>(e) * K * N_packed;
            const uint8_t* S_e = S2 + static_cast<size_t>(e) * K * scale_stride;

            float slot_acc = 0.0f;
            for (int n_chunk = 0; n_chunk < N_inter; n_chunk += 4096) {
                const int chunk_len = min(4096, N_inter - n_chunk);
                const int chunk_pad32 = ((chunk_len + 31) >> 5) << 5;
                for (int base = 0; base < chunk_pad32; base += 1024) {
                    const int col = base + tid * 8;
                    ActVec8F32 hv = (col < chunk_pad32)
                        ? load_act_vec8_f32<RawDtype::FP32>(
                            H_f32, static_cast<int>(pair_idx), n_chunk + col, M_total * top_k, N_inter, aligned_h)
                        : ActVec8F32{};
                    float m0 = fmaxf(fmaxf(fabsf(hv.v[0]), fabsf(hv.v[1])), fmaxf(fabsf(hv.v[2]), fabsf(hv.v[3])));
                    float m1 = fmaxf(fmaxf(fabsf(hv.v[4]), fabsf(hv.v[5])), fmaxf(fabsf(hv.v[6]), fabsf(hv.v[7])));
                    float amax = fmaxf(m0, m1);
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                    if (col < chunk_pad32) {
                        int shift = compute_hfma2_fp16_shift(amax);
                        float inv_s = exp2_clamped(-shift);
                        *reinterpret_cast<uint4*>(smem_hh2 + (col >> 1)) = pack_f32x8_to_half8(hv, inv_s);
                        if ((tid & 1) == 0) {
                            smem_sh[col >> 4] = (amax > 0.0f) ? exp2_clamped(shift) : 0.0f;
                        }
                    }
                }
                __syncthreads();

                if (valid_k) {
                    const uint8_t* wk_row = W_e + static_cast<size_t>(k_out_idx) * N_packed + (n_chunk >> 1);
                    const int aligned_len = aligned_w ? (chunk_len & ~31) : 0;
                    int n_off = sub_lane * 32;
                    for (; n_off + 768 < aligned_len; n_off += 1024) {
                        uint4 w0 = __ldg(reinterpret_cast<const uint4*>(wk_row + (n_off >> 1)));
                        uint4 w1 = __ldg(reinterpret_cast<const uint4*>(wk_row + ((n_off + 256) >> 1)));
                        uint4 w2 = __ldg(reinterpret_cast<const uint4*>(wk_row + ((n_off + 512) >> 1)));
                        uint4 w3 = __ldg(reinterpret_cast<const uint4*>(wk_row + ((n_off + 768) >> 1)));
                        slot_acc += eval_row_dot32_hfma2<IS_NVFP4>(w0, S_e, k_out_idx, n_chunk + n_off,       N_inter, scale_stride, aligned_s_u16, smem_hh2 + (n_off >> 1),       smem_sh + (n_off >> 4));
                        slot_acc += eval_row_dot32_hfma2<IS_NVFP4>(w1, S_e, k_out_idx, n_chunk + n_off + 256, N_inter, scale_stride, aligned_s_u16, smem_hh2 + ((n_off + 256) >> 1), smem_sh + ((n_off + 256) >> 4));
                        slot_acc += eval_row_dot32_hfma2<IS_NVFP4>(w2, S_e, k_out_idx, n_chunk + n_off + 512, N_inter, scale_stride, aligned_s_u16, smem_hh2 + ((n_off + 512) >> 1), smem_sh + ((n_off + 512) >> 4));
                        slot_acc += eval_row_dot32_hfma2<IS_NVFP4>(w3, S_e, k_out_idx, n_chunk + n_off + 768, N_inter, scale_stride, aligned_s_u16, smem_hh2 + ((n_off + 768) >> 1), smem_sh + ((n_off + 768) >> 4));
                    }
                    for (; n_off < aligned_len; n_off += 256) {
                        uint4 w0 = __ldg(reinterpret_cast<const uint4*>(wk_row + (n_off >> 1)));
                        slot_acc += eval_row_dot32_hfma2<IS_NVFP4>(w0, S_e, k_out_idx, n_chunk + n_off, N_inter, scale_stride, aligned_s_u16, smem_hh2 + (n_off >> 1), smem_sh + (n_off >> 4));
                    }
                    for (; n_off < chunk_len; n_off += 256) {
                        uint4 w0 = load_w_packed_u128(W_e, k_out_idx, n_chunk + n_off, K, N_inter, N_packed, false);
                        slot_acc += eval_row_dot32_hfma2<IS_NVFP4>(w0, S_e, k_out_idx, n_chunk + n_off, N_inter, scale_stride, aligned_s_u16, smem_hh2 + (n_off >> 1), smem_sh + (n_off >> 4));
                    }
                }
                __syncthreads();
            }
            total_acc = fmaf(slot_acc, scale_slot, total_acc);
            if (sub_lane == 0 && valid_k && apply_w2_bias && w2_bias != nullptr) {
                float b_val = load_typed_elem_f32(w2_bias, w2_bias_dtype, static_cast<size_t>(e) * K + k_out_idx);
                bias_acc = fmaf(b_val, wt, bias_acc);
            }
        }
    }

    #pragma unroll
    for (int off = 4; off >= 1; off >>= 1) {
        total_acc += __shfl_down_sync(0xffffffffu, total_acc, off, 8);
    }

    if (sub_lane == 0 && valid_k) {
        total_acc += bias_acc;
        const size_t out_idx = static_cast<size_t>(m) * K + k_out_idx;
        if (out_t == RawDtype::FP32) {
            static_cast<float*>(Out)[out_idx] = total_acc;
        } else if (out_t == RawDtype::FP16) {
            static_cast<half*>(Out)[out_idx] = __float2half_rn(total_acc);
        } else {
            static_cast<__nv_bfloat16*>(Out)[out_idx] = __float2bfloat16_rn(total_acc);
        }
    }
}

template <bool IS_NVFP4, bool USE_ATOMIC>
__global__ __launch_bounds__(128, 4) void sm75_moe_fp4_w2_reduce_decode_opt_b_raw_kernel(
    const float* __restrict__ H_f32,
    const uint8_t* __restrict__ W2_fp4,
    const uint8_t* __restrict__ S2,
    const float* __restrict__ gs2_ptr,
    int gs2_stride,
    float gs2_val,
    const void* __restrict__ w2_bias,
    int w2_bias_dtype,
    bool apply_w2_bias,
    const void* __restrict__ topk_ids,
    bool ids_i64,
    const void* __restrict__ topk_weights,
    int wt_type,
    float* __restrict__ Out_or_Partial,
    int E,
    int M_total,
    int m_base,
    int top_k,
    int K,
    int N_inter,
    int N_packed,
    int scale_stride,
    bool aligned_w,
    bool aligned_s_u16) {

    __shared__ uint32_t smem_hh2[2048];
    __shared__ float smem_sh[256];

    const int m = m_base + static_cast<int>(blockIdx.z);
    const int slot = static_cast<int>(blockIdx.y);
    if (m >= M_total) {
        return;
    }
    const int64_t pair_idx = static_cast<int64_t>(m) * top_k + slot;
    const int64_t e64 = load_topk_id_rt(topk_ids, pair_idx, ids_i64);
    if (e64 < 0 || e64 >= E) {
        return;
    }
    const int e = static_cast<int>(e64);
    const float wt = load_topk_weight_rt(topk_weights, pair_idx, wt_type);
    const float gs = IS_NVFP4
        ? ((gs2_ptr != nullptr) ? __ldg(gs2_ptr + static_cast<int64_t>(e) * gs2_stride) : gs2_val)
        : 1.0f;

    const int tid = threadIdx.x;
    const int subwarp_id = tid >> 2;
    const int sub_lane = tid & 3;
    const int k_out_idx = static_cast<int>(blockIdx.x) * 32 + subwarp_id;
    const bool valid_k = (k_out_idx < K);

    const uint8_t* W_e = W2_fp4 + static_cast<size_t>(e) * K * N_packed;
    const uint8_t* S_e = S2 + static_cast<size_t>(e) * K * scale_stride;
    const bool aligned_h = ((N_inter % 8) == 0);

    float acc = 0.0f;
    for (int n_chunk = 0; n_chunk < N_inter; n_chunk += 4096) {
        const int chunk_len = min(4096, N_inter - n_chunk);
        const int chunk_pad32 = ((chunk_len + 31) >> 5) << 5;
        for (int base = 0; base < chunk_pad32; base += 1024) {
            const int col = base + tid * 8;
            ActVec8F32 hv = (col < chunk_pad32)
                ? load_act_vec8_f32<RawDtype::FP32>(
                    H_f32, static_cast<int>(pair_idx), n_chunk + col, M_total * top_k, N_inter, aligned_h)
                : ActVec8F32{};
            float m0 = fmaxf(fmaxf(fabsf(hv.v[0]), fabsf(hv.v[1])), fmaxf(fabsf(hv.v[2]), fabsf(hv.v[3])));
            float m1 = fmaxf(fmaxf(fabsf(hv.v[4]), fabsf(hv.v[5])), fmaxf(fabsf(hv.v[6]), fabsf(hv.v[7])));
            float amax = fmaxf(m0, m1);
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            if (col < chunk_pad32) {
                int shift = compute_hfma2_fp16_shift(amax);
                float inv_s = exp2_clamped(-shift);
                *reinterpret_cast<uint4*>(smem_hh2 + (col >> 1)) = pack_f32x8_to_half8(hv, inv_s);
                if ((tid & 1) == 0) {
                    smem_sh[col >> 4] = (amax > 0.0f) ? exp2_clamped(shift) : 0.0f;
                }
            }
        }
        __syncthreads();

        if (valid_k) {
            const uint8_t* wk_row = W_e + static_cast<size_t>(k_out_idx) * N_packed + (n_chunk >> 1);
            const int aligned_len = aligned_w ? (chunk_len & ~31) : 0;
            int n_off = sub_lane * 32;
            for (; n_off + 384 < aligned_len; n_off += 512) {
                uint4 w0 = __ldg(reinterpret_cast<const uint4*>(wk_row + (n_off >> 1)));
                uint4 w1 = __ldg(reinterpret_cast<const uint4*>(wk_row + ((n_off + 128) >> 1)));
                uint4 w2 = __ldg(reinterpret_cast<const uint4*>(wk_row + ((n_off + 256) >> 1)));
                uint4 w3 = __ldg(reinterpret_cast<const uint4*>(wk_row + ((n_off + 384) >> 1)));
                acc += eval_row_dot32_hfma2<IS_NVFP4>(w0, S_e, k_out_idx, n_chunk + n_off,       N_inter, scale_stride, aligned_s_u16, smem_hh2 + (n_off >> 1),       smem_sh + (n_off >> 4));
                acc += eval_row_dot32_hfma2<IS_NVFP4>(w1, S_e, k_out_idx, n_chunk + n_off + 128, N_inter, scale_stride, aligned_s_u16, smem_hh2 + ((n_off + 128) >> 1), smem_sh + ((n_off + 128) >> 4));
                acc += eval_row_dot32_hfma2<IS_NVFP4>(w2, S_e, k_out_idx, n_chunk + n_off + 256, N_inter, scale_stride, aligned_s_u16, smem_hh2 + ((n_off + 256) >> 1), smem_sh + ((n_off + 256) >> 4));
                acc += eval_row_dot32_hfma2<IS_NVFP4>(w3, S_e, k_out_idx, n_chunk + n_off + 384, N_inter, scale_stride, aligned_s_u16, smem_hh2 + ((n_off + 384) >> 1), smem_sh + ((n_off + 384) >> 4));
            }
            for (; n_off < aligned_len; n_off += 128) {
                uint4 w0 = __ldg(reinterpret_cast<const uint4*>(wk_row + (n_off >> 1)));
                acc += eval_row_dot32_hfma2<IS_NVFP4>(w0, S_e, k_out_idx, n_chunk + n_off, N_inter, scale_stride, aligned_s_u16, smem_hh2 + (n_off >> 1), smem_sh + (n_off >> 4));
            }
            for (; n_off < chunk_len; n_off += 128) {
                uint4 w0 = load_w_packed_u128(W_e, k_out_idx, n_chunk + n_off, K, N_inter, N_packed, false);
                acc += eval_row_dot32_hfma2<IS_NVFP4>(w0, S_e, k_out_idx, n_chunk + n_off, N_inter, scale_stride, aligned_s_u16, smem_hh2 + (n_off >> 1), smem_sh + (n_off >> 4));
            }
        }
        if (n_chunk + 4096 < N_inter) {
            __syncthreads();
        }
    }

    #pragma unroll
    for (int off = 2; off >= 1; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off, 4);
    }

    if (sub_lane == 0 && valid_k) {
        float dot_val = acc * gs;
        if (apply_w2_bias && w2_bias != nullptr) {
            dot_val += load_typed_elem_f32(w2_bias, w2_bias_dtype, static_cast<size_t>(e) * K + k_out_idx);
        }
        float val = dot_val * wt;
        if constexpr (USE_ATOMIC) {
            atomicAdd(Out_or_Partial + static_cast<size_t>(m) * K + k_out_idx, val);
        } else {
            Out_or_Partial[(static_cast<size_t>(slot) * M_total + m) * K + k_out_idx] = val;
        }
    }
}

static __global__ __launch_bounds__(256) void reduce_topk_partial_to_out_raw_kernel(
    const float* __restrict__ partial,
    const void* __restrict__ topk_ids,
    bool ids_i64,
    void* __restrict__ Out,
    RawDtype out_t,
    int E,
    int M,
    int top_k,
    int K) {
    const size_t total = static_cast<size_t>(M) * K;
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int m = static_cast<int>(idx / K);
    const size_t mk_stride = total;
    float sum = 0.0f;
    for (int slot = 0; slot < top_k; ++slot) {
        int64_t e64 = load_topk_id_rt(topk_ids, static_cast<int64_t>(m) * top_k + slot, ids_i64);
        if (e64 >= 0 && e64 < E) {
            sum += __ldg(partial + static_cast<size_t>(slot) * mk_stride + idx);
        }
    }
    if (out_t == RawDtype::FP32) {
        static_cast<float*>(Out)[idx] = sum;
    } else if (out_t == RawDtype::FP16) {
        static_cast<half*>(Out)[idx] = __float2half_rn(sum);
    } else {
        static_cast<__nv_bfloat16*>(Out)[idx] = __float2bfloat16_rn(sum);
    }
}

static __global__ __launch_bounds__(256) void cast_f32_to_out_raw_kernel(
    const float* __restrict__ src,
    void* __restrict__ dst,
    RawDtype out_t,
    int64_t total_elems) {
    const int64_t base = (static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x) * 4;
    if (base >= total_elems) {
        return;
    }
    if (base + 4 <= total_elems) {
        float4 v = __ldg(reinterpret_cast<const float4*>(src + base));
        if (out_t == RawDtype::FP16) {
            __half2 h0 = __floats2half2_rn(v.x, v.y);
            __half2 h1 = __floats2half2_rn(v.z, v.w);
            uint2 u = make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
            *reinterpret_cast<uint2*>(static_cast<half*>(dst) + base) = u;
        } else {
            __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x, v.y);
            __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z, v.w);
            uint2 u = make_uint2(*reinterpret_cast<uint32_t*>(&b0), *reinterpret_cast<uint32_t*>(&b1));
            *reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(dst) + base) = u;
        }
    } else {
        for (int i = 0; i < 4 && (base + i) < total_elems; ++i) {
            float fv = __ldg(src + base + i);
            if (out_t == RawDtype::FP16) {
                static_cast<half*>(dst)[base + i] = __float2half_rn(fv);
            } else {
                static_cast<__nv_bfloat16*>(dst)[base + i] = __float2bfloat16_rn(fv);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Regime 2: Zero-Sync Device-Side Expert Bucketing & Tile Schedule
// ---------------------------------------------------------------------------

static __global__ __launch_bounds__(512) void moe_build_schedule_smem_raw_kernel(
    const void* __restrict__ topk_ids,
    bool ids_i64,
    const void* __restrict__ topk_weights,
    int wt_type,
    int32_t* __restrict__ tile_expert,
    int32_t* __restrict__ tile_valid_rows,
    int32_t* __restrict__ num_active_tiles,
    int32_t* __restrict__ padded_token,
    int32_t* __restrict__ padded_dest,
    float* __restrict__ padded_weight,
    int M,
    int top_k,
    int E,
    int BM,
    int max_m_tiles) {

    __shared__ int smem_count[2048];
    __shared__ int smem_base[2048];

    const int tid = threadIdx.x;
    for (int e = tid; e < E; e += 512) {
        smem_count[e] = 0;
    }
    __syncthreads();

    const int64_t P = static_cast<int64_t>(M) * top_k;
    for (int64_t idx = tid; idx < P; idx += 512) {
        int64_t e64 = load_topk_id_rt(topk_ids, idx, ids_i64);
        if (e64 >= 0 && e64 < E) {
            atomicAdd(&smem_count[static_cast<int>(e64)], 1);
        }
    }
    __syncthreads();

    if (tid < 32) {
        int running_tiles = 0;
        for (int base = 0; base < E; base += 32) {
            int e = base + tid;
            int cnt = (e < E) ? smem_count[e] : 0;
            int t_cnt = (cnt + BM - 1) / BM;
            int scan = t_cnt;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                int n = __shfl_up_sync(0xffffffffu, scan, off);
                if (tid >= off) scan += n;
            }
            int tile_start = running_tiles + scan - t_cnt;
            if (e < E) {
                smem_base[e] = tile_start * BM;
            }
            running_tiles += __shfl_sync(0xffffffffu, scan, 31);
        }
        if (tid == 0) {
            *num_active_tiles = running_tiles;
        }
    }
    __syncthreads();

    const int active_tiles = *num_active_tiles;
    for (int e = tid; e < E; e += 512) {
        int cnt = smem_count[e];
        if (cnt > 0) {
            int tile_start = smem_base[e] / BM;
            int t_cnt = (cnt + BM - 1) / BM;
            for (int lt = 0; lt < t_cnt; ++lt) {
                int t = tile_start + lt;
                int valid = min(BM, cnt - lt * BM);
                tile_expert[t] = e;
                tile_valid_rows[t] = valid;
                if (valid < BM) {
                    int64_t row_base = static_cast<int64_t>(t) * BM;
                    for (int r = valid; r < BM; ++r) {
                        padded_token[row_base + r] = -1;
                        if (padded_dest != nullptr) {
                            padded_dest[row_base + r] = -1;
                        }
                        padded_weight[row_base + r] = 0.0f;
                    }
                }
            }
        }
    }
    for (int t = active_tiles + tid; t < max_m_tiles; t += 512) {
        tile_expert[t] = -1;
        tile_valid_rows[t] = 0;
    }
    __syncthreads();

    for (int64_t idx = tid; idx < P; idx += 512) {
        int64_t e64 = load_topk_id_rt(topk_ids, idx, ids_i64);
        if (e64 >= 0 && e64 < E) {
            int dst = atomicAdd(&smem_base[static_cast<int>(e64)], 1);
            int32_t tok = static_cast<int32_t>(idx / top_k);
            padded_token[dst] = tok;
            if (padded_dest != nullptr) {
                int32_t slot = static_cast<int32_t>(idx % top_k);
                padded_dest[dst] = slot * M + tok;
            }
            padded_weight[dst] = load_topk_weight_rt(topk_weights, idx, wt_type);
        }
    }
}

static __global__ __launch_bounds__(256) void moe_hist_global_raw_kernel(
    const void* __restrict__ topk_ids,
    bool ids_i64,
    int32_t* __restrict__ expert_counts,
    int64_t P,
    int E) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= P) return;
    int64_t e64 = load_topk_id_rt(topk_ids, idx, ids_i64);
    if (e64 >= 0 && e64 < E) {
        atomicAdd(&expert_counts[static_cast<int>(e64)], 1);
    }
}

static __global__ __launch_bounds__(512) void moe_scan_global_raw_kernel(
    const int32_t* __restrict__ expert_counts,
    int32_t* __restrict__ expert_cursors,
    int32_t* __restrict__ tile_expert,
    int32_t* __restrict__ tile_valid_rows,
    int32_t* __restrict__ num_active_tiles,
    int32_t* __restrict__ padded_token,
    int32_t* __restrict__ padded_dest,
    float* __restrict__ padded_weight,
    int E,
    int BM,
    int max_m_tiles) {
    const int tid = threadIdx.x;
    if (tid < 32) {
        int running_tiles = 0;
        for (int base = 0; base < E; base += 32) {
            int e = base + tid;
            int cnt = (e < E) ? expert_counts[e] : 0;
            int t_cnt = (cnt + BM - 1) / BM;
            int scan = t_cnt;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                int n = __shfl_up_sync(0xffffffffu, scan, off);
                if (tid >= off) scan += n;
            }
            int tile_start = running_tiles + scan - t_cnt;
            if (e < E) {
                expert_cursors[e] = tile_start * BM;
            }
            running_tiles += __shfl_sync(0xffffffffu, scan, 31);
        }
        if (tid == 0) {
            *num_active_tiles = running_tiles;
        }
    }
    __syncthreads();

    const int active_tiles = *num_active_tiles;
    for (int e = tid; e < E; e += 512) {
        int cnt = expert_counts[e];
        if (cnt > 0) {
            int tile_start = expert_cursors[e] / BM;
            int t_cnt = (cnt + BM - 1) / BM;
            for (int lt = 0; lt < t_cnt; ++lt) {
                int t = tile_start + lt;
                int valid = min(BM, cnt - lt * BM);
                tile_expert[t] = e;
                tile_valid_rows[t] = valid;
                if (valid < BM) {
                    int64_t row_base = static_cast<int64_t>(t) * BM;
                    for (int r = valid; r < BM; ++r) {
                        padded_token[row_base + r] = -1;
                        if (padded_dest != nullptr) {
                            padded_dest[row_base + r] = -1;
                        }
                        padded_weight[row_base + r] = 0.0f;
                    }
                }
            }
        }
    }
    for (int t = active_tiles + tid; t < max_m_tiles; t += 512) {
        tile_expert[t] = -1;
        tile_valid_rows[t] = 0;
    }
}

static __global__ __launch_bounds__(256) void moe_scatter_global_raw_kernel(
    const void* __restrict__ topk_ids,
    bool ids_i64,
    const void* __restrict__ topk_weights,
    int wt_type,
    int32_t* __restrict__ expert_cursors,
    int32_t* __restrict__ padded_token,
    int32_t* __restrict__ padded_dest,
    float* __restrict__ padded_weight,
    int64_t P,
    int M,
    int top_k,
    int E) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= P) return;
    int64_t e64 = load_topk_id_rt(topk_ids, idx, ids_i64);
    if (e64 >= 0 && e64 < E) {
        int dst = atomicAdd(&expert_cursors[static_cast<int>(e64)], 1);
        int32_t tok = static_cast<int32_t>(idx / top_k);
        padded_token[dst] = tok;
        if (padded_dest != nullptr) {
            int32_t slot = static_cast<int32_t>(idx % top_k);
            padded_dest[dst] = slot * M + tok;
        }
        padded_weight[dst] = load_topk_weight_rt(topk_weights, idx, wt_type);
    }
}

// ---------------------------------------------------------------------------
// Regime 2 ("hmma"): Grouped Tensor Core MoE Kernels (+ Epilogue Bias)
// ---------------------------------------------------------------------------

template <int BM, bool IS_NVFP4, RawDtype ACT_T, bool IS_W13>
__global__ __launch_bounds__(128, 2) void sm75_moe_hmma_small_kernel(
    const void* __restrict__ A,
    const uint8_t* __restrict__ W_fp4,
    const uint8_t* __restrict__ scale_W,
    const float* __restrict__ gs_ptr,
    int gs_stride,
    float gs_val,
    const void* __restrict__ w_bias,
    int w_bias_dtype,
    bool apply_w_bias,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_valid_rows,
    const int32_t* __restrict__ num_active_tiles,
    const int32_t* __restrict__ padded_token,
    const float* __restrict__ padded_weight,
    void* __restrict__ Out,
    bool atomic_out,
    int M_src,
    int N_logical,
    int K,
    int K_packed,
    int scale_stride,
    int max_m_tiles,
    int grid_n,
    bool aligned_a,
    bool aligned_w,
    bool split_gate_up,
    int act_kind,
    float gate_softcap,
    float up_softcap,
    float swiglu_alpha,
    float swiglu_limit) {

    static_assert(BM == 16 || BM == 32);
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr int M_TILES = BM / 16;
    constexpr int A_PASSES = (BM * BK) / (128 * 8);
    constexpr int SCALE_BLOCKS = IS_NVFP4 ? 4 : 2;

    const int pid = static_cast<int>(blockIdx.x);
    constexpr int GROUP_M = 4;
    const int num_pid_in_group = GROUP_M * grid_n;
    const int group_id_cta = pid / num_pid_in_group;
    const int first_pid_m = group_id_cta * GROUP_M;
    const int group_size_m = min(max_m_tiles - first_pid_m, GROUP_M);
    const int m_tile = first_pid_m + (pid % group_size_m);
    const int cta_n = ((pid % num_pid_in_group) / group_size_m) * BN;

    if (m_tile >= __ldg(num_active_tiles)) {
        return;
    }
    const int e = __ldg(tile_expert + m_tile);
    if (e < 0) {
        return;
    }
    const int valid_m = __ldg(tile_valid_rows + m_tile);

    extern __shared__ char smem_raw[];
    half* smem_A = reinterpret_cast<half*>(smem_raw);
    half* smem_B = smem_A + 2 * BM * BK;
    float* smem_sB = reinterpret_cast<float*>(smem_B + 2 * BN * BK);
    float* smem_sA = smem_sB + 2 * SCALE_BLOCKS * BN;
    int32_t* smem_tok = reinterpret_cast<int32_t*>(smem_sA + 2 * SCALE_BLOCKS * BM);
    float* smem_wt = reinterpret_cast<float*>(smem_tok + BM);

    const int tid = threadIdx.x;
    if (tid < BM) {
        int64_t pr = static_cast<int64_t>(m_tile) * BM + tid;
        smem_tok[tid] = (tid < valid_m) ? __ldg(padded_token + pr) : -1;
        if constexpr (!IS_W13) {
            smem_wt[tid] = (tid < valid_m) ? __ldg(padded_weight + pr) : 0.0f;
        }
    }
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_n = warp_id * 16;

    const int N_w = IS_W13 ? (2 * N_logical) : N_logical;
    const uint8_t* W_e = W_fp4 + static_cast<size_t>(e) * N_w * K_packed;
    const uint8_t* S_e = scale_W + static_cast<size_t>(e) * N_w * scale_stride;
    const float g_scale = IS_NVFP4
        ? ((gs_ptr != nullptr) ? __ldg(gs_ptr + static_cast<int64_t>(e) * gs_stride) : gs_val)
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

    const int col_a = (tid & 7) * 8;
    const int half_k_a = (tid >> 2) & 1;
    const int col_a_in32 = (tid & 3) * 8;
    const int sub32_b = tid & 1;
    const int col_b = sub32_b * 32;
    const int row_b = tid >> 1;

    const int num_k_tiles = (K + BK - 1) / BK;
    RawAct8<ACT_T> ldg_a_raw[A_PASSES];
    uint4 ldg_b_packed;
    uint16_t ldg_sb_raw;

    auto issue_loads = [&](int kt) {
        const int k_base = kt * BK;
        #pragma unroll
        for (int p = 0; p < A_PASSES; ++p) {
            int row_a = p * 16 + (tid >> 3);
            int src_row_a = IS_W13
                ? smem_tok[row_a]
                : ((row_a < valid_m) ? (m_tile * BM + row_a) : M_src);
            int safe_row_a = (src_row_a >= 0) ? src_row_a : M_src;
            ldg_a_raw[p] = load_raw_act8<ACT_T>(A, safe_row_a, k_base + col_a, M_src, K, aligned_a);
        }

        bool b_valid;
        int w_row;
        if constexpr (IS_W13) {
            int n_pair = (cta_n >> 1) + (row_b >> 1);
            b_valid = (n_pair < N_logical);
            w_row = split_gate_up
                ? ((row_b & 1) ? (N_logical + n_pair) : n_pair)
                : (n_pair * 2 + (row_b & 1));
        } else {
            w_row = cta_n + row_b;
            b_valid = (w_row < N_logical);
        }
        const int safe_w_row = b_valid ? w_row : N_w;
        ldg_b_packed = load_w_packed_u128(W_e, safe_w_row, k_base + col_b, N_w, K, K_packed, aligned_w);
        if (b_valid) {
            if constexpr (IS_NVFP4) {
                int sb_idx0 = kt * 4 + sub32_b * 2;
                int max_sb = (K + 15) / 16;
                const uint8_t* sp = S_e + static_cast<size_t>(w_row) * scale_stride;
                uint8_t s0 = (sb_idx0 < max_sb) ? __ldg(sp + sb_idx0) : 0u;
                uint8_t s1 = (sb_idx0 + 1 < max_sb) ? __ldg(sp + sb_idx0 + 1) : 0u;
                ldg_sb_raw = static_cast<uint16_t>(s0) | (static_cast<uint16_t>(s1) << 8);
            } else {
                int sb_idx = kt * 2 + sub32_b;
                int max_sb = (K + 31) / 32;
                ldg_sb_raw = (sb_idx < max_sb)
                    ? static_cast<uint16_t>(__ldg(S_e + static_cast<size_t>(w_row) * scale_stride + sb_idx))
                    : 0u;
            }
        } else {
            ldg_sb_raw = 0u;
        }
    };

    auto commit_stage = [&](int stage) {
        half* sA_stage = smem_A + stage * BM * BK;
        half* sB_stage = smem_B + stage * BN * BK;
        float* scB_ptr = smem_sB + stage * SCALE_BLOCKS * BN;
        float* scA_ptr = smem_sA + stage * SCALE_BLOCKS * BM;

        #pragma unroll
        for (int p = 0; p < A_PASSES; ++p) {
            int row_a = p * 16 + (tid >> 3);
            half* sA_hk = sA_stage + half_k_a * BM * 32;
            int swiz_a = swiz32_b16_offset(row_a, col_a_in32);
            if constexpr (ACT_T == RawDtype::FP16) {
                *reinterpret_cast<uint4*>(sA_hk + swiz_a) = ldg_a_raw[p].u;
            } else {
                ActVec8F32 vf = decode_raw_act8<ACT_T>(ldg_a_raw[p]);
                float m0 = fmaxf(fmaxf(fabsf(vf.v[0]), fabsf(vf.v[1])), fmaxf(fabsf(vf.v[2]), fabsf(vf.v[3])));
                float m1 = fmaxf(fmaxf(fabsf(vf.v[4]), fabsf(vf.v[5])), fmaxf(fabsf(vf.v[6]), fabsf(vf.v[7])));
                float m = fmaxf(m0, m1);
                m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
                if constexpr (IS_NVFP4) {
                    int sub16 = (tid >> 1) & 3;
                    int shift = compute_act_fp16_shift(m);
                    float inv_s = exp2_clamped(-shift);
                    *reinterpret_cast<uint4*>(sA_hk + swiz_a) = pack_f32x8_to_half8(vf, inv_s);
                    if ((tid & 1) == 0) {
                        scA_ptr[sub16 * BM + row_a] = (m > 0.0f) ? exp2_clamped(shift) : 0.0f;
                    }
                } else {
                    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
                    int shift = compute_act_fp16_shift(m);
                    float inv_s = exp2_clamped(-shift);
                    *reinterpret_cast<uint4*>(sA_hk + swiz_a) = pack_f32x8_to_half8(vf, inv_s);
                    if ((tid & 3) == 0) {
                        scA_ptr[half_k_a * BM + row_a] = (m > 0.0f) ? exp2_clamped(shift) : 0.0f;
                    }
                }
            }
        }

        half* sB_hk = sB_stage + sub32_b * BN * 32;
        *reinterpret_cast<uint4*>(sB_hk + swiz32_b16_offset(row_b, 0)) = unpack_e2m1x8_to_half8(ldg_b_packed.x);
        *reinterpret_cast<uint4*>(sB_hk + swiz32_b16_offset(row_b, 8)) = unpack_e2m1x8_to_half8(ldg_b_packed.y);
        *reinterpret_cast<uint4*>(sB_hk + swiz32_b16_offset(row_b, 16)) = unpack_e2m1x8_to_half8(ldg_b_packed.z);
        *reinterpret_cast<uint4*>(sB_hk + swiz32_b16_offset(row_b, 24)) = unpack_e2m1x8_to_half8(ldg_b_packed.w);

        if constexpr (IS_NVFP4) {
            scB_ptr[(sub32_b * 2 + 0) * BN + row_b] =
                e4m3fn_to_f32(static_cast<uint8_t>(ldg_sb_raw & 0xFFu)) * g_scale;
            scB_ptr[(sub32_b * 2 + 1) * BN + row_b] =
                e4m3fn_to_f32(static_cast<uint8_t>(ldg_sb_raw >> 8)) * g_scale;
        } else {
            bool b_in = IS_W13 ? (((cta_n >> 1) + (row_b >> 1)) < N_logical) : ((cta_n + row_b) < N_logical);
            scB_ptr[sub32_b * BN + row_b] =
                b_in ? e8m0_to_f32(static_cast<uint8_t>(ldg_sb_raw)) : 0.0f;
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

        const half* sA_stage = smem_A + cur_stage * BM * BK;
        const half* sB_stage = smem_B + cur_stage * BN * BK;
        const float* scB_cur = smem_sB + cur_stage * SCALE_BLOCKS * BN;
        const float* scA_cur = smem_sA + cur_stage * SCALE_BLOCKS * BM;

        #pragma unroll
        for (int hk = 0; hk < 2; ++hk) {
            const half* sA_cur = sA_stage + hk * BM * 32;
            const half* sB_cur = sB_stage + hk * BN * 32;

            if constexpr (IS_NVFP4) {
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int sb_blk = hk * 2 + sub;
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
                        float sa0 = (ACT_T == RawDtype::FP16) ? 1.0f : scA_cur[sb_blk * BM + mi * 16 + group_id];
                        float sa1 = (ACT_T == RawDtype::FP16) ? 1.0f : scA_cur[sb_blk * BM + mi * 16 + group_id + 8];
                        #pragma unroll
                        for (int ni = 0; ni < 2; ++ni) {
                            int col0 = warp_n + ni * 8 + tid_in_grp * 2;
                            float sb0 = scB_cur[sb_blk * BN + col0];
                            float sb1 = scB_cur[sb_blk * BN + col0 + 1];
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
                    float sa0 = (ACT_T == RawDtype::FP16) ? 1.0f : scA_cur[hk * BM + mi * 16 + group_id];
                    float sa1 = (ACT_T == RawDtype::FP16) ? 1.0f : scA_cur[hk * BM + mi * 16 + group_id + 8];
                    #pragma unroll
                    for (int ni = 0; ni < 2; ++ni) {
                        int col0 = warp_n + ni * 8 + tid_in_grp * 2;
                        float sb0 = scB_cur[hk * BN + col0];
                        float sb1 = scB_cur[hk * BN + col0 + 1];
                        acc[mi][ni][0] = fmaf(tmp[mi][ni][0] * sa0, sb0, acc[mi][ni][0]);
                        acc[mi][ni][1] = fmaf(tmp[mi][ni][1] * sa0, sb1, acc[mi][ni][1]);
                        acc[mi][ni][2] = fmaf(tmp[mi][ni][2] * sa1, sb0, acc[mi][ni][2]);
                        acc[mi][ni][3] = fmaf(tmp[mi][ni][3] * sa1, sb1, acc[mi][ni][3]);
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
    for (int ni = 0; ni < 2; ++ni) {
        const int out_c0 = cta_n + warp_n + ni * 8 + tid_in_grp * 2;
        if constexpr (IS_W13) {
            const int n_out = out_c0 >> 1;
            if (n_out < N_logical) {
                float bg = 0.0f, bu = 0.0f;
                if (w_bias != nullptr) {
                    const int rg = split_gate_up ? n_out : (n_out * 2);
                    const int ru = split_gate_up ? (N_logical + n_out) : (n_out * 2 + 1);
                    const size_t b_base = static_cast<size_t>(e) * (2 * N_logical);
                    bg = load_typed_elem_f32(w_bias, w_bias_dtype, b_base + rg);
                    bu = load_typed_elem_f32(w_bias, w_bias_dtype, b_base + ru);
                }
                __nv_bfloat16* h_ptr = static_cast<__nv_bfloat16*>(Out);
                #pragma unroll
                for (int mi = 0; mi < M_TILES; ++mi) {
                    const int r0 = mi * 16 + group_id;
                    const int r1 = r0 + 8;
                    if (r0 < valid_m) {
                        float hv0 = apply_moe_act_f32(
                            acc[mi][ni][0] + bg, acc[mi][ni][1] + bu,
                            act_kind, gate_softcap, up_softcap, swiglu_alpha, swiglu_limit);
                        h_ptr[static_cast<size_t>(m_tile * BM + r0) * N_logical + n_out] = __float2bfloat16_rn(hv0);
                    }
                    if (r1 < valid_m) {
                        float hv1 = apply_moe_act_f32(
                            acc[mi][ni][2] + bg, acc[mi][ni][3] + bu,
                            act_kind, gate_softcap, up_softcap, swiglu_alpha, swiglu_limit);
                        h_ptr[static_cast<size_t>(m_tile * BM + r1) * N_logical + n_out] = __float2bfloat16_rn(hv1);
                    }
                }
            }
        } else {
            float b0 = 0.0f, b1 = 0.0f;
            if (apply_w_bias && w_bias != nullptr) {
                const size_t b_base = static_cast<size_t>(e) * N_logical;
                if (out_c0 < N_logical) b0 = load_typed_elem_f32(w_bias, w_bias_dtype, b_base + out_c0);
                if (out_c0 + 1 < N_logical) b1 = load_typed_elem_f32(w_bias, w_bias_dtype, b_base + out_c0 + 1);
            }
            float* out_f32 = static_cast<float*>(Out);
            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) {
                const int r0 = mi * 16 + group_id;
                const int r1 = r0 + 8;
                int tok0 = smem_tok[r0];
                if (tok0 >= 0) {
                    float wt0 = smem_wt[r0];
                    float* row0 = out_f32 + static_cast<size_t>(tok0) * N_logical;
                    if (atomic_out) {
                        if (out_c0 < N_logical) atomicAdd(row0 + out_c0, (acc[mi][ni][0] + b0) * wt0);
                        if (out_c0 + 1 < N_logical) atomicAdd(row0 + out_c0 + 1, (acc[mi][ni][1] + b1) * wt0);
                    } else {
                        if (out_c0 < N_logical) row0[out_c0] = (acc[mi][ni][0] + b0) * wt0;
                        if (out_c0 + 1 < N_logical) row0[out_c0 + 1] = (acc[mi][ni][1] + b1) * wt0;
                    }
                }
                int tok1 = smem_tok[r1];
                if (tok1 >= 0) {
                    float wt1 = smem_wt[r1];
                    float* row1 = out_f32 + static_cast<size_t>(tok1) * N_logical;
                    if (atomic_out) {
                        if (out_c0 < N_logical) atomicAdd(row1 + out_c0, (acc[mi][ni][2] + b0) * wt1);
                        if (out_c0 + 1 < N_logical) atomicAdd(row1 + out_c0 + 1, (acc[mi][ni][3] + b1) * wt1);
                    } else {
                        if (out_c0 < N_logical) row1[out_c0] = (acc[mi][ni][2] + b0) * wt1;
                        if (out_c0 + 1 < N_logical) row1[out_c0 + 1] = (acc[mi][ni][3] + b1) * wt1;
                    }
                }
            }
        }
    }
}

template <bool IS_NVFP4, RawDtype ACT_T, bool IS_W13>
__global__ __launch_bounds__(256, 1) void sm75_moe_hmma_large_kernel(
    const void* __restrict__ A,
    const uint8_t* __restrict__ W_fp4,
    const uint8_t* __restrict__ scale_W,
    const float* __restrict__ gs_ptr,
    int gs_stride,
    float gs_val,
    const void* __restrict__ w_bias,
    int w_bias_dtype,
    bool apply_w_bias,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_valid_rows,
    const int32_t* __restrict__ num_active_tiles,
    const int32_t* __restrict__ padded_token,
    const float* __restrict__ padded_weight,
    void* __restrict__ Out,
    bool atomic_out,
    int M_src,
    int N_logical,
    int K,
    int K_packed,
    int scale_stride,
    int max_m_tiles,
    int grid_n,
    bool aligned_a,
    bool aligned_w,
    bool split_gate_up,
    int act_kind,
    float gate_softcap,
    float up_softcap,
    float swiglu_alpha,
    float swiglu_limit) {

    constexpr int BM = 64;
    constexpr int BN = 128;
    constexpr int WM = 32;
    constexpr int WN = 32;
    constexpr int THREADS = 256;
    constexpr int BK = 32;
    constexpr int WARPS_N = BN / WN;
    constexpr int M_TILES = WM / 16;
    constexpr int N_SUBGROUPS = WN / 16;
    constexpr int A_PASSES = (BM * BK) / (THREADS * 8);
    constexpr int B_PASSES = (BN * BK) / (THREADS * 16);
    constexpr int SCALE_BLOCKS = IS_NVFP4 ? 2 : 1;

    const int pid = static_cast<int>(blockIdx.x);
    constexpr int GROUP_M = 4;
    const int num_pid_in_group = GROUP_M * grid_n;
    const int group_id_cta = pid / num_pid_in_group;
    const int first_pid_m = group_id_cta * GROUP_M;
    const int group_size_m = min(max_m_tiles - first_pid_m, GROUP_M);
    const int m_tile = first_pid_m + (pid % group_size_m);
    const int cta_n = ((pid % num_pid_in_group) / group_size_m) * BN;

    if (m_tile >= __ldg(num_active_tiles)) {
        return;
    }
    const int e = __ldg(tile_expert + m_tile);
    if (e < 0) {
        return;
    }
    const int valid_m = __ldg(tile_valid_rows + m_tile);

    extern __shared__ char smem_raw[];
    half* smem_A = reinterpret_cast<half*>(smem_raw);
    half* smem_B = smem_A + 2 * BM * BK;
    float* smem_sB = reinterpret_cast<float*>(smem_B + 2 * BN * BK);
    float* smem_sA = smem_sB + 2 * SCALE_BLOCKS * BN;
    int32_t* smem_tok = reinterpret_cast<int32_t*>(smem_sA + 2 * SCALE_BLOCKS * BM);
    float* smem_wt = reinterpret_cast<float*>(smem_tok + BM);

    const int tid = threadIdx.x;
    if (tid < BM) {
        int64_t pr = static_cast<int64_t>(m_tile) * BM + tid;
        smem_tok[tid] = (tid < valid_m) ? __ldg(padded_token + pr) : -1;
        if constexpr (!IS_W13) {
            smem_wt[tid] = (tid < valid_m) ? __ldg(padded_weight + pr) : 0.0f;
        }
    }
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = (warp_id / WARPS_N) * WM;
    const int warp_n = (warp_id % WARPS_N) * WN;

    const int N_w = IS_W13 ? (2 * N_logical) : N_logical;
    const uint8_t* W_e = W_fp4 + static_cast<size_t>(e) * N_w * K_packed;
    const uint8_t* S_e = scale_W + static_cast<size_t>(e) * N_w * scale_stride;
    const float g_scale = IS_NVFP4
        ? ((gs_ptr != nullptr) ? __ldg(gs_ptr + static_cast<int64_t>(e) * gs_stride) : gs_val)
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
            int src_row_a = IS_W13
                ? smem_tok[row_a]
                : ((row_a < valid_m) ? (m_tile * BM + row_a) : M_src);
            int safe_row_a = (src_row_a >= 0) ? src_row_a : M_src;
            ldg_a_raw[p] = load_raw_act8<ACT_T>(A, safe_row_a, k_base + col_a, M_src, K, aligned_a);
        }

        const int sub16_b = tid & 1;
        const int col_b = sub16_b * 16;
        #pragma unroll
        for (int p = 0; p < B_PASSES; ++p) {
            int row_b = p * (THREADS / 2) + (tid >> 1);
            bool b_valid;
            int w_row;
            if constexpr (IS_W13) {
                int n_pair = (cta_n >> 1) + (row_b >> 1);
                b_valid = (n_pair < N_logical);
                w_row = split_gate_up
                    ? ((row_b & 1) ? (N_logical + n_pair) : n_pair)
                    : (n_pair * 2 + (row_b & 1));
            } else {
                w_row = cta_n + row_b;
                b_valid = (w_row < N_logical);
            }
            const int safe_w_row = b_valid ? w_row : N_w;
            ldg_b_packed[p] = load_w_packed_u64(W_e, safe_w_row, k_base + col_b, N_w, K, K_packed, aligned_w);
            if (b_valid) {
                if constexpr (IS_NVFP4) {
                    int sb_idx = kt * 2 + sub16_b;
                    int max_sb = (K + 15) / 16;
                    ldg_sb_raw[p] = (sb_idx < max_sb) ? __ldg(S_e + static_cast<size_t>(w_row) * scale_stride + sb_idx) : 0u;
                } else {
                    int max_sb = (K + 31) / 32;
                    ldg_sb_raw[p] = (kt < max_sb && sub16_b == 0)
                        ? __ldg(S_e + static_cast<size_t>(w_row) * scale_stride + kt)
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
            int swiz_a = swiz32_b16_offset(row_a, col_a);
            if constexpr (ACT_T == RawDtype::FP16) {
                *reinterpret_cast<uint4*>(sA_ptr + swiz_a) = ldg_a_raw[p].u;
            } else {
                ActVec8F32 vf = decode_raw_act8<ACT_T>(ldg_a_raw[p]);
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

        const int sub16_b = tid & 1;
        const int col_b = sub16_b * 16;
        #pragma unroll
        for (int p = 0; p < B_PASSES; ++p) {
            int row_b = p * (THREADS / 2) + (tid >> 1);
            *reinterpret_cast<uint4*>(sB_ptr + swiz32_b16_offset(row_b, col_b)) =
                unpack_e2m1x8_to_half8(ldg_b_packed[p].x);
            *reinterpret_cast<uint4*>(sB_ptr + swiz32_b16_offset(row_b, col_b + 8)) =
                unpack_e2m1x8_to_half8(ldg_b_packed[p].y);
            if constexpr (IS_NVFP4) {
                scB_ptr[sub16_b * BN + row_b] = e4m3fn_to_f32(ldg_sb_raw[p]) * g_scale;
            } else if (sub16_b == 0) {
                bool b_in = IS_W13 ? (((cta_n >> 1) + (row_b >> 1)) < N_logical) : ((cta_n + row_b) < N_logical);
                scB_ptr[row_b] = b_in ? e8m0_to_f32(ldg_sb_raw[p]) : 0.0f;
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
                    sa_vals[mi][0] = (ACT_T == RawDtype::FP16) ? 1.0f : scA_cur[sub * BM + warp_m + mi * 16 + group_id];
                    sa_vals[mi][1] = (ACT_T == RawDtype::FP16) ? 1.0f : scA_cur[sub * BM + warp_m + mi * 16 + group_id + 8];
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
                sa_vals[mi][0] = (ACT_T == RawDtype::FP16) ? 1.0f : scA_cur[warp_m + mi * 16 + group_id];
                sa_vals[mi][1] = (ACT_T == RawDtype::FP16) ? 1.0f : scA_cur[warp_m + mi * 16 + group_id + 8];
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
    for (int ni = 0; ni < N_SUBGROUPS * 2; ++ni) {
        const int out_c0 = cta_n + warp_n + ni * 8 + tid_in_grp * 2;
        if constexpr (IS_W13) {
            const int n_out = out_c0 >> 1;
            if (n_out < N_logical) {
                float bg = 0.0f, bu = 0.0f;
                if (w_bias != nullptr) {
                    const int rg = split_gate_up ? n_out : (n_out * 2);
                    const int ru = split_gate_up ? (N_logical + n_out) : (n_out * 2 + 1);
                    const size_t b_base = static_cast<size_t>(e) * (2 * N_logical);
                    bg = load_typed_elem_f32(w_bias, w_bias_dtype, b_base + rg);
                    bu = load_typed_elem_f32(w_bias, w_bias_dtype, b_base + ru);
                }
                __nv_bfloat16* h_ptr = static_cast<__nv_bfloat16*>(Out);
                #pragma unroll
                for (int mi = 0; mi < M_TILES; ++mi) {
                    const int r0 = warp_m + mi * 16 + group_id;
                    const int r1 = r0 + 8;
                    if (r0 < valid_m) {
                        float hv0 = apply_moe_act_f32(
                            acc[mi][ni][0] + bg, acc[mi][ni][1] + bu,
                            act_kind, gate_softcap, up_softcap, swiglu_alpha, swiglu_limit);
                        h_ptr[static_cast<size_t>(m_tile * BM + r0) * N_logical + n_out] = __float2bfloat16_rn(hv0);
                    }
                    if (r1 < valid_m) {
                        float hv1 = apply_moe_act_f32(
                            acc[mi][ni][2] + bg, acc[mi][ni][3] + bu,
                            act_kind, gate_softcap, up_softcap, swiglu_alpha, swiglu_limit);
                        h_ptr[static_cast<size_t>(m_tile * BM + r1) * N_logical + n_out] = __float2bfloat16_rn(hv1);
                    }
                }
            }
        } else {
            float b0 = 0.0f, b1 = 0.0f;
            if (apply_w_bias && w_bias != nullptr) {
                const size_t b_base = static_cast<size_t>(e) * N_logical;
                if (out_c0 < N_logical) b0 = load_typed_elem_f32(w_bias, w_bias_dtype, b_base + out_c0);
                if (out_c0 + 1 < N_logical) b1 = load_typed_elem_f32(w_bias, w_bias_dtype, b_base + out_c0 + 1);
            }
            float* out_f32 = static_cast<float*>(Out);
            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) {
                const int r0 = warp_m + mi * 16 + group_id;
                const int r1 = r0 + 8;
                int tok0 = smem_tok[r0];
                if (tok0 >= 0) {
                    float wt0 = smem_wt[r0];
                    float* row0 = out_f32 + static_cast<size_t>(tok0) * N_logical;
                    if (atomic_out) {
                        if (out_c0 < N_logical) atomicAdd(row0 + out_c0, (acc[mi][ni][0] + b0) * wt0);
                        if (out_c0 + 1 < N_logical) atomicAdd(row0 + out_c0 + 1, (acc[mi][ni][1] + b1) * wt0);
                    } else {
                        if (out_c0 < N_logical) row0[out_c0] = (acc[mi][ni][0] + b0) * wt0;
                        if (out_c0 + 1 < N_logical) row0[out_c0 + 1] = (acc[mi][ni][1] + b1) * wt0;
                    }
                }
                int tok1 = smem_tok[r1];
                if (tok1 >= 0) {
                    float wt1 = smem_wt[r1];
                    float* row1 = out_f32 + static_cast<size_t>(tok1) * N_logical;
                    if (atomic_out) {
                        if (out_c0 < N_logical) atomicAdd(row1 + out_c0, (acc[mi][ni][2] + b0) * wt1);
                        if (out_c0 + 1 < N_logical) atomicAdd(row1 + out_c0 + 1, (acc[mi][ni][3] + b1) * wt1);
                    } else {
                        if (out_c0 < N_logical) row1[out_c0] = (acc[mi][ni][2] + b0) * wt1;
                        if (out_c0 + 1 < N_logical) row1[out_c0 + 1] = (acc[mi][ni][3] + b1) * wt1;
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Regime 2 ("imma"): Grouped IMMA.8816.S8.S8 Kernels (+ Epilogue Bias)
// ---------------------------------------------------------------------------

template <bool IS_NVFP4, RawDtype ACT_T>
__global__ __launch_bounds__(256) void moe_quantize_rows_s8_raw_kernel(
    const void* __restrict__ A,
    uint8_t* __restrict__ A_s8,
    float* __restrict__ scale_A,
    const int32_t* __restrict__ tile_valid_rows,
    const int32_t* __restrict__ num_active_tiles,
    int num_rows,
    int K,
    int K_pad,
    int BM,
    bool aligned_a) {

    constexpr int THREADS_PER_BLK = IS_NVFP4 ? 2 : 4;
    constexpr int BLKS_PER_CTA = 256 / THREADS_PER_BLK;
    const int num_a_blks = K_pad / (IS_NVFP4 ? 16 : 32);
    const int64_t linear_blk = static_cast<int64_t>(blockIdx.x) * BLKS_PER_CTA + (threadIdx.x / THREADS_PER_BLK);
    const int64_t total_blks = static_cast<int64_t>(num_rows) * num_a_blks;
    if (linear_blk >= total_blks) {
        return;
    }

    const int row = static_cast<int>(linear_blk / num_a_blks);
    const int blk = static_cast<int>(linear_blk % num_a_blks);
    const int lane_in_blk = threadIdx.x % THREADS_PER_BLK;
    const int col = blk * (IS_NVFP4 ? 16 : 32) + lane_in_blk * 8;

    if (num_active_tiles != nullptr) {
        const int t = row / BM;
        if (t >= __ldg(num_active_tiles)) {
            return;
        }
        const int r_in_t = row - t * BM;
        if (r_in_t >= __ldg(tile_valid_rows + t)) {
            *reinterpret_cast<uint2*>(A_s8 + static_cast<size_t>(row) * K_pad + col) = make_uint2(0u, 0u);
            if (lane_in_blk == 0) {
                scale_A[static_cast<size_t>(row) * num_a_blks + blk] = 0.0f;
            }
            return;
        }
    }

    ActVec8F32 vf = load_act_vec8_f32<ACT_T>(A, row, col, num_rows, K, aligned_a);
    float m0 = fmaxf(fmaxf(fabsf(vf.v[0]), fabsf(vf.v[1])), fmaxf(fabsf(vf.v[2]), fabsf(vf.v[3])));
    float m1 = fmaxf(fmaxf(fabsf(vf.v[4]), fabsf(vf.v[5])), fmaxf(fabsf(vf.v[6]), fabsf(vf.v[7])));
    float amax = fmaxf(m0, m1);
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    if constexpr (!IS_NVFP4) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    }

    *reinterpret_cast<uint2*>(A_s8 + static_cast<size_t>(row) * K_pad + col) = pack_f32x8_to_s8x8(vf, amax);
    if (lane_in_blk == 0) {
        scale_A[static_cast<size_t>(row) * num_a_blks + blk] = amax * (1.0f / 127.0f);
    }
}

template <int BM, bool IS_NVFP4, bool IS_W13>
__global__ __launch_bounds__(128, 4) void sm75_moe_imma_small_kernel(
    const uint8_t* __restrict__ A_s8,
    const float* __restrict__ scale_A,
    const uint8_t* __restrict__ W_fp4,
    const uint8_t* __restrict__ scale_W,
    const float* __restrict__ gs_ptr,
    int gs_stride,
    float gs_val,
    const void* __restrict__ w_bias,
    int w_bias_dtype,
    bool apply_w_bias,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_valid_rows,
    const int32_t* __restrict__ num_active_tiles,
    const int32_t* __restrict__ padded_token,
    const float* __restrict__ padded_weight,
    void* __restrict__ Out,
    bool atomic_out,
    int N_logical,
    int K,
    int K_pad,
    int K_packed,
    int scale_stride,
    int max_m_tiles,
    int grid_n,
    bool aligned_w,
    bool split_gate_up,
    int act_kind,
    float gate_softcap,
    float up_softcap,
    float swiglu_alpha,
    float swiglu_limit) {

    static_assert(BM == 16 || BM == 32);
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr int M_TILES = BM / 16;
    constexpr int A_PASSES = 1;
    constexpr int SCALE_BLOCKS = IS_NVFP4 ? 4 : 2;

    const int pid = static_cast<int>(blockIdx.x);
    constexpr int GROUP_M = 4;
    const int num_pid_in_group = GROUP_M * grid_n;
    const int group_id_cta = pid / num_pid_in_group;
    const int first_pid_m = group_id_cta * GROUP_M;
    const int group_size_m = min(max_m_tiles - first_pid_m, GROUP_M);
    const int m_tile = first_pid_m + (pid % group_size_m);
    const int cta_n = ((pid % num_pid_in_group) / group_size_m) * BN;

    if (m_tile >= __ldg(num_active_tiles)) {
        return;
    }
    const int e = __ldg(tile_expert + m_tile);
    if (e < 0) {
        return;
    }
    const int valid_m = __ldg(tile_valid_rows + m_tile);

    extern __shared__ char smem_raw[];
    uint16_t* smem_A_b16 = reinterpret_cast<uint16_t*>(smem_raw);
    uint16_t* smem_B_b16 = smem_A_b16 + 2 * BM * (BK / 2);
    float* smem_sB = reinterpret_cast<float*>(smem_B_b16 + 2 * BN * (BK / 2));
    float* smem_sA = smem_sB + 2 * SCALE_BLOCKS * BN;
    int32_t* smem_tok = reinterpret_cast<int32_t*>(smem_sA + 2 * SCALE_BLOCKS * BM);
    float* smem_wt = reinterpret_cast<float*>(smem_tok + BM);

    const int tid = threadIdx.x;
    if (tid < BM) {
        int64_t pr = static_cast<int64_t>(m_tile) * BM + tid;
        smem_tok[tid] = (tid < valid_m) ? __ldg(padded_token + pr) : -1;
        if constexpr (!IS_W13) {
            smem_wt[tid] = (tid < valid_m) ? __ldg(padded_weight + pr) : 0.0f;
        }
    }
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_n = warp_id * 16;

    const int N_w = IS_W13 ? (2 * N_logical) : N_logical;
    const uint8_t* W_e = W_fp4 + static_cast<size_t>(e) * N_w * K_packed;
    const uint8_t* S_e = scale_W + static_cast<size_t>(e) * N_w * scale_stride;
    const float g_scale_half = IS_NVFP4
        ? (((gs_ptr != nullptr) ? __ldg(gs_ptr + static_cast<int64_t>(e) * gs_stride) : gs_val) * 0.5f)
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

    const int num_k_tiles = K_pad / BK;
    const int num_a_blks = K_pad / (IS_NVFP4 ? 16 : 32);
    uint4 ldg_a_s8[A_PASSES];
    float4 ldg_sa4;
    float2 ldg_sa2;
    uint4 ldg_b_packed;
    uint16_t ldg_sb_raw;

    auto issue_loads = [&](int kt) {
        const int k_base = kt * BK;
        const int col_a_byte = (tid & 3) * 16;
        #pragma unroll
        for (int p = 0; p < A_PASSES; ++p) {
            int row_a = p * 32 + (tid >> 2);
            if (row_a < BM) {
                int src_r = IS_W13 ? smem_tok[row_a] : ((row_a < valid_m) ? (m_tile * BM + row_a) : -1);
                ldg_a_s8[p] = (src_r >= 0)
                    ? __ldg(reinterpret_cast<const uint4*>(A_s8 + static_cast<size_t>(src_r) * K_pad + k_base + col_a_byte))
                    : make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < BM) {
            int src_s = IS_W13 ? smem_tok[tid] : ((tid < valid_m) ? (m_tile * BM + tid) : -1);
            if constexpr (IS_NVFP4) {
                ldg_sa4 = (src_s >= 0)
                    ? __ldg(reinterpret_cast<const float4*>(scale_A + static_cast<size_t>(src_s) * num_a_blks + kt * 4))
                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            } else {
                ldg_sa2 = (src_s >= 0)
                    ? __ldg(reinterpret_cast<const float2*>(scale_A + static_cast<size_t>(src_s) * num_a_blks + kt * 2))
                    : make_float2(0.0f, 0.0f);
            }
        }

        const int sub32_b = tid & 1;
        const int col_b = sub32_b * 32;
        const int row_b = tid >> 1;
        bool b_valid;
        int w_row;
        if constexpr (IS_W13) {
            int n_pair = (cta_n >> 1) + (row_b >> 1);
            b_valid = (n_pair < N_logical);
            w_row = split_gate_up
                ? ((row_b & 1) ? (N_logical + n_pair) : n_pair)
                : (n_pair * 2 + (row_b & 1));
        } else {
            w_row = cta_n + row_b;
            b_valid = (w_row < N_logical);
        }
        int safe_w_row = b_valid ? w_row : N_w;
        ldg_b_packed = load_w_packed_u128(W_e, safe_w_row, k_base + col_b, N_w, K, K_packed, aligned_w);
        if (b_valid) {
            if constexpr (IS_NVFP4) {
                int sb_idx0 = kt * 4 + sub32_b * 2;
                int max_sb = (K + 15) / 16;
                const uint8_t* sp = S_e + static_cast<size_t>(w_row) * scale_stride;
                uint8_t s0 = (sb_idx0 < max_sb) ? __ldg(sp + sb_idx0) : 0u;
                uint8_t s1 = (sb_idx0 + 1 < max_sb) ? __ldg(sp + sb_idx0 + 1) : 0u;
                ldg_sb_raw = static_cast<uint16_t>(s0) | (static_cast<uint16_t>(s1) << 8);
            } else {
                int sb_idx = kt * 2 + sub32_b;
                int max_sb = (K + 31) / 32;
                ldg_sb_raw = (sb_idx < max_sb)
                    ? static_cast<uint16_t>(__ldg(S_e + static_cast<size_t>(w_row) * scale_stride + sb_idx))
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

        const int col_a_b16 = (tid & 3) * 8;
        #pragma unroll
        for (int p = 0; p < A_PASSES; ++p) {
            int row_a = p * 32 + (tid >> 2);
            if (row_a < BM) {
                *reinterpret_cast<uint4*>(sA_ptr + swiz32_b16_offset(row_a, col_a_b16)) = ldg_a_s8[p];
            }
        }
        if (tid < BM) {
            if constexpr (IS_NVFP4) {
                scA_ptr[0 * BM + tid] = ldg_sa4.x;
                scA_ptr[1 * BM + tid] = ldg_sa4.y;
                scA_ptr[2 * BM + tid] = ldg_sa4.z;
                scA_ptr[3 * BM + tid] = ldg_sa4.w;
            } else {
                scA_ptr[0 * BM + tid] = ldg_sa2.x;
                scA_ptr[1 * BM + tid] = ldg_sa2.y;
            }
        }

        const int sub32_b = tid & 1;
        const int col_b_b16 = sub32_b * 16;
        const int row_b = tid >> 1;
        uint2 p_lo = make_uint2(ldg_b_packed.x, ldg_b_packed.y);
        uint2 p_hi = make_uint2(ldg_b_packed.z, ldg_b_packed.w);
        *reinterpret_cast<uint4*>(sB_ptr + swiz32_b16_offset(row_b, col_b_b16)) = unpack_e2m1x16_to_s8x16(p_lo);
        *reinterpret_cast<uint4*>(sB_ptr + swiz32_b16_offset(row_b, col_b_b16 + 8)) = unpack_e2m1x16_to_s8x16(p_hi);

        if constexpr (IS_NVFP4) {
            scB_ptr[(sub32_b * 2 + 0) * BN + row_b] =
                e4m3fn_to_f32(static_cast<uint8_t>(ldg_sb_raw & 0xFFu)) * g_scale_half;
            scB_ptr[(sub32_b * 2 + 1) * BN + row_b] =
                e4m3fn_to_f32(static_cast<uint8_t>(ldg_sb_raw >> 8)) * g_scale_half;
        } else {
            bool b_in = IS_W13 ? (((cta_n >> 1) + (row_b >> 1)) < N_logical) : ((cta_n + row_b) < N_logical);
            scB_ptr[sub32_b * BN + row_b] =
                b_in ? (e8m0_to_f32(static_cast<uint8_t>(ldg_sb_raw)) * 0.5f) : 0.0f;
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
        const float* scA_cur = smem_sA + cur_stage * SCALE_BLOCKS * BM;

        if constexpr (IS_NVFP4) {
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
                    float sa0 = scA_cur[kk * BM + mi * 16 + group_id];
                    float sa1 = scA_cur[kk * BM + mi * 16 + group_id + 8];
                    #pragma unroll
                    for (int ni = 0; ni < 2; ++ni) {
                        int col0 = warp_n + ni * 8 + tid_in_grp * 2;
                        float sb0 = scB_cur[kk * BN + col0];
                        float sb1 = scB_cur[kk * BN + col0 + 1];
                        const int32_t zero_i[2] = {0, 0};
                        int32_t d_lo[2], d_hi[2];
                        mma_m8n8k16_s32(d_lo, a_frag[mi][0], b_frag[ni], zero_i);
                        mma_m8n8k16_s32(d_hi, a_frag[mi][1], b_frag[ni], zero_i);
                        acc[mi][ni][0] = fmaf(__int2float_rn(d_lo[0]) * sa0, sb0, acc[mi][ni][0]);
                        acc[mi][ni][1] = fmaf(__int2float_rn(d_lo[1]) * sa0, sb1, acc[mi][ni][1]);
                        acc[mi][ni][2] = fmaf(__int2float_rn(d_hi[0]) * sa1, sb0, acc[mi][ni][2]);
                        acc[mi][ni][3] = fmaf(__int2float_rn(d_hi[1]) * sa1, sb1, acc[mi][ni][3]);
                    }
                }
            }
        } else {
            #pragma unroll
            for (int sub32 = 0; sub32 < 2; ++sub32) {
                int32_t tmp_lo[M_TILES][2][2];
                int32_t tmp_hi[M_TILES][2][2];
                #pragma unroll
                for (int k_sub = 0; k_sub < 2; ++k_sub) {
                    int kk = sub32 * 2 + k_sub;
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
                    float sa0 = scA_cur[sub32 * BM + mi * 16 + group_id];
                    float sa1 = scA_cur[sub32 * BM + mi * 16 + group_id + 8];
                    #pragma unroll
                    for (int ni = 0; ni < 2; ++ni) {
                        int col0 = warp_n + ni * 8 + tid_in_grp * 2;
                        float sb0 = scB_cur[sub32 * BN + col0];
                        float sb1 = scB_cur[sub32 * BN + col0 + 1];
                        acc[mi][ni][0] = fmaf(__int2float_rn(tmp_lo[mi][ni][0]) * sa0, sb0, acc[mi][ni][0]);
                        acc[mi][ni][1] = fmaf(__int2float_rn(tmp_lo[mi][ni][1]) * sa0, sb1, acc[mi][ni][1]);
                        acc[mi][ni][2] = fmaf(__int2float_rn(tmp_hi[mi][ni][0]) * sa1, sb0, acc[mi][ni][2]);
                        acc[mi][ni][3] = fmaf(__int2float_rn(tmp_hi[mi][ni][1]) * sa1, sb1, acc[mi][ni][3]);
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
    for (int ni = 0; ni < 2; ++ni) {
        const int out_c0 = cta_n + warp_n + ni * 8 + tid_in_grp * 2;
        if constexpr (IS_W13) {
            const int n_out = out_c0 >> 1;
            if (n_out < N_logical) {
                float bg = 0.0f, bu = 0.0f;
                if (w_bias != nullptr) {
                    const int rg = split_gate_up ? n_out : (n_out * 2);
                    const int ru = split_gate_up ? (N_logical + n_out) : (n_out * 2 + 1);
                    const size_t b_base = static_cast<size_t>(e) * (2 * N_logical);
                    bg = load_typed_elem_f32(w_bias, w_bias_dtype, b_base + rg);
                    bu = load_typed_elem_f32(w_bias, w_bias_dtype, b_base + ru);
                }
                __nv_bfloat16* h_ptr = static_cast<__nv_bfloat16*>(Out);
                #pragma unroll
                for (int mi = 0; mi < M_TILES; ++mi) {
                    const int r0 = mi * 16 + group_id;
                    const int r1 = r0 + 8;
                    if (r0 < valid_m) {
                        float hv0 = apply_moe_act_f32(
                            acc[mi][ni][0] + bg, acc[mi][ni][1] + bu,
                            act_kind, gate_softcap, up_softcap, swiglu_alpha, swiglu_limit);
                        h_ptr[static_cast<size_t>(m_tile * BM + r0) * N_logical + n_out] = __float2bfloat16_rn(hv0);
                    }
                    if (r1 < valid_m) {
                        float hv1 = apply_moe_act_f32(
                            acc[mi][ni][2] + bg, acc[mi][ni][3] + bu,
                            act_kind, gate_softcap, up_softcap, swiglu_alpha, swiglu_limit);
                        h_ptr[static_cast<size_t>(m_tile * BM + r1) * N_logical + n_out] = __float2bfloat16_rn(hv1);
                    }
                }
            }
        } else {
            float b0 = 0.0f, b1 = 0.0f;
            if (apply_w_bias && w_bias != nullptr) {
                const size_t b_base = static_cast<size_t>(e) * N_logical;
                if (out_c0 < N_logical) b0 = load_typed_elem_f32(w_bias, w_bias_dtype, b_base + out_c0);
                if (out_c0 + 1 < N_logical) b1 = load_typed_elem_f32(w_bias, w_bias_dtype, b_base + out_c0 + 1);
            }
            float* out_f32 = static_cast<float*>(Out);
            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) {
                const int r0 = mi * 16 + group_id;
                const int r1 = r0 + 8;
                int tok0 = smem_tok[r0];
                if (tok0 >= 0) {
                    float wt0 = smem_wt[r0];
                    float* row0 = out_f32 + static_cast<size_t>(tok0) * N_logical;
                    if (atomic_out) {
                        if (out_c0 < N_logical) atomicAdd(row0 + out_c0, (acc[mi][ni][0] + b0) * wt0);
                        if (out_c0 + 1 < N_logical) atomicAdd(row0 + out_c0 + 1, (acc[mi][ni][1] + b1) * wt0);
                    } else {
                        if (out_c0 < N_logical) row0[out_c0] = (acc[mi][ni][0] + b0) * wt0;
                        if (out_c0 + 1 < N_logical) row0[out_c0 + 1] = (acc[mi][ni][1] + b1) * wt0;
                    }
                }
                int tok1 = smem_tok[r1];
                if (tok1 >= 0) {
                    float wt1 = smem_wt[r1];
                    float* row1 = out_f32 + static_cast<size_t>(tok1) * N_logical;
                    if (atomic_out) {
                        if (out_c0 < N_logical) atomicAdd(row1 + out_c0, (acc[mi][ni][2] + b0) * wt1);
                        if (out_c0 + 1 < N_logical) atomicAdd(row1 + out_c0 + 1, (acc[mi][ni][3] + b1) * wt1);
                    } else {
                        if (out_c0 < N_logical) row1[out_c0] = (acc[mi][ni][2] + b0) * wt1;
                        if (out_c0 + 1 < N_logical) row1[out_c0 + 1] = (acc[mi][ni][3] + b1) * wt1;
                    }
                }
            }
        }
    }
}

template <bool IS_NVFP4, bool IS_W13>
__global__ __launch_bounds__(256, 1) void sm75_moe_imma_large_kernel(
    const uint8_t* __restrict__ A_s8,
    const float* __restrict__ scale_A,
    const uint8_t* __restrict__ W_fp4,
    const uint8_t* __restrict__ scale_W,
    const float* __restrict__ gs_ptr,
    int gs_stride,
    float gs_val,
    const void* __restrict__ w_bias,
    int w_bias_dtype,
    bool apply_w_bias,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_valid_rows,
    const int32_t* __restrict__ num_active_tiles,
    const int32_t* __restrict__ padded_token,
    const float* __restrict__ padded_weight,
    void* __restrict__ Out,
    bool atomic_out,
    int N_logical,
    int K,
    int K_pad,
    int K_packed,
    int scale_stride,
    int max_m_tiles,
    int grid_n,
    bool aligned_w,
    bool split_gate_up,
    int act_kind,
    float gate_softcap,
    float up_softcap,
    float swiglu_alpha,
    float swiglu_limit) {

    constexpr int BM = 64;
    constexpr int BN = 128;
    constexpr int WM = 32;
    constexpr int WN = 32;
    constexpr int THREADS = 256;
    constexpr int BK = 64;
    constexpr int WARPS_N = BN / WN;
    constexpr int M_TILES = WM / 16;
    constexpr int N_SUBGROUPS = WN / 16;
    constexpr int A_PASSES = (BM * BK) / (THREADS * 16);
    constexpr int B_PASSES = (BN * BK) / (THREADS * 32);
    constexpr int SCALE_BLOCKS = IS_NVFP4 ? 4 : 2;

    const int pid = static_cast<int>(blockIdx.x);
    constexpr int GROUP_M = 4;
    const int num_pid_in_group = GROUP_M * grid_n;
    const int group_id_cta = pid / num_pid_in_group;
    const int first_pid_m = group_id_cta * GROUP_M;
    const int group_size_m = min(max_m_tiles - first_pid_m, GROUP_M);
    const int m_tile = first_pid_m + (pid % group_size_m);
    const int cta_n = ((pid % num_pid_in_group) / group_size_m) * BN;

    if (m_tile >= __ldg(num_active_tiles)) {
        return;
    }
    const int e = __ldg(tile_expert + m_tile);
    if (e < 0) {
        return;
    }
    const int valid_m = __ldg(tile_valid_rows + m_tile);

    extern __shared__ char smem_raw[];
    uint16_t* smem_A_b16 = reinterpret_cast<uint16_t*>(smem_raw);
    uint16_t* smem_B_b16 = smem_A_b16 + 2 * BM * (BK / 2);
    float* smem_sB = reinterpret_cast<float*>(smem_B_b16 + 2 * BN * (BK / 2));
    float* smem_sA = smem_sB + 2 * SCALE_BLOCKS * BN;
    int32_t* smem_tok = reinterpret_cast<int32_t*>(smem_sA + 2 * SCALE_BLOCKS * BM);
    float* smem_wt = reinterpret_cast<float*>(smem_tok + BM);

    const int tid = threadIdx.x;
    if (tid < BM) {
        int64_t pr = static_cast<int64_t>(m_tile) * BM + tid;
        smem_tok[tid] = (tid < valid_m) ? __ldg(padded_token + pr) : -1;
        if constexpr (!IS_W13) {
            smem_wt[tid] = (tid < valid_m) ? __ldg(padded_weight + pr) : 0.0f;
        }
    }
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = (warp_id / WARPS_N) * WM;
    const int warp_n = (warp_id % WARPS_N) * WN;

    const int N_w = IS_W13 ? (2 * N_logical) : N_logical;
    const uint8_t* W_e = W_fp4 + static_cast<size_t>(e) * N_w * K_packed;
    const uint8_t* S_e = scale_W + static_cast<size_t>(e) * N_w * scale_stride;
    const float g_scale_half = IS_NVFP4
        ? (((gs_ptr != nullptr) ? __ldg(gs_ptr + static_cast<int64_t>(e) * gs_stride) : gs_val) * 0.5f)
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
    const int num_a_blks = K_pad / (IS_NVFP4 ? 16 : 32);
    uint4 ldg_a_s8[A_PASSES];
    float4 ldg_sa4;
    float2 ldg_sa2;
    uint4 ldg_b_packed[B_PASSES];
    uint16_t ldg_sb_raw[B_PASSES];

    auto issue_loads = [&](int kt) {
        const int k_base = kt * BK;
        const int col_a_byte = (tid & 3) * 16;
        #pragma unroll
        for (int p = 0; p < A_PASSES; ++p) {
            int row_a = p * (THREADS / 4) + (tid >> 2);
            int src_r = IS_W13 ? smem_tok[row_a] : ((row_a < valid_m) ? (m_tile * BM + row_a) : -1);
            ldg_a_s8[p] = (src_r >= 0)
                ? __ldg(reinterpret_cast<const uint4*>(A_s8 + static_cast<size_t>(src_r) * K_pad + k_base + col_a_byte))
                : make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < BM) {
            int src_s = IS_W13 ? smem_tok[tid] : ((tid < valid_m) ? (m_tile * BM + tid) : -1);
            if constexpr (IS_NVFP4) {
                ldg_sa4 = (src_s >= 0)
                    ? __ldg(reinterpret_cast<const float4*>(scale_A + static_cast<size_t>(src_s) * num_a_blks + kt * 4))
                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            } else {
                ldg_sa2 = (src_s >= 0)
                    ? __ldg(reinterpret_cast<const float2*>(scale_A + static_cast<size_t>(src_s) * num_a_blks + kt * 2))
                    : make_float2(0.0f, 0.0f);
            }
        }

        const int sub32_b = tid & 1;
        const int col_b = sub32_b * 32;
        #pragma unroll
        for (int p = 0; p < B_PASSES; ++p) {
            int row_b = p * (THREADS / 2) + (tid >> 1);
            bool b_valid;
            int w_row;
            if constexpr (IS_W13) {
                int n_pair = (cta_n >> 1) + (row_b >> 1);
                b_valid = (n_pair < N_logical);
                w_row = split_gate_up
                    ? ((row_b & 1) ? (N_logical + n_pair) : n_pair)
                    : (n_pair * 2 + (row_b & 1));
            } else {
                w_row = cta_n + row_b;
                b_valid = (w_row < N_logical);
            }
            int safe_w_row = b_valid ? w_row : N_w;
            ldg_b_packed[p] = load_w_packed_u128(W_e, safe_w_row, k_base + col_b, N_w, K, K_packed, aligned_w);
            if (b_valid) {
                if constexpr (IS_NVFP4) {
                    int sb_idx0 = kt * 4 + sub32_b * 2;
                    int max_sb = (K + 15) / 16;
                    const uint8_t* sp = S_e + static_cast<size_t>(w_row) * scale_stride;
                    uint8_t s0 = (sb_idx0 < max_sb) ? __ldg(sp + sb_idx0) : 0u;
                    uint8_t s1 = (sb_idx0 + 1 < max_sb) ? __ldg(sp + sb_idx0 + 1) : 0u;
                    ldg_sb_raw[p] = static_cast<uint16_t>(s0) | (static_cast<uint16_t>(s1) << 8);
                } else {
                    int sb_idx = kt * 2 + sub32_b;
                    int max_sb = (K + 31) / 32;
                    ldg_sb_raw[p] = (sb_idx < max_sb)
                        ? static_cast<uint16_t>(__ldg(S_e + static_cast<size_t>(w_row) * scale_stride + sb_idx))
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
        float* scA_ptr = smem_sA + stage * SCALE_BLOCKS * BM;

        const int col_a_b16 = (tid & 3) * 8;
        #pragma unroll
        for (int p = 0; p < A_PASSES; ++p) {
            int row_a = p * (THREADS / 4) + (tid >> 2);
            *reinterpret_cast<uint4*>(sA_ptr + swiz32_b16_offset(row_a, col_a_b16)) = ldg_a_s8[p];
        }
        if (tid < BM) {
            if constexpr (IS_NVFP4) {
                scA_ptr[0 * BM + tid] = ldg_sa4.x;
                scA_ptr[1 * BM + tid] = ldg_sa4.y;
                scA_ptr[2 * BM + tid] = ldg_sa4.z;
                scA_ptr[3 * BM + tid] = ldg_sa4.w;
            } else {
                scA_ptr[0 * BM + tid] = ldg_sa2.x;
                scA_ptr[1 * BM + tid] = ldg_sa2.y;
            }
        }

        const int sub32_b = tid & 1;
        const int col_b_b16 = sub32_b * 16;
        #pragma unroll
        for (int p = 0; p < B_PASSES; ++p) {
            int row_b = p * (THREADS / 2) + (tid >> 1);
            uint2 p_lo = make_uint2(ldg_b_packed[p].x, ldg_b_packed[p].y);
            uint2 p_hi = make_uint2(ldg_b_packed[p].z, ldg_b_packed[p].w);
            *reinterpret_cast<uint4*>(sB_ptr + swiz32_b16_offset(row_b, col_b_b16)) = unpack_e2m1x16_to_s8x16(p_lo);
            *reinterpret_cast<uint4*>(sB_ptr + swiz32_b16_offset(row_b, col_b_b16 + 8)) = unpack_e2m1x16_to_s8x16(p_hi);

            if constexpr (IS_NVFP4) {
                scB_ptr[(sub32_b * 2 + 0) * BN + row_b] =
                    e4m3fn_to_f32(static_cast<uint8_t>(ldg_sb_raw[p] & 0xFFu)) * g_scale_half;
                scB_ptr[(sub32_b * 2 + 1) * BN + row_b] =
                    e4m3fn_to_f32(static_cast<uint8_t>(ldg_sb_raw[p] >> 8)) * g_scale_half;
            } else {
                bool b_in = IS_W13 ? (((cta_n >> 1) + (row_b >> 1)) < N_logical) : ((cta_n + row_b) < N_logical);
                scB_ptr[sub32_b * BN + row_b] =
                    b_in ? (e8m0_to_f32(static_cast<uint8_t>(ldg_sb_raw[p])) * 0.5f) : 0.0f;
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
        const float* scA_cur = smem_sA + cur_stage * SCALE_BLOCKS * BM;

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
                float sa_vals[M_TILES][2];
                #pragma unroll
                for (int mi = 0; mi < M_TILES; ++mi) {
                    sa_vals[mi][0] = scA_cur[kk * BM + warp_m + mi * 16 + group_id];
                    sa_vals[mi][1] = scA_cur[kk * BM + warp_m + mi * 16 + group_id + 8];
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
                float sa_vals[M_TILES][2];
                #pragma unroll
                for (int mi = 0; mi < M_TILES; ++mi) {
                    sa_vals[mi][0] = scA_cur[sub32 * BM + warp_m + mi * 16 + group_id];
                    sa_vals[mi][1] = scA_cur[sub32 * BM + warp_m + mi * 16 + group_id + 8];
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
    for (int ni = 0; ni < N_SUBGROUPS * 2; ++ni) {
        const int out_c0 = cta_n + warp_n + ni * 8 + tid_in_grp * 2;
        if constexpr (IS_W13) {
            const int n_out = out_c0 >> 1;
            if (n_out < N_logical) {
                float bg = 0.0f, bu = 0.0f;
                if (w_bias != nullptr) {
                    const int rg = split_gate_up ? n_out : (n_out * 2);
                    const int ru = split_gate_up ? (N_logical + n_out) : (n_out * 2 + 1);
                    const size_t b_base = static_cast<size_t>(e) * (2 * N_logical);
                    bg = load_typed_elem_f32(w_bias, w_bias_dtype, b_base + rg);
                    bu = load_typed_elem_f32(w_bias, w_bias_dtype, b_base + ru);
                }
                __nv_bfloat16* h_ptr = static_cast<__nv_bfloat16*>(Out);
                #pragma unroll
                for (int mi = 0; mi < M_TILES; ++mi) {
                    const int r0 = warp_m + mi * 16 + group_id;
                    const int r1 = r0 + 8;
                    if (r0 < valid_m) {
                        float hv0 = apply_moe_act_f32(
                            acc[mi][ni][0] + bg, acc[mi][ni][1] + bu,
                            act_kind, gate_softcap, up_softcap, swiglu_alpha, swiglu_limit);
                        h_ptr[static_cast<size_t>(m_tile * BM + r0) * N_logical + n_out] = __float2bfloat16_rn(hv0);
                    }
                    if (r1 < valid_m) {
                        float hv1 = apply_moe_act_f32(
                            acc[mi][ni][2] + bg, acc[mi][ni][3] + bu,
                            act_kind, gate_softcap, up_softcap, swiglu_alpha, swiglu_limit);
                        h_ptr[static_cast<size_t>(m_tile * BM + r1) * N_logical + n_out] = __float2bfloat16_rn(hv1);
                    }
                }
            }
        } else {
            float b0 = 0.0f, b1 = 0.0f;
            if (apply_w_bias && w_bias != nullptr) {
                const size_t b_base = static_cast<size_t>(e) * N_logical;
                if (out_c0 < N_logical) b0 = load_typed_elem_f32(w_bias, w_bias_dtype, b_base + out_c0);
                if (out_c0 + 1 < N_logical) b1 = load_typed_elem_f32(w_bias, w_bias_dtype, b_base + out_c0 + 1);
            }
            float* out_f32 = static_cast<float*>(Out);
            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) {
                const int r0 = warp_m + mi * 16 + group_id;
                const int r1 = r0 + 8;
                int tok0 = smem_tok[r0];
                if (tok0 >= 0) {
                    float wt0 = smem_wt[r0];
                    float* row0 = out_f32 + static_cast<size_t>(tok0) * N_logical;
                    if (atomic_out) {
                        if (out_c0 < N_logical) atomicAdd(row0 + out_c0, (acc[mi][ni][0] + b0) * wt0);
                        if (out_c0 + 1 < N_logical) atomicAdd(row0 + out_c0 + 1, (acc[mi][ni][1] + b1) * wt0);
                    } else {
                        if (out_c0 < N_logical) row0[out_c0] = (acc[mi][ni][0] + b0) * wt0;
                        if (out_c0 + 1 < N_logical) row0[out_c0 + 1] = (acc[mi][ni][1] + b1) * wt0;
                    }
                }
                int tok1 = smem_tok[r1];
                if (tok1 >= 0) {
                    float wt1 = smem_wt[r1];
                    float* row1 = out_f32 + static_cast<size_t>(tok1) * N_logical;
                    if (atomic_out) {
                        if (out_c0 < N_logical) atomicAdd(row1 + out_c0, (acc[mi][ni][2] + b0) * wt1);
                        if (out_c0 + 1 < N_logical) atomicAdd(row1 + out_c0 + 1, (acc[mi][ni][3] + b1) * wt1);
                    } else {
                        if (out_c0 < N_logical) row1[out_c0] = (acc[mi][ni][2] + b0) * wt1;
                        if (out_c0 + 1 < N_logical) row1[out_c0 + 1] = (acc[mi][ni][3] + b1) * wt1;
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Workspace Sizing & ATen-Free Graph-Safe Launcher
// ---------------------------------------------------------------------------

__host__ inline bool sm75_fp4_moe_use_det_partial(int M, int K, int top_k) noexcept {
    if (M <= 0 || K <= 0 || top_k <= 0) return false;
    // Up to 512 MiB partial buffer (128M floats -> M <= 11,650 for GPT-OSS-120B top_k=4, K=2880)
    const size_t elems = static_cast<size_t>(top_k) * static_cast<size_t>(M) * static_cast<size_t>(K);
    return elems <= (128ULL << 20);
}

__host__ inline size_t sm75_fp4_moe_workspace_bytes(
    int M, int K, int E, int N_inter, int top_k, bool is_nvfp4, MoeExecMode mode) noexcept {
    if (M <= 0 || top_k <= 0) return 256;
    MoeExecMode eff = mode;
    if (eff == MoeExecMode::AUTO) {
        eff = (M <= 16) ? MoeExecMode::GEMV_SPLIT : MoeExecMode::HMMA;
    }
    auto align256 = [](size_t n) -> size_t { return (n + 255u) & ~size_t(255u); };

    if (eff == MoeExecMode::GEMV_SPLIT || eff == MoeExecMode::GEMV_ATOMIC || eff == MoeExecMode::GEMV_OPT_A) {
        size_t bytes = align256(static_cast<size_t>(M) * top_k * N_inter * sizeof(float));
        if (eff == MoeExecMode::GEMV_SPLIT) {
            bytes += align256(static_cast<size_t>(top_k) * M * K * sizeof(float));
        } else if (eff == MoeExecMode::GEMV_ATOMIC) {
            bytes += align256(static_cast<size_t>(M) * K * sizeof(float));
        }
        return bytes + 512;
    }

    const int64_t P = static_cast<int64_t>(M) * top_k;
    int BM = 16;
    if (P > 48LL * E) BM = 64;
    else if (P > 16LL * E) BM = 32;
    const int64_t max_m_tiles64 = (P <= E) ? P : (E + (P - E) / BM);
    const size_t max_m_tiles = static_cast<size_t>(std::max<int64_t>(1, max_m_tiles64));
    const size_t max_padded_rows = max_m_tiles * BM;
    const bool det_partial = sm75_fp4_moe_use_det_partial(M, K, top_k);

    size_t bytes = 0;
    bytes += align256(max_m_tiles * sizeof(int32_t));      // tile_expert
    bytes += align256(max_m_tiles * sizeof(int32_t));      // tile_valid_rows
    bytes += align256(sizeof(int32_t));                    // num_active_tiles
    bytes += align256(max_padded_rows * sizeof(int32_t));  // padded_token
    if (det_partial) {
        bytes += align256(max_padded_rows * sizeof(int32_t));  // padded_dest
    }
    bytes += align256(max_padded_rows * sizeof(float));    // padded_weight
    if (E > 2048) {
        bytes += align256(static_cast<size_t>(E) * sizeof(int32_t)) * 2;
    }
    bytes += align256(max_padded_rows * N_inter * sizeof(__nv_bfloat16)); // h_padded
    if (det_partial) {
        bytes += align256(static_cast<size_t>(top_k) * M * K * sizeof(float)); // partial_f32
    } else {
        bytes += align256(static_cast<size_t>(M) * K * sizeof(float));        // out_f32
    }
    if (eff == MoeExecMode::IMMA) {
        const int block_a = is_nvfp4 ? 16 : 32;
        const size_t K_pad = ((K + 63) / 64) * 64;
        const size_t N_pad = ((N_inter + 63) / 64) * 64;
        bytes += align256(static_cast<size_t>(M) * K_pad);
        bytes += align256(static_cast<size_t>(M) * (K_pad / block_a) * sizeof(float));
        bytes += align256(max_padded_rows * N_pad);
        bytes += align256(max_padded_rows * (N_pad / block_a) * sizeof(float));
    }
    return bytes + 1024;
}

template <bool IS_NVFP4>
__host__ inline cudaError_t launch_sm75_fp4_moe_into(
    const void* x_ptr,
    RawDtype act_type,
    const uint8_t* w13_ptr,
    const uint8_t* s13_ptr,
    int s13_stride,
    const float* gs13_ptr,
    int gs13_stride,
    float gs13_val,
    const void* w13_bias_ptr,
    int w13_bias_dtype,
    const uint8_t* w2_ptr,
    const uint8_t* s2_ptr,
    int s2_stride,
    const float* gs2_ptr,
    int gs2_stride,
    float gs2_val,
    const void* w2_bias_ptr,
    int w2_bias_dtype,
    bool apply_w2_bias,
    const void* ids_ptr,
    bool ids_i64,
    const void* wts_ptr,
    int wt_type,
    void* out_ptr,
    RawDtype out_type,
    int M,
    int K,
    int E,
    int N_inter,
    int top_k,
    bool split_gate_up,
    int act_kind,
    float gate_softcap,
    float up_softcap,
    float swiglu_alpha,
    float swiglu_limit,
    MoeExecMode mode,
    BumpWorkspace& ws,
    cudaStream_t stream) {

    if (M <= 0 || top_k <= 0) {
        return cudaSuccess;
    }

    const int K_packed = (K + 1) / 2;
    const int N_packed = (N_inter + 1) / 2;

    MoeExecMode eff_mode = mode;
    if (eff_mode == MoeExecMode::AUTO) {
        eff_mode = (M <= 16) ? MoeExecMode::GEMV_SPLIT : MoeExecMode::HMMA;
    }

    // -----------------------------------------------------------------------
    // REGIME 1: Decode / Small-Batch GEMV
    // -----------------------------------------------------------------------
    if (eff_mode == MoeExecMode::GEMV_SPLIT ||
        eff_mode == MoeExecMode::GEMV_ATOMIC ||
        eff_mode == MoeExecMode::GEMV_OPT_A) {

        float* h_f32 = ws.alloc<float>(static_cast<size_t>(M) * top_k * N_inter);
        if (h_f32 == nullptr) return cudaErrorMemoryAllocation;

        const bool aligned_x16 = ((reinterpret_cast<uintptr_t>(x_ptr) % 16u) == 0u) && ((K % 8) == 0);
        const bool aligned_w13_128 = ((reinterpret_cast<uintptr_t>(w13_ptr) % 16u) == 0u) && ((K_packed % 16) == 0) && ((K % 32) == 0);
        const bool aligned_s13_u16 = ((reinterpret_cast<uintptr_t>(s13_ptr) & 1u) == 0u) && ((s13_stride & 1) == 0);
        const bool aligned_w2_128 = ((reinterpret_cast<uintptr_t>(w2_ptr) % 16u) == 0u) && ((N_packed % 16) == 0) && ((N_inter % 32) == 0);
        const bool aligned_s2_u16 = ((reinterpret_cast<uintptr_t>(s2_ptr) & 1u) == 0u) && ((s2_stride & 1) == 0);

        const unsigned int grid_n13 = static_cast<unsigned int>((N_inter + 15) / 16);
        for (int m_base = 0; m_base < M; m_base += 32768) {
            unsigned int m_chunk = static_cast<unsigned int>(std::min(32768, M - m_base));
            dim3 g1(grid_n13, static_cast<unsigned int>(top_k), m_chunk);
            if (act_type == RawDtype::FP16) {
                sm75_moe_fp4_w13_act_decode_kernel<IS_NVFP4, RawDtype::FP16><<<g1, 128, 0, stream>>>(
                    x_ptr, w13_ptr, s13_ptr, gs13_ptr, gs13_stride, gs13_val,
                    w13_bias_ptr, w13_bias_dtype, ids_ptr, ids_i64,
                    h_f32, E, M, m_base, top_k, K, N_inter, K_packed, s13_stride,
                    aligned_x16, aligned_w13_128, aligned_s13_u16, split_gate_up,
                    act_kind, gate_softcap, up_softcap, swiglu_alpha, swiglu_limit);
            } else {
                sm75_moe_fp4_w13_act_decode_kernel<IS_NVFP4, RawDtype::BF16><<<g1, 128, 0, stream>>>(
                    x_ptr, w13_ptr, s13_ptr, gs13_ptr, gs13_stride, gs13_val,
                    w13_bias_ptr, w13_bias_dtype, ids_ptr, ids_i64,
                    h_f32, E, M, m_base, top_k, K, N_inter, K_packed, s13_stride,
                    aligned_x16, aligned_w13_128, aligned_s13_u16, split_gate_up,
                    act_kind, gate_softcap, up_softcap, swiglu_alpha, swiglu_limit);
            }
        }

        if (eff_mode == MoeExecMode::GEMV_OPT_A) {
            const unsigned int grid_k = static_cast<unsigned int>((K + 15) / 16);
            for (int m_base = 0; m_base < M; m_base += 32768) {
                unsigned int m_chunk = static_cast<unsigned int>(std::min(32768, M - m_base));
                dim3 g2(grid_k, m_chunk, 1);
                sm75_moe_fp4_w2_reduce_decode_opt_a_raw_kernel<IS_NVFP4><<<g2, 128, 0, stream>>>(
                    h_f32, w2_ptr, s2_ptr, gs2_ptr, gs2_stride, gs2_val,
                    w2_bias_ptr, w2_bias_dtype, apply_w2_bias,
                    ids_ptr, ids_i64, wts_ptr, wt_type, out_ptr, out_type,
                    E, M, m_base, top_k, K, N_inter, N_packed, s2_stride, aligned_w2_128, aligned_s2_u16);
            }
            return cudaGetLastError();
        } else if (eff_mode == MoeExecMode::GEMV_ATOMIC) {
            const size_t total_out = static_cast<size_t>(M) * K;
            float* out_f32 = (out_type == RawDtype::FP32)
                ? static_cast<float*>(out_ptr)
                : ws.alloc<float>(total_out);
            if (out_f32 == nullptr) return cudaErrorMemoryAllocation;

            zero_f32_buffer_raw_kernel<<<static_cast<unsigned int>((total_out + 1023) / 1024), 256, 0, stream>>>(
                out_f32, total_out);

            const unsigned int grid_k = static_cast<unsigned int>((K + 31) / 32);
            for (int m_base = 0; m_base < M; m_base += 32768) {
                unsigned int m_chunk = static_cast<unsigned int>(std::min(32768, M - m_base));
                dim3 g2(grid_k, static_cast<unsigned int>(top_k), m_chunk);
                sm75_moe_fp4_w2_reduce_decode_opt_b_raw_kernel<IS_NVFP4, true><<<g2, 128, 0, stream>>>(
                    h_f32, w2_ptr, s2_ptr, gs2_ptr, gs2_stride, gs2_val,
                    w2_bias_ptr, w2_bias_dtype, apply_w2_bias,
                    ids_ptr, ids_i64, wts_ptr, wt_type, out_f32,
                    E, M, m_base, top_k, K, N_inter, N_packed, s2_stride, aligned_w2_128, aligned_s2_u16);
            }
            if (out_type != RawDtype::FP32) {
                cast_f32_to_out_raw_kernel<<<static_cast<unsigned int>((total_out + 1023) / 1024), 256, 0, stream>>>(
                    out_f32, out_ptr, out_type, static_cast<int64_t>(total_out));
            }
            return cudaGetLastError();
        } else {
            // Default GEMV_SPLIT: zero memset, zero atomic!
            float* partial = ws.alloc<float>(static_cast<size_t>(top_k) * M * K);
            if (partial == nullptr) return cudaErrorMemoryAllocation;

            const unsigned int grid_k = static_cast<unsigned int>((K + 31) / 32);
            for (int m_base = 0; m_base < M; m_base += 32768) {
                unsigned int m_chunk = static_cast<unsigned int>(std::min(32768, M - m_base));
                dim3 g2(grid_k, static_cast<unsigned int>(top_k), m_chunk);
                sm75_moe_fp4_w2_reduce_decode_opt_b_raw_kernel<IS_NVFP4, false><<<g2, 128, 0, stream>>>(
                    h_f32, w2_ptr, s2_ptr, gs2_ptr, gs2_stride, gs2_val,
                    w2_bias_ptr, w2_bias_dtype, apply_w2_bias,
                    ids_ptr, ids_i64, wts_ptr, wt_type, partial,
                    E, M, m_base, top_k, K, N_inter, N_packed, s2_stride, aligned_w2_128, aligned_s2_u16);
            }
            const size_t total_out = static_cast<size_t>(M) * K;
            const unsigned int red_blocks = static_cast<unsigned int>((total_out + 255) / 256);
            reduce_topk_partial_to_out_raw_kernel<<<red_blocks, 256, 0, stream>>>(
                partial, ids_ptr, ids_i64, out_ptr, out_type, E, M, top_k, K);
            return cudaGetLastError();
        }
    }

    // -----------------------------------------------------------------------
    // REGIME 2: Zero-Sync Device-Bucketed Grouped Tensor Core ("hmma" / "imma")
    // -----------------------------------------------------------------------
    const int64_t P = static_cast<int64_t>(M) * top_k;
    int BM = 16;
    if (P > 48LL * E) BM = 64;
    else if (P > 16LL * E) BM = 32;
    const int64_t max_m_tiles64 = (P <= E) ? P : (E + (P - E) / BM);
    const int max_m_tiles = static_cast<int>(std::max<int64_t>(1, max_m_tiles64));
    const int64_t max_padded_rows64 = static_cast<int64_t>(max_m_tiles) * BM;
    const int max_padded_rows = static_cast<int>(max_padded_rows64);

    int32_t* tile_expert = ws.alloc<int32_t>(max_m_tiles);
    int32_t* tile_valid_rows = ws.alloc<int32_t>(max_m_tiles);
    int32_t* num_active_tiles = ws.alloc<int32_t>(1);
    int32_t* padded_token = ws.alloc<int32_t>(max_padded_rows);
    const bool det_partial = sm75_fp4_moe_use_det_partial(M, K, top_k);
    int32_t* padded_dest = det_partial ? ws.alloc<int32_t>(max_padded_rows) : nullptr;
    float* padded_weight = ws.alloc<float>(max_padded_rows);
    if (!tile_expert || !tile_valid_rows || !num_active_tiles || !padded_token || !padded_weight ||
        (det_partial && !padded_dest)) {
        return cudaErrorMemoryAllocation;
    }

    if (E <= 2048) {
        moe_build_schedule_smem_raw_kernel<<<1, 512, 0, stream>>>(
            ids_ptr, ids_i64, wts_ptr, wt_type,
            tile_expert, tile_valid_rows, num_active_tiles, padded_token, padded_dest, padded_weight,
            M, top_k, E, BM, max_m_tiles);
    } else {
        int32_t* expert_counts = ws.alloc<int32_t>(E);
        int32_t* expert_cursors = ws.alloc<int32_t>(E);
        if (!expert_counts || !expert_cursors) return cudaErrorMemoryAllocation;
        zero_i32_buffer_raw_kernel<<<static_cast<unsigned int>((E + 1023) / 1024), 256, 0, stream>>>(
            expert_counts, static_cast<size_t>(E));
        unsigned int h_grid = static_cast<unsigned int>((P + 255) / 256);
        moe_hist_global_raw_kernel<<<h_grid, 256, 0, stream>>>(ids_ptr, ids_i64, expert_counts, P, E);
        moe_scan_global_raw_kernel<<<1, 512, 0, stream>>>(
            expert_counts, expert_cursors, tile_expert, tile_valid_rows, num_active_tiles,
            padded_token, padded_dest, padded_weight, E, BM, max_m_tiles);
        moe_scatter_global_raw_kernel<<<h_grid, 256, 0, stream>>>(
            ids_ptr, ids_i64, wts_ptr, wt_type, expert_cursors, padded_token, padded_dest, padded_weight, P, M, top_k, E);
    }

    __nv_bfloat16* h_padded = ws.alloc<__nv_bfloat16>(static_cast<size_t>(max_padded_rows) * N_inter);
    const size_t total_out = static_cast<size_t>(M) * K;
    float* w2_out_f32 = nullptr;
    if (det_partial) {
        w2_out_f32 = ws.alloc<float>(static_cast<size_t>(top_k) * total_out);
    } else {
        w2_out_f32 = (out_type == RawDtype::FP32)
            ? static_cast<float*>(out_ptr)
            : ws.alloc<float>(total_out);
    }
    if (!h_padded || !w2_out_f32) return cudaErrorMemoryAllocation;

    const int32_t* w2_dest_map = det_partial ? padded_dest : padded_token;
    const bool w2_atomic = !det_partial;
    if (w2_atomic) {
        zero_f32_buffer_raw_kernel<<<static_cast<unsigned int>((total_out + 1023) / 1024), 256, 0, stream>>>(
            w2_out_f32, total_out);
    }

    if (eff_mode == MoeExecMode::HMMA) {
        constexpr int SCALE_BLOCKS_LARGE = IS_NVFP4 ? 2 : 1;
        constexpr int SCALE_BLOCKS_SMALL = IS_NVFP4 ? 4 : 2;
        const bool aligned_w13_64 = ((reinterpret_cast<uintptr_t>(w13_ptr) % 8u) == 0u) && ((K_packed % 8) == 0) && ((K % 16) == 0);
        const bool aligned_w2_64 = ((reinterpret_cast<uintptr_t>(w2_ptr) % 8u) == 0u) && ((N_packed % 8) == 0) && ((N_inter % 16) == 0);
        const bool aligned_w13_128 = ((reinterpret_cast<uintptr_t>(w13_ptr) % 16u) == 0u) && ((K_packed % 16) == 0) && ((K % 32) == 0);
        const bool aligned_w2_128 = ((reinterpret_cast<uintptr_t>(w2_ptr) % 16u) == 0u) && ((N_packed % 16) == 0) && ((N_inter % 32) == 0);
        const bool aligned_x = ((reinterpret_cast<uintptr_t>(x_ptr) % 16u) == 0u) && ((K % 8) == 0);
        const bool aligned_h = ((reinterpret_cast<uintptr_t>(h_padded) % 16u) == 0u) && ((N_inter % 8) == 0);

        auto run_hmma_small = [&]<int BM_C>() {
            constexpr int BN = 64;
            constexpr int BK = 64;
            constexpr size_t smem_bytes =
                sizeof(half) * (2 * BM_C * BK + 2 * BN * BK) +
                sizeof(float) * (2 * SCALE_BLOCKS_SMALL * (BN + BM_C)) +
                sizeof(int32_t) * BM_C + sizeof(float) * BM_C;

            int grid_n13 = (2 * N_inter + BN - 1) / BN;
            unsigned int ctas13 = static_cast<unsigned int>(static_cast<int64_t>(max_m_tiles) * grid_n13);
            if (act_type == RawDtype::FP16) {
                sm75_moe_hmma_small_kernel<BM_C, IS_NVFP4, RawDtype::FP16, true>
                    <<<ctas13, 128, smem_bytes, stream>>>(
                        x_ptr, w13_ptr, s13_ptr, gs13_ptr, gs13_stride, gs13_val,
                        w13_bias_ptr, w13_bias_dtype, true,
                        tile_expert, tile_valid_rows, num_active_tiles, padded_token, padded_weight, h_padded, true,
                        M, N_inter, K, K_packed, s13_stride, max_m_tiles, grid_n13,
                        aligned_x, aligned_w13_128, split_gate_up, act_kind, gate_softcap, up_softcap, swiglu_alpha, swiglu_limit);
            } else {
                sm75_moe_hmma_small_kernel<BM_C, IS_NVFP4, RawDtype::BF16, true>
                    <<<ctas13, 128, smem_bytes, stream>>>(
                        x_ptr, w13_ptr, s13_ptr, gs13_ptr, gs13_stride, gs13_val,
                        w13_bias_ptr, w13_bias_dtype, true,
                        tile_expert, tile_valid_rows, num_active_tiles, padded_token, padded_weight, h_padded, true,
                        M, N_inter, K, K_packed, s13_stride, max_m_tiles, grid_n13,
                        aligned_x, aligned_w13_128, split_gate_up, act_kind, gate_softcap, up_softcap, swiglu_alpha, swiglu_limit);
            }

            int grid_n2 = (K + BN - 1) / BN;
            unsigned int ctas2 = static_cast<unsigned int>(static_cast<int64_t>(max_m_tiles) * grid_n2);
            sm75_moe_hmma_small_kernel<BM_C, IS_NVFP4, RawDtype::BF16, false>
                <<<ctas2, 128, smem_bytes, stream>>>(
                    h_padded, w2_ptr, s2_ptr, gs2_ptr, gs2_stride, gs2_val,
                    w2_bias_ptr, w2_bias_dtype, apply_w2_bias,
                    tile_expert, tile_valid_rows, num_active_tiles, w2_dest_map, padded_weight, w2_out_f32, w2_atomic,
                    max_padded_rows, K, N_inter, N_packed, s2_stride, max_m_tiles, grid_n2,
                    aligned_h, aligned_w2_128, false, 0, 0.0f, 0.0f, 1.0f, 0.0f);
        };

        if (BM == 16) {
            run_hmma_small.template operator()<16>();
        } else if (BM == 32) {
            run_hmma_small.template operator()<32>();
        } else {
            constexpr int BN = 128;
            constexpr int BK = 32;
            constexpr size_t smem_bytes =
                sizeof(half) * (2 * 64 * BK + 2 * BN * BK) +
                sizeof(float) * (2 * SCALE_BLOCKS_LARGE * (BN + 64)) +
                sizeof(int32_t) * 64 + sizeof(float) * 64;

            int grid_n13 = (2 * N_inter + BN - 1) / BN;
            unsigned int ctas13 = static_cast<unsigned int>(static_cast<int64_t>(max_m_tiles) * grid_n13);
            if (act_type == RawDtype::FP16) {
                sm75_moe_hmma_large_kernel<IS_NVFP4, RawDtype::FP16, true>
                    <<<ctas13, 256, smem_bytes, stream>>>(
                        x_ptr, w13_ptr, s13_ptr, gs13_ptr, gs13_stride, gs13_val,
                        w13_bias_ptr, w13_bias_dtype, true,
                        tile_expert, tile_valid_rows, num_active_tiles, padded_token, padded_weight, h_padded, true,
                        M, N_inter, K, K_packed, s13_stride, max_m_tiles, grid_n13,
                        aligned_x, aligned_w13_64, split_gate_up, act_kind, gate_softcap, up_softcap, swiglu_alpha, swiglu_limit);
            } else {
                sm75_moe_hmma_large_kernel<IS_NVFP4, RawDtype::BF16, true>
                    <<<ctas13, 256, smem_bytes, stream>>>(
                        x_ptr, w13_ptr, s13_ptr, gs13_ptr, gs13_stride, gs13_val,
                        w13_bias_ptr, w13_bias_dtype, true,
                        tile_expert, tile_valid_rows, num_active_tiles, padded_token, padded_weight, h_padded, true,
                        M, N_inter, K, K_packed, s13_stride, max_m_tiles, grid_n13,
                        aligned_x, aligned_w13_64, split_gate_up, act_kind, gate_softcap, up_softcap, swiglu_alpha, swiglu_limit);
            }

            int grid_n2 = (K + BN - 1) / BN;
            unsigned int ctas2 = static_cast<unsigned int>(static_cast<int64_t>(max_m_tiles) * grid_n2);
            sm75_moe_hmma_large_kernel<IS_NVFP4, RawDtype::BF16, false>
                <<<ctas2, 256, smem_bytes, stream>>>(
                    h_padded, w2_ptr, s2_ptr, gs2_ptr, gs2_stride, gs2_val,
                    w2_bias_ptr, w2_bias_dtype, apply_w2_bias,
                    tile_expert, tile_valid_rows, num_active_tiles, w2_dest_map, padded_weight, w2_out_f32, w2_atomic,
                    max_padded_rows, K, N_inter, N_packed, s2_stride, max_m_tiles, grid_n2,
                    aligned_h, aligned_w2_64, false, 0, 0.0f, 0.0f, 1.0f, 0.0f);
        }
    } else {
        constexpr int BK = 64;
        constexpr int SCALE_BLOCKS = IS_NVFP4 ? 4 : 2;
        constexpr int BLKS_PER_CTA = IS_NVFP4 ? 128 : 64;
        const int block_size_a = IS_NVFP4 ? 16 : 32;

        const int K_pad = ((K + BK - 1) / BK) * BK;
        const int num_x_blks = K_pad / block_size_a;
        uint8_t* x_s8 = ws.alloc<uint8_t>(static_cast<size_t>(M) * K_pad);
        float* scale_x = ws.alloc<float>(static_cast<size_t>(M) * num_x_blks);
        const int N_inter_pad = ((N_inter + BK - 1) / BK) * BK;
        const int num_h_blks = N_inter_pad / block_size_a;
        uint8_t* h_s8 = ws.alloc<uint8_t>(static_cast<size_t>(max_padded_rows) * N_inter_pad);
        float* scale_h = ws.alloc<float>(static_cast<size_t>(max_padded_rows) * num_h_blks);
        if (!x_s8 || !scale_x || !h_s8 || !scale_h) return cudaErrorMemoryAllocation;

        const bool aligned_x16 = ((reinterpret_cast<uintptr_t>(x_ptr) % 16u) == 0u) && ((K % 8) == 0);
        const int64_t qx_grid = (static_cast<int64_t>(M) * num_x_blks + BLKS_PER_CTA - 1) / BLKS_PER_CTA;
        if (act_type == RawDtype::FP16) {
            moe_quantize_rows_s8_raw_kernel<IS_NVFP4, RawDtype::FP16><<<static_cast<unsigned int>(qx_grid), 256, 0, stream>>>(
                x_ptr, x_s8, scale_x, nullptr, nullptr, M, K, K_pad, BM, aligned_x16);
        } else {
            moe_quantize_rows_s8_raw_kernel<IS_NVFP4, RawDtype::BF16><<<static_cast<unsigned int>(qx_grid), 256, 0, stream>>>(
                x_ptr, x_s8, scale_x, nullptr, nullptr, M, K, K_pad, BM, aligned_x16);
        }

        const bool aligned_w13_128 = ((reinterpret_cast<uintptr_t>(w13_ptr) % 16u) == 0u) && ((K_packed % 16) == 0) && ((K % 32) == 0);
        const bool aligned_w2_128 = ((reinterpret_cast<uintptr_t>(w2_ptr) % 16u) == 0u) && ((N_packed % 16) == 0) && ((N_inter % 32) == 0);
        const bool aligned_h16 = ((reinterpret_cast<uintptr_t>(h_padded) % 16u) == 0u) && ((N_inter % 8) == 0);
        const int64_t qh_grid = (max_padded_rows64 * num_h_blks + BLKS_PER_CTA - 1) / BLKS_PER_CTA;

        auto run_imma_small = [&]<int BM_C>() {
            constexpr int BN = 64;
            constexpr size_t smem_bytes =
                sizeof(uint8_t) * (2 * BM_C * BK + 2 * BN * BK) +
                sizeof(float) * (2 * SCALE_BLOCKS * (BN + BM_C)) +
                sizeof(int32_t) * BM_C + sizeof(float) * BM_C;

            int grid_n13 = (2 * N_inter + BN - 1) / BN;
            unsigned int ctas13 = static_cast<unsigned int>(static_cast<int64_t>(max_m_tiles) * grid_n13);
            sm75_moe_imma_small_kernel<BM_C, IS_NVFP4, true>
                <<<ctas13, 128, smem_bytes, stream>>>(
                    x_s8, scale_x, w13_ptr, s13_ptr, gs13_ptr, gs13_stride, gs13_val,
                    w13_bias_ptr, w13_bias_dtype, true,
                    tile_expert, tile_valid_rows, num_active_tiles, padded_token, padded_weight, h_padded, true,
                    N_inter, K, K_pad, K_packed, s13_stride, max_m_tiles, grid_n13,
                    aligned_w13_128, split_gate_up, act_kind, gate_softcap, up_softcap, swiglu_alpha, swiglu_limit);

            moe_quantize_rows_s8_raw_kernel<IS_NVFP4, RawDtype::BF16>
                <<<static_cast<unsigned int>(qh_grid), 256, 0, stream>>>(
                    h_padded, h_s8, scale_h, tile_valid_rows, num_active_tiles,
                    max_padded_rows, N_inter, N_inter_pad, BM_C, aligned_h16);

            int grid_n2 = (K + BN - 1) / BN;
            unsigned int ctas2 = static_cast<unsigned int>(static_cast<int64_t>(max_m_tiles) * grid_n2);
            sm75_moe_imma_small_kernel<BM_C, IS_NVFP4, false>
                <<<ctas2, 128, smem_bytes, stream>>>(
                    h_s8, scale_h, w2_ptr, s2_ptr, gs2_ptr, gs2_stride, gs2_val,
                    w2_bias_ptr, w2_bias_dtype, apply_w2_bias,
                    tile_expert, tile_valid_rows, num_active_tiles, w2_dest_map, padded_weight, w2_out_f32, w2_atomic,
                    K, N_inter, N_inter_pad, N_packed, s2_stride, max_m_tiles, grid_n2,
                    aligned_w2_128, false, 0, 0.0f, 0.0f, 1.0f, 0.0f);
        };

        if (BM == 16) {
            run_imma_small.template operator()<16>();
        } else if (BM == 32) {
            run_imma_small.template operator()<32>();
        } else {
            constexpr int BN = 128;
            constexpr size_t smem_bytes =
                sizeof(uint8_t) * (2 * 64 * BK + 2 * BN * BK) +
                sizeof(float) * (2 * SCALE_BLOCKS * (BN + 64)) +
                sizeof(int32_t) * 64 + sizeof(float) * 64;

            int grid_n13 = (2 * N_inter + BN - 1) / BN;
            unsigned int ctas13 = static_cast<unsigned int>(static_cast<int64_t>(max_m_tiles) * grid_n13);
            sm75_moe_imma_large_kernel<IS_NVFP4, true>
                <<<ctas13, 256, smem_bytes, stream>>>(
                    x_s8, scale_x, w13_ptr, s13_ptr, gs13_ptr, gs13_stride, gs13_val,
                    w13_bias_ptr, w13_bias_dtype, true,
                    tile_expert, tile_valid_rows, num_active_tiles, padded_token, padded_weight, h_padded, true,
                    N_inter, K, K_pad, K_packed, s13_stride, max_m_tiles, grid_n13,
                    aligned_w13_128, split_gate_up, act_kind, gate_softcap, up_softcap, swiglu_alpha, swiglu_limit);

            moe_quantize_rows_s8_raw_kernel<IS_NVFP4, RawDtype::BF16>
                <<<static_cast<unsigned int>(qh_grid), 256, 0, stream>>>(
                    h_padded, h_s8, scale_h, tile_valid_rows, num_active_tiles,
                    max_padded_rows, N_inter, N_inter_pad, 64, aligned_h16);

            int grid_n2 = (K + BN - 1) / BN;
            unsigned int ctas2 = static_cast<unsigned int>(static_cast<int64_t>(max_m_tiles) * grid_n2);
            sm75_moe_imma_large_kernel<IS_NVFP4, false>
                <<<ctas2, 256, smem_bytes, stream>>>(
                    h_s8, scale_h, w2_ptr, s2_ptr, gs2_ptr, gs2_stride, gs2_val,
                    w2_bias_ptr, w2_bias_dtype, apply_w2_bias,
                    tile_expert, tile_valid_rows, num_active_tiles, w2_dest_map, padded_weight, w2_out_f32, w2_atomic,
                    K, N_inter, N_inter_pad, N_packed, s2_stride, max_m_tiles, grid_n2,
                    aligned_w2_128, false, 0, 0.0f, 0.0f, 1.0f, 0.0f);
        }
    }

    if (det_partial) {
        const unsigned int red_blocks = static_cast<unsigned int>((total_out + 255) / 256);
        reduce_topk_partial_to_out_raw_kernel<<<red_blocks, 256, 0, stream>>>(
            w2_out_f32, ids_ptr, ids_i64, out_ptr, out_type, E, M, top_k, K);
    } else if (out_type != RawDtype::FP32) {
        cast_f32_to_out_raw_kernel<<<static_cast<unsigned int>((total_out + 1023) / 1024), 256, 0, stream>>>(
            w2_out_f32, out_ptr, out_type, static_cast<int64_t>(total_out));
    }
    return cudaGetLastError();
}

}  // namespace carbons_moe_raw
